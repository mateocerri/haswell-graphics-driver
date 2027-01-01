//! Types and their layout, pointers, access chains, loads, stores and atomics.

use super::numbers::{op, *};
use super::{Kind, MAX_FLAT, Result, Translator, unsupported};
use crate::ir::{self, Op, aop};

/// How what a memory pointer points to is laid out, in dwords.
#[derive(Clone, Copy)]
pub(super) struct Shape {
    matrix_stride: u32,
    /// Between the components of a vector.
    step: u32,
    /// Packed, as nothing says otherwise.
    natural: bool,
    row_major: bool,
}

impl Shape {
    fn new(natural: bool) -> Shape {
        Shape {
            matrix_stride: 0,
            step: 1,
            natural,
            row_major: false,
        }
    }
}

/// The decorations of a struct member.
#[derive(Clone, Copy, Default)]
pub(super) struct Member {
    pub offset: u32,
    pub matrix_stride: u32,
    pub row_major: bool,
    pub builtin: Option<u32>,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl Translator<'_> {
    pub(super) fn type_op(&self, ty: u32) -> u32 {
        self.id(ty)
            .ok()
            .and_then(|id| id.def)
            .map_or(0, |def| self.w[def] & 0xFFFF)
    }

    /// Word `n` of a type's declaration; 0 if it is not a type.
    fn type_word(&self, ty: u32, n: usize) -> u32 {
        self.id(ty)
            .ok()
            .and_then(|id| id.def)
            .map_or(0, |def| self.w[def + n])
    }

    /// Members of a struct type.
    fn member_count(&self, ty: u32) -> u32 {
        (self.type_word(ty, 0) >> 16).saturating_sub(2)
    }

    fn member_type(&self, ty: u32, member: u32) -> u32 {
        self.type_word(ty, 2 + member as usize)
    }

    /// Components of a scalar or vector type; 0 for anything else.
    pub(super) fn width_of(&self, ty: u32) -> usize {
        match self.type_op(ty) {
            op::TYPE_INT | op::TYPE_FLOAT | op::TYPE_BOOL => 1,
            op::TYPE_VECTOR => match self.type_word(ty, 3) {
                n @ 2..=4 => n as usize,
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Dwords a type takes where nothing dictates its layout, which is also the
    /// number of scalars in it. 0 if unsupported or too large.
    pub(super) fn natural_size(&self, ty: u32, depth: u32) -> u32 {
        if depth > 8 {
            return 0;
        }
        let size = match self.type_op(ty) {
            op::TYPE_ARRAY => {
                let length = self
                    .id(self.type_word(ty, 3))
                    .ok()
                    .and_then(|id| id.constant);
                let element = self.natural_size(self.type_word(ty, 2), depth + 1);
                u64::from(element) * u64::from(length.unwrap_or(0))
            }
            op::TYPE_MATRIX => {
                let column = self.natural_size(self.type_word(ty, 2), depth + 1);
                u64::from(column) * u64::from(self.type_word(ty, 3))
            }
            op::TYPE_STRUCT => {
                let mut sum = 0;
                for m in 0..self.member_count(ty) {
                    let size = self.natural_size(self.member_type(ty, m), depth + 1);
                    if size == 0 {
                        return 0;
                    }
                    sum += u64::from(size);
                    // too large already: the other members need not be walked
                    if sum > u64::from(ir::MAX_SHARED) {
                        return 0;
                    }
                }
                sum
            }
            _ => self.width_of(ty) as u64,
        };
        if size <= u64::from(ir::MAX_SHARED) {
            size as u32
        } else {
            0
        }
    }

    /// Scalars in a value of this type; 0 if it cannot be held in one.
    pub(super) fn flat(&self, ty: u32) -> usize {
        let n = self.natural_size(ty, 0) as usize;
        if n <= MAX_FLAT { n } else { 0 }
    }

    /// Where a member of a struct starts, updating how it is laid out.
    fn member_offset(&self, ty: u32, member: u32, shape: &mut Shape) -> Result<u32> {
        if shape.natural {
            return Ok((0..member)
                .map(|m| self.natural_size(self.member_type(ty, m), 0))
                .sum());
        }
        match self.members.get(&(ty, member)) {
            Some(m) => {
                shape.matrix_stride = m.matrix_stride;
                shape.row_major = m.row_major;
                Ok(m.offset / 4)
            }
            None => unsupported("member without an offset", member),
        }
    }

    /// One step down into an array, matrix or vector: the type found there and
    /// the dwords between neighbours, 0 if `ty` cannot be indexed.
    fn element(&self, ty: u32, shape: &mut Shape) -> (u32, u32) {
        let kind = self.type_op(ty);
        let next = self.type_word(ty, 2);
        let stride = match kind {
            op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY if shape.natural => self.natural_size(next, 0),
            op::TYPE_ARRAY | op::TYPE_RUNTIME_ARRAY => self.id(ty).map_or(0, |id| id.stride / 4),
            op::TYPE_VECTOR => std::mem::replace(&mut shape.step, 1),
            op::TYPE_MATRIX if shape.natural => self.natural_size(next, 0),
            op::TYPE_MATRIX if !shape.row_major => shape.matrix_stride,
            op::TYPE_MATRIX => {
                shape.step = shape.matrix_stride; // a column's components are a row apart
                1
            }
            _ => 0,
        };
        (next, stride)
    }

    /// The dword offset of every scalar of a type, in the order values hold them.
    fn offsets(&self, ty: u32, shape: Shape, base: u32, out: &mut Vec<u32>, depth: u32) -> Result {
        if depth > 8 {
            return Ok(());
        }
        if self.width_of(ty) == 1 {
            if out.len() == MAX_FLAT {
                return unsupported("value too large", MAX_FLAT as u32);
            }
            out.push(base);
            return Ok(());
        }
        let kind = self.type_op(ty);
        if kind == op::TYPE_STRUCT {
            for m in 0..self.member_count(ty) {
                let mut member = shape;
                let at = self.member_offset(ty, m, &mut member)?;
                self.offsets(self.member_type(ty, m), member, base + at, out, depth + 1)?;
            }
            return Ok(());
        }
        let mut inner = shape;
        let (next, stride) = self.element(ty, &mut inner);
        let count = match kind {
            op::TYPE_VECTOR | op::TYPE_MATRIX => self.type_word(ty, 3),
            op::TYPE_ARRAY => self.id(self.type_word(ty, 3))?.constant.unwrap_or(0),
            _ => 0,
        };
        if stride == 0 || count == 0 || count as usize > MAX_FLAT {
            return unsupported("unsupported type in memory", ty);
        }
        for i in 0..count {
            self.offsets(next, inner, base + i * stride, out, depth + 1)?;
        }
        Ok(())
    }

    /// Turns a pointer operand into a buffer and element.
    fn element_of(&mut self, id: u32) -> Result<(u32, u32)> {
        match self.id(id)?.kind {
            Kind::Pointer { slot, element, .. } => Ok((slot, element)),
            Kind::Shared(first) => Ok((ir::SHARED_BUFFER as u32, self.constant(first))),
            _ => unsupported("unsupported pointer", id),
        }
    }

    fn element_plus(&mut self, element: u32, offset: u32) -> u32 {
        if offset == 0 {
            return element;
        }
        let offset = self.constant(offset);
        self.op2(Op::Add, element, offset)
    }

    /// Where each scalar behind a memory pointer is.
    fn memory_parts(&mut self, id: u32) -> Result<(u32, u32, Vec<u32>)> {
        let shape = match self.id(id)?.kind {
            Kind::Pointer { shape, .. } => shape,
            _ => Shape::new(true),
        };
        let (slot, element) = self.element_of(id)?;
        let mut at = Vec::new();
        self.offsets(self.id(id)?.ty, shape, 0, &mut at, 0)?;
        Ok((slot, element, at))
    }

    /// One index of an access chain: adds to the constant or computed offset.
    /// Returns the type reached and, for a computed index, its stride.
    fn chain_step(
        &mut self,
        ty: u32,
        index: u32,
        shape: &mut Shape,
        fixed: &mut u32,
        computed: &mut Option<u32>,
    ) -> Result<(u32, u32)> {
        let constant = self.id(index)?.constant;
        if self.type_op(ty) == op::TYPE_STRUCT {
            let Some(member) = constant.filter(|&m| m < self.member_count(ty)) else {
                return unsupported("unsupported member", index);
            };
            *fixed = fixed.wrapping_add(self.member_offset(ty, member, shape)?);
            return Ok((self.member_type(ty, member), 0));
        }
        let (next, stride) = self.element(ty, shape);
        if stride == 0 {
            return unsupported("unsupported type in access chain", ty);
        }
        if let Some(n) = constant {
            *fixed = fixed.wrapping_add(n.wrapping_mul(stride));
            return Ok((next, 0));
        }
        let mut at = self.scalar(index)?;
        if stride != 1 {
            let by = self.constant(stride);
            at = self.op2(Op::Mul, at, by);
        }
        *computed = Some(match *computed {
            Some(sum) => self.op2(Op::Add, sum, at),
            None => at,
        });
        Ok((next, stride))
    }

    /// An access chain into a local variable.
    fn variable_chain(&mut self, w: &[u32]) -> Result {
        let base = self.id(w[3])?.clone();
        let (vars, mut computed, mut step, origin) = match base.kind {
            Kind::Variable(vars) => (vars, None, 0, 0),
            Kind::Picked {
                vars,
                index,
                origin,
                step,
            } => (vars, Some(index), step, origin),
            _ => return unsupported("unsupported access chain", w[3]),
        };
        let mut shape = Shape::new(true);
        let mut ty = base.ty;
        let mut fixed = 0;
        for &index in &w[4..] {
            let (next, stride) =
                self.chain_step(ty, index, &mut shape, &mut fixed, &mut computed)?;
            if stride != 0 {
                step = gcd(stride, step);
            }
            ty = next;
        }

        let size = self.flat(ty);
        let kind = match computed {
            None => {
                let Some(part) = vars.get(fixed as usize..fixed as usize + size) else {
                    return unsupported("index out of range", w[3]);
                };
                if size == 0 {
                    return unsupported("index out of range", w[3]);
                }
                Kind::Variable(part.to_vec())
            }
            Some(mut index) => {
                if fixed != 0 {
                    let by = self.constant(fixed);
                    index = self.op2(Op::Add, index, by);
                }
                Kind::Picked {
                    vars,
                    index,
                    origin: origin.wrapping_add(fixed) % step,
                    step,
                }
            }
        };
        let id = self.id_mut(w[2])?;
        id.kind = kind;
        id.ty = ty;
        Ok(())
    }

    /// Walks an access chain through structs, arrays, matrices and vectors down
    /// to a dword offset: a constant part and, if there is any, a computed one.
    pub(super) fn access_chain(&mut self, w: &[u32]) -> Result {
        let base = self.id(w[3])?.clone();
        let mut shape = Shape::new(false);
        let mut computed = None;
        let mut fixed = 0;
        let slot = match base.kind {
            Kind::IdVector(first) if w.len() == 5 => match self.id(w[4])?.constant {
                Some(c @ 0..3) => return self.define(w[2], Kind::IdPointer(first + c)),
                _ => return unsupported("unsupported access chain", w[3]),
            },
            Kind::Variable(_) | Kind::Picked { .. } => return self.variable_chain(w),
            Kind::Buffer(slot) => slot,
            Kind::Shared(first) => {
                fixed = first;
                shape = Shape::new(true);
                ir::SHARED_BUFFER as u32
            }
            Kind::Pointer {
                slot,
                element,
                shape: inner,
            } => {
                computed = Some(element);
                shape = inner;
                slot
            }
            _ => return unsupported("unsupported access chain", w[3]),
        };
        let mut ty = base.ty;
        for &index in &w[4..] {
            ty = self
                .chain_step(ty, index, &mut shape, &mut fixed, &mut computed)?
                .0;
        }
        let element = match computed {
            None => self.constant(fixed),
            Some(element) => self.element_plus(element, fixed),
        };
        let id = self.id_mut(w[2])?;
        id.kind = Kind::Pointer {
            slot,
            element,
            shape,
        };
        id.ty = ty;
        Ok(())
    }

    /// x + size.x * (y + size.y * z) of the local id.
    fn local_index(&mut self) -> u32 {
        let [x, y, z] = [3, 4, 5].map(|n| self.emit(Op::Id, 0, 0, 0, n));
        let (width, height) = (self.p.local[0], self.p.local[1]);
        let height = self.constant(height);
        let z = self.op2(Op::Mul, z, height);
        let rows = self.op2(Op::Add, y, z);
        let width = self.constant(width);
        let rows = self.op2(Op::Mul, rows, width);
        self.op2(Op::Add, x, rows)
    }

    pub(super) fn load(&mut self, w: &[u32]) -> Result {
        // loading a sampled image keeps naming the same unit
        if let Kind::Texture(binding) = self.id(w[3])?.kind {
            return self.define(w[2], Kind::Texture(binding));
        }
        let n = self.flat(w[1]);
        if n == 0 {
            return unsupported("value too large or of an unsupported type", w[3]);
        }
        let mut r = Vec::with_capacity(n);
        match self.id(w[3])?.kind.clone() {
            Kind::Variable(vars) => {
                // copies, as later stores must not change them
                let Some(part) = vars.get(..n) else {
                    return unsupported("unsupported load", w[3]);
                };
                for &var in part {
                    r.push(self.copy(var));
                }
            }
            Kind::Picked {
                vars,
                index,
                origin,
                step,
            } => {
                // one of the possible positions
                let mut j = origin as usize;
                let Some(part) = vars.get(j..j + n) else {
                    return unsupported("unsupported load", w[3]);
                };
                for &var in part {
                    r.push(self.copy(var));
                }
                j += step as usize;
                while j + n <= vars.len() {
                    let position = self.constant(j as u32);
                    let here = self.op2(Op::Ieq, index, position);
                    for (c, value) in r.iter_mut().enumerate() {
                        *value = self.select(here, vars[j + c], *value);
                    }
                    j += step as usize;
                    self.too_long()?;
                }
            }
            Kind::IdPointer(component) if n == 1 => {
                r.push(self.emit(Op::Id, 0, 0, 0, component));
            }
            Kind::IdVector(first) if n <= 3 => {
                for c in 0..n as u32 {
                    r.push(self.emit(Op::Id, 0, 0, 0, first + c));
                }
            }
            Kind::LocalIndex if n == 1 => r.push(self.local_index()),
            _ => {
                let (slot, element, at) = self.memory_parts(w[3])?;
                if at.len() != n {
                    return unsupported("unsupported load", w[3]);
                }
                for offset in at {
                    let element = self.element_plus(element, offset);
                    r.push(self.emit(Op::Load, element, 0, 0, slot));
                }
            }
        }
        self.define_value(w[2], r)
    }

    pub(super) fn store(&mut self, w: &[u32]) -> Result {
        let values = match &self.id(w[2])?.kind {
            Kind::Value(v) if !v.is_empty() => v.clone(),
            _ => return unsupported("unsupported stored value", w[2]),
        };
        let n = values.len();
        match self.id(w[1])?.kind.clone() {
            Kind::Variable(vars) => {
                if n > vars.len() {
                    return unsupported("unsupported store", w[1]);
                }
                for (var, value) in vars.into_iter().zip(values) {
                    self.op2(Op::Store, var, value);
                }
            }
            Kind::Picked {
                vars,
                index,
                origin,
                step,
            } => {
                let mut j = origin as usize;
                while j + n <= vars.len() {
                    let position = self.constant(j as u32);
                    let here = self.op2(Op::Ieq, index, position);
                    for (c, &value) in values.iter().enumerate() {
                        let var = vars[j + c];
                        let chosen = self.select(here, value, var);
                        self.op2(Op::Store, var, chosen);
                    }
                    j += step as usize;
                    self.too_long()?;
                }
            }
            _ => {
                let (slot, element, at) = self.memory_parts(w[1])?;
                if at.len() != n {
                    return unsupported("unsupported store", w[1]);
                }
                for (offset, value) in at.into_iter().zip(values) {
                    let element = self.element_plus(element, offset);
                    self.emit(Op::Write, element, value, 0, slot);
                }
            }
        }
        Ok(())
    }

    /// OpAtomic*: returns false if `opcode` is not one.
    pub(super) fn atomic(&mut self, opcode: u32, w: &[u32]) -> Result<bool> {
        match opcode {
            op::ATOMIC_STORE => {
                let (slot, element) = self.element_of(w[1])?;
                let value = self.scalar(w[4])?;
                self.emit(Op::Write, element, value, 0, slot);
            }
            op::ATOMIC_LOAD => {
                let (slot, element) = self.element_of(w[3])?;
                let v = self.emit(Op::Load, element, 0, 0, slot);
                self.define_scalar(w[2], v)?;
            }
            op::ATOMIC_COMPARE_EXCHANGE => {
                let (slot, element) = self.element_of(w[3])?;
                let (value, comparand) = (self.scalar(w[7])?, self.scalar(w[8])?);
                let imm = slot | aop::CMPXCHG << 8;
                let v = self.emit(Op::Cmpxchg, element, value, comparand, imm);
                self.define_scalar(w[2], v)?;
            }
            _ => {
                let operation = match opcode {
                    op::ATOMIC_I_ADD
                    | op::ATOMIC_I_SUB
                    | op::ATOMIC_I_INCREMENT
                    | op::ATOMIC_I_DECREMENT => aop::ADD,
                    op::ATOMIC_AND => aop::AND,
                    op::ATOMIC_OR => aop::OR,
                    op::ATOMIC_XOR => aop::XOR,
                    op::ATOMIC_EXCHANGE => aop::XCHG,
                    op::ATOMIC_S_MIN => aop::SMIN,
                    op::ATOMIC_S_MAX => aop::SMAX,
                    op::ATOMIC_U_MIN => aop::UMIN,
                    op::ATOMIC_U_MAX => aop::UMAX,
                    _ => return Ok(false),
                };
                let (slot, element) = self.element_of(w[3])?;
                let value = match opcode {
                    op::ATOMIC_I_INCREMENT => self.constant(1),
                    op::ATOMIC_I_DECREMENT => self.ones(),
                    op::ATOMIC_I_SUB => {
                        let v = self.scalar(w[6])?;
                        self.negate(v)
                    }
                    _ => self.scalar(w[6])?,
                };
                let v = self.emit(Op::Atomic, element, value, 0, slot | operation << 8);
                self.define_scalar(w[2], v)?;
            }
        }
        Ok(true)
    }

    pub(super) fn barrier(&mut self, opcode: u32, w: &[u32]) -> Result {
        let control = opcode == op::CONTROL_BARRIER;
        let semantics = w[if control { 3 } else { 2 }];
        let Some(semantics) = self.id(semantics)?.constant else {
            return unsupported("unsupported barrier", opcode);
        };
        if semantics & MEMORY_SEMANTICS_UNIFORM_MEMORY_MASK != 0 {
            self.emit(Op::Fence, 0, 0, 0, 0);
        }
        if control && self.id(w[1])?.constant == Some(SCOPE_WORKGROUP) {
            self.emit(Op::Barrier, 0, 0, 0, 0);
        }
        Ok(())
    }
}
