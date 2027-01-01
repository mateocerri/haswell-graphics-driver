//! SPIR-V compute, vertex and fragment shaders to IR.
//!
//! Function calls are inlined. Specialization constants take the values given.
//! Supported: workgroups of up to 1024 invocations;
//! 32-bit int, uint, float and bool scalars, vectors, matrices, structs and
//! arrays; local variables; storage buffers at bindings 0..63 of set 0, or 0..15 of sets 0..3, and push
//! constants; the invocation and workgroup ids; if, switch, loops, break,
//! continue, return and functions; shared variables, barriers and atomics.
//! Anything else is reported as an error.
//!
//! A value or a local variable is a flat list of scalars, whatever its type:
//! columns, elements and members one after another.

mod builtins;
mod flow;
mod instructions;
mod memory;
mod numbers;

use std::collections::HashMap;

use crate::ir::{self, Op, Program, Stage};
use numbers::{op, *};

const MAX_IDS: u32 = 4096;
/// Scalars in one value or local variable.
const MAX_FLAT: usize = 256;
/// Blocks translated: inlining and loop retries can grow exponentially.
const MAX_BLOCKS: u32 = 100_000;

type Result<T = ()> = std::result::Result<T, String>;

fn unsupported<T>(what: &str, detail: u32) -> Result<T> {
    Err(format!("{what} ({detail})"))
}

/// What a SPIR-V id stands for.
#[derive(Clone, Default)]
enum Kind {
    #[default]
    None,
    /// The IR index of each scalar.
    Value(Vec<u32>),
    /// The `Op::Var` of each scalar.
    Variable(Vec<u32>),
    /// Part of a variable, at a position computed at run time:
    /// `index * 1 + n * step` for any n, starting at `origin`.
    Picked {
        vars: Vec<u32>,
        index: u32,
        origin: u32,
        step: u32,
    },
    /// A global block in this IR buffer.
    Buffer(u32),
    /// A sampled image, or its variable; the texture unit.
    Texture(u32), // its binding
    /// An invocation id vector; the `Op::Id` component of x.
    IdVector(u32),
    LocalIndex,
    /// A shared variable; its first dword.
    Shared(u32),
    /// Into memory; `element` is the IR index of the first dword.
    Pointer {
        slot: u32,
        element: u32,
        shape: memory::Shape,
    },
    /// One component of an invocation id.
    IdPointer(u32),
    /// Its word offset.
    Label(usize),
}

#[derive(Clone, Default)]
struct Id {
    kind: Kind,
    /// Of scalar constants.
    constant: Option<u32>,
    binding: Option<u32>,
    flat: bool,
    /// The descriptor set, 0 if not said.
    set: u32,
    builtin: Option<u32>,
    location: Option<u32>,
    /// The number an application overrides a specialization constant by.
    spec_id: Option<u32>,
    /// What a value is, or a pointer points to.
    ty: u32,
    /// Of pointer types.
    pointee: u32,
    /// Other types and functions: their instruction.
    def: Option<usize>,
    /// Of array types, in bytes.
    stride: u32,
}

struct Phi {
    at: usize,
    /// One variable per scalar.
    vars: Vec<u32>,
}

struct Translator<'w> {
    w: &'w [u32],
    /// (constant id, value) of the specialization constants given.
    specialization: &'w [(u32, u32)],
    ids: Vec<Id>,
    p: Program,
    zero: u32,
    entry_point: u32,
    depth: u32,
    blocks: u32,
    frame: flow::Frame,
    innermost: flow::Breakable,
    members: HashMap<(u32, u32), memory::Member>,
    phis: Vec<Phi>,
    /// Each output slot's variables, copied out when the shader ends.
    outputs: Vec<(u32, Vec<u32>)>,
}

impl<'w> Translator<'w> {
    /// The instruction at word offset `at`.
    fn instruction_at(&self, at: usize) -> Result<&'w [u32]> {
        let words = self.w;
        let length = words.get(at).map_or(0, |w| (w >> 16) as usize);
        match words.get(at..at + length) {
            Some(i) if length > 0 => Ok(i),
            _ => unsupported("truncated module", at as u32),
        }
    }

    fn id(&self, id: u32) -> Result<&Id> {
        self.ids
            .get(id as usize)
            .ok_or_else(|| format!("id out of range ({id})"))
    }

    fn id_mut(&mut self, id: u32) -> Result<&mut Id> {
        self.ids
            .get_mut(id as usize)
            .ok_or_else(|| format!("id out of range ({id})"))
    }

    fn define(&mut self, id: u32, kind: Kind) -> Result {
        self.id_mut(id)?.kind = kind;
        Ok(())
    }

    fn define_value(&mut self, id: u32, scalars: Vec<u32>) -> Result {
        self.define(id, Kind::Value(scalars))
    }

    fn define_scalar(&mut self, id: u32, v: u32) -> Result {
        self.define_value(id, vec![v])
    }

    /// Scalars in a value or variable; 0 for anything else.
    fn width(&self, id: u32) -> Result<usize> {
        Ok(match &self.id(id)?.kind {
            Kind::Value(v) | Kind::Variable(v) => v.len(),
            Kind::Picked { vars, .. } => vars.len(),
            _ => 0,
        })
    }

    /// Scalar c of a value; a scalar stands for all of them.
    fn comp(&self, id: u32, c: usize) -> Result<u32> {
        if let Kind::Value(v) = &self.id(id)?.kind
            && let Some(&v) = v.get(if v.len() == 1 { 0 } else { c })
        {
            return Ok(v);
        }
        unsupported("operand is not a supported value", id)
    }

    /// Every scalar of a value.
    fn comps(&self, id: u32) -> Result<Vec<u32>> {
        match &self.id(id)?.kind {
            Kind::Value(v) => Ok(v.clone()),
            _ => unsupported("operand is not a supported value", id),
        }
    }

    fn scalar(&self, id: u32) -> Result<u32> {
        if self.width(id)? != 1 {
            return unsupported("operand is not a scalar", id);
        }
        self.comp(id, 0)
    }

    fn emit(&mut self, op: Op, a: u32, b: u32, c: u32, imm: u32) -> u32 {
        self.p.emit(op, a, b, c, imm)
    }

    fn op1(&mut self, op: Op, a: u32) -> u32 {
        self.emit(op, a, 0, 0, 0)
    }

    fn op2(&mut self, op: Op, a: u32, b: u32) -> u32 {
        self.emit(op, a, b, 0, 0)
    }

    fn select(&mut self, condition: u32, a: u32, b: u32) -> u32 {
        self.emit(Op::Select, a, b, condition, 0)
    }

    fn constant(&mut self, literal: u32) -> u32 {
        self.emit(Op::Const, 0, 0, 0, literal)
    }

    fn float_constant(&mut self, f: f32) -> u32 {
        self.constant(ir::from_float(f))
    }

    /// All ones: true, and the mask that inverts.
    fn ones(&mut self) -> u32 {
        self.constant(!0)
    }

    fn invert(&mut self, v: u32) -> u32 {
        let ones = self.ones();
        self.op2(Op::Xor, v, ones)
    }

    fn negate(&mut self, v: u32) -> u32 {
        let inverted = self.invert(v);
        let one = self.constant(1);
        self.op2(Op::Add, inverted, one)
    }

    fn flip_sign(&mut self, v: u32) -> u32 {
        let sign = self.constant(0x8000_0000);
        self.op2(Op::Xor, v, sign)
    }

    /// A copy, which later stores to the original do not change.
    fn copy(&mut self, v: u32) -> u32 {
        self.op2(Op::Or, v, v)
    }

    fn too_long(&self) -> Result {
        if self.p.inst.len() > ir::MAX {
            return unsupported("shader too long", ir::MAX as u32);
        }
        Ok(())
    }

    /// A local or private variable: one `Op::Var` for each of its scalars.
    fn variable(&mut self, w: &[u32]) -> Result {
        let ty = self.id(w[1])?.pointee;
        let n = self.flat(ty);
        if n == 0 {
            return unsupported("local variable too large or of an unsupported type", w[2]);
        }
        let mut vars = Vec::with_capacity(n);
        for c in 0..n {
            let initial = match w.get(4) {
                Some(&init) => self.comp(init, c)?,
                None => self.zero,
            };
            vars.push(self.op1(Op::Var, initial));
        }
        let id = self.id_mut(w[2])?;
        id.kind = Kind::Variable(vars);
        id.ty = ty;
        self.too_long()
    }

    /// `gl_VertexIndex` or `gl_InstanceIndex`: what the hardware counts, plus
    /// where the draw started.
    fn index_input(&mut self, at: usize, which: u32) -> Result {
        let w = self.instruction_at(at)?;
        let ty = self.id(w[1])?.pointee;
        if self.flat(ty) != 1 {
            return unsupported("unsupported built-in", w[2]);
        }
        let first = ir::SYSTEM_LOCATION * 4 + which;
        let base = self.emit(Op::Input, 0, 0, 0, first);
        let counted = self.emit(Op::Input, 0, 0, 0, first + 2);
        let index = self.op2(Op::Add, counted, base);
        let var = self.op1(Op::Var, index);
        let id = self.id_mut(w[2])?;
        id.kind = Kind::Variable(vec![var]);
        id.ty = ty;
        self.too_long()
    }

    /// An input or output of a graphics stage: a float scalar or vector, or a
    /// vertex shader's built-in block, held in variables like a local one.
    fn interface(&mut self, at: usize, input: bool) -> Result {
        let w = self.instruction_at(at)?;
        let ty = self.id(w[1])?.pointee;
        let n = self.flat(ty);
        let block = !input && self.p.stage == Stage::Vertex && self.id(w[2])?.location.is_none();
        let component = match self.type_op(ty) {
            op::TYPE_VECTOR => self.instruction_at(self.id(ty)?.def.unwrap_or(0))?[2],
            _ => ty,
        };
        if block && n < 4 {
            return unsupported("unsupported built-in outputs", w[2]);
        }
        // attributes may be integers: the vertex fetch hands over their bits
        let attribute = input && self.p.stage == Stage::Vertex;
        let float = self.type_op(component) == op::TYPE_FLOAT;
        let scalar = float || (attribute && self.type_op(component) == op::TYPE_INT);
        if !block && (!(1..=4).contains(&n) || !scalar) {
            return unsupported("only float vectors between stages", w[2]);
        }
        let location = self.id(w[2])?.location.unwrap_or(0);
        let target = !input && self.p.stage == Stage::Fragment;
        let most = if attribute {
            ir::MAX_ATTRIBUTES
        } else if target {
            ir::MAX_TARGETS as u32
        } else {
            ir::MAX_LOCATIONS
        };
        if location >= most {
            return unsupported("unsupported location", location);
        }
        if input && self.p.stage == Stage::Fragment && self.id(w[2])?.flat {
            self.p.flat |= 1 << location;
        }
        let mut vars = Vec::with_capacity(n);
        for c in 0..n {
            let initial = if input {
                self.emit(Op::Input, 0, 0, 0, location * 4 + c as u32)
            } else {
                self.zero
            };
            vars.push(self.op1(Op::Var, initial));
        }
        if !input {
            let slot = match self.p.stage {
                Stage::Vertex if !block => 1 + location,
                Stage::Fragment => location,
                _ => 0,
            };
            // of the block, only the position goes anywhere
            self.outputs.push((slot, vars[..n.min(4)].to_vec()));
        }
        let id = self.id_mut(w[2])?;
        id.kind = Kind::Variable(vars);
        id.ty = ty;
        self.too_long()
    }

    /// Declarations: constants, decorations, global variables, functions and
    /// labels. Returns the entry point's OpFunction.
    fn declarations(&mut self) -> Result<usize> {
        let mut entry = None;
        let mut shared = 0;
        let mut constants = Vec::new();
        let mut privates = Vec::new();
        let mut inputs = Vec::new();
        let mut indices = Vec::new();
        let mut outputs = Vec::new();
        let mut in_function = false;
        let mut workgroup_size = None;

        let mut at = 5;
        while at < self.w.len() {
            let w = self.instruction_at(at)?;
            match w[0] & 0xFFFF {
                op::ENTRY_POINT => {
                    self.p.stage = match w[1] {
                        EXECUTION_MODEL_COMPUTE => Stage::Compute,
                        EXECUTION_MODEL_FRAGMENT => Stage::Fragment,
                        EXECUTION_MODEL_VERTEX => Stage::Vertex,
                        model => return unsupported("unsupported shader stage", model),
                    };
                    self.entry_point = w[2];
                }
                op::EXECUTION_MODE if w[2] == EXECUTION_MODE_LOCAL_SIZE => {
                    self.p.local = [w[3], w[4], w[5]];
                }
                op::DECORATE => match w[2] {
                    DECORATION_BINDING => self.id_mut(w[1])?.binding = Some(w[3]),
                    DECORATION_DESCRIPTOR_SET => self.id_mut(w[1])?.set = w[3],
                    DECORATION_ARRAY_STRIDE => {
                        if w[3] % 4 != 0 {
                            return unsupported("unsupported array stride", w[3]);
                        }
                        self.id_mut(w[1])?.stride = w[3];
                    }
                    DECORATION_BUILT_IN => self.id_mut(w[1])?.builtin = Some(w[3]),
                    DECORATION_LOCATION => self.id_mut(w[1])?.location = Some(w[3]),
                    DECORATION_FLAT => self.id_mut(w[1])?.flat = true,
                    DECORATION_SPEC_ID => self.id_mut(w[1])?.spec_id = Some(w[3]),
                    _ => {}
                },
                op::MEMBER_DECORATE => {
                    let member = self.members.entry((w[1], w[2])).or_default();
                    match w[3] {
                        DECORATION_ROW_MAJOR => member.row_major = true,
                        DECORATION_BUILT_IN => member.builtin = Some(w[4]),
                        DECORATION_OFFSET => member.offset = w[4],
                        DECORATION_MATRIX_STRIDE => member.matrix_stride = w[4] / 4,
                        _ => {}
                    }
                }
                op::TYPE_INT | op::TYPE_FLOAT if w[2] != 32 => {
                    return unsupported("only 32-bit types", w[2]);
                }
                op::TYPE_INT
                | op::TYPE_FLOAT
                | op::TYPE_BOOL
                | op::TYPE_IMAGE
                | op::TYPE_SAMPLED_IMAGE
                | op::TYPE_STRUCT
                | op::TYPE_RUNTIME_ARRAY
                | op::TYPE_VECTOR
                | op::TYPE_ARRAY
                | op::TYPE_MATRIX => self.id_mut(w[1])?.def = Some(at),
                op::TYPE_POINTER => self.id_mut(w[1])?.pointee = w[3],
                op::CONSTANT
                | op::CONSTANT_TRUE
                | op::CONSTANT_FALSE
                | op::CONSTANT_COMPOSITE
                | op::CONSTANT_NULL
                | op::SPEC_CONSTANT
                | op::SPEC_CONSTANT_TRUE
                | op::SPEC_CONSTANT_FALSE
                | op::SPEC_CONSTANT_COMPOSITE
                | op::SPEC_CONSTANT_OP
                | op::UNDEF
                    if !in_function =>
                {
                    let kind = w[0] & 0xFFFF;
                    let spec_id = self.id(w[2])?.spec_id;
                    let given = spec_id.and_then(|id| {
                        let found = self.specialization.iter().find(|&&(n, _)| n == id);
                        found.map(|&(_, value)| value)
                    });
                    let literal = match kind {
                        op::CONSTANT | op::SPEC_CONSTANT if w.len() == 4 => {
                            Some(given.unwrap_or(w[3]))
                        }
                        op::CONSTANT_TRUE | op::SPEC_CONSTANT_TRUE => {
                            Some(if given == Some(0) { 0 } else { !0 })
                        }
                        op::CONSTANT_FALSE | op::SPEC_CONSTANT_FALSE => {
                            Some(if given.unwrap_or(0) != 0 { !0 } else { 0 })
                        }
                        op::CONSTANT | op::SPEC_CONSTANT => {
                            return unsupported("unsupported constant", w[2]);
                        }
                        op::SPEC_CONSTANT_OP => Some(self.fold(w)?),
                        op::CONSTANT_COMPOSITE | op::SPEC_CONSTANT_COMPOSITE => {
                            let entry = self.id_mut(w[2])?;
                            entry.def = Some(at);
                            if entry.builtin == Some(BUILT_IN_WORKGROUP_SIZE) {
                                workgroup_size = Some(at);
                            }
                            None
                        }
                        _ => None,
                    };
                    self.id_mut(w[2])?.constant = literal;
                    constants.push(at);
                }
                op::VARIABLE if !in_function => {
                    let storage = w[3];
                    let pointee = self.id(w[1])?.pointee;
                    let builtin = self.id(w[2])?.builtin;
                    // the set and the binding make one number
                    let set = self.id(w[2])?.set as usize;
                    let binding = match self.id(w[2])?.binding {
                        Some(b) if set == 0 && (b as usize) < ir::PUSH_BUFFER => Some(b),
                        Some(b) if set < ir::SETS && (b as usize) < ir::SET_BINDINGS => {
                            Some((set * ir::SET_BINDINGS) as u32 + b)
                        }
                        Some(b) => return unsupported("descriptor set or binding too high", b),
                        None => None,
                    };
                    let location = self.id(w[2])?.location;
                    let fragment = self.p.stage == Stage::Fragment;
                    let vertex = self.p.stage == Stage::Vertex;
                    // gl_PerVertex: the block of built-in outputs, position first
                    let per_vertex = self.members.get(&(pointee, 0)).and_then(|m| m.builtin)
                        == Some(BUILT_IN_POSITION);
                    let kind = match (storage, builtin) {
                        (
                            STORAGE_CLASS_INPUT,
                            Some(b @ (BUILT_IN_VERTEX_INDEX | BUILT_IN_INSTANCE_INDEX)),
                        ) if vertex => {
                            indices.push((at, u32::from(b == BUILT_IN_INSTANCE_INDEX)));
                            None
                        }
                        (STORAGE_CLASS_INPUT, None)
                            if (fragment || vertex) && location.is_some() =>
                        {
                            inputs.push(at);
                            None
                        }
                        (STORAGE_CLASS_OUTPUT, None)
                            if (fragment
                                && location.is_some_and(|l| l < ir::MAX_TARGETS as u32))
                                || (vertex && (location.is_some() || per_vertex)) =>
                        {
                            outputs.push(at);
                            None
                        }
                        (STORAGE_CLASS_PRIVATE, _) => {
                            privates.push(at);
                            None
                        }
                        (STORAGE_CLASS_WORKGROUP, _) => {
                            let size = self.natural_size(pointee, 0);
                            if size == 0 || shared + size > ir::MAX_SHARED {
                                return unsupported("unsupported shared variable", w[2]);
                            }
                            shared += size;
                            Some(Kind::Shared(shared - size))
                        }
                        (STORAGE_CLASS_INPUT, Some(BUILT_IN_GLOBAL_INVOCATION_ID)) => {
                            Some(Kind::IdVector(0))
                        }
                        (STORAGE_CLASS_INPUT, Some(BUILT_IN_LOCAL_INVOCATION_ID)) => {
                            Some(Kind::IdVector(3))
                        }
                        (STORAGE_CLASS_INPUT, Some(BUILT_IN_WORKGROUP_ID)) => {
                            Some(Kind::IdVector(6))
                        }
                        (STORAGE_CLASS_INPUT, Some(BUILT_IN_LOCAL_INVOCATION_INDEX)) => {
                            Some(Kind::LocalIndex)
                        }
                        (STORAGE_CLASS_UNIFORM | STORAGE_CLASS_STORAGE_BUFFER, _)
                            if binding.is_some_and(|b| (b as usize) < ir::PUSH_BUFFER)
                                && self.type_op(pointee) == op::TYPE_STRUCT =>
                        {
                            binding.map(Kind::Buffer)
                        }
                        (STORAGE_CLASS_UNIFORM_CONSTANT, _)
                            if fragment && self.sampled_2d(pointee) =>
                        {
                            let Some(binding) = binding else {
                                return unsupported("texture without a binding", w[2]);
                            };
                            // it gets a unit when first sampled: one declared and
                            // never used needs no descriptor
                            Some(Kind::Texture(binding))
                        }
                        (STORAGE_CLASS_PUSH_CONSTANT, _) => {
                            Some(Kind::Buffer(ir::PUSH_BUFFER as u32))
                        }
                        _ => return unsupported("unsupported global variable", w[2]),
                    };
                    if let Some(kind) = kind {
                        let id = self.id_mut(w[2])?;
                        id.kind = kind;
                        id.ty = pointee;
                    }
                }
                op::FUNCTION => {
                    in_function = true;
                    self.id_mut(w[2])?.def = Some(at);
                    if w[2] == self.entry_point {
                        entry = Some(at);
                    }
                }
                op::FUNCTION_END => in_function = false,
                op::LABEL => self.define(w[1], Kind::Label(at))?,
                op::PHI => self.phis.push(Phi {
                    at,
                    vars: Vec::new(),
                }),
                _ => {}
            }
            at += w.len();
        }

        // a WorkgroupSize constant, how it is specialized, overrides LocalSize
        if let Some(at) = workgroup_size {
            let w = self.instruction_at(at)?;
            for (axis, &part) in w[3..].iter().take(3).enumerate() {
                let Some(size) = self.id(part)?.constant else {
                    return unsupported("unsupported workgroup size", part);
                };
                self.p.local[axis] = size;
            }
        }

        let local = self.p.local;
        if self.p.stage == Stage::Compute
            && (local.iter().any(|&n| n == 0 || n > ir::MAX_LOCAL)
                || self.p.invocations() > u64::from(ir::MAX_LOCAL))
        {
            return unsupported("unsupported workgroup size", local[0]);
        }
        let Some(entry) = entry else {
            return unsupported("no function", 0);
        };
        if shared != 0 {
            self.p.shared = shared.next_power_of_two(); // so indices wrap
        }

        // Values that must be visible everywhere come before any control flow.
        self.zero = self.constant(0);
        for at in constants {
            self.declare_constant(at)?;
            self.too_long()?;
        }
        for at in privates {
            let w = self.instruction_at(at)?;
            self.variable(w)?;
        }
        for at in inputs {
            self.interface(at, true)?;
        }
        for (at, which) in indices {
            self.index_input(at, which)?;
        }
        for at in outputs {
            self.interface(at, false)?;
        }
        for i in 0..self.phis.len() {
            let w = self.instruction_at(self.phis[i].at)?;
            let width = self.flat(w[1]);
            if width == 0 {
                return unsupported("unsupported phi", w[2]);
            }
            let zero = self.zero;
            self.phis[i].vars = (0..width).map(|_| self.op1(Op::Var, zero)).collect();
            self.too_long()?;
        }
        Ok(entry)
    }

    /// Whether a type is a sampled image this can sample: two-dimensional, not
    /// an array, one sample per texel, not a depth comparison.
    fn sampled_2d(&self, ty: u32) -> bool {
        let words = |ty: u32| {
            let def = self.id(ty).ok().and_then(|id| id.def);
            def.and_then(|at| self.instruction_at(at).ok())
        };
        let Some(&[first, _, image]) = words(ty) else {
            return false;
        };
        first & 0xFFFF == op::TYPE_SAMPLED_IMAGE
            && matches!(words(image), Some(&[_, _, _, DIM_2D, depth, 0, 0, ..]) if depth != 1)
    }

    /// The value of an OpSpecConstantOp: [type, result, opcode, operands].
    /// Scalar integer and boolean operations only.
    fn fold(&self, w: &[u32]) -> Result<u32> {
        let [_, _, _, opcode, operands @ ..] = w else {
            return unsupported("truncated specialization operation", w.len() as u32);
        };
        let value = |id: u32| match self.id(id)?.constant {
            Some(v) => Ok(v),
            None => unsupported("unsupported specialization operand", id),
        };
        // one component of a constant vector, as in gl_WorkGroupSize.x
        if *opcode == op::COMPOSITE_EXTRACT
            && let [composite, index] = operands
            && let Some(def) = self.id(*composite)?.def
        {
            let parts = self.instruction_at(def)?;
            return match parts.get(3 + *index as usize) {
                Some(&part) => value(part),
                None => unsupported("specialization index out of range", *index),
            };
        }
        let mut x = [0; 3];
        for (slot, &id) in x.iter_mut().zip(operands) {
            *slot = value(id)?;
        }
        let [a, b, c] = x;
        let boolean = |yes: bool| if yes { !0 } else { 0 };
        let (sa, sb) = (a as i32, b as i32);
        Ok(match *opcode {
            op::S_NEGATE => a.wrapping_neg(),
            op::NOT | op::LOGICAL_NOT => !a,
            op::I_ADD => a.wrapping_add(b),
            op::I_SUB => a.wrapping_sub(b),
            op::I_MUL => a.wrapping_mul(b),
            op::U_DIV => a.checked_div(b).unwrap_or(0),
            op::U_MOD => a.checked_rem(b).unwrap_or(0),
            op::S_DIV => sa.checked_div(sb).unwrap_or(0) as u32,
            op::S_REM => sa.checked_rem(sb).unwrap_or(0) as u32,
            op::S_MOD => {
                let r = sa.checked_rem(sb).unwrap_or(0);
                (if r != 0 && (r < 0) != (sb < 0) {
                    r + sb
                } else {
                    r
                }) as u32
            }
            op::SHIFT_LEFT_LOGICAL => a.wrapping_shl(b),
            op::SHIFT_RIGHT_LOGICAL => a.wrapping_shr(b),
            op::SHIFT_RIGHT_ARITHMETIC => sa.wrapping_shr(b) as u32,
            op::BITWISE_AND | op::LOGICAL_AND => a & b,
            op::BITWISE_OR | op::LOGICAL_OR => a | b,
            op::BITWISE_XOR | op::LOGICAL_NOT_EQUAL => a ^ b,
            op::LOGICAL_EQUAL => !(a ^ b),
            op::I_EQUAL => boolean(a == b),
            op::I_NOT_EQUAL => boolean(a != b),
            op::U_LESS_THAN => boolean(a < b),
            op::S_LESS_THAN => boolean(sa < sb),
            op::U_GREATER_THAN => boolean(a > b),
            op::S_GREATER_THAN => boolean(sa > sb),
            op::U_LESS_THAN_EQUAL => boolean(a <= b),
            op::S_LESS_THAN_EQUAL => boolean(sa <= sb),
            op::U_GREATER_THAN_EQUAL => boolean(a >= b),
            op::S_GREATER_THAN_EQUAL => boolean(sa >= sb),
            op::SELECT => {
                if a != 0 {
                    b
                } else {
                    c
                }
            }
            _ => return unsupported("unsupported specialization operation", *opcode),
        })
    }

    fn declare_constant(&mut self, at: usize) -> Result {
        let w = self.instruction_at(at)?;
        let (kind, ty, id) = (w[0] & 0xFFFF, w[1], w[2]);

        if let Some(literal) = self.id(id)?.constant {
            let v = self.constant(literal);
            return self.define_scalar(id, v);
        }
        // composites too large to be values stay undefined and fail if used
        let n = self.flat(ty);
        if n == 0 {
            return Ok(());
        }
        let mut scalars = Vec::with_capacity(n);
        if kind == op::CONSTANT_COMPOSITE || kind == op::SPEC_CONSTANT_COMPOSITE {
            for &member in &w[3..] {
                if let Kind::Value(v) = &self.id(member)?.kind {
                    scalars.extend_from_slice(&v[..v.len().min(n - scalars.len())]);
                }
            }
        } else {
            scalars.resize(n, self.zero);
        }
        if scalars.len() != n {
            return Ok(());
        }
        self.define_value(id, scalars)?;
        self.id_mut(id)?.ty = ty;
        Ok(())
    }
}

fn run(words: &[u32], specialization: &[(u32, u32)]) -> Result<Program> {
    if words.len() < 5 || words[0] != MAGIC {
        return unsupported("not a SPIR-V module", 0);
    }
    if words[3] > MAX_IDS {
        return unsupported("too many ids", words[3]);
    }
    let mut t = Translator {
        w: words,
        specialization,
        ids: vec![Id::default(); words[3] as usize],
        p: Program::default(),
        zero: 0,
        entry_point: 0,
        depth: 0,
        blocks: 0,
        frame: flow::Frame::default(),
        innermost: flow::Breakable::default(),
        members: HashMap::new(),
        phis: Vec::new(),
        outputs: Vec::new(),
    };
    let entry = t.declarations()?;
    t.function_body(entry)?;
    for (slot, vars) in std::mem::take(&mut t.outputs) {
        for (c, value) in vars.into_iter().enumerate() {
            t.emit(Op::Output, value, 0, 0, slot * 4 + c as u32);
        }
    }
    t.too_long()?;
    Ok(t.p.without_dead())
}

/// Translates a module. The error says what was not supported.
pub fn translate(words: &[u32]) -> std::result::Result<Program, String> {
    translate_specialized(words, &[])
}

/// As `translate`, with `(constant id, value)` pairs for the specialization
/// constants; the others keep their defaults. Ids the module does not have are
/// ignored.
pub fn translate_specialized(
    words: &[u32],
    specialization: &[(u32, u32)],
) -> std::result::Result<Program, String> {
    // A malformed module must not take the application down: operands are
    // indexed directly, and a short instruction ends up here.
    crate::dump::write("shader.spv", || crate::dump::bytes(words));
    let result = std::panic::catch_unwind(|| run(words, specialization))
        .unwrap_or_else(|_| unsupported("malformed SPIR-V module", 0));
    crate::dump::write("ir.txt", || match &result {
        Ok(program) => format!("{program:#?}\n").into_bytes(),
        Err(e) => format!("refused: {e}\n").into_bytes(),
    });
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instruction(words: &mut Vec<u32>, opcode: u32, operands: &[u32]) {
        words.push((operands.len() as u32 + 1) << 16 | opcode);
        words.extend_from_slice(operands);
    }

    /// Eight levels of structs with 1000 members each: 10^24 members in all.
    #[test]
    fn a_huge_nested_type_is_refused_quickly() {
        let mut words = vec![MAGIC, 0x10000, 0, 16, 0];
        instruction(&mut words, op::TYPE_INT, &[1, 32, 0]);
        for id in 2..10 {
            let mut operands = vec![id];
            operands.resize(1001, id - 1);
            instruction(&mut words, op::TYPE_STRUCT, &operands);
        }
        instruction(
            &mut words,
            op::TYPE_POINTER,
            &[10, STORAGE_CLASS_WORKGROUP, 9],
        );
        instruction(&mut words, op::VARIABLE, &[10, 11, STORAGE_CLASS_WORKGROUP]);
        assert_eq!(
            translate(&words).unwrap_err(),
            "unsupported shared variable (11)"
        );
    }
}
