//! Arithmetic, logic, composites, matrices and the GLSL.std.450 instructions.

use super::numbers::{glsl, op};
use super::{Kind, MAX_FLAT, Result, Translator, unsupported};
use crate::ir::Op;

impl Translator<'_> {
    /// One non-branching instruction inside a function.
    pub(super) fn instruction(&mut self, at: usize, w: &[u32]) -> Result {
        let opcode = w[0] & 0xFFFF;
        if self.atomic(opcode, w)? || self.core_builtin(opcode, w)? {
            return Ok(());
        }
        match opcode {
            op::CONTROL_BARRIER | op::MEMORY_BARRIER => self.barrier(opcode, w),
            op::LINE | op::NO_LINE => Ok(()),
            op::PHI => {
                let Some(phi) = self.phis.iter().find(|phi| phi.at == at) else {
                    return Ok(());
                };
                let r = phi.vars.clone().into_iter().map(|v| self.copy(v)).collect();
                self.define_value(w[2], r)
            }
            op::VARIABLE => self.variable(w),
            op::ACCESS_CHAIN | op::IN_BOUNDS_ACCESS_CHAIN => self.access_chain(w),
            op::LOAD => self.load(w),
            op::STORE => self.store(w),
            op::EXT_INST => self.extended(w),
            op::IMAGE_SAMPLE_IMPLICIT_LOD => self.sample(w),
            _ => {
                if self.composite(opcode, w)? || self.matrix(opcode, w)? {
                    return Ok(());
                }
                // result = f(operands), one scalar at a time
                let n = self.flat(w[1]);
                if n == 0 {
                    return unsupported("unsupported result type", opcode);
                }
                let mut r = Vec::with_capacity(n);
                for c in 0..n {
                    r.push(self.componentwise(opcode, w, c)?);
                }
                self.define_value(w[2], r)
            }
        }
    }

    /// `texture(sampler2D, vec2)`: [op, type, result, image, coordinate], and
    /// with a bias [.., operand mask, bias].
    fn sample(&mut self, w: &[u32]) -> Result {
        // a bias is the only image operand (mask 1) there may be
        if w.len() != 5 && !(w.len() == 7 && w[5] == 1) {
            return unsupported("unsupported image operands", w[0] >> 16);
        }
        let bias = match w.get(6) {
            None => None,
            Some(&id) => {
                let Kind::Value(value) = &self.id(id)?.kind else {
                    return unsupported("unsupported bias", id);
                };
                let &[value] = value.as_slice() else {
                    return unsupported("unsupported bias", id);
                };
                Some(value)
            }
        };
        let Kind::Texture(binding) = self.id(w[3])?.kind else {
            return unsupported("unsupported sampled image", w[3]);
        };
        let unit = match self.p.textures.iter().position(|&b| b == binding) {
            Some(unit) => unit,
            None => {
                if self.p.textures.len() == crate::ir::MAX_TEXTURES {
                    return unsupported("too many textures", w[3]);
                }
                self.p.textures.push(binding);
                self.p.textures.len() - 1
            }
        } as u32;
        let Kind::Value(at) = &self.id(w[4])?.kind else {
            return unsupported("unsupported texture coordinate", w[4]);
        };
        let &[u, v] = at.as_slice() else {
            return unsupported("unsupported texture coordinate", w[4]);
        };
        let r = (0..4)
            .map(|c| match bias {
                None => self.emit(Op::Sample, u, v, 0, unit * 4 + c),
                Some(bias) => self.emit(Op::SampleBias, u, v, bias, unit * 4 + c),
            })
            .collect();
        self.define_value(w[2], r)
    }

    /// Signed comparison is unsigned comparison with the sign bits flipped.
    pub(super) fn less_than(&mut self, a: u32, b: u32, signed: bool) -> u32 {
        let (a, b) = if signed {
            (self.flip_sign(a), self.flip_sign(b))
        } else {
            (a, b)
        };
        self.op2(Op::Ult, a, b)
    }

    /// Copies of the sign bit fill the positions the logical shift leaves empty.
    pub(super) fn arithmetic_shift(&mut self, a: u32, b: u32) -> u32 {
        let zero = self.constant(0);
        let negative = self.less_than(a, zero, true);
        let flipped = self.op2(Op::Xor, a, negative);
        let shifted = self.op2(Op::Shr, flipped, b);
        self.op2(Op::Xor, shifted, negative)
    }

    /// As Intel does it: a reciprocal and a multiply, within the 2.5 ULP allowed.
    pub(super) fn divide(&mut self, a: u32, b: u32) -> u32 {
        let inverse = self.op1(Op::Inv, b);
        self.op2(Op::Fmul, a, inverse)
    }

    /// Signed division through the unsigned one, on the magnitudes. SPIR-V has
    /// two remainders: SRem takes the sign of a, SMod the sign of b.
    fn signed_divide(&mut self, a: u32, b: u32, opcode: u32) -> u32 {
        let zero = self.constant(0);
        let a_negative = self.less_than(a, zero, true);
        let b_negative = self.less_than(b, zero, true);
        let minus_a = self.negate(a);
        let x = self.select(a_negative, minus_a, a);
        let minus_b = self.negate(b);
        let y = self.select(b_negative, minus_b, b);
        if opcode == op::S_DIV {
            let q = self.op2(Op::Udiv, x, y);
            let signs = self.op2(Op::Xor, a_negative, b_negative);
            let minus_q = self.negate(q);
            return self.select(signs, minus_q, q);
        }
        let r = self.op2(Op::Urem, x, y);
        let minus_r = self.negate(r);
        let r = self.select(a_negative, minus_r, r);
        if opcode == op::S_REM {
            return r;
        }
        let exact = self.op2(Op::Ieq, r, zero);
        let inexact = self.invert(exact);
        let signs = self.op2(Op::Xor, a_negative, b_negative);
        let differs = self.op2(Op::And, inexact, signs);
        let adjusted = self.op2(Op::Add, r, b);
        self.select(differs, adjusted, r)
    }

    /// `a + -b`
    pub(super) fn fsub(&mut self, a: u32, b: u32) -> u32 {
        let minus_b = self.flip_sign(b);
        self.op2(Op::Fadd, a, minus_b)
    }

    /// Component c of the result of an arithmetic or logical instruction.
    fn componentwise(&mut self, opcode: u32, w: &[u32], c: usize) -> Result<u32> {
        let a = self.comp(w[3], c)?;
        match opcode {
            op::S_NEGATE => return Ok(self.negate(a)),
            op::F_NEGATE => return Ok(self.flip_sign(a)),
            op::CONVERT_S_TO_F => return Ok(self.op1(Op::I2f, a)),
            op::CONVERT_U_TO_F => return Ok(self.op1(Op::U2f, a)),
            op::CONVERT_F_TO_U => return Ok(self.op1(Op::F2u, a)),
            op::CONVERT_F_TO_S => return Ok(self.op1(Op::F2i, a)),
            op::NOT | op::LOGICAL_NOT => return Ok(self.invert(a)),
            op::BITCAST => return Ok(a),
            // every variant may be the fine one
            op::DPDX | op::DPDX_FINE | op::DPDX_COARSE => return Ok(self.op1(Op::Dpdx, a)),
            op::DPDY | op::DPDY_FINE | op::DPDY_COARSE => return Ok(self.op1(Op::Dpdy, a)),
            op::FWIDTH | op::FWIDTH_FINE | op::FWIDTH_COARSE => {
                let mask = self.constant(0x7FFF_FFFF);
                let x = self.op1(Op::Dpdx, a);
                let x = self.op2(Op::And, x, mask);
                let y = self.op1(Op::Dpdy, a);
                let y = self.op2(Op::And, y, mask);
                return Ok(self.op2(Op::Fadd, x, y));
            }
            _ => {}
        }
        if w.len() < 5 {
            return unsupported("unsupported SPIR-V opcode", opcode);
        }
        let b = self.comp(w[4], c)?;
        let v = match opcode {
            op::I_ADD => self.op2(Op::Add, a, b),
            op::I_SUB => {
                let minus_b = self.negate(b);
                self.op2(Op::Add, a, minus_b)
            }
            op::I_MUL => self.op2(Op::Mul, a, b),
            op::BITWISE_AND | op::LOGICAL_AND => self.op2(Op::And, a, b),
            op::BITWISE_OR | op::LOGICAL_OR => self.op2(Op::Or, a, b),
            op::BITWISE_XOR | op::LOGICAL_NOT_EQUAL => self.op2(Op::Xor, a, b),
            op::LOGICAL_EQUAL => {
                let differ = self.op2(Op::Xor, a, b);
                self.invert(differ)
            }
            op::SHIFT_LEFT_LOGICAL => self.op2(Op::Shl, a, b),
            op::SHIFT_RIGHT_LOGICAL => self.op2(Op::Shr, a, b),
            op::SHIFT_RIGHT_ARITHMETIC => self.arithmetic_shift(a, b),
            op::I_EQUAL => self.op2(Op::Ieq, a, b),
            op::I_NOT_EQUAL => {
                let equal = self.op2(Op::Ieq, a, b);
                self.invert(equal)
            }
            op::U_LESS_THAN => self.less_than(a, b, false),
            op::S_LESS_THAN => self.less_than(a, b, true),
            op::U_GREATER_THAN => self.less_than(b, a, false),
            op::S_GREATER_THAN => self.less_than(b, a, true),
            op::U_LESS_THAN_EQUAL | op::S_LESS_THAN_EQUAL => {
                let greater = self.less_than(b, a, opcode == op::S_LESS_THAN_EQUAL);
                self.invert(greater)
            }
            op::U_GREATER_THAN_EQUAL | op::S_GREATER_THAN_EQUAL => {
                let less = self.less_than(a, b, opcode == op::S_GREATER_THAN_EQUAL);
                self.invert(less)
            }
            op::F_ADD => self.op2(Op::Fadd, a, b),
            op::F_SUB => self.fsub(a, b),
            op::F_MUL | op::MATRIX_TIMES_SCALAR | op::VECTOR_TIMES_SCALAR => {
                self.op2(Op::Fmul, a, b)
            }
            op::F_DIV => self.divide(a, b),
            op::F_MOD => {
                // a - b * floor(a / b)
                let quotient = self.divide(a, b);
                let floor = self.op1(Op::Floor, quotient);
                let whole = self.op2(Op::Fmul, b, floor);
                self.fsub(a, whole)
            }
            op::U_DIV => self.op2(Op::Udiv, a, b),
            op::U_MOD => self.op2(Op::Urem, a, b),
            op::S_DIV | op::S_REM | op::S_MOD => self.signed_divide(a, b, opcode),
            op::F_ORD_EQUAL => self.op2(Op::Feq, a, b),
            op::F_UNORD_NOT_EQUAL => {
                let equal = self.op2(Op::Feq, a, b);
                self.invert(equal)
            }
            op::F_ORD_NOT_EQUAL => {
                let less = self.op2(Op::Flt, a, b);
                let greater = self.op2(Op::Flt, b, a);
                self.op2(Op::Or, less, greater)
            }
            op::F_ORD_LESS_THAN => self.op2(Op::Flt, a, b),
            op::F_ORD_GREATER_THAN => self.op2(Op::Flt, b, a),
            op::F_ORD_LESS_THAN_EQUAL => {
                let less = self.op2(Op::Flt, a, b);
                let equal = self.op2(Op::Feq, a, b);
                self.op2(Op::Or, less, equal)
            }
            op::F_ORD_GREATER_THAN_EQUAL => {
                let greater = self.op2(Op::Flt, b, a);
                let equal = self.op2(Op::Feq, a, b);
                self.op2(Op::Or, greater, equal)
            }
            // a chooses between b and the third operand
            op::SELECT => {
                let otherwise = self.comp(w[5], c)?;
                self.select(a, b, otherwise)
            }
            _ => return unsupported("unsupported SPIR-V opcode", opcode),
        };
        Ok(v)
    }

    /// The componentwise GLSL.std.450 instructions, on one component.
    fn extended_scalar(&mut self, what: u32, a: u32, b: u32, c: u32) -> Result<u32> {
        // b if `b < a` (or `a < b`), else a
        let pick = |t: &mut Self, a: u32, b: u32, less: u32| t.select(less, b, a);
        Ok(match what {
            glsl::F_ABS => {
                let mask = self.constant(0x7FFF_FFFF);
                self.op2(Op::And, a, mask)
            }
            glsl::S_ABS => {
                let zero = self.constant(0);
                let negative = self.less_than(a, zero, true);
                let minus = self.negate(a);
                self.select(negative, minus, a)
            }
            glsl::U_MIN | glsl::S_MIN => {
                let less = self.less_than(b, a, what == glsl::S_MIN);
                pick(self, a, b, less)
            }
            glsl::U_MAX | glsl::S_MAX => {
                let less = self.less_than(a, b, what == glsl::S_MAX);
                pick(self, a, b, less)
            }
            glsl::F_MIN => {
                let less = self.op2(Op::Flt, b, a);
                pick(self, a, b, less)
            }
            glsl::F_MAX => {
                let less = self.op2(Op::Flt, a, b);
                pick(self, a, b, less)
            }
            glsl::U_CLAMP | glsl::S_CLAMP => {
                let signed = what == glsl::S_CLAMP;
                let below = self.less_than(a, b, signed);
                let low = pick(self, a, b, below);
                let above = self.less_than(c, low, signed);
                pick(self, low, c, above)
            }
            glsl::F_CLAMP => {
                let below = self.op2(Op::Flt, a, b);
                let low = pick(self, a, b, below);
                let above = self.op2(Op::Flt, c, low);
                pick(self, low, c, above)
            }
            glsl::FLOOR => self.op1(Op::Floor, a),
            glsl::CEIL => {
                let minus = self.flip_sign(a);
                let floor = self.op1(Op::Floor, minus);
                self.flip_sign(floor)
            }
            glsl::TRUNC => self.op1(Op::Trunc, a),
            glsl::ROUND | glsl::ROUND_EVEN => self.op1(Op::Round, a),
            glsl::FRACT => self.op1(Op::Fract, a),
            glsl::SQRT => self.op1(Op::Sqrt, a),
            glsl::INVERSE_SQRT => self.op1(Op::Rsq, a),
            glsl::SIN => self.op1(Op::Sin, a),
            glsl::COS => self.op1(Op::Cos, a),
            glsl::TAN => {
                let sin = self.op1(Op::Sin, a);
                let cos = self.op1(Op::Cos, a);
                self.divide(sin, cos)
            }
            glsl::POW => self.op2(Op::Pow, a, b),
            glsl::EXP2 => self.op1(Op::Exp2, a),
            glsl::LOG2 => self.op1(Op::Log2, a),
            glsl::EXP => {
                let log2_e = self.float_constant(std::f32::consts::LOG2_E);
                let scaled = self.op2(Op::Fmul, a, log2_e);
                self.op1(Op::Exp2, scaled)
            }
            glsl::LOG => {
                let log = self.op1(Op::Log2, a);
                let ln_2 = self.float_constant(std::f32::consts::LN_2);
                self.op2(Op::Fmul, log, ln_2)
            }
            glsl::RADIANS => {
                let factor = self.float_constant(std::f32::consts::PI / 180.0);
                self.op2(Op::Fmul, a, factor)
            }
            glsl::DEGREES => {
                let factor = self.float_constant(180.0 / std::f32::consts::PI);
                self.op2(Op::Fmul, a, factor)
            }
            glsl::FMA => {
                let product = self.op2(Op::Fmul, a, b);
                self.op2(Op::Fadd, product, c)
            }
            glsl::F_MIX => {
                let span = self.fsub(b, a);
                let part = self.op2(Op::Fmul, span, c);
                self.op2(Op::Fadd, a, part)
            }
            glsl::STEP => {
                // b < a ? 0 : 1
                let below = self.op2(Op::Flt, b, a);
                let zero = self.constant(0);
                let one = self.float_constant(1.0);
                self.select(below, zero, one)
            }
            glsl::F_SIGN => {
                let zero = self.constant(0);
                let negative = self.op2(Op::Flt, a, zero);
                let minus_one = self.float_constant(-1.0);
                let r = self.select(negative, minus_one, zero);
                let positive = self.op2(Op::Flt, zero, a);
                let one = self.float_constant(1.0);
                self.select(positive, one, r)
            }
            glsl::S_SIGN => {
                let zero = self.constant(0);
                let negative = self.less_than(a, zero, true);
                let minus_one = self.ones();
                let r = self.select(negative, minus_one, zero);
                let positive = self.less_than(zero, a, true);
                let one = self.constant(1);
                self.select(positive, one, r)
            }
            _ => return unsupported("unsupported extended instruction", what),
        })
    }

    pub(super) fn dot(&mut self, a: &[u32], b: &[u32]) -> u32 {
        let mut sum = self.op2(Op::Fmul, a[0], b[0]);
        for (&a, &b) in a.iter().zip(b).skip(1) {
            let product = self.op2(Op::Fmul, a, b);
            sum = self.op2(Op::Fadd, sum, product);
        }
        sum
    }

    /// The GLSL.std.450 instructions supported.
    fn extended(&mut self, w: &[u32]) -> Result {
        if !(6..=8).contains(&w.len()) {
            return unsupported("unsupported extended instruction", w.len() as u32);
        }
        let n = self.width_of(w[1]);
        let m = self.width(w[5])?;
        let what = w[4];
        // some return structs or matrices, wider than any vector
        let flat = self.flat(w[1]);
        if let Some(r) = self.extended_builtin(what, flat, &w[5..])? {
            return self.define_value(w[2], r);
        }
        if n == 0 || m == 0 || m > 4 {
            return unsupported("unsupported extended instruction", what);
        }
        let mut x = [[0; 4]; 3];
        for (values, &operand) in x.iter_mut().zip(&w[5..]) {
            for (c, value) in values.iter_mut().enumerate().take(m) {
                *value = self.comp(operand, c)?;
            }
        }
        let (a, b) = (&x[0][..m], &x[1][..m]);

        // the geometric ones
        let r: Vec<u32> = match what {
            glsl::LENGTH => {
                let square = self.dot(a, a);
                vec![self.op1(Op::Sqrt, square)]
            }
            glsl::DISTANCE => {
                let d: Vec<u32> = (0..m).map(|c| self.fsub(a[c], b[c])).collect();
                let square = self.dot(&d, &d);
                vec![self.op1(Op::Sqrt, square)]
            }
            glsl::NORMALIZE => {
                let square = self.dot(a, a);
                let scale = self.op1(Op::Rsq, square);
                a.iter().map(|&a| self.op2(Op::Fmul, a, scale)).collect()
            }
            glsl::CROSS => {
                if m != 3 {
                    return unsupported("unsupported extended instruction", what);
                }
                (0..3)
                    .map(|c| {
                        let (u, v) = ((c + 1) % 3, (c + 2) % 3);
                        let first = self.op2(Op::Fmul, a[u], b[v]);
                        let second = self.op2(Op::Fmul, a[v], b[u]);
                        self.fsub(first, second)
                    })
                    .collect()
            }
            glsl::REFLECT => {
                // a - 2 dot(b, a) b
                let dot = self.dot(b, a);
                let two = self.float_constant(2.0);
                let twice = self.op2(Op::Fmul, dot, two);
                (0..m)
                    .map(|c| {
                        let part = self.op2(Op::Fmul, twice, b[c]);
                        self.fsub(a[c], part)
                    })
                    .collect()
            }
            _ => {
                let mut r = Vec::with_capacity(n);
                for c in 0..n {
                    let mut y = [0; 3];
                    for (i, &operand) in w[5..].iter().enumerate() {
                        y[i] = self.comp(operand, c)?;
                    }
                    r.push(self.extended_scalar(what, y[0], y[1], y[2])?);
                }
                r
            }
        };
        self.define_value(w[2], r)
    }

    /// The scalar position of a member or element inside a value of a type,
    /// following literal indices.
    fn part_offset(&self, mut ty: u32, indices: &[u32]) -> Result<usize> {
        let mut at = 0;
        for &index in indices {
            let Some(def) = self.id(ty)?.def else {
                return unsupported("unsupported composite", ty);
            };
            if self.type_op(ty) == op::TYPE_STRUCT {
                if index >= (self.w[def] >> 16).saturating_sub(2) {
                    return unsupported("unsupported composite", ty);
                }
                for m in 0..index as usize {
                    at += self.flat(self.w[def + 2 + m]);
                }
                ty = self.w[def + 2 + index as usize];
            } else {
                ty = self.w[def + 2];
                at += self.flat(ty).saturating_mul(index as usize).min(MAX_FLAT);
            }
        }
        Ok(at)
    }

    /// Instructions that take values apart, put them together or reduce them.
    /// Returns false if `opcode` is not one.
    fn composite(&mut self, opcode: u32, w: &[u32]) -> Result<bool> {
        let r: Vec<u32> = match opcode {
            op::COMPOSITE_CONSTRUCT => {
                let mut r = Vec::new();
                for &part in &w[3..] {
                    r.extend(self.comps(part)?);
                    if r.len() > MAX_FLAT {
                        return unsupported("unsupported composite", part);
                    }
                }
                r
            }
            op::COMPOSITE_EXTRACT => {
                let n = self.flat(w[1]);
                let at = self.part_offset(self.id(w[3])?.ty, &w[4..])?;
                let whole = self.comps(w[3])?;
                match whole.get(at..at + n) {
                    Some(part) => part.to_vec(),
                    None => return unsupported("unsupported composite", w[3]),
                }
            }
            op::COMPOSITE_INSERT => {
                let at = self.part_offset(w[1], &w[5..])?;
                let part = self.comps(w[3])?;
                let mut r = self.comps(w[4])?;
                match r.get_mut(at..at + part.len()) {
                    Some(target) => target.copy_from_slice(&part),
                    None => return unsupported("unsupported composite", w[4]),
                }
                r
            }
            op::VECTOR_SHUFFLE => {
                let mut both = self.comps(w[3])?;
                both.extend(self.comps(w[4])?);
                w[5..]
                    .iter()
                    .map(|&n| match n {
                        u32::MAX => Ok(self.zero),
                        n => both
                            .get(n as usize)
                            .copied()
                            .ok_or_else(|| format!("unsupported shuffle ({n})")),
                    })
                    .collect::<Result<_>>()?
            }
            op::VECTOR_EXTRACT_DYNAMIC => {
                let vector = self.comps(w[3])?;
                let index = self.scalar(w[4])?;
                let mut r = vector[0];
                for (c, &value) in vector.iter().enumerate().take(4).skip(1) {
                    let position = self.constant(c as u32);
                    let here = self.op2(Op::Ieq, index, position);
                    r = self.select(here, value, r);
                }
                vec![r]
            }
            op::VECTOR_INSERT_DYNAMIC => {
                let vector = self.comps(w[3])?;
                let value = self.scalar(w[4])?;
                let index = self.scalar(w[5])?;
                vector
                    .iter()
                    .enumerate()
                    .map(|(c, &old)| {
                        let position = self.constant(c as u32);
                        let here = self.op2(Op::Ieq, index, position);
                        self.select(here, value, old)
                    })
                    .collect()
            }
            op::COPY_OBJECT => self.comps(w[3])?,
            op::UNDEF => vec![self.zero; self.flat(w[1])],
            op::DOT => {
                let (a, b) = (self.comps(w[3])?, self.comps(w[4])?);
                if a.len() < 2 || a.len() != b.len() {
                    return unsupported("unsupported dot", opcode);
                }
                vec![self.dot(&a, &b)]
            }
            op::ANY | op::ALL => {
                let v = self.comps(w[3])?;
                let combine = if opcode == op::ANY { Op::Or } else { Op::And };
                let mut r = v[0];
                for &c in &v[1..] {
                    r = self.op2(combine, r, c);
                }
                vec![r]
            }
            _ => return Ok(false),
        };
        if r.is_empty() {
            return unsupported("unsupported composite", opcode);
        }
        self.define_value(w[2], r)?;
        Ok(true)
    }

    /// The products of matrices, stored column after column. Returns false if
    /// `opcode` is not one.
    fn matrix(&mut self, opcode: u32, w: &[u32]) -> Result<bool> {
        if !matches!(
            opcode,
            op::TRANSPOSE
                | op::VECTOR_TIMES_MATRIX
                | op::MATRIX_TIMES_VECTOR
                | op::MATRIX_TIMES_MATRIX
                | op::OUTER_PRODUCT
        ) {
            return Ok(false);
        }
        let failed = || format!("unsupported matrix operation ({opcode})");
        let n = self.flat(w[1]);
        let a = self.comps(w[3])?;
        let b = match w.get(4) {
            Some(&id) => self.comps(id)?,
            None => Vec::new(),
        };
        let (na, nb) = (a.len(), b.len());
        if !(1..=16).contains(&n) || na > 16 || nb > 16 || (nb == 0 && opcode != op::TRANSPOSE) {
            return Err(failed());
        }
        let mut r = vec![0; n];
        match opcode {
            op::TRANSPOSE => {
                let columns = self.type_columns(w[1]).ok_or_else(failed)?;
                let rows = n / columns;
                for c in 0..columns {
                    for k in 0..rows {
                        r[c * rows + k] = *a.get(k * columns + c).ok_or_else(failed)?;
                    }
                }
            }
            op::OUTER_PRODUCT => {
                if n != na * nb {
                    return Err(failed());
                }
                for c in 0..nb {
                    for k in 0..na {
                        r[c * na + k] = self.op2(Op::Fmul, a[k], b[c]);
                    }
                }
            }
            op::VECTOR_TIMES_MATRIX => {
                if n * na != nb {
                    return Err(failed());
                }
                for c in 0..n {
                    r[c] = self.dot(&a, &b[c * na..(c + 1) * na]);
                }
            }
            _ => {
                // rows of the result, and the size shared by the two operands
                let rows = if opcode == op::MATRIX_TIMES_VECTOR {
                    n
                } else {
                    self.flat(self.column_type(w[1]))
                };
                if rows == 0 {
                    return Err(failed());
                }
                let (inner, columns) = (na / rows, n / rows);
                if inner == 0 || inner * rows != na || columns * inner != nb || columns * rows != n
                {
                    return Err(failed());
                }
                for c in 0..columns {
                    for k in 0..rows {
                        let mut sum = self.op2(Op::Fmul, a[k], b[c * inner]);
                        for m in 1..inner {
                            let product = self.op2(Op::Fmul, a[m * rows + k], b[c * inner + m]);
                            sum = self.op2(Op::Fadd, sum, product);
                        }
                        r[c * rows + k] = sum;
                    }
                }
            }
        }
        self.define_value(w[2], r)?;
        Ok(true)
    }

    /// The type of a matrix type's columns.
    fn column_type(&self, matrix: u32) -> u32 {
        self.matrix_word(matrix, 2).unwrap_or(0)
    }

    fn type_columns(&self, matrix: u32) -> Option<usize> {
        self.matrix_word(matrix, 3)
            .map(|n| n as usize)
            .filter(|&n| n > 0)
    }

    fn matrix_word(&self, ty: u32, n: usize) -> Option<u32> {
        let def = self.id(ty).ok()?.def?;
        (self.type_op(ty) == op::TYPE_MATRIX).then(|| self.w[def + n])
    }
}
