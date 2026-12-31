//! Built-ins the hardware has no instruction for, expanded into ones it has:
//! bit operations, float classification and packing, inverse trigonometry,
//! hyperbolics and the matrix determinant and inverse.

use super::numbers::{glsl, op};
use super::{Result, Translator, unsupported};
use crate::ir::Op;

const SIGN: u32 = 0x8000_0000;
const MAGNITUDE: u32 = 0x7FFF_FFFF;
const INFINITY: u32 = 0x7F80_0000;

impl Translator<'_> {
    fn and_k(&mut self, a: u32, k: u32) -> u32 {
        let k = self.constant(k);
        self.op2(Op::And, a, k)
    }

    fn or(&mut self, a: u32, b: u32) -> u32 {
        self.op2(Op::Or, a, b)
    }

    fn add(&mut self, a: u32, b: u32) -> u32 {
        self.op2(Op::Add, a, b)
    }

    fn add_k(&mut self, a: u32, k: u32) -> u32 {
        let k = self.constant(k);
        self.add(a, k)
    }

    fn sub(&mut self, a: u32, b: u32) -> u32 {
        let minus = self.negate(b);
        self.add(a, minus)
    }

    fn shl_k(&mut self, a: u32, k: u32) -> u32 {
        let k = self.constant(k);
        self.op2(Op::Shl, a, k)
    }

    fn shr_k(&mut self, a: u32, k: u32) -> u32 {
        let k = self.constant(k);
        self.op2(Op::Shr, a, k)
    }

    fn fadd(&mut self, a: u32, b: u32) -> u32 {
        self.op2(Op::Fadd, a, b)
    }

    fn fmul(&mut self, a: u32, b: u32) -> u32 {
        self.op2(Op::Fmul, a, b)
    }

    fn fmul_k(&mut self, a: u32, k: f32) -> u32 {
        let k = self.float_constant(k);
        self.fmul(a, k)
    }

    fn fadd_k(&mut self, a: u32, k: f32) -> u32 {
        let k = self.float_constant(k);
        self.fadd(a, k)
    }

    fn is_zero(&mut self, a: u32) -> u32 {
        let zero = self.constant(0);
        self.op2(Op::Ieq, a, zero)
    }

    fn is_nan(&mut self, a: u32) -> u32 {
        let magnitude = self.and_k(a, MAGNITUDE);
        let infinity = self.constant(INFINITY);
        self.op2(Op::Ult, infinity, magnitude)
    }

    fn is_inf(&mut self, a: u32) -> u32 {
        let magnitude = self.and_k(a, MAGNITUDE);
        let infinity = self.constant(INFINITY);
        self.op2(Op::Ieq, magnitude, infinity)
    }

    fn bit_count(&mut self, v: u32) -> u32 {
        // pairs, then nibbles, then the four bytes summed by a multiply
        let half = self.shr_k(v, 1);
        let half = self.and_k(half, 0x5555_5555);
        let v = self.sub(v, half);
        let high = self.shr_k(v, 2);
        let high = self.and_k(high, 0x3333_3333);
        let low = self.and_k(v, 0x3333_3333);
        let v = self.add(low, high);
        let high = self.shr_k(v, 4);
        let v = self.add(v, high);
        let v = self.and_k(v, 0x0F0F_0F0F);
        let ones = self.constant(0x0101_0101);
        let v = self.op2(Op::Mul, v, ones);
        self.shr_k(v, 24)
    }

    /// The position of the highest one bit, or -1.
    fn highest_bit(&mut self, v: u32) -> u32 {
        let mut v = v;
        for shift in [1, 2, 4, 8, 16] {
            let part = self.shr_k(v, shift);
            v = self.or(v, part);
        }
        let count = self.bit_count(v);
        self.add_k(count, !0)
    }

    fn bit_reverse(&mut self, v: u32) -> u32 {
        let mut v = v;
        for (shift, mask) in [
            (1, 0x5555_5555),
            (2, 0x3333_3333),
            (4, 0x0F0F_0F0F),
            (8, 0x00FF_00FF),
            (16, 0x0000_FFFF),
        ] {
            let down = self.shr_k(v, shift);
            let down = self.and_k(down, mask);
            let up = self.and_k(v, mask);
            let up = self.shl_k(up, shift);
            v = self.or(down, up);
        }
        v
    }

    /// `count` one bits from the bottom, for a count of 0 to 32.
    fn low_mask(&mut self, count: u32) -> u32 {
        // shifts use the low 5 bits, so -count is 32 - count, and 0 for 32
        let right = self.negate(count);
        let ones = self.ones();
        let mask = self.op2(Op::Shr, ones, right);
        let none = self.is_zero(count);
        let zero = self.constant(0);
        self.select(none, zero, mask)
    }

    /// The core instructions expanded here. Returns false if `opcode` is not one.
    pub(super) fn core_builtin(&mut self, opcode: u32, w: &[u32]) -> Result<bool> {
        let operands = match opcode {
            op::IS_NAN | op::IS_INF | op::BIT_REVERSE | op::BIT_COUNT => 1,
            op::BIT_FIELD_S_EXTRACT | op::BIT_FIELD_U_EXTRACT => 3,
            op::BIT_FIELD_INSERT => 4,
            _ => return Ok(false),
        };
        let n = self.flat(w[1]);
        if !(1..=4).contains(&n) || w.len() != 3 + operands {
            return unsupported("unsupported SPIR-V instruction", opcode);
        }
        let mut r = Vec::with_capacity(n);
        for c in 0..n {
            let a = self.comp(w[3], c)?;
            r.push(match opcode {
                op::IS_NAN => self.is_nan(a),
                op::IS_INF => self.is_inf(a),
                op::BIT_REVERSE => self.bit_reverse(a),
                op::BIT_COUNT => self.bit_count(a),
                op::BIT_FIELD_INSERT => {
                    let insert = self.comp(w[4], c)?;
                    let offset = self.comp(w[5], c)?;
                    let count = self.comp(w[6], c)?;
                    let mask = self.low_mask(count);
                    let mask = self.op2(Op::Shl, mask, offset);
                    let outside = self.invert(mask);
                    let kept = self.op2(Op::And, a, outside);
                    let moved = self.op2(Op::Shl, insert, offset);
                    let moved = self.op2(Op::And, moved, mask);
                    self.or(kept, moved)
                }
                _ => {
                    let offset = self.comp(w[4], c)?;
                    let count = self.comp(w[5], c)?;
                    if opcode == op::BIT_FIELD_U_EXTRACT {
                        let shifted = self.op2(Op::Shr, a, offset);
                        let mask = self.low_mask(count);
                        self.op2(Op::And, shifted, mask)
                    } else {
                        // the field to the top, then back down with its sign
                        let end = self.add(offset, count);
                        let left = self.negate(end);
                        let top = self.op2(Op::Shl, a, left);
                        let right = self.negate(count);
                        let field = self.arithmetic_shift(top, right);
                        let none = self.is_zero(count);
                        let zero = self.constant(0);
                        self.select(none, zero, field)
                    }
                }
            });
        }
        self.define_value(w[2], r)?;
        Ok(true)
    }

    /// atan of y / x in the quadrant of (x, y), within 2e-5.
    fn atan2(&mut self, y: u32, x: u32) -> u32 {
        let ax = self.and_k(x, MAGNITUDE);
        let ay = self.and_k(y, MAGNITUDE);
        let steep = self.op2(Op::Flt, ax, ay);
        let small = self.select(steep, ax, ay);
        let large = self.select(steep, ay, ax);
        let z = self.divide(small, large);
        // atan on [0, 1], an odd polynomial
        let z2 = self.fmul(z, z);
        let mut sum = self.float_constant(0.020_835_1);
        for k in [-0.085_133, 0.180_141, -0.330_299_5, 0.999_866] {
            let scaled = self.fmul(sum, z2);
            sum = self.fadd_k(scaled, k);
        }
        let angle = self.fmul(sum, z);
        let negated = self.flip_sign(angle);
        let complement = self.fadd_k(negated, std::f32::consts::FRAC_PI_2);
        let angle = self.select(steep, complement, angle);
        let negated = self.flip_sign(angle);
        let supplement = self.fadd_k(negated, std::f32::consts::PI);
        let x_negative = self.and_k(x, SIGN);
        let angle = self.select(x_negative, supplement, angle);
        let y_sign = self.and_k(y, SIGN);
        self.op2(Op::Xor, angle, y_sign)
    }

    /// sqrt((1 - x) (1 + x)), the other side of a unit right triangle.
    fn other_side(&mut self, x: u32) -> u32 {
        let minus = self.flip_sign(x);
        let below = self.fadd_k(minus, 1.0);
        let above = self.fadd_k(x, 1.0);
        let product = self.fmul(below, above);
        self.op1(Op::Sqrt, product)
    }

    fn exp(&mut self, x: u32) -> u32 {
        let scaled = self.fmul_k(x, std::f32::consts::LOG2_E);
        self.op1(Op::Exp2, scaled)
    }

    fn ln(&mut self, x: u32) -> u32 {
        let log = self.op1(Op::Log2, x);
        self.fmul_k(log, std::f32::consts::LN_2)
    }

    /// 2^e for e in the range of normal floats.
    fn power_of_two(&mut self, e: u32) -> u32 {
        let biased = self.add_k(e, 127);
        self.shl_k(biased, 23)
    }

    fn pack_half(&mut self, a: u32) -> u32 {
        let magnitude = self.and_k(a, MAGNITUDE);
        // normal: rebias the exponent and round the mantissa to even
        let odd = self.shr_k(magnitude, 13);
        let odd = self.and_k(odd, 1);
        let rounded = self.add_k(magnitude, 0x0FFFu32.wrapping_sub(0x3800_0000));
        let rounded = self.add(rounded, odd);
        let normal = self.shr_k(rounded, 13);
        // below 2^-14 the result counts steps of 2^-24
        let steps = self.fmul_k(magnitude, 16_777_216.0);
        let steps = self.op1(Op::Round, steps);
        let tiny = self.op1(Op::F2u, steps);
        let smallest = self.constant(0x3880_0000);
        let is_tiny = self.op2(Op::Ult, magnitude, smallest);
        let r = self.select(is_tiny, tiny, normal);
        // 65536 and above is infinity, NaN stays NaN
        let limit = self.constant(0x4780_0000);
        let fits = self.op2(Op::Ult, magnitude, limit);
        let infinity = self.constant(0x7C00);
        let nan = self.constant(0x7E00);
        let is_nan = self.is_nan(a);
        let beyond = self.select(is_nan, nan, infinity);
        let r = self.select(fits, r, beyond);
        let sign = self.shr_k(a, 16);
        let sign = self.and_k(sign, 0x8000);
        self.or(sign, r)
    }

    fn unpack_half(&mut self, h: u32) -> u32 {
        let exponent = self.and_k(h, 0x7C00);
        let body = self.and_k(h, 0x7FFF);
        let body = self.shl_k(body, 13);
        let normal = self.add_k(body, 0x3800_0000);
        let special = self.add_k(body, 0x7000_0000);
        let top = self.constant(0x7C00);
        let is_special = self.op2(Op::Ieq, exponent, top);
        let r = self.select(is_special, special, normal);
        let mantissa = self.and_k(h, 0x03FF);
        let mantissa = self.op1(Op::U2f, mantissa);
        let tiny = self.fmul_k(mantissa, 1.0 / 16_777_216.0);
        let is_tiny = self.is_zero(exponent);
        let r = self.select(is_tiny, tiny, r);
        let sign = self.and_k(h, 0x8000);
        let sign = self.shl_k(sign, 16);
        self.or(sign, r)
    }

    /// `x` limited to `low..=high`.
    fn limit(&mut self, x: u32, low: f32, high: f32) -> u32 {
        let low = self.float_constant(low);
        let high = self.float_constant(high);
        let under = self.op2(Op::Flt, x, low);
        let x = self.select(under, low, x);
        let over = self.op2(Op::Flt, high, x);
        self.select(over, high, x)
    }

    /// `count` floats of `bits` bits each into one word.
    fn pack_norm(&mut self, v: &[u32], bits: u32, signed: bool) -> u32 {
        let mask = (1u32 << bits) - 1;
        let scale = (if signed { mask >> 1 } else { mask }) as f32;
        let mut r = self.constant(0);
        for (i, &x) in v.iter().enumerate() {
            let x = self.limit(x, if signed { -1.0 } else { 0.0 }, 1.0);
            let x = self.fmul_k(x, scale);
            let x = self.op1(Op::Round, x);
            let x = self.op1(if signed { Op::F2i } else { Op::F2u }, x);
            let x = self.and_k(x, mask);
            let x = self.shl_k(x, i as u32 * bits);
            r = self.or(r, x);
        }
        r
    }

    fn unpack_norm(&mut self, word: u32, bits: u32, signed: bool) -> Vec<u32> {
        let mask = (1u32 << bits) - 1;
        let scale = (if signed { mask >> 1 } else { mask }) as f32;
        (0..32 / bits)
            .map(|i| {
                if !signed {
                    let x = self.shr_k(word, i * bits);
                    let x = self.and_k(x, mask);
                    let x = self.op1(Op::U2f, x);
                    return self.fmul_k(x, 1.0 / scale);
                }
                let top = self.shl_k(word, 32 - bits - i * bits);
                let down = self.constant(32 - bits);
                let x = self.arithmetic_shift(top, down);
                let x = self.op1(Op::I2f, x);
                let x = self.fmul_k(x, 1.0 / scale);
                // the most negative code is below -1
                self.limit(x, -1.0, 1.0)
            })
            .collect()
    }

    /// The determinant of the part of an n by n matrix that `rows` and
    /// `columns` pick, expanded along its first column.
    fn determinant(&mut self, m: &[u32], n: usize, rows: &[usize], columns: &[usize]) -> u32 {
        if rows.len() == 1 {
            return m[columns[0] * n + rows[0]];
        }
        let mut sum = self.constant(0);
        for (i, &row) in rows.iter().enumerate() {
            let others: Vec<usize> = rows.iter().copied().filter(|&r| r != row).collect();
            let minor = self.determinant(m, n, &others, &columns[1..]);
            let term = self.fmul(m[columns[0] * n + row], minor);
            let term = if i % 2 == 0 {
                term
            } else {
                self.flip_sign(term)
            };
            sum = if i == 0 { term } else { self.fadd(sum, term) };
        }
        sum
    }

    fn inverse(&mut self, m: &[u32], n: usize) -> Vec<u32> {
        let all: Vec<usize> = (0..n).collect();
        let determinant = self.determinant(m, n, &all, &all);
        let scale = self.op1(Op::Inv, determinant);
        let mut r = Vec::with_capacity(n * n);
        // element (row, column) is the cofactor of (column, row), over det
        for column in 0..n {
            for row in 0..n {
                let rows: Vec<usize> = (0..n).filter(|&i| i != column).collect();
                let columns: Vec<usize> = (0..n).filter(|&i| i != row).collect();
                let mut cofactor = self.determinant(m, n, &rows, &columns);
                if (row + column) % 2 != 0 {
                    cofactor = self.flip_sign(cofactor);
                }
                r.push(self.fmul(cofactor, scale));
            }
        }
        r
    }

    /// The GLSL.std.450 instructions expanded here, or None for the others.
    /// `n` is the width of the result.
    pub(super) fn extended_builtin(
        &mut self,
        what: u32,
        n: usize,
        operands: &[u32],
    ) -> Result<Option<Vec<u32>>> {
        let known = matches!(
            what,
            glsl::ASIN..=glsl::ATANH
                | glsl::ATAN2
                | glsl::DETERMINANT
                | glsl::MATRIX_INVERSE
                | glsl::MODF_STRUCT
                | glsl::I_MIX
                | glsl::SMOOTH_STEP
                | glsl::FREXP_STRUCT..=glsl::PACK_HALF_2X16
                | glsl::UNPACK_SNORM_2X16..=glsl::UNPACK_UNORM_4X8
                | glsl::FACE_FORWARD
                | glsl::REFRACT
                | glsl::FIND_I_LSB..=glsl::FIND_U_MSB
                | glsl::N_MIN..=glsl::N_CLAMP
        );
        if !known {
            return Ok(None);
        }
        let mut x = Vec::with_capacity(operands.len());
        for &id in operands {
            x.push(self.comps(id)?);
        }
        let wrong = || format!("unsupported operands of extended instruction ({what})");
        let first = x.first().ok_or_else(wrong)?.clone();
        let m = first.len();

        // those that work on whole values
        match what {
            glsl::DETERMINANT | glsl::MATRIX_INVERSE => {
                let order = (2..=4).find(|k| k * k == m).ok_or_else(wrong)?;
                let all: Vec<usize> = (0..order).collect();
                return Ok(Some(if what == glsl::DETERMINANT {
                    vec![self.determinant(&first, order, &all, &all)]
                } else {
                    self.inverse(&first, order)
                }));
            }
            glsl::PACK_SNORM_4X8 | glsl::PACK_SNORM_2X16 if m >= 2 => {
                let bits = 32 / m as u32;
                return Ok(Some(vec![self.pack_norm(&first, bits, true)]));
            }
            glsl::PACK_UNORM_4X8 | glsl::PACK_UNORM_2X16 if m >= 2 => {
                let bits = 32 / m as u32;
                return Ok(Some(vec![self.pack_norm(&first, bits, false)]));
            }
            glsl::PACK_HALF_2X16 if m == 2 => {
                let low = self.pack_half(first[0]);
                let high = self.pack_half(first[1]);
                let high = self.shl_k(high, 16);
                return Ok(Some(vec![self.or(low, high)]));
            }
            glsl::UNPACK_SNORM_2X16 => return Ok(Some(self.unpack_norm(first[0], 16, true))),
            glsl::UNPACK_UNORM_2X16 => return Ok(Some(self.unpack_norm(first[0], 16, false))),
            glsl::UNPACK_SNORM_4X8 => return Ok(Some(self.unpack_norm(first[0], 8, true))),
            glsl::UNPACK_UNORM_4X8 => return Ok(Some(self.unpack_norm(first[0], 8, false))),
            glsl::UNPACK_HALF_2X16 => {
                let low = self.and_k(first[0], 0xFFFF);
                let high = self.shr_k(first[0], 16);
                return Ok(Some(vec![self.unpack_half(low), self.unpack_half(high)]));
            }
            glsl::FACE_FORWARD | glsl::REFRACT => {
                let (second, third) = match &x[..] {
                    [_, b, c] if b.len() == m => (b.clone(), c.clone()),
                    _ => return Err(wrong()),
                };
                if what == glsl::FACE_FORWARD {
                    // -N unless dot(Nref, I) < 0
                    let dot = self.dot(&third, &second);
                    let zero = self.constant(0);
                    let facing = self.op2(Op::Flt, dot, zero);
                    return Ok(Some(
                        first
                            .iter()
                            .map(|&v| {
                                let flipped = self.flip_sign(v);
                                self.select(facing, v, flipped)
                            })
                            .collect(),
                    ));
                }
                let eta = third[0];
                let d = self.dot(&second, &first);
                let d2 = self.fmul(d, d);
                let minus = self.flip_sign(d2);
                let sine2 = self.fadd_k(minus, 1.0);
                let eta2 = self.fmul(eta, eta);
                let scaled = self.fmul(eta2, sine2);
                let minus = self.flip_sign(scaled);
                let k = self.fadd_k(minus, 1.0);
                let root = self.op1(Op::Sqrt, k);
                let along = self.fmul(eta, d);
                let along = self.fadd(along, root);
                let zero = self.constant(0);
                let total_reflection = self.op2(Op::Flt, k, zero);
                return Ok(Some(
                    first
                        .iter()
                        .zip(&second)
                        .map(|(&i, &normal)| {
                            let straight = self.fmul(eta, i);
                            let bent = self.fmul(along, normal);
                            let r = self.fsub(straight, bent);
                            self.select(total_reflection, zero, r)
                        })
                        .collect(),
                ));
            }
            glsl::MODF_STRUCT => {
                let whole: Vec<u32> = first.iter().map(|&v| self.op1(Op::Trunc, v)).collect();
                let mut r: Vec<u32> = first
                    .iter()
                    .zip(&whole)
                    .map(|(&v, &w)| self.fsub(v, w))
                    .collect();
                r.extend(whole);
                return Ok(Some(r));
            }
            glsl::FREXP_STRUCT => {
                let mut significands = Vec::with_capacity(m);
                let mut exponents = Vec::with_capacity(m);
                for &v in &first {
                    // zero and denormals, which the GPU reads as zero, give 0, 0
                    let exponent = self.and_k(v, INFINITY);
                    let none = self.is_zero(exponent);
                    let zero = self.constant(0);
                    let kept = self.and_k(v, !INFINITY);
                    let half = self.constant(0x3F00_0000);
                    let significand = self.or(kept, half);
                    let sign = self.and_k(v, SIGN);
                    significands.push(self.select(none, sign, significand));
                    let exponent = self.shr_k(exponent, 23);
                    let exponent = self.add_k(exponent, 126u32.wrapping_neg());
                    exponents.push(self.select(none, zero, exponent));
                }
                significands.extend(exponents);
                return Ok(Some(significands));
            }
            _ => {}
        }

        if !(1..=4).contains(&n) || n > m {
            return Err(wrong());
        }
        let mut r = Vec::with_capacity(n);
        for c in 0..n {
            let at = |i: usize| -> Result<u32> {
                let v = x.get(i).ok_or_else(wrong)?;
                v.get(if v.len() == 1 { 0 } else { c })
                    .copied()
                    .ok_or_else(wrong)
            };
            let a = at(0)?;
            r.push(match what {
                glsl::ASIN => {
                    let side = self.other_side(a);
                    self.atan2(a, side)
                }
                glsl::ACOS => {
                    let side = self.other_side(a);
                    self.atan2(side, a)
                }
                glsl::ATAN => {
                    let one = self.float_constant(1.0);
                    self.atan2(a, one)
                }
                glsl::ATAN2 => {
                    let b = at(1)?;
                    self.atan2(a, b)
                }
                glsl::SINH | glsl::COSH => {
                    let up = self.exp(a);
                    let minus = self.flip_sign(a);
                    let down = self.exp(minus);
                    let down = if what == glsl::SINH {
                        self.flip_sign(down)
                    } else {
                        down
                    };
                    let sum = self.fadd(up, down);
                    self.fmul_k(sum, 0.5)
                }
                glsl::TANH => {
                    // 1 - 2 / (e^2x + 1), which stays finite for large x
                    let twice = self.fadd(a, a);
                    let e = self.exp(twice);
                    let below = self.fadd_k(e, 1.0);
                    let inverse = self.op1(Op::Inv, below);
                    let part = self.fmul_k(inverse, -2.0);
                    self.fadd_k(part, 1.0)
                }
                glsl::ASINH => {
                    // of the magnitude, where the sum does not cancel
                    let magnitude = self.and_k(a, MAGNITUDE);
                    let square = self.fmul(a, a);
                    let square = self.fadd_k(square, 1.0);
                    let root = self.op1(Op::Sqrt, square);
                    let sum = self.fadd(magnitude, root);
                    let log = self.ln(sum);
                    let sign = self.and_k(a, SIGN);
                    self.op2(Op::Xor, log, sign)
                }
                glsl::ACOSH => {
                    let square = self.fmul(a, a);
                    let square = self.fadd_k(square, -1.0);
                    let root = self.op1(Op::Sqrt, square);
                    let sum = self.fadd(a, root);
                    self.ln(sum)
                }
                glsl::ATANH => {
                    let above = self.fadd_k(a, 1.0);
                    let minus = self.flip_sign(a);
                    let below = self.fadd_k(minus, 1.0);
                    let ratio = self.divide(above, below);
                    let log = self.ln(ratio);
                    self.fmul_k(log, 0.5)
                }
                glsl::I_MIX => {
                    let (b, choose) = (at(1)?, at(2)?);
                    self.select(choose, b, a)
                }
                glsl::SMOOTH_STEP => {
                    let (high, value) = (at(1)?, at(2)?);
                    let span = self.fsub(high, a);
                    let part = self.fsub(value, a);
                    let t = self.divide(part, span);
                    let t = self.limit(t, 0.0, 1.0);
                    let slope = self.fmul_k(t, -2.0);
                    let slope = self.fadd_k(slope, 3.0);
                    let square = self.fmul(t, t);
                    self.fmul(square, slope)
                }
                glsl::LDEXP => {
                    // in two steps: 2^e alone may not be a float
                    let e = at(1)?;
                    let one = self.constant(1);
                    let half = self.arithmetic_shift(e, one);
                    let rest = self.sub(e, half);
                    let first = self.power_of_two(half);
                    let second = self.power_of_two(rest);
                    let v = self.fmul(a, first);
                    self.fmul(v, second)
                }
                glsl::FIND_I_LSB => {
                    let minus = self.negate(a);
                    let lowest = self.op2(Op::And, a, minus);
                    let below = self.add_k(lowest, !0);
                    let position = self.bit_count(below);
                    let none = self.is_zero(a);
                    let ones = self.ones();
                    self.select(none, ones, position)
                }
                glsl::FIND_S_MSB => {
                    // the highest bit that differs from the sign
                    let zero = self.constant(0);
                    let negative = self.less_than(a, zero, true);
                    let v = self.op2(Op::Xor, a, negative);
                    self.highest_bit(v)
                }
                glsl::FIND_U_MSB => self.highest_bit(a),
                glsl::N_MIN | glsl::N_MAX => {
                    let b = at(1)?;
                    self.number_extreme(a, b, what == glsl::N_MAX)
                }
                glsl::N_CLAMP => {
                    let (low, high) = (at(1)?, at(2)?);
                    let v = self.number_extreme(a, low, true);
                    self.number_extreme(v, high, false)
                }
                _ => return unsupported("unsupported extended instruction", what),
            });
        }
        Ok(Some(r))
    }

    /// The smaller or larger of two floats, preferring a number to a NaN.
    fn number_extreme(&mut self, a: u32, b: u32, larger: bool) -> u32 {
        let take_b = if larger {
            self.op2(Op::Flt, a, b)
        } else {
            self.op2(Op::Flt, b, a)
        };
        let a_is_nan = self.is_nan(a);
        let take_b = self.or(take_b, a_is_nan);
        self.select(take_b, b, a)
    }
}
