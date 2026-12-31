//! Random IR programs for differential tests. The sequence for a seed is fixed,
//! so a failure can be reproduced.

use hsw::gen75::codegen::{Buffer, Buffers};
use hsw::ir::{self, Op, Program};

/// xorshift32: same sequence everywhere.
pub struct Rng(u32);

impl Rng {
    pub fn new(state: u32) -> Rng {
        Rng(if state == 0 { 1 } else { state })
    }

    /// Spread, so that neighbouring seeds differ.
    pub fn from_seed(seed: u32) -> Rng {
        Rng::new(seed.wrapping_mul(0x9E37_79B9))
    }

    pub fn state(&self) -> u32 {
        self.0
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    pub fn below(&mut self, n: u32) -> u32 {
        self.next_u32() % n
    }

    /// A float constant: usually a modest number, sometimes any bit pattern.
    pub fn float_bits(&mut self) -> u32 {
        if self.below(8) == 0 {
            return self.next_u32();
        }
        ir::from_float((self.below(2001) as i32 - 1000) as f32 / 16.0)
    }
}

/// The buffers of the one-input, one-output tests.
pub fn test_buffers(input: Buffer, output: Buffer) -> Buffers {
    let mut buffers = [Buffer::default(); ir::BUFFERS];
    buffers[0] = input;
    buffers[1] = output;
    buffers
}

/// Values are typed here so that float bit patterns, whose NaN payloads may
/// differ between CPU and GPU, never feed integer operations.
struct Generator<'a> {
    rng: &'a mut Rng,
    p: Program,
    /// Values usable at this point.
    visible: Vec<u32>,
    is_float: Vec<bool>,
    /// Loop counters: only their loop writes them.
    locked: Vec<bool>,
}

impl Generator<'_> {
    fn emit(&mut self, op: Op, a: u32, b: u32, c: u32, imm: u32, float: bool) -> u32 {
        let n = self.p.emit(op, a, b, c, imm);
        self.is_float.push(float && op.has_value());
        self.locked.push(false);
        if op.has_value() {
            self.visible.push(n);
        }
        n
    }

    fn op(&mut self, op: Op, a: u32, b: u32) -> u32 {
        self.emit(op, a, b, 0, 0, false)
    }

    fn constant(&mut self, value: u32) -> u32 {
        self.emit(Op::Const, 0, 0, 0, value, false)
    }

    /// A random visible value of the wanted kind, favouring recent ones so that
    /// chains stay long. There is always one of each.
    fn pick(&mut self, float: bool) -> u32 {
        let count = self.visible.len();
        let mut i = if self.rng.below(2) != 0 {
            count - 1 - self.rng.below(count.min(4) as u32) as usize
        } else {
            self.rng.below(count as u32) as usize
        };
        while self.is_float[self.visible[i] as usize] != float {
            i = (i + count - 1) % count;
        }
        self.visible[i]
    }

    fn operation(&mut self) {
        use Op::*;
        let choices = Var as u32 - Const as u32 + 1;
        let mut op = Op::ALL[(Const as u32 + self.rng.below(choices)) as usize];
        // compute shaders cannot sample: the texture test covers that
        if op == Sample {
            op = Load;
        }
        let (mut a, mut b, mut c, mut float, mut imm) = (0, 0, 0, false, 0);
        match op {
            Const => {
                float = self.rng.below(2) != 0;
                imm = if float {
                    self.rng.float_bits()
                } else if self.rng.below(2) != 0 {
                    self.rng.next_u32()
                } else {
                    self.rng.below(64)
                };
            }
            Fadd | Fmul => {
                a = self.pick(true);
                b = self.pick(true);
                float = true;
            }
            U2f | I2f => {
                a = self.pick(false);
                float = true;
            }
            F2u | F2i => a = self.pick(true),
            // atomics are order dependent: the shaders test those; the
            // approximate functions are math_test's
            Atomic | Cmpxchg | Sqrt | Rsq | Inv | Log2 | Exp2 | Sin | Cos | Pow => {
                op = Add;
                a = self.pick(false);
                b = self.pick(false);
            }
            Udiv | Urem => {
                // never divide by zero: the result is unspecified
                a = self.pick(false);
                let one = self.constant(1);
                let mut divisor = self.pick(false);
                if self.rng.below(2) != 0 {
                    let shift = self.rng.below(32);
                    let shift = self.constant(shift);
                    divisor = self.op(Shr, divisor, shift);
                }
                b = self.op(Or, divisor, one);
            }
            Floor | Trunc | Round | Fract => {
                a = self.pick(true);
                float = true;
            }
            Flt | Feq => {
                a = self.pick(true);
                b = if self.rng.below(8) != 0 {
                    self.pick(true)
                } else {
                    a
                };
            }
            Load => a = self.pick(false), // from buffer 0, as imm stays 0
            Var => {
                float = self.rng.below(2) != 0;
                a = self.pick(float);
            }
            Select => {
                float = self.rng.below(2) != 0;
                a = self.pick(float);
                b = self.pick(float);
                c = self.pick(false);
            }
            _ => {
                a = self.pick(false);
                b = self.pick(false);
            }
        }
        self.emit(op, a, b, c, imm, float);
    }

    /// Assign to some earlier variable, if one is visible.
    fn store(&mut self) {
        let count = self.visible.len();
        let first = self.rng.below(count as u32) as usize;
        for k in 0..count {
            let v = self.visible[(first + k) % count];
            if self.p.inst[v as usize].op != Op::Var || self.locked[v as usize] {
                continue;
            }
            let value = self.pick(self.is_float[v as usize]);
            self.op(Op::Store, v, value);
            return;
        }
    }

    /// A condition that differs between channels more often than not.
    fn condition(&mut self) -> u32 {
        let shift = self.rng.below(5);
        let bit = self.constant(1 << shift);
        let other = if self.rng.below(2) != 0 {
            0
        } else {
            self.pick(false)
        };
        self.op(Op::And, other, bit)
    }

    fn if_block(&mut self, depth: u32, loops: u32) {
        let condition = self.condition();
        self.op(Op::If, condition, 0);
        let scope = self.visible.len();
        self.block(depth + 1, loops);
        self.visible.truncate(scope);
        if self.rng.below(2) != 0 {
            self.op(Op::Else, 0, 0);
            self.block(depth + 1, loops);
            self.visible.truncate(scope);
        }
        self.op(Op::Endif, 0, 0);
    }

    /// A counted loop: counter from 0 to a limit of at most 7, sometimes with a
    /// second, data-dependent way out.
    fn loop_block(&mut self, depth: u32, loops: u32) {
        let seven = self.constant(7);
        let limit = if self.rng.below(2) != 0 {
            self.op(Op::And, 0, seven) // varies by channel
        } else {
            let n = self.rng.below(6);
            self.constant(n)
        };
        let zero = self.constant(0);
        let one = self.constant(1);
        let counter = self.op(Op::Var, zero, 0);
        self.locked[counter as usize] = true;

        self.op(Op::Loop, 0, 0);
        let scope = self.visible.len();
        let done = self.op(Op::Ieq, counter, limit);
        self.op(Op::BreakIf, done, 0);
        let next = self.op(Op::Add, counter, one);
        self.op(Op::Store, counter, next);
        self.block(depth + 1, loops + 1);
        if self.rng.below(4) == 0 && self.p.inst.len() < ir::MAX - 24 {
            if self.rng.below(2) != 0 {
                // a break nested in an if
                let condition = self.condition();
                self.op(Op::If, condition, 0);
                let inner = self.visible.len();
                let condition = self.condition();
                self.op(Op::BreakIf, condition, 0);
                self.visible.truncate(inner);
                self.op(Op::Endif, 0, 0);
            } else {
                let condition = self.condition();
                self.op(Op::BreakIf, condition, 0);
            }
            self.store();
        }
        self.visible.truncate(scope);
        self.op(Op::Endloop, 0, 0);
    }

    fn block(&mut self, depth: u32, loops: u32) {
        let length = 1 + self.rng.below(if depth != 0 { 6 } else { 24 });
        for _ in 0..length {
            if self.p.inst.len() >= ir::MAX - 40 {
                break;
            }
            let what = self.rng.below(12);
            if what == 0 && depth < 3 {
                self.if_block(depth, loops);
            } else if what == 1 && depth < 3 && loops < 2 {
                self.loop_block(depth, loops);
            } else if what < 5 {
                self.store();
            } else {
                self.operation();
            }
        }
    }
}

/// A program that reads buffer 0 and whose last value depends on everything its
/// control flow did.
pub fn generate(rng: &mut Rng) -> Program {
    let mut g = Generator {
        rng,
        p: Program::default(),
        visible: Vec::new(),
        is_float: Vec::new(),
        locked: Vec::new(),
    };
    g.op(Op::Id, 0, 0);
    let value = g.rng.next_u32();
    let seed = g.constant(value);
    g.emit(Op::U2f, 0, 0, 0, 0, true);
    let vars = [g.op(Op::Var, 0, 0), g.op(Op::Var, seed, 0)];

    g.block(0, 0);

    let mixed = g.op(Op::Xor, vars[0], vars[1]);
    let other = g.pick(false);
    g.op(Op::Add, mixed, other);
    g.p
}
