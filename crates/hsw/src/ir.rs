//! The shader intermediate representation, shared by the front ends and the
//! hardware backend.
//!
//! 32-bit values, named by the index of the instruction that defines them.
//! Values are raw bits; the operation decides how to read them. Control flow is
//! structured: IF/ELSE/ENDIF and LOOP/BREAK_IF/ENDLOOP. A value is visible only
//! inside the block that defines it, so whatever must survive a block goes
//! through a variable (VAR, STORE).

/// The most instructions a program may have.
pub const MAX: usize = 4096;
/// Locations a vertex shader can take attributes from.
pub const MAX_ATTRIBUTES: u32 = 16;
/// Locations that can pass from the vertex to the fragment shader.
pub const MAX_LOCATIONS: u32 = 6;
/// Output slots: the position and the locations.
pub const MAX_SLOTS: usize = 1 + MAX_LOCATIONS as usize;
/// Render targets a fragment shader can write: its output slots.
pub const MAX_TARGETS: usize = 4;
/// The location after the attributes, in a vertex shader, where the numbers
/// of the vertex and the instance come: the base of each in components 0 and 1,
/// and what the hardware counts from them in 2 and 3.
pub const SYSTEM_LOCATION: u32 = MAX_ATTRIBUTES;
/// The most invocations in a workgroup.
pub const MAX_LOCAL: u32 = 1024;
/// Buffers are addressed by dword. An index outside one is wrapped if its length
/// is a power of two and otherwise clamped to the last element.
pub const BUFFERS: usize = 66;
/// Push constants; 0..63 are descriptor bindings.
pub const PUSH_BUFFER: usize = 64;
/// The workgroup's shared memory.
pub const SHARED_BUFFER: usize = 65;
pub const MAX_SHARED: u32 = 16384;
/// The sizes of buffers 0 and 1 in the one-input, one-output tests.
pub const INPUT_DWORDS: u32 = 256;
pub const OUTPUT_DWORDS: u32 = 65536;
/// Interpreter only.
const LOOP_LIMIT: u32 = 100_000;

macro_rules! ops {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
        #[repr(u8)]
        pub enum Op { $($(#[$doc])* $name),* }
        impl Op {
            pub const ALL: &'static [Op] = &[$(Op::$name),*];
        }
    };
}

ops! {
    /// As `Sample`, with c added to the level of detail. It comes first so that
    /// the range random programs draw from stays as it was.
    SampleBias,
    /// Fragment stage: how much a changes towards the next pixel to the right,
    /// and the next one down, within the 2x2 block of pixels. The interpreter
    /// runs one pixel and gives 0. Before `Input` for the same reason.
    Dpdx, Dpdy,
    /// Graphics stages: component imm % 4 of the input at location imm / 4,
    /// interpolated for a fragment shader. It comes before `Id` so that the values stay one range.
    Input,
    /// Component imm % 3 of the global (imm < 3), local (< 6) or workgroup (< 9) id.
    Id,
    Const,
    Add, And, Or, Xor,
    /// Shift by the low 5 bits of b; Shr is logical.
    Shl, Shr,
    /// Low 32 bits.
    Mul,
    /// Unsigned a < b, a == b: all ones or zero.
    Ult, Ieq,
    /// c != 0 ? a : b
    Select,
    Fadd, Fmul,
    U2f, I2f,
    /// Float to integer: towards zero, saturating, NaN gives 0.
    F2u, F2i,
    /// Float a < b, a == b: all ones or zero; false with a NaN.
    Flt, Feq,
    /// Unsigned; dividing by zero gives an unspecified value.
    Udiv, Urem,
    /// Float; Round goes to even.
    Floor, Trunc, Round, Fract,
    /// Float, approximate.
    Sqrt, Rsq, Inv, Log2, Exp2, Sin, Cos, Pow,
    /// Atomically combine element a with b; the value is the old element.
    /// imm: buffer | AOP_* << 8
    Atomic,
    /// If element a equals c, replace it with b; value and imm as above.
    Cmpxchg,
    /// Buffer imm, element a.
    Load,
    /// Fragment stage: component imm % 4 of texture unit imm / 4 at (a, b).
    Sample,
    /// A variable, initialised with a.
    Var,
    /// Variable a = b; no value, like all that follow.
    Store,
    /// a != 0
    If,
    Else, Endif,
    Loop,
    /// Leave the innermost loop if a != 0.
    BreakIf,
    Endloop,
    /// Buffer imm, element a = b.
    Write,
    /// Wait for the whole workgroup.
    Barrier,
    /// Make this thread's buffer writes visible to others.
    Fence,
    /// Graphics stages: component imm % 4 of output slot imm / 4 is a. A vertex
    /// shader's slot 0 is the position and slot 1 + n is location n; a fragment
    /// shader's slot 0 is the colour.
    Output,
    /// Fragment stage: this pixel is not written. The program goes on, as a
    /// helper would; nothing it does afterwards can be seen.
    Discard,
}

/// Operations of `Op::Atomic`, numbered as the hardware does.
pub mod aop {
    pub const AND: u32 = 1;
    pub const OR: u32 = 2;
    pub const XOR: u32 = 3;
    pub const XCHG: u32 = 4;
    pub const ADD: u32 = 7;
    pub const SMAX: u32 = 10;
    pub const SMIN: u32 = 11;
    pub const UMAX: u32 = 12;
    pub const UMIN: u32 = 13;
    pub const CMPXCHG: u32 = 14;
}

impl Op {
    pub fn has_value(self) -> bool {
        self <= Op::Var
    }

    pub fn operands(self) -> usize {
        use Op::*;
        match self {
            Input | Id | Const | Else | Endif | Loop | Endloop | Barrier | Fence | Discard => 0,
            Floor | Trunc | Round | Fract | Sqrt | Rsq | Inv | Log2 | Exp2 | Sin | Cos | U2f
            | I2f | F2u | F2i | Load | Var | If | BreakIf | Output | Dpdx | Dpdy => 1,
            Select | Cmpxchg | SampleBias => 3,
            _ => 2,
        }
    }
}

/// The pipeline stage a program is for.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub enum Stage {
    #[default]
    Compute,
    Fragment,
    Vertex,
}

#[derive(Clone, Copy, Debug)]
pub struct Inst {
    pub op: Op,
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub imm: u32,
}

/// A program without writes stores its last instruction, which must then be a
/// value, at element invocation id of buffer 1.
#[derive(Clone, Default, Debug)]
pub struct Program {
    pub stage: Stage,
    pub inst: Vec<Inst>,
    /// The workgroup size; all zero means 8x1x1.
    pub local: [u32; 3],
    /// Size of the shared memory in dwords, a power of two or 0.
    pub shared: u32,
    /// The binding of each texture unit sampled.
    pub textures: Vec<u32>,
    /// A fragment shader's inputs that are not interpolated, a bit for each
    /// location: they take the first vertex's value.
    pub flat: u32,
}

impl Program {
    pub fn local(&self, axis: usize) -> u32 {
        match self.local[axis] {
            0 if axis == 0 => 8,
            0 => 1,
            n => n,
        }
    }

    pub fn invocations(&self) -> u64 {
        (0..3).map(|axis| u64::from(self.local(axis))).product()
    }

    pub fn has_writes(&self) -> bool {
        self.inst
            .iter()
            .any(|i| matches!(i.op, Op::Write | Op::Atomic | Op::Cmpxchg | Op::Output))
    }

    pub fn emit(&mut self, op: Op, a: u32, b: u32, c: u32, imm: u32) -> u32 {
        self.inst.push(Inst { op, a, b, c, imm });
        (self.inst.len() - 1) as u32
    }

    /// The same program computing each value once where it can: an operation,
    /// or a load from a program that writes no memory, that repeats an earlier
    /// one in sight gives way to it. The repeat stays as an unused constant, so
    /// that instructions keep their places. Values live longer, so the result
    /// may need more registers.
    pub fn without_repeats(&self) -> Program {
        let mut p = self.clone();
        let writes = |op| {
            matches!(
                op,
                Op::Write | Op::Atomic | Op::Cmpxchg | Op::Barrier | Op::Fence
            )
        };
        if p.inst.iter().any(|i| writes(i.op)) {
            return p;
        }
        // what stands for each value, and the values in sight, by block
        let mut same: Vec<u32> = (0..p.inst.len() as u32).collect();
        let mut seen: Vec<std::collections::BTreeMap<_, u32>> = vec![Default::default()];
        for n in 0..p.inst.len() {
            let mut i = p.inst[n];
            let operands = i.op.operands();
            for v in [&mut i.a, &mut i.b, &mut i.c].into_iter().take(operands) {
                *v = same.get(*v as usize).copied().unwrap_or(*v);
            }
            p.inst[n] = i;
            match i.op {
                Op::If | Op::Loop => seen.push(Default::default()),
                Op::Else => {
                    seen.pop();
                    seen.push(Default::default());
                }
                Op::Endif | Op::Endloop => {
                    seen.pop();
                }
                _ => {}
            }
            let pure = (Op::Input..=Op::Pow).contains(&i.op) || i.op == Op::Load;
            let from = [i.a, i.b, i.c];
            let from = &from[..operands];
            // what is read from a variable depends on when; the last
            // instruction is the result of a program that writes nothing
            let variable = |&v: &u32| p.inst.get(v as usize).is_some_and(|i| i.op == Op::Var);
            if !pure || from.iter().any(variable) || n + 1 == p.inst.len() {
                continue;
            }
            let mut key = (i.op, i.imm, [0; 3]);
            key.2[..operands].copy_from_slice(from);
            match seen.iter().find_map(|block| block.get(&key)) {
                Some(&first) => {
                    same[n] = first;
                    p.inst[n] = Inst {
                        op: Op::Const,
                        a: 0,
                        b: 0,
                        c: 0,
                        imm: 0,
                    };
                }
                None => {
                    if let Some(block) = seen.last_mut() {
                        block.insert(key, n as u32);
                    }
                }
            }
        }
        p
    }

    /// The same program without copies of values and without whatever nothing
    /// that can be seen depends on. The instructions left keep their order.
    pub fn without_dead(&self) -> Program {
        let count = self.inst.len();
        let mut inst = self.inst.clone();
        // a copy of anything but a variable, which may change, is its source;
        // the last instruction of a program without writes is its result
        let mut same: Vec<u32> = (0..count as u32).collect();
        for n in 0..count {
            let mut i = inst[n];
            for v in [&mut i.a, &mut i.b, &mut i.c]
                .into_iter()
                .take(i.op.operands())
            {
                *v = same.get(*v as usize).copied().unwrap_or(*v);
            }
            inst[n] = i;
            let source = inst.get(i.a as usize).map(|s| s.op);
            if i.op == Op::Or && i.a == i.b && source != Some(Op::Var) && n + 1 != count {
                same[n] = i.a;
            }
        }
        // from what has an effect, back to all it needs; again while that
        // finds another variable, whose stores then count
        let mut live = vec![false; count];
        if !self.has_writes()
            && let Some(last) = live.last_mut()
        {
            *last = true;
        }
        let mut more = true;
        while more {
            more = false;
            for n in (0..count).rev() {
                let i = inst[n];
                let effect = match i.op {
                    Op::Store => live[i.a as usize],
                    Op::Atomic | Op::Cmpxchg => true,
                    op => !op.has_value(),
                };
                if !effect && !live[n] {
                    continue;
                }
                live[n] = true;
                for &v in [i.a, i.b, i.c].iter().take(i.op.operands()) {
                    // a store later in a loop may now count
                    if !std::mem::replace(&mut live[v as usize], true) {
                        more = true;
                    }
                }
            }
        }
        let mut moved = vec![0; count];
        let mut kept = Vec::new();
        for (n, mut i) in inst.into_iter().enumerate() {
            if !live[n] {
                continue;
            }
            let operands = i.op.operands();
            for v in [&mut i.a, &mut i.b, &mut i.c].into_iter().take(operands) {
                *v = moved[*v as usize];
            }
            moved[n] = kept.len() as u32;
            kept.push(i);
        }
        Program {
            inst: kept,
            textures: self.textures.clone(),
            ..*self
        }
    }

    /// Index of the instruction that ends the block containing `from`: the next
    /// Else, Endif or Endloop at the same depth.
    pub fn block_end(&self, from: usize) -> Option<usize> {
        let mut depth = 0;
        for (n, i) in self.inst.iter().enumerate().skip(from) {
            match i.op {
                Op::Else | Op::Endif | Op::Endloop if depth == 0 => return Some(n),
                Op::If | Op::Loop => depth += 1,
                Op::Endif | Op::Endloop => depth -= 1,
                _ => {}
            }
        }
        None
    }
}

/// Float arithmetic as the hardware is set up: denormals are flushed to zero.
pub fn to_float(bits: u32) -> f32 {
    f32::from_bits(if bits & 0x7F80_0000 == 0 {
        bits & 0x8000_0000
    } else {
        bits
    })
}

pub fn from_float(f: f32) -> u32 {
    let bits = f.to_bits();
    if bits & 0x7F80_0000 != 0 {
        bits
    } else {
        bits & 0x8000_0000
    }
}

fn atomic(op: u32, old: u32, value: u32) -> u32 {
    match op {
        aop::AND => old & value,
        aop::OR => old | value,
        aop::XOR => old ^ value,
        aop::XCHG => value,
        aop::ADD => old.wrapping_add(value),
        aop::SMAX => (old as i32).max(value as i32) as u32,
        aop::SMIN => (old as i32).min(value as i32) as u32,
        aop::UMAX => old.max(value),
        _ => old.min(value),
    }
}

/// Descriptor sets a shader may use. Binding b of set s is buffer, or texture
/// binding, `s * SET_BINDINGS + b`; set 0 alone may use all of them.
pub const SETS: usize = 4;
pub const SET_BINDINGS: usize = 16;

/// Texture units a program may sample.
pub const MAX_TEXTURES: usize = 16;

/// How a coordinate outside 0 to 1 is brought back.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Address {
    #[default]
    Repeat,
    Mirror,
    Clamp,
}

/// A texture and how it is sampled, for the interpreter.
#[derive(Clone, Default, Debug)]
pub struct Texture {
    pub width: u32,
    pub height: u32,
    pub texels: Vec<[f32; 4]>,
    pub linear: bool,
    pub address: [Address; 2],
}

impl Texture {
    fn texel(&self, x: i64, y: i64) -> [f32; 4] {
        let wrap = |v: i64, size: u32, mode: Address| {
            let size = i64::from(size.max(1));
            match mode {
                Address::Repeat => v.rem_euclid(size),
                Address::Mirror => {
                    let v = v.rem_euclid(2 * size);
                    v.min(2 * size - 1 - v)
                }
                Address::Clamp => v.clamp(0, size - 1),
            }
        };
        let x = wrap(x, self.width, self.address[0]);
        let y = wrap(y, self.height, self.address[1]);
        let at = y * i64::from(self.width) + x;
        self.texels.get(at as usize).copied().unwrap_or_default()
    }

    /// The colour at normalized coordinates, with one filter for both
    /// directions: the level of detail is not known here.
    pub fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        let (x, y) = (u * self.width as f32, v * self.height as f32);
        if !self.linear {
            return self.texel(x.floor() as i64, y.floor() as i64);
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (fx, fy) = (x - x.floor(), y - y.floor());
        let (x, y) = (x.floor() as i64, y.floor() as i64);
        let corners = [
            (self.texel(x, y), (1.0 - fx) * (1.0 - fy)),
            (self.texel(x + 1, y), fx * (1.0 - fy)),
            (self.texel(x, y + 1), (1.0 - fx) * fy),
            (self.texel(x + 1, y + 1), fx * fy),
        ];
        [0, 1, 2, 3].map(|c| corners.iter().map(|(color, w)| color[c] * w).sum())
    }
}

/// The buffers a program runs on; an absent one reads as zero.
#[derive(Default)]
pub struct Memory<'a> {
    pub buffers: Vec<Option<&'a mut [u32]>>,
    /// Of a graphics shader: the inputs by location and component, and what it
    /// wrote to each output slot.
    pub inputs: &'a [u32],
    pub outputs: [u32; 4 * MAX_SLOTS],
    /// By texture unit.
    pub textures: &'a [Texture],
    /// A fragment shader discarded the pixel.
    pub discarded: bool,
}

impl<'a> Memory<'a> {
    pub fn new() -> Memory<'a> {
        Memory {
            buffers: (0..BUFFERS).map(|_| None).collect(),
            ..Memory::default()
        }
    }

    pub fn with(mut self, slot: usize, data: &'a mut [u32]) -> Memory<'a> {
        self.buffers[slot] = Some(data);
        self
    }
}

fn element<'m>(
    memory: &'m mut Memory,
    shared: &'m mut [u32],
    buffer: usize,
    index: u32,
) -> Option<&'m mut u32> {
    let data: &mut [u32] = if buffer == SHARED_BUFFER {
        shared
    } else {
        memory.buffers.get_mut(buffer)?.as_deref_mut()?
    };
    let n = data.len();
    if n == 0 {
        return None;
    }
    let index = index as usize;
    let index = if n.is_power_of_two() {
        index & (n - 1)
    } else {
        index.min(n - 1)
    };
    Some(&mut data[index])
}

/// One invocation part way through a program.
struct Invocation {
    pc: usize,
    loops: Vec<usize>,
    iterations: u32,
    v: Vec<u32>,
}

impl Invocation {
    fn new(p: &Program) -> Invocation {
        Invocation {
            pc: 0,
            loops: Vec::new(),
            iterations: 0,
            v: vec![0; p.inst.len()],
        }
    }

    /// Runs until a barrier (returns true) or the end (false).
    fn resume(
        &mut self,
        p: &Program,
        ids: &[u32; 9],
        memory: &mut Memory,
        shared: &mut [u32],
    ) -> bool {
        let mut n = self.pc;
        while n < p.inst.len() {
            let i = p.inst[n];
            let k = i.op.operands();
            let v = &self.v;
            let a = if k > 0 { v[i.a as usize] } else { 0 };
            let b = if k > 1 { v[i.b as usize] } else { 0 };
            let c = if k > 2 { v[i.c as usize] } else { 0 };
            let (x, y) = (to_float(a), to_float(b));
            let mask = |t: bool| if t { !0 } else { 0 };
            let value = match i.op {
                Op::Input => Some(memory.inputs.get(i.imm as usize).copied().unwrap_or(0)),
                Op::Output => {
                    memory.outputs[i.imm as usize % (4 * MAX_SLOTS)] = a;
                    None
                }
                Op::Id => Some(ids[i.imm as usize]),
                Op::Const => Some(i.imm),
                Op::Add => Some(a.wrapping_add(b)),
                Op::And => Some(a & b),
                Op::Or => Some(a | b),
                Op::Xor => Some(a ^ b),
                Op::Shl => Some(a << (b & 31)),
                Op::Shr => Some(a >> (b & 31)),
                Op::Mul => Some(a.wrapping_mul(b)),
                Op::Ult => Some(mask(a < b)),
                Op::Ieq => Some(mask(a == b)),
                Op::Select => Some(if c != 0 { a } else { b }),
                Op::Fadd => Some(from_float(x + y)),
                Op::Fmul => Some(from_float(x * y)),
                Op::U2f => Some(from_float(a as f32)),
                Op::I2f => Some(from_float(a as i32 as f32)),
                // `as` saturates and turns NaN into 0, as the hardware does
                Op::F2u => Some(x as u32),
                Op::F2i => Some(x as i32 as u32),
                Op::Flt => Some(mask(x < y)),
                Op::Feq => Some(mask(x == y)),
                Op::Udiv => Some(a.checked_div(b).unwrap_or(!0)),
                Op::Urem => Some(a.checked_rem(b).unwrap_or(!0)),
                Op::Floor => Some(from_float(x.floor())),
                Op::Trunc => Some(from_float(x.trunc())),
                Op::Round => Some(from_float(x.round_ties_even())),
                Op::Fract => Some(from_float(x - x.floor())),
                Op::Sqrt => Some(from_float(x.sqrt())),
                Op::Rsq => Some(from_float(1.0 / x.sqrt())),
                Op::Inv => Some(from_float(1.0 / x)),
                Op::Log2 => Some(from_float(x.log2())),
                Op::Exp2 => Some(from_float(x.exp2())),
                Op::Sin => Some(from_float(x.sin())),
                Op::Cos => Some(from_float(x.cos())),
                Op::Pow => Some(from_float(x.powf(y))),
                Op::Load => Some(element(memory, shared, i.imm as usize, a).map_or(0, |e| *e)),
                // one level here, so a bias changes nothing
                Op::Sample | Op::SampleBias => Some(
                    memory
                        .textures
                        .get(i.imm as usize / 4)
                        .map_or(0, |t| from_float(t.sample(x, y)[i.imm as usize % 4])),
                ),
                Op::Atomic | Op::Cmpxchg => {
                    let slot = (i.imm & 0xFF) as usize;
                    Some(element(memory, shared, slot, a).map_or(0, |e| {
                        let old = *e;
                        if i.op == Op::Atomic {
                            *e = atomic(i.imm >> 8, old, b);
                        } else if old == c {
                            *e = b;
                        }
                        old
                    }))
                }
                Op::Write => {
                    if let Some(e) = element(memory, shared, i.imm as usize, a) {
                        *e = b;
                    }
                    None
                }
                Op::Var => Some(a),
                Op::Store => {
                    self.v[i.a as usize] = b;
                    None
                }
                Op::If => {
                    if a == 0 {
                        n = p.block_end(n + 1).expect("open IF"); // lands on ELSE or ENDIF
                    }
                    None
                }
                Op::Else => {
                    n = p.block_end(n + 1).expect("open ELSE");
                    None
                }
                Op::Endif => None,
                Op::Loop => {
                    self.loops.push(n);
                    None
                }
                Op::BreakIf => {
                    if a != 0 {
                        // go to this loop's ENDLOOP
                        let mut end = self.loops.pop().expect("BREAK outside a loop") + 1;
                        loop {
                            end = p.block_end(end).expect("open loop");
                            if p.inst[end].op == Op::Endloop {
                                break;
                            }
                        }
                        n = end;
                    }
                    None
                }
                Op::Endloop => {
                    self.iterations += 1;
                    if self.iterations < LOOP_LIMIT {
                        n = *self.loops.last().expect("ENDLOOP outside a loop");
                    }
                    None
                }
                Op::Barrier => {
                    self.pc = n + 1;
                    return true;
                }
                Op::Fence => None,
                Op::Dpdx | Op::Dpdy => Some(0),
                Op::Discard => {
                    memory.discarded = true;
                    None
                }
            };
            if let Some(value) = value {
                self.v[n] = value;
            }
            n += 1;
        }
        self.pc = p.inst.len();
        false
    }
}

/// Runs one invocation on its own (barriers do not wait) and returns the value
/// of the last instruction. The program must be valid.
pub fn eval_at(p: &Program, ids: &[u32; 9], memory: &mut Memory) -> u32 {
    let mut s = Invocation::new(p);
    let mut shared = vec![0; p.shared as usize];
    while s.resume(p, ids, memory, &mut shared) {}
    s.v.last().copied().unwrap_or(0)
}

/// Runs one workgroup, its invocations advancing together from barrier to
/// barrier.
pub fn eval_group(p: &Program, group: [u32; 3], memory: &mut Memory) {
    let size = p.invocations() as u32;
    let mut threads: Vec<_> = (0..size).map(|_| Invocation::new(p)).collect();
    let mut shared = vec![0; p.shared as usize];
    let mut waiting = true;
    while waiting {
        waiting = false;
        for (at, s) in threads.iter_mut().enumerate() {
            let at = at as u32;
            let mut ids = [0; 9];
            ids[3] = at % p.local(0);
            ids[4] = at / p.local(0) % p.local(1);
            ids[5] = at / (p.local(0) * p.local(1));
            for axis in 0..3 {
                ids[6 + axis] = group[axis];
                ids[axis] = group[axis] * p.local(axis) + ids[3 + axis];
            }
            waiting |= s.resume(p, &ids, memory, &mut shared);
        }
    }
}

#[cfg(test)]
mod dead_tests {
    use super::*;

    #[test]
    fn dead_code_and_copies_go() {
        let mut p = Program::default();
        let mut e = |op, a, b, imm| p.emit(op, a, b, 0, imm);
        let zero = e(Op::Const, 0, 0, 0);
        let load = e(Op::Load, zero, 0, 0);
        let copy = e(Op::Or, load, load, 0);
        e(Op::Mul, copy, copy, 0); // nothing uses it
        let unread = e(Op::Var, zero, 0, 0);
        let counter = e(Op::Var, zero, 0, 0);
        let other = e(Op::Var, zero, 0, 0);
        e(Op::Loop, 0, 0, 0);
        // read only by the store to `other` further down the loop
        let one = e(Op::Const, 0, 0, 1);
        let done = e(Op::Ieq, other, one, 0);
        e(Op::BreakIf, done, 0, 0);
        let next = e(Op::Add, counter, one, 0);
        e(Op::Store, counter, next, 0);
        e(Op::Store, other, counter, 0);
        e(Op::Store, unread, copy, 0);
        e(Op::Endloop, 0, 0, 0);
        e(Op::Write, zero, copy, 1);
        e(Op::Write, one, other, 1);
        let q = p.without_dead();
        assert_eq!(q.inst.len(), p.inst.len() - 4);
        assert!(q.inst.iter().all(|i| i.op != Op::Mul && i.op != Op::Or));
        let run = |p: &Program| {
            let (mut input, mut output) = ([7], [0; 2]);
            let memory = Memory::new().with(0, &mut input).with(1, &mut output);
            let mut memory = memory;
            eval_at(p, &[0; 9], &mut memory);
            output
        };
        assert_eq!(run(&q), run(&p));
        assert_eq!(run(&q), [7, 1]);
    }
}

#[cfg(test)]
mod repeat_tests {
    use super::*;

    #[test]
    fn repeats_go_and_variables_stay() {
        let mut p = Program::default();
        let mut e = |op, a, b, imm| p.emit(op, a, b, 0, imm);
        let zero = e(Op::Const, 0, 0, 0);
        let load = e(Op::Load, zero, 0, 0);
        let again = e(Op::Load, zero, 0, 0);
        let variable = e(Op::Var, load, 0, 0);
        let before = e(Op::Add, variable, again, 0);
        e(Op::If, load, 0, 0);
        let inside = e(Op::Mul, load, again, 0);
        e(Op::Store, variable, inside, 0);
        e(Op::Endif, 0, 0, 0);
        // not in sight any more: computed again
        let after = e(Op::Mul, load, load, 0);
        let changed = e(Op::Add, variable, again, 0);
        let sum = e(Op::Add, before, changed, 0);
        e(Op::Add, sum, after, 0);
        let q = p.without_repeats();
        assert_eq!(q.inst[again as usize].op, Op::Const);
        assert_eq!(q.inst[after as usize].op, Op::Mul);
        assert_eq!(q.inst[changed as usize].op, Op::Add);
        for value in [0, 3, 1000] {
            let mut input = [value];
            let result = |p: &Program, input: &mut [u32; 1]| {
                eval_at(p, &[0; 9], &mut Memory::new().with(0, input))
            };
            assert_eq!(result(&p, &mut input), result(&q, &mut input));
        }
    }
}
