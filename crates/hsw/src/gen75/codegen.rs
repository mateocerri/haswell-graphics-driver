//! IR to a Gen7.5 kernel: compute in SIMD8 or SIMD16, graphics stages in SIMD8.
//!
//! Register layout. A per-channel value takes w registers, w being 1 (SIMD8) or
//! 2 (SIMD16).
//!
//! Thread payload: r0 header (r0.1, r0.6, r0.7 = group x, y, z), r1-r2 shared
//! constants, then local x, y, z per channel. HEADER, ADDRESS and DATA (two
//! values, for a compare-and-swap) are one message and must be consecutive, as
//! must LOAD_HEADER and LOAD_ADDRESS. TMP holds an intermediate result within
//! one IR instruction, CONSTANT its constant operands: constants are loaded
//! where used and occupy no register otherwise.
//!
//! When the values do not fit, some live in scratch memory for their whole life:
//! each is computed into SPILL[0] and written out after the SPILL_HEADER, and
//! each use reads it back into SPILL[1..3].
//!
//! A fragment thread's payload is r0-r1, the barycentrics in r2-r3, then two
//! registers of plane coefficients for each input location. Its colour is g124 to
//! g127.
//!
//! A vertex thread takes two vertices. Its payload is r0, then a register for
//! each input location holding one vertex in each half. All four channels of a
//! half compute the same scalar for their vertex, so that the code is the same as
//! for other stages. It ends with a URB write of a header, the vertex header, the
//! position and the locations. Graphics stages have no scratch space.

use super::eu::{self, Src, math_function};
use crate::ir::{self, Op, Program, Stage, aop};

/// The most threads in a workgroup.
pub const MAX_THREADS: u32 = 64;
/// Values that do not fit the registers go to scratch memory: this much per
/// hardware thread, and room for this many thread ids.
pub const SCRATCH_BYTES: u32 = 0x10000;
pub const SCRATCH_IDS: u32 = 256;
/// The most dwords a kernel can take.
pub const KERNEL_DWORDS: usize = (ir::MAX * 16 + 48) * 4;

const LOCAL: u32 = 3;
const END: u32 = 127;
const LAST: u32 = 126;
const COLOUR: u32 = 124;
/// With several render targets, the message of each but the first: its header,
/// the first one's alpha, and from `COLOUR` its own colour.
const TARGET_MESSAGE: u32 = COLOUR - 3;
/// Texture unit 0 in the binding table of a pixel kernel.
const TEXTURE_ENTRY: u32 = 2;
/// Plane coefficients of location 0 in a fragment thread.
const PLANES: u32 = 4;
const BARYCENTRICS: u32 = 2;
const GROUP_DWORD: [u32; 3] = [1, 6, 7];

/// Invocations per thread: 16 only for a workgroup too big for 64 threads of 8,
/// as it leaves room for half as many live values.
pub fn simd(p: &Program) -> u32 {
    if p.stage == Stage::Compute && p.invocations() > u64::from(8 * MAX_THREADS) {
        16
    } else {
        8
    }
}

/// A buffer as the kernel sees it: `offset` bytes from the general state base, a
/// multiple of 4, and its length (0: not bound). See `ir` about indices.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct Buffer {
    pub offset: u32,
    pub dwords: u32,
}

pub type Buffers = [Buffer; ir::BUFFERS];

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    /// The program is empty or malformed, or uses a buffer that is not bound.
    Invalid,
    /// It does not fit the registers and the scratch space together.
    TooLarge,
}

#[derive(Clone, Copy)]
struct Layout {
    w: u32,
    exec: u32,
    header: u32,
    address: u32,
    data: u32,
    id: u32,
    load_header: u32,
    load_address: u32,
    tmp: u32,
    constant: u32,
    first: u32,
    last: u32,
    spill_header: u32,
    spill: [u32; 4],
}

impl Layout {
    /// `written` is the most dwords one message writes.
    fn new(simd: u32, header: u32, written: u32) -> Layout {
        let w = simd / 8;
        let address = header + 1;
        let data = address + w;
        let id = data + written.max(2) * w;
        let load_header = id + 3 * w + (w - 1); // so LOAD_ADDRESS is aligned
        let load_address = load_header + 1;
        let tmp = load_address + w;
        let constant = tmp + w;
        Layout {
            w,
            exec: if simd == 16 { eu::SIMD16 } else { eu::SIMD8 },
            header,
            address,
            data,
            id,
            load_header,
            load_address,
            tmp,
            constant,
            first: constant + 3 * w,
            last: LAST,
            spill_header: 0,
            spill: [0; 4],
        }
    }
}

/// Loads or writes of consecutive dwords that one message serves.
#[derive(Clone, Copy)]
struct Member {
    /// Which of the group this instruction is, and how many there are.
    at: u32,
    of: u32,
}

/// The value an element index is counted from, if it is not constant, how far
/// from it, and the instruction that reads it: `at`, unless an addition did.
fn base_and_offset(p: &Program, v: u32, at: usize) -> (Option<u32>, u32, usize) {
    let i = p.inst[v as usize];
    let constant = |v: u32| {
        let i = p.inst[v as usize];
        (i.op == Op::Const).then_some(i.imm)
    };
    let (from, c) = match (i.op, constant(i.a), constant(i.b)) {
        (Op::Const, ..) => return (None, i.imm, at),
        (Op::Add, _, Some(c)) => (i.a, c),
        (Op::Add, Some(c), _) => (i.b, c),
        _ => return (Some(v), 0, at),
    };
    let (base, offset, read) = base_and_offset(p, from, v as usize);
    (base, offset.wrapping_add(c), read)
}

/// Whether variable `var`, as read by instruction `read`, still holds the same at
/// instruction `at`: no store in between, nor anywhere in a loop around `at`
/// that `read` is outside of.
fn unchanged(p: &Program, var: u32, read: usize, at: usize) -> bool {
    let stores = |from: usize, to: usize| {
        let mut range = p.inst[from..to].iter();
        range.any(|i| i.op == Op::Store && i.a == var)
    };
    if p.inst[var as usize].op != Op::Var || read == at {
        return true;
    }
    // a loop entered after the read may come round again with a new value
    !stores(read, at)
        && (read + 1..at).all(|n| {
            if p.inst[n].op != Op::Loop {
                return true;
            }
            let end = loop_end(p, n + 1);
            end < at || !stores(at, end)
        })
}

/// An access's index as a base and an offset, both as of the access itself.
fn index_at(p: &Program, at: usize) -> (Option<u32>, u32) {
    let v = p.inst[at].a;
    match base_and_offset(p, v, at) {
        (Some(base), _, read) if !unchanged(p, base, read, at) => (Some(v), 0),
        (base, offset, _) => (base, offset),
    }
}

/// Whether an instruction between two members leaves them able to share a
/// message: it touches no memory, changes no variable and is in the same block.
fn harmless(op: Op) -> bool {
    !matches!(
        op,
        Op::Load
            | Op::Write
            | Op::Atomic
            | Op::Cmpxchg
            | Op::Store
            | Op::If
            | Op::Else
            | Op::Endif
            | Op::Loop
            | Op::BreakIf
            | Op::Endloop
            | Op::Barrier
            | Op::Fence
    )
}

/// Constants the hardware puts in a thread's registers before it starts: the
/// first registers of one buffer, from g1 on in a vertex thread and in a pixel
/// thread from g4 on, where the inputs' planes then move up.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Constants {
    pub slot: usize,
    /// Of 32 bytes each.
    pub registers: u32,
}

/// The most registers of constants.
pub const MAX_CONSTANT_REGISTERS: u32 = 16;

/// What `compile` expects in the registers, for the caller to set up: the
/// buffer a graphics shader reads the most elements of by a constant index. The
/// hardware takes it from a multiple of 32 bytes.
pub fn constants(p: &Program, buffers: &Buffers) -> Option<Constants> {
    if p.stage == Stage::Compute {
        return None;
    }
    let mut read = vec![std::collections::BTreeSet::new(); ir::BUFFERS];
    for (n, i) in p.inst.iter().enumerate() {
        let slot = i.imm as usize;
        if i.op != Op::Load || slot >= ir::BUFFERS || !buffers[slot].offset.is_multiple_of(32) {
            continue;
        }
        if let (None, at) = index_at(p, n)
            && at < buffers[slot].dwords.min(8 * MAX_CONSTANT_REGISTERS)
        {
            read[slot].insert(at);
        }
    }
    let (slot, elements) = read.iter().enumerate().max_by_key(|(_, e)| e.len())?;
    let last = elements.last()?;
    Some(Constants {
        slot,
        registers: last / 8 + 1,
    })
}

/// The element a load reads, if it is among the constants in registers.
fn pushed(p: &Program, at: usize, constants: Option<Constants>) -> Option<u32> {
    let c = constants?;
    let i = p.inst[at];
    if i.op != Op::Load || i.imm as usize != c.slot {
        return None;
    }
    match index_at(p, at) {
        (None, element) if element < 8 * c.registers => Some(element),
        _ => None,
    }
}

/// The accesses that can be merged, by instruction: up to four reads, or four
/// writes, of one buffer at consecutive elements.
fn groups(p: &Program, buffers: &Buffers, constants: Option<Constants>) -> Vec<Option<Member>> {
    let mut out: Vec<Option<Member>> = vec![None; p.inst.len()];
    for (n, first) in p.inst.iter().enumerate() {
        let in_registers = |at| pushed(p, at, constants).is_some();
        if !matches!(first.op, Op::Load | Op::Write) || out[n].is_some() || in_registers(n) {
            continue;
        }
        let slot = first.imm as usize;
        let dwords = if slot == ir::SHARED_BUFFER {
            p.shared
        } else {
            buffers[slot].dwords
        };
        let (base, offset) = index_at(p, n);
        let mut members = vec![n];
        for (m, i) in p.inst.iter().enumerate().skip(n + 1) {
            if members.len() as u32 == dwords.min(4) {
                break;
            }
            let next = offset.wrapping_add(members.len() as u32);
            if in_registers(m) {
                continue;
            }
            if i.op == first.op && i.imm == first.imm && index_at(p, m) == (base, next) {
                members.push(m);
            } else if !harmless(i.op) {
                break;
            }
        }
        if members.len() > 1 {
            let of = members.len() as u32;
            for (at, &m) in members.iter().enumerate() {
                out[m] = Some(Member { at: at as u32, of });
            }
        }
    }
    out
}

/// What one attempt carries over to the next.
#[derive(Default)]
struct Spills {
    /// The scratch slot of each value kept in memory.
    slot: Vec<Option<u32>>,
    count: u32,
}

enum Failure {
    Error(Error),
    /// A value was added to the spills: start over.
    Again,
}

struct Emitter<'a> {
    p: &'a Program,
    r: Layout,
    slot: &'a [Option<u32>],
    reg: Vec<u32>,
    code: Vec<eu::Inst>,
}

impl Emitter<'_> {
    fn op(&mut self, op: u32, flags: u32, dst: u32, a: Src, b: Src) {
        self.code
            .push(eu::alu(op, self.r.exec, flags, (dst, 0), a, b));
    }

    /// A SIMD1 or SIMD8 move that ignores the dispatch mask.
    fn mov_all(&mut self, width: u32, dst: u32, dword: u32, src: Src) {
        self.code.push(eu::alu(
            eu::MOV,
            width,
            eu::ALL_CHANNELS,
            (dst, dword),
            src,
            Src::None,
        ));
    }

    fn typed(&mut self, op: u32, flags: u32, types: (u32, u32), dst: u32, a: Src, b: Src) {
        self.code
            .push(eu::alu_typed(op, self.r.exec, flags, types, (dst, 0), a, b));
    }

    /// The message header holds the 1 KB aligned part of a buffer's position and
    /// the per-channel offsets the rest. Writes to `dst` the byte offset of
    /// element `index`.
    fn address(&mut self, dst: u32, index: Src, b: Buffer) {
        if b.dwords & b.dwords.wrapping_sub(1) == 0 {
            self.op(eu::AND, 0, dst, index, Src::Imm(b.dwords.wrapping_sub(1)));
        } else {
            self.op(eu::CMP, eu::cond(eu::LESS), dst, index, Src::Imm(b.dwords));
            self.op(eu::SEL, eu::PREDICATED, dst, index, Src::Imm(b.dwords - 1));
        }
        self.op(eu::SHL, 0, dst, Src::Grf(dst), Src::Imm(2));
        if b.offset & 1023 != 0 {
            self.op(eu::ADD, 0, dst, Src::Grf(dst), Src::Imm(b.offset & 1023));
        }
    }

    /// As `address`, for a message of several dwords: an index too high is
    /// brought down, never wrapped, so that the last dword stays inside.
    fn clamp(&mut self, dst: u32, index: Src, b: Buffer) {
        self.op(eu::CMP, eu::cond(eu::LESS), dst, index, Src::Imm(b.dwords));
        self.op(eu::SEL, eu::PREDICATED, dst, index, Src::Imm(b.dwords - 1));
        self.op(eu::SHL, 0, dst, Src::Grf(dst), Src::Imm(2));
        if b.offset & 1023 != 0 {
            self.op(eu::ADD, 0, dst, Src::Grf(dst), Src::Imm(b.offset & 1023));
        }
    }

    /// A read, write or atomic on a buffer or on shared memory. `dst` is 0 if
    /// nothing is returned; `operands` are the index, value and comparand.
    fn memory_access(
        &mut self,
        kind: u32,
        buffer: Buffer,
        shared: bool,
        dst: u32,
        [index, value, compare]: [Src; 3],
        [atomic_op, channels]: [u32; 2],
    ) {
        let r = self.r;
        let simd = r.w * 8;
        let read = kind == eu::UNTYPED_READ;
        let header = if read { r.load_header } else { r.header };
        let at = if read { r.load_address } else { r.address };
        let mut data = 0;

        if !shared {
            if read {
                self.mov_all(eu::SIMD8, header, 0, Src::Grf(r.header));
                // dword 7 masks channels: compute threads arrive with it set,
                // graphics threads with other things there
                if self.p.stage != Stage::Compute {
                    self.mov_all(eu::SIMD1, header, 7, Src::Imm(0xFFFF));
                }
            }
            self.mov_all(eu::SIMD1, header, 5, Src::Imm(buffer.offset & !1023));
        }
        // the clamp keeps all the dwords of the message inside the buffer
        let clamped = if channels > 1 {
            Buffer {
                dwords: buffer.dwords - (channels - 1),
                ..buffer
            }
        } else {
            buffer
        };
        if channels > 1 {
            self.clamp(at, index, clamped);
        } else {
            self.address(at, index, buffer);
        }
        if !read {
            if atomic_op == aop::CMPXCHG {
                self.op(eu::MOV, 0, r.data, compare, Src::None);
                data = 1;
            }
            self.op(eu::MOV, 0, r.data + data * r.w, value, Src::None);
            data += 1;
        }
        let bti = if shared {
            eu::BTI_SHARED
        } else {
            eu::BTI_STATELESS
        };
        // the other dwords of a merged write are in place already
        if !read && channels > 1 {
            data = channels;
        }
        let mlen = u32::from(!shared) + r.w + data * r.w;
        let rlen = if dst != 0 { channels * r.w } else { 0 };
        let mut descriptor = eu::untyped_descriptor(kind, simd, bti, mlen, rlen, atomic_op);
        if channels > 1 {
            descriptor = eu::with_channels(descriptor, channels);
        }
        self.code.push(eu::data_port(
            simd,
            dst,
            if shared { at } else { header },
            descriptor,
        ));
    }

    /// Sends the merged write whose address and data are in place.
    fn send_write(&mut self, shared: bool, channels: u32) {
        let r = self.r;
        let simd = r.w * 8;
        let (from, bti) = if shared {
            (r.address, eu::BTI_SHARED)
        } else {
            (r.header, eu::BTI_STATELESS)
        };
        let mlen = u32::from(!shared) + r.w + channels * r.w;
        let descriptor = eu::untyped_descriptor(eu::UNTYPED_WRITE, simd, bti, mlen, 0, 0);
        let descriptor = eu::with_channels(descriptor, channels);
        self.code.push(eu::data_port(simd, 0, from, descriptor));
    }

    /// The source for value `v`, loading it first if it is a constant or lives in
    /// scratch memory.
    fn operand(&mut self, v: usize, slot: usize) -> Src {
        let r = self.r;
        if let Some(spill) = self.slot[v] {
            let at = r.spill[1 + slot];
            self.code.push(eu::scratch_read(r.w * 8, at, spill * r.w));
            return Src::Grf(at);
        }
        if self.p.inst[v].op != Op::Const {
            return Src::Grf(self.reg[v]);
        }
        let at = r.constant + slot as u32 * r.w;
        self.op(eu::MOV, 0, at, Src::Imm(self.p.inst[v].imm), Src::None);
        Src::Grf(at)
    }

    /// The header and colours of the write to a target after the first, whose
    /// colours are kept from g`colour`.
    fn target_message(&mut self, target: u32, colour: u32) {
        let header = TARGET_MESSAGE;
        for register in 0..2 {
            self.mov_all(eu::SIMD8, header + register, 0, Src::Grf(register));
        }
        // bit 11: the first target's alpha is in the message
        self.code.push(eu::alu(
            eu::OR,
            eu::SIMD1,
            eu::ALL_CHANNELS,
            (header, 0),
            Src::Scalar(0, 0),
            Src::Imm(0x800),
        ));
        self.mov_all(eu::SIMD1, header, 2, Src::Imm(target));
        self.mov_all(eu::SIMD8, header + 2, 0, Src::Grf(colour + 3));
        for c in 0..4 {
            let from = Src::Grf(colour + 4 * target + c);
            self.mov_all(eu::SIMD8, COLOUR + c, 0, from);
        }
    }

    fn spill(&mut self, slot: u32) {
        let r = self.r;
        self.code
            .push(eu::scratch_write(r.w * 8, r.spill_header, slot * r.w));
    }
}

fn is_sample(i: &ir::Inst) -> bool {
    matches!(i.op, Op::Sample | Op::SampleBias)
}

/// Checks block nesting and visibility, and finds for each value the last
/// instruction that needs its register.
fn analyse(p: &Program) -> Option<Vec<usize>> {
    let count = p.inst.len();
    let writes = p.has_writes();
    if !(1..=ir::MAX).contains(&count) {
        return None;
    }
    if (0..3).any(|axis| p.local(axis) > ir::MAX_LOCAL)
        || p.invocations() > u64::from(ir::MAX_LOCAL)
    {
        return None;
    }
    if !writes && !p.inst[count - 1].op.has_value() {
        return None;
    }
    let mut block = vec![None; count]; // innermost IF, ELSE or LOOP around each
    let mut open: Vec<usize> = Vec::new();
    let mut last_use = vec![0; count];
    for (n, i) in p.inst.iter().enumerate() {
        let inner = open.last().map(|&o| p.inst[o].op);
        match i.op {
            Op::Else if inner != Some(Op::If) => return None,
            Op::Endif if inner != Some(Op::If) && inner != Some(Op::Else) => return None,
            Op::Endloop if inner != Some(Op::Loop) => return None,
            Op::BreakIf if !open.iter().any(|&o| p.inst[o].op == Op::Loop) => return None,
            _ => {}
        }
        if matches!(i.op, Op::Else | Op::Endif | Op::Endloop) {
            open.pop();
        }
        block[n] = open.last().copied();
        last_use[n] = n;

        for &v in [i.a, i.b, i.c].iter().take(i.op.operands()) {
            let v = v as usize;
            if v >= n || !p.inst[v].op.has_value() {
                return None;
            }
            // defined around here?
            let mut depth = open.len();
            while depth > 0 && Some(open[depth - 1]) != block[v] {
                depth -= 1;
            }
            if block[v].is_some() && depth == 0 {
                return None;
            }
            last_use[v] = n;
            // used inside a loop it was defined outside of: live to the end
            for &o in &open[depth..] {
                if p.inst[o].op == Op::Loop {
                    let mut end = o + 1;
                    loop {
                        end = p.block_end(end)?;
                        if p.inst[end].op == Op::Endloop {
                            break;
                        }
                        end += 1;
                    }
                    last_use[v] = last_use[v].max(end);
                }
            }
        }
        if i.op == Op::Store && p.inst[i.a as usize].op != Op::Var {
            return None;
        }
        if matches!(i.op, Op::If | Op::Else | Op::Loop) {
            open.push(n);
        }
    }
    if !open.is_empty() {
        return None;
    }
    if !writes {
        last_use[count - 1] = count; // the result stays live
    }
    Some(last_use)
}

/// The nearest loop still open at instruction `n`.
fn enclosing_loop(p: &Program, n: usize) -> usize {
    let mut open = 0;
    for m in (0..n).rev() {
        match p.inst[m].op {
            Op::Endloop => open += 1,
            Op::Loop if open == 0 => return m,
            Op::Loop => open -= 1,
            _ => {}
        }
    }
    unreachable!("analyse() admits breaks and loop ends only inside loops")
}

/// The next ENDLOOP at the depth of `from`.
fn loop_end(p: &Program, from: usize) -> usize {
    let mut end = from;
    loop {
        end = p.block_end(end).expect("open loop");
        if p.inst[end].op == Op::Endloop {
            return end;
        }
    }
}

/// One more than the highest location of its own an input is read from.
pub fn user_inputs(p: &Program) -> u32 {
    let used = p.inst.iter().filter(|i| i.op == Op::Input);
    let own = used.map(|i| i.imm / 4 + 1);
    own.filter(|&n| n <= ir::SYSTEM_LOCATION).max().unwrap_or(0)
}

/// One more than the highest output slot a program writes, at least one.
fn outputs_written(p: &Program) -> u32 {
    let written = p.inst.iter().filter(|i| i.op == Op::Output);
    written.map(|i| i.imm / 4 + 1).max().unwrap_or(1)
}

/// One attempt, with the values in `spills` kept in memory.
fn attempt(
    p: &Program,
    buffers: &Buffers,
    registers: Option<u32>,
    last_use: &[usize],
    spills: &mut Spills,
) -> Result<Vec<u32>, Failure> {
    let simd = simd(p);
    let fragment = p.stage == Stage::Fragment;
    let vertex = p.stage == Stage::Vertex;
    let graphics = fragment || vertex;
    let locations = |op: Op, first_slot: u32| {
        let used = p.inst.iter().filter(|i| i.op == op);
        used.map(|i| (i.imm / 4 + 1).saturating_sub(first_slot))
            .max()
            .unwrap_or(0)
    };
    // the URB message: header, vertex header, position, locations
    let urb_length = 3 + locations(Op::Output, 1);
    let urb = END + 1 - urb_length;
    // the vertex's and instance's numbers arrive right after the attributes
    let attributes = user_inputs(p);
    let numbered = p
        .inst
        .iter()
        .any(|i| i.op == Op::Input && i.imm >= 4 * ir::SYSTEM_LOCATION);
    let constants = constants(p, buffers);
    // a vertex shader's constants come before its attributes
    let pushed_registers = constants.map_or(0, |c| c.registers);
    let payload = match p.stage {
        Stage::Fragment => PLANES + pushed_registers + 2 * locations(Op::Input, 0),
        Stage::Vertex => 1 + pushed_registers + attributes + u32::from(numbered),
        Stage::Compute => LOCAL + 3 * (simd / 8),
    };
    let merged = groups(p, buffers, constants);
    let longest = |op: Op| {
        let of = p.inst.iter().zip(&merged).filter(|(i, _)| i.op == op);
        of.filter_map(|(_, m)| m.map(|m| m.of)).max().unwrap_or(0)
    };
    let mut r = Layout::new(simd, payload, longest(Op::Write));
    // the targets the shader writes, and where their colours are kept until the
    // end: a single one is built where it is sent from
    let targets = outputs_written(p);
    let colour = match targets {
        1 => COLOUR,
        _ => TARGET_MESSAGE - 4 * targets,
    };
    if fragment {
        r.last = colour - 1;
    } else if vertex {
        r.last = urb - 1;
    }
    let (w, exec) = (r.w, r.exec);
    // a sample's message (header, a bias if any, u, v) and the four registers
    // it returns
    let samples = p.inst.iter().any(is_sample);
    let biased = p.inst.iter().any(|i| i.op == Op::SampleBias);
    let message = if samples {
        r.last -= 7 + u32::from(biased);
        r.last + 1
    } else {
        0
    };
    // where a merged read's dwords arrive
    let read = longest(Op::Load);
    let area = if read > 0 {
        r.last -= read * w;
        r.last + 1
    } else {
        0
    };
    // which pixels are still to be written
    let kills = p.inst.iter().any(|i| i.op == Op::Discard);
    let live = if kills {
        r.last -= w;
        r.last + 1
    } else {
        0
    };
    if let Some(registers) = registers {
        r.last = r.last.min(r.first + registers * w - 1);
    }
    if spills.count > 0 {
        r.spill_header = r.first | 1; // so that SPILL[0] is even
        for q in 0..4 {
            r.spill[q] = r.spill_header + 1 + q as u32 * w;
        }
        let first = r.spill_header + 1 + 4 * w;
        if registers.is_some() {
            r.last += first - r.first;
        }
        r.first = first;
        r.last = r.last.min(LAST);
    }

    let count = p.inst.len();
    let out = buffers[1]; // where the last value goes
    let mut owner: [Option<usize>; LAST as usize + 1] = [None; LAST as usize + 1];
    let mut e = Emitter {
        p,
        r,
        slot: &spills.slot,
        reg: vec![0; count],
        code: Vec::new(),
    };
    // where each instruction starts and where its jump goes, patched at the end
    let mut start = vec![0usize; count + 1];
    let mut jump: Vec<Option<usize>> = vec![None; count];
    let mut new_victim = None;

    if p.shared != 0 {
        e.code.push(eu::load_shared_index());
    }
    if spills.count > 0 {
        e.mov_all(eu::SIMD8, r.spill_header, 0, Src::Grf(0));
    }
    if fragment {
        for c in 0..4 * targets {
            e.mov_all(eu::SIMD8, colour + c, 0, Src::Imm(0));
        }
        if kills {
            e.mov_all(eu::SIMD8, live, 0, Src::Imm(!0));
        }
    } else if vertex {
        // the header carries the entries' handles; enable every channel
        e.mov_all(eu::SIMD8, urb, 0, Src::Grf(0));
        e.code.push(eu::alu(
            eu::OR,
            eu::SIMD1,
            eu::ALL_CHANNELS,
            (urb, 5),
            Src::Scalar(urb, 5),
            Src::Imm(0xFF00),
        ));
        for register in urb + 1..=END {
            e.mov_all(eu::SIMD8, register, 0, Src::Imm(0));
        }
    } else {
        e.mov_all(eu::SIMD8, r.header, 0, Src::Imm(0));
        e.mov_all(eu::SIMD1, r.header, 5, Src::Imm(out.offset & !1023));
        e.mov_all(eu::SIMD1, r.header, 7, Src::Imm(0xFFFF));
    }
    // global id = group * size + local
    for axis in 0..if graphics { 0 } else { 3 } {
        let id = r.id + axis * w;
        e.op(
            eu::MOV,
            0,
            r.tmp,
            Src::Imm(p.local(axis as usize)),
            Src::None,
        );
        let group = Src::Scalar(0, GROUP_DWORD[axis as usize]);
        e.op(eu::MUL, 0, id, group, Src::Grf(r.tmp));
        e.op(eu::ADD, 0, id, Src::Grf(id), Src::Grf(LOCAL + axis * w));
    }

    for (n, &i) in p.inst.iter().enumerate() {
        let operands = i.op.operands();
        start[n] = e.code.len();
        if i.op == Op::Const {
            continue;
        }
        // Operands are read before the destination is written, so a register
        // whose value dies here can be reused by this instruction.
        for q in r.first..=r.last {
            if owner[q as usize].is_some_and(|v| last_use[v] <= n) {
                owner[q as usize] = None;
            }
        }
        let mut dst = 0;
        if i.op.has_value() && e.slot[n].is_some() {
            dst = r.spill[0];
        } else if i.op.has_value() {
            dst = r.first;
            while dst + w - 1 <= r.last && owner[dst as usize].is_some() {
                dst += w;
            }
            if dst + w - 1 > r.last {
                // spill whichever is needed again last, and start over
                let mut victim = n;
                for q in (r.first..=r.last).step_by(w as usize) {
                    if let Some(v) = owner[q as usize]
                        && last_use[v] > last_use[victim]
                    {
                        victim = v;
                    }
                }
                new_victim = Some(victim);
                break;
            }
            owner[dst as usize] = Some(n);
            e.reg[n] = dst;
        }

        // a STORE's first operand is the variable being written, not a source
        let a = if operands > 0 && i.op != Op::Store {
            e.operand(i.a as usize, 0)
        } else {
            Src::None
        };
        let b = if operands > 1 {
            e.operand(i.b as usize, 1)
        } else {
            Src::None
        };
        let c = if operands > 2 {
            e.operand(i.c as usize, 2)
        } else {
            Src::None
        };

        match i.op {
            Op::Input if vertex => {
                let location = (i.imm / 4).min(attributes);
                let from = Src::Halves(1 + pushed_registers + location, i.imm % 4);
                e.op(eu::MOV, 0, dst, from, Src::None);
            }
            Op::Input => {
                let (location, component) = (i.imm / 4, i.imm % 4);
                let plane = PLANES + pushed_registers + 2 * location + component / 2;
                e.code
                    .push(eu::pln(dst, plane, (component % 2) * 4, BARYCENTRICS));
            }
            Op::Output if vertex => {
                let Src::Grf(value) = a else {
                    unreachable!("operands are registers")
                };
                let register = urb + 2 + i.imm / 4;
                for half in [0, 4] {
                    let from = Src::Scalar(value, half);
                    e.mov_all(eu::SIMD1, register, half + i.imm % 4, from);
                }
            }
            Op::Output => e.op(eu::MOV, 0, colour + i.imm, a, Src::None),
            Op::Id => {
                let src = match i.imm {
                    0..=2 => Src::Grf(r.id + i.imm * w),
                    3..=5 => Src::Grf(LOCAL + (i.imm - 3) * w),
                    6..=8 => Src::Scalar(0, GROUP_DWORD[i.imm as usize - 6]),
                    _ => return Err(Failure::Error(Error::Invalid)),
                };
                e.op(eu::MOV, 0, dst, src, Src::None);
            }
            Op::Add => e.op(eu::ADD, 0, dst, a, b),
            Op::And => e.op(eu::AND, 0, dst, a, b),
            Op::Or => e.op(eu::OR, 0, dst, a, b),
            Op::Xor => e.op(eu::XOR, 0, dst, a, b),
            Op::Shl => e.op(eu::SHL, 0, dst, a, b),
            Op::Shr => e.op(eu::SHR, 0, dst, a, b),
            Op::Mul => {
                // A dword multiply only takes 16 bits of its second operand:
                // a * b = a * b.low + (a * b.high << 16). The destination may
                // share a register with a source, so it is written last.
                let (low, high) = (r.tmp, r.load_address);
                e.op(eu::AND, 0, low, b, Src::Imm(0xFFFF));
                e.op(eu::MUL, 0, low, a, Src::Grf(low));
                e.op(eu::SHR, 0, high, b, Src::Imm(16));
                e.op(eu::MUL, 0, high, a, Src::Grf(high));
                e.op(eu::SHL, 0, high, Src::Grf(high), Src::Imm(16));
                e.op(eu::ADD, 0, dst, Src::Grf(low), Src::Grf(high));
            }
            Op::Ult => e.op(eu::CMP, eu::cond(eu::LESS), dst, a, b),
            Op::Ieq => e.op(eu::CMP, eu::cond(eu::EQUAL), dst, a, b),
            Op::Select => {
                // set the flag register from c, then pick per channel
                e.op(eu::CMP, eu::cond(eu::NOT_EQUAL), r.tmp, c, Src::Imm(0));
                e.op(eu::SEL, eu::PREDICATED, dst, a, b);
            }
            Op::Fadd => e.typed(eu::ADD, 0, (eu::F, eu::F), dst, a, b),
            Op::Fmul => e.typed(eu::MUL, 0, (eu::F, eu::F), dst, a, b),
            Op::U2f => e.typed(eu::MOV, 0, (eu::F, eu::UD), dst, a, Src::None),
            Op::I2f => e.typed(eu::MOV, 0, (eu::F, eu::D), dst, a, Src::None),
            Op::F2u => e.typed(eu::MOV, 0, (eu::UD, eu::F), dst, a, Src::None),
            Op::F2i => e.typed(eu::MOV, 0, (eu::D, eu::F), dst, a, Src::None),
            Op::Flt => e.typed(eu::CMP, eu::cond(eu::LESS), (eu::F, eu::F), dst, a, b),
            Op::Feq => e.typed(eu::CMP, eu::cond(eu::EQUAL), (eu::F, eu::F), dst, a, b),
            // by a power of two, a shift or a mask; the math unit does the rest
            Op::Udiv | Op::Urem
                if p.inst[i.b as usize].op == Op::Const
                    && p.inst[i.b as usize].imm.is_power_of_two() =>
            {
                let d = p.inst[i.b as usize].imm;
                if i.op == Op::Urem {
                    e.op(eu::AND, 0, dst, a, Src::Imm(d - 1));
                } else {
                    e.op(eu::SHR, 0, dst, a, Src::Imm(d.trailing_zeros()));
                }
            }
            Op::Udiv | Op::Urem => {
                let function = if i.op == Op::Udiv {
                    math_function::QUOTIENT
                } else {
                    math_function::REMAINDER
                };
                for half in 0..w {
                    let flags = if half != 0 { eu::SECOND_HALF } else { 0 };
                    e.code.push(eu::math(
                        function,
                        eu::SIMD8,
                        flags,
                        eu::UD,
                        dst + half,
                        a.offset(half),
                        b.offset(half),
                    ));
                }
            }
            Op::Floor => e.typed(eu::RNDD, 0, (eu::F, eu::F), dst, a, Src::None),
            Op::Trunc => e.typed(eu::RNDZ, 0, (eu::F, eu::F), dst, a, Src::None),
            Op::Round => e.typed(eu::RNDE, 0, (eu::F, eu::F), dst, a, Src::None),
            Op::Fract => e.typed(eu::FRC, 0, (eu::F, eu::F), dst, a, Src::None),
            Op::Sqrt | Op::Rsq | Op::Inv | Op::Log2 | Op::Exp2 | Op::Sin | Op::Cos | Op::Pow => {
                let function = match i.op {
                    Op::Sqrt => math_function::SQRT,
                    Op::Rsq => math_function::RSQ,
                    Op::Inv => math_function::INV,
                    Op::Log2 => math_function::LOG,
                    Op::Exp2 => math_function::EXP,
                    Op::Sin => math_function::SIN,
                    Op::Cos => math_function::COS,
                    _ => math_function::POW,
                };
                e.code.push(eu::math(function, exec, 0, eu::F, dst, a, b));
            }
            Op::Sample | Op::SampleBias => {
                let (unit, component) = (i.imm / 4, i.imm % 4);
                // the four components of one sample follow each other, and
                // one message brings them all
                let asked = n > 0 && {
                    let last = p.inst[n - 1];
                    let bias = i.op == Op::Sample || last.c == i.c;
                    last.op == i.op && (last.a, last.b, last.imm / 4) == (i.a, i.b, unit) && bias
                };
                // the registers before u and v, and in all
                let first = 1 + u32::from(i.op == Op::SampleBias);
                let length = first + 2;
                if !asked {
                    // the thread's header, dword 3 pointing at this unit's
                    // sampler state
                    e.mov_all(eu::SIMD8, message, 0, Src::Grf(0));
                    e.mov_all(eu::SIMD1, message, 2, Src::Imm(0));
                    if unit > 0 {
                        e.code.push(eu::alu(
                            eu::ADD,
                            eu::SIMD1,
                            eu::ALL_CHANNELS,
                            (message, 3),
                            Src::Scalar(0, 3),
                            Src::Imm(32 * unit),
                        ));
                    }
                    e.op(eu::MOV, 0, message + first, a, Src::None);
                    e.op(eu::MOV, 0, message + first + 1, b, Src::None);
                    let entry = TEXTURE_ENTRY + unit;
                    let send = if i.op == Op::SampleBias {
                        e.op(eu::MOV, 0, message + 1, c, Src::None);
                        eu::sample_bias8_2d(message + length, message, entry)
                    } else {
                        eu::sample8_2d(message + length, message, entry)
                    };
                    e.code.push(send);
                }
                let from = Src::Grf(message + length + component);
                e.op(eu::MOV, 0, dst, from, Src::None);
            }
            Op::Load if pushed(p, n, constants).is_some() => {
                let element = pushed(p, n, constants).unwrap_or(0);
                let first = if vertex { 1 } else { PLANES };
                let from = Src::Scalar(first + element / 8, element % 8);
                e.op(eu::MOV, 0, dst, from, Src::None);
            }
            Op::Load | Op::Write | Op::Atomic | Op::Cmpxchg => {
                let atomic = matches!(i.op, Op::Atomic | Op::Cmpxchg);
                let slot = if atomic { i.imm & 0xFF } else { i.imm } as usize;
                let shared = slot == ir::SHARED_BUFFER;
                let buffer = if shared {
                    Buffer {
                        offset: 0,
                        dwords: p.shared,
                    }
                } else {
                    buffers[slot]
                };
                let kind = if atomic {
                    eu::UNTYPED_ATOMIC
                } else if i.op == Op::Load {
                    eu::UNTYPED_READ
                } else {
                    eu::UNTYPED_WRITE
                };
                let atomic_op = match i.op {
                    Op::Cmpxchg => aop::CMPXCHG,
                    Op::Atomic => i.imm >> 8,
                    _ => 0,
                };
                match merged[n] {
                    None => {
                        e.memory_access(kind, buffer, shared, dst, [a, b, c], [atomic_op, 1]);
                    }
                    Some(Member { at, of }) if i.op == Op::Load => {
                        // the first asks for all of them
                        if at == 0 {
                            e.memory_access(kind, buffer, shared, area, [a, b, c], [0, of]);
                        }
                        e.op(eu::MOV, 0, dst, Src::Grf(area + at * w), Src::None);
                    }
                    Some(Member { at, of }) => {
                        // each puts its value in the payload, after the
                        // address the first one computes
                        if at == 0 {
                            let to = if shared { r.address } else { r.header };
                            if !shared {
                                e.mov_all(eu::SIMD1, to, 5, Src::Imm(buffer.offset & !1023));
                            }
                            let short = Buffer {
                                dwords: buffer.dwords - (of - 1),
                                ..buffer
                            };
                            e.clamp(r.address, a, short);
                        }
                        e.op(eu::MOV, 0, r.data + at * w, b, Src::None);
                        if at + 1 == of {
                            e.send_write(shared, of);
                        }
                    }
                }
            }
            Op::Dpdx | Op::Dpdy => {
                let Src::Grf(from) = a else {
                    unreachable!("operands are registers");
                };
                e.code.push(match i.op {
                    Op::Dpdx => eu::ddx(dst, from),
                    _ => eu::ddy(dst, from),
                });
            }
            // in the channels that got here
            Op::Discard => e.op(eu::MOV, 0, live, Src::Imm(0), Src::None),
            Op::Barrier | Op::Fence => {
                // both take a header: r0.2, of which the barrier id is kept
                e.code.push(eu::alu(
                    eu::AND,
                    eu::SIMD8,
                    eu::ALL_CHANNELS,
                    (r.tmp, 0),
                    Src::Scalar(0, 2),
                    Src::Imm(0x0F00_0000),
                ));
                if i.op == Op::Fence {
                    e.code.push(eu::memory_fence(r.tmp));
                } else {
                    e.code.push(eu::barrier(r.tmp));
                    e.code.push(eu::wait());
                }
            }
            Op::Var => e.op(eu::MOV, 0, dst, a, Src::None),
            Op::Store => {
                if let Some(slot) = e.slot[i.a as usize] {
                    e.op(eu::MOV, 0, r.spill[0], b, Src::None);
                    e.spill(slot);
                } else {
                    e.op(eu::MOV, 0, e.reg[i.a as usize], b, Src::None);
                }
            }
            Op::If | Op::BreakIf => {
                e.op(eu::CMP, eu::cond(eu::NOT_EQUAL), r.tmp, a, Src::Imm(0));
                jump[n] = Some(e.code.len());
                e.code.push([0; 4]);
            }
            Op::Else | Op::Endif | Op::Endloop => {
                jump[n] = Some(e.code.len());
                e.code.push([0; 4]);
            }
            Op::Loop => {}
            Op::Const => unreachable!(),
        }
        if i.op.has_value()
            && let Some(slot) = e.slot[n]
        {
            e.spill(slot);
        }
    }

    if let Some(victim) = new_victim {
        if graphics {
            return Err(Failure::Error(Error::TooLarge));
        }
        if (spills.count + 1) * w * 32 > SCRATCH_BYTES {
            return Err(Failure::Error(Error::TooLarge));
        }
        spills.slot[victim] = Some(spills.count);
        spills.count += 1;
        return Err(Failure::Again);
    }
    start[count] = e.code.len();

    // Jumps: distances in 8-byte units, so 2 per instruction.
    for n in 0..count {
        let Some(at) = jump[n] else { continue };
        let to = |target: usize| (target as i32 - at as i32) * 2;
        let mut o = match p.inst[n].op {
            Op::If => {
                let mid = p.block_end(n + 1).expect("open IF");
                let end = if p.inst[mid].op == Op::Else {
                    p.block_end(mid + 1).expect("open ELSE")
                } else {
                    mid
                };
                let jip = if mid == end {
                    start[end]
                } else {
                    jump[mid].expect("ELSE has a jump") + 1
                };
                eu::if_(to(jip), to(start[end]))
            }
            Op::Else => eu::else_(to(start[p.block_end(n + 1).expect("open ELSE")])),
            Op::Endif => eu::endif(),
            Op::BreakIf => {
                let end = loop_end(p, enclosing_loop(p, n) + 1);
                let block = p.block_end(n + 1).expect("open block");
                let jip = if block == end {
                    start[end]
                } else {
                    start[block]
                };
                eu::break_(to(jip), to(start[end]))
            }
            _ => eu::while_(to(start[enclosing_loop(p, n)])),
        };
        if simd == 16 {
            eu::widen(&mut o);
        }
        e.code[at] = o;
    }

    if graphics {
        if !fragment {
            e.code.push(eu::urb_write_eot(urb, urb_length));
        } else {
            if kills {
                // the flag keeps the pixels started and not discarded, and
                // only those are written
                e.code.push(eu::load_pixel_mask());
                e.op(
                    eu::CMP,
                    eu::PREDICATED | eu::cond(eu::NOT_EQUAL),
                    r.tmp,
                    Src::Grf(live),
                    Src::Imm(0),
                );
            }
            let predicate = if kills { eu::PREDICATED } else { 0 };
            for target in 0..targets {
                let last = target + 1 == targets;
                let mut write = if target == 0 {
                    eu::rt_write8(colour, eu::RT_ENTRY, false, last)
                } else {
                    e.target_message(target, colour);
                    if kills {
                        e.code.push(eu::store_pixel_mask(TARGET_MESSAGE));
                    }
                    let entry = eu::MORE_RT_ENTRIES + target - 1;
                    eu::rt_write8(TARGET_MESSAGE, entry, true, last)
                };
                if target == 0 {
                    write[0] |= predicate;
                }
                e.code.push(write);
            }
        }
        return Ok(e.code.into_iter().flatten().collect());
    }
    if !p.has_writes() {
        // store the last value
        let value = e.operand(count - 1, 0);
        e.address(r.address, Src::Grf(r.id), out);
        e.op(eu::MOV, 0, r.data, value, Src::None);
        e.code.push(eu::stateless_write(simd, r.header));
    }
    e.mov_all(eu::SIMD8, END, 0, Src::Grf(0));
    e.code.push(eu::thread_end(END));
    Ok(e.code.into_iter().flatten().collect())
}

/// Compiles a program to kernel dwords.
pub fn compile(p: &Program, buffers: &Buffers) -> Result<Vec<u32>, Error> {
    compile_limited(p, buffers, None)
}

/// As `compile`, leaving the values only `registers` registers, to make tests
/// spill.
pub fn compile_limited(
    p: &Program,
    buffers: &Buffers,
    registers: Option<u32>,
) -> Result<Vec<u32>, Error> {
    // graphics stages read their uniforms over and over, a message each time.
    // Without scratch space the longer lives may not fit: then as written
    let shared = (p.stage != Stage::Compute)
        .then(|| compile_as_written(&p.without_repeats(), buffers, registers).ok())
        .flatten();
    let code = match shared {
        Some(code) => code,
        None => compile_as_written(p, buffers, registers)?,
    };
    crate::dump::write("kernel.bin", || crate::dump::bytes(&code));
    Ok(code)
}

fn compile_as_written(
    p: &Program,
    buffers: &Buffers,
    registers: Option<u32>,
) -> Result<Vec<u32>, Error> {
    let last_use = analyse(p).ok_or(Error::Invalid)?;
    let foreign = p.inst.iter().any(|i| match p.stage {
        Stage::Compute => matches!(
            i.op,
            Op::Input | Op::Output | Op::Discard | Op::Dpdx | Op::Dpdy
        ),
        Stage::Fragment => matches!(i.op, Op::Id | Op::Barrier | Op::Fence),
        Stage::Vertex => {
            let pixels = matches!(i.op, Op::Discard | Op::Dpdx | Op::Dpdy);
            matches!(i.op, Op::Id | Op::Barrier | Op::Fence) || pixels || is_sample(i)
        }
    });
    let textured = |i: &ir::Inst| {
        is_sample(i) && (p.stage != Stage::Fragment || i.imm / 4 >= ir::MAX_TEXTURES as u32)
    };
    if p.inst.iter().any(textured) {
        return Err(Error::Invalid);
    }
    let outputs = match p.stage {
        Stage::Vertex => 4 * ir::MAX_SLOTS as u32,
        _ => 4 * ir::MAX_TARGETS as u32,
    };
    // a vertex shader has one location more, for the vertex's and instance's numbers
    let inputs = 4 * match p.stage {
        Stage::Vertex => ir::SYSTEM_LOCATION + 1,
        _ => ir::MAX_LOCATIONS,
    };
    let beyond = p.inst.iter().any(|i| {
        (i.op == Op::Output && i.imm >= outputs) || (i.op == Op::Input && i.imm >= inputs)
    });
    if foreign || beyond {
        return Err(Error::Invalid);
    }
    if !p.has_writes() && buffers[1].dwords == 0 {
        return Err(Error::Invalid);
    }
    if p.shared > ir::MAX_SHARED || p.shared & p.shared.wrapping_sub(1) != 0 {
        return Err(Error::Invalid);
    }
    for i in &p.inst {
        let slot = match i.op {
            Op::Load | Op::Write => i.imm,
            Op::Atomic | Op::Cmpxchg => i.imm & 0xFF,
            _ => continue,
        } as usize;
        let bound = if slot == ir::SHARED_BUFFER {
            p.shared != 0
        } else {
            slot < ir::BUFFERS && buffers[slot].dwords != 0
        };
        if !bound {
            return Err(Error::Invalid);
        }
    }
    let mut spills = Spills {
        slot: vec![None; p.inst.len()],
        count: 0,
    };
    loop {
        match attempt(p, buffers, registers, &last_use, &mut spills) {
            Ok(code) => return Ok(code),
            Err(Failure::Error(error)) => return Err(error),
            Err(Failure::Again) => {}
        }
    }
}

#[cfg(test)]
mod merge_tests {
    use super::*;

    /// A saved `i + 1` is not the neighbour of `i` once `i` has changed.
    #[test]
    fn a_changed_variable_breaks_the_merge() {
        for in_loop in [false, true] {
            let mut p = Program::default();
            let zero = p.emit(Op::Const, 0, 0, 0, 0);
            let one = p.emit(Op::Const, 0, 0, 0, 1);
            let i = p.emit(Op::Var, zero, 0, 0, 0);
            let next = p.emit(Op::Add, i, one, 0, 0);
            if in_loop {
                // the variable changes on a later turn, after both reads
                p.emit(Op::Loop, 0, 0, 0, 0);
            } else {
                p.emit(Op::Store, i, next, 0, 0);
            }
            let a = p.emit(Op::Load, i, 0, 0, 0);
            let b = p.emit(Op::Load, next, 0, 0, 0);
            let sum = p.emit(Op::Add, a, b, 0, 0);
            p.emit(Op::Write, zero, sum, 0, 1);
            if in_loop {
                p.emit(Op::Store, i, next, 0, 0);
                p.emit(Op::BreakIf, one, 0, 0, 0);
                p.emit(Op::Endloop, 0, 0, 0, 0);
            }
            // two reads, one write and the end of the thread
            assert_eq!(count_sends(&p), 4, "in a loop: {in_loop}");
        }
    }

    fn count_sends(p: &Program) -> usize {
        let buffers = [Buffer {
            offset: 0,
            dwords: 64,
        }; ir::BUFFERS];
        let kernel = compile(p, &buffers).expect("compiles");
        kernel.chunks(4).filter(|i| i[0] & 0x7F == 0x31).count()
    }

    /// How many messages a program that copies `n` dwords takes.
    fn sends(n: u32, stride: u32) -> usize {
        let mut p = Program::default();
        let mut values = Vec::new();
        for k in 0..n {
            let at = p.emit(Op::Const, 0, 0, 0, k * stride);
            values.push(p.emit(Op::Load, at, 0, 0, 0));
        }
        for (k, value) in values.into_iter().enumerate() {
            let at = p.emit(Op::Const, 0, 0, 0, k as u32 * stride);
            p.emit(Op::Write, at, value, 0, 1);
        }
        count_sends(&p)
    }

    #[test]
    fn neighbours_share_a_message() {
        // the last message ends the thread
        assert_eq!(sends(1, 1), 3);
        assert_eq!(sends(4, 1), 3);
        assert_eq!(sends(6, 1), 5);
        // apart, each needs its own
        assert_eq!(sends(4, 2), 9);
    }
}
