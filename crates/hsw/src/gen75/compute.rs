//! Compute dispatch. The command sequence follows the one Intel's driver was
//! observed to use for a Direct3D 12 compute dispatch on this GPU.

use super::codegen::{self, Buffers, SCRATCH_BYTES, SCRATCH_IDS};
use super::common;
use crate::ir::{self, Op, Program};
use crate::kmt::{self, Device};

/// Invocations of the groups `dispatch` callers use.
pub const LOCAL_SIZE: u32 = 8;
pub const MAX_GROUPS: u32 = 8192;
/// Invocations in one submission. Windows resets a GPU that is busy for two
/// seconds, so a large dispatch is given to it in pieces.
const PIECE_INVOCATIONS: u32 = 1 << 18;

const BASE: u32 = 0x0080_0000;
const SHADER_AREA: u32 = 0x0_0000; // room for the largest kernel
const DYNAMIC_AREA: u32 = 0x11_0000;
const SURFACE_AREA: u32 = 0x12_0000;
const OUTPUT_AREA: u32 = 0x13_0000; // 1 KB aligned, as stateless access needs

const DESCRIPTOR: u32 = 0x000; // offsets in the dynamic area
const CURBE: u32 = 0x400;
const SHARED_BYTES: u32 = 64; // 2 registers for all threads of a group

const OUTPUT_BYTES: u32 = ir::OUTPUT_DWORDS * 4; // one per invocation at most
const INPUT_AREA: u32 = OUTPUT_AREA + OUTPUT_BYTES; // 1 KB aligned too
const SCRATCH_AREA: u32 = (INPUT_AREA + ir::INPUT_DWORDS * 4 + 0xFFFF) & !0xFFFF;
const BO_BYTES: u32 = SCRATCH_AREA + SCRATCH_IDS * SCRATCH_BYTES;
const SCRATCH_SIZE: u32 = 5; // per thread: 2 KB << this

const _: () = assert!(2048 << SCRATCH_SIZE == SCRATCH_BYTES);
const _: () = assert!(codegen::KERNEL_DWORDS * 4 <= (DYNAMIC_AREA - SHADER_AREA) as usize);

/// The constants and interface descriptor of a workgroup.
struct Group {
    threads: u32,
    curbe: Vec<u32>,
    descriptor: [u32; 8],
    /// Channels of the last thread that run.
    last_mask: u32,
}

fn group(p: &Program) -> Group {
    let (x, y) = (p.local(0), p.local(1));
    let total = p.invocations() as u32;
    let simd = codegen::simd(p);
    let threads = total.div_ceil(simd);
    let thread_dwords = 3 * simd; // local x, y, z of each channel

    let curbe_bytes = (SHARED_BYTES + threads * thread_dwords * 4 + 63) & !63;
    let mut curbe = vec![0; curbe_bytes as usize / 4];
    for i in 0..total {
        let thread = (SHARED_BYTES / 4 + i / simd * thread_dwords) as usize;
        let channel = (i % simd) as usize;
        curbe[thread + channel] = i % x;
        curbe[thread + simd as usize + channel] = i / x % y;
        curbe[thread + 2 * simd as usize + channel] = i / (x * y);
    }

    // shared memory is given in 4 KB units, as a power of two
    let shared_units = match p.shared {
        0 => 0,
        n => n.div_ceil(1024).next_power_of_two(),
    };
    let barrier = u32::from(p.inst.iter().any(|i| i.op == Op::Barrier));
    let descriptor = [
        0, // kernel, relative to the instruction base
        0,
        0,
        0,                         // flags, samplers, binding table
        (thread_dwords / 8) << 16, // per-thread constant registers
        barrier << 21 | shared_units << 16 | threads,
        2, // shared constant registers
        0,
    ];
    Group {
        threads,
        curbe,
        descriptor,
        last_mask: ((1u32 << simd) - 1) >> (threads * simd - total),
    }
}

/// Boxes of at most `most` groups that cover the grid: (first, end) of each axis.
fn pieces(groups: [u32; 3], most: u32) -> impl Iterator<Item = [(u32, u32); 3]> {
    let [x, y, z] = groups;
    let wide = x.min(most);
    let tall = y.min(most / wide);
    let deep = z.min(most / (wide * tall));
    // only a whole axis may be stacked on the one after it
    let tall = if wide < x { 1 } else { tall };
    let deep = if tall < y { 1 } else { deep };
    let cut = |end: u32, step: u32| {
        (0..end)
            .step_by(step as usize)
            .map(move |a| (a, (a + step).min(end)))
    };
    cut(z, deep)
        .flat_map(move |k| cut(y, tall).flat_map(move |j| cut(x, wide).map(move |i| [i, j, k])))
}

fn batch(piece: [(u32, u32); 3], simd: u32, g: &Group) -> Vec<u32> {
    let [x, y, z] = piece;
    let mut p = Vec::new();
    common::preamble(
        &mut p,
        BASE,
        BASE + SURFACE_AREA,
        BASE + DYNAMIC_AREA,
        BASE + SHADER_AREA,
    );
    let mut emit = |words: &[u32]| p.extend_from_slice(words);
    let curbe_bytes = (g.curbe.len() * 4) as u32;

    emit(&[0x7A000003, 0x01000C1C, 0, 0, 0]); // PIPE_CONTROL
    emit(&[0x69040002]); // PIPELINE_SELECT: GPGPU
    emit(&[0x11000001, 0xB010, 0x00610000]); // L3 layout for compute
    emit(&[0x11000001, 0xB020, 0x020400A1]);
    emit(&[0x11000001, 0xB024, 0x00000000]);
    emit(&[0x11000001, 0x4040, 0x87FD007F]);
    emit(&[
        0x70000006, // MEDIA_VFE_STATE
        SCRATCH_AREA | SCRATCH_SIZE,
        0x008B0044,
        0,
        0x000003B8,
        0x80000000,
        0,
        0,
    ]);
    emit(&[0x70010002, 0, curbe_bytes, CURBE]); // MEDIA_CURBE_LOAD
    emit(&[0x70020002, 0, 0x400, DESCRIPTOR]); // INTERFACE_DESCRIPTOR_LOAD
    emit(&[
        0x71050009, // GPGPU_WALKER
        0,
        (if simd == 16 { 1 << 30 } else { 0 }) | (g.threads - 1) << 8,
        x.0, // first and end group of each axis
        x.1,
        y.0,
        y.1,
        z.0,
        z.1,
        0xFFFFFFFF,
        g.last_mask,
    ]);
    emit(&[0x70040000, 0x80]); // MEDIA_STATE_FLUSH
    emit(&[0x02800000]); // MI_ARB_CHECK

    // Make the output visible to the CPU.
    emit(&[0x7A000003, 0x00101021, 0, 0, 0]);
    emit(&[0x7A000003, 0x01000C1C, 0, 0, 0]);
    emit(&[0x11000001, 0xE184, 0x02000000]);
    emit(&[0x05000000]); // MI_BATCH_BUFFER_END
    p
}

/// A device and the memory for one dispatch at a time.
pub struct Compute {
    device: Device,
    bo: kmt::Buffer,
}

impl Compute {
    /// Where `input` is from the general state base.
    pub const INPUT: codegen::Buffer = codegen::Buffer {
        offset: INPUT_AREA,
        dwords: ir::INPUT_DWORDS,
    };
    pub const OUTPUT: codegen::Buffer = codegen::Buffer {
        offset: OUTPUT_AREA,
        dwords: ir::OUTPUT_DWORDS,
    };

    pub fn new() -> kmt::Result<Compute> {
        let mut device = Device::open()?;
        let mut bo = device.alloc(BASE.into(), BO_BYTES as usize)?;
        bo.fill(0, BO_BYTES as usize / 4, 0);
        Ok(Compute { device, bo })
    }

    /// Fills the buffer of `INPUT`, which `Op::Load` reads in tests.
    pub fn write_input(&mut self, data: &[u32; ir::INPUT_DWORDS as usize]) {
        self.bo.write(INPUT_AREA as usize, data);
    }

    /// The general state base: buffer offsets count from here.
    pub fn base(&self) -> u64 {
        BASE.into()
    }

    /// The device, for the 3D pipeline to share.
    pub fn device_mut(&mut self) -> &mut Device {
        &mut self.device
    }

    /// Another buffer on the same device, for kernels to reach.
    pub fn alloc(&mut self, va: u64, size: usize) -> kmt::Result<kmt::Buffer> {
        self.device.alloc(va, size)
    }

    pub fn fill_output(&mut self, value: u32) {
        self.bo
            .fill(OUTPUT_AREA as usize, ir::OUTPUT_DWORDS as usize, value);
    }

    pub fn read_output(&self, data: &mut [u32]) {
        assert!(data.len() <= ir::OUTPUT_DWORDS as usize);
        self.bo.read(OUTPUT_AREA as usize, data);
    }

    /// Runs a grid of workgroups (at most 65535 each way) and waits for the
    /// GPU, with the given buffers.
    pub fn run(&mut self, groups: [u32; 3], p: &Program, buffers: &Buffers) -> kmt::Result {
        self.run_limited(groups, p, buffers, None)
    }

    /// As `run`, with `registers` as in `codegen::compile_limited`.
    pub fn run_limited(
        &mut self,
        groups: [u32; 3],
        p: &Program,
        buffers: &Buffers,
        registers: Option<u32>,
    ) -> kmt::Result {
        let code = codegen::compile_limited(p, buffers, registers)
            .map_err(|e| format!("shader did not compile: {e:?}"))?;
        self.run_compiled(groups, p, &code)
    }

    /// As `run`, with a kernel already compiled from `p`, for the buffers it is
    /// to use.
    pub fn run_compiled(&mut self, groups: [u32; 3], p: &Program, code: &[u32]) -> kmt::Result {
        if groups.iter().any(|&n| n == 0 || n > 0xFFFF) {
            return Err("unsupported number of groups".into());
        }
        let g = group(p);
        self.bo.write(SHADER_AREA as usize, code);
        self.bo.write((DYNAMIC_AREA + CURBE) as usize, &g.curbe);
        self.bo
            .write((DYNAMIC_AREA + DESCRIPTOR) as usize, &g.descriptor);
        let most = (PIECE_INVOCATIONS / p.invocations() as u32).max(1);
        for piece in pieces(groups, most) {
            self.device.submit(&batch(piece, codegen::simd(p), &g))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::pieces;

    #[test]
    fn pieces_cover_every_group_once() {
        for groups in [[1, 1, 1], [100, 75, 1], [7, 5, 3], [1000, 2, 2], [3, 1, 50]] {
            for most in [1, 2, 7, 64, 256, 10_000] {
                let [x, y, z] = groups;
                let mut seen = vec![0; (x * y * z) as usize];
                for [i, j, k] in pieces(groups, most) {
                    assert!((i.1 - i.0) * (j.1 - j.0) * (k.1 - k.0) <= most);
                    for c in k.0..k.1 {
                        for b in j.0..j.1 {
                            for a in i.0..i.1 {
                                seen[(a + x * (b + y * c)) as usize] += 1;
                            }
                        }
                    }
                }
                assert!(seen.iter().all(|&n| n == 1), "{groups:?} by {most}");
            }
        }
    }
}
