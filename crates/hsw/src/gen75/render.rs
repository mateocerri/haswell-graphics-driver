//! 2D triangles into a linear image of four dwords a pixel on Gen7.5.
//!
//! The command sequence follows the one Intel's driver was observed to use for a
//! buffer copy on this GPU. Command names are given where identified.
//! Port of src/hw/gen75/render.c and render.h.

use super::codegen;
use super::common;
use super::eu::{self, Src};
use crate::ir;
use crate::kmt::{self, BATCH_BYTES, Buffer, Device, Result};
use std::ops::Range;

pub const MAX_VERTICES: u32 = 1024;
pub const MAX_SIZE: u32 = 4096;

/// One buffer at a fixed GPU address, split into areas.
const BASE: u32 = 0x0010_0000;
const SURFACE_AREA: u32 = 0x00000; // binding table and surface state
const DYNAMIC_AREA: u32 = 0x10000;
const SHADER_AREA: u32 = 0x20000;
const VERTEX_AREA: u32 = 0x40000;
const TEXTURE_AREA: u32 = 0x48000;
const IMAGE_AREA: u32 = 0x50000;

// `Pipeline3d` puts several draws in a batch. Each has a slot of its own in the
// surface and dynamic areas, and their kernels share an arena, past where
// `Renderer` has its image.
const SLOT: u32 = 0x400;
const SLOTS: u32 = 16;
/// Sets of slots, so that a batch can be made while earlier ones run. With as
/// many as the device keeps in flight, making one waits only then.
const GENERATIONS: usize = kmt::IN_FLIGHT;
const _: () = assert!(GENERATIONS as u32 * SLOTS * SLOT <= DYNAMIC_AREA - SURFACE_AREA);
const _: () = assert!(GENERATIONS as u32 * SLOTS * SLOT <= SHADER_AREA - DYNAMIC_AREA);
const ARENA: u32 = IMAGE_AREA;
const ARENA_BYTES: u32 = 0x10_0000;
/// Kept clear after a kernel: the GPU fetches instructions ahead.
const PREFETCH: u32 = 128;
const _: () = assert!(MORE_TARGET_STATE + 32 * (ir::MAX_TARGETS as u32 - 1) <= SLOT);
const _: () = assert!(SAMPLER + 32 * ir::MAX_TEXTURES as u32 <= SLOT);
/// What one batch may ask of the GPU, so that Windows does not take it for a
/// hang: pixels within the scissors, and vertices.
const BATCH_PIXELS: u64 = 16 << 20;
const BATCH_VERTICES: u64 = 1 << 20;

/// Offsets within the dynamic state area.
const SCISSOR: u32 = 0x000;
const SF_CLIP_VP: u32 = 0x040;
const CC_VP: u32 = 0x080;
const DEPTH_STENCIL: u32 = 0x0C0;
/// The sampler states, 32 bytes apart, one for each texture unit.
const SAMPLER: u32 = 0x200;
const BLEND: u32 = 0x100;
const COLOR_CALC: u32 = 0x140;

// offsets in the surface area, after the binding table
const SURFACE_STATE: u32 = 0x80;
const TEXTURE_STATE: u32 = 0xA0; // and 32 bytes on for each unit after the first
/// The surfaces of render targets 1 and on, after the textures'.
const MORE_TARGET_STATE: u32 = TEXTURE_STATE + 32 * ir::MAX_TEXTURES as u32;
/// The widest and tallest texture `TEXTURE_AREA` holds.
pub const MAX_TEXTURE: u32 = 64;
/// SURFACE_STATE dword 0: a linear 2D image of R8G8B8A8_UNORM, to be sampled.
const RGBA8_SURFACE: u32 = 0x231D_0000;
const VERTEX_BYTES: u32 = 32;
/// The base vertex and base instance of a draw, in the vertex area.
const BASES_AREA: u32 = VERTEX_AREA;
/// The vertex buffer number they are read through, after the caller's.
const BASE_BINDING: u32 = ir::MAX_ATTRIBUTES;
/// The surface format R32G32B32A32_UINT.
const UINT4: u32 = 0x002;
/// The vertex kernel, after the pixel kernel in the shader area.
const VERTEX_KERNEL: u32 = 0xF000;
/// Room for the pixel kernel, before it.
const PIXEL_KERNEL_DWORDS: usize = VERTEX_KERNEL as usize / 4;
// either kernel may be that long, and what follows is written at every draw
const _: () = assert!(SHADER_AREA + 2 * VERTEX_KERNEL <= VERTEX_AREA);
/// SURFACE_STATE dword 0: a linear 2D image of four 32-bit integers or floats.
const UINT_SURFACE: u32 = 0x2009_0000;
const FLOAT_SURFACE: u32 = 0x2001_0000;

/// A vertex for `draw_colored`: a position in pixels, a colour and a texture
/// coordinate.
#[derive(Clone, Copy, Debug, Default)]
pub struct Vertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
    pub uv: [f32; 2],
}

/// How texels are picked. Coordinates wrap around in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Filter {
    Nearest,
    Linear,
}

/// An R8G8B8A8 image, row by row, red in the lowest byte.
#[derive(Clone, Copy, Debug)]
pub struct Texture<'t> {
    pub width: u32,
    pub height: u32,
    pub texels: &'t [u32],
    pub filter: Filter,
}

/// How a `Draw` samples one texture: a linear 2D image, its levels laid out as
/// `mip` says.
#[derive(Clone, Copy, Debug)]
pub struct Sampled {
    pub address: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub format: Format,
    /// The first level sampled, and how many from there on. `width` and
    /// `height` are those of level 0.
    pub base_level: u32,
    pub levels: u32,
    pub sampler: Sampler,
}

#[derive(Clone, Copy, Debug)]
pub struct Sampler {
    pub min_linear: bool,
    pub mag_linear: bool,
    /// Blend the two nearest levels, instead of taking the nearest one.
    pub mip_linear: bool,
    pub min_lod: f32,
    pub max_lod: f32,
    pub lod_bias: f32,
    pub address: [ir::Address; 2],
}

impl Default for Sampler {
    fn default() -> Sampler {
        Sampler {
            min_linear: false,
            mag_linear: false,
            mip_linear: false,
            min_lod: 0.0,
            max_lod: MAX_LOD,
            lod_bias: 0.0,
            address: [ir::Address::default(); 2],
        }
    }
}

/// The highest level of detail a sampler can name.
pub const MAX_LOD: f32 = 14.0;

impl Sampler {
    /// SAMPLER_STATE, as captured from Intel's driver: the filters, then the
    /// address modes among the rounding bits.
    fn words(self) -> [u32; 4] {
        let mode = |a| match a {
            ir::Address::Repeat => 0,
            ir::Address::Mirror => 1,
            ir::Address::Clamp => 2,
        };
        let [u, v] = self.address.map(mode);
        let filters = (u32::from(self.min_linear) << 14) | (u32::from(self.mag_linear) << 17);
        // levels of detail are fixed point with 8 bits of fraction, the bias
        // signed and 13 bits wide
        let lod = |l: f32| (l.clamp(0.0, MAX_LOD) * 256.0) as u32;
        let bias = (self.lod_bias.clamp(-15.99, 15.99) * 256.0) as i32 as u32 & 0x1FFF;
        // mip filter: 1 nearest, 3 linear
        let mip = if self.mip_linear { 3 } else { 1 };
        [
            0x0000_0001 | filters | (mip << 20) | (bias << 1),
            (lod(self.min_lod) << 20) | (lod(self.max_lod) << 8) | 3,
            0,
            // round addresses, as captured with every filter
            0x0007_E000 | (u << 6) | (v << 3),
        ]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    /// three vertices per triangle
    /// two vertices per line
    Lines = 0x02,
    /// each vertex after the first ends a line from the one before
    LineStrip = 0x03,
    Triangles = 0x04,
    Strip = 0x05,
    Fan = 0x06,
    /// three corners of an axis-aligned rectangle
    Rectangle = 0x0F,
}

#[derive(Clone, Copy)]
struct Varyings {
    count: u32,
    /// A bit for each attribute that is not interpolated.
    flat: u32,
}

/// What the built-in vertex shader passes on: the position again, which nothing
/// interpolates, the colour and, for textures, the coordinate.
const fn built_in(count: u32) -> Varyings {
    Varyings { count, flat: 1 }
}

/// A linear image, with the state for drawing into it.
pub struct Renderer<'a> {
    dev: &'a mut Device,
    bo: Buffer,
    width: u32,
    height: u32,
}

/// The state that does not change between draws, as (byte offset, dwords).
fn state(width: u32, height: u32) -> Vec<(u32, Vec<u32>)> {
    // shaders write entry 1 and, after the textures at entry 2, the other targets
    let mut binding_table = vec![0, SURFACE_STATE];
    let units = 0..ir::MAX_TEXTURES as u32;
    binding_table.extend(units.map(|unit| TEXTURE_STATE + 32 * unit));
    let more = 0..ir::MAX_TARGETS as u32 - 1;
    binding_table.extend(more.map(|n| MORE_TARGET_STATE + 32 * n));
    let surface = vec![
        UINT_SURFACE,
        BASE + IMAGE_AREA,
        ((height - 1) << 16) | (width - 1),
        width * 16 - 1, // pitch
        0,
        0x0005_0000, // cacheability
        0,
        0x0977_0000, // channel selects
    ];
    vec![
        (SURFACE_AREA, binding_table),
        (SURFACE_AREA + SURFACE_STATE, surface),
        (DYNAMIC_AREA + SCISSOR, vec![0, 0x3FFF_3FFF]),
        (
            DYNAMIC_AREA + SF_CLIP_VP + 0x20,
            [-1.0f32, 1.0, -1.0, 1.0].map(f32::to_bits).to_vec(),
        ),
        (
            DYNAMIC_AREA + CC_VP,
            [0.0f32, 1.0].map(f32::to_bits).to_vec(),
        ),
        (
            DYNAMIC_AREA + SAMPLER,
            vec![0x0000_0001, 0x000E_0001, 0, 0x0007_E000],
        ),
        (DYNAMIC_AREA + BLEND, vec![0x0010_8021, 0x0000_000B]),
        (DYNAMIC_AREA + COLOR_CALC, vec![0, 0x0000_007F]),
    ]
}

fn write_state(bo: &mut Buffer, width: u32, height: u32) {
    for (offset, data) in state(width, height) {
        bo.write(offset as usize, &data);
    }
}

/// The colour shader: colour into g124..g127, then the render target write.
fn shader(color: [u32; 4]) -> Vec<u32> {
    let mut code = Vec::with_capacity(20);
    for (i, &c) in color.iter().enumerate() {
        code.extend_from_slice(&eu::alu(
            eu::MOV,
            eu::SIMD8,
            0,
            (124 + i as u32, 0),
            Src::Imm(c),
            Src::None,
        ));
    }
    code.extend_from_slice(&eu::rt_write8_eot());
    code
}

/// Passes position and colour through. Vertex threads take two vertices at a
/// time: every register holds a vec4 of each.
fn vertex_shader() -> Vec<u32> {
    let all = |dst: u32, src: Src| eu::alu(eu::MOV, eu::SIMD8, 0, (dst, 0), src, Src::None);
    let code = [
        all(122, Src::Grf(0)), // message header: the entry handles
        all(123, Src::Imm(0)), // vertex header
        all(124, Src::Grf(1)), // position
        all(125, Src::Grf(1)), // and again, as the first attribute
        all(126, Src::Grf(2)), // colour
        all(127, Src::Grf(3)), // texture coordinate
        // enable every channel of the write
        eu::alu(
            eu::OR,
            eu::SIMD1,
            eu::ALL_CHANNELS,
            (122, 5),
            Src::Scalar(122, 5),
            Src::Imm(0xFF00),
        ),
        eu::urb_write_eot(122, 6),
    ];
    code.concat()
}

/// Interpolates the colour, the second attribute, and writes it.
fn interpolating_shader() -> Vec<u32> {
    let code = [
        eu::pln(124, 6, 0, 2),
        eu::pln(125, 6, 4, 2),
        eu::pln(126, 7, 0, 2),
        eu::pln(127, 7, 4, 2),
        eu::rt_write8_eot(),
    ];
    code.concat()
}

/// The colour, interpolated, times a sample at the texture coordinate, the third
/// attribute.
fn textured_shader() -> Vec<u32> {
    let mut code = vec![
        // the message header: the thread's own, which holds the sampler pointer
        eu::alu(
            eu::MOV,
            eu::SIMD8,
            eu::ALL_CHANNELS,
            (10, 0),
            Src::Grf(0),
            Src::None,
        ),
        eu::alu_typed(
            eu::MOV,
            eu::SIMD1,
            eu::ALL_CHANNELS,
            (eu::D, eu::D),
            (10, 2),
            Src::Imm(0),
            Src::None,
        ),
        eu::pln(11, 8, 0, 2),
        eu::pln(12, 8, 4, 2),
        eu::sample8_2d(13, 10, 2),
        eu::pln(124, 6, 0, 2),
        eu::pln(125, 6, 4, 2),
        eu::pln(126, 7, 0, 2),
        eu::pln(127, 7, 4, 2),
    ];
    for i in 0..4 {
        code.push(eu::alu_typed(
            eu::MUL,
            eu::SIMD8,
            0,
            (eu::F, eu::F),
            (124 + i, 0),
            Src::Grf(13 + i),
            Src::Grf(124 + i),
        ));
    }
    code.push(eu::rt_write8_eot());
    code.concat()
}

/// The batch that draws `count` vertices and makes the image visible to the
/// CPU. Ends with MI_BATCH_BUFFER_END.
/// `varyings` is what the pixel shader takes: how many locations, and whether
/// the first is taken from one vertex instead of interpolated.
struct Job<'a> {
    topology: Topology,
    count: u32,
    first: u32,
    vertex_stage: bool,
    varyings: Varyings,
    /// Pairs of attributes the vertex shader reads.
    input_pairs: u32,
    /// The drawing rectangle's first and last pixel, `y << 16 | x`.
    first_pixel: u32,
    last_pixel: u32,
    /// The bodies of 3DSTATE_VERTEX_ELEMENTS and 3DSTATE_VERTEX_BUFFERS.
    elements: &'a [u32],
    buffers: &'a [u32],
    pipe: Pipe,
    /// Where this draw's surface state, dynamic state and kernels are, from the
    /// start of their areas.
    surfaces: u32,
    dynamic: u32,
    vertex_kernel: u32,
    pixel_kernel: u32,
}

/// What the fixed-function stages are told besides the above, as the hardware
/// encodes it.
#[derive(Clone, Copy)]
struct Pipe {
    kills: bool,
    /// 0 both sides, 1 neither, 2 front, 3 back.
    cull: u32,
    front_ccw: bool,
    wireframe: bool,
    /// The body of 3DSTATE_DEPTH_BUFFER.
    depth: Option<[u32; 6]>,
    /// The body of 3DSTATE_STENCIL_BUFFER.
    stencil: Option<[u32; 2]>,
    /// Registers of vertex constants, and where they are.
    constants: (u32, u32),
    pixel_constants: (u32, u32),
    /// The index format, first and last byte, and the vertex added to each.
    indices: Option<[u32; 4]>,
    instances: u32,
    first_instance: u32,
}

impl Default for Pipe {
    fn default() -> Pipe {
        Pipe {
            kills: false,
            cull: Cull::None as u32,
            front_ccw: false,
            wireframe: false,
            depth: None,
            stencil: None,
            constants: (0, 0),
            pixel_constants: (0, 0),
            indices: None,
            instances: 1,
            first_instance: 0,
        }
    }
}

/// A batch that draws once.
fn build_batch(job: &Job) -> Vec<u32> {
    let mut p = Vec::new();
    begin_batch(&mut p);
    draw_commands(&mut p, job, true);
    end_batch(&mut p);
    p
}

/// What a kernel takes of the arena.
fn kernel_bytes(words: &[u32]) -> u32 {
    (size_of_val(words) as u32 + PREFETCH).next_multiple_of(64)
}

fn begin_batch(p: &mut Vec<u32>) {
    common::preamble(
        p,
        BASE,
        BASE + SURFACE_AREA,
        BASE + DYNAMIC_AREA,
        BASE + SHADER_AREA,
    );
    // the URB space constants pass through, as captured for a draw whose two
    // shaders read some: offset and size for pixel, then vertex, then none for
    // the stages not used
    let spaces = [
        (0x16, 0x0002_0003),
        (0x12, 0x0005_0003),
        (0x15, 0),
        (0x13, 0),
        (0x14, 0),
    ];
    for (command, space) in spaces {
        p.extend_from_slice(&[0x7900_0000 | (command << 16), space]);
    }
}

/// The commands of one draw. What does not change within a batch is left to the
/// `first` one.
fn draw_commands(p: &mut Vec<u32>, job: &Job, first: bool) {
    let mut emit = |words: &[u32]| p.extend_from_slice(words);
    let pipe = job.pipe;
    let dynamic = job.dynamic;
    match pipe.indices {
        Some([format, first, last, _]) => emit(&[0x780A_5001 | (format << 8), first, last]),
        None => emit(&[0x780A_5001, 0x40, 0]),
    }
    if first {
        emit(&[0x1100_0001, 0x2418, 1]);
        emit(&[0x680B_0000]); // VF_STATISTICS off until the end
    }

    // Unused vertex, hull, tessellation, domain and geometry stages.
    let vertex_stage = job.vertex_stage;
    if vertex_stage {
        // one GRF of header, then pairs of attributes from the entry
        let read = 0x0010_0000 | (job.input_pairs << 11);
        emit(&[0x7810_0004, job.vertex_kernel, 0, 0, read, 0x8B80_0401]); // VS
    } else {
        emit(&[0x7810_0004, 0, 0, 0, 0x800, 0]); // VS off
    }
    // bits 4:0 of the address: how it is cached
    let (registers, address) = pipe.constants;
    emit(&[0x7815_0005, registers, 0, address | 5, 0, 0, 0]); // CONSTANT_VS
    emit(&[0x781B_0005, 0, 0, 0, 0, 0, 0]); // HS
    emit(&[0x7819_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_HS
    emit(&[0x781C_0002, 0, 0x427C_0000, 0x4280_0000]); // TE
    emit(&[0x781D_0004, 0, 0, 0, 0, 0]); // DS
    emit(&[0x781A_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_DS
    emit(&[0x7811_0005, 0, 0, 0, 0x20000, 8, 0]); // GS
    emit(&[0x7816_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_GS
    emit(&[0x781E_0001, 0, 0]); // STREAMOUT
    // not pipelined, and the same for every draw of a batch
    if first {
        emit(&[0x7900_0002, job.first_pixel, job.last_pixel, 0]); // DRAWING_RECTANGLE
    }

    emit(&[0x780F_0000, dynamic + SCISSOR]); // state pointers
    emit(&[0x7821_0000, dynamic + SF_CLIP_VP]);
    emit(&[0x7823_0000, dynamic + CC_VP]);
    emit(&[0x7A00_0003, 0x0100_2000, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_0001, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_2000, 0, 0, 0]);
    emit(&[0x7805_0005]); // DEPTH_BUFFER
    emit(&pipe.depth.unwrap_or([0xE000_0000, 0, 0, 5, 0, 0]));
    emit(&[0x7806_0001]); // STENCIL_BUFFER
    emit(&pipe.stencil.unwrap_or([0x0A00_0000, 0]));
    emit(&[0x7807_0001, 0x0A00_0000, 0]); // no hierarchical depth
    emit(&[0x7825_0000, (dynamic + DEPTH_STENCIL) | 1]);
    if vertex_stage {
        // positions leave the vertex shader in clip space: clip and transform
        let ccw = u32::from(pipe.front_ccw);
        let clip = 0x0004_0400 | (pipe.cull << 16) | (ccw << 20);
        emit(&[0x7812_0002, clip, 0xDC00_0001, 0x0003_FFE0]); // CLIP
        // bits 14:12: the depth buffer's format
        let format = pipe.depth.map_or(0, |d| (d[0] >> 18 & 7) << 12);
        // bits 6:3: how front and back faces are filled, 1 being their edges
        let fill = if pipe.wireframe { 0x28 } else { 0 };
        let sf = 0x0000_0402 | format | fill | ccw;
        let cull = 0x0002_0800 | (pipe.cull << 29);
        emit(&[0x7813_0005, sf, cull, 0x0200_4808, 0, 0, 0]); // SF
    } else {
        emit(&[0x7812_0002, 0x0015_0000, 0x4000_0201, 0x0003_FFE0]); // CLIP
        emit(&[0x7813_0005, 0x0000_0001, 0x2002_0000, 0x0200_4808, 0, 0, 0]); // SF
    }
    emit(&[
        0x781F_000C,
        // attributes passed to the pixel shader, and how much of the entry to read
        (job.varyings.count << 22) | (job.varyings.count.div_ceil(2) << 11) | 0x10,
        0x0001_0000,
        0x0003_0002,
        0x0005_0004,
        0x0007_0006,
        0x0009_0008,
        0x000B_000A,
        0x000D_000C,
        0x000F_000E,
        0,
        job.varyings.flat,
        0,
        0,
    ]); // SBE
    emit(&[0x782F_0000, dynamic + SAMPLER]);
    emit(&[0x7824_0000, (dynamic + BLEND) | 1]);
    emit(&[0x780E_0000, (dynamic + COLOR_CALC) | 1]);
    emit(&[0x7818_0000, 1]); // SAMPLE_MASK
    // URB allocations. A vertex entry holds the elements fetched and then the
    // shader's output of up to 8 vec4, in units of 64 bytes. The 208 KB that
    // Intel's 1664 entries of 128 bytes take are shared out among larger ones.
    let (vertex, others) = if vertex_stage {
        let units = (job.elements.len() as u32 / 2).max(8).div_ceil(4);
        let entries = (208 * 1024 / (64 * units)).min(1664) & !7;
        (0x0600_0000 | ((units - 1) << 16) | entries, 0x4000_0000)
    } else {
        (0x680, 0)
    };
    emit(&[0x7830_0000, vertex]);
    emit(&[0x7831_0000, others]);
    emit(&[0x7832_0000, others]);
    emit(&[0x7833_0000, others]);
    let kills = u32::from(pipe.kills) << 25;
    emit(&[0x7814_0001, 0x2000_0A80 | kills, 0]); // WM
    emit(&[
        0x7820_0006,
        job.pixel_kernel,
        // without "single program flow" (bit 31): channels of a thread may take
        // different paths
        0x0408_0000,
        0,
        // bit 11: constants in registers
        0x6580_1401 | (u32::from(pipe.pixel_constants.0 != 0) << 11),
        0x0004_0000,
        0,
        0,
    ]); // PS, SIMD8 only
    let (registers, address) = pipe.pixel_constants;
    emit(&[0x7817_0005, registers, 0, address | 5, 0, 0, 0]); // CONSTANT_PS
    if first {
        emit(&[0x790D_0002, 0, 0x8888_8888, 0x8888_8888]); // MULTISAMPLE: 1x
    }
    emit(&[0x7809_0000 | (job.elements.len() as u32 - 1)]); // VERTEX_ELEMENTS
    emit(job.elements);
    if first {
        emit(&[0x1100_0001, 0x7008, 0x0280_0000]);
    }
    emit(&[0x782A_0000, SURFACE_AREA + job.surfaces]); // BINDING_TABLE_PS
    if !job.buffers.is_empty() {
        emit(&[0x7808_0000 | (job.buffers.len() as u32 - 1)]); // VERTEX_BUFFERS
        emit(job.buffers);
        if !first {
            // the vertex cache may hold another draw's
            emit(&[0x7A00_0003, 0x0100_0010, 0, 0, 0]);
        }
    }
    let topology = job.topology as u32;
    // bit 8: the vertices are picked by the index buffer
    let (access, base) = match pipe.indices {
        Some([.., base]) => (topology | 0x100, base),
        None => (topology, 0),
    };
    emit(&[
        0x7B00_0005,
        access,
        job.count,
        job.first,
        pipe.instances,
        pipe.first_instance,
        base,
    ]); // 3DPRIMITIVE
    emit(&[0x0280_0000]); // MI_ARB_CHECK
}

/// Ends with MI_BATCH_BUFFER_END.
fn end_batch(p: &mut Vec<u32>) {
    let mut emit = |words: &[u32]| p.extend_from_slice(words);
    emit(&[0x680B_0001]);

    // Make the image visible to the CPU.
    emit(&[0x7A00_0003, 0x0010_1021, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_0C1C, 0, 0, 0]);
    emit(&[0x1100_0001, 0xE184, 0x0200_0000]);
    emit(&[0x780E_0000, 1]);
    emit(&[0x7A00_0003, 0x0010_1000, 0, 0, 0]);
    emit(&[0x0500_0000]); // MI_BATCH_BUFFER_END
}

/// The vertex buffer state of the vertices `Renderer` writes itself.
fn vertex_area(count: u32) -> [u32; 4] {
    [
        0x0005_4000 | VERTEX_BYTES,
        BASE + VERTEX_AREA,
        BASE + VERTEX_AREA + count * VERTEX_BYTES - 1,
        0,
    ]
}

impl<'a> Renderer<'a> {
    /// `width` and `height` up to 4096.
    pub fn new(dev: &'a mut Device, width: u32, height: u32) -> Result<Renderer<'a>> {
        if width == 0 || height == 0 || width > MAX_SIZE || height > MAX_SIZE {
            return Err(format!("unsupported image size {width}x{height}"));
        }
        let bytes = IMAGE_AREA as usize + width as usize * height as usize * 16;
        let mut bo = dev.alloc(BASE.into(), bytes)?;
        bo.fill(0, bytes / 4, 0);
        write_state(&mut bo, width, height);
        Ok(Renderer {
            dev,
            bo,
            width,
            height,
        })
    }

    /// The image, as width * height pixels of four dwords each, row by row.
    pub fn pixels(&self) -> Vec<u32> {
        let mut data = vec![0; (self.width * self.height * 4) as usize];
        self.bo.read(IMAGE_AREA as usize, &mut data);
        data
    }

    /// `xy` holds `count` screen-space positions, two floats each. Waits for
    /// the GPU.
    pub fn draw(&mut self, topology: Topology, xy: &[f32], count: u32, color: [u32; 4]) -> Result {
        if !(3..=MAX_VERTICES).contains(&count) {
            return Err(format!("vertex count {count} out of range"));
        }
        if xy.len() < 2 * count as usize {
            return Err("too few positions".into());
        }

        // SIMD8 pixel shader
        self.bo.write(SHADER_AREA as usize, &shader(color));
        self.set_surface(UINT_SURFACE);

        for i in 0..count as usize {
            let one = [xy[i * 2], xy[i * 2 + 1], 1.0, 1.0].map(f32::to_bits);
            let offset = VERTEX_AREA as usize + i * VERTEX_BYTES as usize;
            self.bo.write(offset, &one);
        }

        let none = Varyings { count: 2, flat: 0 };
        let elements = [
            0x0200_0000,
            0x2222_0000,
            0x0200_0000,
            0x1111_0000,
            0x0200_0000,
            0x1111_0000,
            0x0200_0010,
            0x1111_0000,
        ];
        let batch = build_batch(&Job {
            topology,
            count,
            first: 0,
            vertex_stage: false,
            varyings: none,
            input_pairs: 0,
            first_pixel: 0,
            last_pixel: 0x3FFF_3FFF,
            elements: &elements,
            buffers: &vertex_area(count),
            pipe: Pipe::default(),
            surfaces: 0,
            dynamic: 0,
            vertex_kernel: VERTEX_KERNEL,
            pixel_kernel: 0,
        });
        self.dev.submit(&batch)
    }

    fn set_surface(&mut self, format: u32) {
        self.bo
            .write((SURFACE_AREA + SURFACE_STATE) as usize, &[format]);
    }

    /// Draws triangles through a vertex shader into the image as floats, with
    /// the colour interpolated, or `flat` for every pixel. Waits for the GPU.
    pub fn draw_colored(&mut self, vertices: &[Vertex], flat: Option<[f32; 4]>) -> Result {
        let pixel = match flat {
            Some(color) => shader(color.map(f32::to_bits)),
            None => interpolating_shader(),
        };
        self.draw_shaded(vertices, &vertex_shader(), &pixel, built_in(2))
    }

    /// As `draw_colored`, with the colour multiplied by the texture.
    pub fn draw_textured(&mut self, vertices: &[Vertex], texture: &Texture) -> Result {
        let (w, h) = (texture.width, texture.height);
        let fits = (1..=MAX_TEXTURE).contains(&w) && (1..=MAX_TEXTURE).contains(&h);
        if !fits || texture.texels.len() != (w * h) as usize {
            return Err(format!("unsupported texture {w}x{h}"));
        }
        self.bo.write(TEXTURE_AREA as usize, texture.texels);
        let surface = [
            RGBA8_SURFACE,
            BASE + TEXTURE_AREA,
            ((h - 1) << 16) | (w - 1),
            w * 4 - 1, // pitch
            0,
            0x0005_0000,
            0,
            0x0977_0000,
        ];
        self.bo
            .write((SURFACE_AREA + TEXTURE_STATE) as usize, &surface);
        // as captured: the copy's sampler, and Direct3D's linear one
        let sampler: [u32; 4] = match texture.filter {
            Filter::Nearest => [0x0000_0001, 0x000E_0001, 0, 0x0007_E000],
            Filter::Linear => [0x0032_4001, 0x000E_0003, 0, 0x0007_E800],
        };
        self.bo.write((DYNAMIC_AREA + SAMPLER) as usize, &sampler);
        self.draw_shaded(vertices, &vertex_shader(), &textured_shader(), built_in(3))
    }

    /// Draws with a compiled fragment shader. Its location 0 is the position,
    /// 1 the colour and 2 the texture coordinate.
    pub fn draw_with(&mut self, vertices: &[Vertex], kernel: &[u32]) -> Result {
        self.draw_shaded(vertices, &vertex_shader(), kernel, built_in(3))
    }

    /// Draws with compiled vertex and fragment shaders. The vertex inputs are at
    /// locations 0 (position as x, y, 0, 1), 1 (colour) and 2 (coordinate), and
    /// the pixel shader takes ``locations`` of what the vertex shader writes.
    pub fn draw_programs(
        &mut self,
        vertices: &[Vertex],
        vertex: &[u32],
        pixel: &[u32],
        locations: u32,
    ) -> Result {
        let varyings = Varyings {
            count: locations.max(1),
            flat: 0,
        };
        self.draw_shaded(vertices, vertex, pixel, varyings)
    }

    /// With a vertex shader, the positions are clip space; `draw_colored` and
    /// the like take pixels and convert.
    fn draw_shaded(
        &mut self,
        vertices: &[Vertex],
        vertex: &[u32],
        pixel: &[u32],
        varyings: Varyings,
    ) -> Result {
        if pixel.len() > PIXEL_KERNEL_DWORDS || vertex.len() > PIXEL_KERNEL_DWORDS {
            return Err("shader too long".into());
        }
        let count = vertices.len() as u32;
        if !(3..=MAX_VERTICES).contains(&count) || !count.is_multiple_of(3) {
            return Err(format!("vertex count {count} out of range"));
        }
        self.bo.write(SHADER_AREA as usize, pixel);
        self.bo
            .write((SHADER_AREA + VERTEX_KERNEL) as usize, vertex);
        self.set_surface(FLOAT_SURFACE);

        // the viewport takes clip space, y up, to pixels, y down
        let (w, h) = (self.width as f32, self.height as f32);
        let viewport = [w / 2.0, -h / 2.0, 1.0, w / 2.0, h / 2.0, 0.0].map(f32::to_bits);
        self.bo
            .write((DYNAMIC_AREA + SF_CLIP_VP) as usize, &viewport);

        for (i, v) in vertices.iter().enumerate() {
            let [x, y] = v.position;
            let [r, g, b, a] = v.color;
            let [u, t] = v.uv;
            let data = [x / w * 2.0 - 1.0, 1.0 - y / h * 2.0, r, g, b, a, u, t];
            let offset = VERTEX_AREA as usize + i * VERTEX_BYTES as usize;
            self.bo.write(offset, &data.map(f32::to_bits));
        }

        // position (x, y, 0, 1), colour, texture coordinate
        let elements = [
            0x0285_0000,
            0x1123_0000,
            0x0200_0008,
            0x1111_0000,
            0x0285_0018,
            0x1123_0000,
        ];
        let batch = build_batch(&Job {
            topology: Topology::Triangles,
            count,
            first: 0,
            vertex_stage: true,
            varyings,
            input_pairs: 2,
            first_pixel: 0,
            last_pixel: 0x3FFF_3FFF,
            elements: &elements,
            buffers: &vertex_area(count),
            pipe: Pipe::default(),
            surfaces: 0,
            dynamic: 0,
            vertex_kernel: VERTEX_KERNEL,
            pixel_kernel: 0,
        });
        self.dev.submit(&batch)
    }
}

/* ---- drawing from and into the caller's own memory ---- */

/// The most vertex buffers and attributes of a `Draw`.
pub const MAX_ATTRIBUTES: usize = ir::MAX_ATTRIBUTES as usize;

/// How the pixels of a render target are stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Rgba32Float = 0x000,
    Rgba16Float = 0x084,
    Bgra8 = 0x0C0,
    Bgra8Srgb = 0x0C1,
    Rgba8 = 0x0C7,
    Rgba8Srgb = 0x0C8,
    Rg8 = 0x106,
    R8 = 0x140,
}

impl Format {
    pub fn bytes(self) -> u32 {
        match self {
            Format::Rgba32Float => 16,
            Format::Rgba16Float => 8,
            Format::Bgra8 | Format::Bgra8Srgb | Format::Rgba8 | Format::Rgba8Srgb => 4,
            Format::Rg8 => 2,
            Format::R8 => 1,
        }
    }
}

/// How a vertex attribute is stored: a surface format of the hardware and what
/// it holds. Missing components read as 0, 0, 0, 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttributeFormat {
    code: u32,
    components: u32,
    integer: bool,
}

impl AttributeFormat {
    pub const fn new(code: u32, components: u32, integer: bool) -> AttributeFormat {
        AttributeFormat {
            code,
            components,
            integer,
        }
    }

    /// The second dword of its vertex element: what each component is.
    fn controls(self) -> u32 {
        const SOURCE: u32 = 1;
        const ZERO: u32 = 2;
        const ONE: u32 = 3;
        const INTEGER_ONE: u32 = 4;
        (0..4).fold(0, |word, c| {
            let control = match c {
                _ if c < self.components => SOURCE,
                3 if self.integer => INTEGER_ONE,
                3 => ONE,
                _ => ZERO,
            };
            word | (control << (28 - 4 * c))
        })
    }
}

/// A linear image at a GPU address.
#[derive(Clone, Copy, Debug)]
pub struct Target {
    pub address: u32,
    pub width: u32,
    pub height: u32,
    /// Bytes from one row to the next.
    pub pitch: u32,
    pub format: Format,
}

#[derive(Clone, Copy, Debug)]
pub struct VertexBinding {
    pub address: u32,
    pub bytes: u32,
    pub stride: u32,
    /// Instances that share an element; 0 steps once per vertex instead.
    pub instance_rate: u32,
}

/// Which side of a triangle is not drawn.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cull {
    Both = 0,
    #[default]
    None = 1,
    Front = 2,
    Back = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendFactor {
    One = 0x01,
    SrcColor = 0x02,
    SrcAlpha = 0x03,
    DstAlpha = 0x04,
    DstColor = 0x05,
    SrcAlphaSaturate = 0x06,
    ConstColor = 0x07,
    ConstAlpha = 0x08,
    Zero = 0x11,
    InvSrcColor = 0x12,
    InvSrcAlpha = 0x13,
    InvDstAlpha = 0x14,
    InvDstColor = 0x15,
    InvConstColor = 0x17,
    InvConstAlpha = 0x18,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendOp {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
}

/// `source * src_factor op destination * dst_factor`, colour and alpha apart.
#[derive(Clone, Copy, Debug)]
pub struct Blend {
    pub src_color: BlendFactor,
    pub dst_color: BlendFactor,
    pub color_op: BlendOp,
    pub src_alpha: BlendFactor,
    pub dst_alpha: BlendFactor,
    pub alpha_op: BlendOp,
}

/// Which new depths pass against the stored ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    Always = 0,
    Never = 1,
    Less = 2,
    Equal = 3,
    LessEqual = 4,
    Greater = 5,
    NotEqual = 6,
    GreaterEqual = 7,
}

/// How depths are stored, as the hardware numbers it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthFormat {
    D32Float = 1,
    D16Unorm = 5,
}

impl DepthFormat {
    pub fn bytes(self) -> u32 {
        match self {
            DepthFormat::D32Float => 4,
            DepthFormat::D16Unorm => 2,
        }
    }
}

/// A depth buffer as large as the target. It is tiled: the pitch is a multiple
/// of 128 and the rows of 32. Its memory starts on a page.
#[derive(Clone, Copy, Debug)]
pub struct Depth {
    pub format: DepthFormat,
    pub address: u32,
    pub pitch: u32,
    pub compare: Compare,
    pub write: bool,
}

/// What becomes of a pixel's stencil value, as the hardware numbers it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StencilOp {
    #[default]
    Keep = 0,
    Zero = 1,
    Replace = 2,
    IncrementClamp = 3,
    DecrementClamp = 4,
    Increment = 5,
    Decrement = 6,
    Invert = 7,
}

/// The stencil test of the triangles that face one way.
#[derive(Clone, Copy, Debug)]
pub struct Face {
    /// `reference compare stored`, both under `read_mask`.
    pub compare: Compare,
    /// When that fails, when the depth test then does, and when both pass.
    pub fail: StencilOp,
    pub depth_fail: StencilOp,
    pub pass: StencilOp,
    pub read_mask: u8,
    pub write_mask: u8,
    pub reference: u8,
}

/// A stencil buffer of a byte a pixel, tiled in 64 by 64 (the W tiling), as
/// large as the target, which comes with a depth buffer.
#[derive(Clone, Copy, Debug)]
pub struct Stencil {
    pub address: u32,
    /// Bytes a row of tiles is wide, a multiple of 64.
    pub pitch: u32,
    pub front: Face,
    pub back: Face,
}

impl Stencil {
    /// DEPTH_STENCIL_STATE dwords 0 and 1: both faces, writes on.
    fn words(&self) -> [u32; 2] {
        let (f, b) = (self.front, self.back);
        let front = ((f.compare as u32) << 28)
            | ((f.fail as u32) << 25)
            | ((f.depth_fail as u32) << 22)
            | ((f.pass as u32) << 19);
        let back = ((b.compare as u32) << 12)
            | ((b.fail as u32) << 9)
            | ((b.depth_fail as u32) << 6)
            | ((b.pass as u32) << 3);
        let masks = [f.read_mask, f.write_mask, b.read_mask, b.write_mask];
        [
            (1 << 31) | (1 << 18) | (1 << 15) | front | back,
            u32::from_be_bytes(masks),
        ]
    }

    /// COLOR_CALC_STATE dword 0: the reference values.
    fn references(&self) -> u32 {
        u32::from_be_bytes([self.front.reference, self.back.reference, 0, 0])
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Indices {
    pub address: u32,
    pub bytes: u32,
    /// Four bytes an index, not two.
    pub wide: bool,
    /// Added to every index.
    pub base_vertex: i32,
}

/// What happens to a triangle and its pixels besides the shaders.
#[derive(Clone, Copy, Debug, Default)]
pub struct State {
    pub cull: Cull,
    /// Front faces turn counter-clockwise in the image.
    pub front_ccw: bool,
    pub blend: Option<Blend>,
    /// Channels left alone: red 1, green 2, blue 4, alpha 8.
    pub keep: u32,
    pub blend_constants: [f32; 4],
    /// No depth test without one.
    pub depth: Option<Depth>,
    /// No stencil test without one, which needs `depth` too.
    pub stencil: Option<Stencil>,
    /// Only the edges of triangles, as lines of one pixel.
    pub wireframe: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct Attribute {
    pub binding: u32,
    pub offset: u32,
    pub format: AttributeFormat,
}

/// The pixels a draw may change.
#[derive(Clone, Copy, Debug)]
pub struct Scissor {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Clip space to the target: y points down.
#[derive(Clone, Copy, Debug)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct Draw<'a> {
    pub target: Target,
    /// Render targets 1 and on, as large as `target`. What the pixel shader
    /// writes to an absent one goes nowhere.
    pub more_targets: [Option<Target>; ir::MAX_TARGETS - 1],
    pub bindings: &'a [VertexBinding],
    /// The address and registers of the vertex shader's constants, as
    /// `codegen::constants` asks for them: a multiple of 32 bytes.
    pub constants: Option<(u32, u32)>,
    /// The same for the pixel shader.
    pub pixel_constants: Option<(u32, u32)>,
    /// By location.
    pub attributes: &'a [Attribute],
    /// Kernels from `codegen::compile`.
    pub vertex: &'a [u32],
    pub pixel: &'a [u32],
    /// Locations the pixel shader takes from the vertex shader.
    pub locations: u32,
    /// A bit for each location the pixel shader takes without interpolation.
    pub flat: u32,
    pub viewport: Viewport,
    pub scissor: Scissor,
    pub topology: Topology,
    /// Vertices, or indices with `indices`, from `first`.
    pub count: u32,
    pub first: u32,
    pub instances: u32,
    pub first_instance: u32,
    pub indices: Option<Indices>,
    /// The vertex shader takes the vertex's and instance's numbers, at
    /// `ir::SYSTEM_LOCATION`. They arrive after the attributes: there must then
    /// be one of those for each location up to the highest the shader reads.
    pub numbered: bool,
    pub state: State,
    /// What the pixel shader's texture units sample.
    pub textures: &'a [Sampled],
    /// The pixel shader discards: depth is written only once it has run.
    pub kills: bool,
}

/// BLEND_STATE: two dwords.
fn blend_state(s: &State) -> [u32; 2] {
    let factors = match s.blend {
        // what Intel writes without blending
        None => 0x0010_8021,
        Some(b) => {
            0xC000_0000
                | ((b.alpha_op as u32) << 26)
                | ((b.src_alpha as u32) << 20)
                | ((b.dst_alpha as u32) << 15)
                | ((b.color_op as u32) << 11)
                | ((b.src_color as u32) << 5)
                | b.dst_color as u32
        }
    };
    // write disables: blue 24, green 25, red 26, alpha 27
    let keep = |channel: u32, bit: u32| ((s.keep >> channel) & 1) << bit;
    let masks = keep(0, 26) | keep(1, 25) | keep(2, 24) | keep(3, 27);
    // bits 0 to 3: clamp to the target's range before and after blending
    [factors, 0x0000_000B | masks]
}

/// The state of the 3D pipeline, for draws into memory the caller owns.
pub struct Pipeline3d {
    bo: Buffer,
    /// The batch being recorded, and how much it holds.
    batch: Vec<u32>,
    draws: u32,
    pixels: u64,
    vertices: u64,
    /// Where its draws write, and what has to stay the same among them.
    writes: Vec<Range<u64>>,
    key: Vec<u32>,
    /// The kernels in the arena, and where they are from the shader area.
    kernels: Vec<(Vec<u32>, u32)>,
    arena_used: u32,
    limit: u32,
    /// The set of slots the next batch uses, and what to wait for before
    /// writing in each.
    generation: usize,
    running: [u64; GENERATIONS],
    /// Wait for every batch, to compare against.
    wait: bool,
}

impl Pipeline3d {
    /// What the offsets of the shaders' buffers count from.
    pub const BUFFER_BASE: u64 = BASE as u64;

    /// Takes the same addresses as `Renderer`: a device has one of them.
    pub fn new(dev: &mut Device) -> Result<Pipeline3d> {
        let bytes = (ARENA + ARENA_BYTES) as usize;
        let mut bo = dev.alloc(BASE.into(), bytes)?;
        bo.fill(0, bytes / 4, 0);
        for slot in 0..GENERATIONS as u32 * SLOTS {
            let at = slot * SLOT;
            for (offset, mut data) in state(1, 1) {
                // binding table entries count from the start of the area
                if offset == SURFACE_AREA {
                    data.iter_mut().for_each(|entry| *entry += at);
                }
                bo.write((offset + at) as usize, &data);
            }
        }
        // one draw a batch, to compare against when something looks wrong
        let limit = match std::env::var_os("HSW_NO_BATCHING") {
            Some(_) => 1,
            None => SLOTS,
        };
        Ok(Pipeline3d {
            bo,
            batch: Vec::new(),
            draws: 0,
            pixels: 0,
            vertices: 0,
            writes: Vec::new(),
            key: Vec::new(),
            kernels: Vec::new(),
            arena_used: 0,
            limit,
            generation: 0,
            running: [0; GENERATIONS],
            wait: std::env::var_os("HSW_SYNC").is_some(),
        })
    }

    /// Draws and waits for the GPU. The addresses must be mapped on `dev`.
    pub fn draw(&mut self, dev: &mut Device, d: &Draw) -> Result {
        self.record(dev, d)?;
        self.flush(dev)
    }

    /// Runs what `record` has gathered and waits for it and for all that ran
    /// before. Nothing is left over either way.
    pub fn flush(&mut self, dev: &mut Device) -> Result {
        self.kick(dev)?;
        dev.wait_idle()
    }

    /// Starts what `record` has gathered, without waiting for it: what it reads
    /// and writes must stay until a `flush`. Nothing is left over either way.
    pub fn kick(&mut self, dev: &mut Device) -> Result {
        if self.draws == 0 {
            return Ok(());
        }
        end_batch(&mut self.batch);
        let result = dev.submit_async(&self.batch).and_then(|value| {
            self.running[self.generation] = value;
            self.generation = (self.generation + 1) % GENERATIONS;
            if self.wait {
                dev.wait_for(value)?;
            }
            Ok(())
        });
        let draws = self.draws;
        self.batch.clear();
        self.writes.clear();
        (self.draws, self.pixels, self.vertices) = (0, 0, 0);
        result.map_err(|e| format!("{e} (a batch of {draws} draws)"))
    }

    /// The slot of the next draw.
    fn slot(&self) -> u32 {
        self.generation as u32 * SLOTS + self.draws
    }

    pub fn pending(&self) -> bool {
        self.draws != 0
    }

    /// Puts a kernel in the arena, which has room for it, if it is not there,
    /// and returns where it is from the shader area.
    fn kernel(&mut self, words: &[u32]) -> u32 {
        if let Some((_, at)) = self.kernels.iter().find(|(k, _)| k == words) {
            return *at;
        }
        let at = ARENA + self.arena_used;
        self.arena_used += kernel_bytes(words);
        self.bo.write(at as usize, words);
        let after = at as usize + size_of_val(words);
        self.bo.write(after, &[0; PREFETCH as usize / 4]);
        self.kernels.push((words.to_vec(), at - SHADER_AREA));
        at - SHADER_AREA
    }

    /// Adds a draw to the batch, which `flush` runs; it may run by itself
    /// earlier, when it is full or the new draw reads or replaces what it
    /// writes. The addresses must be mapped on `dev`, and what the draw reads
    /// must stay as it is until the batch has run. A rejected draw adds nothing.
    pub fn record(&mut self, dev: &mut Device, d: &Draw) -> Result {
        let t = d.target;
        let fits = |t: &Target| {
            let row = t.width.checked_mul(t.format.bytes());
            (1..=MAX_SIZE).contains(&t.width)
                && (1..=MAX_SIZE).contains(&t.height)
                && row.is_some_and(|row| t.pitch >= row && t.pitch <= 0x4_0000)
                && t.address.is_multiple_of(t.format.bytes())
        };
        let same = |o: &Target| fits(o) && (o.width, o.height) == (t.width, t.height);
        if !fits(&t) || !d.more_targets.iter().flatten().all(same) {
            return Err("unsupported render target".into());
        }
        if d.bindings.len() > MAX_ATTRIBUTES
            || d.attributes.len() > MAX_ATTRIBUTES
            || d.locations > ir::MAX_LOCATIONS
            || d.attributes
                .iter()
                .any(|a| a.binding as usize >= d.bindings.len() || a.offset > 2047)
            || d.bindings.iter().any(|b| b.stride > 2048 || b.bytes == 0)
        {
            return Err("unsupported vertex input".into());
        }
        let pushed = d.constants.into_iter().chain(d.pixel_constants);
        if pushed.into_iter().any(|(address, registers)| {
            !address.is_multiple_of(32) || registers > codegen::MAX_CONSTANT_REGISTERS
        }) {
            return Err("unsupported constants".into());
        }
        if d.vertex.len() > PIXEL_KERNEL_DWORDS || d.pixel.len() > PIXEL_KERNEL_DWORDS {
            return Err("shader too long".into());
        }
        // the drawing rectangle: the scissor within the target
        let s = d.scissor;
        let right = s.x.saturating_add(s.width).min(t.width);
        let bottom = s.y.saturating_add(s.height).min(t.height);
        if d.count == 0 || d.instances == 0 || s.x >= right || s.y >= bottom {
            return Ok(());
        }
        let aligned = |s: &Sampled| {
            (1..=MAX_SIZE).contains(&s.width)
                && (1..=MAX_SIZE).contains(&s.height)
                && s.pitch >= s.width * s.format.bytes()
                && s.pitch <= 0x4_0000
                && s.levels >= 1
                && s.base_level + s.levels <= 15
                && s.address.is_multiple_of(s.format.bytes())
        };
        if d.textures.len() > ir::MAX_TEXTURES || !d.textures.iter().all(aligned) {
            return Err("unsupported texture".into());
        }
        let state = &d.state;
        if let Some(z) = state.depth
            && (z.pitch < t.width * z.format.bytes()
                || z.pitch > 0x4_0000
                || !z.pitch.is_multiple_of(128)
                || !z.address.is_multiple_of(4096))
        {
            return Err("unsupported depth buffer".into());
        }
        if let Some(st) = state.stencil
            && (state.depth.is_none()
                || st.pitch < t.width
                || st.pitch > 0x1_0000
                || !st.pitch.is_multiple_of(64)
                || !st.address.is_multiple_of(4096))
        {
            return Err("unsupported stencil buffer".into());
        }

        // where it writes, and what the hardware cannot change between draws
        // without a flush
        let area = |address: u32, pitch: u32| {
            u64::from(address)..u64::from(address) + u64::from(pitch) * u64::from(t.height)
        };
        let targets = std::iter::once(t).chain(d.more_targets.into_iter().flatten());
        let mut writes: Vec<Range<u64>> = targets.map(|t| area(t.address, t.pitch)).collect();
        writes.extend(state.depth.map(|z| area(z.address, z.pitch)));
        writes.extend(state.stencil.map(|s| area(s.address, s.pitch)));
        let mut key = vec![t.width, t.height, (s.y << 16) | s.x, (bottom << 16) | right];
        for target in std::iter::once(Some(t)).chain(d.more_targets) {
            let words = target.map_or([0; 3], |t| [t.address, t.pitch, t.format as u32]);
            key.extend(words);
        }
        key.extend(
            state
                .depth
                .map_or([0; 3], |z| [z.address, z.pitch, z.format as u32]),
        );
        key.extend(state.stencil.map_or([0; 2], |s| [s.address, s.pitch]));

        let pixels = u64::from(right - s.x) * u64::from(bottom - s.y);
        let vertices = u64::from(d.count) * u64::from(d.instances);
        // what this draw reads of what the batch writes, by address
        let reads = d
            .textures
            .iter()
            .map(|s| (s.address, u64::from(s.pitch) * u64::from(s.height) * 2))
            .chain(d.bindings.iter().map(|b| (b.address, u64::from(b.bytes))))
            .chain(d.indices.map(|i| (i.address, u64::from(i.bytes))))
            .chain(
                d.constants
                    .into_iter()
                    .chain(d.pixel_constants)
                    .map(|(a, registers)| (a, 32 * u64::from(registers))),
            );
        let overlaps = reads.into_iter().any(|(address, bytes)| {
            let (from, to) = (u64::from(address), u64::from(address) + bytes);
            self.writes.iter().any(|w| from < w.end && w.start < to)
        });
        if overlaps
            || self.draws == self.limit
            || (self.draws != 0 && self.key != key)
            || self.pixels + pixels > BATCH_PIXELS
            || self.vertices + vertices > BATCH_VERTICES
        {
            // the next batch may run after this one without the CPU between:
            // each ends by writing its caches out, and starts by emptying them
            self.kick(dev)?;
        }
        // before the slot is chosen: a full arena flushes
        let bytes = kernel_bytes(d.pixel) + kernel_bytes(d.vertex);
        if self.arena_used + bytes > ARENA_BYTES {
            // nothing pending may use what is overwritten
            self.flush(dev)?;
            self.kernels.clear();
            self.arena_used = 0;
        }
        if self.draws == 0 {
            dev.wait_for(self.running[self.generation])?;
        }
        let pixel_kernel = self.kernel(d.pixel);
        let vertex_kernel = self.kernel(d.vertex);

        let mut elements: Vec<u32> = d
            .attributes
            .iter()
            .flat_map(|a| {
                let first = (a.binding << 26) | (1 << 25) | (a.format.code << 16) | a.offset;
                [first, a.format.controls()]
            })
            .collect();
        if d.numbered {
            // the two bases from a buffer of their own, then the numbers as
            // the hardware counts them: copied components must come first
            let numbers = (BASE_BINDING << 26) | (1 << 25) | (UINT4 << 16);
            elements.extend([numbers, 0x1156_0000]);
        }
        if elements.is_empty() {
            elements = vec![0x0200_0000, 0x2222_0000]; // there must be one
        }
        let pipe = Pipe {
            kills: d.kills,
            cull: state.cull as u32,
            front_ccw: state.front_ccw,
            wireframe: state.wireframe,
            // 2D, writable, not hierarchical; bit 27: stencil is written
            depth: state.depth.map(|z| {
                let size = ((t.height - 1) << 18) | ((t.width - 1) << 4);
                let stencil = u32::from(state.stencil.is_some()) << 27;
                let first = 0x3000_0000 | stencil | ((z.format as u32) << 18);
                [first | (z.pitch - 1), z.address, size, 5, 0, 0]
            }),
            // the pitch field counts two rows of the W tiling
            stencil: state
                .stencil
                .map(|s| [0x8A00_0000 | (2 * s.pitch - 1), s.address]),
            constants: d.constants.map_or((0, 0), |(a, registers)| (registers, a)),
            pixel_constants: d
                .pixel_constants
                .map_or((0, 0), |(a, registers)| (registers, a)),
            indices: d.indices.map(|i| {
                let format = if i.wide { 2 } else { 1 };
                let last = i.address + i.bytes.saturating_sub(1);
                [format, i.address, last, i.base_vertex as u32]
            }),
            instances: d.instances,
            first_instance: d.first_instance,
        };
        let mut buffers: Vec<u32> = d
            .bindings
            .iter()
            .enumerate()
            .flat_map(|(i, b)| {
                // bit 20: an element per instance, not per vertex
                let per_instance = u32::from(b.instance_rate != 0) << 20;
                let first = ((i as u32) << 26) | per_instance | 0x0005_4000 | b.stride;
                [first, b.address, b.address + (b.bytes - 1), b.instance_rate]
            })
            .collect();
        let bases_at = buffers.len();
        if d.numbered {
            // pitch 0: every vertex reads the same
            let first = (BASE_BINDING << 26) | 0x0005_4000;
            buffers.extend([first, 0, 0, 0]);
        }
        let attributes = if d.numbered {
            d.attributes.len() as u32 + 1
        } else {
            d.attributes.len() as u32
        };
        // the commands, in the next slot; if they do not fit, in the first of a
        // new batch
        let commands = loop {
            let at = self.slot() * SLOT;
            if d.numbered {
                let bases = BASE + BASES_AREA + self.slot() * 16;
                buffers[bases_at + 1..bases_at + 3].copy_from_slice(&[bases, bases + 15]);
            }
            let mut commands = Vec::new();
            if self.draws == 0 {
                begin_batch(&mut commands);
            }
            draw_commands(
                &mut commands,
                &Job {
                    topology: d.topology,
                    count: d.count,
                    first: d.first,
                    vertex_stage: true,
                    varyings: Varyings {
                        count: d.locations.max(1),
                        flat: d.flat,
                    },
                    input_pairs: attributes.div_ceil(2).max(1),
                    first_pixel: (s.y << 16) | s.x,
                    last_pixel: ((bottom - 1) << 16) | (right - 1),
                    elements: &elements,
                    buffers: &buffers,
                    pipe,
                    surfaces: at,
                    dynamic: at,
                    vertex_kernel,
                    pixel_kernel,
                },
                self.draws == 0,
            );
            // room for end_batch and what submit keeps for itself
            let room = BATCH_BYTES / 4 - 64;
            if self.draws == 0 || self.batch.len() + commands.len() <= room {
                break commands;
            }
            self.flush(dev)?;
        };
        self.write_slot(d);
        self.batch.extend(commands);
        self.draws += 1;
        self.pixels += pixels;
        self.vertices += vertices;
        self.writes = writes;
        self.key = key;
        Ok(())
    }

    /// The state in memory of the draw that takes the next slot.
    fn write_slot(&mut self, d: &Draw) {
        let t = d.target;
        let at = self.slot() * SLOT;
        let surfaces = (SURFACE_AREA + at) as usize;
        let dynamic = (DYNAMIC_AREA + at) as usize;
        let state = &d.state;
        for (unit, s) in d.textures.iter().enumerate() {
            let surface = [
                0x2001_0000 | ((s.format as u32) << 18),
                s.address,
                ((s.height - 1) << 16) | (s.width - 1),
                s.pitch - 1,
                0,
                // cacheability, the first level and the number of the others
                0x0005_0000 | (s.base_level << 4) | (s.levels - 1),
                0,
                0x0977_0000,
            ];
            let entry = unit * 32;
            self.bo
                .write(surfaces + TEXTURE_STATE as usize + entry, &surface);
            self.bo
                .write(dynamic + SAMPLER as usize + entry, &s.sampler.words());
        }
        let size = ((t.height - 1) << 16) | (t.width - 1);
        let surface = |o: &Target| {
            let first = 0x2001_0000 | ((o.format as u32) << 18);
            [
                first,
                o.address,
                size,
                o.pitch - 1,
                0,
                0x0005_0000,
                0,
                0x0977_0000,
            ]
        };
        self.bo
            .write(surfaces + SURFACE_STATE as usize, &surface(&t));
        for (n, target) in d.more_targets.iter().enumerate() {
            // SURFTYPE_NULL: writes are dropped
            let nowhere = [0xE000_0000, 0, size, 0, 0, 0, 0, 0];
            let words = target.as_ref().map_or(nowhere, surface);
            self.bo
                .write(surfaces + MORE_TARGET_STATE as usize + n * 32, &words);
        }
        let v = d.viewport;
        let viewport = [
            v.width / 2.0,
            v.height / 2.0,
            v.max_depth - v.min_depth,
            v.x + v.width / 2.0,
            v.y + v.height / 2.0,
            v.min_depth,
        ]
        .map(f32::to_bits);
        self.bo.write(dynamic + SF_CLIP_VP as usize, &viewport);
        // an entry a target, all alike
        let blend = [blend_state(state); ir::MAX_TARGETS];
        self.bo
            .write(dynamic + BLEND as usize, blend.as_flattened());
        let constants = state.blend_constants.map(f32::to_bits);
        self.bo.write(dynamic + COLOR_CALC as usize + 8, &constants);
        let depth_state = state.depth.map_or(0, |z| {
            0x8000_0000 | ((z.compare as u32) << 27) | (u32::from(z.write) << 26)
        });
        let [stencil, masks] = state.stencil.map_or([0, 0], |s| s.words());
        self.bo.write(
            dynamic + DEPTH_STENCIL as usize,
            &[stencil, masks, depth_state],
        );
        let references = state.stencil.map_or(0, |s| s.references());
        self.bo.write(dynamic + COLOR_CALC as usize, &[references]);
        let range = [v.min_depth.min(v.max_depth), v.min_depth.max(v.max_depth)];
        self.bo
            .write(dynamic + CC_VP as usize, &range.map(f32::to_bits));
        if d.numbered {
            // what the hardware leaves out of its counts
            let base = d.indices.map_or(d.first, |i| i.base_vertex as u32);
            self.bo.write(
                (BASES_AREA + self.slot() * 16) as usize,
                &[base, d.first_instance, 0, 0],
            );
        }
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;

    /// As `capture.exe drawstencil` recorded Intel's driver.
    #[test]
    fn stencil_state() {
        let face = |compare, fail, depth_fail, pass, reference| Face {
            compare,
            fail,
            depth_fail,
            pass,
            read_mask: 0x5A,
            write_mask: 0xA5,
            reference,
        };
        let stencil = Stencil {
            address: 0,
            pitch: 64,
            front: face(
                Compare::Equal,
                StencilOp::Replace,
                StencilOp::IncrementClamp,
                StencilOp::Invert,
                0x33,
            ),
            back: face(
                Compare::NotEqual,
                StencilOp::Decrement,
                StencilOp::Zero,
                StencilOp::Increment,
                0x33,
            ),
        };
        assert_eq!(stencil.words(), [0xB4FC_EC68, 0x5AA5_5AA5]);
        assert_eq!(stencil.references(), 0x3333_0000);
    }

    #[test]
    fn matches_the_captured_sampler_state() {
        // point minification, linear magnification, clamp U, mirror V
        let sampler = Sampler {
            min_linear: false,
            mag_linear: true,
            address: [ir::Address::Clamp, ir::Address::Mirror],
            ..Sampler::default()
        };
        assert_eq!(sampler.words(), [0x0012_0001, 0x000E_0003, 0, 0x0007_E088]);
    }
}
