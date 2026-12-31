//! 2D triangles into a linear image of four dwords a pixel on Gen7.5.
//! No depth or blending yet.
//!
//! The command sequence follows the one Intel's driver was observed to use for a
//! buffer copy on this GPU. Command names are given where identified.
//! Port of src/hw/gen75/render.c and render.h.

use super::common;
use super::eu::{self, Src};
use crate::kmt::{Buffer, Device, Result};

pub const MAX_VERTICES: u32 = 1024;
pub const MAX_SIZE: u32 = 4096;

/// One buffer at a fixed GPU address, split into areas.
const BASE: u32 = 0x0010_0000;
const SURFACE_AREA: u32 = 0x00000; // binding table and surface state
const DYNAMIC_AREA: u32 = 0x10000;
const SHADER_AREA: u32 = 0x20000;
const VERTEX_AREA: u32 = 0x30000;
const TEXTURE_AREA: u32 = 0x38000;
const IMAGE_AREA: u32 = 0x40000;

/// Offsets within the dynamic state area.
const SCISSOR: u32 = 0x000;
const SF_CLIP_VP: u32 = 0x040;
const CC_VP: u32 = 0x080;
const DEPTH_STENCIL: u32 = 0x0C0;
const SAMPLER: u32 = 0x0E0;
const BLEND: u32 = 0x100;
const COLOR_CALC: u32 = 0x140;

const SURFACE_STATE: u32 = 0x40; // offset in the surface area
const TEXTURE_STATE: u32 = 0x60;
/// The widest and tallest texture `TEXTURE_AREA` holds.
pub const MAX_TEXTURE: u32 = 64;
/// SURFACE_STATE dword 0: a linear 2D image of R8G8B8A8_UNORM, to be sampled.
const RGBA8_SURFACE: u32 = 0x231D_0000;
const VERTEX_BYTES: u32 = 32;
/// The vertex kernel, after the pixel kernel in the shader area.
const VERTEX_KERNEL: u32 = 0xF000;
/// Room for the pixel kernel, before it.
const PIXEL_KERNEL_DWORDS: usize = VERTEX_KERNEL as usize / 4;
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    /// three vertices per triangle
    Triangles = 0x04,
    /// three corners of an axis-aligned rectangle
    Rectangle = 0x0F,
}

#[derive(Clone, Copy)]
struct Varyings {
    count: u32,
    first_is_flat: bool,
}

/// What the built-in vertex shader passes on: the position again, which nothing
/// interpolates, the colour and, for textures, the coordinate.
const fn built_in(count: u32) -> Varyings {
    Varyings {
        count,
        first_is_flat: true,
    }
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
    // shaders write entry 1 and sample entry 2
    let binding_table = vec![0, SURFACE_STATE, TEXTURE_STATE];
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
fn build_batch(topology: Topology, count: u32, vertex_stage: bool, varyings: Varyings) -> Vec<u32> {
    let mut p = Vec::new();
    common::preamble(
        &mut p,
        BASE,
        BASE + SURFACE_AREA,
        BASE + DYNAMIC_AREA,
        BASE + SHADER_AREA,
    );
    let mut emit = |words: &[u32]| p.extend_from_slice(words);
    emit(&[0x780A_5001, 0x40, 0]);
    emit(&[0x1100_0001, 0x2418, 1]);

    // Unused vertex, hull, tessellation, domain and geometry stages.
    emit(&[0x680B_0000]);
    if vertex_stage {
        // one GRF of header, two pairs of attributes from the entry
        emit(&[0x7810_0004, VERTEX_KERNEL, 0, 0, 0x0010_1000, 0x8B80_0401]); // VS
    } else {
        emit(&[0x7810_0004, 0, 0, 0, 0x800, 0]); // VS off
    }
    emit(&[0x7815_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_VS
    emit(&[0x781B_0005, 0, 0, 0, 0, 0, 0]); // HS
    emit(&[0x7819_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_HS
    emit(&[0x781C_0002, 0, 0x427C_0000, 0x4280_0000]); // TE
    emit(&[0x781D_0004, 0, 0, 0, 0, 0]); // DS
    emit(&[0x781A_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_DS
    emit(&[0x7811_0005, 0, 0, 0, 0x20000, 8, 0]); // GS
    emit(&[0x7816_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_GS
    emit(&[0x781E_0001, 0, 0]); // STREAMOUT
    emit(&[0x7900_0002, 0, 0x3FFF_3FFF, 0]);

    emit(&[0x780F_0000, SCISSOR]); // state pointers
    emit(&[0x7821_0000, SF_CLIP_VP]);
    emit(&[0x7823_0000, CC_VP]);
    emit(&[0x7A00_0003, 0x0100_2000, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_0001, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_2000, 0, 0, 0]);
    emit(&[0x7805_0005, 0xE000_0000, 0, 0, 5, 0, 0]); // no depth buffer
    emit(&[0x7806_0001, 0x0A00_0000, 0]); // no stencil buffer
    emit(&[0x7807_0001, 0x0A00_0000, 0]); // no hierarchical depth
    emit(&[0x7825_0000, DEPTH_STENCIL | 1]);
    if vertex_stage {
        // positions leave the vertex shader in clip space: clip and transform
        emit(&[0x7812_0002, 0x0005_0400, 0xDC00_0001, 0x0003_FFE0]); // CLIP
        emit(&[0x7813_0005, 0x0000_0402, 0x2002_0800, 0x0200_4808, 0, 0, 0]); // SF
    } else {
        emit(&[0x7812_0002, 0x0015_0000, 0x4000_0201, 0x0003_FFE0]); // CLIP
        emit(&[0x7813_0005, 0x0000_0001, 0x2002_0000, 0x0200_4808, 0, 0, 0]); // SF
    }
    emit(&[
        0x781F_000C,
        // attributes passed to the pixel shader, and how much of the entry to read
        (varyings.count << 22) | (varyings.count.div_ceil(2) << 11) | 0x10,
        0x0001_0000,
        0x0003_0002,
        0x0005_0004,
        0x0007_0006,
        0x0009_0008,
        0x000B_000A,
        0x000D_000C,
        0x000F_000E,
        0,
        u32::from(varyings.first_is_flat),
        0,
        0,
    ]); // SBE
    emit(&[0x782F_0000, SAMPLER]);
    emit(&[0x7824_0000, BLEND | 1]);
    emit(&[0x780E_0000, COLOR_CALC | 1]);
    emit(&[0x7818_0000, 1]); // SAMPLE_MASK
    // URB allocations; vertex shader entries are 128 bytes
    let (vertex, others) = if vertex_stage {
        (0x0601_0680, 0x4000_0000)
    } else {
        (0x680, 0)
    };
    emit(&[0x7830_0000, vertex]);
    emit(&[0x7831_0000, others]);
    emit(&[0x7832_0000, others]);
    emit(&[0x7833_0000, others]);
    emit(&[0x7814_0001, 0x2000_0A80, 0]); // WM
    emit(&[
        0x7820_0006,
        0, // kernel
        // without "single program flow" (bit 31): channels of a thread may take
        // different paths
        0x0408_0000,
        0,
        0x6580_1401,
        0x0004_0000,
        0,
        0,
    ]); // PS, SIMD8 only
    emit(&[0x7817_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_PS
    emit(&[0x790D_0002, 0, 0x8888_8888, 0x8888_8888]); // MULTISAMPLE: 1x
    if vertex_stage {
        // position (x, y, 0, 1), colour, texture coordinate
        emit(&[
            0x7809_0005,
            0x0285_0000,
            0x1123_0000,
            0x0200_0008,
            0x1111_0000,
            0x0285_0018,
            0x1123_0000,
        ]); // VERTEX_ELEMENTS
    } else {
        emit(&[
            0x7809_0007,
            0x0200_0000,
            0x2222_0000,
            0x0200_0000,
            0x1111_0000,
            0x0200_0000,
            0x1111_0000,
            0x0200_0010,
            0x1111_0000,
        ]); // VERTEX_ELEMENTS
    }
    emit(&[0x1100_0001, 0x7008, 0x0280_0000]);
    emit(&[0x782A_0000, SURFACE_AREA]); // BINDING_TABLE_PS
    emit(&[
        0x7808_0003,
        0x0005_0000 | 0x4000 | VERTEX_BYTES, // VERTEX_BUFFERS
        BASE + VERTEX_AREA,
        BASE + VERTEX_AREA + count * VERTEX_BYTES - 1,
        0,
    ]);
    emit(&[0x7B00_0005, topology as u32, count, 0, 1, 0, 0]); // 3DPRIMITIVE
    emit(&[0x0280_0000]); // MI_ARB_CHECK
    emit(&[0x680B_0001]);

    // Make the image visible to the CPU.
    emit(&[0x7A00_0003, 0x0010_1021, 0, 0, 0]);
    emit(&[0x7A00_0003, 0x0100_0C1C, 0, 0, 0]);
    emit(&[0x1100_0001, 0xE184, 0x0200_0000]);
    emit(&[0x780E_0000, 1]);
    emit(&[0x7A00_0003, 0x0010_1000, 0, 0, 0]);
    emit(&[0x0500_0000]); // MI_BATCH_BUFFER_END
    p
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

        let none = Varyings {
            count: 2,
            first_is_flat: false,
        };
        let batch = build_batch(topology, count, false, none);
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
            first_is_flat: false,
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

        let batch = build_batch(Topology::Triangles, count, true, varyings);
        self.dev.submit(&batch)
    }
}
