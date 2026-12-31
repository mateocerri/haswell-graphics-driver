//! Flat-colour 2D triangles into a linear R32G32B32A32_UINT image on Gen7.5.
//! No vertex shader, depth, blending or textures yet.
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
const VERTEX_BYTES: u32 = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Topology {
    /// three vertices per triangle
    Triangles = 0x04,
    /// three corners of an axis-aligned rectangle
    Rectangle = 0x0F,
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
    let binding_table = vec![0, SURFACE_STATE]; // the shader writes entry 1
    let surface = vec![
        0x2009_0000, // 2D, R32G32B32A32_UINT, linear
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

/// The batch that draws `count` vertices and makes the image visible to the
/// CPU. Ends with MI_BATCH_BUFFER_END.
fn build_batch(topology: Topology, count: u32) -> Vec<u32> {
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
    emit(&[0x7810_0004, 0, 0, 0, 0x800, 0]); // VS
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
    emit(&[0x7812_0002, 0x0015_0000, 0x4000_0201, 0x0003_FFE0]); // CLIP
    emit(&[0x7813_0005, 0x0000_0001, 0x2002_0000, 0x0200_4808, 0, 0, 0]); // SF
    emit(&[
        0x781F_000C,
        0x0080_0810,
        0x0001_0000,
        0x0003_0002,
        0x0005_0004,
        0x0007_0006,
        0x0009_0008,
        0x000B_000A,
        0x000D_000C,
        0x000F_000E,
        0,
        0,
        0,
        0,
    ]); // SBE
    emit(&[0x782F_0000, SAMPLER]);
    emit(&[0x7824_0000, BLEND | 1]);
    emit(&[0x780E_0000, COLOR_CALC | 1]);
    emit(&[0x7818_0000, 1]); // SAMPLE_MASK
    emit(&[0x7830_0000, 0x680]); // URB allocations
    emit(&[0x7831_0000, 0]);
    emit(&[0x7832_0000, 0]);
    emit(&[0x7833_0000, 0]);
    emit(&[0x7814_0001, 0x2000_0A80, 0]); // WM
    emit(&[
        0x7820_0006,
        0, // kernel
        0x8408_0000,
        0,
        0x6580_1401,
        0x0004_0000,
        0,
        0,
    ]); // PS, SIMD8 only
    emit(&[0x7817_0005, 0, 0, 5, 0, 0, 0]); // CONSTANT_PS
    emit(&[0x790D_0002, 0, 0x8888_8888, 0x8888_8888]); // MULTISAMPLE: 1x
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

        for i in 0..count as usize {
            let one = [xy[i * 2], xy[i * 2 + 1], 1.0, 1.0].map(f32::to_bits);
            let offset = VERTEX_AREA as usize + i * VERTEX_BYTES as usize;
            self.bo.write(offset, &one);
        }

        let batch = build_batch(topology, count);
        self.dev.submit(&batch)
    }
}
