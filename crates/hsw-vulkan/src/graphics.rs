//! Images, render passes and the graphics pipeline.
//!
//! Colour attachments in linear images with an optional depth and stencil
//! buffer, vertex and fragment shaders that may read buffers and textures, and
//! triangles. Writes from graphics shaders are not there yet, and asking for
//! them fails.

use hsw::gen75::mip;
use hsw::gen75::render::{
    Attribute, AttributeFormat, Blend, BlendFactor, BlendOp, Compare, Cull, Depth, DepthFormat,
    Draw, Face, Format, Indices, Scissor, State, Stencil, StencilOp, Target, Topology,
    VertexBinding, Viewport,
};

use super::sampler;
use super::*;

/// Vertex buffer binding numbers.
pub(super) const VERTEX_BINDINGS: usize = 16;

/// Whether a VkFormat holds depth.
pub(super) fn is_depth(format: u32) -> bool {
    matches!(
        format,
        vk::FORMAT_D16_UNORM | vk::FORMAT_D32_SFLOAT | vk::FORMAT_D32_SFLOAT_S8_UINT
    )
}

/// A colour image, or a depth buffer, which the GPU tiles, with the stencil
/// buffer after it if the format has one.
#[derive(Clone, Copy)]
pub(super) struct Image {
    /// None for depth.
    pub format: Option<Format>,
    /// The VkFormat of a depth image.
    depth_format: u32,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub levels: u32,
    /// Rows of `pitch` bytes that all the levels take.
    pub rows: u32,
    memory: *const Memory,
    offset: u64,
}

impl Image {
    pub fn size(&self) -> u64 {
        self.main_size() + self.stencil_size()
    }

    /// The colours or the depths.
    fn main_size(&self) -> u64 {
        // a tiled buffer holds whole tiles of 32 rows
        let rows = match self.format {
            Some(_) => self.rows,
            None => self.rows.next_multiple_of(32),
        };
        u64::from(self.pitch) * u64::from(rows)
    }

    /// Bytes across a row of stencil tiles, if there is a stencil buffer.
    fn stencil_pitch(&self) -> Option<u32> {
        (self.depth_format == vk::FORMAT_D32_SFLOAT_S8_UINT)
            .then(|| self.width.next_multiple_of(64))
    }

    fn stencil_size(&self) -> u64 {
        let rows = self.height.next_multiple_of(64);
        self.stencil_pitch()
            .map_or(0, |pitch| u64::from(pitch) * u64::from(rows))
    }

    fn depth_kind(&self) -> DepthFormat {
        match self.depth_format {
            vk::FORMAT_D16_UNORM => DepthFormat::D16Unorm,
            _ => DepthFormat::D32Float,
        }
    }

    /// Where its first pixel is, for the CPU; nothing if it has no memory or
    /// does not fit in it.
    pub unsafe fn pixels(&self) -> Option<*mut u8> {
        let memory = self.memory.as_ref()?;
        (self.offset.checked_add(self.size())? <= memory.size)
            .then(|| memory.bytes.as_ptr().add(self.offset as usize))
    }

    pub unsafe fn address(&self) -> Option<u32> {
        self.pixels()?;
        Some((self.memory.as_ref()?.bytes.address() + self.offset) as u32)
    }

    /// One level as an image of its own, at the same pitch.
    pub fn level(&self, level: u32) -> Option<Image> {
        if level >= self.levels {
            return None;
        }
        let (x, y) = mip::origin(self.width, self.height, level);
        let (width, height) = mip::extent(self.width, self.height, level);
        let texel = self.format.map_or(4, Format::bytes);
        Some(Image {
            width,
            height,
            levels: 1,
            rows: height,
            offset: self.offset + u64::from(y) * u64::from(self.pitch) + u64::from(x * texel),
            ..*self
        })
    }

    unsafe fn target(&self) -> Option<Target> {
        Some(Target {
            address: self.address()?,
            width: self.width,
            height: self.height,
            pitch: self.pitch,
            format: self.format?,
        })
    }
}

pub(super) struct View {
    pub image: *const Image,
    /// The levels it shows.
    pub base_level: u32,
    pub levels: u32,
}

/// Where each subpass's attachments are among the framebuffer's, and which of
/// those are cleared.
pub(super) struct RenderPass {
    /// The colour attachments of each, `usize::MAX` for none, and its depth.
    subpasses: Vec<([usize; ir::MAX_TARGETS], Option<usize>)>,
    /// Of each attachment: whether its colour or depth is cleared, and its
    /// stencil.
    clears: Vec<(bool, bool)>,
}

pub(super) struct Framebuffer {
    views: Vec<*const View>,
}

/// The images a render pass draws into.
#[derive(Clone, Copy)]
pub(super) struct Attachments {
    pub color: [*const Image; ir::MAX_TARGETS],
    pub depth: *const Image,
}

/// The vertex and pixel kernels for buffers at the places given.
type Kernels = (Buffers, Vec<u32>, Vec<u32>);

pub(super) struct GraphicsPipeline {
    sets: usize,
    /// The two programs, and which bindings of the set they read.
    vertex: Program,
    pixel: Program,
    uses: u64,
    kernels: Mutex<Vec<Kernels>>,
    locations: u32,
    /// The vertex shader reads `gl_VertexIndex` or `gl_InstanceIndex`.
    numbered: bool,
    /// By location: the binding's number, and where in a vertex.
    attributes: Vec<Attribute>,
    strides: [u32; VERTEX_BINDINGS],
    topology: Topology,
    /// Absent if set by commands.
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
    cull: Cull,
    front_ccw: bool,
    wireframe: bool,
    blend: Option<Blend>,
    keep: u32,
    /// Absent if set by commands.
    blend_constants: Option<[f32; 4]>,
    /// The stencil test's faces, and which of their compare masks, write masks
    /// and references commands set.
    stencil: Option<[Face; 2]>,
    dynamic_stencil: [bool; 3],
    /// The test and whether it writes; nothing without a depth test.
    depth: Option<(Compare, bool)>,
    /// Which bindings step once an instance.
    per_instance: [bool; VERTEX_BINDINGS],
}

/// What a command buffer has bound for drawing.
#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub pipeline: *const GraphicsPipeline,
    /// Null outside a render pass.
    pub attachments: Attachments,
    /// The descriptor set of the graphics bind point.
    pub set: Sets,
    /// The index buffer, its offset, and whether it holds 32-bit indices.
    indices: (*const Buffer, u64, bool),
    blend_constants: [f32; 4],
    /// Compare masks, write masks and references, front and back.
    stencil: [[u8; 2]; 3],
    buffers: [(*const Buffer, u64); VERTEX_BINDINGS],
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
}

impl Default for Bound {
    fn default() -> Bound {
        Bound {
            pipeline: ptr::null(),
            attachments: Attachments {
                color: [ptr::null(); ir::MAX_TARGETS],
                depth: ptr::null(),
            },
            set: NO_SETS,
            indices: (ptr::null(), 0, false),
            blend_constants: [0.0; 4],
            stencil: [[0; 2]; 3],
            buffers: [(ptr::null(), 0); VERTEX_BINDINGS],
            viewport: None,
            scissor: None,
        }
    }
}

#[derive(Clone)]
pub(super) enum Work {
    /// A draw whose counts are read from a buffer when it runs.
    DrawIndirect {
        draw: Box<Work>,
        buffer: *const Buffer,
        offset: u64,
    },
    Clear {
        image: *const Image,
        level: u32,
        color: [f32; 4],
        area: Scissor,
    },
    ClearDepth {
        image: *const Image,
        depth: Option<f32>,
        stencil: Option<u8>,
        area: Scissor,
    },
    Draw {
        bound: Box<Bound>,
        count: u32,
        first: u32,
        instances: u32,
        first_instance: u32,
        /// The vertex added to each index, of an indexed draw.
        indexed: Option<i32>,
        push: Box<[u32; PUSH_BYTES / 4]>,
    },
    ImageToBuffer {
        image: *const Image,
        buffer: *const Buffer,
        region: vk::BufferImageCopy,
    },
    Copy {
        from: *const Buffer,
        to: *const Buffer,
        region: vk::BufferCopy,
    },
}

impl Work {
    /// Sets where a draw recorded in a secondary command buffer goes.
    fn draw_into(&mut self, attachments: Attachments) {
        match self {
            Work::Draw { bound, .. } => bound.attachments = attachments,
            Work::DrawIndirect { draw, .. } => draw.draw_into(attachments),
            _ => {}
        }
    }
}

/// All of any image.
pub(super) const WHOLE: Scissor = Scissor {
    x: 0,
    y: 0,
    width: !0,
    height: !0,
};

/* ---- images ---- */

fn format(format: u32) -> Option<Format> {
    match format {
        vk::FORMAT_R8G8B8A8_UNORM => Some(Format::Rgba8),
        vk::FORMAT_B8G8R8A8_UNORM => Some(Format::Bgra8),
        vk::FORMAT_R32G32B32A32_SFLOAT => Some(Format::Rgba32Float),
        vk::FORMAT_R16G16B16A16_SFLOAT => Some(Format::Rgba16Float),
        vk::FORMAT_R8G8B8A8_SRGB => Some(Format::Rgba8Srgb),
        vk::FORMAT_B8G8R8A8_SRGB => Some(Format::Bgra8Srgb),
        vk::FORMAT_R8G8_UNORM => Some(Format::Rg8),
        vk::FORMAT_R8_UNORM => Some(Format::R8),
        _ => None,
    }
}

pub(super) unsafe extern "system" fn create_image(
    _: DeviceHandle,
    info: *const vk::ImageCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let i = &*info;
    let (width, height) = (i.extent.width, i.extent.height);
    let plain = i.image_type == vk::IMAGE_TYPE_2D
        && i.extent.depth == 1
        && i.array_layers == 1
        && i.samples == 1
        && (1..=MAX_IMAGE).contains(&width)
        && (1..=MAX_IMAGE).contains(&height);
    let color = format(i.format);
    // as many levels as halving reaches; a depth buffer has one
    let most = match color {
        Some(_) => u32::BITS - width.max(height).leading_zeros(),
        None => 1,
    };
    let plain = plain && (1..=most).contains(&i.mip_levels);
    if !plain || (color.is_none() && !is_depth(i.format)) {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    // tiling is opaque to the application: every image is linear
    let (across, rows) = mip::total(width, height, i.mip_levels);
    let pitch = match color {
        Some(format) => (across * format.bytes()).next_multiple_of(64),
        None => {
            let texel = if i.format == vk::FORMAT_D16_UNORM {
                2
            } else {
                4
            };
            (width * texel).next_multiple_of(128)
        }
    };
    *out = handle(Image {
        format: color,
        depth_format: if color.is_none() { i.format } else { 0 },
        width,
        height,
        pitch,
        levels: i.mip_levels,
        rows,
        memory: ptr::null(),
        offset: 0,
    });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_image(_: DeviceHandle, image: u64, _: Allocator) {
    destroy::<Image>(image);
}

pub(super) unsafe extern "system" fn get_image_memory_requirements(
    _: DeviceHandle,
    image: u64,
    out: *mut vk::MemoryRequirements,
) {
    out.write(vk::MemoryRequirements {
        // the sampler may read past the last row: leave room for it
        size: {
            let i: &Image = object(image);
            (i.size() + 2 * u64::from(i.pitch)).next_multiple_of(PAGE_BYTES)
        },
        alignment: PAGE_BYTES,
        memory_type_bits: 1,
    });
}

pub(super) unsafe extern "system" fn bind_image_memory(
    _: DeviceHandle,
    image: u64,
    memory: u64,
    offset: u64,
) -> vk::Result {
    let i: &mut Image = object(image);
    i.memory = memory as *const Memory;
    i.offset = offset;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn get_image_subresource_layout(
    _: DeviceHandle,
    image: u64,
    subresource: *const [u32; 3],
    out: *mut vk::SubresourceLayout,
) {
    let whole: &Image = object(image);
    // aspect, level, layer
    let Some(i) = whole.level((*subresource)[1]) else {
        return;
    };
    out.write(vk::SubresourceLayout {
        offset: i.offset - whole.offset,
        size: i.size(),
        row_pitch: i.pitch.into(),
        array_pitch: i.size(),
        depth_pitch: i.size(),
    });
}

pub(super) unsafe extern "system" fn create_image_view(
    _: DeviceHandle,
    info: *const vk::ImageViewCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let image = (*info).image as *const Image;
    let same = match (*image).format {
        Some(of_image) => format((*info).format) == Some(of_image),
        None => (*info).format == (*image).depth_format,
    };
    if !same {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    // aspect, first level, levels, first layer, layers
    let [_, base_level, levels, ..] = (*info).subresource_range;
    let levels = match levels {
        // VK_REMAINING_MIP_LEVELS
        u32::MAX => (*image).levels.saturating_sub(base_level),
        n => n,
    };
    if levels == 0 || u64::from(base_level) + u64::from(levels) > (*image).levels.into() {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    *out = handle(View {
        image,
        base_level,
        levels,
    });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_image_view(_: DeviceHandle, view: u64, _: Allocator) {
    destroy::<View>(view);
}

/* ---- render passes ---- */

pub(super) unsafe extern "system" fn create_render_pass(
    _: DeviceHandle,
    info: *const vk::RenderPassCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let i = &*info;
    let attachments = slice(i.attachments, i.attachment_count);
    let is = |at: usize, wanted: fn(u32) -> bool| {
        attachments
            .get(at)
            .is_some_and(|a| a.samples == 1 && wanted(a.format))
    };
    let mut subpasses = Vec::new();
    for subpass in slice(i.subpasses, i.subpass_count) {
        let colors = slice(subpass.color_attachments, subpass.color_attachment_count);
        if !(1..=ir::MAX_TARGETS).contains(&colors.len())
            || subpass.input_attachment_count != 0
            || !subpass.resolve_attachments.is_null()
        {
            return vk::ERROR_FEATURE_NOT_PRESENT;
        }
        let depth = subpass.depth_stencil_attachment.as_ref();
        // VK_ATTACHMENT_UNUSED
        let depth = depth.map(|d| d.attachment).filter(|&d| d != !0);
        let mut color = [usize::MAX; ir::MAX_TARGETS];
        for (to, from) in color.iter_mut().zip(colors) {
            // VK_ATTACHMENT_UNUSED, but for the first, which sizes the draws
            if from.attachment != !0 {
                *to = from.attachment as usize;
            }
        }
        let depth = depth.map(|d| d as usize);
        let mut present = color
            .iter()
            .enumerate()
            .filter(|(n, at)| *n == 0 || **at != usize::MAX);
        if !present.all(|(_, &at)| is(at, |f| format(f).is_some()))
            || !depth.is_none_or(|d| is(d, is_depth))
        {
            return vk::ERROR_FEATURE_NOT_PRESENT;
        }
        subpasses.push((color, depth));
    }
    let clears = attachments
        .iter()
        .map(|a| {
            let clears = |op| op == vk::ATTACHMENT_LOAD_OP_CLEAR;
            (clears(a.load_op), clears(a.stencil_load_op))
        })
        .collect();
    *out = handle(RenderPass { subpasses, clears });
    vk::SUCCESS
}
pub(super) unsafe extern "system" fn destroy_render_pass(_: DeviceHandle, pass: u64, _: Allocator) {
    destroy::<RenderPass>(pass);
}

pub(super) unsafe extern "system" fn create_framebuffer(
    _: DeviceHandle,
    info: *const vk::FramebufferCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let i = &*info;
    let given = slice(i.attachments, i.attachment_count);
    let views: Vec<_> = given.iter().map(|&v| v as *const View).collect();
    // drawing goes into the first level only
    let deeper = |v: &*const View| v.as_ref().is_some_and(|v| v.base_level != 0);
    if views.iter().any(deeper) {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    *out = handle(Framebuffer { views });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_framebuffer(
    _: DeviceHandle,
    framebuffer: u64,
    _: Allocator,
) {
    destroy::<Framebuffer>(framebuffer);
}

/* ---- the pipeline ---- */

/// The hardware's format for a VkFormat of vertex data: every one Vulkan
/// requires.
pub(super) fn attribute_format(format: u32) -> Option<AttributeFormat> {
    // VkFormat, surface format, components, whether they are integers
    const FORMATS: [(u32, u32, u32, bool); 41] = [
        (9, 0x140, 1, false),
        (10, 0x141, 1, false),
        (13, 0x143, 1, true),
        (14, 0x142, 1, true),
        (16, 0x106, 2, false),
        (17, 0x107, 2, false),
        (20, 0x109, 2, true),
        (21, 0x108, 2, true),
        (37, 0x0C7, 4, false),
        (38, 0x0C9, 4, false),
        (41, 0x0CB, 4, true),
        (42, 0x0CA, 4, true),
        (44, 0x0C0, 4, false),
        (64, 0x0C2, 4, false),
        (70, 0x10A, 1, false),
        (71, 0x10B, 1, false),
        (74, 0x10D, 1, true),
        (75, 0x10C, 1, true),
        (76, 0x10E, 1, false),
        (77, 0x0CC, 2, false),
        (78, 0x0CD, 2, false),
        (81, 0x0CF, 2, true),
        (82, 0x0CE, 2, true),
        (83, 0x0D0, 2, false),
        (91, 0x080, 4, false),
        (92, 0x081, 4, false),
        (95, 0x083, 4, true),
        (96, 0x082, 4, true),
        (97, 0x084, 4, false),
        (98, 0x0D7, 1, true),
        (99, 0x0D6, 1, true),
        (100, 0x0D8, 1, false),
        (101, 0x087, 2, true),
        (102, 0x086, 2, true),
        (103, 0x085, 2, false),
        (104, 0x042, 3, true),
        (105, 0x041, 3, true),
        (106, 0x040, 3, false),
        (107, 0x002, 4, true),
        (108, 0x001, 4, true),
        (109, 0x000, 4, false),
    ];
    let &(_, code, components, integer) = FORMATS.iter().find(|f| f.0 == format)?;
    Some(AttributeFormat::new(code, components, integer))
}

fn viewport(v: &vk::Viewport) -> Viewport {
    Viewport {
        x: v.x,
        y: v.y,
        width: v.width,
        height: v.height,
        min_depth: v.min_depth,
        max_depth: v.max_depth,
    }
}

pub(super) fn scissor(r: &vk::Rect2D) -> Scissor {
    let x = r.x.max(0) as u32;
    let y = r.y.max(0) as u32;
    Scissor {
        x,
        y,
        width: r.width,
        height: r.height,
    }
}

fn blend_factor(factor: u32) -> Option<BlendFactor> {
    // in the order of VkBlendFactor; dual source blending is not offered
    const FACTORS: [BlendFactor; 15] = [
        BlendFactor::Zero,
        BlendFactor::One,
        BlendFactor::SrcColor,
        BlendFactor::InvSrcColor,
        BlendFactor::DstColor,
        BlendFactor::InvDstColor,
        BlendFactor::SrcAlpha,
        BlendFactor::InvSrcAlpha,
        BlendFactor::DstAlpha,
        BlendFactor::InvDstAlpha,
        BlendFactor::ConstColor,
        BlendFactor::InvConstColor,
        BlendFactor::ConstAlpha,
        BlendFactor::InvConstAlpha,
        BlendFactor::SrcAlphaSaturate,
    ];
    FACTORS.get(factor as usize).copied()
}

fn blend_op(op: u32) -> Option<BlendOp> {
    const OPS: [BlendOp; 5] = [
        BlendOp::Add,
        BlendOp::Subtract,
        BlendOp::ReverseSubtract,
        BlendOp::Min,
        BlendOp::Max,
    ];
    OPS.get(op as usize).copied()
}

/// The blending of the colour attachment.
fn blend(a: &vk::PipelineColorBlendAttachmentState) -> Option<Blend> {
    let part = |op: u32, src: u32, dst: u32| {
        let op = blend_op(op)?;
        // minimum and maximum ignore the factors; the hardware wants one
        Some(match op {
            BlendOp::Min | BlendOp::Max => (op, BlendFactor::One, BlendFactor::One),
            _ => (op, blend_factor(src)?, blend_factor(dst)?),
        })
    };
    let (color_op, src_color, dst_color) = part(a.color_op, a.src_color, a.dst_color)?;
    let (alpha_op, src_alpha, dst_alpha) = part(a.alpha_op, a.src_alpha, a.dst_alpha)?;
    Some(Blend {
        src_color,
        dst_color,
        color_op,
        src_alpha,
        dst_alpha,
        alpha_op,
    })
}

/// VkStencilOpState: fail, pass, depth fail, compare, compare mask, write mask,
/// reference.
fn face(s: &[u32; 7]) -> Face {
    let op = |op: u32| match op {
        1 => StencilOp::Zero,
        2 => StencilOp::Replace,
        3 => StencilOp::IncrementClamp,
        4 => StencilOp::DecrementClamp,
        5 => StencilOp::Invert,
        6 => StencilOp::Increment,
        7 => StencilOp::Decrement,
        _ => StencilOp::Keep,
    };
    Face {
        fail: op(s[0]),
        pass: op(s[1]),
        depth_fail: op(s[2]),
        compare: compare(s[3]),
        read_mask: s[4] as u8,
        write_mask: s[5] as u8,
        reference: s[6] as u8,
    }
}

/// A blend attachment's state, to compare it with another.
fn words(a: &vk::PipelineColorBlendAttachmentState) -> [u32; 8] {
    [
        a.blend_enable,
        a.src_color,
        a.dst_color,
        a.color_op,
        a.src_alpha,
        a.dst_alpha,
        a.alpha_op,
        a.color_write_mask,
    ]
}

fn compare(op: u32) -> Compare {
    // in the order of VkCompareOp
    const TESTS: [Compare; 8] = [
        Compare::Never,
        Compare::Less,
        Compare::Equal,
        Compare::LessEqual,
        Compare::Greater,
        Compare::NotEqual,
        Compare::GreaterEqual,
        Compare::Always,
    ];
    TESTS[op as usize % TESTS.len()]
}

/// The program of one stage of a graphics pipeline, checked to compile, and the
/// bindings it reads.
unsafe fn stage(
    stages: &[vk::PipelineShaderStageCreateInfo],
    bit: u32,
    wanted: Stage,
) -> Result<(Program, u64), String> {
    let info = stages
        .iter()
        .find(|s| s.stage == bit)
        .ok_or("a graphics pipeline needs vertex and fragment shaders")?;
    let shader: &Shader = object(info.module);
    let constants = specialization(info.specialization_info)?;
    let program = hsw::spirv::translate_specialized(&shader.words, &constants)?;
    if program.stage != wanted {
        return Err(format!("not a {wanted:?} shader"));
    }
    let mut uses = 0;
    for i in &program.inst {
        match i.op {
            Op::Write | Op::Atomic | Op::Cmpxchg => {
                return Err("graphics shaders cannot write buffers".into());
            }
            Op::Load if (i.imm as usize) < BINDINGS => uses |= 1 << i.imm,
            _ => {}
        }
    }
    if program.textures.iter().any(|&b| b as usize >= BINDINGS) {
        return Err("texture binding out of range".into());
    }
    // where the buffers are is only known at the draw
    let anywhere: Buffers = [codegen::Buffer {
        offset: 0,
        dwords: 1,
    }; ir::BUFFERS];
    codegen::compile(&program, &anywhere)
        .map_err(|e| format!("shader could not be compiled: {e:?}"))?;
    Ok((program, uses))
}
unsafe fn build_graphics(i: &vk::GraphicsPipelineCreateInfo) -> Result<GraphicsPipeline, String> {
    let stages = slice(i.stages, i.stage_count);
    if stages.len() != 2 {
        return Err("only vertex and fragment shaders".into());
    }
    let (vertex, vertex_uses) = stage(stages, vk::SHADER_STAGE_VERTEX_BIT, Stage::Vertex)?;
    let (pixel, pixel_uses) = stage(stages, vk::SHADER_STAGE_FRAGMENT_BIT, Stage::Fragment)?;
    let numbered = vertex
        .inst
        .iter()
        .any(|i| i.op == Op::Input && i.imm >= 4 * ir::SYSTEM_LOCATION);

    let assembly = i.input_assembly.as_ref().ok_or("no input assembly")?;
    let topology = match assembly.topology {
        vk::PRIMITIVE_TOPOLOGY_LINE_LIST => Topology::Lines,
        vk::PRIMITIVE_TOPOLOGY_LINE_STRIP => Topology::LineStrip,
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => Topology::Triangles,
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => Topology::Strip,
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => Topology::Fan,
        t => return Err(format!("unsupported topology {t}")),
    };
    let raster = i.rasterization.as_ref().ok_or("no rasterization state")?;
    if raster.rasterizer_discard_enable != 0
        // VK_POLYGON_MODE_FILL and LINE
        || raster.polygon_mode > 1
        || raster.depth_bias_enable != 0
        || raster.depth_clamp_enable != 0
    {
        return Err(
            "unsupported rasterization: not drawing points, discard, depth bias or clamp".into(),
        );
    }
    if let Some(samples) = i.multisample.as_ref()
        && samples.rasterization_samples != 1
    {
        return Err("multisampling is not supported".into());
    }
    // VkCullModeFlagBits: front, back
    let cull = [Cull::None, Cull::Front, Cull::Back, Cull::Both][raster.cull_mode as usize & 3];
    // VK_FRONT_FACE_COUNTER_CLOCKWISE
    let front_ccw = raster.front_face == 0;

    let (mut depth, mut stencil) = (None, None);
    if let Some(d) = i.depth_stencil.as_ref() {
        if d.depth_bounds_test_enable != 0 {
            return Err("depth bounds are not supported".into());
        }
        if d.stencil_test_enable != 0 {
            stencil = Some([face(&d.front), face(&d.back)]);
        }
        if d.depth_test_enable != 0 {
            depth = Some((compare(d.depth_compare_op), d.depth_write_enable != 0));
        }
    }

    let (mut blending, mut keep, mut constants) = (None, 0, [0.0; 4]);
    if let Some(state) = i.color_blend.as_ref() {
        if state.logic_op_enable != 0 {
            return Err("logic operations are not supported".into());
        }
        constants = state.blend_constants;
        let targets = slice(state.attachments, state.attachment_count);
        if targets.windows(2).any(|w| words(&w[0]) != words(&w[1])) {
            return Err("independent blend is not supported".into());
        }
        if let Some(a) = targets.first() {
            keep = !a.color_write_mask & 0xF;
            if a.blend_enable != 0 {
                blending = Some(blend(a).ok_or("unsupported blending")?);
            }
        }
    }
    let input = i.vertex_input.as_ref().ok_or("no vertex input")?;
    let mut strides = [0; VERTEX_BINDINGS];
    let mut per_instance = [false; VERTEX_BINDINGS];
    for b in slice(input.bindings, input.binding_count) {
        if b.binding as usize >= VERTEX_BINDINGS || b.stride > 2048 {
            return Err("unsupported vertex binding".into());
        }
        strides[b.binding as usize] = b.stride;
        per_instance[b.binding as usize] = b.input_rate != 0;
    }
    let described = slice(input.attributes, input.attribute_count);
    let mut attributes = Vec::new();
    for location in 0..codegen::user_inputs(&vertex) {
        // one the shader skips still takes its place, as zeros
        let read = vertex
            .inst
            .iter()
            .any(|i| i.op == Op::Input && i.imm / 4 == location);
        let a = match described.iter().find(|a| a.location == location) {
            Some(a) => a,
            None if !read && !described.is_empty() => &described[0],
            None => return Err("a vertex shader input has no attribute".into()),
        };
        if a.binding as usize >= VERTEX_BINDINGS || a.offset > 2047 {
            return Err("unsupported vertex attribute".into());
        }
        attributes.push(Attribute {
            binding: a.binding,
            offset: a.offset,
            format: attribute_format(a.format).ok_or("unsupported vertex format")?,
        });
    }

    let mut dynamic = [false; 6];
    if let Some(d) = i.dynamic.as_ref() {
        for &state in slice(d.states, d.state_count) {
            match state {
                vk::DYNAMIC_STATE_VIEWPORT => dynamic[0] = true,
                vk::DYNAMIC_STATE_SCISSOR => dynamic[1] = true,
                vk::DYNAMIC_STATE_BLEND_CONSTANTS => dynamic[2] = true,
                vk::DYNAMIC_STATE_STENCIL_COMPARE_MASK => dynamic[3] = true,
                vk::DYNAMIC_STATE_STENCIL_WRITE_MASK => dynamic[4] = true,
                vk::DYNAMIC_STATE_STENCIL_REFERENCE => dynamic[5] = true,
                // line width, depth bias and bounds, stencil: nothing uses them
                2 | 3 | 5..=8 => {}
                _ => return Err("unsupported dynamic state".into()),
            }
        }
    }
    let area = i.viewport.as_ref().ok_or("no viewport state")?;
    let fixed_viewport = match dynamic[0] {
        true => None,
        false => Some(viewport(area.viewports.as_ref().ok_or("no viewport")?)),
    };
    let fixed_scissor = match dynamic[1] {
        true => None,
        false => Some(scissor(area.scissors.as_ref().ok_or("no scissor")?)),
    };

    let locations = codegen::user_inputs(&pixel);
    Ok(GraphicsPipeline {
        vertex,
        pixel,
        sets: i.layout as usize,
        uses: vertex_uses | pixel_uses,
        kernels: Mutex::new(Vec::new()),
        locations,
        numbered,
        attributes,
        strides,
        topology,
        viewport: fixed_viewport,
        scissor: fixed_scissor,
        cull,
        front_ccw,
        wireframe: raster.polygon_mode == 1,
        blend: blending,
        keep,
        blend_constants: (!dynamic[2]).then_some(constants),
        stencil,
        dynamic_stencil: [dynamic[3], dynamic[4], dynamic[5]],
        depth,
        per_instance,
    })
}

pub(super) unsafe extern "system" fn create_graphics_pipelines(
    _: DeviceHandle,
    _: u64,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let mut result = vk::SUCCESS;
    for (n, info) in slice(infos, count).iter().enumerate() {
        // an internal error must not take the application down
        let built = std::panic::catch_unwind(|| build_graphics(info))
            .unwrap_or_else(|_| Err("internal compiler error".into()));
        *out.add(n) = match built {
            Ok(pipeline) => handle(Pipeline::Graphics(pipeline)),
            Err(error) => {
                eprintln!("hsw-umd: cannot build pipeline: {error}");
                result = vk::ERROR_INITIALIZATION_FAILED;
                0
            }
        };
    }
    result
}

/* ---- commands ---- */

/// The images of one subpass.
unsafe fn attachments_of(
    pass: &RenderPass,
    framebuffer: &Framebuffer,
    subpass: usize,
) -> Attachments {
    let image = |at: usize| {
        let view = framebuffer.views.get(at).and_then(|v| v.as_ref());
        view.map_or(ptr::null(), |v| v.image)
    };
    let used = pass.subpasses.get(subpass);
    Attachments {
        color: used.map_or([ptr::null(); ir::MAX_TARGETS], |s| s.0.map(image)),
        depth: used.and_then(|s| s.1).map_or(ptr::null(), image),
    }
}

pub(super) unsafe extern "system" fn cmd_begin_render_pass(
    commands: CommandsHandle,
    info: *const vk::RenderPassBeginInfo,
    _: u32,
) {
    let c = &mut (*commands).object;
    let i = &*info;
    let pass: &RenderPass = object(i.render_pass);
    let framebuffer: &Framebuffer = object(i.framebuffer);
    c.pass = (pass, framebuffer, 0);
    c.bound.attachments = attachments_of(pass, framebuffer, 0);
    let area = scissor(&i.render_area);
    // every clearing attachment is cleared now, whichever subpass uses it first
    let values = slice(i.clear_values, i.clear_value_count);
    for (at, value) in values.iter().enumerate() {
        let view = framebuffer.views.get(at).and_then(|v| v.as_ref());
        let (Some(view), Some(&(main, stencil))) = (view, pass.clears.get(at)) else {
            continue;
        };
        let image = view.image;
        if !main && !(stencil && (*image).format.is_none()) {
            continue;
        }
        let work = match (*image).format {
            Some(_) => Work::Clear {
                image,
                level: 0,
                color: value.map(f32::from_bits),
                area,
            },
            None => Work::ClearDepth {
                image,
                depth: main.then(|| f32::from_bits(value[0])),
                stencil: stencil.then_some(value[1] as u8),
                area,
            },
        };
        c.list.push(Command::Graphics(work));
    }
}

pub(super) unsafe extern "system" fn cmd_next_subpass(commands: CommandsHandle, _: u32) {
    let c = &mut (*commands).object;
    let (pass, framebuffer, subpass) = c.pass;
    let (Some(p), Some(f)) = (pass.as_ref(), framebuffer.as_ref()) else {
        c.status = vk::ERROR_FEATURE_NOT_PRESENT;
        return;
    };
    c.pass.2 = subpass + 1;
    c.bound.attachments = attachments_of(p, f, subpass + 1);
}

pub(super) unsafe extern "system" fn cmd_end_render_pass(commands: CommandsHandle) {
    let c = &mut (*commands).object;
    c.pass = (ptr::null(), ptr::null(), 0);
    c.bound.attachments = Attachments {
        color: [ptr::null(); ir::MAX_TARGETS],
        depth: ptr::null(),
    };
}

/// Secondary command buffers: their commands join the primary's, and their
/// draws go into its attachments.
pub(super) unsafe extern "system" fn cmd_execute_commands(
    commands: CommandsHandle,
    count: u32,
    secondaries: *const CommandsHandle,
) {
    let c = &mut (*commands).object;
    for &secondary in slice(secondaries, count) {
        let s = &(*secondary).object;
        if s.status != vk::SUCCESS {
            c.status = s.status;
        }
        for command in &s.list {
            let mut command = command.clone();
            if let Command::Graphics(work) = &mut command {
                work.draw_into(c.bound.attachments);
            }
            c.list.push(command);
        }
    }
}
pub(super) unsafe extern "system" fn cmd_bind_vertex_buffers(
    commands: CommandsHandle,
    first: u32,
    count: u32,
    buffers: *const u64,
    offsets: *const u64,
) {
    let c = &mut (*commands).object;
    for (n, (&buffer, &offset)) in slice(buffers, count)
        .iter()
        .zip(slice(offsets, count))
        .enumerate()
    {
        match c.bound.buffers.get_mut(first as usize + n) {
            Some(slot) => *slot = (buffer as *const Buffer, offset),
            None => c.status = vk::ERROR_FEATURE_NOT_PRESENT,
        }
    }
}

pub(super) unsafe extern "system" fn cmd_set_viewport(
    commands: CommandsHandle,
    first: u32,
    count: u32,
    viewports: *const vk::Viewport,
) {
    if first == 0 && count != 0 {
        (*commands).object.bound.viewport = Some(viewport(&*viewports));
    }
}

pub(super) unsafe extern "system" fn cmd_set_scissor(
    commands: CommandsHandle,
    first: u32,
    count: u32,
    scissors: *const vk::Rect2D,
) {
    if first == 0 && count != 0 {
        (*commands).object.bound.scissor = Some(scissor(&*scissors));
    }
}

pub(super) unsafe extern "system" fn cmd_bind_index_buffer(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    index_type: u32,
) {
    // VK_INDEX_TYPE_UINT32
    (*commands).object.bound.indices = (buffer as *const Buffer, offset, index_type == 1);
}

/// `faces`: front 1, back 2.
unsafe fn set_stencil(commands: CommandsHandle, what: usize, faces: u32, value: u32) {
    let bound = &mut (*commands).object.bound;
    for (face, stored) in bound.stencil[what].iter_mut().enumerate() {
        if faces >> face & 1 != 0 {
            *stored = value as u8;
        }
    }
}

pub(super) unsafe extern "system" fn cmd_set_stencil_compare_mask(
    commands: CommandsHandle,
    faces: u32,
    mask: u32,
) {
    set_stencil(commands, 0, faces, mask);
}

pub(super) unsafe extern "system" fn cmd_set_stencil_write_mask(
    commands: CommandsHandle,
    faces: u32,
    mask: u32,
) {
    set_stencil(commands, 1, faces, mask);
}

pub(super) unsafe extern "system" fn cmd_set_stencil_reference(
    commands: CommandsHandle,
    faces: u32,
    reference: u32,
) {
    set_stencil(commands, 2, faces, reference);
}

pub(super) unsafe extern "system" fn cmd_set_blend_constants(
    commands: CommandsHandle,
    constants: *const [f32; 4],
) {
    (*commands).object.bound.blend_constants = *constants;
}

unsafe fn record_draw(
    commands: CommandsHandle,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
    indexed: Option<i32>,
) {
    let c = &mut (*commands).object;
    if count == 0 || instances == 0 {
        return;
    }
    let target = !c.bound.attachments.color[0].is_null() || c.continues_pass;
    let bound = !c.bound.pipeline.is_null() && target;
    if !bound || (indexed.is_some() && c.bound.indices.0.is_null()) {
        c.status = vk::ERROR_FEATURE_NOT_PRESENT;
    } else {
        c.list.push(Command::Graphics(Work::Draw {
            bound: Box::new(c.bound),
            count,
            first,
            instances,
            first_instance,
            indexed,
            push: Box::new(c.push),
        }));
    }
}

pub(super) unsafe extern "system" fn cmd_draw(
    commands: CommandsHandle,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    record_draw(commands, count, instances, first, first_instance, None);
}

pub(super) unsafe extern "system" fn cmd_draw_indexed(
    commands: CommandsHandle,
    count: u32,
    instances: u32,
    first: u32,
    base_vertex: i32,
    first_instance: u32,
) {
    record_draw(
        commands,
        count,
        instances,
        first,
        first_instance,
        Some(base_vertex),
    );
}
/// Records `count` draws whose arguments are `stride` bytes apart.
unsafe fn record_indirect(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    count: u32,
    stride: u32,
    indexed: Option<i32>,
) {
    for n in 0..count {
        let before = (*commands).object.list.len();
        record_draw(commands, 1, 1, 0, 0, indexed);
        let c = &mut (*commands).object;
        if c.list.len() == before {
            return;
        }
        if let Some(Command::Graphics(draw)) = c.list.pop() {
            c.list.push(Command::Graphics(Work::DrawIndirect {
                draw: Box::new(draw),
                buffer: buffer as *const Buffer,
                offset: offset + u64::from(n) * u64::from(stride),
            }));
        }
    }
}

pub(super) unsafe extern "system" fn cmd_draw_indirect(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    count: u32,
    stride: u32,
) {
    record_indirect(commands, buffer, offset, count, stride, None);
}

pub(super) unsafe extern "system" fn cmd_draw_indexed_indirect(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    count: u32,
    stride: u32,
) {
    record_indirect(commands, buffer, offset, count, stride, Some(0));
}

pub(super) unsafe extern "system" fn cmd_copy_image_to_buffer(
    commands: CommandsHandle,
    image: u64,
    _: u32,
    buffer: u64,
    count: u32,
    regions: *const vk::BufferImageCopy,
) {
    let c = &mut (*commands).object;
    for &region in slice(regions, count) {
        c.list.push(Command::Graphics(Work::ImageToBuffer {
            image: image as *const Image,
            buffer: buffer as *const Buffer,
            region,
        }));
    }
}

pub(super) unsafe extern "system" fn cmd_copy_buffer(
    commands: CommandsHandle,
    from: u64,
    to: u64,
    count: u32,
    regions: *const vk::BufferCopy,
) {
    let c = &mut (*commands).object;
    for &region in slice(regions, count) {
        c.list.push(Command::Graphics(Work::Copy {
            from: from as *const Buffer,
            to: to as *const Buffer,
            region,
        }));
    }
}

/* ---- execution ---- */

/// The bytes of a buffer from `offset`, `length` of them, if it has them.
pub(super) unsafe fn bytes(buffer: *const Buffer, offset: u64, length: u64) -> Option<*mut u8> {
    let b = buffer.as_ref()?;
    let memory = b.memory.as_ref()?;
    let end = offset.checked_add(length)?;
    let inside = end <= b.size && b.offset.checked_add(end)? <= memory.size;
    inside.then(|| memory.bytes.as_ptr().add((b.offset + offset) as usize))
}

/// The colour a pixel of `format` holds. Missing channels read as 0, 0, 0, 1.
pub(super) unsafe fn decode(format: Format, pixel: *const u8) -> [f32; 4] {
    let mut bytes = [0u8; 16];
    ptr::copy_nonoverlapping(pixel, bytes.as_mut_ptr(), format.bytes() as usize);
    let unorm = |c: usize| f32::from(bytes[c]) / 255.0;
    match format {
        Format::Rgba32Float => {
            let words = bytes.as_chunks::<4>().0;
            [0, 1, 2, 3].map(|c| f32::from_le_bytes(words[c]))
        }
        Format::Rgba16Float => {
            let halves = bytes.as_chunks::<2>().0;
            [0, 1, 2, 3].map(|c| from_half(u16::from_le_bytes(halves[c])))
        }
        Format::Rgba8 => [0, 1, 2, 3].map(unorm),
        Format::Bgra8 => [2, 1, 0, 3].map(unorm),
        Format::Rgba8Srgb => [0, 1, 2, 3].map(|c| linear(c, unorm(c))),
        Format::Bgra8Srgb => [0, 1, 2, 3].map(|c| linear(c, unorm([2, 1, 0, 3][c]))),
        Format::Rg8 => [unorm(0), unorm(1), 0.0, 1.0],
        Format::R8 => [unorm(0), 0.0, 0.0, 1.0],
    }
}

/// A colour as a pixel of `format`; the bytes past the pixel's size are not used.
pub(super) fn pixel(format: Format, color: [f32; 4]) -> [u8; 16] {
    let mut out = [0; 16];
    let unorm = |c: f32| (c.clamp(0.0, 1.0) * 255.0).round() as u8;
    match format {
        Format::Rgba32Float => {
            for (to, c) in out.as_chunks_mut::<4>().0.iter_mut().zip(color) {
                *to = c.to_le_bytes();
            }
        }
        Format::Rgba16Float => {
            for (to, c) in out.as_chunks_mut::<2>().0.iter_mut().zip(color) {
                *to = half(c).to_le_bytes();
            }
        }
        Format::Rgba8 | Format::Rg8 | Format::R8 => {
            out[..4].copy_from_slice(&color.map(unorm));
        }
        Format::Bgra8 => {
            out[..4].copy_from_slice(&[2, 1, 0, 3].map(|c| unorm(color[c])));
        }
        Format::Rgba8Srgb => {
            out[..4].copy_from_slice(&[0, 1, 2, 3].map(|c| unorm(srgb(c, color[c]))));
        }
        Format::Bgra8Srgb => {
            out[..4].copy_from_slice(&[2, 1, 0, 3].map(|c| unorm(srgb(c, color[c]))));
        }
    }
    out
}

/// Channel `c` of a colour, as sRGB stores it: alpha stays linear.
fn srgb(c: usize, value: f32) -> f32 {
    let value = value.clamp(0.0, 1.0);
    if c == 3 {
        value
    } else if value <= 0.003_130_8 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

fn linear(c: usize, stored: f32) -> f32 {
    if c == 3 {
        stored
    } else if stored <= 0.040_45 {
        stored / 12.92
    } else {
        ((stored + 0.055) / 1.055).powf(2.4)
    }
}

fn from_half(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let (exponent, fraction) = (i32::from(bits >> 10 & 31), f32::from(bits & 0x3FF));
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        31 if fraction == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1024.0 + fraction) * 2f32.powi(exponent - 25),
    }
}

/// The nearest half float, ties to even.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    let magnitude = bits & 0x7FFF_FFFF;
    if magnitude > 0x7F80_0000 {
        return sign | 0x7E00;
    }
    if magnitude >= 0x477F_F000 {
        return sign | 0x7C00;
    }
    let exponent = magnitude >> 23;
    // the half's bits, shifted up by what rounding will drop
    let (kept, dropped) = if exponent >= 113 {
        (magnitude - (112 << 23), 13)
    } else {
        let fraction = magnitude & 0x007F_FFFF | 0x0080_0000;
        (fraction, (126 - exponent).min(31))
    };
    let tie = 1 << (dropped - 1);
    sign | ((kept + tie - 1 + (kept >> dropped & 1)) >> dropped) as u16
}

/// Runs one command. The GPU is idle between them: draws are waited for, and the
/// rest is done by the CPU.
/// Where the hardware takes a shader's constants from, and how many registers.
fn in_registers(program: &Program, buffers: &Buffers) -> Option<(u32, u32)> {
    let c = codegen::constants(program, buffers)?;
    let address = Pipeline3d::BUFFER_BASE + u64::from(buffers[c.slot].offset);
    Some((address as u32, c.registers))
}

pub(super) unsafe fn execute(gpu: &mut Gpu, work: &Work) -> Option<()> {
    match *work {
        Work::DrawIndirect {
            ref draw,
            buffer,
            offset,
        } => {
            let mut draw = (**draw).clone();
            let Work::Draw {
                count,
                instances,
                first,
                first_instance,
                ref mut indexed,
                ..
            } = draw
            else {
                return None;
            };
            let words = 4 + usize::from(indexed.is_some());
            let from = bytes(buffer, offset, 4 * words as u64)?;
            let word = |at: usize| from.cast::<u32>().add(at).read_unaligned();
            let read = [word(0), word(1), word(2), word(3)];
            let last = match indexed {
                Some(base_vertex) => {
                    *base_vertex = read[3] as i32;
                    word(4)
                }
                None => read[3],
            };
            let _ = (count, instances, first, first_instance);
            if let Work::Draw {
                count,
                instances,
                first,
                first_instance,
                ..
            } = &mut draw
            {
                (*count, *instances, *first, *first_instance) = (read[0], read[1], read[2], last);
            }
            if read[0] != 0 && read[1] != 0 {
                execute(gpu, &draw)?;
            }
        }
        Work::Clear {
            image,
            level,
            color,
            area,
        } => {
            let image = image.as_ref()?.level(level)?;
            let pixels = image.pixels()?;
            let format = image.format?;
            let size = format.bytes() as usize;
            let value = pixel(format, color);
            let right = area.x.saturating_add(area.width).min(image.width);
            // a row made once: a copy per pixel costs more than the draw
            let row = value[..size].repeat(right.saturating_sub(area.x) as usize);
            for y in area.y..area.y.saturating_add(area.height).min(image.height) {
                let at = y as usize * image.pitch as usize + area.x as usize * size;
                ptr::copy_nonoverlapping(row.as_ptr(), pixels.add(at), row.len());
            }
        }
        Work::ClearDepth {
            image,
            depth,
            stencil,
            area,
        } => {
            let image = image.as_ref()?;
            let pixels = image.pixels()?;
            // every word gets the same value, so the tiling does not matter;
            // a part of the image would need it
            let whole = area.x == 0
                && area.y == 0
                && area.width >= image.width
                && area.height >= image.height;
            if image.format.is_some() || !whole {
                eprintln!("hsw-umd: a depth buffer can only be cleared whole");
                return None;
            }
            if let Some(depth) = depth {
                let words = match image.depth_kind() {
                    DepthFormat::D32Float => depth.to_bits(),
                    DepthFormat::D16Unorm => {
                        let d = u32::from((depth.clamp(0.0, 1.0) * 65535.0).round() as u16);
                        d << 16 | d
                    }
                };
                for at in (0..image.main_size() as usize).step_by(4) {
                    pixels.add(at).cast::<u32>().write_unaligned(words);
                }
            }
            if let Some(stencil) = stencil {
                let from = pixels.add(image.main_size() as usize);
                ptr::write_bytes(from, stencil, image.stencil_size() as usize);
            }
        }
        Work::Draw {
            ref bound,
            count,
            first,
            instances,
            first_instance,
            indexed,
            ref push,
        } => {
            let pipeline = bound.pipeline.as_ref()?;
            let base = Pipeline3d::BUFFER_BASE;
            let mut buffers: Buffers = [codegen::Buffer::default(); ir::BUFFERS];
            for (slot, buffer) in buffers.iter_mut().enumerate().take(BINDINGS) {
                if pipeline.uses >> slot & 1 != 0 {
                    *buffer = resolve(&bound_at(&bound.set, pipeline.sets, slot)?, base)?;
                }
            }
            gpu.push_for_draw(push)
                .map_err(|e| eprintln!("hsw-umd: {e}"))
                .ok()?;
            buffers[ir::PUSH_BUFFER] = codegen::Buffer {
                offset: (gpu.push.address() - base) as u32,
                dwords: (PUSH_BYTES / 4) as u32,
            };
            // a poisoned cache only holds finished entries
            let mut kernels = pipeline
                .kernels
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let at = match kernels.iter().position(|(places, ..)| *places == buffers) {
                Some(at) => at,
                None => {
                    let compile = |p: &Program| {
                        codegen::compile(p, &buffers)
                            .map_err(|e| eprintln!("hsw-umd: shader did not compile: {e:?}"))
                            .ok()
                    };
                    let both = (
                        buffers,
                        compile(&pipeline.vertex)?,
                        compile(&pipeline.pixel)?,
                    );
                    if kernels.len() == KERNELS {
                        kernels.remove(0);
                    }
                    kernels.push(both);
                    kernels.len() - 1
                }
            };
            let (_, vertex, pixel) = &kernels[at];
            let image = bound.attachments.color[0].as_ref()?;
            let mut more_targets = [None; ir::MAX_TARGETS - 1];
            for (to, &from) in more_targets.iter_mut().zip(&bound.attachments.color[1..]) {
                if let Some(from) = from.as_ref() {
                    *to = Some(from.target()?);
                }
            }
            let mut textures = Vec::new();
            for &binding in &pipeline.pixel.textures {
                let at = bound_at(&bound.set, pipeline.sets, binding as usize)?;
                textures.push(sampler::sampled(at.view, at.sampler)?);
            }
            // the bindings the pipeline reads, numbered from 0
            let mut bindings = Vec::new();
            let mut numbers = [None; VERTEX_BINDINGS];
            let mut attributes = pipeline.attributes.clone();
            for a in &mut attributes {
                let number = a.binding as usize;
                if numbers[number].is_none() {
                    let (buffer, offset) = bound.buffers[number];
                    let length = buffer.as_ref()?.size.checked_sub(offset)?;
                    let at = bytes(buffer, offset, length)?;
                    let memory = buffer.as_ref()?.memory.as_ref()?;
                    let into = at.offset_from(memory.bytes.as_ptr()) as u64;
                    numbers[number] = Some(bindings.len() as u32);
                    bindings.push(VertexBinding {
                        address: (memory.bytes.address() + into) as u32,
                        bytes: u32::try_from(length).ok().filter(|&n| n > 0)?,
                        stride: pipeline.strides[number],
                        instance_rate: u32::from(pipeline.per_instance[number]),
                    });
                }
                a.binding = numbers[number]?;
            }
            let buffer = bound.attachments.depth.as_ref();
            let stencil = match (pipeline.stencil, buffer) {
                (Some(mut faces), Some(z)) if z.stencil_pitch().is_some() => {
                    // what commands set instead of the pipeline
                    let [compare, write, reference] = pipeline.dynamic_stencil;
                    for (side, face) in faces.iter_mut().enumerate() {
                        if compare {
                            face.read_mask = bound.stencil[0][side];
                        }
                        if write {
                            face.write_mask = bound.stencil[1][side];
                        }
                        if reference {
                            face.reference = bound.stencil[2][side];
                        }
                    }
                    Some(Stencil {
                        address: z.address()? + z.main_size() as u32,
                        pitch: z.stencil_pitch()?,
                        front: faces[0],
                        back: faces[1],
                    })
                }
                _ => None,
            };
            // a stencil test alone still needs the depth buffer bound
            let test = pipeline.depth.or(stencil.map(|_| (Compare::Always, false)));
            let depth = match (test, buffer) {
                (Some((compare, write)), Some(z)) => Some(Depth {
                    format: z.depth_kind(),
                    address: z.address()?,
                    pitch: z.pitch,
                    compare,
                    write,
                }),
                _ => None,
            };
            let draw = Draw {
                target: image.target()?,
                more_targets,
                bindings: &bindings,
                attributes: &attributes,
                vertex,
                pixel,
                constants: in_registers(&pipeline.vertex, &buffers),
                pixel_constants: in_registers(&pipeline.pixel, &buffers),
                textures: &textures,
                kills: pipeline.pixel.inst.iter().any(|i| i.op == Op::Discard),
                locations: pipeline.locations,
                flat: pipeline.pixel.flat,
                viewport: pipeline.viewport.or(bound.viewport)?,
                scissor: pipeline.scissor.or(bound.scissor)?,
                topology: pipeline.topology,
                count,
                first,
                instances,
                first_instance,
                indices: match indexed {
                    Some(base_vertex) => {
                        let (buffer, offset, wide) = bound.indices;
                        let length = buffer.as_ref()?.size.checked_sub(offset)?;
                        let size = if wide { 4 } else { 2 };
                        // the indices read must be in the buffer
                        if (u64::from(first) + u64::from(count)) * size > length {
                            return None;
                        }
                        let at = bytes(buffer, offset, length)?;
                        let memory = buffer.as_ref()?.memory.as_ref()?;
                        let into = at.offset_from(memory.bytes.as_ptr()) as u64;
                        Some(Indices {
                            address: (memory.bytes.address() + into) as u32,
                            bytes: u32::try_from(length).ok()?,
                            wide,
                            base_vertex,
                        })
                    }
                    None => None,
                },
                numbered: pipeline.numbered,
                state: State {
                    cull: pipeline.cull,
                    front_ccw: pipeline.front_ccw,
                    wireframe: pipeline.wireframe,
                    blend: pipeline.blend,
                    keep: pipeline.keep,
                    blend_constants: pipeline.blend_constants.unwrap_or(bound.blend_constants),
                    depth,
                    stencil,
                },
            };
            gpu.draw(&draw)
                .map_err(|e| eprintln!("hsw-umd: {e}"))
                .ok()?;
        }
        Work::ImageToBuffer {
            image,
            buffer,
            ref region,
        } => {
            let image = image.as_ref()?.level(region.subresource[1])?;
            let pixels = image.pixels()?;
            let size = u64::from(image.format?.bytes());
            let (x, y) = (
                u32::try_from(region.offset.x).ok()?,
                u32::try_from(region.offset.y).ok()?,
            );
            let (w, h) = (region.extent.width, region.extent.height);
            if x.checked_add(w)? > image.width || y.checked_add(h)? > image.height {
                return None;
            }
            let row = match region.row_length {
                0 => w,
                n => n,
            };
            for line in 0..h {
                let at = region.buffer_offset + u64::from(line) * u64::from(row) * size;
                let to = bytes(buffer, at, u64::from(w) * size)?;
                let from = u64::from(y + line) * u64::from(image.pitch) + u64::from(x) * size;
                ptr::copy(pixels.add(from as usize), to, w as usize * size as usize);
            }
        }
        Work::Copy {
            from,
            to,
            ref region,
        } => {
            let source = bytes(from, region.src_offset, region.size)?;
            let target = bytes(to, region.dst_offset, region.size)?;
            ptr::copy(source, target, region.size as usize);
        }
    }
    Some(())
}

#[cfg(test)]
mod format_tests {
    use super::*;

    #[test]
    fn halves_go_there_and_back() {
        for bits in 0..=u16::MAX {
            let value = from_half(bits);
            if !value.is_nan() {
                assert_eq!(half(value), bits, "{value}");
            }
        }
        assert_eq!(half(65520.0), 0x7C00);
        assert_eq!(half(1.0 + 1.0 / 2048.0), 0x3C00);
    }
}
