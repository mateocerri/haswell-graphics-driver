//! Images, render passes and the graphics pipeline.
//!
//! One colour attachment in a linear image with an optional D32 depth buffer,
//! vertex and fragment shaders that may read buffers, and triangles. Stencil,
//! sampling and writes from graphics shaders are not there yet, and asking for
//! them fails.

use hsw::gen75::render::{
    Attribute, AttributeFormat, Blend, BlendFactor, BlendOp, Compare, Cull, Depth, Draw, Format,
    Indices, Scissor, State, Target, Topology, VertexBinding, Viewport,
};

use super::*;

/// Vertex buffer binding numbers.
pub(super) const VERTEX_BINDINGS: usize = 6;

/// The colour format, or none for a D32 depth buffer, which the GPU tiles.
pub(super) struct Image {
    format: Option<Format>,
    width: u32,
    height: u32,
    pitch: u32,
    memory: *const Memory,
    offset: u64,
}

impl Image {
    fn size(&self) -> u64 {
        // a tiled buffer holds whole tiles of 32 rows
        let rows = match self.format {
            Some(_) => self.height,
            None => self.height.next_multiple_of(32),
        };
        u64::from(self.pitch) * u64::from(rows)
    }

    /// Where its first pixel is, for the CPU; nothing if it has no memory or
    /// does not fit in it.
    unsafe fn pixels(&self) -> Option<*mut u8> {
        let memory = self.memory.as_ref()?;
        (self.offset.checked_add(self.size())? <= memory.size)
            .then(|| memory.bytes.as_ptr().add(self.offset as usize))
    }

    unsafe fn address(&self) -> Option<u32> {
        self.pixels()?;
        Some((self.memory.as_ref()?.bytes.address() + self.offset) as u32)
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
    image: *const Image,
}

/// Where the attachments are among the framebuffer's, and which are cleared.
pub(super) struct RenderPass {
    color: usize,
    depth: Option<usize>,
    clears: [bool; 2],
}

pub(super) struct Framebuffer {
    views: [*const View; 2],
}

/// The images a render pass draws into.
#[derive(Clone, Copy)]
pub(super) struct Attachments {
    color: *const Image,
    depth: *const Image,
}

/// The vertex and pixel kernels for buffers at the places given.
type Kernels = (Buffers, Vec<u32>, Vec<u32>);

pub(super) struct GraphicsPipeline {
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
    blend: Option<Blend>,
    keep: u32,
    /// Absent if set by commands.
    blend_constants: Option<[f32; 4]>,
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
    pub set: *const Set,
    /// The index buffer, its offset, and whether it holds 32-bit indices.
    indices: (*const Buffer, u64, bool),
    blend_constants: [f32; 4],
    buffers: [(*const Buffer, u64); VERTEX_BINDINGS],
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
}

impl Default for Bound {
    fn default() -> Bound {
        Bound {
            pipeline: ptr::null(),
            attachments: Attachments {
                color: ptr::null(),
                depth: ptr::null(),
            },
            set: ptr::null(),
            indices: (ptr::null(), 0, false),
            blend_constants: [0.0; 4],
            buffers: [(ptr::null(), 0); VERTEX_BINDINGS],
            viewport: None,
            scissor: None,
        }
    }
}

pub(super) enum Work {
    Clear {
        image: *const Image,
        color: [f32; 4],
        area: Scissor,
    },
    ClearDepth {
        image: *const Image,
        depth: f32,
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

/* ---- images ---- */

fn format(format: u32) -> Option<Format> {
    match format {
        vk::FORMAT_R8G8B8A8_UNORM => Some(Format::Rgba8),
        vk::FORMAT_B8G8R8A8_UNORM => Some(Format::Bgra8),
        vk::FORMAT_R32G32B32A32_SFLOAT => Some(Format::Rgba32Float),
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
        && i.mip_levels == 1
        && i.array_layers == 1
        && i.samples == 1
        && (1..=MAX_IMAGE).contains(&width)
        && (1..=MAX_IMAGE).contains(&height);
    let color = format(i.format);
    if !plain || (color.is_none() && i.format != vk::FORMAT_D32_SFLOAT) {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    // tiling is opaque to the application: every image is linear
    let pitch = match color {
        Some(format) => (width * format.bytes()).next_multiple_of(64),
        None => (width * 4).next_multiple_of(128),
    };
    *out = handle(Image {
        format: color,
        width,
        height,
        pitch,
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
        size: object::<Image>(image).size().next_multiple_of(PAGE_BYTES),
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
    _: *const c_void,
    out: *mut vk::SubresourceLayout,
) {
    let i: &Image = object(image);
    out.write(vk::SubresourceLayout {
        offset: 0,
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
        None => (*info).format == vk::FORMAT_D32_SFLOAT,
    };
    if !same {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    *out = handle(View { image });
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
    let subpasses = slice(i.subpasses, i.subpass_count);
    let [subpass] = subpasses else {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    };
    let colors = slice(subpass.color_attachments, subpass.color_attachment_count);
    let depth = subpass.depth_stencil_attachment.as_ref();
    // VK_ATTACHMENT_UNUSED
    let depth = depth
        .map(|d| d.attachment as usize)
        .filter(|&d| d != !0u32 as usize);
    if colors.len() != 1
        || subpass.input_attachment_count != 0
        || !subpass.resolve_attachments.is_null()
        || attachments.len() != 1 + usize::from(depth.is_some())
    {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    let color = colors[0].attachment as usize;
    let is_color = attachments
        .get(color)
        .is_some_and(|a| a.samples == 1 && format(a.format).is_some());
    let is_depth = depth.is_none_or(|d| {
        attachments
            .get(d)
            .is_some_and(|a| a.samples == 1 && a.format == vk::FORMAT_D32_SFLOAT)
    });
    if !is_color || !is_depth {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    let mut clears = [false; 2];
    for (clear, a) in clears.iter_mut().zip(attachments) {
        *clear = a.load_op == vk::ATTACHMENT_LOAD_OP_CLEAR;
    }
    *out = handle(RenderPass {
        color,
        depth,
        clears,
    });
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
    let mut views = [ptr::null(); 2];
    if given.len() > views.len() {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    for (view, &from) in views.iter_mut().zip(given) {
        *view = from as *const View;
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

fn attribute_format(format: u32) -> Option<AttributeFormat> {
    match format {
        vk::FORMAT_R32_SFLOAT => Some(AttributeFormat::Float1),
        vk::FORMAT_R32G32_SFLOAT => Some(AttributeFormat::Float2),
        vk::FORMAT_R32G32B32_SFLOAT => Some(AttributeFormat::Float3),
        vk::FORMAT_R32G32B32A32_SFLOAT => Some(AttributeFormat::Float4),
        vk::FORMAT_R8G8B8A8_UNORM => Some(AttributeFormat::Unorm8x4),
        _ => None,
    }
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

fn scissor(r: &vk::Rect2D) -> Scissor {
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
    // the program's own locations; the one after them carries no attribute
    let inputs = |p: &Program| {
        let used = p.inst.iter().filter(|i| i.op == Op::Input);
        let own = used.map(|i| i.imm / 4 + 1);
        own.filter(|&n| n <= ir::MAX_LOCATIONS).max().unwrap_or(0)
    };
    let numbered = vertex
        .inst
        .iter()
        .any(|i| i.op == Op::Input && i.imm >= 4 * ir::SYSTEM_LOCATION);

    let assembly = i.input_assembly.as_ref().ok_or("no input assembly")?;
    let topology = match assembly.topology {
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST => Topology::Triangles,
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP => Topology::Strip,
        vk::PRIMITIVE_TOPOLOGY_TRIANGLE_FAN => Topology::Fan,
        t => return Err(format!("unsupported topology {t}")),
    };
    let raster = i.rasterization.as_ref().ok_or("no rasterization state")?;
    if raster.rasterizer_discard_enable != 0
        || raster.polygon_mode != 0
        || raster.depth_bias_enable != 0
        || raster.depth_clamp_enable != 0
    {
        return Err("unsupported rasterization: only filled triangles".into());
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

    let mut depth = None;
    if let Some(d) = i.depth_stencil.as_ref() {
        if d.stencil_test_enable != 0 || d.depth_bounds_test_enable != 0 {
            return Err("stencil and depth bounds are not supported".into());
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
        if let Some(a) = slice(state.attachments, state.attachment_count).first() {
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
    for location in 0..inputs(&vertex) {
        let a = described
            .iter()
            .find(|a| a.location == location)
            .ok_or("a vertex shader input has no attribute")?;
        if a.binding as usize >= VERTEX_BINDINGS || a.offset > 2047 {
            return Err("unsupported vertex attribute".into());
        }
        attributes.push(Attribute {
            binding: a.binding,
            offset: a.offset,
            format: attribute_format(a.format).ok_or("unsupported vertex format")?,
        });
    }

    let mut dynamic = [false; 3];
    if let Some(d) = i.dynamic.as_ref() {
        for &state in slice(d.states, d.state_count) {
            match state {
                vk::DYNAMIC_STATE_VIEWPORT => dynamic[0] = true,
                vk::DYNAMIC_STATE_SCISSOR => dynamic[1] = true,
                vk::DYNAMIC_STATE_BLEND_CONSTANTS => dynamic[2] = true,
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

    let locations = inputs(&pixel);
    Ok(GraphicsPipeline {
        vertex,
        pixel,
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
        blend: blending,
        keep,
        blend_constants: (!dynamic[2]).then_some(constants),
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

pub(super) unsafe extern "system" fn cmd_begin_render_pass(
    commands: CommandsHandle,
    info: *const vk::RenderPassBeginInfo,
    _: u32,
) {
    let c = &mut (*commands).object;
    let i = &*info;
    let pass: &RenderPass = object(i.render_pass);
    let framebuffer: &Framebuffer = object(i.framebuffer);
    let image = |at: usize| {
        let view = framebuffer.views.get(at).and_then(|v| v.as_ref());
        view.map_or(ptr::null(), |v| v.image)
    };
    c.bound.attachments = Attachments {
        color: image(pass.color),
        depth: pass.depth.map_or(ptr::null(), image),
    };
    let values = slice(i.clear_values, i.clear_value_count);
    let area = scissor(&i.render_area);
    let cleared = |at: usize| pass.clears[at].then(|| values.get(at)).flatten();
    if let Some(value) = cleared(pass.color) {
        c.list.push(Command::Graphics(Work::Clear {
            image: c.bound.attachments.color,
            color: value.map(f32::from_bits),
            area,
        }));
    }
    if let Some(value) = pass.depth.and_then(cleared) {
        c.list.push(Command::Graphics(Work::ClearDepth {
            image: c.bound.attachments.depth,
            depth: f32::from_bits(value[0]),
            area,
        }));
    }
}

pub(super) unsafe extern "system" fn cmd_end_render_pass(commands: CommandsHandle) {
    (*commands).object.bound.attachments.color = ptr::null();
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
    let bound = !c.bound.pipeline.is_null() && !c.bound.attachments.color.is_null();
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
unsafe fn bytes(buffer: *const Buffer, offset: u64, length: u64) -> Option<*mut u8> {
    let b = buffer.as_ref()?;
    let memory = b.memory.as_ref()?;
    let end = offset.checked_add(length)?;
    let inside = end <= b.size && b.offset.checked_add(end)? <= memory.size;
    inside.then(|| memory.bytes.as_ptr().add((b.offset + offset) as usize))
}

/// A colour as a pixel of `format`.
fn pixel(format: Format, color: [f32; 4]) -> [u8; 16] {
    let mut out = [0; 16];
    if format == Format::Rgba32Float {
        for (to, c) in out.as_chunks_mut::<4>().0.iter_mut().zip(color) {
            *to = c.to_le_bytes();
        }
        return out;
    }
    let mut byte = color.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
    if format == Format::Bgra8 {
        byte.swap(0, 2);
    }
    out[..4].copy_from_slice(&byte);
    out
}

/// Runs one command. The GPU is idle between them: draws are waited for, and the
/// rest is done by the CPU.
pub(super) unsafe fn execute(gpu: &mut Gpu, work: &Work) -> Option<()> {
    match *work {
        Work::Clear { image, color, area } => {
            let image = image.as_ref()?;
            let pixels = image.pixels()?;
            let format = image.format?;
            let size = format.bytes() as usize;
            let value = pixel(format, color);
            for y in area.y..area.y.saturating_add(area.height).min(image.height) {
                for x in area.x..area.x.saturating_add(area.width).min(image.width) {
                    let at = y as usize * image.pitch as usize + x as usize * size;
                    ptr::copy_nonoverlapping(value.as_ptr(), pixels.add(at), size);
                }
            }
        }
        Work::ClearDepth { image, depth, area } => {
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
            for at in (0..image.size() as usize).step_by(4) {
                pixels.add(at).cast::<f32>().write_unaligned(depth);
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
                    *buffer = resolve(&bound.set.as_ref()?.bindings[slot], base)?;
                }
            }
            gpu.push.write(0, &push[..]);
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
            let image = bound.attachments.color.as_ref()?;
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
            let draw = Draw {
                target: image.target()?,
                bindings: &bindings,
                attributes: &attributes,
                vertex,
                pixel,
                locations: pipeline.locations,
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
                    blend: pipeline.blend,
                    keep: pipeline.keep,
                    blend_constants: pipeline.blend_constants.unwrap_or(bound.blend_constants),
                    depth: match (pipeline.depth, bound.attachments.depth.as_ref()) {
                        (Some((compare, write)), Some(z)) => Some(Depth {
                            address: z.address()?,
                            pitch: z.pitch,
                            compare,
                            write,
                        }),
                        _ => None,
                    },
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
            let image = image.as_ref()?;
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
