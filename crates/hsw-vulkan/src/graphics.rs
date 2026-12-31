//! Images, render passes and the graphics pipeline.
//!
//! One colour attachment in a linear image, vertex and fragment shaders, and
//! triangles. Depth, blending, culling, sampling, indices and buffers in
//! graphics shaders are not there yet, and asking for them fails.

use hsw::gen75::render::{
    Attribute, AttributeFormat, Draw, Format, Scissor, Target, Topology, VertexBinding, Viewport,
};

use super::*;

/// Vertex buffer binding numbers.
pub(super) const VERTEX_BINDINGS: usize = 6;

pub(super) struct Image {
    format: Format,
    width: u32,
    height: u32,
    pitch: u32,
    memory: *const Memory,
    offset: u64,
}

impl Image {
    fn size(&self) -> u64 {
        u64::from(self.pitch) * u64::from(self.height)
    }

    /// Where its first pixel is, for the CPU; nothing if it has no memory or
    /// does not fit in it.
    unsafe fn pixels(&self) -> Option<*mut u8> {
        let memory = self.memory.as_ref()?;
        (self.offset.checked_add(self.size())? <= memory.size)
            .then(|| memory.bytes.as_ptr().add(self.offset as usize))
    }

    unsafe fn target(&self) -> Option<Target> {
        self.pixels()?;
        Some(Target {
            address: (self.memory.as_ref()?.bytes.address() + self.offset) as u32,
            width: self.width,
            height: self.height,
            pitch: self.pitch,
            format: self.format,
        })
    }
}

pub(super) struct View {
    image: *const Image,
}

pub(super) struct RenderPass {
    clears: bool,
}

pub(super) struct Framebuffer {
    view: *const View,
}

pub(super) struct GraphicsPipeline {
    vertex: Vec<u32>,
    pixel: Vec<u32>,
    locations: u32,
    /// By location: the binding's number, and where in a vertex.
    attributes: Vec<Attribute>,
    strides: [u32; VERTEX_BINDINGS],
    topology: Topology,
    /// Absent if set by commands.
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
}

/// What a command buffer has bound for drawing.
#[derive(Clone, Copy)]
pub(super) struct Bound {
    pub pipeline: *const GraphicsPipeline,
    pub framebuffer: *const Framebuffer,
    buffers: [(*const Buffer, u64); VERTEX_BINDINGS],
    viewport: Option<Viewport>,
    scissor: Option<Scissor>,
}

impl Default for Bound {
    fn default() -> Bound {
        Bound {
            pipeline: ptr::null(),
            framebuffer: ptr::null(),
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
    Draw {
        bound: Bound,
        count: u32,
        first: u32,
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
    let Some(format) = format(i.format).filter(|_| plain) else {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    };
    // tiling is opaque to the application: every image is linear
    *out = handle(Image {
        format,
        width,
        height,
        pitch: (width * format.bytes()).next_multiple_of(64),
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
    if format((*info).format) != Some((*image).format) {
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
    let ([attachment], [subpass]) = (attachments, subpasses) else {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    };
    let colors = slice(subpass.color_attachments, subpass.color_attachment_count);
    if colors.len() != 1
        || colors[0].attachment != 0
        || subpass.input_attachment_count != 0
        || !subpass.depth_stencil_attachment.is_null()
        || !subpass.resolve_attachments.is_null()
        || attachment.samples != 1
        || format(attachment.format).is_none()
    {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    *out = handle(RenderPass {
        clears: attachment.load_op == vk::ATTACHMENT_LOAD_OP_CLEAR,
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
    let &[view] = slice(i.attachments, i.attachment_count) else {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    };
    *out = handle(Framebuffer {
        view: view as *const View,
    });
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

/// The kernel of one stage of a graphics pipeline, and its program.
unsafe fn stage(
    stages: &[vk::PipelineShaderStageCreateInfo],
    bit: u32,
    wanted: Stage,
) -> Result<(Program, Vec<u32>), String> {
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
    let none: Buffers = [codegen::Buffer::default(); ir::BUFFERS];
    let kernel = codegen::compile(&program, &none).map_err(|e| {
        format!("shader could not be compiled (buffers are not supported here): {e:?}")
    })?;
    Ok((program, kernel))
}

unsafe fn build_graphics(i: &vk::GraphicsPipelineCreateInfo) -> Result<GraphicsPipeline, String> {
    let stages = slice(i.stages, i.stage_count);
    if stages.len() != 2 {
        return Err("only vertex and fragment shaders".into());
    }
    let (vertex_program, vertex) = stage(stages, vk::SHADER_STAGE_VERTEX_BIT, Stage::Vertex)?;
    let (pixel_program, pixel) = stage(stages, vk::SHADER_STAGE_FRAGMENT_BIT, Stage::Fragment)?;
    let inputs = |p: &Program| {
        let used = p.inst.iter().filter(|i| i.op == Op::Input);
        used.map(|i| i.imm / 4 + 1).max().unwrap_or(0)
    };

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
        || raster.cull_mode != 0
        || raster.depth_bias_enable != 0
        || raster.depth_clamp_enable != 0
    {
        return Err("unsupported rasterization: only filled triangles, no culling".into());
    }
    if let Some(samples) = i.multisample.as_ref()
        && samples.rasterization_samples != 1
    {
        return Err("multisampling is not supported".into());
    }
    if let Some(depth) = i.depth_stencil.as_ref()
        && (depth.depth_test_enable != 0 || depth.stencil_test_enable != 0)
    {
        return Err("depth and stencil are not supported".into());
    }
    if let Some(blend) = i.color_blend.as_ref() {
        let targets = slice(blend.attachments, blend.attachment_count);
        if blend.logic_op_enable != 0
            || targets
                .iter()
                .any(|a| a.blend_enable != 0 || a.color_write_mask != 0xF)
        {
            return Err("blending and write masks are not supported".into());
        }
    }

    let input = i.vertex_input.as_ref().ok_or("no vertex input")?;
    let mut strides = [0; VERTEX_BINDINGS];
    for b in slice(input.bindings, input.binding_count) {
        if b.input_rate != 0 || b.binding as usize >= VERTEX_BINDINGS || b.stride > 2048 {
            return Err("unsupported vertex binding".into());
        }
        strides[b.binding as usize] = b.stride;
    }
    let described = slice(input.attributes, input.attribute_count);
    let mut attributes = Vec::new();
    for location in 0..inputs(&vertex_program) {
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

    let mut dynamic = [false; 2];
    if let Some(d) = i.dynamic.as_ref() {
        for &state in slice(d.states, d.state_count) {
            match state {
                vk::DYNAMIC_STATE_VIEWPORT => dynamic[0] = true,
                vk::DYNAMIC_STATE_SCISSOR => dynamic[1] = true,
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

    Ok(GraphicsPipeline {
        vertex,
        pixel,
        locations: inputs(&pixel_program),
        attributes,
        strides,
        topology,
        viewport: fixed_viewport,
        scissor: fixed_scissor,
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
    c.bound.framebuffer = framebuffer;
    if pass.clears && i.clear_value_count > 0 {
        let color = (*i.clear_values).map(f32::from_bits);
        c.list.push(Command::Graphics(Work::Clear {
            image: (*framebuffer.view).image,
            color,
            area: scissor(&i.render_area),
        }));
    }
}

pub(super) unsafe extern "system" fn cmd_end_render_pass(commands: CommandsHandle) {
    (*commands).object.bound.framebuffer = ptr::null();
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

pub(super) unsafe extern "system" fn cmd_draw(
    commands: CommandsHandle,
    count: u32,
    instances: u32,
    first: u32,
    first_instance: u32,
) {
    let c = &mut (*commands).object;
    if count == 0 || instances == 0 {
        return;
    }
    let bound = !c.bound.pipeline.is_null() && !c.bound.framebuffer.is_null();
    if !bound || instances != 1 || first_instance != 0 {
        c.status = vk::ERROR_FEATURE_NOT_PRESENT;
    } else {
        c.list.push(Command::Graphics(Work::Draw {
            bound: c.bound,
            count,
            first,
        }));
    }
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
            let size = image.format.bytes() as usize;
            let value = pixel(image.format, color);
            for y in area.y..area.y.saturating_add(area.height).min(image.height) {
                for x in area.x..area.x.saturating_add(area.width).min(image.width) {
                    let at = y as usize * image.pitch as usize + x as usize * size;
                    ptr::copy_nonoverlapping(value.as_ptr(), pixels.add(at), size);
                }
            }
        }
        Work::Draw {
            ref bound,
            count,
            first,
        } => {
            let pipeline = bound.pipeline.as_ref()?;
            let image = (*bound.framebuffer.as_ref()?.view).image.as_ref()?;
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
                    });
                }
                a.binding = numbers[number]?;
            }
            let draw = Draw {
                target: image.target()?,
                bindings: &bindings,
                attributes: &attributes,
                vertex: &pipeline.vertex,
                pixel: &pipeline.pixel,
                locations: pipeline.locations,
                viewport: pipeline.viewport.or(bound.viewport)?,
                scissor: pipeline.scissor.or(bound.scissor)?,
                topology: pipeline.topology,
                count,
                first,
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
            let size = u64::from(image.format.bytes());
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
