//! A triangle drawn offscreen through the Vulkan entry points, copied out of the
//! image and compared pixel by pixel with a computation on the CPU.

use super::*;

const SIZE: u32 = 256;
const PIXELS: usize = (SIZE * SIZE) as usize;
/// The corners, in pixels: no pixel centre lies on an edge.
const CORNERS: [[f32; 2]; 3] = [[128.0, 16.0], [240.0, 240.0], [16.0, 240.0]];
const COLORS: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.25, 1.0]];
const CLEAR: [f32; 4] = [0.0, 0.0, 0.5, 1.0];

/// One way of drawing it.
#[derive(Clone, Copy)]
pub struct Variant {
    pub name: &'static str,
    pub format: u32,
    /// Viewport and scissor set by commands, the scissor cutting the triangle.
    pub dynamic: bool,
}

pub const VARIANTS: [Variant; 2] = [
    Variant {
        name: "triangle",
        format: vk::FORMAT_R8G8B8A8_UNORM,
        dynamic: false,
    },
    Variant {
        name: "scissored",
        format: vk::FORMAT_B8G8R8A8_UNORM,
        dynamic: true,
    },
];

const SCISSOR: vk::Rect2D = vk::Rect2D {
    x: 40,
    y: 100,
    width: 150,
    height: 90,
};

/// What the pixel must be: the clear colour outside, else the interpolation.
fn expected(variant: Variant, x: u32, y: u32) -> [f32; 4] {
    let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
    let weight = |i: usize| {
        let (a, b) = (CORNERS[(i + 1) % 3], CORNERS[(i + 2) % 3]);
        let edge = |x: f32, y: f32| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        edge(px, py) / edge(CORNERS[i][0], CORNERS[i][1])
    };
    let weights = [weight(0), weight(1), weight(2)];
    let s = SCISSOR;
    let cut = variant.dynamic
        && !(x >= s.x as u32
            && x < s.x as u32 + s.width
            && y >= s.y as u32
            && y < s.y as u32 + s.height);
    if cut || weights.iter().any(|&w| w < 0.0) {
        return CLEAR;
    }
    let mix = |c: usize| (0..3).map(|i| weights[i] * COLORS[i][c]).sum::<f32>();
    [mix(0), mix(1), mix(2), 1.0]
}

fn buffer_with(gpu: &Gpu, words: &[u32]) -> Result<Buffer, i32> {
    let buffer = make_buffer(gpu, size_of_val(words) as u64)?;
    mapped(buffer.data, words.len()).copy_from_slice(words);
    Ok(buffer)
}

/// Makes everything, draws once, and gives everything back. Returns the pixels
/// that are wrong, looking at every `step`th.
pub fn round(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    variant: Variant,
    step: usize,
) -> Result<usize, i32> {
    let f = &gpu.f;
    let device = gpu.device;

    // positions in one buffer, colours in another, after a skipped word
    let positions: Vec<u32> = CORNERS
        .iter()
        .flat_map(|p| p.map(|c| (c / SIZE as f32 * 2.0 - 1.0).to_bits()))
        .collect();
    let mut colors = vec![0];
    colors.extend(COLORS.iter().flat_map(|c| c.map(f32::to_bits)));
    let positions = buffer_with(gpu, &positions)?;
    let colors = buffer_with(gpu, &colors)?;
    let readback = make_buffer(gpu, u64::from(SIZE * SIZE * 4))?;

    let image_info = vk::ImageCreateInfo {
        s_type: vk::structure_type::IMAGE_CREATE_INFO,
        next: null(),
        flags: 0,
        image_type: vk::IMAGE_TYPE_2D,
        format: variant.format,
        extent: vk::Extent3D {
            width: SIZE,
            height: SIZE,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        tiling: 0,
        usage: vk::IMAGE_USAGE_COLOR_ATTACHMENT_BIT | vk::IMAGE_USAGE_TRANSFER_SRC_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        queue_family_indices: null(),
        initial_layout: 0,
    };
    let mut image = 0u64;
    check!((f.create_image)(device, &image_info, null(), &mut image));
    let mut need = vk::MemoryRequirements {
        size: 0,
        alignment: 0,
        memory_type_bits: 0,
    };
    unsafe { (f.get_image_memory_requirements)(device, image, &mut need) };
    let alloc = vk::MemoryAllocateInfo {
        s_type: vk::structure_type::MEMORY_ALLOCATE_INFO,
        next: null(),
        allocation_size: need.size,
        memory_type_index: 0,
    };
    let mut memory = 0u64;
    check!((f.allocate_memory)(device, &alloc, null(), &mut memory));
    check!((f.bind_image_memory)(device, image, memory, 0));
    let view_info = vk::ImageViewCreateInfo {
        s_type: vk::structure_type::IMAGE_VIEW_CREATE_INFO,
        next: null(),
        flags: 0,
        image,
        view_type: 1,
        format: variant.format,
        components: [0; 4],
        subresource_range: [1, 0, 1, 0, 1],
    };
    let mut view = 0u64;
    check!((f.create_image_view)(device, &view_info, null(), &mut view));

    let attachment = vk::AttachmentDescription {
        flags: 0,
        format: variant.format,
        samples: 1,
        load_op: vk::ATTACHMENT_LOAD_OP_CLEAR,
        store_op: 0,
        stencil_load_op: 2,
        stencil_store_op: 1,
        initial_layout: 0,
        final_layout: 6,
    };
    let reference = vk::AttachmentReference {
        attachment: 0,
        layout: 2,
    };
    let subpass = vk::SubpassDescription {
        flags: 0,
        pipeline_bind_point: vk::PIPELINE_BIND_POINT_GRAPHICS,
        input_attachment_count: 0,
        input_attachments: null(),
        color_attachment_count: 1,
        color_attachments: &reference,
        resolve_attachments: null(),
        depth_stencil_attachment: null(),
        preserve_attachment_count: 0,
        preserve_attachments: null(),
    };
    let pass_info = vk::RenderPassCreateInfo {
        s_type: vk::structure_type::RENDER_PASS_CREATE_INFO,
        next: null(),
        flags: 0,
        attachment_count: 1,
        attachments: &attachment,
        subpass_count: 1,
        subpasses: &subpass,
        dependency_count: 0,
        dependencies: null(),
    };
    let mut pass = 0u64;
    check!((f.create_render_pass)(
        device,
        &pass_info,
        null(),
        &mut pass
    ));
    let framebuffer_info = vk::FramebufferCreateInfo {
        s_type: vk::structure_type::FRAMEBUFFER_CREATE_INFO,
        next: null(),
        flags: 0,
        render_pass: pass,
        attachment_count: 1,
        attachments: &view,
        width: SIZE,
        height: SIZE,
        layers: 1,
    };
    let mut framebuffer = 0u64;
    check!((f.create_framebuffer)(
        device,
        &framebuffer_info,
        null(),
        &mut framebuffer
    ));

    let layout_info = vk::PipelineLayoutCreateInfo {
        s_type: vk::structure_type::PIPELINE_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        set_layout_count: 0,
        set_layouts: null(),
        push_constant_range_count: 0,
        push_constant_ranges: null(),
    };
    let mut layout = 0u64;
    check!((f.create_pipeline_layout)(
        device,
        &layout_info,
        null(),
        &mut layout
    ));
    let modules = [
        create_module(gpu, &read_shader("triangle_vert")?)?,
        create_module(gpu, &read_shader("triangle_frag")?)?,
    ];
    let stages: [vk::PipelineShaderStageCreateInfo; 2] =
        std::array::from_fn(|i| vk::PipelineShaderStageCreateInfo {
            s_type: vk::structure_type::PIPELINE_SHADER_STAGE_CREATE_INFO,
            next: null(),
            flags: 0,
            stage: [vk::SHADER_STAGE_VERTEX_BIT, vk::SHADER_STAGE_FRAGMENT_BIT][i],
            module: modules[i],
            name: c"main".as_ptr(),
            specialization_info: null(),
        });
    let bindings = [8, 12].map(|stride| stride);
    let bindings: [vk::VertexInputBindingDescription; 2] =
        std::array::from_fn(|i| vk::VertexInputBindingDescription {
            binding: i as u32,
            stride: bindings[i],
            input_rate: 0,
        });
    let attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::FORMAT_R32G32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 1,
            format: vk::FORMAT_R32G32B32_SFLOAT,
            offset: 0,
        },
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 2,
        bindings: bindings.as_ptr(),
        attribute_count: 2,
        attributes: attributes.as_ptr(),
    };
    let assembly = vk::PipelineInputAssemblyStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        topology: vk::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        primitive_restart_enable: 0,
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: SIZE as f32,
        height: SIZE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let whole = vk::Rect2D {
        x: 0,
        y: 0,
        width: SIZE,
        height: SIZE,
    };
    let viewports = vk::PipelineViewportStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        viewport_count: 1,
        viewports: &viewport,
        scissor_count: 1,
        scissors: &whole,
    };
    let raster = vk::PipelineRasterizationStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        depth_clamp_enable: 0,
        rasterizer_discard_enable: 0,
        polygon_mode: 0,
        cull_mode: 0,
        front_face: 0,
        depth_bias_enable: 0,
        depth_bias_constant: 0.0,
        depth_bias_clamp: 0.0,
        depth_bias_slope: 0.0,
        line_width: 1.0,
    };
    let multisample = vk::PipelineMultisampleStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        rasterization_samples: 1,
        sample_shading_enable: 0,
        min_sample_shading: 0.0,
        sample_mask: null(),
        alpha_to_coverage_enable: 0,
        alpha_to_one_enable: 0,
    };
    let blend_target = vk::PipelineColorBlendAttachmentState {
        blend_enable: 0,
        src_color: 0,
        dst_color: 0,
        color_op: 0,
        src_alpha: 0,
        dst_alpha: 0,
        alpha_op: 0,
        color_write_mask: 0xF,
    };
    let blend = vk::PipelineColorBlendStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        logic_op_enable: 0,
        logic_op: 0,
        attachment_count: 1,
        attachments: &blend_target,
        blend_constants: [0.0; 4],
    };
    let states = [vk::DYNAMIC_STATE_VIEWPORT, vk::DYNAMIC_STATE_SCISSOR];
    let dynamic = vk::PipelineDynamicStateCreateInfo {
        s_type: 27,
        next: null(),
        flags: 0,
        state_count: 2,
        states: states.as_ptr(),
    };
    let pipeline_info = vk::GraphicsPipelineCreateInfo {
        s_type: vk::structure_type::GRAPHICS_PIPELINE_CREATE_INFO,
        next: null(),
        flags: 0,
        stage_count: 2,
        stages: stages.as_ptr(),
        vertex_input: &vertex_input,
        input_assembly: &assembly,
        tessellation: null(),
        viewport: &viewports,
        rasterization: &raster,
        multisample: &multisample,
        depth_stencil: null(),
        color_blend: &blend,
        dynamic: if variant.dynamic { &dynamic } else { null() },
        layout,
        render_pass: pass,
        subpass: 0,
        base_handle: 0,
        base_index: -1,
    };
    let mut pipeline = 0u64;
    check!((f.create_graphics_pipelines)(
        device,
        vk::NULL_HANDLE,
        1,
        &pipeline_info,
        null(),
        &mut pipeline
    ));

    let commands_info = vk::CommandBufferAllocateInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_ALLOCATE_INFO,
        next: null(),
        command_pool,
        level: vk::COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: 1,
    };
    let mut commands: *mut c_void = null_mut();
    check!((f.allocate_command_buffers)(
        device,
        &commands_info,
        &mut commands
    ));
    let begin = vk::CommandBufferBeginInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_BEGIN_INFO,
        next: null(),
        flags: 0,
        inheritance_info: null(),
    };
    check!((f.begin_command_buffer)(commands, &begin));
    let clear = CLEAR.map(f32::to_bits);
    let pass_begin = vk::RenderPassBeginInfo {
        s_type: vk::structure_type::RENDER_PASS_BEGIN_INFO,
        next: null(),
        render_pass: pass,
        framebuffer,
        render_area: whole,
        clear_value_count: 1,
        clear_values: &clear,
    };
    let copy = vk::BufferImageCopy {
        buffer_offset: 0,
        row_length: 0,
        image_height: 0,
        subresource: [1, 0, 0, 1],
        offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: SIZE,
            height: SIZE,
            depth: 1,
        },
    };
    unsafe {
        (f.cmd_begin_render_pass)(commands, &pass_begin, 0);
        (f.cmd_bind_pipeline)(commands, vk::PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        if variant.dynamic {
            (f.cmd_set_viewport)(commands, 0, 1, &viewport);
            (f.cmd_set_scissor)(commands, 0, 1, &SCISSOR);
        }
        let buffers = [positions.buffer, colors.buffer];
        (f.cmd_bind_vertex_buffers)(commands, 0, 2, buffers.as_ptr(), [0u64, 4].as_ptr());
        (f.cmd_draw)(commands, 3, 1, 0, 0);
        (f.cmd_end_render_pass)(commands);
        (f.cmd_copy_image_to_buffer)(commands, image, 6, readback.buffer, 1, &copy);
    }
    check!((f.end_command_buffer)(commands));
    mapped(readback.data, PIXELS).fill(0);
    submit(gpu, queue, commands, vk::NULL_HANDLE)?;

    let pixels = mapped(readback.data, PIXELS);
    let wrong = (0..PIXELS)
        .step_by(step)
        .filter(|&i| {
            let mut got = pixels[i].to_le_bytes();
            if variant.format == vk::FORMAT_B8G8R8A8_UNORM {
                got.swap(0, 2);
            }
            let want = expected(variant, i as u32 % SIZE, i as u32 / SIZE);
            got.iter()
                .zip(want)
                .any(|(&g, w)| (f32::from(g) - w * 255.0).abs() > 1.0)
        })
        .count();

    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        (f.destroy_pipeline)(device, pipeline, null());
        for module in modules {
            (f.destroy_shader_module)(device, module, null());
        }
        (f.destroy_pipeline_layout)(device, layout, null());
        (f.destroy_framebuffer)(device, framebuffer, null());
        (f.destroy_render_pass)(device, pass, null());
        (f.destroy_image_view)(device, view, null());
        (f.destroy_image)(device, image, null());
        (f.free_memory)(device, memory, null());
    }
    for buffer in [&positions, &colors, &readback] {
        destroy_buffer(gpu, buffer);
    }
    Ok(wrong)
}
