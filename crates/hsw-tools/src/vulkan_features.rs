//! One small renderer for the features that need only shaders, attributes and
//! attachments: a case describes them, gets the pixels back and compares.

use super::*;

pub const SIDE: u32 = 64;
pub const PIXELS: usize = (SIDE * SIDE) as usize;
const RGBA32F: u32 = vk::FORMAT_R32G32B32A32_SFLOAT;

/// VkStencilOpState: fail, pass, depth fail, compare, compare mask, write mask,
/// reference.
pub type Stencil = [u32; 7];

/// One draw of a scene, with its own pipeline.
#[derive(Clone, Copy)]
pub struct Step {
    pub vertex: &'static str,
    pub fragment: &'static str,
    pub vertices: u32,
    pub first_vertex: u32,
    /// VkCompareOp and whether depth is written; none tests nothing.
    pub depth: Option<(u32, bool)>,
    /// Front and back faces.
    pub stencil: Option<[Stencil; 2]>,
    /// The masks and references of `stencil` are set by commands, and the
    /// pipeline is given others.
    pub dynamic: bool,
    /// Added to what is there instead of replacing it.
    pub add: bool,
    /// Pushed to the fragment shader before the draw.
    pub push: Option<[f32; 4]>,
    /// VkPrimitiveTopology and VkPolygonMode.
    pub topology: u32,
    pub polygon_mode: u32,
}

impl Step {
    /// A triangle over the whole target.
    pub const fn new(vertex: &'static str, fragment: &'static str) -> Step {
        Step {
            vertex,
            fragment,
            vertices: 3,
            first_vertex: 0,
            depth: None,
            stencil: None,
            dynamic: false,
            add: false,
            push: None,
            topology: vk::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
            polygon_mode: 0,
        }
    }
}

/// A vertex buffer: stride, whether it steps once an instance, and its words.
pub struct Stream {
    pub stride: u32,
    pub per_instance: bool,
    pub words: Vec<u32>,
}

pub struct Scene<'a> {
    /// The colour attachments' formats, cleared to `clear`.
    pub colors: &'a [u32],
    pub clear: [f32; 4],
    /// A depth or stencil format, and what it is cleared to.
    pub depth: Option<(u32, f32, u32)>,
    pub streams: &'a [Stream],
    /// Location, stream, VkFormat and offset.
    pub attributes: &'a [(u32, u32, u32, u32)],
    pub steps: &'a [Step],
}

/// Draws the scene and returns the words of each colour attachment.
pub fn render(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    scene: &Scene,
) -> Result<Vec<Vec<u32>>, i32> {
    let f = &gpu.f;
    let device = gpu.device;
    let usage = vk::IMAGE_USAGE_COLOR_ATTACHMENT_BIT | vk::IMAGE_USAGE_TRANSFER_SRC_BIT;

    let mut images = Vec::new();
    let mut descriptions = Vec::new();
    let mut clears = Vec::new();
    for &format in scene.colors {
        images.push(graphics::make_image_of(gpu, format, usage, SIDE)?);
        descriptions.push(vk::AttachmentDescription {
            flags: 0,
            format,
            samples: 1,
            load_op: vk::ATTACHMENT_LOAD_OP_CLEAR,
            store_op: 0,
            stencil_load_op: 2,
            stencil_store_op: 1,
            initial_layout: 0,
            final_layout: 6,
        });
        clears.push(scene.clear.map(f32::to_bits));
    }
    let colors = scene.colors.len() as u32;
    if let Some((format, depth, stencil)) = scene.depth {
        images.push(graphics::make_image_of(gpu, format, 0x20, SIDE)?);
        descriptions.push(vk::AttachmentDescription {
            flags: 0,
            format,
            samples: 1,
            load_op: vk::ATTACHMENT_LOAD_OP_CLEAR,
            store_op: 0,
            stencil_load_op: vk::ATTACHMENT_LOAD_OP_CLEAR,
            stencil_store_op: 0,
            initial_layout: 0,
            final_layout: 3,
        });
        clears.push([depth.to_bits(), stencil, 0, 0]);
    }
    let references: Vec<vk::AttachmentReference> = (0..colors)
        .map(|attachment| vk::AttachmentReference {
            attachment,
            layout: 2,
        })
        .collect();
    let depth_reference = vk::AttachmentReference {
        attachment: colors,
        layout: 3,
    };
    let subpass = vk::SubpassDescription {
        flags: 0,
        pipeline_bind_point: vk::PIPELINE_BIND_POINT_GRAPHICS,
        input_attachment_count: 0,
        input_attachments: null(),
        color_attachment_count: colors,
        color_attachments: references.as_ptr(),
        resolve_attachments: null(),
        depth_stencil_attachment: if scene.depth.is_some() {
            &depth_reference
        } else {
            null()
        },
        preserve_attachment_count: 0,
        preserve_attachments: null(),
    };
    let pass_info = vk::RenderPassCreateInfo {
        s_type: vk::structure_type::RENDER_PASS_CREATE_INFO,
        next: null(),
        flags: 0,
        attachment_count: descriptions.len() as u32,
        attachments: descriptions.as_ptr(),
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
    let views: Vec<u64> = images.iter().map(|i| i.2).collect();
    let framebuffer_info = vk::FramebufferCreateInfo {
        s_type: vk::structure_type::FRAMEBUFFER_CREATE_INFO,
        next: null(),
        flags: 0,
        render_pass: pass,
        attachment_count: views.len() as u32,
        attachments: views.as_ptr(),
        width: SIDE,
        height: SIDE,
        layers: 1,
    };
    let mut framebuffer = 0u64;
    check!((f.create_framebuffer)(
        device,
        &framebuffer_info,
        null(),
        &mut framebuffer
    ));

    // 16 bytes for both shaders
    let pushed = vk::PushConstantRange {
        stage_flags: 0x11,
        offset: 0,
        size: 16,
    };
    let layout_info = vk::PipelineLayoutCreateInfo {
        s_type: vk::structure_type::PIPELINE_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        set_layout_count: 0,
        set_layouts: null(),
        push_constant_range_count: 1,
        push_constant_ranges: &pushed,
    };
    let mut layout = 0u64;
    check!((f.create_pipeline_layout)(
        device,
        &layout_info,
        null(),
        &mut layout
    ));

    let mut modules = Vec::new();
    let mut pipelines = Vec::new();
    for step in scene.steps {
        let pair = [
            create_module(gpu, &read_shader(step.vertex)?)?,
            create_module(gpu, &read_shader(step.fragment)?)?,
        ];
        modules.extend(pair);
        pipelines.push(pipeline(gpu, scene, step, pair, layout, pass)?);
    }

    let mut buffers = Vec::new();
    for stream in scene.streams {
        let buffer = make_buffer(gpu, size_of_val(&stream.words[..]) as u64)?;
        mapped(buffer.data, stream.words.len()).copy_from_slice(&stream.words);
        buffers.push(buffer);
    }
    let mut readbacks = Vec::new();
    for _ in 0..colors {
        // room for the widest pixel, of sixteen bytes
        readbacks.push(make_buffer(gpu, 16 * PIXELS as u64)?);
    }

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
    let pass_begin = vk::RenderPassBeginInfo {
        s_type: vk::structure_type::RENDER_PASS_BEGIN_INFO,
        next: null(),
        render_pass: pass,
        framebuffer,
        render_area: vk::Rect2D {
            x: 0,
            y: 0,
            width: SIDE,
            height: SIDE,
        },
        clear_value_count: clears.len() as u32,
        clear_values: clears.as_ptr(),
    };
    unsafe {
        (f.cmd_begin_render_pass)(commands, &pass_begin, 0);
        for (i, buffer) in buffers.iter().enumerate() {
            (f.cmd_bind_vertex_buffers)(commands, i as u32, 1, &buffer.buffer, &0);
        }
        for (step, &pipeline) in scene.steps.iter().zip(&pipelines) {
            (f.cmd_bind_pipeline)(commands, vk::PIPELINE_BIND_POINT_GRAPHICS, pipeline);
            if let (true, Some(faces)) = (step.dynamic, step.stencil) {
                for (face, s) in [(1, faces[0]), (2, faces[1])] {
                    (f.cmd_set_stencil_compare_mask)(commands, face, s[4]);
                    (f.cmd_set_stencil_write_mask)(commands, face, s[5]);
                    (f.cmd_set_stencil_reference)(commands, face, s[6]);
                }
            }
            if let Some(value) = step.push {
                (f.cmd_push_constants)(commands, layout, 0x11, 0, 16, value.as_ptr().cast());
            }
            (f.cmd_draw)(commands, step.vertices, 1, step.first_vertex, 0);
        }
        (f.cmd_end_render_pass)(commands);
        for (image, readback) in images.iter().zip(&readbacks) {
            let copy = vk::BufferImageCopy {
                buffer_offset: 0,
                row_length: 0,
                image_height: 0,
                subresource: [1, 0, 0, 1],
                offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                extent: vk::Extent3D {
                    width: SIDE,
                    height: SIDE,
                    depth: 1,
                },
            };
            (f.cmd_copy_image_to_buffer)(commands, image.0, 6, readback.buffer, 1, &copy);
        }
    }
    check!((f.end_command_buffer)(commands));
    for readback in &readbacks {
        mapped(readback.data, 4 * PIXELS).fill(0);
    }
    submit(gpu, queue, commands, vk::NULL_HANDLE)?;
    let result = readbacks
        .iter()
        .map(|r| mapped(r.data, 4 * PIXELS).to_vec())
        .collect();

    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        for pipeline in pipelines {
            (f.destroy_pipeline)(device, pipeline, null());
        }
        for module in modules {
            (f.destroy_shader_module)(device, module, null());
        }
        (f.destroy_pipeline_layout)(device, layout, null());
        (f.destroy_framebuffer)(device, framebuffer, null());
        (f.destroy_render_pass)(device, pass, null());
        for (image, memory, view) in images {
            (f.destroy_image_view)(device, view, null());
            (f.destroy_image)(device, image, null());
            (f.free_memory)(device, memory, null());
        }
    }
    for buffer in buffers.iter().chain(&readbacks) {
        destroy_buffer(gpu, buffer);
    }
    Ok(result)
}

fn pipeline(
    gpu: &Gpu,
    scene: &Scene,
    step: &Step,
    modules: [u64; 2],
    layout: u64,
    pass: u64,
) -> Result<u64, i32> {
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
    let bindings: Vec<vk::VertexInputBindingDescription> = scene
        .streams
        .iter()
        .enumerate()
        .map(|(i, s)| vk::VertexInputBindingDescription {
            binding: i as u32,
            stride: s.stride,
            input_rate: u32::from(s.per_instance),
        })
        .collect();
    let attributes: Vec<vk::VertexInputAttributeDescription> = scene
        .attributes
        .iter()
        .map(
            |&(location, binding, format, offset)| vk::VertexInputAttributeDescription {
                location,
                binding,
                format,
                offset,
            },
        )
        .collect();
    let vertex_input = vk::PipelineVertexInputStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: bindings.len() as u32,
        bindings: bindings.as_ptr(),
        attribute_count: attributes.len() as u32,
        attributes: attributes.as_ptr(),
    };
    let assembly = vk::PipelineInputAssemblyStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        topology: step.topology,
        primitive_restart_enable: 0,
    };
    let viewport = vk::Viewport {
        x: 0.0,
        y: 0.0,
        width: SIDE as f32,
        height: SIDE as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    let whole = vk::Rect2D {
        x: 0,
        y: 0,
        width: SIDE,
        height: SIDE,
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
        polygon_mode: step.polygon_mode,
        cull_mode: 0,
        // clockwise
        front_face: 1,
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
    let mut stencil = step.stencil.unwrap_or([[0; 7]; 2]);
    if step.dynamic {
        for face in &mut stencil {
            face[4..].fill(0x5A);
        }
    }
    let depth_state = vk::PipelineDepthStencilStateCreateInfo {
        s_type: 25,
        next: null(),
        flags: 0,
        depth_test_enable: u32::from(step.depth.is_some()),
        depth_write_enable: u32::from(step.depth.is_some_and(|d| d.1)),
        depth_compare_op: step.depth.map_or(0, |d| d.0),
        depth_bounds_test_enable: 0,
        stencil_test_enable: u32::from(step.stencil.is_some()),
        front: stencil[0],
        back: stencil[1],
        min_depth_bounds: 0.0,
        max_depth_bounds: 1.0,
    };
    let targets = vec![
        vk::PipelineColorBlendAttachmentState {
            blend_enable: u32::from(step.add),
            src_color: 1,
            dst_color: u32::from(step.add),
            color_op: 0,
            src_alpha: 1,
            dst_alpha: u32::from(step.add),
            alpha_op: 0,
            color_write_mask: 0xF,
        };
        scene.colors.len()
    ];
    let blend = vk::PipelineColorBlendStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        logic_op_enable: 0,
        logic_op: 0,
        attachment_count: targets.len() as u32,
        attachments: targets.as_ptr(),
        blend_constants: [0.0; 4],
    };
    let states = [
        vk::DYNAMIC_STATE_STENCIL_COMPARE_MASK,
        vk::DYNAMIC_STATE_STENCIL_WRITE_MASK,
        vk::DYNAMIC_STATE_STENCIL_REFERENCE,
    ];
    let dynamic = vk::PipelineDynamicStateCreateInfo {
        s_type: 27,
        next: null(),
        flags: 0,
        state_count: 3,
        states: states.as_ptr(),
    };
    let info = vk::GraphicsPipelineCreateInfo {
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
        depth_stencil: &depth_state,
        color_blend: &blend,
        dynamic: if step.dynamic { &dynamic } else { null() },
        layout,
        render_pass: pass,
        subpass: 0,
        base_handle: 0,
        base_index: -1,
    };
    let mut pipeline = 0u64;
    check!((gpu.f.create_graphics_pipelines)(
        gpu.device,
        vk::NULL_HANDLE,
        1,
        &info,
        null(),
        &mut pipeline
    ));
    Ok(pipeline)
}

/* ---- vertex formats ---- */

#[derive(Clone, Copy)]
enum Kind {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
}

/// VkFormat, bytes of a component, components and what they hold. Blue comes
/// first in format 44.
const FORMATS: [(u32, u32, u32, Kind); 38] = {
    use Kind::{Float, Sint, Snorm, Uint, Unorm};
    [
        (9, 1, 1, Unorm),
        (10, 1, 1, Snorm),
        (13, 1, 1, Uint),
        (14, 1, 1, Sint),
        (16, 1, 2, Unorm),
        (17, 1, 2, Snorm),
        (20, 1, 2, Uint),
        (21, 1, 2, Sint),
        (37, 1, 4, Unorm),
        (38, 1, 4, Snorm),
        (41, 1, 4, Uint),
        (42, 1, 4, Sint),
        (44, 1, 4, Unorm),
        (70, 2, 1, Unorm),
        (71, 2, 1, Snorm),
        (74, 2, 1, Uint),
        (75, 2, 1, Sint),
        (76, 2, 1, Float),
        (77, 2, 2, Unorm),
        (78, 2, 2, Snorm),
        (81, 2, 2, Uint),
        (82, 2, 2, Sint),
        (83, 2, 2, Float),
        (91, 2, 4, Unorm),
        (92, 2, 4, Snorm),
        (95, 2, 4, Uint),
        (96, 2, 4, Sint),
        (97, 2, 4, Float),
        (98, 4, 1, Uint),
        (99, 4, 1, Sint),
        (100, 4, 1, Float),
        (101, 4, 2, Uint),
        (102, 4, 2, Sint),
        (103, 4, 2, Float),
        (104, 4, 3, Uint),
        (105, 4, 3, Sint),
        (106, 4, 3, Float),
        (109, 4, 4, Float),
    ]
};

/// The bits of component `c` of the test value, and the number the shader
/// should see.
fn component(size: u32, kind: Kind, c: u32) -> (u32, f32) {
    let bits = 8 * size;
    let mask = u32::MAX >> (32 - bits);
    let top = (mask >> 1) as i64; // the largest signed value
    match kind {
        Kind::Unorm => {
            let raw = [mask, 0, mask / 3, mask / 5 * 4][c as usize];
            (raw, raw as f32 / mask as f32)
        }
        Kind::Snorm => {
            let value = [-top, top, top / 3, -top / 5][c as usize];
            (value as u32 & mask, value as f32 / top as f32)
        }
        Kind::Uint => {
            let raw = [7, 200, 0, 99][c as usize];
            (raw, raw as f32)
        }
        Kind::Sint => {
            let value = [-7i32, 100, 0, -99][c as usize];
            (value as u32 & mask, value as f32)
        }
        Kind::Float => {
            let value = [1.5f32, -0.25, 1024.0, 0.125][c as usize];
            let raw = match size {
                // sign, exponent and mantissa of the halves
                2 => [0x3E00, 0xB400, 0x6400, 0x3000][c as usize],
                _ => value.to_bits(),
            };
            (raw, value)
        }
    }
}

/// A full-screen draw whose every pixel holds the attribute at location 15.
fn format_case(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    (format, size, count, kind): (u32, u32, u32, Kind),
) -> Result<bool, i32> {
    let mut bytes = Vec::new();
    let mut want = [0.0, 0.0, 0.0, 1.0f32];
    for i in 0..count {
        // in format 44 the first component in memory is blue
        let c = if format == 44 && i != 3 { 2 - i } else { i };
        let (raw, value) = component(size, kind, i);
        bytes.extend_from_slice(&raw.to_le_bytes()[..size as usize]);
        want[c as usize] = value;
    }
    bytes.resize(16, 0);
    let words = bytes
        .chunks(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();
    let vertex = match kind {
        Kind::Uint => "attribute_uint",
        Kind::Sint => "attribute_sint",
        _ => "attribute_float",
    };
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[Stream {
            stride: 16,
            per_instance: true,
            words,
        }],
        attributes: &[(15, 0, format, 0)],
        steps: &[Step::new(vertex, "attribute_frag")],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).any(|pixel| differs(pixel, want, 1e-6));
    if wrong {
        println!(
            "format {format}: got {:?}, want {want:?}",
            [0, 1, 2, 3].map(|c| f32::from_bits(out[0][c]))
        );
    }
    Ok(wrong)
}

fn vertex_formats(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<bool, i32> {
    let mut wrong = 0;
    for format in FORMATS {
        wrong += usize::from(format_case(gpu, queue, command_pool, format)?);
    }
    println!("{:<12} {wrong} of {} wrong", "formats", FORMATS.len());
    Ok(wrong != 0)
}

/// All sixteen attributes at once, and the vertex's number besides: the most
/// a vertex shader can be given.
fn sixteen_attributes(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<bool, i32> {
    // location i holds (i, 2i, -i, 1) of binding i % 4
    let value = |i: u32| [i as f32, 2.0 * i as f32, -(i as f32), 1.0];
    let streams: Vec<Stream> = (0..4)
        .map(|b| Stream {
            stride: 64,
            per_instance: true,
            words: (0..4)
                .flat_map(|k| value(4 * k + b).map(f32::to_bits))
                .collect(),
        })
        .collect();
    let attributes: Vec<(u32, u32, u32, u32)> =
        (0..16).map(|i| (i, i % 4, RGBA32F, 16 * (i / 4))).collect();
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &streams,
        attributes: &attributes,
        steps: &[Step::new("attributes_vert", "attribute_frag")],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let mut want = [0.0f32; 4];
    for i in 0..16 {
        for (sum, v) in want.iter_mut().zip(value(i)) {
            *sum += v * (i + 1) as f32;
        }
    }
    let wrong = out[0]
        .chunks(4)
        .filter(|p| p.iter().zip(want).any(|(&g, w)| f32::from_bits(g) != w))
        .count();
    println!("{:<12} {wrong} pixels wrong", "attributes");
    Ok(wrong != 0)
}

/* ---- discard ---- */

const D32: u32 = vk::FORMAT_D32_SFLOAT;
const LESS: u32 = 1;

/// What `discard.frag` keeps.
fn kept(u: f32, v: f32) -> bool {
    let cell = (u * 8.0) as i32;
    !(cell % 2 == 0 && v < 0.5 || v > 0.75 && cell % 4 == 1 || cell > 5 && v > 0.25)
}

/// The centre of a pixel, as a fraction of the target's side.
fn centre(i: usize) -> (f32, f32) {
    let at = |p: usize| (p as f32 + 0.5) / SIDE as f32;
    (at(i % SIDE as usize), at(i / SIDE as usize))
}

/// A shader that discards, writing depth, and behind it green wherever the
/// depth buffer lets it: exactly where pixels were discarded.
fn discarding(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: Some((D32, 1.0, 0)),
        streams: &[],
        attributes: &[],
        steps: &[
            Step {
                depth: Some((LESS, true)),
                ..Step::new("quad_near_vert", "discard_frag")
            },
            Step {
                depth: Some((LESS, true)),
                ..Step::new("quad_vert", "green_frag")
            },
        ],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let (u, v) = centre(*i);
        let want = if kept(u, v) {
            [u, v, 0.0, 1.0]
        } else {
            [0.0, 1.0, 0.0, 1.0]
        };
        differs(pixel, want, 1e-5)
    });
    Ok(wrong.count())
}

/// Fine derivatives: each row of a 2x2 block has its own in x, each column in y.
/// With `half`, the triangle's edge leaves blocks partly outside it, whose
/// pixels must be computed all the same.
fn derivatives(gpu: &Gpu, queue: *mut c_void, command_pool: u64, half: bool) -> Result<usize, i32> {
    let vertex = if half { "half_vert" } else { "quad_vert" };
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &[Step::new(vertex, "derivative_frag")],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let f = |x: usize, y: usize| (x * x + 3 * y * y + x * y) as f32;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let (x, y) = (i % SIDE as usize, i / SIDE as usize);
        let (left, top) = (x & !1, y & !1);
        let dx = f(left + 1, y) - f(left, y);
        let dy = f(x, top + 1) - f(x, top);
        let mut want = [dx, dy, dx.abs() + dy.abs(), 0.0];
        // the edge crosses between the pixels with x + y of 62 and 63
        if half && x + y >= SIDE as usize - 1 {
            want = [0.0; 4];
        }
        differs(pixel, want, 0.0)
    });
    Ok(wrong.count())
}

/* ---- depth and stencil ---- */

/// A draw of the stencil case: what it covers, at which depth, facing which
/// way, and its tests.
struct Mark {
    vertex: &'static str,
    fragment: &'static str,
    half: bool,
    back: bool,
    z: f32,
    color: [f32; 4],
    depth: Option<(u32, bool)>,
    stencil: [Stencil; 2],
}

// VkStencilOp
const KEEP: u32 = 0;
const ZERO: u32 = 1;
const REPLACE: u32 = 2;
const INCREMENT_CLAMP: u32 = 3;
const DECREMENT_CLAMP: u32 = 4;
const INVERT: u32 = 5;
const INCREMENT_WRAP: u32 = 6;
const DECREMENT_WRAP: u32 = 7;
// VkCompareOp
const NEVER: u32 = 0;
const EQUAL: u32 = 2;
const GREATER: u32 = 4;
const NOT_EQUAL: u32 = 5;
const ALWAYS: u32 = 7;

fn compares(op: u32, a: f32, b: f32) -> bool {
    match op {
        NEVER => false,
        LESS => a < b,
        EQUAL => a == b,
        3 => a <= b,
        GREATER => a > b,
        NOT_EQUAL => a != b,
        6 => a >= b,
        _ => true,
    }
}

/// VkStencilOpState: fail, pass, depth fail, compare, compare mask, write mask,
/// reference. Five draws that reach every operation.
fn marks() -> [Mark; 5] {
    let blue = [0.0, 0.0, 1.0, 0.0];
    let alpha = [0.0, 0.0, 0.0, 1.0];
    let green = [0.0, 1.0, 0.0, 1.0];
    let both = |s: Stencil| [s, s];
    let mark = |vertex, half, back, z, depth, stencil| Mark {
        vertex,
        fragment: "green_frag",
        half,
        back,
        z,
        color: green,
        depth,
        stencil,
    };
    [
        // the upper half takes 0x33 and depth 0.5
        Mark {
            fragment: "blue_frag",
            color: blue,
            ..mark(
                "half_vert",
                true,
                false,
                0.5,
                Some((LESS, true)),
                both([KEEP, REPLACE, KEEP, ALWAYS, 0xFF, 0xFF, 0x33]),
            )
        },
        // there it passes and counts up; elsewhere it wraps down
        mark(
            "quad_near_vert",
            false,
            false,
            0.3,
            Some((LESS, false)),
            both([
                DECREMENT_WRAP,
                INCREMENT_CLAMP,
                KEEP,
                EQUAL,
                0xFF,
                0xFF,
                0x33,
            ]),
        ),
        // a back face, which takes the other face's state: depth fails in the
        // upper half, and passes below it
        mark(
            "back_vert",
            false,
            true,
            0.5,
            Some((LESS, false)),
            [
                [KEEP, KEEP, KEEP, NEVER, 0xFF, 0xFF, 0],
                [ZERO, INCREMENT_WRAP, INVERT, LESS, 0xFF, 0xFF, 0x10],
            ],
        ),
        // under masks: only bits 4 to 7 are compared and bits 0 to 5 written
        Mark {
            fragment: "alpha_frag",
            color: alpha,
            ..mark(
                "half_near_vert",
                true,
                false,
                0.3,
                None,
                both([INVERT, DECREMENT_CLAMP, KEEP, NOT_EQUAL, 0xF0, 0x3F, 0xC5]),
            )
        },
        // fails everywhere but where the bits 1 are set
        mark(
            "quad_vert",
            false,
            false,
            0.5,
            None,
            both([REPLACE, KEEP, KEEP, GREATER, 0x0F, 0xFF, 0x07]),
        ),
    ]
}

/// The colour a pixel ends with: the marks in green, blue and alpha, and in red
/// its stencil value.
fn marked(x: usize, y: usize) -> [f32; 4] {
    let upper = x + y < SIDE as usize - 1;
    let (mut stencil, mut z, mut color) = (5u8, 1.0f32, [0.0; 4]);
    for m in marks() {
        if m.half && !upper {
            continue;
        }
        let s = m.stencil[usize::from(m.back)];
        let [fail, pass, depth_fail, compare, read, write, reference] = s;
        let test = compares(
            compare,
            (reference & read) as f32,
            (u32::from(stencil) & read) as f32,
        );
        let deep = m.depth.is_none_or(|(op, _)| compares(op, m.z, z));
        let op = match (test, deep) {
            (false, _) => fail,
            (true, false) => depth_fail,
            (true, true) => pass,
        };
        let new = match op {
            ZERO => 0,
            REPLACE => reference as u8,
            INCREMENT_CLAMP => stencil.saturating_add(1),
            DECREMENT_CLAMP => stencil.saturating_sub(1),
            INVERT => !stencil,
            INCREMENT_WRAP => stencil.wrapping_add(1),
            DECREMENT_WRAP => stencil.wrapping_sub(1),
            _ => stencil,
        };
        stencil = (stencil & !(write as u8)) | (new & write as u8);
        if test && deep {
            color = m.color;
            if m.depth.is_some_and(|d| d.1) {
                z = m.z;
            }
        }
    }
    color[0] = f32::from(stencil);
    color
}

const BITS: [&str; 8] = [
    "bit0_frag",
    "bit1_frag",
    "bit2_frag",
    "bit3_frag",
    "bit4_frag",
    "bit5_frag",
    "bit6_frag",
    "bit7_frag",
];

fn stencil_case(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    dynamic: bool,
) -> Result<usize, i32> {
    let mut steps: Vec<Step> = marks()
        .iter()
        .map(|m| Step {
            depth: m.depth,
            stencil: Some(m.stencil),
            dynamic,
            ..Step::new(m.vertex, m.fragment)
        })
        .collect();
    // each bit of the stencil value adds its weight to red
    for (bit, fragment) in BITS.iter().enumerate() {
        let weight = 1 << bit;
        let face = [KEEP, KEEP, KEEP, EQUAL, weight, 0, 0xFF];
        steps.push(Step {
            stencil: Some([face, face]),
            add: true,
            ..Step::new("quad_vert", fragment)
        });
    }
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: Some((vk::FORMAT_D32_SFLOAT_S8_UINT, 1.0, 5)),
        streams: &[],
        attributes: &[],
        steps: &steps,
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let want = marked(i % SIDE as usize, i / SIDE as usize);
        differs(pixel, want, 0.0)
    });
    let wrong: Vec<_> = wrong.collect();
    if let Some((i, pixel)) = wrong.first() {
        let want = marked(i % SIDE as usize, i / SIDE as usize);
        let got = [0, 1, 2, 3].map(|c| f32::from_bits(pixel[c]));
        println!("pixel {i}: got {got:?}, want {want:?}");
    }
    Ok(wrong.len())
}

/// A 16-bit depth buffer: a near half, then everything behind it.
fn d16(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: Some((vk::FORMAT_D16_UNORM, 1.0, 0)),
        streams: &[],
        attributes: &[],
        steps: &[
            Step {
                depth: Some((LESS, true)),
                ..Step::new("half_near_vert", "blue_frag")
            },
            Step {
                depth: Some((LESS, true)),
                ..Step::new("quad_vert", "green_frag")
            },
        ],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let upper = i % (SIDE as usize) + i / (SIDE as usize) < SIDE as usize - 1;
        let want = if upper {
            [0.0, 0.0, 1.0, 0.0]
        } else {
            [0.0, 1.0, 0.0, 1.0]
        };
        differs(pixel, want, 0.0)
    });
    Ok(wrong.count())
}

/* ---- several render targets ---- */

/// Draws with `fragment`, which writes the first `written` of its four colours,
/// into `targets` attachments, and counts the wrong pixels of each.
fn several_targets(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    fragment: &'static str,
    (targets, written): (usize, usize),
) -> Result<usize, i32> {
    let clear = [0.5, 0.25, 0.125, 0.0];
    let scene = Scene {
        colors: &[RGBA32F; 4][..targets],
        clear,
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &[Step::new("quad_vert", fragment)],
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let mut wrong = 0;
    for (n, words) in out.iter().enumerate() {
        let bad = words.chunks(4).enumerate().filter(|(i, pixel)| {
            let (u, v) = centre(*i);
            let cut = fragment == "targets_cut_frag" && u < 0.5;
            let want = match n {
                _ if n >= written || cut => clear,
                0 => [u, v, 0.25, 1.0],
                1 => [v, u, 0.5, 2.0],
                2 => [1.0 - u, 1.0 - v, 0.75, 3.0],
                _ => [u * v, u + v, 1.0, 4.0],
            };
            differs(pixel, want, 1e-5)
        });
        wrong += bad.count();
    }
    Ok(wrong)
}

/// Name, shader, and how many attachments and outputs.
const TARGETS: [(&str, &str, (usize, usize)); 4] = [
    ("four-targets", "targets_frag", (4, 4)),
    ("cut-targets", "targets_cut_frag", (4, 4)),
    // attachments nothing writes keep what they had
    ("two-written", "targets_two_frag", (4, 2)),
    // outputs with no attachment go nowhere
    ("two-bound", "targets_frag", (2, 4)),
];

/// Draws that may share a batch, with push constants that change between some
/// of them: each has to read its own.
fn pushed(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let draw = |vertex, value| Step {
        add: true,
        push: Some(value),
        ..Step::new(vertex, "push_frag")
    };
    let steps = [
        draw("half_vert", [1.0, 0.0, 0.0, 0.0]),
        draw("quad_vert", [0.0, 1.0, 0.0, 0.0]),
        draw("half_vert", [0.0, 1.0, 0.0, 0.0]),
        draw("quad_vert", [0.0, 0.0, 1.0, 0.0]),
    ];
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &steps,
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let upper = i % (SIDE as usize) + i / (SIDE as usize) < SIDE as usize - 1;
        let want = if upper {
            [1.0, 2.0, 1.0, 0.0]
        } else {
            [0.0, 1.0, 1.0, 0.0]
        };
        differs(pixel, want, 0.0)
    });
    Ok(wrong.count())
}

/// A vertex shader's constants, which differ between two draws.
fn constants(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let draw = |vertex, value| Step {
        add: true,
        push: Some(value),
        ..Step::new(vertex, "constants_frag")
    };
    let steps = [
        draw("constants_half_vert", [1.0, 2.0, 3.0, 4.0]),
        draw("constants_vert", [10.0, 20.0, 30.0, 40.0]),
    ];
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &steps,
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let upper = i % (SIDE as usize) + i / (SIDE as usize) < SIDE as usize - 1;
        let want = if upper {
            [99.0, 88.0, 77.0, 66.0]
        } else {
            [90.0, 80.0, 70.0, 60.0]
        };
        differs(pixel, want, 1e-3)
    });
    Ok(wrong.count())
}

/// The same in both shaders, the pixel shader's inputs after its constants.
fn constants_both(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let draw = |vertex, value| Step {
        add: true,
        push: Some(value),
        ..Step::new(vertex, "constants_both_frag")
    };
    let steps = [
        draw("constants_half_vert", [1.0, 2.0, 3.0, 4.0]),
        draw("constants_vert", [10.0, 20.0, 30.0, 40.0]),
    ];
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &steps,
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let upper = i % (SIDE as usize) + i / (SIDE as usize) < SIDE as usize - 1;
        differs(pixel, [if upper { 110.0 } else { 100.0 }; 4], 1e-3)
    });
    Ok(wrong.count())
}

/// Lines by pairs, a strip and the edges of a triangle. A pixel whose centre is
/// on one, away from its ends, is drawn; one further than a pixel from all is
/// not; the rest depend on the rule for lines.
fn lines(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<usize, i32> {
    let draw = |first_vertex, vertices, topology, polygon_mode| Step {
        first_vertex,
        vertices,
        topology,
        polygon_mode,
        add: true,
        ..Step::new("lines_vert", "lines_frag")
    };
    let steps = [
        draw(0, 4, vk::PRIMITIVE_TOPOLOGY_LINE_LIST, 0),
        draw(4, 3, vk::PRIMITIVE_TOPOLOGY_LINE_STRIP, 0),
        draw(7, 3, vk::PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, 1),
    ];
    let scene = Scene {
        colors: &[RGBA32F],
        clear: [0.0; 4],
        depth: None,
        streams: &[],
        attributes: &[],
        steps: &steps,
    };
    let out = render(gpu, queue, command_pool, &scene)?;
    const SEGMENTS: [[f32; 4]; 7] = [
        [5.5, 10.5, 40.5, 10.5],
        [8.5, 20.5, 30.5, 42.5],
        [50.5, 5.5, 50.5, 40.5],
        [50.5, 40.5, 60.5, 50.5],
        [4.5, 48.5, 44.5, 48.5],
        [44.5, 48.5, 4.5, 62.5],
        [4.5, 62.5, 4.5, 48.5],
    ];
    let wrong = out[0].chunks(4).enumerate().filter(|(i, pixel)| {
        let x = (i % SIDE as usize) as f32 + 0.5;
        let y = (i / SIDE as usize) as f32 + 0.5;
        let (mut on, mut near) = (false, false);
        for [ax, ay, bx, by] in SEGMENTS {
            let (dx, dy) = (bx - ax, by - ay);
            let along = (((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
            let away = (x - ax - along * dx).hypot(y - ay - along * dy);
            let from_ends = (x - ax).hypot(y - ay).min((x - bx).hypot(y - by));
            on |= away < 0.1 && from_ends > 1.5;
            near |= away <= 1.0;
        }
        let drawn = pixel[0] != 0;
        (on && !drawn) || (!near && drawn)
    });
    Ok(wrong.count())
}

fn differs(pixel: &[u32], want: [f32; 4], tolerance: f32) -> bool {
    pixel
        .iter()
        .zip(want)
        .any(|(&got, want)| (f32::from_bits(got) - want).abs() > tolerance)
}

pub fn run(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<bool, i32> {
    let mut failed = vertex_formats(gpu, queue, command_pool)?;
    failed |= sixteen_attributes(gpu, queue, command_pool)?;
    let wrong = discarding(gpu, queue, command_pool)?;
    println!("{:<12} {wrong} pixels wrong", "discard");
    failed |= wrong != 0;
    for (name, half) in [("derivatives", false), ("helpers", true)] {
        let wrong = derivatives(gpu, queue, command_pool, half)?;
        println!("{name:<12} {wrong} pixels wrong");
        failed |= wrong != 0;
    }
    let cases = [
        ("d16", d16(gpu, queue, command_pool)?),
        ("push", pushed(gpu, queue, command_pool)?),
        ("lines", lines(gpu, queue, command_pool)?),
        ("constants", constants(gpu, queue, command_pool)?),
        ("constants-2", constants_both(gpu, queue, command_pool)?),
        ("stencil", stencil_case(gpu, queue, command_pool, false)?),
        ("stencil-set", stencil_case(gpu, queue, command_pool, true)?),
    ];
    for (name, wrong) in cases {
        println!("{name:<12} {wrong} pixels wrong");
        failed |= wrong != 0;
    }
    for (name, fragment, counts) in TARGETS {
        let wrong = several_targets(gpu, queue, command_pool, fragment, counts)?;
        println!("{name:<12} {wrong} pixels wrong");
        failed |= wrong != 0;
    }
    Ok(failed)
}

/// One round for the recycling test.
pub fn recycle(gpu: &Gpu, queue: *mut c_void, command_pool: u64, n: usize) -> Result<usize, i32> {
    if n % 8 == 3 {
        let (_, fragment, counts) = TARGETS[n / 8 % TARGETS.len()];
        return several_targets(gpu, queue, command_pool, fragment, counts);
    }
    match n % 4 {
        1 => return stencil_case(gpu, queue, command_pool, n % 8 == 1),
        0 => return discarding(gpu, queue, command_pool),
        2 => return derivatives(gpu, queue, command_pool, true),
        _ => {}
    }
    let format = FORMATS[n % FORMATS.len()];
    Ok(usize::from(format_case(gpu, queue, command_pool, format)?))
}
