//! A triangle drawn offscreen through the Vulkan entry points, copied out of the
//! image and compared pixel by pixel with a computation on the CPU.

use super::*;

const SIZE: u32 = 256;
const PIXELS: usize = (SIZE * SIZE) as usize;
/// The corners, in pixels, of a triangle that turns clockwise and one that turns
/// the other way: no pixel centre lies on an edge, however far each instance
/// moves them.
const CORNERS: [[f32; 2]; 6] = [
    [128.0, 16.0],
    [240.0, 240.0],
    [16.0, 240.0],
    [10.0, 10.0],
    [10.0, 74.0],
    [138.0, 10.0],
];
const COLORS: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.25, 1.0],
    [1.0, 1.0, 0.0],
    [1.0, 1.0, 0.0],
    [0.0, 1.0, 1.0],
];
const CLEAR: [f32; 4] = [0.0, 0.0, 0.5, 1.0];
/// Per instance: how far to move in pixels, the depth, and a colour to multiply.
const INSTANCES: [([f32; 2], f32, [f32; 4]); 3] = [
    ([0.0, 0.0], 0.5, [1.0, 1.0, 1.0, 1.0]),
    ([32.0, 0.0], 0.7, [0.5, 1.0, 0.75, 0.625]),
    ([-16.0, 0.0], 0.3, [1.0, 0.5, 0.5, 0.375]),
];

// VkCompareOp and VkCullModeFlagBits
const LESS: u32 = 1;
const GREATER: u32 = 4;
const CULL_FRONT: u32 = 1;
const CULL_BACK: u32 = 2;

/// One way of drawing them.
#[derive(Clone, Copy)]
pub struct Variant {
    pub name: &'static str,
    pub format: u32,
    /// Viewport and scissor set by commands, the scissor cutting the triangle.
    pub dynamic: bool,
    /// The depth test, with a depth buffer cleared to the value.
    pub depth: Option<(u32, f32)>,
    /// Alpha over the colours; alpha is source minus destination; blue is kept.
    pub blend: bool,
    pub cull: u32,
    /// Indices of two or four bytes, or none.
    pub index_bytes: u32,
    pub instances: usize,
    /// The draw's counts come from a buffer.
    pub indirect: bool,
    /// The draw is recorded in a secondary command buffer.
    pub secondary: bool,
    /// The colour is not interpolated: each triangle takes its first vertex's.
    pub flat: bool,
}

const PLAIN: Variant = Variant {
    name: "triangle",
    format: vk::FORMAT_R8G8B8A8_UNORM,
    dynamic: false,
    depth: None,
    blend: false,
    cull: 0,
    index_bytes: 0,
    instances: 1,
    indirect: false,
    secondary: false,
    flat: false,
};

pub const VARIANTS: [Variant; 13] = [
    Variant {
        name: "srgb",
        format: vk::FORMAT_R8G8B8A8_SRGB,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "bgra-srgb",
        format: vk::FORMAT_B8G8R8A8_SRGB,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "half",
        format: vk::FORMAT_R16G16B16A16_SFLOAT,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "rg8",
        format: vk::FORMAT_R8G8_UNORM,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "r8",
        format: vk::FORMAT_R8_UNORM,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "flat",
        flat: true,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "indirect",
        index_bytes: 2,
        instances: 3,
        indirect: true,
        ..PLAIN
    },
    Variant {
        name: "secondary",
        instances: 3,
        indirect: true,
        secondary: true,
        ..PLAIN
    },
    PLAIN,
    Variant {
        name: "scissored",
        format: vk::FORMAT_B8G8R8A8_UNORM,
        dynamic: true,
        ..PLAIN
    },
    Variant {
        name: "depth",
        depth: Some((LESS, 1.0)),
        cull: CULL_BACK,
        index_bytes: 2,
        instances: 3,
        ..PLAIN
    },
    Variant {
        name: "blended",
        format: vk::FORMAT_B8G8R8A8_UNORM,
        blend: true,
        index_bytes: 4,
        instances: 3,
        ..PLAIN
    },
    Variant {
        name: "front-culled",
        depth: Some((GREATER, 0.4)),
        cull: CULL_FRONT,
        instances: 3,
        ..PLAIN
    },
];

/// What the shaders read from the push constants and from the uniform buffer:
/// a move in pixels each, and a colour to multiply each.
const PUSHED: ([f32; 2], [f32; 4]) = ([8.0, 0.0], [0.75, 1.0, 1.0, 1.0]);
const UNIFORM: ([f32; 2], [f32; 4]) = ([0.0, -4.0], [1.0, 0.875, 1.0, 1.0]);

const SCISSOR: vk::Rect2D = vk::Rect2D {
    x: 40,
    y: 100,
    width: 150,
    height: 90,
};

/// Whether pixel `i` of an image read back is not the colour wanted.
fn differs(variant: Variant, image: &[u8], i: usize, mut want: [f32; 4]) -> bool {
    if variant.format == vk::FORMAT_R16G16B16A16_SFLOAT {
        let halves = image[8 * i..8 * i + 8].as_chunks::<2>().0;
        // every value here is a normal positive half, or zero
        let value = |bits: u16| match bits {
            0 => 0.0,
            _ => f32::from_bits((u32::from(bits) << 13) + (112 << 23)),
        };
        return halves
            .iter()
            .zip(want)
            .any(|(&h, w)| (value(u16::from_le_bytes(h)) - w).abs() > 0.002);
    }
    let srgb = matches!(
        variant.format,
        vk::FORMAT_R8G8B8A8_SRGB | vk::FORMAT_B8G8R8A8_SRGB
    );
    if srgb {
        for c in &mut want[..3] {
            let v = c.clamp(0.0, 1.0);
            *c = match v <= 0.003_130_8 {
                true => v * 12.92,
                false => 1.055 * v.powf(1.0 / 2.4) - 0.055,
            };
        }
    }
    let size = match variant.format {
        vk::FORMAT_R8_UNORM => 1,
        vk::FORMAT_R8G8_UNORM => 2,
        _ => 4,
    };
    let mut got = [0; 4];
    got[..size].copy_from_slice(&image[size * i..size * (i + 1)]);
    if matches!(
        variant.format,
        vk::FORMAT_B8G8R8A8_UNORM | vk::FORMAT_B8G8R8A8_SRGB
    ) {
        got.swap(0, 2);
    }
    // each blend rounds, so those may be one further off
    let slack = if variant.blend { 2.0 } else { 1.0 };
    got[..size]
        .iter()
        .zip(want)
        .any(|(&g, w)| (f32::from(g) - w * 255.0).abs() > slack)
}
/// What the pixel must be, drawing every triangle of every instance in turn.
fn expected(variant: Variant, x: u32, y: u32) -> [f32; 4] {
    let s = SCISSOR;
    let cut = variant.dynamic
        && !(x >= s.x as u32
            && x < s.x as u32 + s.width
            && y >= s.y as u32
            && y < s.y as u32 + s.height);
    let mut pixel = CLEAR;
    if cut {
        return pixel;
    }
    let mut stored = variant.depth.map_or(1.0, |(_, clear)| clear);
    // the plain variants draw the first triangle only
    let triangles = 1 + usize::from(variant.instances > 1);
    for (instance, &(moved, depth, tint)) in INSTANCES[..variant.instances].iter().enumerate() {
        for corners in 0..triangles {
            let at = |i: usize| {
                let c = CORNERS[corners * 3 + i % 3];
                [
                    c[0] + moved[0] + PUSHED.0[0] + UNIFORM.0[0],
                    c[1] + moved[1] + PUSHED.0[1] + UNIFORM.0[1],
                ]
            };
            let edge = |i: usize, x: f32, y: f32| {
                let (a, b) = (at(i + 1), at(i + 2));
                (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0])
            };
            // positive for the triangle that turns clockwise, which is the front
            let area = edge(0, at(0)[0], at(0)[1]);
            let culled = match variant.cull {
                CULL_FRONT => area > 0.0,
                CULL_BACK => area < 0.0,
                _ => false,
            };
            let weights = [0, 1, 2].map(|i| edge(i, x as f32 + 0.5, y as f32 + 0.5) / area);
            if culled || weights.iter().any(|&w| w < 0.0) {
                continue;
            }
            if let Some((test, _)) = variant.depth {
                let passes = match test {
                    LESS => depth < stored,
                    _ => depth > stored,
                };
                if !passes {
                    continue;
                }
                stored = depth;
            }
            // what the vertex shader adds: both numbers start at 1
            let color = |i: usize, c: usize| {
                let tinted = COLORS[corners * 3 + i][c] * tint[c];
                match c {
                    1 => tinted * (1.0 - (instance + 1) as f32 / 8.0),
                    2 => tinted + (corners * 3 + i + 1) as f32 / 32.0,
                    _ => tinted,
                }
            };
            let weights = if variant.flat {
                [1.0, 0.0, 0.0]
            } else {
                weights
            };
            let mix = |c: usize| (0..3).map(|i| weights[i] * color(i, c)).sum::<f32>();
            let gain = |c: usize| PUSHED.1[c] * UNIFORM.1[c];
            let source = [
                mix(0) * gain(0),
                mix(1) * gain(1),
                mix(2) * gain(2),
                tint[3] * gain(3),
            ];
            let mut result = source;
            if variant.blend {
                let a = source[3];
                for c in 0..3 {
                    result[c] = source[c] * a + pixel[c] * (1.0 - a);
                }
                result[3] = (source[3] - pixel[3]).clamp(0.0, 1.0);
                result[2] = pixel[2];
            }
            // the image holds bytes between one triangle and the next
            pixel = match variant.format {
                vk::FORMAT_R16G16B16A16_SFLOAT
                | vk::FORMAT_R8G8B8A8_SRGB
                | vk::FORMAT_B8G8R8A8_SRGB => result,
                _ => result.map(|c| (c.clamp(0.0, 1.0) * 255.0).round() / 255.0),
            };
        }
    }
    pixel
}
fn buffer_with(gpu: &Gpu, words: &[u32]) -> Result<Buffer, i32> {
    let buffer = make_buffer(gpu, size_of_val(words) as u64)?;
    mapped(buffer.data, words.len()).copy_from_slice(words);
    Ok(buffer)
}

/// An image of the target's size with memory of its own, and a view of it.
pub fn make_image(gpu: &Gpu, format: u32, usage: u32) -> Result<(u64, u64, u64), i32> {
    make_image_of(gpu, format, usage, SIZE)
}

/// VkImageSubresourceRange: the colour of every level and layer.
pub const EVERY_LEVEL: [[u32; 5]; 1] = [[1, 0, !0, 0, !0]];

/// As `make_image`, a square of the given side.
pub fn make_image_of(
    gpu: &Gpu,
    format: u32,
    usage: u32,
    side: u32,
) -> Result<(u64, u64, u64), i32> {
    make_image_levels(gpu, format, usage, side, 1)
}

/// As `make_image_of`, with mip levels. The view shows the first one.
pub fn make_image_levels(
    gpu: &Gpu,
    format: u32,
    usage: u32,
    side: u32,
    levels: u32,
) -> Result<(u64, u64, u64), i32> {
    let f = &gpu.f;
    let device = gpu.device;
    let image_info = vk::ImageCreateInfo {
        s_type: vk::structure_type::IMAGE_CREATE_INFO,
        next: null(),
        flags: 0,
        image_type: vk::IMAGE_TYPE_2D,
        format,
        extent: vk::Extent3D {
            width: side,
            height: side,
            depth: 1,
        },
        mip_levels: levels,
        array_layers: 1,
        samples: 1,
        tiling: 0,
        usage,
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
        format,
        components: [0; 4],
        // the aspect, then one level and one layer
        subresource_range: [
            if format == vk::FORMAT_D32_SFLOAT {
                2
            } else {
                1
            },
            0,
            1,
            0,
            1,
        ],
    };
    let mut view = 0u64;
    check!((f.create_image_view)(device, &view_info, null(), &mut view));
    Ok((image, memory, view))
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

    // Positions in one buffer, colours in another after a skipped word, and one
    // entry per instance in a third. Every draw starts at vertex 1 and instance
    // 1, and indexed ones at index 1 too.
    let skip = 1;
    let clip = |pixels: f32| pixels / SIZE as f32 * 2.0;
    let mut positions = vec![0; 2 * skip];
    positions.extend(
        CORNERS
            .iter()
            .flat_map(|p| p.map(|c| (clip(c) - 1.0).to_bits())),
    );
    let mut colors = vec![0; 1 + 3 * skip];
    colors.extend(COLORS.iter().flat_map(|c| c.map(f32::to_bits)));
    let places: Vec<u32> = [([0.0, 0.0], 0.0, [0.0; 4])]
        .iter()
        .chain(&INSTANCES)
        .flat_map(|&(moved, depth, tint)| {
            let [r, g, b, a] = tint;
            [clip(moved[0]), clip(moved[1]), depth, r, g, b, a].map(f32::to_bits)
        })
        .collect();
    // 9, then 0 to 5: as 16-bit pairs, or one a word
    let indices: &[u32] = match variant.index_bytes {
        2 => &[9, 2 << 16 | 1, 4 << 16 | 3, 5],
        _ => &[9, 0, 1, 2, 3, 4, 5],
    };
    let positions = buffer_with(gpu, &positions)?;
    let colors = buffer_with(gpu, &colors)?;
    let places = buffer_with(gpu, &places)?;
    let indices = buffer_with(gpu, indices)?;
    // room for the widest pixel drawn, of eight bytes
    let readback = make_buffer(gpu, u64::from(SIZE * SIZE * 8))?;

    let usage = vk::IMAGE_USAGE_COLOR_ATTACHMENT_BIT | vk::IMAGE_USAGE_TRANSFER_SRC_BIT;
    let (image, memory, view) = make_image(gpu, variant.format, usage)?;
    let depth = match variant.depth {
        Some(_) => Some(make_image(gpu, vk::FORMAT_D32_SFLOAT, 0x20)?),
        None => None,
    };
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
    let depth_attachment = vk::AttachmentDescription {
        format: vk::FORMAT_D32_SFLOAT,
        final_layout: 3,
        ..attachment
    };
    let attachments = [attachment, depth_attachment];
    let attachment_count = 1 + u32::from(depth.is_some());
    let reference = vk::AttachmentReference {
        attachment: 0,
        layout: 2,
    };
    let depth_reference = vk::AttachmentReference {
        attachment: 1,
        layout: 3,
    };
    let subpass = vk::SubpassDescription {
        flags: 0,
        pipeline_bind_point: vk::PIPELINE_BIND_POINT_GRAPHICS,
        input_attachment_count: 0,
        input_attachments: null(),
        color_attachment_count: 1,
        color_attachments: &reference,
        resolve_attachments: null(),
        depth_stencil_attachment: if depth.is_some() {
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
        attachment_count,
        attachments: attachments.as_ptr(),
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
    let views = [view, depth.map_or(0, |d| d.2)];
    let framebuffer_info = vk::FramebufferCreateInfo {
        s_type: vk::structure_type::FRAMEBUFFER_CREATE_INFO,
        next: null(),
        flags: 0,
        render_pass: pass,
        attachment_count,
        attachments: views.as_ptr(),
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

    // the uniform buffer, after a part the descriptor skips
    let clip = |pixels: f32| pixels / SIZE as f32 * 2.0;
    let mut words = [0u32; 4 + 8];
    let [r, g, b, a] = UNIFORM.1;
    for (word, value) in
        words[4..]
            .iter_mut()
            .zip([clip(UNIFORM.0[0]), clip(UNIFORM.0[1]), 0.0, 0.0, r, g, b, a])
    {
        *word = value.to_bits();
    }
    let uniform = buffer_with(gpu, &words)?;
    let binding = vk::DescriptorSetLayoutBinding {
        binding: 0,
        descriptor_type: vk::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        descriptor_count: 1,
        stage_flags: vk::SHADER_STAGE_VERTEX_BIT | vk::SHADER_STAGE_FRAGMENT_BIT,
        immutable_samplers: null(),
    };
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 1,
        bindings: &binding,
    };
    let mut set_layout = 0u64;
    check!((f.create_descriptor_set_layout)(
        device,
        &set_layout_info,
        null(),
        &mut set_layout
    ));
    let size = vk::DescriptorPoolSize {
        descriptor_type: vk::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        descriptor_count: 1,
    };
    let pool_info = vk::DescriptorPoolCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        max_sets: 1,
        pool_size_count: 1,
        pool_sizes: &size,
    };
    let mut pool = 0u64;
    check!((f.create_descriptor_pool)(
        device,
        &pool_info,
        null(),
        &mut pool
    ));
    let set_info = vk::DescriptorSetAllocateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_ALLOCATE_INFO,
        next: null(),
        descriptor_pool: pool,
        descriptor_set_count: 1,
        set_layouts: &set_layout,
    };
    let mut set = 0u64;
    check!((f.allocate_descriptor_sets)(device, &set_info, &mut set));
    let info = vk::DescriptorBufferInfo {
        buffer: uniform.buffer,
        offset: 16,
        range: 32,
    };
    let write = vk::WriteDescriptorSet {
        s_type: vk::structure_type::WRITE_DESCRIPTOR_SET,
        next: null(),
        dst_set: set,
        dst_binding: 0,
        dst_array_element: 0,
        descriptor_count: 1,
        descriptor_type: vk::DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        image_info: null(),
        buffer_info: &info,
        texel_buffer_view: null(),
    };
    unsafe { (f.update_descriptor_sets)(device, 1, &write, 0, null()) };

    let range = vk::PushConstantRange {
        stage_flags: vk::SHADER_STAGE_VERTEX_BIT | vk::SHADER_STAGE_FRAGMENT_BIT,
        offset: 0,
        size: 24,
    };
    let layout_info = vk::PipelineLayoutCreateInfo {
        s_type: vk::structure_type::PIPELINE_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        set_layout_count: 1,
        set_layouts: &set_layout,
        push_constant_range_count: 1,
        push_constant_ranges: &range,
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
        create_module(
            gpu,
            &read_shader(if variant.flat {
                "triangle_flat"
            } else {
                "triangle_frag"
            })?,
        )?,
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
    // stride, and whether it steps once an instance
    let layouts = [(8, 0), (12, 0), (28, 1)];
    let bindings: [vk::VertexInputBindingDescription; 3] =
        std::array::from_fn(|i| vk::VertexInputBindingDescription {
            binding: i as u32,
            stride: layouts[i].0,
            input_rate: layouts[i].1,
        });
    let attributes = [
        (0, vk::FORMAT_R32G32_SFLOAT, 0),
        (1, vk::FORMAT_R32G32B32_SFLOAT, 0),
        (2, vk::FORMAT_R32G32B32_SFLOAT, 0),
        (2, vk::FORMAT_R32G32B32A32_SFLOAT, 12),
    ];
    let attributes: [vk::VertexInputAttributeDescription; 4] =
        std::array::from_fn(|i| vk::VertexInputAttributeDescription {
            location: i as u32,
            binding: attributes[i].0,
            format: attributes[i].1,
            offset: attributes[i].2,
        });
    let vertex_input = vk::PipelineVertexInputStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 3,
        bindings: bindings.as_ptr(),
        attribute_count: 4,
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
        cull_mode: variant.cull,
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
    let depth_state = vk::PipelineDepthStencilStateCreateInfo {
        s_type: 25,
        next: null(),
        flags: 0,
        depth_test_enable: u32::from(variant.depth.is_some()),
        depth_write_enable: 1,
        depth_compare_op: variant.depth.map_or(0, |d| d.0),
        depth_bounds_test_enable: 0,
        stencil_test_enable: 0,
        front: [0; 7],
        back: [0; 7],
        min_depth_bounds: 0.0,
        max_depth_bounds: 1.0,
    };
    // source alpha over, and alpha minus: the factors are VkBlendFactor
    let blend_target = vk::PipelineColorBlendAttachmentState {
        blend_enable: u32::from(variant.blend),
        src_color: 6,
        dst_color: 7,
        color_op: 0,
        src_alpha: 1,
        dst_alpha: 1,
        alpha_op: 1,
        color_write_mask: if variant.blend { 0xB } else { 0xF },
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
        depth_stencil: &depth_state,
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
    let depth_clear = variant.depth.map_or(1.0, |d| d.1);
    let clear = [CLEAR.map(f32::to_bits), [depth_clear.to_bits(), 0, 0, 0]];
    let pass_begin = vk::RenderPassBeginInfo {
        s_type: vk::structure_type::RENDER_PASS_BEGIN_INFO,
        next: null(),
        render_pass: pass,
        framebuffer,
        render_area: whole,
        clear_value_count: 2,
        clear_values: clear.as_ptr(),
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
    // the arguments an indirect draw reads, after a word it skips
    let count = if variant.instances > 1 { 6 } else { 3 };
    let instances = variant.instances as u32;
    let arguments = match variant.index_bytes {
        0 => vec![!0, count, instances, 1, 1],
        _ => vec![!0, count, instances, 1, 1, 1],
    };
    let arguments = buffer_with(gpu, &arguments)?;

    // the draw is recorded here, or in a buffer the primary one runs
    let mut secondary: *mut c_void = null_mut();
    if variant.secondary {
        let secondary_info = vk::CommandBufferAllocateInfo {
            level: 1,
            ..commands_info
        };
        check!((f.allocate_command_buffers)(
            device,
            &secondary_info,
            &mut secondary
        ));
        let inheritance = vk::CommandBufferInheritanceInfo {
            s_type: 41,
            next: null(),
            render_pass: pass,
            subpass: 0,
            framebuffer: 0,
            occlusion_query_enable: 0,
            query_flags: 0,
            pipeline_statistics: 0,
        };
        let begin = vk::CommandBufferBeginInfo {
            // continues the render pass
            flags: 2,
            inheritance_info: std::ptr::from_ref(&inheritance).cast(),
            ..begin
        };
        check!((f.begin_command_buffer)(secondary, &begin));
    }
    let drawing = if variant.secondary {
        secondary
    } else {
        commands
    };
    unsafe {
        (f.cmd_begin_render_pass)(commands, &pass_begin, u32::from(variant.secondary));
        (f.cmd_bind_pipeline)(drawing, vk::PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        (f.cmd_bind_descriptor_sets)(
            drawing,
            vk::PIPELINE_BIND_POINT_GRAPHICS,
            layout,
            0,
            1,
            &set,
            0,
            null(),
        );
        let [r, g, b, a] = PUSHED.1;
        let clip = |pixels: f32| pixels / SIZE as f32 * 2.0;
        let pushed = [r, g, b, a, clip(PUSHED.0[0]), clip(PUSHED.0[1])];
        (f.cmd_push_constants)(
            drawing,
            layout,
            vk::SHADER_STAGE_VERTEX_BIT | vk::SHADER_STAGE_FRAGMENT_BIT,
            0,
            24,
            pushed.as_ptr().cast(),
        );
        if variant.dynamic {
            (f.cmd_set_viewport)(drawing, 0, 1, &viewport);
            (f.cmd_set_scissor)(drawing, 0, 1, &SCISSOR);
        }
        let buffers = [positions.buffer, colors.buffer, places.buffer];
        (f.cmd_bind_vertex_buffers)(drawing, 0, 3, buffers.as_ptr(), [0u64, 4, 0].as_ptr());
        let instances = variant.instances as u32;
        let count = if instances > 1 { 6 } else { 3 };
        match (variant.index_bytes, variant.indirect) {
            (0, false) => (f.cmd_draw)(drawing, count, instances, 1, 1),
            (0, true) => (f.cmd_draw_indirect)(drawing, arguments.buffer, 4, 1, 16),
            (bytes, indirect) => {
                let kind = u32::from(bytes == 4);
                (f.cmd_bind_index_buffer)(drawing, indices.buffer, 0, kind);
                if indirect {
                    (f.cmd_draw_indexed_indirect)(drawing, arguments.buffer, 4, 1, 20);
                } else {
                    (f.cmd_draw_indexed)(drawing, count, instances, 1, 1, 1);
                }
            }
        }
    }
    if variant.secondary {
        check!((f.end_command_buffer)(secondary));
    }
    unsafe {
        if variant.secondary {
            (f.cmd_execute_commands)(commands, 1, &secondary);
        }
        (f.cmd_end_render_pass)(commands);
        (f.cmd_copy_image_to_buffer)(commands, image, 6, readback.buffer, 1, &copy);
    }
    check!((f.end_command_buffer)(commands));
    mapped(readback.data, 2 * PIXELS).fill(0);
    submit(gpu, queue, commands, vk::NULL_HANDLE)?;

    let words: &mut [u32] = mapped(readback.data, 2 * PIXELS);
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let wrong = (0..PIXELS)
        .step_by(step)
        .filter(|&i| {
            let want = expected(variant, i as u32 % SIZE, i as u32 / SIZE);
            differs(variant, &bytes, i, want)
        })
        .count();

    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        if variant.secondary {
            (f.free_command_buffers)(device, command_pool, 1, &secondary);
        }
        (f.destroy_pipeline)(device, pipeline, null());
        for module in modules {
            (f.destroy_shader_module)(device, module, null());
        }
        (f.destroy_pipeline_layout)(device, layout, null());
        (f.destroy_descriptor_pool)(device, pool, null());
        (f.destroy_descriptor_set_layout)(device, set_layout, null());
        (f.destroy_framebuffer)(device, framebuffer, null());
        (f.destroy_render_pass)(device, pass, null());
        (f.destroy_image_view)(device, view, null());
        (f.destroy_image)(device, image, null());
        (f.free_memory)(device, memory, null());
        if let Some((image, memory, view)) = depth {
            (f.destroy_image_view)(device, view, null());
            (f.destroy_image)(device, image, null());
            (f.free_memory)(device, memory, null());
        }
    }
    for buffer in [
        &positions, &colors, &places, &indices, &readback, &uniform, &arguments,
    ] {
        destroy_buffer(gpu, buffer);
    }
    Ok(wrong)
}
