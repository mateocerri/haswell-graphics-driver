//! Two textures sampled in a fragment shader, each with its own sampler, and
//! the result compared with the same sampling done on the CPU. The texels are
//! then rewritten and the draw repeated, so that a stale cache would show.
//! Mipmapped textures are sampled through viewports that make each pixel one
//! texel of a chosen level.

use hsw::ir::{Address, Texture};

use super::graphics::{make_image_levels, make_image_of};
use super::*;

const SIZE: u32 = 256;
const PIXELS: usize = (SIZE * SIZE) as usize;
/// What is drawn: the textures' side and levels, the sampler's choice of level,
/// and the levels the result should be the mean of.
#[derive(Clone, Copy)]
struct Setup {
    side: u32,
    levels: u32,
    /// The first level the views show.
    base: u32,
    viewport: u32,
    mip_linear: bool,
    min_lod: f32,
    max_lod: f32,
    bias: f32,
    fragment: &'static str,
    want: [u32; 2],
}

impl Setup {
    /// One level, over the whole target.
    const PLAIN: Setup = Setup {
        side: 8,
        levels: 1,
        base: 0,
        viewport: SIZE,
        mip_linear: false,
        min_lod: 0.0,
        max_lod: 0.0,
        bias: 0.0,
        fragment: "textured_frag",
        want: [0, 0],
    };

    fn level_side(&self, level: u32) -> u32 {
        (self.side >> level).max(1)
    }

    /// Where each level starts among the texels of one texture.
    fn start(&self, level: u32) -> usize {
        (0..level)
            .map(|l| (self.level_side(l) * self.level_side(l)) as usize)
            .sum()
    }
}

/// 128 texels and every level: at a viewport of 192 >> k pixels, a pixel steps
/// one texel of level k.
const MIPPED: Setup = Setup {
    side: 128,
    levels: 8,
    viewport: 192,
    max_lod: 14.0,
    ..Setup::PLAIN
};

fn mip_setups() -> Vec<(String, Setup)> {
    let nearest = (0..6).map(|k| {
        let setup = Setup {
            viewport: 192 >> k,
            want: [k, k],
            ..MIPPED
        };
        (format!("mip-{k}"), setup)
    });
    let others = [
        (
            "mip-between",
            Setup {
                viewport: 96,
                mip_linear: true,
                min_lod: 1.5,
                max_lod: 1.5,
                want: [1, 2],
                ..MIPPED
            },
        ),
        (
            "mip-bias",
            Setup {
                bias: 2.0,
                want: [2, 2],
                ..MIPPED
            },
        ),
        // the shader adds 2 to the level of detail
        (
            "mip-shader",
            Setup {
                fragment: "textured_bias_frag",
                want: [2, 2],
                ..MIPPED
            },
        ),
        (
            "mip-biases",
            Setup {
                fragment: "textured_bias_frag",
                bias: -1.0,
                want: [1, 1],
                ..MIPPED
            },
        ),
        (
            "mip-min-lod",
            Setup {
                min_lod: 3.0,
                want: [3, 3],
                ..MIPPED
            },
        ),
        (
            "mip-view",
            Setup {
                base: 2,
                viewport: 48,
                want: [2, 2],
                ..MIPPED
            },
        ),
    ];
    nearest
        .chain(others.map(|(name, setup)| (name.to_string(), setup)))
        .collect()
}
/// The bindings the shader names.
const BINDINGS: [u32; 2] = [0, 3];

/// How one of the two textures is sampled.
#[derive(Clone, Copy)]
struct Way {
    linear: bool,
    address: [Address; 2],
}

const fn way(linear: bool, u: Address, v: Address) -> Way {
    Way {
        linear,
        address: [u, v],
    }
}

use Address::{Clamp, Mirror, Repeat};

const PAIRS: [(&str, [Way; 2]); 3] = [
    (
        "nearest",
        [way(false, Repeat, Repeat), way(false, Mirror, Clamp)],
    ),
    (
        "linear",
        [way(true, Clamp, Mirror), way(true, Repeat, Repeat)],
    ),
    (
        "mixed",
        [way(true, Mirror, Mirror), way(false, Clamp, Clamp)],
    ),
];

fn texel(seed: u32, at: u32) -> u32 {
    (seed.wrapping_mul(64) + at)
        .wrapping_mul(0x9E37_79B9)
        .rotate_left(11)
}

fn level_seed(seed: u32, level: u32) -> u32 {
    seed + 1000 * level
}

fn on_cpu(seed: u32, way: Way, side: u32) -> Texture {
    Texture {
        width: side,
        height: side,
        texels: (0..side * side)
            .map(|at| texel(seed, at).to_le_bytes().map(|c| f32::from(c) / 255.0))
            .collect(),
        linear: way.linear,
        address: way.address,
    }
}

/// Makes everything, draws twice with different texels, and gives everything
/// back. Returns the pixels that are wrong, looking at every `step`th.
fn round(
    gpu: &Gpu,
    queue: *mut c_void,
    command_pool: u64,
    ways: [Way; 2],
    setup: Setup,
    step: usize,
) -> Result<usize, i32> {
    let f = &gpu.f;
    let device = gpu.device;

    let sampled = vk::IMAGE_USAGE_TRANSFER_DST_BIT | 4;
    let format = vk::FORMAT_R8G8B8A8_UNORM;
    let mut textures = [
        make_image_levels(gpu, format, sampled, setup.side, setup.levels)?,
        make_image_levels(gpu, format, sampled, setup.side, setup.levels)?,
    ];
    // views of the levels from the first one asked for on
    for (image, _, view) in &mut textures {
        unsafe { (f.destroy_image_view)(device, *view, null()) };
        let info = vk::ImageViewCreateInfo {
            s_type: 15,
            next: null(),
            flags: 0,
            image: *image,
            view_type: 1,
            format,
            components: [0; 4],
            subresource_range: [1, setup.base, !0, 0, 1],
        };
        check!((f.create_image_view)(device, &info, null(), view));
    }
    // the texels of one texture, all levels
    let texels = setup.start(setup.levels);
    let usage = vk::IMAGE_USAGE_COLOR_ATTACHMENT_BIT | vk::IMAGE_USAGE_TRANSFER_SRC_BIT;
    let target = make_image_of(gpu, format, usage, SIZE)?;
    let staging = make_buffer(gpu, 2 * texels as u64 * 4)?;
    let readback = make_buffer(gpu, PIXELS as u64 * 4)?;

    let mut samplers = [0u64; 2];
    for (sampler, way) in samplers.iter_mut().zip(ways) {
        let mode = |a| match a {
            Repeat => 0,
            Mirror => 1,
            Clamp => 2,
        };
        let info = vk::SamplerCreateInfo {
            s_type: 31,
            next: null(),
            flags: 0,
            mag_filter: u32::from(way.linear),
            min_filter: u32::from(way.linear),
            mipmap_mode: u32::from(setup.mip_linear),
            address_mode_u: mode(way.address[0]),
            address_mode_v: mode(way.address[1]),
            address_mode_w: 0,
            mip_lod_bias: setup.bias,
            anisotropy_enable: 0,
            max_anisotropy: 1.0,
            compare_enable: 0,
            compare_op: 0,
            min_lod: setup.min_lod,
            max_lod: setup.max_lod,
            border_color: 0,
            unnormalized_coordinates: 0,
        };
        check!((f.create_sampler)(device, &info, null(), sampler));
    }

    // each texture in a set of its own
    let mut set_layouts = [0u64; 2];
    for (set_layout, binding) in set_layouts.iter_mut().zip(BINDINGS) {
        let binding = vk::DescriptorSetLayoutBinding {
            binding,
            descriptor_type: vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            descriptor_count: 1,
            stage_flags: vk::SHADER_STAGE_FRAGMENT_BIT,
            immutable_samplers: null(),
        };
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
            s_type: vk::structure_type::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            next: null(),
            flags: 0,
            binding_count: 1,
            bindings: &binding,
        };
        check!((f.create_descriptor_set_layout)(
            device,
            &set_layout_info,
            null(),
            set_layout
        ));
    }
    let size = vk::DescriptorPoolSize {
        descriptor_type: vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        descriptor_count: 2,
    };
    let pool_info = vk::DescriptorPoolCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        max_sets: 2,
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
        descriptor_set_count: 2,
        set_layouts: set_layouts.as_ptr(),
    };
    let mut sets = [0u64; 2];
    check!((f.allocate_descriptor_sets)(
        device,
        &set_info,
        sets.as_mut_ptr()
    ));
    for i in 0..2 {
        let info = vk::DescriptorImageInfo {
            sampler: samplers[i],
            image_view: textures[i].2,
            image_layout: 5,
        };
        let write = vk::WriteDescriptorSet {
            s_type: vk::structure_type::WRITE_DESCRIPTOR_SET,
            next: null(),
            dst_set: sets[i],
            dst_binding: BINDINGS[i],
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            image_info: std::ptr::from_ref(&info).cast(),
            buffer_info: null(),
            texel_buffer_view: null(),
        };
        unsafe { (f.update_descriptor_sets)(device, 1, &write, 0, null()) };
    }

    let attachment = vk::AttachmentDescription {
        flags: 0,
        format,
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
        attachments: &target.2,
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
        set_layout_count: 2,
        set_layouts: set_layouts.as_ptr(),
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
        create_module(gpu, &read_shader("textured_vert")?)?,
        create_module(gpu, &read_shader(setup.fragment)?)?,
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
    let vertex_input = vk::PipelineVertexInputStateCreateInfo {
        s_type: vk::structure_type::PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 0,
        bindings: null(),
        attribute_count: 0,
        attributes: null(),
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
        width: setup.viewport as f32,
        height: setup.viewport as f32,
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
        dynamic: null(),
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
    let region = |buffer_offset, level, side| vk::BufferImageCopy {
        buffer_offset,
        row_length: 0,
        image_height: 0,
        subresource: [1, level, 0, 1],
        offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: side,
            height: side,
            depth: 1,
        },
    };
    let clear = [[0u32; 4]];
    let pass_begin = vk::RenderPassBeginInfo {
        s_type: vk::structure_type::RENDER_PASS_BEGIN_INFO,
        next: null(),
        render_pass: pass,
        framebuffer,
        render_area: whole,
        clear_value_count: 1,
        clear_values: clear.as_ptr(),
    };
    unsafe {
        for (i, texture) in textures.iter().enumerate() {
            for level in 0..setup.levels {
                let at = i * texels + setup.start(level);
                let from = region(at as u64 * 4, level, setup.level_side(level));
                (f.cmd_copy_buffer_to_image)(commands, staging.buffer, texture.0, 7, 1, &from);
            }
        }
        (f.cmd_begin_render_pass)(commands, &pass_begin, 0);
        (f.cmd_bind_pipeline)(commands, vk::PIPELINE_BIND_POINT_GRAPHICS, pipeline);
        (f.cmd_bind_descriptor_sets)(
            commands,
            vk::PIPELINE_BIND_POINT_GRAPHICS,
            layout,
            0,
            2,
            sets.as_ptr(),
            0,
            null(),
        );
        (f.cmd_draw)(commands, 3, 1, 0, 0);
        (f.cmd_end_render_pass)(commands);
        let all = region(0, 0, SIZE);
        (f.cmd_copy_image_to_buffer)(commands, target.0, 6, readback.buffer, 1, &all);
    }
    check!((f.end_command_buffer)(commands));

    let mut wrong = 0;
    // the same commands twice; only the texels change
    for seeds in [[1, 2], [3, 4]] {
        let words = mapped(staging.data, 2 * texels);
        for (i, words) in words.chunks_mut(texels).enumerate() {
            for level in 0..setup.levels {
                let side = setup.level_side(level);
                let words = &mut words[setup.start(level)..][..(side * side) as usize];
                for (at, word) in words.iter_mut().enumerate() {
                    *word = texel(level_seed(seeds[i], level), at as u32);
                }
            }
        }
        mapped(readback.data, PIXELS).fill(0);
        submit(gpu, queue, commands, vk::NULL_HANDLE)?;
        // for each texture, the two levels wanted
        let cpu = [0, 1].map(|i| {
            setup.want.map(|level| {
                on_cpu(
                    level_seed(seeds[i], level),
                    ways[i],
                    setup.level_side(level),
                )
            })
        });
        // the hardware weighs texels in 256ths
        let slack = if ways.iter().any(|w| w.linear) {
            2.0
        } else {
            1.0
        };
        let pixels = mapped(readback.data, PIXELS);
        wrong += (0..PIXELS)
            .step_by(step)
            .filter(|&i| {
                let (x, y) = (i as u32 % SIZE, i as u32 / SIZE);
                if x >= setup.viewport || y >= setup.viewport {
                    return pixels[i] != 0; // as cleared
                }
                let at = |p: u32| (p as f32 + 0.5) / setup.viewport as f32 * 1.5 - 0.25;
                let (u, v) = (at(x), at(y));
                let mean = |t: &[Texture; 2], u, v| {
                    let (near, far) = (t[0].sample(u, v), t[1].sample(u, v));
                    [0, 1, 2, 3].map(|c| (near[c] + far[c]) * 0.5)
                };
                let (a, b) = (mean(&cpu[0], u, v), mean(&cpu[1], v, u));
                let got = pixels[i].to_le_bytes();
                (0..4).any(|c| {
                    let want = (a[c] * 0.5 + b[c] * 0.5) * 255.0;
                    (f32::from(got[c]) - want).abs() > slack
                })
            })
            .count();
    }

    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        (f.destroy_pipeline)(device, pipeline, null());
        for module in modules {
            (f.destroy_shader_module)(device, module, null());
        }
        (f.destroy_pipeline_layout)(device, layout, null());
        (f.destroy_descriptor_pool)(device, pool, null());
        for set_layout in set_layouts {
            (f.destroy_descriptor_set_layout)(device, set_layout, null());
        }
        (f.destroy_framebuffer)(device, framebuffer, null());
        (f.destroy_render_pass)(device, pass, null());
        for sampler in samplers {
            (f.destroy_sampler)(device, sampler, null());
        }
        for (image, memory, view) in textures.into_iter().chain([target]) {
            (f.destroy_image_view)(device, view, null());
            (f.destroy_image)(device, image, null());
            (f.free_memory)(device, memory, null());
        }
    }
    for buffer in [&staging, &readback] {
        destroy_buffer(gpu, buffer);
    }
    Ok(wrong)
}

pub fn run(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<bool, i32> {
    let mut failed = false;
    for (name, ways) in PAIRS {
        let wrong = round(gpu, queue, command_pool, ways, Setup::PLAIN, 1)?;
        println!("{:<12} {wrong} pixels wrong", format!("tex-{name}"));
        failed |= wrong != 0;
    }
    for (name, setup) in mip_setups() {
        let wrong = round(gpu, queue, command_pool, PAIRS[0].1, setup, 1)?;
        println!("{name:<12} {wrong} pixels wrong");
        failed |= wrong != 0;
    }
    Ok(failed)
}

/// One round for the recycling test, checking a sample of the pixels.
pub fn recycle(gpu: &Gpu, queue: *mut c_void, command_pool: u64, n: usize) -> Result<usize, i32> {
    let (_, ways) = PAIRS[n % PAIRS.len()];
    let setup = if n.is_multiple_of(2) {
        Setup::PLAIN
    } else {
        MIPPED
    };
    round(gpu, queue, command_pool, ways, setup, 97)
}
