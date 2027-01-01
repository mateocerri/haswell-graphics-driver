//! The Vulkan declarations used, laid out as in the Khronos headers. The sizes
//! and offsets asserted at the end were printed by a C program from them.

use std::ffi::{c_char, c_void};
use std::mem::{offset_of, size_of};

pub type Result = i32;
pub const SUCCESS: Result = 0;
pub const NOT_READY: Result = 1;
pub const TIMEOUT: Result = 2;
pub const INCOMPLETE: Result = 5;
pub const ERROR_OUT_OF_HOST_MEMORY: Result = -1;
pub const ERROR_OUT_OF_DEVICE_MEMORY: Result = -2;
pub const ERROR_INITIALIZATION_FAILED: Result = -3;
pub const ERROR_DEVICE_LOST: Result = -4;
pub const ERROR_EXTENSION_NOT_PRESENT: Result = -7;
pub const ERROR_FEATURE_NOT_PRESENT: Result = -8;
pub const ERROR_FORMAT_NOT_SUPPORTED: Result = -11;
pub const ERROR_UNKNOWN: Result = -13;

pub const API_VERSION_1_0: u32 = 1 << 22;
/// VK_API_VERSION_MAJOR and VK_API_VERSION_MINOR.
pub const fn api_version_major(version: u32) -> u32 {
    (version >> 22) & 0x7F
}
pub const fn api_version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3FF
}
pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const DESCRIPTOR_TYPE_UNIFORM_BUFFER: u32 = 6;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const QUEUE_GRAPHICS_BIT: u32 = 1;
pub const QUEUE_COMPUTE_BIT: u32 = 2;
pub const QUEUE_TRANSFER_BIT: u32 = 4;
/// Device local, host visible, coherent and cached.
pub const MEMORY_PROPERTY_ALL: u32 = 0xF;
pub const MEMORY_HEAP_DEVICE_LOCAL_BIT: u32 = 1;
pub const FENCE_CREATE_SIGNALED_BIT: u32 = 1;
pub const BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
pub const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const TRUE: u32 = 1;
pub const FORMAT_R8G8B8A8_UNORM: u32 = 37;
pub const FORMAT_B8G8R8A8_UNORM: u32 = 44;
pub const FORMAT_R32_SFLOAT: u32 = 100;
pub const FORMAT_D32_SFLOAT: u32 = 126;
pub const FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT: u32 = 0x200;
pub const DYNAMIC_STATE_BLEND_CONSTANTS: u32 = 4;
pub const DYNAMIC_STATE_STENCIL_COMPARE_MASK: u32 = 6;
pub const DYNAMIC_STATE_STENCIL_WRITE_MASK: u32 = 7;
pub const DYNAMIC_STATE_STENCIL_REFERENCE: u32 = 8;
pub const FORMAT_D16_UNORM: u32 = 124;
pub const FORMAT_D32_SFLOAT_S8_UINT: u32 = 130;
pub const FORMAT_R32G32_SFLOAT: u32 = 103;
pub const FORMAT_R32G32B32_SFLOAT: u32 = 106;
pub const FORMAT_R32G32B32A32_SFLOAT: u32 = 109;
pub const SHADER_STAGE_VERTEX_BIT: u32 = 1;
pub const SHADER_STAGE_FRAGMENT_BIT: u32 = 0x10;
pub const PIPELINE_BIND_POINT_GRAPHICS: u32 = 0;
pub const PRIMITIVE_TOPOLOGY_LINE_LIST: u32 = 1;
pub const PRIMITIVE_TOPOLOGY_LINE_STRIP: u32 = 2;
pub const PRIMITIVE_TOPOLOGY_TRIANGLE_LIST: u32 = 3;
pub const PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: u32 = 4;
pub const PRIMITIVE_TOPOLOGY_TRIANGLE_FAN: u32 = 5;
pub const ATTACHMENT_LOAD_OP_CLEAR: u32 = 1;
pub const DYNAMIC_STATE_VIEWPORT: u32 = 0;
pub const DYNAMIC_STATE_SCISSOR: u32 = 1;
pub const IMAGE_TYPE_2D: u32 = 1;
pub const IMAGE_USAGE_TRANSFER_SRC_BIT: u32 = 1;
pub const IMAGE_USAGE_COLOR_ATTACHMENT_BIT: u32 = 0x10;
pub const FORMAT_FEATURE_COLOR_ATTACHMENT_BIT: u32 = 0x80;
pub const FORMAT_FEATURE_VERTEX_BUFFER_BIT: u32 = 0x40;
pub const WHOLE_SIZE: u64 = !0;
pub const NULL_HANDLE: u64 = 0;
/// What the loader expects at the start of a dispatchable object.
pub const LOADER_MAGIC: usize = 0x01CD_C0DE;

/// sType values the test program needs.
pub mod structure_type {
    pub const APPLICATION_INFO: u32 = 0;
    pub const INSTANCE_CREATE_INFO: u32 = 1;
    pub const DEVICE_QUEUE_CREATE_INFO: u32 = 2;
    pub const DEVICE_CREATE_INFO: u32 = 3;
    pub const SUBMIT_INFO: u32 = 4;
    pub const MEMORY_ALLOCATE_INFO: u32 = 5;
    pub const FENCE_CREATE_INFO: u32 = 8;
    pub const BUFFER_CREATE_INFO: u32 = 12;
    pub const SHADER_MODULE_CREATE_INFO: u32 = 16;
    pub const PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
    pub const COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
    pub const PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
    pub const DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
    pub const DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
    pub const DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
    pub const WRITE_DESCRIPTOR_SET: u32 = 35;
    pub const COMMAND_POOL_CREATE_INFO: u32 = 39;
    pub const COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
    pub const COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
    pub const IMAGE_CREATE_INFO: u32 = 14;
    pub const IMAGE_VIEW_CREATE_INFO: u32 = 15;
    pub const PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO: u32 = 19;
    pub const PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO: u32 = 20;
    pub const PIPELINE_VIEWPORT_STATE_CREATE_INFO: u32 = 22;
    pub const PIPELINE_RASTERIZATION_STATE_CREATE_INFO: u32 = 23;
    pub const PIPELINE_MULTISAMPLE_STATE_CREATE_INFO: u32 = 24;
    pub const PIPELINE_COLOR_BLEND_STATE_CREATE_INFO: u32 = 26;
    pub const GRAPHICS_PIPELINE_CREATE_INFO: u32 = 28;
    pub const FRAMEBUFFER_CREATE_INFO: u32 = 37;
    pub const RENDER_PASS_CREATE_INFO: u32 = 38;
    pub const RENDER_PASS_BEGIN_INFO: u32 = 43;
}

#[repr(C)]
pub struct InstanceCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub application_info: *const c_void,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
}

#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub queue_priorities: *const f32,
}

#[repr(C)]
pub struct DeviceCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub queue_create_info_count: u32,
    pub queue_create_infos: *const DeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub enabled_extension_names: *const *const c_char,
    pub enabled_features: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryType {
    pub property_flags: u32,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryHeap {
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
pub struct PhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [MemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [MemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QueueFamilyProperties {
    pub queue_flags: u32,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: [u32; 3],
}

#[repr(C)]
pub struct MemoryAllocateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct BufferCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
}

#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub code_size: usize,
    pub code: *const u32,
}

#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: u32,
    pub immutable_samplers: *const u64,
}

#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub bindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct PushConstantRange {
    pub stage_flags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub set_layout_count: u32,
    pub set_layouts: *const u64,
    pub push_constant_range_count: u32,
    pub push_constant_ranges: *const PushConstantRange,
}

#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: u64,
    pub name: *const c_char,
    pub specialization_info: *const SpecializationInfo,
}

#[repr(C)]
pub struct SpecializationMapEntry {
    pub constant_id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
pub struct SpecializationInfo {
    pub map_entry_count: u32,
    pub map_entries: *const SpecializationMapEntry,
    pub data_size: usize,
    pub data: *const c_void,
}

#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: u64,
    pub base_pipeline_handle: u64,
    pub base_pipeline_index: i32,
}

#[repr(C)]
pub struct DescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub pool_sizes: *const DescriptorPoolSize,
}

#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub descriptor_pool: u64,
    pub descriptor_set_count: u32,
    pub set_layouts: *const u64,
}

#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: u64,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct WriteDescriptorSet {
    pub s_type: u32,
    pub next: *const c_void,
    pub dst_set: u64,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub image_info: *const c_void,
    pub buffer_info: *const DescriptorBufferInfo,
    pub texel_buffer_view: *const u64,
}

#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub command_pool: u64,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub inheritance_info: *const c_void,
}

#[repr(C)]
pub struct SubmitInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub wait_semaphore_count: u32,
    pub wait_semaphores: *const u64,
    pub wait_dst_stage_mask: *const u32,
    pub command_buffer_count: u32,
    pub command_buffers: *const *mut c_void,
    pub signal_semaphore_count: u32,
    pub signal_semaphores: *const u64,
}

#[repr(C)]
pub struct FenceCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
}

/// Fields of VkPhysicalDeviceProperties, which is mostly limits left at zero.
pub mod properties {
    pub const SIZE: usize = 824;
    pub const LIMITS_MAXUNIFORMBUFFERRANGE: usize = 320;
    pub const LIMITS_MAXPERSTAGEDESCRIPTORUNIFORMBUFFERS: usize = 368;
    pub const LIMITS_MAXDESCRIPTORSETUNIFORMBUFFERS: usize = 396;
    pub const LIMITS_MAXDESCRIPTORSETUNIFORMBUFFERSDYNAMIC: usize = 400;
    pub const LIMITS_MINUNIFORMBUFFEROFFSETALIGNMENT: usize = 616;
    pub const LIMITS_MAXIMAGEDIMENSION1D: usize = 296;
    pub const LIMITS_MAXIMAGEDIMENSION2D: usize = 300;
    pub const LIMITS_MAXFRAMEBUFFERWIDTH: usize = 660;
    pub const LIMITS_MAXFRAMEBUFFERHEIGHT: usize = 664;
    pub const LIMITS_MAXFRAMEBUFFERLAYERS: usize = 668;
    pub const LIMITS_FRAMEBUFFERCOLORSAMPLECOUNTS: usize = 672;
    pub const LIMITS_MAXCOLORATTACHMENTS: usize = 688;
    pub const LIMITS_MAXVIEWPORTS: usize = 572;
    pub const LIMITS_MAXVIEWPORTDIMENSIONS: usize = 576;
    pub const LIMITS_VIEWPORTBOUNDSRANGE: usize = 584;
    pub const LIMITS_MAXVERTEXINPUTATTRIBUTES: usize = 424;
    pub const LIMITS_MAXVERTEXINPUTBINDINGS: usize = 428;
    pub const LIMITS_MAXVERTEXINPUTATTRIBUTEOFFSET: usize = 432;
    pub const LIMITS_MAXVERTEXINPUTBINDINGSTRIDE: usize = 436;
    pub const LIMITS_MAXVERTEXOUTPUTCOMPONENTS: usize = 440;
    pub const LIMITS_MAXFRAGMENTINPUTCOMPONENTS: usize = 496;
    pub const LIMITS_MAXFRAGMENTOUTPUTATTACHMENTS: usize = 500;
    pub const LIMITS_MAXDRAWINDEXEDINDEXVALUE: usize = 556;
    pub const LIMITS_MAXDRAWINDIRECTCOUNT: usize = 560;
    pub const LIMITS_LINEWIDTHRANGE: usize = 748;
    pub const LIMITS_POINTSIZERANGE: usize = 740;
    pub const FEATURES_SIZE: usize = 220;
    pub const IMAGE_FORMAT_PROPERTIES_SIZE: usize = 32;
    pub const APIVERSION: usize = 0;
    pub const DRIVERVERSION: usize = 4;
    pub const VENDORID: usize = 8;
    pub const DEVICEID: usize = 12;
    pub const DEVICETYPE: usize = 16;
    pub const DEVICENAME: usize = 20;
    pub const LIMITS_MAXSTORAGEBUFFERRANGE: usize = 324;
    pub const LIMITS_MAXMEMORYALLOCATIONCOUNT: usize = 332;
    pub const LIMITS_MAXSAMPLERALLOCATIONCOUNT: usize = 336;
    pub const LIMITS_MAXBOUNDDESCRIPTORSETS: usize = 360;
    pub const LIMITS_MAXPERSTAGEDESCRIPTORSTORAGEBUFFERS: usize = 372;
    pub const LIMITS_MAXDESCRIPTORSETSTORAGEBUFFERS: usize = 404;
    pub const LIMITS_MAXDESCRIPTORSETSTORAGEBUFFERSDYNAMIC: usize = 408;
    pub const LIMITS_MAXPERSTAGERESOURCES: usize = 388;
    pub const LIMITS_MAXPUSHCONSTANTSSIZE: usize = 328;
    pub const LIMITS_MAXCOMPUTEWORKGROUPCOUNT: usize = 516;
    pub const LIMITS_MAXCOMPUTEWORKGROUPSIZE: usize = 532;
    pub const LIMITS_MAXCOMPUTEWORKGROUPINVOCATIONS: usize = 528;
    pub const LIMITS_MAXCOMPUTESHAREDMEMORYSIZE: usize = 512;
    pub const LIMITS_MINMEMORYMAPALIGNMENT: usize = 600;
    pub const LIMITS_MINSTORAGEBUFFEROFFSETALIGNMENT: usize = 624;
    pub const LIMITS_NONCOHERENTATOMSIZE: usize = 792;
}

/* ---- graphics: generated with sizes and offsets printed from the headers ---- */

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Extent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Offset3D {
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Rect2D {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub image_type: u32,
    pub format: u32,
    pub extent: Extent3D,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub tiling: u32,
    pub usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
    pub initial_layout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageViewCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub image: u64,
    pub view_type: u32,
    pub format: u32,
    pub components: [u32; 4],
    pub subresource_range: [u32; 5],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttachmentDescription {
    pub flags: u32,
    pub format: u32,
    pub samples: u32,
    pub load_op: u32,
    pub store_op: u32,
    pub stencil_load_op: u32,
    pub stencil_store_op: u32,
    pub initial_layout: u32,
    pub final_layout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttachmentReference {
    pub attachment: u32,
    pub layout: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SubpassDescription {
    pub flags: u32,
    pub pipeline_bind_point: u32,
    pub input_attachment_count: u32,
    pub input_attachments: *const AttachmentReference,
    pub color_attachment_count: u32,
    pub color_attachments: *const AttachmentReference,
    pub resolve_attachments: *const AttachmentReference,
    pub depth_stencil_attachment: *const AttachmentReference,
    pub preserve_attachment_count: u32,
    pub preserve_attachments: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RenderPassCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub attachment_count: u32,
    pub attachments: *const AttachmentDescription,
    pub subpass_count: u32,
    pub subpasses: *const SubpassDescription,
    pub dependency_count: u32,
    pub dependencies: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FramebufferCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub render_pass: u64,
    pub attachment_count: u32,
    pub attachments: *const u64,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VertexInputBindingDescription {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VertexInputAttributeDescription {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineVertexInputStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub binding_count: u32,
    pub bindings: *const VertexInputBindingDescription,
    pub attribute_count: u32,
    pub attributes: *const VertexInputAttributeDescription,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineInputAssemblyStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub topology: u32,
    pub primitive_restart_enable: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineViewportStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub viewport_count: u32,
    pub viewports: *const Viewport,
    pub scissor_count: u32,
    pub scissors: *const Rect2D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineRasterizationStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub depth_clamp_enable: u32,
    pub rasterizer_discard_enable: u32,
    pub polygon_mode: u32,
    pub cull_mode: u32,
    pub front_face: u32,
    pub depth_bias_enable: u32,
    pub depth_bias_constant: f32,
    pub depth_bias_clamp: f32,
    pub depth_bias_slope: f32,
    pub line_width: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineMultisampleStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub rasterization_samples: u32,
    pub sample_shading_enable: u32,
    pub min_sample_shading: f32,
    pub sample_mask: *const u32,
    pub alpha_to_coverage_enable: u32,
    pub alpha_to_one_enable: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineDepthStencilStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub depth_test_enable: u32,
    pub depth_write_enable: u32,
    pub depth_compare_op: u32,
    pub depth_bounds_test_enable: u32,
    pub stencil_test_enable: u32,
    pub front: [u32; 7],
    pub back: [u32; 7],
    pub min_depth_bounds: f32,
    pub max_depth_bounds: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineColorBlendAttachmentState {
    pub blend_enable: u32,
    pub src_color: u32,
    pub dst_color: u32,
    pub color_op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub alpha_op: u32,
    pub color_write_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineColorBlendStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub logic_op_enable: u32,
    pub logic_op: u32,
    pub attachment_count: u32,
    pub attachments: *const PipelineColorBlendAttachmentState,
    pub blend_constants: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct PipelineDynamicStateCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub state_count: u32,
    pub states: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GraphicsPipelineCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub stage_count: u32,
    pub stages: *const PipelineShaderStageCreateInfo,
    pub vertex_input: *const PipelineVertexInputStateCreateInfo,
    pub input_assembly: *const PipelineInputAssemblyStateCreateInfo,
    pub tessellation: *const c_void,
    pub viewport: *const PipelineViewportStateCreateInfo,
    pub rasterization: *const PipelineRasterizationStateCreateInfo,
    pub multisample: *const PipelineMultisampleStateCreateInfo,
    pub depth_stencil: *const PipelineDepthStencilStateCreateInfo,
    pub color_blend: *const PipelineColorBlendStateCreateInfo,
    pub dynamic: *const PipelineDynamicStateCreateInfo,
    pub layout: u64,
    pub render_pass: u64,
    pub subpass: u32,
    pub base_handle: u64,
    pub base_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RenderPassBeginInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub render_pass: u64,
    pub framebuffer: u64,
    pub render_area: Rect2D,
    pub clear_value_count: u32,
    pub clear_values: *const [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferImageCopy {
    pub buffer_offset: u64,
    pub row_length: u32,
    pub image_height: u32,
    pub subresource: [u32; 4],
    pub offset: Offset3D,
    pub extent: Extent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BufferCopy {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SubresourceLayout {
    pub offset: u64,
    pub size: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub depth_pitch: u64,
}

const _: () = {
    assert!(size_of::<Extent3D>() == 12);
    assert!(offset_of!(Extent3D, width) == 0);
    assert!(offset_of!(Extent3D, height) == 4);
    assert!(offset_of!(Extent3D, depth) == 8);
    assert!(size_of::<Offset3D>() == 12);
    assert!(offset_of!(Offset3D, x) == 0);
    assert!(offset_of!(Offset3D, y) == 4);
    assert!(offset_of!(Offset3D, z) == 8);
    assert!(size_of::<Rect2D>() == 16);
    assert!(offset_of!(Rect2D, x) == 0);
    assert!(offset_of!(Rect2D, y) == 4);
    assert!(offset_of!(Rect2D, width) == 8);
    assert!(offset_of!(Rect2D, height) == 12);
    assert!(size_of::<Viewport>() == 24);
    assert!(offset_of!(Viewport, x) == 0);
    assert!(offset_of!(Viewport, y) == 4);
    assert!(offset_of!(Viewport, width) == 8);
    assert!(offset_of!(Viewport, height) == 12);
    assert!(offset_of!(Viewport, min_depth) == 16);
    assert!(offset_of!(Viewport, max_depth) == 20);
    assert!(size_of::<ImageCreateInfo>() == 88);
    assert!(offset_of!(ImageCreateInfo, s_type) == 0);
    assert!(offset_of!(ImageCreateInfo, next) == 8);
    assert!(offset_of!(ImageCreateInfo, flags) == 16);
    assert!(offset_of!(ImageCreateInfo, image_type) == 20);
    assert!(offset_of!(ImageCreateInfo, format) == 24);
    assert!(offset_of!(ImageCreateInfo, extent) == 28);
    assert!(offset_of!(ImageCreateInfo, mip_levels) == 40);
    assert!(offset_of!(ImageCreateInfo, array_layers) == 44);
    assert!(offset_of!(ImageCreateInfo, samples) == 48);
    assert!(offset_of!(ImageCreateInfo, tiling) == 52);
    assert!(offset_of!(ImageCreateInfo, usage) == 56);
    assert!(offset_of!(ImageCreateInfo, sharing_mode) == 60);
    assert!(offset_of!(ImageCreateInfo, queue_family_index_count) == 64);
    assert!(offset_of!(ImageCreateInfo, queue_family_indices) == 72);
    assert!(offset_of!(ImageCreateInfo, initial_layout) == 80);
    assert!(size_of::<ImageViewCreateInfo>() == 80);
    assert!(offset_of!(ImageViewCreateInfo, s_type) == 0);
    assert!(offset_of!(ImageViewCreateInfo, next) == 8);
    assert!(offset_of!(ImageViewCreateInfo, flags) == 16);
    assert!(offset_of!(ImageViewCreateInfo, image) == 24);
    assert!(offset_of!(ImageViewCreateInfo, view_type) == 32);
    assert!(offset_of!(ImageViewCreateInfo, format) == 36);
    assert!(offset_of!(ImageViewCreateInfo, components) == 40);
    assert!(offset_of!(ImageViewCreateInfo, subresource_range) == 56);
    assert!(size_of::<AttachmentDescription>() == 36);
    assert!(offset_of!(AttachmentDescription, flags) == 0);
    assert!(offset_of!(AttachmentDescription, format) == 4);
    assert!(offset_of!(AttachmentDescription, samples) == 8);
    assert!(offset_of!(AttachmentDescription, load_op) == 12);
    assert!(offset_of!(AttachmentDescription, store_op) == 16);
    assert!(offset_of!(AttachmentDescription, stencil_load_op) == 20);
    assert!(offset_of!(AttachmentDescription, stencil_store_op) == 24);
    assert!(offset_of!(AttachmentDescription, initial_layout) == 28);
    assert!(offset_of!(AttachmentDescription, final_layout) == 32);
    assert!(size_of::<AttachmentReference>() == 8);
    assert!(offset_of!(AttachmentReference, attachment) == 0);
    assert!(offset_of!(AttachmentReference, layout) == 4);
    assert!(size_of::<SubpassDescription>() == 72);
    assert!(offset_of!(SubpassDescription, flags) == 0);
    assert!(offset_of!(SubpassDescription, pipeline_bind_point) == 4);
    assert!(offset_of!(SubpassDescription, input_attachment_count) == 8);
    assert!(offset_of!(SubpassDescription, input_attachments) == 16);
    assert!(offset_of!(SubpassDescription, color_attachment_count) == 24);
    assert!(offset_of!(SubpassDescription, color_attachments) == 32);
    assert!(offset_of!(SubpassDescription, resolve_attachments) == 40);
    assert!(offset_of!(SubpassDescription, depth_stencil_attachment) == 48);
    assert!(offset_of!(SubpassDescription, preserve_attachment_count) == 56);
    assert!(offset_of!(SubpassDescription, preserve_attachments) == 64);
    assert!(size_of::<RenderPassCreateInfo>() == 64);
    assert!(offset_of!(RenderPassCreateInfo, s_type) == 0);
    assert!(offset_of!(RenderPassCreateInfo, next) == 8);
    assert!(offset_of!(RenderPassCreateInfo, flags) == 16);
    assert!(offset_of!(RenderPassCreateInfo, attachment_count) == 20);
    assert!(offset_of!(RenderPassCreateInfo, attachments) == 24);
    assert!(offset_of!(RenderPassCreateInfo, subpass_count) == 32);
    assert!(offset_of!(RenderPassCreateInfo, subpasses) == 40);
    assert!(offset_of!(RenderPassCreateInfo, dependency_count) == 48);
    assert!(offset_of!(RenderPassCreateInfo, dependencies) == 56);
    assert!(size_of::<FramebufferCreateInfo>() == 64);
    assert!(offset_of!(FramebufferCreateInfo, s_type) == 0);
    assert!(offset_of!(FramebufferCreateInfo, next) == 8);
    assert!(offset_of!(FramebufferCreateInfo, flags) == 16);
    assert!(offset_of!(FramebufferCreateInfo, render_pass) == 24);
    assert!(offset_of!(FramebufferCreateInfo, attachment_count) == 32);
    assert!(offset_of!(FramebufferCreateInfo, attachments) == 40);
    assert!(offset_of!(FramebufferCreateInfo, width) == 48);
    assert!(offset_of!(FramebufferCreateInfo, height) == 52);
    assert!(offset_of!(FramebufferCreateInfo, layers) == 56);
    assert!(size_of::<VertexInputBindingDescription>() == 12);
    assert!(offset_of!(VertexInputBindingDescription, binding) == 0);
    assert!(offset_of!(VertexInputBindingDescription, stride) == 4);
    assert!(offset_of!(VertexInputBindingDescription, input_rate) == 8);
    assert!(size_of::<VertexInputAttributeDescription>() == 16);
    assert!(offset_of!(VertexInputAttributeDescription, location) == 0);
    assert!(offset_of!(VertexInputAttributeDescription, binding) == 4);
    assert!(offset_of!(VertexInputAttributeDescription, format) == 8);
    assert!(offset_of!(VertexInputAttributeDescription, offset) == 12);
    assert!(size_of::<PipelineVertexInputStateCreateInfo>() == 48);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, binding_count) == 20);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, bindings) == 24);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, attribute_count) == 32);
    assert!(offset_of!(PipelineVertexInputStateCreateInfo, attributes) == 40);
    assert!(size_of::<PipelineInputAssemblyStateCreateInfo>() == 32);
    assert!(offset_of!(PipelineInputAssemblyStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineInputAssemblyStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineInputAssemblyStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineInputAssemblyStateCreateInfo, topology) == 20);
    assert!(
        offset_of!(
            PipelineInputAssemblyStateCreateInfo,
            primitive_restart_enable
        ) == 24
    );
    assert!(size_of::<PipelineViewportStateCreateInfo>() == 48);
    assert!(offset_of!(PipelineViewportStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineViewportStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineViewportStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineViewportStateCreateInfo, viewport_count) == 20);
    assert!(offset_of!(PipelineViewportStateCreateInfo, viewports) == 24);
    assert!(offset_of!(PipelineViewportStateCreateInfo, scissor_count) == 32);
    assert!(offset_of!(PipelineViewportStateCreateInfo, scissors) == 40);
    assert!(size_of::<PipelineRasterizationStateCreateInfo>() == 64);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, depth_clamp_enable) == 20);
    assert!(
        offset_of!(
            PipelineRasterizationStateCreateInfo,
            rasterizer_discard_enable
        ) == 24
    );
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, polygon_mode) == 28);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, cull_mode) == 32);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, front_face) == 36);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, depth_bias_enable) == 40);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, depth_bias_constant) == 44);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, depth_bias_clamp) == 48);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, depth_bias_slope) == 52);
    assert!(offset_of!(PipelineRasterizationStateCreateInfo, line_width) == 56);
    assert!(size_of::<PipelineMultisampleStateCreateInfo>() == 48);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, rasterization_samples) == 20);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, sample_shading_enable) == 24);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, min_sample_shading) == 28);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, sample_mask) == 32);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, alpha_to_coverage_enable) == 40);
    assert!(offset_of!(PipelineMultisampleStateCreateInfo, alpha_to_one_enable) == 44);
    assert!(size_of::<PipelineDepthStencilStateCreateInfo>() == 104);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, depth_test_enable) == 20);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, depth_write_enable) == 24);
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, depth_compare_op) == 28);
    assert!(
        offset_of!(
            PipelineDepthStencilStateCreateInfo,
            depth_bounds_test_enable
        ) == 32
    );
    assert!(offset_of!(PipelineDepthStencilStateCreateInfo, stencil_test_enable) == 36);
    assert!(size_of::<PipelineColorBlendAttachmentState>() == 32);
    assert!(offset_of!(PipelineColorBlendAttachmentState, blend_enable) == 0);
    assert!(offset_of!(PipelineColorBlendAttachmentState, src_color) == 4);
    assert!(offset_of!(PipelineColorBlendAttachmentState, dst_color) == 8);
    assert!(offset_of!(PipelineColorBlendAttachmentState, color_op) == 12);
    assert!(offset_of!(PipelineColorBlendAttachmentState, src_alpha) == 16);
    assert!(offset_of!(PipelineColorBlendAttachmentState, dst_alpha) == 20);
    assert!(offset_of!(PipelineColorBlendAttachmentState, alpha_op) == 24);
    assert!(offset_of!(PipelineColorBlendAttachmentState, color_write_mask) == 28);
    assert!(size_of::<PipelineColorBlendStateCreateInfo>() == 56);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, logic_op_enable) == 20);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, logic_op) == 24);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, attachment_count) == 28);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, attachments) == 32);
    assert!(offset_of!(PipelineColorBlendStateCreateInfo, blend_constants) == 40);
    assert!(size_of::<PipelineDynamicStateCreateInfo>() == 32);
    assert!(offset_of!(PipelineDynamicStateCreateInfo, s_type) == 0);
    assert!(offset_of!(PipelineDynamicStateCreateInfo, next) == 8);
    assert!(offset_of!(PipelineDynamicStateCreateInfo, flags) == 16);
    assert!(offset_of!(PipelineDynamicStateCreateInfo, state_count) == 20);
    assert!(offset_of!(PipelineDynamicStateCreateInfo, states) == 24);
    assert!(size_of::<GraphicsPipelineCreateInfo>() == 144);
    assert!(offset_of!(GraphicsPipelineCreateInfo, s_type) == 0);
    assert!(offset_of!(GraphicsPipelineCreateInfo, next) == 8);
    assert!(offset_of!(GraphicsPipelineCreateInfo, flags) == 16);
    assert!(offset_of!(GraphicsPipelineCreateInfo, stage_count) == 20);
    assert!(offset_of!(GraphicsPipelineCreateInfo, stages) == 24);
    assert!(offset_of!(GraphicsPipelineCreateInfo, vertex_input) == 32);
    assert!(offset_of!(GraphicsPipelineCreateInfo, input_assembly) == 40);
    assert!(offset_of!(GraphicsPipelineCreateInfo, tessellation) == 48);
    assert!(offset_of!(GraphicsPipelineCreateInfo, viewport) == 56);
    assert!(offset_of!(GraphicsPipelineCreateInfo, rasterization) == 64);
    assert!(offset_of!(GraphicsPipelineCreateInfo, multisample) == 72);
    assert!(offset_of!(GraphicsPipelineCreateInfo, depth_stencil) == 80);
    assert!(offset_of!(GraphicsPipelineCreateInfo, color_blend) == 88);
    assert!(offset_of!(GraphicsPipelineCreateInfo, dynamic) == 96);
    assert!(offset_of!(GraphicsPipelineCreateInfo, layout) == 104);
    assert!(offset_of!(GraphicsPipelineCreateInfo, render_pass) == 112);
    assert!(offset_of!(GraphicsPipelineCreateInfo, subpass) == 120);
    assert!(offset_of!(GraphicsPipelineCreateInfo, base_handle) == 128);
    assert!(offset_of!(GraphicsPipelineCreateInfo, base_index) == 136);
    assert!(size_of::<RenderPassBeginInfo>() == 64);
    assert!(offset_of!(RenderPassBeginInfo, s_type) == 0);
    assert!(offset_of!(RenderPassBeginInfo, next) == 8);
    assert!(offset_of!(RenderPassBeginInfo, render_pass) == 16);
    assert!(offset_of!(RenderPassBeginInfo, framebuffer) == 24);
    assert!(offset_of!(RenderPassBeginInfo, render_area) == 32);
    assert!(offset_of!(RenderPassBeginInfo, clear_value_count) == 48);
    assert!(offset_of!(RenderPassBeginInfo, clear_values) == 56);
    assert!(size_of::<BufferImageCopy>() == 56);
    assert!(offset_of!(BufferImageCopy, buffer_offset) == 0);
    assert!(offset_of!(BufferImageCopy, row_length) == 8);
    assert!(offset_of!(BufferImageCopy, image_height) == 12);
    assert!(offset_of!(BufferImageCopy, subresource) == 16);
    assert!(offset_of!(BufferImageCopy, offset) == 32);
    assert!(offset_of!(BufferImageCopy, extent) == 44);
    assert!(size_of::<BufferCopy>() == 24);
    assert!(offset_of!(BufferCopy, src_offset) == 0);
    assert!(offset_of!(BufferCopy, dst_offset) == 8);
    assert!(offset_of!(BufferCopy, size) == 16);
    assert!(size_of::<SubresourceLayout>() == 40);
    assert!(offset_of!(SubresourceLayout, offset) == 0);
    assert!(offset_of!(SubresourceLayout, size) == 8);
    assert!(offset_of!(SubresourceLayout, row_pitch) == 16);
    assert!(offset_of!(SubresourceLayout, array_pitch) == 24);
    assert!(offset_of!(SubresourceLayout, depth_pitch) == 32);
    assert!(size_of::<PhysicalDeviceMemoryProperties>() == 520);
    assert!(offset_of!(PhysicalDeviceMemoryProperties, memory_types) == 4);
    assert!(offset_of!(PhysicalDeviceMemoryProperties, memory_heap_count) == 260);
    assert!(offset_of!(PhysicalDeviceMemoryProperties, memory_heaps) == 264);
    assert!(size_of::<QueueFamilyProperties>() == 24);
    assert!(size_of::<InstanceCreateInfo>() == 64);
    assert!(offset_of!(InstanceCreateInfo, enabled_extension_count) == 48);
    assert!(size_of::<DeviceQueueCreateInfo>() == 40);
    assert!(size_of::<DeviceCreateInfo>() == 72);
    assert!(offset_of!(DeviceCreateInfo, enabled_extension_count) == 48);
    assert!(size_of::<MemoryAllocateInfo>() == 32);
    assert!(offset_of!(MemoryAllocateInfo, allocation_size) == 16);
    assert!(size_of::<BufferCreateInfo>() == 56);
    assert!(offset_of!(BufferCreateInfo, size) == 24);
    assert!(offset_of!(BufferCreateInfo, usage) == 32);
    assert!(size_of::<MemoryRequirements>() == 24);
    assert!(size_of::<ShaderModuleCreateInfo>() == 40);
    assert!(offset_of!(ShaderModuleCreateInfo, code_size) == 24);
    assert!(offset_of!(ShaderModuleCreateInfo, code) == 32);
    assert!(size_of::<DescriptorSetLayoutBinding>() == 24);
    assert!(offset_of!(DescriptorSetLayoutBinding, stage_flags) == 12);
    assert!(size_of::<DescriptorSetLayoutCreateInfo>() == 32);
    assert!(offset_of!(DescriptorSetLayoutCreateInfo, binding_count) == 20);
    assert!(offset_of!(DescriptorSetLayoutCreateInfo, bindings) == 24);
    assert!(size_of::<PushConstantRange>() == 12);
    assert!(size_of::<PipelineLayoutCreateInfo>() == 48);
    assert!(offset_of!(PipelineLayoutCreateInfo, set_layout_count) == 20);
    assert!(offset_of!(PipelineLayoutCreateInfo, set_layouts) == 24);
    assert!(offset_of!(PipelineLayoutCreateInfo, push_constant_range_count) == 32);
    assert!(offset_of!(PipelineLayoutCreateInfo, push_constant_ranges) == 40);
    assert!(size_of::<PipelineShaderStageCreateInfo>() == 48);
    assert!(offset_of!(PipelineShaderStageCreateInfo, stage) == 20);
    assert!(offset_of!(PipelineShaderStageCreateInfo, module) == 24);
    assert!(offset_of!(PipelineShaderStageCreateInfo, name) == 32);
    assert!(offset_of!(PipelineShaderStageCreateInfo, specialization_info) == 40);
    assert!(size_of::<SpecializationMapEntry>() == 16);
    assert!(size_of::<SpecializationInfo>() == 32);
    assert!(offset_of!(SpecializationInfo, map_entries) == 8);
    assert!(offset_of!(SpecializationInfo, data) == 24);
    assert!(size_of::<ComputePipelineCreateInfo>() == 96);
    assert!(offset_of!(ComputePipelineCreateInfo, stage) == 24);
    assert!(offset_of!(ComputePipelineCreateInfo, layout) == 72);
    assert!(size_of::<DescriptorPoolSize>() == 8);
    assert!(size_of::<DescriptorPoolCreateInfo>() == 40);
    assert!(offset_of!(DescriptorPoolCreateInfo, pool_sizes) == 32);
    assert!(size_of::<DescriptorSetAllocateInfo>() == 40);
    assert!(offset_of!(DescriptorSetAllocateInfo, descriptor_pool) == 16);
    assert!(offset_of!(DescriptorSetAllocateInfo, descriptor_set_count) == 24);
    assert!(offset_of!(DescriptorSetAllocateInfo, set_layouts) == 32);
    assert!(size_of::<DescriptorBufferInfo>() == 24);
    assert!(size_of::<WriteDescriptorSet>() == 64);
    assert!(offset_of!(WriteDescriptorSet, dst_set) == 16);
    assert!(offset_of!(WriteDescriptorSet, dst_binding) == 24);
    assert!(offset_of!(WriteDescriptorSet, descriptor_count) == 32);
    assert!(offset_of!(WriteDescriptorSet, descriptor_type) == 36);
    assert!(offset_of!(WriteDescriptorSet, buffer_info) == 48);
    assert!(size_of::<CommandPoolCreateInfo>() == 24);
    assert!(size_of::<CommandBufferAllocateInfo>() == 32);
    assert!(offset_of!(CommandBufferAllocateInfo, command_pool) == 16);
    assert!(offset_of!(CommandBufferAllocateInfo, command_buffer_count) == 28);
    assert!(size_of::<CommandBufferBeginInfo>() == 32);
    assert!(size_of::<SubmitInfo>() == 72);
    assert!(offset_of!(SubmitInfo, command_buffer_count) == 40);
    assert!(offset_of!(SubmitInfo, command_buffers) == 48);
    assert!(size_of::<FenceCreateInfo>() == 24);
    assert!(offset_of!(FenceCreateInfo, flags) == 16);
};

/// Entry point types, as in vulkan_core.h. Dispatchable handles are pointers
/// (`*mut c_void`), the others 64-bit integers; `VkBool32` is `u32`.
pub type PfnGetInstanceProcAddr =
    unsafe extern "system" fn(*mut c_void, *const c_char) -> *const c_void;
pub type PfnCreateInstance =
    unsafe extern "system" fn(*const InstanceCreateInfo, *const c_void, *mut *mut c_void) -> Result;
pub type PfnDestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
pub type PfnEnumeratePhysicalDevices =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> Result;
pub type PfnGetPhysicalDeviceProperties = unsafe extern "system" fn(*mut c_void, *mut c_void);
pub type PfnCreateDevice = unsafe extern "system" fn(
    *mut c_void,
    *const DeviceCreateInfo,
    *const c_void,
    *mut *mut c_void,
) -> Result;
pub type PfnDestroyDevice = unsafe extern "system" fn(*mut c_void, *const c_void);
pub type PfnGetDeviceQueue = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void);
pub type PfnAllocateMemory = unsafe extern "system" fn(
    *mut c_void,
    *const MemoryAllocateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnFreeMemory = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnMapMemory =
    unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32, *mut *mut c_void) -> Result;
pub type PfnCreateBuffer = unsafe extern "system" fn(
    *mut c_void,
    *const BufferCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyBuffer = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnGetBufferMemoryRequirements =
    unsafe extern "system" fn(*mut c_void, u64, *mut MemoryRequirements);
pub type PfnBindBufferMemory = unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> Result;
pub type PfnCreateShaderModule = unsafe extern "system" fn(
    *mut c_void,
    *const ShaderModuleCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyShaderModule = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCreateDescriptorSetLayout = unsafe extern "system" fn(
    *mut c_void,
    *const DescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnCreatePipelineLayout = unsafe extern "system" fn(
    *mut c_void,
    *const PipelineLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnCreateComputePipelines = unsafe extern "system" fn(
    *mut c_void,
    u64,
    u32,
    *const ComputePipelineCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyPipeline = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCreateDescriptorPool = unsafe extern "system" fn(
    *mut c_void,
    *const DescriptorPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyDescriptorPool = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnAllocateDescriptorSets =
    unsafe extern "system" fn(*mut c_void, *const DescriptorSetAllocateInfo, *mut u64) -> Result;
pub type PfnUpdateDescriptorSets =
    unsafe extern "system" fn(*mut c_void, u32, *const WriteDescriptorSet, u32, *const c_void);
pub type PfnCreateCommandPool = unsafe extern "system" fn(
    *mut c_void,
    *const CommandPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyCommandPool = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnAllocateCommandBuffers = unsafe extern "system" fn(
    *mut c_void,
    *const CommandBufferAllocateInfo,
    *mut *mut c_void,
) -> Result;
pub type PfnBeginCommandBuffer =
    unsafe extern "system" fn(*mut c_void, *const CommandBufferBeginInfo) -> Result;
pub type PfnEndCommandBuffer = unsafe extern "system" fn(*mut c_void) -> Result;
pub type PfnCmdBindPipeline = unsafe extern "system" fn(*mut c_void, u32, u64);
pub type PfnCmdBindDescriptorSets =
    unsafe extern "system" fn(*mut c_void, u32, u64, u32, u32, *const u64, u32, *const u32);
pub type PfnCmdPushConstants =
    unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, *const c_void);
pub type PfnCmdDispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
pub type PfnCreateFence = unsafe extern "system" fn(
    *mut c_void,
    *const FenceCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyFence = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnFreeCommandBuffers =
    unsafe extern "system" fn(*mut c_void, u64, u32, *const *mut c_void);
pub type PfnResetCommandBuffer = unsafe extern "system" fn(*mut c_void, u32) -> Result;
pub type PfnResetCommandPool = unsafe extern "system" fn(*mut c_void, u64, u32) -> Result;
pub type PfnFreeDescriptorSets =
    unsafe extern "system" fn(*mut c_void, u64, u32, *const u64) -> Result;
pub type PfnResetDescriptorPool = unsafe extern "system" fn(*mut c_void, u64, u32) -> Result;
pub type PfnQueueSubmit =
    unsafe extern "system" fn(*mut c_void, u32, *const SubmitInfo, u64) -> Result;
pub type PfnWaitForFences =
    unsafe extern "system" fn(*mut c_void, u32, *const u64, u32, u64) -> Result;

pub type PfnCreateImage = unsafe extern "system" fn(
    *mut c_void,
    *const ImageCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyImage = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnGetImageMemoryRequirements =
    unsafe extern "system" fn(*mut c_void, u64, *mut MemoryRequirements);
pub type PfnBindImageMemory = unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> Result;
pub type PfnCreateImageView = unsafe extern "system" fn(
    *mut c_void,
    *const ImageViewCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyImageView = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCreateRenderPass = unsafe extern "system" fn(
    *mut c_void,
    *const RenderPassCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyRenderPass = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCreateFramebuffer = unsafe extern "system" fn(
    *mut c_void,
    *const FramebufferCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnDestroyFramebuffer = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCreateGraphicsPipelines = unsafe extern "system" fn(
    *mut c_void,
    u64,
    u32,
    *const GraphicsPipelineCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;
pub type PfnCmdBeginRenderPass =
    unsafe extern "system" fn(*mut c_void, *const RenderPassBeginInfo, u32);
pub type PfnCmdEndRenderPass = unsafe extern "system" fn(*mut c_void);
pub type PfnCmdBindVertexBuffers =
    unsafe extern "system" fn(*mut c_void, u32, u32, *const u64, *const u64);
pub type PfnCmdDraw = unsafe extern "system" fn(*mut c_void, u32, u32, u32, u32);
pub type PfnCmdSetViewport = unsafe extern "system" fn(*mut c_void, u32, u32, *const Viewport);
pub type PfnCmdSetScissor = unsafe extern "system" fn(*mut c_void, u32, u32, *const Rect2D);
pub type PfnCmdSetStencil = unsafe extern "system" fn(*mut c_void, u32, u32);
pub type PfnCmdCopyImageToBuffer =
    unsafe extern "system" fn(*mut c_void, u64, u32, u64, u32, *const BufferImageCopy);
pub type PfnCmdCopyBuffer =
    unsafe extern "system" fn(*mut c_void, u64, u64, u32, *const BufferCopy);
pub type PfnDestroyPipelineLayout = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnCmdDrawIndexed = unsafe extern "system" fn(*mut c_void, u32, u32, u32, i32, u32);
pub type PfnCmdBindIndexBuffer = unsafe extern "system" fn(*mut c_void, u64, u64, u32);
pub type PfnCmdSetBlendConstants = unsafe extern "system" fn(*mut c_void, *const [f32; 4]);
pub type PfnDestroyDescriptorSetLayout = unsafe extern "system" fn(*mut c_void, u64, *const c_void);

/// VkImageCopy and VkImageBlit: the subresources are the aspect, level, first
/// layer and layer count.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageCopy {
    pub source_layers: [u32; 4],
    pub source: Offset3D,
    pub target_layers: [u32; 4],
    pub target: Offset3D,
    pub extent: Extent3D,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ImageBlit {
    pub source_layers: [u32; 4],
    pub source: [Offset3D; 2],
    pub target_layers: [u32; 4],
    pub target: [Offset3D; 2],
}

const _: () = {
    assert!(size_of::<ImageCopy>() == 68);
    assert!(size_of::<ImageBlit>() == 80);
};

pub type PfnCmdDrawIndirect = unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32);
pub type PfnCmdDispatchIndirect = unsafe extern "system" fn(*mut c_void, u64, u64);
pub type PfnCmdExecuteCommands = unsafe extern "system" fn(*mut c_void, u32, *const *mut c_void);
pub type PfnCmdFillBuffer = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32);
pub type PfnCmdUpdateBuffer = unsafe extern "system" fn(*mut c_void, u64, u64, u64, *const u8);
pub type PfnCmdCopyBufferToImage =
    unsafe extern "system" fn(*mut c_void, u64, u64, u32, u32, *const BufferImageCopy);
pub type PfnCmdCopyImage =
    unsafe extern "system" fn(*mut c_void, u64, u32, u64, u32, u32, *const ImageCopy);
pub type PfnCmdBlitImage =
    unsafe extern "system" fn(*mut c_void, u64, u32, u64, u32, u32, *const ImageBlit, u32);
pub type PfnCmdClearColorImage =
    unsafe extern "system" fn(*mut c_void, u64, u32, *const [f32; 4], u32, *const c_void);
pub type PfnCreateEvent =
    unsafe extern "system" fn(*mut c_void, *const c_void, *const c_void, *mut u64) -> Result;
pub type PfnDestroyEvent = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
pub type PfnGetEventStatus = unsafe extern "system" fn(*mut c_void, u64) -> Result;
pub type PfnCmdSetEvent = unsafe extern "system" fn(*mut c_void, u64, u32);

#[repr(C)]
pub struct CommandBufferInheritanceInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub render_pass: u64,
    pub subpass: u32,
    pub framebuffer: u64,
    pub occlusion_query_enable: u32,
    pub query_flags: u32,
    pub pipeline_statistics: u32,
}

const _: () = {
    assert!(size_of::<CommandBufferInheritanceInfo>() == 56);
};

#[repr(C)]
pub struct SamplerCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_mode_u: u32,
    pub address_mode_v: u32,
    pub address_mode_w: u32,
    pub mip_lod_bias: f32,
    pub anisotropy_enable: u32,
    pub max_anisotropy: f32,
    pub compare_enable: u32,
    pub compare_op: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: u32,
    pub unnormalized_coordinates: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct DescriptorImageInfo {
    pub sampler: u64,
    pub image_view: u64,
    pub image_layout: u32,
}

const _: () = {
    assert!(size_of::<SamplerCreateInfo>() == 80);
    assert!(size_of::<DescriptorImageInfo>() == 24);
};

pub const DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER: u32 = 1;
pub const FORMAT_FEATURE_SAMPLED_IMAGE_BIT: u32 = 0x1;
pub const FORMAT_FEATURE_BLIT_SRC_BIT: u32 = 0x400;
pub const FORMAT_FEATURE_BLIT_DST_BIT: u32 = 0x800;
pub const FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT: u32 = 0x1000;
pub type PfnCreateSampler = unsafe extern "system" fn(
    *mut c_void,
    *const SamplerCreateInfo,
    *const c_void,
    *mut u64,
) -> Result;

pub const IMAGE_USAGE_TRANSFER_DST_BIT: u32 = 2;

#[repr(C)]
pub struct ImageFormatProperties {
    pub max_extent: Extent3D,
    pub max_mip_levels: u32,
    pub max_array_layers: u32,
    pub sample_counts: u32,
    pub max_resource_size: u64,
}

const _: () = assert!(size_of::<ImageFormatProperties>() == 32);
pub const IMAGE_USAGE_SAMPLED_BIT: u32 = 4;
pub const IMAGE_USAGE_STORAGE_BIT: u32 = 8;
pub const IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT: u32 = 0x20;
pub const FORMAT_FEATURE_STORAGE_IMAGE_BIT: u32 = 0x2;
pub const FORMAT_R8_UNORM: u32 = 9;
pub const FORMAT_R8G8_UNORM: u32 = 16;
pub const FORMAT_R8G8B8A8_SRGB: u32 = 43;
pub const FORMAT_B8G8R8A8_SRGB: u32 = 50;
pub const FORMAT_R16G16B16A16_SFLOAT: u32 = 97;
pub const DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: u32 = 8;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC: u32 = 9;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Extent2D {
    pub width: u32,
    pub height: u32,
}

#[repr(C)]
pub struct ExtensionProperties {
    pub name: [u8; 256],
    pub spec_version: u32,
}

#[repr(C)]
pub struct Win32SurfaceCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub instance: isize,
    pub window: isize,
}

#[repr(C)]
pub struct SurfaceCapabilities {
    pub min_image_count: u32,
    pub max_image_count: u32,
    pub current_extent: Extent2D,
    pub min_image_extent: Extent2D,
    pub max_image_extent: Extent2D,
    pub max_image_array_layers: u32,
    pub supported_transforms: u32,
    pub current_transform: u32,
    pub supported_composite_alpha: u32,
    pub supported_usage_flags: u32,
}

#[repr(C)]
pub struct SwapchainCreateInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub flags: u32,
    pub surface: u64,
    pub min_image_count: u32,
    pub image_format: u32,
    pub image_color_space: u32,
    pub image_extent: Extent2D,
    pub image_array_layers: u32,
    pub image_usage: u32,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub queue_family_indices: *const u32,
    pub pre_transform: u32,
    pub composite_alpha: u32,
    pub present_mode: u32,
    pub clipped: u32,
    pub old_swapchain: u64,
}

#[repr(C)]
pub struct PresentInfo {
    pub s_type: u32,
    pub next: *const c_void,
    pub wait_semaphore_count: u32,
    pub wait_semaphores: *const u64,
    pub swapchain_count: u32,
    pub swapchains: *const u64,
    pub image_indices: *const u32,
    pub results: *mut Result,
}

const _: () = assert!(size_of::<SwapchainCreateInfo>() == 104);
const _: () = assert!(size_of::<SurfaceCapabilities>() == 52);
