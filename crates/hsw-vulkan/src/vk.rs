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
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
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
    pub const LIMITS_MAXBOUNDDESCRIPTORSETS: usize = 360;
    pub const LIMITS_MAXPERSTAGEDESCRIPTORSTORAGEBUFFERS: usize = 372;
    pub const LIMITS_MAXDESCRIPTORSETSTORAGEBUFFERS: usize = 404;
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

const _: () = {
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
