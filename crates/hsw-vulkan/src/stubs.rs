//! Entry points of Vulkan 1.0 with little or nothing to do here. Work finishes
//! before a submission returns, so semaphores order nothing that is not already
//! in order. Query pools are not implemented, and creating one says so.

use super::*;

pub(super) unsafe extern "system" fn create_semaphore(
    _: DeviceHandle,
    _: *const c_void,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = 1;
    vk::SUCCESS
}

/// A sampler or a view of a buffer: nothing can read through one yet, and a
/// pipeline that tries fails to build.
pub(super) unsafe extern "system" fn create_unused(
    _: DeviceHandle,
    _: *const c_void,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = 1;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn create_pipeline_cache(
    _: DeviceHandle,
    _: *const c_void,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = 1;
    vk::SUCCESS
}

/// Only the header the specification asks for: nothing is cached.
pub(super) unsafe extern "system" fn get_pipeline_cache_data(
    _: DeviceHandle,
    _: u64,
    size: *mut usize,
    data: *mut u8,
) -> vk::Result {
    const BYTES: usize = 32;
    if data.is_null() {
        *size = BYTES;
        return vk::SUCCESS;
    }
    if *size < BYTES {
        *size = 0;
        return vk::INCOMPLETE;
    }
    // length, version 1, vendor, device, then a UUID of zeros
    let mut header = [0u8; BYTES];
    for (at, word) in [BYTES as u32, 1, 0x8086, 0x0412].into_iter().enumerate() {
        header[4 * at..][..4].copy_from_slice(&word.to_le_bytes());
    }
    ptr::copy_nonoverlapping(header.as_ptr(), data, BYTES);
    *size = BYTES;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn merge_pipeline_caches(
    _: DeviceHandle,
    _: u64,
    _: u32,
    _: *const u64,
) -> vk::Result {
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn enumerate_instance_layers(
    count: *mut u32,
    _: *mut c_void,
) -> vk::Result {
    *count = 0;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn enumerate_device_layers(
    _: PhysicalHandle,
    count: *mut u32,
    _: *mut c_void,
) -> vk::Result {
    *count = 0;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn get_memory_commitment(
    _: DeviceHandle,
    _: u64,
    bytes: *mut u64,
) {
    *bytes = 0;
}

pub(super) unsafe extern "system" fn get_image_sparse_requirements(
    _: DeviceHandle,
    _: u64,
    count: *mut u32,
    _: *mut c_void,
) {
    *count = 0;
}

pub(super) unsafe extern "system" fn queue_bind_sparse(
    _: QueueHandle,
    _: u32,
    _: *const c_void,
    _: u64,
) -> vk::Result {
    vk::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn get_render_area_granularity(
    _: DeviceHandle,
    _: u64,
    granularity: *mut [u32; 2],
) {
    *granularity = [1, 1];
}

pub(super) unsafe extern "system" fn create_query_pool(
    _: DeviceHandle,
    _: *const c_void,
    _: Allocator,
    _: *mut u64,
) -> vk::Result {
    vk::ERROR_FEATURE_NOT_PRESENT
}

pub(super) unsafe extern "system" fn get_query_results(
    _: DeviceHandle,
    _: u64,
    _: u32,
    _: u32,
    _: usize,
    _: *mut c_void,
    _: u64,
    _: u32,
) -> vk::Result {
    vk::ERROR_FEATURE_NOT_PRESENT
}

// Without a query pool these cannot be validly called.
pub(super) unsafe extern "system" fn cmd_query(_: CommandsHandle, _: u64, _: u32, _: u32) {}
pub(super) unsafe extern "system" fn cmd_end_query(_: CommandsHandle, _: u64, _: u32) {}
pub(super) unsafe extern "system" fn cmd_write_timestamp(
    _: CommandsHandle,
    _: u32,
    _: u64,
    _: u32,
) {
}
pub(super) unsafe extern "system" fn cmd_copy_query_results(
    _: CommandsHandle,
    _: u64,
    _: u32,
    _: u32,
    _: u64,
    _: u64,
    _: u64,
    _: u32,
) {
}

// Pipelines that would use these are refused.
pub(super) unsafe extern "system" fn cmd_set_line_width(_: CommandsHandle, _: f32) {}
pub(super) unsafe extern "system" fn cmd_set_depth_bias(_: CommandsHandle, _: f32, _: f32, _: f32) {
}
pub(super) unsafe extern "system" fn cmd_set_depth_bounds(_: CommandsHandle, _: f32, _: f32) {}
pub(super) unsafe extern "system" fn cmd_set_stencil(_: CommandsHandle, _: u32, _: u32) {}

/// There are no multisampled images to resolve.
pub(super) unsafe extern "system" fn cmd_resolve_image(
    commands: CommandsHandle,
    _: u64,
    _: u32,
    _: u64,
    _: u32,
    _: u32,
    _: *const c_void,
) {
    (*commands).object.status = vk::ERROR_FEATURE_NOT_PRESENT;
}
