//! Sampler objects, and what a draw's texture units sample.

use hsw::gen75::render::{Sampled, Sampler};
use hsw::ir;

use super::graphics::{Image, View};
use super::*;

/// VkSamplerAddressMode, without the two that need a border colour or more.
fn address(mode: u32) -> Option<ir::Address> {
    match mode {
        0 => Some(ir::Address::Repeat),
        1 => Some(ir::Address::Mirror),
        2 => Some(ir::Address::Clamp),
        _ => None,
    }
}

pub(super) unsafe extern "system" fn create_sampler(
    _: DeviceHandle,
    info: *const vk::SamplerCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let i = &*info;
    let (Some(u), Some(v)) = (address(i.address_mode_u), address(i.address_mode_v)) else {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    };
    if i.compare_enable != 0 || i.anisotropy_enable != 0 || i.unnormalized_coordinates != 0 {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    // VK_FILTER_LINEAR; images have one level, so the mipmap mode says nothing
    *out = handle(Sampler {
        min_linear: i.min_filter == 1,
        mag_linear: i.mag_filter == 1,
        address: [u, v],
    });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_sampler(_: DeviceHandle, sampler: u64, _: Allocator) {
    destroy::<Sampler>(sampler);
}

/// The hardware's description of a combined image sampler, or `None` if it was
/// never written or names something that cannot be sampled.
pub(super) unsafe fn sampled(view: *const View, sampler: *const Sampler) -> Option<Sampled> {
    let image: &Image = view.as_ref()?.image.as_ref()?;
    Some(Sampled {
        address: image.address()?,
        width: image.width,
        height: image.height,
        pitch: image.pitch,
        format: image.format?,
        sampler: *sampler.as_ref()?,
    })
}
