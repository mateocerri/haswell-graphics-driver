//! Windows and swapchains. Images are linear and the CPU sees them, and every
//! submission is done when it returns, so presenting is GDI copying the pixels
//! into the window.

use super::*;

const ERROR_SURFACE_LOST: vk::Result = -1_000_000_000;
const ERROR_OUT_OF_DATE: vk::Result = -1_000_001_004;

const FORMATS: [u32; 2] = [vk::FORMAT_B8G8R8A8_UNORM, vk::FORMAT_B8G8R8A8_SRGB];
const PRESENT_IMMEDIATE: u32 = 0;
const PRESENT_FIFO: u32 = 2;
/// Colour attachment, sampled, and either end of a transfer.
const USAGE: u32 = 0x17;
const MIN_IMAGES: u32 = 2;
const MAX_IMAGES: u32 = 8;

#[repr(C)]
struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// BITMAPINFOHEADER.
#[repr(C)]
struct BitmapInfo {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bits: u16,
    compression: u32,
    image_size: u32,
    per_metre: [i32; 2],
    colours: [u32; 2],
}

#[link(name = "user32")]
unsafe extern "system" {
    fn GetDC(window: isize) -> isize;
    fn ReleaseDC(window: isize, dc: isize) -> i32;
    fn GetClientRect(window: isize, rect: *mut Rect) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn SetDIBitsToDevice(
        dc: isize,
        x: i32,
        y: i32,
        width: u32,
        height: u32,
        from_x: i32,
        from_y: i32,
        first_line: u32,
        lines: u32,
        bits: *const u8,
        info: *const BitmapInfo,
        usage: u32,
    ) -> i32;
}

#[link(name = "dwmapi")]
unsafe extern "system" {
    fn DwmFlush() -> i32;
}

struct Surface {
    window: isize,
}

impl Surface {
    /// The size of the window's inside, unless the window is gone.
    unsafe fn size(&self) -> Option<vk::Extent2D> {
        let mut r = Rect {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        (GetClientRect(self.window, &mut r) != 0).then(|| vk::Extent2D {
            width: r.right.max(0) as u32,
            height: r.bottom.max(0) as u32,
        })
    }
}

struct Swapchain {
    surface: *const Surface,
    extent: vk::Extent2D,
    pitch: u32,
    vsync: bool,
    /// Each image and the memory of its own it lives in.
    images: Vec<(u64, u64)>,
    next: usize,
}

impl Swapchain {
    unsafe fn destroy_images(&mut self) {
        for (image, memory) in self.images.drain(..) {
            destroy_image(ptr::null_mut(), image, ptr::null());
            free_memory(ptr::null_mut(), memory, ptr::null());
        }
    }
}

pub(super) unsafe extern "system" fn create_surface(
    _: InstanceHandle,
    info: *const vk::Win32SurfaceCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = handle(Surface {
        window: (*info).window,
    });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_surface(
    _: InstanceHandle,
    surface: u64,
    _: Allocator,
) {
    destroy::<Surface>(surface);
}

pub(super) unsafe extern "system" fn win32_presentation_support(_: PhysicalHandle, _: u32) -> u32 {
    1
}

pub(super) unsafe extern "system" fn surface_support(
    _: PhysicalHandle,
    _: u32,
    _: u64,
    out: *mut u32,
) -> vk::Result {
    *out = 1;
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn surface_capabilities(
    _: PhysicalHandle,
    surface: u64,
    out: *mut vk::SurfaceCapabilities,
) -> vk::Result {
    let Some(extent) = object::<Surface>(surface).size() else {
        return ERROR_SURFACE_LOST;
    };
    out.write(vk::SurfaceCapabilities {
        min_image_count: MIN_IMAGES,
        max_image_count: MAX_IMAGES,
        current_extent: extent,
        min_image_extent: extent,
        max_image_extent: extent,
        max_image_array_layers: 1,
        // no rotation, opaque
        supported_transforms: 1,
        current_transform: 1,
        supported_composite_alpha: 1,
        supported_usage_flags: USAGE,
    });
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn surface_formats(
    _: PhysicalHandle,
    _: u64,
    count: *mut u32,
    out: *mut [u32; 2],
) -> vk::Result {
    // each in the sRGB colour space, which is 0
    enumerate(&FORMATS.map(|format| [format, 0]), count, out)
}

pub(super) unsafe extern "system" fn surface_present_modes(
    _: PhysicalHandle,
    _: u64,
    count: *mut u32,
    out: *mut u32,
) -> vk::Result {
    enumerate(&[PRESENT_FIFO, PRESENT_IMMEDIATE], count, out)
}

pub(super) unsafe extern "system" fn create_swapchain(
    _: DeviceHandle,
    info: *const vk::SwapchainCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let info = &*info;
    let extent = info.image_extent;
    if !FORMATS.contains(&info.image_format)
        || info.image_array_layers != 1
        || info.image_usage & !USAGE != 0
        || info.min_image_count > MAX_IMAGES
    {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    let image_info = vk::ImageCreateInfo {
        s_type: vk::structure_type::IMAGE_CREATE_INFO,
        next: ptr::null(),
        flags: 0,
        image_type: vk::IMAGE_TYPE_2D,
        format: info.image_format,
        extent: vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        },
        mip_levels: 1,
        array_layers: 1,
        samples: 1,
        tiling: 0,
        usage: info.image_usage,
        sharing_mode: 0,
        queue_family_index_count: 0,
        queue_family_indices: ptr::null(),
        initial_layout: 0,
    };
    let mut swapchain = Swapchain {
        surface: info.surface as *const Surface,
        extent,
        pitch: 0,
        vsync: info.present_mode != PRESENT_IMMEDIATE,
        images: Vec::new(),
        next: 0,
    };
    for _ in 0..info.min_image_count.max(MIN_IMAGES) {
        let (mut image, mut memory) = (0, 0);
        let mut result = create_image(ptr::null_mut(), &image_info, ptr::null(), &mut image);
        if result == vk::SUCCESS {
            let mut needs = std::mem::MaybeUninit::uninit();
            get_image_memory_requirements(ptr::null_mut(), image, needs.as_mut_ptr());
            let needs: vk::MemoryRequirements = needs.assume_init();
            let allocate = vk::MemoryAllocateInfo {
                s_type: vk::structure_type::MEMORY_ALLOCATE_INFO,
                next: ptr::null(),
                allocation_size: needs.size,
                memory_type_index: 0,
            };
            result = allocate_memory(ptr::null_mut(), &allocate, ptr::null(), &mut memory);
            if result != vk::SUCCESS {
                destroy_image(ptr::null_mut(), image, ptr::null());
            }
        }
        if result != vk::SUCCESS {
            swapchain.destroy_images();
            return result;
        }
        bind_image_memory(ptr::null_mut(), image, memory, 0);
        swapchain.pitch = object::<Image>(image).pitch;
        swapchain.images.push((image, memory));
    }
    *out = handle(swapchain);
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_swapchain(
    _: DeviceHandle,
    swapchain: u64,
    _: Allocator,
) {
    if swapchain != 0 {
        object::<Swapchain>(swapchain).destroy_images();
        destroy::<Swapchain>(swapchain);
    }
}

pub(super) unsafe extern "system" fn swapchain_images(
    _: DeviceHandle,
    swapchain: u64,
    count: *mut u32,
    out: *mut u64,
) -> vk::Result {
    let images: Vec<u64> = object::<Swapchain>(swapchain)
        .images
        .iter()
        .map(|&(image, _)| image)
        .collect();
    enumerate(&images, count, out)
}

pub(super) unsafe extern "system" fn acquire_next_image(
    _: DeviceHandle,
    swapchain: u64,
    _: u64,
    _: u64,
    fence: u64,
    out: *mut u32,
) -> vk::Result {
    let s: &mut Swapchain = object(swapchain);
    // presenting copies at once, so the images are free in turn
    *out = s.next as u32;
    s.next = (s.next + 1) % s.images.len();
    if fence != 0 {
        object::<Fence>(fence)
            .signalled
            .store(true, Ordering::Release);
    }
    vk::SUCCESS
}

unsafe fn present(swapchain: u64, index: u32) -> vk::Result {
    let s: &Swapchain = object(swapchain);
    let surface = &*s.surface;
    let Some(now) = surface.size() else {
        return ERROR_SURFACE_LOST;
    };
    if now.width != s.extent.width || now.height != s.extent.height {
        return ERROR_OUT_OF_DATE;
    }
    let Some(&(_, memory)) = s.images.get(index as usize) else {
        return vk::ERROR_DEVICE_LOST;
    };
    let (width, height) = (s.extent.width, s.extent.height);
    let bitmap = BitmapInfo {
        size: size_of::<BitmapInfo>() as u32,
        width: (s.pitch / 4) as i32,
        // negative: the first row is the top one
        height: -(height as i32),
        planes: 1,
        bits: 32,
        compression: 0,
        image_size: 0,
        per_metre: [0; 2],
        colours: [0; 2],
    };
    let dc = GetDC(surface.window);
    if dc == 0 {
        return ERROR_SURFACE_LOST;
    }
    let bits = object::<Memory>(memory).bytes.as_ptr();
    let lines = SetDIBitsToDevice(dc, 0, 0, width, height, 0, 0, 0, height, bits, &bitmap, 0);
    ReleaseDC(surface.window, dc);
    if s.vsync {
        DwmFlush();
    }
    if lines == 0 {
        ERROR_SURFACE_LOST
    } else {
        vk::SUCCESS
    }
}

pub(super) unsafe extern "system" fn queue_present(
    _: QueueHandle,
    info: *const vk::PresentInfo,
) -> vk::Result {
    let info = &*info;
    let swapchains = slice(info.swapchains, info.swapchain_count);
    let indices = slice(info.image_indices, info.swapchain_count);
    let mut result = vk::SUCCESS;
    for (i, (&swapchain, &index)) in swapchains.iter().zip(indices).enumerate() {
        let one = present(swapchain, index);
        if !info.results.is_null() {
            *info.results.add(i) = one;
        }
        if one != vk::SUCCESS {
            result = one;
        }
    }
    result
}
