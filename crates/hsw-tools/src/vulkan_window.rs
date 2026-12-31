//! A small window: a swapchain on it, a few frames cleared and presented, and
//! the window's pixels read back through GDI. It is on screen for a second.

use super::graphics::EVERY_LEVEL;
use super::*;

const SIDE: u32 = 128;
const FRAMES: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.25, 0.5, 0.75, 1.0],
];
const ROUNDS: usize = 40;

#[link(name = "user32")]
unsafe extern "system" {
    fn CreateWindowExW(
        extra: u32,
        class: *const u16,
        title: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: isize,
        menu: isize,
        instance: isize,
        parameter: *const c_void,
    ) -> isize;
    fn DestroyWindow(window: isize) -> i32;
    fn SetWindowPos(
        window: isize,
        after: isize,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        flags: u32,
    ) -> i32;
    fn GetDC(window: isize) -> isize;
    fn ReleaseDC(window: isize, dc: isize) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn GetPixel(dc: isize, x: i32, y: i32) -> u32;
}

type CreateSurface = unsafe extern "system" fn(
    *mut c_void,
    *const vk::Win32SurfaceCreateInfo,
    *const c_void,
    *mut u64,
) -> vk::Result;
type DestroySurface = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type Capabilities =
    unsafe extern "system" fn(*mut c_void, u64, *mut vk::SurfaceCapabilities) -> vk::Result;
type CreateSwapchain = unsafe extern "system" fn(
    *mut c_void,
    *const vk::SwapchainCreateInfo,
    *const c_void,
    *mut u64,
) -> vk::Result;
type DestroySwapchain = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type Images = unsafe extern "system" fn(*mut c_void, u64, *mut u32, *mut u64) -> vk::Result;
type Acquire = unsafe extern "system" fn(*mut c_void, u64, u64, u64, u64, *mut u32) -> vk::Result;
type Present = unsafe extern "system" fn(*mut c_void, *const vk::PresentInfo) -> vk::Result;

/// The colour in the middle of the window, as red, green and blue.
fn shown(window: isize) -> [u8; 3] {
    let middle = SIDE as i32 / 2;
    let color = unsafe {
        let dc = GetDC(window);
        let color = GetPixel(dc, middle, middle);
        ReleaseDC(window, dc);
        color
    };
    let [r, g, b, _] = color.to_le_bytes();
    [r, g, b]
}

/// Returns whether anything was wrong.
pub fn run(
    gpu: &Gpu,
    get: vk::PfnGetInstanceProcAddr,
    instance: *mut c_void,
    physical: *mut c_void,
    queue: *mut c_void,
    command_pool: u64,
) -> Result<bool, i32> {
    macro_rules! load {
        ($name:literal as $ty:ty) => {{
            let raw = unsafe { get(instance, $name.as_ptr()) };
            if raw.is_null() {
                println!("FAILED no {:?}", $name);
                return Err(1);
            }
            unsafe { transmute::<*const c_void, $ty>(raw) }
        }};
    }
    let create_surface = load!(c"vkCreateWin32SurfaceKHR" as CreateSurface);
    let destroy_surface = load!(c"vkDestroySurfaceKHR" as DestroySurface);
    let capabilities = load!(c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" as Capabilities);
    let create_swapchain = load!(c"vkCreateSwapchainKHR" as CreateSwapchain);
    let destroy_swapchain = load!(c"vkDestroySwapchainKHR" as DestroySwapchain);
    let images_of = load!(c"vkGetSwapchainImagesKHR" as Images);
    let acquire = load!(c"vkAcquireNextImageKHR" as Acquire);
    let present = load!(c"vkQueuePresentKHR" as Present);
    let f = &gpu.f;
    let device = gpu.device;

    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // popup and visible; on top, without taking the focus or a taskbar button
    let window = unsafe {
        CreateWindowExW(
            0x0800_0088,
            class.as_ptr(),
            class.as_ptr(),
            0x9000_0000,
            40,
            40,
            SIDE as i32,
            SIDE as i32,
            0,
            0,
            0,
            null(),
        )
    };
    if window == 0 {
        println!("window       no window could be made, skipped");
        return Ok(false);
    }
    let surface_info = vk::Win32SurfaceCreateInfo {
        s_type: 1_000_009_000,
        next: null(),
        flags: 0,
        instance: 0,
        window,
    };
    let mut surface = 0;
    check!(create_surface(
        instance,
        &surface_info,
        null(),
        &mut surface
    ));
    let mut caps = std::mem::MaybeUninit::uninit();
    check!(capabilities(physical, surface, caps.as_mut_ptr()));
    let caps: vk::SurfaceCapabilities = unsafe { caps.assume_init() };
    let extent = caps.current_extent;
    let mut wrong = usize::from(extent.width != SIDE || extent.height != SIDE);

    let info = vk::CommandBufferAllocateInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_ALLOCATE_INFO,
        next: null(),
        command_pool,
        level: vk::COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: 1,
    };
    let mut commands: *mut c_void = null_mut();
    check!((f.allocate_command_buffers)(device, &info, &mut commands));
    let begin = vk::CommandBufferBeginInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_BEGIN_INFO,
        next: null(),
        flags: 0,
        inheritance_info: null(),
    };

    let swapchain_info = vk::SwapchainCreateInfo {
        s_type: 1_000_001_000,
        next: null(),
        flags: 0,
        surface,
        min_image_count: 2,
        image_format: vk::FORMAT_B8G8R8A8_UNORM,
        image_color_space: 0,
        image_extent: extent,
        image_array_layers: 1,
        // colour attachment and transfer destination
        image_usage: 0x12,
        sharing_mode: 0,
        queue_family_index_count: 0,
        queue_family_indices: null(),
        pre_transform: 1,
        composite_alpha: 1,
        present_mode: 2,
        clipped: 1,
        old_swapchain: 0,
    };
    // the first round warms up; what is held after it must not grow
    let mut start = None;
    for round in 0..ROUNDS {
        let mut swapchain = 0;
        check!(create_swapchain(
            device,
            &swapchain_info,
            null(),
            &mut swapchain
        ));
        let mut count = 0;
        check!(images_of(device, swapchain, &mut count, null_mut()));
        let mut images = vec![0; count as usize];
        check!(images_of(
            device,
            swapchain,
            &mut count,
            images.as_mut_ptr()
        ));
        for color in FRAMES {
            let mut index = 0;
            check!(acquire(device, swapchain, !0, 0, 0, &mut index));
            check!((f.begin_command_buffer)(commands, &begin));
            unsafe {
                (f.cmd_clear_color_image)(
                    commands,
                    images[index as usize],
                    7,
                    &color,
                    1,
                    EVERY_LEVEL.as_ptr().cast(),
                );
            }
            check!((f.end_command_buffer)(commands));
            submit(gpu, queue, commands, vk::NULL_HANDLE)?;
            let presented = vk::PresentInfo {
                s_type: 1_000_001_001,
                next: null(),
                wait_semaphore_count: 0,
                wait_semaphores: null(),
                swapchain_count: 1,
                swapchains: &swapchain,
                image_indices: &index,
                results: null_mut(),
            };
            check!(present(queue, &presented));
            if round == 0 {
                let want = [0, 1, 2].map(|c| (color[c] * 255.0).round() as i32);
                let got = shown(window);
                wrong += usize::from((0..3).any(|c| (i32::from(got[c]) - want[c]).abs() > 1));
            }
        }
        // a window of another size asks for a new swapchain
        if round == ROUNDS - 1 {
            unsafe { SetWindowPos(window, 0, 0, 0, 200, 100, 0x16) };
            let index = 0;
            let presented = vk::PresentInfo {
                s_type: 1_000_001_001,
                next: null(),
                wait_semaphore_count: 0,
                wait_semaphores: null(),
                swapchain_count: 1,
                swapchains: &swapchain,
                image_indices: &index,
                results: null_mut(),
            };
            let result = unsafe { present(queue, &presented) };
            wrong += usize::from(result != -1_000_001_004);
        }
        unsafe { destroy_swapchain(device, swapchain, null()) };
        if round == 0 {
            start = Some(holdings());
        }
    }
    let (before, after) = (start.unwrap_or_default(), holdings());
    let (bytes, handles) = (after.0 - before.0, after.1 - before.1);
    wrong += usize::from(bytes > 1 << 20 || handles > 8);
    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        destroy_surface(instance, surface, null());
        DestroyWindow(window);
    }
    println!(
        "window       {wrong} wrong, {ROUNDS} swapchains grew {} KiB and {handles} handles",
        bytes / 1024
    );
    Ok(wrong != 0)
}
