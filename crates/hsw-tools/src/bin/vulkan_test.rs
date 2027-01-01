//! Compute shaders run on the Vulkan driver, each compared with a reference
//! computation written here.
//! usage: vulkan_test --submit [path\to\vulkan-1.dll]
//! Port of tests/vulkan_test.c. Without the path the driver DLL next to this
//! program is loaded directly; with it the Khronos loader is loaded and finds
//! the driver through the VK_DRIVER_FILES manifest. Submits to the GPU: run it
//! through tools\run-safe.ps1.

use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::File;
use std::io::Read;
use std::mem::{size_of, size_of_val, transmute};
use std::ptr::{null, null_mut};
use std::slice;

use hsw_vulkan::vk;

const INVOCATIONS: u32 = 1024;
const IN_BYTES: u64 = 256 * 4;
const OUT_BYTES: usize = 16384 * 4;
/// How many results the second pass has no room for.
const SHORT: u32 = 24;
const SHADER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/shaders");
/// The room of the static word array the C test reads the shader into.
const MAX_SHADER_BYTES: u64 = 16384 * 4;

/* ---- the Win32 functions used, declared by hand ---- */

type Handle = *mut c_void;
type Bool = i32;

/// SID_AND_ATTRIBUTES, which is also TOKEN_MANDATORY_LABEL.
#[repr(C)]
struct SidAndAttributes {
    sid: *mut c_void,
    attributes: u32,
}

unsafe extern "system" {
    #[link_name = "LoadLibraryA"]
    fn load_library_a(name: *const c_char) -> Handle;
    #[link_name = "GetProcAddress"]
    fn get_proc_address(module: Handle, name: *const c_char) -> *const c_void;
    #[link_name = "SetEnvironmentVariableA"]
    fn set_environment_variable_a(name: *const c_char, value: *const c_char) -> Bool;
    #[link_name = "GetCurrentProcess"]
    fn get_current_process() -> Handle;
    #[link_name = "CloseHandle"]
    fn close_handle(handle: Handle) -> Bool;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    #[link_name = "OpenProcessToken"]
    fn open_process_token(process: Handle, access: u32, token: *mut Handle) -> Bool;
    #[link_name = "GetTokenInformation"]
    fn get_token_information(
        token: Handle,
        class: i32,
        info: *mut c_void,
        length: u32,
        returned: *mut u32,
    ) -> Bool;
    #[link_name = "SetTokenInformation"]
    fn set_token_information(token: Handle, class: i32, info: *const c_void, length: u32) -> Bool;
    #[link_name = "AllocateAndInitializeSid"]
    fn allocate_and_initialize_sid(
        authority: *const [u8; 6],
        count: u8,
        sub0: u32,
        sub1: u32,
        sub2: u32,
        sub3: u32,
        sub4: u32,
        sub5: u32,
        sub6: u32,
        sub7: u32,
        sid: *mut *mut c_void,
    ) -> Bool;
    #[link_name = "GetSidSubAuthority"]
    fn get_sid_sub_authority(sid: *mut c_void, index: u32) -> *mut u32;
    #[link_name = "GetLengthSid"]
    fn get_length_sid(sid: *mut c_void) -> u32;
    #[link_name = "FreeSid"]
    fn free_sid(sid: *mut c_void) -> *mut c_void;
}

/// The loader ignores VK_DRIVER_FILES in an elevated process. If this one is,
/// give up that privilege: a test has no use for it.
fn drop_elevation() {
    const TOKEN_ADJUST_DEFAULT: u32 = 0x0080;
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_INTEGRITY_LEVEL: i32 = 25;
    const SE_GROUP_INTEGRITY: u32 = 0x0000_0020;
    const MEDIUM_RID: u32 = 0x2000;
    // SECURITY_MANDATORY_LABEL_AUTHORITY
    let authority: [u8; 6] = [0, 0, 0, 0, 0, 16];
    unsafe {
        let mut token: Handle = null_mut();
        if open_process_token(
            get_current_process(),
            TOKEN_ADJUST_DEFAULT | TOKEN_QUERY,
            &mut token,
        ) == 0
        {
            return;
        }
        // The C test reads the answer into a 128-byte union.
        let mut now = [0u64; 16];
        let mut size = 0u32;
        if get_token_information(
            token,
            TOKEN_INTEGRITY_LEVEL,
            now.as_mut_ptr().cast(),
            size_of_val(&now) as u32,
            &mut size,
        ) != 0
        {
            let level = (now.as_ptr() as *const SidAndAttributes).read();
            if *get_sid_sub_authority(level.sid, 0) > MEDIUM_RID {
                let mut label = SidAndAttributes {
                    sid: null_mut(),
                    attributes: SE_GROUP_INTEGRITY,
                };
                if allocate_and_initialize_sid(
                    &authority,
                    1,
                    MEDIUM_RID,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    &mut label.sid,
                ) != 0
                {
                    let length = size_of::<SidAndAttributes>() as u32 + get_length_sid(label.sid);
                    if set_token_information(
                        token,
                        TOKEN_INTEGRITY_LEVEL,
                        (&label as *const SidAndAttributes).cast(),
                        length,
                    ) != 0
                    {
                        println!("lowered this elevated process to normal integrity");
                    }
                    free_sid(label.sid);
                }
            }
        }
        close_handle(token);
    }
}

fn set_env(name: &CStr, value: &str) {
    let value = CString::new(value).unwrap_or_default();
    unsafe { set_environment_variable_a(name.as_ptr(), value.as_ptr()) };
}

struct Loader {
    get: vk::PfnGetInstanceProcAddr,
    create_instance: vk::PfnCreateInstance,
}

/// Points the loader at the driver built next to this program, for this process
/// only, and loads either the driver or the loader DLL given.
fn load_driver(loader: Option<&str>) -> Result<Loader, i32> {
    if loader.is_some() {
        drop_elevation();
        let mut manifest = std::env::current_exe().unwrap_or_default();
        manifest.set_file_name("hsw_vulkan.json");
        set_env(c"VK_DRIVER_FILES", &manifest.to_string_lossy());
        set_env(c"VK_LOADER_LAYERS_DISABLE", "~implicit~");
    }
    let name = loader.unwrap_or("hsw_vulkan.dll");
    let c_name = CString::new(name).map_err(|_| 1)?;
    let module = unsafe { load_library_a(c_name.as_ptr()) };
    if module.is_null() {
        println!("cannot load {name}");
        return Err(1);
    }
    let symbol = if loader.is_some() {
        c"vkGetInstanceProcAddr"
    } else {
        c"vk_icdGetInstanceProcAddr"
    };
    let raw = unsafe { get_proc_address(module, symbol.as_ptr()) };
    if raw.is_null() {
        return Err(1);
    }
    let get: vk::PfnGetInstanceProcAddr = unsafe { transmute(raw) };
    let raw = unsafe { get(null_mut(), c"vkCreateInstance".as_ptr()) };
    if raw.is_null() {
        return Err(1);
    }
    Ok(Loader {
        get,
        create_instance: unsafe { transmute::<*const c_void, vk::PfnCreateInstance>(raw) },
    })
}

/// The entry points that take the instance, loaded by name as the C test does.
macro_rules! functions {
    ($( $field:ident = $name:literal : $ty:ident ),* $(,)?) => {
        #[derive(Clone, Copy)]
        struct Functions {
            $( $field: vk::$ty, )*
        }

        impl Functions {
            fn load(get: vk::PfnGetInstanceProcAddr, instance: *mut c_void) -> Result<Functions, i32> {
                $(
                    let raw = unsafe { get(instance, $name.as_ptr()) };
                    if raw.is_null() {
                        println!("missing {}", $name.to_str().unwrap_or_default());
                        return Err(1);
                    }
                    let $field: vk::$ty = unsafe { transmute(raw) };
                )*
                Ok(Functions { $( $field, )* })
            }
        }
    };
}

functions! {
    destroy_instance = c"vkDestroyInstance" : PfnDestroyInstance,
    enumerate_physical_devices = c"vkEnumeratePhysicalDevices" : PfnEnumeratePhysicalDevices,
    get_physical_device_properties = c"vkGetPhysicalDeviceProperties" : PfnGetPhysicalDeviceProperties,
    create_device = c"vkCreateDevice" : PfnCreateDevice,
    destroy_device = c"vkDestroyDevice" : PfnDestroyDevice,
    get_device_queue = c"vkGetDeviceQueue" : PfnGetDeviceQueue,
    allocate_memory = c"vkAllocateMemory" : PfnAllocateMemory,
    free_memory = c"vkFreeMemory" : PfnFreeMemory,
    map_memory = c"vkMapMemory" : PfnMapMemory,
    create_buffer = c"vkCreateBuffer" : PfnCreateBuffer,
    destroy_buffer = c"vkDestroyBuffer" : PfnDestroyBuffer,
    get_buffer_memory_requirements = c"vkGetBufferMemoryRequirements" : PfnGetBufferMemoryRequirements,
    bind_buffer_memory = c"vkBindBufferMemory" : PfnBindBufferMemory,
    create_shader_module = c"vkCreateShaderModule" : PfnCreateShaderModule,
    destroy_shader_module = c"vkDestroyShaderModule" : PfnDestroyShaderModule,
    create_descriptor_set_layout = c"vkCreateDescriptorSetLayout" : PfnCreateDescriptorSetLayout,
    create_pipeline_layout = c"vkCreatePipelineLayout" : PfnCreatePipelineLayout,
    create_compute_pipelines = c"vkCreateComputePipelines" : PfnCreateComputePipelines,
    destroy_pipeline = c"vkDestroyPipeline" : PfnDestroyPipeline,
    create_descriptor_pool = c"vkCreateDescriptorPool" : PfnCreateDescriptorPool,
    destroy_descriptor_pool = c"vkDestroyDescriptorPool" : PfnDestroyDescriptorPool,
    allocate_descriptor_sets = c"vkAllocateDescriptorSets" : PfnAllocateDescriptorSets,
    update_descriptor_sets = c"vkUpdateDescriptorSets" : PfnUpdateDescriptorSets,
    create_command_pool = c"vkCreateCommandPool" : PfnCreateCommandPool,
    destroy_command_pool = c"vkDestroyCommandPool" : PfnDestroyCommandPool,
    allocate_command_buffers = c"vkAllocateCommandBuffers" : PfnAllocateCommandBuffers,
    begin_command_buffer = c"vkBeginCommandBuffer" : PfnBeginCommandBuffer,
    end_command_buffer = c"vkEndCommandBuffer" : PfnEndCommandBuffer,
    cmd_bind_pipeline = c"vkCmdBindPipeline" : PfnCmdBindPipeline,
    cmd_bind_descriptor_sets = c"vkCmdBindDescriptorSets" : PfnCmdBindDescriptorSets,
    cmd_push_constants = c"vkCmdPushConstants" : PfnCmdPushConstants,
    cmd_dispatch = c"vkCmdDispatch" : PfnCmdDispatch,
    create_fence = c"vkCreateFence" : PfnCreateFence,
    destroy_fence = c"vkDestroyFence" : PfnDestroyFence,
    queue_submit = c"vkQueueSubmit" : PfnQueueSubmit,
    free_command_buffers = c"vkFreeCommandBuffers" : PfnFreeCommandBuffers,
    reset_command_buffer = c"vkResetCommandBuffer" : PfnResetCommandBuffer,
    reset_command_pool = c"vkResetCommandPool" : PfnResetCommandPool,
    free_descriptor_sets = c"vkFreeDescriptorSets" : PfnFreeDescriptorSets,
    reset_descriptor_pool = c"vkResetDescriptorPool" : PfnResetDescriptorPool,
    wait_for_fences = c"vkWaitForFences" : PfnWaitForFences,
    create_image = c"vkCreateImage" : PfnCreateImage,
    destroy_image = c"vkDestroyImage" : PfnDestroyImage,
    get_image_memory_requirements = c"vkGetImageMemoryRequirements" : PfnGetImageMemoryRequirements,
    bind_image_memory = c"vkBindImageMemory" : PfnBindImageMemory,
    create_image_view = c"vkCreateImageView" : PfnCreateImageView,
    destroy_image_view = c"vkDestroyImageView" : PfnDestroyImageView,
    create_render_pass = c"vkCreateRenderPass" : PfnCreateRenderPass,
    destroy_render_pass = c"vkDestroyRenderPass" : PfnDestroyRenderPass,
    create_framebuffer = c"vkCreateFramebuffer" : PfnCreateFramebuffer,
    destroy_framebuffer = c"vkDestroyFramebuffer" : PfnDestroyFramebuffer,
    create_graphics_pipelines = c"vkCreateGraphicsPipelines" : PfnCreateGraphicsPipelines,
    cmd_begin_render_pass = c"vkCmdBeginRenderPass" : PfnCmdBeginRenderPass,
    cmd_end_render_pass = c"vkCmdEndRenderPass" : PfnCmdEndRenderPass,
    cmd_bind_vertex_buffers = c"vkCmdBindVertexBuffers" : PfnCmdBindVertexBuffers,
    cmd_draw = c"vkCmdDraw" : PfnCmdDraw,
    create_sampler = c"vkCreateSampler" : PfnCreateSampler,
    destroy_sampler = c"vkDestroySampler" : PfnDestroyEvent,
    cmd_draw_indirect = c"vkCmdDrawIndirect" : PfnCmdDrawIndirect,
    cmd_draw_indexed_indirect = c"vkCmdDrawIndexedIndirect" : PfnCmdDrawIndirect,
    cmd_execute_commands = c"vkCmdExecuteCommands" : PfnCmdExecuteCommands,
    cmd_fill_buffer = c"vkCmdFillBuffer" : PfnCmdFillBuffer,
    cmd_update_buffer = c"vkCmdUpdateBuffer" : PfnCmdUpdateBuffer,
    cmd_copy_buffer_to_image = c"vkCmdCopyBufferToImage" : PfnCmdCopyBufferToImage,
    cmd_copy_image = c"vkCmdCopyImage" : PfnCmdCopyImage,
    cmd_blit_image = c"vkCmdBlitImage" : PfnCmdBlitImage,
    cmd_clear_color_image = c"vkCmdClearColorImage" : PfnCmdClearColorImage,
    create_event = c"vkCreateEvent" : PfnCreateEvent,
    destroy_event = c"vkDestroyEvent" : PfnDestroyEvent,
    get_event_status = c"vkGetEventStatus" : PfnGetEventStatus,
    cmd_set_event = c"vkCmdSetEvent" : PfnCmdSetEvent,
    destroy_descriptor_set_layout = c"vkDestroyDescriptorSetLayout" : PfnDestroyDescriptorSetLayout,
    cmd_draw_indexed = c"vkCmdDrawIndexed" : PfnCmdDrawIndexed,
    cmd_bind_index_buffer = c"vkCmdBindIndexBuffer" : PfnCmdBindIndexBuffer,
    cmd_set_viewport = c"vkCmdSetViewport" : PfnCmdSetViewport,
    cmd_set_scissor = c"vkCmdSetScissor" : PfnCmdSetScissor,
    cmd_set_stencil_compare_mask = c"vkCmdSetStencilCompareMask" : PfnCmdSetStencil,
    cmd_set_stencil_write_mask = c"vkCmdSetStencilWriteMask" : PfnCmdSetStencil,
    cmd_set_stencil_reference = c"vkCmdSetStencilReference" : PfnCmdSetStencil,
    cmd_copy_image_to_buffer = c"vkCmdCopyImageToBuffer" : PfnCmdCopyImageToBuffer,
    destroy_pipeline_layout = c"vkDestroyPipelineLayout" : PfnDestroyPipelineLayout,
}

/// The device and its entry points. The C test kept these in file-level statics.
struct Gpu {
    f: Functions,
    device: *mut c_void,
}

/// Calls a Vulkan function and returns from the enclosing function on failure.
macro_rules! check {
    ($call:expr) => {{
        let result = unsafe { $call };
        if result != vk::SUCCESS {
            println!("FAILED {}: {}", stringify!($call), result);
            return Err(1);
        }
    }};
}

#[path = "../vulkan_features.rs"]
mod features;
#[path = "../vulkan_graphics.rs"]
mod graphics;
#[path = "../vulkan_textures.rs"]
mod textures;
#[path = "../vulkan_transfers.rs"]
mod transfers;
#[path = "../vulkan_window.rs"]
mod window;

/// The mapping of a buffer this test made and uses alone.
fn mapped<'a>(data: *mut u32, words: usize) -> &'a mut [u32] {
    unsafe { slice::from_raw_parts_mut(data, words) }
}

struct Buffer {
    buffer: u64,
    memory: u64,
    data: *mut u32,
}

fn make_buffer(gpu: &Gpu, size: u64) -> Result<Buffer, i32> {
    let info = vk::BufferCreateInfo {
        s_type: vk::structure_type::BUFFER_CREATE_INFO,
        next: null(),
        flags: 0,
        size,
        usage: vk::BUFFER_USAGE_STORAGE_BUFFER_BIT,
        sharing_mode: 0,
        queue_family_index_count: 0,
        queue_family_indices: null(),
    };
    let mut buffer = 0u64;
    check!((gpu.f.create_buffer)(
        gpu.device,
        &info,
        null(),
        &mut buffer
    ));
    let mut need = vk::MemoryRequirements {
        size: 0,
        alignment: 0,
        memory_type_bits: 0,
    };
    unsafe { (gpu.f.get_buffer_memory_requirements)(gpu.device, buffer, &mut need) };
    let alloc = vk::MemoryAllocateInfo {
        s_type: vk::structure_type::MEMORY_ALLOCATE_INFO,
        next: null(),
        allocation_size: need.size,
        memory_type_index: 0,
    };
    let mut memory = 0u64;
    check!((gpu.f.allocate_memory)(
        gpu.device,
        &alloc,
        null(),
        &mut memory
    ));
    check!((gpu.f.bind_buffer_memory)(gpu.device, buffer, memory, 0));
    let mut data: *mut c_void = null_mut();
    check!((gpu.f.map_memory)(
        gpu.device,
        memory,
        0,
        vk::WHOLE_SIZE,
        0,
        &mut data
    ));
    Ok(Buffer {
        buffer,
        memory,
        data: data.cast(),
    })
}

fn destroy_buffer(gpu: &Gpu, buffer: &Buffer) {
    unsafe {
        (gpu.f.destroy_buffer)(gpu.device, buffer.buffer, null());
        (gpu.f.free_memory)(gpu.device, buffer.memory, null());
    }
}

/// The words of a shader file, read as the C test does: at most its static array.
fn read_shader(name: &str) -> Result<Vec<u32>, i32> {
    let path = format!("{SHADER_DIR}\\{name}.spv");
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(_) => {
            println!("cannot open {path}");
            return Err(1);
        }
    };
    let mut bytes = Vec::new();
    let _ = file.take(MAX_SHADER_BYTES).read_to_end(&mut bytes);
    let (words, _) = bytes.as_chunks::<4>();
    Ok(words.iter().map(|w| u32::from_le_bytes(*w)).collect())
}

fn create_module(gpu: &Gpu, words: &[u32]) -> Result<u64, i32> {
    let info = vk::ShaderModuleCreateInfo {
        s_type: vk::structure_type::SHADER_MODULE_CREATE_INFO,
        next: null(),
        flags: 0,
        code_size: words.len() * 4,
        code: words.as_ptr(),
    };
    let mut module = 0u64;
    check!((gpu.f.create_shader_module)(
        gpu.device,
        &info,
        null(),
        &mut module
    ));
    Ok(module)
}

/// The constants specialized.comp is built with here.
const SPECIAL: [u32; 4] = [16, 7, 1, 0x4020_0000];

/// specialized.comp with those: size 16, 7 entries, extra, scale 2.5
fn specialized(id: u32) -> u32 {
    input_at((id + id % 7) & 255)
        .wrapping_add((7 * 3 + 2) * 1000)
        .wrapping_add(16 * 1_000_000)
        .wrapping_add(100)
        .wrapping_add(10 * 100_000)
}

fn new_pipeline(
    gpu: &Gpu,
    module: u64,
    layout: u64,
    constants: Option<&vk::SpecializationInfo>,
) -> Result<u64, i32> {
    let stage = vk::PipelineShaderStageCreateInfo {
        s_type: vk::structure_type::PIPELINE_SHADER_STAGE_CREATE_INFO,
        next: null(),
        flags: 0,
        stage: vk::SHADER_STAGE_COMPUTE_BIT,
        module,
        name: c"main".as_ptr(),
        specialization_info: constants.map_or(null(), std::ptr::from_ref),
    };
    let info = vk::ComputePipelineCreateInfo {
        s_type: vk::structure_type::COMPUTE_PIPELINE_CREATE_INFO,
        next: null(),
        flags: 0,
        stage,
        layout,
        base_pipeline_handle: 0,
        base_pipeline_index: 0,
    };
    let mut pipeline = 0u64;
    check!((gpu.f.create_compute_pipelines)(
        gpu.device,
        vk::NULL_HANDLE,
        1,
        &info,
        null(),
        &mut pipeline
    ));
    Ok(pipeline)
}

fn submit(gpu: &Gpu, queue: *mut c_void, commands: *mut c_void, fence: u64) -> Result<(), i32> {
    let info = vk::SubmitInfo {
        s_type: vk::structure_type::SUBMIT_INFO,
        next: null(),
        wait_semaphore_count: 0,
        wait_semaphores: null(),
        wait_dst_stage_mask: null(),
        command_buffer_count: 1,
        command_buffers: &commands,
        signal_semaphore_count: 0,
        signal_semaphores: null(),
    };
    check!((gpu.f.queue_submit)(queue, 1, &info, fence));
    Ok(())
}

/* ---- the reference computations, as the shaders in build/shaders compute them ---- */

fn input_at(n: u32) -> u32 {
    n.wrapping_mul(0x9E37_79B9).wrapping_add(12345)
}

fn arithmetic(id: u32) -> u32 {
    let v = (id & 255).wrapping_mul(0x9E37_79B9).wrapping_add(12345);
    let mut r = v
        .wrapping_mul(2_654_435_761)
        .wrapping_add(v >> 7)
        .wrapping_sub(id);
    r ^= if (v.wrapping_sub(1000) as i32) < 0 {
        0x8000_0000
    } else {
        1
    };
    if id > 100 && (v & 1) != 0 {
        r = r.wrapping_add(5);
    }
    r
}

fn collatz(id: u32) -> u32 {
    let mut n = id.wrapping_add(1);
    let mut steps = 0u32;
    while n != 1 {
        n = if (n & 1) != 0 {
            n.wrapping_mul(3).wrapping_add(1)
        } else {
            n >> 1
        };
        steps += 1;
        if steps >= 1000 {
            break;
        }
    }
    steps
}

fn primes(id: u32) -> u32 {
    let mut d = 2u32;
    while d.wrapping_mul(d) <= id {
        if id.is_multiple_of(d) {
            return 0;
        }
        d += 1;
    }
    (id > 1) as u32
}

fn grid(at: u32) -> u32 {
    let (x, y, z) = (at % 15, at / 15 % 6, at / 90);
    let (lx, ly, lz) = (x % 5, y % 3, z % 3);
    lx + 10 * ly
        + 100 * lz
        + 1000 * (x / 5)
        + 10000 * (y / 3)
        + 100000 * (z / 3)
        + 1000000 * (lx + 5 * (ly + 3 * lz))
}

fn full(at: u32) -> u32 {
    let (x, y) = (at % 64, at / 64);
    ((x % 32 + 32 * y) & 255)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(12345)
        .wrapping_add(x / 32)
}

fn math_reference(id: u32, v: u32) -> u32 {
    let s = v as i32;
    let a = (((v >> 16) as i32) - 32768) as f32 * 0.25;
    let b = if id & 7 == 0 {
        a
    } else {
        (((v & 0xffff) as i32) - 32768) as f32 * 0.5
    };
    let c = a - b;
    let abs_a = if a < 0.0 { -a } else { a };
    let low = if b < 100.0 { b } else { 100.0 };
    let m = if abs_a > low { abs_a } else { low };
    let mut r = c.clamp(0.0, 5000.0) as u32;
    r = r.wrapping_mul(31).wrapping_add(m as i32 as u32);
    r = r.wrapping_mul(31).wrapping_add((-c) as i32 as u32);
    let cmp = (a < b) as u32
        + 2 * (a >= b) as u32
        + 4 * (a != b) as u32
        + 8 * (a <= b) as u32
        + 16 * (a > b) as u32
        + 32 * (a == b) as u32;
    r = r.wrapping_mul(31).wrapping_add(cmp);
    r = r.wrapping_mul(31).wrapping_add((s >> (id & 31)) as u32);
    let negated = if s < 0 { 0u32.wrapping_sub(v) } else { v };
    r = r
        .wrapping_mul(31)
        .wrapping_add(negated)
        .wrapping_add(0u32.wrapping_sub(v));
    let lo = if s < -7 { s } else { -7 };
    let hi = s.clamp(-1000, 1000);
    r = r
        .wrapping_mul(31)
        .wrapping_add(lo as u32)
        .wrapping_add(hi as u32);
    let up = if v > 1000 { v } else { 1000 };
    let within = v.clamp(5, 77);
    r = r.wrapping_mul(31).wrapping_add(up).wrapping_add(within);
    r
}

fn math(at: u32) -> u32 {
    math_reference(at, (at & 255).wrapping_mul(0x9E37_79B9).wrapping_add(12345))
}

fn divide_reference(id: u32, v: u32) -> u32 {
    let s = v as i32;
    let mut d = (id & 31) as i32 - 16;
    if d == 0 {
        d = 7;
    }
    let a = (((v >> 16) as i32) - 32768) as f32 * 0.25;
    let n = id as f32;
    // 64 bits, so that INT_MIN / -1 is defined; SPIR-V % takes the sign of d
    let (sl, dl) = (s as i64, d as i64);
    let q = sl / dl;
    let mut m = sl % dl;
    if m != 0 && ((m < 0) != (dl < 0)) {
        m += dl;
    }
    let mut r = (v / (id + 1)).wrapping_add(v % (id + 3));
    r = r.wrapping_mul(31).wrapping_add(v / ((v >> 20) | 1));
    r = r.wrapping_mul(31).wrapping_add(q as u32);
    r = r.wrapping_mul(31).wrapping_add(m as u32);
    r = r
        .wrapping_mul(31)
        .wrapping_add(a.floor() as i32 as u32)
        .wrapping_add((a.ceil() as i32 as u32).wrapping_mul(3));
    r = r
        .wrapping_mul(31)
        .wrapping_add(a.trunc() as i32 as u32)
        .wrapping_add((a.round_ties_even() as i32 as u32).wrapping_mul(3));
    r = r
        .wrapping_mul(31)
        .wrapping_add(((a - a.floor()) * 4.0) as u32)
        .wrapping_add(((a / 8.0) as i32 as u32).wrapping_mul(5))
        .wrapping_add(((a - 4.0 * (a / 4.0).floor()) * 4.0) as u32);
    r = r
        .wrapping_mul(31)
        .wrapping_add(((n * n).sqrt() + 0.5) as u32);
    let a_sign = ((a > 0.0) as i32 - (a < 0.0) as i32) as u32;
    r = r
        .wrapping_mul(31)
        .wrapping_add((a + (16.0 - a) * 0.25) as i32 as u32)
        .wrapping_add((a >= 0.0) as u32)
        .wrapping_add(a_sign.wrapping_mul(7));
    let s_sign = ((s > 0) as i32 - (s < 0) as i32) as u32;
    r = r
        .wrapping_mul(31)
        .wrapping_add(s_sign)
        .wrapping_add((a * 4.0 + n) as i32 as u32);
    r
}

fn divide(at: u32) -> u32 {
    divide_reference(at, (at & 255).wrapping_mul(0x9E37_79B9).wrapping_add(12345))
}

/// shared.comp: four rounds of s[l] += s[l + 1], which leaves binomial weights
fn shared_reference(id: u32, size: u32) -> u32 {
    const WEIGHT: [u32; 5] = [1, 4, 6, 4, 1];
    let first = id / size * size;
    let mut sum = 0u32;
    for (j, weight) in WEIGHT.iter().enumerate() {
        let j = j as u32;
        let value = first
            .wrapping_add((id - first + j) % size)
            .wrapping_mul(3)
            .wrapping_add(1);
        sum = sum.wrapping_add(weight.wrapping_mul(value));
    }
    sum
}

fn shared_64(id: u32) -> u32 {
    shared_reference(id, 64)
}

fn shared_wide(id: u32) -> u32 {
    shared_reference(id, 1024)
}

/// vectors.comp, one dword of the output: eight per invocation
fn vectors_reference(at: u32, size: u32) -> u32 {
    let id = at / 8;
    let l = id % size;
    let mut v = [0u32; 4];
    let mut w = [0u32; 4];
    let mut sum = [0u32; 4];
    let mut pick = [0u32; 4];
    let mut t = [0u32; 4];
    let add = [id, id.wrapping_mul(2), 5, id >> 1];
    let k = [1u32, 10, 100, 1000];
    let mut greater = 0u32;
    let mut below = 1u32;

    for c in 0..4 {
        let cu = c as u32;
        v[c] = input_at((id & 63) * 4 + cu);
        w[c] = input_at(((id + 7) & 63) * 4 + 3 - cu);
        sum[c] = v[c].wrapping_add(w[c].wrapping_mul(3)) ^ add[c];
        pick[c] = if v[c] > w[c] { w[c] } else { sum[c] };
        greater |= (v[c] > w[c]) as u32;
        if c < 2 {
            below &= (v[c] < w[c]) as u32;
        }
        t[c] = sum[c];
    }
    let mut f = [0f32; 3];
    let mut g = [0f32; 3];
    for c in 0..3 {
        f[c] = (v[c] & 15) as f32;
        g[c] = (w[c] & 15) as f32;
    }
    t[(id & 3) as usize] = 99;
    let next = id - l + (l + 1) % size;
    let y = 1u32.wrapping_add((id & 3).wrapping_mul(v[1])) ^ pick[2];

    match at % 8 {
        n @ 0..=2 => pick[n as usize],
        3 => float_bits(
            (f[0] * g[0] + f[1] * g[1] + f[2] * g[2]) * 1000.0
                + (f[1] * g[2] - f[2] * g[1]) * 100.0
                + (f[2] * g[0] - f[0] * g[2]) * 10.0
                + (f[0] * g[1] - f[1] * g[0]),
        ),
        4 => input_at((next & 63) * 4).wrapping_add(input_at((next & 63) * 4 + 3)),
        5 => greater
            .wrapping_add(below * 2)
            .wrapping_add((f[0] * 2.0 + 2.0) as u32)
            .wrapping_add(t[0])
            .wrapping_add(t[1])
            .wrapping_add(t[2])
            .wrapping_add(t[3])
            .wrapping_add(t[((id + 1) & 3) as usize].wrapping_mul(7)),
        6 => (id & 3).wrapping_mul(v[0]).wrapping_add(y),
        _ => v[(id & 3) as usize]
            .wrapping_add(w[(id & 3) as usize])
            .wrapping_add(k[((id >> 2) & 3) as usize]),
    }
}

fn float_bits(f: f32) -> u32 {
    f.to_bits()
}

fn vectors(at: u32) -> u32 {
    vectors_reference(at, 64)
}

fn vectors_wide(at: u32) -> u32 {
    vectors_reference(at, 1024)
}

/// calls.comp
fn calls_pairs(n: u32) -> u32 {
    let mut count = 0u32;
    for a in 0..8u32 {
        if a == (n & 7) {
            continue;
        }
        for b in 0..8u32 {
            if b > a {
                break;
            }
            if (a + b) & 1 != 0 {
                continue;
            }
            if a * b > n {
                return count + 1000;
            }
            count = count.wrapping_mul(3).wrapping_add(b) & 0xFFFF;
        }
        count += 1;
    }
    count
}

fn calls(id: u32) -> u32 {
    let v = input_at(id & 255);
    let of = (v & 7) + 2;
    let low = v & 0xFFFF;
    let mut multiple = 0u32;
    let mut sum = id;
    let mut k = 0u32;
    let mut odd = 0u32;
    if (id & 15) == 7 {
        return id;
    }
    for m in id..id + 32 {
        if m % of == 0 {
            multiple = m;
            break;
        }
    }
    sum = sum.wrapping_add(low);
    loop {
        k += 1;
        if (k & 1) != 0 {
            odd = odd.wrapping_add(k);
        }
        if k >= (v & 15) {
            break;
        }
    }
    calls_pairs(v & 63)
        .wrapping_mul(3)
        .wrapping_add(multiple)
        .wrapping_add(sum.wrapping_mul(5))
        .wrapping_add(low)
        .wrapping_add(odd.wrapping_mul(100000))
}

/// matrices.comp, one dword of the output: sixteen per invocation
fn matrices_reference(at: u32, size: u32) -> u32 {
    const PRIMES: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let id = at / 16;
    let mut x = [0u32; 4];
    let mut y = [0u32; 4];
    for c in 0..4 {
        x[c] = input_at((id & 63) * 4 + c as u32) & 7;
        y[c] = input_at(((id + 1) & 63) * 4 + c as u32) & 7;
    }
    let mut a = [[0u32; 3]; 3];
    let mut b = [[0u32; 3]; 2];
    a[0].copy_from_slice(&x[..3]);
    a[1].copy_from_slice(&y[..3]);
    a[2][0] = x[3];
    a[2][1] = y[3];
    a[2][2] = 1;
    b[0][0] = y[0];
    b[0][1] = y[1];
    b[0][2] = y[3];
    b[1][0] = x[2];
    b[1][1] = x[3];
    b[1][2] = x[1];

    let mut product = [[0u32; 3]; 2];
    let mut across = [0u32; 3];
    let mut along = [0u32; 3];
    for m in 0..3 {
        for r in 0..3 {
            for c in 0..2 {
                product[c][r] = product[c][r].wrapping_add(a[m][r].wrapping_mul(b[c][m]));
            }
            across[r] = across[r].wrapping_add(a[m][r].wrapping_mul(x[3 - m]));
            along[r] = along[r].wrapping_add(y[2 - m].wrapping_mul(a[r][m]));
        }
    }
    let k = id & 3;
    let mut table = [0u32; 16];
    for j in 0..16u32 {
        table[j as usize] = j.wrapping_mul(x[0]).wrapping_add(y[1]);
    }
    table[(id & 15) as usize] = table[(id & 15) as usize].wrapping_add(100);
    let chosen = x[1] & 3;
    let seen = id.wrapping_add(if ((y[0] + (id & 1)) & 3) == (y[0] & 3) {
        7
    } else {
        0
    });
    let counter = 3 + PRIMES[(id & 7) as usize] + PRIMES[(x[3] & 7) as usize];

    match at % 16 {
        0 => product[0][0]
            .wrapping_add(product[0][1].wrapping_mul(256))
            .wrapping_add(product[1][2].wrapping_mul(65536)),
        1 => across[0]
            .wrapping_add(across[1].wrapping_mul(256))
            .wrapping_add(across[2].wrapping_mul(65536)),
        2 => along[0]
            .wrapping_add(along[1].wrapping_mul(256))
            .wrapping_add(along[2].wrapping_mul(65536)),
        3 => (2 * a[1][0]).wrapping_add((2 * a[0][2]).wrapping_mul(256)),
        4 => x[0]
            .wrapping_mul(y[2])
            .wrapping_add(x[1].wrapping_mul(y[2]).wrapping_mul(256))
            .wrapping_add(x[0].wrapping_mul(y[3]).wrapping_mul(65536)),
        5 => table[((id >> 1) & 15) as usize],
        6 => chosen
            .wrapping_add(x[2])
            .wrapping_add(chosen.wrapping_mul(3).wrapping_mul(100))
            .wrapping_add(id.wrapping_mul(10000)),
        7 => seen.wrapping_add(counter.wrapping_mul(10000)),
        8 => {
            // the matrix of this group's invocation k
            let other = id - id % size + k;
            let mut m = [[0u32; 3]; 3];
            m[0] = std::array::from_fn(|r| input_at((other & 63) * 4 + r as u32) & 7);
            m[1] = std::array::from_fn(|r| input_at(((other + 1) & 63) * 4 + r as u32) & 7);
            m[2][0] = input_at((other & 63) * 4 + 3) & 7;
            m[2][1] = input_at(((other + 1) & 63) * 4 + 3) & 7;
            m[2][2] = 1;
            m[(x[0] % 3) as usize][(y[1] % 3) as usize]
        }
        9 => ((id >> 2) & 3) * 201,
        _ => u32::MAX,
    }
}

fn matrices(at: u32) -> u32 {
    matrices_reference(at, 64)
}

fn matrices_wide(at: u32) -> u32 {
    matrices_reference(at, 1024)
}

/// switch.comp
fn switches(id: u32) -> u32 {
    let v = input_at(id & 255);
    let mut sum = 0u32;
    for k in 0..8u32 {
        match v.wrapping_add(k) % 7 {
            0 => sum = sum.wrapping_add(11), // falls through to the case below
            1 => sum = sum.wrapping_add(10),
            2 | 3 => continue,
            4 => {
                if (k & 1) == 0 {
                    sum = sum.wrapping_add(1000);
                } else {
                    if (id & 1) == 0 {
                        continue;
                    }
                    sum = sum.wrapping_add(5);
                }
                sum = sum.wrapping_add(2);
            }
            _ => sum = sum.wrapping_add(100),
        }
        sum = sum.wrapping_add(10000);
    }
    sum.wrapping_mul(1000).wrapping_add(match v & 3 {
        0 => 7,
        1 => 100,
        _ => v,
    })
}

struct Case {
    name: &'static str,
    reference: fn(u32) -> u32,
    groups: [u32; 3],
    values: u32,
}

const CASES: &[Case] = &[
    Case {
        name: "specialized",
        reference: specialized,
        groups: [64, 1, 1],
        values: 1024,
    },
    Case {
        name: "arithmetic",
        reference: arithmetic,
        groups: [128, 1, 1],
        values: 1024,
    },
    Case {
        name: "collatz",
        reference: collatz,
        groups: [128, 1, 1],
        values: 1024,
    },
    Case {
        name: "primes",
        reference: primes,
        groups: [128, 1, 1],
        values: 1024,
    },
    Case {
        name: "grid",
        reference: grid,
        groups: [3, 2, 2],
        values: 540,
    },
    Case {
        name: "full",
        reference: full,
        groups: [2, 1, 1],
        values: 1024,
    },
    Case {
        name: "math",
        reference: math,
        groups: [16, 1, 1],
        values: 1024,
    },
    Case {
        name: "collatz_wide",
        reference: collatz,
        groups: [1, 1, 1],
        values: 1024,
    },
    Case {
        name: "math_wide",
        reference: math,
        groups: [1, 1, 1],
        values: 1024,
    },
    Case {
        name: "divide",
        reference: divide,
        groups: [16, 1, 1],
        values: 1024,
    },
    Case {
        name: "divide_wide",
        reference: divide,
        groups: [1, 1, 1],
        values: 1024,
    },
    Case {
        name: "vectors",
        reference: vectors,
        groups: [16, 1, 1],
        values: 8192,
    },
    Case {
        name: "vectors_wide",
        reference: vectors_wide,
        groups: [1, 1, 1],
        values: 8192,
    },
    Case {
        name: "matrices",
        reference: matrices,
        groups: [16, 1, 1],
        values: 16384,
    },
    Case {
        name: "matrices_wide",
        reference: matrices_wide,
        groups: [1, 1, 1],
        values: 16384,
    },
    Case {
        name: "switch",
        reference: switches,
        groups: [16, 1, 1],
        values: 1024,
    },
    Case {
        name: "switch_wide",
        reference: switches,
        groups: [1, 1, 1],
        values: 1024,
    },
    Case {
        name: "calls",
        reference: calls,
        groups: [16, 1, 1],
        values: 1024,
    },
    Case {
        name: "calls_wide",
        reference: calls,
        groups: [1, 1, 1],
        values: 1024,
    },
    Case {
        name: "shared",
        reference: shared_64,
        groups: [4, 1, 1],
        values: 256,
    },
    Case {
        name: "shared_wide",
        reference: shared_wide,
        groups: [1, 1, 1],
        values: 1024,
    },
];

/// buffers.comp: four bindings and push constants, dispatched twice in one
/// command buffer with different constants.
#[repr(C)]
struct Push {
    scale: u32,
    bias: u32,
    factor: f32,
}

fn test_buffers(gpu: &Gpu, queue: *mut c_void, commands: *mut c_void) -> Result<bool, i32> {
    const BINDINGS: [u32; 4] = [0, 2, 31, 63];
    // the two inputs are dynamic, and start this far into their buffers
    const OFFSETS: [u32; 2] = [16, 32];
    let kind = |i: usize| match i {
        0 | 1 => vk::DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC,
        _ => vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
    };
    let device = gpu.device;
    let mut bufs = Vec::new();
    for _ in 0..4 {
        bufs.push(make_buffer(gpu, OUT_BYTES as u64 + 8 + 32)?);
    }
    let words = (OUT_BYTES + 8) / 4;
    let a = &mut mapped(bufs[0].data, words + 8)[OFFSETS[0] as usize / 4..];
    let b = &mut mapped(bufs[1].data, words + 8)[OFFSETS[1] as usize / 4..];
    let total = mapped(bufs[2].data, words);
    let out = mapped(bufs[3].data, words);
    for i in 0..256u32 {
        a[i as usize] = input_at(i);
    }
    b[0] = 3;
    b[1] = 1000;
    for i in 0..64u32 {
        b[2 + i as usize] = i.wrapping_mul(i).wrapping_add(7);
    }
    for i in 0..INVOCATIONS {
        total[i as usize] = i.wrapping_mul(5);
    }

    let bindings: [vk::DescriptorSetLayoutBinding; 4] =
        std::array::from_fn(|i| vk::DescriptorSetLayoutBinding {
            binding: BINDINGS[i],
            descriptor_type: kind(i),
            descriptor_count: 1,
            stage_flags: vk::SHADER_STAGE_COMPUTE_BIT,
            immutable_samplers: null(),
        });
    let infos: [vk::DescriptorBufferInfo; 4] = std::array::from_fn(|i| vk::DescriptorBufferInfo {
        buffer: bufs[i].buffer,
        offset: 0,
        range: OUT_BYTES as u64 + 8,
    });
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 4,
        bindings: bindings.as_ptr(),
    };
    let mut set_layout = 0u64;
    check!((gpu.f.create_descriptor_set_layout)(
        device,
        &set_layout_info,
        null(),
        &mut set_layout
    ));
    let range = vk::PushConstantRange {
        stage_flags: vk::SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: 12,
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
    check!((gpu.f.create_pipeline_layout)(
        device,
        &layout_info,
        null(),
        &mut layout
    ));
    let pool_size = vk::DescriptorPoolSize {
        descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 4,
    };
    let pool_info = vk::DescriptorPoolCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        max_sets: 1,
        pool_size_count: 1,
        pool_sizes: &pool_size,
    };
    let mut pool = 0u64;
    check!((gpu.f.create_descriptor_pool)(
        device,
        &pool_info,
        null(),
        &mut pool
    ));
    let alloc = vk::DescriptorSetAllocateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_ALLOCATE_INFO,
        next: null(),
        descriptor_pool: pool,
        descriptor_set_count: 1,
        set_layouts: &set_layout,
    };
    let mut set = 0u64;
    check!((gpu.f.allocate_descriptor_sets)(device, &alloc, &mut set));
    for i in 0..4 {
        let write = vk::WriteDescriptorSet {
            s_type: vk::structure_type::WRITE_DESCRIPTOR_SET,
            next: null(),
            dst_set: set,
            dst_binding: BINDINGS[i],
            dst_array_element: 0,
            descriptor_count: 1,
            descriptor_type: kind(i),
            image_info: null(),
            buffer_info: &infos[i],
            texel_buffer_view: null(),
        };
        unsafe { (gpu.f.update_descriptor_sets)(device, 1, &write, 0, null()) };
    }

    let module = create_module(gpu, &read_shader("buffers")?)?;
    let pipeline = new_pipeline(gpu, module, layout, None)?;

    let push = [
        Push {
            scale: 3,
            bias: 100,
            factor: 0.5,
        },
        Push {
            scale: 7,
            bias: 9,
            factor: 2.0,
        },
    ];
    let begin = vk::CommandBufferBeginInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_BEGIN_INFO,
        next: null(),
        flags: 0,
        inheritance_info: null(),
    };
    check!((gpu.f.begin_command_buffer)(commands, &begin));
    unsafe {
        (gpu.f.cmd_bind_pipeline)(commands, vk::PIPELINE_BIND_POINT_COMPUTE, pipeline);
        (gpu.f.cmd_bind_descriptor_sets)(
            commands,
            vk::PIPELINE_BIND_POINT_COMPUTE,
            layout,
            0,
            1,
            &set,
            2,
            OFFSETS.as_ptr(),
        );
    }
    for p in &push {
        unsafe {
            (gpu.f.cmd_push_constants)(
                commands,
                layout,
                vk::SHADER_STAGE_COMPUTE_BIT,
                0,
                12,
                (p as *const Push).cast(),
            );
            (gpu.f.cmd_dispatch)(commands, INVOCATIONS / 64, 1, 1);
        }
    }
    check!((gpu.f.end_command_buffer)(commands));
    submit(gpu, queue, commands, vk::NULL_HANDLE)?;

    let mut wrong = 0i32;
    for id in 0..INVOCATIONS {
        let mut sum = id.wrapping_mul(5);
        for p in &push {
            sum = sum
                .wrapping_add(a[(id & 255) as usize].wrapping_mul(p.scale))
                .wrapping_add((id & 63).wrapping_mul(id & 63))
                .wrapping_add(7)
                .wrapping_add(p.bias);
        }
        let expect = sum
            .wrapping_add(3000)
            .wrapping_add((id as f32 * push[1].factor) as u32);
        wrong += (total[id as usize] != sum || out[id as usize] != expect) as i32;
    }
    println!(
        "{:<12} {:>4} results, {} wrong",
        "buffers", INVOCATIONS, wrong
    );

    unsafe {
        (gpu.f.destroy_pipeline)(device, pipeline, null());
        (gpu.f.destroy_shader_module)(device, module, null());
        (gpu.f.destroy_descriptor_pool)(device, pool, null());
    }
    for buf in &bufs {
        destroy_buffer(gpu, buf);
    }
    Ok(wrong != 0)
}

#[repr(C)]
#[derive(Default)]
struct ProcessMemory {
    size: u32,
    page_faults: u32,
    /// Working sets, pool usage and page file use, not looked at.
    other: [usize; 8],
    private_bytes: usize,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn K32GetProcessMemoryInfo(process: *mut c_void, out: *mut ProcessMemory, size: u32) -> i32;
    fn GetProcessHandleCount(process: *mut c_void, count: *mut u32) -> i32;
}

/// What this process holds: private bytes and handles. Memory given to the GPU
/// is not part of either, nor of the system's commit figure: what shows a leaked
/// device is the memory its bookkeeping takes.
fn holdings() -> (i64, i64) {
    let mut process = ProcessMemory::default();
    let mut handles = 0;
    unsafe {
        let size = size_of::<ProcessMemory>() as u32;
        K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, size);
        GetProcessHandleCount(GetCurrentProcess(), &mut handles);
    }
    (process.private_bytes as i64, i64::from(handles))
}
/// Creates, uses and releases everything, over and over: within one device with
/// long-lived pools, then whole devices. What the process holds must not grow.
fn test_lifetimes(
    f: Functions,
    physical: *mut c_void,
    device_info: &vk::DeviceCreateInfo,
) -> Result<bool, i32> {
    const ROUNDS: u32 = 2000;
    const WARMUP: u32 = 500;
    const DEVICES: u32 = 60;
    const MIB: i64 = 1 << 20;

    let mut device: *mut c_void = null_mut();
    check!((f.create_device)(
        physical,
        device_info,
        null(),
        &mut device
    ));
    let gpu = Gpu { f, device };
    let mut queue: *mut c_void = null_mut();
    unsafe { (gpu.f.get_device_queue)(device, 0, 0, &mut queue) };

    let bindings: [vk::DescriptorSetLayoutBinding; 2] =
        std::array::from_fn(|i| vk::DescriptorSetLayoutBinding {
            binding: i as u32,
            descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::SHADER_STAGE_COMPUTE_BIT,
            immutable_samplers: null(),
        });
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 2,
        bindings: bindings.as_ptr(),
    };
    let mut set_layout = 0u64;
    check!((gpu.f.create_descriptor_set_layout)(
        device,
        &set_layout_info,
        null(),
        &mut set_layout
    ));
    let layout_info = vk::PipelineLayoutCreateInfo {
        s_type: vk::structure_type::PIPELINE_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        set_layout_count: 1,
        set_layouts: &set_layout,
        push_constant_range_count: 0,
        push_constant_ranges: null(),
    };
    let mut layout = 0u64;
    check!((gpu.f.create_pipeline_layout)(
        device,
        &layout_info,
        null(),
        &mut layout
    ));
    let pool_size = vk::DescriptorPoolSize {
        descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 2,
    };
    let pool_info = vk::DescriptorPoolCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        max_sets: 1,
        pool_size_count: 1,
        pool_sizes: &pool_size,
    };
    let command_pool_info = vk::CommandPoolCreateInfo {
        s_type: vk::structure_type::COMMAND_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        queue_family_index: 0,
    };
    let mut pool = 0u64;
    let mut command_pool = 0u64;
    check!((gpu.f.create_descriptor_pool)(
        device,
        &pool_info,
        null(),
        &mut pool
    ));
    check!((gpu.f.create_command_pool)(
        device,
        &command_pool_info,
        null(),
        &mut command_pool
    ));

    let shader = read_shader("arithmetic")?;
    let mut wrong = 0;
    let mut start = (0, 0);
    // a second pass only if the first one grew: see `leaked` below
    let mut rounds = ROUNDS;
    let mut round = 0;
    while round < rounds {
        if round == WARMUP {
            start = holdings();
        }
        let input = make_buffer(&gpu, IN_BYTES)?;
        let output = make_buffer(&gpu, OUT_BYTES as u64)?;
        for (i, word) in mapped(input.data, 256).iter_mut().enumerate() {
            *word = input_at(i as u32);
        }
        let module = create_module(&gpu, &shader)?;
        let pipeline = new_pipeline(&gpu, module, layout, None)?;

        let alloc = vk::DescriptorSetAllocateInfo {
            s_type: vk::structure_type::DESCRIPTOR_SET_ALLOCATE_INFO,
            next: null(),
            descriptor_pool: pool,
            descriptor_set_count: 1,
            set_layouts: &set_layout,
        };
        let mut set = 0u64;
        check!((gpu.f.allocate_descriptor_sets)(device, &alloc, &mut set));
        let infos = [&input, &output].map(|b| vk::DescriptorBufferInfo {
            buffer: b.buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        });
        let write = vk::WriteDescriptorSet {
            s_type: vk::structure_type::WRITE_DESCRIPTOR_SET,
            next: null(),
            dst_set: set,
            dst_binding: 0,
            dst_array_element: 0,
            descriptor_count: 2,
            descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            image_info: null(),
            buffer_info: infos.as_ptr(),
            texel_buffer_view: null(),
        };
        unsafe { (gpu.f.update_descriptor_sets)(device, 1, &write, 0, null()) };

        let cb_alloc = vk::CommandBufferAllocateInfo {
            s_type: vk::structure_type::COMMAND_BUFFER_ALLOCATE_INFO,
            next: null(),
            command_pool,
            level: vk::COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 2,
        };
        let mut commands = [null_mut::<c_void>(); 2];
        check!((gpu.f.allocate_command_buffers)(
            device,
            &cb_alloc,
            commands.as_mut_ptr()
        ));
        let begin = vk::CommandBufferBeginInfo {
            s_type: vk::structure_type::COMMAND_BUFFER_BEGIN_INFO,
            next: null(),
            flags: 0,
            inheritance_info: null(),
        };
        check!((gpu.f.begin_command_buffer)(commands[0], &begin));
        unsafe {
            (gpu.f.cmd_bind_pipeline)(commands[0], vk::PIPELINE_BIND_POINT_COMPUTE, pipeline);
            (gpu.f.cmd_bind_descriptor_sets)(
                commands[0],
                vk::PIPELINE_BIND_POINT_COMPUTE,
                layout,
                0,
                1,
                &set,
                0,
                null(),
            );
            (gpu.f.cmd_dispatch)(commands[0], 128, 1, 1);
        }
        check!((gpu.f.end_command_buffer)(commands[0]));
        submit(&gpu, queue, commands[0], vk::NULL_HANDLE)?;
        let results = mapped(output.data, OUT_BYTES / 4);
        wrong += i32::from(results[1023] != arithmetic(1023));

        // every way of giving things back, in turn
        if round % 2 == 0 {
            check!((gpu.f.reset_command_buffer)(commands[0], 0));
            check!((gpu.f.free_descriptor_sets)(device, pool, 1, &set));
        } else {
            check!((gpu.f.reset_command_pool)(device, command_pool, 0));
            check!((gpu.f.reset_descriptor_pool)(device, pool, 0));
        }
        unsafe {
            (gpu.f.free_command_buffers)(device, command_pool, 2, commands.as_ptr());
            (gpu.f.destroy_pipeline)(device, pipeline, null());
            (gpu.f.destroy_shader_module)(device, module, null());
        }
        destroy_buffer(&gpu, &input);
        destroy_buffer(&gpu, &output);

        // images, render passes and graphics pipelines, a draw each; in one round
        // of four, since compiling the shaders takes most of the time
        if round % 4 == 0 {
            let variant = graphics::VARIANTS[round as usize / 4 % graphics::VARIANTS.len()];
            wrong += i32::from(graphics::round(&gpu, queue, command_pool, variant, 997)? != 0);
            let n = round as usize / 4;
            wrong += i32::from(textures::recycle(&gpu, queue, command_pool, n)? != 0);
            wrong += i32::from(features::recycle(&gpu, queue, command_pool, n)? != 0);
        }
        round += 1;
        // Windows trims and grows the process by itself, now and then past the
        // limit. A leak grows again over as many rounds; that seldom does.
        if round == ROUNDS && rounds == ROUNDS {
            let grown = holdings().0 - start.0;
            if grown > MIB {
                println!("recycling    grew {} KiB, measuring again", grown / 1024);
                start = holdings();
                rounds += ROUNDS;
            }
        }
    }
    let end = holdings();
    let (bytes, handles) = (end.0 - start.0, end.1 - start.1);
    // runs differ by hundreds of KiB; 1 KiB leaked a round would be 2 MiB
    let leaked = bytes > MIB || handles > 8;
    println!(
        "recycling    {rounds} rounds, {wrong} wrong, grew {} KiB and {handles} handles",
        bytes / 1024
    );
    unsafe {
        (gpu.f.destroy_command_pool)(device, command_pool, null());
        (gpu.f.destroy_descriptor_pool)(device, pool, null());
        (gpu.f.destroy_device)(device, null());
    }

    let mut start = (0, 0);
    for cycle in 0..DEVICES {
        if cycle == 2 {
            start = holdings();
        }
        let mut device: *mut c_void = null_mut();
        check!((gpu.f.create_device)(
            physical,
            device_info,
            null(),
            &mut device
        ));
        let gpu = Gpu { f: gpu.f, device };
        let buffer = make_buffer(&gpu, MIB as u64)?;
        destroy_buffer(&gpu, &buffer);
        // a draw, for what the device makes only when first asked to
        let pool_info = vk::CommandPoolCreateInfo {
            s_type: vk::structure_type::COMMAND_POOL_CREATE_INFO,
            next: null(),
            flags: 0,
            queue_family_index: 0,
        };
        let mut pool = 0u64;
        check!((gpu.f.create_command_pool)(
            device,
            &pool_info,
            null(),
            &mut pool
        ));
        let mut queue: *mut c_void = null_mut();
        unsafe { (gpu.f.get_device_queue)(device, 0, 0, &mut queue) };
        if graphics::round(&gpu, queue, pool, graphics::VARIANTS[0], 997)? != 0 {
            return Ok(true);
        }
        unsafe { (gpu.f.destroy_command_pool)(device, pool, null()) };
        unsafe { (gpu.f.destroy_device)(device, null()) };
    }
    let end = holdings();
    let (bytes, handles) = (end.0 - start.0, end.1 - start.1);
    // a device that is not released keeps about 70 KiB here
    let devices_leaked = bytes > MIB || handles > 8;
    println!(
        "devices      {DEVICES} cycles, grew {} KiB and {handles} handles",
        bytes / 1024
    );
    Ok(wrong != 0 || leaked || devices_leaked)
}

fn run(args: &[String]) -> Result<i32, i32> {
    if args.len() < 2 || args[1] != "--submit" {
        println!("usage: vulkan_test.exe --submit");
        return Ok(0);
    }
    let loader = load_driver(args.get(2).map(String::as_str))?;
    println!(
        "through: {}",
        if args.len() > 2 {
            "the Khronos loader"
        } else {
            "the driver directly"
        }
    );

    let instance_extensions = [c"VK_KHR_surface".as_ptr(), c"VK_KHR_win32_surface".as_ptr()];
    let device_extensions = [c"VK_KHR_swapchain".as_ptr()];
    let instance_info = vk::InstanceCreateInfo {
        s_type: vk::structure_type::INSTANCE_CREATE_INFO,
        next: null(),
        flags: 0,
        application_info: null(),
        enabled_layer_count: 0,
        enabled_layer_names: null(),
        enabled_extension_count: 2,
        enabled_extension_names: instance_extensions.as_ptr(),
    };
    let mut instance: *mut c_void = null_mut();
    check!((loader.create_instance)(
        &instance_info,
        null(),
        &mut instance
    ));
    let f = Functions::load(loader.get, instance)?;

    let mut count = 1u32;
    let mut physical: *mut c_void = null_mut();
    check!((f.enumerate_physical_devices)(
        instance,
        &mut count,
        &mut physical
    ));
    if count == 0 {
        println!("no supported GPU");
        return Err(1);
    }
    // VkPhysicalDeviceProperties, 8-byte aligned, read as bytes at the offsets of vk::properties
    let mut props = [0u64; vk::properties::SIZE / 8];
    unsafe { (f.get_physical_device_properties)(physical, props.as_mut_ptr().cast()) };
    let bytes: &[u8] =
        unsafe { slice::from_raw_parts(props.as_ptr().cast(), vk::properties::SIZE) };
    let api = u32::from_ne_bytes(bytes[vk::properties::APIVERSION..][..4].try_into().unwrap());
    let name_bytes = &bytes[vk::properties::DEVICENAME..][..vk::MAX_PHYSICAL_DEVICE_NAME_SIZE];
    let end = name_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_bytes.len());
    println!(
        "device: {}, Vulkan {}.{}",
        String::from_utf8_lossy(&name_bytes[..end]),
        vk::api_version_major(api),
        vk::api_version_minor(api)
    );

    let priority = 1.0f32;
    let queue_info = vk::DeviceQueueCreateInfo {
        s_type: vk::structure_type::DEVICE_QUEUE_CREATE_INFO,
        next: null(),
        flags: 0,
        queue_family_index: 0,
        queue_count: 1,
        queue_priorities: &priority,
    };
    let device_info = vk::DeviceCreateInfo {
        s_type: vk::structure_type::DEVICE_CREATE_INFO,
        next: null(),
        flags: 0,
        queue_create_info_count: 1,
        queue_create_infos: &queue_info,
        enabled_layer_count: 0,
        enabled_layer_names: null(),
        enabled_extension_count: 1,
        enabled_extension_names: device_extensions.as_ptr(),
        enabled_features: null(),
    };
    let mut device: *mut c_void = null_mut();
    check!((f.create_device)(
        physical,
        &device_info,
        null(),
        &mut device
    ));
    let gpu = Gpu { f, device };
    let mut queue: *mut c_void = null_mut();
    unsafe { (gpu.f.get_device_queue)(device, 0, 0, &mut queue) };

    // The output sits 4 bytes into its buffer, to exercise unaligned offsets,
    // and a neighbour buffer catches writes outside their bounds.
    let input = make_buffer(&gpu, IN_BYTES)?;
    let output = make_buffer(&gpu, 4 + OUT_BYTES as u64)?;
    let neighbour = make_buffer(&gpu, OUT_BYTES as u64)?;
    let in_words = mapped(input.data, 256);
    for (i, word) in in_words.iter_mut().enumerate() {
        *word = input_at(i as u32);
    }
    let neighbour_words = mapped(neighbour.data, OUT_BYTES / 4);
    neighbour_words.fill(0x5A5A_5A5A);
    let out_words = mapped(output.data, 1 + OUT_BYTES / 4);

    let bindings = [
        vk::DescriptorSetLayoutBinding {
            binding: 0,
            descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::SHADER_STAGE_COMPUTE_BIT,
            immutable_samplers: null(),
        },
        vk::DescriptorSetLayoutBinding {
            binding: 1,
            descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: vk::SHADER_STAGE_COMPUTE_BIT,
            immutable_samplers: null(),
        },
    ];
    let set_layout_info = vk::DescriptorSetLayoutCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        binding_count: 2,
        bindings: bindings.as_ptr(),
    };
    let mut set_layout = 0u64;
    check!((gpu.f.create_descriptor_set_layout)(
        device,
        &set_layout_info,
        null(),
        &mut set_layout
    ));
    let layout_info = vk::PipelineLayoutCreateInfo {
        s_type: vk::structure_type::PIPELINE_LAYOUT_CREATE_INFO,
        next: null(),
        flags: 0,
        set_layout_count: 1,
        set_layouts: &set_layout,
        push_constant_range_count: 0,
        push_constant_ranges: null(),
    };
    let mut layout = 0u64;
    check!((gpu.f.create_pipeline_layout)(
        device,
        &layout_info,
        null(),
        &mut layout
    ));
    let pool_size = vk::DescriptorPoolSize {
        descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: 2,
    };
    let pool_info = vk::DescriptorPoolCreateInfo {
        s_type: vk::structure_type::DESCRIPTOR_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        max_sets: 1,
        pool_size_count: 1,
        pool_sizes: &pool_size,
    };
    let mut pool = 0u64;
    check!((gpu.f.create_descriptor_pool)(
        device,
        &pool_info,
        null(),
        &mut pool
    ));
    let alloc = vk::DescriptorSetAllocateInfo {
        s_type: vk::structure_type::DESCRIPTOR_SET_ALLOCATE_INFO,
        next: null(),
        descriptor_pool: pool,
        descriptor_set_count: 1,
        set_layouts: &set_layout,
    };
    let mut set = 0u64;
    check!((gpu.f.allocate_descriptor_sets)(device, &alloc, &mut set));

    let command_pool_info = vk::CommandPoolCreateInfo {
        s_type: vk::structure_type::COMMAND_POOL_CREATE_INFO,
        next: null(),
        flags: 0,
        queue_family_index: 0,
    };
    let mut command_pool = 0u64;
    check!((gpu.f.create_command_pool)(
        device,
        &command_pool_info,
        null(),
        &mut command_pool
    ));
    let cb_alloc = vk::CommandBufferAllocateInfo {
        s_type: vk::structure_type::COMMAND_BUFFER_ALLOCATE_INFO,
        next: null(),
        command_pool,
        level: vk::COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: 1,
    };
    let mut commands: *mut c_void = null_mut();
    check!((gpu.f.allocate_command_buffers)(
        device,
        &cb_alloc,
        &mut commands
    ));

    let mut failed = 0i32;
    for case in CASES {
        let module = create_module(&gpu, &read_shader(case.name)?)?;
        let entries: [vk::SpecializationMapEntry; 4] =
            std::array::from_fn(|i| vk::SpecializationMapEntry {
                constant_id: i as u32,
                offset: 4 * i as u32,
                size: 4,
            });
        let constants = vk::SpecializationInfo {
            map_entry_count: 4,
            map_entries: entries.as_ptr(),
            data_size: size_of_val(&SPECIAL),
            data: SPECIAL.as_ptr().cast(),
        };
        let chosen = (case.name == "specialized").then_some(&constants);
        let pipeline = new_pipeline(&gpu, module, layout, chosen)?;

        // once with room for every result, once with too little
        for pass in 0..2 {
            let room = if pass == 0 {
                case.values
            } else {
                case.values - SHORT
            };
            let infos = [
                vk::DescriptorBufferInfo {
                    buffer: input.buffer,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                vk::DescriptorBufferInfo {
                    buffer: output.buffer,
                    offset: 4,
                    range: room as u64 * 4,
                },
            ];
            let write = vk::WriteDescriptorSet {
                s_type: vk::structure_type::WRITE_DESCRIPTOR_SET,
                next: null(),
                dst_set: set,
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 2,
                descriptor_type: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                image_info: null(),
                buffer_info: infos.as_ptr(),
                texel_buffer_view: null(),
            };
            unsafe { (gpu.f.update_descriptor_sets)(device, 1, &write, 0, null()) };
            out_words.fill(0xFFFF_FFFF);

            let begin = vk::CommandBufferBeginInfo {
                s_type: vk::structure_type::COMMAND_BUFFER_BEGIN_INFO,
                next: null(),
                flags: 0,
                inheritance_info: null(),
            };
            check!((gpu.f.begin_command_buffer)(commands, &begin));
            unsafe {
                (gpu.f.cmd_bind_pipeline)(commands, vk::PIPELINE_BIND_POINT_COMPUTE, pipeline);
                (gpu.f.cmd_bind_descriptor_sets)(
                    commands,
                    vk::PIPELINE_BIND_POINT_COMPUTE,
                    layout,
                    0,
                    1,
                    &set,
                    0,
                    null(),
                );
                let [x, y, z] = case.groups;
                (gpu.f.cmd_dispatch)(commands, x, y, z);
            }
            check!((gpu.f.end_command_buffer)(commands));
            let fence_info = vk::FenceCreateInfo {
                s_type: vk::structure_type::FENCE_CREATE_INFO,
                next: null(),
                flags: 0,
            };
            let mut fence = 0u64;
            check!((gpu.f.create_fence)(
                device,
                &fence_info,
                null(),
                &mut fence
            ));
            submit(&gpu, queue, commands, fence)?;
            check!((gpu.f.wait_for_fences)(
                device,
                1,
                &fence,
                vk::TRUE,
                u64::MAX
            ));
            unsafe { (gpu.f.destroy_fence)(device, fence, null()) };

            // out of bounds writes are clamped to the last element
            let mut wrong = 0i32;
            let mut outside = (out_words[0] != 0xFFFF_FFFF) as i32;
            let checked = if pass == 0 { room } else { room - 1 };
            for id in 0..checked {
                wrong += (out_words[1 + id as usize] != (case.reference)(id)) as i32;
            }
            for word in &out_words[1 + room as usize..] {
                outside += (*word != 0xFFFF_FFFF) as i32;
            }
            for word in neighbour_words.iter() {
                outside += (*word != 0x5A5A_5A5A) as i32;
            }
            println!(
                "{:<12} {:>4} results, {} wrong, {} written out of bounds",
                case.name, room, wrong, outside
            );
            failed += (wrong != 0 || outside != 0) as i32;
        }
        unsafe {
            (gpu.f.destroy_pipeline)(device, pipeline, null());
            (gpu.f.destroy_shader_module)(device, module, null());
        }
    }

    for variant in graphics::VARIANTS {
        let wrong = graphics::round(&gpu, queue, command_pool, variant, 1)?;
        println!("{:<12} {wrong} pixels wrong", variant.name);
        failed |= i32::from(wrong != 0);
    }

    failed |= i32::from(features::run(&gpu, queue, command_pool)?);
    failed |= i32::from(textures::run(&gpu, queue, command_pool)?);
    failed |= i32::from(transfers::run(&gpu, queue, command_pool)?);
    failed |= i32::from(transfers::fragmentation(&gpu)?);

    failed |= i32::from(window::run(
        &gpu,
        loader.get,
        instance,
        physical,
        queue,
        command_pool,
    )?);

    failed |= match test_buffers(&gpu, queue, commands) {
        Ok(bad) => bad as i32,
        Err(code) => code,
    };

    unsafe {
        (gpu.f.destroy_command_pool)(device, command_pool, null());
        (gpu.f.destroy_descriptor_pool)(device, pool, null());
    }
    destroy_buffer(&gpu, &input);
    destroy_buffer(&gpu, &output);
    destroy_buffer(&gpu, &neighbour);
    unsafe {
        (gpu.f.destroy_device)(device, null());
    }
    failed |= match test_lifetimes(gpu.f, physical, &device_info) {
        Ok(bad) => bad as i32,
        Err(code) => code,
    };
    unsafe {
        (gpu.f.destroy_instance)(instance, null());
    }
    Ok((failed != 0) as i32)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = match run(&args) {
        Ok(code) | Err(code) => code,
    };
    std::process::exit(code);
}
