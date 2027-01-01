//! The beginning of a Vulkan driver (ICD) for Haswell: enough to run compute
//! shaders with storage buffers and push constants. It is not conformant, so it
//! reports only Vulkan 1.0 and only what it can do.
//!
//! Submissions run one dispatch, or one batch of draws, at a time and wait for
//! the GPU, which makes fences trivially signalled. A barrier only ends a batch.
//!
//! Every entry point trusts the application to follow the Vulkan rules about the
//! pointers and handles it passes, as any driver must: a handle is the address
//! of the object it names.

// Each entry point is unsafe as a whole, for the reason above.
#![allow(unsafe_op_in_unsafe_fn, clippy::missing_safety_doc)]
// the linker announces the import library it writes
#![allow(linker_messages)]

mod graphics;
mod sampler;
mod stubs;
mod transfer;
pub mod vk;
mod wsi;

use std::ffi::{CStr, c_char, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

use graphics::*;
use hsw::gen75::codegen::{self, Buffers};
use hsw::gen75::compute::Compute;
use hsw::gen75::render::{Draw, Pipeline3d};
use hsw::ir::{self, Op, Program, Stage};
use hsw::kmt;
use sampler::*;
use stubs::*;
use transfer::*;
use wsi::*;

/// Where application memory is mapped: above the dispatch buffer, below the
/// 2 GB that general state reaches.
const MEMORY_VA: std::ops::Range<u64> = 0x1000_0000..0x8000_0000;
/// What we report and allow: the GPU's memory is the system's.
const HEAP_BYTES: u64 = 1 << 30;
const MAX_ALLOCATION: u64 = 512 << 20;
const PAGE_BYTES: u64 = 4096;
const BUFFER_ALIGN: u64 = 1024;
const BINDINGS: usize = ir::PUSH_BUFFER;
const _: () = assert!(ir::SETS * ir::SET_BINDINGS == BINDINGS);
const PUSH_BYTES: usize = 128;
/// The widest and tallest image.
const MAX_IMAGE: u32 = 4096;

/* ---- the GPU: one per process, as the addresses are fixed ---- */

struct Gpu {
    compute: Compute,
    push: kmt::Buffer,
    /// Made at the first draw.
    three_d: Option<Pipeline3d>,
    /// The push constants that draws not yet run read, if graphics wrote them.
    pushed: Option<[u32; PUSH_BYTES / 4]>,
    /// Address ranges taken by application memory, sorted.
    taken: Vec<std::ops::Range<u64>>,
    /// Where to look for the next address. Windows does not always map an
    /// address again soon after it was freed, so they are used in turn.
    cursor: u64,
}

impl Gpu {
    fn open() -> kmt::Result<Gpu> {
        let mut compute = Compute::new()?;
        let push = compute.alloc(MEMORY_VA.start, PAGE_BYTES as usize)?;
        let first = MEMORY_VA.start..MEMORY_VA.start + PAGE_BYTES;
        Ok(Gpu {
            compute,
            push,
            three_d: None,
            pushed: None,
            cursor: first.end,
            taken: vec![first],
        })
    }

    /// Adds a draw to the batch; `flush` runs it.
    fn draw(&mut self, draw: &Draw) -> kmt::Result {
        if self.three_d.is_none() {
            self.three_d = Some(Pipeline3d::new(self.compute.device_mut())?);
        }
        let three_d = self.three_d.as_mut().expect("just made");
        three_d.record(self.compute.device_mut(), draw)
    }

    /// Runs the draws gathered and waits for them.
    fn flush(&mut self) -> kmt::Result {
        match self.three_d.as_mut() {
            Some(three_d) => three_d.flush(self.compute.device_mut()),
            None => Ok(()),
        }
    }

    /// Starts the draws gathered, which the GPU runs before what follows.
    fn kick(&mut self) -> kmt::Result {
        match self.three_d.as_mut() {
            Some(three_d) => three_d.kick(self.compute.device_mut()),
            None => Ok(()),
        }
    }

    /// Puts the push constants where shaders read them, after the draws that
    /// read others have run.
    fn push_for_draw(&mut self, push: &[u32; PUSH_BYTES / 4]) -> kmt::Result {
        if self.pushed.as_ref() != Some(push) {
            self.flush()?;
            self.push.write(0, push);
            self.pushed = Some(*push);
        }
        Ok(())
    }

    /// The first gap of `size` bytes at or above `from`, and where it goes in
    /// the sorted list.
    fn gap(&self, from: u64, size: u64) -> Option<(u64, usize)> {
        let mut va = from;
        let mut at = self.taken.partition_point(|r| r.end <= from);
        while at < self.taken.len() && va + size > self.taken[at].start {
            va = self.taken[at].end;
            at += 1;
        }
        (va + size <= MEMORY_VA.end).then_some((va, at))
    }

    /// Memory of its own for one allocation.
    fn allocate(&mut self, size: u64) -> Option<kmt::Buffer> {
        /// Refused addresses to step over before giving up.
        const ATTEMPTS: u32 = 40;
        /// Refusals come in whole regions, so a retry jumps well clear.
        const STRIDE: u64 = 64 << 20;
        let size = size.next_multiple_of(PAGE_BYTES);
        let total: u64 = self.taken.iter().map(|r| r.end - r.start).sum();
        if total + size > HEAP_BYTES {
            return None;
        }
        let mut failure = None;
        for _ in 0..ATTEMPTS {
            let (va, at) = self
                .gap(self.cursor, size)
                .or_else(|| self.gap(MEMORY_VA.start, size))?;
            self.cursor = va + size;
            match self.compute.alloc(va, size as usize) {
                Ok(buffer) => {
                    self.taken.insert(at, va..va + size);
                    return Some(buffer);
                }
                Err(error) => {
                    self.cursor = va + size.max(STRIDE);
                    failure = Some(error);
                }
            }
        }
        if let Some(error) = failure {
            eprintln!("hsw-umd: {error}");
        }
        None
    }
}
/// Opened at the first use, closed with the last logical device, so that an
/// application which is done with Vulkan gets the memory back.
struct State {
    gpu: Option<Gpu>,
    devices: usize,
}

static STATE: Mutex<State> = Mutex::new(State {
    gpu: None,
    devices: 0,
});

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The open GPU, locked.
struct Locked(MutexGuard<'static, State>);

impl std::ops::Deref for Locked {
    type Target = Gpu;
    fn deref(&self) -> &Gpu {
        self.0.gpu.as_ref().expect("opened by gpu()")
    }
}

impl std::ops::DerefMut for Locked {
    fn deref_mut(&mut self) -> &mut Gpu {
        self.0.gpu.as_mut().expect("opened by gpu()")
    }
}

fn gpu() -> Option<Locked> {
    let mut state = state();
    if state.gpu.is_none() {
        match Gpu::open() {
            Ok(gpu) => state.gpu = Some(gpu),
            Err(error) => {
                eprintln!("hsw-umd: {error}");
                return None;
            }
        }
    }
    Some(Locked(state))
}
/* ---- objects ---- */

/// Dispatchable objects start with a slot the Vulkan loader owns.
#[repr(C)]
pub struct Dispatchable<T> {
    loader: usize,
    object: T,
}

fn dispatchable<T>(object: T) -> *mut Dispatchable<T> {
    Box::into_raw(Box::new(Dispatchable {
        loader: vk::LOADER_MAGIC,
        object,
    }))
}

pub struct Physical;
pub struct Queue;
pub struct Instance {
    physical: Dispatchable<Physical>,
}
pub struct Device {
    queue: Dispatchable<Queue>,
}

struct Memory {
    bytes: kmt::Buffer,
    size: u64,
}

struct Buffer {
    size: u64,
    offset: u64,
    memory: *const Memory,
}

struct Shader {
    words: Vec<u32>,
}

// each one is already on the heap, behind its handle
#[allow(clippy::large_enum_variant)]
enum Pipeline {
    Compute(ComputePipeline),
    Graphics(graphics::GraphicsPipeline),
}

struct ComputePipeline {
    /// How many descriptor sets its layout has.
    sets: usize,
    program: Program,
    /// A bit per binding the shader touches.
    uses: u64,
    /// The last kernels compiled: the buffers' places are part of the code.
    kernels: Mutex<Vec<(Buffers, Vec<u32>)>>,
}

/// Kernels kept per pipeline.
const KERNELS: usize = 8;

#[derive(Clone, Copy)]
struct Binding {
    buffer: *const Buffer,
    offset: u64,
    range: u64,
    /// Of a combined image sampler.
    view: *const graphics::View,
    sampler: *const hsw::gen75::render::Sampler,
}

struct Set {
    bindings: [Binding; BINDINGS],
    /// Which bindings take an offset when the set is bound, a bit each.
    dynamic: u32,
}

/// The descriptor sets bound at one bind point.
#[derive(Clone, Copy)]
struct Sets {
    set: [*const Set; ir::SETS],
    /// Each set's dynamic offsets, in the order of its dynamic bindings.
    offsets: [[u32; DYNAMIC]; ir::SETS],
}

/// Dynamic buffers in one descriptor set.
const DYNAMIC: usize = 12;

const NO_SETS: Sets = Sets {
    set: [ptr::null(); ir::SETS],
    offsets: [[0; DYNAMIC]; ir::SETS],
};

/// A set layout's handle: how far the bindings go, and above that a bit for
/// each dynamic one.
const BOUND_BITS: u32 = 32;

/// What is bound at a shader's buffer or texture slot, for a pipeline whose
/// layout has `sets` descriptor sets, with the dynamic offset added.
unsafe fn bound_at(bound: &Sets, sets: usize, slot: usize) -> Option<Binding> {
    let (set, binding) = if sets > 1 {
        (slot / ir::SET_BINDINGS, slot % ir::SET_BINDINGS)
    } else {
        (0, slot)
    };
    let descriptors = bound.set[set].as_ref()?;
    let mut found = descriptors.bindings[binding];
    if binding < 32 && descriptors.dynamic >> binding & 1 != 0 {
        let ordinal = (descriptors.dynamic & ((1 << binding) - 1)).count_ones();
        found.offset += u64::from(bound.offsets[set][ordinal as usize]);
    }
    Some(found)
}
#[derive(Default)]
struct DescriptorPool {
    /// Boxed, so that a set stays where its handle says.
    #[allow(clippy::vec_box)]
    sets: Vec<Box<Set>>,
}

#[derive(Clone)]
enum Command {
    Dispatch(Dispatch),
    /// A dispatch whose group counts are read from a buffer when it runs.
    DispatchIndirect(Dispatch, *const Buffer, u64),
    Graphics(graphics::Work),
    Transfer(transfer::Transfer),
    /// A barrier: what was drawn has to be done.
    Flush,
}

#[derive(Clone, Copy)]
struct Dispatch {
    pipeline: *const ComputePipeline,
    set: Sets,
    groups: [u32; 3],
    push: [u32; PUSH_BYTES / 4],
}

pub struct Commands {
    pipeline: *const ComputePipeline,
    bound: graphics::Bound,
    /// The render pass, its framebuffer and the subpass.
    pass: (
        *const graphics::RenderPass,
        *const graphics::Framebuffer,
        usize,
    ),
    /// A secondary buffer recorded to run inside a render pass.
    continues_pass: bool,
    set: Sets,
    push: [u32; PUSH_BYTES / 4],
    list: Vec<Command>,
    status: vk::Result,
}

impl Commands {
    fn new() -> Commands {
        Commands {
            pipeline: ptr::null(),
            bound: graphics::Bound::default(),
            pass: (ptr::null(), ptr::null(), 0),
            continues_pass: false,
            set: NO_SETS,
            push: [0; PUSH_BYTES / 4],
            list: Vec::new(),
            status: vk::SUCCESS,
        }
    }
}

#[derive(Default)]
struct CommandPool {
    buffers: Vec<*mut Dispatchable<Commands>>,
}

struct Fence {
    signalled: AtomicBool,
}

type InstanceHandle = *mut Dispatchable<Instance>;
type PhysicalHandle = *mut Dispatchable<Physical>;
type DeviceHandle = *mut Dispatchable<Device>;
type QueueHandle = *mut Dispatchable<Queue>;
type CommandsHandle = *mut Dispatchable<Commands>;
/// Allocation callbacks are not used.
type Allocator = *const c_void;

fn handle<T>(object: T) -> u64 {
    Box::into_raw(Box::new(object)) as u64
}

unsafe fn object<'a, T>(handle: u64) -> &'a mut T {
    &mut *(handle as *mut T)
}

unsafe fn destroy<T>(handle: u64) {
    if handle != 0 {
        drop(Box::from_raw(handle as *mut T));
    }
}

/// A slice of `count` elements, which may be none at a null pointer.
unsafe fn slice<'a, T>(data: *const T, count: u32) -> &'a [T] {
    if count == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(data, count as usize)
    }
}

/// Two-call enumeration of a list.
unsafe fn enumerate<T: Copy>(from: &[T], count: *mut u32, to: *mut T) -> vk::Result {
    if to.is_null() {
        *count = from.len() as u32;
        return vk::SUCCESS;
    }
    let n = (*count as usize).min(from.len());
    ptr::copy_nonoverlapping(from.as_ptr(), to, n);
    *count = n as u32;
    if n < from.len() {
        vk::INCOMPLETE
    } else {
        vk::SUCCESS
    }
}

/* ---- instance and physical device ---- */

unsafe extern "system" fn create_instance(
    info: *const vk::InstanceCreateInfo,
    _: Allocator,
    out: *mut InstanceHandle,
) -> vk::Result {
    let names = (*info).enabled_extension_names;
    if !offered(&INSTANCE_EXTENSIONS, names, (*info).enabled_extension_count) {
        return vk::ERROR_EXTENSION_NOT_PRESENT;
    }
    *out = dispatchable(Instance {
        physical: Dispatchable {
            loader: vk::LOADER_MAGIC,
            object: Physical,
        },
    });
    vk::SUCCESS
}

unsafe extern "system" fn destroy_instance(instance: InstanceHandle, _: Allocator) {
    destroy::<Dispatchable<Instance>>(instance as u64);
}

/// The extensions, with the revision of each that is implemented.
const INSTANCE_EXTENSIONS: [(&str, u32); 2] = [("VK_KHR_surface", 25), ("VK_KHR_win32_surface", 6)];
const DEVICE_EXTENSIONS: [(&str, u32); 1] = [("VK_KHR_swapchain", 70)];

unsafe fn extensions(
    of: &[(&str, u32)],
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    if out.is_null() {
        *count = of.len() as u32;
        return vk::SUCCESS;
    }
    let n = (*count as usize).min(of.len());
    for (i, &(name, spec_version)) in of[..n].iter().enumerate() {
        let mut to = vk::ExtensionProperties {
            name: [0; 256],
            spec_version,
        };
        to.name[..name.len()].copy_from_slice(name.as_bytes());
        out.add(i).write(to);
    }
    *count = n as u32;
    if n < of.len() {
        vk::INCOMPLETE
    } else {
        vk::SUCCESS
    }
}

/// Whether every extension asked for is one of these.
unsafe fn offered(of: &[(&str, u32)], names: *const *const c_char, count: u32) -> bool {
    slice(names, count).iter().all(|&name| {
        let name = CStr::from_ptr(name).to_bytes();
        of.iter().any(|(known, _)| known.as_bytes() == name)
    })
}

unsafe extern "system" fn enumerate_instance_extensions(
    _: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    extensions(&INSTANCE_EXTENSIONS, count, out)
}

unsafe extern "system" fn enumerate_device_extensions(
    _: PhysicalHandle,
    _: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    extensions(&DEVICE_EXTENSIONS, count, out)
}
unsafe extern "system" fn enumerate_physical_devices(
    instance: InstanceHandle,
    count: *mut u32,
    out: *mut PhysicalHandle,
) -> vk::Result {
    let physical: PhysicalHandle = &raw mut (*instance).object.physical;
    let found = usize::from(gpu().is_some());
    // only a logical device keeps the GPU open
    let mut state = state();
    if state.devices == 0 {
        state.gpu = None;
    }
    drop(state);
    enumerate(&[physical][..found], count, out)
}

unsafe extern "system" fn get_properties(_: PhysicalHandle, out: *mut u8) {
    use vk::properties as at;
    ptr::write_bytes(out, 0, at::SIZE);
    let word = |offset: usize, value: u32| out.add(offset).cast::<u32>().write_unaligned(value);
    let long = |offset: usize, value: u64| out.add(offset).cast::<u64>().write_unaligned(value);
    word(at::APIVERSION, vk::API_VERSION_1_0);
    word(at::DRIVERVERSION, 1);
    word(at::VENDORID, 0x8086);
    word(at::DEVICEID, 0x0412);
    word(at::DEVICETYPE, vk::PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    let name = c"Intel HD 4600 (hsw-umd, experimental)".to_bytes_with_nul();
    ptr::copy_nonoverlapping(name.as_ptr(), out.add(at::DEVICENAME), name.len());

    word(at::LIMITS_MAXSTORAGEBUFFERRANGE, MAX_ALLOCATION as u32);
    word(at::LIMITS_MAXMEMORYALLOCATIONCOUNT, 4096);
    word(at::LIMITS_MAXSAMPLERALLOCATIONCOUNT, 4000);
    word(at::LIMITS_MAXBOUNDDESCRIPTORSETS, ir::SETS as u32);
    let bindings = BINDINGS as u32;
    word(at::LIMITS_MAXPERSTAGEDESCRIPTORSTORAGEBUFFERS, bindings);
    word(at::LIMITS_MAXDESCRIPTORSETSTORAGEBUFFERS, bindings);
    word(at::LIMITS_MAXPERSTAGERESOURCES, bindings);
    word(at::LIMITS_MAXPUSHCONSTANTSSIZE, PUSH_BYTES as u32);
    for axis in 0..3 {
        word(at::LIMITS_MAXCOMPUTEWORKGROUPCOUNT + axis * 4, 0xFFFF);
        word(at::LIMITS_MAXCOMPUTEWORKGROUPSIZE + axis * 4, ir::MAX_LOCAL);
    }
    word(at::LIMITS_MAXCOMPUTEWORKGROUPINVOCATIONS, ir::MAX_LOCAL);
    word(at::LIMITS_MAXCOMPUTESHAREDMEMORYSIZE, ir::MAX_SHARED * 4);
    long(at::LIMITS_MINMEMORYMAPALIGNMENT, 64); // size_t
    word(at::LIMITS_MAXIMAGEDIMENSION1D, MAX_IMAGE);
    word(at::LIMITS_MAXIMAGEDIMENSION2D, MAX_IMAGE);
    word(at::LIMITS_MAXFRAMEBUFFERWIDTH, MAX_IMAGE);
    word(at::LIMITS_MAXFRAMEBUFFERHEIGHT, MAX_IMAGE);
    word(at::LIMITS_MAXFRAMEBUFFERLAYERS, 1);
    word(at::LIMITS_FRAMEBUFFERCOLORSAMPLECOUNTS, 1);
    word(at::LIMITS_MAXCOLORATTACHMENTS, ir::MAX_TARGETS as u32);
    word(at::LIMITS_MAXDRAWINDEXEDINDEXVALUE, !0);
    word(at::LIMITS_MAXUNIFORMBUFFERRANGE, 1 << 16);
    word(
        at::LIMITS_MAXPERSTAGEDESCRIPTORUNIFORMBUFFERS,
        BINDINGS as u32,
    );
    word(at::LIMITS_MAXDESCRIPTORSETUNIFORMBUFFERS, BINDINGS as u32);
    long(at::LIMITS_MINUNIFORMBUFFEROFFSETALIGNMENT, 16);
    word(at::LIMITS_MAXDESCRIPTORSETUNIFORMBUFFERSDYNAMIC, 8);
    word(at::LIMITS_MAXDESCRIPTORSETSTORAGEBUFFERSDYNAMIC, 4);
    word(at::LIMITS_MAXVIEWPORTS, 1);
    for axis in 0..2 {
        word(at::LIMITS_MAXVIEWPORTDIMENSIONS + axis * 4, MAX_IMAGE);
    }
    let range = |offset: usize, low: f32, high: f32| {
        word(offset, low.to_bits());
        word(offset + 4, high.to_bits());
    };
    range(at::LIMITS_VIEWPORTBOUNDSRANGE, -8192.0, 8191.0);
    range(at::LIMITS_LINEWIDTHRANGE, 1.0, 1.0);
    range(at::LIMITS_POINTSIZERANGE, 1.0, 1.0);
    let locations = ir::MAX_LOCATIONS;
    word(at::LIMITS_MAXVERTEXINPUTATTRIBUTES, ir::MAX_ATTRIBUTES);
    word(
        at::LIMITS_MAXVERTEXINPUTBINDINGS,
        graphics::VERTEX_BINDINGS as u32,
    );
    word(at::LIMITS_MAXVERTEXINPUTATTRIBUTEOFFSET, 2047);
    word(at::LIMITS_MAXVERTEXINPUTBINDINGSTRIDE, 2048);
    word(at::LIMITS_MAXVERTEXOUTPUTCOMPONENTS, 4 * locations);
    word(at::LIMITS_MAXFRAGMENTINPUTCOMPONENTS, 4 * locations);
    word(
        at::LIMITS_MAXFRAGMENTOUTPUTATTACHMENTS,
        ir::MAX_TARGETS as u32,
    );
    long(at::LIMITS_MINSTORAGEBUFFEROFFSETALIGNMENT, 4);
    long(at::LIMITS_NONCOHERENTATOMSIZE, 64);
}

unsafe extern "system" fn get_features(_: PhysicalHandle, out: *mut u8) {
    ptr::write_bytes(out, 0, vk::properties::FEATURES_SIZE);
    // fillModeNonSolid, the fourteenth VkBool32. Lines only: filling with
    // points is refused when the pipeline is made.
    out.add(13 * 4).cast::<u32>().write(1);
}

unsafe extern "system" fn get_memory_properties(
    _: PhysicalHandle,
    out: *mut vk::PhysicalDeviceMemoryProperties,
) {
    let mut m = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 1,
        memory_types: Default::default(),
        memory_heap_count: 1,
        memory_heaps: Default::default(),
    };
    m.memory_types[0].property_flags = vk::MEMORY_PROPERTY_ALL;
    m.memory_heaps[0] = vk::MemoryHeap {
        size: HEAP_BYTES,
        flags: vk::MEMORY_HEAP_DEVICE_LOCAL_BIT,
    };
    out.write(m);
}

unsafe extern "system" fn get_queue_family_properties(
    _: PhysicalHandle,
    count: *mut u32,
    out: *mut vk::QueueFamilyProperties,
) {
    let family = vk::QueueFamilyProperties {
        queue_flags: vk::QUEUE_GRAPHICS_BIT | vk::QUEUE_COMPUTE_BIT | vk::QUEUE_TRANSFER_BIT,
        queue_count: 1,
        timestamp_valid_bits: 0,
        min_image_transfer_granularity: [1; 3],
    };
    enumerate(&[family], count, out);
}

unsafe extern "system" fn get_format_properties(
    _: PhysicalHandle,
    format: u32,
    out: *mut [u32; 3],
) {
    // linear tiling, optimal tiling, buffers
    let attachment = vk::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    let vertex = match graphics::attribute_format(format) {
        Some(_) => vk::FORMAT_FEATURE_VERTEX_BUFFER_BIT,
        None => 0,
    };
    let color = attachment
        | vk::FORMAT_FEATURE_SAMPLED_IMAGE_BIT
        | vk::FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT
        | vk::FORMAT_FEATURE_BLIT_SRC_BIT
        | vk::FORMAT_FEATURE_BLIT_DST_BIT;
    out.write(match format {
        vk::FORMAT_R8G8B8A8_UNORM | vk::FORMAT_R32G32B32A32_SFLOAT => [color, color, vertex],
        vk::FORMAT_B8G8R8A8_UNORM
        | vk::FORMAT_R8G8B8A8_SRGB
        | vk::FORMAT_B8G8R8A8_SRGB
        | vk::FORMAT_R16G16B16A16_SFLOAT
        | vk::FORMAT_R8G8_UNORM
        | vk::FORMAT_R8_UNORM => [color, color, vertex],
        depth if graphics::is_depth(depth) => {
            [0, vk::FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, 0]
        }
        _ => [0, 0, vertex],
    });
}

unsafe extern "system" fn get_image_format_properties(
    physical: PhysicalHandle,
    format: u32,
    image_type: u32,
    tiling: u32,
    usage: u32,
    flags: u32,
    out: *mut vk::ImageFormatProperties,
) -> vk::Result {
    let mut features = [0; 3];
    get_format_properties(physical, format, &mut features);
    // optimal tiling is 0; both are linear inside
    let features = features[usize::from(tiling == 0)];
    // the image usage bits and the format features each needs
    let needs = [
        (
            vk::IMAGE_USAGE_SAMPLED_BIT,
            vk::FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
        ),
        (
            vk::IMAGE_USAGE_STORAGE_BIT,
            vk::FORMAT_FEATURE_STORAGE_IMAGE_BIT,
        ),
        (
            vk::IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            vk::FORMAT_FEATURE_COLOR_ATTACHMENT_BIT,
        ),
        (
            vk::IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            vk::FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT,
        ),
    ];
    let missing = needs
        .iter()
        .any(|&(used, feature)| usage & used != 0 && features & feature == 0);
    if image_type != vk::IMAGE_TYPE_2D || features == 0 || flags != 0 || missing {
        return vk::ERROR_FORMAT_NOT_SUPPORTED;
    }
    out.write(vk::ImageFormatProperties {
        max_extent: vk::Extent3D {
            width: MAX_IMAGE,
            height: MAX_IMAGE,
            depth: 1,
        },
        max_mip_levels: match features & vk::FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT {
            0 => u32::BITS - MAX_IMAGE.leading_zeros(),
            _ => 1,
        },
        max_array_layers: 1,
        sample_counts: 1,
        max_resource_size: MAX_ALLOCATION,
    });
    vk::SUCCESS
}
unsafe extern "system" fn get_sparse_image_format_properties(
    _: PhysicalHandle,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    count: *mut u32,
    _: *mut c_void,
) {
    *count = 0;
}

/* ---- device and queue ---- */

unsafe extern "system" fn create_device(
    _: PhysicalHandle,
    info: *const vk::DeviceCreateInfo,
    _: Allocator,
    out: *mut DeviceHandle,
) -> vk::Result {
    let names = (*info).enabled_extension_names;
    if !offered(&DEVICE_EXTENSIONS, names, (*info).enabled_extension_count) {
        return vk::ERROR_EXTENSION_NOT_PRESENT;
    }
    let Some(mut gpu) = gpu() else {
        return vk::ERROR_INITIALIZATION_FAILED;
    };
    gpu.0.devices += 1;
    drop(gpu);
    *out = dispatchable(Device {
        queue: Dispatchable {
            loader: vk::LOADER_MAGIC,
            object: Queue,
        },
    });
    vk::SUCCESS
}

unsafe extern "system" fn destroy_device(device: DeviceHandle, _: Allocator) {
    if device.is_null() {
        return;
    }
    destroy::<Dispatchable<Device>>(device as u64);
    let mut state = state();
    state.devices = state.devices.saturating_sub(1);
    if state.devices == 0 {
        state.gpu = None;
    }
}

unsafe extern "system" fn get_device_queue(
    device: DeviceHandle,
    _: u32,
    _: u32,
    out: *mut QueueHandle,
) {
    *out = &raw mut (*device).object.queue;
}

unsafe extern "system" fn queue_wait_idle(_: QueueHandle) -> vk::Result {
    vk::SUCCESS
}

unsafe extern "system" fn device_wait_idle(_: DeviceHandle) -> vk::Result {
    vk::SUCCESS
}

/* ---- memory and buffers ---- */

unsafe extern "system" fn allocate_memory(
    _: DeviceHandle,
    info: *const vk::MemoryAllocateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let size = (*info).allocation_size;
    if size == 0 || size > MAX_ALLOCATION {
        return vk::ERROR_OUT_OF_DEVICE_MEMORY;
    }
    let Some(bytes) = gpu().and_then(|mut gpu| gpu.allocate(size)) else {
        return vk::ERROR_OUT_OF_DEVICE_MEMORY;
    };
    *out = handle(Memory { bytes, size });
    vk::SUCCESS
}

unsafe extern "system" fn free_memory(_: DeviceHandle, memory: u64, _: Allocator) {
    if memory == 0 {
        return;
    }
    let va = object::<Memory>(memory).bytes.address();
    // the lock is held so that the address is not reused before it is unmapped
    let mut state = state();
    destroy::<Memory>(memory);
    if let Some(gpu) = state.gpu.as_mut() {
        gpu.taken.retain(|r| r.start != va);
    }
}

unsafe extern "system" fn map_memory(
    _: DeviceHandle,
    memory: u64,
    offset: u64,
    _: u64,
    _: u32,
    out: *mut *mut u8,
) -> vk::Result {
    let m: &Memory = object(memory);
    *out = m.bytes.as_ptr().add(offset as usize);
    vk::SUCCESS
}
unsafe extern "system" fn unmap_memory(_: DeviceHandle, _: u64) {}

/// The memory is coherent: flushing and invalidating have nothing to do.
unsafe extern "system" fn flush_memory(_: DeviceHandle, _: u32, _: *const c_void) -> vk::Result {
    vk::SUCCESS
}

unsafe extern "system" fn create_buffer(
    _: DeviceHandle,
    info: *const vk::BufferCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = handle(Buffer {
        size: (*info).size,
        offset: 0,
        memory: ptr::null(),
    });
    vk::SUCCESS
}

unsafe extern "system" fn destroy_buffer(_: DeviceHandle, buffer: u64, _: Allocator) {
    destroy::<Buffer>(buffer);
}

unsafe extern "system" fn get_buffer_memory_requirements(
    _: DeviceHandle,
    buffer: u64,
    out: *mut vk::MemoryRequirements,
) {
    let b: &Buffer = object(buffer);
    out.write(vk::MemoryRequirements {
        size: b.size.next_multiple_of(BUFFER_ALIGN),
        alignment: BUFFER_ALIGN,
        memory_type_bits: 1,
    });
}

unsafe extern "system" fn bind_buffer_memory(
    _: DeviceHandle,
    buffer: u64,
    memory: u64,
    offset: u64,
) -> vk::Result {
    let b: &mut Buffer = object(buffer);
    b.memory = memory as *const Memory;
    b.offset = offset;
    vk::SUCCESS
}

/* ---- shaders and pipelines ---- */

unsafe extern "system" fn create_shader_module(
    _: DeviceHandle,
    info: *const vk::ShaderModuleCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let info = &*info;
    let words = slice(info.code, (info.code_size / 4) as u32).to_vec();
    *out = handle(Shader { words });
    vk::SUCCESS
}

unsafe extern "system" fn destroy_shader_module(_: DeviceHandle, shader: u64, _: Allocator) {
    destroy::<Shader>(shader);
}

/// The layout objects carry nothing: the shader says what it uses.
unsafe extern "system" fn create_descriptor_set_layout(
    _: DeviceHandle,
    info: *const vk::DescriptorSetLayoutCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    for b in slice((*info).bindings, (*info).binding_count) {
        let sampled = b.descriptor_type == vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        if b.binding as usize >= BINDINGS
            || b.descriptor_count != 1
            // samplers fixed in the layout are not implemented
            || sampled && !b.immutable_samplers.is_null()
            || dynamic(b.descriptor_type) && b.binding >= BOUND_BITS
            || !(dynamic(b.descriptor_type)
                || matches!(
                    b.descriptor_type,
                    vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                        | vk::DESCRIPTOR_TYPE_STORAGE_BUFFER
                        | vk::DESCRIPTOR_TYPE_UNIFORM_BUFFER
                ))
        {
            return vk::ERROR_FEATURE_NOT_PRESENT;
        }
    }
    // the handle says how far the bindings go
    let bindings = slice((*info).bindings, (*info).binding_count);
    let bound = bindings
        .iter()
        .map(|b| u64::from(b.binding) + 1)
        .max()
        .unwrap_or(1);
    let mask = bindings
        .iter()
        .filter(|b| dynamic(b.descriptor_type))
        .fold(0u32, |mask, b| mask | 1 << b.binding);
    if mask.count_ones() as usize > DYNAMIC {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    *out = u64::from(mask) << BOUND_BITS | bound;
    vk::SUCCESS
}

fn dynamic(descriptor_type: u32) -> bool {
    matches!(
        descriptor_type,
        vk::DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC | vk::DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
    )
}

unsafe extern "system" fn create_pipeline_layout(
    _: DeviceHandle,
    info: *const vk::PipelineLayoutCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let info = &*info;
    let ranges = slice(info.push_constant_ranges, info.push_constant_range_count);
    let too_far =
        |r: &vk::PushConstantRange| u64::from(r.offset) + u64::from(r.size) > PUSH_BYTES as u64;
    // several sets share the slots out between them
    let layouts = slice(info.set_layouts, info.set_layout_count);
    let crowded = layouts.len() > 1
        && layouts
            .iter()
            .any(|&l| l & u64::from(u32::MAX) > ir::SET_BINDINGS as u64);
    if layouts.len() > ir::SETS || crowded || ranges.iter().any(too_far) {
        return vk::ERROR_FEATURE_NOT_PRESENT;
    }
    // the handle says how many sets there are
    *out = layouts.len().max(1) as u64;
    vk::SUCCESS
}

/// Destroying a layout.
unsafe extern "system" fn destroy_nothing(_: DeviceHandle, _: u64, _: Allocator) {}

/// The program of a pipeline, checked to compile.
fn build(words: &[u32], specialization: &[(u32, u32)]) -> Result<ComputePipeline, String> {
    let program = hsw::spirv::translate_specialized(words, specialization)?;
    if program.stage != Stage::Compute {
        return Err("not a compute shader".into());
    }
    if !program.has_writes() {
        return Err("shader writes nothing".into());
    }
    // where the buffers are is only known at dispatch
    let anywhere: Buffers = [codegen::Buffer {
        offset: 0,
        dwords: 1,
    }; ir::BUFFERS];
    codegen::compile(&program, &anywhere)
        .map_err(|e| format!("shader could not be compiled: {e:?}"))?;
    let mut uses = 0;
    for i in &program.inst {
        let slot = match i.op {
            Op::Load | Op::Write => i.imm,
            Op::Atomic | Op::Cmpxchg => i.imm & 0xFF,
            _ => continue,
        };
        if (slot as usize) < BINDINGS {
            uses |= 1 << slot;
        }
    }
    let kernels = Mutex::new(Vec::new());
    Ok(ComputePipeline {
        sets: 1,
        program,
        uses,
        kernels,
    })
}

/// The `(constant id, value)` pairs an application gave, if any.
unsafe fn specialization(info: *const vk::SpecializationInfo) -> Result<Vec<(u32, u32)>, String> {
    if info.is_null() {
        return Ok(Vec::new());
    }
    let info = &*info;
    slice(info.map_entries, info.map_entry_count)
        .iter()
        .map(|entry| {
            let end = (entry.offset as usize).checked_add(4);
            if entry.size != 4 || end.is_none_or(|end| end > info.data_size) {
                return Err("unsupported specialization constant".to_string());
            }
            let at = info.data.cast::<u8>().add(entry.offset as usize);
            Ok((entry.constant_id, at.cast::<u32>().read_unaligned()))
        })
        .collect()
}

unsafe extern "system" fn create_compute_pipelines(
    _: DeviceHandle,
    _: u64,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let mut result = vk::SUCCESS;
    for (i, info) in slice(infos, count).iter().enumerate() {
        let shader: &Shader = object(info.stage.module);
        let built = specialization(info.stage.specialization_info).and_then(|constants| {
            // an internal error must not take the application down
            std::panic::catch_unwind(|| build(&shader.words, &constants))
                .unwrap_or_else(|_| Err("internal compiler error".into()))
        });
        *out.add(i) = match built {
            Ok(mut pipeline) => {
                pipeline.sets = info.layout as usize;
                handle(Pipeline::Compute(pipeline))
            }
            Err(error) => {
                eprintln!("hsw-umd: cannot build pipeline: {error}");
                result = vk::ERROR_INITIALIZATION_FAILED;
                0
            }
        };
    }
    result
}

unsafe extern "system" fn destroy_pipeline(_: DeviceHandle, pipeline: u64, _: Allocator) {
    destroy::<Pipeline>(pipeline);
}

/* ---- descriptors ---- */

unsafe extern "system" fn create_descriptor_pool(
    _: DeviceHandle,
    _: *const vk::DescriptorPoolCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = handle(DescriptorPool::default());
    vk::SUCCESS
}

unsafe extern "system" fn destroy_descriptor_pool(_: DeviceHandle, pool: u64, _: Allocator) {
    destroy::<DescriptorPool>(pool);
}

unsafe extern "system" fn allocate_descriptor_sets(
    _: DeviceHandle,
    info: *const vk::DescriptorSetAllocateInfo,
    out: *mut u64,
) -> vk::Result {
    let pool: &mut DescriptorPool = object((*info).descriptor_pool);
    for i in 0..(*info).descriptor_set_count as usize {
        let unbound = Binding {
            buffer: ptr::null(),
            offset: 0,
            range: 0,
            view: ptr::null(),
            sampler: ptr::null(),
        };
        let layout = *(*info).set_layouts.add(i);
        let mut set = Box::new(Set {
            bindings: [unbound; BINDINGS],
            dynamic: (layout >> BOUND_BITS) as u32,
        });
        *out.add(i) = &raw mut *set as u64;
        pool.sets.push(set); // freed with the pool
    }
    vk::SUCCESS
}

unsafe extern "system" fn free_descriptor_sets(
    _: DeviceHandle,
    pool: u64,
    count: u32,
    sets: *const u64,
) -> vk::Result {
    let pool: &mut DescriptorPool = object(pool);
    let sets = slice(sets, count);
    pool.sets
        .retain(|set| !sets.contains(&(&raw const **set as u64)));
    vk::SUCCESS
}

unsafe extern "system" fn reset_descriptor_pool(_: DeviceHandle, pool: u64, _: u32) -> vk::Result {
    object::<DescriptorPool>(pool).sets = Vec::new();
    vk::SUCCESS
}

unsafe extern "system" fn update_descriptor_sets(
    _: DeviceHandle,
    count: u32,
    writes: *const vk::WriteDescriptorSet,
    _: u32,
    _: *const c_void,
) {
    for write in slice(writes, count) {
        let set: &mut Set = object(write.dst_set);
        let targets = set.bindings.iter_mut().skip(write.dst_binding as usize);
        if write.descriptor_type == vk::DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER {
            let images = write.image_info.cast::<vk::DescriptorImageInfo>();
            for (target, info) in targets.zip(slice(images, write.descriptor_count)) {
                target.view = info.image_view as *const graphics::View;
                target.sampler = info.sampler as *const _;
            }
            continue;
        }
        let infos = slice(write.buffer_info, write.descriptor_count);
        for (target, info) in targets.zip(infos) {
            target.buffer = info.buffer as *const Buffer;
            target.offset = info.offset;
            target.range = info.range;
        }
    }
}

/* ---- command buffers ---- */

unsafe extern "system" fn create_command_pool(
    _: DeviceHandle,
    _: *const vk::CommandPoolCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = handle(CommandPool::default());
    vk::SUCCESS
}

unsafe extern "system" fn destroy_command_pool(_: DeviceHandle, pool: u64, _: Allocator) {
    if pool == 0 {
        return;
    }
    for &commands in &object::<CommandPool>(pool).buffers {
        destroy::<Dispatchable<Commands>>(commands as u64);
    }
    destroy::<CommandPool>(pool);
}

unsafe extern "system" fn allocate_command_buffers(
    _: DeviceHandle,
    info: *const vk::CommandBufferAllocateInfo,
    out: *mut CommandsHandle,
) -> vk::Result {
    let pool: &mut CommandPool = object((*info).command_pool);
    for i in 0..(*info).command_buffer_count as usize {
        let commands = dispatchable(Commands::new()); // freed with the pool
        pool.buffers.push(commands);
        *out.add(i) = commands;
    }
    vk::SUCCESS
}

unsafe extern "system" fn free_command_buffers(
    _: DeviceHandle,
    pool: u64,
    count: u32,
    buffers: *const CommandsHandle,
) {
    let pool: &mut CommandPool = object(pool);
    for &commands in slice(buffers, count) {
        // only what this pool still owns, so that nothing is freed twice
        if let Some(at) = pool.buffers.iter().position(|&own| own == commands) {
            pool.buffers.swap_remove(at);
            destroy::<Dispatchable<Commands>>(commands as u64);
        }
    }
}

unsafe extern "system" fn reset_command_buffer(commands: CommandsHandle, _: u32) -> vk::Result {
    (*commands).object = Commands::new();
    vk::SUCCESS
}

unsafe extern "system" fn reset_command_pool(_: DeviceHandle, pool: u64, _: u32) -> vk::Result {
    for &commands in &object::<CommandPool>(pool).buffers {
        (*commands).object = Commands::new();
    }
    vk::SUCCESS
}

unsafe extern "system" fn begin_command_buffer(
    commands: CommandsHandle,
    info: *const vk::CommandBufferBeginInfo,
) -> vk::Result {
    (*commands).object = Commands::new();
    // VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT
    (*commands).object.continues_pass = (*info).flags & 2 != 0;
    vk::SUCCESS
}

unsafe extern "system" fn end_command_buffer(commands: CommandsHandle) -> vk::Result {
    (*commands).object.status
}

unsafe extern "system" fn cmd_bind_pipeline(commands: CommandsHandle, _: u32, pipeline: u64) {
    let c = &mut (*commands).object;
    match object::<Pipeline>(pipeline) {
        Pipeline::Compute(compute) => c.pipeline = compute,
        Pipeline::Graphics(graphics) => c.bound.pipeline = graphics,
    }
}

unsafe extern "system" fn cmd_bind_descriptor_sets(
    commands: CommandsHandle,
    bind_point: u32,
    _: u64,
    first: u32,
    count: u32,
    sets: *const u64,
    offset_count: u32,
    offsets: *const u32,
) {
    let c = &mut (*commands).object;
    let bound = match bind_point {
        vk::PIPELINE_BIND_POINT_GRAPHICS => &mut c.bound.set,
        _ => &mut c.set,
    };
    // the offsets go to the dynamic bindings, set after set
    let mut offsets = slice(offsets, offset_count).iter();
    for (at, &set) in (first as usize..ir::SETS).zip(slice(sets, count)) {
        let set = set as *const Set;
        bound.set[at] = set;
        let taken = set.as_ref().map_or(0, |s| s.dynamic.count_ones());
        for (to, &from) in bound.offsets[at]
            .iter_mut()
            .zip(offsets.by_ref().take(taken as usize))
        {
            *to = from;
        }
    }
}
unsafe extern "system" fn cmd_push_constants(
    commands: CommandsHandle,
    _: u64,
    _: u32,
    offset: u32,
    size: u32,
    values: *const u8,
) {
    let c = &mut (*commands).object;
    let (offset, size) = (offset as usize, size as usize);
    if offset > PUSH_BYTES || size > PUSH_BYTES - offset {
        c.status = vk::ERROR_FEATURE_NOT_PRESENT;
    } else {
        ptr::copy_nonoverlapping(values, c.push.as_mut_ptr().cast::<u8>().add(offset), size);
    }
}

unsafe extern "system" fn cmd_dispatch_indirect(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
) {
    let before = (*commands).object.list.len();
    cmd_dispatch(commands, 1, 1, 1);
    let c = &mut (*commands).object;
    if c.list.len() == before {
        return;
    }
    if let Some(Command::Dispatch(dispatch)) = c.list.pop() {
        let buffer = buffer as *const Buffer;
        c.list
            .push(Command::DispatchIndirect(dispatch, buffer, offset));
    }
}

unsafe extern "system" fn cmd_dispatch(commands: CommandsHandle, x: u32, y: u32, z: u32) {
    let c = &mut (*commands).object;
    let groups = [x, y, z];
    if groups.contains(&0) {
        return;
    }
    if c.pipeline.is_null() || groups.iter().any(|&n| n > 0xFFFF) {
        c.status = vk::ERROR_FEATURE_NOT_PRESENT;
        return;
    }
    c.list.push(Command::Dispatch(Dispatch {
        pipeline: c.pipeline,
        set: c.set,
        groups,
        push: c.push,
    }));
}

/// Every dispatch completes before the next starts, and draws are only kept
/// together between barriers.
unsafe extern "system" fn cmd_pipeline_barrier(
    commands: CommandsHandle,
    _: u32,
    _: u32,
    _: u32,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *const c_void,
) {
    (*commands).object.list.push(Command::Flush);
}

/* ---- submission ---- */

/// Where a bound buffer is, as the shader addresses it.
/// Where a binding's bytes are, counted from the GPU address `from`.
unsafe fn resolve(binding: &Binding, from: u64) -> Option<codegen::Buffer> {
    let buffer = binding.buffer.as_ref()?;
    let memory = buffer.memory.as_ref()?;
    let room = buffer.size.checked_sub(binding.offset).filter(|&n| n > 0)?;
    let range = if binding.range == vk::WHOLE_SIZE {
        room
    } else {
        binding.range
    };
    let at = buffer.offset.checked_add(binding.offset)?;
    if range < 4 || range > room || at % 4 != 0 || at.checked_add(range)? > memory.size {
        return None;
    }
    let base = memory.bytes.address() - from;
    Some(codegen::Buffer {
        offset: (base + at) as u32,
        dwords: (range / 4) as u32,
    })
}

unsafe fn run(gpu: &mut Gpu, d: &Dispatch) -> vk::Result {
    let pipeline = &*d.pipeline;
    let mut buffers: Buffers = [codegen::Buffer::default(); ir::BUFFERS];
    for (i, slot) in buffers.iter_mut().enumerate().take(BINDINGS) {
        if pipeline.uses >> i & 1 != 0 {
            let base = gpu.compute.base();
            match bound_at(&d.set, pipeline.sets, i).and_then(|b| resolve(&b, base)) {
                Some(buffer) => *slot = buffer,
                None => return vk::ERROR_UNKNOWN,
            }
        }
    }
    gpu.push.write(0, &d.push);
    gpu.pushed = None;
    buffers[ir::PUSH_BUFFER] = codegen::Buffer {
        offset: (gpu.push.address() - gpu.compute.base()) as u32,
        dwords: (PUSH_BYTES / 4) as u32,
    };
    // a poisoned cache only holds finished entries
    let mut kernels = pipeline
        .kernels
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let at = match kernels.iter().position(|(places, _)| *places == buffers) {
        Some(at) => at,
        None => match codegen::compile(&pipeline.program, &buffers) {
            Ok(code) => {
                if kernels.len() == KERNELS {
                    kernels.remove(0);
                }
                kernels.push((buffers, code));
                kernels.len() - 1
            }
            Err(error) => {
                eprintln!("hsw-umd: shader did not compile: {error:?}");
                return vk::ERROR_DEVICE_LOST;
            }
        },
    };
    match gpu
        .compute
        .run_compiled(d.groups, &pipeline.program, &kernels[at].1)
    {
        Ok(()) => vk::SUCCESS,
        Err(error) => {
            eprintln!("hsw-umd: {error}");
            vk::ERROR_DEVICE_LOST
        }
    }
}

unsafe extern "system" fn queue_submit(
    _: QueueHandle,
    count: u32,
    submits: *const vk::SubmitInfo,
    fence: u64,
) -> vk::Result {
    let Some(mut gpu) = gpu() else {
        return vk::ERROR_DEVICE_LOST;
    };
    let result = execute(&mut gpu, slice(submits, count));
    // nothing may be left to run once the application has the queue back
    let flushed = flush(&mut gpu);
    if result != vk::SUCCESS {
        return result;
    }
    if flushed != vk::SUCCESS {
        return flushed;
    }
    if fence != 0 {
        object::<Fence>(fence)
            .signalled
            .store(true, Ordering::Release);
    }
    vk::SUCCESS
}

fn flush(gpu: &mut Gpu) -> vk::Result {
    lost_if_failed(gpu.flush())
}

fn kick(gpu: &mut Gpu) -> vk::Result {
    lost_if_failed(gpu.kick())
}

fn lost_if_failed(result: kmt::Result) -> vk::Result {
    match result {
        Ok(()) => vk::SUCCESS,
        Err(error) => {
            eprintln!("hsw-umd: {error}");
            vk::ERROR_DEVICE_LOST
        }
    }
}

unsafe fn execute(gpu: &mut Gpu, submits: &[vk::SubmitInfo]) -> vk::Result {
    for submit in submits {
        for &commands in slice(submit.command_buffers, submit.command_buffer_count) {
            for command in &(*commands.cast::<Dispatchable<Commands>>()).object.list {
                // draws gather in batches, and a barrier only has to start them:
                // the GPU keeps their order. The rest is done by the CPU, or
                // writes what running draws read, and needs them done.
                let done = match command {
                    Command::Graphics(graphics::Work::Draw { .. }) => vk::SUCCESS,
                    Command::Flush => kick(gpu),
                    _ => flush(gpu),
                };
                if done != vk::SUCCESS {
                    return done;
                }
                let result = match command {
                    Command::Flush => vk::SUCCESS,
                    Command::Dispatch(dispatch) => run(gpu, dispatch),
                    Command::DispatchIndirect(dispatch, buffer, offset) => {
                        let mut dispatch = *dispatch;
                        match graphics::bytes(*buffer, *offset, 12) {
                            Some(at) => {
                                dispatch.groups = at.cast::<[u32; 3]>().read_unaligned();
                                if dispatch.groups.contains(&0) {
                                    vk::SUCCESS
                                } else if dispatch.groups.iter().any(|&n| n > 0xFFFF) {
                                    vk::ERROR_DEVICE_LOST
                                } else {
                                    run(gpu, &dispatch)
                                }
                            }
                            None => vk::ERROR_DEVICE_LOST,
                        }
                    }
                    Command::Transfer(transfer) => match transfer::execute(transfer) {
                        Some(()) => vk::SUCCESS,
                        None => vk::ERROR_DEVICE_LOST,
                    },
                    Command::Graphics(work) => match graphics::execute(gpu, work) {
                        Some(()) => vk::SUCCESS,
                        None => vk::ERROR_DEVICE_LOST,
                    },
                };
                if result != vk::SUCCESS {
                    return result;
                }
            }
        }
    }
    vk::SUCCESS
}

unsafe extern "system" fn create_fence(
    _: DeviceHandle,
    info: *const vk::FenceCreateInfo,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    let signalled = (*info).flags & vk::FENCE_CREATE_SIGNALED_BIT != 0;
    *out = handle(Fence {
        signalled: AtomicBool::new(signalled),
    });
    vk::SUCCESS
}

unsafe extern "system" fn destroy_fence(_: DeviceHandle, fence: u64, _: Allocator) {
    destroy::<Fence>(fence);
}

unsafe fn signalled(fence: u64) -> bool {
    object::<Fence>(fence).signalled.load(Ordering::Acquire)
}

unsafe extern "system" fn get_fence_status(_: DeviceHandle, fence: u64) -> vk::Result {
    if signalled(fence) {
        vk::SUCCESS
    } else {
        vk::NOT_READY
    }
}

unsafe extern "system" fn reset_fences(
    _: DeviceHandle,
    count: u32,
    fences: *const u64,
) -> vk::Result {
    for &fence in slice(fences, count) {
        object::<Fence>(fence)
            .signalled
            .store(false, Ordering::Release);
    }
    vk::SUCCESS
}

unsafe extern "system" fn wait_for_fences(
    _: DeviceHandle,
    count: u32,
    fences: *const u64,
    all: u32,
    _: u64,
) -> vk::Result {
    let mut fences = slice(fences, count).iter();
    let done = if all != 0 {
        fences.all(|&f| signalled(f))
    } else {
        fences.any(|&f| signalled(f))
    };
    if done { vk::SUCCESS } else { vk::TIMEOUT }
}

/* ---- entry points ---- */

fn find(name: &[u8]) -> *const c_void {
    macro_rules! table {
        ($($name:literal => $function:ident),* $(,)?) => {
            match name {
                $($name => $function as *const c_void,)*
                _ => ptr::null(),
            }
        };
    }
    table! {
        b"vkCreateInstance" => create_instance,
        b"vkCreateWin32SurfaceKHR" => create_surface,
        b"vkDestroySurfaceKHR" => destroy_surface,
        b"vkGetPhysicalDeviceWin32PresentationSupportKHR" => win32_presentation_support,
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => surface_support,
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => surface_capabilities,
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => surface_formats,
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => surface_present_modes,
        b"vkCreateSwapchainKHR" => create_swapchain,
        b"vkDestroySwapchainKHR" => destroy_swapchain,
        b"vkGetSwapchainImagesKHR" => swapchain_images,
        b"vkAcquireNextImageKHR" => acquire_next_image,
        b"vkQueuePresentKHR" => queue_present,
        b"vkDestroyInstance" => destroy_instance,
        b"vkEnumerateInstanceExtensionProperties" => enumerate_instance_extensions,
        b"vkEnumerateDeviceExtensionProperties" => enumerate_device_extensions,
        b"vkEnumeratePhysicalDevices" => enumerate_physical_devices,
        b"vkGetPhysicalDeviceProperties" => get_properties,
        b"vkGetPhysicalDeviceFeatures" => get_features,
        b"vkGetPhysicalDeviceMemoryProperties" => get_memory_properties,
        b"vkGetPhysicalDeviceQueueFamilyProperties" => get_queue_family_properties,
        b"vkGetPhysicalDeviceFormatProperties" => get_format_properties,
        b"vkGetPhysicalDeviceImageFormatProperties" => get_image_format_properties,
        b"vkGetPhysicalDeviceSparseImageFormatProperties" => get_sparse_image_format_properties,
        b"vkGetInstanceProcAddr" => get_instance_proc_addr,
        b"vkGetDeviceProcAddr" => get_device_proc_addr,
        b"vkCreateDevice" => create_device,
        b"vkDestroyDevice" => destroy_device,
        b"vkGetDeviceQueue" => get_device_queue,
        b"vkQueueWaitIdle" => queue_wait_idle,
        b"vkDeviceWaitIdle" => device_wait_idle,
        b"vkQueueSubmit" => queue_submit,
        b"vkAllocateMemory" => allocate_memory,
        b"vkFreeMemory" => free_memory,
        b"vkMapMemory" => map_memory,
        b"vkUnmapMemory" => unmap_memory,
        b"vkFlushMappedMemoryRanges" => flush_memory,
        b"vkInvalidateMappedMemoryRanges" => flush_memory,
        b"vkCreateBuffer" => create_buffer,
        b"vkDestroyBuffer" => destroy_buffer,
        b"vkGetBufferMemoryRequirements" => get_buffer_memory_requirements,
        b"vkBindBufferMemory" => bind_buffer_memory,
        b"vkCreateShaderModule" => create_shader_module,
        b"vkDestroyShaderModule" => destroy_shader_module,
        b"vkCreateDescriptorSetLayout" => create_descriptor_set_layout,
        b"vkDestroyDescriptorSetLayout" => destroy_nothing,
        b"vkCreatePipelineLayout" => create_pipeline_layout,
        b"vkDestroyPipelineLayout" => destroy_nothing,
        b"vkCreateComputePipelines" => create_compute_pipelines,
        b"vkDestroyPipeline" => destroy_pipeline,
        b"vkCreateDescriptorPool" => create_descriptor_pool,
        b"vkDestroyDescriptorPool" => destroy_descriptor_pool,
        b"vkAllocateDescriptorSets" => allocate_descriptor_sets,
        b"vkFreeDescriptorSets" => free_descriptor_sets,
        b"vkResetDescriptorPool" => reset_descriptor_pool,
        b"vkUpdateDescriptorSets" => update_descriptor_sets,
        b"vkCreateCommandPool" => create_command_pool,
        b"vkDestroyCommandPool" => destroy_command_pool,
        b"vkAllocateCommandBuffers" => allocate_command_buffers,
        b"vkFreeCommandBuffers" => free_command_buffers,
        b"vkResetCommandBuffer" => reset_command_buffer,
        b"vkResetCommandPool" => reset_command_pool,
        b"vkBeginCommandBuffer" => begin_command_buffer,
        b"vkEndCommandBuffer" => end_command_buffer,
        b"vkCmdBindPipeline" => cmd_bind_pipeline,
        b"vkCmdBindDescriptorSets" => cmd_bind_descriptor_sets,
        b"vkCmdPushConstants" => cmd_push_constants,
        b"vkCmdDispatch" => cmd_dispatch,
        b"vkCmdDispatchIndirect" => cmd_dispatch_indirect,
        b"vkCmdDrawIndirect" => cmd_draw_indirect,
        b"vkCmdDrawIndexedIndirect" => cmd_draw_indexed_indirect,
        b"vkCmdNextSubpass" => cmd_next_subpass,
        b"vkCmdExecuteCommands" => cmd_execute_commands,
        b"vkCmdFillBuffer" => cmd_fill_buffer,
        b"vkCmdUpdateBuffer" => cmd_update_buffer,
        b"vkCmdCopyBufferToImage" => cmd_copy_buffer_to_image,
        b"vkCmdCopyImage" => cmd_copy_image,
        b"vkCmdBlitImage" => cmd_blit_image,
        b"vkCmdClearColorImage" => cmd_clear_color_image,
        b"vkCmdClearDepthStencilImage" => cmd_clear_depth_stencil_image,
        b"vkCmdClearAttachments" => cmd_clear_attachments,
        b"vkCmdResolveImage" => cmd_resolve_image,
        b"vkCreateEvent" => create_event,
        b"vkDestroyEvent" => destroy_event,
        b"vkGetEventStatus" => get_event_status,
        b"vkSetEvent" => set_event,
        b"vkResetEvent" => reset_event,
        b"vkCmdSetEvent" => cmd_set_event,
        b"vkCmdResetEvent" => cmd_reset_event,
        b"vkCmdWaitEvents" => cmd_wait_events,
        b"vkCreateSemaphore" => create_semaphore,
        b"vkDestroySemaphore" => destroy_nothing,
        b"vkCreateSampler" => create_sampler,
        b"vkDestroySampler" => destroy_sampler,
        b"vkCreateBufferView" => create_unused,
        b"vkDestroyBufferView" => destroy_nothing,
        b"vkCreatePipelineCache" => create_pipeline_cache,
        b"vkDestroyPipelineCache" => destroy_nothing,
        b"vkGetPipelineCacheData" => get_pipeline_cache_data,
        b"vkMergePipelineCaches" => merge_pipeline_caches,
        b"vkEnumerateInstanceLayerProperties" => enumerate_instance_layers,
        b"vkEnumerateDeviceLayerProperties" => enumerate_device_layers,
        b"vkGetDeviceMemoryCommitment" => get_memory_commitment,
        b"vkGetImageSparseMemoryRequirements" => get_image_sparse_requirements,
        b"vkQueueBindSparse" => queue_bind_sparse,
        b"vkGetRenderAreaGranularity" => get_render_area_granularity,
        b"vkCreateQueryPool" => create_query_pool,
        b"vkDestroyQueryPool" => destroy_nothing,
        b"vkGetQueryPoolResults" => get_query_results,
        b"vkCmdBeginQuery" => cmd_query,
        b"vkCmdResetQueryPool" => cmd_query,
        b"vkCmdEndQuery" => cmd_end_query,
        b"vkCmdWriteTimestamp" => cmd_write_timestamp,
        b"vkCmdCopyQueryPoolResults" => cmd_copy_query_results,
        b"vkCmdSetLineWidth" => cmd_set_line_width,
        b"vkCmdSetDepthBias" => cmd_set_depth_bias,
        b"vkCmdSetDepthBounds" => cmd_set_depth_bounds,
        b"vkCmdSetStencilCompareMask" => cmd_set_stencil_compare_mask,
        b"vkCmdSetStencilWriteMask" => cmd_set_stencil_write_mask,
        b"vkCmdSetStencilReference" => cmd_set_stencil_reference,
        b"vkCreateImage" => create_image,
        b"vkDestroyImage" => destroy_image,
        b"vkGetImageMemoryRequirements" => get_image_memory_requirements,
        b"vkBindImageMemory" => bind_image_memory,
        b"vkGetImageSubresourceLayout" => get_image_subresource_layout,
        b"vkCreateImageView" => create_image_view,
        b"vkDestroyImageView" => destroy_image_view,
        b"vkCreateRenderPass" => create_render_pass,
        b"vkDestroyRenderPass" => destroy_render_pass,
        b"vkCreateFramebuffer" => create_framebuffer,
        b"vkDestroyFramebuffer" => destroy_framebuffer,
        b"vkCreateGraphicsPipelines" => create_graphics_pipelines,
        b"vkCmdBeginRenderPass" => cmd_begin_render_pass,
        b"vkCmdEndRenderPass" => cmd_end_render_pass,
        b"vkCmdBindVertexBuffers" => cmd_bind_vertex_buffers,
        b"vkCmdDraw" => cmd_draw,
        b"vkCmdDrawIndexed" => cmd_draw_indexed,
        b"vkCmdBindIndexBuffer" => cmd_bind_index_buffer,
        b"vkCmdSetBlendConstants" => cmd_set_blend_constants,
        b"vkCmdSetViewport" => cmd_set_viewport,
        b"vkCmdSetScissor" => cmd_set_scissor,
        b"vkCmdCopyImageToBuffer" => cmd_copy_image_to_buffer,
        b"vkCmdCopyBuffer" => cmd_copy_buffer,
        b"vkCmdPipelineBarrier" => cmd_pipeline_barrier,
        b"vkCreateFence" => create_fence,
        b"vkDestroyFence" => destroy_fence,
        b"vkGetFenceStatus" => get_fence_status,
        b"vkResetFences" => reset_fences,
        b"vkWaitForFences" => wait_for_fences,
    }
}

unsafe extern "system" fn get_instance_proc_addr(
    _: InstanceHandle,
    name: *const c_char,
) -> *const c_void {
    find(CStr::from_ptr(name).to_bytes())
}

unsafe extern "system" fn get_device_proc_addr(
    _: DeviceHandle,
    name: *const c_char,
) -> *const c_void {
    find(CStr::from_ptr(name).to_bytes())
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdNegotiateLoaderICDInterfaceVersion(
    version: *mut u32,
) -> vk::Result {
    *version = (*version).min(5);
    vk::SUCCESS
}

#[unsafe(no_mangle)]
pub unsafe extern "system" fn vk_icdGetInstanceProcAddr(
    _: InstanceHandle,
    name: *const c_char,
) -> *const c_void {
    find(CStr::from_ptr(name).to_bytes())
}
