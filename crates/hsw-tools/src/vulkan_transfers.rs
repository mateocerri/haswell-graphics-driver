//! Fills, copies, a scaling blit, a clear, an indirect dispatch and an event,
//! all in one command buffer, checked against the CPU.

use super::graphics::EVERY_LEVEL;
use super::graphics::make_image;
use super::*;

/// The side of the small image; the blit doubles it.
const SIDE: u32 = 256;
const WORDS: usize = (SIDE * SIDE) as usize;

fn texel(at: u32) -> u32 {
    at.wrapping_mul(0x9E37_79B9) | 0xFF00_0000
}

pub fn run(gpu: &Gpu, queue: *mut c_void, command_pool: u64) -> Result<bool, i32> {
    let f = &gpu.f;
    let device = gpu.device;
    let size = u64::from(SIDE * SIDE * 4);
    let staging = make_buffer(gpu, size)?;
    let words = mapped(staging.data, WORDS);
    for (i, word) in words.iter_mut().enumerate() {
        *word = texel(i as u32);
    }
    let filled = make_buffer(gpu, 4096)?;
    let copied = make_buffer(gpu, size)?;
    let blitted = make_buffer(gpu, size)?;
    let cleared = make_buffer(gpu, size)?;
    mapped(filled.data, 1024).fill(0);

    let usage = vk::IMAGE_USAGE_TRANSFER_SRC_BIT | 2;
    let images = [0; 3].map(|_| make_image(gpu, vk::FORMAT_R8G8B8A8_UNORM, usage));
    let mut made = Vec::new();
    for image in images {
        made.push(image?);
    }
    let [first, second, third] = [made[0].0, made[1].0, made[2].0];

    let mut event = 0u64;
    check!((f.create_event)(device, null(), null(), &mut event));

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
    check!((f.begin_command_buffer)(commands, &begin));

    let whole = |buffer_offset| vk::BufferImageCopy {
        buffer_offset,
        row_length: 0,
        image_height: 0,
        subresource: [1, 0, 0, 1],
        offset: vk::Offset3D { x: 0, y: 0, z: 0 },
        extent: vk::Extent3D {
            width: SIDE,
            height: SIDE,
            depth: 1,
        },
    };
    let at = |x, y| vk::Offset3D { x, y, z: 0 };
    let half = SIDE as i32 / 2;
    // the second image gets the first with its halves swapped
    let copies = [(0, half), (half, 0)].map(|(from, to)| vk::ImageCopy {
        source_layers: [1, 0, 0, 1],
        source: at(from, 0),
        target_layers: [1, 0, 0, 1],
        target: at(to, 0),
        extent: vk::Extent3D {
            width: SIDE / 2,
            height: SIDE,
            depth: 1,
        },
    });
    // a quarter of the first, mirrored and doubled
    let blit = vk::ImageBlit {
        source_layers: [1, 0, 0, 1],
        source: [at(0, 0), at(half, half)],
        target_layers: [1, 0, 0, 1],
        target: [at(SIDE as i32, 0), at(0, SIDE as i32)],
    };
    let update = [7u32, 8, 9, 10];
    let color = [0.0f32, 0.25, 1.0, 1.0];
    unsafe {
        (f.cmd_fill_buffer)(commands, filled.buffer, 0, 1024, 0xABCD_0123);
        (f.cmd_update_buffer)(commands, filled.buffer, 1024, 16, update.as_ptr().cast());
        (f.cmd_copy_buffer_to_image)(commands, staging.buffer, first, 7, 1, &whole(0));
        (f.cmd_copy_image)(commands, first, 6, second, 7, 2, copies.as_ptr());
        (f.cmd_blit_image)(commands, first, 6, third, 7, 1, &blit, 0);
        (f.cmd_copy_image_to_buffer)(commands, second, 6, copied.buffer, 1, &whole(0));
        (f.cmd_copy_image_to_buffer)(commands, third, 6, blitted.buffer, 1, &whole(0));
        (f.cmd_clear_color_image)(commands, first, 7, &color, 1, EVERY_LEVEL.as_ptr().cast());
        (f.cmd_copy_image_to_buffer)(commands, first, 6, cleared.buffer, 1, &whole(0));
        (f.cmd_set_event)(commands, event, 0x1000);
    }
    check!((f.end_command_buffer)(commands));
    let before = unsafe { (f.get_event_status)(device, event) };
    submit(gpu, queue, commands, vk::NULL_HANDLE)?;
    let after = unsafe { (f.get_event_status)(device, event) };

    let mut wrong = 0;
    let filled_words = mapped(filled.data, 1024);
    wrong += filled_words[..256]
        .iter()
        .filter(|&&w| w != 0xABCD_0123)
        .count();
    wrong += usize::from(filled_words[256..260] != update || filled_words[260] != 0);
    let (copied_words, blitted_words) = (mapped(copied.data, WORDS), mapped(blitted.data, WORDS));
    let cleared_words = mapped(cleared.data, WORDS);
    for y in 0..SIDE {
        for x in 0..SIDE {
            let i = (y * SIDE + x) as usize;
            wrong += usize::from(copied_words[i] != texel(y * SIDE + (x + SIDE / 2) % SIDE));
            wrong += usize::from(blitted_words[i] != texel(y / 2 * SIDE + (SIDE - 1 - x) / 2));
            wrong += usize::from(cleared_words[i] != 0xFFFF_4000);
        }
    }
    // VK_EVENT_RESET before, VK_EVENT_SET after
    wrong += usize::from(before != 4 || after != 3);
    println!("transfers    {wrong} wrong");

    unsafe {
        (f.free_command_buffers)(device, command_pool, 1, &commands);
        (f.destroy_event)(device, event, null());
        for (image, memory, view) in made {
            (f.destroy_image_view)(device, view, null());
            (f.destroy_image)(device, image, null());
            (f.free_memory)(device, memory, null());
        }
    }
    for buffer in [&staging, &filled, &copied, &blitted, &cleared] {
        destroy_buffer(gpu, buffer);
    }
    Ok(wrong != 0)
}

/// Allocations of many sizes, made and freed in no particular order, as an
/// application does: the driver must keep finding addresses for them.
pub fn fragmentation(gpu: &Gpu) -> Result<bool, i32> {
    let f = &gpu.f;
    let device = gpu.device;
    let mut held: Vec<u64> = Vec::new();
    let mut state = 0x2545_F491u32;
    let mut random = move |below: u32| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state % below
    };
    for step in 0..4000 {
        if held.len() > 200 || (!held.is_empty() && random(5) < 2) {
            let memory = held.swap_remove(random(held.len() as u32) as usize);
            unsafe { (f.free_memory)(device, memory, null()) };
            continue;
        }
        let pages = 1 + match random(10) {
            0 => random(512),
            _ => random(24),
        };
        let info = vk::MemoryAllocateInfo {
            s_type: vk::structure_type::MEMORY_ALLOCATE_INFO,
            next: null(),
            allocation_size: u64::from(pages) * 4096,
            memory_type_index: 0,
        };
        let mut memory = 0u64;
        let result = unsafe { (f.allocate_memory)(device, &info, null(), &mut memory) };
        if result != vk::SUCCESS {
            println!(
                "fragmented   allocation {step} of {pages} pages failed with {} held",
                held.len()
            );
            return Ok(true);
        }
        held.push(memory);
    }
    println!(
        "fragmented   4000 allocations and frees, {} left",
        held.len()
    );
    for memory in held {
        unsafe { (f.free_memory)(device, memory, null()) };
    }
    // several times the whole address window, so that addresses come round
    for step in 0..300 {
        let info = vk::MemoryAllocateInfo {
            s_type: vk::structure_type::MEMORY_ALLOCATE_INFO,
            next: null(),
            allocation_size: u64::from(8 + random(24)) << 20,
            memory_type_index: 0,
        };
        let mut memory = 0u64;
        let result = unsafe { (f.allocate_memory)(device, &info, null(), &mut memory) };
        if result != vk::SUCCESS {
            println!("fragmented   large allocation {step} failed");
            return Ok(true);
        }
        unsafe { (f.free_memory)(device, memory, null()) };
    }
    println!("fragmented   300 large ones in turn");
    Ok(false)
}
