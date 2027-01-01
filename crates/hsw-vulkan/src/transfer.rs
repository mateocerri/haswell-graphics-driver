//! Copies, clears and the other commands the CPU carries out. The GPU is idle
//! between commands, so they see everything drawn or computed before them.

use super::graphics::{self, Image, Work};
use super::*;

#[repr(C)]
pub struct ClearAttachment {
    aspect: u32,
    color_attachment: u32,
    value: [u32; 4],
}

#[repr(C)]
pub struct ClearRect {
    area: vk::Rect2D,
    base_layer: u32,
    layers: u32,
}

const _: () = {
    assert!(size_of::<ClearAttachment>() == 24);
    assert!(size_of::<ClearRect>() == 24);
};

/// VK_IMAGE_ASPECT_COLOR_BIT and VK_IMAGE_ASPECT_DEPTH_BIT.
const COLOR: u32 = 1;
const DEPTH: u32 = 2;
const STENCIL: u32 = 4;

#[derive(Clone)]
pub(super) enum Transfer {
    Fill {
        buffer: *const Buffer,
        offset: u64,
        size: u64,
        value: u32,
    },
    Update {
        buffer: *const Buffer,
        offset: u64,
        data: Vec<u8>,
    },
    BufferToImage {
        buffer: *const Buffer,
        image: *const Image,
        region: vk::BufferImageCopy,
    },
    Image {
        source: *const Image,
        target: *const Image,
        region: vk::ImageCopy,
    },
    Blit {
        source: *const Image,
        target: *const Image,
        region: vk::ImageBlit,
        linear: bool,
    },
    SetEvent(*const AtomicBool, bool),
}

unsafe fn record(commands: CommandsHandle, transfer: Transfer) {
    (*commands).object.list.push(Command::Transfer(transfer));
}

/* ---- commands ---- */

pub(super) unsafe extern "system" fn cmd_fill_buffer(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    size: u64,
    value: u32,
) {
    let buffer = buffer as *const Buffer;
    record(
        commands,
        Transfer::Fill {
            buffer,
            offset,
            size,
            value,
        },
    );
}

pub(super) unsafe extern "system" fn cmd_update_buffer(
    commands: CommandsHandle,
    buffer: u64,
    offset: u64,
    size: u64,
    data: *const u8,
) {
    // the application may change its data once this returns
    let data = std::slice::from_raw_parts(data, size as usize).to_vec();
    let buffer = buffer as *const Buffer;
    record(
        commands,
        Transfer::Update {
            buffer,
            offset,
            data,
        },
    );
}

pub(super) unsafe extern "system" fn cmd_copy_buffer_to_image(
    commands: CommandsHandle,
    buffer: u64,
    image: u64,
    _: u32,
    count: u32,
    regions: *const vk::BufferImageCopy,
) {
    for &region in slice(regions, count) {
        record(
            commands,
            Transfer::BufferToImage {
                buffer: buffer as *const Buffer,
                image: image as *const Image,
                region,
            },
        );
    }
}

pub(super) unsafe extern "system" fn cmd_copy_image(
    commands: CommandsHandle,
    source: u64,
    _: u32,
    target: u64,
    _: u32,
    count: u32,
    regions: *const vk::ImageCopy,
) {
    for &region in slice(regions, count) {
        record(
            commands,
            Transfer::Image {
                source: source as *const Image,
                target: target as *const Image,
                region,
            },
        );
    }
}

pub(super) unsafe extern "system" fn cmd_blit_image(
    commands: CommandsHandle,
    source: u64,
    _: u32,
    target: u64,
    _: u32,
    count: u32,
    regions: *const vk::ImageBlit,
    filter: u32,
) {
    for &region in slice(regions, count) {
        record(
            commands,
            Transfer::Blit {
                source: source as *const Image,
                target: target as *const Image,
                region,
                // VK_FILTER_LINEAR
                linear: filter == 1,
            },
        );
    }
}

pub(super) unsafe extern "system" fn cmd_clear_color_image(
    commands: CommandsHandle,
    image: u64,
    _: u32,
    color: *const [f32; 4],
    count: u32,
    ranges: *const [u32; 5],
) {
    let image = image as *const Image;
    // aspect, first level, levels, first layer, layers
    for &[_, first, levels, ..] in slice(ranges, count) {
        let end = first.saturating_add(levels).min((*image).levels);
        for level in first..end {
            let work = Work::Clear {
                image,
                level,
                color: *color,
                area: graphics::WHOLE,
            };
            (*commands).object.list.push(Command::Graphics(work));
        }
    }
}

pub(super) unsafe extern "system" fn cmd_clear_depth_stencil_image(
    commands: CommandsHandle,
    image: u64,
    _: u32,
    value: *const [u32; 2],
    range_count: u32,
    ranges: *const c_void,
) {
    // VkImageSubresourceRange: aspects, then levels and layers
    let ranges = slice(ranges.cast::<[u32; 5]>(), range_count);
    let aspects = ranges.iter().fold(0, |all, r| all | r[0]);
    let work = Work::ClearDepth {
        image: image as *const Image,
        depth: (aspects & DEPTH != 0).then(|| f32::from_bits((*value)[0])),
        stencil: (aspects & STENCIL != 0).then_some((*value)[1] as u8),
        area: graphics::WHOLE,
    };
    (*commands).object.list.push(Command::Graphics(work));
}

pub(super) unsafe extern "system" fn cmd_clear_attachments(
    commands: CommandsHandle,
    count: u32,
    attachments: *const ClearAttachment,
    rect_count: u32,
    rects: *const ClearRect,
) {
    let c = &mut (*commands).object;
    for a in slice(attachments, count) {
        for r in slice(rects, rect_count) {
            let area = graphics::scissor(&r.area);
            let bound = c.bound.attachments;
            if a.aspect & COLOR != 0 {
                c.list.push(Command::Graphics(Work::Clear {
                    image: bound
                        .color
                        .get(a.color_attachment as usize)
                        .copied()
                        .unwrap_or(std::ptr::null()),
                    level: 0,
                    color: a.value.map(f32::from_bits),
                    area,
                }));
            }
            if a.aspect & (DEPTH | STENCIL) != 0 {
                c.list.push(Command::Graphics(Work::ClearDepth {
                    image: bound.depth,
                    depth: (a.aspect & DEPTH != 0).then(|| f32::from_bits(a.value[0])),
                    stencil: (a.aspect & STENCIL != 0).then_some(a.value[1] as u8),
                    area,
                }));
            }
        }
    }
}

/* ---- events, which the CPU sets as it reaches the command ---- */

/// VK_EVENT_SET and VK_EVENT_RESET.
const EVENT_SET: vk::Result = 3;
const EVENT_RESET: vk::Result = 4;

pub(super) unsafe extern "system" fn create_event(
    _: DeviceHandle,
    _: *const c_void,
    _: Allocator,
    out: *mut u64,
) -> vk::Result {
    *out = handle(AtomicBool::new(false));
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn destroy_event(_: DeviceHandle, event: u64, _: Allocator) {
    destroy::<AtomicBool>(event);
}

pub(super) unsafe extern "system" fn get_event_status(_: DeviceHandle, event: u64) -> vk::Result {
    if object::<AtomicBool>(event).load(Ordering::Acquire) {
        EVENT_SET
    } else {
        EVENT_RESET
    }
}

pub(super) unsafe extern "system" fn set_event(_: DeviceHandle, event: u64) -> vk::Result {
    object::<AtomicBool>(event).store(true, Ordering::Release);
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn reset_event(_: DeviceHandle, event: u64) -> vk::Result {
    object::<AtomicBool>(event).store(false, Ordering::Release);
    vk::SUCCESS
}

pub(super) unsafe extern "system" fn cmd_set_event(commands: CommandsHandle, event: u64, _: u32) {
    record(
        commands,
        Transfer::SetEvent(event as *const AtomicBool, true),
    );
}

pub(super) unsafe extern "system" fn cmd_reset_event(commands: CommandsHandle, event: u64, _: u32) {
    record(
        commands,
        Transfer::SetEvent(event as *const AtomicBool, false),
    );
}

/// Commands run in order, so what was waited for has happened.
pub(super) unsafe extern "system" fn cmd_wait_events(
    _: CommandsHandle,
    _: u32,
    _: *const u64,
    _: u32,
    _: u32,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *const c_void,
) {
}

/* ---- execution ---- */

/// A colour image's pixel, if inside it.
unsafe fn pixel_at(image: &Image, x: i64, y: i64) -> Option<*mut u8> {
    let inside = x >= 0 && y >= 0 && x < image.width.into() && y < image.height.into();
    let size = i64::from(image.format?.bytes());
    let at = y * i64::from(image.pitch) + x * size;
    let pixels = image.pixels()?;
    inside.then(|| pixels.add(at as usize))
}

pub(super) unsafe fn execute(transfer: &Transfer) -> Option<()> {
    match *transfer {
        Transfer::Fill {
            buffer,
            offset,
            size,
            value,
        } => {
            let size = match size {
                vk::WHOLE_SIZE => buffer.as_ref()?.size.checked_sub(offset)? & !3,
                n => n,
            };
            let to = graphics::bytes(buffer, offset, size)?;
            for word in 0..size as usize / 4 {
                to.cast::<u32>().add(word).write_unaligned(value);
            }
        }
        Transfer::Update {
            buffer,
            offset,
            ref data,
        } => {
            let to = graphics::bytes(buffer, offset, data.len() as u64)?;
            ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
        }
        Transfer::BufferToImage {
            buffer,
            image,
            ref region,
        } => {
            let image = &image.as_ref()?.level(region.subresource[1])?;
            let size = u64::from(image.format?.bytes());
            let (w, h) = (region.extent.width, region.extent.height);
            let row = match region.row_length {
                0 => w,
                n => n,
            };
            for line in 0..h {
                let at = region.buffer_offset + u64::from(line) * u64::from(row) * size;
                let from = graphics::bytes(buffer, at, u64::from(w) * size)?;
                let (x, y) = (
                    region.offset.x,
                    i64::from(region.offset.y) + i64::from(line),
                );
                let to = pixel_at(image, x.into(), y)?;
                // the last pixel of the row must be inside too
                pixel_at(image, i64::from(x) + i64::from(w) - 1, y)?;
                ptr::copy(from, to, w as usize * size as usize);
            }
        }
        Transfer::Image {
            source,
            target,
            ref region,
        } => {
            let source = &source.as_ref()?.level(region.source_layers[1])?;
            let target = &target.as_ref()?.level(region.target_layers[1])?;
            let (w, h) = (region.extent.width, region.extent.height);
            let Some(format) = source.format else {
                // a tiled depth buffer is only copied whole, to one like it
                let whole = w == source.width && h == source.height;
                if target.format.is_some() || !whole || source.size() != target.size() {
                    return None;
                }
                let (from, to) = (source.pixels()?, target.pixels()?);
                ptr::copy(from, to, source.size() as usize);
                return Some(());
            };
            let size = format.bytes();
            if target.format?.bytes() != size {
                return None;
            }
            for line in 0..i64::from(h) {
                let row = |o: &vk::Offset3D| (i64::from(o.x), i64::from(o.y) + line);
                let ((sx, sy), (tx, ty)) = (row(&region.source), row(&region.target));
                let from = pixel_at(source, sx, sy)?;
                let to = pixel_at(target, tx, ty)?;
                pixel_at(source, sx + i64::from(w) - 1, sy)?;
                pixel_at(target, tx + i64::from(w) - 1, ty)?;
                ptr::copy(from, to, w as usize * size as usize);
            }
        }
        Transfer::Blit {
            source,
            target,
            ref region,
            linear,
        } => {
            let source = source.as_ref()?.level(region.source_layers[1])?;
            let target = target.as_ref()?.level(region.target_layers[1])?;
            blit(&source, &target, region, linear)?;
        }
        Transfer::SetEvent(event, set) => event.as_ref()?.store(set, Ordering::Release),
    }
    Some(())
}

/// Scales a rectangle, which may be mirrored, converting between formats.
unsafe fn blit(source: &Image, target: &Image, r: &vk::ImageBlit, linear: bool) -> Option<()> {
    let from = source.format?;
    let to = target.format?;
    // one axis: the target's pixels, and where in the source each centre falls
    let axis = |t0: i32, t1: i32, s0: i32, s1: i32| {
        let scale = f64::from(s1 - s0) / f64::from(t1 - t0);
        (t0.min(t1)..t0.max(t1)).map(move |t| {
            (
                t,
                f64::from(s0) + (f64::from(t) + 0.5 - f64::from(t0)) * scale,
            )
        })
    };
    let (a, b) = (r.source, r.target);
    let low = |v: i32, w: i32| v.min(w);
    let high = |v: i32, w: i32| v.max(w) - 1;
    for (y, v) in axis(b[0].y, b[1].y, a[0].y, a[1].y) {
        for (x, u) in axis(b[0].x, b[1].x, a[0].x, a[1].x) {
            let texel = |x: f64, y: f64| {
                // the edge repeats
                let x = (x as i32).clamp(low(a[0].x, a[1].x), high(a[0].x, a[1].x));
                let y = (y as i32).clamp(low(a[0].y, a[1].y), high(a[0].y, a[1].y));
                pixel_at(source, x.into(), y.into()).map(|p| graphics::decode(from, p))
            };
            let color = if linear {
                let (u, v) = (u - 0.5, v - 0.5);
                let (fu, fv) = (u - u.floor(), v - v.floor());
                let (u, v) = (u.floor(), v.floor());
                let corners = [
                    (texel(u, v)?, (1.0 - fu) * (1.0 - fv)),
                    (texel(u + 1.0, v)?, fu * (1.0 - fv)),
                    (texel(u, v + 1.0)?, (1.0 - fu) * fv),
                    (texel(u + 1.0, v + 1.0)?, fu * fv),
                ];
                [0, 1, 2, 3].map(|c| {
                    let sum = corners.iter().map(|(color, w)| f64::from(color[c]) * w);
                    sum.sum::<f64>() as f32
                })
            } else {
                texel(u.floor(), v.floor())?
            };
            let value = graphics::pixel(to, color);
            let at = pixel_at(target, x.into(), y.into())?;
            ptr::copy_nonoverlapping(value.as_ptr(), at, to.bytes() as usize);
        }
    }
    Some(())
}
