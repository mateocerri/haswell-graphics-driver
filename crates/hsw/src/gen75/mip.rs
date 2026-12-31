//! Where the levels of a mipmapped 2D image are. All share the pitch: level 1
//! is below level 0, level 2 to the right of level 1, and the rest follow one
//! another under level 2 (Haswell PRM, volume 5).

/// Each level starts on a multiple of this, in texels, in both directions: the
/// alignment the surface state declares.
const ALIGN: u32 = 4;

/// The size of a level.
pub fn extent(width: u32, height: u32, level: u32) -> (u32, u32) {
    ((width >> level).max(1), (height >> level).max(1))
}

/// Where a level starts, in texels from the start of the image.
pub fn origin(width: u32, height: u32, level: u32) -> (u32, u32) {
    if level == 0 {
        return (0, 0);
    }
    let x = if level == 1 {
        0
    } else {
        extent(width, height, 1).0.next_multiple_of(ALIGN)
    };
    let above: u32 = (2..level)
        .map(|l| extent(width, height, l).1.next_multiple_of(ALIGN))
        .sum();
    (x, height.next_multiple_of(ALIGN) + above)
}

/// The texels and rows that all the levels together take.
pub fn total(width: u32, height: u32, levels: u32) -> (u32, u32) {
    if levels <= 1 {
        return (width, height);
    }
    (0..levels).fold((0, 0), |(right, bottom), level| {
        let (x, y) = origin(width, height, level);
        let (w, h) = extent(width, height, level);
        (
            right.max(x + w.next_multiple_of(ALIGN)),
            bottom.max(y + h.next_multiple_of(ALIGN)),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_do_not_overlap() {
        for (width, height) in [(128, 128), (1, 64), (100, 3), (4, 4), (257, 129)] {
            let levels = 32 - u32::max(width, height).leading_zeros();
            let (right, bottom) = total(width, height, levels);
            let boxes: Vec<_> = (0..levels)
                .map(|l| (origin(width, height, l), extent(width, height, l)))
                .collect();
            for (n, &((x, y), (w, h))) in boxes.iter().enumerate() {
                assert!(x + w <= right && y + h <= bottom);
                for &((u, v), (s, t)) in &boxes[n + 1..] {
                    assert!(x + w <= u || u + s <= x || y + h <= v || v + t <= y);
                }
            }
        }
    }

    #[test]
    fn the_third_level_is_beside_the_second() {
        assert_eq!(origin(128, 128, 1), (0, 128));
        assert_eq!(origin(128, 128, 2), (64, 128));
        assert_eq!(origin(128, 128, 3), (64, 160));
        // a narrow image is wider with its levels than without
        assert_eq!(total(4, 4, 3), (8, 8));
    }
}
