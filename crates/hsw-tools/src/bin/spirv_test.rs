//! Compile GLSL compute shaders (through SPIR-V) and compare what they compute
//! with the same function written in Rust.
//! usage: spirv_test [--submit] [name]   (the shaders come from build/shaders)
//! Port of tests/spirv_test.c.

// The references spell out what each shader does, the long way.
#![allow(clippy::manual_clamp, clippy::manual_memcpy)]

use hsw::gen75::codegen;
use hsw::gen75::compute::Compute;
use hsw::ir::{self, Memory, Program};
use hsw::spirv;
use hsw_tools::random::test_buffers;

/// A reference computation: the input buffer and the invocation index.
type Reference = fn(&[u32], u32) -> u32;

const SHADER_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../build/shaders");
const MAX_WORDS: usize = 16384;

fn arithmetic(input: &[u32], id: u32) -> u32 {
    let v = input[(id & 255) as usize];
    let s = v.wrapping_sub(1000) as i32;
    let mut r = v
        .wrapping_mul(2654435761)
        .wrapping_add(v >> 7)
        .wrapping_sub(id);
    r ^= if s < 0 { 0x8000_0000 } else { 1 };
    r = r.wrapping_add(if id > 100 && v & 1 != 0 { 5 } else { 0 });
    r
}

fn collatz(_input: &[u32], id: u32) -> u32 {
    let mut n = id.wrapping_add(1);
    let mut steps = 0u32;
    while n != 1 {
        n = if n & 1 != 0 {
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

fn primes(_input: &[u32], id: u32) -> u32 {
    let mut d = 2u32;
    while d.wrapping_mul(d) <= id {
        if id.is_multiple_of(d) {
            return 0;
        }
        d += 1;
    }
    (id > 1) as u32
}

fn grid_of(at: u32, sx: u32, sy: u32, sz: u32) -> u32 {
    let x = at % (3 * sx);
    let y = at / (3 * sx) % (2 * sy);
    let z = at / (6 * sx * sy);
    let (lx, ly, lz) = (x % sx, y % sy, z % sz);
    lx + 10 * ly
        + 100 * lz
        + 1000 * (x / sx)
        + 10000 * (y / sy)
        + 100000 * (z / sz)
        + 1000000 * (lx + sx * (ly + sy * lz))
}

fn grid(_input: &[u32], at: u32) -> u32 {
    grid_of(at, 5, 3, 3)
}

fn grid_wide(_input: &[u32], at: u32) -> u32 {
    grid_of(at, 13, 9, 7)
}

fn full(input: &[u32], at: u32) -> u32 {
    let x = at % 64;
    let y = at / 64;
    input[((x % 32 + 32 * y) & 255) as usize].wrapping_add(x / 32)
}

fn math_reference(id: u32, v: u32) -> u32 {
    let s = v as i32;
    let a = (((v >> 16) as i32 - 32768) as f32) * 0.25f32;
    let b = if id & 7 == 0 {
        a
    } else {
        (((v & 0xffff) as i32 - 32768) as f32) * 0.5f32
    };
    let c = a - b;
    let abs_a = if a < 0.0 { -a } else { a };
    let low = if b < 100.0 { b } else { 100.0 };
    let m = if abs_a > low { abs_a } else { low };

    let clamped = if c < 0.0 {
        0.0
    } else if c > 5000.0 {
        5000.0
    } else {
        c
    };
    let mut r = clamped as u32;
    r = r.wrapping_mul(31).wrapping_add(m as i32 as u32);
    r = r.wrapping_mul(31).wrapping_add((-c) as i32 as u32);
    let flags = (a < b) as u32
        + (a >= b) as u32 * 2
        + (a != b) as u32 * 4
        + (a <= b) as u32 * 8
        + (a > b) as u32 * 16
        + (a == b) as u32 * 32;
    r = r.wrapping_mul(31).wrapping_add(flags);
    r = r.wrapping_mul(31).wrapping_add((s >> (id & 31)) as u32);
    let picked = if s < 0 { v.wrapping_neg() } else { v };
    r = r
        .wrapping_mul(31)
        .wrapping_add(picked)
        .wrapping_add(v.wrapping_neg());
    let lo = if s < -7 { s } else { -7 };
    let clamp_s = if s < -1000 {
        -1000
    } else if s > 1000 {
        1000
    } else {
        s
    };
    r = r
        .wrapping_mul(31)
        .wrapping_add(lo as u32)
        .wrapping_add(clamp_s as u32);
    let hi = if v > 1000 { v } else { 1000 };
    let clamp_v = if v < 5 {
        5
    } else if v > 77 {
        77
    } else {
        v
    };
    r = r.wrapping_mul(31).wrapping_add(hi).wrapping_add(clamp_v);
    r
}

fn math(input: &[u32], at: u32) -> u32 {
    math_reference(at, input[(at & 255) as usize])
}

fn divide_reference(id: u32, v: u32) -> u32 {
    let s = v as i32;
    let d0 = (id & 31) as i32 - 16;
    let d = if d0 == 0 { 7 } else { d0 };
    let a = (((v >> 16) as i32 - 32768) as f32) * 0.25f32;
    let n = id as f32;
    // 64 bits, so that INT_MIN / -1 is defined; SPIR-V % takes the sign of d
    let q = s as i64 / d as i64;
    let mut m = s as i64 % d as i64;
    if m != 0 && ((m < 0) != (d < 0)) {
        m += d as i64;
    }
    let mut r = (v / id.wrapping_add(1)).wrapping_add(v % id.wrapping_add(3));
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
        .wrapping_add((((a / 8.0) as i32) as u32).wrapping_mul(5))
        .wrapping_add(((a - 4.0 * (a / 4.0).floor()) * 4.0) as u32);
    r = r
        .wrapping_mul(31)
        .wrapping_add(((n * n).sqrt() + 0.5) as u32);
    r = r
        .wrapping_mul(31)
        .wrapping_add((a + (16.0 - a) * 0.25) as i32 as u32)
        .wrapping_add((a >= 0.0) as u32)
        .wrapping_add(((((a > 0.0) as i32) - ((a < 0.0) as i32)) as u32).wrapping_mul(7));
    r = r
        .wrapping_mul(31)
        .wrapping_add((((s > 0) as i32) - ((s < 0) as i32)) as u32)
        .wrapping_add((a * 4.0 + n) as i32 as u32);
    r
}

fn divide(input: &[u32], at: u32) -> u32 {
    divide_reference(at, input[(at & 255) as usize])
}

/// shared.comp: four rounds of s[l] += s[l + 1], which leaves binomial weights
fn shared_reference(id: u32, size: u32) -> u32 {
    const WEIGHT: [u32; 5] = [1, 4, 6, 4, 1];
    let first = id / size * size;
    let mut sum = 0u32;
    for j in 0..5u32 {
        let index = first.wrapping_add((id - first + j) % size);
        sum = sum
            .wrapping_add(WEIGHT[j as usize].wrapping_mul(index.wrapping_mul(3).wrapping_add(1)));
    }
    sum
}

fn shared_one(_input: &[u32], id: u32) -> u32 {
    shared_reference(id, 8)
}

fn shared_64(_input: &[u32], id: u32) -> u32 {
    shared_reference(id, 64)
}

fn shared_wide(_input: &[u32], id: u32) -> u32 {
    shared_reference(id, 1024)
}

/// atomics.comp, over the whole output buffer: ~0 where it writes nothing
fn atomics_reference(input: &[u32], at: u32, groups: u32, size: u32) -> u32 {
    let total = groups * size;
    if at < groups * 8 {
        let (mut sum, mut low, mut high, mut bits, mut parity, mut ids) =
            (0u32, !0u32, 0u32, 0u32, 0u32, 0u32);
        let (mut smallest, mut largest) = (0x7fff_ffffi32, -0x7fff_ffffi32);
        for l in 0..size {
            let v = input[((at / 8 * size + l) & 255) as usize];
            sum = sum.wrapping_add(v);
            parity ^= v;
            bits |= 1u32 << (l & 31);
            ids = ids.wrapping_add(l);
            if v < low {
                low = v;
            }
            if v > high {
                high = v;
            }
            if (v as i32) < smallest {
                smallest = v as i32;
            }
            if (v as i32) > largest {
                largest = v as i32;
            }
        }
        let r = [
            sum,
            low,
            high,
            bits,
            parity,
            smallest as u32,
            largest as u32,
            ids,
        ];
        return r[(at % 8) as usize];
    }
    // the buffer starts as all ones, which is the first ticket
    if at == 1024 {
        return total - 1;
    }
    if at == 1025 {
        return total.wrapping_mul(total - 1) / 2 - 1;
    }
    if (2048..3072).contains(&at) && (at == 3071 || at - 2048 < total - 1) {
        return 0;
    }
    !0
}

fn atomics(input: &[u32], at: u32) -> u32 {
    atomics_reference(input, at, 4, 64)
}

fn atomics_wide(input: &[u32], at: u32) -> u32 {
    atomics_reference(input, at, 1, 1024)
}

/// vectors.comp, one dword of the output: eight per invocation
fn vectors_reference(input: &[u32], at: u32, size: u32) -> u32 {
    let id = at / 8;
    let l = id % size;
    let add = [id, id.wrapping_mul(2), 5, id >> 1];
    let k = [1u32, 10, 100, 1000];
    let mut v = [0u32; 4];
    let mut w = [0u32; 4];
    let mut sum = [0u32; 4];
    let mut pick = [0u32; 4];
    let mut t = [0u32; 4];
    let mut greater = 0u32;
    let mut below = 1i32;

    for c in 0..4usize {
        v[c] = input[((id & 63) * 4) as usize + c];
        w[c] = input[(((id.wrapping_add(7)) & 63) * 4) as usize + 3 - c];
        sum[c] = v[c].wrapping_add(w[c].wrapping_mul(3)) ^ add[c];
        pick[c] = if v[c] > w[c] { w[c] } else { sum[c] };
        greater |= (v[c] > w[c]) as u32;
        if c < 2 {
            below &= (v[c] < w[c]) as i32;
        }
        t[c] = sum[c];
    }
    let mut f = [0f32; 3];
    let mut g = [0f32; 3];
    for c in 0..3usize {
        f[c] = (v[c] & 15) as f32;
        g[c] = (w[c] & 15) as f32;
    }
    t[(id & 3) as usize] = 99;
    let next = id.wrapping_sub(l).wrapping_add((l + 1) % size);
    let y = 1u32.wrapping_add((id & 3).wrapping_mul(v[1])) ^ pick[2];

    match at % 8 {
        0..=2 => pick[(at % 8) as usize],
        3 => ir::from_float(
            (f[0] * g[0] + f[1] * g[1] + f[2] * g[2]) * 1000.0
                + (f[1] * g[2] - f[2] * g[1]) * 100.0
                + (f[2] * g[0] - f[0] * g[2]) * 10.0
                + (f[0] * g[1] - f[1] * g[0]),
        ),
        4 => input[((next & 63) * 4) as usize].wrapping_add(input[((next & 63) * 4 + 3) as usize]),
        5 => greater
            .wrapping_add(if below != 0 { 2 } else { 0 })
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

fn vectors(input: &[u32], at: u32) -> u32 {
    vectors_reference(input, at, 64)
}

fn vectors_wide(input: &[u32], at: u32) -> u32 {
    vectors_reference(input, at, 1024)
}

/// merged.comp: eight dwords an invocation
fn merged_reference(input: &[u32], at: u32, size: u32) -> u32 {
    let (id, field) = (at / 8, at % 8);
    let element = |k: u32, c: u32| input[((k & 63) * 4 + c) as usize];
    // the neighbour's vector, its components reversed
    let other = id / size * size + (id % size + 1) % size;
    let next = |c: u32| element(other, 3 - c);
    let t = |c: u32| element(id.wrapping_mul(5), 1 + c);
    match field {
        0..4 => element(id, field).wrapping_add(next(field)),
        4 | 5 => element(63, field - 2) ^ t(field - 4),
        6 => t(2).wrapping_add(next(0)),
        _ => element(id + 9, 0),
    }
}

fn merged(input: &[u32], at: u32) -> u32 {
    merged_reference(input, at, 64)
}

fn merged_wide(input: &[u32], at: u32) -> u32 {
    merged_reference(input, at, 1024)
}

/// constdiv.comp: eight results an invocation
fn constant_division(input: &[u32], at: u32) -> u32 {
    let (id, field) = (at / 8, at % 8);
    let x = input[(id & 255) as usize].wrapping_add(id);
    let s = x as i32;
    match field {
        0 => x / 7,
        1 => x % 10,
        2 => (x / 641).wrapping_add((x % 641).wrapping_mul(16_777_216)),
        3 => x % 100_003,
        4 => (x / 0x8000_0001).wrapping_add((x % 0x8000_0001).wrapping_mul(2)),
        5 => (x / 16).wrapping_add((x % 32).wrapping_mul(268_435_456)),
        6 => ((s / -3) as u32).wrapping_add(((s / 1_000_000) as u32).wrapping_mul(65536)),
        _ => x.wrapping_add(x / u32::MAX),
    }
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
                return count.wrapping_add(1000);
            }
            count = (count.wrapping_mul(3).wrapping_add(b)) & 0xFFFF;
        }
        count = count.wrapping_add(1);
    }
    count
}

fn calls(input: &[u32], id: u32) -> u32 {
    let v = input[(id & 255) as usize];
    let of = (v & 7) + 2;
    let mut multiple = 0u32;
    let mut found = false;
    let low = v & 0xFFFF;
    let mut sum = id;
    let mut k = 0u32;
    let mut odd = 0u32;
    if id & 15 == 7 {
        return id;
    }
    let mut m = id;
    while m < id + 32 && !found {
        if m.is_multiple_of(of) {
            multiple = m;
            found = true;
        }
        m += 1;
    }
    sum = sum.wrapping_add(low);
    loop {
        k += 1;
        if k & 1 != 0 {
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
fn matrices_reference(input: &[u32], at: u32, size: u32) -> u32 {
    const PRIMES: [u32; 8] = [2, 3, 5, 7, 11, 13, 17, 19];
    let id = at / 16;
    let mut x = [0u32; 4];
    let mut y = [0u32; 4];
    for c in 0..4usize {
        x[c] = input[((id & 63) * 4) as usize + c] & 7;
        y[c] = input[(((id.wrapping_add(1)) & 63) * 4) as usize + c] & 7;
    }
    let mut a = [[0u32; 3]; 3];
    let mut b = [[0u32; 3]; 2];
    for r in 0..3 {
        a[0][r] = x[r];
        a[1][r] = y[r];
    }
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
    for (j, entry) in table.iter_mut().enumerate() {
        *entry = (j as u32).wrapping_mul(x[0]).wrapping_add(y[1]);
    }
    table[(id & 15) as usize] = table[(id & 15) as usize].wrapping_add(100);
    let chosen = x[1] & 3;
    let seen = id.wrapping_add(if ((y[0] + (id & 1)) & 3) == (y[0] & 3) {
        7
    } else {
        0
    });
    let counter = 3u32
        .wrapping_add(PRIMES[(id & 7) as usize])
        .wrapping_add(PRIMES[(x[3] & 7) as usize]);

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
        3 => {
            (2u32.wrapping_mul(a[1][0])).wrapping_add(2u32.wrapping_mul(a[0][2]).wrapping_mul(256))
        }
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
            let other = id.wrapping_sub(id % size).wrapping_add(k);
            let mut m = [[0u32; 3]; 3];
            for r in 0..3 {
                m[0][r] = input[((other & 63) * 4) as usize + r] & 7;
                m[1][r] = input[(((other.wrapping_add(1)) & 63) * 4) as usize + r] & 7;
            }
            m[2][0] = input[((other & 63) * 4 + 3) as usize] & 7;
            m[2][1] = input[(((other.wrapping_add(1)) & 63) * 4 + 3) as usize] & 7;
            m[2][2] = 1;
            m[(x[0] % 3) as usize][(y[1] % 3) as usize]
        }
        9 => ((id >> 2) & 3).wrapping_mul(201),
        _ => !0,
    }
}

fn matrices(input: &[u32], at: u32) -> u32 {
    matrices_reference(input, at, 64)
}

fn matrices_wide(input: &[u32], at: u32) -> u32 {
    matrices_reference(input, at, 1024)
}

/// switch.comp
fn switches(input: &[u32], id: u32) -> u32 {
    let v = input[(id & 255) as usize];
    let mut sum = 0u32;
    for k in 0..8u32 {
        match (v.wrapping_add(k)) % 7 {
            0 => {
                sum = sum.wrapping_add(1);
                sum = sum.wrapping_add(10);
            }
            1 => sum = sum.wrapping_add(10),
            2 | 3 => continue,
            4 => {
                if k & 1 == 0 {
                    sum = sum.wrapping_add(1000);
                } else {
                    if id & 1 == 0 {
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
    let tail = if v & 3 == 0 {
        7
    } else if v & 3 == 1 {
        100
    } else {
        v
    };
    sum.wrapping_mul(1000).wrapping_add(tail)
}

/// groups: the dispatch; values: how many results the shader writes
/// bits.comp, one dword of the output: sixteen per invocation
fn bits(input: &[u32], at: u32) -> u32 {
    let id = at / 16;
    let x = input[(id & 255) as usize];
    let y = input[((id.wrapping_mul(7) + 1) & 255) as usize];
    let offset = y & 31;
    let count = (y >> 8) % (33 - offset);
    let mask = ((1u64 << count) - 1) as u32;
    let byte = |i: u32| (x >> (8 * i)) & 255;
    let snorm = |v: f32, max: f32| (v.clamp(-1.0, 1.0) * max).round_ties_even() as i32 as u32;
    let msb = |v: u32| 31u32.wrapping_sub(v.leading_zeros());
    match at % 16 {
        0 => x.count_ones(),
        1 => match x & y & (y >> 3) {
            0 => !0,
            v => v.trailing_zeros(),
        },
        2 => msb(x >> (y & 31)),
        3 => {
            let v = (x as i32) >> (y & 31);
            msb(if v < 0 { !v as u32 } else { v as u32 })
        }
        4 => x.reverse_bits(),
        5 => x.checked_shr(offset).unwrap_or(0) & mask,
        6 if count == 0 => 0,
        6 => (((x << (32 - offset - count)) as i32) >> (32 - count)) as u32,
        7 => {
            let moved = mask.checked_shl(offset).unwrap_or(0);
            (x & !moved) | ((y >> 3).checked_shl(offset).unwrap_or(0) & moved)
        }
        8 => (0..4).fold(0, |r, i| {
            let v = (byte(i) as i32 - 128) as f32 * 0.007_812_5 * 1.25;
            r | ((snorm(v, 127.0) & 255) << (8 * i))
        }),
        9 => (0..4).fold(0, |r, i| {
            let v = byte(i) as f32 * 0.004_882_812_5;
            r | (((v.clamp(0.0, 1.0) * 255.0).round_ties_even() as u32) << (8 * i))
        }),
        10 => [x & 65535, y >> 16]
            .iter()
            .enumerate()
            .fold(0, |r, (i, &h)| {
                let v = (h as i32 - 32768) as f32 / 32768.0;
                r | ((snorm(v, 32767.0) & 65535) << (16 * i))
            }),
        11 => [x, y].iter().enumerate().fold(0, |r, (i, &v)| {
            let wide = (v & 0x807F_FFFF) | ((100 + ((v >> 23) & 63)) << 23);
            r | (half(f32::from_bits(wide)) << (16 * i))
        }),
        12 => unhalf(x & 65535),
        13 => unhalf(x >> 16),
        // unpacking and packing unorm gives the word back
        14 => {
            let s = ((y >> 8) as i8).max(-127);
            x ^ (i32::from(s) + 127) as u32
        }
        _ => match y & 3 {
            0 | 1 => 2,
            2 => 1,
            _ => {
                let f = f32::from_bits(x);
                u32::from(f.is_nan()) | (u32::from(f.is_infinite()) << 1)
            }
        },
    }
}

/// A float as a half, rounded to even.
fn half(f: f32) -> u32 {
    let sign = (f.to_bits() >> 16) & 0x8000;
    let v = f64::from(f.abs());
    let magnitude = if f.is_nan() {
        0x7E00
    } else if v >= 65536.0 {
        0x7C00
    } else if v < 1.0 / 16384.0 {
        (v * 16_777_216.0).round_ties_even() as u32
    } else {
        let exponent = ((f.to_bits() >> 23) & 255) as i32 - 127;
        let mantissa = (v / 2f64.powi(exponent - 10)).round_ties_even() as u32;
        (((exponent + 15) as u32) << 10) + (mantissa - 1024)
    };
    sign | magnitude
}

/// The bits of the float a half stands for.
fn unhalf(h: u32) -> u32 {
    let sign = (h & 0x8000) << 16;
    let (exponent, mantissa) = ((h >> 10) & 31, h & 1023);
    sign | match exponent {
        0 => (mantissa as f32 / 16_777_216.0).to_bits(),
        31 => 0x7F80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    }
}

/// functions.comp, one dword of the output: sixteen per invocation
fn functions(input: &[u32], at: u32) -> u32 {
    let id = at / 16;
    let x = input[(id & 255) as usize];
    let y = input[((id.wrapping_mul(7) + 1) & 255) as usize];
    let pick = |v: u32, shifts: [u32; 4]| shifts.map(|s| i64::from((v >> s) & 7));
    let columns = [
        pick(x, [0, 3, 6, 9]),
        pick(y, [0, 3, 6, 9]),
        pick(x ^ y, [12, 15, 18, 21]),
        pick(x.wrapping_add(y), [2, 7, 13, 19]),
    ];
    fn determinant(c: &[[i64; 4]], rows: &[usize]) -> i64 {
        if rows.is_empty() {
            return 1;
        }
        let terms = rows.iter().enumerate().map(|(i, &row)| {
            let others: Vec<usize> = rows.iter().copied().filter(|&r| r != row).collect();
            let sign = if i % 2 == 0 { 1 } else { -1 };
            sign * c[0][row] * determinant(&c[1..], &others)
        });
        terms.sum()
    }
    let w = ((y & 4095) as f32 - 2047.5) * 0.001_953_125;
    match at % 16 {
        0 => determinant(&columns, &[0, 1]) as u32,
        1 => determinant(&columns, &[0, 1, 2]) as u32,
        2 => determinant(&columns, &[0, 1, 2, 3]) as u32,
        11 => {
            let exponent = ((w.abs().to_bits() >> 23) as i32) - 126;
            (exponent + 64) as u32 | 256
        }
        12 => {
            let e = (y >> 24) as i32 - 128;
            let r = w * 2f32.powi(e / 2) * 2f32.powi(e - e / 2);
            // too small for a normal float: flushed to zero, as the GPU does
            let r = if r.is_subnormal() {
                0.0f32.copysign(r)
            } else {
                r
            };
            r.to_bits()
        }
        13 => {
            let [p, q, s] = [columns[0], columns[1], columns[2]];
            let dot: i64 = (0..3).map(|k| (s[k] - 3) * q[k]).sum();
            let n = if dot < 0 { 1 } else { -1 };
            (n * (p[0] + 8 * p[1] + 64 * p[2])) as u32
        }
        15 => 31 - (x | 1).leading_zeros(),
        _ => 1,
    }
}

/// specialized.comp, with the constants it was built with.
fn specialized_with(input: &[u32], id: u32, count: u32, extra: bool, scale: f32, size: u32) -> u32 {
    let picked = input[((id + id % count) & 255) as usize];
    picked
        .wrapping_add((count * 3 + 2) * 1000)
        .wrapping_add(size * 1_000_000)
        .wrapping_add(u32::from(extra) * 100)
        .wrapping_add((scale * 4.0) as u32 * 100_000)
}

fn specialized(input: &[u32], id: u32) -> u32 {
    specialized_with(input, id, 7, true, 2.5, 16)
}

fn specialized_defaults(input: &[u32], id: u32) -> u32 {
    specialized_with(input, id, 5, false, 1.5, 8)
}

/// The specialization constants a test sets.
fn constants(name: &str) -> &'static [(u32, u32)] {
    match name {
        "specialized" => &[(0, 16), (1, 7), (2, 1), (3, 0x4020_0000)],
        _ => &[],
    }
}

struct Test {
    name: &'static str,
    reference: Reference,
    groups: [u32; 3],
    values: u32,
}

const TESTS: &[Test] = &[
    Test {
        name: "constdiv",
        reference: constant_division,
        groups: [16, 1, 1],
        values: 8192,
    },
    Test {
        name: "constdiv_wide",
        reference: constant_division,
        groups: [1, 1, 1],
        values: 8192,
    },
    Test {
        name: "merged",
        reference: merged,
        groups: [16, 1, 1],
        values: 8192,
    },
    Test {
        name: "merged_wide",
        reference: merged_wide,
        groups: [1, 1, 1],
        values: 8192,
    },
    Test {
        name: "bits",
        reference: bits,
        groups: [16, 1, 1],
        values: 16384,
    },
    Test {
        name: "bits_wide",
        reference: bits,
        groups: [1, 1, 1],
        values: 16384,
    },
    Test {
        name: "functions",
        reference: functions,
        groups: [16, 1, 1],
        values: 16384,
    },
    Test {
        name: "functions_wide",
        reference: functions,
        groups: [1, 1, 1],
        values: 16384,
    },
    Test {
        name: "specialized",
        reference: specialized,
        groups: [64, 1, 1],
        values: 1024,
    },
    Test {
        name: "specialized_defaults",
        reference: specialized_defaults,
        groups: [128, 1, 1],
        values: 1024,
    },
    Test {
        name: "vectors",
        reference: vectors,
        groups: [16, 1, 1],
        values: 8192,
    },
    Test {
        name: "vectors_wide",
        reference: vectors_wide,
        groups: [1, 1, 1],
        values: 8192,
    },
    Test {
        name: "matrices",
        reference: matrices,
        groups: [16, 1, 1],
        values: 16384,
    },
    Test {
        name: "matrices_wide",
        reference: matrices_wide,
        groups: [1, 1, 1],
        values: 16384,
    },
    Test {
        name: "switch",
        reference: switches,
        groups: [16, 1, 1],
        values: 1024,
    },
    Test {
        name: "switch_wide",
        reference: switches,
        groups: [1, 1, 1],
        values: 1024,
    },
    Test {
        name: "calls",
        reference: calls,
        groups: [16, 1, 1],
        values: 1024,
    },
    Test {
        name: "calls_wide",
        reference: calls,
        groups: [1, 1, 1],
        values: 1024,
    },
    Test {
        name: "shared_one",
        reference: shared_one,
        groups: [1, 1, 1],
        values: 8,
    },
    Test {
        name: "shared",
        reference: shared_64,
        groups: [128, 1, 1],
        values: 8192,
    },
    Test {
        name: "shared_wide",
        reference: shared_wide,
        groups: [16, 1, 1],
        values: 16384,
    },
    Test {
        name: "atomics",
        reference: atomics,
        groups: [4, 1, 1],
        values: 65536,
    },
    Test {
        name: "atomics_wide",
        reference: atomics_wide,
        groups: [1, 1, 1],
        values: 65536,
    },
    Test {
        name: "arithmetic",
        reference: arithmetic,
        groups: [128, 1, 1],
        values: 1024,
    },
    Test {
        name: "collatz",
        reference: collatz,
        groups: [128, 1, 1],
        values: 1024,
    },
    Test {
        name: "primes",
        reference: primes,
        groups: [128, 1, 1],
        values: 1024,
    },
    Test {
        name: "grid",
        reference: grid,
        groups: [3, 2, 2],
        values: 540,
    },
    Test {
        name: "full",
        reference: full,
        groups: [2, 1, 1],
        values: 1024,
    },
    Test {
        name: "math",
        reference: math,
        groups: [16, 1, 1],
        values: 1024,
    },
    Test {
        name: "collatz_wide",
        reference: collatz,
        groups: [1, 1, 1],
        values: 1024,
    },
    Test {
        name: "math_wide",
        reference: math,
        groups: [1, 1, 1],
        values: 1024,
    },
    Test {
        name: "grid_wide",
        reference: grid_wide,
        groups: [3, 2, 2],
        values: 9828,
    },
    Test {
        name: "divide",
        reference: divide,
        groups: [16, 1, 1],
        values: 1024,
    },
    Test {
        name: "divide_wide",
        reference: divide,
        groups: [1, 1, 1],
        values: 1024,
    },
];

/// Runs every workgroup of the grid on the interpreter.
fn interpret(p: &Program, groups: [u32; 3], input: &mut [u32], output: &mut [u32]) {
    let mut memory = Memory::new().with(0, input).with(1, output);
    for z in 0..groups[2] {
        for y in 0..groups[1] {
            for x in 0..groups[0] {
                ir::eval_group(p, [x, y, z], &mut memory);
            }
        }
    }
}

/// Reads the words of `<SHADER_DIR>\<name>.spv`, at most MAX_WORDS of them.
fn load_spirv(name: &str) -> Vec<u32> {
    let path = format!("{SHADER_DIR}\\{name}.spv");
    match std::fs::read(&path) {
        Ok(bytes) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .take(MAX_WORDS)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Err(_) => {
            println!("cannot open {path}");
            Vec::new()
        }
    }
}

fn main() {
    let mut submit = false;
    let mut only: Option<String> = None; // run just the tests with this name
    for arg in std::env::args().skip(1) {
        if arg == "--submit" {
            submit = true;
        } else {
            only = Some(arg);
        }
    }

    let mut input = [0u32; ir::INPUT_DWORDS as usize];
    for (i, word) in input.iter_mut().enumerate() {
        *word = (i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(12345);
    }
    let mut compute = if submit {
        match Compute::new() {
            Ok(c) => Some(c),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    } else {
        None
    };

    let offline = test_buffers(
        codegen::Buffer {
            offset: 0,
            dwords: ir::INPUT_DWORDS,
        },
        codegen::Buffer {
            offset: 0,
            dwords: ir::OUTPUT_DWORDS,
        },
    );
    let mut output = vec![!0u32; ir::OUTPUT_DWORDS as usize];
    let mut failed = 0;
    for test in TESTS {
        if only.as_deref().is_some_and(|o| o != test.name) {
            continue;
        }
        let words = load_spirv(test.name.trim_end_matches("_defaults"));
        let program = if words.is_empty() {
            Err(String::new())
        } else {
            spirv::translate_specialized(&words, constants(test.name))
        };
        let p = match program {
            Ok(p) => p,
            Err(error) => {
                println!("{:<13} not translated: {}", test.name, error);
                failed += 1;
                continue;
            }
        };
        if codegen::compile(&p, &offline).is_err() {
            println!("{:<13} did not compile", test.name);
            failed += 1;
            continue;
        }

        // interpret offline, or run on the GPU
        output.fill(!0u32);
        if let Some(c) = compute.as_mut() {
            c.write_input(&input);
            c.fill_output(!0u32);
            let buffers = test_buffers(Compute::INPUT, Compute::OUTPUT);
            if let Err(e) = c.run(test.groups, &p, &buffers) {
                eprintln!("{e}");
                std::process::exit(1);
            }
            c.read_output(&mut output);
        } else {
            interpret(&p, test.groups, &mut input, &mut output);
        }

        let mut wrong = 0;
        for id in 0..test.values {
            let expected = (test.reference)(&input, id);
            if output[id as usize] != expected && wrong < 12 {
                println!(
                    "  at {id}: got {}, expected {expected}",
                    output[id as usize]
                );
            }
            wrong += (output[id as usize] != expected) as i32;
        }
        for id in test.values..ir::OUTPUT_DWORDS {
            wrong += (output[id as usize] != !0u32) as i32;
        }
        println!(
            "SIMD{:<2} {:<13} {:3} IR instructions, {} values {}, {} wrong",
            codegen::simd(&p),
            test.name,
            p.inst.len(),
            test.values,
            if submit { "on the GPU" } else { "interpreted" },
            wrong
        );
        failed += (wrong != 0) as i32;
    }
    std::process::exit((failed != 0) as i32);
}
