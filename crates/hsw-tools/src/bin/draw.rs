//! Render with our own state, shader and vertices, and check every pixel.
//! Needs no captured files. usage: draw fill|triangle|vertex|color [--submit]
//! The last two run a vertex shader, the last also interpolates colours.

use hsw::gen75::render::{Renderer, Topology, Vertex};
use hsw::kmt::Device;

const W: u32 = 256;
const H: u32 = 256;

/// A rectangle is given by three corners. No edge of the triangle passes through
/// a pixel centre, so coverage has exactly one right answer.
const RECT: [f32; 6] = [W as f32, H as f32, 0.0, H as f32, 0.0, 0.0];
const TRI: [f32; 6] = [128.0, 16.0, 240.0, 240.0, 16.0, 240.0];

fn inside(v: &[f32], x: f32, y: f32) -> bool {
    let (mut pos, mut neg) = (0, 0);
    for i in 0..3 {
        let a = &v[i * 2..i * 2 + 2];
        let j = (i + 1) % 3;
        let b = &v[j * 2..j * 2 + 2];
        let e = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        pos += (e > 0.0) as i32;
        neg += (e < 0.0) as i32;
    }
    pos == 3 || neg == 3
}

/// The corners of `TRI`, each with its own colour.
const COLORS: [[f32; 4]; 3] = [
    [1.0, 0.0, 0.0, 1.0],
    [0.0, 1.0, 0.0, 1.0],
    [0.0, 0.25, 1.0, 1.0],
];

/// What a pixel centre inside `TRI` gets: the corners' colours, weighted by the
/// areas opposite them.
fn interpolated(x: f32, y: f32) -> [f32; 4] {
    let corner = |i: usize| (TRI[i % 3 * 2], TRI[i % 3 * 2 + 1]);
    let area = |(ax, ay): (f32, f32), (bx, by): (f32, f32), (cx, cy): (f32, f32)| {
        (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    };
    let whole = area(corner(0), corner(1), corner(2));
    let mut color = [0.0; 4];
    for (i, vertex) in COLORS.iter().enumerate() {
        let weight = area((x, y), corner(i + 1), corner(i + 2)) / whole;
        for (sum, c) in color.iter_mut().zip(vertex) {
            *sum += weight * c;
        }
    }
    color
}

/// Draws `TRI` through the vertex shader and checks every pixel: returns the
/// number that are wrong.
fn vertex_test(renderer: &mut Renderer, flat: Option<[f32; 4]>) -> Result<i32, String> {
    let vertices: Vec<Vertex> = (0..3)
        .map(|i| Vertex {
            position: [TRI[i * 2], TRI[i * 2 + 1]],
            color: COLORS[i],
        })
        .collect();
    renderer.draw_colored(&vertices, flat)?;
    let px = renderer.pixels();
    let (mut covered, mut expected, mut wrong) = (0, 0, 0);
    let mut worst = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let want = inside(&TRI, cx, cy);
            let at = ((y * W + x) * 4) as usize;
            let got: [f32; 4] = std::array::from_fn(|c| f32::from_bits(px[at + c]));
            let empty = px[at..at + 4].iter().all(|&v| v == 0);
            expected += i32::from(want);
            covered += i32::from(!empty);
            wrong += i32::from(if want {
                let color = flat.unwrap_or_else(|| interpolated(cx, cy));
                let error = got
                    .iter()
                    .zip(color)
                    .fold(0.0f32, |m, (g, c)| m.max((g - c).abs()));
                worst = worst.max(error);
                empty || error > 1.0 / 512.0
            } else {
                !empty
            });
        }
    }
    println!("{covered} pixels drawn, {expected} expected, {wrong} wrong, error {worst:.6}");
    let bytes: Vec<u32> = px
        .iter()
        .map(|&v| (f32::from_bits(v).clamp(0.0, 1.0) * 255.0).round() as u32)
        .collect();
    let name = if flat.is_some() { "vertex" } else { "color" };
    let _ = std::fs::write(format!("build\\{name}.bmp"), bmp(&bytes));
    Ok(wrong)
}

/// A 24-bit BMP, top row first. Pixels are R, G, B, A dwords.
fn bmp(px: &[u32]) -> Vec<u8> {
    let size = 54 + W * 3 * H;
    let mut f = Vec::with_capacity(size as usize);
    // BITMAPFILEHEADER
    f.extend_from_slice(b"BM");
    f.extend_from_slice(&size.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&0u16.to_le_bytes());
    f.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER
    f.extend_from_slice(&40u32.to_le_bytes());
    f.extend_from_slice(&(W as i32).to_le_bytes());
    f.extend_from_slice(&(-(H as i32)).to_le_bytes());
    f.extend_from_slice(&1u16.to_le_bytes());
    f.extend_from_slice(&24u16.to_le_bytes());
    f.extend_from_slice(&0u32.to_le_bytes());
    f.extend_from_slice(&(W * 3 * H).to_le_bytes());
    f.extend_from_slice(&[0; 16]); // resolution, colours used and important
    // W * 3 is a multiple of 4: no row padding
    for t in px.as_chunks::<4>().0 {
        f.extend_from_slice(&[t[2] as u8, t[1] as u8, t[0] as u8]);
    }
    f
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let modes = ["fill", "triangle", "vertex", "color"];
    if args.len() < 2 || !modes.contains(&args[1].as_str()) {
        println!("usage: draw.exe fill|triangle|vertex|color [--submit]");
        std::process::exit(1);
    }
    let triangle = args[1] == "triangle";
    let submit = args.len() > 2 && args[2] == "--submit";
    let color = [255u32, 128, 0, 255];

    let mut dev = match Device::open() {
        Ok(d) => d,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let mut renderer = match Renderer::new(&mut dev, W, H) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    if !submit {
        println!("dry run: nothing submitted");
        return;
    }

    if args[1] == "vertex" || args[1] == "color" {
        let flat = (args[1] == "vertex").then_some([1.0, 0.5, 0.0, 1.0]);
        match vertex_test(&mut renderer, flat) {
            Ok(wrong) => std::process::exit(i32::from(wrong != 0)),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }

    let (topology, corners) = if triangle {
        (Topology::Triangles, &TRI)
    } else {
        (Topology::Rectangle, &RECT)
    };
    if let Err(e) = renderer.draw(topology, corners, 3, color) {
        eprintln!("{e}");
        std::process::exit(1);
    }

    let px = renderer.pixels();
    let (mut covered, mut expected, mut wrong) = (0, 0, 0);
    for y in 0..H {
        for x in 0..W {
            let want = !triangle || inside(&TRI, x as f32 + 0.5, y as f32 + 0.5);
            let at = ((y * W + x) * 4) as usize;
            let t = &px[at..at + 4];
            let got = t == color;
            let empty = t.iter().all(|&v| v == 0);
            expected += want as i32;
            covered += got as i32;
            wrong += if want { !got } else { !empty } as i32;
        }
    }
    println!("{covered} pixels drawn, {expected} expected, {wrong} wrong");

    // written where the C test wrote it, relative to the working directory
    let path = format!("build\\{}.bmp", args[1]);
    let _ = std::fs::write(&path, bmp(&px));
    std::process::exit((wrong != 0) as i32);
}
