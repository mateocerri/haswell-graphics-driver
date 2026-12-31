//! Render with our own state, shader and vertices, and check every pixel.
//! Needs no captured files. usage: draw fill|triangle [--submit]
//! Port of src/kmt/draw.c.

use hsw::gen75::render::{Renderer, Topology};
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
    if args.len() < 2 || (args[1] != "fill" && args[1] != "triangle") {
        println!("usage: draw.exe fill|triangle [--submit]");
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
