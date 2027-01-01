//! Render with our own state, shader and vertices, and check every pixel.
//! Needs no captured files.
//! usage: draw fill|triangle|vertex|color|nearest|linear|shader|shaders|direct [--submit]
//! From vertex on there is a vertex shader and colours are interpolated; the last
//! two of these also sample a texture. shader runs tests/shaders/pixel.frag,
//! compiled, and `shaders` adds tests/shaders/vertex.vert; both are compared
//! with the interpreter. `batched` checks the cases in which a batch must run
//! before it is full.

use hsw::gen75::codegen::{self, Buffer, Buffers};
use hsw::gen75::render::{
    Attribute, AttributeFormat, Draw, Filter, Format, Pipeline3d, Renderer, Sampled, Sampler,
    Scissor, State, Target, Texture, Topology, Vertex, VertexBinding, Viewport,
};
use hsw::ir::{self, Program, Stage};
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

/// Texture coordinates of the corners of `TRI`, reaching past the edges of the
/// texture so that wrapping shows.
const UV: [[f32; 2]; 3] = [[0.5, -0.25], [1.25, 1.25], [-0.25, 1.25]];
/// Not square, and every texel different.
const TEXTURE: (u32, u32) = (16, 8);

fn texel(x: u32, y: u32) -> u32 {
    (x * 16) | ((y * 32) << 8) | (((x + y) % 2 * 200 + 40) << 16) | (0xFF << 24)
}

fn texel_color(x: i32, y: i32) -> [f32; 4] {
    let (w, h) = (TEXTURE.0 as i32, TEXTURE.1 as i32);
    let t = texel(x.rem_euclid(w) as u32, y.rem_euclid(h) as u32);
    t.to_le_bytes().map(|b| f32::from(b) / 255.0)
}

/// What sampling at `uv` gives, or nothing where nearest filtering is on the
/// border of two texels and either answer is right.
fn sampled([u, v]: [f32; 2], filter: Filter) -> Option<[f32; 4]> {
    let (x, y) = (u * TEXTURE.0 as f32, v * TEXTURE.1 as f32);
    if filter == Filter::Nearest {
        let near_border = |a: f32| (a - a.round()).abs() < 0.01;
        return (!near_border(x) && !near_border(y))
            .then(|| texel_color(x.floor() as i32, y.floor() as i32));
    }
    // between the four texel centres around the point
    let (x, y) = (x - 0.5, y - 0.5);
    let (left, top) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - x.floor(), y - y.floor());
    Some(std::array::from_fn(|c| {
        let row = |dy| {
            texel_color(left, top + dy)[c] * (1.0 - fx) + texel_color(left + 1, top + dy)[c] * fx
        };
        row(0) * (1.0 - fy) + row(1) * fy
    }))
}

/// The values of the corners at a pixel centre, weighted by the areas opposite
/// them.
fn interpolated<const N: usize>(
    corners: &[f32; 6],
    values: &[[f32; N]; 3],
    x: f32,
    y: f32,
) -> [f32; N] {
    let corner = |i: usize| (corners[i % 3 * 2], corners[i % 3 * 2 + 1]);
    let area = |(ax, ay): (f32, f32), (bx, by): (f32, f32), (cx, cy): (f32, f32)| {
        (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    };
    let whole = area(corner(0), corner(1), corner(2));
    let mut result = [0.0; N];
    for (i, vertex) in values.iter().enumerate() {
        let weight = area((x, y), corner(i + 1), corner(i + 2)) / whole;
        for (sum, c) in result.iter_mut().zip(vertex) {
            *sum += weight * c;
        }
    }
    result
}

enum Pixels {
    Flat([f32; 4]),
    Interpolated,
    Textured(Filter),
    Compiled(Box<Program>),
    Programs(Box<(Program, Program)>),
}

/// A triangle: corners in pixels, and what each carries to the pixel shader.
#[derive(Clone, Copy)]
struct Scene {
    corners: [f32; 6],
    colors: [[f32; 4]; 3],
    uv: [[f32; 2]; 3],
}

const PLAIN: Scene = Scene {
    corners: TRI,
    colors: COLORS,
    uv: UV,
};

/// What the vertex shader in `p` makes of `PLAIN`, run on the interpreter.
fn transformed(p: &Program) -> Scene {
    let mut scene = PLAIN;
    for i in 0..3 {
        let mut inputs = [0u32; 12];
        let position = [
            TRI[i * 2] / W as f32 * 2.0 - 1.0,
            1.0 - TRI[i * 2 + 1] / H as f32 * 2.0,
            0.0,
            1.0,
        ];
        let attributes = position.iter().chain(&COLORS[i]).chain(&UV[i]);
        for (to, from) in inputs.iter_mut().zip(attributes) {
            *to = from.to_bits();
        }
        let mut memory = ir::Memory::new();
        memory.inputs = &inputs;
        ir::eval_at(p, &[0; 9], &mut memory);
        let out = memory.outputs.map(f32::from_bits);
        scene.corners[i * 2] = (out[0] + 1.0) * W as f32 / 2.0;
        scene.corners[i * 2 + 1] = (1.0 - out[1]) * H as f32 / 2.0;
        // locations 1 and 2 are slots 2 and 3
        scene.colors[i].copy_from_slice(&out[8..12]);
        scene.uv[i].copy_from_slice(&out[12..14]);
    }
    scene
}

/// The colour the shader in p gives a pixel centre.
fn evaluate(p: &Program, s: &Scene, x: f32, y: f32) -> [f32; 4] {
    let color = interpolated(&s.corners, &s.colors, x, y);
    let uv = interpolated(&s.corners, &s.uv, x, y);
    let mut inputs = [0u32; 12];
    for (to, from) in inputs[4..8].iter_mut().zip(color) {
        *to = from.to_bits();
    }
    inputs[8] = uv[0].to_bits();
    inputs[9] = uv[1].to_bits();
    let mut memory = ir::Memory::new();
    memory.inputs = &inputs;
    ir::eval_at(p, &[0; 9], &mut memory);
    std::array::from_fn(|c| f32::from_bits(memory.outputs[c]))
}

/// Nothing where the shader jumps within a hundredth of a pixel, so that either
/// side is right.
fn expected_at(p: &Program, s: &Scene, x: f32, y: f32) -> Option<[f32; 4]> {
    let centre = evaluate(p, s, x, y);
    let near = [(-0.01, 0.0), (0.01, 0.0), (0.0, -0.01), (0.0, 0.01)];
    near.iter()
        .all(|&(dx, dy)| {
            let other = evaluate(p, s, x + dx, y + dy);
            centre.iter().zip(other).all(|(a, b)| (a - b).abs() < 0.01)
        })
        .then_some(centre)
}

fn load_shader(name: &str, stage: Stage) -> Result<Program, String> {
    let path = format!("build\\shaders\\{name}.spv");
    let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b))
        .collect();
    let p = hsw::spirv::translate(&words)?;
    if p.stage != stage {
        return Err(format!("{name}: not a {stage:?} shader"));
    }
    Ok(p)
}

/// Draws `TRI` through the vertex shader and checks every pixel: returns the
/// number that are wrong.
fn vertex_test(renderer: &mut Renderer, pixels: &Pixels, name: &str) -> Result<i32, String> {
    let vertices: Vec<Vertex> = (0..3)
        .map(|i| Vertex {
            position: [TRI[i * 2], TRI[i * 2 + 1]],
            color: COLORS[i],
            uv: UV[i],
        })
        .collect();
    let scene = match pixels {
        Pixels::Programs(p) => transformed(&p.0),
        _ => PLAIN,
    };
    match *pixels {
        Pixels::Programs(ref p) => {
            let none: Buffers = [Buffer::default(); ir::BUFFERS];
            let build = |p| codegen::compile(p, &none).map_err(|e| format!("{e:?}"));
            renderer.draw_programs(&vertices, &build(&p.0)?, &build(&p.1)?, 3)?;
        }
        Pixels::Compiled(ref p) => {
            let none: Buffers = [Buffer::default(); ir::BUFFERS];
            let kernel = codegen::compile(p, &none).map_err(|e| format!("{e:?}"))?;
            renderer.draw_with(&vertices, &kernel)?;
        }
        Pixels::Flat(color) => renderer.draw_colored(&vertices, Some(color))?,
        Pixels::Interpolated => renderer.draw_colored(&vertices, None)?,
        Pixels::Textured(filter) => {
            let (width, height) = TEXTURE;
            let texels: Vec<u32> = (0..width * height)
                .map(|i| texel(i % width, i / width))
                .collect();
            let texture = Texture {
                width,
                height,
                texels: &texels,
                filter,
            };
            renderer.draw_textured(&vertices, &texture)?;
        }
    }
    // texture filtering weighs texels with 8 bits of fraction
    let tolerance = match pixels {
        Pixels::Textured(Filter::Linear) => 1.0 / 128.0,
        // its math is approximate
        Pixels::Compiled(_) | Pixels::Programs(_) => 1.0 / 256.0,
        _ => 1.0 / 512.0,
    };
    let px = renderer.pixels();
    let (mut covered, mut expected, mut wrong) = (0, 0, 0);
    let mut worst = 0.0f32;
    for y in 0..H {
        for x in 0..W {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let want = inside(&scene.corners, cx, cy);
            let at = ((y * W + x) * 4) as usize;
            let got: [f32; 4] = std::array::from_fn(|c| f32::from_bits(px[at + c]));
            let empty = px[at..at + 4].iter().all(|&v| v == 0);
            expected += i32::from(want);
            covered += i32::from(!empty);
            wrong += i32::from(if want {
                let color = match *pixels {
                    Pixels::Compiled(ref p) => expected_at(p, &scene, cx, cy),
                    Pixels::Programs(ref p) => expected_at(&p.1, &scene, cx, cy),
                    Pixels::Flat(color) => Some(color),
                    Pixels::Interpolated => {
                        Some(interpolated(&scene.corners, &scene.colors, cx, cy))
                    }
                    Pixels::Textured(filter) => {
                        sampled(interpolated(&scene.corners, &scene.uv, cx, cy), filter).map(|t| {
                            let c = interpolated(&scene.corners, &scene.colors, cx, cy);
                            std::array::from_fn(|i| t[i] * c[i])
                        })
                    }
                };
                let error = color.map_or(0.0, |color| {
                    got.iter()
                        .zip(color)
                        .fold(0.0f32, |m, (g, c)| m.max((g - c).abs()))
                });
                worst = worst.max(error);
                empty || error > tolerance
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
    let _ = std::fs::write(format!("build\\{name}.bmp"), bmp(&bytes));
    Ok(wrong)
}

/// The compiled shaders of `shaders`, drawing into an 8-bit image with padded
/// rows from a vertex buffer laid out another way, through `Pipeline3d`.
fn direct_test(dev: &mut Device, vertex: &Program, pixel: &Program) -> Result<i32, String> {
    const PITCH: u32 = W * 4 + 64;
    const IMAGE_VA: u32 = 0x0200_0000;
    const VERTICES_VA: u32 = 0x0300_0000;
    let mut three_d = Pipeline3d::new(dev)?;
    let mut image = dev.alloc(IMAGE_VA.into(), (PITCH * H) as usize)?;
    image.fill(0, (PITCH * H / 4) as usize, 0);
    let mut vertices = dev.alloc(VERTICES_VA.into(), 4096)?;
    // position, colour in bytes, coordinate; a first vertex that is skipped
    let mut data = vec![0u32; 6];
    for i in 0..3 {
        let x = TRI[i * 2] / W as f32 * 2.0 - 1.0;
        let y = 1.0 - TRI[i * 2 + 1] / H as f32 * 2.0;
        let color = COLORS[i].map(|c| (c * 255.0).round() as u8);
        data.extend([x.to_bits(), y.to_bits(), 0, u32::from_le_bytes(color)]);
        data.extend(UV[i].map(f32::to_bits));
    }
    vertices.write(0, &data);

    let none: Buffers = [Buffer::default(); ir::BUFFERS];
    let build = |p| codegen::compile(p, &none).map_err(|e| format!("{e:?}"));
    let attribute = |offset, format| Attribute {
        binding: 0,
        offset,
        format,
    };
    // the shaders' clip space has y up; a negative height turns it over
    let viewport = Viewport {
        x: 0.0,
        y: H as f32,
        width: W as f32,
        height: -(H as f32),
        min_depth: 0.0,
        max_depth: 1.0,
    };
    three_d.draw(
        dev,
        &Draw {
            flat: 0,
            textures: &[],
            constants: None,
            pixel_constants: None,
            more_targets: [None; 3],
            kills: false,
            target: Target {
                address: IMAGE_VA,
                width: W,
                height: H,
                pitch: PITCH,
                format: Format::Rgba8,
            },
            bindings: &[VertexBinding {
                address: VERTICES_VA,
                bytes: data.len() as u32 * 4,
                stride: 24,
                instance_rate: 0,
            }],
            attributes: &[
                attribute(0, AttributeFormat::new(0x040, 3, false)),
                attribute(12, AttributeFormat::new(0x0C7, 4, false)),
                attribute(16, AttributeFormat::new(0x085, 2, false)),
            ],
            vertex: &build(vertex)?,
            pixel: &build(pixel)?,
            locations: 3,
            viewport,
            scissor: Scissor {
                x: 0,
                y: 0,
                width: W,
                height: H,
            },
            topology: Topology::Triangles,
            count: 3,
            first: 1,
            instances: 1,
            first_instance: 0,
            indices: None,
            numbered: false,
            state: State::default(),
        },
    )?;

    let mut px = vec![0u32; (PITCH * H / 4) as usize];
    image.read(0, &mut px);
    let scene = transformed(vertex);
    let (mut covered, mut expected, mut wrong) = (0, 0, 0);
    let mut worst = 0.0f32;
    for y in 0..H {
        for x in 0..PITCH / 4 {
            let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
            let want = x < W && inside(&scene.corners, cx, cy);
            let got = px[(y * PITCH / 4 + x) as usize];
            expected += i32::from(want);
            covered += i32::from(got != 0);
            wrong += i32::from(if want {
                let error = expected_at(pixel, &scene, cx, cy).map_or(0.0, |color| {
                    got.to_le_bytes()
                        .iter()
                        .zip(color)
                        .fold(0.0f32, |m, (&g, c)| {
                            m.max((f32::from(g) / 255.0 - c.clamp(0.0, 1.0)).abs())
                        })
                });
                worst = worst.max(error);
                // the colours went in as bytes and came out as bytes
                got == 0 || error > 2.0 / 255.0
            } else {
                got != 0
            });
        }
    }
    println!("{covered} pixels drawn, {expected} expected, {wrong} wrong, error {worst:.6}");
    Ok(wrong)
}

/// Triangles from `vertices` into all of a `W` by `H` target.
fn covering<'a>(
    target: Target,
    vertex: &'a [u32],
    pixel: &'a [u32],
    textures: &'a [Sampled],
    vertices: u32,
    (first, count): (u32, u32),
) -> Draw<'a> {
    static ATTRIBUTE: std::sync::OnceLock<[Attribute; 1]> = std::sync::OnceLock::new();
    let attributes = ATTRIBUTE.get_or_init(|| {
        [Attribute {
            binding: 0,
            offset: 0,
            format: AttributeFormat::new(0x085, 2, false),
        }]
    });
    let bindings = Box::leak(Box::new([VertexBinding {
        address: vertices,
        bytes: 8 * (first + count),
        stride: 8,
        instance_rate: 0,
    }]));
    Draw {
        target,
        more_targets: [None; 3],
        bindings,
        constants: None,
        pixel_constants: None,
        attributes,
        vertex,
        pixel,
        locations: 1,
        flat: 0,
        viewport: Viewport {
            x: 0.0,
            y: 0.0,
            width: W as f32,
            height: H as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        },
        scissor: Scissor {
            x: 0,
            y: 0,
            width: W,
            height: H,
        },
        topology: Topology::Triangles,
        count,
        first,
        instances: 1,
        first_instance: 0,
        indices: None,
        numbered: false,
        state: State::default(),
        textures,
        kills: false,
    }
}

/// What makes a batch run early: a draw that samples what another one has just
/// drawn, and kernels that no longer fit beside those it holds.
fn batched_test(dev: &mut Device) -> Result<i32, String> {
    const PITCH: u32 = W * 4;
    const FIRST_VA: u32 = 0x0200_0000;
    const SECOND_VA: u32 = 0x0210_0000;
    const VERTICES_VA: u32 = 0x0300_0000;
    /// Draws of a kernel each, every one in a square of its own.
    const SIDE: u32 = 16;
    const FIRST: u32 = 7;
    let mut three_d = Pipeline3d::new(dev)?;
    let bytes = (PITCH * H) as usize;
    let mut first = dev.alloc(FIRST_VA.into(), bytes)?;
    let mut second = dev.alloc(SECOND_VA.into(), bytes)?;
    let mut vertices = dev.alloc(VERTICES_VA.into(), 16 << 10)?;
    // a triangle that covers everything, then two for each square
    let mut data = vec![-1.0f32, -1.0, 3.0, -1.0, -1.0, 3.0];
    for n in 0..SIDE * SIDE {
        let at = |i: u32| i as f32 * 2.0 / SIDE as f32 - 1.0;
        let (left, top) = (at(n % SIDE), at(n / SIDE));
        let (right, bottom) = (at(n % SIDE + 1), at(n / SIDE + 1));
        data.extend([left, top, right, top, left, bottom]);
        data.extend([right, top, right, bottom, left, bottom]);
    }
    let data: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
    vertices.write(0, &data);

    let none: Buffers = [Buffer::default(); ir::BUFFERS];
    let build = |p: &Program| codegen::compile(p, &none).map_err(|e| format!("{e:?}"));
    let vertex = build(&load_shader("screen", Stage::Vertex)?)?;
    let sample = build(&load_shader("sample", Stage::Fragment)?)?;
    let shade = load_shader("shade", Stage::Fragment)?;
    let shaded = |value: u32| {
        let mut p = shade.clone();
        for i in &mut p.inst {
            if i.op == ir::Op::Const && i.imm == 0.25f32.to_bits() {
                i.imm = (value as f32 / 255.0).to_bits();
            }
        }
        let mut words = build(&p)?;
        // long, never run past its end, so that fewer fill the room for them
        words.resize(2048, 0);
        Ok::<_, String>(words)
    };
    let target = |address| Target {
        address,
        width: W,
        height: H,
        pitch: PITCH,
        format: Format::Rgba8,
    };
    let source = [Sampled {
        address: FIRST_VA,
        width: W,
        height: H,
        pitch: PITCH,
        format: Format::Rgba8,
        base_level: 0,
        levels: 1,
        sampler: Sampler::default(),
    }];

    // draw one image and, in the same batch, copy it by sampling it
    first.fill(0, bytes / 4, 0);
    second.fill(0, bytes / 4, 0);
    let plain = shaded(200)?;
    let draw = covering(target(FIRST_VA), &vertex, &plain, &[], VERTICES_VA, (0, 3));
    three_d.record(dev, &draw)?;
    let copy = covering(
        target(SECOND_VA),
        &vertex,
        &sample,
        &source,
        VERTICES_VA,
        (0, 3),
    );
    three_d.record(dev, &copy)?;
    three_d.flush(dev)?;
    let mut px = vec![0u32; bytes / 4];
    second.read(0, &mut px);
    let wrong = px.iter().filter(|&&p| p != 0xC8C8_C8C8).count();
    println!("sampled      {wrong} pixels wrong");
    let mut failed = wrong as i32;

    // more kernels than there is room for, all different
    first.fill(0, bytes / 4, 0);
    let side = W / SIDE;
    for n in 0..SIDE * SIDE {
        // every other one the first kernel, so that draws still in the batch
        // use what a new kernel would replace
        let kernel = shaded(if n.is_multiple_of(2) { FIRST } else { n })?;
        let square = (3 + 6 * n, 6);
        let draw = covering(target(FIRST_VA), &vertex, &kernel, &[], VERTICES_VA, square);
        three_d.record(dev, &draw)?;
    }
    three_d.flush(dev)?;
    first.read(0, &mut px);
    let wrong = (0..W * H)
        .filter(|&at| {
            let n = at / W / side * SIDE + at % W / side;
            let shade = if n.is_multiple_of(2) { FIRST } else { n };
            px[at as usize] != shade * 0x0101_0101
        })
        .count();
    println!("kernels      {wrong} pixels wrong");
    failed += wrong as i32;
    Ok(failed)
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
    let modes = [
        "fill", "triangle", "vertex", "color", "nearest", "linear", "shader", "shaders", "direct",
        "batched",
    ];
    if args.len() < 2 || !modes.contains(&args[1].as_str()) {
        println!(
            "usage: draw.exe fill|triangle|vertex|color|nearest|linear|shader|shaders|direct|batched [--submit]"
        );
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
    if args[1] == "direct" {
        if !submit {
            println!("dry run: nothing submitted");
            return;
        }
        let result = load_shader("vertex", Stage::Vertex)
            .and_then(|v| Ok((v, load_shader("pixel", Stage::Fragment)?)))
            .and_then(|(v, f)| direct_test(&mut dev, &v, &f));
        match result {
            Ok(wrong) => std::process::exit(i32::from(wrong != 0)),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
    if args[1] == "batched" {
        if !submit {
            println!("dry run: nothing submitted");
            return;
        }
        match batched_test(&mut dev) {
            Ok(wrong) => std::process::exit(i32::from(wrong != 0)),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }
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

    let pixels = match args[1].as_str() {
        "vertex" => Some(Pixels::Flat([1.0, 0.5, 0.0, 1.0])),
        "color" => Some(Pixels::Interpolated),
        "nearest" => Some(Pixels::Textured(Filter::Nearest)),
        "linear" => Some(Pixels::Textured(Filter::Linear)),
        "shaders" => match (
            load_shader("vertex", Stage::Vertex),
            load_shader("pixel", Stage::Fragment),
        ) {
            (Ok(v), Ok(f)) => Some(Pixels::Programs(Box::new((v, f)))),
            (v, f) => {
                eprintln!("{:?} {:?}", v.err(), f.err());
                std::process::exit(1);
            }
        },
        "shader" => match load_shader("pixel", Stage::Fragment) {
            Ok(p) => Some(Pixels::Compiled(Box::new(p))),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        _ => None,
    };
    if let Some(pixels) = pixels {
        match vertex_test(&mut renderer, &pixels, &args[1]) {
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
