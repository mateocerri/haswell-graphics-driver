//! Damages the compiled test shaders at random and gives them to the SPIR-V
//! front end and the code generator. Any outcome is fine but a crash, a hang or a
//! panic in the code generator. Nothing goes to the GPU.
//!
//! `fuzz_test [rounds] [seed]`, after `tools\build-shaders.ps1`. The round is
//! printed before it runs if `FUZZ_TRACE` is set, to find one that kills the
//! process.

use std::panic::{AssertUnwindSafe, catch_unwind};

use hsw::gen75::codegen::{self, Buffer};
use hsw::{ir, spirv};
use hsw_tools::random::Rng;

const SHADER_DIR: &str = "build\\shaders";
/// Words of the header, which is left alone but for the id bound.
const HEADER: usize = 5;

fn modules() -> Vec<Vec<u32>> {
    let Ok(entries) = std::fs::read_dir(SHADER_DIR) else {
        return Vec::new();
    };
    let mut paths: Vec<_> = entries
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|e| e == "spv"))
        .collect();
    paths.sort(); // a seed must mean the same module everywhere
    paths
        .iter()
        .filter_map(|path| std::fs::read(path).ok())
        .map(|bytes| {
            let words = bytes.chunks_exact(4);
            words
                .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                .collect::<Vec<_>>()
        })
        .filter(|words| words.len() > HEADER)
        .collect()
}

/// Where each instruction starts.
fn instructions(words: &[u32]) -> Vec<usize> {
    let mut starts = Vec::new();
    let mut at = HEADER;
    while at < words.len() {
        let length = (words[at] >> 16) as usize;
        if length == 0 || at + length > words.len() {
            break;
        }
        starts.push(at);
        at += length;
    }
    starts
}

fn mutate(rng: &mut Rng, words: &mut Vec<u32>) {
    let starts = instructions(words);
    if starts.is_empty() {
        return;
    }
    let at = starts[rng.below(starts.len() as u32) as usize];
    let length = (words[at] >> 16) as usize;
    let bound = words[3].max(1);
    let operand = at + rng.below(length as u32) as usize;
    match rng.below(8) {
        // another id, which is what type and value confusion looks like
        0..=2 => {
            let target = operand.max(at + 1).min(words.len() - 1);
            words[target] = rng.below(bound);
        }
        // a literal at an edge
        3 => {
            let edges = [0, 1, 3, 4, 5, 255, 4096, 0x7FFF_FFFF, 0x8000_0000, !0];
            words[operand] = edges[rng.below(edges.len() as u32) as usize];
        }
        4 => words[operand] ^= 1 << rng.below(32),
        // an instruction missing, twice, or moved
        5 => drop(words.drain(at..at + length)),
        6 => {
            let copy = words[at..at + length].to_vec();
            let to = starts[rng.below(starts.len() as u32) as usize];
            drop(words.splice(to..to, copy));
        }
        _ => {
            let other = starts[rng.below(starts.len() as u32) as usize];
            words[at] = words[at] & 0xFFFF_0000 | words[other] & 0xFFFF;
        }
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut number = |default| args.next().and_then(|a| a.parse().ok()).unwrap_or(default);
    let (rounds, seed): (u32, u32) = (number(20_000), number(1));
    let modules = modules();
    if modules.is_empty() {
        println!("no shaders in {SHADER_DIR}: run tools\\build-shaders.ps1");
        std::process::exit(1);
    }

    // translate catches its own panics: they are refusals, and noise here
    std::panic::set_hook(Box::new(|_| {}));
    let trace = std::env::var_os("FUZZ_TRACE").is_some();
    let buffers = [Buffer::default(); ir::BUFFERS];
    let (mut accepted, mut compiled, mut panics) = (0u32, 0u32, 0u32);
    for round in 0..rounds {
        // each round has its own generator, so one can be run again alone
        let mut rng = Rng::from_seed(seed.wrapping_add(round));
        let mut words = modules[rng.below(modules.len() as u32) as usize].clone();
        for _ in 0..1 + rng.below(4) {
            mutate(&mut rng, &mut words);
        }
        if trace {
            println!("round {round}, seed {}", seed.wrapping_add(round));
        }
        let Ok(program) = spirv::translate(&words) else {
            continue;
        };
        accepted += 1;
        match catch_unwind(AssertUnwindSafe(|| codegen::compile(&program, &buffers))) {
            Ok(result) => compiled += u32::from(result.is_ok()),
            Err(_) => {
                panics += 1;
                if panics <= 10 {
                    let seed = seed.wrapping_add(round);
                    println!("code generator panicked: fuzz_test 1 {seed}");
                }
            }
        }
    }
    println!(
        "{rounds} damaged modules from {}: {accepted} translated, {compiled} compiled, {panics} code generator panics",
        modules.len()
    );
    std::process::exit(i32::from(panics != 0));
}
