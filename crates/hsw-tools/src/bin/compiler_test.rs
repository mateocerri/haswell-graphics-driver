//! Differential test: random programs must give the same results on the GPU as
//! in the IR interpreter.
//! usage: compiler_test [programs] [seed] [--wide] [--submit] [--spill]
//!
//! --spill leaves the values 3 registers, so most live in scratch memory.
//! Without --submit the programs are only compiled. Port of tests/compiler_test.c.

use hsw::gen75::codegen;
use hsw::gen75::compute::{self, Compute};
use hsw::ir::{self, Memory, Op};
use hsw_tools::cli::{atoi, strtoul};
use hsw_tools::random::{Rng, generate, test_buffers};

const GROUPS: u32 = 16;

fn is_nan(v: u32) -> bool {
    (v & 0x7F80_0000) == 0x7F80_0000 && (v & 0x007F_FFFF) != 0
}

fn main() {
    let mut programs: i32 = 100;
    let mut submit = false;
    let mut spill = false;
    let mut wide = false;
    let mut numbers = 0;
    let mut rng = Rng::new(1);
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--submit" => submit = true,
            "--spill" => spill = true,
            "--wide" => wide = true, // one SIMD16 workgroup
            _ => {
                if numbers == 0 {
                    programs = atoi(&arg);
                } else {
                    // spread, so neighbouring seeds differ
                    rng = Rng::from_seed(strtoul(&arg) as u32);
                }
                numbers += 1;
            }
        }
    }
    // --spill: the same limit as gen75_test_registers = 3
    let registers = spill.then_some(3);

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

    let mut input = [0u32; ir::INPUT_DWORDS as usize];
    for (i, word) in input.iter_mut().enumerate() {
        *word = (i as u32).wrapping_mul(0x9E37_79B9).wrapping_add(12345);
    }
    if let Some(c) = compute.as_mut() {
        c.write_input(&input);
    }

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
    let (mut reads, mut failed, mut ifs, mut elses, mut loops, mut breaks, mut nested) =
        (0i32, 0i32, 0i32, 0i32, 0i32, 0i32, 0i32);
    for _ in 0..programs {
        let seed = rng.state();
        let mut p = generate(&mut rng);
        if wide {
            p.local = [1000, 1, 1]; // partial last thread
        }
        let invocations: u32 = if wide {
            1000
        } else {
            GROUPS * compute::LOCAL_SIZE
        };
        let mut depth = 0;
        for i in &p.inst {
            // what got covered
            match i.op {
                Op::If | Op::Loop => {
                    nested += (depth > 0) as i32;
                    depth += 1;
                }
                Op::Endif | Op::Endloop => depth -= 1,
                _ => {}
            }
            reads += (i.op == Op::Load) as i32;
            ifs += (i.op == Op::If) as i32;
            elses += (i.op == Op::Else) as i32;
            loops += (i.op == Op::Loop) as i32;
            breaks += (i.op == Op::BreakIf) as i32;
        }
        // sharing repeated values must not change what a program computes
        let shared = p.without_repeats();
        for id in 0..invocations {
            let ids = [id, 0, 0, id % p.local(0), 0, 0, id / p.local(0), 0, 0];
            let mut copy = input;
            let mut result = |p| ir::eval_at(p, &ids, &mut Memory::new().with(0, &mut copy));
            if !p.has_writes() && result(&p) != result(&shared) {
                println!("seed {seed}: removing repeats changed id {id}");
                std::process::exit(1);
            }
        }
        // nor must dropping what nothing uses, in buffers or in the result
        let lean = p.without_dead();
        let mut kept = vec![0; ir::OUTPUT_DWORDS as usize];
        let mut dropped = kept.clone();
        for id in 0..invocations {
            let ids = [id, 0, 0, id % p.local(0), 0, 0, id / p.local(0), 0, 0];
            let run = |p, output: &mut [u32]| {
                let mut copy = input;
                let memory = Memory::new().with(0, &mut copy).with(1, output);
                let mut memory = memory;
                ir::eval_at(p, &ids, &mut memory)
            };
            let (want, got) = (run(&p, &mut kept), run(&lean, &mut dropped));
            if !p.has_writes() && want != got {
                println!("seed {seed}: removing dead code changed id {id}");
                std::process::exit(1);
            }
        }
        if kept != dropped {
            println!("seed {seed}: removing dead code changed what is written");
            std::process::exit(1);
        }
        let Some(c) = compute.as_mut() else {
            if codegen::compile_limited(&p, &offline, registers).is_err() {
                println!("seed {seed}: did not compile");
                std::process::exit(1);
            }
            continue;
        };

        c.fill_output(0);
        let buffers = test_buffers(Compute::INPUT, Compute::OUTPUT);
        let groups = [if wide { 1 } else { GROUPS }, 1, 1];
        if let Err(e) = c.run_limited(groups, &p, &buffers, registers) {
            // stop at the first GPU error
            eprintln!("{e}");
            std::process::exit(1);
        }
        let mut out = vec![0u32; invocations as usize];
        c.read_output(&mut out);

        let mut memory = Memory::new().with(0, &mut input);
        for id in 0..invocations {
            let ids = [id, 0, 0, id % p.local(0), 0, 0, id / p.local(0), 0, 0];
            let want = ir::eval_at(&p, &ids, &mut memory);
            let got = out[id as usize];
            if got != want && !(is_nan(got) && is_nan(want)) {
                if failed < 10 {
                    println!(
                        "seed {seed} ({} instructions): id {id} gave {got:08X}, expected {want:08X}",
                        p.inst.len()
                    );
                }
                failed += 1;
                break;
            }
        }
    }
    println!(
        "covered: {ifs} if, {elses} else, {loops} loops, {breaks} breaks, {nested} nested blocks, {reads} reads"
    );
    println!(
        "{programs} programs {}, {failed} failed",
        if submit {
            "run on the GPU"
        } else {
            "compiled only"
        }
    );
    std::process::exit((failed != 0) as i32);
}
