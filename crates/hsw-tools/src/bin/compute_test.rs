//! Run our compute kernel and check every value.
//! usage: compute_test [groups] [--submit]
//! Port of src/kmt/compute_test.c.

use hsw::gen75::compute::{Compute, LOCAL_SIZE, MAX_GROUPS};
use hsw::ir::{Op, Program};
use hsw_tools::cli::strtoul;
use hsw_tools::random::test_buffers;

fn main() {
    let mut groups: u32 = 128;
    let mut submit = false;
    for arg in std::env::args().skip(1) {
        if arg == "--submit" {
            submit = true;
        } else {
            groups = strtoul(&arg) as u32;
        }
    }
    if groups == 0 || groups > MAX_GROUPS {
        println!("groups must be 1..{MAX_GROUPS}");
        std::process::exit(1);
    }

    let mut compute = match Compute::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    if !submit {
        println!("dry run: nothing submitted");
        return;
    }

    // id * 3 + 7
    let mut p = Program::default();
    let id = p.emit(Op::Id, 0, 0, 0, 0);
    let two = p.emit(Op::Add, id, id, 0, 0);
    let three = p.emit(Op::Add, two, id, 0, 0);
    let seven = p.emit(Op::Const, 0, 0, 0, 7);
    p.emit(Op::Add, three, seven, 0, 0);
    let buffers = test_buffers(Compute::INPUT, Compute::OUTPUT);
    if let Err(e) = compute.run([groups, 1, 1], &p, &buffers) {
        eprintln!("{e}");
        std::process::exit(1);
    }

    let n = groups * LOCAL_SIZE;
    let total = MAX_GROUPS * LOCAL_SIZE;
    let mut out = vec![0u32; total as usize];
    compute.read_output(&mut out);
    let mut wrong = 0u32;
    for (i, &value) in out.iter().enumerate() {
        let i = i as u32;
        let want = if i < n {
            i.wrapping_mul(3).wrapping_add(7)
        } else {
            0
        };
        wrong += (value != want) as u32;
    }
    println!(
        "{groups} threads, {n} values, first {} {} {}, {wrong} wrong",
        out[0], out[1], out[2]
    );
    std::process::exit((wrong != 0) as i32);
}
