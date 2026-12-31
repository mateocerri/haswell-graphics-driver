//! Measure the error of the hardware's approximate float functions against the
//! Rust (CRT) math library, and compare it with what Vulkan allows.
//! usage: math_test --submit
//! Port of tests/math_test.c. Without --submit it only prints the usage.

// The inputs are those of the recorded results, down to their rounded pi.
#![allow(clippy::approx_constant)]

use hsw::gen75::compute::Compute;
use hsw::ir::{Op, Program};
use hsw_tools::random::test_buffers;

const COUNT: usize = 16384;
const RAND_MAX: f32 = 32767.0;

/// The MSVC C runtime's rand(), so that the samples are the ones the C test drew.
struct CRand(u32);

impl CRand {
    fn srand(seed: u32) -> CRand {
        CRand(seed)
    }

    fn rand(&mut self) -> i32 {
        self.0 = self.0.wrapping_mul(214013).wrapping_add(2531011);
        ((self.0 >> 16) & 0x7fff) as i32
    }
}

fn as_float(u: u32) -> f32 {
    f32::from_bits(u)
}

fn as_bits(f: f32) -> u32 {
    f.to_bits()
}

/// 2^k as a double, for k in the normal range.
fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The exponent e with want = m * 2^e and 0.5 <= |m| < 1, as C's frexp gives.
fn frexp_exponent(want: f64) -> i32 {
    if want == 0.0 || !want.is_finite() {
        return 0;
    }
    let biased = ((want.to_bits() >> 52) & 0x7ff) as i32;
    if biased == 0 {
        // subnormal: scale into the normal range first
        let scaled = want * pow2(54);
        return frexp_exponent(scaled) - 54;
    }
    biased - 1022
}

/// units in the last place of the exact result
fn ulps(got: f32, want: f64) -> f64 {
    let e = frexp_exponent(want);
    (got as f64 - want).abs() / pow2((if e < -125 { -125 } else { e }) - 24)
}

fn exact(op: Op, a: f64, b: f64) -> f64 {
    match op {
        Op::Sqrt => a.sqrt(),
        Op::Rsq => 1.0 / a.sqrt(),
        Op::Inv => 1.0 / a,
        Op::Log2 => a.log2(),
        Op::Exp2 => a.exp2(),
        Op::Sin => a.sin(),
        Op::Cos => a.cos(),
        _ => a.powf(b),
    }
}

/// ldexpf: x * 2^n, exact for the exponents used here.
fn ldexpf(x: f32, n: i32) -> f32 {
    x * f32::from_bits(((n + 127) as u32) << 23)
}

/// Inputs: magnitudes spread over many exponents, within each function's domain.
fn sample(rand: &mut CRand, op: Op, which: bool) -> f32 {
    let unit = rand.rand() as f32 / RAND_MAX;
    match op {
        Op::Exp2 => unit * 60.0 - 30.0,
        Op::Sin | Op::Cos => (unit * 2.0 - 1.0) * 3.141_592_7_f32,
        Op::Pow => {
            if which {
                unit * 8.0 - 4.0
            } else {
                unit * 16.0 + 0.01
            }
        }
        Op::Inv => {
            let sign = if rand.rand() & 1 != 0 { -1.0f32 } else { 1.0 };
            sign * ldexpf(1.0 + unit, rand.rand() % 60 - 30)
        }
        _ => ldexpf(1.0 + unit, rand.rand() % 60 - 30),
    }
}

/// C printf's %.<precision>g, without padding.
fn format_g(value: f64, precision: usize) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.into();
    }
    if value == 0.0 {
        return "0".into();
    }
    let p = precision.max(1);
    let scientific = format!("{:.*e}", p - 1, value);
    let (mantissa, exponent) = scientific.split_once('e').expect("exponent");
    let exponent: i32 = exponent.parse().expect("exponent value");
    if exponent < -4 || exponent >= p as i32 {
        let mut m = mantissa.to_string();
        if m.contains('.') {
            m = m.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{m}e{sign}{:02}", exponent.abs())
    } else {
        let decimals = (p as i32 - 1 - exponent).max(0) as usize;
        let mut s = format!("{:.*}", decimals, value);
        if s.contains('.') {
            s = s.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        s
    }
}

struct Test {
    op: Op,
    name: &'static str,
    /// allowed: ULPs, or an absolute error for sin and cos (Vulkan appendix).
    /// Vulkan gives pow no number of its own; 64 is our own bound.
    allowed: f64,
    absolute: bool,
}

const TESTS: &[Test] = &[
    Test {
        op: Op::Inv,
        name: "1/x",
        allowed: 2.5,
        absolute: false,
    },
    Test {
        op: Op::Sqrt,
        name: "sqrt",
        allowed: 3.0,
        absolute: false,
    },
    Test {
        op: Op::Rsq,
        name: "inversesqrt",
        allowed: 2.0,
        absolute: false,
    },
    Test {
        op: Op::Log2,
        name: "log2",
        allowed: 3.0,
        absolute: false,
    },
    Test {
        op: Op::Exp2,
        name: "exp2",
        allowed: 3.0,
        absolute: false,
    },
    Test {
        op: Op::Sin,
        name: "sin",
        allowed: 1.0 / 2048.0,
        absolute: true,
    },
    Test {
        op: Op::Cos,
        name: "cos",
        allowed: 1.0 / 2048.0,
        absolute: true,
    },
    Test {
        op: Op::Pow,
        name: "pow",
        allowed: 64.0,
        absolute: false,
    },
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] != "--submit" {
        println!("usage: math_test.exe --submit");
        return;
    }
    let mut compute = match Compute::new() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    };
    let buffers = test_buffers(Compute::INPUT, Compute::OUTPUT);

    let mut failed = 0;
    for wide in [false, true] {
        for (t, test) in TESTS.iter().enumerate() {
            let op = test.op;
            let mut p = Program::default();
            if wide {
                p.local[0] = 1024;
            }
            // y[id] = op(x[2 id], x[2 id + 1])
            let id = p.emit(Op::Id, 0, 0, 0, 0);
            let two = p.emit(Op::Add, id, id, 0, 0);
            let one = p.emit(Op::Const, 0, 0, 0, 1);
            let a = p.emit(Op::Load, two, 0, 0, 0);
            let next = p.emit(Op::Add, two, one, 0, 0);
            let b = p.emit(Op::Load, next, 0, 0, 0);
            let r = p.emit(op, a, if op == Op::Pow { b } else { 0 }, 0, 0);
            p.emit(Op::Write, id, r, 0, 1);

            let mut rand = CRand::srand(1000 + t as u32);
            let mut worst = 0f64;
            let mut at = 0f32;
            let group: u32 = if wide { 1024 } else { 8 };
            let groups = [if wide { 1 } else { 128 / group }, 1, 1];
            // the input buffer holds 128 pairs, so only the first 128 ids are used
            for _batch in 0..COUNT / 128 {
                let mut x = [0f32; 128];
                let mut y = [0f32; 128];
                let mut input = [0u32; 256];
                for i in 0..128 {
                    x[i] = sample(&mut rand, op, false);
                    y[i] = sample(&mut rand, op, true);
                    input[2 * i] = as_bits(x[i]);
                    input[2 * i + 1] = as_bits(y[i]);
                }
                compute.write_input(&input);
                if let Err(e) = compute.run(groups, &p, &buffers) {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
                let mut out = [0u32; 128];
                compute.read_output(&mut out);
                for i in 0..128 {
                    let want = exact(op, x[i] as f64, y[i] as f64);
                    let got = as_float(out[i]);
                    let mut error = if test.absolute {
                        (got as f64 - want).abs()
                    } else {
                        ulps(got, want)
                    };
                    // Vulkan's limits that are not a fixed number, scaled to "allowed"
                    if op == Op::Log2 && x[i] >= 0.5 && x[i] <= 2.0 {
                        // absolute error below 2^-21
                        error = (got as f64 - want).abs() * 3.0 * pow2(21);
                    }
                    if op == Op::Exp2 {
                        // 3 + 2|x| ULP
                        error *= 3.0 / (3.0 + 2.0 * (x[i] as f64).abs());
                    }
                    if error.is_nan() || error > worst {
                        worst = if error.is_nan() { 1e30 } else { error };
                        at = x[i];
                    }
                }
            }
            let bad = worst > test.allowed;
            let width = if wide { 16 } else { 8 };
            println!(
                "SIMD{:<2} {:<12} worst {:<10} {} (allowed {}){}",
                width,
                test.name,
                format_g(worst, 3),
                if test.absolute { "absolute" } else { "ulp" },
                format_g(test.allowed, 3),
                if bad { "  EXCEEDED" } else { "" }
            );
            if bad {
                println!("       at x = {}", format_g(at as f64, 9));
            }
            failed += bad as i32;
        }
    }
    std::process::exit((failed != 0) as i32);
}
