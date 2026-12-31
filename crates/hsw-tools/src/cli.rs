//! Argument parsing with the same results as the C library, so that the command
//! lines of the tests keep working.

/// `atoi`: leading blanks, an optional sign, then decimal digits.
pub fn atoi(s: &str) -> i32 {
    let t = s.trim_start();
    let (negative, digits) = match t.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, t.strip_prefix('+').unwrap_or(t)),
    };
    let mut n: i32 = 0;
    for c in digits.chars().take_while(|c| c.is_ascii_digit()) {
        n = n.wrapping_mul(10).wrapping_add(c as i32 - '0' as i32);
    }
    if negative { n.wrapping_neg() } else { n }
}

/// `strtoul` with base 0: a `0x` prefix is hex, a leading `0` is octal.
pub fn strtoul(s: &str) -> u64 {
    let t = s.trim_start();
    let (radix, digits) = if let Some(rest) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X"))
    {
        (16, rest)
    } else if let Some(rest) = t.strip_prefix('0') {
        (8, rest)
    } else {
        (10, t)
    };
    let mut n: u64 = 0;
    for c in digits.chars() {
        match c.to_digit(radix) {
            Some(d) => n = n.wrapping_mul(radix as u64).wrapping_add(d as u64),
            None => break,
        }
    }
    n
}
