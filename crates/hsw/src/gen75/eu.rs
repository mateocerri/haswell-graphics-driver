//! Gen7.5 execution unit instruction encoding: align1, direct addressing, only
//! what is used so far. Each instruction is 128 bits.
//!
//! Every encoding here was taken from a capture of Intel's compiler; the tests
//! at the bottom hold the captured words.

pub type Inst = [u32; 4];

/// Operand types.
pub const UD: u32 = 0;
pub const D: u32 = 1;
pub const F: u32 = 7;
/// Comparisons.
pub const EQUAL: u32 = 1;
pub const NOT_EQUAL: u32 = 2;
pub const LESS: u32 = 5;
/// Uses flag f0.0.
pub const PREDICATED: u32 = 1 << 16;
pub const MOV: u32 = 0x01;
pub const SEL: u32 = 0x02;
pub const AND: u32 = 0x05;
pub const OR: u32 = 0x06;
pub const XOR: u32 = 0x07;
pub const SHR: u32 = 0x08;
pub const SHL: u32 = 0x09;
pub const CMP: u32 = 0x10;
pub const MATH: u32 = 0x38;
/// Plane evaluation: interpolates one attribute component.
pub const PLN: u32 = 0x5A;
pub const ADD: u32 = 0x40;
pub const MUL: u32 = 0x41;
pub const FRC: u32 = 0x43;
pub const RNDD: u32 = 0x45;
pub const RNDE: u32 = 0x46;
pub const RNDZ: u32 = 0x47;
/// Functions of MATH, held where comparisons hold their condition.
pub mod math_function {
    pub const INV: u32 = 1;
    pub const LOG: u32 = 2;
    pub const EXP: u32 = 3;
    pub const SQRT: u32 = 4;
    pub const RSQ: u32 = 5;
    pub const SIN: u32 = 6;
    pub const COS: u32 = 7;
    pub const POW: u32 = 10;
    pub const QUOTIENT: u32 = 12;
    pub const REMAINDER: u32 = 13;
}
/// A SIMD8 instruction for channels 8..15.
pub const SECOND_HALF: u32 = 1 << 12;
/// log2 of the width.
pub const SIMD1: u32 = 0;
pub const SIMD8: u32 = 3;
pub const SIMD16: u32 = 4;
/// Ignore the dispatch mask.
pub const ALL_CHANNELS: u32 = 0x200;

/// Sets flag f0.0 from the comparison.
pub const fn cond(c: u32) -> u32 {
    c << 24
}

/// A source operand.
#[derive(Clone, Copy, PartialEq)]
pub enum Src {
    None,
    /// A register read `<8;8,1>`.
    Grf(u32),
    /// One dword of a register, read by every channel.
    Scalar(u32, u32),
    /// Read `<4;4,0>` from component c: channels 0-3 get dword c of the
    /// register and channels 4-7 dword 4 + c.
    Halves(u32, u32),
    Imm(u32),
}

impl Src {
    fn file(self) -> u32 {
        match self {
            Src::None => 0,
            Src::Grf(_) | Src::Scalar(..) | Src::Halves(..) => 1,
            Src::Imm(_) => 3,
        }
    }

    fn region(self) -> u32 {
        match self {
            Src::Grf(reg) => (reg << 5) | (4 << 21) | (3 << 18) | (1 << 16),
            Src::Scalar(reg, dword) => (dword * 4) | (reg << 5),
            Src::Halves(reg, c) => (c * 4) | (reg << 5) | (3 << 21) | (2 << 18),
            _ => 0,
        }
    }

    /// The register `n` further on.
    pub fn offset(self, n: u32) -> Src {
        match self {
            Src::Grf(reg) => Src::Grf(reg + n),
            other => other,
        }
    }
}

/// `op(width) g<dst>.<dst_dword><1> a [b]`. flags: `ALL_CHANNELS`, `cond()`,
/// `PREDICATED`. Both sources have the same type.
pub fn alu_typed(
    op: u32,
    width: u32,
    flags: u32,
    (dst_type, src_type): (u32, u32),
    (dst, dst_dword): (u32, u32),
    a: Src,
    b: Src,
) -> Inst {
    let b_type = if b.file() != 0 { src_type << 12 } else { 0 };
    [
        op | flags | (width << 21),
        1 | (dst_type << 2)
            | (a.file() << 5)
            | (src_type << 7)
            | (b.file() << 10)
            | b_type
            | ((dst_dword * 4) << 16)
            | (dst << 21)
            | (1 << 29),
        a.region(),
        match (a, b) {
            (Src::Imm(v), _) | (_, Src::Imm(v)) => v,
            _ => b.region(),
        },
    ]
}

/// The same with unsigned integer operands.
pub fn alu(op: u32, width: u32, flags: u32, dst: (u32, u32), a: Src, b: Src) -> Inst {
    alu_typed(op, width, flags, (UD, UD), dst, a, b)
}

/// Float math takes b only for POW; the integer divisions are SIMD8 only.
pub fn math(function: u32, width: u32, flags: u32, kind: u32, dst: u32, a: Src, b: Src) -> Inst {
    let mut o = alu_typed(
        MATH,
        width,
        flags | cond(function),
        (kind, kind),
        (dst, 0),
        a,
        b,
    );
    if b == Src::None {
        // the unused source: null, same type and region
        o[1] |= kind << 12;
        o[3] = 0x008D_0000;
    }
    o
}

/// A send: only the source register varies.
fn message(dw0: u32, src: u32, descriptor: u32) -> Inst {
    [dw0, 0x2000_0C20, 0x008D_0000 | (src << 5), descriptor]
}

/// Render target write, SIMD8, binding table entry 1, from g124..g127; ends the
/// thread.
pub fn rt_write8_eot() -> Inst {
    message(0x0560_0032, 124, 0x8803_1401)
}

/// `mov(1) f0.0<1>uw g1.7<0;1,0>uw`: the flag becomes the mask of the pixels
/// the thread was started for.
pub fn load_pixel_mask() -> Inst {
    [0x0000_0201, 0x2600_0128, 0x0000_003C, 0]
}

/// How much `src` changes to the right within each 2x2 block of pixels, which
/// channels 0 to 3 and 4 to 7 hold row by row:
/// `add(8) g<dst> g<src>.1<2;2,0>f -g<src><2;2,0>f`.
pub fn ddx(dst: u32, src: u32) -> Inst {
    [
        0x0060_0040,
        0x2000_77BD | (dst << 21),
        0x0044_0004 | (src << 5),
        0x0044_4000 | (src << 5),
    ]
}

/// And downwards, in align16: `add(8) g<dst> g<src>.zwzw -g<src>.xyxy`.
pub fn ddy(dst: u32, src: u32) -> Inst {
    [
        0x0060_0140,
        0x200F_77BD | (dst << 21),
        0x006E_000E | (src << 5),
        0x0064_4004 | (src << 5),
    ]
}

/// Puts the pixel mask in the flag back where a render target write's header
/// has it: the low word of its second register's dword 7. Such a write follows
/// the header, not a predicate.
pub fn store_pixel_mask(header: u32) -> Inst {
    // load_pixel_mask() the other way round
    let dst = 0x2000_0109 | ((header + 1) << 21) | (28 << 16);
    [0x0000_0201, dst, 0x0000_0600, 0]
}

/// The binding table entries of render targets: target 0's, and the first of
/// those of the others, after the textures'.
pub const RT_ENTRY: u32 = 1;
pub const MORE_RT_ENTRIES: u32 = 2 + crate::ir::MAX_TEXTURES as u32;

/// A render target write, SIMD8, to the binding table entry, from g`src` on.
/// Without a header: four registers of colour, and target 0. With one: the
/// header's two, the alpha of target 0, then the colour, and the target's number
/// in the header. The `last` one of a thread's writes ends it.
pub fn rt_write8(src: u32, entry: u32, header: bool, last: bool) -> Inst {
    let shape = if header { 0x0E0B_0400 } else { 0x0803_0400 };
    let end = if last { 0x8000_1000 } else { 0 };
    message(0x0560_0032, src, shape | end | entry)
}

/// The vertex shader's last instruction: writes the vertex entries from the
/// header at `src` and the `registers - 1` registers after it, for two vertices,
/// and ends the thread.
pub fn urb_write_eot(src: u32, registers: u32) -> Inst {
    message(0x0660_0031, src, 0x8008_4000 | (registers << 25))
}

/// `pln(8) g<dst> g<plane>.<dword> g<barycentric>`: an attribute component at
/// each pixel. Intel's kernels hold this compacted; this is the full form of the
/// same two-source layout.
pub fn pln(dst: u32, plane: u32, dword: u32, barycentric: u32) -> Inst {
    alu_typed(
        PLN,
        SIMD8,
        0,
        (F, F),
        (dst, 0),
        Src::Scalar(plane, dword),
        Src::Grf(barycentric),
    )
}

/// `sample(8)` of a 2D texture into the four registers from `dst`: the message
/// is a header at `src`, then u and v. `entry` is the surface in the binding
/// table; the sampler is the first one the header points at.
pub fn sample8_2d(dst: u32, src: u32, entry: u32) -> Inst {
    [
        0x0260_0031,
        0x2000_0C21 | (dst << 21),
        0x008D_0000 | (src << 5),
        0x064A_0000 | entry,
    ]
}

/// As `sample8_2d`, with a level-of-detail bias: the registers from `src` are
/// the header, the bias, u and v.
pub fn sample_bias8_2d(dst: u32, src: u32, entry: u32) -> Inst {
    let mut o = sample8_2d(dst, src, entry);
    // one register more, and message type 1
    o[3] = 0x084A_1000 | entry;
    o
}

/// Untyped write of one dword per channel, stateless. Payload: header, byte
/// offsets, data, in registers from `src`.
pub fn stateless_write(simd: u32, src: u32) -> Inst {
    if simd == 16 {
        let mut o = message(0x0C80_0031, src, 0x0A0A_5EFF);
        o[1] = 0x2000_0D28;
        o
    } else {
        message(0x0C60_0031, src, 0x060A_6EFF)
    }
}

/// Untyped read of one dword per channel into `dst`, stateless. Payload: header
/// and byte offsets, in registers from `src`.
pub fn stateless_read(simd: u32, dst: u32, src: u32) -> Inst {
    let (dw0, dw1, descriptor) = if simd == 16 {
        (0x0C80_0031, 0x2000_0D29, 0x0628_5EFF)
    } else {
        (0x0C60_0031, 0x2000_0C21, 0x0418_6EFF)
    };
    let mut o = message(dw0, src, descriptor);
    o[1] = dw1 | (dst << 21);
    o
}

/// Binding table indices of the data port messages.
pub const BTI_SHARED: u32 = 0xFE;
pub const BTI_STATELESS: u32 = 0xFF;
/// Data port message types.
pub const UNTYPED_READ: u32 = 1;
pub const UNTYPED_ATOMIC: u32 = 2;
pub const UNTYPED_WRITE: u32 = 9;

/// A data port descriptor moving the first `channels` of four dwords at each
/// address, not one: bits 8 to 11 leave channels out.
pub fn with_channels(descriptor: u32, channels: u32) -> u32 {
    (descriptor & !0xF00) | (((0xF << channels) & 0xF) << 8)
}

/// Descriptor of a data port message for one dword per channel. `mlen` and
/// `rlen` count registers; `aop` is the atomic operation.
pub fn untyped_descriptor(kind: u32, simd: u32, bti: u32, mlen: u32, rlen: u32, aop: u32) -> u32 {
    let control = if kind == UNTYPED_ATOMIC {
        (if simd == 8 { 0x1000 } else { 0 }) | (if rlen != 0 { 0x2000 } else { 0 }) | aop << 8
    } else {
        // red channel only
        (if simd == 8 { 0x2000 } else { 0x1000 }) | 0xE00
    };
    let header = if bti == BTI_STATELESS { 0x80000 } else { 0 };
    mlen << 25 | rlen << 20 | header | kind << 14 | control | bti
}

/// `dst` is 0 if nothing is returned.
pub fn data_port(simd: u32, dst: u32, src: u32, descriptor: u32) -> Inst {
    let dw0 = if simd == 16 { 0x0C80_0031 } else { 0x0C60_0031 };
    let mut o = message(dw0, src, descriptor);
    o[1] = if simd == 16 { 0x2000_0D28 } else { 0x2000_0C20 };
    if dst != 0 {
        o[1] |= 1 | dst << 21;
    }
    o
}

/// The barrier message; `src` holds r0.2 masked to the barrier id.
pub fn barrier(src: u32) -> Inst {
    let mut o = message(0x0360_0231, src, 0x0200_8004);
    o[1] = 0x2000_0C3C;
    o
}

/// Wait for the barrier's notification.
pub fn wait() -> Inst {
    [0x0000_0230, 0x3200_0000, 0x0000_1200, 0]
}

pub fn memory_fence(src: u32) -> Inst {
    message(0x0A60_0231, src, 0x0209_C000)
}

/// Scratch memory, one dword per channel. A slot is one register per 8 channels
/// and `offset` counts registers from the start of the thread's scratch space.
/// The write takes `header` (a copy of r0) and the value in the registers after
/// it, and obeys the channel mask.
pub fn scratch_write(simd: u32, header: u32, offset: u32) -> Inst {
    if simd == 16 {
        let mut o = message(0x0A80_0031, header, 0x060F_1000 | offset);
        o[1] = 0x2000_0D28;
        o
    } else {
        message(0x0A60_0031, header, 0x040F_0000 | offset)
    }
}

pub fn scratch_read(simd: u32, dst: u32, offset: u32) -> Inst {
    let (dw0, dw1, descriptor) = if simd == 16 {
        (0x0A80_0231, 0x2000_0D29, 0x022D_1000)
    } else {
        (0x0A60_0231, 0x2000_0C21, 0x021D_0000)
    };
    let mut o = message(dw0, 0, descriptor | offset);
    o[1] = dw1 | dst << 21;
    o
}

/// `mov sr0.1<UW> r0.1<UW>`, as Intel's kernels start: tells the hardware which
/// slot of shared memory this thread's group has. Without it all groups use one.
pub fn load_shared_index() -> Inst {
    [0x0000_8201, 0x2E04_0128, 0x0000_0002, 0]
}

/// End a compute thread. `src` holds a copy of r0 and must be g112 or higher.
pub fn thread_end(src: u32) -> Inst {
    message(0x0760_0031, src, 0x8200_0010)
}

/// Structured control flow. Jump targets are relative to the instruction
/// itself, in 8-byte units: `jip` is where to continue when no channel stays in
/// this block, `uip` the end of the construct.
fn flow(dw0: u32, dw1: u32, dw2: u32, jip: i32, uip: i32) -> Inst {
    [dw0, dw1, dw2, (jip as u32 & 0xFFFF) | ((uip as u32) << 16)]
}

pub fn if_(jip: i32, uip: i32) -> Inst {
    flow(0x0061_0022, 0, 0, jip, uip)
}
pub fn else_(jip: i32) -> Inst {
    flow(0x0060_0024, 0, 0, jip, 0)
}
pub fn endif() -> Inst {
    flow(0x0060_0025, 0, 0, 2, 0)
}
pub fn while_(jip: i32) -> Inst {
    flow(0x0060_0027, 0, 0, jip, 0)
}
pub fn break_(jip: i32, uip: i32) -> Inst {
    flow(0x0061_0028, 0x1C00, 0x1400, jip, uip)
}

/// Makes a SIMD8 jump instruction act on 16 channels.
pub fn widen(o: &mut Inst) {
    o[0] = (o[0] & !(7 << 21)) | (SIMD16 << 21);
}

#[cfg(test)]
mod tests {
    //! The encoder must reproduce instructions Intel's compiler emitted on real
    //! hardware.
    use super::*;

    #[test]
    fn captured_encodings() {
        // the sample in Intel's textured pixel kernel, and the header dword it
        // clears
        assert_eq!(
            sample8_2d(13, 10, 4),
            [0x02600031, 0x21A00C21, 0x008D0140, 0x064A0004]
        );
        assert_eq!(
            sample_bias8_2d(14, 10, 4),
            [0x02600031, 0x21C00C21, 0x008D0140, 0x084A1004]
        );
        assert_eq!(
            alu_typed(
                MOV,
                SIMD1,
                ALL_CHANNELS,
                (D, D),
                (10, 2),
                Src::Imm(0),
                Src::None
            ),
            [0x00000201, 0x214800E5, 0x00000000, 0x00000000]
        );
        // the vertex kernel Intel emitted for a pass-through shader
        assert_eq!(
            alu(
                OR,
                SIMD1,
                ALL_CHANNELS,
                (122, 5),
                Src::Scalar(122, 5),
                Src::Imm(0xFF00)
            ),
            [0x00000206, 0x2F540C21, 0x00000F54, 0x0000FF00]
        );
        assert_eq!(
            urb_write_eot(122, 6),
            [0x06600031, 0x20000C20, 0x008D0F40, 0x8C084000]
        );
        assert_eq!(
            alu(
                AND,
                SIMD8,
                ALL_CHANNELS,
                (10, 0),
                Src::Scalar(1, 0),
                Src::Imm(0xFFFF_FC00)
            ),
            [0x00600205, 0x21400C21, 0x00000020, 0xFFFFFC00]
        );
        assert_eq!(
            stateless_write(8, 4),
            [0x0C600031, 0x20000C20, 0x008D0080, 0x060A6EFF]
        );
        assert_eq!(
            stateless_read(8, 7, 4),
            [0x0C600031, 0x20E00C21, 0x008D0080, 0x04186EFF]
        );
        assert_eq!(
            stateless_write(16, 9),
            [0x0C800031, 0x20000D28, 0x008D0120, 0x0A0A5EFF]
        );
    }

    #[test]
    fn data_port_messages() {
        let port = |simd, dst, src, kind, bti, mlen, rlen, aop| {
            data_port(
                simd,
                dst,
                src,
                untyped_descriptor(kind, simd, bti, mlen, rlen, aop),
            )
        };
        assert_eq!(
            port(16, 0, 9, UNTYPED_WRITE, BTI_STATELESS, 5, 0, 0),
            [0x0C800031, 0x20000D28, 0x008D0120, 0x0A0A5EFF]
        );
        assert_eq!(
            port(8, 7, 4, UNTYPED_READ, BTI_STATELESS, 2, 1, 0),
            [0x0C600031, 0x20E00C21, 0x008D0080, 0x04186EFF]
        );
        assert_eq!(
            port(16, 0, 7, UNTYPED_WRITE, BTI_SHARED, 4, 0, 0),
            [0x0C800031, 0x20000D28, 0x008D00E0, 0x08025EFE]
        );
        assert_eq!(
            port(16, 23, 19, UNTYPED_READ, BTI_SHARED, 2, 2, 0),
            [0x0C800031, 0x22E00D29, 0x008D0260, 0x04205EFE]
        );
        assert_eq!(
            port(8, 53, 44, UNTYPED_READ, BTI_SHARED, 1, 1, 0),
            [0x0C600031, 0x26A00C21, 0x008D0580, 0x02106EFE]
        );
        assert_eq!(
            port(16, 0, 33, UNTYPED_ATOMIC, BTI_STATELESS, 5, 0, 7),
            [0x0C800031, 0x20000D28, 0x008D0420, 0x0A0887FF]
        );
        assert_eq!(
            untyped_descriptor(UNTYPED_ATOMIC, 8, BTI_SHARED, 2, 0, 7),
            0x040097FE
        );
    }

    #[test]
    fn threads_and_memory() {
        assert_eq!(
            barrier(39),
            [0x03600231, 0x20000C3C, 0x008D04E0, 0x02008004]
        );
        assert_eq!(wait(), [0x00000230, 0x32000000, 0x00001200, 0]);
        assert_eq!(
            memory_fence(39),
            [0x0A600231, 0x20000C20, 0x008D04E0, 0x0209C000]
        );
        assert_eq!(
            scratch_write(8, 61, 0x7E),
            [0x0A600031, 0x20000C20, 0x008D07A0, 0x040F007E]
        );
        assert_eq!(
            scratch_read(8, 1, 0x82),
            [0x0A600231, 0x20200C21, 0x008D0000, 0x021D0082]
        );
        assert_eq!(load_shared_index(), [0x00008201, 0x2E040128, 0x00000002, 0]);
        assert_eq!(
            thread_end(127),
            [0x07600031, 0x20000C20, 0x008D0FE0, 0x82000010]
        );
        assert_eq!(
            rt_write8_eot(),
            [0x05600032, 0x20000C20, 0x008D0F80, 0x88031401]
        );
        // from `capture.exe drawfour`
        let captured =
            |src: u32, descriptor: u32| [0x05600032, 0x20000C20, 0x008D0000 | src << 5, descriptor];
        assert_eq!(rt_write8(120, 4, false, false), captured(120, 0x08030404));
        assert_eq!(rt_write8(121, 6, true, false), captured(121, 0x0E0B0406));
        assert_eq!(rt_write8(121, 7, true, true), captured(121, 0x8E0B1407));
        assert_eq!(rt_write8(124, 1, false, true), rt_write8_eot());
        // from `capture.exe drawderiv`
        assert_eq!(
            ddx(126, 5),
            [0x00600040, 0x2FC077BD, 0x004400A4, 0x004440A0]
        );
        assert_eq!(
            ddy(127, 6),
            [0x00600140, 0x2FEF77BD, 0x006E00CE, 0x006440C4]
        );
        // from `capture.exe drawkill`
        assert_eq!(load_pixel_mask(), [0x00000201, 0x26000128, 0x0000003C, 0]);
        assert_eq!(
            alu_typed(
                CMP,
                SIMD8,
                PREDICATED | cond(4), // greater or equal
                (F, F),
                (8, 0),
                Src::Grf(124),
                Src::Imm(0.5f32.to_bits()),
            ),
            [0x04610010, 0x21007FBD, 0x008D0F80, 0x3F000000]
        );
        assert_eq!(rt_write8_eot()[0] | PREDICATED, 0x05610032);
    }

    #[test]
    fn control_flow() {
        assert_eq!(if_(16, 17), [0x00610022, 0, 0, 0x00110010]);
        assert_eq!(else_(3), [0x00600024, 0, 0, 0x00000003]);
        assert_eq!(endif(), [0x00600025, 0, 0, 0x00000002]);
        assert_eq!(
            break_(7, 7),
            [0x00610028, 0x00001C00, 0x00001400, 0x00070007]
        );
        assert_eq!(while_(-9), [0x00600027, 0, 0, 0x0000FFF7]);
    }
}
