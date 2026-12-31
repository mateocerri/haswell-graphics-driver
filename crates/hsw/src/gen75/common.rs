//! Batch pieces shared by the 3D and compute paths.

/// Selects the 3D pipeline and does the register setup observed from Intel's
/// driver, then sets the state base addresses. `base` is the general state base.
pub fn preamble(p: &mut Vec<u32>, base: u32, surface: u32, dynamic: u32, instruction: u32) {
    let mut emit = |words: &[u32]| p.extend_from_slice(words);
    emit(&[0x69040000]); // PIPELINE_SELECT: 3D
    emit(&[0x7A000003, 0x01100002, 0, 0, 0]); // PIPE_CONTROL
    emit(&[0x11000001, 0x20C0, 0x004060C0]); // MI_LOAD_REGISTER_IMM
    emit(&[0x11000001, 0xB010, 0x01610000]); // L3 cache layout
    emit(&[0x11000001, 0xB020, 0x00080040]);
    emit(&[0x11000001, 0xB024, 0x00000000]);
    emit(&[0x11000001, 0x4040, 0x27FD007F]);
    emit(&[0x0C800000, 0x00280200]); // MI_URB_CLEAR
    emit(&[0x790A0001, 0x00540092, 0x00350092]);
    emit(&[0x680B0001]); // 3DSTATE_VF_STATISTICS
    emit(&[0x79000002, 0, 0x3FFF3FFF, 0]); // DRAWING_RECTANGLE
    emit(&[0x11000001, 0x2418, 1]);
    emit(&[0x11000001, 0x241C, 1]);
    emit(&[0x11000001, 0xE184, 0x02000200]);
    emit(&[0x7A000003, 0x01000C1C, 0, 0, 0]); // flush, invalidate
    emit(&[
        0x61010008, // STATE_BASE_ADDRESS
        base | 0x551,
        surface | 0x501,
        dynamic | 0x501,
        0x501,
        instruction | 0x501,
        0x80000001,
        0x80000001,
        0x00000001,
        0x80000001,
    ]);
}
