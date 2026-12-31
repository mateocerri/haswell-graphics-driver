/* Batch pieces shared by the 3D and compute paths. */
#ifndef HSW_GEN75_COMMON_H
#define HSW_GEN75_COMMON_H

#include <string.h>
#include <windows.h>

#define EMIT(...) do { const UINT32 c_[] = { __VA_ARGS__ }; \
                       memcpy(p, c_, sizeof c_); p += sizeof c_ / 4; } while (0)

/* Selects the 3D pipeline and does the register setup observed from Intel's
 * driver, then sets the state base addresses. base is the general state base. */
static inline UINT32 *gen75_preamble(UINT32 *p, UINT32 base, UINT32 surface, UINT32 dynamic,
                                     UINT32 instruction)
{
    EMIT(0x69040000);                                        /* PIPELINE_SELECT: 3D */
    EMIT(0x7A000003, 0x01100002, 0, 0, 0);                   /* PIPE_CONTROL */
    EMIT(0x11000001, 0x20C0, 0x004060C0);                    /* MI_LOAD_REGISTER_IMM */
    EMIT(0x11000001, 0xB010, 0x01610000);                    /* L3 cache layout */
    EMIT(0x11000001, 0xB020, 0x00080040);
    EMIT(0x11000001, 0xB024, 0x00000000);
    EMIT(0x11000001, 0x4040, 0x27FD007F);
    EMIT(0x0C800000, 0x00280200);                            /* MI_URB_CLEAR */
    EMIT(0x790A0001, 0x00540092, 0x00350092);
    EMIT(0x680B0001);                                        /* 3DSTATE_VF_STATISTICS */
    EMIT(0x79000002, 0, 0x3FFF3FFF, 0);                      /* DRAWING_RECTANGLE */
    EMIT(0x11000001, 0x2418, 1);
    EMIT(0x11000001, 0x241C, 1);
    EMIT(0x11000001, 0xE184, 0x02000200);
    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);                   /* flush, invalidate */
    EMIT(0x61010008,                                         /* STATE_BASE_ADDRESS */
         base | 0x551, surface | 0x501, dynamic | 0x501, 0x501, instruction | 0x501,
         0x80000001, 0x80000001, 0x00000001, 0x80000001);
    return p;
}

#endif
