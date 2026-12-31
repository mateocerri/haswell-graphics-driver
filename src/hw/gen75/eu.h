/* Gen7.5 execution unit instruction encoding: only what is used so far.
 * Each instruction is 128 bits. */
#ifndef HSW_GEN75_EU_H
#define HSW_GEN75_EU_H

#include <stdint.h>

/* mov(8) g<reg><1>UD imm */
static inline void eu_mov8_imm_ud(uint32_t out[4], unsigned reg, uint32_t imm)
{
    out[0] = 0x01u | (3u << 21);                 /* mov, SIMD8 */
    out[1] = 1u                                  /* dst file: GRF, type UD */
           | (3u << 5)                           /* src0 file: immediate, type UD */
           | (reg << 21)                         /* dst register */
           | (1u << 29);                         /* dst horizontal stride 1 */
    out[2] = 0;
    out[3] = imm;
}

/* sendc(8) to the render cache: SIMD8 single-source write to render target
 * binding table entry 1, from g124..g127, ending the thread. Copied from the
 * instruction Intel's compiler emits for this message. */
static inline void eu_rt_write8_eot(uint32_t out[4])
{
    out[0] = 0x05600032;
    out[1] = 0x20000C20;
    out[2] = 0x008D0F80;
    out[3] = 0x88031401;
}

#endif
