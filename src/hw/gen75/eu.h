/* Gen7.5 execution unit instruction encoding: align1, direct addressing, UD
 * operands, only what is used so far. Each instruction is 128 bits. */
#ifndef HSW_GEN75_EU_H
#define HSW_GEN75_EU_H

#include <stdint.h>

enum { EU_MOV = 0x01, EU_AND = 0x05, EU_OR = 0x06, EU_XOR = 0x07, EU_SHR = 0x08, EU_SHL = 0x09, EU_ADD = 0x40 };
enum { EU_SIMD1 = 0, EU_SIMD8 = 3, EU_SIMD16 = 4 };     /* log2 of the width */
#define EU_ALL_CHANNELS 0x200u                          /* ignore the dispatch mask */

typedef struct {
    unsigned file;          /* 0 none, 1 register, 3 immediate */
    unsigned reg, byte;     /* register and byte offset in it */
    unsigned scalar;        /* <0;1,0> instead of <8;8,1> */
    uint32_t imm;
} eu_src;

static inline eu_src eu_grf(unsigned reg)                   { eu_src s = { 1, reg, 0, 0, 0 }; return s; }
static inline eu_src eu_scalar(unsigned reg, unsigned dword) { eu_src s = { 1, reg, dword * 4, 1, 0 }; return s; }
static inline eu_src eu_imm(uint32_t v)                     { eu_src s = { 3, 0, 0, 0, v }; return s; }
static inline eu_src eu_none(void)                          { eu_src s = { 0, 0, 0, 0, 0 }; return s; }

static inline uint32_t eu_region(eu_src s)
{
    return s.byte | (s.reg << 5) | (s.scalar ? 0 : (4u << 21) | (3u << 18) | (1u << 16));
}

/* op(width) g<dst>.<dst_dword><1> a [b]. flags: 0 or EU_ALL_CHANNELS. */
static inline void eu_alu(uint32_t o[4], unsigned op, unsigned width, unsigned flags,
                          unsigned dst, unsigned dst_dword, eu_src a, eu_src b)
{
    o[0] = op | flags | (width << 21);
    o[1] = 1u | (a.file << 5) | (b.file << 10) | ((dst_dword * 4) << 16) | (dst << 21) | (1u << 29);
    o[2] = a.file == 3 ? 0 : eu_region(a);
    o[3] = a.file == 3 ? a.imm : b.file == 3 ? b.imm : b.file ? eu_region(b) : 0;
}

/* The message instructions below are copied from what Intel's compiler emits;
 * only the source register is filled in. */
static inline void eu_message(uint32_t o[4], uint32_t dw0, unsigned src, uint32_t descriptor)
{
    o[0] = dw0;
    o[1] = 0x20000C20;
    o[2] = 0x008D0000 | (src << 5);
    o[3] = descriptor;
}

/* Render target write, SIMD8, binding table entry 1, from g124..g127; ends the
 * thread. */
static inline void eu_rt_write8_eot(uint32_t o[4])
{
    eu_message(o, 0x05600032, 124, 0x88031401);
}

/* Untyped write of one dword per channel, stateless, SIMD8. Payload: header,
 * byte offsets, data, in three registers from src. */
static inline void eu_stateless_write8(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x0C600031, src, 0x060A6EFF);
}

/* End a compute thread. src holds a copy of r0 and must be g112 or higher. */
static inline void eu_thread_end(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x07600031, src, 0x82000010);
}

#endif
