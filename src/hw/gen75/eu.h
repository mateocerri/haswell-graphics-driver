/* Gen7.5 execution unit instruction encoding: align1, direct addressing,
 * only what is used so far. Each instruction is 128 bits. */
#ifndef HSW_GEN75_EU_H
#define HSW_GEN75_EU_H

#include <stdint.h>

enum { EU_UD = 0, EU_D = 1, EU_F = 7 };                           /* operand types */
enum { EU_EQUAL = 1, EU_NOT_EQUAL = 2, EU_LESS = 5 };   /* comparisons */
#define EU_COND(c) ((uint32_t)(c) << 24)                /* sets flag f0.0 */
#define EU_PREDICATED (1u << 16)                        /* uses flag f0.0 */
enum { EU_SEL = 0x02, EU_CMP = 0x10, EU_MUL = 0x41 };
enum { EU_FRC = 0x43, EU_RNDD = 0x45, EU_RNDE = 0x46, EU_RNDZ = 0x47, EU_MATH = 0x38 };
/* functions of EU_MATH, held where comparisons hold their condition */
enum { EU_INV = 1, EU_LOG = 2, EU_EXP = 3, EU_SQRT = 4, EU_RSQ = 5, EU_SIN = 6, EU_COS = 7,
       EU_POW = 10, EU_QUOTIENT = 12, EU_REMAINDER = 13 };
#define EU_SECOND_HALF (1u << 12)                       /* a SIMD8 instruction for channels 8..15 */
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

/* op(width) g<dst>.<dst_dword><1> a [b]. flags: EU_ALL_CHANNELS, EU_COND(),
 * EU_PREDICATED. Both sources have the same type. */
static inline void eu_alu_typed(uint32_t o[4], unsigned op, unsigned width, uint32_t flags,
                                unsigned dst_type, unsigned src_type,
                                unsigned dst, unsigned dst_dword, eu_src a, eu_src b)
{
    o[0] = op | flags | (width << 21);
    o[1] = 1u | (dst_type << 2) | (a.file << 5) | (src_type << 7) | (b.file << 10)
         | (b.file ? src_type << 12 : 0) | ((dst_dword * 4) << 16) | (dst << 21) | (1u << 29);
    o[2] = a.file == 3 ? 0 : eu_region(a);
    o[3] = a.file == 3 ? a.imm : b.file == 3 ? b.imm : b.file ? eu_region(b) : 0;
}

/* The same with unsigned integer operands. */
static inline void eu_alu(uint32_t o[4], unsigned op, unsigned width, uint32_t flags,
                          unsigned dst, unsigned dst_dword, eu_src a, eu_src b)
{
    eu_alu_typed(o, op, width, flags, EU_UD, EU_UD, dst, dst_dword, a, b);
}

/* Float math takes b only for EU_POW; the integer divisions are SIMD8 only. */
static inline void eu_math(uint32_t o[4], unsigned function, unsigned width, uint32_t flags, unsigned type,
                           unsigned dst, eu_src a, eu_src b)
{
    eu_alu_typed(o, EU_MATH, width, flags | EU_COND(function), type, type, dst, 0, a, b);
    if (!b.file) {                      /* the unused source: null, same type and region */
        o[1] |= type << 12;
        o[3] = 0x008D0000;
    }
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

/* Untyped read of one dword per channel into dst, stateless, SIMD8. Payload:
 * header and byte offsets, in two registers from src. */
static inline void eu_stateless_read8(uint32_t o[4], unsigned dst, unsigned src)
{
    eu_message(o, 0x0C600031, src, 0x04186EFF);
    o[1] = 0x20000C21 | (dst << 21);
}

/* The SIMD16 forms. Addresses and data take two registers each. */
static inline void eu_stateless_write16(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x0C800031, src, 0x0A0A5EFF);
    o[1] = 0x20000D28;
}

static inline void eu_stateless_read16(uint32_t o[4], unsigned dst, unsigned src)
{
    eu_message(o, 0x0C800031, src, 0x06285EFF);
    o[1] = 0x20000D29 | (dst << 21);
}

/* Data port messages for one dword per channel, their fields as captured from
 * Intel's compiler. Buffers are stateless memory with a header, or shared memory
 * without one. */
enum { EU_BTI_SHARED = 0xFE, EU_BTI_STATELESS = 0xFF };
enum { EU_UNTYPED_READ = 1, EU_UNTYPED_ATOMIC = 2, EU_UNTYPED_WRITE = 9 };

/* mlen and rlen count registers. aop is the atomic operation. */
static inline uint32_t eu_untyped_descriptor(unsigned type, unsigned simd, unsigned bti, unsigned mlen,
                                             unsigned rlen, unsigned aop)
{
    uint32_t control = type == EU_UNTYPED_ATOMIC
        ? (simd == 8 ? 0x1000u : 0) | (rlen ? 0x2000u : 0) | aop << 8
        : (simd == 8 ? 0x2000u : 0x1000u) | 0xE00u;     /* red channel only */
    return mlen << 25 | rlen << 20 | (bti == EU_BTI_STATELESS ? 0x80000u : 0) | type << 14 | control | bti;
}

/* dst is 0 if nothing is returned. */
static inline void eu_data_port(uint32_t o[4], unsigned simd, unsigned dst, unsigned src, uint32_t descriptor)
{
    eu_message(o, simd == 16 ? 0x0C800031 : 0x0C600031, src, descriptor);
    o[1] = (simd == 16 ? 0x20000D28 : 0x20000C20) | (dst ? 1 | dst << 21 : 0);
}

/* The barrier message; src holds r0.2 masked to the barrier id. */
static inline void eu_barrier(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x03600231, src, 0x02008004);
    o[1] = 0x20000C3C;
}

/* Wait for the barrier's notification. */
static inline void eu_wait(uint32_t o[4])
{
    o[0] = 0x00000230;
    o[1] = 0x32000000;
    o[2] = 0x00001200;
    o[3] = 0;
}

static inline void eu_memory_fence(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x0A600231, src, 0x0209C000);
}

/* Scratch memory, one dword per channel, as captured from Intel's compiler. A
 * slot is one register per 8 channels and offset counts registers from the start
 * of the thread's scratch space. The write takes header (a copy of r0) and the
 * value in the registers after it, and obeys the channel mask. */
static inline void eu_scratch_write(uint32_t o[4], unsigned simd, unsigned header, unsigned offset)
{
    eu_message(o, simd == 16 ? 0x0A800031 : 0x0A600031, header,
               (simd == 16 ? 0x060F1000u : 0x040F0000u) | offset);
    if (simd == 16) o[1] = 0x20000D28;
}

static inline void eu_scratch_read(uint32_t o[4], unsigned simd, unsigned dst, unsigned offset)
{
    eu_message(o, simd == 16 ? 0x0A800231 : 0x0A600231, 0, (simd == 16 ? 0x022D1000u : 0x021D0000u) | offset);
    o[1] = (simd == 16 ? 0x20000D29 : 0x20000C21) | dst << 21;
}

/* mov sr0.1<UW> r0.1<UW>, as Intel's kernels start: tells the hardware which
 * slot of shared memory this thread's group has. Without it all groups use one. */
static inline void eu_load_shared_index(uint32_t o[4])
{
    o[0] = 0x00008201;
    o[1] = 0x2E040128;
    o[2] = 0x00000002;
    o[3] = 0;
}

/* End a compute thread. src holds a copy of r0 and must be g112 or higher. */
static inline void eu_thread_end(uint32_t o[4], unsigned src)
{
    eu_message(o, 0x07600031, src, 0x82000010);
}

/* Structured control flow, encoded as Intel's compiler emits it. Jump targets
 * are relative to the instruction itself, in 8-byte units: jip is where to
 * continue when no channel stays in this block, uip the end of the construct. */
static inline void eu_flow(uint32_t o[4], uint32_t dw0, uint32_t dw1, uint32_t dw2, int jip, int uip)
{
    o[0] = dw0;
    o[1] = dw1;
    o[2] = dw2;
    o[3] = ((uint32_t)jip & 0xFFFF) | ((uint32_t)uip << 16);
}

/* Makes a SIMD8 jump instruction act on 16 channels. */
static inline void eu_widen(uint32_t o[4]) { o[0] = (o[0] & ~(7u << 21)) | ((uint32_t)EU_SIMD16 << 21); }

static inline void eu_if(uint32_t o[4], int jip, int uip) { eu_flow(o, 0x00610022, 0, 0, jip, uip); }
static inline void eu_else(uint32_t o[4], int jip)        { eu_flow(o, 0x00600024, 0, 0, jip, 0); }
static inline void eu_endif(uint32_t o[4])                { eu_flow(o, 0x00600025, 0, 0, 2, 0); }
static inline void eu_while(uint32_t o[4], int jip)       { eu_flow(o, 0x00600027, 0, 0, jip, 0); }
static inline void eu_break(uint32_t o[4], int jip, int uip)
{
    eu_flow(o, 0x00610028, 0x00001C00, 0x00001400, jip, uip);
}

#endif
