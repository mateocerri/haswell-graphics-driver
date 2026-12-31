/* The shader intermediate representation, shared by future front ends and the
 * hardware backend.
 *
 * 32-bit values, named by the index of the instruction that defines them.
 * Values are raw bits; the operation decides how to read them. Control flow is
 * structured: IF/ELSE/ENDIF and LOOP/BREAK_IF/ENDLOOP. A value is visible only
 * inside the block that defines it, so whatever must survive a block goes
 * through a variable (VAR, STORE). */
#ifndef HSW_IR_H
#define HSW_IR_H

#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>

#define IR_MAX 4096
#define IR_LOOP_LIMIT 100000    /* interpreter only */
/* Buffers are addressed by dword. An index outside one is wrapped if its length
 * is a power of two and otherwise clamped to the last element. */
#define IR_BUFFERS       66
#define IR_PUSH_BUFFER   64     /* push constants; 0..63 are descriptor bindings */
#define IR_SHARED_BUFFER 65     /* the workgroup's shared memory */
#define IR_MAX_SHARED    16384  /* dwords */
/* the sizes of buffers 0 and 1 in the one-input, one-output tests */
#define IR_INPUT_DWORDS  256
#define IR_OUTPUT_DWORDS 65536

typedef struct { uint32_t *data[IR_BUFFERS]; uint32_t dwords[IR_BUFFERS]; } ir_memory;

typedef enum {
    IR_ID,          /* component imm % 3 of the global (imm < 3), local (< 6) or
                     * workgroup (< 9) id */
    IR_CONST,       /* imm */
    IR_ADD, IR_AND, IR_OR, IR_XOR,
    IR_SHL, IR_SHR, /* shift by the low 5 bits of b; SHR is logical */
    IR_MUL,         /* low 32 bits */
    IR_ULT, IR_IEQ, /* unsigned a < b, a == b: all ones or zero */
    IR_SELECT,      /* c != 0 ? a : b */
    IR_FADD, IR_FMUL,
    IR_U2F,         /* unsigned integer a to float */
    IR_I2F,         /* signed integer a to float */
    IR_F2U, IR_F2I, /* float a to integer: towards zero, saturating, NaN gives 0 */
    IR_FLT, IR_FEQ, /* float a < b, a == b: all ones or zero; false with a NaN */
    IR_UDIV, IR_UREM, /* unsigned; dividing by zero gives an unspecified value */
    IR_FLOOR, IR_TRUNC, IR_ROUND, IR_FRACT,  /* float; ROUND goes to even */
    IR_SQRT, IR_RSQ, IR_INV, IR_LOG2, IR_EXP2, IR_SIN, IR_COS, IR_POW,  /* float, approximate */
    IR_ATOMIC,      /* atomically combine element a with b; the value is the old
                     * element. imm: buffer | IR_AOP_* << 8 */
    IR_CMPXCHG,     /* if element a equals c, replace it with b; value and imm as above */
    IR_LOAD,        /* buffer imm, element a */
    IR_VAR,         /* a variable, initialised with a */
    IR_STORE,       /* variable a = b; no value */
    IR_IF,          /* a != 0; no value, like all that follow */
    IR_ELSE, IR_ENDIF,
    IR_LOOP,
    IR_BREAK_IF,    /* leave the innermost loop if a != 0 */
    IR_ENDLOOP,
    IR_WRITE,       /* buffer imm, element a = b; no value */
    IR_BARRIER,     /* wait for the whole workgroup */
    IR_FENCE        /* make this thread's buffer writes visible to others */
} ir_op;

/* operations of IR_ATOMIC, numbered as the hardware does */
enum { IR_AOP_AND = 1, IR_AOP_OR = 2, IR_AOP_XOR = 3, IR_AOP_XCHG = 4, IR_AOP_ADD = 7, IR_AOP_SMAX = 10,
       IR_AOP_SMIN = 11, IR_AOP_UMAX = 12, IR_AOP_UMIN = 13, IR_AOP_CMPXCHG = 14 };

typedef struct { ir_op op; int a, b, c; uint32_t imm; } ir_inst;

/* A program without WRITE stores its last instruction, which must then be a
 * value, at element invocation id of buffer 1. */
/* local is the workgroup size; all zero means 8x1x1. shared is the size of the
 * shared memory in dwords, a power of two or 0. */
typedef struct { ir_inst inst[IR_MAX]; int count; uint32_t local[3], shared; } ir_program;

#define IR_MAX_LOCAL 1024       /* invocations in a workgroup */

static inline uint32_t ir_local(const ir_program *p, int axis)
{
    return p->local[axis] ? p->local[axis] : axis ? 1 : 8;
}

static inline int ir_has_value(ir_op op) { return op <= IR_VAR; }

static inline int ir_operands(ir_op op)
{
    switch (op) {
    case IR_ID: case IR_CONST: case IR_ELSE: case IR_ENDIF: case IR_LOOP: case IR_ENDLOOP: return 0;
    case IR_FLOOR: case IR_TRUNC: case IR_ROUND: case IR_FRACT: case IR_SQRT: case IR_RSQ:
    case IR_INV: case IR_LOG2: case IR_EXP2: case IR_SIN: case IR_COS:
    case IR_U2F: case IR_I2F: case IR_F2U: case IR_F2I: case IR_LOAD: case IR_VAR: case IR_IF: case IR_BREAK_IF: return 1;
    case IR_SELECT: case IR_CMPXCHG: return 3;
    case IR_BARRIER: case IR_FENCE: return 0;
    default: return 2;
    }
}

static inline int ir_has_writes(const ir_program *p)
{
    for (int n = 0; n < p->count; n++)
        if (p->inst[n].op == IR_WRITE || p->inst[n].op == IR_ATOMIC || p->inst[n].op == IR_CMPXCHG) return 1;
    return 0;
}

static inline int ir_emit3(ir_program *p, ir_op op, int a, int b, int c, uint32_t imm)
{
    ir_inst i = { op, a, b, c, imm };
    if (p->count >= IR_MAX) return -1;
    p->inst[p->count] = i;
    return p->count++;
}

static inline int ir_emit(ir_program *p, ir_op op, int a, int b, uint32_t imm)
{
    return ir_emit3(p, op, a, b, 0, imm);
}

/* Float arithmetic as the hardware is set up: denormals are flushed to zero. */
static inline float ir_to_float(uint32_t bits)
{
    float f;
    if (!(bits & 0x7F800000u)) bits &= 0x80000000u;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint32_t ir_from_float(float f)
{
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return bits & 0x7F800000u ? bits : bits & 0x80000000u;
}

static inline uint32_t ir_float_to_uint(float f)
{
    return !(f > 0) ? 0 : f >= 4294967296.0f ? ~0u : (uint32_t)f;
}

static inline uint32_t ir_float_to_int(float f)
{
    if (f != f) return 0;
    return f >= 2147483648.0f ? 0x7FFFFFFFu : f <= -2147483648.0f ? 0x80000000u : (uint32_t)(int32_t)f;
}

/* Index of the instruction that ends the block containing from: the next ELSE,
 * ENDIF or ENDLOOP at the same depth. */
static inline int ir_block_end(const ir_program *p, int from)
{
    int depth = 0;
    for (int n = from; n < p->count; n++) {
        ir_op op = p->inst[n].op;
        if (!depth && (op == IR_ELSE || op == IR_ENDIF || op == IR_ENDLOOP)) return n;
        if (op == IR_IF || op == IR_LOOP) depth++;
        else if (op == IR_ENDIF || op == IR_ENDLOOP) depth--;
    }
    return -1;
}

/* Reference interpreter, used to check what the hardware computes. The program
 * must be valid (gen75_compile accepts it). */
/* The element of a buffer that index refers to, or NULL if it is not bound. */
static inline uint32_t *ir_element(const ir_memory *m, uint32_t buffer, uint32_t index)
{
    uint32_t n = buffer < IR_BUFFERS && m->data[buffer] ? m->dwords[buffer] : 0;
    if (!n) return 0;
    if (!(n & (n - 1))) index &= n - 1;
    else if (index >= n) index = n - 1;
    return m->data[buffer] + index;
}

static inline uint32_t ir_atomic(uint32_t aop, uint32_t old, uint32_t value)
{
    switch (aop) {
    case IR_AOP_AND:  return old & value;
    case IR_AOP_OR:   return old | value;
    case IR_AOP_XOR:  return old ^ value;
    case IR_AOP_XCHG: return value;
    case IR_AOP_ADD:  return old + value;
    case IR_AOP_SMAX: return (int32_t)old > (int32_t)value ? old : value;
    case IR_AOP_SMIN: return (int32_t)old < (int32_t)value ? old : value;
    case IR_AOP_UMAX: return old > value ? old : value;
    default:          return old < value ? old : value;
    }
}

/* One invocation part way through a program. Zeroed, it is at the start. */
typedef struct { int pc, depth, iterations, loop[IR_MAX]; uint32_t v[IR_MAX]; } ir_invocation;

/* Runs an invocation until it reaches a barrier (returns 1) or ends (0). */
static inline int ir_resume(const ir_program *p, const uint32_t ids[9], const ir_memory *memory,
                            ir_invocation *s)
{
    uint32_t *v = s->v, *element;

    for (int n = s->pc; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        int k = ir_operands(i->op);
        uint32_t a = k > 0 ? v[i->a] : 0, b = k > 1 ? v[i->b] : 0, c = k > 2 ? v[i->c] : 0;
        switch (i->op) {
#include "ir_eval.inc"
        case IR_BARRIER:
            s->pc = n + 1;
            return 1;
        case IR_FENCE:  break;
        }
    }
    s->pc = p->count;
    return 0;
}

/* A single invocation on its own: barriers do not wait. */
static inline uint32_t ir_eval_at(const ir_program *p, const uint32_t ids[9], const ir_memory *memory)
{
    static ir_invocation s;
    s.pc = s.depth = s.iterations = 0;
    memset(s.v, 0, sizeof s.v);
    while (ir_resume(p, ids, memory, &s)) { }
    return p->count ? s.v[p->count - 1] : 0;
}

/* Runs one workgroup, its invocations advancing together from barrier to
 * barrier. Returns 0 on success. */
static inline int ir_eval_group(const ir_program *p, const uint32_t group[3], ir_memory memory)
{
    uint32_t size = ir_local(p, 0) * ir_local(p, 1) * ir_local(p, 2);
    ir_invocation *s = (ir_invocation *)calloc(size, sizeof *s);
    uint32_t *shared = (uint32_t *)calloc(p->shared ? p->shared : 1, 4);
    int waiting = s && shared;

    memory.data[IR_SHARED_BUFFER] = shared;
    memory.dwords[IR_SHARED_BUFFER] = p->shared;
    while (waiting) {
        waiting = 0;
        for (uint32_t at = 0; at < size; at++) {
            uint32_t ids[9];
            ids[3] = at % ir_local(p, 0);
            ids[4] = at / ir_local(p, 0) % ir_local(p, 1);
            ids[5] = at / (ir_local(p, 0) * ir_local(p, 1));
            for (int axis = 0; axis < 3; axis++) {
                ids[6 + axis] = group[axis];
                ids[axis] = group[axis] * ir_local(p, axis) + ids[3 + axis];
            }
            waiting |= ir_resume(p, ids, &memory, &s[at]);
        }
    }
    int failed = !s || !shared;
    free(s);
    free(shared);
    return failed;
}
/* Invocation id along x, the others being zero: enough for one-row tests. */
static inline uint32_t ir_eval(const ir_program *p, uint32_t id, const uint32_t *input,
                               uint32_t *output)
{
    const uint32_t ids[9] = { id, 0, 0, id % ir_local(p, 0), 0, 0, id / ir_local(p, 0) };
    const ir_memory memory = { { (uint32_t *)input, output }, { IR_INPUT_DWORDS, IR_OUTPUT_DWORDS } };
    return ir_eval_at(p, ids, &memory);
}

#endif
