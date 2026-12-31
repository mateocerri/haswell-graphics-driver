/* The shader intermediate representation, shared by future front ends and the
 * hardware backend. So far: straight-line 32-bit code in SSA form. Each
 * instruction defines one value, named by its index. Values are raw 32 bits;
 * the operation decides how to read them. */
#ifndef HSW_IR_H
#define HSW_IR_H

#include <stdint.h>
#include <string.h>

#define IR_MAX 64

typedef enum {
    IR_ID,          /* global invocation index */
    IR_CONST,       /* imm */
    IR_ADD, IR_AND, IR_OR, IR_XOR,
    IR_SHL, IR_SHR, /* shift by the low 5 bits of b; SHR is logical */
    IR_MUL,         /* low 32 bits */
    IR_ULT, IR_IEQ, /* unsigned a < b, a == b: all ones or zero */
    IR_SELECT,      /* c != 0 ? a : b */
    IR_FADD, IR_FMUL,
    IR_U2F          /* unsigned integer a to float */
} ir_op;

typedef struct { ir_op op; int a, b, c; uint32_t imm; } ir_inst;

/* The result of a program is its last value. */
typedef struct { ir_inst inst[IR_MAX]; int count; } ir_program;

static inline int ir_operands(ir_op op)
{
    return op <= IR_CONST ? 0 : op == IR_U2F ? 1 : op == IR_SELECT ? 3 : 2;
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

/* Reference interpreter, used to check what the hardware computes. */
static inline uint32_t ir_eval(const ir_program *p, uint32_t id)
{
    uint32_t v[IR_MAX] = { 0 };
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        int k = ir_operands(i->op);
        uint32_t a = k > 0 ? v[i->a] : 0, b = k > 1 ? v[i->b] : 0, c = k > 2 ? v[i->c] : 0;
        switch (i->op) {
        case IR_ID:     v[n] = id; break;
        case IR_CONST:  v[n] = i->imm; break;
        case IR_ADD:    v[n] = a + b; break;
        case IR_AND:    v[n] = a & b; break;
        case IR_OR:     v[n] = a | b; break;
        case IR_XOR:    v[n] = a ^ b; break;
        case IR_SHL:    v[n] = a << (b & 31); break;
        case IR_SHR:    v[n] = a >> (b & 31); break;
        case IR_MUL:    v[n] = a * b; break;
        case IR_ULT:    v[n] = a < b ? ~0u : 0; break;
        case IR_IEQ:    v[n] = a == b ? ~0u : 0; break;
        case IR_SELECT: v[n] = c ? a : b; break;
        case IR_FADD:   v[n] = ir_from_float(ir_to_float(a) + ir_to_float(b)); break;
        case IR_FMUL:   v[n] = ir_from_float(ir_to_float(a) * ir_to_float(b)); break;
        case IR_U2F:    v[n] = ir_from_float((float)a); break;
        }
    }
    return p->count ? v[p->count - 1] : 0;
}

#endif
