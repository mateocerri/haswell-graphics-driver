#include <string.h>
#include "codegen.h"
#include "eu.h"

/* Thread payload: r0 header (r0.1 = group x), r1-r2 constants, r3 local x per
 * channel. The message registers must be consecutive. TMP0 and TMP1 hold
 * intermediate results within one IR instruction. */
enum { LOCAL = 3, HEADER = 4, ADDRESS = 5, DATA = 6, ID = 7, TMP0 = 8, TMP1 = 9,
       FIRST = 10, LAST = 111, END = 127 };

static uint32_t *op2(uint32_t *k, unsigned op, unsigned flags, unsigned dst, eu_src a, eu_src b)
{
    eu_alu(k, op, EU_SIMD8, flags, dst, 0, a, b);
    return k + 4;
}

int gen75_compile(const ir_program *p, uint32_t out_offset, uint32_t code[GEN75_KERNEL_DWORDS])
{
    int last_use[IR_MAX], reg[IR_MAX];
    int owner[LAST + 1];
    uint32_t *k = code;
    const eu_src none = eu_none();

    if (p->count < 1 || p->count > IR_MAX) return 1;
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        const int operand[3] = { i->a, i->b, i->c };
        last_use[n] = n;
        for (int j = 0; j < ir_operands(i->op); j++) {
            if (operand[j] < 0 || operand[j] >= n) return 1;
            last_use[operand[j]] = n;
        }
    }
    last_use[p->count - 1] = p->count;          /* the result stays live */
    for (int r = 0; r <= LAST; r++) owner[r] = -1;
    memset(code, 0, GEN75_KERNEL_DWORDS * 4);

#define NEXT (k += 4)
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, HEADER, 0, eu_imm(0), none);          NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, HEADER, 5, eu_imm(out_offset), none); NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, HEADER, 7, eu_imm(0xFFFF), none);     NEXT;
    /* id = group * 8 + local */
    k = op2(k, EU_SHL, 0, ID, eu_scalar(0, 1), eu_imm(3));
    k = op2(k, EU_ADD, 0, ID, eu_grf(ID), eu_grf(LOCAL));

    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        int operands = ir_operands(i->op);

        /* Operands are read before the destination is written, so a register
         * whose value dies here can be reused by this instruction. */
        for (int r = FIRST; r <= LAST; r++)
            if (owner[r] >= 0 && last_use[owner[r]] <= n) owner[r] = -1;
        int dst = FIRST;
        while (dst <= LAST && owner[dst] >= 0) dst++;
        if (dst > LAST) return 1;
        owner[dst] = n;
        reg[n] = dst;

        eu_src a = operands > 0 ? eu_grf(reg[i->a]) : none;
        eu_src b = operands > 1 ? eu_grf(reg[i->b]) : none;

        switch (i->op) {
        case IR_ID:    k = op2(k, EU_MOV, 0, dst, eu_grf(ID), none); break;
        case IR_CONST: k = op2(k, EU_MOV, 0, dst, eu_imm(i->imm), none); break;
        case IR_ADD:   k = op2(k, EU_ADD, 0, dst, a, b); break;
        case IR_AND:   k = op2(k, EU_AND, 0, dst, a, b); break;
        case IR_OR:    k = op2(k, EU_OR, 0, dst, a, b); break;
        case IR_XOR:   k = op2(k, EU_XOR, 0, dst, a, b); break;
        case IR_SHL:   k = op2(k, EU_SHL, 0, dst, a, b); break;
        case IR_SHR:   k = op2(k, EU_SHR, 0, dst, a, b); break;
        case IR_MUL:
            /* A dword multiply only takes 16 bits of its second operand:
             * a * b = a * b.low + (a * b.high << 16). */
            k = op2(k, EU_AND, 0, TMP0, b, eu_imm(0xFFFF));
            k = op2(k, EU_MUL, 0, TMP0, a, eu_grf(TMP0));
            k = op2(k, EU_SHR, 0, TMP1, b, eu_imm(16));
            k = op2(k, EU_MUL, 0, TMP1, a, eu_grf(TMP1));
            k = op2(k, EU_SHL, 0, TMP1, eu_grf(TMP1), eu_imm(16));
            k = op2(k, EU_ADD, 0, dst, eu_grf(TMP0), eu_grf(TMP1));
            break;
        case IR_ULT:   k = op2(k, EU_CMP, EU_COND(EU_LESS), dst, a, b); break;
        case IR_IEQ:   k = op2(k, EU_CMP, EU_COND(EU_EQUAL), dst, a, b); break;
        case IR_SELECT:
            /* set the flag register from c, then pick per channel */
            k = op2(k, EU_CMP, EU_COND(EU_NOT_EQUAL), TMP0, eu_grf(reg[i->c]), eu_imm(0));
            k = op2(k, EU_SEL, EU_PREDICATED, dst, a, b);
            break;
        case IR_FADD:
            eu_alu_typed(k, EU_ADD, EU_SIMD8, 0, EU_F, EU_F, dst, 0, a, b); NEXT; break;
        case IR_FMUL:
            eu_alu_typed(k, EU_MUL, EU_SIMD8, 0, EU_F, EU_F, dst, 0, a, b); NEXT; break;
        case IR_U2F:
            eu_alu_typed(k, EU_MOV, EU_SIMD8, 0, EU_F, EU_UD, dst, 0, a, none); NEXT; break;
        default:
            return 1;
        }
    }

    k = op2(k, EU_SHL, 0, ADDRESS, eu_grf(ID), eu_imm(2));
    k = op2(k, EU_MOV, 0, DATA, eu_grf(reg[p->count - 1]), none);
    eu_stateless_write8(k, HEADER);                                                  NEXT;
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, END, 0, eu_grf(0), none);           NEXT;
    eu_thread_end(k, END);
#undef NEXT
    return 0;
}
