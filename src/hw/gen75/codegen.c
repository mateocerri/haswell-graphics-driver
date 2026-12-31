#include <string.h>
#include "codegen.h"
#include "eu.h"

/* Thread payload: r0 header (r0.1 = group x), r1-r2 constants, r3 local x per
 * channel. The message registers must be consecutive. */
enum { LOCAL = 3, HEADER = 4, ADDRESS = 5, DATA = 6, ID = 7, FIRST = 10, LAST = 111, END = 127 };

int gen75_compile(const ir_program *p, uint32_t out_offset, uint32_t code[GEN75_KERNEL_DWORDS])
{
    int last_use[IR_MAX], reg[IR_MAX];
    int owner[LAST + 1];
    uint32_t *k = code;
    const eu_src none = eu_none();

    if (p->count < 1 || p->count > IR_MAX) return 1;
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        last_use[n] = n;
        if (ir_operands(i->op)) {
            if (i->a < 0 || i->a >= n || i->b < 0 || i->b >= n) return 1;
            last_use[i->a] = last_use[i->b] = n;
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
    eu_alu(k, EU_SHL, EU_SIMD8, 0, ID, 0, eu_scalar(0, 1), eu_imm(3));  NEXT;
    eu_alu(k, EU_ADD, EU_SIMD8, 0, ID, 0, eu_grf(ID), eu_grf(LOCAL));   NEXT;

    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        static const unsigned alu[] = { 0, 0, EU_ADD, EU_AND, EU_OR, EU_XOR, EU_SHL, EU_SHR };

        /* Operands are read before the destination is written, so a register
         * whose value dies here can be reused by this instruction. */
        for (int r = FIRST; r <= LAST; r++)
            if (owner[r] >= 0 && last_use[owner[r]] <= n) owner[r] = -1;
        int dst = FIRST;
        while (dst <= LAST && owner[dst] >= 0) dst++;
        if (dst > LAST) return 1;
        owner[dst] = n;
        reg[n] = dst;

        if (i->op == IR_ID)
            eu_alu(k, EU_MOV, EU_SIMD8, 0, dst, 0, eu_grf(ID), none);
        else if (i->op == IR_CONST)
            eu_alu(k, EU_MOV, EU_SIMD8, 0, dst, 0, eu_imm(i->imm), none);
        else
            eu_alu(k, alu[i->op], EU_SIMD8, 0, dst, 0, eu_grf(reg[i->a]), eu_grf(reg[i->b]));
        NEXT;
    }

    eu_alu(k, EU_SHL, EU_SIMD8, 0, ADDRESS, 0, eu_grf(ID), eu_imm(2));               NEXT;
    eu_alu(k, EU_MOV, EU_SIMD8, 0, DATA, 0, eu_grf(reg[p->count - 1]), none);        NEXT;
    eu_stateless_write8(k, HEADER);                                                  NEXT;
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, END, 0, eu_grf(0), none);           NEXT;
    eu_thread_end(k, END);
#undef NEXT
    return 0;
}
