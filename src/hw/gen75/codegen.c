#include <string.h>
#include "codegen.h"
#include "eu.h"

/* Thread payload: r0 header (r0.1, r0.6, r0.7 = group x, y, z), r1-r2 shared
 * constants, r3-r5 local x, y, z per channel. The message registers must be
 * consecutive. ID is three registers of global ids. TMP0 and TMP1 hold
 * intermediate results within one IR instruction. */
enum { LOCAL = 3, HEADER = 6, ADDRESS = 7, DATA = 8, ID = 9, TMP0 = 12, TMP1 = 13,
       FIRST = 14, LAST = 111, END = 127 };

static const unsigned group_dword[3] = { 1, 6, 7 };

static uint32_t *op2(uint32_t *k, unsigned op, unsigned flags, unsigned dst, eu_src a, eu_src b)
{
    eu_alu(k, op, EU_SIMD8, flags, dst, 0, a, b);
    return k + 4;
}

/* The message header holds the 1 KB aligned part of a buffer's position and the
 * per-channel offsets the rest. Writes to dst the byte offset of element index. */
static uint32_t *address(uint32_t *k, unsigned dst, eu_src index, gen75_buffer b)
{
    if (!(b.dwords & (b.dwords - 1))) {
        k = op2(k, EU_AND, 0, dst, index, eu_imm(b.dwords - 1));
    } else {
        k = op2(k, EU_CMP, EU_COND(EU_LESS), dst, index, eu_imm(b.dwords));
        k = op2(k, EU_SEL, EU_PREDICATED, dst, index, eu_imm(b.dwords - 1));
    }
    k = op2(k, EU_SHL, 0, dst, eu_grf(dst), eu_imm(2));
    if (b.offset & 1023) k = op2(k, EU_ADD, 0, dst, eu_grf(dst), eu_imm(b.offset & 1023));
    return k;
}

/* Checks block nesting and visibility, and finds for each value the last
 * instruction that needs its register. Returns 0 if the program is valid. */
static int analyse(const ir_program *p, int last_use[IR_MAX])
{
    int block[IR_MAX];          /* innermost IF, ELSE or LOOP around each instruction */
    int open[IR_MAX], depth = 0;

    int writes = ir_has_writes(p);
    if (p->count < 1 || p->count > IR_MAX) return 1;
    for (int axis = 0; axis < 3; axis++)
        if (ir_local(p, axis) > IR_MAX_LOCAL) return 1;
    if ((uint64_t)ir_local(p, 0) * ir_local(p, 1) * ir_local(p, 2) > IR_MAX_LOCAL) return 1;
    if (!writes && !ir_has_value(p->inst[p->count - 1].op)) return 1;
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        const int operand[3] = { i->a, i->b, i->c };
        ir_op inner = depth ? p->inst[open[depth - 1]].op : IR_ID;

        if (i->op == IR_ELSE && inner != IR_IF) return 1;
        if (i->op == IR_ENDIF && inner != IR_IF && inner != IR_ELSE) return 1;
        if (i->op == IR_ENDLOOP && inner != IR_LOOP) return 1;
        if (i->op == IR_BREAK_IF) {
            int d = depth;
            while (d && p->inst[open[d - 1]].op != IR_LOOP) d--;
            if (!d) return 1;
        }
        if (i->op == IR_ELSE || i->op == IR_ENDIF || i->op == IR_ENDLOOP) depth--;
        block[n] = depth ? open[depth - 1] : -1;
        last_use[n] = n;

        for (int j = 0; j < ir_operands(i->op); j++) {
            int v = operand[j], d = depth;
            if (v < 0 || v >= n || !ir_has_value(p->inst[v].op)) return 1;
            while (d > 0 && open[d - 1] != block[v]) d--;       /* defined around here? */
            if (block[v] != -1 && !d) return 1;
            last_use[v] = n;
            /* used inside a loop it was defined outside of: live to the end */
            for (int k = d; k < depth; k++)
                if (p->inst[open[k]].op == IR_LOOP) {
                    int end = open[k] + 1;
                    while (p->inst[end = ir_block_end(p, end)].op != IR_ENDLOOP) end++;
                    if (end < 0) return 1;
                    if (end > last_use[v]) last_use[v] = end;
                }
        }
        if (i->op == IR_STORE && p->inst[i->a].op != IR_VAR) return 1;
        if (i->op == IR_IF || i->op == IR_ELSE || i->op == IR_LOOP) open[depth++] = n;
    }
    if (depth) return 1;
    if (!writes) last_use[p->count - 1] = p->count;     /* the result stays live */
    return 0;
}

int gen75_compile(const ir_program *p, const gen75_buffer buffers[IR_BUFFERS],
                  uint32_t code[GEN75_KERNEL_DWORDS])
{
    int last_use[IR_MAX], reg[IR_MAX];
    int owner[LAST + 1];
    uint32_t *k = code;
    const eu_src none = eu_none();

    /* jumps are patched once the position of every instruction is known */
    uint32_t *start[IR_MAX + 1];
    const gen75_buffer out = buffers[1];        /* where the last value goes */
    if (analyse(p, last_use) || (!ir_has_writes(p) && !out.dwords)) return 1;
    for (int n = 0; n < p->count; n++)
        if ((p->inst[n].op == IR_LOAD || p->inst[n].op == IR_WRITE) &&
            (p->inst[n].imm >= IR_BUFFERS || !buffers[p->inst[n].imm].dwords))
            return 1;
    for (int r = 0; r <= LAST; r++) owner[r] = -1;
    memset(code, 0, GEN75_KERNEL_DWORDS * 4);

#define NEXT (k += 4)
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, HEADER, 0, eu_imm(0), none);          NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, HEADER, 5, eu_imm(out.offset & ~1023u), none); NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, HEADER, 7, eu_imm(0xFFFF), none);     NEXT;
    /* global id = group * size + local */
    for (int axis = 0; axis < 3; axis++) {
        k = op2(k, EU_MOV, 0, TMP0, eu_imm(ir_local(p, axis)), none);
        k = op2(k, EU_MUL, 0, ID + axis, eu_scalar(0, group_dword[axis]), eu_grf(TMP0));
        k = op2(k, EU_ADD, 0, ID + axis, eu_grf(ID + axis), eu_grf(LOCAL + axis));
    }

    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        int operands = ir_operands(i->op);

        start[n] = k;
        /* Operands are read before the destination is written, so a register
         * whose value dies here can be reused by this instruction. */
        for (int r = FIRST; r <= LAST; r++)
            if (owner[r] >= 0 && last_use[owner[r]] <= n) owner[r] = -1;
        int dst = 0;
        if (ir_has_value(i->op)) {
            for (dst = FIRST; dst <= LAST && owner[dst] >= 0; dst++) { }
            if (dst > LAST) return 1;
            owner[dst] = n;
            reg[n] = dst;
        }

        eu_src a = operands > 0 ? eu_grf(reg[i->a]) : none;
        eu_src b = operands > 1 ? eu_grf(reg[i->b]) : none;

        switch (i->op) {
        case IR_ID:
            if (i->imm >= 9) return 1;
            k = op2(k, EU_MOV, 0, dst, i->imm < 3 ? eu_grf(ID + i->imm) :
                                       i->imm < 6 ? eu_grf(LOCAL + i->imm - 3) :
                                                    eu_scalar(0, group_dword[i->imm - 6]), none);
            break;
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
        case IR_I2F:
            eu_alu_typed(k, EU_MOV, EU_SIMD8, 0, EU_F, EU_D, dst, 0, a, none); NEXT; break;
        case IR_F2U:
            eu_alu_typed(k, EU_MOV, EU_SIMD8, 0, EU_UD, EU_F, dst, 0, a, none); NEXT; break;
        case IR_F2I:
            eu_alu_typed(k, EU_MOV, EU_SIMD8, 0, EU_D, EU_F, dst, 0, a, none); NEXT; break;
        case IR_FLT:
            eu_alu_typed(k, EU_CMP, EU_SIMD8, EU_COND(EU_LESS), EU_F, EU_F, dst, 0, a, b); NEXT; break;
        case IR_FEQ:
            eu_alu_typed(k, EU_CMP, EU_SIMD8, EU_COND(EU_EQUAL), EU_F, EU_F, dst, 0, a, b); NEXT; break;
        case IR_LOAD:
            /* message in TMP0 (header) and TMP1 (byte offsets) */
            k = op2(k, EU_MOV, EU_ALL_CHANNELS, TMP0, eu_grf(HEADER), none);
            eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, TMP0, 5, eu_imm(buffers[i->imm].offset & ~1023u), none); NEXT;
            k = address(k, TMP1, a, buffers[i->imm]);
            eu_stateless_read8(k, dst, TMP0); NEXT;
            break;
        case IR_WRITE:
            eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, HEADER, 5,
                   eu_imm(buffers[i->imm].offset & ~1023u), none);                  NEXT;
            k = address(k, ADDRESS, a, buffers[i->imm]);
            k = op2(k, EU_MOV, 0, DATA, b, none);
            eu_stateless_write8(k, HEADER); NEXT;
            break;
        case IR_VAR:   k = op2(k, EU_MOV, 0, dst, a, none); break;
        case IR_STORE: k = op2(k, EU_MOV, 0, reg[i->a], b, none); break;
        case IR_IF:
        case IR_BREAK_IF:
            k = op2(k, EU_CMP, EU_COND(EU_NOT_EQUAL), TMP0, a, eu_imm(0));
            NEXT;                               /* the jump itself */
            break;
        case IR_ELSE:
        case IR_ENDIF:
        case IR_ENDLOOP:
            NEXT;
            break;
        case IR_LOOP:
            break;
        default:
            return 1;
        }
    }

    start[p->count] = k;

    /* Jumps: distances in 8-byte units, so 2 per instruction of 4 dwords. */
#define TO(target) ((int)((target) - at) / 2)
    for (int n = 0; n < p->count; n++) {
        const ir_op op = p->inst[n].op;
        uint32_t *at;
        if (op == IR_IF) {
            int mid = ir_block_end(p, n + 1);
            int end = p->inst[mid].op == IR_ELSE ? ir_block_end(p, mid + 1) : mid;
            at = start[n] + 4;                                  /* after the CMP */
            eu_if(at, TO(mid == end ? start[end] : start[mid] + 4), TO(start[end]));
        } else if (op == IR_ELSE) {
            at = start[n];
            eu_else(at, TO(start[ir_block_end(p, n + 1)]));
        } else if (op == IR_ENDIF) {
            eu_endif(start[n]);
        } else if (op == IR_BREAK_IF) {
            /* the enclosing loop: the nearest LOOP still open here */
            int open = 0, m = n - 1;
            for (; m >= 0; m--) {
                if (p->inst[m].op == IR_ENDLOOP) open++;
                else if (p->inst[m].op == IR_LOOP && !open--) break;
            }
            int end = m + 1;
            while (p->inst[end = ir_block_end(p, end)].op != IR_ENDLOOP) end++;
            int block = ir_block_end(p, n + 1);
            at = start[n] + 4;
            eu_break(at, TO(block == end ? start[end] : start[block]), TO(start[end]));
        } else if (op == IR_ENDLOOP) {
            int open = 0, m = n - 1;
            for (; m >= 0; m--) {
                if (p->inst[m].op == IR_ENDLOOP) open++;
                else if (p->inst[m].op == IR_LOOP && !open--) break;
            }
            at = start[n];
            eu_while(at, TO(start[m]));
        }
    }
#undef TO

    if (!ir_has_writes(p)) {                    /* store the last value */
        k = address(k, ADDRESS, eu_grf(ID), out);
        k = op2(k, EU_MOV, 0, DATA, eu_grf(reg[p->count - 1]), none);
        eu_stateless_write8(k, HEADER);                                              NEXT;
    }
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, END, 0, eu_grf(0), none);           NEXT;
    eu_thread_end(k, END);
#undef NEXT
    return 0;
}
