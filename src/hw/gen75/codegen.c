#include <string.h>
#include "codegen.h"
#include "eu.h"

/* Register layout. A per-channel value takes w registers, w being 1 (SIMD8) or
 * 2 (SIMD16).
 *
 * Thread payload: r0 header (r0.1, r0.6, r0.7 = group x, y, z), r1-r2 shared
 * constants, then local x, y, z per channel. HEADER, ADDRESS and DATA (two
 * values, for a compare-and-swap) are one message and must be consecutive, as must LOAD_HEADER and LOAD_ADDRESS. TMP
 * holds an intermediate result within one IR instruction, CONSTANT its constant
 * operands: constants are loaded where used and occupy no register otherwise.
 *
 * When the values do not fit, some live in scratch memory for their whole life:
 * each is computed into SPILL[0] and written out after the SPILL_HEADER, and
 * each use reads it back into SPILL[1..3]. */
enum { LOCAL = 3, END = 127, LAST = 126 };

unsigned gen75_test_registers;

typedef struct {
    unsigned w, exec;
    unsigned header, address, data, id, load_header, load_address, tmp, constant, first;
    unsigned spill_header, spill[4], last;
    const uint8_t *spilled;         /* per value */
    const int *slot;                /* of the spilled ones */
} layout;

static layout make_layout(unsigned simd)
{
    layout r;
    r.w = simd / 8;
    r.exec = simd == 16 ? EU_SIMD16 : EU_SIMD8;
    r.header = LOCAL + 3 * r.w;
    r.address = r.header + 1;
    r.data = r.address + r.w;
    r.id = r.data + 2 * r.w;
    r.load_header = r.id + 3 * r.w + (r.w - 1);     /* so LOAD_ADDRESS is aligned */
    r.load_address = r.load_header + 1;
    r.tmp = r.load_address + r.w;
    r.constant = r.tmp + r.w;
    r.first = r.constant + 3 * r.w;
    r.last = LAST;
    return r;
}

static uint32_t *op2(const layout *r, uint32_t *k, unsigned op, unsigned flags, unsigned dst, eu_src a, eu_src b)
{
    eu_alu(k, op, r->exec, flags, dst, 0, a, b);
    return k + 4;
}

/* The message header holds the 1 KB aligned part of a buffer's position and the
 * per-channel offsets the rest. Writes to dst the byte offset of element index. */
static uint32_t *address(const layout *r, uint32_t *k, unsigned dst, eu_src index, gen75_buffer b)
{
    if (!(b.dwords & (b.dwords - 1))) {
        k = op2(r, k, EU_AND, 0, dst, index, eu_imm(b.dwords - 1));
    } else {
        k = op2(r, k, EU_CMP, EU_COND(EU_LESS), dst, index, eu_imm(b.dwords));
        k = op2(r, k, EU_SEL, EU_PREDICATED, dst, index, eu_imm(b.dwords - 1));
    }
    k = op2(r, k, EU_SHL, 0, dst, eu_grf(dst), eu_imm(2));
    if (b.offset & 1023) k = op2(r, k, EU_ADD, 0, dst, eu_grf(dst), eu_imm(b.offset & 1023));
    return k;
}

/* A read, write or atomic on a buffer or on shared memory. dst is 0 if nothing
 * is returned; value and compare are unused by reads. */
static uint32_t *memory_access(const layout *r, uint32_t *k, unsigned type, unsigned simd, gen75_buffer b,
                               int shared, unsigned dst, eu_src index, eu_src value, eu_src compare,
                               unsigned aop)
{
    unsigned w = r->w, bti = shared ? EU_BTI_SHARED : EU_BTI_STATELESS;
    unsigned header = type == EU_UNTYPED_READ ? r->load_header : r->header;
    unsigned at = type == EU_UNTYPED_READ ? r->load_address : r->address;
    unsigned data = 0;

    if (!shared) {
        if (type == EU_UNTYPED_READ) {
            eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, header, 0, eu_grf(r->header), eu_none()); k += 4;
        }
        eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, header, 5, eu_imm(b.offset & ~1023u), eu_none()); k += 4;
    }
    k = address(r, k, at, index, b);
    if (type != EU_UNTYPED_READ) {
        if (aop == IR_AOP_CMPXCHG) {
            k = op2(r, k, EU_MOV, 0, r->data, compare, eu_none());
            data = 1;
        }
        k = op2(r, k, EU_MOV, 0, r->data + data * w, value, eu_none());
        data++;
    }
    eu_data_port(k, simd, dst, shared ? at : header,
                 eu_untyped_descriptor(type, simd, bti, !shared + w + data * w, dst ? w : 0, aop));
    return k + 4;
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

/* The nearest loop still open at instruction n. */
static int enclosing_loop(const ir_program *p, int n)
{
    int open = 0, m = n - 1;
    for (; m >= 0; m--) {
        if (p->inst[m].op == IR_ENDLOOP) open++;
        else if (p->inst[m].op == IR_LOOP && !open--) break;
    }
    return m;
}

/* Returns the source for value v, loading it first if it is a constant or lives
 * in scratch memory. */
static eu_src operand(const layout *r, uint32_t **k, const ir_program *p, const int *reg, int v, int slot)
{
    if (r->spilled[v]) {
        eu_scratch_read(*k, r->w * 8, r->spill[1 + slot], (unsigned)r->slot[v] * r->w);
        *k += 4;
        return eu_grf(r->spill[1 + slot]);
    }
    if (p->inst[v].op != IR_CONST) return eu_grf((unsigned)reg[v]);
    unsigned at = r->constant + (unsigned)slot * r->w;
    *k = op2(r, *k, EU_MOV, 0, at, eu_imm(p->inst[v].imm), eu_none());
    return eu_grf(at);
}

/* One attempt with the values in spilled kept in memory. Returns 0, 1 if the
 * program cannot be compiled, or 2 after adding a value to spilled. */
static int compile(const ir_program *p, const gen75_buffer buffers[IR_BUFFERS],
                   uint32_t code[GEN75_KERNEL_DWORDS], uint8_t spilled[IR_MAX], int slot[IR_MAX],
                   int *spills)
{
    static const unsigned group_dword[3] = { 1, 6, 7 };
    const unsigned simd = gen75_simd(p);
    layout r = make_layout(simd);
    const unsigned w = r.w, exec = r.exec;
    r.spilled = spilled;
    r.slot = slot;
    if (gen75_test_registers && r.first + gen75_test_registers * w - 1 < r.last)
        r.last = r.first + gen75_test_registers * w - 1;
    if (*spills) {
        r.spill_header = r.first | 1;               /* so that SPILL[0] is even */
        for (unsigned q = 0; q < 4; q++) r.spill[q] = r.spill_header + 1 + q * w;
        r.first = r.spill_header + 1 + 4 * w;
        if (gen75_test_registers) r.last += r.first - make_layout(simd).first;
        if (r.last > LAST) r.last = LAST;
    }
    int last_use[IR_MAX], reg[IR_MAX];
    int owner[LAST + 1];
    uint32_t *k = code;
    const eu_src none = eu_none();

    /* where each instruction starts and where its jump goes, patched at the end */
    uint32_t *start[IR_MAX + 1], *jump[IR_MAX];
    const gen75_buffer out = buffers[1];        /* where the last value goes */
    if (analyse(p, last_use) || (!ir_has_writes(p) && !out.dwords)) return 1;
    if (p->shared > IR_MAX_SHARED || (p->shared & (p->shared - 1))) return 1;
    const gen75_buffer shared = { 0, p->shared };
    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        if (i->op != IR_LOAD && i->op != IR_WRITE && i->op != IR_ATOMIC && i->op != IR_CMPXCHG) continue;
        uint32_t slot = i->op == IR_LOAD || i->op == IR_WRITE ? i->imm : i->imm & 0xFF;
        if (slot >= IR_BUFFERS || !(slot == IR_SHARED_BUFFER ? p->shared : buffers[slot].dwords)) return 1;
    }
    for (unsigned q = 0; q <= LAST; q++) owner[q] = -1;
    memset(code, 0, GEN75_KERNEL_DWORDS * 4);

#define NEXT (k += 4)
    if (p->shared) { eu_load_shared_index(k); NEXT; }
    if (*spills) { eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, r.spill_header, 0, eu_grf(0), none); NEXT; }
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, r.header, 0, eu_imm(0), none);          NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, r.header, 5, eu_imm(out.offset & ~1023u), none); NEXT;
    eu_alu(k, EU_MOV, EU_SIMD1, EU_ALL_CHANNELS, r.header, 7, eu_imm(0xFFFF), none);     NEXT;
    /* global id = group * size + local */
    for (unsigned axis = 0; axis < 3; axis++) {
        unsigned id = r.id + axis * w;
        k = op2(&r, k, EU_MOV, 0, r.tmp, eu_imm(ir_local(p, (int)axis)), none);
        k = op2(&r, k, EU_MUL, 0, id, eu_scalar(0, group_dword[axis]), eu_grf(r.tmp));
        k = op2(&r, k, EU_ADD, 0, id, eu_grf(id), eu_grf(LOCAL + axis * w));
    }

    for (int n = 0; n < p->count; n++) {
        const ir_inst *i = &p->inst[n];
        int operands = ir_operands(i->op);

        start[n] = k;
        jump[n] = NULL;
        if (i->op == IR_CONST) continue;
        /* Operands are read before the destination is written, so a register
         * whose value dies here can be reused by this instruction. */
        for (unsigned q = r.first; q <= r.last; q++)
            if (owner[q] >= 0 && last_use[owner[q]] <= n) owner[q] = -1;
        unsigned dst = 0;
        if (ir_has_value(i->op) && spilled[n]) {
            dst = r.spill[0];
        } else if (ir_has_value(i->op)) {
            for (dst = r.first; dst + w - 1 <= r.last && owner[dst] >= 0; dst += w) { }
            if (dst + w - 1 > r.last) {
                /* spill whichever is needed again last, and start over */
                int victim = n;
                for (unsigned q = r.first; q <= r.last; q += w)
                    if (owner[q] >= 0 && last_use[owner[q]] > last_use[victim]) victim = owner[q];
                if ((unsigned)(*spills + 1) * w * 32 > GEN75_SCRATCH_BYTES) return 1;
                spilled[victim] = 1;
                slot[victim] = (*spills)++;
                return 2;
            }
            owner[dst] = n;
            reg[n] = (int)dst;
        }

        /* a STORE's first operand is the variable being written, not a source */
        eu_src a = operands > 0 && i->op != IR_STORE ? operand(&r, &k, p, reg, i->a, 0) : none;
        eu_src b = operands > 1 ? operand(&r, &k, p, reg, i->b, 1) : none;
        eu_src c = operands > 2 ? operand(&r, &k, p, reg, i->c, 2) : none;

#define OP(op, flags, to, x, y) (k = op2(&r, k, op, flags, to, x, y))
#define TYPED(op, flags, to_type, from_type, x, y) \
        (eu_alu_typed(k, op, exec, flags, to_type, from_type, dst, 0, x, y), NEXT)
        switch (i->op) {
        case IR_ID:
            if (i->imm >= 9) return 1;
            OP(EU_MOV, 0, dst, i->imm < 3 ? eu_grf(r.id + i->imm * w) :
                               i->imm < 6 ? eu_grf(LOCAL + (i->imm - 3) * w) :
                                            eu_scalar(0, group_dword[i->imm - 6]), none);
            break;
        case IR_ADD:   OP(EU_ADD, 0, dst, a, b); break;
        case IR_AND:   OP(EU_AND, 0, dst, a, b); break;
        case IR_OR:    OP(EU_OR, 0, dst, a, b); break;
        case IR_XOR:   OP(EU_XOR, 0, dst, a, b); break;
        case IR_SHL:   OP(EU_SHL, 0, dst, a, b); break;
        case IR_SHR:   OP(EU_SHR, 0, dst, a, b); break;
        case IR_MUL:
            /* A dword multiply only takes 16 bits of its second operand:
             * a * b = a * b.low + (a * b.high << 16). The destination may share
             * a register with a source, so it is written last. */
            OP(EU_AND, 0, r.tmp, b, eu_imm(0xFFFF));
            OP(EU_MUL, 0, r.tmp, a, eu_grf(r.tmp));
            OP(EU_SHR, 0, r.load_address, b, eu_imm(16));
            OP(EU_MUL, 0, r.load_address, a, eu_grf(r.load_address));
            OP(EU_SHL, 0, r.load_address, eu_grf(r.load_address), eu_imm(16));
            OP(EU_ADD, 0, dst, eu_grf(r.tmp), eu_grf(r.load_address));
            break;
        case IR_ULT:   OP(EU_CMP, EU_COND(EU_LESS), dst, a, b); break;
        case IR_IEQ:   OP(EU_CMP, EU_COND(EU_EQUAL), dst, a, b); break;
        case IR_SELECT:
            /* set the flag register from c, then pick per channel */
            OP(EU_CMP, EU_COND(EU_NOT_EQUAL), r.tmp, c, eu_imm(0));
            OP(EU_SEL, EU_PREDICATED, dst, a, b);
            break;
        case IR_FADD:  TYPED(EU_ADD, 0, EU_F, EU_F, a, b); break;
        case IR_FMUL:  TYPED(EU_MUL, 0, EU_F, EU_F, a, b); break;
        case IR_U2F:   TYPED(EU_MOV, 0, EU_F, EU_UD, a, none); break;
        case IR_I2F:   TYPED(EU_MOV, 0, EU_F, EU_D, a, none); break;
        case IR_F2U:   TYPED(EU_MOV, 0, EU_UD, EU_F, a, none); break;
        case IR_F2I:   TYPED(EU_MOV, 0, EU_D, EU_F, a, none); break;
        case IR_FLT:   TYPED(EU_CMP, EU_COND(EU_LESS), EU_F, EU_F, a, b); break;
        case IR_FEQ:   TYPED(EU_CMP, EU_COND(EU_EQUAL), EU_F, EU_F, a, b); break;
        case IR_UDIV:
        case IR_UREM: {
            unsigned function = i->op == IR_UDIV ? EU_QUOTIENT : EU_REMAINDER;
            for (unsigned half = 0; half < w; half++) {
                eu_math(k, function, EU_SIMD8, half ? EU_SECOND_HALF : 0, EU_UD, dst + half,
                        eu_grf(a.reg + half), eu_grf(b.reg + half));
                NEXT;
            }
            break;
        }
        case IR_FLOOR: TYPED(EU_RNDD, 0, EU_F, EU_F, a, none); break;
        case IR_TRUNC: TYPED(EU_RNDZ, 0, EU_F, EU_F, a, none); break;
        case IR_ROUND: TYPED(EU_RNDE, 0, EU_F, EU_F, a, none); break;
        case IR_FRACT: TYPED(EU_FRC, 0, EU_F, EU_F, a, none); break;
        case IR_SQRT: case IR_RSQ: case IR_INV: case IR_LOG2: case IR_EXP2: case IR_SIN:
        case IR_COS: case IR_POW: {
            static const unsigned function[] = { EU_SQRT, EU_RSQ, EU_INV, EU_LOG, EU_EXP, EU_SIN,
                                                 EU_COS, EU_POW };
            eu_math(k, function[i->op - IR_SQRT], exec, 0, EU_F, dst, a, b); NEXT;
            break;
        }
        case IR_LOAD:
        case IR_WRITE:
        case IR_ATOMIC:
        case IR_CMPXCHG: {
            int atomic = i->op == IR_ATOMIC || i->op == IR_CMPXCHG;
            uint32_t slot = atomic ? i->imm & 0xFF : i->imm;
            int in_shared = slot == IR_SHARED_BUFFER;
            unsigned type = atomic ? EU_UNTYPED_ATOMIC : i->op == IR_LOAD ? EU_UNTYPED_READ : EU_UNTYPED_WRITE;
            k = memory_access(&r, k, type, simd, in_shared ? shared : buffers[slot], in_shared, dst, a, b, c,
                              i->op == IR_CMPXCHG ? IR_AOP_CMPXCHG : atomic ? i->imm >> 8 : 0);
            break;
        }
        case IR_BARRIER:
        case IR_FENCE:
            /* both take a header: r0.2, of which the barrier id is kept */
            eu_alu(k, EU_AND, EU_SIMD8, EU_ALL_CHANNELS, r.tmp, 0, eu_scalar(0, 2), eu_imm(0x0F000000)); NEXT;
            if (i->op == IR_FENCE) {
                eu_memory_fence(k, r.tmp); NEXT;
            } else {
                eu_barrier(k, r.tmp); NEXT;
                eu_wait(k); NEXT;
            }
            break;
        case IR_VAR:   OP(EU_MOV, 0, dst, a, none); break;
        case IR_STORE:
            if (spilled[i->a]) {
                OP(EU_MOV, 0, r.spill[0], b, none);
                eu_scratch_write(k, simd, r.spill_header, (unsigned)slot[i->a] * w); NEXT;
            } else {
                OP(EU_MOV, 0, (unsigned)reg[i->a], b, none);
            }
            break;
        case IR_IF:
        case IR_BREAK_IF:
            OP(EU_CMP, EU_COND(EU_NOT_EQUAL), r.tmp, a, eu_imm(0));
            jump[n] = k;
            NEXT;
            break;
        case IR_ELSE:
        case IR_ENDIF:
        case IR_ENDLOOP:
            jump[n] = k;
            NEXT;
            break;
        case IR_LOOP:
            break;
        default:
            return 1;
        }
        if (ir_has_value(i->op) && spilled[n]) {
            eu_scratch_write(k, simd, r.spill_header, (unsigned)slot[n] * w); NEXT;
        }
    }

    start[p->count] = k;

    /* Jumps: distances in 8-byte units, so 2 per instruction of 4 dwords. */
#define TO(target) ((int)((target) - at) / 2)
    for (int n = 0; n < p->count; n++) {
        const ir_op op = p->inst[n].op;
        uint32_t *at = jump[n];
        if (!at) continue;
        if (op == IR_IF) {
            int mid = ir_block_end(p, n + 1);
            int end = p->inst[mid].op == IR_ELSE ? ir_block_end(p, mid + 1) : mid;
            eu_if(at, TO(mid == end ? start[end] : jump[mid] + 4), TO(start[end]));
        } else if (op == IR_ELSE) {
            eu_else(at, TO(start[ir_block_end(p, n + 1)]));
        } else if (op == IR_ENDIF) {
            eu_endif(at);
        } else if (op == IR_BREAK_IF) {
            int end = enclosing_loop(p, n) + 1;
            while (p->inst[end = ir_block_end(p, end)].op != IR_ENDLOOP) end++;
            int block = ir_block_end(p, n + 1);
            eu_break(at, TO(block == end ? start[end] : start[block]), TO(start[end]));
        } else {
            eu_while(at, TO(start[enclosing_loop(p, n)]));
        }
        if (simd == 16) eu_widen(at);
    }
#undef TO

    if (!ir_has_writes(p)) {                    /* store the last value */
        eu_src value = operand(&r, &k, p, reg, p->count - 1, 0);
        k = address(&r, k, r.address, eu_grf(r.id), out);
        OP(EU_MOV, 0, r.data, value, none);
        if (simd == 16) eu_stateless_write16(k, r.header);
        else eu_stateless_write8(k, r.header);
        NEXT;
    }
    eu_alu(k, EU_MOV, EU_SIMD8, EU_ALL_CHANNELS, END, 0, eu_grf(0), none);           NEXT;
    eu_thread_end(k, END);
#undef OP
#undef TYPED
#undef NEXT
    return 0;
}

int gen75_compile(const ir_program *p, const gen75_buffer buffers[IR_BUFFERS],
                  uint32_t code[GEN75_KERNEL_DWORDS])
{
    uint8_t spilled[IR_MAX] = { 0 };
    int slot[IR_MAX] = { 0 }, spills = 0, result;
    do result = compile(p, buffers, code, spilled, slot, &spills);
    while (result == 2);
    return result;
}
