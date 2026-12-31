/* Differential test: random programs must give the same results on the GPU as in
 * the IR interpreter.
 * usage: compiler_test.exe [programs] [seed] [--submit] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/hw/gen75/compute.h"

#define GROUPS 16

static uint32_t state;
static uint32_t rnd(void)       /* xorshift32: same sequence everywhere */
{
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}

/* A float constant: usually a modest number, sometimes any bit pattern. */
static uint32_t float_bits(void)
{
    if (rnd() % 8 == 0) return rnd();
    return ir_from_float((float)(int)(rnd() % 2001 - 1000) / 16.0f);
}

/* A random earlier value of the wanted kind, favouring recent ones so that
 * chains stay long. There is always one of each. */
static int pick(const int *is_float, int count, int want)
{
    int i = rnd() % 2 ? count - 1 - (int)(rnd() % (count < 4 ? count : 4)) : (int)(rnd() % count);
    while (is_float[i] != want) i = (i + count - 1) % count;
    return i;
}

/* Values are typed here so that float bit patterns, whose NaN payloads may
 * differ between CPU and GPU, never feed integer operations. */
static void generate(ir_program *p)
{
    int is_float[IR_MAX] = { 0 };
    p->count = 0;
    ir_emit(p, IR_ID, 0, 0, 0);
    ir_emit(p, IR_CONST, 0, 0, rnd());
    int f = ir_emit(p, IR_U2F, 0, 0, 0);
    is_float[f] = 1;

    int length = 4 + rnd() % (IR_MAX - 4);
    while (p->count < length) {
        int n = p->count;
        ir_op op = (ir_op)(IR_CONST + rnd() % (IR_U2F - IR_CONST + 1));
        int a = 0, b = 0, c = 0, result = 0;
        uint32_t imm = 0;
        if (op == IR_CONST) {
            result = rnd() % 2;
            imm = result ? float_bits() : rnd() % 2 ? rnd() : rnd() % 64;
        } else if (op == IR_FADD || op == IR_FMUL) {
            a = pick(is_float, n, 1); b = pick(is_float, n, 1); result = 1;
        } else if (op == IR_U2F) {
            a = pick(is_float, n, 0); result = 1;
        } else if (op == IR_SELECT) {
            result = rnd() % 2;
            a = pick(is_float, n, result); b = pick(is_float, n, result); c = pick(is_float, n, 0);
        } else {
            a = pick(is_float, n, 0); b = pick(is_float, n, 0);
        }
        is_float[ir_emit3(p, op, a, b, c, imm)] = result;
    }
}

static int is_nan(uint32_t v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x007FFFFFu); }

int main(int argc, char **argv)
{
    int programs = 100, submit = 0, numbers = 0;
    state = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--submit")) submit = 1;
        else if (numbers++ == 0) programs = atoi(argv[i]);
        else state = (uint32_t)strtoul(argv[i], NULL, 0) | 1;
    }

    static hsw_device dev;
    static gen75_compute c;
    static ir_program p;
    static uint32_t code[GEN75_KERNEL_DWORDS];
    if (submit && (hsw_open(&dev) || gen75_compute_init(&c, &dev))) return 1;

    int failed = 0;
    for (int t = 0; t < programs; t++) {
        uint32_t seed = state;
        generate(&p);
        if (!submit) {
            if (gen75_compile(&p, 0, code)) { printf("seed %u: did not compile\n", seed); return 1; }
            continue;
        }
        memset(c.out, 0, GROUPS * GEN75_LOCAL_SIZE * 4);
        if (gen75_dispatch(&c, GROUPS, &p)) return 1;       /* stop at the first GPU error */
        for (uint32_t id = 0; id < GROUPS * GEN75_LOCAL_SIZE; id++) {
            uint32_t want = ir_eval(&p, id);
            if (c.out[id] != want && !(is_nan(c.out[id]) && is_nan(want))) {
                if (failed < 10)
                    printf("seed %u (%d instructions): id %u gave %08X, expected %08X\n",
                           seed, p.count, id, c.out[id], want);
                failed++;
                break;
            }
        }
    }
    printf("%d programs %s, %d failed\n", programs, submit ? "run on the GPU" : "compiled only", failed);
    return failed != 0;
}
