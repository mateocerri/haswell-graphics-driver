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

static void generate(ir_program *p)
{
    p->count = 0;
    ir_emit(p, IR_ID, 0, 0, 0);
    ir_emit(p, IR_CONST, 0, 0, rnd());
    int length = 3 + rnd() % (IR_MAX - 3);
    while (p->count < length) {
        ir_op op = rnd() % 8 == 0 ? IR_CONST : (ir_op)(IR_ADD + rnd() % 6);
        /* favour recent values so chains stay long */
        int a = p->count - 1 - rnd() % (p->count < 4 ? p->count : 4);
        int b = rnd() % p->count;
        ir_emit(p, op, a, b, rnd());
    }
}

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
        for (uint32_t id = 0; id < GROUPS * GEN75_LOCAL_SIZE; id++)
            if (c.out[id] != ir_eval(&p, id)) {
                printf("seed %u (%d instructions): id %u gave %08X, expected %08X\n",
                       seed, p.count, id, c.out[id], ir_eval(&p, id));
                failed++;
                break;
            }
    }
    printf("%d programs %s, %d failed\n", programs, submit ? "run on the GPU" : "compiled only", failed);
    return failed != 0;
}
