/* Differential test: random programs must give the same results on the GPU as in
 * the IR interpreter.
 * usage: compiler_test.exe [programs] [seed] [--wide] [--submit] [--spill]
 *
 * --spill leaves the values 3 registers, so most live in scratch memory. */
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

/* Values are typed here so that float bit patterns, whose NaN payloads may
 * differ between CPU and GPU, never feed integer operations. */
typedef struct {
    ir_program *p;
    int visible[IR_MAX], count;     /* values usable at this point */
    int is_float[IR_MAX];
    int locked[IR_MAX];             /* loop counters: only their loop writes them */
} gen;

static int emit(gen *g, ir_op op, int a, int b, int c, uint32_t imm, int is_float)
{
    int n = ir_emit3(g->p, op, a, b, c, imm);
    if (ir_has_value(op)) {
        g->is_float[n] = is_float;
        g->visible[g->count++] = n;
    }
    return n;
}

/* A random visible value of the wanted kind, favouring recent ones so that
 * chains stay long. There is always one of each. */
static int pick(const gen *g, int want)
{
    int i = rnd() % 2 ? g->count - 1 - (int)(rnd() % (g->count < 4 ? g->count : 4)) : (int)(rnd() % g->count);
    while (g->is_float[g->visible[i]] != want) i = (i + g->count - 1) % g->count;
    return g->visible[i];
}

static void operation(gen *g)
{
    ir_op op = (ir_op)(IR_CONST + rnd() % (IR_VAR - IR_CONST + 1));
    int a = 0, b = 0, c = 0, result = 0;
    uint32_t imm = 0;
    if (op == IR_CONST) {
        result = rnd() % 2;
        imm = result ? float_bits() : rnd() % 2 ? rnd() : rnd() % 64;
    } else if (op == IR_FADD || op == IR_FMUL) {
        a = pick(g, 1); b = pick(g, 1); result = 1;
    } else if (op == IR_U2F || op == IR_I2F) {
        a = pick(g, 0); result = 1;
    } else if (op == IR_F2U || op == IR_F2I) {
        a = pick(g, 1);
    } else if (op == IR_ATOMIC || op == IR_CMPXCHG) {
        op = IR_ADD;                    /* order dependent: the shaders test those */
        a = pick(g, 0); b = pick(g, 0);
    } else if (op == IR_UDIV || op == IR_UREM) {
        a = pick(g, 0);                 /* never divide by zero: the result is unspecified */
        int one = emit(g, IR_CONST, 0, 0, 0, 1, 0);
        int divisor = pick(g, 0);
        if (rnd() % 2) divisor = emit(g, IR_SHR, divisor, emit(g, IR_CONST, 0, 0, 0, rnd() % 32, 0), 0, 0, 0);
        b = emit(g, IR_OR, divisor, one, 0, 0, 0);
    } else if (op >= IR_FLOOR && op <= IR_FRACT) {
        a = pick(g, 1); result = 1;
    } else if (op >= IR_SQRT && op <= IR_POW) {
        op = IR_ADD;                    /* approximate: math_test checks those */
        a = pick(g, 0); b = pick(g, 0);
    } else if (op == IR_FLT || op == IR_FEQ) {
        a = pick(g, 1); b = rnd() % 8 ? pick(g, 1) : a;
    } else if (op == IR_LOAD) {
        a = pick(g, 0);                 /* from buffer 0, as imm stays 0 */
    } else if (op == IR_VAR) {
        result = rnd() % 2; a = pick(g, result);
    } else if (op == IR_SELECT) {
        result = rnd() % 2;
        a = pick(g, result); b = pick(g, result); c = pick(g, 0);
    } else {
        a = pick(g, 0); b = pick(g, 0);
    }
    emit(g, op, a, b, c, imm, result);
}

/* Assign to some earlier variable, if one is visible. */
static void store(gen *g)
{
    int first = (int)(rnd() % g->count);
    for (int k = 0; k < g->count; k++) {
        int v = g->visible[(first + k) % g->count];
        if (g->p->inst[v].op != IR_VAR || g->locked[v]) continue;
        emit(g, IR_STORE, v, pick(g, g->is_float[v]), 0, 0, 0);
        return;
    }
}

/* A condition that differs between channels more often than not. */
static int condition(gen *g)
{
    int bit = emit(g, IR_CONST, 0, 0, 0, 1u << rnd() % 5, 0);
    int some = emit(g, IR_AND, rnd() % 2 ? 0 : pick(g, 0), bit, 0, 0, 0);
    return some;
}

static void block(gen *g, int depth, int loops);

static void if_block(gen *g, int depth, int loops)
{
    emit(g, IR_IF, condition(g), 0, 0, 0, 0);
    int scope = g->count;
    block(g, depth + 1, loops);
    g->count = scope;
    if (rnd() % 2) {
        emit(g, IR_ELSE, 0, 0, 0, 0, 0);
        block(g, depth + 1, loops);
        g->count = scope;
    }
    emit(g, IR_ENDIF, 0, 0, 0, 0, 0);
}

/* A counted loop: counter from 0 to a limit of at most 7, sometimes with a
 * second, data-dependent way out. */
static void loop_block(gen *g, int depth, int loops)
{
    int seven = emit(g, IR_CONST, 0, 0, 0, 7, 0);
    int limit = rnd() % 2 ? emit(g, IR_AND, 0, seven, 0, 0, 0)          /* varies by channel */
                          : emit(g, IR_CONST, 0, 0, 0, rnd() % 6, 0);
    int zero = emit(g, IR_CONST, 0, 0, 0, 0, 0);
    int one = emit(g, IR_CONST, 0, 0, 0, 1, 0);
    int counter = emit(g, IR_VAR, zero, 0, 0, 0, 0);
    g->locked[counter] = 1;

    emit(g, IR_LOOP, 0, 0, 0, 0, 0);
    int scope = g->count;
    int done = emit(g, IR_IEQ, counter, limit, 0, 0, 0);
    emit(g, IR_BREAK_IF, done, 0, 0, 0, 0);
    int next = emit(g, IR_ADD, counter, one, 0, 0, 0);
    emit(g, IR_STORE, counter, next, 0, 0, 0);
    block(g, depth + 1, loops + 1);
    if (rnd() % 4 == 0 && g->p->count < IR_MAX - 24) {
        if (rnd() % 2) {                                /* a break nested in an if */
            emit(g, IR_IF, condition(g), 0, 0, 0, 0);
            int inner = g->count;
            emit(g, IR_BREAK_IF, condition(g), 0, 0, 0, 0);
            g->count = inner;
            emit(g, IR_ENDIF, 0, 0, 0, 0, 0);
        } else {
            emit(g, IR_BREAK_IF, condition(g), 0, 0, 0, 0);
        }
        store(g);
    }
    g->count = scope;
    emit(g, IR_ENDLOOP, 0, 0, 0, 0, 0);
}

static void block(gen *g, int depth, int loops)
{
    int length = 1 + rnd() % (depth ? 6 : 24);
    for (int s = 0; s < length && g->p->count < IR_MAX - 40; s++) {
        unsigned what = rnd() % 12;
        if (what == 0 && depth < 3) if_block(g, depth, loops);
        else if (what == 1 && depth < 3 && loops < 2) loop_block(g, depth, loops);
        else if (what < 5) store(g);
        else operation(g);
    }
}

static void generate(ir_program *p)
{
    static gen g;
    memset(&g, 0, sizeof g);
    g.p = p;
    p->count = 0;
    emit(&g, IR_ID, 0, 0, 0, 0, 0);
    int seed = emit(&g, IR_CONST, 0, 0, 0, rnd(), 0);
    emit(&g, IR_U2F, 0, 0, 0, 0, 1);
    int vars[2];
    for (int i = 0; i < 2; i++) vars[i] = emit(&g, IR_VAR, i ? seed : 0, 0, 0, 0, 0);

    block(&g, 0, 0);

    /* the result depends on what the control flow did to the variables */
    int mixed = emit(&g, IR_XOR, vars[0], vars[1], 0, 0, 0);
    emit(&g, IR_ADD, mixed, pick(&g, 0), 0, 0, 0);
}

static int is_nan(uint32_t v) { return (v & 0x7F800000u) == 0x7F800000u && (v & 0x007FFFFFu); }

int main(int argc, char **argv)
{
    int programs = 100, submit = 0, numbers = 0, wide = 0;
    state = 1;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--submit")) submit = 1;
        else if (!strcmp(argv[i], "--spill")) gen75_test_registers = 3;
        else if (!strcmp(argv[i], "--wide")) wide = 1;  /* one SIMD16 workgroup */
        else if (numbers++ == 0) programs = atoi(argv[i]);
        else {                          /* spread, so neighbouring seeds differ */
            state = (uint32_t)strtoul(argv[i], NULL, 0) * 0x9E3779B9u;
            if (!state) state = 1;
        }
    }

    static hsw_device dev;
    static gen75_compute c;
    static ir_program p;
    static uint32_t code[GEN75_KERNEL_DWORDS];
    if (submit && (hsw_open(&dev) || gen75_compute_init(&c, &dev))) return 1;

    static uint32_t input[IR_INPUT_DWORDS];
    for (int i = 0; i < IR_INPUT_DWORDS; i++) input[i] = i * 0x9E3779B9u + 12345;
    if (submit) memcpy(c.in, input, sizeof input);

    int reads = 0, failed = 0, ifs = 0, elses = 0, loops = 0, breaks = 0, nested = 0;
    for (int t = 0; t < programs; t++) {
        uint32_t seed = state;
        generate(&p);
        if (wide) p.local[0] = 1000, p.local[1] = p.local[2] = 1;   /* partial last thread */
        const uint32_t invocations = wide ? 1000 : GROUPS * GEN75_LOCAL_SIZE;
        for (int n = 0, depth = 0; n < p.count; n++) {       /* what got covered */
            ir_op op = p.inst[n].op;
            if (op == IR_IF || op == IR_LOOP) nested += depth++ > 0;
            else if (op == IR_ENDIF || op == IR_ENDLOOP) depth--;
            reads += op == IR_LOAD; ifs += op == IR_IF; elses += op == IR_ELSE; loops += op == IR_LOOP; breaks += op == IR_BREAK_IF;
        }
        if (!submit) {
            if (gen75_compile(&p, (const gen75_buffer[IR_BUFFERS]){ { 0, IR_INPUT_DWORDS }, { 0, IR_OUTPUT_DWORDS } }, code)) { printf("seed %u: did not compile\n", seed); return 1; }
            continue;
        }
        memset(c.out, 0, invocations * 4);
        if (gen75_dispatch(&c, wide ? 1 : GROUPS, &p)) return 1;    /* stop at the first GPU error */
        for (uint32_t id = 0; id < invocations; id++) {
            uint32_t want = ir_eval(&p, id, input, NULL);
            if (c.out[id] != want && !(is_nan(c.out[id]) && is_nan(want))) {
                if (failed < 10)
                    printf("seed %u (%d instructions): id %u gave %08X, expected %08X\n",
                           seed, p.count, id, c.out[id], want);
                failed++;
                break;
            }
        }
    }
    printf("covered: %d if, %d else, %d loops, %d breaks, %d nested blocks, %d reads\n",
           ifs, elses, loops, breaks, nested, reads);
    printf("%d programs %s, %d failed\n", programs, submit ? "run on the GPU" : "compiled only", failed);
    return failed != 0;
}
