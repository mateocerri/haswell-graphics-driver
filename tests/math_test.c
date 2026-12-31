/* Measure the error of the hardware's approximate float functions against the C
 * library, and compare it with what Vulkan allows.
 * usage: math_test.exe --submit */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../src/hw/gen75/compute.h"

#define COUNT 16384

static float as_float(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t as_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

/* units in the last place of the exact result */
static double ulps(float got, double want)
{
    int e;
    frexp(want, &e);
    return fabs((double)got - want) / ldexp(1.0, (e < -125 ? -125 : e) - 24);
}

static double exact(ir_op op, double a, double b)
{
    switch (op) {
    case IR_SQRT: return sqrt(a);
    case IR_RSQ:  return 1 / sqrt(a);
    case IR_INV:  return 1 / a;
    case IR_LOG2: return log2(a);
    case IR_EXP2: return exp2(a);
    case IR_SIN:  return sin(a);
    case IR_COS:  return cos(a);
    default:      return pow(a, b);
    }
}

/* Inputs: magnitudes spread over many exponents, within each function's domain. */
static float sample(ir_op op, int which)
{
    float unit = (float)rand() / RAND_MAX;
    switch (op) {
    case IR_EXP2: return unit * 60 - 30;
    case IR_SIN: case IR_COS: return (unit * 2 - 1) * 3.14159265f;
    case IR_POW:  return which ? unit * 8 - 4 : unit * 16 + 0.01f;
    case IR_INV:  return (rand() & 1 ? -1.0f : 1.0f) * ldexpf(1 + unit, rand() % 60 - 30);
    default:      return ldexpf(1 + unit, rand() % 60 - 30);
    }
}

int main(int argc, char **argv)
{
    static const struct { ir_op op; const char *name; double allowed; int absolute; } tests[] = {
        /* allowed: ULPs, or an absolute error for sin and cos (Vulkan appendix).
         * Vulkan gives pow no number of its own; 64 is our own bound. */
        { IR_INV, "1/x", 2.5, 0 }, { IR_SQRT, "sqrt", 3, 0 }, { IR_RSQ, "inversesqrt", 2, 0 },
        { IR_LOG2, "log2", 3, 0 }, { IR_EXP2, "exp2", 3, 0 }, { IR_SIN, "sin", 1.0 / 2048, 1 },
        { IR_COS, "cos", 1.0 / 2048, 1 }, { IR_POW, "pow", 64, 0 } };
    static hsw_device dev;
    static gen75_compute c;
    static float x[COUNT], y[COUNT];
    if (argc < 2 || strcmp(argv[1], "--submit")) { printf("usage: math_test.exe --submit\n"); return 0; }
    if (hsw_open(&dev) || gen75_compute_init(&c, &dev)) return 1;

    int failed = 0;
    for (int wide = 0; wide < 2; wide++)
    for (size_t t = 0; t < sizeof tests / sizeof tests[0]; t++) {
        ir_op op = tests[t].op;
        static ir_program p;
        memset(&p, 0, sizeof p);
        if (wide) p.local[0] = 1024;
        /* y[id] = op(x[2 id], x[2 id + 1]) */
        int id = ir_emit(&p, IR_ID, 0, 0, 0);
        int two = ir_emit(&p, IR_ADD, id, id, 0);
        int one = ir_emit(&p, IR_CONST, 0, 0, 1);
        int a = ir_emit(&p, IR_LOAD, two, 0, 0);
        int b = ir_emit(&p, IR_LOAD, ir_emit(&p, IR_ADD, two, one, 0), 0, 0);
        int r = ir_emit(&p, op, a, op == IR_POW ? b : 0, 0);
        ir_emit(&p, IR_WRITE, id, r, 1);

        srand(1000 + (int)t);
        double worst = 0;
        float at = 0;
        const int group = wide ? 1024 : 8;
        const gen75_buffer buffers[IR_BUFFERS] = {
            { (uint32_t)((char *)c.in - (char *)c.bo.cpu), IR_INPUT_DWORDS },
            { (uint32_t)((char *)c.out - (char *)c.bo.cpu), IR_OUTPUT_DWORDS } };
        const UINT grid[3] = { 1, 1, 1 };
        /* the input buffer holds 128 pairs, so only the first 128 ids are used */
        for (int batch = 0; batch < COUNT / 128; batch++) {
            for (int i = 0; i < 128; i++) {
                x[i] = sample(op, 0);
                y[i] = sample(op, 1);
                c.in[2 * i] = as_bits(x[i]);
                c.in[2 * i + 1] = as_bits(y[i]);
            }
            const UINT groups[3] = { (UINT)(wide ? 1 : 128 / group), grid[1], grid[2] };
            if (gen75_run(&c, groups, &p, buffers)) return 1;
            for (int i = 0; i < 128; i++) {
                double want = exact(op, x[i], y[i]);
                float got = as_float(c.out[i]);
                double error = tests[t].absolute ? fabs(got - want) : ulps(got, want);
                /* Vulkan's limits that are not a fixed number, scaled to "allowed" */
                if (op == IR_LOG2 && x[i] >= 0.5f && x[i] <= 2)     /* absolute error below 2^-21 */
                    error = fabs(got - want) * ldexp(3, 21);
                if (op == IR_EXP2) error *= 3 / (3 + 2 * fabs(x[i]));       /* 3 + 2|x| ULP */
                if (error != error || error > worst) worst = error != error ? 1e30 : error, at = x[i];
            }
        }
        int bad = worst > tests[t].allowed;
        printf("SIMD%-2d %-12s worst %-10.3g %s (allowed %.3g)%s\n", wide ? 16 : 8, tests[t].name, worst,
               tests[t].absolute ? "absolute" : "ulp", tests[t].allowed, bad ? "  EXCEEDED" : "");
        if (bad) printf("       at x = %.9g\n", at);
        failed += bad;
    }
    return failed != 0;
}
