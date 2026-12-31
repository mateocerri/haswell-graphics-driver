/* Compile GLSL compute shaders (through SPIR-V) and compare what they compute
 * with the same function written in C.
 * usage: spirv_test.exe [--submit]   (run from the build directory or root) */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../src/compiler/spirv_ir.h"
#include "../src/hw/gen75/compute.h"


static uint32_t input[IR_INPUT_DWORDS];

static uint32_t arithmetic(uint32_t id)
{
    uint32_t v = input[id & 255];
    int32_t s = (int32_t)(v - 1000u);
    uint32_t r = v * 2654435761u + (v >> 7) - id;
    r ^= s < 0 ? 0x80000000u : 1u;
    r += (id > 100 && (v & 1)) ? 5 : 0;
    return r;
}

static uint32_t collatz(uint32_t id)
{
    uint32_t n = id + 1, steps = 0;
    while (n != 1) {
        n = n & 1 ? n * 3 + 1 : n >> 1;
        if (++steps >= 1000) break;
    }
    return steps;
}

static uint32_t primes(uint32_t id)
{
    for (uint32_t d = 2; d * d <= id; d++)
        if (id % d == 0) return 0;
    return id > 1;
}

static uint32_t grid_of(uint32_t at, uint32_t sx, uint32_t sy, uint32_t sz)
{
    uint32_t x = at % (3 * sx), y = at / (3 * sx) % (2 * sy), z = at / (6 * sx * sy);
    uint32_t lx = x % sx, ly = y % sy, lz = z % sz;
    return lx + 10 * ly + 100 * lz + 1000 * (x / sx) + 10000 * (y / sy) + 100000 * (z / sz) +
           1000000 * (lx + sx * (ly + sy * lz));
}

static uint32_t grid(uint32_t at) { return grid_of(at, 5, 3, 3); }
static uint32_t grid_wide(uint32_t at) { return grid_of(at, 13, 9, 7); }

static uint32_t full(uint32_t at)
{
    uint32_t x = at % 64, y = at / 64;
    return input[(x % 32 + 32 * y) & 255] + x / 32;
}

static uint32_t math_reference(uint32_t id, uint32_t v)
{
    int32_t s = (int32_t)v;
    float a = (float)((int)(v >> 16) - 32768) * 0.25f;
    float b = (id & 7) == 0 ? a : (float)((int)(v & 0xffff) - 32768) * 0.5f;
    float c = a - b, abs_a = a < 0 ? -a : a, low = b < 100 ? b : 100, m = abs_a > low ? abs_a : low;
    uint32_t r = (uint32_t)(c < 0 ? 0 : c > 5000 ? 5000 : c);
    r = r * 31 + (uint32_t)(int32_t)m;
    r = r * 31 + (uint32_t)(int32_t)-c;
    r = r * 31 + (a < b ? 1 : 0) + (a >= b ? 2 : 0) + (a != b ? 4 : 0) + (a <= b ? 8 : 0) + (a > b ? 16 : 0) +
        (a == b ? 32 : 0);
    r = r * 31 + (uint32_t)(s >> (id & 31));
    r = r * 31 + (s < 0 ? 0u - v : v) + (0u - v);
    r = r * 31 + (uint32_t)(s < -7 ? s : -7) + (uint32_t)(s < -1000 ? -1000 : s > 1000 ? 1000 : s);
    r = r * 31 + (v > 1000 ? v : 1000) + (v < 5 ? 5 : v > 77 ? 77 : v);
    return r;
}

static uint32_t math(uint32_t at) { return math_reference(at, input[at & 255]); }

static uint32_t divide_reference(uint32_t id, uint32_t v)
{
    int32_t s = (int32_t)v, d = (int32_t)(id & 31) - 16;
    if (!d) d = 7;
    float a = (float)((int)(v >> 16) - 32768) * 0.25f, n = (float)id;
    /* 64 bits, so that INT_MIN / -1 is defined; SPIR-V % takes the sign of d */
    int64_t q = (int64_t)s / d, m = (int64_t)s % d;
    if (m && ((m < 0) != (d < 0))) m += d;
    uint32_t r = v / (id + 1) + v % (id + 3);
    r = r * 31 + v / (v >> 20 | 1);
    r = r * 31 + (uint32_t)q;
    r = r * 31 + (uint32_t)m;
    r = r * 31 + (uint32_t)(int32_t)floorf(a) + (uint32_t)(int32_t)ceilf(a) * 3;
    r = r * 31 + (uint32_t)(int32_t)truncf(a) + (uint32_t)(int32_t)rintf(a) * 3;
    r = r * 31 + (uint32_t)((a - floorf(a)) * 4) + (uint32_t)(int32_t)(a / 8) * 5 +
        (uint32_t)((a - 4 * floorf(a / 4)) * 4);
    r = r * 31 + (uint32_t)(sqrtf(n * n) + 0.5f);
    r = r * 31 + (uint32_t)(int32_t)(a + (16 - a) * 0.25f) + (a >= 0) + (uint32_t)((a > 0) - (a < 0)) * 7;
    r = r * 31 + (uint32_t)((s > 0) - (s < 0)) + (uint32_t)(int32_t)(a * 4 + n);
    return r;
}
static uint32_t divide(uint32_t at) { return divide_reference(at, input[at & 255]); }

/* groups: the dispatch; values: how many results the shader writes */
static const struct { const char *name; uint32_t (*reference)(uint32_t); UINT groups[3], values; } tests[] = {
    { "arithmetic", arithmetic, { 128, 1, 1 }, 1024 }, { "collatz", collatz, { 128, 1, 1 }, 1024 },
    { "primes", primes, { 128, 1, 1 }, 1024 }, { "grid", grid, { 3, 2, 2 }, 540 },
    { "full", full, { 2, 1, 1 }, 1024 }, { "math", math, { 16, 1, 1 }, 1024 },
    { "collatz_wide", collatz, { 1, 1, 1 }, 1024 }, { "math_wide", math, { 1, 1, 1 }, 1024 },
    { "grid_wide", grid_wide, { 3, 2, 2 }, 9828 },
    { "divide", divide, { 16, 1, 1 }, 1024 }, { "divide_wide", divide, { 1, 1, 1 }, 1024 } };

static void interpret(const ir_program *p, const UINT groups[3], uint32_t *output)
{
    uint32_t ids[9];
    for (ids[8] = 0; ids[8] < groups[2]; ids[8]++)
    for (ids[7] = 0; ids[7] < groups[1]; ids[7]++)
    for (ids[6] = 0; ids[6] < groups[0]; ids[6]++)
    for (ids[5] = 0; ids[5] < ir_local(p, 2); ids[5]++)
    for (ids[4] = 0; ids[4] < ir_local(p, 1); ids[4]++)
    for (ids[3] = 0; ids[3] < ir_local(p, 0); ids[3]++) {
        for (int axis = 0; axis < 3; axis++) ids[axis] = ids[6 + axis] * ir_local(p, axis) + ids[3 + axis];
        const ir_memory memory = { { input, output }, { IR_INPUT_DWORDS, IR_OUTPUT_DWORDS } };
        ir_eval_at(p, ids, &memory);
    }
}

static size_t load_spirv(const char *name, uint32_t *words, size_t max)
{
    char path[260];
    snprintf(path, sizeof path, "%s\\%s.spv", SHADER_DIR, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 0; }
    size_t n = fread(words, 4, max, f);
    fclose(f);
    return n;
}

int main(int argc, char **argv)
{
    int submit = argc > 1 && !strcmp(argv[1], "--submit");
    static uint32_t words[16384], code[GEN75_KERNEL_DWORDS], output[IR_OUTPUT_DWORDS];
    static ir_program p;
    static hsw_device dev;
    static gen75_compute c;
    for (int i = 0; i < IR_INPUT_DWORDS; i++) input[i] = i * 0x9E3779B9u + 12345;
    if (submit && (hsw_open(&dev) || gen75_compute_init(&c, &dev))) return 1;

    int failed = 0;
    for (size_t t = 0; t < sizeof tests / sizeof tests[0]; t++) {
        char error[128] = "";
        size_t n = load_spirv(tests[t].name, words, sizeof words / 4);
        if (!n || spirv_to_ir(words, n, &p, error, sizeof error)) {
            printf("%-13s not translated: %s\n", tests[t].name, error);
            failed++;
            continue;
        }
        if (gen75_compile(&p, (const gen75_buffer[IR_BUFFERS]){ { 0, IR_INPUT_DWORDS }, { 0, IR_OUTPUT_DWORDS } }, code)) {
            printf("%-13s did not compile\n", tests[t].name);
            failed++;
            continue;
        }

        /* interpret offline, or run on the GPU */
        memset(output, 0xFF, sizeof output);
        if (submit) {
            memcpy(c.in, input, sizeof input);
            memset(c.out, 0xFF, sizeof output);
            const gen75_buffer buffers[IR_BUFFERS] = {
                { (uint32_t)((char *)c.in - (char *)c.bo.cpu), IR_INPUT_DWORDS },
                { (uint32_t)((char *)c.out - (char *)c.bo.cpu), IR_OUTPUT_DWORDS } };
            if (gen75_run(&c, tests[t].groups, &p, buffers)) return 1;
            memcpy(output, c.out, sizeof output);
        } else {
            interpret(&p, tests[t].groups, output);
        }
        int wrong = 0;
        for (uint32_t id = 0; id < tests[t].values; id++) wrong += output[id] != tests[t].reference(id);
        for (uint32_t id = tests[t].values; id < IR_OUTPUT_DWORDS; id++) wrong += output[id] != ~0u;
        printf("SIMD%-2u %-13s %3d IR instructions, %d values %s, %d wrong\n", gen75_simd(&p), tests[t].name, p.count,
               (int)tests[t].values, submit ? "on the GPU" : "interpreted", wrong);
        failed += wrong != 0;
    }
    return failed != 0;
}
