/* Compile GLSL compute shaders (through SPIR-V) and compare what they compute
 * with the same function written in C.
 * usage: spirv_test.exe [--submit]   (run from the build directory or root) */
#include <stdio.h>
#include <string.h>
#include "../src/compiler/spirv_ir.h"
#include "../src/hw/gen75/compute.h"

#define GROUPS 128
#define INVOCATIONS (GROUPS * GEN75_LOCAL_SIZE)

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

static const struct { const char *name; uint32_t (*reference)(uint32_t); } tests[] = {
    { "arithmetic", arithmetic }, { "collatz", collatz }, { "primes", primes } };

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
            printf("%-12s not translated: %s\n", tests[t].name, error);
            failed++;
            continue;
        }
        if (gen75_compile(&p, (gen75_buffer){ 0, IR_INPUT_DWORDS }, (gen75_buffer){ 0, IR_OUTPUT_DWORDS }, code)) {
            printf("%-12s did not compile\n", tests[t].name);
            failed++;
            continue;
        }

        /* interpret offline, or run on the GPU */
        memset(output, 0xFF, sizeof output);
        if (submit) {
            memcpy(c.in, input, sizeof input);
            memset(c.out, 0xFF, INVOCATIONS * 4);
            if (gen75_dispatch(&c, GROUPS, &p)) return 1;
            memcpy(output, c.out, INVOCATIONS * 4);
        } else {
            for (uint32_t id = 0; id < INVOCATIONS; id++) ir_eval(&p, id, input, output);
        }
        int wrong = 0;
        for (uint32_t id = 0; id < INVOCATIONS; id++) wrong += output[id] != tests[t].reference(id);
        printf("%-12s %3d IR instructions, %d values %s, %d wrong\n", tests[t].name, p.count,
               INVOCATIONS, submit ? "on the GPU" : "interpreted", wrong);
        failed += wrong != 0;
    }
    return failed != 0;
}
