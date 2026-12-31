/* Compile GLSL compute shaders (through SPIR-V) and compare what they compute
 * with the same function written in C.
 * usage: spirv_test.exe [--submit] [name]   (run from the build directory or root) */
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


/* shared.comp: four rounds of s[l] += s[l + 1], which leaves binomial weights */
static uint32_t shared_reference(uint32_t id, uint32_t size)
{
    static const uint32_t weight[5] = { 1, 4, 6, 4, 1 };
    uint32_t first = id / size * size, sum = 0;
    for (uint32_t j = 0; j < 5; j++) sum += weight[j] * ((first + (id - first + j) % size) * 3 + 1);
    return sum;
}

static uint32_t shared_one(uint32_t id) { return shared_reference(id, 8); }
static uint32_t shared_64(uint32_t id) { return shared_reference(id, 64); }
static uint32_t shared_wide(uint32_t id) { return shared_reference(id, 1024); }

/* atomics.comp, over the whole output buffer: ~0 where it writes nothing */
static uint32_t atomics_reference(uint32_t at, uint32_t groups, uint32_t size)
{
    uint32_t total = groups * size;
    if (at < groups * 8) {
        uint32_t sum = 0, low = ~0u, high = 0, bits = 0, parity = 0, ids = 0;
        int32_t smallest = 0x7fffffff, largest = -0x7fffffff;
        for (uint32_t l = 0; l < size; l++) {
            uint32_t v = input[(at / 8 * size + l) & 255];
            sum += v; parity ^= v; bits |= 1u << (l & 31); ids += l;
            if (v < low) low = v;
            if (v > high) high = v;
            if ((int32_t)v < smallest) smallest = (int32_t)v;
            if ((int32_t)v > largest) largest = (int32_t)v;
        }
        const uint32_t r[8] = { sum, low, high, bits, parity, (uint32_t)smallest, (uint32_t)largest, ids };
        return r[at % 8];
    }
    /* the buffer starts as all ones, which is the first ticket */
    if (at == 1024) return total - 1;
    if (at == 1025) return total * (total - 1) / 2 - 1;
    if (at >= 2048 && at < 3072 && (at == 3071 || at - 2048 < total - 1)) return 0;
    return ~0u;
}

static uint32_t atomics(uint32_t at) { return atomics_reference(at, 4, 64); }
static uint32_t atomics_wide(uint32_t at) { return atomics_reference(at, 1, 1024); }

/* vectors.comp, one dword of the output: eight per invocation */
static uint32_t vectors_reference(uint32_t at, uint32_t size)
{
    uint32_t id = at / 8, l = id % size, v[4], w[4], sum[4], pick[4], t[4];
    const uint32_t add[4] = { id, id * 2, 5, id >> 1 }, k[4] = { 1, 10, 100, 1000 };
    int greater = 0, below = 1;

    for (int c = 0; c < 4; c++) {
        v[c] = input[(id & 63) * 4 + c];
        w[c] = input[((id + 7) & 63) * 4 + 3 - c];
        sum[c] = (v[c] + w[c] * 3) ^ add[c];
        pick[c] = v[c] > w[c] ? w[c] : sum[c];
        greater |= v[c] > w[c];
        if (c < 2) below &= v[c] < w[c];
        t[c] = sum[c];
    }
    float f[3], g[3];
    for (int c = 0; c < 3; c++) f[c] = (float)(v[c] & 15), g[c] = (float)(w[c] & 15);
    t[id & 3] = 99;
    uint32_t next = id - l + (l + 1) % size, y = (1 + (id & 3) * v[1]) ^ pick[2];

    switch (at % 8) {
    case 0: case 1: case 2: return pick[at % 8];
    case 3:
        return ir_from_float((f[0] * g[0] + f[1] * g[1] + f[2] * g[2]) * 1000 + (f[1] * g[2] - f[2] * g[1]) * 100 +
                             (f[2] * g[0] - f[0] * g[2]) * 10 + (f[0] * g[1] - f[1] * g[0]));
    case 4: return input[(next & 63) * 4] + input[(next & 63) * 4 + 3];
    case 5: return (uint32_t)greater + (below ? 2 : 0) + (uint32_t)(f[0] * 2 + 2) + t[0] + t[1] + t[2] + t[3] +
                   t[(id + 1) & 3] * 7;
    case 6: return (id & 3) * v[0] + y;
    default: return v[id & 3] + w[id & 3] + k[(id >> 2) & 3];
    }
}

static uint32_t vectors(uint32_t at) { return vectors_reference(at, 64); }
static uint32_t vectors_wide(uint32_t at) { return vectors_reference(at, 1024); }

/* calls.comp */
static uint32_t calls_pairs(uint32_t n)
{
    uint32_t count = 0;
    for (uint32_t a = 0; a < 8; a++) {
        if (a == (n & 7)) continue;
        for (uint32_t b = 0; b < 8; b++) {
            if (b > a) break;
            if ((a + b) & 1) continue;
            if (a * b > n) return count + 1000;
            count = (count * 3 + b) & 0xFFFF;
        }
        count += 1;
    }
    return count;
}

static uint32_t calls(uint32_t id)
{
    uint32_t v = input[id & 255], of = (v & 7) + 2, multiple = 0, found = 0, low = v & 0xFFFF, sum = id, k = 0, odd = 0;
    if ((id & 15) == 7) return id;
    for (uint32_t m = id; m < id + 32 && !found; m++)
        if (m % of == 0) multiple = m, found = 1;
    sum += low;
    do {
        k++;
        if (k & 1) odd += k;
    } while (k < (v & 15));
    return calls_pairs(v & 63) * 3 + multiple + sum * 5 + low + odd * 100000;
}

/* matrices.comp, one dword of the output: sixteen per invocation */
static uint32_t matrices_reference(uint32_t at, uint32_t size)
{
    static const uint32_t primes[8] = { 2, 3, 5, 7, 11, 13, 17, 19 };
    uint32_t id = at / 16, x[4], y[4], a[3][3], b[2][3];
    for (int c = 0; c < 4; c++) {
        x[c] = input[(id & 63) * 4 + c] & 7;
        y[c] = input[((id + 1) & 63) * 4 + c] & 7;
    }
    for (int r = 0; r < 3; r++) a[0][r] = x[r], a[1][r] = y[r];
    a[2][0] = x[3], a[2][1] = y[3], a[2][2] = 1;
    b[0][0] = y[0], b[0][1] = y[1], b[0][2] = y[3];
    b[1][0] = x[2], b[1][1] = x[3], b[1][2] = x[1];

    uint32_t product[2][3] = { { 0 } }, across[3] = { 0 }, along[3] = { 0 };
    for (int m = 0; m < 3; m++)
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 2; c++) product[c][r] += a[m][r] * b[c][m];
            across[r] += a[m][r] * x[3 - m];
            along[r] += y[2 - m] * a[r][m];
        }
    uint32_t table[16], k = id & 3;
    for (uint32_t j = 0; j < 16; j++) table[j] = j * x[0] + y[1];
    table[id & 15] += 100;
    uint32_t chosen = x[1] & 3, seen = id + (((y[0] + (id & 1)) & 3) == (y[0] & 3) ? 7 : 0);
    uint32_t counter = 3 + primes[id & 7] + primes[x[3] & 7];

    switch (at % 16) {
    case 0: return product[0][0] + product[0][1] * 256 + product[1][2] * 65536;
    case 1: return across[0] + across[1] * 256 + across[2] * 65536;
    case 2: return along[0] + along[1] * 256 + along[2] * 65536;
    case 3: return 2 * a[1][0] + 2 * a[0][2] * 256;
    case 4: return x[0] * y[2] + x[1] * y[2] * 256 + x[0] * y[3] * 65536;
    case 5: return table[(id >> 1) & 15];
    case 6: return chosen + x[2] + chosen * 3 * 100 + id * 10000;
    case 7: return seen + counter * 10000;
    case 8: {           /* the matrix of this group's invocation k */
        uint32_t other = id - id % size + k, m[3][3];
        for (int r = 0; r < 3; r++) {
            m[0][r] = input[(other & 63) * 4 + r] & 7;
            m[1][r] = input[((other + 1) & 63) * 4 + r] & 7;
        }
        m[2][0] = input[(other & 63) * 4 + 3] & 7;
        m[2][1] = input[((other + 1) & 63) * 4 + 3] & 7;
        m[2][2] = 1;
        return m[x[0] % 3][y[1] % 3];
    }
    case 9: return ((id >> 2) & 3) * 201;
    default: return ~0u;
    }
}

static uint32_t matrices(uint32_t at) { return matrices_reference(at, 64); }
static uint32_t matrices_wide(uint32_t at) { return matrices_reference(at, 1024); }

/* switch.comp */
static uint32_t switches(uint32_t id)
{
    uint32_t v = input[id & 255], sum = 0;
    for (uint32_t k = 0; k < 8; k++) {
        switch ((v + k) % 7) {
        case 0:
            sum += 1;
            /* falls through */
        case 1:
            sum += 10;
            break;
        default:
            sum += 100;
            break;
        case 2:
        case 3:
            continue;
        case 4:
            if (!(k & 1)) sum += 1000;
            else {
                if (!(id & 1)) continue;
                sum += 5;
            }
            sum += 2;
            break;
        }
        sum += 10000;
    }
    return sum * 1000 + ((v & 3) == 0 ? 7 : (v & 3) == 1 ? 100 : v);
}

/* groups: the dispatch; values: how many results the shader writes */
static const struct { const char *name; uint32_t (*reference)(uint32_t); UINT groups[3], values; } tests[] = {
    { "vectors", vectors, { 16, 1, 1 }, 8192 }, { "vectors_wide", vectors_wide, { 1, 1, 1 }, 8192 },
    { "matrices", matrices, { 16, 1, 1 }, 16384 }, { "matrices_wide", matrices_wide, { 1, 1, 1 }, 16384 },
    { "switch", switches, { 16, 1, 1 }, 1024 }, { "switch_wide", switches, { 1, 1, 1 }, 1024 },
    { "calls", calls, { 16, 1, 1 }, 1024 }, { "calls_wide", calls, { 1, 1, 1 }, 1024 },
    { "shared_one", shared_one, { 1, 1, 1 }, 8 }, { "shared", shared_64, { 128, 1, 1 }, 8192 },
    { "shared_wide", shared_wide, { 16, 1, 1 }, 16384 }, { "atomics", atomics, { 4, 1, 1 }, 65536 },
    { "atomics_wide", atomics_wide, { 1, 1, 1 }, 65536 },
    { "arithmetic", arithmetic, { 128, 1, 1 }, 1024 }, { "collatz", collatz, { 128, 1, 1 }, 1024 },
    { "primes", primes, { 128, 1, 1 }, 1024 }, { "grid", grid, { 3, 2, 2 }, 540 },
    { "full", full, { 2, 1, 1 }, 1024 }, { "math", math, { 16, 1, 1 }, 1024 },
    { "collatz_wide", collatz, { 1, 1, 1 }, 1024 }, { "math_wide", math, { 1, 1, 1 }, 1024 },
    { "grid_wide", grid_wide, { 3, 2, 2 }, 9828 },
    { "divide", divide, { 16, 1, 1 }, 1024 }, { "divide_wide", divide, { 1, 1, 1 }, 1024 } };

static int interpret(const ir_program *p, const UINT groups[3], uint32_t *output)
{
    const ir_memory memory = { { input, output }, { IR_INPUT_DWORDS, IR_OUTPUT_DWORDS } };
    uint32_t group[3];
    for (group[2] = 0; group[2] < groups[2]; group[2]++)
    for (group[1] = 0; group[1] < groups[1]; group[1]++)
    for (group[0] = 0; group[0] < groups[0]; group[0]++)
        if (ir_eval_group(p, group, memory)) return 1;
    return 0;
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
    int submit = 0;
    const char *only = NULL;                /* run just the tests with this name */
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--submit")) submit = 1;
        else only = argv[i];
    static uint32_t words[16384], code[GEN75_KERNEL_DWORDS], output[IR_OUTPUT_DWORDS];
    static ir_program p;
    static hsw_device dev;
    static gen75_compute c;
    for (int i = 0; i < IR_INPUT_DWORDS; i++) input[i] = i * 0x9E3779B9u + 12345;
    if (submit && (hsw_open(&dev) || gen75_compute_init(&c, &dev))) return 1;

    int failed = 0;
    for (size_t t = 0; t < sizeof tests / sizeof tests[0]; t++) {
        char error[128] = "";
        if (only && strcmp(only, tests[t].name)) continue;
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
            if (interpret(&p, tests[t].groups, output)) return 1;
        }
        int wrong = 0;
        for (uint32_t id = 0; id < tests[t].values; id++) {
            if (output[id] != tests[t].reference(id) && wrong < 12)
                printf("  at %u: got %u, expected %u\n", id, output[id], tests[t].reference(id));
            wrong += output[id] != tests[t].reference(id);
        }
        for (uint32_t id = tests[t].values; id < IR_OUTPUT_DWORDS; id++) wrong += output[id] != ~0u;
        printf("SIMD%-2u %-13s %3d IR instructions, %d values %s, %d wrong\n", gen75_simd(&p), tests[t].name, p.count,
               (int)tests[t].values, submit ? "on the GPU" : "interpreted", wrong);
        failed += wrong != 0;
    }
    return failed != 0;
}
