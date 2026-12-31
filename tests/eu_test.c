/* The encoder must reproduce instructions emitted by Intel's compiler on real
 * hardware. Runs on any PC: no GPU access. */
#include <stdio.h>
#include <string.h>
#include "../src/hw/gen75/eu.h"

static int failures;

static void expect(const char *name, const uint32_t *got, uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    const uint32_t want[4] = { a, b, c, d };
    if (!memcmp(got, want, sizeof want)) return;
    printf("FAIL %s: %08X %08X %08X %08X\n", name, got[0], got[1], got[2], got[3]);
    failures++;
}

int main(void)
{
    uint32_t o[4];
    eu_alu(o, EU_AND, EU_SIMD8, EU_ALL_CHANNELS, 10, 0, eu_scalar(1, 0), eu_imm(0xFFFFFC00));
    expect("and(8) g10 r1.0 imm", o, 0x00600205, 0x21400C21, 0x00000020, 0xFFFFFC00);
    eu_stateless_write8(o, 4);
    expect("stateless write", o, 0x0C600031, 0x20000C20, 0x008D0080, 0x060A6EFF);
    eu_stateless_read8(o, 7, 4);
    expect("stateless read", o, 0x0C600031, 0x20E00C21, 0x008D0080, 0x04186EFF);
    eu_stateless_write16(o, 9);
    expect("stateless write, SIMD16", o, 0x0C800031, 0x20000D28, 0x008D0120, 0x0A0A5EFF);
    eu_thread_end(o, 127);
    expect("thread end", o, 0x07600031, 0x20000C20, 0x008D0FE0, 0x82000010);
    eu_rt_write8_eot(o);
    expect("render target write", o, 0x05600032, 0x20000C20, 0x008D0F80, 0x88031401);

    eu_if(o, 16, 17);
    expect("if", o, 0x00610022, 0, 0, 0x00110010);
    eu_else(o, 3);
    expect("else", o, 0x00600024, 0, 0, 0x00000003);
    eu_endif(o);
    expect("endif", o, 0x00600025, 0, 0, 0x00000002);
    eu_break(o, 7, 7);
    expect("break", o, 0x00610028, 0x00001C00, 0x00001400, 0x00070007);
    eu_while(o, -9);
    expect("while", o, 0x00600027, 0, 0, 0x0000FFF7);

    printf(failures ? "%d failure(s)\n" : "eu encoder: all passed\n", failures);
    return failures != 0;
}
