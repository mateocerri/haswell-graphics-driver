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

static void check_word(const char *name, uint32_t got, uint32_t want)
{
    if (got == want) return;
    printf("%s: %08X, expected %08X\n", name, got, want);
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
    eu_data_port(o, 16, 0, 9, eu_untyped_descriptor(EU_UNTYPED_WRITE, 16, EU_BTI_STATELESS, 5, 0, 0));
    expect("SIMD16 write by formula", o, 0x0C800031, 0x20000D28, 0x008D0120, 0x0A0A5EFF);
    eu_data_port(o, 8, 7, 4, eu_untyped_descriptor(EU_UNTYPED_READ, 8, EU_BTI_STATELESS, 2, 1, 0));
    expect("SIMD8 read by formula", o, 0x0C600031, 0x20E00C21, 0x008D0080, 0x04186EFF);
    eu_data_port(o, 16, 0, 7, eu_untyped_descriptor(EU_UNTYPED_WRITE, 16, EU_BTI_SHARED, 4, 0, 0));
    expect("shared write", o, 0x0C800031, 0x20000D28, 0x008D00E0, 0x08025EFE);
    eu_data_port(o, 16, 23, 19, eu_untyped_descriptor(EU_UNTYPED_READ, 16, EU_BTI_SHARED, 2, 2, 0));
    expect("shared read", o, 0x0C800031, 0x22E00D29, 0x008D0260, 0x04205EFE);
    eu_data_port(o, 8, 53, 44, eu_untyped_descriptor(EU_UNTYPED_READ, 8, EU_BTI_SHARED, 1, 1, 0));
    expect("shared read, SIMD8", o, 0x0C600031, 0x26A00C21, 0x008D0580, 0x02106EFE);
    eu_data_port(o, 16, 0, 33, eu_untyped_descriptor(EU_UNTYPED_ATOMIC, 16, EU_BTI_STATELESS, 5, 0, 7));
    expect("atomic add", o, 0x0C800031, 0x20000D28, 0x008D0420, 0x0A0887FF);
    check_word("atomic on shared memory", eu_untyped_descriptor(EU_UNTYPED_ATOMIC, 8, EU_BTI_SHARED, 2, 0, 7), 0x040097FE);
    eu_barrier(o, 39);
    expect("barrier", o, 0x03600231, 0x20000C3C, 0x008D04E0, 0x02008004);
    eu_wait(o);
    expect("wait", o, 0x00000230, 0x32000000, 0x00001200, 0);
    eu_memory_fence(o, 39);
    expect("memory fence", o, 0x0A600231, 0x20000C20, 0x008D04E0, 0x0209C000);
    eu_scratch_write(o, 8, 61, 0x7E);
    expect("scratch write", o, 0x0A600031, 0x20000C20, 0x008D07A0, 0x040F007E);
    eu_scratch_read(o, 8, 1, 0x82);
    expect("scratch read", o, 0x0A600231, 0x20200C21, 0x008D0000, 0x021D0082);
    eu_load_shared_index(o);
    expect("shared memory slot", o, 0x00008201, 0x2E040128, 0x00000002, 0);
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
