#include <stdio.h>
#include "snapshot.h"

static size_t load(const char *kind, UINT64 va, void *out, size_t max)
{
    char path[128];
    snprintf(path, sizeof path, "captures\\bin\\%s_%06llX.bin", kind, va);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("missing %s\n", path); return 0; }
    size_t n = fread(out, 1, max, f);
    fclose(f);
    return n;
}

void *snapshot_ptr(const hsw_snapshot *snap, UINT64 va, UINT64 len)
{
    for (int i = 0; i < snap->count; i++)
        if (va >= snap->bo[i].va && va + len <= snap->bo[i].va + snap->bo[i].size)
            return (char *)snap->bo[i].cpu + (va - snap->bo[i].va);
    return NULL;
}

int snapshot_load(hsw_device *dev, hsw_snapshot *snap)
{
    FILE *m = fopen("captures\\bin\\manifest.txt", "r");
    if (!m) { printf("run capture.exe first\n"); return 1; }
    snap->count = 0;
    UINT64 va, pages;
    UINT cflags, aflags;
    while (snap->count < 64 && fscanf(m, "%llx %llx %x %x", &va, &pages, &cflags, &aflags) == 4) {
        BYTE desc[HSW_DESC_BYTES];
        hsw_bo *bo = &snap->bo[snap->count];
        if (load("desc", va, desc, sizeof desc) != sizeof desc ||
            hsw_bo_create(dev, bo, desc, cflags, aflags, va, pages)) { fclose(m); return 1; }
        load("alloc", va, bo->cpu, (size_t)bo->size);
        snap->count++;
    }
    fclose(m);
    snap->batch = VirtualAlloc(NULL, HSW_BATCH_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    return !load("batch", 0, snap->batch, HSW_BATCH_BYTES);
}

static int need(const hsw_snapshot *snap, int verbose, const char *what, UINT64 va, UINT64 len)
{
    int ok = snapshot_ptr(snap, va, len) != NULL;
    if (verbose || !ok) printf("    %-20s 0x%06llX %s\n", what, va, ok ? "ok" : "NOT ALLOCATED");
    return !ok;
}

int snapshot_check(hsw_snapshot *snap, int verbose)
{
    const UINT32 *b = snap->batch;
    UINT n = HSW_BATCH_BYTES / 4;
    UINT64 surface = 0, instruction = 0;
    int errors = 0;
    snap->batch_bytes = 0;

    for (UINT i = 0; i < n;) {
        UINT32 h = b[i], type = h >> 29, len;
        if (type == 0)
            len = ((h >> 23) & 0x3F) < 0x10 ? 1 : (h & 0x3F) + 2;
        else if (type == 3)
            len = ((h >> 16) == 0x6904 || (h >> 16) == 0x680B) ? 1 : (h & 0xFF) + 2;
        else { printf("  unknown command %08X at +%X\n", h, i * 4); return errors + 1; }
        if (i + len > n) { printf("  command overruns batch\n"); return errors + 1; }
        if (verbose) printf("  +%03X %08X len=%u\n", i * 4, h, len);
        const UINT32 *d = b + i;

        if (type == 0) {
            UINT op = (h >> 23) & 0x3F;
            if (op == 0x0A) {                                         /* MI_BATCH_BUFFER_END */
                snap->batch_bytes = (i + 1) * 4;
                return errors;
            }
            if (op == 0x20) errors += need(snap, verbose, "store data", d[2] & ~3u, 4);
            else if (op == 0x22) {                                    /* MI_LOAD_REGISTER_IMM */
                for (UINT k = 1; verbose && k + 1 < len; k += 2)
                    printf("    register %05X = %08X\n", d[k], d[k + 1]);
            }
            /* MI_NOOP, MI_ARB_CHECK and MI_URB_CLEAR touch no memory. */
            else if (op != 0 && op != 0x05 && op != 0x19) { printf("    unchecked MI command\n"); errors++; }
        } else switch (h >> 16) {
        case 0x6101:                                                  /* STATE_BASE_ADDRESS */
            if (d[2] & 1) {
                surface = d[2] & ~0xFFFu;
                if (surface) errors += need(snap, verbose, "surface state base", surface, 4);
            }
            if (d[5] & 1) {
                instruction = d[5] & ~0xFFFu;
                errors += need(snap, verbose, "instruction base", instruction, 4);
            }
            break;
        case 0x7A00:                                                  /* PIPE_CONTROL */
            if (d[1] & 0xC000) errors += need(snap, verbose, "post-sync write", d[2] & ~7u, 8);
            break;
        case 0x7808:                                                  /* VERTEX_BUFFERS */
            for (UINT k = 1; k + 3 < len; k += 4)
                errors += need(snap, verbose, "vertex buffer", d[k + 1], (UINT64)d[k + 2] - d[k + 1] + 1);
            break;
        case 0x7820:                                                  /* 3DSTATE_PS */
            errors += need(snap, verbose, "pixel shader", instruction + (d[1] & ~0x3Fu), 16);
            break;
        case 0x782A: {                                                /* PS binding table */
            errors += need(snap, verbose, "binding table", surface + d[1], 8);
            const UINT32 *table = snapshot_ptr(snap, surface + d[1], 8);
            for (int k = 0; table && k < 2; k++) {
                UINT64 at = surface + table[k];
                errors += need(snap, verbose, "surface state", at, 32);
                const UINT32 *ss = snapshot_ptr(snap, at, 32);
                if (ss && ss[0] >> 29 != 7) errors += need(snap, verbose, "surface memory", ss[1], 4);
            }
        } break;
        }
        i += len;
    }
    printf("  no MI_BATCH_BUFFER_END\n");
    return errors + 1;
}
