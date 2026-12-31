/* Fill an image with one colour using our own pixel shader. The rest of the
 * pipeline state still comes from the captured copy.
 * usage: fill.exe [--submit]   (run from the project root) */
#include <stdio.h>
#include <string.h>
#include "snapshot.h"
#include "../hw/gen75/eu.h"

#define W 64            /* texels, R32G32B32A32_UINT, linear */
#define H 4
#define SCALE 8

/* 24-bit BMP of the image, enlarged so it is visible. */
static void save_bmp(const char *path, const UINT32 *px)
{
    int w = W * SCALE, h = H * SCALE, row = (w * 3 + 3) & ~3;
    BITMAPFILEHEADER fh = { 0x4D42, 54 + row * h, 0, 0, 54 };
    BITMAPINFOHEADER ih = { 40, w, -h, 1, 24, 0, row * h };
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&fh, sizeof fh, 1, f);
    fwrite(&ih, sizeof ih, 1, f);
    for (int y = 0; y < h; y++) {
        static unsigned char line[W * SCALE * 3 + 4];
        for (int x = 0; x < w; x++) {
            const UINT32 *t = px + ((y / SCALE) * W + x / SCALE) * 4;
            line[x * 3 + 0] = (unsigned char)t[2];
            line[x * 3 + 1] = (unsigned char)t[1];
            line[x * 3 + 2] = (unsigned char)t[0];
        }
        fwrite(line, row, 1, f);
    }
    fclose(f);
}

int main(int argc, char **argv)
{
    int submit = argc > 1 && !strcmp(argv[1], "--submit");
    static const UINT32 color[4] = { 255, 128, 0, 255 };
    static hsw_device dev;
    static hsw_snapshot snap;
    if (hsw_open(&dev) || snapshot_load(&dev, &snap)) return 1;

    UINT32 *code = snapshot_ptr(&snap, SNAP_SHADER_VA, 80);
    UINT32 *dst = snapshot_ptr(&snap, SNAP_DST_VA, W * H * 16);
    if (!code || !dst || snapshot_check(&snap, 0)) return 1;

    /* Our SIMD8 shader: colour into g124..g127, then the render target write. */
    for (int i = 0; i < 4; i++) eu_mov8_imm_ud(code + i * 4, 124 + i, color[i]);
    eu_rt_write8_eot(code + 16);

    /* 3DSTATE_PS dword 4: dispatch SIMD8 only, which uses the first kernel. */
    int patched = 0;
    for (UINT i = 0; i < snap.batch_bytes / 4; i++)
        if (snap.batch[i] == 0x78200006) {
            snap.batch[i + 4] = (snap.batch[i + 4] & ~7u) | 1;
            patched++;
        }
    if (patched != 1) { printf("expected one 3DSTATE_PS, found %d\n", patched); return 1; }

    for (int i = 0; i < W * H * 4; i++) dst[i] = 0xDEADBEEF;
    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }

    if (hsw_submit(&dev, snap.batch, snap.batch_bytes)) return 1;
    int good = 0;
    for (int i = 0; i < W * H * 4; i++) good += dst[i] == color[i & 3];
    printf("%d/%d dwords have the fill colour; texel 0 = %u %u %u %u\n",
           good, W * H * 4, dst[0], dst[1], dst[2], dst[3]);
    save_bmp("build\\fill.bmp", dst);
    return good != W * H * 4;
}
