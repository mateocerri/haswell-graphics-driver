/* Draw into a 64x64 image with our own pixel shader and vertices. The rest of
 * the pipeline state still comes from the captured copy.
 * usage: draw.exe fill|triangle [--submit]   (run from the project root) */
#include <stdio.h>
#include <string.h>
#include "snapshot.h"
#include "../hw/gen75/eu.h"

#define W 64            /* texels, R32G32B32A32_UINT, linear */
#define H 64
#define SCALE 8

#define SNAP_VERTEX_VA 0x27C000ULL
#define TOPOLOGY_TRILIST  0x04
#define TOPOLOGY_RECTLIST 0x0F

/* A rectangle is given by three corners. No edge of the triangle passes through
 * a pixel centre, so coverage has exactly one right answer. */
static const float rect[3][2] = { { W, H }, { 0, H }, { 0, 0 } };
static const float tri[3][2]  = { { 32, 4 }, { 60, 60 }, { 4, 60 } };

static int inside(const float v[3][2], float x, float y)
{
    int pos = 0, neg = 0;
    for (int i = 0; i < 3; i++) {
        const float *a = v[i], *b = v[(i + 1) % 3];
        float e = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        pos += e > 0; neg += e < 0;
    }
    return pos == 3 || neg == 3;
}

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

/* First command in the batch with this header. */
static UINT32 *command(hsw_snapshot *snap, UINT32 header)
{
    for (UINT i = 0; i < snap->batch_bytes / 4; i++)
        if (snap->batch[i] == header) return &snap->batch[i];
    printf("command %08X not in batch\n", header);
    return NULL;
}

int main(int argc, char **argv)
{
    if (argc < 2 || (strcmp(argv[1], "fill") && strcmp(argv[1], "triangle"))) {
        printf("usage: draw.exe fill|triangle [--submit]\n");
        return 1;
    }
    int triangle = !strcmp(argv[1], "triangle");
    int submit = argc > 2 && !strcmp(argv[2], "--submit");
    static const UINT32 color[4] = { 255, 128, 0, 255 };
    static hsw_device dev;
    static hsw_snapshot snap;
    if (hsw_open(&dev) || snapshot_load(&dev, &snap) || snapshot_check(&snap, 0)) return 1;

    UINT32 *code = snapshot_ptr(&snap, SNAP_SHADER_VA, 80);
    UINT32 *dst = snapshot_ptr(&snap, SNAP_DST_VA, W * H * 16);
    float *vertex = snapshot_ptr(&snap, SNAP_VERTEX_VA, 3 * 32);
    UINT32 *table = snapshot_ptr(&snap, SNAP_SURFACE_VA, 8);
    UINT32 *surface = table ? snapshot_ptr(&snap, SNAP_SURFACE_VA + table[1], 32) : NULL;
    UINT32 *ps = command(&snap, 0x78200006);          /* 3DSTATE_PS */
    UINT32 *prim = command(&snap, 0x7B000005);        /* 3DPRIMITIVE */
    if (!code || !dst || !vertex || !surface || !ps || !prim) return 1;

    /* Our SIMD8 shader: colour into g124..g127, then the render target write. */
    for (int i = 0; i < 4; i++) eu_mov8_imm_ud(code + i * 4, 124 + i, color[i]);
    eu_rt_write8_eot(code + 16);
    ps[4] = (ps[4] & ~7u) | 1;                        /* dispatch SIMD8 only */

    /* Destination surface state dword 2: height and width, each minus one. */
    surface[2] = ((H - 1u) << 16) | (W - 1u);

    /* Screen-space vertices, 32 bytes each: x y z w, then an unused attribute. */
    const float (*v)[2] = triangle ? tri : rect;
    for (int i = 0; i < 3; i++) {
        float one[8] = { v[i][0], v[i][1], 1, 1 };
        memcpy(vertex + i * 8, one, sizeof one);
    }
    prim[1] = (prim[1] & ~0x3Fu) | (triangle ? TOPOLOGY_TRILIST : TOPOLOGY_RECTLIST);

    memset(dst, 0, W * H * 16);
    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }
    if (hsw_submit(&dev, snap.batch, snap.batch_bytes)) return 1;

    int covered = 0, expected = 0, wrong = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int want = !triangle || inside(tri, x + 0.5f, y + 0.5f);
            const UINT32 *t = dst + (y * W + x) * 4;
            int got = !memcmp(t, color, 16), empty = !(t[0] | t[1] | t[2] | t[3]);
            expected += want;
            covered += got;
            wrong += want ? !got : !empty;
        }
    printf("%d pixels drawn, %d expected, %d wrong\n", covered, expected, wrong);

    char path[64];
    snprintf(path, sizeof path, "build\\%s.bmp", argv[1]);
    save_bmp(path, dst);
    return wrong != 0;
}
