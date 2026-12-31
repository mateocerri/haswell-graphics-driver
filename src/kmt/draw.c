/* Render with our own state, shader and vertices, and check every pixel.
 * Needs no captured files. usage: draw.exe fill|triangle [--submit] */
#include <stdio.h>
#include <string.h>
#include "../hw/gen75/render.h"

#define W 256
#define H 256

/* A rectangle is given by three corners. No edge of the triangle passes through
 * a pixel centre, so coverage has exactly one right answer. */
static const float rect[6] = { W, H,  0, H,  0, 0 };
static const float tri[6]  = { 128, 16,  240, 240,  16, 240 };

static int inside(const float *v, float x, float y)
{
    int pos = 0, neg = 0;
    for (int i = 0; i < 3; i++) {
        const float *a = v + i * 2, *b = v + (i + 1) % 3 * 2;
        float e = (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
        pos += e > 0; neg += e < 0;
    }
    return pos == 3 || neg == 3;
}

static void save_bmp(const char *path, const UINT32 *px)
{
    BITMAPFILEHEADER fh = { 0x4D42, 54 + W * 3 * H, 0, 0, 54 };
    BITMAPINFOHEADER ih = { 40, W, -H, 1, 24, 0, W * 3 * H };
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(&fh, sizeof fh, 1, f);
    fwrite(&ih, sizeof ih, 1, f);
    for (int i = 0; i < W * H; i++) {
        const UINT32 *t = px + i * 4;
        unsigned char bgr[3] = { (unsigned char)t[2], (unsigned char)t[1], (unsigned char)t[0] };
        fwrite(bgr, 3, 1, f);       /* W * 3 is a multiple of 4: no row padding */
    }
    fclose(f);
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
    static gen75_renderer r;
    if (hsw_open(&dev) || gen75_init(&r, &dev, W, H)) return 1;
    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }

    if (gen75_draw(&r, triangle ? GEN75_TRIANGLES : GEN75_RECTANGLE,
                   triangle ? tri : rect, 3, color)) return 1;

    int covered = 0, expected = 0, wrong = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int want = !triangle || inside(tri, x + 0.5f, y + 0.5f);
            const UINT32 *t = r.pixels + (y * W + x) * 4;
            int got = !memcmp(t, color, 16), empty = !(t[0] | t[1] | t[2] | t[3]);
            expected += want;
            covered += got;
            wrong += want ? !got : !empty;
        }
    printf("%d pixels drawn, %d expected, %d wrong\n", covered, expected, wrong);

    char path[64];
    snprintf(path, sizeof path, "build\\%s.bmp", argv[1]);
    save_bmp(path, r.pixels);
    return wrong != 0;
}
