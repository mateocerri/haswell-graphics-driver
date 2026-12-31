/* The command sequence follows the one Intel's driver was observed to use for a
 * buffer copy on this GPU. Command names are given where identified. */
#include <stdio.h>
#include <string.h>
#include "render.h"
#include "eu.h"

/* One buffer at a fixed GPU address, split into areas. */
#define BASE          0x00100000u
#define SURFACE_AREA  0x00000u      /* binding table and surface state */
#define DYNAMIC_AREA  0x10000u
#define SHADER_AREA   0x20000u
#define VERTEX_AREA   0x30000u
#define IMAGE_AREA    0x40000u

/* Offsets within the dynamic state area. */
#define SCISSOR       0x000u
#define SF_CLIP_VP    0x040u
#define CC_VP         0x080u
#define DEPTH_STENCIL 0x0C0u
#define SAMPLER       0x0E0u
#define BLEND         0x100u
#define COLOR_CALC    0x140u

#define SURFACE_STATE 0x40u         /* offset in the surface area */
#define VERTEX_BYTES  32u

static void at(const gen75_renderer *r, UINT offset, const void *data, UINT bytes)
{
    memcpy((char *)r->bo.cpu + offset, data, bytes);
}

/* State that does not change between draws. */
static void write_state(const gen75_renderer *r)
{
    const UINT32 binding_table[2] = { 0, SURFACE_STATE };   /* the shader writes entry 1 */
    const UINT32 surface[8] = {
        0x20090000,                                         /* 2D, R32G32B32A32_UINT, linear */
        BASE + IMAGE_AREA,
        ((r->height - 1) << 16) | (r->width - 1),
        r->width * 16 - 1,                                  /* pitch */
        0, 0x00050000 /* cacheability */, 0, 0x09770000     /* channel selects */
    };
    at(r, SURFACE_AREA, binding_table, sizeof binding_table);
    at(r, SURFACE_AREA + SURFACE_STATE, surface, sizeof surface);

    const UINT32 scissor[2] = { 0, 0x3FFF3FFF };
    const float guardband[4] = { -1, 1, -1, 1 };
    const float depth_range[2] = { 0, 1 };
    const UINT32 sampler[4] = { 0x00000001, 0x000E0001, 0, 0x0007E000 };
    const UINT32 blend[2] = { 0x00108021, 0x0000000B };
    const UINT32 color_calc[2] = { 0, 0x0000007F };
    at(r, DYNAMIC_AREA + SCISSOR, scissor, sizeof scissor);
    at(r, DYNAMIC_AREA + SF_CLIP_VP + 0x20, guardband, sizeof guardband);
    at(r, DYNAMIC_AREA + CC_VP, depth_range, sizeof depth_range);
    at(r, DYNAMIC_AREA + SAMPLER, sampler, sizeof sampler);
    at(r, DYNAMIC_AREA + BLEND, blend, sizeof blend);
    at(r, DYNAMIC_AREA + COLOR_CALC, color_calc, sizeof color_calc);
}

#define EMIT(...) do { const UINT32 c_[] = { __VA_ARGS__ }; \
                       memcpy(p, c_, sizeof c_); p += sizeof c_ / 4; } while (0)

/* Returns the number of bytes up to and including MI_BATCH_BUFFER_END. */
static UINT build_batch(gen75_renderer *r, gen75_topology topology, UINT count)
{
    UINT32 *p = r->batch;
    memset(p, 0, HSW_BATCH_BYTES);

    EMIT(0x69040000);                                        /* PIPELINE_SELECT: 3D */
    EMIT(0x7A000003, 0x01100002, 0, 0, 0);                   /* PIPE_CONTROL */
    /* Register setup (MI_LOAD_REGISTER_IMM), values as observed. */
    EMIT(0x11000001, 0x20C0, 0x004060C0);
    EMIT(0x11000001, 0xB010, 0x01610000);                    /* L3 cache layout */
    EMIT(0x11000001, 0xB020, 0x00080040);
    EMIT(0x11000001, 0xB024, 0x00000000);
    EMIT(0x11000001, 0x4040, 0x27FD007F);
    EMIT(0x0C800000, 0x00280200);                            /* MI_URB_CLEAR */
    EMIT(0x790A0001, 0x00540092, 0x00350092);
    EMIT(0x680B0001);                                        /* 3DSTATE_VF_STATISTICS */
    EMIT(0x79000002, 0, 0x3FFF3FFF, 0);                      /* DRAWING_RECTANGLE */
    EMIT(0x11000001, 0x2418, 1);
    EMIT(0x11000001, 0x241C, 1);
    EMIT(0x11000001, 0xE184, 0x02000200);

    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);                   /* flush, invalidate */
    EMIT(0x61010008,                                         /* STATE_BASE_ADDRESS */
         BASE | 0x551, (BASE + SURFACE_AREA) | 0x501, (BASE + DYNAMIC_AREA) | 0x501,
         0x501, (BASE + SHADER_AREA) | 0x501,
         0x80000001, 0x80000001, 0x00000001, 0x80000001);
    EMIT(0x780A5001, 0x40, 0);
    EMIT(0x11000001, 0x2418, 1);

    /* Unused vertex, hull, tessellation, domain and geometry stages. */
    EMIT(0x680B0000);
    EMIT(0x78100004, 0, 0, 0, 0x800, 0);                     /* VS */
    EMIT(0x78150005, 0, 0, 5, 0, 0, 0);                      /* CONSTANT_VS */
    EMIT(0x781B0005, 0, 0, 0, 0, 0, 0);                      /* HS */
    EMIT(0x78190005, 0, 0, 5, 0, 0, 0);                      /* CONSTANT_HS */
    EMIT(0x781C0002, 0, 0x427C0000, 0x42800000);             /* TE */
    EMIT(0x781D0004, 0, 0, 0, 0, 0);                         /* DS */
    EMIT(0x781A0005, 0, 0, 5, 0, 0, 0);                      /* CONSTANT_DS */
    EMIT(0x78110005, 0, 0, 0, 0x20000, 8, 0);                /* GS */
    EMIT(0x78160005, 0, 0, 5, 0, 0, 0);                      /* CONSTANT_GS */
    EMIT(0x781E0001, 0, 0);                                  /* STREAMOUT */
    EMIT(0x79000002, 0, 0x3FFF3FFF, 0);

    EMIT(0x780F0000, SCISSOR);                               /* state pointers */
    EMIT(0x78210000, SF_CLIP_VP);
    EMIT(0x78230000, CC_VP);
    EMIT(0x7A000003, 0x01002000, 0, 0, 0);
    EMIT(0x7A000003, 0x01000001, 0, 0, 0);
    EMIT(0x7A000003, 0x01002000, 0, 0, 0);
    EMIT(0x78050005, 0xE0000000, 0, 0, 5, 0, 0);             /* no depth buffer */
    EMIT(0x78060001, 0x0A000000, 0);                         /* no stencil buffer */
    EMIT(0x78070001, 0x0A000000, 0);                         /* no hierarchical depth */
    EMIT(0x78250000, DEPTH_STENCIL | 1);
    EMIT(0x78120002, 0x00150000, 0x40000201, 0x0003FFE0);    /* CLIP */
    EMIT(0x78130005, 0x00000001, 0x20020000, 0x02004808, 0, 0, 0);   /* SF */
    EMIT(0x781F000C, 0x00800810, 0x00010000, 0x00030002, 0x00050004, 0x00070006,
         0x00090008, 0x000B000A, 0x000D000C, 0x000F000E, 0, 0, 0, 0);    /* SBE */
    EMIT(0x782F0000, SAMPLER);
    EMIT(0x78240000, BLEND | 1);
    EMIT(0x780E0000, COLOR_CALC | 1);
    EMIT(0x78180000, 1);                                     /* SAMPLE_MASK */
    EMIT(0x78300000, 0x680);                                 /* URB allocations */
    EMIT(0x78310000, 0);
    EMIT(0x78320000, 0);
    EMIT(0x78330000, 0);
    EMIT(0x78140001, 0x20000A80, 0);                         /* WM */
    EMIT(0x78200006, 0 /* kernel */, 0x84080000, 0,          /* PS, SIMD8 only */
         0x65801401, 0x00040000, 0, 0);
    EMIT(0x78170005, 0, 0, 5, 0, 0, 0);                      /* CONSTANT_PS */
    EMIT(0x790D0002, 0, 0x88888888, 0x88888888);             /* MULTISAMPLE: 1x */
    EMIT(0x78090007, 0x02000000, 0x22220000, 0x02000000, 0x11110000,
         0x02000000, 0x11110000, 0x02000010, 0x11110000);    /* VERTEX_ELEMENTS */
    EMIT(0x11000001, 0x7008, 0x02800000);
    EMIT(0x782A0000, SURFACE_AREA);                          /* BINDING_TABLE_PS */
    EMIT(0x78080003, 0x00050000 | 0x4000 | VERTEX_BYTES,     /* VERTEX_BUFFERS */
         BASE + VERTEX_AREA, BASE + VERTEX_AREA + count * VERTEX_BYTES - 1, 0);
    EMIT(0x7B000005, topology, count, 0, 1, 0, 0);           /* 3DPRIMITIVE */
    EMIT(0x02800000);                                        /* MI_ARB_CHECK */
    EMIT(0x680B0001);

    /* Make the image visible to the CPU. */
    EMIT(0x7A000003, 0x00101021, 0, 0, 0);
    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);
    EMIT(0x11000001, 0xE184, 0x02000000);
    EMIT(0x780E0000, 1);
    EMIT(0x7A000003, 0x00101000, 0, 0, 0);
    EMIT(0x05000000);                                        /* MI_BATCH_BUFFER_END */
    return (UINT)(p - r->batch) * 4;
}

int gen75_init(gen75_renderer *r, hsw_device *dev, UINT width, UINT height)
{
    if (!width || !height || width > 4096 || height > 4096) return 1;
    r->dev = dev;
    r->width = width;
    r->height = height;
    if (hsw_bo_alloc(dev, &r->bo, BASE, IMAGE_AREA + (UINT64)width * height * 16)) return 1;
    r->batch = VirtualAlloc(NULL, HSW_BATCH_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!r->batch) return 1;
    r->pixels = (UINT32 *)((char *)r->bo.cpu + IMAGE_AREA);
    memset(r->bo.cpu, 0, (size_t)r->bo.size);
    write_state(r);
    return 0;
}

int gen75_draw(gen75_renderer *r, gen75_topology topology, const float *xy, UINT count,
               const UINT32 color[4])
{
    if (count < 3 || count > GEN75_MAX_VERTICES) return 1;

    /* SIMD8 pixel shader: colour into g124..g127, then the render target write. */
    UINT32 *code = (UINT32 *)((char *)r->bo.cpu + SHADER_AREA);
    for (int i = 0; i < 4; i++) eu_mov8_imm_ud(code + i * 4, 124 + i, color[i]);
    eu_rt_write8_eot(code + 16);

    float *v = (float *)((char *)r->bo.cpu + VERTEX_AREA);
    for (UINT i = 0; i < count; i++, v += VERTEX_BYTES / 4) {
        const float one[VERTEX_BYTES / 4] = { xy[i * 2], xy[i * 2 + 1], 1, 1 };
        memcpy(v, one, sizeof one);
    }

    UINT used = build_batch(r, topology, count);
    return hsw_submit(r->dev, r->batch, used);
}
