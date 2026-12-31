/* The command sequence follows the one Intel's driver was observed to use for a
 * Direct3D 12 compute dispatch on this GPU. */
#include "compute.h"
#include "common.h"

#define BASE         0x00800000u
#define SHADER_AREA  0x00000u
#define DYNAMIC_AREA 0x10000u
#define SURFACE_AREA 0x20000u
#define OUTPUT_AREA  0x30000u       /* 1 KB aligned, as stateless access needs */

#define CURBE        0x000u         /* offsets in the dynamic area */
#define DESCRIPTOR   0x100u
#define CURBE_BYTES  0x60u          /* 2 shared registers + local IDs */

#define OUTPUT_BYTES (IR_OUTPUT_DWORDS * 4)           /* one per invocation at most */
#define INPUT_AREA   (OUTPUT_AREA + OUTPUT_BYTES)     /* 1 KB aligned too */

int gen75_compute_init(gen75_compute *c, hsw_device *dev)
{
    c->dev = dev;
    if (hsw_bo_alloc(dev, &c->bo, BASE, INPUT_AREA + IR_INPUT_DWORDS * 4)) return 1;
    c->batch = VirtualAlloc(NULL, HSW_BATCH_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!c->batch) return 1;
    memset(c->bo.cpu, 0, (size_t)c->bo.size);
    c->out = (UINT32 *)((char *)c->bo.cpu + OUTPUT_AREA);
    c->in = (UINT32 *)((char *)c->bo.cpu + INPUT_AREA);

    /* Per-thread constants: local x of each of the 8 channels. */
    UINT32 *curbe = (UINT32 *)((char *)c->bo.cpu + DYNAMIC_AREA + CURBE);
    for (int i = 0; i < GEN75_LOCAL_SIZE; i++) curbe[16 + i] = i;

    const UINT32 descriptor[8] = {
        0,              /* kernel, relative to the instruction base */
        0, 0, 0,        /* flags, samplers, binding table */
        0x00010000,     /* one per-thread constant register */
        1,              /* threads per group */
        2,              /* shared constant registers */
        0
    };
    memcpy((char *)c->bo.cpu + DYNAMIC_AREA + DESCRIPTOR, descriptor, sizeof descriptor);
    return 0;
}

static UINT build_batch(gen75_compute *c, UINT groups)
{
    UINT32 *p = c->batch;
    memset(p, 0, HSW_BATCH_BYTES);
    p = gen75_preamble(p, BASE, BASE + SURFACE_AREA, BASE + DYNAMIC_AREA, BASE + SHADER_AREA);

    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);                   /* PIPE_CONTROL */
    EMIT(0x69040002);                                        /* PIPELINE_SELECT: GPGPU */
    EMIT(0x11000001, 0xB010, 0x00610000);                    /* L3 layout for compute */
    EMIT(0x11000001, 0xB020, 0x020400A1);
    EMIT(0x11000001, 0xB024, 0x00000000);
    EMIT(0x11000001, 0x4040, 0x87FD007F);
    EMIT(0x70000006, 0, 0x008B0044, 0, 0x000003B8, 0x80000000, 0, 0);   /* MEDIA_VFE_STATE */
    EMIT(0x70010002, 0, CURBE_BYTES, CURBE);                 /* MEDIA_CURBE_LOAD */
    EMIT(0x70020002, 0, 0x400, DESCRIPTOR);                  /* INTERFACE_DESCRIPTOR_LOAD */
    EMIT(0x71050009,                                         /* GPGPU_WALKER, SIMD8 */
         0, 0, 0, groups, 0, 1, 0, 1, 0xFFFFFFFF, 0x000000FF);
    EMIT(0x70040000, 0x80);                                  /* MEDIA_STATE_FLUSH */
    EMIT(0x02800000);                                        /* MI_ARB_CHECK */

    /* Make the output visible to the CPU. */
    EMIT(0x7A000003, 0x00101021, 0, 0, 0);
    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);
    EMIT(0x11000001, 0xE184, 0x02000000);
    EMIT(0x05000000);                                        /* MI_BATCH_BUFFER_END */
    return (UINT)(p - c->batch) * 4;
}

int gen75_run(gen75_compute *c, UINT groups, const ir_program *program, gen75_buffer in, gen75_buffer out)
{
    if (!groups || groups > GEN75_MAX_GROUPS) return 1;
    if (gen75_compile(program, in, out, (UINT32 *)((char *)c->bo.cpu + SHADER_AREA))) return 1;
    return hsw_submit(c->dev, c->batch, build_batch(c, groups));
}

int gen75_dispatch(gen75_compute *c, UINT groups, const ir_program *program)
{
    const gen75_buffer in = { INPUT_AREA, IR_INPUT_DWORDS }, out = { OUTPUT_AREA, IR_OUTPUT_DWORDS };
    return gen75_run(c, groups, program, in, out);
}
