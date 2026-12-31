/* The command sequence follows the one Intel's driver was observed to use for a
 * Direct3D 12 compute dispatch on this GPU. */
#include "compute.h"
#include "common.h"

#define BASE         0x00800000u
#define SHADER_AREA  0x00000u       /* room for the largest kernel */
#define DYNAMIC_AREA 0x110000u
#define SURFACE_AREA 0x120000u
#define OUTPUT_AREA  0x130000u      /* 1 KB aligned, as stateless access needs */

#define DESCRIPTOR   0x000u         /* offsets in the dynamic area */
#define CURBE        0x400u
#define SHARED_BYTES 64u            /* 2 registers for all threads of a group */

#define OUTPUT_BYTES (IR_OUTPUT_DWORDS * 4)           /* one per invocation at most */
#define INPUT_AREA   (OUTPUT_AREA + OUTPUT_BYTES)     /* 1 KB aligned too */
#define SCRATCH_AREA ((INPUT_AREA + IR_INPUT_DWORDS * 4 + 0xFFFFu) & ~0xFFFFu)
#define BO_BYTES     (SCRATCH_AREA + GEN75_SCRATCH_IDS * GEN75_SCRATCH_BYTES)
#define SCRATCH_SIZE 5              /* per thread: 2 KB << this */

C_ASSERT(2048u << SCRATCH_SIZE == GEN75_SCRATCH_BYTES);

C_ASSERT(GEN75_KERNEL_DWORDS * 4 <= DYNAMIC_AREA - SHADER_AREA);

int gen75_compute_init(gen75_compute *c, hsw_device *dev)
{
    c->dev = dev;
    if (hsw_bo_alloc(dev, &c->bo, BASE, BO_BYTES)) return 1;
    c->batch = VirtualAlloc(NULL, HSW_BATCH_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!c->batch) return 1;
    memset(c->bo.cpu, 0, (size_t)c->bo.size);
    c->out = (UINT32 *)((char *)c->bo.cpu + OUTPUT_AREA);
    c->in = (UINT32 *)((char *)c->bo.cpu + INPUT_AREA);
    return 0;
}

/* Writes the constants and the interface descriptor for a workgroup size.
 * Returns the number of threads per group. */
static UINT set_up_group(gen75_compute *c, const ir_program *program, UINT *curbe_bytes, UINT *last_mask)
{
    UINT x = ir_local(program, 0), y = ir_local(program, 1), total = x * y * ir_local(program, 2);
    UINT simd = gen75_simd(program), threads = (total + simd - 1) / simd;
    UINT thread_dwords = 3 * simd;          /* local x, y, z of each channel */
    UINT32 *curbe = (UINT32 *)((char *)c->bo.cpu + DYNAMIC_AREA + CURBE);

    *curbe_bytes = (SHARED_BYTES + threads * thread_dwords * 4 + 63) & ~63u;
    memset(curbe, 0, *curbe_bytes);
    for (UINT i = 0; i < total; i++) {
        UINT32 *thread = curbe + SHARED_BYTES / 4 + i / simd * thread_dwords;
        thread[i % simd] = i % x;
        thread[simd + i % simd] = i / x % y;
        thread[2 * simd + i % simd] = i / (x * y);
    }
    *last_mask = ((1u << simd) - 1) >> (threads * simd - total);

    /* shared memory is given in 4 KB units, as a power of two */
    UINT shared_units = 0, barrier = 0;
    if (program->shared)
        for (shared_units = 1; shared_units * 1024 < program->shared; shared_units *= 2) { }
    for (int n = 0; n < program->count; n++) barrier |= program->inst[n].op == IR_BARRIER;

    const UINT32 descriptor[8] = {
        0,              /* kernel, relative to the instruction base */
        0, 0, 0,        /* flags, samplers, binding table */
        (thread_dwords / 8) << 16,  /* per-thread constant registers */
        barrier << 21 | shared_units << 16 | threads,
        2,              /* shared constant registers */
        0
    };
    memcpy((char *)c->bo.cpu + DYNAMIC_AREA + DESCRIPTOR, descriptor, sizeof descriptor);
    return threads;
}

static UINT build_batch(gen75_compute *c, const UINT groups[3], UINT simd, UINT threads,
                        UINT curbe_bytes, UINT last_mask)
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
    EMIT(0x70000006, SCRATCH_AREA | SCRATCH_SIZE, 0x008B0044, 0, 0x000003B8, 0x80000000, 0, 0);   /* MEDIA_VFE_STATE */
    EMIT(0x70010002, 0, curbe_bytes, CURBE);                 /* MEDIA_CURBE_LOAD */
    EMIT(0x70020002, 0, 0x400, DESCRIPTOR);                  /* INTERFACE_DESCRIPTOR_LOAD */
    EMIT(0x71050009,                                         /* GPGPU_WALKER */
         0, (simd == 16 ? 1u << 30 : 0) | (threads - 1) << 8, 0, groups[0], 0, groups[1], 0, groups[2], 0xFFFFFFFF, last_mask);
    EMIT(0x70040000, 0x80);                                  /* MEDIA_STATE_FLUSH */
    EMIT(0x02800000);                                        /* MI_ARB_CHECK */

    /* Make the output visible to the CPU. */
    EMIT(0x7A000003, 0x00101021, 0, 0, 0);
    EMIT(0x7A000003, 0x01000C1C, 0, 0, 0);
    EMIT(0x11000001, 0xE184, 0x02000000);
    EMIT(0x05000000);                                        /* MI_BATCH_BUFFER_END */
    return (UINT)(p - c->batch) * 4;
}

int gen75_run(gen75_compute *c, const UINT groups[3], const ir_program *program,
              const gen75_buffer buffers[IR_BUFFERS])
{
    UINT curbe_bytes, last_mask;
    for (int axis = 0; axis < 3; axis++)
        if (!groups[axis] || groups[axis] > 0xFFFF) return 1;
    if (gen75_compile(program, buffers, (UINT32 *)((char *)c->bo.cpu + SHADER_AREA))) return 1;
    UINT threads = set_up_group(c, program, &curbe_bytes, &last_mask);
    return hsw_submit(c->dev, c->batch, build_batch(c, groups, gen75_simd(program), threads, curbe_bytes, last_mask));
}

int gen75_dispatch(gen75_compute *c, UINT groups, const ir_program *program)
{
    const gen75_buffer buffers[IR_BUFFERS] = { { INPUT_AREA, IR_INPUT_DWORDS }, { OUTPUT_AREA, IR_OUTPUT_DWORDS } };
    const UINT grid[3] = { groups, 1, 1 };
    if (groups > GEN75_MAX_GROUPS) return 1;
    return gen75_run(c, grid, program, buffers);
}
