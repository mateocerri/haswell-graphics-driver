/* Minimal hardware layer over D3DKMT and Intel's Haswell kernel driver.
 * Private-data layouts were captured from driver 20.19.15.4531. */
#ifndef HSW_KMT_H
#define HSW_KMT_H

#include <windows.h>

typedef LONG NTSTATUS;
#include <d3dkmthk.h>

#define HSW_DESC_BYTES  1096
#define HSW_BATCH_BYTES 0x2000

typedef struct {
    D3DKMT_HANDLE adapter, device, paging_queue, paging_sync, context, fence;
    UINT64 fence_value;
    void *context_object;
} hsw_device;

typedef struct {
    D3DKMT_HANDLE handle;
    UINT64 va, size;
    void *cpu;
} hsw_bo;

/* All functions return 0 on success and print the failing call otherwise.
 * Kernel objects are released when the process exits. */
int hsw_open(hsw_device *dev);

/* Creates a resident, CPU-mapped buffer at a fixed GPU address. */
int hsw_bo_create(hsw_device *dev, hsw_bo *bo, const void *desc, UINT create_flags,
                  UINT alloc_flags, UINT64 va, UINT64 pages);

/* Creates a buffer with a generic CPU-cached, linear descriptor. size is rounded
 * up to whole pages. */
int hsw_bo_alloc(hsw_device *dev, hsw_bo *bo, UINT64 va, UINT64 size);

/* Runs a batch and waits for it. batch points to HSW_BATCH_BYTES of ordinary
 * memory; used is the byte count up to and including MI_BATCH_BUFFER_END. */
int hsw_submit(hsw_device *dev, const UINT32 *batch, UINT used);

#endif
