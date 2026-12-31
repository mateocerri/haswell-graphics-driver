/* The buffers and batch of one Intel submission, as saved by capture.exe in
 * captures\bin, rebuilt at the same GPU addresses. */
#ifndef HSW_SNAPSHOT_H
#define HSW_SNAPSHOT_H

#include "hsw_kmt.h"

/* Addresses used by the captured 4 KB copy. */
#define SNAP_SHADER_VA  0x29C000ULL   /* SIMD8 pixel shader */
#define SNAP_SURFACE_VA 0x229000ULL   /* surface state base */
#define SNAP_SRC_VA     0x23C000ULL
#define SNAP_DST_VA     0x24C000ULL

typedef struct {
    hsw_bo bo[64];
    int count;
    UINT32 *batch;
    UINT batch_bytes;       /* up to and including MI_BATCH_BUFFER_END */
} hsw_snapshot;

int snapshot_load(hsw_device *dev, hsw_snapshot *snap);

/* CPU pointer for a GPU range, or NULL if it is not inside one buffer. */
void *snapshot_ptr(const hsw_snapshot *snap, UINT64 va, UINT64 len);

/* Walks the batch, checks the addresses it knows how to read and sets
 * batch_bytes. Returns the number of problems. */
int snapshot_check(hsw_snapshot *snap, int verbose);

#endif
