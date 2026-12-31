/* Rebuild the buffers of Intel's captured copy and submit its batch from our own
 * code. usage: replay.exe [--submit]   (run from the project root) */
#include <stdio.h>
#include <string.h>
#include "snapshot.h"

#define PATTERN 0x5EED1234u

int main(int argc, char **argv)
{
    int submit = argc > 1 && !strcmp(argv[1], "--submit");
    static hsw_device dev;
    static hsw_snapshot snap;
    if (hsw_open(&dev) || snapshot_load(&dev, &snap)) return 1;

    UINT32 *src = snapshot_ptr(&snap, SNAP_SRC_VA, 4096), *dst = snapshot_ptr(&snap, SNAP_DST_VA, 4096);
    if (!src || !dst) { printf("copy source or destination not found\n"); return 1; }
    for (int i = 0; i < 1024; i++) { src[i] = PATTERN; dst[i] = 0xDEADBEEF; }

    int problems = snapshot_check(&snap, 0);
    printf("%d buffers, batch %u bytes, %d problem(s)\n", snap.count, snap.batch_bytes, problems);
    if (problems) return 1;
    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }

    if (hsw_submit(&dev, snap.batch, snap.batch_bytes)) return 1;
    int good = 0;
    for (int i = 0; i < 1024; i++) good += dst[i] == PATTERN;
    printf("%d/1024 dwords copied, first = %08X\n", good, dst[0]);
    return good != 1024;
}
