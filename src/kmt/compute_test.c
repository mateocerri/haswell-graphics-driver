/* Run our compute kernel and check every value.
 * usage: compute.exe [groups] [--submit] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../hw/gen75/compute.h"

int main(int argc, char **argv)
{
    UINT groups = 128;
    int submit = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--submit")) submit = 1;
        else groups = (UINT)strtoul(argv[i], NULL, 0);
    }
    if (!groups || groups > GEN75_MAX_GROUPS) { printf("groups must be 1..%d\n", GEN75_MAX_GROUPS); return 1; }

    static hsw_device dev;
    static gen75_compute c;
    if (hsw_open(&dev) || gen75_compute_init(&c, &dev)) return 1;
    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }
    if (gen75_dispatch(&c, groups, 7)) return 1;

    UINT n = groups * GEN75_LOCAL_SIZE, total = GEN75_MAX_GROUPS * GEN75_LOCAL_SIZE, wrong = 0;
    for (UINT i = 0; i < total; i++) wrong += c.out[i] != (i < n ? i * 3 + 7 : 0);
    printf("%u threads, %u values, first %u %u %u, %u wrong\n",
           groups, n, c.out[0], c.out[1], c.out[2], wrong);
    return wrong != 0;
}
