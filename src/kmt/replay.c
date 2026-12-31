/* Milestone 2, step 1: rebuild the buffers of Intel's captured copy at the same
 * GPU addresses and submit its batch from our own code.
 * usage: replay.exe [--submit]   (run from the project root, after capture.exe) */
#include <windows.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

typedef LONG NTSTATUS;
#define NT_SUCCESS(s) ((NTSTATUS)(s) >= 0)
#include <d3dkmthk.h>

#define PENDING   ((NTSTATUS)0x103)
#define BATCH_MAX 0x2000
#define SRC_VA    0x23C000ULL
#define DST_VA    0x24C000ULL
#define PATTERN   0x5EED1234u

typedef struct { UINT64 va, pages; UINT cflags, aflags; D3DKMT_HANDLE h; UINT32 *cpu; } BUF;
static BUF buf[64];
static int nbuf, errors;

static void die(const char *what, NTSTATUS s) { printf("FAILED %s 0x%08lX\n", what, (unsigned long)s); exit(1); }
#define OK(x) do { NTSTATUS s_ = (x); if (!NT_SUCCESS(s_)) die(#x, s_); } while (0)

static size_t load(const char *kind, UINT64 va, void *out, size_t max)
{
    char path[128];
    snprintf(path, sizeof path, "captures\\bin\\%s_%06llX.bin", kind, va);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("missing %s\n", path); exit(1); }
    size_t n = fread(out, 1, max, f);
    fclose(f);
    return n;
}

static BUF *find(UINT64 va, UINT64 len)
{
    for (int i = 0; i < nbuf; i++)
        if (va >= buf[i].va && va + len <= buf[i].va + buf[i].pages * 4096) return &buf[i];
    return NULL;
}

static void need(const char *what, UINT64 va, UINT64 len)
{
    int ok = find(va, len) != NULL;
    printf("    %-20s 0x%06llX %s\n", what, va, ok ? "ok" : "NOT ALLOCATED");
    if (!ok) errors++;
}

/* Walk the batch by command length and check the addresses we know how to read.
 * Unknown command types stop the run. Returns bytes up to MI_BATCH_BUFFER_END. */
static UINT check_batch(const UINT32 *b, UINT n)
{
    UINT64 surface = 0, instruction = 0;
    for (UINT i = 0; i < n;) {
        UINT32 h = b[i], type = h >> 29, len;
        if (type == 0) {
            len = ((h >> 23) & 0x3F) < 0x10 ? 1 : (h & 0x3F) + 2;
        } else if (type == 3) {
            len = ((h >> 16) == 0x6904 || (h >> 16) == 0x680B) ? 1 : (h & 0xFF) + 2;
        } else { printf("  unknown command %08X at +%X\n", h, i * 4); errors++; return 0; }
        if (i + len > n) { printf("  command overruns batch\n"); errors++; return 0; }
        printf("  +%03X %08X len=%u\n", i * 4, h, len);
        const UINT32 *d = b + i;
        if (type == 0) {
            UINT op = (h >> 23) & 0x3F;
            if (op == 0x0A) return (i + 1) * 4;                        /* MI_BATCH_BUFFER_END */
            else if (op == 0x20) need("store data", d[2] & ~3u, 4);
            else if (op == 0x22)                                       /* MI_LOAD_REGISTER_IMM */
                for (UINT k = 1; k + 1 < len; k += 2) printf("    register %05X = %08X\n", d[k], d[k + 1]);
            /* MI_NOOP, MI_ARB_CHECK and MI_URB_CLEAR touch no memory. */
            else if (op != 0 && op != 0x05 && op != 0x19) { printf("    unchecked MI command\n"); errors++; }
        } else switch (h >> 16) {
        case 0x6101:                                                   /* STATE_BASE_ADDRESS */
            if (d[2] & 1) { surface = d[2] & ~0xFFFu; if (surface) need("surface state base", surface, 4); }
            if (d[5] & 1) { instruction = d[5] & ~0xFFFu; need("instruction base", instruction, 4); }
            break;
        case 0x7A00:                                                   /* PIPE_CONTROL */
            if (d[1] & 0xC000) need("post-sync write", d[2] & ~7u, 8);
            break;
        case 0x7808:                                                   /* VERTEX_BUFFERS */
            for (UINT k = 1; k + 3 < len; k += 4) need("vertex buffer", d[k + 1], (UINT64)d[k + 2] - d[k + 1] + 1);
            break;
        case 0x7820:                                                   /* 3DSTATE_PS */
            need("pixel shader", instruction + (d[1] & ~0x3Fu), 16);
            break;
        case 0x782A: {                                                 /* PS binding table */
            BUF *s = find(surface + d[1], 8);
            need("binding table", surface + d[1], 8);
            if (!s) break;
            const UINT32 *table = s->cpu + (surface + d[1] - s->va) / 4;
            for (int k = 0; k < 2; k++) {
                UINT64 at = surface + table[k];
                BUF *t = find(at, 32);
                need("surface state", at, 32);
                if (!t) continue;
                const UINT32 *ss = t->cpu + (at - t->va) / 4;
                if (ss[0] >> 29 != 7) need("surface memory", ss[1], 4);
            }
        } break;
        }
        i += len;
    }
    printf("  no MI_BATCH_BUFFER_END\n"); errors++;
    return 0;
}

static D3DKMT_HANDLE open_adapter(void)
{
    D3DKMT_ADAPTERINFO info[16];
    D3DKMT_ENUMADAPTERS2 e = { 16, info };
    OK(D3DKMTEnumAdapters2(&e));
    for (ULONG i = 0; i < e.NumAdapters; i++) {
        D3DKMT_UMD_DRIVER_VERSION v = { 0 };
        D3DKMT_QUERY_DEVICE_IDS id = { 0 };
        D3DKMT_QUERYADAPTERINFO q = { info[i].hAdapter, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &id, sizeof id };
        if (!NT_SUCCESS(D3DKMTQueryAdapterInfo(&q)) || id.DeviceIds.VendorID != 0x8086 ||
            id.DeviceIds.DeviceID != 0x0412) continue;
        q.Type = KMTQAITYPE_UMD_DRIVER_VERSION; q.pPrivateDriverData = &v; q.PrivateDriverDataSize = sizeof v;
        if (NT_SUCCESS(D3DKMTQueryAdapterInfo(&q)) &&
            v.DriverVersion.QuadPart == ((20LL << 48) | (19LL << 32) | (15LL << 16) | 4531))
            return info[i].hAdapter;
    }
    printf("no supported adapter/driver\n");
    exit(1);
}

static int wait_cpu(D3DKMT_HANDLE dev, D3DKMT_HANDLE sync, UINT64 value)
{
    D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w = { 0 };
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    w.hDevice = dev; w.ObjectCount = 1; w.ObjectHandleArray = &sync;
    w.FenceValueArray = &value; w.hAsyncEvent = ev;
    int ok = NT_SUCCESS(D3DKMTWaitForSynchronizationObjectFromCpu(&w))
          && WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0;
    CloseHandle(ev);
    return ok;
}

/* Process exit releases every kernel object, so there is no teardown code. */
int main(int argc, char **argv)
{
    int submit = argc > 1 && !strcmp(argv[1], "--submit");
    D3DKMT_CREATEDEVICE dev = { 0 };
    D3DKMT_CREATEPAGINGQUEUE pq = { 0 };
    dev.hAdapter = open_adapter();
    *(UINT *)&dev.Flags = 2;
    OK(D3DKMTCreateDevice(&dev));
    pq.hDevice = dev.hDevice;
    OK(D3DKMTCreatePagingQueue(&pq));

    FILE *m = fopen("captures\\bin\\manifest.txt", "r");
    if (!m) { printf("run capture.exe first\n"); return 1; }
    UINT64 paging = 0;
    BUF b = { 0 };
    while (nbuf < 64 && fscanf(m, "%llx %llx %x %x", &b.va, &b.pages, &b.cflags, &b.aflags) == 4) {
        static BYTE desc[1096];
        D3DDDI_ALLOCATIONINFO2 ai = { 0 };
        D3DKMT_CREATEALLOCATION ca = { 0 };
        if (load("desc", b.va, desc, sizeof desc) != sizeof desc) return 1;
        ai.pPrivateDriverData = desc; ai.PrivateDriverDataSize = sizeof desc;
        *(UINT *)&ai.Flags = b.aflags;
        ca.hDevice = dev.hDevice; ca.NumAllocations = 1; ca.pAllocationInfo2 = &ai;
        *(UINT *)&ca.Flags = b.cflags;
        OK(D3DKMTCreateAllocation2(&ca));
        b.h = ai.hAllocation;

        D3DDDI_MAKERESIDENT mr = { 0 };
        mr.hPagingQueue = pq.hPagingQueue; mr.NumAllocations = 1; mr.AllocationList = &b.h;
        mr.Flags.CantTrimFurther = 1;
        NTSTATUS s = D3DKMTMakeResident(&mr);
        if (!NT_SUCCESS(s)) die("MakeResident", s);
        if (s == PENDING && mr.PagingFenceValue > paging) paging = mr.PagingFenceValue;

        D3DDDI_MAPGPUVIRTUALADDRESS map = { 0 };
        map.hPagingQueue = pq.hPagingQueue; map.hAllocation = b.h;
        map.BaseAddress = b.va; map.SizeInPages = b.pages;
        s = D3DKMTMapGpuVirtualAddress(&map);
        if (!NT_SUCCESS(s) || map.VirtualAddress != b.va) die("MapGpuVirtualAddress at captured address", s);
        if (s == PENDING && map.PagingFenceValue > paging) paging = map.PagingFenceValue;
        buf[nbuf++] = b;
    }
    fclose(m);
    if (paging && !wait_cpu(dev.hDevice, pq.hSyncObject, paging)) die("paging fence", -1);

    for (int i = 0; i < nbuf; i++) {
        D3DKMT_LOCK2 lk = { 0 };
        lk.hDevice = dev.hDevice; lk.hAllocation = buf[i].h;
        OK(D3DKMTLock2(&lk));
        buf[i].cpu = lk.pData;
        load("alloc", buf[i].va, buf[i].cpu, (size_t)buf[i].pages * 4096);
    }
    printf("%d buffers rebuilt at their captured addresses\n", nbuf);

    BUF *src = find(SRC_VA, 4096), *dst = find(DST_VA, 4096);
    if (!src || !dst) { printf("copy source/destination not found\n"); return 1; }
    for (int i = 0; i < 1024; i++) { src->cpu[i] = PATTERN; dst->cpu[i] = 0xDEADBEEF; }

    UINT32 *batch = VirtualAlloc(NULL, BATCH_MAX, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    size_t got = load("batch", 0, batch, BATCH_MAX);
    UINT used = check_batch(batch, (UINT)got / 4);
    printf("batch: %u bytes, %d problem(s)\n", used, errors);
    if (errors) return 1;

    void *object = VirtualAlloc(NULL, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    UINT32 ctx_priv[8] = { 0 };
    memcpy(ctx_priv, &object, 8);
    ctx_priv[3] = GetCurrentProcessId();
    ctx_priv[5] = 0x100;
    D3DKMT_CREATECONTEXTVIRTUAL cv = { 0 };
    cv.hDevice = dev.hDevice; cv.ClientHint = D3DKMT_CLIENTHINT_DX12;
    cv.pPrivateDriverData = ctx_priv; cv.PrivateDriverDataSize = sizeof ctx_priv;
    OK(D3DKMTCreateContextVirtual(&cv));
    D3DKMT_CREATESYNCHRONIZATIONOBJECT2 so = { 0 };
    so.hDevice = dev.hDevice; so.Info.Type = D3DDDI_MONITORED_FENCE;
    OK(D3DKMTCreateSynchronizationObject2(&so));

    if (!submit) { printf("dry run: nothing submitted\n"); return 0; }

    static UINT64 descriptor[8];
    static UINT32 priv[20];
    descriptor[0] = (UINT64)batch;
    descriptor[1] = (used + 63) & ~63u;
    priv[0] = 0x001711B3; priv[2] = 4; priv[5] = BATCH_MAX; priv[10] = 1;
    *(UINT64 *)&priv[12] = (UINT64)descriptor;
    D3DKMT_SUBMITCOMMAND sc = { 0 };
    sc.Commands = (D3DGPU_VIRTUAL_ADDRESS)batch;
    sc.CommandLength = BATCH_MAX - 16;
    sc.BroadcastContextCount = 1; sc.BroadcastContext[0] = cv.hContext;
    sc.pPrivateDriverData = priv; sc.PrivateDriverDataSize = sizeof priv;
    fflush(stdout);
    OK(D3DKMTSubmitCommand(&sc));

    UINT64 value = 1;
    D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sig = { 0 };
    sig.hContext = cv.hContext; sig.ObjectCount = 1;
    sig.ObjectHandleArray = &so.hSyncObject; sig.MonitoredFenceValueArray = &value;
    OK(D3DKMTSignalSynchronizationObjectFromGpu(&sig));
    int reached = wait_cpu(dev.hDevice, so.hSyncObject, value);

    D3DKMT_GETDEVICESTATE st = { 0 };
    st.hDevice = dev.hDevice; st.StateType = D3DKMT_DEVICESTATE_EXECUTION;
    OK(D3DKMTGetDeviceState(&st));
    int good = 0;
    for (int i = 0; i < 1024; i++) good += dst->cpu[i] == PATTERN;
    printf("fence %s, execution state %d, %d/1024 dwords copied, first = %08X\n",
           reached ? "reached" : "TIMED OUT", st.ExecutionState, good, dst->cpu[0]);
    return reached && st.ExecutionState == 1 && good == 1024 ? 0 : 1;
}
