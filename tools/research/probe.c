/* Milestone 1: run our own batch on Haswell through Intel's KMD.
 * The private-data layouts below were captured from driver 20.19.15.4531
 * (tools/capture.cpp) and are valid for that build only.
 * Without --submit everything is set up and torn down, but nothing is executed. */
#include <windows.h>
#include <stdio.h>
#include <string.h>

typedef LONG NTSTATUS;
#define NT_SUCCESS(s) ((NTSTATUS)(s) >= 0)
#include <d3dkmthk.h>

#define BATCH_BYTES  0x2000
#define SUBMIT_LEN   (BATCH_BYTES - 16)
#define PENDING      ((NTSTATUS)0x103)

static int step(const char *name, NTSTATUS s)
{
    printf("%-36s 0x%08lX %s\n", name, (unsigned long)s, NT_SUCCESS(s) ? "OK" : "FAILED");
    fflush(stdout);
    return NT_SUCCESS(s);
}

static NTSTATUS query(D3DKMT_HANDLE a, KMTQUERYADAPTERINFOTYPE t, void *p, UINT n)
{
    D3DKMT_QUERYADAPTERINFO q = { 0 };
    q.hAdapter = a; q.Type = t; q.pPrivateDriverData = p; q.PrivateDriverDataSize = n;
    return D3DKMTQueryAdapterInfo(&q);
}

/* Only 8086:0412 with the exact driver build the layouts came from. */
static D3DKMT_HANDLE open_adapter(void)
{
    D3DKMT_ADAPTERINFO info[16];
    D3DKMT_ENUMADAPTERS2 e = { 0 };
    D3DKMT_HANDLE found = 0;
    e.NumAdapters = 16; e.pAdapters = info;
    if (!step("EnumAdapters2", D3DKMTEnumAdapters2(&e))) return 0;

    for (ULONG i = 0; i < e.NumAdapters; i++) {
        D3DKMT_QUERY_DEVICE_IDS id = { 0 };
        D3DKMT_UMD_DRIVER_VERSION v = { 0 };
        D3DKMT_CLOSEADAPTER c = { info[i].hAdapter };
        if (!found
            && NT_SUCCESS(query(info[i].hAdapter, KMTQAITYPE_PHYSICALADAPTERDEVICEIDS, &id, sizeof id))
            && id.DeviceIds.VendorID == 0x8086 && id.DeviceIds.DeviceID == 0x0412
            && NT_SUCCESS(query(info[i].hAdapter, KMTQAITYPE_UMD_DRIVER_VERSION, &v, sizeof v))) {
            unsigned long long x = v.DriverVersion.QuadPart;
            printf("  8086:0412 driver %llu.%llu.%llu.%llu\n",
                   x >> 48, (x >> 32) & 0xFFFF, (x >> 16) & 0xFFFF, x & 0xFFFF);
            if (x == ((20ULL << 48) | (19ULL << 32) | (15ULL << 16) | 4531)) {
                D3DKMT_OPENADAPTERFROMLUID o = { 0 };
                o.AdapterLuid = info[i].AdapterLuid;
                if (step("OpenAdapterFromLuid", D3DKMTOpenAdapterFromLuid(&o))) found = o.hAdapter;
            }
        }
        D3DKMTCloseAdapter(&c);
    }
    return found;
}

/* 4 KB CPU-visible allocation: the descriptor Intel uses for its own
 * MI_STORE_DATA_IMM targets. */
static void output_descriptor(UINT32 *d)
{
    static const struct { UINT off, val; } f[] = {
        { 0x000, 3 }, { 0x008, 6 }, { 0x00C, 0x155 }, { 0x010, 8 }, { 0x014, 0x00200000 },
        { 0x01C, 0x0004010A }, { 0x028, 0x1000 }, { 0x030, 1 }, { 0x034, 1 }, { 0x03C, 1 },
        { 0x040, 6 }, { 0x050, 1 }, { 0x058, 0x1000 }, { 0x05C, 4 }, { 0x060, 4 },
        { 0x0C0, 0x1000 }, { 0x0D0, 0x1000 }, { 0x174, 0x10 }, { 0x3AC, 0x11B30000 } };
    memset(d, 0, 1096);
    for (int i = 0; i < sizeof f / sizeof f[0]; i++) d[f[i].off / 4] = f[i].val;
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

int main(int argc, char **argv)
{
    int submit = argc > 1 && !strcmp(argv[1], "--submit");
    int rc = 1;
    static UINT32 desc[1096 / 4];
    D3DKMT_CREATEDEVICE dev = { 0 };
    D3DKMT_CREATEPAGINGQUEUE pq = { 0 };
    D3DDDI_ALLOCATIONINFO2 ai = { 0 };
    D3DKMT_CREATEALLOCATION ca = { 0 };
    D3DKMT_CREATECONTEXTVIRTUAL cv = { 0 };
    D3DKMT_CREATESYNCHRONIZATIONOBJECT2 so = { 0 };

    D3DKMT_HANDLE adapter = open_adapter();
    if (!adapter) { printf("no supported adapter/driver\n"); return 1; }

    dev.hAdapter = adapter;
    *(UINT *)&dev.Flags = 2;
    if (!step("CreateDevice", D3DKMTCreateDevice(&dev))) goto close_adapter;

    pq.hDevice = dev.hDevice;
    if (!step("CreatePagingQueue", D3DKMTCreatePagingQueue(&pq))) goto destroy_device;

    /* Output buffer: allocate, make resident, map into the GPU, map into the CPU. */
    output_descriptor(desc);
    ai.pPrivateDriverData = desc; ai.PrivateDriverDataSize = sizeof desc;
    ca.hDevice = dev.hDevice; ca.NumAllocations = 1; ca.pAllocationInfo2 = &ai;
    *(UINT *)&ca.Flags = 0x4000;
    if (!step("CreateAllocation2", D3DKMTCreateAllocation2(&ca))) goto destroy_paging;

    D3DDDI_MAKERESIDENT mr = { 0 };
    mr.hPagingQueue = pq.hPagingQueue; mr.NumAllocations = 1; mr.AllocationList = &ai.hAllocation;
    mr.Flags.CantTrimFurther = 1;
    NTSTATUS s = D3DKMTMakeResident(&mr);
    if (!step("MakeResident", s)) goto destroy_alloc;
    UINT64 paging = s == PENDING ? mr.PagingFenceValue : 0;

    D3DDDI_MAPGPUVIRTUALADDRESS map = { 0 };
    map.hPagingQueue = pq.hPagingQueue; map.hAllocation = ai.hAllocation; map.SizeInPages = 1;
    map.MinimumAddress = 0x100000; map.MaximumAddress = 0x80000000ULL;
    s = D3DKMTMapGpuVirtualAddress(&map);
    if (!step("MapGpuVirtualAddress", s)) goto destroy_alloc;
    if (s == PENDING) paging = map.PagingFenceValue;
    if (paging && !wait_cpu(dev.hDevice, pq.hSyncObject, paging)) {
        printf("paging fence timed out\n"); goto destroy_alloc;
    }
    printf("  GPU VA = 0x%llX\n", map.VirtualAddress);

    D3DKMT_LOCK2 lk = { 0 };
    lk.hDevice = dev.hDevice; lk.hAllocation = ai.hAllocation;
    if (!step("Lock2", D3DKMTLock2(&lk))) goto destroy_alloc;
    volatile UINT32 *out = (volatile UINT32 *)lk.pData;
    out[0] = 0xDEADBEEF;

    /* The KMD reads the batch from ordinary process memory. Zeros are MI_NOOP. */
    UINT32 *batch = VirtualAlloc(NULL, BATCH_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    batch[0] = 0x10000002;                  /* MI_STORE_DATA_IMM, PPGTT, 1 dword */
    batch[1] = 0;
    batch[2] = (UINT32)map.VirtualAddress;
    batch[3] = 0xCAFEBABE;
    batch[4] = 0x05000000;                  /* MI_BATCH_BUFFER_END */

    /* Context private data: a pointer to a driver-side object, the process
     * id, and a constant. The object is handed over zeroed. */
    void *object = VirtualAlloc(NULL, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    UINT32 ctx_priv[8] = { 0 };
    memcpy(ctx_priv, &object, 8);
    ctx_priv[3] = GetCurrentProcessId();
    ctx_priv[5] = 0x100;
    cv.hDevice = dev.hDevice; cv.ClientHint = D3DKMT_CLIENTHINT_DX12;
    cv.pPrivateDriverData = ctx_priv; cv.PrivateDriverDataSize = sizeof ctx_priv;
    if (!step("CreateContextVirtual", D3DKMTCreateContextVirtual(&cv))) goto unlock;

    so.hDevice = dev.hDevice; so.Info.Type = D3DDDI_MONITORED_FENCE;
    if (!step("Create monitored fence", D3DKMTCreateSynchronizationObject2(&so))) goto destroy_ctx;

    printf("  batch: %08X %08X %08X %08X %08X\n", batch[0], batch[1], batch[2], batch[3], batch[4]);
    printf("  output before: 0x%08X\n", out[0]);

    if (!submit) {
        printf("dry run: nothing submitted\n");
        rc = 0;
    } else {
        static UINT64 descriptor[8];
        static UINT32 priv[80 / 4];
        D3DKMT_SUBMITCOMMAND sc = { 0 };
        descriptor[0] = (UINT64)batch;
        descriptor[1] = 64;                 /* bytes used, rounded to 64 */
        priv[0x00 / 4] = 0x001711B3;
        priv[0x08 / 4] = 4;
        priv[0x14 / 4] = BATCH_BYTES;
        priv[0x28 / 4] = 1;
        *(UINT64 *)&priv[0x30 / 4] = (UINT64)descriptor;
        sc.Commands = (D3DGPU_VIRTUAL_ADDRESS)batch;
        sc.CommandLength = SUBMIT_LEN;
        sc.BroadcastContextCount = 1; sc.BroadcastContext[0] = cv.hContext;
        sc.pPrivateDriverData = priv; sc.PrivateDriverDataSize = sizeof priv;

        if (step("SubmitCommand", D3DKMTSubmitCommand(&sc))) {
            UINT64 value = 1;
            D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sig = { 0 };
            sig.hContext = cv.hContext; sig.ObjectCount = 1;
            sig.ObjectHandleArray = &so.hSyncObject; sig.MonitoredFenceValueArray = &value;
            if (step("Signal fence from GPU queue", D3DKMTSignalSynchronizationObjectFromGpu(&sig))) {
                int reached = wait_cpu(dev.hDevice, so.hSyncObject, value);
                printf("  fence %s\n  output after:  0x%08X\n", reached ? "reached" : "TIMED OUT", out[0]);
                rc = reached && out[0] == 0xCAFEBABE ? 0 : 1;
            }
        }
        D3DKMT_GETDEVICESTATE st = { 0 };
        st.hDevice = dev.hDevice; st.StateType = D3DKMT_DEVICESTATE_EXECUTION;
        if (step("GetDeviceState", D3DKMTGetDeviceState(&st)))
            printf("  execution state = %d (1 = active)\n", st.ExecutionState);
        printf(rc ? "RESULT: FAILED\n" : "RESULT: the GPU executed our batch\n");
    }

    D3DKMT_DESTROYSYNCHRONIZATIONOBJECT ds = { so.hSyncObject };
    D3DKMTDestroySynchronizationObject(&ds);
destroy_ctx:;
    D3DKMT_DESTROYCONTEXT dc = { cv.hContext };
    D3DKMTDestroyContext(&dc);
unlock:;
    D3DKMT_UNLOCK2 ul = { dev.hDevice, ai.hAllocation };
    D3DKMTUnlock2(&ul);
destroy_alloc:;
    D3DKMT_DESTROYALLOCATION2 da = { 0 };
    da.hDevice = dev.hDevice; da.phAllocationList = &ai.hAllocation; da.AllocationCount = 1;
    D3DKMTDestroyAllocation2(&da);
destroy_paging:;
    D3DDDI_DESTROYPAGINGQUEUE dp = { pq.hPagingQueue };
    D3DKMTDestroyPagingQueue(&dp);
destroy_device:;
    D3DKMT_DESTROYDEVICE dd = { dev.hDevice };
    D3DKMTDestroyDevice(&dd);
close_adapter:;
    D3DKMT_CLOSEADAPTER cl = { adapter };
    D3DKMTCloseAdapter(&cl);
    return rc;
}
