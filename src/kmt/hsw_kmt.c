#include <stdio.h>
#include <string.h>
#include "hsw_kmt.h"

#define NT_SUCCESS(s) ((NTSTATUS)(s) >= 0)
#define PENDING       ((NTSTATUS)0x103)

static int failed(const char *what, NTSTATUS s)
{
    if (NT_SUCCESS(s)) return 0;
    printf("FAILED %s 0x%08lX\n", what, (unsigned long)s);
    return 1;
}
#define TRY(call) do { if (failed(#call, (call))) return 1; } while (0)

static int wait_cpu(hsw_device *dev, D3DKMT_HANDLE sync, UINT64 value)
{
    D3DKMT_WAITFORSYNCHRONIZATIONOBJECTFROMCPU w = { 0 };
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    w.hDevice = dev->device; w.ObjectCount = 1; w.ObjectHandleArray = &sync;
    w.FenceValueArray = &value; w.hAsyncEvent = ev;
    int ok = !failed("WaitForSynchronizationObjectFromCpu", D3DKMTWaitForSynchronizationObjectFromCpu(&w))
          && WaitForSingleObject(ev, 5000) == WAIT_OBJECT_0;
    CloseHandle(ev);
    if (!ok) printf("fence wait failed\n");
    return !ok;
}

/* Only the hardware and driver build that have been tested. */
static D3DKMT_HANDLE find_adapter(void)
{
    D3DKMT_ADAPTERINFO info[16];
    D3DKMT_ENUMADAPTERS2 e = { 16, info };
    if (failed("EnumAdapters2", D3DKMTEnumAdapters2(&e))) return 0;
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
    printf("no supported adapter and driver (8086:0412, 20.19.15.4531)\n");
    return 0;
}

int hsw_open(hsw_device *dev)
{
    memset(dev, 0, sizeof *dev);
    dev->adapter = find_adapter();
    if (!dev->adapter) return 1;

    D3DKMT_CREATEDEVICE cd = { 0 };
    cd.hAdapter = dev->adapter;
    *(UINT *)&cd.Flags = 2;
    TRY(D3DKMTCreateDevice(&cd));
    dev->device = cd.hDevice;

    D3DKMT_CREATEPAGINGQUEUE pq = { 0 };
    pq.hDevice = dev->device;
    TRY(D3DKMTCreatePagingQueue(&pq));
    dev->paging_queue = pq.hPagingQueue;
    dev->paging_sync = pq.hSyncObject;

    /* Context private data: pointer to a driver-side object (zeroed), process
     * id, and a constant. */
    dev->context_object = VirtualAlloc(NULL, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    UINT32 priv[8] = { 0 };
    memcpy(priv, &dev->context_object, 8);
    priv[3] = GetCurrentProcessId();
    priv[5] = 0x100;
    D3DKMT_CREATECONTEXTVIRTUAL cv = { 0 };
    cv.hDevice = dev->device; cv.ClientHint = D3DKMT_CLIENTHINT_DX12;
    cv.pPrivateDriverData = priv; cv.PrivateDriverDataSize = sizeof priv;
    TRY(D3DKMTCreateContextVirtual(&cv));
    dev->context = cv.hContext;

    D3DKMT_CREATESYNCHRONIZATIONOBJECT2 so = { 0 };
    so.hDevice = dev->device; so.Info.Type = D3DDDI_MONITORED_FENCE;
    TRY(D3DKMTCreateSynchronizationObject2(&so));
    dev->fence = so.hSyncObject;
    return 0;
}

int hsw_bo_create(hsw_device *dev, hsw_bo *bo, const void *desc, UINT create_flags,
                  UINT alloc_flags, UINT64 va, UINT64 pages)
{
    BYTE priv[HSW_DESC_BYTES];
    D3DDDI_ALLOCATIONINFO2 ai = { 0 };
    D3DKMT_CREATEALLOCATION ca = { 0 };
    memcpy(priv, desc, sizeof priv);
    ai.pPrivateDriverData = priv; ai.PrivateDriverDataSize = sizeof priv;
    *(UINT *)&ai.Flags = alloc_flags;
    ca.hDevice = dev->device; ca.NumAllocations = 1; ca.pAllocationInfo2 = &ai;
    *(UINT *)&ca.Flags = create_flags;
    TRY(D3DKMTCreateAllocation2(&ca));
    bo->handle = ai.hAllocation;

    UINT64 paging = 0;
    D3DDDI_MAKERESIDENT mr = { 0 };
    mr.hPagingQueue = dev->paging_queue; mr.NumAllocations = 1; mr.AllocationList = &bo->handle;
    mr.Flags.CantTrimFurther = 1;
    NTSTATUS s = D3DKMTMakeResident(&mr);
    if (failed("MakeResident", s)) return 1;
    if (s == PENDING) paging = mr.PagingFenceValue;

    D3DDDI_MAPGPUVIRTUALADDRESS map = { 0 };
    map.hPagingQueue = dev->paging_queue; map.hAllocation = bo->handle;
    map.BaseAddress = va; map.SizeInPages = pages;
    s = D3DKMTMapGpuVirtualAddress(&map);
    if (failed("MapGpuVirtualAddress", s)) return 1;
    if (map.VirtualAddress != va) { printf("GPU address 0x%llX not available\n", va); return 1; }
    if (s == PENDING) paging = map.PagingFenceValue;
    if (paging && wait_cpu(dev, dev->paging_sync, paging)) return 1;

    D3DKMT_LOCK2 lk = { 0 };
    lk.hDevice = dev->device; lk.hAllocation = bo->handle;
    TRY(D3DKMTLock2(&lk));
    bo->cpu = lk.pData;
    bo->va = va;
    bo->size = pages * 4096;
    return 0;
}

int hsw_bo_alloc(hsw_device *dev, hsw_bo *bo, UINT64 va, UINT64 size)
{
    /* Captured descriptor of a CPU-visible linear buffer. Only the three size
     * fields vary; the meaning of most of the others is unknown. */
    static const struct { UINT off, val; } fixed[] = {
        { 0x000, 3 }, { 0x008, 6 }, { 0x00C, 0x155 }, { 0x010, 8 }, { 0x014, 0x00200000 },
        { 0x01C, 0x0004010A }, { 0x030, 1 }, { 0x034, 1 }, { 0x03C, 1 }, { 0x040, 6 },
        { 0x050, 1 }, { 0x058, 0x1000 }, { 0x05C, 4 }, { 0x060, 4 }, { 0x174, 0x10 },
        { 0x3AC, 0x11B30000 } };
    UINT32 desc[HSW_DESC_BYTES / 4] = { 0 };
    UINT64 pages = (size + 4095) / 4096;
    for (int i = 0; i < sizeof fixed / sizeof fixed[0]; i++) desc[fixed[i].off / 4] = fixed[i].val;
    desc[0x028 / 4] = desc[0x0C0 / 4] = desc[0x0D0 / 4] = (UINT32)(pages * 4096);
    return hsw_bo_create(dev, bo, desc, 0x4000, 0, va, pages);
}

int hsw_submit(hsw_device *dev, const UINT32 *batch, UINT used)
{
    static UINT64 descriptor[8];
    static UINT32 priv[20];
    descriptor[0] = (UINT64)batch;
    descriptor[1] = (used + 63) & ~63u;
    priv[0] = 0x001711B3; priv[2] = 4; priv[5] = HSW_BATCH_BYTES; priv[10] = 1;
    *(UINT64 *)&priv[12] = (UINT64)descriptor;

    D3DKMT_SUBMITCOMMAND sc = { 0 };
    sc.Commands = (D3DGPU_VIRTUAL_ADDRESS)batch;
    sc.CommandLength = HSW_BATCH_BYTES - 16;
    sc.BroadcastContextCount = 1; sc.BroadcastContext[0] = dev->context;
    sc.pPrivateDriverData = priv; sc.PrivateDriverDataSize = sizeof priv;
    fflush(stdout);
    TRY(D3DKMTSubmitCommand(&sc));

    UINT64 value = ++dev->fence_value;
    D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU sig = { 0 };
    sig.hContext = dev->context; sig.ObjectCount = 1;
    sig.ObjectHandleArray = &dev->fence; sig.MonitoredFenceValueArray = &value;
    TRY(D3DKMTSignalSynchronizationObjectFromGpu(&sig));
    if (wait_cpu(dev, dev->fence, value)) return 1;

    D3DKMT_GETDEVICESTATE st = { 0 };
    st.hDevice = dev->device; st.StateType = D3DKMT_DEVICESTATE_EXECUTION;
    TRY(D3DKMTGetDeviceState(&st));
    if (st.ExecutionState != D3DKMT_DEVICEEXECUTION_ACTIVE) {
        printf("device lost, execution state %d\n", st.ExecutionState);
        return 1;
    }
    return 0;
}
