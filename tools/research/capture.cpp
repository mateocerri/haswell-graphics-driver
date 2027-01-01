/* Capture what Intel's D3D12 driver sends to its KMD, inside our own process.
 * Hooks the win32u syscall stubs; runs a plain buffer copy on the official driver.
 * usage: capture.exe [buffer_bytes]     a buffer copy
 *        capture.exe compute            a small compute dispatch
 *        capture.exe compute branch     the same with an if and a loop
 *        capture.exe compute group      12x3x2 threads, dispatched 3x2x2
 *        capture.exe compute math       divisions and math functions, 8 wide
 *        capture.exe compute mathwide   the same in a group large enough for 16
 *        capture.exe compute shared     groupshared memory, barriers and atomics
 *        capture.exe compute sharedwide the same in a group large enough for 16
 *        capture.exe compute spill      more live values than there are registers
 *        capture.exe draw               a triangle: vertex shader, vertex buffer,
 *                                       interpolated colour
 *        capture.exe drawtex            the same, sampling a 4x4 texture
 *        capture.exe drawstate          the same with a depth buffer, culling, blending,
 *                                       an index buffer and two instances
 *        capture.exe drawstate2         the same with every one of those set otherwise
 *        capture.exe drawids            vertex and instance numbers, a per-instance input
 *        capture.exe drawsampler        drawtex with other filters and address modes
 *        capture.exe drawsampler2       drawtex sampling through two samplers
 *        capture.exe drawstencil        draw with a D32S8 buffer and the stencil test
 *        capture.exe drawd16            draw with a D16 depth buffer
 *        capture.exe drawfour           draw into four render targets
 *        capture.exe drawfourkill       the same, discarding
 *        capture.exe drawwire           triangle edges only
 *        capture.exe drawlines          a line strip
 *        capture.exe drawlinelist       lines by pairs
 *        capture.exe drawconstboth      and in both
 *        capture.exe drawconstps        the same in the pixel shader
 *        capture.exe drawconst          a vertex shader reading root constants
 *        capture.exe drawkill           draw with a pixel shader that discards
 *        capture.exe drawderiv          draw with a pixel shader taking derivatives
 *        capture.exe drawbias           drawtex with a level-of-detail bias in the shader
 * The draw modes write each submission to its own captures\<mode>_<n>. */
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <d3d12.h>
#include <d3dcompiler.h>

typedef LONG NTSTATUS;
#include <d3dkmthk.h>

typedef NTSTATUS (NTAPI *KMTFN)(void *);
enum { H_DEVICE, H_CTXV, H_CTX, H_ALLOC, H_MAPVA, H_RESIDENT, H_LOCK2, H_SUBMIT, H_RENDER, H_ESCAPE, H_COUNT };
static const char *names[H_COUNT] = {
    "NtGdiDdDDICreateDevice", "NtGdiDdDDICreateContextVirtual", "NtGdiDdDDICreateContext",
    "NtGdiDdDDICreateAllocation", "NtGdiDdDDIMapGpuVirtualAddress", "NtGdiDdDDIMakeResident",
    "NtGdiDdDDILock2", "NtGdiDdDDISubmitCommand", "NtGdiDdDDIRender", "NtGdiDdDDIEscape" };
static KMTFN orig[H_COUNT];
static CRITICAL_SECTION cs;

static struct { D3DKMT_HANDLE h; UINT64 va; void *cpu; UINT64 bytes;
                UINT cflags, aflags, priv_size; BYTE priv[1096]; } allocs[512];
static int find_alloc(D3DKMT_HANDLE h)
{
    static int n;
    for (int i = 0; i < n; i++) if (allocs[i].h == h) return i;
    if (n == 512) return 511;
    allocs[n].h = h; return n++;
}

static void dump(const char *tag, const void *p, UINT n)
{
    printf("  %s (%u bytes)\n", tag, n);
    if (!p) return;
    const UINT32 *d = (const UINT32 *)p;
    for (UINT i = 0; i < n / 4; i++) {
        if (i % 8 == 0) printf("    +%03X:", i * 4);
        printf(" %08X", d[i]);
        if (i % 8 == 7 || i == n / 4 - 1) printf("\n");
    }
}

/* Read possibly-unmapped memory safely and print only non-zero rows. */
static void peek(const char *tag, UINT64 addr, UINT n)
{
    MEMORY_BASIC_INFORMATION m = { 0 };
    static UINT32 buf[4096];
    SIZE_T got = 0;
    VirtualQuery((void *)addr, &m, sizeof m);
    printf("  %s @%llX state=%lX type=%lX protect=%lX regionbase=%p regionsize=%llX\n", tag, addr,
           m.State, m.Type, m.Protect, m.AllocationBase, (UINT64)m.RegionSize);
    if (n > sizeof buf) n = sizeof buf;
    if (!ReadProcessMemory(GetCurrentProcess(), (void *)addr, buf, n, &got)) { printf("    unreadable\n"); return; }
    for (UINT i = 0; i < n / 4; i += 8) {
        UINT32 any = 0;
        for (UINT k = 0; k < 8; k++) any |= buf[i + k];
        if (!any) continue;
        printf("    +%04X:", i * 4);
        for (UINT k = 0; k < 8; k++) printf(" %08X", buf[i + k]);
        printf("\n");
    }
}

static void report(int id, void *arg, NTSTATUS s)
{
    printf("== %s -> 0x%08lX\n", names[id] + 9, (unsigned long)s);
    switch (id) {
    case H_DEVICE: {
        D3DKMT_CREATEDEVICE *a = (D3DKMT_CREATEDEVICE *)arg;
        printf("  flags=%08X\n", *(UINT *)&a->Flags);
    } break;
    case H_CTXV: {
        D3DKMT_CREATECONTEXTVIRTUAL *a = (D3DKMT_CREATECONTEXTVIRTUAL *)arg;
        printf("  node=%u affinity=%u flags=%08X hint=%d hContext=%08X\n", a->NodeOrdinal,
               a->EngineAffinity, a->Flags.Value, a->ClientHint, a->hContext);
        dump("context private", a->pPrivateDriverData, a->PrivateDriverDataSize);
    } break;
    case H_CTX: {
        D3DKMT_CREATECONTEXT *a = (D3DKMT_CREATECONTEXT *)arg;
        printf("  node=%u flags=%08X hint=%d\n", a->NodeOrdinal, a->Flags.Value, a->ClientHint);
        dump("context private", a->pPrivateDriverData, a->PrivateDriverDataSize);
    } break;
    case H_ALLOC: {
        D3DKMT_CREATEALLOCATION *a = (D3DKMT_CREATEALLOCATION *)arg;
        printf("  flags=%08X n=%u hResource=%08X\n", *(UINT *)&a->Flags, a->NumAllocations, a->hResource);
        dump("global private", a->pPrivateDriverData, a->PrivateDriverDataSize);
        dump("runtime private", a->pPrivateRuntimeData, a->PrivateRuntimeDataSize);
        for (UINT i = 0; i < a->NumAllocations; i++) {
            D3DDDI_ALLOCATIONINFO2 *ai = &a->pAllocationInfo2[i];
            printf("  alloc[%u] h=%08X sysmem=%p flags=%08X priority=%u\n", i, ai->hAllocation,
                   ai->pSystemMem, *(UINT *)&ai->Flags, ai->Priority);
            dump("allocation private", ai->pPrivateDriverData, ai->PrivateDriverDataSize);
            int k = find_alloc(ai->hAllocation);
            allocs[k].cflags = *(UINT *)&a->Flags; allocs[k].aflags = *(UINT *)&ai->Flags;
            if (ai->PrivateDriverDataSize == sizeof allocs[k].priv) {
                memcpy(allocs[k].priv, ai->pPrivateDriverData, sizeof allocs[k].priv);
                allocs[k].priv_size = sizeof allocs[k].priv;
            }
        }
    } break;
    case H_MAPVA: {
        D3DDDI_MAPGPUVIRTUALADDRESS *a = (D3DDDI_MAPGPUVIRTUALADDRESS *)arg;
        printf("  h=%08X pages=%llu offpages=%llu base=%llX min=%llX max=%llX prot=%llX driverprot=%llX -> va=%llX\n",
               a->hAllocation, a->SizeInPages, a->OffsetInPages, a->BaseAddress, a->MinimumAddress,
               a->MaximumAddress, a->Protection.Value, a->DriverProtection, a->VirtualAddress);
        if (a->hAllocation) {
            int i = find_alloc(a->hAllocation);
            allocs[i].va = a->VirtualAddress; allocs[i].bytes = a->SizeInPages * 4096;
        }
    } break;
    case H_RESIDENT: {
        D3DDDI_MAKERESIDENT *a = (D3DDDI_MAKERESIDENT *)arg;
        printf("  n=%u flags=%08X fence=%llu:", a->NumAllocations, *(UINT *)&a->Flags, a->PagingFenceValue);
        for (UINT i = 0; i < a->NumAllocations; i++) printf(" %08X", a->AllocationList[i]);
        printf("\n");
    } break;
    case H_LOCK2: {
        D3DKMT_LOCK2 *a = (D3DKMT_LOCK2 *)arg;
        printf("  h=%08X flags=%08X -> cpu=%p\n", a->hAllocation, a->Flags.Value, a->pData);
        allocs[find_alloc(a->hAllocation)].cpu = a->pData;
    } break;
    case H_SUBMIT: {
        D3DKMT_SUBMITCOMMAND *a = (D3DKMT_SUBMITCOMMAND *)arg;
        printf("  commands=%llX length=%u flags=%08X contexts=%u primaries=%u history=%u\n", a->Commands,
               a->CommandLength, *(UINT *)&a->Flags, a->BroadcastContextCount, a->NumPrimaries, a->NumHistoryBuffers);
        dump("submit private", a->pPrivateDriverData, a->PrivateDriverDataSize);
        peek("commands", a->Commands, a->CommandLength);
        if (a->PrivateDriverDataSize >= 0x38)
            peek("submit private +30 ptr", *(UINT64 *)((char *)a->pPrivateDriverData + 0x30), 256);
        for (int i = 0; i < 512; i++)
            if (allocs[i].cpu && allocs[i].va && a->Commands >= allocs[i].va &&
                a->Commands + a->CommandLength <= allocs[i].va + allocs[i].bytes) {
                printf("  batch lives in allocation %08X\n", allocs[i].h);
                dump("batch", (char *)allocs[i].cpu + (a->Commands - allocs[i].va), a->CommandLength);
                break;
            }
    } break;
    case H_ESCAPE: {
        D3DKMT_ESCAPE *a = (D3DKMT_ESCAPE *)arg;
        printf("  type=%d flags=%08X hContext=%08X\n", a->Type, a->Flags.Value, a->hContext);
        dump("escape private", a->pPrivateDriverData, a->PrivateDriverDataSize);
    } break;
    case H_RENDER: {
        D3DKMT_RENDER *a = (D3DKMT_RENDER *)arg;
        printf("  length=%u allocs=%u patches=%u\n", a->CommandLength, a->AllocationCount, a->PatchLocationCount);
        dump("render private", a->pPrivateDriverData, a->PrivateDriverDataSize);
    } break;
    }
    fflush(stdout);
}

static const char *out_dir = "captures\\bin";
/* Set by the draw modes: each submission gets its own directory. */
static const char *out_mode;

static void save(const char *kind, UINT64 va, const void *p, SIZE_T n)
{
    char path[128];
    static BYTE copy[0x100000];
    SIZE_T got = 0;
    if (n > sizeof copy) n = sizeof copy;
    if (!ReadProcessMemory(GetCurrentProcess(), p, copy, n, &got)) return;
    CreateDirectoryA(out_dir, NULL);
    snprintf(path, sizeof path, "%s\\%s_%06llX.bin", out_dir, kind, va);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(copy, 1, got, f); fclose(f); }
}

/* State of the pointed-to data as the KMD receives it. */
static void before(int id, void *arg)
{
    if (id == H_CTXV) {
        D3DKMT_CREATECONTEXTVIRTUAL *a = (D3DKMT_CREATECONTEXTVIRTUAL *)arg;
        if (a->PrivateDriverDataSize >= 8) {
            printf("-- before CreateContextVirtual pid=%lX tid=%lX\n", GetCurrentProcessId(), GetCurrentThreadId());
            dump("context private", a->pPrivateDriverData, a->PrivateDriverDataSize);
            peek("context private +0 ptr", *(UINT64 *)a->pPrivateDriverData, 128);
        }
    } else if (id == H_SUBMIT) {
        D3DKMT_SUBMITCOMMAND *a = (D3DKMT_SUBMITCOMMAND *)arg;
        printf("-- before SubmitCommand commands=%llX\n", a->Commands);
        static int submits;
        static char numbered[64];
        if (out_mode) {
            snprintf(numbered, sizeof numbered, "captures\\%s_%d", out_mode, submits++);
            out_dir = numbered;
        } else {
            out_dir = submits++ ? "captures\\bin_later" : "captures\\bin";
        }
        save("batch", 0, (void *)a->Commands, a->CommandLength);
        for (int i = 0; i < 512; i++)
            if (allocs[i].cpu && allocs[i].va) save("alloc", allocs[i].va, allocs[i].cpu, allocs[i].bytes);
        {   /* everything replay.c needs to rebuild these buffers */
            char mp[64]; snprintf(mp, sizeof mp, "%s\\manifest.txt", out_dir);
            FILE *m = fopen(mp, "w");
            for (int i = 0; m && i < 512; i++)
                if (allocs[i].va && allocs[i].priv_size) {
                    fprintf(m, "%llX %llX %X %X\n", allocs[i].va, allocs[i].bytes / 4096, allocs[i].cflags, allocs[i].aflags);
                    save("desc", allocs[i].va, allocs[i].priv, allocs[i].priv_size);
                }
            if (m) fclose(m);
        }
        dump("submit private", a->pPrivateDriverData, a->PrivateDriverDataSize);
        if (a->PrivateDriverDataSize >= 0x38)
            peek("submit private +30 ptr", *(UINT64 *)((char *)a->pPrivateDriverData + 0x30), 64);
    }
}

template <int N> static NTSTATUS NTAPI hook(void *arg)
{
    EnterCriticalSection(&cs);
    before(N, arg);
    LeaveCriticalSection(&cs);
    NTSTATUS s = orig[N](arg);
    EnterCriticalSection(&cs);
    report(N, arg, s);
    LeaveCriticalSection(&cs);
    return s;
}

/* Syscall stubs are position independent, so a byte copy serves as the trampoline. */
static bool install(int id, KMTFN fn)
{
    unsigned char *t = (unsigned char *)GetProcAddress(LoadLibraryW(L"win32u.dll"), names[id]);
    if (!t || memcmp(t, "\x4C\x8B\xD1\xB8", 4)) return false;
    void *copy = VirtualAlloc(NULL, 32, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE);
    memcpy(copy, t, 32);
    orig[id] = (KMTFN)copy;
    unsigned char jmp[12] = { 0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0, 0xFF, 0xE0 };
    memcpy(jmp + 2, &fn, 8);
    DWORD old;
    if (!VirtualProtect(t, sizeof jmp, PAGE_EXECUTE_READWRITE, &old)) return false;
    memcpy(t, jmp, sizeof jmp);
    VirtualProtect(t, sizeof jmp, old, &old);
    FlushInstructionCache(GetCurrentProcess(), t, sizeof jmp);
    return true;
}

#define CHECK(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { printf("FAILED %s 0x%08lX\n", #x, hr_); return 1; } } while (0)

static ID3D12Resource *buffer(ID3D12Device *d, D3D12_HEAP_TYPE type, UINT64 n, D3D12_RESOURCE_STATES st)
{
    D3D12_HEAP_PROPERTIES hp = { type };
    D3D12_RESOURCE_DESC rd = { D3D12_RESOURCE_DIMENSION_BUFFER, 0, n, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
                               { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
    ID3D12Resource *r = NULL;
    printf("#### CreateCommittedResource type=%d bytes=%llu\n", type, n);
    d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, st, NULL, IID_PPV_ARGS(&r));
    return r;
}

/* One dispatch of 4 groups of 8 threads writing id * 3 + 7 into a buffer. */
static int compute(ID3D12Device *d, ID3D12CommandQueue *q, ID3D12CommandAllocator *ca,
                   ID3D12GraphicsCommandList *cl, ID3D12Fence *f, int branch, int group, int math, int shared,
                   int spill)
{
    static const char branchy[] =
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID)\n"
        "{ uint v;\n"
        "  [branch] if (id.x & 1) v = o.Load(0) + id.x * 5; else v = id.x + 100;\n"
        "  [loop] for (uint i = 0; i < (id.x & 7); i++) v = v * v + 3;\n"
        "  o.Store(id.x * 4, v); }\n";
    static const char plain[] =
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID)\n"
        "{ o.Store(id.x * 4, id.x * 3 + 7); }\n";
    ID3DBlob *cs, *rsb, *err = NULL;
    ID3D12RootSignature *rs; ID3D12PipelineState *pso;
    static const char grouped[] =
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(12,3,2)] void main(uint3 id : SV_DispatchThreadID, uint3 l : SV_GroupThreadID,\n"
        "                              uint3 g : SV_GroupID)\n"
        "{ uint i = id.x + 36 * (id.y + 6 * id.z);\n"
        "  o.Store(i * 4, l.x + 100 * l.y + 10000 * l.z + 100000 * (g.x + 10 * g.y + 100 * g.z)); }\n";
    /* math: the workgroup size, or 0 */
    char mathy[1024];
    snprintf(mathy, sizeof mathy,
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(%d,1,1)] void main(uint3 id : SV_DispatchThreadID)\n"
        "{ uint at = (id.x & 63) * 64, a = o.Load(at) + id.x * 7, b = o.Load(at + 4) | 1;\n"
        "  float f = a, g = b;\n"
        "  o.Store4(at, uint4(a / b, a %% b, (int)a / (int)b, (int)a %% (int)b));\n"
        "  o.Store4(at + 16, asuint(float4(f / g, sqrt(f), rsqrt(g), pow(f, g))));\n"
        "  o.Store4(at + 32, asuint(float4(sin(f), cos(g), log2(f), exp2(g))));\n"
        "  o.Store4(at + 48, asuint(float4(floor(f * 0.3), frac(g * 0.7), round(f * 0.9), mad(f, g, 2)))); }\n", math);
    /* shared: the workgroup size, or 0 */
    char sharing[1024];
    snprintf(sharing, sizeof sharing,
        "RWByteAddressBuffer o : register(u0);\n"
        "groupshared uint s[%d]; groupshared uint total;\n"
        "[numthreads(%d,1,1)] void main(uint3 id : SV_DispatchThreadID, uint l : SV_GroupIndex)\n"
        "{ s[l] = id.x * 3 + 1; if (l == 0) total = 0;\n"
        "  GroupMemoryBarrierWithGroupSync();\n"
        "  InterlockedAdd(total, s[%d - 1 - l]);\n"
        "  uint old; InterlockedAdd(o[0], 1, old);\n"
        "  AllMemoryBarrierWithGroupSync();\n"
        "  o.Store(id.x * 4 + 4, total + s[(l + 1) %% %d] + old * 0); }\n", shared, shared, shared, shared);
    /* o[] is not allowed on a byte address buffer */
    char *bad = strstr(sharing, "InterlockedAdd(o[0], 1, old);");
    if (bad) memcpy(bad, "o.InterlockedAdd(0, 1, old); ", strlen("InterlockedAdd(o[0], 1, old);"));
    static const char spilled[] =
        "RWByteAddressBuffer o : register(u0);\n"
        "[numthreads(8,1,1)] void main(uint3 id : SV_DispatchThreadID)\n"
        "{ uint a[200];\n"
        "  [unroll] for (uint i = 0; i < 200; i++) a[i] = o.Load(i * 4 + id.x * 4) + id.x;\n"
        "  [unroll] for (uint j = 0; j < 200; j++) o.Store((199 - j) * 4 + id.x * 4, a[j] * 3); }\n";
    const char *hlsl = spill ? spilled : shared ? sharing : math ? mathy : group ? grouped : branch ? branchy : plain;
    CHECK(D3DCompile(hlsl, strlen(hlsl), NULL, NULL, NULL, "main", "cs_5_0", 0, 0, &cs, &err));

    D3D12_ROOT_PARAMETER param = { D3D12_ROOT_PARAMETER_TYPE_UAV };
    D3D12_ROOT_SIGNATURE_DESC rsd = { 1, &param };
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err));
    CHECK(d->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = rs; pd.CS = { cs->GetBufferPointer(), cs->GetBufferSize() };
    CHECK(d->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)));

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC bd = { D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN,
                               { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
    ID3D12Resource *uav;
    CHECK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                     NULL, IID_PPV_ARGS(&uav)));
    ID3D12Resource *down = buffer(d, D3D12_HEAP_TYPE_READBACK, 4096, D3D12_RESOURCE_STATE_COPY_DEST);

    cl->SetComputeRootSignature(rs);
    cl->SetPipelineState(pso);
    cl->SetComputeRootUnorderedAccessView(0, uav->GetGPUVirtualAddress());
    if (group) cl->Dispatch(3, 2, 2); else cl->Dispatch(4, 1, 1);
    CHECK(cl->Close());
    printf("#### ExecuteCommandLists (compute)\n");
    ID3D12CommandList *lists[] = { cl };
    q->ExecuteCommandLists(1, lists);
    CHECK(q->Signal(f, 1));
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    CHECK(f->SetEventOnCompletion(1, ev));
    if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) { printf("dispatch timed out\n"); return 1; }

    /* Copy the result out in a second submission, so the first stays pure compute. */
    CHECK(ca->Reset());
    CHECK(cl->Reset(ca, NULL));
    cl->CopyBufferRegion(down, 0, uav, 0, 4096);
    CHECK(cl->Close());
    printf("#### copy out\n");
    q->ExecuteCommandLists(1, lists);
    CHECK(q->Signal(f, 2));
    CHECK(f->SetEventOnCompletion(2, ev));
    if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) return 1;
    UINT32 *p;
    CHECK(down->Map(0, NULL, (void **)&p));
    printf("#### compute result: %u %u %u %u\n", p[0], p[1], p[2], p[31]);
    return 0;
}

/* Close the list, run it and wait; then open it again. */
static int run_list(ID3D12CommandQueue *q, ID3D12CommandAllocator *ca, ID3D12GraphicsCommandList *cl,
                    ID3D12Fence *f, const char *what)
{
    static UINT64 value;
    CHECK(cl->Close());
    printf("#### ExecuteCommandLists (%s)\n", what);
    ID3D12CommandList *lists[] = { cl };
    q->ExecuteCommandLists(1, lists);
    CHECK(q->Signal(f, ++value));
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    CHECK(f->SetEventOnCompletion(value, ev));
    DWORD waited = WaitForSingleObject(ev, 5000);
    CloseHandle(ev);
    if (waited != WAIT_OBJECT_0) { printf("%s timed out\n", what); return 1; }
    CHECK(ca->Reset());
    CHECK(cl->Reset(ca, NULL));
    return 0;
}

static void transition(ID3D12GraphicsCommandList *cl, ID3D12Resource *r, D3D12_RESOURCE_STATES from,
                       D3D12_RESOURCE_STATES to)
{
    D3D12_RESOURCE_BARRIER b = {};
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    cl->ResourceBarrier(1, &b);
}

/* One triangle into a 64x64 image, through a vertex shader. */
static int draw(ID3D12Device *d, ID3D12CommandQueue *q, ID3D12CommandAllocator *ca,
                ID3D12GraphicsCommandList *cl, ID3D12Fence *f, int textured, int state)
{
    static const char hlsl[] =
        "struct V { float4 position : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };\n"
        "V vs(float2 position : POSITION, float4 color : COLOR, float2 uv : TEXCOORD)\n"
        "{ V v; v.position = float4(position, 0.5, 1); v.color = color; v.uv = uv; return v; }\n"
        "Texture2D t : register(t0); SamplerState s : register(s0); SamplerState s1 : register(s1);\n"
        "float4 ps(V v) : SV_Target\n"
        "{\n"
        "#if defined(FOUR)\n"
        "  return v.color;\n"
        "#elif defined(KILL)\n"
        "  clip(v.color.x - 0.5);\n"
        "  return v.color;\n"
        "#elif defined(DERIV)\n"
        "  return float4(ddx(v.color.x), ddy(v.color.y), ddx_fine(v.uv.x), ddy_fine(v.uv.y));\n"
        "#elif defined(TEXTURED)\n"
        "#if defined(TWO)"
        "\n  return t.Sample(s, v.uv) * t.Sample(s1, v.uv) * v.color;\n"
        "#elif defined(BIAS)\n"
        "  return t.SampleBias(s, v.uv, v.color.x) * v.color;\n"
        "#else\n"
        "  return t.Sample(s, v.uv) * v.color;\n"
        "#endif\n"
        "#else\n"
        "  return v.color;\n"
        "#endif\n"
        "}\n";
    static const char ids_hlsl[] =
        "struct V { float4 position : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };\n"
        "V vs(float2 position : POSITION, float4 color : COLOR, float2 uv : TEXCOORD, float2 shift : SHIFT,\n"
        "     uint vertex : SV_VertexID, uint instance : SV_InstanceID)\n"
        "{ V v; v.position = float4(position + shift, 0.5, 1); v.color = color * (vertex + 1) * (instance + 1);\n"
        "  v.uv = uv; return v; }\n";
    static const char const_hlsl[] =
        "struct V { float4 position : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };\n"
        "cbuffer K { float4 k[8]; };\n"
        "V vs(float2 position : POSITION, float4 color : COLOR, float2 uv : TEXCOORD)\n"
        "{ V v; v.position = float4(position + k[0].xy, 0.5, 1);\n"
        "  v.color = color * k[1] + k[2] * k[3] + k[4] * k[5] + k[6] * k[7]; v.uv = uv; return v; }\n";
    static const char constps_hlsl[] =
        "struct V { float4 position : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };\n"
        "cbuffer K { float4 k[8]; };\n"
        "float4 ps(V v) : SV_Target { return v.color * k[1] + k[2] * k[3] + k[4] * k[5] + k[6] * k[7]; }\n";
    const D3D_SHADER_MACRO macros[] = { { state == 7 ? "KILL" : state == 8 ? "DERIV" : "TEXTURED", "1" }, { state == 5 ? "TWO" : state == 6 ? "BIAS" : "ONE", "1" }, { NULL, NULL } };
    static const char four_hlsl[] =
        "struct V { float4 position : SV_Position; float4 color : COLOR; float2 uv : TEXCOORD; };\n"
        "struct O { float4 a : SV_Target0; float4 b : SV_Target1; float4 c : SV_Target2; float4 d : SV_Target3; };\n"
        "O ps(V v)\n"
        "{\n"
        "#ifdef CUT\n"
        "  clip(v.color.r - v.color.g);\n"
        "#endif\n"
        "  O o; o.a = v.color; o.b = v.color.gbra; o.c = v.color * 0.5; o.d = float4(v.uv, 0, 1); return o; }\n";
    const D3D_SHADER_MACRO cut[] = { { "CUT", "1" }, { NULL, NULL } };
    ID3DBlob *vs, *ps, *rsb, *err = NULL;
    const char *vs_source = state == 3 ? ids_hlsl : state == 13 || state == 15 ? const_hlsl : hlsl;
    CHECK(D3DCompile(vs_source, strlen(vs_source), NULL, NULL, NULL, "vs", "vs_5_0", 0, 0, &vs, &err));
    const char *ps_source = (state == 11 || state == 12) ? four_hlsl : state == 14 || state == 15 ? constps_hlsl : hlsl;
    CHECK(D3DCompile(ps_source, strlen(ps_source), NULL, state == 12 ? cut : textured || state == 7 || state == 8 ? macros : NULL, NULL, "ps", "ps_5_0", 0, 0, &ps, &err));

    D3D12_DESCRIPTOR_RANGE range = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0 };
    D3D12_ROOT_PARAMETER param = {};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    param.DescriptorTable = { 1, &range };
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_STATIC_SAMPLER_DESC sampler = {};
    sampler.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sampler.AddressU = sampler.AddressV = sampler.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    sampler.MaxLOD = D3D12_FLOAT32_MAX;
    if (state == 4) {
        sampler.Filter = D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT;
        sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        sampler.AddressV = D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
    }
    sampler.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_STATIC_SAMPLER_DESC samplers[2] = { sampler, sampler };
    samplers[1].ShaderRegister = 1;
    samplers[1].Filter = D3D12_FILTER_MIN_MAG_MIP_POINT;
    samplers[1].AddressU = samplers[1].AddressV = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    D3D12_ROOT_SIGNATURE_DESC rsd = { textured ? 1u : 0u, &param, textured ? (state == 5 ? 2u : 1u) : 0u, samplers,
                                      D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT };
    if (state >= 13 && state <= 15) {
        param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        param.Constants = { 0, 0, 32 };
        param.ShaderVisibility = state == 13 ? D3D12_SHADER_VISIBILITY_VERTEX : state == 14 ? D3D12_SHADER_VISIBILITY_PIXEL : D3D12_SHADER_VISIBILITY_ALL;
        rsd.NumParameters = 1;
    }
    ID3D12RootSignature *rs;
    CHECK(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err));
    CHECK(d->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs)));

    const D3D12_INPUT_ELEMENT_DESC layout[] = {
        { "POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 24, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0 },
        { "SHIFT", 0, DXGI_FORMAT_R32G32_FLOAT, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 2 },
    };
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pd = {};
    pd.pRootSignature = rs;
    pd.VS = { vs->GetBufferPointer(), vs->GetBufferSize() };
    pd.PS = { ps->GetBufferPointer(), ps->GetBufferSize() };
    pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pd.SampleMask = 0xFFFFFFFF;
    pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pd.RasterizerState.DepthClipEnable = TRUE;
    pd.InputLayout = { layout, state == 3 ? 4u : 3u };
    pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pd.NumRenderTargets = 1;
    pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    pd.SampleDesc.Count = 1;
    if (state == 1 || state == 2) {
        D3D12_RENDER_TARGET_BLEND_DESC *b = &pd.BlendState.RenderTarget[0];
        b->BlendEnable = TRUE;
        b->SrcBlend = state == 1 ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_ONE;
        b->DestBlend = state == 1 ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_DEST_COLOR;
        b->BlendOp = state == 1 ? D3D12_BLEND_OP_ADD : D3D12_BLEND_OP_REV_SUBTRACT;
        b->SrcBlendAlpha = D3D12_BLEND_ONE;
        b->DestBlendAlpha = D3D12_BLEND_ZERO;
        b->BlendOpAlpha = D3D12_BLEND_OP_ADD;
        if (state == 2) b->RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN;
        pd.RasterizerState.CullMode = state == 1 ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_FRONT;
        pd.RasterizerState.FrontCounterClockwise = state == 2;
        pd.DepthStencilState.DepthEnable = TRUE;
        pd.DepthStencilState.DepthWriteMask = state == 1 ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
        pd.DepthStencilState.DepthFunc = state == 1 ? D3D12_COMPARISON_FUNC_LESS : D3D12_COMPARISON_FUNC_GREATER_EQUAL;
        pd.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    }
    if (state == 9) {
        D3D12_DEPTH_STENCIL_DESC *z = &pd.DepthStencilState;
        z->DepthEnable = TRUE;
        z->DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        z->DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        z->StencilEnable = TRUE;
        z->StencilReadMask = 0x5A;
        z->StencilWriteMask = 0xA5;
        z->FrontFace = { D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_INCR_SAT, D3D12_STENCIL_OP_INVERT,
                         D3D12_COMPARISON_FUNC_EQUAL };
        z->BackFace = { D3D12_STENCIL_OP_DECR, D3D12_STENCIL_OP_ZERO, D3D12_STENCIL_OP_INCR,
                        D3D12_COMPARISON_FUNC_NOT_EQUAL };
        pd.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
    }
    if (state == 10) {
        pd.DepthStencilState.DepthEnable = TRUE;
        pd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
        pd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS;
        pd.DSVFormat = DXGI_FORMAT_D16_UNORM;
    }
    if ((state == 11 || state == 12)) {
        pd.NumRenderTargets = 4;
        pd.BlendState.IndependentBlendEnable = TRUE;
        for (int i = 0; i < 4; i++) {
            pd.RTVFormats[i] = DXGI_FORMAT_R8G8B8A8_UNORM;
            pd.BlendState.RenderTarget[i] = pd.BlendState.RenderTarget[0];
        }
        pd.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED;
    }
    if (state == 16) pd.RasterizerState.FillMode = D3D12_FILL_MODE_WIREFRAME;
    if (state == 17 || state == 18) pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
    ID3D12PipelineState *pso;
    CHECK(d->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso)));

    D3D12_HEAP_PROPERTIES hp = { D3D12_HEAP_TYPE_DEFAULT };
    D3D12_RESOURCE_DESC image = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, 64, 64, 1, 1,
                                  DXGI_FORMAT_R8G8B8A8_UNORM, { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN,
                                  D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET };
    ID3D12Resource *target;
    CHECK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &image, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                     NULL, IID_PPV_ARGS(&target)));
    D3D12_DESCRIPTOR_HEAP_DESC hd = { D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 4 };
    ID3D12DescriptorHeap *rtvs, *srvs;
    CHECK(d->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvs)));
    d->CreateRenderTargetView(target, NULL, rtvs->GetCPUDescriptorHandleForHeapStart());
    D3D12_CPU_DESCRIPTOR_HANDLE all[4] = { rtvs->GetCPUDescriptorHandleForHeapStart() };
    for (int i = 1; i < 4; i++) {
        ID3D12Resource *other;
        CHECK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &image, D3D12_RESOURCE_STATE_RENDER_TARGET,
                                         NULL, IID_PPV_ARGS(&other)));
        all[i].ptr = all[0].ptr + i * d->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        d->CreateRenderTargetView(other, NULL, all[i]);
    }

    D3D12_RESOURCE_DESC small_image = image;
    small_image.Width = 4;
    small_image.Height = 4;
    small_image.Flags = D3D12_RESOURCE_FLAG_NONE;
    ID3D12Resource *texture = NULL;
    void *mapped;
    if (textured) {
        CHECK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &small_image,
                                         D3D12_RESOURCE_STATE_COPY_DEST, NULL, IID_PPV_ARGS(&texture)));
        ID3D12Resource *upload = buffer(d, D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
        CHECK(upload->Map(0, NULL, &mapped));
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                ((UINT32 *)mapped)[y * 64 + x] = 0xFF000000u | (x * 80) | ((y * 80) << 8) | 0x400000u;
        upload->Unmap(0, NULL);
        D3D12_TEXTURE_COPY_LOCATION to = { texture, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
        D3D12_TEXTURE_COPY_LOCATION from = { upload, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
        from.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM, 4, 4, 1, 256 };
        cl->CopyTextureRegion(&to, 0, 0, 0, &from, NULL);
        transition(cl, texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
        if (run_list(q, ca, cl, f, "texture upload")) return 1;

        D3D12_DESCRIPTOR_HEAP_DESC sh = { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1,
                                          D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
        CHECK(d->CreateDescriptorHeap(&sh, IID_PPV_ARGS(&srvs)));
        d->CreateShaderResourceView(texture, NULL, srvs->GetCPUDescriptorHandleForHeapStart());
    }

    /* position, colour, texture coordinate */
    static const float vertices[3][8] = {
        { -0.8f, -0.8f, 1, 0, 0, 1, 0, 1 },
        { 0.0f, 0.8f, 0, 1, 0, 1, 0.5f, 0 },
        { 0.8f, -0.8f, 0, 0, 1, 1, 1, 1 },
    };
    ID3D12Resource *vb = buffer(d, D3D12_HEAP_TYPE_UPLOAD, sizeof vertices, D3D12_RESOURCE_STATE_GENERIC_READ);
    CHECK(vb->Map(0, NULL, &mapped));
    memcpy(mapped, vertices, sizeof vertices);
    vb->Unmap(0, NULL);
    D3D12_VERTEX_BUFFER_VIEW view = { vb->GetGPUVirtualAddress(), sizeof vertices, sizeof vertices[0] };

    D3D12_VIEWPORT viewport = { 0, 0, 64, 64, 0, 1 };
    D3D12_RECT scissor = { 0, 0, 64, 64 };
    D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvs->GetCPUDescriptorHandleForHeapStart();
    cl->SetGraphicsRootSignature(rs);
    cl->SetPipelineState(pso);
    if (state >= 13 && state <= 15) {
        // values to find in a capture; only k[1] changes what is drawn
        float k[32];
        for (int i = 0; i < 32; i++) k[i] = i < 4 ? 0.0f : i < 8 ? 1.0f : 1e-6f * (float)i;
        cl->SetGraphicsRoot32BitConstants(0, 32, k, 0);
    }
    if (textured) {
        cl->SetDescriptorHeaps(1, &srvs);
        cl->SetGraphicsRootDescriptorTable(0, srvs->GetGPUDescriptorHandleForHeapStart());
    }
    cl->RSSetViewports(1, &viewport);
    cl->RSSetScissorRects(1, &scissor);
    D3D12_CPU_DESCRIPTOR_HANDLE dsv = {};
    D3D12_INDEX_BUFFER_VIEW indices = {};
    if (state == 1 || state == 2 || state == 9 || state == 10) {
        D3D12_RESOURCE_DESC depth = image;
        depth.Format = state == 9 ? DXGI_FORMAT_D32_FLOAT_S8X24_UINT
                     : state == 10 ? DXGI_FORMAT_D16_UNORM : DXGI_FORMAT_D32_FLOAT;
        depth.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        ID3D12Resource *depth_buffer;
        CHECK(d->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &depth, D3D12_RESOURCE_STATE_DEPTH_WRITE,
                                         NULL, IID_PPV_ARGS(&depth_buffer)));
        D3D12_DESCRIPTOR_HEAP_DESC dh = { D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1 };
        ID3D12DescriptorHeap *dsvs;
        CHECK(d->CreateDescriptorHeap(&dh, IID_PPV_ARGS(&dsvs)));
        dsv = dsvs->GetCPUDescriptorHandleForHeapStart();
        d->CreateDepthStencilView(depth_buffer, NULL, dsv);
        cl->ClearDepthStencilView(dsv, state == 9 ? D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL : D3D12_CLEAR_FLAG_DEPTH,
                                  state == 2 ? 0.25f : 1.0f, 0x11, 0, NULL);
        if (state == 9) cl->OMSetStencilRef(0x33);
        const float black[4] = { 0, 0, 0, 0 };
        cl->ClearRenderTargetView(rtv, black, 0, NULL);

        ID3D12Resource *ib = buffer(d, D3D12_HEAP_TYPE_UPLOAD, 64, D3D12_RESOURCE_STATE_GENERIC_READ);
        CHECK(ib->Map(0, NULL, &mapped));
        const UINT16 half[3] = { 0, 1, 2 };
        const UINT32 full[3] = { 0, 1, 2 };
        if (state == 1) memcpy(mapped, half, sizeof half);
        else memcpy(mapped, full, sizeof full);
        ib->Unmap(0, NULL);
        indices.BufferLocation = ib->GetGPUVirtualAddress();
        indices.SizeInBytes = state == 1 ? sizeof half : sizeof full;
        indices.Format = state == 1 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT;
    }
    if ((state == 11 || state == 12)) cl->OMSetRenderTargets(4, all, FALSE, NULL);
    else cl->OMSetRenderTargets(1, &rtv, FALSE, state == 1 || state == 2 || state == 9 || state == 10 ? &dsv : NULL);
    cl->IASetPrimitiveTopology(state == 17 ? D3D_PRIMITIVE_TOPOLOGY_LINESTRIP : state == 18 ? D3D_PRIMITIVE_TOPOLOGY_LINELIST : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl->IASetVertexBuffers(0, 1, &view);
    if (state == 3) {
        D3D12_VERTEX_BUFFER_VIEW shifts = { vb->GetGPUVirtualAddress(), 32, 8 };
        cl->IASetVertexBuffers(1, 1, &shifts);
        cl->DrawInstanced(3, 4, 0, 0);
    } else if (state && state < 4) {
        cl->IASetIndexBuffer(&indices);
        if (state == 1) cl->DrawIndexedInstanced(3, 2, 0, 0, 0);
        else cl->DrawIndexedInstanced(3, 1, 0, 0, 5);
    } else {
        cl->DrawInstanced(3, 1, 0, 0);
    }
    if (run_list(q, ca, cl, f, "draw")) return 1;

    transition(cl, target, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
    ID3D12Resource *down = buffer(d, D3D12_HEAP_TYPE_READBACK, 256 * 64, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION to = { down, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
    to.PlacedFootprint.Footprint = { DXGI_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 256 };
    D3D12_TEXTURE_COPY_LOCATION from = { target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
    cl->CopyTextureRegion(&to, 0, 0, 0, &from, NULL);
    if (run_list(q, ca, cl, f, "copy out")) return 1;
    CHECK(down->Map(0, NULL, &mapped));
    const UINT32 *p = (const UINT32 *)mapped;
    printf("#### pixels: corner %08X, centre %08X\n", p[0], p[32 * 64 + 32]);
    return 0;
}

int main(int argc, char **argv)
{
    int is_compute = argc > 1 && !strcmp(argv[1], "compute");
    int state = argc > 1 && !strcmp(argv[1], "drawstate") ? 1 : argc > 1 && !strcmp(argv[1], "drawstate2") ? 2 : argc > 1 && !strcmp(argv[1], "drawids") ? 3 : argc > 1 && !strcmp(argv[1], "drawsampler") ? 4 : argc > 1 && !strcmp(argv[1], "drawsampler2") ? 5 : argc > 1 && !strcmp(argv[1], "drawbias") ? 6 : argc > 1 && !strcmp(argv[1], "drawkill") ? 7 : argc > 1 && !strcmp(argv[1], "drawderiv") ? 8 : argc > 1 && !strcmp(argv[1], "drawstencil") ? 9 : argc > 1 && !strcmp(argv[1], "drawd16") ? 10 : argc > 1 && !strcmp(argv[1], "drawfour") ? 11 : argc > 1 && !strcmp(argv[1], "drawfourkill") ? 12 : argc > 1 && !strcmp(argv[1], "drawconst") ? 13 : argc > 1 && !strcmp(argv[1], "drawconstps") ? 14 : argc > 1 && !strcmp(argv[1], "drawconstboth") ? 15 : argc > 1 && !strcmp(argv[1], "drawwire") ? 16 : argc > 1 && !strcmp(argv[1], "drawlines") ? 17 : argc > 1 && !strcmp(argv[1], "drawlinelist") ? 18 : 0;
    int is_draw = state || (argc > 1 && (!strcmp(argv[1], "draw") || !strcmp(argv[1], "drawtex")));
    if (is_draw) out_mode = argv[1];
    UINT64 bytes = argc > 1 && !is_compute && !is_draw ? strtoull(argv[1], NULL, 0) : 4096;
    InitializeCriticalSection(&cs);
    KMTFN hooks[H_COUNT] = { hook<0>, hook<1>, hook<2>, hook<3>, hook<4>, hook<5>, hook<6>, hook<7>, hook<8>, hook<9> };
    for (int i = 0; i < H_COUNT; i++)
        if (!install(i, hooks[i])) { printf("cannot hook %s\n", names[i]); return 1; }

    ID3D12Device *d; ID3D12CommandQueue *q; ID3D12CommandAllocator *ca;
    ID3D12GraphicsCommandList *cl; ID3D12Fence *f;
    printf("#### D3D12CreateDevice\n");
    CHECK(D3D12CreateDevice(NULL, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&d)));
    D3D12_COMMAND_QUEUE_DESC qd = { D3D12_COMMAND_LIST_TYPE_DIRECT };
    printf("#### queue, allocator, list\n");
    CHECK(d->CreateCommandQueue(&qd, IID_PPV_ARGS(&q)));
    CHECK(d->CreateCommandAllocator(qd.Type, IID_PPV_ARGS(&ca)));
    CHECK(d->CreateCommandList(0, qd.Type, ca, NULL, IID_PPV_ARGS(&cl)));
    CHECK(d->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&f)));

    if (is_draw) return draw(d, q, ca, cl, f, !strcmp(argv[1], "drawtex") || (state >= 4 && state <= 6), state);
    if (is_compute) return compute(d, q, ca, cl, f, argc > 2 && !strcmp(argv[2], "branch"),
                                  argc > 2 && !strcmp(argv[2], "group"),
                                  argc > 2 && !strcmp(argv[2], "math") ? 8 :
                                  argc > 2 && !strcmp(argv[2], "mathwide") ? 1024 : 0,
                                  argc > 2 && !strcmp(argv[2], "shared") ? 64 :
                                  argc > 2 && !strcmp(argv[2], "sharedwide") ? 1024 : 0,
                                  argc > 2 && !strcmp(argv[2], "spill"));

    ID3D12Resource *up = buffer(d, D3D12_HEAP_TYPE_UPLOAD, bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
    ID3D12Resource *down = buffer(d, D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
    if (!up || !down) return 1;
    UINT32 *p;
    CHECK(up->Map(0, NULL, (void **)&p));
    for (UINT64 i = 0; i < bytes / 4; i++) p[i] = 0x11223344;
    up->Unmap(0, NULL);

    cl->CopyBufferRegion(down, 0, up, 0, bytes);
    CHECK(cl->Close());
    printf("#### ExecuteCommandLists\n");
    ID3D12CommandList *lists[] = { cl };
    q->ExecuteCommandLists(1, lists);
    CHECK(q->Signal(f, 1));
    HANDLE ev = CreateEventW(NULL, FALSE, FALSE, NULL);
    CHECK(f->SetEventOnCompletion(1, ev));
    if (WaitForSingleObject(ev, 5000) != WAIT_OBJECT_0) { printf("copy timed out\n"); return 1; }
    CHECK(down->Map(0, NULL, (void **)&p));
    printf("#### copy result: %08X\n", p[0]);
    return 0;
}
