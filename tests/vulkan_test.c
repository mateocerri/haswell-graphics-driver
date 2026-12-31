/* A plain Vulkan compute program run on our driver. By default it loads the
 * driver DLL directly, so no Vulkan loader is needed. Given the path of the
 * Khronos loader it goes through that instead, like any application.
 * usage: vulkan_test.exe --submit [path\to\vulkan-1.dll] */
#define VK_NO_PROTOTYPES
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <windows.h>
#include <vulkan/vulkan_core.h>

#define INVOCATIONS 1024
#define IN_BYTES    (256 * 4)
#define OUT_BYTES   (16384 * 4)
#define SHORT       24              /* how many results the second pass has no room for */

#define FUNCTIONS(X) \
    X(DestroyInstance) X(EnumeratePhysicalDevices) X(GetPhysicalDeviceProperties) \
    X(CreateDevice) X(DestroyDevice) X(GetDeviceQueue) X(AllocateMemory) X(FreeMemory) X(MapMemory) \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory) \
    X(CreateShaderModule) X(DestroyShaderModule) X(CreateDescriptorSetLayout) X(CreatePipelineLayout) \
    X(CreateComputePipelines) X(DestroyPipeline) X(CreateDescriptorPool) X(DestroyDescriptorPool) \
    X(AllocateDescriptorSets) X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool) \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer) X(CmdBindPipeline) \
    X(CmdBindDescriptorSets) X(CmdPushConstants) X(CmdDispatch) X(CreateFence) X(DestroyFence) X(QueueSubmit) X(WaitForFences)

#define DECLARE(name) static PFN_vk##name vk##name;
static PFN_vkCreateInstance vkCreateInstance;
FUNCTIONS(DECLARE)

#define CHECK(call) do { VkResult r_ = (call); if (r_) { printf("FAILED %s: %d\n", #call, r_); return 1; } } while (0)

static uint32_t arithmetic(uint32_t id)
{
    uint32_t v = (id & 255) * 0x9E3779B9u + 12345;
    uint32_t r = v * 2654435761u + (v >> 7) - id;
    r ^= (int32_t)(v - 1000u) < 0 ? 0x80000000u : 1u;
    r += (id > 100 && (v & 1)) ? 5 : 0;
    return r;
}

static uint32_t collatz(uint32_t id)
{
    uint32_t n = id + 1, steps = 0;
    while (n != 1) {
        n = n & 1 ? n * 3 + 1 : n >> 1;
        if (++steps >= 1000) break;
    }
    return steps;
}

static uint32_t primes(uint32_t id)
{
    for (uint32_t d = 2; d * d <= id; d++)
        if (id % d == 0) return 0;
    return id > 1;
}

static uint32_t grid(uint32_t at)
{
    uint32_t x = at % 15, y = at / 15 % 6, z = at / 90;
    uint32_t lx = x % 5, ly = y % 3, lz = z % 3;
    return lx + 10 * ly + 100 * lz + 1000 * (x / 5) + 10000 * (y / 3) + 100000 * (z / 3) +
           1000000 * (lx + 5 * (ly + 3 * lz));
}

static uint32_t full(uint32_t at)
{
    uint32_t x = at % 64, y = at / 64;
    return ((x % 32 + 32 * y) & 255) * 0x9E3779B9u + 12345 + x / 32;
}

static uint32_t math_reference(uint32_t id, uint32_t v)
{
    int32_t s = (int32_t)v;
    float a = (float)((int)(v >> 16) - 32768) * 0.25f;
    float b = (id & 7) == 0 ? a : (float)((int)(v & 0xffff) - 32768) * 0.5f;
    float c = a - b, abs_a = a < 0 ? -a : a, low = b < 100 ? b : 100, m = abs_a > low ? abs_a : low;
    uint32_t r = (uint32_t)(c < 0 ? 0 : c > 5000 ? 5000 : c);
    r = r * 31 + (uint32_t)(int32_t)m;
    r = r * 31 + (uint32_t)(int32_t)-c;
    r = r * 31 + (a < b ? 1 : 0) + (a >= b ? 2 : 0) + (a != b ? 4 : 0) + (a <= b ? 8 : 0) + (a > b ? 16 : 0) +
        (a == b ? 32 : 0);
    r = r * 31 + (uint32_t)(s >> (id & 31));
    r = r * 31 + (s < 0 ? 0u - v : v) + (0u - v);
    r = r * 31 + (uint32_t)(s < -7 ? s : -7) + (uint32_t)(s < -1000 ? -1000 : s > 1000 ? 1000 : s);
    r = r * 31 + (v > 1000 ? v : 1000) + (v < 5 ? 5 : v > 77 ? 77 : v);
    return r;
}

static uint32_t math(uint32_t at) { return math_reference(at, (at & 255) * 0x9E3779B9u + 12345); }


static uint32_t divide_reference(uint32_t id, uint32_t v)
{
    int32_t s = (int32_t)v, d = (int32_t)(id & 31) - 16;
    if (!d) d = 7;
    float a = (float)((int)(v >> 16) - 32768) * 0.25f, n = (float)id;
    /* 64 bits, so that INT_MIN / -1 is defined; SPIR-V % takes the sign of d */
    int64_t q = (int64_t)s / d, m = (int64_t)s % d;
    if (m && ((m < 0) != (d < 0))) m += d;
    uint32_t r = v / (id + 1) + v % (id + 3);
    r = r * 31 + v / (v >> 20 | 1);
    r = r * 31 + (uint32_t)q;
    r = r * 31 + (uint32_t)m;
    r = r * 31 + (uint32_t)(int32_t)floorf(a) + (uint32_t)(int32_t)ceilf(a) * 3;
    r = r * 31 + (uint32_t)(int32_t)truncf(a) + (uint32_t)(int32_t)rintf(a) * 3;
    r = r * 31 + (uint32_t)((a - floorf(a)) * 4) + (uint32_t)(int32_t)(a / 8) * 5 +
        (uint32_t)((a - 4 * floorf(a / 4)) * 4);
    r = r * 31 + (uint32_t)(sqrtf(n * n) + 0.5f);
    r = r * 31 + (uint32_t)(int32_t)(a + (16 - a) * 0.25f) + (a >= 0) + (uint32_t)((a > 0) - (a < 0)) * 7;
    r = r * 31 + (uint32_t)((s > 0) - (s < 0)) + (uint32_t)(int32_t)(a * 4 + n);
    return r;
}
static uint32_t divide(uint32_t at) { return divide_reference(at, (at & 255) * 0x9E3779B9u + 12345); }


/* shared.comp: four rounds of s[l] += s[l + 1], which leaves binomial weights */
static uint32_t shared_reference(uint32_t id, uint32_t size)
{
    static const uint32_t weight[5] = { 1, 4, 6, 4, 1 };
    uint32_t first = id / size * size, sum = 0;
    for (uint32_t j = 0; j < 5; j++) sum += weight[j] * ((first + (id - first + j) % size) * 3 + 1);
    return sum;
}

static uint32_t shared_one(uint32_t id) { return shared_reference(id, 8); }
static uint32_t shared_64(uint32_t id) { return shared_reference(id, 64); }
static uint32_t shared_wide(uint32_t id) { return shared_reference(id, 1024); }

#define input_at(n) ((uint32_t)(n) * 0x9E3779B9u + 12345)

/* vectors.comp, one dword of the output: eight per invocation */
static uint32_t float_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static uint32_t vectors_reference(uint32_t at, uint32_t size)
{
    uint32_t id = at / 8, l = id % size, v[4], w[4], sum[4], pick[4], t[4];
    const uint32_t add[4] = { id, id * 2, 5, id >> 1 }, k[4] = { 1, 10, 100, 1000 };
    int greater = 0, below = 1;

    for (int c = 0; c < 4; c++) {
        v[c] = input_at((id & 63) * 4 + c);
        w[c] = input_at(((id + 7) & 63) * 4 + 3 - c);
        sum[c] = (v[c] + w[c] * 3) ^ add[c];
        pick[c] = v[c] > w[c] ? w[c] : sum[c];
        greater |= v[c] > w[c];
        if (c < 2) below &= v[c] < w[c];
        t[c] = sum[c];
    }
    float f[3], g[3];
    for (int c = 0; c < 3; c++) f[c] = (float)(v[c] & 15), g[c] = (float)(w[c] & 15);
    t[id & 3] = 99;
    uint32_t next = id - l + (l + 1) % size, y = (1 + (id & 3) * v[1]) ^ pick[2];

    switch (at % 8) {
    case 0: case 1: case 2: return pick[at % 8];
    case 3:
        return float_bits((f[0] * g[0] + f[1] * g[1] + f[2] * g[2]) * 1000 + (f[1] * g[2] - f[2] * g[1]) * 100 +
                             (f[2] * g[0] - f[0] * g[2]) * 10 + (f[0] * g[1] - f[1] * g[0]));
    case 4: return input_at((next & 63) * 4) + input_at((next & 63) * 4 + 3);
    case 5: return (uint32_t)greater + (below ? 2 : 0) + (uint32_t)(f[0] * 2 + 2) + t[0] + t[1] + t[2] + t[3] +
                   t[(id + 1) & 3] * 7;
    case 6: return (id & 3) * v[0] + y;
    default: return v[id & 3] + w[id & 3] + k[(id >> 2) & 3];
    }
}

static uint32_t vectors(uint32_t at) { return vectors_reference(at, 64); }
static uint32_t vectors_wide(uint32_t at) { return vectors_reference(at, 1024); }

/* calls.comp */
static uint32_t calls_pairs(uint32_t n)
{
    uint32_t count = 0;
    for (uint32_t a = 0; a < 8; a++) {
        if (a == (n & 7)) continue;
        for (uint32_t b = 0; b < 8; b++) {
            if (b > a) break;
            if ((a + b) & 1) continue;
            if (a * b > n) return count + 1000;
            count = (count * 3 + b) & 0xFFFF;
        }
        count += 1;
    }
    return count;
}

static uint32_t calls(uint32_t id)
{
    uint32_t v = input_at(id & 255), of = (v & 7) + 2, multiple = 0, found = 0, low = v & 0xFFFF, sum = id, k = 0, odd = 0;
    if ((id & 15) == 7) return id;
    for (uint32_t m = id; m < id + 32 && !found; m++)
        if (m % of == 0) multiple = m, found = 1;
    sum += low;
    do {
        k++;
        if (k & 1) odd += k;
    } while (k < (v & 15));
    return calls_pairs(v & 63) * 3 + multiple + sum * 5 + low + odd * 100000;
}

/* matrices.comp, one dword of the output: sixteen per invocation */
static uint32_t matrices_reference(uint32_t at, uint32_t size)
{
    static const uint32_t primes[8] = { 2, 3, 5, 7, 11, 13, 17, 19 };
    uint32_t id = at / 16, x[4], y[4], a[3][3], b[2][3];
    for (int c = 0; c < 4; c++) {
        x[c] = input_at((id & 63) * 4 + c) & 7;
        y[c] = input_at(((id + 1) & 63) * 4 + c) & 7;
    }
    for (int r = 0; r < 3; r++) a[0][r] = x[r], a[1][r] = y[r];
    a[2][0] = x[3], a[2][1] = y[3], a[2][2] = 1;
    b[0][0] = y[0], b[0][1] = y[1], b[0][2] = y[3];
    b[1][0] = x[2], b[1][1] = x[3], b[1][2] = x[1];

    uint32_t product[2][3] = { { 0 } }, across[3] = { 0 }, along[3] = { 0 };
    for (int m = 0; m < 3; m++)
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 2; c++) product[c][r] += a[m][r] * b[c][m];
            across[r] += a[m][r] * x[3 - m];
            along[r] += y[2 - m] * a[r][m];
        }
    uint32_t table[16], k = id & 3;
    for (uint32_t j = 0; j < 16; j++) table[j] = j * x[0] + y[1];
    table[id & 15] += 100;
    uint32_t chosen = x[1] & 3, seen = id + (((y[0] + (id & 1)) & 3) == (y[0] & 3) ? 7 : 0);
    uint32_t counter = 3 + primes[id & 7] + primes[x[3] & 7];

    switch (at % 16) {
    case 0: return product[0][0] + product[0][1] * 256 + product[1][2] * 65536;
    case 1: return across[0] + across[1] * 256 + across[2] * 65536;
    case 2: return along[0] + along[1] * 256 + along[2] * 65536;
    case 3: return 2 * a[1][0] + 2 * a[0][2] * 256;
    case 4: return x[0] * y[2] + x[1] * y[2] * 256 + x[0] * y[3] * 65536;
    case 5: return table[(id >> 1) & 15];
    case 6: return chosen + x[2] + chosen * 3 * 100 + id * 10000;
    case 7: return seen + counter * 10000;
    case 8: {           /* the matrix of this group's invocation k */
        uint32_t other = id - id % size + k, m[3][3];
        for (int r = 0; r < 3; r++) {
            m[0][r] = input_at((other & 63) * 4 + r) & 7;
            m[1][r] = input_at(((other + 1) & 63) * 4 + r) & 7;
        }
        m[2][0] = input_at((other & 63) * 4 + 3) & 7;
        m[2][1] = input_at(((other + 1) & 63) * 4 + 3) & 7;
        m[2][2] = 1;
        return m[x[0] % 3][y[1] % 3];
    }
    case 9: return ((id >> 2) & 3) * 201;
    default: return ~0u;
    }
}

static uint32_t matrices(uint32_t at) { return matrices_reference(at, 64); }
static uint32_t matrices_wide(uint32_t at) { return matrices_reference(at, 1024); }

/* switch.comp */
static uint32_t switches(uint32_t id)
{
    uint32_t v = input_at(id & 255), sum = 0;
    for (uint32_t k = 0; k < 8; k++) {
        switch ((v + k) % 7) {
        case 0:
            sum += 1;
            /* falls through */
        case 1:
            sum += 10;
            break;
        default:
            sum += 100;
            break;
        case 2:
        case 3:
            continue;
        case 4:
            if (!(k & 1)) sum += 1000;
            else {
                if (!(id & 1)) continue;
                sum += 5;
            }
            sum += 2;
            break;
        }
        sum += 10000;
    }
    return sum * 1000 + ((v & 3) == 0 ? 7 : (v & 3) == 1 ? 100 : v);
}

static const struct { const char *name; uint32_t (*reference)(uint32_t); uint32_t groups[3], values; } tests[] = {
    { "arithmetic", arithmetic, { 128, 1, 1 }, 1024 }, { "collatz", collatz, { 128, 1, 1 }, 1024 },
    { "primes", primes, { 128, 1, 1 }, 1024 }, { "grid", grid, { 3, 2, 2 }, 540 },
    { "full", full, { 2, 1, 1 }, 1024 }, { "math", math, { 16, 1, 1 }, 1024 },
    { "collatz_wide", collatz, { 1, 1, 1 }, 1024 }, { "math_wide", math, { 1, 1, 1 }, 1024 },
    { "divide", divide, { 16, 1, 1 }, 1024 }, { "divide_wide", divide, { 1, 1, 1 }, 1024 },
    { "vectors", vectors, { 16, 1, 1 }, 8192 }, { "vectors_wide", vectors_wide, { 1, 1, 1 }, 8192 },
    { "matrices", matrices, { 16, 1, 1 }, 16384 }, { "matrices_wide", matrices_wide, { 1, 1, 1 }, 16384 },
    { "switch", switches, { 16, 1, 1 }, 1024 }, { "switch_wide", switches, { 1, 1, 1 }, 1024 },
    { "calls", calls, { 16, 1, 1 }, 1024 }, { "calls_wide", calls, { 1, 1, 1 }, 1024 },
    { "shared", shared_64, { 4, 1, 1 }, 256 }, { "shared_wide", shared_wide, { 1, 1, 1 }, 1024 } };

static PFN_vkGetInstanceProcAddr get;

/* The loader ignores VK_DRIVER_FILES in an elevated process. If this one is,
 * give up that privilege: a test has no use for it. */
static void drop_elevation(void)
{
    HANDLE token;
    SID_IDENTIFIER_AUTHORITY authority = SECURITY_MANDATORY_LABEL_AUTHORITY;
    TOKEN_MANDATORY_LABEL label = { { NULL, SE_GROUP_INTEGRITY } };
    union { TOKEN_MANDATORY_LABEL l; BYTE space[128]; } now;
    DWORD size;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_DEFAULT | TOKEN_QUERY, &token)) return;
    if (GetTokenInformation(token, TokenIntegrityLevel, &now, sizeof now, &size) &&
        *GetSidSubAuthority(now.l.Label.Sid, 0) > SECURITY_MANDATORY_MEDIUM_RID &&
        AllocateAndInitializeSid(&authority, 1, SECURITY_MANDATORY_MEDIUM_RID, 0, 0, 0, 0, 0, 0, 0, &label.Label.Sid)) {
        if (SetTokenInformation(token, TokenIntegrityLevel, &label, sizeof label + GetLengthSid(label.Label.Sid)))
            printf("lowered this elevated process to normal integrity\n");
        FreeSid(label.Label.Sid);
    }
    CloseHandle(token);
}

/* Points the loader at the driver built next to this program, for this process
 * only, and keeps other software's layers out. */
static int load_driver(const char *loader)
{
    char path[MAX_PATH];
    if (loader) {
        drop_elevation();
        DWORD n = GetModuleFileNameA(NULL, path, sizeof path);
        while (n && path[n - 1] != '\\') n--;
        snprintf(path + n, sizeof path - n, "hsw_vulkan.json");
        SetEnvironmentVariableA("VK_DRIVER_FILES", path);
        SetEnvironmentVariableA("VK_LOADER_LAYERS_DISABLE", "~implicit~");
    }
    HMODULE dll = LoadLibraryA(loader ? loader : "hsw_vulkan.dll");
    if (!dll) { printf("cannot load %s\n", loader ? loader : "hsw_vulkan.dll"); return 1; }
    get = (PFN_vkGetInstanceProcAddr)GetProcAddress(dll, loader ? "vkGetInstanceProcAddr" : "vk_icdGetInstanceProcAddr");
    if (!get || !(vkCreateInstance = (PFN_vkCreateInstance)get(NULL, "vkCreateInstance"))) return 1;
    return 0;
}

static int load_functions(VkInstance instance)
{
#define LOAD(name) if (!(vk##name = (PFN_vk##name)get(instance, "vk" #name))) { printf("missing vk" #name "\n"); return 1; }
    FUNCTIONS(LOAD)
    return 0;
}

static VkDevice device;

static int make_buffer(VkDeviceSize size, VkBuffer *buffer, VkDeviceMemory *memory, uint32_t **mapped)
{
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, NULL, 0, size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT };
    CHECK(vkCreateBuffer(device, &bi, NULL, buffer));
    VkMemoryRequirements need;
    vkGetBufferMemoryRequirements(device, *buffer, &need);
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, NULL, need.size, 0 };
    CHECK(vkAllocateMemory(device, &ai, NULL, memory));
    CHECK(vkBindBufferMemory(device, *buffer, *memory, 0));
    CHECK(vkMapMemory(device, *memory, 0, VK_WHOLE_SIZE, 0, (void **)mapped));
    return 0;
}

static int load_shader(const char *name, VkShaderModule *module)
{
    static uint32_t words[16384];
    char path[260];
    snprintf(path, sizeof path, "%s\\%s.spv", SHADER_DIR, name);
    FILE *f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); return 1; }
    size_t n = fread(words, 4, sizeof words / 4, f);
    fclose(f);
    VkShaderModuleCreateInfo info = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, n * 4, words };
    CHECK(vkCreateShaderModule(device, &info, NULL, module));
    return 0;
}

/* buffers.comp: four bindings and push constants, dispatched twice in one
 * command buffer with different constants. */
static int test_buffers(VkQueue queue, VkCommandBuffer commands)
{
    static const uint32_t binding[4] = { 0, 2, 31, 63 };
    VkBuffer buffer[4];
    VkDeviceMemory memory[4];
    uint32_t *data[4];
    for (int i = 0; i < 4; i++)
        if (make_buffer(OUT_BYTES + 8, &buffer[i], &memory[i], &data[i])) return 1;
    uint32_t *a = data[0], *b = data[1], *total = data[2], *out = data[3];
    for (uint32_t i = 0; i < 256; i++) a[i] = i * 0x9E3779B9u + 12345;
    b[0] = 3;
    b[1] = 1000;
    for (uint32_t i = 0; i < 64; i++) b[2 + i] = i * i + 7;
    for (uint32_t i = 0; i < INVOCATIONS; i++) total[i] = i * 5;

    VkDescriptorSetLayoutBinding bindings[4];
    VkDescriptorBufferInfo info[4];
    for (int i = 0; i < 4; i++) {
        bindings[i] = (VkDescriptorSetLayoutBinding){ binding[i], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
                                                      VK_SHADER_STAGE_COMPUTE_BIT };
        info[i] = (VkDescriptorBufferInfo){ buffer[i], 0, VK_WHOLE_SIZE };
    }
    VkDescriptorSetLayoutCreateInfo slci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 4, bindings };
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(device, &slci, NULL, &set_layout));
    VkPushConstantRange range = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 12 };
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &set_layout, 1, &range };
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));
    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &size };
    VkDescriptorPool pool;
    CHECK(vkCreateDescriptorPool(device, &dpci, NULL, &pool));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &set_layout };
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &dsai, &set));
    for (int i = 0; i < 4; i++) {
        VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, binding[i], 0, 1,
                                       VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &info[i] };
        vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
    }

    VkShaderModule module;
    if (load_shader("buffers", &module)) return 1;
    VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
        { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main" },
        layout };
    VkPipeline pipeline;
    CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, NULL, &pipeline));

    const struct { uint32_t scale, bias; float factor; } push[2] = { { 3, 100, 0.5f }, { 7, 9, 2.0f } };
    VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(vkBeginCommandBuffer(commands, &begin));
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
    for (int i = 0; i < 2; i++) {
        vkCmdPushConstants(commands, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 12, &push[i]);
        vkCmdDispatch(commands, INVOCATIONS / 64, 1, 1);
    }
    CHECK(vkEndCommandBuffer(commands));
    VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &commands };
    CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));

    int wrong = 0;
    for (uint32_t id = 0; id < INVOCATIONS; id++) {
        uint32_t sum = id * 5;
        for (int i = 0; i < 2; i++) sum += a[id & 255] * push[i].scale + (id & 63) * (id & 63) + 7 + push[i].bias;
        wrong += total[id] != sum || out[id] != sum + 3000 + (uint32_t)(id * push[1].factor);
    }
    printf("%-12s %4u results, %d wrong\n", "buffers", INVOCATIONS, wrong);
    vkDestroyPipeline(device, pipeline, NULL);
    vkDestroyShaderModule(device, module, NULL);
    vkDestroyDescriptorPool(device, pool, NULL);
    for (int i = 0; i < 4; i++) {
        vkDestroyBuffer(device, buffer[i], NULL);
        vkFreeMemory(device, memory[i], NULL);
    }
    return wrong != 0;
}

int main(int argc, char **argv)
{
    if (argc < 2 || strcmp(argv[1], "--submit")) { printf("usage: vulkan_test.exe --submit\n"); return 0; }
    if (load_driver(argc > 2 ? argv[2] : NULL)) return 1;
    printf("through: %s\n", argc > 2 ? "the Khronos loader" : "the driver directly");

    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
    VkInstance instance;
    CHECK(vkCreateInstance(&ici, NULL, &instance));
    if (load_functions(instance)) return 1;
    uint32_t count = 1;
    VkPhysicalDevice physical;
    CHECK(vkEnumeratePhysicalDevices(instance, &count, &physical));
    if (!count) { printf("no supported GPU\n"); return 1; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(physical, &props);
    printf("device: %s, Vulkan %u.%u\n", props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
           VK_API_VERSION_MINOR(props.apiVersion));

    float priority = 1;
    VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, NULL, 0, 0, 1, &priority };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, NULL, 0, 1, &qi };
    CHECK(vkCreateDevice(physical, &dci, NULL, &device));
    VkQueue queue;
    vkGetDeviceQueue(device, 0, 0, &queue);

    /* The output sits 4 bytes into its buffer, to exercise unaligned offsets,
     * and a neighbour buffer catches writes outside their bounds. */
    VkBuffer in, out, neighbour;
    VkDeviceMemory in_memory, out_memory, neighbour_memory;
    uint32_t *in_data, *out_data, *neighbour_data;
    if (make_buffer(IN_BYTES, &in, &in_memory, &in_data) ||
        make_buffer(4 + OUT_BYTES, &out, &out_memory, &out_data) ||
        make_buffer(OUT_BYTES, &neighbour, &neighbour_memory, &neighbour_data)) return 1;
    for (int i = 0; i < 256; i++) in_data[i] = i * 0x9E3779B9u + 12345;
    memset(neighbour_data, 0x5A, OUT_BYTES);

    VkDescriptorSetLayoutBinding bindings[2] = {
        { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT },
        { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT } };
    VkDescriptorSetLayoutCreateInfo slci = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, NULL, 0, 2, bindings };
    VkDescriptorSetLayout set_layout;
    CHECK(vkCreateDescriptorSetLayout(device, &slci, NULL, &set_layout));
    VkPipelineLayoutCreateInfo plci = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, NULL, 0, 1, &set_layout };
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(device, &plci, NULL, &layout));
    VkDescriptorPoolSize size = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpci = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, NULL, 0, 1, 1, &size };
    VkDescriptorPool pool;
    CHECK(vkCreateDescriptorPool(device, &dpci, NULL, &pool));
    VkDescriptorSetAllocateInfo dsai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, NULL, pool, 1, &set_layout };
    VkDescriptorSet set;
    CHECK(vkAllocateDescriptorSets(device, &dsai, &set));

    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
    VkCommandPool command_pool;
    CHECK(vkCreateCommandPool(device, &cpci, NULL, &command_pool));
    VkCommandBufferAllocateInfo cbai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, NULL, command_pool,
                                         VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 };
    VkCommandBuffer commands;
    CHECK(vkAllocateCommandBuffers(device, &cbai, &commands));

    int failed = 0;
    for (size_t t = 0; t < sizeof tests / sizeof tests[0]; t++) {
        static uint32_t words[16384];
        char path[260];
        snprintf(path, sizeof path, "%s\\%s.spv", SHADER_DIR, tests[t].name);
        FILE *f = fopen(path, "rb");
        if (!f) { printf("cannot open %s\n", path); return 1; }
        size_t n = fread(words, 4, sizeof words / 4, f);
        fclose(f);

        VkShaderModuleCreateInfo smci = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, n * 4, words };
        VkShaderModule module;
        CHECK(vkCreateShaderModule(device, &smci, NULL, &module));
        VkComputePipelineCreateInfo pci = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, NULL, 0,
            { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, NULL, 0, VK_SHADER_STAGE_COMPUTE_BIT, module, "main" },
            layout };
        VkPipeline pipeline;
        CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pci, NULL, &pipeline));

        /* once with room for every result, once with too little */
        for (int pass = 0; pass < 2; pass++) {
            uint32_t values = tests[t].values, room = pass ? values - SHORT : values;
            VkDescriptorBufferInfo info[2] = { { in, 0, VK_WHOLE_SIZE }, { out, 4, room * 4 } };
            VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, NULL, set, 0, 0, 2,
                                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, info };
            vkUpdateDescriptorSets(device, 1, &write, 0, NULL);
            memset(out_data, 0xFF, 4 + OUT_BYTES);

            VkCommandBufferBeginInfo begin = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
            CHECK(vkBeginCommandBuffer(commands, &begin));
            vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, NULL);
            vkCmdDispatch(commands, tests[t].groups[0], tests[t].groups[1], tests[t].groups[2]);
            CHECK(vkEndCommandBuffer(commands));
            VkFenceCreateInfo fci = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
            VkFence fence;
            CHECK(vkCreateFence(device, &fci, NULL, &fence));
            VkSubmitInfo submit = { VK_STRUCTURE_TYPE_SUBMIT_INFO, NULL, 0, NULL, NULL, 1, &commands };
            CHECK(vkQueueSubmit(queue, 1, &submit, fence));
            CHECK(vkWaitForFences(device, 1, &fence, VK_TRUE, ~0ull));
            vkDestroyFence(device, fence, NULL);

            /* out of bounds writes are clamped to the last element */
            int wrong = 0, outside = out_data[0] != ~0u;
            for (uint32_t id = 0; id < room - (pass ? 1 : 0); id++) wrong += out_data[1 + id] != tests[t].reference(id);
            for (uint32_t i = 1 + room; i < 1 + OUT_BYTES / 4; i++) outside += out_data[i] != ~0u;
            for (uint32_t i = 0; i < OUT_BYTES / 4; i++) outside += neighbour_data[i] != 0x5A5A5A5Au;
            printf("%-12s %4u results, %d wrong, %d written out of bounds\n", tests[t].name, room, wrong, outside);
            failed += wrong || outside;
        }
        vkDestroyPipeline(device, pipeline, NULL);
        vkDestroyShaderModule(device, module, NULL);
    }

    failed |= test_buffers(queue, commands);

    vkDestroyCommandPool(device, command_pool, NULL);
    vkDestroyDescriptorPool(device, pool, NULL);
    vkDestroyBuffer(device, in, NULL);
    vkDestroyBuffer(device, out, NULL);
    vkDestroyBuffer(device, neighbour, NULL);
    vkFreeMemory(device, in_memory, NULL);
    vkFreeMemory(device, out_memory, NULL);
    vkFreeMemory(device, neighbour_memory, NULL);
    vkDestroyDevice(device, NULL);
    vkDestroyInstance(instance, NULL);
    return failed != 0;
}
