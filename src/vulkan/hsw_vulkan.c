/* The beginning of a Vulkan driver (ICD) for Haswell: enough to run compute
 * shaders with storage buffers and push constants. It is not conformant, so it
 * reports only Vulkan 1.0 and only what it can do.
 *
 * Submissions run one dispatch at a time and wait for the GPU, which makes
 * fences trivially signalled and barriers unnecessary. */
#define VK_NO_PROTOTYPES
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>
#include <vulkan/vulkan_core.h>
#include <vulkan/vk_icd.h>
#include "../compiler/spirv_ir.h"
#include "../hw/gen75/compute.h"

#define HEAP_VA         0x02000000u
#define HEAP_BYTES      (64u << 20)
#define PAGE_BYTES      4096u
#define HEAP_PAGES      (HEAP_BYTES / PAGE_BYTES)
#define BUFFER_ALIGN    1024u
#define BINDINGS        IR_PUSH_BUFFER
#define PUSH_BYTES      128u

#define API static VKAPI_ATTR
#define HANDLE_OF(type, p) ((type)(uintptr_t)(p))
#define OBJECT(type, h)    ((type *)(uintptr_t)(h))

/* dispatchable objects start with a slot the Vulkan loader owns */
struct VkPhysicalDevice_T { VK_LOADER_DATA loader; };
struct VkInstance_T       { VK_LOADER_DATA loader; struct VkPhysicalDevice_T physical; };
struct VkQueue_T          { VK_LOADER_DATA loader; };
struct VkDevice_T         { VK_LOADER_DATA loader; struct VkQueue_T queue; };

typedef struct { uint32_t page, pages; } memory;
typedef struct { VkDeviceSize size, offset; memory *mem; } buffer;
typedef struct { uint32_t *words; size_t count; } shader;
typedef struct { ir_program program; uint64_t uses; } pipeline;    /* uses: a bit per binding */
typedef struct { struct { buffer *buf; VkDeviceSize offset, range; } binding[BINDINGS]; } set;
typedef struct set_node { set s; struct set_node *next; } set_node;
typedef struct { set_node *sets; } pool;
typedef struct { pipeline *pipe; set *set; UINT groups[3]; uint32_t push[PUSH_BYTES / 4]; } dispatch;
struct VkCommandBuffer_T {
    VK_LOADER_DATA loader;
    pipeline *pipe;
    set *set;
    uint32_t push[PUSH_BYTES / 4];
    dispatch *list;
    uint32_t count, capacity;
    VkResult status;
    struct VkCommandBuffer_T *next;
};
typedef struct { struct VkCommandBuffer_T *buffers; } command_pool;
typedef struct { int signalled; } fence;

/* one per process: the GPU addresses are fixed */
static struct {
    int state;                      /* 0 untried, 1 ready, -1 unavailable */
    hsw_device dev;
    gen75_compute compute;
    hsw_bo heap;
    unsigned char used[HEAP_PAGES];
    CRITICAL_SECTION lock;
} gpu;

static int gpu_ready(void)
{
    if (!gpu.state) {
        InitializeCriticalSection(&gpu.lock);
        gpu.state = hsw_open(&gpu.dev) || gen75_compute_init(&gpu.compute, &gpu.dev) ||
                    hsw_bo_alloc(&gpu.dev, &gpu.heap, HEAP_VA, HEAP_BYTES) ? -1 : 1;
        gpu.used[0] = 1;            /* the first page holds the push constants */
    }
    return gpu.state > 0;
}

static void *dispatchable(size_t size)
{
    void *p = calloc(1, size);
    if (p) set_loader_magic_value(p);
    return p;
}

/* Two-call enumeration of a list with available entries of size bytes. */
static VkResult list(const void *from, uint32_t available, size_t size, uint32_t *count, void *to)
{
    if (!to) { *count = available; return VK_SUCCESS; }
    uint32_t n = *count < available ? *count : available;
    if (n) memcpy(to, from, n * size);
    *count = n;
    return n < available ? VK_INCOMPLETE : VK_SUCCESS;
}

/* ---- instance and physical device ---- */

API VkResult VKAPI_CALL hsw_CreateInstance(const VkInstanceCreateInfo *info, const VkAllocationCallbacks *a, VkInstance *out)
{
    if (info->enabledExtensionCount) return VK_ERROR_EXTENSION_NOT_PRESENT;
    struct VkInstance_T *i = dispatchable(sizeof *i);
    if (!i) return VK_ERROR_OUT_OF_HOST_MEMORY;
    set_loader_magic_value(&i->physical);
    *out = i;
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyInstance(VkInstance i, const VkAllocationCallbacks *a) { free(i); }

API VkResult VKAPI_CALL hsw_EnumerateInstanceExtensionProperties(const char *layer, uint32_t *count, VkExtensionProperties *p)
{
    return list(NULL, 0, sizeof *p, count, p);
}

API VkResult VKAPI_CALL hsw_EnumerateDeviceExtensionProperties(VkPhysicalDevice d, const char *layer, uint32_t *count,
                                                               VkExtensionProperties *p)
{
    return list(NULL, 0, sizeof *p, count, p);
}

API VkResult VKAPI_CALL hsw_EnumeratePhysicalDevices(VkInstance i, uint32_t *count, VkPhysicalDevice *out)
{
    VkPhysicalDevice d = &i->physical;
    return list(&d, gpu_ready() ? 1 : 0, sizeof d, count, out);
}

API void VKAPI_CALL hsw_GetPhysicalDeviceProperties(VkPhysicalDevice d, VkPhysicalDeviceProperties *p)
{
    memset(p, 0, sizeof *p);
    p->apiVersion = VK_API_VERSION_1_0;
    p->driverVersion = 1;
    p->vendorID = 0x8086;
    p->deviceID = 0x0412;
    p->deviceType = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    strcpy(p->deviceName, "Intel HD 4600 (hsw-umd, experimental)");
    VkPhysicalDeviceLimits *l = &p->limits;
    l->maxStorageBufferRange = HEAP_BYTES;
    l->maxMemoryAllocationCount = 4096;
    l->maxBoundDescriptorSets = 1;
    l->maxPerStageDescriptorStorageBuffers = l->maxDescriptorSetStorageBuffers = BINDINGS;
    l->maxPerStageResources = BINDINGS;
    l->maxPushConstantsSize = PUSH_BYTES;
    for (int axis = 0; axis < 3; axis++) {
        l->maxComputeWorkGroupCount[axis] = 0xFFFF;
        l->maxComputeWorkGroupSize[axis] = IR_MAX_LOCAL;
    }
    l->maxComputeWorkGroupInvocations = IR_MAX_LOCAL;
    l->maxComputeSharedMemorySize = IR_MAX_SHARED * 4;
    l->minMemoryMapAlignment = 64;
    l->minStorageBufferOffsetAlignment = 4;
    l->nonCoherentAtomSize = 64;
}

API void VKAPI_CALL hsw_GetPhysicalDeviceFeatures(VkPhysicalDevice d, VkPhysicalDeviceFeatures *f)
{
    memset(f, 0, sizeof *f);
}

API void VKAPI_CALL hsw_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice d, VkPhysicalDeviceMemoryProperties *m)
{
    memset(m, 0, sizeof *m);
    m->memoryTypeCount = 1;
    m->memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    m->memoryHeapCount = 1;
    m->memoryHeaps[0].size = HEAP_BYTES;
    m->memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
}

API void VKAPI_CALL hsw_GetPhysicalDeviceQueueFamilyProperties(VkPhysicalDevice d, uint32_t *count, VkQueueFamilyProperties *p)
{
    const VkQueueFamilyProperties q = { VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT, 1, 0, { 1, 1, 1 } };
    list(&q, 1, sizeof q, count, p);
}

API void VKAPI_CALL hsw_GetPhysicalDeviceFormatProperties(VkPhysicalDevice d, VkFormat f, VkFormatProperties *p)
{
    memset(p, 0, sizeof *p);
}

API VkResult VKAPI_CALL hsw_GetPhysicalDeviceImageFormatProperties(VkPhysicalDevice d, VkFormat f, VkImageType t,
    VkImageTiling tiling, VkImageUsageFlags usage, VkImageCreateFlags flags, VkImageFormatProperties *p)
{
    return VK_ERROR_FORMAT_NOT_SUPPORTED;
}

API void VKAPI_CALL hsw_GetPhysicalDeviceSparseImageFormatProperties(VkPhysicalDevice d, VkFormat f, VkImageType t,
    VkSampleCountFlagBits samples, VkImageUsageFlags usage, VkImageTiling tiling, uint32_t *count,
    VkSparseImageFormatProperties *p)
{
    *count = 0;
}

/* ---- device and queue ---- */

API VkResult VKAPI_CALL hsw_CreateDevice(VkPhysicalDevice p, const VkDeviceCreateInfo *info, const VkAllocationCallbacks *a,
                                         VkDevice *out)
{
    if (info->enabledExtensionCount) return VK_ERROR_EXTENSION_NOT_PRESENT;
    if (!gpu_ready()) return VK_ERROR_INITIALIZATION_FAILED;
    struct VkDevice_T *d = dispatchable(sizeof *d);
    if (!d) return VK_ERROR_OUT_OF_HOST_MEMORY;
    set_loader_magic_value(&d->queue);
    *out = d;
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyDevice(VkDevice d, const VkAllocationCallbacks *a) { free(d); }
API void VKAPI_CALL hsw_GetDeviceQueue(VkDevice d, uint32_t family, uint32_t index, VkQueue *q) { *q = &d->queue; }
API VkResult VKAPI_CALL hsw_QueueWaitIdle(VkQueue q) { return VK_SUCCESS; }
API VkResult VKAPI_CALL hsw_DeviceWaitIdle(VkDevice d) { return VK_SUCCESS; }

/* ---- memory and buffers ---- */

API VkResult VKAPI_CALL hsw_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo *info, const VkAllocationCallbacks *a,
                                           VkDeviceMemory *out)
{
    if (!info->allocationSize || info->allocationSize > HEAP_BYTES) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    uint32_t pages = (uint32_t)((info->allocationSize + PAGE_BYTES - 1) / PAGE_BYTES), run = 0, first = 0;
    memory *m = malloc(sizeof *m);
    if (!m) return VK_ERROR_OUT_OF_HOST_MEMORY;
    EnterCriticalSection(&gpu.lock);
    for (uint32_t i = 0; i < HEAP_PAGES && run < pages; i++) {      /* first fit */
        if (gpu.used[i]) { run = 0; continue; }
        if (!run++) first = i;
    }
    if (run == pages) memset(gpu.used + first, 1, pages);
    LeaveCriticalSection(&gpu.lock);
    if (run < pages) { free(m); return VK_ERROR_OUT_OF_DEVICE_MEMORY; }
    m->page = first;
    m->pages = pages;
    *out = HANDLE_OF(VkDeviceMemory, m);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_FreeMemory(VkDevice d, VkDeviceMemory h, const VkAllocationCallbacks *a)
{
    memory *m = OBJECT(memory, h);
    if (!m) return;
    EnterCriticalSection(&gpu.lock);
    memset(gpu.used + m->page, 0, m->pages);
    LeaveCriticalSection(&gpu.lock);
    free(m);
}

API VkResult VKAPI_CALL hsw_MapMemory(VkDevice d, VkDeviceMemory h, VkDeviceSize offset, VkDeviceSize size,
                                      VkMemoryMapFlags flags, void **out)
{
    *out = (char *)gpu.heap.cpu + (size_t)OBJECT(memory, h)->page * PAGE_BYTES + offset;
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_UnmapMemory(VkDevice d, VkDeviceMemory h) { }
API VkResult VKAPI_CALL hsw_FlushMappedMemoryRanges(VkDevice d, uint32_t n, const VkMappedMemoryRange *r) { return VK_SUCCESS; }

API VkResult VKAPI_CALL hsw_CreateBuffer(VkDevice d, const VkBufferCreateInfo *info, const VkAllocationCallbacks *a, VkBuffer *out)
{
    buffer *b = calloc(1, sizeof *b);
    if (!b) return VK_ERROR_OUT_OF_HOST_MEMORY;
    b->size = info->size;
    *out = HANDLE_OF(VkBuffer, b);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyBuffer(VkDevice d, VkBuffer h, const VkAllocationCallbacks *a) { free(OBJECT(buffer, h)); }

API void VKAPI_CALL hsw_GetBufferMemoryRequirements(VkDevice d, VkBuffer h, VkMemoryRequirements *r)
{
    r->size = (OBJECT(buffer, h)->size + BUFFER_ALIGN - 1) & ~(VkDeviceSize)(BUFFER_ALIGN - 1);
    r->alignment = BUFFER_ALIGN;
    r->memoryTypeBits = 1;
}

API VkResult VKAPI_CALL hsw_BindBufferMemory(VkDevice d, VkBuffer h, VkDeviceMemory m, VkDeviceSize offset)
{
    OBJECT(buffer, h)->mem = OBJECT(memory, m);
    OBJECT(buffer, h)->offset = offset;
    return VK_SUCCESS;
}

/* ---- shaders and pipelines ---- */

API VkResult VKAPI_CALL hsw_CreateShaderModule(VkDevice d, const VkShaderModuleCreateInfo *info, const VkAllocationCallbacks *a,
                                               VkShaderModule *out)
{
    shader *s = malloc(sizeof *s);
    if (s) s->words = malloc(info->codeSize);
    if (!s || !s->words) { free(s); return VK_ERROR_OUT_OF_HOST_MEMORY; }
    memcpy(s->words, info->pCode, info->codeSize);
    s->count = info->codeSize / 4;
    *out = HANDLE_OF(VkShaderModule, s);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyShaderModule(VkDevice d, VkShaderModule h, const VkAllocationCallbacks *a)
{
    shader *s = OBJECT(shader, h);
    if (s) free(s->words);
    free(s);
}

/* The layout objects carry nothing: the shader says what it uses. */
API VkResult VKAPI_CALL hsw_CreateDescriptorSetLayout(VkDevice d, const VkDescriptorSetLayoutCreateInfo *info,
    const VkAllocationCallbacks *a, VkDescriptorSetLayout *out)
{
    for (uint32_t i = 0; i < info->bindingCount; i++) {
        const VkDescriptorSetLayoutBinding *b = &info->pBindings[i];
        if (b->binding >= BINDINGS || b->descriptorCount != 1 || b->descriptorType != VK_DESCRIPTOR_TYPE_STORAGE_BUFFER)
            return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    *out = HANDLE_OF(VkDescriptorSetLayout, 1);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyDescriptorSetLayout(VkDevice d, VkDescriptorSetLayout h, const VkAllocationCallbacks *a) { }

API VkResult VKAPI_CALL hsw_CreatePipelineLayout(VkDevice d, const VkPipelineLayoutCreateInfo *info,
    const VkAllocationCallbacks *a, VkPipelineLayout *out)
{
    if (info->setLayoutCount > 1) return VK_ERROR_FEATURE_NOT_PRESENT;
    for (uint32_t i = 0; i < info->pushConstantRangeCount; i++)
        if (info->pPushConstantRanges[i].offset + info->pPushConstantRanges[i].size > PUSH_BYTES)
            return VK_ERROR_FEATURE_NOT_PRESENT;
    *out = HANDLE_OF(VkPipelineLayout, 1);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyPipelineLayout(VkDevice d, VkPipelineLayout h, const VkAllocationCallbacks *a) { }

static pipeline *build_pipeline(const VkComputePipelineCreateInfo *info)
{
    const shader *s = OBJECT(shader, info->stage.module);
    pipeline *p = calloc(1, sizeof *p);
    char error[128] = "";
    uint32_t *code = malloc(GEN75_KERNEL_DWORDS * 4);
    gen75_buffer any[IR_BUFFERS];
    for (int i = 0; i < IR_BUFFERS; i++) any[i] = (gen75_buffer){ 0, 1 };
    if (!p || !code || !s || info->stage.pSpecializationInfo) goto fail;
    if (spirv_to_ir(s->words, s->count, &p->program, error, sizeof error)) goto fail;
    if (!ir_has_writes(&p->program)) { strcpy(error, "shader writes nothing"); goto fail; }
    if (gen75_compile(&p->program, any, code)) { strcpy(error, "shader does not fit the registers"); goto fail; }
    for (int n = 0; n < p->program.count; n++) {
        const ir_inst *i = &p->program.inst[n];
        int plain = i->op == IR_LOAD || i->op == IR_WRITE, atomic = i->op == IR_ATOMIC || i->op == IR_CMPXCHG;
        uint32_t slot = atomic ? i->imm & 0xFF : i->imm;
        if ((plain || atomic) && slot < BINDINGS) p->uses |= 1ull << slot;
    }
    free(code);
    return p;
fail:
    fprintf(stderr, "hsw-umd: cannot build pipeline: %s\n", error[0] ? error : "unsupported request");
    free(code);
    free(p);
    return NULL;
}

API VkResult VKAPI_CALL hsw_CreateComputePipelines(VkDevice d, VkPipelineCache cache, uint32_t count,
    const VkComputePipelineCreateInfo *infos, const VkAllocationCallbacks *a, VkPipeline *out)
{
    VkResult result = VK_SUCCESS;
    for (uint32_t i = 0; i < count; i++) {
        pipeline *p = build_pipeline(&infos[i]);
        out[i] = HANDLE_OF(VkPipeline, p);
        if (!p) result = VK_ERROR_INITIALIZATION_FAILED;
    }
    return result;
}

API void VKAPI_CALL hsw_DestroyPipeline(VkDevice d, VkPipeline h, const VkAllocationCallbacks *a) { free(OBJECT(pipeline, h)); }

/* ---- descriptors ---- */

API VkResult VKAPI_CALL hsw_CreateDescriptorPool(VkDevice d, const VkDescriptorPoolCreateInfo *info,
    const VkAllocationCallbacks *a, VkDescriptorPool *out)
{
    pool *p = calloc(1, sizeof *p);
    if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = HANDLE_OF(VkDescriptorPool, p);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyDescriptorPool(VkDevice d, VkDescriptorPool h, const VkAllocationCallbacks *a)
{
    pool *p = OBJECT(pool, h);
    if (!p) return;
    for (set_node *n = p->sets, *next; n; n = next) { next = n->next; free(n); }
    free(p);
}

API VkResult VKAPI_CALL hsw_AllocateDescriptorSets(VkDevice d, const VkDescriptorSetAllocateInfo *info, VkDescriptorSet *out)
{
    pool *p = OBJECT(pool, info->descriptorPool);
    for (uint32_t i = 0; i < info->descriptorSetCount; i++) {
        set_node *n = calloc(1, sizeof *n);             /* freed with the pool */
        if (!n) return VK_ERROR_OUT_OF_HOST_MEMORY;
        n->next = p->sets;
        p->sets = n;
        out[i] = HANDLE_OF(VkDescriptorSet, &n->s);
    }
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_UpdateDescriptorSets(VkDevice d, uint32_t writes, const VkWriteDescriptorSet *w,
    uint32_t copies, const VkCopyDescriptorSet *c)
{
    for (uint32_t i = 0; i < writes; i++) {
        set *s = OBJECT(set, w[i].dstSet);
        for (uint32_t k = 0; k < w[i].descriptorCount && w[i].dstBinding + k < BINDINGS; k++) {
            uint32_t at = w[i].dstBinding + k;
            s->binding[at].buf = OBJECT(buffer, w[i].pBufferInfo[k].buffer);
            s->binding[at].offset = w[i].pBufferInfo[k].offset;
            s->binding[at].range = w[i].pBufferInfo[k].range;
        }
    }
}

/* ---- command buffers ---- */

API VkResult VKAPI_CALL hsw_CreateCommandPool(VkDevice d, const VkCommandPoolCreateInfo *info, const VkAllocationCallbacks *a,
                                              VkCommandPool *out)
{
    command_pool *p = calloc(1, sizeof *p);
    if (!p) return VK_ERROR_OUT_OF_HOST_MEMORY;
    *out = HANDLE_OF(VkCommandPool, p);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyCommandPool(VkDevice d, VkCommandPool h, const VkAllocationCallbacks *a)
{
    command_pool *p = OBJECT(command_pool, h);
    if (!p) return;
    for (struct VkCommandBuffer_T *c = p->buffers, *next; c; c = next) { next = c->next; free(c->list); free(c); }
    free(p);
}

API VkResult VKAPI_CALL hsw_AllocateCommandBuffers(VkDevice d, const VkCommandBufferAllocateInfo *info, VkCommandBuffer *out)
{
    command_pool *p = OBJECT(command_pool, info->commandPool);
    for (uint32_t i = 0; i < info->commandBufferCount; i++) {
        struct VkCommandBuffer_T *c = dispatchable(sizeof *c);      /* freed with the pool */
        if (!c) return VK_ERROR_OUT_OF_HOST_MEMORY;
        c->next = p->buffers;
        p->buffers = c;
        out[i] = c;
    }
    return VK_SUCCESS;
}

API VkResult VKAPI_CALL hsw_BeginCommandBuffer(VkCommandBuffer c, const VkCommandBufferBeginInfo *info)
{
    c->pipe = NULL;
    c->set = NULL;
    memset(c->push, 0, sizeof c->push);
    c->count = 0;
    c->status = VK_SUCCESS;
    return VK_SUCCESS;
}

API VkResult VKAPI_CALL hsw_EndCommandBuffer(VkCommandBuffer c) { return c->status; }

API void VKAPI_CALL hsw_CmdBindPipeline(VkCommandBuffer c, VkPipelineBindPoint point, VkPipeline h)
{
    c->pipe = OBJECT(pipeline, h);
}

API void VKAPI_CALL hsw_CmdBindDescriptorSets(VkCommandBuffer c, VkPipelineBindPoint point, VkPipelineLayout layout,
    uint32_t first, uint32_t count, const VkDescriptorSet *sets, uint32_t dynamic_count, const uint32_t *dynamic)
{
    if (first == 0 && count) c->set = OBJECT(set, sets[0]);
}

API void VKAPI_CALL hsw_CmdPushConstants(VkCommandBuffer c, VkPipelineLayout layout, VkShaderStageFlags stages,
    uint32_t offset, uint32_t size, const void *values)
{
    if (offset > PUSH_BYTES || size > PUSH_BYTES - offset) c->status = VK_ERROR_FEATURE_NOT_PRESENT;
    else memcpy((char *)c->push + offset, values, size);
}

API void VKAPI_CALL hsw_CmdDispatch(VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z)
{
    if (!x || !y || !z) return;
    if (!c->pipe || !c->set || x > 0xFFFF || y > 0xFFFF || z > 0xFFFF) { c->status = VK_ERROR_FEATURE_NOT_PRESENT; return; }
    if (c->count == c->capacity) {
        uint32_t capacity = c->capacity ? c->capacity * 2 : 8;
        dispatch *list = realloc(c->list, capacity * sizeof *list);
        if (!list) { c->status = VK_ERROR_OUT_OF_HOST_MEMORY; return; }
        c->list = list;
        c->capacity = capacity;
    }
    dispatch *d = &c->list[c->count++];
    d->pipe = c->pipe;
    d->set = c->set;
    d->groups[0] = x, d->groups[1] = y, d->groups[2] = z;
    memcpy(d->push, c->push, sizeof d->push);
}

/* Every dispatch completes before the next starts. */
API void VKAPI_CALL hsw_CmdPipelineBarrier(VkCommandBuffer c, VkPipelineStageFlags from, VkPipelineStageFlags to,
    VkDependencyFlags flags, uint32_t nm, const VkMemoryBarrier *m, uint32_t nb, const VkBufferMemoryBarrier *b,
    uint32_t ni, const VkImageMemoryBarrier *i)
{
}

/* ---- submission ---- */

/* Where a bound buffer is, as the shader addresses it. Returns 0 if usable. */
static int resolve(const set *s, int binding, gen75_buffer *out)
{
    const buffer *b = s->binding[binding].buf;
    VkDeviceSize offset = s->binding[binding].offset, range = s->binding[binding].range;
    if (!b || !b->mem || offset >= b->size) return 1;
    if (range == VK_WHOLE_SIZE) range = b->size - offset;
    VkDeviceSize at = (VkDeviceSize)b->mem->page * PAGE_BYTES + b->offset + offset;
    if (range < 4 || range > b->size - offset || at + range > HEAP_BYTES || (at & 3)) return 1;
    out->offset = (uint32_t)(HEAP_VA - gpu.compute.bo.va + at);
    out->dwords = (uint32_t)(range / 4);
    return 0;
}

static VkResult run(const dispatch *d)
{
    gen75_buffer buffers[IR_BUFFERS] = { { 0, 0 } };
    for (int i = 0; i < BINDINGS; i++)
        if ((d->pipe->uses >> i & 1) && resolve(d->set, i, &buffers[i])) return VK_ERROR_UNKNOWN;
    memcpy(gpu.heap.cpu, d->push, sizeof d->push);
    buffers[IR_PUSH_BUFFER] = (gen75_buffer){ (uint32_t)(HEAP_VA - gpu.compute.bo.va), PUSH_BYTES / 4 };
    return gen75_run(&gpu.compute, d->groups, &d->pipe->program, buffers) ? VK_ERROR_DEVICE_LOST : VK_SUCCESS;
}

API VkResult VKAPI_CALL hsw_QueueSubmit(VkQueue q, uint32_t count, const VkSubmitInfo *submits, VkFence h)
{
    VkResult result = VK_SUCCESS;
    EnterCriticalSection(&gpu.lock);
    for (uint32_t s = 0; s < count && !result; s++)
        for (uint32_t i = 0; i < submits[s].commandBufferCount && !result; i++) {
            const struct VkCommandBuffer_T *c = submits[s].pCommandBuffers[i];
            for (uint32_t n = 0; n < c->count && !result; n++) result = run(&c->list[n]);
        }
    LeaveCriticalSection(&gpu.lock);
    if (h && !result) OBJECT(fence, h)->signalled = 1;
    return result;
}

API VkResult VKAPI_CALL hsw_CreateFence(VkDevice d, const VkFenceCreateInfo *info, const VkAllocationCallbacks *a, VkFence *out)
{
    fence *f = malloc(sizeof *f);
    if (!f) return VK_ERROR_OUT_OF_HOST_MEMORY;
    f->signalled = (info->flags & VK_FENCE_CREATE_SIGNALED_BIT) != 0;
    *out = HANDLE_OF(VkFence, f);
    return VK_SUCCESS;
}

API void VKAPI_CALL hsw_DestroyFence(VkDevice d, VkFence h, const VkAllocationCallbacks *a) { free(OBJECT(fence, h)); }
API VkResult VKAPI_CALL hsw_GetFenceStatus(VkDevice d, VkFence h) { return OBJECT(fence, h)->signalled ? VK_SUCCESS : VK_NOT_READY; }

API VkResult VKAPI_CALL hsw_ResetFences(VkDevice d, uint32_t n, const VkFence *h)
{
    for (uint32_t i = 0; i < n; i++) OBJECT(fence, h[i])->signalled = 0;
    return VK_SUCCESS;
}

API VkResult VKAPI_CALL hsw_WaitForFences(VkDevice d, uint32_t n, const VkFence *h, VkBool32 all, uint64_t timeout)
{
    uint32_t signalled = 0;
    for (uint32_t i = 0; i < n; i++) signalled += OBJECT(fence, h[i])->signalled;
    return (all ? signalled == n : signalled > 0) ? VK_SUCCESS : VK_TIMEOUT;
}

/* ---- entry points ---- */

API PFN_vkVoidFunction VKAPI_CALL hsw_GetDeviceProcAddr(VkDevice d, const char *name);
API PFN_vkVoidFunction VKAPI_CALL hsw_GetInstanceProcAddr(VkInstance i, const char *name);

#define F(name) { "vk" #name, (PFN_vkVoidFunction)hsw_##name }
static PFN_vkVoidFunction find(const char *name)
{
    static const struct { const char *name; PFN_vkVoidFunction f; } table[] = {
        F(CreateInstance), F(DestroyInstance), F(EnumerateInstanceExtensionProperties),
        F(EnumerateDeviceExtensionProperties), F(EnumeratePhysicalDevices), F(GetPhysicalDeviceProperties),
        F(GetPhysicalDeviceFeatures), F(GetPhysicalDeviceMemoryProperties), F(GetPhysicalDeviceQueueFamilyProperties),
        F(GetPhysicalDeviceFormatProperties), F(GetPhysicalDeviceImageFormatProperties),
        F(GetPhysicalDeviceSparseImageFormatProperties), F(GetInstanceProcAddr), F(GetDeviceProcAddr),
        F(CreateDevice), F(DestroyDevice), F(GetDeviceQueue), F(QueueWaitIdle), F(DeviceWaitIdle), F(QueueSubmit),
        F(AllocateMemory), F(FreeMemory), F(MapMemory), F(UnmapMemory), F(FlushMappedMemoryRanges),
        { "vkInvalidateMappedMemoryRanges", (PFN_vkVoidFunction)hsw_FlushMappedMemoryRanges },
        F(CreateBuffer), F(DestroyBuffer), F(GetBufferMemoryRequirements), F(BindBufferMemory),
        F(CreateShaderModule), F(DestroyShaderModule), F(CreateDescriptorSetLayout), F(DestroyDescriptorSetLayout),
        F(CreatePipelineLayout), F(DestroyPipelineLayout), F(CreateComputePipelines), F(DestroyPipeline),
        F(CreateDescriptorPool), F(DestroyDescriptorPool), F(AllocateDescriptorSets), F(UpdateDescriptorSets),
        F(CreateCommandPool), F(DestroyCommandPool), F(AllocateCommandBuffers), F(BeginCommandBuffer),
        F(EndCommandBuffer), F(CmdBindPipeline), F(CmdBindDescriptorSets), F(CmdPushConstants), F(CmdDispatch), F(CmdPipelineBarrier),
        F(CreateFence), F(DestroyFence), F(GetFenceStatus), F(ResetFences), F(WaitForFences),
    };
    for (size_t i = 0; i < sizeof table / sizeof table[0]; i++)
        if (!strcmp(name, table[i].name)) return table[i].f;
    return NULL;
}

API PFN_vkVoidFunction VKAPI_CALL hsw_GetDeviceProcAddr(VkDevice d, const char *name) { return find(name); }
API PFN_vkVoidFunction VKAPI_CALL hsw_GetInstanceProcAddr(VkInstance i, const char *name) { return find(name); }

__declspec(dllexport) VKAPI_ATTR VkResult VKAPI_CALL vk_icdNegotiateLoaderICDInterfaceVersion(uint32_t *version)
{
    if (*version > 5) *version = 5;
    return VK_SUCCESS;
}

__declspec(dllexport) VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL vk_icdGetInstanceProcAddr(VkInstance i, const char *name)
{
    return find(name);
}
