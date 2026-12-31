# Architecture

```
application
    |  Vulkan API                       src/vulkan/       (compute only so far)
    v
SPIR-V  --->  IR  ----------------->  CPU interpreter     src/compiler/
               |                      (the reference for tests)
               v
        Gen7.5 machine code                               src/hw/gen75/codegen.c, eu.h
               |
        command buffer (compute or 3D)                    src/hw/gen75/compute.c, render.c
               |
        D3DKMT: allocate, map, submit, wait               src/kmt/hsw_kmt.c
               |
Intel's kernel driver (unchanged)  --->  GPU
```

## Pieces

**Kernel interface** (`src/kmt/`). Opens the adapter, creates a context, allocates
buffers at chosen GPU addresses and submits batches. The private data Intel's
kernel driver expects was learned by logging what its own user-mode driver sends
(`tools/capture.cpp`).

**IR** (`src/compiler/ir.h`). A flat list of 32-bit scalar instructions with
structured control flow. Vectors are split into scalars and functions are inlined
before this point. Its interpreter runs a workgroup on the CPU, barrier by
barrier.

**SPIR-V front end** (`spirv_ir.c`). Translates one compute entry point. Anything
it does not support is an error, never ignored.

**Code generator** (`codegen.c`). One IR instruction becomes a few hardware
instructions on 8 or 16 invocations at a time. Values that do not fit the
registers are moved to scratch memory and the program is generated again.

**Compute** (`compute.c`). Thread constants, interface descriptor, `GPGPU_WALKER`.

**Renderer** (`render.c`). The first piece of the 3D pipeline: flat triangles.

**Vulkan driver** (`hsw_vulkan.c`). An ICD that the Khronos loader can load for a
single process. Submits synchronously.
