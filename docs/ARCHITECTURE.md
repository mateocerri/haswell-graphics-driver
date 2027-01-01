# Architecture

```
application
    |  Vulkan API                       hsw-vulkan
    v
SPIR-V  --->  IR  ----------------->  CPU interpreter     spirv/, ir.rs
               |                      (the reference for tests)
               v
        Gen7.5 machine code                               gen75/codegen.rs, eu.rs
               |
        command buffer (compute or 3D)                    gen75/compute.rs, render.rs
               |
        D3DKMT: allocate, map, submit, wait               kmt/
               |
Intel's kernel driver (unchanged)  --->  GPU
```

Paths are under `crates/hsw/src/`; `hsw-vulkan` is its own crate.
## Pieces

**Kernel interface** (`kmt/`). Opens the adapter, creates a context, allocates
buffers at chosen GPU addresses and submits batches. The private data Intel's
kernel driver expects was learned by logging what its own user-mode driver sends
(`tools/research/capture.cpp`).

**IR** (`ir.rs`). A flat list of 32-bit scalar instructions with
structured control flow. Vectors are split into scalars and functions are inlined
before this point. Its interpreter runs a workgroup on the CPU, barrier by
barrier.

**SPIR-V front end** (`spirv/`). Translates one compute, vertex or fragment entry point. Anything
it does not support is an error, never ignored.

**Code generator** (`gen75/codegen.rs`). One IR instruction becomes a few hardware
instructions on 8 or 16 invocations at a time. Values that do not fit the
registers are moved to scratch memory and the program is generated again.

**Compute** (`gen75/compute.rs`). Thread constants, interface descriptor, `GPGPU_WALKER`.

**Renderer** (`gen75/render.rs`). The 3D pipeline: state, shader dispatch, depth, stencil, blending and sampling. Mip layout is in `gen75/mip.rs`.

**Vulkan driver** (`hsw-vulkan`). An ICD that the Khronos loader can load for a
single process. Draws that share their targets go several to a batch; `vkQueueSubmit` returns
when the GPU has finished.

## Unsafe code

The compiler, from SPIR-V to kernel words, has none. It is confined to the kernel
interface (`kmt/`), whose structure layouts are asserted at compile time against
the Windows SDK, and to the Vulkan driver, whose callers hand it raw pointers.
