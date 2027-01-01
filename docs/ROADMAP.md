# Roadmap

The goal is OpenGL 4.6, Vulkan 1.2 and DirectX 12 (feature levels 12_0 to 12_2)
on Intel Haswell, with missing hardware features emulated on the GPU where
possible and on the CPU otherwise.

This is a plan, not a promise. It has no dates. Items marked **spike** are
questions that must be answered by an experiment before the work after them can be
planned properly.

Sizes are relative: **S** a sitting, **M** several, **L** a subsystem, **XL** a
project of its own.

## Where we are

**Current focus:** phases 1 to 5, starting with what is partly done in the 3D pipeline.

Counted from the checkboxes below by `tools\progress.ps1`. Items differ a lot in
size, so this shows movement, not how much work is left.

<!-- progress:begin -->
| Phase | Items done | |
|---|---|---|
| Phase 0: bring-up | 6 / 6 | `##########` |
| Phase 1: shader compiler | 13 / 23 | `#####.....` |
| Phase 2: driver foundations | 0 / 9 | `..........` |
| Phase 3: 3D pipeline | 8 / 22 | `###.......` |
| Phase 4: on screen | 2 / 4 | `#####.....` |
| Phase 5: Vulkan 1.0 | 0 / 9 | `..........` |
| Phase 6: Vulkan 1.1 and 1.2 | 0 / 3 | `..........` |
| Phase 7: OpenGL | 0 / 14 | `..........` |
| Phase 8: DirectX 12, levels 11_0 and 11_1 | 0 / 6 | `..........` |
| Phase 9: feature levels 12_0 to 12_2 | 0 / 4 | `..........` |
| Phase 10: performance, compiler | 1 / 11 | `..........` |
| Phase 11: performance, driver and 3D | 1 / 6 | `#.........` |
| **All** | 31 / 117 | `##........` |
<!-- progress:end -->

## Overview

| Phase | Name | Ends when |
|---|---|---|
| 0 | Bring-up | Our own commands, triangle and compute kernel run |
| 1 | Shader compiler | Real-world compute shaders build and run |
| 2 | Driver foundations | Memory, submission and errors behave like a driver |
| 3 | 3D pipeline | Textured, depth-tested 3D scenes render |
| 4 | On screen | A program shows frames in a window |
| 5 | Vulkan 1.0 | Chosen conformance groups pass; simple games or demos run |
| 6 | Vulkan 1.1 and 1.2 | Version reported honestly |
| 7 | OpenGL 3.3 to 4.6 | Each version passes its tests in turn |
| 8 | DirectX 12 11_0 and 11_1 | D3D12 samples run on our driver |
| 9 | Feature levels 12_0 to 12_2 | Each emulated feature passes its tests |
| 10 | Performance: compiler | Kernels run about as fast as Intel's on the same work |
| 11 | Performance: driver and 3D | Frame times measured against Intel's driver, and close |

Phase 10 can start now. Phases 1 to 4 are shared by all three APIs. Phases 7 and 8 can start once 5 is
stable, in either order.

---

## Phase 0: bring-up (done)

- [x] Submit our own command buffers through D3DKMT
- [x] Replay Intel's copy draw, then replace its state piece by piece
- [x] Solid fill and triangle with our own pipeline state and pixel shader
- [x] Compute dispatch with our own kernel
- [x] Instruction encoder checked against captured encodings
- [x] Guarded test runner that stops after a failure or display reset

## Phase 1: shader compiler

### M1.1 Compute language (mostly done)
- [x] Integer and float maths, comparisons, conversions
- [x] If, loops, break, continue, early return, inlined functions
- [x] Division and built-in maths, precision measured
- [x] Storage buffers, push constants, vectors, structs, arrays
- [x] Shared memory, barriers, atomics
- [x] SIMD8 and SIMD16, register spilling to scratch memory
- [x] S: `switch`
- [x] M: matrices and their products
- [x] S: local, global and constant arrays with computed indices
- [x] S: `determinant` and `inverse`
- [x] S: specialization constants
- [x] S: remaining GLSL built-ins (bit counting, pack/unpack, `isnan`, `isinf`, asin and friends)
- [ ] M: 8, 16 and 64-bit integers (64-bit floats only if a target version needs them)
- [ ] M: subgroup operations

### M1.2 Code quality
- [x] M: dead code and copy elimination
- [ ] M: constant folding and reuse of addresses
- [ ] L: a better register allocator (spill less, spill cheaper)
- [ ] M: fetch and store whole vectors in one message
- [ ] S: a shader benchmark, so changes are measured and not guessed
- [ ] M: compare with Intel's driver on the same shaders

### M1.3 Robustness
- [ ] S: replace fixed limits (instructions, ids, phis, constants) with growable storage
- [ ] M: fuzz the SPIR-V front end; no input may crash it or hang the GPU (partial: fuzzed offline; nothing damaged is run on the GPU)
- [ ] M: a bound on runaway loops, or a tested recovery from them

## Phase 2: driver foundations

- [ ] **spike** S: preemption and timeout behaviour: how long may a batch run, and what survives a reset
- [ ] M: allocate GPU memory on demand (today: one fixed heap)
- [ ] M: GPU virtual address management
- [ ] L: asynchronous submission with fences, several batches in flight
- [ ] M: cache flushes and barriers derived from what the application asks for
- [ ] M: device-lost handling: report it, do not crash the application
- [ ] M: thread safety
- [ ] S: debug logging and a way to dump our batches and kernels
- [ ] M: a second Haswell part or driver build, to find what is specific to this machine

## Phase 3: 3D pipeline

The largest shared piece. Each step starts by capturing what Intel's driver sends.

### M3.1 Geometry
- [x] M: vertex and index buffers, the usual vertex formats
- [x] L: vertex shaders from SPIR-V (a second backend mode beside compute)
- [x] M: line lists, line strips and wireframe, with lines of one pixel
- [ ] M: clipping, culling, viewport and scissor (partial: culling done; viewport and scissor only for index 0)
- [x] M: interpolation between vertex and pixel shader

### M3.2 Pixels
- [x] L: pixel shaders from SPIR-V, including derivatives and discard
- [ ] M: depth and stencil, including hierarchical depth (partial: D16, D32 and D32 with stencil; no hierarchical depth, and no partial clears or copies to buffers)
- [x] M: blending and colour masks
- [x] M: several render targets (four; no independent blend)
- [ ] M: multisampling and resolve

### M3.3 Images
- [ ] M: surface layouts and tiling
- [ ] L: texture sampling: all dimensions, mipmaps, arrays, cube maps, filtering (partial: 2D with mipmaps, nearest and linear)
- [ ] M: samplers, including anisotropy and depth comparison
- [ ] M: storage images and typed access
- [ ] M: compressed formats (BC; ETC2 by emulation if required)
- [ ] M: copies, clears and blits on the GPU (partial: they work, on the CPU)
- [ ] L: the format table: every format, what the hardware does and what we emulate

### M3.4 Remaining stages
- [ ] L: geometry shaders
- [ ] L: tessellation
- [ ] M: transform feedback
- [ ] M: occlusion, timestamp and statistics queries
- [x] M: indirect draws and dispatches

## Phase 4: on screen

- [x] **spike** M: how to present without replacing Intel's driver (`D3DKMTPresent`, or a copy through GDI)
- [x] M: windowed presentation
- [ ] S: vertical sync and frame pacing
- [ ] M: full screen and resizing

## Phase 5: Vulkan 1.0

- [ ] L: the whole 1.0 API surface: descriptor sets, pipeline layouts and cache, render passes, secondary command buffers, events, semaphores, sparse left out
- [ ] M: swapchain extensions on top of phase 4
- [ ] S: run under the validation layers with no errors
- [ ] **spike** S: build the Khronos conformance suite (VK-GL-CTS) and run a first subset
- [ ] XL: fix what the suite finds, group by group
- [ ] M: run public sample programs, then a simple game
- [ ] M: an installer and uninstaller, opt-in, with a restore point
- [ ] M: OpenGL contexts without a window: EGL with `EGL_KHR_surfaceless_context` in our own library, since WGL needs one
- [ ] S: register and unregister the Vulkan driver for the whole system, with a switch to disable it

## Phase 6: Vulkan 1.1 and 1.2

- [ ] M: 1.1: multiview, subgroups, protected memory left unsupported, external memory as needed
- [ ] M: 1.2: timeline semaphores, descriptor indexing, buffer device address, separate depth and stencil layouts
- [ ] S: extensions worth having: fragment shader interlock (Haswell has pixel ordering in hardware), dynamic rendering, extended dynamic state, transform feedback, robustness2

## Phase 7: OpenGL

Intel's driver stops at 4.3 on this chip. None of that carries over: a program that
loads our driver does not use theirs, so every version is built here.


- [ ] **spike** S: how applications load us (an `opengl32.dll` beside the program, or a registered ICD)
- [ ] L: GLSL front end (compile to SPIR-V with glslang)
- [ ] XL: OpenGL state machine and objects on top of the shared core
- [ ] L: 3.3, the first version programs commonly ask for
- [ ] L: 4.3, the level of Intel's own driver
- [ ] L: 4.4, 4.5 (direct state access) and 4.6 (SPIR-V shaders), beyond what Intel offers here
- [ ] S: `GL_ARB_shading_language_include`
- [ ] M: bindless textures and parallel shader compile

Programs written for low driver overhead need these, whatever version they ask for:

- [ ] M: persistent and coherent mapped buffers (`ARB_buffer_storage`, 4.4)
- [ ] M: multi-draw indirect (`ARB_multi_draw_indirect`, 4.3), many draws to a batch
- [ ] M: draw counts read from a buffer (`ARB_indirect_parameters`, 4.6)
- [ ] S: `gl_DrawID`, `gl_BaseVertex` and `gl_BaseInstance` (`ARB_shader_draw_parameters`, 4.6)
- [ ] M: direct state access (`ARB_direct_state_access`, 4.5)
- [ ] L: `ARB_bindless_texture`: Haswell has no bindless surfaces, so handles
      index large binding tables and are limited by their size

## Phase 8: DirectX 12, levels 11_0 and 11_1

- [ ] **spike** M: whether the Direct3D 12 runtime will load our user-mode driver, and what installing it takes. This is the biggest open question: it may require replacing Intel's driver registration.
- [ ] XL: the D3D12 user-mode driver interface
- [ ] L: DXBC shader front end
- [ ] XL: DXIL shader front end
- [ ] M: root signatures, descriptor heaps, command lists, fences
- [ ] L: tests against the public D3D12 samples

## Phase 9: feature levels 12_0 to 12_2

A level is reported only when all of its features pass their tests. Expect several
of these to be slow.

| Level | Feature | Approach on Haswell | Size |
|---|---|---|---|
| 12_0 | Typed UAV loads in more formats | Untyped reads plus format conversion in the shader | M |
| 12_0 | Resource binding tier 2 | Stateless and bindless-style access | M |
| 12_0 | Tiled resources tier 2 | GPU page table control if the kernel driver allows it (**spike**), else indirection in the shader | L |
| 12_1 | Rasterizer ordered views | Hardware pixel ordering | M |
| 12_1 | Conservative rasterization | Expand triangles in a geometry or compute stage | M |
| 12_2 | Variable rate shading | Render at reduced rate and reconstruct | L |
| 12_2 | Sampler feedback | Record accesses from the shader | L |
| 12_2 | Mesh and amplification shaders | Compute to generate geometry, then draw indirectly | L |
| 12_2 | Ray tracing 1.1 | Acceleration structures and traversal in compute | XL |
| 12_2 | Wave operations, 64-bit integers, shader model 6.5 | Compiler work | L |

- [ ] **spike** S: the full official requirement list of each level, checked item by item against the hardware
- [ ] **spike** M: Work Graphs, with their asynchronous execution model: how far
      the command streamer (predication, indirect dispatch, batch chaining) lets
      the GPU start a node's work without the CPU, and what compute must do instead
- [ ] XL: Work Graphs (Direct3D 12; `VK_AMDX_shader_enqueue` in Vulkan), emulated
- [ ] **spike** S: whether the runtime accepts 12_2 from a WDDM 2.0 system at all. If not, these features are reachable only through Vulkan.

---

## Phase 10: performance, compiler

The goal is to match Intel's driver, and beat it where we can. Nothing has been
measured yet, so nothing is claimed. Intel has no Vulkan driver for Haswell on
Windows: the comparison is its Direct3D 12 and OpenGL drivers running the same
algorithms.

### M10.1 Measure first

- [ ] M: benchmark programs run on our driver and on Intel's Direct3D 12 driver, with GPU timestamps
- [ ] S: record instructions, registers, spills and time per kernel, to notice regressions
- [ ] M: read Intel's kernels for the same shaders from captures, and list what it does that we do not

### M10.2 Better code

- [ ] M: constant folding, dead code and common subexpression removal on the IR
- [ ] M: immediate operands instead of loading each constant into a register
- [ ] S: remove the copies the front end makes, and multiply 16-bit values in one instruction
- [ ] L: register allocation by live ranges, spilling only across the range that needs it
- [ ] M: SIMD16 whenever the registers allow, not only for large workgroups
- [x] M: read and write up to four dwords per message, merging neighbouring accesses
- [ ] M: emit compact 8-byte instructions
- [ ] L: instruction scheduling around the latency of messages and maths

## Phase 11: performance, driver and 3D

- [x] M: compile a pipeline once for each set of buffer places, not on every dispatch
- [ ] M: submit without waiting, and put several dispatches in one batch
- [ ] S: send state only when it changes
- [ ] M: cache configuration and flushes matched to what a batch does
- [ ] L: 3D: dispatch width, early depth, colour and depth compression, tiled surfaces
- [ ] M: frame times of the 3D samples against Intel's driver

---

## Showcase scenes

One scene per major version, showing what it added. Each runs from the same
source on our driver and on Intel's, and compares the picture and the frame time.
Intel has OpenGL 4.3 and Direct3D 12 here but no Vulkan, so our Vulkan scenes are
compared with the same algorithm on those.

- [ ] M: scene runner that saves the picture, the difference from Intel's and the frame times
- [ ] S: compute only (usable today): an image computed by a shader
- [ ] M: OpenGL 3.3: textured, lit, instanced objects with depth
- [ ] M: OpenGL 4.3: particles simulated in compute and drawn from the same buffer
- [ ] M: OpenGL 4.6: many objects drawn with indirect multi-draw
- [ ] M: Vulkan 1.2 and DirectX 12: the same scene recorded from several threads

---

## Goal: WebGPU in a browser

Done when an unmodified browser finds what it needs on this driver and any page
that uses WebGPU works: `navigator.gpu.requestAdapter()` returns our adapter.

- [ ] M: find what today's browsers require of an adapter, which API each uses on
      Windows, what they offer on Intel's driver now, and whether their sandbox
      loads a driver that is not registered
- [ ] L: implement what is required (at least the graphics pipeline)
- [ ] M: run WebGPU sample pages and compare with another GPU's result
---
What Dawn, the WebGPU layer of Chrome and Edge, asks of a Vulkan driver (read in
its `PhysicalDeviceVk.cpp` on 2026-12-31): Vulkan 1.1; `robustBufferAccess`, BC
or ETC2 and ASTC compression, dynamic indexing of descriptor arrays,
`fragmentStoresAndAtomics`, `fullDrawIndexUint32`; 16 vertex attributes, 8
vertex buffers, 72 components between stages, 4x multisampling, a depth format
with stencil, and for its full level cube arrays, independent blend, sample
shading and depth bias clamp. It also refuses Intel on Windows below driver
30.0.101.2111, which we would have to get past. Edge 159 ships the Vulkan backend
and a loader; WebGPU uses Direct3D 12 there by default, and how to switch, and
whether its sandboxed GPU process loads this driver, are not yet tried.

---
## Goal: a safe, experimental replacement

Using this driver day to day, by choice, with a way back. One program at a time
comes first; the whole system only where it can be undone, which today means
Vulkan.

- [ ] M: a versioned install folder, so that what is registered does not change
      with every build
- [ ] M: survive a hung or faulty shader: report a lost device, never take the
      process or the desktop with it
- [ ] M: a list of programs known to work, run again before each release
- [ ] S: a way to turn the driver off that works when programs on it do not start
- [ ] L: full system install, opt-in and at the user's risk, with a recovery path
      that works from safe mode
- [ ] **spike** M: whether a system-wide driver can hand `dwm.exe` to Intel's, so
      that the desktop does not depend on ours
- [ ] **spike** M: what OpenGL and Direct3D allow per program without touching
      Intel's registration

## Extensions beyond OpenGL 4.6

What 4.6 already includes is covered by the version phases. These are extra, in
the order programs are likely to miss them.

- [ ] M: WGL context creation, pixel formats and swap control (with windows)
- [ ] M: `EXT_texture_compression_s3tc`
- [ ] M: `ARB_shading_language_include`, `ARB_parallel_shader_compile`
- [ ] M: `KHR_shader_subgroup`, `ARB_shader_viewport_layer_array`, `ARB_shader_clock`
- [ ] L: `ARB_gpu_shader_int64`
- [ ] L: GPU pointers (`NV_shader_buffer_load`, `NV_vertex_buffer_unified_memory`),
      after buffer device address in Vulkan
- [ ] L: `NV_command_list`: state and draws recorded once and replayed
- [ ] XL: `EXT_mesh_shader` (the same model as `VK_EXT_mesh_shader`) and
      `NV_mesh_shader`, emulated with compute and indirect draws
- [ ] L: `EXT_memory_object` and `EXT_semaphore` for Windows, to share with Vulkan
- [ ] L: `KHR_blend_equation_advanced`, `ARB_fragment_shader_interlock`
- [ ] XL: sparse textures, conservative rasterisation
      Conservative rasterisation is needed anyway for feature levels 12_1 (tier 1)
      and 12_2 (tier 3); Haswell has none. Expose it as the NVIDIA or Intel
      extension: there is no ARB one.
- [ ] **spike** M: `NV_DX_interop2`, sharing with a Direct3D that is not ours

---
## Our own OpenGL extensions

After 4.6, and as extensions under our own prefix: the version number is
Khronos's, and a program must be able to ask for each feature.

- [ ] M: design command lists recorded on any thread and run on one
- [ ] M: immutable pipeline state objects
- [ ] XL: Work Graphs in OpenGL, with their asynchronous execution, on the same
      core as the Direct3D 12 ones
- [ ] S: list what else Direct3D 12 and Vulkan offer that OpenGL cannot ask for,
      and decide which get an extension
- [ ] M: measure what each saves in CPU time against plain OpenGL

---
## Debugging and profiling

Standard interfaces first, so that existing tools work, then what only the driver
can offer. All of it is off unless asked for, and costs nothing then. Dumps hold
the application's data, so they are written only on request.

- [ ] M: GPU timestamps, exposed as Vulkan and OpenGL queries
- [ ] S: debug names, labels and messages (`VK_EXT_debug_utils`, `KHR_debug`)
- [ ] S: kernel statistics (instructions, registers, spills), also through
      `VK_KHR_pipeline_executable_properties`
- [ ] M: a trace of every submission with its GPU time, in a format a standard viewer opens
- [ ] S: dump SPIR-V, IR, machine code and batches to a folder
- [ ] M: run a chosen dispatch on the CPU interpreter and inspect any value
- [ ] M: find out what RenderDoc needs from a driver, and check that it captures on ours

---
## Across all phases

- [ ] Every GPU feature has a test that compares against a CPU result
- [ ] Offline tests in continuous integration (no GPU there)
- [ ] Performance numbers kept per release
- [x] Contributor guide: how captures work, and why they must never be shared
- [ ] First public release once phase 1 is complete and the build works from a fresh clone

## Main risks

| Risk | Effect | Response |
|---|---|---|
| Direct3D will not load a side-by-side driver | DirectX goal needs a system change or is dropped | Answer the phase 8 spike early |
| Private kernel driver data differs between builds | Works on one machine only | Detect and refuse; support builds one at a time |
| A GPU hang or blue screen during development | Lost work | Guarded runs, one change at a time |
| Scope: three APIs is very large for a small project | Nothing gets finished | One API at a time; each phase ends in something usable |
| Emulated features are too slow to be useful | Level is technically met, practically not | Measure; say so in the documentation |

## Suggested order for the next steps

1. Finish what is partly done in phase 3: viewport and scissor, depth and
   stencil, texture sampling.
2. The rest of what Vulkan 1.0 needs from phase 3: multisampling, more formats,
   queries, storage images.
3. The foundations of phase 2 that programs notice: memory on demand, fences,
   device loss, thread safety.
4. Phase 5: validation layers, then the conformance suite.
5. The phase 8 spike on loading a D3D12 driver, since its answer may change the goal.
