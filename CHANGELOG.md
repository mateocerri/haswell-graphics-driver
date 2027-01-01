# Changelog

Not released yet.

## Unreleased

### Port to Rust
- The driver, its tools and tests are Rust, built with Cargo, without external
  crates. Kernels match the C compiler's byte for byte on 80,000 random programs.
- Compiling shaders from several threads is now safe.
- The replay tool, which the renderer replaced, is gone.

### Shader compiler
- Copies and dead code are removed before code generation: 5% fewer IR
  instructions across the test shaders
- Damaged SPIR-V modules are fuzzed in the offline tests, and a module with huge
  nested types is refused at once
- SPIR-V compute shaders: integer and float maths, division and built-ins
- Control flow with `continue`, early return and inlined functions
- `switch`, matrices, and local, global and constant arrays
- Bit operations, float packing, inverse trigonometry, hyperbolics, `determinant`
  and `inverse`; specialization constants
- Vectors, structs, arrays, shared memory, barriers, atomics
- SIMD8 and SIMD16; register spilling to scratch memory

### Driver
- `HSW_DUMP=<folder>` writes the SPIR-V, IR, kernels and batches there
- Vulkan 1.0 compute driver, loadable through the Khronos loader
- Pipelines keep their compiled kernels instead of compiling on every dispatch
- Vertex and fragment shaders compiled from SPIR-V: inputs, outputs, control flow
  and math
- Vulkan graphics, offscreen: images, render passes, framebuffers, graphics
  pipelines, vertex buffers, draws and copies
- `gl_VertexIndex` and `gl_InstanceIndex`
- Sascha Willems' `computeheadless` and `renderheadless` examples run
  correctly on the driver (`tools\build-examples.cmd`)
- Division and remainder by a constant power of two are a shift or a mask
- Reads and writes of neighbouring buffer elements share a message, up to four
  dwords each; test dispatches run 8 to 15% faster
- Fixed: two reads or writes could be merged as neighbours after the variable in
  their index had changed
- Mipmapped 2D textures: copies and blits to any level, views of a range of
  levels, and samplers with a mip filter, a bias and limits
- `texture()` with a level-of-detail bias
- Fixed: a texture declared and never sampled made every draw fail
- `vkCmdClearColorImage` clears the levels it is given
- 16 vertex attributes and buffers, integer attributes, and every vertex format
  Vulkan requires
- `discard` in fragment shaders
- Derivatives: `dFdx`, `dFdy` and `fwidth`
- Draws that share their targets go to the GPU several to a batch, which doubled
  the frame rate of Sascha Willems' `pipelines` example
- Vertex and fragment shaders compute and load each value once: `pipelines`
  went from 37 to 55 frames a second
- Line lists, line strips and wireframe (`fillModeNonSolid`, for lines; points
  and wider lines are not supported)
- The draws of one submission run without the CPU waiting between their batches
- Fragment shaders too get their most read uniforms in registers
- A vertex shader's uniforms arrive in its registers instead of being read from
  memory: `pipelines` went from 61 to 71 frames a second
- Four render targets
- D16 depth buffers, and D32 with stencil: the stencil test and its dynamic state
- Fixed: a draw using `gl_VertexIndex` or `gl_InstanceIndex` overwrote one
  instruction of a vertex shader longer than 4 KiB
- Windows: `VK_KHR_surface`, `VK_KHR_win32_surface` and `VK_KHR_swapchain`,
  presenting through GDI
- Sascha Willems' `triangle` example runs in a window
- Colour clears are much faster
- Dynamic uniform and storage buffers
- `R8`, `RG8`, 16 bit float and sRGB images
- Flat fragment shader inputs (float vectors)
- Image format queries answer for the formats and uses that work
- Up to four descriptor sets; with more than one, bindings 0 to 15 in each
- Textures in Vulkan fragment shaders: `texture()` on up to 16 combined image
  samplers, nearest and linear filters, repeat, mirror and clamp
- Uniform buffers and push constants in vertex and fragment shaders
- Every Vulkan 1.0 core function exists: transfers, clears, blits, indirect draws
  and dispatches, secondary command buffers, subpasses, events, semaphores and
  the pipeline cache. Query pools and sampled images report that they are missing
- Fixed: allocating could fail after many allocations and frees
- Depth testing, blending, write masks, culling, index buffers and instancing,
  with their encodings captured from Intel's driver
- Textures: nearest and linear sampling with wrapping, in the draw test
- A third-party Vulkan compute program runs unmodified; `tools/run-app.ps1` runs
  a program on the driver without installing it
- Each allocation has its own GPU memory, up to 512 MB; large dispatches are
  submitted in pieces
- Everything is released when destroyed; freeing and resetting command buffers and
  descriptor sets

### Hardware
- Own command submission through D3DKMT
- Flat triangles with our own pipeline state
- Our own vertex shader, with colours interpolated across the triangle

### Project
- Roadmap with progress tracking, git hooks, CI and draft releases
