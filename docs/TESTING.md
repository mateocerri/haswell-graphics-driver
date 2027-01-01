# Testing

## Without a GPU

`.\build.cmd` builds and runs these; so does CI.

| Test | Checks |
|---|---|
| `cargo test` | instruction encodings against words captured from Intel's driver |
| `compiler_test N` | random programs compile |
| `spirv_test` | shaders translate, compile, and the interpreter matches reference code |
| `fuzz_test [rounds] [seed]` | damaged shader modules crash neither the front end nor the code generator |

## On the GPU

Only on tested hardware, and only through the guard. The whole regression is
`pwsh -File tools\test-gpu.ps1`; one program at a time:

```
pwsh -File tools\run-safe.ps1 target\release\spirv_test.exe --submit
```

| Command | Checks | Run after changes to |
|---|---|---|
| `spirv_test.exe --submit [name]` | each shader against the CPU | compiler, compute |
| `compiler_test.exe 1000 SEED --submit` | random programs, GPU against interpreter | code generator |
| the same with `--wide` | SIMD16 | code generator |
| the same with `--spill` | scratch memory | code generator |
| `vulkan_test.exe --submit third_party\build-loader\loader\vulkan-1.dll` | the driver through the loader, with out-of-bounds checks | driver |
| the same | objects created and released 2000 times, 60 devices: memory must not grow | anything that allocates |
| `math_test.exe --submit` | float precision | maths |
| `compute_test.exe 8192 --submit` | a large dispatch | compute |
| `draw.exe triangle --submit` | pixel-exact coverage | renderer |
| `draw.exe batched --submit` | a draw sampling what the one before drew; more kernels than the arena holds | batching |
| `draw.exe color --submit` | a vertex shader and interpolated colours | renderer |

The programs are in `target\release\`. `tools\build-loader.cmd` builds the Khronos
loader once.
## The guard

`run-safe.ps1` leaves a marker in `captures\` while a program runs. A failure, a
timeout or a display reset leaves it there, and further runs are refused. Find the
cause, then `pwsh -File tools\run-safe.ps1 -Reset`.
- A graphics round compiles two shaders, so the Vulkan test takes minutes on a busy machine: run it with `run-safe.ps1 -TimeoutSec 180`.

The Vulkan test opens a 128x128 window without a frame near the top left corner
for about a second, flashing three colours: it checks presentation.

`HSW_SYNC=1` makes it wait for every batch.

`HSW_NO_BATCHING=1` makes the driver submit every draw by itself, to tell a
batching mistake from the rest.

`HSW_DUMP=<folder>` writes there every shader (SPIR-V and IR), kernel and batch.
The files hold the program's data: do not share them without reading them.
