# hsw-umd

An experimental user-mode graphics driver for Intel Haswell GPUs on Windows.

This project is for educational purposes. It is not affiliated with or endorsed by
Intel. Licensed under the [MIT License](LICENSE).

**It is not a usable driver yet.** It cannot run any game or application. What works
today:

- submitting its own GPU commands through Intel's kernel driver
- drawing flat-coloured 2D triangles into an image, with its own pipeline state,
  vertices and pixel shader
- running compute shaders
- compiling a small integer and float intermediate representation, with branches and loops, to Haswell machine code,
  checked on the GPU against a CPU interpreter
- translating a subset of SPIR-V compute shaders, written in GLSL, and running them
  on the GPU
- the start of a Vulkan driver: ordinary compute programs run on it, with up to
  64 storage buffers, push constants, workgroups of up to 1024 invocations and 3D
  dispatches. It is not conformant and reports Vulkan 1.0. It works both loaded directly and
  through the Khronos loader

Above 512 invocations the compiler runs 16 per thread, which leaves room for about
half as many live values, so a large shader may fail to build.

Shaders have integer and float division and the common math built-ins; the float
functions were measured within Vulkan's precision limits on this GPU
(`build\math_test.exe`).

Shared memory, barriers and atomics work too.

Functions (inlined), continue and early return, vectors, structs and arrays in buffers and shared memory work, and values that
do not fit the registers are spilled to scratch memory.

Not supported in shaders yet: matrices, images and switch.

## Goal

OpenGL 4.6, Vulkan 1.2 and DirectX 12 (feature levels 12_0 to 12_2) on Haswell.
Features the chip lacks are to be emulated, on the GPU where possible and on the
CPU otherwise. Expect the heavier ones to be slow. Mesa is a reference, not a
dependency.

The plan, in phases and milestones, is in [docs/ROADMAP.md](docs/ROADMAP.md).

Versions are built up in order:

- Vulkan 1.0, 1.1, 1.2
- OpenGL 3.3, 4.3, 4.4, 4.5, 4.6
- DirectX 12 11_0, 11_1, 12_0, 12_1, 12_2

## Supported hardware

Only what has been tested:

- Intel HD Graphics 4600 (`8086:0412`)
- Intel driver `20.19.15.4531`
- Windows 10 22H2, x64

The test programs refuse to run on anything else, because they depend on
private data layouts that can differ between driver builds.

## Warning

These tools send hand-built commands to your GPU. A mistake can reset the display
or blue-screen the PC. Save your work first, and use at your own risk. Nothing here
installs a driver or changes system settings.

## Build

Needs Visual Studio 2022 (or Build Tools) with C++ and its CMake tools, and a
Windows SDK. For the SPIR-V parts, first run `pwsh -File tools\fetch-deps.ps1`, which
downloads Khronos headers and `glslang` into `third_party\`. `build.cmd` configures with CMake, builds and runs the offline tests.

```
.\build.cmd
```

With CMake 3.20 or newer on your `PATH` you can also run it directly:

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release
```

## Run

Run these from the repository root, in PowerShell 7. Without `--submit` nothing is
sent to the GPU.

```
pwsh -File tools\run-safe.ps1 build\probe.exe --submit
pwsh -File tools\run-safe.ps1 build\draw.exe triangle --submit    # build\triangle.bmp
pwsh -File tools\run-safe.ps1 build\draw.exe fill --submit
pwsh -File tools\run-safe.ps1 build\compute.exe 128 --submit
pwsh -File tools\run-safe.ps1 build\compiler_test.exe 300 12345 --submit
pwsh -File tools\run-safe.ps1 build\spirv_test.exe --submit
pwsh -File tools\run-safe.ps1 build\vulkan_test.exe --submit

tools\build-loader.cmd
pwsh -File tools\run-safe.ps1 build\vulkan_test.exe --submit third_party\build-loader\loader\vulkan-1.dll
```

Research tools, which replay what Intel's driver does:

```
New-Item -ItemType Directory -Force captures
.\build\capture.exe 4096 > captures\run.txt
pwsh -File tools\run-safe.ps1 build\replay.exe --submit
```

`run-safe.ps1` adds a time limit, checks for display resets and blocks further runs
after a failure.

**Do not share your `captures` folder.** It holds raw memory dumps that can include
your user name and environment variables.

## Layout

- `src/kmt/` kernel interface layer and test programs
- `src/compiler/` intermediate representation and SPIR-V front end
- `src/vulkan/` Vulkan driver
- `src/hw/gen75/` Haswell commands, instruction encoding, code generation,
  renderer and compute
- `tests/` `eu_test` and `compiler_test`; `ctest` runs their offline parts
- `tools/capture.cpp` logs what Intel's driver sends to the kernel
- `tools/run-safe.ps1` guarded test runner
