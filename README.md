# Haswell graphics driver (hsw-umd)

An experimental user-mode graphics driver for Intel Haswell GPUs on Windows.

This project is for educational purposes. It is not affiliated with or endorsed by
Intel. Licensed under the [MIT License](LICENSE).

**It is not a usable driver yet.** It is not conformant, and most programs ask for
something that is missing. What works today:

- submitting its own GPU commands through Intel's kernel driver
- compiling SPIR-V compute, vertex and fragment shaders to Haswell machine code,
  with compute results checked against the CPU
- a partial Vulkan 1.0 driver, loaded directly or through the Khronos loader:
  compute, and 3D with depth and stencil, blending, four render targets,
  mipmapped 2D textures, indexed, instanced and indirect draws, lines and
  wireframe
- windows, presented through GDI
- several third-party examples, among them Sascha Willems' `triangle`, `texture`,
  `descriptorsets` and `pipelines`. Their pictures have not been compared with
  another driver's

Missing, among other things: multisampling, tiled surfaces, most formats,
geometry and tessellation shaders, and queries. See
[what Vulkan 1.0 still misses](docs/VULKAN_GAPS.md). OpenGL and DirectX are not
started.

## Run a program on it

Nothing is installed. The driver is chosen for one program at a time, and
everything else keeps using what it used before. From a shell that is not
elevated:

```
.\build.cmd
cmd /c tools\build-loader.cmd            # the Khronos Vulkan loader, once
cmd /c tools\build-example.cmd           # a third-party Mandelbrot renderer
cd third_party\vulkan_minimal_compute
..\..\tools\run-app.ps1 .\mandelbrot.exe
```

Sascha Willems' examples run too: two headless ones, and the triangle in a
window:

```
cmd /c tools\build-examples.cmd
.\tools\run-app.ps1 build\examples\computeheadless.exe
.\tools\run-app.ps1 build\examples\renderheadless.exe     # writes headless.ppm
.\tools\run-app.ps1 build\examples\triangle.exe --resourcepath third_party/sascha-examples
```

Most programs will still ask for something that is missing (see
`docs/VULKAN_GAPS.md`). A program on this driver is not protected by the test guard.

## Goal

OpenGL 4.6, Vulkan 1.2 and DirectX 12 (feature levels 12_0 to 12_2) on Haswell.
Features the chip lacks are to be emulated, on the GPU where possible and on the
CPU otherwise. Expect the heavier ones to be slow. Mesa is a reference, not a
dependency.

Progress and plan: [docs/ROADMAP.md](docs/ROADMAP.md). Also: [architecture](docs/ARCHITECTURE.md),
[testing](docs/TESTING.md), [hardware notes](docs/HARDWARE_NOTES.md), [problems and fixes](docs/PROBLEMS.md),
[contributing](CONTRIBUTING.md), [changelog](CHANGELOG.md).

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

Written in Rust, with no external crates. Needs [Rust](https://rustup.rs) with the
MSVC toolchain, and a Windows SDK. To test the SPIR-V front end, first run
`pwsh -File tools\fetch-deps.ps1`, which downloads `glslang` and Khronos headers
into `third_party\`.

```
.\build.cmd
```

It builds everything and runs the offline tests. The Vulkan driver is
`target\release\hsw_vulkan.dll`.

## Run

Run these from the repository root, in PowerShell 7. Without `--submit` nothing is
sent to the GPU.

```
pwsh -File tools\run-safe.ps1 target\release\draw.exe triangle --submit    # build\triangle.bmp
pwsh -File tools\run-safe.ps1 target\release\draw.exe fill --submit
pwsh -File tools\run-safe.ps1 target\release\compute_test.exe 128 --submit
pwsh -File tools\run-safe.ps1 target\release\compiler_test.exe 300 12345 --submit
pwsh -File tools\run-safe.ps1 target\release\spirv_test.exe --submit
pwsh -File tools\run-safe.ps1 target\release\vulkan_test.exe --submit

tools\build-loader.cmd
pwsh -File tools\run-safe.ps1 target\release\vulkan_test.exe --submit third_party\build-loader\loader\vulkan-1.dll
```

`tools\research\` holds two C programs that observe Intel's driver, built with
Visual Studio's compiler:

```
tools\research\build.cmd
New-Item -ItemType Directory -Force captures
.\build\capture.exe 4096 > captures\run.txt
pwsh -File tools\run-safe.ps1 build\probe.exe --submit
```
`run-safe.ps1` adds a time limit, checks for display resets and blocks further runs
after a failure.

**Do not share your `captures` folder.** It holds raw memory dumps that can include
your user name and environment variables.

## Layout

- `crates/hsw/` the core: `ir`, the `spirv` front end, the `kmt` kernel interface,
  and `gen75` (instruction encoding, code generation, compute, renderer)
- `crates/hsw-vulkan/` Vulkan driver
- `crates/hsw-tools/` test programs
- `tests/shaders/` GLSL shaders the tests run
- `tools/research/` logs what Intel's driver sends to the kernel
- `tools/run-safe.ps1` guarded test runner
