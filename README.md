# hsw-umd

An experimental user-mode graphics driver for Intel Haswell GPUs on Windows.

This project is for educational purposes. It is not affiliated with or endorsed by
Intel. Licensed under the [MIT License](LICENSE).

**It is not a usable driver yet.** It cannot run any game or application. Today it
can submit its own GPU commands through Intel's kernel driver, and replay a
captured 3D copy.

## Goal

OpenGL 4.6, Vulkan 1.2 and DirectX 12 (feature levels 12_0 to 12_2) on Haswell.
Features the chip lacks are to be emulated, on the GPU where possible and on the
CPU otherwise. Expect the heavier ones to be slow. Mesa is a reference, not a
dependency.

Versions are built up in order:

- Vulkan 1.0, 1.1, 1.2
- OpenGL 3.3, 4.3, 4.4, 4.5, 4.6
- DirectX 12 11_0, 11_1, 12_0, 12_1, 12_2

## Supported hardware

Only what has been tested:

- Intel HD Graphics 4600 (`8086:0412`)
- Intel driver `20.19.15.4531`
- Windows 10 22H2, x64

`probe.exe` and `replay.exe` refuse to run on anything else, because they depend on
private data layouts that can differ between driver builds.

## Warning

These tools send hand-built commands to your GPU. A mistake can reset the display
or blue-screen the PC. Save your work first, and use at your own risk. Nothing here
installs a driver or changes system settings.

## Build

Needs Visual Studio 2022 (or Build Tools) with C++, and a Windows SDK.

```
.\build.cmd
```

## Run

Run these from the repository root, in PowerShell 7.

```
.\build\probe.exe                    # dry run, submits nothing
pwsh -File tools\run-safe.ps1 build\probe.exe --submit

New-Item -ItemType Directory -Force captures
.\build\capture.exe 4096 > captures\run.txt
.\build\replay.exe                   # dry run
pwsh -File tools\run-safe.ps1 build\replay.exe --submit
```

`run-safe.ps1` adds a time limit, checks for display resets and blocks further runs
after a failure.

**Do not share your `captures` folder.** It holds raw memory dumps that can include
your user name and environment variables.

## Layout

- `src/kmt/` kernel interface experiments
- `tools/capture.cpp` logs what Intel's driver sends to the kernel
- `tools/run-safe.ps1` guarded test runner
