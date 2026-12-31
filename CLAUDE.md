# hsw-umd

Experimental user-mode graphics driver for Intel Haswell (HD 4600) on Windows,
written from scratch. It talks to Intel's kernel driver through D3DKMT. Targets
OpenGL 4.6, Vulkan 1.2 and DirectX 12. Public and educational; MIT.

Where things stand and what is next: `docs/ROADMAP.md`. How it fits together:
`docs/ARCHITECTURE.md`. Read `docs/HARDWARE_NOTES.md` before touching
`src/hw/gen75/`.

## Commands

```
.\build.cmd                                   # configure, build, offline tests
pwsh -File tools\fetch-deps.ps1               # headers and glslang, once
pwsh -File tools\setup-hooks.ps1              # git hooks, once
pwsh -File tools\progress.ps1                 # after ticking a roadmap item
pwsh -File tools\run-safe.ps1 build\spirv_test.exe --submit [name]
```

GPU tests and when to run them: `docs/TESTING.md`.

## Safety rules

- Never replace or install a driver, or change registry or system settings.
  Everything must be reversible.
- Anything that submits to the GPU runs through `tools\run-safe.ps1`, after its
  offline or dry run passes. Try new hardware features with the smallest case first.
- If the guard trips, find out why before `-Reset`.
- Stay on Intel driver `20.19.15.4531`: private data layouts depend on it.

## Privacy

- `captures/` holds raw memory dumps with personal data and Intel's code. Never
  commit or share it.
- No user names, personal paths or addresses in tracked files. The hooks check.

## Conventions

- C11 with MSVC, `/W3` without warnings. Comments say why, not what.
- A hardware encoding is taken from a capture of Intel's driver, and checked in
  `tests/eu_test.c` against the captured words. Do not guess encodings.
- Every GPU feature has a test that compares with a CPU result: the interpreter
  in `src/compiler/ir.h`, or reference code in the test.
- Commits: `feat|fix|refactor|test|chore: subject`, at most 70 characters.
- A finished item is ticked in `docs/ROADMAP.md` and noted in `CHANGELOG.md`, in
  the same commit.

## Gotchas

- The Vulkan loader ignores `VK_DRIVER_FILES` in elevated processes.
- `ir_eval.inc` holds the interpreter's instruction cases: a new IR operation
  needs a case there and one in `codegen.c`.
