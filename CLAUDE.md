# hsw-umd (repository: haswell-graphics-driver)

Experimental user-mode graphics driver for Intel Haswell (HD 4600) on Windows,
written from scratch. It talks to Intel's kernel driver through D3DKMT. Targets
OpenGL 4.6, Vulkan 1.2 and DirectX 12. Public and educational; MIT.

Where things stand and what is next: `docs/ROADMAP.md`. How it fits together:
`docs/ARCHITECTURE.md`. Read `docs/HARDWARE_NOTES.md` before touching
`crates/hsw/src/gen75/`.

## Commands

```
.\build.cmd                                   # cargo build, offline tests
pwsh -File tools\fetch-deps.ps1               # headers and glslang, once
pwsh -File tools\setup-hooks.ps1              # git hooks, once
pwsh -File tools\progress.ps1                 # after ticking a roadmap item
pwsh -File tools\run-safe.ps1 target\release\spirv_test.exe --submit [name]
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

- Rust 2024, no external crates. `cargo fmt` and `cargo clippy` clean; no
  warnings. `unsafe` only in `kmt` and the Vulkan driver, with its reason.
  Comments say why, not what.
- A hardware encoding is taken from a capture of Intel's driver, and checked in
  the tests of `gen75/eu.rs` against the captured words. Do not guess encodings.
- Every GPU feature has a test that compares with a CPU result: the interpreter
  in `crates/hsw/src/ir.rs`, or reference code in the test.
- Commits: `feat|fix|refactor|test|chore: subject`, at most 70 characters.
- Every object, handle and page is released by its owner. Anything that creates
  objects gets a place in the recycling test of `vulkan_test`.
- Write down what you learn: hardware facts in `docs/HARDWARE_NOTES.md`,
  problems and their fixes in `docs/PROBLEMS.md`, and the story in
  `docs/process.md` (personal, never committed), in the same session.
- A finished item is ticked in `docs/ROADMAP.md` and noted in `CHANGELOG.md`, in
  the same commit.

## Gotchas

- The Vulkan loader ignores `VK_DRIVER_FILES` in elevated processes.
- A new IR operation needs a case in the interpreter (`ir.rs`) and one in
  `gen75/codegen.rs`.
