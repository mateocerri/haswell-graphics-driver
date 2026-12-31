# Contributing

This is an educational project; see the warning in the [README](README.md) first.

## Setup

```
pwsh -File tools\fetch-deps.ps1
.\build.cmd
pwsh -File tools\setup-hooks.ps1
```

The hooks refuse private files and secrets, check the commit subject and the
roadmap table, check the formatting, and run the offline tests before a push. `setup-hooks.ps1`
downloads [Lefthook](https://github.com/evilmartians/lefthook) into `third_party\`
and checks it against a pinned checksum.

## Changes

- Pick an item from [docs/ROADMAP.md](docs/ROADMAP.md). When it is done, tick it,
  run `pwsh -File tools\progress.ps1` and add a line to the changelog.
- Include a test that compares the GPU's result with one computed on the CPU. Say
  in the pull request what you ran on real hardware; CI has no Haswell GPU.
- Conventional Commits: `feat`, `fix`, `refactor`, `test`, `chore`.

## Never share captures

The `captures\` folder holds raw memory dumps that can contain your user name,
environment variables and Intel's code. Do not commit it, and do not attach it to
issues.

## Other hardware and drivers

The programs refuse to run on anything but the tested GPU and driver build. Reports
from other Haswell parts are welcome; say which `PCI ID` and driver version.
