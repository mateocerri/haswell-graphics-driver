# Haswell notes

Things that cost time to find out, on an HD 4600. Each comes from captures of
Intel's driver or from tests on this GPU. The exact words are in
`crates/hsw/src/gen75/eu.rs`, whose tests hold the captured words.

## Threads and dispatch

- `GPGPU_WALKER` takes the SIMD size, threads per group and a right mask for the
  last thread's channels.
- A workgroup has at most 64 threads here, so more than 512 invocations need SIMD16.
- A thread's payload is `r0`, the shared constants, then its own constants (the
  local ids). The group ids are `r0.1`, `r0.6` and `r0.7`.

## Instructions

- A dword `MUL` uses only 16 bits of its second operand. A full 32-bit multiply
  takes two multiplies, a shift and an add.
- Integer division exists in SIMD8 only; SIMD16 issues two halves.
- Jump distances are in 8-byte units.
- Float division is a reciprocal and a multiply, as in Intel's compiler.

## Memory

- Buffers are accessed statelessly: a 1 KB aligned base in the message header and
  a byte offset per channel.
- Shared memory: a kernel must first move `r0.1` into `sr0.1`, or every group uses
  the same slot and they corrupt each other once several run at once.
- A barrier is a gateway message followed by `wait`, and needs the barrier enable
  bit in the interface descriptor.
- Scratch: `MEDIA_VFE_STATE` holds the base and a size field meaning `2 KB << n`
  per thread. Thread ids are sparse, so room is reserved for 256 of them. The
  scratch block write obeys the channel mask, which makes spilling inside
  branches safe.

## Capturing

After `tools\research\build.cmd`, `build\capture.exe [mode] > captures\name.txt` runs a small Direct3D 12 program
under Intel's driver and dumps what reaches the kernel into `captures\bin`. To
learn a feature, write a mode whose HLSL needs it, then read the batch and the
kernel.
