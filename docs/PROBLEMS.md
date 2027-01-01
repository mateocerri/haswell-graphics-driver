# Problems and how they were solved

What went wrong or surprised us, newest first. Hardware facts are in
[HARDWARE_NOTES.md](HARDWARE_NOTES.md).

## Running a program we did not write

The first third-party program (a Mandelbrot renderer) needs one 117 MB buffer:
more than the 64 MB heap the driver held. Each allocation now has its own GPU
memory, created when asked and released when freed.

Its dispatch is also large enough to risk Windows' 2 second GPU timeout, so
dispatches are submitted in pieces, using the walker's starting group IDs.

Its picture differs from the author's in 8653 of 7.7 million pixels. Against the
same maths on the CPU, ours differs in 5737 and the author's in 9237, all where
the picture itself changes: rounding at the edge of the fractal.
## Memory that was never released

Some drivers grow while a program runs and never shrink. An audit found that ours
would have:

| Problem | Fix |
|---|---|
| GPU buffers, contexts and devices lived until the process exited | each is destroyed when its owner is dropped; buffers keep their device alive until then |
| Enumerating adapters opened every one and closed none | all but the chosen one are closed at once |
| The Vulkan driver kept its 64 MB heap after the last device was destroyed | the GPU is closed with the last logical device |
| `vkFreeCommandBuffers`, `vkResetCommandBuffer`, `vkResetCommandPool`, `vkFreeDescriptorSets` and `vkResetDescriptorPool` were missing, so a program that recycles objects every frame could only allocate more | implemented |

`vulkan_test` now creates, uses and releases everything 2000 times, then opens and
closes 60 devices, and fails if private memory or handles grow. To check that it
can fail, two releases were removed on purpose: it reported 712 KiB and 4 MiB of
growth.

Limit: memory given to the GPU does not show in the process's private bytes or in
the system's commit figure. A leak is seen through the bookkeeping that goes with
it, about 70 KiB per device, so a GPU allocation leaked without it could be missed.

## Shaders are found from an instruction base

The first disassembly of the captured vertex shader was empty. Kernel pointers in
the state are offsets from the instruction base set by `STATE_BASE_ADDRESS`, not
addresses, and a later `STATE_BASE_ADDRESS` in the same batch leaves it unchanged
when its modify bit is clear.

## Compact instructions

Intel's kernels use an 8-byte form that needs tables to expand. We write the
16-byte form of the same operation instead, and confirm it on the GPU against a
CPU result (`pln`).

## References that were stricter than the specification

`ldexp` results too small for a normal float came back as zero: the GPU flushes
them, as GLSL allows. The CPU reference now does the same.

## An unfair comparison

Our maths shader first looked 4.1 times longer than Intel's partly because the
GLSL used a loop where the HLSL did not. Both sources now do the same work.

## Porting from C to Rust

- The code generator could be checked byte for byte: 80,000 random programs gave
  identical kernels.
- The SPIR-V front end could not: the C code emitted instructions in the order
  MSVC happened to evaluate function arguments. Shader tests verify it instead.
- The C front end used global state, so two threads could not compile at once.

## Building and loading

- The Vulkan loader ignores `VK_DRIVER_FILES` in elevated processes. The test
  lowers its own integrity level first.
- A compiler cache configured for the whole machine but not on `PATH` broke every
  build. A git-ignored `.cargo/config.toml` in the repository turns it off.

## A copied bit that broke loops

The first compiled pixel shader was wrong in 240 of 25088 pixels, only in a value
built by a loop, and only where neighbouring pixels needed different counts. The
compute tests run the same loops correctly, so the difference was in the pixel
shader state: a bit copied from Intel, whose shader had no loops. See
HARDWARE_NOTES.

## A structure with fields missing

The Vulkan bindings are written by hand, and the depth and stencil state was
declared without its stencil and depth bounds fields. The layout assertions,
whose numbers a C program prints from the Khronos headers, stopped the build.
Declare no structure without them.

## Bases that read as zero

`gl_VertexIndex` came out without the first vertex. The vertex element stored the
hardware's numbers in its first two components and copied the bases into the
last two, which silently gives 0. Copies go first. The test now starts every draw
at vertex 1 and instance 1.

## Zeros in part of a triangle

Uniform buffers read in a pixel shader came back as zero for some pixels only:
the channel mask in the message header. See HARDWARE_NOTES.

## Freed addresses that could not be mapped

After about a hundred allocations and frees in mixed sizes,
`MapGpuVirtualAddress` refused (0xC0000001) a page that was free: every range
over it had been released, and each release had reported success. Neither
64 KiB alignment nor a synchronous destroy changed it. The cause is not known.
The driver now uses its address window in turn, wrapping at the end, and steps
over any address Windows refuses. The test makes 4000 random allocations and
frees, then goes round the window several times.

## Multiply-high division was slower for us

Intel's compiler divides by a constant with a multiply-high, which makes its own
code about 3 times faster than the math unit on 16 chained divisions. The same
sequence in our compiler was about 20% slower than the math unit on 64 chained
`x / 7u` (2.4 ms against 2.0 ms per dispatch). We guess the ten or so dependent,
unscheduled instructions cost more than one `math`. Only powers of two, which
need a single shift or mask, avoid the math unit. Worth measuring again once the
compiler schedules instructions.

## The recycling check is noisy

It measures the growth of the process over 2000 rounds. One run grew 768 KiB and
failed; four others grew between -416 and 176 KiB. A real leak grows with the
number of rounds in every run. The figure also depends on when Windows trims the
process: over 8000 rounds it ends some 60 MiB lower. It is now measured after
500 rounds of warm-up, against a limit of 1 MiB, half of what 1 KiB a round
would make.

With textures and the feature cases added to the rounds, three runs grew
between 1.2 and 1.4 MiB, while 8000 rounds still ended 60 MiB lower. A run past
the limit now measures 2000 rounds more, and fails only if they grow as much.

With mipmapped textures in half the texture rounds it once read 1352 KiB; three
runs right after read 744, 744 and 96, and 8000 rounds ended 62 MiB lower.

## A whole region of GPU addresses is refused

After a few thousand allocation rounds, `MapGpuVirtualAddress` failed for every
address tried above about `0x77000000`, and allocation gave up after 16 tries,
each only the allocation's size further on. A refused address now moves the next
try 64 MiB on, so 40 tries cross the whole window. We do not know what holds the
region.

## The driver choice stayed in the shell

`tools/run-app.ps1` set `VK_DRIVER_FILES` and `PATH`, which in PowerShell stay in
the calling shell: later programs started by hand still used this driver. The
script now puts both back.

## Clearing was slower than drawing

The CPU cleared a colour image with a copy call for every pixel: a 1280x720
window with one triangle ran at 171 fps, 4.9 ms of each frame inside
`vkQueueSubmit`. Copying a row at a time gives 410 fps and 1.4 ms. About 1 ms is
still the GDI copy to the window. The GPU should do both.

## Two reads of one element merged as neighbours

A random program failed: `next = i + 1; i = next;` then reads at `i` and at
`next`. The merge took `next` to mean "i + 1" although `i` had changed since, so
it read two consecutive elements where both reads wanted the same one. An index
built from a variable now counts only while the variable is unchanged, loops
included. The merge had passed the regression until a run with seed 1.

## A long vertex shader lost one instruction

A shader summing 16 attributes gave a sum one term short, while the CPU
interpreter agreed with the expected value and the generated code read right.
Which term was wrong moved with the code, but it was always one instruction
doing nothing: number 256, 4 KiB into the kernel. The vertex kernel started at
`SHADER_AREA + 0xF000`, 4 KiB short of the vertex area, where a numbered draw
writes four dwords of bases: one instruction's worth of zeros. The areas moved
apart, and a compile-time assertion keeps them so.

## Discarded pixels written to targets 1 to 3

With four render targets, `discard` held for the first and not for the others,
although every write was predicated. The writes after the first carry a header,
and the render cache takes the pixel mask from it. A capture of Intel's driver
doing the same draw stores the live mask in the header before those writes.

## One submission per draw

Sascha Willems' `pipelines` example makes about 180 small draws a frame, each
submitted and waited for by itself, and ran at 22 fps. Draws with the same
targets and scissor now share a batch (about ten fit in its 8 KiB): 44 fps. It
still spends most of the frame waiting for the GPU. Sending the depth buffer
setup only when it changes was tried and gained nothing.

## Vertex shaders slow from repeated uniform loads

The frame of `pipelines` was mostly vertex work: cutting every draw to three
vertices took it from 27 to 10 ms, clipping every pixel only to 22. Its vertex
shader loaded its matrices again at each use, 22 memory messages. The compiler
now shares repeated values in graphics shaders (10 messages), which may need
more registers; graphics stages cannot spill, so a program that no longer fits
is compiled as written. Uniforms in the thread payload (`3DSTATE_CONSTANT_VS`)
would remove most of the rest.

`3DSTATE_DRAWING_RECTANGLE` was also re-sent with every draw of a batch, although
the draws share it and it is not pipelined. Once a batch: 55 to 61 fps.

The vertex shader's instructions then mattered little (300 useless ones added
0.9 ms a frame); its messages did. Vertex shaders now get the buffer they read
most by a constant index in their registers: 61 to 71 fps. Fragment shaders still
read theirs with messages.

## Not waiting between batches gained nothing

**Symptom.** With four batches in flight, `pipelines` ran as fast as when each
was waited for (77 fps both ways).

**Cause.** The CPU spent 1.7 s of 2.4 s waiting for the GPU either way: between
the batches of one submission it only records draws whose kernels it already has.
What it does spend time on is outside a submission, where `vkQueueSubmit` and the
presentation still wait.

**What is left.** Fences that signal later would only help an application that
does much work on the CPU between submitting and waiting, and presentation would
have to stop waiting too.
