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

## Vertex and pixel shaders

Learned from `capture.exe draw`, and reproduced by `draw.exe color`.

- A vertex thread takes two vertices. `g0` is the header with the entry handles;
  each following register holds one attribute as two vec4s, one per vertex.
- It ends by writing the vertex entry: the header with `0xFF00` or'ed into dword
  5, a zero vertex header, the position, then the attributes. Intel repeats the
  position as the first attribute and marks it as not interpolated.
- The pixel thread gets the barycentric coordinates in `g2` and `g3`, and from
  `g4` on two registers of plane equations for each attribute. `pln` evaluates one
  component.
- With positions in clip space, the clipper and the viewport transform of the
  setup stage must be on.

## What Intel's compiler does that ours does not

The same two shaders, written in HLSL for Intel's Direct3D 12 driver and in GLSL
for ours, compiled SIMD8. These are static counts, not timings.

| Shader | | Instructions | Bytes | Messages |
|---|---|---|---|---|
| maths and division | Intel | 86 | 984 | 7 |
| | ours | 382 | 6112 | 19 |
| 200 live values (spills) | Intel | 3491 | 36344 | 551 |
| | ours | 7417 | 118672 | 1999 |

Seen in Intel's kernels:

- Writes to consecutive dwords are merged into one message of four, also when the
  source writes them one at a time.
- Most instructions use the compact 8-byte form. We only emit the 16-byte one.
- Constants are immediate operands.
- Far fewer scratch messages are needed for the same live values.

## Starting group IDs

`GPGPU_WALKER` takes, for each axis, the first group ID and the end, not a count.
A dispatch can be cut into boxes and submitted piece by piece; the kernel still
sees the right IDs in its header. Confirmed by running the whole regression with
pieces of 96 invocations. `STATE_BASE_ADDRESS` bounds general state at 2 GB, so
buffers are mapped below that.

## Several dwords in one message

Bits 8 to 11 of an untyped surface message's descriptor leave channels out, red
to alpha (Haswell PRM, volume 7). `0xE` moves one dword per address; `0` moves
four consecutive ones, in four registers (eight at SIMD16). A write may only
leave out the last channels. The compiler merges reads or writes of neighbouring
elements this way: on the test shaders, dispatches run 8 to 15% faster.

## Multiplying to 64 bits

Intel divides by a constant with `mul(8) acc0 n m` then `mach(8) dst n m`
(captured words for `/7`: `00600041 24000C20 008D0E20 24924925` and
`10600049 2D600C21 008D0E20 24924925`; bit 28 lets `mach` write the
accumulator). At SIMD16 it does the second half the same way, on `acc0`, with
the mask off. We do not use it: see `PROBLEMS.md`.

## Surface formats

The format codes come from the Haswell manual, volume 2a; each one in use is
checked by drawing into it and comparing the pixels. The text extracted from
the manual shifts some codes by rows (`R8G8_UNORM` is 106h, not 10Dh). An sRGB target is written
with linear colours and the hardware encodes them.

## Sampling textures

- A SIMD8 `sample` takes a header, u and v. The header is the thread's g0 with
  dword 2 cleared; dword 3 already points at the sampler state. Descriptor
  `0x064A0000 | binding table entry`, four registers back.
- `SURFACE_STATE` dword 0 `0x231D0000` samples a linear R8G8B8A8_UNORM image.
  Direct3D's own textures are Y-tiled (`0x331D6000`): within a tile, 16 bytes of a
  row, then the next row down.
- Direct3D keeps the texture's surface state in its descriptor heap: the binding
  table entry is an offset from the surface state base that reaches far beyond it.
- A third vertex attribute arrives in planes g8 and g9, and `3DSTATE_SBE` dword 1
  grows to `0x00C01010`.
- With several samplers Intel does not use the descriptor's sampler number: it
  sets header dword 3 to that sampler's own state, 32-byte aligned, before each
  `sample`, and keeps the descriptor.
- `SAMPLER_STATE` dword 0: bit 14 linear minification, bit 17 linear
  magnification, bits 20-21 the mip filter (1 nearest, 3 linear). Dword 3: bits
  6-8 the U address mode and 3-5 the V one (0 wrap, 1 mirror, 2 clamp), with
  `0x0007E000` for address rounding.
- A sampled surface is described like a render target
  (`0x2001_0000 | format << 18`). The driver leaves two rows of room after an
  image, as the sampler may read past the last one.
## Mip levels

A 2D image's levels share the pitch: level 1 is below level 0, level 2 right of
level 1, the rest under level 2, each aligned to 4x4 texels as surface state
dword 0 declares (bit 16; bit 15 clear). Dword 5 holds the first level sampled
(bits 7:4) and the number of levels after it (bits 3:0). The sampler picks the
level from the coordinates of each 2x2 quad, so a plain `sample` needs no
derivatives from the shader, and it counts from the first level sampled, not from
level 0. `SAMPLER_STATE`: bias in dword 0 bits 13:1 (s4.8), minimum and maximum
level of detail in dword 1 bits 31:20 and 19:8 (u4.8). A bias from the shader is
message type 1 (`sample_b`, `capture.exe drawbias`): header, bias, u, v. Layout and fields from the
PRM and Mesa; checked by `vulkan_test`.

## Single program flow

Bit 31 of `3DSTATE_PS` dword 2 makes a thread's channels follow one instruction
pointer. Intel sets it for kernels without flow control. With it set, a loop whose
channels need different numbers of turns stops for all of them when the first is
done. We leave it clear.

## Scalar code on a SIMD4x2 vertex thread

A vertex thread has two vertices, each attribute register holding one in each
half. Reading component c with the region `<4;4,0>` from dword c gives channels
0-3 the first vertex's value and 4-7 the second's, so scalar code runs unchanged
as SIMD8, with three of every four channels wasted. Outputs are moved dword by
dword into the URB message. The vertex entry is: header, position, then
locations; the pixel shader reads from the second 256-bit unit, so its attribute
n is location n.

## Render targets, vertex input and the drawing rectangle

- A linear 2D render target is surface state dword 0 `0x2001_0000 | format << 18`,
  dword 3 the pitch minus one. Formats checked on the GPU: `R32G32B32A32_FLOAT`
  0x000, `B8G8R8A8_UNORM` 0x0C0, `R8G8B8A8_UNORM` 0x0C7.
- `3DSTATE_VERTEX_ELEMENTS`, per element: `binding << 26 | 1 << 25 (valid) |
  format << 16 | offset`, then four 3-bit controls from bit 28 down: 1 copies the
  source, 2 stores 0, 3 stores 1.0. Formats checked: `R32G32B32_FLOAT` 0x040,
  `R32G32_FLOAT` 0x085, `R8G8B8A8_UNORM` 0x0C7. Control 4 stores an integer 1.
  The other codes are from Mesa's `isl.h`; `vulkan_test` draws with all 38 of
  them and compares what the shader receives.
- A vertex URB entry must hold all the elements fetched. Its size is in 64-byte
  units minus one, bits 24:16 of `3DSTATE_URB_VS`, and the number of entries
  shrinks to fit the same space. Read length 9 (18 registers) works.
- `3DSTATE_DRAWING_RECTANGLE` clips every write, so it is where the scissor and
  the edge of the target are enforced.

## Discarding pixels

From `capture.exe drawkill`. The mask of the pixels a thread was started for is
in g1.7; `mov(1) f0.0 g1.7` puts it in the flag, a predicated `cmp` leaves set
the ones to keep, and the render target write is predicated on it (bit 16 of its
first dword). It ends the thread even with no pixel left. The one state change is
`3DSTATE_WM` dword 1 bit 25, "pixel shader kills pixel" (the name is Mesa's),
which keeps depth from being written before the shader has run.

Our kernels keep the discarded pixels in a register instead, and compare it with
zero at the end.

## Derivatives and helper pixels

From `capture.exe drawderiv`. Channels 0-3 are a 2x2 block (top left, top right,
bottom left, bottom right) and 4-7 the next. Fine x: `add g.1<2;2,0> -g<2;2,0>`;
fine y, in align16: `add g.zwzw -g.xyxy`. The dispatch mask already holds every
pixel of a block with one covered (PRM vol. 7, payload R1.1), so the others run
too, and the render target write without a header writes only covered ones.
`vulkan_test` checks a block with one pixel covered. Intel also sets the vector
mask, `3DSTATE_PS` dword 2 bit 30, for shaders that sample or take derivatives;
it changed nothing in that test, and we leave it clear.

## Lines and wireframe

From `capture.exe drawwire`, `drawlines` and `drawlinelist`.

- `3DPRIMITIVE` topology 2 is a line list and 3 a line strip; no state changes.
- Wireframe: `3DSTATE_SF` dword 1 goes from `0x402` to `0x42A`, the fill mode of
  front faces (bits 6:5) and back faces (bits 4:3) being 1.
- The line width stays 0 in `3DSTATE_SF` dword 2: lines of one pixel.

## Constants in registers

From `capture.exe drawconst`, a vertex shader reading root constants.

- `3DSTATE_CONSTANT_VS` `0x78150005`: dword 1 the registers (32 bytes each) of
  buffer 0, dword 3 its address, a multiple of 32, with the cache control in bits
  4:0. The address is a GPU address, not an offset from the dynamic state base,
  because of `INSTPM` bit 6, which the preamble sets.
- The URB space they pass through: `3DSTATE_PUSH_CONSTANT_ALLOC_VS`
  `0x79120000, 0x0002000E`, the same command for PS, GS, HS and DS with 0.
- The thread gets them from g1 on, before its vertex data.
- `3DSTATE_CONSTANT_PS` `0x78170005` has the same form. `3DSTATE_PS` dword 4 bit
  11 turns the constants on; they start at the dispatch GRF start register, and
  the setup data follows them.
- With both shaders using them: PS space `0x00020003`, VS `0x00050003`.
- A constant buffer bound as a descriptor Intel's driver does not push: its
  shader reads the whole of it in one block message.

## Several draws in a batch

Intel's batches hold several draws (`capture.exe drawd16`). The preamble, the
register loads and `MULTISAMPLE` come once. A draw after the first that sets
vertex buffers follows them with `PIPE_CONTROL 0x7A000003, 0x01000010`, which
invalidates the vertex cache. Each draw needs surface, dynamic and kernel memory
that no pending draw uses.

## Several render targets

From `capture.exe drawfour` and `drawfourkill`.

- A render target write per target, in order, each naming its binding table
  entry; only the last one ends the thread. `BLEND_STATE` has an entry a target.
- The first is the headerless write. The others carry a header: g0 and g1 as the
  thread got them, bit 11 of dword 0 ("target 0's alpha is here"), the target's
  number in dword 2, then target 0's alpha, then the colour. SIMD8 descriptors:
  `0x08030400` without the header, `0x0E0B0400` with it, plus `0x80001000`
  on the last one.
- After `discard`, predication is enough for the headerless write. A write with
  a header takes its pixels from the low word of the header's dword 15 (the
  thread's g1.7), so the live mask has to be stored there.

## Stencil and 16-bit depth

From `capture.exe drawstencil` and `drawd16`.

- `3DSTATE_DEPTH_BUFFER` dword 1: the format in bits 20:18 is D32_FLOAT 1 or
  D16_UNORM 5, repeated in `3DSTATE_SF` dword 1 bits 14:12; bit 27 says stencil
  is written.
- Stencil is a buffer of its own, a byte a pixel, W-tiled (64 by 64):
  `3DSTATE_STENCIL_BUFFER` `0x78060001, 0x8A000000 | (2 * pitch - 1), address`.
- `DEPTH_STENCIL_STATE` dword 0: test 31, front function 30:28, fail 27:25, depth
  fail 24:22, pass 21:19, writes 18, two sides 15, back function 14:12 and ops
  11:3. Dword 1: front compare and write masks, back compare and write masks,
  from the top byte down. The ops: 0 keep, 1 zero, 2 replace, 3 increment and
  clamp, 4 decrement and clamp, 5 increment, 6 decrement, 7 invert.
- The references are in `COLOR_CALC_STATE` dword 0: front 31:24, back 23:16.

## Depth, blending, culling, indices and instancing

From `capture.exe drawstate`, `drawstate2` and `drawids`, which vary every
setting so that each field shows; checked on the GPU by `vulkan_test`.

- DEPTH_STENCIL_STATE dword 2: test enable bit 31, function bits 29:27 (0 always,
  1 never, 2 less, 3 equal, 4 less or equal, 5 greater, 6 not equal, 7 greater or
  equal), write enable bit 26.
- `3DSTATE_DEPTH_BUFFER` dword 1: `2D << 29 | write 1 << 28 | D32_FLOAT 1 << 18 |
  pitch - 1`; dword 3 `(height - 1) << 18 | (width - 1) << 4`. The buffer is
  Y-tiled: pitch a multiple of 128, rows of 32. Bit 22 enables the hierarchical
  buffer, which we leave off. With a depth buffer, `3DSTATE_SF` dword 1 bits 14:12
  say its format (1).
- BLEND_STATE dword 0: enable 31, independent alpha 30, alpha operation 28:26,
  source alpha factor 24:20, destination alpha factor 19:15, colour operation
  13:11, source factor 9:5, destination factor 4:0. Dword 1 bits 24 to 27 disable
  writes of blue, green, red, alpha.
- Culling: `3DSTATE_SF` dword 2 bits 30:29 and `3DSTATE_CLIP` dword 1 bits 17:16
  (0 both, 1 none, 2 front, 3 back). Counter-clockwise front faces: SF dword 1
  bit 0, CLIP dword 1 bit 20.
- `3DSTATE_INDEX_BUFFER` `0x780A5001 | format << 8` (1 16-bit, 2 32-bit), first and
  last byte. `3DPRIMITIVE` dword 1 bit 8 reads vertices through it; dword 6 is
  added to each index.
- A per-instance vertex buffer has bit 20 of its first dword set and the step rate
  in its fourth.
- A vertex element can store the vertex number (component control 5) or the
  instance number (6). Both count from 0: the first vertex, base vertex and
  first instance are not included, so shaders that need them must be given them.
  We read them from a buffer of pitch 0.
- In one element, components copied from the buffer must come before generated
  ones: a copy after a vertex number reads as 0.

## The data port header in graphics threads

Buffer reads build their message header from the thread's r0. Dword 7 of that
header masks channels. Compute threads arrive with it set; vertex and pixel
threads do not, so some pixels of a triangle read zeros. Set it to 0xFFFF.
