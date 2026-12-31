# What Vulkan 1.0 still misses

From a search of the driver's refusals and limits, not from the conformance
suite, and not every line has been checked. Roughly in the order programs would
hit them.

1. Presenting copies every frame through GDI on the CPU; no flip or blit by the
   GPU yet. Only B8G8R8A8 swapchains.
2. With several descriptor sets, binding numbers above 15. Shaders are compiled
   again for every new dynamic offset, which is slow with many of them.
3. Descriptor arrays; separate sampled images and samplers, storage images,
   dynamic buffers; immutable samplers.
4. Images: array layers, multisampling, 1D, 3D and cube; views in another
   format; drawing into a level other than the first.
5. Most of the other mandatory formats; D16 and depth with stencil.
6. Limits under the minimum: colour attachments, viewports, vertex attributes
   (6, must be 16), stage interface components.
7. Pipelines: lines and points, polygon modes, depth bias and clamp, stencil,
   logic ops, dual source blending.
8. Shaders: integer values between stages, 8/16/64-bit types where required.
9. Vertex attribute formats other than 32-bit floats and `R8G8B8A8_UNORM`.
10. Query pools (occlusion, timestamps) and buffer views.

Sascha Willems' `texture`, `descriptorsets` and `pipelines` examples did not start
when first tried; mip levels, which the first two asked for, are in now.

Some commands also ignore what they cannot do: a first viewport, scissor or set
other than 0, and the line width, depth bias, depth bounds and stencil setters.
