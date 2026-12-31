# What Vulkan 1.0 still misses

From a search of the driver's refusals and limits, not from the conformance
suite, and not every line has been checked. Roughly in the order programs would
hit them.

1. Window surfaces and `VK_KHR_swapchain`: nothing can present.
2. With several descriptor sets, binding numbers above 15; dynamic offsets.
3. Descriptor arrays; separate sampled images and samplers, storage images,
   dynamic buffers; immutable samplers.
4. Images: mip levels, array layers, multisampling, 1D, 3D and cube; views in
   another format.
5. Mandatory formats (8 and 16 bit, D16, depth with stencil) and
   `vkGetPhysicalDeviceImageFormatProperties`.
6. Limits under the minimum: colour attachments, viewports, vertex attributes
   (6, must be 16), stage interface components, sampler allocations.
7. Pipelines: lines and points, polygon modes, depth bias and clamp, stencil,
   logic ops, most blend factors.
8. Shaders: flat inputs, descriptor sets other than 0, 8/16/64-bit types where
   required.
9. Vertex attribute formats other than 32-bit floats and `R8G8B8A8_UNORM`.
10. Query pools (occlusion, timestamps) and buffer views.

Some commands also ignore what they cannot do: a first viewport, scissor or set
other than 0, and the line width, depth bias, depth bounds and stencil setters.
