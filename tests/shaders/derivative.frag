#version 450
// derivatives of functions that differ from pixel to pixel; vulkan_features.rs
// takes the same differences on the CPU
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

void main() {
    // pixel numbers, then something curved in them
    vec2 p = floor(uv * 64.0);
    float f = p.x * p.x + 3.0 * p.y * p.y + p.x * p.y;
    color = vec4(dFdx(f), dFdy(f), fwidth(f), dFdx(p.y) + dFdy(p.x));
}
