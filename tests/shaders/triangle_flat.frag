#version 450
layout(location = 0) flat in vec4 color;
layout(location = 0) out vec4 result;

layout(push_constant) uniform Push { vec4 gain; vec2 move; } pc;
layout(set = 0, binding = 0) uniform Place { vec2 move; vec4 gain; } u;

void main() {
    result = color * pc.gain * u.gain;
}
