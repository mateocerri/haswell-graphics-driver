#version 450
layout(location = 0) in vec2 position;
layout(location = 1) in vec3 color;
// one of each per instance
layout(location = 2) in vec3 place;
layout(location = 3) in vec4 tint;
layout(location = 0) out vec4 v_color;

layout(push_constant) uniform Push { vec4 gain; vec2 move; } pc;
layout(set = 0, binding = 0) uniform Place { vec2 move; vec4 gain; } u;

void main() {
    gl_Position = vec4(position + place.xy + pc.move + u.move, place.z, 1.0);
    vec4 c = vec4(color, 1.0) * tint;
    // the numbers count from the draw's first vertex and instance, not from 0
    c.b += float(gl_VertexIndex) / 32.0;
    c.g *= 1.0 - float(gl_InstanceIndex) / 8.0;
    v_color = c;
}
