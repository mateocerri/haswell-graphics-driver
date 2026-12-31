#version 450
layout(location = 0) in vec2 position;
layout(location = 1) in vec3 color;
// one of each per instance
layout(location = 2) in vec3 place;
layout(location = 3) in vec4 tint;
layout(location = 0) out vec4 v_color;

void main() {
    gl_Position = vec4(position + place.xy, place.z, 1.0);
    v_color = vec4(color, 1.0) * tint;
}
