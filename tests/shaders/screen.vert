#version 450
// a triangle given in clip space, and where each pixel is in the target
layout(location = 0) in vec2 position;
layout(location = 0) out vec2 uv;

void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    uv = position * 0.5 + 0.5;
}
