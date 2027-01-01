#version 450
// a triangle over the whole target at one depth, and where each pixel is in it
#ifndef DEPTH
#define DEPTH 0.5
#endif
layout(location = 0) out vec2 uv;

void main() {
    vec2 corner = vec2(float(gl_VertexIndex == 1) * 4.0 - 1.0, float(gl_VertexIndex == 2) * 4.0 - 1.0);
    gl_Position = vec4(corner, DEPTH, 1.0);
    uv = corner * 0.5 + 0.5;
}
