#version 450
// a triangle over the whole target at one depth, and where each pixel is in it
#ifndef DEPTH
#define DEPTH 0.5
#endif
layout(location = 0) out vec2 uv;

void main() {
#ifdef HALF
    // only what is above a diagonal which leaves some 2x2 blocks with just their
    // top left pixel inside (at 64 pixels a side)
    float far = 63.5 / 32.0;
#else
    float far = 4.0;
#endif
    vec2 corner = vec2(float(gl_VertexIndex == 1) * far - 1.0, float(gl_VertexIndex == 2) * far - 1.0);
#ifdef BACK
    // the other way round: a back face
    corner = corner.yx;
#endif
    gl_Position = vec4(corner, DEPTH, 1.0);
    uv = corner * 0.5 + 0.5;
}
