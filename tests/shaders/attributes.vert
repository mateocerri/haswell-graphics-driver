#version 450
// every attribute there is, each weighted by its location
layout(location = 0) in vec4 a0;
layout(location = 1) in vec4 a1;
layout(location = 2) in vec4 a2;
layout(location = 3) in vec4 a3;
layout(location = 4) in vec4 a4;
layout(location = 5) in vec4 a5;
layout(location = 6) in vec4 a6;
layout(location = 7) in vec4 a7;
layout(location = 8) in vec4 a8;
layout(location = 9) in vec4 a9;
layout(location = 10) in vec4 a10;
layout(location = 11) in vec4 a11;
layout(location = 12) in vec4 a12;
layout(location = 13) in vec4 a13;
layout(location = 14) in vec4 a14;
layout(location = 15) in vec4 a15;
layout(location = 0) out vec4 v;

void main() {
    vec2 corner = vec2(float(gl_VertexIndex == 1) * 4.0 - 1.0, float(gl_VertexIndex == 2) * 4.0 - 1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
    v = a0 + a1 * 2.0 + a2 * 3.0 + a3 * 4.0 + a4 * 5.0 + a5 * 6.0
        + a6 * 7.0 + a7 * 8.0 + a8 * 9.0 + a9 * 10.0 + a10 * 11.0
        + a11 * 12.0 + a12 * 13.0 + a13 * 14.0 + a14 * 15.0 + a15 * 16.0
       ;
}
