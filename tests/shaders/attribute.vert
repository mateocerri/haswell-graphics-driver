#version 450
// one attribute of KIND at the last location, handed on as floats
#ifndef KIND
#define KIND vec4
#endif
layout(location = 15) in KIND value;
layout(location = 0) out vec4 v;

void main() {
    // a triangle over the whole target, from the vertex's number
    vec2 corner = vec2(float(gl_VertexIndex == 1) * 4.0 - 1.0, float(gl_VertexIndex == 2) * 4.0 - 1.0);
    gl_Position = vec4(corner, 0.0, 1.0);
    v = vec4(value);
}
