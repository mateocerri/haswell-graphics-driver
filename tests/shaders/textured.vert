#version 450
// one triangle that covers the target; uv runs from -0.25 to 1.25 across it
layout(location = 0) out vec2 uv;

void main() {
    vec2 at = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 4.0;
    gl_Position = vec4(at - 1.0, 0.0, 1.0);
    uv = at * 0.75 - 0.25;
}
