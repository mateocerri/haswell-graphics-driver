#version 450
// a value made of pushed constants, which the driver puts in registers
layout(location = 0) out vec4 value;
layout(push_constant) uniform Push { vec4 pushed; };

void main() {
#ifdef HALF
    float far = 63.5 / 32.0;
#else
    float far = 4.0;
#endif
    vec2 corner = vec2(float(gl_VertexIndex == 1) * far - 1.0, float(gl_VertexIndex == 2) * far - 1.0);
    gl_Position = vec4(corner, 0.5, 1.0);
    value = pushed.wzyx * 2.0 + pushed;
}
