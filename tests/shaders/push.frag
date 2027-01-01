#version 450
// a colour pushed by the command buffer
layout(location = 0) out vec4 color;
layout(push_constant) uniform Push { vec4 value; };

void main() {
    color = value;
}
