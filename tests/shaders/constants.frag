#version 450
layout(location = 0) in vec4 value;
layout(location = 0) out vec4 color;
#ifdef PUSH
layout(push_constant) uniform Push { vec4 pushed; };
#endif

void main() {
#ifdef PUSH
    // pushed to both shaders
    color = value + pushed;
#else
    color = value;
#endif
}
