#version 450
// one shade, which the test replaces to make as many kernels as it wants
layout(location = 0) out vec4 result;

void main() {
    result = vec4(0.25);
}
