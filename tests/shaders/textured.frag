#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 result;

layout(set = 0, binding = 0) uniform sampler2D first;
layout(set = 0, binding = 3) uniform sampler2D second;

void main() {
    result = texture(first, uv) * 0.5 + texture(second, uv.yx) * 0.5;
}
