#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 result;

layout(set = 0, binding = 0) uniform sampler2D first;
layout(set = 1, binding = 3) uniform sampler2D second;
// never sampled, so never written: it must not be asked for
layout(set = 0, binding = 1) uniform sampler2D unused;

// BIAS, if defined, is added to the level of detail
#ifdef BIAS
#define SAMPLE(s, at) texture(s, at, BIAS)
#else
#define SAMPLE(s, at) texture(s, at)
#endif

void main() {
    result = SAMPLE(first, uv) * 0.5 + SAMPLE(second, uv.yx) * 0.5;
}
