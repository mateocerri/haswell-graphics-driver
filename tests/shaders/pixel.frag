#version 450
// Location 0 is the position the test's vertex shader passes on; unused here.
layout(location = 1) in vec4 color;
layout(location = 2) in vec2 uv;
layout(location = 0) out vec4 result;

float wave(float x) { return 0.5 + 0.5 * sin(x * 6.0); }

void main() {
    vec4 c = color;
    float sum = 0.0;
    for (int i = 0; i < int(uv.x * 3.0) + 1; i++) sum += 0.2;
    if (uv.y > 0.5)
        c.rgb = c.bgr * wave(uv.x);
    else
        c.a = sum;
    vec3 shade = c.rgb * (0.5 + 0.5 * fract(uv.y * 2.0));
    result = vec4(shade, c.a) * inversesqrt(1.0 + dot(uv, uv));
}
