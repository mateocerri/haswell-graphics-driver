#version 450
// a different colour into each render target, from where the pixel is; with
// CUT, the left half is thrown away
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 a;
layout(location = 1) out vec4 b;
#ifndef TWO
layout(location = 2) out vec4 c;
layout(location = 3) out vec4 d;
#endif

void main() {
#ifdef CUT
    if (uv.x < 0.5)
        discard;
#endif
    a = vec4(uv, 0.25, 1.0);
    b = vec4(uv.yx, 0.5, 2.0);
#ifndef TWO
    c = vec4(1.0 - uv.x, 1.0 - uv.y, 0.75, 3.0);
    d = vec4(uv.x * uv.y, uv.x + uv.y, 1.0, 4.0);
#endif
}
