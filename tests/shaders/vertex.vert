#version 450
layout(location = 0) in vec4 position;
layout(location = 1) in vec4 color;
layout(location = 2) in vec2 uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) out vec2 v_uv;

void main() {
    // mirrored, shrunk and moved, so that nothing passes through unchanged
    gl_Position = vec4(-0.5 * position.x, 0.75 * position.y + 0.1, position.z, position.w);
    // the two vertices of a thread take different paths and numbers of turns
    float turns = 0.0;
    for (int i = 0; i < int(position.x * 2.0 + 3.0); i++)
        turns += 0.125;
    vec4 c = color;
    if (position.y > 0.0)
        c = color.grba * 0.75;
    v_color = vec4(c.rgb, c.a * turns);
    v_uv = uv.yx * vec2(1.25, 0.75);
}
