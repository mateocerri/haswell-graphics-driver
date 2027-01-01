#version 450
// throws pixels away from a condition, from nested ones, and from inside a loop
// and a function; vulkan_features.rs does the same on the CPU
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;

void drop_high(int cell) {
    if (uv.y > 0.75 && cell % 4 == 1)
        discard;
}

void main() {
    int cell = int(uv.x * 8.0);
    if (cell % 2 == 0) {
        if (uv.y < 0.5)
            discard;
    }
    drop_high(cell);
    for (int i = 0; i < cell; i++) {
        if (i == 5 && uv.y > 0.25)
            discard;
    }
    color = vec4(uv, 0.0, 1.0);
}
