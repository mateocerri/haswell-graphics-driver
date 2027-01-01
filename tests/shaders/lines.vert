#version 450
// points given in pixels of a 64 by 64 target: two lines by pairs, a strip of
// two, and a triangle
const vec2 points[10] = vec2[](
    vec2(5.5, 10.5), vec2(40.5, 10.5), vec2(8.5, 20.5), vec2(30.5, 42.5),
    vec2(50.5, 5.5), vec2(50.5, 40.5), vec2(60.5, 50.5),
    vec2(4.5, 48.5), vec2(44.5, 48.5), vec2(4.5, 62.5));

void main() {
    gl_Position = vec4(points[gl_VertexIndex] / 32.0 - 1.0, 0.0, 1.0);
}
