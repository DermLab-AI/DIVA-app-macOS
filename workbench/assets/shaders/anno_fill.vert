#version 440
// An annotation layer's fill: triangles in slide pixels, each vertex with its (premultiplied) color.
layout(location = 0) in vec2 pos;             // slide pixels
layout(location = 1) in vec4 color;           // premultiplied rgba
layout(location = 0) out vec4 v_color;
layout(std140, binding = 0) uniform buf {
    vec4 view;        // clip units per slide pixel (x, y), clip offset (x, y)
    vec4 px;          // clip units per device pixel (x, y), outline half-width (device px), unused
};
void main()
{
    v_color = color;
    gl_Position = vec4(pos * view.xy + view.zw, 0.0, 1.0);
}
