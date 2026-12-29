#version 440
// One outline segment (drawn once per segment: instancing) as a thin quad of fixed screen width: the
// shared quad's corner says which end (t) and which side (s); the ends reach out by half the width so
// neighboring segments meet without gaps.
layout(location = 0) in vec2 corner;          // t (0 or 1), side (-1 or 1)
layout(location = 1) in vec4 seg;             // x0, y0, x1, y1 (slide pixels)
layout(location = 2) in vec4 color;           // rgba (opaque)
layout(location = 0) out vec4 v_color;
layout(location = 1) out float v_side;        // device px from the center line
layout(std140, binding = 0) uniform buf {
    vec4 view;        // clip units per slide pixel (x, y), clip offset (x, y)
    vec4 px;          // clip units per device pixel (x, y), outline half-width (device px), unused
};
void main()
{
    vec2 a = seg.xy * view.xy + view.zw;
    vec2 b = seg.zw * view.xy + view.zw;
    vec2 d = (b - a) / px.xy;                 // the segment in device pixels
    float len = length(d);
    vec2 dir = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    vec2 n = vec2(-dir.y, dir.x);
    float hw = px.z;
    vec2 off = n * corner.y * hw + dir * (corner.x * 2.0 - 1.0) * hw;
    v_color = color;
    v_side = corner.y * hw;
    gl_Position = vec4(mix(a, b, corner.x) + off * px.xy, 0.0, 1.0);
}
