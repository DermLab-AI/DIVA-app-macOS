#version 440
// One cell as a small square around its center (drawn once per cell: instancing). The square's corner
// comes from the shared quad, the center, class and probability from the cell's own row.
layout(location = 0) in vec2 corner;          // -1..1, the quad shared by every cell
layout(location = 1) in vec2 pos;             // the cell's center, slide pixels
layout(location = 2) in vec2 attr;            // class, probability (0..1)
layout(location = 0) out vec2 v_corner;
layout(location = 1) out vec4 v_color;
layout(location = 2) out float v_ring;     // 1: a ring (no shading inside), 0: a disc
layout(std140, binding = 0) uniform buf {
    vec4 view;        // clip units per slide pixel (x, y), clip offset (x, y)
    vec4 params;      // dot radius in clip units (x, y), detection threshold, ring (> 0.5: no shading inside)
    vec4 colors[256];  // 254 classes, a spare, unassigned: rgb, alpha (0 hides)
};
void main()
{
    int c = int(attr.x + 0.5);
    vec4 col = colors[clamp(c, 0, 255)];
    if (attr.y < params.z)
        col.a = 0.0;                               // below the detection threshold: not drawn
    v_corner = corner;
    v_color = col;
    v_ring = params.w > 0.5 ? 1.0 : 0.0;
    gl_Position = vec4(pos * view.xy + view.zw + corner * params.xy, 0.0, 1.0);
}
