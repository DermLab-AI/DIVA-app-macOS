#version 440
// A disc with a dark rim, premultiplied alpha; outside the disc nothing is drawn. As a ring (v_ring), the
// inside is left clear.
layout(location = 0) in vec2 v_corner;
layout(location = 1) in vec4 v_color;
layout(location = 2) in float v_ring;      // 1: only the rim (no shading inside)
layout(location = 0) out vec4 fragColor;
void main()
{
    float r = length(v_corner);
    if (r > 1.0 || v_color.a <= 0.0 || (v_ring > 0.5 && r < 0.45))
        discard;
    float rim = smoothstep(0.62, 0.78, r);
    vec3 rgb = mix(v_color.rgb, vec3(0.0), rim * 0.65);
    float a = v_color.a * (1.0 - smoothstep(0.9, 1.0, r));
    fragColor = vec4(rgb * a, a);
}
