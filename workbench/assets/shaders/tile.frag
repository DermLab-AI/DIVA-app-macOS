#version 440
// Slide pixels, premultiplied by the tile's opacity (blending: one, one minus source alpha).
// Display levels (the Display window), when on (lo.a > 0.5): per channel, (c - black) / (white - black),
// clamped to 0..1, to the power gamma. Display only: the tiles themselves are never changed.
layout(location = 0) in vec2 v_uv;
layout(location = 1) in float v_alpha;
layout(location = 0) out vec4 fragColor;
layout(std140, binding = 0) uniform levels {
    vec4 lo;        // black per channel (0..1); a: on
    vec4 scale;     // 1 / (white - black)
    vec4 gam;       // gamma
};
layout(binding = 1) uniform sampler2D tex;
void main()
{
    vec3 c = texture(tex, v_uv).rgb;
    if (lo.a > 0.5)
        c = pow(clamp((c - lo.rgb) * scale.rgb, 0.0, 1.0), gam.rgb);
    fragColor = vec4(c * v_alpha, v_alpha);
}
