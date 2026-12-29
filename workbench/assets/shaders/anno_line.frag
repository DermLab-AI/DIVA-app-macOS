#version 440
// Smooth edges: full color along the middle, fading out over the last device pixel.
layout(location = 0) in vec4 v_color;
layout(location = 1) in float v_side;
layout(location = 0) out vec4 fragColor;
layout(std140, binding = 0) uniform buf {
    vec4 view;
    vec4 px;
};
void main()
{
    float a = clamp(px.z - abs(v_side), 0.0, 1.0) * v_color.a;
    fragColor = vec4(v_color.rgb * a, a);
}
