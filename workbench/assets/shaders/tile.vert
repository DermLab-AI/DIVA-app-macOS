#version 440
// One slide tile (or the thumbnail) as a quad: position in clip space, texture coordinate, opacity.
layout(location = 0) in vec2 pos;
layout(location = 1) in vec2 uv;
layout(location = 2) in float alpha;
layout(location = 0) out vec2 v_uv;
layout(location = 1) out float v_alpha;
void main()
{
    v_uv = uv;
    v_alpha = alpha;
    gl_Position = vec4(pos, 0.0, 1.0);
}
