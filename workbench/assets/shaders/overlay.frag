#version 440
// A picture with its own (premultiplied) transparency, at the layer's opacity: the zoomed-out cell picture.
layout(location = 0) in vec2 v_uv;
layout(location = 1) in float v_alpha;
layout(location = 0) out vec4 fragColor;
layout(binding = 1) uniform sampler2D tex;
void main()
{
    fragColor = texture(tex, v_uv) * v_alpha;
}
