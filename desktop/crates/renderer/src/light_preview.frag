#version 410 core
in vec4 tint;
out vec4 frag;
uniform vec4 cameraRect;
uniform float cameraBorder;
void main() {
    frag = tint;
    vec2 pixel = gl_FragCoord.xy;
    if (cameraBorder > 0. && (any(lessThan(pixel, cameraRect.xy)) || any(greaterThanEqual(pixel, cameraRect.zw)))) {
        vec2 edge = max(cameraRect.xy - pixel, pixel - cameraRect.zw);
        if (max(edge.x, edge.y) <= cameraBorder) discard;
        frag.rgb *= 0.3;
    }
}
