#version 410 core
in vec2 TexCoord;
out vec4 frag;
uniform sampler2D opaqueTex, accumTex, revealTex, selectionTex;
uniform bool showSelection;
uniform vec4 cameraRect;
uniform float cameraBorder;

bool selectionEdge() {
    if (texture(selectionTex, TexCoord).r > 0.5) return false;
    const ivec2 offsets[12] = ivec2[](
        ivec2(-1, 0), ivec2(1, 0), ivec2(0, -1), ivec2(0, 1),
        ivec2(-1, -1), ivec2(-1, 1), ivec2(1, -1), ivec2(1, 1),
        ivec2(-2, 0), ivec2(2, 0), ivec2(0, -2), ivec2(0, 2)
    );
    ivec2 extent = textureSize(selectionTex, 0);
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    for (int i = 0; i < 12; ++i) {
        ivec2 neighbor = clamp(pixel + offsets[i], ivec2(0), extent - 1);
        if (texelFetch(selectionTex, neighbor, 0).r > 0.5) return true;
    }
    return false;
}

void main(){
    vec4 c=texture(opaqueTex,TexCoord), a=texture(accumTex,TexCoord);
    float r=clamp(texture(revealTex,TexCoord).r,0.,1.);
    vec3 premultiplied=c.rgb*r+a.rgb/max(a.a,1.e-6)*(1.-r);
    float alpha=c.a*r+1.-r;
    if (showSelection && selectionEdge()) {
        premultiplied = vec3(1.0, 0.62, 0.11);
        alpha = 1.0;
    }
    vec2 pixel = gl_FragCoord.xy;
    if (cameraBorder > 0. && (any(lessThan(pixel, cameraRect.xy)) || any(greaterThanEqual(pixel, cameraRect.zw)))) {
        vec2 edge = max(cameraRect.xy - pixel, pixel - cameraRect.zw);
        if (max(edge.x, edge.y) <= cameraBorder) {
            frag = vec4(0.18, 0.42, 0.90, 1.);
            return;
        }
        // The camera mask is a 70% opaque black overlay.
        premultiplied *= 0.3;
        alpha = 0.7 + 0.3 * alpha;
    }
    // GPUI RenderImage and PNG both accept straight-alpha pixels.
    frag=vec4(alpha>0.?premultiplied/alpha:vec3(0.),alpha);
}
