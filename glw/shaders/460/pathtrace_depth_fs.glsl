in float v_Alpha;
in vec2 v_Texcoord;
uniform sampler2D u_AlbedoTexture;
uniform int u_EnableAlbedoTexture;
uniform int u_AlphaMask;
uniform float u_AlphaCutoff;
uniform float u_BaseAlpha;
void main() {
    if (u_AlphaMask != 0) {
        float alpha = v_Alpha * u_BaseAlpha;
        if (u_EnableAlbedoTexture != 0)
            alpha *= texture(u_AlbedoTexture, v_Texcoord).a;
        if (alpha < u_AlphaCutoff) discard;
    }
}
