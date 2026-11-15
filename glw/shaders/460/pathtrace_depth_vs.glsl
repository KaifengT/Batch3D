layout(location=0) in vec4 a_Position;
layout(location=4) in float a_SourceAlpha;
layout(location=3) in vec2 a_Texcoord;
uniform mat4 u_mvpMatrix;
out float v_Alpha;
out vec2 v_Texcoord;
void main() {
    gl_Position = u_mvpMatrix * a_Position;
    v_Alpha = a_SourceAlpha;
    v_Texcoord = a_Texcoord;
}
