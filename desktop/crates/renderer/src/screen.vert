#version 410 core
out vec2 TexCoord;
void main() {
    TexCoord=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(TexCoord*2.-1.,0.,1.);
}
