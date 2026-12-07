#version 410 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec4 color;
layout(location=3) in vec2 uv;
layout(location=4) in vec3 lineStart;
layout(location=5) in vec3 lineEnd;
layout(location=6) in vec4 startColor;
layout(location=7) in vec4 endColor;
uniform mat4 model, vp, view;
uniform float pointSize, arrowSize;
uniform int primitive, passId, arrowRelative;
uniform vec2 viewport;
uniform vec3 eye;
out vec3 ws, ns;
out vec3 viewPosition;
out vec4 tint;
out vec2 texcoord;
void main() {
    if(primitive==1){
        vec4 start=model*vec4(lineStart,1.), finish=model*vec4(lineEnd,1.);
        vec4 a=vp*start, b=vp*finish;
        int segment=gl_VertexID/6, vertex=gl_VertexID%6;
        if (segment != 0) {
            vec3 direction=finish.xyz-start.xyz;
            float lengthWorld=length(direction);
            if (lengthWorld < 1e-8) {gl_Position=vec4(2.,2.,2.,1.); return;}
            vec3 forward=direction/lengthWorld;
            vec3 viewDirection=eye-finish.xyz;
            vec3 across=cross(forward,viewDirection);
            if (length(across) < 1e-8) {
                vec3 up=abs(forward.z)<0.99?vec3(0,0,1):vec3(0,1,0);
                across=cross(forward,up);
            }
            float height=arrowSize*(arrowRelative==1?lengthWorld:1.);
            vec3 offset=height*(-forward + (segment==1?0.5:-0.5)*normalize(across));
            start=vec4(finish.xyz+offset,1.);
            a=vp*start;
        }
        float da=a.w+a.z, db=b.w+b.z;
        if(da<0. && db<0.){gl_Position=vec4(2.,2.,2.,1.);return;}
        float ta=da<0.?da/(da-db):0., tb=db<0.?da/(da-db):1.;
        vec4 ca=mix(a,b,ta), cb=mix(a,b,tb);
        vec2 delta=(cb.xy/cb.w-ca.xy/ca.w)*viewport;
        vec2 perp=vec2(-delta.y,delta.x)/max(length(delta),1.e-6);
        bool end=vertex==2 || vertex==3 || vertex==5;
        float side=(vertex==1 || vertex==4 || vertex==5)?1.:-1.;
        gl_Position=end?cb:ca;
        gl_Position.xy+=gl_Position.w*side*pointSize*perp/viewport;
        if (passId==5) viewPosition=(view*mix(start,finish,end?tb:ta)).xyz;
        tint=segment==0?mix(startColor,endColor,end?tb:ta):endColor;
        ws=vec3(0.);ns=vec3(0.);texcoord=vec2(0.);return;
    }
    vec4 p = model * vec4(position,1.);
    ws = p.xyz;
    if (passId == 5) viewPosition = (view * p).xyz;
    if (passId == 4) {
        mat4 modelView = view * model;
        viewPosition = (modelView * vec4(position, 1.)).xyz;
        ns = transpose(inverse(mat3(modelView))) * normal;
    } else {
        ns = transpose(inverse(mat3(model))) * normal;
    }
    tint = color; texcoord = uv;
    gl_Position = vp * p; gl_PointSize = pointSize;
}
