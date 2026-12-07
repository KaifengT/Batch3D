#version 410 core
in vec3 ws, ns;
in vec3 viewPosition;
in vec4 tint;
in vec2 texcoord;
layout(location=0) out vec4 outColor;
layout(location=1) out vec4 accum;
layout(location=2) out vec4 reveal;
uniform vec4 base;
uniform vec3 eye, emission, pickColor;
uniform int primitive, passId, mode, alphaMode, flatShade;
uniform bool hasBase,hasMr,hasEmission,hasNormal,hasAO;
uniform float cutoff, metallic, roughness, glossiness, strength;
uniform sampler2D baseMap, mrMap, emitMap, normalMap, aoMap;
uniform sampler2D screenAO;
uniform int aoMode;
const float PI = 3.14159265;

vec3 meshNormal(vec3 position) {
    // Screen derivatives face the viewer. Recover the authored winding
    // so the tangent frame can be built before shading the visible side.
    vec3 face = cross(dFdx(position), dFdy(position));
    if (!gl_FrontFacing) face = -face;
    if (flatShade == 1 || dot(ns, ns) < 1e-10) {
        return face;
    }
    // Imported normals can disagree with winding or a reflected transform.
    return dot(ns, face) < 0.0 ? -ns : ns;
}

void main() {
    vec2 uv=vec2(texcoord.x,1.-texcoord.y);
    vec4 c=tint*base;
    vec4 texel=hasBase?texture(baseMap,uv):vec4(1.);
    c.a *= texel.a;
    if (passId == 4) {
        // The original geometry pass orients the sample hemisphere using the
        // interpolated mesh normal. Only flat shading asks for a face normal.
        vec3 n = meshNormal(viewPosition);
        if (!gl_FrontFacing) n = -n;
        outColor = dot(n, n) > 0.0 ? vec4(normalize(n), viewPosition.z) : vec4(0.0);
    }
    if ((alphaMode==1 && c.a<cutoff) || c.a<0.003) discard;
    if (passId == 4) return;
    if (alphaMode==1) c.a=1.;
    if (passId==2) {outColor=vec4(pickColor,1.); return;}
    if (passId==3) {return;}
    if (passId==5) {outColor=vec4(-viewPosition.z, 0., 0., 1.); return;}
    if (mode==3) c.rgb*=texel.rgb;
    if (primitive==0) {
        float ambientVisibility = aoMode == 0 ? 1.0 : texelFetch(screenAO, ivec2(gl_FragCoord.xy), 0).r;
        vec3 n = normalize(meshNormal(ws));
        if(hasNormal && mode==3) {
            // Reconstruct tangent basis for meshes without authored tangents.
            vec3 dp1=dFdx(ws),dp2=dFdy(ws);
            vec2 st1=dFdx(texcoord), st2=dFdy(texcoord);
            float det=st1.x*st2.y-st1.y*st2.x;
            if(abs(det)>1.e-10){
                vec3 t=(dp1*st2.y-dp2*st1.y)/det;
                t=normalize(t-n*dot(t,n));
                vec3 b=normalize(cross(n,t))*sign(det);
                n=normalize(mat3(t,b,n)*(texture(normalMap,uv).xyz*2.-1.));
            }
        }
        if (!gl_FrontFacing) n = -n;
        if (mode==2) c.rgb=n;
        if (mode==1 || mode==3) {
            vec3 view=normalize(eye-ws);
            vec3 mr=hasMr?texture(mrMap,uv).rgb:vec3(1.);
            // Preserve the legacy raster shader's light rig, ambient term and
            // Cook-Torrance response. RT studio lights are independently configured.
            float metal=clamp(hasMr?mr.r:metallic,.001,.999);
            float r=clamp(hasMr?mr.g:roughness,.001,1.);
            float gloss=clamp(glossiness,0.,1.);
            vec3 sum=c.rgb*.7*(hasAO?texture(aoMap,uv).r:1.)*ambientVisibility;
            const vec3 positions[3]=vec3[](vec3(0.,11000.,11000.),vec3(-10000.,-12000.,-12000.),vec3(10000.,-9000.,13000.));
            const vec3 colors[3]=vec3[](vec3(.3),vec3(.3,.4,.4),vec3(.4,.4,.3));
            for(int i=0;i<3;++i){
                vec3 l=normalize(positions[i]-ws), h=normalize(l+view);
                float nl=max(dot(n,l),0.),nv=max(dot(n,view),0.),nh=max(dot(n,h),0.);
                float a=r*r, a2=a*a, d=nh*nh*(a2-1.)+1.;
                float distribution=a2/max(PI*d*d,1.e-16), k=(r+1.)*(r+1.)/8.;
                float g=nl/(nl*(1.-k)+k) * nv/(nv*(1.-k)+k);
                float grazing=pow(clamp(1.-dot(h,view),0.,1.),5.);
                vec3 dielectric=vec3(mix(.04,1.,grazing));
                vec3 conductor=mix(c.rgb,vec3(1.),grazing);
                vec3 fresnel=mix(dielectric,conductor,metal);
                vec3 diffuse=(1.-fresnel)*(1.-metal)*c.rgb/PI;
                vec3 specular=distribution*g*mix(dielectric*gloss,conductor,metal)/(4.*nl*nv+.0001);
                sum+=(diffuse+specular)*colors[i]*nl/.36;
            }
            c.rgb=sum + emission*strength*(hasEmission?texture(emitMap,uv).rgb:vec3(1.));
        }
        if (aoMode == 2) c.rgb = vec3(ambientVisibility);
    }
    if (passId==1) {
        float weight=c.a*max(.1,3000.*pow(1.-gl_FragCoord.z,2.));
        accum=vec4(c.rgb*c.a,c.a)*weight; reveal=vec4(c.a);
    } else { outColor=vec4(c.rgb*c.a,c.a); }
}
