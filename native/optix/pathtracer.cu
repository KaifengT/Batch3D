// Copyright (c) Batch3D contributors. OptiX hardware traversal, iterative path integration.
#include <optix_device.h>
#include <cuda_runtime.h>
#include "shared.h"

extern "C" { __constant__ LaunchParams params; }
static constexpr float PI = 3.14159265358979323846f;
static __forceinline__ __device__ float3 v3(float x) { return make_float3(x,x,x); }
static __forceinline__ __device__ float3 xyz(float4 a) { return make_float3(a.x,a.y,a.z); }
static __forceinline__ __device__ float3 operator+(float3 a,float3 b){return make_float3(a.x+b.x,a.y+b.y,a.z+b.z);}
static __forceinline__ __device__ float3 operator-(float3 a,float3 b){return make_float3(a.x-b.x,a.y-b.y,a.z-b.z);}
static __forceinline__ __device__ float3 operator-(float3 a){return make_float3(-a.x,-a.y,-a.z);}
static __forceinline__ __device__ float3 operator*(float3 a,float3 b){return make_float3(a.x*b.x,a.y*b.y,a.z*b.z);}
static __forceinline__ __device__ float3 operator*(float3 a,float b){return make_float3(a.x*b,a.y*b,a.z*b);}
static __forceinline__ __device__ float3 operator/(float3 a,float b){return a*(1.f/b);}
static __forceinline__ __device__ float3& operator+=(float3& a,float3 b){a=a+b;return a;}
static __forceinline__ __device__ float3& operator*=(float3& a,float3 b){a=a*b;return a;}
static __forceinline__ __device__ float dot3(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
static __forceinline__ __device__ float3 cross3(float3 a,float3 b){return make_float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
static __forceinline__ __device__ float3 normalize3(float3 a){return a*rsqrtf(fmaxf(dot3(a,a),1.e-24f));}
static __forceinline__ __device__ float clamp1(float x){return fminf(1.f,fmaxf(0.f,x));}
static __forceinline__ __device__ float3 mix3(float3 a,float3 b,float t){return a*(1-t)+b*t;}
static __forceinline__ __device__ float max3(float3 a){return fmaxf(a.x,fmaxf(a.y,a.z));}
static __forceinline__ __device__ float3 reflect3(float3 i,float3 n){return i-n*(2.f*dot3(i,n));}
static __forceinline__ __device__ float randf(unsigned int& state){state=1664525u*state+1013904223u;return float(state>>8)*0x1p-24f;}
static __forceinline__ __device__ unsigned int hash32(unsigned int x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
static __forceinline__ __device__ float srgb(float x){return x<=0.04045f?x/12.92f:powf((x+0.055f)/1.055f,2.4f);}
static __forceinline__ __device__ float4 texel(Texture t,int x,int y,bool decode){
    x=(x%t.width+t.width)%t.width;y=(y%t.height+t.height)%t.height;
    uchar4 c=t.pixels[y*t.width+x];
    float4 r=make_float4(c.x/255.f,c.y/255.f,c.z/255.f,c.w/255.f);
    if(decode){r.x=srgb(r.x);r.y=srgb(r.y);r.z=srgb(r.z);}return r;
}
static __forceinline__ __device__ float4 texture(Texture t,float2 uv,bool decode){
    if(!t.pixels)return make_float4(1,1,1,1);
    // Mesh has already converted UV.v; match the raster GL texture row addressing exactly.
    // PIL/NumPy rows are uploaded unchanged to both backends: do not flip UV.v again.
    float x=uv.x*t.width-.5f,y=uv.y*t.height-.5f;
    int ix=int(floorf(x)),iy=int(floorf(y));float fx=x-ix,fy=y-iy;
    float4 a=texel(t,ix,iy,decode),b=texel(t,ix+1,iy,decode),c=texel(t,ix,iy+1,decode),d=texel(t,ix+1,iy+1,decode);
    return make_float4((a.x*(1-fx)+b.x*fx)*(1-fy)+(c.x*(1-fx)+d.x*fx)*fy,
        (a.y*(1-fx)+b.y*fx)*(1-fy)+(c.y*(1-fx)+d.y*fx)*fy,
        (a.z*(1-fx)+b.z*fx)*(1-fy)+(c.z*(1-fx)+d.z*fx)*fy,
        (a.w*(1-fx)+b.w*fx)*(1-fy)+(c.w*(1-fx)+d.w*fx)*fy);
}
struct Surface { float3 position, normal, geometric, base, emission; float alpha, roughness, glossiness, metallic, transmission, ior; unsigned int emitter_index; bool entering; };
struct Payload { unsigned int seed; int hit, shadow; Surface surface; float3 visibility; };
static __forceinline__ __device__ Payload* payload(){
    unsigned long long address=(static_cast<unsigned long long>(optixGetPayload_1())<<32)|optixGetPayload_0();
    return reinterpret_cast<Payload*>(address);
}
static __forceinline__ __device__ void trace(float3 origin,float3 direction,Payload& p,int shadow=0,float maximum=1.e20f){
    unsigned long long address=reinterpret_cast<unsigned long long>(&p);
    p.hit=0;p.shadow=shadow;p.visibility=v3(1.f);
    if(!params.scene)return;
    unsigned int payload0=static_cast<unsigned int>(address),payload1=static_cast<unsigned int>(address>>32);
    optixTrace(params.scene,origin,direction,1.e-5f,maximum,0.f,255,
        shadow?(OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT|OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT):OPTIX_RAY_FLAG_NONE,
        shadow?1:0,2,shadow?1:0,payload0,payload1);
}
static __forceinline__ __device__ float4 baseAtTriangle(const HitData& data,uint3 ids,float2 bc,float2& uv){
    float u=1.f-bc.x-bc.y,v=bc.x,w=bc.y;uv=make_float2(0,0);
    if(data.uv){uv.x=data.uv[ids.x].x*u+data.uv[ids.y].x*v+data.uv[ids.z].x*w;uv.y=data.uv[ids.x].y*u+data.uv[ids.y].y*v+data.uv[ids.z].y*w;}
    float4 c=data.material.base_color;
    if(data.colors){float4 a=data.colors[ids.x],b=data.colors[ids.y],d=data.colors[ids.z];
        if(!data.material.ignore_vertex_rgb){
            c.x*=a.x*u+b.x*v+d.x*w; c.y*=a.y*u+b.y*v+d.y*w; c.z*=a.z*u+b.z*v+d.z*w;
        }
        c.w*=a.w*u+b.w*v+d.w*w;
    }
    if(data.uv&&data.material.base_texture.pixels){
        float4 t=texture(data.material.base_texture,uv,true);
        if(!data.material.ignore_vertex_rgb){c.x*=t.x; c.y*=t.y; c.z*=t.z;}
        c.w*=t.w;
    }
    return c;
}
static __forceinline__ __device__ float4 baseAt(const HitData& data,float2& uv){
    return baseAtTriangle(data,data.indices[optixGetPrimitiveIndex()],optixGetTriangleBarycentrics(),uv);
}
static __forceinline__ __device__ float3 emissionAt(const HitData& data,float2 uv){
    float3 emission=data.material.emission;
    if(data.uv&&data.material.emission_texture.pixels)emission*=xyz(texture(data.material.emission_texture,uv,true));
    return emission;
}
extern "C" __global__ void __anyhit__surface(){
    Payload& p=*payload();const HitData& data=*reinterpret_cast<const HitData*>(optixGetSbtDataPointer());float2 uv;
    float4 c=baseAt(data,uv);const Material& m=data.material;
    if((m.alpha_mode==1&&c.w<m.cutoff)||(m.alpha_mode==2&&randf(p.seed)>clamp1(c.w))){optixIgnoreIntersection();return;}
    if(p.shadow){
        // Straight-through transparent shadows; refractive caustic transport is outside v1.
        float transmission=m.transmission*(1.f-m.metallic);
        if(p.shadow==1&&transmission>0.f){p.visibility*=xyz(c)*transmission;if(max3(p.visibility)>1.e-4f){optixIgnoreIntersection();return;}}
        p.visibility=v3(0);optixTerminateRay();
    }
}
extern "C" __global__ void __closesthit__surface(){
    Payload& p=*payload();const HitData& data=*reinterpret_cast<const HitData*>(optixGetSbtDataPointer());
    uint3 ids=data.indices[optixGetPrimitiveIndex()];float2 bc=optixGetTriangleBarycentrics();
    float3 a=data.vertices[ids.x],b=data.vertices[ids.y],c=data.vertices[ids.z];
    float3 geometric=normalize3(optixTransformNormalFromObjectToWorldSpace(cross3(b-a,c-a)));
    float3 n=geometric;
    if(data.normals&&!params.flat_shading){
        n=normalize3(optixTransformNormalFromObjectToWorldSpace(data.normals[ids.x]*(1-bc.x-bc.y)+data.normals[ids.y]*bc.x+data.normals[ids.z]*bc.y));
        if(dot3(n,geometric)<0)n=-n;
    }
    Surface& s=p.surface;float3 d=optixGetWorldRayDirection();s.entering=dot3(d,geometric)<0;
    if(!s.entering){geometric=-geometric;n=-n;}if(dot3(n,d)>=0)n=geometric;
    s.geometric=geometric;s.normal=n;s.position=optixGetWorldRayOrigin()+d*optixGetRayTmax();
    float2 uv;float4 base=baseAt(data,uv);float4 mr=texture(data.material.mr_texture,uv,false);
    s.base=xyz(base);s.alpha=base.w;s.roughness=fmaxf(.001f,data.material.roughness*mr.y);
    s.glossiness=data.material.glossiness;
    s.metallic=clamp1(data.material.metallic*mr.z);s.transmission=clamp1(data.material.transmission);
    s.ior=fmaxf(1.f,data.material.ior);
    s.emission=(s.entering||data.material.double_sided)?emissionAt(data,uv):v3(0);
    s.emitter_index=data.emitter_offset==~0u?~0u:data.emitter_offset+optixGetPrimitiveIndex();p.hit=1;
}
extern "C" __global__ void __miss__radiance(){}
extern "C" __global__ void __miss__shadow(){}
static __forceinline__ __device__ float3 basis(float3 n,float x,float y,float z){
    float3 tangent=normalize3(cross3(fabsf(n.z)<.999f?make_float3(0,0,1):make_float3(0,1,0),n));
    return tangent*x+cross3(n,tangent)*y+n*z;
}
static __forceinline__ __device__ float3 cosineHemisphere(float3 n,unsigned int& seed){
    float u=randf(seed),phi=2*PI*randf(seed),r=sqrtf(u);return basis(n,r*cosf(phi),r*sinf(phi),sqrtf(1-u));
}
static __forceinline__ __device__ float3 sampleGGX(float3 n,float roughness,unsigned int& seed){
    float a=roughness*roughness,u=randf(seed),phi=2*PI*randf(seed);
    float z=sqrtf((1-u)/(1+(a*a-1)*u)),r=sqrtf(fmaxf(0,1-z*z));return normalize3(basis(n,r*cosf(phi),r*sinf(phi),z));
}
static __forceinline__ __device__ float ggxD(float nh,float a){float d=(nh*a)*(nh*a)+fmaxf(0.f,1.f-nh*nh);return a*a/fmaxf(1.e-30f,PI*d*d);}
static __forceinline__ __device__ float smithG1(float nx,float a){return 2*nx/(nx+sqrtf(a*a+(1-a*a)*nx*nx)+1.e-8f);}
static __forceinline__ __device__ float3 fresnelSchlick(float3 f0,float vh){float f=powf(1-clamp1(vh),5);return f0+(v3(1)-f0)*f;}
static __forceinline__ __device__ float dielectricFresnel(float cosine,float etaI,float etaT){
    if(etaI==etaT)return 0; // An index-matched boundary has no reflection, even at grazing angles.
    cosine=clamp1(cosine);float sineT=etaI/etaT*sqrtf(fmaxf(0,1-cosine*cosine));if(sineT>=1)return 1;
    float cosineT=sqrtf(fmaxf(0,1-sineT*sineT));float rs=(etaI*cosine-etaT*cosineT)/(etaI*cosine+etaT*cosineT);
    float rp=(etaT*cosine-etaI*cosineT)/(etaT*cosine+etaI*cosineT);return .5f*(rs*rs+rp*rp);
}
static __forceinline__ __device__ float3 opaqueBrdf(const Surface& s,float3 v,float3 l){
    float nv=fmaxf(0,dot3(s.normal,v)),nl=fmaxf(0,dot3(s.normal,l));if(nv<=0||nl<=0)return v3(0);
    float3 h=normalize3(v+l);float nh=fmaxf(0,dot3(s.normal,h)),vh=fmaxf(0,dot3(v,h)),a=s.roughness*s.roughness;
    float3 dielectric=fresnelSchlick(v3(.04f),vh);
    float3 metal=fresnelSchlick(s.base,vh);
    float3 f=mix3(dielectric,metal,s.metallic);
    float3 spec=mix3(dielectric*s.glossiness,metal,s.metallic)
        *(ggxD(nh,a)*smithG1(nv,a)*smithG1(nl,a)/(4*nv*nl+1.e-8f));
    return spec+(v3(1)-f)*s.base*((1-s.metallic)/PI);
}
static __forceinline__ __device__ float3 offsetRay(const Surface& s,float3 direction){
    float scale=fmaxf(1.e-5f,2.e-6f*max3(make_float3(fabsf(s.position.x),fabsf(s.position.y),fabsf(s.position.z))));
    return s.position+s.geometric*(dot3(s.geometric,direction)>0?scale:-scale);
}
static __forceinline__ __device__ float opaqueSpecularChance(const Surface& s){
    return s.metallic+.5f*(1-s.metallic)*s.glossiness;
}
static __forceinline__ __device__ float opaquePdf(const Surface& s,float3 v,float3 l){
    float nl=dot3(s.normal,l);if(nl<=0||dot3(s.normal,v)<=0)return 0;
    float3 h=normalize3(v+l);float nh=fmaxf(0,dot3(s.normal,h)),vh=fmaxf(1.e-8f,dot3(v,h));
    float specChance=opaqueSpecularChance(s);
    return specChance*ggxD(nh,s.roughness*s.roughness)*nh/(4*vh)+(1-specChance)*nl/PI;
}
static __forceinline__ __device__ float3 sampleOpaque(const Surface& s,float3 v,unsigned int& seed){
    if(randf(seed)<opaqueSpecularChance(s))return reflect3(-v,sampleGGX(s.normal,s.roughness,seed));
    return cosineHemisphere(s.normal,seed);
}
static __forceinline__ __device__ float3 reflectedBrdf(const Surface& s,float3 v,float3 l){
    float glass=s.transmission*(1-s.metallic);if(glass<=0)return opaqueBrdf(s,v,l);
    float nv=dot3(s.normal,v),nl=dot3(s.normal,l);if(nv<=0||nl<=0)return v3(0);
    float3 h=normalize3(v+l);float nh=fmaxf(0,dot3(s.normal,h)),vh=fmaxf(0,dot3(v,h)),a=s.roughness*s.roughness;
    float etaI=s.entering?1.f:s.ior,etaT=s.entering?s.ior:1.f;
    float F=dielectricFresnel(vh,etaI,etaT);
    float specular=F*ggxD(nh,a)*smithG1(nv,a)*smithG1(nl,a)/(4*nv*nl+1.e-8f);
    // Transmission materials still have a Fresnel reflection lobe; never add diffuse to glass.
    return opaqueBrdf(s,v,l)*(1-glass)+v3(specular*glass);
}
static __forceinline__ __device__ float reflectionPdf(const Surface& s,float3 v,float3 l){
    float glass=s.transmission*(1-s.metallic);if(glass<=0)return opaquePdf(s,v,l);
    if(dot3(s.normal,l)<=0||dot3(s.normal,v)<=0)return 0;
    float3 h=normalize3(v+l);float nh=fmaxf(0,dot3(s.normal,h)),vh=fmaxf(1.e-8f,dot3(v,h));
    float specularPdf=ggxD(nh,s.roughness*s.roughness)*nh/(4*vh);
    return opaquePdf(s,v,l)*(1-glass)+specularPdf*glass;
}
static __forceinline__ __device__ float3 sampleReflection(const Surface& s,float3 v,unsigned int& seed){
    float glass=s.transmission*(1-s.metallic);
    if(glass>0&&randf(seed)<glass)return reflect3(-v,sampleGGX(s.normal,s.roughness,seed));
    return sampleOpaque(s,v,seed);
}
static __forceinline__ __device__ float powerWeight(float pdf,float competitor){
    if(pdf<=0)return 0;float ratio=competitor/pdf;return 1.f/(1.f+ratio*ratio);
}
static __forceinline__ __device__ float3 visibility(const Surface& s,float3 direction,float maximum,unsigned int& seed,int shadowMode=1){
    float3 origin=offsetRay(s,direction);
    if(maximum<1.e19f)maximum=fmaxf(0,maximum-dot3(origin-s.position,direction)-1.e-5f);
    if(maximum<=1.e-5f)return v3(1);
    Payload shadow{};shadow.seed=seed;trace(origin,direction,shadow,shadowMode,maximum);seed=shadow.seed;return shadow.visibility;
}
// PDF of the actual continuation sampler, including the glass Fresnel branch.
// Unlike reflectionPdf (used by analytic lights' paired reflection-only estimator),
// this integrates to the probability of a reflected, rather than transmitted, ray.
static __forceinline__ __device__ float continuationReflectionPdf(const Surface& s,float3 v,float3 l){
    float glass=s.transmission*(1-s.metallic);
    if(glass<=0)return opaquePdf(s,v,l);
    if(dot3(s.normal,l)<=0||dot3(s.normal,v)<=0)return 0;
    float3 h=normalize3(v+l);float nh=fmaxf(0,dot3(s.normal,h)),vh=fmaxf(1.e-8f,dot3(v,h));
    float F=dielectricFresnel(vh,s.entering?1.f:s.ior,s.entering?s.ior:1.f);
    return (1-glass)*opaquePdf(s,v,l)+glass*F*ggxD(nh,s.roughness*s.roughness)*nh/(4*vh);
}
static __forceinline__ __device__ float emissivePdf(const EmissiveTriangle& triangle,float3 origin,float3 point){
    float3 to=point-origin;float distanceSquared=dot3(to,to);
    if(triangle.area<=0||distanceSquared<=1.e-16f)return 0;
    float cosine=-dot3(triangle.normal,to)*rsqrtf(distanceSquared);
    if(params.emitter_meshes[triangle.mesh_index].material.double_sided)cosine=fabsf(cosine);
    if(cosine<=0)return 0;
    return static_cast<float>(triangle.selection_probability)*distanceSquared/(triangle.area*cosine);
}
static __forceinline__ __device__ float3 directEmission(const Surface& s,float3 v,bool continuation,unsigned int& seed){
    if(!params.emitter_count)return v3(0);
    double target=double(randf(seed));unsigned int low=0,high=params.emitter_count-1;
    while(low<high){unsigned int middle=low+(high-low)/2;if(target<params.emitters[middle].selection_cdf)high=middle;else low=middle+1;}
    const EmissiveTriangle& triangle=params.emitters[low];
    float root=sqrtf(randf(seed)),u=1-root,vb=randf(seed)*root,w=1-u-vb;
    float3 point=triangle.a*u+triangle.b*vb+triangle.c*w,to=point-s.position;
    float distance=sqrtf(dot3(to,to));if(distance<=1.e-5f)return v3(0);
    float3 l=to/distance;float nl=dot3(s.normal,l),pdf=emissivePdf(triangle,s.position,point);
    if(nl<=0||dot3(s.geometric,l)<=0||pdf<=0)return v3(0);
    const HitData& data=params.emitter_meshes[triangle.mesh_index];float2 uv;
    float4 base=baseAtTriangle(data,data.indices[triangle.primitive_index],make_float2(vb,w),uv);
    if(data.material.alpha_mode==1&&base.w<data.material.cutoff)return v3(0);
    float3 emission=emissionAt(data,uv);if(data.material.alpha_mode==2)emission=emission*clamp1(base.w);
    if(max3(emission)<=0)return v3(0);
    float competing=continuation?continuationReflectionPdf(s,v,l):0;
    // Mesh emitters are actual geometry: only alpha holes transmit this visibility ray.
    // Refractive transport reaches them through the ordinary continuation path.
    return reflectedBrdf(s,v,l)*emission*visibility(s,l,distance,seed,2)*(nl*powerWeight(pdf,competing)/pdf);
}
static __forceinline__ __device__ const Light& chooseLight(unsigned int& seed){
    double target=double(randf(seed));unsigned int low=0,high=params.light_count-1;
    while(low<high){unsigned int middle=low+(high-low)/2;if(target<params.lights[middle].selection_cdf)high=middle;else low=middle+1;}
    return params.lights[low];
}
static __forceinline__ __device__ float sphereIntersection(float3 origin,float3 direction,const Light& light){
    float3 to=light.position-origin;float along=dot3(to,direction);
    float discriminant=light.radius*light.radius-(dot3(to,to)-along*along);
    if(discriminant<0)return -1;float root=sqrtf(discriminant),near=along-root,far=along+root;
    return near>1.e-5f?near:(far>1.e-5f?far:-1);
}
static __forceinline__ __device__ float rectangleIntersection(float3 origin,float3 direction,const Light& light){
    float denominator=dot3(light.direction,direction);
    if(fabsf(denominator)<=1.e-8f||(!light.two_sided&&denominator>=0))return -1;
    float distance=dot3(light.position-origin,light.direction)/denominator;
    if(distance<=1.e-5f)return -1;
    float3 local=origin+direction*distance-light.position;
    if(fabsf(dot3(local,light.axis_u))>.5f*light.width||fabsf(dot3(local,light.axis_v))>.5f*light.height)return -1;
    return distance;
}
static __forceinline__ __device__ float finiteLightIntersection(float3 origin,float3 direction,const Light& light){
    return light.type==LIGHT_AREA?rectangleIntersection(origin,direction,light):sphereIntersection(origin,direction,light);
}
static __forceinline__ __device__ float rectanglePdf(const Light& light,float3 direction,float distance){
    float cosine=-dot3(light.direction,direction);
    if(light.two_sided)cosine=fabsf(cosine);
    if(cosine<=0||distance<=0)return 0;
    // Uniform area measure converted to solid angle at the shading point.
    return distance*distance/(light.width*light.height*cosine);
}
static __forceinline__ __device__ float3 finiteLightRadiance(const Light& light){
    return light.type==LIGHT_AREA?light.color:light.color/(PI*light.radius*light.radius);
}
static __forceinline__ __device__ float spotFalloff(const Light& light,float3 outgoing){
    float cosine=dot3(light.direction,outgoing);
    if(cosine<light.cos_outer)return 0;
    if(cosine>=light.cos_inner)return 1;
    float t=clamp1((cosine-light.cos_outer)/(light.cos_inner-light.cos_outer));
    return t*t*(3-2*t);
}
static __forceinline__ __device__ float3 transmittedLight(float3 origin,float3 direction,float maximum,unsigned int& seed){
    if(!params.light_count)return v3(0);
    // Reflection is already integrated by directLight's paired MIS estimator. Only
    // transmission segments need this emitter-hit estimator; adding it to reflected
    // segments too would count the same light twice. Choose one light by power so the
    // cost stays independent of the number of lights.
    const Light& light=chooseLight(seed);
    if(light.selection_probability<=0)return v3(0);
    if(light.type!=LIGHT_AREA){
        if(light.type!=LIGHT_POINT||light.radius<=0)return v3(0);
        float3 to=light.position-origin;float distance=sqrtf(dot3(to,to));
        if(light.radius<=fmaxf(1.e-8f,distance*1.e-6f))return v3(0);
    }
    float hit=finiteLightIntersection(origin,direction,light);
    if(hit<=0||hit>=maximum)return v3(0);
    // Stop at the nearest mesh, including another glass interface: a closed solid
    // must actually refract the ray out before an external emitter can be reached.
    // Analytic lights remain additive/invisible to primary rays, as in directLight.
    return finiteLightRadiance(light)/static_cast<float>(light.selection_probability);
}
static __forceinline__ __device__ float sphereSolidAngle(float distanceSquared,float radius){
    float ratio=radius*radius/fmaxf(distanceSquared,1.e-20f);if(ratio>=1)return 4*PI;
    // Stable evaluation for a small, distant source: 1 - sqrt(1-ratio).
    return 2*PI*ratio/(1+sqrtf(fmaxf(0,1-ratio)));
}
static __forceinline__ __device__ float3 sampleSphereLight(float3 axis,float solidAngle,unsigned int& seed){
    float cosine=1-randf(seed)*solidAngle/(2*PI),phi=2*PI*randf(seed);
    float sine=sqrtf(fmaxf(0,1-cosine*cosine));return normalize3(basis(axis,sine*cosf(phi),sine*sinf(phi),cosine));
}
static __forceinline__ __device__ float3 directLight(const Surface& s,float3 v,unsigned int& seed){
    if(!params.light_count)return v3(0);
    const Light& light=chooseLight(seed);if(light.selection_probability<=0)return v3(0);
    float selection=static_cast<float>(light.selection_probability);
    float3 l=v3(0),incident=v3(0);float maximum=1.e20f,lightPdf=0,solidAngle=0;bool finite=false;
    if(light.type==LIGHT_DIRECTIONAL){
        float3 axis=normalize3(-light.direction);float phi=2*PI*randf(seed),r=.015f*sqrtf(randf(seed));
        l=normalize3(basis(axis,r*cosf(phi),r*sinf(phi),1));incident=light.color;
    } else if(light.type==LIGHT_AREA){
        finite=true;
        float3 point=light.position+light.axis_u*((randf(seed)-.5f)*light.width)+light.axis_v*((randf(seed)-.5f)*light.height);
        float3 to=point-s.position;maximum=sqrtf(dot3(to,to));
        if(maximum>1.e-5f){
            l=to/maximum;lightPdf=rectanglePdf(light,l,maximum);
            if(lightPdf>0)incident=light.color/lightPdf;
        }
    } else {
        float3 to=light.position-s.position;float distanceSquared=dot3(to,to),distance=sqrtf(distanceSquared);
        float3 axis=distance>1.e-10f?to/distance:s.normal;
        // Point and spot sources are delta lights. Finite point spheres preserve
        // the previous far-field intensity and solid-angle sampling behavior.
        finite=light.type==LIGHT_POINT&&light.radius>fmaxf(1.e-8f,distance*1.e-6f);
        if(finite){
            solidAngle=sphereSolidAngle(distanceSquared,light.radius);l=sampleSphereLight(axis,solidAngle,seed);
            maximum=sphereIntersection(s.position,l,light);lightPdf=1/solidAngle;
            incident=finiteLightRadiance(light)/lightPdf;
        } else {
            l=axis;maximum=distance;incident=light.color/fmaxf(distanceSquared,1.e-8f);
            if(light.type==LIGHT_SPOT)incident=incident*spotFalloff(light,-l);
        }
    }
    float3 contribution=v3(0);float nl=dot3(s.normal,l);
    if(nl>0&&dot3(s.geometric,l)>0&&maximum>0&&(!finite||lightPdf>0)){
        float weight=finite?powerWeight(lightPdf,reflectionPdf(s,v,l)):1;
        contribution=reflectedBrdf(s,v,l)*incident*visibility(s,l,maximum,seed)*(nl*weight/selection);
    }
    if(finite){
        // The second, paired BSDF estimator resolves narrow mirror highlights.
        // Both PDFs are conditional on the same selected emitter, so its selection
        // probability cancels in the MIS weights and divides each contribution once.
        l=sampleReflection(s,v,seed);nl=dot3(s.normal,l);float pdf=reflectionPdf(s,v,l);
        maximum=finiteLightIntersection(s.position,l,light);
        if(nl>0&&dot3(s.geometric,l)>0&&pdf>0&&maximum>0){
            lightPdf=light.type==LIGHT_AREA?rectanglePdf(light,l,maximum):1/solidAngle;
            float weight=powerWeight(pdf,lightPdf);
            incident=finiteLightRadiance(light);
            contribution+=reflectedBrdf(s,v,l)*incident*visibility(s,l,maximum,seed)*(nl*weight/(selection*pdf));
        }
    }
    return contribution;
}
static __forceinline__ __device__ float3 directEnvironment(const Surface& s,float3 v,float opaqueWeight,bool continuation,unsigned int& seed){
    if(opaqueWeight<=0||max3(params.environment)<=0)return v3(0);
    // Cosine importance sampling includes real visibility. BSDF escapes use the complementary
    // power-MIS weight; adding this estimator therefore does not double the environment energy.
    float3 l=cosineHemisphere(s.normal,seed);float nl=dot3(s.normal,l),pdf=nl/PI;
    if(pdf<=0||dot3(s.geometric,l)<=0)return v3(0);
    float competing=continuation?opaqueWeight*opaquePdf(s,v,l):0;
    return opaqueBrdf(s,v,l)*params.environment*visibility(s,l,1.e20f,seed)*(nl*opaqueWeight*powerWeight(pdf,competing)/pdf);
}
static __forceinline__ __device__ float3 unproject(float x,float y,float z){
    const float* m=params.inverse_view_projection;
    float w=m[12]*x+m[13]*y+m[14]*z+m[15];
    return make_float3(m[0]*x+m[1]*y+m[2]*z+m[3],m[4]*x+m[5]*y+m[6]*z+m[7],m[8]*x+m[9]*y+m[10]*z+m[11])/w;
}
static __forceinline__ __device__ float4 average(float4 a,float4 b,float blend){
    return make_float4(a.x+(b.x-a.x)*blend,a.y+(b.y-a.y)*blend,a.z+(b.z-a.z)*blend,a.w+(b.w-a.w)*blend);
}
extern "C" __global__ void __raygen__pathtrace(){
    uint3 launch=optixGetLaunchIndex();unsigned int x=launch.x,y=launch.y+params.row_offset;
    if(x>=params.width||y>=params.height)return;unsigned int index=y*params.width+x;
    Payload p{};p.seed=hash32(index^hash32(params.sample+1));
    float sx=2*((x+randf(p.seed))/params.width)-1,sy=2*((y+randf(p.seed))/params.height)-1;
    float3 nearPoint=unproject(sx,sy,-1),farPoint=unproject(sx,sy,1);
    // Clip only primary visibility to the final projection, including off-axis projections.
    float3 segment=farPoint-nearPoint;float primaryLength=sqrtf(dot3(segment,segment));
    float3 origin=nearPoint,direction=normalize3(segment);
    float3 radiance=v3(0),throughput=v3(1),albedo=v3(0),normal=v3(0);float coverage=0,environmentWeight=1;
    bool transmittedSegment=false;float previousReflectionPdf=0;float3 previousPosition=origin;
    for(unsigned int bounce=0;bounce<params.max_bounces;++bounce){
        trace(origin,direction,p,false,bounce==0?primaryLength:1.e20f);
        if(transmittedSegment){
            float3 to=p.hit?p.surface.position-origin:v3(0);
            float maximum=p.hit?sqrtf(dot3(to,to)):1.e20f;
            radiance+=throughput*transmittedLight(origin,direction,maximum,p.seed);
        }
        // The viewport background is a compositing backplate. Secondary rays,
        // including rays exiting glass, see the independently configured environment.
        if(!p.hit){if(bounce)radiance+=throughput*params.environment*environmentWeight;break;}
        Surface s=p.surface;float3 v=-direction;
        if(bounce==0){coverage=1;albedo=s.base;normal=s.normal;}
        float emissionWeight=1;
        if(bounce&&!transmittedSegment&&previousReflectionPdf>0&&s.emitter_index<params.emitter_count){
            float pdf=emissivePdf(params.emitters[s.emitter_index],previousPosition,s.position);
            emissionWeight=powerWeight(previousReflectionPdf,pdf);
        }
        radiance+=throughput*s.emission*emissionWeight;
        float glass=s.transmission*(1-s.metallic);
        radiance+=throughput*directLight(s,v,p.seed);
        bool continuation=bounce+1<params.max_bounces;
        radiance+=throughput*directEmission(s,v,continuation,p.seed);
        radiance+=throughput*directEnvironment(s,v,1-glass,continuation,p.seed);
        if(!continuation)break;
        transmittedSegment=false;
        if(randf(p.seed)<glass){
            environmentWeight=1;
            if(s.ior==1.f){
                // With equal indices there is no optical boundary. Microfacet
                // normals and masking must not deflect or dim the transmitted ray.
                direction=-v;throughput*=s.base;transmittedSegment=true;
            } else {
                float3 h=sampleGGX(s.normal,s.roughness,p.seed);if(dot3(v,h)<=0)break;
                float etaI=s.entering?1.f:s.ior,etaT=s.entering?s.ior:1.f,eta=etaI/etaT;
                float vh=dot3(v,h),F=dielectricFresnel(vh,etaI,etaT);
                bool reflection=randf(p.seed)<F;float nl,nv=fmaxf(1.e-6f,dot3(s.normal,v));
                if(reflection){direction=reflect3(-v,h);nl=dot3(s.normal,direction);if(nl<=0||dot3(s.geometric,direction)<=0)break;}
                else {float k=1-eta*eta*(1-vh*vh);if(k<=0)break;direction=normalize3((-v)*eta+h*(eta*vh-sqrtf(k)));nl=-dot3(s.normal,direction);if(nl<=0||dot3(s.geometric,direction)>=0)break;throughput*=s.base*(eta*eta);transmittedSegment=true;}
                float a=s.roughness*s.roughness;float weight=smithG1(nv,a)*smithG1(nl,a)*vh/(nv*fmaxf(1.e-6f,dot3(s.normal,h)));
                throughput=throughput*weight;
            }
        } else {
            direction=sampleOpaque(s,v,p.seed);
            float nl=dot3(s.normal,direction);if(nl<=0||dot3(s.geometric,direction)<=0)break;
            float pdf=opaquePdf(s,v,direction);
            environmentWeight=powerWeight((1-glass)*pdf,nl/PI);
            throughput*=opaqueBrdf(s,v,direction)*(nl/fmaxf(1.e-10f,pdf));
        }
        previousPosition=s.position;previousReflectionPdf=transmittedSegment?0:continuationReflectionPdf(s,v,direction);
        if(!isfinite(throughput.x)||!isfinite(throughput.y)||!isfinite(throughput.z))break;
        if(bounce>=3){float survive=fminf(.95f,max3(throughput));if(randf(p.seed)>=survive)break;throughput=throughput/fmaxf(survive,1.e-8f);}
        origin=offsetRay(s,direction);
    }
    if(!isfinite(radiance.x)||!isfinite(radiance.y)||!isfinite(radiance.z))radiance=v3(0);
    float blend=1.f/(params.sample+1);float4 color=make_float4(radiance.x,radiance.y,radiance.z,coverage);
    float4 aovA=make_float4(albedo.x,albedo.y,albedo.z,coverage),aovN=make_float4(normal.x,normal.y,normal.z,coverage);
    if(params.sample==0){params.color[index]=color;params.albedo[index]=aovA;params.normal[index]=aovN;}
    else {params.color[index]=average(params.color[index],color,blend);params.albedo[index]=average(params.albedo[index],aovA,blend);params.normal[index]=average(params.normal[index],aovN,blend);}
}
