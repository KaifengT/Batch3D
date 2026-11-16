// Batch3D optional NVIDIA OptiX backend. CUDA Driver API only: no cudart runtime dependency.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <windows.h>
#include <cctype>
#include <cuda.h>
#include <cudaGL.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>
#include <optix_stack_size.h>
#include "shared.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace py=pybind11;
namespace {
void cudaCheck(CUresult code,const char* action){
    if(code==CUDA_SUCCESS)return;const char* name=nullptr;const char* message=nullptr;
    cuGetErrorName(code,&name);cuGetErrorString(code,&message);
    throw std::runtime_error(std::string(action)+": "+(name?name:"CUDA error")+" ("+(message?message:"")+")");
}
void optixCheck(OptixResult code,const char* action){
    if(code==OPTIX_SUCCESS)return;throw std::runtime_error(std::string(action)+": "+optixGetErrorName(code)+" ("+optixGetErrorString(code)+")");
}
#define CUDA(call) cudaCheck(call,#call)
#define OPTIX(call) optixCheck(call,#call)
void initOptix(){static std::mutex mutex;std::lock_guard<std::mutex> lock(mutex);static bool initialized=false;
    if(!initialized){OptixResult result=optixInit();if(result!=OPTIX_SUCCESS)throw std::runtime_error("OptiX 9 initialization failed (NVIDIA driver 572.61 or newer required), code "+std::to_string(result));initialized=true;}}
struct ContextGuard {
    explicit ContextGuard(CUcontext context){CUDA(cuCtxPushCurrent(context));}
    ~ContextGuard(){CUcontext previous=nullptr;cuCtxPopCurrent(&previous);}
    ContextGuard(const ContextGuard&)=delete;
};
struct Buffer {
    CUdeviceptr ptr=0;size_t size=0;
    Buffer()=default;Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
    ~Buffer(){clear();}
    void clear(){if(ptr)cuMemFree(ptr);ptr=0;size=0;}
    void resize(size_t bytes){if(size==bytes)return;clear();if(bytes){CUDA(cuMemAlloc(&ptr,bytes));size=bytes;}}
    void upload(const void* data,size_t bytes){resize(bytes);if(bytes)CUDA(cuMemcpyHtoD(ptr,data,bytes));}
    template<class T> void upload(const std::vector<T>& values){upload(values.data(),values.size()*sizeof(T));}
};
template<class T> struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Record { char header[OPTIX_SBT_RECORD_HEADER_SIZE];T data; };
struct Empty { int unused=0; };
using HitRecord=Record<HitData>;
using EmptyRecord=Record<Empty>;
struct TextureInput {std::vector<uchar4> pixels;int width=0,height=0;};
struct MeshInput {
    std::string id,geometry_revision,material_revision,instance_revision;
    std::vector<float3> vertices,normals;std::vector<uint3> indices;
    std::vector<float4> colors;std::vector<float2> uv;
    std::array<float,16> transform{};
    Material material{};TextureInput base_texture,mr_texture,emission_texture;
};
struct DeviceMesh {
    std::string geometry_revision,material_revision,instance_revision;
    Buffer vertices,indices,normals,colors,uv,base_texture,mr_texture,emission_texture,gas;
    OptixTraversableHandle handle=0;HitData data{};std::array<float,16> transform{};
};
std::string revision(py::dict data,const char* name){return data.contains(name)?py::str(data[name]).cast<std::string>():"";}
template<typename T> std::vector<T> vectors(py::dict data,const char* key,size_t components,bool required=false){
    if(!data.contains(key)||data[key].is_none()){if(required)throw std::invalid_argument(std::string("Missing mesh ")+key);return {};}
    auto array=py::array_t<float,py::array::c_style|py::array::forcecast>::ensure(data[key]);
    if(!array||array.ndim()!=2||array.shape(1)!=static_cast<py::ssize_t>(components))throw std::invalid_argument(std::string(key)+" must have shape N x "+std::to_string(components));
    for(py::ssize_t i=0;i<array.size();++i)if(!std::isfinite(array.data()[i]))throw std::invalid_argument(std::string(key)+" must be finite");
    std::vector<T> result(static_cast<size_t>(array.shape(0)));if(!result.empty())std::memcpy(result.data(),array.data(),result.size()*sizeof(T));return result;
}
std::vector<float> floatValues(py::handle value,size_t count,const char* name){
    auto array=py::array_t<float,py::array::c_style|py::array::forcecast>::ensure(value);
    if(!array||array.size()!=static_cast<py::ssize_t>(count))throw std::invalid_argument(std::string(name)+" has incorrect size");
    std::vector<float> out(array.data(),array.data()+count);
    for(float v:out)if(!std::isfinite(v))throw std::invalid_argument(std::string(name)+" must be finite");return out;
}
float scalar(py::dict data,const char* key,float fallback,float lo,float hi){
    if(!data.contains(key))return fallback;float value=py::cast<float>(data[key]);
    if(!std::isfinite(value)||value<lo||value>hi)throw std::invalid_argument(std::string(key)+" is outside supported range");return value;
}
float3 vector3(py::handle value,const char* name){auto v=floatValues(value,3,name);return {v[0],v[1],v[2]};}
float lightScalar(py::dict data,const char* key,float fallback,float lo,float hi){
    if(data.contains(key)&&(PyBool_Check(data[key].ptr())||!PyNumber_Check(data[key].ptr())))
        throw std::invalid_argument(std::string(key)+" must be a real number");
    return scalar(data,key,fallback,lo,hi);
}
float3 lightVector(py::handle value,const char* name){
    auto array=py::array::ensure(value);
    if(!array||array.ndim()!=1||array.shape(0)!=3||
       (array.dtype().kind()!='f'&&array.dtype().kind()!='i'&&array.dtype().kind()!='u'))
        throw std::invalid_argument(std::string(name)+" must be a numeric three-vector");
    return vector3(value,name);
}
float3 lightDirection(py::handle value,const char* name){
    float3 v=lightVector(value,name);
    double length=std::sqrt(double(v.x)*v.x+double(v.y)*v.y+double(v.z)*v.z);
    if(length<1.e-12)throw std::invalid_argument(std::string(name)+" must be nonzero");
    return {float(v.x/length),float(v.y/length),float(v.z/length)};
}
double lightDot(float3 a,float3 b){return double(a.x)*b.x+double(a.y)*b.y+double(a.z)*b.z;}
TextureInput readTexture(py::dict material,const char* name){
    TextureInput texture;if(!material.contains(name)||material[name].is_none())return texture;
    auto array=py::array_t<unsigned char,py::array::c_style|py::array::forcecast>::ensure(material[name]);
    if(!array||array.ndim()!=3||array.shape(2)!=4||array.shape(0)<=0||array.shape(1)<=0||array.shape(0)>32768||array.shape(1)>32768)
        throw std::invalid_argument(std::string(name)+" must be an H x W x 4 uint8 image");
    texture.width=static_cast<int>(array.shape(1));texture.height=static_cast<int>(array.shape(0));
    texture.pixels.resize(static_cast<size_t>(texture.width)*texture.height);std::memcpy(texture.pixels.data(),array.data(),texture.pixels.size()*sizeof(uchar4));return texture;
}
MeshInput readMesh(py::dict data){
    MeshInput mesh;mesh.id=py::str(data["id"]);mesh.geometry_revision=revision(data,"geometry_revision");mesh.material_revision=revision(data,"material_revision");mesh.instance_revision=revision(data,"instance_revision");
    mesh.vertices=vectors<float3>(data,"vertices",3,true);mesh.normals=vectors<float3>(data,"normals",3);mesh.colors=vectors<float4>(data,"colors",4);mesh.uv=vectors<float2>(data,"uv",2);
    if(mesh.vertices.empty()||mesh.vertices.size()>std::numeric_limits<unsigned int>::max())throw std::invalid_argument("Mesh has invalid vertex count");
    for(size_t count:{mesh.normals.size(),mesh.colors.size(),mesh.uv.size()})if(count&&count!=mesh.vertices.size())throw std::invalid_argument("Vertex attribute counts must match vertices");
    auto indices=py::array_t<int,py::array::c_style|py::array::forcecast>::ensure(data["indices"]);
    if(!indices||indices.ndim()!=2||indices.shape(1)!=3||indices.shape(0)<=0||indices.shape(0)>std::numeric_limits<unsigned int>::max())throw std::invalid_argument("indices must have shape M x 3");
    mesh.indices.resize(static_cast<size_t>(indices.shape(0)));
    for(py::ssize_t i=0;i<indices.size();++i)if(indices.data()[i]<0||static_cast<size_t>(indices.data()[i])>=mesh.vertices.size())throw std::invalid_argument("Mesh index outside vertex array");
    std::memcpy(mesh.indices.data(),indices.data(),mesh.indices.size()*sizeof(uint3));
    auto matrix=floatValues(data["transform"],16,"transform");std::copy(matrix.begin(),matrix.end(),mesh.transform.begin());
    if(std::abs(matrix[12])>1.e-6f||std::abs(matrix[13])>1.e-6f||std::abs(matrix[14])>1.e-6f||std::abs(matrix[15]-1)>1.e-6f)throw std::invalid_argument("Mesh transform must be affine row-major");
    float determinant=matrix[0]*(matrix[5]*matrix[10]-matrix[6]*matrix[9])-matrix[1]*(matrix[4]*matrix[10]-matrix[6]*matrix[8])+matrix[2]*(matrix[4]*matrix[9]-matrix[5]*matrix[8]);
    if(std::abs(determinant)<1.e-20f)throw std::invalid_argument("Mesh transform must be invertible");
    py::dict material=data.contains("material")?py::cast<py::dict>(data["material"]):py::dict();
    mesh.material.base_color={1,1,1,1};if(material.contains("base_color")){auto c=floatValues(material["base_color"],4,"base_color");mesh.material.base_color={c[0],c[1],c[2],c[3]};}
    mesh.material.metallic=scalar(material,"metallic",0,0,1);mesh.material.roughness=scalar(material,"roughness",.5f,0,1);
    mesh.material.transmission=scalar(material,"transmission",0,0,1);mesh.material.ior=scalar(material,"ior",1.5f,1,4);
    mesh.material.cutoff=scalar(material,"cutoff",.5f,0,1);
    if(material.contains("alpha_cutoff"))mesh.material.cutoff=scalar(material,"alpha_cutoff",.5f,0,1);
    std::string mode=material.contains("alpha_mode")?py::str(material["alpha_mode"]).cast<std::string>():"OPAQUE";
    std::transform(mode.begin(),mode.end(),mode.begin(),[](unsigned char c){return static_cast<char>(std::toupper(c));});
    mesh.material.alpha_mode=mode=="MASK"?1:(mode=="BLEND"?2:0);
    mesh.material.emission={0,0,0};
    if(material.contains("emission_color"))mesh.material.emission=lightVector(material["emission_color"],"emission_color");
    for(float component:{mesh.material.emission.x,mesh.material.emission.y,mesh.material.emission.z})
        if(component<0||component>1)throw std::invalid_argument("emission_color must be linear RGB in [0, 1]");
    float strength=lightScalar(material,"emission_strength",1,0,std::numeric_limits<float>::max());
    mesh.material.emission.x*=strength;mesh.material.emission.y*=strength;mesh.material.emission.z*=strength;
    for(float component:{mesh.material.emission.x,mesh.material.emission.y,mesh.material.emission.z})
        if(!std::isfinite(component))throw std::invalid_argument("emission_color * emission_strength must be finite");
    if(material.contains("double_sided")){
        if(!py::isinstance<py::bool_>(material["double_sided"]))throw std::invalid_argument("double_sided must be boolean");
        mesh.material.double_sided=py::cast<bool>(material["double_sided"]);
    }
    mesh.base_texture=readTexture(material,"base_color_texture");mesh.mr_texture=readTexture(material,"metallic_roughness_texture");
    mesh.emission_texture=readTexture(material,"emission_texture");return mesh;
}
LaunchParams readCamera(py::dict camera,py::dict settings,std::vector<Light>& lightData){
    LaunchParams params{};params.width=py::cast<unsigned int>(camera["width"]);params.height=py::cast<unsigned int>(camera["height"]);
    if(!params.width||!params.height||params.width>16384||params.height>16384)throw std::invalid_argument("Render dimensions must be in 1..16384");
    auto matrix=floatValues(camera["inverse_view_projection"],16,"inverse_view_projection");std::copy(matrix.begin(),matrix.end(),params.inverse_view_projection);
    params.position=vector3(camera["position"],"position");
    std::string kind=camera.contains("projection_kind")?py::str(camera["projection_kind"]).cast<std::string>():"perspective";
    params.orthographic=(kind=="orthographic"||kind=="ortho");
    params.max_bounces=static_cast<unsigned int>(scalar(settings,"max_bounces",8,1,64));
    params.flat_shading=settings.contains("flat_shading")&&py::cast<bool>(settings["flat_shading"]);
    params.environment={.08f,.08f,.08f};
    if(settings.contains("environment_color"))params.environment=vector3(settings["environment_color"],"environment_color");
    if(camera.contains("environment_color"))params.environment=vector3(camera["environment_color"],"environment_color");
    for(float component:{params.environment.x,params.environment.y,params.environment.z})
        if(component<0)throw std::invalid_argument("environment_color must be nonnegative linear RGB");
    py::object lights=py::none();if(settings.contains("lights"))lights=settings["lights"];if(camera.contains("lights"))lights=camera["lights"];
    double totalPower=0;
    if(!lights.is_none())for(auto entry:py::cast<py::list>(lights)){
        auto light=py::cast<py::dict>(entry);Light out{};
        std::string type=light.contains("type")?py::str(light["type"]).cast<std::string>():"directional";
        if(type!="point"&&type!="directional"&&type!="spot"&&type!="area")
            throw std::invalid_argument("Light type must be point, directional, spot, or area");
        out.type=type=="point"?LIGHT_POINT:(type=="spot"?LIGHT_SPOT:(type=="area"?LIGHT_AREA:LIGHT_DIRECTIONAL));
        out.color=lightVector(light["color"],"light color");
        float intensity=lightScalar(light,"intensity",1,0,std::numeric_limits<float>::max());
        for(float component:{out.color.x,out.color.y,out.color.z})
            if(component<0)throw std::invalid_argument("Light color must be nonnegative linear RGB");
        out.color.x*=intensity;out.color.y*=intensity;out.color.z*=intensity;
        for(float component:{out.color.x,out.color.y,out.color.z})
            if(!std::isfinite(component))throw std::invalid_argument("Light color * intensity must be finite");
        constexpr double pi=3.14159265358979323846;
        double powerFactor=1;
        if(out.type!=LIGHT_DIRECTIONAL)out.position=lightVector(light["position"],"light position");
        if(out.type!=LIGHT_POINT)out.direction=lightDirection(light["direction"],"light direction");
        if(out.type==LIGHT_POINT){
            out.radius=lightScalar(light,"radius",0,0,std::numeric_limits<float>::max());
            powerFactor=4*pi;
        } else if(out.type==LIGHT_SPOT){
            if(!light.contains("inner_angle")||!light.contains("outer_angle"))
                throw std::invalid_argument("Spot lights require inner_angle and outer_angle");
            float inner=lightScalar(light,"inner_angle",0,0,90),outer=lightScalar(light,"outer_angle",0,0,90);
            if(outer<=0||outer>=90||inner>outer)
                throw std::invalid_argument("Spot angles must satisfy 0 <= inner_angle <= outer_angle < 90 and outer_angle > 0");
            double cosInner=std::cos(double(inner)*pi/180),cosOuter=std::cos(double(outer)*pi/180);
            out.cos_inner=float(cosInner);out.cos_outer=float(cosOuter);
            // Integral of smoothstep over the cosine transition is half its width.
            powerFactor=2*pi*((1-cosInner)+.5*(cosInner-cosOuter));
        } else if(out.type==LIGHT_AREA){
            out.axis_u=lightDirection(light["axis_u"],"area axis_u");
            out.axis_v=lightDirection(light["axis_v"],"area axis_v");
            if(std::abs(lightDot(out.direction,out.axis_u))>1.e-4||std::abs(lightDot(out.direction,out.axis_v))>1.e-4||
               std::abs(lightDot(out.axis_u,out.axis_v))>1.e-4)
                throw std::invalid_argument("Area direction, axis_u and axis_v must be mutually perpendicular");
            out.width=lightScalar(light,"width",0,0,std::numeric_limits<float>::max());
            out.height=lightScalar(light,"height",0,0,std::numeric_limits<float>::max());
            double area=double(out.width)*out.height;
            if(out.width<=0||out.height<=0||area>std::numeric_limits<float>::max()||area<std::numeric_limits<float>::min())
                throw std::invalid_argument("Area width and height must be positive with a representable area");
            if(light.contains("two_sided")){
                if(!py::isinstance<py::bool_>(light["two_sided"]))throw std::invalid_argument("two_sided must be boolean");
                out.two_sided=py::cast<bool>(light["two_sided"]);
            }
            powerFactor=pi*area*(out.two_sided?2:1);
        }
        double luminance=.2126*double(out.color.x)+.7152*double(out.color.y)+.0722*double(out.color.z);
        // Point/spot/area weights are emitted power; directional weights remain relative.
        out.selection_probability=luminance*powerFactor;
        totalPower+=out.selection_probability;lightData.push_back(out);
    }
    if(lightData.size()>std::numeric_limits<unsigned int>::max())throw std::invalid_argument("Too many lights for the OptiX launch ABI");
    if(totalPower>0){
        double cumulative=0;for(auto& light:lightData){light.selection_probability/=totalPower;cumulative+=light.selection_probability;light.selection_cdf=cumulative;}
        lightData.back().selection_cdf=1;params.light_count=static_cast<unsigned int>(lightData.size());
    } else lightData.clear(); // Zero-power lights contribute exactly zero, without any shadow launches.
    return params;
}
}

class Renderer {
    CUdevice device_=0;CUcontext context_=nullptr;CUstream stream_=nullptr;OptixDeviceContext optix_=nullptr;
    OptixModule module_=nullptr;OptixPipeline pipeline_=nullptr;
    OptixProgramGroup raygen_=nullptr,miss_=nullptr,shadowMiss_=nullptr,hit_=nullptr,shadowHit_=nullptr;
    OptixShaderBindingTable sbt_{};
    Buffer raygenRecord_,missRecords_,hitRecords_,instances_,ias_,launchParams_,lights_,emitters_,emitterMeshes_;
    unsigned int emitterCount_=0;
    Buffer color_,albedo_,normal_,denoised_,denoiserState_,denoiserScratch_;
    OptixDenoiser denoiser_=nullptr;unsigned int denoisedSample_=0;bool denoisedValid_=false;
    std::unordered_map<std::string,std::unique_ptr<DeviceMesh>> meshes_;
    std::vector<std::string> order_;
    OptixTraversableHandle scene_=0;
    unsigned int width_=0,height_=0,samples_=0;
    std::mutex mutex_;std::atomic<unsigned long long> cancellation_{0};
    CUgraphicsResource output_=nullptr;unsigned int outputId_=0;size_t outputBytes_=0;
    bool closed_=false;
    void requireOpen(){if(closed_||!context_)throw std::runtime_error("OptiX renderer is closed");}
    void createPipeline(const std::string& ptx){
        OptixModuleCompileOptions moduleOptions{};moduleOptions.optLevel=OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;moduleOptions.debugLevel=OPTIX_COMPILE_DEBUG_LEVEL_NONE;
        OptixPipelineCompileOptions compile{};compile.usesMotionBlur=false;compile.traversableGraphFlags=OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        compile.numPayloadValues=2;compile.numAttributeValues=2;compile.exceptionFlags=OPTIX_EXCEPTION_FLAG_NONE;compile.pipelineLaunchParamsVariableName="params";
        compile.usesPrimitiveTypeFlags=static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
        char log[8192];size_t logSize=sizeof(log);
        OptixResult result=optixModuleCreate(optix_,&moduleOptions,&compile,ptx.data(),ptx.size(),log,&logSize,&module_);
        if(result!=OPTIX_SUCCESS)throw std::runtime_error("OptiX PTX module compilation failed: "+std::string(log,std::min(logSize,sizeof(log))));
        auto group=[&](OptixProgramGroupDesc& desc,OptixProgramGroup& target){OptixProgramGroupOptions options{};size_t n=sizeof(log);
            auto code=optixProgramGroupCreate(optix_,&desc,1,&options,log,&n,&target);if(code!=OPTIX_SUCCESS)throw std::runtime_error("OptiX program group failed: "+std::string(log,std::min(n,sizeof(log))));};
        OptixProgramGroupDesc desc{};desc.kind=OPTIX_PROGRAM_GROUP_KIND_RAYGEN;desc.raygen.module=module_;desc.raygen.entryFunctionName="__raygen__pathtrace";group(desc,raygen_);
        desc={};desc.kind=OPTIX_PROGRAM_GROUP_KIND_MISS;desc.miss.module=module_;desc.miss.entryFunctionName="__miss__radiance";group(desc,miss_);
        desc.miss.entryFunctionName="__miss__shadow";group(desc,shadowMiss_);
        desc={};desc.kind=OPTIX_PROGRAM_GROUP_KIND_HITGROUP;desc.hitgroup.moduleCH=module_;desc.hitgroup.entryFunctionNameCH="__closesthit__surface";
        desc.hitgroup.moduleAH=module_;desc.hitgroup.entryFunctionNameAH="__anyhit__surface";group(desc,hit_);
        desc.hitgroup.moduleCH=nullptr;desc.hitgroup.entryFunctionNameCH=nullptr;group(desc,shadowHit_);
        OptixProgramGroup programs[]={raygen_,miss_,shadowMiss_,hit_,shadowHit_};OptixPipelineLinkOptions link{};link.maxTraceDepth=1;logSize=sizeof(log);
        result=optixPipelineCreate(optix_,&compile,&link,programs,5,log,&logSize,&pipeline_);
        if(result!=OPTIX_SUCCESS)throw std::runtime_error("OptiX pipeline link failed: "+std::string(log,std::min(logSize,sizeof(log))));
        OptixStackSizes sizes{};for(auto program:programs)OPTIX(optixUtilAccumulateStackSizes(program,&sizes,pipeline_));
        unsigned int traversal,state,continuation;OPTIX(optixUtilComputeStackSizes(&sizes,1,0,0,&traversal,&state,&continuation));
        OPTIX(optixPipelineSetStackSize(pipeline_,traversal,state,continuation,2));
        EmptyRecord raygen{};OPTIX(optixSbtRecordPackHeader(raygen_,&raygen));raygenRecord_.upload(&raygen,sizeof(raygen));
        std::vector<EmptyRecord> misses(2);OPTIX(optixSbtRecordPackHeader(miss_,&misses[0]));OPTIX(optixSbtRecordPackHeader(shadowMiss_,&misses[1]));missRecords_.upload(misses);
        sbt_.raygenRecord=raygenRecord_.ptr;sbt_.missRecordBase=missRecords_.ptr;sbt_.missRecordStrideInBytes=sizeof(EmptyRecord);sbt_.missRecordCount=2;
        launchParams_.resize(sizeof(LaunchParams));
    }
    double uploadGeometry(DeviceMesh& out,const MeshInput& in){
        out.vertices.upload(in.vertices);out.indices.upload(in.indices);out.normals.upload(in.normals);out.colors.upload(in.colors);out.uv.upload(in.uv);
        out.data.vertices=reinterpret_cast<const float3*>(out.vertices.ptr);out.data.indices=reinterpret_cast<const uint3*>(out.indices.ptr);
        out.data.normals=reinterpret_cast<const float3*>(out.normals.ptr);out.data.colors=reinterpret_cast<const float4*>(out.colors.ptr);out.data.uv=reinterpret_cast<const float2*>(out.uv.ptr);
        unsigned int flags=OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;OptixBuildInput input{};input.type=OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        auto& triangles=input.triangleArray;triangles.vertexFormat=OPTIX_VERTEX_FORMAT_FLOAT3;triangles.vertexStrideInBytes=sizeof(float3);
        triangles.numVertices=static_cast<unsigned int>(in.vertices.size());triangles.vertexBuffers=&out.vertices.ptr;
        triangles.indexFormat=OPTIX_INDICES_FORMAT_UNSIGNED_INT3;triangles.indexStrideInBytes=sizeof(uint3);triangles.numIndexTriplets=static_cast<unsigned int>(in.indices.size());triangles.indexBuffer=out.indices.ptr;
        triangles.flags=&flags;triangles.numSbtRecords=1;
        OptixAccelBuildOptions options{};options.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;options.operation=OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};OPTIX(optixAccelComputeMemoryUsage(optix_,&options,&input,1,&sizes));
        Buffer scratch;scratch.resize(sizes.tempSizeInBytes);out.gas.resize(sizes.outputSizeInBytes);
        auto buildStart=std::chrono::steady_clock::now();
        OPTIX(optixAccelBuild(optix_,stream_,&options,&input,1,scratch.ptr,scratch.size,out.gas.ptr,out.gas.size,&out.handle,nullptr,0));CUDA(cuStreamSynchronize(stream_));
        double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-buildStart).count();
        out.geometry_revision=in.geometry_revision;return elapsed;
    }
    void uploadMaterial(DeviceMesh& out,const MeshInput& in){
        out.base_texture.upload(in.base_texture.pixels);out.mr_texture.upload(in.mr_texture.pixels);out.emission_texture.upload(in.emission_texture.pixels);out.data.material=in.material;
        out.data.material.base_texture={reinterpret_cast<const uchar4*>(out.base_texture.ptr),in.base_texture.width,in.base_texture.height};
        out.data.material.mr_texture={reinterpret_cast<const uchar4*>(out.mr_texture.ptr),in.mr_texture.width,in.mr_texture.height};
        out.data.material.emission_texture={reinterpret_cast<const uchar4*>(out.emission_texture.ptr),in.emission_texture.width,in.emission_texture.height};out.material_revision=in.material_revision;
    }
    void buildEmitters(const std::vector<MeshInput>& input){
        std::vector<EmissiveTriangle> triangles;std::vector<HitData> materials;double power=0;
        for(const auto& in:input){
            auto& mesh=*meshes_.at(in.id);mesh.data.emitter_offset=std::numeric_limits<unsigned int>::max();
            const auto& material=mesh.data.material;
            double luminance=.2126*double(material.emission.x)+.7152*double(material.emission.y)+.0722*double(material.emission.z);
            if(luminance<=0)continue;
            if(triangles.size()+in.indices.size()>=std::numeric_limits<unsigned int>::max())throw std::invalid_argument("Too many emissive triangles");
            mesh.data.emitter_offset=static_cast<unsigned int>(triangles.size());
            unsigned int meshIndex=static_cast<unsigned int>(materials.size());materials.push_back(mesh.data);
            const auto& m=mesh.transform;
            double determinant=double(m[0])*(double(m[5])*m[10]-double(m[6])*m[9])-double(m[1])*(double(m[4])*m[10]-double(m[6])*m[8])+double(m[2])*(double(m[4])*m[9]-double(m[5])*m[8]);
            auto world=[&](float3 v){
                float3 p={m[0]*v.x+m[1]*v.y+m[2]*v.z+m[3],m[4]*v.x+m[5]*v.y+m[6]*v.z+m[7],m[8]*v.x+m[9]*v.y+m[10]*v.z+m[11]};
                if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.z))throw std::invalid_argument("Emissive transform produces nonfinite world vertices");return p;
            };
            for(size_t i=0;i<in.indices.size();++i){
                uint3 ids=in.indices[i];EmissiveTriangle triangle{};triangle.a=world(in.vertices[ids.x]);triangle.b=world(in.vertices[ids.y]);triangle.c=world(in.vertices[ids.z]);
                double ux=double(triangle.b.x)-triangle.a.x,uy=double(triangle.b.y)-triangle.a.y,uz=double(triangle.b.z)-triangle.a.z;
                double vx=double(triangle.c.x)-triangle.a.x,vy=double(triangle.c.y)-triangle.a.y,vz=double(triangle.c.z)-triangle.a.z;
                double nx=uy*vz-uz*vy,ny=uz*vx-ux*vz,nz=ux*vy-uy*vx,length=std::sqrt(nx*nx+ny*ny+nz*nz);
                if(.5*length>std::numeric_limits<float>::max())throw std::invalid_argument("Emissive world triangle area is not representable");
                triangle.area=float(.5*length);
                // Inverse-transpose normal orientation, matching closesthit even for mirrored instances.
                double sign=determinant<0?-1:1;
                if(length>0)triangle.normal={float(sign*nx/length),float(sign*ny/length),float(sign*nz/length)};
                triangle.mesh_index=meshIndex;triangle.primitive_index=static_cast<unsigned int>(i);
                triangle.selection_probability=double(triangle.area)*luminance*(material.double_sided?2:1);
                power+=triangle.selection_probability;triangles.push_back(triangle);
            }
        }
        if(power>0){double cumulative=0;for(auto& triangle:triangles){triangle.selection_probability/=power;cumulative+=triangle.selection_probability;triangle.selection_cdf=cumulative;}triangles.back().selection_cdf=1;}
        else {triangles.clear();materials.clear();}
        emitters_.upload(triangles);emitterMeshes_.upload(materials);emitterCount_=static_cast<unsigned int>(triangles.size());
    }
    void buildInstances(){
        std::vector<OptixInstance> instances;instances.reserve(order_.size());
        for(size_t i=0;i<order_.size();++i){const auto& mesh=*meshes_.at(order_[i]);OptixInstance instance{};
            std::copy_n(mesh.transform.data(),12,instance.transform);instance.instanceId=static_cast<unsigned int>(i);instance.sbtOffset=static_cast<unsigned int>(2*i);
            instance.visibilityMask=255;instance.flags=OPTIX_INSTANCE_FLAG_NONE;instance.traversableHandle=mesh.handle;instances.push_back(instance);}
        if(instances.empty()){scene_=0;instances_.clear();ias_.clear();return;}
        instances_.upload(instances);OptixBuildInput input{};input.type=OPTIX_BUILD_INPUT_TYPE_INSTANCES;input.instanceArray.instances=instances_.ptr;input.instanceArray.numInstances=static_cast<unsigned int>(instances.size());
        OptixAccelBuildOptions options{};options.buildFlags=OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;options.operation=OPTIX_BUILD_OPERATION_BUILD;
        OptixAccelBufferSizes sizes{};OPTIX(optixAccelComputeMemoryUsage(optix_,&options,&input,1,&sizes));Buffer scratch;scratch.resize(sizes.tempSizeInBytes);ias_.resize(sizes.outputSizeInBytes);
        OPTIX(optixAccelBuild(optix_,stream_,&options,&input,1,scratch.ptr,scratch.size,ias_.ptr,ias_.size,&scene_,nullptr,0));CUDA(cuStreamSynchronize(stream_));
    }
    void updateHitRecords(){
        std::vector<HitRecord> records(order_.size()*2);
        for(size_t i=0;i<order_.size();++i){auto& mesh=*meshes_.at(order_[i]);records[2*i].data=mesh.data;records[2*i+1].data=mesh.data;
            OPTIX(optixSbtRecordPackHeader(hit_,&records[2*i]));OPTIX(optixSbtRecordPackHeader(shadowHit_,&records[2*i+1]));}
        hitRecords_.upload(records);sbt_.hitgroupRecordBase=hitRecords_.ptr;sbt_.hitgroupRecordStrideInBytes=sizeof(HitRecord);sbt_.hitgroupRecordCount=static_cast<unsigned int>(records.size());
    }
    void resize(unsigned int width,unsigned int height){
        if(width==width_&&height==height_)return;CUDA(cuStreamSynchronize(stream_));
        // Keep dimensions invalid until every allocation succeeds: a caller may recover after OOM.
        width_=height_=samples_=0;denoisedValid_=false;
        if(denoiser_){OPTIX(optixDenoiserDestroy(denoiser_));denoiser_=nullptr;}denoiserState_.clear();denoiserScratch_.clear();
        size_t bytes=static_cast<size_t>(width)*height*sizeof(float4);
        try {color_.resize(bytes);albedo_.resize(bytes);normal_.resize(bytes);denoised_.resize(bytes);}
        catch(...){color_.clear();albedo_.clear();normal_.clear();denoised_.clear();throw;}
        width_=width;height_=height;
    }
    OptixImage2D image(CUdeviceptr ptr){OptixImage2D image{};image.data=ptr;image.width=width_;image.height=height_;image.rowStrideInBytes=width_*sizeof(float4);image.pixelStrideInBytes=sizeof(float4);image.format=OPTIX_PIXEL_FORMAT_FLOAT4;return image;}
    void denoise(){
        if(denoisedValid_&&denoisedSample_==samples_)return;
        if(!denoiser_){OptixDenoiserOptions options{};options.guideAlbedo=1;options.guideNormal=1;options.denoiseAlpha=OPTIX_DENOISER_ALPHA_MODE_COPY;
            OPTIX(optixDenoiserCreate(optix_,OPTIX_DENOISER_MODEL_KIND_AOV,&options,&denoiser_));OptixDenoiserSizes sizes{};
            OPTIX(optixDenoiserComputeMemoryResources(denoiser_,width_,height_,&sizes));denoiserState_.resize(sizes.stateSizeInBytes);denoiserScratch_.resize(sizes.withoutOverlapScratchSizeInBytes);
            OPTIX(optixDenoiserSetup(denoiser_,stream_,width_,height_,denoiserState_.ptr,denoiserState_.size,denoiserScratch_.ptr,denoiserScratch_.size));}
        OptixDenoiserParams parameters{};parameters.blendFactor=0;
        OptixDenoiserGuideLayer guides{};guides.albedo=image(albedo_.ptr);guides.normal=image(normal_.ptr);
        OptixDenoiserLayer layer{};layer.input=image(color_.ptr);layer.output=image(denoised_.ptr);layer.type=OPTIX_DENOISER_AOV_TYPE_BEAUTY;
        OPTIX(optixDenoiserInvoke(denoiser_,stream_,&parameters,denoiserState_.ptr,denoiserState_.size,&guides,&layer,1,0,0,denoiserScratch_.ptr,denoiserScratch_.size));
        CUDA(cuStreamSynchronize(stream_));denoisedSample_=samples_;denoisedValid_=true;
    }
    void unregisterInternal(){if(output_){CUDA(cuGraphicsUnregisterResource(output_));output_=nullptr;}outputId_=0;outputBytes_=0;}
    void cleanup() noexcept {
        if(!context_)return;CUcontext popped=nullptr;bool pushed=cuCtxPushCurrent(context_)==CUDA_SUCCESS;
        if(pushed){if(stream_)cuStreamSynchronize(stream_);if(output_)cuGraphicsUnregisterResource(output_);output_=nullptr;
            if(denoiser_)optixDenoiserDestroy(denoiser_);denoiser_=nullptr;
            meshes_.clear();order_.clear();
            for(Buffer* buffer:{&raygenRecord_,&missRecords_,&hitRecords_,&instances_,&ias_,&launchParams_,&lights_,&emitters_,&emitterMeshes_,&color_,&albedo_,&normal_,&denoised_,&denoiserState_,&denoiserScratch_})buffer->clear();
            if(pipeline_)optixPipelineDestroy(pipeline_);pipeline_=nullptr;
            for(OptixProgramGroup group:{raygen_,miss_,shadowMiss_,hit_,shadowHit_})if(group)optixProgramGroupDestroy(group);
            raygen_=miss_=shadowMiss_=hit_=shadowHit_=nullptr;if(module_)optixModuleDestroy(module_);module_=nullptr;
            if(optix_)optixDeviceContextDestroy(optix_);optix_=nullptr;if(stream_)cuStreamDestroy(stream_);stream_=nullptr;cuCtxPopCurrent(&popped);
        }
        cuDevicePrimaryCtxRelease(device_);context_=nullptr;closed_=true;
    }
public:
    explicit Renderer(const std::string& path){
        std::ifstream file(path,std::ios::binary);if(!file)throw std::runtime_error("OptiX PTX file is missing: "+path);
        std::string ptx((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
        if(ptx.empty())throw std::runtime_error("OptiX PTX file is empty");
        py::gil_scoped_release release;
        try {
            CUDA(cuInit(0));initOptix();unsigned int count=0;CUdevice devices[16];
            CUDA(cuGLGetDevices(&count,devices,16,CU_GL_DEVICE_LIST_CURRENT_FRAME));
            if(!count)throw std::runtime_error("No CUDA device interoperates with the current OpenGL context");device_=devices[0];
            CUDA(cuDevicePrimaryCtxRetain(&context_,device_));ContextGuard guard(context_);CUDA(cuStreamCreate(&stream_,CU_STREAM_NON_BLOCKING));
            OptixDeviceContextOptions options{};OPTIX(optixDeviceContextCreate(context_,&options,&optix_));
            unsigned int rtCore=0;OPTIX(optixDeviceContextGetProperty(optix_,OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,&rtCore,sizeof(rtCore)));
            if(!rtCore)throw std::runtime_error("The OpenGL GPU has no RT Cores; an NVIDIA RTX GPU is required");
            createPipeline(ptx);
        } catch(...){cleanup();throw;}
    }
    ~Renderer(){cleanup();}
    py::dict syncScene(py::list values,py::dict revisions){
        (void)revisions;auto syncStart=std::chrono::steady_clock::now();
        unsigned int geometryBuilds=0,instanceBuilds=0,materialUploads=0;double gasSeconds=0;
        std::vector<MeshInput> input;input.reserve(values.size());std::unordered_map<std::string,bool> ids;
        for(auto value:values){input.push_back(readMesh(py::cast<py::dict>(value)));if(!ids.emplace(input.back().id,true).second)throw std::invalid_argument("Duplicate mesh id");}
        {
        py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
        bool changed=false,instancesChanged=false,recordsChanged=false;std::vector<std::string> order;order.reserve(input.size());
        for(auto& item:input){order.push_back(item.id);auto found=meshes_.find(item.id);bool isNew=found==meshes_.end();
            if(isNew)found=meshes_.emplace(item.id,std::make_unique<DeviceMesh>()).first;DeviceMesh& mesh=*found->second;
            if(isNew||mesh.geometry_revision!=item.geometry_revision){gasSeconds+=uploadGeometry(mesh,item);++geometryBuilds;instancesChanged=recordsChanged=changed=true;}
            if(isNew||mesh.material_revision!=item.material_revision){uploadMaterial(mesh,item);++materialUploads;recordsChanged=changed=true;}
            if(isNew||mesh.instance_revision!=item.instance_revision||mesh.transform!=item.transform){mesh.transform=item.transform;mesh.instance_revision=item.instance_revision;instancesChanged=changed=true;}
        }
        for(auto it=meshes_.begin();it!=meshes_.end();)if(ids.find(it->first)==ids.end()){it=meshes_.erase(it);instancesChanged=recordsChanged=changed=true;}else ++it;
        if(order!=order_){order_=std::move(order);instancesChanged=recordsChanged=changed=true;}
        if(instancesChanged){buildInstances();++instanceBuilds;}
        if(changed){buildEmitters(input);recordsChanged=true;}if(recordsChanged)updateHitRecords();
        if(changed){samples_=0;denoisedValid_=false;}
        }
        py::dict result;result["geometry_builds"]=geometryBuilds;result["instance_builds"]=instanceBuilds;result["material_uploads"]=materialUploads;
        result["gas_build_seconds"]=gasSeconds;result["scene_sync_seconds"]=std::chrono::duration<double>(std::chrono::steady_clock::now()-syncStart).count();return result;
    }
    py::dict render(py::dict camera,py::dict settings,bool reset){
        std::vector<Light> lightData;LaunchParams params=readCamera(camera,settings,lightData);bool cancelled=false;unsigned int samples=0;size_t freeBytes=0,totalBytes=0;
        {
            py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
            const auto generation=cancellation_.load(std::memory_order_relaxed);resize(params.width,params.height);
            lights_.upload(lightData);params.lights=reinterpret_cast<const Light*>(lights_.ptr);
            params.emitters=reinterpret_cast<const EmissiveTriangle*>(emitters_.ptr);params.emitter_meshes=reinterpret_cast<const HitData*>(emitterMeshes_.ptr);params.emitter_count=emitterCount_;
            if(reset)samples_=0;params.scene=scene_;params.color=reinterpret_cast<float4*>(color_.ptr);params.albedo=reinterpret_cast<float4*>(albedo_.ptr);params.normal=reinterpret_cast<float4*>(normal_.ptr);params.sample=samples_;
            // Short tiles bound cancellation latency and avoid one giant WDDM launch.
            constexpr unsigned int tileRows=32;
            for(unsigned int row=0;row<height_;row+=tileRows){
                if(generation!=cancellation_.load(std::memory_order_relaxed)){cancelled=true;break;}
                params.row_offset=row;CUDA(cuMemcpyHtoDAsync(launchParams_.ptr,&params,sizeof(params),stream_));
                OPTIX(optixLaunch(pipeline_,stream_,launchParams_.ptr,sizeof(params),&sbt_,width_,std::min(tileRows,height_-row),1));CUDA(cuStreamSynchronize(stream_));
            }
            if(generation!=cancellation_.load(std::memory_order_relaxed))cancelled=true;
            if(cancelled)samples_=0;else ++samples_;denoisedValid_=false;samples=samples_;CUDA(cuMemGetInfo(&freeBytes,&totalBytes));
        }
        py::dict result;result["samples"]=samples;result["width"]=params.width;result["height"]=params.height;result["cancelled"]=cancelled;
        result["device_memory_used"]=totalBytes-freeBytes;result["device_memory_total"]=totalBytes;return result;
    }
    void present(unsigned int pbo,unsigned int width,unsigned int height,bool useDenoise){
        py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
        if(!samples_)return;if(width!=width_||height!=height_)throw std::invalid_argument("Presentation dimensions differ from the completed render");
        if(!pbo)throw std::invalid_argument("A nonzero OpenGL pixel unpack buffer is required");
        if(useDenoise)denoise();
        if(outputId_!=pbo){unregisterInternal();CUDA(cuGraphicsGLRegisterBuffer(&output_,pbo,CU_GRAPHICS_REGISTER_FLAGS_WRITE_DISCARD));outputId_=pbo;}
        CUDA(cuGraphicsMapResources(1,&output_,stream_));
        try {CUdeviceptr pointer=0;CUDA(cuGraphicsResourceGetMappedPointer(&pointer,&outputBytes_,output_));
            if(outputBytes_<color_.size)throw std::runtime_error("OpenGL PBO is smaller than the float RGBA image");
            CUDA(cuMemcpyDtoDAsync(pointer,useDenoise?denoised_.ptr:color_.ptr,color_.size,stream_));
            CUDA(cuGraphicsUnmapResources(1,&output_,stream_));CUDA(cuStreamSynchronize(stream_));
        } catch(...){cuGraphicsUnmapResources(1,&output_,stream_);cuStreamSynchronize(stream_);throw;}
    }
    // Diagnostic readback for deterministic smoke tests; GUI output always uses CUDA/GL interop.
    py::array_t<float> readback(bool useDenoise=false){
        std::vector<float> cpu;unsigned int width,height;
        {py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);width=width_;height=height_;
            if(!samples_)throw std::runtime_error("No complete sample is available");if(useDenoise)denoise();cpu.resize(static_cast<size_t>(width)*height*4);
            CUDA(cuMemcpyDtoH(cpu.data(),useDenoise?denoised_.ptr:color_.ptr,cpu.size()*sizeof(float)));}
        py::array_t<float> out({height,width,4u});std::memcpy(out.mutable_data(),cpu.data(),cpu.size()*sizeof(float));return out;
    }
    void unregisterOutput(){py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);if(!context_)return;ContextGuard guard(context_);CUDA(cuStreamSynchronize(stream_));unregisterInternal();}
    void cancel(){cancellation_.fetch_add(1,std::memory_order_relaxed);}
    void close(){cancel();py::gil_scoped_release release;std::lock_guard<std::mutex> lock(mutex_);cleanup();}
};

py::dict probe(){
    struct DeviceInfo{int ordinal;std::string name;unsigned int rtCore;};std::vector<DeviceInfo> devices;std::string reason;int driver=0;
    {
        py::gil_scoped_release release;
        try {CUDA(cuInit(0));CUDA(cuDriverGetVersion(&driver));initOptix();int count=0;CUDA(cuDeviceGetCount(&count));
            for(int i=0;i<count;++i){CUdevice device;CUDA(cuDeviceGet(&device,i));char name[256]{};CUDA(cuDeviceGetName(name,sizeof(name),device));
                CUcontext context=nullptr;CUDA(cuDevicePrimaryCtxRetain(&context,device));OptixDeviceContext optix=nullptr;unsigned int rtCore=0;
                try {ContextGuard guard(context);OptixDeviceContextOptions options{};OPTIX(optixDeviceContextCreate(context,&options,&optix));
                    OPTIX(optixDeviceContextGetProperty(optix,OPTIX_DEVICE_PROPERTY_RTCORE_VERSION,&rtCore,sizeof(rtCore)));optixDeviceContextDestroy(optix);optix=nullptr;
                }catch(...){if(optix)optixDeviceContextDestroy(optix);cuDevicePrimaryCtxRelease(device);throw;}
                cuDevicePrimaryCtxRelease(device);devices.push_back({i,name,rtCore});
            }
            if(std::none_of(devices.begin(),devices.end(),[](const DeviceInfo& device){return device.rtCore>0;}))reason="No NVIDIA GPU with RT Cores is available";
        } catch(const std::exception& error){reason=error.what();}
    }
    py::list list;for(auto& device:devices){py::dict item;item["ordinal"]=device.ordinal;item["name"]=device.name;item["rt_core_version"]=device.rtCore;list.append(item);}
    py::dict result;result["available"]=reason.empty();result["reason"]=reason;result["devices"]=list;result["cuda_driver_version"]=driver;result["optix_version"]=OPTIX_VERSION;
    result["requires_current_gl_context"]=true;return result;
}
PYBIND11_MODULE(_optix,m){
    m.doc()="Optional OptiX 9 hardware path tracer for Batch3D; CUDA/OpenGL interop requires a current compatible context.";
    m.def("probe",&probe);
    py::class_<Renderer>(m,"Renderer").def(py::init<const std::string&>(),py::arg("ptx_path"))
        .def("sync_scene",&Renderer::syncScene,py::arg("meshes"),py::arg("revisions"))
        .def("render",&Renderer::render,py::arg("camera"),py::arg("settings"),py::arg("reset")=false)
        .def("present",&Renderer::present,py::arg("pbo_id"),py::arg("width"),py::arg("height"),py::arg("denoise")=true)
        .def("readback",&Renderer::readback,py::arg("denoise")=false)
        .def("unregister_output",&Renderer::unregisterOutput).def("cancel",&Renderer::cancel).def("close",&Renderer::close);
}
