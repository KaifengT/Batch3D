#pragma once
#include <filesystem>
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
namespace batch3d {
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

struct SyncStats {
    unsigned int geometry, instances, materials;
    double gas_seconds, sync_seconds;
};
struct RenderStats {
    unsigned int samples, width, height;
    bool cancelled;
    size_t used_bytes, total_bytes;
};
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
    explicit Renderer(const std::filesystem::path& path){
        std::ifstream file(path,std::ios::binary);if(!file)throw std::runtime_error("OptiX PTX file is missing: "+path.u8string());
        std::string ptx((std::istreambuf_iterator<char>(file)),std::istreambuf_iterator<char>());
        if(ptx.empty())throw std::runtime_error("OptiX PTX file is empty");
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
    SyncStats syncScene(const std::vector<MeshInput>& input){
        auto syncStart=std::chrono::steady_clock::now();
        unsigned int geometryBuilds=0,instanceBuilds=0,materialUploads=0;double gasSeconds=0;

        std::unordered_map<std::string,bool> ids;
        for (const auto& mesh : input)
            if (!ids.emplace(mesh.id, true).second) throw std::invalid_argument("Duplicate mesh id");
        {
        std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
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
        return {geometryBuilds,instanceBuilds,materialUploads,gasSeconds,std::chrono::duration<double>(std::chrono::steady_clock::now()-syncStart).count()};
    }
    RenderStats render(LaunchParams params,const std::vector<Light>& lightData,bool reset){
        bool cancelled=false;unsigned int samples=0;size_t freeBytes=0,totalBytes=0;
        {
            std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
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
        return {samples,params.width,params.height,cancelled,totalBytes-freeBytes,totalBytes};
    }
    void present(unsigned int pbo,unsigned int width,unsigned int height,bool useDenoise){
        std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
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

    std::vector<float> readback(bool useDenoise, unsigned int& width, unsigned int& height){
        std::lock_guard<std::mutex> lock(mutex_);requireOpen();ContextGuard guard(context_);
        if (!samples_) throw std::runtime_error("No complete sample is available");
        if (useDenoise) denoise();
        width=width_;height=height_;
        std::vector<float> pixels(static_cast<size_t>(width)*height*4);
        CUDA(cuMemcpyDtoH(pixels.data(),useDenoise?denoised_.ptr:color_.ptr,pixels.size()*sizeof(float)));
        return pixels;
    }
    void unregisterOutput(){std::lock_guard<std::mutex> lock(mutex_);if(!context_)return;ContextGuard guard(context_);CUDA(cuStreamSynchronize(stream_));unregisterInternal();}
    void cancel(){cancellation_.fetch_add(1,std::memory_order_relaxed);}
    void close(){cancel();std::lock_guard<std::mutex> lock(mutex_);cleanup();}
};
}
