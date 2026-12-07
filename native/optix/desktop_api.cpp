#include "desktop_api.h"
#include "renderer_core.hpp"

static_assert(sizeof(B3dCamera)==108 && sizeof(B3dLight)==92);
static_assert(sizeof(B3dMaterial)==120 && offsetof(B3dMaterial,glossiness)==24);
static_assert(sizeof(B3dMesh)==264 && offsetof(B3dMesh,material)==144);

struct B3dOptix {
    explicit B3dOptix(const std::filesystem::path& ptx) : renderer(ptx) {}
    batch3d::Renderer renderer;
};

namespace {
using namespace batch3d;
thread_local char last_error[2048]{};

void require(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}
template <class F> int checked(F operation) noexcept {
    try {
        operation();
        last_error[0] = 0;
        return 0;
    } catch (const std::exception& e) {
        snprintf(last_error, sizeof(last_error), "%s", e.what());
    } catch (...) {
        snprintf(last_error, sizeof(last_error), "Unknown OptiX plugin error");
    }
    return -1;
}
float bounded(float v, float lo, float hi) {
    require(std::isfinite(v) && v >= lo && v <= hi, "Invalid scalar in OptiX input");
    return v;
}
float3 vector3(const float (&v)[3]) {
    for (float x : v) require(std::isfinite(x), "Nonfinite vector");
    return {v[0], v[1], v[2]};
}
double dot(float3 a, float3 b) { return double(a.x)*b.x + double(a.y)*b.y + double(a.z)*b.z; }
float3 unit(const float (&v)[3]) {
    float3 n = vector3(v);
    double len = std::sqrt(dot(n,n));
    require(len > 1e-12, "Light direction must be nonzero");
    return {float(n.x/len), float(n.y/len), float(n.z/len)};
}
TextureInput texture(B3dTexture value) {
    if (!value.width && !value.height && !value.rgba) return {};
    require(value.width && value.height && value.width <= 32768 && value.height <= 32768 && value.rgba,
            "Invalid RGBA8 texture");
    TextureInput out;
    out.width = static_cast<int>(value.width);
    out.height = static_cast<int>(value.height);
    out.pixels.resize(size_t(value.width) * value.height);
    std::memcpy(out.pixels.data(), value.rgba, out.pixels.size() * sizeof(uchar4));
    return out;
}
template<class V, int N> void attribute(std::vector<V>& out, const float* data, uint32_t count) {
    static_assert(sizeof(V) == N*sizeof(float));
    if (!data) return;
    require(std::all_of(data, data+size_t(count)*N, [](float x){return std::isfinite(x);}),
            "Nonfinite mesh attribute");
    out.resize(count);
    std::memcpy(out.data(), data, out.size()*sizeof(V));
}
MeshInput mesh(const B3dMesh& source) {
    require(source.id && *source.id && source.positions && source.indices && source.vertices && source.triangles,
            "Mesh needs an id, positions and triangles");
    MeshInput out;
    out.id = source.id;
    out.geometry_revision = std::to_string(source.geometry_revision);
    out.material_revision = std::to_string(source.material_revision);
    out.instance_revision = std::to_string(source.instance_revision);
    attribute<float3,3>(out.vertices,source.positions,source.vertices);
    attribute<float3,3>(out.normals,source.normals,source.vertices);
    attribute<float4,4>(out.colors,source.colors,source.vertices);
    attribute<float2,2>(out.uv,source.uv,source.vertices);
    out.indices.resize(source.triangles);
    static_assert(sizeof(uint3) == sizeof(uint32_t)*3);
    for (size_t i=0;i<size_t(source.triangles)*3;++i)
        require(source.indices[i] < source.vertices, "Mesh index out of range");
    std::memcpy(out.indices.data(),source.indices,out.indices.size()*sizeof(uint3));
    const auto& m = source.transform;
    for (float x : m) require(std::isfinite(x), "Nonfinite mesh transform");
    require(std::abs(m[12]) < 1e-6 && std::abs(m[13]) < 1e-6 && std::abs(m[14]) < 1e-6 && std::abs(m[15]-1) < 1e-6,
            "Mesh transform must be affine and row-major");
    double det = double(m[0])*(double(m[5])*m[10]-double(m[6])*m[9])
               - double(m[1])*(double(m[4])*m[10]-double(m[6])*m[8])
               + double(m[2])*(double(m[4])*m[9]-double(m[5])*m[8]);
    require(std::abs(det) > 1e-20,"Mesh transform is singular");
    std::copy(std::begin(m),std::end(m),out.transform.begin());
    auto& material = out.material;
    const auto& src = source.material;
    for (float x : src.base_color) require(std::isfinite(x), "Nonfinite base color");
    std::memcpy(&material.base_color,src.base_color,sizeof(float)*4);
    material.metallic=bounded(src.metallic,0,1);
    material.roughness=bounded(src.roughness,0,1);
    material.glossiness=bounded(src.glossiness,0,1);
    material.transmission=bounded(src.transmission,0,1);
    material.ior=bounded(src.ior,1,4);
    material.cutoff=bounded(src.alpha_cutoff,0,1);
    require(src.alpha_mode <= 2,"Unknown alpha mode");
    material.alpha_mode=src.alpha_mode;
    float strength=bounded(src.emission_strength,0,std::numeric_limits<float>::max());
    material.emission={bounded(src.emission_color[0],0,1)*strength,
                       bounded(src.emission_color[1],0,1)*strength,
                       bounded(src.emission_color[2],0,1)*strength};
    material.double_sided=src.double_sided != 0;
    material.ignore_vertex_rgb=src.ignore_vertex_rgb != 0;
    out.base_texture=texture(src.base_texture);
    out.mr_texture=texture(src.mr_texture);
    out.emission_texture=texture(src.emission_texture);
    return out;
}
LaunchParams camera(const B3dCamera& src) {
    LaunchParams p{};
    require(src.width && src.height && src.width<=16384 && src.height<=16384,"Invalid render dimensions");
    require(src.max_bounces>=1 && src.max_bounces<=64,"Maximum bounces must be in 1..64");
    p.width=src.width; p.height=src.height; p.max_bounces=src.max_bounces;
    p.orthographic=src.orthographic!=0; p.flat_shading=src.flat_shading!=0;
    for (float x:src.inverse_view_projection) require(std::isfinite(x),"Nonfinite inverse view-projection");
    std::copy_n(src.inverse_view_projection,16,p.inverse_view_projection);
    p.position=vector3(src.position); p.environment=vector3(src.environment);
    for (float x:src.environment) require(x>=0,"Negative environment radiance");
    return p;
}
Light light(const B3dLight& src) {
    constexpr double pi=3.14159265358979323846;
    const float max=std::numeric_limits<float>::max();
    require(src.kind<=LIGHT_AREA,"Unknown light type");
    Light l{}; l.type=src.kind;
    const auto c=vector3(src.color);
    float intensity=bounded(src.intensity,0,max);
    for(float x:src.color) require(x>=0 && double(x)*intensity<=max,"Invalid light radiance");
    l.color={c.x*intensity,c.y*intensity,c.z*intensity};
    if (l.type!=LIGHT_DIRECTIONAL) l.position=vector3(src.position);
    if (l.type!=LIGHT_POINT) l.direction=unit(src.direction);
    double power=1;
    if (l.type==LIGHT_POINT) {
        l.radius=bounded(src.radius,0,max); power=4*pi;
    } else if (l.type==LIGHT_SPOT) {
        require(src.inner_angle>=0 && src.inner_angle<=src.outer_angle && src.outer_angle>0 && src.outer_angle<90,
                "Invalid spot cone angles");
        double inner=std::cos(src.inner_angle*pi/180), outer=std::cos(src.outer_angle*pi/180);
        l.cos_inner=float(inner); l.cos_outer=float(outer);
        power=2*pi*((1-inner)+0.5*(inner-outer));
    } else if (l.type==LIGHT_AREA) {
        l.axis_u=unit(src.axis_u); l.axis_v=unit(src.axis_v);
        require(std::abs(dot(l.axis_u,l.axis_v))<=1e-4 && std::abs(dot(l.axis_u,l.direction))<=1e-4 &&
                std::abs(dot(l.axis_v,l.direction))<=1e-4,"Area light axes must be perpendicular");
        l.width=bounded(src.width,0,max); l.height=bounded(src.height,0,max);
        const double area=double(l.width)*l.height;
        require(area>=std::numeric_limits<float>::min() && area<=max,"Invalid area light dimensions");
        l.two_sided=src.two_sided!=0;
        power=pi*area*(l.two_sided ? 2 : 1);
    }
    l.selection_probability=(.2126*l.color.x+.7152*l.color.y+.0722*l.color.z)*power;
    return l;
}
}
extern "C" {
uint32_t b3d_optix_version() {return 3;}
const char* b3d_optix_last_error() {return last_error;}
int b3d_optix_create(const uint16_t* path,B3dOptix** out) {
    return checked([&]{
        require(out,"Null output handle");
        *out=nullptr;
        require(path && *path,"Missing PTX path");
        std::wstring wide;
        while(*path) wide.push_back(wchar_t(*path++));
        *out=new B3dOptix(std::filesystem::path(wide));
    });
}
int b3d_optix_sync(B3dOptix* h,const B3dMesh* src,uint32_t count) {
    return checked([&]{
        require(h && (src || !count) && count<=0x800000,"Invalid scene input");
        std::vector<batch3d::MeshInput> input; input.reserve(count);
        for(uint32_t i=0;i<count;++i) input.push_back(mesh(src[i]));
        h->renderer.syncScene(input);
    });
}
int b3d_optix_render(B3dOptix* h,const B3dCamera* cam,const B3dLight* src,uint32_t count,uint32_t reset,uint32_t* samples) {
    return checked([&]{
        require(h && cam && samples && (src || !count),"Invalid render arguments");
        auto p=camera(*cam);
        std::vector<Light> lights; lights.reserve(count);
        double power=0,cdf=0;
        for(uint32_t i=0;i<count;++i){lights.push_back(light(src[i]));power+=lights.back().selection_probability;}
        if(power>0) {
            for(auto& l:lights){l.selection_probability/=power; cdf+=l.selection_probability; l.selection_cdf=cdf;}
            lights.back().selection_cdf=1; p.light_count=count;
        } else lights.clear();
        *samples=h->renderer.render(p,lights,reset!=0).samples;
    });
}
int b3d_optix_present(B3dOptix* h,uint32_t pbo,uint32_t w,uint32_t height,uint32_t denoise) {
    return checked([&]{require(h,"Null OptiX handle"); h->renderer.present(pbo,w,height,denoise!=0);});
}
int b3d_optix_unregister(B3dOptix* h) {
    return checked([&]{require(h,"Null OptiX handle"); h->renderer.unregisterOutput();});
}
void b3d_optix_cancel(B3dOptix* h) {if(h) h->renderer.cancel();}
void b3d_optix_destroy(B3dOptix* h) {delete h;}
}
