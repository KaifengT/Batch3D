// Batch3D optional OptiX renderer. Shared host/device ABI; no SDK source is vendored.
#pragma once
#include <optix.h>
#include <vector_types.h>
#include <stdint.h>

struct Texture { const uchar4* pixels; int width, height; };
struct Material {
    float4 base_color;
    float metallic, roughness, glossiness, transmission, ior, cutoff;
    int alpha_mode; // 0 opaque, 1 mask, 2 coverage/blend
    float3 emission; // emission_color * emission_strength, linear radiance
    int double_sided; // emission only; closed dielectric interfaces remain traceable
    int ignore_vertex_rgb; // use material RGB, with source vertex and texture alpha
    Texture base_texture, mr_texture, emission_texture;
};
struct HitData {
    const float3* vertices;
    const uint3* indices;
    const float3* normals;
    const float4* colors;
    const float2* uv;
    Material material;
    unsigned int emitter_offset; // first primitive in the emitter table, or UINT_MAX
};
struct EmissiveTriangle {
    float3 a, b, c, normal; // world-space geometry; normal follows the instance orientation
    float area;
    unsigned int mesh_index, primitive_index;
    double selection_cdf, selection_probability;
};
// color includes intensity. Point irradiance is color / distance^2 in scene-length units.
// A nonzero point radius is a two-sided sphere with L = intensity / (pi * radius^2).
// Spot color is peak radiant intensity; rectangle color is emitted radiance.
enum LightType { LIGHT_DIRECTIONAL=0, LIGHT_POINT=1, LIGHT_SPOT=2, LIGHT_AREA=3 };
struct Light {
    float3 direction, position, color, axis_u, axis_v;
    float radius, width, height, cos_inner, cos_outer;
    int type, two_sided;
    double selection_cdf, selection_probability;
};
struct LaunchParams {
    OptixTraversableHandle scene;
    float4* color;
    float4* albedo;
    float4* normal;
    unsigned int width, height, row_offset, sample, max_bounces;
    float inverse_view_projection[16]; // row-major, OpenGL NDC z = -1..1
    float3 position;
    int orthographic, flat_shading;
    const Light* lights;
    unsigned int light_count;
    const EmissiveTriangle* emitters;
    const HitData* emitter_meshes;
    unsigned int emitter_count;
    float3 environment;
};
