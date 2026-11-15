// Batch3D optional OptiX renderer. Shared host/device ABI; no SDK source is vendored.
#pragma once
#include <optix.h>
#include <vector_types.h>
#include <stdint.h>

struct Texture { const uchar4* pixels; int width, height; };
struct Material {
    float4 base_color;
    float metallic, roughness, transmission, ior, cutoff;
    int alpha_mode; // 0 opaque, 1 mask, 2 coverage/blend
    Texture base_texture, mr_texture;
};
struct HitData {
    const float3* vertices;
    const uint3* indices;
    const float3* normals;
    const float4* colors;
    const float2* uv;
    Material material;
};
// color includes intensity. Point irradiance is color / distance^2 in scene-length units.
// A nonzero radius is a two-sided spherical emitter with L = intensity / (pi * radius^2).
struct Light {
    float3 direction, position, color;
    float radius;
    int type; // 0 directional, 1 point / spherical area source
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
    float3 environment;
};
