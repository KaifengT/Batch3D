// Desktop plugin ABI, v3. All inputs are borrowed only for the duration of a call.
// Matrices are row-major. Textures are tightly packed, top-left RGBA8.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#if defined(B3D_OPTIX_EXPORT)
#define B3D_API __declspec(dllexport)
#else
#define B3D_API __declspec(dllimport)
#endif

typedef struct B3dOptix B3dOptix;
typedef struct {
    const uint8_t *rgba;
    uint32_t width, height;
} B3dTexture;
typedef struct {
    float base_color[4], metallic, roughness, glossiness, transmission, ior, alpha_cutoff;
    uint32_t alpha_mode; // 0 opaque, 1 mask, 2 blend
    float emission_color[3], emission_strength;
    uint32_t double_sided;
    uint32_t ignore_vertex_rgb; // explicit base colour overrides RGB from vertices and base texture; retain alpha
    B3dTexture base_texture, mr_texture, emission_texture;
} B3dMaterial;
typedef struct {
    const char *id;
    uint64_t geometry_revision, material_revision, instance_revision;
    const float *positions, *normals, *colors, *uv;
    const uint32_t *indices;
    uint32_t vertices, triangles;
    float transform[16];
    B3dMaterial material;
} B3dMesh;
typedef struct {
    uint32_t width, height, max_bounces, orthographic, flat_shading;
    float inverse_view_projection[16], position[3], environment[3];
} B3dCamera;
typedef struct {
    uint32_t kind; // 0 directional, 1 point, 2 spot, 3 rectangular area
    float direction[3], position[3], color[3], axis_u[3], axis_v[3];
    float intensity, radius, width, height, inner_angle, outer_angle;
    uint32_t two_sided;
} B3dLight;

// Returns 0 on success. Copy last_error on the calling thread before another call.
// The current GL context selects the CUDA device at creation. Present and cleanup
// require that same GL context. Unregister before resizing or deleting the PBO.
B3D_API uint32_t b3d_optix_version(void);
B3D_API const char *b3d_optix_last_error(void);
B3D_API int b3d_optix_create(const uint16_t *ptx_path, B3dOptix **out);
B3D_API int b3d_optix_sync(B3dOptix *, const B3dMesh *, uint32_t count);
B3D_API int b3d_optix_render(B3dOptix *, const B3dCamera *, const B3dLight *,
                             uint32_t count, uint32_t reset, uint32_t *samples);
B3D_API int b3d_optix_present(B3dOptix *, uint32_t pbo, uint32_t width, uint32_t height, uint32_t denoise);
B3D_API int b3d_optix_unregister(B3dOptix *);
B3D_API void b3d_optix_cancel(B3dOptix *);
B3D_API void b3d_optix_destroy(B3dOptix *);
#ifdef __cplusplus
}
#endif
