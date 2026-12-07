// Exercise the exact desktop ABI and CUDA/GL handoff in a hidden, Qt-free WGL window.
#include <windows.h>
#include <GL/gl.h>
#include "desktop_api.h"
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
void check(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}
void ok(int code) { check(code == 0, b3d_optix_last_error()); }
template<class Function> Function gl(const char* name) {
    auto proc = wglGetProcAddress(name);
    check(reinterpret_cast<uintptr_t>(proc)>3 && proc!=reinterpret_cast<PROC>(-1),"Missing PBO entry point");
    return reinterpret_cast<Function>(proc);
}
struct Context {
    HWND window{};
    HDC dc{};
    HGLRC rc{};
    ~Context() {
        wglMakeCurrent(nullptr,nullptr);
        if(rc) wglDeleteContext(rc);
        if(dc) ReleaseDC(window,dc);
        if(window) DestroyWindow(window);
    }
    void open() {
        WNDCLASSW cls{};
        cls.style=CS_OWNDC; cls.lpfnWndProc=DefWindowProcW;
        cls.hInstance=GetModuleHandleW(nullptr); cls.lpszClassName=L"Batch3dRtAbiSmoke";
        check(RegisterClassW(&cls)!=0,"RegisterClass failed");
        window=CreateWindowW(cls.lpszClassName,L"",WS_POPUP,0,0,64,64,nullptr,nullptr,cls.hInstance,nullptr);
        check(window!=nullptr,"CreateWindow failed");
        dc=GetDC(window);
        PIXELFORMATDESCRIPTOR fmt{}; fmt.nSize=sizeof(fmt); fmt.nVersion=1;
        fmt.dwFlags=PFD_DRAW_TO_WINDOW|PFD_SUPPORT_OPENGL|PFD_DOUBLEBUFFER;
        fmt.iPixelType=PFD_TYPE_RGBA; fmt.cColorBits=32; fmt.cDepthBits=24;
        auto chosen=ChoosePixelFormat(dc,&fmt);
        check(chosen && SetPixelFormat(dc,chosen,&fmt),"SetPixelFormat failed");
        rc=wglCreateContext(dc);
        check(rc && wglMakeCurrent(dc,rc),"Creating WGL context failed");
    }
};
struct Backend {
    B3dOptix* h{};
    ~Backend(){b3d_optix_destroy(h);}
};
}
int wmain(int argc,wchar_t** argv) {
    try {
        check(argc==2,"Expected PTX path");
        Context context; context.open();
        std::printf("GL renderer: %s\n", glGetString(GL_RENDERER));
        check(b3d_optix_version()==3,"Incompatible ABI");
        Backend backend;
        ok(b3d_optix_create(reinterpret_cast<const uint16_t*>(argv[1]),&backend.h));
        auto generate=gl<void(APIENTRY*)(GLsizei,GLuint*)>("glGenBuffers");
        auto bind=gl<void(APIENTRY*)(GLenum,GLuint)>("glBindBuffer");
        auto allocate=gl<void(APIENTRY*)(GLenum,intptr_t,const void*,GLenum)>("glBufferData");
        auto read=gl<void(APIENTRY*)(GLenum,intptr_t,intptr_t,void*)>("glGetBufferSubData");
        auto erase=gl<void(APIENTRY*)(GLsizei,const GLuint*)>("glDeleteBuffers");
        constexpr GLenum unpack=0x88EC, stream=0x88E0;
        constexpr int side=64;
        std::vector<float> rgba(side*side*4);
        GLuint pbo=0; generate(1,&pbo); bind(unpack,pbo);
        allocate(unpack,rgba.size()*sizeof(float),nullptr,stream);
        bind(unpack,0);
        float vertices[]={-0.8f,-0.8f,0,0.8f,-0.8f,0,0,0.8f,0};
        float texcoords[]={0,0,1,0,.5f,1};
        float vertex_colors[]={1,0,0,0.75f, 1,0,0,0.75f, 1,0,0,0.75f};
        uint32_t indices[]={0,1,2};
        B3dMesh mesh{};
        mesh.id="triangle"; mesh.vertices=3; mesh.triangles=1;
        mesh.positions=vertices; mesh.indices=indices; mesh.uv=texcoords; mesh.colors=vertex_colors;
        mesh.material.ior=1.5f; mesh.material.roughness=.5f; mesh.material.glossiness=1;
        mesh.material.base_color[3]=1; mesh.material.double_sided=1;
        mesh.material.emission_color[0]=1; mesh.material.emission_strength=2;
        B3dCamera camera{};
        for(int i=0;i<4;++i) camera.inverse_view_projection[i*5]=mesh.transform[i*5]=1;
        camera.width=camera.height=side; camera.max_bounces=2; camera.orthographic=1;
        ok(b3d_optix_sync(backend.h,&mesh,1));
        uint32_t samples=0;
        for(uint32_t frame=1;frame<=2;++frame) {
            ok(b3d_optix_render(backend.h,&camera,nullptr,0,frame==1,&samples));
            check(samples==frame,"Progressive sample count mismatch");
        }
        auto fetch=[&](bool denoise){
            ok(b3d_optix_present(backend.h,pbo,side,side,denoise));
            bind(unpack,pbo); read(unpack,0,rgba.size()*sizeof(float),rgba.data()); bind(unpack,0);
            check(glGetError()==GL_NO_ERROR,"GL PBO readback failed");
            for(float x:rgba) check(std::isfinite(x),"Nonfinite output");
        };
        fetch(false);
        size_t center=(side/2*side+side/2)*4;
        check(rgba[center]>1.9f && rgba[center+1]<.01f && rgba[center+3]>.99f,"Emissive triangle missing");
        check(rgba[3]==0,"Miss must remain transparent");
        auto intensity=rgba[center];
        fetch(true);
        mesh.material.emission_strength=0;
        mesh.material.ignore_vertex_rgb=1;
        uint8_t texel[]={255,0,0,255};
        mesh.material.base_texture={texel,1,1};
        mesh.material.base_color[0]=mesh.material.base_color[1]=mesh.material.base_color[2]=1;
        ++mesh.material_revision;
        ok(b3d_optix_sync(backend.h,&mesh,1));
        B3dLight lamp{};
        lamp.position[2]=-1;
        lamp.direction[2]=1;
        lamp.axis_u[0]=1; lamp.axis_v[1]=1;
        lamp.width=lamp.height=.5f;
        lamp.inner_angle=15; lamp.outer_angle=30;
        lamp.color[0]=lamp.color[1]=lamp.color[2]=1; lamp.intensity=1;
        for(uint32_t kind=0;kind<4;++kind) {
            lamp.kind=kind;
            ok(b3d_optix_render(backend.h,&camera,&lamp,1,1,&samples));
            fetch(false);
            check(rgba[center]>.001f && rgba[center+1]>.001f && samples==1,"Light produced no direct radiance");
        }
        // One point light, one bounce, and zero environment isolate the material's direct highlight.
        lamp.kind=1;
        camera.max_bounces=1;
        auto highlight=[&](float glossiness){
            mesh.material.glossiness=glossiness;
            ++mesh.material_revision;
            ok(b3d_optix_sync(backend.h,&mesh,1));
            ok(b3d_optix_render(backend.h,&camera,&lamp,1,1,&samples));
            fetch(false);
            return rgba[center];
        };
        mesh.material.base_color[0]=0;
        float strong=highlight(1);
        check(strong>.001f && highlight(0)<1.e-6f,"Dielectric highlight must turn off at zero glossiness");
        check(std::abs(highlight(.1f)-strong*.1f)<1.e-5f,"Dielectric highlight must follow glossiness");
        mesh.material.roughness=1;
        check(highlight(1)<strong*.5f,"Roughness must still spread the highlight");
        mesh.material.roughness=.5f;
        mesh.material.base_color[0]=1;
        mesh.material.metallic=1;
        float metal=highlight(1);
        check(metal>.001f && std::abs(highlight(0)-metal)<1.e-5f,"Glossiness changed metal reflection");
        mesh.material.metallic=0;
        mesh.material.transmission=1;
        float glass=highlight(1);
        check(glass>.001f && std::abs(highlight(0)-glass)<1.e-5f,"Glossiness changed glass Fresnel reflection");
        mesh.material.transmission=0;
        mesh.material.alpha_mode=1; mesh.material.alpha_cutoff=.8f;
        ++mesh.material_revision;
        ok(b3d_optix_sync(backend.h,&mesh,1));
        ok(b3d_optix_render(backend.h,&camera,&lamp,1,1,&samples));
        fetch(false);
        check(rgba[center+3]==0,"RGB override must preserve vertex alpha");
        texel[3]=0;
        mesh.material.alpha_mode=1; mesh.material.alpha_cutoff=.5f;
        ++mesh.material_revision;
        ok(b3d_optix_sync(backend.h,&mesh,1));
        ok(b3d_optix_render(backend.h,&camera,&lamp,1,1,&samples));
        fetch(false);
        check(rgba[center+3]==0,"Alpha-masked texture must reveal background");
        ok(b3d_optix_sync(backend.h,nullptr,0));
        ok(b3d_optix_render(backend.h,&camera,nullptr,0,1,&samples));
        fetch(false);
        check(rgba[center+3]==0 && samples==1,"Scene clear/reset failed");
        ok(b3d_optix_unregister(backend.h)); erase(1,&pbo);
        std::printf("PASS: two samples, center red %.3f, denoised, four lights, alpha mask, reset and cleared\n",intensity);
        return 0;
    } catch(const std::exception& e){
        std::fprintf(stderr,"%s\n",e.what());return 1;
    }
}
