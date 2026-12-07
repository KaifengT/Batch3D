/* The context stays current on the render worker. All visible surfaces are
   drawn by OssereinUI, including menus placed over the viewport. */
#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <GL/gl.h>
typedef struct { HWND win; HDC dc; HGLRC rc; HMODULE dll; } Host;
typedef HGLRC (WINAPI *CreateProfile)(HDC, HGLRC, const int *);
void b3d_context_close(void *ptr) {
    Host *h = ptr;
    if (!h) return;
    if (h->rc) {
        if (wglGetCurrentContext() == h->rc) wglMakeCurrent(NULL, NULL);
        wglDeleteContext(h->rc);
    }
    if (h->dc) ReleaseDC(h->win, h->dc);
    if (h->win) DestroyWindow(h->win);
    free(h);
}
void *b3d_context_proc(void *ptr, const char *name) {
    PROC p = wglGetProcAddress(name);
    if ((uintptr_t)p <= 3 || (intptr_t)p == -1)
        p = GetProcAddress(((Host *)ptr)->dll, name);
    return (void *)p;
}
void *b3d_context_open(char *error, size_t length) {
    Host *h = calloc(1, sizeof(*h));
    if (!h) return NULL;
    const char *stage = "register hidden OpenGL window";
    WNDCLASSW wc = {0};
    wc.style = CS_OWNDC;
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(NULL);
    wc.lpszClassName = L"Batch3DOffscreenGL";
    if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) goto fail;
    stage = "create hidden OpenGL window";
    h->win = CreateWindowExW(0, wc.lpszClassName, L"", WS_POPUP, 0,0,1,1,
                              NULL,NULL,wc.hInstance,NULL);
    if (!h->win || !(h->dc = GetDC(h->win))) goto fail;
    PIXELFORMATDESCRIPTOR pf = {0};
    pf.nSize = sizeof(pf); pf.nVersion = 1;
    pf.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pf.iPixelType = PFD_TYPE_RGBA; pf.cColorBits = 32; pf.cDepthBits = 24;
    stage = "set WGL pixel format";
    int format = ChoosePixelFormat(h->dc, &pf);
    if (!format || !SetPixelFormat(h->dc,format,&pf)) goto fail;
    stage = "create WGL bootstrap context";
    h->rc = wglCreateContext(h->dc);
    if (!h->rc || !wglMakeCurrent(h->dc,h->rc)) goto fail;
    stage = "create desktop OpenGL 4.1 core context";
    h->dll = GetModuleHandleW(L"opengl32.dll");
    CreateProfile create = (CreateProfile)b3d_context_proc(h,"wglCreateContextAttribsARB");
    if (!create) goto fail;
    const int attribs[] = {0x2091,4,0x2092,1,0x9126,1,0};
    HGLRC core = create(h->dc,NULL,attribs);
    if (!core) goto fail;
    if (!wglMakeCurrent(h->dc,core)) { wglDeleteContext(core); goto fail; }
    wglDeleteContext(h->rc); h->rc = core;
    return h;
fail:
    snprintf(error,length,"%s failed (Win32 %lu)",stage,(unsigned long)GetLastError());
    b3d_context_close(h);
    return NULL;
}
#elif defined(__APPLE__)
#include <OpenGL/OpenGL.h>
#include <dlfcn.h>
void *b3d_context_proc(void *ptr, const char *name) {
    (void)ptr; return dlsym(RTLD_DEFAULT,name);
}
void b3d_context_close(void *ptr) {
    if (CGLGetCurrentContext() == ptr) CGLSetCurrentContext(NULL);
    CGLReleaseContext((CGLContextObj)ptr);
}
void *b3d_context_open(char *error, size_t length) {
    CGLPixelFormatAttribute attrs[] = {kCGLPFAOpenGLProfile,
        (CGLPixelFormatAttribute)kCGLOGLPVersion_4_1_Core,kCGLPFAAccelerated,
        kCGLPFAAllowOfflineRenderers,(CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format = NULL; CGLContextObj context = NULL; GLint count = 0;
    CGLError err = CGLChoosePixelFormat(attrs,&format,&count);
    if (!err && format) err = CGLCreateContext(format,NULL,&context);
    if (format) CGLReleasePixelFormat(format);
    if (!err && context) err = CGLSetCurrentContext(context);
    if (err || !context) {
        snprintf(error,length,"CGL OpenGL 4.1: %s",CGLErrorString(err));
        if (context) CGLReleaseContext(context);
        return NULL;
    }
    return context;
}
#else
void *b3d_context_open(char *error, size_t n) {
    snprintf(error,n,"Batch3D offscreen OpenGL requires Windows or macOS"); return NULL;
}
void b3d_context_close(void *p) { (void)p; }
void *b3d_context_proc(void *p, const char *n) { (void)p; (void)n; return NULL; }
#endif
