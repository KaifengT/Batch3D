use crate::{
    gl,
    gpu::{alloc_texture, Device, Resource, ResourceKind},
};
use std::{ptr, rc::Rc};

const COLORS: [(u32, u32, u32); 3] = [
    (gl::RGBA8, gl::RGBA, gl::UNSIGNED_BYTE),
    (gl::RGBA16F, gl::RGBA, gl::FLOAT),
    (gl::R16F, gl::RED, gl::FLOAT),
];
pub(crate) const BUFFERS: [u32; 3] = [
    gl::COLOR_ATTACHMENT0,
    gl::COLOR_ATTACHMENT1,
    gl::COLOR_ATTACHMENT2,
];

pub(crate) struct Targets {
    pub w: i32,
    pub h: i32,
    pub samples: u32,
    pub resolve: Resource,
    pub surfaces: Vec<Resource>,
    pub multisample: Option<Resource>,
    _storage: Vec<Resource>,
    pub final_fbo: Resource,
    pub pick_fbo: Resource,
    pub pick_color: Resource,
    pub pick_depth: u32,
    pub ao: Option<crate::ssao::AoTargets>,
}
pub(crate) unsafe fn complete(g: &gl::Gl, name: &str) -> Result<(), String> {
    let status = g.CheckFramebufferStatus(gl::FRAMEBUFFER);
    if status != gl::FRAMEBUFFER_COMPLETE {
        return Err(format!("{name} framebuffer incomplete (0x{status:x})"));
    }
    Ok(())
}
impl Targets {
    pub unsafe fn new(d: &Rc<Device>, w: i32, h: i32, samples: u32) -> Result<Self, String> {
        let g = &d.gl;
        let mut max = 0;
        g.GetIntegerv(gl::MAX_TEXTURE_SIZE, &mut max);
        if w <= 0 || h <= 0 || w > max || h > max || (w as u64) * (h as u64) > i32::MAX as u64 / 16
        {
            return Err(format!("Unsupported viewport size {w} × {h}"));
        }
        let resolve = Resource::new(d, ResourceKind::Fbo);
        g.BindFramebuffer(gl::FRAMEBUFFER, resolve.id);
        let mut surfaces = vec![];
        let mut storage = vec![];
        for (i, (internal, external, ty)) in COLORS.iter().copied().enumerate() {
            let tex = alloc_texture(d, w, h, internal, external, ty, ptr::null(), gl::NEAREST);
            g.FramebufferTexture2D(gl::FRAMEBUFFER, BUFFERS[i], gl::TEXTURE_2D, tex.id, 0);
            surfaces.push(tex);
        }
        let mut renderbuffer = |target, format, n: u32| {
            let rb = Resource::new(d, ResourceKind::Renderbuffer);
            g.BindRenderbuffer(gl::RENDERBUFFER, rb.id);
            if n > 1 {
                g.RenderbufferStorageMultisample(gl::RENDERBUFFER, n as i32, format, w, h)
            } else {
                g.RenderbufferStorage(gl::RENDERBUFFER, format, w, h)
            }
            g.FramebufferRenderbuffer(gl::FRAMEBUFFER, target, gl::RENDERBUFFER, rb.id);
            let id = rb.id;
            storage.push(rb);
            id
        };
        if samples == 1 {
            renderbuffer(gl::DEPTH_ATTACHMENT, gl::DEPTH_COMPONENT24, 0);
        }
        g.DrawBuffers(3, BUFFERS.as_ptr());
        complete(g, "scene")?;
        let multisample = if samples > 1 {
            let fb = Resource::new(d, ResourceKind::Fbo);
            g.BindFramebuffer(gl::FRAMEBUFFER, fb.id);
            for (i, (fmt, _, _)) in COLORS.iter().enumerate() {
                renderbuffer(BUFFERS[i], *fmt, samples);
            }
            renderbuffer(gl::DEPTH_ATTACHMENT, gl::DEPTH_COMPONENT24, samples);
            g.DrawBuffers(3, BUFFERS.as_ptr());
            complete(g, "multisample")?;
            Some(fb)
        } else {
            None
        };
        let final_fbo = Resource::new(d, ResourceKind::Fbo);
        g.BindFramebuffer(gl::FRAMEBUFFER, final_fbo.id);
        renderbuffer(gl::COLOR_ATTACHMENT0, gl::RGBA8, 0);
        complete(g, "final")?;
        let pick_fbo = Resource::new(d, ResourceKind::Fbo);
        g.BindFramebuffer(gl::FRAMEBUFFER, pick_fbo.id);
        let pick_color = alloc_texture(
            d,
            w,
            h,
            gl::RGBA8,
            gl::RGBA,
            gl::UNSIGNED_BYTE,
            ptr::null(),
            gl::NEAREST,
        );
        g.FramebufferTexture2D(
            gl::FRAMEBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::TEXTURE_2D,
            pick_color.id,
            0,
        );
        let pick_depth = renderbuffer(gl::DEPTH_ATTACHMENT, gl::DEPTH_COMPONENT24, 0);
        complete(g, "pick")?;
        d.check("allocate framebuffers")?;
        Ok(Self {
            w,
            h,
            samples,
            resolve,
            surfaces,
            multisample,
            _storage: storage,
            final_fbo,
            pick_fbo,
            pick_color,
            pick_depth,
            ao: None,
        })
    }
    pub unsafe fn begin(&self, g: &gl::Gl, bg: [f32; 4]) {
        g.BindFramebuffer(
            gl::FRAMEBUFFER,
            self.multisample.as_ref().unwrap_or(&self.resolve).id,
        );
        g.Viewport(0, 0, self.w, self.h);
        g.DrawBuffers(3, BUFFERS.as_ptr());
        g.DepthMask(gl::TRUE);
        g.ClearDepth(1.);
        let bg = [bg[0] * bg[3], bg[1] * bg[3], bg[2] * bg[3], bg[3]];
        g.ClearBufferfv(gl::COLOR, 0, bg.as_ptr());
        g.ClearBufferfv(gl::COLOR, 1, [0f32; 4].as_ptr());
        g.ClearBufferfv(gl::COLOR, 2, [1f32; 4].as_ptr());
        g.Clear(gl::DEPTH_BUFFER_BIT);
    }
    pub unsafe fn resolve(&self, g: &gl::Gl) {
        if let Some(ms) = &self.multisample {
            g.BindFramebuffer(gl::READ_FRAMEBUFFER, ms.id);
            g.BindFramebuffer(gl::DRAW_FRAMEBUFFER, self.resolve.id);
            for b in BUFFERS {
                g.ReadBuffer(b);
                g.DrawBuffer(b);
                g.BlitFramebuffer(
                    0,
                    0,
                    self.w,
                    self.h,
                    0,
                    0,
                    self.w,
                    self.h,
                    gl::COLOR_BUFFER_BIT,
                    gl::NEAREST,
                );
            }
        }
    }
    pub unsafe fn read(&self, g: &gl::Gl) -> Vec<u8> {
        let stride = self.w as usize * 4;
        let mut result = vec![0u8; stride * self.h as usize];
        g.BindFramebuffer(gl::READ_FRAMEBUFFER, self.final_fbo.id);
        g.ReadBuffer(gl::COLOR_ATTACHMENT0);
        g.PixelStorei(gl::PACK_ALIGNMENT, 1);
        g.ReadPixels(
            0,
            0,
            self.w,
            self.h,
            gl::BGRA,
            gl::UNSIGNED_BYTE,
            result.as_mut_ptr().cast(),
        );
        for y in 0..self.h as usize / 2 {
            let dst = (self.h as usize - 1 - y) * stride;
            let (top, bottom) = result.split_at_mut(dst);
            top[y * stride..(y + 1) * stride].swap_with_slice(&mut bottom[..stride]);
        }
        result
    }
}
