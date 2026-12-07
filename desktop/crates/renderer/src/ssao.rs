use crate::{
    gl,
    gpu::{alloc_texture, Device, Program, Resource, ResourceKind},
    target::complete,
    Settings,
};
use glam::Mat4;
use std::{ptr, rc::Rc};

struct Attachment {
    fbo: Resource,
    texture: Resource,
}

impl Attachment {
    unsafe fn new(device: &Rc<Device>, w: i32, h: i32, format: u32, channels: u32) -> Self {
        let g = &device.gl;
        let fbo = Resource::new(device, ResourceKind::Fbo);
        g.BindFramebuffer(gl::FRAMEBUFFER, fbo.id);
        let texture = alloc_texture(
            device,
            w,
            h,
            format,
            channels,
            gl::FLOAT,
            ptr::null(),
            gl::NEAREST,
        );
        g.FramebufferTexture2D(
            gl::FRAMEBUFFER,
            gl::COLOR_ATTACHMENT0,
            gl::TEXTURE_2D,
            texture.id,
            0,
        );
        Self { fbo, texture }
    }
}

pub(crate) struct AoTargets {
    surface: Attachment,
    raw: Attachment,
    filtered: Attachment,
}

impl AoTargets {
    // Picking and the AO geometry pass run sequentially at the same resolution.
    // Share their single-sample depth buffer, including when the color pass uses MSAA.
    pub unsafe fn new(
        device: &Rc<Device>,
        w: i32,
        h: i32,
        pick_depth: u32,
    ) -> Result<Self, String> {
        let g = &device.gl;
        let surface = Attachment::new(device, w, h, gl::RGBA32F, gl::RGBA);
        g.FramebufferRenderbuffer(
            gl::FRAMEBUFFER,
            gl::DEPTH_ATTACHMENT,
            gl::RENDERBUFFER,
            pick_depth,
        );
        complete(g, "SSAO geometry")?;
        let raw = Attachment::new(device, w, h, gl::R32F, gl::RED);
        complete(g, "raw SSAO")?;
        let filtered = Attachment::new(device, w, h, gl::R32F, gl::RED);
        complete(g, "filtered SSAO")?;
        Ok(Self {
            surface,
            raw,
            filtered,
        })
    }

    pub unsafe fn begin_geometry(&self, g: &gl::Gl) {
        g.BindFramebuffer(gl::FRAMEBUFFER, self.surface.fbo.id);
        g.Enable(gl::DEPTH_TEST);
        g.DepthMask(gl::TRUE);
        g.ClearDepth(1.);
        g.ClearBufferfv(gl::COLOR, 0, [0.0; 4].as_ptr());
        g.Clear(gl::DEPTH_BUFFER_BIT);
    }

    pub unsafe fn evaluate(
        &self,
        g: &gl::Gl,
        sample: &Program,
        filter: &Program,
        screen: u32,
        projection: Mat4,
        settings: &Settings,
    ) {
        g.Disable(gl::DEPTH_TEST);
        g.Disable(gl::CULL_FACE);
        g.BindVertexArray(screen);
        g.ActiveTexture(gl::TEXTURE0);
        g.BindTexture(gl::TEXTURE_2D, self.surface.texture.id);
        // GLWidget draws vec4(visibility) with source-alpha blending into
        // both cleared R32F targets. This sets the visible strength of its AO.
        g.Enable(gl::BLEND);
        g.BlendFunc(gl::SRC_ALPHA, gl::ONE_MINUS_SRC_ALPHA);
        g.BindFramebuffer(gl::FRAMEBUFFER, self.raw.fbo.id);
        g.ClearBufferfv(gl::COLOR, 0, settings.background.as_ptr());
        sample.bind();
        sample.matrix("projection", projection);
        sample.int("surfaces", 0);
        sample.int("kernelSize", settings.ssao_kernel.clamp(8, 128) as i32);
        sample.float("magnitude", settings.ssao_strength.clamp(1., 1000.));
        g.DrawArrays(gl::TRIANGLES, 0, 3);

        g.BindFramebuffer(gl::FRAMEBUFFER, self.filtered.fbo.id);
        g.ClearBufferfv(gl::COLOR, 0, settings.background.as_ptr());
        g.ActiveTexture(gl::TEXTURE1);
        g.BindTexture(gl::TEXTURE_2D, self.raw.texture.id);
        filter.bind();
        filter.int("surfaces", 0);
        filter.int("rawAO", 1);
        g.DrawArrays(gl::TRIANGLES, 0, 3);
        g.Disable(gl::BLEND);
    }

    pub fn filtered(&self) -> u32 {
        self.filtered.texture.id
    }
}
