use crate::{
    gl,
    gpu::{Resource, ResourceKind},
    target::{complete, Targets},
    Kind, LineArrows, RenderMode, Renderer,
};
use glam::Mat4;

pub(crate) struct DisplayedView {
    pub vp: Mat4,
    pub view: Mat4,
    pub eye: [f32; 3],
    pub observing: bool,
    pub force_double_sided: bool,
    pub arrows: Option<LineArrows>,
    pub far: f32,
    pub crop: Option<[u32; 4]>,
}

pub struct DepthImage {
    pub width: u32,
    pub height: u32,
    /// Top-down camera-space depth in scene units, saturated to 16 bits.
    pub pixels: Vec<u16>,
}

impl Renderer {
    pub(crate) unsafe fn render_selection_mask(
        &self,
        targets: &Targets,
        view: &DisplayedView,
    ) -> bool {
        if self.selection.is_empty()
            || !self
                .objects
                .iter()
                .any(|o| self.selection.contains(&o.id) && o.visible_in(view.observing))
        {
            return false;
        }

        let g = &self.device.gl;
        g.BindFramebuffer(gl::FRAMEBUFFER, targets.pick_fbo.id);
        g.DrawBuffer(gl::COLOR_ATTACHMENT0);
        g.ClearBufferfv(gl::COLOR, 0, [0f32; 4].as_ptr());
        g.Clear(gl::DEPTH_BUFFER_BIT);
        g.Enable(gl::DEPTH_TEST);
        self.setup_geo(view.vp, view.eye, RenderMode::Color, false);
        self.geo.int("passId", 2);
        // Use the pick coverage and depth rules so other objects hide the outline.
        for (object, geometry) in self.objects.iter().zip(&self.geometry) {
            if object.visible_in(view.observing) {
                let mask = if self.selection.contains(&object.id) {
                    1.
                } else {
                    0.
                };
                self.geo.vec3("pickColor", [mask, 0., 0.]);
                geometry.draw(
                    &self.geo,
                    object,
                    false,
                    view.force_double_sided,
                    view.arrows,
                );
            }
        }
        g.Disable(gl::DEPTH_TEST);
        g.Disable(gl::CULL_FACE);
        true
    }

    pub fn frame_size(&self) -> Option<[u32; 2]> {
        self.last.as_ref()?;
        self.targets.as_ref().map(|t| [t.w as u32, t.h as u32])
    }

    pub fn pick(&self, x: u32, y: u32) -> Option<String> {
        let id = self.pick_pixel(x, y, false)?.0;
        self.objects
            .get(id.checked_sub(1)? as usize)
            .map(|o| o.id.clone())
    }

    pub fn surface_point(&self, x: u32, y: u32) -> Option<[f32; 3]> {
        let last = self.last.as_ref()?;
        if last.observing {
            return None;
        }
        let (_, depth) = self.pick_pixel(x, y, true)?;
        if !(0. ..1.).contains(&depth) {
            return None;
        }
        let t = self.targets.as_ref()?;
        let ndc = glam::DVec3::new(
            (f64::from(x) + 0.5) * 2. / f64::from(t.w) - 1.,
            1. - (f64::from(y) + 0.5) * 2. / f64::from(t.h),
            f64::from(depth) * 2. - 1.,
        );
        let point = last.vp.as_dmat4().inverse().project_point3(ndc).as_vec3();
        point.is_finite().then(|| point.to_array())
    }

    fn pick_pixel(&self, x: u32, y: u32, surface: bool) -> Option<(u32, f32)> {
        let last = self.last.as_ref()?;
        let t = self.targets.as_ref()?;
        if x >= t.w as u32 || y >= t.h as u32 {
            return None;
        }
        let (x, y) = (x as i32, t.h - 1 - y as i32);
        let mut pixel = [0u8; 4];
        let mut depth = 1f32;
        unsafe {
            let g = &self.device.gl;
            g.BindFramebuffer(gl::FRAMEBUFFER, t.pick_fbo.id);
            g.DrawBuffer(gl::COLOR_ATTACHMENT0);
            g.ReadBuffer(gl::COLOR_ATTACHMENT0);
            g.Viewport(0, 0, t.w, t.h);
            g.Enable(gl::SCISSOR_TEST);
            g.Scissor(x, y, 1, 1);
            g.ClearColor(0., 0., 0., 0.);
            g.DepthMask(gl::TRUE);
            g.Clear(gl::COLOR_BUFFER_BIT | gl::DEPTH_BUFFER_BIT);
            g.Enable(gl::DEPTH_TEST);
            g.Disable(gl::BLEND);
            self.setup_geo(last.vp, last.eye, RenderMode::Color, false);
            self.geo.int("passId", if surface { 3 } else { 2 });
            for (i, (o, geo)) in self.objects.iter().zip(&self.geometry).enumerate() {
                if !o.visible_in(last.observing) || (surface && o.kind != Kind::Mesh) {
                    continue;
                }
                if !surface {
                    if i >= 0x00ffffff {
                        continue;
                    }
                    let [r, g, b, _] = (i as u32 + 1).to_le_bytes();
                    self.geo
                        .vec3("pickColor", [r, g, b].map(|v| f32::from(v) / 255.));
                }
                geo.draw(&self.geo, o, false, last.force_double_sided, last.arrows);
            }
            if surface {
                g.ReadPixels(
                    x,
                    y,
                    1,
                    1,
                    gl::DEPTH_COMPONENT,
                    gl::FLOAT,
                    (&mut depth as *mut f32).cast(),
                );
            } else {
                g.ReadPixels(
                    x,
                    y,
                    1,
                    1,
                    gl::RGBA,
                    gl::UNSIGNED_BYTE,
                    pixel.as_mut_ptr().cast(),
                );
            }
            g.Disable(gl::SCISSOR_TEST);
            g.Disable(gl::CULL_FACE);
        }
        Some((u32::from_le_bytes([pixel[0], pixel[1], pixel[2], 0]), depth))
    }

    pub fn capture_depth(&self) -> Result<DepthImage, String> {
        let last = self.last.as_ref().ok_or("No rendered frame")?;
        let t = self.targets.as_ref().ok_or("No viewport")?;
        let [x, y, width, height] = last.crop.unwrap_or([0, 0, t.w as u32, t.h as u32]);
        if width == 0 || height == 0 {
            return Err("No camera image pixels are visible".into());
        }
        let stride = width as usize;
        let mut depth = vec![0f32; stride * height as usize];
        unsafe {
            let g = &self.device.gl;
            let framebuffer = Resource::new(&self.device, ResourceKind::Fbo);
            let color = Resource::new(&self.device, ResourceKind::Renderbuffer);
            g.BindFramebuffer(gl::FRAMEBUFFER, framebuffer.id);
            g.BindRenderbuffer(gl::RENDERBUFFER, color.id);
            g.RenderbufferStorage(gl::RENDERBUFFER, gl::R32F, t.w, t.h);
            g.FramebufferRenderbuffer(
                gl::FRAMEBUFFER,
                gl::COLOR_ATTACHMENT0,
                gl::RENDERBUFFER,
                color.id,
            );
            g.FramebufferRenderbuffer(
                gl::FRAMEBUFFER,
                gl::DEPTH_ATTACHMENT,
                gl::RENDERBUFFER,
                t.pick_depth,
            );
            complete(g, "linear depth")?;
            g.Viewport(0, 0, t.w, t.h);
            g.DrawBuffer(gl::COLOR_ATTACHMENT0);
            g.ReadBuffer(gl::COLOR_ATTACHMENT0);
            g.Disable(gl::SCISSOR_TEST);
            g.Disable(gl::BLEND);
            g.Enable(gl::DEPTH_TEST);
            g.DepthMask(gl::TRUE);
            g.ClearDepth(1.);
            g.Clear(gl::DEPTH_BUFFER_BIT);
            g.ClearBufferfv(gl::COLOR, 0, [last.far, 0., 0., 0.].as_ptr());
            self.setup_geo(last.vp, last.eye, RenderMode::Color, false);
            self.geo.matrix("view", last.view);
            self.geo.int("passId", 5);
            for (o, geo) in self.objects.iter().zip(&self.geometry) {
                if o.visible && !o.camera_guide {
                    geo.draw(&self.geo, o, false, last.force_double_sided, last.arrows);
                }
            }
            g.PixelStorei(gl::PACK_ALIGNMENT, 1);
            g.ReadPixels(
                x as i32,
                t.h - (y + height) as i32,
                width as i32,
                height as i32,
                gl::RED,
                gl::FLOAT,
                depth.as_mut_ptr().cast(),
            );
            g.Disable(gl::CULL_FACE);
            self.device.check("read linear depth")?;
        }
        let pixels = depth
            .chunks_exact(stride)
            .rev()
            .flatten()
            .map(|&z| z as u16)
            .collect();
        Ok(DepthImage {
            width,
            height,
            pixels,
        })
    }
}
