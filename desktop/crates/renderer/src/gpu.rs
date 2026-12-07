use crate::{gl, Kind, LineArrows, Object, Texture};
use glam::Mat4;
use std::{
    collections::HashMap,
    ffi::{c_char, c_void, CStr, CString},
    ptr,
    rc::Rc,
};

extern "C" {
    fn b3d_context_open(error: *mut c_char, size: usize) -> *mut c_void;
    fn b3d_context_proc(handle: *mut c_void, name: *const c_char) -> *const c_void;
    fn b3d_context_close(handle: *mut c_void);
}
pub(crate) struct Device {
    pub gl: gl::Gl,
    handle: *mut c_void,
}
impl Device {
    pub fn open() -> Result<Rc<Self>, String> {
        unsafe {
            let mut err = [0; 256];
            let handle = b3d_context_open(err.as_mut_ptr(), err.len());
            if handle.is_null() {
                return Err(CStr::from_ptr(err.as_ptr()).to_string_lossy().into_owned());
            }
            let gl =
                gl::Gl::load_with(|s| b3d_context_proc(handle, CString::new(s).unwrap().as_ptr()));
            Ok(Rc::new(Self { gl, handle }))
        }
    }
    pub unsafe fn check(&self, what: &str) -> Result<(), String> {
        let err = self.gl.GetError();
        if err == gl::NO_ERROR {
            Ok(())
        } else {
            Err(format!("{what}: OpenGL error 0x{err:04x}"))
        }
    }
}
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { b3d_context_close(self.handle) }
    }
}

#[derive(Clone, Copy)]
pub enum ResourceKind {
    Vao,
    Buffer,
    Texture,
    Fbo,
    Renderbuffer,
    Program,
}
pub(crate) struct Resource {
    device: Rc<Device>,
    kind: ResourceKind,
    pub id: u32,
}
impl Resource {
    pub unsafe fn new(d: &Rc<Device>, kind: ResourceKind) -> Self {
        let g = &d.gl;
        let mut id = 0;
        match kind {
            ResourceKind::Vao => g.GenVertexArrays(1, &mut id),
            ResourceKind::Buffer => g.GenBuffers(1, &mut id),
            ResourceKind::Texture => g.GenTextures(1, &mut id),
            ResourceKind::Fbo => g.GenFramebuffers(1, &mut id),
            ResourceKind::Renderbuffer => g.GenRenderbuffers(1, &mut id),
            ResourceKind::Program => id = g.CreateProgram(),
        }
        Self {
            device: d.clone(),
            kind,
            id,
        }
    }
}
impl Drop for Resource {
    fn drop(&mut self) {
        unsafe {
            let g = &self.device.gl;
            match self.kind {
                ResourceKind::Vao => g.DeleteVertexArrays(1, &self.id),
                ResourceKind::Buffer => g.DeleteBuffers(1, &self.id),
                ResourceKind::Texture => g.DeleteTextures(1, &self.id),
                ResourceKind::Fbo => g.DeleteFramebuffers(1, &self.id),
                ResourceKind::Renderbuffer => g.DeleteRenderbuffers(1, &self.id),
                ResourceKind::Program => g.DeleteProgram(self.id),
            }
        }
    }
}

pub(crate) struct Program {
    resource: Resource,
    locations: HashMap<String, i32>,
}
impl Program {
    pub unsafe fn build(d: &Rc<Device>, vs: &str, fs: &str) -> Result<Self, String> {
        let g = &d.gl;
        let resource = Resource::new(d, ResourceKind::Program);
        for (kind, src) in [(gl::VERTEX_SHADER, vs), (gl::FRAGMENT_SHADER, fs)] {
            let shader = g.CreateShader(kind);
            let src = CString::new(src).map_err(|e| e.to_string())?;
            g.ShaderSource(shader, 1, &src.as_ptr(), ptr::null());
            g.CompileShader(shader);
            let mut ok = 0;
            g.GetShaderiv(shader, gl::COMPILE_STATUS, &mut ok);
            if ok == 0 {
                let mut n = 0;
                g.GetShaderiv(shader, gl::INFO_LOG_LENGTH, &mut n);
                let mut bytes = vec![0u8; n.max(1) as usize];
                g.GetShaderInfoLog(shader, n, ptr::null_mut(), bytes.as_mut_ptr().cast());
                g.DeleteShader(shader);
                return Err(String::from_utf8_lossy(&bytes).into_owned());
            }
            g.AttachShader(resource.id, shader);
            g.DeleteShader(shader);
        }
        g.LinkProgram(resource.id);
        let mut ok = 0;
        g.GetProgramiv(resource.id, gl::LINK_STATUS, &mut ok);
        if ok == 0 {
            let mut n = 0;
            g.GetProgramiv(resource.id, gl::INFO_LOG_LENGTH, &mut n);
            let mut bytes = vec![0u8; n.max(1) as usize];
            g.GetProgramInfoLog(resource.id, n, ptr::null_mut(), bytes.as_mut_ptr().cast());
            return Err(String::from_utf8_lossy(&bytes).into_owned());
        }
        let mut n = 0;
        g.GetProgramiv(resource.id, gl::ACTIVE_UNIFORMS, &mut n);
        let mut locations = HashMap::new();
        for i in 0..n {
            let mut buf = [0i8; 128];
            let mut len = 0;
            let mut count = 0;
            let mut ty = 0;
            g.GetActiveUniform(
                resource.id,
                i as u32,
                128,
                &mut len,
                &mut count,
                &mut ty,
                buf.as_mut_ptr(),
            );
            let name = CStr::from_ptr(buf.as_ptr()).to_string_lossy().into_owned();
            locations.insert(name, g.GetUniformLocation(resource.id, buf.as_ptr()));
        }
        Ok(Self {
            resource,
            locations,
        })
    }
    pub fn bind(&self) {
        unsafe { self.resource.device.gl.UseProgram(self.resource.id) }
    }
    fn loc(&self, n: &str) -> i32 {
        *self.locations.get(n).unwrap_or(&-1)
    }
    pub fn int(&self, n: &str, v: i32) {
        unsafe { self.resource.device.gl.Uniform1i(self.loc(n), v) }
    }
    pub fn float(&self, n: &str, v: f32) {
        unsafe { self.resource.device.gl.Uniform1f(self.loc(n), v) }
    }
    pub fn vec3(&self, n: &str, v: [f32; 3]) {
        unsafe {
            self.resource
                .device
                .gl
                .Uniform3fv(self.loc(n), 1, v.as_ptr())
        }
    }
    pub fn vec2(&self, n: &str, v: [f32; 2]) {
        unsafe {
            self.resource
                .device
                .gl
                .Uniform2fv(self.loc(n), 1, v.as_ptr())
        }
    }
    pub fn vec4(&self, n: &str, v: [f32; 4]) {
        unsafe {
            self.resource
                .device
                .gl
                .Uniform4fv(self.loc(n), 1, v.as_ptr())
        }
    }
    pub fn matrix(&self, n: &str, v: Mat4) {
        unsafe {
            self.resource.device.gl.UniformMatrix4fv(
                self.loc(n),
                1,
                gl::FALSE,
                v.to_cols_array().as_ptr(),
            )
        }
    }
}

pub(crate) unsafe fn alloc_texture(
    d: &Rc<Device>,
    w: i32,
    h: i32,
    format: u32,
    external: u32,
    ty: u32,
    data: *const c_void,
    filter: u32,
) -> Resource {
    let g = &d.gl;
    let t = Resource::new(d, ResourceKind::Texture);
    g.BindTexture(gl::TEXTURE_2D, t.id);
    g.TexImage2D(
        gl::TEXTURE_2D,
        0,
        format as i32,
        w,
        h,
        0,
        external,
        ty,
        data,
    );
    for p in [gl::TEXTURE_MIN_FILTER, gl::TEXTURE_MAG_FILTER] {
        g.TexParameteri(gl::TEXTURE_2D, p, filter as i32)
    }
    for p in [gl::TEXTURE_WRAP_S, gl::TEXTURE_WRAP_T] {
        g.TexParameteri(gl::TEXTURE_2D, p, gl::CLAMP_TO_EDGE as i32)
    }
    t
}
pub(crate) struct Geometry {
    vao: Resource,
    _buffers: Vec<Resource>,
    textures: [Option<Resource>; 5],
    count: i32,
    indexed: bool,
    pub transparent: bool,
}
impl Geometry {
    pub unsafe fn upload(d: &Rc<Device>, o: &Object) -> Result<Self, String> {
        o.validate()?;
        let g = &d.gl;
        let vao = Resource::new(d, ResourceKind::Vao);
        g.BindVertexArray(vao.id);
        let mut buffers = Vec::new();
        // Separate tightly packed attributes upload directly from scene arrays.
        macro_rules! attr {
            ($slot:expr,$values:expr,$width:expr) => {{
                if !$values.is_empty() {
                    let b = Resource::new(d, ResourceKind::Buffer);
                    g.BindBuffer(gl::ARRAY_BUFFER, b.id);
                    g.BufferData(
                        gl::ARRAY_BUFFER,
                        std::mem::size_of_val(&$values[..]) as isize,
                        $values.as_ptr().cast(),
                        gl::STATIC_DRAW,
                    );
                    g.VertexAttribPointer($slot, $width, gl::FLOAT, gl::FALSE, 0, ptr::null());
                    g.EnableVertexAttribArray($slot);
                    buffers.push(b);
                }
            }};
        }
        let indexed = !o.indices.is_empty();
        if o.kind == Kind::Lines {
            // One instance per segment keeps line width in physical pixels on
            // core drivers (including CGL, which only exposes width one).
            let count = if indexed {
                o.indices.len()
            } else {
                o.positions.len()
            };
            let mut segments = Vec::<f32>::with_capacity(count * 7);
            for i in 0..count {
                let vertex = if indexed { o.indices[i] as usize } else { i };
                segments.extend(o.positions[vertex]);
                segments.extend(o.colors.get(vertex).copied().unwrap_or([1.; 4]));
            }
            let b = Resource::new(d, ResourceKind::Buffer);
            g.BindBuffer(gl::ARRAY_BUFFER, b.id);
            g.BufferData(
                gl::ARRAY_BUFFER,
                std::mem::size_of_val(&segments[..]) as isize,
                segments.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            for (slot, offset, size) in [(4, 0usize, 3), (5, 7, 3), (6, 3, 4), (7, 10, 4)] {
                g.VertexAttribPointer(
                    slot,
                    size,
                    gl::FLOAT,
                    gl::FALSE,
                    56,
                    (offset * 4) as *const c_void,
                );
                g.EnableVertexAttribArray(slot);
                g.VertexAttribDivisor(slot, 1);
            }
            buffers.push(b);
        } else {
            attr!(0, o.positions, 3);
            attr!(1, o.normals, 3);
            attr!(2, o.colors, 4);
            attr!(3, o.uv, 2);
        }
        if indexed && o.kind != Kind::Lines {
            let b = Resource::new(d, ResourceKind::Buffer);
            g.BindBuffer(gl::ELEMENT_ARRAY_BUFFER, b.id);
            g.BufferData(
                gl::ELEMENT_ARRAY_BUFFER,
                std::mem::size_of_val(&o.indices[..]) as isize,
                o.indices.as_ptr().cast(),
                gl::STATIC_DRAW,
            );
            buffers.push(b);
        }
        g.BindVertexArray(0);
        let m = &o.material;
        let tex = |img: &Texture| {
            let t = alloc_texture(
                d,
                img.width as i32,
                img.height as i32,
                gl::RGBA8,
                gl::RGBA,
                gl::UNSIGNED_BYTE,
                img.rgba.as_ptr().cast(),
                if m.nearest { gl::NEAREST } else { gl::LINEAR },
            );
            if m.nearest {
                return t;
            }
            for p in [gl::TEXTURE_WRAP_S, gl::TEXTURE_WRAP_T] {
                g.TexParameteri(gl::TEXTURE_2D, p, gl::REPEAT as i32)
            }
            g.GenerateMipmap(gl::TEXTURE_2D);
            g.TexParameteri(
                gl::TEXTURE_2D,
                gl::TEXTURE_MIN_FILTER,
                gl::LINEAR_MIPMAP_LINEAR as i32,
            );
            t
        };
        let textures = [
            m.texture.as_ref().map(tex),
            m.metallic_roughness_texture.as_ref().map(tex),
            m.emission_texture.as_ref().map(tex),
            m.normal_texture.as_ref().map(tex),
            m.occlusion_texture.as_ref().map(tex),
        ];
        let transparent = !m.alpha_mode.eq_ignore_ascii_case("MASK")
            && (m.alpha_mode.eq_ignore_ascii_case("BLEND")
                || m.base_color[3] < 0.999
                || o.colors.iter().any(|c| c[3] < 0.999)
                || m.texture
                    .as_ref()
                    .is_some_and(|t| t.rgba.iter().skip(3).step_by(4).any(|a| *a < 255)));
        d.check("upload geometry or texture")?;
        Ok(Self {
            vao,
            _buffers: buffers,
            textures,
            count: (if indexed {
                o.indices.len()
            } else {
                o.positions.len()
            }) as i32,
            indexed,
            transparent,
        })
    }
    pub unsafe fn draw(
        &self,
        p: &Program,
        o: &Object,
        wireframe: bool,
        force_double_sided: bool,
        arrows: Option<LineArrows>,
    ) {
        let g = &self.vao.device.gl;
        let m = &o.material;
        p.matrix("model", Mat4::from_cols_array(&o.transform));
        p.vec4("base", m.base_color);
        p.vec3("emission", m.emission_color);
        p.float("strength", m.emission_strength);
        p.float("metallic", m.metallic);
        p.float("roughness", m.roughness);
        p.float("glossiness", m.glossiness);
        p.float("cutoff", m.alpha_cutoff);
        p.int(
            "alphaMode",
            i32::from(m.alpha_mode.eq_ignore_ascii_case("MASK")),
        );
        p.float("pointSize", o.size.max(1.));
        let (prim, id) = match o.kind {
            Kind::Mesh => (gl::TRIANGLES, 0),
            Kind::Lines => (gl::LINES, 1),
            Kind::Points => (gl::POINTS, 2),
        };
        p.int("primitive", id);
        for (i, (flag, sampler)) in [
            ("hasBase", "baseMap"),
            ("hasMr", "mrMap"),
            ("hasEmission", "emitMap"),
            ("hasNormal", "normalMap"),
            ("hasAO", "aoMap"),
        ]
        .iter()
        .enumerate()
        {
            g.ActiveTexture(gl::TEXTURE0 + i as u32);
            let tex = self.textures[i].as_ref().map_or(0, |x| x.id);
            g.BindTexture(gl::TEXTURE_2D, tex);
            p.int(sampler, i as i32);
            p.int(flag, i32::from(tex != 0));
        }
        if force_double_sided || m.double_sided || o.kind != Kind::Mesh {
            g.Disable(gl::CULL_FACE)
        } else {
            g.Enable(gl::CULL_FACE)
        }
        g.BindVertexArray(self.vao.id);
        if o.normals.is_empty() {
            g.VertexAttrib3f(1, 0., 0., 0.)
        }
        if o.colors.is_empty() {
            g.VertexAttrib4f(2, 1., 1., 1., 1.)
        }
        if o.uv.is_empty() {
            g.VertexAttrib2f(3, 0., 0.)
        }
        if o.kind == Kind::Lines {
            let vertices = if let Some(arrows) = arrows {
                p.float("arrowSize", arrows.size);
                p.int("arrowRelative", i32::from(arrows.relative));
                18
            } else {
                6
            };
            g.PolygonMode(gl::FRONT_AND_BACK, gl::FILL);
            g.DrawArraysInstanced(gl::TRIANGLES, 0, vertices, self.count / 2);
            return;
        }
        g.PolygonMode(
            gl::FRONT_AND_BACK,
            if wireframe && o.kind == Kind::Mesh {
                gl::LINE
            } else {
                gl::FILL
            },
        );
        if self.indexed {
            g.DrawElements(prim, self.count, gl::UNSIGNED_INT, ptr::null())
        } else {
            g.DrawArrays(prim, 0, self.count)
        }
    }
}
