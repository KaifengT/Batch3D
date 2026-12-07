use crate::{gl, gpu::Program, Settings, ViewPreset};
use glam::{Mat4, Vec3};

pub(crate) unsafe fn draw(
    g: &gl::Gl,
    program: &Program,
    vao: u32,
    vp: Mat4,
    eye: Vec3,
    preset: ViewPreset,
    viewport: [f32; 2],
    settings: &Settings,
) {
    // Local U/V follow the original grid transforms for the three view planes.
    let (u, v) = match preset {
        ViewPreset::PositiveX | ViewPreset::NegativeX => (Vec3::Z, Vec3::Y),
        ViewPreset::PositiveY | ViewPreset::NegativeY => (Vec3::X, Vec3::Z),
        _ => (Vec3::X, Vec3::Y),
    };
    let normal = u.cross(v);
    let angle_fade = (4. * eye.normalize_or_zero().dot(normal).abs()).min(1.);
    if angle_fade == 0. {
        return;
    }
    program.bind();
    program.matrix("vp", vp);
    program.vec3("u", u.to_array());
    program.vec3("v", v.to_array());
    program.vec3("eye", eye.to_array());
    program.float("angleFade", angle_fade);
    program.int("lightGrid", i32::from(settings.light_grid));
    program.vec2("viewport", viewport);
    g.BindVertexArray(vao);
    g.Disable(gl::CULL_FACE);
    g.PolygonMode(gl::FRONT_AND_BACK, gl::FILL);
    g.Enable(gl::BLEND);
    // On transparent targets alpha describes coverage for later composition.
    // Opaque renders keep the original Qt grid pass's alpha convention.
    let src_alpha = if settings.background[3] < 1. {
        gl::ONE
    } else {
        gl::SRC_ALPHA
    };
    g.BlendFuncSeparate(
        gl::SRC_ALPHA,
        gl::ONE_MINUS_SRC_ALPHA,
        src_alpha,
        gl::ONE_MINUS_SRC_ALPHA,
    );

    // Only generate cells with an endpoint inside the fade sphere. The full
    // original fine grid contains over two million short segments.
    for (spacing, half_count, falloff) in [(1., 51, 0.02f32), (0.1, 510, 0.15)] {
        let reach_squared = falloff.recip().powi(2) - eye.dot(normal).powi(2);
        if reach_squared <= 0. {
            continue;
        }
        let reach = reach_squared.sqrt();
        let bounds = |center: f32| {
            let first = (((center - reach) / spacing).floor() as i32).max(-half_count);
            let last = (((center + reach) / spacing).ceil() as i32).min(half_count);
            (first, last)
        };
        let (x0, x1) = bounds(eye.dot(u));
        let (y0, y1) = bounds(eye.dot(v));
        if x1 < x0 || y1 < y0 {
            continue;
        }
        let columns = x1 - x0 + 1;
        let rows = y1 - y0 + 1;
        program.vec2("firstCell", [x0 as f32, y0 as f32]);
        program.int("columns", columns);
        program.int("cellCount", rows * columns);
        program.int("coloredRow", 51 - half_count); // Row 51 in each original grid.
        program.float("spacing", spacing);
        program.float("falloff", falloff);
        g.DrawArraysInstanced(gl::TRIANGLE_STRIP, 0, 4, 2 * columns * rows);
    }
    g.Disable(gl::BLEND);
}
