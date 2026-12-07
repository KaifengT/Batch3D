use crate::{scene::world_bounds, Object};
use glam::{Mat3, Mat4, Quat, Vec2, Vec3};
use std::{
    f32::consts::{FRAC_PI_2, PI, TAU},
    time::Duration,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViewPreset {
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
    #[default]
    Free,
}

#[derive(Debug, Clone, PartialEq)]
struct Observation {
    scale: f32,
    // Translation in normalized device coordinates, after scaling about the centre.
    offset: Vec2,
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct ObservationFrame {
    /// Unclipped edges in bottom-up framebuffer pixels.
    pub bounds: [f32; 4],
    pub border_width: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    pub target: [f32; 3],
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub vertical_fov: f32,
    pub orthographic: bool,
    pub preset: ViewPreset,
    pub near: f32,
    pub far: f32,
    roll: f32,
    intrinsic: Option<([[f32; 3]; 3], [u32; 2])>,
    exact_view: Option<Mat4>,
    observation: Option<Observation>,
    // Projection of an in-flight frame, plus the aspect at which it was sampled.
    blended_projection: Option<(Mat4, f32)>,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            target: [0.; 3],
            yaw: 0.65,
            pitch: 0.38,
            distance: 5.,
            vertical_fov: 45.,
            orthographic: false,
            near: 0.01,
            far: 1000.,
            preset: ViewPreset::Free,
            roll: 0.,
            intrinsic: None,
            exact_view: None,
            observation: None,
            blended_projection: None,
        }
    }
}

impl Camera {
    pub fn fit(&mut self, objects: &[Object]) {
        self.focus_objects(objects.iter().filter(|o| o.visible), true);
    }

    /// Center on the combined world bounds, optionally dollying to fit them in view.
    pub fn focus_objects<'a>(
        &mut self,
        objects: impl Iterator<Item = &'a Object>,
        fit_distance: bool,
    ) {
        let Some((center, radius)) = world_bounds(objects) else {
            return;
        };
        self.exit_observation();
        self.center_on(center.to_array());
        if fit_distance {
            self.distance = radius.max(0.005) / (self.vertical_fov.to_radians() * 0.5).sin() * 1.15;
        }
        self.intrinsic = None;
        self.blended_projection = None;
    }

    // Camera-to-world basis. This is the inverse of GLCamera's Rx(elevation)
    // * Rz(-azimuth), with pitch measured up from the XY plane.
    fn orientation(&self) -> Quat {
        Quat::from_rotation_z(self.yaw)
            * Quat::from_rotation_x(FRAC_PI_2 - self.pitch)
            * Quat::from_rotation_z(self.roll)
    }

    fn set_orientation(&mut self, q: Quat) {
        let back = q * Vec3::Z;
        let horizontal = back.x.hypot(back.y);
        self.pitch = back.z.atan2(horizontal);
        // At a pole yaw and roll describe the same degree of freedom. Keeping
        // yaw fixes the screen basis for top/bottom pans and rolled calibrations.
        if horizontal > 1e-6 {
            self.yaw = back.x.atan2(-back.y);
        }
        let unrolled =
            Quat::from_rotation_z(self.yaw) * Quat::from_rotation_x(FRAC_PI_2 - self.pitch);
        let right = unrolled.conjugate() * (q * Vec3::X);
        self.roll = right.y.atan2(right.x);
        self.exact_view = None;
    }

    pub fn set_preset(&mut self, preset: ViewPreset) {
        self.preset = preset;
        self.set_orthographic(preset != ViewPreset::Free);
        let (azimuth, pitch) = match preset {
            ViewPreset::PositiveX => (FRAC_PI_2, 0.),
            ViewPreset::NegativeX => (-FRAC_PI_2, 0.),
            ViewPreset::PositiveY => (PI, 0.),
            ViewPreset::NegativeY => (0., 0.),
            ViewPreset::PositiveZ => (0., FRAC_PI_2),
            ViewPreset::NegativeZ => (0., -FRAC_PI_2),
            ViewPreset::Free => return,
        };
        self.yaw = azimuth;
        self.pitch = pitch;
        self.roll = 0.;
        self.target = [0.; 3];
        self.exact_view = None;
    }

    pub fn set_orthographic(&mut self, orthographic: bool) {
        self.exit_observation();
        self.orthographic = orthographic;
        self.blended_projection = None;
    }

    pub fn reset_view(&mut self) {
        self.exit_observation();
        self.yaw = 135f32.to_radians();
        self.pitch = 35f32.to_radians();
        self.roll = 0.;
        self.target = [0.; 3];
        self.distance = 5.;
        self.vertical_fov = 60.;
        self.preset = ViewPreset::Free;
        self.exact_view = None;
        self.intrinsic = None;
        self.set_orthographic(false);
    }

    pub fn set_lens(&mut self, [fov, near, far]: [f32; 3]) {
        if (1. ..=179.).contains(&fov)
            && near.is_finite()
            && near > 0.
            && far.is_finite()
            && far > near
        {
            self.vertical_fov = fov;
            self.near = near;
            self.far = far;
            self.blended_projection = None;
        }
    }

    pub fn lens(&self) -> [f32; 3] {
        [self.vertical_fov, self.near, self.far]
    }

    pub fn center_on(&mut self, point: [f32; 3]) {
        if !self.canvas_2d() && point.iter().all(|p| p.is_finite()) {
            self.target = point;
            self.exact_view = None;
        }
    }

    pub fn set_pose(
        &mut self,
        center: Option<[f32; 3]>,
        yaw: Option<f32>,
        pitch: Option<f32>,
        distance: Option<f32>,
    ) {
        self.exit_observation();
        self.preset = ViewPreset::Free;
        self.exact_view = None;
        self.intrinsic = None;
        self.blended_projection = None;
        if let Some(center) = center {
            self.target = center;
        }
        if let Some(yaw) = yaw {
            self.yaw = yaw;
        }
        if let Some(pitch) = pitch {
            self.pitch = pitch.clamp(-FRAC_PI_2, FRAC_PI_2);
        }
        if yaw.is_some() || pitch.is_some() {
            self.roll = 0.;
        }
        if let Some(distance) = distance {
            self.distance = distance.max(0.001);
        }
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        if self.preset != ViewPreset::Free {
            return;
        }
        self.exact_view = None;
        self.yaw -= (dx * 0.15).to_radians();
        self.pitch += (dy * 0.15).to_radians();
    }

    pub fn arcball(&mut self, start: [f32; 2], end: [f32; 2], size: [u32; 2]) {
        if self.preset != ViewPreset::Free || size.contains(&0) {
            return;
        }
        let on_sphere = |[x, y]: [f32; 2]| {
            let x = 2. * x / size[0] as f32 - 1.;
            let y = 1. - 2. * y / size[1] as f32;
            let r2 = x * x + y * y;
            if r2 < 1.5 * 1.5 {
                Vec3::new(x, y, (1.5 * 1.5 - r2).sqrt()).normalize()
            } else {
                Vec3::new(x, y, 1.).normalize()
            }
        };
        let (a, b) = (on_sphere(end), on_sphere(start));
        let axis = a.cross(b);
        let sin = axis.length();
        if sin <= 1e-7 {
            return;
        }
        let angle = 6. * sin.atan2(a.dot(b));
        self.set_orientation(
            (self.orientation() * Quat::from_axis_angle(axis / sin, angle)).normalize(),
        );
    }

    pub fn pan(&mut self, dx: f32, dy: f32, _height: f32) {
        self.exact_view = None;
        let delta = self.orientation() * Vec3::new(-dx, dy, 0.) * (self.distance * 0.001);
        self.target = (Vec3::from(self.target) + delta).to_array();
    }

    pub fn zoom(&mut self, steps: f32) {
        self.exact_view = None;
        // One 120-unit wheel notch in Qt is zoom(120/200), a 6% dolly.
        let factor = if steps >= 0. {
            0.94f32.powf(steps)
        } else {
            1.06f32.powf(-steps)
        };
        let minimum = (self.near * 2.).min(self.far * 0.8).max(self.near);
        self.distance = (self.distance * factor).clamp(minimum, (self.far * 0.8).max(minimum));
    }

    pub fn apply_calibration(
        &mut self,
        intrinsic: [[f32; 3]; 3],
        extrinsic: [[f32; 4]; 4],
        resolution: [u32; 2],
    ) {
        self.configure_calibration(intrinsic, extrinsic, resolution);
    }

    /// Look through a scene camera at its native image pixel scale.
    pub fn observe_calibration(
        &mut self,
        intrinsic: [[f32; 3]; 3],
        extrinsic: [[f32; 4]; 4],
        resolution: [u32; 2],
    ) -> bool {
        if !self.configure_calibration(intrinsic, extrinsic, resolution) {
            return false;
        }
        self.observation = Some(Observation {
            scale: 1.,
            offset: Vec2::ZERO,
        });
        true
    }

    fn configure_calibration(
        &mut self,
        intrinsic: [[f32; 3]; 3],
        extrinsic: [[f32; 4]; 4],
        resolution: [u32; 2],
    ) -> bool {
        let view = Mat4::from_cols_array_2d(&extrinsic).transpose();
        if resolution.contains(&0)
            || intrinsic[0][0] <= 0.
            || intrinsic[1][1] <= 0.
            || !intrinsic.iter().flatten().all(|v| v.is_finite())
            || !view.is_finite()
            || view.determinant().abs() < 1e-12
        {
            return false;
        }
        self.set_orthographic(false);
        let inv = view.inverse();
        let q = Quat::from_mat3(&Mat3::from_mat4(inv)).normalize();
        self.set_orientation(q);
        let eye = inv.w_axis.truncate();
        self.distance = if eye.length() > 1e-6 {
            eye.length()
        } else {
            1.
        };
        self.target = (eye - q * Vec3::Z * self.distance).to_array();
        self.vertical_fov =
            (2. * (resolution[1] as f32 / (2. * intrinsic[1][1])).atan()).to_degrees();
        self.preset = ViewPreset::Free;
        self.intrinsic = Some((intrinsic, resolution));
        self.exact_view = Some(view);
        true
    }

    pub fn canvas_2d(&self) -> bool {
        self.observation.is_some()
    }

    pub fn exit_observation(&mut self) {
        if self.observation.take().is_some() {
            self.intrinsic = None;
            self.blended_projection = None;
            self.vertical_fov = 60.;
            self.orthographic = false;
        }
    }

    /// Pan every projected depth by the same top-down viewport pixel delta.
    pub fn pan_2d(&mut self, delta: [f32; 2], size: [u32; 2]) {
        let Some(canvas) = &mut self.observation else {
            return;
        };
        if size.contains(&0) || delta == [0.; 2] || !delta.iter().all(|x| x.is_finite()) {
            return;
        }
        let shift = Vec2::new(
            2. * delta[0] / size[0] as f32,
            -2. * delta[1] / size[1] as f32,
        );
        let offset = canvas.offset + shift;
        if offset.is_finite() {
            canvas.offset = offset;
        }
    }

    pub fn zoom_2d(&mut self, steps: f32, cursor: [f32; 2], size: [u32; 2]) {
        let Some(canvas) = &mut self.observation else {
            return;
        };
        if size.contains(&0)
            || steps == 0.
            || !steps.is_finite()
            || !cursor.iter().all(|v| v.is_finite())
        {
            return;
        }
        let factor = if steps > 0. {
            1.1f32.powf(steps)
        } else {
            0.9f32.powf(-steps)
        };
        let scale = (canvas.scale * factor).clamp(1. / 16384., 16384.);
        let anchor = Vec2::new(
            2. * cursor[0] / size[0] as f32 - 1.,
            1. - 2. * cursor[1] / size[1] as f32,
        );
        let offset = anchor + (canvas.offset - anchor) * (scale / canvas.scale);
        if offset.is_finite() {
            canvas.offset = offset;
            canvas.scale = scale;
        }
    }

    pub(crate) fn observation_frame(&self, size: [u32; 2]) -> Option<ObservationFrame> {
        let canvas = self.observation.as_ref()?;
        let (_, resolution) = self.intrinsic?;
        if size.contains(&0) {
            return None;
        }
        let viewport = Vec2::from_array(size.map(|dim| dim as f32));
        let sensor = Vec2::from_array(resolution.map(|dim| dim as f32));
        let center = viewport * 0.5;
        let margin = (viewport - sensor).max(Vec2::ZERO) * 0.5;
        let shift = canvas.offset * center;
        // Match the post-projection transform and keep edges beyond the viewport.
        let transform = |p| (p - center) * canvas.scale + center + shift;
        let lower = transform(Vec2::new(margin.x, viewport.y - margin.y - sensor.y));
        let upper = transform(Vec2::new(margin.x + sensor.x, viewport.y - margin.y));
        Some(ObservationFrame {
            bounds: [lower.x, lower.y, upper.x, upper.y],
            border_width: 4. * canvas.scale,
        })
    }

    /// Visible image in top-down pixels [left, top, width, height]. None means
    /// capture the whole viewport. A disjoint frame has an empty extent.
    pub fn observation_crop(&self, size: [u32; 2]) -> Option<[u32; 4]> {
        let [left, bottom, right, top] = self.observation_frame(size)?.bounds;
        let [w, h] = size;
        // The shaders accept pixel centers in the half-open framebuffer bounds.
        let edge = |value: f32, limit: u32| (value - 0.5).ceil().clamp(0., limit as f32) as u32;
        let (x0, x1) = (edge(left, w), edge(right, w));
        let (y0, y1) = (edge(bottom, h), edge(top, h));
        let crop = [x0, h - y1, x1 - x0, y1 - y0];
        (crop != [0, 0, w, h]).then_some(crop)
    }

    pub(crate) fn matrices(&self, w: u32, h: u32) -> (Mat4, Mat4) {
        let view = self.exact_view.unwrap_or_else(|| {
            Mat4::from_translation(-Vec3::Z * self.distance)
                * Mat4::from_quat(self.orientation().conjugate())
                * Mat4::from_translation(-Vec3::from(self.target))
        });
        let mut projection = self.projection(w, h);
        if let Some(canvas) = &self.observation {
            let mut post = Mat4::from_scale(Vec3::new(canvas.scale, canvas.scale, 1.));
            post.w_axis.x = canvas.offset.x;
            post.w_axis.y = canvas.offset.y;
            projection = post * projection;
        }
        (view, projection)
    }

    fn projection(&self, w: u32, h: u32) -> Mat4 {
        let (w, h) = (w.max(1) as f32, h.max(1) as f32);
        let aspect = w / h;
        if let Some((mut p, previous_aspect)) = self.blended_projection {
            let scale = previous_aspect / aspect;
            p.x_axis.x *= scale;
            p.y_axis.x *= scale;
            return p;
        }
        if self.orthographic {
            let y = self.distance * 0.5;
            return Mat4::orthographic_rh_gl(-y * aspect, y * aspect, -y, y, self.near, self.far);
        }
        let fov = self.vertical_fov.clamp(1., 179.).to_radians();
        let mut p = Mat4::perspective_rh_gl(fov, aspect, self.near, self.far);
        if let Some((k, [rw, rh])) = self.intrinsic {
            let scale = if self.canvas_2d() {
                1.
            } else {
                (w / rw as f32).min(h / rh as f32)
            };
            // Qt frames native camera pixels. A larger sensor extends past the right/bottom
            // edge of a smaller viewport; a smaller sensor has a centred pixel margin.
            let margin_x = ((w - rw as f32 * scale) * 0.5).max(0.);
            let margin_y = ((h - rh as f32 * scale) * 0.5).max(0.);
            p.x_axis.x = 2. * k[0][0] * scale / w;
            p.y_axis.x = -2. * k[0][1] * scale / w;
            p.y_axis.y = 2. * k[1][1] * scale / h;
            p.z_axis.x = 1. - 2. * (k[0][2] * scale + margin_x) / w;
            p.z_axis.y = 2. * (k[1][2] * scale + margin_y) / h - 1.;
        }
        p
    }

    /// Sample an animation from this displayed pose to a fixed destination.
    /// The Qt filters run on 7 ms timers. Sampling by elapsed time keeps slow
    /// rendered frames from stretching the motion. The bool marks the exact endpoint.
    pub fn animated_towards(
        &self,
        destination: &Self,
        elapsed: Duration,
        size: [u32; 2],
    ) -> (Self, bool) {
        if self == destination || elapsed >= Duration::from_secs(3) {
            return (destination.clone(), true);
        }
        if elapsed.is_zero() {
            return (self.clone(), false);
        }
        self.interpolate(
            destination,
            size,
            filter_progress(elapsed, 0.015, 0.4),
            filter_progress(elapsed, 0.001, 0.5),
            // Qt filters the four sign-aligned quaternion components.
            Quat::lerp,
        )
    }

    /// Follow the accumulated pointer destination from the previous rendered pose.
    /// A short exponential half-life smooths movement without restarting a preset
    /// animation's slow initial response on each new mouse event.
    pub fn track_drag(
        &self,
        destination: &Self,
        frame_elapsed: Duration,
        size: [u32; 2],
    ) -> (Self, bool) {
        if self == destination {
            return (destination.clone(), true);
        }
        if frame_elapsed.is_zero() {
            return (self.clone(), false);
        }
        const HALF_LIFE_SECONDS: f32 = 0.006;
        let gain =
            -(-std::f32::consts::LN_2 * frame_elapsed.as_secs_f32() / HALF_LIFE_SECONDS).exp_m1();
        if gain == 1. {
            return (destination.clone(), true);
        }
        // Interpolating the rotation angle gives the same response when the
        // same arc is displayed in one frame or split over several frames.
        self.interpolate(destination, size, gain, gain, Quat::slerp)
    }

    fn interpolate(
        &self,
        destination: &Self,
        size: [u32; 2],
        t: f32,
        projection_weight: f32,
        blend_rotation: impl FnOnce(Quat, Quat, f32) -> Quat,
    ) -> (Self, bool) {
        let mut frame = destination.clone();
        frame.exact_view = None;
        let advance = |a: f32, b: f32| {
            let value = a + (b - a) * t;
            // At large world coordinates the remaining step can be less than
            // half a ULP. Take the smallest representable step toward the goal.
            if value == a && a != b && t > 0. {
                if b > a {
                    a.next_up()
                } else {
                    a.next_down()
                }
            } else {
                value
            }
        };
        frame.distance = advance(self.distance, destination.distance);
        frame.target = std::array::from_fn(|i| advance(self.target[i], destination.target[i]));
        let q0 = self.orientation();
        let q1 = destination.orientation();
        if self.roll.abs() < 1e-6 && destination.roll.abs() < 1e-6 {
            let shortest = |a: f32, b: f32| {
                let delta = b - a;
                if delta.abs() <= PI {
                    advance(a, b)
                } else {
                    advance(a, a + ((delta + PI).rem_euclid(TAU) - PI))
                }
            };
            frame.yaw = shortest(self.yaw, destination.yaw);
            frame.pitch = shortest(self.pitch, destination.pitch);
        } else {
            frame.set_orientation(blend_rotation(q0, q1, t));
        }
        let p0 = self.projection(size[0], size[1]);
        let p1 = destination.projection(size[0], size[1]);
        let projection = p0 + (p1 - p0) * projection_weight;
        let projection_done = projection
            .as_ref()
            .iter()
            .zip(p1.as_ref())
            .all(|(a, b)| (a - b).abs() <= 2e-5 + f32::EPSILON * b.abs() * 4.);
        if !projection_done {
            frame.blended_projection =
                Some((projection, size[0].max(1) as f32 / size[1].max(1) as f32));
        }
        let world_tolerance = destination.distance * 1e-6;
        let close = |a: f32, b: f32| (a - b).abs() <= world_tolerance;
        let q = frame.orientation();
        let goal = if q.dot(q1) < 0. { -q1 } else { q1 };
        let motion_done = close(frame.distance, destination.distance)
            && frame
                .target
                .iter()
                .zip(destination.target)
                .all(|(&a, b)| close(a, b))
            && q.abs_diff_eq(goal, 1e-6);
        if motion_done && projection_done {
            (destination.clone(), true)
        } else {
            (frame, false)
        }
    }
}

fn filter_progress(elapsed: Duration, process_noise: f64, measurement_noise: f64) -> f32 {
    let ticks = elapsed.as_secs_f64() / 0.007;
    let mut variance = 0.02;
    let mut remainder = 1.;
    for _ in 0..ticks.floor() as usize {
        variance += process_noise;
        let gain = variance / (variance + measurement_noise);
        remainder *= 1. - gain;
        variance *= 1. - gain;
    }
    variance += process_noise;
    let next_gain = variance / (variance + measurement_noise);
    (1. - remainder * (1. - ticks.fract() * next_gain)) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_pixel(camera: &Camera, world: Vec3, size: [u32; 2]) -> Vec2 {
        let (view, projection) = camera.matrices(size[0], size[1]);
        let ndc = (projection * view).project_point3(world);
        Vec2::new(
            (1. + ndc.x) * size[0] as f32 * 0.5,
            (1. - ndc.y) * size[1] as f32 * 0.5,
        )
    }

    #[test]
    fn observing_uses_native_sensor_pixels_and_top_down_crop() {
        let k = [[220., 0., 95.], [0., 180., 60.], [0., 0., 1.]];
        let mut c = Camera::default();
        assert!(c.observe_calibration(k, Mat4::IDENTITY.to_cols_array_2d(), [320, 180]));
        let p = Vec3::new(1., 0.5, -4.);
        // The off-centre pinhole maps onto sensor pixel (150, 37.5).
        for (size, expected, crop) in [
            ([320, 180], [150., 37.5], None),
            ([641, 403], [310.5, 149.], Some([160, 112, 320, 180])),
            ([160, 140], [150., 37.5], None),
            ([160, 404], [150., 149.5], Some([0, 112, 160, 180])),
        ] {
            assert!(image_pixel(&c, p, size).abs_diff_eq(expected.into(), 1e-4));
            assert_eq!(c.observation_crop(size), crop);
        }
    }

    #[test]
    fn canvas_drag_and_cursor_zoom_preserve_extrinsic_and_depth() {
        let k = [[220., 12., 95.], [0., 180., 60.], [0., 0., 1.]];
        let view = Mat4::from_rotation_y(0.3) * Mat4::from_translation(Vec3::new(-0.3, 0.8, -4.));
        let size = [800, 450];
        let points = [Vec3::ZERO, Vec3::new(0.2, 1., -2.)];
        let mut c = Camera::default();
        let observe = |c: &mut Camera| {
            c.observe_calibration(k, view.transpose().to_cols_array_2d(), [320, 180])
        };
        assert!(observe(&mut c));
        let before = points.map(|p| image_pixel(&c, p, size));
        let delta = Vec2::new(35.5, -17.25);
        c.pan_2d(delta.to_array(), size);
        assert_eq!(c.observation_crop(size), Some([275, 118, 320, 180]));
        let anchor = before[0] + delta;
        for (p, initial) in points.into_iter().zip(before) {
            assert!(image_pixel(&c, p, size).abs_diff_eq(initial + delta, 1e-4));
        }
        c.zoom_2d(1., anchor.to_array(), size);
        for (p, initial) in points.into_iter().zip(before) {
            let expected = anchor + (initial + delta - anchor) * 1.1;
            assert!(image_pixel(&c, p, size).abs_diff_eq(expected, 1e-4));
        }
        assert_eq!(c.matrices(size[0], size[1]).0, view);
        assert!(observe(&mut c));
        assert!(image_pixel(&c, points[0], size).abs_diff_eq(before[0], 1e-4));
        assert!(c.observation_crop(size).is_some());
        c.exit_observation();
        assert_eq!(c.matrices(size[0], size[1]).0, view);
        assert!(!c.canvas_2d() && c.intrinsic.is_none() && c.vertical_fov == 60.);
    }

    #[test]
    fn zooming_out_recovers_the_native_frame_outside_the_initial_viewport() {
        let size = [100, 80];
        let k = [[150., 0., 100.], [0., 150., 60.], [0., 0., 1.]];
        let mut c = Camera::default();
        assert!(c.observe_calibration(k, Mat4::IDENTITY.to_cols_array_2d(), [200, 120]));
        assert_eq!(
            c.observation_frame(size).unwrap().bounds,
            [0., -40., 200., 80.]
        );
        assert_eq!(c.observation_crop(size), None);
        c.zoom_2d(-7., [0., 0.], size);
        assert_eq!(c.observation_crop(size), Some([0, 0, 96, 57]));
        c.pan_2d([-210., -100.], size);
        assert_eq!(c.observation_crop(size), Some([0, 0, 0, 0]));
    }

    #[test]
    fn canvas_input_translates_the_entire_in_flight_projection() {
        let mut dest = Camera::default();
        let k = [[400., 0., 120.], [0., 440., 90.], [0., 0., 1.]];
        let view = Mat4::from_translation(Vec3::new(0., 0., -3.));
        assert!(dest.observe_calibration(k, view.transpose().to_cols_array_2d(), [300, 200]));
        let start = Camera::default();
        let size = [800, 600];
        let mid = |c: &Camera| start.animated_towards(c, Duration::from_millis(70), size).0;
        let point = Vec3::new(0.5, 0.4, 0.);
        let before = image_pixel(&mid(&dest), point, size);
        dest.pan_2d([35., 16.], size);
        let after = image_pixel(&mid(&dest), point, size);
        assert!((after - before).abs_diff_eq(Vec2::new(35., 16.), 1e-4));
    }

    #[test]
    fn qt_pose_and_projection_filter_timelines() {
        // Output of GLCamera.filterAEV and filterPersp after ten 7 ms ticks.
        let start = Camera::default();
        let mut end = start.clone();
        end.target = [1., 0., 0.];
        end.set_orthographic(true);
        let size = [640, 360];
        let (mid, done) = start.animated_towards(&end, Duration::from_millis(70), size);
        assert!(!done);
        assert!((mid.target[0] - 0.78836169).abs() < 1e-6);
        let p0 = start.projection(640, 360);
        let p1 = end.projection(640, 360);
        let expected = p0 * (1. - 0.34440031) + p1 * 0.34440031;
        assert!(mid.projection(640, 360).abs_diff_eq(expected, 1e-6));
        assert_eq!(mid.animated_towards(&start, Duration::ZERO, size).0, mid);
        let (resized, _) = start.animated_towards(&end, Duration::from_millis(70), [320, 360]);
        assert!(mid
            .projection(320, 360)
            .abs_diff_eq(resized.projection(320, 360), 1e-6));
        let (final_pose, done) = mid.animated_towards(&start, Duration::from_secs(2), size);
        assert!(done);
        assert_eq!(final_pose, start);
    }

    #[test]
    fn live_orbit_reverses_within_one_or_two_rendered_frames() {
        let size = [1280, 720];
        // Simulate a 1000 Hz pointer accumulated between independent display ticks.
        for frame_ms in [4, 8, 16] {
            let mut shown = Camera::default();
            let mut target = shown.clone();
            let frame_time = Duration::from_millis(frame_ms);
            for _ in 0..40 {
                for _ in 0..frame_ms {
                    target.orbit(1., 0.);
                }
                shown = shown.track_drag(&target, frame_time, size).0;
            }
            let mut first_reverse = None;
            for frame in 1..=3 {
                for _ in 0..frame_ms {
                    target.orbit(-1., 0.);
                }
                let previous = shown.yaw;
                shown = shown.track_drag(&target, frame_time, size).0;
                if shown.yaw > previous {
                    first_reverse.get_or_insert(frame);
                }
            }
            let limit = if frame_ms < 8 { 2 } else { 1 };
            assert!(
                first_reverse.is_some_and(|frame| frame <= limit),
                "{frame_ms} ms frames"
            );
            for _ in 0..100 {
                let (pose, done) = shown.track_drag(&target, frame_time, size);
                shown = pose;
                if done {
                    break;
                }
            }
            assert_eq!(shown, target);
        }
    }

    #[test]
    fn live_drag_is_frame_rate_independent_and_settles_at_far_coordinates() {
        let size = [1280, 720];
        let mut start = Camera::default();
        start.set_orthographic(true);
        let mut end = start.clone();
        end.orbit(80., -24.);
        end.pan(40., 12., 720.);
        end.zoom(2.);
        let mut fast = start.clone();
        for _ in 0..4 {
            fast = fast.track_drag(&end, Duration::from_millis(4), size).0;
        }
        let slow = start.track_drag(&end, Duration::from_millis(16), size).0;
        let (fast_view, fast_proj) = fast.matrices(size[0], size[1]);
        let (slow_view, slow_proj) = slow.matrices(size[0], size[1]);
        assert!(fast_view.abs_diff_eq(slow_view, 2e-6));
        assert!(fast_proj.abs_diff_eq(slow_proj, 2e-6));

        start.target = [2e7, -4e7, 3.];
        end = start.clone();
        end.target[0] += 4000.;
        end.target[1] -= 1000.;
        for _ in 0..200 {
            let (pose, done) = start.track_drag(&end, Duration::from_millis(1), size);
            start = pose;
            if done {
                break;
            }
        }
        assert_eq!(start, end);
        end.target[0] += 6.;
        let (step, done) = start.track_drag(&end, Duration::from_millis(1), size);
        assert!(!done);
        assert_eq!(step.target[0], start.target[0].next_up());
    }

    #[test]
    fn arcball_tracks_a_reversed_drag_across_the_pole_without_a_roll_jump() {
        let size = [1000, 800];
        let mut start = Camera::default();
        start.set_preset(ViewPreset::PositiveZ);
        start.set_preset(ViewPreset::Free);
        start.roll = 0.5;
        let cursor = [500., 400.];
        let above = [500., 375.];
        let below = [500., 425.];
        start.arcball(cursor, above, size);
        let mut end = start.clone();
        end.arcball(above, below, size);
        let direct = start.track_drag(&end, Duration::from_millis(16), size).0;
        let mut split = start.clone();
        for _ in 0..4 {
            split = split.track_drag(&end, Duration::from_millis(4), size).0;
        }
        // Compare bases, since yaw and roll use different representations at a pole.
        let basis = |pose: &Camera| Mat3::from_quat(pose.orientation());
        assert!(basis(&direct).abs_diff_eq(basis(&split), 3e-6));
        let halfway = start.track_drag(&end, Duration::from_millis(6), size).0;
        let expected = Mat3::from_quat(start.orientation().slerp(end.orientation(), 0.5));
        assert!(basis(&halfway).abs_diff_eq(expected, 3e-6));
        let reversed = halfway.track_drag(&start, Duration::from_millis(8), size).0;
        assert!(
            reversed.orientation().angle_between(start.orientation())
                < halfway.orientation().angle_between(start.orientation())
        );
    }

    #[test]
    fn calibrated_projection_and_roll_survive_navigation() {
        let mut camera = Camera::default();
        let q = Quat::from_rotation_y(0.9) * Quat::from_rotation_z(0.6);
        let eye = Vec3::new(-0.4, 1.2, 3.);
        let view = Mat4::from_rotation_translation(q, eye).inverse();
        camera.apply_calibration(
            [[240., 15., 90.], [0., 260., 130.], [0., 0., 1.]],
            view.transpose().to_cols_array_2d(),
            [300, 240],
        );
        let (original_view, calibrated) = camera.matrices(500, 300);
        assert_eq!(original_view, view);
        camera.set_orthographic(true);
        let (ortho_view, ortho) = camera.matrices(500, 300);
        assert_eq!(ortho_view, view);
        assert!((ortho.y_axis.y - 2. / camera.distance).abs() < 1e-6);
        camera.set_orthographic(false);
        assert_eq!(camera.projection(500, 300), calibrated);
        camera.pan(10., 5., 300.);
        let (panned, lens) = camera.matrices(500, 300);
        let world_delta = q * Vec3::new(-10., 5., 0.) * (eye.length() * 0.001);
        assert!(panned.abs_diff_eq(view * Mat4::from_translation(-world_delta), 1e-5));
        assert_eq!(lens, calibrated);
        camera.zoom(1.);
        assert!((camera.distance - eye.length() * 0.94).abs() < 1e-6);
    }

    #[test]
    fn orbit_pivot_uses_transformed_selection_bounds_and_preserves_zoom() {
        let first = Object {
            positions: vec![[1., 2., 3.]],
            ..Default::default()
        };
        let second = Object {
            visible: false,
            positions: vec![[1., 0., -1.]],
            transform: Mat4::from_translation(Vec3::new(6., 0., 0.)).to_cols_array(),
            ..Default::default()
        };
        let mut camera = Camera::default();
        let before = camera.clone();
        camera.focus_objects([&first, &second].into_iter(), false);
        assert_eq!(camera.target, [4., 1., 1.]);
        assert_eq!(camera.distance, before.distance);
        assert_eq!(camera.orientation(), before.orientation());
        camera.fit(&[first, second]);
        assert_eq!(camera.target, [1., 2., 3.]);
    }

    #[test]
    fn locked_pole_views_and_arcball_drag() {
        let mut camera = Camera::default();
        camera.set_preset(ViewPreset::PositiveZ);
        let top = camera.clone();
        camera.orbit(20., -5.);
        camera.arcball([100., 100.], [125., 100.], [200, 200]);
        assert_eq!(camera, top);
        camera.set_preset(ViewPreset::Free);
        camera.arcball([100., 100.], [125., 100.], [200, 200]);
        let expected = Quat::from_rotation_y(-6. * (0.25f32 / 1.5).asin());
        assert!((camera.orientation().dot(expected).abs() - 1.).abs() < 1e-6);
        camera.set_preset(ViewPreset::NegativeZ);
        camera.pan(10., 10., 200.);
        assert!(Vec3::from(camera.target).abs_diff_eq(Vec3::new(-0.05, -0.05, 0.), 1e-6));
        camera.reset_view();
        assert_eq!(camera.preset, ViewPreset::Free);
        assert_eq!([camera.near, camera.far], [0.01, 1000.]);
        assert!(
            !camera.orthographic && camera.near < camera.distance && camera.distance < camera.far
        );
        assert!(camera.orientation().abs_diff_eq(
            Quat::from_rotation_z(135f32.to_radians()) * Quat::from_rotation_x(55f32.to_radians()),
            1e-6
        ));
    }

    #[test]
    fn view_changes_keep_default_and_edited_clipping_planes() {
        let mut camera = Camera::default();
        assert_eq!([camera.near, camera.far], [0.01, 1000.]);
        let mesh = Object {
            positions: vec![[-25., -10., 0.], [12., -10., 0.], [0., 24., 0.]],
            ..Default::default()
        };
        let intrinsics = [[260., 0., 160.], [0., 260., 120.], [0., 0., 1.]];
        let view = Mat4::from_translation(Vec3::new(0., 0., -5.));
        for [near, far] in [[0.01, 1000.], [0.05, 240.]] {
            camera.set_lens([60., near, far]);
            camera.fit(std::slice::from_ref(&mesh));
            assert_eq!([camera.near, camera.far], [near, far]);
            assert!(camera.observe_calibration(
                intrinsics,
                view.transpose().to_cols_array_2d(),
                [320, 240],
            ));
            assert_eq!([camera.near, camera.far], [near, far]);
            camera.set_preset(ViewPreset::PositiveZ);
            camera.reset_view();
            assert_eq!([camera.near, camera.far], [near, far]);
        }
    }
}
