#![cfg(any(windows, target_os = "macos"))]

use batch3d_renderer::{Camera, Object, RenderMode, Renderer, Settings};

const SIZE: u32 = 960;

fn quad(id: &str, positions: [[f32; 3]; 4]) -> Object {
    Object {
        id: id.into(),
        positions: positions.to_vec(),
        indices: vec![0, 1, 2, 0, 2, 3],
        ..Default::default()
    }
}

fn camera(distance: f32) -> Camera {
    let mut camera = Camera::default();
    camera.apply_calibration(
        [[810., 15., 459.], [0., 840., 492.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -distance],
            [0., 0., 0., 1.],
        ],
        [SIZE, SIZE],
    );
    camera
}

fn settings() -> Settings {
    Settings {
        mode: RenderMode::AmbientOcclusion,
        background: [0.; 4],
        show_grid: false,
        show_axis: false,
        ..Default::default()
    }
}

fn pixel(frame: &[u8], x: u32, y: u32) -> &[u8] {
    let start = ((y * SIZE + x) * 4) as usize;
    &frame[start..start + 4]
}

#[test]
fn unoccluded_slope_has_no_ssao_bands() {
    let mut renderer = Renderer::new().unwrap();
    let mut plane = quad(
        "slope",
        [
            // All SSAO probes from the sampled patch stay on this plane.
            [-14., -14., -18.2],
            [14., -14., 9.8],
            [14., 14., 18.2],
            [-14., 14., -9.8],
        ],
    );
    let mut camera = camera(40.);
    for orthographic in [false, true] {
        if orthographic {
            // Face along +Y, with the same slope in camera space.
            for p in &mut plane.positions {
                *p = [p[0], -p[2], p[1]];
            }
            camera.fit(std::slice::from_ref(&plane));
            camera.yaw = 0.;
            camera.pitch = 0.;
            camera.orthographic = true;
            camera.zoom(18.); // Inspect a patch while preserving the fitted clipping range.
        }
        renderer.set_objects(std::slice::from_ref(&plane)).unwrap();
        for msaa in [1, 4] {
            let mut s = settings();
            s.msaa = msaa;
            let frame = renderer.draw(&camera, &s, SIZE, SIZE).unwrap();
            let mut minimum = 255;
            for y in 465..507 {
                for x in 440..479 {
                    let p = pixel(&frame, x, y);
                    assert_eq!(p[3], 255, "missing plane coverage");
                    minimum = minimum.min(p[0]);
                }
            }
            assert!(minimum >= 253, "self-occlusion on flat slope: minimum {minimum}/255, orthographic={orthographic}, MSAA={msaa}");
            if !orthographic {
                assert_eq!(pixel(&frame, 10, 10), &[0; 4]);
            }
        }
    }
}

const STEP_SIZE: u32 = 360;

fn step_camera() -> Camera {
    let mut c = Camera::default();
    c.apply_calibration(
        [[300., 0., 180.], [0., 300., 180.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -3.],
            [0., 0., 0., 1.],
        ],
        [STEP_SIZE; 2],
    );
    c
}

fn depth_step(height: f32) -> [Object; 2] {
    let mut floor = quad(
        "floor",
        [
            [-1.6, -1.6, 0.],
            [1.6, -1.6, 0.],
            [1.6, 1.6, 0.],
            [-1.6, 1.6, 0.],
        ],
    );
    let mut ledge = quad(
        "ledge",
        [
            [-1.2, -1., height],
            [0., -1., height],
            [0., 1., height],
            [-1.2, 1., height],
        ],
    );
    floor.normals = vec![[0., 0., 1.]; 4];
    ledge.normals = floor.normals.clone();
    [floor, ledge]
}

fn receiver_mean(frame: &[u8], start: usize, end: usize) -> f32 {
    let mut sum = 0;
    for y in 150..210 {
        for x in start..end {
            let i = 4 * (y * STEP_SIZE as usize + x);
            assert_eq!(frame[i + 3], 255);
            sum += u32::from(frame[i]);
        }
    }
    sum as f32 / (60 * (end - start)) as f32
}

#[test]
fn shallow_seam_stays_clear_while_a_deeper_ledge_shades_the_receiver() {
    let mut renderer = Renderer::new().unwrap();
    let camera = step_camera();
    let mut s = settings();
    s.msaa = 1;
    // Original Qt GLWidget, same calibration, default 64-sample kernel (seed 0).
    // The projected edge stays at x=180. Change only its depth and the clear color.
    for (background, qt) in [
        ([1.; 4], [254.94, 244.00, 248.89, 248.16]),
        ([0.10, 0.11, 0.13, 1.], [254.08, 215.20, 232.80, 230.34]),
    ] {
        s.background = background;
        let mut render_ledge = |height| {
            renderer.set_objects(&depth_step(height)).unwrap();
            renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap()
        };
        let shallow = render_ledge(0.018);
        let deep = render_ledge(0.45);
        for (region, measured, reference) in [
            ("shallow seam", receiver_mean(&shallow, 180, 184), qt[0]),
            ("deep contact", receiver_mean(&deep, 180, 184), qt[1]),
            ("recess beyond 12 px", receiver_mean(&deep, 194, 206), qt[2]),
            ("receiver silhouette", receiver_mean(&deep, 310, 316), qt[3]),
        ] {
            assert!(
                (measured - reference).abs() <= 1.5,
                "{region} on {background:?}: measured {measured}, Qt reference {reference}"
            );
        }
    }
}

#[test]
fn screen_occlusion_only_attenuates_ambient_lighting() {
    let mut renderer = Renderer::new().unwrap();
    let mut objects = depth_step(0.45);
    // Keep both the emissive term and the sum with direct lighting below saturation.
    let albedo = 0.45;
    objects[0].material.base_color = [albedo, albedo, albedo, 1.];
    objects[0].material.emission_color = [0.4; 3];
    objects[0].material.emission_strength = 1.;
    renderer.set_objects(&objects).unwrap();
    let camera = step_camera();
    let mut s = settings();
    s.msaa = 1;
    let mut draw = |mode, ssao| {
        s.mode = mode;
        s.ssao = ssao;
        renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap()
    };
    let ao = receiver_mean(&draw(RenderMode::AmbientOcclusion, true), 181, 187);
    let lit = receiver_mean(&draw(RenderMode::Shaded, false), 181, 187);
    let lit_with_ao = receiver_mean(&draw(RenderMode::Shaded, true), 181, 187);
    assert!(lit < 250., "fixture lighting is saturated");
    let expected_loss = (255. - ao) * albedo * 0.7;
    assert!(expected_loss > 2., "fixture has no measurable AO");
    assert!(
        (lit - lit_with_ao - expected_loss).abs() < 1.2,
        "lighting attenuation was {}, expected {expected_loss}",
        lit - lit_with_ao
    );
    for mode in [RenderMode::Color, RenderMode::Normals] {
        assert!(
            draw(mode, false) == draw(mode, true),
            "{mode:?} changed when SSAO was toggled"
        );
    }
}

#[test]
fn adjustable_kernel_and_magnitude_change_occlusion() {
    let mut renderer = Renderer::new().unwrap();
    renderer.set_objects(&depth_step(0.45)).unwrap();
    let camera = step_camera();
    let mut s = settings();
    s.msaa = 1;
    let default = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    s.ssao_kernel = 128;
    let dense = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    assert_ne!(dense, default);
    s.ssao_strength = 1.;
    let weak = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    assert!(receiver_mean(&weak, 190, 199) > receiver_mean(&dense, 190, 199) + 5.);
}

#[test]
fn smooth_fold_uses_the_normals_shared_by_its_two_faces() {
    let mut renderer = Renderer::new().unwrap();
    // Both faces belong to one mesh. Their shared vertices carry the averaged
    // normal at the bottom of the fold; the outside vertices use the face normal.
    let mesh = Object {
        id: "smooth-fold".into(),
        positions: vec![
            [-1.6, -1.6, 1.2],
            [0., -1.6, 0.],
            [1.6, -1.6, 1.2],
            [-1.6, 1.6, 1.2],
            [0., 1.6, 0.],
            [1.6, 1.6, 1.2],
        ],
        normals: [[0.6, 0., 0.8], [0., 0., 1.], [-0.6, 0., 0.8]].repeat(2),
        indices: vec![0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4],
        ..Default::default()
    };
    renderer.set_objects(std::slice::from_ref(&mesh)).unwrap();
    let camera = step_camera();
    let mut s = settings();
    s.msaa = 1;
    let smooth = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    s.flat_shading = true;
    let flat = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    let smooth_bottom = receiver_mean(&smooth, 180, 188);
    let flat_bottom = receiver_mean(&flat, 180, 188);
    assert!(smooth_bottom > flat_bottom + 1.,
        "expected smooth vertex normals to soften the crease: smooth {smooth_bottom}, flat {flat_bottom}");

    s.flat_shading = false;
    assert!(smooth == renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap());

    // Splitting faces into UV islands duplicates vertices while preserving the surface.
    let split = Object {
        id: "split-uv".into(),
        positions: mesh
            .indices
            .iter()
            .map(|&i| mesh.positions[i as usize])
            .collect(),
        normals: mesh
            .indices
            .iter()
            .map(|&i| mesh.normals[i as usize])
            .collect(),
        uv: [[0., 0.], [1., 0.], [0., 1.]].repeat(4),
        ..Default::default()
    };
    renderer.set_objects(&[split]).unwrap();
    let split_frame = renderer.draw(&camera, &s, STEP_SIZE, STEP_SIZE).unwrap();
    assert!(smooth == split_frame, "splitting the UVs introduced a seam");
}
