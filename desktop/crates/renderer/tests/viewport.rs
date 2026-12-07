use batch3d_renderer::{Camera, Kind, Object, RenderMode, Renderer, Settings, ViewPreset};
use std::{thread, time::Duration};

fn triangle() -> Object {
    Object {
        id: "triangle".into(),
        kind: Kind::Mesh,
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
        colors: vec![[1., 0., 0., 1.]; 3],
        indices: vec![0, 1, 2],
        ..Default::default()
    }
}
fn camera() -> Camera {
    let mut c = Camera::default();
    c.apply_calibration(
        [[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -2.],
            [0., 0., 0., 1.],
        ],
        [64, 64],
    );
    c
}
fn settings() -> Settings {
    Settings {
        show_axis: false,
        show_grid: false,
        ssao: false,
        mode: RenderMode::Color,
        background: [0., 0., 0., 0.],
        ..Default::default()
    }
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn selection_outline_tracks_visible_geometry_and_clears() {
    let mut renderer = Renderer::new().unwrap();
    let mesh = triangle();
    renderer.set_objects(std::slice::from_ref(&mesh)).unwrap();
    let camera = camera();
    let settings = settings();
    let unselected = renderer.draw(&camera, &settings, 64, 64).unwrap();

    renderer.set_selection(Some(mesh.id.clone()));
    let selected = renderer.draw(&camera, &settings, 64, 64).unwrap();
    let center = (32 * 64 + 32) * 4;
    assert_eq!(selected[center..center + 4], unselected[center..center + 4]);
    assert!(selected
        .chunks_exact(4)
        .zip(unselected.chunks_exact(4))
        .any(|(after, before)| before[3] == 0 && after[3] == 255 && after[1] > 100));

    let mut occluder = mesh.clone();
    occluder.id = "occluder".into();
    for point in &mut occluder.positions {
        *point = [point[0] * 1.1, point[1] * 1.1, 0.3];
    }
    renderer.set_objects_owned(vec![mesh, occluder]).unwrap();
    let occluded = renderer.draw(&camera, &settings, 64, 64).unwrap();
    renderer.set_selection(None);
    assert_eq!(occluded, renderer.draw(&camera, &settings, 64, 64).unwrap());

    renderer.set_visible("occluder", false);
    assert_eq!(
        unselected,
        renderer.draw(&camera, &settings, 64, 64).unwrap()
    );
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn selection_mask_combines_and_removes_separate_objects() {
    let mut renderer = Renderer::new().unwrap();
    let mut left = triangle();
    for p in &mut left.positions {
        p[0] = p[0] * 0.25 - 0.55;
    }
    let mut right = left.clone();
    right.id = "right".into();
    for p in &mut right.positions {
        p[0] += 1.1;
    }
    let ids = [left.id.clone(), right.id.clone()];
    renderer.set_objects_owned(vec![left, right]).unwrap();
    let draw = |renderer: &mut Renderer| renderer.draw(&camera(), &settings(), 64, 64).unwrap();
    let none = draw(&mut renderer);
    renderer.set_selection(Some(ids[0].clone()));
    let one = draw(&mut renderer);
    renderer.set_selected_objects(ids.into_iter().collect());
    let two = draw(&mut renderer);
    for frame in [&one, &two] {
        assert_ne!(*frame, none);
    }
    assert_ne!(two, one);
    renderer.retain_selection(|id| id != "right");
    assert_eq!(draw(&mut renderer), one);
}

#[test]
fn default_environment_resolves_its_srgb_tint_before_scaling() {
    let environment = Settings::default().environment;
    assert_eq!(environment.color, [255, 247, 230]);
    assert_eq!(environment.intensity, 0.55);
    for (actual, expected) in
        environment
            .radiance()
            .into_iter()
            .zip([0.55, 0.511_561, 0.435_213_86])
    {
        assert!((actual - expected).abs() < 1e-6);
    }
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn surface_defaults_and_glossiness_reach_raster_shading() {
    let mut gl = Renderer::new().unwrap();
    let mut mesh = triangle();
    mesh.colors.clear();
    let defaults = &mesh.material;
    assert_eq!(defaults.roughness, 1.);
    assert_eq!(defaults.glossiness, 0.1);
    assert_eq!(defaults.emission_strength, 0.);
    assert_eq!(defaults.emission_color, [0.; 3]);
    let mut s = settings();
    s.msaa = 1;
    let c = camera();
    gl.set_objects(std::slice::from_ref(&mesh)).unwrap();
    let color = gl.draw(&c, &s, 64, 64).unwrap();
    let offset = (32 * 64 + 32) * 4;
    assert_eq!(&color[offset..offset + 4], &[202, 237, 255, 255]);

    s.mode = RenderMode::Shaded;
    mesh.normals = vec![[0., 0.382_683_43, 0.923_879_5]; 3];
    mesh.material.base_color = [0., 0., 0., 1.];
    mesh.material.roughness = 0.45;
    gl.set_objects(std::slice::from_ref(&mesh)).unwrap();
    let soft = gl.draw(&c, &s, 64, 64).unwrap();
    mesh.material.glossiness = 1.;
    gl.set_objects_owned(vec![mesh]).unwrap();
    let full = gl.draw(&c, &s, 64, 64).unwrap();
    assert!(
        full[offset] > soft[offset] + 10,
        "soft {}, full {}",
        soft[offset],
        full[offset]
    );
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn axis_views_project_and_pick_at_the_qt_reference_pixels() {
    use ViewPreset::*;
    let marker = Object {
        id: "landmark".into(),
        kind: Kind::Points,
        positions: vec![[1., 0.5, 0.75]],
        size: 3.,
        ..Default::default()
    };
    let mut gl = Renderer::new().unwrap();
    gl.set_objects_owned(vec![marker]).unwrap();
    let mut c = Camera::default();
    c.distance = 5.;
    // Original GLCamera.setViewPreset, 128×96 orthographic framebuffer.
    for (preset, x, y) in [
        (PositiveX, 73, 33),
        (NegativeX, 54, 33),
        (PositiveY, 44, 33),
        (NegativeY, 83, 33),
        (PositiveZ, 83, 38),
        (NegativeZ, 83, 57),
    ] {
        c.set_preset(preset);
        let frame = gl.draw(&c, &settings(), 128, 96).unwrap();
        assert_eq!(frame[4 * (128 * y + x) + 3], 255, "{preset:?}");
        assert_eq!(gl.pick(x as u32, y as u32).as_deref(), Some("landmark"));
    }
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn sensor_frame_and_camera_guides_follow_the_observed_view() {
    let mut gl = Renderer::new().unwrap();
    let guide = Object {
        id: "frustum".into(),
        kind: Kind::Lines,
        positions: vec![[-0.5, 0., -1.], [0.5, 0., -1.]],
        size: 5.,
        camera_guide: true,
        ..Default::default()
    };
    gl.set_objects_owned(vec![guide]).unwrap();
    let k = [[40., 0., 30.], [0., 45., 20.], [0., 0., 1.]];
    let view = [
        [1., 0., 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., 0.],
        [0., 0., 0., 1.],
    ];
    let mut c = Camera::default();
    c.apply_calibration(k, view, [60, 40]);
    let s = settings();
    gl.draw(&c, &s, 100, 80).unwrap();
    assert_eq!(gl.pick(50, 40).as_deref(), Some("frustum"));

    assert!(c.observe_calibration(k, view, [60, 40]));
    assert_eq!(c.observation_crop([100, 80]), Some([20, 20, 60, 40]));
    let framed = gl.draw(&c, &s, 100, 80).unwrap();
    let alpha = |x: usize, y: usize| framed[(y * 100 + x) * 4 + 3];
    assert!(alpha(0, 0).abs_diff(179) <= 1);
    assert_eq!(alpha(19, 40), 255); // outer border
    assert_eq!(alpha(20, 40), 0); // first sensor pixel
    assert_eq!(alpha(50, 40), 0);
    assert_eq!(gl.pick(50, 40), None);
    c.pan_2d([8., 4.], [100, 80]);
    let panned = gl.draw(&c, &s, 100, 80).unwrap();
    assert_eq!(c.observation_crop([100, 80]), Some([28, 24, 60, 40]));
    assert_eq!(panned[(44 * 100 + 27) * 4 + 3], 255);
    assert_eq!(panned[(44 * 100 + 28) * 4 + 3], 0);
    assert!(panned[(40 * 100 + 19) * 4 + 3].abs_diff(179) <= 1);

    c.zoom_2d(4., [50., 40.], [100, 80]);
    let zoomed = gl.draw(&c, &s, 100, 80).unwrap();
    assert_eq!(c.observation_crop([100, 80]), Some([18, 17, 82, 58]));
    assert_eq!(
        zoomed[(40 * 100 + 12) * 4 + 3],
        255,
        "zoom scales the border"
    );
    assert_eq!(
        zoomed[(40 * 100 + 99) * 4 + 3],
        0,
        "an offscreen edge has no artificial border"
    );
    let depth = gl.capture_depth().unwrap();
    assert_eq!((depth.width, depth.height), (82, 58));
    c.pan_2d([200., 0.], [100, 80]);
    let outside = gl.draw(&c, &s, 100, 80).unwrap();
    assert!(outside
        .chunks_exact(4)
        .all(|pixel| pixel[3].abs_diff(179) <= 1));
    assert!(gl.capture_depth().is_err());
    c.exit_observation();
    gl.draw(&c, &s, 100, 80).unwrap();
    assert_eq!(gl.pick(50, 40).as_deref(), Some("frustum"));
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn framebuffer_picking_and_transparency() {
    let mut gl = Renderer::new().expect("desktop OpenGL 4.1");
    let mut o = triangle();
    gl.set_objects(&[o.clone()]).unwrap();
    let c = camera();
    let s = settings();
    let frame = gl.draw(&c, &s, 64, 64).unwrap();
    let center = (32 * 64 + 32) * 4;
    assert_eq!(&frame[center..center + 4], &[0, 0, 255, 255]);
    assert_eq!(gl.pick(32, 32).as_deref(), Some("triangle"));
    assert_eq!(gl.pick(0, 0), None);
    gl.set_visible("triangle", false);
    assert!(gl.draw(&c, &s, 64, 64).unwrap().iter().all(|&v| v == 0));
    assert_eq!(gl.pick(32, 32), None);
    o.material.base_color[3] = 0.5;
    gl.set_objects(&[o]).unwrap();
    let f = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(f[center + 2], 255);
    assert!((126..=129).contains(&f[center + 3]));
    let mut ss = s;
    ss.msaa = 1;
    assert_eq!(gl.draw(&c, &ss, 100, 70).unwrap().len(), 100 * 70 * 4);
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn backs_are_shaded_and_follow_the_same_picking_and_depth_rules() {
    let mut gl = Renderer::new().unwrap();
    let mut mesh = triangle();
    mesh.normals = vec![[0., 0., 1.]; 3];
    mesh.material.double_sided = false;
    let c = camera();
    let mut s = settings();
    s.msaa = 1;
    s.mode = RenderMode::Shaded;
    s.ssao = true;
    let offset = (32 * 64 + 32) * 4;
    gl.set_objects(std::slice::from_ref(&mesh)).unwrap();
    let front = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(front[offset + 3], 255);
    let depth = gl.capture_depth().unwrap().pixels[32 * 64 + 32];

    // Check both vertex normals that follow the winding and inconsistent normals.
    mesh.indices.swap(1, 2);
    for z in [-1., 1.] {
        mesh.normals.fill([0., 0., z]);
        gl.set_objects(std::slice::from_ref(&mesh)).unwrap();
        let back = gl.draw(&c, &s, 64, 64).unwrap();
        assert_eq!(&front[offset..offset + 4], &back[offset..offset + 4]);
        assert_eq!(gl.pick(32, 32).as_deref(), Some("triangle"));
        assert!(gl.surface_point(32, 32).is_some());
        assert_eq!(gl.capture_depth().unwrap().pixels[32 * 64 + 32], depth);
    }

    s.force_double_sided = false;
    let culled = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(culled[offset + 3], 0);
    assert_eq!(gl.pick(32, 32), None);
    assert_eq!(gl.surface_point(32, 32), None);
    assert_eq!(gl.capture_depth().unwrap().pixels[32 * 64 + 32], 1000);
    mesh.material.double_sided = true;
    gl.set_objects_owned(vec![mesh]).unwrap();
    let authored = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(&front[offset..offset + 4], &authored[offset..offset + 4]);
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn depth_capture_and_rotation_center_use_camera_space() {
    let mut gl = Renderer::new().unwrap();
    gl.set_objects_owned(vec![triangle()]).unwrap();
    let mut c = camera();
    c.set_lens([55., 0.1, 44.]);
    c.set_preset(ViewPreset::PositiveZ);
    c.distance = 5.5;
    gl.draw(&c, &settings(), 64, 64).unwrap();
    let depth = gl.capture_depth().unwrap();
    assert_eq!((depth.width, depth.height), (64, 64));
    assert_eq!(depth.pixels[32 * 64 + 32], 5);
    assert_eq!(depth.pixels[0], 44);
    assert_eq!(gl.surface_point(0, 0), None);
    let center = gl.surface_point(36, 32).unwrap();
    assert!(center[0].hypot(center[1]) > 0.3);
    assert!(center[2].abs() < 1e-4, "{center:?}");
    c.center_on(center);
    assert_eq!(c.target, center);

    assert!(c.observe_calibration(
        [[24., 0., 16.], [0., 24., 10.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -3.25],
            [0., 0., 0., 1.]
        ],
        [32, 20],
    ));
    gl.draw(&c, &settings(), 64, 64).unwrap();
    let depth = gl.capture_depth().unwrap();
    assert_eq!((depth.width, depth.height), (32, 20));
    assert_eq!(depth.pixels[10 * 32 + 16], 3);
    assert_eq!(depth.pixels[0], 44);
    assert_eq!(gl.surface_point(32, 32), None);
    assert_eq!(gl.pick(32, 32).as_deref(), Some("triangle"));
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn line_width_and_two_pickable_arrow_wings() {
    use batch3d_renderer::{LineArrows, ObjectDisplay};
    let mut gl = Renderer::new().unwrap();
    let line = |id: &str, y| Object {
        id: id.into(),
        kind: Kind::Lines,
        positions: vec![[-1., y, 0.], [1., y, 0.]],
        ..Default::default()
    };
    gl.set_objects_owned(vec![line("upper", 0.6), line("lower", -0.6)])
        .unwrap();
    let c = camera();
    let mut s = settings();
    let footprint = |frame: &[u8]| frame.chunks_exact(4).filter(|p| p[3] > 0).count();
    let thin = gl.draw(&c, &s, 64, 64).unwrap();
    for id in ["upper", "lower"] {
        gl.set_object_display(id, ObjectDisplay { size: 5. });
    }
    let wide = gl.draw(&c, &s, 64, 64).unwrap();
    assert!(footprint(&wide) > 2 * footprint(&thin));

    s.show_line_arrows = true;
    s.line_arrows = LineArrows {
        size: 0.7,
        relative: true,
    };
    let relative = gl.draw(&c, &s, 64, 64).unwrap();
    assert!(footprint(&relative) > footprint(&wide) + 200);
    // At x=45, these pixels lie on the two wings of each unselected line.
    let wings = [(10, "upper"), (22, "upper"), (41, "lower"), (53, "lower")];
    for (y, id) in wings {
        assert_eq!(gl.pick(45, y).as_deref(), Some(id));
    }

    s.line_arrows.relative = false;
    let absolute = gl.draw(&c, &s, 64, 64).unwrap();
    assert!(footprint(&absolute) < footprint(&relative));
    for (y, id) in wings {
        assert_eq!(gl.pick(45, y).as_deref(), Some(id));
    }

    s.show_line_arrows = false;
    assert_eq!(gl.draw(&c, &s, 64, 64).unwrap(), wide);
    for (y, _) in wings {
        assert_eq!(gl.pick(45, y), None);
    }
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn top_down_texture_and_depth_order() {
    let mut mesh = triangle();
    mesh.positions = vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]];
    mesh.uv = vec![[0., 0.], [1., 0.], [1., 1.], [0., 1.]];
    mesh.colors.clear();
    mesh.indices = vec![0, 1, 2, 0, 2, 3];
    mesh.material.texture = Some(batch3d_renderer::Texture {
        width: 2,
        height: 2,
        rgba: vec![
            255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255,
        ],
    });
    let marker = Object {
        id: "marker".into(),
        kind: Kind::Points,
        positions: vec![[0., 0., 0.2]],
        colors: vec![[0., 1., 0., 1.]],
        size: 7.,
        ..Default::default()
    };
    let mut gl = Renderer::new().unwrap();
    let line = Object {
        id: "segment".into(),
        kind: Kind::Lines,
        size: 7.,
        positions: vec![[-0.6, -0.7, 0.25], [0.6, -0.7, 0.25]],
        ..Default::default()
    };
    gl.set_objects_owned(vec![mesh, marker, line]).unwrap();
    let mut s = settings();
    s.mode = RenderMode::Textured;
    let frame = gl.draw(&camera(), &s, 64, 64).unwrap();
    let top = (20 * 64 + 32) * 4;
    let bottom = (44 * 64 + 32) * 4;
    assert!(frame[top + 2] > frame[top]);
    assert!(frame[bottom] > frame[bottom + 2]);
    assert_eq!(gl.pick(32, 32).as_deref(), Some("marker"));
    assert_eq!(gl.pick(32, 20).as_deref(), Some("triangle"));
    assert_eq!(gl.pick(32, 54).as_deref(), Some("segment"));
}

#[test]
#[ignore = "requires installed OptiX plugin, PTX and a compatible NVIDIA driver"]
fn real_optix_composited_frame() {
    let mut gl = Renderer::new().unwrap();
    let hidden_marker = Object {
        id: "behind".into(),
        kind: Kind::Points,
        positions: vec![[0., 0., -0.2]],
        colors: vec![[0., 1., 0., 1.]],
        size: 11.,
        ..Default::default()
    };
    gl.set_objects_owned(vec![triangle(), hidden_marker])
        .unwrap();
    let mut s = settings();
    s.pathtrace = true;
    s.max_samples = 1;
    s.denoise = false;
    let c = camera();
    gl.draw(&c, &s, 64, 64).unwrap();
    assert!(!gl.status().effective_rt);
    thread::sleep(Duration::from_millis(210));
    let f = gl.draw(&c, &s, 64, 64).unwrap();
    assert!(gl.status().effective_rt, "{:?}", gl.status());
    assert_eq!(gl.status().samples, 1);
    assert!(f[(32 * 64 + 32) * 4 + 2] > 0);
    assert_eq!(f[(32 * 64 + 32) * 4 + 3], 255);
    assert_eq!(gl.pick(32, 32).as_deref(), Some("triangle"));
    s.max_samples = 2;
    let f = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(gl.status().samples, 2);
    gl.set_visible("behind", false);
    assert_eq!(
        gl.draw(&c, &s, 64, 64).unwrap(),
        f,
        "opaque RT mesh must hide point behind it"
    );
    gl.set_selection(Some("triangle".into()));
    assert_ne!(gl.draw(&c, &s, 64, 64).unwrap(), f);
    assert!(gl.status().effective_rt);
    assert_eq!(gl.status().samples, 2);
    gl.set_selection(None);
    assert_eq!(gl.draw(&c, &s, 64, 64).unwrap(), f);
    s.exposure = -2.;
    assert_ne!(gl.draw(&c, &s, 64, 64).unwrap(), f);
    assert_eq!(gl.status().samples, 2);
    gl.set_rt_material(
        "triangle",
        Some(batch3d_renderer::Material {
            base_color: [0., 0., 1., 1.],
            ..Default::default()
        }),
        true,
    );
    let raster_preview = gl.draw(&c, &s, 64, 64).unwrap();
    let center = (32 * 64 + 32) * 4;
    assert_eq!(&raster_preview[center..center + 4], &[0, 0, 255, 255]);
    thread::sleep(Duration::from_millis(210));
    let blue = gl.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(gl.status().samples, 1);
    assert!(blue[center] > blue[center + 2] + 20);
    let mut moving = c;
    moving.orbit(10., 0.);
    gl.draw(&moving, &s, 64, 64).unwrap();
    assert_eq!(gl.status().samples, 0);
    assert!(!gl.status().effective_rt);

    // After a preset snaps to orthographic, the first raster preview and
    // resumed tracer must agree on coverage away from the antialiased edge.
    moving.set_preset(ViewPreset::PositiveZ);
    let preview = gl.draw(&moving, &s, 64, 64).unwrap();
    thread::sleep(Duration::from_millis(210));
    let traced = gl.draw(&moving, &s, 64, 64).unwrap();
    assert!(gl.status().effective_rt);
    assert_eq!(gl.status().samples, 1);
    let alpha = |frame: &[u8], x: usize, y: usize| frame[(y * 64 + x) * 4 + 3];
    assert_eq!(alpha(&preview, 32, 32), 255);
    assert_eq!(alpha(&preview, 2, 2), 0);
    for y in 1..63 {
        for x in 1..63 {
            let a = alpha(&preview, x, y);
            if (a == 0 || a == 255)
                && (y - 1..=y + 1).all(|j| (x - 1..=x + 1).all(|i| alpha(&preview, i, j) == a))
            {
                assert_eq!(alpha(&traced, x, y), a, "orthographic coverage at {x},{y}");
            }
        }
    }

    // A real OptiX sample and its raster preview must use the same off-axis
    // rays after panning and zooming a calibrated camera.
    moving.observe_calibration(
        [[32., 0., 10.], [0., 36., 15.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -2.],
            [0., 0., 0., 1.],
        ],
        [40, 40],
    );
    moving.pan_2d([18., 9.], [64, 64]);
    moving.zoom_2d(2., [40., 36.], [64, 64]);
    let raster = gl.draw(&moving, &s, 64, 64).unwrap();
    assert!(!gl.status().effective_rt);
    thread::sleep(Duration::from_millis(210));
    let rt = gl.draw(&moving, &s, 64, 64).unwrap();
    assert!(gl.status().effective_rt);
    for frame in [&raster, &rt] {
        assert_eq!(alpha(frame, 40, 36), 255);
        assert!(alpha(frame, 22, 27).abs_diff(179) <= 1);
        assert_eq!(
            &frame[(27 * 64 + 27) * 4..(27 * 64 + 28) * 4],
            &raster[(27 * 64 + 27) * 4..(27 * 64 + 28) * 4]
        );
        assert_eq!(alpha(frame, 27, 27), 255);
    }
}

#[test]
#[cfg(any(windows, target_os = "macos"))]
fn unavailable_plugin_keeps_raster_scene() {
    // Isolate plugin discovery from the real RTX test running in parallel.
    if std::env::var_os("BATCH3D_TEST_PLUGIN_MISSING").is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "unavailable_plugin_keeps_raster_scene"])
            .env("BATCH3D_TEST_PLUGIN_MISSING", "1")
            .env(
                "BATCH3D_OPTIX_DIR",
                std::env::temp_dir().join(format!("batch3d-no-plugin-{}", std::process::id())),
            )
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stdout)
        );
        return;
    }
    let mut gl = Renderer::new().unwrap();
    gl.set_objects(&[triangle()]).unwrap();
    let mut s = settings();
    let c = camera();
    let raster = gl.draw(&c, &s, 64, 64).unwrap();
    s.pathtrace = true;
    gl.draw(&c, &s, 64, 64).unwrap();
    thread::sleep(Duration::from_millis(210));
    assert_eq!(gl.draw(&c, &s, 64, 64).unwrap(), raster);
    assert!(gl.status().reason.is_some());
    assert!(!gl.status().effective_rt);
    s.pathtrace = false;
    assert_eq!(gl.draw(&c, &s, 64, 64).unwrap(), raster);
    assert!(gl.status().reason.is_none());
}
