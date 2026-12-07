#![cfg(any(windows, target_os = "macos"))]

use batch3d_renderer::{
    Camera, Kind, Light, LightGuideDraft, LightSource, Object, RenderMode, Renderer, Settings,
};

fn camera() -> Camera {
    let mut camera = Camera::default();
    camera.apply_calibration(
        [[50., 0., 32.], [0., 50., 32.], [0., 0., 1.]],
        [
            [1., 0., 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., -2.],
            [0., 0., 0., 1.],
        ],
        [64, 64],
    );
    camera
}

fn settings() -> Settings {
    Settings {
        pathtrace: true,
        show_axis: false,
        show_grid: false,
        studio_lights: false,
        background: [0.; 4],
        max_samples: 1,
        denoise: false,
        mode: RenderMode::Color,
        ..Default::default()
    }
}

fn point() -> Light {
    Light {
        kind: 1,
        color: [0., 1., 0.],
        position: [0., 0., 0.5],
        radius: 0.2,
        ..Default::default()
    }
}

#[test]
fn live_guides_are_visible_but_cannot_be_picked() {
    let mut renderer = Renderer::new().unwrap();
    let s = settings();
    let c = camera();
    let baseline = renderer.draw(&c, &s, 64, 64).unwrap();
    renderer.set_light_guide_draft(Some(LightGuideDraft {
        enabled: true,
        lights: vec![point()],
        ..Default::default()
    }));
    let guided = renderer.draw(&c, &s, 64, 64).unwrap();
    let first_green = guided
        .chunks_exact(4)
        .position(|pixel| pixel == [0, 255, 0, 255])
        .expect("point light guide should be visible in the viewport");
    assert_eq!(
        renderer.pick(first_green as u32 % 64, first_green as u32 / 64),
        None
    );
    renderer.set_light_guide_draft(None);
    assert_eq!(renderer.draw(&c, &s, 64, 64).unwrap(), baseline);
}

#[test]
#[ignore = "requires installed OptiX plugin, PTX and a compatible NVIDIA driver"]
fn only_committed_enabled_lighting_changes_reset_accumulation() {
    let mut renderer = Renderer::new().unwrap();
    renderer
        .set_objects_owned(vec![Object {
            id: "receiver".into(),
            kind: Kind::Mesh,
            positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
            ..Default::default()
        }])
        .unwrap();
    let mut s = settings();
    s.lights.push(LightSource {
        name: "Key".into(),
        enabled: true,
        light: point(),
    });
    let c = camera();
    renderer.draw(&c, &s, 64, 64).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(210));
    let baseline = renderer.draw(&c, &s, 64, 64).unwrap();
    assert!(renderer.status().effective_rt, "{:?}", renderer.status());
    assert_eq!(renderer.status().samples, 1);

    s.lights[0].name = "Green key".into();
    assert_eq!(renderer.draw(&c, &s, 64, 64).unwrap(), baseline);
    assert_eq!(renderer.status().samples, 1);

    renderer.set_light_guide_draft(Some(LightGuideDraft {
        enabled: true,
        // The draft moves and recolors the light, but only the guide should update.
        lights: vec![Light {
            color: [1., 0., 0.],
            position: [0.8, 0.4, 0.5],
            ..point()
        }],
        ..Default::default()
    }));
    let guided = renderer.draw(&c, &s, 64, 64).unwrap();
    assert_ne!(guided, baseline);
    assert_eq!(renderer.status().samples, 1);
    renderer.set_light_guide_draft(None);
    assert_eq!(renderer.draw(&c, &s, 64, 64).unwrap(), baseline);

    s.lights[0].enabled = false;
    s.light_guides = true;
    renderer.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(renderer.status().samples, 0);
    std::thread::sleep(std::time::Duration::from_millis(210));
    let unlit = renderer.draw(&c, &s, 64, 64).unwrap();
    assert_eq!(renderer.status().samples, 1);
    assert!(!unlit.chunks_exact(4).any(|pixel| pixel == [0, 255, 0, 255]));
    assert_ne!(unlit, baseline);
}
