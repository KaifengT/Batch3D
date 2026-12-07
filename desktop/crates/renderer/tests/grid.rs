#![cfg(any(windows, target_os = "macos"))]

use batch3d_renderer::{Camera, Renderer, Settings, ViewPreset};

fn camera(x: f32, distance: f32) -> Camera {
    let mut camera = Camera::default();
    // Hold the projected grid spacing at 80 pixels/unit as the eye recedes.
    let f = 80. * distance;
    camera.apply_calibration(
        [[f, 0., 180.3], [0., f, 178.3], [0., 0., 1.]],
        [
            [1., 0., 0., -x],
            [0., 1., 0., 0.],
            [0., 0., 1., -distance],
            [0., 0., 0., 1.],
        ],
        [360, 360],
    );
    camera
}

fn pixel(frame: &[u8], x: usize, y: usize) -> [u8; 4] {
    let start = 4 * (360 * y + x);
    frame[start..start + 4].try_into().unwrap()
}

#[test]
fn grid_matches_qt_distance_and_grazing_falloff() {
    let mut r = Renderer::new().unwrap();
    let mut s = Settings {
        ssao: false,
        msaa: 1,
        show_axis: false,
        background: [0., 0., 0., 1.],
        ..Default::default()
    };
    // Qt GLWidget samples of a minor-only line and a major line.
    for (x, d, minor, major) in [
        (0., 2., [46, 192], [93, 170]),
        (0., 5., [5, 214], [73, 174]),
        (0., 10., [0, 255], [59, 196]),
        (0., 25., [0, 255], [24, 194]),
        (0., 55., [0, 255], [0, 255]),
        (10., 0.5, [2, 223], [7, 196]),
    ] {
        let frame = r.draw(&camera(x, d), &s, 360, 360).unwrap();
        for (px, reference) in [(196, minor), (260, major)] {
            let [b, g, r, a] = pixel(&frame, px, 190);
            assert_eq!([b, g], [r, r]);
            assert!(
                r.abs_diff(reference[0]) <= 2 && a.abs_diff(reference[1]) <= 2,
                "eye ({x}, 0, {d}) at x={px}: got {r}/{a}, Qt {reference:?}"
            );
        }
    }
    // The actual axis object has its own color/width and remains at full strength.
    s.show_axis = true;
    let frame = r.draw(&camera(0., 55.), &s, 360, 360).unwrap();
    assert_eq!(pixel(&frame, 220, 178), [82, 48, 176, 255]);
}

#[test]
fn light_grid_uses_paler_lines_and_keeps_distance_falloff() {
    let mut renderer = Renderer::new().unwrap();
    let mut settings = Settings {
        ssao: false,
        msaa: 1,
        show_axis: false,
        background: [0.; 4],
        ..Default::default()
    };
    let view = camera(0., 2.);
    let dark = renderer.draw(&view, &settings, 360, 360).unwrap();
    settings.light_grid = true;
    let light = renderer.draw(&view, &settings, 360, 360).unwrap();
    // Sample a minor line and a major line inside the transparent frame.
    for x in [196, 260] {
        let base = pixel(&dark, x, 190);
        let pale = pixel(&light, x, 190);
        assert!(pale[3] > 0 && pale[3] == base[3]);
        assert!(pale[..3]
            .iter()
            .zip(base)
            .all(|(&a, b)| a.saturating_sub(b) > 50));
    }
    let far = renderer.draw(&camera(0., 5.), &settings, 360, 360).unwrap();
    let near = pixel(&light, 196, 190);
    let distant = pixel(&far, 196, 190);
    assert!(distant[3] > 0 && distant[3] < near[3]);
    assert!(distant[..3]
        .iter()
        .zip(near)
        .all(|(&a, b)| a.abs_diff(b) < 8));
}

#[test]
fn side_preset_draws_grid_in_its_view_plane() {
    let mut camera = Camera::default();
    camera.apply_calibration(
        [[200., 0., 180.3], [0., 200., 178.3], [0., 0., 1.]],
        [
            [0., 1., 0., 0.],
            [0., 0., 1., 0.],
            [1., 0., 0., -3.],
            [0., 0., 0., 1.],
        ],
        [360, 360],
    );
    camera.preset = ViewPreset::PositiveX;
    let mut r = Renderer::new().unwrap();
    let s = Settings {
        ssao: false,
        msaa: 1,
        show_axis: false,
        background: [0., 0., 0., 1.],
        ..Default::default()
    };
    let yz = r.draw(&camera, &s, 360, 360).unwrap();
    camera.preset = ViewPreset::Free;
    let xy = r.draw(&camera, &s, 360, 360).unwrap();
    assert!(yz.chunks_exact(4).filter(|p| p[0] > 0).count() > 500);
    assert!(xy.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
}
