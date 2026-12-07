use super::{Kind, Load, Service};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn examples() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../example")
}

#[test]
#[ignore = "requires the Python data service dependencies; set BATCH3D_PYTHON"]
fn imports_real_textured_glb_after_failed_open() {
    let mut service = Service::start().unwrap();
    assert!(
        service
            .load(Load::Open(examples().join("missing-file.glb")))
            .is_err()
    );
    let scene = service
        .load(Load::Open(examples().join("Common fangtooth.glb")))
        .unwrap();
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    let fish = &scene.objects[0];
    assert_eq!(fish.kind, Kind::Mesh);
    assert_eq!(fish.positions.len(), 10787);
    assert_eq!(fish.indices.len(), 16939 * 3);
    assert_eq!(fish.normals.len(), fish.positions.len());
    assert_eq!(fish.uv.len(), fish.positions.len());
    let texture = fish.material.texture.as_ref().unwrap();
    assert_eq!([texture.width, texture.height], [2048, 2048]);
    assert_eq!(texture.rgba.len(), 2048 * 2048 * 4);
    assert_eq!(fish.material.normal_texture.as_ref().unwrap().width, 1024);
    assert_eq!(
        fish.material.occlusion_texture.as_ref().unwrap().width,
        2048
    );
    assert_eq!(fish.material.emission_texture.as_ref().unwrap().width, 512);
}

#[test]
#[ignore = "requires the Python data service and a desktop OpenGL context"]
fn viewport_picks_visible_textured_mesh_at_native_resolution() {
    use batch3d_renderer::{Camera, Renderer, Settings};
    let mut service = Service::start().unwrap();
    let scene = service
        .load(Load::Open(examples().join("Common fangtooth.glb")))
        .unwrap();
    let mut camera = Camera::default();
    camera.fit(&scene.objects);
    let expected = scene.objects[0].id.clone();
    let mut renderer = Renderer::new().unwrap();
    renderer.set_objects_owned(scene.objects).unwrap();
    let frame = renderer
        .draw(&camera, &Settings::default(), 1446, 1005)
        .unwrap();
    let offset = (509 * 1446 + 636) * 4;
    assert_ne!(&frame[offset..offset + 3], &frame[..3]);
    assert_eq!(renderer.pick(636, 509).as_ref(), Some(&expected));
}

fn write_numpy_fixture(write_fixture: &str) -> PathBuf {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let fixture =
        std::env::temp_dir().join(format!("batch3d-worker-{}-{nonce}.npz", std::process::id()));
    let python = std::env::var_os("BATCH3D_PYTHON")
        .unwrap_or_else(|| if cfg!(windows) { "python" } else { "python3" }.into());
    let output = Command::new(python)
        .args(["-I", "-c", write_fixture])
        .arg(&fixture)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    fixture
}

#[test]
#[ignore = "requires the Python data service dependencies; set BATCH3D_PYTHON"]
fn selective_slices_round_trip_without_replacing_unselected_objects() {
    use crate::batch_slice::{SliceLayer, SlicePlan, SliceTarget};
    let fixture = write_numpy_fixture(
        r#"
import sys
import numpy as np
cloud = np.arange(72, dtype="f").reshape(2,3,4,3)
fixed = np.array([[11., 12., 13.], [14., 15., 16.]], dtype="f")
np.savez(sys.argv[1], cloud=cloud, fixed=fixed, tglb0=fixed, tglb2=fixed + 20)
"#,
    );
    let mut service = Service::start().unwrap();
    let opened = service.load(Load::Open(fixture.clone()));
    std::fs::remove_file(fixture).unwrap();
    let full = opened.unwrap();
    let matrix = full
        .slice_candidates
        .iter()
        .find(|c| c.shape == [2, 3, 4, 3])
        .unwrap();
    assert_eq!(matrix.axes, [0, 1, 2]);
    let prefix = full
        .slice_candidates
        .iter()
        .find(|c| c.suffixes.as_deref() == Some(&[0, 2]))
        .unwrap();
    let targets = vec![
        SliceTarget {
            id: matrix.id.clone(),
            axis: 1,
        },
        SliceTarget {
            id: prefix.id.clone(),
            axis: 0,
        },
    ];
    let mut plan = SlicePlan {
        targets,
        index: 2,
        extra_bars: vec![],
    };
    let sliced = service
        .prepare_load(Load::SlicePlan(plan.clone()), || true)
        .unwrap()
        .unwrap();
    service.settle_load(true).unwrap();
    assert_eq!(sliced.slice_plan.as_ref(), Some(&plan));
    let points = sliced.objects.iter().find(|o| o.id == "cloud").unwrap();
    assert_eq!(points.positions.len(), 8);
    assert_eq!(points.positions[0], [24., 25., 26.]);
    assert_eq!(points.positions[7], [69., 70., 71.]);
    assert!(sliced.objects.iter().any(|o| o.id == "tglb2"));
    assert!(!sliced.objects.iter().any(|o| o.id == "tglb0"));
    let fixed = sliced.objects.iter().find(|o| o.id == "fixed").unwrap();
    assert_eq!(fixed.positions, [[11., 12., 13.], [14., 15., 16.]]);

    plan.extra_bars.push(SliceLayer {
        index: 1,
        targets: vec![SliceTarget {
            id: matrix.id.clone(),
            axis: 0,
        }],
    });
    let combined = service.load(Load::SlicePlan(plan.clone())).unwrap();
    let points = combined.objects.iter().find(|o| o.id == "cloud").unwrap();
    assert_eq!(points.positions.len(), 4);
    assert_eq!(points.positions[0], [60., 61., 62.]);
    assert!(combined.objects.iter().any(|o| o.id == "tglb2"));
    assert_eq!(combined.slice_plan.as_ref(), Some(&plan));
    let all = SlicePlan::default();
    let superseded = service
        .prepare_load(Load::SlicePlan(all), || false)
        .unwrap();
    assert!(superseded.is_none());
    service.settle_load(false).unwrap();
    let resumed = service.load(Load::Script(None)).unwrap();
    assert_eq!(resumed.slice_plan.as_ref(), Some(&plan));
    assert!(!resumed.objects.iter().any(|o| o.id == "tglb0"));
    let legacy = service.load(Load::Slice(-1)).unwrap();
    assert!(legacy.slice_plan.is_none());
    assert_eq!(legacy.objects.len(), full.objects.len());
}

#[test]
#[ignore = "requires the Python data service dependencies; set BATCH3D_PYTHON"]
fn decodes_rt_overrides_and_slices_reloadable_numpy_workspace() {
    let fixture = write_numpy_fixture(
        r#"
import sys
import numpy as np
vertices = np.array([[0.,0.,0.], [1.,0.,0.], [0.,1.,0.]], dtype='f')
triangle = dict(vertex=vertices, face=np.array([[0,1,2]]),
                rt_material=dict(base_color=[0.5, 0., 1.], emission_color=[0., 0.5, 0.],
                                 transmission=0.8, ior=1.7, emission_strength=4.))
np.savez(sys.argv[1], group={'glass': triangle}, points=np.arange(12).reshape(2,2,3))
"#,
    );
    let mut service = Service::start().unwrap();
    let scene = service.load(Load::Open(fixture.clone())).unwrap();
    // The worker keeps its workspace in memory between slice requests.
    std::fs::remove_file(&fixture).unwrap();
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    assert_eq!((scene.slice, scene.max_slice), (-1, 1));
    let glass = scene
        .objects
        .iter()
        .find(|o| o.id == "group/glass")
        .unwrap();
    assert_eq!(glass.indices, [0, 1, 2]);
    assert!(glass.rt_color_override);
    assert_eq!(glass.material.transmission, 0.);
    let rt = glass.rt_material.as_ref().unwrap();
    assert_eq!(rt.transmission, 0.8);
    assert_eq!(rt.ior, 1.7);
    assert!((rt.base_color[0] - 0.214041).abs() < 1e-5);
    assert!((rt.emission_color[1] - 0.214041).abs() < 1e-5);
    assert_eq!(rt.emission_strength, 4.);
    assert!(service.load(Load::Open(fixture)).is_err());
    let sliced = service.load(Load::Slice(1)).unwrap();
    assert_eq!(sliced.slice, 1);
    let points = sliced.objects.iter().find(|o| o.id == "points").unwrap();
    assert_eq!(points.positions, [[6., 7., 8.], [9., 10., 11.]]);
    let contents = service.inspect(&[0, 0], 0).unwrap();
    assert_eq!(contents.trail, ["File contents", "group", "glass"]);
    let vertex = &contents.entries[0];
    assert_eq!(
        (&*vertex.name, &*vertex.shape, &*vertex.dtype),
        ("vertex", "(3, 3)", "float32")
    );
    assert!(vertex.preview.contains("[0. 0. 0.]"));
}

#[test]
#[ignore = "requires the Python data service and a desktop OpenGL context"]
fn projects_imported_landmark_over_oriented_camera_photo() {
    use batch3d_renderer::{Camera, Renderer, Settings};
    let fixture = write_numpy_fixture(
        r#"
import sys
import numpy as np
photo = np.zeros((48, 80, 3), dtype='u1')
photo[:24, :] = [255, 0, 0]
photo[24:, :] = [0, 0, 255]
rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
eye = np.array([1., 2., 3.])
extrinsic = np.eye(4)
extrinsic[:3,:3] = rotation
extrinsic[:3,3] = -rotation @ eye
calib = dict(intrinsic=[[50.,0.,21.],[0.,64.,13.],[0.,0.,1.]], extrinsic=extrinsic,
             image=photo, depth=4.)
landmark = eye + rotation.T @ np.array([.4, -.25, -2.])
np.savez(sys.argv[1], rig={'camera_wide': calib},
         landmark=np.array([[*landmark, 0., 1., 0.]]))
"#,
    );
    let mut service = Service::start().unwrap();
    let opened = service.load(Load::Open(fixture.clone()));
    std::fs::remove_file(fixture).unwrap();
    let scene = opened.unwrap();
    assert!(scene.warnings.is_empty(), "{:?}", scene.warnings);
    let calib = &scene.cameras[0];
    assert_eq!(calib.id, "rig/camera_wide");
    assert_eq!(calib.image_size(), [80, 48]);
    let guides: Vec<_> = scene.objects.iter().filter(|o| o.camera_guide).collect();
    assert_eq!(guides.len(), 1);
    assert_eq!(guides[0].id, calib.id);
    let mut camera = Camera::default();
    assert!(camera.observe_calibration(calib.intrinsic, calib.extrinsic, calib.image_size()));
    let mut renderer = Renderer::new().unwrap();
    renderer.set_objects_owned(scene.objects).unwrap();
    let settings = Settings {
        ssao: false,
        msaa: 1,
        show_grid: false,
        show_axis: false,
        ..Default::default()
    };
    // The 80 x 48 image sits at native scale within a 120 x 78 viewport.
    let frame = renderer.draw(&camera, &settings, 120, 78).unwrap();
    let at = |x: usize, y: usize| &frame[4 * (120 * y + x)..4 * (120 * y + x) + 3];
    assert_eq!(renderer.pick(51, 36).as_deref(), Some("landmark"));
    assert_eq!(renderer.pick(26, 22).as_deref(), Some("rig/camera_wide_bg"));
    assert!(
        at(26, 22)[2].saturating_sub(at(26, 22)[0]) > 50,
        "expected red at the top of the photo"
    );
    assert!(
        at(26, 55)[0].saturating_sub(at(26, 55)[2]) > 50,
        "expected blue at the bottom of the photo"
    );
    let pixel = |frame: &[u8], x: usize, y: usize| -> [u8; 4] {
        let i = 4 * (120 * y + x);
        frame[i..i + 4].try_into().unwrap()
    };
    let border = pixel(&frame, 19, 22);
    camera.pan_2d([11., -6.], [120, 78]);
    let panned = renderer.draw(&camera, &settings, 120, 78).unwrap();
    assert_eq!(renderer.pick(62, 30).as_deref(), Some("landmark"));
    assert_eq!(renderer.pick(51, 36).as_deref(), Some("rig/camera_wide_bg"));
    assert_eq!(pixel(&panned, 30, 16), border);
    assert_eq!(pixel(&panned, 37, 16), pixel(&frame, 26, 22));
    camera.zoom_2d(2., [62., 30.], [120, 78]);
    let zoomed = renderer.draw(&camera, &settings, 120, 78).unwrap();
    assert_eq!(renderer.pick(62, 30).as_deref(), Some("landmark"));
    assert_eq!(pixel(&zoomed, 23, 16), border);
    assert_eq!(pixel(&zoomed, 118, 16), pixel(&frame, 26, 22));
    assert_eq!(camera.observation_crop([120, 78]), Some([24, 5, 96, 58]));
}
