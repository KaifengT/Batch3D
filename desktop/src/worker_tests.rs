use super::*;
use batch3d_renderer::{Kind, Object, RenderMode};

#[test]
fn explicit_object_edits_follow_matching_keys_across_files() {
    let (input, commands) = mpsc::channel();
    let (events, received) = async_channel::unbounded();
    let key = "group/samples";
    let primitive = |id: &str, kind, size| Object {
        id: id.to_owned(),
        kind,
        size,
        positions: match kind {
            Kind::Mesh => vec![[0.; 3]; 3],
            Kind::Lines => vec![[0.; 3]; 2],
            Kind::Points => vec![[0.; 3]],
        },
        ..Object::default()
    };
    let open = |ticket, objects: Vec<Object>| {
        let scene = Scene {
            source_rt: objects
                .iter()
                .filter(|o| o.kind == Kind::Mesh)
                .map(|o| (o.id.clone(), Value::Null))
                .collect(),
            paths: objects
                .iter()
                .map(|o| (o.id.clone(), vec![o.id.clone()]))
                .collect(),
            objects,
            cameras: vec![],
            warnings: vec![],
            slice: -1,
            max_slice: -1,
            slice_candidates: vec![],
            slice_plan: None,
        };
        let commit = SceneCommit {
            source: None,
            layer_generation: Arc::new(AtomicU64::new(ticket)),
            script_update: false,
            accepted: mpsc::channel().0,
        };
        input
            .send(Input::Scene(ticket, scene, true, Some(commit)))
            .unwrap();
    };
    let display = |size| ObjectDisplay { size };
    let material = MaterialEdit {
        roughness: Some(0.25),
        ..Default::default()
    };
    open(
        1,
        vec![
            primitive(key, Kind::Points, 2.),
            primitive("other samples", Kind::Points, 8.),
            primitive("body", Kind::Mesh, 1.),
            primitive("axis", Kind::Lines, 3.),
        ],
    );
    input
        .send(Input::Visible(1, vec![key.into()], false))
        .unwrap();
    input
        .send(Input::Size(1, vec![key.into(), "other samples".into()], 8.))
        .unwrap();
    input
        .send(Input::Material(
            1,
            vec!["body".into()],
            MaterialPatch::all(material.clone()),
        ))
        .unwrap();
    open(2, vec![]);
    open(
        3,
        vec![
            primitive(key, Kind::Lines, 4.),
            primitive("body", Kind::Points, 5.),
        ],
    );
    input
        .send(Input::Display(3, key.into(), display(6.)))
        .unwrap();
    open(
        4,
        vec![
            primitive(key, Kind::Points, 1.),
            primitive("other samples", Kind::Points, 3.),
            primitive("group~1samples", Kind::Points, 7.),
            primitive("body", Kind::Mesh, 1.),
            primitive("axis", Kind::Lines, 9.),
        ],
    );
    input
        .send(Input::Material(
            4,
            vec!["body".into()],
            MaterialPatch::all(MaterialEdit::default()),
        ))
        .unwrap();
    input
        .send(Input::Visible(4, vec![key.into()], true))
        .unwrap();
    open(
        5,
        vec![
            primitive(key, Kind::Lines, 1.),
            primitive("body", Kind::Mesh, 1.),
        ],
    );
    drop(input);
    render_loop(
        commands,
        &events,
        Arc::new(AtomicU64::new(5)),
        Interrupt::default(),
        CameraPreferences::default(),
        Settings::default(),
    )
    .unwrap();
    let mut scenes = HashMap::new();
    while let Ok(event) = received.try_recv() {
        match event {
            Event::Loaded(ticket, meta) => {
                scenes.insert(ticket, meta);
            }
            Event::Error(msg) | Event::LoadError(_, msg) => panic!("{msg}"),
            _ => {}
        }
    }
    assert_eq!(scenes[&3].displays[key].1.size, 4.);
    assert!(scenes[&3].hidden.contains(key));
    assert!(!scenes[&3].materials.contains_key("body"));
    assert_eq!(scenes[&4].materials["body"], material);
    assert_eq!(scenes[&4].displays[key].1.size, 8.);
    assert_eq!(scenes[&4].displays["other samples"].1.size, 8.);
    assert_eq!(scenes[&4].displays["group~1samples"].1.size, 7.);
    assert_eq!(scenes[&4].displays["axis"].1, display(9.));
    assert_eq!(scenes[&4].hidden, HashSet::from([key.to_owned()]));
    assert_eq!(scenes[&5].displays[key].1.size, 6.);
    assert!(scenes[&5].hidden.is_empty());
    assert!(scenes[&5].materials.is_empty());
}

#[test]
fn material_edits_inherit_the_incoming_mesh_texture_and_unedited_fields() {
    let saved = ObjectOverrides {
        material: Some(MaterialEdit {
            metallic: Some(0.7),
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut mesh = Object::default();
    mesh.material.texture = Some(batch3d_renderer::Texture {
        width: 1,
        height: 1,
        rgba: vec![1, 2, 3, 255],
    });
    saved
        .apply(&mut mesh, Some(&serde_json::json!({"roughness": 0.25})))
        .unwrap();
    let rt = mesh.rt_material.unwrap();
    assert_eq!(rt.metallic, 0.7);
    assert_eq!(rt.roughness, 0.25);
    assert_eq!(rt.texture.unwrap().rgba, [1, 2, 3, 255]);
}

#[test]
fn drag_reverses_on_the_next_frame_independently_of_mouse_report_rate() {
    let start = Instant::now();
    let size = [960, 640];
    let trace = |reports_per_frame: u32| {
        let mut motion = CameraMotion::default();
        let frame_time = Duration::from_millis(16);
        let mut displayed = vec![motion.sample(start, size, frame_time).yaw];
        for frame in 1..=12 {
            let dx = if frame <= 6 { 16. } else { -16. };
            for _ in 0..reports_per_frame {
                motion.drag(|c| c.orbit(dx / reports_per_frame as f32, 0.));
            }
            displayed.push(
                motion
                    .sample(start + Duration::from_millis(frame * 16), size, frame_time)
                    .yaw,
            );
        }
        assert!(
            displayed[7] > displayed[6],
            "first reversed frame kept moving forward"
        );
        for frame in 13..=75 {
            if motion.transition.is_none() {
                break;
            }
            motion.sample(start + Duration::from_millis(frame * 16), size, frame_time);
        }
        assert!(
            motion.transition.is_none(),
            "drag kept drawing after release"
        );
        assert!((motion.target.yaw - displayed[0]).abs() < 1e-5);
        displayed
    };
    let low_rate = trace(2); // 125 Hz
    let high_rate = trace(16); // 1000 Hz
    assert!(
        low_rate
            .iter()
            .zip(high_rate)
            .all(|(a, b)| (a - b).abs() < 1e-5)
    );
}

#[test]
fn dragging_during_a_projection_change_keeps_its_original_timeline() {
    let start = Instant::now();
    let size = [960, 640];
    let mut from = Camera::default();
    from.set_preset(ViewPreset::PositiveZ);
    let mut to = from.clone();
    to.set_preset(ViewPreset::Free);
    let mut motion = CameraMotion {
        target: to.clone(),
        transition: Some(CameraTransition::Animated {
            from: from.clone(),
            start,
        }),
    };
    let elapsed = Duration::from_millis(48);
    motion.sample(start + elapsed / 2, size, DEFAULT_FRAME_INTERVAL);
    motion.drag(|c| c.orbit(12., 6.));
    from.preset = ViewPreset::Free;
    from.orbit(12., 6.);
    to.orbit(12., 6.);
    assert_eq!(
        motion.sample(start + elapsed, size, DEFAULT_FRAME_INTERVAL),
        from.animated_towards(&to, elapsed, size).0
    );
    assert_eq!(
        motion.sample(start + Duration::from_secs(3), size, DEFAULT_FRAME_INTERVAL),
        to
    );
    assert!(motion.transition.is_none());
}

#[test]
fn camera_snap_preference_applies_to_new_scenes_and_allows_manual_selection() {
    let (input, commands) = mpsc::channel();
    let (events, received) = async_channel::unbounded();
    let latest = Arc::new(AtomicU64::new(1));
    let worker_latest = latest.clone();
    let load = |ticket, id: &str| {
        let background = format!("{id}-background");
        let scene = Scene {
            objects: vec![Object {
                id: background.clone(),
                positions: vec![[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]],
                indices: vec![0, 1, 2],
                ..Object::default()
            }],
            paths: vec![(background.clone(), vec![background.clone()])],
            cameras: vec![Calibration {
                id: id.into(),
                background_id: Some(background),
                intrinsic: [[32., 0., 16.], [0., 32., 16.], [0., 0., 1.]],
                extrinsic: [
                    [1., 0., 0., 0.],
                    [0., 1., 0., 0.],
                    [0., 0., 1., 0.],
                    [0., 0., 0., 1.],
                ],
                resolution: [32, 32],
            }],
            warnings: vec![],
            source_rt: HashMap::new(),
            slice: -1,
            max_slice: -1,
            slice_candidates: vec![],
            slice_plan: None,
        };
        latest.store(ticket, Ordering::Release);
        input.send(Input::Scene(ticket, scene, true, None)).unwrap();
    };
    input.send(Input::AutoSnapCamera(false)).unwrap();
    input.send(Input::Resize(64, 64)).unwrap();
    load(1, "first");
    let worker = std::thread::spawn(move || {
        render_loop(
            commands,
            &events,
            worker_latest,
            Interrupt::default(),
            CameraPreferences::default(),
            Settings::default(),
        )
        .unwrap();
    });

    let (forward, results) = mpsc::channel();
    let relay = std::thread::spawn(move || {
        while let Ok(event) = received.recv_blocking() {
            if forward.send(event).is_err() {
                break;
            }
        }
    });
    let next = || results.recv_timeout(Duration::from_secs(10)).unwrap();
    loop {
        match next() {
            Event::Frame { crop, .. } => {
                assert!(crop.is_none());
                break;
            }
            Event::LoadError(_, err) => panic!("load failed: {err}"),
            _ => {}
        }
    }
    let observation = || loop {
        match next() {
            Event::CameraState { observation, .. } => break observation,
            Event::LoadError(_, err) => panic!("load failed: {err}"),
            _ => {}
        }
    };
    let context_hit = |request, size| {
        input
            .send(Input::ContextMenuAt(1, request, [32, 32], size))
            .unwrap();
        loop {
            if let Event::ContextMenu(1, result, hit) = next() {
                assert_eq!(result, request);
                break hit;
            }
        }
    };
    assert!(context_hit(1, [65, 64]).is_none());
    let hit = context_hit(2, [64, 64]).expect("camera image was not picked");
    assert_eq!(hit.camera.as_deref(), Some("first"));
    assert!(hit.surface.is_some());
    input
        .send(Input::Calibrate(1, hit.camera.unwrap()))
        .unwrap();
    assert_eq!(observation().as_deref(), Some("first"));
    input.send(Input::AutoFitScene(false)).unwrap();
    input.send(Input::AutoSnapCamera(true)).unwrap();
    load(2, "second");
    assert_eq!(observation().as_deref(), Some("second"));

    input.send(Input::AutoSnapCamera(false)).unwrap();
    load(3, "second");
    assert_eq!(observation(), None);
    drop(input);
    worker.join().unwrap();
    relay.join().unwrap();
}

#[test]
fn opening_a_file_preserves_the_current_view_when_auto_fit_is_disabled() {
    let (input, commands) = mpsc::channel();
    let (events, received) = async_channel::unbounded();
    let latest = Arc::new(AtomicU64::new(1));
    let worker_latest = latest.clone();
    let load = |generation, positions| {
        let scene = Scene {
            objects: vec![Object {
                id: "landmarks".into(),
                kind: Kind::Points,
                positions,
                size: 5.,
                ..Object::default()
            }],
            paths: vec![],
            cameras: vec![],
            warnings: vec![],
            source_rt: HashMap::new(),
            slice: -1,
            max_slice: -1,
            slice_candidates: vec![],
            slice_plan: None,
        };
        latest.store(generation, Ordering::Release);
        input
            .send(Input::Scene(generation, scene, true, None))
            .unwrap();
    };
    input.send(Input::Resize(96, 96)).unwrap();
    let original = vec![[15., -0.75, 0.], [16., 0.75, 0.]];
    let extended = [original.clone(), vec![[95., 0., 0.]]].concat();
    load(1, original);
    let worker = std::thread::spawn(move || {
        render_loop(
            commands,
            &events,
            worker_latest,
            Interrupt::default(),
            CameraPreferences::default(),
            Settings {
                show_grid: false,
                show_axis: false,
                mode: RenderMode::Color,
                msaa: 1,
                ..Default::default()
            },
        )
        .unwrap();
    });
    let (forward, results) = mpsc::channel();
    let relay = std::thread::spawn(move || {
        while let Ok(event) = received.recv_blocking() {
            if forward.send(event).is_err() {
                break;
            }
        }
    });
    let frame = |ticket| {
        let mut loaded = false;
        loop {
            match results.recv_timeout(Duration::from_secs(10)).unwrap() {
                Event::Loaded(generation, metadata) if ticket == generation => {
                    assert!(metadata.new_file);
                    loaded = true;
                }
                Event::Frame {
                    generation, bgra, ..
                } if ticket == generation => {
                    assert!(loaded);
                    return bgra;
                }
                Event::LoadError(_, error) | Event::Error(error) => panic!("{error}"),
                _ => {}
            }
        }
    };

    let first = frame(1);
    assert!(first.chunks_exact(4).any(|pixel| pixel[3] != 0));
    input.send(Input::AutoFitScene(false)).unwrap();
    load(2, extended.clone());
    input.send(Input::Presented).unwrap();
    assert!(frame(2) == first, "a new file changed the preserved view");

    input.send(Input::AutoFitScene(true)).unwrap();
    load(3, extended);
    input.send(Input::Presented).unwrap();
    let fitted = frame(3);
    assert!(fitted.chunks_exact(4).any(|pixel| pixel[3] != 0));
    assert!(
        fitted != first,
        "re-enabled auto-fit did not reframe the scene"
    );

    drop(input);
    worker.join().unwrap();
    relay.join().unwrap();
}

#[test]
fn camera_transition_presents_intermediate_frames_and_settles_without_more_input() {
    let markers = Object {
        id: "landmarks".into(),
        kind: Kind::Points,
        positions: vec![[1., 0.5, 0.75], [-0.6, 1., 0.3]],
        size: 5.,
        ..Default::default()
    };
    let settings = Settings {
        show_grid: false,
        show_axis: false,
        mode: RenderMode::Color,
        msaa: 1,
        ..Default::default()
    };
    let (width, height) = (128, 96);
    let mut gl = Renderer::new().unwrap();
    gl.set_objects(std::slice::from_ref(&markers)).unwrap();
    let mut end = Camera::default();
    end.set_preset(ViewPreset::PositiveZ);
    // The worker emits scene coverage for compositing onto the glass viewport.
    let mut scene_settings = settings.clone();
    scene_settings.background[3] = 0.;
    let expected = gl.draw(&end, &scene_settings, width, height).unwrap();

    let (input, commands) = mpsc::channel();
    let (events, received) = async_channel::unbounded();
    let (send_frame, frames) = mpsc::channel();
    let relay = std::thread::spawn(move || {
        while let Ok(e) = received.recv_blocking() {
            match e {
                Event::Frame { bgra, .. } => send_frame.send(bgra).unwrap(),
                Event::Error(e) => panic!("render worker: {e}"),
                _ => {}
            }
        }
    });
    input.send(Input::Resize(width, height)).unwrap();
    input.send(Input::Settings(settings)).unwrap();
    input
        .send(Input::Scene(
            1,
            Scene {
                objects: vec![markers],
                paths: vec![],
                cameras: vec![],
                warnings: vec![],
                source_rt: HashMap::new(),
                slice: -1,
                max_slice: -1,
                slice_candidates: vec![],
                slice_plan: None,
            },
            false,
            None,
        ))
        .unwrap();
    let worker = std::thread::spawn(move || {
        render_loop(
            commands,
            &events,
            Arc::new(AtomicU64::new(1)),
            Interrupt::default(),
            CameraPreferences::default(),
            Settings::default(),
        )
        .unwrap();
    });
    let first = frames.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_ne!(first, expected);
    input
        .send(Input::CameraEdit(CameraEdit::Preset(ViewPreset::PositiveZ)))
        .unwrap();
    // The UI still owns the first frame. Changing the destination must not queue more.
    assert!(matches!(
        frames.recv_timeout(Duration::from_millis(20)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    input.send(Input::Presented).unwrap();
    let mut intermediate = false;
    let mut last = first.clone();
    let deadline = Instant::now() + Duration::from_secs(6);
    while let Ok(frame) = frames.recv_timeout(Duration::from_millis(350)) {
        assert!(Instant::now() < deadline, "settled camera kept rendering");
        intermediate |= frame != first && frame != expected;
        last = frame;
        input.send(Input::Presented).unwrap();
    }
    assert!(intermediate, "camera jumped straight to its endpoint");
    assert!(
        last == expected,
        "the worker stopped before reaching the preset"
    );
    drop(input);
    worker.join().unwrap();
    relay.join().unwrap();
}
