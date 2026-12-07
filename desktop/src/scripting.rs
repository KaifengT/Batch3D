use crate::scene::python_command;
use async_channel::{Receiver, Sender};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};
use std::thread;

#[derive(Debug)]
struct SessionDirectory(PathBuf);

impl SessionDirectory {
    fn create() -> Result<Arc<Self>, String> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let parent = std::env::temp_dir();
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!("batch3d-script-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Arc::new(Self(path))),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Cannot create script session directory: {e}")),
            }
        }
    }
}

impl Drop for SessionDirectory {
    fn drop(&mut self) {
        // This directory was exclusively created for this session. It also owns
        // partial files left by a reset while NumPy was writing a snapshot.
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Keep this lease until the scene loader acknowledges the operation.
#[derive(Debug)]
pub struct SceneFile {
    path: PathBuf,
    _directory: Arc<SessionDirectory>,
}

impl SceneFile {
    fn from_event(path: &Path, directory: &Arc<SessionDirectory>) -> Result<Self, String> {
        let name = path.file_name().ok_or("Missing script scene filename")?;
        let file = directory.0.join(name);
        if path.extension().and_then(|s| s.to_str()) != Some("pkl")
            || (path != Path::new(name) && path.canonicalize().ok() != file.canonicalize().ok())
            || !fs::symlink_metadata(&file).is_ok_and(|m| m.file_type().is_file())
        {
            return Err(
                "Python returned a scene outside its session directory or a missing .pkl file"
                    .into(),
            );
        }
        Ok(Self {
            path: file,
            _directory: directory.clone(),
        })
    }
}

impl AsRef<Path> for SceneFile {
    fn as_ref(&self) -> &Path {
        &self.path
    }
}

impl Drop for SceneFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Debug)]
pub enum Event {
    Ready,
    Output { stream: String, text: String },
    Done { more: bool },
    Panel(Value),
    Command(Value),
    Scene { path: SceneFile },
    Exited(String),
}

fn decode(line: &str, directory: &Arc<SessionDirectory>) -> Result<Event, String> {
    let data: Value =
        serde_json::from_str(line).map_err(|e| format!("Invalid script reply: {e}"))?;
    let string = |field: &str| {
        data[field]
            .as_str()
            .ok_or_else(|| format!("Missing {field} in script reply"))
    };
    match string("event")? {
        "ready" => Ok(Event::Ready),
        "output" => Ok(Event::Output {
            stream: string("stream")?.into(),
            text: string("text")?.into(),
        }),
        "done" => Ok(Event::Done {
            more: data["more"].as_bool().unwrap_or(false),
        }),
        "panel" => Ok(Event::Panel(data)),
        "command" => Ok(Event::Command(data)),
        "scene" => Ok(Event::Scene {
            path: SceneFile::from_event(Path::new(string("path")?), directory)?,
        }),
        tag => Err(format!("Unknown script event {tag}")),
    }
}

pub struct Session {
    child: Option<Child>,
    input: mpsc::Sender<Value>,
    directory: Arc<SessionDirectory>,
}

impl Session {
    pub fn start() -> Result<(Self, Receiver<Event>), String> {
        let directory = SessionDirectory::create()?;
        let mut command = python_command("script_service.py")?;
        let mut child = command
            .arg(&directory.0)
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("Cannot start Python at {:?}: {e}", command.get_program()))?;
        let mut stdin = child.stdin.take().expect("piped script stdin");
        let stdout = child.stdout.take().expect("piped script stdout");
        let stderr = child.stderr.take().expect("piped script stderr");
        let (input, requests) = mpsc::channel::<Value>();
        let (events, receiver) = async_channel::bounded(256);
        // input.write can block on a full OS pipe while Python is executing.
        thread::spawn(move || {
            for request in requests {
                if writeln!(stdin, "{request}")
                    .and_then(|_| stdin.flush())
                    .is_err()
                {
                    break;
                }
            }
        });
        let diagnostics = events.clone();
        thread::spawn(move || {
            for line in BufReader::new(stderr).split(b'\n').map_while(Result::ok) {
                if report(&diagnostics, String::from_utf8_lossy(&line).into_owned()).is_err() {
                    break;
                }
            }
        });
        let snapshots = directory.clone();
        thread::spawn(move || {
            let mut exit = "Python script session exited.".to_string();
            for line in BufReader::new(stdout).lines() {
                let line = match line {
                    Ok(line) => line,
                    Err(e) => {
                        exit = format!("Cannot read Python script output: {e}");
                        break;
                    }
                };
                let sent = match decode(&line, &snapshots) {
                    Ok(event) => events.send_blocking(event),
                    Err(e) => report(&events, e),
                };
                if sent.is_err() {
                    return;
                }
            }
            let _ = events.send_blocking(Event::Exited(exit));
        });
        Ok((
            Self {
                child: Some(child),
                input,
                directory,
            },
            receiver,
        ))
    }

    fn send(&self, value: Value) -> Result<(), String> {
        self.input
            .send(value)
            .map_err(|_| "Python script session exited".into())
    }

    pub fn run_file(&self, path: &Path) -> Result<(), String> {
        let path = std::path::absolute(path).map_err(|e| e.to_string())?;
        self.send(json!({"op":"run_file","path":path.to_str().ok_or("Invalid script path")?}))
    }

    pub fn console(&self, code: &str) -> Result<(), String> {
        self.send(json!({"op":"console","code":code}))
    }

    pub fn widget_event(&self, id: &str, value: Value) -> Result<(), String> {
        self.send(json!({"op":"widget_event","id":id,"value":value}))
    }

    pub fn host_event(&self, name: &str, value: Value) -> Result<(), String> {
        self.send(json!({"op":"host_event","name":name,"value":value}))
    }

    pub fn state(&self, state: Value) -> Result<(), String> {
        self.send(json!({"op":"state","state":state}))
    }

    pub fn clear_scene(&self) -> Result<(), String> {
        self.send(json!({"op":"clear_scene"}))
    }
}

fn report(sender: &Sender<Event>, text: String) -> Result<(), async_channel::SendError<Event>> {
    sender.send_blocking(Event::Output {
        stream: "stderr".into(),
        text: format!("{text}\n"),
    })
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(mut child) = self.child.take() {
            // A script may be sleeping or looping forever. Reset cannot rely on
            // the interpreter returning to its command loop to read a shutdown.
            let _ = child.kill();
            let directory = self.directory.clone();
            thread::spawn(move || {
                let _ = child.wait();
                drop(directory);
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queued_scene_outlives_the_interpreter_directory_handle() {
        let directory = SessionDirectory::create().unwrap();
        let snapshot = directory.0.join("scene.pkl");
        fs::write(&snapshot, b"scene").unwrap();
        let event = decode(
            &json!({"event":"scene","path":snapshot}).to_string(),
            &directory,
        )
        .unwrap();
        drop(directory);
        assert!(snapshot.is_file());
        drop(event);
        assert!(!snapshot.exists());
        assert!(!snapshot.parent().unwrap().exists());
    }

    #[test]
    fn cannot_claim_a_different_sessions_file_with_the_same_name() {
        let directory = SessionDirectory::create().unwrap();
        let other = SessionDirectory::create().unwrap();
        for root in [&directory, &other] {
            fs::write(root.0.join("scene.pkl"), b"test").unwrap();
        }
        assert!(SceneFile::from_event(&other.0.join("scene.pkl"), &directory).is_err());
        assert!(other.0.join("scene.pkl").is_file());
    }

    #[test]
    #[ignore = "requires the Python script service dependencies; set BATCH3D_PYTHON"]
    fn script_process_shares_console_callbacks_and_publishes_loadable_scenes() {
        use crate::scene::{Load, Service};
        use std::time::{Duration, Instant};

        fn replies(events: &Receiver<Event>, expected_more: bool) -> Vec<Event> {
            let deadline = Instant::now() + Duration::from_secs(30);
            let mut replies = Vec::new();
            loop {
                match events.try_recv() {
                    Ok(Event::Done { more }) => {
                        assert_eq!(more, expected_more);
                        return replies;
                    }
                    Ok(Event::Exited(reason)) => panic!("{reason}: {replies:?}"),
                    Ok(event) => replies.push(event),
                    Err(async_channel::TryRecvError::Empty) if Instant::now() < deadline => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(e) => panic!("No completion from interpreter: {e}: {replies:?}"),
                }
            }
        }

        fn output(events: &[Event]) -> String {
            events
                .iter()
                .filter_map(|event| match event {
                    Event::Output { text, .. } => Some(text.as_str()),
                    _ => None,
                })
                .collect()
        }

        let fixture = SessionDirectory::create().unwrap();
        fs::write(fixture.0.join("local_numbers.py"), "factor = 6").unwrap();
        let file = fixture.0.join("test_script.py");
        fs::write(
            &file,
            r#"from local_numbers import factor
import numpy as np
p = ui.panel('My tools', id='test')
p.button('Say hi', lambda: print('hi', app.state['marker'], factor))
app.on('viewport.pick', lambda value: print('picked', value['uv']))
b3d.add({'points': np.array([[1., 2., 3.]])})
"#,
        )
        .unwrap();
        let (session, events) = Session::start().unwrap();
        session.run_file(&file).unwrap();
        let mut created = replies(&events, false);
        let button = created
            .iter()
            .find_map(|event| match event {
                Event::Panel(panel) => panel["layout"]["children"][0]["id"].as_str(),
                _ => None,
            })
            .unwrap_or_else(|| panic!("Missing button: {created:?}"))
            .to_owned();
        assert!(
            created
                .iter()
                .any(|event| matches!(event, Event::Command(command)
            if command["command"] == "app.listen" && command["value"]["name"] == "viewport.pick"))
        );
        let scene = created
            .drain(..)
            .find_map(|event| match event {
                Event::Scene { path } => Some(path),
                _ => None,
            })
            .expect("Missing scene snapshot");
        let snapshot = scene.as_ref().to_owned();
        let loaded = Service::start()
            .unwrap()
            .load(Load::Script(Some(scene)))
            .unwrap();
        assert_eq!(loaded.objects[0].positions, [[1., 2., 3.]]);
        assert!(!snapshot.exists());

        session.console("factor * 7").unwrap();
        assert!(output(&replies(&events, false)).contains("42"));
        session.console("factor = 7").unwrap();
        replies(&events, false);
        session.console("for item in [factor]:").unwrap();
        replies(&events, true);
        session.state(json!({"marker":"new state"})).unwrap();
        session.widget_event(&button, Value::Null).unwrap();
        assert!(output(&replies(&events, true)).contains("hi new state 7"));
        session.console("    print(item + 1)").unwrap();
        replies(&events, true);
        session.console("").unwrap();
        assert!(output(&replies(&events, false)).contains("8"));
        session
            .host_event("viewport.pick", json!({"uv":[4,9]}))
            .unwrap();
        assert!(output(&replies(&events, false)).contains("picked [4, 9]"));
    }
}
