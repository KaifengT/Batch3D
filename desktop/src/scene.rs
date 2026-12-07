use crate::batch_slice::{SliceCandidate, SlicePlan};
use batch3d_renderer::{Kind, Material, Object, Texture, srgb_to_linear};
use memmap2::Mmap;
use serde::Deserialize;
use serde_json::{Value, json};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

#[derive(Debug, Deserialize)]
struct View {
    offset: usize,
    nbytes: usize,
    dtype: String,
    shape: Vec<usize>,
}

impl View {
    fn bytes<'a>(&self, file: &'a [u8], dtype: &str, width: usize) -> Result<&'a [u8], String> {
        let expected = self.shape.iter().try_fold(width, |n, &d| n.checked_mul(d));
        if self.dtype != dtype || expected != Some(self.nbytes) {
            return Err(format!("Invalid {} array {:?}", self.dtype, self.shape));
        }
        let end = self
            .offset
            .checked_add(self.nbytes)
            .ok_or("Array size overflow")?;
        file.get(self.offset..end)
            .ok_or_else(|| "Array outside scene buffer".into())
    }

    fn floats<const N: usize>(&self, file: &[u8]) -> Result<Vec<[f32; N]>, String> {
        if self.shape.len() != 2 || self.shape[1] != N {
            return Err(format!("Expected an N × {N} array, got {:?}", self.shape));
        }
        Ok(self
            .bytes(file, "f32", 4)?
            .chunks_exact(4 * N)
            .map(|v| {
                std::array::from_fn(|i| f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap()))
            })
            .collect())
    }

    fn texture(&self, file: &[u8]) -> Result<Texture, String> {
        let &[h, w, 4] = self.shape.as_slice() else {
            return Err("Expected an RGBA texture".into());
        };
        Ok(Texture {
            width: w.try_into().map_err(|_| "Texture too wide")?,
            height: h.try_into().map_err(|_| "Texture too tall")?,
            rgba: self.bytes(file, "u8", 1)?.to_vec(),
        })
    }
}

#[derive(Deserialize)]
struct WireObject {
    id: String,
    path: Vec<String>,
    kind: String,
    size: f32,
    positions: View,
    indices: Option<View>,
    colors: Option<View>,
    normals: Option<View>,
    uv: Option<View>,
    material: Value,
}

fn field<T: serde::de::DeserializeOwned>(
    value: &Value,
    key: &str,
    default: T,
) -> Result<T, String> {
    match value.get(key) {
        Some(v) if !v.is_null() => {
            serde_json::from_value(v.clone()).map_err(|e| format!("{key}: {e}"))
        }
        _ => Ok(default),
    }
}

pub(crate) fn rt_override(base: &Material, edit: &Value) -> Result<Option<Material>, String> {
    if !edit.as_object().is_some_and(|o| !o.is_empty()) {
        return Ok(None);
    }
    let mut rt = base.clone();
    if let Some(rgb) = field::<Option<[f32; 3]>>(edit, "base_color", None)? {
        rt.base_color[..3].copy_from_slice(&srgb_to_linear(rgb));
    }
    if let Some(rgb) = field::<Option<[f32; 3]>>(edit, "emission_color", None)? {
        if rgb != [0.; 3]
            && base.emission_strength == 0.
            && base.emission_color == [0.; 3]
            && base.emission_texture.is_none()
        {
            // A color-only override on an unlit mesh keeps its prior unit intensity.
            rt.emission_strength = 1.;
        }
        rt.emission_color = srgb_to_linear(rgb);
        rt.emission_texture = None;
    }
    rt.roughness = field(edit, "roughness", rt.roughness)?;
    rt.glossiness = field(edit, "glossiness", rt.glossiness)?;
    rt.metallic = field(edit, "metallic", rt.metallic)?;
    rt.ior = field(edit, "ior", rt.ior)?;
    rt.transmission = field(edit, "transmission", rt.transmission)?;
    rt.emission_strength = field(edit, "emission_strength", rt.emission_strength)?;
    Ok(Some(rt))
}

impl WireObject {
    fn decode(self, file: &[u8]) -> Result<Object, String> {
        let value = &self.material;
        let texture = |name| -> Result<Option<Texture>, String> {
            let view: Option<View> = field(value, name, None)?;
            view.map(|v| v.texture(file)).transpose()
        };
        let mut material = Material::default();
        if self.kind != "mesh"
            || self.colors.is_some()
            || value
                .get("base_color_texture")
                .is_some_and(|texture| !texture.is_null())
        {
            material.base_color = [1.; 4];
        }
        material.base_color = field(value, "base_color", material.base_color)?;
        material.roughness = field(value, "roughness", material.roughness)?;
        material.glossiness = field(value, "glossiness", material.glossiness)?;
        material.metallic = field(value, "metallic", material.metallic)?;
        material.ior = field(value, "ior", material.ior)?;
        material.transmission = field(value, "transmission", material.transmission)?;
        material.emission_color = field(value, "emission_color", material.emission_color)?;
        material.emission_strength = field(value, "emission_strength", material.emission_strength)?;
        material.alpha_mode = field(value, "alpha_mode", material.alpha_mode)?;
        material.alpha_cutoff = field(value, "alpha_cutoff", material.alpha_cutoff)?;
        material.double_sided = field(value, "double_sided", material.double_sided)?;
        material.texture = texture("base_color_texture")?;
        material.metallic_roughness_texture = texture("metallic_roughness_texture")?;
        material.emission_texture = texture("emission_texture")?;
        material.normal_texture = texture("normal_texture")?;
        material.occlusion_texture = texture("occlusion_texture")?;
        material.nearest = value.get("texture_filter").and_then(Value::as_str) == Some("nearest");
        let positions = self.positions.floats(file)?;
        let mut indices = Vec::new();
        if let Some(view) = self.indices {
            if view.shape.len() != 2 || view.shape[1] != 3 {
                return Err("Expected triangle indices".into());
            }
            for word in view.bytes(file, "u32", 4)?.chunks_exact(4) {
                let index = u32::from_le_bytes(word.try_into().unwrap());
                if index as usize >= positions.len() {
                    return Err("Vertex index outside mesh".into());
                }
                indices.push(index);
            }
        }
        let colors = self
            .colors
            .map(|v| v.floats::<4>(file))
            .transpose()?
            .unwrap_or_default();
        let normals = self
            .normals
            .map(|v| v.floats::<3>(file))
            .transpose()?
            .unwrap_or_default();
        let uv = self
            .uv
            .map(|v| v.floats::<2>(file))
            .transpose()?
            .unwrap_or_default();
        if [colors.len(), normals.len(), uv.len()]
            .into_iter()
            .any(|n| n != 0 && n != positions.len())
        {
            return Err(format!("Vertex attribute length mismatch on {}", self.id));
        }
        let kind = match self.kind.as_str() {
            "mesh" => Kind::Mesh,
            "points" => Kind::Points,
            "lines" => Kind::Lines,
            other => return Err(format!("Unsupported primitive {other}")),
        };
        let rt_material = rt_override(&material, &value["rt_material"])?;
        let rt_color_override = value["rt_material"].get("base_color").is_some();
        Ok(Object {
            id: self.id,
            kind,
            positions,
            indices,
            colors,
            normals,
            uv,
            rt_material,
            rt_color_override,
            size: self.size,
            material,
            ..Object::default()
        })
    }
}

#[derive(Clone, Deserialize)]
pub struct Calibration {
    pub id: String,
    #[serde(default)]
    pub background_id: Option<String>,
    pub intrinsic: [[f32; 3]; 3],
    pub extrinsic: [[f32; 4]; 4],
    /// Batch3D / NumPy image shape, [height, width].
    pub resolution: [u32; 2],
}

impl Calibration {
    pub fn image_size(&self) -> [u32; 2] {
        let [height, width] = self.resolution;
        [width, height]
    }

    pub fn same_view(&self, other: &Self) -> bool {
        self.id == other.id
            && self.intrinsic == other.intrinsic
            && self.extrinsic == other.extrinsic
            && self.resolution == other.resolution
    }
}

#[derive(Deserialize)]
struct Manifest {
    version: u32,
    buffer: PathBuf,
    max_slice: i32,
    slice: i32,
    #[serde(default)]
    slice_candidates: Vec<SliceCandidate>,
    #[serde(default)]
    slice_plan: Option<SlicePlan>,
    objects: Vec<WireObject>,
    #[serde(default)]
    cameras: Vec<Calibration>,
    #[serde(default)]
    warnings: Vec<String>,
}

pub struct Scene {
    pub objects: Vec<Object>,
    pub paths: Vec<(String, Vec<String>)>,
    pub cameras: Vec<Calibration>,
    pub slice: i32,
    pub max_slice: i32,
    pub slice_candidates: Vec<SliceCandidate>,
    pub slice_plan: Option<SlicePlan>,
    pub warnings: Vec<String>,
    pub source_rt: std::collections::HashMap<String, Value>,
}

impl Manifest {
    fn unpack(self) -> Result<Scene, String> {
        if self.version != 1 {
            return Err(format!("Unsupported scene version {}", self.version));
        }
        let file = File::open(self.buffer).map_err(|e| e.to_string())?;
        // The service seals the file before replying and unlinks it only after release.
        let map = if file.metadata().map_err(|e| e.to_string())?.len() != 0 {
            Some(unsafe { Mmap::map(&file) }.map_err(|e| e.to_string())?)
        } else {
            None
        };
        let data = map.as_deref().unwrap_or_default();
        let mut objects = Vec::with_capacity(self.objects.len());
        let mut paths = Vec::with_capacity(self.objects.len());
        let mut source_rt = std::collections::HashMap::new();
        let camera_ids: std::collections::HashSet<_> = self
            .cameras
            .iter()
            .map(|camera| camera.id.as_str())
            .collect();
        for item in self.objects {
            if item.kind == "mesh" {
                source_rt.insert(item.id.clone(), item.material["rt_material"].clone());
            }
            paths.push((item.id.clone(), item.path.clone()));
            let mut object = item.decode(data)?;
            object.camera_guide =
                object.kind == Kind::Lines && camera_ids.contains(object.id.as_str());
            objects.push(object);
        }
        Ok(Scene {
            objects,
            paths,
            source_rt,
            cameras: self.cameras,
            warnings: self.warnings,
            max_slice: self.max_slice,
            slice: self.slice,
            slice_candidates: self.slice_candidates,
            slice_plan: self.slice_plan,
        })
    }
}

pub enum Load {
    Open(PathBuf),
    Merge(Vec<PathBuf>),
    Slice(i32),
    SlicePlan(SlicePlan),
    Script(Option<crate::scripting::SceneFile>),
    Clear,
}

pub(crate) fn python_command(script_name: &str) -> Result<Command, String> {
    let beside = std::env::current_exe().map_err(|e| e.to_string())?;
    let bundle = beside.parent().ok_or("Missing executable directory")?;
    let script = bundle.join("data_service").join(script_name);
    let script = if script.is_file() {
        script
    } else {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("data_service")
            .join(script_name)
    };
    let local = if cfg!(windows) {
        "python/Scripts/python.exe"
    } else {
        "python/bin/python3"
    };
    let python = std::env::var_os("BATCH3D_PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            if bundle.join(local).is_file() {
                bundle.join(local)
            } else {
                PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
            }
        });
    let mut cmd = Command::new(&python);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x08000000);
    }
    cmd.args(["-I", "-B", "-u", "-X", "utf8"])
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    Ok(cmd)
}

#[derive(Deserialize)]
pub struct Detail {
    pub name: String,
    pub type_name: String,
    pub shape: String,
    pub dtype: String,
    pub preview: String,
    pub child_count: usize,
}

#[derive(Deserialize)]
pub struct Inspection {
    pub trail: Vec<String>,
    pub node: Detail,
    pub entries: Vec<Detail>,
    pub start: usize,
    pub page: usize,
    pub page_count: usize,
}

pub struct Service {
    child: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
    seq: u64,
}

impl Service {
    pub fn start() -> Result<Self, String> {
        let mut cmd = python_command("service.py")?;
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Cannot start {:?}: {e}", cmd.get_program()))?;
        Ok(Self {
            input: child.stdin.take().unwrap(),
            output: BufReader::new(child.stdout.take().unwrap()),
            child,
            seq: 0,
        })
    }

    fn request(&mut self, mut req: Value) -> Result<Value, String> {
        self.seq += 1;
        req["id"] = self.seq.into();
        writeln!(self.input, "{req}")
            .and_then(|_| self.input.flush())
            .map_err(|e| e.to_string())?;
        let mut line = String::new();
        if self
            .output
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            return Err(
                "Python data service exited. Check its dependencies and BATCH3D_PYTHON.".into(),
            );
        }
        let reply: Value =
            serde_json::from_str(&line).map_err(|e| format!("Invalid service reply: {e}"))?;
        if reply["id"].as_u64() != Some(self.seq) {
            return Err("Unexpected reply id".into());
        }
        if reply["ok"] != true {
            return Err(reply["error"]
                .as_str()
                .unwrap_or("Data service error")
                .into());
        }
        Ok(reply)
    }

    fn read_scene(
        &mut self,
        op: Load,
        stage: bool,
        is_current: impl FnOnce() -> bool,
    ) -> Result<Option<Scene>, String> {
        // Borrow op until the reply arrives: SceneFile owns the temporary snapshot.
        let mut req = match &op {
            Load::Open(path) => json!({"op":"open","path":path}),
            Load::Merge(paths) => json!({"op":"merge","paths":paths}),
            Load::Slice(index) => json!({"op":"slice","index":index}),
            Load::SlicePlan(plan) => {
                let mut request = json!(plan);
                request["op"] = "slice_plan".into();
                request
            }
            Load::Script(file) => json!({"op":"script","path":file.as_ref().map(AsRef::as_ref)}),
            Load::Clear => json!({"op":"clear"}),
        };
        req["stage"] = stage.into();
        let mut reply = self.request(req)?;
        let scene = reply["scene"].take();
        let lease = scene["lease"]
            .as_str()
            .ok_or("Missing scene lease")?
            .to_owned();
        // A fast scrub can supersede the Python export before it returns. Release
        // the lease without copying the now-obsolete vertex and texture buffers.
        let result = if is_current() {
            serde_json::from_value::<Manifest>(scene)
                .map_err(|e| e.to_string())
                .and_then(Manifest::unpack)
                .map(Some)
        } else {
            Ok(None)
        };
        self.request(json!({"op":"release","lease":lease}))?;
        result
    }

    pub fn prepare_load(
        &mut self,
        op: Load,
        is_current: impl FnOnce() -> bool,
    ) -> Result<Option<Scene>, String> {
        self.read_scene(op, true, is_current)
    }

    pub fn settle_load(&mut self, commit: bool) -> Result<(), String> {
        self.request(json!({"op":"settle","commit":commit}))
            .map(|_| ())
    }

    #[cfg(test)]
    pub fn load(&mut self, op: Load) -> Result<Scene, String> {
        self.read_scene(op, false, || true).map(Option::unwrap)
    }
    pub fn inspect(&mut self, path: &[usize], page: usize) -> Result<Inspection, String> {
        let mut reply = self.request(json!({"op":"inspect", "path":path, "page":page}))?;
        serde_json::from_value(reply["details"].take()).map_err(|e| e.to_string())
    }

    pub fn exited(&mut self) -> bool {
        !matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        if !self.exited() {
            let _ = writeln!(self.input, "{{\"op\":\"shutdown\",\"id\":0}}");
            let _ = self.input.flush();
        }
        let _ = self.child.wait();
    }
}

pub fn supported(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|s| {
        matches!(
            s.to_ascii_lowercase().as_str(),
            "pkl" | "npy" | "npz" | "obj" | "ply" | "stl" | "pcd" | "xyz" | "glb" | "gltf"
        )
    })
}

#[cfg(test)]
#[path = "scene_tests.rs"]
mod tests;
