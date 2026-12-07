use crate::scene::supported;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::SystemTime;
use std::{fs, io};

pub(crate) mod dialog;

pub(crate) fn remember_directory(directory: &Path, cx: &mut gpui_kit::App) {
    if let Ok(directory) = std::path::absolute(directory) {
        #[cfg(windows)]
        let directory = PathBuf::from(friendly_path(&directory));
        crate::preferences::Preferences::update(cx, |p| p.last_open_path = Some(directory));
    }
}

#[derive(Eq, PartialEq, Ord, PartialOrd)]
enum Part {
    Number(usize, String),
    Text(String),
}

pub(crate) fn name_key(path: &Path) -> impl Ord + use<> {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let mut parts = Vec::new();
    let mut rest = name.as_ref();
    while !rest.is_empty() {
        let number = rest.as_bytes()[0].is_ascii_digit();
        let end = rest
            .find(|c: char| c.is_ascii_digit() != number)
            .unwrap_or(rest.len());
        let (run, tail) = rest.split_at(end);
        if number {
            // Compare numeric substrings of any length without integer overflow.
            let digits = run.trim_start_matches('0');
            parts.push(Part::Number(digits.len(), digits.to_owned()));
        } else {
            parts.push(Part::Text(run.to_lowercase()));
        }
        rest = tail;
    }
    parts
}

pub fn matches(name: &str, filter: &str) -> bool {
    let filter = filter.trim().to_lowercase();
    let name = name.to_lowercase();
    if !filter.contains(['*', '?']) {
        return name.contains(&filter);
    }
    let pattern: Vec<_> = filter.chars().collect();
    let chars: Vec<_> = name.chars().collect();
    let (mut i, mut j, mut star) = (0, 0, None);
    while i < chars.len() {
        match pattern.get(j) {
            Some('*') => {
                star = Some((i, j));
                j += 1;
            }
            Some(c) if *c == '?' || *c == chars[i] => {
                i += 1;
                j += 1;
            }
            _ => {
                let Some((previous, wildcard)) = star else {
                    return false;
                };
                i = previous + 1;
                j = wildcard + 1;
                star = Some((i, wildcard));
            }
        }
    }
    pattern[j..].iter().all(|&c| c == '*')
}

pub(crate) fn matches_file(name: &str, path: &str, filter: &str) -> bool {
    matches(name, filter)
        || (path != name && matches(&path.replace('\\', "/"), &filter.replace('\\', "/")))
}

#[derive(Clone, Default)]
pub struct Sources {
    folders: HashSet<PathBuf>,
    files: HashSet<PathBuf>,
}

pub struct FileEntry {
    pub path: PathBuf,
    pub modified: Option<SystemTime>,
    pub size: Option<u64>,
}

impl Sources {
    pub fn single_folder(&self) -> Option<&Path> {
        (self.folders.len() == 1)
            .then(|| self.folders.iter().next())
            .flatten()
            .map(PathBuf::as_path)
    }

    pub fn scan(&self, recursive: bool) -> Result<Vec<FileEntry>, String> {
        let mut files: HashSet<_> = self.files.iter().filter(|p| p.is_file()).cloned().collect();
        for dir in &self.folders {
            list_folder(dir, recursive, &mut files)?;
        }
        Ok(files
            .into_iter()
            .map(|path| {
                let metadata = fs::metadata(&path).ok();
                FileEntry {
                    path,
                    modified: metadata.as_ref().and_then(|meta| meta.modified().ok()),
                    size: metadata.map(|meta| meta.len()),
                }
            })
            .collect())
    }
}

pub struct Listing {
    pub files: Vec<FileEntry>,
    pub sources: Sources,
    pub requested: Option<PathBuf>,
}

impl Listing {
    pub fn directory(&self) -> Option<&Path> {
        self.requested
            .as_deref()
            .and_then(Path::parent)
            .or_else(|| self.sources.folders.iter().min().map(PathBuf::as_path))
    }
}

fn list_folder(root: &Path, recursive: bool, files: &mut HashSet<PathBuf>) -> Result<(), String> {
    let mut folders = vec![root.to_owned()];
    while let Some(dir) = folders.pop() {
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(e)
                if dir != root
                    && matches!(
                        e.kind(),
                        io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied
                    ) =>
            {
                continue;
            }
            Err(e) => return Err(format!("{}: {e}", dir.display())),
        };
        for entry in entries {
            let entry = entry.map_err(|e| format!("{}: {e}", dir.display()))?;
            let path = entry.path();
            // DirEntry::file_type does not follow directory symlinks.
            if recursive && entry.file_type().is_ok_and(|kind| kind.is_dir()) {
                folders.push(path);
            } else if supported(&path) && path.is_file() {
                files.insert(path);
            }
        }
    }
    Ok(())
}

/// Blocking filesystem work. Run on the desktop background executor.
pub fn enumerate(paths: Vec<PathBuf>, recursive: bool) -> Result<Listing, String> {
    let expand_file = paths.len() == 1;
    let mut sources = Sources::default();
    let mut requested = None;
    for path in paths {
        let path = fs::canonicalize(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if path.is_dir() {
            sources.folders.insert(path);
        } else if supported(&path) && path.is_file() {
            if expand_file && let Some(parent) = path.parent() {
                sources.folders.insert(parent.to_owned());
            }
            requested.get_or_insert_with(|| path.clone());
            sources.files.insert(path);
        }
    }
    let files = sources.scan(recursive)?;
    if files.is_empty() && sources.folders.is_empty() {
        return Err("No supported scene files in this selection".into());
    }
    Ok(Listing {
        files,
        sources,
        requested,
    })
}

pub fn friendly_path(path: &Path) -> String {
    let name = path.display().to_string();
    #[cfg(windows)]
    {
        if let Some(unc) = name.strip_prefix(r"\\?\UNC\") {
            return format!(r"\\{unc}");
        }
        if let Some(local) = name.strip_prefix(r"\\?\") {
            return local.to_owned();
        }
    }
    name
}

pub fn reveal(path: &Path) -> Result<(), String> {
    #[cfg(windows)]
    let mut command = {
        use std::os::windows::process::CommandExt as _;
        let mut command = std::process::Command::new("explorer");
        command.raw_arg(format!("/select,\"{}\"", friendly_path(path)));
        command
    };
    #[cfg(target_os = "macos")]
    let mut command = {
        let mut command = std::process::Command::new("open");
        command.args([std::ffi::OsStr::new("-R"), path.as_os_str()]);
        command
    };
    #[cfg(not(any(windows, target_os = "macos")))]
    let mut command = {
        let mut command = std::process::Command::new("xdg-open");
        command.arg(path.parent().unwrap_or(Path::new(".")));
        command
    };
    command.spawn().map(|_| ()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn sorts_numbers_of_arbitrary_length() {
        let names = [
            "扫描10.obj",
            "扫描10000000000000000000000.obj",
            "扫描2.obj",
            "扫描1.obj",
        ];
        let mut sorted = names;
        sorted.sort_by_cached_key(|name| name_key(Path::new(name)));
        assert_eq!(sorted, [names[3], names[2], names[0], names[1]]);
    }

    #[test]
    fn selected_file_stays_selected_among_naturally_sorted_siblings() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("batch3d-browse-{}-{nonce}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let paths = ["view10.npy", "view2.npy", "notes.txt"].map(|n| dir.join(n));
        for path in &paths {
            fs::File::create(path).unwrap();
        }
        let mut listing = enumerate(vec![paths[0].clone()], false).unwrap();
        crate::file_table::FileSort::default().sort_by(&mut listing.files, |file| {
            (file.path.as_path(), false, file.modified, file.size)
        });
        assert_eq!(listing.files.len(), 2);
        assert_eq!(listing.files[1].path, canonical(&paths[0]));
        assert_eq!(listing.requested, Some(listing.files[1].path.clone()));
        assert_eq!(listing.files[1].size, Some(0));
        assert_eq!(
            listing.files[1].modified,
            fs::metadata(&paths[0]).unwrap().modified().ok()
        );
        fs::write(&paths[0], [0; 7]).unwrap();
        let refreshed = listing.sources.scan(false).unwrap();
        assert_eq!(
            refreshed
                .iter()
                .find(|f| f.path == listing.files[1].path)
                .unwrap()
                .size,
            Some(7)
        );
        let merged =
            enumerate(vec![dir.clone(), paths[0].clone(), paths[0].clone()], false).unwrap();
        assert_eq!(merged.files.len(), listing.files.len());
        assert_eq!(merged.requested, listing.requested);
        fs::remove_file(&paths[0]).unwrap();
        assert_eq!(listing.sources.scan(false).unwrap().len(), 1);
        assert!(enumerate(vec![paths[2].clone()], false).is_err());
        assert!(enumerate(vec![dir.join("missing")], false).is_err());
        for path in &paths[1..] {
            fs::remove_file(path).unwrap();
        }
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn recursive_listing_finds_same_named_files_in_multiple_subfolders() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("batch3d-recursive-{}-{nonce}", std::process::id()));
        fs::create_dir_all(dir.join("rig-a/frames")).unwrap();
        fs::create_dir(dir.join("rig-b")).unwrap();
        let files = [
            "top.npy",
            "rig-a/frames/depth.npz",
            "rig-b/depth.npz",
            "rig-b/notes.txt",
        ];
        for file in files {
            fs::write(dir.join(file), []).unwrap();
        }

        let listing = enumerate(vec![dir.clone()], false).unwrap();
        assert_eq!(listing.files.len(), 1);
        let recursive = listing.sources.scan(true).unwrap();
        let root = listing.sources.single_folder().unwrap();
        let mut paths: Vec<_> = recursive
            .iter()
            .map(|file| {
                file.path
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/")
            })
            .collect();
        paths.sort_unstable();
        assert_eq!(
            paths,
            ["rig-a/frames/depth.npz", "rig-b/depth.npz", "top.npy"]
        );
        assert_eq!(
            paths
                .iter()
                .filter(|p| { matches_file(p.rsplit('/').next().unwrap(), p, "depth.*") })
                .count(),
            2
        );
        assert!(matches_file("depth.npz", &paths[0], r"rig-a\frames\*.npz"));
        assert!(!matches_file("depth.npz", &paths[1], r"rig-a\frames\*.npz"));
        assert_eq!(listing.sources.scan(false).unwrap().len(), 1);
        for file in files {
            fs::remove_file(dir.join(file)).unwrap();
        }
        for folder in ["rig-a/frames", "rig-a", "rig-b", ""] {
            fs::remove_dir(dir.join(folder)).unwrap();
        }
    }

    fn canonical(path: &Path) -> PathBuf {
        fs::canonicalize(path).unwrap()
    }

    #[test]
    fn matches_case_insensitive_substrings_and_globs() {
        assert!(matches("Depth15.NPZ", "TH15"));
        assert!(matches("Depth15.NPZ", "d*?5.NPZ"));
        assert!(matches("深度.ply", "??.ply"));
        assert!(!matches("Depth15.NPZ", "d?.npz"));
    }
}
