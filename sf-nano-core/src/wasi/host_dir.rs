//! Where a path of the guest leads on the host.

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use super::preview1::{
    path_error_to_errno, stat_path_kind, ERRNO_LOOP, ERRNO_NOENT, ERRNO_NOTCAPABLE,
};
use crate::collections;

/// As many links as Linux follows in one path.
const MAX_LINKS: usize = 40;

/// A folder that the guest has open: a preopened one, or one below it.
#[derive(Clone, Debug)]
pub(super) struct HostDir {
    /// Absolute and without links when the folder was opened. `None` for a folder
    /// that did not exist when it was to be preopened.
    path: Option<PathBuf>,
}

impl HostDir {
    pub(super) fn preopened(host: &Path) -> Self {
        HostDir {
            path: std::fs::canonicalize(host).ok(),
        }
    }

    /// The folder at `path`, which `resolve` has returned.
    pub(super) fn open(path: PathBuf) -> Self {
        HostDir { path: Some(path) }
    }

    /// The path of the folder. It is refused if a link has taken the place of the
    /// folder, or of one above it, since it was opened.
    pub(super) fn path(&self) -> Result<&Path, i32> {
        let path = self.path.as_deref().ok_or(ERRNO_NOENT)?;
        for folder in path.ancestors() {
            if is_link(folder)? {
                return Err(ERRNO_NOTCAPABLE);
            }
        }
        Ok(path)
    }

    /// The host path of an entry to create, rename or remove. The entry of this
    /// folder itself is not in it, but in the one above; for that the result is
    /// `itself`.
    pub(super) fn resolve_entry(&self, rel: &str, itself: i32) -> Result<PathBuf, i32> {
        let path = self.resolve(rel, false)?;
        match Some(&path) == self.path.as_ref() {
            true => Err(itself),
            false => Ok(path),
        }
    }

    /// The host path for `rel`, which must stay in this folder. Links are followed
    /// here and not by the host, so that one that leads out is refused. Only what
    /// the last part names can be a link in the result, and only without
    /// `follow_last`.
    ///
    /// This does not hold against another process, or another instance with the same
    /// folder, that puts a link in place between this call and the use of the path.
    pub(super) fn resolve(&self, rel: &str, follow_last: bool) -> Result<PathBuf, i32> {
        if Path::new(rel).is_absolute() || rel.starts_with(['/', '\\']) {
            return Err(ERRNO_NOTCAPABLE);
        }
        let mut path = self.path()?.to_path_buf();
        let mut depth = 0usize;
        let mut links = 0;
        // What is still to be walked, the next part at the end.
        let mut parts: collections::Vec<OsString> = rel
            .split(['/', '\\'])
            .rev()
            .filter(|part| !matches!(*part, "" | "."))
            .map(OsString::from)
            .collect();
        while let Some(part) = parts.pop() {
            if part == ".." {
                depth = depth.checked_sub(1).ok_or(ERRNO_NOTCAPABLE)?;
                path.pop();
                continue;
            }
            if cfg!(windows) && !is_plain_windows_name(&part) {
                return Err(ERRNO_NOTCAPABLE);
            }
            path.push(&part);
            depth += 1;
            if (parts.is_empty() && !follow_last) || !is_link(&path)? {
                continue;
            }

            links += 1;
            if links > MAX_LINKS {
                return Err(ERRNO_LOOP);
            }
            let target = std::fs::read_link(&path).map_err(|e| path_error_to_errno(&e))?;
            path.pop();
            depth -= 1;
            for component in target.components().rev() {
                match component {
                    Component::Normal(name) => parts.push(name.into()),
                    Component::ParentDir => parts.push("..".into()),
                    Component::CurDir => {}
                    Component::RootDir | Component::Prefix(_) => return Err(ERRNO_NOTCAPABLE),
                }
            }
        }
        Ok(path)
    }
}

fn is_link(path: &Path) -> Result<bool, i32> {
    use std::io::ErrorKind::{NotADirectory, NotFound};

    match stat_path_kind(path) {
        Ok(kind) => Ok(kind.is_symlink),
        // Nothing is there to follow; the use of the path reports it.
        Err(e) if matches!(e.kind(), NotFound | NotADirectory) => Ok(false),
        Err(e) => Err(path_error_to_errno(&e)),
    }
}

/// Windows drops dots and spaces at the end of a name, and reads a colon as the end
/// of a drive or as the start of a stream.
fn is_plain_windows_name(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    !name.contains(':') && !name.ends_with(['.', ' '])
}
