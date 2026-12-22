// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Checks model files against the digest the Hugging Face Hub publishes for
//! them.
//!
//! The hub cache names each blob after its content: a large (LFS) file after
//! its SHA-256, any other after its Git blob id, a SHA-1 over a short header
//! and the content. [`crate::model_download`] holds every file it fetches
//! against that name before moving it into place, and `orangu-server verify`
//! does the same for files already on disk.

use crate::model_spec::ModelGroup;

use anyhow::{Context, Result};
use sha2::Digest as _;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

/// How much of a file is read at a time.
const BUFFER: usize = 1024 * 1024;

/// What a file's content has to hash to.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Digest {
    /// Of the content, in lower-case hex.
    Sha256(String),
    /// The id Git gives the content as a blob, in lower-case hex.
    GitBlob(String),
}

impl Digest {
    /// Reads an object id as the Hub lists it, which is also the name of the
    /// blob in the cache. `None` when it is neither kind.
    pub fn parse(oid: &str) -> Option<Self> {
        if !oid.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let oid = oid.to_ascii_lowercase();
        match oid.len() {
            64 => Some(Self::Sha256(oid)),
            40 => Some(Self::GitBlob(oid)),
            _ => None,
        }
    }

    /// What this kind of digest is called.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Sha256(_) => "SHA-256",
            Self::GitBlob(_) => "Git SHA-1",
        }
    }

    /// Whether the file at `path` has this digest. `progress` is told how
    /// many bytes have been read, after each read.
    pub fn matches(&self, path: &Path, progress: &mut dyn FnMut(u64)) -> Result<bool> {
        let file =
            fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let size = file
            .metadata()
            .with_context(|| format!("failed to read {}", path.display()))?
            .len();
        let read = |update: &mut dyn FnMut(&[u8])| {
            hash_file(file, update, progress)
                .with_context(|| format!("failed to read {}", path.display()))
        };
        Ok(match self {
            Self::Sha256(expected) => {
                let mut hasher = sha2::Sha256::new();
                read(&mut |bytes| hasher.update(bytes))?;
                hex(&hasher.finalize()) == *expected
            }
            Self::GitBlob(expected) => {
                let mut hasher = sha1::Sha1::new();
                hasher.update(format!("blob {size}\0"));
                read(&mut |bytes| hasher.update(bytes))?;
                hex(&hasher.finalize()) == *expected
            }
        })
    }
}

fn hash_file(
    mut file: fs::File,
    update: &mut dyn FnMut(&[u8]),
    progress: &mut dyn FnMut(u64),
) -> std::io::Result<()> {
    let mut buf = vec![0u8; BUFFER];
    let mut done = 0;
    loop {
        match file.read(&mut buf) {
            Ok(0) => return Ok(()),
            Ok(n) => {
                update(&buf[..n]);
                done += n as u64;
                progress(done);
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Asks the kernel to forget what it holds of `path`, so that the next read
/// comes from the disk: a check answered from memory says nothing about the
/// disk. Pages in use by a running server stay. Best effort, on Linux only.
pub fn forget_cached(path: &Path) {
    #[cfg(target_os = "linux")]
    if let Ok(file) = fs::File::open(path) {
        use std::os::fd::AsRawFd;
        // SAFETY: the descriptor is open for as long as the call lasts, and
        // the advice changes no content.
        unsafe {
            libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = path;
}

/// Where a file sits in the hub cache.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    /// `<user>/<model>`.
    pub repo: String,
    pub commit: String,
    /// The path inside the repository, with forward slashes.
    pub file: String,
    /// `models--<user>--<model>`.
    pub repo_dir: PathBuf,
}

impl CacheEntry {
    /// `None` for a file outside the hub-cache layout.
    pub fn of(path: &Path) -> Option<Self> {
        let repo = crate::model_spec::hf_repo_for_path(path)?;
        let repo_dir = path.ancestors().skip(1).find(|dir| {
            dir.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with("models--"))
        })?;
        let inside: Vec<String> = path
            .strip_prefix(repo_dir.join("snapshots"))
            .ok()?
            .components()
            .map(|part| part.as_os_str().to_string_lossy().into_owned())
            .collect();
        let (commit, file) = inside.split_first()?;
        if file.is_empty() {
            return None;
        }
        Some(Self {
            repo,
            commit: commit.clone(),
            file: file.join("/"),
            repo_dir: repo_dir.to_path_buf(),
        })
    }

    pub fn snapshot_dir(&self) -> PathBuf {
        self.repo_dir.join("snapshots").join(&self.commit)
    }
}

/// The digest the cache itself states for a snapshot file: the name of the
/// blob it links to. `None` where it is a copy rather than a link, or not in
/// a cache at all.
pub fn linked_digest(path: &Path) -> Option<Digest> {
    let target = fs::read_link(path).ok()?;
    if target.parent()?.file_name()? != "blobs" {
        return None;
    }
    Digest::parse(target.file_name()?.to_str()?)
}

/// Every file to check for `group`: its shards, and the sidecars downloaded
/// with it, such as a projector or a draft head.
pub fn files_of(group: &ModelGroup) -> Vec<PathBuf> {
    let mut files = group.paths.clone();
    if let Some(entry) = CacheEntry::of(&group.representative_path) {
        let mut beside = Vec::new();
        walk(&entry.snapshot_dir(), &mut beside);
        beside.retain(|path| {
            let name = path.to_string_lossy();
            name.to_lowercase().ends_with(".gguf")
                && !crate::model_download::is_model_gguf(&name)
                && !files.contains(path)
        });
        files.extend(beside);
    }
    files
}

/// Every downloaded file under `models_dir`, whatever it is for: models,
/// sidecars, and what a picture or speech model needs from other
/// repositories.
pub fn downloaded_files(models_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let entries = fs::read_dir(models_dir)
        .with_context(|| format!("failed to read {}", models_dir.display()))?;
    for entry in entries {
        let entry = entry.with_context(|| format!("failed to read {}", models_dir.display()))?;
        if entry.file_name().to_string_lossy().starts_with("models--") {
            walk(&entry.path().join("snapshots"), &mut files);
        }
    }
    files.sort();
    Ok(files)
}

/// Adds every file under `dir`, but not what a model fetched in part leaves
/// there: it is incomplete by design. A link whose blob has gone counts, so
/// that it is reported.
fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        // Not following links: a file in the cache is one, a directory never.
        let Ok(kind) = fs::symlink_metadata(&path).map(|m| m.file_type()) else {
            continue;
        };
        let name = path.to_string_lossy();
        if kind.is_dir() {
            walk(&path, files);
        } else if !name.ends_with(".partial") && !name.ends_with(".partial.fetched") {
            files.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HELLO_SHA256: &str = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";
    /// `printf 'hello\n' | git hash-object --stdin`
    const HELLO_GIT: &str = "ce013625030ba8dba906f756967f9e9ca394464a";

    #[test]
    fn an_object_id_says_which_digest_it_is() {
        assert_eq!(
            Digest::parse(&HELLO_SHA256.to_uppercase()),
            Some(Digest::Sha256(HELLO_SHA256.to_string()))
        );
        assert_eq!(
            Digest::parse(HELLO_GIT),
            Some(Digest::GitBlob(HELLO_GIT.to_string()))
        );
        for bad in ["", "abc123", "../../etc/passwd", &"g".repeat(64)] {
            assert_eq!(Digest::parse(bad), None, "{bad}");
        }
    }

    #[test]
    fn both_digests_tell_a_changed_file_from_the_published_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("f");
        for oid in [HELLO_SHA256, HELLO_GIT] {
            let digest = Digest::parse(oid).unwrap();
            fs::write(&path, "hello\n").unwrap();
            let mut read = 0;
            assert!(digest.matches(&path, &mut |done| read = done).unwrap());
            assert_eq!(read, 6);
            fs::write(&path, "hellO\n").unwrap();
            assert!(!digest.matches(&path, &mut |_| {}).unwrap());
        }
        // Git's id of an empty file.
        fs::write(&path, "").unwrap();
        let empty = Digest::parse("e69de29bb2d1d6434b8b29ae775ad8c2e48c5391").unwrap();
        assert!(empty.matches(&path, &mut |_| {}).unwrap());
        assert!(
            empty
                .matches(&dir.path().join("none"), &mut |_| {})
                .is_err()
        );
    }

    #[test]
    fn a_cache_path_names_its_repo_commit_and_file() {
        let entry =
            CacheEntry::of(Path::new("/m/models--user--name/snapshots/c0/sub/a.gguf")).unwrap();
        assert_eq!(entry.repo, "user/name");
        assert_eq!(entry.commit, "c0");
        assert_eq!(entry.file, "sub/a.gguf");
        assert_eq!(
            entry.snapshot_dir(),
            Path::new("/m/models--user--name/snapshots/c0")
        );
        assert_eq!(CacheEntry::of(Path::new("/m/a.gguf")), None);
        assert_eq!(
            CacheEntry::of(Path::new("/m/models--user--name/blobs/ab")),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_link_states_the_digest_and_a_copy_does_not() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot = dir.path().join("models--u--m/snapshots/c0");
        fs::create_dir_all(&snapshot).unwrap();
        let link = snapshot.join("a.gguf");
        std::os::unix::fs::symlink(format!("../../blobs/{HELLO_SHA256}"), &link).unwrap();
        assert_eq!(linked_digest(&link), Digest::parse(HELLO_SHA256));
        let elsewhere = snapshot.join("b.gguf");
        std::os::unix::fs::symlink(format!("/data/{HELLO_SHA256}"), &elsewhere).unwrap();
        assert_eq!(linked_digest(&elsewhere), None);
        let copy = snapshot.join("c.gguf");
        fs::write(&copy, "hello\n").unwrap();
        assert_eq!(linked_digest(&copy), None);

        // Unfinished files stay out, a dangling link does not.
        fs::write(snapshot.join("d.gguf.partial"), "").unwrap();
        fs::write(snapshot.join("d.gguf.partial.fetched"), "").unwrap();
        fs::write(dir.path().join("by-hand.gguf"), "").unwrap();
        assert_eq!(
            downloaded_files(dir.path()).unwrap(),
            [link, elsewhere, copy]
        );
    }
}
