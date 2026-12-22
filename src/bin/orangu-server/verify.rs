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

//! `orangu-server verify`: reads model files back from the disk and holds
//! them against the digests the Hugging Face Hub publishes for them.
//!
//! The hub cache names each file's blob after its digest, so this normally
//! needs no network. Only where the cache holds a copy instead of a link
//! (Windows without developer mode) is the Hub asked for it.
//!
//! Nothing is changed on disk: what to do about a damaged file is printed,
//! and left to the user.

use anyhow::{Context, Result, bail};
use orangu::{
    model_spec::ModelGroup,
    model_verify::{self, CacheEntry, Digest},
};
use std::{
    collections::{HashMap, HashSet},
    io::{IsTerminal, Write},
    path::{Path, PathBuf},
};

/// What became of one file.
#[derive(Debug, PartialEq, Eq)]
enum Outcome {
    Ok(&'static str),
    Damaged(&'static str),
    Unreadable(String),
    /// There is nothing to hold it against, and why.
    Unknown(String),
}

/// The digests of one repository at one commit, or why they are not known.
type Published = std::result::Result<HashMap<String, Digest>, String>;

/// Checks `model`, or with `all` every downloaded file under `models_dir`.
/// Fails when a file is damaged or cannot be read, and when there was
/// nothing to hold any of them against.
pub fn run(models_dir: &Path, model: Option<ModelGroup>) -> Result<()> {
    let models = orangu::model_spec::scan_models_dir(models_dir)
        .with_context(|| format!("scanning {}", models_dir.display()))?;
    let groups = orangu::model_spec::group_models(&models);
    let files = match &model {
        Some(group) => model_verify::files_of(group),
        None => {
            // The models outside the cache too, so that they are named as
            // unchecked rather than passed over.
            let mut files = model_verify::downloaded_files(models_dir)?;
            let mut seen: HashSet<PathBuf> = files.iter().cloned().collect();
            files.extend(
                groups
                    .iter()
                    .flat_map(|group| &group.paths)
                    .filter(|path| seen.insert((*path).clone()))
                    .cloned(),
            );
            files
        }
    };
    if files.is_empty() {
        bail!("no downloaded files found under {}", models_dir.display());
    }

    let mut published: HashMap<(String, String), Published> = HashMap::new();
    let mut ask = |entry: &CacheEntry| -> Published {
        published
            .entry((entry.repo.clone(), entry.commit.clone()))
            .or_insert_with(|| {
                orangu::model_download::published_digests(&entry.repo, &entry.commit)
                    .map_err(|err| format!("{err:#}"))
            })
            .clone()
    };

    // Two snapshots often link to one blob, which is read once.
    let mut blobs = HashSet::new();
    let (mut good, mut bad, mut unknown) = (0usize, Vec::new(), 0usize);
    for path in files {
        let blob = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if !blobs.insert(blob) {
            continue;
        }
        let shown = shown_name(models_dir, &path);
        let outcome = check(&path, &shown, &mut ask);
        match outcome {
            Outcome::Ok(kind) => {
                println!("OK       {shown} ({kind})");
                good += 1;
            }
            Outcome::Damaged(kind) => {
                println!("DAMAGED  {shown}: does not match its {kind}");
                bad.push(path);
            }
            Outcome::Unreadable(why) => {
                println!("FAILED   {shown}: {why}");
                bad.push(path);
            }
            Outcome::Unknown(why) => {
                println!("UNKNOWN  {shown}: {why}");
                unknown += 1;
            }
        }
    }

    println!(
        "\n{good} file(s) OK, {} damaged or unreadable, {unknown} with nothing to check against",
        bad.len()
    );
    if !bad.is_empty() {
        println!("\nTo replace what is damaged, delete:");
        for path in bad.iter().flat_map(|path| to_delete(path)) {
            println!("  {}", path.display());
        }
        println!("and download again, which fetches only what is missing:");
        let mut specs: Vec<String> = bad
            .iter()
            .map(|path| download_again(path, &groups))
            .collect();
        specs.sort();
        specs.dedup();
        for spec in specs {
            println!("  {spec}");
        }
        bail!("{} file(s) damaged or unreadable", bad.len());
    }
    if good == 0 {
        bail!("nothing could be checked");
    }
    Ok(())
}

/// Reads one file and holds it against its digest.
fn check(path: &Path, shown: &str, ask: &mut dyn FnMut(&CacheEntry) -> Published) -> Outcome {
    let digest = match model_verify::linked_digest(path) {
        Some(digest) => digest,
        None => {
            let Some(entry) = CacheEntry::of(path) else {
                return Outcome::Unknown("not downloaded from Hugging Face".to_string());
            };
            match ask(&entry) {
                Ok(digests) => match digests.get(&entry.file) {
                    Some(digest) => digest.clone(),
                    None => {
                        return Outcome::Unknown(format!("{} lists no such file", entry.repo));
                    }
                },
                Err(why) => return Outcome::Unknown(why),
            }
        }
    };
    model_verify::forget_cached(path);
    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let mut progress = Progress::new(shown, size);
    let matches = digest.matches(path, &mut |done| progress.at(done));
    progress.clear();
    match matches {
        Ok(true) => Outcome::Ok(digest.name()),
        Ok(false) => Outcome::Damaged(digest.name()),
        Err(err) => Outcome::Unreadable(format!("{err:#}")),
    }
}

/// `path` as the listing names it: `<user>/<model>: <file>` for a downloaded
/// file, otherwise where it is under the models directory.
fn shown_name(models_dir: &Path, path: &Path) -> String {
    match CacheEntry::of(path) {
        Some(entry) => format!("{}: {}", entry.repo, entry.file),
        None => path
            .strip_prefix(models_dir)
            .unwrap_or(path)
            .display()
            .to_string(),
    }
}

/// The files that have to go before a download fetches `path` again: the
/// blob it links to, or, for a copy, the copy and the blob it was made from.
fn to_delete(path: &Path) -> Vec<PathBuf> {
    let Some(entry) = CacheEntry::of(path) else {
        return vec![path.to_path_buf()];
    };
    if let Ok(blob) = std::fs::canonicalize(path)
        && std::fs::symlink_metadata(path).is_ok_and(|m| m.is_symlink())
    {
        return vec![blob];
    }
    // Nothing links a copy to its blob but the size, which is what a
    // download goes by as well.
    let mut files = vec![path.to_path_buf()];
    if let Ok(size) = std::fs::metadata(path).map(|m| m.len())
        && let Ok(blobs) = std::fs::read_dir(entry.repo_dir.join("blobs"))
    {
        files.extend(
            blobs
                .flatten()
                .filter(|blob| blob.metadata().is_ok_and(|m| m.len() == size))
                .map(|blob| blob.path()),
        );
    }
    files
}

/// The command that fetches `path` again once it is gone.
fn download_again(path: &Path, groups: &[ModelGroup]) -> String {
    let Some(entry) = CacheEntry::of(path) else {
        return format!("(from wherever {} came from)", path.display());
    };
    if entry.file.ends_with(".safetensors") {
        return format!("orangu-server download {}:{}", entry.repo, entry.file);
    }
    // A sidecar comes with the model it was downloaded with.
    let snapshot = entry.snapshot_dir();
    let models = || groups.iter().filter(|group| !group.is_draft_sidecar());
    models()
        .find(|group| group.paths.iter().any(|p| p == path))
        .or_else(|| models().find(|group| group.representative_path.starts_with(&snapshot)))
        .and_then(ModelGroup::download_spec)
        .map(|spec| format!("orangu-server download {spec}"))
        .unwrap_or_else(|| format!("{} from {}", entry.file, entry.repo))
}

/// One line that says how far a file has been read, on a terminal only.
struct Progress<'a> {
    shown: &'a str,
    size: u64,
    percent: Option<u64>,
    interactive: bool,
}

impl<'a> Progress<'a> {
    fn new(shown: &'a str, size: u64) -> Self {
        Self {
            shown,
            size,
            percent: None,
            interactive: std::io::stdout().is_terminal(),
        }
    }

    fn at(&mut self, done: u64) {
        let percent = (done * 100).checked_div(self.size).unwrap_or(100).min(100);
        if self.interactive && self.percent != Some(percent) {
            self.percent = Some(percent);
            print!("\r\x1b[2KVerifying {}: {percent}%", self.shown);
            std::io::stdout().flush().ok();
        }
    }

    fn clear(&self) {
        if self.percent.is_some() {
            print!("\r\x1b[2K");
            std::io::stdout().flush().ok();
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;

    const HELLO: &str = "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03";

    fn never(_: &CacheEntry) -> Published {
        panic!("the Hub was asked")
    }

    /// A cache holding `name`, linked to a blob with `content`.
    fn cached(dir: &Path, name: &str, content: &str) -> PathBuf {
        let repo = dir.join("models--u--m");
        fs::create_dir_all(repo.join("blobs")).unwrap();
        fs::create_dir_all(repo.join("snapshots/c0")).unwrap();
        fs::write(repo.join("blobs").join(HELLO), content).unwrap();
        let path = repo.join("snapshots/c0").join(name);
        std::os::unix::fs::symlink(format!("../../blobs/{HELLO}"), &path).unwrap();
        path
    }

    #[test]
    fn a_linked_file_is_checked_without_the_hub() {
        let dir = tempfile::tempdir().unwrap();
        let path = cached(dir.path(), "a.safetensors", "hello\n");
        let blob = fs::canonicalize(&path).unwrap();
        assert_eq!(check(&path, "a", &mut never), Outcome::Ok("SHA-256"));
        run(dir.path(), None).unwrap();

        fs::write(&blob, "hellO\n").unwrap();
        assert_eq!(check(&path, "a", &mut never), Outcome::Damaged("SHA-256"));
        assert!(run(dir.path(), None).is_err());
        assert_eq!(to_delete(&path), std::slice::from_ref(&blob));
        assert_eq!(
            download_again(&path, &[]),
            "orangu-server download u/m:a.safetensors"
        );
        // Reported, never touched.
        assert!(blob.exists());

        fs::remove_file(&blob).unwrap();
        assert!(matches!(
            check(&path, "a", &mut never),
            Outcome::Unreadable(_)
        ));
    }

    #[test]
    fn a_copied_file_is_held_against_what_the_hub_lists() {
        let dir = tempfile::tempdir().unwrap();
        let linked = cached(dir.path(), "a.gguf", "hello\n");
        // Not canonicalized: a copy's blob is named under the models
        // directory as given, and a temporary one is behind a link on macOS.
        let blob = dir.path().join("models--u--m/blobs").join(HELLO);
        let copy = linked.with_file_name("b.gguf");
        fs::write(&copy, "hello\n").unwrap();
        let mut listed = |entry: &CacheEntry| -> Published {
            assert_eq!((entry.repo.as_str(), entry.commit.as_str()), ("u/m", "c0"));
            Ok([("b.gguf".to_string(), Digest::parse(HELLO).unwrap())].into())
        };
        assert_eq!(check(&copy, "b", &mut listed), Outcome::Ok("SHA-256"));
        fs::write(&copy, "hellO\n").unwrap();
        assert_eq!(check(&copy, "b", &mut listed), Outcome::Damaged("SHA-256"));
        assert_eq!(to_delete(&copy), [copy.clone(), blob]);
        let mut offline = |_: &CacheEntry| -> Published { Err("offline".to_string()) };
        assert_eq!(
            check(&copy, "b", &mut offline),
            Outcome::Unknown("offline".to_string())
        );
    }

    /// A file put there by hand is named, and is no success by itself.
    #[test]
    fn a_file_with_nothing_to_check_against_is_not_ok() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("by-hand.gguf");
        fs::write(&path, "hello\n").unwrap();
        assert!(matches!(
            check(&path, "by-hand", &mut never),
            Outcome::Unknown(_)
        ));
        assert!(run(dir.path(), None).is_err());
    }
}
