// Copyright (C) 2027 The orangu community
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

//! The `directory` data source: the documents under one root.
//!
//! Text, Markdown, PDF and Office files are read as text, split at their
//! headings, or a PDF's at its pages, and by size, and ranked with BM25, and by meaning too when an
//! embeddings server is configured. Every query looks at the tree
//! first, so a file added, changed or removed counts at once; only files
//! whose size or time changed are read again. What a file's text was split
//! into is kept on disk under its content's hash, so a restart does not
//! extract every PDF again.
//!
//! A scanned page takes seconds to read, so a thread of its own does that,
//! and a PDF is found by the text it has until then.

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::semantic::{Embeddings, Semantic, likeness};
use super::words::{Terms, by_words};
use super::{BoxFuture, DataSource, Passage, Query};

/// Part of every cache key: a change to the splitting below needs a new one.
const CACHE_VERSION: u32 = 1;

/// The bytes of text a passage aims for, and does not exceed.
const PASSAGE_BYTES: usize = 1600;

/// The largest file read.
const MAX_FILE_BYTES: u64 = 64 * 1024 * 1024;

/// A file written this recently may be written again without its size or time
/// changing, so it is read again until it is older.
const SETTLED: Duration = Duration::from_secs(2);

/// Ends the key of a PDF whose scanned pages have not been read yet. Its
/// passages are not kept on disk.
const UNSCANNED: &str = "-unscanned";

pub struct Directory {
    /// Canonical, so a path under it can be compared with it.
    root: PathBuf,
    cache: PathBuf,
    files: Files,
    semantic: Option<Arc<Semantic>>,
    /// Takes the PDFs with scanned pages, when OCR is installed.
    scans: Option<mpsc::Sender<Scan>>,
}

type Files = Arc<Mutex<HashMap<PathBuf, File>>>;

/// A PDF whose scanned pages are to be read.
struct Scan {
    path: PathBuf,
    /// The key its content has.
    key: String,
}

/// A file as it was last read.
#[derive(Clone)]
struct File {
    /// Its path under the root, with `/` between components.
    name: Arc<str>,
    size: u64,
    modified: Option<SystemTime>,
    settled: bool,
    key: String,
    chunks: Arc<Vec<Chunk>>,
}

/// A piece of a file's text, and the words it is found by.
struct Chunk {
    title: Option<String>,
    text: String,
    terms: Terms,
}

/// A piece as the cache holds it.
#[derive(Serialize, Deserialize, Debug, PartialEq)]
struct Piece {
    title: Option<String>,
    text: String,
    /// The page of a PDF it is on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    page: Option<usize>,
}

impl Directory {
    /// The source over `root`, keeping what it extracts under `data`.
    /// With `embeddings`, passages are found by meaning as well as by words.
    pub fn open(root: &Path, data: &Path, embeddings: Option<&Embeddings>) -> Result<Self> {
        let named = || format!("path: {}", root.display());
        let canonical = std::fs::canonicalize(root).with_context(named)?;
        if !canonical.is_dir() {
            bail!("{}: not a directory", named());
        }
        std::fs::read_dir(&canonical).with_context(named)?;
        let of_root = hex(&Sha256::digest(canonical.as_os_str().as_encoded_bytes()));
        let cache = data.join("datasource").join(&of_root[..32]);
        let semantic = embeddings
            .map(|settings| Semantic::start(settings, &cache).map(Arc::new))
            .transpose()?;
        let files = Files::default();
        let scans = crate::pdf::ocr_installed()
            .then(|| scanner(cache.clone(), files.clone()))
            .transpose()?;
        Ok(Self {
            cache,
            root: canonical,
            files,
            semantic,
            scans,
        })
    }

    fn retrieve_now(
        root: &Path,
        cache: &Path,
        files: &Files,
        scans: Option<&mpsc::Sender<Scan>>,
        semantic: Option<(&Semantic, Option<Vec<f32>>)>,
        query: &Query,
    ) -> Result<Vec<Passage>> {
        let current = {
            let mut files = files.lock().unwrap_or_else(|p| p.into_inner());
            refresh(root, cache, &mut files, scans)?;
            let mut current: Vec<File> = files.values().cloned().collect();
            current.sort_by(|a, b| a.name.cmp(&b.name));
            current
        };
        if let Some((semantic, _)) = &semantic {
            embed(semantic, current.iter());
        }
        let meaning = match &semantic {
            Some((semantic, Some(vector))) => Some((*semantic, vector.as_slice())),
            _ => None,
        };
        Ok(search(&current, query, meaning))
    }
}

impl DataSource for Directory {
    fn check(&self) -> BoxFuture<'_, Result<()>> {
        let (root, cache, files) = (self.root.clone(), self.cache.clone(), self.files.clone());
        let (semantic, scans) = (self.semantic.clone(), self.scans.clone());
        Box::pin(async move {
            if let Some(semantic) = &semantic {
                semantic.check().await?;
            }
            tokio::task::spawn_blocking(move || {
                let mut files = files.lock().unwrap_or_else(|p| p.into_inner());
                refresh(&root, &cache, &mut files, scans.as_ref())?;
                prune(&cache, &files, semantic.as_deref());
                if let Some(semantic) = &semantic {
                    embed(semantic, files.values());
                }
                log::info!(
                    "data source directory: {} file(s), {} passage(s) under {}",
                    files.values().filter(|f| !f.chunks.is_empty()).count(),
                    files.values().map(|f| f.chunks.len()).sum::<usize>(),
                    root.display()
                );
                Ok(())
            })
            .await?
        })
    }

    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>> {
        let (root, cache, files) = (self.root.clone(), self.cache.clone(), self.files.clone());
        let (query, semantic) = (query.clone(), self.semantic.clone());
        let scans = self.scans.clone();
        Box::pin(async move {
            let vector = match &semantic {
                Some(semantic) => semantic.question(&query.text).await,
                None => None,
            };
            tokio::task::spawn_blocking(move || {
                let semantic = semantic.as_deref().map(|semantic| (semantic, vector));
                Self::retrieve_now(&root, &cache, &files, scans.as_ref(), semantic, &query)
            })
            .await?
        })
    }
}

/// Has the passages of `files` embedded that are not yet.
fn embed<'a>(semantic: &Semantic, files: impl Iterator<Item = &'a File>) {
    let texts = |chunk: &Chunk| match &chunk.title {
        Some(title) => format!("{title}\n{}", chunk.text),
        None => chunk.text.clone(),
    };
    semantic.request(files.map(|file| {
        let texts = file.chunks.iter().map(texts);
        (file.key.as_str(), &*file.name, texts)
    }));
}

/// Brings `files` up to date with the tree under `root`.
fn refresh(
    root: &Path,
    cache: &Path,
    files: &mut HashMap<PathBuf, File>,
    scans: Option<&mpsc::Sender<Scan>>,
) -> Result<()> {
    // A root that is gone is a failure, not an empty directory.
    std::fs::read_dir(root).context("the directory cannot be read")?;
    let now = SystemTime::now();
    let mut seen = HashSet::new();
    let walk = walkdir::WalkDir::new(root)
        .follow_links(true)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| {
            entry.depth() == 0
                || (!entry.file_name().as_encoded_bytes().starts_with(b".")
                    && (!entry.path_is_symlink() || inside(root, entry.path())))
        });
    for entry in walk.filter_map(|entry| entry.ok()) {
        if !entry.file_type().is_file() {
            continue;
        }
        // The file itself, whatever links lead to it: it counts once, and it
        // is what is opened.
        let Some(path) = std::fs::canonicalize(entry.path())
            .ok()
            .filter(|path| path.starts_with(root))
        else {
            continue;
        };
        let Ok(metadata) = std::fs::metadata(&path) else {
            continue;
        };
        if !seen.insert(path.clone()) {
            continue;
        }
        let (size, modified) = (metadata.len(), metadata.modified().ok());
        if files
            .get(&path)
            .is_some_and(|f| f.settled && f.size == size && f.modified == modified)
        {
            continue;
        }
        let settled = modified
            .and_then(|at| now.duration_since(at).ok())
            .is_some_and(|age| age > SETTLED);
        let name: Arc<str> = name_of(root, &path).into();
        let (key, chunks) = match read(root, &path, cache, files.get(&path), scans) {
            Ok(read) => read,
            Err(err) => {
                log::debug!("data source directory: {name} is left out: {err:#}");
                (String::new(), Arc::default())
            }
        };
        files.insert(
            path,
            File {
                name,
                size,
                modified,
                settled,
                key,
                chunks,
            },
        );
    }
    files.retain(|path, _| seen.contains(path));
    Ok(())
}

/// Whether a link leads to something under `root`.
fn inside(root: &Path, link: &Path) -> bool {
    std::fs::canonicalize(link).is_ok_and(|target| target.starts_with(root))
}

fn name_of(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .components()
        .map(|part| part.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

/// Opens the file at `path`, a canonical path under `root`. Such a path has no
/// links in it, so one that is met was put there after the path was resolved,
/// and may lead anywhere: it is not followed.
#[cfg(unix)]
fn open_inside(root: &Path, path: &Path) -> Result<std::fs::File> {
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    // Not to wait for a writer, should it be a pipe by now.
    let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC;
    let mut at = std::fs::File::open(root)?;
    for part in path.strip_prefix(root)?.components() {
        let name = std::ffi::CString::new(part.as_os_str().as_bytes())?;
        // SAFETY: `name` ends with a NUL and `at` is open.
        let fd = unsafe { libc::openat(at.as_raw_fd(), name.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        // SAFETY: `fd` was just opened, and nothing else has it.
        at = unsafe { std::fs::File::from_raw_fd(fd) };
    }
    Ok(at)
}

#[cfg(not(unix))]
fn open_inside(_root: &Path, path: &Path) -> Result<std::fs::File> {
    Ok(std::fs::File::open(path)?)
}

/// A file's cache key and passages: `before`'s when the content is the same,
/// the cache's when it has them, and the file's own text otherwise.
fn read(
    root: &Path,
    path: &Path,
    cache: &Path,
    before: Option<&File>,
    scans: Option<&mpsc::Sender<Scan>>,
) -> Result<(String, Arc<Vec<Chunk>>)> {
    let mut file = open_inside(root, path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        bail!("not a file");
    }
    if metadata.len() > MAX_FILE_BYTES {
        bail!("larger than {} MiB", MAX_FILE_BYTES >> 20);
    }
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    let key = key_of(path, &bytes);
    if let Some(before) = before.filter(|b| b.key.trim_end_matches(UNSCANNED) == key) {
        return Ok((before.key.clone(), before.chunks.clone()));
    }
    let kept = cache.join(format!("{key}.json"));
    let pieces = std::fs::read(&kept)
        .ok()
        .and_then(|json| serde_json::from_slice::<Vec<Piece>>(&json).ok());
    let pieces = match pieces {
        Some(pieces) => pieces,
        None => {
            // A file nothing here can read has no passages, and is cached as
            // that.
            let extracted = match crate::pdf::is_pdf(path, &bytes) {
                true => crate::pdf::extract_whole(&bytes, false).map(|pdf| {
                    let pieces = by_page(&pdf.pages);
                    (pieces, pdf.scans)
                }),
                false => crate::pdf::decode_text(path, &bytes)
                    .map(|text| (split(&text, has_headings(path, &bytes)), 0)),
            };
            let pieces = match extracted {
                Ok((pieces, 0)) => pieces,
                Ok((pieces, count)) => {
                    let scan = Scan {
                        path: path.to_path_buf(),
                        key: key.clone(),
                    };
                    let shown = path.display();
                    if scans.is_some_and(|scans| scans.send(scan).is_ok()) {
                        log::info!(
                            "data source directory: reading {count} scanned page(s) of {shown} in \
                             the background"
                        );
                        let chunks = pieces.into_iter().map(Chunk::new).collect();
                        return Ok((format!("{key}{UNSCANNED}"), Arc::new(chunks)));
                    }
                    log::warn!(
                        "data source directory: {count} page(s) of {shown} have no text and are \
                         left out: OCR is not installed"
                    );
                    pieces
                }
                Err(err) => {
                    log::debug!(
                        "data source directory: {} is left out: {err:#}",
                        path.display()
                    );
                    Vec::new()
                }
            };
            keep_pieces(&kept, &pieces);
            pieces
        }
    };
    Ok((key, Arc::new(pieces.into_iter().map(Chunk::new).collect())))
}

fn keep_pieces(path: &Path, pieces: &[Piece]) {
    let written = serde_json::to_vec(pieces)
        .map_err(anyhow::Error::from)
        .and_then(|json| keep(path, &json));
    if let Err(err) = written {
        log::debug!("data source directory: {}: {err:#}", path.display());
    }
}

/// Starts the thread that reads scanned pages. It ends with the source.
fn scanner(cache: PathBuf, files: Files) -> Result<mpsc::Sender<Scan>> {
    let (scans, work) = mpsc::channel::<Scan>();
    std::thread::Builder::new()
        .name("datasource-ocr".to_string())
        .spawn(move || {
            for Scan { path, key } in work {
                // One that has changed or gone since is no longer this one.
                let Some(bytes) = std::fs::read(&path)
                    .ok()
                    .filter(|bytes| key_of(&path, bytes) == key)
                else {
                    continue;
                };
                let shown = path.display();
                let pieces = match crate::pdf::extract_whole(&bytes, true) {
                    Ok(pdf) => {
                        let left = pdf.scans;
                        log::info!(
                            "data source directory: read the scanned pages of {shown}, {left} \
                             could not be"
                        );
                        by_page(&pdf.pages)
                    }
                    Err(err) => {
                        log::warn!("data source directory: OCR of {shown} failed: {err:#}");
                        continue;
                    }
                };
                keep_pieces(&cache.join(format!("{key}.json")), &pieces);
                scanned(&files, &key, pieces);
            }
        })
        .context("starting the thread that reads scanned pages")?;
    Ok(scans)
}

/// Puts the passages of a PDF that is read whole in place of those it had.
fn scanned(files: &Files, key: &str, pieces: Vec<Piece>) {
    let chunks: Arc<Vec<Chunk>> = Arc::new(pieces.into_iter().map(Chunk::new).collect());
    let mut files = files.lock().unwrap_or_else(|p| p.into_inner());
    for file in files.values_mut() {
        if file.key.strip_suffix(UNSCANNED) == Some(key) {
            file.key = key.to_string();
            file.chunks = chunks.clone();
        }
    }
}

/// A PDF's passages: each page's in pieces, titled with its number.
fn by_page(pages: &[(usize, String)]) -> Vec<Piece> {
    let piece = |page: usize| {
        move |text| Piece {
            title: Some(format!("Page {page}")),
            text,
            page: Some(page),
        }
    };
    pages
        .iter()
        .flat_map(|(page, text)| by_size(text).into_iter().map(piece(*page)))
        .collect()
}

/// The hash of everything a file's passages follow from: its content, the
/// extension that says how to read it, and for a PDF whether OCR can.
fn key_of(path: &Path, bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(CACHE_VERSION.to_le_bytes());
    if let Some(extension) = path.extension() {
        hasher.update(extension.to_ascii_lowercase().as_encoded_bytes());
    }
    if crate::pdf::is_pdf(path, bytes) {
        hasher.update(match crate::pdf::ocr_installed() {
            true => "/pages/ocr",
            false => "/pages",
        });
    }
    hasher.update([0]);
    hasher.update(bytes);
    hex(&hasher.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Writes a cache file, readable by the server's own user alone.
pub(super) fn keep(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().context("the cache has no directory")?;
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    let temp = dir.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options
        .open(&temp)
        .map_err(anyhow::Error::from)
        .and_then(|mut file| {
            std::io::Write::write_all(&mut file, bytes)?;
            std::fs::rename(&temp, path)?;
            Ok(())
        });
    if written.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    written
}

/// Drops the cached passages and vectors of content no file has any more,
/// and vectors of another embeddings server.
fn prune(cache: &Path, files: &HashMap<PathBuf, File>, semantic: Option<&Semantic>) {
    let used: HashSet<&str> = files
        .values()
        // What is being read may be there already.
        .flat_map(|f| [f.key.as_str(), f.key.trim_end_matches(UNSCANNED)])
        .collect();
    for entry in std::fs::read_dir(cache).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let kept = match name.strip_suffix(".json") {
            Some(key) => used.contains(key),
            None if name.ends_with(".vec") => {
                semantic.is_some_and(|s| s.keeps(name, |key| used.contains(key)))
            }
            None => true,
        };
        if !kept {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Whether a file's text has Markdown headings: a Markdown file, and every
/// format that is converted to Markdown. A `#` in any other file is its own.
fn has_headings(path: &Path, bytes: &[u8]) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| ["md", "markdown"].contains(&e.to_ascii_lowercase().as_str()))
        || crate::office::readable_format(path, bytes).is_some()
}

/// A text as passages: one section each when `headings`, titled with the
/// headings above it, and every section in pieces of at most
/// [`PASSAGE_BYTES`].
fn split(text: &str, headings: bool) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut trail: Vec<(usize, String)> = Vec::new();
    let mut section = String::new();
    let mut fence: Option<&str> = None;
    let finish = |trail: &[(usize, String)], section: &mut String, out: &mut Vec<Piece>| {
        let title = (!trail.is_empty()).then(|| {
            trail
                .iter()
                .map(|(_, heading)| heading.as_str())
                .collect::<Vec<_>>()
                .join(" > ")
        });
        out.extend(by_size(section).into_iter().map(|text| Piece {
            title: title.clone(),
            text,
            page: None,
        }));
        section.clear();
    };
    for line in text.split_inclusive('\n') {
        if headings {
            let start = line.trim_start();
            match fence {
                Some(mark) if start.starts_with(mark) => fence = None,
                Some(_) => {}
                None => {
                    fence = ["```", "~~~"].into_iter().find(|m| start.starts_with(m));
                    if let Some((level, heading)) = heading(line) {
                        finish(&trail, &mut section, &mut out);
                        trail.retain(|(l, _)| *l < level);
                        trail.push((level, heading));
                        continue;
                    }
                }
            }
        }
        section.push_str(line);
    }
    finish(&trail, &mut section, &mut out);
    out
}

/// The level and text of a `#` heading line.
fn heading(line: &str) -> Option<(usize, String)> {
    let level = line.bytes().take_while(|b| *b == b'#').count();
    let text = line.get(level..)?.strip_prefix([' ', '\t'])?;
    let text = text.trim().trim_end_matches('#').trim_end();
    ((1..=6).contains(&level) && !text.is_empty()).then(|| (level, text.to_string()))
}

/// `text` in pieces of at most [`PASSAGE_BYTES`], cut at the last blank line
/// that fits, else the last line, the last space, or a character.
fn by_size(text: &str) -> Vec<String> {
    let mut rest = text.trim();
    let mut out = Vec::new();
    while rest.len() > PASSAGE_BYTES {
        let fits = &rest[..rest.floor_char_boundary(PASSAGE_BYTES)];
        // A cut near the start would leave a scrap for a passage.
        let past = fits.floor_char_boundary(PASSAGE_BYTES / 4);
        let cut = ["\n\n", "\n", " "]
            .into_iter()
            .find_map(|at| fits[past..].rfind(at).map(|found| past + found))
            .unwrap_or(fits.len());
        out.push(rest[..cut].trim_end().to_string());
        rest = rest[cut..].trim_start();
    }
    if !rest.is_empty() {
        out.push(rest.to_string());
    }
    out
}

impl Chunk {
    fn new(piece: Piece) -> Self {
        // The headings say what the text is about, so their words count for
        // more than one of the text's. A page number says nothing: it would
        // answer every question with that number in it.
        let title = piece.title.as_deref().filter(|_| piece.page.is_none());
        let title = title.unwrap_or_default();
        Self {
            terms: Terms::of(&[(title, 2), (&piece.text, 1)]),
            title: piece.title,
            text: piece.text,
        }
    }
}

/// The best passages for `query`: those that share words with it and, given
/// its vector as `meaning`, those that are closest to that.
fn search(files: &[File], query: &Query, meaning: Option<(&Semantic, &[f32])>) -> Vec<Passage> {
    let chunks: Vec<(&File, &Chunk)> = files
        .iter()
        .flat_map(|file| file.chunks.iter().map(move |chunk| (file, chunk)))
        .collect();
    let terms: Vec<&Terms> = chunks.iter().map(|(_, chunk)| &chunk.terms).collect();
    let mut ranked = by_words(&terms, &query.text);
    if let Some((semantic, question)) = meaning {
        ranked = alternate(ranked, by_meaning(files, semantic, question));
    }
    ranked
        .into_iter()
        .take(query.limit)
        .map(|at| {
            let (file, chunk) = chunks[at];
            Passage {
                source: file.name.to_string(),
                title: chunk.title.clone(),
                text: chunk.text.clone(),
            }
        })
        .collect()
}

/// Two rankings as one, taking the best of each in turn. A question in the
/// documents' own words is answered by the first, one in other words by the
/// second, and neither can push the other's best passages out.
fn alternate(first: Vec<usize>, second: Vec<usize>) -> Vec<usize> {
    let longest = first.len().max(second.len());
    let mut seen = HashSet::new();
    (0..longest)
        .flat_map(|at| [first.get(at), second.get(at)])
        .flatten()
        .copied()
        .filter(|chunk| seen.insert(*chunk))
        .collect()
}

/// The passages that have vectors, as positions in all of `files`' passages,
/// the closest to `question` first.
fn by_meaning(files: &[File], semantic: &Semantic, question: &[f32]) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = Vec::new();
    let mut start = 0;
    for file in files {
        let vectors = semantic.of(&file.key);
        for (at, vector) in vectors.iter().flat_map(|v| v.iter()).enumerate() {
            if let Some(score) = likeness(question, vector) {
                scored.push((score, start + at));
            }
        }
        start += file.chunks.len();
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, at)| at).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Tree {
        root: tempfile::TempDir,
        data: tempfile::TempDir,
    }

    impl Tree {
        fn new(files: &[(&str, &str)]) -> Self {
            let tree = Self {
                root: tempfile::tempdir().unwrap(),
                data: tempfile::tempdir().unwrap(),
            };
            for (name, text) in files {
                tree.write(name, text);
            }
            tree
        }

        fn write(&self, name: &str, text: &str) {
            let path = self.root.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn open(&self) -> Directory {
            Directory::open(self.root.path(), self.data.path(), None).unwrap()
        }

        fn cached(&self) -> usize {
            walkdir::WalkDir::new(self.data.path())
                .into_iter()
                .flatten()
                .filter(|e| e.file_type().is_file())
                .count()
        }
    }

    async fn ask(source: &Directory, text: &str) -> Vec<Passage> {
        let query = Query {
            text: text.to_string(),
            limit: 3,
        };
        source.retrieve(&query).await.unwrap()
    }

    fn sources(passages: &[Passage]) -> Vec<&str> {
        passages.iter().map(|p| p.source.as_str()).collect()
    }

    /// An embeddings server that knows one thing: what is about time off.
    /// Returns its endpoint and the texts it was given.
    async fn embedder() -> (String, Arc<Mutex<Vec<String>>>, tokio::task::JoinHandle<()>) {
        embedder_but(|_| false).await
    }

    /// [`embedder`], answering a request with an error when it `refuses` one
    /// of its texts.
    async fn embedder_but(
        refuses: impl Fn(&str) -> bool + Clone + Send + Sync + 'static,
    ) -> (String, Arc<Mutex<Vec<String>>>, tokio::task::JoinHandle<()>) {
        use axum::{Json, Router, http::StatusCode, routing::post};
        use serde_json::{Value, json};
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let texts = seen.clone();
        let handler = move |Json(request): Json<Value>| async move {
            let vector = |(index, text): (usize, &Value)| {
                let text = text.as_str().unwrap();
                texts.lock().unwrap().push(text.to_string());
                let off = ["vacation", "holiday"].iter().any(|w| text.contains(w));
                let embedding = if off { [2.0, 0.1] } else { [0.1, 2.0] };
                json!({"index": index, "embedding": embedding})
            };
            let input = request["input"].as_array().unwrap();
            let data: Vec<Value> = input.iter().enumerate().map(vector).collect();
            match input.iter().any(|text| refuses(text.as_str().unwrap())) {
                true => Err(StatusCode::BAD_REQUEST),
                false => Ok(Json(json!({"data": data}))),
            }
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().route("/v1/embeddings", post(handler));
        let served = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (endpoint, seen, served)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_question_in_other_words_is_answered_by_meaning() {
        let tree = Tree::new(&[
            ("a.md", "The gate opens at eight.\n"),
            ("b.md", "Everyone has 25 vacation days.\n"),
            ("c.md", "Forms are blue, for a day at the gate.\n"),
        ]);
        let (endpoint, seen, served) = embedder().await;
        let settings = Embeddings {
            endpoint,
            model: String::new(),
            key: None,
        };
        let open = || Directory::open(tree.root.path(), tree.data.path(), Some(&settings)).unwrap();
        // The vectors are made beside the questions, so the first ones may
        // go by words.
        let settled = async |source: &Directory, text: &str| {
            for _ in 0..200 {
                let found = ask(source, text).await;
                if found.len() == 3 {
                    return found;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
            panic!("no vectors");
        };
        let source = open();
        source.check().await.unwrap();
        let found = settled(&source, "What is my holiday allowance?").await;
        assert_eq!(found[0].source, "b.md");
        // Words and meaning take turns: the best of neither is lost.
        let found = settled(&source, "holiday forms").await;
        assert_eq!(sources(&found)[..2], ["c.md", "b.md"]);

        // A restart reads the vectors back, and one for each passage was made.
        drop(source);
        let source = open();
        source.check().await.unwrap();
        settled(&source, "holiday").await;
        let passages = |seen: &Mutex<Vec<String>>| {
            let seen = seen.lock().unwrap();
            seen.iter().filter(|text| text.ends_with('.')).count()
        };
        assert_eq!(passages(&seen), 3);

        // Content that is gone takes its vectors with it.
        assert_eq!(tree.cached(), 6);
        std::fs::remove_file(tree.root.path().join("a.md")).unwrap();
        open().check().await.unwrap();
        assert_eq!(tree.cached(), 4);

        // Without the server the words still decide.
        served.abort();
        let _ = served.await;
        // A connection that is open closes on its own, and may answer until
        // it has.
        let mut found = ask(&source, "vacation").await;
        for _ in 0..200 {
            if found.len() == 1 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
            found = ask(&source, "vacation").await;
        }
        assert_eq!(sources(&found), ["b.md"]);
        let error = format!("{:#}", open().check().await.unwrap_err());
        assert!(error.contains("embeddings"), "{error}");
    }

    /// Asks about a holiday until `b.md` answers, which only its vector
    /// makes it do.
    async fn found_by_meaning(source: &Directory) {
        for _ in 0..500 {
            if sources(&ask(source, "holiday").await).contains(&"b.md") {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("b.md has no vectors");
    }

    fn times(seen: &Mutex<Vec<String>>, part: &str) -> usize {
        let seen = seen.lock().unwrap();
        seen.iter().filter(|text| text.contains(part)).count()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_file_that_cannot_be_embedded_does_not_hold_up_the_others() {
        let tree = Tree::new(&[
            ("a.md", "The gate is unembeddable.\n"),
            ("b.md", "Everyone has 25 vacation days.\n"),
        ]);
        let (endpoint, seen, _served) = embedder_but(|text| text.contains("unembeddable")).await;
        let settings = Embeddings {
            endpoint,
            model: String::new(),
            key: None,
        };
        let source = Directory::open(tree.root.path(), tree.data.path(), Some(&settings)).unwrap();
        source.check().await.unwrap();
        found_by_meaning(&source).await;
        assert_eq!(sources(&ask(&source, "gate").await)[0], "a.md");

        // It is not sent again for every question, and is once it changes.
        tree.write("c.md", "Lunch is a vacation at noon.\n");
        for _ in 0..500 {
            if ask(&source, "holiday").await.len() == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(times(&seen, "at noon"), 1);
        assert_eq!(times(&seen, "unembeddable"), 1);
        tree.write("a.md", "The gate can be a holiday.\n");
        for _ in 0..500 {
            if ask(&source, "vacation").await.len() == 3 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("the changed file has no vectors");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn files_met_by_an_outage_are_embedded_after_it() {
        use std::sync::atomic::{AtomicBool, Ordering};
        let tree = Tree::new(&[]);
        let down = Arc::new(AtomicBool::new(false));
        let is_down = down.clone();
        let (endpoint, seen, _served) = embedder_but(move |_| is_down.load(Ordering::SeqCst)).await;
        let settings = Embeddings {
            endpoint,
            model: String::new(),
            key: None,
        };
        let source = Directory::open(tree.root.path(), tree.data.path(), Some(&settings)).unwrap();
        source.check().await.unwrap();
        down.store(true, Ordering::SeqCst);
        tree.write("a.md", "The gate opens at eight.\n");
        tree.write("b.md", "Everyone has 25 vacation days.\n");
        ask(&source, "holiday").await;
        for _ in 0..500 {
            // The first is `check`'s own.
            if times(&seen, "check") == 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(times(&seen, "check"), 2);
        assert_eq!(times(&seen, "gate"), 1);
        assert_eq!(times(&seen, "vacation"), 0, "one file shows the outage");
        down.store(false, Ordering::SeqCst);
        found_by_meaning(&source).await;
    }

    #[test]
    fn two_rankings_take_turns() {
        assert_eq!(alternate(vec![1, 2, 3], vec![2, 4]), [1, 2, 4, 3]);
        assert_eq!(alternate(vec![], vec![5]), [5]);
        assert_eq!(alternate(vec![5], vec![]), [5]);
    }

    #[tokio::test]
    async fn the_passage_that_answers_comes_first() {
        let tree = Tree::new(&[
            (
                "hr/leave.md",
                "# Leave\n\nThe rules.\n\n## Parental\n\nParental leave is 26 weeks.\n",
            ),
            ("hr/travel.md", "# Travel\n\nBook the train for trips.\n"),
            ("notes.txt", "The kitchen is on the second floor.\n"),
        ]);
        let source = tree.open();
        source.check().await.unwrap();
        let found = ask(&source, "How long is the parental leave?").await;
        assert_eq!(found[0].source, "hr/leave.md");
        assert_eq!(found[0].title.as_deref(), Some("Leave > Parental"));
        assert_eq!(found[0].text, "Parental leave is 26 weeks.");
        assert!(ask(&source, "zebra").await.is_empty());
        assert!(ask(&source, " ?! ").await.is_empty());
    }

    #[tokio::test]
    async fn a_changed_added_or_removed_file_counts_without_a_restart() {
        let tree = Tree::new(&[("a.txt", "The code word is walnut.")]);
        let source = tree.open();
        source.check().await.unwrap();
        assert_eq!(ask(&source, "walnut").await.len(), 1);
        // The same length, so only its content says it changed.
        tree.write("a.txt", "The code word is almond.");
        assert!(ask(&source, "walnut").await.is_empty());
        assert_eq!(ask(&source, "almond").await.len(), 1);
        tree.write("sub/b.txt", "A hazelnut.");
        assert_eq!(sources(&ask(&source, "hazelnut").await), ["sub/b.txt"]);
        std::fs::remove_file(tree.root.path().join("a.txt")).unwrap();
        assert!(ask(&source, "almond").await.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_link_out_of_the_root_is_not_followed() {
        use std::os::unix::fs::symlink;
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.txt"), "password walnut").unwrap();
        let tree = Tree::new(&[("real/inside.txt", "almond")]);
        let root = tree.root.path();
        symlink(outside.path().join("secret.txt"), root.join("file.txt")).unwrap();
        symlink(outside.path(), root.join("folder")).unwrap();
        symlink(root, root.join("loop")).unwrap();
        symlink(root.join("real"), root.join("alias")).unwrap();
        let source = tree.open();
        assert!(ask(&source, "walnut password").await.is_empty());
        // A file two names lead to is one file.
        assert_eq!(sources(&ask(&source, "almond").await), ["real/inside.txt"]);
    }

    /// The state a file or its directory is in when it is swapped between
    /// being found and being read.
    #[cfg(unix)]
    #[test]
    fn a_file_that_became_a_link_is_not_read() {
        use std::os::unix::fs::symlink;
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("a.txt"), "password walnut").unwrap();
        let tree = Tree::new(&[("docs/a.txt", "almond")]);
        let root = std::fs::canonicalize(tree.root.path()).unwrap();
        let (docs, path) = (root.join("docs"), root.join("docs/a.txt"));
        let read = || read(&root, &path, tree.data.path(), None, None);
        assert_eq!(read().unwrap().1[0].text, "almond");
        std::fs::remove_file(&path).unwrap();
        symlink(outside.path().join("a.txt"), &path).unwrap();
        assert!(read().is_err());
        std::fs::remove_dir_all(&docs).unwrap();
        symlink(outside.path(), &docs).unwrap();
        assert!(read().is_err());
    }

    #[tokio::test]
    async fn hidden_and_unreadable_files_are_left_out() {
        let tree = Tree::new(&[(".git/config", "walnut"), (".env", "walnut")]);
        std::fs::write(tree.root.path().join("blob.bin"), b"walnut \xff\xfe\x00").unwrap();
        let source = tree.open();
        source.check().await.unwrap();
        assert!(ask(&source, "walnut").await.is_empty());
    }

    #[tokio::test]
    async fn extracted_text_is_kept_by_content_and_pruned() {
        let tree = Tree::new(&[
            ("a.txt", "walnut"),
            ("copy.txt", "walnut"),
            ("b.txt", "almond"),
        ]);
        tree.open().check().await.unwrap();
        assert_eq!(tree.cached(), 2);
        // The cache is what a second start reads.
        for entry in walkdir::WalkDir::new(tree.data.path())
            .into_iter()
            .flatten()
        {
            if entry.file_type().is_file() {
                let text = std::fs::read_to_string(entry.path()).unwrap();
                std::fs::write(entry.path(), text.replace("almond", "cached")).unwrap();
            }
        }
        assert_eq!(ask(&tree.open(), "cached").await.len(), 1);
        std::fs::remove_file(tree.root.path().join("b.txt")).unwrap();
        tree.open().check().await.unwrap();
        assert_eq!(tree.cached(), 1);
    }

    #[tokio::test]
    async fn a_root_that_disappears_is_a_failure() {
        let tree = Tree::new(&[("sub/a.txt", "walnut")]);
        let source =
            Directory::open(&tree.root.path().join("sub"), tree.data.path(), None).unwrap();
        std::fs::remove_dir_all(tree.root.path().join("sub")).unwrap();
        let query = Query {
            text: "walnut".into(),
            limit: 1,
        };
        assert!(source.retrieve(&query).await.is_err());
    }

    #[tokio::test]
    async fn a_pdf_and_an_office_document_are_read() {
        let tree = Tree::new(&[]);
        let pdf = crate::pdf::encode_text("Menu", "The soup of the day is pumpkin.").unwrap();
        std::fs::write(tree.root.path().join("menu.pdf"), pdf).unwrap();
        let docx = crate::office::convert(
            b"# Parking\n\nThe garage closes at midnight.\n",
            "md",
            "docx",
            tree.root.path(),
        )
        .unwrap();
        std::fs::write(tree.root.path().join("parking.docx"), docx).unwrap();
        let source = tree.open();
        assert_eq!(sources(&ask(&source, "pumpkin").await), ["menu.pdf"]);
        assert_eq!(sources(&ask(&source, "garage").await), ["parking.docx"]);
    }

    #[tokio::test]
    async fn every_page_of_a_long_pdf_is_found_and_named() {
        let tree = Tree::new(&[]);
        let mut lines: Vec<String> = (0..2000)
            .map(|line| format!("Clause {line} is about {}", "ordinary matters ".repeat(4)))
            .collect();
        lines[1990] = "The walnut store is locked after 12 months.".into();
        let pdf = crate::pdf::encode_text("Long", &lines.join("\n")).unwrap();
        std::fs::write(tree.root.path().join("long.pdf"), pdf).unwrap();
        let source = tree.open();
        let found = &ask(&source, "walnut").await[0];
        assert!(found.text.contains("walnut store"), "{}", found.text);
        let page = found.title.as_deref().unwrap().strip_prefix("Page ");
        assert!(page.unwrap().parse::<usize>().unwrap() > 20, "{page:?}");
        for note in ["Inspected", "embedded text", "PDF:"] {
            let clean = source.files.lock().unwrap();
            let clean = clean.values().flat_map(|file| file.chunks.iter());
            assert_eq!(clean.filter(|chunk| chunk.text.contains(note)).count(), 0);
        }
        // Read from the disk, a passage has its page still, and the number of
        // one is no word to find it by.
        let again = tree.open();
        assert_eq!(ask(&again, "walnut").await[0].title, found.title);
        let twelve = Terms::of(&[("12", 1)]);
        assert_eq!(by_words(&[&twelve], "12"), [0]);
        let page = Chunk::new(by_page(&[(12, "words".into())]).remove(0));
        assert!(by_words(&[&page.terms], "12").is_empty());
    }

    #[test]
    fn a_pdf_read_by_ocr_replaces_the_one_that_waited() {
        let files = Files::default();
        let file = |key: &str| File {
            name: "x.pdf".into(),
            size: 1,
            modified: None,
            settled: true,
            key: key.into(),
            chunks: Arc::default(),
        };
        for (path, key) in [("/a", "k-unscanned"), ("/b", "k2-unscanned"), ("/c", "k")] {
            files.lock().unwrap().insert(path.into(), file(key));
        }
        scanned(&files, "k", by_page(&[(3, "read".into())]));
        let files = files.lock().unwrap();
        let of = |path: &str| {
            let file = &files[Path::new(path)];
            (file.key.as_str(), file.chunks.len())
        };
        assert_eq!(of("/a"), ("k", 1));
        assert_eq!(of("/b"), ("k2-unscanned", 0));
        assert_eq!(of("/c"), ("k", 0));
    }

    #[test]
    fn headings_in_code_and_in_other_files_do_not_split() {
        let markdown = "intro\n# One\n```\n# not a heading\n```\n## Two ##\nbody\n# Three\nend\n";
        let titles: Vec<Option<String>> =
            split(markdown, true).into_iter().map(|p| p.title).collect();
        let title = |t: &str| Some(t.to_string());
        assert_eq!(
            titles,
            [None, title("One"), title("One > Two"), title("Three")]
        );
        assert_eq!(split("# a comment\nx = 1\n", false).len(), 1);
    }

    #[test]
    fn a_long_section_is_cut_at_paragraphs_and_loses_nothing() {
        let text = (0..200)
            .map(|i| format!("Paragraph {i} é says something."))
            .collect::<Vec<_>>()
            .join("\n\n");
        let pieces = by_size(&text);
        assert!(pieces.len() > 3);
        assert!(pieces.iter().all(|p| p.len() <= PASSAGE_BYTES));
        assert!(pieces.iter().all(|p| p.starts_with("Paragraph")));
        assert_eq!(pieces.join("\n\n"), text);
        let solid = "é".repeat(PASSAGE_BYTES);
        assert_eq!(by_size(&solid).concat(), solid);
    }

    #[test]
    fn text_without_spaces_is_found_by_part_of_it() {
        let file = File {
            name: "a".into(),
            size: 0,
            modified: None,
            settled: true,
            key: String::new(),
            chunks: Arc::new(vec![
                Chunk::new(Piece {
                    title: None,
                    text: "育儿假为二十六周。".into(),
                    page: None,
                }),
                Chunk::new(Piece {
                    title: None,
                    text: "厨房在二楼。".into(),
                    page: None,
                }),
            ]),
        };
        let query = Query {
            text: "育儿假有多长？".into(),
            limit: 5,
        };
        let found = search(&[file], &query, None);
        assert_eq!(found.len(), 1);
        assert!(found[0].text.starts_with("育儿假"));
    }
}
