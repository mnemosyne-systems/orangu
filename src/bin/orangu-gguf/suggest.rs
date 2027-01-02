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

//! Data-volume advice, without training a tokenizer or allocating weights.

use crate::{corpus, manifest::Manifest};
use anyhow::{Context, Result, bail};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::BTreeSet, fs::File, io::Read, path::Path};

// Large plain-text shards are streamed. Limit decompression and PDF
// extraction separately.
const MAX_INSPECTED_BYTES: u64 = 64 << 20;
const BYTES_PER_TOKEN: u64 = 4;

pub struct Profile {
    pub size: &'static str,
    pub experts: Option<usize>,
    pub mtp: bool,
    pub trial: bool,
}

// Practical starting points for experiments, based on the estimated volume
// of unique text. The training resolver supplies the concrete architecture.
pub fn profile(tokens: u64) -> Profile {
    let (size, experts, mtp, trial) = match tokens {
        0..10_000_000 => ("tiny", None, false, true),
        10_000_000..100_000_000 => ("smoke", None, false, true),
        100_000_000..1_000_000_000 => ("1b", None, false, false),
        _ => ("3B-A1B", Some(16), true, false),
    };
    Profile {
        size,
        experts,
        mtp,
        trial,
    }
}

#[derive(Debug, Clone)]
pub struct Model {
    pub training_size: String,
    pub parameters: u64,
    pub active: u64,
    pub experts: usize,
    pub used: usize,
    pub width: usize,
    pub shared_width: usize,
    pub balance: f32,
    pub mtp: bool,
    pub trial: bool,
    pub note: Option<String>,
}

#[derive(Debug, Default)]
struct Stats {
    bytes: u64,
    files: usize,
    duplicates: usize,
    rejected: usize,
    unavailable: Vec<String>,
    scan: corpus::ScanReport,
}

impl Stats {
    fn tokens(&self) -> u64 {
        self.bytes.div_ceil(BYTES_PER_TOKEN)
    }
}

/// The resolver is the training backend: advice must name a real shape,
/// not invent a mixture from text volume alone.
pub fn run(
    path: &Path,
    fetch: bool,
    fit: impl FnOnce(&Manifest, u64) -> Result<Model>,
) -> Result<()> {
    let manifest = Manifest::load(path)?;
    if manifest.init.is_some() {
        bail!("suggest sizes new pretraining runs; init fixes the existing model's shape");
    }
    if fetch && manifest.offline {
        bail!("--fetch conflicts with the manifest's offline setting");
    }
    let work = match &manifest.work_dir {
        Some(work) => work.clone(),
        None => crate::default_work_dir(path)?,
    };
    let cache = work.join("corpus");
    let mut roots = Vec::new();
    let mut unavailable = Vec::new();
    if manifest.offline {
        roots.push(corpus::Root::repository(cache, manifest.max_file_size));
    } else if fetch {
        roots.extend(
            corpus::fetch_all(&manifest, &cache, manifest.jobs)?
                .into_iter()
                .map(|path| corpus::Root::repository(path, manifest.max_file_size)),
        );
    } else {
        for source in &manifest.repositories {
            let root = corpus::home(source, &cache);
            if root.exists() {
                roots.push(corpus::Root::repository(root, manifest.max_file_size));
            } else {
                unavailable.push(format!(
                    "source {:?} is not available locally; use --fetch",
                    source.url
                ));
            }
        }
    }
    if let Some(settings) = &manifest.wikipedia {
        let directory = work.join("wikipedia");
        if fetch {
            crate::wikipedia::fetch(&directory, settings, &|_| {})?;
        }
        if directory.is_dir() {
            roots.push(corpus::Root::generated(directory));
        } else {
            unavailable.push("Wikipedia text is not cached; use --fetch".into());
        }
    }
    let mut stats = measure(&roots, &corpus::Exclude::new(&manifest.exclude)?)?;
    stats.unavailable.extend(unavailable);
    println!(
        "Corpus: {} unique text files, {} decoded bytes",
        stats.files, stats.bytes
    );
    println!(
        "Skipped: {} duplicate files, {} non-text/empty files, {} by extension, {} by size, {} by exclude rules",
        stats.duplicates,
        stats.rejected,
        stats.scan.skipped_extension,
        stats.scan.skipped_large,
        stats.scan.excluded
    );
    for source in &manifest.excluded {
        println!("Excluded by licence: {:?} ({})", source.url, source.license);
    }
    for reason in &stats.unavailable {
        eprintln!("Not measured: {reason}");
    }
    if stats.scan.unreadable > 0 {
        eprintln!(
            "Not measured: {} filesystem entries could not be read",
            stats.scan.unreadable
        );
    }
    if !stats.unavailable.is_empty() || stats.scan.unreadable > 0 {
        bail!("the corpus estimate is incomplete; no model recommendation was made");
    }
    if stats.bytes == 0 {
        bail!("no usable training text was found");
    }
    println!(
        "Estimated tokens: {} (4 UTF-8 bytes per token)",
        stats.tokens()
    );
    let model = fit(&manifest, stats.tokens())?;
    println!("{}", render(&manifest, &model)?);
    Ok(())
}

fn measure(roots: &[corpus::Root], exclude: &corpus::Exclude) -> Result<Stats> {
    let (files, scan) = corpus::scan(roots, exclude);
    let mut stats = Stats {
        scan,
        ..Stats::default()
    };
    let mut paths = BTreeSet::new();
    let mut contents = BTreeSet::new();
    for path in files {
        let canonical = match path.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                stats.unavailable.push(format!("{path:?}: {error}"));
                continue;
            }
        };
        if !paths.insert(canonical.clone()) {
            continue;
        }
        match text(&path) {
            Ok(Some((bytes, digest))) => {
                if !contents.insert(digest) {
                    stats.duplicates += 1;
                    continue;
                }
                stats.bytes = stats
                    .bytes
                    .checked_add(bytes)
                    .context("corpus byte count overflow")?;
                stats.files += 1;
            }
            Ok(_) => stats.rejected += 1,
            Err(error) => stats.unavailable.push(format!("{canonical:?}: {error}")),
        }
    }
    Ok(stats)
}

type MeasuredText = (u64, [u8; 32]);

fn text(path: &Path) -> Result<Option<MeasuredText>> {
    if corpus::is_pdf(path) {
        if path.metadata()?.len() > MAX_INSPECTED_BYTES {
            bail!("PDF exceeds the 64 MiB inspection limit");
        }
        let Some(text) = corpus::read_document(path) else {
            return Ok(None);
        };
        return read_text(text.as_bytes(), Some(MAX_INSPECTED_BYTES));
    }
    let file = File::open(path)?;
    if !file.metadata()?.is_file() {
        bail!("not a regular file");
    }
    let name = path
        .file_name()
        .context("file has no name")?
        .to_string_lossy()
        .to_ascii_lowercase();
    if name.ends_with(".gz") {
        read_text(
            flate2::read::GzDecoder::new(file),
            Some(MAX_INSPECTED_BYTES),
        )
    } else if name.ends_with(".bz2") {
        read_text(bzip2::read::BzDecoder::new(file), Some(MAX_INSPECTED_BYTES))
    } else {
        read_text(file, None)
    }
}

fn read_text(mut reader: impl Read, limit: Option<u64>) -> Result<Option<MeasuredText>> {
    // A UTF-8 code point can leave at most three bytes for the next read.
    let mut buffer = [0; (64 << 10) + 3];
    let mut carry = 0;
    let mut total = 0u64;
    let mut has_text = false;
    let mut hasher = Sha256::new();
    loop {
        let read = match reader.read(&mut buffer[carry..]) {
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            result => result?,
        };
        if read == 0 {
            return Ok((carry == 0 && has_text).then(|| (total, hasher.finalize().into())));
        }
        let end = carry + read;
        total = total
            .checked_add(read as u64)
            .context("decoded text byte count overflow")?;
        if limit.is_some_and(|limit| total > limit) {
            bail!("decoded text exceeds the inspection limit");
        }
        let chunk = &buffer[..end];
        if chunk.contains(&0) {
            return Ok(None);
        }
        let valid = match std::str::from_utf8(chunk) {
            Ok(text) => text,
            Err(error) if error.error_len().is_none() => {
                std::str::from_utf8(&chunk[..error.valid_up_to()])?
            }
            Err(_) => return Ok(None),
        };
        has_text = has_text || !valid.trim().is_empty();
        let consumed = valid.len();
        hasher.update(&buffer[carry..end]);
        carry = end - consumed;
        buffer.copy_within(consumed..end, 0);
    }
}

fn render(manifest: &Manifest, model: &Model) -> Result<String> {
    let mut lines = Vec::new();
    if model.trial {
        lines.push("Pipeline trial only. Gather more text before a larger training run.".into());
    }
    lines.extend([
        format!("Parameters (base model): {}", model.parameters),
        format!("Active parameters (base model): {}", model.active),
        format!(
            "MoE: {} experts, {} used per token",
            model.experts, model.used
        ),
        format!("MTP: {}", if model.mtp { "Yes" } else { "No" }),
    ]);
    if let Some(note) = &model.note {
        lines.push(note.clone());
    }
    let mut yaml = json!({
        "architecture": manifest.architecture,
        "vocab_size": manifest.vocab_size,
        "training_size": model.training_size,
        "mtp": model.mtp,
        "moe": {
            "experts": model.experts,
            "used": model.used,
            "width": model.width,
            "shared_width": model.shared_width,
        },
    });
    yaml["moe"]["balance"] = serde_json::from_str(&model.balance.to_string())?;
    lines.push(format!(
        "\nStarting settings (keep the manifest's sources):\n{}",
        serde_yaml::to_string(&yaml)?
    ));
    Ok(lines.join("\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, io::Write};

    fn root(path: &Path) -> corpus::Root {
        corpus::Root::repository(path.to_path_buf(), 1 << 20)
    }
    fn example() -> Model {
        Model {
            training_size: "tiny".into(),
            parameters: 40_000_000,
            active: 20_000_000,
            experts: 8,
            used: 2,
            width: 256,
            shared_width: 256,
            balance: 0.001,
            mtp: false,
            trial: true,
            note: None,
        }
    }
    #[test]
    fn counts_decoded_text_once_across_duplicate_contents_and_overlapping_roots() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("nested")).unwrap();
        fs::write(dir.path().join("a.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.path().join("nested/copy.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.path().join("nested/other.md"), "different text\n").unwrap();
        let stats = measure(
            &[root(dir.path()), root(&dir.path().join("nested"))],
            &corpus::Exclude::default(),
        )
        .unwrap();
        assert_eq!(stats.files, 2);
        assert_eq!(stats.duplicates, 1);
        assert_eq!(
            stats.bytes,
            ("fn main() {}\n".len() + "different text\n".len()) as u64
        );
    }
    #[test]
    fn honours_corpus_filters_and_excludes_binary_invalid_and_empty_text() {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir(dir.path().join("node_modules")).unwrap();
        for name in [
            "good.rs",
            "skip.rs",
            "bad.min.js",
            "node_modules/a.rs",
            "image.png",
        ] {
            fs::write(dir.path().join(name), "hello corpus\n").unwrap();
        }
        fs::write(dir.path().join("binary.txt"), b"binary\0text").unwrap();
        fs::write(dir.path().join("invalid.txt"), [255, 254]).unwrap();
        fs::write(dir.path().join("white.txt"), " \n ").unwrap();
        let stats = measure(
            &[root(dir.path())],
            &corpus::Exclude::new(&["skip.rs".into()]).unwrap(),
        )
        .unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.bytes, 13);
        assert_eq!(stats.rejected, 3);
        assert_eq!(stats.scan.excluded, 1);
        assert_eq!(stats.scan.skipped_extension, 2);
    }
    #[test]
    fn compressed_sources_are_counted_after_decoding() {
        let dir = tempfile::tempdir().unwrap();
        let contents = b"compressed training text\n";
        let mut gzip = flate2::write::GzEncoder::new(
            File::create(dir.path().join("a.txt.gz")).unwrap(),
            flate2::Compression::default(),
        );
        gzip.write_all(contents).unwrap();
        gzip.finish().unwrap();
        let mut bzip = bzip2::write::BzEncoder::new(
            File::create(dir.path().join("b.txt.bz2")).unwrap(),
            bzip2::Compression::default(),
        );
        bzip.write_all(contents).unwrap();
        bzip.finish().unwrap();
        let stats = measure(&[root(dir.path())], &corpus::Exclude::default()).unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.duplicates, 1);
        assert_eq!(stats.bytes, contents.len() as u64);
    }
    #[test]
    fn reads_large_generated_shards_without_the_document_limit() {
        let directory = tempfile::tempdir().unwrap();
        let mut shard = File::create(directory.path().join("wiki.txt")).unwrap();
        let chunk = vec![b'x'; 1 << 20];
        for _ in 0..65 {
            shard.write_all(&chunk).unwrap();
        }
        drop(shard);
        let stats = measure(
            &[corpus::Root::generated(directory.path().to_path_buf())],
            &corpus::Exclude::default(),
        )
        .unwrap();
        assert_eq!(stats.files, 1);
        assert_eq!(stats.bytes, 65 << 20);
        assert!(stats.unavailable.is_empty());
    }

    #[test]
    fn streaming_handles_split_utf8_and_rejects_invalid_or_truncated_text() {
        let mut text = vec![b'a'; (64 << 10) + 2];
        text.extend_from_slice("🦀".as_bytes());
        let measured = read_text(text.as_slice(), None).unwrap().unwrap();
        let digest: [u8; 32] = Sha256::digest(&text).into();
        assert_eq!(measured, (text.len() as u64, digest));
        assert!(read_text(&text[..text.len() - 1], None).unwrap().is_none());
        assert!(read_text(&b"abc\xff"[..], None).unwrap().is_none());
        assert!(read_text(&b"abc\0"[..], None).unwrap().is_none());
        assert!(read_text(" \u{2003}\n".as_bytes(), None).unwrap().is_none());
        assert!(read_text(&b"12345"[..], Some(4)).is_err());
    }

    #[test]
    fn inaccessible_walks_are_reported_instead_of_looking_like_an_empty_corpus() {
        let dir = tempfile::tempdir().unwrap();
        let stats = measure(
            &[root(&dir.path().join("missing"))],
            &corpus::Exclude::default(),
        )
        .unwrap();
        assert_eq!(stats.scan.unreadable, 1);
    }
    #[test]
    fn incomplete_or_offline_sources_never_invoke_the_model_resolver_or_create_a_cache() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.yaml");
        let cache = dir.path().join("cache");
        let contents = serde_yaml::to_string(&json!({"work_dir":cache,"repositories":[{"url":"https://example.invalid/project.git","license":"MIT"}]})).unwrap();
        fs::write(&path, &contents).unwrap();
        let error = run(&path, false, |_, _| {
            panic!("missing data reached the resolver")
        })
        .unwrap_err();
        assert!(error.to_string().contains("incomplete"));
        assert!(!cache.exists());
        assert_eq!(fs::read_to_string(&path).unwrap(), contents);
        let value = json!({"offline":true,"work_dir":cache,"repositories":[{"url":"https://example.invalid/project.git","license":"MIT"}]});
        fs::write(&path, serde_yaml::to_string(&value).unwrap()).unwrap();
        assert!(
            run(&path, true, |_, _| panic!(
                "offline data reached the resolver"
            ))
            .unwrap_err()
            .to_string()
            .contains("offline")
        );
        assert!(!cache.exists());
    }
    #[test]
    fn offline_estimates_use_the_training_cache_instead_of_repository_paths() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("local-source");
        fs::create_dir(&source).unwrap();
        fs::write(source.join("unused.txt"), "this directory is not read").unwrap();
        let work = dir.path().join("cache");
        fs::create_dir_all(work.join("corpus")).unwrap();
        fs::write(work.join("corpus/cached.txt"), "12345678").unwrap();
        let path = dir.path().join("data.yaml");
        let value = json!({
            "offline":true,"work_dir":work,"repositories":[{"url":source,"license":"MIT"}]
        });
        fs::write(&path, serde_yaml::to_string(&value).unwrap()).unwrap();
        let mut called = false;
        run(&path, false, |_, tokens| {
            called = true;
            assert_eq!(tokens, 2);
            Ok(example())
        })
        .unwrap();
        assert!(called);
    }

    #[test]
    fn advice_changes_with_data_size_and_serializes_the_selected_mtp_setting() {
        let profile = profile(1_000_000_000);
        assert_eq!(profile.size, "3B-A1B");
        assert_eq!(profile.experts, Some(16));
        assert!(profile.mtp);
        let manifest =
            Manifest::parse(r#"{"repositories":[{"url":"data","license":"MIT"}]}"#).unwrap();
        let trial = example();
        let rendered = render(&manifest, &trial).unwrap();
        assert!(rendered.contains("Pipeline trial only"));
        assert!(rendered.contains("MTP: No"));
        let model = Model {
            training_size: profile.size.into(),
            mtp: profile.mtp,
            trial: profile.trial,
            ..trial
        };
        let rendered = render(&manifest, &model).unwrap();
        let (_, yaml) = rendered
            .split_once("Starting settings (keep the manifest's sources):\n")
            .unwrap();
        let value: serde_json::Value = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(value["mtp"], true);
        assert_eq!(value["training_size"], "3B-A1B");
        assert_eq!(value["vocab_size"], manifest.vocab_size);
    }
}
