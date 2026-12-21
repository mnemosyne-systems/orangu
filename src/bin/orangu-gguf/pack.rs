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

//! Corpus text to token streams on disk.
//!
//! `tokens.bin` is the training set: token ids in one flat sequence, with an
//! end-of-document token between documents. An id takes two bytes when the
//! vocabulary has at most 65,536 tokens and four otherwise, which the file's
//! [`Header`] says. Training cuts
//! windows out of it ([`crate::windows`]), so a window may straddle that
//! boundary — which is deliberate. It is the only way the model ever sees
//! the token that ends a document, and therefore the only way it learns to
//! emit one.
//!
//! `validation.bin` is what is held back: the same share of every source, in
//! one stream for each kind of text ([`Group`]), and in neither case in
//! `tokens.bin` as well.
//!
//! Documents are packed one source after another, and within a source in a
//! shuffled order, the same one for the same files. `tokens.json` says where
//! each source's tokens lie ([`Part`]), which is what lets a manifest weigh
//! them ([`mix`]) without packing again.
//!
//! Files are deduplicated before they are packed ([`choose`]). A corpus
//! assembled from public repositories contains the same vendored header,
//! licence text, and generated file dozens of times over, as it is or with
//! another version in its first line; training on those copies teaches
//! nothing except to memorize them, and one in the training set of a file that
//! is held back makes validation a test of memory.

use anyhow::{Context, Result, bail, ensure};
use rayon::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{BufWriter, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
};

use crate::corpus;
use crate::manifest::{Manifest, Mixture};
use crate::model::Rng;
use crate::similar;
use crate::vocab::Encoder;

/// Text to token ids and back, by a tokenizer trained here or a model
/// file's.
pub trait Encode: Sync {
    fn encode(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    /// The token that ends a document.
    fn eos(&self) -> u32;
    /// The bytes an id takes in a packed stream.
    fn id_width(&self) -> usize;
}

impl Encode for Encoder<'_> {
    fn encode(&self, text: &str) -> Vec<u32> {
        Encoder::encode(self, text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        Encoder::decode(self, ids)
    }
    fn eos(&self) -> u32 {
        Encoder::eos(self)
    }
    fn id_width(&self) -> usize {
        Encoder::id_width(self)
    }
}
use crate::windows::Mix;

/// The kinds of text validation is reported for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Group {
    /// A repository's files, its documentation included.
    Code,
    /// The Wikipedia slice.
    Prose,
    Pdf,
    /// Conversations, trained on where the assistant speaks.
    Chat,
}

impl Group {
    pub const ALL: [Group; 4] = [Group::Code, Group::Prose, Group::Pdf, Group::Chat];

    pub fn name(self) -> &'static str {
        match self {
            Group::Code => "code",
            Group::Prose => "prose",
            Group::Pdf => "PDF",
            Group::Chat => "conversations",
        }
    }
}

/// A file to pack, and where it came from.
#[derive(Debug, Clone)]
pub struct Document {
    pub path: PathBuf,
    /// The name of the source it is part of ([`source_name`]).
    pub source: String,
    pub group: Group,
}

/// What a source is called in `tokens.json`: its directory in `corpus_dir`, or
/// for one that is read where it is, its path.
pub fn source_name(home: &Path, corpus_dir: &Path) -> String {
    let inside = home.strip_prefix(corpus_dir).ok();
    match inside.and_then(|inside| inside.iter().next()) {
        Some(first) => Path::new(first).display().to_string(),
        None => home.display().to_string(),
    }
}

/// The documents of `files`. A source is a directory of `corpus_dir`, or one
/// of `roots` elsewhere; the files under `prose` are prose.
pub fn documents(
    files: &[PathBuf],
    roots: &[corpus::Root],
    corpus_dir: &Path,
    prose: &Path,
) -> Vec<Document> {
    files
        .iter()
        .map(|path| {
            let home = if path.starts_with(corpus_dir) {
                path
            } else {
                let mut roots = roots.iter().map(|r| &r.path);
                roots.find(|r| path.starts_with(r)).unwrap_or(path)
            };
            Document {
                path: path.clone(),
                source: source_name(home, corpus_dir),
                group: if corpus::is_pdf(path) {
                    Group::Pdf
                } else if path.starts_with(prose) {
                    Group::Prose
                } else {
                    Group::Code
                },
            }
        })
        .collect()
}

/// How the streams are laid out and chosen. Raised when either changes, so
/// that streams of another format are packed again instead of read.
const FORMAT: u32 = 4;

/// What a stream's file begins with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Header {
    /// Bytes an id takes: 2 or 4.
    width: usize,
    tokens: u64,
}

impl Header {
    const MAGIC: [u8; 8] = *b"ORANGUTK";
    /// The magic, the format and the width as `u32`s, and the token count as a
    /// `u64`; little-endian, as the ids after it are.
    const BYTES: usize = 24;

    fn encode(&self) -> [u8; Self::BYTES] {
        let mut out = [0; Self::BYTES];
        out[..8].copy_from_slice(&Self::MAGIC);
        out[8..12].copy_from_slice(&FORMAT.to_le_bytes());
        out[12..16].copy_from_slice(&(self.width as u32).to_le_bytes());
        out[16..].copy_from_slice(&self.tokens.to_le_bytes());
        out
    }

    /// The header of a file with these bytes, which has to be as long as it
    /// says.
    fn decode(file: &[u8]) -> Result<Self> {
        let Some((head, ids)) = file.split_first_chunk::<{ Self::BYTES }>() else {
            bail!("it is too short for a token stream");
        };
        let number = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| head[at + i]));
        if head[..8] != Self::MAGIC {
            bail!("it is not a token stream of this version");
        }
        if number(8) != FORMAT {
            bail!("it is a token stream of format {}, not {FORMAT}", number(8));
        }
        let width = number(12) as usize;
        if width != 2 && width != 4 {
            bail!("its ids are {width} bytes wide");
        }
        let tokens = number(16) as u64 | (number(20) as u64) << 32;
        if tokens.checked_mul(width as u64) != Some(ids.len() as u64) {
            bail!("it is not complete");
        }
        Ok(Header { width, tokens })
    }
}

/// Tokens of `tokens.bin` that came from one source and are of one kind. The
/// parts lie one after another.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Part {
    pub source: String,
    pub group: Group,
    pub tokens: u64,
}

/// What the two streams hold, written after both: streams without it, or
/// that disagree with it, are not used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Contents {
    format: u32,
    /// The `near_duplicates` they were packed with.
    near_duplicates: f64,
    /// Tokens in `tokens.bin`.
    tokens: u64,
    parts: Vec<Part>,
    /// Tokens of each group in `validation.bin`, in the order they lie.
    validation: Vec<(Group, u64)>,
    /// Which model file's tokenizer packed them; empty for one trained here.
    #[serde(default)]
    tokenizer: String,
}

/// Where a work directory keeps its streams.
#[derive(Debug, Clone)]
pub struct Streams {
    pub tokens: PathBuf,
    pub validation: PathBuf,
    contents: PathBuf,
    /// The copies left out: how alike, which, and the one that was kept.
    copies: PathBuf,
    /// Which model file's tokenizer packs them ([`crate::init::Init::stamp`]);
    /// empty for one trained here.
    pub tokenizer: String,
}

impl Streams {
    pub fn of(work: &Path) -> Self {
        Streams {
            tokens: work.join("tokens.bin"),
            validation: work.join("validation.bin"),
            contents: work.join("tokens.json"),
            copies: work.join("near-duplicates.tsv"),
            tokenizer: String::new(),
        }
    }

    /// Why the streams have to be packed, or `None` when they can be read by a
    /// run whose `near_duplicates` is `near`.
    pub fn stale(&self, near: f64) -> Option<&'static str> {
        if !self.tokens.exists() {
            return Some("there is none yet");
        }
        let Some(contents) = self.contents() else {
            return Some("it was packed by another version");
        };
        if contents.near_duplicates != near {
            return Some("near_duplicates has changed");
        }
        if contents.tokenizer != self.tokenizer {
            return Some("they were packed with another tokenizer");
        }
        let held: u64 = contents.validation.iter().map(|(_, n)| n).sum();
        let holds = |path: &Path, tokens: u64| {
            Tokens::open(path).is_ok_and(|stream| stream.len() as u64 == tokens)
        };
        let parts: u64 = contents.parts.iter().map(|p| p.tokens).sum();
        (parts != contents.tokens
            || !holds(&self.tokens, contents.tokens)
            || !holds(&self.validation, held))
        .then_some("it is not complete")
    }

    fn contents(&self) -> Option<Contents> {
        let text = std::fs::read_to_string(&self.contents).ok()?;
        let contents: Contents = serde_json::from_str(&text).ok()?;
        (contents.format == FORMAT).then_some(contents)
    }

    /// The training stream, its parts, and what is held back from it.
    pub fn open(&self) -> Result<(Tokens, Vec<Part>, Validation)> {
        let contents = self.contents().with_context(|| {
            format!("{} does not describe the streams", self.contents.display())
        })?;
        let mut at = 0;
        let groups: Vec<(Group, Range<usize>)> = contents
            .validation
            .iter()
            .map(|&(group, n)| {
                let range = at..at + n as usize;
                at = range.end;
                (group, range)
            })
            .collect();
        Ok((
            Tokens::open(&self.tokens)?,
            contents.parts,
            Validation {
                tokens: (at > 0)
                    .then(|| Tokens::open(&self.validation))
                    .transpose()?,
                groups,
            },
        ))
    }
}

/// The text held back from training.
pub struct Validation {
    /// Absent when nothing is.
    pub tokens: Option<Tokens>,
    /// Where each group with any lies.
    pub groups: Vec<(Group, Range<usize>)>,
}

/// What packing produced.
#[derive(Debug, Default, Clone)]
pub struct PackReport {
    pub documents: usize,
    /// Files with the same text as one that was kept.
    pub duplicates: usize,
    /// Files nearly the same as one that was kept, and their bytes.
    pub near_duplicates: usize,
    pub near_bytes: u64,
    pub unreadable: usize,
    /// Tokens to train on.
    pub tokens: u64,
    /// Tokens held back, by group.
    pub held: Vec<(Group, u64)>,
    /// Sources too small to hold anything back alone, which do it together.
    pub pooled: usize,
    pub bytes: u64,
    /// The conversations packed after the documents.
    pub chat: Option<ChatReport>,
}

/// Files read at a time, and their bytes unless one alone is larger. Large
/// enough that the parallel encode is worth its setup, small enough that a
/// corpus of any size stays within a bounded amount of memory.
const CHUNK: usize = 512;
const CHUNK_BYTES: u64 = 256 << 20;

/// How alike two documents look from which neither is held back while both are
/// packed: a model that is trained on one has read much of the other.
const RELATED: f64 = 0.5;
/// Documents a possible copy is compared with, the most promising first.
const COMPARED: usize = 8;

/// One in this many of a source's tokens is held back for validation.
const HELD_SHARE: u64 = 100;
/// The least held back at a time: shorter pieces say more about a missing
/// beginning than about the model.
const HELD_PIECE: u64 = 512;
/// A document up to this many times what is due is held back whole. A longer
/// one gives its end, as much as is due: a shard of Wikipedia is one document.
const HELD_WHOLE: u64 = 8;
/// The packing order's seed. Not the manifest's, so that runs which differ
/// in their seed are measured on the same text.
const ORDER_SEED: u64 = 0x0DE5_0F7E_7E57;

/// What has been seen of one source, and held back of it.
#[derive(Debug, Clone, Copy, Default)]
struct Share {
    seen: u64,
    held: u64,
}

impl Share {
    /// How many of the next document's `n` tokens, from its end, are held
    /// back; none of one that others have much of, whose turn passes to the
    /// next.
    fn take(&mut self, n: u64, related: bool) -> u64 {
        self.seen += n;
        if related {
            return 0;
        }
        let due = (self.seen / HELD_SHARE).saturating_sub(self.held);
        let taken = if due < HELD_PIECE {
            0
        } else if n <= due * HELD_WHOLE {
            n
        } else {
            due
        };
        self.held += taken;
        taken
    }
}

/// The documents being written to the streams, source by source.
struct Packing<'a> {
    documents: &'a [Document],
    /// For every document, whether another has much of it too.
    related: &'a [bool],
    eos: u32,
    train: Stream,
    /// One for each group.
    held: Vec<Stream>,
    parts: Vec<Part>,
    /// Of the source being written.
    share: Share,
    /// Whether that source is known to be large enough to hold back from.
    large: bool,
    /// Its documents until then.
    waiting: Vec<(usize, Vec<u32>)>,
    waiting_tokens: u64,
    /// Of the sources that never were, taken as one.
    small: Share,
    /// How many those are.
    pooled: usize,
}

impl Packing<'_> {
    /// The next document in packing order, as `ids`.
    fn add(&mut self, i: usize, ids: Vec<u32>) -> Result<()> {
        let Document { source, group, .. } = &self.documents[i];
        if self
            .parts
            .last()
            .is_none_or(|p| p.source != *source || p.group != *group)
        {
            self.end_source()?;
            self.parts.push(Part {
                source: source.clone(),
                group: *group,
                tokens: 0,
            });
            self.share = Share::default();
            self.large = false;
        }
        if self.large {
            return self.write(i, &ids, false);
        }
        self.waiting_tokens += ids.len() as u64;
        self.waiting.push((i, ids));
        if self.waiting_tokens >= HELD_SHARE * HELD_PIECE {
            self.large = true;
            self.write_waiting(false)?;
        }
        Ok(())
    }

    /// Writes what is left of the last source.
    fn end_source(&mut self) -> Result<()> {
        self.pooled += usize::from(self.waiting_tokens > 0);
        self.write_waiting(true)
    }

    fn write_waiting(&mut self, small: bool) -> Result<()> {
        self.waiting_tokens = 0;
        for (i, ids) in std::mem::take(&mut self.waiting) {
            self.write(i, &ids, small)?;
        }
        Ok(())
    }

    /// Writes a document, less what is held back of it: its source's due, or
    /// what all the `small` ones together are due.
    fn write(&mut self, i: usize, ids: &[u32], small: bool) -> Result<()> {
        let share = if small {
            &mut self.small
        } else {
            &mut self.share
        };
        let kept = ids.len() - share.take(ids.len() as u64, self.related[i]) as usize;
        let before = self.train.tokens;
        if kept > 0 || ids.is_empty() {
            self.train.document(&ids[..kept], self.eos)?;
        }
        if kept < ids.len() {
            let group = self.documents[i].group as usize;
            self.held[group].document(&ids[kept..], self.eos)?;
        }
        if let Some(part) = self.parts.last_mut() {
            part.tokens += self.train.tokens - before;
        }
        Ok(())
    }
}

/// The order documents are packed in: shuffled, and then by source and kind.
fn order(documents: &[Document]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..documents.len()).collect();
    let mut rng = Rng::new(ORDER_SEED);
    for i in (1..documents.len()).rev() {
        order.swap(i, (rng.next_u64() % (i as u64 + 1)) as usize);
    }
    order.sort_by_key(|&i| (&documents[i].source, documents[i].group as usize));
    order
}

/// `order` in runs to read at once.
fn chunks<'a>(documents: &[Document], order: &'a [usize]) -> Vec<&'a [usize]> {
    let mut out = Vec::new();
    let (mut from, mut bytes) = (0, 0);
    for (at, &i) in order.iter().enumerate() {
        let size = std::fs::metadata(&documents[i].path).map_or(0, |m| m.len());
        if at > from && (at - from == CHUNK || bytes + size > CHUNK_BYTES) {
            out.push(&order[from..at]);
            (from, bytes) = (at, 0);
        }
        bytes += size;
    }
    if from < order.len() {
        out.push(&order[from..]);
    }
    out
}

/// Which documents are packed.
struct Chosen {
    /// In packing order.
    kept: Vec<usize>,
    /// For every document, whether another that is kept has much of it too.
    related: Vec<bool>,
    /// What was left out as nearly the same as another: how alike, which, and
    /// the one kept.
    near: Vec<(f64, usize, usize)>,
}

/// Leaves out the documents whose text another has, or that are at least
/// `near` like another; the first in packing order is the one kept.
fn choose(
    documents: &[Document],
    near: f64,
    report: &mut PackReport,
    progress: &dyn Fn(String),
) -> Chosen {
    let order = order(documents);
    let mut chosen = Chosen {
        kept: Vec::new(),
        related: vec![false; documents.len()],
        near: Vec::new(),
    };
    // Half of a SHA-256: no two texts of a corpus share it by chance.
    let mut seen: FxHashSet<[u8; 16]> = FxHashSet::default();
    let mut index = similar::Index::new();
    let mut done = 0;
    // The document last compared with, which is often the next one's too.
    let mut last: Option<(usize, Vec<u64>)> = None;
    for chunk in chunks(documents, &order) {
        let read: Vec<_> = chunk
            .par_iter()
            .map(|&i| {
                let text = corpus::read_document(&documents[i].path)?;
                let digest = Sha256::digest(text.as_bytes());
                let digest: [u8; 16] = std::array::from_fn(|i| digest[i]);
                let shingles = similar::shingles(&text);
                let signature = similar::signature(&shingles);
                Some((digest, text.len() as u64, shingles, signature))
            })
            .collect();
        for (&i, entry) in chunk.iter().zip(read) {
            let Some((digest, bytes, shingles, signature)) = entry else {
                report.unreadable += 1;
                continue;
            };
            if !seen.insert(digest) {
                report.duplicates += 1;
                continue;
            }
            if let Some(signature) = signature {
                let others = index.candidates(&signature, RELATED);
                let close = others
                    .iter()
                    .filter(|(looks, _)| *looks >= near - similar::SLACK);
                let mut copy = None;
                for &(_, other) in close.take(COMPARED) {
                    if last.as_ref().is_none_or(|(at, _)| *at != other) {
                        let Some(text) = corpus::read_document(&documents[other].path) else {
                            continue;
                        };
                        last = Some((other, similar::shingles(&text)));
                    }
                    let alike = last
                        .as_ref()
                        .map_or(0.0, |(_, theirs)| similar::likeness(&shingles, theirs));
                    if alike >= near {
                        copy = Some((alike, other));
                        break;
                    }
                }
                if let Some((alike, other)) = copy {
                    report.near_duplicates += 1;
                    report.near_bytes += bytes;
                    chosen.near.push((alike, i, other));
                    continue;
                }
                for &(_, other) in &others {
                    chosen.related[i] = true;
                    chosen.related[other] = true;
                }
                index.insert(i, signature);
            }
            report.documents += 1;
            report.bytes += bytes;
            chosen.kept.push(i);
        }
        done += chunk.len();
        progress(format!(
            "comparing {done}/{} files, {} copies",
            documents.len(),
            report.duplicates + report.near_duplicates
        ));
    }
    chosen
}

/// How often each part is drawn: by its tokens, its repository's `weight`, and
/// the share `mixture` gives its kind. With it come lines that say what that
/// does, none where every token is drawn alike.
pub fn mix(parts: &[Part], manifest: &Manifest, corpus_dir: &Path) -> Result<(Mix, Vec<String>)> {
    let weights: FxHashMap<String, f64> = manifest
        .repositories
        .iter()
        .map(|r| {
            (
                source_name(&corpus::home(r, corpus_dir), corpus_dir),
                r.weight,
            )
        })
        .collect();
    let weight = |part: &Part| match part.group {
        Group::Prose => 1.0,
        _ => weights.get(&part.source).copied().unwrap_or(1.0),
    };
    let rates = rates(parts, &weight, manifest.mixture.as_ref())?;
    let mut at = 0;
    let mix = Mix::new(parts.iter().zip(&rates).map(|(part, &rate)| {
        let range = at..at + part.tokens as usize;
        at = range.end;
        (range, rate)
    }));
    if mix.tokens() == 0 {
        bail!("the manifest's \"mixture\" leaves nothing to train on");
    }
    let mut lines = Vec::new();
    if rates.iter().any(|&r| r != rates[0]) {
        let drawn = |of: &dyn Fn(&Part) -> bool| {
            let of = parts.iter().zip(&rates).filter(|(p, _)| of(p));
            of.fold((0.0, 0.0), |(tokens, drawn), (p, rate)| {
                let n = p.tokens as f64;
                (tokens + n, drawn + n * rate)
            })
        };
        let all = drawn(&|_| true).1;
        let mut line = |name: &str, (tokens, drawn): (f64, f64)| {
            if tokens > 0.0 {
                let share = drawn / all;
                lines.push(format!(
                    "{name}: {:.1}% of the training, each token {:.2} times an epoch",
                    share * 100.0,
                    share * mix.tokens() as f64 / tokens
                ));
            }
        };
        for group in Group::ALL {
            line(group.name(), drawn(&|p| p.group == group));
        }
        for repo in manifest.repositories.iter().filter(|r| r.weight != 1.0) {
            let name = source_name(&corpus::home(repo, corpus_dir), corpus_dir);
            line(
                &format!("{name}, weight {}", repo.weight),
                drawn(&|p| p.source == name && p.group != Group::Prose),
            );
        }
    }
    Ok((mix, lines))
}

/// How often a token of each part is drawn, relative to the others'.
fn rates(
    parts: &[Part],
    weight: &dyn Fn(&Part) -> f64,
    mixture: Option<&Mixture>,
) -> Result<Vec<f64>> {
    let Some(mixture) = mixture else {
        return Ok(parts.iter().map(weight).collect());
    };
    let mut scale = [0.0; Group::ALL.len()];
    for group in Group::ALL {
        let held: f64 = parts
            .iter()
            .filter(|p| p.group == group)
            .map(|p| p.tokens as f64 * weight(p))
            .sum();
        if held == 0.0 {
            continue;
        }
        let Some(share) = mixture.share(group) else {
            bail!(
                "the corpus has {} and the manifest's \"mixture\" does not say how much of it \
                 to train on; 0 leaves it out",
                group.name()
            );
        };
        scale[group as usize] = share / held;
    }
    Ok(parts
        .iter()
        .map(|p| weight(p) * scale[p.group as usize])
        .collect())
}

/// A stream being written under a temporary name. Its header is written last,
/// so one that was not finished has none.
struct Stream {
    path: PathBuf,
    out: BufWriter<File>,
    width: usize,
    tokens: u64,
}

impl Stream {
    fn create(path: PathBuf, width: usize) -> Result<Self> {
        let file = File::create(&path).with_context(|| format!("creating {}", path.display()))?;
        let mut out = BufWriter::with_capacity(1 << 20, file);
        out.write_all(&[0; Header::BYTES])?;
        Ok(Stream {
            path,
            out,
            width,
            tokens: 0,
        })
    }

    fn id(&mut self, id: u32) -> Result<()> {
        if self.width == 2 {
            let id = u16::try_from(id).context("a token id does not fit two bytes")?;
            self.out.write_all(&id.to_le_bytes())?;
        } else {
            self.out.write_all(&id.to_le_bytes())?;
        }
        self.tokens += 1;
        Ok(())
    }

    /// Writes a document, or a part of one, and the token that ends it.
    fn document(&mut self, ids: &[u32], eos: u32) -> Result<()> {
        for &id in ids {
            self.id(id)?;
        }
        self.id(eos)
    }

    /// Adds the ids of `other`, a stream of the same width, and removes it.
    fn append(&mut self, other: Stream) -> Result<()> {
        debug_assert_eq!(self.width, other.width);
        let tokens = other.tokens;
        let path = other.finish()?;
        let mut file = File::open(&path)?;
        file.seek(SeekFrom::Start(Header::BYTES as u64))?;
        std::io::copy(&mut file, &mut self.out)
            .with_context(|| format!("writing {}", self.path.display()))?;
        self.tokens += tokens;
        std::fs::remove_file(&path)?;
        Ok(())
    }

    fn finish(mut self) -> Result<PathBuf> {
        let header = Header {
            width: self.width,
            tokens: self.tokens,
        };
        self.out.seek(SeekFrom::Start(0))?;
        self.out.write_all(&header.encode())?;
        self.out.flush()?;
        Ok(self.path)
    }
}

/// Encodes every document but the copies into `out`'s streams, returning what
/// went in. Those at least `near` like another count as copies. The `chats`,
/// if there are any, come after them.
///
/// Each stream is written to a temporary file and renamed into place at the
/// end, and what they hold is written last of all. Packed streams are reused
/// by later runs on the strength of that, so an interrupted pack is packed
/// again rather than picked up as a complete corpus and quietly trained on a
/// fraction of it.
pub fn pack(
    documents: &[Document],
    encoder: &dyn Encode,
    out: &Streams,
    near: f64,
    chats: Option<&Chats<'_>>,
    progress: &dyn Fn(String),
) -> Result<PackReport> {
    if out.contents.exists() {
        std::fs::remove_file(&out.contents)
            .with_context(|| format!("removing {}", out.contents.display()))?;
    }
    // A conversation's ids carry a mark two bytes have no room for.
    let width = if chats.is_some() {
        4
    } else {
        encoder.id_width()
    };
    let train = Stream::create(out.tokens.with_extension("tmp"), width)?;
    let mut held = Vec::new();
    for group in Group::ALL {
        let path = out
            .validation
            .with_extension(format!("{}.tmp", group.name()));
        held.push(Stream::create(path, width)?);
    }
    let mut report = PackReport::default();
    let chosen = choose(documents, near, &mut report, progress);
    let mut packing = Packing {
        documents,
        related: &chosen.related,
        eos: encoder.eos(),
        train,
        held,
        parts: Vec::new(),
        share: Share::default(),
        large: false,
        waiting: Vec::new(),
        waiting_tokens: 0,
        small: Share::default(),
        pooled: 0,
    };

    let mut done = 0;
    for chunk in chunks(documents, &chosen.kept) {
        let encoded: Vec<Option<Vec<u32>>> = chunk
            .par_iter()
            .map(|&i| Some(encoder.encode(&corpus::read_document(&documents[i].path)?)))
            .collect();

        for (&i, entry) in chunk.iter().zip(encoded) {
            let path = &documents[i].path;
            let ids = entry.with_context(|| format!("{} cannot be read", path.display()))?;
            packing.add(i, ids)?;
        }
        report.tokens = packing.train.tokens;
        done += chunk.len();
        progress(format!(
            "packing {done}/{} files, {} tokens",
            chosen.kept.len(),
            report.tokens
        ));
    }

    packing.end_source()?;
    let Packing {
        mut train,
        mut held,
        mut parts,
        pooled,
        ..
    } = packing;
    report.pooled = pooled;
    if let Some(chats) = chats {
        let held = &mut held[Group::Chat as usize];
        report.chat = Some(write_conversations(chats, &mut train, held, &mut parts)?);
    }
    report.tokens = train.tokens;

    report.held = Group::ALL
        .into_iter()
        .zip(&held)
        .filter(|(_, stream)| stream.tokens > 0)
        .map(|(group, stream)| (group, stream.tokens))
        .collect();
    // The groups' streams, one after another.
    let mut all = Stream::create(out.validation.with_extension("tmp"), width)?;
    for stream in held {
        all.append(stream)?;
    }
    let joined = all.finish()?;
    let contents = Contents {
        format: FORMAT,
        near_duplicates: near,
        tokens: train.tokens,
        parts,
        validation: report.held.clone(),
        tokenizer: out.tokenizer.clone(),
    };
    let trained = train.finish()?;
    let mut copies = String::from("alike\tleft out\tkept\n");
    for &(alike, left, kept) in &chosen.near {
        let [left, kept] = [left, kept].map(|i| documents[i].path.display());
        copies += &format!("{alike:.3}\t{left}\t{kept}\n");
    }
    std::fs::write(&out.copies, copies)
        .with_context(|| format!("writing {}", out.copies.display()))?;
    let described = out.contents.with_extension("tmp.json");
    std::fs::write(&described, serde_json::to_string_pretty(&contents)?)
        .with_context(|| format!("writing {}", described.display()))?;
    for (from, to) in [
        (&trained, &out.tokens),
        (&joined, &out.validation),
        (&described, &out.contents),
    ] {
        std::fs::rename(from, to)
            .with_context(|| format!("renaming {} into place", from.display()))?;
    }
    Ok(report)
}

/// What packing conversations did.
#[derive(Debug, Default, Clone)]
pub struct ChatReport {
    pub conversations: usize,
    /// Lines left out, and why the first was.
    pub refused: usize,
    pub first_refusal: Option<String>,
    pub tokens: u64,
    /// Tokens learned, of those trained on.
    pub learned: u64,
    pub held: u64,
}

/// Splits a JSONL line into text, and whether each piece is learned.
pub type Pieces<'a> = dyn Fn(&str) -> Result<Vec<(String, bool)>> + Sync + 'a;

/// Every twentieth conversation is held back for validation.
const HELD_EVERY: usize = 20;

/// Conversations to pack: JSONL files, how a line of them is split, and how
/// its text is read. The ids of what is not learned are marked
/// [`crate::train::UNTRAINED`]. Each conversation ends with the end of text,
/// unlearned.
pub struct Chats<'a> {
    pub files: &'a [PathBuf],
    pub pieces: &'a Pieces<'a>,
    pub encode: &'a (dyn Fn(&str) -> Vec<u32> + Sync),
    pub eos: u32,
}

/// Adds `chats` to the streams, a part for each file.
fn write_conversations(
    chats: &Chats<'_>,
    train: &mut Stream,
    held: &mut Stream,
    parts: &mut Vec<Part>,
) -> Result<ChatReport> {
    use crate::train::UNTRAINED;
    let mut report = ChatReport::default();
    let first = (train.tokens, held.tokens);
    let mut index = 0usize;
    for file in chats.files {
        let text =
            std::fs::read_to_string(file).with_context(|| format!("reading {}", file.display()))?;
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        let encoded: Vec<Result<Vec<u32>>> = lines
            .par_iter()
            .map(|line| {
                let mut ids = Vec::new();
                for (text, learned) in (chats.pieces)(line)? {
                    let mark = if learned { 0 } else { UNTRAINED };
                    ids.extend((chats.encode)(&text).into_iter().map(|id| id | mark));
                }
                ids.push(chats.eos | UNTRAINED);
                Ok(ids)
            })
            .collect();
        let before = train.tokens;
        for (n, ids) in encoded.into_iter().enumerate() {
            let ids = match ids {
                Ok(ids) => ids,
                Err(e) => {
                    report.refused += 1;
                    report
                        .first_refusal
                        .get_or_insert_with(|| format!("{} line {}: {e:#}", file.display(), n + 1));
                    continue;
                }
            };
            report.conversations += 1;
            index += 1;
            let stream = if index.is_multiple_of(HELD_EVERY) {
                &mut *held
            } else {
                report.learned += ids.iter().filter(|&&id| id & UNTRAINED == 0).count() as u64;
                &mut *train
            };
            for id in ids {
                stream.id(id)?;
            }
        }
        parts.push(Part {
            source: file.display().to_string(),
            group: Group::Chat,
            tokens: train.tokens - before,
        });
    }
    ensure!(
        report.conversations > 0,
        "no conversation could be read{}",
        match &report.first_refusal {
            Some(why) => format!(": {why}"),
            None => String::new(),
        }
    );
    report.tokens = train.tokens - first.0;
    report.held = held.tokens - first.1;
    Ok(report)
}

/// Packs `chats` alone into `out`'s streams.
pub fn pack_conversations(chats: &Chats<'_>, out: &Streams) -> Result<ChatReport> {
    if out.contents.exists() {
        std::fs::remove_file(&out.contents)
            .with_context(|| format!("removing {}", out.contents.display()))?;
    }
    let mut train = Stream::create(out.tokens.with_extension("tmp"), 4)?;
    let mut held = Stream::create(out.validation.with_extension("tmp"), 4)?;
    let mut parts = Vec::new();
    let report = write_conversations(chats, &mut train, &mut held, &mut parts)?;
    let contents = Contents {
        format: FORMAT,
        near_duplicates: 1.0,
        tokens: train.tokens,
        parts,
        validation: if held.tokens > 0 {
            vec![(Group::Chat, held.tokens)]
        } else {
            Vec::new()
        },
        tokenizer: out.tokenizer.clone(),
    };
    let trained = train.finish()?;
    let joined = held.finish()?;
    let described = out.contents.with_extension("tmp.json");
    std::fs::write(&described, serde_json::to_string_pretty(&contents)?)
        .with_context(|| format!("writing {}", described.display()))?;
    for (from, to) in [
        (&trained, &out.tokens),
        (&joined, &out.validation),
        (&described, &out.contents),
    ] {
        std::fs::rename(from, to)
            .with_context(|| format!("renaming {} into place", from.display()))?;
    }
    Ok(report)
}

/// Reads up to `max_bytes` of corpus text for tokenizer training, spread
/// evenly across the file list rather than taken from the front — the front
/// of a sorted list is one repository, and a vocabulary trained on one
/// repository is a vocabulary for one repository.
pub fn sample(files: &[PathBuf], max_bytes: u64) -> Vec<String> {
    if files.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut taken = 0u64;
    // A stride that visits the whole list, coprime-ish with its length so
    // consecutive picks are not from the same directory.
    let stride = (files.len() / 997).max(1);
    let order: Vec<&PathBuf> = (0..stride)
        .flat_map(|start| files.iter().skip(start).step_by(stride))
        .collect();
    // A few files a thread at a time, so little is read past the limit; what
    // is taken is decided in order.
    for files in order.chunks(rayon::current_num_threads() * 4) {
        let texts: Vec<Option<String>> = files
            .par_iter()
            .map(|path| corpus::read_document(path))
            .collect();
        for text in texts.into_iter().flatten() {
            if taken >= max_bytes {
                return out;
            }
            taken += text.len() as u64;
            out.push(text);
        }
    }
    out
}

/// A packed token stream, memory-mapped.
pub struct Tokens {
    map: memmap2::Mmap,
    header: Header,
}

impl Tokens {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // Safety: the packed file is written once by this tool and only
        // read afterwards; nothing truncates it while training runs.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        let header = Header::decode(&map).with_context(|| format!("reading {}", path.display()))?;
        Ok(Tokens { map, header })
    }

    pub fn len(&self) -> usize {
        self.header.tokens as usize
    }

    /// The `count` ids starting at `offset` of the ring `ranges` make: each
    /// follows the one before it, and the first the last.
    pub fn window_in(&self, ranges: &[Range<usize>], offset: usize, count: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(count);
        let mut skip = offset;
        for range in ranges.iter().filter(|r| !r.is_empty()).cycle() {
            if out.len() == count {
                break;
            }
            if skip >= range.len() {
                skip -= range.len();
                continue;
            }
            let at = range.start + skip;
            let run = (count - out.len()).min(range.end - at);
            out.extend(self.window(at, run));
            skip = 0;
        }
        out
    }

    /// The `count` ids starting at `offset`.
    pub fn window(&self, offset: usize, count: usize) -> Vec<u32> {
        let width = self.header.width;
        let bytes = &self.map[Header::BYTES..][offset * width..(offset + count) * width];
        if width == 2 {
            let ids = bytes.as_chunks::<2>().0;
            ids.iter().map(|b| u16::from_le_bytes(*b) as u32).collect()
        } else {
            let ids = bytes.as_chunks::<4>().0;
            ids.iter().map(|b| u32::from_le_bytes(*b)).collect()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab;

    /// Conversations come out with what is read marked, what is learned not,
    /// and one in twenty held back.
    #[test]
    fn conversations_are_packed_with_what_is_learned() {
        use crate::train::UNTRAINED;
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("chat.jsonl");
        let lines: Vec<String> = (0..40).map(|i| format!("p{i}|a{i}")).collect();
        std::fs::write(&file, lines.join("\n") + "\n\nbad\n").unwrap();
        let pieces = |line: &str| -> Result<Vec<(String, bool)>> {
            let (p, a) = line.split_once('|').context("no reply")?;
            Ok(vec![(p.to_string(), false), (a.to_string(), true)])
        };
        // A token a character: its code.
        let encode = |text: &str| text.chars().map(|c| c as u32).collect::<Vec<u32>>();
        let out = Streams::of(dir.path());
        let chats = Chats {
            files: &[file],
            pieces: &pieces,
            encode: &encode,
            eos: 7,
        };
        let report = pack_conversations(&chats, &out).unwrap();
        assert_eq!((report.conversations, report.refused), (40, 1));
        assert!(report.first_refusal.unwrap().contains("line 41"));
        let (tokens, parts, validation) = out.open().unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(validation.groups[0].0, Group::Chat);
        let ids = tokens.window(0, tokens.len());
        let held = validation.tokens.unwrap();
        let held = held.window(0, held.len());
        let text = |ids: &[u32], learned: bool| -> String {
            ids.iter()
                .filter(|&&id| (id & UNTRAINED == 0) == learned && id & !UNTRAINED != 7)
                .map(|&id| char::from_u32(id & !UNTRAINED).unwrap())
                .collect()
        };
        assert!(text(&ids, true).starts_with("a0a1a2"));
        assert!(text(&ids, false).starts_with("p0p1p2"));
        assert!(!text(&ids, true).contains("a19"));
        assert_eq!(text(&held, true), "a19a39");
        assert_eq!(report.learned, text(&ids, true).len() as u64);
        // The end of every conversation is read, not learned.
        assert_eq!(ids.iter().filter(|&&id| id == 7 | UNTRAINED).count(), 38);
    }

    const NEAR: f64 = 0.8;

    fn one_source(paths: Vec<PathBuf>) -> Vec<Document> {
        paths
            .into_iter()
            .map(|path| Document {
                path,
                source: "a".into(),
                group: Group::Code,
            })
            .collect()
    }

    fn vocabulary(text: &str) -> vocab::Vocab {
        vocab::train(&[text.to_string()], 300, &|_, _| {}).unwrap()
    }

    /// An interrupted pack must not leave something a later run mistakes
    /// for a finished corpus.
    #[test]
    fn packing_lands_atomically() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn main() {}").unwrap();
        let files = one_source(vec![dir.path().join("a.rs")]);
        let vocab = vocabulary("fn main() {}");
        let encoder = vocab.encoder().unwrap();
        let out = Streams::of(dir.path());

        for _ in 0..2 {
            assert!(
                pack(&files, &encoder, &out, NEAR, None, &|_| {
                    // Mid-pack, nothing says the streams can be read: not at the
                    // first pack, nor while an earlier one's are replaced.
                    assert!(out.stale(NEAR).is_some(), "a partial pack could be read");
                })
                .is_ok()
            );
            assert_eq!(out.stale(NEAR), None);
        }
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .filter(|n| n.contains("tmp"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    /// Streams of another format, or cut short, are packed again.
    #[test]
    fn streams_that_cannot_be_trusted_are_stale() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn main() {}").unwrap();
        let files = one_source(vec![dir.path().join("a.rs")]);
        let vocab = vocabulary("fn main() {}");
        let out = Streams::of(dir.path());
        let fresh = || pack(&files, &vocab.encoder().unwrap(), &out, NEAR, None, &|_| {}).unwrap();

        // A stream with nothing beside it, as another version left it.
        std::fs::write(&out.tokens, [0u8; 64]).unwrap();
        assert!(out.stale(NEAR).unwrap().contains("another version"));
        fresh();
        let text = std::fs::read_to_string(&out.contents).unwrap();
        std::fs::write(
            &out.contents,
            text.replace(&format!("\"format\": {FORMAT}"), "\"format\": 999"),
        )
        .unwrap();
        assert!(out.stale(NEAR).unwrap().contains("another version"));
        fresh();
        let whole = std::fs::read(&out.tokens).unwrap();
        std::fs::write(&out.tokens, &whole[..whole.len() - 1]).unwrap();
        assert!(out.stale(NEAR).unwrap().contains("not complete"));
        std::fs::write(&out.tokens, &whole).unwrap();
        assert_eq!(out.stale(NEAR), None);
        // The ids alone, without the header.
        std::fs::write(&out.tokens, &whole[Header::BYTES..]).unwrap();
        assert!(out.stale(NEAR).is_some() && out.open().is_err());
    }

    /// Both widths give the same windows, id for id, up to the largest id two
    /// bytes hold; an id they do not hold is refused.
    #[test]
    fn both_widths_read_alike() {
        let dir = tempfile::tempdir().unwrap();
        let ids: Vec<u32> = (0..1000).map(|i| (i * 7919) % (1 << 16)).collect();
        let open = |width: usize| {
            let path = dir.path().join(format!("{width}.bin"));
            let mut part = Stream::create(dir.path().join("part"), width).unwrap();
            part.document(&ids[500..], 65_535).unwrap();
            let mut stream = Stream::create(path, width).unwrap();
            stream.document(&ids[..500], 65_535).unwrap();
            stream.append(part).unwrap();
            let path = stream.finish().unwrap();
            let size = std::fs::metadata(&path).unwrap().len() as usize;
            assert_eq!(size, Header::BYTES + 1002 * width);
            Tokens::open(&path).unwrap()
        };
        let (two, four) = (open(2), open(4));
        assert_eq!((two.len(), four.len()), (1002, 1002));
        for (at, count) in [(0, 1002), (499, 3), (1001, 1), (17, 0)] {
            assert_eq!(two.window(at, count), four.window(at, count));
        }
        assert_eq!(two.window(0, 500), ids[..500]);
        assert_eq!(
            two.window_in(&[3..5, 990..1002], 1, 40),
            four.window_in(&[3..5, 990..1002], 1, 40)
        );
        let mut narrow = Stream::create(dir.path().join("narrow"), 2).unwrap();
        assert!(narrow.document(&[65_536], 0).is_err());
    }

    #[test]
    fn packs_deduplicates_and_terminates_each_document() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.rs"), "fn main() {}").unwrap();
        std::fs::write(dir.path().join("b.rs"), "fn main() {}").unwrap();
        std::fs::write(dir.path().join("c.rs"), "let x = 1;").unwrap();

        let files = one_source(vec![
            dir.path().join("a.rs"),
            dir.path().join("b.rs"),
            dir.path().join("c.rs"),
        ]);
        let vocab = vocabulary("fn main() {} let x = 1;");
        let encoder = vocab.encoder().unwrap();

        let out = Streams::of(dir.path());
        let report = pack(&files, &encoder, &out, NEAR, None, &|_| {}).unwrap();
        assert_eq!(report.documents, 2, "the identical file is packed once");
        assert_eq!(report.duplicates, 1);

        let (tokens, _, validation) = out.open().unwrap();
        assert!(validation.tokens.is_none(), "too little to hold any back");
        assert_eq!(tokens.len() as u64, report.tokens);
        let all = tokens.window(0, tokens.len());
        assert_eq!(*all.last().unwrap(), encoder.eos());
        assert_eq!(
            all.iter().filter(|&&t| t == encoder.eos()).count(),
            2,
            "one end-of-document token per document"
        );
        // Around the end of the stream and on from its beginning.
        let around = tokens.window_in(
            std::slice::from_ref(&(0..tokens.len())),
            tokens.len() - 2,
            5,
        );
        assert_eq!(around[..2], all[all.len() - 2..]);
        assert_eq!(around[2..], all[..3]);
    }

    /// Every source gives its share, whatever its size and wherever its name
    /// sorts; what is held back is not trained on; and the same files pack
    /// to the same bytes.
    #[test]
    fn every_source_is_held_back_from_alike() {
        let dir = tempfile::tempdir().unwrap();
        let corpus_dir = dir.path().join("corpus");
        let prose = dir.path().join("wikipedia");
        // Two repositories of many files, and prose in one long one. Every
        // number is written once, so a token stream says what it came from.
        let mut number = 0;
        let mut text = |words: usize, tag: &str| {
            (0..words)
                .map(|_| {
                    number += 1;
                    format!("{tag}{number} ")
                })
                .collect::<String>()
        };
        for (name, files) in [("aaa", 400), ("zzz", 800)] {
            std::fs::create_dir_all(corpus_dir.join(name)).unwrap();
            for i in 0..files {
                let path = corpus_dir.join(name).join(format!("{i}.rs"));
                std::fs::write(path, text(40, &name[..1])).unwrap();
            }
        }
        std::fs::create_dir_all(&prose).unwrap();
        std::fs::write(prose.join("wiki_0.txt"), text(40_000, "w")).unwrap();

        let roots = [
            corpus::Root::repository(corpus_dir.clone(), 1 << 20),
            corpus::Root::generated(prose.clone()),
        ];
        let (files, _) = corpus::scan(&roots, &corpus::Exclude::default());
        assert_eq!(files.len(), 1201);
        let documents = documents(&files, &roots, &corpus_dir, &prose);
        // No merge takes a letter, so each tag stays a token of its own.
        let vocab = vocabulary("0123456789");
        let encoder = vocab.encoder().unwrap();
        let out = Streams::of(dir.path());
        pack(&documents, &encoder, &out, NEAR, None, &|_| {}).unwrap();

        let (tokens, parts, validation) = out.open().unwrap();
        let held = validation.tokens.unwrap();
        let count = |all: &[u32], tag: &str| {
            let id = encoder.encode(tag)[0];
            all.iter().filter(|&&t| t == id).count() as f64
        };
        let trained = tokens.window(0, tokens.len());
        for (group, range) in &validation.groups {
            let part = held.window(range.start, range.len());
            let tags: &[&str] = match group {
                Group::Code => &["a", "z"],
                Group::Prose => &["w"],
                Group::Pdf | Group::Chat => unreachable!(),
            };
            for tag in tags {
                let share = count(&part, tag) / (count(&part, tag) + count(&trained, tag));
                assert!((0.005..0.05).contains(&share), "{tag}: {share}");
            }
        }
        assert_eq!(validation.groups.len(), 2);
        // What a source trained is where its part says, and nowhere else.
        let named: Vec<_> = parts.iter().map(|p| (p.source.clone(), p.group)).collect();
        let prose = prose.display().to_string();
        assert_eq!(
            named,
            [
                (prose, Group::Prose),
                ("aaa".to_string(), Group::Code),
                ("zzz".to_string(), Group::Code)
            ]
        );
        let mut at = 0;
        for (part, tag) in parts.iter().zip(["w", "a", "z"]) {
            let own = tokens.window(at, part.tokens as usize);
            assert_eq!(count(&own, tag), count(&trained, tag));
            at += part.tokens as usize;
        }
        assert_eq!(at, tokens.len());
        // Nothing is lost between the two, and nothing is in both.
        let all = held.window(0, held.len());
        for (tag, words) in [("a", 16_000.0), ("z", 32_000.0), ("w", 40_000.0)] {
            assert_eq!(count(&all, tag) + count(&trained, tag), words);
        }

        let first = (
            std::fs::read(&out.tokens).unwrap(),
            std::fs::read(&out.validation).unwrap(),
        );
        pack(&documents, &encoder, &out, NEAR, None, &|_| {}).unwrap();
        assert!(first.0 == std::fs::read(&out.tokens).unwrap());
        assert!(first.1 == std::fs::read(&out.validation).unwrap());
    }

    /// Sources too small to hold a piece back are held back from as one, a
    /// large one among them as it is alone, and conversations follow the
    /// corpus with their marks.
    #[test]
    fn small_sources_are_held_back_from_together() {
        use crate::train::UNTRAINED;
        let dir = tempfile::tempdir().unwrap();
        let mut number = 0;
        let mut source = |name: &str, files: usize| -> Vec<Document> {
            let home = dir.path().join(name);
            std::fs::create_dir_all(&home).unwrap();
            (0..files)
                .map(|i| {
                    let path = home.join(format!("{i}.rs"));
                    let text: String = (0..40)
                        .map(|_| {
                            number += 1;
                            format!("{number} ")
                        })
                        .collect();
                    std::fs::write(&path, text).unwrap();
                    Document {
                        path,
                        source: name.into(),
                        group: Group::Code,
                    }
                })
                .collect()
        };
        let large = source("m-large", 800);
        let small: Vec<Document> = (0..12)
            .flat_map(|i| source(&format!("{}-small{i}", if i < 6 { "a" } else { "z" }), 60))
            .collect();
        let vocab = vocabulary("0123456789");
        let encoder = vocab.encoder().unwrap();
        let packed = |name: &str, documents: &[Document], chats: Option<&Chats<'_>>| {
            let work = dir.path().join(name);
            std::fs::create_dir_all(&work).unwrap();
            let out = Streams::of(&work);
            let report = pack(documents, &encoder, &out, 1.0, chats, &|_| {}).unwrap();
            let (tokens, parts, validation) = out.open().unwrap();
            let held = validation.tokens.unwrap();
            let held = held.window(0, held.len());
            (report, tokens, parts, validation.groups, held)
        };

        // No one of them has enough, and together they give their share.
        let (report, tokens, parts, _, held) = packed("small", &small, None);
        assert_eq!((report.pooled, parts.len()), (12, 12));
        let share = held.len() as f64 / (held.len() + tokens.len()) as f64;
        assert!((0.005..0.05).contains(&share), "{share}");
        let of = |parts: &[Part], source: &str| -> (usize, usize) {
            let at = parts.iter().position(|p| p.source == source).unwrap();
            let from: u64 = parts[..at].iter().map(|p| p.tokens).sum();
            (from as usize, parts[at].tokens as usize)
        };

        let (report, ..) = packed("large", &large, None);
        assert_eq!(report.pooled, 0);
        let all: Vec<Document> = large.iter().chain(&small).cloned().collect();
        let chat = dir.path().join("chat.jsonl");
        std::fs::write(&chat, (0..40).map(|i| format!("{i}\n")).collect::<String>()).unwrap();
        let chats = Chats {
            files: &[chat],
            pieces: &|line| Ok(vec![("12".into(), false), (line.to_string(), true)]),
            encode: &|text| encoder.encode(text),
            eos: encoder.eos(),
        };
        let (report, tokens, parts, groups, held) = packed("all", &all, Some(&chats));
        assert_eq!((report.pooled, parts.len()), (12, 14));
        // The large one gives its own share, whatever the others do.
        let words = 800 * 40;
        let (from, n) = of(&parts, "m-large");
        let space = encoder.encode(" ")[0];
        let kept = tokens.window(from, n);
        let kept = kept.iter().filter(|&&id| id == space).count();
        let share = 1.0 - kept as f64 / words as f64;
        assert!((0.005..0.02).contains(&share), "{share}");
        // The conversations come last, marked, and nothing else is.
        let chat = parts.last().unwrap();
        assert_eq!(chat.group, Group::Chat);
        let ids = tokens.window(0, tokens.len());
        let (corpus, chat) = ids.split_at(ids.len() - chat.tokens as usize);
        assert!(corpus.iter().all(|id| id & UNTRAINED == 0));
        assert_eq!(report.chat.as_ref().unwrap().conversations, 40);
        assert_eq!(
            chat.iter()
                .filter(|&&id| id == encoder.eos() | UNTRAINED)
                .count(),
            38
        );
        let kinds: Vec<Group> = groups.iter().map(|(g, _)| *g).collect();
        assert_eq!(kinds, [Group::Code, Group::Chat]);
        assert!(
            held[groups[0].1.clone()]
                .iter()
                .all(|id| id & UNTRAINED == 0)
        );
        assert!(
            held[groups[1].1.clone()]
                .iter()
                .any(|id| id & UNTRAINED != 0)
        );

        // Four sequences in five are conversations, however few there are.
        let manifest = Manifest::parse(
            r#"{"init": "m.gguf", "conversations": ["c"],
                "repositories": [{"url": "u", "license": "MIT"}],
                "mixture": {"code": 0.2, "conversations": 0.8}}"#,
        )
        .unwrap();
        let (_, lines) = mix(&parts, &manifest, dir.path()).unwrap();
        assert!(lines[0].starts_with("code: 20.0%"), "{lines:?}");
        assert!(lines[1].starts_with("conversations: 80.0%"), "{lines:?}");
    }

    /// A file that differs in its version alone is left out, and the run can
    /// say which; asked for both, it keeps both and holds neither back.
    #[test]
    fn near_copies_are_left_out_or_never_held_back() {
        let dir = tempfile::tempdir().unwrap();
        let body = |i: usize| -> String { (0..300).map(|n| format!("w{i}x{n} ")).collect() };
        let mut paths = Vec::new();
        for i in 0..300 {
            let path = dir.path().join(format!("{i}.rs"));
            std::fs::write(&path, body(i)).unwrap();
            paths.push(path);
        }
        // All but one in three have a second version.
        for i in (0..300).filter(|i| i % 3 != 0) {
            let path = dir.path().join(format!("{i}-again.rs"));
            std::fs::write(&path, format!("version 2\n{}", body(i))).unwrap();
            paths.push(path);
        }
        let files = one_source(paths);
        let vocab = vocabulary("0123456789");
        let encoder = vocab.encoder().unwrap();
        let out = Streams::of(dir.path());
        let copies = || std::fs::read_to_string(&out.copies).unwrap();

        let report = pack(&files, &encoder, &out, NEAR, None, &|_| {}).unwrap();
        assert_eq!((report.documents, report.near_duplicates), (300, 200));
        assert_eq!(copies().lines().count(), 201);
        assert!(out.open().unwrap().2.tokens.is_some());
        assert_eq!(out.stale(NEAR), None);
        assert!(out.stale(1.0).unwrap().contains("near_duplicates"));

        let report = pack(&files, &encoder, &out, 1.0, None, &|_| {}).unwrap();
        assert_eq!((report.documents, report.near_duplicates), (500, 0));
        let held = out.open().unwrap().2.tokens.unwrap();
        // Each file starts with its own number, between a w and an x.
        let (w, x) = (encoder.encode("w")[0], encoder.encode("x")[0]);
        let ids = held.window(0, held.len());
        let mut numbers = 0;
        for text in ids.split(|&t| t == encoder.eos()).filter(|t| !t.is_empty()) {
            let start = text.iter().position(|&t| t == w).unwrap() + 1;
            let end = start + text[start..].iter().position(|&t| t == x).unwrap();
            let found = (0..300).find(|i| encoder.encode(&i.to_string()) == text[start..end]);
            assert_eq!(found.unwrap() % 3, 0, "a file with a copy is held back");
            numbers += 1;
        }
        assert!(numbers > 0);
    }

    /// A weight multiplies how often a repository is read, `mixture` sets what
    /// each kind gets in all, and a kind it does not name is an error.
    #[test]
    fn weights_and_shares_say_how_often_a_part_is_drawn() {
        let part = |source: &str, group, tokens| Part {
            source: source.into(),
            group,
            tokens,
        };
        let parts = [
            part("o__a", Group::Code, 1000),
            part("o__b", Group::Code, 1000),
            part("wiki", Group::Prose, 6000),
        ];
        let manifest = |more: &str| {
            let text = format!(
                r#"{{"repositories": [{{"url": "https://h/o/a", "license": "MIT"}},
                {{"url": "https://h/o/b", "license": "MIT", "weight": 3}}]{more}}}"#
            );
            Manifest::parse(&text).unwrap()
        };
        let of = |more: &str| mix(&parts, &manifest(more), Path::new("/work/corpus"));
        let (weighted, lines) = of("").unwrap();
        let wanted = Mix::new([(0..1000, 1.0), (1000..2000, 3.0), (2000..8000, 1.0)]);
        assert_eq!(weighted, wanted);
        assert!(
            lines.iter().any(|l| l.starts_with("o__b, weight 3: 30.0%")),
            "{lines:?}"
        );
        let (shared, lines) = of(r#", "mixture": {"code": 3, "prose": 1}"#).unwrap();
        assert_eq!(shared.tokens(), 8000);
        assert!(lines[0].starts_with("code: 75.0%"), "{lines:?}");
        assert!(lines[1].starts_with("prose: 25.0%"), "{lines:?}");
        let (without, _) = of(r#", "mixture": {"code": 1, "prose": 0}"#).unwrap();
        assert_eq!(without.tokens(), 2000);
        assert!(of(r#", "mixture": {"code": 1}"#).is_err());

        let plain = r#"{"repositories": [{"url": "https://h/o/a", "license": "MIT"}]}"#;
        let plain = Manifest::parse(plain).unwrap();
        let (even, lines) = mix(&parts, &plain, Path::new("/work/corpus")).unwrap();
        assert_eq!(even, Mix::new([(0..8000, 1.0)]));
        assert!(lines.is_empty());
    }
}
