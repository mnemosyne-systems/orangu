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

//! How far one model file is from another, over a text: `--kl`.
//!
//! Both files read the same chunks of the text, and their next-token
//! distributions are compared at every position. The two are read side by side,
//! a chunk at a time, so neither's distributions are kept nor rounded: a file
//! compared with itself differs by exactly nothing. A chunk's result does not
//! depend on the others, so the chunks divide over a channel's nodes.

use std::path::Path;

use anyhow::{Context, Result, bail};
use orangu::engine::loader::LoadedModel;
use orangu::gguf::{GgufFile, GgufValue};
use rayon::prelude::*;

use crate::interval::Interval;
use crate::jobs::{self, Bytes, ModelRef, Reader, Tally};
use crate::kl::{self, CHUNK, Measured};
use crate::node::Claimed;
use crate::place::{self, Opened, Place};

/// The chance that the interval printed lies wholly below the true KL, and
/// that it lies wholly above it: 95% between the two.
const ERROR: f64 = 0.025;

/// What chunks of a text say of a candidate beside its source.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Compared {
    pub measured: Measured,
    pub source: Tally,
    pub candidate: Tally,
}

impl Compared {
    fn add(&mut self, other: Compared) {
        self.measured.kl.extend(other.measured.kl);
        self.measured.agreed.extend(other.measured.agreed);
        self.source.add(other.source);
        self.candidate.add(other.candidate);
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut w = Bytes::default();
        w.u64(self.measured.kl.len() as u64);
        for (&kl, &agreed) in self.measured.kl.iter().zip(&self.measured.agreed) {
            w.f64(kl);
            w.raw(&[agreed as u8]);
        }
        self.source.write(&mut w);
        self.candidate.write(&mut w);
        w.0
    }

    fn decode(data: &[u8]) -> Result<Self> {
        let mut r = Reader::new(data);
        let mut out = Compared::default();
        for _ in 0..r.len(9)? {
            out.measured.kl.push(r.f64()?);
            out.measured.agreed.push(r.fixed::<1>()? != [0]);
        }
        out.source = Tally::read(&mut r)?;
        out.candidate = Tally::read(&mut r)?;
        Ok(out)
    }
}

/// Two models loaded to be compared, on the host.
pub struct Pair {
    source: Opened,
    candidate: Opened,
}

impl Pair {
    pub fn open(source: &Path, candidate: &Path, place: &Place) -> Result<Self> {
        let mut left = place.clone();
        let mut open = |what: &str, path: &Path| -> Result<Opened> {
            let loaded =
                LoadedModel::open(path).with_context(|| format!("loading {}", path.display()))?;
            let opened = left.open(&loaded)?;
            eprintln!("kl: the {what} on {}", opened.on);
            Ok(opened)
        };
        // The candidate first: when the card has room for one of them, the two
        // are read at the same time, each on its own device.
        let candidate = open("candidate", candidate)?;
        Ok(Self {
            source: open("source", source)?,
            candidate,
        })
    }

    /// Both models' readings of `chunk`. Every position counts towards the
    /// KL; the perplexities score the tokens after position `first`, as
    /// `--perplexity` does.
    pub fn compare(&self, chunk: &[u32], first: usize) -> Result<Compared> {
        let source = self.source.start(chunk);
        let candidate = self.candidate.rows(chunk);
        let (source, candidate) = (place::finish(source)?, candidate?);
        if source.len() != candidate.len() {
            bail!("the models read different numbers of tokens");
        }
        let positions: Vec<Position> = source
            .par_iter()
            .zip(&candidate)
            .enumerate()
            .map(|(i, (p, q))| {
                let next = chunk.get(i + 1).filter(|_| i >= first);
                Position::of(p, q, next.map(|&t| t as usize))
                    .with_context(|| format!("at token {i}"))
            })
            .collect::<Result<_>>()?;
        let mut out = Compared::default();
        for p in positions {
            out.measured.kl.push(p.kl);
            out.measured.agreed.push(p.agreed);
            if let Some((source, candidate)) = p.nll {
                out.source.score(source);
                out.candidate.score(candidate);
            }
        }
        Ok(out)
    }
}

/// One position of a comparison.
struct Position {
    kl: f64,
    agreed: bool,
    /// Either model's negative log-probability of the token that follows.
    nll: Option<(f64, f64)>,
}

impl Position {
    fn of(p: &[f32], q: &[f32], next: Option<usize>) -> Result<Self> {
        if p.len() != q.len() {
            bail!(
                "the source scores {} tokens and the candidate {}",
                p.len(),
                q.len()
            );
        }
        let (log_p, log_q) = (kl::log_sum(p), kl::log_sum(q));
        let kl = kl::divergence(
            p.iter().map(|&v| v as f64 - log_p),
            q.iter().map(|&v| v as f64 - log_q),
        );
        // Weights that overflow show up here, and must not read as no
        // difference.
        if !kl.is_finite() {
            bail!("the KL is not a number: one of the models' predictions is not finite");
        }
        Ok(Position {
            kl,
            agreed: kl::likeliest(p) == kl::likeliest(q),
            nll: next.map(|t| (log_p - p[t] as f64, log_q - q[t] as f64)),
        })
    }
}

/// Refuses two files whose tokens differ: a KL between distributions over
/// different tokens means nothing.
fn same_vocabulary(source: &Path, candidate: &Path) -> Result<()> {
    let tokens = |path: &Path| -> Result<Vec<String>> {
        let file = GgufFile::open(path).with_context(|| format!("reading {}", path.display()))?;
        let found = file
            .metadata
            .into_iter()
            .find(|(k, _)| k == "tokenizer.ggml.tokens");
        match found {
            Some((_, GgufValue::Array(values))) => Ok(values
                .into_iter()
                .map(|v| match v {
                    GgufValue::String(s) => s,
                    other => other.display(1),
                })
                .collect()),
            _ => bail!("{} has no vocabulary", path.display()),
        }
    };
    let (a, b) = (tokens(source)?, tokens(candidate)?);
    if a.len() != b.len() {
        bail!(
            "the vocabularies differ: {} tokens in {} and {} in {}",
            a.len(),
            source.display(),
            b.len(),
            candidate.display()
        );
    }
    if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
        bail!(
            "the vocabularies differ: token {i} is {:?} in {} and {:?} in {}",
            a[i],
            source.display(),
            b[i],
            candidate.display()
        );
    }
    Ok(())
}

/// What `--kl` was asked to compare.
pub struct Request<'a> {
    pub source: &'a Path,
    pub candidate: &'a Path,
    pub text: &'a Path,
    /// The chunks read, from the end of the text; all of it when `None`.
    pub chunks: Option<usize>,
    pub place: &'a Place,
}

impl Request<'_> {
    /// Compares the two, dividing the chunks over the free gguf nodes of the
    /// channel as well as this one.
    pub fn run(&self) -> Result<Compared> {
        same_vocabulary(self.source, self.candidate)?;
        let chunks = kl::Text::open(self.source, self.text, self.chunks.unwrap_or(usize::MAX))?
            .into_chunks();
        jobs::claim_ahead("kl");
        let pair = Pair::open(self.source, self.candidate, self.place)?;
        let links = jobs::claim_for("kl");
        compare(
            &pair,
            (self.source, self.candidate),
            &chunks,
            CHUNK / 2,
            self.place.is_cpu(),
            links,
        )
        .map(|(compared, report)| {
            report.print("kl");
            compared
        })
    }

    /// The `quantize.eval.*` keys that record `compared` in the candidate.
    pub fn metadata(&self, compared: &Compared) -> Vec<(String, GgufValue)> {
        let name = |path: &Path| {
            GgufValue::String(
                path.file_name()
                    .unwrap_or(path.as_os_str())
                    .to_string_lossy()
                    .into_owned(),
            )
        };
        let real = |v: f64| GgufValue::F32(v as f32);
        let m = &compared.measured;
        let mut out = vec![
            ("source", name(self.source)),
            ("text", name(self.text)),
            ("chunks", GgufValue::U32(m.chunks() as u32)),
            ("tokens", GgufValue::U32(m.kl.len() as u32)),
            ("kl", real(m.mean())),
        ];
        let interval = m.interval(ERROR);
        if interval.half.is_finite() {
            out.push(("kl_low", real(interval.low().max(0.0))));
            out.push(("kl_high", real(interval.high())));
        }
        out.extend([
            ("kl_99th_percentile", real(m.percentile_99())),
            ("top1_agreement", real(m.agreement())),
            ("perplexity", real(compared.candidate.perplexity().0)),
            ("perplexity_source", real(compared.source.perplexity().0)),
        ]);
        out.into_iter()
            .map(|(k, v)| (format!("{PREFIX}{k}"), v))
            .collect()
    }

    /// Records `compared` in the candidate's metadata, in place of an earlier
    /// record. Returns whether the file was edited in place.
    pub fn save(&self, compared: &Compared) -> Result<bool> {
        let keys = self.metadata(compared);
        crate::shards::edit_with(self.candidate, |metadata| {
            metadata.retain(|(k, _)| !k.starts_with(PREFIX));
            metadata.extend(keys);
            Ok(())
        })
    }
}

/// What the keys a comparison is recorded under start with.
pub const PREFIX: &str = "quantize.eval.";

/// `pair` compared over `chunks`, here and on `links`.
fn compare(
    pair: &Pair,
    (source, candidate): (&Path, &Path),
    chunks: &[Vec<u32>],
    first: usize,
    cpu: bool,
    mut links: Vec<Claimed>,
) -> Result<(Compared, jobs::Report)> {
    let mut open = Bytes::default();
    open.string("kl");
    ModelRef::of(source)?.encode(&mut open);
    open.u64(CHUNK as u64);
    ModelRef::of(candidate)?.encode(&mut open);
    open.u64(cpu as u64);
    let total = chunks.len();
    let mut out = Compared::default();
    let report = jobs::run(
        total,
        &|i| pair.compare(&chunks[i], first),
        &mut links,
        "kl",
        Some(&open.0),
        &|i| {
            let mut w = Bytes::default();
            w.tokens(&chunks[i]);
            w.u64(first as u64);
            w.0
        },
        &Compared::decode,
        &mut |i, c| {
            out.add(c);
            crate::background::progress_stderr(format_args!(
                "KL {:.4} after {} of {total} chunks",
                out.measured.mean(),
                i + 1
            ));
            Ok(())
        },
    )?;
    eprintln!();
    Ok((out, report))
}

pub fn print(compared: &Compared) {
    let m = &compared.measured;
    let Interval { mean, half } = m.interval(ERROR);
    print!("KL                 {mean:.6}");
    if half.is_finite() {
        println!(
            ", 95% between {:.6} and {:.6}",
            (mean - half).max(0.0),
            mean + half
        );
    } else {
        println!(", from one chunk, so with no interval");
    }
    println!("99th percentile    {:.6}", m.percentile_99());
    println!("top-1 agreement    {:.2}%", m.agreement() * 100.0);
    let (source, candidate) = (
        compared.source.perplexity().0,
        compared.candidate.perplexity().0,
    );
    println!(
        "perplexity         {candidate:.4}, the source's {source:.4} ({:+.2}%)",
        (candidate / source - 1.0) * 100.0
    );
    println!(
        "measured over      {} tokens in {} chunks of {CHUNK}",
        m.kl.len(),
        m.kl.len().div_ceil(CHUNK)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model4;
    use crate::node::{Settings, Worker, claim};

    /// Two models of one shape and different weights, and chunks to read.
    fn models(dir: &Path) -> (std::path::PathBuf, std::path::PathBuf, Vec<Vec<u32>>) {
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        let model = model4::Model::new(model4::tests::tiny(), 5);
        model4::tests::write_f32(&model, &a);
        model4::tests::write_f32(&model4::Model::new(model4::tests::tiny(), 6), &b);
        let vocab = model.cfg.vocab;
        let chunks = (0..24)
            .map(|w| (0..16).map(|i| ((w * 7 + i * 3) % vocab) as u32).collect())
            .collect();
        (a, b, chunks)
    }

    #[test]
    fn a_file_is_exactly_itself_and_not_another() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, chunks) = models(dir.path());
        let same = Pair::open(&a, &a, &Place::cpu())
            .unwrap()
            .compare(&chunks[0], 8)
            .unwrap();
        assert_eq!(same.measured.kl, vec![0.0; 16]);
        assert_eq!(same.measured.agreement(), 1.0);
        assert_eq!(same.source, same.candidate);
        let other = Pair::open(&a, &b, &Place::cpu())
            .unwrap()
            .compare(&chunks[0], 8)
            .unwrap();
        assert!(other.measured.kl.iter().all(|&kl| kl > 0.0));
        // The same perplexity as `--perplexity` gives each file.
        for (path, tally) in [(&a, other.source), (&b, other.candidate)] {
            let alone = jobs::Scorer::open(path, &Place::cpu())
                .unwrap()
                .score(&chunks[0], 8);
            assert_eq!(alone.unwrap(), tally);
        }
        assert_eq!(Compared::decode(&other.encode()).unwrap(), other);
        assert!(Compared::decode(&other.encode()[..20]).is_err());
    }

    #[test]
    fn predictions_that_are_not_finite_are_refused() {
        let good = [1.0, 2.0, 3.0];
        assert!(Position::of(&good, &good, Some(1)).is_ok());
        assert!(Position::of(&good, &[1.0, f32::NAN, 3.0], None).is_err());
        assert!(Position::of(&[f32::INFINITY, 0.0, 0.0], &good, None).is_err());
        assert!(Position::of(&good, &good[..2], None).is_err());
    }

    /// The same comparison, to the bit, alone and with a node.
    #[test]
    fn a_comparison_is_the_same_on_two_nodes() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, chunks) = models(dir.path());
        let pair = Pair::open(&a, &b, &Place::cpu()).unwrap();
        let (alone, _) = compare(&pair, (&a, &b), &chunks, 8, true, Vec::new()).unwrap();
        let settings = || Settings {
            name: "kl".to_string(),
            secret: Some("s".to_string()),
            host: "127.0.0.1".to_string(),
            port: 0,
            server_port: 0,
            networks: Vec::new(),
            peers: Vec::new(),
            scan: false,
            tls: None,
        };
        let addr = Worker::start(settings()).unwrap().1;
        let hash = orangu::workers::channel::channel_hash("kl", Some("s"));
        let found = orangu::workers::channel::probe(addr, &hash, None).unwrap();
        let links = claim(&settings(), "top", &[found], "kl");
        assert_eq!(links.len(), 1);
        let (both, report) = compare(&pair, (&a, &b), &chunks, 8, true, links).unwrap();
        assert_eq!(alone, both);
        assert!(report.lost.is_empty(), "{report:?}");
    }

    /// A record replaces the one before it, and the weights stay as they are.
    #[test]
    fn a_record_is_kept_once() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b, chunks) = models(dir.path());
        assert!(same_vocabulary(&a, &b).is_err(), "neither has a vocabulary");
        for path in [&a, &b] {
            crate::shards::edit_with(path, |metadata| {
                let tokens = (0..8).map(|i| GgufValue::String(format!("t{i}")));
                metadata.push((
                    "tokenizer.ggml.tokens".into(),
                    GgufValue::Array(tokens.collect()),
                ));
                Ok(())
            })
            .unwrap();
        }
        same_vocabulary(&a, &b).unwrap();
        let compared = Pair::open(&a, &b, &Place::cpu())
            .unwrap()
            .compare(&chunks[0], 8)
            .unwrap();
        let request = Request {
            source: &a,
            candidate: &b,
            text: Path::new("some/text.txt"),
            chunks: None,
            place: &Place::cpu(),
        };
        let tensor = GgufFile::open(&b).unwrap().tensors[0].name.clone();
        let before = GgufFile::open(&b)
            .unwrap()
            .read_tensor(&b, &tensor)
            .unwrap();
        request.save(&compared).unwrap();
        request.save(&compared).unwrap();
        let file = GgufFile::open(&b).unwrap();
        let count = |key: &str| file.metadata.iter().filter(|(k, _)| k == key).count();
        assert_eq!(count("quantize.eval.kl"), 1);
        assert!(file.metadata.iter().any(|(k, v)| k == "quantize.eval.text"
            && matches!(v, GgufValue::String(s) if s == "text.txt")));
        assert_eq!(file.read_tensor(&b, &tensor).unwrap(), before);
        // A changed vocabulary is refused.
        crate::shards::edit_with(&b, |metadata| {
            for (k, v) in metadata.iter_mut() {
                if k == "tokenizer.ggml.tokens"
                    && let GgufValue::Array(tokens) = v
                {
                    tokens[3] = GgufValue::String("another".into());
                }
            }
            Ok(())
        })
        .unwrap();
        let refused = same_vocabulary(&a, &b).unwrap_err().to_string();
        assert!(refused.contains("token 3"), "{refused}");
    }
}
