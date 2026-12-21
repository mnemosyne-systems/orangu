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

//! The KL divergence of an encoding of a model from its source, measured
//! here: the model reads a text on the cores, once as the source and once
//! per encoding, and every position's next-token distribution is compared.
//!
//! The encodings are held in memory (`LoadedModel::replace_tensor`), so
//! nothing is written to measure one. The text is cut into chunks read from
//! the start with a fresh context, the BOS token first where the model takes
//! one, as an importance matrix is measured.

use std::path::Path;

use anyhow::{Context, Result, bail};
use orangu::engine::{arch::ModelForward, loader::LoadedModel, tokenizer::Tokenizer};
use rayon::prelude::*;

use crate::interval::Interval;
use crate::place::Place;

/// Tokens in one chunk.
pub const CHUNK: usize = 512;

/// The text the model reads: whole chunks of it.
pub struct Text {
    chunks: Vec<Vec<u32>>,
}

impl Text {
    /// The last `count` whole chunks of `path`, tokenized for the model at
    /// `model`: the end of a calibration text, which an importance matrix
    /// measured on the whole text has seen, so that the chunks read here
    /// are the same for every encoding compared.
    pub fn open(model: &Path, path: &Path, count: usize) -> Result<Self> {
        let body =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let gguf = orangu::gguf::GgufFile::open(model)?;
        let tokenizer = Tokenizer::from_gguf(&gguf).context("building the tokenizer")?;
        let add_bos = tokenizer.wants_bos();
        let tokens = tokenizer.encode(&body, add_bos);
        let available = tokens.len() / CHUNK;
        if available == 0 {
            bail!(
                "{} is {} tokens, less than one {CHUNK}-token chunk",
                path.display(),
                tokens.len()
            );
        }
        let skip = available.saturating_sub(count);
        let chunks = tokens
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .skip(skip)
            .map(|c| {
                let mut c = c.to_vec();
                if add_bos && let Some(bos) = tokenizer.bos_token {
                    c[0] = bos;
                }
                c
            })
            .collect();
        Ok(Self { chunks })
    }

    pub fn chunks(&self) -> usize {
        self.chunks.len()
    }

    pub fn into_chunks(self) -> Vec<Vec<u32>> {
        self.chunks
    }

    pub fn positions(&self) -> usize {
        self.chunks.len() * CHUNK
    }
}

/// Tokens a position's reference holds: its likeliest, and a sample of the
/// others.
const HELD: (usize, usize) = (512, 512);

/// A number that differs from one row of logits to the next.
fn hash(row: &[f32]) -> u32 {
    row.iter().take(16).fold(0x811C_9DC5, |h: u32, v| {
        (h ^ v.to_bits()).wrapping_mul(0x9E37_79B1).rotate_left(13)
    })
}

/// The source model's predictions at every position.
pub struct Reference {
    rows: Vec<Position>,
}

/// The source's prediction at one position: its likeliest tokens, the first
/// the likeliest, and a sample of the others.
///
/// The others are too many to hold and too much of the KL to leave out or to
/// count as one token. They are drawn as likely as the source finds them, so
/// the mean of what the drawn ones lose is the mean of what they all do, and
/// every draw stands for the same share of the probability. An estimate over
/// many positions is as often above the full KL as below it, and two
/// encodings are read against the same draws.
struct Position {
    tokens: Vec<u32>,
    log_p: Vec<f32>,
    /// How many of `tokens` are the likeliest ones.
    kept: usize,
    /// The probability one drawn token stands for.
    share: f64,
}

impl Position {
    fn of(row: &[f32], (kept, drawn): (usize, usize)) -> Self {
        let log_sum = log_sum(row);
        let log_p = |t: u32| row[t as usize] as f64 - log_sum;
        let mut tokens: Vec<u32> = (0..row.len() as u32).collect();
        // Equals in the vocabulary's order, as `likeliest` has them.
        let order = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
        let mut rest = Vec::new();
        if kept + drawn < tokens.len() {
            tokens.select_nth_unstable_by(kept, order);
            rest = tokens.split_off(kept);
            rest.sort_unstable();
        }
        tokens.sort_unstable_by(order);
        let kept = tokens.len();
        // Evenly spaced along the others' summed probability: every token is
        // drawn as often as it is likely, and the same ones every time.
        let total: f64 = rest.iter().map(|&t| log_p(t).exp()).sum();
        let share = total / drawn.max(1) as f64;
        let start = f64::from(hash(row)) / (u32::MAX as f64 + 1.0);
        let mut sum = 0.0;
        for &t in &rest {
            sum += log_p(t).exp();
            while tokens.len() < kept + drawn
                && (start + (tokens.len() - kept) as f64) * share < sum
            {
                tokens.push(t);
            }
        }
        tokens.shrink_to_fit();
        Self {
            log_p: tokens.iter().map(|&t| log_p(t) as f32).collect(),
            share: total / (tokens.len() - kept).max(1) as f64,
            kept,
            tokens,
        }
    }

    /// The KL divergence of an encoding's logits `row` from this, and
    /// whether the likeliest token is the same.
    fn against(&self, row: &[f32]) -> (f64, bool) {
        let log_sum = log_sum(row);
        let held = |range: std::ops::Range<usize>| {
            range.map(|i| {
                let (p, q) = (self.log_p[i] as f64, row[self.tokens[i] as usize] as f64);
                (p, q - log_sum)
            })
        };
        let kept = || held(0..self.kept);
        let drawn: f64 = held(self.kept..self.tokens.len()).map(|(p, q)| p - q).sum();
        let kl = divergence(kept().map(|v| v.0), kept().map(|v| v.1)) + drawn * self.share;
        (kl, likeliest(row) as u32 == self.tokens[0])
    }
}

/// What the positions of a text say of an encoding, in the text's order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measured {
    /// The KL divergence from the source at each, in nats.
    pub kl: Vec<f64>,
    /// Whether the source's likeliest token is also the encoding's.
    pub agreed: Vec<bool>,
}

impl Measured {
    pub fn mean(&self) -> f64 {
        self.kl.iter().sum::<f64>() / self.kl.len().max(1) as f64
    }

    /// The KL that one position in a hundred exceeds.
    pub fn percentile_99(&self) -> f64 {
        let mut sorted = self.kl.clone();
        sorted.sort_by(f64::total_cmp);
        let at = (sorted.len() * 99).div_ceil(100).saturating_sub(1);
        sorted.get(at).copied().unwrap_or(0.0)
    }

    /// The share of positions with the source's likeliest token.
    pub fn agreement(&self) -> f64 {
        let agreed = self.agreed.iter().filter(|&&a| a).count();
        agreed as f64 / self.agreed.len().max(1) as f64
    }

    /// Chunks measured.
    pub fn chunks(&self) -> usize {
        self.kl.len() / CHUNK
    }

    /// The first `chunks` of what was measured.
    pub fn first(&self, chunks: usize) -> Measured {
        let n = (chunks * CHUNK).min(self.kl.len());
        Measured {
            kl: self.kl[..n].to_vec(),
            agreed: self.agreed[..n].to_vec(),
        }
    }

    /// The mean KL, with an interval one end of which is wrong with a chance
    /// of `error`.
    pub fn interval(&self, error: f64) -> Interval {
        let chunks: Vec<f64> = self.kl.chunks(CHUNK).map(mean).collect();
        Interval::of(&chunks, error)
    }

    /// How much more KL than `other` this has over the same text, as much of
    /// it as this was measured on. Compared
    /// position by position, what makes a chunk hard for both cancels.
    pub fn over(&self, other: &Measured, error: f64) -> Interval {
        assert!(self.kl.len() <= other.kl.len(), "two texts");
        let chunks: Vec<f64> = self
            .kl
            .chunks(CHUNK)
            .zip(other.kl.chunks(CHUNK))
            .map(|(a, b)| mean(a) - mean(b))
            .collect();
        Interval::of(&chunks, error)
    }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

/// Every position's logits of `loaded` reading `chunks`, a chunk's at a time
/// for as long as `each` returns whether to go on.
fn read(
    loaded: &LoadedModel,
    place: &Place,
    chunks: &[Vec<u32>],
    mut each: impl FnMut(Vec<Vec<f32>>) -> bool,
) -> Result<()> {
    // A copy, so that the next model finds the room this one leaves.
    let model = place.clone().open(loaded)?;
    for chunk in chunks {
        if !each(model.rows(chunk)?) {
            break;
        }
    }
    Ok(())
}

/// Every position's logits of `model` reading `chunk` from a fresh context.
pub fn rows(model: &dyn ModelForward, chunk: &[u32]) -> Result<Vec<Vec<f32>>> {
    let mut cache = model.new_kv_cache(chunk.len());
    if let Ok(rows) = model.forward_verify(&mut cache, chunk, 0, 0) {
        return Ok(rows);
    }
    // An architecture without the multi-position pass reads the chunk a token
    // at a time.
    let mut cache = model.new_kv_cache(chunk.len());
    chunk
        .iter()
        .enumerate()
        .map(|(pos, &token)| model.forward(&mut cache, &[token], pos, 0))
        .collect()
}

pub fn likeliest(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// The logarithm of the sum of a row's exponentials: what a logit is less to
/// be a log-probability.
pub fn log_sum(row: &[f32]) -> f64 {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().map(|&v| (v as f64 - max).exp()).sum();
    max + sum.ln()
}

/// The KL divergence of the log-probabilities `q` from `p`, in nats; not a
/// number when either's are not.
pub fn divergence(p: impl Iterator<Item = f64>, q: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    for (lp, lq) in p.zip(q) {
        // Too unlikely to count. Written so that what is not a number does.
        if lp <= -30.0 {
            continue;
        }
        sum += lp.exp() * (lp - lq);
    }
    // Rounding can leave a sum of nothing a little below it.
    if sum < 0.0 { 0.0 } else { sum }
}

#[cfg(test)]
fn log_softmax(row: &[f32]) -> Vec<f64> {
    let log_sum = log_sum(row);
    row.iter().map(|&v| v as f64 - log_sum).collect()
}

/// The source's distributions over `text`.
pub fn reference(loaded: &LoadedModel, place: &Place, text: &Text) -> Result<Reference> {
    let mut rows = Vec::with_capacity(text.positions());
    read(loaded, place, &text.chunks, |chunk| {
        rows.par_extend(chunk.into_par_iter().map(|row| Position::of(&row, HELD)));
        true
    })?;
    Ok(Reference { rows })
}

/// How far `loaded`'s distributions over the first `chunks` of `text` are
/// from the source's. Fewer are read when `settled` says of those read so far
/// that the rest would change nothing.
pub fn measure(
    loaded: &LoadedModel,
    place: &Place,
    text: &Text,
    chunks: usize,
    reference: &Reference,
    settled: impl Fn(&Measured) -> bool,
) -> Result<Measured> {
    let mut out = Measured::default();
    let chunks = &text.chunks[..chunks.min(text.chunks.len())];
    read(loaded, place, chunks, |chunk| {
        let at = out.kl.len();
        let (kl, agreed): (Vec<f64>, Vec<bool>) = chunk
            .into_par_iter()
            .zip(&reference.rows[at..])
            .map(|(row, p)| p.against(&row))
            .unzip();
        out.kl.extend(kl);
        out.agreed.extend(agreed);
        !settled(&out)
    })?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_probabilities_sum_to_one() {
        let lp = log_softmax(&[1.0, 2.0, 3.0, -50.0]);
        let total: f64 = lp.iter().map(|v| v.exp()).sum();
        assert!((total - 1.0).abs() < 1e-12);
        assert!(lp[2] > lp[1] && lp[1] > lp[0]);
    }

    /// With every token held the KL is the full one; with fewer it is near
    /// it, over or under, and nothing when the two are the same.
    #[test]
    fn a_reference_of_some_tokens_stands_for_them_all() {
        let logits = |seed: u64| -> Vec<f32> {
            let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            (0..2000)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    (state >> 40) as f32 / (1u64 << 24) as f32 * 6.0
                })
                .collect()
        };
        let (mut full, mut some) = (0.0, 0.0);
        let mut over = 0;
        for seed in 0..200 {
            let p = logits(seed);
            let q: Vec<f32> = p
                .iter()
                .zip(logits(seed + 1000))
                .map(|(p, d)| p + d * 0.1)
                .collect();
            let all = divergence(log_softmax(&p).into_iter(), log_softmax(&q).into_iter());
            let held = Position::of(&p, (2000, 0)).against(&q).0;
            assert!((held - all).abs() < 1e-4 * all, "{held} {all}");
            let part = Position::of(&p, (256, 256));
            assert_eq!(part.tokens.len(), 512);
            let kl = part.against(&q).0;
            over += usize::from(kl > all);
            full += all;
            some += kl;
            let (same, agreed) = part.against(&p);
            assert!(same.abs() < 1e-6 && agreed);
        }
        assert!((some - full).abs() < 0.1 * full, "{some} {full}");
        assert!((60..140).contains(&over), "{over} of 200 over");
        let part = Position::of(&logits(1), (64, 64));
        assert!(!part.against(&[f32::NAN; 2000]).0.is_finite());
    }

    /// How far a reference of so many tokens is from the full one on a real
    /// model: `ORANGU_GGUF` is the source, `ORANGU_OTHER` two encodings of it
    /// with a comma between them and `ORANGU_TEXT` what they read.
    #[test]
    #[ignore = "needs ORANGU_GGUF, ORANGU_OTHER and ORANGU_TEXT"]
    fn a_reference_of_some_tokens_of_a_real_model() {
        let var = |name: &str| std::env::var(name).unwrap();
        let source = std::path::PathBuf::from(var("ORANGU_GGUF"));
        let text = Text::open(&source, Path::new(&var("ORANGU_TEXT")), 16).unwrap();
        let logits = |path: &Path| -> Vec<Vec<f32>> {
            let mut out = Vec::new();
            let loaded = LoadedModel::open(path).unwrap();
            read(
                &loaded,
                &Place::choose("auto").unwrap(),
                &text.chunks,
                |rows| {
                    out.extend(rows);
                    true
                },
            )
            .unwrap();
            out
        };
        let p = logits(&source);
        let others: Vec<Vec<Vec<f32>>> = var("ORANGU_OTHER")
            .split(',')
            .map(|path| logits(Path::new(path)))
            .collect();
        for kept in [
            (p[0].len(), 0),
            (64, 64),
            (256, 256),
            (512, 512),
            (2048, 2048),
        ] {
            let means: Vec<f64> = others
                .iter()
                .map(|q| {
                    let kl: Vec<f64> = p
                        .par_iter()
                        .zip(q)
                        .map(|(p, q)| Position::of(p, kept).against(q).0)
                        .collect();
                    mean(&kl)
                })
                .collect();
            println!(
                "{kept:?} tokens: {means:.6?}, apart {:.6}",
                means[0] - means[1]
            );
        }
    }

    /// Two encodings whose difference is the same in every chunk are told
    /// apart for certain, however far apart the chunks are.
    #[test]
    fn a_comparison_is_of_the_same_positions() {
        let hard = |chunk: usize| [0.01, 0.5, 2.0][chunk];
        let of = |more: f64| Measured {
            kl: (0..3 * CHUNK).map(|i| hard(i / CHUNK) + more).collect(),
            agreed: vec![true; 3 * CHUNK],
        };
        let (a, b) = (of(0.02), of(0.0));
        let over = a.over(&b, 0.05);
        assert!((over.mean - 0.02).abs() < 1e-12 && over.half < 1e-12);
        assert!(a.interval(0.05).half > 0.5);
    }

    #[test]
    fn the_tail_and_the_agreement_are_counted() {
        let m = Measured {
            kl: (1..=200).rev().map(f64::from).collect(),
            agreed: (0..200).map(|i| i % 4 != 0).collect(),
        };
        assert_eq!(m.percentile_99(), 198.0);
        assert_eq!(m.agreement(), 0.75);
        assert_eq!(likeliest(&[0.0, 3.0, 3.0, 1.0]), 1);
    }
}
