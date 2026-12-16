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
use half::f16;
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

/// Every position's log-probabilities under the source model, and the token
/// it finds likeliest there.
pub struct Reference {
    rows: Vec<(Vec<f16>, usize)>,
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

fn log_softmax(row: &[f32]) -> Vec<f64> {
    let log_sum = log_sum(row);
    row.iter().map(|&v| v as f64 - log_sum).collect()
}

/// The source's distributions over `text`.
pub fn reference(loaded: &LoadedModel, place: &Place, text: &Text) -> Result<Reference> {
    let mut rows = Vec::with_capacity(text.positions());
    read(loaded, place, &text.chunks, |chunk| {
        rows.par_extend(chunk.into_par_iter().map(|row| {
            let best = likeliest(&row);
            let row = log_softmax(&row).into_iter().map(f16::from_f64).collect();
            (row, best)
        }));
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
            .map(|(row, (p, best))| {
                let q = log_softmax(&row);
                let kl = divergence(p.iter().map(|lp| lp.to_f64()), q.into_iter());
                (kl, likeliest(&row) == *best)
            })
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
