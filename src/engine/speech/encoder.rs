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

//! The audio encoder many speech models share, stored under `audio.*`.
//!
//! A log-mel spectrogram of up to thirty seconds ([`mel`]) through two
//! kernel-3 convolutions with GELU (`audio.conv.0`, then `audio.conv.1` at
//! stride two, halving the time), learned positions
//! (`audio.embed_positions`), pre-norm transformer blocks
//! (`audio.blk.N.attn_*`, `audio.blk.N.ffn_*`) and a final norm
//! (`audio.ln_post`). Whisper, Higgs Audio and Voxtral carry this same
//! encoder; what reads its output differs.
//!
//! Only as many positions as cover the sound are encoded, unless full
//! windows are asked for ([`encoder_positions`]).

use super::nn::{self, Attn, Conv, Ffn, Norm};
use super::{Timings, mel, wav};
use crate::engine::audio::meta;
use crate::engine::backend::Backend;
use crate::engine::loader::LoadedModel;
use crate::engine::tensor;
use anyhow::{Result, anyhow, ensure};
use std::time::{Duration, Instant};

struct Block {
    attn: Attn,
    ffn: Ffn,
}

pub struct AudioEncoder {
    n_mels: usize,
    /// `[n_mels, mel bins]`.
    filters: Vec<f32>,
    conv: [Conv; 2],
    pos: Vec<f32>,
    blocks: Vec<Block>,
    ln_post: Norm,
    heads: usize,
    /// The residual stream's width.
    pub dim: usize,
    /// Positions in a full thirty-second window.
    pub positions: usize,
}

/// Encoder positions for `samples` of sound: those it covers plus a
/// second of margin, rounded up to whole seconds, at least
/// `MIN_WINDOW_SECONDS` and at most `full`.
pub fn encoder_positions(samples: usize, full: usize) -> usize {
    // Shorter contexts lose words and script on non-English speech.
    const MIN_WINDOW_SECONDS: usize = 20;
    const SECOND: usize = wav::SAMPLE_RATE as usize / (2 * mel::HOP);
    let heard = samples.div_ceil(2 * mel::HOP);
    (heard + SECOND)
        .div_ceil(SECOND)
        .saturating_mul(SECOND)
        .max(MIN_WINDOW_SECONDS * SECOND)
        .min(full)
}

fn timed<T>(tm: &mut Timings, stage: &'static str, f: impl FnOnce() -> T) -> T {
    let started = Instant::now();
    let r = f();
    tm.add(stage, started.elapsed());
    r
}

impl AudioEncoder {
    /// The encoder of a file whose architecture is `arch`, its shape from
    /// `{arch}.n_mels` and `{arch}.audio.n_heads` and the tensors.
    pub fn load(loaded: &LoadedModel, arch: &str) -> Result<Self> {
        let need = |k: &str| -> Result<usize> {
            meta::u64(loaded, &format!("{arch}.{k}"))
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("missing {arch}.{k}"))
        };
        let n_mels = need("n_mels")?;
        let heads = need("audio.n_heads")?;
        let dim = loaded.tensor("audio.conv.0.bias")?.0.len();
        ensure!(
            heads > 0 && dim.is_multiple_of(heads),
            "{dim} wide audio encoder with {heads} heads"
        );
        let mut blocks = Vec::new();
        while loaded.has_tensor(&format!("audio.blk.{}.attn_q.weight", blocks.len())) {
            let p = format!("audio.blk.{}", blocks.len());
            blocks.push(Block {
                attn: nn::attn(loaded, &format!("{p}.attn"), "out", dim)?,
                ffn: nn::ffn(loaded, &p, dim)?,
            });
        }
        ensure!(!blocks.is_empty(), "the audio encoder has no blocks");
        let (pos, _) = loaded.tensor("audio.embed_positions")?;
        ensure!(
            !pos.is_empty() && pos.len().is_multiple_of(dim),
            "audio.embed_positions is not {dim} wide"
        );
        Ok(Self {
            filters: mel::filters(loaded, n_mels)?,
            conv: [
                nn::conv(loaded, "audio.conv.0", n_mels, dim)?,
                nn::conv(loaded, "audio.conv.1", dim, dim)?,
            ],
            positions: pos.len() / dim,
            pos,
            blocks,
            ln_post: nn::norm(loaded, "audio.ln_post", dim)?,
            n_mels,
            heads,
            dim,
        })
    }

    /// How many positions to encode `samples` of sound in.
    pub fn positions_for(&self, samples: usize, full_windows: bool) -> usize {
        if full_windows {
            self.positions
        } else {
            encoder_positions(samples, self.positions)
        }
    }

    /// `[n, dim]` for up to thirty seconds of `audio`.
    pub fn encode(
        &self,
        backend: &dyn Backend,
        audio: &[f32],
        n: usize,
        tm: &mut Timings,
    ) -> Vec<f32> {
        let started = Instant::now();
        let mel = mel::log_mel(audio, &self.filters, self.n_mels, 2 * n);
        tm.mel += started.elapsed();
        tm.positions += n;

        let started = Instant::now();
        let t = 2 * n;
        let mut h = timed(tm, "conv", || {
            let mut x = vec![0.0f32; t * self.n_mels];
            for m in 0..self.n_mels {
                for f in 0..t {
                    x[f * self.n_mels + m] = mel[m * t + f];
                }
            }
            let mut x = nn::conv_rows(backend, &x, t, &self.conv[0], 1);
            nn::gelu(&mut x);
            let mut x = nn::conv_rows(backend, &x, t, &self.conv[1], 2);
            nn::gelu(&mut x);
            x
        });
        tensor::add_inplace(&mut h, &self.pos[..n * self.dim]);
        let (dim, heads) = (self.dim, self.heads);
        let hd = dim / heads;
        for b in &self.blocks {
            let x = timed(tm, "norm+gelu", || nn::layer_norm(&h, dim, &b.attn.norm));
            let (q, k, v) = timed(tm, "matmul", || {
                (
                    nn::apply(backend, &x, n, &b.attn.q),
                    nn::apply(backend, &x, n, &b.attn.k),
                    nn::apply(backend, &x, n, &b.attn.v),
                )
            });
            let a = timed(tm, "attention", || {
                nn::full_attention(&q, n, &k, &v, n, heads, hd)
            });
            let o = timed(tm, "matmul", || nn::apply(backend, &a, n, &b.attn.o));
            tensor::add_inplace(&mut h, &o);
            let x = timed(tm, "norm+gelu", || nn::layer_norm(&h, dim, &b.ffn.norm));
            let mut u = timed(tm, "matmul", || nn::apply(backend, &x, n, &b.ffn.up));
            timed(tm, "norm+gelu", || nn::gelu(&mut u));
            let d = timed(tm, "matmul", || nn::apply(backend, &u, n, &b.ffn.down));
            tensor::add_inplace(&mut h, &d);
        }
        let out = nn::layer_norm(&h, dim, &self.ln_post);
        tm.encode += started.elapsed();
        out
    }
}

impl Timings {
    /// Adds `d` to `stage`, in the order stages first appear.
    pub fn add(&mut self, stage: &'static str, d: Duration) {
        match self.stages.iter_mut().find(|(s, _)| *s == stage) {
            Some((_, total)) => *total += d,
            None => self.stages.push((stage, d)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoder_positions_cover_the_sound_plus_a_second() {
        let rate = wav::SAMPLE_RATE as usize;
        assert_eq!(encoder_positions(0, 1500), 1000);
        assert_eq!(encoder_positions(3 * rate, 1500), 1000);
        assert_eq!(encoder_positions(19 * rate, 1500), 1000);
        assert_eq!(encoder_positions(19 * rate + 1, 1500), 1050);
        assert_eq!(encoder_positions(25 * rate, 1500), 1300);
        assert_eq!(encoder_positions(29 * rate, 1500), 1500);
        assert_eq!(encoder_positions(30 * rate, 1500), 1500);
        assert_eq!(encoder_positions(3 * rate, 600), 600);
    }

    #[test]
    fn stages_add_up_in_first_seen_order() {
        let mut tm = Timings::default();
        tm.add("conv", Duration::from_millis(1));
        tm.add("matmul", Duration::from_millis(2));
        tm.add("conv", Duration::from_millis(3));
        assert_eq!(
            tm.stages,
            vec![
                ("conv", Duration::from_millis(4)),
                ("matmul", Duration::from_millis(2))
            ]
        );
    }
}
