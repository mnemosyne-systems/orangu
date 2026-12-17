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
use crate::engine::loader::{LoadedModel, QuantMatrix};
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

    /// Every weight a matmul reads: what a device running the encoder
    /// holds.
    pub fn matrices(&self) -> Vec<&QuantMatrix> {
        let mut m: Vec<&QuantMatrix> = self.conv.iter().map(|c| &c.w).collect();
        for b in &self.blocks {
            let (a, f) = (&b.attn, &b.ffn);
            m.extend([&a.q.w, &a.k.w, &a.v.w, &a.o.w, &f.up.w, &f.down.w]);
        }
        m
    }

    /// The bytes a device holds besides the weights while a full window
    /// is encoded: the widest matmul's input and output, staged both ways.
    pub fn working_bytes(&self) -> u64 {
        let (n, dim, mels) = (self.positions, self.dim, self.n_mels);
        let ff = self
            .blocks
            .iter()
            .map(|b| b.ffn.up.w.out_dim)
            .max()
            .unwrap_or(dim);
        let widest = [
            2 * n * (3 * mels + dim),
            n * (3 * dim + dim),
            n * (dim + ff),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        (widest * std::mem::size_of::<f32>() * 2) as u64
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
    use crate::engine::backend::CpuBackend;
    use nn::Linear;

    fn values(len: usize, salt: f32, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 * 0.618 + salt).sin() * scale)
            .collect()
    }

    fn linear(i: usize, o: usize, salt: f32) -> Linear {
        Linear {
            w: QuantMatrix::from_f32_rows(values(i * o, salt, 0.3), i, o),
            b: Some(values(o, salt + 0.5, 0.1)),
        }
    }

    fn norm(dim: usize, salt: f32) -> Norm {
        Norm {
            w: values(dim, salt, 0.2).iter().map(|v| 1.0 + v).collect(),
            b: values(dim, salt + 0.3, 0.1),
        }
    }

    fn synthetic(
        n_mels: usize,
        dim: usize,
        heads: usize,
        ff: usize,
        positions: usize,
    ) -> AudioEncoder {
        let conv = |i: usize, salt: f32| Conv {
            w: QuantMatrix::from_f32_rows(values(dim * i * 3, salt, 0.2), i * 3, dim),
            b: values(dim, salt + 0.1, 0.1),
            inputs: i,
        };
        let blocks = (0..2)
            .map(|l| {
                let s = l as f32;
                Block {
                    attn: Attn {
                        norm: norm(dim, s),
                        q: linear(dim, dim, s + 1.0),
                        k: linear(dim, dim, s + 2.0),
                        v: linear(dim, dim, s + 3.0),
                        o: linear(dim, dim, s + 4.0),
                    },
                    ffn: Ffn {
                        norm: norm(dim, s + 5.0),
                        up: linear(dim, ff, s + 6.0),
                        down: linear(ff, dim, s + 7.0),
                    },
                }
            })
            .collect();
        AudioEncoder {
            n_mels,
            filters: mel::filterbank(n_mels),
            conv: [conv(n_mels, 0.7), conv(dim, 1.9)],
            pos: values(positions * dim, 2.3, 0.5),
            blocks,
            ln_post: norm(dim, 9.0),
            heads,
            dim,
            positions,
        }
    }

    #[test]
    fn the_footprint_counts_every_matmul_weight_and_the_widest_buffers() {
        let enc = synthetic(4, 16, 2, 64, 100);
        assert_eq!(enc.matrices().len(), 2 + 2 * 6);
        // The feed-forward's input and output at 100 positions, staged both ways.
        assert_eq!(enc.working_bytes(), (100 * (16 + 64) * 4 * 2) as u64);
    }

    #[test]
    fn a_device_encodes_as_the_cpu_does() {
        let Some(gpu) = crate::engine::backend::vulkan::shared_test_backend() else {
            eprintln!("{}", crate::engine::backend::vulkan::NO_GPU_SKIP);
            return;
        };
        let enc = synthetic(8, 32, 4, 128, 64);
        let n = 64;
        let audio = values(2 * n * mel::HOP, 0.0, 0.3);
        let cpu = enc.encode(&CpuBackend, &audio, n, &mut Timings::default());
        let device = enc.encode(gpu, &audio, n, &mut Timings::default());
        assert_eq!(cpu.len(), device.len());
        // The CPU's attention rounds to `bf16` where `bfmmla` exists; the device stays `f32`.
        use crate::engine::image::transformer::{ValueProduct, value_product};
        let tolerance = match value_product() {
            ValueProduct::Bf16 => 1e-2,
            ValueProduct::Rten | ValueProduct::Orangu => 2e-3,
        };
        let worst = cpu
            .iter()
            .zip(&device)
            .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
            .fold(0.0f32, f32::max);
        assert!(worst < tolerance, "the device is {worst} off the CPU");
    }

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
