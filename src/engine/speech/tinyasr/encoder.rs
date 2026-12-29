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

//! TinyASR's encoder: a Zipformer2.
//!
//! Three 3×3 convolutions and a ConvNeXt block turn the 100 Hz filterbank
//! into 50 Hz frames (`encoder_embed.*`), the language's embedding is added
//! to every frame, and stacks of layers (`encoder.S.layer.L.*`) run at
//! 50 Hz and lower: a stack averages its input down, and its output is
//! repeated back up and mixed with that input (`out_combiner`). Each output
//! channel comes from the last stack wide enough to hold it, and a final
//! average halves the rate to 25 Hz.
//!
//! A layer computes its attention weights once, from relative positions,
//! and uses them three times: in two self-attentions, and, the first head's
//! alone, in a gated one. Between them sit three feed-forwards and two
//! convolution modules, whose two branches (one that sees only the past,
//! one that sees both sides and is weighted near the ends of the sound) are
//! added.

use super::Config;
use crate::engine::backend::Backend;
use crate::engine::loader::{LoadedModel, QuantMatrix};
use crate::engine::speech::fbank;
use crate::engine::speech::nn::{self, Linear, vector};
use crate::engine::tensor;
use anyhow::{Result, ensure};
use rayon::prelude::*;

/// Fewer frames than this do not fill the convolutions and stacks.
pub const MIN_FRAMES: usize = 25;
const CHANNELS: usize = 128;
/// 80 filterbank bins after the three convolutions.
const BINS: usize = 19;

/// `x - bias`, scaled to a learned size.
struct BiasNorm {
    bias: Vec<f32>,
    scale: f32,
}

/// `in_proj` and `out_proj`.
struct Pair {
    input: Linear,
    output: Linear,
}

/// A depthwise convolution over time, its kernel as `[tap, channel]`.
struct Depthwise {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct ConvModule {
    proj: Pair,
    past: Depthwise,
    both: Depthwise,
    /// `[channel, kernel]` each: added to the weight of the first and of the
    /// last frames.
    first: Vec<f32>,
    last: Vec<f32>,
}

struct Layer {
    attention: Linear,
    /// `[heads · position head, position width]`.
    positions: Vec<f32>,
    ff: [Pair; 3],
    gated: Pair,
    attend: [Pair; 2],
    conv: [ConvModule; 2],
    bypass_mid: Vec<f32>,
    bypass: Vec<f32>,
    norm: BiasNorm,
}

struct Shape {
    heads: usize,
    query: usize,
    position: usize,
    value: usize,
}

struct Stack {
    dim: usize,
    factor: usize,
    shape: Shape,
    layers: Vec<Layer>,
    /// The averaging weights and the mix with the input, below 50 Hz.
    resample: Option<(Vec<f32>, Vec<f32>)>,
}

/// A 3×3 convolution as a matrix over unrolled windows.
struct Conv2d {
    w: QuantMatrix,
    b: Vec<f32>,
    inputs: usize,
    stride: (usize, usize),
    /// Bins of silence on either side; time is never padded.
    pad: usize,
}

pub struct Encoder {
    convs: Vec<Conv2d>,
    /// `[7 · 7, CHANNELS]`.
    spread: Depthwise,
    mix: Pair,
    out: Linear,
    out_norm: BiasNorm,
    stacks: Vec<Stack>,
    downsample: Vec<f32>,
    position_width: usize,
    /// The width of the frames it returns.
    pub dim: usize,
}

fn bias_norm(loaded: &LoadedModel, name: &str, dim: usize) -> Result<BiasNorm> {
    Ok(BiasNorm {
        bias: vector(loaded, &format!("{name}.bias"), dim)?,
        scale: vector(loaded, &format!("{name}.log_scale"), 1)?[0].exp(),
    })
}

/// `{p}.in_proj` of `spread` times the width it leaves for `{p}.out_proj`.
fn pair(loaded: &LoadedModel, p: &str, dim: usize, spread: usize) -> Result<Pair> {
    let wide = loaded.matrix(&format!("{p}.in_proj.weight"))?.out_dim;
    Ok(Pair {
        input: nn::linear(loaded, &format!("{p}.in_proj"), dim, wide)?,
        output: nn::linear(loaded, &format!("{p}.out_proj"), wide / spread, dim)?,
    })
}

/// `{name}.weight`, stored `[channel, tap]`.
fn depthwise(loaded: &LoadedModel, name: &str, channels: usize, taps: usize) -> Result<Depthwise> {
    let stored = vector(loaded, &format!("{name}.weight"), channels * taps)?;
    let mut w = vec![0.0f32; stored.len()];
    for (c, kernel) in stored.chunks_exact(taps).enumerate() {
        for (k, v) in kernel.iter().enumerate() {
            w[k * channels + c] = *v;
        }
    }
    Ok(Depthwise {
        w,
        b: vector(loaded, &format!("{name}.bias"), channels)?,
    })
}

fn conv_module(loaded: &LoadedModel, p: &str, dim: usize, kernel: usize) -> Result<ConvModule> {
    let mut first = vector(
        loaded,
        &format!("{p}.chunkwise_conv_scale"),
        2 * dim * kernel,
    )?;
    let last = first.split_off(dim * kernel);
    Ok(ConvModule {
        proj: pair(loaded, p, dim, 2)?,
        past: depthwise(loaded, &format!("{p}.causal_conv"), dim, kernel / 2 + 1)?,
        both: depthwise(loaded, &format!("{p}.chunkwise_conv"), dim, kernel)?,
        first,
        last,
    })
}

fn layer(
    loaded: &LoadedModel,
    p: &str,
    dim: usize,
    kernel: usize,
    s: &Shape,
    position_width: usize,
) -> Result<Layer> {
    let scale = |name: &str| vector(loaded, &format!("{p}.{name}.bypass_scale"), dim);
    let part = |name: &str, spread: usize| pair(loaded, &format!("{p}.{name}"), dim, spread);
    let conv = |name: &str| conv_module(loaded, &format!("{p}.{name}"), dim, kernel);
    let layer = Layer {
        attention: nn::linear(
            loaded,
            &format!("{p}.self_attn_weights.in_proj"),
            dim,
            s.heads * (2 * s.query + s.position),
        )?,
        positions: vector(
            loaded,
            &format!("{p}.self_attn_weights.linear_pos.weight"),
            s.heads * s.position * position_width,
        )?,
        ff: [
            part("feed_forward1", 1)?,
            part("feed_forward2", 1)?,
            part("feed_forward3", 1)?,
        ],
        gated: part("nonlin_attention", 3)?,
        attend: [part("self_attn1", 1)?, part("self_attn2", 1)?],
        conv: [conv("conv_module1")?, conv("conv_module2")?],
        bypass_mid: scale("bypass_mid")?,
        bypass: scale("bypass")?,
        norm: bias_norm(loaded, &format!("{p}.norm"), dim)?,
    };
    ensure!(
        layer
            .attend
            .iter()
            .all(|a| a.input.w.out_dim == s.heads * s.value),
        "{p}'s attention values are not {} wide",
        s.heads * s.value
    );
    ensure!(
        layer.conv.iter().all(|c| c.proj.input.w.out_dim == 2 * dim)
            && layer.gated.input.w.out_dim.is_multiple_of(3),
        "{p}'s gates have an unexpected width"
    );
    Ok(layer)
}

/// `softmax(logits)`, the weights of the frames an average takes.
fn averaging(loaded: &LoadedModel, name: &str, factor: usize) -> Result<Vec<f32>> {
    let mut w = vector(loaded, name, factor)?;
    tensor::softmax_inplace(&mut w);
    Ok(w)
}

impl Encoder {
    pub fn load(loaded: &LoadedModel, config: &Config) -> Result<Self> {
        let conv = |name: &str, inputs: usize, outputs: usize, stride, pad| -> Result<Conv2d> {
            let w = vector(loaded, &format!("{name}.weight"), outputs * inputs * 9)?;
            Ok(Conv2d {
                w: QuantMatrix::from_f32_rows(w, inputs * 9, outputs),
                b: vector(loaded, &format!("{name}.bias"), outputs)?,
                inputs,
                stride,
                pad,
            })
        };
        let first = config.encoder_dims[0];
        let wide = loaded
            .matrix("encoder_embed.convnext.pointwise_conv1.weight")?
            .out_dim;
        let mut stacks = Vec::new();
        for (s, &dim) in config.encoder_dims.iter().enumerate() {
            let shape = Shape {
                heads: config.num_heads[s],
                query: config.query_head_dims[s],
                position: config.pos_head_dims[s],
                value: config.value_head_dims[s],
            };
            let kernel = config.cnn_module_kernels[s];
            let layers = (0..config.num_encoder_layers[s])
                .map(|l| {
                    let p = format!("encoder.{s}.layer.{l}");
                    layer(loaded, &p, dim, kernel, &shape, config.pos_dim)
                })
                .collect::<Result<_>>()?;
            let factor = config.downsampling_factors[s];
            let resample = if factor > 1 {
                Some((
                    averaging(loaded, &format!("encoder.{s}.downsample.bias"), factor)?,
                    vector(
                        loaded,
                        &format!("encoder.{s}.out_combiner.bypass_scale"),
                        dim,
                    )?,
                ))
            } else {
                None
            };
            stacks.push(Stack {
                dim,
                factor,
                shape,
                layers,
                resample,
            });
        }
        Ok(Self {
            convs: vec![
                conv("encoder_embed.conv.0", 1, 8, (1, 1), 1)?,
                conv("encoder_embed.conv.4", 8, 32, (2, 2), 0)?,
                conv("encoder_embed.conv.7", 32, CHANNELS, (1, 2), 0)?,
            ],
            spread: depthwise(
                loaded,
                "encoder_embed.convnext.depthwise_conv",
                CHANNELS,
                49,
            )?,
            mix: Pair {
                input: nn::linear(
                    loaded,
                    "encoder_embed.convnext.pointwise_conv1",
                    CHANNELS,
                    wide,
                )?,
                output: nn::linear(
                    loaded,
                    "encoder_embed.convnext.pointwise_conv2",
                    wide,
                    CHANNELS,
                )?,
            },
            out: nn::linear(loaded, "encoder_embed.out", CHANNELS * BINS, first)?,
            out_norm: bias_norm(loaded, "encoder_embed.out_norm", first)?,
            stacks,
            downsample: averaging(loaded, "encoder.downsample_output.bias", 2)?,
            position_width: config.pos_dim,
            dim: config.encoder_dim(),
        })
    }

    /// Every weight a matmul reads.
    pub fn matrices(&self) -> Vec<&QuantMatrix> {
        let mut m: Vec<&QuantMatrix> = self.convs.iter().map(|c| &c.w).collect();
        m.extend([&self.mix.input.w, &self.mix.output.w, &self.out.w]);
        for l in self.stacks.iter().flat_map(|s| &s.layers) {
            m.push(&l.attention.w);
            let pairs = l.ff.iter().chain([&l.gated]).chain(&l.attend);
            for p in pairs.chain(l.conv.iter().map(|c| &c.proj)) {
                m.extend([&p.input.w, &p.output.w]);
            }
        }
        m
    }

    /// `[frames, dim]` at 25 Hz for a filterbank of at least [`MIN_FRAMES`]
    /// frames, heard in the language of `language`'s embedding.
    pub fn encode(&self, backend: &dyn Backend, mel: &[f32], language: &[f32]) -> Vec<f32> {
        let mut x = self.embed(backend, mel);
        x.par_chunks_mut(language.len())
            .for_each(|row| tensor::add_inplace(row, language));
        let mut width = language.len();
        let frames = x.len() / width;
        let mut outputs: Vec<(Vec<f32>, usize)> = Vec::new();
        for stack in &self.stacks {
            x = resize(&x, width, stack.dim);
            width = stack.dim;
            x = stack.run(backend, x, frames, self.position_width);
            outputs.push((x.clone(), width));
        }
        // Each channel from the last stack that has it.
        let mut out = vec![0.0f32; frames * self.dim];
        out.par_chunks_mut(self.dim)
            .enumerate()
            .for_each(|(t, row)| {
                let mut have = 0;
                for (x, width) in outputs.iter().rev() {
                    if *width > have {
                        row[have..*width].copy_from_slice(&x[t * width + have..(t + 1) * width]);
                        have = *width;
                    }
                }
            });
        average(&out, self.dim, &self.downsample)
    }

    /// The convolutions: `[(frames - 7) / 2, first stack]`.
    fn embed(&self, backend: &dyn Backend, mel: &[f32]) -> Vec<f32> {
        let (mut x, mut frames, mut bins) = (mel.to_vec(), mel.len() / fbank::BINS, fbank::BINS);
        for conv in &self.convs {
            (x, frames, bins) = conv.run(backend, &x, frames, bins);
            swoosh_r(&mut x);
        }
        let mut y = self.spread.run_2d(&x, frames, bins);
        y = feed_forward(backend, &y, frames * bins, &self.mix);
        tensor::add_inplace(&mut x, &y);
        // `[bin, channel]` to `[channel, bin]` within each frame.
        let mut flat = vec![0.0f32; x.len()];
        flat.par_chunks_mut(CHANNELS * bins)
            .zip(x.par_chunks(CHANNELS * bins))
            .for_each(|(out, frame)| {
                for (b, row) in frame.as_chunks::<CHANNELS>().0.iter().enumerate() {
                    for (c, v) in row.iter().enumerate() {
                        out[c * bins + b] = *v;
                    }
                }
            });
        let mut x = nn::apply(backend, &flat, frames, &self.out);
        self.out_norm.run(&mut x);
        x
    }
}

impl Conv2d {
    /// Over `[frame, bin, channel]`; returns the new frames and bins too.
    fn run(
        &self,
        backend: &dyn Backend,
        x: &[f32],
        frames: usize,
        bins: usize,
    ) -> (Vec<f32>, usize, usize) {
        let c = self.inputs;
        let after = (frames - 3) / self.stride.0 + 1;
        let across = (bins + 2 * self.pad - 3) / self.stride.1 + 1;
        // `[channel, 3, 3]` a row, as the weight is stored.
        let mut windows = vec![0.0f32; after * across * c * 9];
        windows
            .par_chunks_mut(across * c * 9)
            .enumerate()
            .for_each(|(t, rows)| {
                for (f, row) in rows.chunks_exact_mut(c * 9).enumerate() {
                    for kt in 0..3 {
                        for kf in 0..3 {
                            let at = f * self.stride.1 + kf;
                            if at < self.pad || at - self.pad >= bins {
                                continue;
                            }
                            let from = (t * self.stride.0 + kt) * bins + at - self.pad;
                            for (i, v) in x[from * c..][..c].iter().enumerate() {
                                row[i * 9 + kt * 3 + kf] = *v;
                            }
                        }
                    }
                }
            });
        let mut y = backend.matmul(&windows, after * across, &self.w);
        y.par_chunks_mut(self.b.len())
            .for_each(|row| tensor::add_inplace(row, &self.b));
        (y, after, across)
    }
}

impl Depthwise {
    /// Over `[frame, channel]`, `before` frames of silence ahead of the
    /// sound and as many frames out as in.
    fn run(&self, x: &[f32], before: usize) -> Vec<f32> {
        let c = self.b.len();
        let frames = x.len() / c;
        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(c).enumerate().for_each(|(t, row)| {
            row.copy_from_slice(&self.b);
            for (k, w) in self.w.chunks_exact(c).enumerate() {
                let at = t + k;
                if at >= before && at - before < frames {
                    accumulate(row, w, &x[(at - before) * c..][..c]);
                }
            }
        });
        out
    }

    /// 7×7 with padding 3 over `[frame, bin, channel]`.
    fn run_2d(&self, x: &[f32], frames: usize, bins: usize) -> Vec<f32> {
        let c = self.b.len();
        let mut out = vec![0.0f32; x.len()];
        out.par_chunks_mut(c).enumerate().for_each(|(i, row)| {
            let (t, f) = (i / bins, i % bins);
            row.copy_from_slice(&self.b);
            for (k, w) in self.w.chunks_exact(c).enumerate() {
                let (at, bin) = (t + k / 7, f + k % 7);
                if (3..frames + 3).contains(&at) && (3..bins + 3).contains(&bin) {
                    let from = (at - 3) * bins + bin - 3;
                    accumulate(row, w, &x[from * c..][..c]);
                }
            }
        });
        out
    }
}

fn accumulate(out: &mut [f32], w: &[f32], x: &[f32]) {
    for ((o, w), x) in out.iter_mut().zip(w).zip(x) {
        *o += w * x;
    }
}

impl BiasNorm {
    fn run(&self, x: &mut [f32]) {
        let dim = self.bias.len();
        x.par_chunks_mut(dim).for_each(|row| {
            let square: f32 = row
                .iter()
                .zip(&self.bias)
                .map(|(v, b)| (v - b) * (v - b))
                .sum();
            let scale = self.scale / (square / dim as f32).sqrt();
            row.iter_mut().for_each(|v| *v *= scale);
        });
    }
}

/// `ln(1 + e^(x - offset)) - 0.08 x - shift`.
fn swoosh(x: &mut [f32], offset: f32, shift: f32) {
    const BLOCK: usize = 1024;
    x.par_chunks_mut(BLOCK).for_each(|block| {
        let mut e = [0.0f32; BLOCK];
        let e = &mut e[..block.len()];
        for (e, v) in e.iter_mut().zip(block.iter()) {
            // Past this the logarithm is its argument.
            *e = (v - offset).min(40.0);
        }
        tensor::exp_inplace(e);
        for (v, e) in block.iter_mut().zip(e.iter()) {
            let soft = if *v - offset > 20.0 {
                *v - offset
            } else {
                (1.0 + e).ln()
            };
            *v = soft - 0.08 * *v - shift;
        }
    });
}

fn swoosh_l(x: &mut [f32]) {
    swoosh(x, 4.0, 0.035);
}

fn swoosh_r(x: &mut [f32]) {
    swoosh(x, 1.0, 0.313_261_7);
}

fn feed_forward(backend: &dyn Backend, x: &[f32], n: usize, p: &Pair) -> Vec<f32> {
    let mut h = nn::apply(backend, x, n, &p.input);
    swoosh_l(&mut h);
    nn::apply(backend, &h, n, &p.output)
}

/// The first `to` channels, the missing ones silent.
fn resize(x: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let keep = from.min(to);
    let mut out = vec![0.0f32; x.len() / from * to];
    for (o, i) in out.chunks_exact_mut(to).zip(x.chunks_exact(from)) {
        o[..keep].copy_from_slice(&i[..keep]);
    }
    out
}

/// One frame for every `weights.len()`, the last frame repeated to fill up.
fn average(x: &[f32], dim: usize, weights: &[f32]) -> Vec<f32> {
    let frames = x.len() / dim;
    let mut out = vec![0.0f32; frames.div_ceil(weights.len()) * dim];
    out.par_chunks_mut(dim).enumerate().for_each(|(g, row)| {
        for (i, w) in weights.iter().enumerate() {
            let t = (g * weights.len() + i).min(frames - 1);
            tensor::axpy_inplace(row, &x[t * dim..][..dim], *w);
        }
    });
    out
}

/// `x` moved from `original` by `scale` a channel, each of its frames
/// standing for `factor` of the original's.
fn bypass(original: &[f32], x: &[f32], scale: &[f32], factor: usize) -> Vec<f32> {
    let dim = scale.len();
    let mut out = original.to_vec();
    out.par_chunks_mut(dim).enumerate().for_each(|(t, row)| {
        let x = &x[t / factor * dim..][..dim];
        for ((o, x), s) in row.iter_mut().zip(x).zip(scale) {
            *o += (x - *o) * s;
        }
    });
    out
}

/// `[2n - 1, width]`: the encoding of every distance from `1 - n` to
/// `n - 1` frames, a Fourier series over a compressed distance.
fn relative_positions(n: usize, width: usize) -> Vec<f32> {
    let compression = (width as f32).sqrt();
    let scale = width as f32 / (2.0 * std::f32::consts::PI);
    let mut out = vec![0.0f32; (2 * n - 1) * width];
    for (i, row) in out.chunks_exact_mut(width).enumerate() {
        let x = i as f32 - (n - 1) as f32;
        let compressed = compression * ((x.abs() + compression).ln() - compression.ln());
        let angle = (compressed.copysign(x) / scale).atan();
        for (k, pair) in row.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let a = angle * (k + 1) as f32;
            pair[0] = a.cos();
            pair[1] = a.sin();
        }
        row[width - 1] = 1.0;
    }
    out
}

/// `[n, stride]` rows, `width` columns of them from `first` on, as
/// `[width, n]`.
fn columns(x: &[f32], stride: usize, first: usize, width: usize) -> Vec<f32> {
    let n = x.len() / stride;
    let mut out = vec![0.0f32; width * n];
    for (t, row) in x.chunks_exact(stride).enumerate() {
        for (d, v) in row[first..][..width].iter().enumerate() {
            out[d * n + t] = *v;
        }
    }
    out
}

/// `[heads, n, n]` attention weights from the projected queries, keys and
/// position queries of `n` frames.
fn attention_weights(projected: &[f32], n: usize, s: &Shape, positions: &[f32]) -> Vec<f32> {
    let stride = s.heads * (2 * s.query + s.position);
    let keys: Vec<Vec<f32>> = (0..s.heads)
        .map(|h| columns(projected, stride, (s.heads + h) * s.query, s.query))
        .collect();
    let distances = 2 * n - 1;
    let mut out = vec![0.0f32; s.heads * n * n];
    out.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
        let (h, t) = (i / n, i % n);
        let frame = &projected[t * stride..][..stride];
        let query = &frame[h * s.query..][..s.query];
        for (q, key) in query.iter().zip(keys[h].chunks_exact(n)) {
            tensor::axpy_inplace(row, key, *q);
        }
        let query = &frame[s.heads * 2 * s.query + h * s.position..][..s.position];
        for (d, q) in query.iter().enumerate() {
            // Frame `k` is `k - t` away, stored `n - 1` further on.
            let row_of = (h * s.position + d) * distances + n - 1 - t;
            tensor::axpy_inplace(row, &positions[row_of..][..n], *q);
        }
        tensor::softmax_inplace(row);
    });
    out
}

/// `[n, heads · width]`: the frames of `values` mixed by `weights`.
fn attend(weights: &[f32], values: &[f32], n: usize, heads: usize) -> Vec<f32> {
    let stride = values.len() / n;
    let width = stride / heads;
    let by_channel = columns(values, stride, 0, stride);
    let mut out = vec![0.0f32; values.len()];
    out.par_chunks_mut(stride).enumerate().for_each(|(t, row)| {
        for (c, o) in row.iter_mut().enumerate() {
            let w = &weights[(c / width * n + t) * n..][..n];
            *o = tensor::dot(w, &by_channel[c * n..][..n]);
        }
    });
    out
}

impl Stack {
    fn run(
        &self,
        backend: &dyn Backend,
        x: Vec<f32>,
        frames: usize,
        position_width: usize,
    ) -> Vec<f32> {
        let mut h = match &self.resample {
            Some((weights, _)) => average(&x, self.dim, weights),
            None => x.clone(),
        };
        let positions = relative_positions(frames.div_ceil(self.factor), position_width);
        for l in &self.layers {
            h = l.run(backend, h, &self.shape, &positions, position_width);
        }
        match &self.resample {
            Some((_, scale)) => bypass(&x, &h, scale, self.factor),
            None => h,
        }
    }
}

impl Layer {
    fn run(
        &self,
        backend: &dyn Backend,
        input: Vec<f32>,
        s: &Shape,
        positions: &[f32],
        position_width: usize,
    ) -> Vec<f32> {
        let n = input.len() / self.bypass.len();
        let distances = 2 * n - 1;
        let mut projected = vec![0.0f32; s.heads * s.position * distances];
        projected
            .par_chunks_mut(distances)
            .zip(self.positions.par_chunks(position_width))
            .for_each(|(row, w)| {
                for (v, p) in row.iter_mut().zip(positions.chunks_exact(position_width)) {
                    *v = tensor::dot(w, p);
                }
            });
        let q = nn::apply(backend, &input, n, &self.attention);
        let weights = attention_weights(&q, n, s, &projected);

        let add = |x: &mut Vec<f32>, y: Vec<f32>| tensor::add_inplace(x, &y);
        let attention = |x: &[f32], p: &Pair| {
            let v = nn::apply(backend, x, n, &p.input);
            nn::apply(backend, &attend(&weights, &v, n, s.heads), n, &p.output)
        };
        let mut x = input.clone();
        let y = feed_forward(backend, &x, n, &self.ff[0]);
        add(&mut x, y);
        let y = self.gated(backend, &x, n, &weights[..n * n]);
        add(&mut x, y);
        let y = attention(&x, &self.attend[0]);
        add(&mut x, y);
        let y = self.conv[0].run(backend, &x, n);
        add(&mut x, y);
        let y = feed_forward(backend, &x, n, &self.ff[1]);
        add(&mut x, y);
        x = bypass(&input, &x, &self.bypass_mid, 1);
        let y = attention(&x, &self.attend[1]);
        add(&mut x, y);
        let y = self.conv[1].run(backend, &x, n);
        add(&mut x, y);
        let y = feed_forward(backend, &x, n, &self.ff[2]);
        add(&mut x, y);
        self.norm.run(&mut x);
        bypass(&input, &x, &self.bypass, 1)
    }

    /// One head's attention between a `tanh` gate and a linear one.
    fn gated(&self, backend: &dyn Backend, x: &[f32], n: usize, weights: &[f32]) -> Vec<f32> {
        let p = nn::apply(backend, x, n, &self.gated.input);
        let width = p.len() / n / 3;
        let mut v = vec![0.0f32; n * width];
        v.par_chunks_mut(width)
            .zip(p.par_chunks(3 * width))
            .for_each(|(v, p)| {
                for (i, v) in v.iter_mut().enumerate() {
                    *v = p[i].tanh() * p[width + i];
                }
            });
        let mut y = attend(weights, &v, n, 1);
        y.par_chunks_mut(width)
            .zip(p.par_chunks(3 * width))
            .for_each(|(y, p)| tensor::mul_inplace(y, &p[2 * width..]));
        nn::apply(backend, &y, n, &self.gated.output)
    }
}

impl ConvModule {
    fn run(&self, backend: &dyn Backend, x: &[f32], n: usize) -> Vec<f32> {
        let p = nn::apply(backend, x, n, &self.proj.input);
        let dim = p.len() / n / 2;
        let mut v = vec![0.0f32; n * dim];
        v.par_chunks_mut(dim)
            .zip(p.par_chunks(2 * dim))
            .for_each(|(v, p)| {
                for (i, v) in v.iter_mut().enumerate() {
                    *v = p[i] * tensor::sigmoid(p[dim + i]);
                }
            });
        let kernel = self.first.len() / dim;
        let mut y = self.past.run(&v, kernel / 2);
        let both = self.both.run(&v, kernel / 2);
        y.par_chunks_mut(dim)
            .zip(both.par_chunks(dim))
            .enumerate()
            .for_each(|(t, (y, both))| {
                let left = n - 1 - t;
                for (c, (y, b)) in y.iter_mut().zip(both).enumerate() {
                    let mut scale = 1.0;
                    if t < kernel {
                        scale += self.first[c * kernel + t];
                    }
                    if left < kernel {
                        scale += self.last[c * kernel + kernel - 1 - left];
                    }
                    *y += b * scale;
                }
            });
        swoosh_r(&mut y);
        nn::apply(backend, &y, n, &self.proj.output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::CpuBackend;

    fn close(a: &[f32], b: &[f32], tolerance: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (a, b)) in a.iter().zip(b).enumerate() {
            assert!((a - b).abs() <= tolerance, "{i}: {a} vs {b}");
        }
    }

    fn values(len: usize, salt: f32) -> Vec<f32> {
        (0..len).map(|i| (i as f32 * 0.618 + salt).sin()).collect()
    }

    #[test]
    fn the_activations_are_zero_at_zero_and_linear_far_out() {
        let mut x = vec![0.0, 100.0, -100.0];
        swoosh_r(&mut x);
        close(
            &x,
            &[0.0, 99.0 - 8.0 - 0.313_261_7, 8.0 - 0.313_261_7],
            1e-4,
        );
        let mut x = vec![0.0, 100.0];
        swoosh_l(&mut x);
        close(
            &x,
            &[(-4.0f32).exp().ln_1p() - 0.035, 96.0 - 8.0 - 0.035],
            1e-4,
        );
    }

    #[test]
    fn an_average_repeats_the_last_frame() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        close(&average(&x, 2, &[0.25, 0.75]), &[2.5, 3.5, 5.0, 6.0], 1e-6);
    }

    #[test]
    fn a_bypass_repeats_the_slower_frames() {
        let out = bypass(&[0.0, 0.0, 0.0], &[2.0, 4.0], &[0.5], 2);
        close(&out, &[1.0, 1.0, 2.0], 0.0);
    }

    #[test]
    fn positions_are_even_in_cosine_and_odd_in_sine() {
        let (n, width) = (5, 8);
        let p = relative_positions(n, width);
        assert_eq!(p.len(), 9 * width);
        for d in 1..n {
            let (a, b) = (&p[(4 + d) * width..], &p[(4 - d) * width..]);
            for k in 0..width / 2 - 1 {
                assert!((a[2 * k] - b[2 * k]).abs() < 1e-6);
                assert!((a[2 * k + 1] + b[2 * k + 1]).abs() < 1e-6);
            }
            assert_eq!(a[width - 1], 1.0);
        }
    }

    #[test]
    fn attention_matches_a_row_by_row_reference() {
        let s = Shape {
            heads: 2,
            query: 3,
            position: 2,
            value: 4,
        };
        let (n, stride) = (5, 2 * 8);
        let projected = values(n * stride, 0.3);
        let positions = values(s.heads * s.position * (2 * n - 1), 1.7);
        let weights = attention_weights(&projected, n, &s, &positions);
        let v = values(n * s.heads * s.value, 2.9);
        let out = attend(&weights, &v, n, s.heads);
        for h in 0..s.heads {
            for t in 0..n {
                let mut row: Vec<f32> = (0..n)
                    .map(|k| {
                        let q = |d: usize| projected[t * stride + h * 3 + d];
                        let key = |d: usize| projected[k * stride + 6 + h * 3 + d];
                        let p = |d: usize| projected[t * stride + 12 + h * 2 + d];
                        let far = |d: usize| positions[(h * 2 + d) * 9 + n - 1 + k - t];
                        (0..3).map(|d| q(d) * key(d)).sum::<f32>()
                            + (0..2).map(|d| p(d) * far(d)).sum::<f32>()
                    })
                    .collect();
                tensor::softmax_inplace(&mut row);
                close(&weights[(h * n + t) * n..][..n], &row, 1e-6);
                for c in 0..4 {
                    let want: f32 = (0..n).map(|k| row[k] * v[k * 8 + h * 4 + c]).sum();
                    assert!((out[t * 8 + h * 4 + c] - want).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn the_past_branch_never_looks_ahead() {
        let conv = Depthwise {
            // Taps two and one frames back, and the frame itself.
            w: vec![100.0, 10.0, 1.0],
            b: vec![0.0],
        };
        close(&conv.run(&[1.0, 2.0, 3.0], 2), &[1.0, 12.0, 123.0], 0.0);
        close(&conv.run(&[1.0, 2.0, 3.0], 1), &[12.0, 123.0, 230.0], 0.0);
    }

    #[test]
    fn a_convolution_matches_a_direct_sum() {
        let (frames, bins, inputs, outputs) = (7, 6, 2, 3);
        let w = values(outputs * inputs * 9, 0.4);
        let x = values(frames * bins * inputs, 1.1);
        for (stride, pad) in [((1, 1), 1), ((2, 2), 0), ((1, 2), 0)] {
            let conv = Conv2d {
                w: QuantMatrix::from_f32_rows(w.clone(), inputs * 9, outputs),
                b: vec![0.1, 0.2, 0.3],
                inputs,
                stride,
                pad,
            };
            let (y, after, across) = conv.run(&CpuBackend, &x, frames, bins);
            assert_eq!(after, (frames - 3) / stride.0 + 1);
            for t in 0..after {
                for f in 0..across {
                    for o in 0..outputs {
                        let mut want = conv.b[o];
                        for i in 0..inputs {
                            for kt in 0..3 {
                                for kf in 0..3 {
                                    let bin = (f * stride.1 + kf) as isize - pad as isize;
                                    if (0..bins as isize).contains(&bin) {
                                        let from = (t * stride.0 + kt) * bins + bin as usize;
                                        want += w[(o * inputs + i) * 9 + kt * 3 + kf]
                                            * x[from * inputs + i];
                                    }
                                }
                            }
                        }
                        let got = y[(t * across + f) * outputs + o];
                        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
                    }
                }
            }
        }
    }
}
