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

//! NemoChonk (`general.architecture = "nemochonk"`, e.g.
//! `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`).
//!
//! A hybrid decoder built from four parts, each declared per block by the
//! file's own arrays:
//!
//! - **A mixer**: a gated delta *product* where `attention.head_count_kv`
//!   is zero, and an unrotated multi-query attention with a lightning
//!   indexer where it is not.
//! - **An optional FFN**: a dense two-matrix squared-ReLU FFN where
//!   `feed_forward_length` is nonzero, a latent mixture of experts where
//!   `expert_feed_forward_length` is, and nothing where both are zero.
//! - **Static hyper-connections.** The residual is `hyper_connection.count`
//!   parallel streams, every one seeded with the token embedding. A
//!   sub-layer *reads* a fixed weighted sum of the streams (then its
//!   RMSNorm) and *writes* back `stream[i] = Σₖ mix[i][k]·stream[k] +
//!   w[i]·out` — fixed per-layer weights, no Sinkhorn, nothing computed
//!   from the hidden state (unlike [`hyper`](super::hyper)'s mHC). The
//!   head reads the streams with `hc_head_read`.
//!
//! What is invisible in the tensor shapes:
//!
//! - **The delta product runs three Householder sub-steps a token.**
//!   `attn_k`/`attn_v`/`ssm_beta` carry three keys, values and betas per
//!   head; the state decays only before the first sub-step and is read by
//!   the query only after the last. The output scale is `1/sqrt(key
//!   width)`, and the gate is applied *before* the per-head RMSNorm.
//! - **The MoE router reads a different stream sum** (`hc_moe_read` then
//!   `ffn_pre_exp_norm`) taken *before* the attention writes back, while
//!   the shared expert reads the FFN's own read. Routed experts run in the
//!   `moe_latent_size`-wide space, their weighted sum is RMSNormed
//!   (`ffn_routed_norm`) before `ffn_latent_up`.
//! - **Squared ReLU is clamped**: `relu(16·tanh(x/16))²`, on the dense FFN,
//!   the shared expert and every routed expert alike.
//! - **No rotary anywhere**, and the indexer only changes anything once a
//!   query sees more than `attention.indexer.top_k` positions.
//!
//! Transcribed from upstream `llama.cpp`'s `src/models/nemochonk.cpp`. The
//! multi-token-prediction head ships as a separate `mtp-*.gguf` and the
//! vision tower as `mmproj-*.gguf`; neither is this.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::Arc;

use super::indexer::{Indexer, IndexerShape};
use super::{DecodeRow, ExpertRouting, ModelForward, MtpHead, MtpStep, Seqs};
use crate::engine::backend::vulkan::stream_chain::{
    ChainFfn, ChainLayer, ChainMixer, ChainMoe, ChainRow, GatedProduct, MAX_ROWS, StreamChain,
    StreamWeights,
};
use crate::engine::backend::{Backend, CpuBackend, MatmulOp};
use crate::engine::decode_stages::{self, Stage};
use crate::engine::kv_cache::{KvCache, LayerCache, RecurrentSpec};
use crate::engine::loader::{ExpertQuantMatrix, LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::moe_stats;
use crate::engine::tensor;

/// `relu_clamp`: the bound of the `tanh` soft clamp in front of every
/// squared ReLU here. Fixed by the architecture, not in the file.
const RELU_CLAMP: f32 = 16.0;

/// The epsilon of the delta product's query/key L2 norm.
const L2_EPS: f32 = 1e-6;

/// One sub-layer's stream weights: what it reads, and how it writes back.
struct HcPair {
    /// `[count]` — the weighted sum the sub-layer reads.
    read: Vec<f32>,
    /// `[count]` — the weight each stream gives the sub-layer's output.
    write: Vec<f32>,
    /// `[count, count]` row-major: `new[i] = Σₖ mix[i * count + k] * old[k]`.
    mix: Vec<f32>,
}

/// A gated delta product mixer.
struct GdpLayer {
    /// `[n_embd, n_head * key]`.
    wq: QuantMatrix,
    /// `[n_embd, steps * n_head * key]`.
    wk: QuantMatrix,
    /// `[n_embd, steps * n_head * value]`.
    wv: QuantMatrix,
    /// `[n_embd, n_head * value]` — the output gate.
    wg: QuantMatrix,
    /// `[n_embd, n_head]` — the decay's input.
    alpha: QuantMatrix,
    /// `[n_embd, steps * n_head]`.
    beta: QuantMatrix,
    /// `[channels, d_conv]` channel-major, no bias.
    conv1d: Vec<f32>,
    /// `[n_head]`, negative: the decay rate.
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    /// `[n_head * value]`.
    norm: Vec<f32>,
    wo: QuantMatrix,
    cache_index: usize,
}

/// The unrotated multi-query attention, with its lightning indexer.
struct AttnLayer {
    wq: QuantMatrix,
    wk: QuantMatrix,
    wv: QuantMatrix,
    wo: QuantMatrix,
    n_head_kv: usize,
    indexer: Indexer,
    cache_index: usize,
}

impl AttnLayer {
    /// Block `i`'s attention, its rows at `slots.0` of the cache and its
    /// indexer's keys at `slots.1`.
    fn load(
        loaded: &LoadedModel,
        i: usize,
        config: &ModelConfig,
        n_head_kv: usize,
        indexer: &IndexerShape,
        slots: (usize, usize),
    ) -> Result<Self> {
        let mat = |s: &str| block_matrix(loaded, i, s);
        let wq = mat("attn_q.weight")?;
        anyhow::ensure!(
            wq.out_dim == config.n_head * config.head_dim,
            "blk.{i}.attn_q.weight is {} wide, not {} heads of {}",
            wq.out_dim,
            config.n_head,
            config.head_dim
        );
        Ok(Self {
            wq,
            wk: mat("attn_k.weight")?,
            wv: mat("attn_v.weight")?,
            wo: mat("attn_output.weight")?,
            n_head_kv,
            indexer: Indexer::load(loaded, i, None, indexer, slots.1, 0)?,
            cache_index: slots.0,
        })
    }
}

impl MoeLayer {
    /// Block `i`'s mixture; `moe_read` is the router's stream weights, empty
    /// for a block with no streams to read.
    fn load(loaded: &LoadedModel, i: usize, moe_read: Vec<f32>) -> Result<Self> {
        let mat = |s: &str| block_matrix(loaded, i, s);
        let get = |s: &str| block_vector(loaded, i, s);
        let n_expert = loaded.metadata_u64("expert_count").unwrap_or(0) as usize;
        let n_latent = loaded.metadata_u64("moe_latent_size").unwrap_or(0) as usize;
        let up_exps = loaded.expert_matrix(&format!("blk.{i}.ffn_up_exps.weight"))?;
        let gate_inp = mat("ffn_gate_inp.weight")?;
        anyhow::ensure!(
            up_exps.n_expert == n_expert && gate_inp.out_dim == n_expert,
            "blk.{i}'s experts ({}) and router ({}) disagree with expert_count ({n_expert})",
            up_exps.n_expert,
            gate_inp.out_dim
        );
        let latent_down = mat("ffn_latent_down.weight")?;
        anyhow::ensure!(
            latent_down.out_dim == n_latent,
            "blk.{i}.ffn_latent_down.weight is {} wide, not moe_latent_size ({n_latent})",
            latent_down.out_dim
        );
        Ok(Self {
            moe_read,
            pre_exp_norm: get("ffn_pre_exp_norm.weight")?,
            gate_inp,
            exp_probs_b: get("exp_probs_b.bias")?,
            latent_down,
            latent_up: mat("ffn_latent_up.weight")?,
            routed_norm: get("ffn_routed_norm.weight")?,
            up_exps,
            down_exps: loaded.expert_matrix(&format!("blk.{i}.ffn_down_exps.weight"))?,
            up_shexp: mat("ffn_up_shexp.weight")?,
            down_shexp: mat("ffn_down_shexp.weight")?,
        })
    }
}

fn block_vector(loaded: &LoadedModel, i: usize, name: &str) -> Result<Vec<f32>> {
    let name = format!("blk.{i}.{name}");
    Ok(loaded
        .tensor(&name)
        .with_context(|| format!("loading {name}"))?
        .0)
}

fn block_matrix(loaded: &LoadedModel, i: usize, name: &str) -> Result<QuantMatrix> {
    let name = format!("blk.{i}.{name}");
    loaded
        .matrix(&name)
        .with_context(|| format!("loading {name}"))
}

enum Mixer {
    Gdp(GdpLayer),
    Attn(AttnLayer),
}

/// The latent mixture of experts plus its full-width shared expert.
struct MoeLayer {
    /// `hc_moe_read` — the router's own read, taken before the mixer
    /// writes back.
    moe_read: Vec<f32>,
    pre_exp_norm: Vec<f32>,
    gate_inp: QuantMatrix,
    exp_probs_b: Vec<f32>,
    latent_down: QuantMatrix,
    latent_up: QuantMatrix,
    routed_norm: Vec<f32>,
    up_exps: ExpertQuantMatrix,
    down_exps: ExpertQuantMatrix,
    up_shexp: QuantMatrix,
    down_shexp: QuantMatrix,
}

enum Ffn {
    Dense { up: QuantMatrix, down: QuantMatrix },
    Moe(Box<MoeLayer>),
}

struct Block {
    attn_norm: Vec<f32>,
    attn_hc: HcPair,
    mixer: Mixer,
    /// The FFN, its norm and its stream weights; `None` on a block that is
    /// a mixer alone.
    ffn: Option<(Vec<f32>, HcPair, Ffn)>,
}

/// The delta product's widths.
#[derive(Clone, Copy)]
struct GdpShape {
    n_head: usize,
    /// Key (and query) width per head — `ssm.state_size`.
    key: usize,
    /// Value width per head — `ssm.inner_size / ssm.group_count`.
    value: usize,
    /// Householder sub-steps a token.
    steps: usize,
    d_conv: usize,
}

impl GdpShape {
    /// The convolved channels: the query, then every sub-step's keys, then
    /// every sub-step's values.
    fn channels(&self) -> usize {
        self.n_head * (self.key + self.steps * (self.key + self.value))
    }

    fn inner(&self) -> usize {
        self.n_head * self.value
    }
}

/// What a block's attention and mixture of experts read besides their own
/// weights: the trunk's, and the draft head's (`NemoChonkHead`).
struct Parts {
    n_head: usize,
    head_dim: usize,
    rms_eps: f32,
    indexer: IndexerShape,
    routing: ExpertRouting,
}

pub struct NemoChonkModel {
    /// The devices its blocks and head were placed on, each once.
    devices: Vec<usize>,
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    head_read: Vec<f32>,
    output_weight: QuantMatrix,
    n_stream: usize,
    gdp: GdpShape,
    parts: Parts,
    blocks: Vec<Block>,
    n_attn: usize,
}

impl NemoChonkModel {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let config = loaded.config.clone();
        let n_layer = config
            .n_layer
            .checked_sub(loaded.metadata_u64("nextn_predict_layers").unwrap_or(0) as usize)
            .filter(|&n| n > 0)
            .context("nextn_predict_layers is not smaller than block_count")?;
        anyhow::ensure!(
            !loaded.has_tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight"))
                || loaded.has_tensor("output_norm.weight"),
            "this is a NemoChonk multi-token-prediction head, not a model: load the trunk"
        );

        let n_stream = loaded
            .metadata_u64("hyper_connection.count")
            .context("missing hyper_connection.count")? as usize;
        anyhow::ensure!(n_stream > 0, "hyper_connection.count must be nonzero");

        let need = |key: &str| -> Result<usize> {
            Ok(loaded
                .metadata_u64(key)
                .with_context(|| format!("missing {key}"))? as usize)
        };
        let key = need("ssm.state_size")?;
        let n_gdp_head = need("ssm.group_count")?;
        let d_inner = need("ssm.inner_size")?;
        let d_conv = need("ssm.conv_kernel")?;
        anyhow::ensure!(
            key > 0 && n_gdp_head > 0 && d_conv > 0 && d_inner.is_multiple_of(n_gdp_head),
            "ssm.inner_size ({d_inner}) must be a nonzero multiple of ssm.group_count ({n_gdp_head})"
        );
        anyhow::ensure!(
            need("ssm.time_step_rank")? == n_gdp_head,
            "ssm.time_step_rank must equal ssm.group_count"
        );
        let value = d_inner / n_gdp_head;
        anyhow::ensure!(
            value <= key,
            "the delta product's value width ({value}) exceeds its key width ({key})"
        );

        match loaded.metadata_string("router_bias_space").as_deref() {
            None | Some("score") => {}
            Some(other) => {
                anyhow::bail!("router_bias_space \"{other}\" is not supported: only \"score\" is")
            }
        }
        let routing = ExpertRouting::from_gguf(loaded)?;
        anyhow::ensure!(
            matches!(routing.gating, super::ExpertGating::Sigmoid),
            "NemoChonk routes with a sigmoid (expert_gating_func 2)"
        );
        anyhow::ensure!(
            loaded.metadata_u64("expert_shared_count").unwrap_or(1) == 1,
            "NemoChonk has exactly one shared expert"
        );
        let n_ff = loaded
            .metadata_array_u64("feed_forward_length")
            .context("missing per-layer feed_forward_length")?;
        let n_ff_exp = loaded
            .metadata_array_u64("expert_feed_forward_length")
            .context("missing per-layer expert_feed_forward_length")?;
        let n_head_kv = loaded
            .metadata_array_u64("attention.head_count_kv")
            .context("missing per-layer attention.head_count_kv")?;
        anyhow::ensure!(
            n_ff.len() >= n_layer && n_ff_exp.len() >= n_layer && n_head_kv.len() >= n_layer,
            "the per-layer arrays must cover all {n_layer} trunk blocks"
        );

        let indexer = IndexerShape::from_gguf(loaded, None)?;
        anyhow::ensure!(indexer.top_k > 0, "attention.indexer.top_k must be nonzero");

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let output_weight = if loaded.has_tensor("output.weight") {
            loaded.matrix("output.weight")?
        } else {
            tok_embeddings.clone()
        };
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        let head_read = stream_vector(loaded, "hc_head_read.weight", n_stream)?;

        let n_attn = n_head_kv[..n_layer].iter().filter(|&&n| n != 0).count();
        anyhow::ensure!(n_attn > 0, "no attention blocks in attention.head_count_kv");

        let mut steps = 0usize;
        let mut blocks = Vec::with_capacity(n_layer);
        let (mut attn_index, mut gdp_index) = (0usize, 0usize);
        for i in 0..n_layer {
            let name = |s: &str| format!("blk.{i}.{s}");
            let get = |s: &str| block_vector(loaded, i, s);
            let mat = |s: &str| block_matrix(loaded, i, s);
            let pair = |kind: &str| -> Result<HcPair> {
                Ok(HcPair {
                    read: stream_vector(
                        loaded,
                        &name(&format!("hc_{kind}_read.weight")),
                        n_stream,
                    )?,
                    write: stream_vector(
                        loaded,
                        &name(&format!("hc_{kind}_write.weight")),
                        n_stream,
                    )?,
                    mix: {
                        let mix = get(&format!("hc_{kind}_mix.weight"))?;
                        anyhow::ensure!(
                            mix.len() == n_stream * n_stream,
                            "{} has {} values, not {n_stream}²",
                            name(&format!("hc_{kind}_mix.weight")),
                            mix.len()
                        );
                        mix
                    },
                })
            };

            let mixer = if n_head_kv[i] == 0 {
                let wq = mat("attn_q.weight")?;
                let wk = mat("attn_k.weight")?;
                anyhow::ensure!(
                    wq.out_dim == n_gdp_head * key
                        && wk.out_dim % (n_gdp_head * key) == 0
                        && wk.out_dim > 0,
                    "blk.{i}'s delta product query/key widths ({}, {}) do not match \
                     {n_gdp_head} heads of {key}",
                    wq.out_dim,
                    wk.out_dim
                );
                let r = wk.out_dim / (n_gdp_head * key);
                anyhow::ensure!(steps == 0 || steps == r, "blk.{i} changes the step count");
                steps = r;
                let wv = mat("attn_v.weight")?;
                let beta = mat("ssm_beta.weight")?;
                anyhow::ensure!(
                    wv.out_dim == r * d_inner && beta.out_dim == r * n_gdp_head,
                    "blk.{i}'s values ({}) and betas ({}) are not {r} steps",
                    wv.out_dim,
                    beta.out_dim
                );
                let shape = GdpShape {
                    n_head: n_gdp_head,
                    key,
                    value,
                    steps: r,
                    d_conv,
                };
                let conv1d = get("ssm_conv1d.weight")?;
                anyhow::ensure!(
                    conv1d.len() == shape.channels() * d_conv,
                    "blk.{i}.ssm_conv1d.weight has {} values, expected {}",
                    conv1d.len(),
                    shape.channels() * d_conv
                );
                let cache_index = gdp_index;
                gdp_index += 1;
                Mixer::Gdp(GdpLayer {
                    wq,
                    wk,
                    wv,
                    wg: mat("attn_gate.weight")?,
                    alpha: mat("ssm_alpha.weight")?,
                    beta,
                    conv1d,
                    a: get("ssm_a.weight")
                        .or_else(|_| get("ssm_a"))
                        .context("loading ssm_a")?,
                    dt_bias: get("ssm_dt.bias")?,
                    norm: get("ssm_norm.weight")?,
                    wo: mat("attn_output.weight")?,
                    cache_index,
                })
            } else {
                let cache_index = attn_index;
                attn_index += 1;
                Mixer::Attn(AttnLayer::load(
                    loaded,
                    i,
                    &config,
                    n_head_kv[i] as usize,
                    &indexer,
                    (cache_index, n_attn + cache_index),
                )?)
            };

            let ffn = if n_ff_exp[i] != 0 {
                Some((
                    get("ffn_norm.weight")?,
                    pair("ffn")?,
                    Ffn::Moe(Box::new(MoeLayer::load(
                        loaded,
                        i,
                        stream_vector(loaded, &name("hc_moe_read.weight"), n_stream)?,
                    )?)),
                ))
            } else if n_ff[i] != 0 {
                Some((
                    get("ffn_norm.weight")?,
                    pair("ffn")?,
                    Ffn::Dense {
                        up: mat("ffn_up.weight")?,
                        down: mat("ffn_down.weight")?,
                    },
                ))
            } else {
                None
            };

            blocks.push(Block {
                attn_norm: get("attn_norm.weight")?,
                attn_hc: pair("attn")?,
                mixer,
                ffn,
            });
        }

        let mut devices: Vec<usize> = blocks
            .iter()
            .map(|b| match &b.mixer {
                Mixer::Gdp(l) => l.wo.device(),
                Mixer::Attn(l) => l.wo.device(),
            })
            .chain([output_weight.device()])
            .collect();
        devices.sort_unstable();
        devices.dedup();

        // The grouped expert path's streaming region, reserved at load on
        // the first card holding any of the model — without it a wide batch
        // walks the groups one by one.
        if let Some(card) = devices.iter().find_map(|&d| backend.as_wgpu_on(d)) {
            super::reserve_expert_region(
                card,
                blocks.iter().flat_map(|b| match &b.ffn {
                    Some((_, _, Ffn::Moe(moe))) => vec![
                        moe.up_exps.stack_matrix().raw_bytes().len() as u64,
                        moe.down_exps.stack_matrix().raw_bytes().len() as u64,
                    ],
                    _ => Vec::new(),
                }),
            );
        }

        Ok(Self {
            devices,
            parts: Parts {
                n_head: config.n_head,
                head_dim: config.head_dim,
                rms_eps: config.rms_eps,
                indexer,
                routing,
            },
            config,
            backend,
            tok_embeddings,
            output_norm,
            head_read,
            output_weight,
            n_stream,
            gdp: GdpShape {
                n_head: n_gdp_head,
                key,
                value,
                steps: steps.max(1),
                d_conv,
            },
            blocks,
            n_attn,
        })
    }

    /// The streams for `tokens`: every one of `n_stream` a copy of the
    /// token's embedding, laid out `[token][stream][n_embd]`.
    fn seed_streams(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_embd = self.config.n_embd;
        let width = self.n_stream * n_embd;
        let mut streams = vec![0f32; tokens.len() * width];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            let row = self.tok_embeddings.row(tok);
            for s in 0..self.n_stream {
                streams[t * width + s * n_embd..][..n_embd].copy_from_slice(&row);
            }
        }
        Ok(streams)
    }

    /// `rmsnorm(Σₛ read[s]·stream[s]) * norm`, per token, into `out`.
    fn read_into(
        &self,
        out: &mut Vec<f32>,
        streams: &[f32],
        read: &[f32],
        norm: &[f32],
        n_tokens: usize,
    ) {
        let n_embd = self.config.n_embd;
        let width = self.n_stream * n_embd;
        out.clear();
        out.resize(n_tokens * n_embd, 0.0);
        let one = |(dst, src): (&mut [f32], &[f32])| {
            for (s, &w) in read.iter().enumerate() {
                tensor::axpy_inplace(dst, &src[s * n_embd..(s + 1) * n_embd], w);
            }
            tensor::rmsnorm_inplace(dst, norm, 1, n_embd, self.parts.rms_eps);
        };
        if n_tokens >= PAR_TOKENS {
            out.par_chunks_mut(n_embd)
                .zip(streams.par_chunks(width))
                .for_each(one);
        } else {
            out.chunks_mut(n_embd)
                .zip(streams.chunks(width))
                .for_each(one);
        }
    }

    /// `stream[i] ← Σₖ mix[i][k]·stream[k] + write[i]·update`, per token.
    fn write(&self, streams: &mut [f32], hc: &HcPair, update: &[f32]) {
        let n_embd = self.config.n_embd;
        let n = self.n_stream;
        let width = n * n_embd;
        let one = |(row, u): (&mut [f32], &[f32])| {
            let old = row.to_vec();
            for i in 0..n {
                let dst = &mut row[i * n_embd..(i + 1) * n_embd];
                for (j, d) in dst.iter_mut().enumerate() {
                    let mut v = hc.write[i] * u[j];
                    for k in 0..n {
                        v += hc.mix[i * n + k] * old[k * n_embd + j];
                    }
                    *d = v;
                }
            }
        };
        if update.len() / n_embd >= PAR_TOKENS {
            streams
                .par_chunks_mut(width)
                .zip(update.par_chunks(n_embd))
                .for_each(one);
        } else {
            streams
                .chunks_mut(width)
                .zip(update.chunks(n_embd))
                .for_each(one);
        }
    }

    /// Every block over `tokens`, returning the streams as the last block
    /// leaves them.
    fn run_layers(&self, seqs: &mut Seqs<'_, '_>, tokens: &[u32], slot: usize) -> Result<Vec<f32>> {
        let n_tokens = tokens.len();
        let mut streams = decode_stages::scope(Stage::Embed, || self.seed_streams(tokens))?;
        let decode = crate::engine::backend::DecodeKernels::for_batch(
            self.backend.as_ref(),
            seqs.is_batch(),
        );
        let backend: &dyn Backend = &decode;

        let mut cur = Vec::new();
        let mut shortcut = Vec::new();
        let mut out = Vec::new();
        // A narrow pass keeps its streams on a device for as long as
        // consecutive blocks are there.
        let rows: Vec<ChainRow> = runs(seqs, n_tokens)
            .into_iter()
            .flat_map(|(start, len)| (0..len).map(move |index| (start + index, index)))
            .map(|(t, index)| ChainRow {
                slot: seqs.slot(t).unwrap_or(slot),
                index,
            })
            .collect();
        let mut chain: Option<StreamChain<'_>> = None;
        for block in &self.blocks {
            let spec = (n_tokens <= MAX_ROWS).then(|| self.chain_layer(block));
            let device = spec.as_ref().and_then(|l| {
                decode
                    .as_wgpu_on(l.wo.device())
                    .filter(|vk| vk.chains_streams(l))
            });
            if let Some(held) = chain.take_if(|c| !device.is_some_and(|vk| c.is_on(vk))) {
                streams = held.finish();
            }
            if let (Some(vk), Some(layer)) = (device, &spec) {
                let chain = chain.get_or_insert_with(|| StreamChain::start(vk, &rows, &streams));
                self.chain_block(backend, chain, layer, block, seqs, n_tokens);
                continue;
            }
            self.read_into(
                &mut cur,
                &streams,
                &block.attn_hc.read,
                &block.attn_norm,
                n_tokens,
            );
            // The router's read comes from the streams before the mixer
            // writes back.
            if let Some((_, _, Ffn::Moe(moe))) = &block.ffn {
                self.read_into(
                    &mut shortcut,
                    &streams,
                    &moe.moe_read,
                    &moe.pre_exp_norm,
                    n_tokens,
                );
            }
            match &block.mixer {
                Mixer::Gdp(l) => self.gdp_block_into(backend, l, seqs, &cur, &mut out, n_tokens),
                Mixer::Attn(l) => self
                    .parts
                    .attn_block_into(backend, l, seqs, &cur, &mut out, n_tokens, 0)?,
            }
            self.write(&mut streams, &block.attn_hc, &out);

            if let Some((norm, hc, ffn)) = &block.ffn {
                self.read_into(&mut cur, &streams, &hc.read, norm, n_tokens);
                out = match ffn {
                    Ffn::Dense { up, down } => decode_stages::scope(Stage::FfnShared, || {
                        let mut h = super::matmul_host_fallback(backend, &cur, n_tokens, up);
                        clamped_relu_squared(&mut h);
                        super::matmul_host_fallback(backend, &h, n_tokens, down)
                    }),
                    Ffn::Moe(moe) => self
                        .parts
                        .moe_block(backend, moe, &cur, &shortcut, n_tokens),
                };
                self.write(&mut streams, hc, &out);
            }
        }
        if let Some(chain) = chain {
            streams = chain.finish();
        }
        Ok(streams)
    }

    /// `block` as the device's stream chain takes it.
    fn chain_layer<'a>(&'a self, block: &'a Block) -> ChainLayer<'a> {
        fn streams(hc: &HcPair) -> StreamWeights<'_> {
            StreamWeights {
                read: &hc.read,
                write: &hc.write,
                mix: &hc.mix,
            }
        }
        let (mixer, wo) = match &block.mixer {
            Mixer::Gdp(l) => (
                ChainMixer::Product(GatedProduct {
                    n_head: self.gdp.n_head,
                    key: self.gdp.key,
                    value: self.gdp.value,
                    steps: self.gdp.steps,
                    d_conv: self.gdp.d_conv,
                    l2_eps: L2_EPS,
                    wq: &l.wq,
                    wk: &l.wk,
                    wv: &l.wv,
                    wg: &l.wg,
                    beta: &l.beta,
                    alpha: &l.alpha,
                    conv1d: &l.conv1d,
                    dt_bias: &l.dt_bias,
                    a: &l.a,
                    norm: &l.norm,
                }),
                &l.wo,
            ),
            Mixer::Attn(l) => (
                ChainMixer::Attention {
                    wq: &l.wq,
                    wk: &l.wk,
                    wv: &l.wv,
                },
                &l.wo,
            ),
        };
        ChainLayer {
            eps: self.parts.rms_eps,
            relu_clamp: RELU_CLAMP,
            norm: &block.attn_norm,
            streams: streams(&block.attn_hc),
            mixer,
            wo,
            ffn: block.ffn.as_ref().map(|(norm, hc, ffn)| {
                let (up, down, moe) = match ffn {
                    Ffn::Dense { up, down } => (up, down, None),
                    Ffn::Moe(m) => (
                        &m.up_shexp,
                        &m.down_shexp,
                        Some(ChainMoe {
                            read: &m.moe_read,
                            norm: &m.pre_exp_norm,
                            gate_inp: &m.gate_inp,
                            latent_down: &m.latent_down,
                            latent_up: &m.latent_up,
                        }),
                    ),
                };
                ChainFfn {
                    norm,
                    streams: streams(hc),
                    up,
                    down,
                    moe,
                }
            }),
        }
    }

    /// One block of a narrow pass on the chain's device, the host attending and
    /// evaluating the routed experts.
    fn chain_block(
        &self,
        backend: &dyn Backend,
        chain: &mut StreamChain<'_>,
        layer: &ChainLayer<'_>,
        block: &Block,
        seqs: &mut Seqs<'_, '_>,
        n_tokens: usize,
    ) {
        let routed = match &block.mixer {
            Mixer::Gdp(l) => {
                for (start, len) in runs(seqs, n_tokens) {
                    let state = &mut seqs.cache(start).recurrent[l.cache_index];
                    let keep = len > 1 && state.keeps_rows();
                    for t in start..start + len {
                        chain.product_row(layer, t, state.device_step(), len, keep);
                    }
                }
                chain.finish_products(layer)
            }
            Mixer::Attn(l) => {
                let p = chain.project_attention(layer);
                let attended =
                    self.parts
                        .attend(backend, l, seqs, &p.x, [&p.q, &p.k, &p.v], n_tokens, 0);
                chain.finish_attention(layer, &attended);
                p.routed
            }
        };
        if let (Some(routed), Some((_, _, Ffn::Moe(moe)))) = (routed, &block.ffn) {
            let sum = self
                .parts
                .routed_sum(backend, moe, &routed.logits, &routed.latent, n_tokens);
            chain.finish_moe(layer, &sum);
        }
    }

    /// The head's read of the last `n_rows` tokens' streams: what the output
    /// projection reads, and what a draft head does (`mtp_state_width`).
    fn final_rows(&self, streams: &[f32], n_rows: usize) -> Vec<f32> {
        let width = self.n_stream * self.config.n_embd;
        let tail = &streams[streams.len() - n_rows * width..];
        let mut x = Vec::new();
        self.read_into(&mut x, tail, &self.head_read, &self.output_norm, n_rows);
        x
    }

    /// The output projection over the last `n_rows` of `rows`.
    fn project_rows(&self, rows: &[f32], n_rows: usize) -> Vec<f32> {
        let tail = &rows[rows.len() - n_rows * self.config.n_embd..];
        crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), n_rows > 1).matmul(
            tail,
            n_rows,
            &self.output_weight,
        )
    }

    /// The last `n_rows` tokens' logits, flat.
    fn head_rows(&self, streams: &[f32], n_rows: usize) -> Vec<f32> {
        self.project_rows(&self.final_rows(streams, n_rows), n_rows)
    }

    /// One sequence's pass with every row's state: the last `n_logits` rows'
    /// logits, flat, and all rows' states.
    fn forward_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
        n_logits: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _clock = super::hold_clocks_for_mixture(self.backend.as_ref(), &self.devices);
        let streams = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens, slot_id)?;
        Ok(decode_stages::scope(Stage::Head, || {
            let states = self.final_rows(&streams, tokens.len());
            (self.project_rows(&states, n_logits), states)
        }))
    }

    /// The gated delta product: one projection per matrix for the whole
    /// pass, then the sequential recurrence per head, then gate, norm and
    /// output projection over every token at once.
    fn gdp_block_into(
        &self,
        backend: &dyn Backend,
        layer: &GdpLayer,
        seqs: &mut Seqs<'_, '_>,
        x: &[f32],
        out: &mut Vec<f32>,
        n_tokens: usize,
    ) {
        let shape = self.gdp;
        let (h, dk, dv, r) = (shape.n_head, shape.key, shape.value, shape.steps);
        let channels = shape.channels();
        let inner = shape.inner();

        let proj = decode_stages::scope(Stage::RecurrentProject, || {
            backend.matmul_batch(&[
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.wq,
                },
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.wk,
                },
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.wv,
                },
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.wg,
                },
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.alpha,
                },
                MatmulOp {
                    x,
                    n_tokens,
                    w: &layer.beta,
                },
            ])
        });
        let (q, k, v, gate, alpha, beta) =
            (&proj[0], &proj[1], &proj[2], &proj[3], &proj[4], &proj[5]);
        let (wq, wk, wv) = (h * dk, r * h * dk, r * inner);
        let mut mixed = vec![0f32; n_tokens * channels];
        for t in 0..n_tokens {
            let row = &mut mixed[t * channels..(t + 1) * channels];
            row[..wq].copy_from_slice(&q[t * wq..(t + 1) * wq]);
            row[wq..wq + wk].copy_from_slice(&k[t * wk..(t + 1) * wk]);
            row[wq + wk..].copy_from_slice(&v[t * wv..(t + 1) * wv]);
        }

        let mut ys = vec![0f32; n_tokens * inner];
        decode_stages::scope(Stage::RecurrentDelta, || {
            // Each run is a span of tokens sharing one sequence's state.
            // A verify's rows go one at a time, the state behind each kept.
            let spans: Vec<(usize, usize, bool)> = runs(seqs, n_tokens)
                .into_iter()
                .flat_map(|(start, len)| {
                    let keeps =
                        len > 1 && seqs.cache(start).recurrent[layer.cache_index].keeps_rows();
                    let width = if keeps { 1 } else { len };
                    (0..len / width).map(move |i| (start + i * width, width, keeps))
                })
                .collect();
            for (start, len, keeps) in spans {
                let state = &mut seqs.cache(start).recurrent[layer.cache_index];
                let mut conv = state.conv_sequence(
                    &mixed[start * channels..(start + len) * channels],
                    len,
                    &layer.conv1d,
                );
                conv.par_chunks_mut(channels).for_each(|row| {
                    for c in row.iter_mut() {
                        *c = tensor::silu(*c);
                    }
                    for qk in row[..wq + wk].chunks_mut(dk) {
                        gdn_l2_norm(qk);
                    }
                });
                let betas: Vec<f32> = beta[start * r * h..(start + len) * r * h]
                    .iter()
                    .map(|&b| tensor::sigmoid(b))
                    .collect();
                let decays: Vec<f32> = (0..len * h)
                    .map(|i| {
                        let head = i % h;
                        let g = tensor::softplus(alpha[start * h + i] + layer.dt_bias[head])
                            * layer.a[head];
                        g.exp()
                    })
                    .collect();
                let scale = 1.0 / (dk as f32).sqrt();
                let (states, size) = state.delta_states_mut();
                let per_head: Vec<Vec<f32>> = states
                    .par_chunks_mut(size)
                    .enumerate()
                    .map(|(head, s)| {
                        let mut y = vec![0f32; len * dv];
                        for t in 0..len {
                            let row = &conv[t * channels..(t + 1) * channels];
                            let q = &row[head * dk..(head + 1) * dk];
                            for step in 0..r {
                                let kk = &row[wq + (step * h + head) * dk..][..dk];
                                let vv = &row[wq + wk + (step * h + head) * dv..][..dv];
                                let b = betas[t * r * h + step * h + head];
                                let decay = if step == 0 { decays[t * h + head] } else { 1.0 };
                                delta_step(s, kk, vv, b, decay, dk);
                            }
                            for (j, o) in y[t * dv..(t + 1) * dv].iter_mut().enumerate() {
                                *o = tensor::dot(&s[j * dk..(j + 1) * dk], q) * scale;
                            }
                        }
                        y
                    })
                    .collect();
                if keeps {
                    state.keep_row();
                }
                for (head, y) in per_head.iter().enumerate() {
                    for t in 0..len {
                        ys[(start + t) * inner + head * dv..][..dv]
                            .copy_from_slice(&y[t * dv..(t + 1) * dv]);
                    }
                }
            }
            // Gate, then the per-head norm.
            ys.par_chunks_mut(inner)
                .zip(gate.par_chunks(inner))
                .for_each(|(y, g)| {
                    for (v, &g) in y.iter_mut().zip(g) {
                        *v *= tensor::silu(g);
                    }
                    for (head, chunk) in y.chunks_mut(dv).enumerate() {
                        tensor::rmsnorm_inplace(
                            chunk,
                            &layer.norm[head * dv..(head + 1) * dv],
                            1,
                            dv,
                            self.parts.rms_eps,
                        );
                    }
                });
        });
        decode_stages::scope(Stage::RecurrentOut, || {
            backend.matmul_into(out, &ys, n_tokens, &layer.wo)
        });
    }

    fn cache_dims(&self) -> (Vec<usize>, Vec<RecurrentSpec>) {
        let mut kv_dims: Vec<usize> = self
            .blocks
            .iter()
            .filter_map(|b| match &b.mixer {
                Mixer::Attn(l) => Some(l.n_head_kv * self.parts.head_dim),
                Mixer::Gdp(_) => None,
            })
            .collect();
        // The indexer's per-token keys, one slot per attention layer.
        kv_dims.extend(std::iter::repeat_n(
            self.parts.indexer.head_size,
            self.n_attn,
        ));
        let n_gdp = self
            .blocks
            .iter()
            .filter(|b| matches!(b.mixer, Mixer::Gdp(_)))
            .count();
        // State rows are values, each `key` wide: `[value, key]` per head.
        let spec = RecurrentSpec::ssm(
            self.gdp.channels(),
            self.gdp.d_conv,
            self.gdp.n_head,
            self.gdp.value,
            self.gdp.key,
        );
        (kv_dims, vec![spec; n_gdp])
    }
}

impl Parts {
    #[allow(clippy::too_many_arguments)]
    /// The unrotated multi-query attention. The indexer's keys are written
    /// for every token; its selection only narrows a query that sees more
    /// than `top_k` positions.
    fn attn_block_into(
        &self,
        backend: &dyn Backend,
        layer: &AttnLayer,
        seqs: &mut Seqs<'_, '_>,
        x: &[f32],
        out: &mut Vec<f32>,
        n_tokens: usize,
        first_pos: usize,
    ) -> Result<()> {
        let qkv = backend.matmul_batch(&[
            MatmulOp {
                x,
                n_tokens,
                w: &layer.wq,
            },
            MatmulOp {
                x,
                n_tokens,
                w: &layer.wk,
            },
            MatmulOp {
                x,
                n_tokens,
                w: &layer.wv,
            },
        ]);
        let attn_out = self.attend(
            backend,
            layer,
            seqs,
            x,
            [&qkv[0], &qkv[1], &qkv[2]],
            n_tokens,
            first_pos,
        );
        backend.matmul_into(out, &attn_out, n_tokens, &layer.wo);
        Ok(())
    }

    /// [`Self::attn_block_into`] between its projections: the indexer, the
    /// cache and the attention itself, from the normed rows and their
    /// `[q, k, v]` to `wo`'s input. Nothing below `first_pos` is attended.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        &self,
        backend: &dyn Backend,
        layer: &AttnLayer,
        seqs: &mut Seqs<'_, '_>,
        x: &[f32],
        [q, k, v]: [&[f32]; 3],
        n_tokens: usize,
        first_pos: usize,
    ) -> Vec<f32> {
        let (n_head, head_dim, n_head_kv) = (self.n_head, self.head_dim, layer.n_head_kv);
        let kv_dim = n_head_kv * head_dim;
        let q_dim = n_head * head_dim;
        let positions: Vec<usize> = (0..n_tokens).map(|t| seqs.pos(t)).collect();
        let inputs = layer
            .indexer
            .inputs(backend, &self.indexer, &[], x, n_tokens, &|t| positions[t]);
        let mut selections = Vec::with_capacity(n_tokens);
        for (t, &pos) in positions.iter().enumerate() {
            let cache = seqs.cache(t);
            cache.layers[layer.cache_index].push(
                &k[t * kv_dim..(t + 1) * kv_dim],
                &v[t * kv_dim..(t + 1) * kv_dim],
            );
            let chosen =
                layer
                    .indexer
                    .select_from(&self.indexer, cache, &inputs, t, pos, first_pos);
            selections.push(chosen);
        }
        let sparse = selections
            .iter()
            .zip(&positions)
            .any(|(s, &pos)| s.len() != pos + 1);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attn_out = vec![0f32; n_tokens * q_dim];
        if sparse {
            for t in 0..n_tokens {
                let cache = &seqs.cache(t).layers[layer.cache_index];
                sparse_attention(
                    &mut attn_out[t * q_dim..(t + 1) * q_dim],
                    &q[t * q_dim..(t + 1) * q_dim],
                    cache,
                    &selections[t],
                    n_head,
                    n_head_kv,
                    head_dim,
                    scale,
                );
            }
        } else {
            let params = |start_pos: usize, n: usize| crate::engine::attention::Params {
                backend,
                device: layer.wo.device(),
                n_head,
                n_head_kv,
                head_dim,
                scale,
                causal: true,
                n_swa: 0,
                start_pos,
                n_tokens: n,
            };
            let mut row_out = Vec::new();
            for (start, len) in runs(seqs, n_tokens) {
                let pos = positions[start];
                let cache = &mut seqs.cache(start).layers[layer.cache_index];
                crate::engine::attention::attention(
                    &mut row_out,
                    &q[start * q_dim..(start + len) * q_dim],
                    cache,
                    &params(pos, len),
                    |t| (0, pos + t),
                );
                attn_out[start * q_dim..(start + len) * q_dim].copy_from_slice(&row_out);
            }
        }
        attn_out
    }

    /// The routed half of [`Self::moe_block`], from the router's logits and
    /// the latent rows to `latent_up`'s input: selection, the experts on the
    /// host or wherever they are evaluated, their weighted sum and its norm.
    fn routed_sum(
        &self,
        backend: &dyn Backend,
        layer: &MoeLayer,
        logits: &[f32],
        latent: &[f32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let n_latent = layer.latent_down.out_dim;
        let mut experts =
            moe_stats::LayerRecorder::for_tensors(&[&layer.up_exps, &layer.down_exps]);
        let mut selection =
            super::route_batch(&self.routing, logits, n_tokens, Some(&layer.exp_probs_b));
        super::apply_expert_budget(&mut selection, &layer.up_exps);
        crate::engine::expert_store::read_ahead_selected(
            &selection,
            &[&layer.up_exps, &layer.down_exps],
        );
        for picks in &selection {
            picks.iter().for_each(|&(e, _)| experts.select(e));
        }

        let contribs = if super::gpu_experts() || super::expert_gemm_wide(n_tokens) {
            super::evaluate_routed_experts_batched_gateless(
                backend,
                &selection,
                latent,
                n_latent,
                &layer.up_exps,
                &layer.down_exps,
                Some(super::FusedActivation::ClampedReluSquared(RELU_CLAMP)),
                |up| {
                    let mut up = up.to_vec();
                    clamped_relu_squared(&mut up);
                    up
                },
            )
        } else {
            super::evaluate_routed_experts(&selection, |expert, members| {
                let inputs: Vec<&[f32]> = members
                    .iter()
                    .map(|&(t, _)| &latent[t * n_latent..(t + 1) * n_latent])
                    .collect();
                let hidden: Vec<Vec<f32>> = super::project_expert(
                    backend,
                    &layer.up_exps,
                    expert,
                    0,
                    layer.up_exps.out_dim,
                    &inputs,
                )
                .into_iter()
                .map(|mut up| {
                    clamped_relu_squared(&mut up);
                    up
                })
                .collect();
                let refs: Vec<&[f32]> = hidden.iter().map(Vec::as_slice).collect();
                super::project_expert(
                    backend,
                    &layer.down_exps,
                    expert,
                    0,
                    layer.down_exps.out_dim,
                    &refs,
                )
                .into_iter()
                .zip(members)
                .map(|(mut c, &(_, w))| {
                    c.iter_mut().for_each(|v| *v *= w);
                    c
                })
                .collect()
            })
        };
        // The weighted sum and its norm.
        let mut sum = vec![0f32; n_tokens * n_latent];
        for (t, picks) in contribs.iter().enumerate() {
            let dst = &mut sum[t * n_latent..(t + 1) * n_latent];
            for c in picks {
                tensor::add_inplace(dst, c);
            }
        }
        tensor::rmsnorm_inplace(
            &mut sum,
            &layer.routed_norm,
            n_tokens,
            n_latent,
            self.rms_eps,
        );
        experts.loaded_once_per_distinct_expert();
        experts.commit(n_tokens);
        sum
    }

    /// The shared expert on the FFN's read, plus the routed experts in the
    /// latent space on the router's own read.
    fn moe_block(
        &self,
        backend: &dyn Backend,
        layer: &MoeLayer,
        x: &[f32],
        shortcut: &[f32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let mut first = backend.matmul_batch(&[
            MatmulOp {
                x: shortcut,
                n_tokens,
                w: &layer.gate_inp,
            },
            MatmulOp {
                x: shortcut,
                n_tokens,
                w: &layer.latent_down,
            },
            MatmulOp {
                x,
                n_tokens,
                w: &layer.up_shexp,
            },
        ]);
        let shared_up = first.pop().expect("one result per op");
        let latent = first.pop().expect("one result per op");
        let logits = first.pop().expect("one result per op");

        let routed_branch = || {
            let sum = self.routed_sum(backend, layer, &logits, &latent, n_tokens);
            super::matmul_host_fallback(backend, &sum, n_tokens, &layer.latent_up)
        };
        let shared_branch = || {
            decode_stages::scope(Stage::FfnShared, || {
                let mut h = shared_up;
                clamped_relu_squared(&mut h);
                super::matmul_host_fallback(backend, &h, n_tokens, &layer.down_shexp)
            })
        };
        let overlap =
            super::moe_overlap(backend, n_tokens, std::slice::from_ref(&&layer.down_shexp));
        let (mut out, routed) = if overlap {
            rayon::join(shared_branch, routed_branch)
        } else {
            (shared_branch(), routed_branch())
        };
        tensor::add_inplace(&mut out, &routed);
        out
    }
}

/// Tokens at or above this many fan the per-token stream arithmetic out.
const PAR_TOKENS: usize = 16;

/// The runs of consecutive tokens that share one sequence: the whole pass
/// for one sequence, one token a row for a batch.
fn runs(seqs: &Seqs<'_, '_>, n_tokens: usize) -> Vec<(usize, usize)> {
    match seqs {
        Seqs::One { .. } => vec![(0, n_tokens)],
        Seqs::Rows(_) => (0..n_tokens).map(|t| (t, 1)).collect(),
        Seqs::Runs { owner, .. } => {
            let mut out: Vec<(usize, usize)> = Vec::new();
            for (t, &(row, _)) in owner.iter().enumerate() {
                match out.last_mut() {
                    Some((start, len)) if owner[*start].0 == row => *len += 1,
                    _ => out.push((t, 1)),
                }
            }
            out
        }
    }
}

/// A `[count]` stream weight vector.
fn stream_vector(loaded: &LoadedModel, name: &str, n_stream: usize) -> Result<Vec<f32>> {
    let (v, _) = loaded
        .tensor(name)
        .with_context(|| format!("loading {name}"))?;
    anyhow::ensure!(
        v.len() == n_stream,
        "{name} has {} values, not hyper_connection.count ({n_stream})",
        v.len()
    );
    Ok(v)
}

/// `x / sqrt(Σx² + eps)` — upstream's `build_gdn_l2_norm`, which is an
/// RMSNorm at `eps / n` rescaled by `1/sqrt(n)`, not `ggml_l2_norm`'s
/// `max(‖x‖, eps)`.
fn gdn_l2_norm(x: &mut [f32]) {
    let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + L2_EPS).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// One delta-rule update of a head's `[value, key]` state (row `j` is value
/// channel `j`): decay, then `S += k ⊗ β(v − Sᵀk)`.
fn delta_step(s: &mut [f32], k: &[f32], v: &[f32], beta: f32, decay: f32, dk: usize) {
    for (j, row) in s.chunks_mut(dk).enumerate() {
        if decay != 1.0 {
            row.iter_mut().for_each(|x| *x *= decay);
        }
        let delta = (v[j] - tensor::dot(row, k)) * beta;
        tensor::axpy_inplace(row, k, delta);
    }
}

/// Attention over an arbitrary ascending set of positions: every query head
/// against the key/value head it shares.
#[allow(clippy::too_many_arguments)]
fn sparse_attention(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerCache,
    positions: &[usize],
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
) {
    let group = n_head / n_head_kv;
    out.par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(head, o)| {
            let kv = head / group;
            let qh = &q[head * head_dim..(head + 1) * head_dim];
            let scores: Vec<f32> = positions
                .iter()
                .map(|&p| tensor::dot(qh, cache.key_at(p, kv, head_dim)) * scale)
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = weights.iter().sum();
            o.fill(0.0);
            for (&p, &w) in positions.iter().zip(&weights) {
                tensor::axpy_inplace(o, cache.value_at(p, kv, head_dim), w / sum);
            }
        });
}

/// `relu(16·tanh(x/16))²`, in place.
fn clamped_relu_squared(x: &mut [f32]) {
    for v in x.iter_mut() {
        let c = (RELU_CLAMP * (*v / RELU_CLAMP).tanh()).max(0.0);
        *v = c * c;
    }
}

impl ModelForward for NemoChonkModel {
    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        self.backend.as_wgpu()
    }

    /// The routed experts' scratch goes back too: on a split model it is
    /// most of what the card has left after its layers, and what a decode
    /// step allocates beside it lands in host memory and stays there.
    fn prompt_prefilled(&self) {
        if let Some(card) = self.backend.expert_card() {
            card.prompt_prefilled();
            if self.backend.as_wgpu().is_none() {
                card.release_expert_scratch();
            }
        }
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn n_trunk_layer(&self) -> usize {
        self.blocks.len()
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        let (kv_dims, recurrent) = self.cache_dims();
        KvCache::new_mixed(capacity, &kv_dims, &recurrent)
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>> {
        let _clock = super::hold_clocks_for_mixture(self.backend.as_ref(), &self.devices);
        let streams = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens, slot_id)?;
        Ok(decode_stages::scope(Stage::Head, || {
            self.head_rows(&streams, 1)
        }))
    }

    fn has_multi_position(&self) -> bool {
        true
    }

    fn forward_all_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<Vec<f32>>> {
        Ok(self
            .forward_all_logits_with_states(cache, tokens, start_pos, slot_id)?
            .0)
    }

    fn lookup_verify_pays(&self) -> bool {
        true
    }

    fn mtp_state_width(&self) -> Option<usize> {
        Some(self.config.n_embd)
    }

    fn forward_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.forward_states(cache, tokens, start_pos, slot_id, 1)
    }

    fn forward_all_logits_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let (flat, states) =
            self.forward_states(cache, tokens, start_pos, slot_id, tokens.len())?;
        let rows = flat
            .chunks_exact(self.output_weight.out_dim)
            .map(<[f32]>::to_vec)
            .collect();
        Ok((rows, states))
    }

    fn load_mtp_head(
        &self,
        loaded: &LoadedModel,
        _backend: &Arc<dyn Backend>,
    ) -> Result<Arc<dyn MtpHead>> {
        Ok(Arc::new(NemoChonkHead::load(loaded, self)?))
    }

    fn batches_decode(&self) -> bool {
        true
    }

    fn forward_decode_batch(
        &self,
        rows: &mut [DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if rows.len() < 2 || tokens.len() != rows.len() {
            return Ok(None);
        }
        let n_rows = rows.len();
        let _clock = super::hold_clocks_for_mixture(self.backend.as_ref(), &self.devices);
        let streams = self.run_layers(&mut Seqs::Rows(rows), tokens, 0)?;
        let flat = decode_stages::scope(Stage::Head, || self.head_rows(&streams, n_rows));
        let n_vocab = flat.len() / n_rows;
        Ok(Some(
            flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect(),
        ))
    }

    /// The layer loop takes a run of tokens from each of its rows, so a
    /// verify rides in the step the other sequences decode in.
    fn batches_verify(&self) -> bool {
        super::batch_verify()
    }

    fn forward_decode_batch_verify(
        &self,
        rows: &mut [DecodeRow<'_>],
        tokens: &[&[u32]],
        _samples: &[Option<super::GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<Vec<super::ForwardOutcome>>>> {
        if !self.batches_verify()
            || rows.is_empty()
            || tokens.len() != rows.len()
            || tokens.iter().any(|t| t.is_empty())
        {
            return Ok(None);
        }
        let widths: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let flat = tokens.concat();
        let _clock = super::hold_clocks_for_mixture(self.backend.as_ref(), &self.devices);
        let streams = self.run_layers(&mut Seqs::runs(rows, &widths), &flat, 0)?;
        let logits = decode_stages::scope(Stage::Head, || self.head_rows(&streams, flat.len()));
        let mut outcomes = logits
            .chunks_exact(self.output_weight.out_dim)
            .map(|row| super::ForwardOutcome::Logits(row.to_vec()));
        Ok(Some(
            widths
                .iter()
                .map(|&w| outcomes.by_ref().take(w).collect())
                .collect(),
        ))
    }

    fn forward_hidden_states(&self, _tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::bail!("embeddings are not supported for NemoChonk models")
    }
}

/// The model's multi-token-prediction head, the `mtp-*.gguf` beside it: one
/// block that reads the token just produced and the trunk's state before it
/// — the row its output projection read — and predicts the token after.
///
/// The block is an attention layer and a mixture like the trunk's, on one
/// residual vector instead of the streams: `x = eh_proj([enorm(embedding) |
/// hnorm(state)])`, then `x += attention(attn_norm(x))`, then the mixture on
/// `ffn_norm` of that, its router on `ffn_pre_exp_norm` of `x` as it was
/// before the attention. `shared_head_norm` ends it, and that row is both
/// what the output projection reads and the state a chained draft goes on
/// from.
///
/// The embedding and the output projection are the served model's: the same
/// matrices, and the latter already where that model's head runs. Everything
/// else runs on the host, over a cache of its own.
struct NemoChonkHead {
    parts: Parts,
    n_embd: usize,
    n_vocab: usize,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: QuantMatrix,
    attn_norm: Vec<f32>,
    attn: AttnLayer,
    ffn_norm: Vec<f32>,
    moe: MoeLayer,
    head_norm: Vec<f32>,
    tok_embeddings: QuantMatrix,
    output_weight: QuantMatrix,
    /// Where the output projection runs.
    backend: Arc<dyn Backend>,
}

impl NemoChonkHead {
    fn load(loaded: &LoadedModel, target: &NemoChonkModel) -> Result<Self> {
        let config = &loaded.config;
        let n_nextn = loaded.metadata_u64("nextn_predict_layers").unwrap_or(0) as usize;
        anyhow::ensure!(
            n_nextn == 1,
            "this file declares {n_nextn} NextN/MTP blocks; only a single-block head is supported"
        );
        let i = config
            .n_layer
            .checked_sub(1)
            .context("block_count must be at least 1")?;
        anyhow::ensure!(
            config.n_embd == target.config.n_embd
                && config.n_head == target.parts.n_head
                && config.head_dim == target.parts.head_dim,
            "this draft head belongs to a different model: its shape disagrees with the served one's"
        );
        let n_head_kv = loaded
            .metadata_array_u64("attention.head_count_kv")
            .and_then(|v| v.get(i).copied())
            .filter(|&n| n > 0)
            .context("the draft head's block declares no attention heads")?;
        let indexer = IndexerShape::from_gguf(loaded, None)?;
        let get = |s: &str| block_vector(loaded, i, s);
        let eh_proj = block_matrix(loaded, i, "nextn.eh_proj.weight")?;
        anyhow::ensure!(
            eh_proj.in_dim == 2 * config.n_embd && eh_proj.out_dim == config.n_embd,
            "blk.{i}.nextn.eh_proj.weight is [{}, {}], not [2 * {1}, {1}]",
            eh_proj.in_dim,
            config.n_embd
        );
        Ok(Self {
            n_embd: config.n_embd,
            n_vocab: target.config.n_vocab,
            enorm: get("nextn.enorm.weight")?,
            hnorm: get("nextn.hnorm.weight")?,
            eh_proj,
            attn_norm: get("attn_norm.weight")?,
            attn: AttnLayer::load(loaded, i, config, n_head_kv as usize, &indexer, (0, 1))?,
            ffn_norm: get("ffn_norm.weight")?,
            moe: MoeLayer::load(loaded, i, Vec::new())?,
            head_norm: get("nextn.shared_head_norm.weight")?,
            tok_embeddings: target.tok_embeddings.clone(),
            output_weight: target.output_weight.clone(),
            backend: target.backend.clone(),
            parts: Parts {
                n_head: config.n_head,
                head_dim: config.head_dim,
                rms_eps: config.rms_eps,
                indexer,
                routing: ExpertRouting::from_gguf(loaded)?,
            },
        })
    }

    fn normed(&self, rows: &[f32], weight: &[f32]) -> Vec<f32> {
        let mut out = rows.to_vec();
        let n = rows.len() / self.n_embd;
        tensor::rmsnorm_inplace(&mut out, weight, n, self.n_embd, self.parts.rms_eps);
        out
    }
}

impl MtpHead for NemoChonkHead {
    fn state_width(&self) -> usize {
        self.n_embd
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        let kv_dim = self.attn.n_head_kv * self.parts.head_dim;
        KvCache::new_mixed(capacity, &[kv_dim, self.parts.indexer.head_size], &[])
    }

    /// A verify's every row routes to experts of its own, so it costs far
    /// more than a step and an unsure draft does not pay for its row.
    fn drafts_by_confidence(&self) -> bool {
        true
    }

    fn expected_acceptance(&self) -> f64 {
        0.65
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        states: &[f32],
        start_pos: usize,
        first_pos: usize,
    ) -> Result<MtpStep> {
        let (n, n_embd) = (tokens.len(), self.n_embd);
        anyhow::ensure!(n > 0, "a draft step needs at least one token");
        anyhow::ensure!(
            states.len() == n * n_embd,
            "expected {} state values for {n} positions, got {}",
            n * n_embd,
            states.len()
        );
        // The positions this head was never fed, so its rows stay at the
        // served model's positions; `first_pos` keeps them unattended.
        for slot in &mut cache.layers {
            let zeros = vec![0f32; slot.kv_dim()];
            while slot.len < start_pos {
                slot.push(&zeros, &zeros);
            }
            anyhow::ensure!(
                slot.len == start_pos,
                "draft head cache holds {} positions but the step starts at {start_pos}",
                slot.len
            );
        }

        let mut embedded = Vec::with_capacity(n * n_embd);
        for &token in tokens {
            anyhow::ensure!(
                (token as usize) < self.n_vocab,
                "token id {token} is out of vocab range"
            );
            embedded.extend_from_slice(&self.tok_embeddings.row(token as usize));
        }
        let embedded = self.normed(&embedded, &self.enorm);
        let states = self.normed(states, &self.hnorm);
        let pairs: Vec<f32> = embedded
            .chunks_exact(n_embd)
            .zip(states.chunks_exact(n_embd))
            .flat_map(|(e, h)| e.iter().chain(h).copied())
            .collect();
        let host: &dyn Backend = &CpuBackend;
        let mut x = host.matmul(&pairs, n, &self.eh_proj);
        // The router reads the row the attention has not touched yet.
        let shortcut = self.normed(&x, &self.moe.pre_exp_norm);

        let cur = self.normed(&x, &self.attn_norm);
        let mut out = Vec::new();
        let mut seqs = Seqs::One { cache, start_pos };
        self.parts
            .attn_block_into(host, &self.attn, &mut seqs, &cur, &mut out, n, first_pos)?;
        tensor::add_inplace(&mut x, &out);

        // Only the last row is read past here: the rows before it are there
        // for the attention's cache.
        let last = (n - 1) * n_embd;
        let cur = self.normed(&x[last..], &self.ffn_norm);
        let ffn = self
            .parts
            .moe_block(host, &self.moe, &cur, &shortcut[last..], 1);
        let mut state = x[last..].to_vec();
        tensor::add_inplace(&mut state, &ffn);
        let state = self.normed(&state, &self.head_norm);
        let logits = self.backend.matmul(&state, 1, &self.output_weight);
        Ok(MtpStep { logits, state })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamped_relu_squared_is_bounded_and_drops_negatives() {
        let mut x = [-3.0f32, 0.0, 1.0, 1000.0];
        clamped_relu_squared(&mut x);
        assert_eq!(x[0], 0.0);
        assert_eq!(x[1], 0.0);
        let one = 16.0 * (1.0f32 / 16.0).tanh();
        assert!((x[2] - one * one).abs() < 1e-6);
        assert!(x[3] <= 256.0 && x[3] > 255.0);
    }

    #[test]
    fn gdn_l2_norm_matches_the_rescaled_rms_norm() {
        let mut x = vec![3.0f32, 4.0];
        gdn_l2_norm(&mut x);
        assert!((x[0] - 0.6).abs() < 1e-6 && (x[1] - 0.8).abs() < 1e-6);
    }

    /// A delta step with β = 1 on an empty state stores `v` exactly along a
    /// unit key, so reading with that key returns `v`.
    #[test]
    fn a_full_strength_delta_step_writes_the_value_along_the_key() {
        let (dk, dv) = (4usize, 2usize);
        let mut s = vec![0f32; dk * dv];
        let k = [0.0f32, 1.0, 0.0, 0.0];
        delta_step(&mut s, &k, &[2.0, -3.0], 1.0, 1.0, dk);
        let read: Vec<f32> = (0..dv)
            .map(|j| tensor::dot(&s[j * dk..(j + 1) * dk], &k))
            .collect();
        assert_eq!(read, vec![2.0, -3.0]);
        // A second write of the same key replaces rather than adds.
        delta_step(&mut s, &k, &[1.0, 1.0], 1.0, 0.5, dk);
        let read: Vec<f32> = (0..dv)
            .map(|j| tensor::dot(&s[j * dk..(j + 1) * dk], &k))
            .collect();
        assert_eq!(read, vec![1.0, 1.0]);
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf_write::TensorPlan;

    const VOCAB: u64 = 320;
    const EMBD: u64 = 32;
    const HEADS: u64 = 4;
    const HEAD: u64 = 8;
    const GDP_HEADS: u64 = 2;
    const KEY: u64 = 8;
    const VALUE: u64 = 4;
    const STEPS: u64 = 3;
    const EXPERTS: u64 = 4;
    const LATENT: u64 = 8;
    const FF: u64 = 24;
    const FF_EXP: u64 = 16;
    /// gdp+dense, attention+MoE, gdp alone, gdp+MoE.
    const KV: [u32; 4] = [0, 1, 0, 0];
    const DENSE: [u32; 4] = [FF as u32, 0, 0, 0];
    const EXP: [u32; 4] = [0, FF_EXP as u32, 0, FF_EXP as u32];

    fn weights(name: &str, n: usize, scale: f32) -> Vec<f32> {
        let mut h: u64 = name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        (0..n)
            .map(|_| {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
                ((h >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// A four-block file whose indexer keeps 4 positions, so a prompt of
    /// more than that attends sparsely.
    fn synthetic_model() -> NemoChonkModel {
        synthetic_model_on(Arc::new(crate::engine::backend::CpuBackend))
    }

    fn synthetic_model_on(backend: Arc<dyn Backend>) -> NemoChonkModel {
        let path = synthetic_file(false);
        let loaded = LoadedModel::open(&path).expect("open the synthetic model");
        std::fs::remove_file(&path).ok();
        NemoChonkModel::load_with_backend(&loaded, backend).expect("build the synthetic model")
    }

    /// The synthetic model's file, or with `head` the one beside it: the
    /// block past its last, with the tensors a draft head adds.
    fn synthetic_file(head: bool) -> std::path::PathBuf {
        let with = |v: &[u32], last: u32| -> Vec<u32> {
            v.iter().copied().chain(head.then_some(last)).collect()
        };
        let (kv, dense, exp) = (with(&KV, 1), with(&DENSE, 0), with(&EXP, FF_EXP as u32));
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-nemochonk-synthetic-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let p = |s: &str| format!("nemochonk.{s}");
        let u32s = |v: &[u32]| GgufValue::Array(v.iter().map(|&x| GgufValue::U32(x)).collect());
        let bytes = crate::engine::tokenizer::byte_to_unicode_table();
        let tokens: Vec<GgufValue> = (0..VOCAB as usize)
            .map(|i| {
                GgufValue::String(match i {
                    0..256 => bytes[i].to_string(),
                    _ => format!("<|filler_{i}|>"),
                })
            })
            .collect();
        let metadata: Vec<(String, GgufValue)> = vec![
            (
                "tokenizer.ggml.model".into(),
                GgufValue::String("gpt2".into()),
            ),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
            ("tokenizer.ggml.merges".into(), GgufValue::Array(vec![])),
            ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(256)),
            (
                "general.architecture".into(),
                GgufValue::String("nemochonk".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(kv.len() as u32)),
            (p("context_length"), GgufValue::U32(256)),
            (p("embedding_length"), GgufValue::U32(EMBD as u32)),
            (p("feed_forward_length"), u32s(&dense)),
            (p("expert_feed_forward_length"), u32s(&exp)),
            (p("attention.head_count"), GgufValue::U32(HEADS as u32)),
            (p("attention.head_count_kv"), u32s(&kv)),
            (p("attention.key_length"), GgufValue::U32(HEAD as u32)),
            (p("attention.value_length"), GgufValue::U32(HEAD as u32)),
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-5)),
            (p("attention.layer_norm_epsilon"), GgufValue::F32(1e-6)),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_shared_count"), GgufValue::U32(1)),
            (p("expert_weights_scale"), GgufValue::F32(2.0)),
            (p("expert_weights_norm"), GgufValue::Bool(true)),
            (p("expert_gating_func"), GgufValue::U32(2)),
            (p("moe_latent_size"), GgufValue::U32(LATENT as u32)),
            (p("attention.indexer.head_count"), GgufValue::U32(2)),
            (p("attention.indexer.key_length"), GgufValue::U32(8)),
            (p("attention.indexer.top_k"), GgufValue::U32(4)),
            (p("ssm.conv_kernel"), GgufValue::U32(4)),
            (p("ssm.group_count"), GgufValue::U32(GDP_HEADS as u32)),
            (p("ssm.state_size"), GgufValue::U32(KEY as u32)),
            (p("ssm.time_step_rank"), GgufValue::U32(GDP_HEADS as u32)),
            (
                p("ssm.inner_size"),
                GgufValue::U32((GDP_HEADS * VALUE) as u32),
            ),
            (p("router_bias_space"), GgufValue::String("score".into())),
            (p("hyper_connection.count"), GgufValue::U32(3)),
            (p("nextn_predict_layers"), GgufValue::U32(u32::from(head))),
        ];

        // A scale of 0 marks a norm weight (ones); a negative scale a
        // vector that must be negative.
        let mut plans: Vec<(TensorPlan, f32)> = Vec::new();
        let mut add = |name: String, dims: &[u64], scale: f32| {
            plans.push((
                TensorPlan {
                    name,
                    dims: dims.to_vec(),
                    ggml_type: crate::engine::quant::GGML_TYPE_F32,
                },
                scale,
            ));
        };
        add("token_embd.weight".into(), &[EMBD, VOCAB], 1.0);
        add("output_norm.weight".into(), &[EMBD], 0.0);
        add("output.weight".into(), &[EMBD, VOCAB], 0.3);
        add("hc_head_read.weight".into(), &[3], 0.5);
        let inner = GDP_HEADS * VALUE;
        let channels = GDP_HEADS * (KEY + STEPS * (KEY + VALUE));
        for i in (0..kv.len()).filter(|&i| !head || i == KV.len()) {
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            layer("attn_norm.weight", &[EMBD], 0.0);
            layer("hc_attn_read.weight", &[3], 0.5);
            layer("hc_attn_write.weight", &[3], 0.5);
            layer("hc_attn_mix.weight", &[3, 3], 0.5);
            if i == KV.len() {
                layer("nextn.enorm.weight", &[EMBD], 0.0);
                layer("nextn.hnorm.weight", &[EMBD], 0.0);
                layer("nextn.eh_proj.weight", &[2 * EMBD, EMBD], 0.5);
                layer("nextn.shared_head_norm.weight", &[EMBD], 0.0);
            }
            if kv[i] == 0 {
                layer("attn_q.weight", &[EMBD, GDP_HEADS * KEY], 0.3);
                layer("attn_k.weight", &[EMBD, STEPS * GDP_HEADS * KEY], 0.3);
                layer("attn_v.weight", &[EMBD, STEPS * inner], 0.3);
                layer("attn_gate.weight", &[EMBD, inner], 0.3);
                layer("attn_output.weight", &[inner, EMBD], 0.3);
                layer("ssm_alpha.weight", &[EMBD, GDP_HEADS], 0.3);
                layer("ssm_beta.weight", &[EMBD, STEPS * GDP_HEADS], 0.3);
                layer("ssm_conv1d.weight", &[4, channels], 0.5);
                layer("ssm_a.weight", &[GDP_HEADS], -1.0);
                layer("ssm_dt.bias", &[GDP_HEADS], 0.3);
                layer("ssm_norm.weight", &[inner], 0.0);
            } else {
                layer("attn_q.weight", &[EMBD, HEADS * HEAD], 0.3);
                layer("attn_k.weight", &[EMBD, HEAD], 0.3);
                layer("attn_v.weight", &[EMBD, HEAD], 0.3);
                layer("attn_output.weight", &[HEADS * HEAD, EMBD], 0.3);
                layer("indexer.q_norm.weight", &[EMBD], 0.0);
                layer("indexer.q_norm.bias", &[EMBD], 0.1);
                layer("indexer.attn_q_b.weight", &[EMBD, 16], 0.5);
                layer("indexer.attn_k.weight", &[EMBD, 8], 0.5);
                layer("indexer.k_norm.weight", &[8], 0.0);
                layer("indexer.k_norm.bias", &[8], 0.1);
                layer("indexer.proj.weight", &[EMBD, 2], 0.5);
            }
            if dense[i] != 0 || exp[i] != 0 {
                layer("ffn_norm.weight", &[EMBD], 0.0);
                layer("hc_ffn_read.weight", &[3], 0.5);
                layer("hc_ffn_write.weight", &[3], 0.5);
                layer("hc_ffn_mix.weight", &[3, 3], 0.5);
            }
            if dense[i] != 0 {
                layer("ffn_up.weight", &[EMBD, FF], 0.3);
                layer("ffn_down.weight", &[FF, EMBD], 0.3);
            }
            if exp[i] != 0 {
                layer("hc_moe_read.weight", &[3], 0.5);
                layer("ffn_pre_exp_norm.weight", &[EMBD], 0.0);
                layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
                layer("exp_probs_b.bias", &[EXPERTS], 0.1);
                layer("ffn_latent_down.weight", &[EMBD, LATENT], 0.3);
                layer("ffn_latent_up.weight", &[LATENT, EMBD], 0.3);
                layer("ffn_routed_norm.weight", &[LATENT], 0.0);
                layer("ffn_up_exps.weight", &[LATENT, FF_EXP, EXPERTS], 0.3);
                layer("ffn_down_exps.weight", &[FF_EXP, LATENT, EXPERTS], 0.3);
                layer("ffn_up_shexp.weight", &[EMBD, FF_EXP], 0.3);
                layer("ffn_down_shexp.weight", &[FF_EXP, EMBD], 0.3);
            }
        }

        let scales: std::collections::HashMap<String, f32> =
            plans.iter().map(|(t, s)| (t.name.clone(), *s)).collect();
        let tensors: Vec<TensorPlan> = plans.into_iter().map(|(t, _)| t).collect();
        crate::gguf_write::write(
            &path,
            &metadata,
            &tensors,
            |t| {
                let scale = scales[&t.name];
                Ok(if scale == 0.0 {
                    vec![1.0; t.elements()]
                } else if scale < 0.0 {
                    weights(&t.name, t.elements(), 1.0)
                        .into_iter()
                        .map(|v| -v.abs() - 0.1)
                        .collect()
                } else {
                    weights(&t.name, t.elements(), scale)
                })
            },
            &|_, _, _| {},
        )
        .expect("write the synthetic model");
        path
    }

    fn close(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    /// One prefill of the whole prompt and a token-at-a-time decode of it
    /// leave the same last logits: the convolution window, the recurrent
    /// state and the indexer's keys (which go sparse past position 4) are
    /// carried the same way by both.
    #[test]
    fn a_prefill_and_a_token_by_token_decode_agree() {
        let model = synthetic_model();
        let tokens: Vec<u32> = (0..11).map(|i| 97 + (i * 7) % 26).collect();
        let mut whole = model.new_kv_cache(64);
        let a = model.forward(&mut whole, &tokens, 0, 0).unwrap();
        let mut steps = model.new_kv_cache(64);
        let mut b = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            b = model.forward(&mut steps, &[t], pos, 0).unwrap();
        }
        assert!(a.iter().all(|v| v.is_finite()));
        let d = close(&a, &b);
        assert!(d < 1e-4, "prefill and decode differ by {d}");
    }

    /// Token-at-a-time decode with the streams on a device leaves the logits
    /// the host's does, over every kind of block — through a pass of a
    /// few rows, and one too wide for the chain, which takes the state home
    /// and hands it back.
    #[test]
    fn the_device_chain_steps_as_the_host_does() {
        let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() else {
            return;
        };
        let host = synthetic_model();
        let device = synthetic_model_on(Arc::new(vulkan));
        let vk = device.backend.as_wgpu().expect("a Vulkan backend");
        assert!(
            device
                .blocks
                .iter()
                .all(|b| vk.chains_streams(&device.chain_layer(b))),
            "every block runs on the chain"
        );
        let tokens: Vec<u32> = (0..18).map(|i| 97 + (i * 7) % 26).collect();
        let (mut a, mut b) = (host.new_kv_cache(64), device.new_kv_cache(64));
        let mut pos = 0;
        for take in [1usize, 1, 1, 9, 1, 3, 1, 1] {
            let part = &tokens[pos..pos + take];
            let x = host.forward(&mut a, part, pos, 0).unwrap();
            let y = device.forward(&mut b, part, pos, 0).unwrap();
            assert!(y.iter().all(|v| v.is_finite()));
            let d = close(&x, &y);
            assert!(d < 2e-3, "position {pos}: host and device differ by {d}");
            pos += take;
        }
    }

    /// The draft head reads a context in one pass as it does a token at a
    /// time, and one whose front it never saw — a cached prefix — as if its
    /// rows were all there are: nothing here depends on a position. Past the
    /// indexer's budget as well.
    #[test]
    fn a_draft_head_reads_its_context_in_any_chunks_and_from_any_position() {
        let model = synthetic_model();
        let path = synthetic_file(true);
        let loaded = LoadedModel::open_head(&path).expect("open the synthetic head");
        std::fs::remove_file(&path).ok();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
        let head = model
            .load_mtp_head(&loaded, &backend)
            .expect("load the head");
        let tokens: Vec<u32> = (0..9).map(|i| 97 + (i * 7) % 26).collect();
        let mut cache = model.new_kv_cache(64);
        let (logits, states) = model
            .forward_with_states(&mut cache, &tokens, 0, 0)
            .unwrap();
        assert_eq!(states.len(), tokens.len() * head.state_width());
        let plain = model.forward(&mut model.new_kv_cache(64), &tokens, 0, 0);
        assert!(close(&logits, &plain.unwrap()) < 1e-5);

        let mut whole = head.new_kv_cache(64);
        let a = head.forward(&mut whole, &tokens, &states, 0, 0).unwrap();
        assert!(a.logits.iter().all(|v| v.is_finite()));
        let width = head.state_width();
        let mut steps = head.new_kv_cache(64);
        let mut b = None;
        for (i, (&t, s)) in tokens.iter().zip(states.chunks(width)).enumerate() {
            b = Some(head.forward(&mut steps, &[t], s, i, 0).unwrap());
        }
        let b = b.unwrap();
        assert!(close(&a.logits, &b.logits) < 1e-4 && close(&a.state, &b.state) < 1e-4);
        let mut late = head.new_kv_cache(64);
        let c = head.forward(&mut late, &tokens, &states, 20, 20).unwrap();
        assert!(
            close(&a.logits, &c.logits) < 1e-4,
            "a prefix it never saw changed the draft"
        );
    }

    /// A verify gives each row the logits of its own step, and keeping part
    /// of it leaves every state where stepping only that part would have —
    /// on the host and on a device.
    #[test]
    fn a_verify_steps_as_the_token_loop_and_rolls_back_to_any_row() {
        let mut models = vec![synthetic_model()];
        if let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() {
            models.push(synthetic_model_on(Arc::new(vulkan)));
        }
        for (which, model) in models.iter().enumerate() {
            let prompt: Vec<u32> = (0..6).map(|i| 97 + (i * 5) % 26).collect();
            let draft = [100u32, 117, 99, 122];
            for kept in 1..draft.len() {
                let (mut a, mut b) = (model.new_kv_cache(64), model.new_kv_cache(64));
                for c in [&mut a, &mut b] {
                    model.forward(c, &prompt, 0, 0).unwrap();
                    model.forward(c, &[110], prompt.len(), 0).unwrap();
                }
                let pos = prompt.len() + 1;
                let mark = b.rollback_point(pos).unwrap();
                b.keep_verify_rows();
                let rows = model.forward_all_logits(&mut b, &draft, pos, 0).unwrap();
                assert!(b.keep_verified(&mark, &draft[..kept]));
                b.end_verify_rows();
                for (i, &t) in draft[..kept].iter().enumerate() {
                    let solo = model.forward(&mut a, &[t], pos + i, 0).unwrap();
                    let d = close(&solo, &rows[i]);
                    assert!(d < 2e-3, "model {which} row {i} differs by {d}");
                }
                let x = model.forward(&mut a, &[105], pos + kept, 0).unwrap();
                let y = model.forward(&mut b, &[105], pos + kept, 0).unwrap();
                let d = close(&x, &y);
                assert!(d < 2e-3, "model {which} after {kept} kept: {d}");
            }
        }
    }

    /// A verify in a batched step gives each of its rows, and the sequence
    /// decoding beside it, what their own steps give, and rolls back to any
    /// of its rows — on the device's chain and, past its width, layer by
    /// layer.
    #[test]
    fn a_verify_in_a_batch_steps_as_the_token_loop_and_rolls_back() {
        let mut models = vec![synthetic_model()];
        if let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() {
            models.push(synthetic_model_on(Arc::new(vulkan)));
        }
        let prompts: [Vec<u32>; 3] = [
            (0..7).map(|i| 97 + i).collect(),
            (0..3).map(|i| 110 + i * 2).collect(),
            (0..5).map(|i| 100 + i * 3).collect(),
        ];
        let drafts: [&[u32]; 2] = [&[100, 117, 99], &[100, 117, 99, 122, 98, 103, 111]];
        for (which, model) in models.iter().enumerate() {
            for draft in drafts {
                let runs: [&[u32]; 3] = [&[120], draft, &[99, 104]];
                for kept in 1..=draft.len() {
                    let mut solo: Vec<KvCache> = Vec::new();
                    let mut batch: Vec<KvCache> = Vec::new();
                    for (slot, p) in prompts.iter().enumerate() {
                        for caches in [&mut solo, &mut batch] {
                            let mut c = model.new_kv_cache(64);
                            model.forward(&mut c, p, 0, slot).unwrap();
                            caches.push(c);
                        }
                    }
                    let mark = batch[1].rollback_point(prompts[1].len()).unwrap();
                    batch[1].keep_verify_rows();
                    let mut rows: Vec<DecodeRow<'_>> = batch
                        .iter_mut()
                        .zip(&prompts)
                        .enumerate()
                        .map(|(slot, (cache, p))| DecodeRow {
                            cache,
                            pos: p.len(),
                            slot,
                        })
                        .collect();
                    let out = model
                        .forward_decode_batch_verify(&mut rows, &runs, &[None; 3])
                        .unwrap()
                        .expect("the model batches a verify");
                    if kept < draft.len() {
                        assert!(batch[1].keep_verified(&mark, &draft[..kept]));
                    }
                    batch[1].end_verify_rows();
                    for (r, run) in runs.iter().enumerate() {
                        assert_eq!(out[r].len(), run.len());
                        let n = if r == 1 { kept } else { run.len() };
                        for (i, &t) in run[..n].iter().enumerate() {
                            let want = model
                                .forward(&mut solo[r], &[t], prompts[r].len() + i, r)
                                .unwrap();
                            let super::super::ForwardOutcome::Logits(got) = &out[r][i] else {
                                panic!("a batch asked for no sampling returns logits");
                            };
                            let d = close(&want, got);
                            assert!(d < 2e-3, "model {which} row {r} token {i}: {d}");
                        }
                        let pos = prompts[r].len() + n;
                        let x = model.forward(&mut solo[r], &[105], pos, r).unwrap();
                        let y = model.forward(&mut batch[r], &[105], pos, r).unwrap();
                        let d = close(&x, &y);
                        assert!(d < 2e-3, "model {which} row {r} after {kept} kept: {d}");
                    }
                }
            }
        }
    }

    /// A batched decode step gives every row what its own solo step gives.
    #[test]
    fn a_batched_step_matches_each_rows_solo_step() {
        batched_step_matches(synthetic_model());
    }

    #[test]
    fn a_batched_step_on_a_device_matches_each_rows_solo_step() {
        if let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() {
            batched_step_matches(synthetic_model_on(Arc::new(vulkan)));
        }
    }

    fn batched_step_matches(model: NemoChonkModel) {
        let prompts: [Vec<u32>; 2] = [
            (0..7).map(|i| 97 + i).collect(),
            (0..3).map(|i| 110 + i * 2).collect(),
        ];
        let mut caches: Vec<KvCache> = prompts
            .iter()
            .map(|p| {
                let mut c = model.new_kv_cache(64);
                model.forward(&mut c, p, 0, 0).unwrap();
                c
            })
            .collect();
        let next = [120u32, 121];
        let mut solo_caches: Vec<KvCache> = prompts
            .iter()
            .map(|p| {
                let mut c = model.new_kv_cache(64);
                model.forward(&mut c, p, 0, 0).unwrap();
                c
            })
            .collect();
        let solo: Vec<Vec<f32>> = solo_caches
            .iter_mut()
            .zip(&prompts)
            .zip(next)
            .map(|((c, p), t)| model.forward(c, &[t], p.len(), 0).unwrap())
            .collect();
        let (c0, c1) = caches.split_at_mut(1);
        let mut rows = vec![
            DecodeRow {
                cache: &mut c0[0],
                pos: prompts[0].len(),
                slot: 0,
            },
            DecodeRow {
                cache: &mut c1[0],
                pos: prompts[1].len(),
                slot: 1,
            },
        ];
        let batched = model
            .forward_decode_batch(&mut rows, &next)
            .unwrap()
            .expect("a batch of two runs");
        for (r, (b, s)) in batched.iter().zip(&solo).enumerate() {
            let d = close(b, s);
            assert!(d < 2e-3, "row {r} differs from its solo step by {d}");
        }
    }
}
