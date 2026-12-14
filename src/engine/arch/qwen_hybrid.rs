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

//! The hybrid full-attention / gated-DeltaNet trunk every Qwen 3.5-family
//! architecture shares — `qwen35` (dense FFN), `qwen35moe` and `qwen3next`
//! (both routed + shared-expert MoE). Confirmed against real upstream
//! `llama.cpp` source (`src/models/qwen35.cpp`, `src/models/qwen35moe.cpp`,
//! `src/models/qwen3next.cpp` and the `llm_build_delta_net_base` code all
//! three call, read directly rather than guessed): the three files build
//! *the same* attention sub-layer and differ only in `build_layer_ffn`.
//!
//! That is why this module exists. Each architecture module used to carry
//! its own copy of the layer shapes, the loader, and both forward halves —
//! about 500 duplicated lines each, three ways. A fix or an optimization in
//! one had no way to reach the other two, and two of the three had already
//! drifted (see [`trunk_layer_count`]). Here the trunk is written once and
//! the architecture modules supply only their FFN, through [`HybridFfn`].
//!
//! ## The layer shape
//!
//! Every layer is a standard pre-norm block either way — `x +=
//! sub(rmsnorm(x)); x += ffn(rmsnorm(x))` — and only the `sub` differs:
//!
//! - **Full-attention layers** (every `full_attention_interval`-th, and the
//!   file may instead name them outright in `attention.recurrent_layers`):
//!   a *joint* query+gate projection (`attn_q`'s output is `[Q_h, gate_h]`
//!   interleaved per head), Q/K-norm, partial rotary (`rope.dimension_count`
//!   is a fraction of `attention.key_length` here), standard GQA, then the
//!   attention output is gated by `sigmoid(gate)` before the output
//!   projection.
//! - **Linear-attention (gated-DeltaNet) layers**: a joint QKV projection
//!   through a causal depthwise conv1d + SiLU, per-head L2-normed Q/K, a
//!   scalar-per-head softplus-gated decay, and a delta-rule recurrent state
//!   update — implemented here only in its *autoregressive*
//!   (one-token-at-a-time) form, not the chunked/parallel form real
//!   `llama.cpp` also has. The two are mathematically identical (chunking
//!   is a prefill-throughput optimization, not different math — confirmed
//!   by reading `build_delta_net_chunking` and
//!   `build_delta_net_autoregressive` side by side), so this is a real,
//!   deliberate, documented scope reduction (slower prompt processing on
//!   long prompts, not a correctness gap), not a shortcut.
//!
//! ## Tensor-layout variation this absorbs
//!
//! The three architectures name the recurrent layer's projections
//! differently, and [`RecurrentWeights::load`] takes whichever a file
//! carries rather than making each architecture module decide:
//!
//! - Recurrent QKV and the output gate `z` are either the split
//!   `attn_qkv.weight` + `attn_gate.weight`, the same pair concatenated
//!   into one `attn_qkv_gate.weight`, or one fused `ssm_in.weight` whose
//!   rows interleave the two per key head.
//! - Beta and alpha are either the split `ssm_beta.weight` +
//!   `ssm_alpha.weight`, or one packed `ssm_ba.weight` /
//!   `ssm_beta_alpha.weight`. On `qwen3next` the packed rows interleave
//!   the two per K/V group (see [`split_beta_alpha`]); elsewhere they are
//!   all beta rows then all alpha rows, read as two views of the tensor.
//!
//! ## Hadamard-folded releases
//!
//! Prism ML's `Ternary-Bonsai-2` files are `qwen35` with every projection
//! stored in a rotated input basis (`prism.hadamard.*` — see
//! `engine::hadamard`). The trunk carries a [`Rotation`] beside each
//! matmul whose weight the file folds, and applies it to that matmul's
//! input on the host right before the dispatch: one rotation per *input*,
//! shared by every projection that reads it (Q/K/V, gate/up, the joint
//! QKV and gate), the inverse on each looked-up embedding row, and the
//! tiled→grouped head reorder on the delta-net output when the file asks
//! for it. Weights the file does not fold get `None` and cost nothing.
//! The MoE FFN claims no folded weight, so a folded MoE file is refused at
//! load rather than served with its experts in the wrong basis.
//!
//! ## Not implemented
//!
//! **NextN/MTP** (speculative-decoding-only extra decoder blocks): the
//! trunk is the `block_count` layers a file declares *less* its
//! `nextn_predict_layers`, so an MTP block is never touched whether it sits
//! past `block_count` or is counted inside it — see [`trunk_layer_count`].
//!
//! **Multi-section RoPE** ("M-RoPE"/"IMRoPE", `rope.dimension_sections`) is
//! implemented as plain NEOX rope: for text-only input every rope "position
//! channel" (t/h/w/e) carries the same linear position, at which point the
//! sections mechanism (confirmed by reading `ggml_mrope_cache_init`) is a
//! no-op — it only matters for genuinely multi-axis (vision/video) position
//! input, which this engine doesn't accept.

use anyhow::{Context, Result, bail};
use std::sync::Arc;

use rayon::prelude::*;

use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::decode_stages::{self, Stage};
use crate::engine::hadamard::{self, FoldLedger, Rotation};
use crate::engine::kv_cache::{KvCache, LayerCache, RecurrentSpec};
use crate::engine::loader::{ExpertQuantMatrix, LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::moe_stats;
use crate::engine::tensor;

/// Everything the trunk's two forward halves need from a file's
/// hyper-parameters, read once at load rather than per layer.
pub struct Dims {
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// `attention.key_length` — the *attention* head dimension, distinct
    /// from the gated-DeltaNet one below.
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub rms_eps: f32,
    pub ssm_d_conv: usize,
    /// `head_k_dim == head_v_dim` for gated-DeltaNet (required by the
    /// recurrence itself).
    pub ssm_head_dim: usize,
    /// Number of K/V "groups" the causal conv1d/Q/K live in
    /// (`ssm.group_count`) — smaller than `ssm_dt_rank` (the number of
    /// value heads); a K/V group is reused across `ssm_dt_rank /
    /// ssm_n_group` value heads, tiled or in a row by architecture
    /// ([`Self::grouped_v_heads`]).
    pub ssm_n_group: usize,
    pub ssm_dt_rank: usize,
    /// Which key head a value head reads: `qwen3next` repeats each key head
    /// for its `ssm_dt_rank / ssm_n_group` value heads in a row (value head
    /// `h` reads key head `h / rep`, `llama.cpp`'s repeat-interleave), where
    /// `qwen35` and `qwen35moe` tile them (`h % ssm_n_group`). Getting it
    /// wrong pairs most value heads with another head's keys, and the model
    /// drifts off after a few right tokens.
    pub grouped_v_heads: bool,
}

impl Dims {
    pub fn from_loaded(loaded: &LoadedModel) -> Result<Self> {
        let head_dim = loaded
            .metadata_u64("attention.key_length")
            .context("missing attention.key_length")? as usize;
        let ssm_d_conv = loaded
            .metadata_u64("ssm.conv_kernel")
            .context("missing ssm.conv_kernel")? as usize;
        let ssm_head_dim = loaded
            .metadata_u64("ssm.state_size")
            .context("missing ssm.state_size")? as usize;
        let ssm_n_group = loaded
            .metadata_u64("ssm.group_count")
            .context("missing ssm.group_count")? as usize;
        let ssm_dt_rank = loaded
            .metadata_u64("ssm.time_step_rank")
            .context("missing ssm.time_step_rank")? as usize;

        anyhow::ensure!(
            ssm_dt_rank > 0 && ssm_n_group > 0,
            "ssm.time_step_rank and ssm.group_count must be nonzero"
        );
        anyhow::ensure!(
            ssm_dt_rank.is_multiple_of(ssm_n_group),
            "ssm.time_step_rank {ssm_dt_rank} must be a multiple of ssm.group_count {ssm_n_group}"
        );
        // Optional in this family's older conversions; when a file does
        // carry it, it is a redundant statement of `state_size *
        // time_step_rank` and disagreeing with it means one of the three was
        // misread.
        if let Some(inner) = loaded.metadata_u64("ssm.inner_size") {
            anyhow::ensure!(
                inner as usize == ssm_head_dim * ssm_dt_rank,
                "ssm.inner_size ({inner}) should be ssm.state_size ({ssm_head_dim}) * ssm.time_step_rank ({ssm_dt_rank})"
            );
        }

        Ok(Self {
            n_embd: loaded.config.n_embd,
            n_head: loaded.config.n_head,
            n_head_kv: loaded.config.n_head_kv,
            head_dim,
            rope_dim: loaded.config.rope_dim,
            rope_freq_base: loaded.config.rope_freq_base,
            rms_eps: loaded.config.rms_eps,
            ssm_d_conv,
            ssm_head_dim,
            ssm_n_group,
            ssm_dt_rank,
            grouped_v_heads: loaded.config.architecture == "qwen3next",
        })
    }

    pub fn key_dim(&self) -> usize {
        self.ssm_head_dim * self.ssm_n_group
    }

    pub fn value_dim(&self) -> usize {
        self.ssm_head_dim * self.ssm_dt_rank
    }

    pub fn conv_channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }
}

/// The number of *trunk* layers in `loaded` — `block_count` less
/// `nextn_predict_layers`.
///
/// `block_count` counts the multi-token-prediction blocks too when a release
/// ships one, and the releases that ship one put it *inside* the count
/// rather than past the end: the last block is an MTP head carrying only
/// `ffn_*`, `post_attention_norm` and `nextn.*` tensors, so running it as a
/// trunk layer fails on the attention tensors it does not have. A file with
/// no MTP head is unaffected — the key is absent and this is a subtraction
/// of zero.
///
/// This was `qwen35moe`-only before the trunk was shared, which is exactly
/// the drift a shared trunk removes: `Qwen3.8-27B` is a `qwen35` *dense*
/// file with `nextn_predict_layers = 1`, and it failed to load on
/// `blk.64.attn_qkv.weight` — the MTP block, read as layer 64 of 65.
pub fn trunk_layer_count(loaded: &LoadedModel) -> Result<usize> {
    loaded
        .config
        .n_layer
        .checked_sub(loaded.metadata_u64("nextn_predict_layers").unwrap_or(0) as usize)
        .filter(|&n| n > 0)
        .context("nextn_predict_layers is not smaller than block_count")
}

/// Which of the `n_layer` trunk layers are gated-DeltaNet (linear
/// attention) rather than full attention. A file may name them outright;
/// otherwise every `full_attention_interval`-th layer is full attention and
/// the rest are recurrent.
pub fn recurrent_layer_mask(loaded: &LoadedModel, n_layer: usize) -> Vec<bool> {
    let interval = loaded.metadata_u64("full_attention_interval").unwrap_or(4) as usize;
    loaded
        .metadata_array_u64("attention.recurrent_layers")
        .map(|arr| arr.iter().map(|&v| v != 0).collect())
        .unwrap_or_else(|| {
            (0..n_layer)
                .map(|i| interval == 0 || (i + 1) % interval != 0)
                .collect()
        })
}

/// A full-attention layer of the trunk: the sub-layer itself, plus the two
/// RMSNorms this trunk brackets it and its FFN with.
pub struct FullAttnWeights {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    attn: FullAttn,
}

/// One full-attention sub-layer's projections — everything *between* the
/// norms that bracket it, and nothing about those norms.
///
/// Split out from [`FullAttnWeights`] because [`super::qwen4exp`] runs this
/// exact computation with no pre-norm at all: its residual stream is
/// `hyper_connection.count` parallel streams, and the mixer that collapses
/// them into the one vector a sub-layer reads is also the only
/// normalization that sub-layer gets. From the joint query+gate projection
/// through to the output projection the two are the same, so it is written
/// once here rather than copied — the same reason this module exists at
/// all.
pub struct FullAttn {
    /// The query projection, `[n_embd → n_head · head_dim]`, and the
    /// attention output's sigmoid gate, the same shape. The file holds the
    /// two as one tensor, per head `[Q(head_dim), gate(head_dim)]`
    /// interleaved; they are split at load (`QuantMatrix::deinterleave`)
    /// so each is one projection with a contiguous output — what the
    /// fused device chain's gate wants, and what spares the host the
    /// per-head shuffle the joint form needed.
    wq: QuantMatrix,
    wgate: QuantMatrix,
    attn_q_norm: Vec<f32>,
    wk: QuantMatrix,
    attn_k_norm: Vec<f32>,
    wv: QuantMatrix,
    wo: QuantMatrix,
    /// The fold on the normed input `wq`/`wk`/`wv` all read, and on the
    /// gated attention output `wo` reads — `None` on an unfolded file.
    qkv_in: Option<Rotation>,
    o_in: Option<Rotation>,
    /// Dense index into `KvCache::layers` (every full-attention layer has
    /// its own cache — no cross-layer sharing in this architecture).
    pub cache_index: usize,
}

/// Where a recurrent layer's per-head beta and alpha come from — two
/// projections, or one whose rows interleave them.
enum BetaAlpha {
    Split {
        beta: QuantMatrix,
        alpha: QuantMatrix,
    },
    Packed(QuantMatrix),
}

/// A gated-DeltaNet layer of the trunk: the sub-layer itself, plus the two
/// RMSNorms this trunk brackets it and its FFN with.
pub struct RecurrentWeights {
    attn_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    recurrent: Recurrent,
}

/// One gated-DeltaNet sub-layer's weights — everything *between* the norms
/// that bracket it, for the same reason [`FullAttn`] is split out.
pub struct Recurrent {
    /// Joint Q/K/V mix: `[q(key_dim), k(key_dim), v(value_dim)]`.
    wqkv: QuantMatrix,
    wqkv_gate: QuantMatrix,
    beta_alpha: BetaAlpha,
    /// `[conv_channels, d_conv]`, channel-major (ggml's own tensor order).
    ssm_conv1d: Vec<f32>,
    /// `[num_v_heads]` — added to the alpha projection before softplus.
    ssm_dt_bias: Vec<f32>,
    /// `[num_v_heads]` — per-head learned decay scale (typically negative;
    /// `exp(softplus(alpha + dt_bias) * ssm_a)` is the per-head decay).
    ssm_a: Vec<f32>,
    /// `[head_v_dim]` — the gated output RMSNorm's learned weight.
    ssm_norm: Vec<f32>,
    ssm_out: QuantMatrix,
    /// The folds on the three inputs this sub-layer projects from: the
    /// normed input as read by the QKV mix and the gate, the same input as
    /// read by beta/alpha, and the gated delta-net output `ssm_out` reads.
    /// A file folds the first and third and leaves beta/alpha alone; the
    /// second is carried so that a file which did fold them would still be
    /// served right rather than refused.
    qkv_in: Option<Rotation>,
    ba_in: Option<Rotation>,
    out_in: Option<Rotation>,
    /// Dense index into `KvCache::recurrent`.
    pub cache_index: usize,
}

/// What multiplies a gated-DeltaNet layer's normed output — the one
/// numerical difference between this trunk's own architectures and
/// [`super::qwen4exp`]'s otherwise identical delta net.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputGate {
    /// `silu(z)` — `qwen35`, `qwen35moe`, `qwen3next`.
    Silu,
    /// `sigmoid(z)` — `qwen4exp` (its `build_norm_gated`).
    Sigmoid,
}

impl OutputGate {
    fn apply(self, z: f32) -> f32 {
        match self {
            Self::Silu => tensor::silu(z),
            Self::Sigmoid => tensor::sigmoid(z),
        }
    }
}

/// Per-layer tensor readers, so a loader body reads
/// `blk.{i}.<suffix>` without repeating the name-building three times per
/// architecture.
pub struct LayerTensors<'a> {
    pub loaded: &'a LoadedModel,
    pub i: usize,
}

impl LayerTensors<'_> {
    pub fn vec(&self, suffix: &str) -> Result<Vec<f32>> {
        let name = format!("blk.{}.{suffix}", self.i);
        Ok(self
            .loaded
            .tensor(&name)
            .with_context(|| format!("loading {name}"))?
            .0)
    }

    pub fn matrix(&self, suffix: &str) -> Result<QuantMatrix> {
        let name = format!("blk.{}.{suffix}", self.i);
        self.loaded
            .matrix(&name)
            .with_context(|| format!("loading {name}"))
    }

    pub fn expert_matrix(&self, suffix: &str) -> Result<ExpertQuantMatrix> {
        let name = format!("blk.{}.{suffix}", self.i);
        self.loaded
            .expert_matrix(&name)
            .with_context(|| format!("loading {name}"))
    }

    pub fn has(&self, suffix: &str) -> bool {
        self.loaded.has_tensor(&format!("blk.{}.{suffix}", self.i))
    }

    /// The full tensor name, for the fold ledger.
    pub fn name(&self, suffix: &str) -> String {
        format!("blk.{}.{suffix}", self.i)
    }
}

impl FullAttnWeights {
    fn load(t: &LayerTensors<'_>, cache_index: usize, fold: &mut FoldLedger<'_>) -> Result<Self> {
        Ok(Self {
            attn_norm: t.vec("attn_norm.weight")?,
            post_attention_norm: t.vec("post_attention_norm.weight")?,
            attn: FullAttn::load(t, cache_index, fold)?,
        })
    }
}

impl FullAttn {
    pub fn load(
        t: &LayerTensors<'_>,
        cache_index: usize,
        fold: &mut FoldLedger<'_>,
    ) -> Result<Self> {
        let wq_joint = t.matrix("attn_q.weight")?;
        let wo = t.matrix("attn_output.weight")?;
        let qkv_in = fold.shared_input(
            &[
                &t.name("attn_q.weight"),
                &t.name("attn_k.weight"),
                &t.name("attn_v.weight"),
            ],
            wq_joint.in_dim,
        )?;
        let o_in = fold.input(&t.name("attn_output.weight"), wo.in_dim, None)?;
        let attn_q_norm = t.vec("attn_q_norm.weight")?;
        let head_dim = attn_q_norm.len();
        if head_dim == 0 || !wq_joint.out_dim.is_multiple_of(2 * head_dim) {
            bail!(
                "{}: {} rows is not a whole number of [Q, gate] head pairs of {head_dim}",
                t.name("attn_q.weight"),
                wq_joint.out_dim
            );
        }
        Ok(Self {
            wq: wq_joint.deinterleave(head_dim, 0, 2),
            wgate: wq_joint.deinterleave(head_dim, 1, 2),
            attn_q_norm,
            wk: t.matrix("attn_k.weight")?,
            attn_k_norm: t.vec("attn_k_norm.weight")?,
            wv: t.matrix("attn_v.weight")?,
            wo,
            qkv_in,
            o_in,
            cache_index,
        })
    }

    /// The sub-layer itself: `normed` (`[n_tokens, n_embd]`, already
    /// whatever normalization the architecture puts in front of it) in, the
    /// vector to add back into the residual stream out.
    ///
    /// `selection`, when given, names per token exactly which cached
    /// positions that token may attend, in ascending order — the
    /// block-sparse key set [`super::qwen4exp`]'s indexer picks. `None` is
    /// ordinary causal attention over everything up to the token's own
    /// position, which is what this trunk's own three architectures do and
    /// what the shared (GPU-capable) `engine::attention` path implements.
    /// `slot` is the request's, which the device step caches its resources
    /// under.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        backend: &dyn Backend,
        dims: &Dims,
        cache: &mut KvCache,
        normed: &[f32],
        n_tokens: usize,
        start_pos: usize,
        selection: Option<&[Vec<usize>]>,
        slot: usize,
    ) -> Vec<f32> {
        let eps = dims.rms_eps;
        let head_dim = dims.head_dim;
        let n_head = dims.n_head;
        let n_head_kv = dims.n_head_kv;
        let kv_dim = n_head_kv * head_dim;

        // A folded file stores the projections in a rotated input basis;
        // rotate the one input they share, once. See `engine::hadamard`.
        let rotated = self.qkv_in.as_ref().map(|rot| {
            let mut x = normed.to_vec();
            rot.apply(&mut x, dims.n_embd);
            x
        });
        let normed = rotated.as_deref().unwrap_or(normed);

        // One token on a Vulkan device, plain causal attention: the whole
        // sub-layer from the rotated input — the four projections, the
        // norms, RoPE, the cache write, attention, the gate, the output
        // fold and `wo` — as one submission
        // (`VulkanBackend::fused_attention_layer`). The host sequence
        // below is what it replaces, and what runs when the device
        // declines.
        // A selected key set rides along as the step's gather table.
        let gathered = match selection {
            None => Some(None),
            Some([chosen]) if crate::engine::env::flag_on_unless_disabled("ORANGU_ATTN_GATHER") => {
                Some(Some(chosen.as_slice()))
            }
            Some(_) => None,
        };
        if n_tokens == 1
            && let Some(gathered) = gathered
            && crate::engine::env::flag_on_unless_disabled("ORANGU_FUSED_ATTN_LAYER")
            && let Some(vulkan) = backend.as_wgpu_on(self.wo.device())
        {
            let out = decode_stages::scope(Stage::Attn, || {
                vulkan.fused_attention_layer(
                    crate::engine::backend::vulkan::FusedAttentionLayerInput {
                        normed,
                        wq: &self.wq,
                        wgate: Some(&self.wgate),
                        wk: &self.wk,
                        wv: &self.wv,
                        q_norm: &self.attn_q_norm,
                        k_norm: &self.attn_k_norm,
                        n_head,
                        n_head_kv,
                        head_dim,
                        rope_dim: dims.rope_dim,
                        rope_freq_base: dims.rope_freq_base,
                        eps,
                        pos: start_pos,
                        o_rotation: self.o_in.as_ref(),
                        wo: &self.wo,
                        cache: &mut cache.layers[self.cache_index],
                        batch_slot: slot,
                        selection: gathered,
                        window: None,
                        sinks: None,
                    },
                )
            });
            if let Some(out) = out {
                return out;
            }
        }

        // Q, the gate, K and V are all independent projections of the same
        // normed input — one batched dispatch instead of four sequential
        // round-trips (see `Backend::matmul_batch`).
        let projected = decode_stages::scope(Stage::AttnProject, || {
            backend.matmul_batch(&[
                MatmulOp {
                    x: normed,
                    n_tokens,
                    w: &self.wq,
                },
                MatmulOp {
                    x: normed,
                    n_tokens,
                    w: &self.wgate,
                },
                MatmulOp {
                    x: normed,
                    n_tokens,
                    w: &self.wk,
                },
                MatmulOp {
                    x: normed,
                    n_tokens,
                    w: &self.wv,
                },
            ])
        });
        let mut qgkv = projected;
        let v = qgkv.pop().unwrap();
        let mut k = qgkv.pop().unwrap();
        let gate = qgkv.pop().unwrap();
        let mut q = qgkv.pop().unwrap();
        tensor::rmsnorm_inplace(&mut q, &self.attn_q_norm, n_tokens * n_head, head_dim, eps);
        for t in 0..n_tokens {
            let pos = start_pos + t;
            tensor::rope_apply_inplace(
                &mut q[t * n_head * head_dim..(t + 1) * n_head * head_dim],
                n_head,
                head_dim,
                dims.rope_dim,
                pos,
                dims.rope_freq_base,
            );
        }

        tensor::rmsnorm_inplace(
            &mut k,
            &self.attn_k_norm,
            n_tokens * n_head_kv,
            head_dim,
            eps,
        );

        let layer_cache = &mut cache.layers[self.cache_index];
        // Rows a fused decode step wrote to the device alone come home
        // before this pass appends behind them and reads them on the host.
        // A prefill chunk's rows still in flight are the deferred fill's to
        // bring, and stay as they are.
        if layer_cache.has_device_only_rows()
            && let Some(vulkan) = backend.as_wgpu_on(self.wo.device())
        {
            vulkan.fetch_layer_kv_rows(layer_cache);
        }
        for t in 0..n_tokens {
            let pos = start_pos + t;
            tensor::rope_apply_inplace(
                &mut k[t * kv_dim..(t + 1) * kv_dim],
                n_head_kv,
                head_dim,
                dims.rope_dim,
                pos,
                dims.rope_freq_base,
            );
            layer_cache.push(
                &k[t * kv_dim..(t + 1) * kv_dim],
                &v[t * kv_dim..(t + 1) * kv_dim],
            );
        }

        let scale = 1.0 / (head_dim as f32).sqrt();
        let mut attn_out: Vec<f32> = Vec::new();
        match selection {
            // Plain causal attention, on the GPU when the batch is wide
            // enough -- `engine::attention` owns that choice for every
            // architecture.
            None => {
                crate::engine::attention::attention(
                    &mut attn_out,
                    &q,
                    layer_cache,
                    &crate::engine::attention::Params {
                        backend,
                        // This layer's card — see `attention::Params::device`.
                        device: self.wo.device(),
                        n_head,
                        n_head_kv,
                        head_dim,
                        scale,
                        causal: true,
                        n_swa: 0,
                        start_pos,
                        n_tokens,
                    },
                    |t| (0, start_pos + t),
                );
            }
            // A gathered key set cannot be expressed as a window, so the
            // shared path has nothing to offer here and this is the plain
            // per-head softmax over the chosen rows.
            Some(chosen) => {
                attn_out = decode_stages::scope(Stage::AttnRead, || {
                    attend_selected(&q, layer_cache, chosen, dims, scale)
                });
            }
        }
        // Gate the attention output (sigmoid), then project.
        for (o, &g) in attn_out.iter_mut().zip(gate.iter()) {
            *o *= tensor::sigmoid(g);
        }
        if let Some(rot) = &self.o_in {
            rot.apply(&mut attn_out, n_head * head_dim);
        }
        decode_stages::scope(Stage::AttnOut, || {
            backend.matmul(&attn_out, n_tokens, &self.wo)
        })
    }
}

impl RecurrentWeights {
    fn load(
        t: &LayerTensors<'_>,
        dims: &Dims,
        cache_index: usize,
        fold: &mut FoldLedger<'_>,
    ) -> Result<Self> {
        Ok(Self {
            attn_norm: t.vec("attn_norm.weight")?,
            post_attention_norm: t.vec("post_attention_norm.weight")?,
            recurrent: Recurrent::load(t, dims, cache_index, fold)?,
        })
    }
}

impl Recurrent {
    pub fn load(
        t: &LayerTensors<'_>,
        dims: &Dims,
        cache_index: usize,
        fold: &mut FoldLedger<'_>,
    ) -> Result<Self> {
        let qkv_out_dim = dims.conv_channels();
        let value_dim = dims.value_dim();
        let n_embd = dims.n_embd;
        let (wqkv, wqkv_gate, qkv_in) = if t.has("attn_qkv.weight") {
            let qkv_in = fold.shared_input(
                &[&t.name("attn_qkv.weight"), &t.name("attn_gate.weight")],
                n_embd,
            )?;
            (
                t.matrix("attn_qkv.weight")?,
                t.matrix("attn_gate.weight")?,
                qkv_in,
            )
        } else if t.has("attn_qkv_gate.weight") {
            // The split pair stored as one tensor: every `attn_qkv` row,
            // then every `attn_gate` row. Both halves are views of it.
            let merged = t.matrix("attn_qkv_gate.weight")?;
            anyhow::ensure!(
                merged.out_dim == qkv_out_dim + value_dim,
                "blk.{}.attn_qkv_gate.weight has out_dim {}, expected {}",
                t.i,
                merged.out_dim,
                qkv_out_dim + value_dim,
            );
            let qkv_in = fold.input(&t.name("attn_qkv_gate.weight"), n_embd, None)?;
            (
                merged.rows(0, qkv_out_dim),
                merged.rows(qkv_out_dim, value_dim),
                qkv_in,
            )
        } else {
            // One fused projection carrying the QKV mix and the output gate
            // `z`, packed per key head — `[q, k, v, z]` for each, `v` and `z`
            // that head's value heads in a row (`llama.cpp`'s
            // `build_qkvz`) — regrouped here into the `[q | k | v]` the conv
            // reads and `z` on its own.
            let mixed = t.matrix("ssm_in.weight")?;
            anyhow::ensure!(
                mixed.out_dim == qkv_out_dim + value_dim,
                "blk.{}.ssm_in.weight has out_dim {}, expected {}",
                t.i,
                mixed.out_dim,
                qkv_out_dim + value_dim,
            );
            let qkv_in = fold.input(&t.name("ssm_in.weight"), n_embd, None)?;
            let hd = dims.ssm_head_dim;
            let n_k = dims.ssm_n_group;
            let rep_rows = hd * (dims.ssm_dt_rank / n_k);
            let block = 2 * hd + 2 * rep_rows;
            let runs = |offset: usize, count: usize| -> Vec<(usize, usize)> {
                (0..n_k).map(|kh| (kh * block + offset, count)).collect()
            };
            let mut qkv = runs(0, hd);
            qkv.extend(runs(hd, hd));
            qkv.extend(runs(2 * hd, rep_rows));
            (
                mixed.gather_rows(&qkv),
                mixed.gather_rows(&runs(2 * hd + rep_rows, rep_rows)),
                qkv_in,
            )
        };

        let (beta_alpha, ba_in) = if t.has("ssm_beta.weight") {
            let ba_in = fold.shared_input(
                &[&t.name("ssm_beta.weight"), &t.name("ssm_alpha.weight")],
                n_embd,
            )?;
            (
                BetaAlpha::Split {
                    beta: t.matrix("ssm_beta.weight")?,
                    alpha: t.matrix("ssm_alpha.weight")?,
                },
                ba_in,
            )
        } else {
            let packed_name = if t.has("ssm_ba.weight") {
                "ssm_ba.weight"
            } else {
                "ssm_beta_alpha.weight"
            };
            let packed = t.matrix(packed_name)?;
            let ba_in = fold.input(&t.name(packed_name), n_embd, None)?;
            anyhow::ensure!(
                packed.out_dim == 2 * dims.ssm_dt_rank,
                "blk.{}'s packed beta/alpha projection has out_dim {}, expected {}",
                t.i,
                packed.out_dim,
                2 * dims.ssm_dt_rank,
            );
            // `qwen3next` interleaves the two per K/V group, the layout
            // [`split_beta_alpha`] reads. Every other architecture stores
            // all beta rows, then all alpha rows: the split pair in one
            // tensor, so both halves are views of it and the layer takes
            // the split pair's paths, the one-submission device step
            // included.
            if dims.grouped_v_heads {
                (BetaAlpha::Packed(packed), ba_in)
            } else {
                let n_v = dims.ssm_dt_rank;
                (
                    BetaAlpha::Split {
                        beta: packed.rows(0, n_v),
                        alpha: packed.rows(n_v, n_v),
                    },
                    ba_in,
                )
            }
        };

        // The delta-net output is `[head_dim, n_v]` per token in tiled head
        // order — the geometry a `gdn_v_grouped` fold needs to regroup it.
        let out_in = fold.input(
            &t.name("ssm_out.weight"),
            value_dim,
            Some((dims.ssm_dt_rank, dims.ssm_n_group)),
        )?;

        Ok(Self {
            wqkv,
            wqkv_gate,
            beta_alpha,
            ssm_conv1d: t.vec("ssm_conv1d.weight")?,
            ssm_dt_bias: t.vec("ssm_dt.bias")?,
            ssm_a: t.vec("ssm_a")?,
            ssm_norm: t.vec("ssm_norm.weight")?,
            ssm_out: t.matrix("ssm_out.weight")?,
            qkv_in,
            ba_in,
            out_in,
            cache_index,
        })
    }

    /// [`Self::forward`] for a verify's rows on the device
    /// ([`Self::forward_rows`]), with the state behind each row kept for a
    /// rollback. Only while the cache keeps a verify's rows; `None`, with
    /// nothing stepped, otherwise or where the device declines.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_verify_rows(
        &self,
        backend: &dyn Backend,
        dims: &Dims,
        cache: &mut KvCache,
        normed: &[f32],
        n_tokens: usize,
        gate: OutputGate,
        slot: usize,
    ) -> Option<Vec<f32>> {
        if n_tokens < 2 || !cache.recurrent[self.cache_index].keeps_rows() {
            return None;
        }
        self.forward_rows(backend, dims, cache, normed, n_tokens, gate, slot, true)
    }

    /// Several tokens' rows through the sub-layer on the device
    /// (`VulkanBackend::recurrent_rows_from_host`): the projections once over
    /// every row, the conv step and the delta rule walking the rows in one
    /// dispatch each, `ssm_out`, and one readback — the state stepped on the
    /// device, and with `keep_rows` the state behind each row kept as well.
    /// `None`, with nothing stepped, where the device declines.
    #[allow(clippy::too_many_arguments)]
    fn forward_rows(
        &self,
        backend: &dyn Backend,
        dims: &Dims,
        cache: &mut KvCache,
        normed: &[f32],
        n_tokens: usize,
        gate: OutputGate,
        slot: usize,
        keep_rows: bool,
    ) -> Option<Vec<f32>> {
        let vulkan = backend.as_wgpu_on(self.ssm_out.device())?;
        let BetaAlpha::Split { beta, alpha } = &self.beta_alpha else {
            return None;
        };
        let conv_channels = 2 * dims.key_dim() + dims.value_dim();
        decode_stages::scope(Stage::RecurrentOut, || {
            vulkan.recurrent_rows_from_host(
                normed,
                n_tokens,
                keep_rows,
                crate::engine::backend::vulkan::RecurrentLayerInput {
                    normed: &[],
                    qkv_rotation: self.qkv_in.as_ref(),
                    ba_rotation: self.ba_in.as_ref(),
                    wqkv: &self.wqkv,
                    wgate: &self.wqkv_gate,
                    wbeta: beta,
                    walpha: alpha,
                    conv_kernel: &self.ssm_conv1d,
                    d_conv: self.ssm_conv1d.len() / conv_channels,
                    dt_bias: &self.ssm_dt_bias,
                    ssm_a: &self.ssm_a,
                    state: cache.recurrent[self.cache_index].device_step(),
                    ssm_norm: &self.ssm_norm,
                    eps: dims.rms_eps,
                    sigmoid_gate: gate == OutputGate::Sigmoid,
                    grouped: dims.grouped_v_heads,
                    n_k: dims.ssm_n_group,
                    n_v: dims.ssm_dt_rank,
                    head_dim: dims.ssm_head_dim,
                    out_rotation: self.out_in.as_ref(),
                    ssm_out: &self.ssm_out,
                    batch_slot: slot,
                },
            )
        })
    }

    /// The sub-layer itself: `normed` (`[n_tokens, n_embd]`) in, the vector
    /// to add back into the residual stream out. `gate` picks the output
    /// gate's nonlinearity — see [`OutputGate`]; `slot` is the request's,
    /// which the device step caches its resources under.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        backend: &dyn Backend,
        dims: &Dims,
        cache: &mut KvCache,
        normed: &[f32],
        n_tokens: usize,
        gate: OutputGate,
        slot: usize,
    ) -> Vec<f32> {
        let eps = dims.rms_eps;
        let key_dim = dims.key_dim();
        let value_dim = dims.value_dim();
        let head_dim = dims.ssm_head_dim;
        let n_k_heads = dims.ssm_n_group;
        let n_v_heads = dims.ssm_dt_rank;
        let q_scale = 1.0 / (head_dim as f32).sqrt();

        // One token on a Vulkan device: the whole sub-layer — the fold, the
        // four projections, the conv step, the norms, the delta rule and
        // `ssm_out` — as one submission with the state resident there
        // (`VulkanBackend::fused_recurrent_layer`). The host sequence below
        // is what it replaces, and what runs when the device declines.
        if n_tokens == 1
            && let Some(vulkan) = backend.as_wgpu_on(self.ssm_out.device())
            && let BetaAlpha::Split { beta, alpha } = &self.beta_alpha
        {
            let conv_channels = 2 * key_dim + value_dim;
            let out = decode_stages::scope(Stage::RecurrentOut, || {
                vulkan.fused_recurrent_layer(crate::engine::backend::vulkan::RecurrentLayerInput {
                    normed,
                    qkv_rotation: self.qkv_in.as_ref(),
                    ba_rotation: self.ba_in.as_ref(),
                    wqkv: &self.wqkv,
                    wgate: &self.wqkv_gate,
                    wbeta: beta,
                    walpha: alpha,
                    conv_kernel: &self.ssm_conv1d,
                    d_conv: self.ssm_conv1d.len() / conv_channels,
                    dt_bias: &self.ssm_dt_bias,
                    ssm_a: &self.ssm_a,
                    state: cache.recurrent[self.cache_index].device_step(),
                    ssm_norm: &self.ssm_norm,
                    eps,
                    sigmoid_gate: gate == OutputGate::Sigmoid,
                    grouped: dims.grouped_v_heads,
                    n_k: n_k_heads,
                    n_v: n_v_heads,
                    head_dim,
                    out_rotation: self.out_in.as_ref(),
                    ssm_out: &self.ssm_out,
                    batch_slot: slot,
                })
            });
            if let Some(out) = out {
                return out;
            }
        }

        // Several tokens on a Vulkan device — a prompt chunk on a trunk
        // whose layer loop runs on the host (a mixture's) — take the same
        // sub-layer over every row as one submission
        // (`Self::forward_rows`), the delta rule walking them on the card.
        if n_tokens > 1
            && crate::engine::env::flag_on_unless_disabled("ORANGU_HYBRID_ROWS")
            && let Some(out) = self.forward_rows(
                backend,
                dims,
                cache,
                normed,
                n_tokens,
                gate,
                slot,
                cache.recurrent[self.cache_index].keeps_rows(),
            )
        {
            return out;
        }

        // A folded file stores the QKV mix and the gate in a rotated input
        // basis, and (in principle) beta/alpha in another; each distinct
        // rotation of the shared normed input is taken once. See
        // `engine::hadamard`.
        let rotate = |rot: &Rotation| {
            let mut x = normed.to_vec();
            rot.apply(&mut x, dims.n_embd);
            x
        };
        let qkv_rotated = self.qkv_in.as_ref().map(rotate);
        let ba_rotated = match (&self.ba_in, &self.qkv_in) {
            (Some(ba), Some(qkv)) if ba.same_as(qkv) => None,
            (Some(ba), _) => Some(rotate(ba)),
            (None, _) => None,
        };
        let normed_qkv = qkv_rotated.as_deref().unwrap_or(normed);
        let normed_ba = ba_rotated
            .as_deref()
            .or(if self.ba_in.is_some() {
                qkv_rotated.as_deref()
            } else {
                None
            })
            .unwrap_or(normed);

        // Every projection here is of the same normed input — one batched
        // dispatch instead of three or four sequential round-trips (see
        // `Backend::matmul_batch`).
        let mut ops = vec![
            MatmulOp {
                x: normed_qkv,
                n_tokens,
                w: &self.wqkv,
            },
            MatmulOp {
                x: normed_qkv,
                n_tokens,
                w: &self.wqkv_gate,
            },
        ];
        match &self.beta_alpha {
            BetaAlpha::Split { beta, alpha } => {
                ops.push(MatmulOp {
                    x: normed_ba,
                    n_tokens,
                    w: beta,
                });
                ops.push(MatmulOp {
                    x: normed_ba,
                    n_tokens,
                    w: alpha,
                });
            }
            BetaAlpha::Packed(packed) => ops.push(MatmulOp {
                x: normed_ba,
                n_tokens,
                w: packed,
            }),
        }
        let mut projected =
            decode_stages::scope(Stage::RecurrentProject, || backend.matmul_batch(&ops));
        let (mut beta, alpha) = match &self.beta_alpha {
            BetaAlpha::Split { .. } => {
                let alpha = projected.pop().unwrap();
                let beta = projected.pop().unwrap();
                (beta, alpha)
            }
            BetaAlpha::Packed(_) => {
                let mixed = projected.pop().unwrap();
                split_beta_alpha(&mixed, n_tokens, n_k_heads, n_v_heads)
            }
        };
        let z = projected.pop().unwrap();
        let qkv_mixed = projected.pop().unwrap();

        for b in beta.iter_mut() {
            *b = tensor::sigmoid(*b);
        }
        let mut decay = vec![0f32; n_tokens * n_v_heads];
        for t in 0..n_tokens {
            for h in 0..n_v_heads {
                let a = alpha[t * n_v_heads + h] + self.ssm_dt_bias[h];
                let log_decay = tensor::softplus(a) * self.ssm_a[h];
                decay[t * n_v_heads + h] = log_decay.exp();
            }
        }

        // Every position's gated output, gathered before any of it is
        // projected.
        //
        // The recurrence forces the loop below to walk positions in order —
        // each one's state depends on the last — but `ssm_out` does not: it
        // is applied to each position's output independently. Projecting
        // inside the loop therefore issued **one matmul per position per
        // layer**, which at a 512-token prefill is fifteen thousand
        // matrix-*vector* products against a 4.5 MiB weight that is read in
        // full for every one of them. Gathering first turns them into one
        // matrix-matrix product per layer that reads the weight once.
        //
        // At decode this is a `n_tokens == 1` buffer and the identical single
        // call, bit for bit. At prefill it takes the same coarser activation
        // quantization every other multi-token matmul in the engine already
        // takes — see `Backend::matmul_decode`.
        let mut attn_all = vec![0f32; n_tokens * value_dim];
        let ssm_state = &mut cache.recurrent[self.cache_index];
        // The delta rule and its output projection are timed separately: the
        // first is scalar and sequential, the second is a device submission,
        // and a breakdown that charged them to one line would hide exactly
        // the difference worth seeing. See `engine::decode_stages`.
        // A prompt walks each value head through every token as one task
        // (`delta_prompt`); a verify keeping its rows needs every head's
        // state between rows, and one token may take the device, so both
        // step token by token.
        if n_tokens > 1 && !ssm_state.keeps_rows() {
            decode_stages::scope(Stage::RecurrentDelta, || {
                self.delta_prompt(
                    dims,
                    ssm_state,
                    &qkv_mixed,
                    n_tokens,
                    &beta,
                    &decay,
                    &z,
                    gate,
                    &mut attn_all,
                )
            });
        } else {
            for t in 0..n_tokens {
                let mixed =
                    &qkv_mixed[t * (2 * key_dim + value_dim)..(t + 1) * (2 * key_dim + value_dim)];
                let mut conv_out = decode_stages::scope(Stage::RecurrentDelta, || {
                    ssm_state.conv_step(mixed, &self.ssm_conv1d)
                });
                for v in conv_out.iter_mut() {
                    *v = tensor::silu(*v);
                }
                let (q_conv, rest) = conv_out.split_at_mut(key_dim);
                let (k_conv, v_conv) = rest.split_at_mut(key_dim);
                debug_assert_eq!(v_conv.len(), value_dim);

                for h in 0..n_k_heads {
                    tensor::l2_norm_inplace(&mut q_conv[h * head_dim..(h + 1) * head_dim], eps);
                    tensor::l2_norm_inplace(&mut k_conv[h * head_dim..(h + 1) * head_dim], eps);
                }
                for v in q_conv.iter_mut() {
                    *v *= q_scale;
                }

                // Reborrowed shared: the fan-out below reads all three from every
                // head at once, and `split_at_mut` handed them over mutably.
                let (q_conv, k_conv, v_conv) = (&*q_conv, &*k_conv, &*v_conv);
                let beta_t = &beta[t * n_v_heads..(t + 1) * n_v_heads];
                let decay_t = &decay[t * n_v_heads..(t + 1) * n_v_heads];
                let z_t = &z[t * value_dim..(t + 1) * value_dim];

                // One token on a Vulkan/Metal device: the delta rule, the gated
                // norm, the fold and `ssm_out` as one submission
                // (`VulkanBackend::fused_recurrent_tail`), with the conv step and
                // the norms — a few thousand floats — done above. The host
                // sequence below is what it replaces, and what runs when the
                // device declines.
                if n_tokens == 1
                    && let Some(vulkan) = backend.as_wgpu_on(self.ssm_out.device())
                {
                    let tail = decode_stages::scope(Stage::RecurrentOut, || {
                        vulkan.fused_recurrent_tail(
                            crate::engine::backend::vulkan::GatedDeltaInput {
                                q: q_conv,
                                k: k_conv,
                                v: v_conv,
                                beta: beta_t,
                                decay: decay_t,
                                z: z_t,
                                state: ssm_state.device_step(),
                                ssm_norm: &self.ssm_norm,
                                eps,
                                sigmoid_gate: gate == OutputGate::Sigmoid,
                                grouped: dims.grouped_v_heads,
                                n_k: n_k_heads,
                                n_v: n_v_heads,
                                head_dim,
                                out_rotation: self.out_in.as_ref(),
                                ssm_out: &self.ssm_out,
                                batch_slot: slot,
                            },
                        )
                    });
                    if let Some(out) = tail {
                        return out;
                    }
                }

                let attn_out = &mut attn_all[t * value_dim..(t + 1) * value_dim];
                decode_stages::scope(Stage::RecurrentDelta, || {
                    self.delta_token(
                        dims, ssm_state, q_conv, k_conv, v_conv, beta_t, decay_t, z_t, gate,
                        attn_out,
                    );
                    // The last row's state is the pass's own result.
                    if t + 1 < n_tokens {
                        ssm_state.keep_row();
                    }
                });
            }
        }

        if let Some(rot) = &self.out_in {
            rot.apply(&mut attn_all, value_dim);
        }
        decode_stages::scope(Stage::RecurrentOut, || {
            backend.matmul(&attn_all, n_tokens, &self.ssm_out)
        })
    }
}

impl Recurrent {
    /// A prompt's conv, norms, delta rule, gated norm and output gate: the
    /// per-token loop's arithmetic, reordered. The conv and the norms fan
    /// out over tokens; then each value head walks every token against its
    /// own state as one task, so the state stays in that core's cache and
    /// the pool is woken once a layer rather than once a token. Each head's
    /// sums run in the per-token loop's order, so the result is the same
    /// bit for bit. `attn_all` is the layer's `[n_tokens, value_dim]` output.
    #[allow(clippy::too_many_arguments)]
    fn delta_prompt(
        &self,
        dims: &Dims,
        ssm_state: &mut crate::engine::kv_cache::RecurrentLayerState,
        qkv_mixed: &[f32],
        n_tokens: usize,
        beta: &[f32],
        decay: &[f32],
        z: &[f32],
        gate: OutputGate,
        attn_all: &mut [f32],
    ) {
        let eps = dims.rms_eps;
        let key_dim = dims.key_dim();
        let value_dim = dims.value_dim();
        let head_dim = dims.ssm_head_dim;
        let n_k_heads = dims.ssm_n_group;
        let n_v_heads = dims.ssm_dt_rank;
        let q_scale = 1.0 / (head_dim as f32).sqrt();
        let channels = 2 * key_dim + value_dim;

        let mut conv = ssm_state.conv_sequence(qkv_mixed, n_tokens, &self.ssm_conv1d);
        conv.par_chunks_mut(channels).for_each(|row| {
            for v in row.iter_mut() {
                *v = tensor::silu(*v);
            }
            let (q, rest) = row.split_at_mut(key_dim);
            let k = &mut rest[..key_dim];
            for h in 0..n_k_heads {
                tensor::l2_norm_inplace(&mut q[h * head_dim..(h + 1) * head_dim], eps);
                tensor::l2_norm_inplace(&mut k[h * head_dim..(h + 1) * head_dim], eps);
            }
            for v in q.iter_mut() {
                *v *= q_scale;
            }
        });
        let conv = &conv;

        let grouped = dims.grouped_v_heads;
        let rep = dims.ssm_dt_rank / dims.ssm_n_group;
        let (states, state_size) = ssm_state.delta_states_mut();
        // `[n_v, n_tokens, head_dim]`: each head's rows are its own task's.
        let mut by_head = vec![0f32; n_v_heads * n_tokens * head_dim];
        states
            .par_chunks_mut(state_size)
            .zip(by_head.par_chunks_mut(n_tokens * head_dim))
            .enumerate()
            .for_each(|(vh, (state, outs))| {
                let kh = if grouped { vh / rep } else { vh % n_k_heads };
                let mut sk = vec![0f32; head_dim];
                let mut d = vec![0f32; head_dim];
                for (t, out) in outs.chunks_exact_mut(head_dim).enumerate() {
                    let row = &conv[t * channels..(t + 1) * channels];
                    let k_off = key_dim + kh * head_dim;
                    let v_off = 2 * key_dim + vh * head_dim;
                    delta_head_step(
                        state,
                        &row[kh * head_dim..(kh + 1) * head_dim],
                        &row[k_off..k_off + head_dim],
                        &row[v_off..v_off + head_dim],
                        beta[t * n_v_heads + vh],
                        decay[t * n_v_heads + vh],
                        out,
                        &mut sk,
                        &mut d,
                    );
                    tensor::rmsnorm_inplace(out, &self.ssm_norm, 1, head_dim, eps);
                    let z_h =
                        &z[t * value_dim + vh * head_dim..t * value_dim + (vh + 1) * head_dim];
                    for (o, zv) in out.iter_mut().zip(z_h.iter()) {
                        *o *= gate.apply(*zv);
                    }
                }
            });
        let by_head = &by_head;
        attn_all
            .par_chunks_mut(value_dim)
            .enumerate()
            .for_each(|(t, row)| {
                for (vh, dst) in row.chunks_exact_mut(head_dim).enumerate() {
                    let src = (vh * n_tokens + t) * head_dim;
                    dst.copy_from_slice(&by_head[src..src + head_dim]);
                }
            });
    }

    /// One token's delta rule, gated norm and output gate for every head —
    /// the host form, a fan-out over the heads. `attn_out` is this token's
    /// `[n_v, head_dim]` slice of the layer's output.
    #[allow(clippy::too_many_arguments)]
    fn delta_token(
        &self,
        dims: &Dims,
        ssm_state: &mut crate::engine::kv_cache::RecurrentLayerState,
        q_conv: &[f32],
        k_conv: &[f32],
        v_conv: &[f32],
        beta_t: &[f32],
        decay_t: &[f32],
        z_t: &[f32],
        gate: OutputGate,
        attn_out: &mut [f32],
    ) {
        let eps = dims.rms_eps;
        let head_dim = dims.ssm_head_dim;
        let n_k_heads = dims.ssm_n_group;
        let (states, state_size) = ssm_state.delta_states_mut();
        // One task per value head. The heads share only read-only inputs —
        // each owns its own state matrix and its own slice of the output —
        // so this is a fan-out with nothing to synchronize, and it was the
        // single largest sequential stage of a decode step before it became
        // one.
        //
        // `for_each_init` rather than an allocation per head: `sk` and `d`
        // are `head_dim` long and are refilled every head, so one buffer per
        // worker is reused across every head that worker takes.
        let grouped = dims.grouped_v_heads;
        let rep = dims.ssm_dt_rank / dims.ssm_n_group;
        let head_step =
            |scratch: &mut Vec<f32>, (vh, (state, out)): (usize, (&mut [f32], &mut [f32]))| {
                // Tiled (`qwen35`: `ggml_repeat`) or repeated in a row
                // (`qwen3next`: repeat-interleave) — see
                // [`Dims::grouped_v_heads`].
                let kh = if grouped { vh / rep } else { vh % n_k_heads };
                let (sk, d) = scratch.split_at_mut(head_dim);
                delta_head_step(
                    state,
                    &q_conv[kh * head_dim..(kh + 1) * head_dim],
                    &k_conv[kh * head_dim..(kh + 1) * head_dim],
                    &v_conv[vh * head_dim..(vh + 1) * head_dim],
                    beta_t[vh],
                    decay_t[vh],
                    out,
                    sk,
                    d,
                );
                // Gated RMSNorm, per head: rmsnorm(out) * gate(z_h). In place on
                // `out`, which is already this head's own slice.
                tensor::rmsnorm_inplace(out, &self.ssm_norm, 1, head_dim, eps);
                let z_h = &z_t[vh * head_dim..(vh + 1) * head_dim];
                for (o, zv) in out.iter_mut().zip(z_h.iter()) {
                    *o *= gate.apply(*zv);
                }
            };
        // `ORANGU_DELTA_SERIAL=1`: every head on the calling thread — an
        // experiment for a device backend, where the pool is asleep between
        // submissions and waking it for 48 heads' worth of work measured
        // slower than doing it here.
        if delta_serial() {
            let mut scratch = vec![0f32; 2 * head_dim];
            for pair in states
                .chunks_mut(state_size)
                .zip(attn_out.chunks_mut(head_dim))
                .enumerate()
            {
                head_step(&mut scratch, pair);
            }
        } else {
            states
                .par_chunks_mut(state_size)
                .zip(attn_out.par_chunks_mut(head_dim))
                .enumerate()
                .for_each_init(|| vec![0f32; 2 * head_dim], head_step);
        }
    }
}

fn delta_serial() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_DELTA_SERIAL"))
}

/// One head's gated-delta-rule step: decay the state, apply the delta update
/// for this position's key/value, and read the output off the updated state.
///
/// In terms of the head's `[head_dim, head_dim]` state `S`:
///
/// ```text
///   S  <- decay * S
///   d  <- beta * (v - k^T S)
///   S  <- S + k d^T
///   o  <- q^T S
/// ```
///
/// **Written as two row-major sweeps rather than four.** The literal reading
/// of those four lines is four passes over the state, and two of them —
/// `k^T S` and `q^T S` — index it *down its columns*, one float from each row.
/// At `head_dim` 128 that is a 512-byte stride: a cache line fetched per
/// multiply-add, and nothing a vectorizer can use.
///
/// Each of the two column-wise passes is an accumulation over the same axis
/// the rank-one update walks, so both fold into the pass beside them and both
/// turn row-wise:
///
/// - **Sweep one** scales row `b` by `decay` and immediately accumulates
///   `k[b] * row` into `sk`.
/// - **Sweep two** adds `k[i] * d` into row `i` and immediately accumulates
///   `q[i] * row` into `o`.
///
/// The state is read twice instead of four times, every access is contiguous,
/// and both inner loops are `head_dim`-long fused multiply-adds over three
/// slices — which is what the autovectorizer wants.
///
/// **Bit-identical to the four-pass form**, deliberately: each accumulator is
/// still summed in ascending index order, and folding the decay into the read
/// of the row it scales cannot change a value because the multiply happens
/// before the read either way. `sk` and `d` are caller-owned scratch of
/// `head_dim` each, so a fan-out over heads allocates once per worker rather
/// than twice per head.
#[allow(clippy::too_many_arguments)]
pub fn delta_head_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    decay: f32,
    out: &mut [f32],
    sk: &mut [f32],
    d: &mut [f32],
) {
    let head_dim = out.len();
    debug_assert_eq!(state.len(), head_dim * head_dim);
    debug_assert_eq!(q.len(), head_dim);
    debug_assert_eq!(k.len(), head_dim);
    debug_assert_eq!(v.len(), head_dim);
    debug_assert_eq!(sk.len(), head_dim);
    debug_assert_eq!(d.len(), head_dim);

    // Sweep one: `S <- decay * S` and `sk <- k^T S`, off the same rows.
    sk.fill(0.0);
    for (row, &k_b) in state.chunks_exact_mut(head_dim).zip(k) {
        for (s, sk_a) in row.iter_mut().zip(sk.iter_mut()) {
            *s *= decay;
            *sk_a += k_b * *s;
        }
    }

    for ((d_a, &v_a), &sk_a) in d.iter_mut().zip(v).zip(sk.iter()) {
        *d_a = beta * (v_a - sk_a);
    }

    // Sweep two: `S <- S + k d^T` and `o <- q^T S`, off the same rows. `out`
    // arrives zeroed — it is this token's own buffer, freshly allocated.
    for ((row, &k_i), &q_i) in state.chunks_exact_mut(head_dim).zip(k).zip(q) {
        for ((s, &d_j), o) in row.iter_mut().zip(d.iter()).zip(out.iter_mut()) {
            *s += k_i * d_j;
            *o += q_i * *s;
        }
    }
}

/// De-interleaves one `ssm_ba`-style projection's output into beta and
/// alpha. The rows are grouped by K/V group: within each of `n_k_heads`
/// groups, `group` beta values then `group` alpha values.
fn split_beta_alpha(
    mixed: &[f32],
    n_tokens: usize,
    n_k_heads: usize,
    n_v_heads: usize,
) -> (Vec<f32>, Vec<f32>) {
    let group = n_v_heads / n_k_heads;
    let mut beta = vec![0f32; n_tokens * n_v_heads];
    let mut alpha = vec![0f32; n_tokens * n_v_heads];
    for t in 0..n_tokens {
        let src = &mixed[t * 2 * n_v_heads..(t + 1) * 2 * n_v_heads];
        let beta_t = &mut beta[t * n_v_heads..(t + 1) * n_v_heads];
        let alpha_t = &mut alpha[t * n_v_heads..(t + 1) * n_v_heads];
        for kh in 0..n_k_heads {
            let src_off = kh * 2 * group;
            let dst_off = kh * group;
            beta_t[dst_off..dst_off + group].copy_from_slice(&src[src_off..src_off + group]);
            alpha_t[dst_off..dst_off + group]
                .copy_from_slice(&src[src_off + group..src_off + 2 * group]);
        }
    }
    (beta, alpha)
}

/// The one thing the three architectures on this trunk do differently.
///
/// `normed` is `[n_tokens, n_embd]`, already post-attention-normed; the
/// return is the same shape, to be added back into the residual stream.
/// A dense SwiGLU feed-forward's parts as a decode chain records them:
/// `(gate, up, down, gate/up input fold, down input fold)`.
pub type DenseParts<'a> = (
    &'a QuantMatrix,
    &'a QuantMatrix,
    &'a QuantMatrix,
    Option<&'a Rotation>,
    Option<&'a Rotation>,
);

pub trait HybridFfn: Send + Sync {
    /// Whether this feed-forward times its own per-stage breakdown, and so
    /// must **not** be wrapped in one by its caller.
    ///
    /// A mixture does: the shared helpers it routes through report
    /// `ffn.router`, `ffn.routed`, `ffn.shared` and `ffn.combine`. Wrapping
    /// those in `ffn.dense` as well made that stage their parent, and every
    /// stage but the pass is supposed to be a disjoint sibling — the
    /// breakdown then summed past the pass it was a breakdown of (111.5 ms
    /// reported against a 76.5 ms token) and `other` clamped to zero.
    fn times_its_own_stages(&self) -> bool {
        false
    }

    /// The dense SwiGLU parts for a decode chain that records the FFN on
    /// the device; `None` for a feed-forward the chain cannot record (MoE).
    fn dense_parts(&self) -> Option<DenseParts<'_>> {
        None
    }

    /// The routed expert stacks of this feed-forward, for the layer before
    /// it to stage while its own submission runs; none for a dense one.
    fn routed_stacks(&self) -> Vec<&ExpertQuantMatrix> {
        Vec::new()
    }

    /// [`Self::forward_into`] with the next layer's routed stacks
    /// ([`Self::routed_stacks`]) to stage meanwhile. Only a mixture reads
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn forward_into_staging(
        &self,
        backend: &dyn Backend,
        out: &mut Vec<f32>,
        scratch: &mut super::FfnScratch,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
        next: &[&ExpertQuantMatrix],
    ) {
        let _ = next;
        self.forward_into(backend, out, scratch, n_embd, normed, n_tokens, il);
    }

    /// `il` is the layer's index, which the feed-forward needs for no
    /// arithmetic reason: it is how a compiled NPU block is looked up, and
    /// how a captured activation is filed for the compiler to calibrate on.
    fn forward(
        &self,
        backend: &dyn Backend,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
    ) -> Vec<f32>;

    /// [`Self::forward`] into caller-owned buffers — see
    /// `Backend::matmul_into`. Defaults to the allocating form, so an
    /// implementation only overrides it when it has something to reuse;
    /// `MoeFfn` builds its output by summing per-expert contributions and
    /// has no single projection to redirect.
    #[allow(clippy::too_many_arguments)]
    fn forward_into(
        &self,
        backend: &dyn Backend,
        out: &mut Vec<f32>,
        scratch: &mut super::FfnScratch,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
    ) {
        let _ = scratch;
        *out = self.forward(backend, n_embd, normed, n_tokens, il);
    }
}

/// Plain SwiGLU FFN (`gate`/`up`/`down`) — `LLM_FFN_SILU`/`LLM_FFN_PAR`
/// (`build_layer_ffn`, `src/models/qwen35.cpp`), the same computation
/// `engine::arch::llama` runs for Qwen2/Qwen3 and every other dense model in
/// that family, and shared with it through [`super::swiglu_ffn`].
pub struct DenseFfn {
    pub gate: QuantMatrix,
    pub up: QuantMatrix,
    pub down: QuantMatrix,
    /// The folds on the normed input `gate`/`up` read and on the SwiGLU
    /// intermediate `down` reads — `None` on an unfolded file, where this
    /// FFN is exactly `super::swiglu_ffn`.
    pub gate_up_in: Option<Rotation>,
    pub down_in: Option<Rotation>,
}

impl DenseFfn {
    fn is_folded(&self) -> bool {
        self.gate_up_in.is_some() || self.down_in.is_some()
    }

    /// The folded form of [`super::swiglu_ffn_into`]: the same batched
    /// gate/up dispatch and down projection, with each input rotated into
    /// its weight's basis first. Kept as its own path so the unfolded one
    /// stays bit-identical to every other dense model's.
    fn folded_forward_into(
        &self,
        backend: &dyn Backend,
        out: &mut Vec<f32>,
        scratch: &mut super::FfnScratch,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
    ) {
        let rotated = self.gate_up_in.as_ref().map(|rot| {
            let mut x = normed.to_vec();
            rot.apply(&mut x, n_embd);
            x
        });
        let normed = rotated.as_deref().unwrap_or(normed);
        if let Some(fused) = self.fused_on_device(backend, normed, n_tokens) {
            *out = fused;
            return;
        }
        let h = super::swiglu_gate_up_limited_into(
            backend,
            scratch,
            normed,
            n_tokens,
            &self.gate,
            &self.up,
            super::SwigluLimit::None,
        );
        if let Some(rot) = &self.down_in {
            rot.apply(h, self.down.in_dim);
        }
        backend.matmul_into(out, h, n_tokens, &self.down);
    }
}

impl DenseFfn {
    /// The whole FFN as one device submission — gate/up, SiLU·up, the
    /// rotation into `down`'s basis when the file folds it, `down` — where
    /// the backend is Vulkan/Metal and takes it. The generic path is two
    /// submissions with a readback between them, and on the development
    /// board a submission's round trip costs more than the FFN's own
    /// kernels at decode. `normed` must already be
    /// in `gate`/`up`'s basis (the caller rotates it on the host, which has
    /// the row anyway). `None` when the device declines — an integer-dot
    /// configuration, or a rotation the kernel does not do — and the caller
    /// runs the host sequence.
    fn fused_on_device(
        &self,
        backend: &dyn Backend,
        normed: &[f32],
        n_tokens: usize,
    ) -> Option<Vec<f32>> {
        let vulkan = backend.as_wgpu_on(self.gate.device())?;
        vulkan.fused_ffn_prefill(
            normed,
            n_tokens,
            &self.gate,
            &self.up,
            &self.down,
            crate::engine::backend::vulkan::FfnActivation::Swiglu,
            self.down_in.as_ref(),
        )
    }
}

impl HybridFfn for DenseFfn {
    fn dense_parts(&self) -> Option<DenseParts<'_>> {
        Some((
            &self.gate,
            &self.up,
            &self.down,
            self.gate_up_in.as_ref(),
            self.down_in.as_ref(),
        ))
    }

    fn forward(
        &self,
        backend: &dyn Backend,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
    ) -> Vec<f32> {
        crate::engine::dump_ffn_input(il, n_tokens, normed);
        if self.is_folded() {
            let mut out = Vec::new();
            let mut scratch = super::FfnScratch::default();
            self.folded_forward_into(backend, &mut out, &mut scratch, n_embd, normed, n_tokens);
            return out;
        }
        if let Some(npu) = crate::npu_ffn::service()
            && npu.has(il, n_tokens)
        {
            let mut out = Vec::new();
            if npu.forward_into(il, n_tokens, normed, &mut out) {
                return out;
            }
        }
        super::swiglu_ffn(backend, normed, n_tokens, &self.gate, &self.up, &self.down)
    }

    fn forward_into(
        &self,
        backend: &dyn Backend,
        out: &mut Vec<f32>,
        scratch: &mut super::FfnScratch,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
    ) {
        crate::engine::dump_ffn_input(il, n_tokens, normed);
        // A compiled NPU block was calibrated on unrotated inputs and
        // carries the weights as stored; on a folded file neither is what
        // this FFN computes, so it is not consulted.
        if self.is_folded() {
            self.folded_forward_into(backend, out, scratch, n_embd, normed, n_tokens);
            return;
        }
        if let Some(npu) = crate::npu_ffn::service()
            && npu.has(il, n_tokens)
            && npu.forward_into(il, n_tokens, normed, out)
        {
            return;
        }
        if let Some(fused) = self.fused_on_device(backend, normed, n_tokens) {
            *out = fused;
            return;
        }
        super::swiglu_ffn_into(
            backend, out, scratch, normed, n_tokens, &self.gate, &self.up, &self.down,
        );
    }
}

/// Routed top-k softmax experts (renormalized) plus one always-on,
/// separately-`sigmoid`-gated shared expert — `qwen35moe` and `qwen3next`
/// carry the identical FFN, only their recurrent tensor names differ.
pub struct MoeFfn {
    pub gate_inp: QuantMatrix,
    pub gate_exps: ExpertQuantMatrix,
    pub up_exps: ExpertQuantMatrix,
    pub down_exps: ExpertQuantMatrix,
    /// `[n_embd]` — a matmul weight with `out_dim == 1` in the reference
    /// graph (produces one shared-expert gate scalar per token); tiny, so
    /// eagerly resident and dot-producted directly rather than routed
    /// through `QuantMatrix`.
    pub gate_inp_shexp: Vec<f32>,
    pub gate_shexp: QuantMatrix,
    pub up_shexp: QuantMatrix,
    pub down_shexp: QuantMatrix,
    pub n_expert_used: usize,
    /// Whether a wide batch's routed experts take the streamed device GEMM
    /// at the default width (`super::expert_gemm_wide`). `false` keeps them
    /// on the host unless `ORANGU_EXPERT_GEMM_TOKENS` is set: a model whose
    /// expert stacks cost more to send to the card each pass than the host
    /// GEMM costs to run.
    pub streamed_expert_gemm: bool,
}

impl MoeFfn {
    /// Loads one layer's MoE FFN. `n_expert_used` comes from the file's
    /// `expert_used_count`; every architecture that uses this FFN requires
    /// it.
    pub fn load(t: &LayerTensors<'_>, n_expert_used: usize) -> Result<Self> {
        Ok(Self {
            gate_inp: t.matrix("ffn_gate_inp.weight")?,
            gate_exps: t.expert_matrix("ffn_gate_exps.weight")?,
            up_exps: t.expert_matrix("ffn_up_exps.weight")?,
            down_exps: t.expert_matrix("ffn_down_exps.weight")?,
            gate_inp_shexp: t.vec("ffn_gate_inp_shexp.weight")?,
            gate_shexp: t.matrix("ffn_gate_shexp.weight")?,
            up_shexp: t.matrix("ffn_up_shexp.weight")?,
            down_shexp: t.matrix("ffn_down_shexp.weight")?,
            n_expert_used,
            streamed_expert_gemm: true,
        })
    }
}

impl HybridFfn for MoeFfn {
    fn times_its_own_stages(&self) -> bool {
        true
    }

    fn routed_stacks(&self) -> Vec<&ExpertQuantMatrix> {
        vec![&self.gate_exps, &self.up_exps, &self.down_exps]
    }

    fn forward_into_staging(
        &self,
        backend: &dyn Backend,
        out: &mut Vec<f32>,
        scratch: &mut super::FfnScratch,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
        next: &[&ExpertQuantMatrix],
    ) {
        let _ = scratch;
        *out = self.forward_staging(backend, n_embd, normed, n_tokens, il, next);
    }

    fn forward(
        &self,
        backend: &dyn Backend,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
    ) -> Vec<f32> {
        self.forward_staging(backend, n_embd, normed, n_tokens, il, &[])
    }
}

impl MoeFfn {
    /// Standard top-k softmax MoE routing (renormalized over the selected
    /// experts) plus a separately-`sigmoid`-gated shared expert — see
    /// `llm_graph_context::build_moe_ffn` (the `LLAMA_EXPERT_GATING_FUNC_
    /// TYPE_SOFTMAX`, `norm_w = true` path this family uses) and
    /// `build_layer_ffn`'s shared-expert gate.
    ///
    /// `next` are the next layer's routed stacks, staged while this
    /// layer's routed experts run on the card.
    fn forward_staging(
        &self,
        backend: &dyn Backend,
        n_embd: usize,
        normed: &[f32],
        n_tokens: usize,
        il: usize,
        next: &[&ExpertQuantMatrix],
    ) -> Vec<f32> {
        let ffn = self;
        // The shared expert's input, for the compiler to calibrate on — the
        // same vector a dense block captures.
        crate::engine::dump_ffn_input(il, n_tokens, normed);
        let mut out = vec![0f32; n_tokens * n_embd];
        let mut experts =
            moe_stats::LayerRecorder::for_tensors(&[&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps]);
        // Route every position before touching any expert's weights, so the
        // batch's whole selection is known and the union can be taken.
        //
        // One router matmul for the whole batch, not one per token — see
        // `super::moe_router_logits`. Hoisted out of the parallel region
        // below for the same reason: it is a device submission at the head
        // of an otherwise host-side branch.
        let logits = super::moe_router_logits(backend, normed, n_tokens, &ffn.gate_inp);
        let n_expert = logits.len() / n_tokens.max(1);
        let mut selection: Vec<Vec<(usize, f32)>> = decode_stages::scope(Stage::FfnSelect, || {
            (0..n_tokens)
                .map(|t| {
                    let mut probs = logits[t * n_expert..(t + 1) * n_expert].to_vec();
                    tensor::softmax_inplace(&mut probs);

                    let mut indexed: Vec<(usize, f32)> =
                        probs.iter().copied().enumerate().collect();
                    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                    indexed.truncate(ffn.n_expert_used);
                    let weight_sum: f32 = indexed
                        .iter()
                        .map(|(_, w)| w)
                        .sum::<f32>()
                        .max(6.103_515_6e-5);
                    indexed
                        .into_iter()
                        .map(|(expert, weight)| (expert, weight / weight_sum))
                        .collect()
                })
                .collect()
        });
        // Trim to the expert budget *before* anything is recorded or
        // read: the counters should describe the work actually done,
        // and a dropped expert's weights must never be fetched.
        super::apply_expert_budget(&mut selection, &ffn.gate_exps);
        crate::engine::expert_store::read_ahead_selected(
            &selection,
            &[&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps],
        );
        for picks in &selection {
            picks.iter().for_each(|&(e, _)| experts.select(e));
        }

        // Routed experts — the CPU-scalar (per-row dequant + dot) bottleneck
        // of MoE decode. One weight read per *distinct* expert rather than
        // one per (token, expert): the rows are dequantized once and dotted
        // with every token that routed to this expert. See
        // `super::evaluate_routed_experts`, including why the contributions
        // come back in selection order and the summation below is unchanged.
        // The down projection's rows still fan out, so decode — where every
        // selection is distinct and the outer fan-out is only
        // `n_expert_used` wide — keeps filling every core.
        // The GPU expert path batches the three projections across experts
        // instead of issuing them one expert at a time — see
        // `super::evaluate_routed_experts_batched` for why that is the
        // whole question, and why it is only for the GPU.
        // Wide batches take the grouped device GEMM the way gemma's do
        // (`super::expert_gemm_wide`): the whole routed feed-forward as one
        // submission per layer, the activation fused on the card.
        let routed_branch = || {
            let streamed = (ffn.streamed_expert_gemm || super::expert_gemm_tokens_set())
                && super::expert_gemm_wide(selection.len());
            if (super::gpu_experts() || streamed) && backend.as_wgpu().is_some() {
                super::evaluate_routed_experts_staging_next(
                    backend,
                    &selection,
                    normed,
                    n_embd,
                    Some(&super::ExpertProjection::whole(&ffn.gate_exps)),
                    &super::ExpertProjection::whole(&ffn.up_exps),
                    &super::ExpertProjection::whole(&ffn.down_exps),
                    next,
                    Some(super::FusedActivation::Swiglu),
                    |gate, up| {
                        let mut h: Vec<f32> = gate.iter().map(|&g| tensor::silu(g)).collect();
                        tensor::mul_inplace(&mut h, up);
                        h
                    },
                )
            } else {
                super::evaluate_routed_experts(&selection, |expert, members| {
                    let inputs: Vec<&[f32]> = members
                        .iter()
                        .map(|&(t, _)| &normed[t * n_embd..(t + 1) * n_embd])
                        .collect();
                    let gate = super::project_expert(
                        backend,
                        &ffn.gate_exps,
                        expert,
                        0,
                        ffn.gate_exps.out_dim,
                        &inputs,
                    );
                    let up = super::project_expert(
                        backend,
                        &ffn.up_exps,
                        expert,
                        0,
                        ffn.up_exps.out_dim,
                        &inputs,
                    );
                    let hidden: Vec<Vec<f32>> = gate
                        .into_iter()
                        .zip(up)
                        .map(|(gate, up)| {
                            let mut h: Vec<f32> = gate.iter().map(|&g| tensor::silu(g)).collect();
                            tensor::mul_inplace(&mut h, &up);
                            h
                        })
                        .collect();
                    let hidden_refs: Vec<&[f32]> = hidden.iter().map(Vec::as_slice).collect();
                    super::project_expert(
                        backend,
                        &ffn.down_exps,
                        expert,
                        0,
                        ffn.down_exps.out_dim,
                        &hidden_refs,
                    )
                    .into_iter()
                    .zip(members)
                    .map(|(mut contribution, &(_, weight))| {
                        contribution.iter_mut().for_each(|v| *v *= weight);
                        contribution
                    })
                    .collect()
                })
            }
        };

        // The gated shared expert, for the whole batch in three matmuls
        // rather than three per token.
        //
        // A shared expert can be a type the device has no shader for —
        // `engine::backend::is_cpu_only_tensor` exempts these from the
        // startup check on purpose — and `VulkanBackend` panics on that
        // rather than returning zeros. See `super::matmul_host_fallback`,
        // which this repeats inline because it also decides which backend
        // the `down` projection goes to.
        let shared_branch = || {
            decode_stages::scope(Stage::FfnShared, || {
                // On the NPU when this layer's shared expert has been
                // compiled for this width. It is a plain gated feed-forward
                // block and the only part of a routed FFN a static graph can
                // take — an expert is chosen per token, and a graph has one
                // shape. Measured on this project's board it is a wash at
                // expert widths (a 512-wide expert costs 11.7 ms on the
                // device against 11.5 on the host, the dispatch eating the
                // saving) and it runs inside the routed branch's shadow
                // anyway, so this is coverage rather than speed.
                if super::moe_shared_on_npu()
                    && let Some(npu) = crate::npu_ffn::service()
                    && npu.has(il, n_tokens)
                {
                    let mut out = Vec::new();
                    if npu.forward_into(il, n_tokens, normed, &mut out) {
                        return out;
                    }
                }
                let cpu = crate::engine::backend::CpuBackend;
                let use_cpu_shared = !backend.supports_type(ffn.gate_shexp.ggml_type())
                    || !backend.supports_type(ffn.up_shexp.ggml_type())
                    || !backend.supports_type(ffn.down_shexp.ggml_type());
                let (shexp_gate, shexp_up) = if use_cpu_shared {
                    (
                        cpu.matmul(normed, n_tokens, &ffn.gate_shexp),
                        cpu.matmul(normed, n_tokens, &ffn.up_shexp),
                    )
                } else {
                    let mut gate_up = backend.matmul_batch(&[
                        MatmulOp {
                            x: normed,
                            n_tokens,
                            w: &ffn.gate_shexp,
                        },
                        MatmulOp {
                            x: normed,
                            n_tokens,
                            w: &ffn.up_shexp,
                        },
                    ]);
                    let up = gate_up.pop().unwrap();
                    let gate = gate_up.pop().unwrap();
                    (gate, up)
                };
                let mut shexp_h: Vec<f32> = shexp_gate.iter().map(|&g| tensor::silu(g)).collect();
                tensor::mul_inplace(&mut shexp_h, &shexp_up);
                let mut shexp_out = if use_cpu_shared {
                    cpu.matmul(&shexp_h, n_tokens, &ffn.down_shexp)
                } else {
                    backend.matmul(&shexp_h, n_tokens, &ffn.down_shexp)
                };
                // The per-token sigmoid gate on the shared branch.
                for t in 0..n_tokens {
                    let x_t = &normed[t * n_embd..(t + 1) * n_embd];
                    let gate = tensor::sigmoid(tensor::dot(x_t, &ffn.gate_inp_shexp));
                    for v in shexp_out[t * n_embd..(t + 1) * n_embd].iter_mut() {
                        *v *= gate;
                    }
                }
                shexp_out
            })
        };

        // Different processors, nothing shared but the input, summed at the
        // end — see `super::moe_overlap_min_tokens`.
        let overlap = super::moe_overlap(
            backend,
            n_tokens,
            &[&ffn.gate_shexp, &ffn.up_shexp, &ffn.down_shexp],
        );
        let (shexp_out, contribs) = if overlap {
            rayon::join(shared_branch, routed_branch)
        } else {
            (shared_branch(), routed_branch())
        };
        experts.loaded_once_per_distinct_expert();

        decode_stages::scope(Stage::FfnCombine, || {
            for t in 0..n_tokens {
                let dst = &mut out[t * n_embd..(t + 1) * n_embd];
                dst.copy_from_slice(&shexp_out[t * n_embd..(t + 1) * n_embd]);
                for contrib in &contribs[t] {
                    for (o, d) in dst.iter_mut().zip(contrib.iter()) {
                        *o += d;
                    }
                }
            }
        });
        experts.commit(n_tokens);
        out
    }
}

/// GQA attention restricted, per query, to a gathered set of cached
/// positions — the block-sparse counterpart of the dense window
/// `engine::attention` implements, used only by [`super::qwen4exp`]'s
/// indexer-selected layers.
///
/// `chosen[t]` is token `t`'s key set, ascending. It is a gather rather than
/// a mask because the sets are small next to the cache they are drawn from —
/// that is the entire point of the indexer — so materializing an `-inf` mask
/// the width of the cache would cost more than the attention it guards.
///
/// Softmax is taken over the gathered scores alone, which is what masking
/// everything else to `-inf` means; the caller has already excluded any
/// position past the query's own, so there is no separate causal step here.
fn attend_selected(
    q: &[f32],
    cache: &LayerCache,
    chosen: &[Vec<usize>],
    dims: &Dims,
    scale: f32,
) -> Vec<f32> {
    // A prompt over (token, kv head) pairs; decode — one token, a few kv
    // heads — over (token, kv head, key chunk) triples, which keeps every
    // core busy and still reads each gathered row once per group.
    let group = dims.n_head / dims.n_head_kv;
    if group > 1 && chosen.len() * dims.n_head_kv >= rayon::current_num_threads() {
        attend_selected_grouped(q, cache, chosen, dims, scale)
    } else if group > 1 {
        attend_selected_split(q, cache, chosen, dims, scale)
    } else {
        attend_selected_per_head(q, cache, chosen, dims, scale)
    }
}

/// The fewest keys a chunk of [`attend_selected_split`] takes: below this a
/// task's fixed cost outweighs its share of the rows.
const SPLIT_MIN_KEYS: usize = 64;

/// [`attend_selected`] over (token, kv head, key chunk) triples, for a pass
/// with too few (token, kv head) pairs to fill the pool. Each task scores
/// its chunk of gathered keys for all `group` query heads that share the kv
/// head, reading each key and value row once, and keeps per head the
/// chunk's running maximum, its sum of `exp(score - max)` and the values
/// weighted by those; the chunks of a pair are then merged rescaled to a
/// common maximum. The same softmax-weighted sum as
/// [`attend_selected_per_head`], summed in a different order.
fn attend_selected_split(
    q: &[f32],
    cache: &LayerCache,
    chosen: &[Vec<usize>],
    dims: &Dims,
    scale: f32,
) -> Vec<f32> {
    let head_dim = dims.head_dim;
    let n_head = dims.n_head;
    let n_head_kv = dims.n_head_kv;
    let group = n_head / n_head_kv;
    let pairs = chosen.len() * n_head_kv;
    let longest = chosen.iter().map(Vec::len).max().unwrap_or(0);
    let want = (2 * rayon::current_num_threads()).div_ceil(pairs.max(1));
    let chunk = longest.div_ceil(want.max(1)).max(SPLIT_MIN_KEYS);
    let n_chunks = longest.div_ceil(chunk).max(1);
    // Per (pair, chunk): for each head of the group, `[max, sum, acc..]`.
    let stride = group * (head_dim + 2);
    let mut partials = vec![0f32; pairs * n_chunks * stride];
    partials.par_chunks_mut(stride).enumerate().for_each_init(
        Vec::new,
        |scores: &mut Vec<f32>, (i, part)| {
            let (pair, c) = (i / n_chunks, i % n_chunks);
            let (t, kv_head) = (pair / n_head_kv, pair % n_head_kv);
            let keys = &chosen[t];
            let lo = (c * chunk).min(keys.len());
            let hi = ((c + 1) * chunk).min(keys.len());
            let keys = &keys[lo..hi];
            let n = keys.len();
            if n == 0 {
                for g in 0..group {
                    part[g * (head_dim + 2)] = f32::NEG_INFINITY;
                }
                return;
            }
            let q_t = &q[(t * n_head + kv_head * group) * head_dim..];
            scores.clear();
            scores.resize(group * n, 0.0);
            for (j, &p) in keys.iter().enumerate() {
                let k = cache.key_at(p, kv_head, head_dim);
                for g in 0..group {
                    scores[g * n + j] =
                        tensor::dot(&q_t[g * head_dim..(g + 1) * head_dim], k) * scale;
                }
            }
            for (g, head) in part.chunks_exact_mut(head_dim + 2).enumerate() {
                let row = &mut scores[g * n..(g + 1) * n];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for v in row.iter_mut() {
                    *v = (*v - max).exp();
                    sum += *v;
                }
                head[0] = max;
                head[1] = sum;
            }
            for (j, &p) in keys.iter().enumerate() {
                let v = cache.value_at(p, kv_head, head_dim);
                for (g, head) in part.chunks_exact_mut(head_dim + 2).enumerate() {
                    tensor::axpy_inplace(&mut head[2..], v, scores[g * n + j]);
                }
            }
        },
    );

    let mut out = vec![0f32; chosen.len() * n_head * head_dim];
    out.par_chunks_mut(group * head_dim)
        .enumerate()
        .for_each(|(pair, dst)| {
            let parts = &partials[pair * n_chunks * stride..(pair + 1) * n_chunks * stride];
            for (g, dst_g) in dst.chunks_exact_mut(head_dim).enumerate() {
                let head = |c: usize| {
                    let at = c * stride + g * (head_dim + 2);
                    &parts[at..at + head_dim + 2]
                };
                let max = (0..n_chunks)
                    .map(|c| head(c)[0])
                    .fold(f32::NEG_INFINITY, f32::max);
                if max == f32::NEG_INFINITY {
                    continue;
                }
                let mut sum = 0f32;
                for c in 0..n_chunks {
                    let h = head(c);
                    if h[0] == f32::NEG_INFINITY {
                        continue;
                    }
                    let w = (h[0] - max).exp();
                    sum += h[1] * w;
                    tensor::axpy_inplace(dst_g, &h[2..], w);
                }
                let inv = 1.0 / sum;
                for v in dst_g.iter_mut() {
                    *v *= inv;
                }
            }
        });
    out
}

/// [`attend_selected`] over (token, kv head) pairs: each gathered key and
/// value row is read once for the `group` query heads that share it rather
/// than once per head. Every head's dots, softmax and accumulation order are
/// [`attend_selected_per_head`]'s, so the outputs are identical.
fn attend_selected_grouped(
    q: &[f32],
    cache: &LayerCache,
    chosen: &[Vec<usize>],
    dims: &Dims,
    scale: f32,
) -> Vec<f32> {
    let head_dim = dims.head_dim;
    let n_head = dims.n_head;
    let n_head_kv = dims.n_head_kv;
    let group = n_head / n_head_kv;
    let mut out = vec![0f32; chosen.len() * n_head * head_dim];
    out.par_chunks_mut(group * head_dim)
        .enumerate()
        .for_each_init(Vec::new, |scores: &mut Vec<f32>, (i, dst)| {
            let (t, kv_head) = (i / n_head_kv, i % n_head_kv);
            let keys = &chosen[t];
            let n = keys.len();
            let q_t = &q[(t * n_head + kv_head * group) * head_dim..];
            scores.clear();
            scores.resize(group * n, 0.0);
            for (j, &p) in keys.iter().enumerate() {
                let k = cache.key_at(p, kv_head, head_dim);
                for g in 0..group {
                    scores[g * n + j] =
                        tensor::dot(&q_t[g * head_dim..(g + 1) * head_dim], k) * scale;
                }
            }
            for g in 0..group {
                tensor::softmax_inplace(&mut scores[g * n..(g + 1) * n]);
            }
            for (j, &p) in keys.iter().enumerate() {
                let v = cache.value_at(p, kv_head, head_dim);
                for (g, dst_g) in dst.chunks_exact_mut(head_dim).enumerate() {
                    tensor::axpy_inplace(dst_g, v, scores[g * n + j]);
                }
            }
        });
    out
}

/// [`attend_selected`] over (token, head) pairs.
fn attend_selected_per_head(
    q: &[f32],
    cache: &LayerCache,
    chosen: &[Vec<usize>],
    dims: &Dims,
    scale: f32,
) -> Vec<f32> {
    let head_dim = dims.head_dim;
    let n_head = dims.n_head;
    let group = n_head / dims.n_head_kv;
    let mut out = vec![0f32; chosen.len() * n_head * head_dim];
    out.par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(i, dst)| {
            let (t, h) = (i / n_head, i % n_head);
            let kv_head = h / group;
            let keys = &chosen[t];
            let q_h = &q[i * head_dim..(i + 1) * head_dim];
            let mut scores: Vec<f32> = keys
                .iter()
                .map(|&p| tensor::dot(q_h, cache.key_at(p, kv_head, head_dim)) * scale)
                .collect();
            tensor::softmax_inplace(&mut scores);
            for (&p, &w) in keys.iter().zip(scores.iter()) {
                tensor::axpy_inplace(dst, cache.value_at(p, kv_head, head_dim), w);
            }
        });
    out
}

enum Layer<F> {
    FullAttn(FullAttnWeights, F),
    Recurrent(RecurrentWeights, F),
}

/// The shared trunk itself, parameterized by the architecture's FFN.
pub struct Trunk<F> {
    pub config: ModelConfig,
    pub backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    dims: Dims,
    layers: Vec<Layer<F>>,
    /// On a Hadamard-folded file: the inverse each looked-up embedding row
    /// goes through, and the fold on the output head's input.
    embd_inverse: Option<Rotation>,
    head_in: Option<Rotation>,
    /// The backend a multi-token pass (a prompt) runs on when it is not the
    /// model's own — `[orangu-server].prefill_backend = cpu` (or
    /// `ORANGU_HYBRID_PREFILL_CPU=1`) puts it on the CPU, `auto` measures
    /// a GEMM on each at load (`engine::prefill_backend`). On a
    /// board whose device does the GEMMs at ~150 GFLOP/s and whose eight
    /// big cores do the `i8mm` K GEMM at ~270, a prompt is six times
    /// faster on the host while decode stays on the device: the weights
    /// are mapped for both, the attention caches and the recurrent state
    /// move between the two as the accessors already make them.
    prefill_backend: Option<Arc<dyn Backend>>,
}

/// The buffers every layer of a forward pass reuses, so the trunk allocates
/// once per pass rather than twice per layer. Threaded through the per-layer
/// helpers rather than held in `self`, because `forward` takes `&self`.
#[derive(Default)]
struct LayerScratch {
    /// The normed residual stream feeding attention or the recurrent mixer —
    /// what used to be `x.to_vec()`. See `tensor::rmsnorm_into`.
    normed: Vec<f32>,
    /// The same, for the post-attention FFN norm.
    ffn: Vec<f32>,
    /// The feed-forward output, and the gate/up intermediates behind it —
    /// see `Backend::matmul_into`.
    ffn_out: Vec<f32>,
    ffn_work: super::FfnScratch,
}

impl<F: HybridFfn> Trunk<F> {
    /// Trunk layers loaded — `block_count` less `nextn_predict_layers`, since
    /// `load` stops before any multi-token-prediction block.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Loads every trunk layer, calling `make_ffn(layer_index)` for each
    /// layer's FFN. Everything else — the layer kind, the attention or
    /// recurrent tensors, the embedding and output heads — is the same for
    /// all three architectures and is read here.
    ///
    /// `make_ffn` is also handed the fold ledger, so an FFN whose weights the
    /// file folds can claim them; [`FoldLedger::finish`] then refuses a file
    /// that folds anything nobody claimed.
    pub fn load(
        loaded: &LoadedModel,
        backend: Arc<dyn Backend>,
        mut make_ffn: impl FnMut(usize, &mut FoldLedger<'_>) -> Result<F>,
    ) -> Result<Self> {
        let dims = Dims::from_loaded(loaded)?;
        let n_layer = trunk_layer_count(loaded)?;
        let is_recr = recurrent_layer_mask(loaded, n_layer);
        let hadamard = hadamard::from_loaded(loaded)?;
        let mut fold = FoldLedger::new(hadamard.as_ref());

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        let output_name = if loaded.has_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let output_weight = if output_name == "output.weight" {
            loaded
                .matrix("output.weight")
                .context("loading output.weight")?
        } else {
            tok_embeddings.clone()
        };
        let embd_inverse = fold.inverse("token_embd.weight", dims.n_embd)?;
        let head_in = fold.input(output_name, dims.n_embd, None)?;

        let mut layers = Vec::with_capacity(n_layer);
        let mut n_full_attn = 0usize;
        let mut n_recurrent = 0usize;
        for i in 0..n_layer {
            let t = LayerTensors { loaded, i };
            let ffn = make_ffn(i, &mut fold)?;
            if is_recr.get(i).copied().unwrap_or(false) {
                let cache_index = n_recurrent;
                n_recurrent += 1;
                layers.push(Layer::Recurrent(
                    RecurrentWeights::load(&t, &dims, cache_index, &mut fold)?,
                    ffn,
                ));
            } else {
                let cache_index = n_full_attn;
                n_full_attn += 1;
                layers.push(Layer::FullAttn(
                    FullAttnWeights::load(&t, cache_index, &mut fold)?,
                    ffn,
                ));
            }
        }
        fold.finish()?;

        let prefill_backend = crate::engine::prefill_backend::cpu_for_prompts(
            &backend,
            Self::probe_projection(&layers),
        );
        Ok(Self {
            config: loaded.config.clone(),
            backend,
            tok_embeddings,
            output_norm,
            output_weight,
            dims,
            layers,
            embd_inverse,
            head_in,
            prefill_backend,
        })
    }

    /// The projection the prefill probe times: the first dense FFN's
    /// gate (a prompt's cost is its FFN GEMMs), else the first sub-layer's
    /// widest projection.
    fn probe_projection(layers: &[Layer<F>]) -> &QuantMatrix {
        layers
            .iter()
            .find_map(|l| match l {
                Layer::FullAttn(_, ffn) | Layer::Recurrent(_, ffn) => {
                    ffn.dense_parts().map(|(gate, ..)| gate)
                }
            })
            .unwrap_or_else(|| match &layers[0] {
                Layer::FullAttn(w, _) => &w.attn.wq,
                Layer::Recurrent(w, _) => &w.recurrent.wqkv,
            })
    }

    /// `(n_full_attn, n_recurrent)` layer counts — used to size a fresh
    /// [`KvCache`].
    fn cache_layout(&self) -> (usize, usize) {
        let n_full_attn = self
            .layers
            .iter()
            .filter(|l| matches!(l, Layer::FullAttn(..)))
            .count();
        (n_full_attn, self.layers.len() - n_full_attn)
    }

    pub fn new_kv_cache(&self, capacity: usize) -> KvCache {
        let (n_full_attn, n_recurrent) = self.cache_layout();
        let kv_dims = vec![self.dims.n_head_kv * self.dims.head_dim; n_full_attn];
        let recurrent_specs = vec![
            RecurrentSpec::delta_net(
                self.dims.conv_channels(),
                self.dims.ssm_d_conv,
                self.dims.ssm_dt_rank,
                self.dims.ssm_head_dim,
            );
            n_recurrent
        ];
        KvCache::new_mixed(capacity, &kv_dims, &recurrent_specs)
    }

    /// `slot_id` is the request's slot: a one-token step on the device
    /// caches its resources under it, as [`Self::decode_batch`] does.
    pub fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>> {
        let n_tokens = tokens.len();
        let n_embd = self.dims.n_embd;

        // Several tokens on a Vulkan device — a prompt chunk, or a verify's
        // accepted tokens run again — with the residual stream there (see
        // `Self::rows_on_device`), the head over the last row.
        if n_tokens > 1
            && let Some(vulkan) = self.backend.as_wgpu()
            && let Some(mut logits) =
                self.rows_on_device(vulkan, cache, tokens, start_pos, false)?
        {
            return Ok(logits.swap_remove(0));
        }

        let mut x = vec![0f32; n_tokens * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            decode_stages::scope(Stage::Embed, || {
                x[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
            });
        }
        // A folded embedding table stores rotated rows; bring them back into
        // the model's basis before the first layer reads them.
        if let Some(rot) = &self.embd_inverse {
            decode_stages::scope(Stage::Embed, || rot.apply_inverse(&mut x, n_embd));
        }

        // Grown once and reused by every layer rather than allocated per
        // norm. Threaded through the per-layer helpers rather than held in
        // `self`, because `forward` takes `&self` and two layers of the same
        // model may run concurrently. See `tensor::rmsnorm_into`.
        let mut scratch = LayerScratch::default();
        let backend: &dyn Backend = match &self.prefill_backend {
            Some(cpu) if n_tokens > 1 => cpu.as_ref(),
            _ => self.backend.as_ref(),
        };

        // One token on a Vulkan device: the whole layer loop recorded into
        // one submission with the residual stream on the device
        // (`VulkanBackend::hybrid_decode_begin`), read back once for the
        // head. Falls back to the layer-by-layer path below when the
        // device declines a layer — the token is then recomputed from the
        // embedding, since nothing of the partial recording ran.
        if n_tokens == 1
            && crate::engine::env::flag_on_unless_disabled("ORANGU_HYBRID_DEVICE_TOKEN")
            && let Some(vulkan) = self.backend.as_wgpu()
            && let Some(logits) =
                self.forward_token_on_device(vulkan, cache, &x, start_pos, slot_id)
        {
            // The head ran on the device with the layers.
            return Ok(logits);
        } else {
            for (il, layer) in self.layers.iter().enumerate() {
                match layer {
                    Layer::FullAttn(weights, ffn) => self.forward_full_attn_layer(
                        backend,
                        il,
                        weights,
                        ffn,
                        cache,
                        &mut x,
                        n_tokens,
                        start_pos,
                        &mut scratch,
                        slot_id,
                    )?,
                    Layer::Recurrent(weights, ffn) => self.forward_recurrent_layer(
                        backend,
                        il,
                        weights,
                        ffn,
                        cache,
                        &mut x,
                        n_tokens,
                        &mut scratch,
                        slot_id,
                    )?,
                }
            }
        }
        let logits = decode_stages::scope(Stage::Head, || {
            let last = &mut x[(n_tokens - 1) * n_embd..].to_vec();
            tensor::rmsnorm_inplace(last, &self.output_norm, 1, n_embd, self.dims.rms_eps);
            if let Some(rot) = &self.head_in {
                rot.apply(last, n_embd);
            }
            self.backend.matmul(last, 1, &self.output_weight)
        });
        Ok(logits)
    }

    /// A cache for `layers` only, for one node of a tree of workers
    /// (`crate::workers`): the whole model's layout — attention layers and
    /// recurrent layers each indexed by their own count — with nothing
    /// allocated for the layers outside `layers`.
    pub fn new_kv_cache_for_layers(
        &self,
        layers: std::ops::Range<usize>,
        capacity: usize,
    ) -> KvCache {
        let mut kv_dims = Vec::new();
        let mut recurrent_specs = Vec::new();
        for (il, layer) in self.layers.iter().enumerate() {
            let own = layers.contains(&il);
            match layer {
                Layer::FullAttn(..) => {
                    kv_dims.push(if own {
                        self.dims.n_head_kv * self.dims.head_dim
                    } else {
                        0
                    });
                }
                Layer::Recurrent(..) => recurrent_specs.push(if own {
                    RecurrentSpec::delta_net(
                        self.dims.conv_channels(),
                        self.dims.ssm_d_conv,
                        self.dims.ssm_dt_rank,
                        self.dims.ssm_head_dim,
                    )
                } else {
                    RecurrentSpec::delta_net(0, 0, 0, 0)
                }),
            }
        }
        KvCache::new_mixed(capacity, &kv_dims, &recurrent_specs)
    }

    /// The residual stream entering the first layer, for a tree of workers:
    /// what [`Self::forward`] computes before its layer loop.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_embd = self.dims.n_embd;
        let mut x = vec![0f32; tokens.len() * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            x[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
        }
        if let Some(rot) = &self.embd_inverse {
            rot.apply_inverse(&mut x, n_embd);
        }
        Ok(x)
    }

    /// Layers `layers` of [`Self::forward`]'s host loop over `x`, the
    /// residual stream of `n_tokens` rows entering the first of them — one
    /// node's range in a tree of workers. [`Self::forward`] keeps its own
    /// loop: a server alone runs exactly what it always did. Indices past
    /// the trunk (a multi-token-prediction block `block_count` counts) are
    /// skipped.
    pub fn forward_range(
        &self,
        cache: &mut KvCache,
        mut x: Vec<f32>,
        n_tokens: usize,
        start_pos: usize,
        layers: std::ops::Range<usize>,
        slot: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            x.len() == n_tokens * self.dims.n_embd,
            "hidden state holds {} values, expected {n_tokens} rows of {}",
            x.len(),
            self.dims.n_embd
        );
        let mut scratch = LayerScratch::default();
        let backend: &dyn Backend = match &self.prefill_backend {
            Some(cpu) if n_tokens > 1 => cpu.as_ref(),
            _ => self.backend.as_ref(),
        };
        for il in layers.start..layers.end.min(self.layers.len()) {
            match &self.layers[il] {
                Layer::FullAttn(weights, ffn) => self.forward_full_attn_layer(
                    backend,
                    il,
                    weights,
                    ffn,
                    cache,
                    &mut x,
                    n_tokens,
                    start_pos,
                    &mut scratch,
                    slot,
                )?,
                Layer::Recurrent(weights, ffn) => self.forward_recurrent_layer(
                    backend,
                    il,
                    weights,
                    ffn,
                    cache,
                    &mut x,
                    n_tokens,
                    &mut scratch,
                    slot,
                )?,
            }
        }
        Ok(x)
    }

    /// Every token's final hidden state, `[n_tokens, n_embd]`: the host
    /// layer loop over a cache of its own, then the final norm — what a
    /// picture model conditions on. A folded head's rotation is not applied:
    /// the residual stream is already in the model's basis.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_tokens = tokens.len();
        anyhow::ensure!(n_tokens > 0, "no tokens to encode");
        let mut cache = self.new_kv_cache(n_tokens);
        let x = self.embed(tokens)?;
        let mut x = self.forward_range(&mut cache, x, n_tokens, 0, 0..self.layers.len(), 0)?;
        tensor::rmsnorm_inplace(
            &mut x,
            &self.output_norm,
            n_tokens,
            self.dims.n_embd,
            self.dims.rms_eps,
        );
        Ok(x)
    }

    pub fn dims(&self) -> &Dims {
        &self.dims
    }

    pub fn tok_embeddings(&self) -> &QuantMatrix {
        &self.tok_embeddings
    }

    pub fn output_norm(&self) -> &[f32] {
        &self.output_norm
    }

    pub fn output_weight(&self) -> &QuantMatrix {
        &self.output_weight
    }

    /// Whether the output projection reads the normed residual stream as it
    /// is, with no fold to rotate it into first — what a draft head that
    /// borrows the projection needs.
    pub fn head_is_unfolded(&self) -> bool {
        self.head_in.is_none() && self.embd_inverse.is_none()
    }

    /// Whether every pass runs the host layer loop — no whole-model device
    /// path (a model split across devices, or the CPU) — so exporting each
    /// position's state costs nothing a pass did not already do.
    pub fn runs_host_loop(&self) -> bool {
        self.backend.as_wgpu().is_none() && self.prefill_backend.is_none()
    }

    /// `tokens` from `start_pos` through the host layer loop, every row's
    /// final hidden state after the final norm (`[n_tokens, n_embd]`) — the
    /// state a multi-token-prediction head reads — and the logits of the
    /// rows `all_logits` asks for: every row, or the last.
    pub fn forward_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot: usize,
        all_logits: bool,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let n_tokens = tokens.len();
        let n_embd = self.dims.n_embd;
        anyhow::ensure!(n_tokens > 0, "no tokens to forward");
        anyhow::ensure!(
            self.head_is_unfolded(),
            "a folded model exports no draft-head state"
        );
        // A device's token loop may have left rows on the device alone; the
        // host loop reads every earlier position from the host.
        if let Some(vulkan) = self.backend.as_wgpu() {
            anyhow::ensure!(
                vulkan.fetch_kv_rows(cache),
                "this cache's device-only rows cannot be brought home"
            );
        }
        let x = decode_stages::scope(Stage::Embed, || self.embed(tokens))?;
        let mut x =
            self.forward_range(cache, x, n_tokens, start_pos, 0..self.layers.len(), slot)?;
        let logits = decode_stages::scope(Stage::Head, || {
            tensor::rmsnorm_inplace(
                &mut x,
                &self.output_norm,
                n_tokens,
                n_embd,
                self.dims.rms_eps,
            );
            let (rows, n_rows) = if all_logits {
                (&x[..], n_tokens)
            } else {
                (&x[(n_tokens - 1) * n_embd..], 1)
            };
            let n_vocab = self.output_weight.out_dim;
            let flat = self.backend.matmul(rows, n_rows, &self.output_weight);
            anyhow::ensure!(
                flat.len() == n_rows * n_vocab,
                "the head produced {} logits, expected {n_rows} rows of {n_vocab}",
                flat.len()
            );
            Ok(flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect())
        })?;
        Ok((logits, x))
    }

    /// [`Self::forward`]'s head over each of `n_rows` rows of the last
    /// layer's residual stream: the final norm, a folded head's rotation,
    /// the output projection.
    pub fn head_rows(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        self.head_rows_on(self.backend.as_ref(), hidden, n_rows)
    }

    /// [`Self::head_rows`] with its projection on `backend`.
    fn head_rows_on(
        &self,
        backend: &dyn Backend,
        hidden: &[f32],
        n_rows: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let n_embd = self.dims.n_embd;
        anyhow::ensure!(
            hidden.len() == n_rows * n_embd,
            "hidden state holds {} values, expected {n_rows} rows of {n_embd}",
            hidden.len()
        );
        // Every row through one projection, so the head's weights are read
        // once for all of them.
        let mut rows = hidden.to_vec();
        tensor::rmsnorm_inplace(
            &mut rows,
            &self.output_norm,
            n_rows,
            n_embd,
            self.dims.rms_eps,
        );
        if let Some(rot) = &self.head_in {
            rot.apply(&mut rows, n_embd);
        }
        let n_vocab = self.output_weight.out_dim;
        let flat = backend.matmul(&rows, n_rows, &self.output_weight);
        anyhow::ensure!(
            flat.len() == n_rows * n_vocab,
            "the head produced {} logits, expected {n_rows} rows of {n_vocab}",
            flat.len()
        );
        Ok(flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect())
    }

    /// Every position's logits for `tokens` from `start_pos`, all of them
    /// appended to `cache` — a speculative verify: the layer loop
    /// [`Self::forward`] runs for a prompt, and the head over every row.
    pub fn forward_all_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let n_tokens = tokens.len();
        if let Some(vulkan) = self.backend.as_wgpu()
            && let Some(logits) = self.rows_on_device(vulkan, cache, tokens, start_pos, true)?
        {
            return Ok(logits);
        }
        // The host's layer loop reads every earlier position from the host,
        // and the device's token loop left its rows on the device only.
        if let Some(vulkan) = self.backend.as_wgpu() {
            anyhow::ensure!(
                vulkan.fetch_kv_rows(cache),
                "this cache's device-only rows cannot be brought home for a verify"
            );
        }
        let x = self.embed(tokens)?;
        let x = self.forward_range(cache, x, n_tokens, start_pos, 0..self.layers.len(), slot)?;
        decode_stages::scope(Stage::Head, || self.head_rows(&x, n_tokens))
    }

    /// Whether a verify takes [`Self::rows_on_device`] — see
    /// `ModelForward::verifies_recurrent_on_device`.
    pub fn verifies_on_device(&self) -> bool {
        self.backend
            .as_wgpu()
            .is_some_and(|vulkan| self.rows_on_device_serve(vulkan))
    }

    /// Whether [`Self::rows_on_device`] takes a prompt or a verify: every
    /// layer in its shape ([`Self::rows_on_device_shape`]) and no prompt
    /// backend of its own.
    fn rows_on_device_serve(&self, vulkan: &crate::engine::backend::vulkan::VulkanBackend) -> bool {
        self.prefill_backend.is_none() && self.rows_on_device_shape(vulkan)
    }

    /// Whether the device can record every layer over rows: no fold, the
    /// split beta/alpha projections, a dense FFN, the delta kernel's head
    /// shapes — checked before anything is recorded, since a layer that
    /// declined halfway would leave the states before it stepped.
    fn rows_on_device_shape(&self, vulkan: &crate::engine::backend::vulkan::VulkanBackend) -> bool {
        let dims = &self.dims;
        let hd = dims.ssm_head_dim;
        crate::engine::env::flag_on_unless_disabled("ORANGU_HYBRID_ROWS")
            && vulkan.prefill_fused_attention_enabled()
            && self.head_in.is_none()
            && self.layers.iter().all(|layer| {
                let ffn = match layer {
                    Layer::FullAttn(w, ffn) => {
                        if w.attn.qkv_in.is_some() || w.attn.o_in.is_some() {
                            return false;
                        }
                        ffn
                    }
                    Layer::Recurrent(w, ffn) => {
                        let r = &w.recurrent;
                        if r.qkv_in.is_some()
                            || r.ba_in.is_some()
                            || r.out_in.is_some()
                            || !matches!(r.beta_alpha, BetaAlpha::Split { .. })
                            || hd > 256
                            || !hd.is_power_of_two()
                            || hd < 4
                            || !dims.ssm_dt_rank.is_multiple_of(dims.ssm_n_group)
                            || !(1..=8).contains(&(r.ssm_conv1d.len() / dims.conv_channels()))
                        {
                            return false;
                        }
                        ffn
                    }
                };
                ffn.dense_parts().is_some_and(|(.., gate_up_in, down_in)| {
                    gate_up_in.is_none() && down_in.is_none()
                })
            })
    }

    /// `tokens` from `start_pos` through every layer with the residual
    /// stream on the device — the shape [`super::run_layers_resident`] gives
    /// a dense model: the rows uploaded once, each attention layer its
    /// prefill chain over the cache's device rows
    /// (`fused_attention_prefill_deferred`), each recurrent layer its
    /// projections at width and its state stepped once a token on the card
    /// (`VulkanBackend::record_recurrent_rows`), each layer's output
    /// projection and FFN one chain over every row
    /// (`fused_post_attention_prefill_rows`), the K/V rows brought home at
    /// the end, and the final norm and the head on the device after them
    /// (`VulkanBackend::decode_batch_tail`). A `verify` returns every row's
    /// logits and keeps each recurrent state behind every row on the device
    /// as well, for a verify that keeps only some of them
    /// (`KvCache::keep_verified`); otherwise only the last row's logits come
    /// back. `None`, with nothing recorded, when the
    /// trunk is not in this shape or
    /// there is one token; a layer that declines after the first is an
    /// error, since the caches already hold rows from the layers before it.
    fn rows_on_device(
        &self,
        vulkan: &crate::engine::backend::vulkan::VulkanBackend,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        verify: bool,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        use crate::engine::backend::vulkan::{
            AttnOutSrc, FfnActivation, FusedAttnPrefillInput, FusedAttnPrefillKv,
            RecurrentLayerInput, RopeYarn,
        };
        let n_tokens = tokens.len();
        if n_tokens < 2 || !self.rows_on_device_serve(vulkan) {
            return Ok(None);
        }
        let dims = &self.dims;
        let n_embd = dims.n_embd;
        let eps = dims.rms_eps;
        let kv_dim = dims.n_head_kv * dims.head_dim;
        let n_attn = self
            .layers
            .iter()
            .filter(|l| matches!(l, Layer::FullAttn(..)))
            .count();
        let Some(mut kv_stage) = (!super::gemma::prefill_kv_wait())
            .then(|| vulkan.kv_readback_stage((n_attn * n_tokens * kv_dim * 2 * 4) as u64))
            .flatten()
        else {
            return Ok(None);
        };
        let x = self.embed(tokens)?;
        cache.discard_pending_rows();
        let device_rows = crate::engine::backend::vulkan::prefill_rows_capacity(n_tokens);
        let mut bufs: [wgpu::Buffer; 2] =
            std::array::from_fn(|_| vulkan.prefill_rows_buffer(device_rows * n_embd));
        vulkan.upload_rows(&bufs[0], &x);
        vulkan.begin_op_span();
        let layers_per_submit = super::gemma::prefill_layers_per_submit();
        let mut group_layers = 0usize;
        let mut pending_kv: Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)> =
            Vec::new();
        vulkan.begin_prefill_group();
        for (il, layer) in self.layers.iter().enumerate() {
            let _scratch_lease = vulkan.scratch_lease();
            let (sub_out, wo, post_attention_norm, ffn) = match layer {
                Layer::FullAttn(w, ffn) => {
                    let a = &w.attn;
                    let input = FusedAttnPrefillInput {
                        x_gpu: Some((&bufs[0], 0)),
                        attn_norm: Some(&w.attn_norm),
                        q_bias: None,
                        pairing: crate::engine::tensor::RopeLayout::Neox,
                        yarn: RopeYarn::IDENTITY,
                        normalize_v: false,
                        attn_gate: Some(&a.wgate),
                        normed: &[],
                        n_tokens,
                        start_pos,
                        wq: &a.wq,
                        q_norm: Some(&a.attn_q_norm),
                        kv: Some(FusedAttnPrefillKv {
                            k_bias: None,
                            v_bias: None,
                            wk: &a.wk,
                            k_norm: Some(&a.attn_k_norm),
                            wv: Some(&a.wv),
                        }),
                        n_head: dims.n_head,
                        n_head_kv: dims.n_head_kv,
                        head_dim: dims.head_dim,
                        rope_dim: dims.rope_dim,
                        rope_freq_base: dims.rope_freq_base,
                        freq_factors: None,
                        eps,
                        n_swa: 0,
                        causal: true,
                        scale: 1.0 / (dims.head_dim as f32).sqrt(),
                        want_attn_out_host: false,
                    };
                    let Some((attn, pending)) = vulkan.fused_attention_prefill_deferred(
                        input,
                        &mut cache.layers[a.cache_index],
                        &mut kv_stage,
                    ) else {
                        vulkan.end_prefill_group();
                        anyhow::bail!(
                            "attention layer {il} cannot take {n_tokens} rows on the device"
                        );
                    };
                    if !pending.is_empty() {
                        pending_kv.push((a.cache_index, pending));
                    }
                    (
                        (attn.attn_out_buf, 0u64),
                        &a.wo,
                        &w.post_attention_norm,
                        ffn,
                    )
                }
                Layer::Recurrent(w, ffn) => {
                    let r = &w.recurrent;
                    let BetaAlpha::Split { beta, alpha } = &r.beta_alpha else {
                        unreachable!("rows_on_device_serve admits split beta/alpha only");
                    };
                    let conv_channels = dims.conv_channels();
                    let out = vulkan.record_recurrent_rows(
                        (&bufs[0], 0),
                        &w.attn_norm,
                        n_tokens,
                        verify,
                        RecurrentLayerInput {
                            normed: &[],
                            qkv_rotation: None,
                            ba_rotation: None,
                            wqkv: &r.wqkv,
                            wgate: &r.wqkv_gate,
                            wbeta: beta,
                            walpha: alpha,
                            conv_kernel: &r.ssm_conv1d,
                            d_conv: r.ssm_conv1d.len() / conv_channels,
                            dt_bias: &r.ssm_dt_bias,
                            ssm_a: &r.ssm_a,
                            state: cache.recurrent[r.cache_index].device_step(),
                            ssm_norm: &r.ssm_norm,
                            eps,
                            sigmoid_gate: false,
                            grouped: dims.grouped_v_heads,
                            n_k: dims.ssm_n_group,
                            n_v: dims.ssm_dt_rank,
                            head_dim: dims.ssm_head_dim,
                            out_rotation: None,
                            ssm_out: &r.ssm_out,
                            batch_slot: 0,
                        },
                        Vec::new(),
                    );
                    let Some(out) = out else {
                        vulkan.end_prefill_group();
                        if il == 0 {
                            vulkan.fill_kv_rows(kv_stage, pending_kv, cache);
                            return Ok(None);
                        }
                        anyhow::bail!(
                            "recurrent layer {il} cannot take {n_tokens} rows on the device"
                        );
                    };
                    (out, &r.ssm_out, &w.post_attention_norm, ffn)
                }
            };
            let (gate, up, down, ..) = ffn
                .dense_parts()
                .expect("rows_on_device_serve admits dense FFNs only");
            if let Some(pair) = super::ffn_gate_up_pair(gate, up) {
                vulkan.place_weight(&pair);
            }
            let out = vulkan.fused_post_attention_prefill_rows(
                AttnOutSrc::Gpu(&sub_out.0, sub_out.1, n_tokens),
                AttnOutSrc::Gpu(&bufs[0], 0, n_tokens),
                n_tokens,
                wo,
                None,
                post_attention_norm,
                gate,
                up,
                down,
                None,
                eps,
                FfnActivation::Swiglu,
                Some((&bufs[1], 0)),
                None,
                None,
            );
            if out.is_none() {
                vulkan.end_prefill_group();
                anyhow::bail!("layer {il}'s FFN cannot take {n_tokens} rows on the device");
            }
            bufs.swap(0, 1);
            group_layers += 1;
            if group_layers >= super::gemma::prefill_group_layers(layers_per_submit, Some(vulkan)) {
                vulkan.end_prefill_group();
                vulkan.begin_prefill_group();
                group_layers = 0;
            }
        }
        vulkan.end_prefill_group();
        vulkan.fill_deferred_kv_rows(cache);
        // The rows whose logits are wanted, and the head over them on the
        // device; the host's head over the rows read back where the device
        // tail declines.
        let first = if verify { 0 } else { n_tokens - 1 };
        let n_out = n_tokens - first;
        let logits = decode_stages::scope(Stage::Head, || -> Result<Vec<Vec<f32>>> {
            let tail = vulkan.decode_batch_tail(
                AttnOutSrc::Gpu(&bufs[0], (first * n_embd * 4) as u64, n_out),
                n_out,
                &self.output_norm,
                eps,
                &self.output_weight,
                None,
                &vec![None; n_out],
                &vec![0; n_out],
            );
            match tail {
                Some(outcomes) => outcomes
                    .into_iter()
                    .map(|o| match o {
                        crate::engine::arch::ForwardOutcome::Logits(l) => Ok(l),
                        _ => anyhow::bail!("the head was asked for logits only"),
                    })
                    .collect(),
                None => {
                    let all = vulkan.readback_rows(&bufs[0], n_tokens * n_embd);
                    self.head_rows(&all[first * n_embd..], n_out)
                }
            }
        })?;
        vulkan.fill_kv_rows(kv_stage, pending_kv, cache);
        vulkan.finish_op_span(start_pos);
        Ok(Some(logits))
    }

    /// One decode step for several sequences on the host's layer loop, one
    /// token a row: each row's attention or recurrent sub-layer runs on its
    /// own cache and slot as its solo step would, and each layer's FFN and
    /// the head run once over every row. `None` for fewer than two rows.
    pub fn decode_batch_host(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let n_rows = rows.len();
        if n_rows < 2 || tokens.len() != n_rows {
            return Ok(None);
        }
        let n_embd = self.dims.n_embd;
        let mut x = decode_stages::scope(Stage::Embed, || self.embed(tokens))?;
        let mut scratch = LayerScratch::default();
        let decode = crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true);
        let backend: &dyn Backend = &decode;
        for (il, layer) in self.layers.iter().enumerate() {
            let (attn_norm, post_attention_norm, ffn) = match layer {
                Layer::FullAttn(w, ffn) => (&w.attn_norm, &w.post_attention_norm, ffn),
                Layer::Recurrent(w, ffn) => (&w.attn_norm, &w.post_attention_norm, ffn),
            };
            tensor::rmsnorm_into(
                &mut scratch.normed,
                &x,
                attn_norm,
                n_rows,
                n_embd,
                self.dims.rms_eps,
            );
            for (r, row) in rows.iter_mut().enumerate() {
                let normed = &scratch.normed[r * n_embd..(r + 1) * n_embd];
                let sub_out = match layer {
                    Layer::FullAttn(w, _) => w.attn.forward(
                        backend, &self.dims, row.cache, normed, 1, row.pos, None, row.slot,
                    ),
                    Layer::Recurrent(w, _) => w.recurrent.forward(
                        backend,
                        &self.dims,
                        row.cache,
                        normed,
                        1,
                        OutputGate::Silu,
                        row.slot,
                    ),
                };
                tensor::add_inplace(&mut x[r * n_embd..(r + 1) * n_embd], &sub_out);
            }
            self.apply_ffn(
                backend,
                il,
                ffn,
                post_attention_norm,
                &mut x,
                n_rows,
                &mut scratch.ffn,
                &mut scratch.ffn_out,
                &mut scratch.ffn_work,
            );
        }
        decode_stages::scope(Stage::Head, || self.head_rows_on(backend, &x, n_rows)).map(Some)
    }

    /// Whether [`Self::decode_batch`] can serve this trunk's decode steps: a
    /// Vulkan device and every layer in [`Self::rows_on_device`]'s shape.
    pub fn batches_decode(&self) -> bool {
        self.backend
            .as_wgpu()
            .is_some_and(|vulkan| self.rows_on_device_shape(vulkan))
    }

    /// One step for several sequences — `rows[i]` takes `widths[i]` of
    /// `tokens` from its own position (one apiece when `widths` is empty;
    /// the one-token rows first, then the verifying ones) — with the
    /// residual stream on the device and every projection over all of the
    /// rows at once: an attention layer runs each one-token row as its
    /// solo step would (`fused_attention_decode_batch`) and each verifying
    /// row as its own verify would (`fused_attention_prefill_deferred`), a
    /// recurrent layer steps each sequence's state over its own rows
    /// (`record_recurrent_rows`), and each layer's output projection and
    /// FFN is one chain over every row. Every row's logits come back, or
    /// the token `samples` asks for. `None`, with nothing recorded, where
    /// the batch cannot be served.
    pub fn decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        widths: &[usize],
        tokens: &[u32],
        samples: Option<&[Option<super::GreedySampleParams<'_>>]>,
    ) -> Result<Option<Vec<super::ForwardOutcome>>> {
        use crate::engine::backend::vulkan::{
            AttnOutSrc, FfnActivation, FusedAttnPrefillInput, FusedAttnPrefillKv,
            RecurrentLayerInput, RecurrentRowsSeq, RopeYarn,
        };
        if rows.len() < 2 {
            return Ok(None);
        }
        let Some(vulkan) = self.backend.as_wgpu() else {
            return Ok(None);
        };
        if !self.rows_on_device_shape(vulkan) {
            return Ok(None);
        }
        let ones;
        let widths = if widths.is_empty() {
            ones = vec![1; rows.len()];
            &ones[..]
        } else {
            widths
        };
        let n_rows: usize = widths.iter().sum();
        anyhow::ensure!(
            widths.len() == rows.len() && n_rows == tokens.len(),
            "one width per row and one token per row of the pass"
        );
        let n_dec = widths.iter().take_while(|&&w| w == 1).count();
        anyhow::ensure!(
            widths[n_dec..].iter().all(|&w| w > 1),
            "the one-token rows of a batch come first"
        );
        // A verify is taken as rows only where its own pass would be.
        if n_dec < rows.len() && !self.rows_on_device_serve(vulkan) {
            return Ok(None);
        }
        let dims = &self.dims;
        let n_embd = dims.n_embd;
        let eps = dims.rms_eps;
        let q_dim = dims.n_head * dims.head_dim;
        let kv_dim = dims.n_head_kv * dims.head_dim;
        let n_attn = self
            .layers
            .iter()
            .filter(|l| matches!(l, Layer::FullAttn(..)))
            .count();
        // A stage per verifying row for its K/V rows, as its solo verify has.
        let mut stages = Vec::with_capacity(rows.len() - n_dec);
        for &w in &widths[n_dec..] {
            let Some(stage) = (!super::gemma::prefill_kv_wait())
                .then(|| vulkan.kv_readback_stage((n_attn * w * kv_dim * 2 * 4) as u64))
                .flatten()
            else {
                return Ok(None);
            };
            stages.push(stage);
        }
        let mut pending_kv: Vec<Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)>> =
            (n_dec..rows.len()).map(|_| Vec::new()).collect();
        for row in &mut rows[n_dec..] {
            row.cache.discard_pending_rows();
        }
        let x = self.embed(tokens)?;
        let device_rows = crate::engine::backend::vulkan::prefill_rows_capacity(n_rows);
        let mut bufs: [wgpu::Buffer; 2] =
            std::array::from_fn(|_| vulkan.prefill_rows_buffer(device_rows * n_embd));
        vulkan.upload_rows(&bufs[0], &x);
        vulkan.begin_op_span();
        let layers_per_submit = super::gemma::prefill_layers_per_submit();
        let mut group_layers = 0usize;
        vulkan.begin_prefill_group();
        for (il, layer) in self.layers.iter().enumerate() {
            let _scratch_lease = vulkan.scratch_lease();
            let (sub_out, wo, post_attention_norm, ffn) = match layer {
                Layer::FullAttn(w, ffn) => {
                    let a = &w.attn;
                    let attn_input = FusedAttnPrefillInput {
                        x_gpu: Some((&bufs[0], 0)),
                        attn_norm: Some(&w.attn_norm),
                        q_bias: None,
                        pairing: crate::engine::tensor::RopeLayout::Neox,
                        yarn: RopeYarn::IDENTITY,
                        normalize_v: false,
                        attn_gate: Some(&a.wgate),
                        normed: &[],
                        n_tokens: n_rows,
                        start_pos: 0,
                        wq: &a.wq,
                        q_norm: Some(&a.attn_q_norm),
                        kv: Some(FusedAttnPrefillKv {
                            k_bias: None,
                            v_bias: None,
                            wk: &a.wk,
                            k_norm: Some(&a.attn_k_norm),
                            wv: Some(&a.wv),
                        }),
                        n_head: dims.n_head,
                        n_head_kv: dims.n_head_kv,
                        head_dim: dims.head_dim,
                        rope_dim: dims.rope_dim,
                        rope_freq_base: dims.rope_freq_base,
                        freq_factors: None,
                        eps,
                        n_swa: 0,
                        causal: true,
                        scale: 1.0 / (dims.head_dim as f32).sqrt(),
                        want_attn_out_host: false,
                    };
                    let (dec_rows, verify_rows) = rows.split_at_mut(n_dec);
                    let decoded = (n_dec > 0)
                        .then(|| {
                            let input = FusedAttnPrefillInput {
                                n_tokens: n_dec,
                                ..attn_input
                            };
                            vulkan.fused_attention_decode_batch(
                                &input,
                                &w.attn_norm,
                                dec_rows,
                                a.cache_index,
                                0,
                            )
                        })
                        .flatten();
                    if n_dec > 0 && decoded.is_none() {
                        vulkan.end_prefill_group();
                        if il == 0 {
                            return Ok(None);
                        }
                        anyhow::bail!("attention layer {il} cannot take a batched decode step");
                    }
                    let attn_out = if verify_rows.is_empty() {
                        decoded.expect("a batch of one-token rows decoded above")
                    } else {
                        // Every row's attention output gathered for the
                        // post-attention chain.
                        let all = vulkan.prefill_rows_buffer(device_rows * q_dim);
                        if let Some(decoded) = &decoded {
                            vulkan.copy_rows(decoded, 0, &all, 0, n_dec * q_dim);
                        }
                        let mut at = n_dec;
                        for (j, row) in verify_rows.iter_mut().enumerate() {
                            let w = widths[n_dec + j];
                            let input = FusedAttnPrefillInput {
                                x_gpu: Some((&bufs[0], (at * n_embd * 4) as u64)),
                                n_tokens: w,
                                start_pos: row.pos,
                                ..attn_input
                            };
                            let Some((attn, pending)) = vulkan.fused_attention_prefill_deferred(
                                input,
                                &mut row.cache.layers[a.cache_index],
                                &mut stages[j],
                            ) else {
                                vulkan.end_prefill_group();
                                anyhow::bail!(
                                    "attention layer {il} cannot verify a draft in a batched step"
                                );
                            };
                            if !pending.is_empty() {
                                pending_kv[j].push((a.cache_index, pending));
                            }
                            vulkan.copy_rows(&attn.attn_out_buf, 0, &all, at * q_dim, w * q_dim);
                            at += w;
                        }
                        all
                    };
                    ((attn_out, 0u64), &a.wo, &w.post_attention_norm, ffn)
                }
                Layer::Recurrent(w, ffn) => {
                    let r = &w.recurrent;
                    let BetaAlpha::Split { beta, alpha } = &r.beta_alpha else {
                        unreachable!("rows_on_device_serve admits split beta/alpha only");
                    };
                    let mut seqs = rows
                        .iter_mut()
                        .zip(widths)
                        .map(|(row, &w)| RecurrentRowsSeq {
                            state: row.cache.recurrent[r.cache_index].device_step(),
                            n_rows: w,
                            keep_rows: w > 1,
                        });
                    let first = seqs.next().expect("a batch has rows");
                    let others: Vec<RecurrentRowsSeq<'_>> = seqs.collect();
                    let conv_channels = dims.conv_channels();
                    let out = vulkan.record_recurrent_rows(
                        (&bufs[0], 0),
                        &w.attn_norm,
                        first.n_rows,
                        first.keep_rows,
                        RecurrentLayerInput {
                            normed: &[],
                            qkv_rotation: None,
                            ba_rotation: None,
                            wqkv: &r.wqkv,
                            wgate: &r.wqkv_gate,
                            wbeta: beta,
                            walpha: alpha,
                            conv_kernel: &r.ssm_conv1d,
                            d_conv: r.ssm_conv1d.len() / conv_channels,
                            dt_bias: &r.ssm_dt_bias,
                            ssm_a: &r.ssm_a,
                            state: first.state,
                            ssm_norm: &r.ssm_norm,
                            eps,
                            sigmoid_gate: false,
                            grouped: dims.grouped_v_heads,
                            n_k: dims.ssm_n_group,
                            n_v: dims.ssm_dt_rank,
                            head_dim: dims.ssm_head_dim,
                            out_rotation: None,
                            ssm_out: &r.ssm_out,
                            batch_slot: 0,
                        },
                        others,
                    );
                    let Some(out) = out else {
                        vulkan.end_prefill_group();
                        if il == 0 {
                            return Ok(None);
                        }
                        anyhow::bail!("recurrent layer {il} cannot take a batched decode step");
                    };
                    (out, &r.ssm_out, &w.post_attention_norm, ffn)
                }
            };
            let (gate, up, down, ..) = ffn
                .dense_parts()
                .expect("rows_on_device_serve admits dense FFNs only");
            if let Some(pair) = super::ffn_gate_up_pair(gate, up) {
                vulkan.place_weight(&pair);
            }
            let out = vulkan.fused_post_attention_prefill_rows(
                AttnOutSrc::Gpu(&sub_out.0, sub_out.1, n_rows),
                AttnOutSrc::Gpu(&bufs[0], 0, n_rows),
                n_rows,
                wo,
                None,
                post_attention_norm,
                gate,
                up,
                down,
                None,
                eps,
                FfnActivation::Swiglu,
                Some((&bufs[1], 0)),
                None,
                None,
            );
            if out.is_none() {
                vulkan.end_prefill_group();
                anyhow::bail!("layer {il}'s FFN cannot take a batched decode step");
            }
            bufs.swap(0, 1);
            group_layers += 1;
            // The first layer goes on its own: the device waits for the
            // first submission, and every layer after it records while it
            // runs.
            if group_layers >= layers_per_submit.max(1) || il == 0 {
                vulkan.end_prefill_group();
                vulkan.begin_prefill_group();
                group_layers = 0;
            }
        }
        vulkan.end_prefill_group();
        for ((row, stage), pending) in rows[n_dec..].iter_mut().zip(stages).zip(pending_kv) {
            vulkan.fill_deferred_kv_rows(row.cache);
            vulkan.fill_kv_rows(stage, pending, row.cache);
        }
        let slots = super::batch_sample_slots(rows, widths);
        let pos = rows.first().map_or(0, |r| r.pos);
        let no_samples;
        let samples = match samples.filter(|_| vulkan.gpu_sample()) {
            Some(samples) => samples,
            None => {
                no_samples = vec![None; n_rows];
                &no_samples[..]
            }
        };
        let tail = decode_stages::scope(Stage::Head, || {
            vulkan.decode_batch_tail(
                AttnOutSrc::Gpu(&bufs[0], 0, n_rows),
                n_rows,
                &self.output_norm,
                eps,
                &self.output_weight,
                None,
                samples,
                &slots,
            )
        });
        let outcomes = match tail {
            Some(outcomes) => outcomes,
            None => {
                let h = vulkan.readback_rows(&bufs[0], n_rows * n_embd);
                decode_stages::scope(Stage::Head, || self.head_rows(&h, n_rows))?
                    .into_iter()
                    .map(super::ForwardOutcome::Logits)
                    .collect()
            }
        };
        vulkan.finish_op_span(pos);
        Ok(Some(outcomes))
    }

    /// One token's layer loop, the final norm and the output head as device
    /// submissions, the logits read back — see the call in
    /// [`Self::forward`]. `None` when a layer cannot be recorded (a
    /// mixture-of-experts FFN, a fold the kernels do not cover, a shape
    /// outside them), before anything has been submitted.
    fn forward_token_on_device(
        &self,
        vulkan: &crate::engine::backend::vulkan::VulkanBackend,
        cache: &mut KvCache,
        x: &[f32],
        start_pos: usize,
        slot_id: usize,
    ) -> Option<Vec<f32>> {
        use crate::engine::backend::vulkan::{
            FfnActivation, FusedAttentionLayerInput, RecurrentLayerInput,
        };
        let dims = &self.dims;
        let n_embd = dims.n_embd;
        let eps = dims.rms_eps;
        // Every fold the chain applies over its own norm buffer has to
        // divide the width; checked for every layer before recording.
        let fold_ok = |rot: Option<&Rotation>, width: usize| {
            rot.is_none_or(|r| {
                !r.has_permutation()
                    && width.is_multiple_of(r.block_size())
                    && r.block_size() >= 512
            })
        };
        // Everything a layer's recording could decline is checked here,
        // before any of it: a recording that stops halfway would leave the
        // attention caches advanced past rows that were never written.
        for layer in &self.layers {
            let ffn = match layer {
                Layer::FullAttn(w, ffn) => {
                    let a = &w.attn;
                    if !fold_ok(a.qkv_in.as_ref(), n_embd)
                        || !fold_ok(a.o_in.as_ref(), dims.n_head * dims.head_dim)
                    {
                        return None;
                    }
                    ffn
                }
                Layer::Recurrent(w, ffn) => {
                    let r = &w.recurrent;
                    let hd = dims.ssm_head_dim;
                    let shares = match (&r.qkv_in, &r.ba_in) {
                        (None, None) | (Some(_), None) => true,
                        (Some(a), Some(b)) => a.same_as(b),
                        (None, Some(_)) => false,
                    };
                    if !matches!(r.beta_alpha, BetaAlpha::Split { .. })
                        || !shares
                        || !fold_ok(r.qkv_in.as_ref(), n_embd)
                        || !fold_ok(
                            r.out_in.as_ref().map(|o| o.without_permutation()).as_ref(),
                            dims.value_dim(),
                        )
                        || hd > 256
                        || !hd.is_power_of_two()
                        || !dims.ssm_dt_rank.is_multiple_of(dims.ssm_n_group)
                        || !(1..=8).contains(&(r.ssm_conv1d.len() / dims.conv_channels()))
                    {
                        return None;
                    }
                    ffn
                }
            };
            let (gate, _, _, gate_up_in, down_in) = ffn.dense_parts()?;
            if !fold_ok(gate_up_in, n_embd) || !fold_ok(down_in, gate.out_dim) {
                return None;
            }
        }

        let mut tok = vulkan.hybrid_decode_begin(x, eps);
        // The token in several submissions — see `hybrid_flush` — of two
        // layers each: a layer takes the card about as long as the host
        // takes to record it, so short, equal groups keep the card right
        // behind the host (a group that doubles leaves it waiting on the
        // long ones). `ORANGU_HYBRID_FLUSH_LAYERS=0` keeps it one.
        static FLUSH_EVERY: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
            crate::engine::backend::env_tuning_value(
                "ORANGU_HYBRID_FLUSH_LAYERS",
                2usize,
                "an integer (0 for one submission)",
                |_| true,
            )
        });
        // Every norm but the first is recorded fused with the residual add
        // before it (`hybrid_record_add_norm`), so a sub-layer is handed
        // the norm that follows it.
        fn attn_norm_of<F>(layer: &Layer<F>) -> &[f32] {
            match layer {
                Layer::FullAttn(w, _) => &w.attn_norm,
                Layer::Recurrent(w, _) => &w.attn_norm,
            }
        }
        decode_stages::scope(Stage::DeviceRecord, || {
            for (il, layer) in self.layers.iter().enumerate() {
                if *FLUSH_EVERY > 0 && il > 0 && il.is_multiple_of(*FLUSH_EVERY) {
                    vulkan.hybrid_flush(&mut tok);
                }
                if il == 0 {
                    vulkan.hybrid_record_norm(&mut tok, attn_norm_of(layer));
                }
                let ffn = match layer {
                    Layer::FullAttn(w, ffn) => {
                        vulkan.hybrid_record_input(&mut tok, w.attn.qkv_in.as_ref());
                        let a = &w.attn;
                        let ok = vulkan.hybrid_record_attention(
                            &mut tok,
                            FusedAttentionLayerInput {
                                normed: &[],
                                wq: &a.wq,
                                wgate: Some(&a.wgate),
                                wk: &a.wk,
                                wv: &a.wv,
                                q_norm: &a.attn_q_norm,
                                k_norm: &a.attn_k_norm,
                                n_head: dims.n_head,
                                n_head_kv: dims.n_head_kv,
                                head_dim: dims.head_dim,
                                rope_dim: dims.rope_dim,
                                rope_freq_base: dims.rope_freq_base,
                                eps,
                                pos: start_pos,
                                o_rotation: a.o_in.as_ref(),
                                wo: &a.wo,
                                cache: &mut cache.layers[a.cache_index],
                                batch_slot: slot_id,
                                selection: None,
                                window: None,
                                sinks: None,
                            },
                            Some(&w.post_attention_norm),
                        );
                        if !ok {
                            return None;
                        }
                        vulkan.hybrid_stamp(&mut tok, "attn");
                        ffn
                    }
                    Layer::Recurrent(w, ffn) => {
                        let r = &w.recurrent;
                        let BetaAlpha::Split { beta, alpha } = &r.beta_alpha else {
                            return None;
                        };
                        let conv_channels = dims.conv_channels();
                        let ok = vulkan.hybrid_record_recurrent(
                            &mut tok,
                            RecurrentLayerInput {
                                normed: &[],
                                qkv_rotation: r.qkv_in.as_ref(),
                                ba_rotation: r.ba_in.as_ref(),
                                wqkv: &r.wqkv,
                                wgate: &r.wqkv_gate,
                                wbeta: beta,
                                walpha: alpha,
                                conv_kernel: &r.ssm_conv1d,
                                d_conv: r.ssm_conv1d.len() / conv_channels,
                                dt_bias: &r.ssm_dt_bias,
                                ssm_a: &r.ssm_a,
                                state: cache.recurrent[r.cache_index].device_step(),
                                ssm_norm: &r.ssm_norm,
                                eps,
                                sigmoid_gate: false,
                                grouped: self.dims.grouped_v_heads,
                                n_k: dims.ssm_n_group,
                                n_v: dims.ssm_dt_rank,
                                head_dim: dims.ssm_head_dim,
                                out_rotation: r.out_in.as_ref(),
                                ssm_out: &r.ssm_out,
                                batch_slot: slot_id,
                            },
                            Some(&w.post_attention_norm),
                        );
                        if !ok {
                            return None;
                        }
                        vulkan.hybrid_stamp(&mut tok, "recurrent");
                        ffn
                    }
                };
                let (gate, up, down, gate_up_in, down_in) = ffn.dense_parts()?;
                vulkan.hybrid_record_input(&mut tok, gate_up_in);
                if !vulkan.hybrid_record_ffn(
                    &mut tok,
                    gate,
                    up,
                    down,
                    FfnActivation::Swiglu,
                    down_in,
                    Some(
                        self.layers
                            .get(il + 1)
                            .map_or(&self.output_norm[..], attn_norm_of),
                    ),
                ) {
                    return None;
                }
                vulkan.hybrid_stamp(&mut tok, "ffn");
            }
            // The head: `n` is the final norm's output now.
            vulkan.hybrid_record_input(&mut tok, self.head_in.as_ref());
            Some(())
        })?;
        let logits = vulkan.hybrid_record_head(&mut tok, &self.output_weight);
        Some(decode_stages::scope(Stage::DeviceSubmit, || {
            vulkan.hybrid_decode_finish_logits(tok, start_pos, (&logits.0, logits.1, logits.2))
        }))
    }

    // Eight because the scratch buffers are threaded rather than held in
    // `self`; grouping them into `LayerScratch` already removed one.
    #[allow(clippy::too_many_arguments)]
    fn forward_full_attn_layer(
        &self,
        backend: &dyn Backend,
        il: usize,
        layer: &FullAttnWeights,
        ffn: &F,
        cache: &mut KvCache,
        x: &mut [f32],
        n_tokens: usize,
        start_pos: usize,
        scratch: &mut LayerScratch,
        slot: usize,
    ) -> Result<()> {
        let LayerScratch {
            normed,
            ffn: ffn_scratch,
            ffn_out,
            ffn_work,
        } = scratch;
        let n_embd = self.dims.n_embd;

        tensor::rmsnorm_into(
            normed,
            x,
            &layer.attn_norm,
            n_tokens,
            n_embd,
            self.dims.rms_eps,
        );
        let sub_out = layer.attn.forward(
            backend, &self.dims, cache, normed, n_tokens, start_pos, None, slot,
        );

        tensor::add_inplace(x, &sub_out);
        self.apply_ffn(
            backend,
            il,
            ffn,
            &layer.post_attention_norm,
            x,
            n_tokens,
            ffn_scratch,
            ffn_out,
            ffn_work,
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_recurrent_layer(
        &self,
        backend: &dyn Backend,
        il: usize,
        layer: &RecurrentWeights,
        ffn: &F,
        cache: &mut KvCache,
        x: &mut [f32],
        n_tokens: usize,
        scratch: &mut LayerScratch,
        slot: usize,
    ) -> Result<()> {
        let LayerScratch {
            normed,
            ffn: ffn_scratch,
            ffn_out,
            ffn_work,
        } = scratch;
        let n_embd = self.dims.n_embd;

        tensor::rmsnorm_into(
            normed,
            x,
            &layer.attn_norm,
            n_tokens,
            n_embd,
            self.dims.rms_eps,
        );
        let sub_out = layer.recurrent.forward(
            backend,
            &self.dims,
            cache,
            normed,
            n_tokens,
            OutputGate::Silu,
            slot,
        );

        tensor::add_inplace(x, &sub_out);
        self.apply_ffn(
            backend,
            il,
            ffn,
            &layer.post_attention_norm,
            x,
            n_tokens,
            ffn_scratch,
            ffn_out,
            ffn_work,
        );
        Ok(())
    }

    /// The second half of a pre-norm block, identical for both layer kinds:
    /// norm the residual stream, run the architecture's FFN, add it back.
    // Eight because the scratch buffers are threaded rather than held in
    // `self`, the same reason `forward_full_attn_layer` carries this allow:
    // `forward` takes `&self` and two layers may be in flight at once.
    #[allow(clippy::too_many_arguments)]
    fn apply_ffn(
        &self,
        backend: &dyn Backend,
        il: usize,
        ffn: &F,
        post_attention_norm: &[f32],
        x: &mut [f32],
        n_tokens: usize,
        normed: &mut Vec<f32>,
        out: &mut Vec<f32>,
        work: &mut super::FfnScratch,
    ) {
        let n_embd = self.dims.n_embd;
        tensor::rmsnorm_into(
            normed,
            x,
            post_attention_norm,
            n_tokens,
            n_embd,
            self.dims.rms_eps,
        );
        // The next layer's routed stacks, staged while this layer's own
        // submission runs.
        let next: Vec<&ExpertQuantMatrix> = self
            .layers
            .get(il + 1)
            .map(|l| match l {
                Layer::FullAttn(_, f) | Layer::Recurrent(_, f) => f.routed_stacks(),
            })
            .unwrap_or_default();
        if ffn.times_its_own_stages() {
            ffn.forward_into_staging(backend, out, work, n_embd, normed, n_tokens, il, &next);
        } else {
            decode_stages::scope(Stage::FfnDense, || {
                ffn.forward_into(backend, out, work, n_embd, normed, n_tokens, il)
            });
        }
        tensor::add_inplace(x, out);
    }
}

impl Trunk<MoeFfn> {
    /// Loads a MoE trunk — `qwen35moe` and `qwen3next` differ only in their
    /// recurrent tensor names, which [`RecurrentWeights::load`] already
    /// absorbs, so both come through here.
    pub fn load_moe(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        loaded
            .metadata_u64("expert_count")
            .context("missing expert_count")?;
        let n_expert_used = loaded
            .metadata_u64("expert_used_count")
            .context("missing expert_used_count")? as usize;
        // The MoE FFN claims no folded weight: a file that folds its
        // experts fails `FoldLedger::finish` naming the first of them.
        let trunk = Self::load(loaded, backend, |i, _fold| {
            MoeFfn::load(&LayerTensors { loaded, i }, n_expert_used)
        })?;
        // The expert streaming region ahead of the weights — see
        // `super::reserve_expert_region`.
        super::reserve_expert_region(
            trunk.backend.as_ref(),
            trunk.layers.iter().flat_map(|layer| {
                let ffn = match layer {
                    Layer::Recurrent(_, ffn) | Layer::FullAttn(_, ffn) => ffn,
                };
                [
                    (ffn.gate_exps.stack_matrix().raw_bytes().len()
                        + ffn.up_exps.stack_matrix().raw_bytes().len()) as u64,
                    ffn.down_exps.stack_matrix().raw_bytes().len() as u64,
                ]
            }),
        );
        Ok(trunk)
    }
}

impl Trunk<DenseFfn> {
    pub fn load_dense(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        Self::load(loaded, backend, |i, fold| {
            let t = LayerTensors { loaded, i };
            let gate = t.matrix("ffn_gate.weight")?;
            let down = t.matrix("ffn_down.weight")?;
            let gate_up_in = fold.shared_input(
                &[&t.name("ffn_gate.weight"), &t.name("ffn_up.weight")],
                gate.in_dim,
            )?;
            let down_in = fold.input(&t.name("ffn_down.weight"), down.in_dim, None)?;
            Ok(DenseFfn {
                gate,
                up: t.matrix("ffn_up.weight")?,
                down,
                gate_up_in,
                down_in,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::CpuBackend;
    use crate::engine::kv_cache::KvCache;

    fn test_dims(n_head: usize, n_head_kv: usize, head_dim: usize) -> Dims {
        Dims {
            n_embd: n_head * head_dim,
            n_head,
            n_head_kv,
            head_dim,
            rope_dim: head_dim,
            rope_freq_base: 10000.0,
            rms_eps: 1e-6,
            ssm_d_conv: 4,
            ssm_head_dim: 1,
            ssm_n_group: 1,
            ssm_dt_rank: 1,
            grouped_v_heads: false,
        }
    }

    /// **The gathered path must be a specialization of the dense one, not a
    /// second opinion.** Given a selection that names every visible
    /// position, `attend_selected` has to produce exactly what
    /// `engine::attention` produces for the same query and cache — because
    /// that is the case `qwen4exp` deliberately *skips* the indexer for, and
    /// the two paths would otherwise disagree at the threshold where one
    /// hands over to the other.
    ///
    /// This is also the only cheap check on the gather: with a real
    /// indexer-selected subset there is nothing to compare against, so a
    /// grouped-query-attention head mapping mistake (a `kv_head` off by a
    /// group) would be invisible. Here `n_head_kv` is deliberately smaller
    /// than `n_head`, so that mapping is exercised rather than degenerate.
    /// The (token, kv head) form reads each gathered row once for its whole
    /// query-head group; every head's arithmetic is the per-head form's, so
    /// the two agree bit for bit — over ragged, overlapping selections of
    /// different lengths and more than one kv head.
    #[test]
    fn the_by_head_prompt_delta_rule_is_the_per_token_loop_exactly() {
        use crate::engine::kv_cache::RecurrentSpec;
        use crate::engine::loader::QuantMatrix;
        const N_EMBD: usize = 8;
        const HEAD: usize = 4;
        const N_K: usize = 2;
        const N_V: usize = 4;
        const D_CONV: usize = 4;
        const N_TOKENS: usize = 11;
        let value = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * 7 + seed * 13) as f32 * 0.31).sin() * 0.6)
                .collect()
        };
        let matrix =
            |seed, out: usize| QuantMatrix::from_f32_rows(value(seed, out * N_EMBD), N_EMBD, out);
        let channels = 2 * N_K * HEAD + N_V * HEAD;
        for (grouped, gate) in [(true, OutputGate::Sigmoid), (false, OutputGate::Silu)] {
            let dims = Dims {
                n_embd: N_EMBD,
                n_head: 2,
                n_head_kv: 1,
                head_dim: 4,
                rope_dim: 4,
                rope_freq_base: 10_000.0,
                rms_eps: 1e-6,
                ssm_d_conv: D_CONV,
                ssm_head_dim: HEAD,
                ssm_n_group: N_K,
                ssm_dt_rank: N_V,
                grouped_v_heads: grouped,
            };
            let layer = Recurrent {
                wqkv: matrix(1, channels),
                wqkv_gate: matrix(2, N_V * HEAD),
                beta_alpha: BetaAlpha::Split {
                    beta: matrix(3, N_V),
                    alpha: matrix(4, N_V),
                },
                ssm_conv1d: value(5, channels * D_CONV),
                ssm_dt_bias: value(6, N_V),
                ssm_a: value(7, N_V).iter().map(|a| -a.abs() - 0.1).collect(),
                ssm_norm: value(8, HEAD).iter().map(|w| w + 1.0).collect(),
                ssm_out: QuantMatrix::from_f32_rows(
                    value(9, N_EMBD * N_V * HEAD),
                    N_V * HEAD,
                    N_EMBD,
                ),
                qkv_in: None,
                ba_in: None,
                out_in: None,
                cache_index: 0,
            };
            let spec = RecurrentSpec::delta_net(channels, D_CONV, N_V, HEAD);
            let normed = value(10, N_TOKENS * N_EMBD);
            let run = |keep_rows: bool| {
                let mut cache = KvCache::new_mixed(32, &[], &[spec]);
                // A warm-up prompt, so the window and the states are not zero.
                layer.forward(
                    &CpuBackend,
                    &dims,
                    &mut cache,
                    &value(11, 3 * N_EMBD),
                    3,
                    gate,
                    0,
                );
                if keep_rows {
                    cache.keep_verify_rows();
                }
                let out = layer.forward(&CpuBackend, &dims, &mut cache, &normed, N_TOKENS, gate, 0);
                let snap = cache.recurrent[0].host_snapshot();
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                (bits(&out), bits(&snap.state), bits(&snap.conv))
            };
            let by_head = run(false);
            let per_token = run(true);
            assert_eq!(by_head.0, per_token.0, "outputs, grouped {grouped}");
            assert_eq!(by_head.1, per_token.1, "states, grouped {grouped}");
            assert_eq!(by_head.2, per_token.2, "conv window, grouped {grouped}");
        }
    }

    #[test]
    fn grouped_selected_attention_is_the_per_head_form_exactly() {
        let (n_head, n_head_kv, head_dim) = (8usize, 2usize, 16usize);
        let dims = test_dims(n_head, n_head_kv, head_dim);
        let kv_dim = n_head_kv * head_dim;
        let n_pos = 40usize;
        let mut cache = KvCache::new(1, 64, kv_dim);
        for p in 0..n_pos {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 7 + i) as f32 * 0.37).sin())
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 5 + i) as f32 * 0.23).cos())
                .collect();
            cache.layers[0].push(&k, &v);
        }
        let n_tokens = 6usize;
        let q: Vec<f32> = (0..n_tokens * n_head * head_dim)
            .map(|i| (i as f32 * 0.113).sin())
            .collect();
        let selection: Vec<Vec<usize>> = (0..n_tokens)
            .map(|t| {
                (0..n_pos)
                    .filter(|p| (p * (t + 2)) % 5 != 1)
                    .take(10 + 4 * t)
                    .collect()
            })
            .collect();
        let scale = 0.25;
        let grouped = attend_selected_grouped(&q, &cache.layers[0], &selection, &dims, scale);
        let per_head = attend_selected_per_head(&q, &cache.layers[0], &selection, &dims, scale);
        assert_eq!(grouped, per_head);
    }

    /// The key-chunked form is the per-head softmax-weighted sum to within
    /// rounding: over many chunks, ragged selections (so some chunks of a
    /// short one are empty), and scores large enough that the chunks'
    /// maxima differ by far more than `exp` can span.
    #[test]
    fn split_selected_attention_is_the_per_head_form() {
        let (n_head, n_head_kv, head_dim) = (8usize, 2usize, 16usize);
        let dims = test_dims(n_head, n_head_kv, head_dim);
        let kv_dim = n_head_kv * head_dim;
        let n_pos = 700usize;
        let mut cache = KvCache::new(1, 1024, kv_dim);
        for p in 0..n_pos {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 7 + i) as f32 * 0.37).sin())
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 5 + i) as f32 * 0.23).cos())
                .collect();
            cache.layers[0].push(&k, &v);
        }
        for scale in [0.25f32, 6.0] {
            for n_tokens in [1usize, 3] {
                let q: Vec<f32> = (0..n_tokens * n_head * head_dim)
                    .map(|i| (i as f32 * 0.113).sin())
                    .collect();
                let selection: Vec<Vec<usize>> = (0..n_tokens)
                    .map(|t| {
                        (0..n_pos)
                            .filter(|p| (p * (t + 2)) % 5 != 1)
                            .take([600, 70, 1][t % 3])
                            .collect()
                    })
                    .collect();
                let split = attend_selected_split(&q, &cache.layers[0], &selection, &dims, scale);
                let per_head =
                    attend_selected_per_head(&q, &cache.layers[0], &selection, &dims, scale);
                let worst = split
                    .iter()
                    .zip(&per_head)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(worst < 1e-5, "scale {scale}, {n_tokens} tokens: {worst}");
            }
        }
    }

    #[test]
    fn a_full_selection_reproduces_the_dense_attention_exactly() {
        let (n_head, n_head_kv, head_dim) = (4usize, 2usize, 8usize);
        let dims = test_dims(n_head, n_head_kv, head_dim);
        let n_tokens = 3usize;
        let kv_dim = n_head_kv * head_dim;

        let mut cache = KvCache::new(1, 16, kv_dim);
        for p in 0..n_tokens {
            let k: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 31 + i * 7) % 13) as f32 * 0.1)
                .collect();
            let v: Vec<f32> = (0..kv_dim)
                .map(|i| ((p * 17 + i * 5) % 11) as f32 * 0.2)
                .collect();
            cache.layers[0].push(&k, &v);
        }
        let q: Vec<f32> = (0..n_tokens * n_head * head_dim)
            .map(|i| ((i * 3) % 9) as f32 * 0.15 - 0.5)
            .collect();
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut dense: Vec<f32> = Vec::new();
        crate::engine::attention::attention(
            &mut dense,
            &q,
            &mut cache.layers[0],
            &crate::engine::attention::Params {
                backend: &CpuBackend,
                device: 0,
                n_head,
                n_head_kv,
                head_dim,
                scale,
                causal: true,
                n_swa: 0,
                start_pos: 0,
                n_tokens,
            },
            |t| (0, t),
        );

        let selection: Vec<Vec<usize>> = (0..n_tokens).map(|t| (0..=t).collect()).collect();
        let gathered = attend_selected(&q, &cache.layers[0], &selection, &dims, scale);

        assert_eq!(gathered.len(), dense.len());
        for (i, (g, d)) in gathered.iter().zip(dense.iter()).enumerate() {
            assert!(
                (g - d).abs() < 1e-5,
                "element {i} differs: gathered {g}, dense {d}"
            );
        }
    }

    /// A selection that drops a position must actually drop it: the softmax
    /// is taken over the gathered scores alone, so excluding the *only*
    /// other key leaves the remaining one with all the weight and the
    /// output is that key's value verbatim.
    #[test]
    fn an_excluded_position_contributes_nothing() {
        let (n_head, n_head_kv, head_dim) = (1usize, 1usize, 4usize);
        let dims = test_dims(n_head, n_head_kv, head_dim);
        let mut cache = KvCache::new(1, 8, head_dim);
        cache.layers[0].push(&[1.0, 0.0, 0.0, 0.0], &[9.0, 9.0, 9.0, 9.0]);
        cache.layers[0].push(&[0.0, 1.0, 0.0, 0.0], &[1.0, 2.0, 3.0, 4.0]);

        let q = vec![1.0f32, 1.0, 0.0, 0.0];
        let out = attend_selected(&q, &cache.layers[0], &[vec![1]], &dims, 1.0);
        assert_eq!(out, vec![1.0, 2.0, 3.0, 4.0]);
    }

    use super::split_beta_alpha;

    /// A packed `ssm_ba` row is grouped by K/V group, not by kind: within
    /// each group its `group` beta values come first, then its `group` alpha
    /// values. Reading it as "all beta then all alpha" produces a
    /// well-formed vector of the right length carrying the wrong numbers,
    /// which is invisible downstream — decay and gating both still run.
    /// The four-pass reading of the delta rule, written out literally — the
    /// shape [`delta_head_step`] replaced, kept here as the thing it has to
    /// agree with.
    fn delta_head_step_reference(
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        decay: f32,
        out: &mut [f32],
    ) {
        let head_dim = out.len();
        for s in state.iter_mut() {
            *s *= decay;
        }
        let mut sk = vec![0f32; head_dim];
        for a in 0..head_dim {
            let mut sum = 0f32;
            for b in 0..head_dim {
                sum += k[b] * state[b * head_dim + a];
            }
            sk[a] = sum;
        }
        let d: Vec<f32> = (0..head_dim).map(|a| beta * (v[a] - sk[a])).collect();
        for i in 0..head_dim {
            for j in 0..head_dim {
                state[i * head_dim + j] += k[i] * d[j];
            }
        }
        for j in 0..head_dim {
            let mut sum = 0f32;
            for i in 0..head_dim {
                sum += q[i] * state[i * head_dim + j];
            }
            out[j] = sum;
        }
    }

    /// The fused two-sweep kernel must be **bit-identical** to the four-pass
    /// form, not merely close.
    ///
    /// Exactness is the claim the rewrite was allowed to make: every
    /// accumulator still sums in ascending index order, and folding the decay
    /// into the read of the row it scales cannot change a value. A tolerance
    /// here would let a real reordering through, and a recurrence carries its
    /// own error forward — a state matrix that drifts by an ulp a token is a
    /// different model a thousand tokens later.
    ///
    /// Run at a model-shaped `head_dim`, and over several steps against the
    /// *same* state, because the state is what carries a discrepancy.
    #[test]
    fn the_fused_delta_step_is_bit_identical_to_the_four_pass_form() {
        let head_dim = 128;
        // Deterministic, irregular, and spanning both signs — a smooth ramp
        // would let a reordering cancel out instead of showing up.
        let value = |n: usize| ((n as f32 * 0.7391).sin() * 1.7 + 0.03 * n as f32).fract() - 0.5;

        let mut fused: Vec<f32> = (0..head_dim * head_dim).map(value).collect();
        let mut reference = fused.clone();

        for step in 0..4 {
            let q: Vec<f32> = (0..head_dim).map(|i| value(i + 11 * step + 3)).collect();
            let k: Vec<f32> = (0..head_dim).map(|i| value(i + 29 * step + 7)).collect();
            let v: Vec<f32> = (0..head_dim).map(|i| value(i + 53 * step + 13)).collect();
            let beta = 0.31 + 0.05 * step as f32;
            let decay = 0.87 - 0.03 * step as f32;

            let mut out_fused = vec![0f32; head_dim];
            let mut sk = vec![0f32; head_dim];
            let mut d = vec![0f32; head_dim];
            delta_head_step(
                &mut fused,
                &q,
                &k,
                &v,
                beta,
                decay,
                &mut out_fused,
                &mut sk,
                &mut d,
            );

            let mut out_reference = vec![0f32; head_dim];
            delta_head_step_reference(&mut reference, &q, &k, &v, beta, decay, &mut out_reference);

            assert_eq!(out_fused, out_reference, "output differs at step {step}");
            assert_eq!(fused, reference, "state differs at step {step}");
        }
        // The state must actually have moved, or the comparison above proves
        // nothing about a kernel that did no work.
        assert!(fused.iter().any(|&s| s != 0.0));
    }

    /// `out` is accumulated into, so a caller handing over a dirty buffer would
    /// add this head's output to whatever was there. Every caller passes a
    /// freshly zeroed slice; this is what says so.
    #[test]
    fn the_fused_delta_step_accumulates_into_out() {
        let head_dim = 4;
        let mut state = vec![0.5f32; head_dim * head_dim];
        let q = vec![1.0f32; head_dim];
        let k = vec![0.0f32; head_dim];
        let v = vec![0.0f32; head_dim];
        let (mut sk, mut d) = (vec![0f32; head_dim], vec![0f32; head_dim]);

        let mut clean = vec![0f32; head_dim];
        delta_head_step(
            &mut state.clone(),
            &q,
            &k,
            &v,
            0.0,
            1.0,
            &mut clean,
            &mut sk,
            &mut d,
        );
        let mut dirty = vec![100f32; head_dim];
        delta_head_step(
            &mut state, &q, &k, &v, 0.0, 1.0, &mut dirty, &mut sk, &mut d,
        );
        for (c, dd) in clean.iter().zip(&dirty) {
            assert_eq!(dd - c, 100.0);
        }
    }

    #[test]
    fn packed_beta_alpha_deinterleaves_per_group() {
        // 2 K/V groups, 4 value heads => group = 2.
        // Row: [b0 b1 a0 a1 | b2 b3 a2 a3]
        let mixed = vec![0.0, 1.0, 10.0, 11.0, 2.0, 3.0, 12.0, 13.0];
        let (beta, alpha) = split_beta_alpha(&mixed, 1, 2, 4);
        assert_eq!(beta, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(alpha, vec![10.0, 11.0, 12.0, 13.0]);
    }

    /// Two tokens, so the per-token stride is exercised rather than
    /// assumed — an off-by-one there reads token 0's alpha as token 1's
    /// beta.
    #[test]
    fn packed_beta_alpha_strides_per_token() {
        let mixed = vec![0.0, 5.0, 1.0, 6.0];
        let (beta, alpha) = split_beta_alpha(&mixed, 2, 1, 1);
        assert_eq!(beta, vec![0.0, 1.0]);
        assert_eq!(alpha, vec![5.0, 6.0]);
    }

    /// A pass that takes the host route after fused device decode steps
    /// reads every earlier row on the host. The fused step writes its K/V
    /// rows to the device alone, so the host route has to bring them home
    /// before it appends behind them — past the indexer's threshold a
    /// decode step carries a selection and takes exactly this route. Device
    /// steps, then a gathered two-token pass, against the same sequence on
    /// the host throughout.
    #[test]
    fn a_host_pass_after_device_steps_reads_the_device_rows() {
        use crate::engine::backend::vulkan::{NO_GPU_SKIP, gpu_test_lock, shared_test_backend};
        use crate::engine::loader::QuantMatrix;
        let _gpu_lock = gpu_test_lock();
        let Some(vulkan) = shared_test_backend() else {
            eprintln!("{NO_GPU_SKIP}");
            return;
        };
        let (n_head, n_head_kv, head_dim) = (8usize, 2usize, 128usize);
        let n_embd = 1024usize;
        let attn_width = n_head * head_dim;
        let kv_dim = n_head_kv * head_dim;
        let dims = Dims {
            n_embd,
            rope_dim: 64,
            ..test_dims(n_head, n_head_kv, head_dim)
        };
        let value = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| ((i * 7 + seed * 13) as f32 * 0.31).sin() * 0.05)
                .collect()
        };
        let matrix = |seed, in_dim: usize, out_dim: usize| {
            QuantMatrix::from_f32_rows(value(seed, in_dim * out_dim), in_dim, out_dim)
        };
        // The device caches uploads by address: the weights live as long
        // as the shared backend.
        let layer: &'static FullAttn = Box::leak(Box::new(FullAttn {
            wq: matrix(1, n_embd, attn_width),
            wgate: matrix(2, n_embd, attn_width),
            attn_q_norm: value(3, head_dim).iter().map(|w| w + 1.0).collect(),
            wk: matrix(4, n_embd, kv_dim),
            attn_k_norm: value(5, head_dim).iter().map(|w| w + 1.0).collect(),
            wv: matrix(6, n_embd, kv_dim),
            wo: matrix(7, attn_width, n_embd),
            qkv_in: None,
            o_in: None,
            cache_index: 0,
        }));
        let prompt = 3usize;
        let steps = 2usize;
        let start = prompt + steps;
        let selection: Vec<Vec<usize>> = (0..2)
            .map(|t| {
                (0..=start + t)
                    .filter(|p| p % 3 != 1 || *p == start + t)
                    .collect()
            })
            .collect();
        let run = |backend: &dyn Backend| {
            let mut cache = KvCache::new(1, 32, kv_dim);
            layer.forward(
                backend,
                &dims,
                &mut cache,
                &value(10, prompt * n_embd),
                prompt,
                0,
                None,
                0,
            );
            for s in 0..steps {
                layer.forward(
                    backend,
                    &dims,
                    &mut cache,
                    &value(11 + s, n_embd),
                    1,
                    prompt + s,
                    None,
                    0,
                );
            }
            let device_only = cache.layers[0].has_device_only_rows();
            let out = layer.forward(
                backend,
                &dims,
                &mut cache,
                &value(20, 2 * n_embd),
                2,
                start,
                Some(&selection),
                0,
            );
            (out, cache, device_only)
        };
        let (expected, reference, _) = run(&CpuBackend);
        let (got, cache, device_only) = run(vulkan);
        assert!(
            device_only,
            "the device steps left their rows on the device alone"
        );
        assert_eq!(cache.layers[0].len, start + 2);
        for p in 0..start + 2 {
            for h in 0..n_head_kv {
                let (a, b) = (
                    reference.layers[0].key_at(p, h, head_dim),
                    cache.layers[0].key_at(p, h, head_dim),
                );
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs()));
                for (x, y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 1e-3 * scale.max(1e-6),
                        "key row {p} head {h}: host={x} device={y}"
                    );
                }
            }
        }
        let scale = expected.iter().fold(0f32, |m, v| m.max(v.abs()));
        for (i, (a, b)) in expected.iter().zip(&got).enumerate() {
            assert!(
                (a - b).abs() <= 1e-2 * scale,
                "output {i}: host={a} device={b} (row scale {scale})"
            );
        }
    }
}
