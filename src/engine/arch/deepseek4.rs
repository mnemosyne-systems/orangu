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

//! DeepSeek-V4 (`general.architecture = "deepseek4"`), e.g.
//! `unsloth/DeepSeek-V4-Flash-0731-GGUF`.
//!
//! Four things make this architecture different from every other one in
//! this engine, and all four are load-bearing rather than variations on a
//! theme:
//!
//! - **Hyper-connections.** The residual stream is not one vector per token
//!   but `hyper_connection.count` (4) parallel streams. Each half-layer
//!   (attention, FFN) mixes the streams down to one vector on the way in
//!   (`hc_pre`) and back out to four on the way out (`hc_post`), with the
//!   mixing weights *predicted per token* from the streams themselves — the
//!   out-mix is a doubly-stochastic matrix produced by a Sinkhorn
//!   normalization. See [`Deepseek4Model::hc_pre`]/[`Deepseek4Model::hc_post`].
//! - **One shared key/value vector per token.** `attention.head_count_kv`
//!   is 1 and the value *is* the key (there is no separate `wv`): all 64
//!   query heads attend over the same `attention.key_length`-wide vector,
//!   whose trailing `rope.dimension_count` dimensions carry RoPE. The
//!   attention output is de-RoPEd again (the inverse rotation at the
//!   query's own position) before the grouped output projection, because
//!   the values it averaged were rotated.
//! - **Compressed attention.** `attention.compress_ratios` gives each layer
//!   a ratio: `0` is plain sliding-window attention over the last
//!   `attention.sliding_window` tokens; `128` (HCA) adds one compressed key
//!   per completed 128-token block; `4` (CSA) adds one compressed key per
//!   completed *overlapping* 8-token window, of which only the
//!   `attention.indexer.top_k` highest-scoring are attended — the "lightning
//!   indexer" is a second, narrower compressed cache scored per token to
//!   make that choice. Every layer still sees the raw sliding window; the
//!   compressed keys are what give it the rest of the context.
//! - **Hash-routed experts.** The first `hash_layer_count` layers do not
//!   score their experts at all: the token id indexes a fixed
//!   `ffn_gate_tid2eid` table for the expert *selection*, and only the
//!   weights come from the router.
//!
//! Transcribed from upstream `llama.cpp`'s `src/models/deepseek4.cpp`,
//! `llm_graph_context::build_moe_ffn`, and the DSV4 cache's block planner
//! in `src/llama-kv-cache-dsv4.cpp` (`dsv4_build_comp_plan`, which is what
//! fixes *which* block covers which tokens and when it becomes visible).
//!
//! What is **not** carried over from upstream is its Hadamard rotation of
//! the keys (`llama_mul_mat_hadamard`). That matrix is orthonormal and its
//! own inverse (`ggml_gen_hadamard`: "note: res^2 == I"), and upstream
//! applies it to the query and the key alike, so it leaves every dot
//! product — and therefore every attention weight and the indexer's scores
//! — unchanged. It exists there so a *quantized* K cache stores a rotated
//! basis; this engine's cache is `f32`, so rotating and unrotating would be
//! arithmetic with no effect. Upstream's multi-token-prediction (`nextn`)
//! blocks are also skipped: these checkpoints carry none.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::Arc;

use super::hyper::{HyperConnection, HyperScratch, HyperShape};
use super::indexer::pool_block;
use super::{
    ExpertGating, ExpertRouting, ModelForward, Seqs, SwigluLimit, attend, rms_norm_rows,
    top_k_indices,
};
use crate::engine::backend::Backend;
use crate::engine::kv_cache::KvCache;
use crate::engine::loader::{ExpertQuantMatrix, LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::moe_stats;
use crate::engine::tensor::{self, RopeLayout, RopeParams};

/// `attention.compress_ratios` value for a compressed-sparse-attention
/// layer: 4-token blocks, compressed from an overlapping 8-token window,
/// attended through the lightning indexer's top-k selection. Upstream's
/// `DSV4_CSA_RATIO`.
const CSA_RATIO: usize = 4;
/// `attention.compress_ratios` value for a hierarchical-compressed-
/// attention layer: non-overlapping 128-token blocks, all of them attended.
/// Upstream's `DSV4_HCA_RATIO`.
const HCA_RATIO: usize = 128;

/// One block compressor: the projections that turn each token into a
/// (value, score) pair, and the norm applied to the block they are pooled
/// into. Shared shape between the attention compressor (`attn_compressor_*`)
/// and the lightning indexer's own (`indexer_compressor_*`) — they differ
/// only in width.
struct Compressor {
    wkv: QuantMatrix,
    wgate: QuantMatrix,
    /// `[ratio, width]` — an absolute positional encoding added to the
    /// score, selected by the token's offset *within* its block
    /// (`pos % ratio`).
    ape: Vec<f32>,
    /// RMSNorm weight applied to the pooled block, `[out_width]`.
    norm: Vec<f32>,
    /// Width of one token's compressor row. `2 * out_width` for the
    /// overlapping (ratio-4) compressors, whose first half is used when a
    /// token falls in a block's *previous* window and whose second half is
    /// used when it falls in the current one; `out_width` for the
    /// non-overlapping ratio-128 compressor.
    width: usize,
    /// Width of the compressed key this produces.
    out_width: usize,
}

impl Compressor {
    /// Whether one block pools an overlapping `2 * ratio` window (the
    /// ratio-4 compressors) rather than exactly `ratio` tokens.
    fn overlap(&self) -> bool {
        self.width == 2 * self.out_width
    }
}

/// The lightning indexer of a compressed-sparse-attention layer: a
/// per-token query/weight pair scored against its own compressed cache to
/// choose which of the layer's compressed blocks are worth attending.
struct Indexer {
    /// `[n_embd, indexer.head_count]` — the per-head score weights.
    proj: QuantMatrix,
    /// `[q_lora_rank, indexer.head_count * indexer.key_length]`.
    q_b: QuantMatrix,
    comp: Compressor,
}

/// One layer's mixture-of-experts FFN: routed experts plus one always-on
/// shared expert, both SwiGLU with the clamp `swiglu_clamp_exp` /
/// `swiglu_clamp_shexp` ask for. Shared with `engine::arch::deepseek41`,
/// whose FFN is this one without the hash-routed layers.
pub(super) struct Moe {
    pub(super) norm: Vec<f32>,
    pub(super) gate_inp: QuantMatrix,
    /// `exp_probs_b.bias` — added to the probabilities for *selection*
    /// only. `None` on a hash-routed layer, which does not select by score.
    pub(super) exp_probs_b: Option<Vec<f32>>,
    /// `ffn_gate_tid2eid.weight`, `[n_vocab, n_expert_used]` — the fixed
    /// per-token-id expert selection of a hash-routed layer.
    pub(super) tid2eid: Option<Vec<i32>>,
    pub(super) gate_exps: ExpertQuantMatrix,
    pub(super) down_exps: ExpertQuantMatrix,
    pub(super) up_exps: ExpertQuantMatrix,
    pub(super) gate_shexp: QuantMatrix,
    pub(super) down_shexp: QuantMatrix,
    pub(super) up_shexp: QuantMatrix,
    pub(super) clamp_exp: f32,
    pub(super) clamp_shexp: f32,
}

/// Where one layer's slices of the positional KV cache live. Every entry is
/// an index into `KvCache::layers`; the compressed ones are absent on a
/// layer whose compression ratio is 0.
struct CacheSlots {
    /// Per token: the shared key/value vector (`k` and `v` both, since this
    /// architecture's value *is* its key).
    raw: usize,
    /// Per token: the attention compressor's value (`k`) and score (`v`).
    comp_state: Option<usize>,
    /// Per completed block (stride `ratio`): the compressed key.
    comp_blocks: Option<usize>,
    /// Per token: the indexer compressor's value (`k`) and score (`v`).
    lid_state: Option<usize>,
    /// Per completed block (stride [`CSA_RATIO`]): the indexer's key.
    lid_blocks: Option<usize>,
}

struct Deepseek4Layer {
    attn_norm: Vec<f32>,
    attn_sinks: Vec<f32>,
    wq_a: QuantMatrix,
    attn_q_a_norm: Vec<f32>,
    wq_b: QuantMatrix,
    wkv: QuantMatrix,
    attn_kv_norm: Vec<f32>,
    wo_a: QuantMatrix,
    wo_b: QuantMatrix,
    hc_attn: HyperConnection,
    hc_ffn: HyperConnection,
    /// This layer's `attention.compress_ratios` entry: 0, [`CSA_RATIO`], or
    /// [`HCA_RATIO`].
    ratio: usize,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    /// RoPE for this layer's own query and key: the compressed-rope
    /// parameters on a compressed layer, plain unscaled RoPE on a ratio-0
    /// one (upstream's `use_compress_rope` switch).
    rope: RopeParams,
    slots: CacheSlots,
    ffn: Moe,
}

pub struct Deepseek4Model {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    /// The final collapse of the four residual streams to one vector.
    hc_head: HyperConnection,
    /// The shared hyper-connection machinery every layer runs — see
    /// `engine::arch::hyper`.
    hyper: HyperShape,
    routing: ExpertRouting,
    q_lora_rank: usize,
    o_group_count: usize,
    o_lora_rank: usize,
    indexer_n_head: usize,
    indexer_head_size: usize,
    indexer_top_k: usize,
    /// `attention.sliding_window` — how many raw (uncompressed) positions
    /// any layer attends, compressed blocks aside.
    n_swa: usize,
    /// RoPE for the compressed keys and the indexer query, which use
    /// `attention.compress_rope_freq_base` regardless of the layer.
    compress_rope: RopeParams,
    /// `(kv_dim, stride)` per `KvCache::layers` slot, in slot order.
    kv_dims: Vec<(usize, usize)>,
    layers: Vec<Deepseek4Layer>,
}

/// The `n_expert_used` expert ids a hash-routed layer assigns to `token`.
fn selected_experts_for_token(route: &[i32], token: u32, n_expert_used: usize) -> &[i32] {
    let start = token as usize * n_expert_used;
    &route[start..start + n_expert_used]
}

/// The raw (uncompressed) positions a query at `pos` attends: the last
/// `n_swa` of them, self included. Upstream's standard sliding-window mask
/// (`llama_hparams::is_masked_swa`) hides a key exactly when
/// `query_pos - key_pos >= n_swa`.
pub(super) fn raw_window(pos: usize, n_swa: usize) -> std::ops::RangeInclusive<usize> {
    (pos + 1).saturating_sub(n_swa)..=pos
}

/// How many compressed blocks of `ratio` tokens each a query at `pos` can
/// see: every block that is *complete* at or before it. Upstream's
/// `n_visible = (pos + 1)/ratio` — note this includes the block the query
/// itself completes, which is why the compressor state is updated before
/// the softmax reads the cache.
pub(super) fn visible_blocks(pos: usize, ratio: usize) -> usize {
    (pos + 1) / ratio
}

/// Upstream's `dsv4_rope_attn_factor`: the magnitude scale DSV4 passes to
/// `ggml_rope_ext`, chosen to cancel exactly the `1 + 0.1*ln(1/freq_scale)`
/// correction ggml's YaRN path applies on top of it — so DSV4 gets YaRN's
/// frequency ramp with no magnitude scaling at all.
pub(super) fn rope_attn_factor(freq_scale: f32, ext_factor: f32) -> f32 {
    if ext_factor == 0.0 {
        return 1.0;
    }
    1.0 / (1.0 + 0.1 * (1.0 / freq_scale).ln())
}

/// The buffers every layer of a forward pass reuses, so that the
/// hyper-connection machinery allocates once per pass rather than four
/// times per layer.
///
/// `residual` and `flat` are both the full four-stream state
/// (`n_tokens * hc * n_embd`), which is what makes them worth hoisting:
/// on a wide prefill each is several times the hidden state itself.
#[derive(Default)]
struct LayerScratch {
    /// Everything the hyper-connection pair reuses — see
    /// `engine::arch::hyper::HyperScratch`.
    hc: HyperScratch,
    /// The attention half's always-run projections — see
    /// `Backend::matmul_into`. The optional compressor and sparse-indexer
    /// projections are **not** here: they are produced inside `Option::map`
    /// closures that hand back owned tuples, and restructuring those to
    /// write into a scratch is the one change in this file that a unit test
    /// would not catch, on an architecture with no local reference model.
    attn: AttnScratch,
}

/// [`LayerScratch`]'s attention half.
#[derive(Default)]
struct AttnScratch {
    /// The query LoRA intermediate, shared with the indexer's query.
    qr: Vec<f32>,
    q: Vec<f32>,
    kv: Vec<f32>,
    /// One output group's low-rank projection.
    projected: Vec<f32>,
    out: Vec<f32>,
}

impl Deepseek4Model {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let n_layer = loaded.config.n_layer;
        let head_dim = loaded.config.head_dim;
        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        let output_weight = loaded
            .matrix("output.weight")
            .context("loading output.weight")?;
        let hyper = HyperShape::from_gguf(loaded)?;
        let hash_layer_count = loaded.metadata_u64("hash_layer_count").unwrap_or(0) as usize;
        let n_expert_used = loaded
            .metadata_u64("expert_used_count")
            .context("missing expert_used_count")? as usize;
        let q_lora_rank = loaded
            .metadata_u64("attention.q_lora_rank")
            .context("missing attention.q_lora_rank")? as usize;
        let o_group_count = loaded
            .metadata_u64("attention.output_group_count")
            .context("missing attention.output_group_count")? as usize;
        let o_lora_rank = loaded
            .metadata_u64("attention.output_lora_rank")
            .context("missing attention.output_lora_rank")? as usize;
        anyhow::ensure!(
            o_group_count > 0 && loaded.config.n_head.is_multiple_of(o_group_count),
            "attention.head_count ({}) must be a multiple of attention.output_group_count ({o_group_count})",
            loaded.config.n_head
        );
        let indexer_n_head = loaded
            .metadata_u64("attention.indexer.head_count")
            .context("missing attention.indexer.head_count")? as usize;
        let indexer_head_size = loaded
            .metadata_u64("attention.indexer.key_length")
            .context("missing attention.indexer.key_length")?
            as usize;
        let indexer_top_k = loaded
            .metadata_u64("attention.indexer.top_k")
            .context("missing attention.indexer.top_k")? as usize;
        let n_swa = loaded
            .metadata_u64("attention.sliding_window")
            .context("missing attention.sliding_window")? as usize;
        anyhow::ensure!(n_swa > 0, "attention.sliding_window must be at least 1");
        let compress_rope_base = loaded
            .metadata_f32("attention.compress_rope_freq_base")
            .unwrap_or(160000.0);
        let compress_ratios = loaded
            .metadata_array_f32("attention.compress_ratios")
            .unwrap_or_default();
        anyhow::ensure!(
            compress_ratios.len() >= n_layer,
            "attention.compress_ratios has {} entries, fewer than the {n_layer} layers",
            compress_ratios.len()
        );
        let gating_func = loaded
            .metadata_u64("expert_gating_func")
            .context("missing expert_gating_func")?;
        let expert_weights_scale = loaded.metadata_f32("expert_weights_scale").unwrap_or(1.0);
        let expert_weights_norm = loaded
            .metadata_u64("expert_weights_norm")
            .is_some_and(|v| v != 0);
        let swiglu_clamp_exp = loaded
            .metadata_array_f32("swiglu_clamp_exp")
            .unwrap_or_default();
        let swiglu_clamp_shexp = loaded
            .metadata_array_f32("swiglu_clamp_shexp")
            .unwrap_or_else(|| swiglu_clamp_exp.clone());

        // YaRN, when the file asks for it, applies to this model's own RoPE
        // and to the compressed keys alike; only the frequency base differs
        // between them (upstream's `use_compress_rope` picks the whole set,
        // and every compressed layer is on the compressed side of it).
        let is_yarn = loaded.metadata_string("rope.scaling.type").as_deref() == Some("yarn");
        let freq_scale = loaded
            .metadata_f32("rope.scaling.factor")
            .map_or(1.0, |f| 1.0 / f);
        let ext_factor = if is_yarn { 1.0 } else { 0.0 };
        let beta_fast = loaded
            .metadata_f32("rope.scaling.yarn_beta_fast")
            .unwrap_or(32.0);
        let beta_slow = loaded
            .metadata_f32("rope.scaling.yarn_beta_slow")
            .unwrap_or(1.0);
        let n_ctx_orig = loaded
            .metadata_u64("rope.scaling.original_context_length")
            .unwrap_or(loaded.config.n_ctx_train as u64) as usize;
        let scaled_rope = |freq_base: f32| RopeParams {
            rope_dim: loaded.config.rope_dim,
            freq_base,
            freq_scale,
            ext_factor,
            beta_fast,
            beta_slow,
            attn_factor: rope_attn_factor(freq_scale, ext_factor),
            n_ctx_orig,
            layout: RopeLayout::Norm,
        };
        // A ratio-0 layer ropes with the plain base and no scaling at all —
        // not merely a different base (upstream zeroes `freq_scale`,
        // `ext_factor`, both betas and `n_ctx_orig` together for it).
        let plain_rope = RopeParams {
            rope_dim: loaded.config.rope_dim,
            freq_base: loaded.config.rope_freq_base,
            freq_scale: 1.0,
            ext_factor: 0.0,
            beta_fast: 0.0,
            beta_slow: 0.0,
            attn_factor: 1.0,
            n_ctx_orig: 0,
            layout: RopeLayout::Norm,
        };
        let compress_rope = scaled_rope(compress_rope_base);

        let hc_head = HyperConnection::load(loaded, "output_hc")?;

        let mut kv_dims: Vec<(usize, usize)> = Vec::new();
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let get = |suffix: &str| -> Result<Vec<f32>> {
                let name = format!("blk.{i}.{suffix}");
                Ok(loaded
                    .tensor(&name)
                    .with_context(|| format!("loading {name}"))?
                    .0)
            };
            let get_matrix = |suffix: &str| -> Result<QuantMatrix> {
                let name = format!("blk.{i}.{suffix}");
                loaded
                    .matrix(&name)
                    .with_context(|| format!("loading {name}"))
            };
            let get_expert_matrix = |suffix: &str| -> Result<ExpertQuantMatrix> {
                let name = format!("blk.{i}.{suffix}");
                loaded
                    .expert_matrix(&name)
                    .with_context(|| format!("loading {name}"))
            };
            let compressor = |prefix: &str, out_width: usize| -> Result<Compressor> {
                let wkv = get_matrix(&format!("{prefix}_kv.weight"))?;
                Ok(Compressor {
                    width: wkv.out_dim,
                    out_width,
                    wkv,
                    wgate: get_matrix(&format!("{prefix}_gate.weight"))?,
                    ape: get(&format!("{prefix}_ape.weight"))?,
                    norm: get(&format!("{prefix}_norm.weight"))?,
                })
            };

            let ratio = compress_ratios[i] as usize;
            anyhow::ensure!(
                ratio == 0 || ratio == CSA_RATIO || ratio == HCA_RATIO,
                "layer {i} has compression ratio {ratio}; only 0, {CSA_RATIO} and {HCA_RATIO} are defined"
            );
            let compression = if ratio == 0 {
                None
            } else {
                Some(compressor("attn_compressor", head_dim)?)
            };
            let indexer = if ratio == CSA_RATIO {
                Some(Indexer {
                    proj: get_matrix("indexer.proj.weight")?,
                    q_b: get_matrix("indexer.attn_q_b.weight")?,
                    comp: compressor("indexer_compressor", indexer_head_size)?,
                })
            } else {
                None
            };

            // Slot order is fixed here and never derived again: a cache is
            // built from `kv_dims` alone, so the two must be appended in
            // lockstep.
            let mut push_slot = |dim: usize, stride: usize| {
                kv_dims.push((dim, stride));
                kv_dims.len() - 1
            };
            let slots = CacheSlots {
                raw: push_slot(head_dim, 1),
                comp_state: compression.as_ref().map(|c| push_slot(c.width, 1)),
                comp_blocks: compression.as_ref().map(|c| push_slot(c.out_width, ratio)),
                lid_state: indexer.as_ref().map(|ix| push_slot(ix.comp.width, 1)),
                lid_blocks: indexer
                    .as_ref()
                    .map(|ix| push_slot(ix.comp.out_width, CSA_RATIO)),
            };

            let hashed = i < hash_layer_count;
            layers.push(Deepseek4Layer {
                attn_norm: get("attn_norm.weight")?,
                attn_sinks: get("attn_sinks.weight")?,
                wq_a: get_matrix("attn_q_a.weight")?,
                attn_q_a_norm: get("attn_q_a_norm.weight")?,
                wq_b: get_matrix("attn_q_b.weight")?,
                wkv: get_matrix("attn_kv.weight")?,
                attn_kv_norm: get("attn_kv_a_norm.weight")?,
                wo_a: get_matrix("attn_output_a.weight")?,
                wo_b: get_matrix("attn_output_b.weight")?,
                hc_attn: HyperConnection::load(loaded, &format!("blk.{i}.hc_attn"))?,
                hc_ffn: HyperConnection::load(loaded, &format!("blk.{i}.hc_ffn"))?,
                ratio,
                compressor: compression,
                indexer,
                rope: if ratio == 0 {
                    plain_rope
                } else {
                    compress_rope
                },
                slots,
                ffn: Moe {
                    norm: get("ffn_norm.weight")?,
                    gate_inp: get_matrix("ffn_gate_inp.weight")?,
                    exp_probs_b: if hashed {
                        None
                    } else {
                        Some(get("exp_probs_b.bias")?)
                    },
                    tid2eid: if hashed {
                        Some(
                            loaded
                                .tensor_i32(&format!("blk.{i}.ffn_gate_tid2eid.weight"))
                                .with_context(|| {
                                    format!("loading blk.{i}.ffn_gate_tid2eid.weight")
                                })?
                                .0,
                        )
                    } else {
                        None
                    },
                    gate_exps: get_expert_matrix("ffn_gate_exps.weight")?,
                    down_exps: get_expert_matrix("ffn_down_exps.weight")?,
                    up_exps: get_expert_matrix("ffn_up_exps.weight")?,
                    gate_shexp: get_matrix("ffn_gate_shexp.weight")?,
                    down_shexp: get_matrix("ffn_down_shexp.weight")?,
                    up_shexp: get_matrix("ffn_up_shexp.weight")?,
                    clamp_exp: swiglu_clamp_exp.get(i).copied().unwrap_or(0.0),
                    clamp_shexp: swiglu_clamp_shexp.get(i).copied().unwrap_or(0.0),
                },
            });
            anyhow::ensure!(
                layers[i].wq_b.out_dim == loaded.config.n_head * head_dim,
                "layer {i}'s attn_q_b projects to {} outputs, not head_count * key_length ({})",
                layers[i].wq_b.out_dim,
                loaded.config.n_head * head_dim
            );
        }

        // The streaming region the grouped expert GEMM will need, ahead of
        // the weights — see `super::reserve_expert_region`.
        super::reserve_expert_region(
            backend.as_ref(),
            layers.iter().flat_map(|layer| {
                [
                    (layer.ffn.gate_exps.stack_matrix().raw_bytes().len()
                        + layer.ffn.up_exps.stack_matrix().raw_bytes().len())
                        as u64,
                    layer.ffn.down_exps.stack_matrix().raw_bytes().len() as u64,
                ]
            }),
        );
        Ok(Self {
            config: loaded.config.clone(),
            backend,
            tok_embeddings,
            output_norm,
            output_weight,
            hc_head,
            hyper,
            routing: ExpertRouting {
                n_expert_used,
                gating: ExpertGating::from_gguf(gating_func)?,
                weights_norm: expert_weights_norm,
                weights_scale: expert_weights_scale,
                groups: super::ExpertGroups::from_gguf(
                    loaded,
                    loaded.metadata_u64("expert_count").unwrap_or(0) as usize,
                )?,
            },
            q_lora_rank,
            o_group_count,
            o_lora_rank,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            n_swa,
            compress_rope,
            kv_dims,
            layers,
        })
    }

    /// Runs `tokens` through every layer, returning each token's final
    /// hidden state (`[n_tokens, n_embd]`, collapsed out of the four
    /// residual streams and normed — what the output projection consumes).
    /// Every layer over `tokens`, to the final norm: one sequence's run, or
    /// one token for each of a batch's rows, every projection and expert read
    /// once for all of them and each row's keys its own.
    fn run_layers(&self, seqs: &mut Seqs<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        let x = self.trunk(seqs, tokens)?;
        let decode = crate::engine::backend::DecodeKernels::for_batch(
            self.backend.as_ref(),
            seqs.is_batch(),
        );
        Ok(self.collapse(&decode, &x, tokens.len()))
    }

    /// The stream bundle leaving the last layer, `[n_tokens, hc * n_embd]`.
    fn trunk(&self, seqs: &mut Seqs<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut x = self
            .hyper
            .seed(&self.token_embeddings(tokens)?, tokens.len());
        self.run_range(seqs, &mut x, tokens, 0..self.layers.len())?;
        Ok(x)
    }

    /// `[n_tokens, n_embd]`.
    fn token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_embd = self.config.n_embd;
        let mut embeddings = vec![0f32; tokens.len() * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            embeddings[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
        }
        Ok(embeddings)
    }

    fn run_range(
        &self,
        seqs: &mut Seqs<'_, '_>,
        x: &mut [f32],
        tokens: &[u32],
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        // Grown once and reused by every layer rather than allocated per
        // half-layer. `flat` is the big one: `hc` times the hidden state.
        let mut scratch = LayerScratch::default();
        let decode = crate::engine::backend::DecodeKernels::for_batch(
            self.backend.as_ref(),
            seqs.is_batch(),
        );
        let backend: &dyn Backend = &decode;
        let end = layers.end.min(self.layers.len());
        for layer in &self.layers[layers.start.min(end)..end] {
            self.forward_layer(backend, layer, seqs, x, tokens, &mut scratch)?;
        }
        Ok(())
    }

    /// The head mixer's collapse of the streams, then the final norm:
    /// `[n_tokens, n_embd]`.
    fn collapse(&self, backend: &dyn Backend, x: &[f32], n_tokens: usize) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let (mut out, mut flat, mut mixes) = (Vec::new(), Vec::new(), Vec::new());
        self.hyper.collapse_into(
            backend,
            &mut out,
            &self.hc_head,
            x,
            n_tokens,
            None,
            &mut flat,
            &mut mixes,
        );
        tensor::rmsnorm_inplace(
            &mut out,
            &self.output_norm,
            n_tokens,
            n_embd,
            self.config.rms_eps,
        );
        out
    }

    fn forward_layer(
        &self,
        backend: &dyn Backend,
        layer: &Deepseek4Layer,
        seqs: &mut Seqs<'_, '_>,
        x: &mut [f32],
        tokens: &[u32],
        scratch: &mut LayerScratch,
    ) -> Result<()> {
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let eps = self.config.rms_eps;

        let LayerScratch {
            hc:
                HyperScratch {
                    residual,
                    post,
                    comb,
                    flat,
                    mixes: mixes_buf,
                    collapsed_attn,
                    collapsed_ffn,
                },
            attn: attn_scratch,
        } = scratch;

        // A genuine copy, unlike the norm inputs: the out-mix writes `x`
        // while still reading the streams as they were before this
        // half-layer. Only the *allocation* is hoisted here, not the copy.
        residual.clear();
        residual.extend_from_slice(x);
        self.hyper.collapse_into(
            backend,
            collapsed_attn,
            &layer.hc_attn,
            x,
            n_tokens,
            Some((post, comb)),
            flat,
            mixes_buf,
        );
        let cur = collapsed_attn;
        tensor::rmsnorm_inplace(cur, &layer.attn_norm, n_tokens, n_embd, eps);
        let attn = self.attention(backend, layer, seqs, attn_scratch, cur, n_tokens)?;
        self.hyper.expand(x, &attn, residual, post, comb, n_tokens);

        residual.clear();
        residual.extend_from_slice(x);
        self.hyper.collapse_into(
            backend,
            collapsed_ffn,
            &layer.hc_ffn,
            x,
            n_tokens,
            Some((post, comb)),
            flat,
            mixes_buf,
        );
        let cur = collapsed_ffn;
        tensor::rmsnorm_inplace(cur, &layer.ffn.norm, n_tokens, n_embd, eps);
        let ffn = moe_ffn(backend, &self.routing, n_embd, &layer.ffn, cur, tokens);
        self.hyper.expand(x, &ffn, residual, post, comb, n_tokens);
        Ok(())
    }

    /// One layer's attention: the shared-key MLA-style projection, this
    /// layer's compressed-block bookkeeping, the masked softmax over
    /// [sliding window + compressed blocks], and the grouped output
    /// projection.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        backend: &dyn Backend,
        layer: &Deepseek4Layer,
        seqs: &mut Seqs<'_, '_>,
        scratch: &mut AttnScratch,
        cur: &[f32],
        n_tokens: usize,
    ) -> Result<Vec<f32>> {
        let n_embd = self.config.n_embd;
        let eps = self.config.rms_eps;
        let head_dim = self.config.head_dim;
        let n_head = self.config.n_head;
        let rope_dim = self.config.rope_dim;
        let nope = head_dim - rope_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Every projection here is token-independent, so all of them run
        // once for the whole chunk — the per-token loop below is only the
        // parts that depend on position (RoPE, the cache, the softmax).
        let AttnScratch {
            qr,
            q,
            kv,
            projected,
            out: out_buf,
        } = scratch;
        backend.matmul_into(qr, cur, n_tokens, &layer.wq_a);
        tensor::rmsnorm_inplace(qr, &layer.attn_q_a_norm, n_tokens, self.q_lora_rank, eps);
        let qr = &*qr;
        backend.matmul_into(q, qr, n_tokens, &layer.wq_b);
        rms_norm_rows(q, head_dim, eps);
        backend.matmul_into(kv, cur, n_tokens, &layer.wkv);
        tensor::rmsnorm_inplace(kv, &layer.attn_kv_norm, n_tokens, head_dim, eps);

        for t in 0..n_tokens {
            let pos = seqs.pos(t);
            let q_t = &mut q[t * n_head * head_dim..(t + 1) * n_head * head_dim];
            for h in 0..n_head {
                tensor::rope_apply_params_inplace(
                    &mut q_t[h * head_dim + nope..(h + 1) * head_dim],
                    1,
                    rope_dim,
                    pos,
                    None,
                    &layer.rope,
                );
            }
            tensor::rope_apply_params_inplace(
                &mut kv[t * head_dim + nope..(t + 1) * head_dim],
                1,
                rope_dim,
                pos,
                None,
                &layer.rope,
            );
        }

        let comp = layer.compressor.as_ref().map(|c| {
            let values = backend.matmul(cur, n_tokens, &c.wkv);
            let mut scores = backend.matmul(cur, n_tokens, &c.wgate);
            for t in 0..n_tokens {
                let ape_row = seqs.pos(t) % layer.ratio;
                tensor::add_inplace(
                    &mut scores[t * c.width..(t + 1) * c.width],
                    &c.ape[ape_row * c.width..(ape_row + 1) * c.width],
                );
            }
            (values, scores)
        });
        let lid = layer.indexer.as_ref().map(|ix| {
            let values = backend.matmul(cur, n_tokens, &ix.comp.wkv);
            let mut scores = backend.matmul(cur, n_tokens, &ix.comp.wgate);
            for t in 0..n_tokens {
                let ape_row = seqs.pos(t) % CSA_RATIO;
                tensor::add_inplace(
                    &mut scores[t * ix.comp.width..(t + 1) * ix.comp.width],
                    &ix.comp.ape[ape_row * ix.comp.width..(ape_row + 1) * ix.comp.width],
                );
            }
            // The indexer's query shares the attention query's LoRA
            // intermediate, and ropes with the compressed-key parameters
            // whatever the layer's own are.
            let mut iq = backend.matmul(qr, n_tokens, &ix.q_b);
            let inope = self.indexer_head_size - rope_dim;
            for t in 0..n_tokens {
                let pos = seqs.pos(t);
                let row = &mut iq[t * self.indexer_n_head * self.indexer_head_size
                    ..(t + 1) * self.indexer_n_head * self.indexer_head_size];
                for h in 0..self.indexer_n_head {
                    let head = &mut row
                        [h * self.indexer_head_size + inope..(h + 1) * self.indexer_head_size];
                    tensor::rope_apply_params_inplace(
                        head,
                        1,
                        rope_dim,
                        pos,
                        None,
                        &self.compress_rope,
                    );
                }
            }
            let mut weights = backend.matmul(cur, n_tokens, &ix.proj);
            let iscale = 1.0 / ((self.indexer_head_size * self.indexer_n_head) as f32).sqrt();
            for w in weights.iter_mut() {
                *w *= iscale;
            }
            (values, scores, iq, weights)
        });

        let mut attn_out = vec![0f32; n_tokens * n_head * head_dim];
        for t in 0..n_tokens {
            let pos = seqs.pos(t);
            let cache = seqs.cache(t);

            cache.layers[layer.slots.raw].push(
                &kv[t * head_dim..(t + 1) * head_dim],
                &kv[t * head_dim..(t + 1) * head_dim],
            );

            // Compressor state first, then the block it may complete: the
            // block covering this token is visible *to* this token
            // (upstream's `n_visible = (pos + 1)/ratio`), so it has to be in
            // the cache before the softmax below reads it.
            if let (Some(c), Some((values, scores))) = (layer.compressor.as_ref(), comp.as_ref()) {
                let state = layer
                    .slots
                    .comp_state
                    .expect("compressor implies a state slot");
                cache.layers[state].push(
                    &values[t * c.width..(t + 1) * c.width],
                    &scores[t * c.width..(t + 1) * c.width],
                );
                if (pos + 1).is_multiple_of(layer.ratio) {
                    let block = self.compress_block(c, &cache.layers[state], pos, layer.ratio, eps);
                    cache.layers[layer.slots.comp_blocks.expect("compressor implies blocks")]
                        .push(&block, &block);
                }
            }
            if let (Some(ix), Some((values, scores, _, _))) = (layer.indexer.as_ref(), lid.as_ref())
            {
                let state = layer.slots.lid_state.expect("indexer implies a state slot");
                cache.layers[state].push(
                    &values[t * ix.comp.width..(t + 1) * ix.comp.width],
                    &scores[t * ix.comp.width..(t + 1) * ix.comp.width],
                );
                if (pos + 1).is_multiple_of(CSA_RATIO) {
                    let block =
                        self.compress_block(&ix.comp, &cache.layers[state], pos, CSA_RATIO, eps);
                    cache.layers[layer.slots.lid_blocks.expect("indexer implies blocks")]
                        .push(&block, &block);
                }
            }

            // The key set: the raw sliding window, plus this layer's
            // visible compressed blocks (all of them for HCA, the indexer's
            // top-k for CSA).
            let window = raw_window(pos, self.n_swa);
            let n_raw = window.end() + 1 - window.start();
            let blocks: Vec<usize> = match (layer.ratio, layer.slots.comp_blocks) {
                (0, _) | (_, None) => Vec::new(),
                (ratio, Some(_)) => {
                    let visible = visible_blocks(pos, ratio);
                    match (layer.indexer.as_ref(), lid.as_ref()) {
                        (Some(_), Some((_, _, iq, weights))) if visible > 0 => {
                            let lid_blocks = layer
                                .slots
                                .lid_blocks
                                .expect("indexer implies indexer blocks");
                            let scores = self.indexer_scores(
                                &cache.layers[lid_blocks],
                                &iq[t * self.indexer_n_head * self.indexer_head_size
                                    ..(t + 1) * self.indexer_n_head * self.indexer_head_size],
                                &weights[t * self.indexer_n_head..(t + 1) * self.indexer_n_head],
                                visible,
                            );
                            let mut chosen = top_k_indices(&scores, self.indexer_top_k);
                            chosen.sort_unstable();
                            chosen
                        }
                        _ => (0..visible).collect(),
                    }
                }
            };

            let mut keys = vec![0f32; (n_raw + blocks.len()) * head_dim];
            {
                let raw = &cache.layers[layer.slots.raw];
                for (i, p) in window.enumerate() {
                    keys[i * head_dim..(i + 1) * head_dim]
                        .copy_from_slice(raw.key_at(p, 0, head_dim));
                }
            }
            if let Some(slot) = layer.slots.comp_blocks {
                let comp_blocks = &cache.layers[slot];
                for (i, &b) in blocks.iter().enumerate() {
                    let at = (n_raw + i) * head_dim;
                    keys[at..at + head_dim].copy_from_slice(comp_blocks.key_at(b, 0, head_dim));
                }
            }

            let q_t = &q[t * n_head * head_dim..(t + 1) * n_head * head_dim];
            let heads: Vec<Vec<f32>> = (0..n_head)
                .into_par_iter()
                .map(|h| {
                    attend(
                        &q_t[h * head_dim..(h + 1) * head_dim],
                        &keys,
                        head_dim,
                        head_dim,
                        scale,
                        Some(layer.attn_sinks[h]),
                    )
                })
                .collect();
            let dst = &mut attn_out[t * n_head * head_dim..(t + 1) * n_head * head_dim];
            for (h, head) in heads.iter().enumerate() {
                dst[h * head_dim..(h + 1) * head_dim].copy_from_slice(head);
                // The values that were just averaged carry the *keys'*
                // rotations, so the output is de-RoPEd at the query's own
                // position before the output projection sees it
                // (`ggml_rope_ext_back`).
                tensor::rope_apply_params_inverse_inplace(
                    &mut dst[h * head_dim + nope..(h + 1) * head_dim],
                    1,
                    rope_dim,
                    pos,
                    None,
                    &layer.rope,
                );
            }
        }

        grouped_output_projection(
            backend,
            &attn_out,
            n_tokens,
            n_head * head_dim,
            self.o_group_count,
            self.o_lora_rank,
            &layer.wo_a,
            &layer.wo_b,
            projected,
            out_buf,
        );
        debug_assert_eq!(out_buf.len(), n_tokens * n_embd);
        Ok(std::mem::take(out_buf))
    }

    /// Pools the block that ends at `pos` out of its members' compressor
    /// rows, norms it, and ropes its positional tail — one compressed key.
    ///
    /// An overlapping compressor's block spans `2 * ratio` tokens: the
    /// `ratio` before it (read from the *first* half of each row) and its
    /// own `ratio` (read from the second half). The tokens before position
    /// zero are the synthetic all-zero / `-inf`-scored row upstream appends
    /// for exactly this case, which contributes nothing to the pool.
    fn compress_block(
        &self,
        c: &Compressor,
        state: &crate::engine::kv_cache::LayerCache,
        pos: usize,
        ratio: usize,
        eps: f32,
    ) -> Vec<f32> {
        let width = c.out_width;
        let start = pos + 1 - ratio;
        let n = if c.overlap() { 2 * ratio } else { ratio };
        let mut values = vec![0f32; n * width];
        let mut scores = vec![f32::NEG_INFINITY; n * width];
        let mut take = |slot: usize, p: usize, half: usize| {
            let row_k = state.key_at(p, 0, c.width);
            let row_v = state.value_at(p, 0, c.width);
            values[slot * width..(slot + 1) * width]
                .copy_from_slice(&row_k[half * width..(half + 1) * width]);
            scores[slot * width..(slot + 1) * width]
                .copy_from_slice(&row_v[half * width..(half + 1) * width]);
        };
        if c.overlap() {
            for j in 0..ratio {
                if let Some(p) = (start + j).checked_sub(ratio) {
                    take(j, p, 0);
                }
                take(ratio + j, start + j, 1);
            }
        } else {
            for j in 0..ratio {
                take(j, start + j, 0);
            }
        }

        let mut block = pool_block(&values, &scores, width);
        tensor::rmsnorm_inplace(&mut block, &c.norm, 1, width, eps);
        let nope = width - self.config.rope_dim;
        tensor::rope_apply_params_inplace(
            &mut block[nope..],
            1,
            self.config.rope_dim,
            start,
            None,
            &self.compress_rope,
        );
        block
    }

    /// The lightning indexer's score for each of the `visible` compressed
    /// blocks: a per-head `relu`'d dot product against the block's indexer
    /// key, combined with this token's own per-head weights.
    fn indexer_scores(
        &self,
        blocks: &crate::engine::kv_cache::LayerCache,
        q: &[f32],
        weights: &[f32],
        visible: usize,
    ) -> Vec<f32> {
        let dim = self.indexer_head_size;
        (0..visible)
            .into_par_iter()
            .map(|b| {
                let key = blocks.key_at(b, 0, dim);
                (0..self.indexer_n_head)
                    .map(|h| tensor::dot(&q[h * dim..(h + 1) * dim], key).max(0.0) * weights[h])
                    .sum()
            })
            .collect()
    }
}

/// The grouped output projection: each of `o_groups` groups of heads goes
/// through its own `o_lora_rank`-row slice of `wo_a`, then the concatenation
/// through the shared `wo_b`. `attn_out` is `[n_tokens, width]`, every head
/// of a token side by side.
#[allow(clippy::too_many_arguments)]
pub(super) fn grouped_output_projection(
    backend: &dyn Backend,
    attn_out: &[f32],
    n_tokens: usize,
    width: usize,
    o_groups: usize,
    o_lora_rank: usize,
    wo_a: &QuantMatrix,
    wo_b: &QuantMatrix,
    projected: &mut Vec<f32>,
    out: &mut Vec<f32>,
) {
    let group_dim = width / o_groups;
    let mut oa = vec![0f32; n_tokens * o_groups * o_lora_rank];
    let mut group = vec![0f32; n_tokens * group_dim];
    for g in 0..o_groups {
        for t in 0..n_tokens {
            let at = t * width + g * group_dim;
            group[t * group_dim..(t + 1) * group_dim]
                .copy_from_slice(&attn_out[at..at + group_dim]);
        }
        backend.matmul_into(
            projected,
            &group,
            n_tokens,
            &wo_a.rows(g * o_lora_rank, o_lora_rank),
        );
        for t in 0..n_tokens {
            let at = t * o_groups * o_lora_rank + g * o_lora_rank;
            oa[at..at + o_lora_rank]
                .copy_from_slice(&projected[t * o_lora_rank..(t + 1) * o_lora_rank]);
        }
    }
    backend.matmul_into(out, &oa, n_tokens, wo_b);
}

/// Routed experts plus the always-on shared expert. The routed
/// selection is either the hash table's (the first `hash_layer_count`
/// layers) or the top `expert_used_count` by biased probability; the
/// weights always come from the *unbiased* probabilities.
pub(super) fn moe_ffn(
    backend: &dyn Backend,
    routing: &ExpertRouting,
    n_embd: usize,
    ffn: &Moe,
    cur: &[f32],
    tokens: &[u32],
) -> Vec<f32> {
    let mut out = vec![0f32; tokens.len() * n_embd];
    let mut experts =
        moe_stats::LayerRecorder::for_tensors(&[&ffn.gate_exps, &ffn.up_exps, &ffn.down_exps]);
    // Route the whole batch first, so the union can be taken before any
    // expert's weights are read — see `super::evaluate_routed_experts`.
    // The hash-routed layers route from the token id rather than the
    // logits, which changes nothing here: a selection is a selection.
    //
    // One matmul for the whole batch rather than one per token: see
    // `super::moe_router_logits`. The hoist also keeps this device
    // submission out of the parallel region below, where it would queue
    // behind the shared expert's.
    let n_tokens = tokens.len();
    let logits = super::moe_router_logits(backend, cur, n_tokens, &ffn.gate_inp);
    let n_expert = logits.len() / n_tokens;
    let mut selection: Vec<Vec<(usize, f32)>> = tokens
        .iter()
        .enumerate()
        .map(|(t, &token)| {
            let row = &logits[t * n_expert..(t + 1) * n_expert];
            let hashed = ffn
                .tid2eid
                .as_ref()
                .map(|route| selected_experts_for_token(route, token, routing.n_expert_used));
            let (selected, weights) = routing.route(row, ffn.exp_probs_b.as_deref(), hashed);
            selected.into_iter().zip(weights).collect()
        })
        .collect();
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

    // The GPU expert path batches the three projections across experts —
    // see `super::evaluate_routed_experts_batched`.
    // A batch wide enough to pay for streaming the expert stack
    // takes the grouped device GEMM too (`super::expert_gemm_wide`).
    // The activation stays on the host between the projections,
    // which is right whatever this architecture's activation is.
    let routed_branch = || {
        if (super::gpu_experts() || super::expert_gemm_wide(selection.len()))
            && backend.as_wgpu().is_some()
        {
            super::evaluate_routed_experts_batched(
                backend,
                &selection,
                cur,
                n_embd,
                &ffn.gate_exps,
                &ffn.up_exps,
                &ffn.down_exps,
                |gate, up| swiglu(gate, up, ffn.clamp_exp),
            )
        } else {
            super::evaluate_routed_experts(&selection, |expert, members| {
                let inputs: Vec<&[f32]> = members
                    .iter()
                    .map(|&(t, _)| &cur[t * n_embd..(t + 1) * n_embd])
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
                    .map(|(gate, up)| swiglu(&gate, &up, ffn.clamp_exp))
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

    // The always-on shared expert, for every token at once rather than
    // three device round-trips per token. Through
    // `super::matmul_host_fallback`, not `matmul`: the `*_shexp`
    // matrices are exempt from the backend's up-front type check (see
    // `engine::backend::is_cpu_only_tensor`), so one of a type this
    // device has no shader for would otherwise reach a backend that
    // panics rather than declining.
    let shared_branch = || {
        let gate = super::matmul_host_fallback(backend, cur, n_tokens, &ffn.gate_shexp);
        let up = super::matmul_host_fallback(backend, cur, n_tokens, &ffn.up_shexp);
        let h = swiglu(&gate, &up, ffn.clamp_shexp);
        super::matmul_host_fallback(backend, &h, n_tokens, &ffn.down_shexp)
    };

    // Different processors, no dependency between them, summed at the
    // end — see `super::moe_overlap_min_tokens`.
    let overlap = super::moe_overlap(
        backend,
        n_tokens,
        &[&ffn.gate_shexp, &ffn.up_shexp, &ffn.down_shexp],
    );
    let (shexp, contribs) = if overlap {
        rayon::join(shared_branch, routed_branch)
    } else {
        (shared_branch(), routed_branch())
    };
    experts.loaded_once_per_distinct_expert();

    for t in 0..n_tokens {
        let dst = &mut out[t * n_embd..(t + 1) * n_embd];
        dst.copy_from_slice(&shexp[t * n_embd..(t + 1) * n_embd]);
        for contrib in &contribs[t] {
            tensor::add_inplace(dst, contrib);
        }
    }
    experts.commit(n_tokens);
    out
}

/// SwiGLU with DeepSeek-V4's clamp — [`super::SwigluLimit::PreActivation`],
/// shared with `engine::arch::glm5`, which upstream puts in the same branch.
fn swiglu(gate: &[f32], up: &[f32], limit: f32) -> Vec<f32> {
    SwigluLimit::pre_activation(limit).apply(gate, up)
}

impl ModelForward for Deepseek4Model {
    /// The instrumentation hook `engine::generate` reads to count GPU
    /// submissions per decode step. Only useful compared *between*
    /// architectures, which is why an architecture that answers `None` is
    /// invisible to exactly the measurement that would say whether a
    /// cross-architecture change helped it.
    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        self.backend.as_wgpu()
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn n_trunk_layer(&self) -> usize {
        self.layers.len()
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        KvCache::new_with_strided_dims(capacity, &self.kv_dims)
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "forward called with no tokens");
        let x = self.trunk(&mut Seqs::One { cache, start_pos }, tokens)?;
        let width = self.stream_width(0);
        Ok(self
            .head(&x[(tokens.len() - 1) * width..], 1)?
            .pop()
            .expect("one row"))
    }

    /// The streams pass between nodes whole, and every slot belongs to the
    /// one layer that writes it, so any cut is exact.
    fn supports_layer_split(&self) -> bool {
        true
    }

    fn stream_width(&self, _at: usize) -> usize {
        self.hyper.count * self.config.n_embd
    }

    fn new_kv_cache_for_layers(&self, layers: std::ops::Range<usize>, capacity: usize) -> KvCache {
        let mut dims = self.kv_dims.clone();
        for (il, layer) in self.layers.iter().enumerate() {
            if layers.contains(&il) {
                continue;
            }
            let s = &layer.slots;
            for slot in [s.comp_state, s.comp_blocks, s.lid_state, s.lid_blocks]
                .into_iter()
                .flatten()
                .chain([s.raw])
            {
                dims[slot].0 = 0;
            }
        }
        KvCache::new_with_strided_dims(capacity, &dims)
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self
            .hyper
            .seed(&self.token_embeddings(tokens)?, tokens.len()))
    }

    fn forward_layers(
        &self,
        cache: &mut KvCache,
        mut hidden: Vec<f32>,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == tokens.len() * width,
            "hidden state holds {} values, expected {} rows of {width}",
            hidden.len(),
            tokens.len()
        );
        self.run_range(
            &mut Seqs::One { cache, start_pos },
            &mut hidden,
            tokens,
            layers,
        )?;
        Ok(hidden)
    }

    fn final_norm(&self, hidden: Vec<f32>, n_rows: usize) -> Result<Vec<f32>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == n_rows * width,
            "hidden state holds {} values, expected {n_rows} rows of {width}",
            hidden.len()
        );
        Ok(self.collapse(self.backend.as_ref(), &hidden, n_rows))
    }

    fn head(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let x = self.final_norm(hidden.to_vec(), n_rows)?;
        Ok(x.chunks_exact(self.config.n_embd)
            .map(|h| self.backend.matmul(h, 1, &self.output_weight))
            .collect())
    }

    /// Every input position's next-token logits, for the speculative
    /// verify step. Sound here because this architecture's whole cache is
    /// positional — the compressed blocks included, each slot advancing
    /// once per `ratio` tokens — so `KvCache::truncate` rolls a rejected
    /// draft's tail back exactly, leaving the state the accepted prefix
    /// alone would have produced.
    fn has_multi_position(&self) -> bool {
        true
    }

    fn forward_all_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(
            !tokens.is_empty(),
            "forward_all_logits called with no tokens"
        );
        let hidden = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens)?;
        let n_embd = self.config.n_embd;
        Ok((0..tokens.len())
            .map(|t| {
                self.backend.matmul(
                    &hidden[t * n_embd..(t + 1) * n_embd],
                    1,
                    &self.output_weight,
                )
            })
            .collect())
    }

    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !tokens.is_empty(),
            "forward_hidden_states called with no tokens"
        );
        let mut cache = self.new_kv_cache(tokens.len());
        self.run_layers(
            &mut Seqs::One {
                cache: &mut cache,
                start_pos: 0,
            },
            tokens,
        )
    }

    /// Every layer runs on the host's turn of the step, so a batch is the
    /// same layer loop with each row's keys and compressed blocks on its own
    /// cache.
    fn batches_decode(&self) -> bool {
        true
    }

    /// One decode step for several sequences: every projection and expert
    /// read once for all the rows, each row's attention on its own cache,
    /// and one vocabulary projection for every row.
    fn forward_decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let n_rows = rows.len();
        if n_rows < 2 || tokens.len() != n_rows {
            return Ok(None);
        }
        let hidden = self.run_layers(&mut Seqs::Rows(rows), tokens)?;
        let backend = crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true);
        let flat = backend.matmul(&hidden, n_rows, &self.output_weight);
        let n_vocab = flat.len() / n_rows;
        Ok(Some(
            flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect(),
        ))
    }

    /// A verify on the host's turn of the step like any other row, so it
    /// takes its tokens into the batch.
    fn batches_verify(&self) -> bool {
        super::batch_verify()
    }

    /// One step for several sequences, each row bringing its own run of
    /// tokens from its own position — one for a decode step, a draft for a
    /// verify: every projection and expert read once for all of them, each
    /// row's attention on its own cache, and every token's logits back, as
    /// its own step or `forward_all_logits` gives them.
    fn forward_decode_batch_verify(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[&[u32]],
        _samples: &[Option<super::GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<Vec<super::ForwardOutcome>>>> {
        if !self.batches_verify()
            || tokens.len() != rows.len()
            || tokens.iter().any(|t| t.is_empty())
        {
            return Ok(None);
        }
        let widths: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let flat: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
        let n_tokens = flat.len();
        let hidden = self.run_layers(&mut Seqs::runs(rows, &widths), &flat)?;
        let backend = crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true);
        let logits = backend.matmul(&hidden, n_tokens, &self.output_weight);
        let n_vocab = logits.len() / n_tokens;
        let mut rows_out = logits
            .chunks_exact(n_vocab)
            .map(|row| super::ForwardOutcome::Logits(row.to_vec()));
        Ok(Some(
            widths
                .iter()
                .map(|&w| rows_out.by_ref().take(w).collect())
                .collect(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CSA_RATIO, HCA_RATIO, raw_window, rope_attn_factor, selected_experts_for_token, swiglu,
        visible_blocks,
    };
    use crate::engine::arch::rms_norm_rows;
    use crate::engine::arch::{ExpertGating, ExpertRouting};

    #[test]
    fn selected_experts_for_token_reads_vocab_rows() {
        let route = vec![
            10, 11, 12, 13, 14, 15, //
            20, 21, 22, 23, 24, 25, //
        ];
        assert_eq!(
            selected_experts_for_token(&route, 0, 6),
            &[10, 11, 12, 13, 14, 15]
        );
        assert_eq!(
            selected_experts_for_token(&route, 1, 6),
            &[20, 21, 22, 23, 24, 25]
        );
    }

    /// `expert_gating_func = 4`, this architecture's own gating: the
    /// shared router has to compute `sqrt(softplus(x))` for it.
    #[test]
    fn the_sqrt_softplus_gating_matches_the_reference_formula() {
        let routing = ExpertRouting {
            n_expert_used: 1,
            gating: ExpertGating::SqrtSoftplus,
            weights_norm: false,
            weights_scale: 1.0,
            groups: None,
        };
        let (_, weights) = routing.route(&[0.0], None, None);
        assert!((weights[0] - std::f32::consts::LN_2.sqrt()).abs() < 1e-6);
    }

    /// This architecture's own routing settings through the shared
    /// router: sqrt-softplus probabilities, a hash-table selection, then
    /// renormalize and scale.
    #[test]
    fn deepseek4_router_weights_follow_sqrt_softplus_then_normalize_and_scale() {
        let routing = ExpertRouting {
            n_expert_used: 2,
            gating: ExpertGating::SqrtSoftplus,
            weights_norm: true,
            weights_scale: 1.5,
            groups: None,
        };
        let logits = vec![0.0, 1.0, 2.0];
        let (selected, weights) = routing.route(&logits, None, Some(&[2, 0]));
        assert_eq!(selected, vec![2, 0]);
        let sqrt_softplus = |x: f32| crate::engine::tensor::softplus(x).sqrt();
        let raw0 = sqrt_softplus(2.0);
        let raw1 = sqrt_softplus(0.0);
        let denom = raw0 + raw1;
        assert!((weights[0] - (raw0 / denom) * 1.5).abs() < 1e-6);
        assert!((weights[1] - (raw1 / denom) * 1.5).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_rows_normalizes_each_row_without_a_weight() {
        let mut x = vec![3.0, 4.0, 0.0, 0.0];
        rms_norm_rows(&mut x, 2, 0.0);
        let rms = ((9.0f32 + 16.0) / 2.0).sqrt();
        assert!((x[0] - 3.0 / rms).abs() < 1e-5);
        assert!((x[1] - 4.0 / rms).abs() < 1e-5);
    }

    #[test]
    fn the_rope_magnitude_scale_cancels_ggmls_yarn_correction() {
        // What `RopeParams::yarn_terms` will multiply back in.
        let freq_scale = 1.0 / 16.0;
        let attn_factor = rope_attn_factor(freq_scale, 1.0);
        let mscale = attn_factor * (1.0 + 0.1 * (1.0f32 / freq_scale).ln());
        assert!((mscale - 1.0).abs() < 1e-6, "{mscale}");
        // With YaRN off there is no correction to cancel.
        assert_eq!(rope_attn_factor(1.0, 0.0), 1.0);
    }

    #[test]
    fn swiglu_clamps_the_gate_before_the_activation_and_the_up_symmetrically() {
        // gate above the limit is clamped to it, then SiLU'd; up is
        // clamped on both sides.
        let out = swiglu(&[100.0, -100.0], &[100.0, 1.0], 10.0);
        assert!(
            (out[0] - crate::engine::tensor::silu(10.0) * 10.0).abs() < 1e-4,
            "{out:?}"
        );
        assert!(
            (out[1] - crate::engine::tensor::silu(-100.0)).abs() < 1e-6,
            "{out:?}"
        );
        // No limit: plain SwiGLU.
        let plain = swiglu(&[100.0], &[100.0], 0.0);
        assert!((plain[0] - crate::engine::tensor::silu(100.0) * 100.0).abs() < 1e-2);
    }

    #[test]
    fn the_two_compression_ratios_are_the_ones_upstream_defines() {
        assert_eq!(CSA_RATIO, 4);
        assert_eq!(HCA_RATIO, 128);
    }

    #[test]
    fn the_raw_window_holds_the_last_n_swa_positions_and_never_underflows() {
        // Before the window has filled: everything from zero.
        assert_eq!(raw_window(2, 128).collect::<Vec<_>>(), vec![0, 1, 2]);
        // Once it has: exactly `n_swa` positions, ending at the query.
        let full = raw_window(200, 128).collect::<Vec<_>>();
        assert_eq!(full.len(), 128);
        assert_eq!(*full.first().unwrap(), 73);
        assert_eq!(*full.last().unwrap(), 200);
        // The oldest kept key is `n_swa - 1` back, matching upstream's
        // "masked when query - key >= n_swa".
        assert_eq!(200 - 73, 127);
    }

    #[test]
    fn a_block_becomes_visible_to_the_token_that_completes_it() {
        // Ratio 4: tokens 0..=3 make block 0, which position 3 can see.
        assert_eq!(visible_blocks(2, CSA_RATIO), 0);
        assert_eq!(visible_blocks(3, CSA_RATIO), 1);
        assert_eq!(visible_blocks(4, CSA_RATIO), 1);
        assert_eq!(visible_blocks(7, CSA_RATIO), 2);
        // Ratio 128, the same rule at the other scale.
        assert_eq!(visible_blocks(126, HCA_RATIO), 0);
        assert_eq!(visible_blocks(127, HCA_RATIO), 1);
        assert_eq!(visible_blocks(255, HCA_RATIO), 2);
    }

    /// The block a position completes has to be the one a
    /// `stride`-strided cache slot stores it in, or a rolled-back or
    /// prefix-reused cache would read another block's key.
    #[test]
    fn block_visibility_agrees_with_the_strided_slots_own_row_count() {
        for ratio in [CSA_RATIO, HCA_RATIO] {
            for pos in 0..600usize {
                let rows_pushed = (0..=pos).filter(|p| (p + 1) % ratio == 0).count();
                assert_eq!(rows_pushed, visible_blocks(pos, ratio), "pos {pos}");
                // And that is what `LayerCache`'s stride arithmetic keeps
                // when the cache is rolled back to `pos + 1` tokens.
                assert_eq!((pos + 1) / ratio, visible_blocks(pos, ratio));
            }
        }
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf_write::TensorPlan;

    const VOCAB: u64 = 300;
    const EMBD: u64 = 64;
    const HC: u64 = 4;
    const HEADS: u64 = 4;
    const HEAD_DIM: u64 = 32;
    const Q_LORA: u64 = 16;
    const GROUPS: u64 = 2;
    const O_LORA: u64 = 8;
    const EXPERTS: u64 = 4;
    const FF: u64 = 16;
    const IDX_HEADS: u64 = 2;
    const IDX_DIM: u64 = 16;
    /// Window-only, CSA, HCA, CSA, window-only.
    const RATIOS: [u32; 5] = [0, 4, 128, 4, 0];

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

    fn synthetic_model() -> Deepseek4Model {
        let p = |s: &str| format!("deepseek4.{s}");
        let metadata: Vec<(String, GgufValue)> = vec![
            (
                "general.architecture".into(),
                GgufValue::String("deepseek4".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(RATIOS.len() as u32)),
            (p("context_length"), GgufValue::U32(256)),
            (p("embedding_length"), GgufValue::U32(EMBD as u32)),
            (p("attention.head_count"), GgufValue::U32(HEADS as u32)),
            (p("attention.head_count_kv"), GgufValue::U32(1)),
            (p("attention.key_length"), GgufValue::U32(HEAD_DIM as u32)),
            (p("attention.value_length"), GgufValue::U32(HEAD_DIM as u32)),
            (p("rope.dimension_count"), GgufValue::U32(16)),
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-6)),
            (p("attention.q_lora_rank"), GgufValue::U32(Q_LORA as u32)),
            (p("attention.sliding_window"), GgufValue::U32(4)),
            (
                p("attention.output_group_count"),
                GgufValue::U32(GROUPS as u32),
            ),
            (
                p("attention.output_lora_rank"),
                GgufValue::U32(O_LORA as u32),
            ),
            (
                p("attention.compress_ratios"),
                GgufValue::Array(RATIOS.iter().map(|&r| GgufValue::U32(r)).collect()),
            ),
            (
                p("attention.indexer.head_count"),
                GgufValue::U32(IDX_HEADS as u32),
            ),
            (
                p("attention.indexer.key_length"),
                GgufValue::U32(IDX_DIM as u32),
            ),
            (p("attention.indexer.top_k"), GgufValue::U32(2)),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_gating_func"), GgufValue::U32(4)),
            (p("expert_feed_forward_length"), GgufValue::U32(FF as u32)),
            (p("expert_shared_count"), GgufValue::U32(1)),
            (p("expert_weights_scale"), GgufValue::F32(1.5)),
            (p("expert_weights_norm"), GgufValue::Bool(true)),
            (
                p("swiglu_clamp_exp"),
                GgufValue::Array(vec![GgufValue::F32(10.0); RATIOS.len()]),
            ),
            (p("hyper_connection.count"), GgufValue::U32(HC as u32)),
            (p("hyper_connection.sinkhorn_iterations"), GgufValue::U32(3)),
            (p("hyper_connection.epsilon"), GgufValue::F32(1e-6)),
        ];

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
        // A scale of 0 marks a norm weight, written as ones.
        add("token_embd.weight".into(), &[EMBD, VOCAB], 1.0);
        add("output_norm.weight".into(), &[EMBD], 0.0);
        add("output.weight".into(), &[EMBD, VOCAB], 0.3);
        add("output_hc_fn.weight".into(), &[HC * EMBD, HC], 0.2);
        add("output_hc_base.weight".into(), &[HC], 0.3);
        add("output_hc_scale.weight".into(), &[1], 0.5);
        let mix = (2 + HC) * HC;
        for (i, &ratio) in RATIOS.iter().enumerate() {
            let ratio = u64::from(ratio);
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            layer("attn_norm.weight", &[EMBD], 0.0);
            layer("attn_sinks.weight", &[HEADS], 0.5);
            layer("attn_q_a.weight", &[EMBD, Q_LORA], 0.3);
            layer("attn_q_a_norm.weight", &[Q_LORA], 0.0);
            layer("attn_q_b.weight", &[Q_LORA, HEADS * HEAD_DIM], 0.5);
            layer("attn_kv.weight", &[EMBD, HEAD_DIM], 0.3);
            layer("attn_kv_a_norm.weight", &[HEAD_DIM], 0.0);
            layer(
                "attn_output_a.weight",
                &[HEADS * HEAD_DIM / GROUPS, GROUPS * O_LORA],
                0.2,
            );
            layer("attn_output_b.weight", &[GROUPS * O_LORA, EMBD], 0.3);
            for hc in ["hc_attn", "hc_ffn"] {
                layer(&format!("{hc}_fn.weight"), &[HC * EMBD, mix], 0.2);
                layer(&format!("{hc}_base.weight"), &[mix], 0.3);
                layer(&format!("{hc}_scale.weight"), &[3], 0.5);
            }
            if ratio != 0 {
                let width = if ratio == 4 { 2 * HEAD_DIM } else { HEAD_DIM };
                layer("attn_compressor_kv.weight", &[EMBD, width], 0.3);
                layer("attn_compressor_gate.weight", &[EMBD, width], 0.3);
                layer("attn_compressor_ape.weight", &[width, ratio], 0.3);
                layer("attn_compressor_norm.weight", &[HEAD_DIM], 0.0);
            }
            if ratio == 4 {
                layer("indexer.proj.weight", &[EMBD, IDX_HEADS], 0.5);
                layer(
                    "indexer.attn_q_b.weight",
                    &[Q_LORA, IDX_HEADS * IDX_DIM],
                    0.5,
                );
                layer("indexer_compressor_kv.weight", &[EMBD, 2 * IDX_DIM], 0.3);
                layer("indexer_compressor_gate.weight", &[EMBD, 2 * IDX_DIM], 0.3);
                layer("indexer_compressor_ape.weight", &[2 * IDX_DIM, 4], 0.3);
                layer("indexer_compressor_norm.weight", &[IDX_DIM], 0.0);
            }
            layer("ffn_norm.weight", &[EMBD], 0.0);
            layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
            layer("exp_probs_b.bias", &[EXPERTS], 0.1);
            layer("ffn_gate_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
            layer("ffn_up_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
            layer("ffn_down_exps.weight", &[FF, EMBD, EXPERTS], 0.3);
            layer("ffn_gate_shexp.weight", &[EMBD, FF], 0.3);
            layer("ffn_up_shexp.weight", &[EMBD, FF], 0.3);
            layer("ffn_down_shexp.weight", &[FF, EMBD], 0.3);
        }

        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-deepseek4-synthetic-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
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
                } else {
                    weights(&t.name, t.elements(), scale)
                })
            },
            &|_, _, _| {},
        )
        .expect("write the synthetic model");
        let loaded = LoadedModel::open(&path).expect("open the synthetic model");
        std::fs::remove_file(&path).ok();
        Deepseek4Model::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
            .expect("build the synthetic model")
    }

    /// Long enough for the CSA layers' indexer to choose among blocks.
    #[test]
    fn the_pieces_compute_what_one_pass_does_at_every_split() {
        let model = synthetic_model();
        let tokens: Vec<u32> = (0..24).map(|i| 17 + i * 11 % 250).collect();
        let cuts = crate::engine::arch::split_checks::check_every_split(&model, &tokens, 17);
        assert_eq!(cuts, vec![1, 2, 3, 4]);
    }
}
