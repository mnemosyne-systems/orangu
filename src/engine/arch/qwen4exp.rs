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

//! Qwen4-preview (`general.architecture = "qwen4exp"`), e.g.
//! `unsloth/Qwen3.8-Flash-Next-GGUF` — confirmed against real upstream
//! source (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`,
//! `src/llama-hparams.cpp` and the `llm_build_delta_net_base` code it
//! inherits, read directly rather than inferred from tensor shapes).
//!
//! Three of the four halves of a block are already written elsewhere and
//! are used from here rather than copied:
//!
//! - the **full-attention** sub-layer (joint query+gate projection,
//!   Q/K-norm, partial rotary, GQA, `sigmoid` output gate) is
//!   [`qwen_hybrid::FullAttn`],
//! - the **gated-DeltaNet** sub-layer is [`qwen_hybrid::Recurrent`], which
//!   differs here by exactly one nonlinearity — the output gate is
//!   `sigmoid`, not `silu` ([`qwen_hybrid::OutputGate`]),
//! - the **FFN** — softmax top-k routed experts plus a separately
//!   `sigmoid`-gated shared expert — is [`qwen_hybrid::MoeFfn`], the same
//!   FFN `qwen35moe` and `qwen3next` run, at 512 experts and top-10.
//!
//! What is only here is what has no counterpart in that trunk:
//!
//! ## Hyper-connections
//!
//! There is no residual *vector*. The state between sub-layers is
//! `hyper_connection.count` (4) parallel streams of `n_embd`, seeded as
//! four copies of the token embedding, and there is no `output_norm`: the
//! final mixer's own norm is the last normalization in the model. Each
//! sub-layer is bracketed by [`HcMixer`] instead of by RMSNorms — a
//! grouped norm, a low-rank `down`/`silu`/`up` `sigmoid` gate, and a mean
//! collapse to the one vector the sub-layer reads, plus the per-stream
//! injection weights that scatter its output back ([`HcMixer::combine`]).
//!
//! `engine::arch::deepseek4` also has four streams, and deliberately does
//! **not** share this code: DeepSeek-V4 mixes at full rank and normalizes
//! its stream-combination matrix with Sinkhorn iterations, where this is a
//! low-rank gate with a plain mean and a `2 * sigmoid` scatter. The two
//! agree on the shape of the idea and on none of the arithmetic.
//!
//! ## Query-sparse attention (QSA)
//!
//! Each full-attention layer carries a small **indexer** — four heads of
//! its own `q`/`k` projections — that scores whole blocks of
//! `attention.compress_ratios[layer]` (4) consecutive cached positions,
//! each represented by its members' mean key, and lets the real attention
//! see only the best `attention.indexer.top_k` of them plus the always
//! visible incomplete tail. Below `top_k + ratio - 1` cached positions the
//! result is exactly dense attention, which is what short contexts get.
//!
//! ## Per-layer embeddings (PLE)
//!
//! The layers named by `ple.layers` (layer 1 alone in the released
//! checkpoints) inject a second embedding read from a 320-million-row
//! n-gram hash table: the current token and its two predecessors are mixed
//! into one 64-bit hash per head, and each head's row is looked up in its
//! own slice of the table. See [`Ple`].
//!
//! ## Not implemented
//!
//! **Multi-section RoPE** (`rope.dimension_sections`) is plain NEOX rope
//! here for the same reason it is on the shared trunk: with text-only
//! input every position channel carries the same value, at which point the
//! sections mechanism is a no-op. Image and video input is out of scope
//! for this engine, and with it `ple.image_token_id`, which only names the
//! placeholder id a vision batch would hash.
//!
//! **The chunked/parallel form of the delta rule** — the trunk runs the
//! autoregressive form, which is the same arithmetic; see
//! [`qwen_hybrid`]'s own note.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::Arc;

use super::ModelForward;
use super::qwen_hybrid::{
    self, Dims, FullAttn, LayerTensors, MoeFfn, OutputGate, Recurrent, recurrent_layer_mask,
    trunk_layer_count,
};
use crate::engine::backend::Backend;
use crate::engine::decode_stages::{Stage, scope};
use crate::engine::kv_cache::{KvCache, RecurrentSpec};
use crate::engine::loader::{LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::tensor;

/// One hyper-connection mixer: the grouped norm and low-rank gate that
/// collapse the `hc` residual streams into the single vector a sub-layer
/// reads, plus (except on the model's final head) the projection that
/// predicts how that sub-layer's output is scattered back across them.
///
/// `hc_attn_*` and `hc_ffn_*` per layer, `output_hc_*` once at the end, and
/// `blk.N.nextn.hc_head_*` on a draft head ([`super::qwen4exp_mtp`]).
pub(super) struct HcMixer {
    /// `[hc * n_embd]` — one gamma per stream *and* channel, applied after
    /// a norm taken over each stream separately. The converter folded the
    /// `1 + w` these were trained with, so this is a plain multiply.
    norm: Vec<f32>,
    /// `[hc * n_embd, hyper_connection.low_rank]`.
    down: QuantMatrix,
    /// `[hyper_connection.low_rank, hc * n_embd]`.
    up: QuantMatrix,
    /// `[hc * n_embd, hc]` — the per-stream scatter weights. `None` on the
    /// final head, which collapses without writing anything back.
    inject: Option<QuantMatrix>,
    /// `down` and `inject` as the one tensor a file may store them in —
    /// every `down` row, then every `inject` row — so the in-mix reads its
    /// shared input in one matmul rather than two.
    down_inject: Option<QuantMatrix>,
}

impl HcMixer {
    pub(super) fn load(loaded: &LoadedModel, prefix: &str, with_inject: bool) -> Result<Self> {
        let get = |suffix: &str| -> Result<Vec<f32>> {
            let name = format!("{prefix}_{suffix}.weight");
            Ok(loaded
                .tensor(&name)
                .with_context(|| format!("loading {name}"))?
                .0)
        };
        let matrix = |suffix: &str| -> Result<QuantMatrix> {
            let name = format!("{prefix}_{suffix}.weight");
            loaded
                .matrix(&name)
                .with_context(|| format!("loading {name}"))
        };
        let up = matrix("up")?;
        // `down` and `inject` read the same input, so a file may store
        // them as one `down_inject` tensor: every `down` row, then every
        // `inject` row. Both halves are views of it.
        let (down, inject, down_inject) = if with_inject
            && loaded.has_tensor(&format!("{prefix}_down_inject.weight"))
        {
            let merged = matrix("down_inject")?;
            let low_rank = up.in_dim;
            anyhow::ensure!(
                merged.out_dim > low_rank,
                "{prefix}_down_inject.weight has out_dim {}, expected more than the low rank {low_rank}",
                merged.out_dim,
            );
            (
                merged.rows(0, low_rank),
                Some(merged.rows(low_rank, merged.out_dim - low_rank)),
                Some(merged),
            )
        } else {
            (
                matrix("down")?,
                with_inject.then(|| matrix("inject")).transpose()?,
                None,
            )
        };
        Ok(Self {
            norm: get("norm")?,
            down,
            up,
            inject,
            down_inject,
        })
    }
}

/// One full-attention layer's indexer: its own query and key projections
/// and their norms, and where its raw per-position keys are cached.
///
/// The keys are cached *raw* — before the norm and before the rotation —
/// because pooling comes first: a block's key is the mean of its members'
/// unrotated keys, and only that mean is then normed and rotated, at the
/// block's own first position.
struct Indexer {
    /// `[n_embd, indexer.head_count * indexer.key_length]`.
    q_proj: QuantMatrix,
    /// `[n_embd, indexer.key_length]` — one key per position, shared by
    /// every indexer head.
    k_proj: QuantMatrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// This layer's `attention.compress_ratios` entry: how many consecutive
    /// positions one scored block covers.
    ratio: usize,
    /// Dense index into `KvCache::layers` for the raw keys.
    cache_index: usize,
}

/// The token-mixing half of a block: full attention (with its indexer) or
/// the gated delta net, chosen per layer by `full_attention_interval`.
enum Mixer {
    FullAttn { attn: FullAttn, indexer: Indexer },
    Recurrent(Recurrent),
}

/// The n-gram hash embedding table and the parameters of its hash, read
/// once for the whole model.
///
/// Each token contributes `ple_n_heads = (ngram_size - 1) * heads_per_ngram`
/// rows of `head_dim` values, concatenated head-major into one `n_embd`
/// vector. For each n from 2 to `ngram_size`, the token and its n-1
/// predecessors are folded into a single 64-bit value
///
/// ```text
/// mixed_n = (t[0] * m[0]) ^ (t[1] * m[1]) ^ ... ^ (t[n-1] * m[n-1])
/// ```
///
/// and that value indexes each of the `heads_per_ngram` heads belonging to
/// that n, modulo the head's own vocabulary size and offset by where the
/// head's slice of the table starts. Predecessors stop at a segment
/// boundary: an EOS anywhere in the window replaces it and everything
/// before it, and a position before the start of the sequence reads as EOS.
struct Ple {
    /// `[head_dim, rows]` — one shared table, ~320 M rows, read one row at
    /// a time. Never dense-resident: only `n_heads` rows per token are
    /// ever touched.
    table: QuantMatrix,
    /// `embedding_length_per_layer_input`.
    head_dim: usize,
    hash: NgramHash,
}

/// The hash itself, with no table attached — the half of [`Ple`] that is
/// pure arithmetic over token ids, kept separate so it can be checked
/// without a 25-gigabyte tensor behind it.
struct NgramHash {
    /// `(ngram_size - 1) * heads_per_ngram`.
    n_heads: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    multipliers: Vec<u64>,
    head_offsets: Vec<u64>,
    head_vocab_sizes: Vec<u64>,
    eos: u32,
}

/// One PLE layer's own weights: the two projections off the gathered
/// embedding, the three grouped norms, and the dilated depthwise
/// convolution over the result.
struct PleLayer {
    /// `[n_embd, hc * n_embd]`.
    key: QuantMatrix,
    /// `[n_embd, n_embd]`.
    value: QuantMatrix,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// The `ple_conv1d` kernel re-laid as a dense `[hc * n_embd, taps]`
    /// channel-major kernel with zeros between the taps — see
    /// [`expand_dilated_kernel`].
    conv1d: Vec<f32>,
    /// Dense index into `KvCache::recurrent` for the convolution's rolling
    /// history.
    cache_index: usize,
}

struct Qwen4ExpLayer {
    hc_attn: HcMixer,
    hc_ffn: HcMixer,
    mixer: Mixer,
    ple: Option<PleLayer>,
    ffn: MoeFfn,
}

pub struct Qwen4ExpModel {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    dims: Dims,
    /// `hyper_connection.count`.
    hc: usize,
    /// `attention.indexer.key_length`.
    indexer_head_size: usize,
    /// `attention.indexer.head_count`.
    indexer_n_head: usize,
    /// `attention.indexer.top_k`.
    indexer_top_k: usize,
    tok_embeddings: QuantMatrix,
    output_weight: QuantMatrix,
    /// `output_hc_*` — the final collapse of the streams, and the model's
    /// last normalization.
    head: HcMixer,
    ple: Option<Ple>,
    layers: Vec<Qwen4ExpLayer>,
    /// `(kv_dim, stride)` per `KvCache::layers` slot, in slot order.
    kv_dims: Vec<usize>,
    /// The layer that writes each of [`Self::kv_dims`]' slots.
    kv_owner: Vec<usize>,
    recurrent_specs: Vec<RecurrentSpec>,
    /// The layer each of [`Self::recurrent_specs`] belongs to.
    recurrent_owner: Vec<usize>,
}

/// Whether `loaded` is a **draft-head-only export** — an `MTP/mtp-*.gguf`
/// sidecar rather than a model.
///
/// Declaring `nextn_predict_layers` is not enough on its own: a model that
/// ships its head *inside* its own file declares it too, and that file has a
/// trunk. What separates the two is the trunk's own first block, which a
/// head has no reason to carry and no ability to run.
pub(super) fn is_draft_head_export(loaded: &LoadedModel) -> bool {
    loaded.metadata_u64("nextn_predict_layers").unwrap_or(0) > 0
        && !loaded.has_tensor("blk.0.hc_attn_norm.weight")
}

/// Re-lays a `[channels, kernel]` depthwise kernel as a `[channels, (kernel
/// - 1) * dilation + 1]` one whose unused taps are zero.
///
/// The PLE convolution is dilated by the n-gram size, and
/// `RecurrentLayerState::conv_step` — the rolling per-sequence history every
/// other convolution in this engine goes through — is not. Writing the
/// dilation into the kernel instead of into the stepper is what lets this
/// architecture reuse that machinery unchanged: the history it keeps, the
/// carryover across a chunked prefill's seams, and the slot persistence all
/// come along, and the extra taps are exact zeros rather than an
/// approximation. The kernel is `hc * n_embd` channels of four taps, so the
/// padding costs a few tens of thousands of floats, once, at load.
///
/// `out[c, t] = sum_k w[k, c] * x[c, t - (kernel - 1 - k) * dilation]`, and
/// `conv_step`'s tap `i` weights `x[c, t - (taps - 1 - i)]`, so tap `k` of
/// the original lands at `(taps - 1) - (kernel - 1 - k) * dilation`.
fn expand_dilated_kernel(w: &[f32], channels: usize, kernel: usize, dilation: usize) -> Vec<f32> {
    let taps = (kernel - 1) * dilation + 1;
    let mut out = vec![0f32; channels * taps];
    for c in 0..channels {
        for k in 0..kernel {
            let tap = (taps - 1) - (kernel - 1 - k) * dilation;
            out[c * taps + tap] = w[c * kernel + k];
        }
    }
    out
}

/// The `2 * sigmoid(inject / hc)` a hyper-connection scatters one
/// sub-layer's output into one stream with.
///
/// Doubling a sigmoid centres the weights on 1, which is what makes the
/// mechanism a *generalization* of the residual add it replaces rather than
/// a different thing: an all-zero injection projection reproduces
/// `x += sub(x)` exactly, per stream.
/// The shortest prompt [`Qwen4ExpModel::trunk_pipelined`] splits: below it
/// each half's device calls are too small to hide the host's work behind.
const PIPELINE_MIN_TOKENS: usize = 64;

/// Whether a prompt's halves overlap their device and host work
/// ([`Qwen4ExpModel::trunk_pipelined`]); on unless `ORANGU_PREFILL_PIPELINE=0`.
fn prefill_pipeline() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_PREFILL_PIPELINE"))
}

fn hc_scatter_weight(inject: f32, hc: usize) -> f32 {
    2.0 * tensor::sigmoid(inject / hc as f32)
}

/// The PLE value gate: a signed square root of the per-stream score,
/// squashed. `|s|` is floored at `1e-6` before the root, so the derivative
/// stays finite at zero — upstream's `clamp(abs(s), 1e-6, INFINITY)`.
pub(super) fn ple_gate(score: f32) -> f32 {
    tensor::sigmoid(score.signum() * score.abs().max(1e-6).sqrt())
}

/// Which of a query's `visible` cached positions it attends, ascending.
///
/// `block_scores[b]` scores the block covering the `ratio` positions
/// starting at `b * ratio`; the positions past the last complete block are
/// the incomplete tail, which is always attended. `width` is the budget —
/// `indexer.top_k + ratio - 1`, a whole budget of blocks plus room for that
/// tail.
///
/// Every member of a block carries its block's score, rather than the
/// blocks being ranked and then expanded, because the budget is a whole
/// number of blocks and the members tie — so the cut lands on a block
/// boundary either way, and this is the arithmetic upstream's graph does.
/// Ties break towards the earlier position ([`super::top_k_indices`] keeps
/// input order), which is the one place a deterministic choice is made
/// where upstream's `ggml_top_k` leaves it open.
fn select_positions(
    block_scores: &[f32],
    visible: usize,
    ratio: usize,
    width: usize,
) -> Vec<usize> {
    if visible <= width {
        return (0..visible).collect();
    }
    let tail_start = visible / ratio * ratio;
    let scores: Vec<f32> = (0..visible)
        .map(|j| {
            if j >= tail_start {
                f32::INFINITY
            } else {
                block_scores[j / ratio]
            }
        })
        .collect();
    let mut chosen = super::top_k_indices(&scores, width);
    chosen.sort_unstable();
    chosen
}

impl NgramHash {
    /// How many predecessors the hash reaches back for.
    fn lookback(&self) -> usize {
        self.ngram_size - 1
    }

    /// The table rows every token of this batch gathers, `[n_tokens,
    /// n_heads]`.
    ///
    /// `history` is the tail of the tokens committed to the cache before
    /// this batch, oldest first — empty at the start of a sequence, and at
    /// most [`Self::lookback`] long. Predecessors are taken from the batch
    /// where the batch has them and from `history` otherwise, so a chunked
    /// prefill's seam and a decode step hash the same n-grams a single-shot
    /// prefill would.
    fn rows(&self, tokens: &[u32], history: &[u32]) -> Vec<usize> {
        let n_gram = self.ngram_size;
        let eos = self.eos;
        let mut rows = vec![0usize; tokens.len() * self.n_heads];
        for (i, &token) in tokens.iter().enumerate() {
            // Predecessor `s` (1-based) of token `i`: inside the batch when
            // it is there, otherwise the `s - i`-th entry back from the end
            // of the carried history, otherwise EOS.
            let prev = |s: usize| -> u32 {
                if let Some(j) = i.checked_sub(s) {
                    return tokens[j];
                }
                let back = s - i;
                history.len().checked_sub(back).map_or(eos, |k| history[k])
            };
            // An EOS in the window hides everything at or before it. The
            // token's *own* value never cuts its context: upstream takes
            // the last EOS strictly before this position, so a segment
            // boundary is only invisible to the positions after it.
            let mut ctx = vec![token as u64; n_gram];
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
                let tok = if cut { eos } else { prev(s) };
                *slot = tok as u64;
                cut |= tok == eos;
            }
            for n in 2..=n_gram {
                let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
                for (c, m) in ctx[1..n].iter().zip(self.multipliers[1..n].iter()) {
                    mixed ^= c.wrapping_mul(*m);
                }
                let base = (n - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let h = base + g;
                    rows[i * self.n_heads + h] =
                        (mixed % self.head_vocab_sizes[h] + self.head_offsets[h]) as usize;
                }
            }
        }
        rows
    }
}

impl Ple {
    fn load(loaded: &LoadedModel) -> Result<Option<Self>> {
        let Some(layers) = loaded.metadata_array_u64("ple.layers") else {
            return Ok(None);
        };
        if layers.is_empty() {
            return Ok(None);
        }
        let ngram_size = loaded
            .metadata_u64("ple.ngram_size")
            .context("missing ple.ngram_size")? as usize;
        let heads_per_ngram = loaded
            .metadata_u64("ple.heads_per_ngram")
            .context("missing ple.heads_per_ngram")? as usize;
        let head_dim = loaded
            .metadata_u64("embedding_length_per_layer_input")
            .context("missing embedding_length_per_layer_input")? as usize;
        anyhow::ensure!(
            ngram_size >= 2,
            "ple.ngram_size ({ngram_size}) must be at least 2"
        );
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        anyhow::ensure!(n_heads > 0, "ple.heads_per_ngram must be nonzero");
        anyhow::ensure!(
            n_heads * head_dim == loaded.config.n_embd,
            "the PLE gather is {n_heads} heads of {head_dim}, which does not fill n_embd ({})",
            loaded.config.n_embd
        );
        let multipliers = loaded
            .metadata_array_u64("ple.layer_multipliers")
            .context("missing ple.layer_multipliers")?;
        let head_offsets = loaded
            .metadata_array_u64("ple.head_offsets")
            .context("missing ple.head_offsets")?;
        let head_vocab_sizes = loaded
            .metadata_array_u64("ple.head_vocab_sizes")
            .context("missing ple.head_vocab_sizes")?;
        anyhow::ensure!(
            multipliers.len() >= ngram_size,
            "ple.layer_multipliers has {} entries, need ple.ngram_size ({ngram_size})",
            multipliers.len()
        );
        anyhow::ensure!(
            head_offsets.len() >= n_heads && head_vocab_sizes.len() >= n_heads,
            "ple.head_offsets/head_vocab_sizes are shorter than the {n_heads} hash heads"
        );
        anyhow::ensure!(
            head_vocab_sizes.iter().all(|&v| v > 0),
            "a ple.head_vocab_sizes entry is zero, which the hash divides by"
        );
        let eos = loaded
            .metadata_u64("ple.eos_token_id")
            .context("missing ple.eos_token_id")? as u32;
        Ok(Some(Self {
            table: loaded
                .matrix("per_layer_token_embd.weight")
                .context("loading per_layer_token_embd.weight")?,
            head_dim,
            hash: NgramHash {
                n_heads,
                ngram_size,
                heads_per_ngram,
                multipliers,
                head_offsets,
                head_vocab_sizes,
                eos,
            },
        }))
    }

    /// The gathered embedding for each token, `[n_tokens, n_embd]` — the
    /// heads' rows concatenated head-major, which is the order
    /// `ggml_get_rows` produces for a `[n_heads * n_tokens]` index vector
    /// and the order the projections below expect.
    fn gather(&self, rows: &[usize], n_tokens: usize) -> Vec<f32> {
        let width = self.hash.n_heads * self.head_dim;
        let mut out = vec![0f32; n_tokens * width];
        out.par_chunks_mut(width)
            .zip(rows.par_chunks(self.hash.n_heads))
            .for_each(|(dst, token_rows)| {
                for (h, &row) in token_rows.iter().enumerate() {
                    dst[h * self.head_dim..(h + 1) * self.head_dim]
                        .copy_from_slice(&self.table.row(row));
                }
            });
        out
    }
}

impl Qwen4ExpModel {
    /// The shared dimensions a paired draft head checks itself against.
    pub(super) fn dims(&self) -> &Dims {
        &self.dims
    }

    /// The token embedding and the output projection, for a `shared-` draft
    /// head exported without either — see [`super::qwen4exp_mtp`]. A
    /// [`QuantMatrix`] is a handle, so the head clones these rather than
    /// borrowing the model for its own lifetime.
    pub(super) fn tok_embeddings(&self) -> &QuantMatrix {
        &self.tok_embeddings
    }

    pub(super) fn output_weight(&self) -> &QuantMatrix {
        &self.output_weight
    }

    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        anyhow::ensure!(
            !is_draft_head_export(loaded),
            "this is a multi-token-prediction draft head, not a servable model: it carries one \
             block and no trunk, and reads the served model's own hidden state. Serve the model \
             it drafts for instead — the head beside it is attached automatically"
        );
        let dims = Dims::from_loaded(loaded)?;
        let n_layer = trunk_layer_count(loaded)?;
        let is_recr = recurrent_layer_mask(loaded, n_layer);
        // The shared sub-layers apply a Hadamard fold themselves; nothing
        // else here does, so a folded file of this architecture is refused
        // by `finish` below, naming the first weight it cannot serve.
        let hadamard = crate::engine::hadamard::from_loaded(loaded)?;
        let mut fold = crate::engine::hadamard::FoldLedger::new(hadamard.as_ref());

        let hc = loaded
            .metadata_u64("hyper_connection.count")
            .context("missing hyper_connection.count")? as usize;
        anyhow::ensure!(hc > 0, "hyper_connection.count must be at least 1");
        loaded
            .metadata_u64("hyper_connection.low_rank")
            .context("missing hyper_connection.low_rank")?;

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
        anyhow::ensure!(
            indexer_n_head > 0 && indexer_head_size > 0 && indexer_top_k > 0,
            "attention.indexer.head_count/key_length/top_k must all be nonzero"
        );
        // Every full-attention layer in the released checkpoints declares a
        // ratio; a zero would be upstream's "this layer attends densely",
        // which is also what this engine does below `top_k + ratio - 1`
        // positions, so it is rejected rather than silently reinterpreted.
        let compress_ratios = loaded
            .metadata_array_u64("attention.compress_ratios")
            .context("missing attention.compress_ratios")?;

        let n_expert_used = loaded
            .metadata_u64("expert_used_count")
            .context("missing expert_used_count")? as usize;
        loaded
            .metadata_u64("expert_count")
            .context("missing expert_count")?;

        let ple = Ple::load(loaded)?;
        let ple_layers: Vec<usize> = loaded
            .metadata_array_u64("ple.layers")
            .unwrap_or_default()
            .iter()
            .map(|&v| v as usize)
            .collect();

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let output_weight = if loaded.has_tensor("output.weight") {
            loaded
                .matrix("output.weight")
                .context("loading output.weight")?
        } else {
            tok_embeddings.clone()
        };
        // There is no `output_norm.weight` in this architecture at all: the
        // head mixer's own grouped norm is the last one in the model.
        let head = HcMixer::load(loaded, "output_hc", false)?;

        let mut kv_dims: Vec<usize> = Vec::new();
        let mut kv_owner = Vec::new();
        let mut recurrent_specs: Vec<RecurrentSpec> = Vec::new();
        let mut recurrent_owner = Vec::new();
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let t = LayerTensors { loaded, i };
            let mixer = if is_recr.get(i).copied().unwrap_or(false) {
                let cache_index = recurrent_specs.len();
                recurrent_specs.push(RecurrentSpec::delta_net(
                    dims.conv_channels(),
                    dims.ssm_d_conv,
                    dims.ssm_dt_rank,
                    dims.ssm_head_dim,
                ));
                Mixer::Recurrent(Recurrent::load(&t, &dims, cache_index, &mut fold)?)
            } else {
                let attn_slot = kv_dims.len();
                kv_dims.push(dims.n_head_kv * dims.head_dim);
                let key_slot = kv_dims.len();
                kv_dims.push(indexer_head_size);
                let ratio = compress_ratios.get(i).copied().unwrap_or(0) as usize;
                anyhow::ensure!(
                    ratio > 0,
                    "layer {i} is a full-attention layer with attention.compress_ratios[{i}] = 0"
                );
                Mixer::FullAttn {
                    attn: FullAttn::load(&t, attn_slot, &mut fold)?,
                    indexer: Indexer {
                        q_proj: t.matrix("indexer.q_proj.weight")?,
                        k_proj: t.matrix("indexer.k_proj.weight")?,
                        q_norm: t.vec("indexer.q_norm.weight")?,
                        k_norm: t.vec("indexer.k_norm.weight")?,
                        ratio,
                        cache_index: key_slot,
                    },
                }
            };

            let ple_layer = match (ple.as_ref(), ple_layers.contains(&i)) {
                (Some(p), true) => {
                    let kernel = loaded
                        .metadata_u64("ple.conv_kernel")
                        .context("missing ple.conv_kernel")?
                        as usize;
                    anyhow::ensure!(kernel > 0, "ple.conv_kernel must be nonzero");
                    let hc_dim = hc * dims.n_embd;
                    let raw = t.vec("ple_conv1d.weight")?;
                    anyhow::ensure!(
                        raw.len() == hc_dim * kernel,
                        "blk.{i}.ple_conv1d.weight is {} values, expected {hc_dim} channels of {kernel}",
                        raw.len()
                    );
                    let cache_index = recurrent_specs.len();
                    // A convolution and nothing else: `num_heads == 0`
                    // allocates the rolling history without a state matrix.
                    recurrent_specs.push(RecurrentSpec::delta_net(
                        hc_dim,
                        (kernel - 1) * p.hash.ngram_size + 1,
                        0,
                        0,
                    ));
                    Some(PleLayer {
                        key: t.matrix("ple_key.weight")?,
                        value: t.matrix("ple_value.weight")?,
                        norm_key: t.vec("ple_norm_key.weight")?,
                        norm_query: t.vec("ple_norm_query.weight")?,
                        norm_conv: t.vec("ple_norm_conv.weight")?,
                        conv1d: expand_dilated_kernel(&raw, hc_dim, kernel, p.hash.ngram_size),
                        cache_index,
                    })
                }
                _ => None,
            };

            kv_owner.resize(kv_dims.len(), i);
            recurrent_owner.resize(recurrent_specs.len(), i);
            layers.push(Qwen4ExpLayer {
                hc_attn: HcMixer::load(loaded, &format!("blk.{i}.hc_attn"), true)?,
                hc_ffn: HcMixer::load(loaded, &format!("blk.{i}.hc_ffn"), true)?,
                mixer,
                ple: ple_layer,
                // Its expert stacks — 256 experts a layer — cost more to send
                // to the card each pass than the host's K-quant GEMM costs to
                // run, at every prompt width measured.
                ffn: MoeFfn {
                    streamed_expert_gemm: false,
                    ..MoeFfn::load(&t, n_expert_used)?
                },
            });
        }
        fold.finish()?;

        Ok(Self {
            config: loaded.config.clone(),
            backend,
            dims,
            hc,
            indexer_head_size,
            indexer_n_head,
            indexer_top_k,
            tok_embeddings,
            output_weight,
            head,
            ple,
            layers,
            kv_dims,
            kv_owner,
            recurrent_specs,
            recurrent_owner,
        })
    }

    /// [`hc_mix`] against this model's own dimensions.
    fn hc_mix(
        &self,
        backend: &dyn Backend,
        mixer: &HcMixer,
        x: &[f32],
        n_tokens: usize,
    ) -> (Vec<f32>, Option<Vec<f32>>) {
        hc_mix(
            backend,
            self.dims.n_embd,
            self.hc,
            self.dims.rms_eps,
            mixer,
            x,
            n_tokens,
        )
    }

    /// [`hc_combine`] against this model's own dimensions.
    fn hc_combine(&self, x: &mut [f32], sub_out: &[f32], inject: &[f32], n_tokens: usize) {
        hc_combine(self.dims.n_embd, self.hc, x, sub_out, inject, n_tokens);
    }
}

/// The hyper-connection in-mix: normalizes the streams, gates them, and
/// collapses them to the one `[n_tokens, n_embd]` vector the sub-layer
/// reads. When the mixer has an injection projection, the `[n_tokens, hc]`
/// scatter weights [`hc_combine`] needs come back with it.
///
/// `x` is `[n_tokens, hc, n_embd]`, streams contiguous within a token.
///
/// A free function rather than a method because the draft head
/// ([`super::qwen4exp_mtp`]) is a block of this architecture without being
/// this architecture's model: it brackets its sub-layers with exactly these
/// mixers and holds none of the trunk they belong to.
#[allow(clippy::too_many_arguments)]
pub(super) fn hc_mix(
    backend: &dyn Backend,
    n_embd: usize,
    hc: usize,
    rms_eps: f32,
    mixer: &HcMixer,
    x: &[f32],
    n_tokens: usize,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let hc_dim = hc * n_embd;

    // Grouped RMSNorm: the norm is taken over one stream at a time, and
    // the gamma that follows spans all of them.
    let mut normed = vec![0f32; x.len()];
    per_token(&mut normed, hc_dim, n_tokens, |t, row| {
        let x_t = &x[t * hc_dim..(t + 1) * hc_dim];
        for (out, stream) in row.chunks_exact_mut(n_embd).zip(x_t.chunks_exact(n_embd)) {
            let scale = super::rms_norm_scale(super::row_mean_sq(stream), rms_eps);
            for (o, v) in out.iter_mut().zip(stream) {
                *o = *v * scale;
            }
        }
        tensor::mul_inplace(row, &mixer.norm);
    });

    // A prompt's rows: the rest of the mix on the device, so the streams
    // cross the bus once and only the collapsed rows come back.
    if n_tokens > 1
        && let (Some(merged), Some(_)) = (&mixer.down_inject, &mixer.inject)
        && crate::engine::env::flag_on_unless_disabled("ORANGU_HC_PREFILL_DEVICE")
        && let Some(vulkan) = backend.as_wgpu_on(merged.device())
        && let Some((mixed, inject)) =
            vulkan.hc_mix_prefill(&normed, n_tokens, hc, merged, &mixer.up)
    {
        return (mixed, Some(inject));
    }

    // `down` and `inject` over the same input: one matmul when the file
    // keeps them as one tensor, split per token after.
    let (mut low, inject) = match (&mixer.down_inject, &mixer.inject) {
        (Some(merged), Some(inject_w)) => {
            let both = super::matmul_host_fallback(backend, &normed, n_tokens, merged);
            let (low_rank, n_inject) = (mixer.down.out_dim, inject_w.out_dim);
            let mut low = Vec::with_capacity(n_tokens * low_rank);
            let mut inject = Vec::with_capacity(n_tokens * n_inject);
            for row in both.chunks_exact(merged.out_dim) {
                low.extend_from_slice(&row[..low_rank]);
                inject.extend_from_slice(&row[low_rank..]);
            }
            (low, Some(inject))
        }
        _ => (
            super::matmul_host_fallback(backend, &normed, n_tokens, &mixer.down),
            mixer
                .inject
                .as_ref()
                .map(|w| super::matmul_host_fallback(backend, &normed, n_tokens, w)),
        ),
    };
    let inv_hc = 1.0 / hc as f32;
    for v in low.iter_mut() {
        *v = tensor::silu(*v * inv_hc);
    }
    let mut gate = super::matmul_host_fallback(backend, &low, n_tokens, &mixer.up);
    per_token(&mut gate, hc_dim, n_tokens, |t, row| {
        for v in row.iter_mut() {
            *v = tensor::sigmoid(*v);
        }
        tensor::mul_inplace(row, &normed[t * hc_dim..(t + 1) * hc_dim]);
    });
    let gated = gate;

    // Collapse the streams by their mean.
    let mut mixed = vec![0f32; n_tokens * n_embd];
    per_token(&mut mixed, n_embd, n_tokens, |t, dst| {
        for c in 0..hc {
            let src = &gated[(t * hc + c) * n_embd..(t * hc + c + 1) * n_embd];
            tensor::axpy_inplace(dst, src, inv_hc);
        }
    });

    (mixed, inject)
}

/// The hyper-connection out-mix: adds this sub-layer's output back into
/// every stream, weighted per stream.
///
/// `2 * sigmoid(inject / hc)` centres the weights on 1, so an untrained
/// injection matrix reproduces the plain residual add this replaces.
pub(super) fn hc_combine(
    n_embd: usize,
    hc: usize,
    x: &mut [f32],
    sub_out: &[f32],
    inject: &[f32],
    n_tokens: usize,
) {
    let hc_dim = hc * n_embd;
    per_token(&mut x[..n_tokens * hc_dim], hc_dim, n_tokens, |t, x_t| {
        let out_t = &sub_out[t * n_embd..(t + 1) * n_embd];
        for c in 0..hc {
            let w = hc_scatter_weight(inject[t * hc + c], hc);
            tensor::axpy_inplace(&mut x_t[c * n_embd..(c + 1) * n_embd], out_t, w);
        }
    });
}

/// Runs `f(t, row)` over each token's `width`-long row of `buf`: in order
/// for one token, a fan-out over the tokens for a prompt. The mixers'
/// elementwise work is per token, so both orders compute the same values.
fn per_token(
    buf: &mut [f32],
    width: usize,
    n_tokens: usize,
    f: impl Fn(usize, &mut [f32]) + Sync + Send,
) {
    debug_assert_eq!(buf.len(), n_tokens * width);
    if n_tokens == 1 {
        f(0, buf);
    } else {
        buf.par_chunks_mut(width)
            .enumerate()
            .for_each(|(t, row)| f(t, row));
    }
}

impl Qwen4ExpModel {
    /// Which cached positions each token of this batch may attend, or
    /// `None` when every one of them can see everything it could anyway.
    ///
    /// The indexer's raw keys for this batch are cached here, as they must
    /// be before any of its queries can score the block they complete.
    fn indexer_selection(
        &self,
        backend: &dyn Backend,
        indexer: &Indexer,
        cache: &mut KvCache,
        cur: &[f32],
        n_tokens: usize,
        start_pos: usize,
    ) -> Option<Vec<Vec<usize>>> {
        let dim = self.indexer_head_size;
        let n_head = self.indexer_n_head;
        let ratio = indexer.ratio;
        let eps = self.dims.rms_eps;
        let rope_dim = self.dims.rope_dim;
        let rope_base = self.dims.rope_freq_base;

        let keys = backend.matmul(cur, n_tokens, &indexer.k_proj);
        {
            let slot = &mut cache.layers[indexer.cache_index];
            for t in 0..n_tokens {
                let row = &keys[t * dim..(t + 1) * dim];
                slot.push(row, row);
            }
        }

        let n_pos = start_pos + n_tokens;
        // The widest key set the layer will ever gather. Below it the top-k
        // is every visible position, and the mask it would produce is the
        // causal mask the attention applies anyway — so the batch skips the
        // indexer outright and takes the dense (GPU-capable) path.
        let width = self.indexer_top_k + ratio - 1;
        if n_pos <= width {
            return None;
        }

        // One block key per *complete* block of `ratio` positions: the mean
        // of its members' raw keys, then normed, then rotated at the
        // block's own first position. Kept beside the raw keys and built
        // only for the blocks completed since the last call; every query
        // below reads a prefix of them. The slot cuts them back with the
        // keys, so a rollback or a reused prefix never reads a block built
        // from positions it no longer holds.
        let n_blocks = n_pos / ratio;
        let blocks =
            cache.layers[indexer.cache_index].derived_rows(ratio, dim, n_blocks, |slot, b, dst| {
                dst.fill(0.0);
                for p in b * ratio..(b + 1) * ratio {
                    tensor::axpy_inplace(dst, slot.key_at(p, 0, dim), 1.0 / ratio as f32);
                }
                tensor::rmsnorm_inplace(dst, &indexer.k_norm, 1, dim, eps);
                tensor::rope_apply_inplace(dst, 1, dim, rope_dim, b * ratio, rope_base);
            });

        let mut queries = backend.matmul(cur, n_tokens, &indexer.q_proj);
        tensor::rmsnorm_inplace(&mut queries, &indexer.q_norm, n_tokens * n_head, dim, eps);
        for t in 0..n_tokens {
            tensor::rope_apply_inplace(
                &mut queries[t * n_head * dim..(t + 1) * n_head * dim],
                n_head,
                dim,
                rope_dim,
                start_pos + t,
                rope_base,
            );
        }

        Some(
            (0..n_tokens)
                .into_par_iter()
                .map(|t| {
                    let pos = start_pos + t;
                    let visible = pos + 1;
                    if visible <= width {
                        return (0..visible).collect();
                    }
                    // The incomplete block at the end is always attended,
                    // which is what lands the cut on a block boundary.
                    let scored = visible / ratio;
                    let q_t = &queries[t * n_head * dim..(t + 1) * n_head * dim];
                    // Parallel over blocks, not just over tokens: a decode
                    // step is one token and thousands of blocks.
                    let block_scores: Vec<f32> = (0..scored)
                        .into_par_iter()
                        .map(|b| {
                            let key = &blocks[b * dim..(b + 1) * dim];
                            (0..n_head)
                                .map(|h| tensor::dot(&q_t[h * dim..(h + 1) * dim], key).max(0.0))
                                .sum()
                        })
                        .collect();
                    select_positions(&block_scores, visible, ratio, width)
                })
                .collect(),
        )
    }

    /// The per-layer embedding injection: gathers each token's n-gram hash
    /// rows, gates a value against the residual streams, runs the dilated
    /// causal convolution over the result, and adds both back.
    fn forward_ple(
        &self,
        backend: &dyn Backend,
        ple: &Ple,
        layer: &PleLayer,
        cache: &mut KvCache,
        x: &mut [f32],
        rows: &[usize],
    ) {
        let n_embd = self.dims.n_embd;
        let hc = self.hc;
        let hc_dim = hc * n_embd;
        let eps = self.dims.rms_eps;
        let n_tokens = rows.len() / ple.hash.n_heads;

        let embd = ple.gather(rows, n_tokens);

        let key = super::matmul_host_fallback(backend, &embd, n_tokens, &layer.key);
        let value = super::matmul_host_fallback(backend, &embd, n_tokens, &layer.value);

        // Both norms are grouped over one stream with a gamma spanning all
        // of them, exactly as in `hc_mix`.
        let grouped_norm = |src: &[f32], w: &[f32]| -> Vec<f32> {
            let mut out = Vec::new();
            super::rms_norm_rows_into(&mut out, src, n_embd, eps);
            for row in out.chunks_mut(hc_dim) {
                tensor::mul_inplace(row, w);
            }
            out
        };
        let key = grouped_norm(&key, &layer.norm_key);
        let query = grouped_norm(x, &layer.norm_query);

        // A per-stream dot product, then a signed square root before the
        // sigmoid.
        let scale = 1.0 / (n_embd as f32).sqrt();
        let mut gated = vec![0f32; n_tokens * hc_dim];
        for t in 0..n_tokens {
            for c in 0..hc {
                let at = (t * hc + c) * n_embd;
                let s = tensor::dot(&key[at..at + n_embd], &query[at..at + n_embd]) * scale;
                let gate = ple_gate(s);
                let dst = &mut gated[at..at + n_embd];
                for (o, &v) in dst.iter_mut().zip(&value[t * n_embd..(t + 1) * n_embd]) {
                    *o = v * gate;
                }
            }
        }

        let normed = grouped_norm(&gated, &layer.norm_conv);
        let state = &mut cache.recurrent[layer.cache_index];
        for t in 0..n_tokens {
            let mut conv = state.conv_step(&normed[t * hc_dim..(t + 1) * hc_dim], &layer.conv1d);
            for (o, (&g, c)) in x[t * hc_dim..(t + 1) * hc_dim].iter_mut().zip(
                gated[t * hc_dim..(t + 1) * hc_dim]
                    .iter()
                    .zip(conv.iter_mut()),
            ) {
                *o += g + tensor::silu(*c);
            }
            // The last row's history is the pass's own result.
            if t + 1 < n_tokens {
                state.keep_row();
            }
        }
    }
}

impl ModelForward for Qwen4ExpModel {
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
        KvCache::new_mixed(capacity, &self.kv_dims, &self.recurrent_specs)
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>> {
        let _clock = self.hold_clock();
        let x = self.trunk(cache, tokens, start_pos, slot_id)?;
        Ok(scope(Stage::Head, || {
            self.last_logits(self.backend.as_ref(), &x, tokens.len())
        }))
    }

    /// The streams pass between nodes whole, every slot and convolution
    /// history belongs to the one layer that writes it, and each node keeps
    /// the token history its own embedding layers hash.
    fn supports_layer_split(&self) -> bool {
        true
    }

    fn stream_width(&self, _at: usize) -> usize {
        self.hc * self.dims.n_embd
    }

    fn new_kv_cache_for_layers(&self, layers: std::ops::Range<usize>, capacity: usize) -> KvCache {
        let dims: Vec<usize> = self
            .kv_dims
            .iter()
            .zip(&self.kv_owner)
            .map(|(&dim, il)| if layers.contains(il) { dim } else { 0 })
            .collect();
        let specs: Vec<RecurrentSpec> = self
            .recurrent_specs
            .iter()
            .zip(&self.recurrent_owner)
            .map(|(&spec, il)| {
                if layers.contains(il) {
                    spec
                } else {
                    RecurrentSpec::delta_net(0, 0, 0, 0)
                }
            })
            .collect();
        KvCache::new_mixed(capacity, &dims, &specs)
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.token_embeddings(tokens)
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
        let end = layers.end.min(self.layers.len());
        let hashes = self.layers[layers.start.min(end)..end]
            .iter()
            .any(|l| l.ple.is_some());
        let ple_rows = if hashes {
            self.ple_rows(cache, tokens)
        } else {
            Vec::new()
        };
        self.run_range(
            cache,
            &mut hidden,
            &ple_rows,
            tokens.len(),
            start_pos,
            0,
            layers,
        );
        if hashes {
            self.push_recent_tokens(cache, tokens);
        }
        Ok(hidden)
    }

    /// The head mixer's collapse, the model's last normalization.
    fn final_norm(&self, hidden: Vec<f32>, n_rows: usize) -> Result<Vec<f32>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == n_rows * width,
            "hidden state holds {} values, expected {n_rows} rows of {width}",
            hidden.len()
        );
        Ok(self
            .hc_mix(self.backend.as_ref(), &self.head, &hidden, n_rows)
            .0)
    }

    fn head(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == n_rows * width,
            "hidden state holds {} values, expected {n_rows} rows of {width}",
            hidden.len()
        );
        Ok(self.all_logits(self.backend.as_ref(), hidden, n_rows))
    }

    /// The trunk's own multi-position path — the whole of [`Self::forward`]
    /// already runs several positions at once, so this is that pass with
    /// every position's logits read out instead of the last one's.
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
        let _clock = self.hold_clock();
        let x = self.trunk(cache, tokens, start_pos, slot_id)?;
        Ok(self.all_logits(self.backend.as_ref(), &x, tokens.len()))
    }

    /// Every layer's FFN runs on the host's turn of the step, so a batch is
    /// the host layer loop with each row's mixers on its own cache.
    fn batches_decode(&self) -> bool {
        true
    }

    /// One decode step for several sequences ([`Self::trunk_rows`]) and one
    /// vocabulary projection for every row.
    fn forward_decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        if rows.len() < 2 || tokens.len() != rows.len() {
            return Ok(None);
        }
        let _clock = self.hold_clock();
        let x = self.trunk_rows(rows, tokens)?;
        Ok(Some(self.all_logits(
            &crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true),
            &x,
            tokens.len(),
        )))
    }

    /// A verify runs every recurrent layer over its rows as one device
    /// submission, keeping the state behind each row for a rollback
    /// (`RecurrentLayer::forward_verify_rows`), so it costs little more than
    /// a step beyond the routed experts its rows add.
    fn head_verify_pays(&self) -> bool {
        true
    }

    /// One: each further row adds its own routed experts on the host, and
    /// a second drafted token is accepted too rarely to pay for them on
    /// short contexts.
    fn head_draft_tokens(&self) -> Option<usize> {
        Some(1)
    }

    fn mtp_state_width(&self) -> Option<usize> {
        Some(self.hc * self.dims.n_embd)
    }

    fn forward_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _clock = self.hold_clock();
        let x = self.trunk(cache, tokens, start_pos, slot_id)?;
        let logits = scope(Stage::Head, || {
            self.last_logits(self.backend.as_ref(), &x, tokens.len())
        });
        Ok((logits, x))
    }

    fn forward_all_logits_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let _clock = self.hold_clock();
        let x = self.trunk(cache, tokens, start_pos, slot_id)?;
        let logits = self.all_logits(self.backend.as_ref(), &x, tokens.len());
        Ok((logits, x))
    }

    fn load_mtp_head(
        &self,
        loaded: &LoadedModel,
        backend: &Arc<dyn Backend>,
    ) -> Result<Arc<dyn super::MtpHead>> {
        Ok(Arc::new(super::qwen4exp_mtp::Qwen4ExpMtpHead::load(
            loaded,
            backend.clone(),
            self,
        )?))
    }

    fn forward_hidden_states(&self, _tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::bail!("embeddings are not yet supported for Qwen4-preview models")
    }
}

impl Qwen4ExpModel {
    /// The trunk alone: `[n_tokens, hc, n_embd]`, streams contiguous within
    /// a token, with every layer's key/value appended to `cache`.
    ///
    /// This is the whole forward pass bar the head mixer and the output
    /// projection, and it is separate from them because *this* is what a
    /// multi-token-prediction draft head reads. There is no `output_norm` in
    /// this architecture, so the wide residual leaving the last block is the
    /// model's last un-collapsed state and the row an MTP head is trained
    /// against — see [`super::qwen4exp_mtp`].
    fn trunk(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot: usize,
    ) -> Result<Vec<f32>> {
        let split = self.pipeline_split(cache, tokens.len());
        self.trunk_split(cache, tokens, start_pos, slot, split)
    }

    /// [`Self::trunk`] with the prompt split at `split` for
    /// [`Self::trunk_pipelined`], or run in order on `None`.
    fn trunk_split(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot: usize,
        split: Option<usize>,
    ) -> Result<Vec<f32>> {
        let mut x = self.token_embeddings(tokens)?;
        let ple_rows = self.ple_rows(cache, tokens);
        match split {
            Some(split) => self.trunk_pipelined(cache, &mut x, &ple_rows, split, start_pos, slot),
            None => self.run_range(
                cache,
                &mut x,
                &ple_rows,
                tokens.len(),
                start_pos,
                slot,
                0..self.layers.len(),
            ),
        }
        self.push_recent_tokens(cache, tokens);
        Ok(x)
    }

    /// The wide residual entering layer 0: `hc` identical copies of each
    /// token's embedding.
    fn token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_embd = self.dims.n_embd;
        let hc = self.hc;
        let mut x = vec![0f32; tokens.len() * hc * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            let embd = self.tok_embeddings.row(tok);
            for c in 0..hc {
                let at = (t * hc + c) * n_embd;
                x[at..at + n_embd].copy_from_slice(&embd);
            }
        }
        Ok(x)
    }

    /// The per-layer embedding's table rows hang on the tokens alone, and on
    /// the history before this batch: one set serves every layer.
    fn ple_rows(&self, cache: &KvCache, tokens: &[u32]) -> Vec<usize> {
        self.ple
            .as_ref()
            .map(|ple| ple.hash.rows(tokens, &cache.recent_tokens))
            .unwrap_or_default()
    }

    /// The pass's ids join the history the n-gram hash looks back into,
    /// once every layer that reads it has run.
    fn push_recent_tokens(&self, cache: &mut KvCache, tokens: &[u32]) {
        if let Some(ple) = self.ple.as_ref() {
            for &tok in tokens {
                cache.push_recent_token(tok, ple.hash.lookback());
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_range(
        &self,
        cache: &mut KvCache,
        x: &mut [f32],
        ple_rows: &[usize],
        n_tokens: usize,
        start_pos: usize,
        slot: usize,
        layers: std::ops::Range<usize>,
    ) {
        let backend = self.backend.as_ref();
        let end = layers.end.min(self.layers.len());
        for (il, layer) in self.layers.iter().enumerate().take(end).skip(layers.start) {
            let (cur, inject) = self.layer_chain(
                backend, layer, cache, x, ple_rows, n_tokens, start_pos, slot,
            );
            self.layer_ffn(backend, il, layer, x, &cur, &inject, n_tokens);
        }
    }

    /// Holds the card's clock up for one pass of any width. Every pass, a
    /// prompt's included, alternates between the host's stream mixes and
    /// routed experts and the card's layer steps, which leaves the card idle
    /// long enough to drop its clock between them; the hold is asked for as
    /// a one-token step for that reason. Holds do not nest: one per pass.
    fn hold_clock(&self) -> Option<super::ClockHoldGuard<'_>> {
        super::hold_clock_for_step(self.backend.as_ref(), 1)
    }

    /// Where a prompt is split in two for [`Self::trunk_pipelined`], or
    /// `None` to run it in order: a prompt short of [`PIPELINE_MIN_TOKENS`],
    /// a model with no device to wait on, a pass keeping its recurrent rows
    /// (a verify), or `ORANGU_PREFILL_PIPELINE=0`.
    fn pipeline_split(&self, cache: &KvCache, n_tokens: usize) -> Option<usize> {
        (n_tokens >= PIPELINE_MIN_TOKENS
            && self.backend.as_wgpu().is_some()
            && !cache.recurrent.iter().any(|s| s.keeps_rows())
            && prefill_pipeline())
        .then_some(n_tokens / 2)
    }

    /// The part of a layer that runs in token order: the per-layer
    /// embedding, the attention or recurrent mixer between its stream mixes,
    /// and the FFN's in-mix. Returns the FFN's input rows and its injection
    /// weights. `x` holds this call's `n_tokens` rows from `start_pos`, and
    /// `ple_rows` their table rows.
    #[allow(clippy::too_many_arguments)]
    fn layer_chain(
        &self,
        backend: &dyn Backend,
        layer: &Qwen4ExpLayer,
        cache: &mut KvCache,
        x: &mut [f32],
        ple_rows: &[usize],
        n_tokens: usize,
        start_pos: usize,
        slot: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        if let (Some(ple), Some(layer_ple)) = (self.ple.as_ref(), layer.ple.as_ref()) {
            scope(Stage::Ple, || {
                self.forward_ple(backend, ple, layer_ple, cache, x, ple_rows)
            });
        }

        let (cur, inject) = scope(Stage::HcMix, || {
            self.hc_mix(backend, &layer.hc_attn, x, n_tokens)
        });
        let inject = inject.expect("a per-layer mixer always carries its injection weights");
        let sub_out = match &layer.mixer {
            Mixer::FullAttn { attn, indexer } => {
                let selection = scope(Stage::Indexer, || {
                    self.indexer_selection(backend, indexer, cache, &cur, n_tokens, start_pos)
                });
                attn.forward(
                    backend,
                    &self.dims,
                    cache,
                    &cur,
                    n_tokens,
                    start_pos,
                    selection.as_deref(),
                    slot,
                )
            }
            Mixer::Recurrent(recurrent) => recurrent
                .forward_verify_rows(
                    backend,
                    &self.dims,
                    cache,
                    &cur,
                    n_tokens,
                    OutputGate::Sigmoid,
                    slot,
                )
                .unwrap_or_else(|| {
                    recurrent.forward(
                        backend,
                        &self.dims,
                        cache,
                        &cur,
                        n_tokens,
                        OutputGate::Sigmoid,
                        slot,
                    )
                }),
        };
        scope(Stage::HcMix, || {
            self.hc_combine(x, &sub_out, &inject, n_tokens)
        });

        let (cur, inject) = scope(Stage::HcMix, || {
            self.hc_mix(backend, &layer.hc_ffn, x, n_tokens)
        });
        let inject = inject.expect("a per-layer mixer always carries its injection weights");
        (cur, inject)
    }

    /// The part of layer `il` every token runs on its own: the FFN over
    /// [`Self::layer_chain`]'s rows, added back into the streams. It reads
    /// and writes `x` alone, never the cache.
    #[allow(clippy::too_many_arguments)]
    fn layer_ffn(
        &self,
        backend: &dyn Backend,
        il: usize,
        layer: &Qwen4ExpLayer,
        x: &mut [f32],
        cur: &[f32],
        inject: &[f32],
        n_tokens: usize,
    ) {
        let ffn_out = {
            use qwen_hybrid::HybridFfn as _;
            layer
                .ffn
                .forward(backend, self.dims.n_embd, cur, n_tokens, il)
        };
        scope(Stage::HcMix, || {
            self.hc_combine(x, &ffn_out, inject, n_tokens)
        });
    }

    /// [`Self::trunk`]'s layers over a prompt split at `split` into halves
    /// `a` and `b`, with the device's work for one half overlapping the
    /// host's for the other.
    ///
    /// A layer's chain ([`Self::layer_chain`]) waits on the device for most
    /// of its time — the stream mixes, the projections around the mixer —
    /// while its FFN ([`Self::layer_ffn`]) is mostly the routed experts on
    /// the host. So while the host runs `a`'s FFN, `b`'s chain runs on a
    /// thread of its own, and while it runs `b`'s FFN, `a`'s chain for the
    /// next layer does.
    ///
    /// Every value is the one the in-order trunk computes: each token's FFN
    /// reads only that token's rows, and a layer's chain for `a` — which
    /// writes that layer's cache rows and recurrent state — always completes
    /// before the chain for `b` that reads them starts.
    fn trunk_pipelined(
        &self,
        cache: &mut KvCache,
        x: &mut [f32],
        ple_rows: &[usize],
        split: usize,
        start_pos: usize,
        slot: usize,
    ) {
        let backend = self.backend.as_ref();
        let hc_dim = self.hc * self.dims.n_embd;
        let n_tokens = x.len() / hc_dim;
        let (n_a, n_b) = (split, n_tokens - split);
        let heads = self.ple.as_ref().map_or(0, |ple| ple.hash.n_heads);
        let (rows_a, rows_b) = ple_rows.split_at((n_a * heads).min(ple_rows.len()));
        let (x_a, x_b) = x.split_at_mut(n_a * hc_dim);
        let n_layers = self.layers.len();

        let chain_a = |cache: &mut KvCache, x_a: &mut [f32], il: usize| {
            self.layer_chain(
                backend,
                &self.layers[il],
                cache,
                x_a,
                rows_a,
                n_a,
                start_pos,
                slot,
            )
        };
        let chain_b = |cache: &mut KvCache, x_b: &mut [f32], il: usize| {
            self.layer_chain(
                backend,
                &self.layers[il],
                cache,
                x_b,
                rows_b,
                n_b,
                start_pos + n_a,
                slot,
            )
        };

        let mut next_a = Some(chain_a(cache, x_a, 0));
        for il in 0..n_layers {
            let layer = &self.layers[il];
            let (cur_a, inject_a) = next_a.take().expect("a's chain runs ahead of its FFN");
            let (cur_b, inject_b) = std::thread::scope(|s| {
                let b = s.spawn(|| chain_b(cache, x_b, il));
                self.layer_ffn(backend, il, layer, x_a, &cur_a, &inject_a, n_a);
                b.join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
            });
            next_a = std::thread::scope(|s| {
                let a = (il + 1 < n_layers).then(|| s.spawn(|| chain_a(cache, x_a, il + 1)));
                self.layer_ffn(backend, il, layer, x_b, &cur_b, &inject_b, n_b);
                a.map(|a| {
                    a.join()
                        .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                })
            });
        }
    }

    /// [`Self::trunk`] for one token in each of a batch's rows: each row's
    /// embedding injection, indexer and attention or recurrent mixer on its
    /// own cache and slot as its solo step would, and each layer's stream
    /// mixes and FFN once over every row.
    fn trunk_rows(&self, rows: &mut [super::DecodeRow<'_>], tokens: &[u32]) -> Result<Vec<f32>> {
        let n_rows = rows.len();
        let decode = crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true);
        let backend: &dyn Backend = &decode;
        let n_embd = self.dims.n_embd;
        let hc_dim = self.hc * n_embd;

        let mut x = vec![0f32; n_rows * hc_dim];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            let embd = self.tok_embeddings.row(tok);
            for c in 0..self.hc {
                let at = (t * self.hc + c) * n_embd;
                x[at..at + n_embd].copy_from_slice(&embd);
            }
        }

        for (il, layer) in self.layers.iter().enumerate() {
            if let (Some(ple), Some(layer_ple)) = (self.ple.as_ref(), layer.ple.as_ref()) {
                for ((row, x), tok) in rows.iter_mut().zip(x.chunks_exact_mut(hc_dim)).zip(tokens) {
                    let table_rows = ple
                        .hash
                        .rows(std::slice::from_ref(tok), &row.cache.recent_tokens);
                    self.forward_ple(backend, ple, layer_ple, row.cache, x, &table_rows);
                }
            }

            let (cur, inject) = scope(Stage::HcMix, || {
                self.hc_mix(backend, &layer.hc_attn, &x, n_rows)
            });
            let inject = inject.expect("a per-layer mixer always carries its injection weights");
            let mut sub_out = Vec::with_capacity(n_rows * n_embd);
            for (row, cur) in rows.iter_mut().zip(cur.chunks_exact(n_embd)) {
                sub_out.extend(match &layer.mixer {
                    Mixer::FullAttn { attn, indexer } => {
                        let selection = scope(Stage::Indexer, || {
                            self.indexer_selection(backend, indexer, row.cache, cur, 1, row.pos)
                        });
                        attn.forward(
                            backend,
                            &self.dims,
                            row.cache,
                            cur,
                            1,
                            row.pos,
                            selection.as_deref(),
                            row.slot,
                        )
                    }
                    Mixer::Recurrent(recurrent) => recurrent.forward(
                        backend,
                        &self.dims,
                        row.cache,
                        cur,
                        1,
                        OutputGate::Sigmoid,
                        row.slot,
                    ),
                });
            }
            scope(Stage::HcMix, || {
                self.hc_combine(&mut x, &sub_out, &inject, n_rows)
            });

            let (cur, inject) = scope(Stage::HcMix, || {
                self.hc_mix(backend, &layer.hc_ffn, &x, n_rows)
            });
            let inject = inject.expect("a per-layer mixer always carries its injection weights");
            let ffn_out = {
                use qwen_hybrid::HybridFfn as _;
                layer.ffn.forward(backend, n_embd, &cur, n_rows, il)
            };
            scope(Stage::HcMix, || {
                self.hc_combine(&mut x, &ffn_out, &inject, n_rows)
            });
        }

        if let Some(ple) = self.ple.as_ref() {
            for (row, &tok) in rows.iter_mut().zip(tokens) {
                row.cache.push_recent_token(tok, ple.hash.lookback());
            }
        }
        Ok(x)
    }

    /// The last position's logits from the trunk's output.
    ///
    /// The head mixer is per token, so only that token's streams are
    /// collapsed — a prefill chunk of hundreds of positions would otherwise
    /// pay a `[n_vocab]` projection per position for one row anybody reads.
    fn last_logits(&self, backend: &dyn Backend, x: &[f32], n_tokens: usize) -> Vec<f32> {
        let hc_dim = self.hc * self.dims.n_embd;
        let last = &x[(n_tokens - 1) * hc_dim..];
        let (out, _) = self.hc_mix(backend, &self.head, last, 1);
        backend.matmul(&out, 1, &self.output_weight)
    }

    /// Every position's logits, one row per input token — what speculative
    /// decoding's verify step checks each drafted token against.
    fn all_logits(&self, backend: &dyn Backend, x: &[f32], n_tokens: usize) -> Vec<Vec<f32>> {
        let (out, _) = self.hc_mix(backend, &self.head, x, n_tokens);
        let logits = backend.matmul(&out, n_tokens, &self.output_weight);
        logits
            .chunks(self.config.n_vocab)
            .map(<[f32]>::to_vec)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mixers fan their elementwise work out over a prompt's tokens. Each
    /// value is the same per-token arithmetic the in-order form computes, so
    /// both must agree bit for bit — the in-order form is spelt out here.
    #[test]
    fn the_per_token_fan_out_mixers_are_the_in_order_mixers_exactly() {
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::test_quant_matrix;
        use crate::engine::quant::GGML_TYPE_Q8_0;

        let (n_embd, hc, low_rank, n_tokens) = (64usize, 4usize, 32usize, 7usize);
        let hc_dim = hc * n_embd;
        let values = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 + seed) * 0.173).sin() * 0.5)
                .collect()
        };
        let merged_bytes = crate::quantize::encode(
            GGML_TYPE_Q8_0,
            &values((low_rank + hc) * hc_dim, 1.0),
            hc_dim,
        );
        let merged = test_quant_matrix(&merged_bytes, GGML_TYPE_Q8_0, hc_dim, low_rank + hc);
        let up_bytes =
            crate::quantize::encode(GGML_TYPE_Q8_0, &values(hc_dim * low_rank, 2.0), low_rank);
        let up = test_quant_matrix(&up_bytes, GGML_TYPE_Q8_0, low_rank, hc_dim);
        let norm: Vec<f32> = values(hc_dim, 3.0).iter().map(|v| v + 1.0).collect();
        let mixer = HcMixer {
            norm: norm.clone(),
            down: merged.rows(0, low_rank),
            up: up.clone(),
            inject: Some(merged.rows(low_rank, hc)),
            down_inject: None,
        };
        let x = values(n_tokens * hc_dim, 5.0);
        let eps = 1e-6;

        // The in-order mix.
        let mut normed = Vec::new();
        crate::engine::arch::rms_norm_rows_into(&mut normed, &x, n_embd, eps);
        for row in normed.chunks_mut(hc_dim) {
            tensor::mul_inplace(row, &norm);
        }
        let inv_hc = 1.0 / hc as f32;
        let mut low = CpuBackend.matmul(&normed, n_tokens, &mixer.down);
        for v in low.iter_mut() {
            *v = tensor::silu(*v * inv_hc);
        }
        let inject = CpuBackend.matmul(&normed, n_tokens, mixer.inject.as_ref().unwrap());
        let mut gate = CpuBackend.matmul(&low, n_tokens, &up);
        for v in gate.iter_mut() {
            *v = tensor::sigmoid(*v);
        }
        tensor::mul_inplace(&mut gate, &normed);
        let mut mixed = vec![0f32; n_tokens * n_embd];
        for (t, dst) in mixed.chunks_mut(n_embd).enumerate() {
            for c in 0..hc {
                tensor::axpy_inplace(
                    dst,
                    &gate[(t * hc + c) * n_embd..(t * hc + c + 1) * n_embd],
                    inv_hc,
                );
            }
        }

        let (got_mixed, got_inject) = hc_mix(&CpuBackend, n_embd, hc, eps, &mixer, &x, n_tokens);
        assert_eq!(got_mixed, mixed);
        assert_eq!(got_inject.as_deref(), Some(inject.as_slice()));

        // The in-order combine.
        let sub_out = values(n_tokens * n_embd, 6.0);
        let mut want = x.clone();
        for t in 0..n_tokens {
            for c in 0..hc {
                let w = hc_scatter_weight(inject[t * hc + c], hc);
                tensor::axpy_inplace(
                    &mut want[(t * hc + c) * n_embd..(t * hc + c + 1) * n_embd],
                    &sub_out[t * n_embd..(t + 1) * n_embd],
                    w,
                );
            }
        }
        let mut got = x.clone();
        hc_combine(n_embd, hc, &mut got, &sub_out, &inject, n_tokens);
        assert_eq!(got, want);
    }

    /// The in-mix reads `down` and `inject` from one merged matmul when the
    /// file stores them as one tensor. Each output row is still that row's
    /// own dot against the same quantized input, so the mixed stream and the
    /// injection weights must equal the two-view form's bit for bit — at a
    /// decode step and at prompt widths that take the tiled GEMMs.
    #[test]
    fn a_merged_down_inject_mix_is_the_two_view_mix_exactly() {
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::test_quant_matrix;
        use crate::engine::quant::GGML_TYPE_Q8_0;

        let (n_embd, hc, low_rank) = (64usize, 4usize, 32usize);
        let hc_dim = hc * n_embd;
        let values = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 + seed) * 0.173).sin() * 0.5)
                .collect()
        };
        let merged_bytes = crate::quantize::encode(
            GGML_TYPE_Q8_0,
            &values((low_rank + hc) * hc_dim, 1.0),
            hc_dim,
        );
        let merged = test_quant_matrix(&merged_bytes, GGML_TYPE_Q8_0, hc_dim, low_rank + hc);
        let up_bytes =
            crate::quantize::encode(GGML_TYPE_Q8_0, &values(hc_dim * low_rank, 2.0), low_rank);
        let up = test_quant_matrix(&up_bytes, GGML_TYPE_Q8_0, low_rank, hc_dim);
        let norm = values(hc_dim, 3.0)
            .iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let split = HcMixer {
            norm: norm.clone(),
            down: merged.rows(0, low_rank),
            up: up.clone(),
            inject: Some(merged.rows(low_rank, hc)),
            down_inject: None,
        };
        let fused = HcMixer {
            norm,
            down: merged.rows(0, low_rank),
            up,
            inject: Some(merged.rows(low_rank, hc)),
            down_inject: Some(merged),
        };
        for n_tokens in [1usize, 3, 40] {
            let x = values(n_tokens * hc_dim, 4.0 + n_tokens as f32);
            let want = hc_mix(&CpuBackend, n_embd, hc, 1e-6, &split, &x, n_tokens);
            let got = hc_mix(&CpuBackend, n_embd, hc, 1e-6, &fused, &x, n_tokens);
            assert_eq!(got.0, want.0, "{n_tokens} tokens: mixed stream");
            assert_eq!(got.1, want.1, "{n_tokens} tokens: injection weights");
            assert_eq!(got.1.as_ref().map(Vec::len), Some(n_tokens * hc));
        }
    }

    /// The dilation has to end up *in the kernel*, because the stepper that
    /// consumes it has no notion of one. Reading the taps back at the wrong
    /// stride is not a crash and not obviously wrong output — it is a
    /// convolution over the wrong three predecessors — so the placement is
    /// asserted rather than assumed.
    #[test]
    fn a_dilated_kernel_places_its_taps_at_the_dilation_stride() {
        // Two channels, four taps, dilation 3 => nine zeros' worth of
        // reach, ten taps total.
        let w = vec![1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let out = expand_dilated_kernel(&w, 2, 4, 3);
        assert_eq!(out.len(), 2 * 10);
        // `conv_step`'s last tap is the current token, and the current
        // token is the *last* tap of the original kernel.
        assert_eq!(
            &out[..10],
            &[1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0, 4.0]
        );
        assert_eq!(
            &out[10..],
            &[10.0, 0.0, 0.0, 20.0, 0.0, 0.0, 30.0, 0.0, 0.0, 40.0]
        );
    }

    /// A dilation of 1 is the undilated kernel unchanged — the property
    /// that makes this a re-layout rather than a reinterpretation.
    #[test]
    fn an_undilated_kernel_is_copied_verbatim() {
        let w = vec![1.0, 2.0, 3.0];
        assert_eq!(expand_dilated_kernel(&w, 1, 3, 1), w);
    }

    /// An untrained (all-zero) injection projection has to reproduce the
    /// plain residual add the hyper-connection generalizes. If the factor
    /// of two were dropped the whole model would run at half residual gain,
    /// which converges to fluent, wrong output rather than to an error.
    #[test]
    fn a_zero_injection_scatters_the_plain_residual_add() {
        for hc in [1usize, 2, 4] {
            assert!((hc_scatter_weight(0.0, hc) - 1.0).abs() < 1e-6);
        }
    }

    /// The gate is odd about zero and squashed into (0, 1) — a sign error
    /// in the signed square root would flip which per-layer embeddings are
    /// let through.
    #[test]
    fn the_ple_gate_is_a_signed_root_around_a_half() {
        assert!((ple_gate(0.0) - 0.5).abs() < 1e-3);
        assert!(ple_gate(4.0) > 0.85);
        assert!(ple_gate(-4.0) < 0.15);
        // sigmoid(sqrt(4)) and sigmoid(-sqrt(4)) are symmetric about 0.5.
        assert!((ple_gate(4.0) + ple_gate(-4.0) - 1.0).abs() < 1e-6);
    }

    /// Below the budget the indexer cannot change the answer: its top-k is
    /// every visible position, and the mask that produces is the causal
    /// mask attention applies anyway. The dense path is taken there, so
    /// this is the contract that lets `indexer_selection` return `None`.
    #[test]
    fn a_short_context_selects_every_visible_position() {
        assert_eq!(select_positions(&[], 5, 4, 8), vec![0, 1, 2, 3, 4]);
        assert_eq!(
            select_positions(&[1.0, 2.0], 8, 4, 8),
            (0..8).collect::<Vec<_>>()
        );
    }

    /// The incomplete tail is always attended, whatever the blocks score,
    /// and the rest of the budget goes to whole high-scoring blocks.
    #[test]
    fn the_tail_is_always_attended_and_the_budget_buys_whole_blocks() {
        // 14 visible positions, blocks of 4: blocks 0..3 are complete
        // (positions 0-11), positions 12-13 are the tail. A budget of 6
        // buys the tail plus one block.
        let chosen = select_positions(&[0.5, 9.0, 0.25, 1.0], 14, 4, 6);
        assert_eq!(chosen, vec![4, 5, 6, 7, 12, 13]);
    }

    /// Ties between equally-scoring blocks resolve towards the earlier
    /// position, so a selection is reproducible across runs rather than
    /// depending on how a sort happened to order equal keys.
    #[test]
    fn equal_block_scores_break_towards_the_earlier_position() {
        let chosen = select_positions(&[1.0, 1.0, 1.0], 13, 4, 5);
        assert_eq!(chosen, vec![0, 1, 2, 3, 12]);
    }

    fn test_hash(ngram_size: usize, heads_per_ngram: usize, eos: u32) -> NgramHash {
        let n_heads = (ngram_size - 1) * heads_per_ngram;
        NgramHash {
            n_heads,
            ngram_size,
            heads_per_ngram,
            multipliers: vec![3, 5, 7, 11],
            head_offsets: (0..n_heads as u64).map(|h| h * 1000).collect(),
            head_vocab_sizes: vec![1000; n_heads],
            eos,
        }
    }

    /// Each n-gram width owns its own heads, and each head indexes its own
    /// slice of the shared table. Folding the wrong multiplier in, or
    /// dropping a head's offset, gathers a real row of a 320-million-row
    /// table — a plausible embedding for the wrong n-gram, which no shape
    /// check downstream can see.
    #[test]
    fn the_ngram_hash_offsets_every_head_into_its_own_slice() {
        let ple = test_hash(3, 1, 99);
        // One token, no history: both predecessors are EOS.
        let rows = ple.rows(&[7], &[]);
        assert_eq!(rows.len(), 2);
        let bigram = (7u64 * 3) ^ (99u64 * 5);
        let trigram = bigram ^ (99u64 * 7);
        assert_eq!(rows[0], (bigram % 1000) as usize);
        assert_eq!(rows[1], (trigram % 1000 + 1000) as usize);
    }

    /// A token near the start of a batch has to reach into the tokens the
    /// cache already committed, or a chunked prefill would hash different
    /// n-grams than a single-shot one for the same prompt — the same text,
    /// two different answers, depending only on `ORANGU_PREFILL_BATCH`.
    #[test]
    fn predecessors_come_from_the_carried_history_at_a_batch_seam() {
        let ple = test_hash(3, 1, 99);
        let whole = ple.rows(&[1, 2, 3, 4], &[]);
        let split_tail = ple.rows(&[3, 4], &[1, 2]);
        assert_eq!(&whole[2 * 2..], &split_tail[..]);
    }

    /// Only as far back as the hash reaches: a history longer than the
    /// lookback is read from its *end*, not its start.
    #[test]
    fn a_longer_history_is_read_from_its_most_recent_end() {
        let ple = test_hash(3, 1, 99);
        assert_eq!(ple.rows(&[9], &[1, 2]), ple.rows(&[9], &[7, 8, 1, 2]));
    }

    /// An EOS hides everything at or before it, but never hides the token
    /// carrying it: upstream cuts on the last EOS strictly *before* the
    /// position being hashed.
    #[test]
    fn an_eos_cuts_the_context_before_it_but_not_the_token_itself() {
        let ple = test_hash(3, 1, 99);
        // Token 5 preceded by [4, EOS]: the EOS at distance 1 hides the 4
        // at distance 2, so both predecessors read as EOS.
        assert_eq!(ple.rows(&[5], &[4, 99]), ple.rows(&[5], &[]));
        // The EOS token itself still hashes as its own value.
        let eos_rows = ple.rows(&[99], &[]);
        let bigram = (99u64 * 3) ^ (99u64 * 5);
        assert_eq!(eos_rows[0], (bigram % 1000) as usize);
    }

    /// Every head of one n-gram width shares that width's hash, and the
    /// heads are laid out width-major — the order the gather below relies
    /// on to fill `n_embd` in the order the projections were trained for.
    #[test]
    fn heads_of_one_ngram_width_share_a_hash_and_sit_together() {
        let ple = test_hash(3, 4, 99);
        let rows = ple.rows(&[7], &[]);
        assert_eq!(rows.len(), 8);
        // Heads 0..4 are the bigram's, 4..8 the trigram's; within a width
        // they differ only by their own offset.
        for h in 0..4 {
            assert_eq!(rows[h] % 1000, rows[0] % 1000);
            assert_eq!(rows[h] / 1000, h);
        }
        for h in 4..8 {
            assert_eq!(rows[h] % 1000, rows[4] % 1000);
            assert_eq!(rows[h] / 1000, h);
        }
        assert_ne!(rows[0] % 1000, rows[4] % 1000);
    }
}

#[cfg(test)]
mod real_model_tests {
    use super::*;

    /// Cross-check against the real checkpoint: given the token ids for
    /// "The capital of France is", the model should predict " Paris".
    ///
    /// This is the only test that can catch the whole class of mistakes
    /// this architecture invites — a hyper-connection mixed with the wrong
    /// mean, an indexer scoring blocks at the wrong positions, a PLE hash
    /// off by one multiplier — because every one of them produces a
    /// well-formed vector of the right length and fluent, wrong text. No
    /// shape check downstream sees any of them.
    ///
    /// Run with `ORANGU_TEST_QWEN4EXP_MODEL=/path/to/first-shard.gguf cargo
    /// test --release --bin orangu-server qwen4exp::real_model_tests --
    /// --ignored`. Expect minutes, not seconds: this is a 125B-parameter
    /// MoE read through a scalar host path.
    /// A pipelined pass over two halves computes exactly what two in-order
    /// passes over the same halves do: the overlap reorders work between
    /// the halves, never the arithmetic within one.
    #[test]
    #[ignore]
    fn a_pipelined_pass_is_its_two_halves_in_order_exactly() {
        let path = std::env::var("ORANGU_TEST_QWEN4EXP_MODEL")
            .expect("set ORANGU_TEST_QWEN4EXP_MODEL to a qwen4exp GGUF");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            Qwen4ExpModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        let tokens: Vec<u32> = (0..12u32).map(|i| 1000 + 37 * i).collect();
        let split = 5;

        let mut in_order = model.new_kv_cache(64);
        let mut want = model
            .trunk_split(&mut in_order, &tokens[..split], 0, 0, None)
            .expect("first half");
        want.extend(
            model
                .trunk_split(&mut in_order, &tokens[split..], split, 0, None)
                .expect("second half"),
        );

        let mut pipelined = model.new_kv_cache(64);
        let got = model
            .trunk_split(&mut pipelined, &tokens, 0, 0, Some(split))
            .expect("pipelined");
        assert_eq!(got.len(), want.len());
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the pipelined pass differs from its halves run in order"
        );
        assert_eq!(pipelined.recent_tokens, in_order.recent_tokens);
    }

    #[test]
    #[ignore]
    fn qwen4exp_predicts_paris_after_capital_of_france() {
        let path = std::env::var("ORANGU_TEST_QWEN4EXP_MODEL")
            .expect("set ORANGU_TEST_QWEN4EXP_MODEL to a Qwen3.8-Flash-Next GGUF");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        assert_eq!(loaded.config.architecture, "qwen4exp");
        let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
        let tokenizer =
            crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("build tokenizer");
        // No BOS: this file sets `tokenizer.ggml.add_bos_token = 0`.
        let tokens = tokenizer.encode("The capital of France is", false);
        let model =
            Qwen4ExpModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");

        let mut cache = model.new_kv_cache(64);
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");
        let (top_id, _) = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        assert_eq!(
            tokenizer.decode(&[top_id as u32]).trim(),
            "Paris",
            "expected ' Paris' as the top prediction"
        );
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
    const LOW: u64 = 8;
    const HEADS: u64 = 4;
    const KV_HEADS: u64 = 2;
    const HEAD_DIM: u64 = 16;
    const IDX_HEADS: u64 = 2;
    const IDX_DIM: u64 = 16;
    const SSM_STATE: u64 = 8;
    const SSM_GROUPS: u64 = 2;
    const SSM_RANK: u64 = 4;
    const SSM_CONV: u64 = 4;
    const CONV_CHANNELS: u64 = 2 * SSM_STATE * SSM_GROUPS + SSM_STATE * SSM_RANK;
    const VALUE_DIM: u64 = SSM_STATE * SSM_RANK;
    const EXPERTS: u64 = 4;
    const FF: u64 = 16;
    const N_LAYER: usize = 5;
    /// Every second layer is full attention (1 and 3).
    const PLE_LAYERS: [u32; 2] = [0, 3];
    const PLE_DIM: u64 = 16;
    const BUCKETS: [u64; 4] = [7, 11, 13, 17];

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

    fn synthetic_model() -> Qwen4ExpModel {
        let p = |s: &str| format!("qwen4exp.{s}");
        let u32s = |v: &[u32]| GgufValue::Array(v.iter().map(|&x| GgufValue::U32(x)).collect());
        let u64s = |v: &[u64]| GgufValue::Array(v.iter().map(|&x| GgufValue::U64(x)).collect());
        let offsets: Vec<u64> = BUCKETS
            .iter()
            .scan(0, |acc, &b| {
                let o = *acc;
                *acc += b;
                Some(o)
            })
            .collect();
        let table_rows: u64 = BUCKETS.iter().sum();
        let metadata: Vec<(String, GgufValue)> = vec![
            (
                "general.architecture".into(),
                GgufValue::String("qwen4exp".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(N_LAYER as u32)),
            (p("context_length"), GgufValue::U32(256)),
            (p("embedding_length"), GgufValue::U32(EMBD as u32)),
            (p("feed_forward_length"), GgufValue::U32(FF as u32)),
            (p("attention.head_count"), GgufValue::U32(HEADS as u32)),
            (
                p("attention.head_count_kv"),
                GgufValue::U32(KV_HEADS as u32),
            ),
            (p("attention.key_length"), GgufValue::U32(HEAD_DIM as u32)),
            (p("attention.value_length"), GgufValue::U32(HEAD_DIM as u32)),
            (p("rope.dimension_count"), GgufValue::U32(8)),
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-6)),
            (p("ssm.conv_kernel"), GgufValue::U32(SSM_CONV as u32)),
            (p("ssm.state_size"), GgufValue::U32(SSM_STATE as u32)),
            (p("ssm.group_count"), GgufValue::U32(SSM_GROUPS as u32)),
            (p("ssm.time_step_rank"), GgufValue::U32(SSM_RANK as u32)),
            (p("full_attention_interval"), GgufValue::U32(2)),
            (p("hyper_connection.count"), GgufValue::U32(HC as u32)),
            (p("hyper_connection.low_rank"), GgufValue::U32(LOW as u32)),
            (
                p("attention.indexer.head_count"),
                GgufValue::U32(IDX_HEADS as u32),
            ),
            (
                p("attention.indexer.key_length"),
                GgufValue::U32(IDX_DIM as u32),
            ),
            (p("attention.indexer.top_k"), GgufValue::U32(2)),
            (p("attention.compress_ratios"), u32s(&[0, 2, 0, 2, 0])),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_feed_forward_length"), GgufValue::U32(FF as u32)),
            (
                p("expert_shared_feed_forward_length"),
                GgufValue::U32(FF as u32),
            ),
            (p("ple.layers"), u32s(&PLE_LAYERS)),
            (p("ple.ngram_size"), GgufValue::U32(3)),
            (p("ple.heads_per_ngram"), GgufValue::U32(2)),
            (p("ple.conv_kernel"), GgufValue::U32(2)),
            (p("ple.eos_token_id"), GgufValue::U32(5)),
            (
                p("embedding_length_per_layer_input"),
                GgufValue::U32(PLE_DIM as u32),
            ),
            (p("ple.layer_multipliers"), u64s(&[3, 5, 7])),
            (p("ple.head_offsets"), u64s(&offsets)),
            (p("ple.head_vocab_sizes"), u64s(&BUCKETS)),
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
        let hc_dim = HC * EMBD;
        // A scale of 0 marks a norm weight, written as ones.
        add("token_embd.weight".into(), &[EMBD, VOCAB], 1.0);
        add("output.weight".into(), &[EMBD, VOCAB], 0.3);
        add("output_hc_norm.weight".into(), &[hc_dim], 0.0);
        add("output_hc_down.weight".into(), &[hc_dim, LOW], 0.3);
        add("output_hc_up.weight".into(), &[LOW, hc_dim], 0.3);
        add(
            "per_layer_token_embd.weight".into(),
            &[PLE_DIM, table_rows],
            1.0,
        );
        for i in 0..N_LAYER {
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            for hc in ["hc_attn", "hc_ffn"] {
                layer(&format!("{hc}_norm.weight"), &[hc_dim], 0.0);
                layer(&format!("{hc}_down.weight"), &[hc_dim, LOW], 0.3);
                layer(&format!("{hc}_up.weight"), &[LOW, hc_dim], 0.3);
                layer(&format!("{hc}_inject.weight"), &[hc_dim, HC], 0.3);
            }
            if i % 2 == 0 {
                layer("attn_qkv.weight", &[EMBD, CONV_CHANNELS], 0.3);
                layer("attn_gate.weight", &[EMBD, VALUE_DIM], 0.3);
                layer("ssm_beta.weight", &[EMBD, SSM_RANK], 0.3);
                layer("ssm_alpha.weight", &[EMBD, SSM_RANK], 0.3);
                layer("ssm_conv1d.weight", &[SSM_CONV, CONV_CHANNELS], 0.4);
                layer("ssm_dt.bias", &[SSM_RANK], 0.5);
                layer("ssm_a", &[SSM_RANK], 0.5);
                layer("ssm_norm.weight", &[SSM_STATE], 0.0);
                layer("ssm_out.weight", &[VALUE_DIM, EMBD], 0.3);
            } else {
                layer("attn_q.weight", &[EMBD, 2 * HEADS * HEAD_DIM], 0.3);
                layer("attn_q_norm.weight", &[HEAD_DIM], 0.0);
                layer("attn_k.weight", &[EMBD, KV_HEADS * HEAD_DIM], 0.3);
                layer("attn_k_norm.weight", &[HEAD_DIM], 0.0);
                layer("attn_v.weight", &[EMBD, KV_HEADS * HEAD_DIM], 0.3);
                layer("attn_output.weight", &[HEADS * HEAD_DIM, EMBD], 0.3);
                layer("indexer.q_proj.weight", &[EMBD, IDX_HEADS * IDX_DIM], 0.5);
                layer("indexer.k_proj.weight", &[EMBD, IDX_DIM], 0.5);
                layer("indexer.q_norm.weight", &[IDX_DIM], 0.0);
                layer("indexer.k_norm.weight", &[IDX_DIM], 0.0);
            }
            if PLE_LAYERS.contains(&(i as u32)) {
                layer("ple_key.weight", &[EMBD, hc_dim], 0.3);
                layer("ple_value.weight", &[EMBD, EMBD], 0.3);
                layer("ple_norm_key.weight", &[hc_dim], 0.0);
                layer("ple_norm_query.weight", &[hc_dim], 0.0);
                layer("ple_norm_conv.weight", &[hc_dim], 0.0);
                layer("ple_conv1d.weight", &[2, hc_dim], 0.4);
            }
            layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
            layer("ffn_gate_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
            layer("ffn_up_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
            layer("ffn_down_exps.weight", &[FF, EMBD, EXPERTS], 0.3);
            layer("ffn_gate_inp_shexp.weight", &[EMBD], 0.3);
            layer("ffn_gate_shexp.weight", &[EMBD, FF], 0.3);
            layer("ffn_up_shexp.weight", &[EMBD, FF], 0.3);
            layer("ffn_down_shexp.weight", &[FF, EMBD], 0.3);
        }

        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-qwen4exp-synthetic-{}-{}.gguf",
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
        Qwen4ExpModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
            .expect("build the synthetic model")
    }

    /// The n-gram hash at layer 3 reads the ids before each chunk from the
    /// history its own node keeps, and the prompt is long enough for the
    /// indexer to choose blocks.
    #[test]
    fn the_pieces_compute_what_one_pass_does_at_every_split() {
        let model = synthetic_model();
        let tokens: Vec<u32> = (0..14).map(|i| 17 + i * 11 % 250).collect();
        let cuts = crate::engine::arch::split_checks::check_every_split(&model, &tokens, 9);
        assert_eq!(cuts, vec![1, 2, 3, 4]);
    }
}
