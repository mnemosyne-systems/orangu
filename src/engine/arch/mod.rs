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

//! One implementor per architecture family - `llama` (GQA/RoPE/RMSNorm/
//! SwiGLU), `gemma` (soft-capping/sliding-window/GEGLU), `phi` (fused
//! QKV and gate/up, LongRoPE), `mistral` (YaRN, read head width,
//! attention temperature scaling), `qwen35` (hybrid full-attention/gated-
//! DeltaNet, dense FFN), `qwen35moe` (the same hybrid attention shape,
//! mixture-of-experts FFN), `qwen3next` (the Qwen3-Next hybrid
//! attention + MoE path — those three sharing one trunk in `qwen_hybrid`,
//! which is not itself an architecture), `qwen4exp` (the Qwen4 preview:
//! that same hybrid trunk's two sub-layers and MoE FFN, but strung on a
//! four-stream hyper-connection residual, with block-sparse
//! indexer-selected attention and an n-gram-hash per-layer embedding),
//! `deepseek4` (DeepSeek-V4:
//! hyper-connections,
//! shared-key attention over a sliding window plus compressed blocks, and
//! hash-routed experts), `deepseek41` (DeepSeek-V4.1: that block with
//! single-pass hyper-connections, compressed keys and top-k selections shared
//! across layers, and an n-gram-hash Engram embedding), `glm` (GLM with
//! DeepSeek sparse attention:
//! absorbed multi-head latent attention plus a lightning indexer), `kimi3`
//! (Kimi-K3: hybrid delta-net/latent attention with cross-layer residuals
//! and a latent MoE), `muse` (Muse-Glimmer: `llama`'s dense GQA block plus
//! gemma-style sandwich norms, a sigmoid output gate on attention, and an
//! alternating pattern of rotated sliding-window and unrotated
//! full-attention layers), `inkling` (Inkling: no rotation at all — a
//! learned relative-position bias plus causal short convolutions — over
//! sigmoid-routed experts that share their normalization with the shared
//! ones), `inkling2` (Inkling 2: the same rotation-free attention behind
//! block attention residuals, clipped queries and keys, a per-query sink,
//! SiTU experts and an optionally looped core), `nemotron` (Nemotron-H: blocks that are a *single* sub-layer each
//! — a selective state-space mixer, an unrotated attention, or a squared-
//! ReLU mixture-of-experts FFN — rather than the usual attention-plus-FFN
//! pair), `bailingmoe` (Ling 3.0: the same three-in-four delta-net /
//! latent-attention trunk as `kimi3` — the two sharing one implementation
//! in `kda`, which is not itself an architecture — but with a *rotated*
//! latent attention, a per-head output gate, and group-limited routed
//! experts), and `dflash`
//! (DeepSeek draft sidecars, served through the target model they draft
//! for).

pub mod bailingmoe;
pub mod deepseek4;
pub mod deepseek41;
pub mod dflash;
pub mod dsa;
pub mod ffn;
pub mod flint;
pub mod gemma;
pub mod gemma4_assistant;
pub mod glm;
pub mod glm5;
pub mod granite;
pub mod hyper;
pub mod indexer;
pub mod inkling;
pub mod inkling2;
pub mod kda;
pub mod kimi3;
pub mod llama;
pub mod minimax_m3;
pub mod mistral;
pub mod mistral_large4;
pub mod muse;
pub mod muse_spark;
pub mod nemochonk;
pub mod nemotron;
pub mod phi;
pub mod position;
pub mod qwen35;
pub mod qwen35_mtp;
pub mod qwen35moe;
pub mod qwen3next;
pub mod qwen4exp;
pub mod qwen4exp_mtp;
pub mod qwen_hybrid;

use crate::engine::kv_cache::KvCache;
use crate::engine::loader::ModelConfig;
use crate::engine::tensor;
use crate::engine::vecdot;
use anyhow::Result;
use rayon::prelude::*;
use std::collections::HashMap;

/// The fewest keys a slice of one (token, KV head)'s attention takes.
const ATTN_SLICE_MIN_KEYS: usize = 128;

/// How many slices each (token, KV head)'s keys are split into: 1 when the
/// tasks already fill the pool, otherwise enough for about two tasks a
/// thread, none shorter than [`ATTN_SLICE_MIN_KEYS`].
pub fn key_splits(n_task: usize, max_keys: usize) -> usize {
    let threads = rayon::current_num_threads();
    if n_task == 0 || n_task >= threads {
        return 1;
    }
    (2 * threads)
        .div_ceil(n_task)
        .min(max_keys / ATTN_SLICE_MIN_KEYS)
        .max(1)
}

/// The `k` highest-scoring indices, highest first. Ties keep their input
/// order.
///
/// ggml's `ggml_argsort_top_k`, which the sparse-attention architectures
/// (`deepseek4`, `glm`) use both to pick a lightning indexer's attended
/// positions and to pick a MoE layer's experts (as does every other MoE
/// architecture here, through [`ExpertRouting::route`]).
pub fn top_k_indices(scores: &[f32], k: usize) -> Vec<usize> {
    let mut indexed: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    indexed.truncate(k.min(indexed.len()));
    indexed.into_iter().map(|(i, _)| i).collect()
}

/// Weightless RMSNorm over each `dim`-wide row of `x` — ggml's bare
/// `ggml_rms_norm`, with no learned weight, which several architectures
/// need alongside the usual weighted `tensor::rmsnorm_inplace`:
/// `deepseek4`'s hyper-connection projection input and per-head query norm,
/// and `kimi3`'s cross-layer residual scores.
pub fn rms_norm_rows(x: &mut [f32], dim: usize, eps: f32) {
    debug_assert_eq!(x.len() % dim, 0);
    for row in x.chunks_mut(dim) {
        let scale = rms_norm_scale(row_mean_sq(row), eps);
        for v in row.iter_mut() {
            *v *= scale;
        }
    }
}

/// [`rms_norm_rows`] from `src` into `dst` — the out-of-place form, for the
/// callers that need the input preserved and were copying it first.
///
/// Same reasoning as `tensor::rmsnorm_into`, and same contract: the values
/// are bit-identical to normalizing a copy, because the row kernel is the
/// same expression in the same order. `dst` is a caller-owned buffer reused
/// across layers.
pub fn rms_norm_rows_into(dst: &mut Vec<f32>, src: &[f32], dim: usize, eps: f32) {
    debug_assert_eq!(src.len() % dim, 0);
    dst.resize(src.len(), 0.0);
    for (out, row) in dst.chunks_mut(dim).zip(src.chunks(dim)) {
        let scale = rms_norm_scale(row_mean_sq(row), eps);
        for (o, v) in out.iter_mut().zip(row.iter()) {
            *o = *v * scale;
        }
    }
}

/// `1/sqrt(mean(x^2) + eps)` — the scale [`rms_norm_rows`] multiplies by,
/// exposed separately for callers that only need the *scaled dot product*
/// of a row with a weight vector and would otherwise normalize a copy of
/// the row just to throw it away (`kimi3`'s residual scores).
pub fn rms_norm_scale(mean_sq: f32, eps: f32) -> f32 {
    1.0 / (mean_sq + eps).sqrt()
}

pub fn row_mean_sq(row: &[f32]) -> f32 {
    row.iter().map(|v| v * v).sum::<f32>() / row.len() as f32
}

/// One head's attention over an already-gathered, already-masked key set.
///
/// `keys` is `[n_keys, key_dim]` — the *selected* keys, contiguous, so the
/// mask is expressed by which rows the caller gathered rather than by
/// `-inf` entries. Each key's value is the leading `value_dim` of its own
/// row, which covers both callers: `deepseek4`, whose value *is* the whole
/// key, and `glm`, whose MLA key is `[compressed-KV | rotary]` and whose
/// value is the compressed-KV part alone.
///
/// `sink`, when given, is an extra logit that takes softmax mass without
/// contributing a value — ggml's `soft_max_ext` sink (`src2`), which folds
/// into the denominator only.
pub fn attend(
    q: &[f32],
    keys: &[f32],
    key_dim: usize,
    value_dim: usize,
    scale: f32,
    sink: Option<f32>,
) -> Vec<f32> {
    debug_assert!(value_dim <= key_dim);
    let n_keys = keys.len() / key_dim;
    let mut scores: Vec<f32> = (0..n_keys)
        .map(|i| tensor::dot(q, &keys[i * key_dim..(i + 1) * key_dim]) * scale)
        .collect();
    let mut max = sink.unwrap_or(f32::NEG_INFINITY);
    for &s in &scores {
        max = max.max(s);
    }
    let mut sum = sink.map_or(0.0, |s| (s - max).exp());
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    let inv = 1.0 / sum;
    let mut out = vec![0.0; value_dim];
    for (i, &w) in scores.iter().enumerate() {
        tensor::axpy_inplace(
            &mut out,
            &keys[i * key_dim..i * key_dim + value_dim],
            w * inv,
        );
    }
    out
}

/// [`attend`] for **many queries against one shared key/value set** — what
/// latent attention actually is, where every head scores against the same
/// compressed row.
///
/// The per-head form reads the whole key buffer twice, once for the scores
/// and once for the weighted sum, so `n_q` heads read it `2 * n_q` times.
/// At a deep context that buffer is megabytes and the re-reads are the
/// cost: measured on a 23-layer latent model at 4096 positions, this stage
/// was 76 ms of a 128 ms token with nothing else on the card. Here each key
/// row is read twice in total, whatever `n_q` is, and the queries — `n_q *
/// key_dim` floats, tens of kilobytes — are what stays resident instead.
///
/// `qs` is `[n_q, key_dim]`, the result `[n_q, value_dim]`, and the values
/// are each key row's first `value_dim` elements exactly as [`attend`]
/// takes them.
pub fn attend_shared(
    qs: &[f32],
    n_q: usize,
    keys: &[f32],
    key_dim: usize,
    value_dim: usize,
    scale: f32,
) -> Vec<f32> {
    debug_assert!(value_dim <= key_dim);
    debug_assert_eq!(qs.len(), n_q * key_dim);
    let n_keys = keys.len() / key_dim;
    if n_q == 0 || n_keys == 0 {
        return vec![0.0; n_q * value_dim];
    }
    // Scores, key-major: one pass over the keys, every head scored against
    // the row while it is in cache.
    let mut scores = vec![0f32; n_keys * n_q];
    scores
        .par_chunks_mut(n_q)
        .zip(keys.par_chunks(key_dim))
        .for_each(|(dst, key)| {
            for (h, slot) in dst.iter_mut().enumerate() {
                *slot = tensor::dot(&qs[h * key_dim..(h + 1) * key_dim], key) * scale;
            }
        });
    // Softmax per head, down the stride. Written back in place so the
    // weighted sum below reads the same layout the scores were produced in.
    for h in 0..n_q {
        let mut max = f32::NEG_INFINITY;
        for k in 0..n_keys {
            max = max.max(scores[k * n_q + h]);
        }
        let mut sum = 0.0;
        for k in 0..n_keys {
            let e = (scores[k * n_q + h] - max).exp();
            scores[k * n_q + h] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for k in 0..n_keys {
            scores[k * n_q + h] *= inv;
        }
    }
    // The weighted sum, one more pass over the keys. Blocked so each task
    // accumulates into its own `[n_q, value_dim]` partial — tens of
    // kilobytes — and the reduction is over those rather than over the
    // cache.
    let block = 64;
    keys.par_chunks(key_dim * block)
        .zip(scores.par_chunks(n_q * block))
        .map(|(keys, scores)| {
            let mut partial = vec![0f32; n_q * value_dim];
            for (key, ws) in keys.chunks(key_dim).zip(scores.chunks(n_q)) {
                for (h, &w) in ws.iter().enumerate() {
                    tensor::axpy_inplace(
                        &mut partial[h * value_dim..(h + 1) * value_dim],
                        &key[..value_dim],
                        w,
                    );
                }
            }
            partial
        })
        .reduce(
            || vec![0f32; n_q * value_dim],
            |mut a, b| {
                tensor::add_inplace(&mut a, &b);
                a
            },
        )
}

/// Query tokens per tile — how many consecutive prompt positions share one
/// pass over the keys. `ORANGU_ATTN_TOKEN_TILE` overrides it.
///
/// This is the whole lever: the key buffer is read once per *tile* instead
/// of once per token, so the traffic divides by this. What bounds it is
/// cache — the tile holds `tokens x n_q x key_dim` of queries and
/// `tokens x n_q x value_dim` of accumulator, both of which must stay
/// resident across the sweep over keys or the saving is handed straight
/// back. Eight is the largest that keeps both inside a core's L2 at this
/// architecture's widths.
const ATTN_TOKEN_TILE: usize = 8;

/// Keys scored per tile. The score tile is `tokens x n_q x this` floats and
/// has to stay in L1 — that is the constraint Round 57 broke by making it
/// `tokens x n_q x n_keys`.
const ATTN_KEY_TILE: usize = 32;

fn attn_token_tile() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_ATTN_TOKEN_TILE")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|n| *n > 0)
            .unwrap_or(ATTN_TOKEN_TILE)
    })
}

/// [`attend_shared`] for **a whole prompt at once**, each token attending to
/// the causal prefix that ends at its own position.
///
/// The per-token form reads the whole key prefix once per token, so a prompt
/// costs `O(n^2)` reads of a buffer that is itself `O(n)`. Here a *tile* of
/// consecutive tokens shares one pass over the keys, dividing those reads by
/// the tile — and, unlike the attempt this replaces, the scores never exist
/// as a matrix. Each lane carries a running maximum and a running sum, and
/// the accumulator is rescaled whenever a key block raises the maximum: the
/// online (flash) softmax. The only score buffer is one tile, a few
/// kilobytes, which is what keeps the traffic saved rather than moved.
///
/// Two orderings matter and both are load-bearing. Keys are the **outer**
/// loop within a block so a key row is read once and scored against every
/// lane while it is in L1; scoring lane-outer instead reads the key buffer
/// once per lane, which is `n_q x tile` times worse than the loop it
/// replaces. And the causal bound is applied by shortening each lane's key
/// range, never by computing a score and discarding it.
///
/// `qs` is `[n_tokens, n_q, key_dim]` token-major, `keys` has at least
/// `first_pos + n_tokens` rows, and the result is `[n_tokens, n_q,
/// value_dim]`. Query `(t, ..)` attends to keys `0..=first_pos + t`, and the
/// values are each key row's leading `value_dim` elements exactly as
/// [`attend_shared`] takes them.
#[allow(clippy::too_many_arguments)]
pub fn attend_shared_causal(
    qs: &[f32],
    n_q: usize,
    n_tokens: usize,
    keys: &[f32],
    key_dim: usize,
    value_dim: usize,
    scale: f32,
    first_pos: usize,
) -> Vec<f32> {
    debug_assert!(value_dim <= key_dim);
    debug_assert_eq!(qs.len(), n_tokens * n_q * key_dim);
    let mut out = vec![0f32; n_tokens * n_q * value_dim];
    if n_q == 0 || n_tokens == 0 {
        return out;
    }
    let tile = attn_token_tile();
    out.par_chunks_mut(tile * n_q * value_dim)
        .enumerate()
        .for_each(|(block, out)| {
            let t0 = block * tile;
            let nt = tile.min(n_tokens - t0);
            let lanes = nt * n_q;
            // One lane is one (token, head). `m` and `s` are the online
            // softmax's running maximum and denominator; `out` is the
            // accumulator, written in place and normalized at the end.
            let mut m = vec![f32::NEG_INFINITY; lanes];
            let mut s = vec![0f32; lanes];
            let mut scores = vec![0f32; lanes * ATTN_KEY_TILE];
            // The last key any token in this tile may see.
            let last = first_pos + t0 + nt - 1;
            for k0 in (0..=last).step_by(ATTN_KEY_TILE) {
                let nk = ATTN_KEY_TILE.min(last + 1 - k0);
                // **Keys outer.** One key row, scored against every lane
                // while it is in cache.
                for kk in 0..nk {
                    let key = &keys[(k0 + kk) * key_dim..(k0 + kk + 1) * key_dim];
                    for (lane, slot) in scores.chunks_mut(ATTN_KEY_TILE).enumerate() {
                        let q = &qs[(t0 * n_q + lane) * key_dim..][..key_dim];
                        slot[kk] = tensor::dot(q, key) * scale;
                    }
                }
                for lane in 0..lanes {
                    // This lane's causal bound, as a count of the keys in
                    // this block it may attend to.
                    let limit = first_pos + t0 + lane / n_q;
                    if k0 > limit {
                        continue;
                    }
                    let nk = nk.min(limit + 1 - k0);
                    let row = &scores[lane * ATTN_KEY_TILE..lane * ATTN_KEY_TILE + nk];
                    let peak = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let acc = &mut out[lane * value_dim..(lane + 1) * value_dim];
                    if peak > m[lane] {
                        // The maximum moved: everything accumulated so far
                        // was scaled against the old one. `exp(-inf - x)` is
                        // zero, which is exactly right for the first block.
                        let rescale = (m[lane] - peak).exp();
                        s[lane] *= rescale;
                        for v in acc.iter_mut() {
                            *v *= rescale;
                        }
                        m[lane] = peak;
                    }
                    for (kk, &score) in row.iter().enumerate() {
                        let w = (score - m[lane]).exp();
                        s[lane] += w;
                        tensor::axpy_inplace(
                            acc,
                            &keys[(k0 + kk) * key_dim..(k0 + kk) * key_dim + value_dim],
                            w,
                        );
                    }
                }
            }
            for lane in 0..lanes {
                let inv = 1.0 / s[lane];
                for v in out[lane * value_dim..(lane + 1) * value_dim].iter_mut() {
                    *v *= inv;
                }
            }
        });
    out
}

/// How a MoE layer turns its router's logits into probabilities —
/// `<arch>.expert_gating_func`, upstream's
/// `llama_expert_gating_func_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertGating {
    /// `1` — a `softmax` over **all** the experts' logits, which Qwen3-MoE
    /// and most of the older mixtures use. The only one of these that is
    /// not element-wise: every expert's probability depends on all the
    /// others, so it is applied to the whole row at once
    /// ([`ExpertGating::probs`]) rather than to a logit at a time.
    Softmax,
    /// `2` — GLM's `sigmoid`.
    Sigmoid,
    /// `4` — DeepSeek-V4's `sqrt(softplus(x))`.
    SqrtSoftplus,
}

impl ExpertGating {
    pub fn from_gguf(value: u64) -> Result<Self> {
        match value {
            1 => Ok(Self::Softmax),
            2 => Ok(Self::Sigmoid),
            4 => Ok(Self::SqrtSoftplus),
            other => anyhow::bail!(
                "expert_gating_func {other} is not implemented \
                 (1 = softmax, 2 = sigmoid, 4 = sqrt-softplus)"
            ),
        }
    }

    /// One token's router logits as expert probabilities.
    ///
    /// A whole row at a time because [`ExpertGating::Softmax`] is a
    /// function of the row and the other two are functions of one logit:
    /// written per logit, softmax would have to normalize by a sum it
    /// cannot see, and the result would be fluent, subtly wrong output
    /// rather than an error.
    pub fn probs(self, logits: &[f32]) -> Vec<f32> {
        match self {
            Self::Softmax => {
                let mut probs = logits.to_vec();
                tensor::softmax_inplace(&mut probs);
                probs
            }
            Self::Sigmoid => logits.iter().map(|&l| tensor::sigmoid(l)).collect(),
            Self::SqrtSoftplus => logits.iter().map(|&l| tensor::softplus(l).sqrt()).collect(),
        }
    }
}

/// Group-limited (node-limited) expert selection — DeepSeek-V3's, which
/// `bailingmoe3` inherits: the experts are cut into
/// `<arch>.expert_group_count` equal, *contiguous* groups, only the best
/// `<arch>.expert_group_used_count` of them may contribute, and the top-k
/// then runs over the survivors alone.
///
/// A group's score is the sum of its **two** highest member scores, not its
/// best or its mean — upstream's `build_moe_ffn` takes
/// `ggml_argsort_top_k(.., 2)` per group and sums. That detail decides
/// which groups survive, and every plausible substitute for it produces
/// fluent, subtly wrong output rather than an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertGroups {
    /// How many groups the experts are cut into.
    pub count: usize,
    /// How many of them may contribute to one token.
    pub used: usize,
    /// `n_expert / count` — the size of each group.
    pub size: usize,
}

impl ExpertGroups {
    /// Reads `<arch>.expert_group_count` / `expert_group_used_count`,
    /// returning `None` for the ordinary ungrouped case (the key absent, or
    /// a single group, which is the same thing).
    pub fn from_gguf(
        loaded: &crate::engine::loader::LoadedModel,
        n_expert: usize,
    ) -> Result<Option<Self>> {
        let count = loaded.metadata_u64("expert_group_count").unwrap_or(1) as usize;
        if count <= 1 {
            return Ok(None);
        }
        let used = loaded.metadata_u64("expert_group_used_count").unwrap_or(1) as usize;
        anyhow::ensure!(
            n_expert > 0 && n_expert.is_multiple_of(count),
            "expert_group_count {count} does not divide expert_count {n_expert}"
        );
        anyhow::ensure!(
            used >= 1 && used <= count,
            "expert_group_used_count {used} is not between 1 and expert_group_count {count}"
        );
        Ok(Some(Self {
            count,
            used,
            size: n_expert / count,
        }))
    }

    /// The groups this token may draw from, best first — each group scored
    /// by the sum of its two highest selection scores.
    fn survivors(&self, selection: &[f32]) -> Vec<usize> {
        let scores: Vec<f32> = (0..self.count)
            .map(|g| {
                let members = &selection[g * self.size..(g + 1) * self.size];
                let mut best = f32::NEG_INFINITY;
                let mut second = f32::NEG_INFINITY;
                for &s in members {
                    if s > best {
                        second = best;
                        best = s;
                    } else if s > second {
                        second = s;
                    }
                }
                // A group of one has no second member to add; upstream's
                // top-2 over a one-element row repeats nothing either, it
                // simply has one row to sum.
                if second.is_finite() {
                    best + second
                } else {
                    best
                }
            })
            .collect();
        top_k_indices(&scores, self.used)
    }
}

/// A MoE layer's routing rules, all read from the file's metadata.
pub struct ExpertRouting {
    pub n_expert_used: usize,
    pub gating: ExpertGating,
    /// `<arch>.expert_weights_norm` — renormalize the selected experts'
    /// weights so they sum to one.
    pub weights_norm: bool,
    /// `<arch>.expert_weights_scale`, applied after any renormalization.
    pub weights_scale: f32,
    /// Group-limited selection, for the architectures that declare it.
    /// `None` is the ordinary "every expert is a candidate" case.
    pub groups: Option<ExpertGroups>,
}

/// The smallest denominator `build_moe_ffn` will divide expert weights by
/// (`ggml_clamp(weights_sum, 6.103515625e-5, INFINITY)` — the smallest
/// normal `f16`).
const MIN_EXPERT_WEIGHT_SUM: f32 = 6.103_515_6e-5;

impl ExpertRouting {
    /// The routing a file declares: `expert_used_count` and
    /// `expert_gating_func` (both required), `expert_weights_norm`,
    /// `expert_weights_scale`, and the expert groups.
    pub fn from_gguf(loaded: &crate::engine::loader::LoadedModel) -> Result<Self> {
        use anyhow::Context as _;
        Ok(Self {
            n_expert_used: loaded
                .metadata_u64("expert_used_count")
                .context("missing expert_used_count")? as usize,
            gating: ExpertGating::from_gguf(
                loaded
                    .metadata_u64("expert_gating_func")
                    .context("missing expert_gating_func")?,
            )?,
            weights_norm: loaded
                .metadata_u64("expert_weights_norm")
                .is_some_and(|v| v != 0),
            weights_scale: loaded.metadata_f32("expert_weights_scale").unwrap_or(1.0),
            groups: ExpertGroups::from_gguf(
                loaded,
                loaded.metadata_u64("expert_count").unwrap_or(0) as usize,
            )?,
        })
    }

    /// Which experts one token uses and with what weight, following
    /// `llm_graph_context::build_moe_ffn` exactly.
    ///
    /// The `bias` (`exp_probs_b`) steers the *selection* only — the weights
    /// come from the unbiased probabilities, which is the whole point of
    /// DeepSeek-V3's auxiliary-loss-free balancing and is easy to get wrong
    /// in a way that still produces fluent text. `forced` overrides the
    /// selection entirely, for an architecture whose experts are chosen by
    /// a lookup table rather than by score (`deepseek4`'s hash-routed
    /// layers).
    pub fn route(
        &self,
        logits: &[f32],
        bias: Option<&[f32]>,
        forced: Option<&[i32]>,
    ) -> (Vec<usize>, Vec<f32>) {
        let probs: Vec<f32> = self.gating.probs(logits);
        let selected: Vec<usize> = match forced {
            Some(experts) => experts.iter().map(|&e| e as usize).collect(),
            None => {
                let mut selection = probs.clone();
                if let Some(bias) = bias {
                    tensor::add_inplace(&mut selection, bias);
                }
                // Group-limited selection masks the losing groups to
                // `-inf` *before* the top-k, so a strong expert in a weak
                // group cannot be picked. The mask is applied to the
                // biased scores, which is what upstream sorts on.
                if let Some(groups) = &self.groups {
                    let survivors = groups.survivors(&selection);
                    let mut masked = vec![f32::NEG_INFINITY; selection.len()];
                    for g in survivors {
                        let span = g * groups.size..(g + 1) * groups.size;
                        masked[span.clone()].copy_from_slice(&selection[span]);
                    }
                    selection = masked;
                }
                top_k_indices(&selection, self.n_expert_used)
            }
        };
        let mut weights: Vec<f32> = selected.iter().map(|&e| probs[e]).collect();
        if self.weights_norm {
            let denom = weights
                .iter()
                .copied()
                .sum::<f32>()
                .max(MIN_EXPERT_WEIGHT_SUM);
            for w in &mut weights {
                *w /= denom;
            }
        }
        if self.weights_scale != 0.0 && self.weights_scale != 1.0 {
            for w in &mut weights {
                *w *= self.weights_scale;
            }
        }
        (selected, weights)
    }
}
/// Consecutive layers grouped by the device holding them, in layer order —
/// `[(0, 0..24)]` for an unsplit model, one entry per device for a split
/// one.
///
/// The one piece of the split decode path that is shared across
/// architectures, because it is the piece whose failure is silent: a
/// mis-grouped run records a layer's fused chain against the wrong card's
/// weights, which is wrong output rather than a crash.
///
/// `None` when any layer has no `wgpu` backend behind it. That is how a CPU
/// overflow tier declines the fused chain — it is a GPU chain, and a run of
/// layers on the host has to take the step-by-step route — and it is also
/// the answer on a machine with no GPU at all.
pub fn decode_device_runs(
    backend: &dyn crate::engine::backend::Backend,
    layer_devices: impl Iterator<Item = usize>,
) -> Option<Vec<(usize, std::ops::Range<usize>)>> {
    let runs = decode_runs_with_host(backend, layer_devices)?;
    runs.iter()
        .map(|(device, range)| device.map(|d| (d, range.clone())))
        .collect()
}

/// [`decode_device_runs`] that keeps a run of layers **without** a device
/// behind them — a CPU overflow tier's — as `None` rather than declining:
/// for a caller that can run those layers itself, step by step on the
/// host, and still record every device run as one chain. On a 12B split
/// 13:35 over a card and the host, the card's layers as thirteen per-layer
/// chains were 26 submissions and 13 readbacks a token; as one run they
/// are one of each.
pub fn decode_runs_with_host(
    backend: &dyn crate::engine::backend::Backend,
    layer_devices: impl Iterator<Item = usize>,
) -> Option<Vec<(Option<usize>, std::ops::Range<usize>)>> {
    decode_runs_with_host_of(backend, layer_devices.map(Some))
}

/// [`decode_runs_with_host`] where the caller has already ruled a layer
/// out of its device's chain (`None`): it joins a host run whatever device
/// its weights are on. `gemma` uses this for a layer whose KV cache is
/// another device's.
pub fn decode_runs_with_host_of(
    backend: &dyn crate::engine::backend::Backend,
    layer_devices: impl Iterator<Item = Option<usize>>,
) -> Option<Vec<(Option<usize>, std::ops::Range<usize>)>> {
    let mut runs: Vec<(Option<usize>, std::ops::Range<usize>)> = Vec::new();
    for (il, device) in layer_devices.enumerate() {
        let device = device.filter(|&device| backend.as_wgpu_on(device).is_some());
        match runs.last_mut() {
            Some((prev, range)) if *prev == device => range.end = il + 1,
            _ => runs.push((device, il..il + 1)),
        }
    }
    (!runs.is_empty()).then_some(runs)
}

/// [`matmul_batch_mixed`] when routed-expert weights are streamed: the ops
/// that *can* stream do, and the rest run on the CPU.
///
/// An op wider than the stripe threshold cannot stream, because striping
/// re-enters the dispatch once per token range and each entry rewinds the
/// region out from under the last range's weights. What it must **not** do
/// instead is fall through to the ordinary device path, whose arena never
/// evicts: one such expert per layer is enough to rebuild, permanently, the
/// residency streaming exists to avoid. Measured, on a 3.98 GiB card: 7.0
/// GiB of weights in the arena after a single 512-token prefill, and prefill
/// 3.0x slower than the host path — because *every* layer had one hot expert
/// over the threshold, which sent that layer's whole batch down the
/// non-streamed path.
///
/// The CPU is the right home for those few: it is where all of them run when
/// `gpu_experts` is off at all, and there are only ever a handful per layer
/// (an expert needs more than [`max_matmul_tokens_per_submission`] tokens
/// routed to it to qualify).
fn streamed_batch_mixed(
    vulkan: &crate::engine::backend::vulkan::VulkanBackend,
    ops: &[crate::engine::backend::MatmulOp<'_>],
    limit: usize,
) -> Vec<Vec<f32>> {
    use crate::engine::backend::{Backend as _, CpuBackend, MatmulOp};
    use rayon::prelude::*;

    let (narrow, wide): (Vec<usize>, Vec<usize>) =
        (0..ops.len()).partition(|&i| ops[i].n_tokens <= limit);
    let narrow_ops: Vec<MatmulOp<'_>> = narrow
        .iter()
        .map(|&i| MatmulOp {
            x: ops[i].x,
            n_tokens: ops[i].n_tokens,
            w: ops[i].w,
        })
        .collect();

    // The device batch blocks on its own readback, so the host ops fill that
    // wait instead of following it — the same overlap the routed and shared
    // branches already use.
    let (streamed, hosted) = rayon::join(
        || vulkan.matmul_batch_streamed(&narrow_ops),
        || {
            wide.par_iter()
                .map(|&i| CpuBackend.matmul(ops[i].x, ops[i].n_tokens, ops[i].w))
                .collect::<Vec<_>>()
        },
    );

    restore_order(ops.len(), vec![(narrow, streamed), (wide, hosted)])
}

/// Puts results computed in two separate groups back in the caller's order.
///
/// Separated out because this is the step that fails **silently**: every
/// expert still gets a plausible vector, just the wrong one, and the model
/// goes on producing fluent text from it. A panic or a wrong length would
/// have announced itself; a permutation does not.
fn restore_order(len: usize, groups: Vec<(Vec<usize>, Vec<Vec<f32>>)>) -> Vec<Vec<f32>> {
    let mut out: Vec<Option<Vec<f32>>> = (0..len).map(|_| None).collect();
    for (slots, results) in groups {
        assert_eq!(
            slots.len(),
            results.len(),
            "a group came back with a different number of results than it was given"
        );
        for (slot, result) in slots.into_iter().zip(results) {
            out[slot] = Some(result);
        }
    }
    out.into_iter()
        .map(|o| o.expect("every slot belongs to exactly one group"))
        .collect()
}

/// Issues `ops` as few `Backend::matmul_batch` calls as the trait allows —
/// one per distinct `n_tokens`, since a batch requires a uniform token
/// count — returning results in the caller's order.
///
/// At decode every routed expert has exactly one token, so this is one
/// call. At prefill the groups differ in size and it is one call per
/// distinct size, which is still far fewer than one per expert.
fn matmul_batch_mixed(
    backend: &dyn crate::engine::backend::Backend,
    ops: &[crate::engine::backend::MatmulOp<'_>],
) -> Vec<Vec<f32>> {
    if ops.is_empty() {
        return Vec::new();
    }
    // **One submission for the whole layer**, whatever mixture of token
    // counts its experts were routed.
    //
    // This used to bucket the ops by `n_tokens` and call `matmul_batch` once
    // per bucket, because that call demanded a single shared width. At
    // decode that is one bucket and costs nothing; at prefill every expert
    // has a different number of tokens routed to it, so a layer became
    // dozens of blocking submissions with a readback each — and the device
    // expert path lost to the host by 2x for that reason rather than any
    // arithmetic one. `Backend::matmul_batch` now takes a mixture directly
    // (every op was already resourced independently), so the bucketing is
    // gone and with it the per-bucket round trips.
    //
    // Above that threshold the old shape is still required: striping a wide
    // op into token ranges is a whole-batch decision and needs one width, so
    // a batch containing one is bucketed as before. That is not a rare edge
    // — a long enough prompt routes more than `max_matmul_tokens_per_
    // submission` tokens to a single expert — and without this it would be
    // an assertion failure rather than a slower path.
    let limit = crate::engine::backend::vulkan::max_matmul_tokens_per_submission();
    if expert_streaming()
        && let Some(vulkan) = backend.as_wgpu()
    {
        return streamed_batch_mixed(vulkan, ops, limit);
    }
    if ops.iter().all(|op| op.n_tokens <= limit) {
        return backend.matmul_batch(ops);
    }
    let mut buckets: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, op) in ops.iter().enumerate() {
        buckets.entry(op.n_tokens).or_default().push(index);
    }
    let mut widths: Vec<usize> = buckets.keys().copied().collect();
    widths.sort_unstable();
    let mut out: Vec<Option<Vec<f32>>> = (0..ops.len()).map(|_| None).collect();
    for width in widths {
        let indices = &buckets[&width];
        let group: Vec<crate::engine::backend::MatmulOp<'_>> = indices
            .iter()
            .map(|&i| crate::engine::backend::MatmulOp {
                x: ops[i].x,
                n_tokens: ops[i].n_tokens,
                w: ops[i].w,
            })
            .collect();
        for (slot, result) in indices.iter().zip(backend.matmul_batch(&group)) {
            out[*slot] = Some(result);
        }
    }
    out.into_iter()
        .map(|o| o.expect("every op is in exactly one bucket"))
        .collect()
}

/// One of the three matmuls a routed expert performs, named as a **row
/// range** of a stacked expert tensor plus an optional per-expert output
/// scalar.
///
/// The row range is what lets one tensor serve two projections. Several
/// architectures ship the gate and up weights fused into a single
/// `ffn_gate_up_exps` whose first half is the gate and second half the up;
/// naming them as two ranges of one tensor is the difference between the
/// batched path covering those models and not.
///
/// `scale` multiplies this projection's **output**, never its rows.
/// `(x · row) * s` and `x · (row * s)` are different `f32`s — the first
/// rounds one product, the second rounds every term of the accumulation —
/// and the first is what the reference computes, so it is what this has to
/// compute. Folding the scalar into the weights would be cheaper and wrong.
pub struct ExpertProjection<'a> {
    pub exps: &'a crate::engine::loader::ExpertQuantMatrix,
    /// First row of this projection within one expert's rows.
    pub first_row: usize,
    /// Row count — this projection's output width.
    pub n_rows: usize,
    /// Per-expert scalar applied to the output, indexed by expert.
    pub scale: Option<&'a [f32]>,
}

impl<'a> ExpertProjection<'a> {
    /// A projection that is a whole expert tensor, unscaled — the shape
    /// every architecture had before fused gate/up tensors needed naming.
    pub fn whole(exps: &'a crate::engine::loader::ExpertQuantMatrix) -> Self {
        Self {
            exps,
            first_row: 0,
            n_rows: exps.out_dim,
            scale: None,
        }
    }
}

/// [`evaluate_routed_experts`] with the three expert projections **batched
/// across experts** instead of issued one expert at a time.
///
/// Same contract as the per-expert form — contributions come back
/// `[token][selection rank]`, in the order the router picked them, so the
/// caller's summation is untouched — and the same grouping, so each expert's
/// weights are still read once for every token that selected it.
///
/// What changes is the dispatch: a decode step's routed experts become
/// three `matmul_batch` calls per layer rather than three per expert. That
/// is the ~8x reduction a GPU expert path needs to be worth measuring at
/// all; the blocking submit-and-readback per expert is what made the naive
/// dispatch lose to the host.
///
/// **Only for the GPU path.** It goes through `Backend::matmul`, which
/// reads the weights straight from the mapping — bypassing
/// `engine::expert_store`'s residency tier and its accounting. That is
/// correct for weights living in VRAM and wrong for the host path, which
/// keeps [`project_expert`]. The groups it falls back on run under the same
/// `par_iter` [`evaluate_routed_experts`] uses, so entering this with
/// nothing the card can serve is level rather than costly — measured at two
/// prefill widths with the grouped path forced to decline
/// (`ORANGU_MOE_FORCE_HOST_GROUPS`), at −0.9% and −0.1%. It was not always:
/// the three passes over the activations below once ran single-threaded,
/// and that is what this sentence used to warn about. Gate on
/// [`gpu_experts`] or on a batch wide enough to pay for streaming the stack
/// ([`expert_gemm_wide`]), as every caller does.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_routed_experts_batched(
    backend: &dyn crate::engine::backend::Backend,
    selection: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    gate_exps: &crate::engine::loader::ExpertQuantMatrix,
    up_exps: &crate::engine::loader::ExpertQuantMatrix,
    down_exps: &crate::engine::loader::ExpertQuantMatrix,
    activate: impl Fn(&[f32], &[f32]) -> Vec<f32> + Sync,
) -> Vec<Vec<Vec<f32>>> {
    evaluate_routed_experts_batched_views(
        backend,
        selection,
        hidden,
        n_embd,
        Some(&ExpertProjection::whole(gate_exps)),
        &ExpertProjection::whole(up_exps),
        &ExpertProjection::whole(down_exps),
        None,
        None,
        activate,
    )
}

/// [`evaluate_routed_experts_batched`] for a **gate-less** expert — one
/// projection into the hidden width, an activation on it alone, then the
/// down projection.
///
/// `nemotron`'s squared-ReLU experts are the only ones here with this shape,
/// and it was the last architecture on the unbatched per-expert path for no
/// better reason than that the batched helper had `gate` in its signature.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_routed_experts_batched_gateless(
    backend: &dyn crate::engine::backend::Backend,
    selection: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    up_exps: &crate::engine::loader::ExpertQuantMatrix,
    down_exps: &crate::engine::loader::ExpertQuantMatrix,
    fused: Option<FusedActivation>,
    activate: impl Fn(&[f32]) -> Vec<f32> + Sync,
) -> Vec<Vec<Vec<f32>>> {
    evaluate_routed_experts_batched_views(
        backend,
        selection,
        hidden,
        n_embd,
        None,
        &ExpertProjection::whole(up_exps),
        &ExpertProjection::whole(down_exps),
        None,
        fused,
        |_, up| activate(up),
    )
}

/// One host-evaluated group's gate and up projections, tagged with the group
/// it belongs to — what the parallel fallback in
/// [`evaluate_routed_experts_batched_views`] hands back, since a `par_iter`
/// cannot write into the slot vector directly.
type HostProjections = (usize, (Vec<f32>, Vec<f32>));

/// What the grouped device path produced for a layer: every group's gate
/// and up projections with the down stack still to run, or the down
/// projection's rows outright.
enum Grouped {
    TwoCall(
        Vec<(Vec<f32>, Vec<f32>)>,
        crate::engine::loader::QuantMatrix,
    ),
    /// The layer's routed result, `[n_tokens, out_dim]`, weighted and
    /// summed on the card — returned as one contribution per token.
    Combined(Vec<f32>),
}

/// [`evaluate_routed_experts_batched`] over row ranges rather than whole
/// tensors, so a fused gate/up tensor and per-expert output scalars are
/// expressible.
///
/// Everything the wrapper's documentation says applies here; this is the
/// implementation and that is the common case of it.
///
/// `next` is the next layer's first expert stack, if the caller knows it:
/// the grouped device path stages its upload while this layer's down
/// projection runs. With `fused`, that path may combine the experts on the
/// card and hand back **one** contribution per token — the weighted sum —
/// so a caller must sum whatever it is given rather than index by rank.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_routed_experts_batched_views(
    backend: &dyn crate::engine::backend::Backend,
    selection: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    gate: Option<&ExpertProjection<'_>>,
    up: &ExpertProjection<'_>,
    down: &ExpertProjection<'_>,
    next: Option<&crate::engine::loader::ExpertQuantMatrix>,
    fused: Option<FusedActivation>,
    activate: impl Fn(&[f32], &[f32]) -> Vec<f32> + Sync,
) -> Vec<Vec<Vec<f32>>> {
    evaluate_routed_experts_staging_next(
        backend,
        selection,
        hidden,
        n_embd,
        gate,
        up,
        down,
        next.as_slice(),
        fused,
        activate,
    )
}

/// [`evaluate_routed_experts_batched_views`] with every stack of the next
/// mixture layer to stage while this layer's submission runs — its gate,
/// up and down stacks where it has three — rather than its first alone.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_routed_experts_staging_next(
    backend: &dyn crate::engine::backend::Backend,
    selection: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    gate: Option<&ExpertProjection<'_>>,
    up: &ExpertProjection<'_>,
    down: &ExpertProjection<'_>,
    next: &[&crate::engine::loader::ExpertQuantMatrix],
    fused: Option<FusedActivation>,
    activate: impl Fn(&[f32], &[f32]) -> Vec<f32> + Sync,
) -> Vec<Vec<Vec<f32>>> {
    crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::FfnRouted, || {
        evaluate_routed_experts_batched_views_inner(
            backend, selection, hidden, n_embd, gate, up, down, next, fused, activate,
        )
    })
}

/// What `activate` computes, when it is one of the two forms the card can
/// run between the expert projections — so the grouped device path can
/// keep the whole routed feed-forward in one submission
/// (`VulkanBackend::moe_ffn_experts`). `None` keeps the activation on the
/// host, whatever the closure does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FusedActivation {
    /// `gelu(gate) * up`.
    Geglu,
    /// `silu(gate) * up`.
    Swiglu,
    /// `relu(up)²`, with no gate projection.
    ReluSquared,
    /// `relu(c · tanh(up / c))²` at this `c`, with no gate projection.
    ClampedReluSquared(f32),
}

impl FusedActivation {
    /// Whether the activation reads a gate projection beside the up one.
    fn takes_gate(self) -> bool {
        !matches!(
            self,
            FusedActivation::ReluSquared | FusedActivation::ClampedReluSquared(_)
        )
    }

    fn on_device(self) -> crate::engine::backend::vulkan::MoeActivation {
        use crate::engine::backend::vulkan::MoeActivation;
        match self {
            FusedActivation::Geglu => MoeActivation::Geglu,
            FusedActivation::Swiglu => MoeActivation::Swiglu,
            FusedActivation::ReluSquared => MoeActivation::ReluSquared,
            FusedActivation::ClampedReluSquared(c) => MoeActivation::ClampedReluSquared(c),
        }
    }
}

/// The body of [`evaluate_routed_experts_batched_views`], split out only so
/// the timing scope above wraps it without re-indenting two hundred lines.
#[allow(clippy::too_many_arguments)]
fn evaluate_routed_experts_batched_views_inner(
    backend: &dyn crate::engine::backend::Backend,
    selection: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    gate: Option<&ExpertProjection<'_>>,
    up: &ExpertProjection<'_>,
    down: &ExpertProjection<'_>,
    next: &[&crate::engine::loader::ExpertQuantMatrix],
    fused: Option<FusedActivation>,
    activate: impl Fn(&[f32], &[f32]) -> Vec<f32> + Sync,
) -> Vec<Vec<Vec<f32>>> {
    use crate::engine::backend::MatmulOp;
    use crate::engine::backend::vulkan::ExpertOp;
    let next_stack: Vec<crate::engine::loader::QuantMatrix> =
        next.iter().map(|n| n.stack_matrix()).collect();

    // A gate-less expert — `nemotron`'s squared-ReLU FFN is `down(relu(up
    // (x))^2)`, with no second projection to multiply against — is the same
    // pipeline with one projection instead of two, so it is expressed as
    // `None` rather than as a second copy of this function. `activate` is
    // then called with an empty gate slice, and the up projection is what
    // sets the hidden width.
    let ops_per_group = if gate.is_some() { 2 } else { 1 };

    // Same first-seen grouping as `evaluate_routed_experts`, and for the
    // same reason: it keeps the evaluation order reproducible from the
    // routing alone.
    let mut experts: Vec<usize> = Vec::new();
    let mut members: Vec<Vec<(usize, f32)>> = Vec::new();
    let mut ranks: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<usize, usize> = HashMap::new();
    for (token, picks) in selection.iter().enumerate() {
        for (rank, &(expert, weight)) in picks.iter().enumerate() {
            let group = *group_of.entry(expert).or_insert_with(|| {
                experts.push(expert);
                members.push(Vec::new());
                ranks.push(Vec::new());
                experts.len() - 1
            });
            members[group].push((token, weight));
            ranks[group].push(rank);
        }
    }
    if experts.is_empty() {
        return selection
            .iter()
            .map(|picks| vec![Vec::new(); picks.len()])
            .collect();
    }

    // Each group's inputs, contiguous: the tokens that routed to one expert
    // are scattered through `hidden`, and a `MatmulOp` wants one
    // `[n_tokens, n_embd]` run.
    // Only the experts a device actually holds take the batched GPU path;
    // the rest go through `project_expert`, which reads them through
    // `engine::expert_store`'s residency tier as it always has. Without
    // this split the batch would pull every routed expert into an arena
    // that never evicts — the tier would be unbounded, which is the one
    // thing it exists not to be.
    // `ORANGU_MOE_FORCE_HOST_GROUPS=1` sends every group down the host path
    // while keeping this batched helper's own structure — the control that
    // separates "the device is slow" from "getting here cost something".
    // Entering this function at all means gathering each group's activations
    // into a fresh contiguous buffer (`xs` below), which the per-expert path
    // never does: it hands `project_expert` slices of `hidden` directly. That
    // gather is charged to every group, not only the resident ones, so it is
    // not visible in any comparison that toggles residency.
    let force_host = crate::engine::env::flag_on("ORANGU_MOE_FORCE_HOST_GROUPS");

    // **The whole layer as one GEMM per projection**, when the batch is
    // wide enough to pay for streaming the expert stack to the card once
    // ([`expert_gemm_min_tokens`]) and the card has the indexed kernel for
    // these types. Every expert's rows against the tokens routed to it, in
    // one dispatch; the activations quantized once, never gathered. See
    // `VulkanBackend::matmul_experts` for what this replaces.
    let grouped = (|| {
        let min = expert_gemm_min_tokens();
        if force_host || min == 0 || selection.len() < min {
            return None;
        }
        let vulkan = backend.expert_card()?;
        let gate_stack = gate.map(|g| g.exps.stack_matrix());
        let up_stack = up.exps.stack_matrix();
        let down_stack = down.exps.stack_matrix();
        let mut ops = Vec::new();
        if let (Some(g), Some(stack)) = (gate, gate_stack.as_ref()) {
            ops.push(ExpertOp {
                stack,
                rows_per_expert: g.exps.out_dim,
                first_row: g.first_row,
                n_rows: g.n_rows,
                scale: g.scale,
            });
        }
        ops.push(ExpertOp {
            stack: &up_stack,
            rows_per_expert: up.exps.out_dim,
            first_row: up.first_row,
            n_rows: up.n_rows,
            scale: up.scale,
        });
        // The down scale stays with the routing weight (the combine's
        // table, or the host's tail), not in the down GEMM.
        let down_op = ExpertOp {
            stack: &down_stack,
            rows_per_expert: down.exps.out_dim,
            first_row: down.first_row,
            n_rows: down.n_rows,
            scale: None,
        };
        if !vulkan.serves_experts(&ops)
            || !vulkan.serves_experts(std::slice::from_ref(&down_op))
            || !vulkan.stream_region_ready()
        {
            return None;
        }
        let groups: Vec<(usize, Vec<usize>)> = experts
            .iter()
            .zip(&members)
            .map(|(&e, m)| (e, m.iter().map(|&(token, _)| token).collect()))
            .collect();
        // The whole feed-forward in one submission when the activation is
        // one the card runs (the gate and up scales, if any, are the
        // GEMMs' own); otherwise gate/up here and the down projection
        // after the host's activation, below.
        if let Some(act) = fused.filter(|a| a.takes_gate() == gate.is_some()) {
            let next: Vec<&crate::engine::loader::QuantMatrix> = next_stack.iter().collect();
            let k = selection.iter().map(Vec::len).max().unwrap_or(0);
            let n_tokens = selection.len();
            let out_dim = down.n_rows;
            // The experts few tokens routed to run on the host beside the
            // card's submission (`moe_host_split`): on the card an expert
            // costs its bytes over the bus whatever its tokens, on the host
            // a cost per token.
            let host_side = moe_host_split(
                &members,
                gate.is_none_or(|g| g.scale.is_none()) && up.scale.is_none(),
            );
            // The combine table: each token's picks as row slots into the
            // group-ordered rows of the experts on the card, and the weight
            // each row carries — the routing weight times the expert's down
            // scale, which is what the host's tail below multiplies in on
            // the other paths. A pick the host runs keeps weight 0.
            let mut table = vec![0u32; 2 * n_tokens * k];
            let mut base = 0usize;
            for (g, group) in members.iter().enumerate() {
                if host_side[g] {
                    continue;
                }
                let expert_scale = down.scale.map_or(1.0, |s| s[experts[g]]);
                for (m, &(token, weight)) in group.iter().enumerate() {
                    let slot = token * k + ranks[g][m];
                    table[slot] = (base + m) as u32;
                    table[n_tokens * k + slot] = (expert_scale * weight).to_bits();
                }
                base += group.len();
            }
            let device_groups: Vec<(usize, Vec<usize>)> = groups
                .iter()
                .zip(&host_side)
                .filter(|(_, host)| !**host)
                .map(|(g, _)| g.clone())
                .collect();
            let combine = crate::engine::backend::vulkan::MoeCombine { table, n_tokens, k };
            let (gate_op, up_op) = match ops.as_slice() {
                [g, u] => (Some(g), u),
                [u] => (None, u),
                _ => unreachable!("one or two projections ahead of the activation"),
            };
            let host_groups: Vec<usize> = (0..members.len()).filter(|&g| host_side[g]).collect();
            let host_rows: usize = host_groups.iter().map(|&g| members[g].len()).sum();
            // The host's experts on an OS thread of their own while this
            // one waits on the card: a rayon worker blocked in the card's
            // wait would run other queued work beneath it.
            let (device_out, host_out) = std::thread::scope(|scope| {
                let host = (!host_groups.is_empty()).then(|| {
                    scope.spawn(|| {
                        let t = std::time::Instant::now();
                        let out = host_expert_contributions(
                            &host_groups,
                            &experts,
                            &members,
                            hidden,
                            n_embd,
                            gate,
                            up,
                            down,
                            &activate,
                        );
                        (out, t.elapsed())
                    })
                });
                let device = (!device_groups.is_empty()).then(|| {
                    let t = std::time::Instant::now();
                    let out = vulkan
                        .moe_ffn_experts(
                            hidden,
                            n_tokens,
                            n_embd,
                            gate_op,
                            up_op,
                            &down_op,
                            &device_groups,
                            act.on_device(),
                            Some(&combine),
                            &next,
                        )
                        .pop()
                        .expect("the combined rows");
                    (out, t.elapsed())
                });
                let host = host.map(|h| h.join().expect("the host's experts"));
                (device, host)
            });
            moe_host_split_learn(
                device_out.as_ref().map(|(_, t)| (*t, device_groups.len())),
                host_out.as_ref().map(|(_, t)| (*t, host_rows)),
            );
            let mut combined = match device_out {
                Some((out, _)) => out,
                None => vec![0f32; n_tokens * out_dim],
            };
            if let Some((contributions, _)) = host_out {
                for (token, row) in contributions {
                    let at = token * out_dim;
                    for (o, v) in combined[at..at + out_dim].iter_mut().zip(&row) {
                        *o += v;
                    }
                }
            }
            return Some(Grouped::Combined(combined));
        }
        let mut proj = vulkan.matmul_experts(
            hidden,
            selection.len(),
            n_embd,
            &ops,
            &groups,
            &[&down_stack],
        );
        let up_out = proj.pop().expect("the up projection");
        let gate_out = proj.pop();
        let projected: Vec<(Vec<f32>, Vec<f32>)> = up_out
            .into_iter()
            .enumerate()
            .map(|(g, up)| {
                (
                    gate_out.as_ref().map_or_else(Vec::new, |o| o[g].clone()),
                    up,
                )
            })
            .collect();
        Some(Grouped::TwoCall(projected, down_stack))
    })();
    let (grouped_projected, grouped_down) = match grouped {
        Some(Grouped::TwoCall(projected, stack)) => (Some(projected), Some(stack)),
        Some(Grouped::Combined(combined)) => {
            let out_dim = down.n_rows;
            return combined
                .chunks(out_dim)
                .map(|row| vec![row.to_vec()])
                .collect();
        }
        None => (None, None),
    };
    let grouped_any = grouped_projected.is_some();

    // **With streaming on, residency stops deciding this.** The permanent
    // weight arena never evicts, so `is_device_resident` is a plan made
    // before the first token against total VRAM — on a card holding 4.00 GiB
    // against 12.0 GiB of experts that caps the device at ~12% of them
    // however fast it is. Streaming holds only *this call's* experts in a
    // bounded region that rewinds, so the question becomes whether the batch
    // fits rather than whether the model does, and every group can go.
    let streamed = expert_streaming();
    let on_device: Vec<bool> = experts
        .iter()
        .map(|&e| {
            !force_host
                && !grouped_any
                && (streamed
                    || (gate.is_none_or(|g| g.exps.is_device_resident(e))
                        && up.exps.is_device_resident(e)
                        && down.exps.is_device_resident(e)))
        })
        .collect();

    // **Gathered only for the groups that are going to the device.** A
    // `MatmulOp` needs one contiguous `[n_tokens, n_embd]` run to upload, and
    // a group's tokens are scattered through `hidden`; the host path needs no
    // such thing, because `project_expert` takes `&[&[f32]]` and is perfectly
    // happy with slices of `hidden` itself — which is exactly what the
    // per-expert path hands it.
    //
    // Gathering for every group made entering this function cost **+253 ms**
    // of a 850 ms expert stage on a `pp` 512 prefill, charged whether or not
    // a single expert was device-resident. That overhead is what made the
    // device path look like a loss: with it removed from the comparison,
    // moving 11.8% of experts to the device *saves* 96 ms rather than costing
    // 126. Every earlier measurement of "the device expert path" on this
    // model was really measuring this gather.
    let xs: Vec<Vec<f32>> = members
        .iter()
        .zip(on_device.iter())
        .map(|(members, &device)| {
            if !device {
                return Vec::new();
            }
            let mut x = Vec::with_capacity(members.len() * n_embd);
            for &(token, _) in members {
                x.extend_from_slice(&hidden[token * n_embd..(token + 1) * n_embd]);
            }
            x
        })
        .collect();

    // Views first, then ops: a `MatmulOp` borrows its weight. `rows` is what
    // makes a fused gate/up tensor two projections rather than one.
    let gate_views: Vec<_> = gate
        .map(|gate| {
            experts
                .iter()
                .map(|&e| gate.exps.expert_matrix(e).rows(gate.first_row, gate.n_rows))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let up_views: Vec<_> = experts
        .iter()
        .map(|&e| up.exps.expert_matrix(e).rows(up.first_row, up.n_rows))
        .collect();
    let mut ops: Vec<MatmulOp<'_>> = Vec::new();
    let mut op_group: Vec<usize> = Vec::new();
    for group in 0..experts.len() {
        if !on_device[group] {
            continue;
        }
        if gate.is_some() {
            ops.push(MatmulOp {
                x: &xs[group],
                n_tokens: members[group].len(),
                w: &gate_views[group],
            });
        }
        ops.push(MatmulOp {
            x: &xs[group],
            n_tokens: members[group].len(),
            w: &up_views[group],
        });
        op_group.push(group);
    }
    // **The device batch and the host remainder run concurrently.** They ran
    // one after the other, which defeats the only reason this function
    // exists: it splits a layer's experts between two *different* processors,
    // and a split whose halves are serialized costs the sum of both instead
    // of the larger. That is not a small effect at a partial residency —
    // with 11.8% of experts on the device it made the whole layer 14%
    // *slower* than leaving every expert on the host, because the device's
    // share was added to the host's rather than hidden behind it.
    // (Nothing to do here on the grouped path: every group is already
    // projected, so neither half has a group to take.)
    let (batched, host_gate_up) = rayon::join(
        || matmul_batch_mixed(backend, &ops),
        || -> Vec<HostProjections> {
            (0..experts.len())
                .filter(|&group| !on_device[group] && !grouped_any)
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|group| {
                    let inputs: Vec<&[f32]> = members[group]
                        .iter()
                        .map(|&(token, _)| &hidden[token * n_embd..(token + 1) * n_embd])
                        .collect();
                    let gate_out = gate
                        .map(|gate| {
                            project_expert(
                                backend,
                                gate.exps,
                                experts[group],
                                gate.first_row,
                                gate.n_rows,
                                &inputs,
                            )
                            .concat()
                        })
                        .unwrap_or_default();
                    let up_out = project_expert(
                        backend,
                        up.exps,
                        experts[group],
                        up.first_row,
                        up.n_rows,
                        &inputs,
                    );
                    (group, (gate_out, up_out.concat()))
                })
                .collect()
        },
    );
    // Back into per-group slots, so the activation loop reads the same way
    // whichever path produced a group's projections.
    let mut slots: Vec<Option<(Vec<f32>, Vec<f32>)>> = (0..experts.len()).map(|_| None).collect();
    for (slot, group) in op_group.iter().enumerate() {
        let base = slot * ops_per_group;
        let gate_out = if gate.is_some() {
            batched[base].clone()
        } else {
            Vec::new()
        };
        slots[*group] = Some((gate_out, batched[base + ops_per_group - 1].clone()));
    }
    for (group, projections) in host_gate_up {
        slots[group] = Some(projections);
    }
    let mut projected: Vec<(Vec<f32>, Vec<f32>)> = match grouped_projected {
        Some(projected) => projected,
        None => slots
            .into_iter()
            .map(|p| p.expect("every group took one path or the other"))
            .collect(),
    };

    // The per-expert output scalars, on the projections' outputs and before
    // the activation — see `ExpertProjection::scale` for why they are not
    // folded into the rows. Applied identically to both paths, so the device
    // and host halves of one layer stay comparable.
    // (Not on the grouped path: its GEMMs stored the scaled rows.)
    let scales_applied = grouped_any;
    projected
        .par_iter_mut()
        .zip(experts.par_iter())
        .for_each(|(projected, &expert)| {
            if scales_applied {
                return;
            }
            if let Some(scale) = gate.and_then(|g| g.scale) {
                let s = scale[expert];
                projected.0.iter_mut().for_each(|v| *v *= s);
            }
            if let Some(scale) = up.scale {
                let s = scale[expert];
                projected.1.iter_mut().for_each(|v| *v *= s);
            }
        });

    // Activation, per member, into one contiguous run per group — the down
    // projection's operand.
    let ffn_dim = gate.map_or(up.n_rows, |gate| gate.n_rows);
    // **Parallel across groups**, like every other stage here. These three
    // passes — the per-expert scales above, this activation, and the weighted
    // accumulation below — walk the same data volume the projections do, and
    // ran single-threaded. That is the whole reason this helper cost 280 ms
    // more per `pp` 512 prefill than the per-expert path it replaces, which
    // does its activation *inside* the per-expert parallel task and so never
    // had a serial pass at all. The activation is the expensive one: a GELU
    // and a multiply for every member of every group, ~3M elements per layer.
    let hs: Vec<Vec<f32>> = (0..experts.len())
        .into_par_iter()
        .map(|group| {
            let (gate_out, up_out) = &projected[group];
            let mut h = Vec::with_capacity(members[group].len() * ffn_dim);
            for m in 0..members[group].len() {
                let range = m * ffn_dim..(m + 1) * ffn_dim;
                let gate_slice = if gate.is_some() {
                    &gate_out[range.clone()]
                } else {
                    &[][..]
                };
                h.extend_from_slice(&activate(gate_slice, &up_out[range]));
            }
            h
        })
        .collect();

    let down_views: Vec<_> = experts
        .iter()
        .map(|&e| down.exps.expert_matrix(e).rows(down.first_row, down.n_rows))
        .collect();
    let mut down_ops: Vec<MatmulOp<'_>> = Vec::new();
    let mut down_group: Vec<usize> = Vec::new();
    for group in 0..experts.len() {
        if !on_device[group] {
            continue;
        }
        down_ops.push(MatmulOp {
            x: &hs[group],
            n_tokens: members[group].len(),
            w: &down_views[group],
        });
        down_group.push(group);
    }
    // The grouped path's down projection: the activations of every group
    // are one `[total, ffn_dim]` run in group order, so each group's rows
    // are a consecutive range of it.
    let grouped_down_out: Option<Vec<Vec<f32>>> = grouped_down.as_ref().map(|stack| {
        let vulkan = backend
            .expert_card()
            .expect("the grouped path ran on the card");
        let total: usize = members.iter().map(Vec::len).sum();
        let mut x2 = Vec::with_capacity(total * ffn_dim);
        let mut ranges: Vec<(usize, Vec<usize>)> = Vec::with_capacity(experts.len());
        for (group, h) in hs.iter().enumerate() {
            let start = x2.len() / ffn_dim;
            x2.extend_from_slice(h);
            ranges.push((
                experts[group],
                (start..start + members[group].len()).collect(),
            ));
        }
        vulkan
            .matmul_experts(
                &x2,
                total,
                ffn_dim,
                &[ExpertOp {
                    stack,
                    rows_per_expert: down.exps.out_dim,
                    first_row: down.first_row,
                    n_rows: down.n_rows,
                    scale: None,
                }],
                &ranges,
                &next_stack.iter().collect::<Vec<_>>(),
            )
            .pop()
            .expect("the down projection")
    });
    // Overlapped for the same reason as the gate/up half above.
    let ffn_dim_in = down.exps.in_dim;
    let (down_batched, host_down) = rayon::join(
        || matmul_batch_mixed(backend, &down_ops),
        || -> Vec<(usize, Vec<f32>)> {
            (0..experts.len())
                .filter(|&group| !on_device[group] && grouped_down_out.is_none())
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|group| {
                    let inputs: Vec<&[f32]> = (0..members[group].len())
                        .map(|m| &hs[group][m * ffn_dim_in..(m + 1) * ffn_dim_in])
                        .collect();
                    (
                        group,
                        project_expert(
                            backend,
                            down.exps,
                            experts[group],
                            down.first_row,
                            down.n_rows,
                            &inputs,
                        )
                        .concat(),
                    )
                })
                .collect()
        },
    );
    let mut down_out: Vec<Option<Vec<f32>>> = (0..experts.len()).map(|_| None).collect();
    for (slot, group) in down_group.iter().enumerate() {
        down_out[*group] = Some(down_batched[slot].clone());
    }
    for (group, projection) in host_down {
        down_out[group] = Some(projection);
    }
    let down_out: Vec<Vec<f32>> = match grouped_down_out {
        Some(down_out) => down_out,
        None => down_out
            .into_iter()
            .map(|d| d.expect("every group took one path or the other"))
            .collect(),
    };

    let out_dim = down.n_rows;
    let mut out: Vec<Vec<Vec<f32>>> = selection
        .iter()
        .map(|picks| vec![Vec::new(); picks.len()])
        .collect();
    // Parallel too, and this is the largest of the three passes by data
    // touched: one `n_embd`-wide copy-and-scale per *member*, where the other
    // two are `n_ff`-wide. Scaling happens in the parallel half and only the
    // placement is serial, because `out[token][rank]` is a scattered write
    // that rayon cannot be shown to be disjoint — it is (every `(token,
    // rank)` is written exactly once, by construction of `ranks`), but moving
    // an already-built `Vec` into place costs nothing next to building it.
    let scaled: Vec<Vec<(usize, usize, Vec<f32>)>> = (0..experts.len())
        .into_par_iter()
        .map(|group| {
            // The down projection's per-expert scalar and the routing weight
            // are both scalars on the same vector, so they multiply out once
            // rather than in two passes.
            let expert_scale = down.scale.map_or(1.0, |s| s[experts[group]]);
            members[group]
                .iter()
                .enumerate()
                .map(|(m, &(token, weight))| {
                    let mut contribution = down_out[group][m * out_dim..(m + 1) * out_dim].to_vec();
                    let scale = expert_scale * weight;
                    contribution.iter_mut().for_each(|v| *v *= scale);
                    (token, ranks[group][m], contribution)
                })
                .collect()
        })
        .collect();
    for group in scaled {
        for (token, rank, contribution) in group {
            out[token][rank] = contribution;
        }
    }
    out
}

/// The plain SwiGLU FFN — `LLM_FFN_SILU`/`LLM_FFN_PAR`: `down(silu(gate(x))
/// * up(x))`.
///
/// One computation, shared by every dense model in this engine that has it:
/// `llama` (which serves Qwen2 and Qwen3 as well as Llama and Mistral) and
/// the dense FFN of the Qwen 3.5 hybrid trunk (`engine::arch::qwen_hybrid::
/// DenseFfn`). `gate` and `up` are independent projections of the same input,
/// so they go out as one batched dispatch rather than two sequential
/// round-trips (see `Backend::matmul_batch`).
pub fn swiglu_ffn(
    backend: &dyn crate::engine::backend::Backend,
    normed: &[f32],
    n_tokens: usize,
    gate_w: &crate::engine::loader::QuantMatrix,
    up_w: &crate::engine::loader::QuantMatrix,
    down_w: &crate::engine::loader::QuantMatrix,
) -> Vec<f32> {
    let mut out = Vec::new();
    let mut scratch = FfnScratch::default();
    swiglu_ffn_into(
        backend,
        &mut out,
        &mut scratch,
        normed,
        n_tokens,
        gate_w,
        up_w,
        down_w,
    );
    out
}

/// The intermediates [`swiglu_ffn_into`] needs, owned by the caller so they
/// are allocated once per forward pass rather than once per layer.
///
/// These are the **largest** buffers in a transformer layer: the gate and up
/// projections are `n_tokens * n_ff`, where `n_ff` is several times `n_embd`.
/// See `Backend::matmul_into` for what reusing them does and does not buy —
/// allocator bookkeeping, not `mmap` traffic, at the default prefill-batch
/// and stripe caps.
#[derive(Default)]
pub struct FfnScratch {
    /// The gate and up projections, in that order — exactly the two ops
    /// `matmul_batch_into` is handed, and reused in place.
    gate_up: Vec<Vec<f32>>,
}

/// [`swiglu_ffn`] writing into caller-owned buffers.
///
/// Identical arithmetic — the same batched gate/up dispatch, the same
/// in-place SiLU, the same multiply, the same down projection — so it is
/// bit-identical by construction rather than by convention. What changes is
/// only where the three intermediates live.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_ffn_into(
    backend: &dyn crate::engine::backend::Backend,
    out: &mut Vec<f32>,
    scratch: &mut FfnScratch,
    normed: &[f32],
    n_tokens: usize,
    gate_w: &crate::engine::loader::QuantMatrix,
    up_w: &crate::engine::loader::QuantMatrix,
    down_w: &crate::engine::loader::QuantMatrix,
) {
    swiglu_ffn_limited_into(
        backend,
        out,
        scratch,
        normed,
        n_tokens,
        gate_w,
        up_w,
        down_w,
        SwigluLimit::None,
    );
}

/// [`swiglu_ffn_into`] under a [`SwigluLimit`] — the dense arm of a model
/// whose `swiglu_clamp_*` applies to its leading dense blocks as well as to
/// its experts (`glm5-next`). Plain [`swiglu_ffn_into`] is this with
/// [`SwigluLimit::None`], so there is one implementation and no second
/// place for the two to drift.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_ffn_limited_into(
    backend: &dyn crate::engine::backend::Backend,
    out: &mut Vec<f32>,
    scratch: &mut FfnScratch,
    normed: &[f32],
    n_tokens: usize,
    gate_w: &crate::engine::loader::QuantMatrix,
    up_w: &crate::engine::loader::QuantMatrix,
    down_w: &crate::engine::loader::QuantMatrix,
    limit: SwigluLimit,
) {
    let h = swiglu_gate_up_limited_into(backend, scratch, normed, n_tokens, gate_w, up_w, limit);
    backend.matmul_into(out, h, n_tokens, down_w);
}

/// The first half of [`swiglu_ffn_limited_into`] — the batched gate/up
/// dispatch and the gated product — returning the `[n_tokens, n_ff]`
/// intermediate the down projection reads, in `scratch`'s own buffer.
///
/// Split out for the one caller that has to touch that intermediate before
/// projecting it down: `qwen_hybrid::DenseFfn` on a Hadamard-folded file
/// rotates it into `ffn_down`'s basis first. Every other caller goes
/// through [`swiglu_ffn_limited_into`], which is this plus the projection.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_gate_up_limited_into<'s>(
    backend: &dyn crate::engine::backend::Backend,
    scratch: &'s mut FfnScratch,
    normed: &[f32],
    n_tokens: usize,
    gate_w: &crate::engine::loader::QuantMatrix,
    up_w: &crate::engine::loader::QuantMatrix,
    limit: SwigluLimit,
) -> &'s mut Vec<f32> {
    use crate::engine::backend::MatmulOp;
    backend.matmul_batch_into(
        &mut scratch.gate_up,
        &[
            MatmulOp {
                x: normed,
                n_tokens,
                w: gate_w,
            },
            MatmulOp {
                x: normed,
                n_tokens,
                w: up_w,
            },
        ],
    );
    // `split_at_mut` rather than the old pair of `pop`s: the buffers stay in
    // `scratch` so the next layer inherits their capacity.
    let (gate, up) = scratch.gate_up.split_at_mut(1);
    let gate = &mut gate[0];
    limit.apply_inplace(gate, &up[0]);
    gate
}

/// One MoE layer's weights, for [`swiglu_moe_ffn`].
///
/// Borrowed rather than owned so each architecture keeps its own layer
/// struct — what they share is the computation, not the layout.
pub struct SwigluMoe<'a> {
    /// `[n_embd, n_expert]` — the router.
    pub gate_inp: &'a crate::engine::loader::QuantMatrix,
    /// `exp_probs_b`, DeepSeek-V3's selection bias, when the file has one.
    pub exp_probs_b: Option<&'a [f32]>,
    pub gate_exps: &'a crate::engine::loader::ExpertQuantMatrix,
    pub up_exps: &'a crate::engine::loader::ExpertQuantMatrix,
    pub down_exps: &'a crate::engine::loader::ExpertQuantMatrix,
    /// The always-on shared expert, which reads the same input as the
    /// router and adds its whole output in. `None` for a model with none.
    pub shared: Option<SwigluSharedExpert<'a>>,
    /// `<arch>.swiglu_clamp_exp` for this layer — the routed experts'
    /// SwiGLU limit. `0` (the usual case) leaves the activation alone.
    pub clamp_exp: SwigluLimit,
    /// `<arch>.swiglu_clamp_shexp` for this layer — the same for the
    /// shared expert.
    pub clamp_shexp: SwigluLimit,
    /// Per-expert output scalars, for a file whose expert weights are
    /// stored without their tensor-wide scale (NVFP4's).
    pub scales: ExpertScales<'a>,
}

/// `ffn_{gate,up,down}_exps.scale` — one `f32` per expert multiplying that
/// projection's output, upstream's `build_lora_mm_id(.., *_exps_s)`. The
/// gate and up scales land **before** the activation, so they cannot be
/// folded into the router weight the way the down scale could.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertScales<'a> {
    pub gate: Option<&'a [f32]>,
    pub up: Option<&'a [f32]>,
    pub down: Option<&'a [f32]>,
}

impl ExpertScales<'_> {
    /// No scales: every projection is used as stored.
    pub const NONE: Self = Self {
        gate: None,
        up: None,
        down: None,
    };
}

/// `<arch>.swiglu_clamp_exp` / `_shexp` — upstream's optional SwiGLU limit,
/// and **which side of the SiLU it clamps the gate on**.
///
/// The up branch is clamped to `[-limit, limit]` either way. The gate is
/// not, and upstream branches on the architecture for it
/// (`arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_GLM5_NEXT || …` in both
/// `build_ffn` and `build_moe_ffn`), so the choice cannot be read off the
/// file. The two agree except where `silu(gate)` crosses the limit, which
/// makes picking the wrong one a small, quiet accuracy loss rather than an
/// error — the reason it is a type here and not a `bool` at a call site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SwigluLimit {
    /// Plain SwiGLU. What a file that declares no `swiglu_clamp_*` asks
    /// for, and what a declared limit at or below `1e-6` means.
    None,
    /// `min(silu(gate), limit) * clamp(up)` — the clamp lands on the
    /// activation.
    Activated(f32),
    /// `silu(min(gate, limit)) * clamp(up)` — the clamp lands on the gate
    /// before the activation. `deepseek4` and `glm5-next`.
    PreActivation(f32),
    /// gpt-oss's `swiglu_oai`: `g * sigmoid(alpha * g) * (u + 1)` with
    /// `g = min(gate, limit)` and `u = clamp(up, -limit, limit)` — a
    /// sharpened SiLU and a `+1` on the linear branch, not a clamp on
    /// plain SwiGLU. Upstream's `LLM_FFN_SWIGLU_OAI_MOE`, whose constants
    /// (`alpha = 1.702`, `limit = 7`) are in the graph, not the file —
    /// see [`Self::OAI`]. `minimax-m3` uses it everywhere.
    Oai { alpha: f32, limit: f32 },
}

impl SwigluLimit {
    /// [`Self::Oai`] at the constants upstream's `build_ffn` and
    /// `build_moe_ffn` hard-code for `LLM_FFN_SWIGLU_OAI_MOE`.
    pub const OAI: Self = Self::Oai {
        alpha: 1.702,
        limit: 7.0,
    };

    /// `swiglu_oai` for one element — ggml's `ggml_compute_forward_swiglu_oai`,
    /// `x / (1 + exp(-alpha * x)) * (y + 1)`.
    #[inline]
    fn oai(gate: f32, up: f32, alpha: f32, limit: f32) -> f32 {
        let x = gate.min(limit);
        let y = up.clamp(-limit, limit);
        x / (1.0 + (-alpha * x).exp()) * (y + 1.0)
    }

    /// [`Self::Activated`] for a real limit, [`Self::None`] for the `0.0` a
    /// missing `swiglu_clamp_*` entry reads as.
    pub fn activated(limit: f32) -> Self {
        if limit > 1e-6 {
            Self::Activated(limit)
        } else {
            Self::None
        }
    }

    /// [`Self::PreActivation`] on the same terms.
    pub fn pre_activation(limit: f32) -> Self {
        if limit > 1e-6 {
            Self::PreActivation(limit)
        } else {
            Self::None
        }
    }

    pub fn apply(self, gate: &[f32], up: &[f32]) -> Vec<f32> {
        debug_assert_eq!(gate.len(), up.len());
        match self {
            Self::None => gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| tensor::silu(g) * u)
                .collect(),
            Self::Activated(limit) => gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| tensor::silu(g).min(limit) * u.clamp(-limit, limit))
                .collect(),
            Self::PreActivation(limit) => gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| tensor::silu(g.min(limit)) * u.clamp(-limit, limit))
                .collect(),
            Self::Oai { alpha, limit } => gate
                .iter()
                .zip(up.iter())
                .map(|(&g, &u)| Self::oai(g, u, alpha, limit))
                .collect(),
        }
    }

    /// [`Self::apply`] over a gate buffer that is overwritten in place —
    /// what the dense FFN path wants, since its gate is already the
    /// caller's scratch.
    fn apply_inplace(self, gate: &mut [f32], up: &[f32]) {
        debug_assert_eq!(gate.len(), up.len());
        // Fanned out across the pool at prefill widths. Measured on the 27B
        // `PTQ1_0` at 8 threads: a 64-token prefill's `exp`s are worth it
        // (ttft 8.2 → 7.5 s), while a decode row of `n_ff` (17,408) is not
        // — a fork-join per layer for 50 µs of work cost decode 1.88 →
        // 1.78 tok/s. The threshold is a few tokens' worth of `n_ff`.
        const PAR_MIN: usize = 65536;
        const CHUNK: usize = 4096;
        if gate.len() >= PAR_MIN {
            use rayon::prelude::*;
            gate.par_chunks_mut(CHUNK)
                .zip(up.par_chunks(CHUNK))
                .for_each(|(g, u)| self.apply_inplace_serial(g, u));
        } else {
            self.apply_inplace_serial(gate, up);
        }
    }

    fn apply_inplace_serial(self, gate: &mut [f32], up: &[f32]) {
        match self {
            Self::None => {
                for g in gate.iter_mut() {
                    *g = tensor::silu(*g);
                }
                tensor::mul_inplace(gate, up);
            }
            Self::Activated(limit) => {
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = tensor::silu(*g).min(limit) * u.clamp(-limit, limit);
                }
            }
            Self::PreActivation(limit) => {
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = tensor::silu(g.min(limit)) * u.clamp(-limit, limit);
                }
            }
            Self::Oai { alpha, limit } => {
                for (g, &u) in gate.iter_mut().zip(up.iter()) {
                    *g = Self::oai(*g, u, alpha, limit);
                }
            }
        }
    }
}

fn swiglu_limited(gate: &[f32], up: &[f32], limit: SwigluLimit) -> Vec<f32> {
    limit.apply(gate, up)
}

/// Batch width at which a MoE layer's two FFN branches are evaluated
/// concurrently rather than one after the other, from
/// `ORANGU_MOE_OVERLAP_MIN_TOKENS`.
///
/// The branches use different processors — the shared MLP is device
/// matmuls, the routed branch is host `vecdot` — and running them in
/// sequence is why a MoE forward leaves both around 60% idle. Overlapping
/// them costs one worker blocked in `device.poll`, which is why it is a
/// width threshold and not a plain `true`.
///
/// **`1` — overlap at every width, including a single token.** An earlier
/// version defaulted to 24 on the reading that a decode step's narrow
/// fan-out could not spare a worker to a blocking `device.poll`. That
/// reading came from comparing two runs taken an hour apart, and it was
/// wrong: a *controlled* A/B through this variable, alternating the two
/// settings against one another and repeated, gives **6.19 against 6.72
/// tok/s — the overlap is +8.6% at decode** and reproduced to three
/// significant figures on the repeat. Prefill is +9.2% at 1024 tokens. The
/// two widths agree, so there is no crossover to place.
///
/// The threshold survives as the escape hatch and as the control for that
/// A/B: a large value restores the sequential form. Throughput on this
/// machine drifts several percent over a long session, which is what
/// produced the wrong reading — compare settings with `orangu-bench
/// --sweep`, never across sessions.
///
/// Lives here rather than in one architecture because the shape it exploits
/// — a device-side shared branch summed with a host-side routed branch — is
/// what *every* mixture-of-experts module in this directory builds.
/// Whether a mixture-of-experts layer should run its shared and routed
/// branches concurrently.
///
/// [`moe_overlap_min_tokens`]'s own reasoning names the condition: the overlap
/// exploits *"a device-side shared branch summed with a host-side routed
/// branch"*. Two branches on **different** processors wait out each other when
/// run in sequence, and a MoE forward that does leaves the GPU engine and the
/// CPU both around 60% idle.
///
/// Two branches on the *same* processor do not overlap at all. They are two
/// fan-outs competing for one thread pool, and `rayon::join` turns them into
/// exactly that: each wants every worker, neither gets them, and both finish
/// later than either would have alone. Measured on `qwen35moe` once
/// `engine::backend::host_matmul_threshold_bytes` had moved the shared branch
/// to the host — the shared stage went from **13 ms a token run in sequence to
/// 41 ms run "concurrently"**, and switching the join off was worth +8 to +12%
/// end to end.
///
/// So the question is not how wide the batch is, it is where the shared branch
/// will run — and that has to be answered before either branch starts, which is
/// what `backend::weights_prefer_host_matmul` is for. `shared` is the shared
/// expert's own weights; an architecture that passes none keeps the width rule
/// alone.
pub fn moe_overlap(
    backend: &dyn crate::engine::backend::Backend,
    n_tokens: usize,
    shared: &[&crate::engine::loader::QuantMatrix],
) -> bool {
    if n_tokens < moe_overlap_min_tokens() {
        return false;
    }
    if shared.is_empty() {
        return true;
    }
    // On the host either way — because the weight is on the host, because it
    // has no kernel for one of these types (`matmul_host_fallback` will send
    // it to the host), or because the size rule will.
    let shared_on_host = shared.iter().any(|w| backend.runs_on_host(w, n_tokens))
        || shared.iter().any(|w| !backend.supports_type(w.ggml_type()))
        || crate::engine::backend::weights_prefer_host_matmul(n_tokens, shared);
    !shared_on_host
}

pub fn moe_overlap_min_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_MOE_OVERLAP_MIN_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1)
    })
}

/// Whether `ORANGU_MOE_ROUTER_PER_TOKEN=1` asked for the router to run one
/// matmul per token — the control arm for [`moe_router_logits`], and the
/// form every module here except `gemma` used to carry unconditionally.
fn router_per_token() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_MOE_ROUTER_PER_TOKEN"))
}

/// Every token's router scores for one MoE layer — `[n_tokens, n_expert]`,
/// row-major — from **one** matmul over the whole batch.
///
/// `x` is `[n_tokens, gate_inp.in_dim]`, whatever normalization the
/// architecture applies to the layer input having already been done.
///
/// The per-token form this replaces submitted a `[1, n_embd] × [n_embd,
/// n_expert]` GEMV per token per MoE layer: at `pp 1024` that is a thousand
/// device round-trips a layer, each on the shape a GPU is worst at, to
/// produce a `[n_expert]` row that decides only *which experts run*. One
/// GEMM produces the same rows.
///
/// Not bit-identical to the per-token form at `n_tokens > 1`, for the reason
/// [`crate::engine::backend::Backend::matmul_decode`]'s doc comment gives —
/// the multi-token kernels sum in a different order and quantize activations
/// at a coarser granularity. That is the same trade every other prefill
/// matmul in the engine already makes, and it is confined to prefill:
/// a decode step is `n_tokens == 1` and takes the identical single-row path.
pub fn moe_router_logits(
    backend: &dyn crate::engine::backend::Backend,
    x: &[f32],
    n_tokens: usize,
    gate_inp: &crate::engine::loader::QuantMatrix,
) -> Vec<f32> {
    // Timed here rather than at each architecture's call site: every
    // mixture-of-experts model routes through this one function, so one scope
    // reports `ffn.router` for all of them. See `engine::decode_stages`.
    crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::FfnRouter, || {
        if n_tokens > 1 && !router_per_token() {
            return backend.matmul(x, n_tokens, gate_inp);
        }
        let in_dim = gate_inp.in_dim;
        (0..n_tokens)
            .flat_map(|t| backend.matmul(&x[t * in_dim..(t + 1) * in_dim], 1, gate_inp))
            .collect()
    })
}

/// Which experts each token selected, and with what weight, from the
/// `[n_tokens, n_expert]` block [`moe_router_logits`] returns.
///
/// Split from the matmul so the two can sit on opposite sides of a
/// `rayon::join`: the routing decides which experts run, so it is on the
/// routed branch's critical path either way, but the *matmul* in front of it
/// is a device submission that must not queue behind the shared branch's.
pub fn route_batch(
    routing: &ExpertRouting,
    logits: &[f32],
    n_tokens: usize,
    exp_probs_b: Option<&[f32]>,
) -> Vec<Vec<(usize, f32)>> {
    let n_expert = logits.len() / n_tokens.max(1);
    // Timed here for the same reason `moe_router_logits` is: every
    // architecture that routes through this helper reports `ffn.select`
    // without knowing the stage exists.
    crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::FfnSelect, || {
        (0..n_tokens)
            .map(|t| {
                let row = &logits[t * n_expert..(t + 1) * n_expert];
                let (selected, weights) = routing.route(row, exp_probs_b, None);
                selected.into_iter().zip(weights).collect()
            })
            .collect()
    })
}

/// The shared expert half of [`SwigluMoe`] — an ordinary SwiGLU FFN.
pub struct SwigluSharedExpert<'a> {
    pub gate: &'a crate::engine::loader::QuantMatrix,
    pub up: &'a crate::engine::loader::QuantMatrix,
    pub down: &'a crate::engine::loader::QuantMatrix,
}

/// The routed + shared-expert SwiGLU MoE FFN — upstream's `build_moe_ffn`
/// with `LLM_FFN_SILU`, plus the shared expert its callers add alongside.
///
/// One computation, shared by every architecture here whose experts run at
/// full width on the layer input: `engine::arch::glm` and
/// `engine::arch::bailingmoe`. (`kimi3`'s experts run in a *latent* space
/// and its activation is `situ`, not SwiGLU, so it keeps its own; the
/// Qwen 3.5 hybrid trunk's `MoeFfn` differs in its shared-expert gate.)
///
/// The routing decision — which experts, with what weight, under whatever
/// grouping the file declares — is entirely [`ExpertRouting::route`]'s, so
/// an architecture that only differs there differs nowhere here.
/// `ORANGU_MOE_TIME=1`: how long each branch of a mixture-of-experts FFN
/// takes, summed over the run and reported every 256 layer-calls.
fn moe_timing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ORANGU_MOE_TIME").is_ok_and(|v| v != "0"))
}

/// Times one branch of a mixture-of-experts FFN, from construction to drop.
///
/// The two branches run under `rayon::join`, so each one's own span is the
/// only meaningful figure — wall time across both would just be the slower.
struct MoeSpan {
    at: std::time::Instant,
    routed: bool,
}

impl MoeSpan {
    fn routed() -> Option<Self> {
        moe_timing().then(|| Self {
            at: std::time::Instant::now(),
            routed: true,
        })
    }

    fn shared() -> Option<Self> {
        moe_timing().then(|| Self {
            at: std::time::Instant::now(),
            routed: false,
        })
    }
}

impl Drop for MoeSpan {
    fn drop(&mut self) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        static ROUTED_NS: AtomicU64 = AtomicU64::new(0);
        static SHARED_NS: AtomicU64 = AtomicU64::new(0);
        static CALLS: AtomicU64 = AtomicU64::new(0);
        let ns = self.at.elapsed().as_nanos() as u64;
        if self.routed {
            ROUTED_NS.fetch_add(ns, Relaxed);
            let n = CALLS.fetch_add(1, Relaxed) + 1;
            if n.is_multiple_of(256) {
                let ms = |v: u64| v as f64 / (n as f64 * 1e6);
                eprintln!(
                    "orangu-server: [moe] {n} layer-calls: routed {:.1} ms, shared {:.1} ms each",
                    ms(ROUTED_NS.load(Relaxed)),
                    ms(SHARED_NS.load(Relaxed))
                );
            }
        } else {
            SHARED_NS.fetch_add(ns, Relaxed);
        }
    }
}

/// Whether a mixture-of-experts layer's shared expert may run on the NPU —
/// `ORANGU_NPU_MOE=0` says no.
///
/// It exists to be measured against: the alternative is comparing two
/// builds, and two builds differ by more than the thing under test. One
/// binary answering both ways is the only comparison that holds on a board
/// that drifts.
pub fn moe_shared_on_npu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !crate::engine::backend::tuning_profile::env_var("ORANGU_NPU_MOE").is_ok_and(|v| v == "0")
    })
}

#[allow(clippy::too_many_arguments)]
pub fn swiglu_moe_ffn(
    backend: &dyn crate::engine::backend::Backend,
    routing: &ExpertRouting,
    normed: &[f32],
    n_tokens: usize,
    n_embd: usize,
    moe: &SwigluMoe<'_>,
    il: usize,
) -> Vec<f32> {
    swiglu_moe_ffn_with(
        backend, routing, normed, normed, n_tokens, n_embd, moe, None, il,
    )
}

/// [`swiglu_moe_ffn`] for experts that do not read what the router reads,
/// and whose outputs may be normed before the router weights apply.
///
/// `router_in` is what [`moe_router_logits`] scores; `normed` is what the
/// experts (and any shared expert) read, `[n_tokens, n_embd]`. They are the
/// same slice for every full-width mixture. `muse-spark`'s experts run in a
/// latent space the router never sees — upstream passes its full-width
/// logits in as `probs_in` — so it hands the two over separately.
///
/// `post_exp_norm` is `build_moe_ffn`'s `(post_exp_norm, post_exp_norm_eps)`:
/// each selected expert's down projection is multiplied by the weight and
/// RMS-normed **before** its router weight scales it. The order matters — a
/// norm after the weighting would undo the weighting — so the experts are
/// evaluated at unit weight and each contribution is normed and weighted
/// here, which also keeps the grouped device path from summing them on the
/// card first.
#[allow(clippy::too_many_arguments)]
pub fn swiglu_moe_ffn_with(
    backend: &dyn crate::engine::backend::Backend,
    routing: &ExpertRouting,
    router_in: &[f32],
    normed: &[f32],
    n_tokens: usize,
    n_embd: usize,
    moe: &SwigluMoe<'_>,
    post_exp_norm: Option<(&[f32], f32)>,
    il: usize,
) -> Vec<f32> {
    // The shared expert's input, for the NPU compiler to calibrate on. It
    // is the same `normed` a dense block would capture, and the shared
    // expert is the only part of this FFN a static graph can take: the
    // routed experts are chosen per token.
    super::dump_ffn_input(il, n_tokens, normed);
    let mut out = vec![0f32; n_tokens * n_embd];
    let mut experts = crate::engine::moe_stats::LayerRecorder::for_tensors(&[
        moe.gate_exps,
        moe.up_exps,
        moe.down_exps,
    ]);
    // Route the whole batch first, so the union can be taken before any
    // expert's weights are read — see `evaluate_routed_experts` — and so the
    // router's own matmul is out of the way before the two branches below
    // overlap: it is a device submission at the head of an otherwise
    // host-side branch, and leaving it inside the parallel region puts it in
    // a queue behind the shared MLP's submissions on the same device.
    let logits = moe_router_logits(backend, router_in, n_tokens, moe.gate_inp);
    let mut selection = route_batch(routing, &logits, n_tokens, moe.exp_probs_b);
    // Trim to the expert budget *before* anything is recorded or read: the
    // counters should describe the work actually done, and a dropped
    // expert's weights must never be fetched.
    apply_expert_budget(&mut selection, moe.gate_exps);
    crate::engine::expert_store::read_ahead_selected(
        &selection,
        &[moe.gate_exps, moe.up_exps, moe.down_exps],
    );
    for picks in &selection {
        picks.iter().for_each(|&(e, _)| experts.select(e));
    }
    // With a per-expert norm the experts run at unit weight, and the real
    // weights are applied after the norm below.
    let unit_selection: Vec<Vec<(usize, f32)>>;
    let evaluated = if post_exp_norm.is_some() {
        unit_selection = selection
            .iter()
            .map(|picks| picks.iter().map(|&(e, _)| (e, 1.0)).collect())
            .collect();
        &unit_selection
    } else {
        &selection
    };

    // The GPU expert path batches the three projections across experts —
    // see `evaluate_routed_experts_batched`.
    //
    // A batch wide enough to pay for streaming the expert stacks takes the
    // grouped device GEMM (`expert_gemm_wide`), as gemma's and the Qwen 3.5
    // hybrid's mixtures already do: the whole routed feed-forward as one
    // submission per layer. The activation is fused onto the card only for
    // plain SwiGLU — a clamp is not one of the forms the card runs, so a
    // clamped mixture keeps the host's activation between the projections
    // and still gets the two GEMMs. Nor with a per-expert norm: a fused
    // layer may come back already summed, and each expert has to be normed
    // on its own.
    let fused = (matches!(moe.clamp_exp, SwigluLimit::None) && post_exp_norm.is_none())
        .then_some(FusedActivation::Swiglu);
    let routed_branch = || {
        let _span = MoeSpan::routed();
        if (gpu_experts() || expert_gemm_wide(selection.len())) && backend.as_wgpu().is_some() {
            evaluate_routed_experts_batched_views(
                backend,
                evaluated,
                normed,
                n_embd,
                Some(&ExpertProjection {
                    scale: moe.scales.gate,
                    ..ExpertProjection::whole(moe.gate_exps)
                }),
                &ExpertProjection {
                    scale: moe.scales.up,
                    ..ExpertProjection::whole(moe.up_exps)
                },
                &ExpertProjection {
                    scale: moe.scales.down,
                    ..ExpertProjection::whole(moe.down_exps)
                },
                None,
                fused,
                |gate, up| swiglu_limited(gate, up, moe.clamp_exp),
            )
        } else {
            evaluate_routed_experts(evaluated, |expert, members| {
                let inputs: Vec<&[f32]> = members
                    .iter()
                    .map(|&(t, _)| &normed[t * n_embd..(t + 1) * n_embd])
                    .collect();
                let gate = project_expert(
                    backend,
                    moe.gate_exps,
                    expert,
                    0,
                    moe.gate_exps.out_dim,
                    &inputs,
                );
                let up = project_expert(
                    backend,
                    moe.up_exps,
                    expert,
                    0,
                    moe.up_exps.out_dim,
                    &inputs,
                );
                let gate_scale = moe.scales.gate.map_or(1.0, |s| s[expert]);
                let up_scale = moe.scales.up.map_or(1.0, |s| s[expert]);
                let hidden: Vec<Vec<f32>> = gate
                    .into_iter()
                    .zip(up)
                    .map(|(mut gate, mut up)| {
                        if gate_scale != 1.0 {
                            gate.iter_mut().for_each(|v| *v *= gate_scale);
                        }
                        if up_scale != 1.0 {
                            up.iter_mut().for_each(|v| *v *= up_scale);
                        }
                        swiglu_limited(&gate, &up, moe.clamp_exp)
                    })
                    .collect();
                let hidden_refs: Vec<&[f32]> = hidden.iter().map(Vec::as_slice).collect();
                let down_scale = moe.scales.down.map_or(1.0, |s| s[expert]);
                project_expert(
                    backend,
                    moe.down_exps,
                    expert,
                    0,
                    moe.down_exps.out_dim,
                    &hidden_refs,
                )
                .into_iter()
                .zip(members)
                .map(|(mut contribution, &(_, weight))| {
                    let w = weight * down_scale;
                    contribution.iter_mut().for_each(|v| *v *= w);
                    contribution
                })
                .collect()
            })
        }
    };

    // The shared expert runs for every token at once. Its matrices are
    // exempt from the backend's up-front type check (see
    // `matmul_host_fallback`), so they must not go straight to the device.
    let shared_branch = || {
        let _span = MoeSpan::shared();
        moe.shared.as_ref().map(|shared| {
            // On the NPU when this layer's shared expert has been compiled
            // for this width. It is a plain gated feed-forward block, so it
            // needs nothing the dense path does not already have — and it
            // is the branch with the most to gain, because the routed
            // experts beside it are already using the host and the GPU.
            // Declining leaves the two host matmuls below, unchanged.
            // Only plain SwiGLU: the compiled graph has the activation
            // baked in, and a file that asks for a clamp is asking for
            // different arithmetic than the artifact computes.
            if moe_shared_on_npu()
                && matches!(moe.clamp_shexp, SwigluLimit::None)
                && let Some(npu) = crate::npu_ffn::service()
                && npu.has(il, n_tokens)
            {
                let mut out = Vec::new();
                if npu.forward_into(il, n_tokens, normed, &mut out) {
                    return out;
                }
            }
            let gate = matmul_host_fallback(backend, normed, n_tokens, shared.gate);
            let up = matmul_host_fallback(backend, normed, n_tokens, shared.up);
            let h = swiglu_limited(&gate, &up, moe.clamp_shexp);
            matmul_host_fallback(backend, &h, n_tokens, shared.down)
        })
    };

    // What the two branches cost, under `ORANGU_MOE_TIME=1`.
    //
    // The question it exists to answer is whether the routed experts are
    // worth moving to the device at all. They cannot be moved the way the
    // shared expert was — a graph has one static shape and cannot select an
    // expert per token, so each expert needs its own — and the price of
    // that is one dispatch per expert per layer. This board charges 2.24 ms
    // for a dispatch at width 16, which is the width a routed expert would
    // want (a token picks 8 of 128 experts, so an expert sees about a
    // sixteenth of a 128-token chunk), and there are 44.2 experts per
    // layer-call. That is 99 ms of dispatch per layer, 2.3 s per chunk —
    // worth paying only if the routed branch costs more than that today.

    // Nothing in one branch depends on the other — they read the same
    // `normed` and are summed below — and they use *different processors*:
    // the shared MLP is three device matmuls, the routed branch is host
    // `vecdot` over a `par_iter`. Run in sequence each waits out the other,
    // which is why a MoE forward leaves the GPU engine and the CPU both
    // around 60% idle. See [`moe_overlap_min_tokens`] for the measurement
    // and for the control that restores the sequential form.
    //
    // `rayon::join` rather than a thread: the routed branch is itself a
    // `par_iter` over experts, so it has to run on the pool that owns those
    // workers, and the shared branch's blocking device polls then occupy one
    // worker while the rest keep evaluating experts. `join` returns a pair,
    // not a race, and each branch is internally deterministic, so the sum
    // below does not depend on which finishes first.
    let overlap = moe.shared.as_ref().is_some_and(|shared| {
        moe_overlap(backend, n_tokens, &[shared.gate, shared.up, shared.down])
    });
    let (shared_out, mut contribs) = if overlap {
        rayon::join(shared_branch, routed_branch)
    } else {
        (shared_branch(), routed_branch())
    };
    if let Some((norm, eps)) = post_exp_norm {
        // `[token][selection rank]`, in router order — the unfused paths'
        // contract — so each contribution lines up with its own weight.
        for (picks, row) in selection.iter().zip(contribs.iter_mut()) {
            for (&(_, weight), contrib) in picks.iter().zip(row.iter_mut()) {
                tensor::mul_inplace(contrib, norm);
                rms_norm_rows(contrib, n_embd, eps);
                contrib.iter_mut().for_each(|v| *v *= weight);
            }
        }
    }
    if let Some(shared_out) = shared_out {
        out = shared_out;
    }
    experts.loaded_once_per_distinct_expert();

    for t in 0..n_tokens {
        let dst = &mut out[t * n_embd..(t + 1) * n_embd];
        for contrib in &contribs[t] {
            tensor::add_inplace(dst, contrib);
        }
    }
    experts.commit(n_tokens);
    out
}

/// `Backend::matmul`, falling back to the host when the selected backend has
/// no kernel for this tensor's quantization.
///
/// Needed for exactly one class of tensor. `engine::backend::
/// unsupported_tensor_types` rejects a GPU backend outright if the model
/// carries a type it lacks — so every ordinary weight is guaranteed, by the
/// time a forward pass runs, to be one the device can take, and a plain
/// `backend.matmul` on one cannot meet a gap. The exception is the set
/// `engine::backend::is_cpu_only_tensor` names: the expert stacks and the
/// **shared-expert** matrices are exempt from that check on purpose, so that
/// a low-bit mixture-of-experts file still gets a GPU for the rest of the
/// model rather than being pushed onto the host wholesale.
///
/// That exemption is what makes this function necessary: a shared expert can
/// be a type the device has no shader for, and `VulkanBackend` *panics* on
/// that rather than returning zeros. So every shared-expert matmul has to go
/// through here. `qwen_hybrid::MoeFfn` — which is what `qwen35moe` and
/// `qwen3next` both run — carries its own copy of this check for the same
/// reason, spelled out inline because it also decides which backend the
/// `down` projection goes to.
pub fn matmul_host_fallback(
    backend: &dyn crate::engine::backend::Backend,
    x: &[f32],
    n_tokens: usize,
    w: &crate::engine::loader::QuantMatrix,
) -> Vec<f32> {
    let mut out = Vec::new();
    matmul_host_fallback_into(&mut out, backend, x, n_tokens, w);
    out
}

/// [`matmul_host_fallback`] into a caller-owned buffer — see
/// `Backend::matmul_into`. The allocating form is a wrapper over this, so
/// the routing decision lives in exactly one place.
pub fn matmul_host_fallback_into(
    out: &mut Vec<f32>,
    backend: &dyn crate::engine::backend::Backend,
    x: &[f32],
    n_tokens: usize,
    w: &crate::engine::loader::QuantMatrix,
) {
    use crate::engine::backend::Backend as _;
    if backend.supports_type(w.ggml_type()) {
        backend.matmul_into(out, x, n_tokens, w);
    } else {
        crate::engine::backend::CpuBackend.matmul_into(out, x, n_tokens, w);
    }
}

/// Whether `ORANGU_GPU_EXPERTS=1` asked for routed-expert matmuls to go to
/// the GPU instead of the host AVX2/rayon path.
///
/// **Off by default, and a measurement knob before it is a feature.** The
/// open question a device expert tier rests on is whether a GPU expert
/// matmul beats `engine::vecdot`'s tuned host path *at all* — colibri, the
/// only engine either reference tree has that ships such a tier, concludes
/// it "earns its VRAM only when the CPU is the weak link". This routes
/// every routed expert to the device so that question can be answered
/// before a residency policy, a heat profile and a batched dispatch are
/// built on top of the assumption that it can.
///
/// It deliberately does **no** residency management: every expert it
/// touches lands in the backend's weight arena, which never evicts. On a
/// model whose experts exceed VRAM that is driver paging, and the number it
/// produces is meaningless. Point it at a device that can hold them.
/// Whether `ORANGU_EXPERT_STREAM=1` asked for routed-expert weights to be
/// **streamed** into a bounded device region per call, instead of admitting a
/// fixed subset of them to the permanent arena up front.
///
/// Separate from [`gpu_experts`] on purpose: that knob decides whether expert
/// matmuls go to the device at all, this one decides how their weights get
/// there. Both are off by default, and this one implies nothing on its own —
/// it only widens what `gpu_experts` can reach, from the ~12% of a large
/// model's experts that fit a card to all of them.
pub fn expert_streaming() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag("ORANGU_EXPERT_STREAM"))
}

/// Opens a per-dispatch device-timing span over a forward pass that spans
/// submissions, and closes it when dropped.
///
/// The chains that record a whole step into one encoder resolve their own
/// timestamps; the **step-by-step** path does not, because no single
/// encoder covers it. Every mixture takes that path — a routed
/// feed-forward is a per-token choice no chain can record — so the
/// per-op device table was blank for exactly the models whose kernels most
/// need reading, at prefill and at decode alike.
///
/// Nothing without the timer (`ORANGU_GPU_TIMESTAMPS=ops`): both calls are
/// no-ops, and closing one costs a submission and a wait, which is why it
/// is opt-in rather than always on.
pub struct OpSpan<'a> {
    vulkan: &'a crate::engine::backend::vulkan::VulkanBackend,
    start_pos: usize,
}

impl<'a> OpSpan<'a> {
    pub fn open(
        backend: &'a dyn crate::engine::backend::Backend,
        start_pos: usize,
    ) -> Option<Self> {
        let vulkan = backend.as_wgpu()?;
        vulkan.begin_op_span();
        Some(Self { vulkan, start_pos })
    }
}

impl Drop for OpSpan<'_> {
    fn drop(&mut self) {
        self.vulkan.finish_op_span(self.start_pos);
    }
}

/// Holds the card's clock up across a decode step whose turns alternate
/// between the host and the card (`ORANGU_CLOCK_HOLD`, on unless `0`) —
/// see `backend::vulkan_clock`. Returns a guard that releases the hold
/// when dropped; nothing without a Vulkan device or on a wider step.
pub fn hold_clock_for_step(
    backend: &dyn crate::engine::backend::Backend,
    n_tokens: usize,
) -> Option<ClockHoldGuard<'_>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_CLOCK_HOLD"));
    if !on || n_tokens != 1 {
        return None;
    }
    // A split model's wrapper answers `as_wgpu` with nothing, and a
    // split dense model is not armed on purpose: its token is mostly the
    // host's row dots, the card's share too small for the hold to pay
    // (measured level to 12% behind, the holder's power taken from the
    // host on a shared budget). The mixtures, whose device share is half
    // the token, are what this is for.
    let vulkan = backend.as_wgpu()?;
    vulkan.hold_clock(true);
    Some(ClockHoldGuard { held: vec![vulkan] })
}

/// [`hold_clock_for_step`] for a mixture that may be split: every card in
/// `devices` — those the model's layers were placed on — is held, at any
/// width. The host's routed experts sit between a card's turns whatever the
/// placement, which is what parks it.
pub fn hold_clocks_for_mixture<'a>(
    backend: &'a dyn crate::engine::backend::Backend,
    devices: &[usize],
) -> Option<ClockHoldGuard<'a>> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_CLOCK_HOLD")) {
        return None;
    }
    let held: Vec<_> = devices
        .iter()
        .filter_map(|&device| backend.as_wgpu_on(device))
        .collect();
    held.iter().for_each(|vulkan| vulkan.hold_clock(true));
    (!held.is_empty()).then_some(ClockHoldGuard { held })
}

pub struct ClockHoldGuard<'a> {
    held: Vec<&'a crate::engine::backend::vulkan::VulkanBackend>,
}

impl Drop for ClockHoldGuard<'_> {
    fn drop(&mut self) {
        self.held.iter().for_each(|vulkan| vulkan.hold_clock(false));
    }
}

/// The KV cache one token costs across a file's layers, in `f32`
/// elements, before the model is built — what a requested context is
/// priced from. The plain form is `n_layer · n_head_kv · head_dim · 2`;
/// gemma's layers differ in heads and head width along the depth
/// (`gemma::kv_elements_per_token`), and a plain count over-prices it.
pub fn kv_elements_per_token(loaded: &crate::engine::loader::LoadedModel) -> usize {
    match crate::engine::loader::resolve_arch_family(&loaded.config.architecture) {
        Ok(crate::engine::loader::ArchFamily::Gemma) => gemma::kv_elements_per_token(loaded),
        _ => loaded.config.n_layer * loaded.config.n_head_kv * loaded.config.head_dim * 2,
    }
}

/// The `f32` elements one token's rows take in host pages, every layer's.
pub fn kv_host_elements_per_token(loaded: &crate::engine::loader::LoadedModel) -> usize {
    match crate::engine::loader::resolve_arch_family(&loaded.config.architecture) {
        Ok(crate::engine::loader::ArchFamily::Gemma) => gemma::kv_host_elements_per_token(loaded),
        _ => kv_elements_per_token(loaded),
    }
}

/// The other half of [`kv_elements_per_token`]: what one request's mirror
/// holds whatever its context — the windowed layers' rings, on a family
/// that keeps them (`gemma::kv_fixed_elements`); zero elsewhere.
pub fn kv_fixed_elements(loaded: &crate::engine::loader::LoadedModel, context: usize) -> usize {
    match crate::engine::loader::resolve_arch_family(&loaded.config.architecture) {
        Ok(crate::engine::loader::ArchFamily::Gemma) => gemma::kv_fixed_elements(loaded, context),
        _ => 0,
    }
}

/// Reserves the expert streaming region the grouped device GEMM will need,
/// sized for the largest projection stack of any layer (`stacks`: each
/// layer's gate+up bytes and its down bytes), **now**, ahead of the
/// weights: what is allocated first is what lands in the card's own
/// memory, and a region that arrives after the weights have filled the
/// card lands in host memory, where every expert dispatch reads it across
/// the bus. Nothing without the grouped path (`expert_gemm_min_tokens`
/// zero, or no device).
pub fn reserve_expert_region(
    backend: &dyn crate::engine::backend::Backend,
    stacks: impl Iterator<Item = u64>,
) {
    if expert_gemm_min_tokens() == 0 {
        return;
    }
    let Some(vulkan) = backend.as_wgpu() else {
        return;
    };
    let largest = stacks.max().unwrap_or(0);
    if largest == 0 {
        return;
    }
    let region = vulkan.expert_region_bytes_for(largest);
    if region > vulkan.stream_region_limit() {
        // Uploaded whole, a stack this large cannot be one device buffer;
        // `VulkanBackend::serves_experts` declines it, so the routed
        // experts run on the host and no region is held for them.
        log::info!(
            "orangu-server: [vulkan] expert stacks of up to {} exceed the largest buffer the \
             device binds ({}); routed experts run on the host",
            crate::format::format_bytes(largest),
            crate::format::format_bytes(vulkan.stream_region_limit())
        );
        return;
    }
    log::info!(
        "orangu-server: [vulkan] expert streaming region {} for stacks of up to {}",
        crate::format::format_bytes(region),
        crate::format::format_bytes(largest)
    );
    vulkan.reserve_stream_region(region);
    EXPERT_REGION_RESERVED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether a loaded model reserved an expert streaming region — that is,
/// whether its routed experts can run on the card at all. Recorded by
/// [`reserve_expert_region`], read by the prefill chunker, which must not
/// size a chunk below the width that path needs.
static EXPERT_REGION_RESERVED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// See [`EXPERT_REGION_RESERVED`].
pub fn expert_region_reserved() -> bool {
    EXPERT_REGION_RESERVED.load(std::sync::atomic::Ordering::Relaxed)
}

/// How wide this file wants its prefill chunks, or `None` for the default —
/// answered from the metadata alone, because the caller asks before the
/// layers are placed (the KV estimate and the sliding-window ring are sized
/// from the answer).
///
/// A mixture pays for streaming a layer's expert stack once per pass, so
/// fewer, wider passes move proportionally fewer bytes across the bus. A
/// file with a sliding window is left alone: its ring mirrors are sized as
/// the window plus one chunk, so widening the chunk there buys prefill rate
/// with device memory that the context depends on — a different trade from
/// this one, and not one to make on a model's behalf. The exception is a
/// family that prefills in full-width passes ([`prefill_in_full_width`]):
/// its window lives in the host cache, with no device ring to size.
pub fn prefill_chunk_tokens_for(loaded: &crate::engine::loader::LoadedModel) -> Option<usize> {
    let mixture = loaded.metadata_u64("expert_count").unwrap_or(0) > 0;
    let windowed = loaded.metadata_u64("attention.sliding_window").unwrap_or(0) > 0;
    (mixture && (!windowed || prefill_in_full_width(loaded))).then_some(EXPERT_STREAM_CHUNK_TOKENS)
}

/// Whether this file's prompts are prefilled in full-width chunks rather than
/// chunks sized to the per-submission time budget.
///
/// DeepSeek-V4.1 reads every layer's routed experts — most of a file of
/// hundreds of gigabytes — on each pass, from storage when the file is larger
/// than memory. A pass then costs minutes whatever its width, so no chunk
/// meets the budget and the sizer narrows to its floor: a 1,440-token prompt
/// becomes some ninety passes, each paying the whole read. Full-width chunks
/// pay it once per [`EXPERT_STREAM_CHUNK_TOKENS`].
pub fn prefill_in_full_width(loaded: &crate::engine::loader::LoadedModel) -> bool {
    matches!(
        crate::engine::loader::resolve_arch_family(&loaded.config.architecture),
        Ok(crate::engine::loader::ArchFamily::Deepseek41)
    )
}

/// The prefill chunk width a mixture whose experts stream to the card is
/// given, unless an operator named one. Wide enough that a chat-length
/// prompt is one or two passes rather than five; bounded so that one pass
/// still finishes well inside the driver's limit for a submission.
const EXPERT_STREAM_CHUNK_TOKENS: usize = 2048;

/// What one routed expert costs on the card in a wide pass (its bytes over
/// the bus and its share of the GEMMs), and what one routed row costs on
/// the host, in nanoseconds — learned from the passes run, so the split
/// follows this machine's bus and cores rather than a guess.
static MOE_DEVICE_NS_PER_EXPERT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(360_000);
static MOE_HOST_NS_PER_ROW: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(40_000);

/// Which of a wide pass's expert groups run on the host beside the card's
/// submission (`ORANGU_MOE_HOST_SPLIT`, on unless `0`): the groups with the
/// fewest tokens, taken while the host's share stays inside what the
/// card's remaining share costs, so the two finish together. A group on
/// the card costs its expert's bytes over the bus whatever its tokens; on
/// the host, a cost per token. None where `allowed` is false (a gate or up
/// scale the host path does not apply).
fn moe_host_split(members: &[Vec<(usize, f32)>], allowed: bool) -> Vec<bool> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on =
        *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_MOE_HOST_SPLIT"));
    if !on || !allowed {
        return vec![false; members.len()];
    }
    moe_host_split_at(
        members,
        MOE_DEVICE_NS_PER_EXPERT.load(std::sync::atomic::Ordering::Relaxed) as f64,
        MOE_HOST_NS_PER_ROW.load(std::sync::atomic::Ordering::Relaxed) as f64,
    )
}

/// [`moe_host_split`] at given costs: `per_expert` nanoseconds a group on
/// the card, `per_row` a token's row on the host.
fn moe_host_split_at(members: &[Vec<(usize, f32)>], per_expert: f64, per_row: f64) -> Vec<bool> {
    let mut host = vec![false; members.len()];
    let mut order: Vec<usize> = (0..members.len()).collect();
    order.sort_by_key(|&g| (members[g].len(), g));
    let mut device = per_expert * members.len() as f64;
    let mut on_host = 0.0;
    for g in order {
        let cost = per_row * members[g].len() as f64;
        if on_host + cost > device - per_expert {
            break;
        }
        on_host += cost;
        device -= per_expert;
        host[g] = true;
    }
    host
}

/// Folds one pass's timings into [`moe_host_split`]'s costs: the card's
/// time over its experts, the host's over its rows, each where that side
/// ran enough work to be a measurement.
fn moe_host_split_learn(
    device: Option<(std::time::Duration, usize)>,
    host: Option<(std::time::Duration, usize)>,
) {
    let fold = |cost: &std::sync::atomic::AtomicU64, sample: u128| {
        let old = cost.load(std::sync::atomic::Ordering::Relaxed) as u128;
        let new = (3 * old + sample) / 4;
        cost.store(new.max(1) as u64, std::sync::atomic::Ordering::Relaxed);
    };
    if let Some((t, experts)) = device
        && experts >= 8
    {
        fold(&MOE_DEVICE_NS_PER_EXPERT, t.as_nanos() / experts as u128);
    }
    if let Some((t, rows)) = host
        && rows >= 16
    {
        fold(&MOE_HOST_NS_PER_ROW, t.as_nanos() / rows as u128);
    }
}

/// The host's share of a split pass ([`moe_host_split`]): each group's
/// gate/up projections, the activation and the down projection on the CPU,
/// and every member token's contribution weighted by its routing weight
/// and the expert's down scale — `(token, row)` pairs, in group order.
#[allow(clippy::too_many_arguments)]
fn host_expert_contributions(
    groups: &[usize],
    experts: &[usize],
    members: &[Vec<(usize, f32)>],
    hidden: &[f32],
    n_embd: usize,
    gate: Option<&ExpertProjection<'_>>,
    up: &ExpertProjection<'_>,
    down: &ExpertProjection<'_>,
    activate: &(impl Fn(&[f32], &[f32]) -> Vec<f32> + Sync),
) -> Vec<(usize, Vec<f32>)> {
    let cpu = crate::engine::backend::CpuBackend;
    let per_group: Vec<Vec<(usize, Vec<f32>)>> = groups
        .par_iter()
        .map(|&g| {
            let expert = experts[g];
            let inputs: Vec<&[f32]> = members[g]
                .iter()
                .map(|&(t, _)| &hidden[t * n_embd..(t + 1) * n_embd])
                .collect();
            let gate_out =
                gate.map(|p| project_expert(&cpu, p.exps, expert, p.first_row, p.n_rows, &inputs));
            let up_out = project_expert(&cpu, up.exps, expert, up.first_row, up.n_rows, &inputs);
            let hidden_rows: Vec<Vec<f32>> = up_out
                .iter()
                .enumerate()
                .map(|(i, u)| {
                    let g = gate_out.as_ref().map_or(&[][..], |o| o[i].as_slice());
                    activate(g, u)
                })
                .collect();
            let refs: Vec<&[f32]> = hidden_rows.iter().map(Vec::as_slice).collect();
            let out = project_expert(&cpu, down.exps, expert, down.first_row, down.n_rows, &refs);
            let expert_scale = down.scale.map_or(1.0, |s| s[expert]);
            members[g]
                .iter()
                .zip(out)
                .map(|(&(token, weight), mut row)| {
                    let w = weight * expert_scale;
                    row.iter_mut().for_each(|v| *v *= w);
                    (token, row)
                })
                .collect()
        })
        .collect();
    per_group.into_iter().flatten().collect()
}

/// The narrowest batch at which a layer's routed experts run as one
/// indexed GEMM per projection on the card, the expert stack streamed there
/// once per batch — `ORANGU_EXPERT_GEMM_TOKENS`, default
/// [`EXPERT_GEMM_TOKENS_DEFAULT`]; `0` keeps the experts on the host at
/// every width.
///
/// Below it the host's per-expert GEMM wins: the stack is hundreds of MiB
/// per layer and crosses the bus whatever the batch, while the host's cost
/// is per token. Measured on a 26B-A4B file: the host at 0.55 ms per token
/// per layer against the card's ~120 ms per layer fixed (the copies and
/// the turn) plus ~10 ms per 128 tokens — level near 220 tokens, 9% behind
/// at 158, 33% ahead at 574.
pub fn expert_gemm_min_tokens() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_EXPERT_GEMM_TOKENS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(EXPERT_GEMM_TOKENS_DEFAULT)
    })
}

/// Whether `ORANGU_EXPERT_GEMM_TOKENS` is set — an operator's width, which
/// overrides a model's own choice to keep its experts on the host.
pub fn expert_gemm_tokens_set() -> bool {
    crate::engine::backend::tuning_profile::env_var("ORANGU_EXPERT_GEMM_TOKENS").is_ok()
}

/// Where the streamed expert GEMM overtakes the host — measured, see the
/// server manual's row for the knob.
const EXPERT_GEMM_TOKENS_DEFAULT: usize = 256;

/// Whether a batch of `n_tokens` is wide enough for the grouped expert GEMM
/// — what an architecture asks before taking the batched helper for it.
pub fn expert_gemm_wide(n_tokens: usize) -> bool {
    let min = expert_gemm_min_tokens();
    min > 0 && n_tokens >= min
}

pub fn gpu_experts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| env_flag("ORANGU_GPU_EXPERTS"))
}

/// An on/off knob that reads `0` as **off** rather than as "set, therefore
/// on".
///
/// Presence alone is the usual convention here and is right for a knob one
/// exports by hand. It is wrong for one that gets **swept**: `--sweep
/// VAR=0,1` sets the variable at every point, so a presence test reports the
/// feature on for the control arm too and the A/B silently compares the
/// feature against itself — which is not visible in the result, only in the
/// two arms agreeing suspiciously well.
fn env_flag(name: &str) -> bool {
    flag_is_on(std::env::var(name).ok().as_deref())
}

/// [`env_flag`]'s decision, separated from the environment so it can be
/// tested without one test's `set_var` reaching another's thread.
fn flag_is_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "no" | "off" | "false"
        )
    })
}

/// Whether one routed expert may be dispatched to the device.
///
/// All four terms are necessary, and `resident` is the one that is easy to
/// leave out — it is also the only one that fails *silently and expensively*
/// when it is missing. `VulkanBackend::weight_buffer`'s arena never evicts,
/// so an expert that reaches the device stays there for the model's life;
/// `main::plan_expert_tier` therefore chooses a bounded resident set up
/// front, and this flag is that decision. Dispatching without consulting it
/// does not merely ignore the plan, it *inverts* it: every expert the
/// routing touches is admitted, the arena grows past the budget the tier was
/// given, and the driver starts paging device memory on a path whose whole
/// purpose was to avoid host traffic. `evaluate_routed_experts_batched`
/// consults it for the architectures that take the batched path; this is the
/// same check for the ones that do not.
///
/// Split out from [`gpu_project_expert`] so the policy can be pinned by a
/// test on a machine with no GPU, where the call site's other terms are
/// unreachable.
fn device_expert_admissible(enabled: bool, has_gpu: bool, kernel: bool, resident: bool) -> bool {
    enabled && has_gpu && kernel && resident
}

/// One expert's projection on the GPU, or `None` to take the host path.
///
/// The whole of the dispatch: an expert's rows are contiguous in the
/// stacked tensor, so `ExpertQuantMatrix::expert_matrix` views them as an
/// ordinary `QuantMatrix` and `Backend::matmul` already knows what to do
/// with one — no kernel is written for this path, it reuses the matmul
/// kernel the backend already compiled for that quantization.
///
/// Returns `None` — the host path — when the knob is off, the backend has
/// no GPU, the backend has no kernel for this quantization, or the expert
/// is not one the device tier holds. The residency term is what keeps the
/// tier a tier.
///
/// **The kernel term is not the reason the tier does not pay.** On Vulkan it
/// excludes three `IQ1_*` quantizations that are not ggml's own ids and the
/// two FP8 types, and the whole `IQ` range that large mixture-of-experts files are shipped in is
/// *not* among them — `Backend::supports_type`'s own doc names the excluded
/// set per backend and points at the test that pins it. So a routed
/// expert in an ordinary low-bit file reaches this path; what it then meets is
/// the dispatch shape `VulkanBackend::matmul_batch` describes, which is where
/// the measured loss recorded in `engine::expert_tier` comes from.
///
/// This paragraph used to say the opposite — that the `IQ*` types the Vulkan
/// backend lacks are exactly the ones large MoE models ship in — while the
/// paragraph above it simultaneously claimed every backend had a kernel for
/// every expert quantization. Both were wrong, they contradicted each other,
/// and the code between them went on compiling either way, because
/// `supports_type` is a lookup in a `const` array and no test compared that
/// array to anything. It stayed wrong long enough that an outside reader of
/// this source scoped a critical task around building kernels that already
/// existed. **A doc comment is part of the source, and this one was lying —
/// twice, in opposite directions.**
fn gpu_project_expert(
    backend: &dyn crate::engine::backend::Backend,
    weights: &crate::engine::loader::ExpertQuantMatrix,
    expert: usize,
    first_row: usize,
    n_rows: usize,
    inputs: &[&[f32]],
) -> Option<Vec<Vec<f32>>> {
    if !device_expert_admissible(
        gpu_experts(),
        backend.as_wgpu().is_some(),
        backend.supports_type(weights.ggml_type()),
        weights.is_device_resident(expert),
    ) {
        return None;
    }
    let in_dim = weights.in_dim;
    let mut x = Vec::with_capacity(inputs.len() * in_dim);
    for input in inputs {
        debug_assert_eq!(input.len(), in_dim);
        x.extend_from_slice(input);
    }
    let view = weights.expert_matrix(expert).rows(first_row, n_rows);
    // `matmul`, not `matmul_decode`: this is the same shape a prefill
    // matmul has — several independent input rows against one weight — and
    // the decode entry point exists for a *batch of sequences*, which these
    // rows are not.
    let y = backend.matmul(&x, inputs.len(), &view);
    Some(
        (0..inputs.len())
            .map(|t| y[t * n_rows..(t + 1) * n_rows].to_vec())
            .collect(),
    )
}

/// One expert matrix applied to every token routed to that expert,
/// dequantizing each row **exactly once** and never holding more than a few
/// rows at a time.
///
/// Returns `[input][n_rows]` — one output vector per input, in the order the
/// inputs were given.
///
/// The obvious way to reuse a row across several tokens is to dequantize the
/// whole expert first and then loop the tokens over it. That costs
/// `n_rows * in_dim` floats held live per expert — on GLM-5.2's dimensions,
/// **94 MB for one expert's three matrices**, times however many experts rayon
/// is evaluating at once. At decode, where an expert has exactly one token, all
/// of it is materialized to serve a single dot product per row. Inverting the
/// loops gets the same reuse for a row at a time: dequantize row `o`, dot it
/// against every input while it is still in cache, drop it.
///
/// Parallel over *rows*, which is where the width is — an expert has thousands
/// of rows and (at decode) one input. Each output element is an independent dot
/// product, so no accumulation crosses a task boundary and the result does not
/// depend on how rayon splits the range.
///
/// `first_row`/`n_rows` name a slice of the matrix's rows, for the
/// architectures whose gate and up projections share one fused tensor
/// (`gemma-4-26B-A4B`'s `ffn_gate_up_exps`, whose first half is the gate and
/// second half the up).
pub fn project_expert(
    backend: &dyn crate::engine::backend::Backend,
    weights: &crate::engine::loader::ExpertQuantMatrix,
    expert: usize,
    first_row: usize,
    n_rows: usize,
    inputs: &[&[f32]],
) -> Vec<Vec<f32>> {
    let n_inputs = inputs.len();
    if n_inputs == 0 {
        return Vec::new();
    }
    if let Some(out) = gpu_project_expert(backend, weights, expert, first_row, n_rows, inputs) {
        return out;
    }
    if crate::engine::importance::recording() {
        crate::engine::importance::record(
            weights.expert_span(expert).as_ptr() as usize + first_row * weights.row_bytes(),
            weights.in_dim,
            n_rows,
            inputs.iter().copied(),
        );
    }
    // Row-major in the *row* index: one contiguous run of `n_inputs` outputs
    // per row, so a task owns a disjoint slice and writes it without
    // synchronization. Transposed to per-input vectors on the way out, since
    // that is what every caller's activation math wants.
    // Claimed for the whole projection, not per row: the lease is what a
    // residency policy holds still while these bytes are read, and a policy
    // that could evict between row 3 and row 4 would be no policy at all.
    let lease = crate::engine::expert_store::global().acquire(weights, expert);
    // The tier's copy when it has one, the mapping otherwise. Identical bytes
    // either way — the tier holds a copy of exactly these — so which side
    // serves a row cannot change a single output value.
    let raw = lease.bytes().unwrap_or_else(|| weights.expert_span(expert));

    let ggml_type = weights.ggml_type();
    let in_dim = weights.in_dim;
    let row_bytes = weights.row_bytes();
    let row = |index: usize| {
        let offset = (first_row + index) * row_bytes;
        &raw[offset..offset + row_bytes]
    };

    let mut by_row = vec![0f32; n_rows * n_inputs];
    if vecdot::supports(ggml_type, in_dim) {
        // The integer-dot kernels `engine::backend::cpu` already uses for
        // every dense matmul, applied to the one matmul that was still
        // dequantizing to `f32` first.
        //
        // That mattered more here than anywhere else: a routed expert's rows
        // are read once and thrown away, so the `f32` row was pure overhead —
        // materialized, dotted once per token, discarded. On a
        // `nemotron_h_moe` decode profile `quant::dequantize_into` under this
        // function was **60% of all CPU time**, and it is the same shape for
        // every mixture-of-experts family here.
        //
        // The activation quantization this introduces is the same one the
        // dense path has always used, so an expert's arithmetic is now
        // consistent with the rest of the layer rather than more precise than
        // it.
        if n_inputs == 1 {
            // GEMV: the fused per-row kernels, which never spill an unpacked
            // row to memory. `engine::backend::cpu` documents why that beats
            // the unpack-once form when there is only one activation to
            // amortize it over.
            if vecdot::supports_k_row(ggml_type, in_dim) {
                let act = vecdot::quantize_act_k_row(inputs[0]);
                // See `backend::matmul_min_rows`: an expert's row here is
                // 288-1152 bytes, so one row per task is a job that costs more
                // to hand out than to run.
                by_row
                    .par_chunks_mut(1)
                    .with_min_len(crate::engine::backend::matmul_min_rows())
                    .enumerate()
                    .for_each(|(index, out)| {
                        out[0] = vecdot::dot_k_row(ggml_type, row(index), &act);
                    });
            } else {
                let act = vecdot::quantize_act(inputs[0]);
                by_row
                    .par_chunks_mut(1)
                    .with_min_len(crate::engine::backend::matmul_min_rows())
                    .enumerate()
                    .for_each(|(index, out)| {
                        out[0] = vecdot::dot_row(ggml_type, row(index), &act);
                    });
            }
        } else {
            // GEMM, K-quants: the dense matmul's own kernels over this
            // expert's rows — a few tokens a raw-row pass, more the tiled
            // GEMM (a quad of rows against a token tile, `i32` across the
            // super-block). The per-row form below re-widens every token's
            // activations for every row.
            if vecdot::supports_k(ggml_type, in_dim) && expert_k_gemm() {
                let mut x = Vec::with_capacity(n_inputs * in_dim);
                for input in inputs {
                    x.extend_from_slice(input);
                }
                let span = &raw[first_row * row_bytes..(first_row + n_rows) * row_bytes];
                let mut out = Vec::new();
                if crate::engine::backend::CpuBackend::matmul_k_raw_into(
                    &mut out, &x, n_inputs, ggml_type, span, row_bytes, in_dim, n_rows,
                ) {
                    return out.chunks_exact(n_rows).map(<[f32]>::to_vec).collect();
                }
            }
            // GEMM: unpack each row once, then dot it against every token
            // routed to this expert — the same amortization the dequantizing
            // path had, minus the `f32` materialization.
            let acts: Vec<vecdot::ActQ8> = inputs.iter().map(|x| vecdot::quantize_act(x)).collect();
            if ggml_type == crate::engine::quant::GGML_TYPE_NVFP4 {
                // The `i16` form: one scale a 32-element block instead of
                // two, a row at a time back to the `i8` form when its
                // sub-block scales are too far apart for it.
                by_row.par_chunks_mut(n_inputs).enumerate().for_each_init(
                    || (vecdot::UnpackedRow16::new(), vecdot::UnpackedRow::new()),
                    |(wide, unpacked), (index, out)| {
                        if vecdot::unpack_nvfp4_wide(row(index), in_dim, wide) {
                            vecdot::dot_unpacked16_multi(wide, &acts, out);
                        } else {
                            vecdot::unpack_row(ggml_type, row(index), in_dim, unpacked);
                            vecdot::dot_unpacked_multi(unpacked, &acts, out);
                        }
                    },
                );
                return (0..n_inputs)
                    .map(|i| (0..n_rows).map(|row| by_row[row * n_inputs + i]).collect())
                    .collect();
            }
            by_row.par_chunks_mut(n_inputs).enumerate().for_each_init(
                vecdot::UnpackedRow::new,
                |unpacked, (index, out)| {
                    vecdot::unpack_row(ggml_type, row(index), in_dim, unpacked);
                    vecdot::dot_unpacked_multi(unpacked, &acts, out);
                },
            );
        }
    } else {
        // Types the integer-dot kernels have no unpacking for — the `IQ`
        // family, which is exactly what the largest mixture-of-experts models
        // ship in. Dequantize a row and dot it in `f32`, as this always did.
        by_row
            .par_chunks_mut(n_inputs)
            .enumerate()
            // One dequantization buffer per rayon job rather than per row: the
            // rows are all `in_dim` wide, so the buffer is filled and refilled
            // without ever reallocating. `for_each_init` runs the initializer
            // once per work split, not once per item, which is exactly the reuse
            // scope wanted here.
            .for_each_init(Vec::new, |weights_row, (index, out)| {
                weights.row_from(raw, first_row + index, weights_row);
                for (slot, input) in out.iter_mut().zip(inputs) {
                    *slot = tensor::dot(input, weights_row);
                }
            });
    }
    (0..n_inputs)
        .map(|i| (0..n_rows).map(|row| by_row[row * n_inputs + i]).collect())
        .collect()
}

/// Whether a K-quant routed expert's multi-token projection takes the dense
/// matmul's K-quant kernels (`CpuBackend::matmul_k_raw_into`) rather than
/// the per-row unpacked dot — `ORANGU_EXPERT_K_GEMM`, on unless `0`.
fn expert_k_gemm() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_EXPERT_K_GEMM"))
}

/// The per-layer cap on distinct experts, from `ORANGU_EXPERT_BUDGET`. `0`
/// (the default) disables the whole mechanism.
///
/// **This is the only thing in this document that changes what the model
/// computes.** Everything else was held to bit-identity; this trades a bounded
/// quality cost for bytes not moved, and so is off unless asked for.
pub fn expert_budget() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_EXPERT_BUDGET")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    })
}

/// The largest batch the budget may touch.
///
/// **Rule one, and it is not a tuning parameter.** During prefill the batch's
/// union is 30–100+ experts and a cap of 4–8 drops 80–90% of them — which does
/// not degrade the answer, it corrupts the hidden state, writes that into the
/// KV cache, and produces repetitive garbage for the rest of the generation
/// (colibri's #292). The budget is only ever safe token-by-token, once a
/// correct prefill cache already exists. `4` rather than `1` so a speculative
/// verify batch still qualifies.
const BUDGET_MAX_BATCH: usize = 4;

/// Trims each position's routing to fit [`expert_budget`] distinct experts
/// across the batch, dropping only what the store does not already hold and
/// keeping the highest aggregate gate weight.
///
/// Ported from `colibri.c`'s FASE B, including both of the rules its issue
/// tracker paid for — see [`BUDGET_MAX_BATCH`] for the first. The second is
/// below: **no position may be left with nothing routed.**
///
/// `weights_scale_preserved` renormalizes the survivors so dropping experts
/// does not silently shrink the routed branch's magnitude. One rule covers
/// both of colibri's two branches: scaling by `old_sum / new_sum` is invariant
/// to whatever scale the weights already carry, so it reproduces
/// "divide and re-apply `routed_scale`" for normalized routing and
/// "rescale by old/new" for unnormalized routing without having to know which
/// it is looking at.
pub fn apply_expert_budget(
    selection: &mut [Vec<(usize, f32)>],
    weights: &crate::engine::loader::ExpertQuantMatrix,
) {
    trim_to_expert_budget(selection, weights, expert_budget());
}

/// [`apply_expert_budget`] with the budget passed in rather than read from the
/// environment.
///
/// Split out because `expert_budget()` caches in a `OnceLock`: a test binary
/// can only ever observe one value, so tests written against the env-reading
/// form silently stop exercising anything the moment the cached budget is
/// wider than their fixture. Four of the five tests below did exactly that
/// before this split, passing while trimming nothing.
pub fn trim_to_expert_budget(
    selection: &mut [Vec<(usize, f32)>],
    weights: &crate::engine::loader::ExpertQuantMatrix,
    budget: usize,
) {
    if budget == 0 || selection.len() > BUDGET_MAX_BATCH {
        return;
    }
    let store = crate::engine::expert_store::global();

    // The batch's union, in first-seen order, with each expert's aggregate
    // gate weight across positions and whether it is already held.
    let mut union: Vec<usize> = Vec::new();
    let mut weight_of: HashMap<usize, f32> = HashMap::new();
    for picks in selection.iter() {
        for &(expert, weight) in picks {
            if !weight_of.contains_key(&expert) {
                union.push(expert);
            }
            *weight_of.entry(expert).or_insert(0.0) += weight;
        }
    }
    if union.len() <= budget {
        return;
    }

    // Hits are free — they cost no bytes — so they are never candidates for
    // dropping, and only the misses compete for what the budget has left.
    let mut keep: std::collections::HashSet<usize> = union
        .iter()
        .copied()
        .filter(|&e| store.is_resident(weights, e))
        .collect();
    let mut misses: Vec<usize> = union
        .iter()
        .copied()
        .filter(|e| !keep.contains(e))
        .collect();
    misses.sort_by(|a, b| {
        weight_of[b]
            .partial_cmp(&weight_of[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    for &expert in misses.iter().take(budget.saturating_sub(keep.len())) {
        keep.insert(expert);
    }

    // **Rule two.** With enough hits the miss budget reaches zero, and a
    // position whose entire top-k are misses is compacted to nothing. It would
    // then receive only the shared expert, and that wrong hidden state enters
    // the KV cache — the same failure as rule one, reached from the other
    // direction. Re-admit that position's best miss and count it.
    let mut rescued = 0u64;
    for picks in selection.iter() {
        if picks.is_empty() || picks.iter().any(|(e, _)| keep.contains(e)) {
            continue;
        }
        if let Some(&(best, _)) = picks
            .iter()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        {
            keep.insert(best);
            rescued += 1;
        }
    }

    let mut dropped = 0u64;
    for picks in selection.iter_mut() {
        let before: f32 = picks.iter().map(|(_, w)| w).sum();
        let removed = picks.len();
        picks.retain(|(expert, _)| keep.contains(expert));
        dropped += (removed - picks.len()) as u64;
        let after: f32 = picks.iter().map(|(_, w)| w).sum();
        // Guard the degenerate case: survivors whose weights sum to nothing
        // would scale to infinity.
        if picks.len() < removed && after > 1e-20 && before > after {
            let scale = before / after;
            for (_, weight) in picks.iter_mut() {
                *weight *= scale;
            }
        }
    }
    crate::engine::moe_stats::record_budget(dropped, rescued);
}

/// Evaluates a MoE layer's routed experts **once per distinct expert**
/// instead of once per `(token, expert)` pair.
///
/// Every architecture here used to walk positions and, for each, evaluate its
/// selected experts — so an expert that three of a batch's tokens routed to
/// had its weights read, dequantized and thrown away three times. The
/// redundancy is the batch's own: at top-8 over 128 experts a 512-token
/// prefill selects ~4000 times from a union that saturates at 128, and every
/// duplicate is a full re-read of that expert's gate, up and down matrices.
/// Grouping by expert reads each one once and applies it to every token that
/// selected it.
///
/// **The output is bit-identical, and the structure here is what makes it so.**
/// Floating-point addition does not commute, so the contributions must reach
/// each token's accumulator in the same order as before — the order the
/// *router* picked them, which is not the order the experts are now evaluated
/// in. Hence the return shape: `[token][selection rank]`, exactly the list
/// each architecture's existing summation loop already walks. The regrouping
/// is confined to how the vectors are *produced*; nothing about how they are
/// added changes, which is why the callers' accumulation code is untouched.
///
/// `eval(expert, members)` is given one expert and every `(token, weight)`
/// that selected it, and returns one contribution vector per member in the
/// same order. Architectures differ in the expert math itself — SwiGLU,
/// GEGLU, situ, clamped SwiGLU, fused or separate gate/up, per-expert QAT
/// scales — so that stays with each of them; only the grouping is shared.
///
/// Memory: the contributions are held until the caller sums them, which is
/// `n_tokens * n_expert_used * n_out` floats against the old code's one token's
/// worth. Bounded in practice by prefill already running in chunks
/// (`ORANGU_PREFILL_BATCH`), and the transient peak is freed as soon as the
/// caller's accumulation loop drops it.
pub fn evaluate_routed_experts<F>(selection: &[Vec<(usize, f32)>], eval: F) -> Vec<Vec<Vec<f32>>>
where
    F: Fn(usize, &[(usize, f32)]) -> Vec<Vec<f32>> + Sync,
{
    // Group by expert, remembering where each member came from. First-seen
    // order rather than sorted: it costs nothing, and it keeps the evaluation
    // order reproducible from the routing alone.
    let mut experts: Vec<usize> = Vec::new();
    let mut members: Vec<Vec<(usize, f32)>> = Vec::new();
    let mut ranks: Vec<Vec<usize>> = Vec::new();
    let mut group_of: HashMap<usize, usize> = HashMap::new();
    for (token, picks) in selection.iter().enumerate() {
        for (rank, &(expert, weight)) in picks.iter().enumerate() {
            let group = *group_of.entry(expert).or_insert_with(|| {
                experts.push(expert);
                members.push(Vec::new());
                ranks.push(Vec::new());
                experts.len() - 1
            });
            members[group].push((token, weight));
            ranks[group].push(rank);
        }
    }

    // One task per distinct expert. Where the old code's fan-out was over
    // `(token, expert)` pairs, this is over experts alone — narrower during
    // prefill, identical at decode (where every selection is already
    // distinct), and each task now carries every token that wants that
    // expert, so the work per task grew by exactly what the fan-out lost.
    // Timed here for the same reason `moe_router_logits` is: this is the one
    // fan-out every architecture's routed experts go through.
    let evaluated: Vec<Vec<Vec<f32>>> =
        crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::FfnRouted, || {
            experts
                .par_iter()
                .zip(members.par_iter())
                .map(|(&expert, members)| eval(expert, members))
                .collect()
        });

    let mut out: Vec<Vec<Vec<f32>>> = selection
        .iter()
        .map(|picks| vec![Vec::new(); picks.len()])
        .collect();
    for (group, contributions) in evaluated.into_iter().enumerate() {
        debug_assert_eq!(
            contributions.len(),
            members[group].len(),
            "an expert returned a different number of contributions than it was given members"
        );
        for (index, contribution) in contributions.into_iter().enumerate() {
            let (token, _) = members[group][index];
            out[token][ranks[group][index]] = contribution;
        }
    }
    out
}

/// Reads one of the `testdata/` reference vectors the `#[ignore]`d
/// real-model embedding tests compare against, returning `None` (with a
/// note on stderr) when it isn't there.
///
/// Read at run time rather than through `include_str!` on purpose. These
/// fixtures are ground truth captured from real llama.cpp, so a checkout
/// may legitimately be missing one that nobody has generated yet — and a
/// compile-time include turns that into a build failure for the *whole*
/// test binary, including every test that never touches a fixture. A
/// missing fixture now skips its own test and nothing else, which is how
/// these tests already treat a missing `ORANGU_TEST_*_MODEL`.
#[cfg(test)]
pub fn read_reference_fixture(name: &str) -> Option<String> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("src/engine/arch/testdata")
        .join(name);
    match std::fs::read_to_string(&path) {
        Ok(contents) => Some(contents),
        Err(err) => {
            eprintln!("skipping: no reference fixture {} ({err})", path.display());
            None
        }
    }
}

/// Repeat-penalty state a caller passes to [`ModelForward::forward_maybe_
/// sampling`] when it wants greedy sampling done for it.
/// `recent_tokens` must already be trimmed to the sampler's own
/// `repeat_last_n` window (mirroring `engine::sampling`'s own
/// `apply_repeat_penalty`, which does the same trim before applying the
/// penalty) — the callee applies the penalty to exactly the slice it's
/// given, nothing more.
#[derive(Clone, Copy)]
pub struct GreedySampleParams<'a> {
    pub recent_tokens: &'a [u32],
    pub repeat_penalty: f32,
    /// `0` asks for the greedy token. `k > 0` asks for the `k` largest
    /// penalized logits instead ([`ForwardOutcome::Candidates`]), for a
    /// *sampled* step whose sampler only ever looks at its top `k` — the
    /// whole-vocabulary readback and host scan it replaces were a tenth of a
    /// token. An architecture without the device path returns `Logits` as
    /// before; one with the greedy path only must not answer a `k > 0` with
    /// an argmax.
    pub top_k: u32,
}

/// [`ModelForward::forward_maybe_sampling`]'s result: either the callee
/// already picked the next token itself (`Token`, only possible when the
/// caller asked for greedy sampling *and* the backend has a GPU fast path
/// for it), or it didn't and the caller must run `engine::sampling::
/// Sampler::sample` over the returned logits itself, exactly as a plain
/// `forward` call would have required.
pub enum ForwardOutcome {
    Token(u32),
    Logits(Vec<f32>),
    /// The `top_k` largest `(token, logit)` after the repeat penalty,
    /// largest first — see [`GreedySampleParams::top_k`].
    Candidates(Vec<(u32, f32)>),
}

/// What a [`ModelForward::decode_lookahead`] step runs.
pub enum LookaheadInput<'a> {
    /// A token the host has.
    Token(u32),
    /// The pick of a step still pending.
    Pending(&'a crate::engine::backend::vulkan::PendingToken),
}

/// The first sampler-scratch slot a verify's rows take
/// ([`ModelForward::forward_verify_sampled`]): past every request slot's own
/// (`slot + 1`), so a verify row never shares a request's scratch.
pub const VERIFY_SAMPLE_SLOTS: usize = 1 << 16;

/// The widest verify a row's sampler scratch is laid out for.
pub const MAX_VERIFY_ROWS: usize = 64;

/// Each token's sampler scratch in a batched pass: a one-token row's is its
/// request's slot; each token of a verifying row has one of its own, past
/// [`VERIFY_SAMPLE_SLOTS`], as a verify on its own does. `widths` empty: one
/// token a row.
pub fn batch_sample_slots(rows: &[DecodeRow<'_>], widths: &[usize]) -> Vec<usize> {
    if widths.is_empty() {
        return rows.iter().map(|r| r.slot).collect();
    }
    rows.iter()
        .zip(widths)
        .flat_map(|(r, &w)| {
            (0..w).map(move |i| {
                if w == 1 {
                    r.slot
                } else {
                    VERIFY_SAMPLE_SLOTS + r.slot * MAX_VERIFY_ROWS + i
                }
            })
        })
        .collect()
}

/// Each token's sampling in a batched pass with verifies
/// ([`ModelForward::forward_decode_batch_verify`]): a row's sampler at each
/// of its tokens. A verifying row wider than its sampler scratch
/// ([`MAX_VERIFY_ROWS`]) reads its logits.
pub fn batch_verify_samples<'a>(
    samples: &[Option<GreedySampleParams<'a>>],
    widths: &[usize],
) -> Vec<Option<GreedySampleParams<'a>>> {
    samples
        .iter()
        .zip(widths)
        .flat_map(|(sample, &w)| {
            let sample = if w <= MAX_VERIFY_ROWS { *sample } else { None };
            std::iter::repeat_n(sample, w)
        })
        .collect()
}

/// One sequence's share of a batched decode step — its cache, the position
/// its next token takes, and the slot whose per-slot device resources it
/// uses.
pub struct DecodeRow<'a> {
    pub cache: &'a mut KvCache,
    pub pos: usize,
    pub slot: usize,
}

/// The sequences a pass's tokens belong to: one sequence's run of tokens
/// from `start_pos`, or one token for each of a batch's rows, each at its
/// own position in its own cache.
pub enum Seqs<'s, 'c> {
    One {
        cache: &'s mut KvCache,
        start_pos: usize,
    },
    Rows(&'s mut [DecodeRow<'c>]),
    /// A run of tokens for each of a batch's rows, in row order, each run
    /// from its row's position — a verifying row's draft beside the
    /// others' single tokens. Token `t` is token `owner[t].1` of row
    /// `owner[t].0`.
    Runs {
        rows: &'s mut [DecodeRow<'c>],
        owner: Vec<(usize, usize)>,
    },
}

impl<'s, 'c> Seqs<'s, 'c> {
    /// [`Seqs::Runs`] for `rows`, row `i` bringing `widths[i]` tokens.
    pub fn runs(rows: &'s mut [DecodeRow<'c>], widths: &[usize]) -> Self {
        let owner = widths
            .iter()
            .enumerate()
            .flat_map(|(r, &w)| (0..w).map(move |k| (r, k)))
            .collect();
        Seqs::Runs { rows, owner }
    }

    /// Whether the pass's tokens are a batch's rows rather than one
    /// sequence's run.
    pub fn is_batch(&self) -> bool {
        !matches!(self, Seqs::One { .. })
    }

    /// The position of the pass's token `t`.
    pub fn pos(&self, t: usize) -> usize {
        match self {
            Seqs::One { start_pos, .. } => start_pos + t,
            Seqs::Rows(rows) => rows[t].pos,
            Seqs::Runs { rows, owner } => rows[owner[t].0].pos + owner[t].1,
        }
    }

    /// The batch slot of the row the pass's token `t` belongs to; `None` for
    /// one sequence's run, whose caller knows it.
    pub fn slot(&self, t: usize) -> Option<usize> {
        match self {
            Seqs::One { .. } => None,
            Seqs::Rows(rows) => Some(rows[t].slot),
            Seqs::Runs { rows, owner } => Some(rows[owner[t].0].slot),
        }
    }

    /// The cache the pass's token `t` belongs to.
    pub fn cache(&mut self, t: usize) -> &mut KvCache {
        match self {
            Seqs::One { cache, .. } => cache,
            Seqs::Rows(rows) => rows[t].cache,
            Seqs::Runs { rows, owner } => rows[owner[t].0].cache,
        }
    }
}

/// `ORANGU_RESIDENT_PREFILL_CHECK=1`: a chunk's residual from the
/// device-resident stream against the step-by-step path's, per row —
/// the largest relative error and the row it is on. A last-bit
/// difference (the norms and RoPE on the device) is a few parts in a
/// thousand; a wrong parameter is whole rows off.
pub fn resident_prefill_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_RESIDENT_PREFILL_CHECK"))
}

pub fn report_resident_check(resident: &[f32], step: &[f32], n_embd: usize, start_pos: usize) {
    let rows = resident.len() / n_embd.max(1);
    let mut worst = (0.0f32, 0usize);
    // And the whole chunk's: root-mean-square difference over root-mean-
    // square value, which a single outlying element cannot dominate.
    let (mut diff2, mut val2) = (0.0f64, 0.0f64);
    for (x, y) in resident.iter().zip(step) {
        diff2 += f64::from((x - y) * (x - y));
        val2 += f64::from(y * y);
    }
    let rms = (diff2 / val2.max(1e-30)).sqrt();
    for t in 0..rows {
        let a = &resident[t * n_embd..(t + 1) * n_embd];
        let b = &step[t * n_embd..(t + 1) * n_embd];
        let mag = b.iter().map(|v| v.abs()).fold(0.0f32, f32::max).max(1e-6);
        let err = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
            / mag;
        if err > worst.0 {
            worst = (err, t);
        }
    }
    eprintln!(
        "orangu-server: [resident-check] chunk at {start_pos}, {rows} rows: rms {rms:.2e}, worst row {} off by {:.2e} of its magnitude",
        worst.1, worst.0
    );
}

/// One layer of a dense transformer as the device-resident prefill stream
/// runs it — see [`run_layers_resident`]. The architectures that use the
/// stream (`llama`, `phi`, `mistral`, `muse`) each build one per layer from their
/// own weights; nothing here is architecture-specific.
pub struct ResidentLayer<'a> {
    pub attn_norm: &'a [f32],
    pub wq: &'a crate::engine::loader::QuantMatrix,
    pub wk: &'a crate::engine::loader::QuantMatrix,
    pub wv: &'a crate::engine::loader::QuantMatrix,
    pub q_bias: Option<&'a [f32]>,
    pub k_bias: Option<&'a [f32]>,
    pub v_bias: Option<&'a [f32]>,
    /// Per-head RMSNorm weights over Q and K, before RoPE (qwen3).
    pub q_norm: Option<&'a [f32]>,
    pub k_norm: Option<&'a [f32]>,
    pub pairing: crate::engine::tensor::RopeLayout,
    pub yarn: crate::engine::backend::vulkan::RopeYarn,
    pub rope_dim: usize,
    pub rope_freq_base: f32,
    pub freq_factors: Option<&'a [f32]>,
    pub n_swa: usize,
    pub scale: f32,
    pub wo: &'a crate::engine::loader::QuantMatrix,
    pub ffn_norm: &'a [f32],
    pub ffn_gate: &'a crate::engine::loader::QuantMatrix,
    pub ffn_up: &'a crate::engine::loader::QuantMatrix,
    pub ffn_down: &'a crate::engine::loader::QuantMatrix,
    pub activation: crate::engine::backend::vulkan::FfnActivation,
    /// A sigmoid gate on the attention output, projected from the normed
    /// input.
    pub attn_gate: Option<&'a crate::engine::loader::QuantMatrix>,
    /// The norms on the attention's and the FFN's outputs before their
    /// residual adds, and their own epsilon where it is not the layer's.
    pub attn_post_norm: Option<&'a [f32]>,
    pub ffn_post_norm: Option<&'a [f32]>,
    pub post_norm_eps: Option<f32>,
}

/// A prefill chunk with the **residual stream on the device**: `x` (the
/// scaled token embeddings, `[n_tokens, n_embd]`) is uploaded once, every
/// layer is its attention chain and its post-attention chain recorded back
/// to back into a group of a few layers per submission, the K/V rows come
/// home once per chunk (and for a chunk whose residual nobody reads, only
/// after the next chunk's chains are submitted), and `x` is read back only
/// when `want_x`. This is the shape `arch::gemma` runs; the step-by-step
/// paths brought attention's output and the residual home at every layer
/// — two readbacks and a host turn per layer, with the device idle through
/// each. Measured on a 1B file at 2238 tokens: 956 → 1690 tok/s.
///
/// `layers` are the layers to run — every layer for a whole model, a node's
/// own range in a tree of workers (`ModelForward::forward_layers`), where
/// `x` is the residual entering the first of them. `layer(il)` describes
/// layer `il`. `None` when the stream is not in place
/// for this chunk (no stage for the rows, or a chain declined mid-chunk:
/// what was recorded is submitted and its rows brought home first); the
/// caller then takes its step-by-step path, whose result is the same.
#[allow(clippy::too_many_arguments)]
pub fn run_layers_resident<'a>(
    vulkan: &crate::engine::backend::VulkanBackend,
    cache: &mut KvCache,
    tokens: &[u32],
    x: &[f32],
    start_pos: usize,
    want_x: bool,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
    layers: std::ops::Range<usize>,
    layer: impl Fn(usize) -> ResidentLayer<'a>,
) -> Result<Option<Vec<f32>>> {
    use crate::engine::backend::vulkan::{AttnOutSrc, FusedAttnPrefillInput, FusedAttnPrefillKv};
    let n_tokens = tokens.len();
    let n_embd = x.len() / n_tokens.max(1);
    let kv_dim = n_head_kv * head_dim;
    cache.discard_pending_rows();
    if !vulkan.prepare_kv_for_host_append(&mut cache.layers[layers.clone()]) {
        return Ok(None);
    }
    // The chunk's stage for every layer's K/V rows; declined when the
    // chain must wait per layer (`ORANGU_PREFILL_KV_WAIT`) or the rows do
    // not fit one buffer.
    let Some(mut kv_stage) = (!gemma::prefill_kv_wait())
        .then(|| vulkan.kv_readback_stage((layers.len() * n_tokens * kv_dim * 2 * 4) as u64))
        .flatten()
    else {
        return Ok(None);
    };
    // The two buffers the residual alternates between; whole tiles past
    // `n_tokens`, since a striped chain writes its padded tail.
    let device_rows = crate::engine::backend::vulkan::prefill_rows_capacity(n_tokens);
    let mut bufs: [wgpu::Buffer; 2] =
        std::array::from_fn(|_| vulkan.prefill_rows_buffer(device_rows * n_embd));
    vulkan.upload_rows(&bufs[0], x);
    vulkan.begin_op_span();
    let layers_per_submit = gemma::prefill_layers_per_submit();
    let mut group_layers = 0usize;
    let mut pending_kv: Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)> =
        Vec::new();
    // Mid-chunk the stream cannot be given up: what was recorded is
    // submitted, its rows brought home, and the caller starts the chunk
    // over on its own path.
    let give_up =
        |vulkan: &crate::engine::backend::VulkanBackend,
         cache: &mut KvCache,
         kv_stage: crate::engine::backend::vulkan::KvReadbackStage,
         pending: Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)>| {
            vulkan.end_prefill_group();
            vulkan.fill_kv_rows(kv_stage, pending, cache);
            cache.discard_pending_rows();
        };
    vulkan.begin_prefill_group();
    for il in layers {
        // This layer's device scratch, recycled from the last layer's
        // rather than allocated afresh — see `VulkanBackend::scratch_lease`.
        // Without it every layer of a chunk held its own intermediates
        // until the chunk's submission retired: 368 buffers and 1.7 GiB on
        // a 28-layer model at 512 tokens, past the card, and the driver
        // paged the pool out to host memory for the rest of the prompt.
        let _scratch_lease = vulkan.scratch_lease();
        let l = layer(il);
        let attn_input = FusedAttnPrefillInput {
            x_gpu: Some((&bufs[0], 0)),
            attn_norm: Some(l.attn_norm),
            q_bias: l.q_bias,
            pairing: l.pairing,
            yarn: l.yarn,
            normalize_v: false,
            attn_gate: l.attn_gate,
            normed: &[],
            n_tokens,
            start_pos,
            wq: l.wq,
            q_norm: l.q_norm,
            kv: Some(FusedAttnPrefillKv {
                k_bias: l.k_bias,
                v_bias: l.v_bias,
                wk: l.wk,
                k_norm: l.k_norm,
                wv: Some(l.wv),
            }),
            n_head,
            n_head_kv,
            head_dim,
            rope_dim: l.rope_dim,
            rope_freq_base: l.rope_freq_base,
            freq_factors: l.freq_factors,
            eps,
            n_swa: l.n_swa,
            causal: true,
            scale: l.scale,
            want_attn_out_host: false,
        };
        let Some((attn, pending)) = vulkan.fused_attention_prefill_deferred(
            attn_input,
            &mut cache.layers[il],
            &mut kv_stage,
        ) else {
            give_up(vulkan, cache, kv_stage, std::mem::take(&mut pending_kv));
            return Ok(None);
        };
        if !pending.is_empty() {
            pending_kv.push((il, pending));
        }
        // The gate/up pair placed ahead of its halves, so the decode chain's
        // one-dispatch form (`FusedPostAttentionInput::ffn_gate_up`) finds
        // the bytes on the card once and the halves bind into them — a
        // prompt is the first thing to touch a layer's weights.
        if let Some(pair) = ffn_gate_up_pair(l.ffn_gate, l.ffn_up) {
            vulkan.place_weight(&pair);
        }
        let out = vulkan.fused_post_attention_prefill_rows(
            AttnOutSrc::Gpu(&attn.attn_out_buf, 0, n_tokens),
            AttnOutSrc::Gpu(&bufs[0], 0, n_tokens),
            n_tokens,
            l.wo,
            l.attn_post_norm,
            l.ffn_norm,
            l.ffn_gate,
            l.ffn_up,
            l.ffn_down,
            l.ffn_post_norm,
            eps,
            l.activation,
            Some((&bufs[1], 0)),
            None,
            l.post_norm_eps,
        );
        if out.is_none() {
            give_up(vulkan, cache, kv_stage, std::mem::take(&mut pending_kv));
            return Ok(None);
        }
        bufs.swap(0, 1);
        group_layers += 1;
        if group_layers >= gemma::prefill_group_layers(layers_per_submit, Some(vulkan)) {
            vulkan.end_prefill_group();
            vulkan.begin_prefill_group();
            group_layers = 0;
        }
    }
    vulkan.end_prefill_group();
    // The previous chunk's rows, parked while this chunk's chains were
    // recorded and submitted — brought home now, while the device works.
    vulkan.fill_deferred_kv_rows(cache);
    let x = if want_x {
        vulkan.readback_rows(&bufs[0], n_tokens * n_embd)
    } else {
        Vec::new()
    };
    if want_x {
        vulkan.fill_kv_rows(kv_stage, pending_kv, cache);
    } else {
        vulkan.defer_kv_rows(kv_stage, pending_kv, cache);
    }
    vulkan.finish_op_span(start_pos);
    Ok(Some(x))
}

/// One decode step of several sequences on the device-resident stream:
/// `tokens[i]` at `rows[i].pos` into `rows[i].cache`, with `x` their scaled
/// embeddings (`[rows, n_embd]`). Every layer's projections and feed-forward
/// run once over all the rows, on the narrow-pass kernels, and its attention
/// per sequence exactly as that sequence's own decode step would
/// (`VulkanBackend::fused_attention_decode_batch`), so each cache advances as
/// its solo step would have. `slot_offset` maps a row's slot to the
/// `batch_slot` the architecture's solo decode uses for it. Returns the
/// device buffer the residual leaving the last layer is in, `[rows, n_embd]`
/// from its start, with every layer submitted; the caller reads it back or
/// records the head over it, then ends the op span
/// (`VulkanBackend::finish_op_span`).
///
/// `widths[i]` is how many tokens row `i` brings, from `rows[i].pos`: one
/// for a decode step, more for a speculative verify, whose tokens take
/// consecutive rows of `x`. The one-token rows come first. A verifying
/// row's attention is its own prefill chain over its tokens (causal, its
/// K/V rows brought home before this returns), as its solo verify's would
/// be; the post-attention chain still runs once over every row. Empty
/// `widths` means one token a row.
///
/// `None`, with nothing written, when the first layer cannot be served this
/// way; the caller steps the sequences one by one. A layer after the first
/// that cannot is an error: the caches already hold this step's rows for the
/// layers before it.
#[allow(clippy::too_many_arguments)]
pub fn run_layers_resident_batch<'a>(
    vulkan: &crate::engine::backend::VulkanBackend,
    rows: &mut [DecodeRow<'_>],
    widths: &[usize],
    x: &[f32],
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    eps: f32,
    slot_offset: usize,
    layers: std::ops::Range<usize>,
    layer: impl Fn(usize) -> ResidentLayer<'a>,
) -> Result<Option<wgpu::Buffer>> {
    use crate::engine::backend::vulkan::{AttnOutSrc, FusedAttnPrefillInput, FusedAttnPrefillKv};
    let ones;
    let widths = if widths.is_empty() {
        ones = vec![1; rows.len()];
        &ones[..]
    } else {
        widths
    };
    anyhow::ensure!(widths.len() == rows.len(), "one width per row");
    let n_rows: usize = widths.iter().sum();
    let n_embd = x.len() / n_rows.max(1);
    let n_dec = widths.iter().take_while(|&&w| w == 1).count();
    anyhow::ensure!(
        widths[n_dec..].iter().all(|&w| w > 1),
        "the one-token rows of a batch come first"
    );
    let q_dim = n_head * head_dim;
    let kv_dim = n_head_kv * head_dim;
    for row in &mut rows[n_dec..] {
        row.cache.discard_pending_rows();
        if !vulkan.prepare_kv_for_host_append(&mut row.cache.layers[layers.clone()]) {
            return Ok(None);
        }
    }
    // A stage per verifying row for its K/V rows, as its solo verify has.
    let mut stages = Vec::with_capacity(rows.len() - n_dec);
    for &w in &widths[n_dec..] {
        let Some(stage) = (!gemma::prefill_kv_wait())
            .then(|| vulkan.kv_readback_stage((layers.len() * w * kv_dim * 2 * 4) as u64))
            .flatten()
        else {
            return Ok(None);
        };
        stages.push(stage);
    }
    let mut pending_kv: Vec<Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)>> =
        (n_dec..rows.len()).map(|_| Vec::new()).collect();
    let first = layers.start;
    let device_rows = crate::engine::backend::vulkan::prefill_rows_capacity(n_rows);
    let mut bufs: [wgpu::Buffer; 2] =
        std::array::from_fn(|_| vulkan.prefill_rows_buffer(device_rows * n_embd));
    vulkan.upload_rows(&bufs[0], x);
    vulkan.begin_op_span();
    let layers_per_submit = gemma::prefill_layers_per_submit();
    let mut group_layers = 0usize;
    vulkan.begin_prefill_group();
    for il in layers {
        let _scratch_lease = vulkan.scratch_lease();
        let l = layer(il);
        let attn_input = FusedAttnPrefillInput {
            x_gpu: Some((&bufs[0], 0)),
            attn_norm: Some(l.attn_norm),
            q_bias: l.q_bias,
            pairing: l.pairing,
            yarn: l.yarn,
            normalize_v: false,
            attn_gate: l.attn_gate,
            normed: &[],
            n_tokens: n_rows,
            start_pos: 0,
            wq: l.wq,
            q_norm: l.q_norm,
            kv: Some(FusedAttnPrefillKv {
                k_bias: l.k_bias,
                v_bias: l.v_bias,
                wk: l.wk,
                k_norm: l.k_norm,
                wv: Some(l.wv),
            }),
            n_head,
            n_head_kv,
            head_dim,
            rope_dim: l.rope_dim,
            rope_freq_base: l.rope_freq_base,
            freq_factors: l.freq_factors,
            eps,
            n_swa: l.n_swa,
            causal: true,
            scale: l.scale,
            want_attn_out_host: false,
        };
        let (dec_rows, verify_rows) = rows.split_at_mut(n_dec);
        let decoded = (n_dec > 0)
            .then(|| {
                let input = FusedAttnPrefillInput {
                    n_tokens: n_dec,
                    ..attn_input
                };
                vulkan.fused_attention_decode_batch(&input, l.attn_norm, dec_rows, il, slot_offset)
            })
            .flatten();
        if n_dec > 0 && decoded.is_none() {
            vulkan.end_prefill_group();
            if il == first {
                return Ok(None);
            }
            anyhow::bail!("layer {il} cannot take a batched decode step");
        }
        let attn_out = if verify_rows.is_empty() {
            decoded.expect("a batch of one-token rows decoded above")
        } else {
            // Every row's attention output gathered for the post-attention
            // chain, each copied as soon as it is recorded.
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
                    &mut row.cache.layers[il],
                    &mut stages[j],
                ) else {
                    vulkan.end_prefill_group();
                    anyhow::bail!("layer {il} cannot verify a draft in a batched step");
                };
                if !pending.is_empty() {
                    pending_kv[j].push((il, pending));
                }
                vulkan.copy_rows(&attn.attn_out_buf, 0, &all, at * q_dim, w * q_dim);
                at += w;
            }
            all
        };
        if let Some(pair) = ffn_gate_up_pair(l.ffn_gate, l.ffn_up) {
            vulkan.place_weight(&pair);
        }
        let out = vulkan.fused_post_attention_prefill_rows(
            AttnOutSrc::Gpu(&attn_out, 0, n_rows),
            AttnOutSrc::Gpu(&bufs[0], 0, n_rows),
            n_rows,
            l.wo,
            l.attn_post_norm,
            l.ffn_norm,
            l.ffn_gate,
            l.ffn_up,
            l.ffn_down,
            l.ffn_post_norm,
            eps,
            l.activation,
            Some((&bufs[1], 0)),
            None,
            l.post_norm_eps,
        );
        if out.is_none() {
            vulkan.end_prefill_group();
            anyhow::bail!("layer {il}'s feed-forward cannot take a batched decode step");
        }
        bufs.swap(0, 1);
        group_layers += 1;
        // The first layer goes on its own: the device waits for the first
        // submission, and every layer after it records while it runs.
        if group_layers >= layers_per_submit.max(1) || il == first {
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
    let [x, _] = bufs;
    Ok(Some(x))
}

/// `ORANGU_BATCH_VERIFY=0`: a speculative verify runs on its own, outside
/// the batched step, instead of as rows of it
/// (`ModelForward::forward_decode_batch_verify`) — the control arm.
pub fn batch_verify() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_BATCH_VERIFY"))
}

/// The first of the [`RANGE_SLOTS`] slots a range's decode chain caches its
/// GPU resources under (`ModelForward::forward_layers`): far above any
/// request slot, so it never meets one.
pub const RANGE_SLOT: usize = usize::MAX / 2;

/// How many sequences on one worker can record a range's decode chain at
/// once, each under its own slot from [`RANGE_SLOT`] up.
pub const RANGE_SLOTS: usize = 4;

static RANGE_TURNS: [std::sync::Mutex<()>; RANGE_SLOTS] =
    [const { std::sync::Mutex::new(()) }; RANGE_SLOTS];

/// A range slot held for one decode chain: `slot` is the `batch_slot` its
/// resources are cached under, and nobody else records under it until this
/// is dropped.
pub struct RangeTurn {
    pub slot: usize,
    _turn: std::sync::MutexGuard<'static, ()>,
}

/// Takes a range slot for `cache`'s sequence: the one its cache maps to when
/// free, so a sequence keeps finding its own resources, else any free one,
/// else waits for its own.
pub fn range_turn(cache: &crate::engine::kv_cache::KvCache) -> RangeTurn {
    let home = (cache.layers.as_ptr() as usize / std::mem::align_of::<usize>()) % RANGE_SLOTS;
    let at = |i: usize, turn| RangeTurn {
        slot: RANGE_SLOT + i,
        _turn: turn,
    };
    for i in (0..RANGE_SLOTS).map(|k| (home + k) % RANGE_SLOTS) {
        match RANGE_TURNS[i].try_lock() {
            Ok(turn) => return at(i, turn),
            Err(std::sync::TryLockError::Poisoned(p)) => return at(i, p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
    }
    at(
        home,
        RANGE_TURNS[home].lock().unwrap_or_else(|p| p.into_inner()),
    )
}

/// `ORANGU_WORKERS_RANGE_CHAIN=0`: a range's decode step takes the host
/// step path instead of one recorded chain — the control arm the chain was
/// measured against.
pub fn range_chains() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_WORKERS_RANGE_CHAIN"))
}

/// Held while a range's prompt chunk runs on the device-resident stream, so
/// two sequences' prompt chunks on one worker take turns with its scratch.
pub static RANGE_PREFILL: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub trait ModelForward: Send + Sync {
    fn config(&self) -> &ModelConfig;

    /// Whether [`Self::forward_decode_batch`] can serve this model as loaded.
    /// A decoding slot joins a batch only when it is: the batch waits for
    /// every slot's step before it runs, and a model that then declines
    /// steps them one after another, so the slots that would have run side
    /// by side take turns instead. A `true` model may still decline a batch
    /// of a shape it cannot serve, which then runs row by row.
    fn batches_decode(&self) -> bool {
        false
    }

    /// One decode step for several sequences at once — `tokens[i]` at
    /// `rows[i].pos` into `rows[i].cache` — returning each row's next-token
    /// logits, with the weights read once for all of them. `Ok(None)` means
    /// the architecture (or this backend, or this batch's shape) does not
    /// batch, and the caller steps the sequences one by one. An
    /// architecture that supports it advances every row's cache exactly as
    /// its own `forward` would have.
    fn forward_decode_batch(
        &self,
        rows: &mut [DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let _ = (rows, tokens);
        Ok(None)
    }

    /// [`Self::forward_decode_batch`], with each row's sampling handed in
    /// as its solo step's [`Self::forward_maybe_sampling`] takes it: a row
    /// with `Some` may come back as its token or its candidates, picked on
    /// the device in the batch's own submission. A row with `None` comes
    /// back as logits. The default samples nothing and returns every row's
    /// logits.
    fn forward_decode_batch_sampling(
        &self,
        rows: &mut [DecodeRow<'_>],
        tokens: &[u32],
        samples: &[Option<GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<ForwardOutcome>>> {
        let _ = samples;
        Ok(self
            .forward_decode_batch(rows, tokens)?
            .map(|logits| logits.into_iter().map(ForwardOutcome::Logits).collect()))
    }

    /// Whether [`Self::forward_decode_batch_verify`] takes a verify into a
    /// batched step. A verify offered to a batch whose model declines it
    /// would make every row of that step run on its own, so a caller asks
    /// first.
    fn batches_verify(&self) -> bool {
        false
    }

    /// One batched step in which some rows verify a speculative draft:
    /// `tokens[i]` (one token, or the token and its draft) at
    /// `rows[i].pos` onwards into `rows[i].cache`, the one-token rows
    /// first. Returns each row's outcomes, one per token: a one-token row's
    /// is as [`Self::forward_decode_batch_sampling`] gives it; a verifying
    /// row's are, at every position, what its sampler in `samples` asks for
    /// (as [`Self::forward_verify_sampled`] reads them) where the device
    /// samples, else its logits (as [`Self::forward_verify`] gives them),
    /// with its cache
    /// holding all of its tokens for the caller to roll back. `Ok(None)`, with nothing
    /// written, where the architecture does not batch a verify, and the
    /// caller runs every row on its own.
    fn forward_decode_batch_verify(
        &self,
        rows: &mut [DecodeRow<'_>],
        tokens: &[&[u32]],
        samples: &[Option<GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<Vec<ForwardOutcome>>>> {
        let _ = (rows, tokens, samples);
        Ok(None)
    }

    /// How many layers the forward pass actually runs.
    ///
    /// `config().n_layer` is the file's `block_count`, and on a file carrying
    /// a trailing multi-token-prediction block that counts one this engine
    /// never executes. The architectures able to load such a file stop before
    /// it and override this; for everything else the two are the same number.
    ///
    /// Reported rather than derived at the call site because the startup
    /// banner said `65 layers` for a `Qwen3.8-27B` that runs 64, and a layer
    /// count nobody can act on is worse than none.
    fn n_trunk_layer(&self) -> usize {
        self.config().n_layer
    }

    /// The output head — the vocabulary projection a decode step ends with —
    /// for an architecture whose one-token host path routes it through
    /// `engine::head_split`, so start-up can measure splitting it with an
    /// idle GPU. `None` for every other architecture.
    fn output_head(&self) -> Option<crate::engine::loader::QuantMatrix> {
        None
    }

    /// Whether this model's decode step is recorded in the chunks
    /// [`decode_chunk_ends`] hands out — the families whose steps are timed
    /// against those plans (`note_decode_step`).
    fn decode_step_is_chunked(&self) -> bool {
        false
    }

    /// This model's Vulkan backend, when it has one.
    ///
    /// Exists for cross-architecture *instrumentation* rather than for work:
    /// `engine::generate` counts GPU submissions per decode step, and that
    /// number is only interesting compared **between** architectures — which
    /// nothing inside a single arch module can do. Defaults to `None` so a
    /// CPU-only or not-yet-converted arch needs no change and simply reports
    /// nothing.
    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        None
    }

    /// A prompt has been read: what its passes borrowed from the card goes
    /// back before the first generated token (`VulkanBackend::prompt_prefilled`).
    fn prompt_prefilled(&self) {
        if let Some(vulkan) = self.vulkan_backend() {
            vulkan.prompt_prefilled();
        }
    }

    /// A fresh KV cache sized for `capacity` positions, for a new sequence.
    fn new_kv_cache(&self, capacity: usize) -> KvCache;

    /// Whether this architecture can run as separate pieces — [`Self::embed`],
    /// [`Self::forward_layers`] over any range of layers, then
    /// [`Self::head`] — which is what spreading one model over a tree of
    /// workers needs (`crate::workers`). `false` by default: an architecture
    /// whose layers pass state between them that does not fit in a row of
    /// [`Self::stream_width`] values cannot be cut at a layer boundary until
    /// that state has a place on the wire.
    fn supports_layer_split(&self) -> bool {
        false
    }

    /// Whether the model may be cut before layer `at` — whether a node can
    /// run the layers up to `at` and another the layers from it. Always,
    /// unless a layer after the cut reads state a layer before it owns:
    /// Gemma 4's layers that share another layer's KV cache, a sparse layer
    /// reusing an earlier layer's selection.
    fn split_allowed(&self, at: usize) -> bool {
        let _ = at;
        true
    }

    /// Asks for the memory `cache`'s sequence needs to reach `positions`,
    /// before a prompt that long starts. A model whose layers are on other
    /// machines, which cannot be seen running out from here, is the one that
    /// can answer [`crate::engine::generate::NoRoomForPrompt`].
    fn admit_prompt(&self, cache: &KvCache, positions: usize) -> Result<()> {
        let _ = (cache, positions);
        Ok(())
    }

    /// Runs `tokens`, at positions from `start_pos`, into `cache` some other
    /// way than chunk by chunk through [`Self::forward`] — a model whose
    /// layers are on other machines may have one machine run the whole
    /// prompt — and returns the last position's logits. `None`, with
    /// `cache` as it was, leaves the prompt to the chunked prefill.
    fn prefill_whole(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Option<Vec<f32>>> {
        let _ = (cache, tokens, start_pos);
        Ok(None)
    }

    /// A KV cache for `capacity` positions that holds rows only for
    /// `layers` — what a node running a slice of the model allocates. The
    /// slots of the layers outside the range are present but hold nothing,
    /// so a slot's index is the same as in the whole model's cache. The
    /// default is the whole model's cache, which is correct and merely
    /// larger than it has to be.
    fn new_kv_cache_for_layers(&self, layers: std::ops::Range<usize>, capacity: usize) -> KvCache {
        let _ = layers;
        self.new_kv_cache(capacity)
    }

    /// How many values one position's row of the stream entering layer
    /// `at` holds: what [`Self::embed`] (`at == 0`) and
    /// [`Self::forward_layers`] return and [`Self::head`] (`at == n_layer`)
    /// reads. `n_embd`, unless the model carries more than one residual
    /// vector (hyper-connections) or banks earlier ones (Kimi-K3).
    fn stream_width(&self, at: usize) -> usize {
        let _ = at;
        self.config().n_embd
    }

    /// The residual stream entering layer 0 for `tokens`: `[n_tokens,
    /// stream_width(0)]`, row-major. Only valid when
    /// [`Self::supports_layer_split`].
    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let _ = tokens;
        anyhow::bail!("this architecture cannot be split across layers")
    }

    /// Runs layers `layers` over `hidden` — the residual stream of
    /// `tokens.len()` rows, at absolute positions starting at `start_pos`,
    /// as it enters `layers.start` — appending those layers' keys and values
    /// to `cache`, and returns the stream as it leaves `layers.end - 1`.
    ///
    /// Chaining [`Self::embed`], this over consecutive ranges covering every
    /// layer, and [`Self::head`] computes exactly what [`Self::forward`]
    /// does on the host path. `tokens` is passed for architectures whose
    /// layers read the ids themselves.
    fn forward_layers(
        &self,
        cache: &mut KvCache,
        hidden: Vec<f32>,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let _ = (cache, hidden, tokens, layers, start_pos);
        anyhow::bail!("this architecture cannot be split across layers")
    }

    /// The final norm alone over `n_rows` rows of the last layer's stream,
    /// `[n_rows, n_embd]` out: the hidden states an embeddings request
    /// pools, for a model split across workers.
    fn final_norm(&self, hidden: Vec<f32>, n_rows: usize) -> Result<Vec<f32>> {
        let _ = (hidden, n_rows);
        anyhow::bail!("this architecture cannot be split across layers")
    }

    /// The final norm and output projection over `n_rows` rows of the last
    /// layer's residual stream: one `[n_vocab]` logits row per input row.
    fn head(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let _ = (hidden, n_rows);
        anyhow::bail!("this architecture cannot be split across layers")
    }

    /// Runs `tokens` (a contiguous chunk of one sequence, starting at
    /// absolute position `start_pos`) through the model, appending their
    /// key/value vectors to `cache` as it goes, and returns the next-token
    /// logits (`[n_vocab]`) for the *last* token in `tokens` only — the one
    /// prediction a caller doing either prefill (find where generation
    /// starts) or decode (one token at a time) actually needs.
    ///
    /// `slot_id` is the caller's own `engine::scheduler::SlotGuard::id()`,
    /// and a real per-request id rather than a shared constant is
    /// load-bearing: `GemmaModel`'s Vulkan decode path threads it into the
    /// per-sequence GPU resource cache, so two
    /// `slots > 1` requests decoding concurrently don't collide on the same
    /// cached buffers. Architectures/backends with no such per-caller cache
    /// (every non-Vulkan-decode path) simply ignore it.
    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>>;

    /// [`Self::forward`] for a prompt chunk whose logits nobody will read
    /// — every chunk of a long prompt but the last. The default runs
    /// `forward` and drops them; an architecture overrides it to skip the
    /// output norm, the vocabulary projection and the residual readback
    /// the last row needed, which on a device-resident prefill is the
    /// host's whole turn between one chunk's chains and the next's.
    fn forward_no_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<()> {
        self.forward(cache, tokens, start_pos, slot_id).map(|_| ())
    }

    /// Like `forward`, but lets the implementor sample the next token
    /// itself when `greedy_sample` is `Some` — skipping the full
    /// `[n_vocab]` logits readback entirely when it can. The default
    /// implementation always falls back to `forward` plus
    /// `ForwardOutcome::Logits`, so every architecture and backend
    /// combination keeps working correctly with no override needed; only
    /// `GemmaModel`'s Vulkan decode path currently overrides this to fuse
    /// the argmax into the same GPU submission.
    fn forward_maybe_sampling(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        greedy_sample: Option<GreedySampleParams<'_>>,
        slot_id: usize,
    ) -> Result<ForwardOutcome> {
        let _ = greedy_sample;
        self.forward(cache, tokens, start_pos, slot_id)
            .map(ForwardOutcome::Logits)
    }

    /// Like [`Self::forward`], but returns next-token logits for *every* input
    /// position (`Vec` of `n_tokens` `[n_vocab]` rows), not just the last —
    /// what speculative decoding's verify step needs to check each drafted
    /// token against the model's own prediction at that position. Appends all
    /// `tokens` to `cache` (which a later [`KvCache::truncate`] can roll back
    /// to the accepted prefix), and runs the multi-token / CPU-orchestrated
    /// path so one weight stream covers the whole draft at once.
    ///
    /// The default errors: an architecture opts in only by overriding this. A
    /// caller must not reach it for a model whose `forward` uses a KV path this
    /// can't stay consistent with (e.g. one that leaves keys/values GPU-only) —
    /// speculative decoding is gated to the plain CPU-KV path for that reason.
    /// Whether [`Self::forward_all_logits`] is the architecture's own — a
    /// multi-position path — rather than the default, which refuses. Declared
    /// beside the override, so start-up need not run a forward over the whole
    /// model to find out; `every_multi_position_path_is_declared` keeps the
    /// two together.
    fn has_multi_position(&self) -> bool {
        false
    }

    fn forward_all_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let _ = (cache, tokens, start_pos, slot_id);
        anyhow::bail!("this architecture does not support multi-position (speculative) decoding")
    }

    /// [`Self::forward_all_logits`] for a speculative pair's passes after
    /// the prompt — the served model's verify and a draft model's steps:
    /// every position's logits, the tokens appended to `cache`, rolled back
    /// past the accepted prefix with [`KvCache::truncate`]. Neither cache is
    /// read back on the host, so an architecture may run this on its device
    /// stream — the path a prompt chunk takes, rows left where the device
    /// wrote them — and one token as a decode step. The default is
    /// `forward_all_logits`.
    fn forward_verify(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<Vec<f32>>> {
        self.forward_all_logits(cache, tokens, start_pos, slot_id)
    }

    /// A greedy decode step whose pick stays on the device until asked for,
    /// so the step after it can be submitted first — the host then reads
    /// this step's token while the device runs the next. `input` is the
    /// token to run: one the host has, or the pick of a step still pending,
    /// gathered on the device from where that step left it. `None`, with
    /// nothing run, where the architecture or device has no such path.
    ///
    /// The step's row is in `cache` when this returns, whatever its token
    /// turns out to be: a caller that will not use it truncates it.
    fn decode_lookahead(
        &self,
        cache: &mut KvCache,
        input: LookaheadInput<'_>,
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Option<crate::engine::backend::vulkan::PendingToken>> {
        let _ = (cache, input, start_pos, slot_id);
        Ok(None)
    }

    /// [`Self::forward_verify`] with each row sampled where its logits are:
    /// row `r` as `samples[r]` asks — the greedy token, or the `top_k`
    /// largest `(token, logit)` pairs — read back instead of the row's logits,
    /// as a batched decode step's rows already are. `None`, with nothing run,
    /// where the architecture or device has no such path; the caller then
    /// verifies with [`Self::forward_verify`]. Every row's sampler has to be
    /// the same apart from position: the device applies one repeat-penalty
    /// window to all of them.
    fn forward_verify_sampled(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
        samples: &[GreedySampleParams<'_>],
    ) -> Result<Option<Vec<ForwardOutcome>>> {
        let _ = (cache, tokens, start_pos, slot_id, samples);
        Ok(None)
    }

    /// Every token's final hidden state (`[n_tokens, n_embd]`, before the
    /// output projection to vocab logits) — what an embeddings request
    /// pools over. A one-shot call: no KV cache reuse across calls.
    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>>;

    /// Whether every token's hidden state depends only on the tokens before
    /// it, so an embeddings input can run in chunks through a KV cache
    /// ([`Self::forward_hidden_states_at`]). `false`, the default, runs it in
    /// one [`Self::forward_hidden_states`] pass — what a bidirectional model
    /// needs, and what an architecture gets until it opts in.
    fn hidden_states_are_causal(&self) -> bool {
        false
    }

    /// [`Self::forward_hidden_states`] for `tokens` at `start_pos` in
    /// `cache`, attending over the positions already there: one chunk of an
    /// embeddings input. Called only when [`Self::hidden_states_are_causal`].
    fn forward_hidden_states_at(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let _ = (cache, tokens, start_pos);
        anyhow::bail!("this architecture does not run its hidden states in chunks")
    }

    /// [`Self::forward_hidden_states`] without the final `output_norm`: the
    /// last decoder layer's output as it leaves the residual stream. What
    /// Qwen-Image 2.1 is conditioned on (diffusers hooks the Qwen3-VL text
    /// model's `norm` away for exactly this). The default errors; an
    /// architecture opts in by overriding it.
    fn forward_hidden_states_pre_norm(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let _ = tokens;
        anyhow::bail!("this architecture does not expose its hidden states before the final norm")
    }

    /// Applied to the pooled embedding vector (`[n_embd]`, after mean/CLS/
    /// last-token pooling) before L2 normalization. The default is the
    /// identity — most architectures have nothing here — but a model
    /// converted with extra sentence-transformers "Dense" adapter layers
    /// (e.g. `gemma-embedding`'s `dense_2`/`dense_3`, confirmed against
    /// upstream `llama.cpp`'s `llm_graph_context::build_dense_out`: applied
    /// *after* pooling, not before) overrides this to run them. May change
    /// the vector's length (`gemma-embedding`'s `dense_2` widens
    /// `n_embd -> 4*n_embd` before `dense_3` narrows it back).
    fn post_pool_projection(&self, pooled: Vec<f32>) -> Result<Vec<f32>> {
        Ok(pooled)
    }

    /// The width of one row of the hidden state a multi-token-prediction
    /// draft head reads from this model, or `None` when the architecture has
    /// no such head to pair with.
    ///
    /// Not `n_embd`: the state an MTP head consumes is whatever the trunk
    /// carries between its own blocks, which on `qwen4exp` is
    /// `hyper_connection.count` parallel streams of it.
    fn mtp_state_width(&self) -> Option<usize> {
        None
    }

    /// [`Self::forward`], additionally returning every position's hidden
    /// state (`n_tokens` rows of [`Self::mtp_state_width`], in input order)
    /// — what a paired MTP draft head reads to predict past its input.
    ///
    /// The logits are the *last* position's alone, as [`Self::forward`]'s
    /// are: this is the prefill path, and a per-position `[n_vocab]` row for
    /// a chunk of a long prompt is hundreds of megabytes nobody reads.
    fn forward_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let _ = (cache, tokens, start_pos, slot_id);
        anyhow::bail!("this architecture has no multi-token-prediction state to export")
    }

    /// Whether a multi-token verify needs complete host rows, either to
    /// read them or append to them. A device-only prefix that cannot be
    /// fetched is ineligible for such a verify.
    fn verify_reads_host_rows(&self) -> bool {
        false
    }

    /// Whether a verify on a model split across devices can read rows the
    /// devices are keeping. `false` here: it runs on the host, over the host's
    /// rows, and a step that lacks them cannot speculate.
    fn verifies_rows_on_split_devices(&self) -> bool {
        false
    }

    /// Whether this architecture reads its cached rows only through
    /// [`crate::engine::attention::attention`], which is what lets the CPU
    /// backend keep them in a compact format.
    fn reads_rows_only_through_attention(&self) -> bool {
        false
    }

    /// Whether [`Self::move_keys_back`] can rewrite this model's cached keys:
    /// every attention layer rotates its keys by position the same way, and
    /// a position is nowhere else in a row.
    fn moves_keys(&self) -> bool {
        false
    }

    /// Rewrites `keys`, whole rows of one layer's cached keys, as they would
    /// stand `back` positions earlier. Only where [`Self::moves_keys`].
    fn move_keys_back(&self, _keys: &mut [f32], _back: usize) {}

    /// Whether a multi-token-prediction head's drafts are worth a verify by
    /// default on a model whose recurrent layers verify on the host
    /// (`ORANGU_SPEC_RECURRENT` overrides it either way). `true` here: a
    /// dense trunk reads each weight once for every row, so a verify costs
    /// little more than a step.
    fn head_verify_pays(&self) -> bool {
        true
    }

    /// Whether prompt lookup's drafts are worth a verify by default on a
    /// model whose recurrent layers verify on the host
    /// (`ORANGU_SPEC_RECURRENT` overrides it either way): the model keeps
    /// the state behind each row, so a rejected draft costs no second pass,
    /// and the control (`engine::draft_control`) prices the verify.
    fn lookup_verify_pays(&self) -> bool {
        false
    }

    /// How many tokens this model's own multi-token-prediction head drafts
    /// a verify when `draft_tokens` is not configured; `None` takes the
    /// server's default.
    fn head_draft_tokens(&self) -> Option<usize> {
        None
    }

    /// Whether a model with recurrent layers verifies a draft on its device,
    /// reading the weights once for every row and keeping the state behind
    /// each — the case where speculating pays for it. `false` here: such a
    /// model's verify is its host prompt loop, the rows run again after a
    /// partly rejected draft.
    fn verifies_recurrent_on_device(&self) -> bool {
        false
    }

    /// [`Self::forward_all_logits`], additionally returning every position's
    /// hidden state — the verification half of the same pairing
    /// [`Self::forward_with_states`] covers for prefill.
    fn forward_all_logits_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        let _ = (cache, tokens, start_pos, slot_id);
        anyhow::bail!("this architecture has no multi-token-prediction state to export")
    }

    /// Builds the draft head `loaded` holds against *this* model, which owns
    /// the tensors a `shared-` head does not carry.
    ///
    /// The head is a decoder block of the served architecture's own shape, so
    /// the architecture module builds it; nothing outside knows how. The
    /// default refuses, which is the honest answer for every architecture
    /// with no MTP graph — a head cannot be loaded and quietly not run.
    fn load_mtp_head(
        &self,
        loaded: &crate::engine::loader::LoadedModel,
        backend: &std::sync::Arc<dyn crate::engine::backend::Backend>,
    ) -> Result<std::sync::Arc<dyn MtpHead>> {
        let _ = (loaded, backend);
        anyhow::bail!(
            "this architecture has no multi-token-prediction path, so a draft head cannot be \
             attached to it"
        )
    }
}

/// A **multi-token-prediction draft head**: one decoder block, trained to
/// predict the token *after* the one its input produced, from the served
/// model's own hidden state.
///
/// It is not a [`ModelForward`] and deliberately does not pretend to be one.
/// A draft model is a second model that reads tokens; a head reads a token
/// *and* the state the served model was in when it emitted it, which is what
/// lets one block stand in for a whole trunk. It has no trunk of its own to
/// run, so there is no `forward` it could honestly implement.
///
/// Verification is unchanged by any of that: the served model re-derives what
/// it would have said and keeps the matching prefix, so a head can only
/// change how fast an answer arrives, never what it is.
pub trait MtpHead: Send + Sync {
    /// Width of one state row — matches the served model's
    /// [`ModelForward::mtp_state_width`], checked when the pair is built.
    fn state_width(&self) -> usize;

    /// A fresh cache for the head's own single attention layer, sized for
    /// `capacity` positions and indexed by the *served model's* absolute
    /// positions, so the two stay in step token for token.
    fn new_kv_cache(&self, capacity: usize) -> KvCache;

    /// One batch of positions: `tokens[i]` sits at `start_pos + i`, paired
    /// with `states[i]` — the state row of the position *before* it, from
    /// the served model for a catch-up and from this head itself when a
    /// draft chains onto its own guess.
    ///
    /// `first_pos` is the earliest cached position this head has a real row
    /// for; anything below it was never fed and must not be attended.
    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        states: &[f32],
        start_pos: usize,
        first_pos: usize,
    ) -> Result<MtpStep>;

    /// Whether this head's drafts are verified by price: a draft ends at its
    /// first unsure token and only the part that pays for its rows is
    /// verified — none of it, and the step is a plain one
    /// (`engine::draft_control`). `false` drafts and verifies the configured
    /// length every step, which suits a model whose verify costs little more
    /// than a step.
    fn drafts_by_confidence(&self) -> bool {
        false
    }

    /// The share of this head's drafted tokens accepted on ordinary text, at
    /// each depth given the ones before it: what `engine::head_probe` weighs
    /// the time of a draft against.
    fn expected_acceptance(&self) -> f64 {
        0.8
    }

    /// Whether this head attends over the *served model's* cache instead of
    /// one of its own — a head with query projections only, which reads the
    /// keys and values the served model's last layers wrote. Such a head is
    /// driven through [`Self::forward_served`] and never through
    /// [`Self::forward`]: it has no rows of its own to catch up, and every
    /// one of its draft steps sits at the same position.
    fn reads_served_cache(&self) -> bool {
        false
    }

    /// One draft step of a head that [`Self::reads_served_cache`]: `token`
    /// at `pos`, paired with `state` — the served model's state at the
    /// position before it, or this head's own from its previous step — and
    /// attending over every row `served` holds below `pos`.
    ///
    /// `None` when `served` does not hold those rows where this head can
    /// read them (rows the device wrote and the host never received); the
    /// caller then drafts nothing rather than guess from a hole.
    fn forward_served(
        &self,
        served: &KvCache,
        token: u32,
        state: &[f32],
        pos: usize,
    ) -> Result<Option<MtpStep>> {
        let _ = (served, token, state, pos);
        anyhow::bail!("this draft head keeps a cache of its own")
    }

    /// The most positions this head drafts over in one pass, anchor
    /// included, or `None` for a head that drafts a token a step. Such a
    /// head's [`Self::forward`] only caches the context its states describe;
    /// the draft itself is [`Self::draft_block`].
    fn block_size(&self) -> Option<usize> {
        None
    }

    /// One draft of up to `n_draft` tokens after `anchor`, the token the
    /// served model is about to read at `pos`, from one pass over the
    /// context `cache` holds below `pos`. `first_pos` is as in
    /// [`Self::forward`]. Empty when the context stops short of `pos`.
    fn draft_block(
        &self,
        cache: &mut KvCache,
        anchor: u32,
        pos: usize,
        n_draft: usize,
        first_pos: usize,
    ) -> Result<Vec<u32>> {
        let _ = (cache, anchor, pos, n_draft, first_pos);
        anyhow::bail!("this draft head drafts a token a step")
    }
}

/// What one [`MtpHead::forward`] produced.
///
/// The **last** input position only, both times. A head's earlier positions
/// exist to fill its cache, not to be read: their logits predict tokens the
/// served model has already committed, and their states are only ever
/// chained from by the position that follows them, which is in the same
/// call. Returning a row per position would be hundreds of megabytes of
/// prompt nobody looks at.
pub struct MtpStep {
    /// `[n_vocab]` — the head's guess at what follows the last input token.
    pub logits: Vec<f32>,
    /// `[state_width]` — this head's own state at the last input position,
    /// which the next chained draft step reads in place of the served
    /// model's.
    pub state: Vec<f32>,
}

#[cfg(test)]
mod tests {

    /// The batched causal form must agree, token for token, with calling
    /// [`attend_shared`] once per token over that token's own prefix — the
    /// loop it replaces.
    ///
    /// The shapes matter more than usual. A token count that straddles the
    /// tile (9 against a tile of 8, and 33) catches a lane leaking across
    /// tiles; a key count that straddles `ATTN_KEY_TILE` catches the causal
    /// bound being applied to the wrong block; a non-zero `first_pos`
    /// catches a prefix measured from the wrong origin; and a value width
    /// narrower than the key width is the latent form's defining property.
    ///
    /// The tolerance is tight on purpose. This reorders a softmax, so it is
    /// not bit-identical — but an online softmax that is *correct* differs
    /// only in rounding, and anything larger is a real disagreement.
    #[test]
    fn the_batched_causal_attention_agrees_with_the_per_token_loop() {
        for (n_q, n_tokens, first_pos, key_dim, value_dim) in [
            (3usize, 5usize, 0usize, 6usize, 4usize),
            (2, 9, 0, 5, 3),
            (2, 33, 0, 5, 3),
            (4, 7, 11, 6, 6),
            (2, 20, 40, 5, 3),
            (1, 1, 0, 4, 2),
            (3, 8, 0, 4, 4),
        ] {
            let n_keys = first_pos + n_tokens;
            let qs: Vec<f32> = (0..n_tokens * n_q * key_dim)
                .map(|i| ((i * 31 % 19) as f32 - 9.0) * 0.07)
                .collect();
            let keys: Vec<f32> = (0..n_keys * key_dim)
                .map(|i| ((i * 13 % 23) as f32 - 11.0) * 0.04)
                .collect();
            let scale = 0.4;
            let got = attend_shared_causal(
                &qs, n_q, n_tokens, &keys, key_dim, value_dim, scale, first_pos,
            );
            assert_eq!(got.len(), n_tokens * n_q * value_dim);
            for t in 0..n_tokens {
                let prefix = &keys[..(first_pos + t + 1) * key_dim];
                let q = &qs[t * n_q * key_dim..(t + 1) * n_q * key_dim];
                let want = attend_shared(q, n_q, prefix, key_dim, value_dim, scale);
                for (i, (g, e)) in got[t * n_q * value_dim..(t + 1) * n_q * value_dim]
                    .iter()
                    .zip(&want)
                    .enumerate()
                {
                    assert!(
                        (g - e).abs() <= 1e-5 * e.abs().max(1.0),
                        "n_q {n_q} tokens {n_tokens} first_pos {first_pos} \
                         token {t} at {i}: {g} vs {e}"
                    );
                }
            }
        }
    }

    /// A lane whose causal prefix ends inside a key block must not see the
    /// rest of that block. Checked by giving the masked keys values that
    /// would dominate the softmax if they were ever scored — a mask applied
    /// as "compute and discard" would pass a tolerance test on the early
    /// tokens and fail here.
    #[test]
    fn a_masked_key_cannot_reach_an_earlier_token() {
        let (n_q, n_tokens, key_dim, value_dim) = (2usize, 6usize, 4usize, 3usize);
        let qs: Vec<f32> = (0..n_tokens * n_q * key_dim)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1)
            .collect();
        let mut keys = vec![0f32; n_tokens * key_dim];
        for (i, v) in keys.iter_mut().enumerate() {
            *v = ((i % 5) as f32 - 2.0) * 0.1;
        }
        let got = attend_shared_causal(&qs, n_q, n_tokens, &keys, key_dim, value_dim, 0.5, 0);
        // The first token sees exactly one key, so its output *is* that
        // key's value row, whatever the later keys hold.
        let mut huge = keys.clone();
        for v in huge[key_dim..].iter_mut() {
            *v = 50.0;
        }
        let with_huge = attend_shared_causal(&qs, n_q, n_tokens, &huge, key_dim, value_dim, 0.5, 0);
        for h in 0..n_q {
            let mine = &got[h * value_dim..(h + 1) * value_dim];
            let theirs = &with_huge[h * value_dim..(h + 1) * value_dim];
            for ((g, w), k) in mine.iter().zip(theirs).zip(&keys[..value_dim]) {
                assert!(
                    (g - w).abs() < 1e-6,
                    "token 0 head {h} moved when a masked key changed: {g} vs {w}"
                );
                assert!((g - k).abs() < 1e-6, "token 0 is key 0's value");
            }
        }
    }

    /// `attend_shared` must agree with the per-head `attend` it replaces at
    /// every head, including the awkward shapes: a value width narrower
    /// than the key width (which is the whole point of the latent form), a
    /// key count that does not divide the blocking, and one head.
    ///
    /// They are independent implementations of the same function — one
    /// scores a head at a time over the whole buffer, the other scores
    /// every head against a row while it is in cache — so this is a real
    /// cross-check and not a restatement. The tolerance is for the
    /// summation order, which differs by construction.
    #[test]
    fn attend_shared_agrees_with_attend_per_head() {
        for (n_q, n_keys, key_dim, value_dim) in [
            (4usize, 7usize, 6usize, 4usize),
            (1, 1, 3, 3),
            (16, 130, 8, 5),
        ] {
            let qs: Vec<f32> = (0..n_q * key_dim)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.05)
                .collect();
            let keys: Vec<f32> = (0..n_keys * key_dim)
                .map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.03)
                .collect();
            let scale = 0.35;
            let got = attend_shared(&qs, n_q, &keys, key_dim, value_dim, scale);
            for h in 0..n_q {
                let want = attend(
                    &qs[h * key_dim..(h + 1) * key_dim],
                    &keys,
                    key_dim,
                    value_dim,
                    scale,
                    None,
                );
                for (i, (g, e)) in got[h * value_dim..(h + 1) * value_dim]
                    .iter()
                    .zip(&want)
                    .enumerate()
                {
                    assert!(
                        (g - e).abs() <= 1e-5 * e.abs().max(1.0),
                        "n_q {n_q} keys {n_keys} head {h} at {i}: {g} vs {e}"
                    );
                }
            }
        }
    }
    use super::{
        ExpertGating, ExpertProjection, ExpertRouting, SwigluLimit, attend, attend_shared,
        attend_shared_causal, device_expert_admissible, evaluate_routed_experts,
        evaluate_routed_experts_batched_views, flag_is_on, matmul_host_fallback, project_expert,
        restore_order, top_k_indices,
    };
    use crate::engine::backend::Backend;
    use crate::engine::loader::{QuantMatrix, test_quant_matrix};
    use crate::engine::quant::{GGML_TYPE_F32, GGML_TYPE_Q8_0};
    use crate::engine::tensor;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Streaming splits a layer's experts into a device group and a host
    /// group by width, and the two come back in their own orders. Every
    /// expert's result then has to land on the expert it belongs to.
    ///
    /// Getting this wrong is invisible from the outside: each expert still
    /// receives a well-formed vector of the right length, just another
    /// expert's, and generation continues fluently from it. There is no
    /// panic, no shape error, and nothing in a throughput number that would
    /// hint at it.
    #[test]
    fn results_from_the_device_and_host_groups_land_on_their_own_ops() {
        // Ops 0..5 with 1, 3 on the host and 0, 2, 4 on the device — the
        // interleaving is the point; contiguous groups would pass under a
        // naive concatenation too.
        let device = (vec![0, 2, 4], vec![vec![0.0], vec![2.0], vec![4.0]]);
        let host = (vec![1, 3], vec![vec![1.0], vec![3.0]]);
        let out = restore_order(5, vec![device, host]);
        assert_eq!(
            out,
            vec![vec![0.0], vec![1.0], vec![2.0], vec![3.0], vec![4.0]]
        );
    }

    #[test]
    #[should_panic(expected = "different number of results")]
    fn a_group_that_returns_the_wrong_number_of_results_is_not_silently_shifted() {
        restore_order(3, vec![(vec![0, 1, 2], vec![vec![0.0], vec![1.0]])]);
    }

    /// `VAR=0` has to mean **off**, or a sweep of `VAR=0,1` runs the feature
    /// on both arms and reports the difference between two identical
    /// configurations as the patch's effect. That is not a hypothetical: it
    /// is how the first streaming A/B was set up, and the only outward sign
    /// was two arms agreeing closely.
    #[test]
    fn a_knob_set_to_zero_is_off_and_an_unset_one_stays_off() {
        for off in ["0", "", "  ", "no", "off", "false", "FALSE", " Off "] {
            assert!(!flag_is_on(Some(off)), "{off:?} should read as off");
        }
        for on in ["1", "yes", "on", "true", "2"] {
            assert!(flag_is_on(Some(on)), "{on:?} should read as on");
        }
        assert!(!flag_is_on(None));
    }

    /// A backend that panics on any type it does not list, the way
    /// `engine::backend::vulkan` panics when asked for a shader it has no
    /// pipeline for. The panic is the point: a fallback that silently sent
    /// the call through anyway would be indistinguishable from a working one
    /// until a real low-bit file hit it.
    struct Picky(&'static [u32]);

    impl Backend for Picky {
        fn matmul(&self, x: &[f32], n_tokens: usize, w: &QuantMatrix) -> Vec<f32> {
            assert!(
                self.0.contains(&w.ggml_type()),
                "backend has no kernel for ggml_type {}",
                w.ggml_type()
            );
            let _ = (x, n_tokens);
            vec![-1.0; n_tokens * w.out_dim]
        }
        fn supports_type(&self, ggml_type: u32) -> bool {
            self.0.contains(&ggml_type)
        }
    }

    /// A K-quant expert's multi-token projection runs the dense matmul's
    /// K-quant kernels over the expert's rows: every value equals
    /// `CpuBackend::matmul` over the same rows as a plain matrix, bit for
    /// bit — through the narrow few-token pass and the tiled GEMM alike, and
    /// for a row range that is not a whole number of row quads. That alone
    /// shares the kernel under test, so each value is also held to an `f32`
    /// dequantize-and-dot reference within the activation quantization's
    /// budget.
    #[test]
    fn a_k_quant_expert_projection_is_the_dense_k_quant_matmul() {
        use crate::engine::backend::{Backend as _, CpuBackend};
        use crate::engine::loader::{test_expert_matrix_typed, test_quant_matrix};
        use crate::engine::quant::{GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K};

        const N_EXPERT: usize = 2;
        const OUT_DIM: usize = 22;
        const IN_DIM: usize = 512;
        for ggml_type in [GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K] {
            let weights = test_expert_matrix_typed(ggml_type, N_EXPERT, OUT_DIM, IN_DIM);
            for n_inputs in [2usize, 3, 5, 9, 17, 40] {
                let x: Vec<f32> = (0..n_inputs * IN_DIM)
                    .map(|i| ((i as f32 * 0.391).sin() * 0.9) + 0.05)
                    .collect();
                let inputs: Vec<&[f32]> = x
                    .as_chunks::<IN_DIM>()
                    .0
                    .iter()
                    .map(|c| c.as_slice())
                    .collect();
                for expert in 0..N_EXPERT {
                    for (first_row, n_rows) in [(0usize, OUT_DIM), (3, 13)] {
                        let got = project_expert(
                            &CpuBackend,
                            &weights,
                            expert,
                            first_row,
                            n_rows,
                            &inputs,
                        );
                        let span = weights.expert_span(expert);
                        let rows = &span[first_row * weights.row_bytes()
                            ..(first_row + n_rows) * weights.row_bytes()];
                        let dense = test_quant_matrix(rows, ggml_type, IN_DIM, n_rows);
                        let want = CpuBackend.matmul(&x, n_inputs, &dense);
                        let mut row_f32 = Vec::new();
                        for (t, got_t) in got.iter().enumerate() {
                            assert_eq!(
                                got_t.as_slice(),
                                &want[t * n_rows..(t + 1) * n_rows],
                                "type {ggml_type}, {n_inputs} inputs, expert {expert}, rows \
                                 {first_row}+{n_rows}, input {t}: not the dense matmul"
                            );
                            for (r, &g) in got_t.iter().enumerate() {
                                weights.row_from(span, first_row + r, &mut row_f32);
                                let exact = tensor::dot(inputs[t], &row_f32);
                                let scale: f32 = row_f32
                                    .iter()
                                    .zip(inputs[t])
                                    .map(|(w, a)| (w * a).abs())
                                    .sum();
                                assert!(
                                    (g - exact).abs() <= 0.02 * scale + 1e-3,
                                    "type {ggml_type}, {n_inputs} inputs, expert {expert}, \
                                     input {t}, row {r}: {g} against f32 {exact} (scale {scale})"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// A shared-expert matrix is exempt from the startup device-capability
    /// check (`engine::backend::is_cpu_only_tensor`), so it is the one weight
    /// that can reach a forward pass in a type the device cannot run. The
    /// fallback has to notice and route it to the host instead of handing the
    /// backend a call it will panic on.
    /// One `project_expert` call over a row range must equal two calls over
    /// its halves, concatenated.
    ///
    /// This is what lets a fused `ffn_gate_up_exps` be projected in one call
    /// instead of two, which is not a refactor but the point: each call is
    /// its own `rayon` region with its own join, its own `expert_store`
    /// lease, and — because both halves take the *same* activation — its own
    /// redundant `quantize_act` of a byte-identical input.
    ///
    /// It could fail for a real reason rather than a typo. `project_expert`
    /// parallelizes over rows and its kernel selection reads `in_dim`, not
    /// `n_rows`, so widening the range must not change how any single row is
    /// computed. If a future kernel ever picked a different accumulation for
    /// a wider range, the two forms would drift and this is what would say so.
    #[test]
    fn one_projection_over_both_halves_equals_two_over_each() {
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::test_expert_matrix;

        const N_EXPERT: usize = 3;
        const N_FF: usize = 5;
        const N_EMBD: usize = 4;

        let gate_up = test_expert_matrix(N_EXPERT, 2 * N_FF, N_EMBD);
        let a: Vec<f32> = (0..N_EMBD).map(|i| (i as f32 + 1.0) * 0.03).collect();
        let b: Vec<f32> = (0..N_EMBD).map(|i| 0.4 - i as f32 * 0.07).collect();
        let inputs: Vec<&[f32]> = vec![&a, &b];

        for expert in 0..N_EXPERT {
            let gate = project_expert(&CpuBackend, &gate_up, expert, 0, N_FF, &inputs);
            let up = project_expert(&CpuBackend, &gate_up, expert, N_FF, N_FF, &inputs);
            let both = project_expert(&CpuBackend, &gate_up, expert, 0, 2 * N_FF, &inputs);

            for input in 0..inputs.len() {
                assert_eq!(both[input].len(), 2 * N_FF);
                assert_eq!(
                    &both[input][..N_FF],
                    gate[input].as_slice(),
                    "expert {expert} input {input}: first half is not the gate"
                );
                assert_eq!(
                    &both[input][N_FF..],
                    up[input].as_slice(),
                    "expert {expert} input {input}: second half is not the up"
                );
            }
            // The halves must differ, or the equality above holds for a
            // projection that read the same rows twice.
            assert_ne!(gate[0], up[0], "expert {expert}: halves are identical");
        }
    }

    /// A fused gate/up tensor, addressed as two row ranges, must compute
    /// exactly what two calls against the two halves compute.
    ///
    /// This is the whole of what the row-range form adds, and every way of
    /// getting it wrong is silent: an off-by-`n_ff` `first_row` reads the up
    /// weights as the gate, a `n_rows` taken from the tensor rather than the
    /// half reads both halves as one projection, and a per-expert scalar
    /// indexed by *group* rather than by *expert* is correct exactly when the
    /// routing happens to select experts in ascending order — which it does
    /// in most small tests. The reference here is the per-expert path this
    /// replaces, run on the same weights, so a disagreement is this code's.
    ///
    /// No expert is device-resident (`test_expert_matrix` builds none), so
    /// both sides run the same host kernel and the comparison is exact
    /// rather than approximate. What the device does with these ops is the
    /// batched dispatch six other architectures already share.
    /// The host's share of a split pass gives each pick what the
    /// per-expert path gives it — weighted by the routing weight and the
    /// expert's down scale — for the groups it is handed and no others.
    #[test]
    fn host_expert_contributions_match_the_per_expert_path() {
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::test_expert_matrix;

        const N_EXPERT: usize = 4;
        const N_FF: usize = 3;
        const N_EMBD: usize = 5;
        let gate_exps = test_expert_matrix(N_EXPERT, N_FF, N_EMBD);
        let up_exps = test_expert_matrix(N_EXPERT, N_FF, N_EMBD);
        let down_exps = test_expert_matrix(N_EXPERT, N_EMBD, N_FF);
        let down_scale: Vec<f32> = vec![0.375, 3.0, 0.75, 1.5];
        let hidden: Vec<f32> = (0..3 * N_EMBD).map(|i| (i as f32 + 1.0) * 0.004).collect();
        // Groups in first-seen order: expert 3, 1, 0, 2.
        let experts = vec![3usize, 1, 0, 2];
        let members: Vec<Vec<(usize, f32)>> = vec![
            vec![(0, 0.6), (1, 0.3)],
            vec![(0, 0.4)],
            vec![(1, 0.7), (2, 0.5)],
            vec![(2, 0.5)],
        ];
        let activate = |gate: &[f32], up: &[f32]| {
            let mut h: Vec<f32> = gate.iter().map(|&g| tensor::silu(g)).collect();
            tensor::mul_inplace(&mut h, up);
            h
        };
        let groups = [0usize, 2];
        let got = super::host_expert_contributions(
            &groups,
            &experts,
            &members,
            &hidden,
            N_EMBD,
            Some(&ExpertProjection::whole(&gate_exps)),
            &ExpertProjection::whole(&up_exps),
            &ExpertProjection {
                scale: Some(&down_scale),
                ..ExpertProjection::whole(&down_exps)
            },
            &activate,
        );
        let mut want = Vec::new();
        for &g in &groups {
            let expert = experts[g];
            for &(token, weight) in &members[g] {
                let x = &hidden[token * N_EMBD..(token + 1) * N_EMBD];
                let gate = &project_expert(&CpuBackend, &gate_exps, expert, 0, N_FF, &[x])[0];
                let up = &project_expert(&CpuBackend, &up_exps, expert, 0, N_FF, &[x])[0];
                let h = activate(gate, up);
                let mut row =
                    project_expert(&CpuBackend, &down_exps, expert, 0, N_EMBD, &[&h]).remove(0);
                row.iter_mut()
                    .for_each(|v| *v *= weight * down_scale[expert]);
                want.push((token, row));
            }
        }
        assert_eq!(
            got.len(),
            4,
            "one row for each pick of the groups handed over"
        );
        for ((gt, grow), (wt, wrow)) in got.iter().zip(&want) {
            assert_eq!(gt, wt);
            assert!(grow.iter().any(|v| *v != 0.0), "a real contribution");
            for (a, b) in grow.iter().zip(wrow) {
                assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} against {b}");
            }
        }
    }

    /// The split hands the host the groups with the fewest tokens, stops
    /// once the host's share would outlast the card's, and hands it nothing
    /// when a scale it does not apply is present.
    #[test]
    fn moe_host_split_takes_the_smallest_groups_while_the_host_keeps_up() {
        let group = |n: usize| vec![(0usize, 1.0f32); n];
        // At 360 µs an expert on the card and 40 µs a row on the host, a
        // one- or two-token group is cheaper on the host and a 64-token one
        // is not.
        let members = vec![
            group(64),
            group(1),
            group(64),
            group(2),
            group(64),
            group(1),
        ];
        let host = super::moe_host_split_at(&members, 360_000.0, 40_000.0);
        assert_eq!(host, vec![false, true, false, true, false, true]);
        assert!(super::moe_host_split(&members, false).iter().all(|h| !h));
        // Every group the host could take, but not the last one the card
        // would otherwise run: the card keeps at least the largest.
        let small = vec![group(1); 4];
        let host = super::moe_host_split_at(&small, 360_000.0, 40_000.0);
        assert!(host.iter().filter(|h| **h).count() < small.len());
        assert!(host.iter().any(|h| *h));
    }

    #[test]
    fn a_fused_gate_up_tensor_as_two_row_ranges_matches_the_per_expert_path() {
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::{test_expert_matrix, test_expert_matrix_resident};

        const N_EXPERT: usize = 4;
        const N_FF: usize = 3;
        const N_EMBD: usize = 5;

        // Gate and up fused: rows `0..N_FF` are the gate, `N_FF..2*N_FF` the up.
        let gate_up = test_expert_matrix(N_EXPERT, 2 * N_FF, N_EMBD);
        let down_exps = test_expert_matrix(N_EXPERT, N_EMBD, N_FF);
        // Per-expert scalars, distinct and not in expert order, so indexing
        // by group instead of by expert produces different numbers.
        let gate_up_scale: Vec<f32> = vec![1.75, 0.5, 2.25, 0.125];
        let down_scale: Vec<f32> = vec![0.375, 3.0, 0.75, 1.5];

        // Small and **positive**: `test_expert_matrix`'s weights run to ~50
        // for the higher expert indices, so an activation that sums negative
        // drives every gate output far enough negative that GELU returns
        // zero, the products are zero, and the two paths agree on a vector
        // of zeros. That is a test that passes while proving nothing, and
        // the assertion at the end of this one exists because it happened.
        let hidden: Vec<f32> = (0..2 * N_EMBD).map(|i| (i as f32 + 1.0) * 0.004).collect();
        // Descending experts in the first token's picks: an implementation
        // that indexes a scalar by group order disagrees here and not on a
        // sorted selection.
        let selection: Vec<Vec<(usize, f32)>> =
            vec![vec![(3, 0.6), (1, 0.4)], vec![(0, 0.7), (3, 0.3)]];

        let activate = |gate: &[f32], up: &[f32]| {
            let mut h = gate.to_vec();
            tensor::gelu_inplace(&mut h);
            tensor::mul_inplace(&mut h, up);
            h
        };

        // The reference: exactly the shape the per-expert path had.
        let expected = evaluate_routed_experts(&selection, |expert, members| {
            let inputs: Vec<&[f32]> = members
                .iter()
                .map(|&(t, _)| &hidden[t * N_EMBD..(t + 1) * N_EMBD])
                .collect();
            let mut gate = project_expert(&CpuBackend, &gate_up, expert, 0, N_FF, &inputs);
            let mut up = project_expert(&CpuBackend, &gate_up, expert, N_FF, N_FF, &inputs);
            let s = gate_up_scale[expert];
            for row in gate.iter_mut().chain(up.iter_mut()) {
                row.iter_mut().for_each(|v| *v *= s);
            }
            let hs: Vec<Vec<f32>> = gate.iter().zip(&up).map(|(g, u)| activate(g, u)).collect();
            let refs: Vec<&[f32]> = hs.iter().map(Vec::as_slice).collect();
            project_expert(&CpuBackend, &down_exps, expert, 0, N_EMBD, &refs)
                .into_iter()
                .zip(members)
                .map(|(mut contribution, &(_, weight))| {
                    let scale = down_scale[expert] * weight;
                    contribution.iter_mut().for_each(|v| *v *= scale);
                    contribution
                })
                .collect()
        });

        let actual = evaluate_routed_experts_batched_views(
            &CpuBackend,
            &selection,
            &hidden,
            N_EMBD,
            Some(&ExpertProjection {
                exps: &gate_up,
                first_row: 0,
                n_rows: N_FF,
                scale: Some(&gate_up_scale),
            }),
            &ExpertProjection {
                exps: &gate_up,
                first_row: N_FF,
                n_rows: N_FF,
                scale: Some(&gate_up_scale),
            },
            &ExpertProjection {
                scale: Some(&down_scale),
                ..ExpertProjection::whole(&down_exps)
            },
            None,
            None,
            activate,
        );

        assert_eq!(actual, expected, "row-range form disagreed with per-expert");
        // And the comparison is not vacuous: a contribution is a real vector.
        assert_eq!(actual.len(), 2);
        assert_eq!(actual[0].len(), 2);
        assert_eq!(actual[0][0].len(), N_EMBD);
        for (token, picks) in actual.iter().enumerate() {
            for (rank, contribution) in picks.iter().enumerate() {
                assert!(
                    contribution.iter().any(|v| *v != 0.0),
                    "token {token} rank {rank} contributed only zeros, so the \
                     comparison proved nothing about it"
                );
            }
        }
        // The two tokens must not agree either, or a path that ignored its
        // input entirely would still match.
        assert_ne!(actual[0][0], actual[1][0]);

        // The same call again with every expert marked resident, which is
        // the *other* branch: batched `matmul_batch` over row-range views
        // instead of per-group `project_expert`. Those views are the only
        // place `first_row` reaches the dispatch path, and with no residency
        // no test reaches them at all. `CpuBackend` runs the batch, so this
        // compares bookkeeping rather than kernels — but a wrong row range
        // is a wrong *weight*, which no tolerance hides.
        let gate_up_res = test_expert_matrix_resident(N_EXPERT, 2 * N_FF, N_EMBD);
        let down_res = test_expert_matrix_resident(N_EXPERT, N_EMBD, N_FF);
        let dispatched = evaluate_routed_experts_batched_views(
            &CpuBackend,
            &selection,
            &hidden,
            N_EMBD,
            Some(&ExpertProjection {
                exps: &gate_up_res,
                first_row: 0,
                n_rows: N_FF,
                scale: Some(&gate_up_scale),
            }),
            &ExpertProjection {
                exps: &gate_up_res,
                first_row: N_FF,
                n_rows: N_FF,
                scale: Some(&gate_up_scale),
            },
            &ExpertProjection {
                scale: Some(&down_scale),
                ..ExpertProjection::whole(&down_res)
            },
            None,
            None,
            activate,
        );
        for (token, picks) in dispatched.iter().enumerate() {
            for (rank, contribution) in picks.iter().enumerate() {
                let reference = &expected[token][rank];
                assert_eq!(contribution.len(), reference.len());
                for (i, (got, want)) in contribution.iter().zip(reference).enumerate() {
                    assert!(
                        (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                        "batched dispatch disagreed at token {token} rank {rank} \
                         element {i}: {got} against {want}"
                    );
                }
            }
        }
    }

    /// A routed expert may only be dispatched to the device when the tier
    /// actually holds it.
    ///
    /// The three other terms are properties of the build and the file and
    /// are stable for a whole run; `resident` is per expert, and it is the
    /// only thing bounding an arena that never evicts. A dispatch policy
    /// that admits a non-resident expert grows the arena past the budget
    /// `main::plan_expert_tier` set, so the tier stops being one — and the
    /// symptom is not a wrong answer, it is device-memory paging, which
    /// reads as "the GPU expert path is slow" rather than as a defect. This
    /// pins the term so it cannot be dropped quietly.
    #[test]
    fn a_routed_expert_reaches_the_device_only_when_the_tier_holds_it() {
        // Everything else admissible, residency the only variable.
        assert!(device_expert_admissible(true, true, true, true));
        assert!(
            !device_expert_admissible(true, true, true, false),
            "a non-resident expert must take the host path even with the knob on, \
             a GPU present and a kernel for its type"
        );
        // And the default a model without a tier presents: no expert is
        // resident, so no expert is dispatched, whatever the knob says.
        for &enabled in &[true, false] {
            assert!(!device_expert_admissible(enabled, true, true, false));
        }
        // The other three terms each still veto on their own.
        assert!(!device_expert_admissible(false, true, true, true));
        assert!(!device_expert_admissible(true, false, true, true));
        assert!(!device_expert_admissible(true, true, false, true));
    }

    #[test]
    fn matmul_host_fallback_routes_a_type_the_backend_lacks_to_the_host() {
        // One row of eight `f32` weights, all 1.0, as `F32` — so the host
        // result is just the sum of the input.
        let weights: Vec<u8> = (0..8).flat_map(|_| 1.0f32.to_le_bytes()).collect();
        let w = test_quant_matrix(&weights, GGML_TYPE_F32, 8, 1);
        let x = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // A backend that has this type runs it, and we see the backend's own
        // sentinel rather than the host's answer.
        assert_eq!(
            matmul_host_fallback(&Picky(&[GGML_TYPE_F32]), &x, 1, &w),
            vec![-1.0]
        );
        // A backend that lacks it must not be called at all — the host
        // computes the real dot instead of the sentinel.
        assert_eq!(
            matmul_host_fallback(&Picky(&[GGML_TYPE_Q8_0]), &x, 1, &w),
            vec![36.0]
        );
    }

    /// A stand-in for one expert's arithmetic, deliberately order-sensitive
    /// in floating point.
    ///
    /// The magnitudes span `f32`'s precision on purpose: two experts near
    /// `1e8` that nearly cancel, and two near `1`. Summed in selection order
    /// the large pair cancels first and the small pair survives; summed the
    /// other way round the small pair is absorbed into the large one and
    /// vanishes. That is the whole hazard the batch union has to avoid, so
    /// the fixture has to contain it — a well-conditioned one would let a
    /// reordering implementation pass. `the_reference_contributions_are_
    /// order_sensitive_in_f32` is what holds this claim to account.
    fn contribution(expert: usize, token: usize, weight: f32, n_out: usize) -> Vec<f32> {
        let magnitude = match expert {
            1 => 1.0e8,
            9 => -1.0e8,
            _ => 1.0,
        };
        (0..n_out)
            .map(|o| magnitude * (1.0 + weight * 1e-3 + token as f32 * 1e-4 + o as f32 * 1e-5))
            .collect()
    }

    /// What every architecture did before the batch union: walk positions,
    /// and for each evaluate its selected experts in selection order.
    fn per_token_reference(selection: &[Vec<(usize, f32)>], n_out: usize) -> Vec<Vec<Vec<f32>>> {
        selection
            .iter()
            .enumerate()
            .map(|(token, picks)| {
                picks
                    .iter()
                    .map(|&(expert, weight)| contribution(expert, token, weight, n_out))
                    .collect()
            })
            .collect()
    }

    /// A batch whose tokens deliberately overlap: expert 3 is selected by
    /// three different tokens at three different ranks, which is the case the
    /// union exists for and the case a naive scatter would misplace.
    fn overlapping_selection() -> Vec<Vec<(usize, f32)>> {
        vec![
            vec![(3, 0.5), (7, 0.25), (1, 0.25)],
            vec![(7, 0.6), (3, 0.4)],
            vec![(1, 0.1), (9, 0.2), (3, 0.3), (7, 0.4)],
            vec![(9, 1.0)],
        ]
    }

    /// The kill criterion for the whole batch-union change: regrouping the
    /// evaluation must not move a single bit of the result. Compared with
    /// `==` on `f32`, not an epsilon — an epsilon would pass for a change
    /// that quietly reordered the arithmetic, which is exactly what this is
    /// built to rule out.
    #[test]
    fn grouping_by_expert_reproduces_the_per_token_result_bit_for_bit() {
        let selection = overlapping_selection();
        let n_out = 64;
        let expected = per_token_reference(&selection, n_out);
        let actual = evaluate_routed_experts(&selection, |expert, members| {
            members
                .iter()
                .map(|&(token, weight)| contribution(expert, token, weight, n_out))
                .collect()
        });
        assert_eq!(actual, expected);
    }

    /// The bit-for-bit test above is only meaningful if the values it
    /// compares would actually differ under a reordering. Prove they do,
    /// rather than trusting that they do.
    #[test]
    fn the_reference_contributions_are_order_sensitive_in_f32() {
        let picks = &overlapping_selection()[2];
        let n_out = 64;
        let sum = |order: &mut dyn Iterator<Item = &(usize, f32)>| -> f32 {
            let mut acc = vec![0f32; n_out];
            for &(expert, weight) in order {
                for (a, c) in acc
                    .iter_mut()
                    .zip(contribution(expert, 2, weight, n_out).iter())
                {
                    *a += c;
                }
            }
            acc.iter().sum()
        };
        let forward = sum(&mut picks.iter());
        let reversed = sum(&mut picks.iter().rev());
        assert_ne!(
            forward, reversed,
            "these values sum identically in any order, so the bit-identity test proves nothing"
        );
    }

    /// The saving itself: an expert three tokens selected is evaluated once,
    /// not three times. Counted rather than inferred from a rate.
    #[test]
    fn each_distinct_expert_is_evaluated_exactly_once() {
        let selection = overlapping_selection();
        let calls = AtomicUsize::new(0);
        let members_seen = AtomicUsize::new(0);
        evaluate_routed_experts(&selection, |expert, members| {
            calls.fetch_add(1, Ordering::Relaxed);
            members_seen.fetch_add(members.len(), Ordering::Relaxed);
            members
                .iter()
                .map(|&(token, weight)| contribution(expert, token, weight, 8))
                .collect()
        });
        // Ten (token, expert) selections over four distinct experts.
        assert_eq!(members_seen.load(Ordering::Relaxed), 10);
        assert_eq!(calls.load(Ordering::Relaxed), 4);
    }

    /// Every contribution must land at its own token *and its own rank* —
    /// the rank is what the caller's summation order depends on, and an
    /// expert selected at rank 0 by one token and rank 2 by another is where
    /// a scatter keyed only on the token would silently go wrong.
    #[test]
    fn contributions_land_at_the_rank_their_router_chose() {
        let selection = overlapping_selection();
        let out = evaluate_routed_experts(&selection, |expert, members| {
            members
                .iter()
                .map(|&(_, weight)| vec![expert as f32, weight])
                .collect()
        });
        assert_eq!(out[0][0], vec![3.0, 0.5]);
        assert_eq!(out[0][2], vec![1.0, 0.25]);
        assert_eq!(out[1][1], vec![3.0, 0.4]);
        assert_eq!(out[2][2], vec![3.0, 0.3]);
        assert_eq!(out[3][0], vec![9.0, 1.0]);
        assert!(
            out.iter().flatten().all(|c| !c.is_empty()),
            "a slot was left unfilled"
        );
    }

    /// `project_expert` inverts the loops — rows outside, inputs inside —
    /// so its results must still be exactly what dotting each input against
    /// each row separately gives. Element-wise `==`, since each output is a
    /// single independent dot and nothing here is allowed to change it.
    #[test]
    fn projecting_several_inputs_at_once_matches_projecting_them_one_by_one() {
        use crate::engine::loader::test_expert_matrix;
        let n_expert = 3;
        let out_dim = 5;
        let in_dim = 8;
        let weights = test_expert_matrix(n_expert, out_dim, in_dim);
        let inputs: Vec<Vec<f32>> = (0..4)
            .map(|i| {
                (0..in_dim)
                    .map(|d| (i * 13 + d * 7) as f32 * 0.031)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();

        for expert in 0..n_expert {
            let together = project_expert(
                &crate::engine::backend::CpuBackend,
                &weights,
                expert,
                0,
                out_dim,
                &refs,
            );
            for (i, input) in refs.iter().enumerate() {
                let alone: Vec<f32> = (0..out_dim)
                    .map(|o| tensor::dot(input, &weights.row(expert, o)))
                    .collect();
                assert_eq!(together[i], alone, "expert {expert}, input {i}");
            }
        }
    }

    /// A row range picks out a slice of the matrix — what a fused gate/up
    /// tensor needs, where the same matrix is two projections back to back.
    /// The offset must reach the right rows, not row 0 onwards.
    #[test]
    fn a_row_range_projects_that_range_and_no_other() {
        use crate::engine::loader::test_expert_matrix;
        let weights = test_expert_matrix(2, 6, 4);
        let input: Vec<f32> = vec![1.0, -2.0, 0.5, 3.0];
        let refs: [&[f32]; 1] = [&input];

        let second_half = project_expert(
            &crate::engine::backend::CpuBackend,
            &weights,
            1,
            3,
            3,
            &refs,
        );
        let expected: Vec<f32> = (3..6)
            .map(|o| tensor::dot(&input, &weights.row(1, o)))
            .collect();
        assert_eq!(second_half[0], expected);
    }

    /// An expert nothing routed to must not be read at all — the guard that
    /// keeps a stray empty group from dequantizing a whole matrix for nobody.
    #[test]
    fn projecting_no_inputs_reads_nothing() {
        use crate::engine::loader::test_expert_matrix;
        let weights = test_expert_matrix(2, 4, 4);
        assert!(
            project_expert(&crate::engine::backend::CpuBackend, &weights, 0, 0, 4, &[]).is_empty()
        );
    }

    mod budget {
        use super::super::{BUDGET_MAX_BATCH, trim_to_expert_budget};
        use crate::engine::loader::test_expert_matrix;

        fn picks(experts: &[(usize, f32)]) -> Vec<(usize, f32)> {
            experts.to_vec()
        }

        /// **Rule one.** A prefill batch's union is far larger than any
        /// budget, and trimming it corrupts the hidden state that goes into
        /// the KV cache. The guard is a batch-size check, and it must reject
        /// anything wider than a speculative verify.
        #[test]
        fn the_budget_never_touches_a_prefill_sized_batch() {
            let weights = test_expert_matrix(64, 4, 8);
            let mut wide: Vec<Vec<(usize, f32)>> = (0..BUDGET_MAX_BATCH + 1)
                .map(|t| picks(&[(t, 0.5), (t + 20, 0.5)]))
                .collect();
            let before = wide.clone();
            trim_to_expert_budget(&mut wide, &weights, 1);
            assert_eq!(wide, before, "a batch wider than the guard was trimmed");
        }

        /// **Rule two.** A position whose whole selection is dropped receives
        /// only the shared expert, and that wrong state enters the KV cache.
        /// Its best expert has to come back.
        #[test]
        fn no_position_is_left_with_nothing_routed() {
            let weights = test_expert_matrix(64, 4, 8);
            // Two positions with entirely disjoint selections and a budget of
            // one: whichever expert wins, the other position is emptied.
            let mut selection = vec![picks(&[(1, 0.9)]), picks(&[(2, 0.1)])];
            trim_to_expert_budget(&mut selection, &weights, 1);
            assert!(
                selection.iter().all(|p| !p.is_empty()),
                "a position was left with nothing routed: {selection:?}"
            );
        }

        /// Dropping experts must not silently shrink the routed branch: the
        /// survivors carry the weight the dropped ones were carrying.
        #[test]
        fn the_surviving_weights_preserve_the_original_magnitude() {
            let weights = test_expert_matrix(64, 4, 8);
            let mut selection = vec![picks(&[(1, 0.6), (2, 0.3), (3, 0.1)])];
            let before: f32 = selection[0].iter().map(|(_, w)| w).sum();
            trim_to_expert_budget(&mut selection, &weights, 2);
            let after: f32 = selection[0].iter().map(|(_, w)| w).sum();
            assert!(selection[0].len() < 3, "nothing was dropped");
            assert!(
                (before - after).abs() < 1e-5,
                "magnitude moved: {before} -> {after}"
            );
        }

        /// What survives is chosen by aggregate gate weight across the batch,
        /// not by which position happened to be looked at first.
        #[test]
        fn the_heaviest_experts_across_the_batch_are_the_ones_kept() {
            let weights = test_expert_matrix(64, 4, 8);
            // Expert 7 is small in both positions but adds up to more than
            // expert 5, which is large in only one.
            let mut selection = vec![
                picks(&[(5, 0.50), (7, 0.30)]),
                picks(&[(9, 0.05), (7, 0.30)]),
            ];
            trim_to_expert_budget(&mut selection, &weights, 1);
            assert!(
                selection.iter().all(|p| p.iter().any(|(e, _)| *e == 7)),
                "the batch-heaviest expert was dropped: {selection:?}"
            );
        }

        /// A union already inside the budget is left exactly alone — no
        /// reordering, no reweighting.
        #[test]
        fn a_selection_within_budget_is_untouched() {
            let weights = test_expert_matrix(64, 4, 8);
            let mut selection = vec![picks(&[(3, 0.7), (4, 0.3)])];
            let before = selection.clone();
            trim_to_expert_budget(&mut selection, &weights, 8);
            assert_eq!(selection, before);
        }
    }

    /// Decode is one token: nothing to group, and the result must still be
    /// exactly the per-token one.
    #[test]
    fn a_single_token_batch_is_unchanged() {
        let selection = vec![vec![(5, 0.7), (2, 0.3)]];
        let expected = per_token_reference(&selection, 16);
        let actual = evaluate_routed_experts(&selection, |expert, members| {
            members
                .iter()
                .map(|&(token, weight)| contribution(expert, token, weight, 16))
                .collect()
        });
        assert_eq!(actual, expected);
    }

    /// A dense layer, or a batch nobody routed: no experts, no panic, and one
    /// empty slot list per token.
    #[test]
    fn an_empty_selection_evaluates_nothing() {
        let selection = vec![Vec::new(), Vec::new()];
        let calls = AtomicUsize::new(0);
        let out = evaluate_routed_experts(&selection, |_, _: &[(usize, f32)]| {
            calls.fetch_add(1, Ordering::Relaxed);
            Vec::new()
        });
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(Vec::is_empty));
    }

    /// The two clamp forms differ exactly where `silu(gate)` crosses the
    /// limit but `gate` does not, which is a narrow band — narrow enough
    /// that using the wrong one for an architecture reads as noise rather
    /// than as a bug. Upstream picks between them by architecture, so this
    /// pins that they are genuinely different functions.
    #[test]
    fn the_two_swiglu_clamp_forms_disagree_above_the_limit() {
        let limit = 2.0;
        // silu(3.0) = 2.857..., over the limit; 3.0 itself is too.
        let gate = [3.0f32];
        let up = [1.0f32];
        let activated = SwigluLimit::Activated(limit).apply(&gate, &up);
        let pre = SwigluLimit::PreActivation(limit).apply(&gate, &up);
        assert!((activated[0] - limit).abs() < 1e-6, "{activated:?}");
        assert!((pre[0] - tensor::silu(limit)).abs() < 1e-6, "{pre:?}");
        assert!(activated[0] != pre[0]);

        // Below the limit they agree, and both agree with plain SwiGLU.
        let small = [0.5f32];
        let plain = SwigluLimit::None.apply(&small, &up);
        assert_eq!(SwigluLimit::Activated(limit).apply(&small, &up), plain);
        assert_eq!(SwigluLimit::PreActivation(limit).apply(&small, &up), plain);
    }

    /// `swiglu_oai` against ggml's own expression,
    /// `min(g, 7) / (1 + exp(-1.702 * min(g, 7))) * (clamp(u, -7, 7) + 1)`,
    /// at points on each side of both clamps. The `+ 1` on the linear branch
    /// is what a plain clamped SwiGLU lacks: at `u = 0` this is not zero.
    /// The in-place form the dense arm uses must agree with it exactly.
    #[test]
    fn swiglu_oai_matches_ggml_on_both_sides_of_the_limit() {
        let gate = [-3.0f32, 0.0, 1.5, 6.9, 9.0, 2.0];
        let up = [0.5f32, 2.0, 0.0, -8.0, 3.0, 12.0];
        let want: Vec<f32> = gate
            .iter()
            .zip(&up)
            .map(|(&g, &u)| {
                let x = g.min(7.0);
                let y = u.clamp(-7.0, 7.0);
                x / (1.0 + (-1.702 * x).exp()) * (y + 1.0)
            })
            .collect();
        assert_eq!(SwigluLimit::OAI.apply(&gate, &up), want);
        let mut inplace = gate.to_vec();
        SwigluLimit::OAI.apply_inplace(&mut inplace, &up);
        assert_eq!(inplace, want);
        assert!(want[2] > 0.0, "u = 0 must still pass the gate through");
        assert_eq!(
            want[4],
            want[4].min(7.0 / (1.0 + (-1.702f32 * 7.0).exp()) * 4.0)
        );
    }

    /// A `swiglu_clamp_*` entry a file does not carry reads as `0.0`, and
    /// `0.0` must mean *no clamp* rather than a clamp to zero — which would
    /// zero the whole FFN.
    #[test]
    fn an_absent_swiglu_limit_is_no_clamp_at_all() {
        assert_eq!(SwigluLimit::activated(0.0), SwigluLimit::None);
        assert_eq!(SwigluLimit::pre_activation(0.0), SwigluLimit::None);
        assert_eq!(SwigluLimit::activated(10.0), SwigluLimit::Activated(10.0));
        assert_eq!(
            SwigluLimit::pre_activation(10.0),
            SwigluLimit::PreActivation(10.0)
        );
    }

    #[test]
    fn top_k_indices_keeps_only_the_largest_entries_highest_first() {
        let scores = vec![1.0, 5.0, 3.0, 4.0];
        assert_eq!(top_k_indices(&scores, 2), vec![1, 3]);
        // Asking for more than there are is not an error.
        assert_eq!(top_k_indices(&scores, 9).len(), 4);
    }

    #[test]
    fn attention_without_a_sink_is_a_plain_softmax_average() {
        let q = vec![1.0, 0.0];
        let keys = vec![
            1.0, 0.0, //
            1.0, 0.0, //
        ];
        // Two identical keys: the average is the key.
        let out = attend(&q, &keys, 2, 2, 1.0, None);
        assert!((out[0] - 1.0).abs() < 1e-6);
        assert!(out[1].abs() < 1e-6);
    }

    #[test]
    fn an_attention_sink_takes_softmax_mass_without_contributing_a_value() {
        let q = vec![1.0, 0.0];
        let keys = vec![1.0, 0.0];
        // One key scoring 0 (after scale) against a sink of 0: the sink
        // halves the weight the single value gets.
        let out = attend(&q, &keys, 2, 2, 0.0, Some(0.0));
        assert!((out[0] - 0.5).abs() < 1e-6, "{out:?}");
    }

    /// An MLA key is `[compressed-KV | rotary]` and only the first part is
    /// the value, so the scores must see the whole row while the weighted
    /// sum sees only its head.
    #[test]
    fn a_narrower_value_reads_the_leading_part_of_each_key_row() {
        let q = vec![0.0, 0.0, 1.0];
        let keys = vec![
            7.0, 8.0, 0.0, // scores 0
            1.0, 2.0, 100.0, // scores 100 — wins the softmax outright
        ];
        let out = attend(&q, &keys, 3, 2, 1.0, None);
        assert_eq!(out.len(), 2);
        assert!((out[0] - 1.0).abs() < 1e-4, "{out:?}");
        assert!((out[1] - 2.0).abs() < 1e-4, "{out:?}");
    }

    /// The selection bias steers which experts are picked but must not
    /// reach the weights — DeepSeek-V3's auxiliary-loss-free balancing.
    #[test]
    fn the_selection_bias_changes_the_choice_but_never_the_weights() {
        let routing = ExpertRouting {
            n_expert_used: 1,
            gating: ExpertGating::Sigmoid,
            weights_norm: false,
            weights_scale: 1.0,
            groups: None,
        };
        let logits = vec![1.0, 0.0];
        let (unbiased, _) = routing.route(&logits, None, None);
        assert_eq!(unbiased, vec![0]);

        let (biased, weights) = routing.route(&logits, Some(&[0.0, 10.0]), None);
        assert_eq!(biased, vec![1]);
        // The weight is expert 1's own unbiased probability, not the
        // biased score that selected it.
        assert!(
            (weights[0] - crate::engine::tensor::sigmoid(0.0)).abs() < 1e-6,
            "{weights:?}"
        );
    }

    #[test]
    fn renormalized_weights_sum_to_the_configured_scale() {
        let routing = ExpertRouting {
            n_expert_used: 2,
            gating: ExpertGating::Sigmoid,
            weights_norm: true,
            weights_scale: 2.5,
            groups: None,
        };
        let (_, weights) = routing.route(&[1.0, 0.5, -3.0], None, None);
        assert!(
            (weights.iter().sum::<f32>() - 2.5).abs() < 1e-5,
            "{weights:?}"
        );
    }

    #[test]
    fn only_the_implemented_gating_functions_load() {
        assert_eq!(ExpertGating::from_gguf(1).unwrap(), ExpertGating::Softmax);
        assert_eq!(ExpertGating::from_gguf(2).unwrap(), ExpertGating::Sigmoid);
        assert_eq!(
            ExpertGating::from_gguf(4).unwrap(),
            ExpertGating::SqrtSoftplus
        );
        assert!(ExpertGating::from_gguf(3).is_err());
    }

    /// Softmax is a function of the whole row and the other two are
    /// functions of one logit — which is the reason the gating takes a row
    /// at all. A per-logit softmax would divide by a sum it cannot see, and
    /// the weights would be wrong by a constant factor per token: fluent,
    /// subtly wrong output rather than an error.
    #[test]
    fn softmax_gating_normalizes_across_the_row() {
        let logits = [1.0f32, 2.0, 3.0];
        let probs = ExpertGating::Softmax.probs(&logits);
        assert!(
            (probs.iter().sum::<f32>() - 1.0).abs() < 1e-6,
            "softmax must sum to one: {probs:?}"
        );
        assert!(probs[2] > probs[1] && probs[1] > probs[0], "{probs:?}");
        // The element-wise pair do not, and must not, depend on the row.
        assert_eq!(
            ExpertGating::Sigmoid.probs(&logits)[0],
            ExpertGating::Sigmoid.probs(&logits[..1])[0]
        );
        assert_ne!(
            ExpertGating::Softmax.probs(&logits)[0],
            ExpertGating::Softmax.probs(&logits[..1])[0]
        );
    }

    /// The whole point of softmax routing for Qwen3-MoE: the top-k weights
    /// are renormalized after selection, so eight of 128 experts still
    /// contribute weights summing to one.
    #[test]
    fn softmax_routing_renormalizes_the_selected_weights() {
        let routing = ExpertRouting {
            n_expert_used: 2,
            gating: ExpertGating::Softmax,
            weights_norm: true,
            weights_scale: 1.0,
            groups: None,
        };
        let (selected, weights) = routing.route(&[0.1, 3.0, 2.0, -1.0], None, None);
        assert_eq!(selected, vec![1, 2]);
        assert!(
            (weights.iter().sum::<f32>() - 1.0).abs() < 1e-5,
            "{weights:?}"
        );
    }

    /// `muse-spark`'s mixture: the router scores one input and the experts
    /// read another, and each expert's output is scaled, RMS-normed and
    /// only *then* weighted. Checked against the experts evaluated one at a
    /// time by hand, so a norm applied after the weighting — which cancels
    /// the weights — or a router fed the expert input shows up as a
    /// different number.
    #[test]
    fn the_per_expert_norm_runs_before_the_router_weight() {
        use super::{SwigluMoe, swiglu_moe_ffn_with};
        use crate::engine::backend::CpuBackend;
        use crate::engine::loader::test_expert_matrix;

        let (n_tokens, n_router_in, n_latent, n_ff, n_expert) = (3, 6, 4, 5, 4);
        let router: Vec<u8> = (0..n_expert * n_router_in)
            .flat_map(|i| (((i * 7) % 11) as f32 * 0.2 - 1.0).to_le_bytes())
            .collect();
        let gate_inp = test_quant_matrix(&router, GGML_TYPE_F32, n_router_in, n_expert);
        let gate_exps = test_expert_matrix(n_expert, n_ff, n_latent);
        let up_exps = test_expert_matrix(n_expert, n_ff, n_latent);
        let down_exps = test_expert_matrix(n_expert, n_latent, n_ff);
        let routing = ExpertRouting {
            n_expert_used: 2,
            gating: ExpertGating::Sigmoid,
            weights_norm: true,
            weights_scale: 1.0,
            groups: None,
        };
        let router_in: Vec<f32> = (0..n_tokens * n_router_in)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let latent: Vec<f32> = (0..n_tokens * n_latent)
            .map(|i| (i as f32 * 0.53).cos())
            .collect();
        let norm = [0.5f32, 1.5, 2.0, 0.25];
        let eps = 1e-8;

        let got = swiglu_moe_ffn_with(
            &CpuBackend,
            &routing,
            &router_in,
            &latent,
            n_tokens,
            n_latent,
            &SwigluMoe {
                gate_inp: &gate_inp,
                exp_probs_b: None,
                gate_exps: &gate_exps,
                up_exps: &up_exps,
                down_exps: &down_exps,
                shared: None,
                clamp_exp: SwigluLimit::None,
                clamp_shexp: SwigluLimit::None,
                scales: super::ExpertScales::NONE,
            },
            Some((&norm, eps)),
            0,
        );

        for t in 0..n_tokens {
            let x = &latent[t * n_latent..(t + 1) * n_latent];
            let logits = CpuBackend.matmul(
                &router_in[t * n_router_in..(t + 1) * n_router_in],
                1,
                &gate_inp,
            );
            let (selected, weights) = routing.route(&logits, None, None);
            let mut want = vec![0f32; n_latent];
            for (&e, &w) in selected.iter().zip(&weights) {
                let gate = CpuBackend.matmul(x, 1, &gate_exps.expert_matrix(e));
                let up = CpuBackend.matmul(x, 1, &up_exps.expert_matrix(e));
                let h: Vec<f32> = gate
                    .iter()
                    .zip(&up)
                    .map(|(&g, &u)| tensor::silu(g) * u)
                    .collect();
                let mut d = CpuBackend.matmul(&h, 1, &down_exps.expert_matrix(e));
                tensor::mul_inplace(&mut d, &norm);
                super::rms_norm_rows(&mut d, n_latent, eps);
                tensor::axpy_inplace(&mut want, &d, w);
            }
            for (g, w) in got[t * n_latent..(t + 1) * n_latent].iter().zip(&want) {
                assert!((g - w).abs() < 1e-4, "token {t}: {g} vs {w}");
            }
        }
    }
}

/// What one gated feed-forward block costs on this machine's CPU, for
/// comparison against the same block on the NPU.
///
/// `#[ignore]`d and pointed at a real model through `ORANGU_GGUF`, in the
/// `_scratch_*` style `backend::vulkan::tests` already uses for tuning
/// measurements: it needs a multi-gigabyte file that is not part of the
/// suite, and it asserts nothing.
///
/// It exists because the NPU question is a comparison, not an absolute.
/// `orangu-server npu-run` reports what a block achieves on the device, and
/// that number means nothing on its own — the device is only worth using if
/// it beats the CPU path this would otherwise take, on the same block, at
/// the same token count, reading the same weights. This measures that other
/// half. Run it as:
///
/// ```text
/// ORANGU_GGUF=/path/to/model.gguf ORANGU_FFN_BLOCK=blk.0 ORANGU_FFN_TOKENS=1 \
///   cargo test --release --bin orangu-server _scratch_cpu_ffn_block -- --ignored --nocapture
/// ```
///
/// `--release` is not optional: a debug build measures the absence of
/// optimization, not the CPU.
#[cfg(test)]
mod scratch_ffn_cost {
    use crate::engine::backend::CpuBackend;
    use crate::engine::loader::probe_quant_matrix;

    /// The raw quantized bytes of `name`, exactly as they sit in the file.
    ///
    /// Deliberately *not* `GgufFile::read_tensor`, which dequantizes to
    /// `f32`: the CPU path being measured reads the quantized form directly,
    /// and handing it widened weights would measure a matmul this engine
    /// never performs.
    fn raw_tensor(
        path: &std::path::Path,
        gguf: &crate::gguf::GgufFile,
        name: &str,
    ) -> anyhow::Result<(Vec<u8>, u32, usize, usize)> {
        use std::io::{Read, Seek, SeekFrom};
        let info = gguf
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow::anyhow!("{name} is not in {}", path.display()))?;
        let (block_bytes, block_elems) = crate::engine::quant::block_layout(info.ggml_type)
            .ok_or_else(|| anyhow::anyhow!("{name} has a type this cannot size"))?;
        let in_dim = info.dims[0] as usize;
        let out_dim = info.dims[1] as usize;
        let len = (info.element_count() as usize / block_elems) * block_bytes;
        let mut file = std::fs::File::open(path)?;
        file.seek(SeekFrom::Start(gguf.data_offset + info.offset))?;
        let mut bytes = vec![0u8; len];
        file.read_exact(&mut bytes)?;
        Ok((bytes, info.ggml_type, in_dim, out_dim))
    }

    #[test]
    #[ignore]
    fn _scratch_cpu_ffn_block() -> anyhow::Result<()> {
        let Some(path) = std::env::var_os("ORANGU_GGUF").map(std::path::PathBuf::from) else {
            eprintln!("set ORANGU_GGUF to a .gguf to run this");
            return Ok(());
        };
        let block = std::env::var("ORANGU_FFN_BLOCK").unwrap_or_else(|_| "blk.0".into());
        let n_tokens: usize = std::env::var("ORANGU_FFN_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let repeats: usize = std::env::var("ORANGU_FFN_REPEATS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(20);

        let gguf = crate::gguf::GgufFile::open(&path)?;
        let load = |suffix: &str| -> anyhow::Result<_> {
            let (bytes, ty, in_dim, out_dim) =
                raw_tensor(&path, &gguf, &format!("{block}.ffn_{suffix}.weight"))?;
            Ok(probe_quant_matrix(bytes, ty, in_dim, out_dim))
        };
        let gate = load("gate")?;
        let up = load("up")?;
        let down = load("down")?;
        let (d_model, d_ff) = (gate.in_dim, gate.out_dim);

        // The same uniform spread `npu_tool::synthetic_calibration` feeds the
        // device, so both halves of the comparison see the same input
        // distribution.
        let mut state = 0x51ed_1234u64;
        let x: Vec<f32> = (0..n_tokens * d_model)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();

        let mut out = Vec::new();
        let mut scratch = super::FfnScratch::default();
        // One untimed pass: the first touch of an mmap'd weight is a page
        // fault, and paging 78 MB in is not what this measures.
        super::swiglu_ffn_limited_into(
            &CpuBackend,
            &mut out,
            &mut scratch,
            &x,
            n_tokens,
            &gate,
            &up,
            &down,
            super::SwigluLimit::None,
        );

        let mut samples = Vec::with_capacity(repeats);
        for _ in 0..repeats {
            let started = std::time::Instant::now();
            super::swiglu_ffn_limited_into(
                &CpuBackend,
                &mut out,
                &mut scratch,
                &x,
                n_tokens,
                &gate,
                &up,
                &down,
                super::SwigluLimit::None,
            );
            samples.push(started.elapsed().as_secs_f64());
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let per = samples[samples.len() / 2];
        let flops = 3.0 * 2.0 * n_tokens as f64 * d_model as f64 * d_ff as f64;
        eprintln!(
            "cpu ffn  {block}  {d_model} -> {d_ff}  tokens={n_tokens}  \
             {:.3} ms/run  {:.1} GF/s  ({} type {})",
            per * 1000.0,
            flops / per / 1e9,
            crate::format::format_bytes(
                (gate.raw_bytes().len() + up.raw_bytes().len() + down.raw_bytes().len()) as u64
            ),
            gate.ggml_type(),
        );
        Ok(())
    }
}

/// How a decode step's recording is split into submissions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ChunkPlan {
    /// A first chunk of `first` layers, each next chunk `ratio` times the
    /// last.
    Geometric { first: usize, ratio: usize },
    /// Chunks of `layers` layers each.
    Equal { layers: usize },
}

impl ChunkPlan {
    /// The layer counts after which the step submits what it has recorded.
    pub fn ends(self, n_layers: usize) -> Vec<usize> {
        let mut ends = Vec::new();
        match self {
            ChunkPlan::Geometric { first, ratio } => {
                let mut end = first.max(1).min(n_layers);
                let mut width = first.max(1);
                while end < n_layers {
                    ends.push(end);
                    width *= ratio.max(1);
                    end += width;
                }
            }
            ChunkPlan::Equal { layers } => {
                let per = layers.max(1);
                let mut end = per;
                while end < n_layers {
                    ends.push(end);
                    end += per;
                }
            }
        }
        ends
    }
}

/// The plans the step is timed on, the default first. The default was
/// tuned on one model and holds on the larger dense files; a model whose
/// layers are quick on the card next to their recording wants the device
/// closer behind the host, which the smaller ratio and the equal split
/// give it (measured: a 360M file +11% at ratio 2 and +20% in fours, a
/// 2B +13% at ratio 2, while a 1B lost 7% at ratio 2 — and no rule read
/// off the file told them apart).
const CHUNK_PLANS: [ChunkPlan; 3] = [
    ChunkPlan::Geometric { first: 2, ratio: 3 },
    ChunkPlan::Geometric { first: 2, ratio: 2 },
    ChunkPlan::Equal { layers: 4 },
];

/// The experiment over [`CHUNK_PLANS`] — see `step_probe`. Another plan
/// is taken when it beats the default by 5%.
static CHUNK_PROBE: std::sync::Mutex<crate::engine::step_probe::ArmProbe> = std::sync::Mutex::new(
    crate::engine::step_probe::ArmProbe::new(CHUNK_PLANS.len(), 5),
);

/// Whether [`chunk_plan_forced`] answers — the plan is pinned from
/// outside and the probe stands down.
fn chunk_plan_pinned() -> bool {
    static PINNED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PINNED.get_or_init(|| {
        [
            "ORANGU_DECODE_CHUNKS",
            "ORANGU_DECODE_FIRST_CHUNK",
            "ORANGU_DECODE_CHUNK_RATIO",
        ]
        .iter()
        .any(|v| std::env::var_os(v).is_some())
    })
}

/// The plan pinned from outside, if any: `ORANGU_DECODE_CHUNKS` (equal
/// chunks, that many), `ORANGU_DECODE_FIRST_CHUNK` (`0` = equal chunks)
/// and `ORANGU_DECODE_CHUNK_RATIO` fix the plan and stop the probe.
fn chunk_plan_forced(n_layers: usize) -> Option<ChunkPlan> {
    if !chunk_plan_pinned() {
        return None;
    }
    static FIRST: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static RATIO: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let first = *FIRST.get_or_init(|| {
        std::env::var("ORANGU_DECODE_FIRST_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
    });
    let ratio = *RATIO.get_or_init(|| {
        std::env::var("ORANGU_DECODE_CHUNK_RATIO")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&r| r >= 1)
    });
    if first == Some(0) || std::env::var_os("ORANGU_DECODE_CHUNKS").is_some() {
        let chunks = decode_submit_chunks(n_layers);
        return Some(ChunkPlan::Equal {
            layers: n_layers.div_ceil(chunks.max(1)),
        });
    }
    if first.is_none() && ratio.is_none() {
        return None;
    }
    Some(ChunkPlan::Geometric {
        first: first.unwrap_or(2),
        ratio: ratio.unwrap_or(3),
    })
}

/// The layer counts after which the decode step submits what it has
/// recorded so far — see `GemmaModel::record_decode_forward` and
/// `LlamaModel::record_decode_run`.
///
/// Recording is CPU work, and only the part recorded *before the first
/// submission* is exposed; everything after it is recorded while the
/// device runs what came before. Equal chunks (`ORANGU_DECODE_CHUNKS`)
/// expose a third of the token's recording, which at a few
/// microseconds a dispatch is measurable against a token of a few
/// milliseconds. So the default plan's first chunk is two layers and each
/// next chunk is three times the last (`ORANGU_DECODE_FIRST_CHUNK` sets
/// the first, `ORANGU_DECODE_CHUNK_RATIO` the growth; `0` keeps the equal
/// split): the device starts after two layers' recording, and the
/// submissions stay few. Two rather than one: a single-layer first
/// submission is a burst too short for a card that has parked its clocks
/// between requests, and a request that started that way was seen running
/// its whole length at the parked rate; two layers never did.
///
/// Unpinned, the plan is whichever of [`CHUNK_PLANS`] the step is fastest
/// on here, timed on the machine's own steps ([`note_decode_step`]).
pub fn decode_chunk_ends(n_layers: usize) -> Vec<usize> {
    let plan = chunk_plan_forced(n_layers).unwrap_or_else(|| {
        CHUNK_PLANS[CHUNK_PROBE.lock().unwrap_or_else(|p| p.into_inner()).arm()]
    });
    plan.ends(n_layers)
}

/// Records how long a decode step took, against the chunk plan
/// [`decode_chunk_ends`] handed out for it. Called once per single-token
/// step by every family that records its step in chunks; a prefill is not
/// a step of this kind and the callers check.
///
/// The tail experiment (`backend::tail_prefers_host`) times the same
/// steps; while it is timing, its arms shape the step and this one stands
/// aside, dropping any round it had in progress.
pub fn note_decode_step(elapsed: std::time::Duration) {
    if chunk_plan_pinned() {
        return;
    }
    let mut probe = CHUNK_PROBE.lock().unwrap_or_else(|p| p.into_inner());
    if crate::engine::backend::tail_probe_is_timing() {
        probe.pause();
        return;
    }
    let noted = probe.note(elapsed);
    drop(probe);
    if crate::engine::env::flag_on("ORANGU_CHUNK_TRACE") {
        use crate::engine::step_probe::{Noted, Round};
        let print_round = |r: &Round| {
            let arms: Vec<String> = r
                .medians
                .iter()
                .zip(CHUNK_PLANS.iter())
                .map(|(m, plan)| format!("{plan:?} {:.2} ms", *m as f64 / 1e6))
                .collect();
            eprintln!(
                "orangu-server: [chunks] round {}: {} — {:?}",
                r.number,
                arms.join(", "),
                CHUNK_PLANS[r.winner]
            );
        };
        match &noted {
            Noted::Nothing => {}
            Noted::Round(r) => print_round(r),
            Noted::Decided(r, v) => {
                print_round(r);
                eprintln!(
                    "orangu-server: [chunks] rounds won {:?} — {:?}",
                    v.wins, CHUNK_PLANS[v.arm]
                );
            }
        }
    }
}

/// How many `queue.submit()` calls one decode step's layer loop is
/// split across (`ORANGU_DECODE_CHUNKS`). Read once and cached. Clamped to
/// `1..=n_layers` — `1` submits the whole token once, and no more than
/// one submit per layer is meaningful. A malformed value falls back to
/// the default rather than erroring a live decode. More chunks overlap
/// more of the CPU-side submission cost with GPU execution but add a
/// little per-submission barrier overhead, so the default sits below one
/// submit per layer.
fn decode_submit_chunks(n_layers: usize) -> usize {
    // The CPU↔GPU submission overlap this buys saturates early:
    // throughput climbs as chunks go from 1 to 3 and is flat from 3
    // upward. `3` sits at that knee, so it keeps the full overlap while
    // paying only 3 `queue.submit()` calls (and allocating only 3 command
    // encoders) per token — cutting the per-token `vkQueueSubmit` *and*
    // `radv_BeginCommandBuffer`-`memset` cost, both of which scale with
    // the submitted-command-buffer count.
    const DEFAULT_CHUNKS: usize = 3;
    static CHUNKS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let requested = *CHUNKS.get_or_init(|| {
        std::env::var("ORANGU_DECODE_CHUNKS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(DEFAULT_CHUNKS)
    });
    requested.clamp(1, n_layers.max(1))
}

/// A layer's gate and up projections as one matrix where the checkpoint
/// lays them out adjacently (`QuantMatrix::adjacent_pair`), for the fused
/// decode chain's one-dispatch form. `None` where they are not, or under
/// `ORANGU_FFN_GATE_UP=0`, the control arm.
pub fn ffn_gate_up_pair(
    gate: &crate::engine::loader::QuantMatrix,
    up: &crate::engine::loader::QuantMatrix,
) -> Option<crate::engine::loader::QuantMatrix> {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_FFN_GATE_UP"));
    on.then(|| crate::engine::loader::QuantMatrix::adjacent_pair(gate, up))
        .flatten()
}

/// Checks any architecture's batched decode against its own solo path, on
/// whatever model a GPU test loads: each row of a batch must get the logits
/// its sequence's own step or verify gives, to the narrow-pass kernels'
/// rounding, and pick the same token.
#[cfg(test)]
pub mod batch_checks {
    use super::{DecodeRow, ForwardOutcome, ModelForward};
    use crate::engine::kv_cache::{KvCache, RollbackPoint};

    /// Where a verify from `pos` can be taken back to: a recurrent cache's
    /// states, saved before it; nothing for one of attention rows alone.
    fn checkpoint(cache: &KvCache, pos: usize) -> Option<RollbackPoint> {
        cache
            .has_recurrent()
            .then(|| cache.rollback_point(pos).expect("a local cache rolls back"))
    }

    /// Keeps the first `kept` of the `input` a verify from `pos` took in, as
    /// a request does: the attention rows cut back, a recurrent state put
    /// back behind its `kept`-th row (or saved and run again).
    fn keep(
        model: &dyn ModelForward,
        cache: &mut KvCache,
        checkpoint: Option<&RollbackPoint>,
        pos: usize,
        input: &[u32],
        kept: usize,
        slot: usize,
    ) {
        match checkpoint {
            Some(checkpoint) => {
                if !cache.keep_verified(checkpoint, &input[..kept]) {
                    cache.rollback(checkpoint).expect("roll back");
                    model
                        .forward(cache, &input[..kept], pos, slot)
                        .expect("the kept tokens again");
                }
            }
            None => cache.truncate(pos + kept).expect("roll back"),
        }
    }

    /// Two prompts of distinct lengths, prefilled into their own caches.
    fn prefilled(model: &dyn ModelForward) -> ([Vec<u32>; 2], Vec<KvCache>) {
        let prompts: [Vec<u32>; 2] = [
            (0..40u32).map(|i| 100 + (i * 37) % 2000).collect(),
            (0..23u32).map(|i| 300 + (i * 53) % 1700).collect(),
        ];
        let caches = prompts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut cache = model.new_kv_cache(96);
                model.forward(&mut cache, p, 0, i).expect("prefill");
                cache
            })
            .collect();
        (prompts, caches)
    }

    /// `b`'s difference from `s`, relative to `s`. An entry both sides hold
    /// at the same non-finite value — a padded vocabulary slot masked to
    /// `-inf` — is the same, not a NaN.
    fn relative_rms(b: &[f32], s: &[f32]) -> f64 {
        let (mut diff2, mut val2) = (0f64, 0f64);
        for (&x, &y) in b.iter().zip(s) {
            if !y.is_finite() && x == y {
                continue;
            }
            diff2 += f64::from((x - y) * (x - y));
            val2 += f64::from(y * y);
        }
        (diff2 / val2).sqrt()
    }

    fn compare(what: &str, b: &[f32], s: &[f32], tolerance: f64) {
        let rms = relative_rms(b, s);
        let (ab, as_) = (
            crate::engine::sampling::argmax(b),
            crate::engine::sampling::argmax(s),
        );
        println!("{what}: rms {rms:.2e}, argmax {ab} / {as_}");
        assert!(rms < tolerance, "{what} rms {rms}");
        // Another pick passes only as a tie: the solo pass ranks it within
        // `tolerance` of its top logit, relative to that logit.
        if ab != as_ {
            let top = s[as_ as usize];
            let gap = top - s[ab as usize];
            println!("{what}: a tie, {gap:.4} below the top logit {top:.3}");
            assert!(
                f64::from(gap) <= tolerance * f64::from(top.abs()),
                "{what} picks another token, {gap} below the top"
            );
        }
    }

    /// The bound a batched row is held to: `tolerance`, or a multiple of the
    /// model's own difference between its multi-token passes and its decode
    /// steps over the same tokens, whichever is wider — three times, or ten
    /// where a recurrent state carries the difference into every later
    /// step. A batch takes the
    /// multi-token kernels, and on a device with integer-dot GEMM those
    /// quantize the activations a decode step keeps in float, so a
    /// quantized file carries that difference into every batched row with
    /// no batching involved. Both multi-token passes are measured — a
    /// prompt's (the last row) and a verify's (every row) — since an
    /// architecture may run them on different paths.
    fn bound(model: &dyn ModelForward, tolerance: f64) -> f64 {
        let rms = relative_rms;
        let prompt: Vec<u32> = (0..40u32).map(|i| 100 + (i * 37) % 2000).collect();
        let next = [911u32, 57, 1302];
        let prefilled = || {
            let mut cache = model.new_kv_cache(96);
            model.forward(&mut cache, &prompt, 0, 0).expect("prefill");
            cache
        };
        let mut stepped = prefilled();
        let steps: Vec<Vec<f32>> = (0..next.len())
            .map(|i| {
                model
                    .forward(&mut stepped, &next[i..=i], prompt.len() + i, 0)
                    .expect("decode step")
            })
            .collect();
        let last = model
            .forward(&mut prefilled(), &next, prompt.len(), 0)
            .expect("prompt pass");
        let mut floor = rms(&last, steps.last().expect("steps"));
        if let Ok(rows) = model.forward_all_logits(&mut prefilled(), &next, prompt.len(), 0) {
            for (b, s) in rows.iter().zip(&steps) {
                floor = floor.max(rms(b, s));
            }
        }
        let factor = if model.new_kv_cache(1).has_recurrent() {
            10.0
        } else {
            3.0
        };
        let bound = tolerance.max(factor * floor);
        println!(
            "the model's own multi-token passes are up to {floor:.2e} off its decode steps; bound {bound:.2e}"
        );
        bound
    }

    fn logits_of(o: &ForwardOutcome) -> Vec<f32> {
        match o {
            ForwardOutcome::Logits(l) => l.clone(),
            _ => panic!("no sampling was asked for"),
        }
    }

    /// Two sequences' decode steps taken together give each the logits of
    /// its own solo steps — over a batched step, one with the rows in the
    /// other order, and a solo step after them.
    pub fn decode_batch_matches_each_rows_solo_step(model: &dyn ModelForward, tolerance: f64) {
        assert!(model.batches_decode(), "the model says it does not batch");
        let tolerance = bound(model, tolerance);
        let next: [[u32; 3]; 2] = [[911, 57, 1302], [1207, 640, 88]];
        let (prompts, mut solo_caches) = prefilled(model);
        let solo: Vec<Vec<Vec<f32>>> = solo_caches
            .iter_mut()
            .enumerate()
            .map(|(i, cache)| {
                (0..3)
                    .map(|step| {
                        model
                            .forward(cache, &next[i][step..=step], prompts[i].len() + step, i)
                            .expect("solo step")
                    })
                    .collect()
            })
            .collect();
        let (_, mut caches) = prefilled(model);
        let mut got: Vec<Vec<Vec<f32>>> = vec![Vec::new(), Vec::new()];
        for (step, order) in [[0usize, 1], [1, 0]].iter().enumerate() {
            let (first, second) = caches.split_at_mut(1);
            let mut by_seq = [Some(&mut first[0]), Some(&mut second[0])];
            let mut rows: Vec<DecodeRow<'_>> = order
                .iter()
                .map(|&i| DecodeRow {
                    cache: by_seq[i].take().expect("each sequence once"),
                    pos: prompts[i].len() + step,
                    slot: i,
                })
                .collect();
            let tokens: Vec<u32> = order.iter().map(|&i| next[i][step]).collect();
            let batched = model
                .forward_decode_batch(&mut rows, &tokens)
                .expect("batched step")
                .expect("the batch serves this model");
            for (&i, logits) in order.iter().zip(batched) {
                got[i].push(logits);
            }
        }
        for (i, cache) in caches.iter_mut().enumerate() {
            got[i].push(
                model
                    .forward(cache, &next[i][2..=2], prompts[i].len() + 2, i)
                    .expect("solo step after the batch"),
            );
        }
        for i in 0..2 {
            for step in 0..3 {
                compare(
                    &format!("sequence {i} step {step}"),
                    &got[i][step],
                    &solo[i][step],
                    tolerance,
                );
            }
        }
        for (b, s) in caches.iter().zip(&solo_caches) {
            assert_eq!(b.committed_len(), s.committed_len());
        }
    }

    /// A verify taken into a batched step gives the verifying sequence the
    /// logits of its own `forward_verify` at every position and the decoding
    /// one those of its own step, then the same with the roles swapped after
    /// a rollback, then both verifying at once, then a solo step on each.
    pub fn decode_batch_verifies_a_draft_as_its_own_pass_would(
        model: &dyn ModelForward,
        tolerance: f64,
    ) {
        assert!(
            model.batches_verify(),
            "the model says it does not batch a verify"
        );
        let tolerance = bound(model, tolerance);
        let (prompts, mut solo) = prefilled(model);
        let (_, mut batched) = prefilled(model);
        let mut pos = [prompts[0].len(), prompts[1].len()];
        let rounds: [(usize, Vec<u32>, usize, Vec<u32>); 4] = [
            (0, vec![911], 1, vec![1207, 640, 88, 1500, 7]),
            (1, vec![33], 0, vec![57, 1302, 400, 12]),
            (0, vec![12], 1, vec![5, 1606, 7]),
            (1, vec![13], 0, vec![808, 9, 1010]),
        ];
        for (round, (dec, dec_tokens, ver, ver_tokens)) in rounds.iter().enumerate() {
            let solo_dec = model
                .forward(&mut solo[*dec], dec_tokens, pos[*dec], *dec)
                .expect("solo step");
            let solo_mark = checkpoint(&solo[*ver], pos[*ver]);
            let batched_mark = checkpoint(&batched[*ver], pos[*ver]);
            let solo_ver = model
                .forward_verify(&mut solo[*ver], ver_tokens, pos[*ver], *ver)
                .expect("solo verify");
            let (lo, hi) = batched.split_at_mut(1);
            let (dec_cache, ver_cache) = if *dec == 0 {
                (&mut lo[0], &mut hi[0])
            } else {
                (&mut hi[0], &mut lo[0])
            };
            let mut rows = vec![
                DecodeRow {
                    cache: dec_cache,
                    pos: pos[*dec],
                    slot: *dec,
                },
                DecodeRow {
                    cache: ver_cache,
                    pos: pos[*ver],
                    slot: *ver,
                },
            ];
            let tokens: [&[u32]; 2] = [dec_tokens, ver_tokens];
            let out = model
                .forward_decode_batch_verify(&mut rows, &tokens, &[None, None])
                .expect("batched verify")
                .expect("the batch serves this model");
            assert_eq!(out[0].len(), 1);
            assert_eq!(out[1].len(), ver_tokens.len());
            compare(
                &format!("round {round}: the decoding row"),
                &logits_of(&out[0][0]),
                &solo_dec,
                tolerance,
            );
            for (k, (o, s)) in out[1].iter().zip(&solo_ver).enumerate() {
                compare(
                    &format!("round {round}: verify position {k}"),
                    &logits_of(o),
                    s,
                    tolerance,
                );
            }
            pos[*dec] += 1;
            // Two of the draft kept: the token and one more.
            for (caches, mark) in [(&mut solo, &solo_mark), (&mut batched, &batched_mark)] {
                keep(
                    model,
                    &mut caches[*ver],
                    mark.as_ref(),
                    pos[*ver],
                    ver_tokens,
                    2,
                    *ver,
                );
            }
            pos[*ver] += 2;
        }
        let drafts: [Vec<u32>; 2] = [vec![71, 802, 13, 1999], vec![640, 5, 1201, 77, 9]];
        let solo_marks: Vec<_> = (0..2).map(|i| checkpoint(&solo[i], pos[i])).collect();
        let batched_marks: Vec<_> = (0..2).map(|i| checkpoint(&batched[i], pos[i])).collect();
        let solo_out: Vec<Vec<Vec<f32>>> = (0..2)
            .map(|i| {
                model
                    .forward_verify(&mut solo[i], &drafts[i], pos[i], i)
                    .expect("solo verify")
            })
            .collect();
        let (lo, hi) = batched.split_at_mut(1);
        let mut rows = vec![
            DecodeRow {
                cache: &mut lo[0],
                pos: pos[0],
                slot: 0,
            },
            DecodeRow {
                cache: &mut hi[0],
                pos: pos[1],
                slot: 1,
            },
        ];
        let tokens: [&[u32]; 2] = [&drafts[0], &drafts[1]];
        let out = model
            .forward_decode_batch_verify(&mut rows, &tokens, &[None, None])
            .expect("batched verify")
            .expect("the batch serves this model");
        for i in 0..2 {
            for (k, (o, s)) in out[i].iter().zip(&solo_out[i]).enumerate() {
                compare(
                    &format!("both verify: sequence {i} position {k}"),
                    &logits_of(o),
                    s,
                    tolerance,
                );
            }
            for (caches, marks) in [(&mut solo, &solo_marks), (&mut batched, &batched_marks)] {
                keep(
                    model,
                    &mut caches[i],
                    marks[i].as_ref(),
                    pos[i],
                    &drafts[i],
                    1,
                    i,
                );
            }
            pos[i] += 1;
        }
        for i in 0..2 {
            let s = model
                .forward(&mut solo[i], &[5], pos[i], i)
                .expect("solo step");
            let b = model
                .forward(&mut batched[i], &[5], pos[i], i)
                .expect("solo step after the batch");
            compare(&format!("sequence {i} after the batch"), &b, &s, tolerance);
            assert_eq!(batched[i].committed_len(), solo[i].committed_len());
        }
    }
}

/// Runs `layers` over a prompt chunk of `prompt` tokens and a decode step,
/// for what that loads and builds; what it computes means nothing.
pub fn warm_layers(
    model: &dyn ModelForward,
    layers: std::ops::Range<usize>,
    prompt: usize,
) -> Result<()> {
    let mut cache = model.new_kv_cache_for_layers(layers.clone(), prompt + 1);
    let vocab = model.config().n_vocab.clamp(2, 1000) as u32;
    let tokens: Vec<u32> = (0..prompt as u32)
        .map(|i| 1 + i * 7 % (vocab - 1))
        .collect();
    // The stream may be wider at `layers.start` than `embed` makes it.
    let width = model.stream_width(layers.start);
    for (chunk, pos) in [(&tokens[..], 0), (&tokens[..1], prompt)] {
        let hidden = model
            .embed(chunk)?
            .chunks_exact(model.stream_width(0))
            .flat_map(|row| row.iter().copied().cycle().take(width))
            .collect();
        model.forward_layers(&mut cache, hidden, chunk, layers.clone(), pos)?;
    }
    Ok(())
}

/// Checks any architecture's layer split against its own whole pass: cut at
/// every layer [`ModelForward::split_allowed`] permits, `embed`, the two
/// halves over caches of their own and `head` must give the logits
/// `forward` does, bit for bit, for a prompt and the decode steps after it.
#[cfg(test)]
pub mod split_checks {
    use super::ModelForward;

    /// Runs `tokens[..prompt]` as one chunk, then the rest one at a time,
    /// whole and at every allowed cut, and returns the cuts it checked.
    pub fn check_every_split(
        model: &dyn ModelForward,
        tokens: &[u32],
        prompt: usize,
    ) -> Vec<usize> {
        assert!(model.supports_layer_split());
        let n = model.config().n_layer;
        let width = model.stream_width(n);
        let capacity = tokens.len();
        let chunks =
            || std::iter::once((0, prompt)).chain((prompt..tokens.len()).map(|pos| (pos, pos + 1)));

        let mut cache = model.new_kv_cache(capacity);
        let whole: Vec<Vec<f32>> = chunks()
            .map(|(from, to)| {
                model
                    .forward(&mut cache, &tokens[from..to], from, 0)
                    .unwrap()
            })
            .collect();

        let cuts: Vec<usize> = (1..n).filter(|&at| model.split_allowed(at)).collect();
        for &at in &cuts {
            let mut first = model.new_kv_cache_for_layers(0..at, capacity);
            let mut second = model.new_kv_cache_for_layers(at..n, capacity);
            let pieces: Vec<Vec<f32>> = chunks()
                .map(|(from, to)| {
                    let chunk = &tokens[from..to];
                    let x = model.embed(chunk).unwrap();
                    let x = model
                        .forward_layers(&mut first, x, chunk, 0..at, from)
                        .unwrap();
                    assert_eq!(x.len(), chunk.len() * model.stream_width(at));
                    let x = model
                        .forward_layers(&mut second, x, chunk, at..n, from)
                        .unwrap();
                    model
                        .head(&x[(chunk.len() - 1) * width..], 1)
                        .unwrap()
                        .pop()
                        .unwrap()
                })
                .collect();
            assert_eq!(pieces, whole, "split at layer {at}");
            super::warm_layers(model, at..n, prompt).unwrap();
        }
        cuts
    }
}

#[cfg(test)]
mod multi_position_declarations {
    /// Every `ModelForward` that has its own `forward_all_logits` says so in
    /// `has_multi_position`, and none says so without one: start-up takes
    /// the declaration instead of running a forward to find out.
    #[test]
    fn every_multi_position_path_is_declared() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(root.join("src/engine/arch"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|e| e == "rs") && !p.ends_with("mod.rs"))
            .collect();
        files.push(root.join("src/bin/orangu-server/workers/pipeline.rs"));
        let mut checked = 0;
        for path in files {
            let text = std::fs::read_to_string(&path).unwrap();
            if !text.contains("ModelForward for ") {
                continue;
            }
            let path_ = path.display();
            let overrides = text.contains("\n    fn forward_all_logits(\n");
            let declares = text.contains("fn has_multi_position(&self) -> bool {\n        true\n");
            assert_eq!(
                overrides,
                declares,
                "{path_}: forward_all_logits {} but has_multi_position {}",
                if overrides {
                    "is overridden"
                } else {
                    "is the default"
                },
                if declares {
                    "says true"
                } else {
                    "is the default"
                },
            );
            checked += usize::from(declares);
        }
        assert!(checked >= 17, "only {checked} declarations found");
    }
}
