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

//! Flint (`general.architecture = "flint"`), e.g. `unsloth/flint-v1.1-GGUF`.
//!
//! A pre-norm transformer — attention, residual, FFN, residual — built from
//! parts this engine already has, with three choices of its own:
//!
//! - **Attention** is GQA with a per-head QK RMSNorm and NEOX rotation over
//!   the whole head, plus a learned **attention sink** per query head
//!   (`attn_sinks`): one extra logit that takes softmax mass and contributes
//!   no value.
//! - **Two kinds of layer**, named per layer by
//!   `attention.sliding_window_pattern`: sliding-window layers attend the
//!   last `attention.sliding_window` positions, the rest attend the whole
//!   prefix. `attention.rope_pattern` says which layers rotate — in the
//!   released files exactly the sliding-window ones, so the full-attention
//!   layers are NoPE. Every layer rotates with the one global base.
//! - **The FFN** is the DeepSeek-V3 shape [`super::ffn::LayerFfn`] builds —
//!   dense on the `leading_dense_block_count` first layers, then
//!   sigmoid-routed experts (renormalized, scaled) beside an always-on
//!   shared expert. `expert_shared_count` shared experts are stored as one
//!   network `expert_shared_feed_forward_length` wide.
//!
//! The layer loop is host-orchestrated like `minimax-m3`'s: every matmul and
//! expert dispatches to the `Backend`, and attention runs on the host,
//! because the sink is a term the shared attention kernels do not take.

use anyhow::{Context, Result};
use rayon::prelude::*;
use std::sync::Arc;

use super::ffn::{FfnLimits, LayerFfn};
use super::{ExpertRouting, FfnScratch, ModelForward, Seqs};
use crate::engine::backend::vulkan::FusedAttentionLayerInput;
use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::decode_stages::{self, Stage};
use crate::engine::kv_cache::{KvCache, LayerCache};
use crate::engine::loader::{LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::tensor;

struct FlintLayer {
    attn_norm: Vec<f32>,
    wq: QuantMatrix,
    wk: QuantMatrix,
    wv: QuantMatrix,
    wo: QuantMatrix,
    /// `[head_dim]`, the same vector for every head, before rotation.
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// `attn_sinks`, `[n_head]` — one sink logit per query head.
    sinks: Vec<f32>,
    /// Attends the last `n_swa` positions rather than the whole prefix.
    sliding: bool,
    /// Rotates Q and K; a layer that does not is NoPE.
    rotates: bool,
    ffn_norm: Vec<f32>,
    ffn: LayerFfn,
}

pub struct FlintModel {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    layers: Vec<FlintLayer>,
    routing: ExpertRouting,
    /// NEOX pairing over the whole head.
    rope: tensor::RopeParams,
    /// `attention.sliding_window` — positions a sliding-window layer sees,
    /// its own included.
    n_swa: usize,
}

/// A per-layer boolean array (`attention.sliding_window_pattern`,
/// `attention.rope_pattern`): exactly one entry per layer.
fn layer_pattern(loaded: &LoadedModel, key: &str, n_layer: usize) -> Result<Vec<bool>> {
    let values = loaded
        .metadata_array_u64(key)
        .with_context(|| format!("missing {key}"))?;
    anyhow::ensure!(
        values.len() == n_layer,
        "{key} has {} entries for {n_layer} layers",
        values.len()
    );
    Ok(values.into_iter().map(|v| v != 0).collect())
}

impl FlintModel {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let mut config = loaded.config.clone();
        // Flint rotates the whole head; the loader's own default,
        // `n_embd / n_head`, is half of it here.
        config.rope_dim = loaded
            .metadata_u64("rope.dimension_count")
            .map_or(config.head_dim, |v| v as usize);
        anyhow::ensure!(
            config.rope_dim == config.head_dim,
            "rope.dimension_count ({}) must equal the head width ({})",
            config.rope_dim,
            config.head_dim
        );
        anyhow::ensure!(
            config.n_head_kv > 0 && config.n_head.is_multiple_of(config.n_head_kv),
            "head_count ({}) is not a multiple of head_count_kv ({})",
            config.n_head,
            config.n_head_kv
        );
        let n_layer = config.n_layer;
        let n_dense = loaded
            .metadata_u64("leading_dense_block_count")
            .unwrap_or(0) as usize;
        let n_expert = loaded
            .metadata_u64("expert_count")
            .context("missing expert_count")? as usize;
        let routing = ExpertRouting::from_gguf(loaded)?;
        let n_swa = loaded
            .metadata_u64("attention.sliding_window")
            .context("missing attention.sliding_window")? as usize;
        anyhow::ensure!(n_swa > 0, "attention.sliding_window must be nonzero");
        let sliding = layer_pattern(loaded, "attention.sliding_window_pattern", n_layer)?;
        let rotates = layer_pattern(loaded, "attention.rope_pattern", n_layer)?;

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        let output_weight = loaded
            .matrix("output.weight")
            .context("loading output.weight")?;

        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let get = |suffix: &str| -> Result<Vec<f32>> {
                let name = format!("blk.{il}.{suffix}");
                Ok(loaded
                    .tensor(&name)
                    .with_context(|| format!("loading {name}"))?
                    .0)
            };
            let get_matrix = |suffix: &str| -> Result<QuantMatrix> {
                let name = format!("blk.{il}.{suffix}");
                loaded
                    .matrix(&name)
                    .with_context(|| format!("loading {name}"))
            };
            let layer = FlintLayer {
                attn_norm: get("attn_norm.weight")?,
                wq: get_matrix("attn_q.weight")?,
                wk: get_matrix("attn_k.weight")?,
                wv: get_matrix("attn_v.weight")?,
                wo: get_matrix("attn_output.weight")?,
                q_norm: get("attn_q_norm.weight")?,
                k_norm: get("attn_k_norm.weight")?,
                sinks: get("attn_sinks.weight")?,
                sliding: sliding[il],
                rotates: rotates[il],
                ffn_norm: get("ffn_norm.weight")?,
                ffn: LayerFfn::load(loaded, il, il < n_dense, Some(n_expert))?,
            };
            anyhow::ensure!(
                layer.sinks.len() == config.n_head,
                "layer {il}: attn_sinks has {} values for {} heads",
                layer.sinks.len(),
                config.n_head
            );
            anyhow::ensure!(
                layer.q_norm.len() == config.head_dim && layer.k_norm.len() == config.head_dim,
                "layer {il}: the QK norms are not one head ({}) wide",
                config.head_dim
            );
            layers.push(layer);
        }

        let rope = tensor::RopeParams {
            rope_dim: config.rope_dim,
            freq_base: config.rope_freq_base,
            layout: tensor::RopeLayout::Neox,
            ..tensor::RopeParams::default()
        };
        Ok(Self {
            config,
            backend,
            tok_embeddings,
            output_norm,
            output_weight,
            layers,
            routing,
            rope,
            n_swa,
        })
    }

    /// Every layer, from the token embeddings to the last residual —
    /// `[n_tokens, n_embd]`. `seqs` says whose cache and position each token
    /// is: one sequence's run, or a batch's rows. The projections and the
    /// experts run over every token at once either way; each sequence's
    /// tokens rotate at their own positions and attend their own cache.
    fn run_layers(&self, seqs: &mut Seqs<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        self.run_layers_observed(seqs, tokens, &mut |_, _| {})
    }

    /// [`Self::run_layers`], handing each layer's output residual to
    /// `observe` — for checking a layer at a time against a reference.
    fn run_layers_observed(
        &self,
        seqs: &mut Seqs<'_, '_>,
        tokens: &[u32],
        observe: &mut dyn FnMut(usize, &[f32]),
    ) -> Result<Vec<f32>> {
        let cfg = &self.config;
        let n_tokens = tokens.len();
        let n_embd = cfg.n_embd;
        let eps = cfg.rms_eps;
        let _clock = super::hold_clock_for_step(self.backend.as_ref(), n_tokens);
        let _ops = super::OpSpan::open(self.backend.as_ref(), seqs.pos(0));

        let mut x = vec![0f32; n_tokens * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(tok < cfg.n_vocab, "token id {tok} is out of vocab range");
            x[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
        }

        let runs = runs_of(seqs, n_tokens);
        let mut normed: Vec<f32> = Vec::new();
        let mut ffn_out: Vec<f32> = Vec::new();
        let mut scratch = FfnScratch::default();
        for (il, layer) in self.layers.iter().enumerate() {
            tensor::rmsnorm_into(&mut normed, &x, &layer.attn_norm, n_tokens, n_embd, eps);
            #[allow(unused_mut)]
            let mut attn = self.attention(layer, seqs, &runs, il, &normed, n_tokens);
            #[cfg(test)]
            nudge(il, &mut attn);
            tensor::add_inplace(&mut x, &attn);

            tensor::rmsnorm_into(&mut normed, &x, &layer.ffn_norm, n_tokens, n_embd, eps);
            layer.ffn.forward_into(
                self.backend.as_ref(),
                &self.routing,
                &mut ffn_out,
                &mut scratch,
                &normed,
                n_tokens,
                n_embd,
                FfnLimits::NONE,
                il,
            );
            tensor::add_inplace(&mut x, &ffn_out);
            observe(il, &x);
        }
        Ok(x)
    }

    /// One layer's attention from its normed input to the output
    /// projection's result, appending each token's K/V to its own
    /// sequence's cache on the way. `runs` is [`runs_of`] for `seqs`.
    fn attention(
        &self,
        layer: &FlintLayer,
        seqs: &mut Seqs<'_, '_>,
        runs: &[std::ops::Range<usize>],
        il: usize,
        normed: &[f32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let cfg = &self.config;
        let (n_head, n_head_kv, head_dim) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let kv_dim = n_head_kv * head_dim;
        let q_dim = n_head * head_dim;
        let eps = cfg.rms_eps;
        let backend = self.backend.as_ref();
        let device = backend.as_wgpu_on(layer.wo.device());

        // A one-token step runs the whole block on the card — the
        // projections, the norms and rotation, the cache write, attention
        // with the sink, and `wo` — as one submission.
        if n_tokens == 1
            && let Some(vulkan) = device
            && crate::engine::env::flag_on_unless_disabled("ORANGU_FUSED_ATTN_LAYER")
        {
            let pos = seqs.pos(0);
            let _stage = decode_stages::enter(Stage::Attn);
            let out = vulkan.fused_attention_layer(FusedAttentionLayerInput {
                normed,
                wq: &layer.wq,
                wgate: None,
                wk: &layer.wk,
                wv: &layer.wv,
                q_norm: &layer.q_norm,
                k_norm: &layer.k_norm,
                n_head,
                n_head_kv,
                head_dim,
                rope_dim: if layer.rotates { self.rope.rope_dim } else { 0 },
                rope_freq_base: self.rope.freq_base,
                eps,
                pos,
                o_rotation: None,
                wo: &layer.wo,
                cache: &mut seqs.cache(0).layers[il],
                batch_slot: 0,
                selection: None,
                window: layer.sliding.then_some(self.n_swa),
                sinks: Some(&layer.sinks),
            });
            if let Some(out) = out {
                return out;
            }
        }
        // Rows a one-token step wrote to the card alone come home before
        // this pass appends behind them and reads them here.
        if let Some(vulkan) = device {
            for t in 0..n_tokens {
                let lc = &mut seqs.cache(t).layers[il];
                if lc.has_device_only_rows() {
                    vulkan.fetch_layer_kv_rows(lc);
                }
            }
        }

        let project = decode_stages::enter(Stage::AttnProject);
        let ops = [
            MatmulOp {
                x: normed,
                n_tokens,
                w: &layer.wq,
            },
            MatmulOp {
                x: normed,
                n_tokens,
                w: &layer.wk,
            },
            MatmulOp {
                x: normed,
                n_tokens,
                w: &layer.wv,
            },
        ];
        let mut proj = backend.matmul_batch(&ops);
        let v = proj.pop().unwrap();
        let mut k = proj.pop().unwrap();
        let mut q = proj.pop().unwrap();

        if n_tokens <= SERIAL_MAX_TOKENS {
            for row in q.chunks_exact_mut(head_dim) {
                tensor::rmsnorm_inplace(row, &layer.q_norm, 1, head_dim, eps);
            }
            for row in k.chunks_exact_mut(head_dim) {
                tensor::rmsnorm_inplace(row, &layer.k_norm, 1, head_dim, eps);
            }
        } else {
            tensor::rmsnorm_inplace(&mut q, &layer.q_norm, n_tokens * n_head, head_dim, eps);
            tensor::rmsnorm_inplace(&mut k, &layer.k_norm, n_tokens * n_head_kv, head_dim, eps);
        }

        // Rotate every token at its own position and append it to its own
        // sequence's cache, in order: a later token of the same run reads
        // the earlier ones.
        for t in 0..n_tokens {
            if layer.rotates {
                let pos = seqs.pos(t);
                tensor::rope_apply_params_inplace(
                    &mut q[t * q_dim..(t + 1) * q_dim],
                    n_head,
                    head_dim,
                    pos,
                    None,
                    &self.rope,
                );
                tensor::rope_apply_params_inplace(
                    &mut k[t * kv_dim..(t + 1) * kv_dim],
                    n_head_kv,
                    head_dim,
                    pos,
                    None,
                    &self.rope,
                );
            }
            seqs.cache(t).layers[il].push(
                &k[t * kv_dim..(t + 1) * kv_dim],
                &v[t * kv_dim..(t + 1) * kv_dim],
            );
        }

        drop(project);

        // Each run attends its own cache, from its own first position.
        let core = decode_stages::enter(Stage::Attn);
        let n_swa = if layer.sliding { self.n_swa } else { 0 };
        let params = SinkParams {
            sinks: &layer.sinks,
            n_head,
            n_head_kv,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        let mut attn_out = vec![0f32; n_tokens * q_dim];
        for run in runs {
            let start_pos = seqs.pos(run.start);
            let cache = &mut seqs.cache(run.start).layers[il];
            sink_attention(
                &mut attn_out[run.start * q_dim..run.end * q_dim],
                &q[run.start * q_dim..run.end * q_dim],
                cache,
                &params,
                |t| causal_window(start_pos + t, n_swa),
            );
        }
        drop(core);
        let _out = decode_stages::enter(Stage::AttnOut);
        backend.matmul(&attn_out, n_tokens, &layer.wo)
    }

    /// The output norm and projection over `[n_tokens, n_embd]` hidden
    /// states.
    fn project(&self, hidden: &mut [f32], n_tokens: usize) -> Vec<f32> {
        let _stage = decode_stages::enter(Stage::Head);
        tensor::rmsnorm_inplace(
            hidden,
            &self.output_norm,
            n_tokens,
            self.config.n_embd,
            self.config.rms_eps,
        );
        self.backend.matmul(hidden, n_tokens, &self.output_weight)
    }
}

/// A relative change a test puts on one layer's attention output: the
/// layer index and the factor's offset from 1.
#[cfg(test)]
static NUDGE: std::sync::Mutex<Option<(usize, f32)>> = std::sync::Mutex::new(None);

#[cfg(test)]
fn nudge(il: usize, attn: &mut [f32]) {
    if let Some((layer, by)) = *NUDGE.lock().unwrap()
        && layer == il
    {
        attn.iter_mut().for_each(|a| *a *= 1.0 + by);
    }
}

/// The inclusive cached-position range a query at `pos` attends: the whole
/// prefix, or with `n_swa` nonzero the last `n_swa` positions, its own
/// included: a key is masked once `pos - key >= n_swa`.
fn causal_window(pos: usize, n_swa: usize) -> (usize, usize) {
    if n_swa > 0 {
        (pos.saturating_sub(n_swa - 1), pos)
    } else {
        (0, pos)
    }
}

/// The pass's tokens grouped by sequence: one range for a single run, one
/// per row for a decode batch, one per row's run for a verify batch. Every
/// range's tokens share a cache and sit at consecutive positions.
fn runs_of(seqs: &Seqs<'_, '_>, n_tokens: usize) -> Vec<std::ops::Range<usize>> {
    match seqs {
        Seqs::One { .. } => std::iter::once(0..n_tokens).collect(),
        Seqs::Rows(_) => (0..n_tokens).map(|t| t..t + 1).collect(),
        Seqs::Runs { owner, .. } => {
            let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
            for (t, &(row, _)) in owner.iter().enumerate() {
                match runs.last_mut() {
                    Some(run) if owner[run.start].0 == row => run.end = t + 1,
                    _ => runs.push(t..t + 1),
                }
            }
            runs
        }
    }
}

/// The shape [`sink_attention`] needs beside the queries and the cache.
pub struct SinkParams<'a> {
    /// One sink logit per query head, `[n_head]`.
    pub sinks: &'a [f32],
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub scale: f32,
}

/// The most tokens whose per-row steps (the q/k norms, the merge of the
/// key slices) run on the calling thread rather than across the pool.
const SERIAL_MAX_TOKENS: usize = 4;

/// Grouped-query attention with a per-head sink: each head's softmax runs
/// over its window's scores **and** its sink logit, and only the window's
/// values are averaged — ggml's `soft_max_ext` with a sink, where the sink
/// takes mass from the denominator and adds nothing to the output.
///
/// `q` and `out` are `[n_tokens, n_head * head_dim]`; `window(t)` is the
/// inclusive cached-position range query `t` attends, and `cache` must
/// already hold every position the windows reach. Keys and values are read
/// as the cache's `f16` rows ([`LayerCache::half_kv_rows`]); a compact
/// pool's rows are decoded and read as `f32`.
pub fn sink_attention(
    out: &mut [f32],
    q: &[f32],
    cache: &mut LayerCache,
    p: &SinkParams<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) {
    debug_assert_eq!(out.len(), q.len());
    debug_assert_eq!(p.sinks.len(), p.n_head);
    let n_tokens = q.len() / (p.n_head * p.head_dim);
    let n_task = n_tokens * p.n_head_kv;
    let max_keys = (0..n_tokens)
        .map(|t| {
            let (start, end) = window(t);
            end + 1 - start
        })
        .max()
        .unwrap_or(0);
    let splits = super::key_splits(n_task, max_keys);
    let (head_dim, kv_dim) = (p.head_dim, p.n_head_kv * p.head_dim);
    if !cache.has_compact_rows() {
        cache.half_kv_rows();
        let halves = cache.kept_half_kv_rows();
        sink_attention_split(
            out,
            q,
            p,
            &window,
            splits,
            |pos, g, x| {
                let at = pos * 2 * kv_dim + g * head_dim;
                tensor::dot_f16(&halves[at..at + head_dim], x)
            },
            |pos, g, dst, w| {
                let at = pos * 2 * kv_dim + kv_dim + g * head_dim;
                tensor::axpy_f16(dst, &halves[at..at + head_dim], w);
            },
        );
        return;
    }
    // A compact pool's sealed rows are read as `f32` only once decoded.
    if n_tokens > 0 {
        let from = (0..n_tokens).map(|t| window(t).0).min().unwrap_or(0);
        let to = (0..n_tokens).map(|t| window(t).1 + 1).max().unwrap_or(0);
        cache.decode_sealed_rows(from, to);
    }
    let rows = &*cache;
    sink_attention_split(
        out,
        q,
        p,
        &window,
        splits,
        |pos, g, x| tensor::dot(x, rows.key_at(pos, g, head_dim)),
        |pos, g, dst, w| tensor::axpy_inplace(dst, rows.value_at(pos, g, head_dim), w),
    );
    cache.release_decoded_rows();
}

/// [`sink_attention`]'s arithmetic over keys and values read through
/// `key_dot(pos, kv_head, q)` and `value_axpy(pos, kv_head, dst, w)`. One
/// task per (token, KV head, slice of its window, `splits` slices): the
/// group's query heads walk the slice's keys and values together, keeping
/// each head's running max, exponent sum and unweighted output; a merge per
/// (token, KV head) rescales the slices to a common max and brings in the
/// sink.
fn sink_attention_split(
    out: &mut [f32],
    q: &[f32],
    p: &SinkParams<'_>,
    window: &(impl Fn(usize) -> (usize, usize) + Sync),
    splits: usize,
    key_dot: impl Fn(usize, usize, &[f32]) -> f32 + Sync,
    value_axpy: impl Fn(usize, usize, &mut [f32], f32) + Sync,
) {
    let SinkParams {
        sinks,
        n_head,
        n_head_kv,
        head_dim,
        scale,
    } = *p;
    let group = n_head / n_head_kv;
    let q_dim = n_head * head_dim;
    let n_tokens = q.len() / q_dim;
    let n_task = n_tokens * n_head_kv;
    // Per slice: `[group][head_dim]` unweighted outputs, then `[group]`
    // maxes, then `[group]` exponent sums.
    let stride = group * (head_dim + 2);
    let mut parts = vec![0f32; n_task * splits * stride];
    parts.par_chunks_mut(stride).enumerate().for_each_init(
        Vec::<f32>::new,
        |scores, (index, part)| {
            let (task, slice) = (index / splits, index % splits);
            let (t, kv_head) = (task / n_head_kv, task % n_head_kv);
            let (start, end) = window(t);
            let n_keys = end + 1 - start;
            let lo = start + slice * n_keys / splits;
            let hi = start + (slice + 1) * n_keys / splits;
            let len = hi - lo;
            let (acc, stats) = part.split_at_mut(group * head_dim);
            let (maxes, sums) = stats.split_at_mut(group);
            scores.clear();
            scores.resize(group * len, 0.0);
            for pos in lo..hi {
                for g in 0..group {
                    let h = kv_head * group + g;
                    let qh = &q[t * q_dim + h * head_dim..t * q_dim + (h + 1) * head_dim];
                    scores[g * len + pos - lo] = key_dot(pos, kv_head, qh) * scale;
                }
            }
            for g in 0..group {
                let row = &mut scores[g * len..(g + 1) * len];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for s in row.iter_mut() {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                maxes[g] = max;
                sums[g] = sum;
            }
            for pos in lo..hi {
                for (g, dst) in acc.chunks_exact_mut(head_dim).enumerate() {
                    value_axpy(pos, kv_head, dst, scores[g * len + pos - lo]);
                }
            }
        },
    );
    let merge = |(task, o): (usize, &mut [f32])| {
        let kv_head = task % n_head_kv;
        let task_parts = &parts[task * splits * stride..(task + 1) * splits * stride];
        for (g, dst) in o.chunks_exact_mut(head_dim).enumerate() {
            let sink = sinks[kv_head * group + g];
            let stat = |slice: usize, at: usize| {
                task_parts[slice * stride + group * head_dim + at * group + g]
            };
            let max = (0..splits).map(|sl| stat(sl, 0)).fold(sink, f32::max);
            let mut denom = (sink - max).exp();
            dst.fill(0.0);
            for sl in 0..splits {
                // An empty slice's max is -inf: its weight is 0.
                let w = (stat(sl, 0) - max).exp();
                denom += w * stat(sl, 1);
                let part =
                    &task_parts[sl * stride + g * head_dim..sl * stride + (g + 1) * head_dim];
                tensor::axpy_inplace(dst, part, w);
            }
            let inv = 1.0 / denom;
            dst.iter_mut().for_each(|x| *x *= inv);
        }
    };
    if n_tokens <= SERIAL_MAX_TOKENS {
        out.chunks_mut(group * head_dim).enumerate().for_each(merge);
    } else {
        out.par_chunks_mut(group * head_dim)
            .enumerate()
            .for_each(merge);
    }
}

impl ModelForward for FlintModel {
    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        self.backend.as_wgpu()
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        let kv_dim = self.config.n_head_kv * self.config.head_dim;
        KvCache::new_with_dims(capacity, &vec![kv_dim; self.config.n_layer])
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "forward called with no tokens");
        let n_embd = self.config.n_embd;
        let x = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens)?;
        let mut last = x[(tokens.len() - 1) * n_embd..].to_vec();
        Ok(self.project(&mut last, 1))
    }

    /// Every input position's next-token logits, for the speculative
    /// verify step — sound because every cache slot here is positional, so
    /// `KvCache::truncate` rolls a rejected draft's tail back exactly.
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
        let n_tokens = tokens.len();
        let n_vocab = self.config.n_vocab;
        let mut h = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens)?;
        let flat = self.project(&mut h, n_tokens);
        anyhow::ensure!(
            flat.len() == n_tokens * n_vocab,
            "output projection produced {} logits, expected {}",
            flat.len(),
            n_tokens * n_vocab
        );
        Ok(flat.chunks(n_vocab).map(<[f32]>::to_vec).collect())
    }

    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !tokens.is_empty(),
            "forward_hidden_states called with no tokens"
        );
        let mut cache = self.new_kv_cache(tokens.len());
        let mut x = self.run_layers(
            &mut Seqs::One {
                cache: &mut cache,
                start_pos: 0,
            },
            tokens,
        )?;
        tensor::rmsnorm_inplace(
            &mut x,
            &self.output_norm,
            tokens.len(),
            self.config.n_embd,
            self.config.rms_eps,
        );
        Ok(x)
    }

    /// Every layer runs on the host's turn of the step, so a batch is the
    /// same layer loop with each row's keys on its own cache.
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
        let mut hidden = self.run_layers(&mut Seqs::Rows(rows), tokens)?;
        let flat = self.project(&mut hidden, n_rows);
        let n_vocab = flat.len() / n_rows;
        Ok(Some(
            flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect(),
        ))
    }

    /// A verify is a run of tokens on the host's turn like any other row,
    /// so it takes its tokens into the batch.
    fn batches_verify(&self) -> bool {
        super::batch_verify()
    }

    /// One step for several sequences, each row bringing its own run of
    /// tokens from its own position — one for a decode step, a draft for a
    /// verify — with every token's logits back, as its own step or
    /// `forward_all_logits` gives them.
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
        let mut hidden = self.run_layers(&mut Seqs::runs(rows, &widths), &flat)?;
        let logits = self.project(&mut hidden, n_tokens);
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
    use super::*;

    fn cache_with(rows: &[(Vec<f32>, Vec<f32>)], dim: usize) -> LayerCache {
        let mut cache = KvCache::new_with_dims(rows.len(), &[dim]);
        for (k, v) in rows {
            cache.layers[0].push(k, v);
        }
        cache.layers.remove(0)
    }

    /// The sink only rescales: the output is the plain softmax average
    /// times `Z / (Z + e^sink)`, `Z` the window's own partition sum.
    #[test]
    fn a_sink_scales_the_plain_average_by_its_share_of_the_mass() {
        let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..5)
            .map(|i| {
                let i = i as f32;
                (vec![0.3 * i, -0.2 * i + 1.0], vec![i, 1.0 - i])
            })
            .collect();
        let mut cache = cache_with(&rows, 2);
        let q = [0.7f32, -0.4];
        let scale = 0.5;
        let sink = 0.9f32;
        let mut got = [0f32; 2];
        sink_attention(
            &mut got,
            &q,
            &mut cache,
            &SinkParams {
                sinks: &[sink],
                n_head: 1,
                n_head_kv: 1,
                head_dim: 2,
                scale,
            },
            |_| (1, 4),
        );
        let scores: Vec<f32> = (1..=4)
            .map(|j| (q[0] * rows[j].0[0] + q[1] * rows[j].0[1]) * scale)
            .collect();
        let z: f32 = scores.iter().map(|s| s.exp()).sum();
        let mut want = [0f32; 2];
        for (s, j) in scores.iter().zip(1..=4) {
            for (want, value) in want.iter_mut().zip(rows[j].1.iter()) {
                *want += s.exp() / (z + sink.exp()) * value;
            }
        }
        // The cache's rows are read as `f16`.
        for d in 0..2 {
            assert!(
                (got[d] - want[d]).abs() < 2e-3 * (1.0 + want[d].abs()),
                "{got:?} against {want:?}"
            );
        }
    }

    /// Splitting each (token, KV head)'s window into slices sums the same
    /// softmax in a different order; and the `f16` rows read the same
    /// attention to within their rounding.
    #[test]
    fn split_windows_and_half_rows_match_one_slice_of_floats() {
        let (n_head, n_head_kv, head_dim) = (4usize, 2usize, 16usize);
        let kv_dim = n_head_kv * head_dim;
        let n_pos = 300;
        let wave = |i: usize, k: usize| ((i * 31 + k * 17) % 23) as f32 * 0.09 - 1.0;
        let rows: Vec<(Vec<f32>, Vec<f32>)> = (0..n_pos)
            .map(|i| {
                (
                    (0..kv_dim).map(|d| wave(i, d)).collect(),
                    (0..kv_dim).map(|d| wave(i, d + 5) * 0.5).collect(),
                )
            })
            .collect();
        let mut cache = cache_with(&rows, kv_dim);
        let n_tokens = 3;
        let q: Vec<f32> = (0..n_tokens * n_head * head_dim)
            .map(|i| wave(i, 3) * 0.3)
            .collect();
        let sinks = [0.4f32, -0.2, 1.1, 0.0];
        let p = SinkParams {
            sinks: &sinks,
            n_head,
            n_head_kv,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        // One full window, one sliding, one short.
        let window = |t: usize| [(0, 299), (180, 299), (0, 40)][t];
        let floats = |splits: usize| {
            let mut out = vec![0f32; q.len()];
            sink_attention_split(
                &mut out,
                &q,
                &p,
                &window,
                splits,
                |pos, g, x| tensor::dot(x, cache.key_at(pos, g, head_dim)),
                |pos, g, dst, w| tensor::axpy_inplace(dst, cache.value_at(pos, g, head_dim), w),
            );
            out
        };
        let one = floats(1);
        for splits in [2, 5, 64] {
            for (a, b) in floats(splits).iter().zip(&one) {
                assert!((a - b).abs() < 1e-5, "{splits} slices: {a} vs {b}");
            }
        }
        let mut half = vec![0f32; q.len()];
        sink_attention(&mut half, &q, &mut cache, &p, window);
        for (a, b) in half.iter().zip(&one) {
            assert!((a - b).abs() < 5e-3, "f16 rows: {a} vs {b}");
        }
    }

    #[test]
    fn a_sliding_window_keeps_the_last_n_positions() {
        assert_eq!(causal_window(0, 513), (0, 0));
        assert_eq!(causal_window(512, 513), (0, 512));
        assert_eq!(causal_window(513, 513), (1, 513));
        assert_eq!(causal_window(900, 0), (0, 900));
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf_write::TensorPlan;

    const VOCAB: u64 = 2304;
    const EMBD: u64 = 32;
    const HEADS: u64 = 4;
    const KV_HEADS: u64 = 2;
    const HEAD_DIM: u64 = 16;
    const EXPERTS: u64 = 4;
    const FF_EXP: u64 = 16;
    const FF_SHEXP: u64 = 32;
    const FF: u64 = 24;
    const LAYERS: u64 = 4;
    /// Small enough that every test prompt runs past it.
    const WINDOW: u32 = 6;
    /// Layer 0 dense and full, then sliding / full / sliding.
    const SLIDING: [bool; LAYERS as usize] = [false, true, false, true];
    /// A batch runs every projection and expert over all of its rows at
    /// once and a solo step over one: the sums run in a different order.
    const TOLERANCE: f64 = 1e-3;

    /// Deterministic weights in `[-scale, scale]`, different per tensor.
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

    fn synthetic_loaded() -> LoadedModel {
        // One file per call: the tests run in parallel in one process.
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-flint-synthetic-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        write_synthetic(&path);
        let loaded = LoadedModel::open(&path).expect("open the synthetic model");
        std::fs::remove_file(&path).ok();
        loaded
    }

    /// A four-layer `flint` file with a byte-level vocabulary — id `b` is
    /// byte `b` — so another engine can be handed the same file and text.
    fn write_synthetic(path: &std::path::Path) {
        let p = |s: &str| format!("flint.{s}");
        let bytes = crate::engine::tokenizer::byte_to_unicode_table();
        let tokens: Vec<GgufValue> = (0..VOCAB as usize)
            .map(|i| {
                GgufValue::String(match i {
                    0..256 => bytes[i].to_string(),
                    256 => "zz".to_string(),
                    _ => format!("<|filler_{i}|>"),
                })
            })
            .collect();
        let token_types: Vec<GgufValue> = (0..VOCAB as usize)
            .map(|i| GgufValue::I32(if i > 256 { 3 } else { 1 }))
            .collect();
        let pattern = || GgufValue::Array(SLIDING.iter().map(|&s| GgufValue::Bool(s)).collect());
        let metadata: Vec<(String, GgufValue)> = vec![
            (
                "tokenizer.ggml.model".into(),
                GgufValue::String("gpt2".into()),
            ),
            (
                "tokenizer.ggml.pre".into(),
                GgufValue::String("flint".into()),
            ),
            ("tokenizer.ggml.tokens".into(), GgufValue::Array(tokens)),
            (
                "tokenizer.ggml.token_type".into(),
                GgufValue::Array(token_types),
            ),
            (
                "tokenizer.ggml.merges".into(),
                GgufValue::Array(vec![GgufValue::String("z z".into())]),
            ),
            ("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(257)),
            (
                "tokenizer.ggml.add_bos_token".into(),
                GgufValue::Bool(false),
            ),
            (
                "general.architecture".into(),
                GgufValue::String("flint".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(LAYERS as u32)),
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
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-6)),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_gating_func"), GgufValue::U32(2)),
            (
                p("expert_feed_forward_length"),
                GgufValue::U32(FF_EXP as u32),
            ),
            (
                p("expert_shared_feed_forward_length"),
                GgufValue::U32(FF_SHEXP as u32),
            ),
            (p("expert_shared_count"), GgufValue::U32(2)),
            (p("expert_weights_scale"), GgufValue::F32(1.0)),
            (p("expert_weights_norm"), GgufValue::Bool(true)),
            (p("leading_dense_block_count"), GgufValue::U32(1)),
            (p("attention.sliding_window"), GgufValue::U32(WINDOW)),
            (p("attention.sliding_window_pattern"), pattern()),
            (p("attention.rope_pattern"), pattern()),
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
        for i in 0..LAYERS {
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            layer("attn_norm.weight", &[EMBD], 0.0);
            layer("attn_q.weight", &[EMBD, HEADS * HEAD_DIM], 0.3);
            layer("attn_k.weight", &[EMBD, KV_HEADS * HEAD_DIM], 0.3);
            layer("attn_v.weight", &[EMBD, KV_HEADS * HEAD_DIM], 0.3);
            layer("attn_output.weight", &[HEADS * HEAD_DIM, EMBD], 0.3);
            layer("attn_q_norm.weight", &[HEAD_DIM], 0.0);
            layer("attn_k_norm.weight", &[HEAD_DIM], 0.0);
            layer("attn_sinks.weight", &[HEADS], 2.0);
            layer("ffn_norm.weight", &[EMBD], 0.0);
            if i == 0 {
                layer("ffn_gate.weight", &[EMBD, FF], 0.3);
                layer("ffn_up.weight", &[EMBD, FF], 0.3);
                layer("ffn_down.weight", &[FF, EMBD], 0.3);
            } else {
                layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
                layer("ffn_gate_exps.weight", &[EMBD, FF_EXP, EXPERTS], 0.3);
                layer("ffn_up_exps.weight", &[EMBD, FF_EXP, EXPERTS], 0.3);
                layer("ffn_down_exps.weight", &[FF_EXP, EMBD, EXPERTS], 0.3);
                layer("ffn_gate_shexp.weight", &[EMBD, FF_SHEXP], 0.3);
                layer("ffn_up_shexp.weight", &[EMBD, FF_SHEXP], 0.3);
                layer("ffn_down_shexp.weight", &[FF_SHEXP, EMBD], 0.3);
            }
        }

        let scales: std::collections::HashMap<String, f32> =
            plans.iter().map(|(t, s)| (t.name.clone(), *s)).collect();
        let tensors: Vec<TensorPlan> = plans.into_iter().map(|(t, _)| t).collect();
        crate::gguf_write::write(
            path,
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
    }

    fn synthetic_model() -> FlintModel {
        FlintModel::load_with_backend(
            &synthetic_loaded(),
            Arc::new(crate::engine::backend::CpuBackend),
        )
        .expect("build the synthetic model")
    }

    /// Writes the synthetic file to `ORANGU_FLINT_SYNTHETIC` and prints the
    /// last token's logits for a prompt well past the window, as a reference
    /// engine's dump lays them out, so the two can be read side by side.
    #[test]
    #[ignore]
    fn dump_the_synthetic_model_for_a_reference() {
        let path = std::path::PathBuf::from(
            std::env::var("ORANGU_FLINT_SYNTHETIC").expect("set ORANGU_FLINT_SYNTHETIC"),
        );
        write_synthetic(&path);
        let loaded = LoadedModel::open(&path).expect("open");
        let gguf = crate::gguf::GgufFile::open(&path).expect("open gguf");
        let tokenizer = crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("tokenizer");
        let model =
            FlintModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("model");
        let text = "the quick brown fox jumps over a lazy dog";
        let tokens = tokenizer.encode(text, tokenizer.wants_bos());
        println!("DUMP tokens {} {tokens:?}", tokens.len());
        let n = tokens.len();
        let w = EMBD as usize;
        let mut cache = model.new_kv_cache(n);
        let mut hidden = model
            .run_layers_observed(
                &mut Seqs::One {
                    cache: &mut cache,
                    start_pos: 0,
                },
                &tokens,
                &mut |il, x| {
                    let last = &x[(n - 1) * w..];
                    println!(
                        "DUMP l_out-{il} last: {:?} .. {:?}",
                        &last[..3],
                        &last[w - 3..]
                    );
                },
            )
            .expect("forward");
        let logits = model.project(&mut hidden[(n - 1) * w..], 1);
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("DUMP logits[0..4] {:?}", &logits[..4]);
        println!("DUMP top5 {:?}", &top[..5]);
    }

    #[test]
    fn the_synthetic_model_reads_its_layer_patterns() {
        let model = synthetic_model();
        let sliding: Vec<bool> = model.layers.iter().map(|l| l.sliding).collect();
        assert_eq!(sliding, SLIDING);
        let rotates: Vec<bool> = model.layers.iter().map(|l| l.rotates).collect();
        assert_eq!(rotates, SLIDING);
        let dense: Vec<bool> = model.layers.iter().map(|l| l.ffn.is_dense()).collect();
        assert_eq!(dense, [true, false, false, false]);
        assert_eq!(model.config.rope_dim, HEAD_DIM as usize);
        assert_eq!(model.n_swa, WINDOW as usize);
    }

    #[test]
    fn a_decode_batch_matches_each_rows_solo_step() {
        let model = synthetic_model();
        super::super::batch_checks::decode_batch_matches_each_rows_solo_step(&model, TOLERANCE);
    }

    #[test]
    fn a_batched_verify_matches_its_own_pass() {
        let model = synthetic_model();
        super::super::batch_checks::decode_batch_verifies_a_draft_as_its_own_pass_would(
            &model, TOLERANCE,
        );
    }

    /// A prompt split across two passes gives the same logits as one pass:
    /// the second pass's sliding layers reach back into keys the first one
    /// cached.
    #[test]
    fn a_chunked_prefill_matches_a_single_pass() {
        let model = synthetic_model();
        let prompt: Vec<u32> = (0..31u32).map(|i| 100 + (i * 53) % 2000).collect();
        let mut whole = model.new_kv_cache(64);
        let a = model.forward(&mut whole, &prompt, 0, 0).unwrap();
        let mut split = model.new_kv_cache(64);
        model.forward(&mut split, &prompt[..17], 0, 0).unwrap();
        let b = model.forward(&mut split, &prompt[17..], 17, 0).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "chunked prefill differs by {worst}");
    }

    /// Token-by-token decode lands where one prefill pass does, through the
    /// sliding layers' window as it moves past the first positions.
    #[test]
    fn a_token_by_token_decode_matches_a_single_pass() {
        let model = synthetic_model();
        let prompt: Vec<u32> = (0..19u32).map(|i| 100 + (i * 41) % 2000).collect();
        let mut whole = model.new_kv_cache(32);
        let a = model.forward(&mut whole, &prompt, 0, 0).unwrap();
        let mut stepped = model.new_kv_cache(32);
        let mut b = model.forward(&mut stepped, &prompt[..3], 0, 0).unwrap();
        for (i, &tok) in prompt[3..].iter().enumerate() {
            b = model.forward(&mut stepped, &[tok], 3 + i, 0).unwrap();
        }
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "decode differs from prefill by {worst}");
    }

    /// Tokens older than the window reach the last position only through
    /// the full-attention layers: changing one moves the logits, but
    /// through a model whose every layer slides it would not.
    #[test]
    fn the_full_layers_see_past_the_window() {
        let model = synthetic_model();
        let prompt: Vec<u32> = (0..20u32).map(|i| 100 + (i * 37) % 2000).collect();
        let mut changed = prompt.clone();
        changed[0] = 1999;
        let run = |p: &[u32]| {
            let mut cache = model.new_kv_cache(32);
            model.forward(&mut cache, p, 0, 0).unwrap()
        };
        let (a, b) = (run(&prompt), run(&changed));
        let moved = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 1e-4, "a token past the window changed nothing");
    }
}

#[cfg(test)]
mod real_model_tests {
    use super::*;

    /// End-to-end against a real `unsloth/flint-v1.1-GGUF` file, on the
    /// predicted token of a chat turn.
    ///
    /// Run with `ORANGU_TEST_FLINT_MODEL=/path/to/flint-v1.1-UD-Q4_K_XL.gguf
    /// cargo test --profile release-with-debug --bin orangu-server
    /// flint::real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn flint_answers_paris_to_capital_of_france() {
        let path = std::env::var("ORANGU_TEST_FLINT_MODEL").expect("set ORANGU_TEST_FLINT_MODEL");
        let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
        let tokenizer =
            crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("build tokenizer");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        assert_eq!(loaded.config.architecture, "flint");
        let model =
            FlintModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        // Reasoning closed, as the template writes a turn without it: open,
        // the first token is `<think>`, which checks nothing.
        let prompt = "<|user|>What is the capital of France? Answer in one word.<|assistant|><think></think>";
        let tokens = tokenizer.encode(prompt, tokenizer.wants_bos());
        let mut cache = model.new_kv_cache(tokens.len() + 1);
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");
        let (top_id, _) = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap();
        let text = tokenizer.decode(&[top_id as u32]);
        assert!(text.starts_with("Paris"), "top prediction was {text:?}");
    }

    /// How far orangu's distributions sit from a llama.cpp reference
    /// (`ORANGU_TEST_FLINT_REF`, the `orangu-bench --kl` JSON), and how a
    /// relative nudge of one layer's attention output grows through the
    /// layers, on the host backend over the reference's first tokens.
    #[test]
    #[ignore]
    fn sensitivity_probe() {
        let path = std::env::var("ORANGU_TEST_FLINT_MODEL").expect("set ORANGU_TEST_FLINT_MODEL");
        let reference: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                std::env::var("ORANGU_TEST_FLINT_REF").expect("set ORANGU_TEST_FLINT_REF"),
            )
            .expect("read reference"),
        )
        .expect("parse reference");
        let n: usize = std::env::var("ORANGU_TEST_FLINT_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        let tokens: Vec<u32> = reference["tokens"].as_array().unwrap()[..n]
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect();
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            FlintModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        let n_embd = model.config.n_embd;
        let n_vocab = model.config.n_vocab;
        let run = |by: Option<(usize, f32)>| {
            *NUDGE.lock().unwrap() = by;
            let mut cache = model.new_kv_cache(n + 1);
            let mut layers: Vec<Vec<f32>> = Vec::new();
            let mut h = model
                .run_layers_observed(
                    &mut Seqs::One {
                        cache: &mut cache,
                        start_pos: 0,
                    },
                    &tokens,
                    &mut |_, x| layers.push(x.to_vec()),
                )
                .expect("forward");
            *NUDGE.lock().unwrap() = None;
            let logits = model.project(&mut h, n);
            let lsm: Vec<Vec<f32>> = logits
                .chunks(n_vocab)
                .map(|row| {
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let lse = max + row.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
                    row.iter().map(|v| v - lse).collect()
                })
                .collect();
            (layers, lsm)
        };
        let kl_ref = |lsm: &[Vec<f32>], t: usize| -> f64 {
            reference["positions"][t]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    let (id, lp) = (e[0].as_u64().unwrap() as usize, e[1].as_f64().unwrap());
                    lp.exp() * (lp - f64::from(lsm[t][id]))
                })
                .sum()
        };
        let kl_pair = |a: &[f32], b: &[f32]| -> f64 {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x).exp() * f64::from(x - y))
                .sum()
        };
        let rel = |a: &[f32], b: &[f32]| -> f64 {
            let d: f64 = a
                .iter()
                .zip(b)
                .map(|(&x, &y)| f64::from(x - y).powi(2))
                .sum();
            let s: f64 = a.iter().map(|&x| f64::from(x).powi(2)).sum();
            (d / s).sqrt()
        };
        let (base_layers, base) = run(None);
        let kls: Vec<f64> = (0..n).map(|t| kl_ref(&base, t)).collect();
        eprintln!(
            "KL vs reference, first 8: {:?}",
            kls[..8]
                .iter()
                .map(|k| format!("{k:.4}"))
                .collect::<Vec<_>>()
        );
        eprintln!(
            "KL vs reference, mean over {n}: {:.4}",
            kls.iter().sum::<f64>() / n as f64
        );
        let by = std::env::var("ORANGU_TEST_FLINT_NUDGE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1e-6f32);
        let (nudged_layers, nudged) = run(Some((0, by)));
        for (il, (a, b)) in base_layers.iter().zip(&nudged_layers).enumerate() {
            // Per-token worst, then the whole layer.
            let worst = (0..n)
                .map(|t| {
                    rel(
                        &a[t * n_embd..(t + 1) * n_embd],
                        &b[t * n_embd..(t + 1) * n_embd],
                    )
                })
                .fold(0.0, f64::max);
            eprintln!(
                "layer {il:2}: rel {:.3e}  worst token {:.3e}",
                rel(a, b),
                worst
            );
        }
        let pair: Vec<f64> = (0..n).map(|t| kl_pair(&base[t], &nudged[t])).collect();
        eprintln!(
            "KL nudged vs base: mean {:.4e}, max {:.4e}",
            pair.iter().sum::<f64>() / n as f64,
            pair.iter().copied().fold(0.0, f64::max)
        );
    }

    /// The one-token steps on the card against the host: a decode batch
    /// (host attention) against each row's solo step (the card's), and a
    /// host pass after three steps the card alone wrote, against the same
    /// tokens run on the host from the start. Run with
    /// `ORANGU_TEST_FLINT_MODEL` and `ORANGU_TEST_DEVICE` naming the card.
    #[test]
    #[ignore]
    fn the_cards_steps_match_the_host() {
        let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        let path = std::env::var("ORANGU_TEST_FLINT_MODEL").expect("set ORANGU_TEST_FLINT_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model = FlintModel::load_with_backend(&loaded, Arc::new(vulkan)).expect("build model");
        super::super::batch_checks::decode_batch_matches_each_rows_solo_step(&model, 4e-2);

        let prompt: Vec<u32> = vec![2356, 422, 260, 9554, 8459, 311, 1571, 4986];
        let steps = [2881u32, 220, 26];
        let draft = [17760u32, 6993];
        let tail = [311u32, 1571, 4986, 2881, 220];
        let n = prompt.len();
        let mut stepped = model.new_kv_cache(64);
        model.forward(&mut stepped, &prompt, 0, 0).expect("prefill");
        for (i, &tok) in steps.iter().enumerate() {
            model.forward(&mut stepped, &[tok], n + i, 0).expect("step");
        }
        assert!(
            stepped.layers.iter().any(|l| l.has_device_only_rows()),
            "the steps ran on the card"
        );
        // A draft verified behind the card's rows, its last token rejected
        // and run again on the card, then a longer pass behind them all.
        let at = n + steps.len();
        let mut got = model
            .forward_all_logits(&mut stepped, &draft, at, 0)
            .expect("draft behind the card's rows");
        stepped
            .truncate(at + 1)
            .expect("roll back the draft's tail");
        let again = model
            .forward_all_logits(&mut stepped, &draft[1..], at + 1, 0)
            .expect("the rejected token again");
        got.extend(
            model
                .forward_all_logits(&mut stepped, &tail, at + draft.len(), 0)
                .expect("host pass after the card's rows"),
        );
        let mut host = model.new_kv_cache(64);
        let all: Vec<u32> = prompt
            .iter()
            .chain(&steps)
            .chain(&draft)
            .chain(&tail)
            .copied()
            .collect();
        let want = model
            .forward_all_logits(&mut host, &all, 0, 0)
            .expect("host pass");
        let rel_rms = |row: &[f32], w: &[f32]| {
            let d: f64 = row
                .iter()
                .zip(w)
                .map(|(&a, &b)| f64::from(a - b).powi(2))
                .sum();
            let s: f64 = w.iter().map(|&b| f64::from(b).powi(2)).sum();
            (d / s).sqrt()
        };
        let replay = rel_rms(&again[0], &got[1]);
        eprintln!("rejected token run again: relative rms {replay:.3e}");
        assert!(
            replay < 4e-2,
            "rejected token run again: relative rms {replay}"
        );
        // The card's rows differ from the host's by its rounding, which the
        // late layers amplify further down the sequence; a row fetched from
        // the wrong place is off by its own size.
        for (j, row) in got.iter().enumerate() {
            let w = &want[at + j];
            let rel = rel_rms(row, w);
            eprintln!("token {j} after the steps: relative rms {rel:.3e}");
            let bound = if j < draft.len() { 4e-2 } else { 0.2 };
            assert!(rel < bound, "token {j} after the steps: relative rms {rel}");
        }
    }
}
