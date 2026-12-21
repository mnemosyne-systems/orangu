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

//! The `mistral3` forward pass (Mistral 3 / Ministral-3, e.g.
//! `unsloth/Ministral-3-3B-Instruct-2512-GGUF`), confirmed against upstream
//! `llama.cpp/src/models/mistral3.cpp`.
//!
//! Node for node the block shape *is* `arch::llama`'s — RMSNorm, GQA with
//! RoPE, a separate-gate SwiGLU FFN (`LLM_FFN_SILU` + `LLM_FFN_PAR`), an
//! optionally-tied output projection. What earns it its own module is four
//! hyperparameters that `arch::llama` has no reason to carry, each of which
//! is wrong-by-default rather than absent:
//!
//! 1. **A head width that isn't `n_embd / n_head`.** Ministral-3-3B has
//!    `n_embd = 3072` and `n_head = 32` — implying 96 — but declares
//!    `attention.key_length = 128`, and its `attn_q.weight` really is
//!    `[3072, 4096]`. Deriving the head width instead of reading it slices
//!    every head at the wrong offset. See [`ModelConfig::head_dim`].
//! 2. **YaRN RoPE scaling.** `rope.scaling.type = "yarn"` turns on ggml's
//!    interpolation ramp between `beta_fast` and `beta_slow` plus a
//!    magnitude correction — see `tensor::RopeParams`.
//! 3. **NORM RoPE pairing.** `mistral3` sits in upstream's
//!    `LLAMA_ROPE_TYPE_NORM` arm (consecutive pairs), not the NEOX one.
//! 4. **An attention temperature scale.** `attention.temperature_scale`
//!    damps Q as the position runs past the trained context.
//!
//! Multimodal input is out of scope, per this project's existing deferred-
//! multimodal decision: the checkpoint ships a separate `mmproj-*.gguf`
//! vision encoder this engine does not load, and the text graph above is
//! complete without it.

use anyhow::{Context, Result};
use std::sync::Arc;

use super::ModelForward;
use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::kv_cache::KvCache;
use crate::engine::loader::{LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::tensor;

/// **The chained decode path.**
///
/// A Mistral layer is structurally identical to a Llama one — no per-head Q/K
/// norms, no post-norm on either residual, SwiGLU, no projection biases — so
/// [`MistralModel::record_decode_forward`] is `arch::llama`'s chain with this
/// module's own hyperparameters substituted in.
///
/// Two of those hyperparameters are not shape, and both had to be dealt with
/// before the chain could be handed a `mistral3` checkpoint at all:
///
/// 1. **YaRN.** This module builds `RopeParams` with a `freq_scale`, an
///    `attn_factor` and an `ext_factor` ramp whenever the GGUF says
///    `rope.scaling.type = "yarn"`, which Ministral-3-3B does. The fused
///    chain's RoPE carries those terms (`vulkan::RopeYarn`).
/// 2. **The attention temperature scale.** One factor on a token's whole
///    query, so it is the same factor on its scores: the device paths take it
///    in their score scale ([`MistralModel::score_scale`]), for passes whose
///    tokens all have the same one. It changes every `n_ctx_orig` positions,
///    and a prompt chunk is split there.
struct MistralLayer {
    attn_norm: Vec<f32>,
    wq: QuantMatrix,
    wk: QuantMatrix,
    wv: QuantMatrix,
    wo: QuantMatrix,
    ffn_norm: Vec<f32>,
    w_gate: QuantMatrix,
    w_up: QuantMatrix,
    w_down: QuantMatrix,
}

pub struct MistralModel {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    layers: Vec<MistralLayer>,
    rope: tensor::RopeParams,
    /// `<arch>.attention.temperature_scale`, `None` when the file doesn't
    /// set it. See [`MistralModel::attn_temperature`].
    attn_temp_scale: Option<f32>,
}

impl MistralModel {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let config = loaded.config.clone();
        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        // Ministral-3 ties its output projection to the input embedding;
        // upstream's own `TENSOR_NOT_REQUIRED` + `TENSOR_DUPLICATED` fallback.
        let output_weight = if loaded.has_tensor("output.weight") {
            loaded
                .matrix("output.weight")
                .context("loading output.weight")?
        } else {
            tok_embeddings.clone()
        };

        let mut layers = Vec::with_capacity(config.n_layer);
        for i in 0..config.n_layer {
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
            layers.push(MistralLayer {
                attn_norm: get("attn_norm.weight")?,
                wq: get_matrix("attn_q.weight")?,
                wk: get_matrix("attn_k.weight")?,
                wv: get_matrix("attn_v.weight")?,
                wo: get_matrix("attn_output.weight")?,
                ffn_norm: get("ffn_norm.weight")?,
                w_gate: get_matrix("ffn_gate.weight")?,
                w_up: get_matrix("ffn_up.weight")?,
                w_down: get_matrix("ffn_down.weight")?,
            });
        }

        let n_ctx_orig = super::position::original_context_length(loaded);
        // `mistral3` is in upstream's `LLAMA_ROPE_TYPE_NORM` arm.
        let rope = super::position::yarn_rope_params(loaded, n_ctx_orig, tensor::RopeLayout::Norm);

        // Upstream refuses to load rather than guess when the floor scale
        // would be zero (`mistral3.cpp`: "invalid n_ctx_orig_yarn for
        // attention temperature scaling"), since it divides by it.
        let attn_temp_scale = loaded
            .metadata_f32("attention.temperature_scale")
            .filter(|s| *s != 0.0);
        anyhow::ensure!(
            attn_temp_scale.is_none() || n_ctx_orig != 0,
            "attention.temperature_scale is set but the original context length is zero"
        );

        let model = Self {
            config,
            backend,
            tok_embeddings,
            output_norm,
            output_weight,
            layers,
            rope,
            attn_temp_scale,
        };
        model.validate_shapes()?;
        Ok(model)
    }

    /// Llama-4-style temperature tuning applied to Q after RoPE —
    /// [`super::position::log_position_temperature`] with
    /// `floor_scale = n_ctx_orig` (16384 for Ministral-3).
    ///
    /// Exactly `1.0` — a no-op — for every position below the floor, which
    /// is why a short-prompt test cannot tell whether it is implemented at
    /// all.
    fn attn_temperature(&self, pos: usize) -> f32 {
        match self.attn_temp_scale {
            Some(scale) => {
                super::position::log_position_temperature(pos, self.rope.n_ctx_orig, scale)
            }
            None => 1.0,
        }
    }

    /// What the scores of the token at `pos` are multiplied by before the
    /// softmax, its temperature included.
    fn score_scale(&self, pos: usize) -> f32 {
        self.attn_temperature(pos) / (self.head_dim() as f32).sqrt()
    }

    /// How many positions from `pos` on have its temperature.
    fn positions_alike(&self, pos: usize) -> usize {
        match self.attn_temp_scale {
            Some(_) => self.rope.n_ctx_orig - pos % self.rope.n_ctx_orig,
            None => usize::MAX,
        }
    }

    fn head_dim(&self) -> usize {
        self.config.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.config.n_head_kv * self.head_dim()
    }

    /// Rejects a checkpoint whose projections don't match the declared head
    /// width at load time. `head_dim` is read rather than derived here
    /// precisely because the two disagree for this architecture, so a
    /// mismatch would otherwise slice heads at the wrong offsets and
    /// produce confidently wrong tokens instead of an error.
    fn validate_shapes(&self) -> Result<()> {
        let q_dim = self.config.n_head * self.head_dim();
        let kv_dim = self.kv_dim();
        for (i, layer) in self.layers.iter().enumerate() {
            anyhow::ensure!(
                layer.wq.out_dim == q_dim,
                "blk.{i}.attn_q.weight produces {} values, expected n_head * head_dim = {q_dim}",
                layer.wq.out_dim,
            );
            anyhow::ensure!(
                layer.wk.out_dim == kv_dim && layer.wv.out_dim == kv_dim,
                "blk.{i}.attn_k/attn_v produce {}/{}, expected n_head_kv * head_dim = {kv_dim}",
                layer.wk.out_dim,
                layer.wv.out_dim,
            );
            anyhow::ensure!(
                layer.wo.in_dim == q_dim,
                "blk.{i}.attn_output.weight takes {} inputs, expected {q_dim}",
                layer.wo.in_dim,
            );
        }
        Ok(())
    }

    /// One decode step as a single GPU submission, or `None` when this model or
    /// this step is not one the fused chain can describe — see this module's
    /// [`MistralLayer`] note for which hyperparameters that turns on.
    ///
    /// The hidden state never returns to the host: each layer's output buffer
    /// is the next layer's input, so depth costs submissions nothing.
    /// The whole decode step recorded into one encoder, **not submitted** —
    /// the caller decides what else joins the submission.
    ///
    /// Split out from [`Self::record_decode_forward`] so
    /// [`Self::forward_maybe_sampling`] can append the GPU argmax to this same
    /// encoder. Reading the `[n_vocab]` logits back to sample on the CPU is a
    /// second round trip and, for a 128k-vocab model, half a megabyte of
    /// transfer per token.
    ///
    /// Returns the encoder plus the logits buffer and its **byte** offset.
    fn record_decode_chain(
        &self,
        vulkan: &crate::engine::backend::VulkanBackend,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Option<(wgpu::CommandEncoder, wgpu::Buffer, u64)> {
        if tokens.len() != 1 {
            return None;
        }
        let tok = tokens[0] as usize;
        if tok >= self.config.n_vocab {
            return None;
        }
        let x0 = self.tok_embeddings.row(tok).to_vec();
        self.record_decode_run(
            vulkan,
            cache,
            0..self.layers.len(),
            &x0,
            start_pos,
            slot_id,
            true,
        )
    }

    /// One *run* of the decode chain — see `LlamaModel::record_decode_run`,
    /// which this mirrors: layers `layers`, starting from the host vector
    /// `x_in`, recorded into one encoder on one device. `with_tail` appends
    /// `output_norm` and the vocab projection.
    #[allow(clippy::too_many_arguments)]
    fn record_decode_run(
        &self,
        vulkan: &crate::engine::backend::VulkanBackend,
        cache: &mut KvCache,
        layers: std::ops::Range<usize>,
        x_in: &[f32],
        start_pos: usize,
        slot_id: usize,
        with_tail: bool,
    ) -> Option<(wgpu::CommandEncoder, wgpu::Buffer, u64)> {
        use crate::engine::backend::vulkan::{
            FfnActivation, FusedAttnProjection, FusedLayerInput, GpuInput, PassCursor, RopeYarn,
        };

        if crate::engine::arch::llama::no_fused_qkv()
            || crate::engine::arch::llama::no_fused_post_attention()
        {
            return None;
        }
        if !vulkan.prefill_attention_enabled() {
            return None;
        }
        let cfg = &self.config;
        let n_embd = cfg.n_embd;
        let head_dim = self.head_dim();

        let mut encoder = vulkan.new_encoder("orangu-server mistral decode");
        // Per-dispatch stamps (`ORANGU_GPU_TIMESTAMPS=ops`) — inert otherwise.
        vulkan.begin_op_step(&mut encoder);
        // Per-stage GPU timing for this step, when `ORANGU_GPU_TIMESTAMPS=1`
        // and the adapter has the query; inert otherwise. See
        // `VulkanBackend::begin_step_timestamps` for why the slot arithmetic
        // lives there rather than here.
        let n_layer = self.layers.len();
        let ts = vulkan.begin_step_timestamps(&mut encoder, n_layer);
        // Each layer's output buffer, kept alive until the submission that
        // reads them is recorded: a layer's `GpuInput` borrows the previous
        // layer's buffer, so they cannot be dropped inside the loop.
        let mut bufs: Vec<(wgpu::Buffer, u64)> = Vec::with_capacity(self.layers.len());
        // Submitted in chunks and recorded as one pass per chunk — see
        // `super::decode_chunk_ends` and `LlamaModel::record_decode_run`.
        let chunk_ends = super::decode_chunk_ends(layers.len());
        let mut cursor = PassCursor::new(&mut encoder);
        for il in layers.clone() {
            let layer = &self.layers[il];
            let x_input = match bufs.last() {
                Some((buf, offset)) => GpuInput::Gpu(buf, (*offset / 4) as usize),
                None => GpuInput::Cpu(x_in),
            };
            let ffn_gate_up = super::ffn_gate_up_pair(&layer.w_gate, &layer.w_up);
            let out = vulkan.record_fused_layer(
                &mut cursor,
                FusedLayerInput {
                    stop_at_ffn_norm: false,
                    x: x_input,
                    // `mistral3` sits in upstream's NORM arm.
                    pairing: self.rope.layout,
                    yarn: RopeYarn::from_params(&self.rope),
                    // SwiGLU, no per-head Q/K norms, no post-norm on either
                    // residual, and — the convention that is invisible from
                    // every shape — no V normalization.
                    activation: FfnActivation::Swiglu,
                    normalize_v: false,
                    attn_norm: &layer.attn_norm,
                    wq: &layer.wq,
                    q_bias: None,
                    q_norm: None,
                    kv: Some(FusedAttnProjection {
                        wk: &layer.wk,
                        wv: Some(&layer.wv),
                        k_bias: None,
                        v_bias: None,
                        k_norm: None,
                    }),
                    n_head: cfg.n_head,
                    n_head_kv: cfg.n_head_kv,
                    // Read, not derived — the two disagree for this
                    // architecture. See [`MistralModel::validate_shapes`].
                    head_dim,
                    rope_dim: cfg.rope_dim,
                    rope_freq_base: cfg.rope_freq_base,
                    freq_factors: None,
                    eps: cfg.rms_eps,
                    pos: start_pos,
                    // Causal to this position, no sliding window.
                    window_start: 0,
                    window: None,
                    scale: self.score_scale(start_pos),
                    cache: &mut cache.layers[il],
                    wo: &layer.wo,
                    attn_post_norm: None,
                    ffn_norm: &layer.ffn_norm,
                    ffn_gate: Some(&layer.w_gate),
                    ffn_up: Some(&layer.w_up),
                    ffn_gate_up: ffn_gate_up.as_ref(),
                    ffn_down: Some(&layer.w_down),
                    ffn_post_norm: None,
                    ple: None,
                    layer_output_scale: None,
                    attn_gate: None,
                    post_norm_eps: None,
                    batch_slot: slot_id,
                    attn_ts: ts.attn_slot(il, n_layer),
                },
            );
            ts.after_layer(cursor.encoder(), il);
            if il + 1 < layers.end && chunk_ends.contains(&(il - layers.start + 1)) {
                drop(cursor);
                let finished = std::mem::replace(
                    &mut encoder,
                    vulkan.new_encoder("orangu-server mistral decode chunk"),
                );
                vulkan.submit_intermediate(finished);
                cursor = PassCursor::new(&mut encoder);
            }
            bufs.push(out);
        }
        drop(cursor);

        let (last_buf, last_offset) = bufs.last()?;
        if !with_tail {
            let (buf, offset) = (last_buf.clone(), *last_offset);
            ts.finish(vulkan, &mut encoder, n_layer);
            return Some((encoder, buf, offset));
        }
        let normed = vulkan.record_output_norm(
            &mut encoder,
            GpuInput::Gpu(last_buf, (*last_offset / 4) as usize),
            &self.output_norm,
            cfg.rms_eps,
            n_embd,
        );
        // `slot_id + 1`, not `slot_id`: op resources are keyed by
        // `(weight, batch_slot)`, and the vocab projection must not share a
        // slot with the layer chain that runs into it.
        let (logits_buf, logits_offset) = vulkan.record_full_matmul(
            &mut encoder,
            GpuInput::Gpu(&normed, 0),
            &self.output_weight,
            slot_id + 1,
        );
        ts.finish(vulkan, &mut encoder, n_layer);
        Some((encoder, logits_buf, logits_offset))
    }

    /// A decode step as one GPU submission, returning the full `[n_vocab]`
    /// logits — the path taken when the caller is not greedy-sampling. See
    /// [`Self::forward_maybe_sampling`] for the one that is.
    fn record_decode_forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Option<Vec<f32>> {
        let Some(vulkan) = self.backend.as_wgpu() else {
            // No single device holds the whole model: either there is no GPU
            // at all, or the model is split.
            return self.record_split_decode(cache, tokens, start_pos, slot_id);
        };
        // A decode step after a prompt whose last chunk parked its rows
        // fills them first.
        vulkan.fill_deferred_kv_rows(cache);
        let (mut encoder, _, _) =
            self.record_decode_chain(vulkan, cache, tokens, start_pos, slot_id)?;
        vulkan.finish_op_step(&mut encoder);
        let logits = vulkan.submit_and_readback_for(encoder, &self.output_weight, slot_id + 1);
        if vulkan.gpu_timestamps() {
            vulkan.report_timestamps(start_pos, self.layers.len());
        }
        vulkan.report_op_step(start_pos);
        Some(logits)
    }

    /// The fused per-layer decode chain on a split model — see
    /// `LlamaModel::record_split_decode`, which this mirrors: one encoder
    /// per run of consecutive layers sharing a device, with the hidden
    /// state crossing to host memory in between.
    fn record_split_decode(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Option<Vec<f32>> {
        if tokens.len() != 1 {
            return None;
        }
        let tok = tokens[0] as usize;
        if tok >= self.config.n_vocab {
            return None;
        }
        let runs = super::decode_device_runs(
            self.backend.as_ref(),
            self.layers.iter().map(|layer| layer.wo.device()),
        )?;
        if runs.len() < 2 {
            return None;
        }
        let tail_device = self.output_weight.device();

        let mut x = self.tok_embeddings.row(tok).to_vec();
        for (index, (device, layers)) in runs.iter().enumerate() {
            let vulkan = self.backend.as_wgpu_on(*device)?;
            let with_tail = index + 1 == runs.len() && *device == tail_device;
            let (encoder, buf, offset) = self.record_decode_run(
                vulkan,
                cache,
                layers.clone(),
                &x,
                start_pos,
                slot_id,
                with_tail,
            )?;
            if with_tail {
                return Some(vulkan.submit_and_readback_for(
                    encoder,
                    &self.output_weight,
                    slot_id + 1,
                ));
            }
            x = vulkan.submit_and_read_at(encoder, &buf, offset, self.config.n_embd);
        }

        // The last layers were not on the vocab projection's device, so the
        // tail is a run of its own.
        let vulkan = self.backend.as_wgpu_on(tail_device)?;
        let mut encoder = vulkan.new_encoder("orangu-server mistral decode tail");
        let normed = vulkan.record_output_norm(
            &mut encoder,
            crate::engine::backend::vulkan::GpuInput::Cpu(&x),
            &self.output_norm,
            self.config.rms_eps,
            self.config.n_embd,
        );
        vulkan.record_full_matmul(
            &mut encoder,
            crate::engine::backend::vulkan::GpuInput::Gpu(&normed, 0),
            &self.output_weight,
            slot_id + 1,
        );
        Some(vulkan.submit_and_readback_for(encoder, &self.output_weight, slot_id + 1))
    }

    /// Whether a prefill chunk runs on the device-resident stream
    /// (`super::run_layers_resident`): every layer's chains on one card and
    /// no diagnostic wanting the host's copy. `ORANGU_LLAMA_RESIDENT_PREFILL=0`
    /// is the control arm, shared with the `llama` family.
    fn resident_prefill_serves(&self, n_tokens: usize) -> bool {
        n_tokens > 1
            && !crate::engine::arch::llama::no_fused_qkv()
            && !crate::engine::arch::llama::no_fused_post_attention()
            && !crate::engine::arch::llama::resident_prefill_off()
            && crate::engine::dump_ffn_dir().is_none()
            && crate::npu_ffn::service().is_none()
            && self
                .backend
                .as_wgpu()
                .is_some_and(|v| v.prefill_fused_attention_enabled())
            && self.layers.iter().all(|l| l.wo.device() == 0)
    }

    /// The token embedding rows, a token per task.
    fn token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let n_embd = self.config.n_embd;
        let n_vocab = self.config.n_vocab;
        if let Some(&tok) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
            anyhow::bail!("token id {tok} is out of vocab range");
        }
        let mut x = vec![0f32; tokens.len() * n_embd];
        x.par_chunks_mut(n_embd)
            .zip(tokens.par_iter())
            .for_each(|(dst, &tok)| dst.copy_from_slice(&self.tok_embeddings.row(tok as usize)));
        Ok(x)
    }

    /// Layer `il` as the device-resident stream runs it, a prompt chunk's
    /// or a batched decode step's, for tokens with the temperature of `pos`.
    fn resident_layer(&self, il: usize, pos: usize) -> super::ResidentLayer<'_> {
        let cfg = &self.config;
        let layer = &self.layers[il];
        let yarn = crate::engine::backend::vulkan::RopeYarn::from_params(&self.rope);
        super::ResidentLayer {
            attn_norm: &layer.attn_norm,
            wq: &layer.wq,
            wk: &layer.wk,
            wv: &layer.wv,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            q_norm: None,
            k_norm: None,
            pairing: self.rope.layout,
            yarn,
            rope_dim: cfg.rope_dim,
            rope_freq_base: cfg.rope_freq_base,
            freq_factors: None,
            n_swa: 0,
            scale: self.score_scale(pos),
            wo: &layer.wo,
            ffn_norm: &layer.ffn_norm,
            ffn_gate: &layer.w_gate,
            ffn_up: &layer.w_up,
            ffn_down: &layer.w_down,
            activation: crate::engine::backend::vulkan::FfnActivation::Swiglu,
            attn_gate: None,
            attn_post_norm: None,
            ffn_post_norm: None,
            post_norm_eps: None,
        }
    }

    /// The device-resident prefill stream — see [`super::run_layers_resident`].
    fn run_layers_resident(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        want_x: bool,
    ) -> Result<Option<Vec<f32>>> {
        let cfg = &self.config;
        if !self.resident_prefill_serves(tokens.len()) {
            return Ok(None);
        }
        let Some(vulkan) = self.backend.as_wgpu() else {
            return Ok(None);
        };
        vulkan.fill_deferred_kv_rows(cache);
        let mut out = Vec::new();
        let mut done = 0;
        while done < tokens.len() {
            let pos = start_pos + done;
            let run = self.positions_alike(pos).min(tokens.len() - done);
            let part = &tokens[done..done + run];
            let x = self.token_embeddings(part)?;
            let Some(x) = super::run_layers_resident(
                vulkan,
                cache,
                part,
                &x,
                pos,
                want_x,
                cfg.n_head,
                cfg.n_head_kv,
                self.head_dim(),
                cfg.rms_eps,
                0..self.layers.len(),
                |il| self.resident_layer(il, pos),
            )?
            else {
                anyhow::ensure!(done == 0, "the device gave up inside a prompt chunk");
                return Ok(None);
            };
            out.extend(x);
            done += run;
        }
        Ok(Some(out))
    }

    /// One decode step for several sequences on the device-resident stream,
    /// the weights read once for all of them, as `arch::llama`'s. `widths`
    /// as `super::run_layers_resident_batch` takes them (empty: one token a
    /// row), `tokens` every row's tokens in order and `samples` one per
    /// token; with `samples` the head and each row's sampler run on the
    /// device after the layers, otherwise the residual comes home for the
    /// head. The outcomes are one per token.
    fn decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        widths: &[usize],
        tokens: &[u32],
        samples: Option<&[Option<super::GreedySampleParams<'_>>]>,
    ) -> Result<Option<Vec<super::ForwardOutcome>>> {
        if rows.len() < 2 || !self.resident_prefill_serves(tokens.len()) {
            return Ok(None);
        }
        let Some(vulkan) = self.backend.as_wgpu() else {
            return Ok(None);
        };
        let n_rows = tokens.len();
        anyhow::ensure!(
            n_rows
                == if widths.is_empty() {
                    rows.len()
                } else {
                    widths.iter().sum()
                },
            "one token per row of the pass"
        );
        // The rows share one score scale, so they are decoded apart when
        // their positions differ in temperature.
        let pos = rows[0].pos;
        let alike = |row: usize, width: usize| {
            let first = rows[row].pos;
            self.attn_temperature(first) == self.attn_temperature(pos)
                && width <= self.positions_alike(first)
        };
        if !(0..rows.len()).all(|i| alike(i, widths.get(i).copied().unwrap_or(1))) {
            return Ok(None);
        }
        let cfg = &self.config;
        let x = self.token_embeddings(tokens)?;
        let slots = super::batch_sample_slots(rows, widths);
        let Some(h_dev) = super::run_layers_resident_batch(
            vulkan,
            rows,
            widths,
            &x,
            cfg.n_head,
            cfg.n_head_kv,
            self.head_dim(),
            cfg.rms_eps,
            0,
            0..self.layers.len(),
            |il| self.resident_layer(il, pos),
        )?
        else {
            return Ok(None);
        };
        if let Some(samples) = samples.filter(|_| vulkan.gpu_sample())
            && let Some(outcomes) = vulkan.decode_batch_tail(
                crate::engine::backend::vulkan::AttnOutSrc::Gpu(&h_dev, 0, n_rows),
                n_rows,
                &self.output_norm,
                cfg.rms_eps,
                &self.output_weight,
                None,
                samples,
                &slots,
            )
        {
            vulkan.finish_op_span(pos);
            return Ok(Some(outcomes));
        }
        let h = vulkan.readback_rows(&h_dev, n_rows * cfg.n_embd);
        vulkan.finish_op_span(pos);
        Ok(Some(
            self.head_rows(h, n_rows)?
                .into_iter()
                .map(super::ForwardOutcome::Logits)
                .collect(),
        ))
    }

    /// Every row of the last layer's residual stream through the final norm
    /// and one output projection: a `[n_vocab]` logits row per input row.
    fn head_rows(&self, mut x: Vec<f32>, n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.config;
        anyhow::ensure!(
            x.len() == n_rows * cfg.n_embd,
            "hidden state holds {} values, expected {n_rows} rows of {}",
            x.len(),
            cfg.n_embd
        );
        tensor::rmsnorm_inplace(&mut x, &self.output_norm, n_rows, cfg.n_embd, cfg.rms_eps);
        let flat = self.backend.matmul(&x, n_rows, &self.output_weight);
        anyhow::ensure!(
            flat.len() == n_rows * cfg.n_vocab,
            "output projection produced {} logits, expected {}",
            flat.len(),
            n_rows * cfg.n_vocab
        );
        Ok(flat
            .chunks_exact(cfg.n_vocab)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// Runs every transformer layer and returns the pre-final-norm hidden
    /// state for every token (`[n_tokens, n_embd]`).
    fn run_layers(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        // Rows a resident chunk parked for the chunk after it are brought
        // home before anything here pushes past them.
        if let Some(vulkan) = self.backend.as_wgpu() {
            vulkan.fill_deferred_kv_rows(cache);
        }
        let cfg = &self.config;
        let n_tokens = tokens.len();
        let n_embd = cfg.n_embd;
        let head_dim = self.head_dim();
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let kv_dim = self.kv_dim();
        let q_dim = n_head * head_dim;

        let mut x = vec![0f32; n_tokens * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(tok < cfg.n_vocab, "token id {tok} is out of vocab range");
            x[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
        }

        // Grown once and reused across layers rather than allocated per
        // layer: at prefill widths each of these is megabytes. The norm
        // buffers replace what used to be `x.clone()` — see
        // `tensor::rmsnorm_into`.
        let mut attn_out: Vec<f32> = Vec::new();
        let mut normed: Vec<f32> = Vec::new();
        let mut normed2: Vec<f32> = Vec::new();
        // The projection outputs, on the same principle — see
        // `Backend::matmul_into`. `ffn` is the big one: `n_tokens * n_ff`.
        let mut attn_proj: Vec<f32> = Vec::new();
        let mut ffn_out: Vec<f32> = Vec::new();
        let mut ffn_scratch = super::FfnScratch::default();
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            tensor::rmsnorm_into(
                &mut normed,
                &x,
                &layer.attn_norm,
                n_tokens,
                n_embd,
                cfg.rms_eps,
            );

            // Q/K/V are independent given the same normed input — one batched
            // dispatch rather than three sequential round trips.
            //
            // Deliberately *not* `fused_attention_prefill`, which this shape is
            // otherwise eligible for: measured at −3.4% on Ministral-3-3B,
            // losing all three paired reps.
            let mut qkv = self.backend.matmul_batch(&[
                MatmulOp {
                    x: &normed,
                    n_tokens,
                    w: &layer.wq,
                },
                MatmulOp {
                    x: &normed,
                    n_tokens,
                    w: &layer.wk,
                },
                MatmulOp {
                    x: &normed,
                    n_tokens,
                    w: &layer.wv,
                },
            ]);
            let v = qkv.pop().unwrap();
            let mut k = qkv.pop().unwrap();
            let mut q = qkv.pop().unwrap();

            let layer_cache = &mut cache.layers[layer_idx];
            for t in 0..n_tokens {
                let pos = start_pos + t;
                tensor::rope_apply_params_inplace(
                    &mut q[t * q_dim..(t + 1) * q_dim],
                    n_head,
                    head_dim,
                    pos,
                    None,
                    &self.rope,
                );
                // After RoPE, before attention — exactly where upstream's
                // graph puts `Qcur_attn_temp_scaled`.
                let temp = self.attn_temperature(pos);
                if temp != 1.0 {
                    for value in q[t * q_dim..(t + 1) * q_dim].iter_mut() {
                        *value *= temp;
                    }
                }
                tensor::rope_apply_params_inplace(
                    &mut k[t * kv_dim..(t + 1) * kv_dim],
                    n_head_kv,
                    head_dim,
                    pos,
                    None,
                    &self.rope,
                );
                layer_cache.push(
                    &k[t * kv_dim..(t + 1) * kv_dim],
                    &v[t * kv_dim..(t + 1) * kv_dim],
                );
            }

            // Plain causal attention, on the GPU when the batch is wide
            // enough — `engine::attention` owns that choice for every
            // architecture.
            crate::engine::attention::attention(
                &mut attn_out,
                &q,
                layer_cache,
                &crate::engine::attention::Params {
                    backend: self.backend.as_ref(),
                    // This layer's card — see `attention::Params::device`.
                    device: layer.wo.device(),
                    n_head,
                    n_head_kv,
                    head_dim,
                    scale: 1.0 / (head_dim as f32).sqrt(),
                    causal: true,
                    n_swa: 0,
                    start_pos,
                    n_tokens,
                },
                |t| (0, start_pos + t),
            );

            // One submission for `wo` → residual → FFN norm → gate/up → SwiGLU
            // → `down` → residual, instead of three blocking round trips. Same
            // call and same shape as `arch::llama` — this family has no
            // post-norms and a SwiGLU gate — and the `else` branch below is the
            // sequence the fused chain is cross-checked against.
            let fused = self
                .backend
                // This layer's card — see `Backend::as_wgpu_on`.
                .as_wgpu_on(layer.wo.device())
                .filter(|_| !crate::engine::arch::llama::no_fused_post_attention())
                .and_then(|vulkan| {
                    vulkan.fused_post_attention_prefill(
                        crate::engine::backend::vulkan::AttnOutSrc::Host(&attn_out),
                        &x,
                        n_tokens,
                        &layer.wo,
                        None,
                        &layer.ffn_norm,
                        &layer.w_gate,
                        &layer.w_up,
                        &layer.w_down,
                        None,
                        cfg.rms_eps,
                        crate::engine::backend::vulkan::FfnActivation::Swiglu,
                    )
                });
            if let Some(out) = fused {
                x = out;
            } else {
                self.backend
                    .matmul_into(&mut attn_proj, &attn_out, n_tokens, &layer.wo);
                tensor::add_inplace(&mut x, &attn_proj);

                tensor::rmsnorm_into(
                    &mut normed2,
                    &x,
                    &layer.ffn_norm,
                    n_tokens,
                    n_embd,
                    cfg.rms_eps,
                );
                // This block used to be an open-coded copy of
                // `super::swiglu_ffn` — same batched gate/up, same in-place
                // SiLU, same multiply, same down projection. Calling the
                // shared one deletes the duplicate and picks up the buffer
                // reuse in the same move.
                super::swiglu_ffn_into(
                    self.backend.as_ref(),
                    &mut ffn_out,
                    &mut ffn_scratch,
                    &normed2,
                    n_tokens,
                    &layer.w_gate,
                    &layer.w_up,
                    &layer.w_down,
                );
                tensor::add_inplace(&mut x, &ffn_out);
            }
        }

        Ok(x)
    }
}

impl ModelForward for MistralModel {
    fn reads_rows_only_through_attention(&self) -> bool {
        true
    }

    /// A greedy decode step that never transfers the logits.
    ///
    /// The default implementation returns `[n_vocab]` logits for the caller to
    /// sample on the CPU. That is a second round trip on every token plus, for
    /// this family's larger vocabularies, half a megabyte of transfer — and it
    /// was measured at **+17.7% throughput** on the one architecture that
    /// already avoided it, once the quantized decode kernels stopped dominating
    /// the step. Here the argmax joins the same encoder as the forward, and a
    /// single `u32` comes back.
    ///
    /// Falls through to the logits path whenever the fast path does not apply —
    /// no `wgpu` backend, not greedy, more than one token, or `gpu_sample`
    /// turned off — so behaviour is unchanged wherever it cannot help.
    fn forward_maybe_sampling(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        greedy_sample: Option<super::GreedySampleParams<'_>>,
        slot_id: usize,
    ) -> Result<super::ForwardOutcome> {
        if tokens.len() == 1
            && let Some(params) = &greedy_sample
            && let Some(vulkan) = self.backend.as_wgpu()
            && vulkan.gpu_sample()
            && let Some((mut encoder, logits_buf, logits_offset)) =
                self.record_decode_chain(vulkan, cache, tokens, start_pos, slot_id)
        {
            // Per-slot, so two concurrently-decoding sequences never share
            // the cached sample scratch — same reason the op cache keys on
            // `slot_id + 1` just above.
            let sample_slot = slot_id + 1;
            let sample_input = crate::engine::backend::vulkan::GpuArgmaxSampleInput {
                // `GpuInput::Gpu`'s offset is in elements; the arena aligns
                // every output to at least 4 bytes, so this divides evenly.
                logits: crate::engine::backend::vulkan::GpuInput::Gpu(
                    &logits_buf,
                    (logits_offset / 4) as usize,
                ),
                n_vocab: self.output_weight.out_dim,
                recent_tokens: params.recent_tokens,
                repeat_penalty: params.repeat_penalty,
                // This family has no final-logit softcap.
                logit_softcap: None,
            };
            // Greedy: the winning id. Sampled: the `top_k` candidates.
            let sample_buf = if params.top_k == 0 {
                vulkan.record_argmax_sample(&mut encoder, sample_input, sample_slot)
            } else {
                vulkan.record_topk_sample(&mut encoder, sample_input, params.top_k, sample_slot)
            };
            let mut encoder = encoder;
            vulkan.finish_op_step(&mut encoder);
            let outcome = if params.top_k == 0 {
                super::ForwardOutcome::Token(vulkan.submit_and_readback_u32(encoder, &sample_buf))
            } else {
                super::ForwardOutcome::Candidates(vulkan.submit_and_readback_topk(
                    encoder,
                    &sample_buf,
                    params.top_k,
                ))
            };
            if vulkan.gpu_timestamps() {
                vulkan.report_timestamps(start_pos, self.layers.len());
            }
            vulkan.report_op_step(start_pos);
            return Ok(outcome);
        }
        self.forward(cache, tokens, start_pos, slot_id)
            .map(super::ForwardOutcome::Logits)
    }

    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        self.backend.as_wgpu()
    }

    fn decode_step_is_chunked(&self) -> bool {
        true
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        KvCache::new(self.config.n_layer, capacity, self.kv_dim())
    }

    fn batches_decode(&self) -> bool {
        self.resident_prefill_serves(2)
    }

    fn forward_decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(self.decode_batch(rows, &[], tokens, None)?.map(|outcomes| {
            outcomes
                .into_iter()
                .map(|outcome| match outcome {
                    super::ForwardOutcome::Logits(logits) => logits,
                    _ => unreachable!("a batch asked for no sampling returns logits"),
                })
                .collect()
        }))
    }

    fn forward_decode_batch_sampling(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
        samples: &[Option<super::GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<super::ForwardOutcome>>> {
        self.decode_batch(rows, &[], tokens, Some(samples))
    }

    fn batches_verify(&self) -> bool {
        super::batch_verify() && self.backend.as_wgpu().is_some()
    }

    fn forward_decode_batch_verify(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[&[u32]],
        samples: &[Option<super::GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<Vec<super::ForwardOutcome>>>> {
        if !self.batches_verify() || tokens.len() != rows.len() || samples.len() != rows.len() {
            return Ok(None);
        }
        let widths: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let flat: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
        let row_samples = super::batch_verify_samples(samples, &widths);
        let Some(outcomes) = self.decode_batch(rows, &widths, &flat, Some(&row_samples))? else {
            return Ok(None);
        };
        let mut outcomes = outcomes.into_iter();
        Ok(Some(
            widths
                .iter()
                .map(|&w| outcomes.by_ref().take(w).collect())
                .collect(),
        ))
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>> {
        // A single-token step the fused chain can describe goes through
        // `record_decode_forward`; `None` falls through to the path below.
        if let Some(logits) = self.record_decode_forward(cache, tokens, start_pos, slot_id) {
            return Ok(logits);
        }
        let cfg = &self.config;
        let n_tokens = tokens.len();
        let n_embd = cfg.n_embd;
        let x = match self.run_layers_resident(cache, tokens, start_pos, true)? {
            Some(x) if super::resident_prefill_check() => {
                // The same chunk again on the step path, into a copy of the
                // cache, and the two residuals compared.
                let mut again = cache.duplicate();
                again.truncate(start_pos)?;
                let step = self.run_layers(&mut again, tokens, start_pos)?;
                super::report_resident_check(&x, &step, n_embd, start_pos);
                x
            }
            Some(x) => x,
            None => self.run_layers(cache, tokens, start_pos)?,
        };

        let last = &mut x[(n_tokens - 1) * n_embd..].to_vec();
        tensor::rmsnorm_inplace(last, &self.output_norm, 1, n_embd, cfg.rms_eps);
        let logits = self.backend.matmul(last, 1, &self.output_weight);
        Ok(logits)
    }

    fn forward_no_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<()> {
        // A chunk before the last: on the resident stream its residual
        // stays on the device and its K/V readback is parked for the next
        // chunk to complete.
        if self
            .run_layers_resident(cache, tokens, start_pos, false)?
            .is_some()
        {
            return Ok(());
        }
        self.forward(cache, tokens, start_pos, slot_id).map(|_| ())
    }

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
        let x = self.run_layers(cache, tokens, start_pos)?;
        self.head_rows(x, tokens.len())
    }

    /// On the device-resident prefill stream with every row's residual
    /// kept, then the head over all of them in one projection, as
    /// `arch::llama`'s. One token is a decode step; anything the stream does
    /// not serve takes the step path.
    fn forward_verify(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if tokens.len() == 1 {
            return Ok(vec![self.forward(cache, tokens, start_pos, slot_id)?]);
        }
        match self.run_layers_resident(cache, tokens, start_pos, true)? {
            Some(x) => self.head_rows(x, tokens.len()),
            None => self.forward_all_logits(cache, tokens, start_pos, slot_id),
        }
    }

    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut cache = self.new_kv_cache(tokens.len().max(1));
        let mut x = self.run_layers(&mut cache, tokens, 0)?;
        tensor::rmsnorm_inplace(
            &mut x,
            &self.output_norm,
            tokens.len(),
            self.config.n_embd,
            self.config.rms_eps,
        );
        Ok(x)
    }
}

#[cfg(test)]
mod real_model_tests {
    use super::*;

    /// End-to-end greedy decode against a real `mistral3` `.gguf`
    /// (verified against every published `Ministral-3-3B-Instruct-2512`
    /// quantization this engine can dequantize).
    ///
    /// The prompt comes from the model's own `tokenizer.chat_template`,
    /// rendered the way `http::openai` renders it — Mistral's `[INST]`
    /// format, which also injects a long default system prompt when the
    /// caller supplies none.
    ///
    /// **Not** valid for the `UD-IQ1_S` quantization, and that is a
    /// property of the file rather than of this module: at 1.5625 bits per
    /// weight it still produces fluent English but no longer recalls the
    /// answer, and real llama.cpp fed the exact same file answers just as
    /// wrongly ("The answer of the question about \"What is the answer of
    /// the French language..."). It was checked the level below instead —
    /// its layer-0 tensor sums match llama.cpp's own
    /// (`embd` -2.216335 vs -2.216340, `attn_norm-0` -82.465033 vs
    /// -82.465195, `Kcur-0` post-RoPE -277.0898 vs -277.0491), which is
    /// what actually exercises the `IQ1_S`/`IQ1_M` dequantizers.
    ///
    /// Run with `ORANGU_TEST_MISTRAL_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf
    /// cargo test --release --bin orangu-server real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn mistral3_answers_a_factual_question() {
        let path =
            std::env::var("ORANGU_TEST_MISTRAL_MODEL").expect("set ORANGU_TEST_MISTRAL_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        assert_eq!(loaded.config.architecture, "mistral3");
        let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
        let tokenizer =
            crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("build tokenizer");
        let model =
            MistralModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");

        let template_source = gguf
            .metadata
            .iter()
            .find_map(|(k, v)| match (k.as_str(), v) {
                ("tokenizer.chat_template", crate::gguf::GgufValue::String(s)) => Some(s.clone()),
                _ => None,
            })
            .expect("model has a chat template");
        let prompt = crate::engine::chat_template::ChatTemplate::new(template_source)
            .render(
                &[crate::engine::chat_template::ChatMessage::text(
                    "user",
                    "What is the capital of France? Answer in one word.",
                )],
                true,
                tokenizer
                    .bos_token
                    .and_then(|id| tokenizer.token_text(id))
                    .unwrap_or(""),
                tokenizer
                    .eos_token
                    .and_then(|id| tokenizer.token_text(id))
                    .unwrap_or(""),
                crate::engine::chat_template::Reasoning::default(),
            )
            .expect("render chat template");
        let tokens = tokenizer.encode(&prompt, false);
        let mut cache = model.new_kv_cache(tokens.len() + 16);
        let mut logits = model.forward(&mut cache, &tokens, 0, 0).expect("prefill");

        let stop = tokenizer.stop_token_ids();
        let mut generated = Vec::new();
        for step in 0..16 {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).expect("logits are finite"))
                .expect("non-empty logits")
                .0 as u32;
            if stop.contains(&next) {
                break;
            }
            generated.push(next);
            logits = model
                .forward(&mut cache, &[next], tokens.len() + step, 0)
                .expect("decode");
        }

        let text = tokenizer.decode(&generated);
        assert!(
            text.contains("Paris"),
            "expected the answer to name Paris, got {text:?}"
        );
    }
}

/// The batched decode and verify against this model's own solo path, on a
/// real file and the GPU (`ORANGU_TEST_DEVICE` picks the adapter):
/// `ORANGU_TEST_MISTRAL_MODEL=/path/to/Ministral-3-3B-Instruct-2512-Q4_K_M.gguf cargo test --release --bin orangu-server
/// decode_batch -- --ignored`.
#[cfg(test)]
mod batch_tests {
    use super::*;

    fn model() -> Option<MistralModel> {
        let vulkan = crate::engine::backend::vulkan::VulkanBackend::try_init()?;
        let path =
            std::env::var("ORANGU_TEST_MISTRAL_MODEL").expect("set ORANGU_TEST_MISTRAL_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        Some(MistralModel::load_with_backend(&loaded, Arc::new(vulkan)).expect("build model"))
    }

    #[test]
    #[ignore]
    fn a_decode_batch_matches_each_rows_solo_step() {
        let Some(model) = model() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        super::super::batch_checks::decode_batch_matches_each_rows_solo_step(&model, 3.5e-3);
    }

    #[test]
    #[ignore]
    fn a_decode_batch_verifies_a_draft_as_its_own_pass_would() {
        let Some(model) = model() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        super::super::batch_checks::decode_batch_verifies_a_draft_as_its_own_pass_would(
            &model, 3.5e-3,
        );
    }
}
