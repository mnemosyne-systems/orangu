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

//! Gemma-style forward pass, targeting `gemma4` (confirmed against real
//! upstream `llama.cpp` source — `src/models/gemma4.cpp`, fetched and read
//! directly, not guessed) as well as the simpler `gemma`/`gemma2`/`gemma3`
//! predecessors, whose hyperparameters are a subset of gemma4's.
//!
//! Substantially more involved than the Llama-style family
//! (`engine::arch::llama`) — per the real graph-building code, a gemma4
//! layer has:
//! - **QK-norm**: `attn_q_norm`/`attn_k_norm` (weighted RMSNorm) applied to
//!   Q/K per-head, before RoPE; V gets a *weightless* RMSNorm. gemma 3
//!   leaves V as it is.
//! - **Per-layer-varying head dimension and RoPE**: SWA layers and
//!   full-attention layers use different head sizes, RoPE dimensions, and
//!   RoPE frequency bases (`attention.key_length` vs `.key_length_swa`,
//!   etc.) — not a single value for the whole model.
//! - **Cross-layer KV cache sharing**: the last `attention.shared_kv_layers`
//!   layers have no K/V projections of their own at all; they reuse the
//!   last layer before them that did.
//! - **Attention scale override**: `1.0`, not the `1/sqrt(head_dim)` of its
//!   predecessors.
//! - **Dual sub-layer norms**: `attn_post_norm`/`ffn_post_norm` applied
//!   *after* each sub-layer, before its residual add (on top of the usual
//!   pre-norms).
//! - **Per-layer embeddings (PLE)**: a second embedding table
//!   (`per_layer_token_embd`), projected from the main hidden state,
//!   normed, gated, and added into *every* layer's residual stream — a
//!   mechanism with no equivalent anywhere else in this engine.
//! - **GEGLU FFN** (GELU, not SiLU) and **final logit softcapping**
//!   (`tanh`-based).
//! - **MoE FFN** (`gemma-4-26B-A4B`): a MoE layer (`ffn_gate_inp` present)
//!   runs *two* parallel FFN branches off the post-attention residual and
//!   sums them — a dense GEGLU "shared" MLP (this layer's always-present
//!   `ffn_gate`/`ffn_up`/`ffn_down`, its own `post_ffw_norm_1`) plus a
//!   routed-expert branch (`pre_ffw_norm_2` input norm, softmax top-k
//!   routing over `ffn_gate_*_exps`, renormalized, GELU experts, its own
//!   `post_ffw_norm_2`). The router logits are computed the way gemma4.cpp
//!   does — a *weightless* RMSNorm of the residual, `1/sqrt(n_embd)`-scaled
//!   and multiplied by the learned per-dim `ffn_gate_inp.scale`, then
//!   projected through `ffn_gate_inp` — reading the residual directly, not
//!   the expert branch's own pre-normed input. See [`GemmaModel::
//!   moe_ffn_result`].
//!
//! The gate+up experts come either fused (`ffn_gate_up_exps`, as in the QAT
//! checkpoint) or separate (`ffn_{gate,up}_exps`), each optionally carrying
//! a per-expert `.scale` companion (a QAT scalar folded in per
//! `build_lora_mm_id`); the `gemma-4-26B-A4B` QAT GGUF ships fused Q4_0
//! experts plus a per-expert `ffn_down_exps.scale`. Its `head_count_kv` also
//! varies per layer (full-attention layers use fewer KV heads than SWA
//! layers), read per [`GemmaLayer::n_head_kv`].
//!
//! A model with any MoE layer runs entirely through the CPU-orchestrated
//! forward paths ([`GemmaModel::run_layers_cpu`]) — the matmuls still
//! dispatch to the GPU backend, but the fully-fused single-submission
//! decode/replay Vulkan paths ([`GemmaModel::record_one_sequence_decode`] etc.)
//! are dense-FFN-only and are skipped when [`GemmaModel::is_moe`], the same
//! way [`super::qwen35moe`] (also MoE) is wholly CPU-orchestrated.

use anyhow::{Context, Result, bail};
use std::sync::Arc;
use std::time::Instant;

use super::{ForwardOutcome, GreedySampleParams, ModelForward};
use crate::engine::backend::vulkan::{
    FusedAttnProjection, FusedLayerInput, FusedPle, GpuArgmaxSampleInput, GpuInput, PassCursor,
    VulkanBackend,
};
use crate::engine::backend::vulkan_replay::{
    CaptureStep, ComputeProgram, ReplayContext, ReplayGraph,
};
use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::kv_cache::KvCache;
use crate::engine::loader::{ExpertQuantMatrix, LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::moe_stats;
use crate::engine::tensor;
use rayon::prelude::*;

/// State for the opt-in raw-Vulkan decode replay path (`ORANGU_REPLAY`):
/// the persistent command buffer captured from the first token's real
/// recording, replayed every subsequent token with no `wgpu` submit on the
/// forward itself. Built lazily on the first single-token decode.
struct DecodeReplay {
    ctx: ReplayContext,
    graph: ReplayGraph,
    /// Kept alive for the graph's lifetime (the persistent command buffer
    /// references their pipelines/descriptor sets).
    _programs: Vec<ComputeProgram>,
    /// The captured op-list — kept alive because it holds `wgpu::Buffer` clones
    /// of every buffer the graph's descriptor sets reference by raw handle.
    /// Some (e.g. `output_norm`'s scratch buffers) live *only* here, not in
    /// orangu's caches, so dropping this would free `VkBuffer`s still bound.
    _captured_steps: Vec<CaptureStep>,
    /// Every buffer the wgpu path fills from the scaled token embedding via a
    /// `GpuInput::Cpu` upload (layer-0 input, and the PLE projection input for
    /// PLE models) — this token's embedding is written to all of them each step.
    /// Uncaptured as GPU ops (see [`vulkan_replay::HostInputTag`]).
    embd_inputs: Vec<(wgpu::Buffer, u64)>,
    /// PLE models only: the PLE projection's gathered per-layer-embedding input,
    /// re-gathered and re-uploaded each token. Empty for non-PLE models.
    gathered_inputs: Vec<(wgpu::Buffer, u64)>,
    /// The `lm_head` output — read back after each `run_token` for sampling.
    logits_buf: wgpu::Buffer,
    logits_off: u64,
    n_vocab: usize,
    /// Identity of the `(KvCache, slot)` this graph was captured against — the
    /// graph binds that request's KV-cache and op-cache buffers by raw handle,
    /// so a different request (new cache object or slot) needs a fresh capture.
    cache_ptr: usize,
    slot_id: usize,
    /// The position the next replayed token must be at (`start_pos` increments by
    /// one per decode token within a sequence). A call whose `start_pos` isn't
    /// this — a *new* request that reused the same pooled `(KvCache, slot)`, so
    /// `cache_ptr` alone can't tell it apart — means the graph would replay at
    /// positions it wasn't built for, so it's rebuilt. Updated each token.
    expected_pos: usize,
}

/// The routed experts' gate+up projection. `gemma-4-26B-A4B` ships a
/// **fused** `ffn_gate_up_exps` (`[n_embd, 2*n_ff_exp, n_expert]`), whose
/// output rows `[0, n_ff_exp)` are the gate and `[n_ff_exp, 2*n_ff_exp)` the
/// up (matching gemma4.cpp's `ggml_view` split); the plain gemma4.cpp path
/// instead has separate `ffn_gate_exps`/`ffn_up_exps`. Both carry an
/// optional per-expert `.scale` companion (`[n_expert]`), a QAT scalar
/// multiplied into that expert's output *before* the GELU (per
/// `build_lora_mm_id`) — `None` when absent (the Q4_0 gate/up experts here
/// have inline scales and ship no companion).
enum GemmaExpertGateUp {
    Fused {
        gate_up: ExpertQuantMatrix,
        scale: Option<Vec<f32>>,
    },
    Separate {
        gate: ExpertQuantMatrix,
        up: ExpertQuantMatrix,
        gate_scale: Option<Vec<f32>>,
        up_scale: Option<Vec<f32>>,
    },
}

/// A gemma4 MoE layer's routed-expert branch (`gemma-4-26B-A4B`). The
/// dense "shared" MLP branch reuses the layer's always-present
/// `ffn_norm`/`ffn_gate`/`ffn_up`/`ffn_down`, so only the routed-expert-
/// specific tensors live here. See [`GemmaModel::moe_ffn_result`].
struct GemmaMoe {
    /// Router projection, `[n_embd, n_expert]`.
    gate_inp: QuantMatrix,
    /// `ffn_gate_inp.scale`, `[n_embd]` — a learned per-dim scale applied to
    /// the (weightless-RMSNormed, `1/sqrt(n_embd)`-scaled) router input
    /// before the `gate_inp` projection, per gemma4.cpp's custom router.
    gate_inp_scale: Vec<f32>,
    /// `pre_ffw_norm_2` — RMSNorm on the residual feeding the *experts*
    /// (distinct from the shared MLP's `ffn_norm`).
    pre_norm_2: Vec<f32>,
    /// `post_ffw_norm_1` — RMSNorm applied to the shared MLP branch's output.
    post_norm_1: Vec<f32>,
    /// `post_ffw_norm_2` — RMSNorm applied to the routed-expert branch's output.
    post_norm_2: Vec<f32>,
    gate_up: GemmaExpertGateUp,
    down_exps: ExpertQuantMatrix,
    /// `ffn_down_exps.scale`, `[n_expert]` — a per-expert QAT scalar
    /// multiplied into that expert's whole down-projection output (per
    /// `build_lora_mm_id`'s `w_s`). `None` when absent.
    down_scale: Option<Vec<f32>>,
}

struct GemmaLayer {
    attn_norm: Vec<f32>,
    wq: QuantMatrix,
    wk: Option<QuantMatrix>,
    wv: Option<QuantMatrix>,
    wo: QuantMatrix,
    /// QK-norm on the query, when the checkpoint has it.
    ///
    /// `None` for gemma 2, which predates QK-norm. gemma 3 and 4 both carry
    /// it, and requiring it unconditionally is what stopped every gemma 2
    /// checkpoint from loading at all: `list` reported the architecture
    /// supported and the server then failed with `model is missing tensor
    /// 'blk.0.attn_q_norm.weight'`.
    attn_q_norm: Option<Vec<f32>>,
    attn_k_norm: Option<Vec<f32>>,
    /// `None` for the first Gemma, which adds each sub-layer's output as it
    /// is; so is [`Self::ffn_post_norm`].
    attn_post_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    ffn_gate: QuantMatrix,
    ffn_up: QuantMatrix,
    ffn_down: QuantMatrix,
    ffn_post_norm: Option<Vec<f32>>,
    /// `Some` only for MoE layers (`gemma-4-26B-A4B`) — the routed-expert
    /// branch that runs alongside the dense FFN above. `None` (dense-only)
    /// for every other Gemma variant.
    moe: Option<GemmaMoe>,
    layer_output_scale: Option<f32>,
    per_layer_inp_gate: Option<QuantMatrix>,
    per_layer_proj: Option<QuantMatrix>,
    per_layer_post_norm: Option<Vec<f32>>,

    is_swa: bool,
    head_dim: usize,
    /// KV heads for *this* layer. Gemma4 can vary this per layer
    /// (`attention.head_count_kv` is an array — e.g. `gemma-4-26B-A4B`'s
    /// full-attention layers use 2, its SWA layers 8); a scalar (or absent)
    /// `head_count_kv` is broadcast to every layer. `n_head / n_head_kv`
    /// (this layer's GQA group size) must divide evenly.
    n_head_kv: usize,
    rope_dim: usize,
    rope_freq_base: f32,
    has_kv: bool,
    /// When `!has_kv`, the layer index whose KV cache this one reads from.
    kv_donor: usize,
}

/// The KV cache one token costs across this file's layers, in `f32`
/// elements, as the built model's [`KvCache`] will allocate it — the
/// per-layer `head_count_kv` (an array on the mixtures), the sliding-window
/// layers' own `key_length_swa`, and nothing for the layers that share a
/// donor's cache. For sizing a requested context
/// before the model is built (`main`'s `--context`): the file's scalar
/// `head_count_kv` and `key_length` over-count a gemma-4 file by about
/// two, since five of six of its layers are sliding-window and the global
/// layers alone carry the wider heads.
/// `ORANGU_SWA_FULL`: keep a full-context device mirror on the
/// sliding-window layers too, instead of a ring of their window. Costs
/// the memory the ring saves and buys nothing but a comparison; `0`/unset
/// is the ring.
pub fn swa_full() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_SWA_FULL"))
}

/// The embeddings-only members of the family, which attend both ways. A
/// pass over one is a single chunk of the whole input, so a sliding-window
/// layer's keys are all in view at once and its device mirror cannot be a
/// ring of the window plus one prompt chunk.
fn bidirectional(architecture: &str) -> bool {
    matches!(architecture, "gemma-embedding" | "gemma-embedding2")
}

pub fn kv_elements_per_token(loaded: &LoadedModel) -> usize {
    kv_estimate(loaded, None)
}

/// The device mirror one request holds at any context, in `f32` elements
/// — the sliding-window layers' rings ([`GemmaModel::new_kv_cache`]),
/// sized as they would be for `context` tokens. Zero under
/// `ORANGU_SWA_FULL`, where [`kv_elements_per_token`] counts those layers
/// at the full context instead.
pub fn kv_fixed_elements(loaded: &LoadedModel, context: usize) -> usize {
    kv_estimate(loaded, Some(context))
}

/// Both halves of the estimate from one walk over the file's layers:
/// `ring_for == None` prices the per-token layers, `Some(context)` the
/// ring layers at their rows for that context.
fn kv_estimate(loaded: &LoadedModel, ring_for: Option<usize>) -> usize {
    let n_swa = loaded.metadata_u64("attention.sliding_window").unwrap_or(0) as usize;
    let ringed = n_swa > 0 && !swa_full() && !bidirectional(&loaded.config.architecture);
    kv_estimate_of(loaded, ring_for, ringed)
}

/// What every layer's rows take in host pages, per token: a ring is only the
/// device's way of holding a windowed layer.
pub fn kv_host_elements_per_token(loaded: &LoadedModel) -> usize {
    kv_estimate_of(loaded, None, false)
}

fn kv_estimate_of(loaded: &LoadedModel, ring_for: Option<usize>, ringed: bool) -> usize {
    let n_layer = loaded.config.n_layer;
    let n_swa = loaded.metadata_u64("attention.sliding_window").unwrap_or(0) as usize;
    let ring_rows = |context: usize| {
        (n_swa + crate::engine::generate::prefill_chunk_ceiling())
            .max(1)
            .next_power_of_two()
            .min(context.max(1).next_power_of_two())
    };
    let n_head = loaded.config.n_head;
    let is_swa: Vec<bool> = loaded
        .metadata_array_u64("attention.sliding_window_pattern")
        .map(|arr| arr.iter().map(|&v| v != 0).collect())
        .unwrap_or_else(|| {
            if loaded.config.architecture == "gemma3"
                || loaded.config.architecture == "gemma-embedding"
            {
                (0..n_layer).map(|il| il % 6 < 5).collect()
            } else {
                vec![false; n_layer]
            }
        });
    let n_head_kv_default = loaded
        .metadata_u64("attention.head_count_kv")
        .unwrap_or(n_head as u64) as usize;
    let n_head_kv_per_layer = loaded.metadata_array_u64("attention.head_count_kv");
    let head_dim_full = loaded
        .metadata_u64("attention.key_length")
        .unwrap_or(loaded.config.head_dim as u64) as usize;
    let head_dim_swa = loaded
        .metadata_u64("attention.key_length_swa")
        .unwrap_or(head_dim_full as u64) as usize;
    // The last `shared_kv_layers` layers read another layer's cache and
    // own no rows — the same rule `load` applies (`has_kv`).
    let n_layer_kv = n_layer.saturating_sub(
        loaded
            .metadata_u64("attention.shared_kv_layers")
            .unwrap_or(0) as usize,
    );
    (0..n_layer_kv)
        .map(|i| {
            let swa = is_swa.get(i).copied().unwrap_or(false);
            let n_head_kv = n_head_kv_per_layer
                .as_ref()
                .and_then(|a| a.get(i).copied())
                .map_or(n_head_kv_default, |v| v as usize);
            let head_dim = if swa { head_dim_swa } else { head_dim_full };
            let per_token = n_head_kv * head_dim * 2;
            match (ring_for, ringed && swa) {
                // A ring layer costs nothing per token and its rows once.
                (None, true) => 0,
                (None, false) => per_token,
                (Some(context), true) => per_token * ring_rows(context),
                (Some(_), false) => 0,
            }
        })
        .sum()
}

/// Tokens of the prompt-placement probe's pass (`GemmaModel::time_prompt_pass`):
/// a short prompt, past where a device switches to its batched kernels.
const PROMPT_PROBE_TOKENS: usize = 64;

/// Layers of that pass: enough of the model to hold its attention,
/// norms and per-layer embeddings as a prompt does, few enough to cost a
/// fraction of a second where the device is the slow side — the server
/// cannot answer until it is done. Four layers timed four times put 1.1 s
/// on the CIX P1's start-up (the Mali's ~240 ms a pass).
const PROMPT_PROBE_LAYERS: usize = 2;

/// Passes of the probe: one untimed (pipelines, clocks), the rest timed,
/// the best kept.
const PROMPT_PROBE_PASSES: usize = 3;

pub struct GemmaModel {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    n_head: usize,
    n_swa: usize,
    /// Routed experts evaluated per token (`expert_used_count`) — `0` for
    /// dense models. Only read on the MoE path.
    n_expert_used: usize,
    /// `true` iff any layer carries a routed-expert branch
    /// ([`GemmaLayer::moe`]). Gates *off* the fully-fused single-submission
    /// Vulkan decode/replay/batched paths (dense-FFN-only), routing MoE
    /// models through the CPU-orchestrated forward instead.
    is_moe: bool,
    attention_scale: f32,
    /// Whether the values are normalized, without weights, per head: gemma 4
    /// and `gemma-embedding2` do, their predecessors do not.
    normalize_v: bool,
    final_logit_softcapping: Option<f32>,
    /// `false` only for `gemma-embedding` and `gemma-embedding2` — every
    /// other Gemma family member
    /// is a causal decoder. Gates attention masking (causal window vs. full/
    /// symmetric-windowed bidirectional, see [`GemmaModel::run_layers_cpu`])
    /// and whether [`ModelForward::forward`] (generation) is even allowed.
    causal: bool,
    /// `gemma-embedding`'s sentence-transformers "Dense" adapter layers,
    /// applied to the *pooled* embedding by [`ModelForward::
    /// post_pool_projection`] — `None` for every other Gemma family member,
    /// and `None` here too unless the file was converted with
    /// `--sentence-transformers-dense-modules` (both tensors are optional
    /// in upstream `llama.cpp`, `TENSOR_NOT_REQUIRED`).
    dense_2: Option<QuantMatrix>,
    dense_3: Option<QuantMatrix>,
    /// `gemma-embedding2`'s `output.weight`: the final hidden state to the
    /// embedding width (`embedding_length_out`), applied to the pooled
    /// vector by [`ModelForward::post_pool_projection`] — the same result
    /// as projecting every token and pooling after, since both are linear.
    /// `None` for every other Gemma family member, whose `output.weight`
    /// is the logit head.
    embd_out: Option<QuantMatrix>,
    /// Shared across every full-attention (non-SWA) layer — one tensor in
    /// the file, per `llama.cpp`'s `TENSOR_DUPLICATED` handling.
    rope_freqs: Option<Vec<f32>>,
    n_embd_per_layer: usize,
    per_layer_tok_embd: Option<QuantMatrix>,
    per_layer_model_proj: Option<QuantMatrix>,
    per_layer_proj_norm: Option<Vec<f32>>,
    layers: Vec<GemmaLayer>,
    /// Opt-in raw-Vulkan decode replay (`ORANGU_REPLAY`), built lazily on the
    /// first single-token decode. `None` until then / when disabled.
    decode_replay: std::sync::Mutex<Option<DecodeReplay>>,
    /// The backend a prompt (a multi-token pass) runs on when it is not the
    /// model's own: `[orangu-server].prefill_backend` — `auto` (the
    /// default) times one prompt-shaped FFN GEMM on the device and on the
    /// CPU at load and keeps the faster (`engine::prefill_backend`). On a
    /// board whose integrated GPU does the GEMMs at ~150 GFLOP/s and whose
    /// big cores do the `i8mm` GEMM several times faster, a prompt is
    /// 4–5× faster on the host while decode stays on the device; on a
    /// discrete card the device wins and this stays `None`. The weights
    /// are mapped for both; K/V rows the host writes reach the device's
    /// mirror the way a CPU-orchestrated pass's always have.
    prefill_backend: Option<Arc<dyn Backend>>,
    /// The layers whose inputs a state row carries, once a draft head that
    /// reads them is attached (`engine::arch::dflash`); unset, a state row
    /// is the post-output-norm hidden state the gemma-4 assistant reads.
    state_taps: std::sync::OnceLock<Vec<usize>>,
}

impl GemmaModel {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let config = loaded.config.clone();
        let n_layer = config.n_layer;

        let n_head = loaded
            .metadata_u64("attention.head_count")
            .context("missing attention.head_count")? as usize;
        // `attention.head_count_kv` is a *scalar* for most Gemma variants but
        // a per-layer *array* for `gemma-4-26B-A4B` (full-attention layers use
        // fewer KV heads than SWA layers). Read both: the array wins per layer
        // when present, else the scalar (defaulting to `n_head`) is broadcast.
        let n_head_kv_default = loaded
            .metadata_u64("attention.head_count_kv")
            .unwrap_or(n_head as u64) as usize;
        let n_head_kv_per_layer = loaded.metadata_array_u64("attention.head_count_kv");
        let rms_eps = loaded
            .metadata_f32("attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6);
        let n_swa = loaded.metadata_u64("attention.sliding_window").unwrap_or(0) as usize;
        // `expert_used_count` — how many routed experts each token evaluates
        // (`gemma-4-26B-A4B`). `0`/absent for dense Gemma variants; a MoE
        // layer with this still `0` is rejected after the layer loop below.
        let n_expert_used = loaded.metadata_u64("expert_used_count").unwrap_or(0) as usize;
        let final_logit_softcapping = loaded.metadata_f32("final_logit_softcapping");

        // gemma 2 caps the *attention* logits inside every layer, at 50,
        // and gemma 3 and 4 dropped that in favour of QK-norm. This module
        // reads all three and implements only the final-logit cap above, so
        // a gemma 2 checkpoint runs its attention uncapped and generates
        // fluent-looking nonsense.
        //
        // Said here rather than left to the output, because the two are not
        // distinguishable by looking: gemma-2-2b-it answers a question about
        // hash tables with `sweetsweetssss* 1999999...`. Making
        // `attn_q_norm` and `attn_k_norm` optional got this architecture as
        // far as loading and running — the fields were already `Option` and
        // the code asserted they were `Some`, which was wrong on its own
        // terms — but capping attention logits is a change to both attention
        // kernels and is not done.
        if let Some(cap) = loaded.metadata_f32("attn_logit_softcapping")
            && cap > 0.0
        {
            anyhow::bail!(
                "this checkpoint caps its attention logits at {cap} and that is not \
implemented here — gemma 2 needs it and gemma 3 and 4 do not. The model would load \
and generate nonsense rather than fail, so it is refused instead. Use a gemma 3 or \
gemma 4 checkpoint."
            );
        }
        let n_embd_per_layer = loaded
            .metadata_u64("embedding_length_per_layer_input")
            .unwrap_or(0) as usize;

        let head_dim_full = loaded.metadata_u64("attention.key_length").unwrap_or(0) as usize;
        let head_dim_swa = loaded
            .metadata_u64("attention.key_length_swa")
            .unwrap_or(head_dim_full as u64) as usize;
        let rope_dim_full = loaded
            .metadata_u64("rope.dimension_count")
            .unwrap_or(head_dim_full as u64) as usize;
        let rope_dim_swa = loaded
            .metadata_u64("rope.dimension_count_swa")
            .unwrap_or(rope_dim_full as u64) as usize;
        let rope_freq_base_full = loaded.metadata_f32("rope.freq_base").unwrap_or(10000.0);
        let rope_freq_base_swa = loaded.metadata_f32("rope.freq_base_swa").unwrap_or(10000.0);

        let is_embedding2 = config.architecture == "gemma-embedding2";
        let is_embedding_arch = bidirectional(&config.architecture);
        let is_gemma4_block = is_embedding2 || config.architecture == "gemma4";
        let is_swa: Vec<bool> = loaded
            .metadata_array_u64("attention.sliding_window_pattern")
            .map(|arr| arr.iter().map(|&v| v != 0).collect())
            .unwrap_or_else(|| {
                if is_embedding_arch || config.architecture == "gemma3" {
                    // Upstream `llama.cpp` hardcodes a period-6 SWA pattern
                    // (`set_swa_pattern(6)`, `dense_first = false`) for both
                    // of these when the key is absent from the file — which
                    // it always is. Every 6th layer (the last of each group
                    // of 6) is full attention, the rest sliding-window.
                    //
                    // It also decides the RoPE base per layer: a gemma 3
                    // file has `rope.freq_base = 1000000` and may have no
                    // `..._swa`, where five layers in six want 10000.
                    //
                    // Gemma 4 is untouched by this default: its files carry
                    // the pattern explicitly, and a *period-5* one
                    // (`[true, true, true, true, false, ...]`), which is
                    // exactly why the fallback cannot be shared blindly
                    // across the family.
                    (0..n_layer).map(|il| il % 6 < 5).collect()
                } else {
                    vec![false; n_layer]
                }
            });
        let n_shared_kv_layers = loaded
            .metadata_u64("attention.shared_kv_layers")
            .unwrap_or(0) as usize;
        let n_layer_kv_from_start = n_layer.saturating_sub(n_shared_kv_layers);

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        let embd_out = is_embedding2
            .then(|| loaded.matrix("output.weight"))
            .transpose()
            .context("loading output.weight")?;
        let output_weight = if !is_embedding2 && loaded.has_tensor("output.weight") {
            loaded
                .matrix("output.weight")
                .context("loading output.weight")?
        } else {
            tok_embeddings.clone()
        };

        // What a full layer's frequencies are divided by: gemma 4 has a
        // divisor for each, gemma 3 one for all.
        let rope_freqs = loaded
            .tensor("rope_freqs.weight")
            .ok()
            .map(|(v, _)| v)
            .or_else(|| {
                let factor = loaded.metadata_f32("rope.scaling.factor")?;
                let linear =
                    loaded.metadata_string("rope.scaling.type").as_deref() == Some("linear");
                (linear && factor != 1.0).then(|| vec![factor; rope_dim_full / 2])
            });

        // `gemma-embedding`'s sentence-transformers Dense adapters —
        // `TENSOR_NOT_REQUIRED` upstream, so a model converted without
        // `--sentence-transformers-dense-modules` simply lacks them.
        let dense_2 = loaded
            .has_tensor("dense_2.weight")
            .then(|| loaded.matrix("dense_2.weight"))
            .transpose()
            .context("loading dense_2.weight")?;
        let dense_3 = loaded
            .has_tensor("dense_3.weight")
            .then(|| loaded.matrix("dense_3.weight"))
            .transpose()
            .context("loading dense_3.weight")?;

        let n_embd_per_layer_total = n_embd_per_layer * n_layer;
        // `gemma-embedding2` takes its per-layer inputs from the projection
        // alone and has no table.
        let per_layer_tok_embd = if n_embd_per_layer > 0 && !is_embedding2 {
            Some(
                loaded
                    .matrix("per_layer_token_embd.weight")
                    .context("loading per_layer_token_embd.weight")?,
            )
        } else {
            None
        };
        let per_layer_model_proj = if n_embd_per_layer > 0 {
            Some(
                loaded
                    .matrix("per_layer_model_proj.weight")
                    .context("loading per_layer_model_proj.weight")?,
            )
        } else {
            None
        };
        let per_layer_proj_norm = if n_embd_per_layer > 0 {
            Some(
                loaded
                    .tensor("per_layer_proj_norm.weight")
                    .context("loading per_layer_proj_norm.weight")?
                    .0,
            )
        } else {
            None
        };
        let _ = n_embd_per_layer_total; // used by callers via n_embd_per_layer * n_layer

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
            let get_optional = |suffix: &str| -> Result<Option<Vec<f32>>> {
                let name = format!("blk.{i}.{suffix}");
                if !loaded.has_tensor(&name) {
                    return Ok(None);
                }
                Ok(Some(
                    loaded
                        .tensor(&name)
                        .with_context(|| format!("loading {name}"))?
                        .0,
                ))
            };
            let get_optional_matrix = |suffix: &str| -> Result<Option<QuantMatrix>> {
                let name = format!("blk.{i}.{suffix}");
                if !loaded.has_tensor(&name) {
                    return Ok(None);
                }
                Ok(Some(
                    loaded
                        .matrix(&name)
                        .with_context(|| format!("loading {name}"))?,
                ))
            };
            let get_expert_matrix = |suffix: &str| -> Result<ExpertQuantMatrix> {
                let name = format!("blk.{i}.{suffix}");
                loaded
                    .expert_matrix(&name)
                    .with_context(|| format!("loading {name}"))
            };
            // An optional `[n_expert]` (etc.) F32 companion scale tensor.
            let get_optional_vec = |suffix: &str| -> Result<Option<Vec<f32>>> {
                let name = format!("blk.{i}.{suffix}");
                if !loaded.has_tensor(&name) {
                    return Ok(None);
                }
                Ok(Some(
                    loaded
                        .tensor(&name)
                        .with_context(|| format!("loading {name}"))?
                        .0,
                ))
            };

            // MoE layer (`gemma-4-26B-A4B`): the presence of the router
            // (`ffn_gate_inp`) marks this layer as running the routed-expert
            // branch alongside the always-present dense FFN. See
            // [`GemmaModel::moe_ffn_result`] for the graph. The gate+up
            // experts are either fused (`ffn_gate_up_exps`, as in the QAT
            // checkpoint) or separate (`ffn_{gate,up}_exps`), each with an
            // optional per-expert `.scale` companion.
            let moe = if loaded.has_tensor(&format!("blk.{i}.ffn_gate_inp.weight")) {
                let gate_up = if loaded.has_tensor(&format!("blk.{i}.ffn_gate_up_exps.weight")) {
                    GemmaExpertGateUp::Fused {
                        gate_up: get_expert_matrix("ffn_gate_up_exps.weight")?,
                        scale: get_optional_vec("ffn_gate_up_exps.scale")?,
                    }
                } else {
                    GemmaExpertGateUp::Separate {
                        gate: get_expert_matrix("ffn_gate_exps.weight")?,
                        up: get_expert_matrix("ffn_up_exps.weight")?,
                        gate_scale: get_optional_vec("ffn_gate_exps.scale")?,
                        up_scale: get_optional_vec("ffn_up_exps.scale")?,
                    }
                };
                Some(GemmaMoe {
                    gate_inp: get_matrix("ffn_gate_inp.weight")?,
                    gate_inp_scale: get("ffn_gate_inp.scale")?,
                    pre_norm_2: get("pre_ffw_norm_2.weight")?,
                    post_norm_1: get("post_ffw_norm_1.weight")?,
                    post_norm_2: get("post_ffw_norm_2.weight")?,
                    gate_up,
                    down_exps: get_expert_matrix("ffn_down_exps.weight")?,
                    down_scale: get_optional_vec("ffn_down_exps.scale")?,
                })
            } else {
                None
            };

            let swa = is_swa.get(i).copied().unwrap_or(false);
            let has_kv = i < n_layer_kv_from_start;
            // Real llama.cpp's donor-layer formula (llama-model.cpp, the
            // GEMMA3N/GEMMA4 KV `reuse` callback): a non-KV layer reuses the
            // *last KV-owning layer of its own attention type* (SWA and
            // full-attention layers have different head dims/RoPE params, so
            // a SWA layer can't reuse a full-attention layer's cache or vice
            // versa) — `n_layer_kv_from_start - (is_swa(il) ? 2 : 1)`, keyed
            // off the *current* (donee) layer's own SWA-ness, not a single
            // fixed donor for every non-KV layer.
            let kv_donor = if has_kv {
                i
            } else if swa {
                n_layer_kv_from_start.saturating_sub(2)
            } else {
                n_layer_kv_from_start.saturating_sub(1)
            };

            anyhow::ensure!(
                moe.is_none() || loaded.has_tensor(&format!("blk.{i}.post_attention_norm.weight")),
                "blk.{i} has experts and no post_attention_norm.weight"
            );
            layers.push(GemmaLayer {
                attn_norm: get("attn_norm.weight")?,
                wq: get_matrix("attn_q.weight")?,
                wk: if has_kv {
                    get_optional_matrix("attn_k.weight")?
                } else {
                    None
                },
                wv: if has_kv {
                    get_optional_matrix("attn_v.weight")?
                } else {
                    None
                },
                wo: get_matrix("attn_output.weight")?,
                attn_q_norm: get_optional("attn_q_norm.weight")?,
                attn_k_norm: if has_kv {
                    get_optional("attn_k_norm.weight")?
                } else {
                    None
                },
                attn_post_norm: get_optional("post_attention_norm.weight")?,
                ffn_norm: get("ffn_norm.weight")?,
                ffn_gate: get_matrix("ffn_gate.weight")?,
                ffn_up: get_matrix("ffn_up.weight")?,
                ffn_down: get_matrix("ffn_down.weight")?,
                ffn_post_norm: get_optional("post_ffw_norm.weight")?,
                moe,
                layer_output_scale: get_optional("layer_output_scale.weight")?.map(|v| v[0]),
                per_layer_inp_gate: if n_embd_per_layer > 0 {
                    Some(get_matrix("inp_gate.weight")?)
                } else {
                    None
                },
                per_layer_proj: if n_embd_per_layer > 0 {
                    Some(get_matrix("proj.weight")?)
                } else {
                    None
                },
                per_layer_post_norm: if n_embd_per_layer > 0 {
                    Some(get("post_norm.weight")?)
                } else {
                    None
                },
                is_swa: swa,
                head_dim: if swa { head_dim_swa } else { head_dim_full },
                n_head_kv: n_head_kv_per_layer
                    .as_ref()
                    .and_then(|a| a.get(i).copied())
                    .map(|v| v as usize)
                    .unwrap_or(n_head_kv_default),
                rope_dim: if swa { rope_dim_swa } else { rope_dim_full },
                rope_freq_base: if swa {
                    rope_freq_base_swa
                } else {
                    rope_freq_base_full
                },
                has_kv,
                kv_donor,
            });
        }

        let is_moe = layers.iter().any(|l| l.moe.is_some());
        if is_moe && n_expert_used == 0 {
            bail!(
                "MoE gemma model (layers carry ffn_gate_inp) is missing \
                 {}.expert_used_count",
                config.architecture
            );
        }
        // The streaming region the grouped expert GEMM will need, ahead of
        // the weights — see `super::reserve_expert_region`.
        if is_moe {
            super::reserve_expert_region(
                backend.as_ref(),
                layers.iter().filter_map(|l| l.moe.as_ref()).flat_map(|m| {
                    let gate_up = match &m.gate_up {
                        GemmaExpertGateUp::Fused { gate_up, .. } => {
                            gate_up.stack_matrix().raw_bytes().len()
                        }
                        GemmaExpertGateUp::Separate { gate, up, .. } => {
                            gate.stack_matrix().raw_bytes().len()
                                + up.stack_matrix().raw_bytes().len()
                        }
                    };
                    [
                        gate_up as u64,
                        m.down_exps.stack_matrix().raw_bytes().len() as u64,
                    ]
                }),
            );
        }

        // Dense models only: a MoE layer's experts are host tensors on
        // either backend, and its routed branch is what a prompt costs.
        // Decided below, once the model can run a pass.
        let probe_gemm = (!is_moe && !is_embedding_arch)
            .then(|| layers.first().map(|l| l.ffn_gate.clone()))
            .flatten();
        let mut model = Self {
            config,
            backend,
            prefill_backend: None,
            tok_embeddings,
            output_norm,
            output_weight,
            n_head,
            n_swa,
            n_expert_used,
            is_moe,
            // Gemma 4 and `gemma-embedding2` do not scale their scores; the
            // ones before them do, by the width of a head. The 62-layer
            // gemma 3 (27B) takes the embedding's share of a head instead,
            // which its file says nowhere.
            attention_scale: if is_gemma4_block {
                1.0
            } else if loaded.config.architecture == "gemma3" && n_layer == 62 {
                1.0 / (loaded.config.n_embd as f32 / n_head as f32).sqrt()
            } else {
                1.0 / (head_dim_full as f32).sqrt()
            },
            normalize_v: is_gemma4_block,
            final_logit_softcapping,
            causal: !is_embedding_arch,
            dense_2,
            dense_3,
            embd_out,
            rope_freqs,
            n_embd_per_layer,
            per_layer_tok_embd,
            per_layer_model_proj,
            per_layer_proj_norm,
            layers,
            decode_replay: std::sync::Mutex::new(None),
            state_taps: std::sync::OnceLock::new(),
        };
        let _ = rms_eps; // used inline below via self.config.rms_eps override per layer call sites
        // Where a prompt runs (`engine::prefill_backend`): under `auto`,
        // a prompt-shaped pass of this model's first layers timed with its
        // prompts on the device and on the cores (`Self::time_prompt_pass`).
        if let Some(w) = probe_gemm {
            let device = model.backend.clone();
            let pass = format!(
                "a {PROMPT_PROBE_TOKENS}-token pass through {} of {} layers",
                PROMPT_PROBE_LAYERS.min(model.layers.len()),
                model.layers.len()
            );
            model.prefill_backend =
                crate::engine::prefill_backend::cpu_for_prompts_by(&device, &w, &pass, |prompts| {
                    model.time_prompt_pass(prompts)
                });
        }
        Ok(model)
    }

    /// Seconds for a [`PROMPT_PROBE_TOKENS`]-token prompt through the first
    /// [`PROMPT_PROBE_LAYERS`] layers with the prompts on `prompts` (`None`:
    /// the device) — the best of the timed [`PROMPT_PROBE_PASSES`] after one untimed pass (a device's
    /// first builds pipelines and lifts its clock). Each pass on a fresh
    /// cache, as a prompt starts. Leaves `prompts` in place; the caller sets
    /// the one it chooses.
    fn time_prompt_pass(&mut self, prompts: Option<Arc<dyn Backend>>) -> Option<f64> {
        self.prefill_backend = prompts;
        let tokens: Vec<u32> = (0..PROMPT_PROBE_TOKENS as u32)
            .map(|i| 10 + i % 97)
            .map(|t| t.min(self.config.n_vocab.saturating_sub(1) as u32))
            .collect();
        let x = self.scaled_token_embeddings(&tokens).ok()?;
        let layers = 0..PROMPT_PROBE_LAYERS.min(self.layers.len());
        let mut best = f64::INFINITY;
        for rep in 0..PROMPT_PROBE_PASSES {
            let mut cache = self.new_kv_cache(PROMPT_PROBE_TOKENS + 1);
            let started = std::time::Instant::now();
            self.run_layers(
                Some(&mut cache),
                None,
                &x,
                &tokens,
                0,
                true,
                layers.clone(),
                None,
            )
            .ok()?;
            if rep > 0 {
                best = best.min(started.elapsed().as_secs_f64());
            }
        }
        Some(best)
    }

    fn rms_eps(&self) -> f32 {
        self.config.rms_eps
    }

    /// Per-layer KV cache dimensions (`n_head_kv * head_dim`, that layer's
    /// own SWA-or-full head size) — passed to [`KvCache::new_with_dims`].
    /// One slot per layer, so a layer's cache index is its own index and a
    /// sharing layer's is its donor's (`GemmaLayer::kv_donor`). A sharing
    /// layer's slot is zero-width: it never writes a row, and a slot sized
    /// like its donor's held nothing for over half the bytes of a cache on
    /// a file where most layers share (E2B: 20 of 35).
    fn kv_dims(&self) -> Vec<usize> {
        self.layers
            .iter()
            .map(|l| {
                if l.has_kv {
                    l.n_head_kv * l.head_dim
                } else {
                    0
                }
            })
            .collect()
    }

    /// Records a decode-shaped (`n_tokens == 1`) full-forward pass — PLE
    /// input projection (if this model has one), every layer, `output_norm`,
    /// `lm_head` — into one fresh command encoder, *not yet submitted*,
    /// returning the encoder plus the GPU-resident, not-yet-read-back
    /// `[n_vocab]` logits buffer. This is every layer's `record_fused_layer`
    /// plus `record_output_norm`/`record_full_matmul` chained into one
    /// command encoder
    /// with the residual stream threaded GPU-resident from one layer
    /// straight into the next, so nothing bounces back to the CPU between
    /// layers.
    ///
    /// Shared by two callers: `Self::forward`'s decode branch submits the
    /// returned encoder immediately and reads back the full logits vector
    /// (the general case — any sampling strategy, any caller); `Self::
    /// forward_maybe_sampling`'s GPU-argmax fast path instead appends one
    /// more dispatch (`VulkanBackend::record_argmax_sample`) *before*
    /// submitting, and reads back a single token id instead of the whole
    /// vector.
    ///
    /// `x` is the caller's already-computed, already-`sqrt(n_embd)`-scaled
    /// embedding row for `token` (shared prep work `Self::forward` also
    /// needs for its own CPU-orchestrated `else` branch, so it stays
    /// computed once, outside this method, rather than recomputed here);
    /// `token` itself is still needed separately for the per-layer-
    /// embedding gather, which does its own independent lookup into a
    /// *different* embedding table.
    fn record_decode_forward(
        &self,
        vulkan: &VulkanBackend,
        cache: &mut KvCache,
        token: u32,
        start_pos: usize,
        x: &[f32],
        slot_id: usize,
    ) -> Result<(wgpu::CommandEncoder, wgpu::Buffer, u64)> {
        let mut encoder = vulkan.new_encoder("orangu-server full forward encoder");

        // See `VulkanBackend::gpu_timestamps`'s own doc comment for what
        // this measures and `ORANGU_GPU_TIMESTAMPS=1` to enable it —
        // `timestamps` is `None` (and every `write_timestamp` below a
        // no-op) unless it's set. Fetched once per decode step, not
        // cached across steps, since the query set itself is what's
        // cached (`VulkanBackend::timestamp_query_set` — cheap to clone,
        // built once for the model's lifetime). Single-sequence-only: see
        // `record_one_sequence_decode`'s own doc comment for why a batched
        // decode step's own timing isn't captured this same way (yet).
        let timestamps = vulkan
            .gpu_timestamps()
            .then(|| vulkan.timestamp_query_set(self.layers.len()));
        if let Some(t) = &timestamps {
            encoder.write_timestamp(t, 0);
        }
        // Per-dispatch stamps (`ORANGU_GPU_TIMESTAMPS=ops`) — inert otherwise.
        vulkan.begin_op_step(&mut encoder);

        let (logits_buf, logits_offset) = self.record_one_sequence_decode(
            vulkan,
            &mut encoder,
            cache,
            token,
            start_pos,
            x,
            slot_id + 1,
            timestamps.as_ref(),
            0..self.layers.len(),
            true,
            None,
        );

        if let Some(t) = &timestamps {
            encoder.write_timestamp(t, (2 + self.layers.len()) as u32);
            vulkan.finish_timestamps(&mut encoder);
        }
        // The per-dispatch stamps are closed by the caller
        // (`VulkanBackend::finish_op_step`), which may still record the
        // sampling dispatch after this returns.
        Ok((encoder, logits_buf, logits_offset))
    }

    /// One sequence's whole decode step — PLE projection, every layer,
    /// `output_norm`, `lm_head` — recorded into the caller's own `encoder`
    /// (does **not** create or submit one) at `batch_slot`, returning the
    /// GPU buffer holding this sequence's own `[n_vocab]` logits. The
    /// recording half of [`Self::record_decode_forward`] (`batch_slot ==
    /// this request's own `SlotGuard::id() + 1`; a shared constant here
    /// would let two `slots > 1` requests decoding concurrently corrupt
    /// each other's cached GPU buffers) (one
    /// call per sequence in the batch, all sharing *one* encoder/submission
    /// — see that method's own doc comment for why `batch_slot` has to
    /// differ per sequence at all, not just per caller). `timestamps`, unlike
    /// `record_decode_forward`'s own copy, is only ever threaded through
    /// from the single-sequence caller (`Some` there iff `ORANGU_GPU_
    /// TIMESTAMPS=1`): `timestamp_query_set`'s own `wgpu::QuerySet` is sized
    /// for exactly one sequence's `n_layer + 3` boundary points, with no
    /// batch dimension, and a shared query set written from *M*
    /// concurrently-
    /// recorded sequences' worth of `write_timestamp` calls into the same
    /// fixed slots would just overwrite each other's timings, not add a
    /// useful per-sequence
    /// breakdown — a real per-sequence batched-decode timing breakdown
    /// would need its own, wider query set, not implemented here.
    #[allow(clippy::too_many_arguments)]
    /// The device holding the KV cache layer `il` attends over: its own for
    /// a KV-owning layer, the donor's for a layer that shares one
    /// (`GemmaLayer::kv_donor`).
    /// The backend a pass of `n_tokens` runs on: the prompt backend for a
    /// multi-token pass of one sequence when the load-time probe chose one,
    /// the model's own otherwise.
    /// `device_rows`: the cache holds rows the fused decode chain wrote to
    /// the device alone, which a pass on the prompts backend would read as
    /// holes — a draft verified after decode steps keeps to the device.
    fn pass_backend(&self, n_tokens: usize, batch: bool, device_rows: bool) -> &Arc<dyn Backend> {
        match &self.prefill_backend {
            Some(prompts) if n_tokens > 1 && !batch && !device_rows => prompts,
            _ => &self.backend,
        }
    }

    fn kv_device(&self, il: usize) -> usize {
        self.layers[self.layers[il].kv_donor].wo.device()
    }

    /// Whether layer `il`'s attention can run on the device its weights are
    /// on. False for a KV-sharing layer whose donor was placed elsewhere by
    /// a split: the donor's cache mirror belongs to that other device (each
    /// device is its own `wgpu` instance, so a buffer of one is unknown to
    /// the other — binding it was a panic mid-prefill, not a wrong answer),
    /// and its rows written by the fused decode chain exist nowhere else.
    /// Such a layer takes the step-by-step path and runs its attention on
    /// [`Self::kv_device`].
    fn attention_on_own_device(&self, il: usize) -> bool {
        self.kv_device(il) == self.layers[il].wo.device()
    }

    /// The fused per-layer decode chain on a model whose layers live on
    /// more than one device: one encoder per run of consecutive layers
    /// sharing a device, with the hidden state crossing to host memory in
    /// between. See `LlamaModel::record_split_decode`, which this mirrors.
    ///
    /// **Declines when this model has per-layer embeddings.** PLE is
    /// projected once from the token embedding into a `[n_layer,
    /// per_layer]` buffer that every layer reads a slice of, and that
    /// buffer belongs to one device. Recomputing it per run would be
    /// correct and is the way to lift this; until then a gemma-3n split
    /// takes the step-by-step path. gemma-4 has `per_layer == 0` and is
    /// unaffected.
    fn record_split_decode(
        &self,
        cache: &mut KvCache,
        token: u32,
        start_pos: usize,
        x: &[f32],
        slot_id: usize,
    ) -> Option<Vec<f32>> {
        if self.n_embd_per_layer > 0 {
            return None;
        }
        // A layer whose cache lives on another device cannot join its own
        // device's chain (`Self::attention_on_own_device`); it runs step by
        // step like a host layer, with its attention on the cache's device.
        let runs = super::decode_runs_with_host_of(
            self.backend.as_ref(),
            self.layers.iter().enumerate().map(|(il, layer)| {
                self.attention_on_own_device(il)
                    .then_some(layer.wo.device())
            }),
        )?;
        if runs.len() < 2 || runs.iter().all(|(device, _)| device.is_none()) {
            return None;
        }
        let tail_device = self.output_weight.device();

        let mut hidden = x.to_vec();
        for (index, (device, layers)) in runs.iter().enumerate() {
            // A run of layers on the host: the step-by-step loop over just
            // those layers, and the residual handed on.
            let Some(device) = *device else {
                hidden = self
                    .run_layers(
                        Some(&mut *cache),
                        None,
                        &hidden,
                        std::slice::from_ref(&token),
                        start_pos,
                        true,
                        layers.clone(),
                        // The per-layer inputs come from the token's
                        // embedding, not from the residual a run past the
                        // first enters with.
                        Some(x),
                    )
                    .ok()?;
                continue;
            };
            let vulkan = self.backend.as_wgpu_on(device)?;
            let with_tail = index + 1 == runs.len() && device == tail_device;
            let mut encoder = vulkan.new_encoder("orangu-server gemma decode run");
            let (buf, offset) = self.record_one_sequence_decode(
                vulkan,
                &mut encoder,
                cache,
                token,
                start_pos,
                &hidden,
                slot_id + 1,
                // Timestamp query sets belong to one device, so a
                // multi-run decode has nothing coherent to write into.
                None,
                layers.clone(),
                with_tail,
                None,
            );
            if with_tail {
                return Some(vulkan.submit_and_readback_for(
                    encoder,
                    &self.output_weight,
                    slot_id + 1,
                ));
            }
            hidden = vulkan.submit_and_read_at(encoder, &buf, offset, self.config.n_embd);
        }

        // The last layers were not on the vocab projection's device.
        let vulkan = self.backend.as_wgpu_on(tail_device)?;
        let mut encoder = vulkan.new_encoder("orangu-server gemma decode tail");
        let normed = vulkan.record_output_norm(
            &mut encoder,
            crate::engine::backend::vulkan::GpuInput::Cpu(&hidden),
            &self.output_norm,
            self.rms_eps(),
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

    #[allow(clippy::too_many_arguments)]
    fn record_one_sequence_decode(
        &self,
        vulkan: &VulkanBackend,
        encoder: &mut wgpu::CommandEncoder,
        cache: &mut KvCache,
        token: u32,
        start_pos: usize,
        x: &[f32],
        batch_slot: usize,
        timestamps: Option<&wgpu::QuerySet>,
        layers: std::ops::Range<usize>,
        with_tail: bool,
        embd: Option<&[f32]>,
    ) -> (wgpu::Buffer, u64) {
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();
        let per_layer = self.n_embd_per_layer;
        // `ORANGU_SKIP_PLE=1` is a **reduce-work diagnostic** (WRONG output —
        // gemma-3n needs PLE): skips the per-token PLE projection *and* every
        // layer's PLE sub-chain (ple_gate matmul + gelu + mul + ple_proj matmul
        // + norm), so the throughput delta vs default isolates PLE's
        // recoverable cost. Not a correctness knob.
        // `layers.start == 0` as well: PLE projects the *token embedding*,
        // and a later run's `x` is a mid-model hidden state. A split model
        // declines the whole chain when it has PLE (see
        // `Self::record_split_decode`), so this only ever guards the case
        // that cannot arise — cheaply, and in the one place a future
        // per-run PLE would have to change.
        //
        // A range that starts later can still have its per-layer inputs,
        // from the token's own embedding passed as `embd` — what a worker's
        // share of the model does (`ModelForward::forward_layers`).
        let has_ple = per_layer > 0
            && (layers.start == 0 || embd.is_some())
            && (!crate::engine::env::flag_on("ORANGU_SKIP_PLE"));

        let ple_buf = if has_ple {
            let gathered = self.gather_per_layer_tok_embd(&[token], 1);
            Some(
                vulkan.record_ple_projection(
                    encoder,
                    crate::engine::backend::vulkan::PleProjectionInput {
                        x: GpuInput::Cpu(embd.unwrap_or(x)),
                        proj_w: self
                            .per_layer_model_proj
                            .as_ref()
                            .expect("has_ple implies per_layer_model_proj is Some"),
                        proj_norm: self
                            .per_layer_proj_norm
                            .as_ref()
                            .expect("has_ple implies per_layer_proj_norm is Some"),
                        gathered: &gathered,
                        n_layer: self.layers.len(),
                        per_layer,
                        eps,
                    },
                    batch_slot,
                ),
            )
        } else {
            None
        };
        if let Some(t) = timestamps {
            encoder.write_timestamp(t, 1);
        }

        // Number of `queue.submit()` calls the layer loop is split across
        // this decode step (`ORANGU_DECODE_CHUNKS`). `1` submits the whole
        // token once; `> 1` submits the first `chunks - 1` groups of layers
        // as soon as they're recorded (`VulkanBackend::submit_intermediate`),
        // so the GPU starts executing early chunks while the CPU is still
        // recording and paying `wgpu-core`'s per-submission validation cost
        // for the later ones — overlapping the CPU submission cost with GPU
        // execution instead of serialising it in front of one end-of-token
        // submit.
        let n_layers = self.layers.len();
        let chunk_ends = super::decode_chunk_ends(n_layers);

        let mut prev_buf: Option<(wgpu::Buffer, u64)> = None;
        // One compute pass per chunk, not per layer: nothing between two
        // layers of a chunk needs the encoder (the per-layer rows are already
        // on the device), and a pass boundary is a few microseconds of device
        // time the layer's first dispatch used to carry. The cursor is
        // dropped before a chunk's encoder is submitted and rebuilt on the
        // fresh one.
        let mut cursor = PassCursor::new(encoder);
        for il in layers.clone() {
            let layer = &self.layers[il];
            let head_dim = layer.head_dim;
            // Proportional RoPE (a learned per-frequency divisor) only
            // applies to full-attention layers, matching gemma4.cpp's
            // `if (!hparams.is_swa(il)) { freq_factors = ...rope_freqs; }`.
            let freq_factors = (!layer.is_swa)
                .then_some(self.rope_freqs.as_deref())
                .flatten();
            let cache_index = layer.kv_donor;
            let pos = start_pos;
            let window_start = if layer.is_swa && self.n_swa > 0 {
                pos.saturating_sub(self.n_swa - 1)
            } else {
                0
            };
            // Raw-replay capture: SWA layers carry their window size so the
            // replay recomputes `n_pos`/`window_start` each token (see
            // `FusedAttnInput::window`); full-attention layers pass `None`.
            let window = (layer.is_swa && self.n_swa > 0).then_some(self.n_swa as u32);
            let kv = layer.has_kv.then(|| FusedAttnProjection {
                wk: layer
                    .wk
                    .as_ref()
                    .expect("layer has_kv but no attn_k.weight"),
                // gemma 3 and 4 have a per-head K norm and gemma 2 does
                // not, so `has_kv` does not imply one. gemma has no
                // projection biases.
                k_bias: None,
                v_bias: None,
                k_norm: layer.attn_k_norm.as_deref(),
                wv: layer.wv.as_ref(),
            });
            // `il`'s per-layer-embedding slice, read straight out of
            // `ple_buf` (`VulkanBackend::record_ple_projection`'s
            // `[n_layer, per_layer]` output) at a `GpuInput` offset —
            // no copy, no per-token CPU slicing. Only valid at `n_tokens
            // == 1`, which every caller of this method already guarantees.
            // The step-by-step CPU path (`Self::forward`'s `else` branch)
            // needs a *different* slice per token, so it re-derives its
            // own per-`t` CPU slice inside its own loop instead of reusing
            // this.
            let ple = if let (Some(ple_buf), Some(gate_w), Some(proj_w), Some(post_norm)) = (
                &ple_buf,
                &layer.per_layer_inp_gate,
                &layer.per_layer_proj,
                &layer.per_layer_post_norm,
            ) {
                Some(FusedPle {
                    gate_w,
                    proj_w,
                    post_norm,
                    per_layer_slice: GpuInput::Gpu(ple_buf, il * per_layer),
                    per_layer_dim: per_layer,
                })
            } else {
                None
            };

            let x_input = match &prev_buf {
                Some((buf, offset)) => GpuInput::Gpu(buf, (*offset / 4) as usize),
                None => GpuInput::Cpu(x),
            };
            let ffn_gate_up = super::ffn_gate_up_pair(&layer.ffn_gate, &layer.ffn_up);
            let out = vulkan.record_fused_layer(
                &mut cursor,
                FusedLayerInput {
                    stop_at_ffn_norm: false,
                    q_bias: None,
                    normalize_v: self.normalize_v,
                    // gemma is NEOX with GEGLU, which is what this chain
                    // assumed before either became a parameter.
                    pairing: crate::engine::tensor::RopeLayout::Neox,
                    activation: crate::engine::backend::vulkan::FfnActivation::Geglu,
                    x: x_input,
                    attn_norm: &layer.attn_norm,
                    wq: &layer.wq,
                    q_norm: layer.attn_q_norm.as_deref(),
                    kv,
                    n_head: self.n_head,
                    n_head_kv: layer.n_head_kv,
                    head_dim,
                    rope_dim: layer.rope_dim,
                    rope_freq_base: layer.rope_freq_base,
                    // gemma sets no RoPE scaling of any kind — its long-context
                    // handling is the SWA/full alternation plus `rope_freqs`,
                    // both already carried above.
                    yarn: crate::engine::backend::vulkan::RopeYarn::IDENTITY,
                    freq_factors,
                    eps,
                    pos,
                    window_start,
                    window,
                    scale: self.attention_scale,
                    cache: &mut cache.layers[cache_index],
                    wo: &layer.wo,
                    attn_post_norm: layer.attn_post_norm.as_deref(),
                    ffn_norm: &layer.ffn_norm,
                    ffn_gate: Some(&layer.ffn_gate),
                    ffn_up: Some(&layer.ffn_up),
                    ffn_gate_up: ffn_gate_up.as_ref(),
                    ffn_down: Some(&layer.ffn_down),
                    ffn_post_norm: layer.ffn_post_norm.as_deref(),
                    ple,
                    layer_output_scale: layer.layer_output_scale,
                    attn_gate: None,
                    post_norm_eps: None,
                    batch_slot,
                    // Per-op timestamp bracket for this layer's attention
                    // dispatch: two slots per layer past the existing
                    // `n_layers + 3` per-layer slots (see
                    // `VulkanBackend::timestamp_query_set`/`report_timestamps`).
                    attn_ts: timestamps.map(|t| (t, (n_layers + 3 + 2 * il) as u32)),
                },
            );
            prev_buf = Some(out);
            if let Some(t) = timestamps {
                cursor.encoder().write_timestamp(t, (2 + il) as u32);
            }
            // Chunk boundary: submit everything recorded so far (including
            // this layer's end-of-layer timestamp, which is why the flush
            // follows the `write_timestamp` above) and continue recording
            // the next chunk into a fresh encoder. The already-submitted
            // work is now executing on the GPU. Skipped for the final layer
            // — its chunk carries `output_norm`/`lm_head` (and, on the
            // sampling path, argmax) and is returned unsubmitted so the
            // caller owns the terminal submit + readback. Timestamp writes
            // span the fresh encoders and are resolved once, on the final
            // one (`finish_timestamps`); every intermediate encoder is
            // submitted before that resolve executes, so the whole query set
            // is populated by then.
            if il + 1 < layers.end && chunk_ends.contains(&(il + 1)) {
                drop(cursor);
                let finished =
                    std::mem::replace(encoder, vulkan.new_encoder("orangu-server decode chunk"));
                let t = std::time::Instant::now();
                vulkan.submit_intermediate(finished);
                if std::env::var_os("ORANGU_CPU_TIMESTAMPS").is_some() {
                    eprintln!(
                        "orangu-server: [cpu-trace]   chunk ending at layer {il} submitted (submit call {:.3}ms)",
                        t.elapsed().as_secs_f64() * 1000.0
                    );
                }
                cursor = PassCursor::new(encoder);
            }
        }
        drop(cursor);
        let (last_buf, last_offset) =
            prev_buf.expect("a gemma4 model always has at least one layer");
        if !with_tail {
            // This run's hidden state, for the caller to read back and hand
            // to the next device.
            return (last_buf, last_offset);
        }
        let normed_buf = vulkan.record_output_norm(
            encoder,
            GpuInput::Gpu(&last_buf, (last_offset / 4) as usize),
            &self.output_norm,
            eps,
            n_embd,
        );
        vulkan.record_full_matmul(
            encoder,
            GpuInput::Gpu(&normed_buf, 0),
            &self.output_weight,
            batch_slot,
        )
    }

    /// The CPU-orchestrated core of a Gemma forward pass — every layer,
    /// returning the pre-`output_norm` hidden state for every token
    /// (`[n_tokens, n_embd]`). Shared by [`ModelForward::forward`]'s own
    /// prefill/CPU-backend `else` branch (which then takes just the last
    /// token, norms it, and projects to vocab logits) and
    /// [`ModelForward::forward_hidden_states`] (which norms and returns
    /// *every* token, no logits projection) — mirrors `engine::arch::llama`'s
    /// `LlamaModel::run_layers` split for the same reason.
    ///
    /// `x0` is the caller's already-computed, already-`sqrt(n_embd)`-scaled
    /// embedding for every token in `tokens` (shared prep work `forward`'s
    /// top already does for its own GPU-branch use, so it isn't recomputed
    /// here); this method clones it into its own working copy since every
    /// layer mutates the residual stream in place.
    fn run_layers_cpu(
        &self,
        cache: &mut KvCache,
        x0: &[f32],
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        self.run_layers(
            Some(cache),
            None,
            x0,
            tokens,
            start_pos,
            true,
            0..self.layers.len(),
            None,
        )
    }

    /// [`Self::run_layers_cpu`], or — with `batch` — one decode step of
    /// several sequences: `tokens[i]` is `batch[i]`'s next token at its own
    /// position into its own cache, and the layers run over the rows as one
    /// batch everywhere but attention, which each sequence takes on its own
    /// (`VulkanBackend::fused_attention_decode_batch`). A batch needs the
    /// device-resident chains for every layer; where one declines, this
    /// fails and the caller steps the sequences one by one.
    ///
    /// `want_x`: whether the caller reads the returned residual. A prompt
    /// chunk whose logits nobody needs does not, and then the rows the
    /// device holds at the end are left there — no readback, and the one
    /// wait of the chunk is the K/V fill's.
    ///
    /// `layers` is the range this call runs — every layer for a whole
    /// pass, or the host tier's run of a split decode whose device runs
    /// are recorded as chains (`Self::record_split_decode`), with `x0` the
    /// residual as the run before it left it.
    ///
    /// `embd`: the chunk's scaled token embeddings, which the per-layer
    /// inputs are computed from — `None` when `x0` is them, which it is for
    /// a pass that starts at layer 0. A pass that starts further in (a
    /// worker's share of the model, `ModelForward::forward_layers`) enters
    /// with a residual instead, and passes the embeddings separately.
    #[allow(clippy::too_many_arguments)]
    fn run_layers(
        &self,
        one: Option<&mut KvCache>,
        batch: Option<&mut [crate::engine::arch::DecodeRow<'_>]>,
        x0: &[f32],
        tokens: &[u32],
        start_pos: usize,
        want_x: bool,
        layers: std::ops::Range<usize>,
        embd: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        self.run_layers_to(
            one,
            batch,
            &[],
            x0,
            tokens,
            start_pos,
            want_x,
            layers,
            embd,
            None,
            None,
        )
    }

    /// [`Self::run_layers`], and with `device_out` a residual that ends the
    /// pass on the device stays there: its buffer lands in `device_out`
    /// (`[n_tokens, n_embd]` from its start) and the returned rows are
    /// stale. One that ends on the host is returned as usual, and
    /// `device_out` stays `None`.
    ///
    /// `widths`: with `batch`, how many of `tokens` each row takes, in row
    /// order — empty for one each. The one-token rows come first; a wider
    /// row verifies a draft, its tokens from its own position, and its
    /// attention runs as a prompt's does, over its own tokens.
    ///
    /// `taps`: filled with every position's inputs to the layers
    /// [`Self::state_taps`] names, `[n_tokens, n_taps * n_embd]` — the state
    /// rows a DFlash head reads.
    #[allow(clippy::too_many_arguments)]
    fn run_layers_to(
        &self,
        mut one: Option<&mut KvCache>,
        mut batch: Option<&mut [crate::engine::arch::DecodeRow<'_>]>,
        widths: &[usize],
        x0: &[f32],
        tokens: &[u32],
        start_pos: usize,
        want_x: bool,
        layers: std::ops::Range<usize>,
        embd: Option<&[f32]>,
        device_out: Option<&mut Option<wgpu::Buffer>>,
        mut taps: Option<&mut Vec<f32>>,
    ) -> Result<Vec<f32>> {
        let embd = embd.unwrap_or(x0);
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();
        let mut x = x0.to_vec();
        // Where this pass runs: a prompt goes to the backend the load-time
        // probe picked for prompts (`Self::prefill_backend`), everything
        // else — a decode step, a decode batch, a pass over rows only the
        // device holds — to the model's own.
        let device_rows = one
            .as_deref()
            .is_some_and(|cache| cache.layers.iter().any(|l| l.has_device_only_rows()));
        let backend = self.pass_backend(n_tokens, batch.is_some(), device_rows);
        // The chunk's host phases, for `ORANGU_CPU_TIMESTAMPS`: what the
        // host does before its chains are recorded, the recording itself,
        // the submission, and what it waits for afterwards. A device idle
        // between chunks is one of these.
        let phase_clock = (n_tokens > 1 && cpu_timestamps()).then(std::time::Instant::now);
        let mut phases: Vec<(&str, f64)> = Vec::new();
        let phase = |name: &'static str, phases: &mut Vec<(&str, f64)>| {
            if let Some(t) = phase_clock {
                phases.push((name, t.elapsed().as_secs_f64() * 1000.0));
            }
        };
        // A pass that ended early must not leave a prediction behind for the
        // next one to be credited with.
        crate::engine::route_ahead::reset();
        // Nor K/V positions it counted and never brought home.
        if let Some(cache) = one.as_deref_mut() {
            cache.discard_pending_rows();
            // Attention can read a shared cache whose donor sits on another
            // device. Restore each missing prefix on the donor's device before
            // either fused attention or its host fallback appends rows.
            for il in layers.clone() {
                let donor = self.layers[il].kv_donor;
                let layer = &mut cache.layers[donor];
                if layer.has_unstaged_device_rows() {
                    let vulkan = backend
                        .as_wgpu_on(self.kv_device(il))
                        .context("Gemma K/V rows have no device backend")?;
                    anyhow::ensure!(
                        vulkan.prepare_kv_for_host_append(std::slice::from_mut(layer)),
                        "cannot restore Gemma K/V rows for cache layer {donor}"
                    );
                }
            }
        }
        // K/V rows the attention chains leave in flight this chunk, per
        // layer cache, in one stage sized for every KV-owning layer's rows —
        // filled once, below, instead of waited for per layer.
        let mut pending_kv: Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)> =
            Vec::new();
        let mut kv_stage = backend
            .as_wgpu()
            .filter(|_| one.is_some() && !prefill_kv_wait())
            .and_then(|v| {
                let bytes: usize = self
                    .layers
                    .iter()
                    .filter(|l| l.has_kv)
                    .filter_map(|l| l.wk.as_ref())
                    .map(|wk| n_tokens * wk.out_dim * 2 * 4)
                    .sum();
                v.kv_readback_stage(bytes as u64)
            });
        // A batch's verifying rows: each a stage of its own for its K/V rows,
        // filled after the pass as a prompt chunk's are.
        let n_dec = widths.iter().take_while(|&&w| w == 1).count();
        let mut verify_stages: Vec<crate::engine::backend::vulkan::KvReadbackStage> = Vec::new();
        let mut verify_pending: Vec<
            Vec<(usize, Vec<crate::engine::backend::vulkan::PendingKvRows>)>,
        > = Vec::new();
        if let (Some(rows), false) = (batch.as_deref_mut(), widths.is_empty()) {
            anyhow::ensure!(
                widths.len() == rows.len() && widths.iter().sum::<usize>() == n_tokens,
                "one width per row, summing to the pass"
            );
            anyhow::ensure!(
                widths[n_dec..].iter().all(|&w| w > 1),
                "the one-token rows of a batch come first"
            );
            let vulkan = backend
                .as_wgpu()
                .context("a batched verify needs the device")?;
            for (row, &w) in rows[n_dec..].iter_mut().zip(&widths[n_dec..]) {
                row.cache.discard_pending_rows();
                anyhow::ensure!(
                    vulkan.prepare_kv_for_host_append(&mut row.cache.layers),
                    "cannot restore Gemma K/V rows for a batched verify"
                );
                let bytes: usize = self
                    .layers
                    .iter()
                    .filter(|l| l.has_kv)
                    .filter_map(|l| l.wk.as_ref())
                    .map(|wk| w * wk.out_dim * 2 * 4)
                    .sum();
                verify_stages.push(
                    vulkan
                        .kv_readback_stage(bytes as u64)
                        .context("no K/V readback stage for a verifying row")?,
                );
                verify_pending.push(Vec::new());
            }
        }

        // Hoisted scratch, refilled (clear + extend/resize) each layer
        // rather than freshly allocated — the prefill's dominant CPU cost was
        // allocating and first-touching several ~n_tokens×n_embd clones per
        // layer (malloc + page-fault memset). After the first layer these
        // allocate nothing.
        let mut normed: Vec<f32> = Vec::with_capacity(x.len());
        let mut ffn_normed: Vec<f32> = Vec::with_capacity(x.len());
        let mut attn_out: Vec<f32> = Vec::new();

        let per_layer = self.n_embd_per_layer;
        let has_ple = per_layer > 0;
        phase("stage", &mut phases);
        // The per-layer-embedding inputs: on the device, as one GEMM and one
        // dispatch recorded ahead of the first layer's chain, when the chunk
        // runs its chains there; on the host otherwise. The device form is
        // layer-major, so each layer's stage takes its operand as a slice
        // of the buffer; a layer that has to land on the host (or a device
        // that declines) reads the host form, computed on demand.
        let inp_per_layer_dev = if has_ple
            && self.per_layer_tok_embd.is_some()
            && prefill_stream_ple_inputs()
            && backend
                .as_wgpu()
                .is_some_and(|v| v.prefill_fused_attention_enabled())
            && self.layers.iter().all(|l| l.moe.is_none())
        {
            let (Some(proj_w), Some(proj_norm), Some(v)) = (
                self.per_layer_model_proj.as_ref(),
                self.per_layer_proj_norm.as_ref(),
                backend.as_wgpu(),
            ) else {
                unreachable!("a per-layer-embedding model loads its projection and norm")
            };
            let gathered = self.gather_per_layer_tok_embd(tokens, n_tokens);
            v.ple_inputs_prefill(
                embd,
                n_tokens,
                proj_w,
                proj_norm,
                &gathered,
                self.layers.len(),
                per_layer,
                self.rms_eps(),
            )
        } else {
            None
        };
        let mut inp_per_layer = if has_ple && inp_per_layer_dev.is_none() {
            Some(self.compute_per_layer_inputs(backend.as_ref(), embd, tokens, n_tokens))
        } else {
            None
        };
        // The chunk's scaled embeddings, kept only while the inputs live on
        // the device: a layer that lands on the host after that needs the
        // host form computed from *these*, not from the residual `x` has
        // become by then.
        let x_embd: Option<Vec<f32>> = inp_per_layer_dev.is_some().then(|| embd.to_vec());
        let host_inputs = |inp: &mut Option<Vec<f32>>| {
            if inp.is_none() {
                let embd = x_embd
                    .as_deref()
                    .expect("kept while the device holds the inputs");
                *inp =
                    Some(self.compute_per_layer_inputs(backend.as_ref(), embd, tokens, n_tokens));
            }
        };
        // Whether the model has per-layer inputs at all, wherever they are.
        let ple_inputs_present = has_ple;
        phase("ple", &mut phases);

        // CPU-side wall-clock around each GPU submission this
        // (CPU-orchestrated) prefill path makes — unlike the fused decode
        // path, there's no single encoder/timestamp-query-set to instrument
        // here, but every `Backend::matmul`/`matmul_batch` call already
        // blocks (`device.poll(wait_indefinitely)`) until its own GPU work
        // finishes, so timing around the call is an accurate proxy for
        // that submission's own GPU time. Opt in with
        // `ORANGU_PREFILL_TRACE=1`; off by default (`eprintln!` per
        // submission is real overhead at high layer/token counts).
        let prefill_trace = submission_trace();
        // The per-dispatch device breakdown (`ORANGU_GPU_TIMESTAMPS=ops`)
        // across every chain this pass submits — reported once at the end.
        if let Some(vulkan) = backend.as_wgpu() {
            vulkan.begin_op_span();
        }

        // Projection outputs, grown once and reused by every layer — see
        // `Backend::matmul_into`.
        let mut attn_proj: Vec<f32> = Vec::new();
        let mut ffn_out: Vec<f32> = Vec::new();
        let mut gate_up_scratch: Vec<Vec<f32>> = Vec::new();
        let mut pl_gate: Vec<f32> = Vec::new();
        let mut pl_proj: Vec<f32> = Vec::new();

        // The residual stream stays on the device across dense layers: the
        // attention chain norms it there, the post-attention chain leaves its
        // result there, and the per-layer-embedding chain adds its own and
        // hands the next layer its input — three submissions a layer and no
        // wait between them, where every chain used to bring `x` home and the
        // next took it back. `x_dev` is the current layer's input when it is
        // on the device; `x` is stale then, and `land` brings it back for
        // any layer that has to run on the host (or for the chunk's return).
        // The buffers hold whole tiles past `n_tokens` because a striped chain
        // writes its padded tail rows.
        let mut x_dev: Option<wgpu::Buffer> = None;
        let device_rows = crate::engine::backend::vulkan::prefill_rows_capacity(n_tokens);
        let mut stream_bufs: Option<[wgpu::Buffer; 2]> = backend
            .as_wgpu()
            .filter(|v| v.prefill_fused_attention_enabled())
            .map(|v| std::array::from_fn(|_| v.prefill_rows_buffer(device_rows * n_embd)));
        let land = |x: &mut Vec<f32>, x_dev: &mut Option<wgpu::Buffer>| {
            if let (Some(b), Some(v)) = (x_dev.take(), backend.as_wgpu()) {
                *x = v.readback_rows(&b, n_tokens * n_embd);
            }
        };
        // A batch starts on the device: its attention stage norms the rows
        // there, and nothing of it runs on the host. So does a dense
        // prefill chunk: with `x` on the host, the first layer's attention
        // chain was the one chain that read its result back, and that wait
        // is for the *latest* submission — the previous chunk — so the
        // rest of this chunk was recorded with the device idle once the
        // parked K/V readback stopped waiting for it (`fill_deferred_kv_rows`).
        let starts_on_device = batch.is_some()
            || (n_tokens > 1
                && one.is_some()
                && kv_stage.is_some()
                && self.layers.iter().all(|l| l.moe.is_none()));
        if starts_on_device {
            match (&stream_bufs, backend.as_wgpu()) {
                (Some(bufs), Some(v)) => {
                    v.upload_rows(&bufs[0], &x);
                    x_dev = Some(bufs[0].clone());
                }
                _ if batch.is_some() => {
                    anyhow::bail!("a batched decode step needs the device-resident chains")
                }
                _ => {}
            }
        }
        // How many layers' chains go into one submission while the stream is
        // on the device. Each submission costs the host about a millisecond
        // of driver validation and idles the device for about as long, and a
        // layer used to make three of them. `ORANGU_PREFILL_LAYERS_PER_SUBMIT`
        // (0: one submission per layer's chain, the structure this replaced).
        let layers_per_submit = prefill_layers_per_submit();
        let mut group_layers = 0usize;
        // A picture's rows, chunk-relative `[start, end)`, on a model whose
        // sliding-window layers read a picture both ways.
        let pictures = if one.is_some() && self.pictures_see_both_ways() {
            picture_runs(tokens)
        } else {
            Vec::new()
        };

        for (il, layer) in self
            .layers
            .iter()
            .enumerate()
            .take(layers.end)
            .skip(layers.start)
        {
            // **The attention half of the layer, timed.** The mixture helper
            // this architecture calls already enters `Stage::FfnRouted` for
            // the routed experts, so the feed-forward half reports itself;
            // everything before it — the norms, the projections, the
            // attention itself and the residual — had no stage and landed
            // in `other`, which on the largest mixture here is half the
            // token. Opened as a guard rather than a scope because the
            // region ends mid-function, and closed before the FFN so the
            // two are siblings rather than one nested inside the other.
            let _attn =
                crate::engine::decode_stages::enter(crate::engine::decode_stages::Stage::Attn);
            let head_dim = layer.head_dim;
            let freq_factors = (!layer.is_swa)
                .then_some(self.rope_freqs.as_deref())
                .flatten();
            let cache_index = layer.kv_donor;

            // Whether this layer can be recorded end to end without the host:
            // dense, on the device, nothing capturing or borrowing its FFN.
            let ffn_on_npu = crate::npu_ffn::service().is_some_and(|npu| npu.has(il, n_tokens));
            let capturing = crate::engine::dump_ffn_dir().is_some();
            // A layer without a per-layer-embedding stage stays too: its
            // post-attention chain writes the layer's result (and applies
            // its output scale) straight into the other stream buffer.
            let has_ple_stage = layer.per_layer_inp_gate.is_some()
                && layer.per_layer_proj.is_some()
                && layer.per_layer_post_norm.is_some()
                && ple_inputs_present;
            let stays = stream_bufs.is_some()
                && layer.moe.is_none()
                && !ffn_on_npu
                && !capturing
                && (has_ple_stage || prefill_stream_dense())
                && backend.as_wgpu_on(layer.wo.device()).is_some();
            if let Some(rows) = taps.as_deref_mut()
                && let Some(k) = self
                    .state_taps
                    .get()
                    .and_then(|t| t.iter().position(|&l| l == il))
            {
                let n_taps = self.state_taps.get().map_or(0, Vec::len);
                let width = n_taps * n_embd;
                rows.resize(n_tokens * width, 0.0);
                let current = match (&x_dev, backend.as_wgpu()) {
                    (Some(b), Some(v)) => {
                        std::borrow::Cow::Owned(v.readback_rows(b, n_tokens * n_embd))
                    }
                    _ => std::borrow::Cow::Borrowed(&x[..]),
                };
                for (t, row) in current.chunks_exact(n_embd).take(n_tokens).enumerate() {
                    rows[t * width + k * n_embd..t * width + (k + 1) * n_embd].copy_from_slice(row);
                }
            }
            if !stays {
                land(&mut x, &mut x_dev);
            }
            if let (true, Some(v)) = (stays && layers_per_submit > 0, backend.as_wgpu()) {
                v.begin_prefill_group();
            }
            // This layer's device scratch, recycled from the last layer's
            // rather than allocated afresh — see `VulkanBackend::scratch_lease`.
            let _scratch_lease = backend
                .as_wgpu()
                .filter(|_| stays)
                .and_then(|v| v.scratch_lease());

            if x_dev.is_none() {
                normed.clear();
                normed.extend_from_slice(&x);
                tensor::rmsnorm_inplace(&mut normed, &layer.attn_norm, n_tokens, n_embd, eps);
            }

            let wk = layer.has_kv.then(|| {
                layer
                    .wk
                    .as_ref()
                    .context("layer has_kv but no attn_k.weight")
            });
            let wk = wk.transpose()?;
            let owns_v = layer.has_kv && layer.wv.is_some();

            // The whole pre-attention half in one submission, when the Vulkan
            // backend can take it: Q/K/V, the per-head norms, RoPE, the
            // KV-cache write and attention all stay in GPU memory, so the
            // projections' output never reaches the CPU and attention's Q is
            // never uploaded. `None` falls through to the step-by-step path
            // below, which stays the reference implementation the fused one is
            // cross-checked against
            // (`fused_attention_prefill_matches_the_unfused_sequence_*`).
            // Whether this layer's device half after attention runs as the
            // MoE head chain (`VulkanBackend::moe_head_rows`), which reads the
            // attention output on the device.
            let moe_head_takes_device_attn = layer.moe.is_some()
                && moe_head_enabled()
                && backend
                    .as_wgpu_on(layer.wo.device())
                    .is_some_and(|v| v.moe_head_serves(n_tokens, n_embd));
            let t_fused = Instant::now();
            // Set when attention left its result on the GPU, so the
            // post-attention chain can read it there instead of taking it
            // through host memory and back.
            let mut fused_attn_buf: Option<wgpu::Buffer> = None;
            let fused_attn = backend
                // This layer's card: a fused attention chain is per-layer
                // and needs no cross-layer state, so a split model keeps it
                // — unless the cache it reads is on another card.
                .as_wgpu_on(layer.wo.device())
                .filter(|_| self.attention_on_own_device(il))
                // The device kernels derive a causal window; a picture's
                // two-way one is the host's.
                .filter(|_| !(layer.is_swa && !pictures.is_empty()))
                .filter(|vulkan| vulkan.prefill_fused_attention_enabled())
                .and_then(|vulkan| {
                    let attn_input = crate::engine::backend::vulkan::FusedAttnPrefillInput {
                        q_bias: None,
                        // gemma is NEOX; `arch::llama`'s two NORM
                        // architectures pass their own.
                        pairing: crate::engine::tensor::RopeLayout::Neox,
                        normalize_v: self.normalize_v,
                        attn_gate: None,
                        normed: if x_dev.is_some() { &[] } else { &normed },
                        x_gpu: x_dev.as_ref().map(|b| (b, 0)),
                        attn_norm: x_dev.as_ref().map(|_| layer.attn_norm.as_slice()),
                        n_tokens,
                        start_pos,
                        wq: &layer.wq,
                        q_norm: layer.attn_q_norm.as_deref(),
                        kv: wk.map(|wk| crate::engine::backend::vulkan::FusedAttnPrefillKv {
                            k_bias: None,
                            v_bias: None,
                            wk,
                            k_norm: layer.attn_k_norm.as_deref(),
                            wv: owns_v.then(|| layer.wv.as_ref().unwrap()),
                        }),
                        n_head: self.n_head,
                        n_head_kv: layer.n_head_kv,
                        head_dim,
                        rope_dim: layer.rope_dim,
                        rope_freq_base: layer.rope_freq_base,
                        yarn: crate::engine::backend::vulkan::RopeYarn::IDENTITY,
                        freq_factors,
                        eps,
                        n_swa: if layer.is_swa { self.n_swa } else { 0 },
                        causal: self.causal,
                        scale: self.attention_scale,
                        // A dense layer hands the GPU buffer straight to
                        // `fused_post_attention_prefill`; a layer whose
                        // post-attention half runs on the host instead — a
                        // MoE layer (CPU-orchestrated FFN), a dense layer
                        // whose FFN the NPU holds, or a capturing run —
                        // needs attention's output on the host for its
                        // `wo` projection. With the MoE head chain that
                        // projection reads the device's copy.
                        want_attn_out_host: (layer.moe.is_some() || ffn_on_npu || capturing)
                            && !moe_head_takes_device_attn,
                    };
                    let gathered =
                        |attn_out_buf| crate::engine::backend::vulkan::FusedAttnPrefillOutput {
                            attn_out_buf,
                            attn_out: Vec::new(),
                            k_rows: Vec::new(),
                            v_rows: Vec::new(),
                        };
                    match (batch.as_deref_mut(), one.as_deref_mut()) {
                        // `slot_id + 1`, as `forward` passes its own
                        // `record_decode_forward`.
                        (Some(rows), _) if verify_stages.is_empty() => vulkan
                            .fused_attention_decode_batch(
                                &attn_input,
                                &layer.attn_norm,
                                rows,
                                cache_index,
                                1,
                            )
                            .map(gathered),
                        // With verifying rows: the one-token rows' attention
                        // as above, each verifying row's as a prompt's over
                        // its own tokens from its own position, and every
                        // row's output gathered for the one post-attention
                        // chain.
                        (Some(rows), _) => {
                            let (dec_rows, verify_rows) = rows.split_at_mut(n_dec);
                            let x_buf = x_dev.as_ref().expect("a batch starts on the device");
                            let q_dim = self.n_head * head_dim;
                            let decoded = if n_dec > 0 {
                                let input = crate::engine::backend::vulkan::FusedAttnPrefillInput {
                                    n_tokens: n_dec,
                                    ..attn_input
                                };
                                Some(vulkan.fused_attention_decode_batch(
                                    &input,
                                    &layer.attn_norm,
                                    dec_rows,
                                    cache_index,
                                    1,
                                )?)
                            } else {
                                None
                            };
                            let all = vulkan.prefill_rows_buffer(device_rows * q_dim);
                            if let Some(decoded) = &decoded {
                                vulkan.copy_rows(decoded, 0, &all, 0, n_dec * q_dim);
                            }
                            let mut at = n_dec;
                            for (j, row) in verify_rows.iter_mut().enumerate() {
                                let w = widths[n_dec + j];
                                let input = crate::engine::backend::vulkan::FusedAttnPrefillInput {
                                    x_gpu: Some((x_buf, (at * n_embd * 4) as u64)),
                                    n_tokens: w,
                                    start_pos: row.pos,
                                    ..attn_input
                                };
                                let (out, pending) = vulkan.fused_attention_prefill_deferred(
                                    input,
                                    &mut row.cache.layers[cache_index],
                                    &mut verify_stages[j],
                                )?;
                                if !pending.is_empty() {
                                    verify_pending[j].push((cache_index, pending));
                                }
                                vulkan.copy_rows(&out.attn_out_buf, 0, &all, at * q_dim, w * q_dim);
                                at += w;
                            }
                            Some(gathered(all))
                        }
                        // On the device-resident stream the chain does not
                        // wait for its K/V rows; they are filled at the end
                        // of the chunk (`fill_kv_rows`).
                        // Or when the MoE head chain will take the
                        // attention output from the device: then nothing
                        // on the host needs it either, and the chain need
                        // not be waited for.
                        (None, Some(cache))
                            if (x_dev.is_some() || moe_head_takes_device_attn)
                                && kv_stage.is_some() =>
                        {
                            vulkan
                                .fused_attention_prefill_deferred(
                                    attn_input,
                                    &mut cache.layers[cache_index],
                                    kv_stage.as_mut().expect("checked just above"),
                                )
                                .map(|(out, pending)| {
                                    if !pending.is_empty() {
                                        pending_kv.push((cache_index, pending));
                                    }
                                    out
                                })
                        }
                        (None, Some(cache)) => vulkan
                            .fused_attention_prefill(attn_input, &mut cache.layers[cache_index]),
                        (None, None) => unreachable!("one of the two is always given"),
                    }
                });
            if batch.is_some() && fused_attn.is_none() {
                anyhow::bail!("this layer cannot take a batched decode step");
            }
            if let Some(out) = fused_attn {
                // The recorder has already committed each stripe's K/V into the
                // cache (it has to — a later stripe's attention reads them), so
                // there is nothing to commit here.
                attn_out = out.attn_out;
                fused_attn_buf = Some(out.attn_out_buf);
                if prefill_trace {
                    eprintln!(
                        "orangu-server: [prefill-trace] layer {il} fused_attention \
                         n_tokens={n_tokens}: {:.1}ms",
                        t_fused.elapsed().as_secs_f64() * 1000.0
                    );
                }
            } else {
                // The fused chain declined: back to the host for this layer,
                // on the one sequence there is (a batch bailed above).
                let cache = one
                    .as_deref_mut()
                    .expect("the host path runs a single sequence");
                land(&mut x, &mut x_dev);
                if normed.len() != n_tokens * n_embd {
                    normed.clear();
                    normed.extend_from_slice(&x);
                    tensor::rmsnorm_inplace(&mut normed, &layer.attn_norm, n_tokens, n_embd, eps);
                }
                let mut ops = vec![MatmulOp {
                    x: &normed,
                    n_tokens,
                    w: &layer.wq,
                }];
                if let Some(wk) = wk {
                    ops.push(MatmulOp {
                        x: &normed,
                        n_tokens,
                        w: wk,
                    });
                }
                if owns_v {
                    ops.push(MatmulOp {
                        x: &normed,
                        n_tokens,
                        w: layer.wv.as_ref().unwrap(),
                    });
                }
                let t0 = Instant::now();
                let mut results = backend.matmul_batch(&ops).into_iter();
                if prefill_trace {
                    eprintln!(
                        "orangu-server: [prefill-trace] layer {il} qkv_matmul_batch \
                         n_tokens={n_tokens}: {:.1}ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                let mut q = results.next().unwrap();
                if let Some(q_norm) = &layer.attn_q_norm {
                    tensor::rmsnorm_inplace(&mut q, q_norm, n_tokens * self.n_head, head_dim, eps);
                }
                // Each token's RoPE touches only its own row and depends only on
                // its own position, so this parallelises across tokens exactly the
                // way the attention loop below does — and at prefill widths it is
                // a real share of the per-layer CPU time, not a rounding error.
                let n_head = self.n_head;
                q.par_chunks_mut(n_head * head_dim)
                    .enumerate()
                    .for_each(|(t, row)| {
                        tensor::rope_apply_scaled_inplace(
                            row,
                            n_head,
                            head_dim,
                            layer.rope_dim,
                            start_pos + t,
                            layer.rope_freq_base,
                            freq_factors,
                        );
                    });

                if layer.has_kv {
                    let kv_dim = layer.n_head_kv * head_dim;
                    let mut k = results.next().unwrap();
                    if let Some(k_norm) = layer.attn_k_norm.as_ref() {
                        tensor::rmsnorm_inplace(
                            &mut k,
                            k_norm,
                            n_tokens * layer.n_head_kv,
                            head_dim,
                            eps,
                        );
                    }
                    let mut v = if owns_v {
                        results.next().unwrap()
                    } else {
                        k.clone()
                    };
                    if self.normalize_v {
                        rmsnorm_weightless_inplace(
                            &mut v,
                            n_tokens * layer.n_head_kv,
                            head_dim,
                            eps,
                        );
                    }

                    // RoPE across tokens in parallel (per-row and position-only,
                    // like `q` above), then push in order — the cache is appended
                    // sequentially and every later query's window is defined by
                    // those positions, so only the rotation parallelises.
                    let n_head_kv = layer.n_head_kv;
                    k.par_chunks_mut(kv_dim).enumerate().for_each(|(t, row)| {
                        tensor::rope_apply_scaled_inplace(
                            row,
                            n_head_kv,
                            head_dim,
                            layer.rope_dim,
                            start_pos + t,
                            layer.rope_freq_base,
                            freq_factors,
                        );
                    });
                    for t in 0..n_tokens {
                        cache.layers[cache_index].push(
                            &k[t * kv_dim..(t + 1) * kv_dim],
                            &v[t * kv_dim..(t + 1) * kv_dim],
                        );
                    }
                }
                // Every token's K/V for this layer is already in `cache` by this
                // point (the push loop above ran for the full `0..n_tokens`
                // range before this loop starts reading), so a non-causal
                // model's attention window can freely include positions *after*
                // `pos`, not just up to it — see `Self::attention_window`.
                let t0 = Instant::now();
                // The GPU/CPU choice lives in `engine::attention`, not here.
                // It used to live here, and this block was the only one in the
                // engine, so
                // the four other architectures ran every prefill's attention on
                // the CPU. Prefill attention is O(n_tokens²) and the largest CPU
                // cost in the pass, so it is worth exactly one implementation of
                // *and* one decision about.
                let is_swa = layer.is_swa;
                let params = crate::engine::attention::Params {
                    backend: backend.as_ref(),
                    // The cache's card, which is this layer's own unless
                    // it shares a donor placed elsewhere — see
                    // `attention::Params::device` and `Self::kv_device`.
                    device: self.kv_device(il),
                    n_head: self.n_head,
                    n_head_kv: layer.n_head_kv,
                    head_dim,
                    scale: self.attention_scale,
                    causal: self.causal,
                    n_swa: if is_swa { self.n_swa } else { 0 },
                    start_pos,
                    n_tokens,
                };
                let window = |t: usize| self.attention_window(is_swa, start_pos + t, n_tokens);
                let ran = if is_swa && !pictures.is_empty() {
                    // A picture's row sees every row of its picture.
                    crate::engine::attention::attention_widened(
                        &mut attn_out,
                        &q,
                        &mut cache.layers[cache_index],
                        &params,
                        |t| {
                            let (from, to) = window(t);
                            match pictures.iter().find(|&&(a, b)| (a..b).contains(&t)) {
                                Some(&(_, end)) => (from, to.max(start_pos + end - 1)),
                                None => (from, to),
                            }
                        },
                    )
                } else {
                    crate::engine::attention::attention(
                        &mut attn_out,
                        &q,
                        &mut cache.layers[cache_index],
                        &params,
                        window,
                    )
                };
                if prefill_trace {
                    let where_ = match ran {
                        crate::engine::attention::Ran::OnGpu => "gpu_attention",
                        crate::engine::attention::Ran::OnCpu => "cpu_attention",
                    };
                    eprintln!(
                        "orangu-server: [prefill-trace] layer {il} {where_} \
                         n_tokens={n_tokens}: {:.1}ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
            }

            // The whole post-attention half of a dense layer — `wo`, both
            // residuals, both norms, and the FFN — in one submission. Only a
            // dense layer qualifies: a MoE layer's routed experts are chosen
            // per token on the CPU, so its FFN can't be recorded ahead of
            // time, and it takes the step-by-step path below.
            let t0 = Instant::now();
            // Declined when the NPU holds this block, for the same reason the
            // inner `fused_ffn_prefill` below is: this fusion swallows the
            // FFN, so taking it means the device is never asked. Both had to
            // be handled — patching only the inner one left the hook in a
            // branch that is not taken whenever a GPU is present, which is
            // why `NpuFfn` reports the first block it actually runs rather
            // than only the ones it loaded.
            // A run capturing activations declines it too: this chain never
            // forms `ffn_normed` on the host, so there would be nothing to
            // capture — the same reason `LlamaModel::run_layers` declines
            // its own.
            // Whether this layer's result stays on the device: the stream
            // is up, attention left its output there, and the chain below
            // is the one that runs. The residual may still be on the host —
            // the chunk's first layer takes it from there and the stream
            // starts with this layer's result.
            let on_device = stays && fused_attn_buf.is_some();
            let fused_layer = if layer.moe.is_none() && !ffn_on_npu && !capturing {
                backend.as_wgpu_on(layer.wo.device()).and_then(|vulkan| {
                    vulkan.fused_post_attention_prefill_rows(
                        match &fused_attn_buf {
                            Some(b) => {
                                crate::engine::backend::vulkan::AttnOutSrc::Gpu(b, 0, n_tokens)
                            }
                            None => crate::engine::backend::vulkan::AttnOutSrc::Host(&attn_out),
                        },
                        match &x_dev {
                            Some(b) => {
                                crate::engine::backend::vulkan::AttnOutSrc::Gpu(b, 0, n_tokens)
                            }
                            None => crate::engine::backend::vulkan::AttnOutSrc::Host(&x),
                        },
                        n_tokens,
                        &layer.wo,
                        layer.attn_post_norm.as_deref(),
                        &layer.ffn_norm,
                        &layer.ffn_gate,
                        &layer.ffn_up,
                        &layer.ffn_down,
                        layer.ffn_post_norm.as_deref(),
                        eps,
                        crate::engine::backend::vulkan::FfnActivation::Geglu,
                        match (&stream_bufs, on_device) {
                            (Some(bufs), true) => Some((&bufs[1], 0)),
                            _ => None,
                        },
                        // A layer with a per-layer-embedding stage applies
                        // its output scale there; one without, here.
                        if on_device && !has_ple_stage {
                            layer.layer_output_scale
                        } else {
                            None
                        },
                        None,
                    )
                })
            } else {
                None
            };
            if let Some(fused) = fused_layer {
                if prefill_trace {
                    eprintln!(
                        "orangu-server: [prefill-trace] layer {il} fused_post_attention \
                         n_tokens={n_tokens}: {:.1}ms",
                        t0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                if on_device {
                    // The layer's value is in `bufs[1]` now; `bufs[0]` (the
                    // input) is free for the PLE stage's output below.
                    if let Some(bufs) = stream_bufs.as_mut() {
                        bufs.swap(0, 1);
                        x_dev = Some(bufs[0].clone());
                    }
                    if !has_ple_stage {
                        // No per-layer-embedding stage: the chain above was
                        // the whole layer, scale included, and the result is
                        // the next layer's input already.
                        group_layers += 1;
                        if group_layers
                            >= prefill_group_layers(layers_per_submit, backend.as_wgpu())
                            && let Some(v) = backend.as_wgpu()
                        {
                            v.end_prefill_group();
                            group_layers = 0;
                        }
                        continue;
                    }
                } else {
                    x = fused;
                }
            } else {
                land(&mut x, &mut x_dev);
                // A mixture-of-experts layer's device half after attention
                // as one submission — the output projection, the post-norm
                // and residual, the router and the shared MLP — instead of
                // five, each waited for (`VulkanBackend::moe_head_rows`).
                // What comes back is the residual the experts read, the
                // router's logits and the shared branch's result.
                let moe_head = match &layer.moe {
                    Some(moe) if moe_head_enabled() => {
                        backend.as_wgpu_on(layer.wo.device()).and_then(|vulkan| {
                            let t0 = Instant::now();
                            let scale = 1.0 / (n_embd as f32).sqrt();
                            let router_weight: Vec<f32> =
                                moe.gate_inp_scale.iter().map(|s| s * scale).collect();
                            let got = vulkan.moe_head_rows(
                                match &fused_attn_buf {
                                    Some(b) => crate::engine::backend::vulkan::AttnOutSrc::Gpu(
                                        b, 0, n_tokens,
                                    ),
                                    None => {
                                        crate::engine::backend::vulkan::AttnOutSrc::Host(&attn_out)
                                    }
                                },
                                &x,
                                n_tokens,
                                &layer.wo,
                                layer
                                    .attn_post_norm
                                    .as_deref()
                                    .expect("a MoE layer has its norms"),
                                &router_weight,
                                &moe.gate_inp,
                                &layer.ffn_norm,
                                &layer.ffn_gate,
                                &layer.ffn_up,
                                &layer.ffn_down,
                                &moe.post_norm_1,
                                eps,
                            );
                            trace_submission(il, "moe_head", n_tokens, t0);
                            got
                        })
                    }
                    _ => None,
                };
                let moe_head_logits = match moe_head {
                    Some((x1, logits, pending)) => {
                        x = x1;
                        Some((logits, pending))
                    }
                    None => {
                        // The chains above declined after attention left
                        // its result on the device only (`want_attn_out_host`
                        // was false, or the MoE head chain fell through):
                        // fetch it, rather than feed `wo` an empty slice.
                        let attn_elems = n_tokens * layer.wo.in_dim;
                        if attn_out.len() != attn_elems
                            && let (Some(buf), Some(v)) =
                                (&fused_attn_buf, backend.as_wgpu_on(layer.wo.device()))
                        {
                            attn_out = v.readback_rows(buf, attn_elems);
                        }
                        backend.matmul_into(&mut attn_proj, &attn_out, n_tokens, &layer.wo);
                        if let Some(norm) = &layer.attn_post_norm {
                            tensor::rmsnorm_inplace(&mut attn_proj, norm, n_tokens, n_embd, eps);
                        }
                        tensor::add_inplace(&mut x, &attn_proj);
                        None
                    }
                };

                drop(_attn);

                // FFN. Dense (GEGLU) for most Gemma variants; a MoE layer
                // (`gemma-4-26B-A4B`) instead runs a dense shared MLP plus routed
                // experts and sums them (`moe_ffn_result`). Either way the shared
                // `ffn_post_norm` and the residual add follow.
                if let Some(moe) = &layer.moe {
                    // `false`: this is `forward`'s own path, where a single
                    // sequence's `n_tokens` is its prompt length — nothing to
                    // stay bit-identical to. (At `n_tokens == 1` the backend
                    // takes the GEMV kernel anyway.)
                    // One layer ahead, before this layer's experts run: the
                    // whole point is to decide early enough to matter.
                    if crate::engine::route_ahead::enabled()
                        && let Some(next) = self.layers.get(il + 1)
                        && let Some(next_moe) = &next.moe
                    {
                        self.predict_next_routing(il + 1, next_moe, &x, n_tokens);
                    }
                    let mut ffn_out = match moe_head_logits {
                        Some((logits, pending)) => {
                            let t0 = Instant::now();
                            let routed = self.moe_routed_branch(il, moe, &x, n_tokens, &logits);
                            trace_submission(il, "moe_experts", n_tokens, t0);
                            let t0 = Instant::now();
                            let mut shared = backend
                                .as_wgpu_on(layer.wo.device())
                                .expect("the head chain ran on this device")
                                .finish_rows(pending);
                            trace_submission(il, "moe_shared_wait", n_tokens, t0);
                            tensor::add_inplace(&mut shared, &routed);
                            shared
                        }
                        None => self.moe_ffn_result(il, layer, moe, &x, n_tokens, false),
                    };
                    if let Some(norm) = &layer.ffn_post_norm {
                        tensor::rmsnorm_inplace(&mut ffn_out, norm, n_tokens, n_embd, eps);
                    }
                    tensor::add_inplace(&mut x, &ffn_out);
                } else {
                    // `x` is the post-attention residual and is *not* mutated
                    // again until the FFN residual add below (the norm runs on the
                    // `ffn_normed` copy, not `x`), so the old `attn_out_residual =
                    // x.clone(); …; x = attn_out_residual` round-trip was a redundant
                    // ~n_tokens×n_embd clone per layer — dropped. `ffn_normed` reuses a
                    // hoisted scratch buffer instead of allocating a fresh clone.
                    ffn_normed.clear();
                    ffn_normed.extend_from_slice(&x);
                    tensor::rmsnorm_inplace(
                        &mut ffn_normed,
                        &layer.ffn_norm,
                        n_tokens,
                        n_embd,
                        eps,
                    );
                    // One submission for gate + up + GEGLU + down, with the
                    // `n_tokens * ffn_len` intermediate staying on the GPU. The
                    // `else` below is the same work as four CPU-orchestrated
                    // steps: two blocking submissions with a CPU elementwise pass
                    // between them. Kept as the fallback for the CPU backend and
                    // for `ORANGU_Q4K_MMVQ`, which needs a quantize pass the fused
                    // recorder doesn't emit.
                    let t0 = Instant::now();
                    // The NPU takes this block when it has one compiled for
                    // exactly this width, ahead of the GPU's fused path —
                    // measured at 8.04 ms against the CPU's 13.29 ms for a
                    // 16-token block of this model. Declining the fusion
                    // here is what routes the work to the `else` arm below,
                    // where the device is actually asked; if it then fails,
                    // that arm computes the block the ordinary way.
                    crate::engine::dump_ffn_input(il, n_tokens, &ffn_normed);
                    let on_npu = crate::npu_ffn::service().is_some_and(|npu| npu.has(il, n_tokens));
                    let fused = if on_npu {
                        None
                    } else {
                        backend.as_wgpu_on(layer.wo.device()).and_then(|vulkan| {
                            vulkan.fused_ffn_prefill(
                                &ffn_normed,
                                n_tokens,
                                &layer.ffn_gate,
                                &layer.ffn_up,
                                &layer.ffn_down,
                                crate::engine::backend::vulkan::FfnActivation::Geglu,
                                None,
                            )
                        })
                    };
                    if let Some(mut ffn_out) = fused {
                        if prefill_trace {
                            eprintln!(
                                "orangu-server: [prefill-trace] layer {il} fused_ffn \
                             n_tokens={n_tokens}: {:.1}ms",
                                t0.elapsed().as_secs_f64() * 1000.0
                            );
                        }
                        if let Some(norm) = &layer.ffn_post_norm {
                            tensor::rmsnorm_inplace(&mut ffn_out, norm, n_tokens, n_embd, eps);
                        }
                        tensor::add_inplace(&mut x, &ffn_out);
                    } else {
                        // The NPU, when this model's block was compiled for
                        // exactly this width. It runs the three projections
                        // and applies the activation on the host — see
                        // `crate::npu_ffn`. Anything it does not have, or
                        // any failure, falls through to the backend below
                        // with the same result, only slower.
                        let from_npu = crate::npu_ffn::service().is_some_and(|npu| {
                            npu.forward_into(il, n_tokens, &ffn_normed, &mut ffn_out)
                        });
                        if !from_npu {
                            backend.matmul_batch_into(
                                &mut gate_up_scratch,
                                &[
                                    MatmulOp {
                                        x: &ffn_normed,
                                        n_tokens,
                                        w: &layer.ffn_gate,
                                    },
                                    MatmulOp {
                                        x: &ffn_normed,
                                        n_tokens,
                                        w: &layer.ffn_up,
                                    },
                                ],
                            );
                            if prefill_trace {
                                eprintln!(
                                    "orangu-server: [prefill-trace] layer {il} gate_up_matmul_batch \
                         n_tokens={n_tokens}: {:.1}ms",
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                            // Borrowed in dispatch order rather than popped, so
                            // the buffers stay in the scratch for the next layer.
                            let (gate, up) = gate_up_scratch.split_at_mut(1);
                            let gate = &mut gate[0];
                            tensor::gelu_inplace(gate);
                            tensor::mul_inplace(gate, &up[0]);
                            let t0 = Instant::now();
                            backend.matmul_into(&mut ffn_out, gate, n_tokens, &layer.ffn_down);
                            if prefill_trace {
                                eprintln!(
                                    "orangu-server: [prefill-trace] layer {il} ffn_down_matmul \
                         n_tokens={n_tokens}: {:.1}ms",
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                        }
                        if let Some(norm) = &layer.ffn_post_norm {
                            tensor::rmsnorm_inplace(&mut ffn_out, norm, n_tokens, n_embd, eps);
                        }
                        tensor::add_inplace(&mut x, &ffn_out);
                    }
                }
            }

            if let (true, Some(gate_w), Some(proj_w), Some(post_norm)) = (
                ple_inputs_present,
                &layer.per_layer_inp_gate,
                &layer.per_layer_proj,
                &layer.per_layer_post_norm,
            ) {
                // Same redundant-clone removal as the FFN residual
                // above — `x` (the post-FFN residual) is read by the PLE
                // matmuls below but never mutated until the `+= proj` add, so
                // the `pe_in = x.clone(); …; x = pe_in` round-trip was dropped.
                // This layer's slice of the per-token, per-layer input block,
                // gathered into the contiguous `[n_tokens, per_layer]` the
                // fused recorder multiplies by. The unfused path below reads
                // the same strided slices one token at a time instead.
                let t0 = Instant::now();
                let mut gather_ms = 0.0;
                // On the device the stage is recorded whole — projection,
                // post-norm, residual add and the layer's output scale — into
                // the free buffer, which then becomes the next layer's input.
                let fused = backend.as_wgpu_on(layer.wo.device()).and_then(|vulkan| {
                    let t_gather = Instant::now();
                    match (&x_dev, &stream_bufs, &inp_per_layer_dev) {
                        (Some(b), Some(bufs), Some(dev)) => {
                            use crate::engine::backend::vulkan::AttnOutSrc;
                            vulkan.fused_ple_prefill_rows(
                                AttnOutSrc::Gpu(b, 0, n_tokens),
                                n_tokens,
                                gate_w,
                                proj_w,
                                AttnOutSrc::Gpu(
                                    dev,
                                    (il * device_rows * per_layer) as u64 * 4,
                                    n_tokens,
                                ),
                                Some(crate::engine::backend::vulkan::PleTail {
                                    post_norm,
                                    eps,
                                    out_scale: layer.layer_output_scale,
                                }),
                                Some((&bufs[1], 0)),
                            )
                        }
                        _ => {
                            host_inputs(&mut inp_per_layer);
                            let inp = inp_per_layer.as_deref().expect("computed above");
                            let mut per_layer_in = Vec::with_capacity(n_tokens * per_layer);
                            for t in 0..n_tokens {
                                let base = (t * self.layers.len() + il) * per_layer;
                                per_layer_in.extend_from_slice(&inp[base..base + per_layer]);
                            }
                            gather_ms = t_gather.elapsed().as_secs_f64() * 1000.0;
                            match (&x_dev, &stream_bufs) {
                                (Some(b), Some(bufs)) => vulkan.fused_ple_prefill_rows(
                                    crate::engine::backend::vulkan::AttnOutSrc::Gpu(b, 0, n_tokens),
                                    n_tokens,
                                    gate_w,
                                    proj_w,
                                    crate::engine::backend::vulkan::AttnOutSrc::Host(&per_layer_in),
                                    Some(crate::engine::backend::vulkan::PleTail {
                                        post_norm,
                                        eps,
                                        out_scale: layer.layer_output_scale,
                                    }),
                                    Some((&bufs[1], 0)),
                                ),
                                _ => vulkan.fused_ple_prefill(
                                    &x,
                                    n_tokens,
                                    gate_w,
                                    proj_w,
                                    &per_layer_in,
                                ),
                            }
                        }
                    }
                });
                if x_dev.is_some() {
                    match fused {
                        Some(_) => {
                            if prefill_trace {
                                eprintln!(
                                    "orangu-server: [prefill-trace] layer {il} fused_ple \
                                     n_tokens={n_tokens}: {:.1}ms (gather {gather_ms:.1}ms, on the device)",
                                    t0.elapsed().as_secs_f64() * 1000.0
                                );
                            }
                            if let Some(bufs) = stream_bufs.as_mut() {
                                bufs.swap(0, 1);
                                x_dev = Some(bufs[0].clone());
                            }
                            group_layers += 1;
                            if group_layers
                                >= prefill_group_layers(layers_per_submit, backend.as_wgpu())
                                && let Some(v) = backend.as_wgpu()
                            {
                                v.end_prefill_group();
                                group_layers = 0;
                            }
                            continue;
                        }
                        None => land(&mut x, &mut x_dev),
                    }
                }
                let mut proj = if let Some(proj) = fused.filter(|_| x_dev.is_none()) {
                    if prefill_trace {
                        eprintln!(
                            "orangu-server: [prefill-trace] layer {il} fused_ple \
                             n_tokens={n_tokens}: {:.1}ms (gather {gather_ms:.1}ms)",
                            t0.elapsed().as_secs_f64() * 1000.0
                        );
                    }
                    proj
                } else {
                    host_inputs(&mut inp_per_layer);
                    let inp_per_layer = inp_per_layer.as_deref().expect("computed above");
                    backend.matmul_into(&mut pl_gate, &x, n_tokens, gate_w);
                    tensor::gelu_inplace(&mut pl_gate);
                    for t in 0..n_tokens {
                        let slice = &inp_per_layer[(t * self.layers.len() + il) * per_layer
                            ..(t * self.layers.len() + il + 1) * per_layer];
                        tensor::mul_inplace(
                            &mut pl_gate[t * per_layer..(t + 1) * per_layer],
                            slice,
                        );
                    }
                    backend.matmul_into(&mut pl_proj, &pl_gate, n_tokens, proj_w);
                    std::mem::take(&mut pl_proj)
                };
                tensor::rmsnorm_inplace(&mut proj, post_norm, n_tokens, n_embd, eps);
                tensor::add_inplace(&mut x, &proj);
            }

            if let Some(scale) = layer.layer_output_scale {
                // A layer with a per-layer-embedding stage applied this on the
                // device and `continue`d above; one without brings `x` home.
                land(&mut x, &mut x_dev);
                for v in x.iter_mut() {
                    *v *= scale;
                }
            }
            if let Some(v) = backend.as_wgpu() {
                v.end_prefill_group();
                group_layers = 0;
            }
        }
        phase("record", &mut phases);
        if let Some(v) = backend.as_wgpu() {
            v.end_prefill_group();
        }
        phase("submit", &mut phases);
        // The previous chunk's rows, parked while this chunk's chains were
        // recorded and submitted — brought home now, while the device works.
        if let (Some(vulkan), Some(cache)) = (backend.as_wgpu(), one.as_deref_mut()) {
            vulkan.fill_deferred_kv_rows(cache);
        }
        // Each verifying row's K/V rows, home before its owner reads its cache.
        if let (Some(vulkan), Some(rows), false) =
            (backend.as_wgpu(), batch, verify_stages.is_empty())
        {
            let pending = std::mem::take(&mut verify_pending);
            for ((row, stage), pending) in rows[n_dec..]
                .iter_mut()
                .zip(std::mem::take(&mut verify_stages))
                .zip(pending)
            {
                vulkan.fill_deferred_kv_rows(row.cache);
                vulkan.fill_kv_rows(stage, pending, row.cache);
            }
        }
        phase("fill-previous", &mut phases);
        if want_x {
            match device_out {
                Some(out) if x_dev.is_some() => *out = x_dev.take(),
                _ => land(&mut x, &mut x_dev),
            }
        }
        phase("land", &mut phases);
        // Every group is submitted, so the rows are on their way. A chunk
        // whose residual nobody reads (`want_x` off — one before the last)
        // parks the readback for the next chunk to complete after *its*
        // chains are submitted, so the device runs straight on; the last
        // chunk waits here, and the cache is whole when it returns.
        if let (Some(vulkan), Some(cache), Some(stage)) = (backend.as_wgpu(), one, kv_stage.take())
        {
            let pending = std::mem::take(&mut pending_kv);
            if want_x {
                vulkan.fill_kv_rows(stage, pending, cache);
            } else {
                vulkan.defer_kv_rows(stage, pending, cache);
            }
        }

        // Once per prefill, not per layer: what the backend's own allocators
        // have committed. `mem_info_vram_used` gives the total; this attributes
        // it (P11).
        if let Some(vulkan) = backend.as_wgpu().filter(|_| prefill_trace) {
            eprintln!("{}", vulkan.footprint_report());
        }
        if let Some(vulkan) = backend.as_wgpu() {
            vulkan.finish_op_span(start_pos);
        }
        phase("kv", &mut phases);
        if phase_clock.is_some() {
            let mut last = 0.0;
            let parts: Vec<String> = phases
                .iter()
                .map(|(name, at)| {
                    let d = at - last;
                    last = *at;
                    format!("{name} {d:.1}")
                })
                .collect();
            eprintln!(
                "orangu-server: [cpu-trace] chunk pos {start_pos} n_tokens={n_tokens}: {} — total {last:.1}ms",
                parts.join(", ")
            );
        }

        Ok(x)
    }

    /// [`ModelForward::forward_decode_batch_sampling`]'s body, and with no
    /// `samples` [`ModelForward::forward_decode_batch`]'s. The batch runs on
    /// the device-resident prefill chains, and with `samples` the head and
    /// each row's sampler run after them on the device
    /// (`VulkanBackend::decode_batch_tail`); otherwise the residual comes
    /// home for the head.
    ///
    /// `widths`: how many of `tokens` each row takes (empty: one each), as
    /// `Self::run_layers_to` takes them; a verifying row's tokens all come
    /// back as outcomes, in order. One row is a pass only when it is several
    /// tokens wide — a verify on its own. Each token samples in its scratch
    /// of [`crate::engine::arch::batch_sample_slots`].
    fn decode_batch(
        &self,
        rows: &mut [crate::engine::arch::DecodeRow<'_>],
        widths: &[usize],
        tokens: &[u32],
        samples: Option<&[Option<GreedySampleParams<'_>>]>,
    ) -> Result<Option<Vec<ForwardOutcome>>> {
        // The batch runs on the device-resident prefill chains, so it needs
        // the device and a dense model; anything else steps one by one.
        if self.backend.as_wgpu().is_none()
            || self.is_moe
            || !self.causal
            || (rows.len() < 2 && tokens.len() < 2)
        {
            return Ok(None);
        }
        anyhow::ensure!(
            tokens.len()
                == if widths.is_empty() {
                    rows.len()
                } else {
                    widths.iter().sum()
                },
            "one token per row of the pass"
        );
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let n_vocab = self.config.n_vocab;
        let eps = self.rms_eps();
        let x = self.scaled_token_embeddings(tokens)?;
        let vulkan = self
            .backend
            .as_wgpu()
            .filter(|v| samples.is_some() && v.gpu_sample());
        let slots = crate::engine::arch::batch_sample_slots(rows, widths);
        let mut h_dev = None;
        let mut h = self.run_layers_to(
            None,
            Some(rows),
            widths,
            &x,
            tokens,
            0,
            true,
            0..self.layers.len(),
            None,
            vulkan.map(|_| &mut h_dev),
            None,
        )?;
        if let (Some(vulkan), Some(samples)) = (vulkan, samples) {
            let x = match &h_dev {
                Some(buf) => crate::engine::backend::vulkan::AttnOutSrc::Gpu(buf, 0, n_tokens),
                None => crate::engine::backend::vulkan::AttnOutSrc::Host(&h),
            };
            if let Some(mut outcomes) = vulkan.decode_batch_tail(
                x,
                n_tokens,
                &self.output_norm,
                eps,
                &self.output_weight,
                self.final_logit_softcapping,
                samples,
                &slots,
            ) {
                for outcome in &mut outcomes {
                    if let (ForwardOutcome::Logits(row), Some(cap)) =
                        (outcome, self.final_logit_softcapping)
                    {
                        tensor::softcap_inplace(row, cap);
                    }
                }
                return Ok(Some(outcomes));
            }
            if let Some(buf) = h_dev.take() {
                h = vulkan.readback_rows(&buf, n_tokens * n_embd);
            }
        }
        tensor::rmsnorm_inplace(&mut h, &self.output_norm, n_tokens, n_embd, eps);
        let flat = self.backend.matmul(&h, n_tokens, &self.output_weight);
        anyhow::ensure!(
            flat.len() == n_tokens * n_vocab,
            "output projection produced {} logits, expected {}",
            flat.len(),
            n_tokens * n_vocab
        );
        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let mut row = flat[t * n_vocab..(t + 1) * n_vocab].to_vec();
            if let Some(cap) = self.final_logit_softcapping {
                tensor::softcap_inplace(&mut row, cap);
            }
            out.push(ForwardOutcome::Logits(row));
        }
        Ok(Some(out))
    }

    /// The inclusive `[start, end]` key/value position range a query at
    /// absolute position `pos` may attend to, for a layer that either is or
    /// isn't SWA. Causal models (`self.causal`) attend backward-only, as
    /// generation requires — unchanged from before this method existed.
    /// `gemma-embedding`'s bidirectional attention (`!self.causal`) attends
    /// across the *whole* prompt on full-attention layers, or a *symmetric*
    /// window on SWA layers — confirmed directly against upstream
    /// `llama.cpp`'s `llama_hparams::is_masked_swa`'s `LLAMA_SWA_TYPE_
    /// SYMMETRIC` case: masked when `|p1 - p0| > n_swa/2`, i.e. a window of
    /// radius `n_swa/2` centered on the query position, not `n_swa`
    /// trailing positions the way causal SWA works.
    /// Whether a prompt's picture is read both ways on the sliding-window
    /// layers — every gemma-4 but the two with per-layer embeddings, which
    /// read it causally.
    fn pictures_see_both_ways(&self) -> bool {
        self.causal && self.n_swa > 0 && self.n_embd_per_layer == 0
    }

    fn attention_window(&self, is_swa: bool, pos: usize, n_tokens: usize) -> (usize, usize) {
        if !self.causal {
            return if is_swa && self.n_swa > 0 {
                let half = self.n_swa / 2;
                (pos.saturating_sub(half), (pos + half).min(n_tokens - 1))
            } else {
                (0, n_tokens - 1)
            };
        }
        if is_swa && self.n_swa > 0 {
            (pos.saturating_sub(self.n_swa - 1), pos)
        } else {
            (0, pos)
        }
    }
}

/// Whether a verify samples its rows on the device, on its own
/// ([`GemmaModel::forward_verify_sampled`]) or as rows of the batched step
/// (`ORANGU_GEMMA_VERIFY_SAMPLED`, on unless `0`); off, every row's logits
/// come back for the host.
fn verify_sampled_on_device() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_GEMMA_VERIFY_SAMPLED"))
}

/// The runs of a picture's rows (virtual ids, see `engine::vision`) in
/// `tokens`, as `[start, end)`.
fn picture_runs(tokens: &[u32]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut t = 0;
    while t < tokens.len() {
        if crate::engine::vision::is_virtual(tokens[t]) {
            let start = t;
            while t < tokens.len() && crate::engine::vision::is_virtual(tokens[t]) {
                t += 1;
            }
            runs.push((start, t));
        } else {
            t += 1;
        }
    }
    runs
}

/// Reads `len` f32s back from a device-local wgpu buffer (the replay logits) —
/// a small transfer submit that references only the logits + readback, no
/// weights, so it doesn't reintroduce the per-token weight-VM cost.
fn read_gpu_f32(vulkan: &VulkanBackend, buf: &wgpu::Buffer, offset: u64, len: usize) -> Vec<f32> {
    let device = vulkan.wgpu_device();
    let queue = vulkan.wgpu_queue();
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("orangu-server replay logits readback"),
        size: (len * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("orangu-server replay logits readback enc"),
    });
    enc.copy_buffer_to_buffer(buf, offset, &rb, 0, (len * 4) as u64);
    queue.submit(Some(enc.finish()));
    rb.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let out = {
        let view = rb
            .slice(..)
            .get_mapped_range()
            .expect("map logits readback");
        bytemuck::cast_slice::<u8, f32>(&view).to_vec()
    };
    rb.unmap();
    out
}

impl GemmaModel {
    /// The raw-Vulkan decode replay path (`ORANGU_REPLAY`). On the first
    /// single-token decode it captures orangu's real recording of the whole
    /// forward and builds a persistent command buffer; every subsequent token it
    /// writes this token's embedding into the captured first-layer buffer,
    /// patches the per-token uniforms (`pos`), resubmits the same command buffer
    /// (no `wgpu` submit on the forward), and reads the logits back. Returns the
    /// `[n_vocab]` logits for the caller to sample.
    fn decode_forward_replay(
        &self,
        vulkan: &VulkanBackend,
        cache: &mut KvCache,
        token: u32,
        start_pos: usize,
        greedy_sample: Option<&GreedySampleParams<'_>>,
        slot_id: usize,
    ) -> Result<ForwardOutcome> {
        let n_embd = self.config.n_embd;
        anyhow::ensure!(
            (token as usize) < self.config.n_vocab,
            "token id {token} out of vocab range"
        );
        let mut x = self.tok_embeddings.row(token as usize).to_vec();
        for v in x.iter_mut() {
            *v *= (n_embd as f32).sqrt();
        }

        let cache_ptr = std::ptr::from_ref::<KvCache>(cache) as usize;
        let mut guard = self.decode_replay.lock().expect("decode_replay poisoned");
        // Rebuild whenever this is a different request than the one captured: the
        // graph binds the captured request's KV-cache + op-cache buffers by raw
        // handle, so reusing it for another `(cache, slot)` would replay over the
        // wrong (or freed) memory. A fresh request re-captures on its first token.
        let stale = guard.as_ref().is_some_and(|r| {
            r.cache_ptr != cache_ptr || r.slot_id != slot_id || r.expected_pos != start_pos
        });
        if stale && let Some(old) = guard.take() {
            // Free the previous request's raw-Vulkan objects (fence, command/
            // descriptor pools, pipelines, per-token buffers) before rebuilding —
            // `ReplayContext` only clones wgpu's shared device/instance, so it
            // owns nothing to destroy.
            unsafe {
                old.graph.destroy(&old.ctx);
                for p in old._programs {
                    p.destroy(&old.ctx);
                }
            }
        }
        if guard.is_none() {
            // First token: record + submit the real wgpu forward while capturing
            // it, then build the replay graph from the captured op-list.
            vulkan.begin_decode_capture();
            let (mut encoder, logits_buf, logits_off) =
                self.record_decode_forward(vulkan, cache, token, start_pos, &x, slot_id)?;
            vulkan.finish_op_step(&mut encoder);
            let logits = vulkan.submit_and_readback_for(encoder, &self.output_weight, slot_id + 1);
            let steps = vulkan
                .take_decode_capture()
                .context("ORANGU_REPLAY: no decode capture produced")?;
            anyhow::ensure!(!steps.is_empty(), "ORANGU_REPLAY: empty capture");
            use crate::engine::backend::vulkan_replay::HostInputTag;
            let host = crate::engine::backend::vulkan_replay::host_inputs(&steps);
            let embd_inputs: Vec<(wgpu::Buffer, u64)> = host
                .iter()
                .filter(|(t, ..)| *t == HostInputTag::EmbeddingX)
                .map(|(_, b, o, _)| (b.clone(), *o))
                .collect();
            let gathered_inputs: Vec<(wgpu::Buffer, u64)> = host
                .iter()
                .filter(|(t, ..)| *t == HostInputTag::Gathered)
                .map(|(_, b, o, _)| (b.clone(), *o))
                .collect();
            anyhow::ensure!(
                !embd_inputs.is_empty(),
                "ORANGU_REPLAY: capture has no per-token embedding input"
            );
            let ctx = unsafe { ReplayContext::from_wgpu(vulkan.wgpu_device()) }
                .context("ORANGU_REPLAY: device is not the Vulkan backend")?;
            let (graph, programs) = unsafe { ReplayGraph::from_capture(&ctx, &steps) }
                .map_err(|e| anyhow::anyhow!("ORANGU_REPLAY: build graph: {e}"))?;
            {
                use crate::engine::backend::vulkan_replay::CaptureStep;
                let n_dispatch = steps
                    .iter()
                    .filter(|s| matches!(s, CaptureStep::Dispatch { .. }))
                    .count();
                let n_copy = steps
                    .iter()
                    .filter(|s| matches!(s, CaptureStep::Copy { .. }))
                    .count();
                let n_host = steps
                    .iter()
                    .filter(|s| matches!(s, CaptureStep::HostInput { .. }))
                    .count();
                eprintln!(
                    "orangu-server: [replay] decode graph — {} steps/token = {} dispatch + {} copy + {} host ({} layers ⇒ {:.1} dispatch/layer, {:.1} copy/layer)",
                    steps.len(),
                    n_dispatch,
                    n_copy,
                    n_host,
                    self.layers.len(),
                    n_dispatch as f64 / self.layers.len() as f64,
                    n_copy as f64 / self.layers.len() as f64,
                );
                if crate::engine::env::flag_on("ORANGU_REPLAY_HISTO") {
                    use std::collections::BTreeMap;
                    let mut histo: BTreeMap<String, u32> = BTreeMap::new();
                    for s in steps.iter() {
                        if let CaptureStep::Dispatch { wgsl, .. } = s {
                            let compact: String =
                                wgsl.split_whitespace().collect::<Vec<_>>().join(" ");
                            let n = compact.len();
                            let sig = compact[n.saturating_sub(70)..].to_string();
                            *histo.entry(sig).or_insert(0) += 1;
                        }
                    }
                    let mut rows: Vec<(&String, &u32)> = histo.iter().collect();
                    rows.sort_by(|a, b| b.1.cmp(a.1));
                    eprintln!(
                        "orangu-server: [replay] dispatch histogram (by shader-body signature):"
                    );
                    for (sig, cnt) in rows {
                        eprintln!("  {:>4}x  …{}", cnt, sig);
                    }
                }
            }
            eprintln!(
                "orangu-server: [replay] built persistent decode graph — {} steps ({} embd + {} gathered host inputs)",
                steps.len(),
                embd_inputs.len(),
                gathered_inputs.len()
            );
            *guard = Some(DecodeReplay {
                ctx,
                graph,
                _programs: programs,
                _captured_steps: steps,
                embd_inputs,
                gathered_inputs,
                logits_buf,
                logits_off,
                n_vocab: self.output_weight.out_dim,
                cache_ptr,
                slot_id,
                // Captured at this token's position; the next replayed token of
                // this sequence must be at `start_pos + 1`.
                expected_pos: start_pos + 1,
            });
            // First token of a request runs the full wgpu forward; hand its
            // logits back for the caller to sample (once per request — the hot
            // path is the replayed tokens below).
            return Ok(ForwardOutcome::Logits(logits));
        }

        let r = guard.as_mut().expect("just checked Some");
        // This sequence's next replayed token must land at `start_pos + 1`.
        r.expected_pos = start_pos + 1;
        for (buf, off) in &r.embd_inputs {
            vulkan
                .wgpu_queue()
                .write_buffer(buf, *off, bytemuck::cast_slice(&x));
        }
        if !r.gathered_inputs.is_empty() {
            let gathered = self.gather_per_layer_tok_embd(&[token], 1);
            for (buf, off) in &r.gathered_inputs {
                vulkan
                    .wgpu_queue()
                    .write_buffer(buf, *off, bytemuck::cast_slice(&gathered));
            }
        }
        // Flush the per-token embedding/gathered `write_buffer`s to the shared
        // `VkQueue` — but do NOT block on it. `run_token`'s raw submit
        // goes to the same queue right after, so submission order + the command
        // buffer's entry barrier (`TRANSFER` → `SHADER_READ`) already make the
        // transfer visible to the first dispatch; the old `poll(wait)` here just
        // idled the CPU (and the GPU) between tokens for no correctness benefit.
        vulkan.wgpu_queue().submit(std::iter::empty());
        unsafe {
            r.graph.update_per_token(start_pos as u32);
            r.graph
                .run_token(&r.ctx)
                .map_err(|e| anyhow::anyhow!("ORANGU_REPLAY: run_token: {e}"))?;
        }
        // Argmax tail on the GPU: reclaims the per-token `[n_vocab]` logits
        // readback + the CPU argmax (`total_cmp`/`max_by`, a measurable slice
        // of decode CPU in the replay profile). Runs the same sample kernel the non-replay
        // GPU-sample path uses, reading the replay's `logits_buf` (visible after
        // `run_token`'s final barrier) and reading back only the winning token id.
        // Falls back to the full logits readback when the caller isn't greedy
        // sampling or GPU sampling is disabled.
        if let Some(params) = greedy_sample
            && params.top_k == 0
            && vulkan.gpu_sample()
        {
            let mut encoder =
                vulkan
                    .wgpu_device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("orangu-server replay argmax tail"),
                    });
            let sample_buf = vulkan.record_argmax_sample(
                &mut encoder,
                GpuArgmaxSampleInput {
                    logits: GpuInput::Gpu(&r.logits_buf, (r.logits_off / 4) as usize),
                    n_vocab: r.n_vocab,
                    recent_tokens: params.recent_tokens,
                    repeat_penalty: params.repeat_penalty,
                    logit_softcap: self.final_logit_softcapping,
                },
                slot_id + 1,
            );
            let next = vulkan.submit_and_readback_u32(encoder, &sample_buf);
            return Ok(ForwardOutcome::Token(next));
        }
        Ok(ForwardOutcome::Logits(read_gpu_f32(
            vulkan,
            &r.logits_buf,
            r.logits_off,
            r.n_vocab,
        )))
    }
}

impl GemmaModel {
    /// The gemma-4 assistant head in `loaded`, wired to the layers of this
    /// model it reads (`engine::arch::gemma4_assistant`).
    fn assistant_head(
        &self,
        loaded: &crate::engine::loader::LoadedModel,
    ) -> Result<super::gemma4_assistant::Gemma4Assistant> {
        anyhow::ensure!(
            self.mtp_state_width().is_some(),
            "only a gemma4 model drives a gemma-4 assistant head"
        );
        let served = |swa: bool| -> Result<super::gemma4_assistant::ServedLayer> {
            let layer = self
                .layers
                .iter()
                .rev()
                .find(|l| l.is_swa == swa)
                .context("the served model has no layer of the kind the head reads")?;
            let donor = &self.layers[layer.kv_donor];
            Ok(super::gemma4_assistant::ServedLayer {
                cache_layer: layer.kv_donor,
                n_head_kv: donor.n_head_kv,
                head_dim: donor.head_dim,
            })
        };
        super::gemma4_assistant::Gemma4Assistant::load(
            loaded,
            super::gemma4_assistant::Served {
                tok_embeddings: self.tok_embeddings.clone(),
                n_embd: self.config.n_embd,
                swa: served(true)?,
                full: served(false)?,
            },
        )
    }

    /// [`ModelForward::forward_all_logits`], with every position's
    /// post-output-norm hidden state beside its logits.
    fn all_logits_and_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        anyhow::ensure!(
            self.causal,
            "'{}' is an embeddings-only architecture and does not support text generation",
            self.config.architecture
        );
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let n_vocab = self.config.n_vocab;
        let eps = self.rms_eps();

        // Same embedding lookup + sqrt(n_embd) scaling as `forward`. This path
        // is deliberately the CPU-orchestrated one (never the single-token
        // GPU-fused decode branch): the keys/values it appends stay CPU-side,
        // so a caller can read them back or roll them off with
        // `KvCache::truncate`, and one weight stream covers every position.
        let x = self.scaled_token_embeddings(tokens)?;

        // One projection of every position through the output norm + vocab
        // matrix, batched — the weight-heavy `lm_head` read is amortized across
        // the whole draft in a single `matmul`, not one per position.
        let mut taps = self.state_taps.get().map(|_| Vec::new());
        let mut h = self.run_layers_to(
            Some(cache),
            None,
            &[],
            &x,
            tokens,
            start_pos,
            true,
            0..self.layers.len(),
            None,
            None,
            taps.as_mut(),
        )?;
        tensor::rmsnorm_inplace(&mut h, &self.output_norm, n_tokens, n_embd, eps);
        let flat = self.backend.matmul(&h, n_tokens, &self.output_weight);
        anyhow::ensure!(
            flat.len() == n_tokens * n_vocab,
            "output projection produced {} logits, expected {}",
            flat.len(),
            n_tokens * n_vocab
        );

        let mut out = Vec::with_capacity(n_tokens);
        for t in 0..n_tokens {
            let mut row = flat[t * n_vocab..(t + 1) * n_vocab].to_vec();
            if let Some(cap) = self.final_logit_softcapping {
                tensor::softcap_inplace(&mut row, cap);
            }
            out.push(row);
        }
        Ok((out, taps.unwrap_or(h)))
    }
}

impl ModelForward for GemmaModel {
    fn reads_rows_only_through_attention(&self) -> bool {
        true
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

    fn output_head(&self) -> Option<crate::engine::loader::QuantMatrix> {
        Some(self.output_weight.clone())
    }

    /// Gemma 4 runs a range of layers on its own (`run_layers` takes one):
    /// the per-layer embeddings a layer adds are computed from the token
    /// ids, which travel with every forward, so a worker recomputes them
    /// rather than receiving them; and the layers that share a KV cache are
    /// kept with their donors (`Self::split_allowed`). Verified bit for bit
    /// on every E2B, E4B and 12B quantization (`workers::pipeline::tests::
    /// gemma4_splits_where_it_may`). Gemma 2 and 3 take the same path but
    /// have not been checked, so they are not split yet; neither is
    /// `gemma-embedding`, which is bidirectional.
    fn supports_layer_split(&self) -> bool {
        self.causal && self.config.architecture == "gemma4"
    }

    /// A cut is allowed wherever no layer after it reads a KV cache owned
    /// by a layer before it. Gemma 4's last layers share the KV of the last
    /// KV-owning layer of their attention type (`GemmaLayer::kv_donor`) —
    /// on E2B, 20 of 35 layers read layers 13 and 14 — so those readers and
    /// their donors stay on one node.
    fn split_allowed(&self, at: usize) -> bool {
        self.layers
            .iter()
            .enumerate()
            .skip(at)
            .all(|(_, layer)| layer.has_kv || layer.kv_donor >= at)
    }

    fn new_kv_cache_for_layers(&self, layers: std::ops::Range<usize>, capacity: usize) -> KvCache {
        let dims: Vec<usize> = self
            .kv_dims()
            .into_iter()
            .enumerate()
            .map(|(il, dim)| if layers.contains(&il) { dim } else { 0 })
            .collect();
        let mut cache = KvCache::new_with_dims(capacity, &dims);
        if self.causal && self.n_swa > 0 && !swa_full() {
            let write = crate::engine::generate::prefill_chunk_ceiling();
            for (il, layer) in self.layers.iter().enumerate() {
                if layers.contains(&il) && layer.has_kv && layer.is_swa {
                    cache.set_mirror_ring(il, self.n_swa, write);
                }
            }
        }
        cache
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.scaled_token_embeddings(tokens)
    }

    /// The CPU-orchestrated path over `layers` (`run_layers`), whatever the
    /// backend: the whole-step recordings run every layer and have no range
    /// to stop at. A range that starts past layer 0 enters with a residual,
    /// so the per-layer inputs are computed from the tokens' own
    /// embeddings, looked up again here.
    fn forward_layers(
        &self,
        cache: &mut KvCache,
        hidden: Vec<f32>,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let embd = (layers.start > 0 && self.n_embd_per_layer > 0)
            .then(|| self.scaled_token_embeddings(tokens))
            .transpose()?;
        // A decode step on one Vulkan device: the range as one recorded
        // chain (`record_one_sequence_decode`, which the multi-device split
        // decode runs per device), its residual read back — the dense
        // model's own chain, at the cost of a readback at each end. Under
        // a range slot of its own, as `LlamaModel`'s is.
        if tokens.len() == 1
            && !layers.is_empty()
            && !self.is_moe
            && super::range_chains()
            && let Some(vulkan) = self.backend.as_wgpu()
        {
            let turn = super::range_turn(cache);
            let mut encoder = vulkan.new_encoder("orangu-server gemma range decode");
            let (buf, offset) = self.record_one_sequence_decode(
                vulkan,
                &mut encoder,
                cache,
                tokens[0],
                start_pos,
                &hidden,
                turn.slot,
                None,
                layers,
                false,
                embd.as_deref(),
            );
            return Ok(vulkan.submit_and_read_at(encoder, &buf, offset, self.config.n_embd));
        }
        self.run_layers(
            Some(cache),
            None,
            &hidden,
            tokens,
            start_pos,
            true,
            layers,
            embd.as_deref(),
        )
    }

    fn final_norm(&self, mut hidden: Vec<f32>, n_rows: usize) -> Result<Vec<f32>> {
        tensor::rmsnorm_inplace(
            &mut hidden,
            &self.output_norm,
            n_rows,
            self.config.n_embd,
            self.rms_eps(),
        );
        Ok(hidden)
    }

    fn head(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let n_embd = self.config.n_embd;
        anyhow::ensure!(
            hidden.len() == n_rows * n_embd,
            "hidden state holds {} values, expected {n_rows} rows of {n_embd}",
            hidden.len()
        );
        let eps = self.rms_eps();
        Ok(hidden
            .chunks_exact(n_embd)
            .map(|row| {
                let mut row = row.to_vec();
                tensor::rmsnorm_inplace(&mut row, &self.output_norm, 1, n_embd, eps);
                let mut logits = crate::engine::head_split::matmul(
                    self.backend.as_ref(),
                    &row,
                    &self.output_weight,
                );
                if let Some(cap) = self.final_logit_softcapping {
                    tensor::softcap_inplace(&mut logits, cap);
                }
                logits
            })
            .collect())
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        let mut cache = KvCache::new_with_dims(capacity, &self.kv_dims());
        // A sliding-window layer's attention never reaches past its window,
        // so its device mirror keeps the window and the chunk being written
        // rather than the whole context — on this family that is five of
        // six layers. `ORANGU_SWA_FULL` keeps every layer's mirror whole,
        // as does a bidirectional model (`bidirectional`).
        if self.causal && self.n_swa > 0 && !swa_full() {
            let write = crate::engine::generate::prefill_chunk_ceiling();
            for (i, layer) in self.layers.iter().enumerate() {
                if layer.has_kv && layer.is_swa {
                    cache.set_mirror_ring(i, self.n_swa, write);
                }
            }
        }
        cache
    }

    fn forward_no_logits(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<()> {
        anyhow::ensure!(
            self.causal,
            "'{}' is an embeddings-only architecture and does not support text generation",
            self.config.architecture
        );
        let x = self.scaled_token_embeddings(tokens)?;
        self.run_layers(
            Some(cache),
            None,
            &x,
            tokens,
            start_pos,
            false,
            0..self.layers.len(),
            None,
        )
        .map(|_| ())
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(
            self.causal,
            "'{}' is an embeddings-only architecture (bidirectional attention, no causal \
             masking) and does not support text generation — use the embeddings endpoints \
             instead",
            self.config.architecture
        );
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();

        // Counts GPU submissions per token directly rather than inferring
        // the round-trip count indirectly — set `ORANGU_GPU_TRACE=1` to log
        // it. Only reads an env var (via a
        // cached `OnceLock`, not a fresh lookup every call) and an atomic
        // load/subtract when a Vulkan backend is in use; free otherwise.
        static TRACE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let trace = *TRACE.get_or_init(|| std::env::var("ORANGU_GPU_TRACE").is_ok());
        // `as_wgpu_on(0)` rather than `as_wgpu`: on a split model the latter
        // is `None` by design, and a submission counter that goes silent on
        // the configuration whose submission count is most in question is
        // no counter at all. Device 0's count is the one that moves for
        // every layer placed there, which is enough to tell a fused run
        // from an unfused one.
        let submissions_before = (trace && n_tokens == 1)
            .then(|| self.backend.as_wgpu_on(0))
            .flatten()
            .map(|v| v.submission_count());

        // Splits a decode step's CPU-side wall-clock time into "recording"
        // (building the whole-layer-loop `wgpu::CommandEncoder` — every
        // `set_pipeline`/`set_bind_group`/`dispatch_workgroups` call the
        // Rust `wgpu` API itself costs, not GPU execution) vs. "submit+wait"
        // (`queue.submit()` plus `poll(wait_indefinitely())`, which spans
        // real GPU execution time *and* whatever CPU-side driver/kernel
        // scheduling latency sits between the CPU handing work off and the
        // GPU actually finishing it) — set `ORANGU_CPU_TIMESTAMPS=1` to log
        // it. `ORANGU_GPU_TIMESTAMPS` (ahead of this in the codebase)
        // already measures GPU *execution* time between layers; this
        // measures the two halves neither that flag nor `ORANGU_GPU_TRACE`'s
        // submission count can see at all — specifically, how much of a
        // decode step's wall clock is CPU-side command-buffer construction,
        // a cost `wgpu`'s API (unlike raw Vulkan's resubmittable
        // `VkCommandBuffer`s) requires paying fresh every single token, with
        // no capture/replay primitive to amortize it across steps that
        // share the exact same dispatch sequence.
        static CPU_TIMESTAMPS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let cpu_timestamps =
            *CPU_TIMESTAMPS.get_or_init(|| std::env::var("ORANGU_CPU_TIMESTAMPS").is_ok());
        let record_start = (cpu_timestamps && n_tokens == 1).then(std::time::Instant::now);

        // Embedding lookup, scaled by sqrt(n_embd) — every real-token input
        // path (Gemma never leaves this unscaled outside multimodal input).
        let x = self.scaled_token_embeddings(tokens)?;

        // Per-layer embeddings (PLE), if this model has them: the decode/
        // GPU-fused branch folds the whole projection into the same
        // encoder/submission as the rest of the forward pass
        // (`VulkanBackend::record_ple_projection`) instead of calling
        // `compute_per_layer_inputs`
        // — a separate, CPU-orchestrated submit-and-wait — the way `Self::
        // run_layers_cpu` (used by the CPU-orchestrated `else` branch below,
        // and by `Self::forward_hidden_states`) still does internally.
        // A split model has no single-device backend, so the whole-step
        // recorder below cannot see it; `record_split_decode` runs the same
        // chain one device-run at a time instead. `None` from it falls
        // through to the CPU-orchestrated branch, which is also what a
        // gemma-3n split and a CPU backend get.
        let split_logits = (n_tokens == 1 && !self.is_moe && self.backend.as_wgpu().is_none())
            .then(|| self.record_split_decode(cache, tokens[0], start_pos, &x, slot_id))
            .flatten();
        let mut logits = if let Some(logits) = split_logits {
            logits
        } else if n_tokens == 1
            && !self.is_moe
            && let Some(vulkan) = self.backend.as_wgpu()
        {
            // See `Self::record_decode_forward`'s own doc comment for
            // what's recorded; GPU submissions per decode token dropped
            // from ~37 to ~2 with whole-layer fusion, then to **1** with
            // PLE fusion folded into the same encoder. Prefill (`n_tokens
            // > 1`) and the CPU backend still take the fully-CPU-
            // orchestrated `else` branch below.
            let (mut encoder, _logits_buf, _logits_offset) =
                self.record_decode_forward(vulkan, cache, tokens[0], start_pos, &x, slot_id)?;
            vulkan.finish_op_step(&mut encoder);
            let record_elapsed = record_start.map(|t| t.elapsed());
            let submit_start = cpu_timestamps.then(std::time::Instant::now);
            let logits = vulkan.submit_and_readback_for(encoder, &self.output_weight, slot_id + 1);
            // `submit_and_readback_for`'s own `poll(wait_indefinitely())`
            // already blocked until this whole submission (timestamp
            // resolve included) finished, so the readback here is never
            // premature.
            if let (Some(record), Some(submit_start)) = (record_elapsed, submit_start) {
                let submit = submit_start.elapsed();
                eprintln!(
                    "orangu-server: [cpu-trace] pos {start_pos}: record {:.3}ms, submit+wait {:.3}ms, cpu-total {:.3}ms",
                    record.as_secs_f64() * 1000.0,
                    submit.as_secs_f64() * 1000.0,
                    (record + submit).as_secs_f64() * 1000.0
                );
            }
            if vulkan.gpu_timestamps() {
                vulkan.report_timestamps(start_pos, self.layers.len());
            }
            vulkan.report_op_step(start_pos);
            logits
        } else {
            let x = self.run_layers_cpu(cache, &x, tokens, start_pos)?;
            let last = &mut x[(n_tokens - 1) * n_embd..].to_vec();
            crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::Head, || {
                tensor::rmsnorm_inplace(last, &self.output_norm, 1, n_embd, eps);
                crate::engine::head_split::matmul(self.backend.as_ref(), last, &self.output_weight)
            })
        };
        if let Some(cap) = self.final_logit_softcapping {
            tensor::softcap_inplace(&mut logits, cap);
        }
        if let Some(before) = submissions_before
            && let Some(vulkan) = self.backend.as_wgpu_on(0)
        {
            eprintln!(
                "orangu-server: [gpu-trace] {} GPU submissions for this decode step (pos {start_pos})",
                vulkan.submission_count() - before
            );
        }
        Ok(logits)
    }

    fn batches_decode(&self) -> bool {
        self.backend.as_wgpu().is_some() && !self.is_moe && self.causal
    }

    fn forward_decode_batch(
        &self,
        rows: &mut [crate::engine::arch::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        Ok(self.decode_batch(rows, &[], tokens, None)?.map(|outcomes| {
            outcomes
                .into_iter()
                .map(|outcome| match outcome {
                    ForwardOutcome::Logits(logits) => logits,
                    _ => unreachable!("a batch asked for no sampling returns logits"),
                })
                .collect()
        }))
    }

    fn forward_decode_batch_sampling(
        &self,
        rows: &mut [crate::engine::arch::DecodeRow<'_>],
        tokens: &[u32],
        samples: &[Option<GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<ForwardOutcome>>> {
        self.decode_batch(rows, &[], tokens, Some(samples))
    }

    fn batches_verify(&self) -> bool {
        crate::engine::arch::batch_verify()
            && !self.is_moe
            && self.causal
            && self
                .backend
                .as_wgpu()
                .is_some_and(|v| v.prefill_fused_attention_enabled())
    }

    fn forward_decode_batch_verify(
        &self,
        rows: &mut [crate::engine::arch::DecodeRow<'_>],
        tokens: &[&[u32]],
        samples: &[Option<GreedySampleParams<'_>>],
    ) -> Result<Option<Vec<Vec<ForwardOutcome>>>> {
        if !self.batches_verify() || tokens.len() != rows.len() || samples.len() != rows.len() {
            return Ok(None);
        }
        let widths: Vec<usize> = tokens.iter().map(|t| t.len()).collect();
        let flat: Vec<u32> = tokens.iter().flat_map(|t| t.iter().copied()).collect();
        // Off, a verifying row reads its logits, as a verify on its own does.
        let one_token_only: Vec<Option<GreedySampleParams<'_>>>;
        let samples = if verify_sampled_on_device() {
            samples
        } else {
            one_token_only = samples
                .iter()
                .zip(&widths)
                .map(|(s, &w)| if w == 1 { *s } else { None })
                .collect();
            &one_token_only
        };
        let row_samples = crate::engine::arch::batch_verify_samples(samples, &widths);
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

    /// A verify on its own, each row sampled on the device: the batched
    /// step's pass with one row several tokens wide (`Self::decode_batch`),
    /// its head and samplers after the layers on the device, each row in a
    /// sampler scratch of its own — a token or a few candidates read back a
    /// row instead of its logits.
    fn forward_verify_sampled(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        slot_id: usize,
        samples: &[GreedySampleParams<'_>],
    ) -> Result<Option<Vec<ForwardOutcome>>> {
        if !verify_sampled_on_device()
            || tokens.len() < 2
            || samples.len() != tokens.len()
            || !self.backend.as_wgpu().is_some_and(|v| v.gpu_sample())
        {
            return Ok(None);
        }
        let row_samples: Vec<Option<GreedySampleParams<'_>>> =
            samples.iter().cloned().map(Some).collect();
        let mut rows = [crate::engine::arch::DecodeRow {
            cache,
            pos: start_pos,
            slot: slot_id,
        }];
        self.decode_batch(&mut rows, &[tokens.len()], tokens, Some(&row_samples))
    }

    fn verify_reads_host_rows(&self) -> bool {
        // Even device attention mirrors newly verified rows back to the host.
        // The scheduler must skip drafts when a prefix cannot be restored.
        true
    }

    fn verifies_rows_on_split_devices(&self) -> bool {
        true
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
        Ok(self.all_logits_and_states(cache, tokens, start_pos)?.0)
    }

    /// The post-output-norm hidden state — what the gemma-4 assistant head
    /// reads beside a token (`engine::arch::gemma4_assistant`) — or, with a
    /// DFlash head attached, the inputs of the layers it reads.
    fn mtp_state_width(&self) -> Option<usize> {
        (self.causal && self.config.architecture == "gemma4").then(|| {
            self.state_taps
                .get()
                .map_or(self.config.n_embd, |t| t.len() * self.config.n_embd)
        })
    }

    /// A prompt chunk's last logits and every position's tapped layer
    /// inputs, for a DFlash head (`Self::state_taps`); the assistant head
    /// reads no prompt states.
    fn forward_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        anyhow::ensure!(
            self.causal && self.state_taps.get().is_some(),
            "this model exports no prompt states"
        );
        let n_embd = self.config.n_embd;
        let x = self.scaled_token_embeddings(tokens)?;
        let mut taps = Vec::new();
        let h = self.run_layers_to(
            Some(cache),
            None,
            &[],
            &x,
            tokens,
            start_pos,
            true,
            0..self.layers.len(),
            None,
            None,
            Some(&mut taps),
        )?;
        let mut last = h[(tokens.len() - 1) * n_embd..].to_vec();
        tensor::rmsnorm_inplace(&mut last, &self.output_norm, 1, n_embd, self.rms_eps());
        let mut logits =
            crate::engine::head_split::matmul(self.backend.as_ref(), &last, &self.output_weight);
        if let Some(cap) = self.final_logit_softcapping {
            tensor::softcap_inplace(&mut logits, cap);
        }
        Ok((logits, taps))
    }

    fn forward_all_logits_with_states(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<(Vec<Vec<f32>>, Vec<f32>)> {
        self.all_logits_and_states(cache, tokens, start_pos)
    }

    /// Off unless `ORANGU_MTP_ASSISTANT=1`: the head drafts from the served
    /// model's states, so every step is a verify through the host path that
    /// exports them, and on a model that fits its device that costs more
    /// than the decode steps the accepted guesses save.
    fn load_mtp_head(
        &self,
        loaded: &crate::engine::loader::LoadedModel,
        _backend: &Arc<dyn Backend>,
    ) -> Result<Arc<dyn super::MtpHead>> {
        if loaded.config.architecture == "dflash" {
            anyhow::ensure!(
                self.causal && self.config.architecture == "gemma4",
                "only a gemma4 model exports the layer inputs a dflash draft reads"
            );
            let head = super::dflash::DFlashHead::load(
                loaded,
                super::dflash::Target {
                    tok_embeddings: self.tok_embeddings.clone(),
                    output: self.output_weight.clone(),
                    backend: self.backend.clone(),
                    n_embd: self.config.n_embd,
                    n_layer: self.layers.len(),
                },
            )?;
            let layers = head.target_layers().to_vec();
            anyhow::ensure!(
                self.state_taps.get_or_init(|| layers.clone()) == &layers,
                "a draft head reading other layers is already attached"
            );
            return Ok(Arc::new(head));
        }
        anyhow::ensure!(
            crate::engine::env::flag_on("ORANGU_MTP_ASSISTANT"),
            "the gemma-4 assistant head is off unless ORANGU_MTP_ASSISTANT=1: every step it \
             drafts is a verify through the host path, which costs more than the steps it \
             saves on a model that fits its device"
        );
        Ok(Arc::new(self.assistant_head(loaded)?))
    }

    /// Takes the GPU-argmax fast path only when every one of its
    /// preconditions holds: `tokens.len() == 1` (`Self::record_decode_
    /// forward` is decode-shaped only), a `Vulkan` backend is in use
    /// without `ORANGU_NO_GPU_SAMPLE=1` set (`VulkanBackend::gpu_sample`
    /// — **on by default**; correctness-verified and no measured
    /// end-to-end regression, see that method's own doc comment for the
    /// numbers), the caller actually wants greedy sampling
    /// (`greedy_sample.is_some()`), and this model has **no** final-logit
    /// softcapping configured.
    ///
    /// That last check matters: `tanh`-based softcapping
    /// (`x -> tanh(x / cap) * cap`) is strictly increasing, so it never
    /// changes which logit is the argmax *on its own* — but the real
    /// pipeline doesn't apply it on its own. `Self::forward` applies
    /// softcapping first, then the repeat penalty is applied afterward
    /// (by the caller, over in `engine::generate`) to the *softcapped*
    /// values. Applying the penalty to *raw* values instead (which is all
    /// this fast path does — it has no softcapping step of its own) is
    /// not guaranteed to pick the same token, since the penalty only
    /// touches specific positions and softcapping's squashing changes how
    /// much those positions' *raw* magnitude differs from the rest before
    /// the penalty ever sees them. Rather than prove that reordering is
    /// safe (or unsafe) in general, this simply doesn't take the fast path
    /// at all when softcapping is configured, falling back to the exact
    /// existing CPU-verified pipeline instead — `E2B` and every other
    /// model this project has tested against leave softcapping unset, so
    /// this costs nothing in practice today.
    fn forward_maybe_sampling(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        greedy_sample: Option<GreedySampleParams<'_>>,
        slot_id: usize,
    ) -> Result<ForwardOutcome> {
        // A mixture's decode step alternates between the card and the
        // host's expert turns; the card's clock is held up through it. A
        // dense model's step never leaves the card and arms nothing.
        let _clock = self
            .is_moe
            .then(|| super::hold_clock_for_step(self.backend.as_ref(), tokens.len()))
            .flatten();
        // Raw-Vulkan decode replay (`ORANGU_REPLAY`): capture the
        // forward once, then resubmit the persistent command buffer every token
        // with no `wgpu` submit on the forward — returns logits for the caller
        // to sample (bypasses the GPU-argmax fast path).
        //
        // The capture now covers the *whole* gemma4 forward — the per-layer-
        // embedding (PLE) projection + sub-chain and the `layer_output_scale`
        // dispatch included, with PLE's gathered per-layer
        // embeddings re-uploaded each token as a second host input — so
        // `ORANGU_REPLAY` engages for every gemma variant this backend records,
        // gemma4-E2B (PLE + `layer_output_scale`) included.
        let replay_supported = true;
        // Opt-in (`ORANGU_REPLAY`). The replay path removes the per-token wgpu
        // record/submit, but single-token decode is bound by the `Q4_K`
        // matmul-vec kernel — not by CPU submit — so removing the submit is not
        // the bottleneck. It also pins the captured decode kernel, which
        // suppresses the faster kernel `pipeline_for` would otherwise select, so
        // it is off by default and kept for capture/replay study.
        // `ORANGU_REPLAY_FORCE` still bypasses the support check for debugging
        // incomplete captures.
        let force = crate::engine::env::flag_on("ORANGU_REPLAY_FORCE");
        let replay_on = crate::engine::env::flag_on("ORANGU_REPLAY");
        // MoE models never take the fully-fused Vulkan paths (the fused
        // record path is dense-FFN-only) — they run CPU-orchestrated via
        // `Self::forward`'s `else` branch, so short-circuit to it here.
        if tokens.len() == 1
            && !self.is_moe
            && (force || (replay_supported && replay_on))
            && let Some(vulkan) = self.backend.as_wgpu()
        {
            return self.decode_forward_replay(
                vulkan,
                cache,
                tokens[0],
                start_pos,
                greedy_sample.as_ref(),
                slot_id,
            );
        }
        // A `final_logit_softcapping` model no longer forces the slow CPU
        // path here: the softcap is `cap * tanh(v / cap)`, monotonic, so it
        // can't change the greedy token, and the GPU sample kernel applies it
        // (before the repeat penalty, matching the CPU order) so a softcapped
        // model keeps the single-`u32` readback instead of transferring the
        // whole `[n_vocab]` logits vector to `tanh` it on the CPU every token.
        if tokens.len() == 1
            && !self.is_moe
            && let Some(params) = &greedy_sample
            && let Some(vulkan) = self.backend.as_wgpu()
            && vulkan.gpu_sample()
        {
            let n_embd = self.config.n_embd;
            let token = tokens[0];
            anyhow::ensure!(
                (token as usize) < self.config.n_vocab,
                "token id {token} is out of vocab range"
            );
            let mut x = self.tok_embeddings.row(token as usize).to_vec();
            for v in x.iter_mut() {
                *v *= (n_embd as f32).sqrt();
            }
            // The same record / submit+wait split `Self::forward` logs
            // under `ORANGU_CPU_TIMESTAMPS` — this is the path a served
            // decode step takes, so it is the one whose split matters.
            let cpu_timestamps = std::env::var_os("ORANGU_CPU_TIMESTAMPS").is_some();
            let record_start = cpu_timestamps.then(std::time::Instant::now);
            // The host's turn between two steps: from the previous step's
            // return (token known) to this one's start.
            thread_local! {
                static LAST_RETURN: std::cell::Cell<Option<std::time::Instant>> =
                    const { std::cell::Cell::new(None) };
            }
            let since_return = LAST_RETURN.with(|c| c.get()).map(|t| t.elapsed());
            if cpu_timestamps {
                eprintln!("orangu-server: [cpu-trace] pos {start_pos}: step begins");
            }
            let (mut encoder, logits_buf, logits_offset) =
                self.record_decode_forward(vulkan, cache, token, start_pos, &x, slot_id)?;
            // `GpuInput::Gpu`'s own offset is in elements, not bytes —
            // `logits_offset` (from `Self::record_full_matmul`'s own
            // `CachedOpResources::output_offset`) is always a multiple of 4
            // (the arena's own minimum alignment), so this divides evenly.
            let sample_input = GpuArgmaxSampleInput {
                logits: GpuInput::Gpu(&logits_buf, (logits_offset / 4) as usize),
                n_vocab: self.output_weight.out_dim,
                recent_tokens: params.recent_tokens,
                repeat_penalty: params.repeat_penalty,
                logit_softcap: self.final_logit_softcapping,
            };
            // Per-slot key so two concurrently-decoding sequences never
            // share the cached sample scratch (same rationale as the
            // `slot_id + 1` batch_slot the op cache uses just above).
            let sample_slot = slot_id + 1;
            // Greedy: the winning id. Sampled: the `top_k` candidates.
            let sample_buf = if params.top_k == 0 {
                vulkan.record_argmax_sample(&mut encoder, sample_input, sample_slot)
            } else {
                vulkan.record_topk_sample(&mut encoder, sample_input, params.top_k, sample_slot)
            };
            vulkan.op_stamp_encoder(&mut encoder, "tail.sample");
            vulkan.finish_op_step(&mut encoder);
            let record_elapsed = record_start.map(|t| t.elapsed());
            let submit_start = cpu_timestamps.then(std::time::Instant::now);
            let outcome = if params.top_k == 0 {
                ForwardOutcome::Token(vulkan.submit_and_readback_u32(encoder, &sample_buf))
            } else {
                ForwardOutcome::Candidates(vulkan.submit_and_readback_topk(
                    encoder,
                    &sample_buf,
                    params.top_k,
                ))
            };
            if let (Some(record), Some(submit_start)) = (record_elapsed, submit_start) {
                let submit = submit_start.elapsed();
                eprintln!(
                    "orangu-server: [cpu-trace] pos {start_pos}: since-return {}, record {:.3}ms, submit+wait {:.3}ms, cpu-total {:.3}ms",
                    since_return.map_or("-".to_string(), |d| format!(
                        "{:.3}ms",
                        d.as_secs_f64() * 1000.0
                    )),
                    record.as_secs_f64() * 1000.0,
                    submit.as_secs_f64() * 1000.0,
                    (record + submit).as_secs_f64() * 1000.0
                );
            }
            LAST_RETURN.with(|c| c.set(Some(std::time::Instant::now())));
            // The same report `Self::forward`'s fused branch makes. GPU argmax
            // is on by default, so *this* is the path a real decode step takes
            // — without this, `ORANGU_GPU_TIMESTAMPS` printed nothing at all
            // against a running server while still working in the `forward`
            // path the tests drive.
            if vulkan.gpu_timestamps() {
                vulkan.report_timestamps(start_pos, self.layers.len());
            }
            vulkan.report_op_step(start_pos);
            return Ok(outcome);
        }
        self.forward(cache, tokens, start_pos, slot_id)
            .map(ForwardOutcome::Logits)
    }

    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_tokens = tokens.len();
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();

        // Embedding lookup, scaled by sqrt(n_embd) — same prep `forward`
        // does at its own top; recomputed independently here rather than
        // threaded through, matching `engine::arch::llama::LlamaModel::
        // run_layers`'s own independent-embedding-lookup style.
        let x0 = self.scaled_token_embeddings(tokens)?;

        // A one-shot, whole-prompt pass — no KV cache reuse across calls,
        // same convention `LlamaModel::forward_hidden_states` uses.
        let mut cache = self.new_kv_cache(n_tokens.max(1));
        let mut x = self.run_layers_cpu(&mut cache, &x0, tokens, 0)?;
        tensor::rmsnorm_inplace(&mut x, &self.output_norm, n_tokens, n_embd, eps);
        Ok(x)
    }

    fn post_pool_projection(&self, pooled: Vec<f32>) -> Result<Vec<f32>> {
        if let Some(embd_out) = &self.embd_out {
            return Ok(self.backend.matmul(&pooled, 1, embd_out));
        }
        let Some(dense_2) = &self.dense_2 else {
            return Ok(pooled);
        };
        let mut cur = self.backend.matmul(&pooled, 1, dense_2);
        if let Some(dense_3) = &self.dense_3 {
            cur = self.backend.matmul(&cur, 1, dense_3);
        }
        Ok(cur)
    }
}

impl GemmaModel {
    /// Computes the combined per-layer-embedding input for every token and
    /// layer (`project_per_layer_inputs` + `build_inp_per_layer` in the
    /// reference graph), flattened as `[n_tokens, n_layer, n_embd_per_layer]`
    /// row-major.
    /// The first phase of `compute_per_layer_inputs`: gathers each token's
    /// per-layer embedding row, scaled by `sqrt(per_layer)` —
    /// `[n_tokens, n_layer, per_layer]` row-major, same shape and content
    /// `compute_per_layer_inputs` itself would produce this piece of. Split
    /// out so the decode (`n_tokens == 1`) GPU-fused path
    /// (`VulkanBackend::record_ple_projection`) can reuse it too, without
    /// also running the remaining phases on the CPU (those move to the GPU there
    /// instead) — it's a
    /// tiny embedding-table lookup, cheap enough to stay a plain CPU
    /// gather + upload rather than needing its own GPU kernel.
    /// The tokens' embedding rows, scaled by `sqrt(n_embd)` — every
    /// real-token input path (Gemma never leaves this unscaled outside
    /// multimodal input). Dequantized a token per task.
    fn scaled_token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        use rayon::prelude::*;
        let n_embd = self.config.n_embd;
        let n_vocab = self.config.n_vocab;
        let scale = (n_embd as f32).sqrt();
        let mut x = vec![0f32; tokens.len() * n_embd];
        // A picture's rows (virtual ids past the vocabulary, see
        // `engine::vision`) go in as the projector wrote them, unscaled.
        x.par_chunks_mut(n_embd)
            .zip(tokens.par_iter())
            .try_for_each(|(dst, &tok)| {
                crate::engine::vision::embed_row(tok, n_vocab, dst, |dst| {
                    let row = self.tok_embeddings.row(tok as usize);
                    for (d, r) in dst.iter_mut().zip(row.iter()) {
                        *d = r * scale;
                    }
                })
            })?;
        Ok(x)
    }

    fn gather_per_layer_tok_embd(&self, tokens: &[u32], n_tokens: usize) -> Vec<f32> {
        let per_layer = self.n_embd_per_layer;
        let n_layer = self.layers.len();
        let tok_embd_scale = (per_layer as f32).sqrt();
        let per_layer_tok_embd = self.per_layer_tok_embd.as_ref().expect("checked by caller");

        let row_width = per_layer * n_layer;
        let mut gathered = vec![0f32; n_tokens * row_width];
        // One row per token, dequantized from the table — a chunk's worth
        // is a few million elements, so the tokens go to every core: this
        // was 16 ms of a 512-token chunk's host turn on one.
        use rayon::prelude::*;
        gathered
            .par_chunks_mut(row_width)
            .zip(tokens.par_iter())
            .for_each(|(dst, &tok)| {
                // A picture's rows take the padding token's (id 0).
                let tok = if tok as usize >= self.config.n_vocab {
                    0
                } else {
                    tok
                };
                let row = per_layer_tok_embd.row(tok as usize);
                for (d, r) in dst.iter_mut().zip(row.iter()) {
                    *d = r * tok_embd_scale;
                }
            });
        gathered
    }

    fn compute_per_layer_inputs(
        &self,
        backend: &dyn Backend,
        x_scaled_embd: &[f32],
        tokens: &[u32],
        n_tokens: usize,
    ) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let per_layer = self.n_embd_per_layer;
        let n_layer = self.layers.len();
        let per_layer_projection_scale = 1.0 / (n_embd as f32).sqrt();
        let per_layer_input_scale = 1.0 / 2f32.sqrt();

        let per_layer_model_proj = self
            .per_layer_model_proj
            .as_ref()
            .expect("checked by caller");
        let per_layer_proj_norm = self
            .per_layer_proj_norm
            .as_ref()
            .expect("checked by caller");

        // Project the (already sqrt(n_embd)-scaled) hidden state.
        let mut proj = backend.matmul(x_scaled_embd, n_tokens, per_layer_model_proj);
        for v in proj.iter_mut() {
            *v *= per_layer_projection_scale;
        }
        tensor::rmsnorm_inplace(
            &mut proj,
            per_layer_proj_norm,
            n_tokens * n_layer,
            per_layer,
            self.rms_eps(),
        );

        // Finally, combine with each token's per-layer embedding row and
        // scale — a model without the table (`gemma-embedding2`) takes the
        // projection as it is.
        if self.per_layer_tok_embd.is_some() {
            let gathered = self.gather_per_layer_tok_embd(tokens, n_tokens);
            tensor::add_inplace(&mut proj, &gathered);
            for v in proj.iter_mut() {
                *v *= per_layer_input_scale;
            }
        }
        proj
    }

    /// A MoE gemma4 layer's router logits (`[n_tokens, n_expert]`
    /// row-major), computed the way gemma4.cpp does — deliberately reading
    /// the post-attention residual `attn_out` (`[n_tokens, n_embd]`), *not*
    /// the expert branch's own pre-normed input: a **weightless** RMSNorm,
    /// scaled by `1/sqrt(n_embd)` and multiplied elementwise by the learned
    /// per-dim `ffn_gate_inp.scale`, then projected through the router
    /// (`ffn_gate_inp`).
    ///
    /// `decode` picks the backend entry point: a decode batch's rows are one
    /// per sequence and must not shift with the batch around them, so it
    /// takes [`Backend::matmul_decode`] — see that method's doc comment.
    fn moe_router_logits(
        &self,
        il: usize,
        moe: &GemmaMoe,
        attn_out: &[f32],
        n_tokens: usize,
        decode: bool,
    ) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();
        let scale = 1.0 / (n_embd as f32).sqrt();

        let mut tmp = attn_out.to_vec();
        rmsnorm_weightless_inplace(&mut tmp, n_tokens, n_embd, eps);
        for row in tmp.chunks_mut(n_embd) {
            for (v, s) in row.iter_mut().zip(moe.gate_inp_scale.iter()) {
                *v *= scale * s;
            }
        }
        // `[n_tokens, n_expert]` — one router score per expert per token.
        let t0 = Instant::now();
        let logits = if decode {
            self.backend.matmul_decode(&tmp, n_tokens, &moe.gate_inp)
        } else {
            self.backend.matmul(&tmp, n_tokens, &moe.gate_inp)
        };
        trace_submission(il, "moe_router", n_tokens, t0);
        logits
    }

    /// A MoE gemma4 layer's FFN contribution *before* the shared
    /// `ffn_post_norm` (which the caller applies, exactly as it does for a
    /// dense layer): the elementwise sum of two branches computed off the
    /// same post-attention residual `attn_out` (`[n_tokens, n_embd]`), per
    /// gemma4.cpp's `is_moe_layer` graph:
    /// - a **dense GEGLU "shared" MLP** — this layer's always-present
    ///   `ffn_norm`/`ffn_gate`/`ffn_up`/`ffn_down` (identical to a dense
    ///   layer's FFN), then its own `post_ffw_norm_1`;
    /// - a **routed-expert branch** — `pre_ffw_norm_2` input norm, softmax
    ///   top-`n_expert_used` routing (renormalized over the selected experts,
    ///   the same `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`/`norm_w=true` path
    ///   [`super::qwen35moe`] implements), GELU experts, then its own
    ///   `post_ffw_norm_2`. The routing weights come from
    ///   [`Self::moe_router_logits`] (which reads `attn_out`, not this
    ///   branch's `pre_ffw_norm_2`-normed input).
    ///
    /// `decode` is threaded down to the two backend calls the shared MLP
    /// branch makes, for the reason [`Backend::matmul_decode`] documents.
    /// The routed-expert branch below takes every `(token, expert)` pair as
    /// its own `tensor::dot` already, so it is `n_tokens`-independent by
    /// construction and needs no flag.
    /// Runs `next`'s router on the residual stream as it stands *now*, one
    /// layer early, and records what it would have picked.
    ///
    /// Wrong by exactly the sub-layers it skips — this layer's own FFN and the
    /// next layer's attention — which is the whole question a prefetcher rests
    /// on and the reason `engine::route_ahead` exists to measure it rather
    /// than assume it. Measurement only: nothing acts on the guess yet.
    fn predict_next_routing(&self, next_layer: usize, next: &GemmaMoe, x: &[f32], n_tokens: usize) {
        let n_expert = next.gate_inp.out_dim;
        // `next_layer`, not the current one: the submission this makes
        // belongs to the layer whose router is being run early, and a trace
        // that attributed it to the caller would double-count a layer and
        // leave a hole where the lookahead actually spent the time.
        let logits = self.moe_router_logits(next_layer, next, x, n_tokens, false);
        let predicted: Vec<Vec<usize>> = (0..n_tokens)
            .map(|t| {
                let mut probs = logits[t * n_expert..(t + 1) * n_expert].to_vec();
                tensor::softmax_inplace(&mut probs);
                super::top_k_indices(&probs, self.n_expert_used)
            })
            .collect();
        // Fetch only the narrow head of the prediction, if asked: precision
        // falls off fast with rank, and every expert named costs its bytes
        // whether or not the router agrees later. See
        // `route_ahead::prefetch_width` for the measured curve.
        let width = crate::engine::route_ahead::prefetch_width();
        if width > 0 {
            let mut wanted: Vec<usize> = Vec::new();
            for picks in &predicted {
                for &expert in picks.iter().take(width) {
                    if !wanted.contains(&expert) {
                        wanted.push(expert);
                    }
                }
            }
            let store = crate::engine::expert_store::global();
            match &next.gate_up {
                GemmaExpertGateUp::Fused { gate_up, .. } => store.prefetch(gate_up, &wanted),
                GemmaExpertGateUp::Separate { gate, up, .. } => {
                    store.prefetch(gate, &wanted);
                    store.prefetch(up, &wanted);
                }
            }
            store.prefetch(&next.down_exps, &wanted);
        }
        crate::engine::route_ahead::predict(next_layer, predicted);
    }

    fn moe_ffn_result(
        &self,
        il: usize,
        layer: &GemmaLayer,
        moe: &GemmaMoe,
        attn_out: &[f32],
        n_tokens: usize,
        decode: bool,
    ) -> Vec<f32> {
        // The two branches read the same `attn_out` and are summed at the
        // end, so nothing in one depends on the other — and they use
        // *different processors*: the shared MLP is three device matmuls, the
        // routed branch is host `vecdot` work with one small router matmul in
        // front of it. Run sequentially, each waits out the other, which is
        // why a decode step leaves the GPU engine and the CPU both around 60%
        // idle no matter how many sequences are in flight.
        //
        // `rayon::join` rather than a thread: the routed branch is itself a
        // `par_iter` over experts, so it has to run on the pool that owns
        // those workers, and the shared branch's blocking device polls then
        // occupy one worker while the rest keep evaluating experts. The sum
        // below is in a fixed order and each branch is internally
        // deterministic, so the result does not depend on which finishes
        // first — `rayon::join` returns a pair, not a race. The end-to-end
        // check is `real_model_tests::gemma4_predicts_paris_after_capital_of_france`,
        // which runs the whole forward against real weights.
        //
        // Worth **+8.6% at decode and +9.2% at `pp` 1024** on
        // `gemma-4-26B-A4B`. [`moe_overlap_min_tokens`] keeps the sequential
        // form reachable as the control for that measurement; it is not a
        // tuning knob, because both measured widths agree.
        // **The router runs before the join, not inside it.** It is a device
        // matmul at the head of an otherwise host-side branch, and leaving it
        // in the parallel region put it in a queue behind the shared MLP's
        // submissions on the same device — the two branches use different
        // processors only *after* this point. Measured per token with the
        // overlap on and off, the difference is entirely queueing rather than
        // work: `moe_router` 13.68 ms against 3.11, `moe_shared_down` 21.05
        // against 4.40. Hoisting it costs nothing (it is on the routed
        // branch's critical path either way, since the routing decides which
        // experts run) and hands the join two halves that genuinely do not
        // contend.
        //
        // `ORANGU_MOE_ROUTER_IN_JOIN=1` puts it back inside, as the control
        // for that measurement — the hoist has no other switch, and a change
        // this small is not worth believing on a cross-session comparison.
        let hoist = !crate::engine::env::flag_on("ORANGU_MOE_ROUTER_IN_JOIN");
        let hoisted = hoist.then(|| self.moe_router_logits(il, moe, attn_out, n_tokens, decode));
        let overlap = super::moe_overlap(
            self.backend.as_ref(),
            n_tokens,
            &[&layer.ffn_gate, &layer.ffn_up, &layer.ffn_down],
        );
        if overlap {
            let (mut result, moe_out) = rayon::join(
                || self.moe_shared_mlp(il, layer, moe, attn_out, n_tokens, decode),
                || {
                    let owned = hoisted
                        .is_none()
                        .then(|| self.moe_router_logits(il, moe, attn_out, n_tokens, decode));
                    let logits = hoisted
                        .as_deref()
                        .or(owned.as_deref())
                        .expect("one of the two");
                    self.moe_routed_branch(il, moe, attn_out, n_tokens, logits)
                },
            );
            tensor::add_inplace(&mut result, &moe_out);
            return result;
        }
        let logits =
            hoisted.unwrap_or_else(|| self.moe_router_logits(il, moe, attn_out, n_tokens, decode));
        let mut result = self.moe_shared_mlp(il, layer, moe, attn_out, n_tokens, decode);
        let moe_out = self.moe_routed_branch(il, moe, attn_out, n_tokens, &logits);
        tensor::add_inplace(&mut result, &moe_out);
        result
    }

    /// One token's routed experts as **two host regions**: every selected
    /// expert's gate/up rows in one `CpuBackend::matmul_batch` (one
    /// quantization of the shared input, one ramp and one tail), the
    /// activation per expert, then every expert's down projection in one.
    /// The per-expert path runs each expert's projections as regions of
    /// its own inside a fan-out over experts. Measured level to slightly
    /// behind it (see [`moe_decode_batch_enabled`]); the alternative kept
    /// for the next machine.
    ///
    /// Straight to the CPU backend rather than through `self.backend`: the
    /// experts are host tensors, and a device backend's batch would carry
    /// them across the bus for a token.
    fn routed_experts_one_token(
        &self,
        moe: &GemmaMoe,
        expert_in: &[f32],
        picks: &[(usize, f32)],
    ) -> Vec<Vec<Vec<f32>>> {
        use crate::engine::backend::{Backend as _, CpuBackend};
        let n_embd = self.config.n_embd;
        let (views, n_ff, gate_scale, up_scale): (Vec<(QuantMatrix, QuantMatrix)>, usize, _, _) =
            match &moe.gate_up {
                GemmaExpertGateUp::Fused { gate_up, scale } => {
                    let n_ff = gate_up.out_dim / 2;
                    (
                        picks
                            .iter()
                            .map(|&(e, _)| {
                                let m = gate_up.expert_matrix(e);
                                (m.rows(0, n_ff), m.rows(n_ff, n_ff))
                            })
                            .collect(),
                        n_ff,
                        scale.as_deref(),
                        scale.as_deref(),
                    )
                }
                GemmaExpertGateUp::Separate {
                    gate,
                    up,
                    gate_scale,
                    up_scale,
                } => (
                    picks
                        .iter()
                        .map(|&(e, _)| (gate.expert_matrix(e), up.expert_matrix(e)))
                        .collect(),
                    gate.out_dim,
                    gate_scale.as_deref(),
                    up_scale.as_deref(),
                ),
            };
        let mut ops = Vec::with_capacity(2 * picks.len());
        for (g, u) in &views {
            ops.push(MatmulOp {
                x: expert_in,
                n_tokens: 1,
                w: g,
            });
            ops.push(MatmulOp {
                x: expert_in,
                n_tokens: 1,
                w: u,
            });
        }
        let mut gu = CpuBackend.matmul_batch(&ops).into_iter();
        let mut hidden: Vec<Vec<f32>> = Vec::with_capacity(picks.len());
        for &(e, _) in picks {
            let mut gate = gu.next().expect("one gate per pick");
            let up = gu.next().expect("one up per pick");
            debug_assert_eq!(gate.len(), n_ff);
            if let Some(s) = gate_scale {
                gate.iter_mut().for_each(|v| *v *= s[e]);
            }
            let mut up = up;
            if let Some(s) = up_scale {
                up.iter_mut().for_each(|v| *v *= s[e]);
            }
            tensor::gelu_inplace(&mut gate);
            tensor::mul_inplace(&mut gate, &up);
            hidden.push(gate);
        }
        let downs: Vec<QuantMatrix> = picks
            .iter()
            .map(|&(e, _)| moe.down_exps.expert_matrix(e))
            .collect();
        let down_ops: Vec<MatmulOp<'_>> = downs
            .iter()
            .zip(&hidden)
            .map(|(w, h)| MatmulOp {
                x: h,
                n_tokens: 1,
                w,
            })
            .collect();
        let outs = CpuBackend.matmul_batch(&down_ops);
        vec![
            picks
                .iter()
                .zip(outs)
                .map(|(&(e, weight), mut out)| {
                    debug_assert_eq!(out.len(), n_embd);
                    let scale = moe.down_scale.as_ref().map_or(1.0, |s| s[e]) * weight;
                    out.iter_mut().for_each(|v| *v *= scale);
                    out
                })
                .collect(),
        ]
    }

    /// The dense shared-MLP branch of a MoE layer (GEGLU) — the exact
    /// dense-FFN computation, using this layer's
    /// `ffn_norm`/`ffn_gate`/`ffn_up`/`ffn_down`, then its own
    /// `post_ffw_norm_1`.
    ///
    /// Split out of [`Self::moe_ffn_result`] so it can run beside the routed
    /// branch rather than before it; see that function for why.
    fn moe_shared_mlp(
        &self,
        il: usize,
        layer: &GemmaLayer,
        moe: &GemmaMoe,
        attn_out: &[f32],
        n_tokens: usize,
        decode: bool,
    ) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();
        let mut mlp_normed = attn_out.to_vec();
        tensor::rmsnorm_inplace(&mut mlp_normed, &layer.ffn_norm, n_tokens, n_embd, eps);
        let ops = [
            MatmulOp {
                x: &mlp_normed,
                n_tokens,
                w: &layer.ffn_gate,
            },
            MatmulOp {
                x: &mlp_normed,
                n_tokens,
                w: &layer.ffn_up,
            },
        ];
        let t0 = Instant::now();
        let mut gate_up = if decode {
            self.backend.matmul_batch_decode(&ops)
        } else {
            self.backend.matmul_batch(&ops)
        };
        trace_submission(il, "moe_shared_gate_up", n_tokens, t0);
        let up = gate_up.pop().unwrap();
        let mut gate = gate_up.pop().unwrap();
        tensor::gelu_inplace(&mut gate);
        tensor::mul_inplace(&mut gate, &up);
        let t0 = Instant::now();
        let mut result = if decode {
            self.backend.matmul_decode(&gate, n_tokens, &layer.ffn_down)
        } else {
            self.backend.matmul(&gate, n_tokens, &layer.ffn_down)
        };
        trace_submission(il, "moe_shared_down", n_tokens, t0);
        tensor::rmsnorm_inplace(&mut result, &moe.post_norm_1, n_tokens, n_embd, eps);
        result
    }

    /// The routed-expert branch of a MoE layer, through its own
    /// `post_ffw_norm_2` — everything [`Self::moe_shared_mlp`] is not.
    fn moe_routed_branch(
        &self,
        il: usize,
        moe: &GemmaMoe,
        attn_out: &[f32],
        n_tokens: usize,
        logits: &[f32],
    ) -> Vec<f32> {
        let n_embd = self.config.n_embd;
        let eps = self.rms_eps();

        // Expert input is its own `pre_ffw_norm_2`-normed residual; the
        // routing weights come from the (differently-normed) `attn_out` and
        // are computed by the caller — see `moe_ffn_result` for why the
        // router does not belong inside this branch.
        let mut expert_in = attn_out.to_vec();
        tensor::rmsnorm_inplace(&mut expert_in, &moe.pre_norm_2, n_tokens, n_embd, eps);
        let n_expert = moe.gate_inp.out_dim;

        // Route every token first (cheap, sequential): softmax its logits,
        // take the top `n_expert_used`, renormalize their weights over the
        // selection (clamped like the reference's `ggml_clamp` against a zero
        // denominator). One `(expert, weight)` list per position, in the order
        // the router picked them.
        let mut selection: Vec<Vec<(usize, f32)>> = (0..n_tokens)
            .map(|t| {
                let mut probs = logits[t * n_expert..(t + 1) * n_expert].to_vec();
                tensor::softmax_inplace(&mut probs);
                let mut indexed: Vec<(usize, f32)> = probs.iter().copied().enumerate().collect();
                indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                indexed.truncate(self.n_expert_used);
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
            .collect();

        // Scored before the experts run: this is the routing a lookahead was
        // trying to guess, and the guess is worth nothing once the weights
        // have already been fetched.
        crate::engine::route_ahead::score(il, &selection);

        let mut experts = match &moe.gate_up {
            GemmaExpertGateUp::Fused { gate_up, .. } => {
                moe_stats::LayerRecorder::for_tensors(&[gate_up, &moe.down_exps])
            }
            GemmaExpertGateUp::Separate { gate, up, .. } => {
                moe_stats::LayerRecorder::for_tensors(&[gate, up, &moe.down_exps])
            }
        };
        // Trim to the expert budget before anything is recorded or read.
        match &moe.gate_up {
            GemmaExpertGateUp::Fused { gate_up, .. } => {
                super::apply_expert_budget(&mut selection, gate_up);
                crate::engine::expert_store::read_ahead_selected(
                    &selection,
                    &[gate_up, &moe.down_exps],
                );
            }
            GemmaExpertGateUp::Separate { gate, up, .. } => {
                super::apply_expert_budget(&mut selection, gate);
                crate::engine::expert_store::read_ahead_selected(
                    &selection,
                    &[gate, up, &moe.down_exps],
                );
            }
        }
        for picks in &selection {
            picks.iter().for_each(|&(expert, _)| experts.select(expert));
        }

        // Evaluate each selected expert in parallel — this is the routed
        // FFN's dominant cost and the only part of the MoE forward still on
        // the CPU (per-row `Q*_0` dequant + dot; the shared MLP, attention,
        // and router all dispatch to the GPU backend). One task per *distinct*
        // expert rather than per `(token, expert)` pair: the rows are
        // dequantized once and dotted with every token that routed to this
        // expert. See `super::evaluate_routed_experts`, including why the
        // contributions come back in selection order.
        //
        // The GPU expert path instead batches the three projections across
        // experts, which is the only form of it worth dispatching — see
        // `super::evaluate_routed_experts_batched`. It is expressed over row
        // ranges here because this architecture's gate and up are two halves
        // of one `ffn_gate_up_exps` tensor, and over
        // `super::ExpertProjection::scale` because the per-expert QAT scalars
        // have to land on the projections' outputs either way.
        // Timed as one stage rather than per projection: on the host path it
        // is a `rayon` region, not a submission, and what the trace is for is
        // the split between "the routed branch" and "everything the layer
        // sends to the device around it".
        let t_experts = Instant::now();
        let contribs = if (super::gpu_experts() || super::expert_gemm_wide(selection.len()))
            && self.backend.as_wgpu().is_some()
        {
            let (gate_proj, up_proj) = match &moe.gate_up {
                GemmaExpertGateUp::Fused { gate_up, scale } => {
                    let n_ff = gate_up.out_dim / 2;
                    (
                        super::ExpertProjection {
                            exps: gate_up,
                            first_row: 0,
                            n_rows: n_ff,
                            scale: scale.as_deref(),
                        },
                        super::ExpertProjection {
                            exps: gate_up,
                            first_row: n_ff,
                            n_rows: n_ff,
                            scale: scale.as_deref(),
                        },
                    )
                }
                GemmaExpertGateUp::Separate {
                    gate,
                    up,
                    gate_scale,
                    up_scale,
                } => (
                    super::ExpertProjection {
                        scale: gate_scale.as_deref(),
                        ..super::ExpertProjection::whole(gate)
                    },
                    super::ExpertProjection {
                        scale: up_scale.as_deref(),
                        ..super::ExpertProjection::whole(up)
                    },
                ),
            };
            let down_proj = super::ExpertProjection {
                scale: moe.down_scale.as_deref(),
                ..super::ExpertProjection::whole(&moe.down_exps)
            };
            // The next MoE layer's gate/up stack, for the grouped path to
            // stage while this layer's down projection runs.
            let next = self
                .layers
                .get(il + 1)
                .and_then(|l| l.moe.as_ref())
                .map(|m| match &m.gate_up {
                    GemmaExpertGateUp::Fused { gate_up, .. } => gate_up,
                    GemmaExpertGateUp::Separate { gate, .. } => gate,
                });
            super::evaluate_routed_experts_batched_views(
                self.backend.as_ref(),
                &selection,
                &expert_in,
                n_embd,
                Some(&gate_proj),
                &up_proj,
                &down_proj,
                next,
                Some(super::FusedActivation::Geglu),
                |gate, up| {
                    let mut h = gate.to_vec();
                    tensor::gelu_inplace(&mut h);
                    tensor::mul_inplace(&mut h, up);
                    h
                },
            )
        } else if selection.len() == 1 && moe_decode_batch_enabled() {
            self.routed_experts_one_token(moe, &expert_in, &selection[0])
        } else {
            super::evaluate_routed_experts(&selection, |expert, members| {
                // gate/up projection (fused or separate), dequantized once for
                // every token that routed here. A per-expert `.scale`, if present,
                // multiplies that expert's raw gate/up *output* before the GELU
                // (matches `build_lora_mm_id`) — applied to the dot products
                // below, never folded into the rows here. `(x · row) * s` and
                // `x · (row * s)` are different `f32`s: one rounds a single
                // product, the other rounds every term of the accumulation. The
                // first is what this architecture computed before, so it is what
                // it has to keep computing.
                let inputs: Vec<&[f32]> = members
                    .iter()
                    .map(|&(t, _)| &expert_in[t * n_embd..(t + 1) * n_embd])
                    .collect();

                // The fused tensor's first half is the gate and its second half
                // the up, so the two are one contiguous row range rather than
                // two — **one** `project_expert` call, not two.
                //
                // The rows this reads and the arithmetic on each are
                // identical either way; what the single call removes is the
                // per-call overhead, three times over. Each call opens its own
                // `rayon` region with its own join barrier, claims its own
                // `engine::expert_store` lease over the same expert, and
                // quantizes the *same* activation vector again — `inputs` is
                // byte-identical between the two halves, so the second
                // `quantize_act` recomputed a result the first had already
                // produced. At decode a layer's routed branch was
                // `3 * n_expert_used` regions; this makes it `2 *
                // n_expert_used`.
                let (mut gate, mut up, gate_scale, up_scale) = match &moe.gate_up {
                    GemmaExpertGateUp::Fused { gate_up, scale } => {
                        let n_ff = gate_up.out_dim / 2;
                        let scale = scale.as_ref().map(|s| s[expert]);
                        let both = super::project_expert(
                            self.backend.as_ref(),
                            gate_up,
                            expert,
                            0,
                            2 * n_ff,
                            &inputs,
                        );
                        let mut gate = Vec::with_capacity(both.len());
                        let mut up = Vec::with_capacity(both.len());
                        for mut row in both {
                            // `split_off` rather than two copies: the head
                            // keeps the allocation it already has.
                            let tail = row.split_off(n_ff);
                            gate.push(row);
                            up.push(tail);
                        }
                        (gate, up, scale, scale)
                    }
                    GemmaExpertGateUp::Separate {
                        gate,
                        up,
                        gate_scale,
                        up_scale,
                    } => (
                        super::project_expert(
                            self.backend.as_ref(),
                            gate,
                            expert,
                            0,
                            gate.out_dim,
                            &inputs,
                        ),
                        super::project_expert(
                            self.backend.as_ref(),
                            up,
                            expert,
                            0,
                            up.out_dim,
                            &inputs,
                        ),
                        gate_scale.as_ref().map(|s| s[expert]),
                        up_scale.as_ref().map(|s| s[expert]),
                    ),
                };
                if let Some(scale) = gate_scale {
                    gate.iter_mut()
                        .for_each(|row| row.iter_mut().for_each(|v| *v *= scale));
                }
                if let Some(scale) = up_scale {
                    up.iter_mut()
                        .for_each(|row| row.iter_mut().for_each(|v| *v *= scale));
                }

                let hidden: Vec<Vec<f32>> = gate
                    .into_iter()
                    .zip(up)
                    .map(|(mut gate, up)| {
                        tensor::gelu_inplace(&mut gate);
                        tensor::mul_inplace(&mut gate, &up);
                        gate
                    })
                    .collect();
                let hidden_refs: Vec<&[f32]> = hidden.iter().map(Vec::as_slice).collect();

                // Down projection, then the per-expert down `.scale` (if any) and
                // the routing weight — both scalars, folded into one.
                let down_scale = moe.down_scale.as_ref().map_or(1.0, |s| s[expert]);
                super::project_expert(
                    self.backend.as_ref(),
                    &moe.down_exps,
                    expert,
                    0,
                    moe.down_exps.out_dim,
                    &hidden_refs,
                )
                .into_iter()
                .zip(members)
                .map(|(mut contribution, &(_, weight))| {
                    let dscale = down_scale * weight;
                    contribution.iter_mut().for_each(|v| *v *= dscale);
                    contribution
                })
                .collect()
            })
        };
        trace_submission(il, "moe_experts", n_tokens, t_experts);
        experts.loaded_once_per_distinct_expert();
        experts.commit(n_tokens);

        let mut moe_out = vec![0f32; n_tokens * n_embd];
        for (t, picks) in contribs.iter().enumerate() {
            let dst = &mut moe_out[t * n_embd..(t + 1) * n_embd];
            for contrib in picks {
                for (d, v) in dst.iter_mut().zip(contrib) {
                    *d += v;
                }
            }
        }
        tensor::rmsnorm_inplace(&mut moe_out, &moe.post_norm_2, n_tokens, n_embd, eps);
        moe_out
    }
}

/// Whether `ORANGU_PREFILL_TRACE=1` asked for a wall-clock line around each
/// GPU submission the CPU-orchestrated path makes.
///
/// One predicate rather than one per call site, because the MoE forward is
/// spread over three functions and a trace that covered only the one it
/// started in is what made the routed-FFN submissions invisible.
/// How many layers of a device-resident prefill chunk share one submission
/// — `ORANGU_PREFILL_LAYERS_PER_SUBMIT`, default 4; `0` submits every chain
/// on its own, the control arm.
/// `ORANGU_PREFILL_KV_WAIT=1` makes every KV-owning layer's attention chain
/// wait for its K/V rows before the next layer is recorded, as it did before
/// the rows were left in flight for the chunk — the control arm for that
/// change. Off by default; `0` is off.
/// Whether a dense layer **without** a per-layer-embedding stage stays on
/// the device-resident prefill stream (`ORANGU_PREFILL_STREAM_DENSE`, on
/// unless `0`). Off, the stream is what it was before: only a layer with a
/// PLE stage stays, and every other layer lands its rows on the host and
/// takes its chains one waited-for call at a time — the control arm.
/// Whether a decode token's routed experts run as two host regions
/// (`GemmaModel::routed_experts_one_token`; `ORANGU_MOE_DECODE_BATCH=1`) —
/// off: measured 3.7% *slower* than the per-expert fan-out once the
/// per-32 types had their row-wide kernels (9.8 against 10.1 tok/s on the
/// 26B-A4B), the eight experts in parallel each fanning out over rows
/// being parallelism enough. Kept as the measured alternative.
fn moe_decode_batch_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_MOE_DECODE_BATCH"))
}

/// Whether a mixture-of-experts layer's device half after attention runs
/// as one submission (`ORANGU_MOE_HEAD`, on unless `0`) — the control arm
/// is the five separate calls.
fn moe_head_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_MOE_HEAD"))
}

fn prefill_stream_dense() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on_unless_disabled("ORANGU_PREFILL_STREAM_DENSE"))
}

/// `ORANGU_CPU_TIMESTAMPS`: the host-side phase trace of a decode step and
/// of a prefill chunk.
fn cpu_timestamps() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ORANGU_CPU_TIMESTAMPS").is_some())
}

pub fn prefill_kv_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_PREFILL_KV_WAIT"))
}

/// `ORANGU_PREFILL_PLE_INPUTS=0` computes a chunk's per-layer-embedding
/// inputs on the host, as every chunk did before they were recorded on the
/// device — the control arm for measuring the device form.
fn prefill_stream_ple_inputs() -> bool {
    crate::engine::env::flag_on_unless_disabled("ORANGU_PREFILL_PLE_INPUTS")
}

/// How many layers a prompt's next submission groups on `device`:
/// `configured`, or fewer while it makes way for another request's decode
/// steps there (`generate::prompt_yield_layers`).
pub fn prefill_group_layers(
    configured: usize,
    device: Option<&crate::engine::backend::VulkanBackend>,
) -> usize {
    match crate::engine::generate::prompt_yield_layers(device) {
        Some(layers) if configured > 0 => layers.min(configured),
        _ => configured.max(1),
    }
}

pub fn prefill_layers_per_submit() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_PREFILL_LAYERS_PER_SUBMIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(4)
    })
}

pub fn submission_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::engine::env::flag_on("ORANGU_PREFILL_TRACE"))
}

/// One `[prefill-trace]` line, in the format the layer loop already emits.
///
/// Timing *around* a `Backend::matmul` is an accurate proxy for that
/// submission's own GPU time because every one of them blocks on
/// `device.poll(wait_indefinitely)` before returning — which is also exactly
/// the property that makes the submission count matter.
fn trace_submission(il: usize, stage: &str, n_tokens: usize, started: Instant) {
    if submission_trace() {
        eprintln!(
            "orangu-server: [prefill-trace] layer {il} {stage} n_tokens={n_tokens}: {:.1}ms",
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
}

/// A plain (unweighted) RMSNorm — Gemma4's `Vcur` normalization
/// (`ggml_rms_norm` with no following `ggml_mul` by a learned weight,
/// unlike every other norm in this architecture).
pub fn rmsnorm_weightless_inplace(x: &mut [f32], n_rows: usize, dim: usize, eps: f32) {
    debug_assert_eq!(x.len(), n_rows * dim);
    let norm_row = |row: &mut [f32]| {
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for v in row.iter_mut() {
            *v *= scale;
        }
    };
    // Row-independent, so it parallelises at prefill widths on the same
    // row-count rule `tensor::rmsnorm_inplace` uses; a decode step's single
    // row keeps the serial path and its lower overhead.
    if n_rows >= tensor::PAR_ROWS_THRESHOLD {
        x.par_chunks_mut(dim).for_each(norm_row);
    } else {
        x.chunks_mut(dim).for_each(norm_row);
    }
}

#[cfg(test)]
mod real_model_tests {
    use super::*;
    use crate::engine::arch::ModelForward;
    use crate::engine::backend::vulkan::NO_GPU_SKIP;

    /// Cross-check against real llama.cpp: given the correct token IDs for
    /// "The capital of France is" (BOS=2 prepended, matching real
    /// llama.cpp's `/tokenize?add_special=true` and `/completion` default —
    /// this test feeds token IDs directly, sidestepping the separate,
    /// already-known SentencePiece tokenizer gap), the model should
    /// predict " Paris" (token
    /// 9079) as the single dominant next token, exactly as real llama.cpp's
    /// `/completion` (`n_probs`) does. This is what caught a real bug: the
    /// donor layer for Gemma4's shared-KV layers must be chosen per the
    /// *current* layer's own SWA-ness (SWA and full-attention layers have
    /// different head dims and can't share a cache) — run with
    /// `ORANGU_TEST_MODEL=/path/to.gguf cargo test --release --bin
    /// orangu-server real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn gemma4_predicts_paris_after_capital_of_france() {
        check_predicts_paris(Arc::new(crate::engine::backend::CpuBackend));
    }

    /// A verify taken into a batched step (`forward_decode_batch_verify`)
    /// gives the verifying sequence the logits of its own `forward_verify`
    /// at every position and the decoding one the logits of its own step,
    /// over SWA layers and the layers reading a donor's K/V alike — mixed
    /// rounds with the roles alternating and a rollback after each, then
    /// both sequences verifying, then a solo step on each. To gemma's
    /// floor between its prompt and decode kernels, which is wide: a solo
    /// `forward_verify` is up to rms 0.12 from the same tokens stepped one
    /// by one, a draft row read from the wrong offset 0.67. Run with
    /// `ORANGU_TEST_MODEL=/path/to/gemma-4-E2B.gguf cargo test --release
    /// --bin orangu-server batch_verifies -- --ignored`.
    /// Prompts on the cores, decode on the device: the decode steps' rows
    /// are on the device alone, and a draft verified after them must not
    /// run on the cores over the holes in the host copy. Its logits match
    /// the same tokens verified on a cache that never left the host. Run
    /// with `ORANGU_TEST_MODEL=/path/to/gemma-4-E2B.gguf cargo test
    /// --lib verify_after_device_steps -- --ignored` to keep debug cache
    /// assertions enabled.
    #[test]
    #[ignore]
    fn gemma4_verify_after_device_steps_keeps_to_the_device() {
        let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let mut model =
            GemmaModel::load_with_backend(&loaded, Arc::new(vulkan)).expect("build model");
        model.prefill_backend = Some(Arc::new(crate::engine::backend::CpuBackend));
        let prompt: Vec<u32> = std::iter::once(2)
            .chain((0..40u32).map(|i| 100 + (i * 37) % 2000))
            .collect();
        let steps = [911u32, 57, 1302];
        let draft = [400u32, 12, 808];
        let device_prefix = |slot| {
            let mut cache = model.new_kv_cache(96);
            model
                .forward(&mut cache, &prompt, 0, slot)
                .expect("prefill");
            for (k, &t) in steps.iter().enumerate() {
                model
                    .forward(&mut cache, &[t], prompt.len() + k, slot)
                    .expect("decode step");
            }
            assert!(
                cache.layers.iter().any(|l| l.has_unstaged_device_rows()),
                "the decode steps left rows on the device alone"
            );
            cache
        };
        let mut stepped = device_prefix(0);
        let pos = prompt.len() + steps.len();
        let got = model
            .forward_verify(&mut stepped, &draft, pos, 0)
            .expect("verify after device steps");
        assert!(stepped.host_holds_rows(pos + draft.len()));

        let mut batched = device_prefix(1);
        let mut rows = [crate::engine::arch::DecodeRow {
            cache: &mut batched,
            pos,
            slot: 1,
        }];
        let outcomes = model
            .decode_batch(&mut rows, &[draft.len()], &draft, None)
            .expect("batched verify after device steps")
            .expect("the dense Gemma model takes the batched path");
        assert_eq!(outcomes.len(), draft.len());
        assert!(batched.host_holds_rows(pos + draft.len()));

        let mut host = model.new_kv_cache(96);
        let history: Vec<u32> = prompt.iter().chain(&steps).copied().collect();
        model.forward(&mut host, &history, 0, 0).expect("prefill");
        let want = model
            .forward_verify(&mut host, &draft, pos, 0)
            .expect("verify on the host cache");
        let check_rms = |path: &str, logits: &[&[f32]]| {
            assert_eq!(logits.len(), want.len(), "{path} draft logit count");
            for (k, (&g, w)) in logits.iter().zip(&want).enumerate() {
                let (mut diff2, mut val2) = (0f64, 0f64);
                for (x, y) in g.iter().zip(w) {
                    diff2 += f64::from((x - y) * (x - y));
                    val2 += f64::from(y * y);
                }
                let rms = (diff2 / val2).sqrt();
                println!("{path} draft position {k}: rms {rms:.2e}");
                assert!(rms < 0.25, "{path} draft position {k} rms {rms}");
            }
        };
        let solo_logits: Vec<&[f32]> = got.iter().map(Vec::as_slice).collect();
        let batched_logits: Vec<&[f32]> = outcomes
            .iter()
            .enumerate()
            .map(|(k, outcome)| match outcome {
                crate::engine::arch::ForwardOutcome::Logits(logits) => logits.as_slice(),
                _ => panic!("batched draft position {k}: expected logits outcome"),
            })
            .collect();
        check_rms("solo", &solo_logits);
        check_rms("batched", &batched_logits);
    }

    /// A verify sampled on the device picks, row by row, a token its rows'
    /// logits rank first — up to a near tie, the device head rounding
    /// otherwise than the host's — greedy as one token, sampled as the
    /// largest candidates, largest first. Run with
    /// `ORANGU_TEST_MODEL=/path/to/gemma-4-E2B.gguf cargo test --release
    /// --bin orangu-server verify_sampled -- --ignored`.
    #[test]
    #[ignore]
    fn gemma4_a_verify_sampled_on_the_device_picks_what_its_logits_pick() {
        use crate::engine::arch::{ForwardOutcome, GreedySampleParams};
        let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model = GemmaModel::load_with_backend(&loaded, Arc::new(vulkan)).expect("build model");
        let prompt: Vec<u32> = std::iter::once(2)
            .chain((0..40u32).map(|i| 100 + (i * 37) % 2000))
            .collect();
        let draft = [400u32, 12, 808, 57, 1302];
        let mut base = model.new_kv_cache(96);
        model.forward(&mut base, &prompt, 0, 0).expect("prefill");
        let mut plain = base.duplicate();
        let logits = model
            .forward_verify(&mut plain, &draft, prompt.len(), 0)
            .expect("verify");
        // A pick the host logits put within this of their largest.
        let near_top = |row: &[f32], t: u32| {
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            row[t as usize] >= max - 0.05
        };
        for top_k in [0u32, 8] {
            let mut cache = base.duplicate();
            let params = GreedySampleParams {
                recent_tokens: &[],
                repeat_penalty: 1.0,
                top_k,
            };
            let rows = model
                .forward_verify_sampled(
                    &mut cache,
                    &draft,
                    prompt.len(),
                    0,
                    &vec![params; draft.len()],
                )
                .expect("sampled verify")
                .expect("the device path runs");
            assert_eq!(rows.len(), draft.len());
            for (k, (row, logits)) in rows.iter().zip(&logits).enumerate() {
                match row {
                    ForwardOutcome::Token(t) => {
                        assert!(
                            near_top(logits, *t),
                            "row {k}: greedy pick {t} is not the top"
                        )
                    }
                    ForwardOutcome::Candidates(c) => {
                        assert_eq!(c.len(), top_k as usize);
                        assert!(
                            near_top(logits, c[0].0),
                            "row {k}: first candidate is not the top"
                        );
                        assert!(c.windows(2).all(|w| w[0].1 >= w[1].1));
                    }
                    ForwardOutcome::Logits(_) => panic!("read back whole rows"),
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn gemma4_decode_batch_verifies_a_draft_as_its_own_pass_would() {
        use crate::engine::arch::{DecodeRow, ForwardOutcome};
        let Some(vulkan) = crate::engine::backend::vulkan::VulkanBackend::try_init() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let mut model =
            GemmaModel::load_with_backend(&loaded, Arc::new(vulkan)).expect("build model");
        // Both sides on the device: where the load-time probe sends prompts
        // to the cores, their GEMM quantizes activations the device's
        // passes do not, and the solo side would differ by that, not by
        // the batch.
        model.prefill_backend = None;
        assert!(model.batches_verify(), "this model batches a verify");
        let prompts: [Vec<u32>; 2] = [
            std::iter::once(2)
                .chain((0..40u32).map(|i| 100 + (i * 37) % 2000))
                .collect(),
            std::iter::once(2)
                .chain((0..23u32).map(|i| 300 + (i * 53) % 1700))
                .collect(),
        ];
        let prefilled = || -> Vec<KvCache> {
            prompts
                .iter()
                .enumerate()
                .map(|(i, p)| {
                    let mut cache = model.new_kv_cache(96);
                    model.forward(&mut cache, p, 0, i).expect("prefill");
                    cache
                })
                .collect()
        };
        let compare = |what: &str, b: &[f32], s: &[f32]| {
            let (mut diff2, mut val2) = (0f64, 0f64);
            for (x, y) in b.iter().zip(s) {
                diff2 += f64::from((x - y) * (x - y));
                val2 += f64::from(y * y);
            }
            let rms = (diff2 / val2).sqrt();
            let (ab, as_) = (
                crate::engine::sampling::argmax(b),
                crate::engine::sampling::argmax(s),
            );
            // The batched pick, scored by the solo logits: a near-tie may
            // fall either way.
            let short = s[as_ as usize] - s[ab as usize];
            println!("{what}: rms {rms:.2e}, argmax {ab} / {as_}, {short:.2} short");
            assert!(rms < 0.25, "{what} rms {rms}");
            assert!(
                short <= 0.5,
                "{what} picks a token {short} logits short of the top"
            );
        };
        // A sampled verify row's pick, scored by the solo logits as
        // `compare` scores an argmax.
        let pick_short = |what: &str, o: &ForwardOutcome, s: &[f32]| {
            let ForwardOutcome::Token(t) = o else {
                panic!("{what}: a greedy row reads back its token");
            };
            let top = s[crate::engine::sampling::argmax(s) as usize];
            let short = top - s[*t as usize];
            println!("{what}: sampled {t}, {short:.2} short");
            assert!(
                short <= 0.5,
                "{what} picks a token {short} logits short of the top"
            );
        };
        let greedy = GreedySampleParams {
            recent_tokens: &[],
            repeat_penalty: 1.0,
            top_k: 0,
        };
        let mut solo = prefilled();
        let mut batched = prefilled();
        let mut pos = [prompts[0].len(), prompts[1].len()];
        // Each round: per sequence, its tokens (one: a step; more: a draft)
        // and how many of them it keeps.
        let rounds: [[(Vec<u32>, usize); 2]; 8] = [
            [(vec![911], 1), (vec![1207, 640, 88, 1500, 7], 2)],
            [(vec![57, 1302, 400, 12], 2), (vec![33], 1)],
            [(vec![12], 1), (vec![5, 1606, 7], 3)],
            [(vec![808, 9, 1010], 1), (vec![13], 1)],
            [(vec![14], 1), (vec![11, 1212, 13], 2)],
            [(vec![16, 1717, 18], 2), (vec![15], 1)],
            [(vec![71, 802, 13, 1999], 1), (vec![640, 5, 1201, 77], 2)],
            [(vec![18, 990, 4], 3), (vec![1450, 3, 760, 41, 1102, 9], 1)],
        ];
        for (round, seqs) in rounds.iter().enumerate() {
            let solo_out: Vec<Vec<Vec<f32>>> = (0..2)
                .map(|i| {
                    let tokens = &seqs[i].0;
                    if tokens.len() == 1 {
                        vec![
                            model
                                .forward(&mut solo[i], tokens, pos[i], i)
                                .expect("solo step"),
                        ]
                    } else {
                        model
                            .forward_verify(&mut solo[i], tokens, pos[i], i)
                            .expect("solo verify")
                    }
                })
                .collect();
            // The one-token row first, as the batcher orders them.
            let order: [usize; 2] = if seqs[1].0.len() == 1 { [1, 0] } else { [0, 1] };
            let (lo, hi) = batched.split_at_mut(1);
            let mut caches = [Some(&mut lo[0]), Some(&mut hi[0])];
            let mut rows: Vec<DecodeRow<'_>> = order
                .iter()
                .map(|&i| DecodeRow {
                    cache: caches[i].take().expect("each cache once"),
                    pos: pos[i],
                    slot: i,
                })
                .collect();
            let tokens: Vec<&[u32]> = order.iter().map(|&i| seqs[i].0.as_slice()).collect();
            // Odd rounds sample every row on the device, as a greedy
            // request's verify in the batch does; even ones read logits.
            let sample = (round % 2 == 1).then_some(greedy);
            let out = model
                .forward_decode_batch_verify(&mut rows, &tokens, &[sample, sample])
                .expect("batched verify")
                .expect("the batch serves this model");
            drop(rows);
            for (o, &i) in out.iter().zip(&order) {
                assert_eq!(o.len(), seqs[i].0.len());
                for (k, (b, s)) in o.iter().zip(&solo_out[i]).enumerate() {
                    let what = format!("round {round}: sequence {i} position {k}");
                    match b {
                        ForwardOutcome::Logits(b) => {
                            assert!(sample.is_none(), "{what}: sampled, yet logits came back");
                            compare(&what, b, s);
                        }
                        _ => pick_short(&what, b, s),
                    }
                }
            }
            for i in 0..2 {
                let kept = pos[i] + seqs[i].1;
                if seqs[i].0.len() > 1 {
                    for caches in [&mut solo, &mut batched] {
                        caches[i].truncate(kept).expect("roll back");
                    }
                }
                pos[i] = kept;
            }
        }
        for i in 0..2 {
            let s = model
                .forward(&mut solo[i], &[5], pos[i], i)
                .expect("solo step");
            let b = model
                .forward(&mut batched[i], &[5], pos[i], i)
                .expect("solo step after the batch");
            compare(&format!("sequence {i} after the batch"), &b, &s);
            assert_eq!(batched[i].committed_len(), solo[i].committed_len());
        }
    }

    /// The same end-to-end assertion on a real GGUF, run through
    /// [`MetalBackend`] — a whole prefill (every projection, every norm,
    /// split-k attention, the fused sub-layer chains `Backend::as_wgpu`
    /// unlocks, the output projection) on an Apple GPU, checked against a
    /// prediction llama.cpp independently agrees on.
    ///
    /// The per-`ggml_type` cross-checks in `engine::backend::vulkan`'s test
    /// module already prove the Metal kernels compute the right numbers for
    /// one matmul at a time. This proves the whole model does, which is a
    /// different claim: it is the test that would catch a fused chain
    /// silently producing garbage, or an attention kernel that only looks
    /// right at test-shaped dimensions.
    ///
    /// Skips (rather than fails) with no Metal device, so it is harmless on
    /// the Linux/Windows CI runners; the macOS runner is where it does its
    /// work, and `MetalBackend`'s own unit test is what fails loudly there
    /// if the adapter is missing entirely.
    #[test]
    #[ignore]
    fn gemma4_predicts_paris_after_capital_of_france_metal() {
        let Some(metal) = crate::engine::backend::MetalBackend::try_init() else {
            eprintln!("{NO_GPU_SKIP}");
            return;
        };
        check_predicts_paris(Arc::new(metal));
    }

    /// The next-token distribution on a fixed 28-token context, against
    /// what real `llama.cpp` produces for the same tokens.
    ///
    /// Written to bisect a reported garbling of generated C code —
    /// `-------------------------` runs and `|` where newlines belong — and
    /// it is what showed the *forward pass is not at fault*. Both backends
    /// agree with the reference here:
    ///
    /// ```text
    ///                '\n' (107)      runner-up (2819)
    ///   llama.cpp      -0.238           -1.668
    ///   CpuBackend     -0.284           -1.539
    ///   Vulkan         -0.293           -1.484
    /// ```
    ///
    /// The cause was `SamplingParams::default()`'s `repeat_penalty`, then
    /// `1.1` over `repeat_last_n: 64`: `'\n'` occurs four times in this very
    /// prompt, and penalising it drops it below `2819` — which is exactly
    /// the token the server emitted. In code, where the newline is by far
    /// the most repeated token, that is what substitutes rule-off runs for
    /// line breaks. The default is now `1.0`; see that `Default` impl.
    ///
    /// So this test guards the *engine* side of that boundary: if it ever
    /// stops matching the reference, the forward pass has regressed and the
    /// sampler is not the explanation. `ORANGU_TEST_BACKEND=vulkan` picks
    /// the GPU, `ORANGU_TEST_KV_CAPACITY` resizes the cache, and
    /// `ORANGU_TEST_NO_BOS` drops the leading BOS — all three were bisection
    /// controls and all three are worth keeping, the last especially:
    /// dropping BOS *does* reproduce the wrong answer, so a future BOS
    /// regression would look exactly like this bug.
    ///
    /// The KV estimate a requested context is priced from, before the
    /// model is built, is the cache the built model allocates — per-layer
    /// heads and head widths included. Run with `ORANGU_TEST_MODEL=… cargo
    /// test --release --bin orangu-server kv_estimate -- --ignored`.
    #[test]
    #[ignore]
    fn kv_estimate_before_building_matches_the_built_cache() {
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build");
        // At two contexts, so both halves of the estimate are checked: the
        // rings are full at 8192 and capped by the context at 300.
        for context in [300usize, 8192] {
            let estimate =
                kv_elements_per_token(&loaded) * context + kv_fixed_elements(&loaded, context);
            let cache = model.new_kv_cache(context);
            let built: usize = cache
                .layers
                .iter()
                .map(|layer| layer.mirror_rows_at(context) * layer.kv_dim() * 2)
                .sum();
            assert_eq!(
                estimate, built,
                "estimate {estimate} vs the built cache's {built} at {context} tokens"
            );
        }
    }

    /// Run with `ORANGU_TEST_MODEL=… cargo test --release --bin
    /// orangu-server gemma4_next_token -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn gemma4_next_token_matches_the_reference_distribution() {
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        // `ORANGU_TEST_BACKEND=vulkan` runs the identical context through the
        // GPU instead, so the two halves of the bisect differ in the backend
        // and in nothing else — not the server, not sampling, not who owns
        // the KV cache. One process per run rather than both in one, because
        // `wgpu` wants a single device per process.
        let backend: Arc<dyn crate::engine::backend::Backend> =
            if std::env::var("ORANGU_TEST_BACKEND").as_deref() == Ok("vulkan") {
                match crate::engine::backend::vulkan::VulkanBackend::try_init() {
                    Some(vulkan) => Arc::new(vulkan),
                    None => {
                        eprintln!("{NO_GPU_SKIP}");
                        return;
                    }
                }
            } else {
                Arc::new(crate::engine::backend::CpuBackend)
            };
        let model = GemmaModel::load_with_backend(&loaded, backend).expect("build model");

        // `"/**\n * Function: deleteNode\n * ---------------------\n * Deletes
        // a node from a doubly linked list.\n * "`, as both engines tokenize
        // it, with the BOS the server prepends.
        let mut tokens: Vec<u32> = vec![
            2, 5673, 107, 808, 12939, 236787, 9311, 4740, 107, 808, 236743, 2819, 30104, 107, 808,
            1783, 59700, 496, 5349, 699, 496, 85233, 12809, 1694, 236761, 107, 808, 236743,
        ];
        // `ORANGU_TEST_NO_BOS=1` drops the leading BOS. Real `llama.cpp`
        // logs `override 'tokenizer.ggml.add_bos_token' to 'true' for
        // Gemma4` on this file, i.e. the GGUF asks for no BOS and the
        // reference overrides it — so whether one is prepended is a genuine
        // difference between implementations, not a detail.
        if std::env::var("ORANGU_TEST_NO_BOS").is_ok() {
            tokens.remove(0);
        }
        eprintln!("tokens = {} (bos = {})", tokens.len(), tokens[0] == 2);
        // Cache capacity is a variable, not a detail: this architecture has
        // sliding-window layers whose geometry is sized from it, and the
        // server runs a far larger context than a test's usual 64.
        let capacity: usize = std::env::var("ORANGU_TEST_KV_CAPACITY")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64);
        eprintln!("kv capacity = {capacity}");
        let mut cache = model.new_kv_cache(capacity);
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");

        // Log-softmax, so the numbers are directly comparable to the
        // reference logprobs quoted above rather than to raw logits.
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = logits.iter().map(|v| (v - max).exp()).sum();
        let log_z = max + sum_exp.ln();
        let mut ranked: Vec<(usize, f32)> = logits
            .iter()
            .copied()
            .enumerate()
            .map(|(i, v)| (i, v - log_z))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        eprintln!("CpuBackend top-8 (token id, logprob):");
        for (id, lp) in ranked.iter().take(8) {
            eprintln!("  {id:>7}  {lp:.3}");
        }
        const NEWLINE: usize = 107;
        const RUNNER_UP: usize = 2819;
        let rank_of_newline = ranked.iter().position(|(id, _)| *id == NEWLINE);
        eprintln!(
            "top-1 = {}, '\\n' (107) at rank {rank_of_newline:?}",
            ranked[0].0
        );
        if std::env::var("ORANGU_TEST_NO_BOS").is_ok() {
            // The control: without BOS the model genuinely prefers 2819, which
            // is what makes this a useful guard rather than a tautology.
            assert_eq!(ranked[0].0, RUNNER_UP, "no-BOS context should prefer 2819");
            return;
        }
        assert_eq!(
            ranked[0].0, NEWLINE,
            "forward pass disagrees with llama.cpp on this context; the sampler \
             is not in play here, so this is the engine"
        );
    }

    /// On the CPU, how far a batch of tokens through the first `l` layers
    /// lands from the same tokens one at a time, for every `l` — the depth
    /// where the two paths part is where to look. Printed, not bounded:
    /// the two take different kernels.
    /// `ORANGU_TEST_MODEL=… cargo test --release --bin orangu-server
    /// batch_against_steps_by_depth -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn cpu_batch_against_steps_by_depth() {
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        let n_embd = model.config.n_embd;
        let tokens: Vec<u32> = vec![2, 818, 5279, 529, 7001, 563, 9079, 236761, 669, 5279];
        let n = tokens.len();
        let x = model.embed(&tokens).expect("embed");
        for l in 1..=model.config.n_layer {
            let mut cache = model.new_kv_cache(n + 1);
            let batch = model
                .forward_layers(&mut cache, x.clone(), &tokens, 0..l, 0)
                .expect("batch");
            let mut cache = model.new_kv_cache(n + 1);
            let mut stepped = Vec::new();
            for (pos, &tok) in tokens.iter().enumerate() {
                let xt = x[pos * n_embd..(pos + 1) * n_embd].to_vec();
                stepped.extend(
                    model
                        .forward_layers(&mut cache, xt, &[tok], 0..l, pos)
                        .expect("step"),
                );
            }
            let worst = batch
                .chunks_exact(n_embd)
                .zip(stepped.chunks_exact(n_embd))
                .map(|(a, b)| {
                    let mag = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
                    a.iter().zip(b).fold(0f32, |m, (p, q)| m.max((p - q).abs())) / mag
                })
                .fold(0f32, f32::max);
            println!("layers 0..{l:>2}: worst row {worst:.3e}");
        }
    }

    fn check_predicts_paris(backend: Arc<dyn crate::engine::backend::Backend>) {
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model = GemmaModel::load_with_backend(&loaded, backend).expect("build model");

        let mut cache = model.new_kv_cache(64);
        let tokens: Vec<u32> = vec![2, 818, 5279, 529, 7001, 563];
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");
        let (top_id, _) = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .unwrap();
        assert_eq!(top_id, 9079, "expected ' Paris' (9079) as top prediction");
    }

    /// Regression guard for **dense gemma-4 with a per-layer
    /// `attention.head_count_kv` array** — `gemma-4-12B` and `gemma-4-31B`,
    /// whose full-attention layers use far fewer KV heads than their SWA
    /// layers (12B: 1 vs 8; 31B: 4 vs 16). If [`GemmaLayer::n_head_kv`] ever
    /// regresses to the scalar `head_count` fallback, every full-attention
    /// layer's GQA grouping is wrong and the logits collapse to a flat,
    /// near-tie mush (observed top-gap ~0.05, with reserved/whitespace ids
    /// winning) instead of a confident prediction.
    ///
    /// Rather than a specific argmax (these instruct models pick different
    /// raw-completion tokens — 12B ` a`, 31B ` France`), the invariant is
    /// *confidence*: fed "Paris is the capital of"
    /// (`[2, 50429, 563, 506, 5279, 529]`, same Gemma tokenizer, ids fed
    /// directly), a correctly-wired forward puts its top token well clear of
    /// the runner-up. Verified against real `llama-server` `/completion`,
    /// which is likewise confident here (12B ` a` at logprob -0.08, gap ~4;
    /// 31B/`E4B` ` France`, gap 8+). The bar (top − second ≥ 2.0 raw logits)
    /// sits far above a broken run's flat spread and far below every healthy
    /// model's margin. Run with `ORANGU_TEST_PLKV_MODEL=/path/to/
    /// gemma-4-{12B,31B}.gguf cargo test --release --bin orangu-server
    /// real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn gemma4_per_layer_kv_dense_is_confident() {
        let path = std::env::var("ORANGU_TEST_PLKV_MODEL").expect("set ORANGU_TEST_PLKV_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        assert!(
            !model.is_moe,
            "ORANGU_TEST_PLKV_MODEL should be a dense per-layer-KV model (12B/31B)"
        );
        assert!(
            model.layers.iter().any(|l| l.n_head_kv != model.n_head),
            "expected a per-layer head_count_kv array (some layer with n_head_kv != n_head)"
        );

        let mut cache = model.new_kv_cache(64);
        let tokens: Vec<u32> = vec![2, 50429, 563, 506, 5279, 529];
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");
        let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let gap = ranked[0].1 - ranked[1].1;
        assert!(
            gap >= 2.0,
            "expected a confident prediction (top {} ahead by >=2.0), got gap {gap:.3}; \
             ranked[..5]={:?} — a flat top usually means per-layer head_count_kv regressed",
            ranked[0].0,
            &ranked[..5]
        );
    }

    /// The MoE sibling of the test above, for `gemma-4-26B-A4B`
    /// (`unsloth/gemma-4-26B-A4B-it-qat-GGUF`): exercises the routed-expert
    /// FFN path (dense shared MLP + softmax top-k experts, fused
    /// `ffn_gate_up_exps` + per-expert down `.scale`, `moe_ffn_result`)
    /// against real llama.cpp. The 26B-A4B uses the same Gemma tokenizer, so
    /// "The capital of France is" tokenizes to the identical ids (BOS=2
    /// prepended) as the dense test's; ids are fed directly to sidestep the
    /// tokenizer. Also asserts the model actually took the MoE path
    /// (`is_moe`), so a checkpoint that silently loaded dense-only wouldn't
    /// pass by accident.
    ///
    /// The bar is the **top-2 token set**, not the single argmax, because on
    /// this exact prompt the top two are a genuine near-tie that real
    /// llama.cpp resolves the *other* way — verified directly against
    /// `llama-server`'s `/completion` (`n_probs`) on this same GGUF: it
    /// returns ` Paris` (9079) at logprob -1.1775 then ` the` (506) at
    /// -1.2291 (Paris ahead by 0.05), with `.`/`\n`/` a` next. orangu
    /// produces the *identical ranking* except ` the` and ` Paris` swap at
    /// the very top (` the` ahead by ~0.07) — the two straddle a ~0.05-0.07
    /// gap, and orangu lands on the far side of it because llama.cpp's CPU
    /// `ggml_gelu` rounds through an f16 lookup table while this engine keeps
    /// GELU in full f32 (harmless everywhere the top logit isn't a tie — the
    /// dense test above, not a tie, matches llama.cpp's argmax exactly). So
    /// asserting a single argmax here would be asserting an f16-rounding
    /// artifact; the meaningful, stable invariant is that the forward puts
    /// exactly `{9079, 506}` on top, clear of the rest. Run with
    /// `ORANGU_TEST_MOE_MODEL=/path/to/gemma-4-26B-A4B.gguf cargo test
    /// --release --bin orangu-server real_model_tests -- --ignored` (a
    /// 26B-param model — expect several minutes on this engine's scalar
    /// per-row dequant).
    #[test]
    #[ignore]
    fn gemma4_moe_ranks_paris_and_the_after_capital_of_france() {
        let path = std::env::var("ORANGU_TEST_MOE_MODEL").expect("set ORANGU_TEST_MOE_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        assert!(
            model.is_moe,
            "ORANGU_TEST_MOE_MODEL should be a MoE (A4B) checkpoint, but no layer had \
             ffn_gate_inp"
        );

        let mut cache = model.new_kv_cache(64);
        let tokens: Vec<u32> = vec![2, 818, 5279, 529, 7001, 563];
        let logits = model.forward(&mut cache, &tokens, 0, 0).expect("forward");
        let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let top2: std::collections::HashSet<usize> = ranked[..2].iter().map(|&(i, _)| i).collect();
        assert_eq!(
            top2,
            std::collections::HashSet::from([9079usize, 506usize]),
            "expected the top-2 next tokens to be {{' Paris' 9079, ' the' 506}} (matching real \
             llama.cpp's top-2), got ranked[..5]={:?}",
            &ranked[..5]
        );
    }

    /// Cross-check against real llama.cpp (build 9959, `ggml-org/
    /// embeddinggemma-300M-GGUF:Q8_0`, `llama-server --embedding --pooling
    /// mean --ctx-size 2048`): tokenizing "The quick brown fox jumps over
    /// the lazy dog" via real llama.cpp's own `/tokenize?add_special=true`
    /// gives token ids `[2, 818, 3823, 8864, 37423, 38167, 1024, 506,
    /// 31770, 4799, 1]` — BOS=2 *and* EOS=1, since `embeddinggemma`'s
    /// `add_bos_token`/`add_eos_token` are both `true` (this is what
    /// motivated `Tokenizer::encode_for_embedding`, not just `encode`).
    /// `/embedding` on that same content returns the 768-value, L2-
    /// normalized vector in `testdata/embeddinggemma_reference.csv`.
    ///
    /// Feeds those exact token ids directly (sidestepping the tokenizer,
    /// matching this file's other real-model tests' convention) and runs
    /// this module's full non-causal path — symmetric-windowed SWA on 20 of
    /// 24 layers, `1/sqrt(head_dim)` attention scale, mean pooling,
    /// `dense_2`/`dense_3`, L2 norm — checking cosine similarity against
    /// the real vector rather than exact equality (independent Q8_0
    /// dequant and f32 accumulation-order implementations, not the same
    /// code path reordered). Run with `ORANGU_TEST_EMBEDDING_MODEL=/path/
    /// to/embeddinggemma-300M-Q8_0.gguf cargo test --release --bin
    /// orangu-server real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn gemma_embedding_matches_real_llama_cpp() {
        let path =
            std::env::var("ORANGU_TEST_EMBEDDING_MODEL").expect("set ORANGU_TEST_EMBEDDING_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        assert_eq!(loaded.config.architecture, "gemma-embedding");

        let tokens: Vec<u32> = vec![2, 818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 1];
        let n_embd = model.config().n_embd;
        let hidden = model
            .forward_hidden_states(&tokens)
            .expect("forward_hidden_states");
        assert_eq!(hidden.len(), tokens.len() * n_embd);

        let mut pooled = vec![0f32; n_embd];
        for row in hidden.chunks(n_embd) {
            for (p, v) in pooled.iter_mut().zip(row.iter()) {
                *p += v;
            }
        }
        for v in pooled.iter_mut() {
            *v /= tokens.len() as f32;
        }
        let mut pooled = model
            .post_pool_projection(pooled)
            .expect("post_pool_projection");
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in pooled.iter_mut() {
            *v /= norm;
        }

        let Some(csv) = crate::engine::arch::read_reference_fixture("embeddinggemma_reference.csv")
        else {
            return;
        };
        let reference: Vec<f32> = csv
            .trim()
            .split(',')
            .map(|v| v.parse().expect("reference fixture value"))
            .collect();
        assert_eq!(
            reference.len(),
            n_embd,
            "reference fixture has wrong length"
        );

        // 0.85, not something tighter, because this is a real cross-
        // implementation comparison (independent Q8_0 dequant, independent
        // f32 accumulation order over 24 layers, then a 4x-wide dense_2
        // expansion that amplifies small input differences) — not a GPU-
        // vs-CPU comparison of the *same* code path this project's other
        // tolerance-based checks use. A genuine structural bug (wrong
        // attention masking, wrong scale, wrong pooling) was ruled out by
        // varying each suspect independently (attention_scale 1.0 vs 1/
        // sqrt(head_dim), the SWA layer pattern's `dense_first` true vs
        // false) and observing the final cosine barely move (0.929-0.931)
        // — a real structural mismatch would show much more sensitivity to
        // getting these right. Also confirmed (the hard way): `llama-
        // server --pooling none`'s per-token output is *not* the raw pre-
        // dense hidden state — `llm_graph_context::build_dense_out` runs
        // unconditionally whenever `cparams.embeddings` is set and dense
        // tensors exist, regardless of pooling type, so it's already
        // dense-projected too.
        let cosine: f32 = pooled.iter().zip(&reference).map(|(a, b)| a * b).sum();
        assert!(
            cosine > 0.85,
            "cosine similarity to real llama.cpp's embedding was only {cosine}, expected > 0.85"
        );
    }

    /// `gemma-embedding2` against upstream `llama.cpp`'s `llama-embedding
    /// --pooling mean --embd-normalize 2` on `unsloth/embeddinggemma-2-GGUF:
    /// Q8_0`, same sentence and token ids as the test above. Exercises the
    /// gemma4-style block run bidirectionally, per-layer inputs from the
    /// projection alone, and `output.weight` applied after pooling. Both
    /// sides read the same Q8_0 weights, so the vectors agree to ~0.9996 —
    /// the bar is set just under that. Run with
    /// `ORANGU_TEST_EMBEDDING2_MODEL=/path/to/embeddinggemma-2-Q8_0.gguf
    /// cargo test --release --bin orangu-server real_model_tests -- --ignored`.
    #[test]
    #[ignore]
    fn gemma_embedding2_matches_real_llama_cpp() {
        let path = std::env::var("ORANGU_TEST_EMBEDDING2_MODEL")
            .expect("set ORANGU_TEST_EMBEDDING2_MODEL");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        assert_eq!(loaded.config.architecture, "gemma-embedding2");

        let tokens: Vec<u32> = vec![2, 818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 1];
        let n_embd = model.config().n_embd;
        let hidden = model
            .forward_hidden_states(&tokens)
            .expect("forward_hidden_states");
        assert_eq!(hidden.len(), tokens.len() * n_embd);

        let mut pooled = vec![0f32; n_embd];
        for row in hidden.chunks(n_embd) {
            for (p, v) in pooled.iter_mut().zip(row.iter()) {
                *p += v;
            }
        }
        for v in pooled.iter_mut() {
            *v /= tokens.len() as f32;
        }
        let mut pooled = model
            .post_pool_projection(pooled)
            .expect("post_pool_projection");
        let norm = pooled.iter().map(|v| v * v).sum::<f32>().sqrt();
        for v in pooled.iter_mut() {
            *v /= norm;
        }

        let Some(csv) =
            crate::engine::arch::read_reference_fixture("embeddinggemma2_reference.csv")
        else {
            return;
        };
        let reference: Vec<f32> = csv
            .trim()
            .split(',')
            .map(|v| v.parse().expect("reference fixture value"))
            .collect();
        assert_eq!(
            reference.len(),
            pooled.len(),
            "reference fixture has wrong length"
        );
        let cosine: f32 = pooled.iter().zip(&reference).map(|(a, b)| a * b).sum();
        assert!(
            cosine > 0.999,
            "cosine similarity to real llama.cpp's embedding was only {cosine}, expected > 0.999"
        );
    }

    /// The DFlash draft's first token against the token the model then
    /// emits, each draft made from the context the model's own tapped layer
    /// inputs cached and the token it is about to read. Every guess is
    /// verified, so a draft wired wrongly still yields the right answer,
    /// only no faster: taps from the wrong layers, a context row a position
    /// out, or a causal mask over the block all leave it guessing far less
    /// often. Run with `ORANGU_TEST_MODEL=/path/to/gemma-4-12b-it-Q4_K_M.gguf
    /// ORANGU_TEST_DFLASH=/path/to/gemma4-12B-it-DFlash-Q4_K_M.gguf cargo
    /// test --release --bin orangu-server dflash_head -- --ignored
    /// --nocapture`.
    #[test]
    #[ignore]
    fn the_dflash_head_guesses_what_the_model_goes_on_to_say() {
        const STEPS: usize = 24;
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let head_path = std::env::var("ORANGU_TEST_DFLASH").expect("set ORANGU_TEST_DFLASH");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
        let tokenizer =
            crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("build tokenizer");
        let backend: Arc<dyn Backend> = Arc::new(crate::engine::backend::CpuBackend);
        let model = GemmaModel::load_with_backend(&loaded, backend.clone()).expect("build model");
        let head_loaded =
            LoadedModel::open_head(std::path::Path::new(&head_path)).expect("load head");
        let head = model
            .load_mtp_head(&head_loaded, &backend)
            .expect("build head");
        let width = head.state_width();
        assert_eq!(model.mtp_state_width(), Some(width));

        // A chat turn, as the server renders one with thinking off: on raw
        // text the instruction-tuned 12B degenerates (" a a a …") whatever
        // drafts for it.
        let prompt = tokenizer.encode(
            "<|turn>user\nList the months of the year, separated by commas.<turn|>\n\
             <|turn>model\n<|channel>thought\n<channel|>",
            true,
        );
        let n = prompt.len();
        let mut cache = model.new_kv_cache(256);
        let mut context = head.new_kv_cache(256);
        let (logits, states) = model
            .forward_with_states(&mut cache, &prompt, 0, 0)
            .expect("prefill");
        // Each prompt token with the state behind it, as a catch-up pairs
        // them: position 0 with the zero row.
        let mut paired = vec![0f32; width];
        paired.extend_from_slice(&states[..(n - 1) * width]);
        head.forward(&mut context, &prompt, &paired, 0, 0)
            .expect("cache the prompt");
        let mut behind = states[(n - 1) * width..].to_vec();
        let mut next = crate::engine::sampling::argmax(&logits);
        let (mut accepted, mut tried) = (0usize, 0usize);
        for pos in (n..).take(STEPS) {
            head.forward(&mut context, &[next], &behind, pos, 0)
                .expect("cache the last row");
            let guess = head
                .draft_block(&mut context, next, pos, 2, 0)
                .expect("draft");
            assert_eq!(guess.len(), 2, "a whole context drafts a whole block");
            let (logits, produced) = model
                .forward_all_logits_with_states(&mut cache, &[next], pos, 0)
                .expect("decode");
            next = crate::engine::sampling::argmax(&logits[0]);
            behind = produced;
            if tokenizer.is_special(next) {
                break;
            }
            tried += 1;
            if guess[0] == next {
                accepted += 1;
            }
            eprintln!(
                "pos {pos}: model {:?}, draft {:?}{}",
                tokenizer.decode(&[next]),
                tokenizer.decode(&guess),
                if guess[0] == next {
                    "  <-- accepted"
                } else {
                    ""
                },
            );
        }
        eprintln!("acceptance: {accepted}/{tried}");
        assert!(
            tried >= STEPS / 2,
            "the model ended its text after {tried} tokens"
        );
        // Wired correctly it agrees on 21 of 22 here; with each context row
        // cached a position out, on 10.
        assert!(
            accepted * 4 >= tried * 3,
            "the draft agreed with the model {accepted} times out of {tried}"
        );
    }

    /// The gemma-4 assistant head guesses, step after step, the token the
    /// model then emits — the only check that tells a head wired correctly
    /// from one wired plausibly, since every guess is verified and a broken
    /// head still yields the right answer, only no faster. The head reads
    /// the served model's own cache at the position the model is about to
    /// fill, so this steps the model through the same host path its
    /// verifies take. The pair concatenated the wrong way round, or a block
    /// reading another layer's rows, fails it; a query rotated a position
    /// off does not, since on text this regular the head guesses as well
    /// one position out. Run with `ORANGU_TEST_MODEL=/path/to/gemma-4-E2B.gguf
    /// ORANGU_TEST_MTP=/path/to/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf cargo test
    /// --release --bin orangu-server assistant_head -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn the_assistant_head_guesses_what_the_model_goes_on_to_say() {
        use crate::engine::arch::MtpHead;
        const STEPS: usize = 32;
        let path = std::env::var("ORANGU_TEST_MODEL").expect("set ORANGU_TEST_MODEL");
        let head_path = std::env::var("ORANGU_TEST_MTP").expect("set ORANGU_TEST_MTP");
        let loaded = LoadedModel::open(std::path::Path::new(&path)).expect("load model");
        let gguf = crate::gguf::GgufFile::open(std::path::Path::new(&path)).expect("open gguf");
        let tokenizer =
            crate::engine::tokenizer::Tokenizer::from_gguf(&gguf).expect("build tokenizer");
        let model =
            GemmaModel::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
                .expect("build model");
        let head_loaded =
            LoadedModel::open_head(std::path::Path::new(&head_path)).expect("load head");
        let head = model.assistant_head(&head_loaded).expect("build head");
        let width = head.state_width();

        // A continuation that stays in text: the model goes on through the
        // months, where a turn-ending prompt would have it repeat a control
        // token any head guesses.
        let prompt = tokenizer.encode(
            "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday. January, \
             February, March,",
            true,
        );
        let n = prompt.len();
        let mut cache = model.new_kv_cache(256);
        let (logits, states) = model
            .forward_all_logits_with_states(&mut cache, &prompt, 0, 0)
            .expect("prefill");
        let mut next = crate::engine::sampling::argmax(&logits[n - 1]);
        let mut state = states[(n - 1) * width..].to_vec();
        let (mut accepted, mut tried) = (0usize, 0usize);
        for pos in (n..).take(STEPS) {
            // The head's guess at the token after `next`, from `next` and
            // the state behind it, before the model has read `next`.
            let step = head
                .forward_served(&cache, next, &state, pos)
                .expect("head step")
                .expect("every row the head reads is on the host");
            let guess = crate::engine::sampling::argmax(&step.logits);
            let (logits, produced) = model
                .forward_all_logits_with_states(&mut cache, &[next], pos, 0)
                .expect("decode");
            next = crate::engine::sampling::argmax(&logits[0]);
            state = produced;
            if tokenizer.is_special(next) {
                break;
            }
            tried += 1;
            if guess == next {
                accepted += 1;
            }
            eprintln!(
                "pos {pos}: model {:?}, head {:?}{}",
                tokenizer.decode(&[next]),
                tokenizer.decode(&[guess]),
                if guess == next { "  <-- accepted" } else { "" },
            );
        }
        eprintln!("acceptance: {accepted}/{tried}");
        assert!(
            tried >= STEPS / 2,
            "the model ended its text after {tried} tokens"
        );
        assert!(
            accepted * 3 >= tried,
            "the head agreed with the model {accepted} times out of {tried}; a head wired \
             correctly agrees on most of a factual continuation and one wired wrongly almost \
             never"
        );
    }
}
