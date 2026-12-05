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

//! Mistral Large 4 (`general.architecture = "mistral-large4"`), e.g.
//! `unsloth/Mistral-Large-4-1T-A52B-GGUF`.
//!
//! Despite the name, the block is not `mistral3`'s: it is the DeepSeek
//! sparse-attention decoder `glm-dsa` is — absorbed multi-head latent
//! attention over a compressed key/value cache, a per-token lightning
//! indexer choosing which positions each layer attends, one leading dense
//! FFN block and then routed experts with an always-on shared one. It runs
//! on that same trunk, [`engine::arch::dsa`](super::dsa). What it shares
//! with `mistral3` is its rotary convention: YaRN read through
//! [`super::position::yarn_rope_params`], NORM pairing, and the
//! `log(pos + 1)` basis of upstream's attention-temperature input.
//!
//! Six things set it apart from `glm-dsa`, every one declared in the file:
//!
//! 1. **No query LoRA.** `attn_q` projects the layer input straight to the
//!    heads, so the indexer has no LoRA intermediate to share: it
//!    LayerNorms the layer input itself (`indexer.q_norm`, weight and
//!    bias) and projects its query off that.
//! 2. **SSMax** on both queries — a learned per-head
//!    `s * log(pos + 1) + b` scale (`attn_ssmax`, `indexer.ssmax`), see
//!    [`super::position::Ssmax`].
//! 3. **NoPE layers.** `attention.rope_pattern` leaves every fourth layer
//!    unrotated. Such a layer spends its whole query head on the non-rotary
//!    part, and its cache row is the compressed vector alone — upstream
//!    zero-pads both to the rotary layers' width, which contributes nothing
//!    to a dot product, so here it is simply a second attention shape.
//! 4. **Shared key/value rows.** `attention.kv_source_map` lets a layer
//!    attend the rows an earlier layer of the same kind wrote, with no
//!    `attn_kv_a_mqa` of its own.
//! 5. **LeRoPE**: learned rotary frequency divisors, one shared
//!    `rope_freqs.weight` for every layer and both the attention and the
//!    indexer.
//! 6. **`final_logit_softcapping`** on the head.
//!
//! YaRN here is used without magnitude scaling: the rope kernel's
//! `1 + 0.1 * ln(factor)` is pre-cancelled (`yarn_log_multiplier = 1`), and
//! the softmax scale is the plain `1/sqrt(key_length_mla)`.
//!
//! Transcribed from upstream `llama.cpp`'s `src/models/mistral-large4.cpp`.
//! As in `engine::arch::glm`, the Hadamard rotation of the indexer's
//! queries and keys is not carried over: it is orthonormal and applied to
//! both sides, so it changes no dot product. Nor is the vision tower
//! shipped beside the model as a separate `mmproj-*.gguf`.

use anyhow::{Context, Result};
use std::sync::Arc;

use super::dsa::{DsaModel, DsaShape, LayerPlan};
use super::indexer::IndexerShape;
use super::kda::MlaShape;
use crate::engine::backend::Backend;
use crate::engine::loader::LoadedModel;
use crate::engine::tensor::RopeLayout;

/// [`DsaShape`] indices.
const ROPE: usize = 0;
const NOPE: usize = 1;

/// The per-layer plan from the file's three per-layer arrays, each
/// defaulting the way upstream does when the key is absent: every layer
/// rotates, writes its own rows, and scores.
fn layer_plans(
    n_layer: usize,
    n_layer_dense_lead: usize,
    rope_pattern: Option<&[u64]>,
    kv_source_map: Option<&[u64]>,
    scores: &[bool],
) -> Vec<LayerPlan> {
    (0..n_layer)
        .map(|il| {
            let rotates = rope_pattern.is_none_or(|p| p.get(il).copied().unwrap_or(1) != 0);
            LayerPlan {
                shape: if rotates { ROPE } else { NOPE },
                kv_source: kv_source_map
                    .and_then(|m| m.get(il).copied())
                    .map_or(il, |s| s as usize),
                scores: scores[il],
                dense: il < n_layer_dense_lead,
            }
        })
        .collect()
}

/// Builds a `mistral-large4` model on the shared [`DsaModel`] trunk.
pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<DsaModel> {
    let n_head = loaded.config.n_head;
    let rope_dim = loaded.config.rope_dim;
    let n_layer = super::dsa::trunk_layer_count(loaded)?;

    let kv_lora_rank = loaded
        .metadata_u64("attention.kv_lora_rank")
        .context("missing attention.kv_lora_rank")? as usize;
    let head_k_mla = loaded
        .metadata_u64("attention.key_length_mla")
        .context("missing attention.key_length_mla (this build requires MLA)")?
        as usize;
    let head_v_mla = loaded
        .metadata_u64("attention.value_length_mla")
        .context("missing attention.value_length_mla (this build requires MLA)")?
        as usize;
    anyhow::ensure!(
        head_k_mla > rope_dim,
        "attention.key_length_mla ({head_k_mla}) must exceed rope.dimension_count ({rope_dim})"
    );
    let n_layer_dense_lead = loaded
        .metadata_u64("leading_dense_block_count")
        .unwrap_or(0) as usize;

    // NORM pairing, as `mistral3` — upstream's `LLAMA_ROPE_TYPE_NORM` arm.
    let n_ctx_orig = super::position::original_context_length(loaded);
    let rope = super::position::yarn_rope_params(loaded, n_ctx_orig, RopeLayout::Norm);
    let (freq_factors, _) = loaded
        .tensor("rope_freqs.weight")
        .context("loading rope_freqs.weight")?;
    anyhow::ensure!(
        freq_factors.len() == rope_dim / 2,
        "rope_freqs.weight has {} values, not rope.dimension_count / 2 ({})",
        freq_factors.len(),
        rope_dim / 2
    );
    let freq_factors: Arc<[f32]> = freq_factors.into();
    // No mscale: YaRN runs without magnitude scaling here.
    let kq_scale = 1.0 / (head_k_mla as f32).sqrt();
    let mla = |rotates: bool| MlaShape {
        n_head,
        kv_lora_rank,
        head_k_mla,
        head_v_mla,
        kv_row: kv_lora_rank + if rotates { rope_dim } else { 0 },
        rope: rotates.then_some(rope),
        rope_dim: if rotates { rope_dim } else { 0 },
        freq_factors: rotates.then(|| freq_factors.clone()),
        kq_scale,
        eps: loaded.config.rms_eps,
    };
    let mut rope_indexer = IndexerShape::from_gguf(loaded, Some(rope))?;
    rope_indexer.freq_factors = Some(freq_factors.clone());
    let shapes = vec![
        DsaShape {
            mla: mla(true),
            indexer: rope_indexer,
        },
        DsaShape {
            mla: mla(false),
            indexer: IndexerShape::from_gguf(loaded, None)?,
        },
    ];

    let rope_pattern = loaded.metadata_array_u64("attention.rope_pattern");
    let kv_source_map = loaded.metadata_array_u64("attention.kv_source_map");
    let scores = super::dsa::indexer_types(loaded, n_layer, |_| true);
    let plans = layer_plans(
        n_layer,
        n_layer_dense_lead,
        rope_pattern.as_deref(),
        kv_source_map.as_deref(),
        &scores,
    );
    DsaModel::load(loaded, backend, shapes, &plans)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The file's own arrays for its first eight layers and a shared-row
    /// layer: every fourth unrotated, layer 39 reading layer 35's rows,
    /// layers 17-18 reusing layer 16's selection.
    #[test]
    fn the_plans_follow_the_rope_pattern_and_the_kv_source_map() {
        let n = 40;
        let rope: Vec<u64> = (0..n).map(|il| u64::from(il % 4 != 3)).collect();
        let mut source: Vec<u64> = (0..n as u64).collect();
        source[39] = 35;
        let scores: Vec<bool> = (0..n).map(|il| !(17..=18).contains(&il)).collect();
        let plans = layer_plans(n, 1, Some(&rope), Some(&source), &scores);

        assert!(plans[0].dense && !plans[1].dense);
        assert_eq!(plans[2].shape, ROPE);
        assert_eq!(plans[3].shape, NOPE);
        assert_eq!(plans[39].shape, NOPE);
        assert_eq!(plans[39].kv_source, 35);
        assert_eq!(plans[35].kv_source, 35);
        assert!(!plans[17].scores && plans[19].scores);
        super::super::dsa::validate_plans(&plans, 2).expect("a valid stack");
    }

    /// With none of the three arrays the stack is a plain rotary one where
    /// every layer writes its own rows — upstream's defaults.
    #[test]
    fn missing_arrays_default_to_rotary_self_sourced_layers() {
        let plans = layer_plans(4, 0, None, None, &[true; 4]);
        for (il, p) in plans.iter().enumerate() {
            assert_eq!(p.shape, ROPE);
            assert_eq!(p.kv_source, il);
            assert!(!p.dense);
        }
    }

    /// A shared-row layer that reads a layer of the other shape is refused
    /// at load: their rows are different widths.
    #[test]
    fn a_kv_source_across_rope_kinds_is_refused() {
        let rope = [1u64, 0];
        let source = [0u64, 0];
        let plans = layer_plans(2, 0, Some(&rope), Some(&source), &[true, true]);
        assert!(super::super::dsa::validate_plans(&plans, 2).is_err());
    }
}

#[cfg(test)]
mod synthetic_tests {
    use super::*;
    use crate::engine::arch::ModelForward;
    use crate::gguf::GgufValue;
    use crate::gguf_write::TensorPlan;

    const VOCAB: u64 = 320;
    const EMBD: u64 = 32;
    const HEADS: u64 = 4;
    const HEAD_K: u64 = 16;
    const HEAD_V: u64 = 8;
    const ROPE: u64 = 8;
    const KV_LORA: u64 = 16;
    const IDX_HEADS: u64 = 2;
    const IDX_DIM: u64 = 16;
    const EXPERTS: u64 = 4;
    const FF: u64 = 24;
    const FF_EXP: u64 = 16;
    /// Layers 1 and 5 reuse a selection; layers 3 and 5 read rows layers 2
    /// and 4 write.
    const SCORES: [u32; 6] = [1, 0, 1, 1, 1, 0];
    const KV_SOURCES: [u32; 6] = [0, 1, 2, 2, 4, 4];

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

    /// A six-layer file whose indexer keeps 4 positions, so a prompt of
    /// more than that attends sparsely.
    fn synthetic_model() -> DsaModel {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-mistral-large4-synthetic-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let p = |s: &str| format!("mistral-large4.{s}");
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
                GgufValue::String("mistral-large4".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(SCORES.len() as u32)),
            (p("context_length"), GgufValue::U32(256)),
            (p("embedding_length"), GgufValue::U32(EMBD as u32)),
            (p("feed_forward_length"), GgufValue::U32(FF as u32)),
            (p("attention.head_count"), GgufValue::U32(HEADS as u32)),
            (p("attention.head_count_kv"), GgufValue::U32(1)),
            (p("attention.key_length"), GgufValue::U32(HEAD_K as u32)),
            (p("attention.value_length"), GgufValue::U32(HEAD_V as u32)),
            (p("attention.kv_lora_rank"), GgufValue::U32(KV_LORA as u32)),
            (p("attention.key_length_mla"), GgufValue::U32(HEAD_K as u32)),
            (
                p("attention.value_length_mla"),
                GgufValue::U32(HEAD_V as u32),
            ),
            (p("rope.dimension_count"), GgufValue::U32(ROPE as u32)),
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-6)),
            (p("attention.layer_norm_epsilon"), GgufValue::F32(1e-6)),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_gating_func"), GgufValue::U32(2)),
            (
                p("expert_feed_forward_length"),
                GgufValue::U32(FF_EXP as u32),
            ),
            (p("expert_shared_count"), GgufValue::U32(1)),
            (p("expert_weights_scale"), GgufValue::F32(2.0)),
            (p("expert_weights_norm"), GgufValue::Bool(true)),
            (p("leading_dense_block_count"), GgufValue::U32(1)),
            (
                p("attention.indexer.head_count"),
                GgufValue::U32(IDX_HEADS as u32),
            ),
            (
                p("attention.indexer.key_length"),
                GgufValue::U32(IDX_DIM as u32),
            ),
            (p("attention.indexer.top_k"), GgufValue::U32(4)),
            (p("attention.indexer.types"), u32s(&SCORES)),
            (p("attention.kv_source_map"), u32s(&KV_SOURCES)),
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
        add("rope_freqs.weight".into(), &[ROPE / 2], 0.0);
        for i in 0..SCORES.len() {
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            layer("attn_norm.weight", &[EMBD], 0.0);
            layer("attn_q.weight", &[EMBD, HEADS * HEAD_K], 0.3);
            if KV_SOURCES[i] as usize == i {
                layer("attn_kv_a_mqa.weight", &[EMBD, KV_LORA + ROPE], 0.3);
                layer("attn_kv_a_norm.weight", &[KV_LORA], 0.0);
            }
            layer("attn_k_b.weight", &[HEAD_K - ROPE, KV_LORA, HEADS], 0.3);
            layer("attn_v_b.weight", &[KV_LORA, HEAD_V, HEADS], 0.3);
            layer("attn_output.weight", &[HEADS * HEAD_V, EMBD], 0.3);
            if SCORES[i] != 0 {
                layer("indexer.q_norm.weight", &[EMBD], 0.0);
                layer("indexer.q_norm.bias", &[EMBD], 0.1);
                layer("indexer.attn_q_b.weight", &[EMBD, IDX_HEADS * IDX_DIM], 0.5);
                layer("indexer.attn_k.weight", &[EMBD, IDX_DIM], 0.5);
                layer("indexer.k_norm.weight", &[IDX_DIM], 0.0);
                layer("indexer.k_norm.bias", &[IDX_DIM], 0.1);
                layer("indexer.proj.weight", &[EMBD, IDX_HEADS], 0.5);
            }
            layer("ffn_norm.weight", &[EMBD], 0.0);
            if i == 0 {
                layer("ffn_gate.weight", &[EMBD, FF], 0.3);
                layer("ffn_up.weight", &[EMBD, FF], 0.3);
                layer("ffn_down.weight", &[FF, EMBD], 0.3);
            } else {
                layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
                layer("exp_probs_b.bias", &[EXPERTS], 0.1);
                layer("ffn_gate_exps.weight", &[EMBD, FF_EXP, EXPERTS], 0.3);
                layer("ffn_up_exps.weight", &[EMBD, FF_EXP, EXPERTS], 0.3);
                layer("ffn_down_exps.weight", &[FF_EXP, EMBD, EXPERTS], 0.3);
                layer("ffn_gate_shexp.weight", &[EMBD, FF_EXP], 0.3);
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
                } else {
                    weights(&t.name, t.elements(), scale)
                })
            },
            &|_, _, _| {},
        )
        .expect("write the synthetic model");
        let loaded = LoadedModel::open(&path).expect("open the synthetic model");
        std::fs::remove_file(&path).ok();
        load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
            .expect("build the synthetic model")
    }

    /// A cut lands only on a scoring layer that no later layer reads rows
    /// from behind, and every such cut gives the whole model's logits.
    #[test]
    fn the_pieces_compute_what_one_pass_does_at_every_allowed_split() {
        let model = synthetic_model();
        let tokens: Vec<u32> = (0..12).map(|i| 97 + i * 7 % 26).collect();
        let cuts = crate::engine::arch::split_checks::check_every_split(&model, &tokens, 7);
        assert_eq!(cuts, vec![2, 4]);
    }

    /// A range that starts on a layer reusing a selection has none to reuse.
    #[test]
    fn a_range_cannot_start_on_a_reusing_layer() {
        let model = synthetic_model();
        let tokens = [97u32, 98, 99];
        let mut cache = model.new_kv_cache_for_layers(1..6, 8);
        let x = model.embed(&tokens).unwrap();
        assert!(
            model
                .forward_layers(&mut cache, x, &tokens, 1..6, 0)
                .is_err()
        );
    }
}
