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

//! `minimax-m3` — MiniMax-M3: grouped-query attention over the blocks an
//! indexer picks, and experts behind a few dense layers.
//!
//! - **Packed experts.** Four-bit floats with an eight-bit scale for every
//!   sixteen, which a quantized file can hold as they are
//!   ([`Source::Packed`]). Each matrix also has one scale of its own, stored
//!   as its reciprocal; the file keeps those in a list beside the stack
//!   (`ffn_*_exps.scale`), in every format.
//! - **Eight-bit floats** elsewhere, whose scales are exponents stored as
//!   plain bytes.
//! - **Norms stored as offsets from one**, all of them.
//!
//! The vision tower belongs to a projector file and is not converted here.

use anyhow::{Result, anyhow, bail};
use orangu::dequantize::GGML_TYPE_NVFP4;
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::{Conversion, Mapped, Source, Transform, check_all_read, require_usize};

/// Checkpoint prefixes of the parts another file carries.
const LEFT_OUT: [&str; 3] = [
    "vision_tower.",
    "multi_modal_projector.",
    "patch_merge_mlp.",
];

/// Suffixes every block has.
const COMMON: [(&str, &str); 12] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.index_q_proj.weight", "indexer.q_proj.weight"),
    ("self_attn.index_k_proj.weight", "indexer.k_proj.weight"),
    ("self_attn.index_q_norm.weight", "indexer.q_norm.weight"),
    ("self_attn.index_k_norm.weight", "indexer.k_norm.weight"),
];

/// A dense block's feed-forward.
const DENSE: [(&str, &str); 3] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// A routed block's feed-forward beside its experts.
const ROUTED: [(&str, &str); 5] = [
    ("gate.weight", "ffn_gate_inp.weight"),
    ("e_score_correction_bias", "exp_probs_b.bias"),
    ("shared_experts.gate_proj.weight", "ffn_gate_shexp.weight"),
    ("shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    ("shared_experts.down_proj.weight", "ffn_down_shexp.weight"),
];

/// An expert's projections and the stacks they go into.
const EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps"),
    ("w3", "ffn_up_exps"),
    ("w2", "ffn_down_exps"),
];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "MiniMaxM3SparseForConditionalGeneration" && hf != "MiniMaxM3SparseForCausalLM" {
        return Ok(None);
    }
    let arch = "minimax-m3";
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let flag = |k: &str| config[k].as_bool().unwrap_or(false);
    let layers = need("num_hidden_layers")?;
    let sparse = &config["sparse_attention_config"];
    let of_sparse = |k: &str| require_usize(sparse, &[k]);
    let routed: Vec<bool> = config["moe_layer_freq"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no moe_layer_freq"))?
        .iter()
        .map(|v| v.as_u64() != Some(0))
        .collect();
    let dense_first = routed.iter().take_while(|r| !**r).count();
    let picks: Vec<GgufValue> = sparse["sparse_attention_freq"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no sparse_attention_freq"))?
        .iter()
        .map(|v| GgufValue::Bool(v.as_u64() != Some(0)))
        .collect();
    for (holds, what) in [
        (
            routed.len() == layers && routed[dense_first..].iter().all(|r| *r),
            "dense layers after a routed one",
        ),
        (
            picks.len() == layers,
            "an indexer setting for other layers than its own",
        ),
        (flag("use_gemma_norm"), "norms stored as they are"),
        (flag("use_qk_norm"), "unnormalized queries and keys"),
        (!flag("attention_output_gate"), "gated attention"),
        (
            config["hidden_act"].as_str() == Some("swigluoai")
                && config["swiglu_alpha"].as_f64() == Some(1.702)
                && config["swiglu_limit"].as_f64() == Some(7.0),
            "another activation than swigluoai of 1.702 and 7",
        ),
        (
            config["scoring_func"].as_str() == Some("sigmoid"),
            "another expert scoring than sigmoid",
        ),
        (!flag("tie_word_embeddings"), "tied embeddings"),
    ] {
        if !holds {
            bail!("MiniMax-M3 with {what} is not converted");
        }
    }
    let experts = need("num_local_experts")?;
    let head_dim = need("head_dim")?;
    let vocab_size = need("vocab_size")?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (
            key("feed_forward_length"),
            u(need("dense_intermediate_size")?),
        ),
        (key("attention.head_count"), u(need("num_attention_heads")?)),
        (
            key("attention.head_count_kv"),
            u(need("num_key_value_heads")?),
        ),
        (key("rope.freq_base"), f(num("rope_theta")?)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(experts)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("expert_gating_func"), u(2)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (
            key("expert_feed_forward_length"),
            u(need("intermediate_size")?),
        ),
        (key("rope.dimension_count"), u(need("rotary_dim")?)),
        (key("expert_shared_count"), u(need("n_shared_experts")?)),
        (
            key("expert_weights_scale"),
            f(num("routed_scaling_factor")?),
        ),
        (key("expert_weights_norm"), GgufValue::Bool(true)),
        (
            key("attention.indexer.head_count"),
            u(of_sparse("sparse_num_index_heads")?),
        ),
        (
            key("attention.indexer.key_length"),
            u(of_sparse("sparse_index_dim")?),
        ),
        (
            key("attention.indexer.top_k"),
            u(of_sparse("sparse_topk_blocks")?),
        ),
        (
            key("attention.indexer.block_size"),
            u(of_sparse("sparse_block_size")?),
        ),
        (
            key("attention.indexer.local_blocks"),
            u(of_sparse("sparse_local_block")?),
        ),
        (key("attention.indexer.types"), GgufValue::Array(picks)),
        (key("leading_dense_block_count"), u(dense_first)),
    ];

    let of = |s: &str| format!("language_model.{s}");
    let add = |name: String, from: String| {
        let offset = name.ends_with("norm.weight");
        let mapped = Mapped::new(name, Source::Tensor(from));
        if offset {
            mapped.with(Transform::AddOne)
        } else {
            mapped
        }
    };
    let mut tensors = vec![
        add("token_embd.weight".into(), of("model.embed_tokens.weight")),
        add("output_norm.weight".into(), of("model.norm.weight")),
        add("output.weight".into(), of("lm_head.weight")),
    ];
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    for layer in 0..layers {
        let at = |s: &str| of(&format!("model.layers.{layer}.{s}"));
        let blk = |s: &str| format!("blk.{layer}.{s}");
        for (from, to) in COMMON {
            tensors.push(add(blk(to), at(from)));
        }
        if layer < dense_first {
            for (from, to) in DENSE {
                tensors.push(add(blk(to), at(from)));
            }
            continue;
        }
        let moe = |s: &str| at(&format!("block_sparse_moe.{s}"));
        for (from, to) in ROUTED {
            tensors.push(add(blk(to), moe(from)));
        }
        for (projection, name) in EXPERTS {
            let each = |part: &str| -> Vec<String> {
                (0..experts)
                    .map(|e| moe(&format!("experts.{e}.{projection}.{part}")))
                    .collect()
            };
            let weight = blk(&format!("{name}.weight"));
            if !weights.has(&each("weight_packed")[0]) {
                tensors.push(Mapped::new(weight, Source::Stack(each("weight"))));
                continue;
            }
            tensors.push(Mapped::new(
                weight,
                Source::Packed {
                    kept: GGML_TYPE_NVFP4,
                    matrices: each("weight_packed")
                        .into_iter()
                        .zip(each("weight_scale"))
                        .collect(),
                },
            ));
            tensors.push(Mapped::new(
                blk(&format!("{name}.scale")),
                Source::Reciprocals(each("weight_global_scale")),
            ));
            // The activations' range, for hardware that rounds them too.
            skipped.extend(each("input_global_scale"));
        }
    }
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: super::tokenizer::Style::Family {
            split: "gpt-4o",
            pre: "minimax-m2",
            special: &[],
        },
        tokenizer_overrides: Vec::new(),
    }))
}
