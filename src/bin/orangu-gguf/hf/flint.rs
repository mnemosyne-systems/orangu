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

//! `flint` — Flint: a mixture of experts whose attention can pay attention to
//! nothing.
//!
//! - **An extra score per head** (`softmax_offset`) takes part in every
//!   attention softmax without a value of its own.
//! - **Two kinds of attention layer.** `layer_types` says which see a sliding
//!   window and `no_rope_layer_indices` which do not rotate; both are written
//!   as a list with an entry for each layer.
//! - **Dense layers** are the ones `mlp_only_layers` names, the first ones.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{Conversion, Mapped, Source, check_all_read, llama, require_usize};

const COMMON: [(&str, &str); 9] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("self_attn.softmax_offset", "attn_sinks.weight"),
];

const DENSE: [(&str, &str); 3] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

const SHARED: [(&str, &str); 3] = [
    (
        "mlp.shared_expert.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_expert.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "FlintForCausalLM" {
        return Ok(None);
    }
    let arch = "flint";
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let list = |k: &str| -> Result<Vec<usize>> {
        config[k]
            .as_array()
            .ok_or_else(|| anyhow!("config.json has no {k}"))?
            .iter()
            .map(|v| v.as_u64().map(|v| v as usize))
            .collect::<Option<_>>()
            .ok_or_else(|| anyhow!("{k} is not a list of layers"))
    };
    let layers = need("num_hidden_layers")?;
    let dense = list("mlp_only_layers")?;
    let unrotated = list("no_rope_layer_indices")?;
    let sliding: Vec<bool> = config["layer_types"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no layer_types"))?
        .iter()
        .map(|t| t.as_str() == Some("sliding_attention"))
        .collect();
    let gating = match config["router_score_function"].as_str() {
        Some("sigmoid") => 2,
        Some("softmax") => 1,
        other => bail!("Flint with experts scored by {other:?} is not converted"),
    };
    for (holds, what) in [
        (sliding.len() == layers, "a layer of no kind"),
        (
            (0..dense.len()).all(|l| dense.contains(&l)),
            "dense layers among the routed ones",
        ),
        (
            config["softmax_type"].as_str() == Some("learnable"),
            "an attention without learned offsets",
        ),
        (
            config["decoder_sparse_step"].as_u64().unwrap_or(1) == 1,
            "dense layers among the routed ones",
        ),
        (
            config["attention_bias"].as_bool() != Some(true),
            "biases in its attention",
        ),
        (
            config["tie_word_embeddings"].as_bool() != Some(true),
            "tied embeddings",
        ),
    ] {
        if !holds {
            bail!("Flint with {what} is not converted");
        }
    }
    let head_dim = need("head_dim")?;
    let expert_ff = need("moe_intermediate_size")?;
    let shared_ff = need("shared_expert_intermediate_size")?;
    let vocab_size = need("vocab_size")?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let flags = |of: &dyn Fn(usize) -> bool| {
        GgufValue::Array((0..layers).map(|l| GgufValue::Bool(of(l))).collect())
    };
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(need("num_attention_heads")?)),
        (
            key("attention.head_count_kv"),
            u(need("num_key_value_heads")?),
        ),
        (
            key("rope.freq_base"),
            f(num("rope_theta")
                .or_else(|e| config["rope_parameters"]["rope_theta"].as_f64().ok_or(e))?),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(need("num_experts")?)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("expert_gating_func"), u(gating)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("expert_feed_forward_length"), u(expert_ff)),
        (key("expert_shared_feed_forward_length"), u(shared_ff)),
        (key("leading_dense_block_count"), u(dense.len())),
        (key("expert_shared_count"), u(shared_ff / expert_ff.max(1))),
        (
            key("expert_weights_norm"),
            GgufValue::Bool(config["norm_topk_prob"].as_bool().unwrap_or(false)),
        ),
        (key("expert_weights_scale"), f(1.0)),
        (key("attention.sliding_window"), u(need("sliding_window")?)),
        (
            key("attention.sliding_window_pattern"),
            flags(&|l| sliding[l]),
        ),
        (
            key("attention.rope_pattern"),
            flags(&|l| !unrotated.contains(&l)),
        ),
    ];

    let add = |name: String, from: String| Mapped::new(name, Source::Tensor(from));
    let mut tensors = vec![
        add(
            "token_embd.weight".into(),
            "model.embed_tokens.weight".into(),
        ),
        add("output_norm.weight".into(), "model.norm.weight".into()),
        add("output.weight".into(), "lm_head.weight".into()),
    ];
    for layer in 0..layers {
        let mut table = |names: &[(&str, &str)]| {
            tensors.extend(names.iter().map(|(from, to)| {
                add(
                    format!("blk.{layer}.{to}"),
                    format!("model.layers.{layer}.{from}"),
                )
            }));
        };
        table(&COMMON);
        if layer < dense.len() {
            table(&DENSE);
        } else {
            table(&SHARED);
            tensors.extend(llama::experts(config, weights, "model.layers", layer)?);
        }
    }
    check_all_read(weights, &tensors, &[], arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: Style::ByteLevel,
        tokenizer_overrides: Vec::new(),
    }))
}
