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

//! `gemma-embedding2` — EmbeddingGemma 2: Gemma 4's block read both ways, for
//! a vector instead of a next token.
//!
//! - **Two kinds of attention layer**, as Gemma 4 has; `per_layer_config`
//!   gives the full layers' head size and key and value heads.
//! - **The window is a radius** in the checkpoint, and the file has the whole
//!   width.
//! - **Per-layer inputs** come from a projection of the token embeddings alone,
//!   without a table of their own.
//! - **The last projection** (`embedding_projection`) makes the vector, and is
//!   written as the output weight.
//!
//! The vision and audio towers belong to a file of their own.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{Conversion, Mapped, Source, check_all_read, find_usize, require_usize};

const BLOCK: [(&str, &str); 17] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    (
        "ple_block.post_per_layer_input_norm.weight",
        "post_norm.weight",
    ),
    ("ple_block.per_layer_input_gate.weight", "inp_gate.weight"),
    ("ple_block.per_layer_projection.weight", "proj.weight"),
    ("layer_scalar", "layer_output_scale.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

const TOP: [(&str, &str); 5] = [
    ("embed_tokens.weight", "token_embd.weight"),
    ("norm.weight", "output_norm.weight"),
    ("embedding_projection.weight", "output.weight"),
    (
        "ple.per_layer_model_projection.weight",
        "per_layer_model_proj.weight",
    ),
    (
        "ple.per_layer_projection_norm.weight",
        "per_layer_proj_norm.weight",
    ),
];

/// Checkpoint prefixes of the parts other files carry.
const LEFT_OUT: [&str; 4] = [
    "vision_tower.",
    "audio_tower.",
    "embed_vision.",
    "embed_audio.",
];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "EmbeddingGemma2Model" {
        return Ok(None);
    }
    let arch = "gemma-embedding2";
    let need = |k: &str| require_usize(config, &[k]);
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let head_dim = need("head_dim")?;
    let kv_heads = need("num_key_value_heads")?;
    let vocab_size = need("vocab_size")?;
    let sliding: Vec<bool> = config["layer_types"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no layer_types"))?
        .iter()
        .map(|t| t.as_str() == Some("sliding_attention"))
        .collect();
    if sliding.len() != layers {
        bail!(
            "layer_types has {} entries for {layers} layers",
            sliding.len()
        );
    }
    // What a layer has instead of the model's own sizes.
    let own = |layer: usize, k: &str, other: usize| {
        config["per_layer_config"]
            .as_object()
            .into_iter()
            .flatten()
            .find(|(at, _)| at.parse() == Ok(layer))
            .and_then(|(_, of)| find_usize(of, &[k]))
            .unwrap_or(other)
    };
    let mut full_dim = head_dim;
    for (layer, &sliding) in sliding.iter().enumerate() {
        let dim = own(layer, "head_dim", head_dim);
        if sliding && dim != head_dim {
            bail!("layer {layer} slides with heads of {dim}, the others with {head_dim}");
        }
        if !sliding {
            if full_dim != head_dim && dim != full_dim {
                bail!("layer {layer} has heads of {dim}, the full layers before it {full_dim}");
            }
            full_dim = dim;
        }
    }
    let rate = |kind: &str| {
        let rope = &config["rope_parameters"][kind];
        match (rope["rope_type"].as_str(), rope["rope_theta"].as_f64()) {
            (None | Some("default"), Some(theta)) => Ok(GgufValue::F32(theta as f32)),
            (other, _) => Err(anyhow!(
                "{kind} rotates as {other:?}, which is not converted"
            )),
        }
    };

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            GgufValue::Array(
                (0..layers)
                    .map(|l| u(own(l, "num_key_value_heads", kv_heads)))
                    .collect(),
            ),
        ),
        (key("rope.freq_base"), rate("full_attention")?),
        (key("rope.freq_base_swa"), rate("sliding_attention")?),
        (
            key("attention.layer_norm_rms_epsilon"),
            GgufValue::F32(config["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32),
        ),
        (key("attention.key_length"), u(full_dim)),
        (key("attention.value_length"), u(full_dim)),
        (
            key("attention.sliding_window"),
            u(2 * need("sliding_window")?),
        ),
        (key("attention.shared_kv_layers"), u(0)),
        (
            key("embedding_length_per_layer_input"),
            u(need("hidden_size_per_layer_input")?),
        ),
        (
            key("attention.sliding_window_pattern"),
            GgufValue::Array(sliding.iter().map(|&b| GgufValue::Bool(b)).collect()),
        ),
        (key("attention.key_length_swa"), u(head_dim)),
        (key("attention.value_length_swa"), u(head_dim)),
        (key("rope.dimension_count"), u(full_dim)),
        (key("rope.dimension_count_swa"), u(head_dim)),
        (key("embedding_length_out"), u(need("embedding_dim")?)),
        (key("attention.causal"), GgufValue::Bool(false)),
        (key("pooling_type"), u(1)),
    ];

    let skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    let add = |name: String, from: String| {
        Mapped::new(name, Source::Tensor(format!("language_model.{from}")))
    };
    let mut tensors: Vec<Mapped> = TOP
        .iter()
        .map(|(from, to)| add(to.to_string(), from.to_string()))
        .collect();
    for layer in 0..layers {
        tensors.extend(BLOCK.iter().map(|(from, to)| {
            add(
                format!("blk.{layer}.{to}"),
                format!("layers.{layer}.{from}"),
            )
        }));
    }
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: Style::ByteFallback {
            model: "gemma4",
            visible: &[],
        },
        tokenizer_overrides: vec![(
            "tokenizer.ggml.add_space_prefix".into(),
            GgufValue::Bool(false),
        )],
    }))
}
