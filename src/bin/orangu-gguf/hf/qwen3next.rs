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

//! `qwen3next` — Qwen3-Next: three linear-attention layers to every full one,
//! every feed-forward routed.
//!
//! - **One fused projection.** `in_proj_qkvz` holds each key head's query,
//!   key, value and gate rows together; the file wants every head's queries,
//!   then every head's keys, then the values, and the gate on its own. The
//!   value heads keep the order they have.
//! - **Norms stored as offsets from one**, except the linear attention's own.
//! - **The decay is stored as its logarithm** and written as `-exp(A_log)`;
//!   the convolution kernel loses its unit dimension.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::qwen35::{ATTENTION, SHARED};
use super::{
    Conversion, Mapped, Source, Transform, check_all_read, find, find_usize, require_usize,
};

/// Suffixes every block has.
const COMMON: [(&str, &str); 2] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
];

/// The feed-forward of a block that routes to no experts.
const DENSE: [(&str, &str); 3] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// A linear-attention block's suffixes beside its fused projection.
const LINEAR: [(&str, &str); 6] = [
    ("linear_attn.in_proj_ba.weight", "ssm_ba.weight"),
    ("linear_attn.conv1d.weight", "ssm_conv1d.weight"),
    ("linear_attn.A_log", "ssm_a"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.norm.weight", "ssm_norm.weight"),
    ("linear_attn.out_proj.weight", "ssm_out.weight"),
];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "Qwen3NextForCausalLM" {
        return Ok(None);
    }
    let arch = "qwen3next";
    let need = |k: &str| require_usize(config, &[k]);
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let vocab_size = need("vocab_size")?;
    let head_dim = find_usize(config, &["head_dim"]).unwrap_or(need("hidden_size")? / heads);
    let interval = find_usize(config, &["full_attention_interval"]).unwrap_or(4);
    let key_heads = need("linear_num_key_heads")?;
    let value_heads = need("linear_num_value_heads")?;
    let key_dim = need("linear_key_head_dim")?;
    let value_dim = need("linear_value_head_dim")?;
    if key_heads == 0 || !value_heads.is_multiple_of(key_heads) {
        bail!("{value_heads} value heads do not divide among {key_heads} key heads");
    }
    if value_dim != key_dim {
        bail!("{arch} with value heads of another width than its key heads is not converted");
    }
    // The file says which layers are full attention by an interval only.
    let is_full = |layer: usize| (layer + 1).is_multiple_of(interval);
    if let Some(types) = config["layer_types"].as_array()
        && types
            .iter()
            .enumerate()
            .any(|(l, kind)| (kind.as_str() == Some("full_attention")) != is_full(l))
    {
        bail!("layer_types does not follow full_attention_interval {interval}");
    }
    let rope = config
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .unwrap_or(config);
    let number = |from: &Value, k: &str| find(from, &[k]).and_then(Value::as_f64);
    let rotated = number(rope, "partial_rotary_factor")
        .or_else(|| number(config, "partial_rotary_factor"))
        .unwrap_or(0.25);
    let theta =
        number(rope, "rope_theta").ok_or_else(|| anyhow!("config.json has no rope_theta"))?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            u(need("num_key_value_heads")?),
        ),
        (key("rope.freq_base"), f(theta)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(number(config, "rms_norm_eps").unwrap_or(1e-6)),
        ),
        (key("expert_count"), u(need("num_experts")?)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (
            key("expert_feed_forward_length"),
            u(need("moe_intermediate_size")?),
        ),
        (
            key("expert_shared_feed_forward_length"),
            u(need("shared_expert_intermediate_size")?),
        ),
        (key("ssm.conv_kernel"), u(need("linear_conv_kernel_dim")?)),
        (key("ssm.state_size"), u(key_dim)),
        (key("ssm.group_count"), u(key_heads)),
        (key("ssm.time_step_rank"), u(value_heads)),
        (key("ssm.inner_size"), u(value_heads * value_dim)),
        (key("full_attention_interval"), u(interval)),
        (
            key("rope.dimension_count"),
            u((head_dim as f64 * rotated) as usize),
        ),
    ];

    let add = |name: String, from: String| {
        let mapped = Mapped::new(&name, Source::Tensor(from));
        if name.ends_with("norm.weight") && !name.ends_with("ssm_norm.weight") {
            mapped.with(Transform::AddOne)
        } else if name.ends_with(".ssm_a") {
            mapped.with(Transform::NegExp)
        } else if name.ends_with("ssm_conv1d.weight") || name.ends_with("ffn_gate_inp_shexp.weight")
        {
            mapped.with(Transform::Squeeze)
        } else {
            mapped
        }
    };
    let mut tensors = vec![
        add(
            "token_embd.weight".into(),
            "model.embed_tokens.weight".into(),
        ),
        add("output_norm.weight".into(), "model.norm.weight".into()),
    ];
    for layer in 0..layers {
        let at = |s: &str| format!("model.layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let own: &[(&str, &str)] = if is_full(layer) { &ATTENTION } else { &LINEAR };
        for (from, to) in COMMON.iter().chain(own) {
            tensors.push(add(blk(to), at(from)));
        }
        if !is_full(layer) {
            let values = value_heads / key_heads * value_dim;
            let part = |parts: &[(usize, usize)]| Source::HeadParts {
                name: at("linear_attn.in_proj_qkvz.weight"),
                heads: key_heads,
                parts: parts.to_vec(),
            };
            let qkv = [(0, key_dim), (key_dim, key_dim), (2 * key_dim, values)];
            tensors.push(Mapped::new(blk("attn_qkv.weight"), part(&qkv)));
            tensors.push(Mapped::new(
                blk("attn_gate.weight"),
                part(&[(2 * key_dim + values, values)]),
            ));
        }
        let routed = super::llama::experts(config, weights, "model.layers", layer)?;
        let feed_forward: &[(&str, &str)] = if routed.is_empty() { &DENSE } else { &SHARED };
        for (from, to) in feed_forward {
            tensors.push(add(blk(to), at(from)));
        }
        tensors.extend(routed);
    }
    let mut skipped = Vec::new();
    if config["tie_word_embeddings"].as_bool().unwrap_or(false) {
        skipped.push("lm_head.weight".to_string());
    } else {
        tensors.push(add("output.weight".into(), "lm_head.weight".into()));
    }
    // A draft head, which the architecture's reader has no place for.
    skipped.extend(
        weights
            .names()
            .into_iter()
            .filter(|n| n.starts_with("mtp."))
            .map(str::to_string),
    );
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: super::tokenizer::Style::ByteLevel,
        tokenizer_overrides: Vec::new(),
    }))
}
