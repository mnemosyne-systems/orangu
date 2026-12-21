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

//! `inkling` — Inkling: a mixture of experts that knows a position by its
//! distance instead of by rotation.
//!
//! - **A score for each distance** is mixed from a bank per layer
//!   (`rel_logits_proj`), as wide as the layer sees.
//! - **Four short convolutions** per layer, depthwise: after the keys, the
//!   values, the attention and the feed-forward.
//! - **Gate and up projections take turns**: their rows alternate in one
//!   tensor, for the dense, the shared and the routed feed-forwards alike
//!   ([`Source::Alternate`]).
//! - **The router scores the shared experts too**, after the routed ones.
//!
//! The vision and audio parts belong to a file of their own, and the draft head
//! (`model.mtp.*`) is left out.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{Conversion, Mapped, Source, Transform, check_all_read, require_usize};

/// Suffixes in the checkpoint, and the file's.
type Table = &'static [(&'static str, &'static str)];

const COMMON: [(&str, &str); 14] = [
    ("attn_norm.weight", "attn_norm.weight"),
    ("mlp_norm.weight", "ffn_norm.weight"),
    ("attn.wq_du.weight", "attn_q.weight"),
    ("attn.wk_dv.weight", "attn_k.weight"),
    ("attn.wv_dv.weight", "attn_v.weight"),
    ("attn.wr_du.weight", "attn_r.weight"),
    ("attn.wo_ud.weight", "attn_output.weight"),
    ("attn.q_norm.weight", "attn_q_norm.weight"),
    ("attn.k_norm.weight", "attn_k_norm.weight"),
    ("attn.rel_logits_proj.proj", "attn_rel_proj.weight"),
    ("attn.k_sconv.weight", "shortconv_k.weight"),
    ("attn.v_sconv.weight", "shortconv_v.weight"),
    ("attn_sconv.weight", "shortconv_attn.weight"),
    ("mlp_sconv.weight", "shortconv_mlp.weight"),
];

const DENSE: [(&str, &str); 2] = [
    ("mlp.w2_md.weight", "ffn_down.weight"),
    ("mlp.global_scale", "ffn_gscale.weight"),
];

const ROUTED: [(&str, &str); 5] = [
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.bias", "exp_probs_b.bias"),
    ("mlp.gate.global_scale", "ffn_gscale.weight"),
    ("mlp.experts.w2_weight", "ffn_down_exps.weight"),
    (
        "mlp.shared_experts.shared_w2_weight",
        "ffn_down_shexp.weight",
    ),
];

/// Checkpoint prefixes of the parts this file does not carry.
const LEFT_OUT: [&str; 3] = ["model.mtp.", "model.visual.", "model.audio."];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "InklingForConditionalGeneration" {
        return Ok(None);
    }
    let arch = "inkling";
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let yes = |k: &str| config[k].as_bool() == Some(true);
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let kv_heads = need("num_key_value_heads")?;
    let head_dim = need("head_dim")?;
    let dense = need("dense_mlp_idx")?;
    let window = need("sliding_window_size")?;
    let vocab_size = need("vocab_size")?;
    let sliding: Vec<bool> = {
        let ids = config["local_layer_ids"]
            .as_array()
            .ok_or_else(|| anyhow!("config.json has no local_layer_ids"))?;
        (0..layers)
            .map(|l| ids.iter().any(|id| id.as_u64() == Some(l as u64)))
            .collect()
    };
    for (holds, what) in [
        (
            need("swa_head_dim")? == head_dim
                && need("swa_num_attention_heads")? == heads
                && need("swa_num_key_value_heads")? == kv_heads,
            "other heads in its sliding layers",
        ),
        (!yes("q_bias") && !yes("o_bias"), "biases in its attention"),
        (yes("use_embed_norm"), "embeddings without a norm"),
        (yes("use_sconv"), "no convolutions"),
        (
            yes("shared_expert_sink"),
            "shared experts the router does not score",
        ),
        (yes("use_gate_bias"), "a router without a bias"),
        (yes("norm_after_topk"), "scores of all experts together"),
        (yes("use_global_scale"), "feed-forwards without a scale"),
        (
            config["gate_activation"].as_str() == Some("sigmoid"),
            "experts scored by another function than a sigmoid",
        ),
        (config["final_logit_softcapping"].is_null(), "capped logits"),
    ] {
        if !holds {
            bail!("Inkling with {what} is not converted");
        }
    }

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("model_max_length")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (
            key("feed_forward_length"),
            u(need("dense_intermediate_size")?),
        ),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            GgufValue::Array(vec![u(kv_heads); layers]),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(need("n_routed_experts")?)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("vocab_size"), u(vocab_size)),
        (
            key("expert_feed_forward_length"),
            u(need("intermediate_size")?),
        ),
        (key("expert_shared_count"), u(need("n_shared_experts")?)),
        (key("expert_weights_scale"), f(num("route_scale")?)),
        (key("expert_gating_func"), u(2)),
        (key("attention.sliding_window"), u(window)),
        (
            key("attention.sliding_window_pattern"),
            GgufValue::Array(sliding.iter().map(|&b| GgufValue::Bool(b)).collect()),
        ),
        (key("d_rel"), u(need("d_rel")?)),
        (key("rel_extent"), u(need("rel_extent")?)),
        (key("rel_extent_swa"), u(window)),
        (key("shortconv_kernel"), u(need("sconv_kernel_size")?)),
        (key("dense_block_count"), u(dense)),
        (
            key("logit_scale_denom"),
            f(num("logits_mup_width_multiplier")?),
        ),
        (key("log_scaling_n_floor"), f(num("log_scaling_n_floor")?)),
        (key("log_scaling_alpha"), f(num("log_scaling_alpha")?)),
        (key("unpadded_vocab_size"), u(need("unpadded_vocab_size")?)),
    ];

    let add = |name: String, from: String| {
        let convolution = name.contains(".shortconv_");
        let mapped = Mapped::new(name, Source::Tensor(from));
        if convolution {
            mapped.with(Transform::Squeeze)
        } else {
            mapped
        }
    };
    let llm = |s: &str| format!("model.llm.{s}.weight");
    let mut tensors = vec![
        add("token_embd.weight".into(), llm("embed")),
        add("token_embd_norm.weight".into(), llm("embed_norm")),
        add("output_norm.weight".into(), llm("norm")),
        add("output.weight".into(), llm("unembed")),
    ];
    for layer in 0..layers {
        let at = |s: &str| format!("model.llm.layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let (table, fused): (Table, Table) = if layer < dense {
            (&DENSE, &[("mlp.w13_dn.weight", "")])
        } else {
            (
                &ROUTED,
                &[
                    ("mlp.experts.w13_weight", "_exps"),
                    ("mlp.shared_experts.shared_w13_weight", "_shexp"),
                ],
            )
        };
        for (from, to) in COMMON.iter().chain(table) {
            tensors.push(add(blk(to), at(from)));
        }
        for (from, kind) in fused {
            for (second, projection) in [(false, "gate"), (true, "up")] {
                tensors.push(Mapped::new(
                    blk(&format!("ffn_{projection}{kind}.weight")),
                    Source::Alternate {
                        name: at(from),
                        second,
                    },
                ));
            }
        }
    }
    let skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: Style::Family {
            split: "gpt-4o",
            pre: "inkling",
            special: &[],
        },
        tokenizer_overrides: Vec::new(),
    }))
}
