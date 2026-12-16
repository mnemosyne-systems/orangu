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
//! `kimi-k3` — Kimi K3: linear-attention layers and latent-attention layers,
//! over a mixture of experts that runs in a narrower space.
//!
//! What the table has to know:
//!
//! - **Two kinds of layer.** `full_attn_layers` names, counting from one, the
//!   layers that attend through a compressed latent (MLA); the rest are linear
//!   attention (KDA). The file says which is which with a KV head count per
//!   layer: one for a latent layer, none for a linear one. Both call their
//!   output gate `g_proj`, and the file does not.
//! - **The latent layers' `kv_b` projection is split per head** into the key
//!   part, transposed, and the value part.
//! - **The linear layers' decay is stored as its logarithm**, with more
//!   entries than there are heads, and written as the negated rate of each
//!   head.
//! - **A residual score is a norm and a projection**, only ever used as their
//!   product, which is what is written.
//! - **The routed experts are packed four-bit floats**, which a quantized file
//!   can hold as they are ([`Source::Packed`]).
//!
//! The vision tower and its projector are left out.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::{Conversion, Mapped, Source, Transform, check_all_read, find_usize, require_usize};

/// Every layer's checkpoint suffixes and their GGUF names.
const COMMON: [(&str, &str); 3] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
];

/// A linear-attention layer's.
const LINEAR: [(&str, &str); 9] = [
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_norm.weight", "ssm_norm.weight"),
    ("self_attn.b_proj.weight", "ssm_beta.weight"),
    ("self_attn.f_a_proj.weight", "ssm_f_a.weight"),
    ("self_attn.f_b_proj.weight", "ssm_f_b.weight"),
    ("self_attn.g_proj.weight", "ssm_g.weight"),
    ("self_attn.dt_bias", "ssm_dt.bias"),
];

/// A latent-attention layer's, `kv_b_proj` apart.
const LATENT: [(&str, &str); 6] = [
    ("self_attn.g_proj.weight", "attn_gate.weight"),
    ("self_attn.q_a_proj.weight", "attn_q_a.weight"),
    ("self_attn.q_a_layernorm.weight", "attn_q_a_norm.weight"),
    ("self_attn.q_b_proj.weight", "attn_q_b.weight"),
    (
        "self_attn.kv_a_proj_with_mqa.weight",
        "attn_kv_a_mqa.weight",
    ),
    ("self_attn.kv_a_layernorm.weight", "attn_kv_a_norm.weight"),
];

/// A dense layer's feed-forward.
const DENSE: [(&str, &str); 3] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// A routed layer's router, its projections in and out of the experts'
/// space, and its shared experts.
const ROUTED: [(&str, &str); 8] = [
    ("gate.weight", "ffn_gate_inp.weight"),
    ("gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("routed_expert_down_proj.weight", "ffn_routed_down.weight"),
    ("routed_expert_norm.weight", "ffn_routed_norm.weight"),
    ("routed_expert_up_proj.weight", "ffn_routed_up.weight"),
    ("shared_experts.gate_proj.weight", "ffn_gate_shexp.weight"),
    ("shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    ("shared_experts.down_proj.weight", "ffn_down_shexp.weight"),
];

/// A layer's routed experts: gate, down, up.
const EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps.weight"),
    ("w2", "ffn_down_exps.weight"),
    ("w3", "ffn_up_exps.weight"),
];

/// Parts of the checkpoint that are models of their own.
const LEFT_OUT: [&str; 2] = ["vision_tower.", "mm_projector."];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    // The text model's own class is an older model's; its closing residual
    // score tells the two apart.
    if hf != "KimiK3ForConditionalGeneration"
        && !(hf == "KimiLinearForCausalLM"
            && weights.has("language_model.model.output_attn_res_norm.weight"))
    {
        return Ok(None);
    }
    let arch = "kimi-k3";
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let flag = |k: &str| config[k].as_bool().unwrap_or(false);
    let linear = &config["linear_attn_config"];
    for (holds, what) in [
        (flag("mla_use_nope"), "rotated latent attention"),
        (flag("mla_use_output_gate"), "ungated latent attention"),
        (
            linear["use_full_rank_gate"].as_bool().unwrap_or(false),
            "low-rank linear-attention gates",
        ),
        (
            config["hidden_act"].as_str() == Some("situ"),
            "another activation than situ",
        ),
        (
            config["moe_router_activation_func"].as_str() == Some("sigmoid"),
            "another expert scoring than sigmoid",
        ),
        (
            find_usize(config, &["num_nextn_predict_layers"]).unwrap_or(0) == 0,
            "next-token prediction layers",
        ),
        (
            linear["num_heads"] == config["num_attention_heads"],
            "linear attention of another head count",
        ),
        (!flag("tie_word_embeddings"), "tied embeddings"),
    ] {
        if !holds {
            bail!("Kimi K3 with {what} is not converted");
        }
    }

    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let kv_lora = need("kv_lora_rank")?;
    let nope = need("qk_nope_head_dim")?;
    let rope = need("qk_rope_head_dim")?;
    let v_dim = need("v_head_dim")?;
    let experts = need("num_experts")?;
    let dense_first = need("first_k_dense_replace")?;
    let vocab_size = need("vocab_size")?;
    let full: Vec<u64> = linear["full_attn_layers"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no full_attn_layers"))?
        .iter()
        .filter_map(Value::as_u64)
        .collect();
    let is_latent = |layer: usize| full.contains(&(layer as u64 + 1));

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let mut metadata: Vec<(String, GgufValue)> = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            GgufValue::Array((0..layers).map(|l| u(is_latent(l).into())).collect()),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(experts)),
        (key("expert_used_count"), u(need("num_experts_per_token")?)),
        (key("vocab_size"), u(vocab_size)),
        (
            key("ssm.conv_kernel"),
            u(require_usize(linear, &["short_conv_kernel_size"])?),
        ),
        (
            key("kda.head_dim"),
            u(require_usize(linear, &["head_dim"])?),
        ),
    ];
    if let Some(bound) = linear["gate_lower_bound"].as_f64() {
        metadata.push((key("kda.gate_lower_bound"), f(bound)));
    }
    metadata.extend([
        (key("attention.q_lora_rank"), u(need("q_lora_rank")?)),
        (key("attention.kv_lora_rank"), u(kv_lora)),
        (key("rope.dimension_count"), u(rope)),
        (key("attention.key_length"), u(kv_lora + rope)),
        (key("attention.value_length"), u(kv_lora)),
        (key("attention.key_length_mla"), u(nope + rope)),
        (key("attention.value_length_mla"), u(v_dim)),
        (
            key("expert_feed_forward_length"),
            u(need("moe_intermediate_size")?),
        ),
        (key("expert_shared_count"), u(need("num_shared_experts")?)),
        (key("leading_dense_block_count"), u(dense_first)),
        (
            key("expert_weights_scale"),
            f(num("routed_scaling_factor")?),
        ),
        (
            key("expert_weights_norm"),
            GgufValue::Bool(flag("moe_renormalize")),
        ),
        (key("expert_gating_func"), u(2)),
        (
            key("expert_latent_length"),
            u(need("routed_expert_hidden_size")?),
        ),
        (key("activation.situ_beta"), f(num("activation_situ_beta")?)),
        (
            key("activation.situ_linear_beta"),
            f(num("activation_situ_linear_beta")?),
        ),
        (key("attn_res.block_size"), u(need("attn_res_block_size")?)),
    ]);

    let of = |s: &str| format!("language_model.{s}");
    let mut tensors = Vec::new();
    let add = |tensors: &mut Vec<Mapped>, from: String, to: String| {
        tensors.push(Mapped::new(to, Source::Tensor(from)));
    };
    for (from, to) in [
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("model.norm.weight", "output_norm.weight"),
        ("lm_head.weight", "output.weight"),
    ] {
        add(&mut tensors, of(from), to.into());
    }
    let score = |name: String, at: String| {
        Mapped::new(
            name,
            Source::Product(format!("{at}_norm.weight"), format!("{at}_proj.weight")),
        )
    };
    tensors.push(score(
        "output_res_score.weight".into(),
        of("model.output_attn_res"),
    ));
    for layer in 0..layers {
        let at = |s: &str| of(&format!("model.layers.{layer}.{s}"));
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let latent = is_latent(layer);
        let table: &[(&str, &str)] = if latent { &LATENT } else { &LINEAR };
        for (from, to) in COMMON.iter().chain(table) {
            add(&mut tensors, at(from), blk(to));
        }
        tensors.push(score(
            blk("attn_res_score.weight"),
            at("self_attention_res"),
        ));
        tensors.push(score(blk("ffn_res_score.weight"), at("mlp_res")));
        if latent {
            let kv_b = at("self_attn.kv_b_proj.weight");
            let part = |offset, count, transpose| Source::HeadRows {
                name: kv_b.clone(),
                heads,
                offset,
                count,
                transpose,
            };
            tensors.push(Mapped::new(blk("attn_k_b.weight"), part(0, nope, true)));
            tensors.push(Mapped::new(
                blk("attn_v_b.weight"),
                part(nope, v_dim, false),
            ));
        } else {
            tensors.push(
                Mapped::new(blk("ssm_a"), Source::Tensor(at("self_attn.A_log")))
                    .with(Transform::First(heads))
                    .with(Transform::NegExp),
            );
            for x in ["q", "k", "v"] {
                tensors.push(
                    Mapped::new(
                        blk(&format!("ssm_conv1d_{x}.weight")),
                        Source::Tensor(at(&format!("self_attn.{x}_conv1d.weight"))),
                    )
                    .with(Transform::Conv4d),
                );
            }
        }
        if layer < dense_first {
            for (from, to) in DENSE {
                add(&mut tensors, at(from), blk(to));
            }
            continue;
        }
        let moe = |s: &str| at(&format!("block_sparse_moe.{s}"));
        for (from, to) in ROUTED {
            add(&mut tensors, moe(from), blk(to));
        }
        for (projection, name) in EXPERTS {
            let expert = |e: usize, part: &str| moe(&format!("experts.{e}.{projection}.{part}"));
            let source = if weights.has(&expert(0, "weight_packed")) {
                Source::Packed {
                    kept: orangu::dequantize::GGML_TYPE_MXFP4,
                    matrices: (0..experts)
                        .map(|e| (expert(e, "weight_packed"), expert(e, "weight_scale")))
                        .collect(),
                }
            } else {
                Source::Stack((0..experts).map(|e| expert(e, "weight")).collect())
            };
            tensors.push(Mapped::new(blk(name), source));
        }
    }
    let skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    check_all_read(weights, &tensors, &skipped, arch)?;

    // The tokenizer's own end token ends a document; a turn ends on the one
    // config.json names.
    let eos = find_usize(config, &["eos_token_id"])
        .map(|id| ("tokenizer.ggml.eos_token_id".to_string(), u(id)));
    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: super::tokenizer::Style::Tiktoken { pre: "kimi-k2" },
        tokenizer_overrides: eos.into_iter().collect(),
    }))
}
