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

//! `muse-glimmer` and `muse-spark` — Muse Glimmer, dense, and Muse Spark, a
//! mixture of experts.
//!
//! - **Two kinds of attention layer**: those with a sliding window rotate,
//!   the others do not.
//! - **Queries and keys are normalized without weights**, the queries then
//!   scaled by `qk_scale_factor`. The file has a norm for each: the factor,
//!   and ones.
//! - **Rotation pairs neighbours** in the file, so the rows of the queries and
//!   keys are regrouped ([`Transform::PermuteRotary`]).
//! - **Every norm is stored as its offset from one**, save the last.
//! - **Muse Spark mixes each sub-layer's output in** rather than adding it.
//!   One learned gate per channel gives the share of the residual and of the
//!   output; the file has both.
//! - **Muse Spark's experts** run in a narrower space, with a norm on the way
//!   in and on each expert's output. Their scores are scaled as the logits
//!   are, which the file has in the router's weights.
//!
//! The vision and audio towers belong to a file of their own.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{Conversion, Mapped, Source, Transform, check_all_read, find_usize, require_usize};

/// What both have in a block.
const COMMON: [(&str, &str); 8] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.gate_proj.weight", "attn_gate.weight"),
];

const GLIMMER: [(&str, &str); 4] = [
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

const SPARK: [(&str, &str); 7] = [
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("mlp.pre_expert_proj.weight", "ffn_latent_down.weight"),
    ("mlp.post_expert_proj.weight", "ffn_latent_up.weight"),
    ("mlp.pre_expert_norm.weight", "ffn_pre_exp_norm.weight"),
    (
        "mlp.experts.post_expert_norm.weight",
        "ffn_post_exp_norm.weight",
    ),
    ("mlp.experts.down_proj", "ffn_down_exps.weight"),
];

/// Checkpoint prefixes of the parts other files carry.
const LEFT_OUT: [&str; 7] = [
    "model.visual.",
    "model.vision_tower.",
    "model.vision_adapter.",
    "model.vision_projection.",
    "model.audio_tower.",
    "model.multi_modal_projector.",
    "model.audio",
];

/// The smallest square a residual's share is the root of.
const SHARE_FLOOR: f64 = 1e-3;

/// The shares of the residual and of a sub-layer's output that the gate
/// values `gate` stand for.
fn shares(gate: &[f32], temperature: f64) -> (Vec<f32>, Vec<f32>) {
    gate.iter()
        .map(|&g| {
            let output = 1.0 / (1.0 + (-f64::from(g) / temperature).exp());
            let residual = ((1.0 - output) * (1.0 + output)).max(SHARE_FLOOR).sqrt();
            (residual as f32, output as f32)
        })
        .unzip()
}

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    let arch = match hf {
        "MuseGlimmerForConditionalGeneration" | "MuseGlimmerForCausalLM" => "muse-glimmer",
        "MuseSparkForConditionalGeneration" | "MuseSparkForCausalLM" => "muse-spark",
        _ => return Ok(None),
    };
    let spark = arch == "muse-spark";
    let prefix = ["model.language_model.", "model."]
        .into_iter()
        .find(|p| weights.has(&format!("{p}embed_tokens.weight")))
        .ok_or_else(|| anyhow!("the checkpoint has no token embedding"))?;
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let kv_heads = need("num_key_value_heads")?;
    let head_dim = need("head_dim")?;
    let vocab_size = need("vocab_size")?;
    let sliding: Vec<bool> = config["layer_types"]
        .as_array()
        .ok_or_else(|| anyhow!("config.json has no layer_types"))?
        .iter()
        .map(|t| t.as_str() == Some("sliding_attention"))
        .take(layers)
        .collect();
    // A rate for each layer: one for all that slide, and none for the others.
    let theta = match config["layer_rope_theta"].as_array() {
        Some(rates) => {
            let rate = |l: usize| rates.get(l).and_then(Value::as_f64).unwrap_or(0.0);
            let one = (0..layers).map(rate).find(|&r| r != 0.0).unwrap_or(0.0);
            if (0..layers).any(|l| rate(l) != if sliding[l] { one } else { 0.0 }) {
                bail!("{hf} that rotates other layers than the sliding ones is not converted");
            }
            one
        }
        None => config["rope_parameters"]["rope_theta"]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no rotation rate"))?,
    };
    let yes = |k: &str| config[k].as_bool() == Some(true);
    for (holds, what) in [
        (sliding.len() == layers, "a layer of no kind"),
        (!yes("attention_bias"), "biases in its attention"),
        (!yes("tie_word_embeddings"), "tied embeddings"),
        (
            !spark || find_usize(config, &["num_shared_experts"]).unwrap_or(0) == 0,
            "shared experts",
        ),
        (
            !spark
                || config["mlp_layer_types"]
                    .as_array()
                    .is_none_or(|l| l.iter().all(|t| t.as_str() == Some("sparse"))),
            "dense layers",
        ),
    ] {
        if !holds {
            bail!("{hf} with {what} is not converted");
        }
    }

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let mut metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(heads)),
        (key("attention.head_count_kv"), u(kv_heads)),
        (key("rope.freq_base"), f(theta)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("rope.dimension_count"), u(head_dim)),
        (key("logit_scale"), f(num("output_multiplier")?)),
        (key("attention.sliding_window"), u(need("sliding_window")?)),
        (
            key("attention.sliding_window_pattern"),
            GgufValue::Array(sliding.iter().map(|&b| GgufValue::Bool(b)).collect()),
        ),
    ];
    if let Some(cap) = config["final_logit_softcapping"].as_f64() {
        metadata.push((key("final_logit_softcapping"), f(cap)));
    }
    let output_scale = num("output_multiplier")?;
    let post_eps = num("post_norm_eps")?;
    let temperature = if spark {
        metadata.extend([
            (key("rope.freq_base_swa"), f(theta)),
            (key("post_norm_epsilon"), f(post_eps)),
            (key("expert_count"), u(need("num_local_experts")?)),
            (key("expert_used_count"), u(need("num_experts_per_tok")?)),
            (key("expert_gating_func"), u(2)),
            (
                key("expert_weights_norm"),
                GgufValue::Bool(config["norm_topk_prob"].as_bool().unwrap_or(true)),
            ),
            (
                key("expert_weights_scale"),
                f(config["routed_scaling_factor"].as_f64().unwrap_or(1.0)),
            ),
            (
                key("expert_feed_forward_length"),
                u(need("moe_intermediate_size")?),
            ),
            (key("moe_latent_size"), u(need("moe_hidden_size")?)),
        ]);
        num("residual_gate_temperature")?
    } else {
        // The reader has the dense model's built in.
        if post_eps != 1e-8 {
            bail!("{hf} with a post_norm_eps of {post_eps} is not converted");
        }
        1.0
    };

    let add = |name: String, from: String| {
        let offset = name.ends_with("norm.weight");
        let mapped = Mapped::new(name, Source::Tensor(from));
        if offset {
            mapped.with(Transform::AddOne)
        } else {
            mapped
        }
    };
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    let mut tensors = vec![
        add(
            "token_embd.weight".into(),
            format!("{prefix}embed_tokens.weight"),
        ),
        // The only norm stored as it is.
        Mapped::new(
            "output_norm.weight",
            Source::Tensor(format!("{prefix}norm.weight")),
        ),
        add("output.weight".into(), "lm_head.weight".into()),
    ];
    let scale = num("qk_scale_factor")? as f32;
    for layer in 0..layers {
        let at = |s: &str| format!("{prefix}layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let own: &[(&str, &str)] = if spark { &SPARK } else { &GLIMMER };
        for (from, to) in COMMON.iter().chain(own) {
            let mapped = add(blk(to), at(from));
            tensors.push(match *to {
                "attn_q.weight" => mapped.with(Transform::PermuteRotary { heads }),
                "attn_k.weight" => mapped.with(Transform::PermuteRotary { heads: kv_heads }),
                "ffn_gate_inp.weight" => mapped.with(Transform::Scale(output_scale as f32)),
                _ => mapped,
            });
        }
        let mut values = |name: &str, values: Vec<f32>| {
            let shape = vec![values.len()];
            tensors.push(Mapped::new(blk(name), Source::Values { values, shape }));
        };
        values("attn_q_norm.weight", vec![scale; head_dim]);
        values("attn_k_norm.weight", vec![1.0; head_dim]);
        if !spark {
            continue;
        }
        for (gate, name) in [
            ("post_attention_residual_gate.gate", "attn_resid"),
            ("post_feedforward_residual_gate.gate", "ffn_resid"),
        ] {
            let (residual, output) = shares(&weights.tensor(&at(gate))?.0, temperature);
            values(&format!("{name}_alpha.weight"), residual);
            values(&format!("{name}_beta.weight"), output);
            skipped.push(at(gate));
        }
        for (second, name) in [(false, "ffn_gate_exps"), (true, "ffn_up_exps")] {
            let name = blk(&format!("{name}.weight"));
            let fused = at("mlp.experts.gate_up_proj");
            tensors.push(Mapped::new(
                name,
                Source::Half {
                    name: fused,
                    second,
                },
            ));
        }
    }
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: Style::Family {
            split: "gpt-4o",
            pre: "llama4",
            special: &[],
        },
        tokenizer_overrides: Vec::new(),
    }))
}
