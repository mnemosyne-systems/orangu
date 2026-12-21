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

//! `nemotron_h` and `nemotron_h_moe` — Nemotron-H: the Nemotron Nano 2 and
//! Nemotron 3 models.
//!
//! - **A block is one sub-layer**: a state-space mixer, an attention, a
//!   feed-forward or routed experts, each with one norm in front.
//!   `hybrid_override_pattern` has a letter for each, or `layer_types` a name;
//!   the file says the same with two lists, a block's key and value heads and
//!   its feed-forward width, both zero for a mixer.
//! - **Nothing rotates**, and the squared-ReLU feed-forwards have no gate.
//! - **The state's decay** is stored as its logarithm and written negated.
//!
//! A draft head (`mtp.*`) is left out.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{
    Conversion, Mapped, Source, Transform, check_all_read, find, find_usize, require_usize,
};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Mixer,
    Attention,
    Dense,
    Routed,
}

/// What each block is.
fn kinds(config: &Value) -> Result<Vec<Kind>> {
    if let Some(pattern) = config["hybrid_override_pattern"].as_str() {
        return pattern
            .chars()
            .map(|c| match c {
                'M' => Ok(Kind::Mixer),
                '*' => Ok(Kind::Attention),
                '-' => Ok(Kind::Dense),
                'E' => Ok(Kind::Routed),
                other => bail!("hybrid_override_pattern has a block {other:?}"),
            })
            .collect();
    }
    find(config, &["layer_types", "layers_block_type"])
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("config.json does not say what each layer is"))?
        .iter()
        .map(|t| match t.as_str().unwrap_or("") {
            "linear_attention" | "mamba" => Ok(Kind::Mixer),
            "full_attention" | "attention" => Ok(Kind::Attention),
            "mlp" => Ok(Kind::Dense),
            "moe" => Ok(Kind::Routed),
            other => bail!("layer_types has a layer {other:?}"),
        })
        .collect()
}

const MIXER: [(&str, &str, Transform); 7] = [
    ("in_proj.weight", "ssm_in.weight", Transform::None),
    ("out_proj.weight", "ssm_out.weight", Transform::None),
    ("conv1d.weight", "ssm_conv1d.weight", Transform::Squeeze),
    ("conv1d.bias", "ssm_conv1d.bias", Transform::None),
    ("dt_bias", "ssm_dt.bias", Transform::None),
    ("A_log", "ssm_a", Transform::NegExp),
    ("D", "ssm_d", Transform::Column),
];

const ATTENTION: [(&str, &str); 4] = [
    ("q_proj.weight", "attn_q.weight"),
    ("k_proj.weight", "attn_k.weight"),
    ("v_proj.weight", "attn_v.weight"),
    ("o_proj.weight", "attn_output.weight"),
];

const DENSE: [(&str, &str); 2] = [
    ("up_proj.weight", "ffn_up.weight"),
    ("down_proj.weight", "ffn_down.weight"),
];

const ROUTED: [(&str, &str); 4] = [
    ("gate.weight", "ffn_gate_inp.weight"),
    ("gate.e_score_correction_bias", "exp_probs_b.bias"),
    ("shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    ("shared_experts.down_proj.weight", "ffn_down_shexp.weight"),
];

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != "NemotronHForCausalLM" {
        return Ok(None);
    }
    let kinds = kinds(config)?;
    let routed = kinds.contains(&Kind::Routed);
    if routed && kinds.contains(&Kind::Dense) {
        bail!("Nemotron-H with both dense and routed feed-forwards is not converted");
    }
    let arch = if routed {
        "nemotron_h_moe"
    } else {
        "nemotron_h"
    };
    let need = |k: &str| require_usize(config, &[k]);
    let yes = |k: &str| config[k].as_bool() == Some(true);
    let layers = kinds.len();
    for (holds, what) in [
        (need("num_hidden_layers")? == layers, "layers of no kind"),
        (!yes("attention_bias"), "biases in its attention"),
        (!yes("mlp_bias"), "biases in its feed-forwards"),
        (!yes("use_bias"), "biases in its mixers"),
        (
            config["use_conv_bias"].as_bool() != Some(false),
            "a convolution without a bias",
        ),
        (
            config["mlp_hidden_act"]
                .as_str()
                .is_none_or(|a| a == "relu2"),
            "another activation than a squared ReLU",
        ),
        (
            find(config, &["moe_latent_size"]).is_none_or(Value::is_null),
            "experts in a narrower space",
        ),
        (config["sliding_window"].is_null(), "a sliding window"),
    ] {
        if !holds {
            bail!("Nemotron-H with {what} is not converted");
        }
    }

    let embed = need("hidden_size")?;
    let heads = need("num_attention_heads")?;
    let head_dim = find_usize(config, &["head_dim"]).unwrap_or(embed / heads);
    let kv_heads = find_usize(config, &["num_key_value_heads"]).unwrap_or(heads);
    let state = require_usize(config, &["ssm_state_size", "mamba_state_dim"])?;
    let groups = require_usize(config, &["n_groups", "mamba_num_groups"])?;
    let ssm_heads = need("mamba_num_heads")?;
    let inner = ssm_heads * need("mamba_head_dim")?;
    let vocab_size = need("vocab_size")?;
    let ff = if routed {
        need("moe_intermediate_size")?
    } else {
        need("intermediate_size")?
    };
    let eps = find(config, &["layer_norm_epsilon", "norm_eps", "rms_norm_eps"])
        .and_then(Value::as_f64)
        .ok_or_else(|| anyhow!("config.json has no layer_norm_epsilon"))?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let each =
        |of: &dyn Fn(Kind) -> usize| GgufValue::Array(kinds.iter().map(|&k| u(of(k))).collect());
    let mut metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(embed)),
        (
            key("feed_forward_length"),
            each(&|k| match k {
                Kind::Dense | Kind::Routed => ff,
                _ => 0,
            }),
        ),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            each(&|k| if k == Kind::Attention { kv_heads } else { 0 }),
        ),
        (key("attention.layer_norm_rms_epsilon"), f(eps)),
        (key("attention.layer_norm_epsilon"), f(eps)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("vocab_size"), u(vocab_size)),
        (key("ssm.conv_kernel"), u(need("conv_kernel")?)),
        (key("ssm.state_size"), u(state)),
        (key("ssm.group_count"), u(groups)),
        (key("ssm.inner_size"), u(inner)),
        (key("ssm.time_step_rank"), u(ssm_heads)),
    ];
    let experts = if routed { need("n_routed_experts")? } else { 0 };
    if routed {
        let shared = need("n_shared_experts")?;
        metadata.extend([
            (key("expert_count"), u(experts)),
            (key("expert_used_count"), u(need("num_experts_per_tok")?)),
            (
                key("expert_group_count"),
                u(find_usize(config, &["n_group"]).unwrap_or(1)),
            ),
            (
                key("expert_group_used_count"),
                u(find_usize(config, &["topk_group"]).unwrap_or(1)),
            ),
            (key("expert_feed_forward_length"), u(ff)),
            (
                key("expert_shared_feed_forward_length"),
                u(need("moe_shared_expert_intermediate_size")?),
            ),
            (key("expert_shared_count"), u(shared)),
            (
                key("expert_weights_norm"),
                GgufValue::Bool(config["norm_topk_prob"].as_bool().unwrap_or(true)),
            ),
            (
                key("expert_weights_scale"),
                f(config["routed_scaling_factor"].as_f64().unwrap_or(1.0)),
            ),
        ]);
    }

    let root = if weights.has("model.embeddings.weight") {
        "model"
    } else {
        "backbone"
    };
    let add = |name: String, from: String| Mapped::new(name, Source::Tensor(from));
    let mut tensors = vec![
        add(
            "token_embd.weight".into(),
            format!("{root}.embeddings.weight"),
        ),
        add("output_norm.weight".into(), format!("{root}.norm_f.weight")),
    ];
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| n.starts_with("mtp."))
        .map(str::to_string)
        .collect();
    if yes("tie_word_embeddings") {
        skipped.push("lm_head.weight".into());
    } else {
        tensors.push(add("output.weight".into(), "lm_head.weight".into()));
    }
    for (layer, &kind) in kinds.iter().enumerate() {
        let at = |s: &str| format!("{root}.layers.{layer}.mixer.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        tensors.push(add(
            blk("attn_norm.weight"),
            format!("{root}.layers.{layer}.norm.weight"),
        ));
        let table: &[(&str, &str)] = match kind {
            Kind::Mixer => {
                for (from, to, transform) in MIXER {
                    let mapped = add(blk(to), at(from)).with(transform);
                    tensors.push(if to == "ssm_a" {
                        mapped.with(Transform::Column)
                    } else {
                        mapped
                    });
                }
                tensors.push(
                    add(blk("ssm_norm.weight"), at("norm.weight")).with(Transform::Split(groups)),
                );
                &[]
            }
            Kind::Attention => &ATTENTION,
            Kind::Dense => &DENSE,
            Kind::Routed => {
                for projection in ["up", "down"] {
                    let each = (0..experts)
                        .map(|e| at(&format!("experts.{e}.{projection}_proj.weight")))
                        .collect();
                    tensors.push(Mapped::new(
                        blk(&format!("ffn_{projection}_exps.weight")),
                        Source::Stack(each),
                    ));
                }
                &ROUTED
            }
        };
        tensors.extend(table.iter().map(|(from, to)| add(blk(to), at(from))));
    }
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: Style::Family {
            split: "tekken",
            pre: "pixtral",
            special: &[],
        },
        tokenizer_overrides: Vec::new(),
    }))
}
