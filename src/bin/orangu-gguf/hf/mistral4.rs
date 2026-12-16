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

//! `mistral-large4` — Mistral Large 4: latent attention over the positions an
//! indexer picks, and experts behind a dense layer.
//!
//! The weights carry Mistral's own names, and the settings that go with them
//! are in `params.json`.
//!
//! - **Latent attention without a query bottleneck.** The matrix that expands
//!   the latent holds each head's key and value rows together; the file wants
//!   them apart, the keys transposed ([`super::latent_expansion`]). Every
//!   fourth layer does not rotate, and its keys are wider by the part that
//!   otherwise would.
//! - **Layers that read another's latent** have no projection into one.
//! - **Rotation rates** scaled by a learned `exp(alpha)`, written as the
//!   divisors `exp(-alpha)`.
//! - **A scale and an offset per head** for the attention and the indexer.
//!
//! The vision tower and the draft model belong to files of their own and are
//! not converted here.

use anyhow::{Context, Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;
use std::path::Path;

use super::{Conversion, Mapped, Source, Transform, check_all_read, find_usize, require_usize};

/// Checkpoint prefixes of the parts other files carry.
const LEFT_OUT: [&str; 5] = [
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "mtp_dspark.",
];

/// Suffixes every block has.
const COMMON: [(&str, &str); 6] = [
    ("attention_norm.weight", "attn_norm.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("attention.wq.weight", "attn_q.weight"),
    ("attention.wo.weight", "attn_output.weight"),
    ("attention.ssmax_scaling.s", "attn_ssmax.weight"),
    ("attention.ssmax_scaling.b", "attn_ssmax.bias"),
];

/// A block's projection into a latent of its own.
const LATENT: [(&str, &str); 2] = [
    ("attention.wkv_a_with_mqa.weight", "attn_kv_a_mqa.weight"),
    ("attention.kv_a_norm.weight", "attn_kv_a_norm.weight"),
];

/// The indexer of a block that picks positions itself.
const INDEXER: [(&str, &str); 9] = [
    ("attention.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("attention.indexer.wk.weight", "indexer.attn_k.weight"),
    (
        "attention.indexer.weights_proj.weight",
        "indexer.proj.weight",
    ),
    ("attention.indexer.k_norm.weight", "indexer.k_norm.weight"),
    ("attention.indexer.k_norm.bias", "indexer.k_norm.bias"),
    (
        "attention.indexer.q_input_norm.weight",
        "indexer.q_norm.weight",
    ),
    ("attention.indexer.q_input_norm.bias", "indexer.q_norm.bias"),
    ("attention.indexer.ssmax_scaling.s", "indexer.ssmax.weight"),
    ("attention.indexer.ssmax_scaling.b", "indexer.ssmax.bias"),
];

/// A dense block's feed-forward.
const DENSE: [(&str, &str); 3] = [
    ("feed_forward.w1.weight", "ffn_gate.weight"),
    ("feed_forward.w3.weight", "ffn_up.weight"),
    ("feed_forward.w2.weight", "ffn_down.weight"),
];

/// A routed block's feed-forward beside its experts.
const ROUTED: [(&str, &str); 4] = [
    ("gate.weight", "ffn_gate_inp.weight"),
    ("shared_experts.w1.weight", "ffn_gate_shexp.weight"),
    ("shared_experts.w3.weight", "ffn_up_shexp.weight"),
    ("shared_experts.w2.weight", "ffn_down_shexp.weight"),
];

/// An expert's projections and the stacks they go into.
const EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps.weight"),
    ("w3", "ffn_up_exps.weight"),
    ("w2", "ffn_down_exps.weight"),
];

pub fn plan(hf: &str, weights: &SafeTensorsSet, dir: &Path) -> Result<Option<Conversion>> {
    if hf != "MistralLarge4ForConditionalGeneration" {
        return Ok(None);
    }
    let arch = "mistral-large4";
    let path = dir.join("params.json");
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let params: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let need = |k: &str| require_usize(&params, &[k]);
    let number = |from: &Value, k: &str| {
        from[k]
            .as_f64()
            .ok_or_else(|| anyhow!("params.json has no {k}"))
    };
    let (dsa, moe, yarn) = (&params["dsa"], &params["moe"], &params["yarn"]);
    let layers = need("n_layers")?;
    let heads = need("n_heads")?;
    let rope = need("qk_rope_head_dim")?;
    let nope = need("qk_nope_head_dim")?;
    let v_dim = need("v_head_dim")?;
    let kv_lora = need("kv_lora_rank")?;
    let vocab_size = need("vocab_size")?;
    let experts = require_usize(moe, &["num_experts"])?;
    let dense_first = require_usize(moe, &["first_k_dense_replace"])?;
    let yes = |v: &Value| v.as_bool() == Some(true);
    for (holds, what) in [
        (params["q_lora_rank"].is_null(), "a query bottleneck"),
        (yes(&params["ssmax_scaling"]), "unscaled attention"),
        (yes(&dsa["ssmax_scaling"]), "an unscaled indexer"),
        (
            yes(&dsa["match_nope"]),
            "an indexer that rotates where the attention does not",
        ),
        (
            find_usize(dsa, &["rope_head_dim"]).is_none_or(|d| d == rope),
            "an indexer of another rotation",
        ),
        (
            yes(&params["lerope"]),
            "rotation rates that are not learned",
        ),
        (
            yarn["apply_scale"].as_bool() == Some(false),
            "a rotation that scales the attention",
        ),
        (
            find_usize(moe, &["num_expert_groups"]).unwrap_or(1) == 1,
            "expert groups",
        ),
        (
            find_usize(moe, &["route_every_n"]).unwrap_or(1) == 1,
            "dense layers among the routed ones",
        ),
        (!yes(&params["tied_embeddings"]), "tied embeddings"),
    ] {
        if !holds {
            bail!("Mistral Large 4 with {what} is not converted");
        }
    }
    // A pattern shorter than the model repeats.
    let pattern = |from: &Value, default: &str, word: &str| -> Vec<bool> {
        let text = from.as_str().unwrap_or(default);
        let one: Vec<bool> = text.split(',').map(|w| w == word).collect();
        one.into_iter().cycle().take(layers).collect()
    };
    let rotates = pattern(&params["nope"], "rope", "rope");
    let picks = pattern(&dsa["sharing"], "full", "full");
    let sources: Vec<usize> = match params["kv_sharing"]["source_layers_str"].as_str() {
        Some(list) => list
            .split(',')
            .map(|n| {
                n.trim()
                    .parse()
                    .with_context(|| format!("kv_sharing {n:?}"))
            })
            .collect::<Result<_>>()?,
        None if params["kv_sharing"].is_null() => (0..layers).collect(),
        None => bail!("params.json shares latents in a way this tool does not know"),
    };
    if sources.len() != layers {
        bail!("kv_sharing is not one source for each of {layers} layers");
    }

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let flags = |l: &[bool]| GgufValue::Array(l.iter().map(|b| GgufValue::Bool(*b)).collect());
    let metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("dim")?)),
        (key("feed_forward_length"), u(need("hidden_dim")?)),
        (key("attention.head_count"), u(heads)),
        (key("attention.head_count_kv"), u(1)),
        (key("rope.freq_base"), f(number(&params, "rope_theta")?)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(number(&params, "norm_eps")?),
        ),
        (
            key("attention.layer_norm_epsilon"),
            f(dsa["norm_eps"].as_f64().unwrap_or(1e-6)),
        ),
        (key("expert_count"), u(experts)),
        (
            key("expert_used_count"),
            u(require_usize(moe, &["num_experts_per_tok"])?),
        ),
        (key("expert_gating_func"), u(1)),
        (key("vocab_size"), u(vocab_size)),
        (key("attention.kv_lora_rank"), u(kv_lora)),
        (key("rope.dimension_count"), u(rope)),
        (key("attention.key_length"), u(kv_lora + rope)),
        (key("attention.value_length"), u(kv_lora)),
        (key("attention.key_length_mla"), u(nope + rope)),
        (key("attention.value_length_mla"), u(v_dim)),
        (
            key("expert_feed_forward_length"),
            u(require_usize(moe, &["expert_hidden_dim"])?),
        ),
        (
            key("expert_shared_count"),
            u(require_usize(moe, &["num_shared_experts"])?),
        ),
        (key("leading_dense_block_count"), u(dense_first)),
        (key("expert_weights_scale"), f(number(moe, "routed_scale")?)),
        (key("expert_weights_norm"), GgufValue::Bool(true)),
        (key("rope.scaling.type"), GgufValue::String("yarn".into())),
        (key("rope.scaling.factor"), f(number(yarn, "factor")?)),
        (key("rope.scaling.yarn_beta_fast"), f(number(yarn, "beta")?)),
        (
            key("rope.scaling.yarn_beta_slow"),
            f(number(yarn, "alpha")?),
        ),
        (key("rope.scaling.yarn_log_multiplier"), f(1.0)),
        (
            key("rope.scaling.original_context_length"),
            u(require_usize(yarn, &["original_max_position_embeddings"])?),
        ),
        (
            key("attention.indexer.head_count"),
            u(require_usize(dsa, &["n_heads"])?),
        ),
        (
            key("attention.indexer.key_length"),
            u(require_usize(dsa, &["head_dim"])?),
        ),
        (
            key("attention.indexer.top_k"),
            u(require_usize(dsa, &["topk"])?),
        ),
        (key("attention.indexer.types"), flags(&picks)),
        (key("attention.rope_pattern"), flags(&rotates)),
        (
            key("attention.kv_source_map"),
            GgufValue::Array(sources.iter().map(|s| u(*s)).collect()),
        ),
        (
            key("final_logit_softcapping"),
            f(number(&params, "softmax_tanh_gating")?),
        ),
    ];

    let add = |name: String, from: String| Mapped::new(name, Source::Tensor(from));
    let mut tensors = vec![
        add("token_embd.weight".into(), "tok_embeddings.weight".into()),
        add("output_norm.weight".into(), "norm.weight".into()),
        add("output.weight".into(), "output.weight".into()),
        add("rope_freqs.weight".into(), "lerope.alpha".into()).with(Transform::ExpNeg),
    ];
    for layer in 0..layers {
        let at = |s: &str| format!("layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let mut table = |names: &[(&str, &str)]| {
            tensors.extend(names.iter().map(|(from, to)| add(blk(to), at(from))));
        };
        table(&COMMON);
        if sources[layer] == layer {
            table(&LATENT);
        }
        if picks[layer] {
            table(&INDEXER);
        }
        table(if layer < dense_first { &DENSE } else { &ROUTED });
        let keys = nope + if rotates[layer] { 0 } else { rope };
        let name = at("attention.wkv_b.weight");
        tensors.extend(super::latent_expansion(&name, layer, heads, keys, v_dim));
        if layer >= dense_first {
            for (projection, name) in EXPERTS {
                let each = (0..experts)
                    .map(|e| at(&format!("experts.{e}.{projection}.weight")))
                    .collect();
                tensors.push(Mapped::new(blk(name), Source::Stack(each)));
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
        tokenizer: super::tokenizer::Style::ByteLevel,
        // Every text starts with it, though the tokenizer's files do not say.
        tokenizer_overrides: vec![("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true))],
    }))
}
