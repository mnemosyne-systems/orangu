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

//! `glm-dsa` (GLM-5) and `glm5-next` (GLM-5.3): latent attention over the
//! positions an indexer picks, and experts behind a few dense layers.
//!
//! - **Latent attention.** The matrix that expands the latent holds each
//!   head's key and value rows together; the file wants them apart, the keys
//!   transposed ([`super::latent_expansion`]).
//! - **A multi-token-prediction block** after the last, when it is not left
//!   out, counted in `block_count` and in `nextn_predict_layers`.
//! - **GLM-5.3 alternates.** Three of every four layers are linear attention
//!   with a decay stored as its logarithm and written as `-exp(A_log)`; the
//!   others do not rotate, and their indexer pools neighbouring keys. Every
//!   block mixes several residual streams.
//!
//! The vision tower belongs to a projector file and is not converted here.

use anyhow::{Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{
    Conversion, Mapped, Source, Transform, check_all_read, find, find_usize, require_usize,
};

/// Checkpoint prefix of the part another file carries.
const ELSEWHERE: &str = "model.visual.";

/// Both models' vocabulary: special tokens the tokenizer's files do not name
/// as such.
const TOKENIZER: Style<'static> = Style::Family {
    split: "llama-bpe",
    pre: "glm4",
    special: &[
        ("tokenizer.ggml.bos_token_id", "[gMASK]"),
        ("tokenizer.ggml.eot_token_id", "<|user|>"),
        ("tokenizer.ggml.unknown_token_id", "<|endoftext|>"),
        ("tokenizer.ggml.eom_token_id", "<|observation|>"),
    ],
};

/// Suffixes every block has.
const COMMON: [(&str, &str); 2] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    ("post_attention_layernorm.weight", "ffn_norm.weight"),
];

/// A latent-attention block's suffixes beside the latent's expansion.
const LATENT: [(&str, &str); 6] = [
    ("self_attn.q_a_proj.weight", "attn_q_a.weight"),
    ("self_attn.q_a_layernorm.weight", "attn_q_a_norm.weight"),
    ("self_attn.q_b_proj.weight", "attn_q_b.weight"),
    (
        "self_attn.kv_a_proj_with_mqa.weight",
        "attn_kv_a_mqa.weight",
    ),
    ("self_attn.kv_a_layernorm.weight", "attn_kv_a_norm.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
];

/// The indexer of a block that picks positions itself.
const INDEXER: [(&str, &str); 5] = [
    ("self_attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
    ("self_attn.indexer.k_norm.bias", "indexer.k_norm.bias"),
    (
        "self_attn.indexer.weights_proj.weight",
        "indexer.proj.weight",
    ),
    ("self_attn.indexer.wk.weight", "indexer.attn_k.weight"),
    ("self_attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
];

/// What pools the indexer's keys.
const POOLING: [(&str, &str); 2] = [
    (
        "self_attn.indexer.index_kpool_compress_ape",
        "indexer_compressor_ape.weight",
    ),
    (
        "self_attn.indexer.index_kpool_compress_gate",
        "indexer_compressor_gate.weight",
    ),
];

/// A linear-attention block's suffixes beside its decay and convolutions.
const LINEAR: [(&str, &str); 11] = [
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.b_proj.weight", "ssm_beta.weight"),
    ("self_attn.f_a_proj.weight", "ssm_f_a.weight"),
    ("self_attn.f_b_proj.weight", "ssm_f_b.weight"),
    ("self_attn.g_a_proj.weight", "ssm_g_a.weight"),
    ("self_attn.g_b_proj.weight", "ssm_g_b.weight"),
    ("self_attn.o_norm.weight", "ssm_norm.weight"),
    ("self_attn.dt_bias", "ssm_dt.bias"),
];

/// What mixes a block's residual streams.
const STREAMS: [(&str, &str); 6] = [
    ("hc_attn_fn", "hc_attn_fn.weight"),
    ("hc_attn_base", "hc_attn_base.weight"),
    ("hc_attn_scale", "hc_attn_scale.weight"),
    ("hc_ffn_fn", "hc_ffn_fn.weight"),
    ("hc_ffn_base", "hc_ffn_base.weight"),
    ("hc_ffn_scale", "hc_ffn_scale.weight"),
];

/// A dense block's feed-forward.
const DENSE: [(&str, &str); 3] = [
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
];

/// A routed block's feed-forward beside its experts.
const ROUTED: [(&str, &str); 5] = [
    ("mlp.gate.weight", "ffn_gate_inp.weight"),
    ("mlp.gate.e_score_correction_bias", "exp_probs_b.bias"),
    (
        "mlp.shared_experts.gate_proj.weight",
        "ffn_gate_shexp.weight",
    ),
    ("mlp.shared_experts.up_proj.weight", "ffn_up_shexp.weight"),
    (
        "mlp.shared_experts.down_proj.weight",
        "ffn_down_shexp.weight",
    ),
];

/// An expert's projections and the stacks they go into.
const EXPERTS: [(&str, &str); 3] = [
    ("gate_proj", "ffn_gate_exps.weight"),
    ("up_proj", "ffn_up_exps.weight"),
    ("down_proj", "ffn_down_exps.weight"),
];

/// A multi-token-prediction block's suffixes beside its block's.
const MTP: [(&str, &str); 4] = [
    ("eh_proj.weight", "nextn.eh_proj.weight"),
    ("enorm.weight", "nextn.enorm.weight"),
    ("hnorm.weight", "nextn.hnorm.weight"),
    ("shared_head.norm.weight", "nextn.shared_head_norm.weight"),
];

pub fn plan(
    hf: &str,
    config: &Value,
    weights: &SafeTensorsSet,
    mtp: bool,
) -> Result<Option<Conversion>> {
    let (arch, next) = match hf {
        "GlmMoeDsaForCausalLM" => ("glm-dsa", false),
        "Glm5NextForConditionalGeneration" => ("glm5-next", true),
        _ => return Ok(None),
    };
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let flag = |k: &str| config[k].as_bool().unwrap_or(false);
    let trunk = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let rope = need("qk_rope_head_dim")?;
    let nope = need("qk_nope_head_dim")?;
    let v_dim = need("v_head_dim")?;
    let kv_lora = need("kv_lora_rank")?;
    let experts = need("n_routed_experts")?;
    let dense_first = need("first_k_dense_replace")?;
    let vocab_size = need("vocab_size")?;
    let linear = &config["linear_attn_config"];
    let rotation = config
        .get("rope_parameters")
        .filter(|v| v.is_object())
        .unwrap_or(config);
    for (holds, what) in [
        (!flag("attention_bias"), "attention biases"),
        (
            config["scoring_func"].as_str().unwrap_or("sigmoid") == "sigmoid",
            "another expert scoring than sigmoid",
        ),
        (
            find_usize(config, &["n_group"]).unwrap_or(1) == 1,
            "expert groups",
        ),
        (
            config["hidden_act"].as_str() == Some("silu"),
            "another activation than silu",
        ),
        (
            next || rotation["rope_type"].as_str().unwrap_or("default") == "default",
            "scaled rotation",
        ),
        (
            !next || (flag("mla_use_nope") && rope == 0),
            "rotated latent attention",
        ),
        (
            !next || config["mhc"].as_bool().unwrap_or(true),
            "a single residual stream",
        ),
        (
            !next || linear["num_heads"] == config["num_attention_heads"],
            "linear attention of another head count",
        ),
    ] {
        if !holds {
            bail!("{arch} with {what} is not converted");
        }
    }
    let drafts = if mtp {
        find_usize(config, &["num_nextn_predict_layers"]).unwrap_or(0)
    } else {
        0
    };
    let layers = trunk + drafts;
    let names = |k: &str| -> Option<Vec<&str>> {
        config[k]
            .as_array()
            .map(|l| l.iter().filter_map(Value::as_str).collect())
    };
    let kinds = names("layer_types").unwrap_or_default();
    if next && kinds.len() != trunk {
        bail!("layer_types is not one kind for each of {trunk} layers");
    }
    let is_linear = |layer: usize| next && kinds.get(layer) == Some(&"linear_attention");

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let mut metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(need("intermediate_size")?)),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            if next {
                GgufValue::Array((0..layers).map(|l| u((!is_linear(l)).into())).collect())
            } else {
                u(1)
            },
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        // The indexer's own norms, which no setting covers.
        (key("attention.layer_norm_epsilon"), f(1e-6)),
        (key("expert_count"), u(experts)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("expert_group_count"), u(1)),
        (key("expert_group_used_count"), u(1)),
        (key("expert_gating_func"), u(2)),
        (key("vocab_size"), u(vocab_size)),
        (key("attention.q_lora_rank"), u(need("q_lora_rank")?)),
        (key("attention.kv_lora_rank"), u(kv_lora)),
        (key("rope.dimension_count"), u(rope)),
        (key("attention.key_length"), u(kv_lora + rope)),
        (key("attention.value_length"), u(kv_lora)),
        (key("attention.key_length_mla"), u(nope + rope)),
        (key("attention.value_length_mla"), u(v_dim)),
        (
            key("attention.indexer.head_count"),
            u(need("index_n_heads")?),
        ),
        (
            key("attention.indexer.key_length"),
            u(need("index_head_dim")?),
        ),
        (key("attention.indexer.top_k"), u(need("index_topk")?)),
        (
            key("expert_feed_forward_length"),
            u(need("moe_intermediate_size")?),
        ),
        (
            key("expert_shared_feed_forward_length"),
            u(need("moe_intermediate_size")? * need("n_shared_experts")?),
        ),
        (key("expert_shared_count"), u(need("n_shared_experts")?)),
        (key("leading_dense_block_count"), u(dense_first)),
        (
            key("expert_weights_scale"),
            f(num("routed_scaling_factor")?),
        ),
        (
            key("expert_weights_norm"),
            GgufValue::Bool(flag("norm_topk_prob")),
        ),
    ];
    if let Some(types) = names("indexer_types") {
        let full = types.iter().map(|t| GgufValue::Bool(*t == "full"));
        metadata.push((
            key("attention.indexer.types"),
            GgufValue::Array(full.collect()),
        ));
    }
    if drafts > 0 {
        metadata.push((key("nextn_predict_layers"), u(drafts)));
    }
    if next {
        metadata.extend([
            (
                key("ssm.conv_kernel"),
                u(require_usize(linear, &["short_conv_kernel_size"])?),
            ),
            (
                key("kda.head_dim"),
                u(require_usize(linear, &["head_dim"])?),
            ),
            (key("attention.indexer.kpool"), u(need("index_kpool")?)),
            (
                key("attention.indexer.kpool_select_tail"),
                GgufValue::Bool(
                    config["index_kpool_always_select_tail"]
                        .as_bool()
                        .unwrap_or(true),
                ),
            ),
            (
                key("attention.indexer.index_share_mtp"),
                GgufValue::Bool(flag("index_share_for_mtp_iteration")),
            ),
            (key("hyper_connection.count"), u(need("hc_mult")?)),
            (
                key("hyper_connection.sinkhorn_iterations"),
                u(need("hc_sinkhorn_iters")?),
            ),
            (key("hyper_connection.epsilon"), f(num("hc_eps")?)),
        ]);
        if let Some(bound) = linear["gate_lower_bound"].as_f64() {
            metadata.push((key("kda.gate_lower_bound"), f(bound)));
        }
        if let Some(limit) = config["swiglu_limit"].as_f64() {
            for k in ["swiglu_clamp_exp", "swiglu_clamp_shexp"] {
                metadata.push((key(k), GgufValue::Array(vec![f(limit); layers])));
            }
        }
    } else {
        let theta = find(rotation, &["rope_theta"])
            .and_then(Value::as_f64)
            .ok_or_else(|| anyhow!("config.json has no rope_theta"))?;
        metadata.push((key("rope.freq_base"), f(theta)));
    }

    let root = if next {
        "model.language_model"
    } else {
        "model"
    };
    let add = |name: String, from: String| Mapped::new(name, Source::Tensor(from));
    let mut tensors = vec![
        add(
            "token_embd.weight".into(),
            format!("{root}.embed_tokens.weight"),
        ),
        add("output_norm.weight".into(), format!("{root}.norm.weight")),
    ];
    for layer in 0..layers {
        let at = |s: &str| format!("{root}.layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let mut table = |names: &[(&str, &str)]| {
            tensors.extend(names.iter().map(|(from, to)| add(blk(to), at(from))));
        };
        table(&COMMON);
        if is_linear(layer) {
            table(&LINEAR);
        } else {
            table(&LATENT);
            // A block that reuses another's positions has no indexer.
            if weights.has(&at(INDEXER[0].0)) {
                table(&INDEXER);
                if next {
                    table(&POOLING);
                }
            }
        }
        if next && layer < trunk {
            table(&STREAMS);
        }
        if layer >= trunk {
            table(&MTP);
        }
        table(if layer < dense_first { &DENSE } else { &ROUTED });
        if is_linear(layer) {
            tensors.push(
                add(blk("ssm_a"), at("self_attn.A_log"))
                    .with(Transform::First(heads))
                    .with(Transform::NegExp),
            );
            for x in ["q", "k", "v"] {
                let name = blk(&format!("ssm_conv1d_{x}.weight"));
                let from = at(&format!("self_attn.{x}_conv1d.weight"));
                tensors.push(add(name, from).with(Transform::Conv4d));
            }
        } else {
            let name = at("self_attn.kv_b_proj.weight");
            tensors.extend(super::latent_expansion(&name, layer, heads, nope, v_dim));
        }
        if layer >= dense_first {
            for (projection, name) in EXPERTS {
                let each = (0..experts)
                    .map(|e| at(&format!("mlp.experts.{e}.{projection}.weight")))
                    .collect();
                tensors.push(Mapped::new(blk(name), Source::Stack(each)));
            }
        }
    }
    let left_out = |name: &&str| {
        name.starts_with(ELSEWHERE)
            || !mtp
                && name
                    .strip_prefix(&format!("{root}.layers."))
                    .and_then(|n| n.split('.').next()?.parse::<usize>().ok())
                    .is_some_and(|layer| layer >= trunk)
    };
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(left_out)
        .map(str::to_string)
        .collect();
    if flag("tie_word_embeddings") {
        skipped.push("lm_head.weight".into());
    } else {
        tensors.push(add("output.weight".into(), "lm_head.weight".into()));
    }
    check_all_read(weights, &tensors, &skipped, arch)?;

    Ok(Some(Conversion {
        architecture: arch,
        metadata,
        tensors,
        layers,
        vocab_size,
        tokenizer: TOKENIZER,
        tokenizer_overrides: Vec::new(),
    }))
}
