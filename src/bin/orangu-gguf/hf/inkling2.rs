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

//! `inkling2` and `inkling2_loop` — Inkling 2: a mixture of experts that knows
//! a position by its distance, and whose layers choose what they read among
//! the outputs of the blocks before them.
//!
//! - **A query for each input** of a layer (`attn_res`): one for its
//!   attention, or three, for its queries, keys and values, in a layer that
//!   sees everything. The first layer has none for its attention, so the
//!   checkpoint counts them from the second.
//! - **Convolutions of two kinds.** A layer that sees everything adds taps of
//!   its own making to the keys' and values', and its fixed ones are stored
//!   from the latest token back, a row for each.
//! - **Gate and up projections take turns** in one tensor, and stay in one
//!   here, the gate first ([`Transform::Unlace`]).
//! - **Packed experts.** `NVFP4` with a scale for each expert, moved as they
//!   are ([`Source::PackedStack`]), or `MXFP8`, whose values are read.
//! - **A loop** over the middle layers, whose messages from the pass before
//!   have queries and gates of their own.
//!
//! The vision part belongs to a file of its own, and the draft head is left
//! out.

use anyhow::{Result, anyhow, bail};
use orangu::dequantize::{GGML_TYPE_MXFP8, GGML_TYPE_NVFP4};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{Conversion, Mapped, Source, Transform, check_all_read, find_usize, require_usize};

/// Suffixes in the checkpoint, the file's, and what is done on the way.
type Table = &'static [(&'static str, &'static str, &'static [Transform])];

const COMMON: Table = &[
    ("mlp_norm.weight", "ffn_norm.weight", &[]),
    ("attn.wq_du.weight", "attn_q.weight", &[]),
    ("attn.wk_dv.weight", "attn_k.weight", &[]),
    ("attn.wv_dv.weight", "attn_v.weight", &[]),
    ("attn.wr_du.weight", "attn_rel.weight", &[]),
    ("attn.wo_ud.weight", "attn_output.weight", &[]),
    ("attn.gate_attn.weight", "attn_gate.weight", &[]),
    ("attn.attn_sink_proj.weight", "attn_sink_proj.weight", &[]),
    ("attn.q_l2_clip.scale", "attn_q_clip.weight", &[]),
    ("attn.rel_l2_clip.scale", "attn_rel_clip.weight", &[]),
    (
        "attn.rel_logits_proj.proj",
        "attn_rel_bias.weight",
        &[Transform::Transpose],
    ),
    (
        "attn_sconv.weight",
        "attn_post_conv.weight",
        &[Transform::Squeeze],
    ),
    (
        "mlp_sconv.weight",
        "ffn_post_conv.weight",
        &[Transform::Squeeze],
    ),
    ("mlp.gate.weight", "ffn_gate_inp.weight", &[]),
    ("mlp.gate.bias", "exp_probs_b.bias", &[]),
];

/// A layer that sees a window.
const SLIDING: Table = &[
    ("attn_norm.weight", "attn_norm.weight", &[]),
    (
        "attn.k_sconv.weight",
        "attn_k_conv.weight",
        &[Transform::Squeeze],
    ),
    (
        "attn.v_sconv.weight",
        "attn_v_conv.weight",
        &[Transform::Squeeze],
    ),
];

/// A layer that sees everything.
const FULL: Table = &[
    ("q_input_norm.weight", "attn_q_inp_norm.weight", &[]),
    ("k_input_norm.weight", "attn_k_inp_norm.weight", &[]),
    ("v_input_norm.weight", "attn_v_inp_norm.weight", &[]),
    (
        "attn.k_sconv.static_w",
        "attn_k_conv.weight",
        &[Transform::Transpose, Transform::Flip],
    ),
    (
        "attn.v_sconv.static_w",
        "attn_v_conv.weight",
        &[Transform::Transpose, Transform::Flip],
    ),
    ("attn.k_sconv.weight_proj", "attn_k_conv_proj.weight", &[]),
    ("attn.v_sconv.weight_proj", "attn_v_conv_proj.weight", &[]),
];

/// The gates on a looped layer's messages, and the file's names for them.
const GATES: [(&str, &str); 4] = [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")];

/// The messages' queries: the attention's and the feed-forward's of every
/// looped layer, then the keys' and the values'.
const QUERIES: &str = "model.llm.middle_cycle_cross_pass_queries";
const KV_QUERIES: &str = "model.llm.middle_cycle_cross_pass_kv_queries";

/// Checkpoint prefixes of the parts this file does not carry.
const LEFT_OUT: [&str; 3] = ["model.mtp.", "model.visual.", "model.audio."];

/// The looped layers: the first, the one after the last, and how many times
/// they run.
struct Loop {
    start: usize,
    end: usize,
    passes: usize,
    rank: usize,
}

fn looped(config: &Value, layers: usize) -> Result<Option<Loop>> {
    let settings = &config["loop_config"];
    if settings.is_null() {
        return Ok(None);
    }
    if settings["is_varloop"].as_bool() == Some(true) {
        bail!("Inkling 2 with a varying number of passes is not converted");
    }
    let need = |k: &str| require_usize(settings, &[k]);
    let found = Loop {
        start: need("core_start")?,
        end: need("core_end")?,
        passes: need("num_passes")?,
        rank: need("gate_rank")?,
    };
    if found.start >= found.end || found.end > layers || found.passes < 2 {
        bail!("the loop of config.json is not over layers of the model");
    }
    Ok(Some(found))
}

/// One fused projection of a layer's experts, and the scale of each expert
/// where the checkpoint has them.
fn experts(weights: &SafeTensorsSet, from: &str, to: &str, laced: bool) -> Vec<Mapped> {
    let name = format!("{from}_weight");
    let scales = format!("{name}_scale");
    let weight = format!("{to}.weight");
    if !weights.has(&scales) {
        let mapped = Mapped::new(weight, Source::Tensor(name));
        return vec![if laced {
            mapped.with(Transform::Unlace)
        } else {
            mapped
        }];
    }
    let each = format!("{name}_amax");
    let nvfp4 = weights.has(&each);
    let mut out = vec![Mapped::new(
        weight,
        Source::PackedStack {
            kept: if nvfp4 {
                GGML_TYPE_NVFP4
            } else {
                GGML_TYPE_MXFP8
            },
            name: name.clone(),
            scales,
            laced,
        },
    )];
    if nvfp4 {
        out.push(Mapped::new(
            format!("{to}.scale"),
            Source::Quotient(each, format!("{name}_outer_scale_denominator")),
        ));
    }
    out
}

pub fn plan(hf: &str, config: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    let arch = match hf {
        "Inkling2ForConditionalGeneration" => "inkling2",
        "Inkling2LoopForConditionalGeneration" => "inkling2_loop",
        _ => return Ok(None),
    };
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let flag = |k: &str| config[k].as_bool();
    let layers = need("num_hidden_layers")?;
    let heads = need("num_attention_heads")?;
    let kv_heads = need("num_key_value_heads")?;
    let head_dim = need("head_dim")?;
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
        (
            flag("q_bias") != Some(true) && flag("o_bias") != Some(true),
            "biases in its attention",
        ),
        (
            flag("use_value_norm_no_gamma") != Some(false),
            "values without a norm",
        ),
        (
            flag("attn_res_normalize_values") != Some(false),
            "block outputs without a norm",
        ),
        (
            flag("use_gate_bias") != Some(false),
            "a router without a bias",
        ),
        (
            find_usize(config, &["n_shared_experts"]).unwrap_or(0) == 0,
            "shared experts",
        ),
    ] {
        if !holds {
            bail!("Inkling 2 with {what} is not converted");
        }
    }
    let core = looped(config, layers)?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let each = |v: usize| GgufValue::Array(vec![u(v); layers]);
    let width = need("intermediate_size")?;
    let mut metadata = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("model_max_length")?)),
        (key("embedding_length"), u(need("hidden_size")?)),
        (key("feed_forward_length"), u(width)),
        (key("attention.head_count"), each(heads)),
        (key("attention.head_count_kv"), each(kv_heads)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(need("n_routed_experts")?)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
    ];
    if let Some(core) = &core {
        metadata.extend([
            (key("loop.count"), u(core.passes)),
            (key("loop.start"), u(core.start)),
            (key("loop.end"), u(core.end)),
            (key("loop.gate_rank"), u(core.rank)),
            (key("loop.varying"), GgufValue::Bool(false)),
        ]);
    }
    metadata.extend([
        (key("vocab_size"), u(vocab_size)),
        (key("vocab_size_unpadded"), u(need("unpadded_vocab_size")?)),
        (key("expert_feed_forward_length"), u(width)),
        (key("attention.key_length_swa"), u(head_dim)),
        (key("attention.value_length_swa"), u(head_dim)),
        (key("rope.dimension_count"), u(0)),
        (
            key("attention.sliding_window"),
            u(need("sliding_window_size")?),
        ),
        (
            key("attention.sliding_window_pattern"),
            GgufValue::Array(sliding.iter().map(|&b| GgufValue::Bool(b)).collect()),
        ),
        (key("shortconv.l_cache"), u(need("sconv_kernel_size")?)),
        (key("expert_weights_scale"), f(num("route_scale")?)),
        (key("activation.situ_beta"), f(num("mlp_gate_softcap")?)),
        (
            key("activation.situ_linear_beta"),
            f(num("mlp_up_softcap")?),
        ),
        (
            key("attn_res.block_size"),
            u(need("n_layers_per_attn_res_block")?),
        ),
    ]);
    if let Some(cap) = config["final_logit_softcapping"].as_f64() {
        metadata.push((key("final_logit_softcapping"), f(cap)));
    }
    metadata.extend([
        (key("attention.relative_length"), u(need("d_rel")?)),
        (key("attention.relative_extent"), u(need("rel_extent")?)),
        (key("attention.qk_clip"), f(num("qk_l2_clip_threshold")?)),
        (
            key("attention.relative_clip"),
            f(num("rel_l2_clip_threshold")?),
        ),
        (
            key("attention.log_scale_floor"),
            u(need("log_scaling_n_floor")?),
        ),
        (
            key("attention.log_scale_alpha"),
            f(num("log_scaling_alpha")?),
        ),
    ]);

    let mut tensors: Vec<Mapped> = [
        ("token_embd.weight", "embed.weight"),
        ("token_embd_norm.weight", "embed_norm.weight"),
        ("output_norm.weight", "norm.weight"),
        ("output_res_query.weight", "attn_res.output_query"),
        ("output.weight", "unembed.weight"),
    ]
    .into_iter()
    .map(|(to, from)| Mapped::new(to, Source::Tensor(format!("model.llm.{from}"))))
    .collect();
    for (layer, &sliding) in sliding.iter().enumerate() {
        let at = |s: &str| format!("model.llm.layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        for (from, to, transforms) in COMMON.iter().chain(if sliding { SLIDING } else { FULL }) {
            tensors.push(
                transforms
                    .iter()
                    .fold(Mapped::new(blk(to), Source::Tensor(at(from))), |m, t| {
                        m.with(*t)
                    }),
            );
        }
        if layer > 0 {
            tensors.push(Mapped::new(
                blk("attn_res_query.weight"),
                Source::Tensor(format!("model.llm.attn_res.attn_queries.{}", layer - 1)),
            ));
        }
        tensors.push(Mapped::new(
            blk("ffn_res_query.weight"),
            Source::Tensor(format!("model.llm.attn_res.mlp_queries.{layer}")),
        ));
        for (from, to, laced) in [
            ("mlp.experts.w13", "ffn_gate_up_exps", true),
            ("mlp.experts.w2", "ffn_down_exps", false),
        ] {
            tensors.extend(experts(weights, &at(from), &blk(to), laced));
        }
        let Some(core) = core.as_ref().filter(|c| (c.start..c.end).contains(&layer)) else {
            continue;
        };
        for (from, to) in GATES {
            for part in ["down", "gain", "forget"] {
                tensors.push(Mapped::new(
                    blk(&format!("loop_{to}_ctrl_{part}.weight")),
                    Source::Tensor(at(&format!("controllers.{from}.{part}_weight"))),
                ));
            }
        }
        let first = 2 * (layer - core.start);
        tensors.push(Mapped::new(
            blk("loop_msg_query.weight"),
            Source::Picked(vec![
                (QUERIES.into(), first),
                (KV_QUERIES.into(), first),
                (KV_QUERIES.into(), first + 1),
                (QUERIES.into(), first + 1),
            ]),
        ));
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
            pre: "inkling2",
            special: &[],
        },
        tokenizer_overrides: Vec::new(),
    }))
}
