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

//! `nemochonk` — NemoChonk: recurrent and attention layers, with routed experts
//! after most, over several residual streams.
//!
//! The weights carry Mistral's own names, and the settings are in
//! `params.json`; there is no `config.json`.
//!
//! - **`hybrid_layer_pattern` has a letter for every sub-layer**: `M` a delta
//!   product, `*` an attention, `-` a dense feed-forward, `E` routed experts. A
//!   block of the file is one of the first two with the feed-forward that
//!   follows it, if one does. The checkpoint numbers its layers by the letter's
//!   place, except that routed experts are in the layer they follow.
//! - **The delta product updates its state three times for a token.** Its keys,
//!   values and rates are stored a head at a time, and the file has them an
//!   update at a time ([`Transform::TileHeads`]). The three convolutions go in
//!   one tensor.
//! - **A sub-layer reads and writes the streams** by weights stored as logits:
//!   what it reads of each stream, what it writes to each, and how much of each
//!   is kept.
//! - **The experts are packed four-bit floats**, kept as they are in a
//!   quantized file.
//!
//! The vision tower and the draft head belong to files of their own.

use anyhow::{Context, Result, anyhow, bail};
use orangu::dequantize::GGML_TYPE_MXFP4;
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;

use super::tokenizer::Style;
use super::{
    Conversion, Mapped, Source, Transform, apply, check_all_read, find_usize, require_usize,
};

/// What a checkpoint of this family is called where its settings are read:
/// `params.json` names no architecture.
pub const NAME: &str = "NemoChonk";

/// Whether `params`, a `params.json`, describes this architecture.
pub fn is(params: &Value) -> bool {
    params["gdp"].is_object() && params["hybrid_layer_pattern"].is_string()
}

const GDP: [(&str, &str); 7] = [
    ("wq.weight", "attn_q.weight"),
    ("wo.weight", "attn_output.weight"),
    ("wo_gate.weight", "attn_gate.weight"),
    ("w_decay.weight", "ssm_alpha.weight"),
    ("decay.A_log", "ssm_a.weight"),
    ("decay.dt_bias", "ssm_dt.bias"),
    ("o_norm.weight", "ssm_norm.weight"),
];

const ATTENTION: [(&str, &str); 11] = [
    ("wq.weight", "attn_q.weight"),
    ("wk.weight", "attn_k.weight"),
    ("wv.weight", "attn_v.weight"),
    ("wo.weight", "attn_output.weight"),
    ("indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("indexer.wk.weight", "indexer.attn_k.weight"),
    ("indexer.weights_proj.weight", "indexer.proj.weight"),
    ("indexer.k_norm.weight", "indexer.k_norm.weight"),
    ("indexer.k_norm.bias", "indexer.k_norm.bias"),
    ("indexer.q_input_norm.weight", "indexer.q_norm.weight"),
    ("indexer.q_input_norm.bias", "indexer.q_norm.bias"),
];

const DENSE: [(&str, &str); 2] = [
    ("ffn.ffn.w1.weight", "ffn_up.weight"),
    ("ffn.ffn.w2.weight", "ffn_down.weight"),
];

const ROUTED: [(&str, &str); 8] = [
    ("gate.weight", "ffn_gate_inp.weight"),
    ("router_biases", "exp_probs_b.bias"),
    ("routed_expert_down_proj.weight", "ffn_latent_down.weight"),
    ("routed_expert_up_proj.weight", "ffn_latent_up.weight"),
    ("routed_expert_norm.weight", "ffn_routed_norm.weight"),
    ("shortcut_moe_pre_norm.weight", "ffn_pre_exp_norm.weight"),
    ("shared_experts.w1.weight", "ffn_up_shexp.weight"),
    ("shared_experts.w2.weight", "ffn_down_shexp.weight"),
];

/// Checkpoint prefixes of the parts other files carry.
const LEFT_OUT: [&str; 5] = [
    "vision_encoder.",
    "vision_language_adapter.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "mtp",
];

/// What is read of a stream whose logit is `x`.
fn sigmoid(x: f32) -> f64 {
    1.0 / (1.0 + (-f64::from(x)).exp())
}

pub fn plan(hf: &str, params: &Value, weights: &SafeTensorsSet) -> Result<Option<Conversion>> {
    if hf != NAME {
        return Ok(None);
    }
    let arch = "nemochonk";
    let need = |from: &Value, k: &str| {
        require_usize(from, &[k]).with_context(|| format!("params.json's {k}"))
    };
    let num = |from: &Value, k: &str| {
        from[k]
            .as_f64()
            .ok_or_else(|| anyhow!("params.json has no {k}"))
    };
    let (dsa, moe, gdp) = (&params["dsa"], &params["moe"], &params["gdp"]);
    let streams = &params["residual"]["wide_residual"];
    let pattern = params["hybrid_layer_pattern"].as_str().unwrap_or("");
    let yes = |v: &Value| v.as_bool() == Some(true);
    let no = |v: &Value| v.is_null() || v.as_bool() == Some(false);
    let steps = need(gdp, "num_householder")?;
    let gdp_heads = need(gdp, "n_qk_heads")?;
    for (holds, what) in [
        (
            need(params, "n_layers")? == pattern.len(),
            "layers of no kind",
        ),
        (params["nope"].as_str() == Some("nope"), "rotation"),
        (
            no(&params["ssmax_scaling"])
                && no(&params["lerope"])
                && no(&dsa["ssmax_scaling"])
                && params["softmax_tanh_gating"].is_null()
                && params["q_lora_rank"].is_null()
                && params["kv_lora_rank"].is_null(),
            "another attention",
        ),
        (
            need(gdp, "n_v_heads")? == gdp_heads,
            "value heads of their own",
        ),
        (
            gdp["output_gate"].as_str() == Some("mamba2")
                && gdp["decay"]["activation"].as_str() == Some("softplus")
                && gdp["decay"]["lower_bound"].is_null(),
            "another delta product",
        ),
        (
            params["ffn_type"].as_str() == Some("squared_relu")
                && params["squared_relu_tanh_clamp_scale"].as_f64() == Some(16.0),
            "another activation than a squared ReLU held to 16",
        ),
        (
            params["residual"]["residual_discount"].is_null() && no(&streams["wide_embedding"]),
            "other residual streams",
        ),
        (
            find_usize(moe, &["num_expert_groups"]).unwrap_or(1) == 1
                && need(moe, "num_shared_experts")? == 1
                && yes(&moe["expert_latent_rms_norm"])
                && yes(&moe["shortcut_moe_pos1"])
                && yes(&moe["use_load_balancing_bias"])
                && moe["renorm_strategy"].as_str() == Some("NORMALIZED_SIGMOID"),
            "other routed experts",
        ),
        (!yes(&params["tied_embeddings"]), "tied embeddings"),
    ] {
        if !holds {
            bail!("NemoChonk with {what} is not converted");
        }
    }

    // Each block's first sub-layer and its feed-forward's, by their numbers in
    // the checkpoint, with the letter of each.
    type SubLayer = (usize, char);
    type Block = (SubLayer, Option<SubLayer>);
    let mut blocks: Vec<Block> = Vec::new();
    for (at, letter) in pattern.chars().enumerate() {
        match (letter, blocks.last_mut()) {
            ('M' | '*', _) => blocks.push(((at, letter), None)),
            ('-', Some((_, ffn @ None))) => *ffn = Some((at, letter)),
            ('E', Some(((mixer, _), ffn @ None))) => *ffn = Some((*mixer, letter)),
            _ => bail!("hybrid_layer_pattern has {letter:?} where no block has place for it"),
        }
    }
    let layers = blocks.len();
    let ffn = |b: &Block| b.1.map(|(_, letter)| letter);

    let heads = need(params, "n_heads")?;
    let head_dim = need(params, "head_dim")?;
    let kv_heads = need(params, "n_kv_heads")?;
    let vocab_size = need(params, "vocab_size")?;
    let experts = need(moe, "num_experts")?;
    let key_width = need(gdp, "qk_head_dim")?;
    let value_width = need(gdp, "v_head_dim")?;
    let count = need(streams, "num_residuals")?;
    let forget = num(&streams["retention"], "max_forget")?;

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let each =
        |of: &dyn Fn(&Block) -> usize| GgufValue::Array(blocks.iter().map(|b| u(of(b))).collect());
    let (dense_ff, expert_ff) = (need(params, "hidden_dim")?, need(moe, "expert_hidden_dim")?);
    let metadata = vec![
        (key("block_count"), u(layers)),
        (
            key("context_length"),
            u(need(params, "max_position_embeddings")?),
        ),
        (key("embedding_length"), u(need(params, "dim")?)),
        (
            key("feed_forward_length"),
            each(&|b| if ffn(b) == Some('-') { dense_ff } else { 0 }),
        ),
        (key("attention.head_count"), u(heads)),
        (
            key("attention.head_count_kv"),
            each(&|b| if b.0.1 == '*' { kv_heads } else { 0 }),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num(params, "norm_eps")?),
        ),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("expert_count"), u(experts)),
        (
            key("expert_used_count"),
            u(need(moe, "num_experts_per_tok")?),
        ),
        (key("expert_shared_count"), u(1)),
        (
            key("expert_feed_forward_length"),
            each(&|b| if ffn(b) == Some('E') { expert_ff } else { 0 }),
        ),
        (key("expert_weights_scale"), f(num(moe, "routed_scale")?)),
        (key("expert_weights_norm"), GgufValue::Bool(true)),
        (key("expert_gating_func"), u(2)),
        (key("moe_latent_size"), u(need(moe, "expert_latent_dim")?)),
        (
            key("attention.indexer.head_count"),
            u(need(dsa, "n_heads")?),
        ),
        (
            key("attention.indexer.key_length"),
            u(need(dsa, "head_dim")?),
        ),
        (key("attention.indexer.top_k"), u(need(dsa, "topk")?)),
        (
            key("attention.layer_norm_epsilon"),
            f(num(dsa, "norm_eps")?),
        ),
        (key("ssm.conv_kernel"), u(need(gdp, "conv_kernel_size")?)),
        (key("ssm.group_count"), u(gdp_heads)),
        (key("ssm.state_size"), u(key_width)),
        (key("ssm.time_step_rank"), u(gdp_heads)),
        (key("ssm.inner_size"), u(gdp_heads * value_width)),
        (
            key("router_bias_space"),
            GgufValue::String(
                moe["router_bias_space"]
                    .as_str()
                    .ok_or_else(|| anyhow!("params.json has no router_bias_space"))?
                    .into(),
            ),
        ),
        (key("hyper_connection.count"), u(count)),
        (key("vocab_size"), u(vocab_size)),
    ];

    let add = |name: String, from: String| Mapped::new(name, Source::Tensor(from));
    let mut tensors = vec![
        add("token_embd.weight".into(), "tok_embeddings.weight".into()),
        add("output_norm.weight".into(), "norm.weight".into()),
        add("output.weight".into(), "output.weight".into()),
    ];
    // The scales of weights stored as 16-bit floats are for hardware that
    // rounds them.
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| n.ends_with(".qscale_weight") || LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    let mut computed = |tensors: &mut Vec<Mapped>,
                        name: String,
                        from: &[String],
                        shape: Vec<usize>,
                        of: &dyn Fn(Vec<Vec<f32>>) -> Vec<f32>|
     -> Result<()> {
        let read = from
            .iter()
            .map(|n| Ok(weights.tensor(n).with_context(|| n.clone())?.0))
            .collect::<Result<Vec<_>>>()?;
        let values = of(read);
        if values.len() != shape.iter().product::<usize>() {
            bail!("{} does not have the values of {shape:?}", from[0]);
        }
        tensors.push(Mapped::new(name, Source::Values { values, shape }));
        skipped.extend_from_slice(from);
        Ok(())
    };
    let logits = |scale: f64| {
        move |read: Vec<Vec<f32>>| -> Vec<f32> {
            read[0]
                .iter()
                .map(|&x| (scale * sigmoid(x)) as f32)
                .collect()
        }
    };
    computed(
        &mut tensors,
        "hc_head_read.weight".into(),
        &["wide_residual_readout.read_logit".into()],
        vec![count],
        &logits(1.0),
    )?;

    for (layer, &((mixer, kind), ffn)) in blocks.iter().enumerate() {
        let blk = |s: &str| format!("blk.{layer}.{s}");
        let mut connect = |tensors: &mut Vec<Mapped>, at: usize, from: &str, to: &str| {
            let of = |s: &str| [format!("layers.{at}.{from}_connection.{s}_logit")];
            let name = |s: &str| blk(&format!("hc_{to}_{s}.weight"));
            computed(
                tensors,
                name("read"),
                &of("reader.read"),
                vec![count],
                &logits(1.0),
            )?;
            // Twice, so that a logit of zero writes the output as it is.
            computed(
                tensors,
                name("write"),
                &of("writer.write"),
                vec![count],
                &logits(2.0),
            )?;
            computed(
                tensors,
                name("mix"),
                &of("writer.discount.retention"),
                vec![count, count],
                &|read| {
                    let mut mix = vec![0.0; count * count];
                    for (i, &x) in read[0].iter().enumerate() {
                        mix[i * (count + 1)] = (1.0 - forget * (1.0 - sigmoid(x))) as f32;
                    }
                    mix
                },
            )
        };
        connect(&mut tensors, mixer, "attention", "attn")?;
        if let Some((at, _)) = ffn {
            connect(&mut tensors, at, "ffn", "ffn")?;
        }

        let at = |s: &str| format!("layers.{mixer}.{s}");
        tensors.push(add(blk("attn_norm.weight"), at("attention_norm.weight")));
        let of = |s: &str| at(&format!("attention.{s}"));
        if kind == '*' {
            tensors.extend(ATTENTION.iter().map(|(from, to)| add(blk(to), of(from))));
        } else {
            for (from, to) in GDP {
                let mapped = add(blk(to), of(from));
                tensors.push(if to == "ssm_a.weight" {
                    mapped.with(Transform::NegExp)
                } else {
                    mapped
                });
            }
            let by_step = |head_dim: usize| Transform::TileHeads {
                skip: 0,
                groups: gdp_heads,
                per_group: steps,
                head_dim,
                columns: false,
            };
            for (from, to, width) in [
                ("wk.weight", "attn_k.weight", key_width),
                ("wv.weight", "attn_v.weight", value_width),
                ("w_beta.weight", "ssm_beta.weight", 1),
            ] {
                tensors.push(add(blk(to), of(from)).with(by_step(width)));
            }
            let kernel = need(gdp, "conv_kernel_size")?;
            let channels = gdp_heads * (key_width + steps * (key_width + value_width));
            computed(
                &mut tensors,
                blk("ssm_conv1d.weight"),
                &["q", "k", "v"].map(|x| of(&format!("{x}_conv1d.weight"))),
                vec![channels, kernel],
                &|mut read| {
                    for (values, width) in read[1..].iter_mut().zip([key_width, value_width]) {
                        let mut shape = vec![values.len() / kernel, kernel];
                        *values = apply(by_step(width), std::mem::take(values), &mut shape);
                    }
                    read.concat()
                },
            )?;
        }

        let Some((ffn, kind)) = ffn else { continue };
        let at = |s: &str| format!("layers.{ffn}.{s}");
        tensors.push(add(blk("ffn_norm.weight"), at("ffn_norm.weight")));
        if kind == '-' {
            tensors.extend(DENSE.iter().map(|(from, to)| add(blk(to), at(from))));
            continue;
        }
        tensors.extend(ROUTED.iter().map(|(from, to)| add(blk(to), at(from))));
        computed(
            &mut tensors,
            blk("hc_moe_read.weight"),
            &[at("shortcut_moe_reader.read_logit")],
            vec![count],
            &logits(1.0),
        )?;
        for (projection, name) in [("w1", "ffn_up_exps"), ("w2", "ffn_down_exps")] {
            let matrices: Vec<(String, String)> = (0..experts)
                .map(|e| at(&format!("experts.{e}.{projection}.weight")))
                .map(|n| (n.clone(), format!("{n}_scale")))
                .collect();
            let packed = weights.has(&matrices[0].1);
            tensors.push(Mapped::new(
                blk(&format!("{name}.weight")),
                if packed {
                    Source::Packed {
                        kept: GGML_TYPE_MXFP4,
                        matrices,
                    }
                } else {
                    Source::Stack(matrices.into_iter().map(|(n, _)| n).collect())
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
            split: "tekken-num3",
            pre: "tekken-num3",
            special: &[
                ("tokenizer.ggml.bos_token_id", "<s>"),
                ("tokenizer.ggml.eos_token_id", "</s>"),
                ("tokenizer.ggml.unknown_token_id", "<unk>"),
                ("tokenizer.ggml.padding_token_id", "<pad>"),
            ],
        },
        // Every text starts with it, which `tekken.json` does not say.
        tokenizer_overrides: vec![("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(true))],
    }))
}
