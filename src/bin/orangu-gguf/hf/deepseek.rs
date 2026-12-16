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
//! `deepseek4` and `deepseek41` — DeepSeek V4 and V4.1: hyper-connected
//! residual streams, attention over a window and over compressed keys an
//! indexer picks from, and a mixture of experts.
//!
//! What the table has to know:
//!
//! - **The checkpoint's own names.** `wq_a`, `wkv`, `w1` to `w3`: the gate,
//!   down and up projections, in that order.
//! - **Eight-bit and four-bit weights.** The dense matrices are `F8_E4M3`
//!   with a scale per square block; the routed experts are packed four-bit
//!   floats with a scale per 32 columns, which a quantized file can hold as
//!   they are ([`Source::Packed`]).
//! - **V4's first layers route by token.** Theirs is an integer table from a
//!   token to its experts, and their router has no bias.
//! - **V4.1's Engram tables** are written as one, layer after layer, with
//!   what its hash is made of ([`super::engram`]).
//!
//! The draft head (`mtp.*`) and the vision tower are models of their own and
//! are left out.

use anyhow::{Context, Result, anyhow, bail};
use orangu::gguf::GgufValue;
use orangu::safetensors::SafeTensorsSet;
use serde_json::Value;
use std::path::Path;

use super::{Conversion, Mapped, Source, check_all_read, engram, find_usize, require_usize};

/// Every layer's checkpoint suffixes and their GGUF names.
const LAYER: [(&str, &str); 20] = [
    ("attn_norm.weight", "attn_norm.weight"),
    ("attn.attn_sink", "attn_sinks.weight"),
    ("attn.wq_a.weight", "attn_q_a.weight"),
    ("attn.q_norm.weight", "attn_q_a_norm.weight"),
    ("attn.wq_b.weight", "attn_q_b.weight"),
    ("attn.wkv.weight", "attn_kv.weight"),
    ("attn.kv_norm.weight", "attn_kv_a_norm.weight"),
    ("attn.wo_a.weight", "attn_output_a.weight"),
    ("attn.wo_b.weight", "attn_output_b.weight"),
    ("ffn_norm.weight", "ffn_norm.weight"),
    ("ffn.gate.weight", "ffn_gate_inp.weight"),
    ("ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight"),
    ("ffn.shared_experts.w2.weight", "ffn_down_shexp.weight"),
    ("ffn.shared_experts.w3.weight", "ffn_up_shexp.weight"),
    ("hc_attn_fn", "hc_attn_fn.weight"),
    ("hc_attn_base", "hc_attn_base.weight"),
    ("hc_attn_scale", "hc_attn_scale.weight"),
    ("hc_ffn_fn", "hc_ffn_fn.weight"),
    ("hc_ffn_base", "hc_ffn_base.weight"),
    ("hc_ffn_scale", "hc_ffn_scale.weight"),
];

/// The ones only some layers have: a compressor where keys are compressed,
/// an indexer where they are scored, a bias where the router is scored.
const SOME_LAYERS: [(&str, &str); 14] = [
    ("attn.compressor.wkv.weight", "attn_compressor_kv.weight"),
    (
        "attn.compressor.wgate.weight",
        "attn_compressor_gate.weight",
    ),
    ("attn.compressor.ape", "attn_compressor_ape.weight"),
    ("attn.compressor.norm.weight", "attn_compressor_norm.weight"),
    ("attn.indexer.weights_proj.weight", "indexer.proj.weight"),
    ("attn.indexer.wq_b.weight", "indexer.attn_q_b.weight"),
    ("attn.indexer.wk.weight", "indexer.attn_k.weight"),
    ("attn.indexer.k_norm.weight", "indexer.k_norm.weight"),
    (
        "attn.indexer.compressor.wkv.weight",
        "indexer_compressor_kv.weight",
    ),
    (
        "attn.indexer.compressor.wgate.weight",
        "indexer_compressor_gate.weight",
    ),
    (
        "attn.indexer.compressor.ape",
        "indexer_compressor_ape.weight",
    ),
    (
        "attn.indexer.compressor.norm.weight",
        "indexer_compressor_norm.weight",
    ),
    ("ffn.gate.bias_vl", "exp_probs_b_vl.bias"),
    ("engram.wkv.weight", "engram_kv.weight"),
];

/// A layer's routed experts: gate, down, up.
const EXPERTS: [(&str, &str); 3] = [
    ("w1", "ffn_gate_exps.weight"),
    ("w2", "ffn_down_exps.weight"),
    ("w3", "ffn_up_exps.weight"),
];

/// The tensors outside the layers.
const ROOT: [(&str, &str); 3] = [
    ("embed.weight", "token_embd.weight"),
    ("norm.weight", "output_norm.weight"),
    ("head.weight", "output.weight"),
];

/// V4's last collapse of the residual streams, which V4.1 does without.
const ROOT_V4: [(&str, &str); 3] = [
    ("hc_head_fn", "output_hc_fn.weight"),
    ("hc_head_base", "output_hc_base.weight"),
    ("hc_head_scale", "output_hc_scale.weight"),
];

/// Parts of the checkpoint that are models of their own.
const LEFT_OUT: [&str; 4] = ["mtp.", "vision.", "aligner.", "image_"];

/// Refuses a weight whose scales are not one per block of the size the
/// configuration states, since a block's size is read from how many there
/// are.
fn check_blocks(config: &Value, weights: &SafeTensorsSet, tensors: &[Mapped]) -> Result<()> {
    let quantization = &config["quantization_config"];
    let format = quantization["scale_fmt"].as_str().unwrap_or("ue8m0");
    if format != "ue8m0" {
        bail!("weights scaled by {format:?} are not converted");
    }
    let side = |i: usize| quantization["weight_block_size"][i].as_u64().unwrap_or(128) as usize;
    let block = [side(0).max(1), side(1).max(1)];
    for name in tensors.iter().flat_map(|t| t.source.names()) {
        let Some(scale) = name.strip_suffix(".weight").map(|n| format!("{n}.scale")) else {
            continue;
        };
        let (Some((shape, dtype)), Some((scales, _))) = (weights.info(name), weights.info(&scale))
        else {
            continue;
        };
        if !dtype.starts_with("F8_") {
            continue;
        }
        // A table has a scale per 32 values of each of its rows.
        let block = if name.ends_with(".engram.embed.weight") {
            [1, 32]
        } else {
            block
        };
        let expected: Vec<usize> = shape
            .iter()
            .zip(block)
            .map(|(&d, b)| d.div_ceil(b))
            .collect();
        if scales != expected {
            bail!("{scale} is {scales:?}, not the {expected:?} of {block:?} blocks");
        }
    }
    Ok(())
}

pub fn plan(
    hf: &str,
    config: &Value,
    weights: &SafeTensorsSet,
    dir: &Path,
) -> Result<Option<Conversion>> {
    let arch = match hf {
        "DeepseekV4ForCausalLM" => "deepseek4",
        "DeepseekV41ForCausalLM" => "deepseek41",
        _ => return Ok(None),
    };
    let v41 = arch == "deepseek41";
    let need = |k: &str| require_usize(config, &[k]);
    let num = |k: &str| {
        config[k]
            .as_f64()
            .ok_or_else(|| anyhow!("config.json has no {k}"))
    };
    let list = |k: &str| -> Result<Vec<usize>> {
        config[k]
            .as_array()
            .ok_or_else(|| anyhow!("config.json has no {k}"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|v| v as usize)
                    .ok_or_else(|| anyhow!("{k} is not a list of numbers"))
            })
            .collect()
    };
    if config["tie_word_embeddings"].as_bool().unwrap_or(false) {
        bail!("{hf} with tied embeddings is not converted");
    }
    if config["gate_temp"].as_f64().is_some_and(|t| t != 1.0) {
        bail!("{hf} with a router temperature is not converted");
    }

    let layers = need("num_hidden_layers")?;
    let hidden = need("hidden_size")?;
    let head_dim = need("head_dim")?;
    let experts = need("n_routed_experts")?;
    let vocab_size = need("vocab_size")?;
    let streams = need("hc_mult")?;
    let hashed = find_usize(config, &["num_hash_layers"]).unwrap_or(0);

    let key = |k: &str| format!("{arch}.{k}");
    let u = |v: usize| GgufValue::U32(v as u32);
    let f = |v: f64| GgufValue::F32(v as f32);
    let i = |v: usize| GgufValue::I32(v as i32);
    let us = |v: &[usize]| GgufValue::Array(v.iter().map(|&v| u(v)).collect());
    let mut metadata: Vec<(String, GgufValue)> = vec![
        (key("block_count"), u(layers)),
        (key("context_length"), u(need("max_position_embeddings")?)),
        (key("embedding_length"), u(hidden)),
        (key("attention.head_count"), u(need("num_attention_heads")?)),
        (
            key("attention.head_count_kv"),
            u(need("num_key_value_heads")?),
        ),
    ];
    let scaling = &config["rope_scaling"];
    match scaling["rope_type"].as_str().or(scaling["type"].as_str()) {
        None | Some("default") => {}
        Some("yarn") => {
            let field = |k: &str| {
                scaling[k]
                    .as_f64()
                    .ok_or_else(|| anyhow!("config.json's rope_scaling has no {k}"))
            };
            metadata.extend([
                (key("rope.scaling.type"), GgufValue::String("yarn".into())),
                (key("rope.scaling.factor"), f(field("factor")?)),
                (
                    key("rope.scaling.original_context_length"),
                    u(field("original_max_position_embeddings")? as usize),
                ),
                (key("rope.scaling.yarn_beta_fast"), f(field("beta_fast")?)),
                (key("rope.scaling.yarn_beta_slow"), f(field("beta_slow")?)),
            ]);
        }
        Some(other) => bail!("{hf} with {other:?} rotary scaling is not converted"),
    }
    let gating = match config["scoring_func"].as_str() {
        Some("softmax") => 1,
        Some("sigmoid") => 2,
        Some("sqrtsoftplus") => 4,
        other => bail!("expert scoring {other:?} is not converted"),
    };
    let limit = GgufValue::Array(vec![f(num("swiglu_limit")?); layers]);
    metadata.extend([
        (key("rope.freq_base"), f(num("rope_theta")?)),
        (
            key("attention.layer_norm_rms_epsilon"),
            f(num("rms_norm_eps")?),
        ),
        (key("expert_count"), u(experts)),
        (key("expert_used_count"), u(need("num_experts_per_tok")?)),
        (key("expert_gating_func"), u(gating)),
        (key("attention.key_length"), u(head_dim)),
        (key("attention.value_length"), u(head_dim)),
        (key("rope.dimension_count"), u(need("qk_rope_head_dim")?)),
        (key("attention.q_lora_rank"), u(need("q_lora_rank")?)),
        (key("attention.sliding_window"), u(need("sliding_window")?)),
        (
            key("expert_feed_forward_length"),
            u(need("moe_intermediate_size")?),
        ),
        (key("expert_shared_count"), u(need("n_shared_experts")?)),
        (
            key("expert_weights_scale"),
            f(num("routed_scaling_factor")?),
        ),
        (
            key("expert_weights_norm"),
            GgufValue::Bool(config["norm_topk_prob"].as_bool().unwrap_or(false)),
        ),
        (key("swiglu_clamp_exp"), limit.clone()),
        (key("swiglu_clamp_shexp"), limit),
        (
            key("attention.indexer.head_count"),
            u(need("index_n_heads")?),
        ),
        (
            key("attention.indexer.key_length"),
            u(need("index_head_dim")?),
        ),
        (key("attention.indexer.top_k"), u(need("index_topk")?)),
        (key("attention.output_group_count"), u(need("o_groups")?)),
        (key("attention.output_lora_rank"), u(need("o_lora_rank")?)),
        (
            key("attention.compress_ratios"),
            GgufValue::Array(list("compress_ratios")?.into_iter().map(i).collect()),
        ),
        (
            key("attention.compress_rope_freq_base"),
            f(num("compress_rope_theta")?),
        ),
        (key("hyper_connection.count"), u(streams)),
        (
            key("hyper_connection.sinkhorn_iterations"),
            u(need("hc_sinkhorn_iters")?),
        ),
        (key("hyper_connection.epsilon"), f(num("hc_eps")?)),
        (key("embedding_length_out"), u(hidden * streams)),
        (key("hash_layer_count"), u(hashed)),
    ]);
    let engram_layers = if v41 {
        metadata.extend([
            (
                key("attention.kv_source_layers"),
                us(&list("kv_source_layer_ids")?),
            ),
            (
                key("attention.indexer.source_layers"),
                us(&list("index_source_layer_ids")?),
            ),
        ]);
        // Absent, or negative for none.
        if let Some(source) = find_usize(config, &["candidate_source_layer_id"]) {
            metadata.extend([
                (key("attention.indexer.candidate_source_layer"), i(source)),
                (
                    key("attention.indexer.candidate_top_k_blocks"),
                    u(need("candidate_topk_blocks")?),
                ),
                (
                    key("attention.indexer.candidate_block_size"),
                    u(need("candidate_block_size")?),
                ),
            ]);
        }
        let ids = match config["engram_layer_ids"].is_array() {
            true => list("engram_layer_ids")?,
            false => Vec::new(),
        };
        if !ids.is_empty() {
            metadata.extend(
                engram_metadata(config, &ids, vocab_size, dir)?
                    .into_iter()
                    .map(|(k, v)| (key(k), v)),
            );
        }
        ids
    } else {
        Vec::new()
    };

    let mut tensors = Vec::new();
    let mut add = |from: String, to: String| {
        tensors.push(Mapped::new(to, Source::Tensor(from)));
    };
    let root = ROOT.iter().chain(if v41 { &[][..] } else { &ROOT_V4[..] });
    for (from, to) in root {
        add((*from).into(), (*to).into());
    }
    for layer in 0..layers {
        let at = |s: &str| format!("layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        for (from, to) in LAYER {
            add(at(from), blk(to));
        }
        for (from, to) in SOME_LAYERS {
            if weights.has(&at(from)) {
                add(at(from), blk(to));
            }
        }
        if layer >= hashed {
            add(at("ffn.gate.bias"), blk("exp_probs_b.bias"));
        }
    }
    let mut skipped: Vec<String> = weights
        .names()
        .into_iter()
        .filter(|n| LEFT_OUT.iter().any(|p| n.starts_with(p)))
        .map(str::to_string)
        .collect();
    for layer in 0..layers {
        let at = |s: &str| format!("layers.{layer}.{s}");
        let blk = |s: &str| format!("blk.{layer}.{s}");
        if layer < hashed {
            tensors.push(Mapped::new(
                blk("ffn_gate_tid2eid.weight"),
                Source::Integers(at("ffn.gate.tid2eid")),
            ));
            // A layer that routes by token never scores its router.
            skipped.push(at("ffn.gate.bias"));
        }
        if engram_layers.contains(&layer) {
            tensors.push(Mapped::new(
                blk("engram_gate.weight"),
                Source::Product(at("engram.q_weight"), at("engram.k_weight")),
            ));
        }
        for (projection, name) in EXPERTS {
            let expert = |e: usize, part: &str| at(&format!("ffn.experts.{e}.{projection}.{part}"));
            let source = match weights.info(&expert(0, "weight")) {
                Some((_, "I8" | "U8")) => Source::Packed {
                    kept: orangu::dequantize::GGML_TYPE_MXFP4,
                    matrices: (0..experts)
                        .map(|e| (expert(e, "weight"), expert(e, "scale")))
                        .collect(),
                },
                _ => Source::Stack((0..experts).map(|e| expert(e, "weight")).collect()),
            };
            tensors.push(Mapped::new(blk(name), source));
        }
    }
    if !engram_layers.is_empty() {
        tensors.push(Mapped::new(
            "per_layer_token_embd.weight",
            Source::Rows(
                engram_layers
                    .iter()
                    .map(|l| format!("layers.{l}.engram.embed.weight"))
                    .collect(),
            ),
        ));
    }
    check_all_read(weights, &tensors, &skipped, arch)?;
    check_blocks(config, weights, &tensors)?;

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

/// What the Engram lookup hashes with, for the tables of `layers`.
fn engram_metadata(
    config: &Value,
    layers: &[usize],
    vocab_size: usize,
    dir: &Path,
) -> Result<Vec<(&'static str, GgufValue)>> {
    let need = |k: &str| require_usize(config, &[k]);
    let ngram = need("engram_max_ngram_size")?;
    let heads = need("engram_n_heads")?;
    let vocab = need("engram_vocab_size")?;
    let sizes = engram::primes(layers.len(), ngram, heads, vocab as u64);
    for (i, (layer, sizes)) in layers.iter().zip(&sizes).enumerate() {
        let rows: u64 = sizes.iter().sum();
        if config["engram_num_embeddings"][i].as_u64() != Some(rows) {
            bail!("layer {layer}'s Engram heads add up to {rows} rows, not the table's");
        }
    }
    let path = dir.join("tokenizer.json");
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let tokenizer: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let (map, entries) = engram::token_map(&tokenizer)?;
    if entries != need("engram_compressed_vocab_size")? || map.len() != vocab_size {
        bail!(
            "the tokenizer's {} tokens compress to {entries}, not to what config.json says",
            map.len()
        );
    }
    let mut multipliers = Vec::with_capacity(layers.len() * ngram);
    for &layer in layers {
        multipliers.extend(engram::multipliers(layer, ngram, entries)?);
    }
    // Every head's first row in the one table of all the layers.
    let sizes: Vec<u64> = sizes.into_iter().flatten().collect();
    let offsets: Vec<u64> = sizes
        .iter()
        .scan(0, |at, size| {
            let first = *at;
            *at += size;
            Some(first)
        })
        .collect();
    let u = |v: usize| GgufValue::U32(v as u32);
    let wide = |v: Vec<u64>| GgufValue::Array(v.into_iter().map(GgufValue::U64).collect());
    Ok(vec![
        (
            "ple.layers",
            GgufValue::Array(layers.iter().map(|&l| u(l)).collect()),
        ),
        ("ple.ngram_size", u(ngram)),
        ("ple.heads_per_ngram", u(heads)),
        (
            "embedding_length_per_layer_input",
            u(need("engram_head_dim")?),
        ),
        ("ple.layer_multipliers", wide(multipliers)),
        ("ple.head_offsets", wide(offsets)),
        ("ple.head_vocab_sizes", wide(sizes)),
        ("engram.vocab_size", u(vocab)),
        ("engram.pad_token_id", u(need("engram_pad_token_id")?)),
        ("engram.compressed_vocab_size", u(entries)),
        (
            "engram.token_map",
            GgufValue::Array(
                map.into_iter()
                    .map(|id| GgufValue::I32(id as i32))
                    .collect(),
            ),
        ),
    ])
}
