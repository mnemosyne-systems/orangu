// Copyright (C) 2027 The orangu community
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
//! Converted checkpoints against a reference implementation: a tiny
//! checkpoint with an architecture's own tensor names, types and scales is
//! written, converted and read by the engine, and what it answers is compared
//! with what the model's reference code answered for the same weights.
//!
//! `testdata/<architecture>.json` holds the checkpoint's configuration, its
//! tokenizer files, its tensors as `[name, type, shape, amplitude, offset]`,
//! a prompt, the reference's best token at every position and its logits at
//! the last. A model that answers with a vector has that instead, with
//! `"embedding": true`. The weights are not stored: [`fill`] computes them from
//! a tensor's name, as the reference run did.

use super::*;
use orangu::dequantize::{GGML_TYPE_MXFP4, GGML_TYPE_NVFP4};
use orangu::engine::backend::{Backend, CpuBackend};
use orangu::engine::loader::LoadedModel;
use std::sync::Arc;

/// The numbers tensor `name` is filled from: a generator seeded by the name.
fn words(name: &str) -> impl Iterator<Item = u64> {
    let seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    (1u64..).map(move |i| {
        let z = seed.wrapping_add(i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    })
}

/// The bytes of tensor `name`: floats within `amplitude` of `offset`, codes
/// of any value, scales of `amplitude` or one more, or rows of consecutive
/// integers below `amplitude`.
fn fill(name: &str, dtype: &str, shape: &[usize], amplitude: f64, offset: f64) -> Vec<u8> {
    let count = shape.iter().product();
    let words = words(name).take(count);
    let float =
        |w: u64| ((w >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * amplitude as f32 + offset as f32;
    match dtype {
        "F32" => words.flat_map(|w| float(w).to_le_bytes()).collect(),
        "BF16" => words
            .flat_map(|w| half::bf16::from_f32(float(w)).to_le_bytes())
            .collect(),
        "F8_E4M3" => words
            .map(|w| (w & 0x80) as u8 | (0x20 + (w >> 8) % 0x28) as u8)
            .collect(),
        "I8" | "U8" => words.map(|w| (w >> 56) as u8).collect(),
        "F8_E8M0" | "SCALE" => words.map(|w| (amplitude as u64 + w % 2) as u8).collect(),
        "I64" => {
            let (columns, below) = (shape[1], amplitude as u64);
            words
                .step_by(columns)
                .flat_map(|first| (0..columns as u64).map(move |i| (first % below + i) % below))
                .flat_map(u64::to_le_bytes)
                .collect()
        }
        other => panic!("{other} is not filled"),
    }
}

/// `tensors`, each a `[name, type, shape, amplitude, offset]`, as the bytes of
/// a `.safetensors` file. Integers can be listed in place of an amplitude.
fn safetensors(tensors: &[Value]) -> Vec<u8> {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for tensor in tensors {
        let name = tensor[0].as_str().unwrap();
        let dtype = tensor[1].as_str().unwrap();
        let shape: Vec<usize> = serde_json::from_value(tensor[2].clone()).unwrap();
        let begin = data.len();
        if let Some(integers) = tensor[3].as_array() {
            data.extend(
                integers
                    .iter()
                    .flat_map(|v| v.as_i64().unwrap().to_le_bytes()),
            );
        } else {
            data.extend(fill(
                name,
                dtype,
                &shape,
                tensor[3].as_f64().unwrap(),
                tensor[4].as_f64().unwrap(),
            ));
        }
        // Scales some checkpoints store as plain bytes.
        let dtype = if dtype == "SCALE" { "U8" } else { dtype };
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
        );
    }
    let header = Value::Object(header).to_string();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header.as_bytes());
    bytes.extend(data);
    bytes
}

/// Writes the checkpoint `case` describes into `dir`. One of its files is
/// text, JSON, bytes in base64 under `base64`, or more weights under
/// `tensors`.
fn write_checkpoint(case: &Value, dir: &Path) {
    use base64::Engine;
    let weights = safetensors(case["tensors"].as_array().unwrap());
    std::fs::write(dir.join("model.safetensors"), weights).unwrap();
    let settings = case["config_file"].as_str().unwrap_or("config.json");
    std::fs::write(dir.join(settings), case["config"].to_string()).unwrap();
    for (name, content) in case["files"].as_object().unwrap() {
        let bytes = match (content, &content["base64"], &content["tensors"]) {
            (Value::String(text), ..) => text.clone().into_bytes(),
            (_, Value::String(coded), _) => base64::engine::general_purpose::STANDARD
                .decode(coded)
                .unwrap(),
            (_, _, Value::Array(tensors)) => safetensors(tensors),
            (json, ..) => json.to_string().into_bytes(),
        };
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
}

/// The best token from the prompt's `from`-th position on, and the last
/// position's logits: a prompt read at once, then a token at a time.
fn answers(
    path: &Path,
    prompt: &[u32],
    from: usize,
    backend: &Arc<dyn Backend>,
) -> (Vec<u64>, Vec<f32>) {
    let loaded = LoadedModel::open(path).unwrap();
    let model = orangu::engine::build::model(&loaded, backend).unwrap();
    let mut cache = model.new_kv_cache(prompt.len());
    let best = |logits: &[f32]| {
        (0..logits.len())
            .max_by(|&a, &b| logits[a].total_cmp(&logits[b]))
            .unwrap() as u64
    };
    let mut logits = model.forward(&mut cache, &prompt[..=from], 0, 0).unwrap();
    let mut found = vec![best(&logits)];
    for at in from + 1..prompt.len() {
        logits = model.forward(&mut cache, &prompt[at..=at], at, 0).unwrap();
        found.push(best(&logits));
    }
    (found, logits)
}

/// The vector `prompt` is embedded as: the mean over its tokens, through the
/// model's last projections.
fn embedding(path: &Path, prompt: &[u32], backend: &Arc<dyn Backend>) -> Vec<f32> {
    let loaded = LoadedModel::open(path).unwrap();
    let model = orangu::engine::build::model(&loaded, backend).unwrap();
    let hidden = model.forward_hidden_states(prompt).unwrap();
    let width = hidden.len() / prompt.len();
    let mean = (0..width)
        .map(|i| {
            let sum: f32 = hidden.iter().skip(i).step_by(width).sum();
            sum / prompt.len() as f32
        })
        .collect();
    model.post_pool_projection(mean).unwrap()
}

/// How far `found` is from `wanted`, as a share of `wanted`'s size.
fn distance(found: &[f32], wanted: &[f32]) -> f64 {
    let sum = |v: &mut dyn Iterator<Item = f32>| v.map(|x| f64::from(x).powi(2)).sum::<f64>();
    let off = sum(&mut found.iter().zip(wanted).map(|(a, b)| a - b));
    (off / sum(&mut wanted.iter().copied())).sqrt()
}

/// Whether the prompt of `case`, read at once as an embedding is, has its
/// attention computed in `int8` and `bf16`: the processor's choice for a wide
/// pass, which moves the result by their rounding.
fn mixed_attention(case: &Value) -> bool {
    use orangu::engine::attention_tiled::{min_tokens, mixed_available};
    let config = match &case["config"]["text_config"] {
        Value::Null => &case["config"],
        text => text,
    };
    let head_dim = config["head_dim"].as_u64().unwrap() as usize;
    case["prompt"].as_array().unwrap().len() >= min_tokens() && mixed_available(head_dim)
}

/// Converts the checkpoint of `case` and holds the files to its logits: one
/// in `exact`, which rounds none of its weights, and a quantized one, which
/// keeps experts the checkpoint packs as `packed`.
fn check(case: &str, exact: Ftype, packed: Option<u32>) {
    let case: Value = serde_json::from_str(case).unwrap();
    // These read their cached rows as 16-bit floats, which moves the
    // reference itself this far.
    let kind = case["config"]["model_type"].as_str().unwrap_or("");
    let bar = if case["embedding"].as_bool() == Some(true) && mixed_attention(&case) {
        1e-2
    } else if ["flint", "inkling2", "inkling2_loop"].contains(&kind) {
        1e-3
    } else {
        1e-4
    };
    let cpu: Arc<dyn Backend> = Arc::new(CpuBackend);
    check_on(&case, exact, packed, &cpu, bar);
}

/// [`check`] on `backend`, its unrounded logits within `bar`.
fn check_on(case: &Value, exact: Ftype, packed: Option<u32>, backend: &Arc<dyn Backend>, bar: f64) {
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(case, dir.path());
    let checkpoint = Checkpoint {
        dir: dir.path().to_path_buf(),
        name: "tiny".into(),
    };
    let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
    let best: Vec<u64> = serde_json::from_value(case["best"].clone()).unwrap();
    let wanted: Vec<f32> = serde_json::from_value(case["logits"].clone()).unwrap();
    let from = prompt.len() - 10;
    let embeds = case["embedding"].as_bool() == Some(true);
    let answers = |path: &Path| match embeds {
        true => (best[from..].to_vec(), embedding(path, &prompt, backend)),
        false => answers(path, &prompt, from, backend),
    };
    let convert = |ftype: Ftype| {
        let path = dir.path().join(format!("{}.gguf", ftype.name()));
        run(&checkpoint, Some(path.clone()), ftype, None, true).unwrap_or_else(|e| panic!("{e:#}"));
        path
    };

    let exact = convert(exact);
    let (found, logits) = answers(&exact);
    let off = distance(&logits, &wanted);
    assert!(off < bar, "unrounded logits are {off} away");
    assert_eq!(found, best[from..]);

    // A quantized file holds packed experts as they are: in a type of their
    // own, and the same values to the bit.
    let quantized = convert(Ftype::Q4KM);
    let experts = |path: &Path, packed: Option<u32>| -> Vec<(String, Vec<f32>)> {
        let set = crate::shards::Source::open(path).unwrap();
        let stacks = set.tensors.iter().enumerate();
        let mut found: Vec<_> = stacks
            .filter(|(_, t)| t.name.contains("_exps."))
            .map(|(i, t)| {
                if let Some(packed) = packed.filter(|_| t.name.ends_with(".weight")) {
                    assert_eq!(t.ggml_type, packed, "{}", t.name);
                }
                (t.name.clone(), set.values(i, true).unwrap())
            })
            .collect();
        found.sort_by(|a, b| a.0.cmp(&b.0));
        found
    };
    if packed.is_some() {
        let kept = experts(&quantized, packed);
        assert!(!kept.is_empty());
        assert!(kept == experts(&exact, None));
    }
    // So few weights survive four bits badly, but it has to read.
    let (_, logits) = answers(&quantized);
    let off = distance(&logits, &wanted);
    assert!(off < 0.8, "Q4_K_M logits are {off} away");
}

#[test]
fn deepseek_v4_answers_as_its_reference() {
    check(
        include_str!("testdata/deepseek4.json"),
        Ftype::Bf16,
        Some(GGML_TYPE_MXFP4),
    );
}

#[test]
fn deepseek_v4_1_answers_as_its_reference() {
    check(
        include_str!("testdata/deepseek41.json"),
        Ftype::Bf16,
        Some(GGML_TYPE_MXFP4),
    );
}

#[test]
fn kimi_k3_answers_as_its_reference() {
    check(
        include_str!("testdata/kimi-k3.json"),
        Ftype::Bf16,
        Some(GGML_TYPE_MXFP4),
    );
}

#[test]
fn qwen3_next_answers_as_its_reference() {
    check(include_str!("testdata/qwen3next.json"), Ftype::F32, None);
}

#[test]
fn minimax_m3_answers_as_its_reference() {
    check(
        include_str!("testdata/minimax-m3.json"),
        Ftype::F32,
        Some(GGML_TYPE_NVFP4),
    );
}

#[test]
fn glm_5_answers_as_its_reference() {
    check(include_str!("testdata/glm-dsa.json"), Ftype::F32, None);
}

#[test]
fn glm_5_3_answers_as_its_reference() {
    check(include_str!("testdata/glm5-next.json"), Ftype::F32, None);
}

#[test]
fn mistral_large_4_answers_as_its_reference() {
    check(
        include_str!("testdata/mistral-large4.json"),
        Ftype::F32,
        None,
    );
}

#[test]
fn llama_answers_as_its_reference() {
    check(include_str!("testdata/llama.json"), Ftype::F32, None);
}

#[test]
fn granite_answers_as_its_reference() {
    check(include_str!("testdata/granite.json"), Ftype::F32, None);
}

#[test]
fn ministral_3_answers_as_its_reference() {
    check(include_str!("testdata/mistral3.json"), Ftype::F32, None);
}

#[test]
fn qwen2_answers_as_its_reference() {
    check(include_str!("testdata/qwen2.json"), Ftype::F32, None);
}

#[test]
fn qwen3_answers_as_its_reference() {
    check(include_str!("testdata/qwen3.json"), Ftype::F32, None);
}

#[test]
fn qwen3_moe_answers_as_its_reference() {
    check(include_str!("testdata/qwen3moe.json"), Ftype::F32, None);
}

/// What a LoRA is trained beside computes what the reference does, before
/// its pairs have changed anything.
#[test]
fn the_trainer_answers_as_the_references() {
    use crate::model4::{Config, Model};
    for case in [
        include_str!("testdata/llama.json"),
        include_str!("testdata/qwen2.json"),
        include_str!("testdata/qwen3.json"),
        include_str!("testdata/qwen3moe.json"),
    ] {
        let case: Value = serde_json::from_str(case).unwrap();
        let dir = tempfile::tempdir().unwrap();
        write_checkpoint(&case, dir.path());
        let checkpoint = Checkpoint {
            dir: dir.path().to_path_buf(),
            name: "tiny".into(),
        };
        let path = dir.path().join("f32.gguf");
        run(&checkpoint, Some(path.clone()), Ftype::F32, None, true).unwrap();
        let init = crate::init::Init::open(&path).unwrap();
        let cfg = Config {
            beside: Some(crate::frozen::Beside {
                file: crate::jobs::ModelRef::of(&path).unwrap(),
                lora: serde_json::from_str(r#"{"rank": 2}"#).unwrap(),
            }),
            ..init.cfg.clone()
        };
        let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
        let wanted: Vec<f32> = serde_json::from_value(case["logits"].clone()).unwrap();
        let logits = Model::adapted(cfg, 1).unwrap().logits(&prompt);
        let off = distance(&logits[logits.len() - wanted.len()..], &wanted);
        assert!(off < 1e-4, "{}: {off} away", init.cfg.arch.name());
    }
}

#[test]
fn phi_3_answers_as_its_reference() {
    check(include_str!("testdata/phi3.json"), Ftype::F32, None);
}

#[test]
fn qwen2_5_vl_answers_as_its_reference() {
    check(include_str!("testdata/qwen2vl.json"), Ftype::F32, None);
}

#[test]
fn qwen3_vl_answers_as_its_reference() {
    check(include_str!("testdata/qwen3vl.json"), Ftype::F32, None);
}

#[test]
fn gemma_answers_as_its_reference() {
    check(include_str!("testdata/gemma.json"), Ftype::F32, None);
}

#[test]
fn gemma_3_answers_as_its_reference() {
    check(include_str!("testdata/gemma3.json"), Ftype::F32, None);
}

#[test]
fn embedding_gemma_answers_as_its_reference() {
    check(
        include_str!("testdata/gemma-embedding.json"),
        Ftype::F32,
        None,
    );
}

#[test]
fn embedding_gemma_2_answers_as_its_reference() {
    check(
        include_str!("testdata/gemma-embedding2.json"),
        Ftype::F32,
        None,
    );
}

#[test]
fn nemotron_h_answers_as_its_reference() {
    check(include_str!("testdata/nemotron_h.json"), Ftype::F32, None);
}

#[test]
fn nemotron_h_with_experts_answers_as_its_reference() {
    check(
        include_str!("testdata/nemotron_h_moe.json"),
        Ftype::F32,
        None,
    );
}

#[test]
fn flint_answers_as_its_reference() {
    check(include_str!("testdata/flint.json"), Ftype::F32, None);
}

#[test]
fn muse_glimmer_answers_as_its_reference() {
    check(include_str!("testdata/muse-glimmer.json"), Ftype::F32, None);
}

#[test]
fn muse_spark_answers_as_its_reference() {
    check(include_str!("testdata/muse-spark.json"), Ftype::F32, None);
}

#[test]
fn gemma4_answers_as_its_reference() {
    check(include_str!("testdata/gemma4.json"), Ftype::F32, None);
}

#[test]
fn qwen35_answers_as_its_reference() {
    check(include_str!("testdata/qwen35.json"), Ftype::F32, None);
}

#[test]
fn qwen35moe_answers_as_its_reference() {
    check(include_str!("testdata/qwen35moe.json"), Ftype::F32, None);
}

#[test]
fn bailingmoe3_answers_as_its_reference() {
    check(include_str!("testdata/bailingmoe3.json"), Ftype::F32, None);
}

#[test]
fn qwen4exp_answers_as_its_reference() {
    check(include_str!("testdata/qwen4exp.json"), Ftype::F32, None);
}

#[test]
fn inkling_answers_as_its_reference() {
    check(include_str!("testdata/inkling.json"), Ftype::F32, None);
}

#[test]
fn inkling2_answers_as_its_reference() {
    check(include_str!("testdata/inkling2.json"), Ftype::F32, None);
}

#[test]
fn inkling2_loop_answers_as_its_reference() {
    check(
        include_str!("testdata/inkling2_loop.json"),
        Ftype::F32,
        None,
    );
}

#[test]
fn nemochonk_answers_as_its_reference() {
    check(
        include_str!("testdata/nemochonk.json"),
        Ftype::F32,
        Some(GGML_TYPE_MXFP4),
    );
}

/// Every case on the first graphics card, whose cached rows are 16-bit
/// floats.
#[test]
#[ignore = "needs a graphics card"]
fn every_reference_is_answered_alike_on_a_gpu() {
    use orangu::engine::backend::vulkan::VulkanBackend;
    let gpu = VulkanBackend::try_init_selected(wgpu::Backends::VULKAN, &[0]).unwrap();
    let gpu: Arc<dyn Backend> = Arc::new(gpu);
    let cases = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/bin/orangu-gguf/hf/testdata");
    for entry in std::fs::read_dir(cases).unwrap() {
        let path = entry.unwrap().path();
        println!("\n{}", path.display());
        let case = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        check_on(&case, Ftype::F32, None, &gpu, 2e-3);
    }
}
