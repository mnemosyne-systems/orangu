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
//! Converted checkpoints against a reference implementation: a tiny
//! checkpoint with an architecture's own tensor names, types and scales is
//! written, converted and read by the engine, and what it answers is compared
//! with what the model's reference code answered for the same weights.
//!
//! `testdata/<architecture>.json` holds the checkpoint's configuration, its
//! tokenizer files, its tensors as `[name, type, shape, amplitude, offset]`,
//! a prompt, the reference's best token at every position and its logits at
//! the last. The weights are not stored: [`fill`] computes them from a
//! tensor's name, as the reference run did.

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

/// Writes the checkpoint `case` describes into `dir`.
fn write_checkpoint(case: &Value, dir: &Path) {
    let mut header = serde_json::Map::new();
    let mut data: Vec<u8> = Vec::new();
    for tensor in case["tensors"].as_array().unwrap() {
        let name = tensor[0].as_str().unwrap();
        let dtype = tensor[1].as_str().unwrap();
        let shape: Vec<usize> = serde_json::from_value(tensor[2].clone()).unwrap();
        let begin = data.len();
        data.extend(fill(
            name,
            dtype,
            &shape,
            tensor[3].as_f64().unwrap(),
            tensor[4].as_f64().unwrap(),
        ));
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
    std::fs::write(dir.join("model.safetensors"), bytes).unwrap();
    std::fs::write(dir.join("config.json"), case["config"].to_string()).unwrap();
    for (name, content) in case["files"].as_object().unwrap() {
        let text = match content {
            Value::String(text) => text.clone(),
            json => json.to_string(),
        };
        std::fs::write(dir.join(name), text).unwrap();
    }
}

/// The best token from the prompt's `from`-th position on, and the last
/// position's logits: a prompt read at once, then a token at a time.
fn answers(path: &Path, prompt: &[u32], from: usize) -> (Vec<u64>, Vec<f32>) {
    let loaded = LoadedModel::open(path).unwrap();
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
    let model = orangu::engine::build::model(&loaded, &backend).unwrap();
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

/// How far `found` is from `wanted`, as a share of `wanted`'s size.
fn distance(found: &[f32], wanted: &[f32]) -> f64 {
    let sum = |v: &mut dyn Iterator<Item = f32>| v.map(|x| f64::from(x).powi(2)).sum::<f64>();
    let off = sum(&mut found.iter().zip(wanted).map(|(a, b)| a - b));
    (off / sum(&mut wanted.iter().copied())).sqrt()
}

/// Converts the checkpoint of `case` and holds the files to its logits: one
/// in `exact`, which rounds none of its weights, and a quantized one, which
/// keeps experts the checkpoint packs as `packed`.
fn check(case: &str, exact: Ftype, packed: Option<u32>) {
    let case: Value = serde_json::from_str(case).unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_checkpoint(&case, dir.path());
    let checkpoint = Checkpoint {
        dir: dir.path().to_path_buf(),
        name: "tiny".into(),
    };
    let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
    let best: Vec<u64> = serde_json::from_value(case["best"].clone()).unwrap();
    let wanted: Vec<f32> = serde_json::from_value(case["logits"].clone()).unwrap();
    let from = prompt.len() - 10;
    let convert = |ftype: Ftype| {
        let path = dir.path().join(format!("{}.gguf", ftype.name()));
        run(&checkpoint, Some(path.clone()), ftype, None, true).unwrap_or_else(|e| panic!("{e:#}"));
        path
    };

    let exact = convert(exact);
    let (found, logits) = answers(&exact, &prompt, from);
    let off = distance(&logits, &wanted);
    assert!(off < 1e-4, "unrounded logits are {off} away");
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
    let (_, logits) = answers(&quantized, &prompt, from);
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
