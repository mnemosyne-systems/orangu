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

//! A Hugging Face checkpoint — a directory with `config.json`, the
//! tokenizer files and the `*.safetensors` weights — written as a GGUF
//! file `orangu-server` serves.
//!
//! Each supported architecture is a table rather than a code path: which
//! `config.json` keys become which hyperparameters, which checkpoint tensor
//! names become which GGUF names, and the few named transforms a tensor
//! needs on the way ([`Transform`]). Only architectures the server runs are
//! listed — a file the server cannot load is not worth writing.
//!
//! Weights pass through `f32` on their way to the planned type. From
//! `BF16` or `F16` that is exact, so a `BF16` checkpoint written as `BF16`,
//! or as `F16` where its values fit, holds the same bits a reader of the
//! checkpoint would compute.

mod bailing;
mod deepseek;
mod embeddinggemma;
mod engram;
mod flint;
mod gemma;
mod gemma3;
mod glm;
mod inkling;
mod inkling2;
mod kimi;
mod llama;
mod minimax;
mod mistral4;
mod muse;
mod nemochonk;
mod nemotron;
mod phi;
mod qwen35;
mod qwen3next;
mod qwen4;
#[cfg(test)]
mod reference;
pub mod tokenizer;
mod whisper;

use anyhow::{Context, Result, anyhow, bail};
use orangu::dequantize::{GGML_TYPE_I32, GGML_TYPE_MXFP8, GGML_TYPE_NVFP4};
use orangu::gguf::GgufValue;
use orangu::quantize::row_bytes;
use orangu::safetensors::SafeTensorsSet;
use rayon::prelude::*;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::quant::{self, Ftype};
use crate::write::{self, TensorPlan};

/// The checkpoints converted: the class a `config.json` names, and the
/// architectures its file can have. A class is converted only if it is here,
/// and a file is written only as an architecture listed for it.
const CONVERTED: &[(&str, &[&str])] = &[
    ("LlamaForCausalLM", &["llama"]),
    ("LLaMAForCausalLM", &["llama"]),
    ("MistralForCausalLM", &["llama"]),
    ("Mistral3ForConditionalGeneration", &["mistral3"]),
    ("Ministral3ForCausalLM", &["mistral3"]),
    ("GraniteForCausalLM", &["granite"]),
    ("Qwen2ForCausalLM", &["qwen2"]),
    ("Qwen2VLForConditionalGeneration", &["qwen2vl"]),
    ("Qwen2_5_VLForConditionalGeneration", &["qwen2vl"]),
    ("Qwen3ForCausalLM", &["qwen3"]),
    ("Qwen3VLForConditionalGeneration", &["qwen3vl"]),
    ("Qwen3MoeForCausalLM", &["qwen3moe"]),
    ("Phi3ForCausalLM", &["phi3"]),
    ("GemmaForCausalLM", &["gemma"]),
    ("Gemma2ForCausalLM", &["gemma2"]),
    ("Gemma3ForConditionalGeneration", &["gemma3"]),
    ("Gemma3ForCausalLM", &["gemma3"]),
    ("Gemma3TextModel", &["gemma-embedding"]),
    ("Gemma4ForConditionalGeneration", &["gemma4"]),
    ("Gemma4ForCausalLM", &["gemma4"]),
    ("EmbeddingGemma2Model", &["gemma-embedding2"]),
    ("Qwen3_5ForConditionalGeneration", &["qwen35"]),
    ("Qwen3_5ForCausalLM", &["qwen35"]),
    ("Qwen3_5MoeForConditionalGeneration", &["qwen35moe"]),
    ("Qwen3_5MoeForCausalLM", &["qwen35moe"]),
    ("Qwen4ExpForConditionalGeneration", &["qwen4exp"]),
    ("Qwen4ExpForCausalLM", &["qwen4exp"]),
    ("BailingMoeV3ForCausalLM", &["bailingmoe3"]),
    ("DeepseekV4ForCausalLM", &["deepseek4"]),
    ("DeepseekV41ForCausalLM", &["deepseek41"]),
    ("KimiK3ForConditionalGeneration", &["kimi-k3"]),
    // The class of a Kimi K3 checkpoint's text model.
    ("KimiLinearForCausalLM", &["kimi-k3"]),
    ("Qwen3NextForCausalLM", &["qwen3next"]),
    ("MiniMaxM3SparseForConditionalGeneration", &["minimax-m3"]),
    ("MiniMaxM3SparseForCausalLM", &["minimax-m3"]),
    ("GlmMoeDsaForCausalLM", &["glm-dsa"]),
    ("Glm5NextForConditionalGeneration", &["glm5-next"]),
    ("MistralLarge4ForConditionalGeneration", &["mistral-large4"]),
    ("NemotronHForCausalLM", &["nemotron_h", "nemotron_h_moe"]),
    (nemochonk::NAME, &["nemochonk"]),
    ("FlintForCausalLM", &["flint"]),
    ("MuseGlimmerForConditionalGeneration", &["muse-glimmer"]),
    ("MuseSparkForConditionalGeneration", &["muse-spark"]),
    ("InklingForConditionalGeneration", &["inkling"]),
    ("Inkling2ForConditionalGeneration", &["inkling2"]),
    ("Inkling2LoopForConditionalGeneration", &["inkling2_loop"]),
    ("WhisperForConditionalGeneration", &["whisper"]),
];

/// What a tensor needs between the checkpoint and the file.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Transform {
    /// Written as stored.
    None,
    /// Rows regrouped from the checkpoint's rotary layout (each head's
    /// first half, then its second half) to interleaved pairs, for an
    /// architecture whose rotation pairs neighbouring elements. `heads` is
    /// how many heads the rows hold.
    PermuteRotary { heads: usize },
    /// One added to every value: a norm whose checkpoint stores its
    /// offset from one.
    AddOne,
    /// Every value `x` becomes `-exp(x)`: a decay stored as its logarithm.
    NegExp,
    /// Every value times this.
    Scale(f32),
    /// The values as this many rows.
    Split(usize),
    /// Dimensions of size one dropped.
    Squeeze,
    /// A matrix's rows as its columns.
    Transpose,
    /// Every row back to front.
    Flip,
    /// The even rows of every matrix, then its odd ones: two projections
    /// whose rows took turns, one after the other.
    Unlace,
    /// The first `n` values of a list that holds more than are used.
    First(usize),
    /// Every value `x` becomes `exp(x)`: a rate stored as its logarithm.
    Exp,
    /// Every value `x` becomes `exp(-x)`: a rate stored as its logarithm,
    /// written as a divisor.
    ExpNeg,
    /// The values as one column: `[n, 1]`.
    Column,
    /// A depthwise convolution's `[channels, (1,) kernel]` weights as
    /// `[1, channels, 1, kernel]`.
    Conv4d,
    /// Value heads regrouped from the checkpoint's order (all of one key
    /// head's value heads in a row) to tiled order (one value head of
    /// every key head, then the next). The heads are `head_dim` rows each
    /// after the first `skip` rows, or the same in columns when
    /// `columns`; `groups` is the key head count, `per_group` the value
    /// heads each serves.
    TileHeads {
        skip: usize,
        groups: usize,
        per_group: usize,
        head_dim: usize,
        columns: bool,
    },
}

/// Where an output tensor's values come from.
#[derive(Debug, Clone)]
pub enum Source {
    /// One checkpoint tensor.
    Tensor(String),
    /// Checkpoint tensors of one shape stacked along a new outermost
    /// dimension — one expert's matrix per slice.
    Stack(Vec<String>),
    /// One half of a checkpoint tensor, cut along its second-innermost
    /// dimension: the gate (`second == false`) or the up projection of a
    /// fused gate-up matrix.
    Half { name: String, second: bool },
    /// Every other row of a checkpoint tensor, counted along its
    /// second-innermost dimension from the first, or the `second`: the gate or
    /// the up projection where the two take turns.
    Alternate { name: String, second: bool },
    /// Values the conversion computes from `config.json`.
    Values { values: Vec<f32>, shape: Vec<usize> },
    /// Checkpoint tensors of one row width concatenated along their rows, in
    /// order: a table the checkpoint stores in shards. Written a shard at a
    /// time when nothing transforms it.
    Rows(Vec<String>),
    /// Matrices of one row count side by side: each row is the first's, then
    /// the second's.
    Columns(Vec<String>),
    /// Rows `offset..offset + count` of every one of `heads` equal blocks of
    /// a matrix's rows, as `[heads, count, columns]` — or, transposed,
    /// `[heads, columns, count]`: one projection out of a per-head fused
    /// pair.
    HeadRows {
        name: String,
        heads: usize,
        offset: usize,
        count: usize,
        transpose: bool,
    },
    /// Runs of rows, each `(offset, count)`, out of every one of `heads`
    /// equal blocks of a matrix's rows: the first run of every head, then
    /// the second of every head. One or more projections out of a per-head
    /// fused set, each with its heads in a row.
    HeadParts {
        name: String,
        heads: usize,
        parts: Vec<(usize, usize)>,
    },
    /// Matrices of packed four-bit floats, each with the name of its scales,
    /// stacked as [`Source::Stack`] does. Read as `f32`, or moved as they
    /// are into a file that holds them as `kept`, `MXFP4` or `NVFP4`.
    Packed {
        kept: u32,
        matrices: Vec<(String, String)>,
    },
    /// Matrices of packed floats stacked in one tensor, with their scales in
    /// another: `NVFP4`, moved as [`Source::Packed`] does, or `MXFP8`, whose
    /// values are read. `laced` ones have two projections whose rows take
    /// turns, which come out one after the other.
    PackedStack {
        kept: u32,
        name: String,
        scales: String,
        laced: bool,
    },
    /// Single rows of matrices, each a tensor and the row of it.
    Picked(Vec<(String, usize)>),
    /// The values of the first over the only one of the second.
    Quotient(String, String),
    /// One over each of these single values, in a list.
    Reciprocals(Vec<String>),
    /// Two tensors of as many values multiplied value by value, in the
    /// first's shape.
    Product(String, String),
    /// An `I64` table, written as `I32` in every format.
    Integers(String),
}

/// One matrix of packed four-bit floats (E2M1): two values to a byte, the
/// earlier in the low half, and a scale for every group of a row's columns:
/// for `MXFP4` an exponent alone (E8M0) over 32, for `NVFP4` an E4M3 over 16.
struct Fp4<'a> {
    kept: u32,
    rows: usize,
    columns: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

/// How many values of a row share a scale in an [`Fp4`] of type `kept`, and
/// how many scales a block of that type starts with.
fn fp4_group(kept: u32) -> (usize, usize) {
    if kept == GGML_TYPE_NVFP4 {
        (16, 4)
    } else {
        (32, 1)
    }
}

impl<'a> Fp4<'a> {
    fn open(weights: &'a SafeTensorsSet, name: &str, scales: &str, kept: u32) -> Result<Self> {
        let (group, per_block) = fp4_group(kept);
        let matrix = |n: &str, types: [&str; 2]| match weights.info(n) {
            Some((&[rows, columns], dtype)) if types.contains(&dtype) => Ok((rows, columns)),
            Some((shape, dtype)) => bail!("'{n}' is {dtype} {shape:?}, not a packed matrix"),
            None => bail!("the checkpoint has no tensor '{n}'"),
        };
        let (rows, bytes) = matrix(name, ["I8", "U8"])?;
        let columns = bytes * 2;
        let types = if kept == GGML_TYPE_NVFP4 {
            ["F8_E4M3", "F8_E4M3"]
        } else {
            ["F8_E8M0", "U8"]
        };
        let groups = matrix(scales, types)?;
        if !columns.is_multiple_of(group * per_block) || groups != (rows, columns / group) {
            bail!("'{scales}' is not one scale per {group} columns of '{name}'");
        }
        Ok(Self {
            kept,
            rows,
            columns,
            codes: weights.bytes(name)?,
            scales: weights.bytes(scales)?,
        })
    }

    /// The matrix as `kept` holds it: for every block its scales, then the
    /// codes of each group with the first half of the values in the low
    /// halves of the bytes and the second half in the high ones. The same
    /// codes and scales, moved.
    fn blocks(&self) -> Vec<u8> {
        let (group, scales) = fp4_group(self.kept);
        let half = group / 2;
        // An `NVFP4` scale has no sign.
        let bits = if scales == 1 { 0xFF } else { 0x7F };
        let mut out = vec![0u8; self.scales.len() * (1 + half)];
        out.par_chunks_exact_mut(scales * (1 + half))
            .zip(self.codes.par_chunks_exact(scales * half))
            .zip(self.scales.par_chunks_exact(scales))
            .for_each(|((block, codes), from)| {
                let (head, body) = block.split_at_mut(scales);
                for (to, from) in head.iter_mut().zip(from) {
                    *to = from & bits;
                }
                for (body, codes) in body.chunks_exact_mut(half).zip(codes.chunks_exact(half)) {
                    let code = |i: usize| (codes[i / 2] >> (4 * (i % 2))) & 0xF;
                    for (j, b) in body.iter_mut().enumerate() {
                        *b = code(j) | (code(j + half) << 4);
                    }
                }
            });
        out
    }

    fn values(&self) -> Result<Vec<f32>> {
        orangu::dequantize::dequantize(self.kept, &self.blocks(), self.rows * self.columns)
    }
}

/// Matrices of packed floats in one tensor, and their scales in another.
struct PackedStack<'a> {
    kept: u32,
    count: usize,
    rows: usize,
    columns: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

impl<'a> PackedStack<'a> {
    fn open(weights: &'a SafeTensorsSet, name: &str, scales: &str, kept: u32) -> Result<Self> {
        let nvfp4 = kept == GGML_TYPE_NVFP4;
        let (types, scale_type, values, group, block) = if nvfp4 {
            (["U8", "I8"], "F8_E4M3", 2, 16, 64)
        } else {
            (["F8_E4M3"; 2], "U8", 1, 32, 32)
        };
        let (count, rows, columns) = match weights.info(name) {
            Some((&[count, rows, bytes], dtype)) if types.contains(&dtype) => {
                (count, rows, bytes * values)
            }
            Some((shape, dtype)) => bail!("'{name}' is {dtype} {shape:?}, not a packed stack"),
            None => bail!("the checkpoint has no tensor '{name}'"),
        };
        if !columns.is_multiple_of(block)
            || weights.info(scales) != Some((&[count, rows, columns / group], scale_type))
        {
            bail!("'{scales}' is not one scale per {group} columns of '{name}'");
        }
        Ok(Self {
            kept,
            count,
            rows,
            columns,
            codes: weights.bytes(name)?,
            scales: weights.bytes(scales)?,
        })
    }

    /// Matrix `index` as `kept` holds it.
    fn blocks(&self, index: usize, laced: bool) -> Vec<u8> {
        let of = |all: &[u8]| {
            let size = all.len() / self.count;
            let matrix = &all[index * size..(index + 1) * size];
            if laced {
                unlaced(matrix, size / self.rows)
            } else {
                matrix.to_vec()
            }
        };
        let (codes, scales) = (of(self.codes), of(self.scales));
        if self.kept == GGML_TYPE_MXFP8 {
            return codes
                .as_chunks::<32>()
                .0
                .iter()
                .zip(&scales)
                .flat_map(|(codes, scale)| std::iter::once(scale).chain(codes))
                .copied()
                .collect();
        }
        Fp4 {
            kept: self.kept,
            rows: self.rows,
            columns: self.columns,
            codes: &codes,
            scales: &scales,
        }
        .blocks()
    }

    fn values(&self, index: usize, laced: bool) -> Result<Vec<f32>> {
        orangu::dequantize::dequantize(
            self.kept,
            &self.blocks(index, laced),
            self.rows * self.columns,
        )
    }
}

/// How many values of a table are read at a time.
const TABLE_BLOCK: usize = 1 << 26;

impl Source {
    pub fn tensor(name: impl Into<String>) -> Self {
        Source::Tensor(name.into())
    }

    /// The checkpoint tensors this reads.
    pub fn names(&self) -> Vec<&str> {
        match self {
            Source::Tensor(n)
            | Source::Half { name: n, .. }
            | Source::Alternate { name: n, .. } => vec![n.as_str()],
            Source::Stack(ns) => ns.iter().map(String::as_str).collect(),
            Source::HeadRows { name, .. } | Source::HeadParts { name, .. } => vec![name.as_str()],
            Source::Rows(ns) | Source::Columns(ns) => ns.iter().map(String::as_str).collect(),
            Source::Values { .. } => vec![],
            Source::Reciprocals(ns) => ns.iter().map(String::as_str).collect(),
            Source::Packed { matrices, .. } => matrices
                .iter()
                .flat_map(|(n, scales)| [n.as_str(), scales.as_str()])
                .collect(),
            Source::PackedStack { name, scales, .. } => vec![name.as_str(), scales.as_str()],
            Source::Picked(rows) => rows.iter().map(|(n, _)| n.as_str()).collect(),
            Source::Product(a, b) | Source::Quotient(a, b) => vec![a.as_str(), b.as_str()],
            Source::Integers(n) => vec![n.as_str()],
        }
    }

    /// The type this is written as instead of `planned`, in a file of
    /// `ftype`: integers stay integers, and a quantized file keeps packed
    /// floats as they are wherever the planned type is no smaller.
    fn kept_as(&self, ftype: Ftype, planned: u32, columns: usize) -> Option<u32> {
        match self {
            Source::Integers(_) => Some(GGML_TYPE_I32),
            Source::Packed { kept, .. } | Source::PackedStack { kept, .. }
                if *kept != GGML_TYPE_MXFP8
                    && ftype.is_quantized()
                    && row_bytes(planned, columns) >= row_bytes(*kept, columns) =>
            {
                Some(*kept)
            }
            _ => None,
        }
    }

    /// The row-major shape, without reading any values.
    fn shape(&self, weights: &SafeTensorsSet) -> Result<Vec<usize>> {
        let one = |n: &str| -> Result<Vec<usize>> {
            weights
                .info(n)
                .map(|(shape, _)| shape.to_vec())
                .ok_or_else(|| anyhow!("the checkpoint has no tensor '{n}'"))
        };
        match self {
            Source::Tensor(n) => one(n),
            Source::Stack(ns) => {
                let inner = one(&ns[0])?;
                for n in &ns[1..] {
                    if one(n)? != inner {
                        bail!("'{n}' does not have the shape of '{}'", ns[0]);
                    }
                }
                Ok(std::iter::once(ns.len()).chain(inner).collect())
            }
            Source::Half { name, .. } | Source::Alternate { name, .. } => {
                let mut shape = one(name)?;
                let at = shape
                    .len()
                    .checked_sub(2)
                    .ok_or_else(|| anyhow!("'{name}' is not a matrix"))?;
                if shape[at] % 2 != 0 {
                    bail!("'{name}' has an odd number of rows to halve");
                }
                shape[at] /= 2;
                Ok(shape)
            }
            Source::Rows(ns) => {
                let first = one(&ns[0])?;
                let mut rows = 0;
                for n in ns {
                    let shape = one(n)?;
                    if shape[1..] != first[1..] {
                        bail!("'{n}' does not have the rows of '{}'", ns[0]);
                    }
                    rows += shape[0];
                }
                Ok(std::iter::once(rows)
                    .chain(first[1..].iter().copied())
                    .collect())
            }
            Source::Columns(ns) => {
                let (mut rows, mut cols) = (None, 0);
                for n in ns {
                    let [r, c] = one(n)?[..] else {
                        bail!("'{n}' is not a matrix");
                    };
                    if *rows.get_or_insert(r) != r {
                        bail!("'{n}' does not have as many rows as '{}'", ns[0]);
                    }
                    cols += c;
                }
                Ok(vec![rows.unwrap_or(0), cols])
            }
            Source::HeadRows {
                name,
                heads,
                count,
                transpose,
                ..
            } => {
                let shape = one(name)?;
                let [rows, cols] = shape[..] else {
                    bail!("'{name}' is not a matrix");
                };
                if *heads == 0 || !rows.is_multiple_of(*heads) {
                    bail!("'{name}' has {rows} rows, not {heads} equal heads");
                }
                Ok(if *transpose {
                    vec![*heads, cols, *count]
                } else {
                    vec![*heads, *count, cols]
                })
            }
            Source::HeadParts { name, heads, parts } => {
                let shape = one(name)?;
                let [rows, cols] = shape[..] else {
                    bail!("'{name}' is not a matrix");
                };
                let end = parts.iter().map(|(o, n)| o + n).max().unwrap_or(0);
                if *heads == 0 || !rows.is_multiple_of(*heads) || end > rows / heads {
                    bail!("'{name}' has {rows} rows, not {heads} heads of {end}");
                }
                let count: usize = parts.iter().map(|(_, n)| n).sum();
                Ok(vec![heads * count, cols])
            }
            Source::Values { shape, .. } => Ok(shape.clone()),
            Source::Packed { kept, matrices } => {
                let mut inner = None;
                for (n, scales) in matrices {
                    let m = Fp4::open(weights, n, scales, *kept)?;
                    if *inner.get_or_insert((m.rows, m.columns)) != (m.rows, m.columns) {
                        bail!("'{n}' does not have the shape of '{}'", matrices[0].0);
                    }
                }
                let (rows, columns) = inner.ok_or_else(|| anyhow!("a stack of no matrices"))?;
                Ok(vec![matrices.len(), rows, columns])
            }
            Source::PackedStack {
                kept, name, scales, ..
            } => {
                let stack = PackedStack::open(weights, name, scales, *kept)?;
                Ok(vec![stack.count, stack.rows, stack.columns])
            }
            Source::Picked(rows) => {
                let columns = one(&rows[0].0)?.last().copied().unwrap_or(0);
                for (n, row) in rows {
                    match one(n)?[..] {
                        [count, width] if *row < count && width == columns => {}
                        ref shape => bail!("'{n}' is {shape:?}, without a row {row}"),
                    }
                }
                Ok(vec![rows.len(), columns])
            }
            Source::Quotient(a, b) => {
                if one(b)?.iter().product::<usize>() != 1 {
                    bail!("'{b}' is not a single value");
                }
                one(a)
            }
            Source::Reciprocals(ns) => {
                for n in ns {
                    if one(n)?.iter().product::<usize>() != 1 {
                        bail!("'{n}' is not a single value");
                    }
                }
                Ok(vec![ns.len()])
            }
            Source::Product(a, b) => {
                let shape = one(a)?;
                if one(b)?.iter().product::<usize>() != shape.iter().product::<usize>() {
                    bail!("'{b}' does not have as many values as '{a}'");
                }
                Ok(shape)
            }
            Source::Integers(n) => one(n),
        }
    }

    /// The values, in row-major order.
    fn read(&self, weights: &SafeTensorsSet) -> Result<Vec<f32>> {
        match self {
            Source::Tensor(n) => Ok(weights.tensor(n).with_context(|| n.clone())?.0),
            Source::Rows(ns) => {
                let mut out = Vec::new();
                for n in ns {
                    out.extend(weights.tensor(n).with_context(|| n.clone())?.0);
                }
                Ok(out)
            }
            Source::Stack(ns) => {
                let mut out = Vec::new();
                for n in ns {
                    out.extend(weights.tensor(n).with_context(|| n.clone())?.0);
                }
                Ok(out)
            }
            Source::Columns(ns) => {
                let rows = self.shape(weights)?[0];
                let mut parts = Vec::with_capacity(ns.len());
                for n in ns {
                    let (values, shape) = weights.tensor(n).with_context(|| n.clone())?;
                    parts.push((values, shape[1]));
                }
                let mut out = Vec::with_capacity(parts.iter().map(|(v, _)| v.len()).sum());
                for row in 0..rows {
                    for (values, cols) in &parts {
                        out.extend_from_slice(&values[row * cols..(row + 1) * cols]);
                    }
                }
                Ok(out)
            }
            Source::Half { name, second } => {
                let (values, shape) = weights.tensor(name).with_context(|| name.clone())?;
                let cols = shape[shape.len() - 1];
                let rows = shape[shape.len() - 2];
                let block = rows * cols;
                let half = block / 2;
                let offset = if *second { half } else { 0 };
                Ok(values
                    .chunks_exact(block)
                    .flat_map(|b| b[offset..offset + half].iter().copied())
                    .collect())
            }
            Source::Alternate { name, second } => {
                let (values, shape) = weights.tensor(name).with_context(|| name.clone())?;
                let cols = shape[shape.len() - 1];
                Ok(values
                    .chunks_exact(cols)
                    .skip(usize::from(*second))
                    .step_by(2)
                    .flatten()
                    .copied()
                    .collect())
            }
            Source::HeadRows {
                name,
                heads,
                offset,
                count,
                transpose,
            } => {
                let (values, shape) = weights.tensor(name).with_context(|| name.clone())?;
                let cols = shape[shape.len() - 1];
                let per_head = shape[0] / heads;
                let mut out = Vec::with_capacity(heads * count * cols);
                for h in 0..*heads {
                    let first = (h * per_head + offset) * cols;
                    let block = &values[first..first + count * cols];
                    if *transpose {
                        for c in 0..cols {
                            out.extend((0..*count).map(|r| block[r * cols + c]));
                        }
                    } else {
                        out.extend_from_slice(block);
                    }
                }
                Ok(out)
            }
            Source::HeadParts { name, heads, parts } => {
                let (values, shape) = weights.tensor(name).with_context(|| name.clone())?;
                let cols = shape[shape.len() - 1];
                let per_head = shape[0] / heads;
                let mut out = Vec::new();
                for (offset, count) in parts {
                    for h in 0..*heads {
                        let first = (h * per_head + offset) * cols;
                        out.extend_from_slice(&values[first..first + count * cols]);
                    }
                }
                Ok(out)
            }
            Source::Values { values, .. } => Ok(values.clone()),
            Source::Packed { kept, matrices } => {
                let mut out = Vec::new();
                for (n, scales) in matrices {
                    out.extend(Fp4::open(weights, n, scales, *kept)?.values()?);
                }
                Ok(out)
            }
            Source::PackedStack {
                kept,
                name,
                scales,
                laced,
            } => {
                let stack = PackedStack::open(weights, name, scales, *kept)?;
                let mut out = Vec::with_capacity(stack.count * stack.rows * stack.columns);
                for i in 0..stack.count {
                    out.extend(stack.values(i, *laced)?);
                }
                Ok(out)
            }
            Source::Picked(rows) => {
                let mut out = Vec::new();
                for (n, row) in rows {
                    out.extend(weights.rows(n, *row..row + 1).with_context(|| n.clone())?);
                }
                Ok(out)
            }
            Source::Quotient(a, b) => {
                let (mut values, _) = weights.tensor(a).with_context(|| a.clone())?;
                let by = weights.tensor(b).with_context(|| b.clone())?.0[0];
                values.iter_mut().for_each(|v| *v /= by);
                Ok(values)
            }
            Source::Reciprocals(ns) => ns
                .iter()
                .map(|n| Ok(1.0 / weights.tensor(n).with_context(|| n.clone())?.0[0]))
                .collect(),
            Source::Product(a, b) => {
                let (mut values, _) = weights.tensor(a).with_context(|| a.clone())?;
                let (by, _) = weights.tensor(b).with_context(|| b.clone())?;
                values.iter_mut().zip(by).for_each(|(v, by)| *v *= by);
                Ok(values)
            }
            Source::Integers(n) => bail!("'{n}' holds integers, not weights"),
        }
    }
}

/// A checkpoint's `I64` tensor, exactly.
fn integers(weights: &SafeTensorsSet, name: &str) -> Result<Vec<i64>> {
    match weights.info(name) {
        Some((_, "I64")) => {}
        Some((_, other)) => bail!("{name} is {other}, expected I64"),
        None => bail!("the checkpoint has no {name}"),
    }
    Ok(weights
        .bytes(name)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b))
        .collect())
}

/// [`integers`] as the bytes of an `I32` tensor.
fn integer_bytes(weights: &SafeTensorsSet, name: &str) -> Result<Vec<u8>> {
    let values = integers(weights, name)?;
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        let v = i32::try_from(v).with_context(|| format!("{name} holds {v}"))?;
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// One tensor of the output: its GGUF name, where its values come from,
/// and what is done to them.
#[derive(Debug, Clone)]
pub struct Mapped {
    pub name: String,
    pub source: Source,
    pub transforms: Vec<Transform>,
}

impl Mapped {
    pub fn new(name: impl Into<String>, source: Source) -> Self {
        Self {
            name: name.into(),
            source,
            transforms: Vec::new(),
        }
    }

    /// Adds a transform, applied after the ones before it.
    pub fn with(mut self, transform: Transform) -> Self {
        if transform != Transform::None {
            self.transforms.push(transform);
        }
        self
    }

    /// The row-major shape written, without reading any values.
    fn shape(&self, weights: &SafeTensorsSet) -> Result<Vec<usize>> {
        let mut shape = self.source.shape(weights)?;
        for &transform in &self.transforms {
            reshape(transform, &mut shape);
        }
        Ok(shape)
    }

    /// The values written, in row-major order.
    fn values(&self, weights: &SafeTensorsSet) -> Result<Vec<f32>> {
        let mut shape = self.source.shape(weights)?;
        let mut values = self.source.read(weights)?;
        for &transform in &self.transforms {
            values = apply(transform, values, &mut shape);
        }
        Ok(values)
    }

    /// What is written, as `ggml_type`. A stack comes a matrix at a time and
    /// a table a run of rows at a time, so neither is ever held whole.
    fn weights<'a>(
        &'a self,
        weights: &'a SafeTensorsSet,
        ggml_type: u32,
    ) -> Result<write::Weights<'a>> {
        use write::Weights;
        if !self.transforms.is_empty() {
            return self.values(weights).map(Weights::All);
        }
        Ok(match &self.source {
            Source::Integers(n) => Weights::Encoded(Box::new(std::iter::once_with(move || {
                integer_bytes(weights, n)
            }))),
            Source::Packed { kept, matrices } if ggml_type == *kept => {
                Weights::Encoded(Box::new(matrices.iter().map(move |(n, scales)| {
                    Ok(Fp4::open(weights, n, scales, *kept)?.blocks())
                })))
            }
            Source::Packed { kept, matrices } => {
                Weights::Rows(Box::new(matrices.iter().map(move |(n, scales)| {
                    Fp4::open(weights, n, scales, *kept)?.values()
                })))
            }
            Source::PackedStack {
                kept,
                name,
                scales,
                laced,
            } => {
                let stack = PackedStack::open(weights, name, scales, *kept)?;
                if ggml_type == *kept {
                    Weights::Encoded(Box::new(
                        (0..stack.count).map(move |i| Ok(stack.blocks(i, *laced))),
                    ))
                } else {
                    Weights::Rows(Box::new(
                        (0..stack.count).map(move |i| stack.values(i, *laced)),
                    ))
                }
            }
            Source::Stack(ns) => Weights::Rows(Box::new(ns.iter().map(move |n| {
                weights
                    .tensor(n)
                    .map(|(values, _)| values)
                    .with_context(|| n.clone())
            }))),
            Source::Rows(ns) => Weights::Rows(Box::new(ns.iter().flat_map(move |n| {
                let shape = weights.info(n).map_or(&[][..], |(shape, _)| shape);
                let columns = shape.last().copied().unwrap_or(1).max(1);
                let rows = shape.iter().product::<usize>() / columns;
                let step = (TABLE_BLOCK / columns).max(1);
                (0..rows).step_by(step).map(move |first| {
                    weights
                        .rows(n, first..(first + step).min(rows))
                        .with_context(|| n.clone())
                })
            }))),
            _ => Weights::All(self.values(weights)?),
        })
    }
}

/// Refuses a conversion that leaves a checkpoint tensor unread.
///
/// A tensor nobody mapped is a part of the model the table does not know
/// about, and leaving it out gives a file that loads and answers wrong.
/// `skipped` names the ones left out on purpose.
pub fn check_all_read(
    weights: &SafeTensorsSet,
    tensors: &[Mapped],
    skipped: &[String],
    arch: &str,
) -> Result<()> {
    let used: std::collections::HashSet<&str> = tensors
        .iter()
        .flat_map(|t| t.source.names())
        .chain(skipped.iter().map(String::as_str))
        .collect();
    let unmapped: Vec<&str> = weights
        .names()
        .into_iter()
        .filter(|n| !used.contains(*n))
        .collect();
    if !unmapped.is_empty() {
        bail!(
            "{} checkpoint tensors have no place in a {arch} file, first {}",
            unmapped.len(),
            unmapped[0]
        );
    }
    Ok(())
}

/// The two per-head projections fused in `name` that expand a latent into
/// block `layer`'s keys, `keys` wide and written transposed, and its values,
/// `values` wide.
fn latent_expansion(
    name: &str,
    layer: usize,
    heads: usize,
    keys: usize,
    values: usize,
) -> [Mapped; 2] {
    let part = |to: &str, offset, count, transpose| {
        Mapped::new(
            format!("blk.{layer}.{to}.weight"),
            Source::HeadRows {
                name: name.to_string(),
                heads,
                offset,
                count,
                transpose,
            },
        )
    };
    [
        part("attn_k_b", 0, keys, true),
        part("attn_v_b", keys, values, false),
    ]
}

/// What a checkpoint's multi-token-prediction tensors are called under.
fn mtp_root(weights: &SafeTensorsSet) -> &'static str {
    if weights.names().iter().any(|n| n.starts_with("model.mtp.")) {
        "model.mtp"
    } else {
        "mtp"
    }
}

/// How many multi-token-prediction blocks the checkpoint has: 0 without a
/// head.
fn mtp_blocks(weights: &SafeTensorsSet) -> usize {
    let layers = format!("{}.layers.", mtp_root(weights));
    weights
        .names()
        .into_iter()
        .filter_map(|n| n.strip_prefix(&layers)?.split('.').next()?.parse().ok())
        .map(|last: usize| last + 1)
        .max()
        .unwrap_or(0)
}

/// [`llama::experts`] of multi-token-prediction block `index`, as block
/// `blk` of the file.
fn mtp_experts(
    config: &Value,
    weights: &SafeTensorsSet,
    index: usize,
    blk: usize,
) -> Result<Vec<Mapped>> {
    let layers = format!("{}.layers", mtp_root(weights));
    let mut experts = llama::experts(config, weights, &layers, index)?;
    for mapped in &mut experts {
        let suffix = mapped.name.splitn(3, '.').last().unwrap_or_default();
        mapped.name = format!("blk.{blk}.{suffix}");
    }
    Ok(experts)
}

/// An architecture's conversion: its hyperparameters and its tensors.
pub struct Conversion {
    pub architecture: &'static str,
    pub metadata: Vec<(String, GgufValue)>,
    pub tensors: Vec<Mapped>,
    pub layers: usize,
    pub vocab_size: usize,
    pub tokenizer: tokenizer::Style<'static>,
    /// Tokenizer keys the architecture's reader wants whatever the
    /// checkpoint says.
    pub tokenizer_overrides: Vec<(String, GgufValue)>,
}

/// A checkpoint to convert: where its files are, and the model's name.
pub struct Checkpoint {
    pub dir: PathBuf,
    pub name: String,
}

/// The files of a repository a conversion reads: the configuration, the
/// tokenizer, the chat template, the model card and the weights. Top-level
/// only; other formats of the same weights (ONNX, GGUF) are not fetched, nor
/// a second copy under Mistral's own names beside one in `all` under the
/// usual ones.
fn wanted(path: &str, all: &[String]) -> bool {
    // The matrices an embedding model's output passes through.
    if let Some((module, file)) = path.split_once('/') {
        return module.ends_with("_Dense") && matches!(file, "config.json" | "model.safetensors");
    }
    let usual = |p: &String| p.ends_with(".safetensors") && !p.starts_with("consolidated");
    !(path.starts_with("consolidated") && all.iter().any(usual))
        && (path.ends_with(".json")
            || path.ends_with(".jinja")
            || path.ends_with(".safetensors")
            || path == "README.md"
            || path == "tokenizer.model"
            || path == "tiktoken.model"
            || path == "merges.txt")
}

/// The models directory: `[orangu-gguf].models` in this run's
/// `orangu-gguf.conf`, else the one `orangu-server` serves from —
/// `[orangu-server].models` in `./orangu-server.conf`, else
/// `~/.orangu/orangu-server.conf`, the same files, in the same order, the
/// server reads.
pub fn models_dir() -> Option<PathBuf> {
    let home = home::home_dir();
    let own = crate::node::config_path()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|text| crate::node::models_of(&text));
    let models = match own {
        Some(models) => models,
        None => {
            let candidates = [
                Some(PathBuf::from("orangu-server.conf")),
                home.as_ref()
                    .map(|h| h.join(".orangu").join("orangu-server.conf")),
            ];
            let conf = candidates.into_iter().flatten().find(|p| p.is_file())?;
            let text = std::fs::read_to_string(conf).ok()?;
            let sections = orangu::config::parse_ini_sections(&text).ok()?;
            sections
                .get("orangu-server")?
                .get("models")?
                .trim()
                .to_string()
        }
    };
    match (models.strip_prefix("~/"), home) {
        (Some(rest), Some(home)) => Some(home.join(rest)),
        _ => Some(PathBuf::from(models)),
    }
}

/// Whether `dir` holds a model's settings: a `config.json`, or the
/// `params.json` of a checkpoint published without one.
fn has_settings(dir: &Path) -> bool {
    ["config.json", "params.json"]
        .iter()
        .any(|name| dir.join(name).is_file())
}

/// `-m`'s argument as a checkpoint, when it is one: a directory holding a
/// `config.json` or `params.json`, or a Hugging Face repository (`owner/name`) — found in
/// the models directory, or downloaded into it, where `orangu-server list`
/// and a later conversion find it again. `None` for anything else, such as
/// a GGUF file.
pub fn locate(model: &Path) -> Result<Option<Checkpoint>> {
    if model.is_dir() {
        if !has_settings(model) {
            return Ok(None);
        }
        // A snapshot directory inside the hub cache is named by its commit;
        // the model's name is the cache folder's.
        let name = model
            .ancestors()
            .filter_map(|a| a.file_name()?.to_str())
            .find_map(|n| {
                n.strip_prefix("models--")
                    .and_then(|r| r.rsplit("--").next())
            })
            .or_else(|| model.file_name()?.to_str())
            .unwrap_or("model")
            .to_string();
        return Ok(Some(Checkpoint {
            dir: model.to_path_buf(),
            name,
        }));
    }
    let Some(spec) = model.to_str() else {
        return Ok(None);
    };
    let is_repo = !model.exists()
        && spec.split('/').count() == 2
        && spec
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "/-_.".contains(c));
    if !is_repo {
        return Ok(None);
    }
    let models = models_dir().ok_or_else(|| {
        anyhow!(
            "{spec} is not a file here, and no models directory is configured to find or \
             download it in ([orangu-server].models in orangu-server.conf)"
        )
    })?;
    let folder = models.join(orangu::model_download::repo_folder_name(spec));
    let existing = std::fs::read_to_string(folder.join("refs").join("main"))
        .ok()
        .map(|commit| folder.join("snapshots").join(commit.trim()))
        .filter(|dir| has_settings(dir));
    let dir = match existing {
        Some(dir) => dir,
        None => {
            println!("downloading {spec} into {}", models.display());
            orangu::model_download::download_repo_files(&models, spec, &wanted, None)?
        }
    };
    Ok(Some(Checkpoint {
        dir,
        name: spec.rsplit('/').next().unwrap_or(spec).to_string(),
    }))
}

/// `config.json`, with a multimodal checkpoint's `text_config` folded over
/// the top level the way the language model reads it; or a `params.json`
/// where there is no `config.json`, under the name its model has here.
fn read_config(dir: &Path) -> Result<Value> {
    let alone = !dir.join("config.json").is_file();
    let path = dir.join(if alone { "params.json" } else { "config.json" });
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let mut config: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    if alone {
        if !nemochonk::is(&config) {
            bail!("{} is not of a model this tool converts", path.display());
        }
        config["architectures"] = serde_json::json!([nemochonk::NAME]);
        return Ok(config);
    }
    if let Some(text_config) = config.get("text_config").cloned()
        && let (Some(top), Some(inner)) = (config.as_object_mut(), text_config.as_object())
    {
        for (k, v) in inner {
            top.insert(k.clone(), v.clone());
        }
    }
    // Kept apart, for a conversion that reads a setting only it carries.
    let generation_path = dir.join("generation_config.json");
    if let Ok(text) = std::fs::read_to_string(&generation_path)
        && let Some(top) = config.as_object_mut()
    {
        let generation: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing {}", generation_path.display()))?;
        top.insert("generation_config".into(), generation);
    }
    Ok(config)
}

/// The conversion for the checkpoint's architecture.
fn plan(config: &Value, weights: &SafeTensorsSet, dir: &Path, mtp: bool) -> Result<Conversion> {
    let hf = config["architectures"][0]
        .as_str()
        .ok_or_else(|| anyhow!("config.json names no architecture"))?;
    let Some((_, written)) = CONVERTED.iter().find(|(class, _)| *class == hf) else {
        bail!("{hf} is not an architecture this tool converts");
    };
    let tables: [&dyn Fn() -> Result<Option<Conversion>>; 21] = [
        &|| llama::plan(hf, config, weights),
        &|| phi::plan(hf, config, weights),
        &|| gemma::plan(hf, config, weights),
        &|| qwen35::plan(hf, config, weights, mtp),
        &|| gemma3::plan(hf, config, weights, dir),
        &|| embeddinggemma::plan(hf, config, weights),
        &|| bailing::plan(hf, config, weights),
        &|| qwen4::plan(hf, config, weights, mtp),
        &|| whisper::plan(hf, config, weights),
        &|| deepseek::plan(hf, config, weights, dir),
        &|| kimi::plan(hf, config, weights),
        &|| qwen3next::plan(hf, config, weights),
        &|| minimax::plan(hf, config, weights),
        &|| glm::plan(hf, config, weights, mtp),
        &|| mistral4::plan(hf, weights, dir),
        &|| nemotron::plan(hf, config, weights),
        &|| nemochonk::plan(hf, config, weights),
        &|| flint::plan(hf, config, weights),
        &|| muse::plan(hf, config, weights),
        &|| inkling::plan(hf, config, weights),
        &|| inkling2::plan(hf, config, weights),
    ];
    for table in tables {
        if let Some(conversion) = table()? {
            if !written.contains(&conversion.architecture) {
                bail!(
                    "{hf} is listed as {written:?}, not {}",
                    conversion.architecture
                );
            }
            return Ok(conversion);
        }
    }
    bail!("{hf} is listed as converted, and no table reads it")
}

/// The license a checkpoint's model card declares in its front matter.
fn card_license(dir: &Path) -> Option<String> {
    let card = std::fs::read_to_string(dir.join("README.md")).ok()?;
    let front = card.strip_prefix("---")?.split("\n---").next()?;
    front.lines().find_map(|line| {
        line.strip_prefix("license:")
            .map(|v| v.trim().trim_matches('"').to_string())
            .filter(|v| !v.is_empty())
    })
}

/// The sampling defaults `generation_config.json` recommends, as the
/// `general.sampling.*` keys a server starts a request from.
fn sampling(dir: &Path) -> Vec<(String, GgufValue)> {
    let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) else {
        return Vec::new();
    };
    let Ok(config) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if let Some(k) = config["top_k"].as_u64() {
        out.push(("general.sampling.top_k".into(), GgufValue::I32(k as i32)));
    }
    if let Some(p) = config["top_p"].as_f64() {
        out.push(("general.sampling.top_p".into(), GgufValue::F32(p as f32)));
    }
    if let Some(t) = config["temperature"].as_f64() {
        out.push(("general.sampling.temp".into(), GgufValue::F32(t as f32)));
    }
    out
}

/// `-m <checkpoint dir>`: writes the checkpoint as one GGUF file.
///
/// Without `-o` the file goes to `<models>/orangu-converted/`, where
/// `orangu-server list` shows it and the server serves it by name.
pub fn run(
    checkpoint: &Checkpoint,
    output: Option<PathBuf>,
    ftype: Ftype,
    matrix: Option<&crate::imatrix::Loaded>,
    mtp: bool,
) -> Result<PathBuf> {
    let started = Instant::now();
    let dir = checkpoint.dir.as_path();
    let config = read_config(dir)?;
    let weights = SafeTensorsSet::open_dir(dir)?;
    let mut conversion = plan(&config, &weights, dir, mtp)?;
    // The order every published conversion has: computed tensors first,
    // then the checkpoint's own order, a stacked tensor where its last
    // source sits. A quantized file is listed block by block instead, the
    // order the mixture's counters run in.
    conversion.tensors.sort_by_cached_key(|m| {
        m.source
            .names()
            .into_iter()
            .filter_map(|n| weights.position(n))
            .max()
            .map(|(shard, name)| (shard + 1, name.to_string()))
            .unwrap_or_default()
    });
    if ftype.is_quantized() {
        quant::sort_for_quantizing(&mut conversion.tensors, |m| m.name.as_str());
    }

    let stem = crate::without_format(&checkpoint.name);
    let file_name = format!("{stem}-{}.gguf", ftype.name());
    let output = match output {
        Some(path) => path,
        None => match models_dir() {
            Some(models) => {
                let dir = models.join("orangu-converted");
                std::fs::create_dir_all(&dir)
                    .with_context(|| format!("creating {}", dir.display()))?;
                dir.join(file_name)
            }
            None => PathBuf::from(file_name),
        },
    };

    let mut metadata: Vec<(String, GgufValue)> = vec![
        (
            "general.architecture".into(),
            GgufValue::String(conversion.architecture.into()),
        ),
        ("general.type".into(), GgufValue::String("model".into())),
        ("general.name".into(), GgufValue::String(stem.clone())),
    ];
    metadata.extend(sampling(dir));
    if let Some(license) = card_license(dir) {
        metadata.push(("general.license".into(), GgufValue::String(license)));
    }
    metadata.extend(conversion.metadata.iter().cloned());
    metadata.push((
        "general.file_type".into(),
        GgufValue::U32(ftype.file_type()),
    ));
    let mut vocab = tokenizer::metadata(dir, &config, conversion.vocab_size, conversion.tokenizer)?;
    for (key, value) in &conversion.tokenizer_overrides {
        tokenizer::set(&mut vocab, key, value.clone());
    }
    if !vocab.iter().any(|(k, _)| k == "tokenizer.chat_template") {
        println!("note: the checkpoint has no chat template, so the file has none");
    }
    metadata.extend(vocab);
    metadata.push(("general.quantization_version".into(), GgufValue::U32(2)));

    let model = quant::Model {
        imatrix: matrix.is_some(),
        ..quant::Model::from_metadata(&metadata)
    };
    // GGUF lists dimensions fastest-first, the reverse of the checkpoint's
    // row-major shape.
    let all_dims = conversion
        .tensors
        .iter()
        .map(|m| {
            let shape = m.shape(&weights)?;
            Ok(shape.iter().rev().map(|&d| d as u64).collect::<Vec<u64>>())
        })
        .collect::<Result<Vec<_>>>()?;
    // The source of a direct conversion is the checkpoint as a 16-bit file
    // would carry it, which is what a tensor the mixture does not quantize
    // keeps.
    let inputs: Vec<quant::Tensor<'_>> = conversion
        .tensors
        .iter()
        .zip(&all_dims)
        .map(|(m, dims)| quant::Tensor {
            name: &m.name,
            dims,
            source: quant::GGML_TYPE_BF16,
        })
        .collect();
    let mut plans = Vec::with_capacity(conversion.tensors.len());
    for ((mapped, dims), plan) in conversion
        .tensors
        .iter()
        .zip(all_dims.iter().cloned())
        .zip(quant::plan_tensors(ftype, &inputs, &model))
    {
        let columns = dims[0] as usize;
        let kept = mapped.source.kept_as(ftype, plan.ggml_type, columns);
        if let Some(from) = plan.fallback_from.filter(|_| kept.is_none()) {
            println!(
                "note: {}: {} does not divide {}, writing {}",
                mapped.name,
                quant::type_name(from),
                dims[0],
                quant::type_name(plan.ggml_type)
            );
        }
        plans.push(TensorPlan {
            name: mapped.name.clone(),
            dims,
            ggml_type: kept.unwrap_or(plan.ggml_type),
        });
    }

    crate::imatrix::settle_head(ftype, &metadata, &mut plans, matrix);
    crate::imatrix::require(ftype, &plans, matrix)?;
    if let Some(matrix) = matrix {
        matrix.apply(&plans, &mut metadata)?;
    }
    println!(
        "source      {} ({}, {} blocks)",
        dir.display(),
        conversion.architecture,
        conversion.layers
    );
    println!("output      {} ({})\n", output.display(), ftype.name());

    let by_name: std::collections::HashMap<&str, &Mapped> = conversion
        .tensors
        .iter()
        .map(|m| (m.name.as_str(), m))
        .collect();
    let written = write::write_streamed(
        &output,
        &metadata,
        &plans,
        |plan| by_name[plan.name.as_str()].weights(&weights, plan.ggml_type),
        &|plan| matrix.and_then(|m| m.for_plan(plan)),
        &|n, total, plan| {
            print!(
                "\r  writing {}/{total} {} as {}    ",
                n + 1,
                plan.name,
                quant::type_name(plan.ggml_type)
            );
            let _ = std::io::Write::flush(&mut std::io::stdout());
        },
    )?;
    println!(
        "\nwrote {} ({} bytes) in {}",
        output.display(),
        written,
        crate::train::format_duration(started.elapsed().as_secs_f64())
    );
    Ok(output)
}

/// What `transform` does to a tensor's shape.
fn reshape(transform: Transform, shape: &mut Vec<usize>) {
    let count: usize = shape.iter().product();
    match transform {
        Transform::Squeeze => shape.retain(|&d| d != 1),
        Transform::Transpose => shape.reverse(),
        Transform::Split(rows) => *shape = vec![rows, count / rows.max(1)],
        Transform::Column => *shape = vec![count, 1],
        Transform::First(n) => *shape = vec![n.min(count)],
        Transform::Conv4d => {
            let kernel = *shape.last().unwrap_or(&1);
            *shape = vec![1, count / kernel.max(1), 1, kernel];
        }
        _ => {}
    }
}

/// A matrix's even rows of `columns` values, then its odd ones.
fn unlaced<T: Copy>(matrix: &[T], columns: usize) -> Vec<T> {
    let half = |first: usize| matrix.chunks(columns).skip(first).step_by(2).flatten();
    half(0).chain(half(1)).copied().collect()
}

/// Applies a [`Transform`] to a tensor's values.
fn apply(transform: Transform, mut values: Vec<f32>, shape: &mut Vec<usize>) -> Vec<f32> {
    match transform {
        Transform::None => values,
        Transform::PermuteRotary { heads } => permute_rotary(&values, shape, heads),
        Transform::AddOne => {
            values.iter_mut().for_each(|v| *v += 1.0);
            values
        }
        Transform::NegExp => {
            // Rounded once, from the exact value.
            values
                .iter_mut()
                .for_each(|v| *v = -(f64::from(*v).exp() as f32));
            values
        }
        Transform::First(n) => {
            values.truncate(n);
            reshape(transform, shape);
            values
        }
        Transform::Scale(by) => {
            values.iter_mut().for_each(|v| *v *= by);
            values
        }
        Transform::Squeeze | Transform::Split(_) | Transform::Column | Transform::Conv4d => {
            reshape(transform, shape);
            values
        }
        Transform::Transpose => {
            let columns = shape.last().copied().unwrap_or(1).max(1);
            reshape(transform, shape);
            (0..columns)
                .flat_map(|c| values[c..].iter().step_by(columns).copied())
                .collect()
        }
        Transform::Flip => {
            let columns = shape.last().copied().unwrap_or(1).max(1);
            values.chunks_mut(columns).for_each(<[f32]>::reverse);
            values
        }
        Transform::Unlace => {
            let columns = shape.last().copied().unwrap_or(1).max(1);
            let rows = shape.iter().rev().nth(1).copied().unwrap_or(1).max(1);
            values
                .chunks(rows * columns)
                .flat_map(|matrix| unlaced(matrix, columns))
                .collect()
        }
        Transform::Exp => {
            // Rounded once, from the exact value.
            values
                .iter_mut()
                .for_each(|v| *v = f64::from(*v).exp() as f32);
            values
        }
        Transform::ExpNeg => {
            values
                .iter_mut()
                .for_each(|v| *v = (-f64::from(*v)).exp() as f32);
            values
        }
        Transform::TileHeads {
            skip,
            groups,
            per_group,
            head_dim,
            columns,
        } => tile_heads(&values, shape, skip, groups, per_group, head_dim, columns),
    }
}

/// [`Transform::TileHeads`]: head `g * per_group + j` of the checkpoint
/// becomes head `j * groups + g`.
fn tile_heads(
    values: &[f32],
    shape: &[usize],
    skip: usize,
    groups: usize,
    per_group: usize,
    head_dim: usize,
    columns: bool,
) -> Vec<f32> {
    let rows = shape.first().copied().unwrap_or(1);
    let width = values.len() / rows.max(1);
    let to = |i: usize| -> usize {
        if i < skip {
            return i;
        }
        let (head, within) = ((i - skip) / head_dim, (i - skip) % head_dim);
        let (g, j) = (head / per_group, head % per_group);
        skip + (j * groups + g) * head_dim + within
    };
    let mut out = vec![0.0f32; values.len()];
    if columns {
        for (row, out_row) in values.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            for (i, &v) in row.iter().enumerate() {
                out_row[to(i)] = v;
            }
        }
    } else {
        for (i, row) in values.chunks_exact(width).enumerate() {
            let t = to(i);
            out[t * width..(t + 1) * width].copy_from_slice(row);
        }
    }
    out
}

/// Within each head's block of rows, row `j * half + i` of the checkpoint
/// becomes row `2 * i + j`: the two halves the rotation pairs are
/// interleaved. A 1-D tensor (a bias) is one value per row.
fn permute_rotary(values: &[f32], shape: &[usize], heads: usize) -> Vec<f32> {
    let rows = shape[0];
    let width = values.len() / rows.max(1);
    let per_head = rows / heads;
    let half = per_head / 2;
    let mut out = vec![0.0f32; values.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let from = h * per_head + j * half + i;
                let to = h * per_head + 2 * i + j;
                out[to * width..(to + 1) * width]
                    .copy_from_slice(&values[from * width..(from + 1) * width]);
            }
        }
    }
    out
}

/// Reads a hyperparameter under the first of several spellings.
pub fn find<'a>(config: &'a Value, keys: &[&str]) -> Option<&'a Value> {
    keys.iter().map(|k| &config[*k]).find(|v| !v.is_null())
}

pub fn find_usize(config: &Value, keys: &[&str]) -> Option<usize> {
    find(config, keys)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
}

pub fn require_usize(config: &Value, keys: &[&str]) -> Result<usize> {
    find_usize(config, keys).ok_or_else(|| anyhow!("config.json has no {}", keys[0]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use orangu::dequantize::GGML_TYPE_MXFP4;

    /// Architectures the server runs that no checkpoint is converted to, and
    /// why.
    const NOT_CONVERTED: &[(&str, &str)] = &[
        (
            "mistral",
            "a second name of llama's block, which is written",
        ),
        ("glm5next", "a second name of glm5-next, which is written"),
        ("dflash", "a draft model, trained for the model it serves"),
    ];

    /// An architecture the server runs is converted, or it is named above:
    /// one added to the server without either fails here.
    #[test]
    fn every_architecture_the_server_runs_is_converted_or_exempt() {
        let written: Vec<&str> = CONVERTED
            .iter()
            .flat_map(|(_, to)| to.iter().copied())
            .collect();
        let served = orangu::engine::loader::supported_architecture_names();
        let media = |name: &str| {
            orangu::model_spec::is_image_architecture(name)
                || orangu::model_spec::is_video_architecture(name)
                || orangu::model_spec::is_audio_architecture(name)
        };
        for name in &served {
            let exempt = NOT_CONVERTED.iter().any(|(n, _)| n == name);
            assert!(
                written.contains(name) || exempt || media(name),
                "{name} is served, and neither converted nor exempt"
            );
            assert!(!(written.contains(name) && exempt), "{name} is both");
        }
        for (name, _) in NOT_CONVERTED {
            assert!(served.contains(name), "{name} is exempt, and not served");
        }
    }

    /// A class that is listed has a table: what stops an empty checkpoint of
    /// it is something missing, not the class.
    #[test]
    fn every_class_listed_has_a_table() {
        let dir = tempfile::tempdir().unwrap();
        let weights = checkpoint(dir.path(), &[("x", &[1])]);
        // A Kimi K3 text model is told from another of its class by a tensor.
        let listed = CONVERTED
            .iter()
            .filter(|(class, _)| *class != "KimiLinearForCausalLM");
        for (class, _) in listed {
            let config = serde_json::json!({"architectures": [class]});
            let error = plan(&config, &weights, dir.path(), true).err();
            let error = format!("{:#}", error.expect(class));
            assert!(!error.contains("no table reads it"), "{class}: {error}");
        }
    }

    /// The manual's table is the one here, row for row, but for a class only a
    /// text model has and one that is refused.
    #[test]
    fn the_manual_lists_the_architectures_converted() {
        use std::collections::BTreeSet;
        let quoted = |cell: &str| -> Vec<String> {
            cell.split('`')
                .skip(1)
                .step_by(2)
                .map(str::to_string)
                .collect()
        };
        let manual = include_str!("../../../../doc/manual/en/47-gguf.md");
        let table = manual.split("Architectures converted:").nth(1).unwrap();
        let table = table.split("Any other is refused").next().unwrap();
        let listed: BTreeSet<(String, String)> = table
            .lines()
            .filter(|l| l.starts_with("| `"))
            .flat_map(|l| {
                let cells: Vec<&str> = l.split('|').collect();
                let to = quoted(cells[2]);
                quoted(cells[1])
                    .into_iter()
                    .flat_map(move |from| to.clone().into_iter().map(move |t| (from.clone(), t)))
            })
            .collect();
        let converted: BTreeSet<(String, String)> = CONVERTED
            .iter()
            .filter(|(class, _)| !["KimiLinearForCausalLM", "Gemma2ForCausalLM"].contains(class))
            .flat_map(|(class, to)| to.iter().map(|t| (class.to_string(), t.to_string())))
            .collect();
        assert_eq!(listed, converted);
    }

    #[test]
    fn packed_floats_move_into_blocks_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let codes: Vec<u8> = (0..64u32).map(|i| (i * 37 % 256) as u8).collect();
        let scales = [127u8, 128, 126, 130];
        let header = serde_json::json!({
            "w": {"dtype": "I8", "shape": [2, 32], "data_offsets": [0, 64]},
            "s": {"dtype": "F8_E8M0", "shape": [2, 2], "data_offsets": [64, 68]},
            "bad": {"dtype": "F8_E8M0", "shape": [4, 1], "data_offsets": [64, 68]},
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(&codes);
        bytes.extend(scales);
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        let set = SafeTensorsSet::open_dir(dir.path()).unwrap();

        let matrix = Fp4::open(&set, "w", "s", GGML_TYPE_MXFP4).unwrap();
        let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0f32];
        let wanted: Vec<f32> = (0..128)
            .map(|i| {
                let code = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
                let sign = if code & 8 == 0 { 1.0 } else { -1.0 };
                let scale = 2f32.powi(i32::from(scales[i / 32]) - 127);
                sign * e2m1[usize::from(code & 7)] * scale
            })
            .collect();
        assert_eq!(matrix.values().unwrap(), wanted);
        assert_eq!(matrix.blocks().len(), row_bytes(GGML_TYPE_MXFP4, 128));
        assert!(Fp4::open(&set, "w", "bad", GGML_TYPE_MXFP4).is_err());
        assert!(Fp4::open(&set, "w", "s", GGML_TYPE_NVFP4).is_err());

        let source = Source::Packed {
            kept: GGML_TYPE_MXFP4,
            matrices: vec![("w".into(), "s".into())],
        };
        let kept = |ftype, planned| source.kept_as(ftype, planned, 256);
        assert_eq!(
            kept(Ftype::Q4KM, quant::GGML_TYPE_Q4_K),
            Some(GGML_TYPE_MXFP4)
        );
        assert_eq!(kept(Ftype::Q4KM, quant::GGML_TYPE_Q3_K), None);
        assert_eq!(kept(Ftype::Bf16, quant::GGML_TYPE_BF16), None);
    }

    /// Four groups of sixteen codes and their scales become one block, with
    /// the same values, and each matrix's own scale is inverted apart.
    #[test]
    fn packed_floats_with_eight_bit_scales_move_into_blocks_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let codes: Vec<u8> = (0..64u32).map(|i| (i * 73 % 256) as u8).collect();
        // E4M3: 1, 1.5, 2 and 0.25, then the same halved and doubled.
        let scales = [0x38u8, 0x3C, 0x40, 0x28, 0x30, 0x34, 0x48, 0x20];
        let values = [1.0, 1.5, 2.0, 0.25, 0.5, 0.75, 4.0, 0.125f32];
        let header = serde_json::json!({
            "w": {"dtype": "U8", "shape": [2, 32], "data_offsets": [0, 64]},
            "s": {"dtype": "F8_E4M3", "shape": [2, 4], "data_offsets": [64, 72]},
            "g": {"dtype": "F32", "shape": [], "data_offsets": [72, 76]},
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(&codes);
        bytes.extend(scales);
        bytes.extend(4f32.to_le_bytes());
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        let set = SafeTensorsSet::open_dir(dir.path()).unwrap();

        let matrix = Fp4::open(&set, "w", "s", GGML_TYPE_NVFP4).unwrap();
        let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0f32];
        let wanted: Vec<f32> = (0..128)
            .map(|i| {
                let code = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
                let sign = if code & 8 == 0 { 1.0 } else { -1.0 };
                sign * e2m1[usize::from(code & 7)] * values[i / 16]
            })
            .collect();
        assert_eq!(matrix.values().unwrap(), wanted);
        assert_eq!(matrix.blocks().len(), row_bytes(GGML_TYPE_NVFP4, 128));
        assert!(Fp4::open(&set, "w", "s", GGML_TYPE_MXFP4).is_err());
        let scale = Source::Reciprocals(vec!["g".into()]);
        assert_eq!(scale.shape(&set).unwrap(), vec![1]);
        assert_eq!(scale.read(&set).unwrap(), vec![0.25]);
    }

    /// A stack of packed matrices reads as its codes times their scales, its
    /// laced rows sorted into two halves, and moves into a file unchanged.
    #[test]
    fn a_packed_stack_is_read_and_moved_with_its_rows_unlaced() {
        let dir = tempfile::tempdir().unwrap();
        let codes: Vec<u8> = (0..256u32).map(|i| (i * 73 % 256) as u8).collect();
        let eights: Vec<u8> = (0..512u32).map(|i| (i * 37 % 127) as u8).collect();
        let scales = [0x38u8, 0x3C, 0x40, 0x28, 0x30, 0x34, 0x48, 0x20].repeat(4);
        let powers: Vec<u8> = (120..136).collect();
        let header = serde_json::json!({
            "w": {"dtype": "U8", "shape": [2, 4, 32], "data_offsets": [0, 256]},
            "s": {"dtype": "F8_E4M3", "shape": [2, 4, 4], "data_offsets": [256, 288]},
            "x": {"dtype": "F8_E4M3", "shape": [2, 4, 64], "data_offsets": [288, 800]},
            "y": {"dtype": "U8", "shape": [2, 4, 2], "data_offsets": [800, 816]},
            "z": {"dtype": "F8_E4M3", "shape": [32], "data_offsets": [256, 288]},
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        for part in [&codes[..], &scales, &eights, &powers] {
            bytes.extend(part);
        }
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        let set = SafeTensorsSet::open_dir(dir.path()).unwrap();
        let e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0f32];
        let each = set.tensor("z").unwrap().0;
        let four: Vec<f32> = (0..512)
            .map(|i| {
                let code = (codes[i / 2] >> (4 * (i % 2))) & 0xF;
                let sign = if code & 8 == 0 { 1.0 } else { -1.0 };
                sign * e2m1[usize::from(code & 7)] * each[i / 16]
            })
            .collect();
        let eight: Vec<f32> = set
            .bytes("x")
            .unwrap()
            .to_vec()
            .iter()
            .zip(0..)
            .map(|(&b, i): (_, usize)| {
                let (exponent, mantissa) = (i32::from(b >> 3) & 15, f32::from(b & 7) / 8.0);
                let value = if exponent == 0 {
                    mantissa * 2f32.powi(-6)
                } else {
                    (1.0 + mantissa) * 2f32.powi(exponent - 7)
                };
                value * 2f32.powi(i32::from(powers[i / 32]) - 127)
            })
            .collect();
        for (kept, name, scales, wanted) in [
            (GGML_TYPE_NVFP4, "w", "s", four),
            (GGML_TYPE_MXFP8, "x", "y", eight),
        ] {
            for laced in [false, true] {
                let source = Source::PackedStack {
                    kept,
                    name: name.into(),
                    scales: scales.into(),
                    laced,
                };
                let mut shape = source.shape(&set).unwrap();
                assert_eq!(shape, [2, 4, 64]);
                let wanted = if laced {
                    apply(Transform::Unlace, wanted.clone(), &mut shape)
                } else {
                    wanted.clone()
                };
                assert_eq!(source.read(&set).unwrap(), wanted);
                assert_eq!(
                    source
                        .kept_as(Ftype::Q4KM, quant::GGML_TYPE_Q8_0, 64)
                        .is_some(),
                    kept == GGML_TYPE_NVFP4
                );
                let stack = PackedStack::open(&set, name, scales, kept).unwrap();
                let bytes = orangu::dequantize::tensor_byte_size(kept, 4 * 64).unwrap();
                assert_eq!(stack.blocks(1, laced).len() as u64, bytes as u64);
            }
        }
        let wrong = |n, s, kept| PackedStack::open(&set, n, s, kept).is_err();
        assert!(wrong("w", "y", GGML_TYPE_NVFP4) && wrong("x", "y", GGML_TYPE_NVFP4));
    }

    /// Each run of rows comes from every head before the next run starts.
    #[test]
    fn parts_of_a_fused_projection_keep_their_heads_in_a_row() {
        let dir = tempfile::tempdir().unwrap();
        let header = serde_json::json!({
            "w": {"dtype": "F32", "shape": [8, 1], "data_offsets": [0, 32]},
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend((0..8).flat_map(|v| (v as f32).to_le_bytes()));
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        let set = SafeTensorsSet::open_dir(dir.path()).unwrap();
        let part = |parts: &[(usize, usize)]| Source::HeadParts {
            name: "w".into(),
            heads: 2,
            parts: parts.to_vec(),
        };
        let two = part(&[(0, 1), (1, 2)]);
        assert_eq!(two.shape(&set).unwrap(), vec![6, 1]);
        assert_eq!(two.read(&set).unwrap(), vec![0.0, 4.0, 1.0, 2.0, 5.0, 6.0]);
        assert_eq!(part(&[(3, 1)]).read(&set).unwrap(), vec![3.0, 7.0]);
        assert!(part(&[(3, 2)]).shape(&set).is_err());
    }

    #[test]
    fn a_second_copy_of_the_weights_is_fetched_only_when_it_is_the_only_one() {
        let list = |names: &[&str]| names.iter().map(|n| n.to_string()).collect::<Vec<_>>();
        let both = list(&[
            "model-1-of-1.safetensors",
            "consolidated-1-of-1.safetensors",
        ]);
        assert!(wanted("model-1-of-1.safetensors", &both));
        assert!(!wanted("consolidated-1-of-1.safetensors", &both));
        let one = list(&["consolidated-1-of-1.safetensors", "params.json"]);
        assert!(wanted("consolidated-1-of-1.safetensors", &one));
        assert!(wanted("params.json", &one));
        assert!(!wanted("onnx/model.safetensors", &one));
    }

    #[test]
    fn the_rotary_permutation_interleaves_each_heads_halves() {
        // Two heads of four rows, one column: [a0 a1 b0 b1] per head
        // becomes [a0 b0 a1 b1].
        let values: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let out = permute_rotary(&values, &[8, 1], 2);
        assert_eq!(out, vec![0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
        // Whole rows move together.
        let wide: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let out = permute_rotary(&wide, &[4, 2], 1);
        assert_eq!(out, vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 6.0, 7.0]);
    }

    #[test]
    fn value_heads_are_tiled_in_rows_after_the_skipped_ones_or_in_columns() {
        // Two key heads serving two value heads each, one row a head, after
        // one skipped row: [s g0v0 g0v1 g1v0 g1v1] becomes
        // [s g0v0 g1v0 g0v1 g1v1].
        let tile = |skip, columns| Transform::TileHeads {
            skip,
            groups: 2,
            per_group: 2,
            head_dim: 1,
            columns,
        };
        let mut shape = vec![5];
        let rows = apply(tile(1, false), vec![9.0, 0.0, 1.0, 2.0, 3.0], &mut shape);
        assert_eq!(rows, vec![9.0, 0.0, 2.0, 1.0, 3.0]);
        // Columns move within every row.
        let mut shape = vec![2, 4];
        let values: Vec<f32> = (0..8).map(|v| v as f32).collect();
        let cols = apply(tile(0, true), values, &mut shape);
        assert_eq!(cols, vec![0.0, 2.0, 1.0, 3.0, 4.0, 6.0, 5.0, 7.0]);
    }

    #[test]
    fn the_value_transforms_squeeze_and_compute() {
        let mut shape = vec![3, 1, 2];
        let out = apply(Transform::Squeeze, vec![0.0; 6], &mut shape);
        assert_eq!((out.len(), shape), (6, vec![3, 2]));
        let mut shape = vec![2];
        let out = apply(Transform::NegExp, vec![0.0, 1.0], &mut shape);
        let six = || (0..6).map(|v| v as f32).collect::<Vec<_>>();
        let mut turned = vec![2, 3];
        assert_eq!(
            apply(Transform::Transpose, six(), &mut turned),
            [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
        );
        assert_eq!(turned, [3, 2]);
        assert_eq!(
            apply(Transform::Flip, six(), &mut vec![2, 3]),
            [2.0, 1.0, 0.0, 5.0, 4.0, 3.0]
        );
        assert_eq!(out, vec![-1.0, -std::f32::consts::E]);
        let out = apply(Transform::AddOne, vec![0.5, -1.0], &mut shape);
        assert_eq!(out, vec![1.5, 0.0]);
    }

    #[test]
    fn half_takes_the_gate_or_the_up_rows_of_every_expert() {
        let dir = tempfile::tempdir().unwrap();
        // Two experts of four rows by one column: rows 0-1 gate, 2-3 up.
        let values: Vec<u8> = (0..8).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let header = r#"{"e":{"dtype":"F32","shape":[2,4,1],"data_offsets":[0,32]}}"#.to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(values);
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        let weights = SafeTensorsSet::open_dir(dir.path()).unwrap();
        let gate = Source::Half {
            name: "e".into(),
            second: false,
        };
        let up = Source::Half {
            name: "e".into(),
            second: true,
        };
        assert_eq!(gate.shape(&weights).unwrap(), vec![2, 2, 1]);
        assert_eq!(gate.read(&weights).unwrap(), vec![0.0, 1.0, 4.0, 5.0]);
        assert_eq!(up.read(&weights).unwrap(), vec![2.0, 3.0, 6.0, 7.0]);
        let stack = Source::Stack(vec!["e".into(), "e".into()]);
        assert_eq!(stack.shape(&weights).unwrap(), vec![2, 2, 4, 1]);
    }

    /// A checkpoint of F32 tensors, each `(name, shape)` filled with
    /// `0, 1, 2, …`.
    fn checkpoint(dir: &Path, tensors: &[(&str, &[usize])]) -> SafeTensorsSet {
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape) in tensors {
            let count: usize = shape.iter().product();
            let begin = data.len();
            data.extend((0..count).flat_map(|v| (v as f32).to_le_bytes()));
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [begin, data.len()]}),
            );
        }
        let header = Value::Object(header).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(data);
        std::fs::write(dir.join("m.safetensors"), bytes).unwrap();
        SafeTensorsSet::open_dir(dir).unwrap()
    }

    #[test]
    fn per_head_rows_split_a_fused_pair_and_rows_concatenate_shards() {
        let dir = tempfile::tempdir().unwrap();
        // Two heads of three rows (one key row, two value rows) by two
        // columns; and two shards of rows.
        let weights = checkpoint(
            dir.path(),
            &[("kv", &[6, 2]), ("s0", &[2, 3]), ("s1", &[1, 3])],
        );
        let key = Source::HeadRows {
            name: "kv".into(),
            heads: 2,
            offset: 0,
            count: 1,
            transpose: true,
        };
        assert_eq!(key.shape(&weights).unwrap(), vec![2, 2, 1]);
        assert_eq!(key.read(&weights).unwrap(), vec![0.0, 1.0, 6.0, 7.0]);
        let value = Source::HeadRows {
            name: "kv".into(),
            heads: 2,
            offset: 1,
            count: 2,
            transpose: false,
        };
        assert_eq!(value.shape(&weights).unwrap(), vec![2, 2, 2]);
        assert_eq!(
            value.read(&weights).unwrap(),
            vec![2.0, 3.0, 4.0, 5.0, 8.0, 9.0, 10.0, 11.0]
        );
        // Two rows of every head, transposed: each column's rows in turn.
        let both = Source::HeadRows {
            name: "kv".into(),
            heads: 2,
            offset: 1,
            count: 2,
            transpose: true,
        };
        assert_eq!(
            both.read(&weights).unwrap(),
            vec![2.0, 4.0, 3.0, 5.0, 8.0, 10.0, 9.0, 11.0]
        );
        let columns = Source::Columns(vec!["kv".into(), "kv".into()]);
        assert_eq!(columns.shape(&weights).unwrap(), vec![6, 4]);
        assert_eq!(
            columns.read(&weights).unwrap()[..8],
            [0.0, 1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 3.0]
        );
        assert!(
            Source::Columns(vec!["kv".into(), "s0".into()])
                .shape(&weights)
                .is_err()
        );
        let rows = Source::Rows(vec!["s0".into(), "s1".into()]);
        assert_eq!(rows.shape(&weights).unwrap(), vec![3, 3]);
        assert_eq!(
            rows.read(&weights).unwrap(),
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 1.0, 2.0]
        );
    }

    #[test]
    fn a_rate_is_written_as_a_column_and_a_kernel_four_dimensional() {
        let mut shape = vec![3];
        let values = apply(Transform::Exp, vec![0.0, 1.0, -1.0], &mut shape);
        assert_eq!(values[0], 1.0);
        assert!((values[1] - std::f32::consts::E).abs() < 1e-6);
        apply(Transform::Column, values, &mut shape);
        assert_eq!(shape, vec![3, 1]);
        let mut shape = vec![8, 1, 4];
        apply(Transform::Conv4d, vec![0.0; 32], &mut shape);
        assert_eq!(shape, vec![1, 8, 1, 4]);
    }

    #[test]
    fn a_tensor_written_in_blocks_of_rows_is_the_tensor_written_whole() {
        let dir = tempfile::tempdir().unwrap();
        let plan = vec![TensorPlan {
            name: "t.weight".into(),
            dims: vec![256, 4],
            ggml_type: orangu::quantize::GGML_TYPE_Q4_K,
        }];
        let values: Vec<f32> = (0..1024)
            .map(|v| ((v * 7 % 29) as f32 - 14.0) * 0.01)
            .collect();
        let whole = dir.path().join("whole.gguf");
        let blocks = dir.path().join("blocks.gguf");
        write::write(&whole, &[], &plan, |_| Ok(values.clone()), &|_, _, _| {}).unwrap();
        let rows: Vec<Vec<f32>> = values.chunks(512).map(<[f32]>::to_vec).collect();
        write::write_streamed(
            &blocks,
            &[],
            &plan,
            |_| {
                Ok(write::Weights::Rows(Box::new(
                    rows.clone().into_iter().map(Ok),
                )))
            },
            &|_| None,
            &|_, _, _| {},
        )
        .unwrap();
        assert_eq!(
            std::fs::read(&whole).unwrap(),
            std::fs::read(&blocks).unwrap()
        );
        // A block that is not whole rows is refused.
        let ragged = write::write_streamed(
            &blocks,
            &[],
            &plan,
            |_| {
                Ok(write::Weights::Rows(Box::new(std::iter::once(Ok(vec![
                    0.0;
                    100
                ])))))
            },
            &|_| None,
            &|_, _, _| {},
        );
        assert!(ragged.is_err());
    }

    #[test]
    fn the_card_license_is_read_from_the_front_matter() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("README.md"),
            "---\nlibrary_name: transformers\nlicense: apache-2.0\n---\n# Model\nlicense: no\n",
        )
        .unwrap();
        assert_eq!(card_license(dir.path()).as_deref(), Some("apache-2.0"));
    }

    /// A checkpoint of one full-attention block and a head, of the parts the
    /// two hybrids map differently: every tensor two by two.
    fn hybrid_with_a_head(hf: &str, root: &str, extra: &[&str]) -> (Value, SafeTensorsSet) {
        let config = serde_json::json!({
            "architectures": [hf], "num_hidden_layers": 1, "hidden_size": 2,
            "num_attention_heads": 1, "vocab_size": 2, "full_attention_interval": 1,
            "linear_num_key_heads": 1, "linear_num_value_heads": 1,
            "linear_key_head_dim": 1, "linear_value_head_dim": 1,
            "linear_conv_kernel_dim": 4, "max_position_embeddings": 8, "rope_theta": 10000.0,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 2,
            "shared_expert_intermediate_size": 2, "hc_count": 2, "hc_lowrank": 1,
            "indexer_n_heads": 1, "indexer_head_dim": 1, "indexer_budget": 4,
            "indexer_compress_ratio": 2, "tie_word_embeddings": true
        });
        let mut names = vec!["model.embed_tokens.weight".to_string()];
        names.extend(extra.iter().map(|n| n.replace("{mtp}", root)));
        for block in ["model.layers.0".to_string(), format!("{root}.layers.0")] {
            names.push(format!("{block}.self_attn.q_proj.weight"));
            names.push(format!("{block}.mlp.gate.weight"));
            for p in ["gate", "up", "down"] {
                for e in 0..2 {
                    names.push(format!("{block}.mlp.experts.{e}.{p}_proj.weight"));
                }
            }
            if hf.starts_with("Qwen4") {
                for at in ["attn_hyper_connection", "mlp_hyper_connection"] {
                    names.extend(MIXER_PARTS.map(|m| format!("{block}.{at}.{m}")));
                    names.push(format!("{block}.{at}.block_inject_weight.weight"));
                }
                for part in ["index_qk_proj", "q_layernorm", "k_layernorm"] {
                    names.push(format!("{block}.self_attn.indexer.{part}.weight"));
                }
            }
        }
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (i, name) in names.iter().enumerate() {
            let at = data.len();
            for v in 0..4 {
                data.extend(((10 * i + v) as f32).to_le_bytes());
            }
            let entry =
                serde_json::json!({"dtype": "F32", "shape": [2, 2], "data_offsets": [at, at + 16]});
            header.insert(name.clone(), entry);
        }
        let header = Value::Object(header).to_string();
        let dir = tempfile::tempdir().unwrap();
        let bytes = [
            &(header.len() as u64).to_le_bytes()[..],
            header.as_bytes(),
            &data,
        ]
        .concat();
        std::fs::write(dir.path().join("m.safetensors"), bytes).unwrap();
        (config, SafeTensorsSet::open_dir(dir.path()).unwrap())
    }

    const MIXER_PARTS: [&str; 3] = [
        "hc_norm.weight",
        "input_mix_weight_down.weight",
        "input_mix_weight_up.weight",
    ];

    /// Both hybrids' heads become the file's last block, under either root a
    /// checkpoint keeps them, and are left out whole when asked.
    #[test]
    fn a_head_is_the_last_block_or_left_out() {
        let qwen4 = [
            "{mtp}.fc_embedding.weight",
            "{mtp}.fc_hidden.weight",
            "{mtp}.hyper_connection_mixer.hc_norm.weight",
            "{mtp}.hyper_connection_mixer.input_mix_weight_down.weight",
            "{mtp}.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.hyper_connection_mixer.hc_norm.weight",
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
        ];
        let qwen35 = ["{mtp}.fc.weight", "{mtp}.norm.weight", "model.norm.weight"];
        let norms = [
            "{mtp}.pre_fc_norm_embedding.weight",
            "{mtp}.pre_fc_norm_hidden.weight",
        ];
        for (hf, arch, own, end) in [
            ("Qwen4ExpForCausalLM", "qwen4exp", &qwen4[..], "hc_head_up"),
            (
                "Qwen3_5MoeForCausalLM",
                "qwen35moe",
                &qwen35[..],
                "shared_head_norm",
            ),
        ] {
            for root in ["mtp", "model.mtp"] {
                let extra: Vec<&str> = own.iter().chain(&norms).copied().collect();
                let (config, weights) = hybrid_with_a_head(hf, root, &extra);
                let number = |c: &Conversion, key: &str| {
                    let key = format!("{arch}.{key}");
                    let value = c.metadata.iter().find(|(k, _)| *k == key);
                    value.and_then(|(_, v)| v.as_u64())
                };
                let with = plan(&config, &weights, Path::new(""), true).unwrap();
                assert_eq!(with.layers, 2);
                assert_eq!(number(&with, "block_count"), Some(2));
                assert_eq!(number(&with, "nextn_predict_layers"), Some(1));
                for name in [
                    "attn_q",
                    "ffn_gate_exps",
                    "nextn.enorm",
                    "nextn.hnorm",
                    "nextn.eh_proj",
                    &format!("nextn.{end}"),
                ] {
                    let name = format!("blk.1.{name}.weight");
                    assert!(with.tensors.iter().any(|t| t.name == name), "{name}");
                }
                let without = plan(&config, &weights, Path::new(""), false).unwrap();
                assert_eq!(number(&without, "block_count"), Some(1));
                assert_eq!(number(&without, "nextn_predict_layers"), None);
                let names = |c: &Conversion| -> Vec<String> {
                    let names = c.tensors.iter().map(|t| t.name.clone());
                    names.filter(|n| !n.starts_with("blk.1.")).collect()
                };
                assert_eq!(names(&without).len(), without.tensors.len());
                assert_eq!(names(&with), names(&without));
            }
        }
        // The state's projection and the embedding's are one, side by side.
        let extra: Vec<&str> = qwen4.iter().chain(&norms).copied().collect();
        let (config, weights) = hybrid_with_a_head("Qwen4ExpForCausalLM", "mtp", &extra);
        let with = plan(&config, &weights, Path::new(""), true).unwrap();
        let find = |n: &str| with.tensors.iter().find(|t| t.name == n).unwrap();
        let joined = find("blk.1.nextn.eh_proj.weight");
        assert_eq!(joined.shape(&weights).unwrap(), [2, 4]);
        // `fc_embedding` is the second tensor of the file, `fc_hidden` the third.
        assert_eq!(
            joined.values(&weights).unwrap(),
            [10.0, 11.0, 20.0, 21.0, 12.0, 13.0, 22.0, 23.0]
        );
    }
}
