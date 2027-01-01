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

//! LoRA (`lora`): a pair of low-rank matrices beside each adapted
//! projection, trained while the model's own weights stay as they are.
//!
//! The model reads its weights from the file it starts from and runs every
//! adapted one as `W + s · B · A` without forming the sum ([`crate::frozen`]).
//! The pairs are the parameters such a model trains, so a step, a checkpoint
//! and a node of the channel treat them as they do any model's.
//!
//! The adapted projections are attention's, the delta rule's, and every
//! expert's, routed and shared, or the dense feed-forward's, of the model's
//! own blocks, and the output head where it is a tensor of its own; the
//! multi-token-prediction block is not adapted.
//!
//! The pairs are written as a `peft` directory, by the module names of the
//! checkpoint a model of this architecture converts from. The delta rule's
//! value heads are regrouped by that conversion, and so are the rows of
//! Llama's query and key, so their pairs are written in the checkpoint's
//! order, as `orangu-server` reads them.

use crate::aligned::Aligned;
use crate::model::TensorSpec;
use crate::model4::{Arch, Config};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

const WEIGHTS: &str = "adapter_model.safetensors";
const CONFIG: &str = "adapter_config.json";

/// The manifest's `lora`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    /// The pairs' inner width.
    #[serde(default = "default_rank")]
    pub rank: usize,
    /// The scale is `alpha / rank`.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
}

fn default_rank() -> usize {
    16
}

fn default_alpha() -> f32 {
    32.0
}

/// How a projection's rows differ from the checkpoint's: the delta rule's
/// value heads lie in another order after the query and key rows, from the
/// first row, or along the columns; and a rotation of neighbours has the two
/// halves of each of its heads interleaved.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Heads {
    AfterQk,
    Rows,
    Columns,
    Interleaved(usize),
}

/// One adapted projection, and where its pair lies among the pairs.
#[derive(Debug, Clone)]
struct Adapter {
    /// The `peft` module.
    module: String,
    in_dim: usize,
    out_dim: usize,
    /// `A`, `[rank, in]`, then `B`, `[out, rank]`.
    at: usize,
    heads: Option<Heads>,
}

pub struct Lora {
    pub settings: Settings,
    adapters: Vec<Adapter>,
    /// The pairs as tensors, one after another.
    pub specs: Vec<TensorSpec>,
    /// The model's adapted tensors: where the pairs of each start.
    tensors: Vec<(String, usize)>,
    scale: f32,
    /// The delta rule's key heads, value heads and their width.
    delta: (usize, usize, usize),
}

/// The `peft` module of a block's tensor, and how its value heads lie.
fn module_of(suffix: &str) -> Option<(&'static str, Option<Heads>)> {
    Some(match suffix {
        "attn_q.weight" => ("self_attn.q_proj", None),
        "attn_k.weight" => ("self_attn.k_proj", None),
        "attn_v.weight" => ("self_attn.v_proj", None),
        "attn_output.weight" => ("self_attn.o_proj", None),
        "attn_qkv.weight" => ("linear_attn.in_proj_qkv", Some(Heads::AfterQk)),
        "attn_gate.weight" => ("linear_attn.in_proj_z", Some(Heads::Rows)),
        "ssm_out.weight" => ("linear_attn.out_proj", Some(Heads::Columns)),
        "ffn_gate_shexp.weight" => ("mlp.shared_expert.gate_proj", None),
        "ffn_up_shexp.weight" => ("mlp.shared_expert.up_proj", None),
        "ffn_down_shexp.weight" => ("mlp.shared_expert.down_proj", None),
        "ffn_gate.weight" => ("mlp.gate_proj", None),
        "ffn_up.weight" => ("mlp.up_proj", None),
        "ffn_down.weight" => ("mlp.down_proj", None),
        "ffn_gate_exps.weight" => ("gate_proj", None),
        "ffn_up_exps.weight" => ("up_proj", None),
        "ffn_down_exps.weight" => ("down_proj", None),
        _ => return None,
    })
}

/// Whether pairs may be beside a block's tensor.
pub fn adapts(suffix: &str) -> bool {
    module_of(suffix).is_some()
}

impl Lora {
    /// Pairs for every projection of `cfg`'s blocks, whose tensors are
    /// `specs`.
    pub fn new(cfg: &Config, specs: &[TensorSpec], settings: &Settings) -> Result<Self> {
        ensure!(settings.rank > 0, "a LoRA's rank has to be positive");
        let rank = settings.rank;
        let mut adapters = Vec::new();
        let mut pair_specs: Vec<TensorSpec> = Vec::new();
        let mut tensors = Vec::new();
        let mut at = 0;
        let mut push = |module: String, dims: &[u64], heads| {
            let (in_dim, out_dim) = (dims[0] as usize, dims[1] as usize);
            pair_specs.push(TensorSpec {
                name: format!("{module}.lora_A.weight"),
                offset: at,
                dims: vec![in_dim as u64, rank as u64],
            });
            pair_specs.push(TensorSpec {
                name: format!("{module}.lora_B.weight"),
                offset: at + rank * in_dim,
                dims: vec![rank as u64, out_dim as u64],
            });
            adapters.push(Adapter {
                module,
                in_dim,
                out_dim,
                at,
                heads,
            });
            at += rank * (in_dim + out_dim);
            at - rank * (in_dim + out_dim)
        };
        for spec in specs {
            if spec.name == "output.weight" {
                let first = push("base_model.model.lm_head".to_string(), &spec.dims, None);
                tensors.push((spec.name.clone(), first));
                continue;
            }
            let Some(rest) = spec.name.strip_prefix("blk.") else {
                continue;
            };
            let Some((layer, suffix)) = rest.split_once('.') else {
                continue;
            };
            let Ok(layer) = layer.parse::<usize>() else {
                continue;
            };
            if layer >= cfg.layers {
                continue;
            }
            let Some((module, heads)) = module_of(suffix) else {
                continue;
            };
            let heads = match (cfg.arch, suffix) {
                (Arch::Llama, "attn_q.weight") => Some(Heads::Interleaved(cfg.heads)),
                (Arch::Llama, "attn_k.weight") => Some(Heads::Interleaved(cfg.kv_heads)),
                _ => heads,
            };
            let prefix = format!("base_model.model.model.layers.{layer}");
            let module = |e: usize| match spec.dims.len() {
                3 => format!("{prefix}.mlp.experts.{e}.{module}"),
                _ => format!("{prefix}.{module}"),
            };
            let first = push(module(0), &spec.dims, heads);
            for e in 1..spec.dims.get(2).map_or(1, |&n| n as usize) {
                push(module(e), &spec.dims, heads);
            }
            tensors.push((spec.name.clone(), first));
        }
        ensure!(!adapters.is_empty(), "the model has no projection to adapt");
        Ok(Lora {
            settings: settings.clone(),
            adapters,
            specs: pair_specs,
            tensors,
            scale: settings.alpha / rank as f32,
            delta: (cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_dim),
        })
    }

    /// The pairs a run starts from: `A` drawn from `seed` and `B` zero, so
    /// the model starts as it is.
    pub fn draw(&self, seed: u64) -> Result<Aligned> {
        let mut params = Aligned::state(self.len(), Aligned::zeros)?;
        let mut rng = crate::model::Rng::new(seed ^ 0x4c6f_5241);
        for a in &self.adapters {
            // Kaiming-uniform, as `peft` draws `A`.
            let bound = 1.0 / (a.in_dim as f32).sqrt();
            for v in &mut params[a.at..a.at + self.settings.rank * a.in_dim] {
                *v = (2.0 * rng.next_f32() - 1.0) * bound;
            }
        }
        Ok(params)
    }

    /// Parameters the pairs hold.
    pub fn len(&self) -> usize {
        self.specs.last().map_or(0, |s| s.offset + s.len())
    }

    /// What `B · A` is scaled by.
    pub fn scale(&self) -> f32 {
        self.scale
    }

    /// Where the pairs of the model's tensor `name` start, and how long each
    /// is: one, or one per expert.
    pub fn pairs_of(&self, name: &str) -> Option<(usize, usize)> {
        let &(_, at) = self.tensors.iter().find(|(n, _)| n == name)?;
        let i = self.adapters.partition_point(|a| a.at < at);
        let a = &self.adapters[i];
        Some((at, self.settings.rank * (a.in_dim + a.out_dim)))
    }

    /// Writes the pairs as a `peft` directory: `adapter_model.safetensors`
    /// and `adapter_config.json`.
    pub fn save(&self, params: &[f32], dir: &Path) -> Result<()> {
        let rank = self.settings.rank;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for a in &self.adapters {
            let (i, o) = (a.in_dim, a.out_dim);
            let mut pa = params[a.at..a.at + rank * i].to_vec();
            let mut pb = params[a.at + rank * i..a.at + rank * (i + o)].to_vec();
            match a.heads {
                Some(Heads::AfterQk) => {
                    let (k, _, d) = self.delta;
                    pb = self.untile(pb, 1, o * rank, 2 * k * d * rank, d * rank);
                }
                Some(Heads::Rows) => {
                    let (_, _, d) = self.delta;
                    pb = self.untile(pb, 1, o * rank, 0, d * rank);
                }
                Some(Heads::Columns) => {
                    let (_, _, d) = self.delta;
                    pa = self.untile(pa, rank, i, 0, d);
                }
                Some(Heads::Interleaved(heads)) => pb = halves(&pb, rank, o / heads),
                None => {}
            }
            tensors.push((format!("{}.lora_A.weight", a.module), vec![rank, i], pa));
            tensors.push((format!("{}.lora_B.weight", a.module), vec![o, rank], pb));
        }
        let mut modules: Vec<&str> = self
            .adapters
            .iter()
            .map(|a| a.module.rsplit('.').next().unwrap_or(&a.module))
            .collect();
        modules.sort_unstable();
        modules.dedup();
        let config = serde_json::json!({
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": rank,
            "lora_alpha": self.settings.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": modules,
        });
        save_adapter(dir, &tensors, &config)
    }

    /// The value heads of `values` (`rows` rows of `width`, heads `unit`
    /// long from `skip`) back in the checkpoint's order: head `j · groups +
    /// g` of the file is head `g · per_group + j` of the checkpoint.
    fn untile(
        &self,
        values: Vec<f32>,
        rows: usize,
        width: usize,
        skip: usize,
        unit: usize,
    ) -> Vec<f32> {
        let (key, value, _) = self.delta;
        if key == value {
            return values;
        }
        let per = value / key;
        let mut out = values.clone();
        for row in 0..rows {
            for h in 0..value {
                let file = (h % per) * key + h / per;
                let from = row * width + skip + file * unit;
                let to = row * width + skip + h * unit;
                out[to..to + unit].copy_from_slice(&values[from..from + unit]);
            }
        }
        out
    }
}

/// Finish both writes before replacing either destination, like a training
/// checkpoint. Each rename replaces one complete file; the two renames are
/// separate operations.
fn save_adapter(
    dir: &Path,
    tensors: &[(String, Vec<usize>, Vec<f32>)],
    config: &serde_json::Value,
) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let weights = dir.join(WEIGHTS);
    let config_path = dir.join(CONFIG);
    // Refuse protected destinations before replacing either half of the adapter.
    for path in [&weights, &config_path] {
        match fs::metadata(path) {
            Ok(metadata) => ensure!(
                !metadata.permissions().readonly(),
                "cannot replace read-only LoRA export file {}",
                path.display()
            ),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(err).with_context(|| format!("checking {}", path.display()));
            }
        }
    }
    let temporary_weights = weights.with_extension("tmp");
    let temporary_config = config_path.with_extension("tmp");
    write_safetensors(&temporary_weights, tensors)?;
    fs::write(&temporary_config, serde_json::to_string_pretty(config)?)
        .with_context(|| format!("writing {}", temporary_config.display()))?;
    fs::rename(&temporary_weights, &weights)
        .with_context(|| format!("renaming {} into place", temporary_weights.display()))?;
    fs::rename(&temporary_config, &config_path)
        .with_context(|| format!("renaming {} into place", temporary_config.display()))?;
    Ok(())
}

/// The rows of `values`, `width` long and `per_head` to a head, with the
/// interleaved halves of each head one after the other: the inverse of what
/// a conversion does.
fn halves(values: &[f32], width: usize, per_head: usize) -> Vec<f32> {
    let half = per_head / 2;
    let mut out = vec![0.0; values.len()];
    for (head, out) in values
        .chunks(per_head * width)
        .zip(out.chunks_mut(per_head * width))
    {
        for (row, values) in head.chunks(width).enumerate() {
            let to = row % 2 * half + row / 2;
            out[to * width..(to + 1) * width].copy_from_slice(values);
        }
    }
    out
}

/// A safetensors file of `f32` tensors.
fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut at = 0usize;
    for (name, shape, values) in tensors {
        let end = at + values.len() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header)?;
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut out = Vec::with_capacity(8 + text.len() + at);
    out.extend_from_slice(&(text.len() as u64).to_le_bytes());
    out.extend_from_slice(text.as_bytes());
    for (_, _, values) in tensors {
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frozen::{Beside, kept_in_file, transpose};
    use crate::jobs::ModelRef;
    use crate::model::{Rng, matmul, matmul_add_dx};
    use crate::model4::tests::{every_plain, every_tiny, tiny_of};
    use crate::model4::{Layout, Model};
    use crate::moments::Moments;
    use crate::train::{Network, Optimizer};
    use orangu::quantize::{GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_Q8_0};

    const TOKENS: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    const TARGETS: [u32; 10] = [1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

    /// A file of `cfg`'s model, its large weights as `ggml_type`, and the
    /// model beside it, its pairs' `B` not zero.
    fn beside(cfg: &Config, ggml_type: u32) -> (tempfile::TempDir, Model) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.gguf");
        crate::init::tests::write_as(
            &Model::new(cfg.clone(), 11),
            &path,
            &|name| {
                if kept_in_file(name) {
                    ggml_type
                } else {
                    GGML_TYPE_F32
                }
            },
            None,
        );
        let cfg = Config {
            beside: Some(Beside {
                file: ModelRef::of(&path).unwrap(),
                lora: Settings {
                    rank: 2,
                    alpha: 4.0,
                },
            }),
            ..cfg.clone()
        };
        let mut model = Model::adapted(cfg, 3).unwrap();
        let mut rng = Rng::new(9);
        for v in model.parts().0.iter_mut() {
            *v += 0.3 * (2.0 * rng.next_f32() - 1.0);
        }
        (dir, model)
    }

    /// The same model with every weight in memory, the pairs added in.
    fn merged(model: &Model) -> Model {
        let cfg = Config {
            beside: None,
            ..model.cfg.clone()
        };
        let layout = Layout::new(&cfg);
        let mut params = Aligned::zeros(layout.total);
        for (spec, (name, _)) in layout.specs.iter().zip(model.file_specs()) {
            let out = &mut params[spec.offset..spec.offset + spec.len()];
            out.copy_from_slice(&model.file_values(&name).unwrap());
            if spec.name.ends_with("ssm_a_log") {
                out.iter_mut().for_each(|v| *v = (-*v).ln());
            }
        }
        Model::assemble(cfg, params).unwrap()
    }

    /// A model wide enough for a type of 32-wide blocks. Every token takes
    /// every expert, so the loss has no jump where a choice changes.
    fn wide() -> Config {
        Config {
            experts_used: tiny_of(Arch::Qwen35Moe).experts,
            hidden: 64,
            expert_ffn: 32,
            shared_ffn: 32,
            head_dim: 16,
            ssm_dim: 16,
            ..tiny_of(Arch::Qwen35Moe)
        }
    }

    fn gradient(model: &Model) -> Aligned {
        let mut grads = Aligned::zeros(model.gradient_len());
        model.forward_backward(&TOKENS, &TARGETS, Some(&mut grads));
        grads
    }

    /// The pairs' gradients against central differences, on the largest
    /// entries of attention's, the delta rule's and an expert's pairs.
    #[test]
    fn pair_gradients_match_finite_differences() {
        for (cfg, ggml_type) in every_tiny()
            .chain(every_plain())
            .flat_map(|cfg| [(cfg.clone(), GGML_TYPE_F32), (cfg, GGML_TYPE_BF16)])
            .chain([(wide(), GGML_TYPE_Q8_0)])
        {
            let (_dir, mut model) = beside(&cfg, ggml_type);
            let analytic = gradient(&model);
            // The indexer's own loss trains the indexer alone.
            let loss = |model: &Model| {
                let l = model.forward_backward(&TOKENS, &TARGETS, None);
                (l.ce + l.aux + l.weighted_head()) as f64
            };
            let mut checked = 0;
            for spec in model.frozen.as_ref().unwrap().lora.specs.clone() {
                let wanted = [
                    "q_proj",
                    "in_proj_qkv",
                    "out_proj",
                    "experts.1.up_proj",
                    "mlp.down_proj",
                ];
                if !wanted.iter().any(|w| spec.name.contains(w))
                    || !spec.name.contains("layers.0.") && !spec.name.contains("layers.3.")
                {
                    continue;
                }
                let range = spec.offset..spec.offset + spec.len();
                let at = range
                    .clone()
                    .max_by(|&a, &b| analytic[a].abs().total_cmp(&analytic[b].abs()))
                    .unwrap();
                let h = 1e-3f32;
                let keep = model.params[at];
                model.params[at] = keep + h;
                let up = loss(&model);
                model.params[at] = keep - h;
                let down = loss(&model);
                model.params[at] = keep;
                let numeric = ((up - down) / (2.0 * h as f64)) as f32;
                let a = analytic[at];
                let noise = f32::EPSILON * (up.abs() as f32).max(1.0) / h;
                assert!(
                    (a - numeric).abs() <= noise + 1e-2 * a.abs(),
                    "{} {}: analytic {a}, numeric {numeric}",
                    cfg.arch.name(),
                    spec.name
                );
                checked += 1;
            }
            assert!(checked >= 4, "{checked}");
        }
    }

    /// The pairs' gradients are what the gradient `dW` of the whole weight
    /// gives, `dA = s · Bᵀ · dW` and `dB = s · dW · Aᵀ`, whatever type the
    /// file has the weight in.
    #[test]
    fn pair_gradients_are_the_whole_weights() {
        for (cfg, ggml_type) in every_tiny()
            .chain(every_plain())
            .flat_map(|cfg| [(cfg.clone(), GGML_TYPE_F32), (cfg, GGML_TYPE_BF16)])
            .chain([(wide(), GGML_TYPE_Q8_0)])
        {
            let (_dir, model) = beside(&cfg, ggml_type);
            let ours = gradient(&model);
            let whole = merged(&model);
            let of_whole = gradient(&whole);
            let lora = &model.frozen.as_ref().unwrap().lora;
            let rank = lora.settings.rank;
            let mut compared = 0;
            for spec in &whole.layout.specs {
                let Some((at, size)) = lora.pairs_of(&spec.name) else {
                    continue;
                };
                let (i, o) = (spec.dims[0] as usize, spec.dims[1] as usize);
                for e in 0..spec.len() / (i * o) {
                    let from = spec.offset + e * i * o;
                    let dw = &of_whole[from..from + i * o];
                    let range = at + e * size..at + (e + 1) * size;
                    let (a, b) = model.params[range.clone()].split_at(rank * i);
                    let mut wanted = vec![0.0f32; size];
                    let (da, db) = wanted.split_at_mut(rank * i);
                    matmul_add_dx(da, &transpose(b, o, rank), dw, rank, i, o);
                    matmul(db, dw, a, o, i, rank);
                    wanted.iter_mut().for_each(|v| *v *= lora.scale());
                    let largest = wanted.iter().fold(0.0f32, |m, v| m.max(v.abs()));
                    for (a, b) in ours[range].iter().zip(&wanted) {
                        assert!(
                            (a - b).abs() <= 1e-3 * largest + 1e-7,
                            "{} {} {e}: {a} and {b}, the largest {largest}",
                            cfg.arch.name(),
                            spec.name
                        );
                    }
                    compared += 1;
                }
            }
            assert_eq!(compared, lora.adapters.len());
        }
    }

    /// A run stopped after two steps and carried on from its checkpoint ends
    /// with the pairs of one that was not, bit for bit, and neither writes
    /// into the file they are trained beside.
    #[test]
    fn a_resumed_run_ends_where_an_unbroken_one_does() {
        for (cfg, ggml_type) in [
            (tiny_of(Arch::Qwen4Exp), GGML_TYPE_BF16),
            (wide(), GGML_TYPE_Q8_0),
            (tiny_of(Arch::Llama), GGML_TYPE_BF16),
            (tiny_of(Arch::Qwen3Moe), GGML_TYPE_BF16),
        ] {
            for kept in [Moments::F32, Moments::Bf16] {
                let (dir, start) = beside(&cfg, ggml_type);
                let base = dir.path().join("base.gguf");
                let before = std::fs::read(&base).unwrap();
                let cfg = start.cfg.clone();
                let step = |model: &mut Model, optimizer: &mut Optimizer| {
                    let grads = gradient(model);
                    let (params, specs) = model.parts();
                    let grads = &grads[..params.len()];
                    optimizer.apply(params, grads, specs, 1e-3, 0.0, 1.0);
                };
                let mut whole = start;
                let mut optimizer = Optimizer::create(whole.params().len(), kept).unwrap();
                let checkpoint = dir.path().join("run.ckpt");
                for at in 0..4 {
                    if at == 2 {
                        let cursor = crate::windows::Windows::new(
                            1,
                            32,
                            crate::windows::Mix::new([(0..1000, 1.0)]),
                        )
                        .cursor();
                        crate::train::save(&checkpoint, &whole, &optimizer, 2, cursor).unwrap();
                    }
                    step(&mut whole, &mut optimizer);
                }
                let (mut resumed, mut optimizer, at) =
                    crate::train::load::<Model>(&checkpoint, &cfg, kept).unwrap();
                assert_eq!(at, 2);
                assert_ne!(resumed.params(), whole.params());
                for _ in at..4 {
                    step(&mut resumed, &mut optimizer);
                }
                let bits =
                    |m: &Model| -> Vec<u32> { m.params().iter().map(|v| v.to_bits()).collect() };
                assert!(bits(&resumed) == bits(&whole));
                assert!(std::fs::read(&base).unwrap() == before);

                // Other pairs, or pairs beside another file, are not these.
                let mut other = cfg.clone();
                other.beside.as_mut().unwrap().lora.rank = 3;
                assert!(crate::train::load::<Model>(&checkpoint, &other, kept).is_err());
                let mut other = cfg.clone();
                other.beside.as_mut().unwrap().file.digest[0] ^= 1;
                assert!(crate::train::load::<Model>(&checkpoint, &other, kept).is_err());
                let other = Config {
                    beside: None,
                    ..cfg.clone()
                };
                assert!(crate::train::load::<Model>(&checkpoint, &other, kept).is_err());
            }
        }
    }

    fn export_fixture(dir: &Path, value: f32, alpha: f32) -> Result<()> {
        let tensors = vec![
            ("test.lora_A.weight".into(), vec![1, 2], vec![value; 2]),
            ("test.lora_B.weight".into(), vec![2, 1], vec![value; 2]),
        ];
        save_adapter(
            dir,
            &tensors,
            &serde_json::json!({"r": 1, "lora_alpha": alpha}),
        )
    }

    #[test]
    fn failed_staging_preserves_both_files_and_allows_a_retry() {
        for temporary in ["adapter_model.tmp", "adapter_config.tmp"] {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("lora");
            export_fixture(&dir, 1.0, 2.0).unwrap();
            let weights = dir.join(WEIGHTS);
            let config = dir.join(CONFIG);
            let before_weights = fs::read(&weights).unwrap();
            let before_config = fs::read(&config).unwrap();
            let extra = dir.join("README.md");
            fs::write(&extra, b"keep me").unwrap();
            // A directory makes either temporary-file write fail on every platform.
            let blocked = dir.join(temporary);
            fs::create_dir(&blocked).unwrap();
            let error = export_fixture(&dir, 5.0, 8.0).unwrap_err();
            assert!(error.to_string().contains("writing"), "{error:#}");
            assert_eq!(fs::read(&weights).unwrap(), before_weights);
            assert_eq!(fs::read(&config).unwrap(), before_config);
            fs::remove_dir(blocked).unwrap();
            export_fixture(&dir, 5.0, 8.0).unwrap();
            assert_ne!(fs::read(&weights).unwrap(), before_weights);
            let published: serde_json::Value =
                serde_json::from_slice(&fs::read(config).unwrap()).unwrap();
            assert_eq!(published["lora_alpha"], 8.0);
            assert_eq!(fs::read(extra).unwrap(), b"keep me");
            assert!(!dir.join("adapter_model.tmp").exists());
            assert!(!dir.join("adapter_config.tmp").exists());
        }
    }

    #[test]
    fn failed_first_staging_publishes_neither_file() {
        for temporary in ["adapter_model.tmp", "adapter_config.tmp"] {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("lora");
            fs::create_dir(&dir).unwrap();
            fs::create_dir(dir.join(temporary)).unwrap();
            assert!(export_fixture(&dir, 1.0, 2.0).is_err());
            assert!(!dir.join(WEIGHTS).exists());
            assert!(!dir.join(CONFIG).exists());
        }
    }

    #[test]
    fn read_only_destinations_preserve_both_files_and_allow_a_retry() {
        for name in [WEIGHTS, CONFIG] {
            let root = tempfile::tempdir().unwrap();
            let dir = root.path().join("lora");
            export_fixture(&dir, 1.0, 2.0).unwrap();
            let weights = dir.join(WEIGHTS);
            let config = dir.join(CONFIG);
            let before_weights = fs::read(&weights).unwrap();
            let before_config = fs::read(&config).unwrap();
            let protected = dir.join(name);
            let permissions = fs::metadata(&protected).unwrap().permissions();
            let mut read_only = permissions.clone();
            read_only.set_readonly(true);
            fs::set_permissions(&protected, read_only).unwrap();

            let result = export_fixture(&dir, 5.0, 8.0);
            let after_weights = fs::read(&weights);
            let after_config = fs::read(&config);
            let still_read_only =
                fs::metadata(&protected).map(|meta| meta.permissions().readonly());
            // Restore before asserting so Windows can clean up even on failure.
            fs::set_permissions(&protected, permissions).unwrap();

            let error = result.unwrap_err();
            assert!(error.to_string().contains("read-only"), "{error:#}");
            assert_eq!(after_weights.unwrap(), before_weights);
            assert_eq!(after_config.unwrap(), before_config);
            assert!(still_read_only.unwrap());
            assert!(!dir.join("adapter_model.tmp").exists());
            assert!(!dir.join("adapter_config.tmp").exists());

            export_fixture(&dir, 5.0, 8.0).unwrap();
            let published: serde_json::Value =
                serde_json::from_slice(&fs::read(config).unwrap()).unwrap();
            assert_eq!(published["lora_alpha"], 8.0);
            let weights = fs::read(weights).unwrap();
            assert_eq!(
                &weights[weights.len() - 16..],
                &[5.0_f32.to_le_bytes(); 4].concat()
            );
        }
    }

    /// The pairs, written as `peft` and merged by the server into the model
    /// they were trained beside, give the trainer's logits.
    #[test]
    fn the_server_merges_what_was_trained() {
        for cfg in every_tiny().chain(every_plain()) {
            let (dir, model) = beside(&cfg, GGML_TYPE_F32);
            let path = dir.path().join("base.gguf");
            let adapter = dir.path().join("adapter");
            let lora = &model.frozen.as_ref().unwrap().lora;
            lora.save(model.params(), &adapter).unwrap();

            let mut loaded = orangu::engine::loader::LoadedModel::open(&path).unwrap();
            let pairs = orangu::engine::text_lora::TextLora::open(
                &adapter.join("adapter_model.safetensors"),
                &loaded.config,
            )
            .unwrap();
            assert_eq!(pairs.len(), lora.adapters.len());
            pairs.merge(&mut loaded, None).unwrap();
            let backend: std::sync::Arc<dyn orangu::engine::backend::Backend> =
                std::sync::Arc::new(orangu::engine::backend::CpuBackend);
            let served = orangu::engine::build::model(&loaded, &backend).unwrap();
            let mut cache = served.new_kv_cache(64);
            let theirs = served
                .forward_all_logits(&mut cache, &TOKENS, 0, 0)
                .unwrap();
            let ours = model.logits(&TOKENS);
            let before = Model::new(cfg.clone(), 11).logits(&TOKENS);
            let v = cfg.vocab;
            // The pairs change the answer, and the server gives the changed
            // one; so does the merged model this tool writes.
            assert!(ours.iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-2));
            let written = merged(&model).logits(&TOKENS);
            for (i, row) in theirs.iter().enumerate() {
                for ((a, b), c) in row
                    .iter()
                    .zip(&ours[i * v..(i + 1) * v])
                    .zip(&written[i * v..(i + 1) * v])
                {
                    assert!(
                        (a - b).abs() < 1e-3 * (1.0 + b.abs())
                            && (c - b).abs() < 1e-3 * (1.0 + b.abs()),
                        "{} position {i}: server {a}, trainer {b}, merged {c}",
                        cfg.arch.name()
                    );
                }
            }
        }
    }
}
