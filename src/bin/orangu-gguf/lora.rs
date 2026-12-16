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

//! LoRA (`lora`): a pair of low-rank matrices beside each adapted
//! projection, trained while the model's own weights stay as they are.
//!
//! The model is run with every adapted weight at `W + s · B · A`, so its
//! backward gives the gradient `dW` of that sum, and the pair's follow from
//! it: `dA = s · Bᵀ · dW` and `dB = s · dW · Aᵀ`. Only the pairs are stepped,
//! and the change of `s · B · A` is added into the weights after each step.
//! The adapted projections are attention's, the delta rule's, and every
//! expert's, routed and shared, of the model's own blocks, and the output
//! head; the multi-token-prediction block is not adapted.
//!
//! The pairs are written as a `peft` directory, by the module names of the
//! checkpoint a model of this architecture converts from. The delta rule's
//! value heads are regrouped by that conversion, so its pairs are written in
//! the checkpoint's order, as `orangu-server` reads them.

use crate::aligned::Aligned;
use crate::model::{TensorSpec, matmul, matmul_add_dx};
use crate::model4::Config;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::Path;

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

/// How a delta-rule projection's value heads lie: after the query and key
/// rows, from the first row, or along the columns.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Heads {
    AfterQk,
    Rows,
    Columns,
}

/// One adapted projection: where its weight lies in the model's flat
/// buffer, and its pair in the adapter's.
#[derive(Debug, Clone)]
struct Adapter {
    /// The `peft` module.
    module: String,
    weight: usize,
    in_dim: usize,
    out_dim: usize,
    /// `A`, `[rank, in]`, then `B`, `[out, rank]`.
    at: usize,
    heads: Option<Heads>,
}

pub struct Lora {
    pub settings: Settings,
    adapters: Vec<Adapter>,
    /// Every pair, one after another.
    pub params: Aligned,
    /// The pairs as tensors, for the optimizer.
    pub specs: Vec<TensorSpec>,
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
        "ffn_gate_exps.weight" => ("gate_proj", None),
        "ffn_up_exps.weight" => ("up_proj", None),
        "ffn_down_exps.weight" => ("down_proj", None),
        _ => return None,
    })
}

impl Lora {
    /// Pairs for every projection of `cfg`'s blocks, `A` drawn from `seed`
    /// and `B` zero, so the model starts as it is.
    pub fn new(cfg: &Config, specs: &[TensorSpec], settings: &Settings, seed: u64) -> Result<Self> {
        ensure!(settings.rank > 0, "a LoRA's rank has to be positive");
        let rank = settings.rank;
        let mut adapters = Vec::new();
        let mut pair_specs = Vec::new();
        let mut at = 0;
        let mut push = |module: String, weight: usize, dims: &[u64], heads| {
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
                weight,
                in_dim,
                out_dim,
                at,
                heads,
            });
            at += rank * (in_dim + out_dim);
        };
        for spec in specs {
            if spec.name == "output.weight" {
                push(
                    "base_model.model.lm_head".to_string(),
                    spec.offset,
                    &spec.dims,
                    None,
                );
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
            let prefix = format!("base_model.model.model.layers.{layer}");
            if spec.dims.len() == 3 {
                let each = (spec.dims[0] * spec.dims[1]) as usize;
                for e in 0..spec.dims[2] as usize {
                    push(
                        format!("{prefix}.mlp.experts.{e}.{module}"),
                        spec.offset + e * each,
                        &spec.dims,
                        heads,
                    );
                }
            } else {
                push(format!("{prefix}.{module}"), spec.offset, &spec.dims, heads);
            }
        }
        ensure!(!adapters.is_empty(), "the model has no projection to adapt");
        let mut params = Aligned::zeros(at);
        let mut rng = crate::model::Rng::new(seed ^ 0x4c6f_5241);
        for a in &adapters {
            // Kaiming-uniform, as `peft` draws `A`.
            let bound = 1.0 / (a.in_dim as f32).sqrt();
            for v in &mut params[a.at..a.at + rank * a.in_dim] {
                *v = (2.0 * rng.next_f32() - 1.0) * bound;
            }
        }
        Ok(Lora {
            settings: settings.clone(),
            adapters,
            params,
            specs: pair_specs,
            scale: settings.alpha / rank as f32,
            delta: (cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_dim),
        })
    }

    /// Parameters the pairs hold.
    pub fn len(&self) -> usize {
        self.params.len()
    }

    /// Each pair's gradient from the model's: `dA = s · Bᵀ · dW` and
    /// `dB = s · dW · Aᵀ`.
    pub fn gradient(&self, model: &[f32]) -> Aligned {
        let rank = self.settings.rank;
        let mut out = Aligned::zeros(self.params.len());
        let parts = split(
            &mut out,
            self.adapters
                .iter()
                .map(|a| (a.at, rank * (a.in_dim + a.out_dim))),
        );
        parts
            .into_par_iter()
            .zip(self.adapters.par_iter())
            .for_each(|(part, a)| {
                let (i, o) = (a.in_dim, a.out_dim);
                let dw = &model[a.weight..a.weight + o * i];
                let pa = &self.params[a.at..a.at + rank * i];
                let pb = &self.params[a.at + rank * i..a.at + rank * (i + o)];
                let (da, db) = part.split_at_mut(rank * i);
                let bt = transpose(pb, o, rank);
                matmul_add_dx(da, &bt, dw, rank, i, o);
                matmul(db, dw, pa, o, i, rank);
                for v in part.iter_mut() {
                    *v *= self.scale;
                }
            });
        out
    }

    /// Adds `s · B · A` of the pairs as they are into `weights`, times
    /// `sign`: `-1` before a step and `1` after it moves the weights by the
    /// step's change.
    pub fn fold(&self, weights: &mut [f32], sign: f32) {
        let rank = self.settings.rank;
        let mut order: Vec<&Adapter> = self.adapters.iter().collect();
        order.sort_by_key(|a| a.weight);
        let parts = split(
            weights,
            order.iter().map(|a| (a.weight, a.in_dim * a.out_dim)),
        );
        parts.into_par_iter().zip(order).for_each(|(w, a)| {
            let (i, o) = (a.in_dim, a.out_dim);
            let pa = &self.params[a.at..a.at + rank * i];
            let pb: Vec<f32> = self.params[a.at + rank * i..a.at + rank * (i + o)]
                .iter()
                .map(|v| v * self.scale * sign)
                .collect();
            matmul_add_dx(w, &pb, pa, o, i, rank);
        });
    }

    /// Writes the pairs as a `peft` directory: `adapter_model.safetensors`
    /// and `adapter_config.json`.
    pub fn save(&self, dir: &Path) -> Result<()> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let rank = self.settings.rank;
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        for a in &self.adapters {
            let (i, o) = (a.in_dim, a.out_dim);
            let mut pa = self.params[a.at..a.at + rank * i].to_vec();
            let mut pb = self.params[a.at + rank * i..a.at + rank * (i + o)].to_vec();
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
                None => {}
            }
            tensors.push((format!("{}.lora_A.weight", a.module), vec![rank, i], pa));
            tensors.push((format!("{}.lora_B.weight", a.module), vec![o, rank], pb));
        }
        write_safetensors(&dir.join("adapter_model.safetensors"), &tensors)?;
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
        std::fs::write(
            dir.join("adapter_config.json"),
            serde_json::to_string_pretty(&config)?,
        )
        .with_context(|| format!("writing {}", dir.display()))?;
        Ok(())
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

fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; m.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = m[r * cols + c];
        }
    }
    out
}

/// The disjoint ranges `(start, len)` of `buffer`, ascending, as slices.
fn split(mut buffer: &mut [f32], ranges: impl Iterator<Item = (usize, usize)>) -> Vec<&mut [f32]> {
    let mut out = Vec::new();
    let mut consumed = 0;
    for (start, len) in ranges {
        let rest = std::mem::take(&mut buffer);
        let (_, rest) = rest.split_at_mut(start - consumed);
        let (part, rest) = rest.split_at_mut(len);
        out.push(part);
        buffer = rest;
        consumed = start + len;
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
    use crate::model4::Model;
    use crate::model4::tests::every_tiny;

    const TOKENS: [u32; 10] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
    const TARGETS: [u32; 10] = [1, 4, 1, 5, 9, 2, 6, 5, 3, 5];

    /// A model with pairs whose `B` is not zero, folded in.
    fn adapted(cfg: crate::model4::Config) -> (Model, Lora, Aligned) {
        let mut model = Model::new(cfg.clone(), 11);
        let settings = Settings {
            rank: 2,
            alpha: 4.0,
        };
        let mut lora = Lora::new(&cfg, &model.layout.specs, &settings, 3).unwrap();
        let mut rng = crate::model::Rng::new(9);
        for v in lora.params.iter_mut() {
            *v += 0.3 * (2.0 * rng.next_f32() - 1.0);
        }
        let base = model.params.clone();
        lora.fold(&mut model.params, 1.0);
        (model, lora, base)
    }

    fn loss(model: &mut Model, lora: &Lora, base: &Aligned) -> f64 {
        model.params.copy_from_slice(base);
        lora.fold(&mut model.params, 1.0);
        // The indexer's own loss trains the indexer alone.
        let l = model.forward_backward(&TOKENS, &TARGETS, None);
        (l.ce + l.aux + l.weighted_head()) as f64
    }

    /// The pairs' gradients against central differences, on the largest
    /// entries of attention's, the delta rule's and an expert's pairs.
    #[test]
    fn pair_gradients_match_finite_differences() {
        for cfg in every_tiny() {
            let (mut model, mut lora, base) = adapted(cfg.clone());
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&TOKENS, &TARGETS, Some(&mut grads));
            let analytic = lora.gradient(&grads);
            let mut checked = 0;
            for spec in lora.specs.clone() {
                let wanted = ["q_proj", "in_proj_qkv", "out_proj", "experts.1.up_proj"];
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
                let keep = lora.params[at];
                lora.params[at] = keep + h;
                let up = loss(&mut model, &lora, &base);
                lora.params[at] = keep - h;
                let down = loss(&mut model, &lora, &base);
                lora.params[at] = keep;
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

    /// The pairs, written as `peft` and merged by the server into the model
    /// they were trained beside, give the trainer's logits.
    #[test]
    fn the_server_merges_what_was_trained() {
        for cfg in every_tiny() {
            let (model, lora, base) = adapted(cfg.clone());
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("base.gguf");
            let mut plain = Model::new(cfg.clone(), 11);
            plain.params.copy_from_slice(&base);
            crate::init::tests::write(&plain, &path, orangu::quantize::GGML_TYPE_F32, None);
            let adapter = dir.path().join("adapter");
            lora.save(&adapter).unwrap();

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
            let before = plain.logits(&TOKENS);
            let v = cfg.vocab;
            // The pairs change the answer, and the server gives the changed one.
            assert!(ours.iter().zip(&before).any(|(a, b)| (a - b).abs() > 1e-2));
            for (i, row) in theirs.iter().enumerate() {
                for (a, b) in row.iter().zip(&ours[i * v..(i + 1) * v]) {
                    assert!(
                        (a - b).abs() < 1e-3 * (1.0 + b.abs()),
                        "{} position {i}: server {a}, trainer {b}",
                        cfg.arch.name()
                    );
                }
            }
        }
    }
}
