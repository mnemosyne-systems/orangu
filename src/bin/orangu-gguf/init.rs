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

//! Training that starts from a model file (`init`): its shape from its
//! metadata, its weights from its tensors at whatever type they are stored
//! in, and its tokenizer. The file has to be of an architecture trained or
//! adapted here and hold exactly the tensors that shape takes.

use crate::model4::{Arch, Config, Model, Plain, PleConfig};
use crate::shards::Source;
use crate::train::Network;
use crate::{aligned::Aligned, pack::Encode};
use anyhow::{Context, Result, bail, ensure};
use orangu::engine::tokenizer::Tokenizer;
use orangu::gguf::{GgufFile, GgufValue};
use std::path::{Path, PathBuf};

/// The learning rate a run from a file takes unless the manifest sets one:
/// low enough to move trained weights without undoing them.
pub const LEARNING_RATE: f32 = 2e-5;

/// A model file to start from.
pub struct Init {
    pub path: PathBuf,
    pub cfg: Config,
    file: GgufFile,
}

impl Init {
    pub fn open(path: &Path) -> Result<Self> {
        let file = GgufFile::open(path)?;
        let cfg = config_of(&file).with_context(|| format!("starting from {}", path.display()))?;
        check_tensors(&file, &cfg).with_context(|| format!("starting from {}", path.display()))?;
        Ok(Init {
            path: path.to_path_buf(),
            cfg,
            file,
        })
    }

    fn value(&self, key: &str) -> Option<&GgufValue> {
        value(&self.file, key)
    }

    /// The size the file gives its model as, or its parameter count.
    pub fn label(&self) -> String {
        match self.value("general.size_label") {
            Some(GgufValue::String(s)) if !s.is_empty() => s.clone(),
            _ => format!("{:.2}B", self.cfg.counts().total as f64 / 1e9),
        }
    }

    pub fn tokenizer(&self) -> Result<FileTokenizer> {
        let tokenizer = Tokenizer::from_gguf(&self.file)
            .with_context(|| format!("the tokenizer of {}", self.path.display()))?;
        let eos = self
            .value("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .context("the file names no end-of-text token")? as u32;
        ensure!(
            tokenizer.vocab_size() <= self.cfg.vocab,
            "the tokenizer has {} tokens and the model {}",
            tokenizer.vocab_size(),
            self.cfg.vocab
        );
        Ok(FileTokenizer {
            tokenizer,
            eos,
            vocab: self.cfg.vocab,
        })
    }

    /// The file's `tokenizer.*` keys, chat template among them, as they are.
    pub fn tokenizer_metadata(&self) -> Vec<(String, GgufValue)> {
        self.file
            .metadata
            .iter()
            .filter(|(k, _)| k.starts_with("tokenizer."))
            .cloned()
            .collect()
    }

    /// The file's keys of its architecture, as they are.
    pub fn architecture_metadata(&self) -> Vec<(String, GgufValue)> {
        let prefix = format!("{}.", self.cfg.arch.name());
        let keys = self.file.metadata.iter();
        keys.filter(|(k, _)| k.starts_with(&prefix))
            .cloned()
            .collect()
    }

    /// The file's chat template, if it has one.
    pub fn chat_template(&self) -> Option<String> {
        match self.value("tokenizer.chat_template") {
            Some(GgufValue::String(t)) if !t.is_empty() => Some(t.clone()),
            _ => None,
        }
    }

    /// The id of the file's `tokenizer.ggml.<key>_token_id`.
    pub fn token_id(&self, key: &str) -> Option<u32> {
        self.value(&format!("tokenizer.ggml.{key}_token_id"))
            .and_then(GgufValue::as_u64)
            .map(|v| v as u32)
    }

    /// What tells this tokenizer from another, for streams packed with it.
    pub fn stamp(&self) -> String {
        use std::hash::{Hash, Hasher};
        let mut hasher = rustc_hash::FxHasher::default();
        for (k, v) in self.tokenizer_metadata() {
            if k == "tokenizer.chat_template" {
                continue;
            }
            k.hash(&mut hasher);
            v.display(usize::MAX).hash(&mut hasher);
        }
        format!("{:016x}", hasher.finish())
    }

    /// The model with the file's weights, in `f32`, whatever type they are
    /// stored at.
    pub fn load(&self) -> Result<Model> {
        let layout = crate::model4::Layout::new(&self.cfg);
        let mut params = Aligned::state(layout.total, Aligned::zeros)?;
        let source = Source::open(&self.path)?;
        for spec in &layout.specs {
            let out = &mut params[spec.offset..spec.offset + spec.len()];
            read_into(&source, &spec.name, out)?;
        }
        Model::assemble(self.cfg.clone(), params)
    }
}

/// The trained tensor `trained` from a model file, in `f32`.
pub fn read_into(source: &Source, trained: &str, out: &mut [f32]) -> Result<()> {
    let (name, decay) = file_name(trained);
    let values = source
        .index_of(&name)
        .with_context(|| format!("no {name}"))
        .and_then(|i| source.values(i, true))
        .with_context(|| format!("reading {name} from {}", source.paths[0].display()))?;
    ensure!(
        values.len() == out.len(),
        "{name} holds {} values",
        values.len()
    );
    if decay {
        // `ssm_a = −exp(A_log)`, so a decay rate that is not negative has no
        // logarithm to train.
        for (o, &a) in out.iter_mut().zip(&values) {
            ensure!(a < 0.0, "{name} holds {a}, and has to be negative");
            *o = (-a).ln();
        }
    } else {
        out.copy_from_slice(&values);
    }
    Ok(())
}

/// A trained name as the file has it: `ssm_a_log` is written as `ssm_a`.
fn file_name(trained: &str) -> (String, bool) {
    match trained.strip_suffix("ssm_a_log") {
        Some(prefix) => (format!("{prefix}ssm_a"), true),
        None => (trained.to_string(), false),
    }
}

/// A model file's tokenizer, for packing a corpus.
pub struct FileTokenizer {
    tokenizer: Tokenizer,
    eos: u32,
    vocab: usize,
}

impl Encode for FileTokenizer {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode_literal(text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids)
    }
    fn eos(&self) -> u32 {
        self.eos
    }
    fn id_width(&self) -> usize {
        if self.vocab <= 1 << 16 { 2 } else { 4 }
    }
}

impl FileTokenizer {
    pub fn len(&self) -> usize {
        self.vocab
    }

    /// Text a template wrote: what spells a special token is that token.
    pub fn encode_markup(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text, false)
    }

    /// How token `id` is spelled, or nothing.
    pub fn spelling(&self, id: Option<u32>) -> String {
        id.and_then(|id| self.tokenizer.token_text(id))
            .unwrap_or_default()
            .to_string()
    }
}

fn value<'a>(file: &'a GgufFile, key: &str) -> Option<&'a GgufValue> {
    file.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn float(v: &GgufValue) -> Option<f32> {
    match v {
        GgufValue::F32(x) => Some(*x),
        GgufValue::F64(x) => Some(*x as f32),
        other => other.as_u64().map(|x| x as f32),
    }
}

fn integers(v: &GgufValue) -> Option<Vec<i64>> {
    let GgufValue::Array(items) = v else {
        return None;
    };
    items
        .iter()
        .map(|item| match item {
            GgufValue::I32(x) => Some(*x as i64),
            GgufValue::I64(x) => Some(*x),
            other => other.as_u64().map(|x| x as i64),
        })
        .collect()
}

/// The shape the file's metadata describes. What only training uses (the
/// load-balancing and indexer weights, the delta rule's chunk) takes the
/// values a run from scratch would.
fn config_of(file: &GgufFile) -> Result<Config> {
    let name = match value(file, "general.architecture") {
        Some(GgufValue::String(s)) => s.clone(),
        _ => bail!("the file names no architecture"),
    };
    let Some(arch) = Arch::of_file(&name) else {
        bail!(
            "{name} is not trained here — one of: {}, or with \"lora\" {}",
            Arch::ALL.map(Arch::name).join(", "),
            Arch::ADAPTED.map(Arch::name).join(", ")
        );
    };
    if arch.only_adapted() {
        return plain_config_of(file, arch);
    }
    let key = |k: &str| format!("{name}.{k}");
    let int = |k: &str| -> Result<usize> {
        value(file, &key(k))
            .and_then(GgufValue::as_u64)
            .map(|v| v as usize)
            .with_context(|| format!("the file has no {}", key(k)))
    };
    let real = |k: &str| -> Result<f32> {
        value(file, &key(k))
            .and_then(float)
            .with_context(|| format!("the file has no {}", key(k)))
    };
    let mtp = int("nextn_predict_layers").unwrap_or(0);
    ensure!(mtp <= 1, "{mtp} prediction heads; one is trained here");
    let blocks = int("block_count")?;
    let vocab = match value(file, &key("vocab_size")).and_then(GgufValue::as_u64) {
        Some(v) => v as usize,
        None => file
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1))
            .map(|&v| v as usize)
            .context("the file has no vocabulary size and no token_embd.weight")?,
    };
    let ple = match value(file, &key("ple.layers")).and_then(integers) {
        None => None,
        Some(layers) => {
            ensure!(
                layers.len() == 1,
                "n-gram embeddings on {} blocks",
                layers.len()
            );
            let list = |k: &str| -> Result<Vec<u64>> {
                Ok(value(file, &key(k))
                    .and_then(integers)
                    .with_context(|| format!("the file has no {}", key(k)))?
                    .into_iter()
                    .map(|v| v as u64)
                    .collect())
            };
            Some(PleConfig {
                layer: layers[0] as usize,
                ngram: int("ple.ngram_size")?,
                heads_per_ngram: int("ple.heads_per_ngram")?,
                kernel: int("ple.conv_kernel")?,
                eos: int("ple.eos_token_id")? as u32,
                multipliers: list("ple.layer_multipliers")?,
                sizes: list("ple.head_vocab_sizes")?,
            })
        }
    };
    let streams = arch == Arch::Qwen4Exp;
    let ratio = if streams {
        value(file, &key("attention.compress_ratios"))
            .and_then(integers)
            .and_then(|r| r.into_iter().find(|&v| v > 0))
            .context("the file has no attention.compress_ratios")? as usize
    } else {
        0
    };
    let opt = |k: &str| if streams { int(k) } else { Ok(0) };
    Ok(Config {
        arch,
        vocab,
        hidden: int("embedding_length")?,
        experts: int("expert_count")?,
        experts_used: int("expert_used_count")?,
        expert_ffn: int("expert_feed_forward_length")?,
        shared_ffn: int("expert_shared_feed_forward_length")?,
        aux_coef: 0.001,
        layers: blocks - mtp,
        heads: int("attention.head_count")?,
        kv_heads: int("attention.head_count_kv")?,
        head_dim: int("attention.key_length")?,
        hc: if streams {
            int("hyper_connection.count")?
        } else {
            1
        },
        hc_rank: opt("hyper_connection.low_rank")?,
        context: int("context_length")?,
        rope_base: real("rope.freq_base")?,
        rope_dim: int("rope.dimension_count")?,
        eps: real("attention.layer_norm_rms_epsilon")?,
        interval: int("full_attention_interval")?,
        ssm_k_heads: int("ssm.group_count")?,
        ssm_v_heads: int("ssm.time_step_rank")?,
        ssm_dim: int("ssm.state_size")?,
        conv: int("ssm.conv_kernel")?,
        chunk: 64,
        idx_heads: opt("attention.indexer.head_count")?,
        idx_dim: opt("attention.indexer.key_length")?,
        idx_top_k: opt("attention.indexer.top_k")?,
        ratio,
        idx_coef: if streams { 0.01 } else { 0.0 },
        ple,
        mtp: mtp == 1,
        beside: None,
        plain: None,
    })
}

/// [`config_of`] for an architecture that is only adapted. What the file
/// leaves out takes the value the server gives it, and what the trainer does
/// not compute as the server does is refused.
fn plain_config_of(file: &GgufFile, arch: Arch) -> Result<Config> {
    let key = |k: &str| format!("{}.{k}", arch.name());
    let find = |k: &str| value(file, &key(k)).and_then(GgufValue::as_u64);
    let int = |k: &str| -> Result<usize> {
        find(k)
            .map(|v| v as usize)
            .with_context(|| format!("the file has no {}", key(k)))
    };
    let tensor = |name: &str| file.tensors.iter().find(|t| t.name == name);
    let has = |name: &str| tensor(name).is_some();
    let heads = int("attention.head_count")?;
    let hidden = int("embedding_length")?;
    ensure!(heads > 0, "the file's model has no attention heads");
    let head_dim = find("attention.key_length").map_or(hidden / heads, |v| v as usize);
    let experts = find("expert_count").unwrap_or(0) as usize;
    for (k, wanted) in [
        ("expert_gating_func", 1),
        ("expert_weights_norm", 1),
        ("expert_group_count", 0),
        ("expert_shared_count", 0),
    ] {
        ensure!(
            experts == 0 || find(k).is_none_or(|v| v == wanted),
            "experts with {} are not trained here",
            key(k)
        );
    }
    let scale = value(file, &key("expert_weights_scale")).and_then(float);
    ensure!(
        scale.is_none_or(|s| s == 1.0 || s == 0.0) || experts == 0,
        "experts with {} are not trained here",
        key("expert_weights_scale")
    );
    let vocab = tensor("token_embd.weight")
        .and_then(|t| t.dims.get(1))
        .context("the file has no token_embd.weight")?;
    Ok(Config {
        arch,
        vocab: *vocab as usize,
        hidden,
        experts,
        experts_used: if experts > 0 {
            int("expert_used_count")?
        } else {
            0
        },
        expert_ffn: match (experts, tensor("blk.0.ffn_gate_exps.weight")) {
            (1.., Some(t)) if t.dims.len() == 3 => t.dims[1] as usize,
            _ => 0,
        },
        shared_ffn: 0,
        // The router stays as it is, so nothing balances it.
        aux_coef: 0.0,
        layers: int("block_count")?,
        heads,
        kv_heads: find("attention.head_count_kv").map_or(heads, |v| v as usize),
        head_dim,
        hc: 1,
        hc_rank: 0,
        context: int("context_length")?,
        rope_base: value(file, &key("rope.freq_base"))
            .and_then(float)
            .unwrap_or(10000.0),
        rope_dim: find("rope.dimension_count").map_or(head_dim, |v| v as usize),
        eps: value(file, &key("attention.layer_norm_rms_epsilon"))
            .and_then(float)
            .with_context(|| {
                format!(
                    "the file has no {}",
                    key("attention.layer_norm_rms_epsilon")
                )
            })?,
        interval: 1,
        ssm_k_heads: 0,
        ssm_v_heads: 0,
        ssm_dim: 0,
        conv: 0,
        chunk: 64,
        idx_heads: 0,
        idx_dim: 0,
        idx_top_k: 0,
        ratio: 0,
        idx_coef: 0.0,
        ple: None,
        mtp: false,
        beside: None,
        plain: Some(Plain {
            ffn: if experts > 0 {
                0
            } else {
                int("feed_forward_length")?
            },
            bias: has("blk.0.attn_q.bias"),
            qk_norm: has("blk.0.attn_q_norm.weight"),
            tied: !has("output.weight"),
            rope_factors: has("rope_freqs.weight"),
        }),
    })
}

/// That the file holds the tensors `cfg` takes, of the shapes it takes, and
/// nothing else.
fn check_tensors(file: &GgufFile, cfg: &Config) -> Result<()> {
    let layout = crate::model4::Layout::new(cfg);
    let mut wanted = std::collections::HashMap::new();
    for spec in &layout.specs {
        wanted.insert(file_name(&spec.name).0, spec.dims.clone());
    }
    for t in &file.tensors {
        let Some(dims) = wanted.remove(&t.name) else {
            bail!("{} is not part of the model its metadata describes", t.name);
        };
        ensure!(
            t.dims == dims,
            "{} is {:?}, and the model its metadata describes takes {dims:?}",
            t.name,
            t.dims
        );
    }
    if let Some(name) = wanted.keys().min() {
        bail!(
            "{name} is missing, with {} others the model takes",
            wanted.len() - 1
        );
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model4::tests::{every_plain, every_tiny};
    use orangu::quantize::{GGML_TYPE_BF16, GGML_TYPE_F32};

    pub(crate) fn write(model: &Model, path: &Path, ggml_type: u32, leave_out: Option<&str>) {
        write_as(model, path, &|_| ggml_type, leave_out);
    }

    pub(crate) fn write_as(
        model: &Model,
        path: &Path,
        type_of: &dyn Fn(&str) -> u32,
        leave_out: Option<&str>,
    ) {
        let plans: Vec<crate::write::TensorPlan> = model
            .file_specs()
            .into_iter()
            .filter(|(name, _)| Some(name.as_str()) != leave_out)
            .map(|(name, dims)| crate::write::TensorPlan {
                ggml_type: type_of(&name),
                name,
                dims,
            })
            .collect();
        crate::write::write(
            path,
            &model.file_metadata(),
            &plans,
            |p| Ok(model.file_values(&p.name).unwrap()),
            &|_, _, _| {},
        )
        .unwrap();
    }

    /// A model trained away from its random start, so that a file of it is
    /// told from a fresh one.
    fn trained(cfg: Config) -> Model {
        let mut model = Model::new(cfg, 7);
        let tokens: Vec<u32> = vec![1, 2, 3, 1, 2, 3, 10, 4, 5, 6];
        let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
        for _ in 0..20 {
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for (p, g) in model.params.iter_mut().zip(grads.iter()) {
                *p -= 0.3 * g;
            }
        }
        model
    }

    /// What only training uses is not in the file; the rest is.
    fn with_knobs_of(cfg: &Config, of: &Config) -> Config {
        Config {
            aux_coef: of.aux_coef,
            chunk: of.chunk,
            idx_coef: of.idx_coef,
            ..cfg.clone()
        }
    }

    /// An `f32` file starts training from the weights that were written,
    /// and a `bf16` one from what the engine serves of it.
    #[test]
    fn a_file_starts_where_it_was_written() {
        let tokens: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        for cfg in every_tiny().chain(every_plain()) {
            let model = trained(cfg.clone());
            let ours = model.logits(&tokens);
            let dir = tempfile::tempdir().unwrap();
            for ggml_type in [GGML_TYPE_F32, GGML_TYPE_BF16] {
                let path = dir.path().join(format!("{ggml_type}.gguf"));
                write(&model, &path, ggml_type, None);
                let init = Init::open(&path).unwrap();
                assert_eq!(with_knobs_of(&init.cfg, &cfg), cfg, "{}", cfg.arch.name());
                let loaded = init.load().unwrap();
                let loaded =
                    Model::assemble(with_knobs_of(&loaded.cfg, &cfg), loaded.params).unwrap();
                let theirs = loaded.logits(&tokens);
                if ggml_type == GGML_TYPE_F32 {
                    for (spec_at, (a, b)) in
                        loaded.params.iter().zip(model.params.iter()).enumerate()
                    {
                        // `ssm_a_log` passes through an exponential and back.
                        assert!((a - b).abs() <= 1e-6 * b.abs(), "{spec_at}: {a} vs {b}");
                    }
                    for (a, b) in theirs.iter().zip(&ours) {
                        assert!((a - b).abs() < 1e-5 * (1.0 + b.abs()), "{a} vs {b}");
                    }
                    continue;
                }
                // The engine on the same file.
                let file = orangu::engine::loader::LoadedModel::open(&path).unwrap();
                let backend: std::sync::Arc<dyn orangu::engine::backend::Backend> =
                    std::sync::Arc::new(orangu::engine::backend::CpuBackend);
                let served = orangu::engine::build::model(&file, &backend).unwrap();
                let mut cache = served.new_kv_cache(64);
                let engine = served
                    .forward_all_logits(&mut cache, &tokens, 0, 0)
                    .unwrap();
                let v = cfg.vocab;
                for (i, row) in engine.iter().enumerate() {
                    for (a, b) in row.iter().zip(&theirs[i * v..(i + 1) * v]) {
                        assert!(
                            (a - b).abs() < 1e-3 * (1.0 + b.abs()),
                            "{} position {i}: engine {a}, loaded {b}",
                            cfg.arch.name()
                        );
                    }
                }
                // Rounded to BF16, and not by nothing.
                assert!(theirs.iter().zip(&ours).any(|(a, b)| a != b));
            }
        }
    }

    #[test]
    fn a_file_missing_a_tensor_is_refused() {
        let cfg = every_tiny().next().unwrap();
        let model = trained(cfg);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("short.gguf");
        write(
            &model,
            &path,
            GGML_TYPE_F32,
            Some("blk.0.ffn_up_exps.weight"),
        );
        let err = Init::open(&path).err().unwrap();
        assert!(
            format!("{err:#}").contains("blk.0.ffn_up_exps.weight is missing"),
            "{err:#}"
        );
    }
}
