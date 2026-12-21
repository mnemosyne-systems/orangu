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

//! Measuring an importance matrix: a calibration text is run through a model,
//! chunk by chunk, and what `engine::importance` collected is
//! written in the GGUF importance-matrix format.
//!
//! The text is tokenized once and cut into fixed chunks; each chunk runs
//! from position 0 in a fresh cache, with the model's BOS token in its first
//! place when the model takes one, and a leftover shorter than a chunk is
//! not run.

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        mpsc::{Sender, channel},
    },
    thread::JoinHandle,
    time::Instant,
};

use crate::gguf::{GgufFile, GgufValue};
use crate::gguf_write::{self, TensorPlan};
use anyhow::{Context, Result, bail};

use crate::engine::{
    self,
    backend::{Backend, CpuBackend},
    importance::{self, Entry, Recording},
    loader::LoadedModel,
    tokenizer::Tokenizer,
};

/// Measures `model_path`'s importance matrix over `text` in chunks of
/// `chunk` tokens (at most `chunks` of them) and writes it to `output`.
///
/// Each chunk is measured from nothing and the chunks' accumulators are
/// added up in chunk order ([`fold`]), so the matrix does not depend on
/// where or in what order the chunks ran.
pub fn run(
    model_path: &Path,
    text: &Path,
    output: &Path,
    chunk: usize,
    chunks: Option<usize>,
) -> Result<()> {
    let parts = text_chunks(model_path, text, chunk, chunks)?;
    let measurer = Measurer::open(model_path, chunk, |_| Ok(Arc::new(CpuBackend)))?;
    let total = parts.len();
    let started = Instant::now();
    let mut stats = BTreeMap::new();
    for (i, part) in parts.iter().enumerate() {
        fold(
            &mut stats,
            measurer
                .measure(part)
                .with_context(|| format!("running chunk {}", i + 1))?,
        );
        let elapsed = started.elapsed().as_secs_f64();
        let left = elapsed / (i + 1) as f64 * (total - i - 1) as f64;
        eprintln!(
            "chunk {}/{total}: {:.1} s, about {:.0} s left",
            i + 1,
            elapsed / (i + 1) as f64,
            left
        );
    }
    finish(output, &stats, text, total, chunk, None)
}

/// The whole `chunk`-token chunks of `text` as `model_path` tokenizes it,
/// at most `chunks` of them, each starting with the model's BOS where it
/// takes one.
pub fn text_chunks(
    model_path: &Path,
    text: &Path,
    chunk: usize,
    chunks: Option<usize>,
) -> Result<Vec<Vec<u32>>> {
    if chunk < 2 {
        bail!("a chunk is at least 2 tokens");
    }
    let body =
        std::fs::read_to_string(text).with_context(|| format!("reading {}", text.display()))?;
    let gguf =
        GgufFile::open(model_path).with_context(|| format!("reading {}", model_path.display()))?;
    let tokenizer = Tokenizer::from_gguf(&gguf).context("building the tokenizer")?;
    let add_bos = tokenizer.wants_bos();
    let tokens = tokenizer.encode(&body, add_bos);
    let available = tokens.len() / chunk;
    if available == 0 {
        bail!(
            "{} is {} tokens, less than one {chunk}-token chunk",
            text.display(),
            tokens.len()
        );
    }
    let total = chunks.map_or(available, |n| n.min(available));
    eprintln!(
        "{}: {} tokens, {total} chunks of {chunk}",
        text.display(),
        tokens.len()
    );
    Ok(tokens
        .chunks_exact(chunk)
        .take(total)
        .map(|part| {
            let mut part = part.to_vec();
            if add_bos && let Some(bos) = tokenizer.bos_token {
                part[0] = bos;
            }
            part
        })
        .collect())
}

/// The metadata key naming the device a matrix was measured on; a matrix
/// without it was measured on the cores.
pub const DEVICE_KEY: &str = "imatrix.device";

/// A model loaded to measure chunks of a calibration text.
///
/// It runs on a thread of its own: the engine keeps a device's scratch
/// buffers by thread, and another model of this process may have another
/// device.
pub struct Measurer {
    chunks: Option<Sender<Job>>,
    runner: Option<JoinHandle<()>>,
}

type Stats = BTreeMap<String, Entry>;
type Job = (Vec<u32>, Sender<Result<Stats>>);

impl Measurer {
    /// Loads `model_path` on the backend `place` gives it. On a card a chunk
    /// has to be one `backend::vulkan::prefill_is_unpadded` accepts.
    pub fn open(
        model_path: &Path,
        chunk: usize,
        place: impl FnOnce(&mut LoadedModel) -> Result<Arc<dyn Backend>>,
    ) -> Result<Self> {
        let mut loaded = LoadedModel::open(model_path)
            .with_context(|| format!("loading {}", model_path.display()))?;
        importance::enable(&loaded);
        let backend = place(&mut loaded)?;
        let model = crate::engine::build::model(&loaded, &backend)?;
        // Whatever an earlier model of this process left is not this one's.
        importance::take();
        let (chunks, jobs) = channel::<Job>();
        let runner = std::thread::spawn(move || {
            for (part, answer) in jobs {
                // Nobody waiting for an answer is no reason to stop.
                let _ = answer.send(measure(&*model, &*backend, chunk, &part));
            }
        });
        Ok(Self {
            chunks: Some(chunks),
            runner: Some(runner),
        })
    }

    /// One chunk's accumulators, measured from nothing in a fresh cache.
    pub fn measure(&self, part: &[u32]) -> Result<Stats> {
        let (answer, stats) = channel();
        // A runner that is gone shows as an answer that never comes.
        if let Some(chunks) = &self.chunks {
            let _ = chunks.send((part.to_vec(), answer));
        }
        stats
            .recv()
            .context("running the model stopped; the reason is above")?
    }
}

impl Drop for Measurer {
    /// The device's memory is free once this returns.
    fn drop(&mut self) {
        self.chunks = None;
        if let Some(runner) = self.runner.take() {
            let _ = runner.join();
        }
    }
}

fn measure(
    model: &dyn engine::arch::ModelForward,
    backend: &dyn Backend,
    chunk: usize,
    part: &[u32],
) -> Result<Stats> {
    let mut cache = model.new_kv_cache(chunk);
    let ran = {
        let _recording = Recording::start();
        model.forward(&mut cache, part, 0, 0)
    };
    for card in backend.cards() {
        card.take_importance();
    }
    let stats = importance::take();
    ran.map(|_| stats)
}

/// Adds one chunk's accumulators into `total`. Folding chunks in the same
/// order gives the same bits wherever each chunk was measured.
pub fn fold(total: &mut BTreeMap<String, Entry>, chunk: BTreeMap<String, Entry>) {
    for (name, entry) in chunk {
        match total.get_mut(&name) {
            Some(sum) if sum.columns == entry.columns && sum.counts.len() == entry.counts.len() => {
                for (a, b) in sum.sums.iter_mut().zip(&entry.sums) {
                    *a += b;
                }
                for (a, b) in sum.counts.iter_mut().zip(&entry.counts) {
                    *a += b;
                }
            }
            Some(_) => {}
            None => {
                total.insert(name, entry);
            }
        }
    }
}

/// Reports what `stats` covers and writes it to `output`, naming the device
/// `on` it was measured on when that is not the cores.
pub fn finish(
    output: &Path,
    stats: &BTreeMap<String, Entry>,
    text: &Path,
    chunks: usize,
    chunk: usize,
    on: Option<&str>,
) -> Result<()> {
    let (_, unattributed) = importance::snapshot();
    let expected = importance::collectable();
    let missing: Vec<&String> = expected
        .iter()
        .filter(|n| !stats.contains_key(*n))
        .collect();
    eprintln!(
        "collected {} of {} weight matrices",
        stats.len(),
        expected.len()
    );
    if !missing.is_empty() {
        eprintln!("not reached by a matmul: {}", list(&missing));
    }
    for ((in_dim, out_dim), calls) in &unattributed {
        eprintln!("unnamed weights {in_dim}×{out_dim}: {calls} matmuls");
    }
    if stats.is_empty() {
        bail!("no matmul was collected");
    }
    let dataset = text.file_name().map_or_else(
        || text.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    write(output, stats, &dataset, chunks as u32, chunk as u32, on)
}

fn list(names: &[&String]) -> String {
    const SHOWN: usize = 12;
    let mut out = names
        .iter()
        .take(SHOWN)
        .map(|s| s.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    if names.len() > SHOWN {
        out.push_str(&format!(" and {} more", names.len() - SHOWN));
    }
    out
}

/// The counts written for `name`: one per expert for a routed tensor
/// (`*_exps`), whose experts each see their own tokens; one for any other,
/// whose matrices (an attention tensor's heads, say) all see every row.
fn counts(name: &str, entry: &Entry) -> Vec<u64> {
    let first = entry.counts.first().copied().unwrap_or(0);
    if !name.contains("_exps") && entry.counts.iter().all(|&c| c == first) {
        vec![first]
    } else {
        entry.counts.clone()
    }
}

/// Writes `stats` as a GGUF importance matrix: per tensor
/// `<name>.in_sum2` (`columns × matrices`) and `<name>.counts`
/// (`1 × matrices`, or `1` where [`counts`] gives one), in name order.
pub fn write(
    path: &Path,
    stats: &std::collections::BTreeMap<String, Entry>,
    dataset: &str,
    chunks: u32,
    chunk_size: u32,
    on: Option<&str>,
) -> Result<()> {
    let mut metadata = vec![
        (
            "general.type".to_string(),
            GgufValue::String("imatrix".into()),
        ),
        (
            "imatrix.datasets".to_string(),
            GgufValue::Array(vec![GgufValue::String(dataset.into())]),
        ),
        ("imatrix.chunk_count".to_string(), GgufValue::U32(chunks)),
        ("imatrix.chunk_size".to_string(), GgufValue::U32(chunk_size)),
    ];
    if let Some(on) = on {
        metadata.push((DEVICE_KEY.to_string(), GgufValue::String(on.into())));
    }
    let mut plans = Vec::with_capacity(stats.len() * 2);
    for (name, entry) in stats {
        let matrices = entry.counts.len() as u64;
        let counted = counts(name, entry).len() as u64;
        plans.push(TensorPlan {
            name: format!("{name}.in_sum2"),
            dims: if counted == 1 {
                vec![entry.columns as u64 * matrices]
            } else {
                vec![entry.columns as u64, matrices]
            },
            ggml_type: crate::quantize::GGML_TYPE_F32,
        });
        plans.push(TensorPlan {
            name: format!("{name}.counts"),
            dims: if counted == 1 {
                vec![1]
            } else {
                vec![1, counted]
            },
            ggml_type: crate::quantize::GGML_TYPE_F32,
        });
    }
    gguf_write::write(
        path,
        &metadata,
        &plans,
        |plan| {
            if let Some(name) = plan.name.strip_suffix(".in_sum2") {
                Ok(stats[name].sums.iter().map(|&s| s as f32).collect())
            } else {
                let name = plan.name.strip_suffix(".counts").unwrap_or(&plan.name);
                Ok(counts(name, &stats[name])
                    .iter()
                    .map(|&c| c as f32)
                    .collect())
            }
        },
        &|_, _, _| {},
    )
    .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::VulkanBackend;

    /// The card counts the same rows for every weight as the cores do, and
    /// adds up the same squares to the rounding of the two devices' kernels:
    /// the repository's smoke model, one chunk. On the GPU, so ignored by
    /// default: `cargo test --lib card_measures -- --ignored`.
    #[test]
    #[ignore]
    fn the_card_measures_what_the_cores_measure() {
        let Some(card) = VulkanBackend::try_init() else {
            println!("no Vulkan device; nothing to check");
            return;
        };
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("contrib/orangu-model/smoke/orangu-code-smoke-Q4_K_M.gguf");
        let part: Vec<u32> = (0..512u32).map(|i| 100 + (i * 37) % 2000).collect();
        let on = |backend: Arc<dyn Backend>| {
            let measurer = Measurer::open(&path, part.len(), |_| Ok(backend)).unwrap();
            // Twice: the second chunk reuses the first one's buffers.
            measurer.measure(&part).unwrap();
            measurer.measure(&part).unwrap()
        };
        let cores = on(Arc::new(CpuBackend));
        let card = on(Arc::new(card));
        assert!(!cores.is_empty());
        assert_eq!(
            cores.keys().collect::<Vec<_>>(),
            card.keys().collect::<Vec<_>>()
        );
        for (name, a) in &cores {
            let b = &card[name];
            assert_eq!(a.counts, b.counts, "{name}");
            let apart: f64 = a.sums.iter().zip(&b.sums).map(|(x, y)| (x - y).abs()).sum();
            let error = apart / a.sums.iter().sum::<f64>();
            assert!(error < 0.1, "{name}: {error}");
        }
    }
}
