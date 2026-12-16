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

//! Rewriting a GGUF file's tensors at other types, with the reading, the
//! encoding and the writing overlapped.
//!
//! Tensors are cut into slabs of whole rows. A reader thread decodes the
//! next slab while this one is encoded on every core, and the writer
//! ([`orangu::gguf_write::write_with`]) drains the last. Every type encodes
//! its rows on their own, so the bytes are those of a tensor encoded whole,
//! and what is held is a few slabs, whatever the size of the largest tensor.

use anyhow::{Context, Result, anyhow};
use orangu::gguf::GgufValue;
use orangu::gguf_write::{TensorPlan, write_with};
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use crate::shards;

/// Values in a slab, 64 MiB of them; a row longer than this is a slab.
pub const SLAB: usize = 16 << 20;
/// Slabs decoded ahead of the one being encoded, besides the one the reader
/// is at.
const READ_QUEUE: usize = 1;

/// What is read.
pub struct Input<'a> {
    pub set: &'a shards::Source,
    /// The source tensor of each tensor written.
    pub tensors: &'a [usize],
    pub requantize: bool,
    /// Values in a slab.
    pub slab: usize,
}

/// How long each stage worked, and how long the encoder stood still.
#[derive(Debug, Default)]
pub struct Times {
    wall: Duration,
    read: Duration,
    encode: Duration,
    write: Duration,
    for_reader: Duration,
    for_writer: Duration,
}

impl std::fmt::Display for Times {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "convert: {:.2} s: read {:.2} s, encode {:.2} s, write {:.2} s; the encoder waited \
             {:.2} s for the reader and {:.2} s for the writer",
            self.wall.as_secs_f64(),
            self.read.as_secs_f64(),
            self.encode.as_secs_f64(),
            self.write.as_secs_f64(),
            self.for_reader.as_secs_f64(),
            self.for_writer.as_secs_f64()
        )
    }
}

/// Rows `first..first + count` of written tensor `n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slab {
    n: usize,
    first: usize,
    count: usize,
}

/// The slabs of `tensors`, in the order they are written.
fn slabs(tensors: &[TensorPlan], input: &Input<'_>) -> Vec<Slab> {
    let mut out = Vec::new();
    for (n, (plan, &i)) in tensors.iter().zip(input.tensors).enumerate() {
        let rows = plan.elements() / plan.ncols().max(1);
        // Rows that cannot be told apart in the source are read together.
        let most = match input.set.row_bytes(i) {
            Some(_) => (input.slab / plan.ncols().max(1)).max(1),
            None => rows,
        };
        let mut first = 0;
        while first < rows {
            let count = most.min(rows - first);
            out.push(Slab { n, first, count });
            first += count;
        }
    }
    out
}

/// A slab's values, in `out`'s memory where the source's rows can be read
/// on their own. What was read leaves this process's memory, so the source
/// counts towards it a slab at a time too.
fn read(input: &Input<'_>, slab: &Slab, mut out: Vec<f32>) -> Result<Vec<f32>> {
    let i = input.tensors[slab.n];
    if input.set.row_bytes(i).is_none() {
        return input.set.values(i, input.requantize);
    }
    input
        .set
        .rows_into(i, slab.first, slab.count, input.requantize, &mut out)?;
    input.set.release(i, slab.first, slab.count);
    Ok(out)
}

/// Writes `tensors` to `path`, each from its source tensor and fitted to
/// its `importance`. Returns the file's size and where the time went.
pub fn write<'m>(
    path: &Path,
    metadata: &[(String, GgufValue)],
    tensors: &[TensorPlan],
    input: &Input<'_>,
    importance: &dyn Fn(&TensorPlan) -> Option<&'m [f32]>,
    progress: &dyn Fn(usize, usize, &TensorPlan),
) -> Result<(u64, Times)> {
    let started = Instant::now();
    let slabs = slabs(tensors, input);
    let slabs = &slabs;
    let mut times = Times::default();
    let mut written = None;
    std::thread::scope(|scope| -> Result<()> {
        let (queue, decoded) = mpsc::sync_channel::<Result<Vec<f32>>>(READ_QUEUE);
        // Buffers come back to be filled again.
        let (give_back, spare) = mpsc::channel::<Vec<f32>>();
        let reader = scope.spawn(move || {
            let mut reading = Duration::ZERO;
            for (k, slab) in slabs.iter().enumerate() {
                let started = Instant::now();
                if let Some(next) = slabs.get(k + 1) {
                    if k == 0 {
                        input
                            .set
                            .prefetch(input.tensors[slab.n], slab.first, slab.count);
                    }
                    input
                        .set
                        .prefetch(input.tensors[next.n], next.first, next.count);
                }
                let values = read(input, slab, spare.try_recv().unwrap_or_default());
                reading += started.elapsed();
                let failed = values.is_err();
                // Nobody left to read for, or nothing more that can be read.
                if queue.send(values).is_err() || failed {
                    break;
                }
            }
            reading
        });

        let mut next = slabs.iter().peekable();
        let mut tensor = 0..tensors.len();
        let outcome = write_with(
            path,
            metadata,
            tensors,
            |plan, sink| {
                let weights = importance(plan);
                let (ncols, rows) = (plan.ncols(), plan.elements() / plan.ncols().max(1));
                // Called once a tensor, in order.
                let n = tensor.next();
                while let Some(slab) = next.next_if(|s| Some(s.n) == n) {
                    let waited = Instant::now();
                    let values = decoded
                        .recv()
                        .map_err(|_| anyhow!("the reader stopped"))?
                        .context("reading the weights")?;
                    times.for_reader += waited.elapsed();
                    let encoding = Instant::now();
                    let bytes = match weights {
                        Some(w) => orangu::quantize::encode_weighted_rows(
                            plan.ggml_type,
                            &values,
                            ncols,
                            w,
                            slab.first,
                            rows,
                        ),
                        None => orangu::quantize::encode(plan.ggml_type, &values, ncols),
                    };
                    times.encode += encoding.elapsed();
                    let _ = give_back.send(values);
                    let waited = Instant::now();
                    sink(bytes)?;
                    times.for_writer += waited.elapsed();
                }
                Ok(())
            },
            progress,
        );
        // The reader stops at its next send once this end is gone.
        drop(decoded);
        times.read = reader.join().map_err(|_| anyhow!("the reader panicked"))?;
        let outcome = outcome?;
        times.write = outcome.writing;
        written = Some(outcome.bytes);
        Ok(())
    })?;
    times.wall = started.elapsed();
    Ok((written.unwrap_or(0), times))
}

#[cfg(test)]
mod tests {
    use super::*;
    use orangu::quantize::{self as q, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32};

    fn plan(name: &str, dims: &[u64], ggml_type: u32) -> TensorPlan {
        TensorPlan {
            name: name.to_string(),
            dims: dims.to_vec(),
            ggml_type,
        }
    }

    /// A source with a stacked tensor of four experts, rows that do not
    /// divide into slabs evenly, and a vector, stored at `types`.
    fn source(path: &Path, types: [u32; 3]) -> Vec<TensorPlan> {
        let plans = vec![
            plan("blk.0.ffn_up_exps.weight", &[256, 13, 4], types[0]),
            plan("blk.0.attn_q.weight", &[512, 37], types[1]),
            plan("output_norm.weight", &[512], types[2]),
        ];
        let mut state = 7u64;
        orangu::gguf_write::write(
            path,
            &[(
                "general.architecture".to_string(),
                GgufValue::String("llama".to_string()),
            )],
            &plans,
            |t| {
                Ok((0..t.elements())
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
                    })
                    .collect())
            },
            &|_, _, _| {},
        )
        .unwrap();
        plans
    }

    /// A tensor cut into slabs is written as the bytes it takes whole, at
    /// every type, from a float and from a quantized source, with each
    /// expert fitted to its own importance.
    #[test]
    fn slabs_write_the_bytes_of_whole_tensors() {
        let dir = tempfile::tempdir().unwrap();
        let importance: Vec<f32> = (0..256 * 4).map(|i| 0.1 + (i % 97) as f32).collect();
        for (from, requantize) in [
            ([GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32], false),
            ([q::GGML_TYPE_Q6_K, q::GGML_TYPE_Q8_0, GGML_TYPE_F32], true),
        ] {
            let from_path = dir.path().join("from.gguf");
            let plans = source(&from_path, from);
            let set = shards::Source::open(&from_path).unwrap();
            for to in [
                GGML_TYPE_F32,
                GGML_TYPE_F16,
                GGML_TYPE_BF16,
                q::GGML_TYPE_Q8_0,
                q::GGML_TYPE_Q2_K,
                q::GGML_TYPE_Q4_K,
                q::GGML_TYPE_Q6_K,
                q::GGML_TYPE_IQ4_XS,
                q::GGML_TYPE_IQ2_XS,
            ] {
                // The output in another order than the source's.
                let order = [1usize, 0, 2];
                let targets: Vec<TensorPlan> = order
                    .iter()
                    .map(|&i| TensorPlan {
                        ggml_type: if i == 2 { GGML_TYPE_F32 } else { to },
                        ..plans[i].clone()
                    })
                    .collect();
                let weights =
                    |t: &TensorPlan| (t.name.contains("exps")).then_some(importance.as_slice());
                let whole = dir.path().join("whole.gguf");
                orangu::gguf_write::write_weighted(
                    &whole,
                    &set.metadata,
                    &targets,
                    |t| set.values(set.index_of(&t.name).unwrap(), requantize),
                    &weights,
                    &|_, _, _| {},
                )
                .unwrap();
                let whole = std::fs::read(whole).unwrap();
                // A row at a time, a few rows across the experts, and whole.
                for slab in [1, 256 * 5, SLAB] {
                    let cut = dir.path().join("cut.gguf");
                    let (bytes, _) = write(
                        &cut,
                        &set.metadata,
                        &targets,
                        &Input {
                            set: &set,
                            tensors: &order,
                            requantize,
                            slab,
                        },
                        &weights,
                        &|_, _, _| {},
                    )
                    .unwrap();
                    let cut = std::fs::read(cut).unwrap();
                    assert_eq!(bytes, cut.len() as u64);
                    assert!(
                        cut == whole,
                        "{} in slabs of {slab} from {from:?}",
                        q::type_name(to)
                    );
                }
            }
        }
    }

    /// What cannot be read stops the conversion with its reason, not a hang.
    #[test]
    fn a_source_that_cannot_be_read_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("from.gguf");
        let plans = source(&from, [q::GGML_TYPE_Q8_0, GGML_TYPE_F32, GGML_TYPE_F32]);
        let set = shards::Source::open(&from).unwrap();
        let error = write(
            &dir.path().join("to.gguf"),
            &set.metadata,
            &plans,
            &Input {
                set: &set,
                tensors: &[0, 1, 2],
                requantize: false,
                slab: 256,
            },
            &|_| None,
            &|_, _, _| {},
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("already Q8_0"), "{error:#}");
    }

    /// A disk that takes no more is reported as that.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_is_the_error_reported() {
        let dir = tempfile::tempdir().unwrap();
        let from = dir.path().join("from.gguf");
        let plans = source(&from, [GGML_TYPE_F32; 3]);
        let set = shards::Source::open(&from).unwrap();
        let error = write(
            Path::new("/dev/full"),
            &set.metadata,
            &plans,
            &Input {
                set: &set,
                tensors: &[0, 1, 2],
                requantize: false,
                slab: 256,
            },
            &|_| None,
            &|_, _, _| {},
        )
        .unwrap_err();
        assert!(format!("{error:#}").contains("No space left"), "{error:#}");
    }
}
