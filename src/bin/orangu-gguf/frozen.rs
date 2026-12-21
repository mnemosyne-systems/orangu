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

//! The weights a LoRA is trained beside: read from the model file they come
//! from, in the type it has them in, and never written.
//!
//! A model trained beside its file holds in memory the pairs, which are the
//! parameters it trains, and the tensors too small to matter. The rest — the
//! projections, the expert stacks and the tables looked up by token — stays in
//! the mapped file. A product with a weight that is not stored as floats
//! decodes it a slab at a time.

use crate::aligned::Aligned;
use crate::jobs::ModelRef;
use crate::lora::{Lora, Settings};
use crate::model::{self, TensorSpec, matmul_add_dw};
use crate::shards::Source;
use anyhow::{Context, Result, ensure};
use std::borrow::Cow;
use std::ops::Range;
use std::sync::Mutex;

/// Offsets from here on are of weights kept in the file.
const IN_FILE: usize = 1 << 60;

/// Values of a weight decoded at a time.
const SLAB: usize = if cfg!(test) { 64 } else { 1 << 20 };

/// A LoRA's file and settings, as a model's shape carries them: what a
/// checkpoint of the pairs or a node of the channel needs to hold the same
/// model.
#[derive(Debug, Clone)]
pub struct Beside {
    pub file: ModelRef,
    pub lora: Settings,
}

/// The same file wherever it is.
impl PartialEq for Beside {
    fn eq(&self, other: &Self) -> bool {
        (self.file.size, self.file.digest, &self.lora)
            == (other.file.size, other.file.digest, &other.lora)
    }
}

/// Whether the weight at `offset` is kept in the file.
pub fn in_file(offset: usize) -> bool {
    offset >= IN_FILE
}

/// Where a tensor of a model trained beside its file is kept: the next
/// offset of those in memory, or of those in the file.
pub struct Offsets {
    pub memory: usize,
    file: usize,
}

impl Offsets {
    /// The first offsets after `pairs` values of pairs.
    pub fn after(pairs: usize) -> Self {
        Offsets {
            memory: pairs,
            file: IN_FILE,
        }
    }

    pub fn take(&mut self, name: &str, len: usize) -> usize {
        let at = if kept_in_file(name) {
            &mut self.file
        } else {
            &mut self.memory
        };
        *at += len;
        *at - len
    }
}

/// The projections a pair may be beside, and the tables read by row.
pub fn kept_in_file(name: &str) -> bool {
    matches!(
        name,
        "output.weight" | "token_embd.weight" | "per_layer_token_embd.weight"
    ) || name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, suffix)| crate::lora::adapts(suffix))
}

/// One weight in the file.
struct Stored {
    offset: usize,
    len: usize,
    ncols: usize,
    /// Its index in the file.
    tensor: usize,
    /// Its first pair's place among the parameters, and the length of each
    /// of its pairs: one, or one per expert.
    pair: Option<(usize, usize)>,
    /// The values one pair is beside.
    each: usize,
}

/// The file's side of a model trained beside it.
pub struct Frozen {
    source: Source,
    /// By offset.
    stored: Vec<Stored>,
    pub lora: Lora,
}

impl Frozen {
    /// Opens `beside`'s file for a model whose tensors are `specs` and whose
    /// pairs are `lora`.
    pub fn open(beside: &Beside, specs: &[TensorSpec], lora: Lora) -> Result<Self> {
        let path = beside.file.locate()?;
        let source = Source::open(&path)?;
        let mut stored = Vec::new();
        for spec in specs.iter().filter(|s| in_file(s.offset)) {
            let tensor = source
                .index_of(&spec.name)
                .with_context(|| format!("{} has no {}", path.display(), spec.name))?;
            ensure!(
                source.tensors[tensor].dims == spec.dims,
                "{} is {:?} in {}, and the model takes {:?}",
                spec.name,
                source.tensors[tensor].dims,
                path.display(),
                spec.dims
            );
            ensure!(
                source.row_bytes(tensor).is_some(),
                "{} is stored as {} in {}, which is not read row by row",
                spec.name,
                crate::quant::type_name(source.tensors[tensor].ggml_type),
                path.display()
            );
            stored.push(Stored {
                offset: spec.offset,
                len: spec.len(),
                ncols: spec.dims[0] as usize,
                tensor,
                pair: lora.pairs_of(&spec.name),
                each: (spec.dims[0] * spec.dims[1]) as usize,
            });
        }
        Ok(Frozen {
            source,
            stored,
            lora,
        })
    }

    /// Reads the tensors kept in memory into their places in `params`.
    pub fn fill(&self, specs: &[TensorSpec], params: &mut [f32]) -> Result<()> {
        for spec in specs.iter().filter(|s| !in_file(s.offset)) {
            let out = &mut params[spec.offset..spec.offset + spec.len()];
            crate::init::read_into(&self.source, &spec.name, out)?;
        }
        Ok(())
    }

    /// The weight `offset` is in, and how far into it.
    fn find(&self, offset: usize) -> (&Stored, usize) {
        let i = self.stored.partition_point(|s| s.offset <= offset) - 1;
        (&self.stored[i], offset - self.stored[i].offset)
    }

    /// The weight of `len` values at `offset`, with its pair among `params`.
    pub fn weight<'a>(&'a self, params: &'a [f32], offset: usize, len: usize) -> Weight<'a> {
        let (s, from) = self.find(offset);
        assert!(from + len <= s.len, "a weight runs past its tensor");
        let first = from / s.ncols;
        let values = match self.floats(s.tensor) {
            Some(all) => Values::Floats(&all[from..from + len]),
            None => Values::Stored {
                source: &self.source,
                tensor: s.tensor,
                first,
            },
        };
        let pair = s.pair.map(|(at, size)| {
            let (i, rank) = (s.ncols, self.lora.settings.rank);
            let at = at + from / s.each * size;
            Pair {
                a: &params[at..at + rank * i],
                b: &params[at + rank * i..at + size],
                rank,
                scale: self.lora.scale(),
            }
        });
        Weight {
            values,
            pair,
            learned: false,
        }
    }

    /// Where the gradient of the `len` values at `offset` goes: its pairs',
    /// or nowhere.
    pub fn gradient(&self, offset: usize, len: usize) -> Range<usize> {
        let (s, from) = self.find(offset);
        match s.pair {
            Some((at, size)) => {
                let at = at + from / s.each * size;
                at..at + len.div_ceil(s.each) * size
            }
            None => 0..0,
        }
    }

    /// The tensor's values in place, when it is stored as floats.
    fn floats(&self, tensor: usize) -> Option<&[f32]> {
        (self.source.tensors[tensor].ggml_type == orangu::quantize::GGML_TYPE_F32
            && cfg!(target_endian = "little"))
        .then(|| bytemuck::try_cast_slice(self.source.bytes(tensor)).ok())
        .flatten()
    }

    /// Row `row` of the `width`-wide table at `offset`.
    pub fn row(&self, offset: usize, width: usize, row: usize) -> Cow<'_, [f32]> {
        let (s, from) = self.find(offset);
        assert!(from == 0 && width == s.ncols, "a table is read by its rows");
        if let Some(all) = self.floats(s.tensor) {
            return Cow::Borrowed(&all[row * width..(row + 1) * width]);
        }
        let mut out = Vec::new();
        self.source
            .rows_into(s.tensor, row, 1, true, &mut out)
            .expect("the types were checked when the file was opened");
        Cow::Owned(out)
    }

    /// The whole tensor at `offset` with its pairs added in.
    pub fn merged(&self, params: &[f32], offset: usize) -> Result<Vec<f32>> {
        let (s, _) = self.find(offset);
        let mut out = self.source.values(s.tensor, true)?;
        if let Some((at, size)) = s.pair {
            let (i, rank) = (s.ncols, self.lora.settings.rank);
            for (e, w) in out.chunks_mut(s.each).enumerate() {
                let pair = &params[at + e * size..at + (e + 1) * size];
                let (a, b) = pair.split_at(rank * i);
                let b: Vec<f32> = b.iter().map(|v| v * self.lora.scale()).collect();
                model::matmul_add_dx(w, &b, a, s.each / i, i, rank);
            }
        }
        Ok(out)
    }

    /// Bytes of the file that are read as the model runs.
    pub fn file_bytes(&self) -> u64 {
        self.stored
            .iter()
            .map(|s| self.source.bytes(s.tensor).len() as u64)
            .sum()
    }
}

/// A weight's values: in memory, or rows of a file's tensor from `first`.
enum Values<'a> {
    Floats(&'a [f32]),
    Stored {
        source: &'a Source,
        tensor: usize,
        first: usize,
    },
}

/// `A` (`[rank, in]`) and `B` (`[out, rank]`).
struct Pair<'a> {
    a: &'a [f32],
    b: &'a [f32],
    rank: usize,
    scale: f32,
}

/// A weight `[n, k]` to multiply with, and the pair beside it if it has one:
/// `W + s · B · A`.
pub struct Weight<'a> {
    values: Values<'a>,
    pair: Option<Pair<'a>>,
    /// Whether the values themselves have a gradient.
    learned: bool,
}

impl<'a> Weight<'a> {
    /// A trained weight, in memory.
    pub fn trained(values: &'a [f32]) -> Self {
        Weight {
            values: Values::Floats(values),
            pair: None,
            learned: true,
        }
    }

    /// `y[t, n] = x[t, k] · Wᵀ`.
    pub fn forward(&self, y: &mut [f32], x: &[f32], t: usize, k: usize, n: usize) {
        match &self.values {
            Values::Floats(w) => model::matmul(y, x, w, t, k, n),
            Values::Stored { .. } => self.slabs(k, n, |w, rows| {
                if rows.len() == n {
                    return model::matmul_here(y, x, w, t, k, n);
                }
                let mut part = Aligned::to_overwrite(t * rows.len());
                model::matmul_here(&mut part, x, w, t, k, rows.len());
                for (y, part) in y.chunks_mut(n).zip(part.chunks(rows.len())) {
                    y[rows.clone()].copy_from_slice(part);
                }
            }),
        }
        if let Some(p) = &self.pair {
            let low = p.low(x, p.a, t, k);
            model::matmul_add_dx_here(y, &low, &transpose(p.b, n, p.rank), t, n, p.rank);
        }
    }

    /// [`Self::forward`]'s backward: adds the gradient of `x` into `dx`, and
    /// the weight's own into `grad` — the values' where they are trained, the
    /// pair's where there is one.
    ///
    /// The pair's come from what the product read and what reached its
    /// output, `dA = s · (dY · B)ᵀ · X` and `dB = s · dYᵀ · (X · Aᵀ)`, so the
    /// gradient of `W` is never formed.
    #[allow(clippy::too_many_arguments)]
    pub fn backward(
        &self,
        dx: &mut [f32],
        grad: &mut [f32],
        dy: &[f32],
        x: &[f32],
        t: usize,
        k: usize,
        n: usize,
    ) {
        if self.learned {
            matmul_add_dw(grad, dy, x, t, k, n);
        }
        match &self.values {
            Values::Floats(w) => model::matmul_add_dx(dx, dy, w, t, k, n),
            Values::Stored { .. } => self.slabs(k, n, |w, rows| {
                if rows.len() == n {
                    return model::matmul_add_dx_here(dx, dy, w, t, k, n);
                }
                let mut part = Aligned::to_overwrite(t * rows.len());
                for (dy, part) in dy.chunks(n).zip(part.chunks_mut(rows.len())) {
                    part.copy_from_slice(&dy[rows.clone()]);
                }
                model::matmul_add_dx_here(dx, &part, w, t, k, rows.len());
            }),
        }
        if let Some(p) = &self.pair {
            let (da, db) = grad.split_at_mut(p.rank * k);
            let low = p.low(x, p.a, t, k);
            matmul_add_dw(db, dy, &low, t, p.rank, n);
            let low = p.low(dy, &transpose(p.b, n, p.rank), t, n);
            matmul_add_dw(da, &low, x, t, k, p.rank);
            model::matmul_add_dx_here(dx, &low, p.a, t, k, p.rank);
        }
    }

    /// Hands `body` the weight's `n` rows of `k`, a slab of them at a time.
    fn slabs(&self, k: usize, n: usize, mut body: impl FnMut(&[f32], Range<usize>)) {
        let Values::Stored {
            source,
            tensor,
            first,
        } = &self.values
        else {
            unreachable!("only a stored weight is decoded");
        };
        let mut held = BUFFERS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop()
            .unwrap_or_default();
        let step = (SLAB / k).max(1);
        for at in (0..n).step_by(step) {
            let count = step.min(n - at);
            source
                .rows_into(*tensor, first + at, count, true, &mut held)
                .expect("the types were checked when the file was opened");
            body(&held, at..at + count);
        }
        BUFFERS.lock().unwrap_or_else(|e| e.into_inner()).push(held);
    }
}

/// Slabs' buffers between uses: as many as were ever needed at once.
static BUFFERS: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

impl Pair<'_> {
    /// `s · x[t, k] · mᵀ`, `m` being `[rank, k]`.
    fn low(&self, x: &[f32], m: &[f32], t: usize, k: usize) -> Aligned {
        let mut low = Aligned::to_overwrite(t * self.rank);
        model::matmul_here(&mut low, x, m, t, k, self.rank);
        for v in low.iter_mut() {
            *v *= self.scale;
        }
        low
    }
}

pub fn transpose(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0; m.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = m[r * cols + c];
        }
    }
    out
}
