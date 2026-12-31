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

//! The training loop: AdamW with decoupled weight decay, a warmup and
//! cosine schedule, global gradient clipping, and a checkpoint that a later
//! run can pick up from.
//!
//! Three details are worth stating because getting any of them wrong
//! produces a run that looks fine and learns badly:
//!
//! - **Weight decay is applied to matrices only.** Decaying a norm weight
//!   pulls it toward zero, and a norm weight at zero deletes the signal it
//!   scales.
//! - **The gradient is clipped by its global norm**, across every tensor at
//!   once, not per tensor. Per-tensor clipping changes the *direction* of
//!   the step, not just its length.
//! - **A share of every source is never trained on.** It is the validation
//!   set, a stream of its own ([`crate::pack`]): a validation loss measured
//!   on trained tokens measures nothing, and one measured on a single source
//!   says nothing about the others.

use crate::stages::{self, Stage, time};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use crate::aligned::Aligned;
use crate::model::TensorSpec;
use crate::moments::{self, Moments};
use crate::pack::{Group, Tokens, Validation};
use crate::windows::{Cursor, Windows};

/// Sequences a validation pass measures of each group. Enough to be stable,
/// few enough that it is not the run's main cost.
const VALIDATION_SEQUENCES: usize = 8;

#[derive(Debug, Clone)]
pub struct Options {
    pub steps: u64,
    /// Sequences per optimizer step.
    pub batch: usize,
    pub sequence: usize,
    pub peak_lr: f32,
    pub warmup: u64,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    /// Seconds between progress lines; `0` prints only the last step.
    pub log_every: u64,
    pub eval_every: u64,
    pub checkpoint_every: u64,
    /// Whether the weights are measured before the first step too: a model
    /// that starts from a file has a loss worth knowing there.
    pub validate_first: bool,
}

/// The bit of a packed id that marks a token not to be learned: the prompt
/// of a conversation, for one. No vocabulary comes near it.
pub const UNTRAINED: u32 = 1 << 31;

/// A target no loss is taken on.
pub const IGNORED: u32 = u32::MAX;

/// A window's first `sequence` ids as inputs, and the ids after each as the
/// targets, where those marked [`UNTRAINED`] are [`IGNORED`]. Borrowed when
/// nothing is marked.
pub fn inputs_and_targets(
    window: &[u32],
    sequence: usize,
) -> (std::borrow::Cow<'_, [u32]>, std::borrow::Cow<'_, [u32]>) {
    use std::borrow::Cow;
    let (inputs, targets) = (&window[..sequence], &window[1..=sequence]);
    if !window.iter().any(|&id| id & UNTRAINED != 0) {
        return (Cow::Borrowed(inputs), Cow::Borrowed(targets));
    }
    (
        Cow::Owned(inputs.iter().map(|&id| id & !UNTRAINED).collect()),
        Cow::Owned(
            targets
                .iter()
                .map(|&id| if id & UNTRAINED != 0 { IGNORED } else { id })
                .collect(),
        ),
    )
}

/// AdamW's per-parameter moments, and the step count they are corrected by.
pub struct Optimizer {
    /// How the two below are kept: as floats, or as bytes in their place.
    kept: Moments,
    first: Aligned,
    second: Aligned,
    pub step: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,
}

impl Optimizer {
    #[cfg(test)]
    pub fn new(parameters: usize) -> Self {
        Optimizer::create(parameters, Moments::F32).expect("memory for the moments")
    }

    /// A run's first step: both moments zero, where the run's state is kept.
    pub fn create(parameters: usize, kept: Moments) -> Result<Self> {
        let floats = kept.bytes(parameters).div_ceil(4);
        let moments = || Aligned::state(floats, Aligned::resident);
        Ok(Optimizer::resumed(kept, moments()?, moments()?, 0))
    }

    fn resumed(kept: Moments, first: Aligned, second: Aligned, step: u64) -> Self {
        Optimizer {
            kept,
            first,
            second,
            step,
            beta1: 0.9,
            // 0.95 rather than 0.999: a pretraining run's gradient
            // statistics move fast enough that a slower second moment lags
            // behind them.
            beta2: 0.95,
            eps: 1e-8,
        }
    }

    /// The global gradient norm, summed in a fixed order.
    ///
    /// `par_iter().sum()` folds in whatever order the work happened to
    /// split, which is a property of how threads stole from each other and
    /// not of the input — so two runs of the same seed disagree in the last
    /// bits. That would be harmless if it stayed there, but this number
    /// scales *every* gradient through the clip, so the difference is in
    /// the weights on the next step and compounding by the one after. A
    /// run with a fixed seed should be a run with a fixed answer.
    pub fn gradient_norm(grads: &[f32]) -> f32 {
        // Not covered by `the_same_seed_gives_the_same_weights_at_any_thread_count`:
        // a test-sized model's gradients fit in one chunk, so there is
        // nothing for the split to reorder. The check that covers it is
        // training a real model and hashing the file.
        let partials: Vec<f64> = grads
            .par_chunks(1 << 16)
            .map(|chunk| chunk.iter().map(|g| (*g as f64) * (*g as f64)).sum::<f64>())
            .collect();
        partials.iter().sum::<f64>().sqrt() as f32
    }

    /// One AdamW step over every parameter, decaying only the matrices.
    pub fn apply(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        specs: &[TensorSpec],
        lr: f32,
        weight_decay: f32,
        scale: f32,
    ) {
        self.step += 1;
        if self.kept != Moments::F32 {
            return self.apply_packed(params, grads, specs, lr, weight_decay, scale);
        }
        let correction1 = 1.0 - self.beta1.powi(self.step as i32);
        let correction2 = 1.0 - self.beta2.powi(self.step as i32);
        let (beta1, beta2, eps) = (self.beta1, self.beta2, self.eps);

        // A tensor at a time, or a window of one where the state is in files:
        // every core then works where the disk is being read.
        let window = if crate::aligned::on_disk() {
            STATE_WINDOW
        } else {
            usize::MAX
        };
        for (spec, range) in specs.iter().flat_map(|spec| {
            let end = spec.offset + spec.len();
            (spec.offset..end)
                .step_by(window)
                .map(move |at| (spec, at..end.min(at.saturating_add(window))))
        }) {
            let decay = if spec.is_matrix() { weight_decay } else { 0.0 };
            for state in [&*params, grads, &self.first, &self.second] {
                let after = range.end..(range.end + range.len()).min(state.len());
                crate::aligned::will_need(&state[after]);
            }
            params[range.clone()]
                .par_iter_mut()
                .zip(grads[range.clone()].par_iter())
                .zip(self.first[range.clone()].par_iter_mut())
                .zip(self.second[range].par_iter_mut())
                .for_each(|(((p, &g), m), v)| {
                    let g = g * scale;
                    *m = beta1 * *m + (1.0 - beta1) * g;
                    *v = beta2 * *v + (1.0 - beta2) * g * g;
                    let m_hat = *m / correction1;
                    let v_hat = *v / correction2;
                    *p -= lr * (m_hat / (v_hat.sqrt() + eps) + decay * *p);
                });
        }
    }
}

impl Optimizer {
    /// [`Optimizer::apply`] over moments that are not floats. Blocks of them
    /// follow one another whatever tensors they belong to.
    fn apply_packed(
        &mut self,
        params: &mut [f32],
        grads: &[f32],
        specs: &[TensorSpec],
        lr: f32,
        weight_decay: f32,
        scale: f32,
    ) {
        let mut decay: Vec<(usize, f32)> = specs
            .iter()
            .map(|spec| {
                let decay = if spec.is_matrix() { weight_decay } else { 0.0 };
                (spec.offset, decay)
            })
            .collect();
        decay.sort_by_key(|&(from, _)| from);
        let step = moments::Step {
            step: self.step,
            beta1: self.beta1,
            beta2: self.beta2,
            eps: self.eps,
            lr,
            scale,
            decay: &decay,
        };
        let (kept, total) = (self.kept, params.len());
        let window = if crate::aligned::on_disk() {
            STATE_WINDOW
        } else {
            total.next_multiple_of(STATE_WINDOW)
        };
        for at in (0..total).step_by(window.max(1)) {
            let end = total.min(at + window);
            let next = end..total.min(end + window);
            crate::aligned::will_need(&params[next.clone()]);
            crate::aligned::will_need(&grads[next.clone()]);
            for state in [&self.first, &self.second] {
                let floats = kept.bytes(next.start) / 4..kept.bytes(next.end).div_ceil(4);
                crate::aligned::will_need(&state[floats]);
            }
            let bytes = kept.bytes(at)..kept.bytes(end);
            moments::apply(
                kept,
                &step,
                at,
                &mut params[at..end],
                &grads[at..end],
                &mut bytemuck::cast_slice_mut(&mut self.first)[bytes.clone()],
                &mut bytemuck::cast_slice_mut(&mut self.second)[bytes],
            );
        }
    }
}

/// Floats of each part of the state worked on at once where it is in files.
/// A whole number of the moments' blocks.
const STATE_WINDOW: usize = 1 << 24;

/// The learning rate at `step`: linear warmup, then a cosine decay to a
/// tenth of the peak. The floor matters — a rate that reaches zero stops
/// the run learning before it stops running.
pub fn learning_rate(step: u64, options: &Options) -> f32 {
    let peak = options.peak_lr;
    if step < options.warmup {
        return peak * (step + 1) as f32 / options.warmup.max(1) as f32;
    }
    let progress = (step - options.warmup) as f32
        / (options.steps.saturating_sub(options.warmup)).max(1) as f32;
    let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress.min(1.0)).cos());
    peak * (0.1 + 0.9 * cosine)
}

/// What a progress line says, kept where a reporter running beside the
/// training loop can read it.
struct Status {
    /// Steps finished. The step in flight is this plus one.
    done: u64,
    /// The last finished step's numbers.
    loss: f32,
    lr: f32,
    norm: f32,
    /// Tokens since the last line, and when that line was printed.
    tokens: u64,
    window: Instant,
    /// Tokens over the whole run, for the closing line — which follows the
    /// last validation pass, and so has an empty window behind it.
    total: u64,
    /// Tokens this run has to get through in all. The estimate is against
    /// this, not against a count of steps.
    target: u64,
}

impl Status {
    /// One progress line, from whatever is known when it is asked for.
    ///
    /// `showing` is the step the line is about — the one in flight for a
    /// line printed while it runs, and the last one for the closing line.
    ///
    /// The rate and the estimate need at least one finished step to exist,
    /// so before that there is neither, which is itself the useful thing to
    /// say about a step that has been running for four minutes.
    fn line(&self, started: Instant, steps: u64, start_step: u64, showing: u64) -> String {
        let elapsed = started.elapsed();
        let mut out = format!("step {showing}/{steps}");
        if self.done > start_step {
            out += &format!(
                "  loss {:.4}  lr {:.2e}  |g| {:.3}",
                self.loss, self.lr, self.norm
            );
        }
        if self.total > 0 {
            // The window's rate while a window has something in it, and the
            // run's own when it does not. Never a zero that only means "no
            // sequence finished in the last minute".
            let rate = if self.tokens > 0 {
                self.tokens as f64 / self.window.elapsed().as_secs_f64()
            } else {
                self.total as f64 / elapsed.as_secs_f64()
            };
            out += &format!("  {}", format_rate(rate));
        }
        out += &format!("  elapsed {}", format_duration(elapsed.as_secs_f64()));
        if self.total > 0 {
            // Estimated from tokens, not from finished steps. Tokens are
            // counted as each sequence lands, so the estimate moves *during*
            // a step as well as at the end of one — which is the difference
            // between an estimate and a number that stands still for four
            // minutes and then jumps. It is against the run's own average
            // rate, so a slow patch shows up as the estimate lengthening
            // rather than as a rate the next line contradicts.
            let overall = self.total as f64 / elapsed.as_secs_f64();
            let left = self.target.saturating_sub(self.total) as f64;
            out += &format!("  eta {}", format_duration(left / overall));
        } else {
            out += "  eta after the first sequence";
        }
        // A run the system stops for want of memory says nothing more: the
        // last line says how close it was.
        if let Some(free) = available_memory() {
            out += &format!("  available {}", gib(free as usize));
        }
        out
    }
}

/// Prints a progress line every `interval` seconds until it is dropped.
///
/// A thread rather than a check at the top of the loop, because a step is
/// not a unit of time: at `2b` one takes minutes, and a loop that reports
/// between steps reports whenever it feels like it. What somebody watching
/// a run that lasts days wants to know is that it is still moving, on a
/// schedule they can predict.
struct Reporter {
    stop: Arc<AtomicBool>,
    thread: Option<thread::JoinHandle<()>>,
}

impl Reporter {
    fn start(
        status: Arc<Mutex<Status>>,
        interval: u64,
        started: Instant,
        steps: u64,
        start_step: u64,
    ) -> Option<Reporter> {
        if interval == 0 {
            return None;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = thread::spawn(move || {
            while !flag.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(250));
                let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
                if status.window.elapsed().as_secs() < interval {
                    continue;
                }
                let running = (status.done + 1).min(steps);
                println!("{}", status.line(started, steps, start_step, running));
                status.tokens = 0;
                status.window = Instant::now();
            }
        });
        Some(Reporter {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for Reporter {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn gib(bytes: usize) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// How many of a batch's sequences run at once, as `ORANGU_GGUF_SEQUENCES`
/// names it; `None` when it is unset or 0, and the count is measured
/// ([`sequences_measured`]).
fn sequences_named(batch: usize) -> Option<usize> {
    std::env::var("ORANGU_GGUF_SEQUENCES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .map(|n| n.min(batch.max(1)))
}

/// How many of a batch's sequences run at once after a first step that ran
/// one: `before` was available as it started and `low` the least during
/// it, so each sequence takes `before - low`, and `extra` more where it
/// needs a gradient buffer of its own. Half of what the step left over
/// `reserve` is spent on more sequences; the cache of intermediates grows
/// into the other half.
fn sequences_measured(
    batch: usize,
    before: usize,
    low: usize,
    reserve: usize,
    extra: usize,
) -> usize {
    let per = before.saturating_sub(low) + extra;
    let room = low.saturating_sub(reserve) / 2;
    (1 + room / per.max(1)).clamp(1, batch.max(1))
}

/// One step's gradient into `grads`, which is zero on the way in: each of
/// `windows` (`sequence + 1` tokens) passed from zero and the results added
/// in window order, so the sum is the same however many run at once.
/// `at_once` of them run side by side, the first of a step straight into
/// `grads` and the others into `spare`. `counted` is called after each.
/// Returns each window's loss, in order.
///
/// A model that reports its blocks ([`Network::block_ranges`]) is summed a
/// block at a time instead ([`block_gradient`]), and every window then has
/// a spare of its own.
#[allow(clippy::too_many_arguments)]
pub(crate) fn batch_gradient<N: Network>(
    model: &N,
    windows: &[Vec<u32>],
    sequence: usize,
    grads: &mut [f32],
    spare: &mut [Aligned],
    at_once: usize,
    counted: &(dyn Fn() + Sync),
) -> Vec<f32> {
    let blocks = model.block_ranges();
    if !blocks.is_empty() && !spare.is_empty() {
        return block_gradient(
            model, windows, sequence, grads, spare, at_once, counted, &blocks,
        );
    }
    let mut losses = Vec::with_capacity(windows.len());
    let mut next = 0;
    while next < windows.len() {
        let direct = next == 0;
        let room = (spare.len() + usize::from(direct)).min(at_once).max(1);
        let group = &windows[next..(next + room).min(windows.len())];
        let used = group.len() - usize::from(direct);
        let mut targets: Vec<&mut [f32]> = Vec::with_capacity(group.len());
        if direct {
            targets.push(&mut grads[..]);
        }
        // The spare buffers are zero: allocated so, and left so by the fold.
        for buffer in spare[..used].iter_mut() {
            targets.push(&mut buffer[..]);
        }
        losses.extend(
            targets
                .par_iter_mut()
                .zip(group.par_iter())
                .map(|(target, window)| {
                    let (inputs, targets) = inputs_and_targets(window, sequence);
                    let loss = model.pass(&inputs, &targets, Some(&mut **target));
                    counted();
                    loss
                })
                .collect::<Vec<f32>>(),
        );
        drop(targets);
        // One pass: each piece of the sum takes the buffers' pieces in
        // window order, and each buffer's piece is zeroed as it is read.
        time(Stage::GradientFold, || {
            const PIECE: usize = 1 << 14;
            let mut pieces: Vec<Vec<&mut [f32]>> = grads
                .chunks_mut(PIECE)
                .map(|sum| {
                    let mut piece = Vec::with_capacity(used + 1);
                    piece.push(sum);
                    piece
                })
                .collect();
            for buffer in spare[..used].iter_mut() {
                for (piece, part) in pieces.iter_mut().zip(buffer.chunks_mut(PIECE)) {
                    piece.push(part);
                }
            }
            pieces.into_par_iter().for_each(|mut piece| {
                let (sum, parts) = piece.split_first_mut().expect("the sum is first");
                for part in parts.iter_mut() {
                    for (s, p) in sum.iter_mut().zip(part.iter_mut()) {
                        *s += *p;
                        *p = 0.0;
                    }
                }
            });
        });
        next += group.len();
    }
    losses
}

/// [`batch_gradient`] a block at a time. Every window passes into a spare
/// of its own; each block's range is added into `grads` in window order as
/// soon as that window's backward is past the block and the window before
/// it has been added, and is then released, so a spare holds only the
/// blocks not yet added. A step's first window is copied rather than added,
/// as if it had been written into `grads`: the sum is the whole-sequence
/// fold's, bit for bit. The tensors of no block are folded after the
/// passes, in window order.
#[allow(clippy::too_many_arguments)]
fn block_gradient<N: Network>(
    model: &N,
    windows: &[Vec<u32>],
    sequence: usize,
    grads: &mut [f32],
    spare: &mut [Aligned],
    at_once: usize,
    counted: &(dyn Fn() + Sync),
    blocks: &[Range<usize>],
) -> Vec<f32> {
    let mut rest = Vec::new();
    let mut at = 0;
    for block in blocks {
        if at < block.start {
            rest.push(at..block.start);
        }
        at = block.end;
    }
    if at < grads.len() {
        rest.push(at..grads.len());
    }
    // A window's blocks were given back when they were added, and come
    // back as page faults at its next pass's first writes. A thread of its
    // own faults them in `ahead` blocks before the backward reaches them
    // (which runs from the last block down), off the passes' threads.
    let ahead = prefault_blocks();
    let (ask, asked) = std::sync::mpsc::channel::<(usize, usize)>();
    let mut losses = Vec::with_capacity(windows.len());
    let mut first = true;
    let mut next = 0;
    thread::scope(|scope| {
        // Moved in, so the faulting thread ends when the passes do.
        let ask = ask;
        let prefault = |buffer: &[f32], b: usize| {
            let range = &blocks[b];
            let at = buffer[range.clone()].as_ptr() as usize;
            let _ = ask.send((at, range.len()));
        };
        if ahead > 0 {
            scope.spawn(move || {
                for (at, len) in asked {
                    // SAFETY: the spares outlive the scope, and populating
                    // changes no value (see `aligned::populate`).
                    crate::aligned::populate(unsafe {
                        std::slice::from_raw_parts(at as *const f32, len)
                    });
                }
            });
        } else {
            drop(asked);
        }
        while next < windows.len() {
            let room = spare.len().min(at_once).max(1);
            let group = &windows[next..(next + room).min(windows.len())];
            let n = group.len();
            let fold = BlockFold::new(grads, blocks, n, first);
            losses.extend(
                spare[..n]
                    .par_iter_mut()
                    .zip(group.par_iter())
                    .enumerate()
                    .map(|(k, (buffer, window))| {
                        if ahead > 0 {
                            for b in blocks.len().saturating_sub(ahead)..blocks.len() {
                                prefault(buffer, b);
                            }
                        }
                        let (inputs, targets) = inputs_and_targets(window, sequence);
                        let loss = model.pass_blocks(&inputs, &targets, buffer, &|b, own| {
                            if ahead > 0 && b >= ahead {
                                prefault(own, b - ahead);
                            }
                            fold.block_done(k, b, own)
                        });
                        fold.finish(k, buffer.as_mut_ptr());
                        counted();
                        loss
                    })
                    .collect::<Vec<f32>>(),
            );
            fold.check_done();
            drop(fold);
            time(Stage::GradientFold, || {
                const PIECE: usize = 1 << 14;
                for range in &rest {
                    let mut pieces: Vec<Vec<&mut [f32]>> = grads[range.clone()]
                        .chunks_mut(PIECE)
                        .map(|sum| vec![sum])
                        .collect();
                    for buffer in spare[..n].iter_mut() {
                        for (piece, part) in pieces
                            .iter_mut()
                            .zip(buffer[range.clone()].chunks_mut(PIECE))
                        {
                            piece.push(part);
                        }
                    }
                    pieces.into_par_iter().for_each(|mut piece| {
                        let (sum, parts) = piece.split_first_mut().expect("the sum is first");
                        for (k, part) in parts.iter_mut().enumerate() {
                            if first && k == 0 {
                                sum.copy_from_slice(part);
                            } else {
                                for (s, p) in sum.iter_mut().zip(part.iter()) {
                                    *s += *p;
                                }
                            }
                            part.fill(0.0);
                        }
                    });
                }
            });
            first = false;
            next += n;
        }
    });
    losses
}

/// Blocks ahead of a window's backward whose pages are faulted in before it
/// writes them; 0 leaves the faults to the backward.
fn prefault_blocks() -> usize {
    std::env::var("ORANGU_GGUF_PREFAULT_BLOCKS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
}

/// Where a group of windows' blocks stand in [`block_gradient`]: block `b`
/// of window `k` is added once window `k` is past it and `next[b] == k`, by
/// window `k`'s own thread while its pass runs, or by whichever thread
/// finds it ready once that pass has ended. Nothing waits: a block not yet
/// ready is left to the thread that makes it so.
struct BlockFold<'a> {
    grads: *mut f32,
    blocks: &'a [Range<usize>],
    windows: usize,
    copy_first: bool,
    state: Mutex<FoldState>,
}

struct FoldState {
    /// Per block, the next window to add, and whether a thread is adding.
    next: Vec<usize>,
    busy: Vec<bool>,
    /// Per window and block, whether its backward is past the block.
    done: Vec<Vec<bool>>,
    /// Per window, its buffer once its pass has ended.
    ended: Vec<Option<usize>>,
}

// SAFETY: `grads` is written only a block's range at a time, by the one
// thread holding that block's `busy`; a window's buffer is read by another
// thread only after its pass has ended (`ended`).
unsafe impl Sync for BlockFold<'_> {}

impl<'a> BlockFold<'a> {
    fn new(
        grads: &'a mut [f32],
        blocks: &'a [Range<usize>],
        windows: usize,
        copy_first: bool,
    ) -> Self {
        BlockFold {
            grads: grads.as_mut_ptr(),
            blocks,
            windows,
            copy_first,
            state: Mutex::new(FoldState {
                next: vec![0; blocks.len()],
                busy: vec![false; blocks.len()],
                done: vec![vec![false; blocks.len()]; windows],
                ended: vec![None; windows],
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FoldState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Window `k` is past block `b`; `own` is its buffer.
    fn block_done(&self, k: usize, b: usize, own: &mut [f32]) {
        self.lock().done[k][b] = true;
        self.advance(Some((k, own)));
    }

    /// Window `k`'s pass has ended; `buffer` is its start.
    fn finish(&self, k: usize, buffer: *mut f32) {
        self.lock().ended[k] = Some(buffer as usize);
        self.advance(None);
    }

    /// Adds every block that is ready, in window order.
    fn advance(&self, mut own: Option<(usize, &mut [f32])>) {
        for (b, range) in self.blocks.iter().enumerate() {
            loop {
                let (k, ended) = {
                    let mut state = self.lock();
                    let k = state.next[b];
                    if state.busy[b] || k == self.windows || !state.done[k][b] {
                        break;
                    }
                    let mine = matches!(own, Some((m, _)) if m == k);
                    if !mine && state.ended[k].is_none() {
                        break;
                    }
                    state.busy[b] = true;
                    (k, if mine { None } else { state.ended[k] })
                };
                // SAFETY: this thread holds block `b`'s `busy`, and no
                // pass writes `grads`.
                let sum = unsafe {
                    std::slice::from_raw_parts_mut(self.grads.add(range.start), range.len())
                };
                let part: &mut [f32] = match (ended, own.as_mut()) {
                    // SAFETY: window `k`'s pass has ended, so nothing else
                    // holds its buffer, and only the holder of `busy`
                    // reads block `b` of it.
                    (Some(start), _) => unsafe {
                        std::slice::from_raw_parts_mut(
                            (start as *mut f32).add(range.start),
                            range.len(),
                        )
                    },
                    (None, Some((_, buffer))) => &mut buffer[range.clone()],
                    (None, None) => unreachable!("a window's own block comes with its buffer"),
                };
                const PIECE: usize = 1 << 14;
                let copy = self.copy_first && k == 0;
                sum.par_chunks_mut(PIECE)
                    .zip(part.par_chunks(PIECE))
                    .for_each(|(s, p)| {
                        if copy {
                            s.copy_from_slice(p);
                        } else {
                            for (s, p) in s.iter_mut().zip(p) {
                                *s += *p;
                            }
                        }
                    });
                crate::aligned::release(part);
                let mut state = self.lock();
                state.busy[b] = false;
                state.next[b] += 1;
            }
        }
    }

    /// Every block of every window has been added.
    fn check_done(&self) {
        let state = self.lock();
        assert!(
            state.next.iter().all(|&k| k == self.windows),
            "a block was left unfolded: {:?}",
            state.next
        );
    }
}

/// Called as a block's gradient becomes final: the block, and the buffer
/// the pass writes.
pub(crate) type BlockDone<'a> = dyn Fn(usize, &mut [f32]) + Sync + 'a;

/// Each block's range of a flat layout whose tensors of block `l` are named
/// `blk.{l}.…`: empty unless every block's tensors lie together, in block
/// order, and no other tensor lies among them.
pub(crate) fn ranges_by_block(specs: &[TensorSpec]) -> Vec<Range<usize>> {
    let block_of = |name: &str| -> Option<usize> {
        name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
    };
    let mut ranges: Vec<Range<usize>> = Vec::new();
    for spec in specs {
        let span = spec.offset..spec.offset + spec.len();
        let Some(b) = block_of(&spec.name) else {
            continue;
        };
        if b == ranges.len() {
            ranges.push(span);
        } else if b + 1 == ranges.len() && ranges[b].end == span.start {
            ranges[b].end = span.end;
        } else {
            return Vec::new();
        }
    }
    // Any other tensor inside a block's run would have left a gap in it.
    ranges
}

/// `MemAvailable` from `/proc/meminfo`, in bytes.
pub(crate) fn available_memory() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

/// Runs training to completion on the windows that come next,
/// checkpointing every `checkpoint_every` steps as it goes; the last step's
/// checkpoint is left to the caller.
#[allow(clippy::too_many_arguments)]
pub fn run<N: Network>(
    model: &mut N,
    optimizer: &mut Optimizer,
    tokens: &Tokens,
    validation: &Validation,
    order: &mut Windows,
    options: &Options,
    checkpoint: &Path,
    start_step: u64,
) -> Result<()> {
    let need = options.sequence + 1;

    let len = model.gradient_len();
    let mut grads = Aligned::state(len, Aligned::resident)?;
    let named = sequences_named(options.batch);
    // Unnamed, the first step runs one sequence and measures it.
    let mut at_once = named.unwrap_or(1);
    // A model folded a block at a time gives every sequence a buffer that
    // holds only its blocks not yet added, so it is not made resident.
    // Otherwise one for each sequence that runs beside the first; always
    // one when there is more than one sequence, so a step can make
    // progress.
    let by_block = !model.block_ranges().is_empty();
    let mut spare: Vec<Aligned> = if by_block {
        (0..at_once.max(1)).map(|_| Aligned::zeros(len)).collect()
    } else {
        (0..at_once
            .saturating_sub(1)
            .max(usize::from(options.batch > 1)))
            .map(|_| Aligned::resident(len))
            .collect()
    };
    if at_once > 1 {
        println!(
            "{at_once} of the batch's {} sequences run at once",
            options.batch
        );
    }
    crate::model::sample_memory();
    let started = Instant::now();
    let status = Arc::new(Mutex::new(Status {
        done: start_step,
        loss: 0.0,
        lr: 0.0,
        norm: 0.0,
        tokens: 0,
        window: started,
        total: 0,
        target: options.steps.saturating_sub(start_step)
            * (options.batch * options.sequence) as u64,
    }));
    let reporter = Reporter::start(
        Arc::clone(&status),
        options.log_every,
        started,
        options.steps,
        start_step,
    );

    // The steps that are reported on are the ones asked for; anything
    // before the loop is setup, not a step.
    if let Some(card) = crate::accel::card() {
        println!("large matrix products on {}", card.device.name);
    }
    if crate::bf16::enabled() {
        println!("matrix products on the processor in bf16, summed in f32");
    }
    stages::phase("graphics devices ready");
    if let Some(npu) = crate::npu::npu() {
        println!(
            "matrix products shared with the NPU ({} cores) where it measures faster",
            npu.cores()
        );
    }
    stages::phase("NPU checked");
    // The channel's gguf nodes free to train take sequences of every step.
    let mut links = crate::jobs::claim_for("train");
    stages::phase("channel checked");
    let names: Vec<String> = std::iter::once(crate::jobs::HERE.to_string())
        .chain(links.iter().map(|l| l.found.name.clone()))
        .collect();
    let mut by_node = vec![0usize; names.len()];
    let mut wire = crate::cotrain::Wire::new(crate::cotrain::Coding::from_env());
    // Copies a card kept of any earlier weights at these addresses are not
    // these.
    crate::accel::weights_changed();
    stages::reset();
    stages::phase("training starts");
    if options.validate_first
        && start_step == 0
        && options.eval_every > 0
        && let Some(held) = validate(model, validation, options)
    {
        println!("  before the first step: {held}");
    }
    // The step whose checkpoint is still to be written, and the windows
    // drawn by its end.
    let mut pending: Option<(u64, Cursor)> = None;
    for step in start_step..options.steps {
        // Folded a block at a time, the first window's gradient is copied
        // over the last step's, so one in a file is not written twice.
        if !(by_block && links.is_empty() && crate::aligned::on_disk()) {
            time(Stage::GradientZero, || grads.fill(0.0));
        }
        // The step's gradient is each sequence's own, taken from zero, added
        // up in sequence order: the same sum however many run at once.
        let windows: Vec<Vec<u32>> = (0..options.batch)
            .map(|_| order.next(tokens, need))
            .collect();
        let before = available_memory().map(|a| a as usize + crate::aligned::pooled());
        // A checkpoint the last step asked for is written while this one
        // computes its gradient, which only reads the weights; the update
        // below waits for it.
        let (losses, saved) = std::thread::scope(|scope| {
            let (reading, moments) = (&*model, &*optimizer);
            let saver = pending.take().map(|(at, drawn)| {
                scope.spawn(move || save(checkpoint, reading, moments, at, drawn))
            });
            // Counted per sequence rather than per step: at the sizes where a
            // step takes minutes, a step is too coarse a thing to measure a
            // rate with.
            let counted = || {
                let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
                status.tokens += options.sequence as u64;
                status.total += options.sequence as u64;
            };
            let losses = if links.is_empty() {
                by_node[0] += windows.len();
                Ok(batch_gradient(
                    reading,
                    &windows,
                    options.sequence,
                    &mut grads,
                    &mut spare,
                    at_once,
                    &counted,
                ))
            } else {
                let present: Vec<String> = links.iter().map(|l| l.found.name.clone()).collect();
                crate::cotrain::step(
                    reading,
                    &mut links,
                    &windows,
                    options.sequence,
                    &mut grads,
                    &mut spare,
                    at_once,
                    &counted,
                    &mut wire,
                )
                .map(|step| {
                    by_node[0] += step.ran[0];
                    for (name, count) in present.iter().zip(&step.ran[1..]) {
                        if let Some(at) = names.iter().position(|n| n == name) {
                            by_node[at] += count;
                        }
                    }
                    step.losses
                })
            };
            let saved = saver.map(|s| {
                s.join()
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("the checkpoint writer panicked")))
            });
            (losses, saved)
        });
        if let Some(saved) = saved {
            saved?;
        }
        let losses = losses?;
        let mut loss = 0.0f32;
        for l in losses {
            loss += l;
        }
        loss /= options.batch as f32;

        // One scale carries both the batch average and the clip, so the
        // gradient is only ever multiplied through once.
        let stepped = &grads[..model.params().len()];
        let norm =
            time(Stage::GradientNorm, || Optimizer::gradient_norm(stepped)) / options.batch as f32;
        let clip = if norm > options.grad_clip && norm > 0.0 {
            options.grad_clip / norm
        } else {
            1.0
        };
        let lr = learning_rate(step, options);
        time(Stage::Optimizer, || {
            let (params, specs) = model.parts();
            optimizer.apply(
                params,
                stepped,
                specs,
                lr,
                options.weight_decay,
                clip / options.batch as f32,
            );
        });

        if model.weights_change() {
            crate::accel::weights_changed();
        }
        let done = step + 1;
        stages::phase(&format!("step {done} done, loss {loss:.4}"));
        let short = crate::model::step_ended();
        if named.is_none()
            && step == start_step
            && let (Some(before), Some(low)) = (before, crate::model::last_low())
        {
            let extra = if by_block { 0 } else { len * 4 };
            let wider = sequences_measured(
                options.batch,
                before,
                low,
                crate::model::memory_reserve(),
                extra,
            );
            println!(
                "step {done}: a sequence took {}, the least available was {} over a reserve of {}",
                gib(before.saturating_sub(low)),
                gib(low),
                gib(crate::model::memory_reserve())
            );
            if wider > at_once {
                let make = if by_block {
                    Aligned::zeros
                } else {
                    Aligned::resident
                };
                let want = if by_block { wider } else { wider - 1 };
                while spare.len() < want {
                    spare.push(make(len));
                }
                at_once = wider;
            }
            println!(
                "{at_once} of the batch's {} sequences run at once",
                options.batch
            );
        }
        if short || crate::model::refused_since() > 0 {
            eprintln!(
                "orangu-gguf: step {done}: the least available was {}; activations kept up to {} MiB \
                 to leave {} MiB of memory free",
                crate::model::last_low().map_or_else(|| "unknown".into(), gib),
                crate::model::cache_limit() >> 20,
                crate::model::memory_reserve() >> 20
            );
        }
        {
            let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
            status.done = done;
            status.loss = loss;
            status.lr = lr;
            status.norm = norm;
        }
        if options.eval_every > 0 && (done % options.eval_every == 0 || done == options.steps) {
            let held = validate(model, validation, options);
            if let Some(held) = &held {
                println!("  {held}");
            }
            if let Some(head) = held.and_then(|h| h.head) {
                println!(
                    "  MTP head loss {:.4}, its choice the model's own at {:.1}% of positions",
                    head.loss,
                    head.agreed * 100.0
                );
            }
            // The validation pass is not training, so it does not count
            // against the rate the next line reports.
            let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
            status.tokens = 0;
            status.window = Instant::now();
        }
        // The last step's checkpoint is the caller's, written beside the
        // model file.
        if options.checkpoint_every > 0
            && done % options.checkpoint_every == 0
            && done < options.steps
        {
            pending = Some((done, order.cursor()));
        }
    }

    // The last line is printed here rather than by the reporter, so a run
    // never ends on a line that is up to an interval out of date.
    drop(reporter);
    let mut status = status.lock().unwrap_or_else(|e| e.into_inner());
    // The closing line is about the run, not about the last window — which
    // the final validation pass has usually just emptied.
    status.tokens = 0;
    println!(
        "{}",
        status.line(started, options.steps, start_step, status.done)
    );
    if names.len() > 1 {
        for (name, count) in names.iter().zip(&by_node) {
            println!("train: {name} ran {count} sequences");
        }
    }
    print!("{}", stages::report(started.elapsed().as_secs_f64()));
    eprint!("{}", crate::accel::balance_report());
    if at_once > 1 && stages::enabled() {
        println!("(stage times add up over the {at_once} sequences that run at once)");
    }
    Ok(())
}

/// How a model does on the text held back.
#[derive(Debug, Clone, PartialEq)]
pub struct Held {
    /// The mean loss, each group weighted by how much of it is held back,
    /// which is its share of the corpus.
    pub loss: f32,
    pub groups: Vec<(Group, f32)>,
    pub head: Option<HeadScore>,
}

impl std::fmt::Display for Held {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "validation loss {:.4}", self.loss)?;
        if self.groups.len() > 1 {
            let groups: Vec<String> = self
                .groups
                .iter()
                .map(|(group, loss)| format!("{} {loss:.4}", group.name()))
                .collect();
            write!(f, " ({})", groups.join(", "))?;
        }
        Ok(())
    }
}

/// The loss over windows of each group of the text held back; `None` when
/// none is. Fixed offsets, so two runs measure the same thing and the number
/// is comparable across steps.
pub fn validate<N: Network>(model: &N, held: &Validation, options: &Options) -> Option<Held> {
    let tokens = held.tokens.as_ref()?;
    let mut groups = Vec::new();
    let (mut total, mut weight) = (0.0f64, 0.0f64);
    let mut heads: Option<(f64, f64)> = None;
    for (group, range) in &held.groups {
        // A group shorter than a window is one window.
        let need = (options.sequence + 1).min(range.len());
        if need < 2 {
            continue;
        }
        let count = VALIDATION_SEQUENCES.min(range.len() / need);
        let stride = (range.len() - need) / count;
        let share = range.len() as f64;
        let mut sum = 0.0f32;
        for i in 0..count {
            let window = tokens.window(range.start + i * stride, need);
            let (inputs, targets) = inputs_and_targets(&window, need - 1);
            let (loss, head) = model.evaluate(&inputs, &targets);
            sum += loss;
            if let Some(h) = head {
                let sums = heads.get_or_insert_default();
                sums.0 += h.loss as f64 * share / count as f64;
                sums.1 += h.agreed as f64 * share / count as f64;
            }
        }
        let loss = sum / count as f32;
        groups.push((*group, loss));
        total += loss as f64 * share;
        weight += share;
    }
    (!groups.is_empty()).then(|| Held {
        loss: (total / weight) as f32,
        groups,
        head: heads.map(|(loss, agreed)| HeadScore {
            loss: (loss / weight) as f32,
            agreed: (agreed / weight) as f32,
        }),
    })
}

/// How a multi-token-prediction head does over a pass.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HeadScore {
    /// Its cross-entropy on the next token.
    pub loss: f32,
    /// The share of positions at which its most likely token is the
    /// model's: what greedy decoding would accept of its drafts.
    pub agreed: f32,
}

/// A model the loop trains: its tensors, its parameters, one pass, and its
/// shape as a checkpoint carries it.
pub trait Network: Sized + Sync {
    type Config: Clone + PartialEq + std::fmt::Debug;
    /// The checkpoint's version field: which model `cfg` describes.
    fn kind(cfg: &Self::Config) -> u32;
    fn config(&self) -> &Self::Config;
    fn params(&self) -> &[f32];
    /// The parameters to step, beside the tensors they belong to.
    fn parts(&mut self) -> (&mut [f32], &[TensorSpec]);
    /// Floats a pass's gradient takes: the parameters', and after them any
    /// it forms and no step uses.
    fn gradient_len(&self) -> usize {
        self.params().len()
    }
    /// Whether a step changes the model's large weights, so a device's copy
    /// of them lasts no longer than a step.
    fn weights_change(&self) -> bool {
        true
    }
    /// The cross-entropy of predicting `targets`, with the gradient of the
    /// training objective added into `grads` when one is supplied.
    fn pass(&self, inputs: &[u32], targets: &[u32], grads: Option<&mut [f32]>) -> f32;
    /// The cross-entropy of predicting `targets`, and how the model's
    /// multi-token-prediction head does, if it has one.
    fn evaluate(&self, inputs: &[u32], targets: &[u32]) -> (f32, Option<HeadScore>);
    /// The ranges of the flat gradient that are each one block's own: only
    /// that block's backward writes there. Empty when the model reports
    /// none, and a step then folds whole sequences.
    fn block_ranges(&self) -> Vec<Range<usize>> {
        Vec::new()
    }
    /// [`Network::pass`] into `grads`, calling `block_done(b, grads)` as
    /// soon as block `b`'s range of `grads` is final.
    fn pass_blocks(
        &self,
        inputs: &[u32],
        targets: &[u32],
        grads: &mut [f32],
        block_done: &BlockDone<'_>,
    ) -> f32 {
        let loss = self.pass(inputs, targets, Some(&mut *grads));
        for b in 0..self.block_ranges().len() {
            block_done(b, grads);
        }
        loss
    }
    /// The parameters a model of `cfg` trains.
    fn parameters(cfg: &Self::Config) -> Result<usize>;
    /// A model of `cfg` holding `params`.
    fn assemble(cfg: Self::Config, params: Aligned) -> Result<Self>;
    fn write_config(out: &mut impl Write, cfg: &Self::Config) -> Result<()>;
    /// The shape [`Network::write_config`] wrote for a model of `kind`.
    fn read_config(kind: u32, input: &mut impl Read) -> Result<Self::Config>;
}

/// The name of the model a checkpoint's version field says it holds.
fn kind_name(kind: u32) -> String {
    let beside = crate::model4::beside_a_file(kind);
    let name = match crate::model4::Arch::of_kind(kind & !beside) {
        Some((arch, false)) => arch.name().to_string(),
        Some((arch, true)) => format!("{}-with-MTP-head", arch.name()),
        None if kind == 1 => "qwen3".to_string(),
        None => "unknown".to_string(),
    };
    if beside == 0 {
        name
    } else {
        format!("{name} LoRA")
    }
}

const CHECKPOINT_MAGIC: &[u8; 8] = b"ORANGUCK";
const CURSOR_MAGIC: &[u8; 8] = b"ORANGUWM";

/// Writes the checkpoint to a temporary file and renames it into place, so
/// an interrupted write cannot leave a half-written checkpoint where a
/// complete one used to be.
///
/// The windows drawn so far come last, where a reader that does not know
/// them leaves them.
pub fn save<N: Network>(
    path: &Path,
    model: &N,
    optimizer: &Optimizer,
    step: u64,
    drawn: Cursor,
) -> Result<()> {
    let temporary: PathBuf = path.with_extension("tmp");
    {
        let file = File::create(&temporary)
            .with_context(|| format!("creating {}", temporary.display()))?;
        let mut out = BufWriter::with_capacity(4 << 20, file);
        out.write_all(CHECKPOINT_MAGIC)?;
        out.write_all(&N::kind(model.config()).to_le_bytes())?;
        out.write_all(&step.to_le_bytes())?;
        N::write_config(&mut out, model.config())?;
        write_floats(&mut out, model.params())?;
        let parameters = model.params().len();
        write_moment(&mut out, optimizer.kept, &optimizer.first, parameters)?;
        write_moment(&mut out, optimizer.kept, &optimizer.second, parameters)?;
        out.write_all(CURSOR_MAGIC)?;
        for field in [drawn.drawn, drawn.sequence, drawn.tokens, drawn.mix] {
            out.write_all(&field.to_le_bytes())?;
        }
        out.flush()?;
    }
    fs::rename(&temporary, path)
        .with_context(|| format!("renaming {} into place", temporary.display()))?;
    let written = fs::metadata(path).map_or(0, |m| m.len());
    stages::phase(&format!(
        "checkpoint at step {step} written, {:.0} MB",
        written as f64 / 1e6
    ));
    Ok(())
}

/// The step a checkpoint reached, without the weights behind it. A caller
/// deciding whether a checkpoint is in the way should not have to read the
/// whole thing to find out — nor know which model it holds.
pub fn peek(path: &Path) -> Result<u64> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut input = BufReader::with_capacity(1 << 12, file);
    let (_, step) = read_header(&mut input, path)?;
    Ok(step)
}

/// The windows drawn by the run a checkpoint is of, or `None` for one that
/// does not say.
pub fn drawn(path: &Path) -> Result<Option<Cursor>> {
    const BYTES: i64 = 8 + 4 * 8;
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    if file.metadata()?.len() < BYTES as u64 {
        return Ok(None);
    }
    file.seek(SeekFrom::End(-BYTES))?;
    if &read_bytes::<8>(&mut file)? != CURSOR_MAGIC {
        return Ok(None);
    }
    Ok(Some(Cursor {
        drawn: read_u64(&mut file)?,
        sequence: read_u64(&mut file)?,
        tokens: read_u64(&mut file)?,
        mix: read_u64(&mut file)?,
    }))
}

/// Magic, the model kind and the step. Shared so `peek` and `load` cannot
/// drift apart on the layout.
fn read_header(input: &mut impl Read, path: &Path) -> Result<(u32, u64)> {
    let mut magic = [0u8; 8];
    input.read_exact(&mut magic)?;
    if &magic != CHECKPOINT_MAGIC {
        bail!("{} is not a checkpoint", path.display());
    }
    let kind = read_u32(input)?;
    let step = read_u64(input)?;
    Ok((kind, step))
}

/// Reads a checkpoint back, refusing one that was written for a different
/// model — resuming into a mismatched architecture would produce weights
/// that are numerically fine and completely meaningless. The moments are kept
/// as `kept` from here on, whatever the checkpoint has.
pub fn load<N: Network>(
    path: &Path,
    expected: &N::Config,
    kept: Moments,
) -> Result<(N, Optimizer, u64)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut input = BufReader::with_capacity(4 << 20, file);

    let (kind, step) = read_header(&mut input, path)?;
    let wanted = N::kind(expected);
    if kind != wanted {
        bail!(
            "{} holds a {} model, and this run trains a {} one — delete it or change the \
             manifest back",
            path.display(),
            kind_name(kind),
            kind_name(wanted)
        );
    }
    let cfg = N::read_config(kind, &mut input)?;
    if cfg != *expected {
        bail!(
            "{} holds a different model than this run asks for — delete it or change the options back\n  checkpoint: {cfg:?}\n  requested:  {expected:?}",
            path.display()
        );
    }
    let total = N::parameters(&cfg)?;
    let truncated = || format!("{} is truncated", path.display());
    let params = read_floats(&mut input, total)?.with_context(truncated)?;
    let (first, had) = read_moment(&mut input, total, kept, false)?.with_context(truncated)?;
    let (second, _) = read_moment(&mut input, total, kept, true)?.with_context(truncated)?;
    if had != kept {
        println!(
            "the checkpoint's moments are {}, kept as {} from here on",
            had.name(),
            kept.name()
        );
    }
    let optimizer = Optimizer::resumed(kept, first, second, step);
    // As asked for: the same model, where this run has its files.
    Ok((N::assemble(expected.clone(), params)?, optimizer, step))
}

fn write_floats(out: &mut impl Write, values: &[f32]) -> Result<()> {
    out.write_all(&(values.len() as u64).to_le_bytes())?;
    // A little-endian float's bytes are its file bytes: written where they
    // lie.
    if cfg!(target_endian = "little") {
        out.write_all(bytemuck::cast_slice(values))?;
        return Ok(());
    }
    // Chunked rather than one allocation the size of the model.
    let mut buffer = Vec::with_capacity(1 << 20);
    for chunk in values.chunks(1 << 18) {
        buffer.clear();
        for value in chunk {
            buffer.extend_from_slice(&value.to_le_bytes());
        }
        out.write_all(&buffer)?;
    }
    Ok(())
}

/// Where a moment's count says how it is kept. `f32` is zero there, so such a
/// moment is written as any other floats are.
const KEPT_SHIFT: u32 = 56;

fn write_moment(out: &mut impl Write, kept: Moments, moment: &[f32], n: usize) -> Result<()> {
    if kept == Moments::F32 {
        return write_floats(out, moment);
    }
    out.write_all(&(n as u64 | kept.code() << KEPT_SHIFT).to_le_bytes())?;
    out.write_all(&bytemuck::cast_slice(moment)[..kept.bytes(n)])?;
    Ok(())
}

/// The moment of `expected` parameters that comes next, as `kept`, and how the
/// checkpoint has it; `None` when it has another number of them there.
fn read_moment(
    input: &mut impl Read,
    expected: usize,
    kept: Moments,
    second: bool,
) -> Result<Option<(Aligned, Moments)>> {
    /// Parameters read at a time: whole blocks, and a whole number of floats.
    const PART: usize = moments::BLOCK << 12;
    let count = read_u64(input)?;
    let Some(had) = Moments::of_code(count >> KEPT_SHIFT) else {
        return Ok(None);
    };
    if count & ((1 << KEPT_SHIFT) - 1) != expected as u64 {
        return Ok(None);
    }
    let mut out = Aligned::state(kept.bytes(expected).div_ceil(4), Aligned::zeros)?;
    let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
    let mut buffer = vec![0u8; had.bytes(PART)];
    for at in (0..expected).step_by(PART) {
        let end = expected.min(at + PART);
        let buffer = &mut buffer[..had.bytes(end - at)];
        input.read_exact(buffer)?;
        let to = &mut bytes[kept.bytes(at)..kept.bytes(end)];
        if had == kept && (had != Moments::F32 || cfg!(target_endian = "little")) {
            to.copy_from_slice(buffer);
        } else {
            had.convert(buffer, kept, to, end - at, second);
        }
    }
    Ok(Some((out, had)))
}

/// The `expected` floats that come next, read where the run's state is kept;
/// `None` when the checkpoint has another number of them there.
fn read_floats(input: &mut impl Read, expected: usize) -> Result<Option<Aligned>> {
    if read_u64(input)? as usize != expected {
        return Ok(None);
    }
    let mut values = Aligned::state(expected, Aligned::zeros)?;
    let mut buffer = vec![0u8; 1 << 20];
    for part in values.chunks_mut(buffer.len() / 4) {
        let bytes = &mut buffer[..part.len() * 4];
        input.read_exact(bytes)?;
        for (value, b) in part.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *value = f32::from_le_bytes(*b);
        }
    }
    Ok(Some(values))
}

pub(crate) fn read_bytes<const N: usize>(input: &mut impl Read) -> Result<[u8; N]> {
    let mut buffer = [0u8; N];
    input.read_exact(&mut buffer)?;
    Ok(buffer)
}

pub(crate) fn read_u32(input: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(read_bytes(input)?))
}

pub(crate) fn read_u64(input: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(read_bytes(input)?))
}

/// `3d:1h:2m:3s`. Every unit is always present, so the fields line up between
/// one progress line and the next, and each one names itself — a run measured
/// in days should not depend on the reader counting colons.
pub fn format_duration(seconds: f64) -> String {
    if !seconds.is_finite() || seconds < 0.0 {
        return "--d:--h:--m:--s".to_string();
    }
    let total = seconds as u64;
    format!(
        "{}d:{}h:{}m:{}s",
        total / 86_400,
        (total % 86_400) / 3600,
        (total % 3600) / 60,
        total % 60
    )
}

pub fn format_rate(tokens_per_second: f64) -> String {
    if tokens_per_second >= 1000.0 {
        format!("{:.1}k tok/s", tokens_per_second / 1000.0)
    } else {
        format!("{tokens_per_second:.0} tok/s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model4::{Arch, Model, tests::tiny_of};
    use crate::windows::Mix;

    /// A step's gradient and losses are the same, to the bit, whether its
    /// sequences run one at a time or several at once.
    #[test]
    fn sequences_are_sized_from_the_first_steps_low_point() {
        const GIB: usize = 1 << 30;
        // 8 GiB a sequence; 10 left over a 4 GiB reserve, half of it spent.
        assert_eq!(sequences_measured(32, 20 * GIB, 12 * GIB, 4 * GIB, 0), 1);
        // 1 GiB a sequence and 2 of gradient: 3 each into 8 of room.
        assert_eq!(
            sequences_measured(32, 21 * GIB, 20 * GIB, 4 * GIB, 2 * GIB),
            3
        );
        // Below the reserve, one; never past the batch.
        assert_eq!(sequences_measured(32, 10 * GIB, 2 * GIB, 4 * GIB, 0), 1);
        assert_eq!(sequences_measured(2, 50 * GIB, 49 * GIB, 4 * GIB, 0), 2);
    }

    #[test]
    fn a_step_is_the_same_however_many_sequences_run_at_once() {
        let model = crate::model4::Model::new(crate::model4::tests::tiny(), 3);
        let vocab = model.cfg.vocab;
        let sequence = 24;
        let windows: Vec<Vec<u32>> = (0..4)
            .map(|w| {
                (0..=sequence)
                    .map(|i| ((w * 13 + i * 7 + i * i) % vocab) as u32)
                    .collect()
            })
            .collect();
        let len = model.gradient_len();
        let step = |at_once: usize| {
            let mut grads = Aligned::zeros(len);
            let mut spare: Vec<Aligned> = (0..at_once).map(|_| Aligned::zeros(len)).collect();
            let losses = batch_gradient(
                &model,
                &windows,
                sequence,
                &mut grads,
                &mut spare,
                at_once,
                &|| {},
            );
            (grads.to_vec(), losses)
        };
        let (one, losses) = step(1);
        assert!(one.iter().any(|g| *g != 0.0));
        for at_once in 2..=4 {
            let (many, many_losses) = step(at_once);
            assert_eq!(
                many.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
                one.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
                "{at_once} at once"
            );
            assert_eq!(
                many_losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>(),
                losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    /// Folded a block at a time, a step is each window passed alone from
    /// zero and the results summed in window order, bit for bit — also when
    /// the windows outnumber those run at once.
    #[test]
    fn a_step_folded_by_block_is_the_windows_summed_in_order() {
        let model = crate::model4::Model::new(crate::model4::tests::tiny(), 5);
        assert_eq!(model.block_ranges().len(), model.cfg.layers);
        let vocab = model.cfg.vocab;
        let sequence = 20;
        let windows: Vec<Vec<u32>> = (0..5)
            .map(|w| {
                (0..=sequence)
                    .map(|i| ((w * 11 + i * 5 + i * i) % vocab) as u32)
                    .collect()
            })
            .collect();
        let len = model.gradient_len();
        let mut expected = vec![0.0f32; len];
        for (w, window) in windows.iter().enumerate() {
            let mut alone = Aligned::zeros(len);
            model.pass(&window[..sequence], &window[1..], Some(&mut alone));
            for (e, a) in expected.iter_mut().zip(alone.iter()) {
                *e = if w == 0 { *a } else { *e + *a };
            }
        }
        for at_once in [2, 3] {
            let mut grads = Aligned::zeros(len);
            let mut spare: Vec<Aligned> = (0..at_once).map(|_| Aligned::zeros(len)).collect();
            batch_gradient(
                &model,
                &windows,
                sequence,
                &mut grads,
                &mut spare,
                at_once,
                &|| {},
            );
            assert_eq!(
                grads.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|g| g.to_bits()).collect::<Vec<_>>(),
                "{at_once} at once"
            );
            for buffer in &spare {
                assert!(buffer.iter().all(|&v| v == 0.0), "a spare was left dirty");
            }
        }
    }

    /// Blocks are found only when each lies together and in order.
    #[test]
    fn block_ranges_need_whole_blocks_in_order() {
        let spec = |name: &str, offset: usize, len: u64| TensorSpec {
            name: name.into(),
            offset,
            dims: vec![len],
        };
        let whole = [
            spec("token_embd.weight", 0, 4),
            spec("blk.0.a", 4, 2),
            spec("blk.0.b", 6, 3),
            spec("blk.1.a", 9, 5),
            spec("output.weight", 14, 4),
        ];
        assert_eq!(ranges_by_block(&whole), vec![4..9, 9..14]);
        let split = [
            spec("blk.0.a", 0, 2),
            spec("shared", 2, 1),
            spec("blk.0.b", 3, 2),
        ];
        assert!(ranges_by_block(&split).is_empty());
        let interleaved = [
            spec("blk.0.a", 0, 2),
            spec("blk.1.a", 2, 2),
            spec("blk.0.b", 4, 2),
        ];
        assert!(ranges_by_block(&interleaved).is_empty());
    }

    fn options(steps: u64) -> Options {
        Options {
            validate_first: false,
            steps,
            batch: 1,
            sequence: 16,
            peak_lr: 3e-3,
            warmup: 5,
            weight_decay: 0.1,
            grad_clip: 1.0,
            seed: 1,
            log_every: 0,
            eval_every: 0,
            checkpoint_every: 0,
        }
    }

    #[test]
    fn the_schedule_warms_up_then_decays_to_a_floor() {
        let options = options(1000);
        assert!(learning_rate(0, &options) < options.peak_lr);
        assert!((learning_rate(4, &options) - options.peak_lr).abs() < 1e-9);
        assert!(learning_rate(500, &options) < options.peak_lr);
        let end = learning_rate(999, &options);
        assert!(end > 0.0, "the rate must not reach zero");
        assert!(end < options.peak_lr * 0.15);
    }

    /// The check that the whole pipeline exists for: with real gradients
    /// and a real optimizer, the loss on a fixed sequence has to fall from
    /// the uniform-guess loss to near nothing.
    /// The same seed has to give the same weights — on any number of
    /// threads, and not just to four decimals.
    ///
    /// Comparing one width against another is what makes this catch
    /// anything: a reduction that sums in whatever order the work happened
    /// to split is *stable* while a pool is idle, so running it twice at
    /// the same width can agree by luck. Changing the width changes the
    /// split, and anything that sums in split order says so immediately.
    /// The difference lands in the weights, where every later step
    /// amplifies it.
    #[test]
    fn the_same_seed_gives_the_same_weights_at_any_thread_count() {
        fn train_a_little(arch: Arch) -> Vec<f32> {
            let mut model = Model::new(tiny_of(arch), 5);
            let mut optimizer = Optimizer::new(model.layout.total);
            let options = options(12);
            let tokens: Vec<u32> = (0..129).map(|i| (i * 7 % 11) as u32).collect();
            let mut grads = Aligned::zeros(model.layout.total);
            for step in 0..options.steps {
                grads.fill(0.0);
                model.forward_backward(&tokens[..128], &tokens[1..], Some(&mut grads));
                let norm = Optimizer::gradient_norm(&grads);
                let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                optimizer.apply(
                    &mut model.params,
                    &grads,
                    &model.layout.specs,
                    learning_rate(step, &options),
                    options.weight_decay,
                    clip,
                );
            }
            model.params.to_vec()
        }

        for arch in Arch::ALL {
            let at = |threads: usize| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| train_a_little(arch))
            };
            let (first, second) = (at(1), at(8));
            let differing = first
                .iter()
                .zip(second.iter())
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(
                differing,
                0,
                "{}: {differing} of {} weights differ",
                arch.name(),
                first.len()
            );
        }
    }

    #[test]
    fn training_drives_the_loss_down() {
        for arch in Arch::ALL {
            let mut model = Model::new(tiny_of(arch), 5);
            let mut optimizer = Optimizer::new(model.layout.total);
            let options = options(400);

            let tokens: Vec<u32> = (0..33).map(|i| (i * 5 % 11) as u32).collect();
            let inputs = &tokens[..32];
            let targets = &tokens[1..];

            let mut grads = Aligned::zeros(model.layout.total);
            let start = model.pass(inputs, targets, None);
            for step in 0..options.steps {
                grads.fill(0.0);
                model.forward_backward(inputs, targets, Some(&mut grads));
                let norm = Optimizer::gradient_norm(&grads);
                let clip = if norm > 1.0 { 1.0 / norm } else { 1.0 };
                optimizer.apply(
                    &mut model.params,
                    &grads,
                    &model.layout.specs,
                    learning_rate(step, &options),
                    options.weight_decay,
                    clip,
                );
            }
            let end = model.pass(inputs, targets, None);
            assert!(
                start > 2.0 && end < 0.5,
                "{}: loss went from {start} to {end}; it should start near ln(11) = 2.4 and end near zero",
                arch.name()
            );
        }
    }

    #[test]
    fn a_checkpoint_round_trips_and_refuses_a_different_shape() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint.bin");
        let cfg = tiny_of(Arch::Qwen35Moe);
        let mut model = Model::new(cfg.clone(), 2);
        let mut optimizer = Optimizer::new(model.layout.total);

        // Move the moments off zero so the round trip has something to
        // prove.
        let grads = vec![0.01f32; model.layout.total];
        optimizer.apply(
            &mut model.params,
            &grads,
            &model.layout.specs,
            1e-3,
            0.1,
            1.0,
        );
        let cursor = Cursor {
            drawn: 14,
            sequence: 32,
            tokens: 1000,
            mix: 9,
        };
        save(&path, &model, &optimizer, 7, cursor).unwrap();
        assert_eq!(drawn(&path).unwrap(), Some(cursor));

        let (restored, restored_optimizer, step) =
            load::<Model>(&path, &cfg, Moments::F32).unwrap();
        assert_eq!(step, 7);
        assert_eq!(restored_optimizer.step, 7);
        assert_eq!(&restored.params[..], &model.params[..]);
        assert_eq!(&restored_optimizer.first[..], &optimizer.first[..]);
        assert_eq!(&restored_optimizer.second[..], &optimizer.second[..]);

        let mut other = cfg.clone();
        other.layers += 1;
        let err = match load::<Model>(&path, &other, Moments::F32) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("a checkpoint for another shape of model was accepted"),
        };
        assert!(err.contains("different model"), "{err}");
    }

    /// Weight decay must leave the norms alone.
    #[test]
    fn decay_touches_matrices_only() {
        for kept in [Moments::F32, Moments::Bf16, Moments::Byte] {
            let cfg = tiny_of(Arch::Qwen35Moe);
            let mut model = Model::new(cfg, 4);
            let mut optimizer = Optimizer::create(model.layout.total, kept).unwrap();
            let before = model.params.to_vec();
            let norm_offset = model.layout.layers[0].attn_mix.norm;
            let crate::model4::FfnOffsets::Moe(moe) = model.layout.layers[0].ffn else {
                unreachable!("its blocks route experts");
            };
            let matrix_offset = moe.router;
            model.params[norm_offset] = 1.0;
            model.params[matrix_offset] = 1.0;

            let grads = vec![0.0f32; model.layout.total];
            optimizer.apply(
                &mut model.params,
                &grads,
                &model.layout.specs,
                0.1,
                0.5,
                1.0,
            );
            assert_eq!(model.params[norm_offset], 1.0);
            assert!(model.params[matrix_offset] < 1.0);
            // Every tensor, and not its neighbours that share a block with it.
            for spec in &model.layout.specs {
                for (i, &was) in before.iter().enumerate().skip(spec.offset).take(spec.len()) {
                    if i == norm_offset || i == matrix_offset {
                        continue;
                    }
                    let wanted = if spec.is_matrix() {
                        was - 0.1 * (0.5 * was)
                    } else {
                        was
                    };
                    assert_eq!(model.params[i], wanted, "{} {}", kept.name(), spec.name);
                }
            }
        }
    }

    /// A gradient with a size of its own for every tensor, another each step.
    fn gradient(model: &Model, step: u32) -> Vec<f32> {
        let mut out = vec![0.0; model.layout.total];
        for (n, spec) in model.layout.specs.iter().enumerate() {
            let part = &mut out[spec.offset..spec.offset + spec.len()];
            for (i, value) in (spec.offset..).zip(part) {
                let x = (i as u32 ^ step << 20).wrapping_mul(0x9E37_79B1) >> 8;
                let noise = x as f32 / (1 << 23) as f32 - 1.0;
                *value = (noise + 0.3) * 10f32.powi(-(n as i32 % 5));
            }
        }
        out
    }

    fn steps(model: &mut Model, optimizer: &mut Optimizer, steps: std::ops::Range<u32>) {
        for step in steps {
            let grads = gradient(model, step);
            let specs = model.layout.specs.clone();
            optimizer.apply(&mut model.params, &grads, &specs, 1e-3, 0.1, 1.0);
        }
    }

    /// Shorter moments take the weights the same way the floats do, and any
    /// number of threads agree.
    #[test]
    fn shorter_moments_follow_the_floats() {
        let start = Model::new(tiny_of(Arch::Qwen35Moe), 5);
        let run = |kept| {
            let mut model = Model::new(tiny_of(Arch::Qwen35Moe), 5);
            let mut optimizer = Optimizer::create(model.layout.total, kept).unwrap();
            steps(&mut model, &mut optimizer, 0..40);
            model.params.to_vec()
        };
        let wanted = run(Moments::F32);
        for (kept, off) in [(Moments::Bf16, 0.01), (Moments::Byte, 0.25)] {
            let got = run(kept);
            let (mut moved, mut apart) = (0f64, 0f64);
            for ((&w, &g), &from) in wanted.iter().zip(&got).zip(&start.params[..]) {
                moved += f64::from(w - from).powi(2);
                apart += f64::from(w - g).powi(2);
            }
            let share = (apart / moved).sqrt();
            assert!(share < off, "{}: {share}", kept.name());
            let alone = rayon::ThreadPoolBuilder::new().num_threads(1).build();
            assert!(alone.unwrap().install(|| run(kept)) == got);
        }
    }

    /// A run that is resumed goes on as if it had not stopped, however its
    /// moments are kept, and a checkpoint is as small as they make it. One of
    /// another kind is taken over.
    #[test]
    fn shorter_moments_survive_a_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint.bin");
        let cfg = tiny_of(Arch::Qwen35Moe);
        let cursor = Windows::new(1, 32, Mix::new([(0..1000, 1.0)])).cursor();
        let mut sizes = Vec::new();
        for kept in [Moments::F32, Moments::Bf16, Moments::Byte] {
            let mut model = Model::new(cfg.clone(), 5);
            let n = model.layout.total;
            let mut optimizer = Optimizer::create(n, kept).unwrap();
            steps(&mut model, &mut optimizer, 0..5);
            save(&path, &model, &optimizer, 5, cursor).unwrap();
            let size = std::fs::metadata(&path).unwrap().len() as usize;
            sizes.push(size - 2 * kept.bytes(n));
            assert_eq!(peek(&path).unwrap(), 5);
            assert_eq!(drawn(&path).unwrap(), Some(cursor));

            let (mut back, mut resumed, _) = load::<Model>(&path, &cfg, kept).unwrap();
            assert_eq!(&resumed.first[..], &optimizer.first[..]);
            steps(&mut back, &mut resumed, 5..9);
            steps(&mut model, &mut optimizer, 5..9);
            assert!(back.params[..] == model.params[..], "{}", kept.name());

            for other in [Moments::F32, Moments::Bf16, Moments::Byte] {
                let (mut back, mut resumed, _) = load::<Model>(&path, &cfg, other).unwrap();
                steps(&mut back, &mut resumed, 5..9);
                let apart = back.params.iter().zip(&model.params[..]);
                let apart = apart.map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
                assert!(apart < 1e-3, "{} as {}: {apart}", kept.name(), other.name());
            }
        }
        assert!(sizes.iter().all(|&s| s == sizes[0]), "{sizes:?}");
    }

    #[test]
    fn peeking_reads_the_step_without_the_weights() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("checkpoint.bin");
        let cfg = tiny_of(Arch::Qwen35Moe);
        let model = Model::new(cfg.clone(), 3);
        let optimizer = Optimizer::new(model.layout.total);
        let cursor = Windows::new(1, 32, Mix::new([(0..1000, 1.0)])).cursor();
        save(&path, &model, &optimizer, 7, cursor).unwrap();

        assert_eq!(peek(&path).unwrap(), 7);

        // One written without the windows drawn says so, and still loads.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 40]).unwrap();
        assert_eq!(drawn(&path).unwrap(), None);
        assert_eq!(load::<Model>(&path, &cfg, Moments::F32).unwrap().2, 7);
    }

    #[test]
    fn durations_carry_days_once_a_run_passes_one() {
        assert_eq!(format_duration(74.0), "0d:0h:1m:14s");
        assert_eq!(format_duration(86_399.0), "0d:23h:59m:59s");
        assert_eq!(format_duration(86_400.0), "1d:0h:0m:0s");
        assert_eq!(format_duration(3.0 * 86_400.0 + 3_723.0), "3d:1h:2m:3s");
        assert_eq!(format_duration(-1.0), "--d:--h:--m:--s");
        assert_eq!(format_duration(f64::INFINITY), "--d:--h:--m:--s");
    }
}
