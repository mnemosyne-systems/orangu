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

//! Multi-head attention over a populated [`LayerCache`], shared by every
//! architecture — [`attention`] picks the GPU kernel or the CPU loop,
//! [`multi_head_attention`] is the CPU loop itself.
//!
//! Each of the arches used to carry its own copy of the CPU loop, and they had
//! drifted: one was parallelised across tokens and three were not, one
//! supported a sliding window and three assumed causal-to-`pos`, and all were
//! head-outer — which on a grouped-query model re-reads the same K and V once
//! per query head. Attention is the largest CPU cost in a prefill and the only
//! one that grows quadratically with prompt length, so it is worth having
//! exactly one of it.
//!
//! **The same argument applies one level up, and had not been acted on.** The
//! choice of *where* attention runs was also per-architecture, and only
//! `gemma.rs` had ever made it: measured across eight models, the other
//! architectures spent **70–78% of their prefill CPU** in the loop below while
//! gemma spent 0.0%, because gemma alone reached for
//! `VulkanBackend::gpu_attention_prefill`. Nothing in that kernel is
//! gemma-specific — it takes head counts, a window and a scale — so the
//! selection belongs here, once, next to the fallback it selects against.

use rayon::prelude::*;

use crate::engine::backend::Backend;
use crate::engine::kv_cache::LayerCache;
use crate::engine::tensor;

/// Shapes and flags [`attention`] needs that are not the query or the cache.
///
/// A struct rather than eleven positional parameters because the GPU and CPU
/// paths must agree on every one of them, and a transposed pair in a call this
/// wide is a wrong answer rather than a compile error.
pub struct Params<'a> {
    pub backend: &'a dyn Backend,
    /// Which device this layer's weights are on — read straight off one of
    /// them (`QuantMatrix::device`), so it cannot disagree with where the
    /// same layer's matmuls go. `0` for every layer of an unsplit model,
    /// which is every model unless `device_split` says otherwise.
    ///
    /// Attention is the reason this is threaded down here at all: on a
    /// split model it is the single largest thing that would otherwise fall
    /// back to the CPU loop, and it needs no cross-layer state to run on
    /// the layer's own card.
    pub device: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub scale: f32,
    /// Whether a query may attend to positions after its own. The GPU kernel
    /// derives each query's window from this and `n_swa`; the CPU path takes
    /// the `window` closure instead, and the caller is responsible for the two
    /// describing the same thing.
    pub causal: bool,
    /// Sliding-window width, or `0` for none.
    pub n_swa: usize,
    pub start_pos: usize,
    pub n_tokens: usize,
}

/// Token count at or above which a **multi-token** attention call goes to the
/// GPU.
///
/// Not a safety margin — a measured crossover. The GPU path uploads this
/// layer's Q and reads its output back once per layer, and that cost does not
/// shrink with the prompt, so below some width the CPU loop wins outright.
///
/// **Measured, not argued.** This governs the *unfused* path only — where
/// attention is a round trip of its own, with no fused chain to amortise it.
/// Swept against batch width, the CPU loop stays ahead well past the previous
/// value of 32, so that value sent a whole band of widths to the slower path.
///
/// A caller that fuses attention into a longer chain has a different crossover
/// and does not consult this — see `arch::llama`'s own fusion width.
///
/// Sweepable as `ORANGU_ATTENTION_MIN_TOKENS`.
const DEFAULT_MIN_GPU_TOKENS: usize = 64;

/// Window length at or above which a **single-token** (decode) attention call
/// goes to the GPU.
///
/// A decode step has one query, so token count is the wrong axis entirely: the
/// work is the *window*, and it grows with the conversation. The CPU loop reads
/// the whole window once per layer per token, which is what makes decode on
/// this path fall away with context while gemma — whose decode attention is on
/// the GPU — stays nearly flat. Below this length the round trip costs more
/// than the walk it saves.
///
/// **Measured, and 256 is measured to be the right value — not merely the
/// original one.** On a 3B model, pinning both paths on and off across context
/// makes the GPU path look flat while the CPU loop falls away, which argues for
/// a low threshold; but lowering it to 64 measured *neutral* there, because the
/// CPU loop's collapse happens further out, where both settings already use the
/// GPU. On a 360M model the same value is a **10.7% regression** at shallow
/// context: a small model's CPU attention loop is cheap (few heads, narrow
/// `kv_dim`) so it stays ahead much longer, while the GPU round trip costs the
/// same as it does for a large one.
///
/// So this threshold is genuinely model-dependent, and 256 is the value that is
/// no worse than the alternative on a large model and clearly better on a small
/// one. Sweepable as `ORANGU_DECODE_ATTENTION_MIN_POS` for a deployment that
/// wants to tune it per model.
const DEFAULT_MIN_GPU_DECODE_POS: usize = 256;

pub fn min_gpu_tokens() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_ATTENTION_MIN_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MIN_GPU_TOKENS)
    })
}

pub fn min_gpu_decode_pos() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_DECODE_ATTENTION_MIN_POS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(DEFAULT_MIN_GPU_DECODE_POS)
    })
}

/// The window the **GPU kernel** will use for token `t`, in Rust.
///
/// A transcription of `ATTENTION_MULTI_QUERY_SETUP` in
/// `engine::backend::vulkan_shaders`. It exists to be compared against the
/// caller's own closure, so the two descriptions of one window cannot drift
/// apart silently; if that shader's rule changes, this must change with it and
/// the arch tests will say so.
fn derived_window(params: &Params<'_>, t: usize) -> (usize, usize) {
    let pos = params.start_pos + t;
    if !params.causal {
        return if params.n_swa > 0 {
            let half = params.n_swa / 2;
            (
                pos.saturating_sub(half),
                (pos + half).min(params.n_tokens - 1),
            )
        } else {
            (0, params.n_tokens - 1)
        };
    }
    if params.n_swa > 0 {
        (pos.saturating_sub(params.n_swa - 1), pos)
    } else {
        (0, pos)
    }
}

/// Which path [`attention`] took. Returned rather than logged here so a
/// per-layer trace stays the caller's business, and so a test can assert the
/// selection rather than infer it from a timing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ran {
    OnGpu,
    OnCpu,
}

/// Decode attention that leaves its result **on the device**, when the GPU path
/// is the one this shape would have taken anyway.
///
/// Same decision as [`attention`]'s decode branch — the split kernel, the same
/// `ORANGU_DECODE_ATTENTION_MIN_POS` threshold, the same window — differing only
/// in that the `[n_head * head_dim]` output is returned as a buffer rather than
/// copied to the host. `None` means this shape does not take the GPU path and
/// the caller should use [`attention`] as before; it is not a failure.
///
/// Exists so a caller that is about to hand attention's output to another GPU
/// chain does not pay a readback and an upload to do it. The decision stays here
/// rather than in the architecture module, for the reason this module exists at
/// all: there must be exactly one place that decides where attention runs.
///
/// **Timed as `attn`, like [`attention`] is.** The two are the same stage
/// taking different routes, and counting only one of them made attention
/// disappear from a breakdown exactly where it mattered: this path declines
/// at a shallow context and takes over as the context grows, so a decode
/// profile at depth attributed none of its attention and reported the
/// growth under `other`.
pub fn attention_decode_on_device(
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Option<wgpu::Buffer> {
    if params.n_tokens != 1 || crate::engine::env::flag_on("ORANGU_NO_ATTN_ON_DEVICE") {
        return None;
    }
    crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::Attn, || {
        attention_decode_on_device_timed(q, cache, params, window)
    })
}

/// The body of [`attention_decode_on_device`], split out so the timing scope
/// above wraps it without re-indenting the whole function.
fn attention_decode_on_device_timed(
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Option<wgpu::Buffer> {
    // The same guard `attention` applies, so the two cannot disagree about the
    // window for a shape they both accept.
    debug_assert!(
        window(0) == derived_window(params, 0),
        "attention window disagrees with causal={} n_swa={} at start_pos={}",
        params.causal,
        params.n_swa,
        params.start_pos,
    );
    let vulkan = params.backend.as_wgpu_on(params.device)?;
    if !vulkan.prefill_attention_enabled() {
        return None;
    }
    let (window_start, window_end) = window(0);
    if window_end < window_start || window_end + 1 - window_start < min_gpu_decode_pos() {
        return None;
    }
    // **Not for a layer whose rows live in the page pool.** The split
    // kernel binds the per-request mirror directly and has no block table
    // to resolve a position through, so it cannot read the pool at all.
    // `VulkanBackend::record_attention_split` therefore calls
    // `KvLayer::sync_gpu` unconditionally, and on a pool-backed layer that
    // is a panic — `its mirror holds no rows` — not a wrong answer.
    //
    // It took a wider prefill chunk to reach: a narrow one never took the
    // paged range path, so the layer was never marked, and granite 3.1 2B
    // `Q8_0` only started crashing when the device asked for 64-token
    // chunks. Declining here costs the split optimization on a paged
    // sequence and hands the work to `VulkanBackend::gpu_attention`, which
    // reads the pool properly.
    if cache.is_pool_backed() {
        return None;
    }
    Some(
        vulkan.gpu_attention_split_on_device(crate::engine::backend::vulkan::GpuAttentionInput {
            q,
            cache,
            pos: window_end,
            window_start,
            n_head: params.n_head,
            n_head_kv: params.n_head_kv,
            head_dim: params.head_dim,
            scale: params.scale,
        }),
    )
}

/// Multi-head attention, on whichever processor is faster for this shape.
///
/// `out` is resized and fully written. `cache` must already hold every position
/// the window can reach, including this call's own tokens — both paths have
/// that precondition, since a prompt's later queries attend to its earlier
/// tokens.
///
/// `window(t)` is the CPU path's window and the authority on correctness: the
/// GPU kernel re-derives the same range from `causal`/`n_swa`, and the two are
/// cross-checked against each other for every window shape
/// (`gpu_attention_prefill_matches_cpu_reference_*`). An architecture whose
/// window cannot be expressed as `causal` plus `n_swa` must therefore *not* set
/// those fields to something approximate — it would get a silently different
/// answer on a Vulkan build than on a CPU one.
pub fn attention(
    out: &mut Vec<f32>,
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Ran {
    // Timed here, in the one place that decides where attention runs, so
    // `attn` is reported for every architecture rather than for whichever
    // ones remembered to ask. See `engine::decode_stages`.
    crate::engine::decode_stages::scope(crate::engine::decode_stages::Stage::Attn, || {
        attention_timed(out, q, cache, params, window)
    })
}

/// The body of [`attention`], split out only so the timing scope above wraps
/// it without re-indenting the whole function.
fn attention_timed(
    out: &mut Vec<f32>,
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Ran {
    let Params {
        n_head,
        n_head_kv,
        head_dim,
        n_tokens,
        ..
    } = *params;

    // The two paths take the window two different ways — the CPU one from the
    // closure, the GPU one re-derived in the shader from `causal`/`n_swa`. If a
    // caller sets those inconsistently with its closure the result is not a
    // crash or a wrong shape; it is a *different answer on a Vulkan build than
    // on a CPU one*, which no cross-check between the two kernels can catch,
    // because both kernels are right. So check the caller instead, on every
    // token, in every debug build — which is every test run.
    debug_assert!(
        (0..n_tokens).all(|t| window(t) == derived_window(params, t)),
        "attention window disagrees with causal={} n_swa={} at start_pos={} \
         n_tokens={n_tokens}: closure {:?} against derived {:?}",
        params.causal,
        params.n_swa,
        params.start_pos,
        (0..n_tokens).map(&window).collect::<Vec<_>>(),
        (0..n_tokens)
            .map(|t| derived_window(params, t))
            .collect::<Vec<_>>(),
    );

    // Rows the fused decode chain wrote to the device mirror alone are not
    // in the host buffers, so while any exist the CPU loop below would
    // attend over a cache with holes in it. The device that holds them is
    // the only place this layer's attention can run, whatever the shape
    // thresholds say — and it is always `params.device` (a layer sharing
    // another's cache names the donor's device), so the assertion is on the
    // caller, not on the hardware.
    let device_only = cache.has_device_only_rows();
    debug_assert!(
        !device_only || params.backend.as_wgpu_on(params.device).is_some(),
        "the cache holds rows only its device can read, and this layer's attention has no \
         device to run on"
    );

    // A single query with a long window is a different kernel from a wide
    // batch with short ones, and the split ("flash-decode") shader is the one
    // shaped for it: it parallelises over *positions* rather than over queries,
    // and at `n_tokens == 1` there is exactly one query to parallelise over.
    if n_tokens == 1
        && let Some(vulkan) = params.backend.as_wgpu_on(params.device)
        && vulkan.prefill_attention_enabled()
    {
        let (window_start, window_end) = window(0);
        if window_end >= window_start
            && (device_only || window_end + 1 - window_start >= min_gpu_decode_pos())
        {
            // `resize` without a preceding `clear`: `copy_from_slice`
            // overwrites every element, so zeroing them first is a wasted
            // pass over the whole row. `clear` would force one, because
            // every element then counts as new.
            out.resize(n_head * head_dim, 0.0);
            let got =
                vulkan.gpu_attention_split(crate::engine::backend::vulkan::GpuAttentionInput {
                    q,
                    cache,
                    pos: window_end,
                    window_start,
                    n_head,
                    n_head_kv,
                    head_dim,
                    scale: params.scale,
                });
            out.copy_from_slice(&got);
            return Ran::OnGpu;
        }
    }

    if (device_only || n_tokens >= min_gpu_tokens())
        && let Some(vulkan) = params.backend.as_wgpu_on(params.device)
        && vulkan.prefill_attention_enabled()
    {
        *out = vulkan.gpu_attention_prefill(
            q,
            cache,
            params.start_pos,
            n_tokens,
            n_head,
            n_head_kv,
            head_dim,
            params.n_swa,
            params.causal,
            params.scale,
        );
        return Ran::OnGpu;
    }

    attention_on_host(out, q, cache, params, window)
}

/// [`attention`] where `window(t)` departs from `causal`/`n_swa` — a
/// prompt's picture, whose rows see each other both ways — which only the
/// CPU loop reads. A cache with rows only its device holds cannot take the
/// CPU loop, and gets the window the device derives instead.
pub fn attention_widened(
    out: &mut Vec<f32>,
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Ran {
    if cache.has_device_only_rows() {
        return attention(out, q, cache, params, |t| derived_window(params, t));
    }
    attention_on_host(out, q, cache, params, window)
}

/// The CPU half of [`attention`].
fn attention_on_host(
    out: &mut Vec<f32>,
    q: &[f32],
    cache: &mut LayerCache,
    params: &Params<'_>,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) -> Ran {
    let Params {
        n_head,
        n_head_kv,
        head_dim,
        n_tokens,
        ..
    } = *params;
    let wide = n_tokens >= crate::engine::attention_tiled::min_tokens();
    let mixed = wide && crate::engine::attention_tiled::mixed_available(head_dim);
    let tiled = wide
        && crate::engine::attention_tiled::supports(head_dim)
        && crate::engine::attention_tiled::enabled();
    // A compact pool's sealed rows are read as `f32`, one layer at a time,
    // except where the decode split or the mixed kernel reads its own.
    let compact = cache.has_compact_rows();
    if compact && !mixed && (tiled || !every_window_splits(n_tokens, &window)) {
        let spans = (0..n_tokens)
            .map(&window)
            .filter(|(start, end)| end >= start);
        if let Some((from, to)) = spans.fold(None, |span: Option<(usize, usize)>, (start, end)| {
            Some(span.map_or((start, end + 1), |(from, to)| {
                (from.min(start), to.max(end + 1))
            }))
        }) {
            cache.decode_sealed_rows(from, to);
        }
    }
    // Deliberately no `clear` — see `multi_head_attention`'s contract: it
    // fills every row it is given, empty windows included, so pre-zeroing
    // here is a second full pass over a buffer the kernel is about to write.
    // `resize` still zeroes whatever it *grows*, which is all the correctness
    // this needs, and after the first layer it grows by nothing.
    out.resize(n_tokens * n_head * head_dim, 0.0);
    // A prompt wide enough to spread over the pool in query blocks takes
    // a blocked kernel (`attention_tiled`): the
    // `int8` scores / `bf16` values one where the CPU has `i8mm` and
    // `bf16`, the `f32` tiles elsewhere. Narrower passes — and decode —
    // keep the one-query loop.
    let group_size = n_head.div_ceil(n_head_kv);
    if mixed {
        crate::engine::attention_tiled::attention_mixed(
            out,
            q,
            cache,
            n_head,
            group_size,
            head_dim,
            params.scale,
            window,
        );
    } else if tiled {
        crate::engine::attention_tiled::attention_tiled(
            out,
            q,
            cache,
            n_head,
            group_size,
            head_dim,
            params.scale,
            window,
        );
    } else {
        multi_head_attention(
            out,
            q,
            cache,
            n_head,
            group_size,
            head_dim,
            params.scale,
            window,
        );
    }
    if compact {
        cache.release_decoded_rows();
    }
    Ran::OnCpu
}

/// Multi-head attention for `n_tokens` queries against `cache`, writing
/// `[n_tokens, n_head * head_dim]` into `out`.
///
/// `window(t)` gives the inclusive cached-position range token `t` attends to
/// — `(0, start_pos + t)` for plain causal attention, something narrower for a
/// sliding-window layer. An empty range (end before start) yields zeros for
/// that token, which is what the `start..=end` loops this replaced did.
///
/// `out` is fully written, so the caller need not pre-zero it.
///
/// # Loop order
///
/// **Position-outer, head-inner.** For a grouped-query model — `n_head_kv = 1`
/// against `n_head = 8` is common, and is what this project's own model does —
/// the head-outer form streams the whole window's K, then the whole window's
/// V, once per query head. That is `group_size` times more memory traffic than
/// the arithmetic needs, and at realistic window sizes the working set is well
/// past L2, so it is paid against L3 every time. Reading each cached position
/// once and fanning it out across the group costs nothing extra in arithmetic.
///
/// The result is **bit-identical** to the head-outer form: every score is an
/// independent dot product, softmax still sees one head's whole window in
/// order, and each output element still accumulates over positions in
/// ascending order. Only the order in which independent values are computed
/// changes.
///
/// # Parallelism
///
/// Across query tokens with rayon: each token reads the (already fully
/// populated, read-only) cache and writes only its own slice. Also bit-exact —
/// there is no cross-token dependency. The per-thread `scores` scratch is
/// carried by `for_each_init` rather than allocated per token, and it is one
/// `[n_head, window]` buffer rather than the per-head `Vec::with_capacity` the
/// arches were doing inside their innermost loop.
#[allow(clippy::too_many_arguments)]
pub fn multi_head_attention(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerCache,
    n_head: usize,
    group_size: usize,
    head_dim: usize,
    scale: f32,
    window: impl Fn(usize) -> (usize, usize) + Sync,
) {
    // One branch per call, not per token: each arm monomorphizes the whole loop
    // below at a fixed batch width, so nothing is decided inside it. Width 1 is
    // the pre-batching kernel exactly — one `dot` and one `axpy_inplace` per
    // position — which makes it the sweep's own control rather than a separate
    // code path to keep in step.
    match batch_width() {
        1 => attention_batched::<1, _>(out, q, cache, n_head, group_size, head_dim, scale, window),
        2 => attention_batched::<2, _>(out, q, cache, n_head, group_size, head_dim, scale, window),
        3 => attention_batched::<3, _>(out, q, cache, n_head, group_size, head_dim, scale, window),
        8 => attention_batched::<8, _>(out, q, cache, n_head, group_size, head_dim, scale, window),
        _ => attention_batched::<4, _>(out, q, cache, n_head, group_size, head_dim, scale, window),
    }
}

/// Positions batched per pass in [`multi_head_attention`]'s inner loops.
///
/// `ORANGU_ATTENTION_BATCH` overrides [`tensor::DOT_MULTI`], matching the
/// `ORANGU_ATTENTION_MIN_TOKENS` knob above: a *sweep* knob, not configuration,
/// because the right width is a property of the machine's cache and prefetcher
/// rather than of the model. Read once. Anything other than 1/2/3/4/8 falls back
/// to 4 rather than failing — a sweep script's typo should not take a server down.
fn batch_width() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::engine::backend::tuning_profile::env_var("ORANGU_ATTENTION_BATCH")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(tensor::DOT_MULTI)
    })
}

/// [`multi_head_attention`] at a fixed batch width `N`, so the width is a
/// compile-time constant inside the loop. Same eight parameters as its caller,
/// for the same reason.
#[allow(clippy::too_many_arguments)]
fn attention_batched<const N: usize, W>(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerCache,
    n_head: usize,
    group_size: usize,
    head_dim: usize,
    scale: f32,
    window: W,
) where
    W: Fn(usize) -> (usize, usize) + Sync,
{
    debug_assert_eq!(out.len(), q.len());
    debug_assert!(group_size > 0);
    let row = n_head * head_dim;
    debug_assert!(row > 0 && out.len().is_multiple_of(row));
    let n_kv = n_head.div_ceil(group_size);

    // One query: the parallelism below is across queries, and there is
    // none to have. A decode step deep in its context reads the window's
    // whole K and V — 18 MB a layer at a thousand positions — on one core,
    // at a third of what the memory gives; this splits the window over the
    // pool instead.
    if out.len() == row {
        let (window_start, window_end) = window(0);
        let n_pos = (window_end + 1).saturating_sub(window_start);
        if n_pos >= DECODE_SPLIT_MIN_POS {
            attention_decode_split::<N>(
                out,
                q,
                cache,
                n_head,
                group_size,
                head_dim,
                scale,
                window_start,
                n_pos,
            );
            return;
        }
    }

    // A few queries over a compact pool, such as a draft's verification: each
    // reads its own chunks, as one query does.
    let n_tokens = out.len() / row;
    if cache.has_compact_rows() && every_window_splits(n_tokens, &window) {
        for (t, (out_t, q_t)) in out
            .chunks_exact_mut(row)
            .zip(q.chunks_exact(row))
            .enumerate()
        {
            let (window_start, window_end) = window(t);
            attention_decode_split::<N>(
                out_t,
                q_t,
                cache,
                n_head,
                group_size,
                head_dim,
                scale,
                window_start,
                window_end + 1 - window_start,
            );
        }
        return;
    }

    out.par_chunks_mut(row)
        .enumerate()
        .for_each_init(Vec::<f32>::new, |scores, (t, out_t)| {
            out_t.fill(0.0);
            let (window_start, window_end) = window(t);
            // `saturating_sub`, not `-`: a `start..=end` loop is simply empty
            // when the end precedes the start, and sizing a buffer by the
            // wrapped difference instead would try to allocate ~2^64 floats.
            let n_pos = (window_end + 1).saturating_sub(window_start);
            if n_pos == 0 {
                return;
            }
            let q_t = &q[t * row..(t + 1) * row];

            // Scores as `[n_head, n_pos]`, so each head's row is the
            // contiguous slice `softmax_inplace` needs.
            // Same reason, and this one is per token rather than per layer:
            // both score loops below write every `[h, offset]` slot before
            // anything reads one.
            scores.resize(n_head * n_pos, 0.0);
            // Positions in groups of `N`, so one query row is loaded per group
            // instead of per position. Nesting unchanged — still position-outer,
            // head-inner, for the grouped-query locality reason above — and the
            // results are bit-identical, because `dot_multi` keeps each output's
            // accumulators laid out exactly as `dot`'s. The query load was 21.3%
            // of this kernel against 0.8% for the `fmla`; see `tensor::dot_multi`.
            //
            // Blocking the *heads* as well (`tensor::dot_block`, a `G x N` block
            // sharing both operands) was tried and measured **+0.2% at best and
            // −1.8% at the shape whose load arithmetic looked strictly better**;
            // see `doc/perf/attn-batch/`. The position width is what matters here,
            // not the sharing axis.
            let mut offset = 0;
            while offset + N <= n_pos {
                let p = window_start + offset;
                for kv_head in 0..n_kv {
                    let kh: [&[f32]; N] =
                        std::array::from_fn(|j| cache.key_at(p + j, kv_head, head_dim));
                    let h_end = ((kv_head + 1) * group_size).min(n_head);
                    for h in kv_head * group_size..h_end {
                        let qh = &q_t[h * head_dim..(h + 1) * head_dim];
                        let got = tensor::dot_multi(qh, kh);
                        for (j, sc) in got.iter().enumerate() {
                            scores[h * n_pos + offset + j] = sc * scale;
                        }
                    }
                }
                offset += N;
            }
            // The window's last `N - 1` or fewer positions.
            while offset < n_pos {
                let p = window_start + offset;
                for kv_head in 0..n_kv {
                    let kh = cache.key_at(p, kv_head, head_dim);
                    let h_end = ((kv_head + 1) * group_size).min(n_head);
                    for h in kv_head * group_size..h_end {
                        let qh = &q_t[h * head_dim..(h + 1) * head_dim];
                        scores[h * n_pos + offset] = tensor::dot(qh, kh) * scale;
                    }
                }
                offset += 1;
            }
            for h in 0..n_head {
                tensor::softmax_inplace(&mut scores[h * n_pos..(h + 1) * n_pos]);
            }
            // Positions in groups of `N` again, mirror reason: the output row is
            // loaded and stored once per group rather than once per position.
            // Also bit-identical — every contribution still lands in ascending
            // position order. See `tensor::axpy_multi`.
            let mut offset = 0;
            while offset + N <= n_pos {
                let p = window_start + offset;
                for kv_head in 0..n_kv {
                    let vh: [&[f32]; N] =
                        std::array::from_fn(|j| cache.value_at(p + j, kv_head, head_dim));
                    let h_end = ((kv_head + 1) * group_size).min(n_head);
                    for h in kv_head * group_size..h_end {
                        let weights: [f32; N] =
                            std::array::from_fn(|j| scores[h * n_pos + offset + j]);
                        tensor::axpy_multi(
                            &mut out_t[h * head_dim..(h + 1) * head_dim],
                            vh,
                            weights,
                        );
                    }
                }
                offset += N;
            }
            while offset < n_pos {
                let p = window_start + offset;
                for kv_head in 0..n_kv {
                    let vh = cache.value_at(p, kv_head, head_dim);
                    let h_end = ((kv_head + 1) * group_size).min(n_head);
                    for h in kv_head * group_size..h_end {
                        let weight = scores[h * n_pos + offset];
                        tensor::axpy_inplace(
                            &mut out_t[h * head_dim..(h + 1) * head_dim],
                            vh,
                            weight,
                        );
                    }
                }
                offset += 1;
            }
        });
}

/// One task's result in [`attention_decode_split`]: its K/V head, its
/// chunk, per head of the group the score maximum and the sum of
/// exponentials against it, and the weighted V sums.
type ChunkPartial = (usize, usize, Vec<(f32, f32)>, Vec<f32>);

/// Positions a decode window must have before it is split over the pool
/// — below this the one-thread pass is shorter than a fork and join.
const DECODE_SPLIT_MIN_POS: usize = 64;

/// Whether all of a pass's query windows are long enough for
/// [`attention_decode_split`].
fn every_window_splits(n_tokens: usize, window: &impl Fn(usize) -> (usize, usize)) -> bool {
    (0..n_tokens).all(|t| {
        let (start, end) = window(t);
        (end + 1).saturating_sub(start) >= DECODE_SPLIT_MIN_POS
    })
}

/// Positions per task of [`attention_decode_split`]: K and V of a chunk
/// are a few hundred KiB, a fair share of the window for a pool of
/// sixteen at a thousand positions and still several tasks at a hundred.
const DECODE_SPLIT_CHUNK: usize = 128;

/// Floats of one head's keys, or of its values, in a task of
/// [`attention_decode_split`]: together they stay well inside a core's
/// second-level cache whatever the head's width, and a wide head's short window
/// still spreads over the pool.
const DECODE_SPLIT_CHUNK_FLOATS: usize = 128 * 128;

/// Fewest positions in such a task.
const DECODE_SPLIT_MIN_CHUNK: usize = 16;

thread_local! {
    /// A worker's keys and values of one [`attention_decode_split`] chunk of a
    /// compact pool, small enough to stay in its cache between decode and use.
    static CHUNK_ROWS: std::cell::Cell<(Vec<f32>, Vec<f32>)> = const { std::cell::Cell::new((Vec::new(), Vec::new())) };
}

/// One chunk's share of [`attention_decode_split`], over rows `key` and `value`
/// give by offset: per head of `q` the score maximum and the sum of exponentials
/// against it, and the weighted V sums.
#[inline(always)]
fn chunk_attention<'a, const N: usize>(
    q: &[f32],
    head_dim: usize,
    scale: f32,
    c_len: usize,
    key: impl Fn(usize) -> &'a [f32],
    value: impl Fn(usize) -> &'a [f32],
) -> (Vec<(f32, f32)>, Vec<f32>) {
    let heads = q.len() / head_dim;
    let mut scores = vec![0f32; heads * c_len];
    let mut offset = 0;
    while offset + N <= c_len {
        let kh: [&[f32]; N] = std::array::from_fn(|j| key(offset + j));
        for (hi, qh) in q.chunks_exact(head_dim).enumerate() {
            let got = tensor::dot_multi(qh, kh);
            for (j, sc) in got.iter().enumerate() {
                scores[hi * c_len + offset + j] = sc * scale;
            }
        }
        offset += N;
    }
    while offset < c_len {
        let kh = key(offset);
        for (hi, qh) in q.chunks_exact(head_dim).enumerate() {
            scores[hi * c_len + offset] = tensor::dot(qh, kh) * scale;
        }
        offset += 1;
    }
    let mut stats = Vec::with_capacity(heads);
    for hi in 0..heads {
        let row = &mut scores[hi * c_len..(hi + 1) * c_len];
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut l = 0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            l += *v;
        }
        stats.push((m, l));
    }
    let mut acc = vec![0f32; heads * head_dim];
    let mut offset = 0;
    while offset + N <= c_len {
        let vh: [&[f32]; N] = std::array::from_fn(|j| value(offset + j));
        for hi in 0..heads {
            let weights: [f32; N] = std::array::from_fn(|j| scores[hi * c_len + offset + j]);
            tensor::axpy_multi(&mut acc[hi * head_dim..(hi + 1) * head_dim], vh, weights);
        }
        offset += N;
    }
    while offset < c_len {
        let vh = value(offset);
        for hi in 0..heads {
            tensor::axpy_inplace(
                &mut acc[hi * head_dim..(hi + 1) * head_dim],
                vh,
                scores[hi * c_len + offset],
            );
        }
        offset += 1;
    }
    (stats, acc)
}

/// One query's attention with the window split into position chunks, one
/// task per (K/V head, chunk), each keeping its own softmax statistics —
/// the running maximum, the sum of exponentials against it, and the
/// weighted V sum — merged per head at the end. The "flash-decoding"
/// shape the device kernel has for the same case (`gpu_attention_split`),
/// and the same arithmetic as [`attention_batched`] per chunk: `N`
/// positions' scores per query load, the exponentials against the chunk's
/// own maximum rather than the window's, which the merge accounts for.
///
/// Not bit-identical to the one-thread pass — the exponentials are taken
/// against a different maximum and the sums are in a different order —
/// but within float reassociation of it, which the test below holds it
/// to.
#[allow(clippy::too_many_arguments)]
fn attention_decode_split<const N: usize>(
    out: &mut [f32],
    q: &[f32],
    cache: &LayerCache,
    n_head: usize,
    group_size: usize,
    head_dim: usize,
    scale: f32,
    window_start: usize,
    n_pos: usize,
) {
    let n_kv = n_head.div_ceil(group_size);
    let compact = cache.has_compact_rows();
    let chunk_pos =
        (DECODE_SPLIT_CHUNK_FLOATS / head_dim).clamp(DECODE_SPLIT_MIN_CHUNK, DECODE_SPLIT_CHUNK);
    let n_chunks = n_pos.div_ceil(chunk_pos);
    // Per (kv head, chunk): for each head of the group, (max, sum) and
    // the `head_dim` accumulator.
    let partials: Vec<ChunkPartial> = (0..n_kv * n_chunks)
        .into_par_iter()
        .map(|task| {
            let kv_head = task / n_chunks;
            let chunk = task % n_chunks;
            let c_start = chunk * chunk_pos;
            let c_len = (n_pos - c_start).min(chunk_pos);
            let first = window_start + c_start;
            let h_start = kv_head * group_size;
            let h_end = ((kv_head + 1) * group_size).min(n_head);
            let heads = &q[h_start * head_dim..h_end * head_dim];
            let (stats, acc) = if compact {
                let (mut k, mut v) = CHUNK_ROWS.take();
                // Only ever grown: refilling what a shorter chunk cut off is
                // a write of zeroes the decode overwrites.
                let floats = c_len * head_dim;
                if k.len() < floats {
                    k.resize(floats, 0.0);
                    v.resize(floats, 0.0);
                }
                cache.read_head_rows(first, c_len, kv_head, head_dim, &mut k, &mut v);
                let result = chunk_attention::<N>(
                    heads,
                    head_dim,
                    scale,
                    c_len,
                    |offset| &k[offset * head_dim..][..head_dim],
                    |offset| &v[offset * head_dim..][..head_dim],
                );
                CHUNK_ROWS.set((k, v));
                result
            } else {
                chunk_attention::<N>(
                    heads,
                    head_dim,
                    scale,
                    c_len,
                    |offset| cache.key_at(first + offset, kv_head, head_dim),
                    |offset| cache.value_at(first + offset, kv_head, head_dim),
                )
            };
            (kv_head, chunk, stats, acc)
        })
        .collect();

    // Merge: per head, the window's maximum, then every chunk rescaled
    // against it.
    out.fill(0.0);
    for kv_head in 0..n_kv {
        let h_start = kv_head * group_size;
        let h_end = ((kv_head + 1) * group_size).min(n_head);
        for (hi, h) in (h_start..h_end).enumerate() {
            let m = partials
                .iter()
                .filter(|p| p.0 == kv_head)
                .map(|p| p.2[hi].0)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut l = 0f32;
            let out_h = &mut out[h * head_dim..(h + 1) * head_dim];
            for p in partials.iter().filter(|p| p.0 == kv_head) {
                let (pm, pl) = p.2[hi];
                let w = (pm - m).exp();
                l += pl * w;
                tensor::axpy_inplace(out_h, &p.3[hi * head_dim..(hi + 1) * head_dim], w);
            }
            let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
            out_h.iter_mut().for_each(|v| *v *= inv);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The window rule the shader implements, restated independently of
    /// [`derived_window`] so the two are not the same code checking itself:
    /// this one is written from the *specification* (causal means "up to and
    /// including my own position"; a sliding window of `w` means "the `w`
    /// positions ending at mine"), not transcribed from the WGSL.
    fn spec_window(
        causal: bool,
        n_swa: usize,
        start_pos: usize,
        n_tokens: usize,
        t: usize,
    ) -> (usize, usize) {
        let pos = start_pos + t;
        match (causal, n_swa) {
            (true, 0) => (0, pos),
            (true, w) => (pos + 1 - w.min(pos + 1), pos),
            (false, 0) => (0, n_tokens - 1),
            (false, w) => {
                let half = w / 2;
                (pos.saturating_sub(half), (pos + half).min(n_tokens - 1))
            }
        }
    }

    /// Attention over a compact pool answers exactly as over plain rows, on
    /// each kernel a window can reach: a wide pass, one query at a shallow
    /// depth, and one query deep enough to be split over the pool.
    #[test]
    fn a_compact_pool_answers_like_plain_rows() {
        use crate::engine::kv_pool::{HostFormats, KvPool, LayerGeometry, Policy};
        use crate::engine::kv_rows::RowFormat;
        use std::sync::Arc;
        const HEAD: usize = 32;
        use crate::engine::kv_cache::KvCache;
        let backend = crate::engine::backend::CpuBackend;
        let pool = Arc::new(KvPool::with_formats(
            64,
            16,
            vec![LayerGeometry {
                kv_dim: HEAD,
                stride: 1,
                ring: None,
            }],
            Policy::Lru,
            Some(HostFormats {
                k: RowFormat::F32,
                v: RowFormat::F32,
            }),
        ));
        let mut plain = KvCache::new_with_strided_dims(512, &[(HEAD, 1)]);
        let mut compact = KvCache::new_with_strided_dims(512, &[(HEAD, 1)])
            .try_into_paged(pool, 0)
            .unwrap_or_else(|_| panic!("test pool has room"));
        let mut seed = 1u32;
        let mut next = move || {
            seed = seed.wrapping_mul(2654435761).wrapping_add(11);
            (seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5
        };
        for _ in 0..200 {
            let k: Vec<f32> = (0..HEAD).map(|_| next()).collect();
            let v: Vec<f32> = (0..HEAD).map(|_| next()).collect();
            plain.layers[0].push(&k, &v);
            compact.layers[0].push(&k, &v);
        }
        for (n_tokens, start_pos) in [(100usize, 100usize), (1, 40), (1, 199), (4, 196)] {
            let q: Vec<f32> = (0..n_tokens * HEAD).map(|_| next()).collect();
            let params = Params {
                backend: &backend,
                device: 0,
                n_head: 1,
                n_head_kv: 1,
                head_dim: HEAD,
                scale: 0.5,
                causal: true,
                n_swa: 0,
                start_pos,
                n_tokens,
            };
            let window = |t: usize| (0, start_pos + t);
            let (mut want, mut got) = (Vec::new(), Vec::new());
            attention(&mut want, &q, &mut plain.layers[0], &params, window);
            attention(&mut got, &q, &mut compact.layers[0], &params, window);
            // A long window's queries take the decode split over compact rows,
            // which matches the one-thread pass to float reassociation.
            assert_eq!(want.len(), got.len());
            for (want, got) in want.iter().zip(&got) {
                assert!(
                    (want - got).abs() <= 1e-5,
                    "{n_tokens} tokens from {start_pos}: {want} against {got}"
                );
            }
        }
    }

    #[test]
    fn the_derived_window_matches_the_specification_for_every_shape() {
        for &causal in &[true, false] {
            for &n_swa in &[0usize, 1, 2, 5, 8] {
                for &start_pos in &[0usize, 1, 7] {
                    let n_tokens = 9;
                    let params = Params {
                        backend: &crate::engine::backend::CpuBackend,
                        device: 0,
                        n_head: 2,
                        n_head_kv: 1,
                        head_dim: 4,
                        scale: 1.0,
                        causal,
                        n_swa,
                        start_pos,
                        n_tokens,
                    };
                    for t in 0..n_tokens {
                        assert_eq!(
                            derived_window(&params, t),
                            spec_window(causal, n_swa, start_pos, n_tokens, t),
                            "causal={causal} n_swa={n_swa} start_pos={start_pos} t={t}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "attention window disagrees")]
    // The guard is a `debug_assert`, which a release build compiles out —
    // so in release this test would wait for a panic that cannot happen.
    // Skipped there rather than weakened here: the check is worth having in
    // the build that runs it, and `cargo test --release` should be green.
    #[cfg_attr(not(debug_assertions), ignore = "the guard is a debug_assert")]
    fn a_caller_whose_closure_disagrees_with_its_flags_is_caught() {
        // The hazard this guard exists for: `n_swa: 0` says "attend to
        // everything up to my position" while the closure says "the last four".
        // On a CPU build the closure wins; on a Vulkan build the flags do. Both
        // kernels are correct and no cross-check between them can see it.
        let backend = crate::engine::backend::CpuBackend;
        let mut cache = crate::engine::kv_cache::KvCache::new_with_dims(16, &[4]);
        for _ in 0..8 {
            cache.layers[0].push(&[0.0; 4], &[0.0; 4]);
        }
        let params = Params {
            backend: &backend,
            device: 0,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 4,
            scale: 1.0,
            causal: true,
            n_swa: 0,
            start_pos: 0,
            n_tokens: 8,
        };
        let mut out = Vec::new();
        attention(&mut out, &[0.0; 32], &mut cache.layers[0], &params, |t| {
            (t.saturating_sub(3), t)
        });
    }

    #[test]
    fn a_matching_caller_passes_the_guard_and_gets_the_cpu_answer() {
        let backend = crate::engine::backend::CpuBackend;
        let mut cache = crate::engine::kv_cache::KvCache::new_with_dims(16, &[4]);
        let mut seed = 1u32;
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) as f32 / 32768.0 - 1.0
        };
        for _ in 0..8 {
            let k: Vec<f32> = (0..4).map(|_| next()).collect();
            let v: Vec<f32> = (0..4).map(|_| next()).collect();
            cache.layers[0].push(&k, &v);
        }
        let q: Vec<f32> = (0..32).map(|_| next()).collect();
        let params = Params {
            backend: &backend,
            device: 0,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 4,
            scale: 0.5,
            causal: true,
            n_swa: 0,
            start_pos: 0,
            n_tokens: 8,
        };
        let mut got = Vec::new();
        attention(&mut got, &q, &mut cache.layers[0], &params, |t| (0, t));

        let mut want = vec![0f32; 32];
        multi_head_attention(&mut want, &q, &cache.layers[0], 1, 1, 4, 0.5, |t| (0, t));
        assert_eq!(got, want);
    }

    /// `attention` reuses the caller's `out` across layers and no longer
    /// `clear`s it before resizing, on the strength of
    /// `multi_head_attention`'s "fills every row" contract. That makes a
    /// stale buffer a real failure mode rather than a hypothetical one: a
    /// wider previous layer leaves values behind, and a narrower one leaves
    /// a longer buffer.
    #[test]
    fn attention_overwrites_a_dirty_reused_out_buffer() {
        let backend = crate::engine::backend::cpu::CpuBackend;
        let mut seed = 0x51ED_u32;
        let mut cache = build(8, 1, 4, &mut seed);
        let q: Vec<f32> = (0..32).map(|i| ((i % 7) as f32 - 3.0) / 3.0).collect();
        let params = Params {
            backend: &backend,
            device: 0,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 4,
            scale: 0.5,
            causal: true,
            n_swa: 0,
            start_pos: 0,
            n_tokens: 8,
        };

        let mut fresh = Vec::new();
        attention(&mut fresh, &q, &mut cache.layers[0], &params, |t| (0, t));

        // Longer than this call needs and full of values no correct output
        // could contain, so both truncation and overwrite are under test.
        let mut dirty = vec![1234.5f32; 32 + 17];
        attention(&mut dirty, &q, &mut cache.layers[0], &params, |t| (0, t));
        assert_eq!(
            dirty.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            fresh.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            "a reused output buffer leaked its previous contents"
        );

        // The empty-window half of the same contract — that the early return
        // happens *after* the row is zeroed — is
        // `shared_attention_handles_sliding_and_empty_windows`, which starts
        // from a buffer of `7.0`. It cannot be exercised through `attention`
        // itself: the dispatcher debug-asserts the window against the one it
        // derives from `causal`/`n_swa`, so a hand-written empty window
        // panics before reaching the kernel.
    }

    /// The head-outer, token-serial form every architecture carried before
    /// this module existed — kept verbatim as the reference the shared
    /// implementation is held to.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        out: &mut [f32],
        q: &[f32],
        cache: &LayerCache,
        n_head: usize,
        group_size: usize,
        head_dim: usize,
        scale: f32,
        window: impl Fn(usize) -> (usize, usize),
    ) {
        let row = n_head * head_dim;
        out.fill(0.0);
        for t in 0..out.len() / row {
            let (window_start, window_end) = window(t);
            for h in 0..n_head {
                let kv_head = h / group_size;
                let qh = &q[t * row + h * head_dim..t * row + (h + 1) * head_dim];
                let mut scores: Vec<f32> = Vec::new();
                for p in window_start..=window_end {
                    let kh = cache.key_at(p, kv_head, head_dim);
                    scores.push(tensor::dot(qh, kh) * scale);
                }
                if scores.is_empty() {
                    continue;
                }
                tensor::softmax_inplace(&mut scores);
                let o = &mut out[t * row + h * head_dim..t * row + (h + 1) * head_dim];
                for (offset, &weight) in scores.iter().enumerate() {
                    let vh = cache.value_at(window_start + offset, kv_head, head_dim);
                    tensor::axpy_inplace(o, vh, weight);
                }
            }
        }
    }

    fn build(
        n_pos: usize,
        n_head_kv: usize,
        head_dim: usize,
        seed: &mut u32,
    ) -> crate::engine::kv_cache::KvCache {
        let mut next = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 17;
            *seed ^= *seed << 5;
            (*seed as f32 / u32::MAX as f32) * 2.0 - 1.0
        };
        let kv_dim = n_head_kv * head_dim;
        let mut cache = crate::engine::kv_cache::KvCache::new(1, n_pos, kv_dim);
        for _ in 0..n_pos {
            let k: Vec<f32> = (0..kv_dim).map(|_| next()).collect();
            let v: Vec<f32> = (0..kv_dim).map(|_| next()).collect();
            cache.layers[0].push(&k, &v);
        }
        cache
    }

    /// The claim this module rests on: reordering the loops changes nothing at
    /// all, not merely nothing much. Anything short of bit-equality here means
    /// the rewrite altered accumulation order somewhere.
    #[test]
    fn shared_attention_is_bit_identical_to_the_head_outer_form() {
        for &(n_head, n_head_kv) in &[(8usize, 1usize), (8, 2), (4, 4), (6, 3), (1, 1)] {
            for &head_dim in &[16usize, 64, 128] {
                for &n_tokens in &[1usize, 5, 33] {
                    let mut seed = 0x1234_5678u32 ^ (n_head * 31 + head_dim) as u32;
                    let n_pos = n_tokens + 7;
                    let kv = build(n_pos, n_head_kv, head_dim, &mut seed);
                    let cache = &kv.layers[0];
                    let group_size = n_head / n_head_kv;
                    let row = n_head * head_dim;
                    let q: Vec<f32> = (0..n_tokens * row)
                        .map(|i| ((i % 17) as f32 - 8.0) / 8.0)
                        .collect();
                    let start_pos = 3;
                    let win = |t: usize| (0usize, start_pos + t);

                    let mut got = vec![0f32; n_tokens * row];
                    multi_head_attention(
                        &mut got, &q, cache, n_head, group_size, head_dim, 0.125, win,
                    );
                    let mut want = vec![0f32; n_tokens * row];
                    reference(
                        &mut want, &q, cache, n_head, group_size, head_dim, 0.125, win,
                    );
                    assert_eq!(
                        got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                        "n_head {n_head} n_head_kv {n_head_kv} head_dim {head_dim} \
                         n_tokens {n_tokens}: position-outer attention is not \
                         bit-identical to the head-outer form"
                    );
                }
            }
        }
    }

    /// One query over a window long enough to be split across the pool
    /// (`attention_decode_split`) agrees with the head-outer reference to
    /// float reassociation — at a window that is not a whole number of
    /// chunks, a sliding one that starts mid-cache, one K/V head and
    /// several, and a head count that is not a multiple of the group.
    #[test]
    fn a_split_decode_window_matches_the_head_outer_form() {
        for &(n_head, n_head_kv) in &[(8usize, 1usize), (16, 8), (6, 3), (1, 1)] {
            for &head_dim in &[64usize, 256] {
                for &(window_start, n_pos) in &[(0usize, 300usize), (37, 129), (0, 64), (5, 1000)] {
                    let mut seed = 0xA77E_u32 ^ (n_head * 7 + head_dim + n_pos) as u32;
                    let kv = build(window_start + n_pos, n_head_kv, head_dim, &mut seed);
                    let cache = &kv.layers[0];
                    let group_size = n_head / n_head_kv;
                    let row = n_head * head_dim;
                    let q: Vec<f32> = (0..row).map(|i| ((i % 23) as f32 - 11.0) / 11.0).collect();
                    let win = |_t: usize| (window_start, window_start + n_pos - 1);
                    let mut got = vec![0f32; row];
                    multi_head_attention(
                        &mut got, &q, cache, n_head, group_size, head_dim, 0.08, win,
                    );
                    let mut want = vec![0f32; row];
                    reference(
                        &mut want, &q, cache, n_head, group_size, head_dim, 0.08, win,
                    );
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(
                            (g - w).abs() <= 1e-5 * (1.0 + w.abs()),
                            "n_head {n_head} n_head_kv {n_head_kv} head_dim {head_dim} window                              {window_start}+{n_pos} element {i}: split {g} vs reference {w}"
                        );
                    }
                }
            }
        }
    }

    /// A sliding window, which only the gemma path exercised before — and an
    /// empty one, which the `start..=end` loops handled by simply not running
    /// and which a naive `end + 1 - start` would turn into a huge allocation.
    #[test]
    fn shared_attention_handles_sliding_and_empty_windows() {
        let mut seed = 0xC0FE_u32;
        let (n_head, n_head_kv, head_dim, n_tokens) = (8usize, 1usize, 32usize, 12usize);
        let kv = build(n_tokens + 4, n_head_kv, head_dim, &mut seed);
        let cache = &kv.layers[0];
        let row = n_head * head_dim;
        let q: Vec<f32> = (0..n_tokens * row)
            .map(|i| ((i % 13) as f32 - 6.0) / 6.0)
            .collect();
        let sliding = |t: usize| (t.saturating_sub(3), t);

        let mut got = vec![0f32; n_tokens * row];
        multi_head_attention(&mut got, &q, cache, n_head, 8, head_dim, 0.2, sliding);
        let mut want = vec![0f32; n_tokens * row];
        reference(&mut want, &q, cache, n_head, 8, head_dim, 0.2, sliding);
        assert_eq!(
            got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|f| f.to_bits()).collect::<Vec<_>>()
        );

        // `end` before `start`: no positions, output stays zero rather than
        // the implementation trying to size a buffer by a wrapped subtraction.
        let mut empty = vec![7f32; n_tokens * row];
        multi_head_attention(&mut empty, &q, cache, n_head, 8, head_dim, 0.2, |_| (5, 4));
        assert!(empty.iter().all(|v| *v == 0.0));
    }
}
