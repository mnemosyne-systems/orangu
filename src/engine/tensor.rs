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

//! The handful of numeric operations a Llama-style forward pass needs, on
//! plain `f32` slices — not a general ND-array library. Every tensor here
//! is row-major: an `[n_rows, n_cols]` matrix is `n_rows` contiguous rows
//! of `n_cols` elements, matching both ggml's own weight layout and how
//! this project's `engine::loader` returns dequantized tensors.
//!
//! The elementwise ops here (`rmsnorm_inplace`, `add_inplace`, `mul_inplace`,
//! `gelu_inplace`) parallelise across rows/elements with rayon **only above a
//! work threshold** — the multi-token prefill path (`run_layers_cpu`) exercises
//! them on `n_tokens × dim` buffers where the speedup is large, while the
//! single-token decode / CPU-fallback case stays serial so it never pays
//! rayon's task-dispatch overhead. The parallel and serial forms are
//! bit-for-bit identical (each row/element is independent).

use rayon::prelude::*;

/// Row count at/above which `rmsnorm_inplace` parallelises across rows.
pub const PAR_ROWS_THRESHOLD: usize = 32;
/// Element count at/above which `add`/`mul`/`gelu`_inplace parallelise.
const PAR_ELEMS_THRESHOLD: usize = 1 << 15;

/// Dot product of two equal-length `f32` slices, auto-vectorized via
/// AVX2+FMA where available (`RUSTFLAGS`-independent — checked once per
/// call site at runtime, not assumed from `.cargo/config.toml`'s
/// compile-time baseline; see `doc/BUILDING.md`), falling back to
/// [`dot_scalar`] everywhere else.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        // `dot_avx2` uses `_mm256_fmadd_ps`, which needs the `fma` CPUID
        // bit specifically — a real (if now rare) x86_64 CPU can have
        // AVX2 without it, so both must be checked, not just "avx2": an
        // earlier version of this function checked only `avx2`, which
        // would have executed an illegal instruction on such a CPU.
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // Safety: guarded by the runtime feature checks above.
            return unsafe { dot_avx2(a, b) };
        }
    }
    // No runtime check on aarch64: NEON is mandatory in ARMv8-A, the same
    // reason `vecdot`'s dispatch table lists `ISA_BASELINE` as always
    // available. Written as a tail expression rather than an early `return`
    // because on aarch64 the other arm is `cfg`-ed away entirely and this
    // block *is* the tail — which `clippy::needless_return` correctly points
    // out.
    #[cfg(target_arch = "aarch64")]
    {
        dot_neon(a, b)
    }
    #[cfg(not(target_arch = "aarch64"))]
    dot_scalar(a, b)
}

/// Two `float32x4_t` accumulators and `vfmaq_f32`, for the reason [`dot_avx2`]
/// gives — this is the aarch64 half of the same argument.
///
/// It exists because the portable [`dot_scalar`] below **cannot be coaxed into
/// full-width NEON from source**. With the accumulator lanes written out LLVM
/// does vectorize it, but it picks de-interleaving `ld2` loads into four
/// 2-lane registers and separate `fmul`/`fadd` — correct, half the machine's
/// width, and twice the instruction count. Writing the accumulators as two
/// explicit arrays of four changes nothing; the SLP vectorizer canonicalises
/// both spellings to the same output. Verified by `objdump` across three
/// spellings before reaching for intrinsics — see
/// `doc/perf/annotate-dot_scalar.txt`.
///
/// Fused multiply-add, unlike `axpy_inplace` next door: an FMA rounds once
/// where a separate multiply and add round twice, and `dot` is allowed to
/// differ there because its reference is not a specific scalar loop.
#[cfg(target_arch = "aarch64")]
fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len().min(b.len());
    // Safety: every load below is bounded by `i + 8 <= n <= a.len().min(b.len())`,
    // and NEON is unconditionally present on this target.
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut i = 0;
        while i + DOT_LANES <= n {
            acc0 = vfmaq_f32(acc0, vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            i += DOT_LANES;
        }
        let mut total = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            total += a[i] * b[i];
            i += 1;
        }
        total
    }
}

/// Lanes in [`dot_scalar`]'s accumulator. Eight, for the reason spelled out
/// on [`dot_avx2`]: enough independent chains to cover FMA latency, and
/// two NEON `float32x4_t` registers' worth on aarch64.
const DOT_LANES: usize = 8;

/// Default right-hand operands per [`dot_multi`] call, when
/// `engine::attention` is not told otherwise.
///
/// **Four, measured.** Widths interleaved across rounds in one build with width 1
/// as the in-build control (`doc/perf/attn-batch/`), SmolLM2-360M `Q4_K_S`:
///
/// | prompt | width 1 | width 2 | width 4 |
/// |---|---:|---:|---:|
/// | 2237 tok, rounds 2-3 | 12.93 / 12.94 | +1.3% / +1.8% | **+1.9% / +1.9%** |
/// | 4447 tok, 2 rounds | 8.59 / 9.00 | — | **+3.5% / 0.0%** |
///
/// Four was never worse than two and never worse than one; two trails it by
/// 0.2-0.8%, consistently in sign and never by much, so **two is the conservative
/// choice if a narrower-bus part ever shows trouble** — the numbers do not
/// separate them sharply.
///
/// The trade-off runs both ways, which is why this is measured rather than
/// chosen. A wider batch amortizes the shared query load, the accumulator zeroing
/// and the output row's load/store; it also puts that many strided cache rows in
/// flight per thread, and `PERFORMANCE.md` records four-row blocking in the GEMV
/// kernel gaining +10% single-threaded and losing 4-10% at four threads for
/// exactly that reason. Here the two nearly cancel: the instruction shares
/// predicted ~10% end-to-end and ~2% arrived.
///
/// **This box is the worst case for a wide batch** — least bandwidth per core in
/// the range orangu targets — so the stream penalty is at its largest here while
/// the issue saving is machine-independent. Expect a wider batch to pay better on
/// an A76-or-later part, and re-run the sweep there rather than assuming it.
/// `ORANGU_ATTENTION_BATCH` overrides this without a rebuild.
pub const DOT_MULTI: usize = 4;

/// `N` dot products sharing one left operand, each **bit-identical** to [`dot`]
/// of the same pair.
///
/// `engine::attention`'s score loop is one `dot` per (query, head, position),
/// and `perf annotate` on a 2048-token prefill says where that goes: 21.3% of
/// the kernel is the *query* load `ldp q5, q6, [x0, #-0x10]` and 11.0% the key
/// load, against **0.8% for the `fmla`**. Not bandwidth — the L1 miss rate over
/// that window is 1.11%, and 671 M misses in 60 s is 0.72 GB/s against a
/// 3.40 GB/s bus. Load *issue*: two 128-bit loads per two FMAs, at IPC 1.02 on a
/// 3-wide core.
///
/// The query is the same `head_dim` floats for every position in a window, so
/// loading it once per `N` positions removes `(N-1)/N` of the larger of those two
/// lines. Per eight elements this issues 2 query loads and `2N` key loads for
/// `8N` MACs, against `4N` loads for the same work from `N` separate [`dot`]
/// calls. What it costs in exchange is `N` strided rows in flight; see
/// [`DOT_MULTI`].
///
/// **Bit-identical, not merely close**, by design: each output keeps its own pair
/// of accumulators laid out exactly as [`dot_neon`]'s, so lane assignment and
/// summation order match a single `dot` per output. `engine::attention`'s
/// bit-identity test against the head-outer reference therefore still holds with
/// this in the score loop — if it fails, this accumulator structure has drifted
/// from `dot_neon`'s, which is what it is there to catch.
///
/// `#[inline(always)]` because this is called from attention's innermost loop and
/// is big enough that LLVM declines to inline it unprompted; `engine::vecdot`
/// marks its per-block kernels the same way for the same reason.
#[inline(always)]
pub fn dot_multi<const N: usize>(a: &[f32], b: [&[f32]; N]) -> [f32; N] {
    #[cfg(target_arch = "aarch64")]
    {
        dot_multi_neon(a, b)
    }
    // x86-64 with the crate's own `+avx2,+fma` floor in effect: `wide`'s
    // `f32x8` *is* `__m256` there and its `mul_add` *is* `_mm256_fmadd_ps`
    // (both selected by the same `target_feature` cfgs), so one body of safe
    // code reproduces `dot_avx2`'s four-accumulator structure exactly. This
    // is what the note that used to sit here asked for.
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        dot_multi_wide(a, b)
    }
    // Anywhere else — a build without the AVX2 floor, or a non-x86 non-ARM
    // target — defer to `dot`, which is exactly what this did everywhere
    // before. The compile-time gate rather than a runtime one is deliberate:
    // `wide` picks its lane width from `target_feature` at compile time, so a
    // *runtime* check could pass on an AVX2 machine while `f32x8` had been
    // compiled down to SSE, and the results would then not match `dot`'s
    // own runtime-selected `dot_avx2`. Gating on the same cfgs `wide` gates
    // on is the only way to promise they agree.
    #[cfg(not(any(
        target_arch = "aarch64",
        all(
            target_arch = "x86_64",
            target_feature = "avx2",
            target_feature = "fma"
        )
    )))]
    std::array::from_fn(|j| dot(a, b[j]))
}

/// The x86-64 kernel behind [`dot_multi`], in `wide`'s portable `f32x8`.
///
/// **Bit-identical to `dot_avx2` per output**, which is the whole contract —
/// `engine::attention` runs a bit-identity test against a head-outer
/// reference that calls `dot` directly, and it holds only if every step here
/// matches: four accumulators, the 32-element main loop, the 8-element loop
/// into `acc0` alone, the `(acc0+acc1) + (acc2+acc3)` combine, the sequential
/// eight-lane sum, then the scalar remainder. Each is a line-for-line mirror
/// of `dot_avx2`; changing any of them changes attention's output.
///
/// `mul_add` rather than `*` and `+`: `wide` lowers it to `_mm256_fmadd_ps`
/// under `+avx,+fma`, which is what `dot_avx2` issues. A separate multiply
/// and add would round twice where the FMA rounds once and break the
/// identity.
///
/// The point of the function is the shared load: `a` is read once per eight
/// elements and used `N` times, where `N` separate `dot` calls read it `N`
/// times. See [`dot_multi`] for the load-issue measurement that motivates it.
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline(always)]
fn dot_multi_wide<const N: usize>(a: &[f32], b: [&[f32]; N]) -> [f32; N] {
    use wide::f32x8;

    let n = b.iter().fold(a.len(), |m, s| m.min(s.len()));
    let mut acc0 = [f32x8::ZERO; N];
    let mut acc1 = [f32x8::ZERO; N];
    let mut acc2 = [f32x8::ZERO; N];
    let mut acc3 = [f32x8::ZERO; N];
    let load = |s: &[f32], i: usize| -> f32x8 {
        let mut lane = [0f32; 8];
        lane.copy_from_slice(&s[i..i + 8]);
        f32x8::from(lane)
    };

    let mut i = 0usize;
    while i + 32 <= n {
        // Loaded once, used `N` times — the reason this function exists.
        let a0 = load(a, i);
        let a1 = load(a, i + 8);
        let a2 = load(a, i + 16);
        let a3 = load(a, i + 24);
        for j in 0..N {
            acc0[j] = a0.mul_add(load(b[j], i), acc0[j]);
            acc1[j] = a1.mul_add(load(b[j], i + 8), acc1[j]);
            acc2[j] = a2.mul_add(load(b[j], i + 16), acc2[j]);
            acc3[j] = a3.mul_add(load(b[j], i + 24), acc3[j]);
        }
        i += 32;
    }
    while i + 8 <= n {
        let a0 = load(a, i);
        for j in 0..N {
            acc0[j] = a0.mul_add(load(b[j], i), acc0[j]);
        }
        i += 8;
    }

    std::array::from_fn(|j| {
        let acc = (acc0[j] + acc1[j]) + (acc2[j] + acc3[j]);
        let mut sum: f32 = acc.to_array().iter().sum();
        for k in i..n {
            sum += a[k] * b[j][k];
        }
        sum
    })
}

/// `out[r] = dot(a, rows[r * row_len .. (r + 1) * row_len])` for every row of a
/// flat row-major matrix — [`dot_multi`] applied across a whole projection.
///
/// This is the shape a "one vector against many rows" projection actually has,
/// and writing it out at the call site invites writing it as a plain loop of
/// [`dot`] — which is what `engine::arch::kda` and `engine::arch::glm`'s
/// multi-head-latent-attention absorb steps both did. Each of those reloads
/// `a` once per row; batching by [`DOT_MULTI`] loads it once per four, which
/// is the whole point of `dot_multi`'s existence.
///
/// **Bit-identical to one [`dot`] per row**, because `dot_multi` is: the
/// remainder rows past the last full batch go through `dot` itself.
pub fn dot_rows(a: &[f32], rows: &[f32], row_len: usize, out: &mut [f32]) {
    debug_assert_eq!(rows.len(), out.len() * row_len);
    let row = |r: usize| &rows[r * row_len..(r + 1) * row_len];
    let n = out.len();
    let mut r = 0usize;
    while r + DOT_MULTI <= n {
        let batch: [&[f32]; DOT_MULTI] = std::array::from_fn(|k| row(r + k));
        out[r..r + DOT_MULTI].copy_from_slice(&dot_multi(a, batch));
        r += DOT_MULTI;
    }
    for (r, slot) in out.iter_mut().enumerate().skip(r) {
        *slot = dot(a, row(r));
    }
}

/// The aarch64 kernel behind [`dot_multi`]: `2N` accumulators, two per output,
/// mirroring [`dot_neon`]'s pair exactly.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot_multi_neon<const N: usize>(a: &[f32], b: [&[f32]; N]) -> [f32; N] {
    use std::arch::aarch64::*;
    let n = b.iter().fold(a.len(), |m, s| m.min(s.len()));
    // Safety: every load is bounded by `i + 8 <= n`, the minimum length over `a`
    // and all of `b`. NEON is unconditional on this target.
    unsafe {
        let mut acc0 = [vdupq_n_f32(0.0); N];
        let mut acc1 = [vdupq_n_f32(0.0); N];
        let pa = a.as_ptr();
        let pb: [*const f32; N] = std::array::from_fn(|j| b[j].as_ptr());
        let mut i = 0;
        while i + DOT_LANES <= n {
            // Loaded once, used `2N` times: the whole point of the function.
            let a0 = vld1q_f32(pa.add(i));
            let a1 = vld1q_f32(pa.add(i + 4));
            for j in 0..N {
                acc0[j] = vfmaq_f32(acc0[j], a0, vld1q_f32(pb[j].add(i)));
                acc1[j] = vfmaq_f32(acc1[j], a1, vld1q_f32(pb[j].add(i + 4)));
            }
            i += DOT_LANES;
        }
        let mut out = [0f32; N];
        for j in 0..N {
            // Same reduction and same scalar tail as `dot_neon`, in the same
            // order, which is what makes each result bit-identical to it.
            let mut total = vaddvq_f32(vaddq_f32(acc0[j], acc1[j]));
            let mut t = i;
            while t < n {
                total += a[t] * b[j][t];
                t += 1;
            }
            out[j] = total;
        }
        out
    }
}

/// The portable path: every target without one of the two vector kernels,
/// and the reference both of them are tested against.
///
/// It is no longer a plain `.sum()`. `dot_avx2` below documents at length why
/// one accumulator is the wrong shape here: a single running total makes the
/// loop a dependency chain of `n` FMAs at ~4 cycles of latency each, when the
/// core can issue two per cycle. That reasoning was never x86-specific, but
/// for most of this file's life the *implementation* was, so every other
/// target — including the aarch64 reference box, which has no AVX2 by
/// construction — silently took the serial form. It matters because of where
/// `dot` is called from: `engine::attention` runs one per (query, head,
/// window position).
///
/// Rust will not reassociate `f32` addition on its own — that is a
/// correctness guarantee, not a missed optimization — so the accumulator
/// lanes have to be written out before LLVM may vectorize at all.
///
/// **The `chunks_exact` pairing is load-bearing, not style.** An earlier
/// version of this loop indexed `a[i + lane]` against a length derived from
/// `a.len().min(b.len())`, and LLVM could not prove those indices in bounds:
/// it emitted a compare-and-branch per element and vectorized nothing, so the
/// rewrite bought eight scalar chains and sixteen bounds checks per iteration
/// and no vectors at all. `chunks_exact` yields slices whose length is known
/// at compile time, which eliminates the checks and lets the vectorizer run.
/// Verified by `objdump`, not assumed — see
/// `doc/perf/annotate-dot_scalar.txt`.
///
/// What it will *not* do is reach full width; that is why [`dot_neon`] exists
/// above rather than relying on this. Do not delete either vector kernel in
/// favour of this one on the strength of it "auto-vectorizing".
///
/// Summation order changes, exactly as it does on the vector paths, and for
/// the same reason it is fine there: `dot` has never been the reference for a
/// bit-exact claim (`axpy_inplace` next door is). Blocked summation is if
/// anything *more* accurate than a running total, not less.
///
/// On aarch64 [`dot_neon`] always wins the dispatch, so outside `cfg(test)`
/// nothing calls this — hence the narrow `allow`. It is kept, and kept
/// correct, because the tests check both vector kernels against it. On x86-64
/// it is live whenever AVX2 or FMA is absent.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    const HALF: usize = DOT_LANES / 2;
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);

    // Two arrays of `HALF`, not one of `DOT_LANES`. Given a single 8-element
    // accumulator LLVM keeps eight lanes but reaches them with de-interleaving
    // `ld2` loads into four 2-lane registers — correct, and half the width the
    // machine offers. Split explicitly, each half maps to one `float32x4_t`
    // with contiguous loads. Same eight chains either way.
    let mut acc0 = [0f32; HALF];
    let mut acc1 = [0f32; HALF];

    // `chunks_exact`, not `as_chunks`: the tail below is read through
    // `ChunksExact::remainder`, and the two halves are advanced together with
    // `by_ref`. `as_chunks` returns a slice pair with neither method, so the
    // lint's suggestion does not apply to this shape.
    #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
    let mut ca = a.chunks_exact(DOT_LANES);
    #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
    let mut cb = b.chunks_exact(DOT_LANES);
    for (x, y) in ca.by_ref().zip(cb.by_ref()) {
        for lane in 0..HALF {
            acc0[lane] += x[lane] * y[lane];
            acc1[lane] += x[HALF + lane] * y[HALF + lane];
        }
    }

    // Pairwise rather than left-to-right, so the reduction itself does not
    // reintroduce a chain of `DOT_LANES` adds.
    let mut total =
        ((acc0[0] + acc1[0]) + (acc0[1] + acc1[1])) + ((acc0[2] + acc1[2]) + (acc0[3] + acc1[3]));
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        total += x * y;
    }
    total
}

/// Four independent accumulators, not one.
///
/// A single accumulator makes the loop a **dependency chain**: each
/// `_mm256_fmadd_ps` has to wait for the previous one to retire, so a
/// `head_dim = 256` dot product serialises 32 FMAs at ~4 cycles of latency
/// each where the core could otherwise issue two per cycle. That is the loop's
/// real cost — the arithmetic is nowhere near the limit, the chain is — and
/// attention runs one of these per query × head × window position.
///
/// Four chains cover the latency (4 cycles × 2 per cycle needs ≥ 8 in flight,
/// and each iteration issues 4 independent FMAs plus their loads). Widening
/// past four stops paying: the loads become the constraint.
///
/// This changes the *summation order* — four partial sums combined pairwise at
/// the end rather than one running total — so it is not bit-identical to the
/// single-accumulator form. That is float reassociation, the same kind
/// `dot_scalar` and the vector path have always differed by (a sequential sum
/// versus eight lanes plus a horizontal reduction), and it is why `dot` has
/// never been the reference for a bit-exact claim. `axpy_inplace` next door
/// *is* bit-exact, because its reference is a specific scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    unsafe {
        let n = a.len().min(b.len());
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut buf = [0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum: f32 = buf.iter().sum();
        for j in i..n {
            sum += a[j] * b[j];
        }
        sum
    }
}

/// `out[i] += scale * v[i]` — attention's value accumulation.
///
/// The companion to [`dot`], and it exists for the same reason. Attention runs
/// exactly as many of these as it runs dot products (one per query × head ×
/// window position), but only the dot product was ever vectorized; this half
/// was a `out.iter_mut().zip(v.iter())` loop, and a CPU profile of prefill
/// found the zip's own iteration machinery — `next`, `spec_next`,
/// `unchecked_add` — accounting for more samples than the arithmetic it was
/// carrying.
///
/// **Bit-exact with the scalar form**, deliberately: a separate multiply and
/// add, not `_mm256_fmadd_ps`. An FMA rounds once where the scalar rounds
/// twice, so fusing here would change every attention output slightly and cost
/// the ability to verify this by byte-comparing a generation against the
/// previous build. [`dot`] can use FMA because its own reference is the same
/// AVX2 code; this one's reference is the loop it replaced.
pub fn axpy_inplace(out: &mut [f32], v: &[f32], scale: f32) {
    debug_assert_eq!(out.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    {
        // AVX2 alone is enough — no `fma` bit needed, unlike `dot`.
        if is_x86_feature_detected!("avx2") {
            // Safety: guarded by the runtime feature check above.
            unsafe { axpy_avx2(out, v, scale) };
            return;
        }
    }
    axpy_scalar(out, v, scale);
}

fn axpy_scalar(out: &mut [f32], v: &[f32], scale: f32) {
    for (o, vi) in out.iter_mut().zip(v.iter()) {
        *o += scale * vi;
    }
}

/// `N` value rows accumulated into one output row in a single pass —
/// `out[i] += Σⱼ scale[j] · v[j][i]` — **bit-identical** to `N`
/// [`axpy_inplace`] calls in the same order.
///
/// [`dot_multi`]'s counterpart, for attention's other half. `perf annotate` put
/// 20.4% of the kernel in this half's value load, 4.9% in loading the output row
/// and 8.0% in storing it again, against 0.8% for the arithmetic. Per position
/// the output row is loaded, updated and stored; taking `N` positions at once
/// loads and stores it **once**.
///
/// Bit-identical because the per-element sequence is unchanged:
/// `(((o + s₀v₀) + s₁v₁) + …)`, each multiply and add rounding separately, in
/// ascending row order. That matters more here than for [`dot`]:
/// `axpy_inplace`'s documented reference is *the scalar loop it replaced*, so
/// this inherits that contract rather than getting to pick a new one. No FMA,
/// for the reason spelled out there.
#[inline(always)]
pub fn axpy_multi<const N: usize>(out: &mut [f32], v: [&[f32]; N], scale: [f32; N]) {
    #[cfg(target_arch = "aarch64")]
    {
        axpy_multi_neon(out, v, scale);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        axpy_multi_wide(out, v, scale);
    }
    // Anywhere else — a build without the AVX2 floor, or a target that is
    // neither — literally the calls this batches, so trivially bit-identical
    // and exactly what every target did before the kernels existed.
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    for j in 0..N {
        axpy_inplace(out, v[j], scale[j]);
    }
}

/// The x86-64 kernel behind [`axpy_multi`], in `wide`'s portable `f32x8` —
/// the counterpart to [`dot_multi_wide`], closing the same aarch64-only
/// asymmetry on the other half of attention.
///
/// **No `mul_add`, anywhere.** [`axpy_inplace`] documents at length that its
/// reference is the scalar loop it replaced, which rounds the multiply and
/// the add separately; an FMA rounds once and would change every attention
/// output. `acc += s[j] * load(..)` is that pair — `wide`'s `AddAssign` is
/// `*self = *self + rhs`, and Rust never contracts a separate multiply and
/// add into an FMA on its own, so the two roundings survive. This
/// is the one place in the file where `wide`'s `mul_add` would be a bug
/// rather than an optimization, which is why it is called out here as well
/// as there.
///
/// Bit-identity does not depend on the chunk width at all, unlike
/// [`dot_multi_wide`]'s: each output element's value depends only on its own
/// `out[i]`, `v[j][i]` and `scale[j]`, and the order over `j` is ascending in
/// both forms. Vectorizing changes which elements are computed together, not
/// the sequence any one of them goes through.
///
/// Gated on `avx2` alone, without `fma` — the same gate [`axpy_inplace`]'s
/// own runtime check uses, and for the same reason: there is no FMA here to
/// need it.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn axpy_multi_wide<const N: usize>(out: &mut [f32], v: [&[f32]; N], scale: [f32; N]) {
    use wide::f32x8;

    let n = v.iter().fold(out.len(), |m, s| m.min(s.len()));
    let s: [f32x8; N] = std::array::from_fn(|j| f32x8::from(scale[j]));
    let load = |slice: &[f32], i: usize| -> f32x8 {
        let mut lane = [0f32; 8];
        lane.copy_from_slice(&slice[i..i + 8]);
        f32x8::from(lane)
    };

    let mut i = 0usize;
    while i + 8 <= n {
        // One load and one store of the output chunk for all `N` rows — the
        // reason this function exists. `perf annotate` put 4.9% of the
        // attention kernel in loading this row and 8.0% in storing it.
        let mut acc = load(out, i);
        for j in 0..N {
            acc += s[j] * load(v[j], i);
        }
        out[i..i + 8].copy_from_slice(&acc.to_array());
        i += 8;
    }
    while i < n {
        let mut acc = out[i];
        for j in 0..N {
            acc += scale[j] * v[j][i];
        }
        out[i] = acc;
        i += 1;
    }
}

/// The aarch64 kernel behind [`axpy_multi`].
///
/// Intrinsics rather than the vectorizer even though [`axpy_scalar`] *is*
/// auto-vectorized successfully: that loop has one independent output element per
/// iteration and nothing to reassociate, while this has an `N`-deep dependent
/// chain per element whose order must not be touched.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn axpy_multi_neon<const N: usize>(out: &mut [f32], v: [&[f32]; N], scale: [f32; N]) {
    use std::arch::aarch64::*;
    let n = v.iter().fold(out.len(), |m, s| m.min(s.len()));
    // Safety: every access is bounded by `n`, the minimum length across `out` and
    // all of `v`. NEON is unconditional on this target.
    unsafe {
        let s: [float32x4_t; N] = std::array::from_fn(|j| vdupq_n_f32(scale[j]));
        let po = out.as_mut_ptr();
        let pv: [*const f32; N] = std::array::from_fn(|j| v[j].as_ptr());
        let mut i = 0;
        while i + 4 <= n {
            // One load and one store of the output chunk for all `N` rows.
            let mut acc = vld1q_f32(po.add(i));
            for j in 0..N {
                acc = vaddq_f32(acc, vmulq_f32(s[j], vld1q_f32(pv[j].add(i))));
            }
            vst1q_f32(po.add(i), acc);
            i += 4;
        }
        while i < n {
            let mut acc = *po.add(i);
            for j in 0..N {
                acc += scale[j] * *pv[j].add(i);
            }
            *po.add(i) = acc;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2(out: &mut [f32], v: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let n = out.len().min(v.len());
        let chunks = n / 8;
        let vs = _mm256_set1_ps(scale);
        for i in 0..chunks {
            let vo = _mm256_loadu_ps(out.as_ptr().add(i * 8));
            let vv = _mm256_loadu_ps(v.as_ptr().add(i * 8));
            // Multiply then add, matching `axpy_scalar`'s two roundings.
            let prod = _mm256_mul_ps(vs, vv);
            _mm256_storeu_ps(out.as_mut_ptr().add(i * 8), _mm256_add_ps(vo, prod));
        }
        for i in chunks * 8..n {
            *out.get_unchecked_mut(i) += scale * *v.get_unchecked(i);
        }
    }
}

/// In-place RMSNorm over each row of `x` (`[n_tokens, dim]`), scaled by
/// `weight` (`[dim]`) — `x[t,i] = x[t,i] / rms(x[t,:]) * weight[i]`.
pub fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], n_tokens: usize, dim: usize, eps: f32) {
    debug_assert_eq!(x.len(), n_tokens * dim);
    debug_assert_eq!(weight.len(), dim);
    let norm_row = |row: &mut [f32]| {
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for (v, w) in row.iter_mut().zip(weight.iter()) {
            *v = *v * scale * w;
        }
    };
    if n_tokens >= PAR_ROWS_THRESHOLD {
        x.par_chunks_mut(dim).for_each(norm_row);
    } else {
        x.chunks_mut(dim).for_each(norm_row);
    }
}

/// RMSNorm from `src` into `dst` — the out-of-place form of
/// [`rmsnorm_inplace`], for the overwhelmingly common case where the caller
/// needs *both* the normalized rows and the untouched input.
///
/// That case used to be written `let mut normed = x.clone();
/// rmsnorm_inplace(&mut normed, ..)`, once or twice per transformer layer in
/// every architecture, and the clone is pure waste: RMSNorm already writes
/// every element of its output, so copying the input there first is a full
/// pass over the hidden state whose result is immediately overwritten. At
/// prefill widths that is megabytes per layer, allocated and freed again per
/// layer.
///
/// `dst` is a caller-owned scratch buffer hoisted out of the layer loop, so
/// the allocation happens once per forward pass rather than once per norm.
/// It is resized rather than cleared: the values are all overwritten, and
/// `clear` + `resize` would zero-fill a buffer that is about to be written
/// anyway.
///
/// **Bit-identical to [`rmsnorm_inplace`]**, and deliberately so — this
/// replaces it at every call site that was cloning, across every
/// architecture, so any difference would move every model's output. The row
/// kernel is the same expression in the same order: the sum of squares
/// accumulates left to right over the row, and each element is
/// `(v * scale) * w`, not `v * (scale * w)`.
pub fn rmsnorm_into(
    dst: &mut Vec<f32>,
    src: &[f32],
    weight: &[f32],
    n_tokens: usize,
    dim: usize,
    eps: f32,
) {
    debug_assert_eq!(src.len(), n_tokens * dim);
    debug_assert_eq!(weight.len(), dim);
    dst.resize(n_tokens * dim, 0.0);
    let norm_row = |(out, row): (&mut [f32], &[f32])| {
        let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let scale = 1.0 / (mean_sq + eps).sqrt();
        for ((o, v), w) in out.iter_mut().zip(row.iter()).zip(weight.iter()) {
            *o = *v * scale * w;
        }
    };
    if n_tokens >= PAR_ROWS_THRESHOLD {
        dst.par_chunks_mut(dim)
            .zip(src.par_chunks(dim))
            .for_each(norm_row);
    } else {
        dst.chunks_mut(dim).zip(src.chunks(dim)).for_each(norm_row);
    }
}

/// Resizes `buf` to `len` and returns it with **every element zero** — for
/// a reused buffer that is *accumulated into* rather than overwritten.
///
/// The `clear` is the whole point, and it is the opposite of what
/// [`rmsnorm_into`] does. There, every element is written by the kernel, so
/// zeroing first is a wasted pass and a bare `resize` is right. Here the
/// caller adds into what it finds, so a retained prefix would contribute
/// last layer's values to this layer's sum — silently, and only for the
/// layers after the first. `clear` drops the length to zero so `resize`
/// treats every element as new and writes it.
///
/// One pass, not two: `resize` on an empty `Vec` fills from its own
/// argument. `resize` followed by `fill(0.0)` would write the retained
/// prefix twice.
pub fn zeroed_to(buf: &mut Vec<f32>, len: usize) -> &mut [f32] {
    buf.clear();
    buf.resize(len, 0.0);
    buf
}

/// In-place softmax over a single row.
///
/// **The summation order is part of the contract**, not an implementation
/// detail: the exponentials accumulate left to right in one `f32`, and every
/// element is then divided by that sum. Reassociating the sum — which is the
/// first thing a vectorized rewrite would do — moves the denominator by an
/// ulp or two and therefore moves every attention weight and every sampled
/// probability that depends on it.
///
/// Nothing forced that order until now. `engine::attention`'s bit-identity
/// tests compare a position-outer implementation against a head-outer
/// *reference* that calls this same function, so a change here moves both
/// sides equally and they cannot see it. The guard is
/// `softmax_is_bit_exact_with_its_written_out_reference`, which spells the
/// intended sequence out longhand rather than calling this, and
/// `sampling::softmax_pairs` — a second copy of this computation over
/// `(u32, f32)` pairs — is pinned to the same reference by
/// `sampling_softmax_agrees_with_the_tensor_one`.
///
/// The `sum > 0.0` guard covers the **empty** row, where `sum` stays `0.0`
/// and dividing would be a division by zero. It does *not* rescue a row that
/// is entirely `-inf`: subtracting the maximum gives `-inf - -inf`, which is
/// `NaN` before any division, so `sum` is `NaN`, the guard's comparison is
/// false, and the row comes back `NaN`. That is left alone rather than
/// special-cased because it is unreachable — after the max is subtracted the
/// largest element is exactly `0.0` and contributes `exp(0) = 1`, so any
/// non-empty finite row has `sum >= 1`; and the one place this engine writes
/// `-inf` (`arch::inkling`'s padding-vocab mask) writes it beside finite
/// logits. `engine::attention` never reaches here with an empty window
/// either — it returns a zeroed row first.
pub fn softmax_inplace(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// The largest element of `x` (`-inf` for an empty slice), four lanes at a
/// time on aarch64 and eight under `AVX2` — a softmax's first pass over an
/// attention row.
pub fn max_f32(x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the loop reads only within `x`.
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut acc = [vdupq_n_f32(f32::NEG_INFINITY); 4];
        let mut i = 0;
        while i + 16 <= n {
            for (l, a) in acc.iter_mut().enumerate() {
                *a = vmaxq_f32(*a, vld1q_f32(x.as_ptr().add(i + 4 * l)));
            }
            i += 16;
        }
        let v = vmaxq_f32(vmaxq_f32(acc[0], acc[1]), vmaxq_f32(acc[2], acc[3]));
        let mut max = vmaxvq_f32(v);
        for &e in &x[i..] {
            max = max.max(e);
        }
        max
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by the check above.
        return unsafe { max_f32_avx2(x) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    x.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// [`max_f32`] on `AVX2`: four eight-lane running maxima, so the loop is
/// not one dependency chain.
///
/// # Safety
/// `AVX2` must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn max_f32_avx2(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut i = 0;
    // SAFETY: every load is below `i + 32 <= n`.
    let mut max = unsafe {
        let mut acc = [_mm256_set1_ps(f32::NEG_INFINITY); 4];
        while i + 32 <= n {
            for (l, a) in acc.iter_mut().enumerate() {
                *a = _mm256_max_ps(*a, _mm256_loadu_ps(x.as_ptr().add(i + 8 * l)));
            }
            i += 32;
        }
        let v = _mm256_max_ps(_mm256_max_ps(acc[0], acc[1]), _mm256_max_ps(acc[2], acc[3]));
        let h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        let h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
        _mm_cvtss_f32(h)
    };
    for &e in &x[i..] {
        max = max.max(e);
    }
    max
}

/// `x = e^(x − shift)` in place, returning the sum — a softmax's
/// exponentials and its denominator in one pass, on [`exp_inplace`]'s
/// approximation.
pub fn exp_shifted_sum(x: &mut [f32], shift: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the loop reads and writes only
    // within `x`.
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let s = vdupq_n_f32(shift);
        let mut acc = [vdupq_n_f32(0.0); 2];
        let mut i = 0;
        while i + 8 <= n {
            for (l, a) in acc.iter_mut().enumerate() {
                let p = x.as_mut_ptr().add(i + 4 * l);
                let e = exp_neon(vsubq_f32(vld1q_f32(p), s));
                vst1q_f32(p, e);
                *a = vaddq_f32(*a, e);
            }
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc[0], acc[1]));
        for v in x[i..].iter_mut() {
            *v = (*v - shift).exp();
            sum += *v;
        }
        sum
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by the checks above.
        return unsafe { exp_shifted_sum_avx2(x, shift) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in x.iter_mut() {
            *v -= shift;
        }
        exp_inplace(x);
        x.iter().sum()
    }
}

/// [`exp_shifted_sum`] on `AVX2` + `FMA`: subtract, [`exp_avx2`], store and
/// sum in one pass, two eight-lane partial sums.
///
/// # Safety
/// `AVX2` and `FMA` must be available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_shifted_sum_avx2(x: &mut [f32], shift: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let mut i = 0;
    // SAFETY: every load and store is below `i + 16 <= n`; `exp_avx2`'s
    // features are this function's.
    let mut sum = unsafe {
        let s = _mm256_set1_ps(shift);
        let mut acc = [_mm256_setzero_ps(); 2];
        while i + 16 <= n {
            for (l, a) in acc.iter_mut().enumerate() {
                let p = x.as_mut_ptr().add(i + 8 * l);
                let e = exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(p), s));
                _mm256_storeu_ps(p, e);
                *a = _mm256_add_ps(*a, e);
            }
            i += 16;
        }
        let v = _mm256_add_ps(acc[0], acc[1]);
        let h = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let h = _mm_add_ps(h, _mm_movehl_ps(h, h));
        _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)))
    };
    for v in x[i..].iter_mut() {
        *v = (*v - shift).exp();
        sum += *v;
    }
    sum
}

/// Elementwise `e^x` in place, four or eight lanes at a time where the
/// hardware has it — the same [`exp_neon`]/[`exp_avx2`] approximation
/// `gelu_inplace` runs on, so a softmax over a large attention block pays
/// for its exponentials what the GELU does rather than a library call per
/// element. Accurate to a few parts in a million, which is noise for a
/// probability; the scalar [`softmax_inplace`] above keeps `libm`'s `exp`
/// for the sampler and the language models' attention, whose references
/// are bit-exact.
#[cfg_attr(all(target_arch = "aarch64", not(test)), allow(dead_code))]
pub fn exp_inplace(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64; the loop reads and writes only
    // within `x`.
    unsafe {
        use std::arch::aarch64::*;
        let n = x.len();
        let mut i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(x.as_ptr().add(i));
            vst1q_f32(x.as_mut_ptr().add(i), exp_neon(v));
            i += 4;
        }
        for v in x[i..].iter_mut() {
            *v = v.exp();
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by the checks above; reads and writes only
            // within `x`.
            unsafe {
                use std::arch::x86_64::*;
                let n = x.len();
                let mut i = 0;
                while i + 8 <= n {
                    let v = _mm256_loadu_ps(x.as_ptr().add(i));
                    _mm256_storeu_ps(x.as_mut_ptr().add(i), exp_avx2(v));
                    i += 8;
                }
                for v in x[i..].iter_mut() {
                    *v = v.exp();
                }
            }
            return;
        }
        for v in x.iter_mut() {
            *v = v.exp();
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for v in x.iter_mut() {
        *v = v.exp();
    }
}

/// SiLU (`x * sigmoid(x)`), a.k.a. swish — the activation SwiGLU's gate
/// projection uses.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Logistic sigmoid — MoE shared-expert gating and the gated-delta-net
/// layer gate (`engine::arch::qwen35moe`) both use this directly (unlike
/// `silu`, without multiplying back by `x`).
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `ln(1 + e^x)`, ggml's own `op_softplus` formula exactly
/// (`ggml-cpu/unary-ops.cpp`) including its overflow guard.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// L2-normalizes `x` in place: `x[i] /= max(||x||_2, eps)` — ggml's
/// `ggml_l2_norm` (`ggml-cpu/ops.cpp`), used by gated-delta-net's Q/K norm
/// (distinct from RMSNorm: no averaging over `dim`, and no learned weight).
pub fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(eps);
    for v in x.iter_mut() {
        *v /= norm;
    }
}

/// GELU (tanh approximation), the activation Gemma's GEGLU FFN uses —
/// ggml's own `ggml_gelu_f32` formula exactly (`ggml-cpu/vec.h`), not the
/// erf-exact variant.
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * (1.0 + GELU_COEF_A * x * x)).tanh())
}

/// `sqrt(2/pi)`, and the cubic's coefficient — ggml's own values. Module
/// scope so [`gelu`] and its vector twin cannot drift apart.
const SQRT_2_OVER_PI: f32 = 0.797_884_6;
const GELU_COEF_A: f32 = 0.044715;

/// Which two elements of a head RoPE rotates together — llama.cpp's own
/// `LLAMA_ROPE_TYPE_NEOX` vs `LLAMA_ROPE_TYPE_NORM`, chosen **per
/// architecture** by `llama_model_rope_type` (`src/llama-model.cpp`), not
/// per file and not globally.
///
/// This is not a stylistic detail: the two conventions rotate *different
/// pairs of numbers by the same angles*, so using the wrong one is silently
/// wrong rather than an error. It degrades gracefully in the worst way —
/// position 0 is the identity under both, and small positions rotate by
/// small angles, so a short prompt still produces plausible text while a
/// longer one collapses into repetition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// Pairs offset by `rope_dim / 2`: element `i` with element `i +
    /// rope_dim/2` (ggml's `rotate_pairs(n_dims, n_dims/2, ..)`). Used by
    /// `qwen2`/`qwen3`/`qwen3vl`/`phi3`/`falcon` and the whole gemma family.
    Neox,
    /// Pairs of *consecutive* elements: `2p` with `2p+1` (ggml's
    /// `rotate_pairs(n_dims, 1, .., scale = 1)`). Used by `llama` — every
    /// Llama 1/2/3/3.1/3.2 checkpoint — plus `mistral`, `deci`, `granite`,
    /// `cohere` and the other architectures in upstream's `NORM` arm.
    Norm,
}

/// Applies rotary position embedding (RoPE) in place to `x`, one token's
/// `[n_head, head_dim]` block, at absolute position `pos`, using NEOX
/// pairing. Only the leading `rope_dim` elements of each head rotate; any
/// remainder (`head_dim > rope_dim`, e.g. some partial-RoPE models) passes
/// through unchanged.
///
/// See [`RopeLayout`] — this entry point is NEOX-only for the callers whose
/// architecture is NEOX; a `llama`-architecture caller must go through
/// [`rope_apply_layout_inplace`] with [`RopeLayout::Norm`].
pub fn rope_apply_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
) {
    rope_apply_scaled_inplace(x, n_head, head_dim, rope_dim, pos, freq_base, None);
}

/// Like [`rope_apply_inplace`], but divides each pair's rotation frequency
/// by the matching entry of `freq_factors` (`[rope_dim/2]`) when given —
/// ggml's `theta/ff` in `ggml_rope_cache_init` — for models with a learned
/// "proportional RoPE" tensor (e.g. Gemma4's `rope_freqs`, only applied to
/// its full-attention layers).
pub fn rope_apply_scaled_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
) {
    rope_apply_mscale_inplace(
        x,
        n_head,
        head_dim,
        rope_dim,
        pos,
        freq_base,
        freq_factors,
        1.0,
    );
}

/// Like [`rope_apply_scaled_inplace`], but additionally scales every rotated
/// pair by `attn_factor` — ggml's own `mscale` in `rope_yarn` (`ggml-cpu/
/// ops.cpp`), which multiplies *both* `cos_theta` and `sin_theta` by it, so
/// the rotated pair comes out `attn_factor` times longer while its angle is
/// unchanged.
///
/// `phi3` (Phi-4-mini) is the architecture here that needs it: its GGUF
/// carries `phi3.rope.scaling.attn_factor` (1.1902381 for Phi-4-mini), which
/// upstream reads into `hparams.rope_attn_factor` and folds into the value
/// it passes as `mscale` (`llama-context.cpp`: `cparams.yarn_attn_factor *=
/// hparams.rope_attn_factor`). The `mscale *= 1 + 0.1*ln(1/freq_scale)`
/// correction next to it in `rope_yarn` is guarded by `ext_factor != 0`,
/// which is YaRN-only (`cparams.yarn_ext_factor` is 0 unless the file
/// declares `rope.scaling.type = yarn`, which `phi3` does not) — so for
/// every model this function currently serves, `attn_factor` reaches the
/// cos/sin unmodified.
///
/// Note this is *not* equivalent to scaling the attention logits: only the
/// leading `rope_dim` elements of each head rotate, so the un-rotated tail
/// (`head_dim > rope_dim`, exactly Phi-4-mini's case: 96 of 128) is
/// deliberately left alone.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply_mscale_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
    attn_factor: f32,
) {
    rope_apply_layout_inplace(
        x,
        n_head,
        head_dim,
        rope_dim,
        pos,
        freq_base,
        freq_factors,
        attn_factor,
        RopeLayout::Neox,
    );
}

/// The full RoPE: [`rope_apply_mscale_inplace`] plus an explicit
/// [`RopeLayout`], for the architectures whose pairing isn't NEOX.
///
/// Both layouts use the *same* per-pair angle — pair `p` of `rope_dim/2`
/// rotates by `pos * freq_base^(-2p/rope_dim) / freq_factors[p]` — and
/// differ only in which two elements of the head that angle is applied to,
/// exactly as ggml's own `rotate_pairs` does with its `n_offset`/`scale`
/// arguments.
#[allow(clippy::too_many_arguments)]
pub fn rope_apply_layout_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    freq_base: f32,
    freq_factors: Option<&[f32]>,
    attn_factor: f32,
    layout: RopeLayout,
) {
    rope_apply_params_inplace(
        x,
        n_head,
        head_dim,
        pos,
        freq_factors,
        &RopeParams {
            rope_dim,
            freq_base,
            attn_factor,
            layout,
            ..RopeParams::default()
        },
    );
}

/// Everything that shapes a RoPE rotation, so the growing set of knobs
/// travels as one value instead of nine positional arguments.
///
/// The defaults are the *unscaled* rope every non-YaRN model uses:
/// `freq_scale = 1`, `ext_factor = 0`, `attn_factor = 1`. With
/// `ext_factor == 0` the YaRN branch is skipped entirely and the result is
/// bit-identical to the plain rope, which is what keeps every existing
/// caller unchanged.
#[derive(Debug, Clone, Copy)]
pub struct RopeParams {
    pub rope_dim: usize,
    pub freq_base: f32,
    /// `1 / rope.scaling.factor` — how far positions are compressed. `1.0`
    /// for an unscaled model.
    pub freq_scale: f32,
    /// YaRN interpolation strength (upstream's `cparams.yarn_ext_factor`):
    /// `1.0` for a file declaring `rope.scaling.type = yarn`, `0.0` for
    /// everything else, which disables the ramp and the mscale correction.
    pub ext_factor: f32,
    /// Magnitude scale applied to cos/sin (ggml's `mscale`).
    pub attn_factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    /// `rope.scaling.original_context_length` — the context the model was
    /// trained at before YaRN stretched it.
    pub n_ctx_orig: usize,
    pub layout: RopeLayout,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_dim: 0,
            freq_base: 10000.0,
            freq_scale: 1.0,
            ext_factor: 0.0,
            attn_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            n_ctx_orig: 0,
            layout: RopeLayout::Neox,
        }
    }
}

impl RopeParams {
    /// The three per-call YaRN constants — the `[corr_lo, corr_hi]` ramp band
    /// and ggml's `mscale` — that depend on the hyperparameters alone and not
    /// on the position, the head or the pair.
    ///
    /// Split out of [`rope_apply_params_inplace`] so the GPU shaders can be
    /// handed the *same* values rather than re-deriving them: they must agree
    /// bit-for-bit with this function for the cross-check tests to mean
    /// anything, and a second transcription of `ggml_rope_yarn_corr_dims` is
    /// exactly the kind that agrees on the models under test and diverges on
    /// the next one.
    ///
    /// With `ext_factor == 0` (every non-YaRN model) this is
    /// `(0.0, 0.0, attn_factor)`, which disables the ramp and leaves the
    /// magnitude scale as whatever the file asked for.
    pub fn yarn_terms(&self) -> (f32, f32, f32) {
        if self.ext_factor == 0.0 {
            return (0.0, 0.0, self.attn_factor);
        }
        let (lo, hi) = yarn_corr_dims(
            self.rope_dim,
            self.n_ctx_orig,
            self.freq_base,
            self.beta_fast,
            self.beta_slow,
        );
        (
            lo,
            hi,
            self.attn_factor * (1.0 + 0.1 * (1.0 / self.freq_scale).ln()),
        )
    }
}

/// ggml's `ggml_rope_yarn_corr_dim` — the pair index at which a rotation of
/// `n_rot` full turns fits inside the original context.
fn yarn_corr_dim(n_dims: usize, n_ctx_orig: usize, n_rot: f32, base: f32) -> f32 {
    n_dims as f32 * (n_ctx_orig as f32 / (n_rot * 2.0 * std::f32::consts::PI)).ln()
        / (2.0 * base.ln())
}

/// ggml's `ggml_rope_yarn_corr_dims`: the `[low, high]` pair-index band over
/// which YaRN ramps from pure interpolation to pure extrapolation.
fn yarn_corr_dims(
    n_dims: usize,
    n_ctx_orig: usize,
    base: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> (f32, f32) {
    let start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, base).floor();
    let end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, base).ceil();
    (start.max(0.0), end.min(n_dims as f32 - 1.0))
}

/// The general RoPE: NEOX or NORM pairing, optional per-pair frequency
/// divisors, and optional YaRN interpolation — a direct transcription of
/// ggml's `ggml_rope_cache_init` + `rope_yarn` (`ggml-cpu/ops.cpp`).
pub fn rope_apply_params_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    pos: usize,
    freq_factors: Option<&[f32]>,
    params: &RopeParams,
) {
    debug_assert_eq!(x.len(), n_head * head_dim);
    let rope_dim = params.rope_dim;
    let half = rope_dim / 2;
    // ggml folds the mscale correction in once per call, not per pair, and
    // only when the YaRN ramp is active — see [`RopeParams::yarn_terms`],
    // which the GPU shaders are handed the results of.
    let (corr_lo, corr_hi, mscale) = params.yarn_terms();

    // The rotation for pair `i` depends on `i` and `pos` — **not** on the head.
    // Computed inside the head loop it is a `powf` and a `sin_cos` per
    // (head, pair) when only `half` of each are distinct: 24x redundant on
    // Llama-3.2-3B's Q, 8x on its K, and identical again for every layer at the
    // same position. It showed up as `__sincosf_fma` in decode profiles.
    //
    // Built once here and read by the head loop below, which keeps that loop's
    // sequential access to `x` — computing per-pair and applying across heads
    // would remove the same redundancy but stride through `x` instead.
    let mut rot = Vec::with_capacity(half);
    for i in 0..half {
        let mut freq = params.freq_base.powf(-2.0 * i as f32 / rope_dim as f32);
        if let Some(ff) = freq_factors {
            freq /= ff[i];
        }
        let theta_extrap = pos as f32 * freq;
        let theta = if params.ext_factor != 0.0 {
            // `rope_yarn_ramp`: 1 at the low end of the band (pure
            // interpolation) falling to 0 above it.
            let y = (i as f32 - corr_lo) / (corr_hi - corr_lo).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * params.ext_factor;
            let theta_interp = params.freq_scale * theta_extrap;
            theta_interp * (1.0 - mix) + theta_extrap * mix
        } else {
            params.freq_scale * theta_extrap
        };
        let (sin, cos) = theta.sin_cos();
        rot.push((sin * mscale, cos * mscale));
    }

    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for (i, &(sin, cos)) in rot.iter().enumerate() {
            // NEOX rotates `i` against `i + rope_dim/2`; NORM rotates the
            // consecutive pair `2i`/`2i+1`.
            let (lo, hi) = match params.layout {
                RopeLayout::Neox => (i, i + half),
                RopeLayout::Norm => (2 * i, 2 * i + 1),
            };
            let a = head[lo];
            let b = head[hi];
            head[lo] = a * cos - b * sin;
            head[hi] = a * sin + b * cos;
        }
    }
}

/// Inverse of [`rope_apply_params_inplace`]: applies the same RoPE with the
/// sine term negated, which is the transpose of the 2x2 rotation block and
/// therefore its exact inverse.
pub fn rope_apply_params_inverse_inplace(
    x: &mut [f32],
    n_head: usize,
    head_dim: usize,
    pos: usize,
    freq_factors: Option<&[f32]>,
    params: &RopeParams,
) {
    debug_assert_eq!(x.len(), n_head * head_dim);
    let rope_dim = params.rope_dim;
    let half = rope_dim / 2;
    let (corr_lo, corr_hi, mscale) = params.yarn_terms();

    let mut rot = Vec::with_capacity(half);
    for i in 0..half {
        let mut freq = params.freq_base.powf(-2.0 * i as f32 / rope_dim as f32);
        if let Some(ff) = freq_factors {
            freq /= ff[i];
        }
        let theta_extrap = pos as f32 * freq;
        let theta = if params.ext_factor != 0.0 {
            let y = (i as f32 - corr_lo) / (corr_hi - corr_lo).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * params.ext_factor;
            let theta_interp = params.freq_scale * theta_extrap;
            theta_interp * (1.0 - mix) + theta_extrap * mix
        } else {
            params.freq_scale * theta_extrap
        };
        let (sin, cos) = theta.sin_cos();
        rot.push((-sin * mscale, cos * mscale));
    }

    for h in 0..n_head {
        let head = &mut x[h * head_dim..(h + 1) * head_dim];
        for (i, &(sin, cos)) in rot.iter().enumerate() {
            let (lo, hi) = match params.layout {
                RopeLayout::Neox => (i, i + half),
                RopeLayout::Norm => (2 * i, 2 * i + 1),
            };
            let a = head[lo];
            let b = head[hi];
            head[lo] = a * cos - b * sin;
            head[hi] = a * sin + b * cos;
        }
    }
}

/// Adds `bias` (`[dim]`) to every row of `x` (`[n_rows, dim]`) — a
/// projection bias, e.g. Qwen2/Qwen3's `attn_q.bias`/`attn_k.bias`/
/// `attn_v.bias` (plain Llama/Mistral GGUFs have no such tensors at all).
pub fn add_bias_per_row(x: &mut [f32], bias: &[f32], n_rows: usize) {
    let dim = bias.len();
    debug_assert_eq!(x.len(), n_rows * dim);
    for row in x.chunks_mut(dim) {
        add_inplace(row, bias);
    }
}

/// Elementwise `a[i] += b[i]`.
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    if a.len() >= PAR_ELEMS_THRESHOLD {
        a.par_iter_mut()
            .zip(b.par_iter())
            .for_each(|(x, y)| *x += y);
    } else {
        for (x, y) in a.iter_mut().zip(b.iter()) {
            *x += y;
        }
    }
}

/// Elementwise `a[i] *= b[i]`.
pub fn mul_inplace(a: &mut [f32], b: &[f32]) {
    debug_assert_eq!(a.len(), b.len());
    if a.len() >= PAR_ELEMS_THRESHOLD {
        a.par_iter_mut()
            .zip(b.par_iter())
            .for_each(|(x, y)| *x *= y);
    } else {
        for (x, y) in a.iter_mut().zip(b.iter()) {
            *x *= y;
        }
    }
}

/// `x -> cap * tanh(x / cap)`, in place — Gemma's final logit softcap.
///
/// Applied to the **whole logits vector every token**, and Gemma 4's vocab
/// is 262144, so this is a quarter of a million transcendentals per
/// generated token. Profiling a web-console generation put 13% of decode CPU
/// in `tanhf32` and `expm1f32`, all of it here.
///
/// `tanh(t)` is written `1 - 2/(e^{2t} + 1)` so the vector path needs one
/// exponential rather than a library call per element.
pub fn softcap_inplace(x: &mut [f32], cap: f32) {
    if x.len() >= PAR_ELEMS_THRESHOLD {
        x.par_chunks_mut(PAR_ELEMS_THRESHOLD)
            .for_each(|chunk| softcap_slice(chunk, cap));
    } else {
        softcap_slice(x, cap);
    }
}

fn softcap_slice(x: &mut [f32], cap: f32) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64, and the helper reads and writes
    // only within `x`.
    unsafe {
        softcap_neon(x, cap)
    };
    // Runtime-detected, like `dot`: what the build was compiled for says
    // nothing about the machine it is running on.
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by the checks above; the helper reads and
            // writes only within `x`.
            unsafe { softcap_avx2(x, cap) };
            return;
        }
        for v in x.iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for v in x.iter_mut() {
        *v = (*v / cap).tanh() * cap;
    }
}

/// [`softcap_slice`] on NEON.
#[cfg(target_arch = "aarch64")]
unsafe fn softcap_neon(x: &mut [f32], cap: f32) {
    use std::arch::aarch64::*;
    unsafe {
        let inv = 1.0 / cap;
        let n = x.len();
        let mut i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(x.as_ptr().add(i));
            let t = vmulq_n_f32(v, inv);
            let e = exp_neon(vaddq_f32(t, t));
            let tanh = vsubq_f32(
                vdupq_n_f32(1.0),
                vdivq_f32(vdupq_n_f32(2.0), vaddq_f32(e, vdupq_n_f32(1.0))),
            );
            vst1q_f32(x.as_mut_ptr().add(i), vmulq_n_f32(tanh, cap));
            i += 4;
        }
        for v in x[i..].iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }
}

/// Elementwise in-place GELU (tanh approximation) — the FFN gate activation.
/// Parallelised above `PAR_ELEMS_THRESHOLD` (prefill applies it to the whole
/// `n_tokens × ffn_len` gate buffer, the single largest CPU-elementwise cost
/// there — each element an independent transcendental).
pub fn gelu_inplace(x: &mut [f32]) {
    if x.len() >= PAR_ELEMS_THRESHOLD {
        x.par_chunks_mut(PAR_ELEMS_THRESHOLD).for_each(gelu_slice);
    } else {
        gelu_slice(x);
    }
}

/// [`gelu_inplace`] over one contiguous run, vectorised where the hardware
/// has it.
///
/// Worth vectorising because it is not a small cost: profiling a web-console
/// generation put **12.6% of decode CPU** in `tanhf32` and `expm1f32`
/// beneath this function — more than any single piece of the model's own
/// arithmetic outside the matmuls. Every element is an independent
/// transcendental, so it is exactly the shape a vector unit wants.
fn gelu_slice(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64, and the helper reads and writes
    // only within `x`.
    unsafe {
        gelu_neon(x)
    };
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: guarded by the checks above; the helper reads and
            // writes only within `x`.
            unsafe { gelu_avx2(x) };
            return;
        }
        for v in x.iter_mut() {
            *v = gelu(*v);
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    for v in x.iter_mut() {
        *v = gelu(*v);
    }
}

/// `e^x` for four lanes: range reduction to `x = n*ln2 + r`, a degree-5
/// polynomial for `e^r`, and `2^n` folded in through the exponent field.
///
/// Clamped so an input far outside the range this ever sees cannot overflow
/// the exponent arithmetic into a `NaN`. `tanh` saturates long before the
/// clamp bites, so the bound costs nothing real.
///
/// # Safety
///
/// The CPU must support NEON, which every `aarch64` CPU does.
#[cfg(target_arch = "aarch64")]
#[inline]
pub unsafe fn exp_neon(x: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    unsafe {
        let x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-88.0)), vdupq_n_f32(88.0));
        let n = vrndnq_f32(vmulq_n_f32(x, std::f32::consts::LOG2_E));
        let r = vfmaq_n_f32(x, n, -0.693_359_4);
        let r = vfmaq_n_f32(r, n, 2.121_944_4e-4);
        let mut p = vfmaq_n_f32(vdupq_n_f32(1.0 / 24.0), r, 1.0 / 120.0);
        p = vfmaq_f32(vdupq_n_f32(1.0 / 6.0), r, p);
        p = vfmaq_f32(vdupq_n_f32(0.5), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
        p = vfmaq_f32(vdupq_n_f32(1.0), r, p);
        let scale = vreinterpretq_f32_s32(vshlq_n_s32(
            vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)),
            23,
        ));
        vmulq_f32(p, scale)
    }
}

/// `e^x` for eight lanes on AVX2 — [`exp_neon`]'s twin, same range reduction
/// (`x = n*ln2 + r`), same degree-5 polynomial, same clamp.
///
/// Two implementations of one approximation, because the alternative is a
/// library call per element and this is applied a quarter of a million times
/// per generated token. They are written to the same recipe deliberately: a
/// second approximation would be a second set of numerics for a model to be
/// subtly different under, and the tests hold both to the same scalar form.
///
/// # Safety
/// The CPU has AVX2 and FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn exp_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    {
        let x = _mm256_min_ps(
            _mm256_max_ps(x, _mm256_set1_ps(-88.0)),
            _mm256_set1_ps(88.0),
        );
        // Round-to-nearest, matching `vrndnq_f32`.
        let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
        let r = _mm256_fmadd_ps(n, _mm256_set1_ps(-0.693_359_4), x);
        let r = _mm256_fmadd_ps(n, _mm256_set1_ps(2.121_944_4e-4), r);
        let mut p = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0 / 120.0), _mm256_set1_ps(1.0 / 24.0));
        p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0 / 6.0));
        p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5));
        p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
        p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.0));
        // `2^n`, built straight into the exponent field.
        let scale = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
            _mm256_cvtps_epi32(n),
            _mm256_set1_epi32(127),
        )));
        _mm256_mul_ps(p, scale)
    }
}

/// `tanh(t)` for eight lanes, written `1 - 2/(e^{2t} + 1)` — the same
/// rearrangement both NEON paths use, so one exponential replaces a library
/// call.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn tanh_avx2(t: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    unsafe {
        let e = exp_avx2(_mm256_add_ps(t, t));
        _mm256_sub_ps(
            _mm256_set1_ps(1.0),
            _mm256_div_ps(_mm256_set1_ps(2.0), _mm256_add_ps(e, _mm256_set1_ps(1.0))),
        )
    }
}

/// [`softcap_slice`] on AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn softcap_avx2(x: &mut [f32], cap: f32) {
    use std::arch::x86_64::*;
    unsafe {
        let inv = _mm256_set1_ps(1.0 / cap);
        let capv = _mm256_set1_ps(cap);
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            let tanh = tanh_avx2(_mm256_mul_ps(v, inv));
            _mm256_storeu_ps(x.as_mut_ptr().add(i), _mm256_mul_ps(tanh, capv));
            i += 8;
        }
        for v in x[i..].iter_mut() {
            *v = (*v / cap).tanh() * cap;
        }
    }
}

/// [`gelu_slice`] on AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gelu_avx2(x: &mut [f32]) {
    use std::arch::x86_64::*;
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            // `t = sqrt(2/pi) * v * (1 + A v^2)`
            let vv = _mm256_mul_ps(v, v);
            let inner = _mm256_fmadd_ps(vv, _mm256_set1_ps(GELU_COEF_A), _mm256_set1_ps(1.0));
            let t = _mm256_mul_ps(_mm256_mul_ps(v, _mm256_set1_ps(SQRT_2_OVER_PI)), inner);
            let tanh = tanh_avx2(t);
            let out = _mm256_mul_ps(
                _mm256_mul_ps(v, _mm256_set1_ps(0.5)),
                _mm256_add_ps(_mm256_set1_ps(1.0), tanh),
            );
            _mm256_storeu_ps(x.as_mut_ptr().add(i), out);
            i += 8;
        }
        for v in x[i..].iter_mut() {
            *v = gelu(*v);
        }
    }
}

/// [`gelu_slice`] on NEON.
///
/// The same tanh approximation [`gelu`] spells, with `tanh(t)` written as
/// `1 - 2/(e^{2t} + 1)` so it needs one exponential rather than a library
/// call per element.
#[cfg(target_arch = "aarch64")]
unsafe fn gelu_neon(x: &mut [f32]) {
    use std::arch::aarch64::*;
    unsafe {
        let n = x.len();
        let mut i = 0;
        while i + 4 <= n {
            let v = vld1q_f32(x.as_ptr().add(i));
            // `t = sqrt(2/pi) * v * (1 + A v^2)`
            let vv = vmulq_f32(v, v);
            let inner = vfmaq_n_f32(vdupq_n_f32(1.0), vv, GELU_COEF_A);
            let t = vmulq_f32(vmulq_n_f32(v, SQRT_2_OVER_PI), inner);
            let e = exp_neon(vaddq_f32(t, t));
            let tanh = vsubq_f32(
                vdupq_n_f32(1.0),
                vdivq_f32(vdupq_n_f32(2.0), vaddq_f32(e, vdupq_n_f32(1.0))),
            );
            let out = vmulq_f32(vmulq_n_f32(v, 0.5), vaddq_f32(vdupq_n_f32(1.0), tanh));
            vst1q_f32(x.as_mut_ptr().add(i), out);
            i += 4;
        }
        for v in x[i..].iter_mut() {
            *v = gelu(*v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn have_f16c() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    })
}

/// `w · x`, `w` as `f16` bits.
#[inline]
pub fn dot_f16(w: &[u16], x: &[f32]) -> f32 {
    assert_eq!(w.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    if have_f16c() {
        // SAFETY: AVX2, FMA and F16C checked; equal lengths.
        return unsafe { dot_f16_avx2(w, x) };
    }
    w.iter()
        .zip(x)
        .map(|(&b, &v)| half::f16::from_bits(b).to_f32() * v)
        .sum()
}

/// `dst += a · v`, `v` as `f16` bits.
#[inline]
pub fn axpy_f16(dst: &mut [f32], v: &[u16], a: f32) {
    assert_eq!(dst.len(), v.len());
    #[cfg(target_arch = "x86_64")]
    if have_f16c() {
        // SAFETY: as in `dot_f16`.
        return unsafe { axpy_f16_avx2(dst, v, a) };
    }
    for (d, &b) in dst.iter_mut().zip(v) {
        *d += a * half::f16::from_bits(b).to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f16_avx2(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    let body = n - n % 16;
    // SAFETY: every load is inside `w` and `x`, which are `n` long.
    unsafe {
        let (wp, xp) = (w.as_ptr(), x.as_ptr());
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut i = 0;
        while i < body {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i) as *const __m128i));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8) as *const __m128i));
            a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), a0);
            a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), a1);
            i += 16;
        }
        let a = _mm256_add_ps(a0, a1);
        let s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let mut sum = _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
        for j in body..n {
            sum += half::f16::from_bits(*wp.add(j)).to_f32() * *xp.add(j);
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f16_avx2(dst: &mut [f32], v: &[u16], a: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let body = n - n % 8;
    // SAFETY: every access is inside `dst` and `v`, which are `n` long.
    unsafe {
        let (dp, vp) = (dst.as_mut_ptr(), v.as_ptr());
        let av = _mm256_set1_ps(a);
        let mut i = 0;
        while i < body {
            let vv = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(i) as *const __m128i));
            _mm256_storeu_ps(
                dp.add(i),
                _mm256_fmadd_ps(vv, av, _mm256_loadu_ps(dp.add(i))),
            );
            i += 8;
        }
        for j in body..n {
            *dp.add(j) += a * half::f16::from_bits(*vp.add(j)).to_f32();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The F16C kernels against the portable widening, lengths either side
    /// of a vector.
    #[test]
    fn f16_kernels_match_the_widened_floats() {
        for n in [5usize, 16, 64, 128, 133] {
            let w: Vec<u16> = (0..n)
                .map(|i| half::f16::from_f32(((i * 29 % 31) as f32 - 15.0) * 0.07).to_bits())
                .collect();
            let x: Vec<f32> = (0..n)
                .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.11)
                .collect();
            let wide: Vec<f32> = w
                .iter()
                .map(|&b| half::f16::from_bits(b).to_f32())
                .collect();
            let want = dot(&wide, &x);
            let got = dot_f16(&w, &x);
            assert!(
                (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                "n {n}: {got} vs {want}"
            );
            let mut a = x.clone();
            axpy_f16(&mut a, &w, 0.37);
            for (i, (&g, &xi)) in a.iter().zip(&x).enumerate() {
                let want = xi + 0.37 * wide[i];
                assert!(
                    (g - want).abs() <= 1e-6 * (1.0 + want.abs()),
                    "n {n} axpy {i}"
                );
            }
        }
    }

    /// The vector softcap against the scalar form it replaces.
    ///
    /// A length that is not a multiple of four so the tail is covered, and a
    /// range that reaches both saturated ends of `tanh` — real logits go well
    /// past the cap in both directions, which is the whole point of capping
    /// them.
    #[test]
    fn softcap_matches_the_scalar_form() {
        let cap = 30.0f32;
        let values: Vec<f32> = (0..1023).map(|i| (i as f32 - 511.0) / 3.0).collect();
        let want: Vec<f32> = values.iter().map(|v| (*v / cap).tanh() * cap).collect();
        let mut got = values.clone();
        softcap_inplace(&mut got, cap);
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(
                (w - g).abs() <= 1e-5 * w.abs().max(1.0),
                "element {i} (x = {}): scalar {w}, vector {g}",
                values[i]
            );
        }
    }

    /// The same over a real vocab's worth, which takes the parallel path.
    #[test]
    fn softcap_matches_the_scalar_form_at_vocab_scale() {
        let cap = 30.0f32;
        let n = 262_144usize + 3;
        let values: Vec<f32> = (0..n)
            .map(|i| ((i % 8192) as f32 - 4096.0) / 64.0)
            .collect();
        let want: Vec<f32> = values.iter().map(|v| (*v / cap).tanh() * cap).collect();
        let mut got = values.clone();
        softcap_inplace(&mut got, cap);
        for (w, g) in want.iter().zip(&got) {
            assert!(
                (w - g).abs() <= 1e-5 * w.abs().max(1.0),
                "scalar {w}, vector {g}"
            );
        }
    }

    /// The vector GELU against the scalar one it replaces.
    ///
    /// A length that is not a multiple of four, so the tail is covered, and a
    /// range wide enough to reach both saturated ends of `tanh` as well as
    /// the part in between where the curve actually varies.
    #[test]
    fn gelu_inplace_matches_the_scalar_form() {
        let values: Vec<f32> = (0..1023).map(|i| (i as f32 - 511.0) / 29.0).collect();
        let want: Vec<f32> = values.iter().map(|v| gelu(*v)).collect();
        let mut got = values.clone();
        gelu_inplace(&mut got);
        for (i, (w, g)) in want.iter().zip(&got).enumerate() {
            assert!(
                (w - g).abs() <= 1e-5 * w.abs().max(1.0),
                "element {i} (x = {}): scalar {w}, vector {g}",
                values[i]
            );
        }
    }

    /// The same, over a buffer long enough to take the parallel path, so the
    /// chunking that feeds `gelu_slice` is covered too.
    #[test]
    fn gelu_inplace_matches_the_scalar_form_when_parallel() {
        let n = PAR_ELEMS_THRESHOLD * 2 + 7;
        let values: Vec<f32> = (0..n)
            .map(|i| ((i % 4096) as f32 - 2048.0) / 512.0)
            .collect();
        let want: Vec<f32> = values.iter().map(|v| gelu(*v)).collect();
        let mut got = values.clone();
        gelu_inplace(&mut got);
        for (w, g) in want.iter().zip(&got) {
            assert!(
                (w - g).abs() <= 1e-5 * w.abs().max(1.0),
                "scalar {w}, vector {g}"
            );
        }
    }

    #[test]
    fn dot_matches_scalar_reference_for_odd_and_even_lengths() {
        for len in [1, 7, 8, 9, 16, 33] {
            let a: Vec<f32> = (0..len).map(|i| i as f32 * 0.5).collect();
            let b: Vec<f32> = (0..len).map(|i| (len - i) as f32 * 0.25).collect();
            let expected = dot_scalar(&a, &b);
            assert!((dot(&a, &b) - expected).abs() < 1e-3, "len={len}");
        }
    }

    /// [`dot_multi`] and [`axpy_multi`] must equal the calls they batch **to the
    /// bit**, at every width `engine::attention`'s dispatch can select — the
    /// property that keeps that module's own bit-identity test meaningful.
    ///
    /// Not tolerances. Both kernels exist to preserve lane assignment and
    /// summation order while restructuring the loads around them; a tolerance
    /// would admit exactly the drift these catch, and the failure would surface
    /// later as an attention test nobody could explain.
    #[test]
    fn batched_kernels_are_bit_identical_at_every_dispatchable_width() {
        check_dot_multi::<1>();
        check_dot_multi::<2>();
        check_dot_multi::<3>();
        check_dot_multi::<4>();
        check_dot_multi::<8>();
        check_axpy_multi::<1>();
        check_axpy_multi::<2>();
        check_axpy_multi::<3>();
        check_axpy_multi::<4>();
        check_axpy_multi::<8>();
    }

    /// Lengths straddle the 8-element step so the shared scalar tail runs; the
    /// right-hand operands differ from each other so a kernel that paired an
    /// accumulator with the wrong output would fail.
    fn check_dot_multi<const N: usize>() {
        for len in [1, 7, 8, 9, 64, 65, 71, 80, 128, 129, 256] {
            // Non-dyadic on purpose. The original `* 0.0625` and
            // `* 0.03125` made every product and every partial sum exactly
            // representable, and an exact sum is the same however it is
            // associated — so the test passed for any arrangement of
            // accumulators, including a single running total, and for a
            // kernel that had dropped the FMA. These scales do not.
            let a: Vec<f32> = (0..len)
                .map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.1)
                .collect();
            let b: Vec<Vec<f32>> = (0..N)
                .map(|j| {
                    (0..len)
                        .map(|i| ((i * (7 + j) % 31) as f32 - 15.0) * 0.07)
                        .collect()
                })
                .collect();
            let refs: [&[f32]; N] = std::array::from_fn(|j| b[j].as_slice());
            let got = dot_multi(&a, refs);
            for j in 0..N {
                let want = dot(&a, &b[j]);
                assert_eq!(
                    got[j].to_bits(),
                    want.to_bits(),
                    "N={N} len={len} output {j}: dot_multi {} against dot {want}",
                    got[j]
                );
            }
        }
    }

    /// Scales are distinct and none is 1.0 or 0.0: equal scales would pass even
    /// if a scale were paired with the wrong row, and a 1.0 would hide a missing
    /// multiply. `out` starts non-zero, so dropping the initial load — precisely
    /// what this kernel restructures — would show.
    fn check_axpy_multi<const N: usize>() {
        for len in [1, 3, 4, 5, 63, 64, 65, 128] {
            // Non-dyadic on purpose. With the old `0.375 - 0.8125 * j`
            // scales against `* 0.125` rows and `* 0.5` starts, every
            // product and every partial sum was exactly representable, so
            // the accumulation could be reassociated — or fused into an FMA
            // — without moving a single bit. The test passed for
            // implementations it was written to reject. Same defect, same
            // fix, as `check_dot_multi`.
            let scale: [f32; N] = std::array::from_fn(|j| 0.3 - 0.7 * j as f32);
            let rows: Vec<Vec<f32>> = (0..N)
                .map(|j| {
                    (0..len)
                        .map(|i| ((i * (5 + j) % 23) as f32 - 11.0) * 0.1)
                        .collect()
                })
                .collect();
            let start: Vec<f32> = (0..len).map(|i| ((i % 9) as f32 - 4.0) * 0.7).collect();

            let mut got = start.clone();
            let refs: [&[f32]; N] = std::array::from_fn(|j| rows[j].as_slice());
            axpy_multi(&mut got, refs, scale);

            let mut want = start.clone();
            for j in 0..N {
                axpy_inplace(&mut want, &rows[j], scale[j]);
            }
            assert_eq!(
                got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                "N={N} len={len}: axpy_multi is not bit-identical to repeated axpy_inplace"
            );
        }
    }

    /// Whichever vector kernel this target uses must agree with `dot_scalar`
    /// at the widths attention actually runs — `head_dim` is 64/80/128/256 in
    /// the model set, and the window loop calls this once per position.
    ///
    /// Lengths deliberately straddle the 8-element step in both directions so
    /// the scalar tail is exercised: a kernel that dropped the tail entirely
    /// would still pass a multiples-of-8-only test.
    #[test]
    fn dot_agrees_with_the_scalar_reference_at_attention_widths() {
        for len in [64, 65, 71, 80, 127, 128, 129, 256, 260] {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i * 31 % 41) as f32 - 20.0) * 0.03125)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.0625)
                .collect();
            let want = dot_scalar(&a, &b);
            let got = dot(&a, &b);
            // Only summation order and FMA-vs-separate-rounding differ, so the
            // bound is tight relative to the summed term magnitude.
            let scale: f32 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
            assert!(
                (got - want).abs() <= 1e-5 * scale.max(1e-6),
                "len={len}: got {got}, want {want}"
            );
        }
    }

    /// `dot_scalar` accumulates in [`DOT_LANES`] lanes plus a scalar tail, so
    /// it needs a reference of its own — the test above compares `dot`
    /// against it, which on a target without AVX2 is comparing it to itself.
    ///
    /// Lengths straddle the lane count in both directions: shorter than one
    /// block (all tail), exactly one block (no tail), and a block plus a
    /// partial one. An off-by-one in the tail bound would drop or double the
    /// last few products, which nothing else here would catch.
    #[test]
    fn dot_scalar_matches_a_sequential_sum() {
        for len in [0, 1, 3, 7, 8, 9, 15, 16, 17, 64, 129, 256] {
            let a: Vec<f32> = (0..len)
                .map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.125)
                .collect();
            let b: Vec<f32> = (0..len)
                .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.25)
                .collect();
            let mut want = 0f32;
            for i in 0..len {
                want += a[i] * b[i];
            }
            let got = dot_scalar(&a, &b);
            // These inputs are exact binary fractions and the magnitudes are
            // small, so lane order costs nothing: this can be exact.
            assert_eq!(got, want, "len={len}");
        }
    }

    #[test]
    fn rmsnorm_normalizes_each_row_independently() {
        // A real model's rms_eps is always nonzero (read from the GGUF
        // file, defaulting to 1e-5) — this is that realistic case, not
        // eps=0, which is a degenerate 0/0 input no real config produces.
        let eps = 1e-5f32;
        let mut x = [3.0, 4.0, 0.0, 0.0];
        let weight = [1.0, 1.0];
        rmsnorm_inplace(&mut x, &weight, 2, 2, eps);
        // Row 0: rms = sqrt((9+16)/2 + eps); 3/rms, 4/rms
        let rms = (12.5f32 + eps).sqrt();
        assert!((x[0] - 3.0 / rms).abs() < 1e-4);
        assert!((x[1] - 4.0 / rms).abs() < 1e-4);
        // Row 1 is all zero: normalized stays exactly zero.
        assert_eq!(x[2], 0.0);
        assert_eq!(x[3], 0.0);
    }

    #[test]
    fn rmsnorm_into_is_bit_identical_to_rmsnorm_inplace() {
        // Both sides of `PAR_ROWS_THRESHOLD`, because the two functions pick
        // their serial-versus-rayon split independently and a mismatch there
        // would only show at one width. 31/32 are the exact boundary.
        for n_tokens in [1usize, 2, PAR_ROWS_THRESHOLD - 1, PAR_ROWS_THRESHOLD, 77] {
            let dim = 19; // not a multiple of any vector width
            let mut lcg = 0x9E37_79B9u32;
            let mut next = || {
                lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (lcg >> 8) as f32 / 8_388_608.0 - 0.5
            };
            let src: Vec<f32> = (0..n_tokens * dim).map(|_| next()).collect();
            let weight: Vec<f32> = (0..dim).map(|_| next()).collect();
            let eps = 1e-5f32;

            let mut want = src.clone();
            rmsnorm_inplace(&mut want, &weight, n_tokens, dim, eps);

            // Deliberately pre-filled with garbage and the wrong length: the
            // scratch buffer is reused across layers, so `rmsnorm_into` must
            // resize it and overwrite every element rather than assume
            // either.
            let mut got = vec![f32::NAN; 3];
            rmsnorm_into(&mut got, &src, &weight, n_tokens, dim, eps);

            let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&got), bits(&want), "n_tokens={n_tokens}");
            // The input must be left untouched — that is the whole reason
            // the call sites used to clone.
            assert_eq!(src.len(), n_tokens * dim);
        }
    }

    #[test]
    fn rmsnorm_into_shrinks_an_oversized_scratch_buffer() {
        // The reused buffer can arrive longer than this call needs — a
        // narrower batch after a wide one. Leaving the tail behind would
        // hand the caller a slice with stale rows appended.
        let weight = [1.0f32, 1.0];
        let mut dst = vec![7.0f32; 100];
        rmsnorm_into(&mut dst, &[3.0, 4.0], &weight, 1, 2, 1e-5);
        assert_eq!(dst.len(), 2);
    }

    /// The intended sequence, written out longhand — **not** by calling
    /// `softmax_inplace`, which would make this a comparison of a function
    /// with itself and prove nothing (see `SIMD.md`'s P5).
    fn softmax_reference(x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        let mut max = f32::NEG_INFINITY;
        for &v in x {
            max = max.max(v);
        }
        let mut sum = 0.0f32;
        for v in out.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        if sum > 0.0 {
            for v in out.iter_mut() {
                *v /= sum;
            }
        }
        out
    }

    /// Rows chosen so the accumulation order is *visible*: magnitudes spread
    /// far enough apart that summing them in a different order lands on a
    /// different `f32`, plus the degenerate rows the guard exists for.
    fn softmax_rows() -> Vec<Vec<f32>> {
        let mut lcg = 0x1357_9BDFu32;
        let mut next = || {
            lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (lcg >> 8) as f32 / 8_388_608.0 - 0.5
        };
        let mut rows = vec![
            vec![],
            vec![0.3],
            vec![1.7, 1.7, 1.7, 1.7],
            // Entirely masked: every exponential underflows, the sum is zero
            // and the guard has to stop the division.
            vec![f32::NEG_INFINITY; 5],
            // The maximum last, so subtracting it is not a no-op on the head.
            vec![-9.0, -3.5, 0.25, 11.0],
            // **The row that makes the accumulation order decisive.** One
            // element at the maximum, so its exponential is exactly `1.0`,
            // and three hundred at `exp(-18.4) ~ 1e-8` — an order of
            // magnitude below the half-ulp of `1.0`. Summed left to right
            // every one of them is swallowed and the total stays `1.0`;
            // summed in any other order they accumulate into ~3e-6 first
            // and survive the addition. Without this row a reassociated
            // softmax passes, which is exactly how `check_dot_multi` went
            // unnoticed (see `SIMD.md`'s P5).
            std::iter::once(0.0f32)
                .chain(std::iter::repeat_n(-18.4f32, 300))
                .collect(),
        ];
        // Long, non-dyadic and wide-ranged: 257 is past any vector width and
        // not a multiple of one, and the exponentials span many orders of
        // magnitude, which is what makes the summation order observable.
        for len in [8usize, 9, 17, 64, 257] {
            rows.push((0..len).map(|i| next() * 20.0 - (i % 7) as f32).collect());
        }
        rows
    }

    /// The invariant both accumulating call sites rest on: whatever was in
    /// the buffer, it comes back the requested length and entirely zero.
    /// Growing, shrinking and staying the same size are separate cases —
    /// a grow-only `resize` passes the first and fails the other two.
    #[test]
    fn zeroed_to_leaves_no_trace_of_the_previous_call() {
        let mut buf = Vec::new();
        for len in [0usize, 7, 64, 3, 64, 64, 1] {
            // Fill with a value no correct accumulation could leave behind,
            // so a retained element is unmistakable.
            for v in buf.iter_mut() {
                *v = f32::NAN;
            }
            let got = zeroed_to(&mut buf, len);
            assert_eq!(got.len(), len, "len {len}: wrong length");
            assert!(
                got.iter().all(|v| *v == 0.0),
                "len {len}: a previous call's values survived"
            );
        }
    }

    /// The vector max and the fused shifted exponential agree with their
    /// scalar forms, tails included.
    #[test]
    fn max_and_exp_shifted_sum_match_the_scalar_forms() {
        let x: Vec<f32> = (0..1037)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.13)
            .collect();
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert_eq!(max_f32(&x), max);
        assert_eq!(
            max_f32(&x[..3]),
            x[..3].iter().copied().fold(f32::NEG_INFINITY, f32::max)
        );
        assert_eq!(max_f32(&[]), f32::NEG_INFINITY);
        let mut y = x.clone();
        let sum = exp_shifted_sum(&mut y, max);
        let mut want = 0f64;
        for (a, &b) in y.iter().zip(&x) {
            let e = ((b - max) as f64).exp();
            want += e;
            assert!(
                (*a as f64 - e).abs() <= 1e-5 * e.max(1e-30) + 1e-12,
                "{a} vs {e}"
            );
        }
        assert!((sum as f64 - want).abs() < 1e-4 * want);
    }

    /// The vector exponential agrees with `libm` to `1e-5` relative over the
    /// range a softmax or a GELU sees, including a short tail past the last
    /// whole vector.
    #[test]
    fn exp_inplace_matches_libm_to_rounding() {
        let mut x: Vec<f32> = (0..1003).map(|i| (i as f32) * 0.05 - 30.0).collect();
        let want: Vec<f32> = x.iter().map(|v| v.exp()).collect();
        exp_inplace(&mut x);
        for (i, (g, e)) in x.iter().zip(&want).enumerate() {
            assert!(
                (g - e).abs() <= 1e-5 * e.abs().max(1e-30),
                "at {i}: {g} vs {e}"
            );
        }
    }

    #[test]
    fn softmax_is_bit_exact_with_its_written_out_reference() {
        for row in softmax_rows() {
            let want = softmax_reference(&row);
            let mut got = row.clone();
            softmax_inplace(&mut got);
            assert_eq!(
                got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                "len {}: softmax is not bit-exact with its reference",
                row.len()
            );
        }
    }

    #[test]
    fn softmax_sums_to_one_and_preserves_order() {
        let mut x = [1.0, 2.0, 3.0];
        softmax_inplace(&mut x);
        let sum: f32 = x.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(x[0] < x[1] && x[1] < x[2]);
    }

    #[test]
    fn silu_matches_reference_values() {
        assert!((silu(0.0) - 0.0).abs() < 1e-6);
        // silu(1) = 1 * sigmoid(1) ≈ 0.7310586
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);
    }

    #[test]
    fn gelu_matches_reference_values() {
        assert!((gelu(0.0) - 0.0).abs() < 1e-6);
        // gelu(1) ≈ 0.841_192 (tanh approximation, matches ggml's own value)
        assert!((gelu(1.0) - 0.841_192).abs() < 1e-5);
        // gelu(-1) ≈ -0.158_808
        assert!((gelu(-1.0) - (-0.158_808)).abs() < 1e-5);
    }

    #[test]
    fn sigmoid_matches_reference_values() {
        assert!((sigmoid(0.0) - 0.5).abs() < 1e-6);
        // sigmoid(1) ≈ 0.7310586
        assert!((sigmoid(1.0) - 0.7310586).abs() < 1e-5);
    }

    #[test]
    fn softplus_matches_reference_values() {
        // softplus(0) = ln(2)
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-5);
        // Overflow guard: softplus(x) = x for x > 20.
        assert_eq!(softplus(25.0), 25.0);
    }

    #[test]
    fn l2_norm_inplace_produces_a_unit_vector() {
        let mut x = [3.0, 4.0];
        l2_norm_inplace(&mut x, 1e-6);
        assert!((x[0] - 0.6).abs() < 1e-5);
        assert!((x[1] - 0.8).abs() < 1e-5);
    }

    #[test]
    fn l2_norm_inplace_clamps_by_eps_for_a_near_zero_vector() {
        let mut x = [0.0, 0.0];
        l2_norm_inplace(&mut x, 1e-3);
        // norm=0 clamped to eps=1e-3, so x/eps = 0/1e-3 = 0.
        assert_eq!(x, [0.0, 0.0]);
    }

    #[test]
    fn rope_at_position_zero_is_the_identity() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let original = x;
        rope_apply_inplace(&mut x, 1, 4, 4, 0, 10000.0);
        assert_eq!(x, original);
    }

    #[test]
    fn rope_preserves_pair_norm() {
        let mut x: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let norm_before = (x[0] * x[0] + x[2] * x[2]).sqrt();
        rope_apply_inplace(&mut x, 1, 4, 4, 5, 10000.0);
        let norm_after = (x[0] * x[0] + x[2] * x[2]).sqrt();
        assert!((norm_before - norm_after).abs() < 1e-5);
    }

    #[test]
    fn inverse_rope_round_trips_back_to_the_input() {
        let params = RopeParams {
            rope_dim: 8,
            freq_base: 10000.0,
            layout: RopeLayout::Norm,
            ..RopeParams::default()
        };
        let mut x = [1.0f32, 2.0, 3.0, 4.0, -1.0, -2.0, -3.0, -4.0];
        let original = x;
        rope_apply_params_inplace(&mut x, 1, 8, 7, None, &params);
        rope_apply_params_inverse_inplace(&mut x, 1, 8, 7, None, &params);
        for (got, want) in x.iter().zip(original.iter()) {
            assert!((got - want).abs() < 1e-5, "{got} vs {want}");
        }
    }

    /// `attn_factor` (ggml's `mscale`) scales both `cos_theta` and
    /// `sin_theta`, so a rotated pair keeps its *angle* and comes out
    /// exactly `attn_factor` times longer — the property that distinguishes
    /// it from a plain post-RoPE scale of the whole head, and from rotating
    /// by a different angle.
    #[test]
    fn rope_attn_factor_scales_pair_length_without_rotating_further() {
        let plain = {
            let mut x: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
            rope_apply_mscale_inplace(&mut x, 1, 4, 4, 5, 10000.0, None, 1.0);
            x
        };
        let scaled = {
            let mut x: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
            rope_apply_mscale_inplace(&mut x, 1, 4, 4, 5, 10000.0, None, 1.1902381);
            x
        };
        for (p, s) in plain.iter().zip(&scaled) {
            assert!(
                (p * 1.1902381 - s).abs() < 1e-5,
                "expected {p} * 1.1902381, got {s}"
            );
        }
    }

    /// `RopeLayout::Neox` must stay bit-identical to what the NEOX-only
    /// implementation produced, since every gemma/qwen/phi caller and every
    /// GPU cross-check in `engine::backend::vulkan` is calibrated against
    /// it — the `llama` fix must not move any of them.
    #[test]
    fn rope_neox_layout_rotates_pairs_offset_by_half() {
        let mut x: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_apply_layout_inplace(&mut x, 1, 8, 8, 3, 10000.0, None, 1.0, RopeLayout::Neox);
        // Pair p rotates element p against p+4.
        let mut expected = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for p in 0..4 {
            let theta = 3.0 * 10000f32.powf(-2.0 * p as f32 / 8.0);
            let (sin, cos) = theta.sin_cos();
            let (a, b) = (expected[p], expected[p + 4]);
            expected[p] = a * cos - b * sin;
            expected[p + 4] = a * sin + b * cos;
        }
        for (got, want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{x:?} vs {expected:?}");
        }
    }

    /// `RopeLayout::Norm` rotates *consecutive* pairs (`2p`, `2p+1`) — the
    /// convention `llama`-architecture checkpoints are laid out for. It must
    /// differ from NEOX, or the `llama` fix is a no-op.
    #[test]
    fn rope_norm_layout_rotates_consecutive_pairs() {
        let mut x: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_apply_layout_inplace(&mut x, 1, 8, 8, 3, 10000.0, None, 1.0, RopeLayout::Norm);
        let mut expected = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        for p in 0..4 {
            let theta = 3.0 * 10000f32.powf(-2.0 * p as f32 / 8.0);
            let (sin, cos) = theta.sin_cos();
            let (a, b) = (expected[2 * p], expected[2 * p + 1]);
            expected[2 * p] = a * cos - b * sin;
            expected[2 * p + 1] = a * sin + b * cos;
        }
        for (got, want) in x.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-6, "{x:?} vs {expected:?}");
        }

        let mut neox: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_apply_layout_inplace(&mut neox, 1, 8, 8, 3, 10000.0, None, 1.0, RopeLayout::Neox);
        assert!(
            neox != x,
            "NORM and NEOX must not coincide, or the llama fix does nothing"
        );
    }

    /// `freq_factors` **divides** the frequency, so an entry of 32 rotates
    /// that pair 32x slower. This is the whole mechanism behind a
    /// Llama-3.1/3.2 checkpoint's `rope_freqs.weight`, and dropping it is not
    /// a subtle quality loss — `LlamaModel::rope_freq_factors` documents the
    /// `"I am I am I am I am"` it produces.
    ///
    /// Asserted as the *ratio* between two rotation angles rather than
    /// against a hand-computed constant: the ratio is the invariant, and a
    /// literal here would only re-encode `freq_base.powf(...)` in the test.
    #[test]
    fn rope_freq_factors_divide_the_rotation_frequency() {
        for layout in [RopeLayout::Neox, RopeLayout::Norm] {
            // Pair 1 of a 4-wide rotation. Only that pair's factor differs
            // between the two runs, so any change in it is attributable.
            let angle_of = |ff: Option<&[f32]>| {
                let mut x: [f32; 4] = [0.0, 0.0, 0.0, 0.0];
                // Put the unit into whichever slot pair 1 reads as its "a".
                let a = match layout {
                    RopeLayout::Neox => 1,
                    RopeLayout::Norm => 2,
                };
                x[a] = 1.0;
                rope_apply_layout_inplace(&mut x, 1, 4, 4, 1, 10000.0, ff, 1.0, layout);
                // …and read the "b" slot, which holds sin(theta).
                x[match layout {
                    RopeLayout::Neox => 3,
                    RopeLayout::Norm => 3,
                }]
            };
            let plain = angle_of(None);
            let slowed = angle_of(Some(&[1.0, 32.0]));
            assert!(plain > 0.0 && slowed > 0.0, "{layout:?}: {plain}, {slowed}");
            // Both angles are small enough that sin(t) ~ t, so the ratio of
            // the sin components is the ratio of the frequencies.
            let ratio = plain / slowed;
            assert!(
                (ratio - 32.0).abs() < 1e-2,
                "{layout:?}: expected 32x slower, got {ratio}x"
            );

            // A factor of 1.0 is exactly the no-op, and `None` must agree
            // with it bit for bit rather than merely closely.
            assert_eq!(angle_of(Some(&[1.0, 1.0])), plain, "{layout:?}");
        }
    }

    /// Both layouts are pure rotations of *some* pair, so each leaves the
    /// summed squared magnitude of the rotated block unchanged. Guards
    /// against an indexing slip that drops or double-writes an element.
    #[test]
    fn rope_layouts_preserve_total_energy() {
        for layout in [RopeLayout::Neox, RopeLayout::Norm] {
            let mut x: [f32; 8] = [1.0, -2.0, 3.0, 4.0, -5.0, 6.0, 7.0, -8.0];
            let before: f32 = x.iter().map(|v| v * v).sum();
            rope_apply_layout_inplace(&mut x, 1, 8, 8, 7, 10000.0, None, 1.0, layout);
            let after: f32 = x.iter().map(|v| v * v).sum();
            assert!(
                (before - after).abs() < 1e-3,
                "{layout:?}: {before} vs {after}"
            );
        }
    }

    /// The un-rotated tail of a partial-RoPE head (`head_dim > rope_dim` —
    /// Phi-4-mini rotates 96 of 128) passes through untouched, `attn_factor`
    /// included: ggml's rope copies those channels verbatim rather than
    /// running them through `rope_yarn`, so scaling them too would silently
    /// change every `phi3` attention score.
    #[test]
    fn rope_attn_factor_leaves_the_unrotated_tail_alone() {
        let mut x: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        rope_apply_mscale_inplace(&mut x, 1, 8, 4, 5, 10000.0, None, 1.1902381);
        assert_eq!(&x[4..], &[5.0, 6.0, 7.0, 8.0]);
    }

    /// `axpy_inplace` replaced attention's value-accumulation loop, so its
    /// reference is that loop — and the claim is not "close", it is **equal**.
    /// A separate multiply and add rounds exactly where the scalar version
    /// does; had this used `_mm256_fmadd_ps` instead, this test would fail and
    /// every attention output would have moved by an amount too small to
    /// notice and too large to ignore when byte-comparing two builds.
    ///
    /// Lengths straddle the 8-wide vector body deliberately: `0` (no work),
    /// under one vector, exact multiples, and multiples plus a tail, including
    /// the 256 and 512 real `head_dim`s.
    #[test]
    fn axpy_is_bit_exact_with_the_scalar_loop_it_replaced() {
        let mut seed = 0x9E37_79B9_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed as f32 / u32::MAX as f32) * 4.0 - 2.0
        };
        for len in [
            0usize, 1, 3, 7, 8, 9, 15, 16, 31, 33, 64, 255, 256, 257, 512,
        ] {
            let v: Vec<f32> = (0..len).map(|_| next()).collect();
            let base: Vec<f32> = (0..len).map(|_| next()).collect();
            for scale in [0.0f32, 1.0, -1.0, 0.37, 1e-8, 1e8, next()] {
                let mut got = base.clone();
                axpy_inplace(&mut got, &v, scale);
                let mut want = base.clone();
                axpy_scalar(&mut want, &v, scale);
                assert_eq!(
                    got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    want.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    "len {len} scale {scale}: vectorized axpy is not bit-identical \
                     to the scalar loop it replaced"
                );
            }
        }
    }
}
