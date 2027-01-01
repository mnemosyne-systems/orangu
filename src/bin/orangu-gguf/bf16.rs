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

//! Matrix products with `bf16` operands and `f32` sums, on a processor
//! that multiplies `bf16` matrices itself.
//!
//! `C[m, n] (+)= Σ_d A[i, d] · B[j, d]`, each operand read through a pair
//! of strides, so the forward (`x · wᵀ`), the input gradient (`dy · w`)
//! and the weight gradient (`dyᵀ · x`) are each one call. Both operands
//! are rounded to `bf16`, to nearest and ties to even, and packed; the
//! products and the sums are the processor's, the sums in `f32`. That is
//! the mixed precision training usually runs in: the weights, their
//! gradients and the optimizer stay `f32`, and only what goes into a
//! product is narrowed.
//!
//! On Arm the instruction is `BFMMLA`: a 2×4 block of one operand against
//! a 2×4 block of the other, into a 2×2 block of sums. A Cortex-A720 runs
//! two a cycle, 64 floating-point operations, where its `f32` multiply-adds
//! manage 16; a Cortex-A520 gains little. The kernel holds an 8×12 block
//! of the output in 24 registers.
//!
//! Every output is summed over the depth in blocks of [`KC`], the blocks
//! in order, whatever the shape of the task it falls in: the answer does
//! not depend on how many threads ran it.
//!
//! On wherever the processor has the instructions, unless
//! `ORANGU_GGUF_BF16=0`; tests keep `f32` unless they ask for it.

use crate::gemm::View;
use rayon::prelude::*;

/// Output rows one kernel call holds: four pairs.
const MR: usize = 8;
/// Output columns one kernel call holds: six pairs.
const NR: usize = 12;
/// Depth summed in registers before it is added to the output. A packed
/// block of each operand at this depth, 8 KiB and 12 KiB, stays in the
/// first-level cache.
const KC: usize = 512;
/// Output rows of one task: four kernel blocks.
const MC: usize = 4 * MR;
/// Output columns of one task: four kernel blocks. Small enough that a
/// product is many tasks, so the slow cores of a mixed processor are never
/// left holding the last large one.
const NC: usize = 4 * NR;
/// The shortest side a product needs to be worth the packing. Narrower
/// ones — a router, a gate, a scalar per token — stay in `f32`.
const MIN_SIDE: usize = 64;

/// The smallest side [`small_product`] takes: below it packing costs more
/// than the products save.
const SMALL_SIDE: usize = 16;

/// Whether the processor multiplies `bf16` matrices.
pub fn available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("bf16")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Whether products take this path: where [`available`], unless
/// `ORANGU_GGUF_BF16=0`. A test asks with `ORANGU_GGUF_BF16=1`.
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ORANGU_GGUF_BF16").as_deref() {
        Ok("0") => false,
        Ok(_) => available(),
        Err(_) => !cfg!(test) && available(),
    })
}

/// `C[m, n] (+)= A · Bᵀ` over depth `d` in `bf16`, when it is enabled and
/// the product is large enough; `false`, with `c` untouched, otherwise.
/// `c` is row-major with row stride `n`.
#[allow(clippy::too_many_arguments)]
pub fn product(
    c: &mut [f32],
    a: View<'_>,
    b: View<'_>,
    m: usize,
    n: usize,
    d: usize,
    add: bool,
) -> bool {
    if m.min(n).min(d) < MIN_SIDE || !enabled() {
        return false;
    }
    gemm(c, a, b, m, n, d, add, false);
    true
}

/// [`product`] on the calling thread, for the small products a task of its
/// own runs: when it is enabled and every side is at least 16.
#[allow(clippy::too_many_arguments)]
pub fn small_product(
    c: &mut [f32],
    a: View<'_>,
    b: View<'_>,
    m: usize,
    n: usize,
    d: usize,
    add: bool,
) -> bool {
    if m.min(n).min(d) < SMALL_SIDE || !enabled() {
        return false;
    }
    gemm(c, a, b, m, n, d, add, true);
    true
}

/// `x` rounded to `bf16`, to nearest and ties to even. A NaN stays one.
#[inline]
fn narrow(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Where element `(r, q)` of a 2×4 pair block sits among a group of `w`
/// rows' four depths: pairs of rows, each pair 8 values, a row's four
/// depths together.
#[inline]
fn slot(r: usize, q: usize) -> usize {
    (r / 2) * 8 + (r % 2) * 4 + q
}

/// Panels of `w` rows of `v`, each `[groups, w, 4]` with the pair layout
/// of [`slot`]; rows past `rows` and depths past `d` are zero.
fn pack(out: &mut Vec<u16>, v: View<'_>, rows: usize, d: usize, w: usize, serial: bool) {
    debug_assert!(w.is_multiple_of(4));
    let groups = d.div_ceil(4);
    let full = d / 4;
    let panel = groups * 4 * w;
    let panels = rows.div_ceil(w);
    // Only the padding needs zeros, and each panel writes its own below.
    out.resize(panels * panel, 0);
    out.truncate(panels * panel);
    let fast = cfg!(target_arch = "aarch64") && available();
    let panel_of = |(p, dst): (usize, &mut [u16])| {
        let first = p * w;
        let live = w.min(rows - first);
        if live < w {
            dst.fill(0);
        } else if full < groups {
            dst[full * 4 * w..].fill(0);
        }
        let put = |dst: &mut [u16], r: usize, depth: usize| {
            let at = (first + r) * v.row + depth * v.col;
            dst[(depth / 4) * 4 * w + slot(r, depth % 4)] = narrow(v.data[at]);
        };
        // Rows and full groups the vector code covers; the rest is scalar.
        let (done_rows, done_groups) = if !fast {
            (0, 0)
        } else if v.col == 1 {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: bf16 is there (`fast`), and every read is inside a
            // live row's first `full * 4` depths.
            unsafe {
                arm::pack_rows(dst, v, first, live, full, w)
            }
            #[cfg(not(target_arch = "aarch64"))]
            (0, 0)
        } else if v.row == 1 {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: as above, for the live rows in whole fours.
            unsafe {
                arm::pack_columns(dst, v, first, live, full, w)
            }
            #[cfg(not(target_arch = "aarch64"))]
            (0, 0)
        } else {
            (0, 0)
        };
        for r in 0..live {
            let from = if r < done_rows { done_groups * 4 } else { 0 };
            for depth in from..d {
                put(dst, r, depth);
            }
        }
    };
    if serial {
        out.chunks_mut(panel).enumerate().for_each(&panel_of);
    } else {
        out.par_chunks_mut(panel).enumerate().for_each(panel_of);
    }
}

/// A pointer tasks write disjoint blocks of the output through.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: every task writes only its own rows and columns.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

#[allow(clippy::too_many_arguments)]
fn gemm(
    c: &mut [f32],
    a: View<'_>,
    b: View<'_>,
    m: usize,
    n: usize,
    d: usize,
    add: bool,
    serial: bool,
) {
    debug_assert!(c.len() >= m * n);
    thread_local! {
        static BUFFERS: std::cell::RefCell<(Vec<u16>, Vec<u16>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    // Taken rather than borrowed: a worker waiting on the packing below can
    // run another product on this thread.
    let (mut packed_a, mut packed_b) = BUFFERS.with(|cell| cell.take());
    pack(&mut packed_a, a, m, d, MR, serial);
    pack(&mut packed_b, b, n, d, NR, serial);
    let groups = d.div_ceil(4);
    let (panel_a, panel_b) = (groups * 4 * MR, groups * 4 * NR);
    let (row_blocks, col_blocks) = (m.div_ceil(MC), n.div_ceil(NC));
    let out = Out(c.as_mut_ptr());
    let (pa, pb) = (&packed_a[..], &packed_b[..]);
    let block = move |task: usize| {
        let out = out;
        let (rb, cb) = (task / col_blocks, task % col_blocks);
        let rows = rb * MC..((rb + 1) * MC).min(m);
        let cols = cb * NC..((cb + 1) * NC).min(n);
        let mut tile = [0f32; MR * NR];
        let mut g0 = 0;
        while g0 < groups {
            let g1 = (g0 + KC / 4).min(groups);
            let first = g0 == 0;
            for j0 in cols.clone().step_by(NR) {
                let b_at = (j0 / NR) * panel_b + g0 * 4 * NR;
                let width = NR.min(n - j0);
                for i0 in rows.clone().step_by(MR) {
                    let a_at = (i0 / MR) * panel_a + g0 * 4 * MR;
                    let height = MR.min(m - i0);
                    kernel(&pa[a_at..], &pb[b_at..], g1 - g0, &mut tile);
                    for r in 0..height {
                        // SAFETY: row `i0 + r < m` and columns
                        // `j0..j0 + width <= n` are this task's.
                        let row = unsafe {
                            std::slice::from_raw_parts_mut(out.0.add((i0 + r) * n + j0), width)
                        };
                        let sums = &tile[r * NR..r * NR + width];
                        if first && !add {
                            row.copy_from_slice(sums);
                        } else {
                            for (o, s) in row.iter_mut().zip(sums) {
                                *o += s;
                            }
                        }
                    }
                }
            }
            g0 = g1;
        }
    };
    let tasks = row_blocks * col_blocks;
    if serial {
        (0..tasks).for_each(block);
    } else {
        (0..tasks).into_par_iter().for_each(block);
    }
    BUFFERS.with(|cell| cell.replace((packed_a, packed_b)));
}

/// One 8×12 block of sums over `groups` groups of four depths, from a
/// packed panel of each operand, into `tile` row-major.
fn kernel(a: &[u16], b: &[u16], groups: usize, tile: &mut [f32; MR * NR]) {
    assert!(a.len() >= groups * 4 * MR && b.len() >= groups * 4 * NR);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: both panels hold `groups` groups, as asserted, and the caller
    // verified `bf16` support via `available()`.
    unsafe {
        debug_assert!(available(), "bf16 kernel requires FEAT_BF16");
        arm::kernel(a.as_ptr(), b.as_ptr(), groups, tile)
    }
    #[cfg(not(target_arch = "aarch64"))]
    reference_kernel(a, b, groups, tile)
}

/// [`kernel`] one product at a time, in the order the instruction sums
/// them: what the tests hold the instruction to.
#[cfg(any(test, not(target_arch = "aarch64")))]
fn reference_kernel(a: &[u16], b: &[u16], groups: usize, tile: &mut [f32; MR * NR]) {
    let wide = |v: u16| f32::from_bits((v as u32) << 16);
    for r in 0..MR {
        for col in 0..NR {
            let mut sum = 0.0f32;
            for g in 0..groups {
                for q in 0..4 {
                    sum += wide(a[g * 4 * MR + slot(r, q)]) * wide(b[g * 4 * NR + slot(col, q)]);
                }
            }
            tile[r * NR + col] = sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{MR, NR, View};
    use core::arch::aarch64::*;

    /// `acc += a · bᵀ` for a 2×4 block of each, `acc` a 2×2 block.
    #[inline(always)]
    fn mmla(acc: float32x4_t, a: uint16x8_t, b: uint16x8_t) -> float32x4_t {
        let mut acc = acc;
        // SAFETY: registers only; the caller checked the instruction is
        // there before choosing this path.
        unsafe {
            core::arch::asm!(
                ".arch_extension bf16",
                "bfmmla {0:v}.4s, {1:v}.8h, {2:v}.8h",
                inout(vreg) acc,
                in(vreg) a,
                in(vreg) b,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        acc
    }

    /// Eight `f32`, four from each, rounded to `bf16` to nearest and ties
    /// to even: `lo` in the low half.
    #[inline(always)]
    fn narrow8(lo: float32x4_t, hi: float32x4_t) -> uint16x8_t {
        let out: uint16x8_t;
        // SAFETY: registers only; the caller checked the instruction is
        // there. `out` is not an input's register, so `hi` survives the
        // first instruction.
        unsafe {
            core::arch::asm!(
                ".arch_extension bf16",
                "bfcvtn {o:v}.4h, {lo:v}.4s",
                "bfcvtn2 {o:v}.8h, {hi:v}.4s",
                o = out(vreg) out,
                lo = in(vreg) lo,
                hi = in(vreg) hi,
                options(pure, nomem, nostack, preserves_flags),
            );
        }
        out
    }

    /// Packs a panel whose rows each run along depth (`v.col == 1`): a
    /// pair of rows' four depths is one load from each and one store.
    /// Returns the rows and groups it covered.
    ///
    /// # Safety
    ///
    /// bf16 is there, and rows `first..first + live` of `v` hold `full * 4`
    /// depths.
    pub(super) unsafe fn pack_rows(
        dst: &mut [u16],
        v: View<'_>,
        first: usize,
        live: usize,
        full: usize,
        w: usize,
    ) -> (usize, usize) {
        let pairs = live / 2;
        assert!(dst.len() >= full * 4 * w);
        // SAFETY: the reads are inside the rows the caller vouched for, the
        // writes inside the asserted panel.
        unsafe {
            let base = v.data.as_ptr();
            let out = dst.as_mut_ptr();
            for p in 0..pairs {
                let top = base.add((first + 2 * p) * v.row);
                let bottom = base.add((first + 2 * p + 1) * v.row);
                for g in 0..full {
                    let packed = narrow8(vld1q_f32(top.add(4 * g)), vld1q_f32(bottom.add(4 * g)));
                    vst1q_u16(out.add(g * 4 * w + 8 * p), packed);
                }
            }
        }
        (2 * pairs, full)
    }

    /// Packs a panel whose rows lie side by side at each depth
    /// (`v.row == 1`): four depths of four rows are four loads, a 4×4
    /// transpose and two stores. Returns the rows and groups it covered.
    ///
    /// # Safety
    ///
    /// bf16 is there, and `v` holds rows `first..first + live` at its
    /// first `full * 4` depths.
    pub(super) unsafe fn pack_columns(
        dst: &mut [u16],
        v: View<'_>,
        first: usize,
        live: usize,
        full: usize,
        w: usize,
    ) -> (usize, usize) {
        let quads = live / 4;
        assert!(dst.len() >= full * 4 * w);
        // SAFETY: as in `pack_rows`.
        unsafe {
            let base = v.data.as_ptr().add(first);
            let out = dst.as_mut_ptr();
            for g in 0..full {
                let depth = base.add(4 * g * v.col);
                for q in 0..quads {
                    let at = depth.add(4 * q);
                    let c0 = vld1q_f32(at);
                    let c1 = vld1q_f32(at.add(v.col));
                    let c2 = vld1q_f32(at.add(2 * v.col));
                    let c3 = vld1q_f32(at.add(3 * v.col));
                    let t0 = vreinterpretq_f64_f32(vtrn1q_f32(c0, c1));
                    let t1 = vreinterpretq_f64_f32(vtrn2q_f32(c0, c1));
                    let t2 = vreinterpretq_f64_f32(vtrn1q_f32(c2, c3));
                    let t3 = vreinterpretq_f64_f32(vtrn2q_f32(c2, c3));
                    let r0 = vreinterpretq_f32_f64(vzip1q_f64(t0, t2));
                    let r1 = vreinterpretq_f32_f64(vzip1q_f64(t1, t3));
                    let r2 = vreinterpretq_f32_f64(vzip2q_f64(t0, t2));
                    let r3 = vreinterpretq_f32_f64(vzip2q_f64(t1, t3));
                    let block = out.add(g * 4 * w + 16 * q);
                    vst1q_u16(block, narrow8(r0, r1));
                    vst1q_u16(block.add(8), narrow8(r2, r3));
                }
            }
        }
        (4 * quads, full)
    }

    /// # Safety
    ///
    /// `a` holds `groups * 32` values and `b` `groups * 48`.
    pub(super) unsafe fn kernel(
        a: *const u16,
        b: *const u16,
        groups: usize,
        tile: &mut [f32; MR * NR],
    ) {
        // SAFETY: every load stays inside the panels, as the caller sized.
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); NR / 2]; MR / 2];
            for g in 0..groups {
                let pa = a.add(g * 4 * MR);
                let pb = b.add(g * 4 * NR);
                let rows = [
                    vld1q_u16(pa),
                    vld1q_u16(pa.add(8)),
                    vld1q_u16(pa.add(16)),
                    vld1q_u16(pa.add(24)),
                ];
                for (j, column) in (0..NR / 2).map(|j| (j, vld1q_u16(pb.add(8 * j)))) {
                    for (i, &row) in rows.iter().enumerate() {
                        acc[i][j] = mmla(acc[i][j], row, column);
                    }
                }
            }
            // Each register is a 2×2 block; two side by side are two rows
            // of four.
            for (i, pairs) in acc.iter().enumerate() {
                for jj in 0..NR / 4 {
                    let left = vreinterpretq_f64_f32(pairs[2 * jj]);
                    let right = vreinterpretq_f64_f32(pairs[2 * jj + 1]);
                    let top = vreinterpretq_f32_f64(vzip1q_f64(left, right));
                    let bottom = vreinterpretq_f32_f64(vzip2q_f64(left, right));
                    vst1q_f32(tile.as_mut_ptr().add(2 * i * NR + 4 * jj), top);
                    vst1q_f32(tile.as_mut_ptr().add((2 * i + 1) * NR + 4 * jj), bottom);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(len: usize, k: f32) -> Vec<f32> {
        (0..len).map(|i| (i as f32 * k).sin() * 3.0).collect()
    }

    /// The products of the operands as rounded, summed in `f64`.
    #[allow(clippy::too_many_arguments)]
    fn exact(c: &mut [f32], a: View<'_>, b: View<'_>, m: usize, n: usize, d: usize, add: bool) {
        let round = |v: f32| f32::from_bits((narrow(v) as u32) << 16) as f64;
        for i in 0..m {
            for j in 0..n {
                let mut s = if add { c[i * n + j] as f64 } else { 0.0 };
                for q in 0..d {
                    s +=
                        round(a.data[i * a.row + q * a.col]) * round(b.data[j * b.row + q * b.col]);
                }
                c[i * n + j] = s as f32;
            }
        }
    }

    #[test]
    fn packing_rounds_and_places_every_value_as_the_scalar_code_does() {
        // Values with ties, near-ties and both signs in the low bits.
        let value = |i: usize| {
            let low = [0x8000u32, 0x7fff, 0x8001, 0x0000, 0x18000][i % 5];
            let sign = if i.is_multiple_of(3) { 0x8000_0000 } else { 0 };
            f32::from_bits(sign | (0x3f80_0000 + ((i as u32 * 0x2_0000) & 0x7f_0000)) | low)
        };
        for (rows, d) in [(24, 64), (29, 67), (13, 5), (7, 3)] {
            for w in [MR, NR] {
                // Row-major with a wider stride, and depth-major.
                let along = (0..rows * (d + 3)).map(value).collect::<Vec<_>>();
                let across = (0..d * (rows + 5)).map(value).collect::<Vec<_>>();
                for v in [
                    View {
                        data: &along,
                        row: d + 3,
                        col: 1,
                    },
                    View {
                        data: &across,
                        row: 1,
                        col: rows + 5,
                    },
                ] {
                    let mut packed = vec![7u16; 3];
                    pack(&mut packed, v, rows, d, w, rows % 2 == 1);
                    let groups = d.div_ceil(4);
                    let mut want = vec![0u16; rows.div_ceil(w) * groups * 4 * w];
                    for r in 0..rows {
                        for depth in 0..d {
                            let at = (r / w) * groups * 4 * w + (depth / 4) * 4 * w;
                            want[at + slot(r % w, depth % 4)] =
                                narrow(v.data[r * v.row + depth * v.col]);
                        }
                    }
                    assert_eq!(packed, want, "{rows} rows, depth {d}, width {w}");
                }
            }
        }
    }

    #[test]
    fn rounding_is_to_nearest_and_ties_to_even() {
        assert_eq!(narrow(1.0), 0x3f80);
        // 1 + 2⁻⁸ is halfway between 1 and the next bf16: ties to even, 1.
        assert_eq!(narrow(1.0 + 1.0 / 256.0), 0x3f80);
        // Just past halfway rounds up.
        assert_eq!(narrow(1.0 + 1.0 / 256.0 + 1.0 / 65536.0), 0x3f81);
        // 1 + 3·2⁻⁸ is halfway with an odd lower neighbour: up, to even.
        assert_eq!(narrow(1.0 + 3.0 / 256.0), 0x3f82);
        assert!(f32::from_bits((narrow(f32::NAN) as u32) << 16).is_nan());
        assert_eq!(narrow(-2.0), 0xc000);
    }

    #[test]
    fn the_kernel_is_its_reference() {
        if !available() {
            return;
        }
        let groups = 37;
        let a: Vec<u16> = wave(groups * 4 * MR, 0.37)
            .into_iter()
            .map(narrow)
            .collect();
        let b: Vec<u16> = wave(groups * 4 * NR, 0.91)
            .into_iter()
            .map(narrow)
            .collect();
        let (mut fast, mut slow) = ([0f32; MR * NR], [0f32; MR * NR]);
        kernel(&a, &b, groups, &mut fast);
        reference_kernel(&a, &b, groups, &mut slow);
        for (f, s) in fast.iter().zip(&slow) {
            assert!((f - s).abs() <= 1e-4 * s.abs().max(1.0), "{f} {s}");
        }
    }

    /// The three products training runs, at shapes with tails in every
    /// direction and depths past one block, against the rounded operands'
    /// exact products.
    #[test]
    fn every_layout_is_the_exact_product_of_the_rounded_operands() {
        if !available() {
            return;
        }
        for &(m, n, d) in &[(70, 77, 65), (129, 100, 1100), (8, 12, 4), (13, 5, 3)] {
            let x = wave(m * d, 0.013);
            let w = wave(n * d, 0.029);
            let layouts = [
                // Forward: x[m, d] · w[n, d]ᵀ.
                (
                    View {
                        data: &x,
                        row: d,
                        col: 1,
                    },
                    View {
                        data: &w,
                        row: d,
                        col: 1,
                    },
                ),
                // Input gradient: B read down its columns.
                (
                    View {
                        data: &x,
                        row: d,
                        col: 1,
                    },
                    View {
                        data: &w,
                        row: 1,
                        col: n,
                    },
                ),
                // Weight gradient: both read down their columns.
                (
                    View {
                        data: &x,
                        row: 1,
                        col: m,
                    },
                    View {
                        data: &w,
                        row: 1,
                        col: n,
                    },
                ),
            ];
            for (a, b) in layouts {
                for add in [false, true] {
                    let seed = wave(m * n, 0.007);
                    let (mut fast, mut slow) = (seed.clone(), seed);
                    let mut alone = fast.clone();
                    gemm(&mut fast, a, b, m, n, d, add, false);
                    gemm(&mut alone, a, b, m, n, d, add, true);
                    assert_eq!(fast, alone, "{m}x{n}x{d} add {add}: serial differs");
                    exact(&mut slow, a, b, m, n, d, add);
                    for (i, (f, s)) in fast.iter().zip(&slow).enumerate() {
                        assert!(
                            (f - s).abs() <= 2e-5 * (d as f32) * s.abs().max(1.0),
                            "{m}x{n}x{d} add {add} at {i}: {f} against {s}"
                        );
                    }
                }
            }
        }
    }

    /// The same answer, to the bit, on one thread as on many.
    #[test]
    fn the_thread_count_does_not_change_the_answer() {
        if !available() {
            return;
        }
        let (m, n, d) = (300, 200, 1500);
        let x = wave(m * d, 0.011);
        let w = wave(n * d, 0.017);
        let run = |threads: usize| {
            let mut c = vec![0f32; m * n];
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    gemm(
                        &mut c,
                        View {
                            data: &x,
                            row: d,
                            col: 1,
                        },
                        View {
                            data: &w,
                            row: d,
                            col: 1,
                        },
                        m,
                        n,
                        d,
                        false,
                        false,
                    )
                });
            c
        };
        let one = run(1);
        assert!(
            one.iter()
                .zip(run(7))
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    #[test]
    fn narrow_products_stay_in_f32() {
        let x = [1.0f32; 64 * 16];
        let mut c = [0f32; 64 * 16];
        let v = View {
            data: &x,
            row: 16,
            col: 1,
        };
        assert!(!product(&mut c, v, v, 64, 64, 16, false));
    }

    /// The delta rule's chunk products at their sizes (64 tokens, heads 128
    /// wide), `f32` against `bf16`, on one thread as a head's task runs them.
    ///
    ///   cargo test --release --bin orangu-gguf chunk_products_bf16 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn chunk_products_bf16_against_f32() {
        for (m, n, d) in [(64, 64, 128), (64, 128, 128), (64, 128, 64), (128, 128, 64)] {
            let a = wave(m * d, 0.013);
            let b = wave(n * d, 0.029);
            let mut c = vec![0f32; m * n];
            let flop = 2.0 * (m * n * d) as f64;
            let rate = |f: &mut dyn FnMut()| {
                f();
                let passes = 2000;
                let start = std::time::Instant::now();
                for _ in 0..passes {
                    f();
                }
                flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9
            };
            let a_view = View {
                data: &a,
                row: d,
                col: 1,
            };
            let b_view = View {
                data: &b,
                row: d,
                col: 1,
            };
            let b_columns = View {
                data: &b,
                row: 1,
                col: d,
            };
            let f32_rate =
                rate(&mut || crate::gemm::library(&mut c, a_view, b_columns, m, n, d, false));
            let bf16_rate = rate(&mut || gemm(&mut c, a_view, b_view, m, n, d, false, true));
            println!("{m:>4} x {n:>4} x {d:>4}  {f32_rate:>6.1} -> {bf16_rate:>6.1} GFLOP/s");
        }
    }

    /// The training products at their sizes, `f32` against `bf16`, on the
    /// whole pool.
    ///
    ///   cargo test --release --bin orangu-gguf bf16_against_f32 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bf16_against_f32() {
        let shapes: [(&str, usize, usize, usize); 6] = [
            ("expert gate/up", 205, 768, 512),
            ("expert down   ", 205, 512, 768),
            ("shared gate/up", 2048, 768, 768),
            ("delta qkv     ", 2048, 768, 3072),
            ("hc down       ", 2048, 1536, 64),
            ("output head   ", 2048, 768, 8192),
        ];
        for (name, t, k, n) in shapes {
            let x = wave(t * k, 0.013);
            let w = wave(n * k, 0.029);
            let dy = wave(t * n, 0.031);
            let flop = 2.0 * (t * k * n) as f64;
            let rate = |f: &mut dyn FnMut()| {
                f();
                let passes = 10;
                let start = std::time::Instant::now();
                for _ in 0..passes {
                    f();
                }
                flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9
            };
            let (mut y, mut dx, mut dw) = (vec![0f32; t * n], vec![0f32; t * k], vec![0f32; n * k]);
            let f32_rates = [
                rate(&mut || crate::model::matmul_on_cpu(&mut y, &x, &w, t, k, n)),
                rate(&mut || crate::model::matmul_add_dx(&mut dx, &dy, &w, t, k, n)),
                rate(&mut || crate::model::matmul_add_dw(&mut dw, &dy, &x, t, k, n)),
            ];
            let bf16_rates = [
                rate(&mut || {
                    gemm(
                        &mut y,
                        View {
                            data: &x,
                            row: k,
                            col: 1,
                        },
                        View {
                            data: &w,
                            row: k,
                            col: 1,
                        },
                        t,
                        n,
                        k,
                        false,
                        false,
                    )
                }),
                rate(&mut || {
                    gemm(
                        &mut dx,
                        View {
                            data: &dy,
                            row: n,
                            col: 1,
                        },
                        View {
                            data: &w,
                            row: 1,
                            col: k,
                        },
                        t,
                        k,
                        n,
                        true,
                        false,
                    )
                }),
                rate(&mut || {
                    gemm(
                        &mut dw,
                        View {
                            data: &dy,
                            row: 1,
                            col: n,
                        },
                        View {
                            data: &x,
                            row: 1,
                            col: k,
                        },
                        n,
                        k,
                        t,
                        true,
                        false,
                    )
                }),
            ];
            println!(
                "{name} t {t:>4} k {k:>4} n {n:>4}  forward {:>6.1} -> {:>6.1}  dx {:>6.1} -> {:>6.1}  dw {:>6.1} -> {:>6.1} GFLOP/s",
                f32_rates[0],
                bf16_rates[0],
                f32_rates[1],
                bf16_rates[1],
                f32_rates[2],
                bf16_rates[2]
            );
        }
    }
}
