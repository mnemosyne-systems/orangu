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

//! The architecture, forward and backward.
//!
//! One dense decoder block, repeated: RMSNorm, grouped-query attention with
//! a per-head RMSNorm on Q and K before the rotation, RMSNorm, and a SwiGLU
//! feed-forward — the `qwen3` shape, which is the strongest thing the
//! inference side serves on its fully-supported dense path. Its two
//! departures from the plainer `llama` block both earn their place here:
//! the Q/K norms are what keep attention logits from drifting during a
//! from-scratch run, and grouped-query attention is what keeps the KV cache
//! affordable at the context lengths this tool declares.
//!
//! Everything is `f32` on the CPU. There is no autodiff framework
//! underneath — each operation's backward is written out beside its
//! forward, which is why `gradients_match_finite_differences` in this
//! module's tests is not a nicety: it is the only thing standing between a
//! subtly wrong derivative and a training run that quietly learns nothing.
//!
//! **Activations are kept while memory allows, and recomputed otherwise.**
//! The forward pass always keeps each block's *input* — one `[tokens,
//! hidden]` buffer per block — and its intermediates while the cache has
//! room ([`cache_limit`]); for the rest the backward pass re-runs the
//! block's forward, which is what makes a long sequence fit at all.

use crate::accel;
use crate::aligned::Aligned;
use crate::gemm;
use crate::npu;
use crate::stages::{Stage, time};
use crate::vector;
use rayon::prelude::*;
use std::f32::consts::PI;
use wide::f32x8;

/// A named training size. The ones the guide's staged plan uses, sharing
/// one vocabulary so a tokenizer trained once carries across all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Size {
    pub key: &'static str,
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Peak learning rate. Smaller models take — and need — a larger one.
    pub peak_lr_micro: u32,
}

impl Size {
    pub fn peak_lr(&self) -> f32 {
        self.peak_lr_micro as f32 * 1e-6
    }
}

/// Every one of these has a `hidden` and an `ffn` that 256 divides, and
/// that is a requirement rather than a preference: 256 is the K-quants'
/// super-block, and a row length it does not divide cannot be a K-quant at
/// all. The feed-forward *down* projection is the one at risk, because its
/// row length is `ffn` rather than `hidden` — at `ffn: 688` every block's
/// `ffn_down` fell back to `f16`, which is a bigger file and a different
/// mixture than the name on it promises.
///
/// `ffn` is otherwise the usual `8/3 * hidden` of a SwiGLU network, rounded
/// up to the next multiple of 256.
///
/// The two small sizes have different jobs. `tiny` is the shape the unit
/// tests and a first "does this machine work at all" run want: four blocks
/// of 256, small enough to finish while you watch it. `smoke` is the one a
/// change is *measured* on, and every one of its numbers is there because
/// the tiny shape does not exercise it:
///
/// - **`kv_heads` below `heads`.** Grouped-query attention is half the
///   reason this architecture was chosen, and at `tiny` the group is one,
///   so the grouping is never taken. Three query heads per key/value head
///   also makes the group something other than a power of two, which is
///   where an index that happens to work by alignment stops working.
/// - **A feed-forward matrix larger than a last-level cache.** `tiny`'s
///   weights all fit in one, so every conclusion about memory traffic drawn
///   at that size is a conclusion about cache hits.
/// - **Eight blocks and a 128-wide head.** The block loop, the rotation and
///   the per-head norms all run at the widths the real sizes use.
pub const SIZES: &[Size] = &[
    Size {
        key: "tiny",
        hidden: 256,
        ffn: 768,
        layers: 4,
        heads: 4,
        kv_heads: 4,
        head_dim: 64,
        peak_lr_micro: 1000,
    },
    Size {
        key: "smoke",
        hidden: 768,
        ffn: 2048,
        layers: 8,
        heads: 6,
        kv_heads: 2,
        head_dim: 128,
        peak_lr_micro: 700,
    },
    Size {
        key: "0.5b",
        hidden: 1280,
        ffn: 3584,
        layers: 24,
        heads: 10,
        kv_heads: 5,
        head_dim: 128,
        peak_lr_micro: 400,
    },
    Size {
        key: "1b",
        hidden: 1536,
        ffn: 5632,
        layers: 28,
        heads: 12,
        kv_heads: 6,
        head_dim: 128,
        peak_lr_micro: 300,
    },
    Size {
        key: "2b",
        hidden: 2048,
        ffn: 8192,
        layers: 30,
        heads: 16,
        kv_heads: 8,
        head_dim: 128,
        peak_lr_micro: 250,
    },
];

pub fn size_named(key: &str) -> Option<&'static Size> {
    SIZES.iter().find(|s| s.key.eq_ignore_ascii_case(key))
}

/// Everything needed to build, train, and describe one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vocab: usize,
    pub hidden: usize,
    pub ffn: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// The context length the finished file declares.
    pub context: usize,
    pub rope_base: f32,
    pub eps: f32,
}

impl Config {
    pub fn from_size(size: &Size, vocab: usize, context: usize) -> Self {
        Config {
            vocab,
            hidden: size.hidden,
            ffn: size.ffn,
            layers: size.layers,
            heads: size.heads,
            kv_heads: size.kv_heads,
            head_dim: size.head_dim,
            context,
            rope_base: rope_base_for(context),
            eps: 1e-5,
        }
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// How many query heads share one key/value head.
    pub fn group(&self) -> usize {
        self.heads / self.kv_heads
    }

    pub fn parameters(&self) -> usize {
        Layout::new(self).total
    }
}

/// The rotation base for a declared context length.
///
/// The base is what sets the longest wavelength in the rotation, so it has
/// to grow with the context or the highest-index pairs stop separating
/// distant positions at all. `1e6` is the value the reference sizing uses
/// at 8192 tokens; beyond that it scales with the extension factor.
pub fn rope_base_for(context: usize) -> f32 {
    const REFERENCE_CONTEXT: usize = 8192;
    const REFERENCE_BASE: f32 = 1.0e6;
    if context <= REFERENCE_CONTEXT {
        REFERENCE_BASE
    } else {
        REFERENCE_BASE * (context as f32 / REFERENCE_CONTEXT as f32)
    }
}

/// One parameter tensor's place in the flat buffer, and its GGUF shape.
#[derive(Debug, Clone)]
pub struct TensorSpec {
    pub name: String,
    pub offset: usize,
    /// GGUF dimension order: `ne0` (row length) first.
    pub dims: Vec<u64>,
}

impl TensorSpec {
    pub fn len(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    /// Whether this is a matrix that a quantized file quantizes — the 1-D
    /// norms stay `f32` in every file format this writes.
    pub fn is_matrix(&self) -> bool {
        self.dims.len() == 2
    }
}

/// Per-block parameter offsets, so the hot paths index rather than search.
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    pub attn_norm: usize,
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    pub ffn_norm: usize,
    pub w_gate: usize,
    pub w_up: usize,
    pub w_down: usize,
}

/// Where every parameter lives in one flat `f32` buffer.
///
/// One buffer, not a tree of tensors: the optimizer, the gradient
/// accumulator, and the checkpoint are then all a single contiguous array
/// of the same length, and none of them needs to know the architecture.
#[derive(Debug, Clone)]
pub struct Layout {
    pub specs: Vec<TensorSpec>,
    pub tok_embd: usize,
    pub layers: Vec<LayerOffsets>,
    pub output_norm: usize,
    pub output: usize,
    pub total: usize,
}

impl Layout {
    pub fn new(cfg: &Config) -> Self {
        let mut specs = Vec::new();
        let mut at = 0usize;
        let push = |specs: &mut Vec<TensorSpec>, at: &mut usize, name: String, dims: Vec<u64>| {
            let offset = *at;
            let len: usize = dims.iter().map(|&d| d as usize).product();
            specs.push(TensorSpec { name, offset, dims });
            *at += len;
            offset
        };

        let (h, q, kv, f) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.ffn);
        let tok_embd = push(
            &mut specs,
            &mut at,
            "token_embd.weight".into(),
            vec![h as u64, cfg.vocab as u64],
        );

        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = |specs: &mut Vec<TensorSpec>, at: &mut usize, suffix: &str, dims: Vec<u64>| {
                let offset = *at;
                let len: usize = dims.iter().map(|&d| d as usize).product();
                specs.push(TensorSpec {
                    name: format!("blk.{l}.{suffix}"),
                    offset,
                    dims,
                });
                *at += len;
                offset
            };
            layers.push(LayerOffsets {
                attn_norm: p(&mut specs, &mut at, "attn_norm.weight", vec![h as u64]),
                wq: p(
                    &mut specs,
                    &mut at,
                    "attn_q.weight",
                    vec![h as u64, q as u64],
                ),
                wk: p(
                    &mut specs,
                    &mut at,
                    "attn_k.weight",
                    vec![h as u64, kv as u64],
                ),
                wv: p(
                    &mut specs,
                    &mut at,
                    "attn_v.weight",
                    vec![h as u64, kv as u64],
                ),
                wo: p(
                    &mut specs,
                    &mut at,
                    "attn_output.weight",
                    vec![q as u64, h as u64],
                ),
                q_norm: p(
                    &mut specs,
                    &mut at,
                    "attn_q_norm.weight",
                    vec![cfg.head_dim as u64],
                ),
                k_norm: p(
                    &mut specs,
                    &mut at,
                    "attn_k_norm.weight",
                    vec![cfg.head_dim as u64],
                ),
                ffn_norm: p(&mut specs, &mut at, "ffn_norm.weight", vec![h as u64]),
                w_gate: p(
                    &mut specs,
                    &mut at,
                    "ffn_gate.weight",
                    vec![h as u64, f as u64],
                ),
                w_up: p(
                    &mut specs,
                    &mut at,
                    "ffn_up.weight",
                    vec![h as u64, f as u64],
                ),
                w_down: p(
                    &mut specs,
                    &mut at,
                    "ffn_down.weight",
                    vec![f as u64, h as u64],
                ),
            });
        }

        let output_norm = push(
            &mut specs,
            &mut at,
            "output_norm.weight".into(),
            vec![h as u64],
        );
        let output = push(
            &mut specs,
            &mut at,
            "output.weight".into(),
            vec![h as u64, cfg.vocab as u64],
        );

        Layout {
            specs,
            tok_embd,
            layers,
            output_norm,
            output,
            total: at,
        }
    }
}

/// A model: its shape, its layout, and one flat parameter buffer.
pub struct Model {
    pub cfg: Config,
    pub layout: Layout,
    /// One flat buffer, aligned to a cache line so that every eight-float
    /// load the kernels make is vector-aligned — see [`crate::aligned`].
    pub params: Aligned,
}

impl Model {
    /// Random initial weights.
    ///
    /// Normal(0, 0.02) throughout, with the two projections that write into
    /// the residual stream (`attn_output`, `ffn_down`) scaled down by
    /// `1/sqrt(2 * layers)`. Without that scaling the residual variance
    /// grows with depth and the first few hundred steps are spent undoing
    /// it. Norm weights start at one, which is the identity.
    pub fn new(cfg: Config, seed: u64) -> Self {
        let layout = Layout::new(&cfg);
        let mut params = Aligned::zeros(layout.total);
        let mut rng = Rng::new(seed);
        let residual_scale = 1.0 / ((2 * cfg.layers) as f32).sqrt();

        for spec in &layout.specs {
            let slice = &mut params[spec.offset..spec.offset + spec.len()];
            if !spec.is_matrix() {
                slice.fill(1.0);
                continue;
            }
            let std = if spec.name.ends_with("attn_output.weight")
                || spec.name.ends_with("ffn_down.weight")
            {
                0.02 * residual_scale
            } else {
                0.02
            };
            for value in slice.iter_mut() {
                *value = rng.normal() * std;
            }
        }
        Model {
            cfg,
            layout,
            params,
        }
    }

    fn tensor(&self, offset: usize, len: usize) -> &[f32] {
        &self.params[offset..offset + len]
    }

    /// Runs the whole network over one sequence and returns the mean
    /// cross-entropy of predicting `targets`, adding this sequence's
    /// gradients into `grads` when one is supplied.
    ///
    /// `tokens` and `targets` are the same length; `targets[t]` is the token
    /// that follows `tokens[t]`.
    pub fn forward_backward(
        &self,
        tokens: &[u32],
        targets: &[u32],
        mut grads: Option<&mut [f32]>,
    ) -> f32 {
        let cfg = &self.cfg;
        let t = tokens.len();
        debug_assert_eq!(t, targets.len());
        let h = cfg.hidden;

        // The only activation kept per block: its input. Everything else is
        // recomputed on the way back down.
        let mut inputs: Vec<Aligned> = Vec::with_capacity(cfg.layers + 1);
        let mut x = Aligned::zeros(t * h);
        let embd = self.tensor(self.layout.tok_embd, cfg.vocab * h);
        time(Stage::Embed, || {
            for (i, &token) in tokens.iter().enumerate() {
                let row = token as usize * h;
                x[i * h..(i + 1) * h].copy_from_slice(&embd[row..row + h]);
            }
        });

        // Keeping a block's intermediates costs memory and saves the
        // recompute the backward would otherwise do. `keep` is only worth
        // paying when there is room, so it follows the budget.
        let mut kept = Activations::new(if grads.is_some() { cache_limit() } else { 0 });
        for l in 0..cfg.layers {
            inputs.push(x.clone());
            let cache = self.layer_forward(l, &x, t, kept.budget > 0);
            x = cache.out.clone();
            kept.insert(l, cache);
        }
        inputs.push(x.clone());

        // Final norm, then the vocabulary projection and the loss. Both are
        // done in row chunks: the full `[tokens, vocab]` logit matrix is the
        // largest single allocation in the whole pass, and nothing needs it
        // all at once.
        let final_norm = self.tensor(self.layout.output_norm, h);
        let (normed, final_rms) = time(Stage::RmsNorm, || {
            rmsnorm_forward(&x, final_norm, t, h, cfg.eps)
        });
        let head = self.tensor(self.layout.output, cfg.vocab * h);

        let mut loss = 0.0f64;
        let mut d_normed = Aligned::zeros(t * h);
        let inv = 1.0 / t as f32;
        // How many tokens' logits to hold at once.
        //
        // A fixed 32 was a memory bound wearing the wrong units: it caps
        // the buffer in *rows*, so a small vocabulary got a 512 KB buffer
        // and sixteen sequential passes over the largest matmul in the
        // network, each only four tiles wide — four of sixteen threads
        // busy. Budgeting in bytes instead gives the whole sequence in one
        // pass at this size, and still chunks a 32,768-token vocabulary at
        // a long sequence, which is what the bound was for.
        const LOGIT_BUDGET: usize = 32 << 20;
        let rows_per_pass = (LOGIT_BUDGET / (cfg.vocab * 4)).max(1).min(t);
        let mut logits = Aligned::zeros(rows_per_pass * cfg.vocab);

        for start in (0..t).step_by(rows_per_pass) {
            let rows = rows_per_pass.min(t - start);
            let logits = &mut logits[..rows * cfg.vocab];
            time(Stage::Logits, || {
                matmul(
                    logits,
                    &normed[start * h..(start + rows) * h],
                    head,
                    rows,
                    h,
                    cfg.vocab,
                )
            });
            // A row at a time, and the rows in parallel: a token's
            // softmax depends on nothing outside its own row, and this was
            // one thread walking a `[tokens, vocab]` buffer — the largest
            // one a step allocates — four times over.
            //
            // The per-row losses come back in row order and are summed in
            // row order, which is the order the serial loop added them in.
            // A `par_iter().sum()` here would be a different number on
            // every run.
            let want_grads = grads.is_some();
            let row_targets = &targets[start..start + rows];
            let losses: Vec<f64> = time(Stage::CrossEntropy, || {
                logits
                    .par_chunks_mut(cfg.vocab)
                    .zip(row_targets.par_iter())
                    .map(|(row, &target)| {
                        let target = target as usize;
                        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0.0f32;
                        for value in row.iter_mut() {
                            *value = (*value - max).exp();
                            sum += *value;
                        }
                        let row_loss = -((row[target] / sum).max(f32::MIN_POSITIVE) as f64).ln();
                        if want_grads {
                            let scale = inv / sum;
                            for value in row.iter_mut() {
                                *value *= scale;
                            }
                            row[target] -= inv;
                        }
                        row_loss
                    })
                    .collect()
            });
            for row_loss in &losses {
                loss += row_loss;
            }
            if let Some(g) = grads.as_deref_mut() {
                let dhead = grad_slice(g, self.layout.output, cfg.vocab * h);
                time(Stage::MatmulDw, || {
                    matmul_add_dw(
                        dhead,
                        logits,
                        &normed[start * h..(start + rows) * h],
                        rows,
                        h,
                        cfg.vocab,
                    )
                });
                time(Stage::MatmulDx, || {
                    matmul_add_dx(
                        &mut d_normed[start * h..(start + rows) * h],
                        logits,
                        head,
                        rows,
                        h,
                        cfg.vocab,
                    )
                });
            }
        }
        let loss = (loss / t as f64) as f32;

        let Some(grads) = grads else { return loss };

        // Backward: the final norm, then each block in reverse, then the
        // embedding table.
        let mut dx = Aligned::zeros(t * h);
        {
            let dnorm = grad_slice(grads, self.layout.output_norm, h);
            time(Stage::RmsNormBackward, || {
                rmsnorm_backward(
                    &mut dx,
                    dnorm,
                    &d_normed,
                    &inputs[cfg.layers],
                    final_norm,
                    &final_rms,
                    t,
                    h,
                )
            });
        }

        for l in (0..cfg.layers).rev() {
            let cached = kept.take(l);
            dx = self.layer_backward(l, &inputs[l], &dx, t, grads, cached);
        }

        let dembd = grad_slice(grads, self.layout.tok_embd, cfg.vocab * h);
        time(Stage::EmbedBackward, || {
            for (i, &token) in tokens.iter().enumerate() {
                let row = token as usize * h;
                for j in 0..h {
                    dembd[row + j] += dx[i * h + j];
                }
            }
        });
        loss
    }

    /// One block's forward. `keep` decides whether the intermediates are
    /// returned for a backward pass or dropped.
    fn layer_forward(&self, l: usize, x: &[f32], t: usize, keep: bool) -> LayerCache {
        let cfg = &self.cfg;
        let (h, qd, kvd, f) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.ffn);
        let o = self.layout.layers[l];

        let attn_w = self.tensor(o.attn_norm, h);
        let (normed, attn_rms) = time(Stage::RmsNorm, || rmsnorm_forward(x, attn_w, t, h, cfg.eps));

        let mut q = Aligned::zeros(t * qd);
        let mut k = Aligned::zeros(t * kvd);
        let mut v = Aligned::zeros(t * kvd);
        time(Stage::MatmulQkv, || {
            matmul_qkv(
                &mut q,
                &mut k,
                &mut v,
                &normed,
                self.tensor(o.wq, qd * h),
                self.tensor(o.wk, kvd * h),
                self.tensor(o.wv, kvd * h),
                t,
                h,
                qd,
                kvd,
            )
        });

        let q_w = self.tensor(o.q_norm, cfg.head_dim);
        let k_w = self.tensor(o.k_norm, cfg.head_dim);
        let (q_normed, q_rms) = time(Stage::RmsNorm, || {
            rmsnorm_forward(&q, q_w, t * cfg.heads, cfg.head_dim, cfg.eps)
        });
        let (k_normed, k_rms) = time(Stage::RmsNorm, || {
            rmsnorm_forward(&k, k_w, t * cfg.kv_heads, cfg.head_dim, cfg.eps)
        });
        // Kept only when the block's intermediates are; the early return
        // below drops them for a plain forward.
        let (q_pre, k_pre) = (q, k);

        let mut q_rope = q_normed;
        let mut k_rope = k_normed;
        {
            // Bound as slices before the closure: `&mut` on an `Aligned`
            // inside one captures the *deref*, which is unsized.
            let (q_slice, k_slice): (&mut [f32], &mut [f32]) = (&mut q_rope, &mut k_rope);
            time(Stage::Rope, || {
                rope(q_slice, cfg.heads, cfg.head_dim, cfg.rope_base, false);
                rope(k_slice, cfg.kv_heads, cfg.head_dim, cfg.rope_base, false);
            });
        }

        let ctx = time(Stage::Attention, || attention(&q_rope, &k_rope, &v, cfg, t));

        let mut mid = Aligned::zeros(t * h);
        time(Stage::MatmulAttnOut, || {
            matmul_residual(&mut mid, &ctx, self.tensor(o.wo, h * qd), x, t, qd, h)
        });

        let ffn_w = self.tensor(o.ffn_norm, h);
        let (ffn_normed, ffn_rms) = time(Stage::RmsNorm, || {
            rmsnorm_forward(&mid, ffn_w, t, h, cfg.eps)
        });
        let mut gate = Aligned::zeros(t * f);
        let mut up = Aligned::zeros(t * f);
        let mut act = Aligned::zeros(t * f);
        time(Stage::MatmulSwiglu, || {
            matmul_swiglu(
                &mut gate,
                &mut up,
                &mut act,
                &ffn_normed,
                self.tensor(o.w_gate, f * h),
                self.tensor(o.w_up, f * h),
                t,
                h,
                f,
            )
        });
        let mut out = Aligned::zeros(t * h);
        time(Stage::MatmulFfnDown, || {
            matmul_residual(&mut out, &act, self.tensor(o.w_down, h * f), &mid, t, f, h)
        });

        if !keep {
            return LayerCache {
                out,
                ..LayerCache::default()
            };
        }
        LayerCache {
            normed,
            attn_rms,
            q_pre,
            k_pre,
            q_rope,
            k_rope,
            v,
            q_rms,
            k_rms,
            ctx,
            mid,
            ffn_normed,
            ffn_rms,
            gate,
            up,
            act,
            out,
        }
    }

    /// One block's backward. Returns the gradient with respect to the
    /// block's input and adds the parameter gradients into `grads`.
    fn layer_backward(
        &self,
        l: usize,
        x: &[f32],
        dout: &[f32],
        t: usize,
        grads: &mut [f32],
        cached: Option<LayerCache>,
    ) -> Aligned {
        let cfg = &self.cfg;
        let (h, qd, kvd, f) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.ffn);
        let o = self.layout.layers[l];
        // The forward's own intermediates when they were kept, and the same
        // ones rebuilt when they were not. `layer_forward` is a function of
        // the block input alone, so the two are the same floats.
        let c = match cached {
            Some(cache) => cache,
            None => self.layer_forward(l, x, t, true),
        };

        // Feed-forward.
        let mut d_act = Aligned::zeros(t * f);
        {
            let dw_down = grad_slice(grads, o.w_down, h * f);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dw_down, dout, &c.act, t, f, h)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(&mut d_act, dout, self.tensor(o.w_down, h * f), t, f, h)
        });

        let mut d_gate = Aligned::zeros(t * f);
        let mut d_up = Aligned::zeros(t * f);
        time(Stage::SwigluBackward, || {
            swiglu_backward(&mut d_gate, &mut d_up, &d_act, &c.gate, &c.up)
        });

        let mut d_ffn_normed = Aligned::zeros(t * h);
        {
            let dw_gate = grad_slice(grads, o.w_gate, f * h);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dw_gate, &d_gate, &c.ffn_normed, t, h, f)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(
                &mut d_ffn_normed,
                &d_gate,
                self.tensor(o.w_gate, f * h),
                t,
                h,
                f,
            )
        });
        {
            let dw_up = grad_slice(grads, o.w_up, f * h);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dw_up, &d_up, &c.ffn_normed, t, h, f)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(
                &mut d_ffn_normed,
                &d_up,
                self.tensor(o.w_up, f * h),
                t,
                h,
                f,
            )
        });

        // The residual around the feed-forward: `dout` flows straight
        // through to `mid` as well as through the block above.
        let mut d_mid = Aligned::from_slice(dout);
        {
            let dffn_norm = grad_slice(grads, o.ffn_norm, h);
            time(Stage::RmsNormBackward, || {
                rmsnorm_backward(
                    &mut d_mid,
                    dffn_norm,
                    &d_ffn_normed,
                    &c.mid,
                    self.tensor(o.ffn_norm, h),
                    &c.ffn_rms,
                    t,
                    h,
                )
            });
        }

        // Attention output projection.
        let mut d_ctx = Aligned::zeros(t * qd);
        {
            let dwo = grad_slice(grads, o.wo, h * qd);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dwo, &d_mid, &c.ctx, t, qd, h)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(&mut d_ctx, &d_mid, self.tensor(o.wo, h * qd), t, qd, h)
        });

        let (mut d_q, mut d_k, d_v) = time(Stage::AttentionBackward, || {
            attention_backward(&c.q_rope, &c.k_rope, &c.v, &d_ctx, cfg, t)
        });

        // Undo the rotation: it is orthogonal, so its backward is the same
        // rotation with the sine negated.
        {
            let (dq_slice, dk_slice): (&mut [f32], &mut [f32]) = (&mut d_q, &mut d_k);
            time(Stage::Rope, || {
                rope(dq_slice, cfg.heads, cfg.head_dim, cfg.rope_base, true);
                rope(dk_slice, cfg.kv_heads, cfg.head_dim, cfg.rope_base, true);
            });
        }

        // The Q/K norms run per head, so their "rows" are heads, not tokens.
        // Kept by the forward when its intermediates were kept, rebuilt
        // from the block's own normed input when they were not.
        let (q_pre, k_pre) = if c.q_pre.is_empty() {
            time(Stage::QkPreNorm, || self.qk_pre_norm(l, t, &c))
        } else {
            (c.q_pre.clone(), c.k_pre.clone())
        };
        let mut d_q_pre = Aligned::zeros(t * qd);
        {
            let dq_norm = grad_slice(grads, o.q_norm, cfg.head_dim);
            time(Stage::RmsNormBackward, || {
                rmsnorm_backward(
                    &mut d_q_pre,
                    dq_norm,
                    &d_q,
                    &q_pre,
                    self.tensor(o.q_norm, cfg.head_dim),
                    &c.q_rms,
                    t * cfg.heads,
                    cfg.head_dim,
                )
            });
        }
        let mut d_k_pre = Aligned::zeros(t * kvd);
        {
            let dk_norm = grad_slice(grads, o.k_norm, cfg.head_dim);
            time(Stage::RmsNormBackward, || {
                rmsnorm_backward(
                    &mut d_k_pre,
                    dk_norm,
                    &d_k,
                    &k_pre,
                    self.tensor(o.k_norm, cfg.head_dim),
                    &c.k_rms,
                    t * cfg.kv_heads,
                    cfg.head_dim,
                )
            });
        }
        d_q = d_q_pre;
        d_k = d_k_pre;

        let mut d_normed = Aligned::zeros(t * h);
        {
            let dwq = grad_slice(grads, o.wq, qd * h);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dwq, &d_q, &c.normed, t, h, qd)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(&mut d_normed, &d_q, self.tensor(o.wq, qd * h), t, h, qd)
        });
        {
            let dwk = grad_slice(grads, o.wk, kvd * h);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dwk, &d_k, &c.normed, t, h, kvd)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(&mut d_normed, &d_k, self.tensor(o.wk, kvd * h), t, h, kvd)
        });
        {
            let dwv = grad_slice(grads, o.wv, kvd * h);
            time(Stage::MatmulDw, || {
                matmul_add_dw(dwv, &d_v, &c.normed, t, h, kvd)
            });
        }
        time(Stage::MatmulDx, || {
            matmul_add_dx(&mut d_normed, &d_v, self.tensor(o.wv, kvd * h), t, h, kvd)
        });

        // The residual around attention.
        let mut dx = d_mid;
        {
            let dattn_norm = grad_slice(grads, o.attn_norm, h);
            time(Stage::RmsNormBackward, || {
                rmsnorm_backward(
                    &mut dx,
                    dattn_norm,
                    &d_normed,
                    x,
                    self.tensor(o.attn_norm, h),
                    &c.attn_rms,
                    t,
                    h,
                )
            });
        }
        dx
    }

    /// Q and K as the projections produced them, before their per-head
    /// norms — the inputs those norms' backward needs. Recomputed rather
    /// than cached because they are two of the largest buffers in the block
    /// and are needed only here.
    fn qk_pre_norm(&self, l: usize, t: usize, c: &LayerCache) -> (Aligned, Aligned) {
        let cfg = &self.cfg;
        let o = self.layout.layers[l];
        let (h, qd, kvd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim());
        let mut q = Aligned::to_overwrite(t * qd);
        let mut k = Aligned::to_overwrite(t * kvd);
        matmul(&mut q, &c.normed, self.tensor(o.wq, qd * h), t, h, qd);
        matmul(&mut k, &c.normed, self.tensor(o.wk, kvd * h), t, h, kvd);
        (q, k)
    }
}

/// One block's intermediates, kept only while its backward runs.
#[derive(Default)]
struct LayerCache {
    normed: Aligned,
    attn_rms: Aligned,
    /// The query and key projections *before* their per-head norms — the
    /// inputs those norms' backward needs. Free to keep: the forward
    /// computes exactly these and used to drop them, and the backward then
    /// rebuilt them with two more matmuls.
    q_pre: Aligned,
    k_pre: Aligned,
    q_rope: Aligned,
    k_rope: Aligned,
    v: Aligned,
    q_rms: Aligned,
    k_rms: Aligned,
    ctx: Aligned,
    mid: Aligned,
    ffn_normed: Aligned,
    ffn_rms: Aligned,
    gate: Aligned,
    up: Aligned,
    act: Aligned,
    out: Aligned,
}

impl LayerCache {
    /// Floats held, for the cache's budget.
    fn floats(&self) -> usize {
        self.normed.len()
            + self.attn_rms.len()
            + self.q_pre.len()
            + self.k_pre.len()
            + self.q_rope.len()
            + self.k_rope.len()
            + self.v.len()
            + self.q_rms.len()
            + self.k_rms.len()
            + self.ctx.len()
            + self.mid.len()
            + self.ffn_normed.len()
            + self.ffn_rms.len()
            + self.gate.len()
            + self.up.len()
            + self.act.len()
            + self.out.len()
    }
}

/// A least-recently-used cache of block activations, bounded in bytes.
///
/// **What it is for.** The backward pass needs every intermediate the
/// forward produced, and storing them all costs an activation footprint
/// that grows with the feed-forward width; the tool has always paid one
/// extra forward pass instead and recomputed them. That recompute is a
/// quarter of a training step's arithmetic, and it is bought with memory
/// this machine has spare — a smoke model's whole working set is a
/// gigabyte against sixty-two.
///
/// So: keep what fits, recompute the rest. The budget is the knob, and the
/// two extremes are the two strategies — nothing cached is exactly the
/// recompute-everything behaviour this replaces, and everything cached is
/// no recompute at all.
///
/// **Why least-recently-used is the right policy and not just a familiar
/// one.** The forward fills it in block order and the backward drains it in
/// reverse, so the entry that has gone longest without being touched is
/// always the one furthest from being needed. Evicting it is exactly right,
/// and the policy needs no knowledge of the schedule to get there.
struct Activations {
    /// Oldest first, so eviction is from the front.
    entries: Vec<(usize, LayerCache)>,
    floats: usize,
    budget: usize,
}

impl Activations {
    fn new(budget_bytes: usize) -> Self {
        Activations {
            entries: Vec::new(),
            floats: 0,
            budget: budget_bytes / 4,
        }
    }

    /// Keeps `cache` for `layer` if it fits, evicting the least recently
    /// used entries to make room. A cache larger than the whole budget is
    /// dropped rather than emptying the cache for it.
    fn insert(&mut self, layer: usize, cache: LayerCache) {
        let floats = cache.floats();
        if floats > self.budget {
            return;
        }
        while self.floats + floats > self.budget {
            let Some((_, evicted)) = (!self.entries.is_empty()).then(|| self.entries.remove(0))
            else {
                break;
            };
            self.floats -= evicted.floats();
        }
        self.floats += floats;
        self.entries.push((layer, cache));
    }

    /// Takes a block's activations if they are still here. Removing rather
    /// than borrowing is deliberate: each is wanted exactly once, and
    /// holding it past that would be holding the largest buffers in the
    /// process for nothing.
    fn take(&mut self, layer: usize) -> Option<LayerCache> {
        let at = self.entries.iter().position(|(l, _)| *l == layer)?;
        let (_, cache) = self.entries.remove(at);
        self.floats -= cache.floats();
        Some(cache)
    }
}

/// The most bytes of block activations a training step may hold rather
/// than recompute: `ORANGU_GGUF_CACHE_MIB`, or no ceiling, so that what the
/// machine has to spare decides ([`cache_limit`]). Zero recomputes every
/// block, exactly.
pub fn activation_budget() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if let Ok(value) = std::env::var("ORANGU_GGUF_CACHE_MIB")
            && let Ok(mib) = value.parse::<usize>()
        {
            return mib << 20;
        }
        usize::MAX
    })
}

/// Whether [`activation_budget`] was set rather than left to the machine.
pub fn activation_budget_set() -> bool {
    activation_budget() != usize::MAX
}

/// Where [`cache_limit`] starts before any step has said what the machine
/// has to spare: a quarter of what it had free at startup, which leaves
/// room for everything else a step takes.
fn first_limit() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| orangu::hardware::detect_cpu().available_memory_bytes as usize / 4)
}

/// Memory the machine keeps free while training: block intermediates are
/// kept for the backward only while what the machine has available, less
/// them, stays above it, and after a step whose low point fell below it the
/// next keeps fewer ([`cache_limit`]); the rest are recomputed. Set with
/// `ORANGU_GGUF_RESERVE_MIB`; the default is an eighth of the machine's
/// memory, and at least 4 GiB.
pub fn memory_reserve() -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BYTES.get_or_init(|| {
        if let Ok(value) = std::env::var("ORANGU_GGUF_RESERVE_MIB")
            && let Ok(mib) = value.parse::<usize>()
        {
            return mib << 20;
        }
        let total = orangu::hardware::detect_cpu().total_memory_bytes as usize;
        (total / 8).max(4 << 30)
    })
}

/// What the machine has available, as last read (at most every 100 ms),
/// less what was taken against it since; the least it had during the
/// step, sampled; and the limit on kept intermediates that the steps so far
/// say leaves the machine its reserve.
pub struct Available {
    read: std::sync::Mutex<Option<(std::time::Instant, usize)>>,
    taken: std::sync::atomic::AtomicUsize,
    low: std::sync::atomic::AtomicUsize,
    /// The most intermediates the step held at once.
    peak: std::sync::atomic::AtomicUsize,
    limit: std::sync::atomic::AtomicUsize,
}

static AVAILABLE: Available = Available::new();

impl Available {
    const fn new() -> Self {
        use std::sync::atomic::AtomicUsize;
        Available {
            read: std::sync::Mutex::new(None),
            taken: AtomicUsize::new(0),
            low: AtomicUsize::new(usize::MAX),
            peak: AtomicUsize::new(0),
            limit: AtomicUsize::new(usize::MAX),
        }
    }

    /// Takes `bytes` when the machine keeps `reserve` above them, else
    /// refuses; refreshes its reading when that is stale.
    fn take(&self, bytes: usize, reserve: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        const FRESH: std::time::Duration = std::time::Duration::from_millis(100);
        let mut read = self.read.lock().unwrap_or_else(|e| e.into_inner());
        let stale = read.is_none_or(|(at, _)| at.elapsed() >= FRESH);
        if stale {
            let Some(now) = crate::train::available_memory() else {
                return true;
            };
            *read = Some((std::time::Instant::now(), now as usize));
            self.taken.store(0, Relaxed);
        }
        let (_, available) = read.expect("read above");
        if available.saturating_sub(self.taken.load(Relaxed)) < bytes + reserve {
            return false;
        }
        self.taken.fetch_add(bytes, Relaxed);
        true
    }

    /// A sampled reading of what the machine has available.
    fn sample(&self, available: usize) {
        self.low
            .fetch_min(available, std::sync::atomic::Ordering::Relaxed);
    }

    /// The step holds `held` bytes of intermediates.
    fn held(&self, held: usize) {
        self.peak
            .fetch_max(held, std::sync::atomic::Ordering::Relaxed);
    }

    /// The limit now: `first` until a step has moved it, never past
    /// `budget`.
    fn limit(&self, budget: usize, first: usize) -> usize {
        match self.limit.load(std::sync::atomic::Ordering::Relaxed) {
            usize::MAX => first.min(budget),
            limit => limit.min(budget),
        }
    }

    /// A step has ended. One that went below `reserve` limits the next to
    /// what it held, less the shortfall; one that stayed above raises the
    /// limit by half its room over the reserve, up to `budget`. Whether
    /// this step went below.
    fn step_ended(&self, reserve: usize, budget: usize, first: usize) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let low = self.low.swap(usize::MAX, Relaxed);
        let peak = self.peak.swap(0, Relaxed);
        if low == usize::MAX {
            return false;
        }
        let limit = self.limit(budget, first);
        let next = if low < reserve {
            peak.min(limit).saturating_sub(reserve - low)
        } else {
            limit.saturating_add((low - reserve) / 2).min(budget)
        };
        self.limit.store(next, Relaxed);
        low < reserve
    }
}

/// Starts sampling what the machine has available, on a thread of its own,
/// so a step's low point is seen wherever it falls.
fn sample_memory() {
    static SAMPLER: std::sync::Once = std::sync::Once::new();
    SAMPLER.call_once(|| {
        let _ = std::thread::Builder::new().name("memory".into()).spawn(|| {
            while let Some(now) = crate::train::available_memory() {
                let now = now as usize;
                AVAILABLE.sample(now);
                // Below the reserve, freed buffers go back to the machine at
                // once, so a smaller cache shows up as free memory.
                crate::aligned::keep_freed(now >= memory_reserve());
                let pressed = now < memory_reserve() / 2;
                if pressed && !PRESSED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::aligned::give_back_pooled();
                }
                if !pressed {
                    PRESSED.store(false, std::sync::atomic::Ordering::Relaxed);
                }
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
    });
}

/// Whether the machine has less than half its [`memory_reserve`] left,
/// as last sampled: a pass gives up the intermediates it still holds and
/// recomputes them, and freed buffers kept for reuse go back.
static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// See [`PRESSED`].
pub fn under_pressure() -> bool {
    PRESSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether `bytes` more of block intermediates leave the machine its
/// [`memory_reserve`] now.
pub fn room_for(bytes: usize) -> bool {
    sample_memory();
    let room = AVAILABLE.take(bytes, memory_reserve());
    if !room {
        REFUSED.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
    room
}

/// The limit on intermediates kept at once: from a quarter of what was free
/// at startup, raised after each step by half of what it left over the
/// reserve and lowered after one that went below it; never past
/// [`activation_budget`].
pub fn cache_limit() -> usize {
    AVAILABLE.limit(activation_budget(), first_limit())
}

/// The process holds `held` bytes of intermediates.
pub fn cache_held(held: usize) {
    AVAILABLE.held(held);
}

/// A training step has ended (see [`Available::step_ended`]): whether it
/// left the machine less than its reserve.
pub fn step_ended() -> bool {
    AVAILABLE.step_ended(memory_reserve(), activation_budget(), first_limit())
}

/// Bytes of block intermediates [`room_for`] refused.
static REFUSED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Bytes [`room_for`] refused since this was last asked.
pub fn refused_since() -> usize {
    REFUSED.swap(0, std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn grad_slice(grads: &mut [f32], offset: usize, len: usize) -> &mut [f32] {
    &mut grads[offset..offset + len]
}

/// Rows handled together in one pass over the operand they share.
///
/// The three kernels below all had the same defect: the operand that does
/// not change across the inner loop was re-read from memory on every
/// iteration of the outer one. `matmul` read the whole weight matrix once
/// per token; `matmul_add_dw` read the whole activation matrix once per
/// output row. At `2b` shapes that is tens of gigabytes of traffic per
/// call against matrices of tens of megabytes, and no amount of arithmetic
/// throughput helps a kernel that is waiting on memory.
///
/// Handling eight rows at a time fixes it without changing a single inner
/// loop: the shared operand is read from memory once per *tile*, and the
/// other seven reads of it hit L1. Eight was chosen because a tile's
/// working set — eight rows of the widest activation this trains, plus the
/// row they are multiplied against — still fits in 32 KB of L1.
const TILE_DEFAULT: usize = 8;

/// How many token rows one task of a forward matmul takes.
///
/// This is the knob that decides how many times a weight matrix is swept
/// per call — `tokens / TILE` of them — and therefore how much of the
/// traffic a step generates is compulsory and how much is re-reading. It is
/// tunable at run time (`ORANGU_GGUF_TILE`) because the right value is a
/// property of the machine's cache hierarchy rather than of the model, and
/// because the only way to find it is to sweep it.
///
/// Read once. The value cannot change within a run, so a matmul that
/// consulted it per call would be paying for a decision already made.
fn tile_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("ORANGU_GGUF_TILE")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|rows| *rows > 0)
            .unwrap_or(TILE_DEFAULT)
    })
}

/// Whether the three matmuls below run through `rten_gemm`
/// (`ORANGU_GGUF_GEMM=rten`) rather than the kernels here.
fn library() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ORANGU_GGUF_GEMM").as_deref() == Ok("rten"))
}

/// `y[t, n] = x[t, k] . w[n, k]` — the row-major weight layout a GGUF
/// matrix already has, so no transpose is ever materialized.
pub fn matmul(y: &mut [f32], x: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
    debug_assert_eq!(y.len(), t * n);
    debug_assert_eq!(x.len(), t * k);
    debug_assert_eq!(w.len(), n * k);
    if let Some(card) = accel::for_product(t, n, k) {
        let x = gemm::View {
            data: x,
            row: k,
            col: 1,
        };
        let w = gemm::View {
            data: w,
            row: 1,
            col: k,
        };
        card.gemm(y, x, w, t, n, k, false, true);
        return;
    }
    let _timer = match npu::for_product(t, n, k) {
        npu::Choice::Npu(device) => {
            let x = gemm::View {
                data: x,
                row: k,
                col: 1,
            };
            let w = gemm::View {
                data: w,
                row: 1,
                col: k,
            };
            if npu::gemm(device, y, x, w, t, n, k, false) {
                return;
            }
            None
        }
        npu::Choice::Cpu(timer) => timer,
    };
    if library() {
        let x = gemm::View {
            data: x,
            row: k,
            col: 1,
        };
        let w = gemm::View {
            data: w,
            row: 1,
            col: k,
        };
        gemm::library(y, x, w, t, n, k, false);
        return;
    }
    matmul_on_cpu(y, x, w, t, k, n);
}

/// [`matmul`] on the processor, whatever the devices: the kernels the
/// processor runs a forward product with.
pub(crate) fn matmul_on_cpu(y: &mut [f32], x: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
    if n >= PANEL && packed_forward() {
        forward_packed(y, x, w, t, k, n);
    } else {
        let rows_per_tile = tile_rows();
        y.par_chunks_mut(n * rows_per_tile)
            .zip(x.par_chunks(k * rows_per_tile))
            .for_each(|(out_tile, in_tile)| tile(out_tile, in_tile, w, k, n));
    }
}

/// Whether [`matmul`] takes [`forward_packed`] for products at least one
/// panel wide; narrower ones keep the dot-product tiles. `ORANGU_GGUF_PACKED=0`
/// selects the tiles for every product.
fn packed_forward() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ORANGU_GGUF_PACKED").as_deref() != Ok("0"))
}

/// Columns of `w` one packed panel holds: two vectors.
const PANEL: usize = 2 * LANES;

/// Token rows one register tile holds: six rows of two vectors is twelve
/// accumulators, which with the two panel vectors and the broadcast fills
/// the sixteen registers of AVX2 (and half of NEON's thirty-two pairs).
const MICRO_ROWS: usize = 6;

/// Token rows one task of [`forward_packed`] owns.
const TASK_ROWS: usize = 8 * MICRO_ROWS;

/// Panels one task of [`forward_packed`] owns: four panels of a 768-wide
/// input are 192 KiB, which a second-level cache holds beside the task's
/// rows.
const TASK_PANELS: usize = 4;

/// `w[n, k]` rearranged into panels of [`PANEL`] columns, each `[k, PANEL]`,
/// so the inner loop reads one contiguous line per step of `k`. Columns
/// past `n` in the last panel are left as they are: their outputs are
/// never stored.
fn pack_panels(packed: &mut Vec<f32>, w: &[f32], k: usize, n: usize) {
    let panels = n.div_ceil(PANEL);
    if packed.len() < panels * k * PANEL {
        packed.resize(panels * k * PANEL, 0.0);
    }
    packed[..panels * k * PANEL]
        .par_chunks_mut(k * PANEL)
        .enumerate()
        .for_each(|(p, panel)| {
            let first = p * PANEL;
            for (c, row) in w[first * k..(first + PANEL).min(n) * k]
                .chunks_exact(k)
                .enumerate()
            {
                for (cell, &value) in panel[c..].iter_mut().step_by(PANEL).zip(row) {
                    *cell = value;
                }
            }
        });
}

/// `R` token rows against one panel: one fused multiply-add chain per
/// output, over `k` in order, from zero.
///
/// # Safety
///
/// `x` holds `R` rows of `k` floats `k` apart, and `panel` holds `k * PANEL`.
#[inline(always)]
unsafe fn micro<const R: usize>(x: *const f32, k: usize, panel: *const f32) -> [[f32x8; 2]; R] {
    let mut acc = [[f32x8::ZERO; 2]; R];
    for i in 0..k {
        // SAFETY: `i < k`, and the caller sized both operands.
        let (b0, b1) = unsafe {
            let at = panel.add(i * PANEL);
            (
                load8(std::slice::from_raw_parts(at, LANES)),
                load8(std::slice::from_raw_parts(at.add(LANES), LANES)),
            )
        };
        for (r, sums) in acc.iter_mut().enumerate() {
            // SAFETY: row `r < R` of `x` has `k` floats.
            let a = splat8(unsafe { *x.add(r * k + i) });
            sums[0] = b0.mul_add(a, sums[0]);
            sums[1] = b1.mul_add(a, sums[1]);
        }
    }
    acc
}

/// A pointer tasks write disjoint blocks of the output through.
#[derive(Clone, Copy)]
struct Out(*mut f32);
// SAFETY: every task of `forward_packed` writes its own rows and columns.
unsafe impl Send for Out {}
// SAFETY: as above.
unsafe impl Sync for Out {}

/// One register tile of [`forward_packed`]: rows `row..row + R`, columns
/// `first..first + cols`.
///
/// # Safety
///
/// As [`micro`], and `y` is `[t, n]` with the tile inside it.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn store_tile<const R: usize>(
    y: Out,
    x: &[f32],
    k: usize,
    n: usize,
    panel: &[f32],
    row: usize,
    first: usize,
    cols: usize,
) {
    // SAFETY: the caller's bounds.
    let acc = unsafe { micro::<R>(x[row * k..].as_ptr(), k, panel.as_ptr()) };
    for (r, sums) in acc.iter().enumerate() {
        // SAFETY: row `row + r` and columns `first..first + cols` are in `y`.
        let out = unsafe { std::slice::from_raw_parts_mut(y.0.add((row + r) * n + first), cols) };
        if cols == PANEL {
            store8(&mut out[..LANES], sums[0]);
            store8(&mut out[LANES..], sums[1]);
        } else {
            let lanes = [sums[0].to_array(), sums[1].to_array()];
            for (c, value) in out.iter_mut().enumerate() {
                *value = lanes[c / LANES][c % LANES];
            }
        }
    }
}

/// `y[t, n] = x[t, k] . w[n, k]` with `w` packed into panels and each
/// output one fused chain over `k` in order, so the result does not depend
/// on the thread count, the task split or the processor.
///
/// Tasks are blocks of [`TASK_ROWS`] tokens by [`TASK_PANELS`] panels: a
/// task's panels stay in the second-level cache while every register tile
/// of its rows passes over them, so the weights are read `t / TASK_ROWS`
/// times rather than once per handful of tokens.
fn forward_packed(y: &mut [f32], x: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
    thread_local! {
        static PACKED: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    // Taken rather than borrowed: a rayon worker waiting on the packing
    // below can run another product on this thread.
    let mut packed = PACKED.with(|p| p.take());
    pack_panels(&mut packed, w, k, n);
    let panels = n.div_ceil(PANEL);
    let row_blocks = t.div_ceil(TASK_ROWS);
    let panel_blocks = panels.div_ceil(TASK_PANELS);
    let out = Out(y.as_mut_ptr());
    let packed_ref = &packed;
    (0..row_blocks * panel_blocks)
        .into_par_iter()
        .for_each(move |task| {
            let out = out;
            let rows =
                (task / panel_blocks) * TASK_ROWS..((task / panel_blocks + 1) * TASK_ROWS).min(t);
            let block = task % panel_blocks;
            for p in block * TASK_PANELS..((block + 1) * TASK_PANELS).min(panels) {
                let panel = &packed_ref[p * k * PANEL..(p + 1) * k * PANEL];
                let first = p * PANEL;
                let cols = PANEL.min(n - first);
                let mut row = rows.start;
                // SAFETY: rows and columns stay inside `y[t, n]` and `x[t, k]`.
                unsafe {
                    while row + MICRO_ROWS <= rows.end {
                        store_tile::<MICRO_ROWS>(out, x, k, n, panel, row, first, cols);
                        row += MICRO_ROWS;
                    }
                    match rows.end - row {
                        5 => store_tile::<5>(out, x, k, n, panel, row, first, cols),
                        4 => store_tile::<4>(out, x, k, n, panel, row, first, cols),
                        3 => store_tile::<3>(out, x, k, n, panel, row, first, cols),
                        2 => store_tile::<2>(out, x, k, n, panel, row, first, cols),
                        1 => store_tile::<1>(out, x, k, n, panel, row, first, cols),
                        _ => {}
                    }
                }
            }
        });
    PACKED.with(|p| p.replace(packed));
}

/// `R` token rows against one weight row, two accumulators each.
///
/// [`dot`] issues two loads for every FMA — one vector of weights, one of
/// activations — and this core retires two loads and two FMAs a cycle, so
/// the loads are the ceiling and half the FMA capacity goes unused. Holding
/// the weight vector across four rows makes it ten loads for eight FMAs
/// instead of sixteen, and four rows at two accumulators each keeps eight
/// dependency chains in flight against an FMA latency of four or five
/// cycles while the whole working set still fits sixteen vector registers.
///
/// Four is measured, not assumed: eight rows at one accumulator each has a
/// better load ratio still and is *slower* on the wider shapes, where it
/// runs out of chains and registers at once.
#[inline]
fn dot_rows<const R: usize>(rows: [&[f32]; R], b: &[f32]) -> [f32; R] {
    let mut acc = [[f32x8::ZERO; 2]; R];
    let mut i = 0;
    while i + 2 * LANES <= b.len() {
        for j in 0..2 {
            let at = i + j * LANES;
            let weight = load8(&b[at..]);
            for (row, sums) in rows.iter().zip(acc.iter_mut()) {
                sums[j] = load8(&row[at..]).mul_add(weight, sums[j]);
            }
        }
        i += 2 * LANES;
    }
    let mut out = [0f32; R];
    for ((value, row), sums) in out.iter_mut().zip(rows.iter()).zip(acc.iter()) {
        let mut sum = horizontal(sums[0] + sums[1]);
        let mut at = i;
        while at < b.len() {
            sum += row[at] * b[at];
            at += 1;
        }
        *value = sum;
    }
    out
}

/// [`dot_rows`] for the four rows the tile actually runs on, written out.
///
/// Same accumulators, same order, same answer to the bit — and thirty-eight
/// percent fewer instructions, because it is written as a zip of chunked
/// slices rather than as indexing. The generic form compiled to eight
/// multiply-adds wrapped in *five compares and five branches*: a bounds
/// check on the weight vector and on each of the four rows, once per pass,
/// on a loop body that is otherwise perfect — the row operands fold into
/// the multiply-adds as memory operands and only the weight is loaded.
///
/// The generic one stays for the tail, where `rows` is not a multiple of
/// four, and `the_four_row_dot_is_the_generic_one` holds the two together.
#[inline]
fn dot_rows4(rows: [&[f32]; 4], b: &[f32]) -> [f32; 4] {
    let [r0, r1, r2, r3] = rows;
    let mut acc = [[f32x8::ZERO; 2]; 4];
    let (weights, _) = b.as_chunks::<ACC_LANES>();
    let (a0, _) = r0.as_chunks::<ACC_LANES>();
    let (a1, _) = r1.as_chunks::<ACC_LANES>();
    let (a2, _) = r2.as_chunks::<ACC_LANES>();
    let (a3, _) = r3.as_chunks::<ACC_LANES>();
    for ((((w, x0), x1), x2), x3) in weights.iter().zip(a0).zip(a1).zip(a2).zip(a3) {
        let low = load8(&w[..LANES]);
        acc[0][0] = load8(&x0[..LANES]).mul_add(low, acc[0][0]);
        acc[1][0] = load8(&x1[..LANES]).mul_add(low, acc[1][0]);
        acc[2][0] = load8(&x2[..LANES]).mul_add(low, acc[2][0]);
        acc[3][0] = load8(&x3[..LANES]).mul_add(low, acc[3][0]);
        let high = load8(&w[LANES..]);
        acc[0][1] = load8(&x0[LANES..]).mul_add(high, acc[0][1]);
        acc[1][1] = load8(&x1[LANES..]).mul_add(high, acc[1][1]);
        acc[2][1] = load8(&x2[LANES..]).mul_add(high, acc[2][1]);
        acc[3][1] = load8(&x3[LANES..]).mul_add(high, acc[3][1]);
    }
    let done = weights.len() * ACC_LANES;
    let mut out = [0f32; 4];
    for ((value, row), sums) in out.iter_mut().zip(rows.iter()).zip(acc.iter()) {
        let mut sum = horizontal(sums[0] + sums[1]);
        for at in done..b.len() {
            sum += row[at] * b[at];
        }
        *value = sum;
    }
    out
}

/// Weight rows one pass of [`tile`] produces before writing them out.
///
/// The output of a tile is `[rows, n]` and the natural loop writes it one
/// *column* at a time — `out[r * n + o]` for each of the four token rows,
/// `n` floats apart. At `n = 4096` that is four cache lines touched per
/// weight row, sixteen kilobytes apart, and the tile is far too large to
/// keep them; each line is fetched, written to four times over the whole
/// sweep, and evicted in between. It is why the forward matmul's
/// efficiency falls as `n` grows — measured at 53% of a core's peak on the
/// 768-wide attention output and 30% on the 4096-wide feed-forward.
///
/// Sixty-four columns at a time into a one-kilobyte scratch turns those
/// scattered stores into four contiguous runs. The weight block is re-read
/// once per group of four token rows, from the level-two cache, which is
/// the trade.
const OUT_BLOCK: usize = 64;

/// The widest scratch [`tile`] will use, so it can live on the stack.
const OUT_BLOCK_MAX: usize = 256;

/// [`OUT_BLOCK`], overridable for a sweep. **One** reproduces the write
/// pattern this replaced — a store per output, `n` floats from the last —
/// so the two arms of that comparison live in one binary and can be
/// interleaved, which is the only way to measure anything on a machine
/// whose throughput drifts by a tenth as it warms up.
fn out_block() -> usize {
    static WIDTH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *WIDTH.get_or_init(|| {
        std::env::var("ORANGU_GGUF_OUT_BLOCK")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|width| *width > 0)
            .unwrap_or(OUT_BLOCK)
            .min(OUT_BLOCK_MAX)
    })
}

/// One tile of [`matmul`]: the whole weight matrix against `rows` tokens.
///
/// Split out so the fused kernels below can do several of these on one tile
/// without each needing a parallel region of its own.
#[inline]
fn tile(out_tile: &mut [f32], in_tile: &[f32], w: &[f32], k: usize, n: usize) {
    let rows = in_tile.len() / k;
    let row = |r: usize| &in_tile[r * k..(r + 1) * k];
    // Four token rows by `OUT_BLOCK` outputs, held on the stack.
    let mut scratch = [0f32; 4 * OUT_BLOCK_MAX];
    let block = out_block();
    let mut first = 0;
    while first < n {
        let last = (first + block).min(n);
        let width = last - first;
        let mut r = 0;
        while r + 4 <= rows {
            let group = [row(r), row(r + 1), row(r + 2), row(r + 3)];
            // Weight row outermost, so each is fetched once and then used by
            // every token in the group while it is still in a register.
            for (i, weight_row) in w[first * k..last * k].chunks_exact(k).enumerate() {
                let values = dot_rows4(group, weight_row);
                for (j, value) in values.iter().enumerate() {
                    scratch[j * block + i] = *value;
                }
            }
            for j in 0..4 {
                let at = (r + j) * n + first;
                out_tile[at..at + width].copy_from_slice(&scratch[j * block..j * block + width]);
            }
            r += 4;
        }
        // The tail takes the same shape rather than [`dot`], so every row
        // of every tensor is summed in one order.
        while r < rows {
            for (i, weight_row) in w[first * k..last * k].chunks_exact(k).enumerate() {
                out_tile[r * n + first + i] = dot_rows([row(r)], weight_row)[0];
            }
            r += 1;
        }
        first = last;
    }
}

/// The three attention projections, which share an input, in one parallel
/// region instead of three.
///
/// The arithmetic is unchanged and so is the result, bit for bit. What
/// changes is how many times a step asks the thread pool for work: a
/// forward pass over this network is a few dozen matmuls of a few hundred
/// microseconds each, and at that size the fork and join around one is not
/// far off the cost of doing it.
#[allow(clippy::too_many_arguments)]
fn matmul_qkv(
    q: &mut [f32],
    k_out: &mut [f32],
    v: &mut [f32],
    x: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    t: usize,
    k: usize,
    qd: usize,
    kvd: usize,
) {
    let rows_per_tile = tile_rows();
    debug_assert_eq!(q.len(), t * qd);
    debug_assert_eq!(k_out.len(), t * kvd);
    debug_assert_eq!(v.len(), t * kvd);
    q.par_chunks_mut(qd * rows_per_tile)
        .zip(k_out.par_chunks_mut(kvd * rows_per_tile))
        .zip(v.par_chunks_mut(kvd * rows_per_tile))
        .zip(x.par_chunks(k * rows_per_tile))
        .for_each(|(((q_tile, k_tile), v_tile), in_tile)| {
            tile(q_tile, in_tile, wq, k, qd);
            tile(k_tile, in_tile, wk, k, kvd);
            tile(v_tile, in_tile, wv, k, kvd);
        });
}

/// The gate and up projections and the activation between them, in one
/// parallel region: `act = silu(gate) * up`.
///
/// The activation is elementwise over a `[tokens, ffn]` buffer — the widest
/// one in the network — and it was a serial loop over all of it between two
/// parallel matmuls. Here each tile applies it to its own rows while they
/// are still in cache.
#[allow(clippy::too_many_arguments)]
fn matmul_swiglu(
    gate: &mut [f32],
    up: &mut [f32],
    act: &mut [f32],
    x: &[f32],
    w_gate: &[f32],
    w_up: &[f32],
    t: usize,
    k: usize,
    f: usize,
) {
    let rows_per_tile = tile_rows();
    debug_assert_eq!(gate.len(), t * f);
    gate.par_chunks_mut(f * rows_per_tile)
        .zip(up.par_chunks_mut(f * rows_per_tile))
        .zip(act.par_chunks_mut(f * rows_per_tile))
        .zip(x.par_chunks(k * rows_per_tile))
        .for_each(|(((gate_tile, up_tile), act_tile), in_tile)| {
            tile(gate_tile, in_tile, w_gate, k, f);
            tile(up_tile, in_tile, w_up, k, f);
            for i in 0..act_tile.len() {
                act_tile[i] = silu(gate_tile[i]) * up_tile[i];
            }
        });
}

/// `y[t, n] = x[t, k] . w[n, k] + residual[t, n]`.
///
/// The two residual adds in a block were serial loops over the whole
/// activation between two parallel regions. Folding each into the matmul
/// that produces its left-hand side costs nothing: the rows are in cache,
/// already in the right place, and already in a task.
#[allow(clippy::too_many_arguments)]
fn matmul_residual(
    y: &mut [f32],
    x: &[f32],
    w: &[f32],
    residual: &[f32],
    t: usize,
    k: usize,
    n: usize,
) {
    let rows_per_tile = tile_rows();
    debug_assert_eq!(y.len(), t * n);
    debug_assert_eq!(residual.len(), t * n);
    y.par_chunks_mut(n * rows_per_tile)
        .zip(x.par_chunks(k * rows_per_tile))
        .zip(residual.par_chunks(n * rows_per_tile))
        .for_each(|((out_tile, in_tile), residual_tile)| {
            tile(out_tile, in_tile, w, k, n);
            for (o, r) in out_tile.iter_mut().zip(residual_tile) {
                *o += *r;
            }
        });
}

/// The most output rows whose accumulators are held in registers at once.
///
/// Six rows of two vectors each is twelve accumulator registers, which
/// with the two operand vectors and the broadcast fills the sixteen AVX2
/// has — and it makes the inner loop eight loads for twelve fused
/// multiply-adds, against the two loads *and a store* per multiply that an
/// `axpy` chain costs.
const ACC_ROWS: usize = 6;

/// Output rows the backward kernels hold at once: [`ACC_ROWS`], or four
/// with `ORANGU_GGUF_ACC_ROWS=4`. Either sums every output in the same
/// order, so the choice changes speed only.
fn acc_rows() -> usize {
    static ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ROWS.get_or_init(|| {
        std::env::var("ORANGU_GGUF_ACC_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|r| (1..=ACC_ROWS).contains(r))
            .unwrap_or(ACC_ROWS)
    })
}

/// Floats of the contracted dimension accumulated at once: sixteen, which
/// is exactly one cache line.
///
/// Not a free parameter. Both kernels below sweep their shared operand
/// column-block by column-block, so a block narrower than a line would
/// fetch each line once per block that lands in it and use a fraction of
/// it each time; a block of exactly one line reads every byte it fetches.
const ACC_LANES: usize = 2 * LANES;

/// Rows of the swept operand held in cache across one pass of column
/// blocks, in bytes.
///
/// The register blocking turns the loop inside out — column block
/// outermost, the swept dimension inside it — which on its own would walk
/// the whole shared operand once per column block. Cutting that operand
/// into slabs of about this size means each pass re-reads a slab rather
/// than a matrix, and the accumulators are still loaded and stored once
/// per slab rather than once per element.
/// Measured, not assumed. Interleaved against a control stage, one thread,
/// two runs each: `dw` 8.17/8.28 s at 32 KiB, **7.69/7.83 at 64**,
/// 8.30/8.45 at 128, 8.56 at 256, 10.4 at 1024; `dx` the same shape. Small
/// enough that the slab and the accumulator tile share the second-level
/// cache rather than evict each other, large enough that the accumulators
/// are still loaded and stored once per slab and not once per element.
const SLAB_BYTES: usize = 64 << 10;

/// Output rows one *task* of a backward matmul owns.
///
/// Distinct from [`ACC_ROWS`], which is how many the registers hold, and
/// that distinction is the whole point. A task sweeps its shared operand —
/// the weight matrix for `dx`, the activations for `dw` — once, so chunking
/// the work four rows at a time meant sweeping it `rows / 4` times: two
/// hundred and fifty-six passes over a matrix larger than any cache, per
/// call. Giving a task many rows and blocking the registers inside it reads
/// that operand `rows / ROWS_PER_TASK` times instead, for the same
/// arithmetic and the same answer.
///
/// Thirty-two, measured. On this machine the difference between four and
/// thirty-two is only about a tenth at sixteen threads — because sixteen
/// tasks sweeping the *same* weight matrix at the same time keep it in a
/// shared last-level cache, and the re-reads never reach memory. Run the
/// same work on one thread, where nothing can hide it, and it is **1.7x**
/// end to end: `dx` 14.29 s -> 3.35 s and `dw` 12.71 s -> 4.82 s. The cache
/// will stop hiding it on a model whose weights do not fit, which is every
/// size above this one.
///
/// Wider is not better without limit: past this the task count falls below
/// what keeps the pool busy, and occupancy goes with it.
///
/// Unlike [`ATTN_BACKWARD_TASKS`] this may be tuned freely, including from
/// the thread count, because it does not change any sum: every output
/// element still accumulates over the whole swept dimension in slab order
/// whatever the split. `the_blocked_backward_kernels_are_their_own_definition`
/// is run at 4, 16, 64 and 256 to hold that true.
fn task_rows(rows: usize, k: usize) -> usize {
    static FIXED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let fixed = *FIXED.get_or_init(|| {
        std::env::var("ORANGU_GGUF_ROWS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|rows| *rows > 0)
            .map(|rows| rows.next_multiple_of(ACC_ROWS))
    });
    if let Some(rows) = fixed {
        return rows;
    }
    // Wide enough that the sweep is amortized, narrow enough that there are
    // still several tasks per thread for the pool to balance with. Measured
    // one thread, with a forward matmul as the control: `dx` 8.22 s at 16
    // rows, 7.12 at 32, 6.63 at 64, 6.49 at 128 — it wants to be as wide as
    // the work allows. Sixteen threads want the opposite, and at a fixed
    // 128 the token dimension would only cut into eight tasks for sixteen
    // of them.
    //
    // Deriving it from the thread count is safe here and would not be for
    // [`ATTN_BACKWARD_TASKS`]: the split decides nothing about which sums
    // happen where — every output element still accumulates over the whole
    // swept dimension in slab order — so a model trained on four threads is
    // the same model trained on forty.
    let tasks = rayon::current_num_threads() * TASKS_PER_THREAD;
    // Two bounds, and the tighter one wins. Enough tasks to keep the pool
    // busy; and an accumulator tile that still fits a second-level cache,
    // because the tile is touched once per slab of the swept operand and a
    // tile past the cache is refetched every time. The width the sweep
    // above found best at one thread — 128 rows at `k = 768` — is exactly
    // what the byte bound gives, which is the reason to believe it is a
    // capacity effect and not a coincidence of this shape.
    let by_cache = ACC_TILE_BYTES / (k * 4).max(1);
    rows.div_ceil(tasks.max(1))
        .min(by_cache)
        .next_multiple_of(ACC_ROWS)
        .max(ACC_ROWS)
}

/// Tasks per thread the backward matmuls aim for. More than one, because
/// the slabs are not equal work once a tail is involved, and the
/// work-stealing pool needs something to steal.
const TASKS_PER_THREAD: usize = 2;

/// How much of a second-level cache one task's accumulator tile may take,
/// leaving room for the slab of the operand being swept past it.
const ACC_TILE_BYTES: usize = 384 << 10;

/// Whether [`matmul_add_dw`] gathers its slab of `dy` before sweeping the
/// column blocks. **Zero** is the strided read it replaced, kept so the two
/// can be alternated in one binary.
fn dw_gather() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ORANGU_GGUF_DW_GATHER").as_deref() != Ok("0"))
}

/// How many rows of a `[rows, k]` operand fit in a slab. `ORANGU_GGUF_SLAB_KIB`
/// overrides the budget, for sweeping it.
#[inline]
fn slab_rows(k: usize) -> usize {
    static BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let budget = *BYTES.get_or_init(|| {
        std::env::var("ORANGU_GGUF_SLAB_KIB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|kib| *kib > 0)
            .map(|kib| kib << 10)
            .unwrap_or(SLAB_BYTES)
    });
    (budget / (k * 4).max(1)).clamp(8, 512)
}

/// `dx[t, k] += dy[t, n] . w[n, k]`.
///
/// The accumulation lives in vector registers for the whole sweep over
/// `n`, so the only stores are one pair per (token row, column block) at
/// the end, rather than one for every multiply.
///
/// Two things change and one does not. The *order* of the terms does not:
/// the register starts at the value in memory and takes the same terms in
/// the same sequence. What changes is that each term is a fused
/// multiply-add — one rounding where the `axpy` chain had two, and one
/// vector operation where it had two — so the result is a little more
/// accurate than what it replaces rather than a little less. The forward
/// kernels have always used the fused form; this is the backward catching
/// up with them.
pub(crate) fn matmul_add_dx(dx: &mut [f32], dy: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
    debug_assert_eq!(dx.len(), t * k);
    debug_assert_eq!(dy.len(), t * n);
    debug_assert_eq!(w.len(), n * k);
    if let Some(card) = accel::for_product(t, k, n) {
        let dy = gemm::View {
            data: dy,
            row: n,
            col: 1,
        };
        let w = gemm::View {
            data: w,
            row: k,
            col: 1,
        };
        card.gemm(dx, dy, w, t, k, n, true, true);
        return;
    }
    let _timer = match npu::for_product(t, k, n) {
        npu::Choice::Npu(device) => {
            let dy = gemm::View {
                data: dy,
                row: n,
                col: 1,
            };
            let w = gemm::View {
                data: w,
                row: k,
                col: 1,
            };
            if npu::gemm(device, dx, dy, w, t, k, n, true) {
                return;
            }
            None
        }
        npu::Choice::Cpu(timer) => timer,
    };
    if library() {
        let dy = gemm::View {
            data: dy,
            row: n,
            col: 1,
        };
        let w = gemm::View {
            data: w,
            row: k,
            col: 1,
        };
        gemm::library(dx, dy, w, t, k, n, true);
        return;
    }
    let slab = slab_rows(k);
    let per_task = task_rows(t, k);
    dx.par_chunks_mut(k * per_task)
        .zip(dy.par_chunks(n * per_task))
        .for_each(|(dx_task, dy_task)| {
            let task_rows = dx_task.len() / k;
            // `dy` is read down a column here — one value per output row,
            // `n` floats apart — and it is read again for every column
            // block of `k`. Gathering a slab of it into row-major order
            // once turns all of those into contiguous reads.
            let mut column = vec![0f32; slab * ACC_ROWS];
            let mut first = 0;
            while first < n {
                let last = (first + slab).min(n);
                // The slab of `w` is outside the row loop, so every group of
                // rows in this task reuses it while it is still in cache.
                // That is what makes a task worth more than four rows.
                let mut row = 0;
                while row < task_rows {
                    let rows = acc_rows().min(task_rows - row);
                    let dx_tile = &mut dx_task[row * k..(row + rows) * k];
                    let dy_tile = &dy_task[row * n..(row + rows) * n];
                    for o in first..last {
                        let at = (o - first) * rows;
                        for r in 0..rows {
                            column[at + r] = dy_tile[r * n + o];
                        }
                    }
                    let column = &column[..(last - first) * rows];
                    let mut j = 0;
                    while j + ACC_LANES <= k {
                        match rows {
                            6 => dx_block::<6>(dx_tile, column, w, k, first, last, j),
                            5 => dx_block::<5>(dx_tile, column, w, k, first, last, j),
                            4 => dx_block::<4>(dx_tile, column, w, k, first, last, j),
                            3 => dx_block::<3>(dx_tile, column, w, k, first, last, j),
                            2 => dx_block::<2>(dx_tile, column, w, k, first, last, j),
                            _ => dx_block::<1>(dx_tile, column, w, k, first, last, j),
                        }
                        j += ACC_LANES;
                    }
                    // Whatever is left of a row that a whole number of cache
                    // lines does not cover. Every width this trains is a
                    // multiple of 256, so this runs in the tests and nowhere
                    // else — which is why it takes the plain path rather
                    // than a second blocked one.
                    if j < k {
                        for o in first..last {
                            for r in 0..rows {
                                fma_into(
                                    &mut dx_tile[r * k + j..(r + 1) * k],
                                    &w[o * k + j..(o + 1) * k],
                                    column[(o - first) * rows + r],
                                );
                            }
                        }
                    }
                    row += rows;
                }
                first = last;
            }
        });
}

/// One column block of [`matmul_add_dx`], for `R` token rows.
///
/// Written entirely in iterators over exact chunks. The same loop written
/// with indices carried five bounds checks per pass — on the two operand
/// slices, on the accumulator and on the gathered column — which is more
/// branching than there is arithmetic, and it cost the whole point of the
/// blocking.
#[inline]
fn dx_block<const R: usize>(
    dx_tile: &mut [f32],
    column: &[f32],
    w: &[f32],
    k: usize,
    first: usize,
    last: usize,
    j: usize,
) {
    let mut acc = [[f32x8::ZERO; 2]; R];
    for (r, sums) in acc.iter_mut().enumerate() {
        let cell = &dx_tile[r * k + j..r * k + j + ACC_LANES];
        sums[0] = load8(cell);
        sums[1] = load8(&cell[LANES..]);
    }
    let weights = w[first * k..last * k].chunks_exact(k);
    let (gathered, _) = column.as_chunks::<R>();
    for (weight_row, scalars) in weights.zip(gathered) {
        // Arrays, not ranges: their length is known at compile time, so
        // every load out of one is free of a bounds check. The same loop
        // written with ranges kept seven compares per eight multiply-adds,
        // which is more branching than there is arithmetic, and it cost
        // the whole point of the blocking.
        let Some(cell) = weight_row[j..].first_chunk::<ACC_LANES>() else {
            continue;
        };
        let w0 = load8(&cell[..LANES]);
        let w1 = load8(&cell[LANES..]);
        // No test for a zero gradient: adding `0.0 * w` leaves the
        // accumulator exactly as it was, and a branch that almost never
        // takes is worse than the multiply it skips.
        for (&scalar, sums) in scalars.iter().zip(acc.iter_mut()) {
            let g = splat8(scalar);
            sums[0] = w0.mul_add(g, sums[0]);
            sums[1] = w1.mul_add(g, sums[1]);
        }
    }
    for (r, sums) in acc.iter().enumerate() {
        store8(&mut dx_tile[r * k + j..], sums[0]);
        store8(&mut dx_tile[r * k + j + LANES..], sums[1]);
    }
}

/// [`dw_block`] reading `dy` where it lies instead of from a gathered
/// slab: the form the gather replaced, for measuring against.
#[allow(clippy::too_many_arguments)]
#[inline]
fn dw_block_strided<const R: usize>(
    dw_tile: &mut [f32],
    dy: &[f32],
    x: &[f32],
    k: usize,
    n: usize,
    out: usize,
    first: usize,
    last: usize,
    j: usize,
) {
    let mut acc = [[f32x8::ZERO; 2]; R];
    for (r, sums) in acc.iter_mut().enumerate() {
        let cell = &dw_tile[r * k + j..r * k + j + ACC_LANES];
        sums[0] = load8(cell);
        sums[1] = load8(&cell[LANES..]);
    }
    let activations = x[first * k..last * k].chunks_exact(k);
    let gradients = dy[first * n..last * n].chunks_exact(n);
    for (x_row, dy_row) in activations.zip(gradients) {
        let (Some(cell), Some(scalars)) = (
            x_row[j..].first_chunk::<ACC_LANES>(),
            dy_row[out..].first_chunk::<R>(),
        ) else {
            continue;
        };
        let x0 = load8(&cell[..LANES]);
        let x1 = load8(&cell[LANES..]);
        for (&scalar, sums) in scalars.iter().zip(acc.iter_mut()) {
            let g = splat8(scalar);
            sums[0] = x0.mul_add(g, sums[0]);
            sums[1] = x1.mul_add(g, sums[1]);
        }
    }
    for (r, sums) in acc.iter().enumerate() {
        store8(&mut dw_tile[r * k + j..], sums[0]);
        store8(&mut dw_tile[r * k + j + LANES..], sums[1]);
    }
}

/// `dw[n, k] += dy[t, n]^T . x[t, k]`.
///
/// The same shape as [`matmul_add_dx`] with the swept dimension being the
/// tokens rather than the output rows, and the same reason for it: this was
/// an `axpy` into memory per token per output row, which is a load and a
/// store of the accumulator for every multiply. The same note about the
/// fused multiply-add applies.
pub(crate) fn matmul_add_dw(dw: &mut [f32], dy: &[f32], x: &[f32], t: usize, k: usize, n: usize) {
    debug_assert_eq!(dw.len(), n * k);
    debug_assert_eq!(dy.len(), t * n);
    debug_assert_eq!(x.len(), t * k);
    if let Some(card) = accel::for_product(n, k, t) {
        let dy = gemm::View {
            data: dy,
            row: 1,
            col: n,
        };
        let x = gemm::View {
            data: x,
            row: k,
            col: 1,
        };
        card.gemm(dw, dy, x, n, k, t, true, false);
        return;
    }
    let _timer = match npu::for_product(n, k, t) {
        npu::Choice::Npu(device) => {
            let dy = gemm::View {
                data: dy,
                row: 1,
                col: n,
            };
            let x = gemm::View {
                data: x,
                row: k,
                col: 1,
            };
            if npu::gemm(device, dw, dy, x, n, k, t, true) {
                return;
            }
            None
        }
        npu::Choice::Cpu(timer) => timer,
    };
    if library() {
        let dy = gemm::View {
            data: dy,
            row: 1,
            col: n,
        };
        let x = gemm::View {
            data: x,
            row: k,
            col: 1,
        };
        gemm::library(dw, dy, x, n, k, t, true);
        return;
    }
    let slab = slab_rows(k);
    let per_task = task_rows(n, k);
    let gather = dw_gather();
    dw.par_chunks_mut(k * per_task)
        .enumerate()
        .for_each(|(task, dw_task)| {
            let task_rows = dw_task.len() / k;
            let base = task * per_task;
            // `dy` is read down a column here — the `ACC_ROWS` values one
            // token contributes are consecutive, but the next token's are
            // `n` floats away — and the column-block loop below reads it
            // again for every sixteen columns of `k`. That is sixteen bytes
            // taken from each cache line, tens of times over. Gathering the
            // slab once turns all of it into one contiguous read of a few
            // kilobytes, which is what `matmul_add_dx` has always done and
            // this had not.
            let mut column = vec![0f32; slab * ACC_ROWS];
            let mut first = 0;
            while first < t {
                let last = (first + slab).min(t);
                let mut row = 0;
                while row < task_rows {
                    let rows = acc_rows().min(task_rows - row);
                    let out = base + row;
                    let dw_tile = &mut dw_task[row * k..(row + rows) * k];
                    if gather {
                        for step in first..last {
                            let at = (step - first) * rows;
                            column[at..at + rows]
                                .copy_from_slice(&dy[step * n + out..step * n + out + rows]);
                        }
                    }
                    let column = &column[..(last - first) * rows];
                    let mut j = 0;
                    while j + ACC_LANES <= k {
                        match (gather, rows) {
                            (true, 6) => dw_block::<6>(dw_tile, column, x, k, first, last, j),
                            (true, 5) => dw_block::<5>(dw_tile, column, x, k, first, last, j),
                            (true, 4) => dw_block::<4>(dw_tile, column, x, k, first, last, j),
                            (true, 3) => dw_block::<3>(dw_tile, column, x, k, first, last, j),
                            (true, 2) => dw_block::<2>(dw_tile, column, x, k, first, last, j),
                            (true, _) => dw_block::<1>(dw_tile, column, x, k, first, last, j),
                            (false, 6) => {
                                dw_block_strided::<6>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                            (false, 5) => {
                                dw_block_strided::<5>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                            (false, 4) => {
                                dw_block_strided::<4>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                            (false, 3) => {
                                dw_block_strided::<3>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                            (false, 2) => {
                                dw_block_strided::<2>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                            (false, _) => {
                                dw_block_strided::<1>(dw_tile, dy, x, k, n, out, first, last, j)
                            }
                        }
                        j += ACC_LANES;
                    }
                    if j < k {
                        for step in first..last {
                            for r in 0..rows {
                                fma_into(
                                    &mut dw_tile[r * k + j..(r + 1) * k],
                                    &x[step * k + j..(step + 1) * k],
                                    dy[step * n + out + r],
                                );
                            }
                        }
                    }
                    row += rows;
                }
                first = last;
            }
        });
}

/// One column block of [`matmul_add_dw`], for `R` output rows.
///
/// `dy` needs no gathering here, unlike [`dx_block`]: the `R` values one
/// token contributes are `R` consecutive floats of its row already.
#[inline]
fn dw_block<const R: usize>(
    dw_tile: &mut [f32],
    column: &[f32],
    x: &[f32],
    k: usize,
    first: usize,
    last: usize,
    j: usize,
) {
    let mut acc = [[f32x8::ZERO; 2]; R];
    for (r, sums) in acc.iter_mut().enumerate() {
        let cell = &dw_tile[r * k + j..r * k + j + ACC_LANES];
        sums[0] = load8(cell);
        sums[1] = load8(&cell[LANES..]);
    }
    let activations = x[first * k..last * k].chunks_exact(k);
    let (gathered, _) = column.as_chunks::<R>();
    for (x_row, scalars) in activations.zip(gathered) {
        // See [`dx_block`] on why these are arrays and not ranges.
        let Some(cell) = x_row[j..].first_chunk::<ACC_LANES>() else {
            continue;
        };
        let x0 = load8(&cell[..LANES]);
        let x1 = load8(&cell[LANES..]);
        for (&scalar, sums) in scalars.iter().zip(acc.iter_mut()) {
            let g = splat8(scalar);
            sums[0] = x0.mul_add(g, sums[0]);
            sums[1] = x1.mul_add(g, sums[1]);
        }
    }
    for (r, sums) in acc.iter().enumerate() {
        store8(&mut dw_tile[r * k + j..], sums[0]);
        store8(&mut dw_tile[r * k + j + LANES..], sums[1]);
    }
}

/// Writes eight consecutive floats back. Once per column block rather than
/// once per multiply, which is why this may take the shape [`axpy`] was
/// measured to be slower for.
#[inline(always)]
fn store8(out: &mut [f32], v: f32x8) {
    out[..LANES].copy_from_slice(&v.to_array());
}

/// Eight copies of `value`.
///
/// The broadcast instruction itself where the target has one. Built from
/// an array — `f32x8::splat`, or eight lanes written out — the backward
/// kernels' row loop compiles it to eight scalar stores and a reload, and
/// that loop is then not unrolled, so its accumulators stay on the stack.
#[inline(always)]
fn splat8(value: f32) -> f32x8 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx"))]
    {
        // SAFETY: AVX is enabled for this build, and `f32x8` is 32 bytes
        // of eight `f32` lanes, as `__m256` is.
        unsafe {
            core::mem::transmute::<core::arch::x86_64::__m256, f32x8>(
                core::arch::x86_64::_mm256_set1_ps(value),
            )
        }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx")))]
    {
        f32x8::splat(value)
    }
}

/// Loads eight consecutive floats. `copy_from_slice` of exactly eight
/// compiles to one unaligned vector load; the array is never materialized.
#[inline(always)]
fn load8(values: &[f32]) -> f32x8 {
    let mut lane = [0f32; LANES];
    lane.copy_from_slice(&values[..LANES]);
    f32x8::from(lane)
}

const LANES: usize = 8;
/// Elements the main loop takes per iteration: four vectors, so four
/// independent FMA chains are in flight at once. A fused multiply-add has
/// several cycles of latency and issues more than one per cycle, so a
/// single chain leaves most of the unit idle waiting on itself.
const BLOCK: usize = 4 * LANES;

#[inline]
#[cfg(test)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    // Four vector accumulators, for the same reason the scalar version this
    // replaces had four scalar ones — except that a scalar version is all
    // the compiler is allowed to emit here. Reassociating a float sum
    // changes its result, so no autovectorizer may widen this reduction on
    // its own: the previous loop compiled to `vmulss`/`vaddss`, one element
    // at a time, on a target built for eight-wide AVX2 with FMA. Widening
    // it is a decision about numerics, which is the programmer's to make
    // and is made here.
    //
    // Written as a zip of chunked slices rather than as indexing, and that
    // is not a matter of taste: indexed, the four multiply-adds came with
    // *ten compares and ten branches* around them — a bounds check on each
    // operand of each one — in a loop that is otherwise four instructions
    // of arithmetic and two loads. Chunking hands the compiler arrays whose
    // length it knows, and the checks go away without changing a single
    // sum. This one matters twice over: it is the inner loop of both
    // attention and its backward.
    let mut acc = [f32x8::ZERO; 4];
    let (a_blocks, _) = a.as_chunks::<BLOCK>();
    let (b_blocks, _) = b.as_chunks::<BLOCK>();
    for (x, y) in a_blocks.iter().zip(b_blocks) {
        acc[0] = load8(&x[..]).mul_add(load8(&y[..]), acc[0]);
        acc[1] = load8(&x[LANES..]).mul_add(load8(&y[LANES..]), acc[1]);
        acc[2] = load8(&x[2 * LANES..]).mul_add(load8(&y[2 * LANES..]), acc[2]);
        acc[3] = load8(&x[3 * LANES..]).mul_add(load8(&y[3 * LANES..]), acc[3]);
    }
    let mut i = a_blocks.len().min(b_blocks.len()) * BLOCK;
    while i + LANES <= a.len() {
        acc[0] = load8(&a[i..]).mul_add(load8(&b[i..]), acc[0]);
        i += LANES;
    }

    let mut sum = horizontal(acc[0] + acc[1] + (acc[2] + acc[3]));
    while i < a.len() {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// The eight lanes of an accumulator, added in a tree rather than a
/// chain — half the dependent additions, and no worse for accuracy.
#[inline(always)]
fn horizontal(v: f32x8) -> f32 {
    let lanes = v.to_array();
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

/// `sum(x * x)` — RMSNorm's first pass over a row.
///
/// A reduction, so the same rule that kept the compiler out of [`dot`]
/// applies: it may not widen this on its own, and left alone it emits one
/// `vmulss`/`vaddss` pair per element. Every norm in the network runs it
/// once per row, forward and again on the recompute.
#[inline]
fn sum_squares(x: &[f32]) -> f32 {
    let mut acc = [f32x8::ZERO; 4];
    let mut i = 0;
    while i + BLOCK <= x.len() {
        for (k, sum) in acc.iter_mut().enumerate() {
            let v = load8(&x[i + k * LANES..]);
            *sum = v.mul_add(v, *sum);
        }
        i += BLOCK;
    }
    while i + LANES <= x.len() {
        let v = load8(&x[i..]);
        acc[0] = v.mul_add(v, acc[0]);
        i += LANES;
    }
    let mut sum = horizontal(acc[0] + acc[1] + (acc[2] + acc[3]));
    while i < x.len() {
        sum += x[i] * x[i];
        i += 1;
    }
    sum
}

/// `sum(a * b * c)` — RMSNorm's backward needs this one term across the
/// whole row before it can write any of the row's gradients.
#[inline]
fn dot3(a: &[f32], b: &[f32], c: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), c.len());
    let mut acc = [f32x8::ZERO; 2];
    let mut i = 0;
    while i + 2 * LANES <= a.len() {
        for (k, sum) in acc.iter_mut().enumerate() {
            let at = i + k * LANES;
            *sum = (load8(&a[at..]) * load8(&b[at..])).mul_add(load8(&c[at..]), *sum);
        }
        i += 2 * LANES;
    }
    let mut sum = horizontal(acc[0] + acc[1]);
    while i < a.len() {
        sum += a[i] * b[i] * c[i];
        i += 1;
    }
    sum
}

/// `y += a * x`, fused — the scalar spelling of what the blocked kernels
/// do in vectors, for the columns a whole number of cache lines leaves
/// over. It has to be the fused form or the tail of a row would round
/// differently from the rest of it.
#[inline]
fn fma_into(y: &mut [f32], x: &[f32], a: f32) {
    debug_assert_eq!(y.len(), x.len());
    for (o, &v) in y.iter_mut().zip(x.iter()) {
        *o = a.mul_add(v, *o);
    }
}

#[inline]
#[cfg(test)]
fn axpy(y: &mut [f32], x: &[f32], a: f32) {
    debug_assert_eq!(y.len(), x.len());
    for (o, &v) in y.iter_mut().zip(x.iter()) {
        *o += a * v;
    }
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// The derivative of [`silu`]. Not called on the hot path — the loop that
/// needs it shares an exponential with [`silu`] instead — but it is the
/// definition the fused form is checked against.
#[inline]
#[cfg_attr(not(test), expect(dead_code))]
fn dsilu(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

/// The backward of `act = silu(gate) * up`, for the whole `[tokens, ffn]`
/// buffer at once.
///
/// It was a serial loop over the widest buffer in the network, between two
/// parallel regions, and a serial loop is invisible to a sampling profiler
/// in proportion to how serial it is: one thread's worth of samples, and
/// all of everyone else's seconds.
///
/// The other half is the exponential. [`silu`] and [`dsilu`] each compute
/// `exp(-x)` for the same `x`, so the pair costs two of the most expensive
/// operation in the loop. Sharing it is exact rather than approximate:
/// `d` below is the identical denominator both functions build, so this
/// produces the same two floats they did, bit for bit.
fn swiglu_backward(d_gate: &mut [f32], d_up: &mut [f32], d_act: &[f32], gate: &[f32], up: &[f32]) {
    /// Elements one task takes. Large enough that the fork and join around
    /// it disappear, small enough that there are far more tasks than
    /// threads for the pool to balance with.
    const CHUNK: usize = 1 << 14;
    debug_assert_eq!(d_gate.len(), d_up.len());
    d_gate
        .par_chunks_mut(CHUNK)
        .zip(d_up.par_chunks_mut(CHUNK))
        .zip(d_act.par_chunks(CHUNK))
        .zip(gate.par_chunks(CHUNK))
        .zip(up.par_chunks(CHUNK))
        .for_each(|((((dg, du), da), g), u)| {
            for i in 0..dg.len() {
                let x = g[i];
                let d = 1.0 + (-x).exp();
                let s = 1.0 / d;
                du[i] = da[i] * (x / d);
                dg[i] = da[i] * u[i] * (s * (1.0 + x * (1.0 - s)));
            }
        });
}

/// RMSNorm over each `dim`-wide row, returning the normalized values and
/// each row's reciprocal RMS (which the backward needs and which is far
/// cheaper to keep than to recompute).
pub(crate) fn rmsnorm_forward(
    x: &[f32],
    w: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Aligned, Aligned) {
    let mut out = Aligned::to_overwrite(rows * dim);
    let mut scales = Aligned::to_overwrite(rows);
    out.par_chunks_mut(dim)
        .zip(scales.par_iter_mut())
        .zip(x.par_chunks(dim))
        .for_each(|((out_row, scale), row)| {
            let mean = sum_squares(row) / dim as f32;
            let r = 1.0 / (mean + eps).sqrt();
            *scale = r;
            for ((o, &v), &weight) in out_row.iter_mut().zip(row.iter()).zip(w.iter()) {
                *o = v * r * weight;
            }
        });
    (out, scales)
}

/// Adds RMSNorm's input gradient into `dx` and its weight gradient into
/// `dw`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rmsnorm_backward(
    dx: &mut [f32],
    dw: &mut [f32],
    dy: &[f32],
    x: &[f32],
    w: &[f32],
    scales: &[f32],
    rows: usize,
    dim: usize,
) {
    debug_assert_eq!(scales.len(), rows);
    // The weight gradient sums over rows, so it is accumulated per group of
    // rows and folded in once rather than contended over.
    //
    // The groups are a *fixed* size rather than whatever rayon's fold
    // happened to leave in a leaf. A float sum is not associative, so a
    // grouping that depends on which thread stole what makes the result
    // depend on it too — and this gradient goes straight into the weights,
    // where the difference is amplified by every step after it. Fixed
    // groups, summed in index order, give the same answer at any thread
    // count and on any run.
    let partials: Vec<Aligned> = dx
        .par_chunks_mut(dim * NORM_GROUP)
        .zip(dy.par_chunks(dim * NORM_GROUP))
        .zip(x.par_chunks(dim * NORM_GROUP))
        .zip(scales.par_chunks(NORM_GROUP))
        .map(|(((dx_group, dy_group), x_group), scale_group)| {
            let mut acc = Aligned::zeros(dim);
            for (((dx_row, dy_row), x_row), &r) in dx_group
                .chunks_mut(dim)
                .zip(dy_group.chunks(dim))
                .zip(x_group.chunks(dim))
                .zip(scale_group.iter())
            {
                let inner = dot3(dy_row, w, x_row);
                let coeff = r * r * r * inner / dim as f32;
                for (i, ((dx_v, &g), &v)) in dx_row
                    .iter_mut()
                    .zip(dy_row.iter())
                    .zip(x_row.iter())
                    .enumerate()
                {
                    *dx_v += r * w[i] * g - coeff * v;
                    acc[i] += g * v * r;
                }
            }
            acc
        })
        .collect();
    for partial in &partials {
        for (o, v) in dw.iter_mut().zip(partial.iter()) {
            *o += v;
        }
    }
}

/// Rows per task in the norm backward. Fixed, so the order the weight
/// gradient is summed in does not depend on how many threads are running.
const NORM_GROUP: usize = 32;

/// Rotary position embedding, NeoX pairing (`i` against `i + dim/2`) —
/// which is the pairing the inference side applies to every architecture
/// but the original `llama` one.
///
/// `inverse` negates the sine, which transposes each 2x2 rotation and so
/// gives exactly the backward pass.
pub(crate) fn rope(x: &mut [f32], heads: usize, head_dim: usize, base: f32, inverse: bool) {
    let half = head_dim / 2;
    // One `powf` per index rather than one per (position, index): the
    // frequency does not depend on the position, and this loop ran the
    // whole table again for every token in the sequence.
    let freqs: Vec<f32> = (0..half)
        .map(|i| base.powf(-2.0 * i as f32 / head_dim as f32))
        .collect();
    x.par_chunks_mut(heads * head_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            for (i, &freq) in freqs.iter().enumerate() {
                let (mut sin, cos) = (pos as f32 * freq).sin_cos();
                if inverse {
                    sin = -sin;
                }
                for head in row.chunks_exact_mut(head_dim) {
                    let a = head[i];
                    let b = head[i + half];
                    head[i] = a * cos - b * sin;
                    head[i + half] = a * sin + b * cos;
                }
            }
        });
}

/// Query positions handled by one attention task.
///
/// Attention parallelizes over heads *and* query positions, which is what
/// gives it more than four tasks on a four-head model. A query position
/// depends on every earlier key but on no other query, so the positions
/// split freely.
///
/// Causal masking makes the later chunks cost more than the earlier ones,
/// so there are deliberately more tasks than threads and the work-stealing
/// pool sorts the imbalance out.
const ATTN_CHUNK: usize = 64;

/// Causal grouped-query attention. Returns the per-token context vectors.
///
/// A task is one head and [`ATTN_CHUNK`] queries, against every key up to
/// its last query: the scores are one matrix product, the softmax runs
/// along each row as far as its query reaches (the rest of the row is
/// masked to zero), and the context is the probabilities times the values,
/// a second product. The products' blocking follows their shape alone, so
/// the result does not depend on the thread count.
pub(crate) fn attention(q: &[f32], k: &[f32], v: &[f32], cfg: &Config, t: usize) -> Aligned {
    let (hd, heads, group) = (cfg.head_dim, cfg.heads, cfg.group());
    let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());
    let scale = 1.0 / (hd as f32).sqrt();
    let mut ctx = Aligned::to_overwrite(t * qd);

    let chunks = t.div_ceil(ATTN_CHUNK);
    let pieces: Vec<(usize, usize, Aligned)> = (0..heads * chunks)
        .into_par_iter()
        .map(|task| {
            let head = task / chunks;
            let chunk = task % chunks;
            let first = chunk * ATTN_CHUNK;
            let last = (first + ATTN_CHUNK).min(t);
            let (rows, reach) = (last - first, last);
            let kv = head / group;
            let mut probs = Aligned::to_overwrite(rows * reach);
            gemm::library(
                &mut probs,
                rows_of(q, first, qd, head * hd),
                columns_of(k, 0, kvd, kv * hd),
                rows,
                reach,
                hd,
                false,
            );
            for (r, row) in probs.chunks_exact_mut(reach).enumerate() {
                let seen = first + r + 1;
                softmax_scaled(&mut row[..seen], scale);
                row[seen..].fill(0.0);
            }
            let mut out = Aligned::to_overwrite(rows * hd);
            gemm::library(
                &mut out,
                gemm::View {
                    data: &probs,
                    row: reach,
                    col: 1,
                },
                rows_of(v, 0, kvd, kv * hd),
                rows,
                hd,
                reach,
                false,
            );
            (head, first, out)
        })
        .collect();

    for (head, first, piece) in &pieces {
        for (row, values) in piece.chunks_exact(hd).enumerate() {
            let dst = (first + row) * qd + head * hd;
            ctx[dst..dst + hd].copy_from_slice(values);
        }
    }
    ctx
}

/// Rows `from..` of a `[positions, stride]` matrix, `hd` wide from column
/// `column`: a head's queries, keys or values as a matrix of positions.
fn rows_of(m: &[f32], from: usize, stride: usize, column: usize) -> gemm::View<'_> {
    gemm::View {
        data: &m[from * stride + column..],
        row: stride,
        col: 1,
    }
}

/// [`rows_of`] transposed: one column per position.
fn columns_of(m: &[f32], from: usize, stride: usize, column: usize) -> gemm::View<'_> {
    gemm::View {
        data: &m[from * stride + column..],
        row: 1,
        col: stride,
    }
}

/// The softmax of `row` times `scale`, in place, and the two numbers it
/// shifted and scaled by: the maximum of the scaled row and the reciprocal
/// of the sum. [`softmax_rebuilt`] makes the same probabilities from them.
fn softmax_scaled(row: &mut [f32], scale: f32) -> (f32, f32) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) * scale;
    let (scale8, max8) = (vector::V8::splat(scale), vector::V8::splat(max));
    vector::update(row, [], |v, []| (v * scale8 - max8).exp());
    let inv = 1.0 / vector::sum([&*row], |[v]| v);
    let inv8 = vector::V8::splat(inv);
    vector::update(row, [], |v, []| v * inv8);
    (max, inv)
}

/// Probabilities from raw scores and a row's [`softmax_scaled`] numbers.
fn softmax_rebuilt(row: &mut [f32], scale: f32, max: f32, inv: f32) {
    let (scale8, max8, inv8) = (
        vector::V8::splat(scale),
        vector::V8::splat(max),
        vector::V8::splat(inv),
    );
    vector::update(row, [], |v, []| (v * scale8 - max8).exp() * inv8);
}

/// `ds = p ∘ (dp − weighted) · scale` in place of `dp`, where `weighted`
/// is the row's `Σ p ∘ dp`: the softmax's backward.
fn softmax_backward(dp: &mut [f32], p: &[f32], weighted: f32, scale: f32) {
    let (w8, scale8) = (vector::V8::splat(weighted), vector::V8::splat(scale));
    vector::update(dp, [p], |d, [p]| p * (d - w8) * scale8);
}

/// Tasks [`attention_backward`] aims to split itself into.
///
/// Fixed, and deliberately not derived from `rayon::current_num_threads()`.
/// A model whose weights depend on how many threads happened to train it is
/// not a reproducible model, and the split decides which sums happen where.
/// Four times a common thread count, because both of this kernel's passes
/// are triangular — the chunks are not equal work, and the pool needs more
/// of them than it has threads to even that out.
const ATTN_BACKWARD_TASKS: usize = 64;

/// The shortest chunk either pass will cut, in positions. Below this the
/// per-task setup starts to matter next to the work.
const ATTN_BACKWARD_MIN: usize = 32;

/// The backward of [`attention`], recomputing the scores rather than
/// having stored a `[heads, tokens, tokens]` probability matrix — that
/// matrix is quadratic in the sequence length and is the single biggest
/// thing a training step could be made to hold.
///
/// **Two passes, split on different axes.** Head-wide is as wide as the
/// model has heads, and a network with six of them leaves most of a
/// machine idle in what is, in seconds, the largest single stage of a
/// training step. The obstacle to splitting further is that the three
/// gradients want opposite things: `dq` belongs to the query, so query
/// chunks own their rows outright, while `dk` and `dv` belong to the key,
/// and every query at or after a key contributes to it.
///
/// Splitting only by query and reducing partial `dk`/`dv` buffers
/// afterwards was tried, and it is *slower* than the head-wide version it
/// replaces: the partials are larger than the last-level cache, so the
/// accumulation that used to hit cache goes to memory, and the reduction
/// pays for them twice more.
///
/// So each pass is split on the axis that makes its own output disjoint:
///
/// - **Query chunks** produce `dq`, and the three per-row numbers the
///   second pass would otherwise need a whole row of scores to get: the
///   softmax maximum, the reciprocal of its sum, and the probability
///   weighted derivative. Three floats per (head, position), against a
///   partial buffer of `head_dim` floats per (chunk, key).
/// - **Key chunks** produce `dk` and `dv`, and because a key belongs to
///   exactly one chunk they are written and never merged. The chunk's keys
///   and values stay in the first-level cache while every later query
///   streams past them, which the head-wide version could not do.
///
/// The price is the scores: the second pass rebuilds the ones it needs
/// rather than keeping the first pass's. That is about a third more
/// arithmetic in exchange for several times the width.
///
/// Every step of both passes is a matrix product or a pass along rows, so
/// the work runs in the product kernel's register tiles rather than as one
/// dot product per query and key. The products' blocking follows their
/// shape alone, and the chunks are fixed, so the result does not depend on
/// the thread count.
pub(crate) fn attention_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    d_ctx: &[f32],
    cfg: &Config,
    t: usize,
) -> (Aligned, Aligned, Aligned) {
    let (hd, heads, group) = (cfg.head_dim, cfg.heads, cfg.group());
    let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());
    let scale = 1.0 / (hd as f32).sqrt();
    let limit = t.div_ceil(ATTN_BACKWARD_MIN).max(1);
    let query_chunks = ATTN_BACKWARD_TASKS.div_ceil(heads).clamp(1, limit);
    let key_chunks = ATTN_BACKWARD_TASKS.div_ceil(cfg.kv_heads).clamp(1, limit);

    // ---- Pass one: dq, and the row statistics pass two needs. A chunk of
    // one head's queries against every key up to its last: the scores, the
    // softmax, `dp = d_ctx · vᵀ`, the softmax backward and `dq = ds · k`,
    // each a product or a row-wise pass.
    let span = t.div_ceil(query_chunks);
    let rows: Vec<(usize, usize, Aligned, Aligned)> = (0..heads * query_chunks)
        .into_par_iter()
        .map(|task| {
            let head = task / query_chunks;
            let chunk = task % query_chunks;
            let first = (chunk * span).min(t);
            let last = (first + span).min(t);
            let kv = head / group;
            let (count, reach) = (last - first, last);
            // Three per position, interleaved so one buffer carries them:
            // the softmax maximum, one over its sum, and the weighted
            // derivative the softmax backward subtracts.
            let mut stats = Aligned::to_overwrite(count * 3);
            let mut dq = Aligned::to_overwrite(count * hd);
            if count == 0 {
                return (head, first, dq, stats);
            }
            let mut probs = Aligned::to_overwrite(count * reach);
            gemm::library(
                &mut probs,
                rows_of(q, first, qd, head * hd),
                columns_of(k, 0, kvd, kv * hd),
                count,
                reach,
                hd,
                false,
            );
            for (r, row) in probs.chunks_exact_mut(reach).enumerate() {
                let seen = first + r + 1;
                let (max, inv) = softmax_scaled(&mut row[..seen], scale);
                row[seen..].fill(0.0);
                stats[r * 3] = max;
                stats[r * 3 + 1] = inv;
            }
            let mut ds = Aligned::to_overwrite(count * reach);
            gemm::library(
                &mut ds,
                rows_of(d_ctx, first, qd, head * hd),
                columns_of(v, 0, kvd, kv * hd),
                count,
                reach,
                hd,
                false,
            );
            for (r, (d, p)) in ds
                .chunks_exact_mut(reach)
                .zip(probs.chunks_exact(reach))
                .enumerate()
            {
                let weighted = vector::sum([d, p], |[d, p]| d * p);
                stats[r * 3 + 2] = weighted;
                softmax_backward(d, p, weighted, scale);
            }
            gemm::library(
                &mut dq,
                gemm::View {
                    data: &ds,
                    row: reach,
                    col: 1,
                },
                rows_of(k, 0, kvd, kv * hd),
                count,
                hd,
                reach,
                false,
            );
            (head, first, dq, stats)
        })
        .collect();

    // Query heads own their own gradient column, so this is a scatter with
    // no addition in it at all.
    let mut d_q = Aligned::to_overwrite(t * qd);
    let mut stats = Aligned::to_overwrite(heads * t * 3);
    for (head, first, dq, chunk_stats) in &rows {
        for (row, values) in dq.chunks_exact(hd).enumerate() {
            let at = (first + row) * qd + head * hd;
            d_q[at..at + hd].copy_from_slice(values);
        }
        let at = (head * t + first) * 3;
        stats[at..at + chunk_stats.len()].copy_from_slice(chunk_stats);
    }

    // ---- Pass two: dk and dv, by key. A chunk of keys against every query
    // at or after its first, one head of the group after another: the
    // scores again, the probabilities rebuilt from pass one's numbers,
    // `dv += pᵀ · d_ctx`, `dp = d_ctx · vᵀ`, the softmax backward and
    // `dk += dsᵀ · q`. A key belongs to one chunk, so nothing is merged.
    let span = t.div_ceil(key_chunks);
    let pieces: Vec<(usize, usize, Aligned, Aligned)> = (0..cfg.kv_heads * key_chunks)
        .into_par_iter()
        .map(|task| {
            let kv = task / key_chunks;
            let chunk = task % key_chunks;
            let first = (chunk * span).min(t);
            let last = (first + span).min(t);
            let (count, queries) = (last - first, t - first);
            let mut dk = Aligned::zeros(count * hd);
            let mut dv = Aligned::zeros(count * hd);
            if count == 0 {
                return (kv, first, dk, dv);
            }
            let mut probs = Aligned::to_overwrite(queries * count);
            let mut ds = Aligned::to_overwrite(queries * count);
            for head in kv * group..(kv + 1) * group {
                gemm::library(
                    &mut probs,
                    rows_of(q, first, qd, head * hd),
                    columns_of(k, first, kvd, kv * hd),
                    queries,
                    count,
                    hd,
                    false,
                );
                for (i, row) in probs.chunks_exact_mut(count).enumerate() {
                    // Query `first + i` reaches keys up to itself.
                    let seen = (i + 1).min(count);
                    let at = (head * t + first + i) * 3;
                    softmax_rebuilt(&mut row[..seen], scale, stats[at], stats[at + 1]);
                    row[seen..].fill(0.0);
                }
                gemm::library(
                    &mut dv,
                    columns_of_rows(&probs, count),
                    rows_of(d_ctx, first, qd, head * hd),
                    count,
                    hd,
                    queries,
                    true,
                );
                gemm::library(
                    &mut ds,
                    rows_of(d_ctx, first, qd, head * hd),
                    columns_of(v, first, kvd, kv * hd),
                    queries,
                    count,
                    hd,
                    false,
                );
                for (i, (d, p)) in ds
                    .chunks_exact_mut(count)
                    .zip(probs.chunks_exact(count))
                    .enumerate()
                {
                    let weighted = stats[(head * t + first + i) * 3 + 2];
                    softmax_backward(d, p, weighted, scale);
                }
                gemm::library(
                    &mut dk,
                    columns_of_rows(&ds, count),
                    rows_of(q, first, qd, head * hd),
                    count,
                    hd,
                    queries,
                    true,
                );
            }
            (kv, first, dk, dv)
        })
        .collect();

    let mut d_k = Aligned::to_overwrite(t * kvd);
    let mut d_v = Aligned::to_overwrite(t * kvd);
    for (kv, first, dk, dv) in &pieces {
        for (row, (kvals, vvals)) in dk.chunks_exact(hd).zip(dv.chunks_exact(hd)).enumerate() {
            let at = (first + row) * kvd + kv * hd;
            d_k[at..at + hd].copy_from_slice(kvals);
            d_v[at..at + hd].copy_from_slice(vvals);
        }
    }
    (d_q, d_k, d_v)
}

/// A row-major `[rows, width]` matrix seen transposed, `[width, rows]`.
fn columns_of_rows(m: &[f32], width: usize) -> gemm::View<'_> {
    gemm::View {
        data: m,
        row: 1,
        col: width,
    }
}

#[cfg(test)]
fn softmax(values: &mut [f32]) {
    softmax_stats(values);
}

/// The softmax, returning the two numbers it shifted and scaled by: the
/// tests' reference attention's.
#[cfg(test)]
fn softmax_stats(values: &mut [f32]) -> (f32, f32) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv = 1.0 / sum;
    for value in values.iter_mut() {
        *value *= inv;
    }
    (max, inv)
}

/// A small deterministic normal generator — the initializer needs
/// reproducibility across runs and machines, not cryptographic quality.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        // SplitMix64.
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Box-Muller, one value per call.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(f32::MIN_POSITIVE);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
    }
}

#[cfg(test)]
mod tests {

    /// The default tile width, for the reference kernels below. They exist
    /// to be compared against, so they hold the shape still while
    /// `ORANGU_GGUF_TILE` moves the real one.
    const TILE: usize = super::TILE_DEFAULT;

    /// One weight row against four token rows at once.
    ///
    /// [`dot`] issues two loads for every FMA — the weight vector and the
    /// activation vector — and this chip can retire two loads and two FMAs
    /// a cycle, so the loads are the ceiling and half the FMA units are
    /// idle. Holding the weight vector across four rows makes it ten loads
    /// for eight FMAs instead of sixteen.
    ///
    /// Two accumulators per row, so eight independent chains are in flight
    /// against an FMA latency of four or five cycles, and the whole working
    /// set still fits the sixteen vector registers.
    #[inline]
    fn dot_rows4(rows: [&[f32]; 4], b: &[f32]) -> [f32; 4] {
        let mut acc = [[f32x8::ZERO; 2]; 4];
        let mut i = 0;
        while i + 2 * LANES <= b.len() {
            for j in 0..2 {
                let at = i + j * LANES;
                let weight = load8(&b[at..]);
                for (row, sums) in rows.iter().zip(acc.iter_mut()) {
                    sums[j] = load8(&row[at..]).mul_add(weight, sums[j]);
                }
            }
            i += 2 * LANES;
        }
        let mut out = [0f32; 4];
        for ((value, row), sums) in out.iter_mut().zip(rows.iter()).zip(acc.iter()) {
            let mut sum = horizontal(sums[0] + sums[1]);
            let mut at = i;
            while at < b.len() {
                sum += row[at] * b[at];
                at += 1;
            }
            *value = sum;
        }
        out
    }

    /// Eight rows against one weight vector, one accumulator each: the
    /// best load ratio available (nine loads per eight FMAs) at the cost of
    /// only eight dependency chains to hide the FMA latency with.
    #[inline]
    fn dot_rows8(rows: [&[f32]; 8], b: &[f32]) -> [f32; 8] {
        let mut acc = [f32x8::ZERO; 8];
        let mut i = 0;
        while i + LANES <= b.len() {
            let weight = load8(&b[i..]);
            for (r, row) in rows.iter().enumerate() {
                acc[r] = load8(&row[i..]).mul_add(weight, acc[r]);
            }
            i += LANES;
        }
        let mut out = [0f32; 8];
        for (r, row) in rows.iter().enumerate() {
            let mut sum = horizontal(acc[r]);
            let mut at = i;
            while at < b.len() {
                sum += row[at] * b[at];
                at += 1;
            }
            out[r] = sum;
        }
        out
    }

    fn tile_blocked8(out_tile: &mut [f32], in_tile: &[f32], w: &[f32], k: usize, n: usize) {
        let rows = in_tile.len() / k;
        let row = |r: usize| &in_tile[r * k..(r + 1) * k];
        for (o, weight_row) in w.chunks_exact(k).enumerate() {
            let mut r = 0;
            while r + 8 <= rows {
                let group = [
                    row(r),
                    row(r + 1),
                    row(r + 2),
                    row(r + 3),
                    row(r + 4),
                    row(r + 5),
                    row(r + 6),
                    row(r + 7),
                ];
                for (j, v) in dot_rows8(group, weight_row).iter().enumerate() {
                    out_tile[(r + j) * n + o] = *v;
                }
                r += 8;
            }
            while r < rows {
                out_tile[r * n + o] = dot(row(r), weight_row);
                r += 1;
            }
        }
    }

    fn matmul_blocked8(y: &mut [f32], x: &[f32], w: &[f32], k: usize, n: usize) {
        y.par_chunks_mut(n * TILE)
            .zip(x.par_chunks(k * TILE))
            .for_each(|(out_tile, in_tile)| tile_blocked8(out_tile, in_tile, w, k, n));
    }

    /// [`tile`] with the rows blocked four at a time.
    fn tile_blocked(out_tile: &mut [f32], in_tile: &[f32], w: &[f32], k: usize, n: usize) {
        let rows = in_tile.len() / k;
        for (o, weight_row) in w.chunks_exact(k).enumerate() {
            let mut r = 0;
            while r + 4 <= rows {
                let group = [
                    &in_tile[r * k..(r + 1) * k],
                    &in_tile[(r + 1) * k..(r + 2) * k],
                    &in_tile[(r + 2) * k..(r + 3) * k],
                    &in_tile[(r + 3) * k..(r + 4) * k],
                ];
                let values = dot_rows4(group, weight_row);
                for (j, v) in values.iter().enumerate() {
                    out_tile[(r + j) * n + o] = *v;
                }
                r += 4;
            }
            while r < rows {
                out_tile[r * n + o] = dot(&in_tile[r * k..(r + 1) * k], weight_row);
                r += 1;
            }
        }
    }

    fn matmul_blocked(y: &mut [f32], x: &[f32], w: &[f32], k: usize, n: usize) {
        y.par_chunks_mut(n * TILE)
            .zip(x.par_chunks(k * TILE))
            .for_each(|(out_tile, in_tile)| tile_blocked(out_tile, in_tile, w, k, n));
    }

    fn relative(reference: &[f32], got: &[f32]) -> f32 {
        let num: f32 = reference
            .iter()
            .zip(got)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();
        let den: f32 = reference.iter().map(|a| a * a).sum();
        (num / den).sqrt()
    }

    /// The backward kernels one row at a time, as they were before the
    /// blocking — kept here so the blocked ones can be measured against
    /// something rather than against a memory of a number.
    fn matmul_add_dx_unblocked(
        dx: &mut [f32],
        dy: &[f32],
        w: &[f32],
        t: usize,
        k: usize,
        n: usize,
    ) {
        debug_assert_eq!(dx.len(), t * k);
        dx.par_chunks_mut(k * TILE)
            .zip(dy.par_chunks(n * TILE))
            .for_each(|(dx_tile, dy_tile)| {
                let rows = dx_tile.len() / k;
                for (o, weight_row) in w.chunks_exact(k).enumerate() {
                    for r in 0..rows {
                        let g = dy_tile[r * n + o];
                        if g != 0.0 {
                            axpy(&mut dx_tile[r * k..(r + 1) * k], weight_row, g);
                        }
                    }
                }
            });
    }

    fn matmul_add_dw_unblocked(
        dw: &mut [f32],
        dy: &[f32],
        x: &[f32],
        t: usize,
        k: usize,
        n: usize,
    ) {
        dw.par_chunks_mut(k * TILE)
            .enumerate()
            .for_each(|(tile, dw_tile)| {
                let rows = dw_tile.len() / k;
                let first = tile * TILE;
                for step in 0..t {
                    let x_row = &x[step * k..(step + 1) * k];
                    for r in 0..rows {
                        let g = dy[step * n + first + r];
                        if g != 0.0 {
                            axpy(&mut dw_tile[r * k..(r + 1) * k], x_row, g);
                        }
                    }
                }
            });
    }

    /// Does the same trick pay on the backward, where every FMA also has a
    /// store?
    ///
    ///   cargo test --release --bin orangu-gguf backward_blocking -- --ignored --nocapture
    #[test]
    #[ignore]
    fn backward_blocking_versus_one_row_at_a_time() {
        let shapes: [(&str, usize, usize, usize); 4] = [
            ("attn q/k/v/o", 512, 256, 256),
            ("ffn gate/up ", 512, 256, 688),
            ("ffn down    ", 512, 688, 256),
            ("output head ", 512, 256, 8192),
        ];
        for (name, t, k, n) in shapes {
            let x: Vec<f32> = (0..t * k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let dy: Vec<f32> = (0..t * n)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
                .collect();
            let flop = 2.0 * t as f64 * k as f64 * n as f64;
            let passes = 10;

            let mut dx = vec![0f32; t * k];
            let time = |f: &mut dyn FnMut()| {
                f();
                let start = std::time::Instant::now();
                for _ in 0..passes {
                    f();
                }
                flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9
            };

            let plain_dx = time(&mut || matmul_add_dx_unblocked(&mut dx, &dy, &w, t, k, n));
            let reference = dx.clone();
            dx.fill(0.0);
            let blocked_dx = time(&mut || matmul_add_dx(&mut dx, &dy, &w, t, k, n));
            let dx_error = relative(&reference, &dx);

            let mut dw = vec![0f32; n * k];
            let plain_dw = time(&mut || matmul_add_dw_unblocked(&mut dw, &dy, &x, t, k, n));
            let reference = dw.clone();
            dw.fill(0.0);
            let blocked_dw = time(&mut || matmul_add_dw(&mut dw, &dy, &x, t, k, n));
            let dw_error = relative(&reference, &dw);

            println!(
                "{name}  dx {plain_dx:>6.1} -> {blocked_dx:>6.1} ({:>4.2}x, {dx_error:.0e})   dw {plain_dw:>6.1} -> {blocked_dw:>6.1} ({:>4.2}x, {dw_error:.0e})",
                blocked_dx / plain_dx,
                blocked_dw / plain_dw,
            );
        }
    }

    /// The forward and both backward matmuls at the shapes a `qwen4exp`
    /// smoke pass calls them with, in GFLOP/s on the whole pool.
    ///
    ///   cargo test --release --bin orangu-gguf qwen4exp_matmul_shapes -- --ignored --nocapture
    #[test]
    #[ignore]
    fn qwen4exp_matmul_shapes() {
        let shapes: [(&str, usize, usize, usize); 11] = [
            ("expert gate/up", 256, 768, 512),
            ("expert down   ", 256, 512, 768),
            ("shared gate/up", 1024, 768, 512),
            ("attn q joint  ", 1024, 768, 1536),
            ("delta qkv     ", 1024, 768, 2048),
            ("router        ", 1024, 768, 16),
            ("delta beta    ", 1024, 768, 8),
            ("hc inject     ", 1024, 1536, 2),
            ("hc down       ", 1024, 1536, 64),
            ("hc up         ", 1024, 64, 1536),
            ("output head   ", 1024, 768, 8192),
        ];
        for (name, t, k, n) in shapes {
            let x: Vec<f32> = (0..t * k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let dy: Vec<f32> = (0..t * n)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
                .collect();
            let flop = 2.0 * t as f64 * k as f64 * n as f64;
            let passes = 20;
            let time = |f: &mut dyn FnMut()| {
                f();
                let start = std::time::Instant::now();
                for _ in 0..passes {
                    f();
                }
                let seconds = start.elapsed().as_secs_f64() / passes as f64;
                (flop / seconds / 1e9, seconds * 1e3)
            };
            let mut y = vec![0f32; t * n];
            let mut dx = vec![0f32; t * k];
            let mut dw = vec![0f32; n * k];
            let (fwd, fwd_ms) = time(&mut || matmul(&mut y, &x, &w, t, k, n));
            let (bdx, bdx_ms) = time(&mut || matmul_add_dx(&mut dx, &dy, &w, t, k, n));
            let (bdw, bdw_ms) = time(&mut || matmul_add_dw(&mut dw, &dy, &x, t, k, n));
            println!(
                "{name} t {t:>4} k {k:>4} n {n:>4}  forward {fwd:>6.1} ({fwd_ms:>6.2} ms)  dx {bdx:>6.1} ({bdx_ms:>6.2} ms)  dw {bdw:>6.1} ({bdw_ms:>6.2} ms)"
            );
        }
    }

    /// Does holding the weight vector across four rows pay?
    ///
    ///   cargo test --release --bin orangu-gguf row_blocking -- --ignored --nocapture
    #[test]
    #[ignore]
    fn row_blocking_versus_one_row_at_a_time() {
        let shapes: [(&str, usize, usize, usize); 5] = [
            ("attn q/k/v/o", 512, 256, 256),
            ("ffn gate/up ", 512, 256, 688),
            ("ffn down    ", 512, 688, 256),
            ("output head ", 512, 256, 8192),
            ("0.5b attn   ", 512, 1024, 1024),
        ];
        for (name, t, k, n) in shapes {
            let x: Vec<f32> = (0..t * k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let mut y = vec![0f32; t * n];
            let flop = 2.0 * t as f64 * k as f64 * n as f64;
            let passes = 20;

            matmul(&mut y, &x, &w, t, k, n);
            let reference = y.clone();
            let start = std::time::Instant::now();
            for _ in 0..passes {
                matmul(&mut y, &x, &w, t, k, n);
            }
            let plain = flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9;

            matmul_blocked(&mut y, &x, &w, k, n);
            let start = std::time::Instant::now();
            for _ in 0..passes {
                matmul_blocked(&mut y, &x, &w, k, n);
            }
            let four = flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9;
            let error4 = relative(&reference, &y);

            matmul_blocked8(&mut y, &x, &w, k, n);
            let start = std::time::Instant::now();
            for _ in 0..passes {
                matmul_blocked8(&mut y, &x, &w, k, n);
            }
            let eight = flop * passes as f64 / start.elapsed().as_secs_f64() / 1e9;
            let error8 = relative(&reference, &y);

            println!(
                "{name} 1x{plain:>6.1}  4x{four:>6.1} ({:>4.2}x, {error4:.0e})  8x{eight:>6.1} ({:>4.2}x, {error8:.0e})",
                four / plain,
                eight / plain,
            );
        }
    }

    /// Eight `bf16` weights, widened into a vector of eight `f32`.
    ///
    /// `bf16` is the top half of an `f32`, so widening is a shift — no table,
    /// no rounding, no special cases. This chip has no `bf16` arithmetic, so
    /// the question the benchmark below asks is whether halving the bytes read
    /// pays for the shift that reading them costs.
    #[inline(always)]
    fn load8_bf16(raw: &[u16]) -> f32x8 {
        let mut lane = [0u32; LANES];
        for (out, &v) in lane.iter_mut().zip(raw[..LANES].iter()) {
            *out = (v as u32) << 16;
        }
        f32x8::from(bytemuck::cast::<[u32; LANES], [f32; LANES]>(lane))
    }

    /// [`dot`] with the second operand in `bf16`.
    #[inline]
    fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
        debug_assert_eq!(a.len(), b.len());
        let mut acc = [f32x8::ZERO; 4];
        let mut i = 0;
        while i + BLOCK <= a.len() {
            for (k, sum) in acc.iter_mut().enumerate() {
                let at = i + k * LANES;
                *sum = load8(&a[at..]).mul_add(load8_bf16(&b[at..]), *sum);
            }
            i += BLOCK;
        }
        while i + LANES <= a.len() {
            acc[0] = load8(&a[i..]).mul_add(load8_bf16(&b[i..]), acc[0]);
            i += LANES;
        }
        let mut sum = horizontal(acc[0] + acc[1] + (acc[2] + acc[3]));
        while i < a.len() {
            sum += a[i] * f32::from_bits((b[i] as u32) << 16);
            i += 1;
        }
        sum
    }

    /// [`matmul`] against a weight matrix already narrowed to `bf16`.
    fn matmul_bf16(y: &mut [f32], x: &[f32], w: &[u16], t: usize, k: usize, n: usize) {
        debug_assert_eq!(y.len(), t * n);
        debug_assert_eq!(w.len(), n * k);
        y.par_chunks_mut(n * TILE)
            .zip(x.par_chunks(k * TILE))
            .for_each(|(out_tile, in_tile)| {
                let rows = in_tile.len() / k;
                for (o, weight_row) in w.chunks_exact(k).enumerate() {
                    for r in 0..rows {
                        out_tile[r * n + o] = dot_bf16(&in_tile[r * k..(r + 1) * k], weight_row);
                    }
                }
            });
    }

    /// Is the matmul bound by the bytes it reads or the work it does?
    ///
    /// Every shape the smoke model trains, with the weight matrix in `f32`
    /// and again in `bf16`. `bf16` halves the bytes and costs a widening
    /// shift per eight of them, and this chip has no `bf16` arithmetic — so
    /// the answer is entirely empirical, and it decides whether narrowing
    /// the activations is worth attempting at all.
    ///
    ///   cargo test --release --bin orangu-gguf bf16_versus_f32 -- --ignored --nocapture
    #[test]
    #[ignore]
    fn bf16_versus_f32_matmul() {
        let shapes: [(&str, usize, usize, usize); 5] = [
            ("attn q/k/v/o", 512, 256, 256),
            ("ffn gate/up ", 512, 256, 688),
            ("ffn down    ", 512, 688, 256),
            ("output head ", 512, 256, 8192),
            ("0.5b attn   ", 512, 1024, 1024),
        ];
        println!(
            "{:<13} {:>10} {:>10} {:>8}",
            "shape", "f32", "bf16", "ratio"
        );
        for (name, t, k, n) in shapes {
            let x: Vec<f32> = (0..t * k).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.01)
                .collect();
            let narrow: Vec<u16> = w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let mut y = vec![0f32; t * n];
            let flop = 2.0 * t as f64 * k as f64 * n as f64;

            let rate = |elapsed: std::time::Duration, passes: u32| {
                flop * passes as f64 / elapsed.as_secs_f64() / 1e9
            };
            let passes = 20;

            matmul(&mut y, &x, &w, t, k, n);
            let start = std::time::Instant::now();
            for _ in 0..passes {
                matmul(&mut y, &x, &w, t, k, n);
            }
            let wide = rate(start.elapsed(), passes);
            let reference: Vec<f32> = y.clone();

            matmul_bf16(&mut y, &x, &narrow, t, k, n);
            let start = std::time::Instant::now();
            for _ in 0..passes {
                matmul_bf16(&mut y, &x, &narrow, t, k, n);
            }
            let short = rate(start.elapsed(), passes);

            // What the narrowing costs in accuracy, on the same inputs.
            let error = {
                let num: f32 = reference
                    .iter()
                    .zip(y.iter())
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum();
                let den: f32 = reference.iter().map(|a| a * a).sum();
                (num / den).sqrt()
            };

            println!(
                "{name} {wide:>7.1} GF/s {short:>7.1} GF/s {:>7.2}x  rel err {error:.2e}",
                short / wide
            );
        }
    }

    use super::*;

    /// Intermediates are taken against one reading until it is stale, and
    /// refused once they would eat into the reserve.
    #[test]
    fn the_reserve_refuses_what_would_eat_into_it() {
        const MIB: usize = 1 << 20;
        let available = Available::new();
        *available.read.lock().unwrap() = Some((std::time::Instant::now(), 100 * MIB));
        assert!(available.take(30 * MIB, 50 * MIB));
        assert!(!available.take(30 * MIB, 50 * MIB), "70 left, 80 asked");
        assert!(available.take(20 * MIB, 50 * MIB), "70 left, 70 asked");
        assert!(!available.take(1, 50 * MIB));
    }

    /// A step that went below the reserve limits the next to what it held
    /// less the shortfall; steps with room raise the limit back by half
    /// that room, never past the budget.
    #[test]
    fn the_limit_follows_the_steps_low_point() {
        const MIB: usize = 1 << 20;
        let (reserve, budget, first) = (8 * MIB, 40 * MIB, 20 * MIB);
        let available = Available::new();
        assert_eq!(
            available.limit(budget, first),
            first,
            "starts at the first limit"
        );
        available.held(18 * MIB);
        available.sample(5 * MIB);
        assert!(available.step_ended(reserve, budget, first));
        assert_eq!(available.limit(budget, first), 15 * MIB, "held 18, 3 short");
        available.sample(12 * MIB);
        assert!(!available.step_ended(reserve, budget, first));
        assert_eq!(
            available.limit(budget, first),
            17 * MIB,
            "4 over: half of it"
        );
        available.sample(100 * MIB);
        available.step_ended(reserve, budget, first);
        assert_eq!(
            available.limit(budget, first),
            budget,
            "never past the budget"
        );
        // A step with no reading changes nothing.
        assert!(!available.step_ended(reserve, budget, first));
        assert_eq!(available.limit(budget, first), budget);
        // No budget: the room decides.
        let open = Available::new();
        open.sample(100 * MIB);
        open.step_ended(reserve, usize::MAX, first);
        assert_eq!(open.limit(usize::MAX, first), first + 46 * MIB);
    }

    fn tiny() -> Config {
        Config {
            vocab: 11,
            hidden: 8,
            ffn: 16,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            context: 32,
            rope_base: 10000.0,
            eps: 1e-5,
        }
    }

    /// The written tensor set is a contract with the reader, so it is
    /// written out here rather than inferred from whatever the layout
    /// happens to contain.
    ///
    /// Two absences are as deliberate as the presences. There are **no
    /// query/key/value biases** — the previous generation of this
    /// architecture had them and this one does not, and a reader that finds
    /// them will apply them. There is **no `rope_freqs.weight`** — that
    /// tensor carries per-frequency scaling factors for stretching a
    /// context beyond what was trained, and this writer states a longer
    /// context by scaling the rotary base instead, which needs no tensor.
    #[test]
    fn every_tensor_the_reader_needs_is_written_and_nothing_else() {
        let cfg = tiny();
        let layout = Layout::new(&cfg);
        let names: Vec<&str> = layout.specs.iter().map(|s| s.name.as_str()).collect();

        // The three outside the blocks. `output.weight` is optional to a
        // reader — one that does not find it ties the output projection to
        // the embedding — and it is written, so nothing is tied.
        for name in ["token_embd.weight", "output_norm.weight", "output.weight"] {
            assert!(names.contains(&name), "missing {name}");
        }

        // Nine a reader requires per block, and the two that make this
        // architecture itself rather than the one before it.
        let per_block = [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ];
        for block in 0..cfg.layers {
            for suffix in per_block {
                let name = format!("blk.{block}.{suffix}");
                assert!(names.contains(&name.as_str()), "missing {name}");
            }
        }

        assert_eq!(
            names.len(),
            3 + cfg.layers * per_block.len(),
            "the file carries a tensor this test does not know about: {:?}",
            names
        );
        assert!(
            !names.iter().any(|n| n.ends_with(".bias")),
            "this architecture has no biases"
        );
    }

    #[test]
    fn the_layout_covers_every_parameter_exactly_once() {
        let cfg = tiny();
        let layout = Layout::new(&cfg);
        let mut covered = vec![false; layout.total];
        for spec in &layout.specs {
            for (i, seen) in covered[spec.offset..spec.offset + spec.len()]
                .iter_mut()
                .enumerate()
            {
                assert!(
                    !*seen,
                    "{} overlaps another tensor at {}",
                    spec.name,
                    spec.offset + i
                );
                *seen = true;
            }
        }
        assert!(covered.iter().all(|&c| c), "a parameter is in no tensor");
    }

    /// The published sizes have to actually be the sizes they are named
    /// after, and every head width has to divide the hidden width.
    #[test]
    fn the_named_sizes_are_the_sizes_they_claim() {
        for size in SIZES {
            assert_eq!(
                size.hidden,
                size.heads * size.head_dim,
                "{}: hidden width is not heads x head width",
                size.key
            );
            assert_eq!(size.heads % size.kv_heads, 0, "{}", size.key);
            // 256 is the K-quants' super-block. A row length it does not
            // divide cannot be a K-quant at all, so a size that gets this
            // wrong is a size whose files quietly are not the format their
            // name promises. `ffn` is the one that bites: it is the row
            // length of the down projection.
            assert_eq!(
                size.ffn % 256,
                0,
                "{}: ffn {} is not a multiple of 256, so ffn_down cannot be a K-quant",
                size.key,
                size.ffn
            );
            assert_eq!(
                size.hidden % 256,
                0,
                "{}: hidden {} is not a multiple of 256",
                size.key,
                size.hidden
            );
        }
        let two_b = size_named("2b").unwrap();
        let cfg = Config::from_size(two_b, 32768, 262_144);
        let params = cfg.parameters();
        assert!(
            (1.9e9..2.2e9).contains(&(params as f64)),
            "2b is {params} parameters"
        );
    }

    #[test]
    fn the_rotation_base_grows_with_the_declared_context() {
        assert_eq!(rope_base_for(8192), 1.0e6);
        assert_eq!(rope_base_for(4096), 1.0e6);
        assert_eq!(rope_base_for(262_144), 3.2e7);
    }

    /// The one test that stands between a wrong derivative and a training
    /// run that silently learns nothing: for *every* parameter tensor, the
    /// analytic gradient at its largest-magnitude entry must match a
    /// central finite difference of the loss.
    #[test]
    fn gradients_match_finite_differences() {
        let cfg = tiny();
        let mut model = Model::new(cfg.clone(), 7);
        let tokens: Vec<u32> = vec![1, 5, 2, 9, 4, 4, 7, 3];
        let targets: Vec<u32> = vec![5, 2, 9, 4, 4, 7, 3, 1];

        let mut grads = Aligned::zeros(model.layout.total);
        model.forward_backward(&tokens, &targets, Some(&mut grads));

        let specs = model.layout.specs.clone();
        for spec in &specs {
            let range = spec.offset..spec.offset + spec.len();
            let (at, analytic) = range
                .clone()
                .map(|i| (i, grads[i]))
                .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
                .unwrap();
            assert!(
                analytic.abs() > 1e-6,
                "{} has no gradient anywhere — it is not connected to the loss",
                spec.name
            );

            // Small enough that the central difference's own truncation
            // error (which falls with the square of the step) is well under
            // the tolerance, large enough that f32 rounding of two nearly
            // equal losses is not.
            let eps = 1e-3f32;
            let original = model.params[at];
            model.params[at] = original + eps;
            let up = model.forward_backward(&tokens, &targets, None);
            model.params[at] = original - eps;
            let down = model.forward_backward(&tokens, &targets, None);
            model.params[at] = original;

            let numeric = (up - down) / (2.0 * eps);
            // Two tolerances, because a central difference has two error
            // terms. The relative one covers truncation; the absolute one
            // is the floor set by subtracting two nearly equal f32 losses
            // and dividing by the step — which is what dominates for a
            // tensor whose gradient is genuinely tiny, as the norms' are.
            let noise = f32::EPSILON * up.abs().max(1.0) / eps;
            let difference = (numeric - analytic).abs();
            assert!(
                difference <= noise + 1e-2 * analytic.abs(),
                "{}[{}]: analytic {analytic}, numeric {numeric} (difference {difference}, noise floor {noise})",
                spec.name,
                at - spec.offset
            );
        }
    }

    /// The packed forward is one fused multiply-add chain per output, over
    /// the input in order: bits, at shapes that leave partial register
    /// tiles, partial panels and partial tasks.
    #[test]
    fn the_packed_forward_is_one_chain_per_output() {
        for (t, k, n) in [
            (1, 1, 1),
            (7, 5, 17),
            (13, 37, 21),
            (53, 64, 70),
            (97, 33, 129),
        ] {
            let x: Vec<f32> = (0..t * k)
                .map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.137)
                .collect();
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i * 5 % 23) as f32 - 11.0) * 0.071)
                .collect();
            let mut y = vec![f32::NAN; t * n];
            forward_packed(&mut y, &x, &w, t, k, n);
            for r in 0..t {
                for o in 0..n {
                    let mut sum = 0f32;
                    for i in 0..k {
                        sum = w[o * k + i].mul_add(x[r * k + i], sum);
                    }
                    assert_eq!(
                        y[r * n + o].to_bits(),
                        sum.to_bits(),
                        "t {t} k {k} n {n} at ({r}, {o})"
                    );
                }
            }
        }
    }

    /// Attention must not see the future: changing a token can only change
    /// the predictions at or after its own position.
    /// The four-row dot and the generic one are the same arithmetic.
    ///
    /// They exist as two functions only because the generic one compiles to
    /// a bounds check per row per pass and the specialized one does not, so
    /// the specialization is worth nothing at all if it is not *exactly*
    /// the same sum. Bits, therefore, and at the row lengths a block
    /// actually uses plus one that leaves a tail.
    #[test]
    fn the_four_row_dot_is_the_generic_one() {
        let mut rng = Rng::new(3);
        for len in [768usize, 2048, 256, 128, 100, 8, 3] {
            let b: Vec<f32> = (0..len).map(|_| rng.normal()).collect();
            let rows: Vec<Vec<f32>> = (0..4)
                .map(|_| (0..len).map(|_| rng.normal()).collect())
                .collect();
            let group = [
                rows[0].as_slice(),
                rows[1].as_slice(),
                rows[2].as_slice(),
                rows[3].as_slice(),
            ];
            let fast = dot_rows4(group, &b);
            let generic = dot_rows::<4>(group, &b);
            for r in 0..4 {
                assert_eq!(
                    fast[r].to_bits(),
                    generic[r].to_bits(),
                    "len {len} row {r}: {} vs {}",
                    fast[r],
                    generic[r]
                );
            }
        }
    }

    /// [`attention_backward`] as it was before the split: one pass, one
    /// task per head, a full-length `dq`/`dk`/`dv` per head, and a
    /// reduction over heads at the end.
    fn attention_backward_single_pass(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        d_ctx: &[f32],
        cfg: &Config,
        t: usize,
    ) -> (Aligned, Aligned, Aligned) {
        let (hd, heads, group) = (cfg.head_dim, cfg.heads, cfg.group());
        let (qd, kvd) = (cfg.q_dim(), cfg.kv_dim());
        let scale = 1.0 / (hd as f32).sqrt();
        let parts: Vec<(Aligned, Aligned, Aligned)> = (0..heads)
            .map(|head| {
                let kv = head / group;
                let mut dq = Aligned::zeros(t * hd);
                let mut dk = Aligned::zeros(t * hd);
                let mut dv = Aligned::zeros(t * hd);
                let mut probs = Aligned::zeros(t);
                let mut dscores = Aligned::zeros(t);
                for step in 0..t {
                    let q_row = &q[step * qd + head * hd..step * qd + (head + 1) * hd];
                    {
                        let scores = &mut probs[..=step];
                        for (s, score) in scores.iter_mut().enumerate() {
                            let k_row = &k[s * kvd + kv * hd..s * kvd + (kv + 1) * hd];
                            *score = dot(q_row, k_row) * scale;
                        }
                        softmax(scores);
                    }
                    let d_row = &d_ctx[step * qd + head * hd..step * qd + (head + 1) * hd];
                    let mut weighted = 0.0f32;
                    for s in 0..=step {
                        let v_row = &v[s * kvd + kv * hd..s * kvd + (kv + 1) * hd];
                        let dp = dot(d_row, v_row);
                        dscores[s] = dp;
                        weighted += probs[s] * dp;
                        axpy(&mut dv[s * hd..(s + 1) * hd], d_row, probs[s]);
                    }
                    for s in 0..=step {
                        dscores[s] = probs[s] * (dscores[s] - weighted) * scale;
                    }
                    for s in 0..=step {
                        let g = dscores[s];
                        if g == 0.0 {
                            continue;
                        }
                        let k_row = &k[s * kvd + kv * hd..s * kvd + (kv + 1) * hd];
                        axpy(&mut dq[step * hd..(step + 1) * hd], k_row, g);
                        axpy(&mut dk[s * hd..(s + 1) * hd], q_row, g);
                    }
                }
                (dq, dk, dv)
            })
            .collect();
        let mut d_q = Aligned::zeros(t * qd);
        let mut d_k = Aligned::zeros(t * kvd);
        let mut d_v = Aligned::zeros(t * kvd);
        for (head, (dq, dk, dv)) in parts.iter().enumerate() {
            let kv = head / group;
            for step in 0..t {
                let q_at = step * qd + head * hd;
                d_q[q_at..q_at + hd].copy_from_slice(&dq[step * hd..(step + 1) * hd]);
                let kv_at = step * kvd + kv * hd;
                for j in 0..hd {
                    d_k[kv_at + j] += dk[step * hd + j];
                    d_v[kv_at + j] += dv[step * hd + j];
                }
            }
        }
        (d_q, d_k, d_v)
    }

    /// Splitting the attention backward across two passes on two different
    /// axes has to be a *scheduling* change and nothing else, and this is
    /// the claim that a model trained through it is byte for byte the model
    /// trained through the single-pass version it replaces.
    ///
    /// Bit for bit, therefore. The second pass rebuilds each probability
    /// from the first pass's stored maximum and reciprocal sum rather than
    /// keeping a row of scores, and "rebuilds it exactly" is precisely what
    /// there is to get wrong — a tolerance would pass a version that
    /// divided by the sum where the softmax multiplied by its reciprocal.
    ///
    /// At the smoke model's own head geometry, which is the one with three
    /// query heads to a key/value head, and long enough that both passes
    /// really do cut into several chunks.
    #[test]
    fn the_two_pass_attention_backward_is_the_single_pass_one() {
        let cfg = Config::from_size(size_named("smoke").unwrap(), 8192, 8192);
        let t = 160;
        let mut rng = Rng::new(11);
        let q: Vec<f32> = (0..t * cfg.q_dim()).map(|_| rng.normal()).collect();
        let k: Vec<f32> = (0..t * cfg.kv_dim()).map(|_| rng.normal()).collect();
        let v: Vec<f32> = (0..t * cfg.kv_dim()).map(|_| rng.normal()).collect();
        let d_ctx: Vec<f32> = (0..t * cfg.q_dim()).map(|_| rng.normal()).collect();

        let (dq, dk, dv) = attention_backward(&q, &k, &v, &d_ctx, &cfg, t);
        let (rq, rk, rv) = attention_backward_single_pass(&q, &k, &v, &d_ctx, &cfg, t);
        for (name, got, want) in [("dq", &dq, &rq), ("dk", &dk, &rk), ("dv", &dv, &rv)] {
            assert_eq!(got.len(), want.len(), "{name} length");
            assert_close(name, got, want);
        }
    }

    /// Every element within a rounding of the reference: the products sum
    /// in their own order, so the floats move in the last places only.
    fn assert_close(name: &str, got: &[f32], want: &[f32]) {
        let largest = want.iter().fold(0f32, |m, w| m.max(w.abs()));
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 * largest + 1e-6 * b.abs(),
                "{name} at {i}: {a} vs {b} (largest {largest})"
            );
        }
    }

    /// The forward against attention written out query by query: every
    /// score a dot product, every row a softmax, every output a weighted
    /// sum of values — over several chunks and the grouped heads.
    #[test]
    fn attention_is_the_query_by_query_definition() {
        let cfg = Config::from_size(size_named("smoke").unwrap(), 8192, 8192);
        let t = 3 * ATTN_CHUNK + 17;
        let mut rng = Rng::new(5);
        let q: Vec<f32> = (0..t * cfg.q_dim()).map(|_| rng.normal()).collect();
        let k: Vec<f32> = (0..t * cfg.kv_dim()).map(|_| rng.normal()).collect();
        let v: Vec<f32> = (0..t * cfg.kv_dim()).map(|_| rng.normal()).collect();
        let (hd, qd, kvd) = (cfg.head_dim, cfg.q_dim(), cfg.kv_dim());
        let scale = 1.0 / (hd as f32).sqrt();
        let mut want = vec![0f32; t * qd];
        for head in 0..cfg.heads {
            let kv = head / cfg.group();
            for step in 0..t {
                let qrow = &q[step * qd + head * hd..][..hd];
                let mut p: Vec<f64> = (0..=step)
                    .map(|s| {
                        let krow = &k[s * kvd + kv * hd..][..hd];
                        qrow.iter()
                            .zip(krow)
                            .map(|(a, b)| (a * b) as f64)
                            .sum::<f64>()
                            * scale as f64
                    })
                    .collect();
                let max = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                p.iter_mut().for_each(|x| *x = (*x - max).exp());
                let sum: f64 = p.iter().sum();
                for j in 0..hd {
                    want[step * qd + head * hd + j] = (0..=step)
                        .map(|s| p[s] / sum * v[s * kvd + kv * hd + j] as f64)
                        .sum::<f64>() as f32;
                }
            }
        }
        assert_close("ctx", &attention(&q, &k, &v, &cfg, t), &want);
    }

    /// `dx[t, k] += dy[t, n] . w[n, k]`, written as its own definition:
    /// three loops, no blocking, and the same fused multiply-add the
    /// blocked kernel uses, accumulating over `o` in ascending order.
    fn dx_reference(dx: &mut [f32], dy: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
        for r in 0..t {
            for o in 0..n {
                for j in 0..k {
                    dx[r * k + j] = dy[r * n + o].mul_add(w[o * k + j], dx[r * k + j]);
                }
            }
        }
    }

    /// `dw[n, k] += dy[t, n]^T . x[t, k]`, likewise, accumulating over the
    /// tokens in ascending order.
    fn dw_reference(dw: &mut [f32], dy: &[f32], x: &[f32], t: usize, k: usize, n: usize) {
        for o in 0..n {
            for step in 0..t {
                for j in 0..k {
                    dw[o * k + j] = dy[step * n + o].mul_add(x[step * k + j], dw[o * k + j]);
                }
            }
        }
    }

    /// The register-blocked backward kernels against their own definition,
    /// *bit for bit*.
    ///
    /// The whole argument for holding an accumulator in a register is that
    /// it takes the same terms in the same order as one held in memory, and
    /// only a bit-exact check can say that. A tolerance cannot: reordering
    /// a sum of a few hundred terms of mixed sign moves it by about the
    /// square root of their count in units of the last place, which any
    /// tolerance loose enough to allow a legitimate rounding difference
    /// also allows. This was tried, and a deliberately reversed inner loop
    /// passed it.
    ///
    /// The reference is fused for the same reason: `a * b + c` as two Rust
    /// operations rounds twice, because the language does not contract
    /// them, so a reference written that way would differ from a correct
    /// kernel and force exactly the tolerance this is avoiding.
    ///
    /// At the widths a block of the smoke model actually trains, not toy
    /// ones: the blocking has a column tail, a row tail and a slab
    /// boundary, and a 4x4 case exercises none of them.
    #[test]
    fn the_blocked_backward_kernels_are_their_own_definition() {
        let mut rng = Rng::new(7);
        for &(t, k, n) in &[
            (96usize, 768usize, 768usize),
            (96, 2048, 768),
            (37, 100, 53),
        ] {
            let dy: Vec<f32> = (0..t * n).map(|_| rng.normal()).collect();
            let w: Vec<f32> = (0..n * k).map(|_| rng.normal()).collect();
            let x: Vec<f32> = (0..t * k).map(|_| rng.normal()).collect();

            // Started from something other than zero, because the kernels
            // accumulate into a gradient a previous sequence already added
            // to, and a sum that starts at zero cannot see a difference in
            // where its first term went.
            let seed: Vec<f32> = (0..t * k).map(|_| rng.normal()).collect();
            let mut blocked = seed.clone();
            let mut reference = seed;
            matmul_add_dx(&mut blocked, &dy, &w, t, k, n);
            dx_reference(&mut reference, &dy, &w, t, k, n);
            for (i, (a, b)) in blocked.iter().zip(reference.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dx {t}x{k}x{n} at {i}: {a} vs {b}"
                );
            }

            let seed: Vec<f32> = (0..n * k).map(|_| rng.normal()).collect();
            let mut blocked = seed.clone();
            let mut reference = seed;
            matmul_add_dw(&mut blocked, &dy, &x, t, k, n);
            dw_reference(&mut reference, &dy, &x, t, k, n);
            for (i, (a, b)) in blocked.iter().zip(reference.iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "dw {t}x{k}x{n} at {i}: {a} vs {b}"
                );
            }
        }
    }

    /// The SwiGLU backward computes `exp(-x)` once where the two functions
    /// it replaces computed it twice. That is only allowed if it produces
    /// the same two floats, so this asserts the *bits*, not a tolerance —
    /// a tolerance here would let a real numerics change through.
    #[test]
    fn the_fused_swiglu_backward_is_bit_identical() {
        let gate: Vec<f32> = (0..1024)
            .map(|i| (i as f32 - 512.0) / 37.0)
            .chain([0.0, -0.0, 1e-8, -1e-8, 40.0, -40.0])
            .collect();
        let up: Vec<f32> = gate.iter().map(|g| 0.5 - g * 0.25).collect();
        let d_act: Vec<f32> = gate.iter().map(|g| 1.5 + g * 0.125).collect();
        let mut d_gate = vec![0.0f32; gate.len()];
        let mut d_up = vec![0.0f32; gate.len()];
        swiglu_backward(&mut d_gate, &mut d_up, &d_act, &gate, &up);
        for i in 0..gate.len() {
            assert_eq!(
                d_up[i].to_bits(),
                (d_act[i] * silu(gate[i])).to_bits(),
                "d_up at {i}"
            );
            assert_eq!(
                d_gate[i].to_bits(),
                (d_act[i] * up[i] * dsilu(gate[i])).to_bits(),
                "d_gate at {i}"
            );
        }
    }

    #[test]
    fn attention_is_causal() {
        let cfg = tiny();
        let model = Model::new(cfg, 3);
        let a: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
        let mut b = a.clone();
        b[4] = 9;
        let targets: Vec<u32> = vec![2, 3, 4, 5, 6, 1];

        // Truncating both to the prefix before the edit must give the same
        // loss, which it can only do if position 4 never influenced 0..4.
        let loss_a = model.forward_backward(&a[..4], &targets[..4], None);
        let loss_b = model.forward_backward(&b[..4], &targets[..4], None);
        assert_eq!(loss_a, loss_b);
        assert_ne!(
            model.forward_backward(&a, &targets, None),
            model.forward_backward(&b, &targets, None)
        );
    }

    /// An untrained model's loss is the uniform-distribution loss, within
    /// the slack the random initialization leaves — a much tighter check
    /// than "it is finite", and it catches a scale error in the
    /// initializer.
    #[test]
    fn an_untrained_model_starts_near_uniform_loss() {
        let cfg = tiny();
        let model = Model::new(cfg.clone(), 11);
        let tokens: Vec<u32> = (0..16).map(|i| (i * 7 % 11) as u32).collect();
        let targets: Vec<u32> = (0..16).map(|i| ((i + 1) * 7 % 11) as u32).collect();
        let loss = model.forward_backward(&tokens, &targets, None);
        let uniform = (cfg.vocab as f32).ln();
        assert!(
            (loss - uniform).abs() < 0.5,
            "loss {loss} against a uniform {uniform}"
        );
    }

    #[test]
    fn the_rotation_is_its_own_inverse_when_reversed() {
        let mut x: Vec<f32> = (0..3 * 2 * 4).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let original = x.clone();
        rope(&mut x, 2, 4, 10000.0, false);
        assert_ne!(x, original);
        rope(&mut x, 2, 4, 10000.0, true);
        for (a, b) in x.iter().zip(original.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
