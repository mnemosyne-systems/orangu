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

//! The layers speech models are built from: biased linears, layer norm,
//! GELU, a kernel-3 convolution, unmasked attention, and the pre-norm
//! attention and feed-forward blocks made of them, each loaded by the
//! name it has in the file.

use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::loader::{LoadedModel, QuantMatrix};
use crate::engine::tensor;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

const EPS: f32 = 1e-5;

pub struct Norm {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

pub struct Linear {
    pub w: QuantMatrix,
    pub b: Option<Vec<f32>>,
}

/// A pre-norm attention block's norm and projections.
pub struct Attn {
    pub norm: Norm,
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub o: Linear,
}

/// A pre-norm GELU feed-forward block.
pub struct Ffn {
    pub norm: Norm,
    pub up: Linear,
    pub down: Linear,
}

/// A kernel-3, padding-1 convolution as a matrix over unrolled windows.
pub struct Conv {
    /// `[out, in · 3]`.
    pub w: QuantMatrix,
    pub b: Vec<f32>,
    pub inputs: usize,
}

pub fn vector(loaded: &LoadedModel, name: &str, len: usize) -> Result<Vec<f32>> {
    let (v, _) = loaded
        .tensor(name)
        .with_context(|| format!("loading {name}"))?;
    ensure!(
        v.len() == len,
        "{name} has {} values, expected {len}",
        v.len()
    );
    Ok(v)
}

pub fn norm(loaded: &LoadedModel, name: &str, dim: usize) -> Result<Norm> {
    Ok(Norm {
        w: vector(loaded, &format!("{name}.weight"), dim)?,
        b: vector(loaded, &format!("{name}.bias"), dim)?,
    })
}

pub fn linear(loaded: &LoadedModel, name: &str, in_dim: usize, out_dim: usize) -> Result<Linear> {
    let w = loaded
        .matrix(&format!("{name}.weight"))
        .with_context(|| format!("loading {name}.weight"))?;
    ensure!(
        w.in_dim == in_dim && w.out_dim == out_dim,
        "{name}.weight is {}x{}, expected {in_dim}x{out_dim}",
        w.in_dim,
        w.out_dim
    );
    let bias = format!("{name}.bias");
    let b = if loaded.has_tensor(&bias) {
        Some(vector(loaded, &bias, out_dim)?)
    } else {
        None
    };
    Ok(Linear { w, b })
}

/// `{p}_norm`, `{p}_q`, `{p}_k`, `{p}_v` and `{p}_{out}`.
pub fn attn(loaded: &LoadedModel, p: &str, out: &str, dim: usize) -> Result<Attn> {
    Ok(Attn {
        norm: norm(loaded, &format!("{p}_norm"), dim)?,
        q: linear(loaded, &format!("{p}_q"), dim, dim)?,
        k: linear(loaded, &format!("{p}_k"), dim, dim)?,
        v: linear(loaded, &format!("{p}_v"), dim, dim)?,
        o: linear(loaded, &format!("{p}_{out}"), dim, dim)?,
    })
}

/// `{p}.ffn_norm`, `{p}.ffn_up` and `{p}.ffn_down`.
pub fn ffn(loaded: &LoadedModel, p: &str, dim: usize) -> Result<Ffn> {
    let ff = loaded
        .matrix(&format!("{p}.ffn_up.weight"))
        .with_context(|| format!("loading {p}.ffn_up.weight"))?
        .out_dim;
    Ok(Ffn {
        norm: norm(loaded, &format!("{p}.ffn_norm"), dim)?,
        up: linear(loaded, &format!("{p}.ffn_up"), dim, ff)?,
        down: linear(loaded, &format!("{p}.ffn_down"), ff, dim)?,
    })
}

pub fn conv(loaded: &LoadedModel, name: &str, inputs: usize, outputs: usize) -> Result<Conv> {
    let w = vector(loaded, &format!("{name}.weight"), outputs * inputs * 3)?;
    Ok(Conv {
        w: QuantMatrix::from_f32_rows(w, inputs * 3, outputs),
        b: vector(loaded, &format!("{name}.bias"), outputs)?,
        inputs,
    })
}

/// Abramowitz and Stegun 7.1.26, within 1.5e-7.
pub fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-x * x).exp();
    sign * y
}

/// Exact (erf) GELU.
pub fn gelu(x: &mut [f32]) {
    x.par_iter_mut()
        .for_each(|v| *v = 0.5 * *v * (1.0 + erf(*v * std::f32::consts::FRAC_1_SQRT_2)));
}

pub fn layer_norm(x: &[f32], dim: usize, n: &Norm) -> Vec<f32> {
    let mut out = x.to_vec();
    out.par_chunks_mut(dim).for_each(|row| {
        let mean = row.iter().sum::<f32>() / dim as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
        let inv = 1.0 / (var + EPS).sqrt();
        for ((v, w), b) in row.iter_mut().zip(&n.w).zip(&n.b) {
            *v = (*v - mean) * inv * w + b;
        }
    });
    out
}

/// `x · Wᵀ + b` for the `n` rows of `x`.
pub fn apply(backend: &dyn Backend, x: &[f32], n: usize, l: &Linear) -> Vec<f32> {
    let mut y = backend
        .matmul_batch(&[MatmulOp {
            x,
            n_tokens: n,
            w: &l.w,
        }])
        .pop()
        .expect("one op");
    if let Some(b) = &l.b {
        y.par_chunks_mut(b.len())
            .for_each(|row| tensor::add_inplace(row, b));
    }
    y
}

/// The feed-forward block added onto the `n` rows of `h`.
pub fn feed_forward(backend: &dyn Backend, h: &mut [f32], n: usize, dim: usize, f: &Ffn) {
    let x = layer_norm(h, dim, &f.norm);
    let mut u = apply(backend, &x, n, &f.up);
    gelu(&mut u);
    let d = apply(backend, &u, n, &f.down);
    tensor::add_inplace(h, &d);
}

/// [`Conv`] over time-major `x` (`[t, in]`) as one matmul over its
/// unrolled windows. Returns `[t / stride, out]`.
pub fn conv_rows(backend: &dyn Backend, x: &[f32], t: usize, c: &Conv, stride: usize) -> Vec<f32> {
    let t_out = t / stride;
    let row_len = c.inputs * 3;
    let mut cols = vec![0.0f32; t_out * row_len];
    cols.par_chunks_mut(row_len)
        .enumerate()
        .for_each(|(o, col)| {
            for k in 0..3 {
                let s = (o * stride + k) as isize - 1;
                if s < 0 || s as usize >= t {
                    continue;
                }
                let src = &x[s as usize * c.inputs..][..c.inputs];
                for (i, v) in src.iter().enumerate() {
                    col[i * 3 + k] = *v;
                }
            }
        });
    let mut y = backend.matmul(&cols, t_out, &c.w);
    y.par_chunks_mut(c.b.len())
        .for_each(|row| tensor::add_inplace(row, &c.b));
    y
}

/// Every query row against every key, no mask: the picture transformer's
/// blocked `softmax(Q·Kᵀ)·V`. `[nq, heads · hd]`.
pub fn full_attention(
    q: &[f32],
    nq: usize,
    k: &[f32],
    v: &[f32],
    nk: usize,
    heads: usize,
    hd: usize,
) -> Vec<f32> {
    let scale = 1.0 / (hd as f32).sqrt();
    crate::engine::image::transformer::attention(q, nq, k, v, nk, heads, hd, scale, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::backend::CpuBackend;

    #[test]
    fn erf_matches_known_values() {
        for (x, want) in [
            (0.0, 0.0),
            (0.5, 0.520_499_9),
            (1.0, 0.842_700_8),
            (-2.0, -0.995_322_3),
        ] {
            assert!((erf(x) - want).abs() < 2e-7, "erf({x})");
        }
    }

    #[test]
    fn one_key_attention_returns_its_value() {
        let out = full_attention(
            &[1.0, 0.0, 0.0, 0.0],
            1,
            &[0.5; 4],
            &[3.0, 4.0, 5.0, 6.0],
            1,
            1,
            4,
        );
        assert_eq!(out, vec![3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn attention_matches_a_row_by_row_reference() {
        let (nq, nk, heads, hd) = (7, 13, 3, 8);
        let width = heads * hd;
        let value = |i: usize, salt: f32| (i as f32 * 0.37 + salt).sin() * 2.0;
        let q: Vec<f32> = (0..nq * width).map(|i| value(i, 0.1)).collect();
        let k: Vec<f32> = (0..nk * width).map(|i| value(i, 1.3)).collect();
        let v: Vec<f32> = (0..nk * width).map(|i| value(i, 2.9)).collect();
        let out = full_attention(&q, nq, &k, &v, nk, heads, hd);
        let scale = 1.0 / (hd as f32).sqrt();
        // `bfmmla` rounds the probabilities and the values to `bf16`.
        use crate::engine::image::transformer::{ValueProduct, value_product};
        let tolerance = match value_product() {
            ValueProduct::Bf16 => 3e-3,
            ValueProduct::Rten | ValueProduct::Orangu => 1e-4,
        };
        for t in 0..nq {
            for h in 0..heads {
                let qh = &q[t * width + h * hd..][..hd];
                let mut s: Vec<f32> = (0..nk)
                    .map(|j| tensor::dot(qh, &k[j * width + h * hd..][..hd]) * scale)
                    .collect();
                tensor::softmax_inplace(&mut s);
                for d in 0..hd {
                    let want: f32 = (0..nk).map(|j| s[j] * v[j * width + h * hd + d]).sum();
                    let got = out[t * width + h * hd + d];
                    // `bf16` rounding is relative to the value, as the image tests measure it.
                    assert!(
                        (got - want).abs() <= tolerance * want.abs().max(1.0),
                        "t {t} h {h} d {d}: {got} vs {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn convolution_matches_a_direct_sum() {
        let (t, inputs, outputs) = (5, 2, 3);
        let w: Vec<f32> = (0..outputs * inputs * 3)
            .map(|i| i as f32 * 0.1 - 0.5)
            .collect();
        let x: Vec<f32> = (0..t * inputs).map(|i| (i as f32 * 0.7).cos()).collect();
        let c = Conv {
            w: QuantMatrix::from_f32_rows(w.clone(), inputs * 3, outputs),
            b: vec![0.1, -0.2, 0.3],
            inputs,
        };
        for stride in [1, 2] {
            let y = conv_rows(&CpuBackend, &x, t, &c, stride);
            for o in 0..t / stride {
                for oc in 0..outputs {
                    let mut want = c.b[oc];
                    for i in 0..inputs {
                        for k in 0..3 {
                            let s = (o * stride + k) as isize - 1;
                            if (0..t as isize).contains(&s) {
                                want += w[oc * inputs * 3 + i * 3 + k] * x[s as usize * inputs + i];
                            }
                        }
                    }
                    let got = y[o * outputs + oc];
                    assert!(
                        (got - want).abs() < 1e-5,
                        "stride {stride} o {o}: {got} vs {want}"
                    );
                }
            }
        }
    }
}
