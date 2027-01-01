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

//! The Kaldi log-mel filterbank Zipformer speech encoders read: 80 bins
//! every 10 ms.
//!
//! A 400-sample Povey window every 160 samples, frame `i` centred on
//! sample `160 i + 80` and the sound mirrored past either end; the mean
//! removed, pre-emphasis 0.97, a 512-point power spectrum through
//! triangular filters between 20 and 7600 Hz on the HTK mel scale, and the
//! natural logarithm. No dither.

use rayon::prelude::*;
use std::sync::LazyLock;

pub const BINS: usize = 80;
pub const HOP: usize = 160;
const WINDOW: usize = 400;
const FFT: usize = 512;
const PRE_EMPHASIS: f32 = 0.97;
const LOW_HZ: f64 = 20.0;
const HIGH_HZ: f64 = 7600.0;

struct Filter {
    first: usize,
    weights: Vec<f32>,
}

struct Tables {
    window: Vec<f32>,
    filters: Vec<Filter>,
    /// `e^(-2πik/FFT)`.
    twiddles: Vec<(f32, f32)>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    use std::f64::consts::PI;
    let window = (0..WINDOW)
        .map(|i| {
            let hann = 0.5 - 0.5 * (2.0 * PI * i as f64 / (WINDOW - 1) as f64).cos();
            hann.powf(0.85) as f32
        })
        .collect();
    let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
    let low = mel(LOW_HZ);
    let step = (mel(HIGH_HZ) - low) / (BINS + 1) as f64;
    let filters = (0..BINS)
        .map(|b| {
            let left = low + b as f64 * step;
            let (centre, right) = (left + step, left + 2.0 * step);
            let mut filter = Filter {
                first: 0,
                weights: Vec::new(),
            };
            for k in 0..FFT / 2 {
                let at = mel(k as f64 * super::wav::SAMPLE_RATE as f64 / FFT as f64);
                if at <= left || at >= right {
                    continue;
                }
                if filter.weights.is_empty() {
                    filter.first = k;
                }
                let weight = if at <= centre { at - left } else { right - at };
                filter.weights.push((weight / step) as f32);
            }
            filter
        })
        .collect();
    let twiddles = (0..FFT / 2)
        .map(|k| {
            let a = -2.0 * PI * k as f64 / FFT as f64;
            (a.cos() as f32, a.sin() as f32)
        })
        .collect();
    Tables {
        window,
        filters,
        twiddles,
    }
});

/// How many frames `samples` of sound make.
pub fn frames(samples: usize) -> usize {
    (samples + HOP / 2) / HOP
}

/// `[frames, BINS]` for mono sound at 16 kHz.
pub fn log_mel(audio: &[f32]) -> Vec<f32> {
    let tables = &*TABLES;
    let mut out = vec![0.0f32; frames(audio.len()) * BINS];
    out.par_chunks_mut(BINS)
        .enumerate()
        .for_each(|(i, row)| frame(tables, audio, i, row));
    out
}

fn frame(tables: &Tables, audio: &[f32], i: usize, out: &mut [f32]) {
    let n = audio.len() as isize;
    let start = (i * HOP + HOP / 2) as isize - (WINDOW / 2) as isize;
    let mut w = [0.0f32; WINDOW];
    for (j, v) in w.iter_mut().enumerate() {
        let mut s = start + j as isize;
        while s < 0 || s >= n {
            s = if s < 0 { -s - 1 } else { 2 * n - 1 - s };
        }
        *v = audio[s as usize];
    }
    let mean = w.iter().sum::<f32>() / WINDOW as f32;
    w.iter_mut().for_each(|v| *v -= mean);
    for j in (1..WINDOW).rev() {
        w[j] -= PRE_EMPHASIS * w[j - 1];
    }
    w[0] -= PRE_EMPHASIS * w[0];

    let mut re = [0.0f32; FFT];
    let mut im = [0.0f32; FFT];
    for ((r, v), window) in re.iter_mut().zip(&w).zip(&tables.window) {
        *r = v * window;
    }
    fft(&mut re, &mut im, &tables.twiddles);
    for (o, f) in out.iter_mut().zip(&tables.filters) {
        let energy: f32 = f
            .weights
            .iter()
            .enumerate()
            .map(|(j, weight)| {
                let k = f.first + j;
                weight * (re[k] * re[k] + im[k] * im[k])
            })
            .sum();
        *o = energy.max(f32::EPSILON).ln();
    }
}

/// In-place radix-2 transform.
fn fft(re: &mut [f32; FFT], im: &mut [f32; FFT], twiddles: &[(f32, f32)]) {
    let bits = FFT.trailing_zeros();
    for i in 0..FFT {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= FFT {
        let half = len / 2;
        for block in (0..FFT).step_by(len) {
            for k in 0..half {
                let (c, s) = twiddles[k * (FFT / len)];
                let (a, b) = (block + k, block + k + half);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                (re[b], im[b]) = (re[a] - xr, im[a] - xi);
                re[a] += xr;
                im[a] += xi;
            }
        }
        len *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_transform_matches_a_direct_sum() {
        let x: Vec<f32> = (0..FFT).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut re = [0.0f32; FFT];
        re.copy_from_slice(&x);
        let mut im = [0.0f32; FFT];
        fft(&mut re, &mut im, &TABLES.twiddles);
        for k in [0, 1, 30, 255] {
            let (mut wr, mut wi) = (0.0f64, 0.0f64);
            for (i, v) in x.iter().enumerate() {
                let a = -2.0 * std::f64::consts::PI * (k * i) as f64 / FFT as f64;
                wr += *v as f64 * a.cos();
                wi += *v as f64 * a.sin();
            }
            assert!((re[k] as f64 - wr).abs() < 1e-2, "re {k}");
            assert!((im[k] as f64 - wi).abs() < 1e-2, "im {k}");
        }
    }

    #[test]
    fn a_tone_is_loudest_in_the_bin_over_it() {
        let hz = 1000.0f32;
        let audio: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / 16_000.0).sin() * 0.5)
            .collect();
        let mel = log_mel(&audio);
        assert_eq!(mel.len(), 100 * BINS);
        let row = &mel[50 * BINS..][..BINS];
        let loudest = (0..BINS)
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap();
        let scale = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let step = (scale(HIGH_HZ) - scale(LOW_HZ)) / (BINS + 1) as f64;
        let want = (scale(hz as f64) - scale(LOW_HZ)) / step - 1.0;
        assert!((loudest as f64 - want).abs() <= 1.0, "{loudest} vs {want}");
    }

    #[test]
    fn silence_is_the_floor() {
        let floor = f32::EPSILON.ln();
        assert!(log_mel(&[0.0; 1600]).iter().all(|&v| v == floor));
    }
}
