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

//! Silero voice activity detection: where in 16 kHz sound somebody speaks.
//!
//! Every 512 samples, behind the 64 before them, go through a
//! short-time Fourier transform stored as a convolution, four kernel-3
//! convolutions with ReLU, an LSTM cell and one output: the probability of
//! speech. A region starts where it reaches the upper threshold and ends at
//! the first chunk below the lower one.

use super::nn::vector;
use crate::engine::loader::LoadedModel;
use crate::engine::tensor::{dot, sigmoid};
use anyhow::Result;
use std::ops::Range;

pub const CHUNK: usize = 512;
const CONTEXT: usize = 64;
const WINDOW: usize = 256;
const STEP: usize = 128;
const BINS: usize = 129;
const HIDDEN: usize = 128;

struct Conv {
    /// `[out, in, 3]`.
    w: Vec<f32>,
    b: Vec<f32>,
    stride: usize,
}

pub struct Silero {
    /// `[2 · BINS, WINDOW]`: the real rows, then the imaginary ones.
    basis: Vec<f32>,
    convs: Vec<Conv>,
    input: Vec<f32>,
    recurrent: Vec<f32>,
    bias: Vec<f32>,
    out: Vec<f32>,
    out_bias: f32,
}

struct State {
    hidden: Vec<f32>,
    cell: Vec<f32>,
    context: [f32; CONTEXT],
}

impl Silero {
    /// The detector stored under `prefix`.
    pub fn load(loaded: &LoadedModel, prefix: &str) -> Result<Self> {
        let get = |name: &str, len: usize| vector(loaded, &format!("{prefix}{name}"), len);
        let convs = [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, HIDDEN, 1)]
            .into_iter()
            .enumerate()
            .map(|(i, (inputs, outputs, stride))| {
                Ok(Conv {
                    w: get(&format!("conv{}.weight", i + 1), outputs * inputs * 3)?,
                    b: get(&format!("conv{}.bias", i + 1), outputs)?,
                    stride,
                })
            })
            .collect::<Result<_>>()?;
        let mut bias = get("lstm_cell.bias_ih", 4 * HIDDEN)?;
        for (b, h) in bias.iter_mut().zip(get("lstm_cell.bias_hh", 4 * HIDDEN)?) {
            *b += h;
        }
        Ok(Self {
            basis: get("stft_conv.weight", 2 * BINS * WINDOW)?,
            convs,
            input: get("lstm_cell.weight_ih", 4 * HIDDEN * HIDDEN)?,
            recurrent: get("lstm_cell.weight_hh", 4 * HIDDEN * HIDDEN)?,
            bias,
            out: get("final_conv.weight", HIDDEN)?,
            out_bias: get("final_conv.bias", 1)?[0],
        })
    }

    /// The probability of speech in each [`CHUNK`] of `audio`, the last one
    /// filled up with silence.
    pub fn probabilities(&self, audio: &[f32]) -> Vec<f32> {
        let mut state = State {
            hidden: vec![0.0; HIDDEN],
            cell: vec![0.0; HIDDEN],
            context: [0.0; CONTEXT],
        };
        audio
            .chunks(CHUNK)
            .map(|c| {
                let mut chunk = [0.0f32; CHUNK];
                chunk[..c.len()].copy_from_slice(c);
                self.step(&chunk, &mut state)
            })
            .collect()
    }

    fn step(&self, chunk: &[f32; CHUNK], state: &mut State) -> f32 {
        const HEARD: usize = CONTEXT + CHUNK;
        let mut x = [0.0f32; HEARD + CONTEXT];
        x[..CONTEXT].copy_from_slice(&state.context);
        x[CONTEXT..HEARD].copy_from_slice(chunk);
        for i in 0..CONTEXT {
            x[HEARD + i] = x[HEARD - 2 - i];
        }
        state.context.copy_from_slice(&chunk[CHUNK - CONTEXT..]);

        // `[channel][time]`, so that a kernel's taps lie side by side.
        let mut frames = (x.len() - WINDOW) / STEP + 1;
        let mut h = vec![0.0f32; BINS * frames];
        for t in 0..frames {
            let window = &x[t * STEP..][..WINDOW];
            for k in 0..BINS {
                let re = dot(&self.basis[k * WINDOW..][..WINDOW], window);
                let im = dot(&self.basis[(BINS + k) * WINDOW..][..WINDOW], window);
                h[k * frames + t] = (re * re + im * im).sqrt();
            }
        }
        for conv in &self.convs {
            (h, frames) = conv.run(&h, frames);
        }

        let x: Vec<f32> = h.chunks_exact(frames).map(|row| row[0]).collect();
        let gate = |g: usize, j: usize| {
            let row = g * HIDDEN + j;
            dot(&self.input[row * HIDDEN..][..HIDDEN], &x)
                + dot(&self.recurrent[row * HIDDEN..][..HIDDEN], &state.hidden)
                + self.bias[row]
        };
        let mut hidden = vec![0.0f32; HIDDEN];
        for (j, (out, cell)) in hidden.iter_mut().zip(&mut state.cell).enumerate() {
            *cell = sigmoid(gate(1, j)) * *cell + sigmoid(gate(0, j)) * gate(2, j).tanh();
            *out = sigmoid(gate(3, j)) * cell.tanh();
        }
        state.hidden = hidden;
        let z: f32 = state
            .hidden
            .iter()
            .zip(&self.out)
            .map(|(h, w)| h.max(0.0) * w)
            .sum();
        sigmoid(z + self.out_bias)
    }
}

impl Conv {
    /// Kernel 3, padding 1, then ReLU, over `[channel][time]`.
    fn run(&self, x: &[f32], frames: usize) -> (Vec<f32>, usize) {
        let inputs = x.len() / frames;
        let after = (frames - 1) / self.stride + 1;
        // Every window of every channel, a row per output frame.
        let mut windows = vec![0.0f32; after * inputs * 3];
        for (t, row) in windows.chunks_exact_mut(inputs * 3).enumerate() {
            for (c, taps) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                for (k, tap) in taps.iter_mut().enumerate() {
                    let at = t * self.stride + k;
                    if (1..=frames).contains(&at) {
                        *tap = x[c * frames + at - 1];
                    }
                }
            }
        }
        let mut out = vec![0.0f32; self.b.len() * after];
        for (o, row) in out.chunks_exact_mut(after).enumerate() {
            let w = &self.w[o * inputs * 3..][..inputs * 3];
            for (v, window) in row.iter_mut().zip(windows.chunks_exact(inputs * 3)) {
                *v = (dot(w, window) + self.b[o]).max(0.0);
            }
        }
        (out, after)
    }
}

/// The stretches of speech in `samples` of sound, in samples: from a chunk
/// at `on` or above to the first one below `off`.
pub fn regions(probabilities: &[f32], samples: usize, on: f32, off: f32) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, &p) in probabilities.iter().enumerate() {
        match start {
            None if p >= on => start = Some(i * CHUNK),
            Some(from) if p < off => {
                out.push(from..i * CHUNK);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(from) = start {
        out.push(from..samples);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_starts_at_the_upper_threshold_and_ends_below_the_lower() {
        let p = [0.1, 0.4, 0.5, 0.4, 0.36, 0.34, 0.45, 0.9, 0.8];
        assert_eq!(
            regions(&p, 9 * CHUNK - 100, 0.5, 0.35),
            vec![2 * CHUNK..5 * CHUNK, 7 * CHUNK..9 * CHUNK - 100]
        );
        assert!(regions(&[0.1; 4], 4 * CHUNK, 0.5, 0.35).is_empty());
    }

    #[test]
    fn a_convolution_pads_with_silence_and_strides() {
        let conv = Conv {
            w: vec![1.0, 10.0, 100.0],
            b: vec![0.5],
            stride: 2,
        };
        let (y, frames) = conv.run(&[1.0, 2.0, 3.0, 4.0], 4);
        assert_eq!(frames, 2);
        // [0 1 2] and [2 3 4] under the kernel.
        assert_eq!(y, vec![210.5, 432.5]);
    }
}
