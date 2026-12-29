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

//! TinyASR's decoder: a transducer that writes a token and how many 40 ms
//! frames it stands for at a time.
//!
//! The predictor reads the last two tokens through a grouped convolution
//! and, in most packs, everything written so far through an LSTM behind a
//! gate; the joiner adds its output to an encoder frame's and scores the
//! tokens and the durations. The search keeps the best [`BEAMS`] texts. In
//! some packs a small head tells from the last two seconds of frames and
//! the last prediction whether the speaker has finished.

use super::{Config, text};
use crate::engine::backend::Backend;
use crate::engine::loader::{LoadedModel, QuantMatrix};
use crate::engine::speech::nn::{self, Linear, vector};
use crate::engine::tensor;
use anyhow::{Context, Result, ensure};
use std::cell::OnceCell;
use std::rc::Rc;

/// Texts the search keeps.
pub const BEAMS: usize = 4;
/// Tokens written on one frame before the search moves on.
const MAX_TOKENS_A_FRAME: usize = 10;
/// Encoder frames the end-of-utterance head reads: two seconds.
const END_FRAMES: usize = 50;

struct Lstm {
    input: Linear,
    recurrent: Linear,
    proj: Linear,
    gate: f32,
}

struct EndHead {
    /// `[END_FRAMES, hidden]`.
    positions: Vec<f32>,
    frames: Linear,
    attention: Linear,
    predicted: Linear,
    hidden: Linear,
    out: Linear,
}

/// The rows of the output layer for a run of tokens.
struct Tokens {
    first: usize,
    out: Linear,
}

pub struct Decoder {
    dim: usize,
    embedding: Vec<f32>,
    /// `[dim, group, 2]`: each output reads `group` inputs of two tokens.
    context: Vec<f32>,
    group: usize,
    lstm: Option<Lstm>,
    /// `[languages, dim]`, added to the predictor in some packs.
    language: Option<Vec<f32>>,
    encoder_proj: Linear,
    decoder_proj: Linear,
    /// What each language may write.
    tokens: Vec<Vec<Tokens>>,
    /// Scores of 0, 1, ... frames; without it a token takes none and a
    /// blank one.
    durations: Option<Linear>,
    end: Option<EndHead>,
    blank: u32,
    /// Tokens never written.
    banned: Vec<bool>,
}

/// The predictor after a token.
#[derive(Clone)]
pub struct State {
    token: u32,
    hidden: Vec<f32>,
    cell: Vec<f32>,
    predicted: Vec<f32>,
    /// `predicted`, in the joiner's space.
    projected: Vec<f32>,
}

/// What a stretch of sound decodes to.
pub struct Decoded {
    pub tokens: Vec<u32>,
    /// The predictor after the last of them, to go on from.
    pub state: State,
}

/// Log-probabilities of the best tokens on a frame, best first, and of
/// every duration.
type Scores = (Vec<(f32, u32)>, Vec<f32>);

/// The encoder's frames, as they are and in the joiner's space.
pub struct Frames {
    values: Vec<f32>,
    projected: Vec<f32>,
    count: usize,
}

struct Written {
    token: u32,
    before: Option<Rc<Written>>,
}

/// The predictor after `token`, computed when first asked for: texts that
/// differ only in a duration share it.
struct Prediction {
    before: Option<Rc<Prediction>>,
    token: u32,
    state: OnceCell<State>,
}

#[derive(Clone)]
struct Hypothesis {
    last: Option<Rc<Written>>,
    text: u64,
    score: f64,
    frame: usize,
    /// Tokens written on this frame so far.
    here: usize,
    prediction: Rc<Prediction>,
}

impl Decoder {
    pub fn load(loaded: &LoadedModel, config: &Config, vocabulary: &[String]) -> Result<Self> {
        let dim = config.decoder_dim;
        let joint = config.joiner_dim;
        let get = |name: &str, len: usize| vector(loaded, name, len);
        let linear = |name: &str, i: usize, o: usize| nn::linear(loaded, name, i, o);
        let context = loaded.tensor("decoder.conv.weight")?.0;
        ensure!(
            !context.is_empty() && context.len().is_multiple_of(2 * dim),
            "decoder.conv.weight does not read two tokens"
        );
        let group = context.len() / (2 * dim);
        ensure!(
            dim.is_multiple_of(group),
            "decoder.conv.weight has uneven groups"
        );
        let lstm = if loaded.has_tensor("decoder.lstm.weight_ih_l0") {
            let part = |side: &str| -> Result<Linear> {
                let name = format!("decoder.lstm.weight_{side}_l0");
                let w = loaded
                    .matrix(&name)
                    .with_context(|| format!("loading {name}"))?;
                ensure!(
                    w.in_dim == dim && w.out_dim == 4 * dim,
                    "{name} is {}x{}",
                    w.in_dim,
                    w.out_dim
                );
                let b = get(&format!("decoder.lstm.bias_{side}_l0"), 4 * dim)?;
                Ok(Linear { w, b: Some(b) })
            };
            Some(Lstm {
                input: part("ih")?,
                recurrent: part("hh")?,
                proj: linear("decoder.lstm_proj", dim, dim)?,
                gate: get("decoder.lstm_gate_m.g", 1)?[0],
            })
        } else {
            None
        };
        let languages = config.languages.len();
        let language = if loaded.has_tensor("lang_dec.weight") {
            let v = loaded.tensor("lang_dec.weight")?.0;
            ensure!(
                v.len() >= languages * dim,
                "lang_dec.weight lacks a language"
            );
            Some(v)
        } else {
            None
        };
        let durations = if loaded.has_tensor("joiner.duration_linear.weight") {
            let count = loaded.matrix("joiner.duration_linear.weight")?.out_dim;
            Some(linear("joiner.duration_linear", joint, count)?)
        } else {
            None
        };
        let end = if loaded.has_tensor("eou_head.pos") {
            let hidden = loaded.matrix("eou_head.e.0.weight")?.out_dim;
            let predicted = loaded.matrix("eou_head.d.0.weight")?.out_dim;
            let wide = loaded.matrix("eou_head.out.0.weight")?.out_dim;
            Some(EndHead {
                positions: get("eou_head.pos", END_FRAMES * hidden)?,
                frames: linear("eou_head.e.0", config.encoder_dim(), hidden)?,
                attention: linear("eou_head.att", hidden, 1)?,
                predicted: linear("eou_head.d.0", dim, predicted)?,
                hidden: linear("eou_head.out.0", 2 * hidden + predicted, wide)?,
                out: linear("eou_head.out.2", wide, 1)?,
            })
        } else {
            None
        };
        let output = linear("joiner.output_linear", joint, config.vocab_size)?;
        let tokens = (0..languages)
            .map(|l| {
                allowed(config, vocabulary, l)
                    .into_iter()
                    .map(|(first, count)| Tokens {
                        first,
                        out: Linear {
                            w: output.w.rows(first, count),
                            b: output.b.as_ref().map(|b| b[first..first + count].to_vec()),
                        },
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            dim,
            embedding: get("decoder.embedding.weight", config.vocab_size * dim)?,
            context,
            group,
            lstm,
            language,
            encoder_proj: linear("joiner.encoder_proj", config.encoder_dim(), joint)?,
            decoder_proj: linear("joiner.decoder_proj", dim, joint)?,
            tokens,
            durations,
            end,
            blank: config.blank_id as u32,
            banned: vocabulary
                .iter()
                .map(|t| text::token_text(t) == "\"")
                .collect(),
        })
    }

    /// The layer between the encoder and the joiner.
    pub fn encoder_proj(&self) -> &QuantMatrix {
        &self.encoder_proj.w
    }

    /// Whether it can tell that an utterance is over.
    pub fn hears_ends(&self) -> bool {
        self.end.is_some()
    }

    pub fn frames(&self, backend: &dyn Backend, values: Vec<f32>) -> Frames {
        let count = values.len() / self.encoder_proj.w.in_dim;
        Frames {
            projected: nn::apply(backend, &values, count, &self.encoder_proj),
            values,
            count,
        }
    }

    /// The predictor before anything is written.
    fn start(&self, backend: &dyn Backend, language: usize) -> State {
        let empty = State {
            token: self.blank,
            hidden: vec![0.0; self.dim],
            cell: vec![0.0; self.dim],
            predicted: Vec::new(),
            projected: Vec::new(),
        };
        self.predict(backend, &empty, self.blank, language)
    }

    fn predict(&self, backend: &dyn Backend, before: &State, token: u32, language: usize) -> State {
        let dim = self.dim;
        let embedded = |t: u32| &self.embedding[t as usize * dim..][..dim];
        let (previous, current) = (embedded(before.token), embedded(token));
        let mut predicted: Vec<f32> = self
            .context
            .chunks_exact(2 * self.group)
            .enumerate()
            .map(|(o, kernel)| {
                let from = o / self.group * self.group;
                let sum: f32 = kernel
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .enumerate()
                    .map(|(i, k)| previous[from + i] * k[0] + current[from + i] * k[1])
                    .sum();
                sum.max(0.0)
            })
            .collect();
        if let Some(table) = &self.language {
            tensor::add_inplace(&mut predicted, &table[language * dim..][..dim]);
        }
        let (mut hidden, mut cell) = (Vec::new(), Vec::new());
        if let Some(lstm) = &self.lstm {
            let mut gates = nn::apply(backend, current, 1, &lstm.input);
            let recurrent = nn::apply(backend, &before.hidden, 1, &lstm.recurrent);
            tensor::add_inplace(&mut gates, &recurrent);
            cell = before.cell.clone();
            hidden = vec![0.0; dim];
            for j in 0..dim {
                let gate = |g: usize| gates[g * dim + j];
                cell[j] =
                    tensor::sigmoid(gate(1)) * cell[j] + tensor::sigmoid(gate(0)) * gate(2).tanh();
                hidden[j] = tensor::sigmoid(gate(3)) * cell[j].tanh();
            }
            let branch = nn::apply(backend, &hidden, 1, &lstm.proj);
            tensor::axpy_inplace(&mut predicted, &branch, lstm.gate);
        }
        State {
            token,
            hidden,
            cell,
            projected: nn::apply(backend, &predicted, 1, &self.decoder_proj),
            predicted,
        }
    }

    /// What a frame and a prediction score together.
    fn joint(
        &self,
        backend: &dyn Backend,
        frame: &[f32],
        predicted: &[f32],
        language: usize,
    ) -> Result<Scores> {
        let joined: Vec<f32> = frame
            .iter()
            .zip(predicted)
            .map(|(a, b)| (a + b).tanh())
            .collect();
        let mut tokens: Vec<(f32, u32)> = Vec::new();
        for run in &self.tokens[language] {
            let scores = nn::apply(backend, &joined, 1, &run.out);
            let ids = run.first..;
            tokens.extend(
                scores
                    .into_iter()
                    .zip(ids)
                    .filter(|(_, id)| !self.banned[*id])
                    .map(|(s, id)| (s, id as u32)),
            );
        }
        let total = log_sum_exp(tokens.iter().map(|t| t.0));
        // One more than the texts kept: a blank that lasts no frame and one
        // that lasts one are the same text.
        let keep = (BEAMS + 1).min(tokens.len());
        if keep < tokens.len() {
            tokens.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
            tokens.truncate(keep);
        }
        tokens.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        tokens.iter_mut().for_each(|t| t.0 -= total);
        let mut durations = match &self.durations {
            Some(d) => nn::apply(backend, &joined, 1, d),
            None => vec![0.0],
        };
        let all = log_sum_exp(durations.iter().copied());
        ensure!(
            total.is_finite() && all.is_finite(),
            "the decoder computed scores that are not finite"
        );
        durations.iter_mut().for_each(|d| *d -= all);
        Ok((tokens, durations))
    }

    /// The best text of `frames`, going on from `from`. Texts stand at
    /// different frames, as a token may skip some: the ones furthest behind
    /// are extended first, the best of them first, until enough texts that
    /// have left the frame are better than the best still on it.
    pub fn decode(
        &self,
        backend: &dyn Backend,
        frames: &Frames,
        language: usize,
        from: Option<&State>,
    ) -> Result<Decoded> {
        let state = match from {
            Some(state) => state.clone(),
            None => self.start(backend, language),
        };
        let predicted = |h: &Hypothesis| -> State {
            let p = &h.prediction;
            p.state
                .get_or_init(|| {
                    // Its text was extended, so the one before is computed.
                    let before = p.before.as_ref().and_then(|b| b.state.get());
                    let before = before.expect("a prediction follows a computed one");
                    self.predict(backend, before, p.token, language)
                })
                .clone()
        };
        let mut beam = vec![Hypothesis {
            last: None,
            text: 0,
            score: 0.0,
            frame: 0,
            here: 0,
            prediction: Rc::new(Prediction {
                before: None,
                token: state.token,
                state: OnceCell::from(state),
            }),
        }];
        let width = self.decoder_proj.w.out_dim;
        loop {
            let frame = beam.iter().map(|h| h.frame).min().unwrap_or(frames.count);
            if frame >= frames.count {
                break;
            }
            let (mut active, ahead): (Vec<_>, Vec<_>) =
                beam.into_iter().partition(|h| h.frame == frame);
            beam = ahead;
            while let Some(h) = take_best(&mut active) {
                if beam.iter().filter(|o| o.score > h.score).count() >= BEAMS {
                    beam.retain(|o| o.score > h.score);
                    break;
                }
                let state = predicted(&h);
                let (tokens, durations) = self.joint(
                    backend,
                    &frames.projected[frame * width..][..width],
                    &state.projected,
                    language,
                )?;
                for &(score, token) in &tokens {
                    let blank = token == self.blank;
                    let mut next = h.clone();
                    if !blank {
                        next.last = Some(Rc::new(Written {
                            token,
                            before: h.last.clone(),
                        }));
                        next.text = extend(h.text, token);
                        next.prediction = Rc::new(Prediction {
                            before: Some(h.prediction.clone()),
                            token,
                            state: OnceCell::new(),
                        });
                    }
                    for (duration, d) in durations.iter().enumerate() {
                        let full = h.here + 1 == MAX_TOKENS_A_FRAME;
                        let step = if blank || full {
                            duration.max(1)
                        } else {
                            duration
                        };
                        let candidate = Hypothesis {
                            score: h.score + (score + d) as f64,
                            frame: (frame + step).min(frames.count),
                            here: if step == 0 { h.here + 1 } else { 0 },
                            ..next.clone()
                        };
                        let pool = if step == 0 { &mut active } else { &mut beam };
                        merge(pool, candidate);
                    }
                }
            }
        }
        let best = take_best(&mut beam).context("the search kept no text")?;
        let state = predicted(&best);
        let mut tokens = Vec::new();
        let mut last = &best.last;
        while let Some(written) = last {
            tokens.push(written.token);
            last = &written.before;
        }
        tokens.reverse();
        Ok(Decoded { tokens, state })
    }

    /// Whether the speaker has finished at the end of `frames`, `state`
    /// being the predictor there. `false` in a pack that cannot tell.
    pub fn ended(&self, backend: &dyn Backend, frames: &Frames, state: &State) -> bool {
        let Some(head) = &self.end else {
            return false;
        };
        let relu = |mut x: Vec<f32>| {
            x.iter_mut().for_each(|v| *v = v.max(0.0));
            x
        };
        let used = frames.count.min(END_FRAMES);
        let dim = head.frames.w.in_dim;
        let recent = &frames.values[(frames.count - used) * dim..];
        let mut h = relu(nn::apply(backend, recent, used, &head.frames));
        let hidden = h.len() / used;
        // Shorter sound stands at the end of the two seconds.
        tensor::add_inplace(&mut h, &head.positions[(END_FRAMES - used) * hidden..]);
        let mut weights = nn::apply(backend, &h, used, &head.attention);
        tensor::softmax_inplace(&mut weights);
        let mut x = vec![0.0f32; hidden];
        for (row, w) in h.chunks_exact(hidden).zip(&weights) {
            tensor::axpy_inplace(&mut x, row, *w);
        }
        x.extend_from_slice(&h[(used - 1) * hidden..]);
        x.extend(relu(nn::apply(
            backend,
            &state.predicted,
            1,
            &head.predicted,
        )));
        let x = relu(nn::apply(backend, &x, 1, &head.hidden));
        nn::apply(backend, &x, 1, &head.out)[0] > 0.0
    }
}

/// The runs `(first, count)` of tokens `language` may write: the shared
/// ones, its own, and English, whose words turn up in every language. A
/// language with no tokens of its own writes the first one's.
fn allowed(config: &Config, vocabulary: &[String], language: usize) -> Vec<(usize, usize)> {
    let count = config.tokens_per_language;
    let first = |l: usize| config.shared_tokens + l * count;
    let named = vocabulary[first(language)..][..count]
        .iter()
        .any(|t| t != "<unused>");
    let own = if named { language } else { 0 };
    let mut runs = vec![(0, config.shared_tokens)];
    for (l, code) in config.languages.iter().enumerate() {
        if l != own && code != "en" {
            continue;
        }
        match runs.last_mut() {
            Some((from, n)) if *from + *n == first(l) => *n += count,
            _ => runs.push((first(l), count)),
        }
    }
    runs
}

fn take_best(pool: &mut Vec<Hypothesis>) -> Option<Hypothesis> {
    let mut best = 0;
    for (i, h) in pool.iter().enumerate() {
        if h.score > pool[best].score {
            best = i;
        }
    }
    (!pool.is_empty()).then(|| pool.swap_remove(best))
}

/// Adds `h`, or its probability to the same text at the same frame.
fn merge(pool: &mut Vec<Hypothesis>, h: Hypothesis) {
    let same = pool
        .iter_mut()
        .find(|o| o.frame == h.frame && o.text == h.text);
    let Some(other) = same else {
        pool.push(h);
        return;
    };
    let (high, low) = (other.score.max(h.score), other.score.min(h.score));
    if h.score > other.score {
        *other = h;
    }
    other.score = high + (low - high).exp().ln_1p();
}

fn extend(hash: u64, token: u32) -> u64 {
    let hash = (hash ^ token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    hash ^ (hash >> 32)
}

fn log_sum_exp(values: impl Iterator<Item = f32> + Clone) -> f32 {
    let max = values.clone().fold(f32::NEG_INFINITY, f32::max);
    max + values.map(|v| (v - max).exp()).sum::<f32>().ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hypothesis(text: u64, frame: usize, score: f64) -> Hypothesis {
        Hypothesis {
            last: None,
            text,
            score,
            frame,
            here: 0,
            prediction: Rc::new(Prediction {
                before: None,
                token: 0,
                state: OnceCell::new(),
            }),
        }
    }

    #[test]
    fn the_same_text_at_the_same_frame_adds_up() {
        let mut pool = vec![hypothesis(1, 3, 0.25f64.ln())];
        merge(&mut pool, hypothesis(1, 3, 0.5f64.ln()));
        merge(&mut pool, hypothesis(1, 4, 0.1f64.ln()));
        merge(&mut pool, hypothesis(2, 3, 0.1f64.ln()));
        assert_eq!(pool.len(), 3);
        assert!((pool[0].score.exp() - 0.75).abs() < 1e-9);
        assert_eq!(take_best(&mut pool).unwrap().text, 1);
        assert_eq!(pool.len(), 2);
    }

    #[test]
    fn a_language_writes_its_own_tokens_and_english() {
        let config = Config::test(&["ru", "en", "uk", "xx"], 4, 2);
        let mut vocabulary = vec!["a".to_string(); 12];
        vocabulary[10] = "<unused>".to_string();
        vocabulary[11] = "<unused>".to_string();
        let runs = |l| allowed(&config, &vocabulary, l);
        assert_eq!(runs(0), vec![(0, 8)]);
        assert_eq!(runs(1), vec![(0, 4), (6, 2)]);
        assert_eq!(runs(2), vec![(0, 4), (6, 4)]);
        // No tokens of its own: the first language's.
        assert_eq!(runs(3), vec![(0, 8)]);
    }

    #[test]
    fn scores_normalise_without_overflow() {
        let total = log_sum_exp([1000.0f32, 1000.0].into_iter());
        assert!((total - 1000.0 - 2f32.ln()).abs() < 1e-3);
        assert!(log_sum_exp([f32::NAN, 1.0].into_iter()).is_nan());
    }
}
