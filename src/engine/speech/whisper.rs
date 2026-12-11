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

//! Whisper (`whisper`): the shared audio encoder ([`super::encoder`])
//! and Whisper's own text decoder.
//!
//! The decoder is a pre-norm transformer over learned positions
//! (`token_embd`, `position_embd`, `blk.N.*`, `output_norm`) that attends
//! to its own tokens and, through `blk.N.cross_attn_*`, to the encoder's
//! frames; its output head is the token embedding. It writes greedily
//! from `<|startoftranscript|> <|lang|> <|transcribe|> <|notimestamps|>`,
//! the language detected from the first window unless one is given.
//! The encoder and the cross-attention keys and values it feeds may run on
//! a device; the decoder's one-row steps stay where the model was loaded.
//! Longer sound is cut into back-to-back thirty-second windows; a window
//! the model calls silent (`<|nospeech|>`) is not decoded.

use super::encoder::AudioEncoder;
use super::nn::{self, Attn, Ffn, Norm};
use super::{Options, Recognizer, Segment, Timings, Transcript, mel, wav};
use crate::engine::audio::{meta, stack};
use crate::engine::backend::{Backend, MatmulOp};
use crate::engine::loader::{LoadedModel, QuantMatrix};
use crate::engine::tensor;
use crate::engine::tokenizer::Tokenizer;
use anyhow::{Context, Result, anyhow, ensure};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub const ARCH: &str = "whisper";

/// A window whose no-speech probability is above this is silent.
pub const NO_SPEECH_THRESHOLD: f32 = 0.6;

struct Block {
    attn: Attn,
    cross: Attn,
    ffn: Ffn,
}

struct Ids {
    sot: u32,
    eot: u32,
    transcribe: u32,
    no_timestamps: u32,
    /// `<|nospeech|>`, `<|nocaptions|>` in older checkpoints.
    no_speech: Option<u32>,
    /// `(code, id)` for every `<|xx|>` between `sot` and `<|translate|>`.
    languages: Vec<(String, u32)>,
}

pub struct Whisper {
    backend: Arc<dyn Backend>,
    encoder_backend: Arc<dyn Backend>,
    tokenizer: Tokenizer,
    encoder: AudioEncoder,
    dim: usize,
    heads: usize,
    token_embd: QuantMatrix,
    pos: Vec<f32>,
    blocks: Vec<Block>,
    norm: Norm,
    ids: Ids,
    text_ctx: usize,
    suppress: Vec<u32>,
    begin_suppress: Vec<u32>,
}

impl Whisper {
    pub fn load(path: &Path, loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let gguf = crate::gguf::GgufFile::open(path)
            .with_context(|| format!("reading {}", path.display()))?;
        let tokenizer = Tokenizer::from_gguf(&gguf).context("building the tokenizer")?;
        drop(gguf);
        let need = |k: &str| -> Result<usize> {
            meta::u64(loaded, &format!("{ARCH}.{k}"))
                .map(|v| v as usize)
                .ok_or_else(|| anyhow!("missing {ARCH}.{k}"))
        };
        let encoder = AudioEncoder::load(loaded, ARCH)?;
        let dim = encoder.dim;
        let text_ctx = need("context_length")?;
        let mut blocks = Vec::new();
        for i in 0..need("block_count")? {
            let p = format!("blk.{i}");
            blocks.push(Block {
                attn: nn::attn(loaded, &format!("{p}.attn"), "output", dim)?,
                cross: nn::attn(loaded, &format!("{p}.cross_attn"), "output", dim)?,
                ffn: nn::ffn(loaded, &p, dim)?,
            });
        }
        let token_embd = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        ensure!(
            token_embd.in_dim == dim,
            "the token embedding is {} wide, the audio encoder {dim}",
            token_embd.in_dim
        );

        let find = |text: &str| -> Result<u32> {
            (0..tokenizer.vocab_size() as u32)
                .find(|&id| tokenizer.token_text(id) == Some(text))
                .ok_or_else(|| anyhow!("the vocabulary has no {text}"))
        };
        let sot = need("decoder_start_token_id")? as u32;
        let translate = find("<|translate|>")?;
        let languages = (sot + 1..translate)
            .filter_map(|id| {
                let t = tokenizer.token_text(id)?;
                let code = t.strip_prefix("<|")?.strip_suffix("|>")?;
                Some((code.to_string(), id))
            })
            .collect();
        let ids = Ids {
            sot,
            eot: need("eos_token_id")? as u32,
            transcribe: find("<|transcribe|>")?,
            no_timestamps: find("<|notimestamps|>")?,
            no_speech: find("<|nospeech|>")
                .or_else(|_| find("<|nocaptions|>"))
                .ok(),
            languages,
        };
        let list = |k: &str| {
            meta::u64_array(loaded, &format!("{ARCH}.{k}"))
                .unwrap_or_default()
                .into_iter()
                .map(|v| v as u32)
                .collect()
        };
        Ok(Self {
            heads: need("attention.head_count")?,
            pos: nn::vector(loaded, "position_embd.weight", text_ctx * dim)?,
            norm: nn::norm(loaded, "output_norm", dim)?,
            suppress: list("suppress_tokens"),
            begin_suppress: list("begin_suppress_tokens"),
            encoder,
            dim,
            blocks,
            token_embd,
            ids,
            text_ctx,
            tokenizer,
            encoder_backend: backend.clone(),
            backend,
        })
    }

    /// Runs `tokens` through the decoder after what `self_kv` holds and
    /// returns the logits of the last one.
    fn step(
        &self,
        tokens: &[u32],
        self_kv: &mut [(Vec<f32>, Vec<f32>)],
        cross: &[(Vec<f32>, Vec<f32>)],
        start: usize,
    ) -> Vec<f32> {
        let backend = self.backend.as_ref();
        let (d, n) = (self.dim, tokens.len());
        let hd = d / self.heads;
        let mut h: Vec<f32> = tokens
            .iter()
            .enumerate()
            .flat_map(|(i, &id)| {
                let mut row = self.token_embd.row(id as usize);
                tensor::add_inplace(&mut row, &self.pos[(start + i) * d..][..d]);
                row
            })
            .collect();
        let shape = stack::AttentionShape {
            heads: self.heads,
            kv_heads: self.heads,
            head_dim: hd,
            window: None,
        };
        for (l, b) in self.blocks.iter().enumerate() {
            let x = nn::layer_norm(&h, d, &b.attn.norm);
            let q = nn::apply(backend, &x, n, &b.attn.q);
            let k = nn::apply(backend, &x, n, &b.attn.k);
            let v = nn::apply(backend, &x, n, &b.attn.v);
            self_kv[l].0.extend_from_slice(&k);
            self_kv[l].1.extend_from_slice(&v);
            let a = stack::causal_attention(&q, n, &self_kv[l].0, &self_kv[l].1, start, shape);
            let o = nn::apply(backend, &a, n, &b.attn.o);
            tensor::add_inplace(&mut h, &o);

            let x = nn::layer_norm(&h, d, &b.cross.norm);
            let q = nn::apply(backend, &x, n, &b.cross.q);
            let (ck, cv) = &cross[l];
            let a = nn::full_attention(&q, n, ck, cv, ck.len() / d, self.heads, hd);
            let o = nn::apply(backend, &a, n, &b.cross.o);
            tensor::add_inplace(&mut h, &o);

            nn::feed_forward(backend, &mut h, n, d, &b.ffn);
        }
        let last = nn::layer_norm(&h[(n - 1) * d..], d, &self.norm);
        backend
            .matmul_batch(&[MatmulOp {
                x: &last,
                n_tokens: 1,
                w: &self.token_embd,
            }])
            .pop()
            .expect("one op")
    }

    /// Thirty seconds or less: the text, the language it was heard in, and
    /// how likely it is that nothing was said.
    fn window(
        &self,
        audio: &[f32],
        language: Option<&str>,
        full_windows: bool,
        timings: &mut Timings,
    ) -> Result<(String, String, f32)> {
        let backend = self.encoder_backend.as_ref();
        let n = self.encoder.positions_for(audio.len(), full_windows);
        let enc = self.encoder.encode(backend, audio, n, timings);
        let started = Instant::now();
        let cross: Vec<(Vec<f32>, Vec<f32>)> = self
            .blocks
            .iter()
            .map(|b| {
                (
                    nn::apply(backend, &enc, n, &b.cross.k),
                    nn::apply(backend, &enc, n, &b.cross.v),
                )
            })
            .collect();
        timings.add("cross k/v", started.elapsed());
        timings.encode += started.elapsed();

        let started = Instant::now();
        let mut kv = vec![(Vec::new(), Vec::new()); self.blocks.len()];
        let first = self.step(&[self.ids.sot], &mut kv, &cross, 0);
        let no_speech = self
            .ids
            .no_speech
            .map_or(0.0, |id| probability(&first, id as usize));
        let lang = match language {
            Some(code) => self
                .ids
                .languages
                .iter()
                .find(|(c, _)| c == code)
                .cloned()
                .ok_or_else(|| anyhow!("the model does not know the language {code:?}"))?,
            None => self
                .ids
                .languages
                .iter()
                .max_by(|a, b| first[a.1 as usize].total_cmp(&first[b.1 as usize]))
                .cloned()
                .ok_or_else(|| anyhow!("the model has no languages"))?,
        };
        if no_speech > NO_SPEECH_THRESHOLD {
            timings.decode += started.elapsed();
            return Ok((String::new(), lang.0, no_speech));
        }
        let prompt = [lang.1, self.ids.transcribe, self.ids.no_timestamps];
        let mut logits = self.step(&prompt, &mut kv, &cross, 1);
        let mut pos = 1 + prompt.len();
        let mut out: Vec<u32> = Vec::new();
        let limit = self.text_ctx / 2;
        while out.len() < limit && pos < self.text_ctx {
            for &id in &self.suppress {
                if let Some(v) = logits.get_mut(id as usize) {
                    *v = f32::NEG_INFINITY;
                }
            }
            if out.is_empty() {
                for &id in &self.begin_suppress {
                    if let Some(v) = logits.get_mut(id as usize) {
                        *v = f32::NEG_INFINITY;
                    }
                }
            }
            for v in logits.iter_mut().skip(self.ids.eot as usize + 1) {
                *v = f32::NEG_INFINITY;
            }
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(self.ids.eot);
            if next == self.ids.eot {
                break;
            }
            out.push(next);
            logits = self.step(&[next], &mut kv, &cross, pos);
            pos += 1;
        }
        timings.decode += started.elapsed();
        timings.tokens += out.len();
        Ok((
            self.tokenizer.decode(&out).trim().to_string(),
            lang.0,
            no_speech,
        ))
    }
}

/// `softmax(logits)[id]`.
fn probability(logits: &[f32], id: usize) -> f32 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - max).exp()).sum();
    logits.get(id).map_or(0.0, |&v| (v - max).exp() / sum)
}

impl Recognizer for Whisper {
    fn family(&self) -> &'static str {
        ARCH
    }

    fn languages(&self) -> Vec<String> {
        self.ids.languages.iter().map(|(c, _)| c.clone()).collect()
    }

    fn encoder_matrices(&self) -> Vec<&QuantMatrix> {
        let mut m = self.encoder.matrices();
        m.extend(
            self.blocks
                .iter()
                .flat_map(|b| [&b.cross.k.w, &b.cross.v.w]),
        );
        m
    }

    fn encoder_working_bytes(&self) -> u64 {
        self.encoder.working_bytes()
    }

    fn run_encoder_on(&mut self, backend: Arc<dyn Backend>) {
        self.encoder_backend = backend;
    }

    fn transcribe(&self, audio: &[f32], options: &Options) -> Result<Transcript> {
        let mut timings = Timings::default();
        let mut segments = Vec::new();
        let mut heard = options.language.clone();
        let rate = wav::SAMPLE_RATE as f32;
        for (i, chunk) in audio.chunks(mel::CHUNK_SAMPLES).enumerate() {
            let (text, lang, no_speech) =
                self.window(chunk, heard.as_deref(), options.full_windows, &mut timings)?;
            if no_speech <= NO_SPEECH_THRESHOLD {
                heard.get_or_insert(lang);
            }
            let start = (i * mel::CHUNK_SAMPLES) as f32 / rate;
            segments.push(Segment {
                start,
                end: start + chunk.len() as f32 / rate,
                text,
                no_speech,
            });
        }
        Ok(Transcript {
            text: segments
                .iter()
                .map(|s| s.text.as_str())
                .filter(|t| !t.is_empty())
                .collect::<Vec<_>>()
                .join(" "),
            segments,
            language: heard.unwrap_or_default(),
            seconds: audio.len() as f32 / wav::SAMPLE_RATE as f32,
            timings,
        })
    }
}
