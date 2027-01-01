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

//! TinyASR (`tinyasr`): small packs of one to four languages, with
//! punctuation and capitals.
//!
//! The file is laid out as an `audiocpp` pack: `general.architecture` says
//! so, the family is `audiocpp.model_spec.family`, and the
//! configuration and the vocabulary are JSON files embedded in the
//! metadata. Its tensors are a Zipformer2 encoder ([`encoder`]), a
//! transducer ([`decoder`]) and a voice activity detector
//! ([`super::silero`]) that says where to cut the sound ([`spans`]).
//!
//! The model is told the language and never detects it.

mod decoder;
mod encoder;
mod spans;
mod text;

use super::silero::{self, Silero};
use super::{Options, Recognizer, Segment, Timings, Transcript, fbank, resolve_language, wav};
use crate::engine::audio::meta;
use crate::engine::backend::Backend;
use crate::engine::loader::{LoadedModel, QuantMatrix};
use anyhow::{Context, Result, anyhow, ensure};
use decoder::{Decoder, State};
use encoder::Encoder;
use serde::Deserialize;
use spans::{End, Planner};
use std::sync::Arc;
use std::time::Instant;

pub const ARCH: &str = crate::model_spec::TINYASR_ARCHITECTURE;

/// Louder samples are not sound scaled to ±1.
const MAX_AMPLITUDE: f32 = 1000.0;

/// `config.json`; the lists have one value per encoder stack.
#[derive(Debug, Deserialize)]
struct Config {
    model_type: String,
    languages: Vec<String>,
    /// Speech probabilities a region starts and ends at.
    #[serde(default = "default_vad_on")]
    vad_on: f32,
    #[serde(default = "default_vad_off")]
    vad_off: f32,
    vocab_size: usize,
    shared_tokens: usize,
    tokens_per_language: usize,
    blank_id: usize,
    context_size: usize,
    decoder_dim: usize,
    joiner_dim: usize,
    pos_dim: usize,
    num_encoder_layers: Vec<usize>,
    downsampling_factors: Vec<usize>,
    encoder_dims: Vec<usize>,
    num_heads: Vec<usize>,
    query_head_dims: Vec<usize>,
    value_head_dims: Vec<usize>,
    pos_head_dims: Vec<usize>,
    cnn_module_kernels: Vec<usize>,
}

fn default_vad_on() -> f32 {
    0.5
}

fn default_vad_off() -> f32 {
    0.35
}

impl Config {
    fn check(&self) -> Result<()> {
        ensure!(
            self.model_type == "tinyasr_zipformer2_tdt",
            "{:?} is not a TinyASR model orangu reads",
            self.model_type
        );
        ensure!(
            self.context_size == 2,
            "the predictor reads {} tokens, expected 2",
            self.context_size
        );
        ensure!(
            !self.languages.is_empty()
                && self.blank_id < self.shared_tokens
                && self.tokens_per_language > 0
                && self.vocab_size
                    == self.shared_tokens + self.languages.len() * self.tokens_per_language,
            "the vocabulary does not divide into the languages"
        );
        ensure!(
            0.0 < self.vad_off && self.vad_off <= self.vad_on && self.vad_on < 1.0,
            "the voice activity thresholds are inconsistent"
        );
        let stacks = self.encoder_dims.len();
        let lists = [
            &self.num_encoder_layers,
            &self.downsampling_factors,
            &self.encoder_dims,
            &self.num_heads,
            &self.query_head_dims,
            &self.value_head_dims,
            &self.pos_head_dims,
            &self.cnn_module_kernels,
        ];
        ensure!(
            stacks > 0
                && lists
                    .iter()
                    .all(|l| l.len() == stacks && l.iter().all(|&v| v > 0))
                && self.downsampling_factors[0] == 1
                && self.decoder_dim > 0
                && self.joiner_dim > 0
                && self.pos_dim >= 2
                && self.pos_dim.is_multiple_of(2),
            "the encoder's configuration is inconsistent"
        );
        Ok(())
    }

    /// The width of the encoder's output.
    fn encoder_dim(&self) -> usize {
        self.encoder_dims.iter().copied().max().unwrap_or(0)
    }

    #[cfg(test)]
    fn test(languages: &[&str], shared_tokens: usize, tokens_per_language: usize) -> Self {
        Self {
            model_type: "tinyasr_zipformer2_tdt".to_string(),
            languages: languages.iter().map(|l| l.to_string()).collect(),
            vad_on: default_vad_on(),
            vad_off: default_vad_off(),
            vocab_size: shared_tokens + languages.len() * tokens_per_language,
            shared_tokens,
            tokens_per_language,
            blank_id: 0,
            context_size: 2,
            decoder_dim: 8,
            joiner_dim: 8,
            pos_dim: 8,
            num_encoder_layers: vec![1, 1],
            downsampling_factors: vec![1, 2],
            encoder_dims: vec![8, 16],
            num_heads: vec![2, 2],
            query_head_dims: vec![4, 4],
            value_head_dims: vec![4, 4],
            pos_head_dims: vec![2, 2],
            cnn_module_kernels: vec![3, 3],
        }
    }
}

/// Whether `loaded` is a TinyASR file, whatever its architecture says.
pub fn is_family(loaded: &LoadedModel) -> bool {
    crate::model_spec::is_tinyasr(|key| meta::string(loaded, key))
}

/// The file called `name` among those embedded in the metadata.
fn embedded(loaded: &LoadedModel, name: &str) -> Result<Vec<u8>> {
    let key = |k: &str| format!("audiocpp.embedded_files.{k}");
    let names = meta::strings(loaded, &key("names")).unwrap_or_default();
    let offsets = meta::u64_array(loaded, &key("offsets")).unwrap_or_default();
    let data = meta::u64_array(loaded, &key("data")).unwrap_or_default();
    let at = names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| anyhow!("the model embeds no {name}"))?;
    let bounds = offsets.get(at).zip(offsets.get(at + 1));
    let bytes = bounds
        .and_then(|(&from, &to)| data.get(from as usize..to as usize))
        .ok_or_else(|| anyhow!("the embedded {name} lies outside the embedded files"))?;
    Ok(bytes.iter().map(|&b| b as u8).collect())
}

pub struct TinyAsr {
    backend: Arc<dyn Backend>,
    config: Config,
    vocabulary: Vec<String>,
    /// `[languages, first stack]`.
    languages: Vec<f32>,
    encoder: Encoder,
    decoder: Decoder,
    vad: Silero,
}

/// The utterance being written, across the spans the length limit cuts it
/// into.
#[derive(Default)]
struct Utterance {
    start: Option<usize>,
    tokens: Vec<u32>,
    state: Option<State>,
}

impl TinyAsr {
    pub fn load(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let config: Config = serde_json::from_slice(&embedded(loaded, "config.json")?)
            .context("reading the embedded config.json")?;
        config.check()?;
        let vocabulary: Vec<String> = serde_json::from_slice(&embedded(loaded, "tokens.json")?)
            .context("reading the embedded tokens.json")?;
        ensure!(
            vocabulary.len() == config.vocab_size,
            "the vocabulary has {} tokens, expected {}",
            vocabulary.len(),
            config.vocab_size
        );
        let languages = loaded.tensor("lang_embed.weight")?.0;
        ensure!(
            languages.len() >= config.languages.len() * config.encoder_dims[0],
            "lang_embed.weight lacks a language"
        );
        Ok(Self {
            encoder: Encoder::load(loaded, &config)?,
            decoder: Decoder::load(loaded, &config, &vocabulary)?,
            vad: Silero::load(loaded, "vad/")?,
            languages,
            vocabulary,
            config,
            backend,
        })
    }

    /// The place of the language to write in, which has to be named when
    /// the pack has more than one.
    fn language(&self, wanted: Option<&str>) -> Result<usize> {
        let known = &self.config.languages;
        let found = match wanted {
            Some(code) => resolve_language(known, code),
            None => known.first().filter(|_| known.len() == 1),
        };
        found
            .and_then(|code| known.iter().position(|k| k == code))
            .ok_or_else(|| match wanted {
                Some(code) => anyhow!("the model does not know the language {code:?}"),
                None => anyhow!(super::language_needed(known)),
            })
    }
}

impl Recognizer for TinyAsr {
    fn family(&self) -> &'static str {
        ARCH
    }

    fn languages(&self) -> Vec<String> {
        self.config.languages.clone()
    }

    fn detects_language(&self) -> bool {
        self.config.languages.len() == 1
    }

    fn encoder_matrices(&self) -> Vec<&QuantMatrix> {
        let mut m = self.encoder.matrices();
        m.push(self.decoder.encoder_proj());
        m
    }

    /// Its linears are so small that the round trips to a device cost more
    /// than the arithmetic.
    fn encoder_needs_cpu(&self) -> bool {
        true
    }

    fn encoder_working_bytes(&self) -> u64 {
        0
    }

    fn run_encoder_on(&mut self, _backend: Arc<dyn Backend>) {}

    fn transcribe(&self, audio: &[f32], options: &Options) -> Result<Transcript> {
        // Written so that a NaN is refused too.
        ensure!(
            audio.iter().all(|v| v.abs() <= MAX_AMPLITUDE),
            "the sound has samples that are not finite or far beyond ±1"
        );
        let language = self.language(options.language.as_deref())?;
        let first = self.config.encoder_dims[0];
        let embedding = &self.languages[language * first..][..first];
        let backend = self.backend.as_ref();
        let rate = wav::SAMPLE_RATE as f32;
        let mut tm = Timings::default();

        let started = Instant::now();
        let probabilities = self.vad.probabilities(audio);
        let (on, off) = (self.config.vad_on, self.config.vad_off);
        let speech = silero::regions(&probabilities, audio.len(), on, off);
        tm.add("voice activity", started.elapsed());

        let mut segments = Vec::new();
        let mut open = Utterance::default();
        let mut planner = Planner::new(audio, &speech, self.decoder.hears_ends());
        while let Some(span) = planner.next() {
            let started = Instant::now();
            let mut sound = audio[span.samples.clone()].to_vec();
            sound.resize(sound.len().max(encoder::MIN_FRAMES * fbank::HOP), 0.0);
            let mel = fbank::log_mel(&sound);
            tm.mel += started.elapsed();

            let started = Instant::now();
            let values = self.encoder.encode(backend, &mel, embedding);
            tm.positions += values.len() / self.encoder.dim;
            let frames = self.decoder.frames(backend, values);
            tm.encode += started.elapsed();
            tm.add("encoder", started.elapsed());

            let started = Instant::now();
            let decoded = self
                .decoder
                .decode(backend, &frames, language, open.state.as_ref())?;
            let ended = match span.end {
                End::Final => true,
                End::Limit => false,
                End::Pause => self.decoder.ended(backend, &frames, &decoded.state),
            };
            tm.decode += started.elapsed();
            planner.heard(&span, ended);
            if span.end == End::Pause && !ended {
                // Heard again, up to the next pause.
                continue;
            }
            tm.tokens += decoded.tokens.len();
            open.start.get_or_insert(span.samples.start);
            open.tokens.extend(decoded.tokens);
            if !ended {
                open.state = Some(decoded.state);
                continue;
            }
            let done = std::mem::take(&mut open);
            let text = text::sentence(&self.vocabulary, &done.tokens, self.decoder.hears_ends());
            if !text.is_empty() {
                segments.push(Segment {
                    start: done.start.unwrap_or(span.samples.start) as f32 / rate,
                    end: span.samples.end as f32 / rate,
                    text,
                    no_speech: 0.0,
                });
            }
        }
        Ok(Transcript {
            text: segments
                .iter()
                .map(|s| s.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            segments,
            language: self.config.languages[language].clone(),
            seconds: audio.len() as f32 / rate,
            timings: tm,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_configuration_must_fit_its_vocabulary_and_stacks() {
        assert!(Config::test(&["en", "ru"], 4, 8).check().is_ok());
        let mut config = Config::test(&["en", "ru"], 4, 8);
        config.vocab_size += 1;
        assert!(config.check().is_err());
        let mut config = Config::test(&["en"], 4, 8);
        config.num_heads.pop();
        assert!(config.check().is_err());
        let mut config = Config::test(&["en"], 4, 8);
        config.vad_off = 0.9;
        assert!(config.check().is_err());
    }
}
