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

//! Speech to text: mono 16 kHz sound in, text out.
//!
//! [`load`] opens a speech-to-text GGUF and picks its model family from
//! `general.architecture`; every family is a [`Recognizer`]. What the
//! families share lives beside them: the WAV reader ([`wav`]), the log-mel
//! spectrogram ([`mel`]) and filterbank ([`fbank`]), the layers ([`nn`]),
//! the audio encoder many of them carry ([`encoder`]) and voice activity
//! detection ([`silero`]). Each family's own file holds only what is its
//! own.

pub mod encoder;
pub mod fbank;
pub mod mel;
pub mod nn;
pub mod silero;
pub mod tinyasr;
pub mod wav;
pub mod whisper;

use crate::engine::audio::meta;
use crate::engine::backend::Backend;
use crate::engine::loader::{LoadedModel, QuantMatrix};
use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// The `general.architecture` of every speech-to-text family [`load`] reads.
pub const ARCHITECTURES: &[&str] = &[whisper::ARCH, tinyasr::ARCH];

pub fn is_speech_architecture(architecture: &str) -> bool {
    ARCHITECTURES.contains(&architecture)
}

/// The one of `languages` that `code` names, whatever its case: itself, or
/// the first with its base language (`en-US` is `en`, and `uz` is `uz-Latn`
/// where there is no plain `uz`).
pub fn resolve_language<'a>(languages: &'a [String], code: &str) -> Option<&'a String> {
    let code = code.trim().replace('_', "-");
    let base = |l: &str| l.split('-').next().unwrap_or_default().to_string();
    languages
        .iter()
        .find(|l| l.eq_ignore_ascii_case(&code))
        .or_else(|| {
            let wanted = base(&code);
            languages
                .iter()
                .find(|l| !wanted.is_empty() && base(l).eq_ignore_ascii_case(&wanted))
        })
}

/// What to say when a model that cannot detect the language is not told it.
pub fn language_needed(languages: &[String]) -> String {
    format!(
        "the speech model does not detect the language: set `language` to one of {}",
        languages.join(", ")
    )
}

/// How to transcribe.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The spoken language's code (`en`, `ar`, ...); detected when `None`,
    /// by a model that can.
    pub language: Option<String>,
    /// Encode full thirty-second windows, not only the sound in them.
    pub full_windows: bool,
}

#[derive(Debug, Default, Clone)]
pub struct Timings {
    pub mel: Duration,
    pub encode: Duration,
    pub decode: Duration,
    pub tokens: usize,
    /// Encoder positions, summed over the windows.
    pub positions: usize,
    /// Time by stage, in the order the stages first ran.
    pub stages: Vec<(&'static str, Duration)>,
}

/// One stretch of the sound, in seconds from its start.
#[derive(Debug, Clone)]
pub struct Segment {
    pub start: f32,
    pub end: f32,
    pub text: String,
    /// How likely it is that nothing was said; a silent segment has no text.
    pub no_speech: f32,
}

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
    pub segments: Vec<Segment>,
    pub language: String,
    pub seconds: f32,
    pub timings: Timings,
}

/// A speech-to-text model.
pub trait Recognizer: Send + Sync {
    /// The model family, as `general.architecture` names it.
    fn family(&self) -> &'static str;

    /// The codes of the languages it hears.
    fn languages(&self) -> Vec<String>;

    /// Whether it can do without being told the language.
    fn detects_language(&self) -> bool {
        true
    }

    /// Whether its encoder runs on the CPU whatever device there is.
    fn encoder_needs_cpu(&self) -> bool {
        false
    }

    /// The weights of the encoder and of what reads its output once a
    /// window: what runs on the encoder's backend.
    fn encoder_matrices(&self) -> Vec<&QuantMatrix>;

    /// What the encoder holds besides its weights while it encodes.
    fn encoder_working_bytes(&self) -> u64;

    /// Encodes on `backend` from now on; the rest stays where it was loaded.
    fn run_encoder_on(&mut self, backend: Arc<dyn Backend>);

    /// The text of `audio`, mono at [`wav::SAMPLE_RATE`].
    fn transcribe(&self, audio: &[f32], options: &Options) -> Result<Transcript>;
}

/// The speech-to-text model in `path`.
pub fn load(path: &Path, backend: Arc<dyn Backend>) -> Result<Box<dyn Recognizer>> {
    let loaded =
        LoadedModel::open_companion(path).with_context(|| format!("opening {}", path.display()))?;
    if tinyasr::is_family(&loaded) {
        return Ok(Box::new(
            tinyasr::TinyAsr::load(&loaded, backend)
                .with_context(|| format!("loading {}", path.display()))?,
        ));
    }
    let arch = meta::string(&loaded, "general.architecture").unwrap_or_default();
    match arch.as_str() {
        whisper::ARCH => Ok(Box::new(
            whisper::Whisper::load(path, &loaded, backend)
                .with_context(|| format!("loading {}", path.display()))?,
        )),
        _ => bail!(
            "{} is a {arch:?} model, not a speech-to-text family orangu reads ({})",
            path.display(),
            ARCHITECTURES.join(", ")
        ),
    }
}

/// What a device running a recognizer's encoder holds.
#[derive(Debug, Clone, PartialEq)]
pub struct EncoderFootprint {
    pub weights: u64,
    pub working: u64,
    /// The weights' `ggml_type`s, each once.
    pub types: Vec<u32>,
}

impl EncoderFootprint {
    pub fn of(recognizer: &dyn Recognizer) -> Self {
        let matrices = recognizer.encoder_matrices();
        let mut types: Vec<u32> = matrices.iter().map(|m| m.ggml_type()).collect();
        types.sort_unstable();
        types.dedup();
        Self {
            weights: matrices
                .iter()
                .map(|m| (m.row_bytes() * m.out_dim) as u64)
                .sum(),
            working: recognizer.encoder_working_bytes(),
            types,
        }
    }

    /// Device bytes in all, the weights with the arena's padding.
    pub fn device_bytes(&self) -> u64 {
        self.weights * 105 / 100 + self.working
    }
}

/// A speech-to-text model a server answers with, one transcription at a
/// time.
pub struct Served {
    recognizer: Box<dyn Recognizer>,
    /// The name it is listed under.
    pub name: String,
    pub path: PathBuf,
    busy: Mutex<()>,
}

impl Served {
    pub fn load(path: &Path, name: String, backend: Arc<dyn Backend>) -> Result<Self> {
        Ok(Self {
            recognizer: load(path, backend)?,
            name,
            path: path.to_path_buf(),
            busy: Mutex::new(()),
        })
    }

    pub fn family(&self) -> &'static str {
        self.recognizer.family()
    }

    pub fn encoder_footprint(&self) -> EncoderFootprint {
        EncoderFootprint::of(self.recognizer.as_ref())
    }

    /// The encoder's largest linear, timed on `device` and on the CPU.
    pub fn time_encoder_linear(&self, device: &dyn Backend) -> (Duration, Duration) {
        const ROWS: usize = 512;
        let matrices = self.recognizer.encoder_matrices();
        matrices
            .into_iter()
            .max_by_key(|m| m.in_dim * m.out_dim)
            .map_or_else(Default::default, |m| {
                crate::engine::image::time_linear(m, device, ROWS)
            })
    }

    pub fn run_encoder_on(&mut self, backend: Arc<dyn Backend>) {
        self.recognizer.run_encoder_on(backend);
    }

    pub fn languages(&self) -> Vec<String> {
        self.recognizer.languages()
    }

    pub fn detects_language(&self) -> bool {
        self.recognizer.detects_language()
    }

    pub fn encoder_needs_cpu(&self) -> bool {
        self.recognizer.encoder_needs_cpu()
    }

    pub fn transcribe(&self, audio: &[f32], options: &Options) -> Result<Transcript> {
        let _busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        self.recognizer.transcribe(audio, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_language_is_found_by_its_code_or_its_base() {
        let known: Vec<String> = ["en", "uz-Latn", "uz-Cyrl"].map(str::to_string).to_vec();
        let find = |code: &str| resolve_language(&known, code).map(String::as_str);
        assert_eq!(find("EN"), Some("en"));
        assert_eq!(find("en-US"), Some("en"));
        assert_eq!(find("uz"), Some("uz-Latn"));
        assert_eq!(find("uz_cyrl"), Some("uz-Cyrl"));
        assert_eq!(find("e"), None);
        assert_eq!(find(""), None);
    }
}
