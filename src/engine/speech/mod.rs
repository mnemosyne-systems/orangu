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

//! Speech to text: mono 16 kHz sound in, text out.
//!
//! [`load`] opens a speech-to-text GGUF and picks its model family from
//! `general.architecture`; every family is a [`Recognizer`]. What the
//! families share lives beside them: the WAV reader ([`wav`]), the log-mel
//! spectrogram ([`mel`]), the layers ([`nn`]) and the audio encoder many
//! of them carry ([`encoder`]). Each family's own file holds only what is
//! its own.

pub mod encoder;
pub mod mel;
pub mod nn;
pub mod wav;
pub mod whisper;

use crate::engine::audio::meta;
use crate::engine::backend::Backend;
use crate::engine::loader::LoadedModel;
use anyhow::{Context, Result, bail};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// How to transcribe.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The spoken language's code (`en`, `ar`, ...); detected when `None`.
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

#[derive(Debug, Clone)]
pub struct Transcript {
    pub text: String,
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

    /// The text of `audio`, mono at [`wav::SAMPLE_RATE`].
    fn transcribe(&self, audio: &[f32], options: &Options) -> Result<Transcript>;
}

/// The speech-to-text model in `path`.
pub fn load(path: &Path, backend: Arc<dyn Backend>) -> Result<Box<dyn Recognizer>> {
    let loaded =
        LoadedModel::open_companion(path).with_context(|| format!("opening {}", path.display()))?;
    let arch = meta::string(&loaded, "general.architecture").unwrap_or_default();
    match arch.as_str() {
        whisper::ARCH => Ok(Box::new(
            whisper::Whisper::load(path, &loaded, backend)
                .with_context(|| format!("loading {}", path.display()))?,
        )),
        _ => bail!(
            "{} is a {arch:?} model, not a speech-to-text family orangu reads ({})",
            path.display(),
            whisper::ARCH
        ),
    }
}
