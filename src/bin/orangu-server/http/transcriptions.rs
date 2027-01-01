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

//! Speech to text over HTTP: OpenAI's `POST /v1/audio/transcriptions`,
//! answered by the server's speech model (`engine::speech`), and what
//! `/props` says about it.

use axum::{
    Json,
    extract::{Multipart, State},
    http::{StatusCode, header},
    response::IntoResponse,
};
use serde_json::json;
use std::sync::Arc;

use super::AppState;
use crate::engine::speech::{self, Served, Transcript};

/// OpenAI's upload limit.
pub const BODY_LIMIT: usize = 25 * 1024 * 1024;

fn error(status: StatusCode, message: &str) -> axum::response::Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    Text,
    VerboseJson,
}

impl Format {
    fn parse(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim).filter(|v| !v.is_empty()) {
            None | Some("json") => Ok(Format::Json),
            Some("text") => Ok(Format::Text),
            Some("verbose_json") => Ok(Format::VerboseJson),
            Some(other) => Err(format!(
                "response_format '{other}' is not supported (expected json, text or verbose_json)"
            )),
        }
    }
}

/// A transcription request, read from its form.
#[derive(Debug, Default)]
pub struct Form {
    pub file: Option<Vec<u8>>,
    pub language: Option<String>,
    pub response_format: Option<String>,
}

impl Form {
    /// Takes one field. The rest change nothing and are dropped: `model`, as
    /// a server has one speech model whatever a client calls it, `prompt`,
    /// `temperature`, ...
    pub fn set(&mut self, name: &str, value: Vec<u8>) {
        if name == "file" {
            self.file = Some(value);
            return;
        }
        let text = String::from_utf8_lossy(&value).trim().to_string();
        match name {
            "language" => self.language = Some(text).filter(|l| !l.is_empty()),
            "response_format" => self.response_format = Some(text),
            _ => {}
        }
    }
}

/// What a checked form asks for.
#[derive(Debug)]
pub struct Request {
    pub audio: Vec<f32>,
    pub options: speech::Options,
    pub format: Format,
}

/// `form` checked against the languages the model hears; `detects` is
/// whether it can do without being told which.
pub fn check(form: Form, languages: &[String], detects: bool) -> Result<Request, String> {
    let format = Format::parse(form.response_format.as_deref())?;
    let language = match form.language {
        Some(code) => Some(
            speech::resolve_language(languages, &code)
                .cloned()
                .ok_or_else(|| format!("the speech model does not know the language '{code}'"))?,
        ),
        None if detects => None,
        None => return Err(speech::language_needed(languages)),
    };
    let bytes = form.file.ok_or("the request carries no `file` field")?;
    let audio = speech::wav::decode(&bytes).map_err(|e| format!("`file` must be a WAV: {e:#}"))?;
    Ok(Request {
        audio,
        options: speech::Options {
            language,
            full_windows: false,
        },
        format,
    })
}

/// The answer in `format`.
pub fn render(t: &Transcript, format: Format) -> axum::response::Response {
    match format {
        Format::Text => (
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            t.text.clone(),
        )
            .into_response(),
        Format::Json => Json(json!({"text": t.text, "language": t.language})).into_response(),
        Format::VerboseJson => Json(json!({
            "task": "transcribe",
            "language": t.language,
            "duration": t.seconds,
            "text": t.text,
            "segments": t.segments.iter().enumerate().map(|(id, s)| json!({
                "id": id,
                "start": s.start,
                "end": s.end,
                "text": s.text,
                "no_speech_prob": s.no_speech,
            })).collect::<Vec<_>>(),
        }))
        .into_response(),
    }
}

async fn read_form(mut multipart: Multipart) -> Result<Form, Box<axum::response::Response>> {
    let mut form = Form::default();
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let name = field.name().unwrap_or_default().to_string();
                let bytes = field
                    .bytes()
                    .await
                    .map_err(|e| Box::new(error(e.status(), &e.body_text())))?;
                form.set(&name, bytes.to_vec());
            }
            Ok(None) => return Ok(form),
            Err(e) => return Err(Box::new(error(e.status(), &e.body_text()))),
        }
    }
}

pub async fn transcriptions(
    State(state): State<Arc<AppState>>,
    multipart: Multipart,
) -> axum::response::Response {
    transcribe(state.engine.speech.clone(), multipart).await
}

/// Answers a transcription form with `model`'s text.
pub async fn transcribe(
    model: Option<Arc<Served>>,
    multipart: Multipart,
) -> axum::response::Response {
    let Some(model) = model else {
        return error(
            StatusCode::NOT_IMPLEMENTED,
            "this server has no speech-to-text model; set [orangu-server].speech",
        );
    };
    let form = match read_form(multipart).await {
        Ok(form) => form,
        Err(response) => return *response,
    };
    let request = match check(form, &model.languages(), model.detects_language()) {
        Ok(request) => request,
        Err(err) => return error(StatusCode::BAD_REQUEST, &err),
    };
    let started = std::time::Instant::now();
    let format = request.format;
    let done =
        tokio::task::spawn_blocking(move || model.transcribe(&request.audio, &request.options))
            .await;
    match done {
        Ok(Ok(t)) => {
            log_transcript(&t, started.elapsed());
            render(&t, format)
        }
        Ok(Err(err)) => error(StatusCode::INTERNAL_SERVER_ERROR, &format!("{err:#}")),
        Err(err) => error(StatusCode::INTERNAL_SERVER_ERROR, &err.to_string()),
    }
}

fn log_transcript(t: &Transcript, elapsed: std::time::Duration) {
    log::info!(
        "orangu-server: [speech] {:.1} s of audio ({}{}) in {:.2} s — mel {:.2} s, encode {:.2} \
         s, decode {:.2} s ({} tokens)",
        t.seconds,
        if t.language.is_empty() {
            "silent"
        } else {
            t.language.as_str()
        },
        match t.segments.iter().filter(|s| s.text.is_empty()).count() {
            0 => String::new(),
            n => format!(", {n} silent window(s)"),
        },
        elapsed.as_secs_f64(),
        t.timings.mel.as_secs_f64(),
        t.timings.encode.as_secs_f64(),
        t.timings.decode.as_secs_f64(),
        t.timings.tokens,
    );
}

/// What `/props` says about a speech-to-text model.
pub fn props_json(model: &Served) -> serde_json::Value {
    json!({
        "model": model.name,
        "path": model.path.display().to_string(),
        "architecture": model.family(),
        "languages": model.languages(),
        "detects_language": model.detects_language(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::speech::{Segment, Timings};

    fn wav(samples: &[i16]) -> Vec<u8> {
        let data = samples.len() as u32 * 2;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16000u32.to_le_bytes());
        out.extend_from_slice(&32000u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data.to_le_bytes());
        for s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn languages() -> Vec<String> {
        vec!["en".to_string(), "ar".to_string()]
    }

    #[test]
    fn a_form_takes_openais_fields_and_drops_the_rest() {
        let mut form = Form::default();
        form.set("model", b"whisper-1".to_vec());
        form.set("language", b" AR ".to_vec());
        form.set("temperature", b"0".to_vec());
        form.set("file", wav(&[0; 160]));
        let request = check(form, &languages(), true).unwrap();
        assert_eq!(request.options.language.as_deref(), Some("ar"));
        assert_eq!(request.format, Format::Json);
        assert_eq!(request.audio.len(), 160);
    }

    #[test]
    fn a_form_without_a_wav_or_with_an_unknown_language_is_refused() {
        let err = check(Form::default(), &languages(), true).unwrap_err();
        assert!(err.contains("`file`"), "{err}");

        let mut form = Form::default();
        form.set("file", b"not a wav".to_vec());
        assert!(check(form, &languages(), true).unwrap_err().contains("WAV"));

        let mut form = Form::default();
        form.set("file", wav(&[0; 16]));
        form.set("language", b"xx".to_vec());
        assert!(
            check(form, &languages(), true)
                .unwrap_err()
                .contains("'xx'")
        );

        // A model that cannot detect the language has to be told it.
        let mut form = Form::default();
        form.set("file", wav(&[0; 16]));
        let err = check(form, &languages(), false).unwrap_err();
        assert!(err.contains("en, ar"), "{err}");
    }

    #[test]
    fn the_formats_are_json_text_and_verbose_json() {
        assert_eq!(Format::parse(None), Ok(Format::Json));
        assert_eq!(Format::parse(Some("text")), Ok(Format::Text));
        assert_eq!(Format::parse(Some("verbose_json")), Ok(Format::VerboseJson));
        assert!(Format::parse(Some("srt")).unwrap_err().contains("srt"));
    }

    #[tokio::test]
    async fn the_answer_carries_the_text_and_the_language() {
        let t = Transcript {
            text: "hello".to_string(),
            segments: vec![Segment {
                start: 0.0,
                end: 1.5,
                text: "hello".to_string(),
                no_speech: 0.01,
            }],
            language: "en".to_string(),
            seconds: 1.5,
            timings: Timings::default(),
        };
        let body = |r: axum::response::Response| async {
            let bytes = axum::body::to_bytes(r.into_body(), usize::MAX)
                .await
                .unwrap();
            String::from_utf8(bytes.to_vec()).unwrap()
        };
        assert_eq!(body(render(&t, Format::Text)).await, "hello");
        let json: serde_json::Value =
            serde_json::from_str(&body(render(&t, Format::Json)).await).unwrap();
        assert_eq!(json, json!({"text": "hello", "language": "en"}));
        let json: serde_json::Value =
            serde_json::from_str(&body(render(&t, Format::VerboseJson)).await).unwrap();
        assert_eq!(json["segments"][0]["end"], 1.5);
        assert_eq!(json["duration"], 1.5);
    }
}
