// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

//! The console's microphone and spoken replies: the API's two audio
//! endpoints, on the console's own port.

use axum::{
    Json, Router,
    extract::{Multipart, State},
    http::StatusCode,
    response::IntoResponse,
    routing::post,
};
use orangu::speech::{spoken_text, unspoken_reason};
use serde::Deserialize;
use serde_json::json;
use std::sync::Arc;

use crate::engine::{audio::Pipeline, generate::Engine, speech::Served};
use crate::http::{
    audio::{SpeechBody, speak},
    transcriptions::transcribe,
};

#[derive(Clone)]
struct Models {
    speech: Option<Arc<Served>>,
    tts: Option<Arc<Pipeline>>,
}

pub fn router<S>(engine: &Engine) -> Router<S> {
    routes(Models {
        speech: engine.speech.clone(),
        tts: engine.audio.clone(),
    })
}

fn routes<S>(models: Models) -> Router<S> {
    Router::new()
        .route("/api/transcriptions", post(transcriptions))
        .route("/api/speech", post(speech))
        .with_state(models)
}

/// Every language the console's settings offer, with its name.
pub fn languages_json() -> serde_json::Value {
    orangu::speech::languages()
        .map(|(code, name)| json!({"code": code, "name": name}))
        .collect()
}

async fn transcriptions(
    State(models): State<Models>,
    multipart: Multipart,
) -> axum::response::Response {
    transcribe(models.speech, multipart).await
}

#[derive(Deserialize)]
struct AnswerBody {
    /// The answer's markdown.
    content: String,
    /// The language the answer was asked for in.
    #[serde(default)]
    language: Option<String>,
    /// The language of the spoken question, which an answer follows.
    #[serde(default)]
    heard: Option<String>,
}

fn error(status: StatusCode, message: &str) -> axum::response::Response {
    (status, Json(json!({"error": {"message": message}}))).into_response()
}

/// `POST /api/speech`: an answer read aloud, as a WAV.
async fn speech(
    State(models): State<Models>,
    Json(answer): Json<AnswerBody>,
) -> axum::response::Response {
    let Some(pipeline) = models.tts else {
        return error(
            StatusCode::NOT_IMPLEMENTED,
            "this server has no text-to-speech model; set [orangu-server].tts",
        );
    };
    match request(answer) {
        Ok(body) => speak(&pipeline, body).await,
        Err(reason) => error(StatusCode::UNPROCESSABLE_ENTITY, &reason),
    }
}

fn request(answer: AnswerBody) -> Result<SpeechBody, String> {
    let input = spoken_text(&answer.content);
    let expected = answer.language.as_deref().or(answer.heard.as_deref());
    match unspoken_reason(expected, &input) {
        Some(reason) => Err(reason),
        None => Ok(SpeechBody::wav(input, answer.language)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn serve() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app: Router = routes(Models {
            speech: None,
            tts: None,
        });
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        format!("http://{address}")
    }

    async fn refusal(response: reqwest::Response) -> (u16, String) {
        let status = response.status().as_u16();
        let json: serde_json::Value = response.json().await.unwrap();
        (
            status,
            json["error"]["message"].as_str().unwrap().to_string(),
        )
    }

    #[tokio::test]
    async fn a_server_without_the_models_names_the_key_to_set() {
        let base = serve().await;
        let client = reqwest::Client::new();

        let file = reqwest::multipart::Part::bytes(orangu::speech::wav(&[0; 160], 16_000));
        let form = reqwest::multipart::Form::new().part("file", file);
        let (status, message) = refusal(
            client
                .post(format!("{base}/api/transcriptions"))
                .multipart(form)
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, 501);
        assert!(message.contains("[orangu-server].speech"), "{message}");

        let (status, message) = refusal(
            client
                .post(format!("{base}/api/speech"))
                .json(&json!({"content": "Hello"}))
                .send()
                .await
                .unwrap(),
        )
        .await;
        assert_eq!(status, 501);
        assert!(message.contains("[orangu-server].tts"), "{message}");
    }

    fn answer(content: &str, language: Option<&str>, heard: Option<&str>) -> AnswerBody {
        AnswerBody {
            content: content.to_string(),
            language: language.map(str::to_string),
            heard: heard.map(str::to_string),
        }
    }

    #[test]
    fn an_answer_is_sent_as_plain_text_in_its_language() {
        let body = request(answer("**Hola**\n\n```\nx\n```", Some("es"), Some("en"))).unwrap();
        assert_eq!(body.input, "Hola");
        assert_eq!(body.language.as_deref(), Some("es"));
        assert_eq!(body.response_format.as_deref(), Some("wav"));

        let body = request(answer("Hello", None, Some("en"))).unwrap();
        assert_eq!(body.language, None);
    }

    #[test]
    fn an_answer_that_cannot_be_spoken_is_refused_with_the_reason() {
        let reason = |a| request(a).err().unwrap();
        assert!(reason(answer("مرحبا", Some("ar"), None)).contains("Arabic"));
        assert!(reason(answer("Witaj", None, Some("pl"))).contains("Polish"));
        assert!(reason(answer("```\nx\n```", None, None)).contains("no text"));
    }
}
