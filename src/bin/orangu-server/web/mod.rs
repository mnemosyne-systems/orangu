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

//! The web UI: a small chat front end (vanilla HTML/CSS/JS, embedded into
//! the binary — no build step) bound to its own `web` port alongside the
//! API's own `port`, sharing the same [`Engine`] so a chat message never
//! makes an HTTP hop to reach it. Chat sessions persist to
//! `~/.orangu/server/sessions/<uuid>.json` (`web::sessions`); each
//! assistant message is rendered from markdown to syntax-highlighted HTML
//! server-side (`web::render`), reusing `markdown`/`syntect` — the same
//! crates `orangu`'s own TUI uses for its terminal rendering — with
//! ```` ```mermaid ```` and ```` ```plantuml ```` blocks drawn locally by
//! `web::mermaid` and `web::plantuml`.

pub mod attachments;
pub mod auth;
pub mod keycloak;
pub mod mcp;
pub mod mermaid;
pub mod models;
pub mod monitor;
pub mod plantuml;
pub mod render;
pub mod sessions;
pub mod speech;
pub mod tools;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, Extension, Path, State},
    http::StatusCode,
    response::{Html, IntoResponse},
    routing::{get, post, put},
};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::hash_map::DefaultHasher,
    convert::Infallible,
    hash::{Hash, Hasher},
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use crate::engine::chat_template::{ChatMessage, ChatTemplate};
use crate::engine::generate::{Engine, FinishReason, GenerateRequest, StreamEvent};
use crate::engine::image::ImageEvent;
use crate::engine::sampling::SamplingParams;
use auth::Caller;
use sessions::{Attachment, Session, SessionMessage};

const INDEX_HTML: &str = include_str!("assets/index.html");
const APP_CSS: &str = include_str!("assets/app.css");
const APP_JS: &str = include_str!("assets/app.js");
const RECORDER_JS: &str = include_str!("assets/recorder.js");
/// What lets a phone or desktop install the console as an app.
const MANIFEST: &str = include_str!("assets/manifest.webmanifest");
const ICON_SVG: &str = include_str!("assets/icon.svg");
const ICON_192: &[u8] = include_bytes!("assets/icon-192.png");
const ICON_512: &[u8] = include_bytes!("assets/icon-512.png");

/// KaTeX (MIT, `assets/katex/LICENSE`) — vendored rather than pulled from a
/// CDN, matching this whole web UI's "no build step, no network
/// dependency" shape (see this module's own doc comment): the server has
/// to keep rendering chat math correctly on a machine with no internet
/// access at all. `web::render` emits `<span class="katex-source"
/// data-tex="...">`/`<div class="katex-source katex-display" ...>`
/// placeholders for `$...$`/`$$...$$` math; `app.js` finds them after each
/// render and calls `katex.render` client-side. Only the `.woff2` font
/// variant is bundled (universal in any browser capable of running this
/// page at all) — `katex.min.css`'s own `@font-face` rules still list
/// `.woff`/`.ttf` fallbacks, which simply 404 through [`katex_font`] on a
/// browser that never asks for them.
const KATEX_JS: &str = include_str!("assets/katex/katex.min.js");
const KATEX_CSS: &str = include_str!("assets/katex/katex.min.css");
const KATEX_FONTS: &[(&str, &[u8])] = &[
    (
        "KaTeX_AMS-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_AMS-Regular.woff2"),
    ),
    (
        "KaTeX_Caligraphic-Bold.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Caligraphic-Bold.woff2"),
    ),
    (
        "KaTeX_Caligraphic-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Caligraphic-Regular.woff2"),
    ),
    (
        "KaTeX_Fraktur-Bold.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Fraktur-Bold.woff2"),
    ),
    (
        "KaTeX_Fraktur-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Fraktur-Regular.woff2"),
    ),
    (
        "KaTeX_Main-Bold.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Main-Bold.woff2"),
    ),
    (
        "KaTeX_Main-BoldItalic.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Main-BoldItalic.woff2"),
    ),
    (
        "KaTeX_Main-Italic.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Main-Italic.woff2"),
    ),
    (
        "KaTeX_Main-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Main-Regular.woff2"),
    ),
    (
        "KaTeX_Math-BoldItalic.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Math-BoldItalic.woff2"),
    ),
    (
        "KaTeX_Math-Italic.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Math-Italic.woff2"),
    ),
    (
        "KaTeX_SansSerif-Bold.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_SansSerif-Bold.woff2"),
    ),
    (
        "KaTeX_SansSerif-Italic.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_SansSerif-Italic.woff2"),
    ),
    (
        "KaTeX_SansSerif-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_SansSerif-Regular.woff2"),
    ),
    (
        "KaTeX_Script-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Script-Regular.woff2"),
    ),
    (
        "KaTeX_Size1-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Size1-Regular.woff2"),
    ),
    (
        "KaTeX_Size2-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Size2-Regular.woff2"),
    ),
    (
        "KaTeX_Size3-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Size3-Regular.woff2"),
    ),
    (
        "KaTeX_Size4-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Size4-Regular.woff2"),
    ),
    (
        "KaTeX_Typewriter-Regular.woff2",
        include_bytes!("assets/katex/fonts/KaTeX_Typewriter-Regular.woff2"),
    ),
];

/// Response-length cap for a web-UI turn — generous for a chat reply
/// (a full worked example, e.g. a from-scratch data-structure
/// implementation, easily runs past 1024 tokens) without risking one
/// runaway request pinning a slot indefinitely. The engine additionally
/// clamps this to what's left of the model's context window, so raising
/// it here never risks overrunning `n_ctx_train`.
///
/// It was 8192, and that is not generous for a *reasoning* model. Measured,
/// `Qwen3.8-27B` asked to implement a doubly linked list spent all 8192 of
/// them inside its `<think>` block — drafting the program three times and
/// checking its own index arithmetic — and was cut off before writing a
/// word of the answer. A reader watching that saw the thinking and no
/// answer, which is a worse failure than a slot held a while longer: the
/// turn cost the same and produced nothing usable.
const MAX_TOKENS: usize = 32768;

pub struct WebState {
    pub engine: Arc<Engine>,
    /// `[orangu-server].api_key`: what a chat sent on to another node of
    /// the workers channel shows that node's API (`http::peer`).
    pub api_key: Option<String>,
    /// The model as named to a human — `MODEL:QUANT` (see `serve`) — for the
    /// topbar and the debug report. Deliberately *not* the API's model id:
    /// nothing the web UI sends back is keyed by it, both uses here are
    /// display only.
    pub model_display: String,
    /// Echoed into `GET /api/system-report`'s debug report (`app.js`'s
    /// error-bubble Save button) alongside `model_display`/`version` — the
    /// same detail `serve`'s own startup banner prints, not otherwise
    /// available to the web UI at all.
    pub architecture: String,
    pub backend_label: String,
    /// The root directory this server operates in (`-w`/`--workspace`, or
    /// the current working directory) — echoed into the same debug report as
    /// `architecture`/`backend_label`, so a saved report says which tree the
    /// server was rooted at.
    pub workspace: PathBuf,
    /// The licence [`workspace`](Self::workspace) is under, and who holds its
    /// copyright — what a downloaded code block is stamped with.
    ///
    /// Resolved once, when this state is built, rather than per render:
    /// `render_markdown_to_html` runs on *every streamed token*, and reading
    /// three manifests per token to answer a question whose answer does not
    /// change while the server is up is not a trade worth making. A server
    /// started before its workspace acquired a `LICENSE` keeps saying "no
    /// licence" until it is restarted, which is the honest failure of the two.
    pub project_licence: Option<orangu::license::Project>,
    pub version: &'static str,
    /// The `.gguf` this server loaded, and the directory the model manager
    /// lists — see `web::models`, and `Prepared`'s own fields of the same
    /// names for why the manager needs each.
    pub model_path: PathBuf,
    pub models_dir: PathBuf,
    /// The model manager's one background-download slot, and the cached
    /// models-directory scan its listing is served from.
    pub jobs: Arc<models::ModelJobs>,
    pub catalog: Arc<models::ModelCatalog>,
    /// What the model manager's **Load** button needs to replace this
    /// process with one serving a different model — see `crate::reexec`.
    /// `None` when `[web].reexec` is off or the platform has no `execve`,
    /// which is how the panel knows to leave the button out instead of
    /// offering something that would only refuse.
    pub handover: Option<Arc<crate::reexec::Handover>>,
    /// `[web].delete`: whether the model manager may delete models. When
    /// false the panel draws no Delete button at all — the same as **Load**
    /// without a handover — because there is nothing conditional here to
    /// explain: this server simply doesn't do that.
    ///
    /// Models only. History's own delete controls are unconditional — see
    /// [`delete_session`]/[`clear_sessions`].
    pub can_delete: bool,
    /// `[web].download`: whether the model manager may download models
    /// from Hugging Face. When false the panel draws no download box, and
    /// `POST /api/models/download` refuses.
    pub can_download: bool,
    /// Whether the served model is embedded in this executable (see
    /// `crate::bundle`). It has no row in the model manager's listing and no
    /// Delete button: a bundled model cannot be removed from a running
    /// server — only the whole binary can be. `models::CurrentView` reports
    /// it so the panel can say that rather than leave an unexplained gap.
    pub bundled: bool,
    /// The model a handover has been accepted for, once one has — see
    /// `models::select`. Only ever goes from empty to set: this process is
    /// about to be replaced, so there is nothing to reset it back to.
    pub loading: std::sync::Mutex<Option<String>>,
    /// The MCP servers the configuration names, as this process came up
    /// with them and as the console's Settings › MCP pane has since written
    /// them (`web::mcp`) — the file's inventory, which orangu clients read;
    /// this server connects to one only for an `mcp` data source.
    pub mcp_servers: std::sync::Mutex<Vec<crate::config::McpConfiguration>>,
    /// The configuration file this server was started from — `--config`,
    /// or the one the default search found — which the MCP pane writes.
    /// `None` for a bundled binary running on its built-in answers.
    pub config_file: Option<PathBuf>,
    /// The virtual models a chat can be answered by, beside the served model.
    pub virtual_models: Vec<Arc<crate::http::attach::Virtual>>,
    /// Who may use this console — see [`auth`].
    pub access: Arc<auth::Access>,
    /// Whether other machines can reach a console that asks for no password
    /// (`[web].allow_open`), which the page then says.
    pub open_to_network: bool,
}

impl WebState {
    /// Claims this process's one handover for `label`, or `false` when
    /// something already claimed it. One per process: there is only one
    /// process to replace, and two racing `execve`s have no useful meaning.
    pub fn arm_handover(&self, label: &str) -> bool {
        let mut loading = self.loading.lock().unwrap();
        if loading.is_some() {
            return false;
        }
        *loading = Some(label.to_string());
        true
    }

    /// The virtual model a chat's settings name, if they name one.
    fn virtual_model(
        &self,
        settings: &sessions::ChatSettings,
    ) -> Result<Option<&Arc<crate::http::attach::Virtual>>, String> {
        if settings.model.is_empty() {
            return Ok(None);
        }
        let named = |v: &&Arc<crate::http::attach::Virtual>| v.model.name == settings.model;
        match self.virtual_models.iter().find(named) {
            Some(found) => Ok(Some(found)),
            None => Err(format!(
                "this server does not serve '{}': choose another model in Settings › Chat",
                settings.model
            )),
        }
    }

    /// The model this process is about to be replaced by, if any.
    pub fn loading_model(&self) -> Option<String> {
        self.loading.lock().unwrap().clone()
    }
}

pub fn build_router(state: Arc<WebState>) -> Router {
    let body_limit = if state.engine.image.is_some() {
        ATTACHMENT_BODY_LIMIT.max(crate::http::images::IMAGE_BODY_LIMIT)
    } else {
        ATTACHMENT_BODY_LIMIT
    };
    let access = state.access.clone();
    let router = Router::new()
        .route("/", get(index))
        .route("/static/app.css", get(app_css))
        .route("/static/app.js", get(app_js))
        .route("/static/recorder.js", get(recorder_js))
        .route("/manifest.webmanifest", get(manifest))
        .route("/static/icon.svg", get(icon_svg))
        .route("/static/icon-192.png", get(|| icon_png(ICON_192)))
        .route("/static/icon-512.png", get(|| icon_png(ICON_512)))
        .route("/static/katex/katex.min.css", get(katex_css))
        .route("/static/katex/katex.min.js", get(katex_js))
        .route("/static/katex/fonts/{name}", get(katex_font))
        .route("/api/diagrams/{key}/{name}", get(diagram_asset))
        .route("/api/asset-version", get(asset_version_handler))
        .route("/api/system-report", get(system_report))
        // The picture settings — the API's `/props`, on this port for the
        // console's Settings › Image pane: `GET` reads the defaults, the
        // adapter and the measured rate, `POST` sets the defaults.
        .route("/api/props", get(props).post(set_props))
        // The worker tree this server heads or serves in, for Settings ›
        // Workers: the API's `/v1/workers`, on this port.
        .route("/api/workers", get(workers))
        // `delete` on both: one row's cross, and History's **Clear all**
        // footer. Unconditional — unlike the model manager's own Delete
        // (`[web].delete`), which owns files on disk that nothing else put
        // there. A chat session is this console's own scratch data, and
        // being unable to tidy up your own transcripts is not a deployment
        // posture anyone asked for.
        .route(
            "/api/sessions",
            post(create_session)
                .get(list_sessions)
                .delete(clear_sessions),
        )
        .route(
            "/api/sessions/{id}",
            get(get_session)
                .delete(delete_session)
                .patch(rename_session),
        )
        .route("/api/sessions/{id}/export", get(export_session))
        .route("/api/sessions/import", post(import_session))
        .route("/api/sessions/{id}/messages", post(send_message))
        .route("/api/sessions/{id}/versions/{index}", post(show_version))
        .route("/api/sessions/{id}/settings", put(set_session_settings))
        .route("/api/sessions/{id}/files/{name}", get(session_file))
        .merge(mcp::router())
        // The monitoring pane: live CPU/GPU/NPU inventory.
        .merge(monitor::router())
        // The model manager: list, metadata, download, delete — on the same
        // port as the chat UI.
        .merge(models::router())
        .merge(speech::router(&state.engine))
        // Attachments ride along as base64 in the message JSON, so the
        // default 2 MB body cap is far too small — allow room for a handful
        // of documents (base64 inflates bytes by ~4/3), or on an image
        // server one picture of up to `images::MAX_IMAGE_BYTES`.
        .layer(DefaultBodyLimit::max(body_limit))
        .with_state(state);
    auth::protect(router, access)
}

/// Delivers a PlantUML render from the in-memory renderer cache.  Keeping
/// diagram bytes off the streamed message payload is particularly important
/// for PNGs, whose base64 representation grows every JSON event by about a
/// third.
async fn diagram_asset(Path((key, name)): Path<(String, String)>) -> impl IntoResponse {
    match plantuml::asset(&key, &name) {
        Some((content_type, bytes)) => (
            [
                ("content-type", content_type),
                ("cache-control", "private, max-age=3600"),
            ],
            bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

/// The message body cap for a language model's console.
const ATTACHMENT_BODY_LIMIT: usize = 64 * 1024 * 1024;

/// The largest file the console lets you attach: 25 MB, or on an image
/// server the picture cap the server enforces.
const MAX_ATTACHMENT_BYTES: usize = 25 * 1024 * 1024;

/// The attribute that leaves an element out of the page unless `shown`.
fn hidden_unless(shown: bool) -> &'static str {
    if shown { "" } else { "hidden" }
}

async fn index(
    State(state): State<Arc<WebState>>,
    Extension(caller): Extension<Caller>,
) -> impl IntoResponse {
    let sign_out = match caller.name() {
        Some(name) => format!("Sign out {name}"),
        None => "Sign out".to_string(),
    };
    let max_attachment_bytes = if state.engine.image.is_some() {
        crate::http::images::MAX_IMAGE_BYTES
    } else {
        MAX_ATTACHMENT_BYTES
    };
    let html = INDEX_HTML
        .replace(
            "{{MAX_ATTACHMENT_BYTES}}",
            &max_attachment_bytes.to_string(),
        )
        .replace("{{VERSION}}", state.version)
        .replace("{{MODEL}}", &html_escape(&state.model_display))
        .replace("{{YEAR}}", &orangu::license::current_year().to_string())
        .replace("{{ASSET_VERSION}}", asset_version())
        .replace("{{OPEN_HIDDEN}}", hidden_unless(state.open_to_network))
        .replace("{{SIGN_OUT_HIDDEN}}", hidden_unless(state.access.asks()))
        .replace(
            "{{LIMITED}}",
            if caller.is_admin() {
                ""
            } else {
                "data-limited"
            },
        )
        .replace("{{SIGN_OUT}}", &html_escape(&sign_out));
    // The page depends on who is asking, so no copy may be kept of it.
    ([("Cache-Control", "no-store")], Html(html))
}

/// A stable fingerprint of the embedded web assets — same input, same
/// hash, across every request in this process and across separate
/// processes built from identical sources; changes only when
/// `index.html`/`app.css`/`app.js` actually change. The client compares
/// this against the version it was served at load time (`web::index`) to
/// notice a newer binary is now running behind it (see `/api/asset-version`
/// and the Reload button in `app.js`).
fn asset_version() -> &'static str {
    static VERSION: OnceLock<String> = OnceLock::new();
    VERSION.get_or_init(|| {
        let mut hasher = DefaultHasher::new();
        INDEX_HTML.hash(&mut hasher);
        APP_CSS.hash(&mut hasher);
        APP_JS.hash(&mut hasher);
        RECORDER_JS.hash(&mut hasher);
        format!("{:016x}", hasher.finish())
    })
}

async fn asset_version_handler() -> impl IntoResponse {
    (
        StatusCode::OK,
        [("Cache-Control", "no-cache")],
        Json(json!({ "version": asset_version() })),
    )
}

/// What the console's Settings needs of `/props`: the model, its
/// architecture, and the picture section (`null` for a language model) —
/// see `http::images::props_json`.
async fn props(State(state): State<Arc<WebState>>) -> impl IntoResponse {
    Json(props_view(&state))
}

/// `GET /api/workers` — this node's place in a worker tree: its role, its
/// layers, the plan and the workers it is connected to; `{"role":"none"}`
/// without a `[workers]` section.
async fn workers() -> impl IntoResponse {
    Json(crate::workers::node::status_json())
}

/// `POST /api/props` — the picture or clip defaults every chat turn on this
/// server then gets; the same body and checks as the API's `POST /props`.
async fn set_props(
    State(state): State<Arc<WebState>>,
    Json(update): Json<serde_json::Value>,
) -> axum::response::Response {
    let settings: Option<crate::http::images::ImageSettings> = match update.get("image") {
        Some(image) => match serde_json::from_value(image.clone()) {
            Ok(settings) => Some(settings),
            Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
        },
        None => None,
    };
    if let Some(settings) = &settings {
        let Some(pipeline) = state.engine.image.as_deref() else {
            return (StatusCode::NOT_IMPLEMENTED, "not an image model").into_response();
        };
        if let Err(err) = crate::http::images::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        log::info!(
            "orangu-server: [image] defaults set to {}x{}, {} steps, cfg {} (web console)",
            d.width,
            d.height,
            d.steps,
            d.cfg_scale,
        );
    }
    let video: Option<crate::http::videos::VideoSettings> = match update.get("video") {
        Some(video) => match serde_json::from_value(video.clone()) {
            Ok(settings) => Some(settings),
            Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
        },
        None => None,
    };
    if let Some(settings) = &video {
        let Some(pipeline) = state.engine.video.as_deref() else {
            return (StatusCode::NOT_IMPLEMENTED, "not a video model").into_response();
        };
        if let Err(err) = crate::http::videos::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        log::info!(
            "orangu-server: [video] defaults set to {}x{}, {} frames at {} fps (web console)",
            d.width,
            d.height,
            d.frames,
            d.fps,
        );
    }
    let audio: Option<crate::http::audio::AudioSettings> = match update.get("audio") {
        Some(audio) => match serde_json::from_value(audio.clone()) {
            Ok(settings) => Some(settings),
            Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
        },
        None => None,
    };
    if let Some(settings) = &audio {
        let Some(pipeline) = state.engine.audio.as_deref() else {
            return (
                StatusCode::NOT_IMPLEMENTED,
                "this server has no text-to-speech model",
            )
                .into_response();
        };
        if let Err(err) = crate::http::audio::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        log::info!(
            "orangu-server: [audio] defaults set to voice {}, language {}, {} (web console)",
            d.voice.as_deref().unwrap_or("(first)"),
            d.language,
            d.format.label()
        );
    }
    Json(props_view(&state)).into_response()
}

fn props_view(state: &WebState) -> serde_json::Value {
    json!({
        "model": state.model_display,
        "architecture": state.architecture,
        "image": state.engine.image.as_deref().map(crate::http::images::props_json),
        "video": state.engine.video.as_deref().map(crate::http::videos::props_json),
        "audio": state.engine.audio.as_deref().map(crate::http::audio::props_json),
        "speech": state
            .engine
            .speech
            .as_deref()
            .map(crate::http::transcriptions::props_json),
        "tts": state.engine.audio.is_some(),
        "speech_only": state.engine.role == crate::config::Role::Audio,
        "languages": speech::languages_json(),
        // What a chat's own settings fall back to.
        "chat": chat_defaults(),
        // What a chat can be answered by, beside the model itself.
        "virtual_models": state
            .virtual_models
            .iter()
            .map(|v| json!({"name": v.model.name, "sources": v.source_names()}))
            .collect::<Vec<_>>(),
        // The context one request gets, for the console's context gauge.
        "context": crate::http::native::served_context(&state.engine),
    })
}

/// The server's defaults for a chat's settings.
fn chat_defaults() -> serde_json::Value {
    let sampling = SamplingParams::default();
    // As typed, not as the nearest f32: 0.8, not 0.800000011920929.
    let shown = |value: f32| (f64::from(value) * 1e4).round() / 1e4;
    json!({
        "temperature": shown(sampling.temperature),
        "top_p": shown(sampling.top_p),
        "min_p": shown(sampling.min_p),
        "max_tokens": MAX_TOKENS,
    })
}

/// The model/backend identity plus a fresh hardware snapshot (`orangu-
/// server system`'s own report, reused verbatim via `orangu::hardware::
/// format_report` rather than duplicated) — the "what machine, what
/// model" half of the web UI's error-bubble debug report (`app.js`'s Save
/// button); the conversation and error-detail halves are assembled
/// client-side, from data the browser already has. Detected fresh on
/// every call (not cached at startup) since the parts that actually
/// change over a long-running process's lifetime — VRAM/RAM currently in
/// use — are exactly the parts most useful to know at the moment a
/// request just failed, not at server startup.
async fn system_report(State(state): State<Arc<WebState>>) -> impl IntoResponse {
    let os = orangu::os::detect();
    let cpu = orangu::hardware::detect_cpu();
    let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
    let npu = orangu::npu::detect_npu_inventory();
    let mut report = format!(
        "orangu-server {}\nModel        {}\nArchitecture {}\nBackend      {}\nWorkspace    {}\n\n",
        state.version,
        state.model_display,
        state.architecture,
        state.backend_label,
        state.workspace.display(),
    );
    let power = orangu::hardware::detect_power();
    report.push_str(&orangu::hardware::format_report(
        &os,
        &cpu,
        &gpus,
        npu.as_ref(),
        &power,
    ));
    (
        StatusCode::OK,
        [
            ("Content-Type", "text/plain; charset=utf-8"),
            ("Cache-Control", "no-store"),
        ],
        report,
    )
}

fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

async fn app_css() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "text/css; charset=utf-8"),
            ("Cache-Control", "no-cache"),
        ],
        APP_CSS,
    )
}

async fn manifest() -> impl IntoResponse {
    (
        StatusCode::OK,
        [("Content-Type", "application/manifest+json")],
        MANIFEST,
    )
}

async fn icon_svg() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "image/svg+xml"),
            ("Cache-Control", "max-age=86400"),
        ],
        ICON_SVG,
    )
}

async fn icon_png(bytes: &'static [u8]) -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "image/png"),
            ("Cache-Control", "max-age=86400"),
        ],
        bytes,
    )
}

async fn app_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "application/javascript; charset=utf-8"),
            ("Cache-Control", "no-cache"),
        ],
        APP_JS,
    )
}

async fn recorder_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "application/javascript; charset=utf-8"),
            ("Cache-Control", "no-cache"),
        ],
        RECORDER_JS,
    )
}

// KaTeX is a vendored, version-pinned third-party asset (see `KATEX_JS`'s
// own doc comment) rather than something this project edits — unlike
// `app_css`/`app_js` above, it's cached aggressively (`immutable`, a full
// year) instead of `no-cache`, since it only ever changes when a human
// bumps the vendored copy in a new `orangu-server` build, not between
// requests to the same one.
async fn katex_css() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "text/css; charset=utf-8"),
            ("Cache-Control", "public, max-age=31536000, immutable"),
        ],
        KATEX_CSS,
    )
}

async fn katex_js() -> impl IntoResponse {
    (
        StatusCode::OK,
        [
            ("Content-Type", "application/javascript; charset=utf-8"),
            ("Cache-Control", "public, max-age=31536000, immutable"),
        ],
        KATEX_JS,
    )
}

/// Serves one embedded KaTeX font by exact filename match against
/// [`KATEX_FONTS`] — an allowlist lookup, not a filesystem read, so an
/// unexpected `name` (typo, path-traversal attempt) can only ever produce
/// a 404, never touch disk.
async fn katex_font(Path(name): Path<String>) -> impl IntoResponse {
    match KATEX_FONTS.iter().find(|(font_name, _)| *font_name == name) {
        Some((_, bytes)) => (
            StatusCode::OK,
            [
                ("Content-Type", "font/woff2"),
                ("Cache-Control", "public, max-age=31536000, immutable"),
            ],
            *bytes,
        )
            .into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn create_session(Extension(caller): Extension<Caller>) -> impl IntoResponse {
    match sessions::create_session(caller.owner()) {
        Ok(session) => Json(session).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
struct SessionQuery {
    #[serde(default)]
    q: String,
}

/// `GET /api/sessions[?q=…]`: every chat, or those whose title or messages
/// contain `q`.
async fn list_sessions(
    Extension(caller): Extension<Caller>,
    axum::extract::Query(query): axum::extract::Query<SessionQuery>,
) -> impl IntoResponse {
    match sessions::search_sessions(&query.q, &caller) {
        Ok(list) => Json(list).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response(),
    }
}

#[derive(Deserialize)]
struct RenameRequest {
    title: String,
}

/// `PATCH /api/sessions/{id}` with `{"title": "…"}`: renames the chat.
async fn rename_session(
    Path(id): Path<String>,
    Json(req): Json<RenameRequest>,
) -> axum::response::Response {
    match sessions::rename_session(&id, &req.title) {
        Ok(session) => Json(json!({"id": session.id, "title": session.title})).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
    }
}

#[derive(Deserialize)]
struct ExportQuery {
    #[serde(default)]
    format: String,
}

/// `GET /api/sessions/{id}/export?format=markdown|json`: the chat as a
/// download, Markdown to read, or JSON (with its files) to import again.
async fn export_session(
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<ExportQuery>,
) -> axum::response::Response {
    let export = match sessions::export_session(&id) {
        Ok(export) => export,
        Err(err) => return (StatusCode::NOT_FOUND, format!("{err:#}")).into_response(),
    };
    let stem: String = export
        .session
        .title
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '-' })
        .collect::<String>()
        .split('-')
        .filter(|part| !part.is_empty())
        .take(8)
        .collect::<Vec<_>>()
        .join("-");
    let stem = if stem.is_empty() {
        "chat".to_string()
    } else {
        stem
    };
    let (body, mime, extension) = match query.format.as_str() {
        "json" => match serde_json::to_string_pretty(&export) {
            Ok(body) => (body, "application/json", "json"),
            Err(err) => {
                return (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response();
            }
        },
        "markdown" | "md" | "" => (
            sessions::export_markdown(&export.session),
            "text/markdown; charset=utf-8",
            "md",
        ),
        other => {
            return (StatusCode::BAD_REQUEST, format!("unknown format '{other}'")).into_response();
        }
    };
    (
        StatusCode::OK,
        [
            ("Content-Type", mime.to_string()),
            (
                "Content-Disposition",
                format!("attachment; filename=\"{stem}.{extension}\""),
            ),
        ],
        body,
    )
        .into_response()
}

/// `POST /api/sessions/import`: a new chat from an exported one. Answers
/// with its id and title.
async fn import_session(
    Extension(caller): Extension<Caller>,
    Json(export): Json<sessions::SessionExport>,
) -> axum::response::Response {
    match sessions::import_session(export, caller.owner()) {
        Ok(session) => Json(json!({"id": session.id, "title": session.title})).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
    }
}

/// Removes one chat session, directory and all — History's per-row cross.
/// A missing or malformed id is a 404 rather than a 500: the row it came
/// from is stale either way, and the browser's answer to both is the same
/// (re-list, and the row is gone).
async fn delete_session(Path(id): Path<String>) -> impl IntoResponse {
    match sessions::delete_session_dir(&id) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => (StatusCode::NOT_FOUND, format!("{err:#}")).into_response(),
    }
}

/// Removes every chat session of the caller — History's **Clear all** footer. Reports how
/// many went, so the browser can say so; see
/// [`sessions::delete_all_sessions`] for why the caller's own current
/// session is not spared.
async fn clear_sessions(Extension(caller): Extension<Caller>) -> impl IntoResponse {
    match sessions::delete_all_sessions(&caller) {
        Ok(removed) => Json(json!({ "removed": removed })).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}")).into_response(),
    }
}

#[derive(Serialize)]
struct AttachmentView {
    name: String,
    mime: String,
    size: u64,
    /// What the server managed to read out of the file — exactly the text
    /// handed to the model, so the panel shows what was actually sent rather
    /// than a re-derived approximation. `None` for a format nothing could be
    /// extracted from (an unrecognised or binary type), which is the signal
    /// the UI uses to leave out the expand control entirely: there is
    /// nothing behind it.
    ///
    /// Already bounded by `attachments::MAX_TEXT_CHARS`, which marks its own
    /// truncation inline, so this adds no undisclosed cap.
    #[serde(skip_serializing_if = "Option::is_none")]
    text: Option<String>,
    /// Mermaid diagrams found inside the file, already drawn. An attachment
    /// is otherwise invisible to the reader — its text goes to the model and
    /// the UI shows only a chip — so a diagram someone attached would
    /// otherwise be the one thing they can't see in their own message.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    diagrams: Vec<DiagramView>,
    /// Set when the file held more diagrams than [`mermaid::MAX_PER_ATTACHMENT`],
    /// so the UI can say so rather than quietly showing a prefix.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    diagrams_capped: bool,
    /// For a picture: where the console loads it from
    /// (`/api/sessions/{id}/files/{name}`), so the chip shows the picture
    /// itself rather than a name.
    #[serde(skip_serializing_if = "Option::is_none")]
    image_url: Option<String>,
}

/// One drawn diagram as the browser needs it: the two theme variants (see
/// [`mermaid`] for why there are two) and the source it came from.
#[derive(Serialize)]
struct DiagramView {
    kind: &'static str,
    light: String,
    dark: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    light_png: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    dark_png: Option<String>,
    source: String,
    /// Natural size for the `<img>` — see [`mermaid::Diagram`] for why an
    /// unsized diagram reflows the transcript when it decodes.
    width: f64,
    height: f64,
}

/// Builds one attachment's view: what was read out of it, plus every
/// diagram drawn from it.
///
/// Called on session load and once per send, never per token — attachment
/// text doesn't change while a reply streams.
fn attachment_view(session_id: &str, attachment: sessions::Attachment) -> AttachmentView {
    let image_url = attachment
        .image
        .as_deref()
        .map(|name| sessions::file_url(session_id, name));
    let mut diagrams = Vec::new();
    let mut diagrams_found = 0;
    if let Some(text) = attachment.text.as_deref() {
        let found = mermaid::find_in_text(text);
        diagrams_found += found.len();
        diagrams.extend(found.into_iter().map(|found| {
            (
                found.offset,
                DiagramView {
                    kind: "mermaid",
                    light: found.diagram.light.clone(),
                    dark: found.diagram.dark.clone(),
                    light_png: None,
                    dark_png: None,
                    width: found.diagram.width,
                    height: found.diagram.height,
                    source: found.source,
                },
            )
        }));
        let found = plantuml::find_in_text(text);
        diagrams_found += found.len();
        diagrams.extend(found.into_iter().map(|found| {
            (
                found.offset,
                DiagramView {
                    kind: "plantuml",
                    light: found.diagram.light.clone(),
                    dark: found.diagram.dark.clone(),
                    light_png: Some(found.diagram.light_png.clone()),
                    dark_png: Some(found.diagram.dark_png.clone()),
                    width: found.diagram.width,
                    height: found.diagram.height,
                    source: found.source,
                },
            )
        }));
    }
    // Each parser walks only its own family, so sort the combined result by
    // fence position before applying the shared attachment cap.
    diagrams.sort_by_key(|(offset, _)| *offset);
    diagrams.truncate(mermaid::MAX_PER_ATTACHMENT);
    AttachmentView {
        name: attachment.name,
        mime: attachment.mime,
        size: attachment.size,
        text: attachment.text,
        diagrams_capped: diagrams_found > mermaid::MAX_PER_ATTACHMENT,
        diagrams: diagrams.into_iter().map(|(_, diagram)| diagram).collect(),
        image_url,
    }
}

#[derive(Serialize)]
struct SessionMessageView {
    role: String,
    content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    html: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generation_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stats: Option<sessions::AnswerStats>,
    // Name/type/size for the chip, plus any diagrams drawn out of the file.
    // The extracted text itself stays server-side.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<AttachmentView>,
    /// The rendered chain of thought, when the model wrote one. Absent
    /// otherwise, so the console shows a Thinking section only for a turn
    /// that actually has one.
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_html: Option<String>,
}

#[derive(Serialize)]
struct SessionView {
    id: String,
    created_at: u64,
    updated_at: u64,
    title: String,
    messages: Vec<SessionMessageView>,
    /// How many versions the last turn has (0 until it is edited or
    /// regenerated), and which one `messages` ends with.
    versions: usize,
    active_version: usize,
    /// The chat's own system prompt and sampling settings.
    settings: sessions::ChatSettings,
}

/// `PUT /api/sessions/{id}/settings`: the chat's own system prompt and
/// sampling settings, used from its next message on. Answers with them.
async fn set_session_settings(
    State(state): State<Arc<WebState>>,
    Path(id): Path<String>,
    Json(settings): Json<sessions::ChatSettings>,
) -> axum::response::Response {
    if let Err(err) = settings.check(MAX_TOKENS) {
        return (StatusCode::BAD_REQUEST, err).into_response();
    }
    if let Err(err) = state.virtual_model(&settings) {
        return (StatusCode::BAD_REQUEST, err).into_response();
    }
    match sessions::set_settings(&id, settings) {
        Ok(session) => Json(session.settings).into_response(),
        Err(err) => (StatusCode::NOT_FOUND, err.to_string()).into_response(),
    }
}

async fn get_session(
    State(state): State<Arc<WebState>>,
    Path(id): Path<String>,
) -> impl IntoResponse {
    match sessions::load_session(&id) {
        Ok(session) => Json(session_view(&state, session)).into_response(),
        Err(err) => (StatusCode::NOT_FOUND, err.to_string()).into_response(),
    }
}

/// `POST /api/sessions/{id}/versions/{index}`: show another version of the
/// last turn. Answers with the session as `GET` does.
async fn show_version(
    State(state): State<Arc<WebState>>,
    Path((id, index)): Path<(String, usize)>,
) -> impl IntoResponse {
    let mut session = match sessions::load_session(&id) {
        Ok(session) => session,
        Err(err) => return (StatusCode::NOT_FOUND, err.to_string()).into_response(),
    };
    match sessions::show_version(&mut session, index) {
        Ok(()) => Json(session_view(&state, session)).into_response(),
        Err(err) => (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
    }
}

fn session_view(state: &WebState, session: Session) -> SessionView {
    let versions = session.turn_versions.len();
    let active_version = session.active_version;
    SessionView {
        id: session.id.clone(),
        created_at: session.created_at,
        updated_at: session.updated_at,
        title: session.title,
        versions,
        active_version,
        settings: session.settings.clone(),
        messages: session
            .messages
            .into_iter()
            .map(|m| {
                let html = (m.role == "assistant").then(|| {
                    render::render_markdown_to_html(&m.content, state.project_licence.as_ref())
                });
                let reasoning_html = (!m.reasoning.is_empty())
                    .then(|| render::render_reasoning_to_html(&m.reasoning));
                SessionMessageView {
                    role: m.role,
                    content: m.content,
                    html,
                    generation_ms: m.generation_ms,
                    stats: m.stats,
                    attachments: m
                        .attachments
                        .into_iter()
                        .map(|a| attachment_view(&session.id, a))
                        .collect(),
                    reasoning_html,
                }
            })
            .collect(),
    }
}

#[derive(Deserialize)]
struct SendMessageRequest {
    content: String,
    #[serde(default)]
    attachments: Vec<attachments::IncomingAttachment>,
    #[serde(default)]
    mode: SendMode,
    /// The language to answer in, an ISO 639-1 code.
    #[serde(default)]
    reply_language: Option<String>,
}

/// What a message does to the conversation.
#[derive(Deserialize, Default, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum SendMode {
    /// A new turn.
    #[default]
    Send,
    /// A new wording of the last question, answered again: another version
    /// of the last turn, keeping that question's attachments.
    Edit,
    /// The last question answered again.
    Regenerate,
}

async fn send_message(
    State(state): State<Arc<WebState>>,
    Path(id): Path<String>,
    Json(req): Json<SendMessageRequest>,
) -> axum::response::Response {
    if let Some(code) = &req.reply_language
        && orangu::speech::language_name(code).is_none()
    {
        return (
            StatusCode::BAD_REQUEST,
            format!("reply_language must be an ISO 639-1 code, not '{code}'"),
        )
            .into_response();
    }
    let mut session = match sessions::load_session(&id) {
        Ok(session) => session,
        Err(err) => return (StatusCode::NOT_FOUND, err.to_string()).into_response(),
    };

    // An edit or a regeneration answers the last question again: it comes
    // off the conversation, and its attachments — already read and stored —
    // go with the question being answered.
    let mut content = req.content;
    let mut previous_attachments = None;
    if req.mode != SendMode::Send {
        match sessions::take_last_turn(&mut session) {
            Ok(question) => {
                if req.mode == SendMode::Regenerate {
                    content = question.content;
                }
                previous_attachments = Some(question.attachments);
            }
            Err(err) => return (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
        }
    }
    let req = SendMessageRequest {
        content,
        attachments: req.attachments,
        mode: req.mode,
        reply_language: req.reply_language,
    };

    // Decode + extract text from every attachment up front, so the prompt
    // and the persisted turn share exactly the same view of them.
    // OCR is CPU work. Keep it off the async request workers.
    let incoming = req.attachments;
    let mut extracted = match tokio::task::spawn_blocking(move || {
        incoming
            .iter()
            .map(attachments::extract)
            .collect::<anyhow::Result<Vec<Attachment>>>()
    })
    .await
    {
        Ok(Ok(attachments)) => attachments,
        Ok(Err(err)) => return (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
        Err(err) => {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("attachment extraction failed: {err}"),
            )
                .into_response();
        }
    };

    // The pictures among them are files already: an image model starts
    // from them again.
    let mut previous_pictures: Vec<(String, Vec<u8>)> = Vec::new();
    if let Some(previous) = previous_attachments {
        for att in &previous {
            if let Some(name) = &att.image
                && let Ok(bytes) =
                    sessions::file_path(&id, name).and_then(|path| Ok(std::fs::read(path)?))
            {
                previous_pictures.push((att.mime.clone(), bytes));
            }
        }
        extracted.extend(previous);
    }

    if req.content.trim().is_empty() && extracted.is_empty() {
        return (StatusCode::BAD_REQUEST, "message is empty").into_response();
    }

    // Pictures go to disk beside the transcript now, so the turn persisted
    // below — and every later visit — can show them; their bytes are also
    // what an image model starts from.
    let mut init_pictures: Vec<(String, Vec<u8>)> = Vec::new();
    for att in extracted.iter_mut() {
        if let Some(bytes) = att.image_bytes.take() {
            let extension = match att.mime.as_str() {
                "image/svg+xml" => "svg",
                mime => crate::engine::image::ImageFormat::from_mime(mime)
                    .unwrap_or(crate::engine::image::ImageFormat::Png)
                    .extension(),
            };
            match sessions::store_file(&id, extension, &bytes) {
                Ok(name) => att.image = Some(name),
                Err(err) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, format!("{err:#}")).into_response();
                }
            }
            init_pictures.push((att.mime.clone(), bytes));
        }
    }
    init_pictures.extend(previous_pictures);

    if state.engine.image.is_some() {
        return send_image_message(state, session, req.content, extracted, init_pictures).await;
    }
    if state.engine.video.is_some() {
        return send_video_message(state, session, req.content, extracted).await;
    }
    if state.engine.role == crate::config::Role::Audio {
        return send_audio_message(state, session, req.content, extracted).await;
    }

    let Some(template) = state.engine.chat_template.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "model has no tokenizer.chat_template; the web UI needs one",
        )
            .into_response();
    };

    let mut turn = conversation(
        &state,
        &session,
        &req.content,
        &extracted,
        req.reply_language.as_deref(),
    );
    match state.virtual_model(&session.settings) {
        Ok(Some(served)) => {
            let attached = served
                .attach_to_session(&state.engine.tokenizer, &mut turn.messages, &turn.written)
                .await;
            if let Err(refused) = attached {
                let message = refused.message().to_string();
                return (StatusCode::SERVICE_UNAVAILABLE, message).into_response();
            }
        }
        Ok(None) => {}
        Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
    }
    let pictures = std::mem::take(&mut turn.pictures);
    // Image, video and audio models have returned above: what is left
    // writes text, and may call tools.
    let console_tools = tools::ConsoleTools::new(&template, &session.id);
    let (prompt, head) = match render_prompt(
        &state,
        &template,
        &turn.messages,
        &pictures,
        Some(&console_tools.definitions),
    ) {
        Ok(rendered) => rendered,
        // {err:#} (anyhow's "alternate" chain format) rather than {err} —
        // the latter only prints the outermost context, losing exactly the
        // detail (which template line, which variable) that makes a
        // template-rendering error diagnosable at all.
        Err(err) => return (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response(),
    };
    // The head first, so the prompt that extends it reuses its tokens.
    let head = match head {
        Some(head) => {
            Some(crate::http::encode_prompt_off_runtime(&state.engine.tokenizer, head).await)
        }
        None => None,
    };
    let tokens = match (&state.engine.vision, pictures.is_empty()) {
        (Some(vision), false) => {
            // The session's stored pictures, as the data URLs a chat
            // request would have carried.
            let mut urls = Vec::with_capacity(pictures.len());
            for name in &pictures {
                let read = sessions::file_path(&id, name)
                    .and_then(|path| Ok(std::fs::read(path)?))
                    .map_err(|err| format!("{err:#}"));
                let bytes = match read {
                    Ok(bytes) => bytes,
                    Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
                };
                urls.push(format!(
                    "data:;base64,{}",
                    base64::Engine::encode(&base64::engine::general_purpose::STANDARD, bytes)
                ));
            }
            let (tokenizer, vision) = (state.engine.tokenizer.clone(), vision.clone());
            let encoded = tokio::task::spawn_blocking(move || {
                crate::http::openai::encode_with_pictures(&tokenizer, &vision, &prompt, &urls)
            })
            .await;
            match encoded {
                Ok(Ok(tokens)) => tokens,
                Ok(Err(err)) => {
                    return (StatusCode::BAD_REQUEST, format!("{err:#}")).into_response();
                }
                Err(err) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response();
                }
            }
        }
        _ => crate::http::encode_prompt_off_runtime(&state.engine.tokenizer, prompt).await,
    };
    // As for an OpenAI chat request: see `GenerateRequest::cache_point`.
    let cache_point = head.and_then(|head| crate::http::openai::cache_point_of(&head, &tokens));
    let stop_token_ids = state.engine.tokenizer.stop_token_ids();
    // The chat's own settings over the server's defaults.
    let defaults = SamplingParams::default();
    let sampling = SamplingParams {
        temperature: session
            .settings
            .temperature
            .map_or(defaults.temperature, |v| v as f32),
        top_p: session.settings.top_p.map_or(defaults.top_p, |v| v as f32),
        min_p: session.settings.min_p.map_or(defaults.min_p, |v| v as f32),
        ..defaults
    };
    let max_tokens = session.settings.max_tokens.unwrap_or(MAX_TOKENS);

    // On a workers channel the turn runs on the node that should serve it
    // (`workers::node::route`), as an API request would. The prompt goes as
    // tokens, since that node holds the same model. A turn with pictures
    // stays here: its tokens point at this node's own image embeddings.
    let routed = match crate::workers::node::route_async(false).await {
        Some(base) if pictures.is_empty() => {
            let peer = crate::http::peer::PeerGenerate {
                prompt_tokens: tokens.clone(),
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                min_p: sampling.min_p,
                max_tokens,
                cache_point,
            };
            match crate::http::peer::generate_on(&base, state.api_key.as_deref(), &peer).await {
                Ok(rx) => {
                    log::debug!("orangu-server: workers: routed a console turn to {base}");
                    Some((rx, base))
                }
                Err(err) => {
                    log::warn!(
                        "orangu-server: workers: could not route a console turn to {base}: {err}"
                    );
                    crate::workers::node::forward_failed(&base);
                    None
                }
            }
        }
        _ => None,
    };
    let (mut rx, routed_to) = match routed {
        Some((rx, base)) => (rx, Some(base)),
        None => (
            state
                .engine
                .generate(GenerateRequest {
                    // These endpoints have no structured-output field of their own.
                    json_output: false,
                    json_schema: None,
                    prompt_tokens: tokens,
                    sampling: sampling.clone(),
                    max_tokens,
                    stop_token_ids: stop_token_ids.clone(),
                    // The console is served by this process and has no
                    // coordinator in front of it, so it is this server's own
                    // role.
                    role: None,
                    cache_point,
                    background: false,
                    reasoning_budget: None,
                    cache_prompt: true,
                    // The web console keeps one conversation per session but
                    // has no notion of a slot; any free one is right.
                    id_slot: None,
                    timings_per_token: false,
                    call_markers: console_tools.call_markers(),
                    ..Default::default()
                })
                .await,
            None,
        ),
    };
    let mut messages = turn.messages;

    let user_message = req.content;
    let user_attachments = extracted;
    // What this turn's uploads turned into — extracted text and any drawn
    // diagrams — built once here rather than per token. Sent before the
    // first token so the user's own message can show it while the reply is
    // still generating; on a later visit `get_session` rebuilds the same
    // views, so a reload isn't what makes it appear. The browser only ever
    // had the raw bytes, so this is its first sight of what was read.
    let attachment_views: Vec<AttachmentView> = user_attachments
        .iter()
        .cloned()
        .map(|a| attachment_view(&session.id, a))
        .collect();

    let stream = async_stream::stream! {
        if !attachment_views.is_empty() {
            yield Ok::<_, Infallible>(
                axum::response::sse::Event::default()
                    .data(json!({"type": "attachments", "attachments": attachment_views}).to_string()),
            );
        }
        let mut full = String::new();
        let mut reasoning = String::new();
        // The last HTML sent for each of the two panes, so each frame can
        // carry what changed instead of the whole document. See
        // [`html_delta`] for why that matters here in particular.
        let mut sent_answer = String::new();
        let mut sent_reasoning = String::new();
        // The calls the reply makes, and where this round's text starts.
        let rules = || crate::http::chat_choice::CallRules {
            learned: console_tools.learned.clone(),
            ..Default::default()
        };
        let mut choice = crate::http::chat_choice::ChoiceStream::new(rules(), 0, 0);
        let mut calls = tools::Calls::default();
        let mut round = 0;
        let mut round_start = 0;
        let mut earlier_ms = 0u64;
        loop {
            let Some(event) = rx.recv().await else { break };
            match event {
                StreamEvent::PromptProgress { .. }
                | StreamEvent::Timings(_)
                | StreamEvent::Logprob(_)
                | StreamEvent::ReasoningLogprob(_) => {}
                StreamEvent::Reasoning(text) => {
                    reasoning.push_str(&text);
                    let html = render::render_reasoning_to_html(&reasoning);
                    let (keep, add) = html_delta(&sent_reasoning, &html);
                    yield Ok::<_, Infallible>(
                        axum::response::sse::Event::default()
                            .data(json!({"type": "reasoning", "keep": keep, "add": add}).to_string()),
                    );
                    sent_reasoning = html;
                }
                StreamEvent::Token(text) => {
                    let before = full.len();
                    for delta in choice.push(&text) {
                        if let Some(content) = delta.get("content").and_then(serde_json::Value::as_str) {
                            full.push_str(content);
                        }
                        calls.absorb(&delta);
                    }
                    if full.len() == before {
                        continue;
                    }
                    let html = render::render_markdown_to_html(&full, state.project_licence.as_ref());
                    let (keep, add) = html_delta(&sent_answer, &html);
                    yield Ok::<_, Infallible>(
                        axum::response::sse::Event::default()
                            .data(json!({"type": "token", "keep": keep, "add": add}).to_string()),
                    );
                    sent_answer = html;
                }
                StreamEvent::Done { finish_reason, stats } => {
                    let (deltas, _) = choice.finish(finish_reason);
                    for delta in deltas {
                        if let Some(content) = delta.get("content").and_then(serde_json::Value::as_str) {
                            full.push_str(content);
                        }
                        calls.absorb(&delta);
                    }
                    let made = std::mem::take(&mut calls).finished();
                    if !made.is_empty() && round < tools::MAX_ROUNDS {
                        // Run the calls, show each as a line, and let the
                        // model go on from their results.
                        round += 1;
                        earlier_ms += stats.generate_time.as_millis() as u64;
                        let said = full[round_start..].to_string();
                        let mut results = Vec::with_capacity(made.len());
                        for call in &made {
                            let (result, line) = console_tools.run(call).await;
                            results.push(result);
                            full.push_str(&line);
                        }
                        let html = render::render_markdown_to_html(&full, state.project_licence.as_ref());
                        let (keep, add) = html_delta(&sent_answer, &html);
                        yield Ok::<_, Infallible>(
                            axum::response::sse::Event::default()
                                .data(json!({"type": "token", "keep": keep, "add": add}).to_string()),
                        );
                        sent_answer = html;
                        messages.extend(tools::turn_messages(&said, &made, &results));
                        round_start = full.len();
                        let prompt = match render_prompt(&state, &template, &messages, &[], Some(&console_tools.definitions)) {
                            Ok((prompt, _)) => prompt,
                            Err(err) => {
                                yield Ok(axum::response::sse::Event::default()
                                    .data(json!({"type": "error", "message": format!("{err:#}")}).to_string()));
                                break;
                            }
                        };
                        let tokens = crate::http::encode_prompt_off_runtime(&state.engine.tokenizer, prompt).await;
                        choice = crate::http::chat_choice::ChoiceStream::new(rules(), 0, 0);
                        rx = state
                            .engine
                            .generate(GenerateRequest {
                                json_output: false,
                                json_schema: None,
                                prompt_tokens: tokens,
                                sampling: sampling.clone(),
                                max_tokens,
                                stop_token_ids: stop_token_ids.clone(),
                                role: None,
                                cache_point: None,
                                background: false,
                                reasoning_budget: None,
                                cache_prompt: true,
                                id_slot: None,
                                timings_per_token: false,
                                call_markers: console_tools.call_markers(),
                                ..Default::default()
                            })
                            .await;
                        continue;
                    }
                    let full = state.engine.tokenizer.clean_up_tokenization_spaces(&full);
                    let reasoning = state.engine.tokenizer.clean_up_tokenization_spaces(&reasoning);
                    // Whole rather than as a delta, once: the reader's copy
                    // is now the one that gets saved, copied and re-rendered,
                    // and it costs one frame to know it matches the server's
                    // exactly.
                    let html = render::render_markdown_to_html(&full, state.project_licence.as_ref());
                    let reasoning_html = render::render_reasoning_to_html(&reasoning);
                    let generation_ms = earlier_ms + stats.generate_time.as_millis() as u64;
                    let answer_stats = sessions::AnswerStats {
                        prompt_tokens: stats.prompt_tokens,
                        cached_tokens: stats.cached_tokens,
                        output_tokens: stats.generated_tokens,
                        prompt_ms: stats.prompt_time.as_millis() as u64,
                    };
                    if let Err(err) = sessions::append_turn(&mut session, &user_message, user_attachments, &full, &reasoning, Some(generation_ms), Some(answer_stats)) {
                        yield Ok(axum::response::sse::Event::default()
                            .data(json!({"type": "error", "message": err.to_string()}).to_string()));
                        break;
                    }
                    let truncated = finish_reason == FinishReason::Length;
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "done", "html": html, "reasoning_html": reasoning_html, "content": full, "reasoning": reasoning, "truncated": truncated, "context_full": stats.context_full(), "generation_ms": generation_ms, "stats": answer_stats, "route": turn_route(&stats, routed_to.as_deref()), "versions": session.turn_versions.len(), "active_version": session.active_version}).to_string()));
                    break;
                }
                event @ (StreamEvent::Overloaded
                | StreamEvent::Error(_)
                | StreamEvent::NoRoom(_)) => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(stream_error_data(&event)));
                    break;
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// Serializes terminal `StreamEvent` failures in the `{"type": "error", "message": ...}`
/// shape expected by `app.js`'s SSE reader.
fn stream_error_data(event: &StreamEvent) -> String {
    let message = match event {
        StreamEvent::Overloaded => crate::http::OVERLOADED_MESSAGE,
        StreamEvent::Error(err) | StreamEvent::NoRoom(err) => err.as_str(),
        _ => unreachable!("stream_error_data only accepts terminal error events"),
    };
    json!({"type": "error", "message": message}).to_string()
}

/// A picture's size as its caption gives it: `1920x1080`, or for one the
/// model capped, `2720x1536 (3840x2160 asked; the largest this model
/// draws)` — so a capped picture is not taken for the size that was set.
fn image_caption_size(image: &crate::engine::image::GeneratedImage) -> String {
    match image.requested_size() {
        Some(asked) => format!(
            "{} ({asked} asked; the largest this model draws)",
            image.size()
        ),
        None => image.size(),
    }
}

/// A chat turn on a `qwen_image` server: the message is the prompt, the
/// attached pictures are what the picture starts from, and the answer is
/// the picture — kept as a file beside the transcript and written into the
/// assistant's message as a markdown image, so a reload renders it the same
/// way the live turn did.
///
/// The picture comes back in the format it was sent in (a JPEG stays a
/// JPEG; an SVG an SVG document carrying the picture as PNG) and at its own
/// proportions, bounded by the configured size; without one, it is the
/// server's `image_size`. Progress goes out once per step, since a picture
/// is minutes rather than tokens.
async fn send_image_message(
    state: Arc<WebState>,
    mut session: Session,
    user_message: String,
    user_attachments: Vec<Attachment>,
    init_pictures: Vec<(String, Vec<u8>)>,
) -> axum::response::Response {
    let Some(pipeline) = state.engine.image.clone() else {
        return (StatusCode::NOT_IMPLEMENTED, "not an image model").into_response();
    };
    let request = match crate::http::images::build_request(
        &pipeline.defaults(),
        pipeline.variant,
        pipeline.max_pictures(),
        crate::http::images::ImageParams {
            prompt: &user_message,
            negative_prompt: None,
            size: None,
            output_format: None,
            seed: None,
            steps: None,
            cfg_scale: None,
            init: init_pictures,
            strength: None,
        },
    ) {
        Ok(request) => request,
        Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
    };
    let attachment_views: Vec<AttachmentView> = user_attachments
        .iter()
        .cloned()
        .map(|a| attachment_view(&session.id, a))
        .collect();
    let (mut rx, cancel) = pipeline.spawn(request);
    let stream = async_stream::stream! {
        // Held for the stream's life: the browser's Stop button closes the
        // connection, and that must stop the steps still to run.
        let _cancel = cancel;
        if !attachment_views.is_empty() {
            yield Ok::<_, Infallible>(
                axum::response::sse::Event::default()
                    .data(json!({"type": "attachments", "attachments": attachment_views}).to_string()),
            );
        }
        loop {
            let Some(event) = rx.recv().await else { break };
            match event {
                ImageEvent::Progress(p) => {
                    let eta = p.eta_seconds();
                    yield Ok(axum::response::sse::Event::default().data(
                        json!({"type": "progress", "step": p.step, "steps": p.steps, "eta_seconds": eta}).to_string(),
                    ));
                }
                ImageEvent::Done(image) => {
                    let name = match sessions::store_file(&session.id, image.format.extension(), &image.bytes) {
                        Ok(name) => name,
                        Err(err) => {
                            yield Ok(axum::response::sse::Event::default()
                                .data(json!({"type": "error", "message": format!("{err:#}")}).to_string()));
                            break;
                        }
                    };
                    let alt = user_message.replace(['[', ']', '\n'], " ");
                    let content = format!(
                        "![{alt}]({})\n\n*{}, {} steps, seed {}*",
                        sessions::file_url(&session.id, &name),
                        image_caption_size(&image), image.steps, image.seed
                    );
                    let html = render::render_markdown_to_html(&content, state.project_licence.as_ref());
                    let generation_ms = image.elapsed.as_millis() as u64;
                    if let Err(err) = sessions::append_turn_with_seed(&mut session, &user_message, user_attachments, &content, "", Some(generation_ms), None, Some(image.seed)) {
                        yield Ok(axum::response::sse::Event::default()
                            .data(json!({"type": "error", "message": err.to_string()}).to_string()));
                        break;
                    }
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "done", "html": html, "reasoning_html": "", "content": content, "reasoning": "", "truncated": false, "generation_ms": generation_ms, "image": true, "versions": session.turn_versions.len(), "active_version": session.active_version}).to_string()));
                    break;
                }
                ImageEvent::Error(err) => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "error", "message": err}).to_string()));
                    break;
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// A console turn on a video model: the message is the prompt, the reply is
/// the clip, kept beside the transcript as an MP4 and shown as a player with
/// a caption. Progress is the image turn's (`step`, `steps`, `eta_seconds`)
/// plus the `phase` running — encoding the prompt, either stage, decoding,
/// the sound, the file.
async fn send_video_message(
    state: Arc<WebState>,
    mut session: Session,
    user_message: String,
    user_attachments: Vec<Attachment>,
) -> axum::response::Response {
    let Some(pipeline) = state.engine.video.clone() else {
        return (StatusCode::NOT_IMPLEMENTED, "not a video model").into_response();
    };
    let request = match crate::http::videos::build_request(
        &pipeline.defaults(),
        crate::http::videos::VideoParams {
            prompt: &user_message,
            ..Default::default()
        },
    ) {
        Ok(request) => request,
        Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
    };
    if let Err(err) = crate::engine::video::Plan::new(&request, pipeline.has_upscaler()) {
        return (StatusCode::BAD_REQUEST, err.to_string()).into_response();
    }
    let attachment_views: Vec<AttachmentView> = user_attachments
        .iter()
        .cloned()
        .map(|a| attachment_view(&session.id, a))
        .collect();
    let (mut rx, cancel) = pipeline.spawn(request);
    let stream = async_stream::stream! {
        // Held for the stream's life: Stop closes the connection, and that
        // stops the clip at its next block.
        let _cancel = cancel;
        if !attachment_views.is_empty() {
            yield Ok::<_, Infallible>(
                axum::response::sse::Event::default()
                    .data(json!({"type": "attachments", "attachments": attachment_views}).to_string()),
            );
        }
        loop {
            let Some(event) = rx.recv().await else { break };
            match event {
                crate::engine::video::VideoEvent::Progress(p) => {
                    yield Ok(axum::response::sse::Event::default().data(
                        json!({"type": "progress", "step": p.step, "steps": p.steps, "phase": p.phase, "eta_seconds": p.eta_seconds}).to_string(),
                    ));
                }
                crate::engine::video::VideoEvent::Done(video) => {
                    let name = match sessions::store_file(&session.id, "mp4", &video.bytes) {
                        Ok(name) => name,
                        Err(err) => {
                            yield Ok(axum::response::sse::Event::default()
                                .data(json!({"type": "error", "message": format!("{err:#}")}).to_string()));
                            break;
                        }
                    };
                    let alt = user_message.replace(['[', ']', '\n'], " ");
                    let content = format!(
                        "![{alt}]({})\n\n*{}x{}, {} frames at {} fps ({:.1} s), {}, seed {}*",
                        sessions::file_url(&session.id, &name),
                        video.width,
                        video.height,
                        video.frames,
                        video.fps,
                        video.seconds(),
                        if video.has_audio { "with sound" } else { "silent" },
                        video.seed
                    );
                    let html = render::render_markdown_to_html(&content, state.project_licence.as_ref());
                    let generation_ms = video.elapsed.as_millis() as u64;
                    if let Err(err) = sessions::append_turn(&mut session, &user_message, user_attachments, &content, "", Some(generation_ms), None) {
                        yield Ok(axum::response::sse::Event::default()
                            .data(json!({"type": "error", "message": err.to_string()}).to_string()));
                        break;
                    }
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "done", "html": html, "reasoning_html": "", "content": content, "reasoning": "", "truncated": false, "generation_ms": generation_ms, "video": true, "versions": session.turn_versions.len(), "active_version": session.active_version}).to_string()));
                    break;
                }
                crate::engine::video::VideoEvent::Error(err) => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "error", "message": err}).to_string()));
                    break;
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// A console turn on a speech model: the message is the text, the reply is
/// it spoken, kept beside the transcript (as WAV, or FLAC when that is the
/// default format — a browser plays either) and shown as a player with a
/// caption. Progress is the image turn's shape with the `phase` running:
/// the seconds spoken so far, then the codec's decoding.
async fn send_audio_message(
    state: Arc<WebState>,
    mut session: Session,
    user_message: String,
    user_attachments: Vec<Attachment>,
) -> axum::response::Response {
    let Some(pipeline) = state.engine.audio.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "this server has no text-to-speech model",
        )
            .into_response();
    };
    let defaults = pipeline.defaults();
    let request = match crate::http::audio::build_request(
        &defaults,
        crate::http::audio::SpeechParams {
            text: &user_message,
            ..Default::default()
        },
    ) {
        Ok(request) => request,
        Err(err) => return (StatusCode::BAD_REQUEST, err).into_response(),
    };
    if request.text.trim().is_empty() {
        return (StatusCode::BAD_REQUEST, "there is no text to speak").into_response();
    }
    let format = match defaults.format {
        crate::engine::audio::AudioFormat::Flac => crate::engine::audio::AudioFormat::Flac,
        _ => crate::engine::audio::AudioFormat::Wav,
    };
    let frame_rate = pipeline.frame_rate();
    let attachment_views: Vec<AttachmentView> = user_attachments
        .iter()
        .cloned()
        .map(|a| attachment_view(&session.id, a))
        .collect();
    let started = std::time::Instant::now();
    let (mut rx, cancel) = pipeline.spawn(request);
    let stream = async_stream::stream! {
        // Held for the stream's life: Stop closes the connection, and that
        // stops the clip at its next frame.
        let _cancel = cancel;
        if !attachment_views.is_empty() {
            yield Ok::<_, Infallible>(
                axum::response::sse::Event::default()
                    .data(json!({"type": "attachments", "attachments": attachment_views}).to_string()),
            );
        }
        loop {
            let Some(event) = rx.recv().await else { break };
            match event {
                crate::engine::audio::SpeechEvent::Progress(p) => {
                    let (phase, step, steps) = match p {
                        crate::engine::audio::Progress::Prompt => ("reading the text".to_string(), 0, 0),
                        crate::engine::audio::Progress::Speaking { frames } => (
                            format!("speaking — {:.1} s so far", frames as f64 / frame_rate),
                            0,
                            0,
                        ),
                        crate::engine::audio::Progress::Decoding { frames, of } => {
                            ("decoding".to_string(), frames, of)
                        }
                    };
                    yield Ok(axum::response::sse::Event::default().data(
                        json!({"type": "progress", "step": step, "steps": steps, "phase": phase, "eta_seconds": null}).to_string(),
                    ));
                }
                crate::engine::audio::SpeechEvent::Done(speech) => {
                    crate::http::audio::log_speech(&speech, started.elapsed(), " (web console)");
                    let bytes = format.encode(&speech.samples, speech.sample_rate);
                    let name = match sessions::store_file(&session.id, format.label(), &bytes) {
                        Ok(name) => name,
                        Err(err) => {
                            yield Ok(axum::response::sse::Event::default()
                                .data(json!({"type": "error", "message": format!("{err:#}")}).to_string()));
                            break;
                        }
                    };
                    let alt = user_message.replace(['[', ']', '\n'], " ");
                    let content = format!(
                        "![{alt}]({})\n\n*{:.1} s, voice {}, language {}, seed {}{}*",
                        sessions::file_url(&session.id, &name),
                        speech.seconds(),
                        speech.voice,
                        speech.language,
                        speech.seed,
                        if speech.finished { "" } else { " — cut at the length limit" },
                    );
                    let html = render::render_markdown_to_html(&content, state.project_licence.as_ref());
                    let generation_ms = started.elapsed().as_millis() as u64;
                    if let Err(err) = sessions::append_turn(&mut session, &user_message, user_attachments, &content, "", Some(generation_ms), None) {
                        yield Ok(axum::response::sse::Event::default()
                            .data(json!({"type": "error", "message": err.to_string()}).to_string()));
                        break;
                    }
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "done", "html": html, "reasoning_html": "", "content": content, "reasoning": "", "truncated": false, "generation_ms": generation_ms, "audio": true, "versions": session.turn_versions.len(), "active_version": session.active_version}).to_string()));
                    break;
                }
                crate::engine::audio::SpeechEvent::Error(err) => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(json!({"type": "error", "message": err}).to_string()));
                    break;
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

/// Serves a file kept beside a session's transcript — an attached or a
/// generated picture, or a generated clip (with `Range`, so the player can
/// seek). The name is checked by [`sessions::file_path`], which only ever
/// produces a path inside that session's own `files/` directory.
async fn session_file(
    Path((id, name)): Path<(String, String)>,
    headers: axum::http::HeaderMap,
) -> impl IntoResponse {
    let path = match sessions::file_path(&id, &name) {
        Ok(path) => path,
        Err(err) => return (StatusCode::NOT_FOUND, err.to_string()).into_response(),
    };
    let Ok(bytes) = tokio::fs::read(&path).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    match path.extension().and_then(|e| e.to_str()) {
        Some("mp4") => return crate::http::videos::mp4_response(&bytes, &headers),
        Some("wav") => return crate::http::videos::ranged_response(&bytes, &headers, "audio/wav"),
        Some("flac") => {
            return crate::http::videos::ranged_response(&bytes, &headers, "audio/flac");
        }
        _ => {}
    }
    let content_type = match path.extension().and_then(|e| e.to_str()) {
        Some("svg") => "image/svg+xml",
        Some(ext) => crate::engine::image::ImageFormat::from_extension(ext)
            .map(|f| f.mime())
            .unwrap_or("application/octet-stream"),
        None => "application/octet-stream",
    };
    (
        [
            ("content-type", content_type),
            ("cache-control", "private, max-age=31536000, immutable"),
        ],
        bytes,
    )
        .into_response()
}

/// What changed between the last HTML sent for a pane and the current one:
/// how much of the reader's copy to keep, and what to append to it.
///
/// The transcript is re-rendered from the whole message on every token, and
/// used to be *sent* whole too. That is quadratic in the reply's length and
/// it is not a small constant: one measured 8192-token answer with 19 code
/// blocks came to 8193 frames and **590 MB** over the wire, for a reply
/// whose final HTML is 200 KB. Decode held at ~1.1 tok/s throughout, so
/// none of that was the model — it was the same document, re-serialised
/// once per token and re-parsed by the browser once per token.
///
/// Rendering stays whole-document, because markdown is not incrementally
/// parseable — a table row, a setext underline or a closing fence changes
/// how earlier lines render. Only the *transport* is incremental: the two
/// renders share a prefix (growing text almost always appends), so the
/// frame carries the divergence. The client's copy stays byte-identical to
/// the server's, and `done` re-sends the finished document whole to
/// guarantee it.
///
/// `keep` is counted in UTF-16 code units, the unit JavaScript's
/// `String.prototype.slice` indexes in — counting bytes or `char`s here
/// would truncate the reader's copy mid-way through the first emoji in the
/// reply, and models do write them.
fn html_delta<'a>(sent: &str, current: &'a str) -> (usize, &'a str) {
    let mut keep_utf16 = 0;
    let mut keep_bytes = 0;
    for (previous, next) in sent.chars().zip(current.chars()) {
        if previous != next {
            break;
        }
        keep_utf16 += next.len_utf16();
        keep_bytes += next.len_utf8();
    }
    (keep_utf16, &current[keep_bytes..])
}

/// Where a console turn ran, for the topology view in Settings › Workers:
/// `routed_to` is the API address of the channel node the turn was sent to
/// (the address an API answer names in `x-orangu-routed-to`), `null` when it
/// ran here, and `workers` is the turn's time at each node of the tree that
/// served it, in the shape of an API answer's `timings.workers` — empty when
/// that node runs the model alone.
fn turn_route(
    stats: &crate::engine::generate::GenerateStats,
    routed_to: Option<&str>,
) -> serde_json::Value {
    let timings = crate::http::openai::timings_json(stats);
    json!({
        "routed_to": routed_to,
        "workers": timings.get("workers").cloned().unwrap_or_else(|| json!([])),
    })
}

/// A chat with its new question, before it is a prompt.
struct Conversation {
    /// What the model reads, attached files included.
    messages: Vec<ChatMessage>,
    /// The same messages as they were typed.
    written: Vec<ChatMessage>,
    /// With a vision tower, the stored pictures in the order their sentinels
    /// stand in `messages`.
    pictures: Vec<String>,
}

fn conversation(
    state: &WebState,
    session: &Session,
    new_message: &str,
    new_attachments: &[Attachment],
    reply_language: Option<&str>,
) -> Conversation {
    let mut pictures = Vec::new();
    let seen = state.engine.vision.is_some();
    // Each message's stored attachments (with their extracted text) are
    // folded back into its content here rather than being persisted inline,
    // so the transcript stays clean while the model still sees the document
    // — on this turn and on every follow-up turn that replays the history.
    let mut messages: Vec<ChatMessage> = session
        .messages
        .iter()
        .map(|m: &SessionMessage| {
            ChatMessage::text(
                &m.role,
                &attachments::compose_content_for_query(
                    &m.content,
                    &m.attachments,
                    new_message,
                    seen.then_some(&mut pictures),
                ),
            )
        })
        .collect();
    let mut written: Vec<ChatMessage> = session
        .messages
        .iter()
        .map(|m| ChatMessage::text(&m.role, &m.content))
        .collect();
    // The chat's own system prompt comes first.
    let system_prompt = match reply_language {
        Some(code) => {
            orangu::speech::with_reply_line(session.settings.system_prompt.trim(), Some(code))
        }
        None => session.settings.system_prompt.trim().to_string(),
    };
    if !system_prompt.is_empty() {
        let system = ChatMessage::text("system", &system_prompt);
        messages.insert(0, system.clone());
        written.insert(0, system);
    }
    messages.push(ChatMessage::text(
        "user",
        &attachments::compose_content(new_message, new_attachments, seen.then_some(&mut pictures)),
    ));
    written.push(ChatMessage::text("user", new_message));
    Conversation {
        messages,
        written,
        pictures,
    }
}

/// The prompt for `messages` and, for a model whose state cannot be rewound,
/// the same conversation rendered without the generation prompt when that
/// is a prefix of it — the end of the turn the next one repeats.
fn render_prompt(
    state: &WebState,
    template: &ChatTemplate,
    messages: &[ChatMessage],
    pictures: &[String],
    tools: Option<&serde_json::Value>,
) -> anyhow::Result<(String, Option<String>)> {
    let bos = state
        .engine
        .tokenizer
        .bos_token
        .and_then(|id| state.engine.tokenizer.token_text(id))
        .unwrap_or("");
    let eos = state
        .engine
        .tokenizer
        .eos_token
        .and_then(|id| state.engine.tokenizer.token_text(id))
        .unwrap_or("");

    // Reasoning is governed by the server's *role* (a CLI choice on
    // `orangu-server`), not by the web console — so this mirrors
    // `http::openai::chat_completions` exactly: pass the role's
    // `enable_thinking` to the template, and for a reasoning-suppressing
    // role (`Role::Review`) also pre-fill an empty, already-closed think
    // block for templates that don't honor the flag. A reasoning-enabled
    // role still thinks; the raw `<think>`/`</think>` framing tokens never
    // reach the stream regardless (the generate loop drops special tokens),
    // so a suppressing role gives a direct answer and a thinking role shows
    // its reasoning prose without the literal tags.
    let mut prompt =
        template.render_with_tools(messages, true, bos, eos, state.engine.reasoning(), tools)?;
    crate::http::openai::append_reasoning_suppression(
        &mut prompt,
        state.engine.role,
        &state.engine.tokenizer,
    );
    let head = state
        .engine
        .recurrent
        .then(|| {
            template
                .render_with_tools(messages, false, bos, eos, state.engine.reasoning(), tools)
                .ok()
        })
        .flatten()
        .filter(|head| prompt.starts_with(head.as_str()) && head.len() < prompt.len())
        .filter(|_| pictures.is_empty());
    Ok((prompt, head))
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::Engine as _;

    fn upload(name: &str, mime: &str, body: &str) -> AttachmentView {
        let incoming = attachments::IncomingAttachment {
            name: name.to_string(),
            mime: mime.to_string(),
            data: base64::engine::general_purpose::STANDARD.encode(body.as_bytes()),
        };
        attachment_view(
            "00000000-0000-4000-8000-000000000000",
            attachments::extract(&incoming).expect("extracts"),
        )
    }

    #[test]
    fn a_mermaid_file_upload_arrives_as_a_drawn_diagram() {
        // The whole path an attachment takes: browser bytes -> base64
        // decode -> text extraction -> diagram detection -> rendered view.
        // A `.mmd` has no fence around it, so this only works because the
        // header gate recognises a bare diagram.
        let view = upload(
            "architecture.mmd",
            "",
            "flowchart TD\n    A[Start] --> B[Done]\n",
        );
        assert_eq!(view.diagrams.len(), 1);
        assert!(
            view.diagrams[0]
                .light
                .starts_with("data:image/svg+xml;base64,")
        );
        assert!(view.diagrams[0].source.contains("flowchart TD"));
        assert!(!view.diagrams_capped);
    }

    #[test]
    fn a_markdown_upload_yields_the_diagrams_inside_it() {
        let view = upload(
            "design.md",
            "text/markdown",
            "# Design\n\nProse.\n\n```mermaid\nsequenceDiagram\n    A->>B: hi\n```\n",
        );
        assert_eq!(view.diagrams.len(), 1);
        assert!(view.diagrams[0].source.contains("sequenceDiagram"));
    }

    #[test]
    fn a_plantuml_upload_includes_svg_png_and_kind() {
        let view = upload(
            "login.puml",
            "",
            "@startuml\nAlice -> Bob: Login\nBob --> Alice: OK\n@enduml\n",
        );
        assert_eq!(view.diagrams.len(), 1);
        let diagram = &view.diagrams[0];
        assert_eq!(diagram.kind, "plantuml");
        assert!(diagram.light.starts_with("/api/diagrams/"));
        assert!(
            diagram
                .light_png
                .as_deref()
                .is_some_and(|png| png.ends_with("/light.png"))
        );
    }

    #[test]
    fn attachment_diagrams_keep_their_source_order_across_families() {
        let view = upload(
            "mixed.md",
            "text/markdown",
            "```plantuml\n@startuml\nA -> B: first\n@enduml\n```\n\n```mermaid\nflowchart LR\n  C --> D\n```\n\n```puml\n@startuml\nE -> F: third\n@enduml\n```\n",
        );
        assert_eq!(view.diagrams.len(), 3);
        assert_eq!(view.diagrams[0].kind, "plantuml");
        assert_eq!(view.diagrams[1].kind, "mermaid");
        assert_eq!(view.diagrams[2].kind, "plantuml");
    }

    #[test]
    fn an_ordinary_upload_yields_no_diagrams() {
        // The common case, and the one a false positive would ruin: this
        // must stay an ordinary chip with nothing drawn under it.
        let view = upload("main.rs", "", "fn main() {\n    println!(\"hi\");\n}\n");
        assert!(view.diagrams.is_empty());
        assert_eq!(view.name, "main.rs");
    }

    #[test]
    fn a_binary_upload_offers_nothing_to_expand() {
        // `text: None` and no diagrams is what tells the UI to render a
        // plain chip with no expand control — there would be nothing behind
        // it. A format we can't read must not advertise otherwise.
        let incoming = attachments::IncomingAttachment {
            name: "blob.bin".into(),
            mime: "application/octet-stream".into(),
            data: base64::engine::general_purpose::STANDARD.encode([0u8, 1, 2, 255]),
        };
        let view = attachment_view(
            "00000000-0000-4000-8000-000000000000",
            attachments::extract(&incoming).unwrap(),
        );
        assert!(view.text.is_none());
        assert!(view.diagrams.is_empty());
    }

    #[test]
    fn a_readable_upload_carries_its_text_for_the_expand_panel() {
        // The counterpart: anything we could read must send back exactly
        // what the model got, so the panel shows what was actually sent.
        let view = upload("notes.txt", "text/plain", "hello there");
        assert_eq!(view.text.as_deref(), Some("hello there"));
    }

    /// The ordinary streaming case: the render grew by a word, so that is
    /// all that goes over the wire. Sending the document instead is what
    /// made one 8192-token reply cost 590 MB.
    #[test]
    fn a_delta_carries_only_what_the_render_added() {
        assert_eq!(
            super::html_delta("<p>Hello</p>", "<p>Hello there</p>"),
            (8, " there</p>")
        );
    }

    /// Markdown re-renders are not always append-only — a closing fence
    /// turns a paragraph into a code block, a second row turns a line into
    /// a table — so the delta has to be able to *replace* a tail, and the
    /// reader's copy has to end up byte-identical either way.
    #[test]
    fn a_delta_replaces_a_tail_the_render_rewrote() {
        let sent = "<p>```c int x;</p>";
        let current = "<pre><code>int x;</code></pre>";
        let (keep, add) = super::html_delta(sent, current);
        assert_eq!(&sent[..keep], "<p");
        assert_eq!(format!("{}{add}", &sent[..keep]), current);
    }

    /// `keep` is counted in UTF-16 code units, because the browser slices
    /// in them. Counted in bytes, an emoji before the divergence would
    /// leave the reader's copy cut through the middle of a character —
    /// and a model that ends its answers "Want me to explain? 😊" writes
    /// one of these in the first paragraph.
    #[test]
    fn a_delta_counts_the_units_the_browser_slices_in() {
        // "😊" is 4 bytes, 2 UTF-16 units, 1 char — three different
        // answers, and only one of them is the one the client needs.
        let (keep, add) = super::html_delta("<p>😊</p>", "<p>😊 hi</p>");
        assert_eq!(keep, "<p>".len() + 2);
        assert_eq!(add, " hi</p>");
    }

    /// Nothing rendered yet: keep nothing, send everything.
    /// A turn served here by a tree names each node's time and no routing;
    /// a turn sent elsewhere names the node's API address; a turn without a
    /// tree carries an empty list rather than none, so the console reads
    /// one shape.
    #[test]
    fn a_turn_route_names_the_node_and_each_stage() {
        use std::time::Duration;
        let mut stats = crate::engine::generate::GenerateStats {
            prompt_tokens: 3,
            cached_tokens: 0,
            prompt_time: Duration::from_millis(5),
            generated_tokens: 2,
            generate_time: Duration::from_millis(7),
            dropped_tokens: 0,
            workers: Vec::new(),
            context_limit: None,
        };
        let alone = super::turn_route(&stats, None);
        assert!(alone["routed_to"].is_null());
        assert_eq!(alone["workers"], json!([]));

        stats.workers = vec![
            ("top".to_string(), Duration::from_millis(12)),
            ("10.0.0.2:8400".to_string(), Duration::from_millis(31)),
        ];
        let routed = super::turn_route(&stats, Some("http://10.0.0.3:8400"));
        assert_eq!(routed["routed_to"], "http://10.0.0.3:8400");
        assert_eq!(routed["workers"][0]["node"], "top");
        assert_eq!(routed["workers"][1]["node"], "10.0.0.2:8400");
        assert_eq!(routed["workers"][1]["ms"], 31.0);
    }

    #[test]
    fn the_first_delta_is_the_whole_render() {
        assert_eq!(super::html_delta("", "<p>Hi</p>"), (0, "<p>Hi</p>"));
    }

    #[test]
    fn overloaded_stream_event_uses_web_error_payload() {
        for (event, expected_msg) in [
            (StreamEvent::Overloaded, crate::http::OVERLOADED_MESSAGE),
            (StreamEvent::Error("boom".to_string()), "boom"),
            (StreamEvent::NoRoom("full".to_string()), "full"),
        ] {
            let raw = super::stream_error_data(&event);
            let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
            assert_eq!(parsed["type"], "error");
            assert_eq!(parsed["message"], expected_msg);
            assert!(parsed.get("error").is_none());
        }
    }
}
