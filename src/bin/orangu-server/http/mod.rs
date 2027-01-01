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

//! Router assembly and shared state. Endpoint handlers live in
//! `http::openai` (OpenAI-compatible), `http::anthropic`
//! (Anthropic-compatible) and `http::native` (llama.cpp-native); shutdown
//! is handled here since it's none of them.

pub mod anthropic;
pub mod attach;
pub mod audio;
pub(crate) mod chat_choice;
pub mod compaction;
pub mod images;
pub mod infill;
pub mod native;
pub mod openai;
pub mod peer;
pub mod public_net;
pub mod responses;
pub mod transcriptions;
pub mod videos;

use crate::engine::backend::Backend;
use crate::engine::generate::Engine;
use axum::{
    Router,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    routing::{get, post},
};
use std::{net::SocketAddr, path::PathBuf, sync::Arc, time::Instant};
use tokio::sync::mpsc;

impl orangu::files_http::WorkspaceState for AppState {
    fn workspace(&self) -> &std::path::Path {
        &self.workspace
    }
}

pub struct AppState {
    pub engine: Arc<Engine>,
    /// The bearer token every request must carry, or `None` for an open
    /// server — see [`require_api_key`].
    pub api_key: Option<String>,
    /// What `general.name`/the resolved model spec reports as the model's
    /// "id" in `/v1/models` and `/props` — not necessarily a real file path,
    /// so a client can display it directly.
    pub model_label: String,
    /// The served file's `general.architecture`, as the banner prints it.
    /// Not always `engine.model.config().architecture`: on a `qwen_image`
    /// server the engine's model is the text encoder (`qwen2vl`), and this
    /// is what says so.
    pub architecture: String,
    /// Backend and device this model is running on, exactly as the startup
    /// banner prints it (e.g. `Vulkan/AMD Radeon RX 5500M (RADV NAVI14)`).
    /// Reported by `/props` so a benchmark can record *what* it measured
    /// alongside the numbers — a throughput figure with no device attached
    /// to it cannot be compared against anything later.
    pub backend_label: String,
    /// Which GPU kernels and tuning constants this device actually came up
    /// with — `VulkanBackend::tuning_report`, or `None` for a backend that
    /// has no such selection to make (CPU/CUDA/OpenCL/ROCm). Reported by
    /// `/props` for the same reason `backend_label` is, one level deeper:
    /// the label says *which device*, this says *which of its kernels*, and
    /// on a GPU whose defaults were swept on different hardware that is the
    /// difference between a comparable number and an anecdote.
    pub gpu_tuning: Option<serde_json::Value>,
    /// The `wgpu` engine, when this backend is one — so `/gpu-timings` can
    /// drain `VulkanBackend::take_timings`. `None` for CPU/CUDA/OpenCL/ROCm,
    /// which have no GPU timestamp queries to report.
    pub wgpu_backend: Option<Arc<dyn Backend>>,
    /// The root directory this server operates in (`-w`/`--workspace`, or
    /// the current working directory). Reported by `/props` so a client can
    /// see which tree it is talking to.
    pub workspace: PathBuf,
    pub started_at: Instant,
    /// Build, host, process and in-flight-request metrics for `/metrics`.
    pub process_metrics: Arc<crate::engine::metrics::ProcessMetrics>,
    pub shutdown_tx: mpsc::Sender<()>,
    /// Where the Anthropic-compatible Files (`files/`), Message Batches
    /// (`batches/`), Skills (`skills/`) and code execution (`containers/`)
    /// APIs keep what they store — `[orangu-server].api_data`.
    pub api_data: PathBuf,
    /// The virtual models served on this one, each under its own name.
    pub virtual_models: Vec<Arc<attach::Virtual>>,
    /// The SearXNG instance the `web_search` server tool searches, by URL,
    /// or `off` — `[orangu-server].web_search`.
    pub web_search: String,
    /// How the `code_execution` server tool runs code: `bwrap`, or `off` —
    /// `[orangu-server].code_execution`.
    pub code_execution: String,
}

/// Paths that stay reachable without a key.
///
/// Only the probes. `/health` says the process is up and nothing else — it
/// names no model, reports no load, and returns the same bytes to everyone —
/// so requiring a secret for it buys nothing and costs the thing every
/// deployment needs: a probe that works before credentials are distributed,
/// from a load balancer that has none.
///
/// `/ready` is here for the same reason and is a deliberate widening of it,
/// because it does disclose something `/health` does not: how loaded this
/// server is. That is the one fact the probe exists to report, it is bounded
/// (queue depth and slot counts, no model name and no request content), and
/// anyone able to send a request learns the same thing from the `503` they
/// would get instead. A readiness probe that needed a credential would fail
/// closed at exactly the moment a balancer most needs an answer.
///
/// Everything else is closed, `/v1/models` included. It is tempting to leave
/// that open because the coordinator probes it, and the coordinator was fixed
/// instead: an HTTP `401` proves a process is answering just as well as a
/// `200`, and a probe that needed a secret to establish liveness would have
/// been the wrong shape.
const OPEN_PATHS: &[&str] = &["/health", "/ready"];

/// What stays up on a node that is working for a parent (`crate::workers`):
/// liveness, readiness (which says why it is not ready), the metrics, and
/// the node's own view of its tree.
const OPEN_WHILE_WORKING: &[&str] = &["/health", "/ready", "/metrics", "/v1/workers"];

/// The requests a node on a workers channel may serve elsewhere: the ones
/// that run the model. A routed `/v1/responses` is kept on the node the
/// client asked, and a node finds a stored response on any node of the
/// channel (`responses::peers`); it goes only to a node that keeps them.
const ROUTED: &[&str] = &[
    "/completion",
    "/infill",
    "/embedding",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/messages",
    "/v1/responses",
    "/v1/embeddings",
];

/// On a routed `/v1/responses`: the id of the node the client asked, where
/// the response is kept. Set by that node, and read only on a request that
/// carries [`FORWARDED_HEADER`].
const HOME_HEADER: &str = "x-orangu-home";

/// Whether a request is served while this node works for a parent: the
/// ones that run no model and need none of its layers. Stored responses
/// are read and deleted here whichever node a client asked.
fn open_while_working(method: &axum::http::Method, path: &str) -> bool {
    OPEN_WHILE_WORKING.contains(&path)
        || path.starts_with("/v1/workers/responses/")
        || (path.starts_with("/v1/responses/")
            && (method == axum::http::Method::GET || method == axum::http::Method::DELETE))
}

/// Marks a request one node routed to another, which serves it whatever
/// its own load: a request is routed once at most.
const FORWARDED_HEADER: &str = "x-orangu-forwarded";

/// On a routed request's answer: the API of the node that served it.
const ROUTED_TO_HEADER: &str = "x-orangu-routed-to";

/// Sends a request that runs the model to the node of its workers channel
/// that should serve it: one serving the model its `model` field names,
/// when that is not this node's and another node of the channel serves it
/// (`crate::workers::node::route_by_model`); otherwise the least busy one
/// that holds this node's model, or the parent a working node's layers
/// belong to (`crate::workers::node::route`). The model it names counts
/// as the channel's unserved demand when no free node serves it
/// (`crate::workers::node::note_request`).
/// A request naming a virtual model stays: its data sources are this node's
/// alone. Otherwise turns the API away while this node's layers belong to a
/// parent's requests, so the parent's work has the whole machine — 503
/// rather than a refusal: the node is unavailable for a while, not the
/// wrong one.
async fn route_or_pause(
    State(state): State<Arc<AppState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let mut request = request;
    if request.method() == axum::http::Method::POST && ROUTED.contains(&request.uri().path()) {
        let forwarded = request.headers().contains_key(FORWARDED_HEADER);
        let mut base = None;
        let mut here = false;
        if !forwarded
            && (crate::workers::node::routes_by_model() || crate::workers::node::counts_demand())
        {
            let limit = routed_body_limit(&state, request.uri().path());
            let (named, read) = model_named(request, limit).await;
            request = match read {
                Ok(request) => request,
                Err(response) => return *response,
            };
            // A virtual model is this node's own: the data it reads is
            // configured here, and no other node has it.
            here = attach::named(&state, named.as_deref()).is_some();
            if !here {
                if let Some(asked) = &named {
                    crate::workers::node::note_request(asked);
                }
                base = named.and_then(|asked| crate::workers::node::route_by_model(&asked, false));
            }
        }
        if base.is_none() && !here {
            base = crate::workers::node::route_async(forwarded).await;
        }
        // An older node cannot keep or give up a stored response.
        if request.uri().path() == "/v1/responses"
            && base
                .as_deref()
                .is_some_and(|b| !crate::workers::node::keeps_responses(b))
        {
            base = None;
        }
        // A follow-up to a response this node holds is served here: the node
        // it would go to has to ask this one for the record, and a node it
        // cannot reach is a 404 the client never had.
        if request.uri().path() == "/v1/responses" && base.is_some() {
            let limit = routed_body_limit(&state, request.uri().path());
            let (previous, read) = previous_response_named(request, limit).await;
            request = match read {
                Ok(request) => request,
                Err(response) => return *response,
            };
            if previous.is_some_and(|id| responses::peers::held_here(&state.api_data, &id)) {
                base = None;
            }
        }
        if let Some(base) = base {
            request = match forward(&base, request).await {
                Ok(response) => return response,
                Err(request) => {
                    crate::workers::node::forward_failed(&base);
                    *request
                }
            };
        }
    }
    if crate::workers::node::api_paused()
        && !open_while_working(request.method(), request.uri().path())
    {
        let message = if crate::workers::node::parent_suspect() {
            "this orangu-server is working for a parent node that does not answer; its own API \
             comes back once the parent is taken for gone"
        } else {
            "this orangu-server is working for a parent node; its own API is off until the \
             parent lets go"
        };
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            axum::Json(serde_json::json!({
                "error": {
                    "message": message,
                    "type": "unavailable",
                }
            })),
        )
            .into_response();
    }
    next.run(request).await
}

/// The most a routed request's body may hold on `path`: what its handler
/// accepts (see [`build_router`]), so reading the body to find the model
/// it names refuses nothing the handler would take.
fn routed_body_limit(state: &AppState, path: &str) -> usize {
    if path == "/v1/messages" || path == "/v1/responses" {
        anthropic::REQUEST_BODY_LIMIT
    } else {
        api_body_limit(state)
    }
}

/// The model a request's JSON body names in its `model` field, and the
/// request with its body read once and put back intact. A body that says
/// it is larger than `limit` is not read — the handler refuses it as it
/// would any other — and one that turns out larger is answered with 413
/// here, as the handler would.
async fn model_named(
    request: axum::extract::Request,
    limit: usize,
) -> (
    Option<String>,
    Result<axum::extract::Request, Box<axum::response::Response>>,
) {
    #[derive(serde::Deserialize)]
    struct Named {
        model: Option<serde_json::Value>,
    }
    body_read(request, limit, |bytes| {
        serde_json::from_slice::<Named>(bytes)
            .ok()
            .and_then(|n| n.model)
            .and_then(|m| m.as_str().map(str::to_string))
    })
    .await
}

/// The `previous_response_id` a `/v1/responses` body names, and the request
/// put back intact, as [`model_named`] does for the model.
async fn previous_response_named(
    request: axum::extract::Request,
    limit: usize,
) -> (
    Option<String>,
    Result<axum::extract::Request, Box<axum::response::Response>>,
) {
    #[derive(serde::Deserialize)]
    struct Previous {
        previous_response_id: Option<String>,
    }
    body_read(request, limit, |bytes| {
        serde_json::from_slice::<Previous>(bytes)
            .ok()
            .and_then(|p| p.previous_response_id)
    })
    .await
}

/// Reads a request's body once for what `pick` finds in it, and puts it
/// back, for [`model_named`] and [`previous_response_named`].
async fn body_read(
    request: axum::extract::Request,
    limit: usize,
    pick: fn(&[u8]) -> Option<String>,
) -> (
    Option<String>,
    Result<axum::extract::Request, Box<axum::response::Response>>,
) {
    let declared = request
        .headers()
        .get(axum::http::header::CONTENT_LENGTH)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<usize>().ok());
    if declared.is_some_and(|len| len > limit) {
        return (None, Ok(request));
    }
    let (parts, body) = request.into_parts();
    let bytes = match axum::body::to_bytes(body, limit).await {
        Ok(bytes) => bytes,
        Err(_) => {
            return (
                None,
                Err(Box::new(
                    (
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "Failed to buffer the body: length limit exceeded",
                    )
                        .into_response(),
                )),
            );
        }
    };
    let picked = pick(&bytes);
    (
        picked,
        Ok(axum::extract::Request::from_parts(
            parts,
            axum::body::Body::from(bytes),
        )),
    )
}

/// Sends `request` to the API at `base` and streams its answer back. A node
/// that cannot be reached hands the request back, to be served here.
async fn forward(
    base: &str,
    request: axum::extract::Request,
) -> Result<axum::response::Response, Box<axum::extract::Request>> {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    let client = CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(2))
            .build()
            .unwrap_or_default()
    });
    let (parts, body) = request.into_parts();
    let Ok(bytes) = axum::body::to_bytes(body, usize::MAX).await else {
        return Err(Box::new(axum::extract::Request::from_parts(
            parts,
            axum::body::Body::empty(),
        )));
    };
    let path = parts
        .uri
        .path_and_query()
        .map_or(parts.uri.path(), |p| p.as_str());
    let mut headers = parts.headers.clone();
    for hop in [
        axum::http::header::HOST,
        axum::http::header::CONTENT_LENGTH,
        axum::http::header::CONNECTION,
        axum::http::header::TRANSFER_ENCODING,
    ] {
        headers.remove(hop);
    }
    headers.insert(FORWARDED_HEADER, axum::http::HeaderValue::from_static("1"));
    headers.remove(HOME_HEADER);
    if parts.uri.path() == "/v1/responses"
        && let Some(home) = crate::workers::node::own_id()
        && let Ok(home) = axum::http::HeaderValue::from_str(&home)
    {
        headers.insert(HOME_HEADER, home);
    }
    let sent = client
        .post(format!("{base}{path}"))
        .headers(headers)
        .body(bytes.clone())
        .send()
        .await;
    let answer = match sent {
        Ok(answer) => answer,
        Err(error) => {
            log::warn!("orangu-server: workers: could not route a request to {base}: {error}");
            return Err(Box::new(axum::extract::Request::from_parts(
                parts,
                axum::body::Body::from(bytes),
            )));
        }
    };
    log::debug!("orangu-server: workers: routed {path} to {base}");
    let mut response = axum::response::Response::builder()
        .status(answer.status().as_u16())
        .header(ROUTED_TO_HEADER, base);
    for (name, value) in answer.headers() {
        if name != axum::http::header::CONNECTION && name != axum::http::header::TRANSFER_ENCODING {
            response = response.header(name, value);
        }
    }
    Ok(response
        .body(axum::body::Body::from_stream(answer.bytes_stream()))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response()))
}

/// Establishes who is asking, and whether they may.
///
/// No key configured means no check, which is the behaviour before this
/// existed and the right default for the loopback address the server also
/// defaults to. The check matters exactly when `host` is widened, and the
/// pairing is deliberate: nothing about binding to a network should silently
/// also mean publishing an inference engine. `Authorization: Bearer <key>`
/// because that is what the orangu client already sends (`orangu::llm`'s
/// `bearer_auth`) and what every OpenAI-shaped client sends; `x-api-key:
/// <key>` because that is what every Anthropic SDK sends.
async fn require_api_key(
    axum::extract::State(state): axum::extract::State<Arc<AppState>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> axum::response::Response {
    let Some(expected) = state.api_key.as_deref() else {
        return next.run(request).await;
    };
    if OPEN_PATHS.contains(&request.uri().path()) {
        return next.run(request).await;
    }
    let headers = request.headers();
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "));
    let x_api_key = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    let accepted = [bearer, x_api_key]
        .into_iter()
        .flatten()
        .any(|presented| constant_time_eq(presented.as_bytes(), expected.as_bytes()));
    if !accepted {
        let path = request.uri().path();
        if path.starts_with("/v1/messages")
            || path.starts_with("/v1/files")
            || path.starts_with("/v1/skills")
            || path.starts_with("/v1/agents")
            || path.starts_with("/v1/environments")
            || path.starts_with("/v1/sessions")
            || path.starts_with("/v1/memory_stores")
            || path.starts_with("/v1/vaults")
            || path.starts_with("/v1/deployment")
            || path.starts_with("/v1/webhook_endpoints")
        {
            return anthropic::error_response(
                StatusCode::UNAUTHORIZED,
                "this server requires an x-api-key or Authorization: Bearer <key> header",
            );
        }
        return unauthorized();
    }
    next.run(request).await
}

/// Compares two byte strings without leaking where they first differ.
///
/// A `==` on secrets returns as soon as it finds a mismatch, so the time it
/// takes reports how many leading bytes were right — enough, over many
/// attempts, to recover a key one byte at a time.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn unauthorized() -> axum::response::Response {
    (
        axum::http::StatusCode::UNAUTHORIZED,
        [(axum::http::header::WWW_AUTHENTICATE, "Bearer")],
        "unauthorized: this server requires an Authorization: Bearer <key> (or x-api-key) header\n",
    )
        .into_response()
}

/// What a refused request is told, on every endpoint.
///
/// One string so the three transports cannot describe the same condition
/// differently — a caller reading an SSE `error` and a caller reading a `503`
/// body are looking at the same server state.
pub const OVERLOADED_MESSAGE: &str =
    "server busy: the request queue is full ([orangu-server].queue_limit). Retry shortly.";

/// The HTTP answer to a full queue.
///
/// `503` with `Retry-After`, not `500`: this request could be served later,
/// and the distinction is the whole point of bounding the queue rather than
/// letting it grow. A client that sees `500` files a bug; one that sees `503`
/// backs off.
pub fn overloaded_response() -> axum::response::Response {
    use axum::response::IntoResponse;
    (
        axum::http::StatusCode::SERVICE_UNAVAILABLE,
        [(axum::http::header::RETRY_AFTER, "1")],
        OVERLOADED_MESSAGE,
    )
        .into_response()
}

/// The HTTP answer to a request this server cannot serve **as sent** — today,
/// one whose context is longer than the device has room for.
///
/// `400`, not `500`: nothing is broken, and the difference decides what the
/// caller does next. A client that sees `500` retries the same request or
/// files a bug; one that sees `400` shortens the prompt — which is the only
/// thing that can work, and which `/auto_review` does automatically by falling
/// back to a file's diff alone.
pub fn too_long_response(message: String) -> axum::response::Response {
    use axum::response::IntoResponse;
    (axum::http::StatusCode::BAD_REQUEST, message).into_response()
}

/// The HTTP answer to a prompt a node has no memory for right now. `503`, as
/// the request is sound and a shorter one, or the same one when the node has
/// more free, can work; no `Retry-After`, since waiting alone may not help.
pub fn no_room_response(message: String) -> axum::response::Response {
    use axum::response::IntoResponse;
    (axum::http::StatusCode::SERVICE_UNAVAILABLE, message).into_response()
}

/// Prompts at least this long are tokenised on a blocking thread.
const ENCODE_INLINE_BYTES: usize = 16 * 1024;

/// Tokenises `text`, off the async runtime when it is long.
///
/// A long prompt takes milliseconds to encode, and on a runtime worker that
/// is time no other connection — another agent's stream, a health check —
/// is served. A short one is cheaper encoded where it is than handed to
/// another thread.
/// [`encode_off_runtime`] for a rendered chat prompt: through
/// `Tokenizer::encode_prompt`, so a prompt that extends a recent one
/// encodes only its new part.
pub async fn encode_prompt_off_runtime(
    tokenizer: &Arc<crate::engine::tokenizer::Tokenizer>,
    text: String,
) -> Vec<u32> {
    if text.len() < ENCODE_INLINE_BYTES {
        return tokenizer.encode_prompt(&text);
    }
    let tokenizer = tokenizer.clone();
    match tokio::task::spawn_blocking(move || tokenizer.encode_prompt(&text)).await {
        Ok(tokens) => tokens,
        Err(err) => std::panic::resume_unwind(err.into_panic()),
    }
}

pub async fn encode_off_runtime(
    tokenizer: &Arc<crate::engine::tokenizer::Tokenizer>,
    text: String,
    add_bos: bool,
) -> Vec<u32> {
    if text.len() < ENCODE_INLINE_BYTES {
        return tokenizer.encode(&text, add_bos);
    }
    let tokenizer = tokenizer.clone();
    match tokio::task::spawn_blocking(move || tokenizer.encode(&text, add_bos)).await {
        Ok(tokens) => tokens,
        Err(err) => std::panic::resume_unwind(err.into_panic()),
    }
}

/// Refuses a request whose *prompt* is longer than this device can hold, before
/// any of it is processed — `None` when it fits, or when there is no device
/// ceiling to apply.
///
/// The prompt alone, not the prompt plus `max_tokens`. `max_tokens` is a cap
/// on the answer, not a reservation, and the engine already clamps it to the
/// model's own context length; the device ceiling clamps it the same way (see
/// `engine::generate`). Counting it here refused every request from a client
/// that asks for a generous cap without knowing the card — the web console
/// asks for 32768 on every turn, and on a device whose room is 16384 tokens
/// that made the console unusable on any prompt at all.
///
/// **A `400`, not a `500`.** Nothing is broken and retrying changes nothing:
/// the only thing that can work is a shorter prompt, and the status code is
/// what tells a client to try that rather than file a bug. `/auto_review` does
/// exactly that, dropping a file's whole-file context and reviewing its diff.
///
/// Asked here rather than only inside the engine because *here* is where an
/// answer is still free. Past this point the prompt is on its way to a device
/// that answers an oversized request by stalling until its driver resets it,
/// taking every other request on the process with it.
pub fn reject_oversized_context(state: &AppState, prompt_tokens: usize) -> Option<Response> {
    // A context shift cuts such a prompt to fit rather than refusing it.
    if state.engine.context_shift.is_some() {
        return None;
    }
    let ceiling = crate::engine::generate::kv_device_token_ceiling()?;
    if crate::engine::generate::prompt_fits_device(prompt_tokens, ceiling) {
        return None;
    }
    // `CONTEXT_TOO_LONG_MARKER` is what a client matches on to tell this
    // apart from every other `400` — see its own doc comment.
    Some(too_long_response(format!(
        "prompt ({prompt_tokens} tokens) plus one generated token needs {} {}, more than \
         the {ceiling} this server has room for on its device — send a shorter prompt, or \
         serve this model on a device with more memory\n",
        prompt_tokens.saturating_add(1),
        orangu::llm::CONTEXT_TOO_LONG_MARKER
    )))
}

/// The most a request's body may hold on a route that sets no limit of its
/// own. An image server takes a picture to start from as base64 in the
/// JSON, which axum's default 2 MB body cap would refuse long before
/// `images::MAX_IMAGE_BYTES`; a model with a vision tower takes a
/// conversation's pictures the same way. Everything else keeps that
/// default.
fn api_body_limit(state: &AppState) -> usize {
    if state.engine.image.is_some() || state.engine.vision.is_some() {
        images::IMAGE_BODY_LIMIT
    } else {
        2 * 1024 * 1024
    }
}

pub fn build_router(state: Arc<AppState>) -> Router {
    let metrics = state.process_metrics.clone();
    let body_limit = axum::extract::DefaultBodyLimit::max(api_body_limit(&state));
    let router = Router::new()
        .route("/health", get(native::health))
        .route("/ready", get(native::ready))
        .route("/version", get(native::version))
        .route("/props", get(native::props).post(native::set_props))
        .route("/gpu-timings", get(native::gpu_timings))
        .route("/moe-stats", get(native::moe_stats))
        .route("/decode-stages", get(native::decode_stages))
        .route("/model-cache", get(native::model_cache))
        .route("/model-cache/drop", post(native::drop_model_cache))
        .route("/slots", get(native::slots))
        .route("/slots/pool", post(native::pool_action))
        .route("/slots/{id_slot}", post(native::slot_action))
        .route("/metrics", get(native::metrics))
        .route("/tokenize", post(native::tokenize))
        .route("/detokenize", post(native::detokenize))
        .route("/logits", post(native::logits))
        .route("/completion", post(native::completion))
        .route("/infill", post(infill::infill))
        .route("/embedding", post(native::embedding))
        .route("/apply-template", post(native::apply_template))
        .route("/v1/models", get(openai::list_models))
        .route("/v1/models/{*id}", get(openai::retrieve_model))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/completions", post(openai::completions))
        .route(
            "/v1/responses",
            post(responses::create).layer(axum::extract::DefaultBodyLimit::max(
                anthropic::REQUEST_BODY_LIMIT,
            )),
        )
        .route(
            "/v1/responses/{id}",
            get(responses::retrieve).delete(responses::delete),
        )
        .route(
            "/v1/responses/{id}/input_items",
            get(responses::input_items),
        )
        // Anthropic's own request limit, for conversations carrying
        // documents and pictures inline.
        .route(
            "/v1/messages",
            post(anthropic::messages).layer(axum::extract::DefaultBodyLimit::max(
                anthropic::REQUEST_BODY_LIMIT,
            )),
        )
        .route(
            "/v1/messages/count_tokens",
            post(anthropic::count_tokens).layer(axum::extract::DefaultBodyLimit::max(
                anthropic::REQUEST_BODY_LIMIT,
            )),
        )
        .route(
            "/v1/messages/batches",
            post(anthropic::batches::create)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::batches::REQUEST_BODY_LIMIT,
                ))
                .get(anthropic::batches::list),
        )
        .route(
            "/v1/messages/batches/{id}",
            get(anthropic::batches::retrieve).delete(anthropic::batches::delete),
        )
        .route(
            "/v1/messages/batches/{id}/cancel",
            post(anthropic::batches::cancel),
        )
        .route(
            "/v1/messages/batches/{id}/results",
            get(anthropic::batches::results),
        )
        .route(
            "/v1/files",
            post(anthropic::files::upload)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::files::UPLOAD_LIMIT,
                ))
                .get(anthropic::files::list),
        )
        .route(
            "/v1/files/{id}",
            get(anthropic::files::retrieve).delete(anthropic::files::delete),
        )
        .route("/v1/files/{id}/content", get(anthropic::files::content))
        .route(
            "/v1/skills",
            post(anthropic::skills::create)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::skills::UPLOAD_LIMIT,
                ))
                .get(anthropic::skills::list),
        )
        .route(
            "/v1/skills/{id}",
            get(anthropic::skills::retrieve).delete(anthropic::skills::delete),
        )
        .route(
            "/v1/skills/{id}/versions",
            post(anthropic::skills::create_version)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::skills::UPLOAD_LIMIT,
                ))
                .get(anthropic::skills::list_versions),
        )
        .route(
            "/v1/skills/{id}/versions/{version}",
            get(anthropic::skills::retrieve_version).delete(anthropic::skills::delete_version),
        )
        .route(
            "/v1/agents",
            post(anthropic::agents::create_agent).get(anthropic::agents::list_agents),
        )
        .route(
            "/v1/agents/{id}",
            get(anthropic::agents::retrieve_agent).post(anthropic::agents::update_agent),
        )
        .route(
            "/v1/agents/{id}/archive",
            post(anthropic::agents::archive_agent),
        )
        .route(
            "/v1/agents/{id}/versions",
            get(anthropic::agents::list_agent_versions),
        )
        .route(
            "/v1/environments",
            post(anthropic::agents::create_environment).get(anthropic::agents::list_environments),
        )
        .route(
            "/v1/environments/{id}",
            get(anthropic::agents::retrieve_environment)
                .post(anthropic::agents::update_environment)
                .delete(anthropic::agents::delete_environment),
        )
        .route(
            "/v1/environments/{id}/archive",
            post(anthropic::agents::archive_environment),
        )
        .route(
            "/v1/sessions",
            post(anthropic::sessions::create_session)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::REQUEST_BODY_LIMIT,
                ))
                .get(anthropic::sessions::list_sessions),
        )
        .route(
            "/v1/sessions/{id}",
            get(anthropic::sessions::retrieve_session)
                .post(anthropic::sessions::update_session)
                .delete(anthropic::sessions::delete_session),
        )
        .route(
            "/v1/sessions/{id}/archive",
            post(anthropic::sessions::archive_session),
        )
        .route(
            "/v1/sessions/{id}/events",
            post(anthropic::sessions::send_events)
                .layer(axum::extract::DefaultBodyLimit::max(
                    anthropic::REQUEST_BODY_LIMIT,
                ))
                .get(anthropic::sessions::list_events),
        )
        .route(
            "/v1/sessions/{id}/events/stream",
            get(anthropic::sessions::stream_events),
        )
        .route(
            "/v1/sessions/{id}/threads",
            get(anthropic::sessions::list_threads),
        )
        .route(
            "/v1/sessions/{id}/threads/{thread}",
            get(anthropic::sessions::retrieve_thread),
        )
        .route(
            "/v1/sessions/{id}/threads/{thread}/archive",
            post(anthropic::sessions::archive_thread),
        )
        .route(
            "/v1/sessions/{id}/threads/{thread}/events",
            get(anthropic::sessions::list_thread_events),
        )
        .route(
            "/v1/sessions/{id}/threads/{thread}/stream",
            get(anthropic::sessions::stream_thread_events),
        )
        .route(
            "/v1/vaults",
            post(anthropic::vaults::create_vault).get(anthropic::vaults::list_vaults),
        )
        .route(
            "/v1/vaults/{id}",
            get(anthropic::vaults::retrieve_vault)
                .post(anthropic::vaults::update_vault)
                .delete(anthropic::vaults::delete_vault),
        )
        .route(
            "/v1/vaults/{id}/archive",
            post(anthropic::vaults::archive_vault),
        )
        .route(
            "/v1/vaults/{id}/credentials",
            post(anthropic::vaults::create_credential).get(anthropic::vaults::list_credentials),
        )
        .route(
            "/v1/vaults/{id}/credentials/{credential}",
            get(anthropic::vaults::retrieve_credential)
                .post(anthropic::vaults::update_credential)
                .delete(anthropic::vaults::delete_credential),
        )
        .route(
            "/v1/vaults/{id}/credentials/{credential}/archive",
            post(anthropic::vaults::archive_credential),
        )
        .route(
            "/v1/vaults/{id}/credentials/{credential}/mcp_oauth_validate",
            post(anthropic::vaults::validate_credential),
        )
        .route(
            "/v1/memory_stores",
            post(anthropic::memory::create_store).get(anthropic::memory::list_stores),
        )
        .route(
            "/v1/memory_stores/{id}",
            get(anthropic::memory::retrieve_store)
                .post(anthropic::memory::update_store)
                .delete(anthropic::memory::delete_store),
        )
        .route(
            "/v1/memory_stores/{id}/archive",
            post(anthropic::memory::archive_store),
        )
        .route(
            "/v1/memory_stores/{id}/memories",
            get(anthropic::memory::list_memories).post(anthropic::memory::create_memory),
        )
        .route(
            "/v1/memory_stores/{id}/memories/{memory}",
            get(anthropic::memory::retrieve_memory)
                .post(anthropic::memory::update_memory)
                .patch(anthropic::memory::update_memory)
                .delete(anthropic::memory::delete_memory),
        )
        .route(
            "/v1/memory_stores/{id}/memory_versions",
            get(anthropic::memory::list_versions),
        )
        .route(
            "/v1/memory_stores/{id}/memory_versions/{version}",
            get(anthropic::memory::retrieve_version),
        )
        .route(
            "/v1/memory_stores/{id}/memory_versions/{version}/redact",
            post(anthropic::memory::redact_version),
        )
        .route(
            "/v1/deployments",
            post(anthropic::deployments::create_deployment)
                .get(anthropic::deployments::list_deployments),
        )
        .route(
            "/v1/deployments/{id}",
            get(anthropic::deployments::retrieve_deployment)
                .post(anthropic::deployments::update_deployment)
                .delete(anthropic::deployments::delete_deployment),
        )
        .route(
            "/v1/deployments/{id}/pause",
            post(anthropic::deployments::pause_deployment),
        )
        .route(
            "/v1/deployments/{id}/unpause",
            post(anthropic::deployments::unpause_deployment),
        )
        .route(
            "/v1/deployments/{id}/archive",
            post(anthropic::deployments::archive_deployment),
        )
        .route(
            "/v1/deployments/{id}/run",
            post(anthropic::deployments::run_deployment),
        )
        .route(
            "/v1/deployment_runs",
            get(anthropic::deployments::list_runs),
        )
        .route(
            "/v1/deployment_runs/{id}",
            get(anthropic::deployments::retrieve_run),
        )
        .route(
            "/v1/webhook_endpoints",
            post(anthropic::webhooks::create_endpoint).get(anthropic::webhooks::list_endpoints),
        )
        .route(
            "/v1/webhook_endpoints/{id}",
            get(anthropic::webhooks::retrieve_endpoint)
                .post(anthropic::webhooks::update_endpoint)
                .delete(anthropic::webhooks::delete_endpoint),
        )
        .route(
            "/v1/webhook_endpoints/{id}/rotate_secret",
            post(anthropic::webhooks::rotate_secret),
        )
        .route("/v1/embeddings", post(openai::embeddings))
        .route("/v1/images/generations", post(images::generations))
        .route("/v1/videos", post(videos::create).get(videos::list))
        .route(
            "/v1/videos/{id}",
            get(videos::retrieve).delete(videos::delete),
        )
        .route("/v1/videos/{id}/content", get(videos::content))
        .route("/v1/audio/speech", post(audio::speech))
        .route("/v1/audio/voices", get(audio::voices))
        .route(
            "/v1/audio/transcriptions",
            post(transcriptions::transcriptions).layer(axum::extract::DefaultBodyLimit::max(
                transcriptions::BODY_LIMIT,
            )),
        )
        .route("/v1/shutdown", post(shutdown))
        .route("/v1/workers", get(native::workers))
        .route("/v1/workers/sync-bench", post(native::sync_bench))
        .route(peer::PATH, post(peer::generate))
        .route(
            "/v1/workers/responses/{id}",
            get(responses::peers::get)
                .put(responses::peers::put)
                .delete(responses::peers::remove)
                .layer(axum::extract::DefaultBodyLimit::max(
                    responses::peers::RECORD_LIMIT,
                )),
        )
        // The file-lifecycle API, mounted from the shared router
        // `orangu-coordinator` mounts too, so both front doors serve the
        // same eight endpoints over the same implementation.
        .merge(orangu::files_http::router::<AppState>())
        .route_layer(axum::middleware::from_fn_with_state(
            state.clone(),
            route_or_pause,
        ))
        .route_layer(axum::middleware::from_fn_with_state(
            state.clone(),
            require_api_key,
        ))
        .layer(body_limit)
        .with_state(state);
    count_requests(router, metrics)
}

/// Adds request counting to a listener's router, for `orangu_server_http_requests`.
/// The API and the web console get it; the dedicated metrics listener does not,
/// so scraping it never shows up in the figures.
pub fn count_requests(
    router: Router,
    metrics: Arc<crate::engine::metrics::ProcessMetrics>,
) -> Router {
    router.layer(axum::middleware::from_fn_with_state(
        metrics,
        count_in_flight,
    ))
}

/// Holds a request in flight until its response *body* has been sent or
/// dropped, not just until the headers are ready: a streamed completion is
/// in flight for as long as it is generating. Also tallies the status, for
/// requests the key check turns away as much as for the rest.
async fn count_in_flight(
    State(metrics): State<Arc<crate::engine::metrics::ProcessMetrics>>,
    request: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let guard = metrics.track_request();
    let response = next.run(request).await;
    metrics.record_response(response.status().as_u16());
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        axum::body::Body::new(TrackedBody {
            inner: body,
            _guard: guard,
        }),
    )
}

struct TrackedBody {
    inner: axum::body::Body,
    _guard: crate::engine::metrics::InFlightGuard,
}

impl http_body::Body for TrackedBody {
    type Data = <axum::body::Body as http_body::Body>::Data;
    type Error = <axum::body::Body as http_body::Body>::Error;

    fn poll_frame(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        std::pin::Pin::new(&mut self.inner).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

/// The dedicated metrics listener's router (see `main.rs`) — `/metrics` and
/// a static landing page at `/`, with no [`require_api_key`] layer. Keep it
/// that way: don't merge this into [`build_router`] or add other routes to it.
pub fn build_metrics_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/", get(native::metrics_index))
        .route("/metrics", get(native::metrics))
        .with_state(state)
}

/// Loopback-only, like `orangu-coordinator`'s own shutdown endpoint — a
/// server bound to a non-loopback `host` must not let an arbitrary network
/// peer kill it with an unauthenticated POST.
async fn shutdown(
    axum::extract::ConnectInfo(addr): axum::extract::ConnectInfo<SocketAddr>,
    State(state): State<Arc<AppState>>,
) -> impl IntoResponse {
    if !addr.ip().is_loopback() {
        return (
            StatusCode::FORBIDDEN,
            "shutdown is only available from localhost\n",
        );
    }
    let _ = state.shutdown_tx.send(()).await;
    (StatusCode::OK, "shutting down\n")
}

#[cfg(test)]
mod virtual_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn posted(body: &'static str, declared: Option<usize>) -> axum::extract::Request {
        let mut request = axum::extract::Request::post("/v1/chat/completions");
        if let Some(len) = declared {
            request = request.header(axum::http::header::CONTENT_LENGTH, len);
        }
        request.body(axum::body::Body::from(body)).unwrap()
    }

    /// The model a body names is read, and the body goes on intact; a body
    /// without one, or that is not JSON, names nothing.
    #[tokio::test]
    async fn a_routed_body_is_read_for_its_model_and_passed_on_intact() {
        let body = r#"{"messages":[],"model":"second-model:Q4_K_M","stream":true}"#;
        let (named, request) = model_named(posted(body, Some(body.len())), 1024).await;
        assert_eq!(named.as_deref(), Some("second-model:Q4_K_M"));
        let request = request.unwrap();
        assert_eq!(
            request.headers()[axum::http::header::CONTENT_LENGTH],
            body.len().to_string()
        );
        let read = axum::body::to_bytes(request.into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(read, body.as_bytes());
        for unnamed in [r#"{"messages":[]}"#, r#"{"model":7}"#, "not json"] {
            let (named, request) = model_named(posted(unnamed, None), 1024).await;
            assert_eq!(named, None, "{unnamed}");
            let read = axum::body::to_bytes(request.unwrap().into_body(), usize::MAX)
                .await
                .unwrap();
            assert_eq!(read, unnamed.as_bytes());
        }
    }

    /// A body over the limit is not read when it says so up front, and is
    /// refused as the handler would refuse it when it does not.
    #[tokio::test]
    async fn a_routed_body_over_the_limit_is_left_to_the_limit() {
        let body = r#"{"model":"second-model","prompt":"a long prompt"}"#;
        let (named, request) = model_named(posted(body, Some(body.len())), 8).await;
        assert_eq!(named, None);
        let read = axum::body::to_bytes(request.unwrap().into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(read, body.as_bytes());
        let streamed = axum::extract::Request::post("/v1/completions")
            .body(axum::body::Body::from_stream(
                tokio_util::io::ReaderStream::new(std::io::Cursor::new(body.as_bytes())),
            ))
            .unwrap();
        let (named, refused) = model_named(streamed, 8).await;
        assert_eq!(named, None);
        assert_eq!(refused.unwrap_err().status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// Requests through a counted router show up in the figures, whichever
    /// status they get, and none is left in flight once it has been answered.
    #[tokio::test]
    async fn counted_routers_tally_requests_by_status() {
        let metrics = Arc::new(crate::engine::metrics::ProcessMetrics::new());
        let router = count_requests(
            Router::new().route("/ok", get(|| async { "hi" })),
            metrics.clone(),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        for path in ["ok", "ok", "missing"] {
            let response = reqwest::get(format!("http://{addr}/{path}")).await.unwrap();
            response.bytes().await.unwrap();
        }

        // The guard drops as the server finishes with the body, which can be a
        // moment after the client has finished reading it.
        for _ in 0..50 {
            if metrics.in_flight() == 0 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        let body = metrics.render(std::time::Duration::ZERO);
        for expected in [
            "orangu_server_http_requests{stat=\"in_flight\"} 0
",
            "orangu_server_http_requests{stat=\"total\"} 3
",
            "orangu_server_http_requests{stat=\"client_errors\"} 1
",
            "orangu_server_http_requests{stat=\"server_errors\"} 0
",
        ] {
            assert!(
                body.contains(expected),
                "{expected}
{body}"
            );
        }
    }

    /// A node working for a parent still reads and deletes stored responses,
    /// and answers its peers about them, but runs no request of its own.
    #[test]
    fn stored_responses_stay_open_while_working_and_the_model_does_not() {
        use axum::http::Method;
        for (method, path) in [
            (Method::GET, "/health"),
            (Method::GET, "/v1/responses/resp_a"),
            (Method::GET, "/v1/responses/resp_a/input_items"),
            (Method::DELETE, "/v1/responses/resp_a"),
            (Method::GET, "/v1/workers/responses/resp_a"),
            (Method::PUT, "/v1/workers/responses/resp_a"),
            (Method::DELETE, "/v1/workers/responses/resp_a"),
        ] {
            assert!(open_while_working(&method, path), "{method} {path}");
        }
        for (method, path) in [
            (Method::POST, "/v1/responses"),
            (Method::POST, "/v1/messages"),
            (Method::GET, "/v1/models"),
        ] {
            assert!(!open_while_working(&method, path), "{method} {path}");
        }
    }

    /// A `/v1/responses` body's `previous_response_id` is read, and the body
    /// goes on intact.
    #[tokio::test]
    async fn a_responses_body_is_read_for_its_previous_response() {
        let body = r#"{"input":"hi","previous_response_id":"resp_abc","model":"m"}"#;
        let request = axum::extract::Request::post("/v1/responses")
            .body(axum::body::Body::from(body))
            .unwrap();
        let (previous, request) = previous_response_named(request, 1024).await;
        assert_eq!(previous.as_deref(), Some("resp_abc"));
        let read = axum::body::to_bytes(request.unwrap().into_body(), usize::MAX)
            .await
            .unwrap();
        assert_eq!(read, body.as_bytes());
        for none in [r#"{"input":"hi"}"#, r#"{"previous_response_id":7}"#, "no"] {
            let request = axum::extract::Request::post("/v1/responses")
                .body(axum::body::Body::from(none))
                .unwrap();
            assert_eq!(previous_response_named(request, 1024).await.0, None);
        }
    }

    /// The probes stay reachable without a key, and nothing else does.
    ///
    /// `/v1/models` is deliberately *not* on the list even though the
    /// coordinator probes it: the coordinator was changed to treat any HTTP
    /// answer as proof of life, because a probe that needs a secret to
    /// establish liveness is the wrong shape.
    ///
    /// The list has grown once, by `/ready`, and the reasoning grew with it —
    /// see [`OPEN_PATHS`]. Anything added here after that has to justify not
    /// only that a probe needs it but what it discloses, which is why this
    /// asserts the exact list rather than a subset.
    #[test]
    fn only_the_probes_are_reachable_without_a_key() {
        assert_eq!(OPEN_PATHS, &["/health", "/ready"]);
        for closed in [
            "/v1/models",
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/embeddings",
            "/v1/shutdown",
            "/metrics",
            "/slots",
            "/props",
            "/completion",
            "/infill",
        ] {
            assert!(!OPEN_PATHS.contains(&closed), "{closed} must require a key");
        }
    }
}
