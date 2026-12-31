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

//! llama.cpp-native endpoints: `/health`, `/props`, `/slots`, `/metrics`,
//! `/completion`, `/tokenize`, `/detokenize`, `/embedding`,
//! `/apply-template`. Response shapes approximate llama.cpp's own —
//! close enough for `orangu`'s `/information` probe and `curl` inspection,
//! not a byte-for-byte schema match.

use axum::{
    Json,
    body::Bytes,
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

use super::AppState;
use crate::engine::chat_template::ChatMessage;
use crate::engine::generate::{FinishReason, GenerateRequest, StreamEvent};

/// `GET /health` — this process is alive.
///
/// `pid` is the process answering, and it is here because a port says nothing
/// about *who* is behind it. A supervisor that starts a server and then probes
/// its address cannot otherwise tell "the child I just started is up" from
/// "something else was already listening there": both answer `200`, and the
/// second is how an `orangu-coordinator` came to record a swap that never
/// happened and proxy every request to a stranger serving another model. The
/// pid is what makes the two distinguishable, and it survives the one identity
/// change this process can make — `reexec` is an `execve`, which keeps it.
pub async fn health() -> impl IntoResponse {
    Json(serde_json::json!({"status": "ok", "pid": std::process::id()}))
}

/// Whether this server should be sent traffic *right now*.
///
/// Distinct from `/health`, and the distinction is the point. `/health` asks
/// "is this process alive" — the answer a supervisor uses to decide whether to
/// restart it, and one that must stay `200` while the server is merely busy,
/// because restarting a loaded server under load is the worst possible
/// response to load. `/ready` asks "would a request sent now be served" — the
/// answer a load balancer uses to decide where to route, where "busy" is
/// exactly the case worth reporting.
///
/// Two things make it `503`:
///
/// - **The admission queue is full.** A new unpinned request would be refused
///   with `503` anyway (see `[orangu-server].queue_limit`), so saying so
///   up front lets a balancer send it somewhere that can take it instead of
///   spending a round trip to find out. Only meaningful with a `queue_limit`
///   set; an unbounded queue never refuses and so is never unready for this
///   reason.
/// - **The GPU device was lost.** This process is on its way out
///   (`crate::device_lost`) and every request from here on is answered with
///   one sentence about a driver reset. It has not stopped being *alive* —
///   `/health` keeps saying so, and a supervisor restarting it is precisely
///   the intended recovery — but nothing should be routed to it meanwhile.
///
/// The body names which, because a probe that only flips a status code leaves
/// an operator with the alert and none of the reason.
pub async fn ready(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let queued = state.engine.slots.queued();
    let limit = state.engine.slots.queue_limit();
    let (status, reason) = match readiness(crate::device_lost::is_lost(), queued, limit) {
        (StatusCode::OK, _) => match crate::workers::node::readiness() {
            Some(reason) => (StatusCode::SERVICE_UNAVAILABLE, reason),
            None => (StatusCode::OK, "ok"),
        },
        unready => unready,
    };
    (
        status,
        Json(serde_json::json!({
            "status": reason,
            "queue_depth": queued,
            "queue_limit": limit,
            "slots_busy": state.engine.slots.busy_count(),
            "slots_total": state.engine.slots.total(),
        })),
    )
}

/// `GET /v1/workers`: this node's place in its tree of workers — its role,
/// the layers it runs, the plan, and each configured worker.
pub async fn workers() -> impl IntoResponse {
    Json(crate::workers::node::status_json())
}

/// `POST /v1/workers/sync-bench`'s body: the peer, by its `[workers]` name
/// or address, and the simulated tokens' shape — 50 tokens of this model's
/// layers and width when not given.
#[derive(Deserialize)]
pub struct SyncBenchRequest {
    peer: String,
    tokens: Option<usize>,
    layers: Option<usize>,
    hidden: Option<usize>,
}

/// `POST /v1/workers/sync-bench`: times the per-token sums two nodes would
/// exchange splitting every layer, against a free node of the channel
/// (`crate::workers::syncbench`), and sets them beside this node's predicted
/// decode alone. `409` while this node leads or works for a tree, or when
/// the peer is not free; `404` for a peer the channel does not have.
pub async fn sync_bench(Json(ask): Json<SyncBenchRequest>) -> impl IntoResponse {
    let ran = tokio::task::spawn_blocking(move || {
        crate::workers::node::sync_bench(ask.peer, ask.tokens, ask.layers, ask.hidden)
    })
    .await;
    match ran {
        Ok(Ok(result)) => (StatusCode::OK, Json(result)),
        Ok(Err((status, why))) => (
            StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            Json(serde_json::json!({ "error": why })),
        ),
        Err(error) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(serde_json::json!({ "error": error.to_string() })),
        ),
    }
}

/// The readiness decision, apart from the state it reads.
///
/// Separated so the rule can be tested at all: the alternative is standing up
/// an `AppState` — a loaded model and a backend — to assert five lines of
/// comparison, which is why rules like this usually go untested.
fn readiness(device_lost: bool, queued: usize, limit: usize) -> (StatusCode, &'static str) {
    if device_lost {
        // Checked first: a lost device makes every answer wrong, including a
        // cheerful one about an empty queue.
        (StatusCode::SERVICE_UNAVAILABLE, "device lost")
    } else if limit > 0 && queued >= limit {
        (StatusCode::SERVICE_UNAVAILABLE, "queue full")
    } else {
        (StatusCode::OK, "ok")
    }
}

/// `GET /version`: which build this process is — version, commit, compiler,
/// profile, target. See `orangu::build_info::json`. Nothing in it depends on
/// the model, so it answers the same before, during and after a load.
pub async fn version() -> impl IntoResponse {
    Json(orangu::build_info::json())
}

pub async fn props(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(props_json(&state))
}

/// `POST /props`: `{"image": {...}}` changes the picture defaults a request
/// gets when it does not say — see `images::ImageSettings` — and answers
/// with the same document `GET` does, so a client sees what it set and
/// what it now costs. Refused whole on a value the config loader would
/// refuse, and with 501 on a language model, which has no such defaults.
#[derive(Deserialize, Default)]
pub struct PropsUpdate {
    #[serde(default)]
    image: Option<super::images::ImageSettings>,
    #[serde(default)]
    video: Option<super::videos::VideoSettings>,
    #[serde(default)]
    audio: Option<super::audio::AudioSettings>,
    /// `{"enabled": false}` serves a `[workers]` tree's model alone, `true`
    /// through the tree again.
    #[serde(default)]
    workers: Option<WorkersUpdate>,
}

#[derive(Deserialize)]
pub struct WorkersUpdate {
    enabled: bool,
}

pub async fn set_props(
    State(state): State<Arc<AppState>>,
    Json(update): Json<PropsUpdate>,
) -> impl IntoResponse {
    if let Some(workers) = &update.workers
        && let Err(why) = switch_workers(&state, workers.enabled).await
    {
        return (StatusCode::CONFLICT, why).into_response();
    }
    if let Some(settings) = &update.image {
        let Some(pipeline) = state.engine.image.as_deref() else {
            return (StatusCode::NOT_IMPLEMENTED, "not an image model").into_response();
        };
        if let Err(err) = super::images::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        log::info!(
            "orangu-server: [image] defaults set to {}x{}, {} steps, cfg {}{}",
            d.width,
            d.height,
            d.steps,
            d.cfg_scale,
            pipeline
                .estimated_default_seconds()
                .map(|s| format!(
                    " — about {} a picture",
                    orangu::format::format_duration_rough(s)
                ))
                .unwrap_or_default()
        );
    }
    if let Some(settings) = &update.video {
        let Some(pipeline) = state.engine.video.as_deref() else {
            return (StatusCode::NOT_IMPLEMENTED, "not a video model").into_response();
        };
        if let Err(err) = super::videos::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        let estimate = pipeline
            .estimate(&crate::engine::video::VideoRequest::from_defaults("", &d))
            .map(|s| {
                format!(
                    " — about {} a clip",
                    orangu::format::format_duration_rough(s)
                )
            })
            .unwrap_or_default();
        log::info!(
            "orangu-server: [video] defaults set to {}x{}, {} frames at {} fps{estimate}",
            d.width,
            d.height,
            d.frames,
            d.fps,
        );
    }
    if let Some(settings) = &update.audio {
        let Some(pipeline) = state.engine.audio.as_deref() else {
            return (StatusCode::NOT_IMPLEMENTED, "not a speech model").into_response();
        };
        if let Err(err) = super::audio::apply_settings(pipeline, settings) {
            return (StatusCode::BAD_REQUEST, err).into_response();
        }
        let d = pipeline.defaults();
        log::info!(
            "orangu-server: [audio] defaults set to voice {}, language {}, {}",
            d.voice.as_deref().unwrap_or("(first)"),
            d.language,
            d.format.label()
        );
    }
    Json(props_json(&state)).into_response()
}

/// `POST /props`' `workers`: switches a top-level `[workers]` node between
/// its tree and its model alone. Only with no request running or queued —
/// one mid-way keeps what it started on, and the slots' kept conversations
/// are dropped, since neither way can reuse the other's. 409 when the node
/// cannot switch.
async fn switch_workers(state: &Arc<AppState>, enabled: bool) -> Result<(), String> {
    let Some(switch) = state.engine.switch.clone() else {
        return Err("this server does not serve through a [workers] tree".to_string());
    };
    if switch.is_off() != enabled {
        return Ok(());
    }
    if state.engine.slots.busy_count() > 0 || state.engine.slots.queued() > 0 {
        return Err("requests are running; switch the workers between requests".to_string());
    }
    let result = tokio::task::spawn_blocking(move || {
        // Alone: requests go to the model before the workers are let go.
        // Back: the tree is planned before requests go to it.
        if !enabled {
            switch.set_off(true);
        }
        let result = crate::workers::node::set_alone(!enabled);
        switch.set_off(if result.is_ok() { !enabled } else { enabled });
        result
    })
    .await
    .map_err(|e| e.to_string())
    .and_then(|r| r);
    if let Some(store) = &state.engine.slot_store {
        store.clear();
    }
    result
}

/// The longest conversation a request can carry: the model's trained length,
/// capped by the device's room for tokens unless a context shift cuts
/// longer prompts to fit.
pub(crate) fn served_context(engine: &crate::Engine) -> usize {
    let n_ctx_train = match crate::engine::generate::context_tier() {
        Some((_, served)) => engine.model.config().n_ctx_train.min(served),
        None => engine.model.config().n_ctx_train,
    };
    match crate::engine::generate::kv_device_token_ceiling() {
        Some(ceiling) if engine.context_shift.is_none() => n_ctx_train.min(ceiling),
        _ => n_ctx_train,
    }
}

fn props_json(state: &AppState) -> serde_json::Value {
    let cfg = state.engine.model.config();
    serde_json::json!({
        "model": state.model_label,
        "backend": state.backend_label,
        // Which build answered. `version` dates the release; `commit` is the
        // only field that tells two builds of one version apart, which during
        // performance work is every pair of builds that matters — see
        // `orangu::build_info`. A benchmark archives both (`orangu-bench`'s
        // bundle) so a stored result says what produced it without anyone
        // having remembered to write it down.
        "version": orangu::build_info::VERSION,
        "commit": orangu::build_info::COMMIT,
        // Whether this build keeps frame pointers. A profiler asks before it
        // chooses how to unwind: `perf --call-graph fp` needs them, `dwarf`
        // does not — see `orangu::build_info::FRAME_POINTERS`. Reported here
        // so no one has to remember which directory holds which build.
        "frame_pointers": orangu::build_info::frame_pointers(),
        // `null` on a backend with no kernel selection to report — see
        // `AppState::gpu_tuning`.
        "gpu": state.gpu_tuning,
        // Whether the per-dispatch timer is on. Reported because it is the
        // one instrument here that changes what it measures by enough to
        // matter — see `VulkanBackend::op_timer_on`.
        "gpu_op_timer": state
            .wgpu_backend
            .as_ref()
            .and_then(|b| b.as_wgpu())
            .is_some_and(crate::engine::backend::vulkan::VulkanBackend::op_timer_on),
        // `null` on a machine with no NPU — see `npu_tool::npu_props`.
        "npu": crate::npu_tool::npu_props(),
        // `null` without a `[workers]` section; `enabled` is what `POST
        // /props` switches.
        "workers": crate::workers::node::props_json(),
        // What the server detected about this machine and chose because of
        // it — the `[adapt]` log lines, for a program: see `engine::adapt`.
        "adapt": crate::engine::adapt::decisions(),
        // Where the vocabulary projection runs, and whether that is
        // settled — see `backend::tail_state`. Separate from `adapt`
        // because the others are decided once at load and this one is
        // decided over the first few dozen served steps, so a reader has
        // to be able to see that it is still moving.
        "tail": crate::engine::backend::tail_state(),
        // The served file's architecture. On a `qwen_image` server the
        // engine's `ModelForward` is the text encoder, so `cfg` describes
        // that; `architecture` names what was asked for.
        "architecture": state.architecture,
        // `null` for a language model. For a `qwen_image` model: the
        // companion files it was loaded with, the transformer's shape, the
        // request defaults a chat turn gets and the measured rate — see
        // `images::props_json`; `POST /props` changes the defaults.
        "image": state.engine.image.as_deref().map(super::images::props_json),
        // `null` but for an `ltxv` model: its companions, defaults and rate
        // — see `videos::props_json`.
        "video": state.engine.video.as_deref().map(super::videos::props_json),
        // `null` but for a `qwen3tts` model: its codec, voices, languages
        // and defaults — see `audio::props_json`.
        "audio": state.engine.audio.as_deref().map(super::audio::props_json),
        // `null` but with a speech-to-text model, served or beside the served
        // one: its name and the languages it hears.
        "speech": state.engine.speech.as_deref().map(super::transcriptions::props_json),
        "tts": state.engine.audio.is_some(),
        // Which of `--all`/`--code`/`--review`/`--explorer`/`--embedding`
        // this process came up as — the same thing the startup banner's
        // `Mode` row reports, where a client can read it. A coordinator uses
        // it to decide whether a server it finds already listening can serve
        // the profile it was about to start one for.
        "role": state.engine.role.label(),
        "n_ctx": cfg.n_ctx_train,
        // The context one request gets here, under llama.cpp's name for it:
        // the model's own length, or less when the device has room for
        // fewer tokens. A client's context gauge reads it.
        "default_generation_settings": { "n_ctx": served_context(&state.engine) },
        // The context tier served in place of a configured context the device
        // could not hold beside the weights, and the context asked for.
        "context_tier": crate::engine::generate::context_tier().map(|(asked, served)| {
            serde_json::json!({ "asked": asked, "served": served })
        }),
        "n_vocab": state.engine.tokenizer.vocab_size(),
        "n_embd": cfg.n_embd,
        "total_slots": state.engine.slots.total(),
        "chat_template": state.engine.chat_template_source,
        "workspace": state.workspace.display().to_string(),
        "uptime_seconds": state.started_at.elapsed().as_secs(),
        // Identifies *which* server process answered. Paired with
        // `uptime_seconds` this is what lets a benchmark prove it is talking to
        // the build it just launched rather than one left over from a previous
        // run — see `orangu-bench`'s `report_environment`.
        "pid": std::process::id(),
    })
}

/// `GET /gpu-timings` — the accumulated GPU timestamp breakdown since the last
/// call, and **reset**.
///
/// Read-and-reset so a client can bracket a window: read once before the
/// workload to discard whatever the warmup left, run it, read again to get
/// exactly that window. See `VulkanBackend::take_timings`.
///
/// This is the answer to "where did the time go" on a platform with no
/// `perf` — which is every macOS machine, and so every machine the Metal
/// backend is interesting on. `steps: 0` means no timestamped decode step
/// happened in the window: either `ORANGU_GPU_TIMESTAMPS=1` is not set, or
/// this adapter has no timestamp query. Reported as zero steps rather than
/// zero milliseconds so "not measured" cannot be read as "took no time".
///
/// `unavailable` extends that rule one step further out. A **split** model has
/// no `wgpu` backend to ask at all — `Backend::as_wgpu` answers `None` on the
/// multi-device wrapper by design, because a timestamp query set belongs to one
/// device and a split resolves none of them — so this endpoint used to answer
/// `enabled: false` and nothing else. That is indistinguishable from "you
/// forgot to set `ORANGU_GPU_TIMESTAMPS`", and a client that reports nothing
/// when it gets nothing (as `orangu-bench` did) leaves a split run looking like
/// a run whose GPU stages cost zero. Naming the reason is what stops that: the
/// caller can say *why* there is no breakdown, and point at the profiler that
/// does still work.
pub async fn gpu_timings(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let timings = state
        .wgpu_backend
        .as_deref()
        .and_then(orangu_backend_as_wgpu)
        .map(|v| v.take_timings().to_json());
    // Read off the tuning report rather than carried as a second flag: that
    // object *is* the placement plan on a split (see `SplitReport::to_json`),
    // so there is one source for "was this run split" and it cannot drift.
    let split = state
        .gpu_tuning
        .as_ref()
        .and_then(|gpu| gpu.get("split"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let unavailable = match (timings.is_some(), split) {
        (true, _) => None,
        (false, true) => Some("split"),
        (false, false) => Some("no_wgpu_backend"),
    };
    Json(serde_json::json!({
        "enabled": timings.is_some(),
        "timings": timings,
        "unavailable": unavailable,
    }))
}

/// `GET /moe-stats` — the accumulated mixture-of-experts counters since the
/// last call, and **reset**.
///
/// Same drain-on-read contract as [`gpu_timings`], for the same reason: read
/// once before the workload to discard the warmup, run it, read again to get
/// exactly that window.
///
/// This is what makes work on models too large for RAM scoreable. Throughput
/// cannot separate a change that moves fewer bytes from one that moves the
/// same bytes faster, and on a model whose weights stream from disk it cannot
/// see either one over the I/O. `stats.union_ratio` is the redundancy in
/// today's per-token expert loop, and `process.major_faults_window` is the
/// only honest signal that the weights came from the disk rather than the
/// page cache — see `engine::moe_stats` and `BIG.md`.
///
/// `stats.layer_calls: 0` means no MoE layer ran in the window — a dense
/// model, or an empty window. Reported as zero *calls* rather than zero bytes
/// so "not measured" cannot be read as "moved nothing", exactly as
/// [`gpu_timings`] reports zero steps. `process` is `null` off Linux, where
/// there is no `/proc/self` to read it from.
pub async fn moe_stats() -> impl IntoResponse {
    let stats = crate::engine::moe_stats::take();
    let process = crate::engine::moe_stats::take_process_memory();
    let store = crate::engine::expert_store::global().take_stats();
    let route_ahead = crate::engine::route_ahead::take();
    Json(serde_json::json!({
        "stats": stats.to_json(),
        "process": process.map(|p| p.to_json()),
        // Where the expert weights were when they were asked for. `hit_rate`
        // is `null` unless `ORANGU_EXPERT_RESIDENCY=1` asked the kernel — see
        // `engine::expert_store`, which reports "not measured" rather than
        // "not resident" when it did not look.
        "store": store.to_json(),
        // How well the next layer's routing could be guessed one layer early.
        // `accuracy` is `null` unless `ORANGU_ROUTE_AHEAD=1` — see
        // `engine::route_ahead`, which measures this before anything is built
        // on it.
        "route_ahead": route_ahead.to_json(),
        // Layers released behind the sweep, or null when no dense residency
        // window is configured. Null and zero are different claims: one says
        // the policy is off, the other that it ran and freed nothing.
        "dense_residency": crate::engine::dense_residency::stats().map(|(layers, bytes)| {
            serde_json::json!({"released_layers": layers, "released_bytes": bytes})
        }),
    }))
}

/// `GET /decode-stages` — where a forward pass's *elapsed* time went, since
/// the last call, and **reset**.
///
/// Same drain-on-read contract as [`gpu_timings`] and [`moe_stats`], for the
/// same reason: read once before the workload to discard the warmup, run it,
/// read again to get exactly that window.
///
/// This answers the question a CPU profile cannot. A sampling profile counts
/// cycles, so a stage that runs alone on one core and a stage that runs the
/// same arithmetic across sixteen look alike in it — while the first costs
/// sixteen times the wall clock. `stages[].ms` is time on the thread that ran
/// the stage, so the breakdown is in the same units as the token latency it
/// explains.
///
/// `enabled: false` means `ORANGU_DECODE_STAGES=1` was not set, and
/// `passes: 0` that no forward pass finished in the window — reported as zero
/// *passes* rather than zero milliseconds, so "not measured" cannot be read as
/// "took no time", exactly as [`gpu_timings`] reports zero steps. See
/// `engine::decode_stages` for which stages are measured for every
/// architecture and which are per-architecture.
pub async fn decode_stages() -> impl IntoResponse {
    Json(crate::engine::decode_stages::take_json())
}

/// `GET /model-cache` — how much of the model's weights are in RAM right now.
///
/// Not drain-on-read: this is a state, not a window. A benchmark records it
/// beside its numbers so a later reader can tell a cold run from a warm one
/// instead of assuming — on a model larger than memory those are different
/// experiments and their rates are not comparable.
///
/// `resident_bytes` is `null` where the platform cannot measure it, never
/// zero: "nothing is cached" and "this machine cannot say" would otherwise be
/// the same answer, and only one of them means the run was cold.
pub async fn model_cache() -> impl IntoResponse {
    let shards = crate::engine::page_cache::residency();
    let (bytes, resident) = crate::engine::page_cache::residency_totals(&shards);
    Json(serde_json::json!({
        "model_bytes": bytes,
        "resident_bytes": resident,
        "shards": shards.iter().map(crate::engine::page_cache::ShardResidency::to_json).collect::<Vec<_>>(),
    }))
}

/// `POST /model-cache/drop` — evict the model's weights from the page cache,
/// so the next request reads them from the disk.
///
/// Loopback-only, like `/v1/shutdown`: it makes the server dramatically slower
/// on purpose, which is not something an arbitrary network peer should be able
/// to do to it.
///
/// The response reports residency **before and after** rather than a success
/// flag, because a partial drop is the realistic failure and it reads exactly
/// like a successful one from the outside — see `engine::page_cache` for why
/// dropping takes two different calls in a specific order.
pub async fn drop_model_cache(
    axum::extract::ConnectInfo(addr): axum::extract::ConnectInfo<std::net::SocketAddr>,
) -> impl IntoResponse {
    if !addr.ip().is_loopback() {
        return (
            StatusCode::FORBIDDEN,
            Json(serde_json::json!({
                "error": "dropping the model cache is only available from localhost",
            })),
        );
    }
    (
        StatusCode::OK,
        Json(crate::engine::page_cache::drop_model_page_cache().to_json()),
    )
}

/// `&dyn Backend` → the `wgpu` engine behind it, if it is one.
///
/// A free function rather than an inline closure only because
/// `Backend::as_wgpu` returns a borrow tied to the trait object, and naming
/// the lifetime relationship is clearer here than at the call site.
fn orangu_backend_as_wgpu(
    backend: &dyn crate::engine::backend::Backend,
) -> Option<&crate::engine::backend::VulkanBackend> {
    backend.as_wgpu()
}

pub async fn slots(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.engine.slots.snapshot())
}

/// `?action=save|restore` on the slot-action endpoint.
#[derive(Deserialize)]
pub struct SlotActionQuery {
    action: String,
}

/// `POST /slots/{id_slot}?action=save|restore` with a JSON body naming the
/// file: persists a slot's KV cache to, or restores it from,
/// `~/.orangu/server/<fingerprint>/slots/<filename>`. This is orangu-server's
/// equivalent of llama.cpp's `--slot-save-path` endpoints, and speaks the
/// same request shape the orangu client (`orangu::llm::SlotRegistry`) already
/// sends.
///
/// When durable slot persistence is disabled (`ORANGU_NO_SLOT_SAVE` set, or no
/// resolvable home directory), this reports "not supported" exactly as a
/// llama.cpp server started without `--slot-save-path` does — the orangu
/// client already degrades gracefully against that, falling back to a full
/// reprefill. A missing or model-incompatible saved file is *not* an error:
/// `restore` succeeds with `n_restored: 0` so a stale sidecar never trips the
/// client's "persistence unavailable" notice.
pub async fn slot_action(
    State(state): State<Arc<AppState>>,
    Path(id_slot): Path<usize>,
    Query(query): Query<SlotActionQuery>,
    body: Bytes,
) -> impl IntoResponse {
    let Some(store) = state.engine.slot_store.as_deref() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "This server does not support slots action (disabled by ORANGU_NO_SLOT_SAVE)\n"
                .to_string(),
        )
            .into_response();
    };

    if id_slot >= state.engine.slots.total() {
        return (
            StatusCode::BAD_REQUEST,
            format!(
                "id_slot {id_slot} {} {} slots)\n",
                orangu::llm::SLOT_OUT_OF_RANGE_MARKER,
                state.engine.slots.total()
            ),
        )
            .into_response();
    }

    let filename = match serde_json::from_slice::<SlotActionBody>(&body) {
        Ok(b) if !b.filename.is_empty() => b.filename,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "request body must be a JSON object with a non-empty \"filename\" field\n"
                    .to_string(),
            )
                .into_response();
        }
    };

    match query.action.as_str() {
        "save" => match store.save(id_slot, &filename) {
            Ok(n_saved) => Json(serde_json::json!({
                "id_slot": id_slot,
                "filename": filename,
                "n_saved": n_saved,
            }))
            .into_response(),
            Err(err) => (StatusCode::BAD_REQUEST, format!("{err}\n")).into_response(),
        },
        "restore" => match store.restore(id_slot, &filename) {
            Ok(n_restored) => Json(serde_json::json!({
                "id_slot": id_slot,
                "filename": filename,
                "n_restored": n_restored,
            }))
            .into_response(),
            Err(err) => (StatusCode::BAD_REQUEST, format!("{err}\n")).into_response(),
        },
        other => (
            StatusCode::BAD_REQUEST,
            format!("unknown slot action {other:?} (expected \"save\" or \"restore\")\n"),
        )
            .into_response(),
    }
}

/// The most row bytes `POST /slots/pool?action=save` writes:
/// `ORANGU_POOL_SAVE_MIB`, 1024 unless set.
fn pool_save_cap_bytes() -> u64 {
    crate::engine::backend::env_tuning_value(
        "ORANGU_POOL_SAVE_MIB",
        1024u64,
        "a whole number of MiB",
        |_| true,
    ) << 20
}

/// `POST /slots/pool?action=save|restore` with a JSON body naming the file:
/// the paged pool's published pages — every conversation it still holds, the
/// slots' and everyone else's — written to, or read back from,
/// `~/.orangu/server/<fingerprint>/slots/<filename>`. What a coordinator
/// saves before it swaps this model out and the next start restores, so the
/// conversations survive the swap whichever slot ran them.
pub async fn pool_action(
    State(state): State<Arc<AppState>>,
    Query(query): Query<SlotActionQuery>,
    body: Bytes,
) -> impl IntoResponse {
    let (Some(store), Some((pool, index))) = (
        state.engine.slot_store.clone(),
        state.engine.paged_kv.clone(),
    ) else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "This server keeps no paged pool to save\n".to_string(),
        )
            .into_response();
    };
    let filename = match serde_json::from_slice::<SlotActionBody>(&body) {
        Ok(b) if !b.filename.is_empty() => b.filename,
        _ => {
            return (
                StatusCode::BAD_REQUEST,
                "request body must be a JSON object with a non-empty \"filename\" field\n"
                    .to_string(),
            )
                .into_response();
        }
    };
    let action = query.action.clone();
    let name = filename.clone();
    let outcome = tokio::task::spawn_blocking(move || match action.as_str() {
        "save" => store
            .save_pool(&pool, &index, &name, pool_save_cap_bytes())
            .map(|n| ("n_saved", n)),
        "restore" => store
            .restore_pool(&pool, &index, &name)
            .map(|n| ("n_restored", n)),
        other => Err(anyhow::anyhow!(
            "unknown pool action {other:?} (expected \"save\" or \"restore\")"
        )),
    })
    .await;
    match outcome {
        Ok(Ok((key, pages))) => Json(serde_json::json!({
            "filename": filename,
            key: pages,
            "page_tokens": state.engine.paged_kv.as_ref().map(|(p, _)| p.page_tokens()),
        }))
        .into_response(),
        Ok(Err(err)) => (StatusCode::BAD_REQUEST, format!("{err}\n")).into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, format!("{err}\n")).into_response(),
    }
}

#[derive(Deserialize)]
struct SlotActionBody {
    #[serde(default)]
    filename: String,
}

/// The full Prometheus exposition body for this server: live slot-pool
/// gauges followed by [`ServerMetrics::render`](crate::engine::metrics::ServerMetrics::render).
///
/// Shared by [`metrics`], below, and the dedicated metrics listener in
/// `main.rs`, so both serve the same body.
pub fn render_metrics_text(state: &AppState) -> String {
    let snapshot = state.engine.slots.snapshot();
    let busy = snapshot.iter().filter(|s| s.busy).count();
    let idle = state.engine.slots.total().saturating_sub(busy);
    let mut body = format!(
        "# HELP orangu_server_slots_total Configured concurrent request slots.\n\
         # TYPE orangu_server_slots_total gauge\n\
         orangu_server_slots_total {}\n\
         # HELP orangu_server_slots_busy Slots currently generating.\n\
         # TYPE orangu_server_slots_busy gauge\n\
         orangu_server_slots_busy {busy}\n\
         # HELP orangu_server_slots_idle Slots free to take a request.\n\
         # TYPE orangu_server_slots_idle gauge\n\
         orangu_server_slots_idle {idle}\n\
         # HELP orangu_server_queue_depth Requests waiting for a slot.\n\
         # TYPE orangu_server_queue_depth gauge\n\
         orangu_server_queue_depth {}\n\
         # HELP orangu_server_queue_limit Waiting requests allowed before refusing; 0 is unbounded.\n\
         # TYPE orangu_server_queue_limit gauge\n\
         orangu_server_queue_limit {}\n",
        state.engine.slots.total(),
        state.engine.slots.queued(),
        state.engine.slots.queue_limit(),
    );
    body.push_str(&state.engine.metrics.render());
    body.push_str(&super::attach::render_metrics(&state.virtual_models));
    body.push_str(&state.process_metrics.render(state.started_at.elapsed()));
    body.push_str(&crate::workers::node::render_metrics());
    body
}

/// Serves [`render_metrics_text`] as `/metrics`, behind the API key like
/// every other route on this router.
pub async fn metrics(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut body = render_metrics_text(&state);

    body.push_str(&crate::workers::node::discovery_metrics());

    (
        StatusCode::OK,
        [("Content-Type", "text/plain; version=0.0.4")],
        body,
    )
}

const METRICS_INDEX_HTML: &str = include_str!("assets/metrics.html");

/// Static landing page for `GET /` on the dedicated metrics port.
pub async fn metrics_index() -> impl IntoResponse {
    axum::response::Html(render_metrics_index())
}

fn render_metrics_index() -> String {
    METRICS_INDEX_HTML.replace("{{version}}", env!("CARGO_PKG_VERSION"))
}

#[derive(Deserialize)]
pub struct TokenizeRequest {
    content: String,
    #[serde(default)]
    add_special: bool,
}

#[derive(Serialize)]
pub struct TokenizeResponse {
    tokens: Vec<u32>,
}

pub async fn tokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<TokenizeRequest>,
) -> impl IntoResponse {
    // A BOS only where this model asks for one: tokenizing with `add_special`
    // gives what a prompt would be.
    let tokenizer = &state.engine.tokenizer;
    let tokens = tokenizer.encode(&req.content, req.add_special && tokenizer.wants_bos());
    Json(TokenizeResponse { tokens })
}

#[derive(Deserialize)]
pub struct LogitsRequest {
    /// The text to run, tokenised with the model's special tokens. Ignored
    /// when `tokens` is given.
    #[serde(default)]
    content: Option<String>,
    /// The exact tokens to run — what a comparison sends the second server,
    /// so both see the same sequence whatever their tokenisers do.
    #[serde(default)]
    tokens: Option<Vec<u32>>,
    /// Positions a pass: 1 is a decode step each, more a verify pass.
    #[serde(default = "one")]
    rows: usize,
    /// Candidates kept per position.
    #[serde(default = "default_logits_top")]
    top: usize,
    /// Also answer the log-probability of each actual next token.
    #[serde(default)]
    score: bool,
}

fn one() -> usize {
    1
}

fn default_logits_top() -> usize {
    32
}

#[derive(Serialize)]
pub struct LogitsResponse {
    tokens: Vec<u32>,
    rows: usize,
    /// After each prefix of `tokens`, `[id, log-probability]` pairs, most
    /// likely first.
    positions: Vec<Vec<(u32, f32)>>,
    /// With `score`: the log-probability of `tokens[i + 1]` after each prefix.
    #[serde(skip_serializing_if = "Option::is_none")]
    scores: Option<Vec<f32>>,
    seconds: f64,
}

/// Teacher-forced next-token distributions — see `engine::teacher`.
pub async fn logits(
    State(state): State<Arc<AppState>>,
    Json(req): Json<LogitsRequest>,
) -> axum::response::Response {
    use crate::engine::teacher::{MAX_ROWS, MAX_TOP};
    let tokens = match (req.tokens, req.content) {
        (Some(tokens), _) => tokens,
        (None, Some(content)) => {
            let tokenizer = &state.engine.tokenizer;
            tokenizer.encode(&content, tokenizer.wants_bos())
        }
        (None, None) => {
            return (StatusCode::BAD_REQUEST, "give `content` or `tokens`").into_response();
        }
    };
    if tokens.is_empty() {
        return (StatusCode::BAD_REQUEST, "nothing to run").into_response();
    }
    let n_vocab = state.engine.model.config().n_vocab;
    if let Some(bad) = tokens.iter().find(|&&t| t as usize >= n_vocab) {
        return (
            StatusCode::BAD_REQUEST,
            format!("token {bad} is outside the vocabulary"),
        )
            .into_response();
    }
    if !(1..=MAX_ROWS).contains(&req.rows) || !(1..=MAX_TOP).contains(&req.top) {
        return (
            StatusCode::BAD_REQUEST,
            format!("`rows` is 1 to {MAX_ROWS} and `top` 1 to {MAX_TOP}"),
        )
            .into_response();
    }
    let started = std::time::Instant::now();
    match state
        .engine
        .teacher_forced(tokens.clone(), req.rows, req.top)
        .await
    {
        Ok((positions, scores)) => Json(LogitsResponse {
            tokens,
            rows: req.rows,
            positions,
            scores: req.score.then_some(scores),
            seconds: started.elapsed().as_secs_f64(),
        })
        .into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err).into_response(),
    }
}

#[derive(Deserialize)]
pub struct DetokenizeRequest {
    tokens: Vec<u32>,
}

#[derive(Serialize)]
pub struct DetokenizeResponse {
    content: String,
}

pub async fn detokenize(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DetokenizeRequest>,
) -> impl IntoResponse {
    let tokenizer = &state.engine.tokenizer;
    let content = tokenizer.clean_up_tokenization_spaces(&tokenizer.decode(&req.tokens));
    Json(DetokenizeResponse { content })
}

#[derive(Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    model: Option<serde_json::Value>,
    prompt: String,
    #[serde(default = "default_n_predict")]
    n_predict: usize,
    /// See `openai::ChatCompletionRequest::cache_prompt` — llama.cpp's field
    /// name and default (`true`) on its own native endpoint too.
    #[serde(default = "super::openai::default_cache_prompt")]
    cache_prompt: bool,
    /// How many of the first tokens a context shift keeps.
    #[serde(default)]
    n_keep: Option<usize>,
    /// GBNF the reply is held to.
    #[serde(default)]
    grammar: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_p: Option<f32>,
    #[serde(default)]
    repeat_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    logit_bias: Option<std::collections::HashMap<String, f32>>,
    /// See `openai::ChatCompletionRequest::stop`.
    #[serde(default)]
    stop: Option<super::openai::StopField>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    stream: bool,
    /// See `openai::ChatCompletionRequest::id_slot`.
    #[serde(default)]
    id_slot: Option<usize>,
}

pub(super) fn default_n_predict() -> usize {
    256
}

pub async fn completion(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<CompletionRequest>,
) -> axum::response::Response {
    if let Some(rejection) = super::audio::reject_text_endpoint(&state, "/completion") {
        return rejection;
    }
    if let Some(why) = super::attach::refusal(&state, req.model.as_ref(), "/completion") {
        return (StatusCode::BAD_REQUEST, why).into_response();
    }
    if !state.engine.role.allows_generation() {
        return (
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "this server is running in --{} mode; generation endpoints are disabled",
                state.engine.role.label()
            ),
        )
            .into_response();
    }
    if let Some(rejection) = super::openai::reject_unknown_slot(&state, req.id_slot) {
        return rejection;
    }
    // The file's own answer, not `true`: a model trained without a
    // BOS gets a prompt one token longer than the same text is
    // anywhere else, and only the continuation shows it.
    let tokens = super::encode_off_runtime(
        &state.engine.tokenizer,
        req.prompt.clone(),
        state.engine.tokenizer.wants_bos(),
    )
    .await;
    if let Some(rejection) = super::reject_oversized_context(&state, tokens.len()) {
        return rejection;
    }
    let role = super::openai::request_role(&state, &headers);
    let logit_bias = match super::openai::parse_logit_bias(
        req.logit_bias.as_ref(),
        state.engine.tokenizer.vocab_size(),
    ) {
        Ok(bias) => bias,
        Err(message) => return super::openai::invalid_request(message),
    };
    let sampling = super::openai::sampling_for(
        role,
        super::openai::RequestSampling {
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: req.top_k,
            min_p: req.min_p,
            repeat_penalty: req.repeat_penalty,
            seed: req.seed,
            presence_penalty: req.presence_penalty,
            frequency_penalty: req.frequency_penalty,
            logit_bias,
        },
    );
    let stop_token_ids = state.engine.tokenizer.stop_token_ids();
    let grammar = match super::openai::request_grammar(req.grammar.as_deref()) {
        Ok(grammar) => grammar,
        Err(rejection) => return *rejection,
    };
    serve_generation(
        &state,
        GenerateRequest {
            prompt_tokens: tokens,
            sampling,
            grammar,
            max_tokens: req.n_predict,
            stop_token_ids,
            cache_prompt: req.cache_prompt,
            id_slot: req.id_slot,
            n_keep: req.n_keep,
            role: Some(role),
            stop: crate::engine::text_stop::StopRules {
                strings: super::openai::StopField::strings(req.stop),
                infill: None,
            },
            ..Default::default()
        },
        req.stream,
    )
    .await
}

/// A generation answered the way the native endpoints answer: `/completion`
/// and `/infill`.
pub(super) async fn serve_generation(
    state: &Arc<AppState>,
    request: GenerateRequest,
    stream: bool,
) -> axum::response::Response {
    let mut rx = state.engine.generate(request).await;

    if !stream {
        let mut content = String::new();
        let mut timings = serde_json::Value::Null;
        let mut finish = None;
        let mut done = None;
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::PromptProgress { .. }
                | StreamEvent::Timings(_)
                | StreamEvent::Logprob(_)
                | StreamEvent::ReasoningLogprob(_) => {}
                // `/completion` is llama.cpp's raw endpoint: one `content`
                // field, no message shape to split reasoning out into, so
                // the thinking stays where it has always been. The chat
                // endpoints are where a caller gets the two apart.
                StreamEvent::Token(text) | StreamEvent::Reasoning(text) => content.push_str(&text),
                StreamEvent::Done {
                    stats,
                    finish_reason,
                } => {
                    timings = super::openai::timings_json(&stats);
                    finish = Some(finish_reason_str(finish_reason));
                    done = Some(stats);
                    break;
                }
                StreamEvent::Overloaded => return crate::http::overloaded_response(),
                StreamEvent::NoRoom(message) => return crate::http::no_room_response(message),
                StreamEvent::Error(err) => {
                    return (StatusCode::INTERNAL_SERVER_ERROR, err).into_response();
                }
            }
        }
        let content = state
            .engine
            .tokenizer
            .clean_up_tokenization_spaces(&content);
        let mut body = serde_json::json!({
            "content": content,
            "stop": true,
            "finish_reason": finish,
            "timings": timings,
        });
        if let Some(full) = done.as_ref().and_then(|stats| stats.context_full()) {
            body["context_full"] = full.into();
        }
        let response = Json(body).into_response();
        return super::openai::with_server_timing(response, done.as_ref());
    }

    let stream = async_stream::stream! {
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::PromptProgress { .. }
                | StreamEvent::Timings(_)
                | StreamEvent::Logprob(_)
                | StreamEvent::ReasoningLogprob(_) => {}
                // See the non-streaming arm above: one field, no shape.
                StreamEvent::Token(text) | StreamEvent::Reasoning(text) => {
                    yield Ok::<_, std::convert::Infallible>(
                        axum::response::sse::Event::default()
                            .data(serde_json::json!({"content": text, "stop": false}).to_string()),
                    );
                }
                StreamEvent::Done { finish_reason, stats } => {
                    let mut last = serde_json::json!({
                        "content": "",
                        "stop": true,
                        "finish_reason": finish_reason_str(finish_reason),
                        "timings": super::openai::timings_json(&stats),
                        "prompt_progress": super::openai::prompt_progress_json(&stats),
                    });
                    if let Some(full) = stats.context_full() {
                        last["context_full"] = full.into();
                    }
                    yield Ok(axum::response::sse::Event::default().data(last.to_string()));
                }
                StreamEvent::Overloaded => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(serde_json::json!({"error": crate::http::OVERLOADED_MESSAGE}).to_string()));
                    break;
                }
                StreamEvent::Error(err) | StreamEvent::NoRoom(err) => {
                    yield Ok(axum::response::sse::Event::default()
                        .data(serde_json::json!({"error": err}).to_string()));
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

pub fn finish_reason_str(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
    }
}

#[derive(Deserialize)]
pub struct EmbeddingRequest {
    content: String,
}

#[derive(Serialize)]
pub struct EmbeddingResponse {
    embedding: Vec<f32>,
}

pub async fn embedding(
    State(state): State<Arc<AppState>>,
    Json(req): Json<EmbeddingRequest>,
) -> axum::response::Response {
    match super::openai::pooled_embedding(&state, &req.content).await {
        // llama.cpp's native `/embedding` carries the vector and nothing else,
        // so the token count `PooledEmbedding` also returns is dropped on
        // purpose; `/v1/embeddings` is where it surfaces, as `usage`.
        Ok(pooled) => Json(EmbeddingResponse {
            embedding: pooled.embedding,
        })
        .into_response(),
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err).into_response(),
    }
}

#[derive(Deserialize)]
pub struct ApplyTemplateRequest {
    /// A virtual model's name attaches its data sources, as a chat request
    /// naming it does.
    #[serde(default)]
    model: Option<serde_json::Value>,
    messages: Vec<ChatMessage>,
    /// A chat request's `tools`, rendered into the prompt as the chat
    /// endpoint renders them — without it this endpoint showed a tool
    /// request's prompt with every tool definition missing, which is most
    /// of an `orangu` turn.
    #[serde(default)]
    tools: Option<serde_json::Value>,
    /// A chat request's `reasoning_effort`, rendered as the chat endpoint
    /// renders it.
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Serialize)]
pub struct ApplyTemplateResponse {
    prompt: String,
}

pub async fn apply_template(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(mut req): Json<ApplyTemplateRequest>,
) -> axum::response::Response {
    // Same role as a real request would be served under, or this endpoint
    // would report a prompt the server does not build.
    let role = super::openai::request_role(&state, &headers);
    let Some(template) = state.engine.chat_template.clone() else {
        return (
            StatusCode::NOT_IMPLEMENTED,
            "model has no tokenizer.chat_template",
        )
            .into_response();
    };
    let served = match super::attach::select_value(&state, req.model.as_ref()) {
        Ok(served) => served,
        Err(super::attach::SelectError::Invalid(message)) => {
            return (StatusCode::BAD_REQUEST, message).into_response();
        }
        Err(super::attach::SelectError::NotFound(message)) => {
            return (StatusCode::NOT_FOUND, message).into_response();
        }
    };
    if let Some(served) = served
        && let Err(refused) = served
            .attach_to_chat(&state.engine.tokenizer, &mut req.messages)
            .await
    {
        let message = refused.message().to_string();
        return (StatusCode::SERVICE_UNAVAILABLE, message).into_response();
    }
    // As `openai::chat_completions` treats it: an empty array is no tools.
    let tools = req
        .tools
        .as_ref()
        .filter(|t| !matches!(t.as_array(), Some(a) if a.is_empty()));
    let (reasoning, suppress) =
        match super::openai::reasoning_of(&state, role, req.reasoning_effort.as_deref()) {
            Ok(Some(chosen)) => chosen,
            Ok(None) => (state.engine.reasoning_as(role), role.suppresses_reasoning()),
            Err(message) => return (StatusCode::BAD_REQUEST, message).into_response(),
        };
    match template.render_with_tools(&req.messages, true, "", "", reasoning, tools) {
        Ok(mut prompt) => {
            // Mirror `openai::chat_completions`'s own reasoning-suppression
            // prefill, so this endpoint's whole point — showing exactly
            // what will be sent to the model — stays accurate for `Role::
            // Review` and for `reasoning_effort: "none"`.
            if suppress {
                super::openai::append_empty_think_block(&mut prompt, &state.engine.tokenizer);
            }
            Json(ApplyTemplateResponse { prompt }).into_response()
        }
        Err(err) => (StatusCode::INTERNAL_SERVER_ERROR, err.to_string()).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_metrics_index_links_to_metrics_and_fills_in_the_version() {
        let html = render_metrics_index();
        assert!(html.contains("href=\"/metrics\""));
        assert!(html.contains(env!("CARGO_PKG_VERSION")));
        assert!(!html.contains("{{version}}"));
    }

    /// An unbounded queue is never "full", so a server without a
    /// `queue_limit` must never report itself unready for depth — it would
    /// take itself out of rotation for a condition it does not have.
    #[test]
    fn an_unbounded_queue_is_always_ready_however_deep_it_gets() {
        for queued in [0, 1, 1000] {
            assert_eq!(readiness(false, queued, 0).0, StatusCode::OK, "{queued}");
        }
    }

    /// Ready right up to the limit and not past it, matching exactly when
    /// `SlotPool::try_acquire` starts refusing. A boundary off by one here
    /// either takes a server out of rotation while it can still serve, or
    /// keeps sending it requests it will answer with `503`.
    #[test]
    fn readiness_flips_at_the_same_depth_the_queue_starts_refusing() {
        assert_eq!(readiness(false, 1, 2).0, StatusCode::OK);
        assert_eq!(readiness(false, 2, 2).0, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(readiness(false, 3, 2).1, "queue full");
    }

    /// A lost device outranks everything: an empty queue on a dead GPU is
    /// still a server nothing should be routed to.
    #[test]
    fn a_lost_device_is_unready_even_with_an_empty_queue() {
        let (status, reason) = readiness(true, 0, 0);
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(reason, "device lost");
    }

    /// Every reason is a distinct string — a dashboard groups by it.
    #[test]
    fn each_reason_names_itself() {
        assert_eq!(readiness(false, 0, 0).1, "ok");
        assert_ne!(readiness(true, 0, 0).1, readiness(false, 5, 5).1);
    }
}
