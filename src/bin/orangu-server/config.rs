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

//! Configuration for `orangu-server`: a single `[orangu-server]` section
//! naming the models directory, and the address the HTTP server binds to.

use crate::engine::backend::DeviceRequest;
use crate::engine::placement::SplitMode;
use crate::engine::prefill_backend::PrefillBackend;
use anyhow::{Context, Result, anyhow, bail};
use orangu::config::parse_ini_sections;
use orangu::datasource::{self, SourceConfiguration, SourceKind, SourceSection};
pub use orangu::engine::settings::{
    DEFAULT_READ_SIZE, KvCache, KvValues, MAX_IMAGE_SIDE, MIN_IMAGE_SIDE, Role, parse_image_size,
};
use orangu::logging::LogTarget;
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
};

pub const SERVER_SECTION: &str = "orangu-server";

/// How many tokens a draft model proposes per verification when
/// `[orangu-server].draft_tokens` says nothing.
///
/// Four, matching the prompt-lookup path's own default, and for the same
/// reason: every drafted token past the first is only reached if all before it
/// were accepted, so the marginal value of a fifth is the pair agreeing five
/// times running. Raising it pays on highly predictable text and costs on
/// everything else.
pub const DEFAULT_DRAFT_TOKENS: usize = 4;

/// The web console's own section. **Its presence is what enables the
/// console** — a config with no `[web]` section binds no second listener at
/// all, which is what `--init` writes when the web console is declined.
pub const WEB_SECTION: &str = "web";

/// Signing in to the web console through Keycloak.
pub const KEYCLOAK_SECTION: &str = "keycloak";

/// The dedicated Prometheus listener's own section, mirroring [`WEB_SECTION`]:
/// its *presence* is what enables the listener. A config with no
/// `[prometheus]` section binds no third listener at all.
pub const PROMETHEUS_SECTION: &str = "prometheus";

/// The workers' own section: the address this server listens on for its
/// workers (`host`/`port`) and the comma-separated `host:port` list of the
/// workers themselves (`workers`). Like [`WEB_SECTION`] and
/// [`PROMETHEUS_SECTION`], a config with no `[workers]` section has none.
pub const WORKERS_SECTION: &str = "workers";

/// The `host` value meaning "every network interface on this machine" —
/// the default, and what `--init`'s `host` prompt offers first. `*` is
/// accepted as an alias for it, since that is the spelling most other
/// server config files use for the same idea.
pub const HOST_ALL: &str = "all";
pub const HOST_ALL_ALIAS: &str = "*";

pub fn default_host() -> String {
    HOST_ALL.to_string()
}

/// Turns a configured `host` into an address [`std::net::TcpListener::bind`]
/// actually understands: [`HOST_ALL`] (and its `*` alias) become the IPv4
/// wildcard `0.0.0.0`, so the listener answers on every interface rather
/// than only the loopback one; anything else — a literal interface address
/// such as `127.0.0.1` or `192.168.1.10` — is passed through untouched and
/// left for `bind` itself to reject if it isn't one of this machine's.
pub fn resolve_bind_host(host: &str) -> &str {
    let host = host.trim();
    if host.eq_ignore_ascii_case(HOST_ALL) || host == HOST_ALL_ALIAS {
        "0.0.0.0"
    } else {
        host
    }
}

/// Whether binding `host` makes the listener reachable from another machine.
///
/// `all` and `0.0.0.0`/`::` obviously do; a literal address that is not a
/// loopback one does too, and `192.168.1.10` is a perfectly ordinary way to
/// reach this state. Anything unrecognized is treated as public: guessing
/// wrong in that direction asks for a password nobody needed, where guessing
/// wrong the other way is silence about an exposed server.
pub fn is_public_host(host: &str) -> bool {
    let host = host.trim();
    if host.eq_ignore_ascii_case("localhost") {
        return false;
    }
    match host.parse::<std::net::IpAddr>() {
        Ok(ip) => !ip.is_loopback(),
        Err(_) => true,
    }
}

pub fn default_port() -> u16 {
    8100
}

/// The resolved web-console port when there is no `[web]` section (and no
/// legacy `[orangu-server].web` either): `0`, meaning no second listener is
/// bound at all.
pub fn default_web() -> u16 {
    0
}

/// The port a `[web]` section that doesn't name one gets: the `8200` a
/// bundle's console takes, clear of the `8101`, `8102`, … a machine running
/// several servers gives their APIs. `-i`/`--init` offers the same.
pub fn default_web_port() -> u16 {
    8200
}

/// The resolved Prometheus-listener port when there is no `[prometheus]`
/// section: `0`, meaning no third listener is bound at all.
pub fn default_metrics() -> u16 {
    0
}

/// The port a `[prometheus]` section that doesn't name one gets. Next in the
/// series after the API's and web console's own defaults (`8100`/`8200`), and
/// the value `-i`/`--init` offers.
pub fn default_prometheus_port() -> u16 {
    8300
}

/// The port a `[workers]` section that doesn't name one gets. Next in the
/// `8100`/`8200`/`8300` series.
pub fn default_workers_port() -> u16 {
    8400
}

/// The resolved `[workers]` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkersConfiguration {
    /// `[workers].host`: the address this server binds for its workers.
    /// Falls back to `[orangu-server].host` when the key is absent, the same
    /// as `[web].host` and `[prometheus].host`.
    pub host: String,
    /// `[workers].port`, [`default_workers_port`] when absent.
    pub port: u16,
    /// `[workers].name`: the channel this node is found on and finds its
    /// workers on. `None` — the key absent or blank — joins no channel.
    pub name: Option<String>,
    /// `[workers].release`: how long a node keeps the workers it claimed
    /// with no request running.
    pub release: std::time::Duration,
    /// `[workers].network`, optional: the IPv4 networks a scan for the
    /// channel looks at, as `(address, prefix)`. Empty scans this machine's
    /// own networks.
    pub network: Vec<(std::net::Ipv4Addr, u8)>,
    /// `[workers].scan`: how often this node scans its networks for the
    /// nodes of its channel.
    pub scan: std::time::Duration,
    /// `[workers].download = range`: a model not on disk is fetched in part —
    /// what building it reads, then the layers a parent assigns — rather
    /// than whole (`full`, the default). Such a node only ever works for
    /// another, since it never holds the whole model.
    pub download_range: bool,
    /// `[workers].shares`: `decode` (the default), `prompt` or `memory`.
    pub shares: Shares,
    /// `[workers].head`: `auto` (the default), `top` or `last`.
    pub head: HeadOn,
    /// `[workers].secret`: the shared secret parent and worker prove to
    /// each other in the handshake (see `workers::auth`). `None` — the key
    /// absent or blank — authenticates nobody.
    pub secret: Option<String>,
    /// `[workers].activations`: how hidden states travel to this node's
    /// workers, `f16` by default.
    pub activations: crate::workers::protocol::ActivationFormat,
    /// `[workers].timeout`: how long one forward may take on a worker —
    /// its whole subtree included — before the worker counts as lost.
    pub timeout: std::time::Duration,
    /// `[workers].connect_timeout`: how long reaching a worker may take.
    pub connect_timeout: std::time::Duration,
    /// `[workers].local_layers`: how many of this node's layers it runs
    /// itself rather than handing to its workers.
    pub local_layers: LocalLayers,
    /// `[workers].tls_cert` / `tls_key`: the certificate and key this
    /// node's worker listener serves TLS with. Both or neither.
    pub tls: Option<(PathBuf, PathBuf)>,
    /// `[workers].tls_ca`: the certificates this node trusts when it dials
    /// its workers — defaulting to its own `tls_cert`, so a tree sharing one
    /// certificate needs nothing more. With neither, it dials in the clear.
    pub tls_ca: Option<PathBuf>,
    /// `[workers].advertise_host`: the host name this node gives out for
    /// its metrics page when its parent collects the tree for Prometheus.
    /// Defaults to the metrics listener's own host, or the machine's name
    /// when the listener listens everywhere (`all`/`0.0.0.0`) —
    /// `0.0.0.0` is not an address anyone can visit. Set it when the
    /// default answers wrong, which on trees across several machines it
    /// often does.
    pub advertise_host: Option<String>,
}

/// `[workers].head`: which node applies the output head to a tree's
/// last rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HeadOn {
    /// The node running the final layer when its measured decode speed
    /// beats the top-level node's; the top-level node otherwise.
    #[default]
    Auto,
    /// Always the top-level node.
    Top,
    /// Always the node running the final layer.
    Last,
}

/// `[workers].shares`: what a node divides its layers by between itself and
/// its workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Shares {
    /// Each node's speed through a decode step, as it measured it at
    /// start, up to what its memory holds.
    #[default]
    Decode,
    /// The same through a prompt chunk: for a tree that mostly reads long
    /// prompts.
    Prompt,
    /// Memory alone; no node measures anything.
    Memory,
}

/// `[workers].local_layers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LocalLayers {
    /// A share sized like any worker's, from this node's own capacity.
    #[default]
    Auto,
    /// Exactly this many — `0` makes the node a pure coordinator.
    Count(usize),
}

/// `[workers].release` when absent.
pub fn default_workers_release() -> std::time::Duration {
    std::time::Duration::from_secs(300)
}

/// `[workers].scan`'s default: a scan of the channel's networks every 10
/// minutes.
pub fn default_workers_scan() -> std::time::Duration {
    std::time::Duration::from_secs(600)
}

/// `[workers].timeout` when absent: generous, because one forward of a
/// long prefill chunk through a CPU-only subtree is measured in seconds.
pub fn default_workers_timeout() -> std::time::Duration {
    std::time::Duration::from_secs(60)
}

/// `[workers].connect_timeout` when absent.
pub fn default_workers_connect_timeout() -> std::time::Duration {
    std::time::Duration::from_secs(10)
}

/// A whole number of seconds, at least one.
fn parse_seconds(key: &str, value: &str) -> Result<std::time::Duration> {
    match value.trim().parse::<u64>() {
        Ok(secs) if secs > 0 => Ok(std::time::Duration::from_secs(secs)),
        _ => Err(anyhow!(
            "invalid value for [{WORKERS_SECTION}].{key}: '{}' (expected a whole number of \
             seconds, at least 1)",
            value.trim()
        )),
    }
}

/// The address a bundled server binds when it was started with no config
/// file at all (see [`bundled_configuration`]) — the loopback interface,
/// not [`HOST_ALL`].
///
/// A bundle is one file somebody downloaded and ran, quite possibly on a
/// laptop on a network they don't administer. The ordinary `orangu-server`
/// default of every interface is a deliberate choice made in a config file
/// somebody wrote; it should not be what a binary does because it was
/// double-clicked. Writing an `orangu-server.conf` with `host = all` is all
/// it takes to opt back in.
pub const BUNDLED_HOST: &str = "127.0.0.1";

/// The web console port a bundled server takes, alongside
/// [`default_port`]'s `8100` for the API. Far enough from the API's port to
/// leave the usual `8101`, `8102`, … free for the other servers a machine
/// running several models ends up with.
pub fn bundled_web_port() -> u16 {
    8200
}

/// Where a bundle listens by default: whatever `bundle`'s own
/// `--host`/`--port`/`--web` were given, recorded in the bundle and read back
/// at startup.
///
/// Every field is optional, and an absent one means the built-in default
/// ([`BUNDLED_HOST`], [`default_port`], [`bundled_web_port`]) rather than
/// nothing — a bundle built before these existed, or built without them,
/// keeps exactly the behaviour it had.
///
/// This is the same idea as the bundle's role: a bundle is a server somebody
/// will run *without a config file*, so anything that would otherwise need
/// one has to be decidable when it is built. Without it, a bundle meant for a
/// LAN would need `--host all` typed at it on every start, on every machine.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BundledListen {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub web: Option<u16>,
    pub metrics: Option<u16>,
}

/// The configuration a bundled `orangu-server` runs on when it finds no
/// config file: `127.0.0.1:8100` for the API, `127.0.0.1:8200` for the web
/// console, and the role the bundle was built with — each overridden by
/// whatever `listen` records.
///
/// This is what "no configuration required" actually means — not a config
/// file written on first run (which would then have to be found, kept in
/// step with the binary, and explained), but a set of answers the binary
/// already has. A config file that *is* present still wins, in full and
/// unchanged: a bundle is a starting point, not a locked-down appliance.
///
/// `models` is still needed even though the served model is embedded: the
/// web console's model manager lists it, `download` fetches into it, and a
/// bundled server can be pointed at an ordinary model like any other. It
/// need not exist — an empty listing is the correct answer for a machine
/// that has only ever run the bundle.
pub fn bundled_configuration(
    models: PathBuf,
    role: Role,
    listen: &BundledListen,
) -> ServerConfiguration {
    let host = listen
        .host
        .clone()
        .unwrap_or_else(|| BUNDLED_HOST.to_string());
    ServerConfiguration {
        models,
        // A bundle carries one model and no companion projector, so there is
        // nothing for the NPU precompile step to find; leaving it on costs a
        // probe that fails immediately.
        npu_precompile: default_npu_precompile(),
        prefill_backend: PrefillBackend::Auto,
        npu_cache_gb: default_npu_cache_gb(),
        mlp_unroll: None,
        // The console follows the API's address, baked-in or default —
        // `bundle --host all` means "expose this bundle", not "expose half
        // of it". `--web 0` at build time, or at run time, is how a bundle
        // exposes only the API.
        web_host: host.clone(),
        metrics_host: host.clone(),
        host,
        port: listen.port.unwrap_or_else(default_port),
        slots: role.default_slots(),
        web: listen.web.unwrap_or_else(bundled_web_port),
        // Off unless `bundle` was told a port, same as `web`.
        metrics: listen.metrics.unwrap_or_else(default_metrics),
        // Nothing wrote a `[web].host` here, so `--host` at run time moves
        // the console along with the API — which is what makes `--host all`
        // on a bundle do the one thing somebody would reach for it to do.
        web_host_explicit: false,
        web_access: WebAccess {
            password: web_password(None),
            ..WebAccess::default()
        },
        metrics_host_explicit: false,
        metrics_access: MetricsAccess::default(),
        backend: default_backend(),
        // A bundle runs on a machine nobody configured, so it takes the
        // default rather than a lossy format nobody chose.
        kv_cache: KvCache::default(),
        kv_cache_values: None,
        read_size: DEFAULT_READ_SIZE,
        // A bundle serves whoever runs it; refusing on its owner's behalf is
        // not a decision it can make.
        queue_limit: 0,
        context_shift: None,
        context_compaction: false,
        context: None,
        // A bundle carries one model. Pairing it with a draft would mean
        // embedding a second, which is a different product decision than
        // "the server and a model as one file".
        draft_model: None,
        draft_tokens: DEFAULT_DRAFT_TOKENS,
        draft_tokens_set: false,
        speech: None,
        tts: None,
        // A bundle carries one model and no companions, so it can never be
        // a qwen_image model; these are never read.
        text_encoder: None,
        vision: None,
        vision_tokens: crate::engine::vision::DEFAULT_MAX_TOKENS,
        vae: None,
        image_lora: ImageLora::Auto,
        image_lora_merge: true,
        text_lora: None,
        vae_precision: crate::engine::image::vae::VaePrecision::default(),
        image_weights: crate::engine::image::transformer21::ImageWeights::default(),
        prompt_weights: crate::engine::prompt_weights::PromptWeights::default(),
        prefix_warmup: true,
        fetch_private: false,
        image_cache: crate::engine::image::stepcache::ImageCache::default(),
        image_reference: crate::engine::image::ReferenceCap::Source,
        image: crate::engine::image::ImageDefaults::default(),
        image_steps_set: false,
        image_cfg_scale_set: false,
        audio_vae: None,
        upscaler: None,
        video: crate::engine::video::VideoDefaults::default(),
        codec: None,
        voices: None,
        audio: crate::engine::audio::AudioDefaults::default(),
        // A bundle carries no certificate; TLS is a per-deployment decision.
        tls: None,
        // A key baked into a distributed executable is a key everyone who has
        // the executable knows. `ORANGU_API_KEY` still applies at run time.
        api_key: std::env::var("ORANGU_API_KEY")
            .ok()
            .filter(|k| !k.is_empty()),
        api_data: default_api_data(),
        web_search: "off".to_string(),
        code_execution: "off".to_string(),
        // A bundle is built for a machine nobody will configure, so it takes
        // the ranking policy rather than an index that would only be right
        // on the box the bundle was built on.
        device: default_device(),
        device_split: default_device_split(),
        // A bundle runs on a machine nobody sized, so it takes rayon's own
        // choice rather than a count that was right where it was built.
        threads: None,
        // The bundle's own model is not a spec resolved against `models`, so
        // it is not this key — `main::prepare` reaches for it directly. Left
        // `None` so `--daemon` doesn't try to resolve a repo name against the
        // Hub for a model that is already in the file.
        model: None,
        delete: default_delete(),
        download: default_download(),
        reexec: default_reexec(),
        role_key: Some(role),
        role,
        reasoning_effort: None,
        // A bundle is run by hand, so it says what it has to say where it
        // was started; a file log is a config-file decision like every other
        // deployment setting here.
        log: LogTarget::Console,
        workers: None,
        mcp_servers: Vec::new(),
        data_sources: Vec::new(),
    }
}

/// Which `engine::backend::Backend` to run the forward pass on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BackendPreference {
    /// Tries every GPU backend compiled into this build, otherwise falls
    /// back to the CPU backend — no error either way. The order is
    /// Vulkan, CUDA, OpenCL, then — only if built with the `rocm` Cargo
    /// feature — ROCm, plus two platform-only entries: Metal ahead of
    /// everything on Apple targets (the only GPU API macOS ships) and DX12
    /// behind Vulkan on Windows. See `main.rs::select_backend`.
    #[default]
    Auto,
    Cpu,
    /// Fail to start (rather than silently falling back) if no Vulkan
    /// adapter is found — for when GPU inference was specifically asked
    /// for and silently running on the CPU instead would be surprising.
    Vulkan,
    /// Same fail-loudly contract as `Vulkan`, for an Apple Metal device.
    Metal,
    /// Same fail-loudly contract as `Vulkan`, for a Direct3D 12 device.
    /// The same `wgpu` engine and WGSL kernels as `Vulkan`, reached through
    /// `naga`'s HLSL output — for a Windows machine whose GPU has a D3D12
    /// driver but no Vulkan one.
    Dx12,
    /// Same fail-loudly contract as `Vulkan`, for an NVIDIA CUDA device.
    Cuda,
    /// Same fail-loudly contract as `Vulkan`, for an OpenCL device.
    OpenCl,
    /// Same fail-loudly contract as `Vulkan`, for an AMD ROCm/HIP device —
    /// also fails loudly if this binary wasn't compiled with the `rocm`
    /// Cargo feature.
    Rocm,
    /// The machine's NPU — **recognized but not yet runnable**.
    ///
    /// Accepted here so that asking for it is answered with an explanation
    /// of what is missing rather than `invalid value`, which would suggest
    /// a typo. `orangu::npu` detects the device and `orangu-server system`
    /// reports it, but no `engine::backend::Backend` runs on it: the vendor
    /// runtime executes whole graphs compiled ahead of time and exposes no
    /// per-operation entry point for `matmul` to call. See that module.
    ///
    /// Fails at startup like every other named backend, and for the same
    /// reason — someone who asked for the NPU should not silently get the
    /// CPU.
    Npu,
}

pub fn default_backend() -> BackendPreference {
    BackendPreference::Auto
}

/// The device the ranking policy picks — the highest-ranked hardware
/// device the selected backend reports. See `engine::backend::device`.
pub fn default_device() -> DeviceRequest {
    DeviceRequest::Auto
}

/// One device runs the whole model — what orangu did before it could do
/// anything else. See [`ServerConfiguration::device_split`] for why this,
/// and not `auto`, is the default.
pub fn default_device_split() -> SplitMode {
    SplitMode::Off
}

/// Whether the web console may load a different model — see
/// [`ServerConfiguration::reexec`]. On by default: the console is already
/// trusted with deleting models, and changing which one is served is the
/// less destructive of the two.
pub fn default_reexec() -> bool {
    true
}

/// Whether NPU precompilation runs at startup — see
/// [`Config::npu_precompile`].
/// [`Config::npu_cache_gb`].
///
/// 3 GiB: enough for every block of a model the size of Gemma 4 E4B (42 x
/// 55 MiB is 2.3 GiB) and a ceiling on anything larger, so a big model
/// degrades to a partial speedup instead of quietly claiming another ten
/// gigabytes of a shared-memory machine.
pub fn default_npu_cache_gb() -> f64 {
    /// The share of system memory compiled blocks may occupy.
    ///
    /// A quarter leaves the model's own weights, the KV cache and the rest
    /// of the machine three quarters, which held on every checkpoint in
    /// this project's sweep: an 8B `Q8_0` is 8.5 GiB of weights and 5.6 GiB
    /// of blocks on a 31 GiB machine.
    const SHARE: f64 = 0.25;
    /// Floors and ceilings the share, so a very small machine still gets a
    /// usable cache and a very large one does not reserve absurd amounts
    /// for a model that cannot use it.
    const RANGE: std::ops::RangeInclusive<f64> = 1.0..=16.0;

    static GB: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *GB.get_or_init(|| {
        let total = orangu::hardware::detect_cpu().total_memory_bytes as f64;
        let gb = total / (1u64 << 30) as f64 * SHARE;
        gb.clamp(*RANGE.start(), *RANGE.end())
    })
}

pub fn default_npu_precompile() -> bool {
    // **On**, and it took two fixes to get here. Blocks were being compiled
    // against a synthetic activation distribution whose tail is a ninth of
    // a real one's, which saturated the input quantizer and had them
    // returning output with no signal in it; they are now calibrated on the
    // model's own activations, captured from its first prompt. And each
    // activation tensor was held at one `uint8` scale that a handful of
    // outlier channels set for all of them; that range is now moved into
    // the weights, where a per-tensor scale can carry it
    // (`npu_ort::smoothing_scales`).
    //
    // Both models put through the whole path end to end, device off against
    // device on, a 720-token prompt, same history:
    //
    //   gemma 4 E2B Q8_0   4.44 -> 12.30 tok/s of prefill, correct answer
    //   gemma 4 E4B Q8_0   2.43 ->  7.00 tok/s of prefill, correct answer
    //
    // The output is not token-identical to the reference and will not be —
    // requantizing a matrix changes which token wins a close decision. What
    // it is now is an equally good answer rather than a worse one, which is
    // the bar this default is set against.
    //
    // A model that does not clear the accuracy gate is refused rather than
    // served badly (`npu_tool::MAX_BLOCK_ERROR`), and the
    // first prompt of a fresh model pays for the capture — measured at 4.49
    // tok/s against 4.44 with the device off, which is inside the noise.
    true
}

/// Whether the web console may delete models — see
/// [`ServerConfiguration::delete`]. On by default.
pub fn default_delete() -> bool {
    true
}

/// Whether the web console may download models — see
/// [`ServerConfiguration::download`]. On by default.
pub fn default_download() -> bool {
    true
}

/// Parses a `yes`/`no`/`true`/`false`/`on`/`off`/`1`/`0` config value.
/// Every spelling a person might reasonably write for a switch, rather than
/// only the two Rust's own `bool` parser accepts — this is a hand-edited
/// `.ini`, not a serialized struct.
fn parse_bool(section: &str, key: &str, value: &str) -> Result<bool> {
    match value.trim().to_lowercase().as_str() {
        "yes" | "true" | "on" | "1" => Ok(true),
        "no" | "false" | "off" | "0" => Ok(false),
        other => Err(anyhow!(
            "invalid value for [{section}].{key}: '{other}' \
             (expected yes/no, true/false, on/off, or 1/0)"
        )),
    }
}

/// `[web]`'s answers to who may use the console.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WebAccess {
    /// `[web].password`, which `ORANGU_WEB_PASSWORD` overrides. Unset, the
    /// console takes `[orangu-server].api_key` as its password — see
    /// [`ServerConfiguration::web_password`].
    pub password: Option<String>,
    /// `[web].allow_open`: serve the console to other machines even without
    /// a password. `false` (the default) keeps such a console on loopback.
    pub allow_open: bool,
    /// `[web].allowed_hosts`: names the console answers to besides its
    /// addresses and the machine's own name, such as the one a reverse proxy
    /// serves it under.
    pub allowed_hosts: Vec<String>,
    /// `[keycloak]`: people sign in with an account of their own.
    pub keycloak: Option<KeycloakConfiguration>,
}

/// The `[keycloak]` section.
#[derive(Clone, Debug, PartialEq)]
pub struct KeycloakConfiguration {
    /// Keycloak's address, without a final slash.
    pub url: String,
    pub realm: String,
    pub client_id: String,
    /// `None` for a public client. `ORANGU_KEYCLOAK_SECRET` overrides it.
    pub client_secret: Option<String>,
    /// The role it takes to sign in; `None` lets in the whole realm.
    pub role: Option<String>,
    /// The role it takes to change the server; `None` lets nobody.
    pub admin_role: Option<String>,
    /// The console's address as browsers see it, without a final slash.
    /// `None` takes it from each request.
    pub console_url: Option<String>,
}

impl KeycloakConfiguration {
    pub fn issuer(&self) -> String {
        format!("{}/realms/{}", self.url, self.realm)
    }

    pub(crate) fn parse(section: &HashMap<String, String>) -> Result<Self> {
        const KEYS: [&str; 7] = [
            "url",
            "realm",
            "client_id",
            "client_secret",
            "role",
            "admin_role",
            "console_url",
        ];
        // A misspelt `role` would let in everyone.
        if let Some(key) = section.keys().find(|key| !KEYS.contains(&key.as_str())) {
            bail!(
                "[{KEYCLOAK_SECTION}].{key} is not a setting of this section, which has {}",
                KEYS.join(", ")
            );
        }
        let optional = |key: &str| {
            section
                .get(key)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let required = |key: &str| {
            optional(key).ok_or_else(|| anyhow!("[{KEYCLOAK_SECTION}].{key} must be set"))
        };
        let realm = required("realm")?;
        if !realm
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_.~".contains(c))
        {
            bail!(
                "invalid value for [{KEYCLOAK_SECTION}].realm: '{realm}' (expected letters, \
                 digits, - _ . and ~)"
            );
        }
        let url = keycloak_url("url", &required("url")?)?;
        if sent_in_clear(&url) {
            bail!(
                "[{KEYCLOAK_SECTION}].url must be https:// unless Keycloak runs on this machine: \
                 its answers decide who is let in"
            );
        }
        let console_url = optional("console_url")
            .map(|value| {
                let url = keycloak_url("console_url", &value)?;
                if url.matches('/').count() > 2 {
                    bail!("[{KEYCLOAK_SECTION}].console_url cannot have a path");
                }
                Ok(url)
            })
            .transpose()?;
        Ok(Self {
            url,
            realm,
            client_id: required("client_id")?,
            client_secret: std::env::var("ORANGU_KEYCLOAK_SECRET")
                .ok()
                .map(|secret| secret.trim().to_string())
                .filter(|secret| !secret.is_empty())
                .or_else(|| optional("client_secret")),
            role: optional("role"),
            admin_role: optional("admin_role"),
            console_url,
        })
    }

    /// The name in `console_url`, which the console has to answer to.
    pub fn console_host(&self) -> Option<&str> {
        self.console_url.as_deref().map(url_host)
    }
}

/// Whether what is sent to `url` crosses a network without TLS.
pub fn sent_in_clear(url: &str) -> bool {
    reqwest::Url::parse(url).map_or(true, |url| {
        url.scheme() != "https"
            && url
                .host_str()
                .is_none_or(|host| is_public_host(host.trim_matches(['[', ']'])))
    })
}

fn keycloak_url(key: &str, value: &str) -> Result<String> {
    let invalid = || {
        anyhow!(
            "invalid value for [{KEYCLOAK_SECTION}].{key}: '{value}' (expected an address such \
             as https://name.example.com)"
        )
    };
    let url = reqwest::Url::parse(value).map_err(|_| invalid())?;
    let plain = matches!(url.scheme(), "http" | "https")
        && url.has_host()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if !plain {
        return Err(invalid());
    }
    Ok(url.as_str().trim_end_matches('/').to_string())
}

/// The host of a URL [`keycloak_url`] has accepted, without brackets.
fn url_host(url: &str) -> &str {
    let authority = url
        .split_once("://")
        .map_or(url, |(_, rest)| rest)
        .split('/')
        .next()
        .unwrap_or_default();
    match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => authority.split(':').next().unwrap_or_default(),
    }
}

/// `[prometheus]`'s answers to who may read the metrics listener, which
/// checks no key.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetricsAccess {
    /// `[prometheus].allow_open`: serve the metrics to other machines.
    /// `false` (the default) keeps the listener on loopback.
    pub allow_open: bool,
    /// `[prometheus].allowed_hosts`: as [`WebAccess::allowed_hosts`], for
    /// the metrics listener.
    pub allowed_hosts: Vec<String>,
}

/// The console's password: the environment's, else the `configured` one, so
/// it never has to be written down.
fn web_password(configured: Option<&String>) -> Option<String> {
    std::env::var("ORANGU_WEB_PASSWORD")
        .ok()
        .or_else(|| configured.cloned())
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
}

/// Parses an `allowed_hosts` key: names separated by commas, without scheme
/// or port. Written with either, a name would never match and the listener
/// would refuse the very address it was added for, so that is an error here.
pub(crate) fn parse_allowed_hosts(section: &str, value: &str) -> Result<Vec<String>> {
    value
        .split(',')
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .map(|name| {
            if name.contains(['/', ':', '*']) || name.contains(char::is_whitespace) {
                bail!(
                    "invalid value for [{section}].allowed_hosts: '{name}' (expected host \
                     names separated by commas, without http://, a port or wildcards)"
                );
            }
            Ok(name.trim_end_matches('.').to_ascii_lowercase())
        })
        .collect()
}

impl ServerConfiguration {
    /// The password the console asks for: its own, else the API's key, which
    /// does not open a console people sign in to through Keycloak.
    pub fn web_password(&self) -> Option<&str> {
        let api_key = match self.web_access.keycloak {
            Some(_) => None,
            None => self.api_key.as_deref(),
        };
        self.web_access.password.as_deref().or(api_key)
    }

    /// Whether the console may be bound where other machines reach it: with
    /// a password or Keycloak, or when `[web].allow_open` says it needs none.
    pub fn web_may_be_public(&self) -> bool {
        self.web_access.allow_open
            || self.web_access.keycloak.is_some()
            || self.web_password().is_some()
    }
}

#[derive(Clone, Debug)]
pub struct ServerConfiguration {
    /// Directory a model spec is resolved against (and downloaded into, if
    /// it names a Hugging Face repo not already cached there).
    pub models: PathBuf,
    pub host: String,
    pub port: u16,
    /// Number of concurrent request slots (each with its own KV cache) the
    /// continuous-batching scheduler serves at once.
    pub slots: usize,
    /// `[web].port`: the port the web console listens on, bound alongside
    /// (not instead of) the API's own `port`. `0` — no `[web]` section, and
    /// no legacy `[orangu-server].web` either — disables it, and no second
    /// listener is bound.
    pub web: u16,
    /// `[web].host`: the address the web console binds, when it should
    /// differ from the API's. Defaults to [`host`](Self::host), so the two
    /// are reachable in the same places unless deliberately separated —
    /// which is the point of being able to set it: an API on `all` for the
    /// machines that consume it, with the console kept on `127.0.0.1`.
    pub web_host: String,
    /// Whether `[web].host` was set *explicitly*, as opposed to
    /// [`web_host`](Self::web_host) having fallen back to
    /// [`host`](Self::host).
    ///
    /// Only `--host` needs the distinction, and it needs it badly: that flag
    /// moves the console along with the API, since the two share an address
    /// unless something says otherwise — but a config that deliberately
    /// separated them (an API on the network, the console kept on loopback)
    /// must not have the console quietly dragged onto `0.0.0.0` by a flag
    /// aimed at the API. An explicit key stands; an inherited one follows.
    pub web_host_explicit: bool,
    /// Who may use the web console.
    pub web_access: WebAccess,
    /// `[prometheus].port`: the port a dedicated `/metrics` listener binds
    /// to, alongside (not instead of) the API's own `port`. `0` — the
    /// default, and what having no `[prometheus]` section resolves to —
    /// disables it entirely. See `http::native::render_metrics_text` for the
    /// response it serves.
    pub metrics: u16,
    /// `[prometheus].host`: the address the metrics listener binds, when it
    /// should differ from the API's. Defaults to [`host`](Self::host); same
    /// idea as [`web_host`](Self::web_host). Worth separating because the
    /// listener carries no API key check: an API on `all`, metrics on a
    /// loopback or private scrape address.
    pub metrics_host: String,
    /// Whether `[prometheus].host` was set *explicitly*; see
    /// [`web_host_explicit`](Self::web_host_explicit) for why `--host` needs
    /// the distinction.
    pub metrics_host_explicit: bool,
    /// Who may read the metrics listener.
    pub metrics_access: MetricsAccess,
    /// Which `Backend` runs the forward pass — CPU, a named GPU API, or
    /// (the default) whichever GPU this platform finds first, falling back
    /// to CPU.
    pub backend: BackendPreference,
    /// `[orangu-server].mlp_unroll` — whether the GPU's block-unroll decode
    /// kernels are used.
    ///
    /// **`None` means decide at runtime**, which is the default and what
    /// almost everyone should leave it at: the backend cross-checks each
    /// quantized type against the CPU at startup and drops the tuned kernels
    /// for any type this device computes wrong (see
    /// `engine::backend::vulkan::VulkanBackend::disable_miscompiled_decode_kernels`).
    /// `Some(v)` overrides that decision for the unroll family and is
    /// obeyed — an operator who has measured their own hardware outranks a
    /// probe.
    pub mlp_unroll: Option<bool>,
    /// `[orangu-server].npu_precompile` — whether this model may use the
    /// NPU at all.
    ///
    /// On by default, and on a machine without an NPU it costs nothing to
    /// leave on: the check is a probe that fails immediately. Off is the
    /// operator's off switch for the device — no blocks are compiled *and*
    /// none are bound, including blocks a previous run already cached.
    ///
    /// The name says `precompile` and the switch does more than that, which
    /// is deliberate: an operator turning this off wants the device out of
    /// the picture, and a build that kept serving from a warm cache after
    /// they turned it off would be answering a question they did not ask.
    /// To keep the device but stop it growing the cache, set
    /// [`Config::npu_cache_gb`] to 0 instead.
    pub npu_precompile: bool,
    /// `[orangu-server].prefill_backend` — `auto` (the default: one
    /// prompt-shaped GEMM timed on each backend at load, the faster takes
    /// the prompts, so every machine decides for itself), `device` (prompts
    /// run where decode runs) or `cpu` (a multi-token pass runs on the CPU
    /// backend while single-token decode stays on the selected device). For
    /// a board whose device does a prompt's GEMMs slower than its cores do
    /// (the CIX P1's Mali: 1.6 against 9.8 tok/s on the 27B ternary model,
    /// 26 against 118 on `gemma-4-E2B`) and whose memory the two share.
    /// Honoured by the Gemma trunk (dense `gemma*`) and the Qwen 3.5-family
    /// trunk (`qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`);
    /// `ORANGU_HYBRID_PREFILL_CPU=1` is `cpu` from the environment.
    pub prefill_backend: PrefillBackend,
    /// `[orangu-server].npu_cache_gb` — how much compiled-block cache the
    /// NPU precompile may spend on one model.
    ///
    /// Every block compiled is that block's weights again in `uint8`
    /// alongside the model's own, about 55 MiB each for Gemma 4 E4B, and all
    /// of it is resident once bound. So this is a real memory budget and not
    /// a disk quota. A model that does not fit gets its first N layers on
    /// the device and the rest on the CPU or GPU, which is a partial
    /// speedup: 12 of 42 blocks measured 18.5 tok/s of prefill against 15.0
    /// with none, and all 42 measured 40.9.
    ///
    /// **Scaled to the machine, not a constant.** It was a flat 3 GiB, and
    /// that number quietly halved every model above about 4B: a sweep of 33
    /// checkpoints on a 31 GiB machine left 20 of granite 8B's 40 blocks
    /// off the device, 14 of 32 on Meta-Llama 3.1 8B, 14 of 32 on Mistral
    /// 7B, 15 of 36 on Qwen3 8B. Raising it so the whole model fits is
    /// worth more than anything else measured here — Meta-Llama 3.1 8B
    /// `Q8_0`, a 980-token prompt:
    ///
    /// | blocks on the device | prefill |
    /// |---|---|
    /// | 18 of 32 (3 GiB) | 2.52 tok/s |
    /// | 32 of 32 (8 GiB) | **5.36 tok/s** |
    ///
    /// A machine's memory is the thing that decides, so the default reads
    /// it rather than guessing. An operator who wants a different figure
    /// still sets `npu_cache_gb` and is obeyed.
    ///
    /// `0` disables precompiling without turning off
    /// [`Config::npu_precompile`], so blocks already cached still load.
    pub npu_cache_gb: f64,
    /// How the KV cache is stored — see [`KvCache`]. Overridden by
    /// `ORANGU_KV_CACHE`, so a sweep can vary it without editing the file.
    pub kv_cache: KvCache,
    /// `[orangu-server].kv_cache_values`: the values' format, where it differs
    /// from the keys'. CPU backend only.
    pub kv_cache_values: Option<KvValues>,
    /// `[orangu-server].read_size`: the granule an explicit read of a
    /// model file uses, in KiB.
    ///
    /// A span smaller than this is widened outward to it and the wanted bytes
    /// taken from the middle; a larger one is read in chunks of it. Only the
    /// explicit routes use it (`engine::expert_read`'s `pread`/`direct`) —
    /// the default `mmap` route leaves request size to the kernel's
    /// readahead.
    ///
    /// A key rather than a constant because the number that matters is the
    /// device's, not the format's: the request size at which a drive stops
    /// paying one round trip per read varies with the controller, the bus and
    /// the bridge in front of it. See [`DEFAULT_READ_SIZE`] for the
    /// measurement the default comes from.
    pub read_size: usize,
    /// `[orangu-server].tls_cert` / `tls_key`: PEM paths for serving HTTPS.
    ///
    /// Both or neither — one alone is a configuration error rather than a
    /// half-enabled server, because the failure it would otherwise produce is
    /// serving in the clear while the operator believes otherwise.
    pub tls: Option<(PathBuf, PathBuf)>,
    /// `[orangu-server].api_key`: the bearer token every request must carry.
    ///
    /// `None` — the default — leaves the server open, which is the behaviour
    /// before this key existed and is right for the loopback bind it also
    /// defaults to. It becomes load-bearing the moment `host` is widened.
    ///
    /// Overridden by `ORANGU_API_KEY`, which is the spelling a deployment
    /// wants: a secret in a config file is a secret on disk and in every
    /// backup of it.
    pub api_key: Option<String>,
    /// `[orangu-server].api_data`: where the Anthropic-compatible Files,
    /// Message Batches and Skills APIs and code execution's containers keep
    /// what they store — [`default_api_data`] unset.
    pub api_data: PathBuf,
    /// `[orangu-server].web_search`: the SearXNG instance the
    /// Anthropic-compatible `web_search` server tool searches, by URL, or
    /// `off` (the default).
    pub web_search: String,
    /// `[orangu-server].code_execution`: how the Anthropic-compatible
    /// `code_execution` server tool runs code — `bwrap`, or `off` (the
    /// default).
    pub code_execution: String,
    /// `[orangu-server].queue_limit`: how many requests may wait for a slot
    /// before the server starts refusing with `503`; [`DEFAULT_QUEUE_LIMIT`]
    /// unset, and `0` queues without bound.
    pub queue_limit: usize,
    /// `[orangu-server].context_shift`, `context_keep` and
    /// `context_shift_drop`: what to do when a conversation outgrows the
    /// context window. `None` refuses or stops, as it does unset.
    pub context_shift: Option<crate::engine::context_shift::ContextShift>,
    /// `[orangu-server].context_compaction`: whether a chat request that
    /// does not say is compacted when its conversation outgrows the context
    /// window — see `http::compaction`. Off unset.
    pub context_compaction: bool,
    /// `[orangu-server].context`: the context, in tokens, one request must
    /// be able to hold on the device. Unset, the model's layers all go to
    /// the card when they fit and the context is whatever the card has
    /// left; set, layers move to the host until the card has room for this
    /// many tokens of KV cache beside the weights it keeps — the same
    /// trade the reference engines make to serve a long context on a small
    /// card, and slower per token for it, which is why it is a choice.
    pub context: Option<usize>,
    /// `[orangu-server].draft_model`: a second, smaller model whose guesses
    /// the served model verifies — speculative decoding. A model spec, the
    /// same shape as [`model`](Self::model).
    ///
    /// `None` (the default) decodes exactly as before. The pair must share a
    /// vocabulary, which is checked at startup rather than discovered as
    /// nonsense output.
    pub draft_model: Option<String>,
    /// `[orangu-server].speech`: a speech-to-text model loaded beside the
    /// served one for `/v1/audio/transcriptions`. A model spec or path.
    pub speech: Option<String>,
    /// `[orangu-server].tts`: a `qwen3tts` model loaded beside the served
    /// one for `/v1/audio/speech`, with its `codec` and `voices`.
    pub tts: Option<String>,
    /// `[orangu-server].text_encoder`: the `qwen2vl` GGUF a `qwen_image`
    /// model encodes prompts with — a model spec or path, the same shape as
    /// [`model`](Self::model). `None` (the default) finds the largest such
    /// file in the models directory. For an `ltxv` model it is LTX's Gemma 4
    /// with its projection heads instead: a GGUF, or the published
    /// `.safetensors`, which is converted to a GGUF once. Ignored for every other
    /// architecture.
    pub text_encoder: Option<String>,
    /// `[orangu-server].vision`: the text encoder's vision projector (an
    /// `mmproj-*.gguf`) a `qwen_image_2_1` model reads a reference picture
    /// with — a path, absolute or relative to the models directory, or
    /// `none` to draw attached pictures over instead of editing them.
    /// `None` finds one beside the text encoder, or under `models`.
    pub vision: Option<String>,
    /// `[orangu-server].vision_tokens`: the most prompt tokens one picture
    /// becomes for a chat model with a vision tower — a larger picture is
    /// read at a smaller size. 70 to 1120.
    pub vision_tokens: usize,
    /// `[orangu-server].vae`: for an `ltxv` model, LTX's convolutional video
    /// VAE; otherwise the Qwen-Image VAE (`.safetensors`) a
    /// `qwen_image` model decodes pictures with, absolute or relative to
    /// the models directory. `None` finds it by its tensors.
    pub vae: Option<String>,
    /// `[orangu-server].image_lora`: the low-rank adapter (`.safetensors`)
    /// applied to the picture transformer's linears — see [`ImageLora`].
    pub image_lora: ImageLora,
    /// `[orangu-server].image_lora_merge`: whether the adapter is folded
    /// into the weights at startup (the default — a minute or two once,
    /// then no cost per pass) or applied in `f32` on every pass (`no`:
    /// exact, 13–28% of a pass on the CPU).
    pub image_lora_merge: bool,
    /// `[orangu-server].text_lora`: a `peft` adapter merged into the chat
    /// model's weights at startup (`engine::text_lora`); `None` runs the
    /// base model.
    pub text_lora: Option<String>,
    /// `[orangu-server].vae_precision`: `int8` (the default — the VAE's
    /// convolutions as `Q6_K` weights against `int8` activations on the
    /// transformer's kernel, about three times faster on an `i8mm` core) or
    /// `f32` (as the file has them; exact).
    pub vae_precision: crate::engine::image::vae::VaePrecision,
    /// `[orangu-server].image_weights`: how a Qwen-Image 2.1 transformer's
    /// linears are held — `auto` (the default: per-row `int8` for the 8 × 8
    /// `smmla` tile when total memory is at least three times the 7 GB
    /// copy), `int8`, or `file` (the file's K-quants, no copy).
    pub image_weights: crate::engine::image::transformer21::ImageWeights,
    /// `[orangu-server].prompt_weights`: how the weights a prompt multiplies
    /// on the CPU are held — `auto` (the default: copies for the cores'
    /// matrix instructions — per-row `int8` for the K-quant projections,
    /// `bf16` for the unquantized ones — each kind when prompts run on the
    /// CPU, the CPU has its instruction, the copies take at most half the
    /// available memory, and the kind measures at least 10% faster at
    /// load), `copy` (the copies unmeasured), or `file` (the file's weights,
    /// no copy). See `engine::prompt_weights`.
    pub prompt_weights: crate::engine::prompt_weights::PromptWeights,
    /// `[orangu-server].prefix_warmup` — `on` (the default): remember the
    /// prompt prefixes requests reuse from the cache, per model, and prefill
    /// them again in the background after a restart, so a client's fixed
    /// opening (its system prompt and tools) is cached before its first
    /// request. `ORANGU_PREFIX_WARMUP` overrides it. See
    /// `engine::warm_prefixes`.
    pub prefix_warmup: bool,
    /// `[orangu-server].fetch_private` — `off` (the default): the URLs the
    /// server fetches for a request (a picture, a document, `web_fetch`)
    /// may only reach public addresses, never loopback, private, link-local
    /// or other reserved ones. See `http::public_net`.
    pub fetch_private: bool,
    /// `[orangu-server].image_cache`: `easy` (the default) or
    /// `easy:<threshold>` (EasyCache — a step whose predicted change is
    /// small reuses the last passes' residual), or `off` (every step runs
    /// the transformer).
    pub image_cache: crate::engine::image::stepcache::ImageCache,
    /// `[orangu-server].image_reference_size`: `source` (the default: an
    /// edit reads its reference at the picture's area but no larger than
    /// the attached picture itself), `output` (the picture's area) or
    /// `WIDTHxHEIGHT`, the
    /// largest area it is read at — a smaller reference is a shorter
    /// prefix and fewer keys in every step.
    pub image_reference: crate::engine::image::ReferenceCap,
    /// `[orangu-server].image_*`: what a picture request gets when it does
    /// not say — size, steps, guidance, the negative prompt, and how far
    /// from an attached picture to start. The web console's chat sends none
    /// of these, so for it these *are* the settings.
    pub image: crate::engine::image::ImageDefaults,
    /// Whether `image_steps` and `image_cfg_scale` were written in the
    /// config. Under a step-distilled adapter the ones left out follow the
    /// adapter — its step count, guidance off — rather than Qwen-Image's
    /// release settings, which the adapter was made to replace; see
    /// [`ServerConfiguration::image_defaults_under`].
    pub image_steps_set: bool,
    pub image_cfg_scale_set: bool,
    /// `[orangu-server].audio_vae`: LTX-2's audio VAE and vocoder
    /// (`.safetensors`) an `ltxv` model voices its clips with — a path, absolute
    /// or relative to the models directory, or `none` for silent clips. `None`
    /// finds it by its tensors.
    pub audio_vae: Option<String>,
    /// `[orangu-server].upscaler`: the ×2 latent upscaler (`.safetensors`) the
    /// distilled two-stage recipe refines with — a path, or `none` to draw
    /// every clip in one stage at its full size. `None` finds it by its
    /// tensors.
    pub upscaler: Option<String>,
    /// `[orangu-server].video_*`: what a clip gets when the request does not
    /// say — size, length, frame rate, sound, the two stages, the encoder's
    /// quality.
    pub video: crate::engine::video::VideoDefaults,
    /// `[orangu-server].codec`: the 12 Hz speech codec (`qwen3tts_tokenizer`
    /// GGUF) a `qwen3tts` model's codes are decoded with — a path, absolute
    /// or relative to the models directory. `None` finds the largest one
    /// under `models`.
    pub codec: Option<String>,
    /// `[orangu-server].voices`: a Qwen3-TTS voice pack, or a directory of
    /// them, a `qwen3tts` model speaks with. `None` takes every pack under
    /// `models` made for the model's width.
    pub voices: Option<String>,
    /// `[orangu-server].audio_*`: what a clip gets when the request does not
    /// say — voice, language, format, sampling, the longest clip.
    pub audio: crate::engine::audio::AudioDefaults,
    /// `[orangu-server].draft_tokens`: how many tokens the draft model
    /// proposes per verification (default 4).
    ///
    /// The trade is direct: more drafted tokens means more decoded per
    /// verification when the pair agrees, and more wasted draft forwards when
    /// it does not. Overridden for one run by `ORANGU_SPEC_DRAFT`.
    pub draft_tokens: usize,
    /// Whether `draft_tokens` was set in the file rather than defaulted: a
    /// model's own multi-token-prediction head drafts the model's preferred
    /// length (`ModelForward::head_draft_tokens`) unless it was.
    pub draft_tokens_set: bool,
    /// *Which device* within [`backend`](Self::backend) — an enumeration
    /// index, a substring of the device's name, or (the default) the
    /// ranking policy in `engine::backend::device`.
    ///
    /// Separate from `backend` because they answer different questions and
    /// a machine can need both: `backend` picks the API, this picks the
    /// card. Overridden at run time by `ORANGU_DEVICE`.
    pub device: DeviceRequest,
    /// Whether to spread one model's layers across the selected devices,
    /// and how — `off` (the default), `auto`, `all`, or explicit
    /// proportions. See `engine::placement`.
    ///
    /// Off by default because a split model gives up every fused
    /// GPU-resident path in this engine (see `engine::backend::multi`), so
    /// it buys capacity at a real cost in speed. Overridden at run time by
    /// `ORANGU_DEVICE_SPLIT`.
    pub device_split: SplitMode,
    /// How many worker threads every CPU path in this process shares —
    /// `CpuBackend`'s matmul, the MoE expert loop, the per-expert fan-out.
    ///
    /// `None` (the default) leaves `rayon`'s own choice of one worker per
    /// logical core. Overridden at run time by `ORANGU_THREADS`.
    pub threads: Option<usize>,
    /// A model spec (local path, `NR`/`MODEL` label, or `<user>/<model>
    /// [:quant]` Hugging Face repo) — the same shape as the CLI's
    /// positional `model` argument. Only consulted in `--daemon` mode,
    /// where there is no attached terminal to pass a CLI argument to or
    /// prompt on interactively; ignored otherwise.
    pub model: Option<String>,
    /// `[web].delete`: whether the web console's model manager may delete
    /// models. `true` (the default) lets it; `false` removes the Delete
    /// button from every row — not merely disables it, since unlike the
    /// other switches there is nothing conditional about it to explain — and
    /// makes the endpoint behind it refuse.
    ///
    /// Worth its own key rather than riding on `reexec`: deleting a model is
    /// the one irreversible thing the console can do, and a deployment may
    /// well want to allow a model switch while keeping the models directory
    /// read-only.
    ///
    /// Models only — it says nothing about chat sessions. History's own
    /// delete controls are unconditional: a session is the console's own
    /// scratch data, not a file on disk something else put there.
    pub delete: bool,
    /// `[web].download`: whether the web console's model manager may
    /// download models from Hugging Face. `true` (the default) lets it;
    /// `false` removes the download box from the panel and makes the
    /// endpoint behind it refuse.
    ///
    /// Its own key for the same reason `delete` is: a download is the one
    /// thing the console can do that reaches out to the internet and fills
    /// the models directory, and a deployment may well want the directory to
    /// hold only what was put there by hand. It does not stop the panel's
    /// read-only Hub lookup behind the **Refresh** marker.
    pub download: bool,
    /// `[web].reexec`: whether the web console's model manager may load a
    /// different model into this server. `true` (the default) lets it;
    /// `false` removes the panel's Load button and makes the endpoint
    /// behind it refuse.
    ///
    /// Loading a model re-executes this process (see `main::reexec`), which
    /// is exactly what makes it worth a switch: a deployment behind a
    /// supervisor, or one where a specific model is the point of the
    /// process, wants the server it started to stay the server it started.
    pub reexec: bool,
    /// The config file's own `role` key, parsed, whatever mode this is —
    /// as opposed to [`role`](Self::role), which is the *resolved* role and
    /// still ignores this outside `--daemon`. Kept apart so the interactive
    /// startup prompt can pre-select what the config names without that
    /// silently becoming the role of a run that never reaches the prompt.
    pub role_key: Option<Role>,
    /// The resolved [`Role`] — whichever CLI flag (`--all`/`--code`/
    /// `--review`/`--explorer`/`--embedding`) was passed to
    /// [`load_server_configuration`]; or, in `--daemon` mode only (same
    /// reasoning as `model`: no attached terminal to pass a CLI flag to),
    /// the config file's own `role` key; or, failing both, [`Role::All`].
    pub role: Role,
    /// `[orangu-server].reasoning_effort`: how hard a reasoning model is
    /// asked to think, passed straight into the chat template as the
    /// same-named variable and otherwise left undefined.
    ///
    /// Undefined is not the same as "normal". A template that reads this
    /// picks its own default when the variable is absent, and Qwen3.x's
    /// picks the *most* expensive one — `reasoning_effort|default('xhigh')`,
    /// which prepends "Reasoning effort is set to xhigh. Please think
    /// carefully through the task, validate key assumptions, consider
    /// plausible alternatives…" as a system message. Measured on
    /// `Qwen3.8-27B`, that is not a small tax: "implement a doubly linked
    /// list in C" spent over 8000 tokens inside `<think>`, drafting the
    /// program three times before writing any of the answer.
    ///
    /// Left `None` by default all the same, because the levels are the
    /// template's vocabulary rather than this server's — Qwen3.x accepts
    /// `xhigh`/`medium`/`low` and raises on anything else, others spell
    /// theirs `high`/`medium`/`low` — and imposing one model family's word
    /// on every other template would turn an unset knob into a 400.
    pub reasoning_effort: Option<String>,
    /// `[orangu-server].log_type` / `log_path`: where this server's output
    /// goes — the banner, every request's completion line, and every note
    /// or warning it produces while serving. The console by default, exactly
    /// as before the keys existed; `file` appends all of it to `log_path`
    /// instead, and drops the once-a-second progress a request writes to a
    /// terminal, which a file has no use for. See `orangu::logging`.
    ///
    /// What a `--daemon` run needs: detached, its stdout is `/dev/null`, so
    /// without this a daemon serves in silence.
    pub log: LogTarget,
    /// The `[workers]` section, or `None` when the file has none. Read and
    /// validated at startup, but nothing serves it yet.
    #[allow(dead_code)]
    pub workers: Option<WorkersConfiguration>,
    /// Read-only HTTP MCP profiles exposed by the web console. Changing this
    /// list requires restarting `orangu-server`.
    pub mcp_servers: Vec<McpConfiguration>,
    /// The `[virtual:<kind>:<name>]` sections, in the file's order: what the
    /// virtual models served on this server's model read. See
    /// `crate::virtual_models`.
    pub data_sources: Vec<SourceSection>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct McpConfiguration {
    pub name: String,
    pub endpoint: String,
    pub enabled: bool,
    pub approval_mode: String,
}

/// Expands a leading `~` or `~/` to the user's home directory — a config
/// value is otherwise taken literally, but a models directory is the one
/// place a user is likely to type a `~`-relative path, same as a shell
/// would accept.
/// `~/.orangu/api`, or `.orangu/api` under the current directory when no
/// home directory resolves.
pub fn default_api_data() -> PathBuf {
    home::home_dir()
        .unwrap_or_default()
        .join(".orangu")
        .join("api")
}

fn expand_tilde(path: &str) -> PathBuf {
    match path.strip_prefix('~') {
        Some(rest) => match home::home_dir() {
            Some(home) => home.join(rest.trim_start_matches('/')),
            None => PathBuf::from(path),
        },
        None => PathBuf::from(path),
    }
}

pub fn default_server_config_path() -> Option<PathBuf> {
    let cwd_path = std::env::current_dir().ok()?.join("orangu-server.conf");
    if cwd_path.exists() {
        return Some(cwd_path);
    }

    let config_path = home::home_dir()?.join(".orangu/orangu-server.conf");
    config_path.exists().then_some(config_path)
}

/// `[orangu-server].context_shift` and the two keys that shape it.
fn parse_context_shift(
    section: &HashMap<String, String>,
) -> Result<Option<crate::engine::context_shift::ContextShift>> {
    let on = match section.get("context_shift") {
        Some(value) => parse_bool(SERVER_SECTION, "context_shift", value)?,
        None => false,
    };
    let keep = match section.get("context_keep") {
        Some(value) => value
            .trim()
            .parse::<usize>()
            .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].context_keep: {err}"))?,
        None => 0,
    };
    let drop_fraction = match section.get("context_shift_drop") {
        Some(value) => value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|f| *f > 0.0 && *f <= 1.0)
            .ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].context_shift_drop: {value} \
                     (a fraction above 0, up to 1)"
                )
            })?,
        None => 0.5,
    };
    let keep_rows = match section.get("context_shift_keep_rows") {
        Some(value) => parse_bool(SERVER_SECTION, "context_shift_keep_rows", value)?,
        None => false,
    };
    Ok(on.then_some(crate::engine::context_shift::ContextShift {
        keep,
        drop_fraction,
        keep_rows,
    }))
}

/// How many requests may wait for a slot when `queue_limit` is not set: a
/// burst of agents queues, a runaway client is told the server is busy
/// instead of growing the queue without end.
pub const DEFAULT_QUEUE_LIMIT: usize = 16;

/// `cli_role` is whichever of `--all`/`--code`/`--review`/`--explorer`/
/// `--embedding` was passed on the command line, already resolved by the
/// caller — `Some` only when a flag was actually given, so this can tell
/// "explicitly `--all`" apart from "no role flag at all". `daemon` gates
/// whether the config file's own `role` key is even consulted as a
/// fallback for the latter case — same reasoning as the `model` key: in
/// an attached run, a missing CLI flag just means `Role::All`, exactly
/// like before this key existed; only `--daemon` (no attached terminal to
/// pass a flag to) falls back to the config.
pub fn load_server_configuration(
    path: &Path,
    cli_role: Option<Role>,
    daemon: bool,
) -> Result<ServerConfiguration> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read configuration {}", path.display()))?;
    let mut sections = parse_ini_sections(&contents)
        .with_context(|| format!("failed to parse configuration {}", path.display()))?;

    let section = sections.remove(SERVER_SECTION).unwrap_or_default();

    let models = section
        .get("models")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| anyhow!("[{SERVER_SECTION}].models must be set to a models directory"))?;

    let host = section
        .get("host")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(default_host);

    let port = match section.get("port") {
        Some(value) => value
            .trim()
            .parse::<u16>()
            .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].port: {err}"))?,
        None => default_port(),
    };

    // Parsed unconditionally, so a bad value is an error in every mode
    // rather than only under `--daemon` — and so the interactive prompt has
    // something to pre-select.
    let role_key = match section.get("role") {
        Some(value) => Some(
            Role::parse(value)
                .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].role: {err}"))?,
        ),
        None => None,
    };

    let role = match cli_role {
        Some(role) => role,
        None if daemon => role_key.unwrap_or_default(),
        None => Role::default(),
    };

    let slots = match section.get("slots") {
        Some(value) => {
            let slots = value
                .trim()
                .parse::<usize>()
                .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].slots: {err}"))?;
            if slots == 0 {
                return Err(anyhow!("[{SERVER_SECTION}].slots must be at least 1"));
            }
            slots
        }
        None => role.default_slots(),
    };

    // The web console lives in its own `[web]` section, and *having* one is
    // what turns the console on. `[orangu-server].web` is the spelling that
    // shipped before that section existed and is still honored — a config
    // written against it goes on working untouched — but only when there is
    // no `[web]` section to take precedence over it.
    let web_section = sections.remove(WEB_SECTION);
    let web_key = |key: &str| web_section.as_ref().and_then(|section| section.get(key));
    let web_access = WebAccess {
        password: web_password(web_key("password")),
        allow_open: match web_key("allow_open") {
            Some(value) => parse_bool(WEB_SECTION, "allow_open", value)?,
            None => false,
        },
        allowed_hosts: match web_key("allowed_hosts") {
            Some(value) => parse_allowed_hosts(WEB_SECTION, value)?,
            None => Vec::new(),
        },
        keycloak: sections
            .remove(KEYCLOAK_SECTION)
            .map(|section| KeycloakConfiguration::parse(&section))
            .transpose()?,
    };
    let (web, web_host, web_host_explicit, reexec, delete, download) = match web_section {
        Some(web_section) => {
            let port = match web_section.get("port") {
                Some(value) => value
                    .trim()
                    .parse::<u16>()
                    .map_err(|err| anyhow!("invalid value for [{WEB_SECTION}].port: {err}"))?,
                None => default_web_port(),
            };
            // Only worth spelling out when the console should be reachable
            // somewhere the API isn't; unset, the two share an address.
            let explicit = web_section
                .get("host")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());
            let web_host = explicit.clone().unwrap_or_else(|| host.clone());
            let reexec = match web_section.get("reexec") {
                Some(value) => parse_bool(WEB_SECTION, "reexec", value)?,
                None => default_reexec(),
            };
            let delete = match web_section.get("delete") {
                Some(value) => parse_bool(WEB_SECTION, "delete", value)?,
                None => default_delete(),
            };
            let download = match web_section.get("download") {
                Some(value) => parse_bool(WEB_SECTION, "download", value)?,
                None => default_download(),
            };
            (port, web_host, explicit.is_some(), reexec, delete, download)
        }
        None => {
            let port = match section.get("web") {
                Some(value) => value
                    .trim()
                    .parse::<u16>()
                    .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].web: {err}"))?,
                None => default_web(),
            };
            // The pre-section spelling has no `[web].host` to be explicit
            // with, so the console has always followed the API's address.
            (
                port,
                host.clone(),
                false,
                default_reexec(),
                default_delete(),
                default_download(),
            )
        }
    };

    // The dedicated Prometheus listener lives in its own `[prometheus]`
    // section, the same shape as `[web]` above: *having* one is what enables
    // it.
    let mut metrics_access = MetricsAccess::default();
    let (metrics, metrics_host, metrics_host_explicit) = match sections.remove(PROMETHEUS_SECTION) {
        Some(prometheus_section) => {
            if let Some(key) = ["model", "url"]
                .iter()
                .find(|key| prometheus_section.contains_key(**key))
            {
                bail!(
                    "[{PROMETHEUS_SECTION}].{key} is not a setting of this section, which serves \
                     this server's own metrics; to read the metrics of another program, write \
                     [virtual:prometheus:<name>]"
                );
            }
            let port = match prometheus_section.get("port") {
                Some(value) => value.trim().parse::<u16>().map_err(|err| {
                    anyhow!("invalid value for [{PROMETHEUS_SECTION}].port: {err}")
                })?,
                None => default_prometheus_port(),
            };
            let explicit = prometheus_section
                .get("host")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());
            let metrics_host = explicit.clone().unwrap_or_else(|| host.clone());
            if let Some(value) = prometheus_section.get("allow_open") {
                metrics_access.allow_open = parse_bool(PROMETHEUS_SECTION, "allow_open", value)?;
            }
            if let Some(value) = prometheus_section.get("allowed_hosts") {
                metrics_access.allowed_hosts = parse_allowed_hosts(PROMETHEUS_SECTION, value)?;
            }
            (port, metrics_host, explicit.is_some())
        }
        None => (default_metrics(), host.clone(), false),
    };

    let workers = match sections.remove(WORKERS_SECTION) {
        Some(workers_section) => {
            let port = match workers_section.get("port") {
                Some(value) => value
                    .trim()
                    .parse::<u16>()
                    .map_err(|err| anyhow!("invalid value for [{WORKERS_SECTION}].port: {err}"))?,
                None => default_workers_port(),
            };
            let workers_host = workers_section
                .get("host")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .unwrap_or_else(|| host.clone());
            for key in ["workers", "standby"] {
                if workers_section.contains_key(key) {
                    bail!(
                        "[{WORKERS_SECTION}].{key} is not a setting: nodes find each other on a channel. \
                         Set [{WORKERS_SECTION}].name to the same channel name on every node, \
                         and remove {key}"
                    );
                }
            }
            for key in ["decode", "offload"] {
                if workers_section.contains_key(key) {
                    bail!(
                        "[{WORKERS_SECTION}].{key} is not a setting: the node a request reaches serves \
                         it alone or divides the model over the free nodes of its channel, \
                         whichever its measurements predict faster. Remove {key}"
                    );
                }
            }
            let name = workers_section
                .get("name")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());
            let network = match workers_section.get("network") {
                Some(value) => crate::workers::channel::parse_networks(value).map_err(|err| {
                    anyhow!("invalid value for [{WORKERS_SECTION}].network: {err}")
                })?,
                None => Vec::new(),
            };
            let scan = match workers_section.get("scan") {
                Some(value) => parse_seconds("scan", value)?,
                None => default_workers_scan(),
            };
            let release = match workers_section.get("release") {
                Some(value) => parse_seconds("release", value)?,
                None => default_workers_release(),
            };
            let download_range = match workers_section.get("download").map(|v| v.trim()) {
                None | Some("") => false,
                Some(value) if value.eq_ignore_ascii_case("full") => false,
                Some(value) if value.eq_ignore_ascii_case("range") => true,
                Some(value) => bail!(
                    "invalid value for [{WORKERS_SECTION}].download: '{value}' (expected full or \
                     range)"
                ),
            };
            let shares = match workers_section
                .get("shares")
                .map(|v| v.trim().to_ascii_lowercase())
            {
                None => Shares::Decode,
                Some(v) if v.is_empty() || v == "decode" => Shares::Decode,
                Some(v) if v == "prompt" => Shares::Prompt,
                Some(v) if v == "memory" => Shares::Memory,
                Some(value) => bail!(
                    "invalid value for [{WORKERS_SECTION}].shares: '{value}' (expected decode, \
                     prompt or memory)"
                ),
            };
            let head = match workers_section
                .get("head")
                .map(|v| v.trim().to_ascii_lowercase())
            {
                None => HeadOn::Auto,
                Some(v) if v.is_empty() || v == "auto" => HeadOn::Auto,
                Some(v) if v == "top" => HeadOn::Top,
                Some(v) if v == "last" => HeadOn::Last,
                Some(value) => bail!(
                    "invalid value for [{WORKERS_SECTION}].head: '{value}' (expected auto, top \
                     or last)"
                ),
            };
            let secret = workers_section
                .get("secret")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());
            let activations = match workers_section.get("activations") {
                Some(value) => crate::workers::protocol::ActivationFormat::parse(value)
                    .ok_or_else(|| {
                        anyhow!(
                            "invalid value for [{WORKERS_SECTION}].activations: '{}' (expected \
                             one of {})",
                            value.trim(),
                            crate::workers::protocol::ActivationFormat::NAMES.join(", ")
                        )
                    })?,
                None => crate::workers::protocol::ActivationFormat::default(),
            };
            let timeout = match workers_section.get("timeout") {
                Some(value) => parse_seconds("timeout", value)?,
                None => default_workers_timeout(),
            };
            let connect_timeout = match workers_section.get("connect_timeout") {
                Some(value) => parse_seconds("connect_timeout", value)?,
                None => default_workers_connect_timeout(),
            };
            let local_layers = match workers_section.get("local_layers").map(|v| v.trim()) {
                None | Some("") => LocalLayers::Auto,
                Some(value) if value.eq_ignore_ascii_case("auto") => LocalLayers::Auto,
                Some(value) => LocalLayers::Count(value.parse::<usize>().map_err(|_| {
                    anyhow!(
                        "invalid value for [{WORKERS_SECTION}].local_layers: '{value}' \
                         (expected auto or a number of layers)"
                    )
                })?),
            };
            Some(WorkersConfiguration {
                host: workers_host,
                port,
                name,
                release,
                network,
                scan,
                download_range,
                shares,
                head,
                secret,
                activations,
                timeout,
                connect_timeout,
                local_layers,
                tls: match (
                    workers_section
                        .get("tls_cert")
                        .filter(|v| !v.trim().is_empty()),
                    workers_section
                        .get("tls_key")
                        .filter(|v| !v.trim().is_empty()),
                ) {
                    (Some(cert), Some(key)) => {
                        Some((expand_tilde(cert.trim()), expand_tilde(key.trim())))
                    }
                    (None, None) => None,
                    (Some(_), None) => bail!(
                        "[{WORKERS_SECTION}].tls_cert is set but tls_key is not — both are \
                         needed, or neither"
                    ),
                    (None, Some(_)) => bail!(
                        "[{WORKERS_SECTION}].tls_key is set but tls_cert is not — both are \
                         needed, or neither"
                    ),
                },
                tls_ca: workers_section
                    .get("tls_ca")
                    .map(|v| v.trim())
                    .filter(|v| !v.is_empty())
                    .map(expand_tilde),
                advertise_host: workers_section
                    .get("advertise_host")
                    .map(|v| v.trim().to_string())
                    .filter(|v| !v.is_empty()),
            })
        }
        None => None,
    };

    let model = section
        .get("model")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let tls = match (section.get("tls_cert"), section.get("tls_key")) {
        (Some(cert), Some(key)) => Some((expand_tilde(cert), expand_tilde(key))),
        (None, None) => None,
        (Some(_), None) => {
            return Err(anyhow!(
                "[{SERVER_SECTION}].tls_cert is set but tls_key is not — both are needed, \
                 and starting without TLS here would serve in the clear while looking configured"
            ));
        }
        (None, Some(_)) => {
            return Err(anyhow!(
                "[{SERVER_SECTION}].tls_key is set but tls_cert is not — both are needed, \
                 and starting without TLS here would serve in the clear while looking configured"
            ));
        }
    };

    // The environment wins, so a key never has to be written down.
    let api_key = std::env::var("ORANGU_API_KEY")
        .ok()
        .or_else(|| section.get("api_key").cloned())
        .map(|k| k.trim().to_string())
        .filter(|k| !k.is_empty());

    let api_data = section
        .get("api_data")
        .map(|dir| expand_tilde(dir.trim()))
        .unwrap_or_else(default_api_data);
    let web_search = section
        .get("web_search")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "off".to_string());
    let code_execution = match section.get("code_execution").map(|v| v.trim()) {
        None | Some("") | Some("off") => "off".to_string(),
        Some("bwrap") => "bwrap".to_string(),
        Some(other) => {
            return Err(anyhow!(
                "invalid value for [{SERVER_SECTION}].code_execution: '{other}' (bwrap or off)"
            ));
        }
    };

    let queue_limit = match section.get("queue_limit") {
        Some(value) => value
            .trim()
            .parse::<usize>()
            .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].queue_limit: {err}"))?,
        None => DEFAULT_QUEUE_LIMIT,
    };

    let context_shift = parse_context_shift(&section)?;
    let context_compaction = match section.get("context_compaction") {
        Some(value) => parse_bool(SERVER_SECTION, "context_compaction", value)?,
        None => false,
    };

    let context = match section.get("context") {
        Some(value) => {
            let context = value
                .trim()
                .parse::<usize>()
                .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].context: {err}"))?;
            if context == 0 {
                return Err(anyhow!("[{SERVER_SECTION}].context must be at least 1"));
            }
            Some(context)
        }
        None => None,
    };

    let draft_model = section
        .get("draft_model")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    let draft_tokens_set = section.contains_key("draft_tokens");
    let beside = |key: &str| {
        section
            .get(key)
            .map(|value| value.trim())
            .filter(|value| !value.is_empty())
            .map(|value| expand_tilde(value).to_string_lossy().into_owned())
    };
    let speech = beside("speech");
    let tts = beside("tts");

    let draft_tokens = match section.get("draft_tokens") {
        Some(value) => {
            let tokens = value.trim().parse::<usize>().map_err(|err| {
                anyhow!("invalid value for [{SERVER_SECTION}].draft_tokens: {err}")
            })?;
            if tokens == 0 {
                // `0` would be a draft of nothing verified by a forward pass
                // that could have decoded a token on its own — strictly worse
                // than not speculating, and not what anyone means by it.
                return Err(anyhow!(
                    "invalid value for [{SERVER_SECTION}].draft_tokens: 0 (leave draft_model \
                     out to turn speculation off)"
                ));
            }
            tokens
        }
        None => DEFAULT_DRAFT_TOKENS,
    };

    let text_encoder = section
        .get("text_encoder")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let vision = section
        .get("vision")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let vision_tokens = match section.get("vision_tokens").map(|v| v.trim()) {
        Some(value) if !value.is_empty() => {
            let tokens = value.parse::<usize>().map_err(|_| {
                anyhow::anyhow!("vision_tokens must be a number of tokens, not '{value}'")
            })?;
            anyhow::ensure!(
                (crate::engine::vision::MIN_TOKENS..=crate::engine::vision::MAX_TOKENS)
                    .contains(&tokens),
                "vision_tokens must be between {} and {}, not {tokens}",
                crate::engine::vision::MIN_TOKENS,
                crate::engine::vision::MAX_TOKENS
            );
            tokens
        }
        _ => crate::engine::vision::DEFAULT_MAX_TOKENS,
    };
    let vae = section
        .get("vae")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let image_lora = match section.get("image_lora").map(|value| value.trim()) {
        None | Some("") | Some("auto") => ImageLora::Auto,
        Some("none") => ImageLora::None,
        Some(spec) => ImageLora::Spec(spec.to_string()),
    };
    let image_steps_set = section.contains_key("image_steps");
    let image_cfg_scale_set = section.contains_key("image_cfg_scale");
    let image_lora_merge = match section.get("image_lora_merge") {
        Some(value) => parse_bool(SERVER_SECTION, "image_lora_merge", value)?,
        None => true,
    };
    let text_lora = section
        .get("text_lora")
        .map(|value| value.trim())
        .filter(|value| !value.is_empty() && *value != "none")
        .map(str::to_string);
    let vae_precision = match section.get("vae_precision") {
        Some(value) => crate::engine::image::vae::VaePrecision::parse(value).ok_or_else(|| {
            anyhow!(
                "invalid value for [{SERVER_SECTION}].vae_precision: '{}' (expected int8 or f32)",
                value.trim()
            )
        })?,
        None => crate::engine::image::vae::VaePrecision::default(),
    };
    let image_weights = match section.get("image_weights") {
        Some(value) => {
            crate::engine::image::transformer21::ImageWeights::parse(value).ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].image_weights: '{}' (expected auto, \
                     int8 or file)",
                    value.trim()
                )
            })?
        }
        None => crate::engine::image::transformer21::ImageWeights::default(),
    };
    let prompt_weights = match section.get("prompt_weights") {
        Some(value) => {
            crate::engine::prompt_weights::PromptWeights::parse(value).ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].prompt_weights: '{}' (expected auto, \
                 copy or file)",
                    value.trim()
                )
            })?
        }
        None => crate::engine::prompt_weights::PromptWeights::default(),
    };
    let prefix_warmup = match section.get("prefix_warmup") {
        Some(value) => parse_bool(SERVER_SECTION, "prefix_warmup", value)?,
        None => true,
    };
    let fetch_private = match section.get("fetch_private") {
        Some(value) => parse_bool(SERVER_SECTION, "fetch_private", value)?,
        None => false,
    };
    let image_cache = match section.get("image_cache") {
        Some(value) => crate::engine::image::stepcache::ImageCache::parse(value)
            .map_err(|e| anyhow!("invalid value for [{SERVER_SECTION}].image_cache: {e}"))?,
        None => crate::engine::image::stepcache::ImageCache::default(),
    };
    let image_reference = match section.get("image_reference_size") {
        None => crate::engine::image::ReferenceCap::Source,
        Some(value) => crate::engine::image::ReferenceCap::parse(value).ok_or_else(|| {
            anyhow!(
                "invalid value for [{SERVER_SECTION}].image_reference_size: '{}' (expected \
                 output, source or WIDTHxHEIGHT)",
                value.trim()
            )
        })?,
    };
    let image = parse_image_defaults(&section)?;
    let audio_vae = section
        .get("audio_vae")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let upscaler = section
        .get("upscaler")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let video = parse_video_defaults(&section)?;
    let codec = section
        .get("codec")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let voices = section
        .get("voices")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let audio = parse_audio_defaults(&section)?;

    let kv_cache = match section.get("kv_cache") {
        Some(value) => KvCache::parse(value).ok_or_else(|| {
            let hint = if KvValues::parse(value).is_some() {
                "; 4 bits only suit values, through kv_cache_values"
            } else {
                ""
            };
            anyhow!(
                "invalid value for [{SERVER_SECTION}].kv_cache: '{}' (expected {}){hint}",
                value.trim(),
                KvCache::accepted()
            )
        })?,
        None => KvCache::default(),
    };
    let kv_cache_values = section
        .get("kv_cache_values")
        .map(|value| {
            KvValues::parse(value).ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].kv_cache_values: '{}' (expected {})",
                    value.trim(),
                    KvValues::ACCEPTED
                )
            })
        })
        .transpose()?;

    // Rejected rather than clamped, and page-aligned rather than rounded: a
    // read granule that is not a multiple of the page size cannot satisfy
    // `O_DIRECT`, and silently rounding a stated number would make a sweep's
    // arms differ from the values it thinks it set.
    let read_size = match section.get("read_size") {
        Some(value) => {
            let kib = value
                .trim()
                .parse::<usize>()
                .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].read_size: {err}"))?;
            if kib == 0 {
                return Err(anyhow!(
                    "[{SERVER_SECTION}].read_size must be at least 4 (one page)"
                ));
            }
            if !kib.is_multiple_of(4) {
                return Err(anyhow!(
                    "[{SERVER_SECTION}].read_size must be a multiple of 4 (the page size),                      got {kib}"
                ));
            }
            kib
        }
        None => DEFAULT_READ_SIZE,
    };

    // Trimmed, and an empty value read as unset: a template that validates
    // its levels would raise on "" exactly as it would on a typo, and
    // `reasoning_effort =` with nothing after it plainly means "no opinion".
    let reasoning_effort = section
        .get("reasoning_effort")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let mlp_unroll = match section.get("mlp_unroll") {
        Some(value) => Some(parse_bool(SERVER_SECTION, "mlp_unroll", value)?),
        None => None,
    };
    let npu_cache_gb = match section.get("npu_cache_gb") {
        Some(value) => value.parse::<f64>().ok().filter(|v| *v >= 0.0).ok_or_else(|| {
            anyhow::anyhow!(
                "[{SERVER_SECTION}].npu_cache_gb must be a non-negative number of GiB, got '{value}'"
            )
        })?,
        None => default_npu_cache_gb(),
    };
    let npu_precompile = match section.get("npu_precompile") {
        Some(value) => parse_bool(SERVER_SECTION, "npu_precompile", value)?,
        None => default_npu_precompile(),
    };
    let prefill_backend = match section.get("prefill_backend") {
        Some(value) => match value.trim().to_lowercase().as_str() {
            "device" => PrefillBackend::Device,
            "cpu" => PrefillBackend::Cpu,
            "auto" => PrefillBackend::Auto,
            other => {
                return Err(anyhow!(
                    "invalid value for [{SERVER_SECTION}].prefill_backend: {other:?} (expected device, cpu or auto)"
                ));
            }
        },
        None => PrefillBackend::Auto,
    };

    let backend = match section.get("backend") {
        Some(value) => match value.trim().to_lowercase().as_str() {
            "auto" => BackendPreference::Auto,
            "cpu" => BackendPreference::Cpu,
            "vulkan" => BackendPreference::Vulkan,
            "metal" => BackendPreference::Metal,
            "dx12" => BackendPreference::Dx12,
            "cuda" => BackendPreference::Cuda,
            "opencl" => BackendPreference::OpenCl,
            "rocm" => BackendPreference::Rocm,
            "npu" => BackendPreference::Npu,
            other => {
                return Err(anyhow!(
                    "invalid value for [{SERVER_SECTION}].backend: '{other}' \
                     (expected auto, cpu, vulkan, metal, dx12, cuda, opencl, rocm, or npu)"
                ));
            }
        },
        None => default_backend(),
    };

    // No validation here, deliberately. Whether `device = 2` or
    // `device = navi` names anything is a question only the enumerated
    // device list can answer, and that list doesn't exist until a backend
    // has been chosen and its driver asked — so the error belongs at
    // startup, where it can print the devices that *do* exist alongside it,
    // not here, where it could only say "that isn't a number".
    let device = section
        .get("device")
        .map(|value| DeviceRequest::parse(value))
        .unwrap_or_else(default_device);

    // Unlike `device`, this one *is* validated here: `auto`/`all`/`off` and
    // a ratio list are decidable without asking a driver anything, so a
    // typo should stop the server at the config file rather than silently
    // becoming "off" and quietly running the shape nobody asked for.
    let threads = match section.get("threads") {
        Some(value) => {
            let threads = value
                .trim()
                .parse::<usize>()
                .map_err(|err| anyhow!("invalid value for [{SERVER_SECTION}].threads: {err}"))?;
            if threads == 0 {
                return Err(anyhow!(
                    "invalid value for [{SERVER_SECTION}].threads: 0 (leave the key out for \
                     one worker per logical core)"
                ));
            }
            Some(threads)
        }
        None => None,
    };

    let device_split = match section.get("device_split") {
        Some(value) => SplitMode::parse(value).map_err(|err| {
            anyhow!("invalid value for [{SERVER_SECTION}].device_split: {err} (expected off, auto, all, or a list such as 3,1)")
        })?,
        None => default_device_split(),
    };

    let log = LogTarget::from_keys(
        SERVER_SECTION,
        section.get("log_type").map(String::as_str),
        section.get("log_path").map(String::as_str),
    )?;

    let mut data_sources = take_data_sources(&contents, &mut sections)?;
    let mcp_servers = parse_mcp_servers(&contents, sections)?;
    for source in &mut data_sources {
        find_mcp_server(source, &mcp_servers)?;
    }
    for (at, source) in data_sources.iter().enumerate() {
        let same = |other: &&SourceSection| other.configuration.reads_same(&source.configuration);
        if let Some(other) = data_sources[..at].iter().find(same) {
            let differ = match source.kind() {
                SourceKind::Directory => "path",
                SourceKind::Postgresql => "database URL",
                SourceKind::Mcp => "MCP server",
                SourceKind::Prometheus => "url",
            };
            bail!(
                "[{}] and [{}] read from the same place: give each its own {differ}",
                other.header(),
                source.header()
            );
        }
    }

    Ok(ServerConfiguration {
        models: expand_tilde(&models),
        host,
        port,
        metrics,
        metrics_host,
        metrics_host_explicit,
        metrics_access,
        model,
        role_key,
        role,
        reasoning_effort,
        slots,
        web,
        web_host,
        web_host_explicit,
        web_access,
        backend,
        mlp_unroll,
        npu_cache_gb,
        npu_precompile,
        prefill_backend,
        kv_cache,
        kv_cache_values,
        read_size,
        queue_limit,
        context_shift,
        context_compaction,
        context,
        draft_model,
        draft_tokens,
        draft_tokens_set,
        speech,
        tts,
        text_encoder,
        vision,
        vision_tokens,
        vae,
        image_lora,
        image_lora_merge,
        text_lora,
        vae_precision,
        image_weights,
        prompt_weights,
        prefix_warmup,
        fetch_private,
        image_cache,
        image_reference,
        image,
        image_steps_set,
        image_cfg_scale_set,
        audio_vae,
        upscaler,
        video,
        codec,
        voices,
        audio,
        api_key,
        api_data,
        web_search,
        code_execution,
        tls,
        device,
        device_split,
        threads,
        reexec,
        delete,
        download,
        log,
        workers,
        mcp_servers,
        data_sources,
    })
}

/// `[orangu-server].image_lora`. Qwen-Image's own settings — fifty guided
/// steps — are hours on a CPU, and its publishers' Lightning distillation
/// (an adapter that makes a picture in eight unguided steps) is fetched
/// with the model; so absent, or `auto`, the adapter found under the
/// models directory is served, `none` runs the base model, and anything
/// else names an adapter: a path, absolute or relative to the models
/// directory, or the `<user>/<repo>:<file>` reference `download` fetched.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ImageLora {
    #[default]
    Auto,
    None,
    Spec(String),
}

impl ServerConfiguration {
    /// The picture defaults for a `variant` model with `adapter` in place:
    /// `image_steps` and `image_cfg_scale` as configured, or — left out —
    /// the model's own release settings (Qwen-Image's fifty steps at
    /// guidance 4, Qwen-Image 2.1's forty unguided ones, FLUX.2 [klein]
    /// base's fifty at guidance 4), except under a
    /// Lightning adapter, where they are the step count its name carries
    /// and guidance off, which is what it was trained for (the base model's
    /// fifty guided steps under it, or eight unguided steps without it, are
    /// noise). A step-distilled checkpoint (`turbo`) is the same: its own
    /// steps (Qwen-Image 2.1 Turbo's eight, a distilled [klein]'s four),
    /// guidance off.
    pub fn image_defaults_under(
        &self,
        variant: crate::engine::image::Variant,
        adapter: Option<&std::path::Path>,
        turbo: bool,
    ) -> crate::engine::image::ImageDefaults {
        let mut defaults = self.image.clone();
        let (release_steps, release_cfg) = if turbo {
            variant.turbo_steps_and_cfg()
        } else {
            variant.release_steps_and_cfg()
        };
        if !self.image_steps_set {
            defaults.steps = release_steps;
        }
        if !self.image_cfg_scale_set {
            defaults.cfg_scale = release_cfg;
        }
        let steps = adapter
            .and_then(|path| path.file_name())
            .and_then(|name| name.to_str())
            .and_then(orangu::model_spec::lightning_steps);
        if let Some(steps) = steps {
            if !self.image_steps_set {
                defaults.steps = steps;
            }
            if !self.image_cfg_scale_set {
                defaults.cfg_scale = 1.0;
            }
        }
        defaults
    }
}

/// `[orangu-server].image_size`, `image_steps`, `image_cfg_scale`,
/// `image_negative_prompt`, `image_strength`, `image_seed` and
/// `image_format`, each optional, each checked here so a typo is a startup
/// error rather than a picture that silently came out at the default.
fn parse_image_defaults(
    section: &HashMap<String, String>,
) -> Result<crate::engine::image::ImageDefaults> {
    let mut image = crate::engine::image::ImageDefaults::default();
    if let Some(value) = section.get("image_size") {
        let (width, height) = parse_image_size(value).ok_or_else(|| {
            anyhow!(
                "invalid value for [{SERVER_SECTION}].image_size: '{}' (expected WIDTHxHEIGHT, \
                 each side from {MIN_IMAGE_SIDE} to {MAX_IMAGE_SIDE})",
                value.trim()
            )
        })?;
        image.width = width;
        image.height = height;
    }
    if let Some(value) = section.get("image_steps") {
        image.steps = value
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|steps| *steps > 0)
            .ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].image_steps: '{}' (expected a positive \
                     integer)",
                    value.trim()
                )
            })?;
    }
    if let Some(value) = section.get("image_cfg_scale") {
        image.cfg_scale = value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|scale| scale.is_finite() && *scale >= 0.0)
            .ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].image_cfg_scale: '{}' (expected a \
                     non-negative number; 1 turns guidance off)",
                    value.trim()
                )
            })?;
    }
    if let Some(value) = section.get("image_negative_prompt") {
        image.negative_prompt = value.trim().to_string();
    }
    if let Some(value) = section.get("image_strength") {
        image.strength = value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|s| (0.0..=1.0).contains(s))
            .ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].image_strength: '{}' (expected a number \
                     from 0 to 1)",
                    value.trim()
                )
            })?;
    }
    if let Some(value) = section.get("image_seed") {
        let value = value.trim();
        image.seed = if value.is_empty() {
            None
        } else {
            Some(value.parse::<u64>().map_err(|_| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].image_seed: '{}' (expected an integer \
                     from 0 to {})",
                    value,
                    u64::MAX
                )
            })?)
        };
    }
    if let Some(value) = section.get("image_format") {
        image.format = crate::engine::image::ImageFormat::parse(value).ok_or_else(|| {
            anyhow!(
                "invalid value for [{SERVER_SECTION}].image_format: '{}' (expected png, jpeg, gif, \
                 webp or svg)",
                value.trim()
            )
        })?;
    }
    Ok(image)
}

/// `WIDTHxHEIGHT` (or `WIDTH` alone for a square), both multiples of 32 —
/// a video's latent pixel. The two-stage recipe draws at half the size
/// first and needs multiples of 64, which the pipeline checks against
/// whether it has the upscaler.
pub fn parse_video_size(value: &str) -> Option<(usize, usize)> {
    let (w, h) = parse_image_size(value)?;
    (w >= 32 && h >= 32 && w.is_multiple_of(32) && h.is_multiple_of(32)).then_some((w, h))
}

fn parse_video_defaults(
    section: &HashMap<String, String>,
) -> Result<crate::engine::video::VideoDefaults> {
    let mut video = crate::engine::video::VideoDefaults::default();
    let number = |key: &str, what: &str| -> Result<Option<f64>> {
        section
            .get(key)
            .map(|value| {
                value
                    .trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .ok_or_else(|| {
                        anyhow!(
                            "invalid value for [{SERVER_SECTION}].{key}: '{}' (expected {what})",
                            value.trim()
                        )
                    })
            })
            .transpose()
    };
    if let Some(value) = section.get("video_size") {
        let (width, height) = parse_video_size(value).ok_or_else(|| {
            anyhow!(
                "invalid value for [{SERVER_SECTION}].video_size: '{}' (expected WIDTHxHEIGHT, \
                 both multiples of 32)",
                value.trim()
            )
        })?;
        video.width = width;
        video.height = height;
    }
    if let Some(fps) = number("video_fps", "frames per second, 1 to 60")? {
        anyhow::ensure!(
            fps.fract() == 0.0 && fps <= 60.0,
            "invalid value for [{SERVER_SECTION}].video_fps: {fps} (expected a whole number of \
             frames per second, 1 to 60)"
        );
        video.fps = fps as u32;
    }
    if let Some(frames) = number("video_frames", "a positive frame count")? {
        video.frames = crate::engine::video::snap_frames(frames as usize);
    }
    if let Some(seconds) = number("video_seconds", "a positive number of seconds")? {
        anyhow::ensure!(
            !section.contains_key("video_frames"),
            "[{SERVER_SECTION}] sets both video_frames and video_seconds; keep one"
        );
        video.frames =
            crate::engine::video::snap_frames((seconds * video.fps as f64).round() as usize);
    }
    if let Some(value) = section.get("video_audio") {
        video.audio = parse_bool(SERVER_SECTION, "video_audio", value)?;
    }
    if let Some(value) = section.get("video_two_stage") {
        video.two_stage = parse_bool(SERVER_SECTION, "video_two_stage", value)?;
    }
    if let Some(value) = section.get("video_quality") {
        video.quality = value
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|q| *q <= 255)
            .ok_or_else(|| {
                anyhow!(
                    "invalid value for [{SERVER_SECTION}].video_quality: '{}' (expected the AV1 \
                     quantizer, 0 best to 255 smallest)",
                    value.trim()
                )
            })?;
    }
    Ok(video)
}

fn parse_audio_defaults(
    section: &HashMap<String, String>,
) -> Result<crate::engine::audio::AudioDefaults> {
    let mut audio = crate::engine::audio::AudioDefaults::default();
    let invalid = |key: &str, value: &str, what: &str| {
        anyhow!(
            "invalid value for [{SERVER_SECTION}].{key}: '{}' (expected {what})",
            value.trim()
        )
    };
    if let Some(value) = section.get("audio_voice") {
        audio.voice = Some(value.trim().to_string()).filter(|v| !v.is_empty());
    }
    if let Some(value) = section.get("audio_language") {
        audio.language = value.trim().to_ascii_lowercase();
        anyhow::ensure!(
            !audio.language.is_empty(),
            invalid(
                "audio_language",
                value,
                "a language the model names, or auto"
            )
        );
    }
    if let Some(value) = section.get("audio_format") {
        audio.format = crate::engine::audio::AudioFormat::parse(value).ok_or_else(|| {
            invalid(
                "audio_format",
                value,
                crate::engine::audio::AudioFormat::NAMES,
            )
        })?;
    }
    if let Some(value) = section.get("audio_temperature") {
        audio.temperature = value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|t| t.is_finite() && (0.0..=2.0).contains(t))
            .ok_or_else(|| invalid("audio_temperature", value, "a number from 0 to 2"))?;
    }
    if let Some(value) = section.get("audio_top_k") {
        audio.top_k = value
            .trim()
            .parse::<usize>()
            .ok()
            .filter(|k| *k > 0)
            .ok_or_else(|| invalid("audio_top_k", value, "a whole number of 1 or more"))?;
    }
    if let Some(value) = section.get("audio_repetition_penalty") {
        audio.repetition_penalty = value
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|p| p.is_finite() && *p >= 1.0 && *p <= 2.0)
            .ok_or_else(|| invalid("audio_repetition_penalty", value, "a number from 1 to 2"))?;
    }
    if let Some(value) = section.get("audio_max_seconds") {
        audio.max_seconds = value
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|s| s.is_finite() && *s > 0.0 && *s <= crate::engine::audio::MAX_SECONDS)
            .ok_or_else(|| {
                invalid(
                    "audio_max_seconds",
                    value,
                    &format!(
                        "seconds, above 0 and at most {}",
                        crate::engine::audio::MAX_SECONDS
                    ),
                )
            })?;
    }
    Ok(audio)
}

/// The `approval_mode` values an MCP section may carry — orangu's own
/// `McpApprovalMode` spellings, checked here so the console's editor
/// refuses what the client would refuse.
pub const MCP_APPROVAL_MODES: [&str; 4] = ["auto", "prompt", "writes", "deny"];

impl McpConfiguration {
    /// Refuses what the file could not hold or the client could not read:
    /// a section name that is empty, is one of the reserved sections,
    /// or would not survive the INI line it is written on; an empty
    /// endpoint; an approval mode orangu does not know.
    pub fn validate(&self) -> Result<()> {
        let name = self.name.trim();
        if name.is_empty() {
            bail!("an MCP server needs a name");
        }
        if [
            SERVER_SECTION,
            WEB_SECTION,
            KEYCLOAK_SECTION,
            PROMETHEUS_SECTION,
            WORKERS_SECTION,
        ]
        .contains(&name)
            || datasource::is_section(name)
        {
            bail!("'{name}' is the server's own section, not an MCP server");
        }
        if name.contains(['[', ']', '\n', '\r', '=', '#', ';']) {
            bail!("an MCP server's name cannot contain [ ] = # ; or a line break");
        }
        let endpoint = self.endpoint.trim();
        if endpoint.is_empty() {
            bail!("[{name}].endpoint must be set for an MCP server");
        }
        if endpoint.contains(['\n', '\r']) {
            bail!("[{name}].endpoint cannot contain a line break");
        }
        if !MCP_APPROVAL_MODES.contains(&self.approval_mode.as_str()) {
            bail!(
                "invalid [{name}].approval_mode '{}'; expected auto, prompt, writes, or deny",
                self.approval_mode
            );
        }
        Ok(())
    }

    /// The section as the file holds it: the header, the endpoint, and the
    /// two other keys only where they differ from their defaults — the
    /// same rule `--init` writes by.
    pub fn render_section(&self) -> String {
        let mut out = format!(
            "[{}]\nendpoint = {}\n",
            self.name.trim(),
            self.endpoint.trim()
        );
        if !self.enabled {
            out.push_str("enabled = no\n");
        }
        if self.approval_mode != "writes" {
            out.push_str(&format!("approval_mode = {}\n", self.approval_mode));
        }
        out
    }
}

/// Rewrites one MCP section of a configuration file in place — replaced
/// by `replacement`, or removed when that is `None` — and leaves every
/// other line as it was, comments included: the file is the operator's,
/// and the console's editor touches only the section it was asked about.
/// A section is its header line through the line before the next header
/// (or the end of the file); a section that is not there is appended.
/// Written to a temporary file beside the original and renamed over it,
/// so a crash mid-write leaves the file as it was.
pub fn rewrite_mcp_section(
    path: &Path,
    name: &str,
    replacement: Option<&McpConfiguration>,
) -> Result<()> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read configuration {}", path.display()))?;
    let is_header = |line: &str| {
        let line = line.trim();
        line.strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .map(|inner| inner.trim() == name)
            .unwrap_or(false)
    };
    let lines: Vec<&str> = contents.lines().collect();
    let start = lines.iter().position(|line| is_header(line));
    let end = start.map(|start| {
        lines[start + 1..]
            .iter()
            .position(|line| line.trim().starts_with('['))
            .map_or(lines.len(), |offset| start + 1 + offset)
    });
    let mut out = String::new();
    match (start, end) {
        (Some(start), Some(end)) => {
            for line in &lines[..start] {
                out.push_str(line);
                out.push('\n');
            }
            if let Some(mcp) = replacement {
                out.push_str(&mcp.render_section());
                // Keep the section's own trailing blank line, if it had one,
                // so the file keeps its spacing.
                if end < lines.len() && lines[end - 1].trim().is_empty() {
                    out.push('\n');
                }
            }
            for line in &lines[end..] {
                out.push_str(line);
                out.push('\n');
            }
        }
        _ => {
            out.push_str(&contents);
            if let Some(mcp) = replacement {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                if !out.is_empty() && !out.ends_with("\n\n") {
                    out.push('\n');
                }
                out.push_str(&mcp.render_section());
            }
        }
    }
    let temp = path.with_extension("conf.tmp");
    std::fs::write(&temp, &out).with_context(|| format!("failed to write {}", temp.display()))?;
    std::fs::rename(&temp, path)
        .with_context(|| format!("failed to replace {}", path.display()))?;
    Ok(())
}

/// The data source sections of `contents`, in its order, taken out of what is
/// left for MCP servers.
fn take_data_sources(
    contents: &str,
    sections: &mut HashMap<String, HashMap<String, String>>,
) -> Result<Vec<SourceSection>> {
    let headers = headers(contents).filter(|header| datasource::is_section(header));
    let mut out: Vec<SourceSection> = Vec::new();
    for header in headers {
        // The parser has merged the keys of a header that is there twice.
        let Some(values) = sections.remove(header) else {
            bail!("there are two [{header}] sections: give each its own name");
        };
        let section = SourceSection::parse(header, values)?;
        if out.iter().any(|other| other.name == section.name) {
            bail!("there are two [{}] sections", section.header());
        }
        out.push(section);
    }
    Ok(out)
}

/// Gives an `mcp` data source the endpoint of the server it names.
fn find_mcp_server(source: &mut SourceSection, servers: &[McpConfiguration]) -> Result<()> {
    let name = source.header();
    let SourceConfiguration::Mcp {
        server, endpoint, ..
    } = &mut source.configuration
    else {
        return Ok(());
    };
    let found = servers
        .iter()
        .find(|s| s.name == *server)
        .ok_or_else(|| anyhow!("[{name}].server: there is no MCP server section [{server}]"))?;
    if !found.enabled || found.approval_mode == "deny" {
        bail!("[{name}].server: [{server}] is not enabled, or its approval_mode is deny");
    }
    *endpoint = found.endpoint.clone();
    Ok(())
}

/// The MCP sections of a configuration file, as [`load_server_configuration`]
/// reads them — for the console to show what the file holds after an edit.
pub fn load_mcp_servers(path: &Path) -> Result<Vec<McpConfiguration>> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read configuration {}", path.display()))?;
    let mut sections = parse_ini_sections(&contents)?;
    sections.remove(SERVER_SECTION);
    sections.remove(WEB_SECTION);
    sections.remove(KEYCLOAK_SECTION);
    sections.remove(PROMETHEUS_SECTION);
    sections.remove(WORKERS_SECTION);
    sections.retain(|name, _| !datasource::is_section(name));
    parse_mcp_servers(&contents, sections)
}

/// The headers of `contents`, in its order.
fn headers(contents: &str) -> impl Iterator<Item = &str> {
    contents
        .lines()
        .filter_map(|line| Some(line.trim().strip_prefix('[')?.strip_suffix(']')?.trim()))
}

/// The MCP servers of `contents`, whose other sections are no longer in
/// `sections`.
fn parse_mcp_servers(
    contents: &str,
    sections: HashMap<String, HashMap<String, String>>,
) -> Result<Vec<McpConfiguration>> {
    // The parser has merged the keys of a header that is there twice.
    let mut seen = HashSet::new();
    for header in headers(contents).filter(|header| sections.contains_key(*header)) {
        if !seen.insert(header) {
            bail!("there are two [{header}] sections: give each MCP server its own name");
        }
    }
    let mut mcp_servers = sections
        .into_iter()
        .map(|(name, values)| parse_mcp_configuration(name, values))
        .collect::<Result<Vec<_>>>()?;
    mcp_servers.sort_by(|left, right| left.name.cmp(&right.name));
    check_mcp_servers(&mcp_servers)?;
    Ok(mcp_servers)
}

/// Refuses two MCP servers of one name or one endpoint.
pub fn check_mcp_servers(servers: &[McpConfiguration]) -> Result<()> {
    let place = |mcp: &McpConfiguration| mcp.endpoint.trim_end_matches('/').to_string();
    for (at, mcp) in servers.iter().enumerate() {
        for other in &servers[..at] {
            if other.name == mcp.name {
                bail!("two MCP servers named '{}'", mcp.name);
            }
            if place(other) == place(mcp) {
                bail!(
                    "[{}] and [{}] are the same MCP server: give each its own endpoint",
                    other.name,
                    mcp.name
                );
            }
        }
    }
    Ok(())
}

/// Why a stdio MCP server is refused: the server never starts processes for
/// its MCP inventory, and its API never starts them for a request.
pub const STDIO_MCP_UNSUPPORTED: &str =
    "stdio MCP servers are not supported by orangu-server; give an HTTP endpoint";

fn parse_mcp_configuration(
    name: String,
    values: HashMap<String, String>,
) -> Result<McpConfiguration> {
    if ["command", "args", "env", "cwd"]
        .iter()
        .any(|key| values.contains_key(*key))
    {
        bail!("[{name}]: {STDIO_MCP_UNSUPPORTED}");
    }
    let endpoint = values
        .get("endpoint")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| match datasource::intended_section(&name) {
            Some(header) => anyhow!(
                "[{name}] has no endpoint, so it is no MCP server; a data source is written \
                 [{header}]"
            ),
            None => anyhow!("[{name}].endpoint must be set for an MCP server"),
        })?;
    let enabled = values
        .get("enabled")
        .map(|value| parse_bool(&name, "enabled", value))
        .transpose()?
        .unwrap_or(true);
    let approval_mode = values
        .get("approval_mode")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "writes".to_string());
    Ok(McpConfiguration {
        name,
        endpoint,
        enabled,
        approval_mode,
    })
}

/// What [`with_draft_model`] makes of a configuration.
#[derive(Debug, PartialEq, Eq)]
pub enum DraftModelEdit {
    /// The configuration with `draft_model` added to its server section.
    Written(String),
    /// `draft_model` is already set, to this; it is left as it is.
    AlreadySet(String),
    /// The configured `model` (if any) is not the repo the drafter was paired
    /// with, so a draft model of that vocabulary would draft for the wrong
    /// model.
    OtherModel(Option<String>),
}

/// Whether `model`, a configured `[orangu-server].model`, names `repo`
/// (`<user>/<model>`): as a spec with or without its `:quant`, or as a file
/// in the Hugging Face hub cache's directory for it.
fn model_names_repo(model: &str, repo: &str) -> bool {
    let model = model.to_ascii_lowercase();
    let repo = repo.to_ascii_lowercase();
    model.split(':').next() == Some(repo.as_str())
        || model.contains(&format!("models--{}", repo.replace('/', "--")))
}

/// `contents`, a server configuration, with `draft_model = draft` added to
/// its `[orangu-server]` section — when that section's `model` is `repo` and
/// it sets no `draft_model` yet. Every other line is kept as written; the key
/// goes after the section's last setting.
pub fn with_draft_model(contents: &str, repo: &str, draft: &str) -> Result<DraftModelEdit> {
    let sections = parse_ini_sections(contents)?;
    let section = sections.get(SERVER_SECTION);
    let value = |key: &str| {
        section
            .and_then(|s| s.get(key))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    if let Some(set) = value("draft_model") {
        return Ok(DraftModelEdit::AlreadySet(set));
    }
    let model = value("model");
    if !model.as_deref().is_some_and(|m| model_names_repo(m, repo)) {
        return Ok(DraftModelEdit::OtherModel(model));
    }
    let lines: Vec<&str> = contents.split_inclusive('\n').collect();
    let mut in_server = false;
    let mut last_setting = None;
    for (i, raw) in lines.iter().enumerate() {
        let line = raw.trim();
        if let Some(name) = line.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
            in_server = name.trim() == SERVER_SECTION;
            if in_server {
                last_setting = Some(i);
            }
        } else if in_server && !line.is_empty() && !line.starts_with('#') && !line.starts_with(';')
        {
            last_setting = Some(i);
        }
    }
    let at = last_setting.expect("the section has a model, so it has a line") + 1;
    let mut out = String::with_capacity(contents.len() + draft.len() + 16);
    for (i, line) in lines.iter().enumerate() {
        if i == at {
            out.push_str(&format!("draft_model = {draft}\n"));
        }
        out.push_str(line);
        if i + 1 == at && !line.ends_with('\n') {
            out.push('\n');
        }
    }
    if at == lines.len() {
        out.push_str(&format!("draft_model = {draft}\n"));
    }
    Ok(DraftModelEdit::Written(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_mcp_servers_have_two_names_and_two_endpoints() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let load = |servers: &str| {
            let text = format!("[orangu-server]\nmodels = /m\n{servers}");
            std::fs::write(file.path(), text).unwrap();
            let read =
                load_server_configuration(file.path(), None, false).map(|conf| conf.mcp_servers);
            let console = load_mcp_servers(file.path());
            match (read, console) {
                (Ok(read), Ok(console)) => {
                    assert_eq!(read, console);
                    Ok(read.len())
                }
                (Err(read), Err(console)) => {
                    assert_eq!(read.to_string(), console.to_string());
                    Err(read.to_string())
                }
                (read, console) => panic!("{read:?} {console:?}"),
            }
        };
        let docs = "[docs]\nendpoint = http://localhost:1/mcp\n";
        assert_eq!(
            load(&format!(
                "{docs}[wiki]\nendpoint = http://localhost:2/mcp\n"
            )),
            Ok(2)
        );
        let name = load(&format!(
            "{docs}[ docs ]\nendpoint = http://localhost:2/mcp\n"
        ));
        assert!(name.unwrap_err().contains("two [docs] sections"));
        let place = load(&format!(
            "{docs}[wiki]\nendpoint = http://localhost:1/mcp/\n"
        ));
        assert!(
            place
                .unwrap_err()
                .contains("[docs] and [wiki] are the same")
        );
    }

    /// A data source section is this server's and no MCP server, wherever
    /// the MCP servers are read.
    #[test]
    fn data_source_sections_are_not_mcp_servers() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(
            &mut file,
            b"[orangu-server]\nmodels = /m\n[virtual:directory:docs]\nmodel = h.gguf\npath = /srv\n\
              [virtual:postgresql:main]\nmodel = t.gguf\nurl = postgresql://r@db/x\n\
              query = SELECT source, title, body FROM f($1, $2) WHERE a = 'b'\n\
              [docs]\nendpoint = http://localhost:1/mcp\n",
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.data_sources.len(), 2);
        assert_eq!(conf.data_sources[0].configuration.model(), "h.gguf");
        let SourceConfiguration::Postgresql { query, .. } = &conf.data_sources[1].configuration
        else {
            panic!("{:?}", conf.data_sources[1]);
        };
        assert!(query.ends_with("($1, $2) WHERE a = 'b'"), "{query}");
        assert_eq!(conf.mcp_servers.len(), 1);
        let mut servers = load_mcp_servers(file.path()).unwrap();
        assert_eq!(servers.len(), 1);
        for (name, free) in [
            ("virtual", false),
            ("virtual:mcp:docs", false),
            ("virtual:other", false),
            ("mcp", true),
        ] {
            servers[0].name = name.to_string();
            assert_eq!(servers[0].validate().is_ok(), free, "{name}");
        }
    }

    #[test]
    fn a_kind_has_as_many_sections_as_have_names() {
        let load = |sections: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            let text = format!("[orangu-server]\nmodels = /m\n{sections}");
            std::io::Write::write_all(&mut file, text.as_bytes()).unwrap();
            let conf = load_server_configuration(file.path(), None, false);
            assert!(conf.is_err() || load_mcp_servers(file.path()).unwrap().is_empty());
            conf.map(|conf| conf.data_sources)
                .map_err(|err| format!("{err:#}"))
        };
        let section = |name: &str| format!("[{name}]\nmodel = h.gguf\npath = /{name}\n");
        let three = ["z", "m", "a"].map(|name| section(&format!("virtual:directory:{name}")));
        let read = load(&three.concat()).unwrap();
        let names: Vec<_> = read.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["directory:z", "directory:m", "directory:a"]);
        let twice = load(&section("virtual:directory:a").repeat(2)).unwrap_err();
        assert!(
            twice.contains("two [virtual:directory:a] sections"),
            "{twice}"
        );
        let spaced = ["virtual:directory:a", "virtual:directory: a"]
            .map(section)
            .concat();
        let spaced = load(&spaced).unwrap_err();
        assert!(spaced.contains("two [virtual:directory:a]"), "{spaced}");
        let typo = load(&section("virtual:postgres:main")).unwrap_err();
        assert!(typo.contains("unknown data source 'postgres'"), "{typo}");
        for (bare, written) in [
            ("directory", "[virtual:directory:main]"),
            ("postgresql:b", "[virtual:postgresql:b]"),
        ] {
            let error = load(&section(bare)).unwrap_err();
            assert!(error.contains(written), "{error}");
        }
        let same = "[virtual:directory:a]\nmodel = a.gguf\npath = /srv\n\
                    [virtual:directory:b]\nmodel = b.gguf\npath = /srv/\n";
        let same = load(same).unwrap_err();
        assert!(
            same.contains("[virtual:directory:a] and [virtual:directory:b]"),
            "{same}"
        );
        assert!(same.contains("own path"), "{same}");
        let query = |name: &str| {
            format!(
                "[{name}]\nmodel = {name}.gguf\nurl = postgresql://r@db/x\nquery = SELECT '{name}'\n"
            )
        };
        let same = load(
            &["virtual:postgresql:a", "virtual:postgresql:b"]
                .map(query)
                .concat(),
        )
        .unwrap_err();
        assert!(same.contains("own database URL"), "{same}");
        let plain = query("virtual:postgresql:a").replace("r@db", "r:walnut@db");
        let plain = load(&plain).unwrap_err();
        assert!(plain.contains("[virtual:postgresql:a]"), "{plain}");
        assert!(plain.contains("orangu-server encrypt"), "{plain}");
        assert!(!plain.contains("walnut"), "{plain}");
    }

    #[test]
    fn an_mcp_source_takes_its_endpoint_from_the_server_it_names() {
        let load = |server: &str, section: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            let text = format!(
                "[orangu-server]\nmodels = /m\n[virtual:mcp:docs]\nmodel = h.gguf\nserver = {server}\n\
                 tool = find\n[docs]\nendpoint = http://localhost:1/mcp\n{section}"
            );
            std::io::Write::write_all(&mut file, text.as_bytes()).unwrap();
            load_server_configuration(file.path(), None, false).map_err(|err| format!("{err:#}"))
        };
        let conf = load("docs", "").unwrap();
        let SourceConfiguration::Mcp { endpoint, .. } = &conf.data_sources[0].configuration else {
            panic!("{:?}", conf.data_sources);
        };
        assert_eq!(endpoint, "http://localhost:1/mcp");
        assert_eq!(conf.mcp_servers.len(), 1);
        assert!(load("other", "").unwrap_err().contains("[other]"));
        assert!(load("docs", "enabled = no\n").is_err());
        assert!(load("docs", "approval_mode = deny\n").is_err());
    }

    #[test]
    fn an_mcp_source_has_a_name_and_a_server_of_its_own() {
        let load = |sources: [(&str, &str, &str); 2]| {
            let mut text = "[orangu-server]\nmodels = /m\n\
                            [docs]\nendpoint = http://localhost:1/mcp\n\
                            [wiki]\nendpoint = http://localhost:2/mcp\n"
                .to_string();
            for (name, server, tool) in sources {
                text.push_str(&format!(
                    "[virtual:mcp:{name}]\nmodel = {name}.gguf\nserver = {server}\ntool = {tool}\n"
                ));
            }
            let mut file = tempfile::NamedTempFile::new().unwrap();
            std::io::Write::write_all(&mut file, text.as_bytes()).unwrap();
            load_server_configuration(file.path(), None, false)
                .map(|conf| conf.data_sources.len())
                .map_err(|err| format!("{err:#}"))
        };
        assert_eq!(load([("a", "docs", "find"), ("b", "wiki", "find")]), Ok(2));
        let name = load([("a", "docs", "find"), ("a", "wiki", "find")]).unwrap_err();
        assert!(name.contains("two [virtual:mcp:a] sections"), "{name}");
        // Another tool of the same server.
        let error = load([("a", "docs", "find"), ("b", "docs", "list")]).unwrap_err();
        assert!(error.contains("own MCP server"), "{error}");
    }

    /// The server's own metrics listener and the metrics a virtual model
    /// reads are two things, and both may be there.
    #[test]
    fn a_metrics_source_stands_beside_the_metrics_listener() {
        let load = |sections: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            let text = format!("[orangu-server]\nmodels = /m\n{sections}");
            std::io::Write::write_all(&mut file, text.as_bytes()).unwrap();
            load_server_configuration(file.path(), None, false).map_err(|err| format!("{err:#}"))
        };
        let source = "model = ops.gguf\nurl = http://db1:9100/metrics\n";
        let both = format!("[prometheus]\nport = 8301\n[virtual:prometheus:db1]\n{source}");
        let conf = load(&both).unwrap();
        assert_eq!(conf.metrics, 8301);
        assert_eq!(conf.data_sources[0].name, "prometheus:db1");
        let mixed = load(&format!("[prometheus]\n{source}")).unwrap_err();
        assert!(mixed.contains("[virtual:prometheus:<name>]"), "{mixed}");
    }

    #[test]
    fn a_data_source_section_without_a_key_is_refused_by_name() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(
            &mut file,
            b"[orangu-server]\nmodels = /m\n[virtual:directory:docs]\nmodel = h.gguf\n",
        )
        .unwrap();
        let error = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            format!("{error:#}").contains("[virtual:directory:docs].path"),
            "{error:#}"
        );
    }
    use crate::engine::image::Variant;
    use std::io::Write;

    #[test]
    fn a_draft_model_is_written_after_the_server_sections_last_setting() {
        let conf = "# mine\n[orangu-server]\nmodels = ~/models\nmodel = unsloth/Qwen3-4B-GGUF:Q4_K_M\n\n# later\n[other]\nkey = 1\n";
        let DraftModelEdit::Written(out) = with_draft_model(
            conf,
            "unsloth/Qwen3-4B-GGUF",
            "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
        )
        .unwrap() else {
            panic!("not written");
        };
        assert_eq!(
            out,
            "# mine\n[orangu-server]\nmodels = ~/models\nmodel = unsloth/Qwen3-4B-GGUF:Q4_K_M\n\
             draft_model = unsloth/Qwen3-0.6B-GGUF:Q4_K_M\n\n# later\n[other]\nkey = 1\n"
        );
        let sections = parse_ini_sections(&out).unwrap();
        assert_eq!(
            sections[SERVER_SECTION]["draft_model"],
            "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
        );
        assert_eq!(sections["other"]["key"], "1");
    }

    #[test]
    fn a_draft_model_is_appended_to_a_file_without_a_final_newline() {
        let conf = "[orangu-server]\nmodels = m\nmodel = UNSLOTH/qwen3-4b-gguf";
        assert_eq!(
            with_draft_model(conf, "unsloth/Qwen3-4B-GGUF", "d/e:Q4").unwrap(),
            DraftModelEdit::Written(
                "[orangu-server]\nmodels = m\nmodel = UNSLOTH/qwen3-4b-gguf\ndraft_model = d/e:Q4\n"
                    .to_string()
            )
        );
    }

    #[test]
    fn a_draft_model_is_not_written_over_one_or_for_another_model() {
        let set = "[orangu-server]\nmodel = a/b\ndraft_model = x/y:Q8_0\n";
        assert_eq!(
            with_draft_model(set, "a/b", "c/d:Q4").unwrap(),
            DraftModelEdit::AlreadySet("x/y:Q8_0".to_string())
        );
        let other = "[orangu-server]\nmodel = a/other:Q4\n";
        assert_eq!(
            with_draft_model(other, "a/b", "c/d:Q4").unwrap(),
            DraftModelEdit::OtherModel(Some("a/other:Q4".to_string()))
        );
        assert_eq!(
            with_draft_model("[orangu-server]\nmodels = m\n", "a/b", "c/d:Q4").unwrap(),
            DraftModelEdit::OtherModel(None)
        );
        // A file in the hub cache's directory for the repo is the repo.
        let path = "[orangu-server]\nmodel = ~/.cache/huggingface/hub/models--a--b/snapshots/1/b-Q4_K_M.gguf\n";
        assert!(matches!(
            with_draft_model(path, "a/b", "c/d:Q4").unwrap(),
            DraftModelEdit::Written(_)
        ));
    }
    #[test]
    fn loads_models_directory_with_defaults() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.models, PathBuf::from("/srv/models"));
        assert_eq!(conf.host, "all");
        assert_eq!(conf.port, 8100);
        assert_eq!(conf.slots, 4);
        assert_eq!(conf.queue_limit, DEFAULT_QUEUE_LIMIT);
        assert_eq!(conf.web, 0);
        assert_eq!(conf.model, None);
        assert_eq!(conf.backend, BackendPreference::Auto);
        assert_eq!(conf.role, Role::All);
        // All on by default.
        assert!(conf.reexec);
        assert!(conf.delete);
        assert!(conf.download);
        // And the terminal, as it always was.
        assert_eq!(conf.log, LogTarget::Console);
    }

    /// `log_type = file` sends the server's output to `log_path`; the loader
    /// stores the resolved file so a `~` or a relative path is settled
    /// before a daemon moves to `/`. The console needs no path and ignores
    /// one it is given, so a config can keep a path written down while
    /// switched back.
    #[test]
    fn loads_the_log_keys() {
        let load = |lines: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{lines}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        // Spelled from the current directory so the path is absolute on
        // every platform — a bare `/var/...` has no drive on Windows.
        let log_path = std::env::current_dir()
            .unwrap()
            .join("var")
            .join("orangu-server.log");
        assert_eq!(
            load(&format!(
                "log_type = file\nlog_path = {}\n",
                log_path.display()
            ))
            .unwrap()
            .log,
            LogTarget::File(log_path.clone())
        );
        assert_eq!(
            load(&format!(
                "log_type = console\nlog_path = {}\n",
                log_path.display()
            ))
            .unwrap()
            .log,
            LogTarget::Console
        );

        // A file with no path named is `orangu-server.log` where the server
        // was started; a type that is neither is an error rather than a
        // silent console.
        assert_eq!(
            load("log_type = file\n").unwrap().log,
            LogTarget::File(std::env::current_dir().unwrap().join("orangu-server.log"))
        );
        let err = load("log_type = syslog\n").unwrap_err().to_string();
        assert!(err.contains("[orangu-server].log_type"), "{err}");
        assert!(err.contains("console or file"), "{err}");
    }

    /// A bundle has no config file to have asked for a file log, and is run
    /// by hand: it logs to the console.
    #[test]
    fn a_bundle_logs_to_the_console() {
        assert_eq!(
            bundled_configuration(PathBuf::new(), Role::All, &BundledListen::default()).log,
            LogTarget::Console
        );
    }

    /// No `[prometheus]` section means disabled.
    #[test]
    fn no_prometheus_section_means_disabled() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.metrics, 0);
    }

    #[test]
    fn reads_the_metrics_port_from_its_own_section() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[prometheus]\nport = 8300\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.metrics, 8300);
    }

    /// Having a `[prometheus]` section is what turns the listener on — a bare
    /// section with no `port` key still takes the default port, the same way
    /// a bare `[web]` section does.
    #[test]
    fn a_bare_prometheus_section_enables_the_listener_on_the_default_port() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[prometheus]\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.metrics, default_prometheus_port());
    }

    #[test]
    fn rejects_a_non_numeric_prometheus_port() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[prometheus]\nport = not-a-port\n"
        )
        .unwrap();
        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            err.to_string()
                .contains("invalid value for [prometheus].port"),
            "{err:#}"
        );
    }

    #[test]
    fn the_metrics_listener_inherits_the_api_host_when_it_names_none() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 192.168.1.10\n\n[prometheus]\nport = 8300\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.metrics_host, "192.168.1.10");
        assert!(!conf.metrics_host_explicit);
    }

    #[test]
    fn the_metrics_listener_can_bind_a_different_host_than_the_api() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = all\n\n[prometheus]\nport = 8300\nhost = 127.0.0.1\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.host, "all");
        assert_eq!(conf.metrics_host, "127.0.0.1");
        assert!(conf.metrics_host_explicit);
    }

    #[test]
    fn no_workers_section_means_no_workers() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.workers, None);
    }

    /// A bare `[workers]` section takes the default port, the API's host,
    /// and an empty list — and is not mistaken for an MCP server.
    #[test]
    fn a_bare_workers_section_takes_the_defaults() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 192.168.1.10\n\n[workers]\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        let workers = conf.workers.unwrap();
        assert_eq!(workers.host, "192.168.1.10");
        assert_eq!(workers.port, default_workers_port());
        assert_eq!(workers.name, None);
        assert_eq!(workers.release, default_workers_release());
        assert!(conf.mcp_servers.is_empty());
    }

    fn workers_section(body: &str) -> Result<Option<WorkersConfiguration>> {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nport = 8100\n\n[workers]\n{body}"
        )
        .unwrap();
        load_server_configuration(file.path(), None, false).map(|conf| conf.workers)
    }

    #[test]
    fn the_workers_tuning_keys_have_defaults() {
        let workers = workers_section("").unwrap().unwrap();
        assert_eq!(workers.secret, None);
        assert_eq!(
            workers.activations,
            crate::workers::protocol::ActivationFormat::F16
        );
        assert_eq!(workers.timeout, default_workers_timeout());
        assert_eq!(workers.connect_timeout, default_workers_connect_timeout());
        assert_eq!(workers.local_layers, LocalLayers::Auto);
        // A blank secret is no secret.
        assert_eq!(
            workers_section("secret =  \n").unwrap().unwrap().secret,
            None
        );
    }

    #[test]
    fn the_workers_tuning_keys_are_read() {
        let workers = workers_section(
            "secret = s3cret\nactivations = Q8_0\ntimeout = 120\nconnect_timeout = 3\n\
             local_layers = 0\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(workers.secret.as_deref(), Some("s3cret"));
        assert_eq!(
            workers.activations,
            crate::workers::protocol::ActivationFormat::Q8_0
        );
        assert_eq!(workers.timeout, std::time::Duration::from_secs(120));
        assert_eq!(workers.connect_timeout, std::time::Duration::from_secs(3));
        assert_eq!(workers.local_layers, LocalLayers::Count(0));
        assert_eq!(
            workers_section("local_layers = auto\n")
                .unwrap()
                .unwrap()
                .local_layers,
            LocalLayers::Auto
        );
    }

    #[test]
    fn the_workers_advertise_host_is_optional() {
        assert_eq!(workers_section("").unwrap().unwrap().advertise_host, None);
        assert_eq!(
            workers_section("advertise_host = \n")
                .unwrap()
                .unwrap()
                .advertise_host,
            None
        );
        assert_eq!(
            workers_section("advertise_host = metrics.internal\n")
                .unwrap()
                .unwrap()
                .advertise_host,
            Some("metrics.internal".to_string())
        );
    }

    #[test]
    fn the_workers_tls_keys_are_read_in_pairs() {
        let workers = workers_section("").unwrap().unwrap();
        assert_eq!((workers.tls, workers.tls_ca), (None, None));
        let workers = workers_section("tls_cert = /c.pem\ntls_key = /k.pem\ntls_ca = /ca.pem\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            workers.tls,
            Some((PathBuf::from("/c.pem"), PathBuf::from("/k.pem")))
        );
        assert_eq!(workers.tls_ca, Some(PathBuf::from("/ca.pem")));
        for half in ["tls_cert = /c.pem\n", "tls_key = /k.pem\n"] {
            let err = workers_section(half).unwrap_err();
            assert!(err.to_string().contains("both are needed"), "{err:#}");
        }
    }

    #[test]
    fn rejects_bad_workers_tuning_values() {
        for (body, key) in [
            ("activations = bf16\n", "activations"),
            ("timeout = 0\n", "timeout"),
            ("timeout = soon\n", "timeout"),
            ("connect_timeout = -1\n", "connect_timeout"),
            ("local_layers = some\n", "local_layers"),
        ] {
            let err = workers_section(body).unwrap_err();
            assert!(
                err.to_string().contains(&format!("[workers].{key}")),
                "{body}: {err:#}"
            );
        }
    }

    /// The worker lists, `decode` and `offload` are refused, saying what
    /// takes their place.
    #[test]
    fn the_old_worker_lists_are_refused_for_the_channel() {
        for key in ["workers", "standby"] {
            let err = workers_section(&format!("{key} = a:8400\n")).unwrap_err();
            assert!(err.to_string().contains("[workers].name"), "{key}: {err:#}");
        }
        for key in ["decode", "offload"] {
            let err = workers_section(&format!("{key} = auto\n")).unwrap_err();
            assert!(
                err.to_string()
                    .contains(&format!("[workers].{key} is not a setting")),
                "{key}: {err:#}"
            );
        }
    }

    #[test]
    fn the_scan_key_is_read() {
        let workers = workers_section("").unwrap().unwrap();
        assert_eq!(workers.scan, std::time::Duration::from_secs(600));
        let workers = workers_section("scan = 60\n").unwrap().unwrap();
        assert_eq!(workers.scan, std::time::Duration::from_secs(60));
        for bad in ["scan = 0\n", "scan = off\n"] {
            let err = workers_section(bad).unwrap_err();
            assert!(err.to_string().contains("[workers].scan"), "{err:#}");
        }
    }

    #[test]
    fn the_channel_and_release_keys_are_read() {
        let workers = workers_section("name = lab\nrelease = 30\n")
            .unwrap()
            .unwrap();
        assert_eq!(workers.name.as_deref(), Some("lab"));
        assert_eq!(workers.release, std::time::Duration::from_secs(30));
        assert_eq!(workers_section("name =  \n").unwrap().unwrap().name, None);
        let workers = workers_section("network = 192.168.1.0/24, 10.0.0.0/22\n")
            .unwrap()
            .unwrap();
        assert_eq!(
            workers.network,
            [
                (std::net::Ipv4Addr::new(192, 168, 1, 0), 24),
                (std::net::Ipv4Addr::new(10, 0, 0, 0), 22)
            ]
        );
        assert!(workers_section("").unwrap().unwrap().network.is_empty());
        let err = workers_section("network = 10.0.0.0/8\n").unwrap_err();
        assert!(err.to_string().contains("[workers].network"), "{err:#}");
        assert!(workers_section("release = soon\n").is_err());
    }

    /// `head` is `auto` (the default), `top` or `last`.
    #[test]
    fn the_head_key_reads_and_is_checked() {
        assert_eq!(workers_section("").unwrap().unwrap().head, HeadOn::Auto);
        assert_eq!(
            workers_section("head = Last\n").unwrap().unwrap().head,
            HeadOn::Last
        );
        assert_eq!(
            workers_section("head = top\n").unwrap().unwrap().head,
            HeadOn::Top
        );
        let err = workers_section("head = middle\n").unwrap_err();
        assert!(err.to_string().contains("head"), "{err:#}");
    }

    /// `shares` is `decode` (the default), `prompt` or `memory`.
    #[test]
    fn the_shares_key_reads_and_is_checked() {
        assert_eq!(workers_section("").unwrap().unwrap().shares, Shares::Decode);
        assert_eq!(
            workers_section("shares = Prompt\n")
                .unwrap()
                .unwrap()
                .shares,
            Shares::Prompt
        );
        assert_eq!(
            workers_section("shares = memory\n")
                .unwrap()
                .unwrap()
                .shares,
            Shares::Memory
        );
        let err = workers_section("shares = speed\n").unwrap_err();
        assert!(err.to_string().contains("shares"), "{err:#}");
    }

    /// `download` is `full` or `range`.
    #[test]
    fn the_download_key_reads_and_is_checked() {
        assert!(!workers_section("").unwrap().unwrap().download_range);
        assert!(
            !workers_section("download = full\n")
                .unwrap()
                .unwrap()
                .download_range
        );
        assert!(
            workers_section("download = Range\n")
                .unwrap()
                .unwrap()
                .download_range
        );
        let err = workers_section("download = some\n").unwrap_err();
        assert!(err.to_string().contains("full or range"), "{err:#}");
    }

    #[test]
    fn rejects_a_non_numeric_workers_port() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[workers]\nport = nope\n"
        )
        .unwrap();
        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            err.to_string().contains("invalid value for [workers].port"),
            "{err:#}"
        );
    }

    /// The whole promise of a bundle: no config file, and it still comes up
    /// somewhere reachable — on the loopback interface only, and with the
    /// web console on.
    #[test]
    fn a_bundle_needs_no_config_file_to_know_where_to_listen() {
        let conf = bundled_configuration(
            PathBuf::from("/srv/models"),
            Role::Code,
            &BundledListen::default(),
        );

        assert_eq!(conf.host, "127.0.0.1");
        assert_eq!(conf.port, 8100);
        assert_eq!(conf.web_host, "127.0.0.1");
        assert_eq!(conf.web, 8200);
        // Not the wildcard: a binary somebody downloaded and ran should not
        // put itself on every interface of a network it knows nothing about.
        assert_eq!(resolve_bind_host(&conf.host), "127.0.0.1");
        assert_eq!(resolve_bind_host(&conf.web_host), "127.0.0.1");
    }

    /// The role a bundle was built with is the role it serves in, and it
    /// carries through to the settings a role decides.
    #[test]
    fn a_bundles_role_decides_its_slot_count_like_any_other() {
        assert_eq!(
            bundled_configuration(PathBuf::new(), Role::Embedding, &BundledListen::default()).slots,
            Role::Embedding.default_slots()
        );
        let conf = bundled_configuration(PathBuf::new(), Role::Review, &BundledListen::default());
        assert_eq!(conf.role, Role::Review);
        assert_eq!(conf.role_key, Some(Role::Review));
        assert_eq!(conf.slots, Role::Review.default_slots());
        // The embedded model is not a spec to resolve against `models`, so
        // `--daemon` must not find one here and go looking for it.
        assert_eq!(conf.model, None);
    }

    /// `image_size` is `WIDTHxHEIGHT` or one side for a square. Any side
    /// from 16 to 16384 is a size — the standard ones (1920x1080, 1366x768)
    /// are not multiples of the model's unit, and are drawn rounded up and
    /// cropped back; anything else is refused at startup.
    #[test]
    fn image_size_parses_pairs_and_squares() {
        assert_eq!(parse_image_size("1024x768"), Some((1024, 768)));
        assert_eq!(parse_image_size(" 512 X 512 "), Some((512, 512)));
        assert_eq!(parse_image_size("640*400"), Some((640, 400)));
        assert_eq!(parse_image_size("768"), Some((768, 768)));
        assert_eq!(parse_image_size("1000x1000"), Some((1000, 1000)));
        assert_eq!(parse_image_size("1920x1080"), Some((1920, 1080)));
        assert_eq!(parse_image_size("3840x2160"), Some((3840, 2160)));
        assert_eq!(parse_image_size("1366x768"), Some((1366, 768)));
        assert_eq!(parse_image_size("16x16384"), Some((16, 16384)));
        assert_eq!(parse_image_size("8"), None);
        assert_eq!(parse_image_size("15x1080"), None);
        assert_eq!(parse_image_size("16385x16"), None);
        assert_eq!(parse_image_size("99999999999999999999x2"), None);
        assert_eq!(parse_image_size("0x0"), None);
        assert_eq!(parse_image_size("-1x5"), None);
        assert_eq!(parse_image_size("wide"), None);
    }

    /// The video size keeps its own check: multiples of 32.
    #[test]
    fn video_size_still_wants_multiples_of_thirty_two() {
        assert_eq!(parse_video_size("1280x704"), Some((1280, 704)));
        assert_eq!(parse_video_size("1920x1080"), None);
        assert_eq!(parse_video_size("16x16"), None);
    }

    #[test]
    fn image_defaults_are_read_and_checked() {
        let mut section = HashMap::new();
        section.insert("image_size".to_string(), "512x256".to_string());
        section.insert("image_steps".to_string(), "20".to_string());
        section.insert("image_cfg_scale".to_string(), "1".to_string());
        section.insert("image_negative_prompt".to_string(), "blurry".to_string());
        section.insert("image_strength".to_string(), "0.8".to_string());
        section.insert("image_seed".to_string(), "42".to_string());
        section.insert("image_format".to_string(), "webp".to_string());
        let image = parse_image_defaults(&section).unwrap();
        assert_eq!((image.width, image.height), (512, 256));
        assert_eq!(image.steps, 20);
        assert_eq!(image.cfg_scale, 1.0);
        assert_eq!(image.negative_prompt, "blurry");
        assert_eq!(image.strength, 0.8);
        assert_eq!(image.seed, Some(42));
        assert_eq!(image.format, crate::engine::image::ImageFormat::Webp);

        let defaults = parse_image_defaults(&HashMap::new()).unwrap();
        assert_eq!((defaults.width, defaults.height), (1024, 1024));
        assert_eq!(defaults.steps, 50);
        assert_eq!(defaults.seed, None);

        for (key, value) in [
            ("image_steps", "0"),
            ("image_cfg_scale", "-1"),
            ("image_strength", "2"),
            ("image_seed", "-1"),
            ("image_size", "8x8"),
            ("image_format", "bmp"),
        ] {
            let mut section = HashMap::new();
            section.insert(key.to_string(), value.to_string());
            let err = parse_image_defaults(&section).unwrap_err().to_string();
            assert!(err.contains(key), "{key}: {err}");
        }

        // A standard size off the 16-pixel unit is a size now.
        let mut section = HashMap::new();
        section.insert("image_size".to_string(), "1920x1080".to_string());
        let image = parse_image_defaults(&section).unwrap();
        assert_eq!((image.width, image.height), (1920, 1080));

        // An empty seed is no seed: a picture draws its own.
        let mut section = HashMap::new();
        section.insert("image_seed".to_string(), String::new());
        assert_eq!(parse_image_defaults(&section).unwrap().seed, None);
    }

    /// A hand-edited `.ini` gets every spelling of a switch a person might
    /// reasonably write, not only the two Rust's `bool` parser accepts.
    #[test]
    fn parses_every_reexec_spelling() {
        for (value, expected) in [
            ("yes", true),
            ("YES", true),
            ("true", true),
            ("on", true),
            ("1", true),
            ("no", false),
            ("No", false),
            ("false", false),
            ("off", false),
            ("0", false),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\nreexec = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.reexec, expected, "reexec = {value}");
        }
    }

    /// The editor rewrites one section and nothing else: comments, spacing
    /// and the other sections come through untouched; a missing section is
    /// appended; removal takes the section and its trailing blank line.
    #[test]
    fn an_mcp_section_is_rewritten_in_place_and_nothing_else_moves() {
        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(
            file.path(),
            "# my server\n[orangu-server]\nmodels = /srv/models\n\n[docs]\nendpoint = http://a/\n\
             enabled = no\n\n[web]\nport = 8101 # console\n",
        )
        .unwrap();
        let docs = McpConfiguration {
            name: "docs".into(),
            endpoint: "http://b/".into(),
            enabled: true,
            approval_mode: "deny".into(),
        };
        rewrite_mcp_section(file.path(), "docs", Some(&docs)).unwrap();
        assert_eq!(
            std::fs::read_to_string(file.path()).unwrap(),
            "# my server\n[orangu-server]\nmodels = /srv/models\n\n[docs]\nendpoint = http://b/\n\
             approval_mode = deny\n\n[web]\nport = 8101 # console\n"
        );
        let tools = McpConfiguration {
            name: "tools".into(),
            endpoint: "http://c/".into(),
            enabled: false,
            approval_mode: "writes".into(),
        };
        rewrite_mcp_section(file.path(), "tools", Some(&tools)).unwrap();
        assert!(std::fs::read_to_string(file.path()).unwrap().ends_with(
            "[web]\nport = 8101 # console\n\n[tools]\nendpoint = http://c/\nenabled = no\n"
        ));
        rewrite_mcp_section(file.path(), "docs", None).unwrap();
        let after = std::fs::read_to_string(file.path()).unwrap();
        assert!(!after.contains("[docs]"));
        assert!(after.contains("[orangu-server]\nmodels = /srv/models\n\n[web]\n"));
        let servers = load_mcp_servers(file.path()).unwrap();
        assert_eq!(servers.len(), 1);
        assert_eq!(servers[0].name, "tools");
        assert!(!servers[0].enabled);

        let bad = McpConfiguration {
            name: "web".into(),
            ..docs.clone()
        };
        assert!(bad.validate().is_err());
        let bad = McpConfiguration {
            approval_mode: "maybe".into(),
            ..docs.clone()
        };
        assert!(bad.validate().is_err());
        assert!(docs.validate().is_ok());

        std::fs::write(file.path(), "[fs]\ncommand = npx\nargs = -y server\n").unwrap();
        let error = load_mcp_servers(file.path()).unwrap_err().to_string();
        assert!(error.contains("[fs]: stdio MCP servers are not supported"));
    }

    /// `image_lora` absent or `auto` serves the adapter found under the
    /// models directory, `none` the base model, anything else that file;
    /// and under a Lightning adapter the steps and guidance left unset
    /// follow it — an explicit key is kept as written.
    #[test]
    fn image_lora_defaults_to_auto_and_the_adapter_sets_the_schedule() {
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false).unwrap()
        };
        let eight = Path::new("/srv/models/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors");

        let conf = load("");
        assert_eq!(conf.image_lora, ImageLora::Auto);
        assert!(!conf.image_steps_set && !conf.image_cfg_scale_set);
        let under = conf.image_defaults_under(Variant::QwenImage, Some(eight), false);
        assert_eq!((under.steps, under.cfg_scale), (8, 1.0));
        let base = conf.image_defaults_under(Variant::QwenImage, None, false);
        assert_eq!((base.steps, base.cfg_scale), (50, 4.0));
        let other = conf.image_defaults_under(
            Variant::QwenImage,
            Some(Path::new("/srv/models/style.safetensors")),
            false,
        );
        assert_eq!((other.steps, other.cfg_scale), (50, 4.0));

        assert_eq!(load("image_lora = none").image_lora, ImageLora::None);
        assert_eq!(load("").text_lora, None);
        assert_eq!(load("text_lora = none").text_lora, None);
        assert_eq!(
            load("text_lora = lora/mine").text_lora.as_deref(),
            Some("lora/mine")
        );
        assert_eq!(load("image_lora = auto").image_lora, ImageLora::Auto);
        assert_eq!(
            load("image_lora = lora/style.safetensors").image_lora,
            ImageLora::Spec("lora/style.safetensors".to_string())
        );

        let conf = load("image_steps = 4\nimage_cfg_scale = 2");
        assert!(conf.image_steps_set && conf.image_cfg_scale_set);
        let under = conf.image_defaults_under(Variant::QwenImage, Some(eight), false);
        assert_eq!((under.steps, under.cfg_scale), (4, 2.0));
        let v21 = conf.image_defaults_under(Variant::QwenImage21, None, false);
        assert_eq!((v21.steps, v21.cfg_scale), (4, 2.0));
    }

    /// `image_weights` defaults to `auto`, takes `int8` and `file`, and
    /// refuses anything else at startup.
    #[test]
    fn image_weights_parses_its_three_values() {
        use crate::engine::image::transformer21::ImageWeights;
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert_eq!(load("").unwrap().image_weights, ImageWeights::Auto);
        assert_eq!(
            load("image_weights = int8").unwrap().image_weights,
            ImageWeights::Int8
        );
        assert_eq!(
            load("image_weights = File").unwrap().image_weights,
            ImageWeights::File
        );
        assert!(load("image_weights = q4").is_err());
    }

    /// `prefix_warmup` defaults to on and takes the usual booleans.
    #[test]
    fn prefix_warmup_defaults_on() {
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert!(load("").unwrap().prefix_warmup);
        assert!(!load("prefix_warmup = off").unwrap().prefix_warmup);
        assert!(load("prefix_warmup = maybe").is_err());
    }

    /// `fetch_private` defaults to off and takes the usual booleans.
    #[test]
    fn fetch_private_defaults_off() {
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert!(!load("").unwrap().fetch_private);
        assert!(load("fetch_private = on").unwrap().fetch_private);
        assert!(load("fetch_private = maybe").is_err());
    }

    /// `prompt_weights` defaults to `auto`, takes `copy` and `file`, and
    /// refuses anything else at startup.
    #[test]
    fn prompt_weights_parses_its_three_values() {
        use crate::engine::prompt_weights::PromptWeights;
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert_eq!(load("").unwrap().prompt_weights, PromptWeights::Auto);
        assert_eq!(
            load("prompt_weights = COPY").unwrap().prompt_weights,
            PromptWeights::Copy
        );
        assert_eq!(
            load("prompt_weights = file").unwrap().prompt_weights,
            PromptWeights::File
        );
        assert!(load("prompt_weights = q4").is_err());
        assert!(load("prompt_weights = int8").is_err());
    }

    /// `image_cache` defaults to `easy`, takes a threshold after it, and
    /// `off`.
    #[test]
    fn image_cache_parses() {
        use crate::engine::image::stepcache::ImageCache;
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert_eq!(
            load("").unwrap().image_cache,
            ImageCache::Easy(ImageCache::EASY)
        );
        assert_eq!(
            load("image_cache = off").unwrap().image_cache,
            ImageCache::Off
        );
        assert_eq!(
            load("image_cache = easy:0.1").unwrap().image_cache,
            ImageCache::Easy(0.1)
        );
        assert!(load("image_cache = fast").is_err());
    }

    /// `image_reference_size` is `source` by default, `output`, or an area
    /// cap.
    #[test]
    fn image_reference_size_parses() {
        let load = |keys: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{keys}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        use crate::engine::image::ReferenceCap;
        assert_eq!(load("").unwrap().image_reference, ReferenceCap::Source);
        assert_eq!(
            load("image_reference_size = Output")
                .unwrap()
                .image_reference,
            ReferenceCap::Output
        );
        assert_eq!(
            load("image_reference_size = 512x512")
                .unwrap()
                .image_reference,
            ReferenceCap::Area(512 * 512)
        );
        assert!(load("image_reference_size = big").is_err());
    }

    /// Qwen-Image 2.1's own settings — forty steps, no guidance, eight for
    /// the Turbo checkpoint — are what it gets when the config leaves them
    /// out.
    #[test]
    fn qwen_image_2_1_defaults_to_its_release_settings() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        let d = conf.image_defaults_under(Variant::QwenImage21, None, false);
        assert_eq!((d.steps, d.cfg_scale), (40, 1.0));
        assert_eq!((d.width, d.height), (1024, 1024));
        let turbo = conf.image_defaults_under(Variant::QwenImage21, None, true);
        assert_eq!((turbo.steps, turbo.cfg_scale), (8, 1.0));
    }

    /// NPU precompilation is on unless it is turned off, and a start with
    /// no opinion about it gets the default rather than nothing.
    ///
    /// This default has moved twice: off when the device was first measured
    /// against a real prompt rather than a sixteen-token one, and back on
    /// once the calibration and the per-channel smoothing made a real
    /// prompt come back with a real answer — see [`default_npu_precompile`].
    /// `prefill_backend` is `auto` unless the file says `cpu` or `device`;
    /// anything else stops the server at the file.
    #[test]
    fn prefill_backend_is_auto_unless_the_file_names_one() {
        use crate::engine::prefill_backend::PrefillBackend;
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.prefill_backend, PrefillBackend::Auto);
        for (value, expected) in [
            ("cpu", PrefillBackend::Cpu),
            ("device", PrefillBackend::Device),
            ("CPU", PrefillBackend::Cpu),
            ("auto", PrefillBackend::Auto),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\nprefill_backend = {value}\n"
            )
            .unwrap();
            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.prefill_backend, expected, "prefill_backend = {value}");
        }
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nprefill_backend = gpu\n"
        )
        .unwrap();
        assert!(load_server_configuration(file.path(), None, false).is_err());
    }

    #[test]
    fn npu_precompile_defaults_on_and_can_be_turned_off() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert!(conf.npu_precompile, "unset should mean on");

        for (value, expected) in [("off", false), ("no", false), ("on", true), ("1", true)] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\nnpu_precompile = {value}\n"
            )
            .unwrap();
            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.npu_precompile, expected, "npu_precompile = {value}");
        }
    }

    /// A misspelling is an error rather than a silent "off" — the same
    /// reason `reexec` refuses one.
    #[test]
    fn rejects_an_invalid_npu_precompile_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nnpu_precompile = sometimes\n"
        )
        .unwrap();
        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(err.to_string().contains("npu_precompile"), "{err}");
        assert!(err.to_string().contains("sometimes"), "{err}");
    }

    /// A misspelling must not quietly read as "off" — that would silently
    /// take away a button the config was trying to keep.
    #[test]
    fn rejects_an_invalid_reexec_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\nreexec = maybe\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(err.to_string().contains("[web].reexec"), "{err}");
        assert!(err.to_string().contains("maybe"), "{err}");
    }

    /// Having a `[web]` section is what turns the console on — so one that
    /// names nothing at all still gets a working port.
    #[test]
    fn a_bare_web_section_enables_the_console_on_the_default_port() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n\n[web]\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web, default_web_port());
        assert!(conf.reexec);
        assert!(conf.delete);
        assert!(conf.download);
    }

    #[test]
    fn parses_every_delete_spelling() {
        for (value, expected) in [
            ("yes", true),
            ("true", true),
            ("on", true),
            ("1", true),
            ("no", false),
            ("NO", false),
            ("false", false),
            ("off", false),
            ("0", false),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\ndelete = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.delete, expected, "delete = {value}");
        }
    }

    /// The two console switches are independent: a deployment may well want
    /// a model switch allowed while the models directory stays read-only.
    #[test]
    fn delete_and_reexec_are_set_independently() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\nreexec = yes\ndelete = no\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert!(conf.reexec);
        assert!(!conf.delete);
    }

    #[test]
    fn parses_every_download_spelling() {
        for (value, expected) in [
            ("yes", true),
            ("true", true),
            ("on", true),
            ("1", true),
            ("no", false),
            ("NO", false),
            ("false", false),
            ("off", false),
            ("0", false),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\ndownload = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.download, expected, "download = {value}");
        }
    }

    /// Like `delete`, turning downloads off leaves the other switches alone.
    #[test]
    fn download_is_set_independently() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\ndownload = no\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert!(!conf.download);
        assert!(conf.reexec);
        assert!(conf.delete);
    }

    #[test]
    fn rejects_an_invalid_download_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\ndownload = later\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(err.to_string().contains("[web].download"), "{err}");
    }

    #[test]
    fn rejects_an_invalid_delete_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\ndelete = sometimes\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(err.to_string().contains("[web].delete"), "{err}");
    }

    /// No `[web]` section means no console and no second listener — which is
    /// what `--init` writes when it is declined.
    #[test]
    fn no_web_section_means_no_console() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web, 0);
    }

    /// The console inherits the API's address unless it says otherwise, so
    /// the ordinary config names one host and both listeners use it.
    #[test]
    fn the_web_console_inherits_the_api_host_when_it_names_none() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 192.168.1.10\n\n[web]\nport = 8101\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web_host, "192.168.1.10");
        assert_eq!(conf.host, conf.web_host);
    }

    /// Other machines reach the console only behind a password — its own, or
    /// the API's key when it has none — or when the config says it needs none.
    #[test]
    fn a_public_console_needs_a_password_or_an_explicit_yes() {
        let load = |server: &str, web: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\n{server}\n[web]\n{web}"
            )
            .unwrap();
            load_server_configuration(file.path(), None, false)
        };

        let conf = load("", "password =").unwrap();
        assert_eq!(conf.web_password(), None);
        assert!(!conf.web_may_be_public());

        let conf = load("api_key = key\n", "").unwrap();
        assert_eq!(conf.web_password(), Some("key"));
        assert!(conf.web_may_be_public());

        let conf = load("api_key = key\n", "password = own").unwrap();
        assert_eq!(conf.web_password(), Some("own"));

        let conf = load("", "allow_open = yes").unwrap();
        assert_eq!(conf.web_password(), None);
        assert!(conf.web_may_be_public());
        assert!(load("", "allow_open = perhaps").is_err());
    }

    #[test]
    fn keycloak_opens_the_console_and_shuts_out_the_api_key() {
        let load = |web: &str, keycloak: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\napi_key = key\n[web]\n{web}\n\
                 [keycloak]\n{keycloak}"
            )
            .unwrap();
            load_server_configuration(file.path(), None, false)
        };
        const BASE: &str = "realm = orangu\nclient_id = console\n";

        let conf = load("", &format!("url = https://sso.example.com/\n{BASE}")).unwrap();
        assert!(conf.web_may_be_public());
        assert_eq!(conf.web_password(), None);
        assert!(conf.mcp_servers.is_empty());
        let keycloak = conf.web_access.keycloak.unwrap();
        assert_eq!(keycloak.issuer(), "https://sso.example.com/realms/orangu");
        assert_eq!((keycloak.role, keycloak.admin_role), (None, None));

        let conf = load(
            "password = own",
            &format!(
                "url = http://127.0.0.1:8080/auth\n{BASE}role = user\nadmin_role = boss\n\
                 console_url = https://Console.example.com:8443/"
            ),
        )
        .unwrap();
        assert_eq!(conf.web_password(), Some("own"));
        let keycloak = conf.web_access.keycloak.unwrap();
        assert_eq!(keycloak.url, "http://127.0.0.1:8080/auth");
        assert_eq!(keycloak.admin_role.as_deref(), Some("boss"));
        assert_eq!(keycloak.console_host(), Some("console.example.com"));

        for (bad, named) in [
            (BASE.to_string(), "[keycloak].url"),
            (
                "url = https://sso.example.com\nrealm = r".into(),
                "client_id",
            ),
            (format!("url = http://sso.example.com\n{BASE}"), "https://"),
            (format!("url = sso.example.com\n{BASE}"), "[keycloak].url"),
            (
                format!("url = https://sso.example.com\n{BASE}roles = x"),
                "roles",
            ),
            (
                format!("url = https://s.example.com\n{BASE}console_url = https://c.example.com/x"),
                "path",
            ),
            (
                "url = https://s.example.com\nrealm = a/b\nclient_id = c".into(),
                "realm",
            ),
        ] {
            let err = load("", &bad).unwrap_err().to_string();
            assert!(err.contains(named), "{bad}: {err}");
        }
    }

    #[test]
    fn the_metrics_listener_reads_its_own_access_keys() {
        let load = |server: &str, prometheus: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\n{server}\n[prometheus]\n{prometheus}"
            )
            .unwrap();
            load_server_configuration(file.path(), None, false)
        };

        // The API's key does not open it: the listener never asks for one.
        let conf = load("api_key = key\n", "").unwrap();
        assert_eq!(conf.metrics_access, MetricsAccess::default());
        assert!(!conf.metrics_access.allow_open);

        let conf = load("", "allow_open = yes\nallowed_hosts = Den.lan, stats").unwrap();
        assert!(conf.metrics_access.allow_open);
        assert_eq!(conf.metrics_access.allowed_hosts, ["den.lan", "stats"]);
        // Each section speaks for its own listener.
        assert_eq!(conf.web_access, WebAccess::default());

        for bad in ["allow_open = perhaps", "allowed_hosts = http://den.lan"] {
            let err = load("", bad).unwrap_err().to_string();
            assert!(err.contains("[prometheus]"), "{err}");
        }
    }

    #[test]
    fn allowed_hosts_are_bare_names() {
        assert_eq!(
            parse_allowed_hosts(WEB_SECTION, " Console.Example.com, den.lan. ,").unwrap(),
            ["console.example.com", "den.lan"]
        );
        for bad in ["https://den.lan", "den.lan:8200", "*.lan", "a b"] {
            assert!(parse_allowed_hosts(WEB_SECTION, bad).is_err(), "{bad}");
        }
    }

    /// `--host` moves the console along with the API when the console was
    /// only following it anyway, and leaves it alone when a config put it
    /// somewhere on purpose. Exposing the API must never be a way to expose
    /// the console by accident, which is the whole reason this flag is
    /// recorded rather than inferred from the two addresses matching.
    #[test]
    fn only_an_inherited_web_host_is_flagged_as_following_the_api() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 127.0.0.1\n\n[web]\nport = 8101\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web_host, "127.0.0.1");
        assert!(!conf.web_host_explicit);

        // The same two addresses, but one of them was asked for by name.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 127.0.0.1\n\n[web]\nport = 8101\nhost = 127.0.0.1\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web_host, "127.0.0.1");
        assert!(conf.web_host_explicit);

        // No `[web]` section at all, and the legacy `[orangu-server].web`
        // spelling, both predate there being a key to be explicit with.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\nweb = 8200\n").unwrap();
        assert!(
            !load_server_configuration(file.path(), None, false)
                .unwrap()
                .web_host_explicit
        );

        // And a bundle, which has no config file to have written one.
        assert!(
            !bundled_configuration(PathBuf::new(), Role::All, &BundledListen::default())
                .web_host_explicit
        );
    }

    /// And overrides it when it does — the case this exists for: an API
    /// reachable from the network, with the console kept off it.
    #[test]
    fn the_web_console_can_bind_a_different_host_than_the_api() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = all\n\n[web]\nport = 8101\nhost = 127.0.0.1\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.host, "all");
        assert_eq!(conf.web_host, "127.0.0.1");
        assert_eq!(resolve_bind_host(&conf.host), "0.0.0.0");
        assert_eq!(resolve_bind_host(&conf.web_host), "127.0.0.1");
    }

    #[test]
    fn reads_the_web_port_from_its_own_section() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\n\n[web]\nport = 8101\n"
        )
        .unwrap();

        assert_eq!(
            load_server_configuration(file.path(), None, false)
                .unwrap()
                .web,
            8101
        );
    }

    /// `[orangu-server].web` is the spelling that shipped before `[web]`
    /// existed. A config written against it has to go on working untouched —
    /// silently disabling somebody's console because a key moved would be
    /// the worst possible way to introduce a section.
    #[test]
    fn the_pre_section_web_key_still_works() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\nweb = 8200\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.web, 8200);
        assert!(conf.reexec, "the legacy spelling gets the default");
        assert!(conf.delete, "the legacy spelling gets the default");
        assert!(conf.download, "the legacy spelling gets the default");
        assert_eq!(conf.web_host, conf.host);
    }

    /// ...but only until there is a `[web]` section, which is the one that
    /// means anything once it exists.
    #[test]
    fn a_web_section_takes_precedence_over_the_legacy_key() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nweb = 9999\n\n[web]\nport = 8101\n"
        )
        .unwrap();

        assert_eq!(
            load_server_configuration(file.path(), None, false)
                .unwrap()
                .web,
            8101
        );
    }

    #[test]
    fn parses_each_backend_value_case_insensitively() {
        for (value, expected) in [
            ("cpu", BackendPreference::Cpu),
            ("CPU", BackendPreference::Cpu),
            ("vulkan", BackendPreference::Vulkan),
            ("metal", BackendPreference::Metal),
            ("METAL", BackendPreference::Metal),
            ("dx12", BackendPreference::Dx12),
            ("cuda", BackendPreference::Cuda),
            ("CUDA", BackendPreference::Cuda),
            ("opencl", BackendPreference::OpenCl),
            ("rocm", BackendPreference::Rocm),
            ("npu", BackendPreference::Npu),
            ("NPU", BackendPreference::Npu),
            ("auto", BackendPreference::Auto),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\nbackend = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.backend, expected, "backend = {value}");
        }
    }

    /// `device` reads as an index, a name, or the policy — and its absence
    /// is the policy, so every config written before the key existed keeps
    /// choosing a device the same way.
    #[test]
    fn loads_the_device_key_in_each_of_its_three_forms() {
        for (value, expected) in [
            ("auto", DeviceRequest::Auto),
            ("1", DeviceRequest::Index(1)),
            ("RX 7900", DeviceRequest::Name("RX 7900".to_string())),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\ndevice = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.device, expected, "device = {value}");
        }
    }

    #[test]
    fn an_absent_device_key_is_the_ranking_policy() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.device, DeviceRequest::Auto);
    }

    /// A device that doesn't exist is *not* rejected here. It cannot be:
    /// nothing at config-parse time has asked a driver what the machine
    /// has, and rejecting `device = 9` without being able to print the
    /// devices that do exist would be a worse error than the one startup
    /// gives.
    #[test]
    fn a_nonexistent_device_is_not_a_config_error() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\ndevice = 9\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.device, DeviceRequest::Index(9));
    }

    #[test]
    fn loads_every_form_of_device_split() {
        for (value, expected) in [
            ("off", SplitMode::Off),
            ("auto", SplitMode::Auto),
            ("ALL", SplitMode::All),
            ("3,1", SplitMode::Ratios(vec![3.0, 1.0])),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\ndevice_split = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, false).unwrap();
            assert_eq!(conf.device_split, expected, "device_split = {value}");
        }
    }

    /// `context` is a token count, absent by default, and zero is refused
    /// rather than read as "none".
    #[test]
    fn loads_the_context_key() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\ncontext = 8192\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.context, Some(8192));

        let mut absent = tempfile::NamedTempFile::new().unwrap();
        writeln!(absent, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        assert_eq!(
            load_server_configuration(absent.path(), None, false)
                .unwrap()
                .context,
            None
        );

        let mut zero = tempfile::NamedTempFile::new().unwrap();
        writeln!(zero, "[orangu-server]\nmodels = /srv/models\ncontext = 0\n").unwrap();
        assert!(load_server_configuration(zero.path(), None, false).is_err());
    }

    /// A context shift is off unless asked for, its shape keys alone do not
    /// turn it on, and a value that cannot be meant stops the server.
    #[test]
    fn loads_the_context_shift_keys() {
        let load = |body: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{body}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert_eq!(load("").unwrap().context_shift, None);
        assert_eq!(load("context_keep = 64\n").unwrap().context_shift, None);
        assert_eq!(load("context_shift = no\n").unwrap().context_shift, None);
        assert_eq!(
            load("context_shift = yes\n").unwrap().context_shift,
            Some(crate::engine::context_shift::ContextShift {
                keep: 0,
                drop_fraction: 0.5,
                keep_rows: false,
            })
        );
        assert_eq!(
            load(
                "context_shift = on\ncontext_keep = 64\ncontext_shift_drop = 0.25\n\
                 context_shift_keep_rows = yes\n"
            )
            .unwrap()
            .context_shift,
            Some(crate::engine::context_shift::ContextShift {
                keep: 64,
                drop_fraction: 0.25,
                keep_rows: true,
            })
        );
        for bad in [
            "context_shift = sometimes\n",
            "context_keep = many\n",
            "context_shift_drop = 0\n",
            "context_shift_drop = 1.5\n",
            "context_shift_drop = half\n",
            "context_shift_keep_rows = maybe\n",
        ] {
            assert!(load(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn loads_the_context_compaction_key() {
        let load = |extra: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /srv/models\n{extra}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert!(!load("").unwrap().context_compaction);
        assert!(
            !load("context_compaction = off\n")
                .unwrap()
                .context_compaction
        );
        assert!(
            load("context_compaction = on\n")
                .unwrap()
                .context_compaction
        );
        assert!(
            load("context_compaction = yes\n")
                .unwrap()
                .context_compaction
        );
        assert!(load("context_compaction = sometimes\n").is_err());
    }

    /// One device runs the model unless something says otherwise — a config
    /// written before this key existed must keep the behaviour it had.
    #[test]
    fn an_absent_device_split_key_keeps_the_model_on_one_device() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.device_split, SplitMode::Off);
    }

    /// Unlike `device`, this one *is* decidable at parse time — so a typo
    /// must stop the server rather than becoming a silent `off`, which is
    /// precisely the outcome somebody setting the key is trying to avoid.
    #[test]
    fn rejects_an_invalid_device_split_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\ndevice_split = sideways\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("device_split"), "{message}");
        assert!(message.contains("off, auto, all"), "{message}");
    }

    #[test]
    fn loads_the_threads_key_and_rejects_zero() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\nthreads = 6\n").unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.threads, Some(6));

        // Absent means rayon's own choice, not "no threads".
        let mut bare = tempfile::NamedTempFile::new().unwrap();
        writeln!(bare, "[orangu-server]\nmodels = /srv/models\n").unwrap();
        assert_eq!(
            load_server_configuration(bare.path(), None, false)
                .unwrap()
                .threads,
            None
        );

        // Zero is a mistake rather than a way to say "default": rayon reads
        // `num_threads(0)` as the default, which would make a typo silently
        // mean the opposite of what it looks like.
        let mut zero = tempfile::NamedTempFile::new().unwrap();
        writeln!(zero, "[orangu-server]\nmodels = /srv/models\nthreads = 0\n").unwrap();
        let err = load_server_configuration(zero.path(), None, false).unwrap_err();
        assert!(err.to_string().contains("threads"), "{err}");
    }

    #[test]
    fn cpu_is_a_device_split_mode() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\ndevice_split = cpu\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.device_split, SplitMode::Cpu);
    }

    #[test]
    fn rejects_an_invalid_backend_value() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nbackend = quantum\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            err.to_string().contains("backend"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn loads_the_model_key_for_daemon_mode() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nmodel = unsloth/gemma-4-E2B-it-GGUF:Q4_K_M\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(
            conf.model.as_deref(),
            Some("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M")
        );
    }

    #[test]
    fn loads_the_speech_and_tts_models_beside_the_served_one() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nspeech = whisper-tiny.gguf\ntts =  \n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.speech.as_deref(), Some("whisper-tiny.gguf"));
        assert_eq!(conf.tts, None);
    }

    #[test]
    fn overrides_host_port_slots_and_web() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nhost = 0.0.0.0\nport = 9090\nslots = 4\nweb = 8081\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.host, "0.0.0.0");
        assert_eq!(conf.port, 9090);
        assert_eq!(conf.slots, 4);
        assert_eq!(conf.web, 8081);
    }

    /// `all`/`*` are the only two values rewritten before binding — spelled
    /// any way, since the config file is hand-edited — and a real address is
    /// handed to `bind` exactly as written.
    #[test]
    fn resolves_only_the_all_host_to_the_wildcard_address() {
        for value in ["all", "ALL", " All ", "*", " * "] {
            assert_eq!(resolve_bind_host(value), "0.0.0.0", "host = {value}");
        }
        for value in ["127.0.0.1", "0.0.0.0", "192.168.1.10", "::1"] {
            assert_eq!(resolve_bind_host(value), value, "host = {value}");
        }
    }

    #[test]
    fn requires_models_key() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\n").unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            err.to_string().contains("models"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn rejects_zero_slots() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /srv/models\nslots = 0\n").unwrap();

        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        assert!(
            err.to_string().contains("slots"),
            "unexpected error: {err:#}"
        );
    }

    /// The key exists, parses, defaults to 8 MiB, and rejects the two values
    /// that would produce an unaligned read — a config that does not mention
    /// it behaves exactly as it did before the key existed.
    #[test]
    fn the_read_size_key_parses_defaults_and_rejects_unaligned_values() {
        let load = |line: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /tmp\n{line}").unwrap();
            load_server_configuration(file.path(), None, false)
        };

        assert_eq!(load("").unwrap().read_size, DEFAULT_READ_SIZE);
        assert_eq!(
            load("").unwrap().read_size,
            8192,
            "the default is 8 MiB — measured +36% decode on a cold mixture-of-experts model"
        );
        assert_eq!(load("read_size = 4\n").unwrap().read_size, 4);
        assert_eq!(load("read_size = 65536\n").unwrap().read_size, 65536);

        // Zero is not "no widening", it is a read of nothing.
        let err = load("read_size = 0\n").unwrap_err().to_string();
        assert!(err.contains("read_size"), "unexpected error: {err}");

        // `O_DIRECT` needs page alignment, so a granule that is not a whole
        // number of pages is refused rather than quietly rounded — a swept
        // value that does not survive to the read is an arm that secretly
        // ran the control.
        let err = load("read_size = 6\n").unwrap_err().to_string();
        assert!(err.contains("multiple of 4"), "unexpected error: {err}");

        let err = load("read_size = banana\n").unwrap_err().to_string();
        assert!(err.contains("read_size"), "unexpected error: {err}");
    }

    /// The key exists, parses all three values, and defaults to `f16` — the
    /// behaviour the environment variable had before it was a key at all, so
    /// adding the key changes nothing for a config that does not mention it.
    #[test]
    fn the_kv_cache_key_parses_and_defaults_to_f16() {
        let load = |line: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /tmp\n{line}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        assert_eq!(load("").unwrap().kv_cache, KvCache::F16);
        assert_eq!(load("kv_cache = f16\n").unwrap().kv_cache, KvCache::F16);
        assert_eq!(load("kv_cache = q8_0\n").unwrap().kv_cache, KvCache::Q8_0);
        assert_eq!(load("kv_cache = f32\n").unwrap().kv_cache, KvCache::F32);
    }

    /// A misspelled value is an error naming the alternatives, never a silent
    /// fall back to the default: `kv_cache` chooses between a lossless and a
    /// lossy format, so a typo that quietly kept `f16` would be an operator
    /// asking for less memory and getting none of it, with nothing said.
    #[test]
    fn an_unknown_kv_cache_value_is_rejected_with_the_alternatives() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = /tmp\nkv_cache = int8\n").unwrap();
        let err = load_server_configuration(file.path(), None, false).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("kv_cache"), "{text}");
        assert!(text.contains("int8"), "{text}");
        assert!(text.contains("q8_0"), "{text}");
    }

    #[test]
    fn kv_cache_values_is_its_own_key_and_takes_what_kv_cache_refuses() {
        let load = |body: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(file, "[orangu-server]\nmodels = /tmp\n{body}").unwrap();
            load_server_configuration(file.path(), None, false)
        };
        let plain = load("").unwrap();
        assert_eq!(plain.kv_cache_values, None);
        let both = load("kv_cache = q8_0\nkv_cache_values = q4_0\n").unwrap();
        assert_eq!(both.kv_cache, KvCache::Q8_0);
        assert_eq!(both.kv_cache_values, Some(KvValues::Q4_0));
        assert!(load("kv_cache_values = int8\n").is_err());
        let split = load(
            "kv_cache = q8_0
kv_cache_values = f32
",
        )
        .unwrap();
        assert_eq!(split.kv_cache_values, Some(KvValues::F32));
        let keys = load("kv_cache = q4_0\n").unwrap_err().to_string();
        assert!(keys.contains("kv_cache_values"), "{keys}");
    }

    #[test]
    fn expands_leading_tilde() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu-server]\nmodels = ~/models\n").unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        let home = home::home_dir().unwrap();
        assert_eq!(conf.models, home.join("models"));
    }

    /// The config file's `role` key is only ever consulted in `--daemon`
    /// mode — same as `model` (see its own doc comment). `daemon: true`
    /// here is what actually exercises it.
    #[test]
    fn parses_each_role_value_case_insensitively_from_the_config_file_in_daemon_mode() {
        for (value, expected) in [
            ("all", Role::All),
            ("ALL", Role::All),
            ("code", Role::Code),
            ("review", Role::Review),
            ("explorer", Role::Explorer),
            ("embedding", Role::Embedding),
            ("image", Role::Image),
        ] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu-server]\nmodels = /srv/models\nrole = {value}\n"
            )
            .unwrap();

            let conf = load_server_configuration(file.path(), None, true).unwrap();
            assert_eq!(conf.role, expected, "role = {value}");
        }
    }

    /// `image` is the one role a file's architecture decides: a `qwen_image`
    /// model requires it, nothing else may take it, and it is never asked
    /// for.
    #[test]
    fn the_image_role_is_fixed_by_a_qwen_image_architecture() {
        assert_eq!(Role::required_by(Some("qwen_image")), Some(Role::Image));
        assert_eq!(Role::required_by(Some("qwen_image_2_1")), Some(Role::Image));
        assert_eq!(Role::required_by(Some("llama")), None);
        assert_eq!(Role::required_by(None), None);
        assert!(Role::Image.fixed_by_model());
        for role in [
            Role::All,
            Role::Code,
            Role::Review,
            Role::Explorer,
            Role::Embedding,
        ] {
            assert!(!role.fixed_by_model(), "{}", role.label());
        }
        assert!(Role::Image.allows_generation());
        assert_eq!(Role::Image.default_slots(), 1);
    }

    /// Outside `--daemon` mode, the config file's `role` key isn't even
    /// looked at — a missing CLI flag always means `Role::All`, exactly
    /// as if the key (however it's spelled, valid or not) weren't there.
    #[test]
    fn config_files_role_key_is_ignored_outside_daemon_mode() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nrole = embedding\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), None, false).unwrap();
        assert_eq!(conf.role, Role::All);
    }

    #[test]
    fn rejects_an_invalid_role_value_in_daemon_mode() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nrole = summarizer\n"
        )
        .unwrap();

        let err = load_server_configuration(file.path(), None, true).unwrap_err();
        assert!(
            err.to_string().contains("role"),
            "unexpected error: {err:#}"
        );
    }

    /// An explicit CLI role flag overrides the config file's own `role`
    /// key — `--daemon` mode is the one case where a CLI flag and a
    /// config-file `role` key could genuinely both be present at once
    /// (e.g. a saved daemon config defaulting to `embedding`, started
    /// once with `--review` to override it for a single run).
    #[test]
    fn cli_role_overrides_the_config_files_role_key_in_daemon_mode() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nrole = embedding\n"
        )
        .unwrap();

        let conf = load_server_configuration(file.path(), Some(Role::Review), true).unwrap();
        assert_eq!(conf.role, Role::Review);
    }

    /// `Role::Embedding`'s higher default slot count only applies when
    /// `slots` isn't set explicitly in the config file — an explicit
    /// `slots` value always wins, for every role. Uses `daemon: true` so
    /// the config's `role = embedding` is actually picked up.
    #[test]
    fn embedding_role_defaults_slots_to_eight_unless_overridden() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nrole = embedding\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, true).unwrap();
        assert_eq!(conf.slots, 8);

        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu-server]\nmodels = /srv/models\nrole = embedding\nslots = 3\n"
        )
        .unwrap();
        let conf = load_server_configuration(file.path(), None, true).unwrap();
        assert_eq!(conf.slots, 3);
    }
}
