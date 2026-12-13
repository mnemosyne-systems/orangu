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

use anyhow::{Context, Result, anyhow};
use serde::Serialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    str::FromStr,
};

use crate::tui::Banner;
use crate::workspaces::WorkspacePlacement;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum McpApprovalMode {
    Auto,
    Prompt,
    Writes,
    Deny,
}

/// `[orangu].ssh`: whether a conversation may log in to other machines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum SshMode {
    /// The user approves each host, once per conversation; where nobody can
    /// be asked, logins are refused.
    #[default]
    Prompt,
    /// No approval is asked. Unknown host keys and typed credentials still
    /// need someone to answer.
    Auto,
    /// The `use_ssh` subagent is not offered.
    Deny,
}

impl FromStr for SshMode {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "prompt" => Ok(Self::Prompt),
            "auto" => Ok(Self::Auto),
            "deny" => Ok(Self::Deny),
            other => Err(format!("expected prompt, auto or deny, not '{other}'")),
        }
    }
}

/// `[orangu].shell`: how a shell command the model writes may run (see
/// [`crate::shell_policy`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum ShellMode {
    /// At once, with the user's own rights.
    #[default]
    Auto,
    /// Once the user agreed; refused where nobody can be asked.
    Prompt,
    /// Inside bubblewrap; where that does not work, as `Prompt`.
    Sandbox,
    /// Not at all: the tool is not offered.
    Deny,
}

impl FromStr for ShellMode {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "prompt" => Ok(Self::Prompt),
            "sandbox" => Ok(Self::Sandbox),
            "deny" => Ok(Self::Deny),
            other => Err(format!(
                "expected auto, prompt, sandbox or deny, not '{other}'"
            )),
        }
    }
}

/// `[orangu].shell` and `shell_network`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ShellConfig {
    pub mode: ShellMode,
    /// Whether the sandbox leaves the network on.
    pub network: bool,
}

/// `[orangu].output`: how an answer is given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum OutputMode {
    #[default]
    Text,
    /// The final answer of a turn is also read aloud.
    Speech,
}

impl FromStr for OutputMode {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.to_lowercase().as_str() {
            "text" => Ok(Self::Text),
            "speech" => Ok(Self::Speech),
            other => Err(format!("expected text or speech, not '{other}'")),
        }
    }
}

/// `[orangu].compact_at` when unset: compact once a turn leaves the
/// conversation 85% full, which leaves room for the next turn's tool output
/// and for the summarising pass's own answer.
pub const DEFAULT_COMPACT_AT: u8 = 85;

#[derive(Clone, Debug, Serialize)]
pub struct ClientAppConfiguration {
    pub default_server: String,
    pub default_model: Option<String>,
    pub llms: HashMap<String, LlmConfiguration>,
    /// Running HTTP MCP servers, keyed by configuration section name.
    pub mcp_servers: HashMap<String, McpServerConfiguration>,
    pub compression: bool,
    pub auto_downsample_lines: usize,
    pub diff_file_cap: usize,
    pub world_state_max_bytes: usize,
    pub quotes: String,
    pub width: usize,
    #[serde(skip)]
    pub banner: Banner,
    pub feedback: bool,
    /// `[orangu].prime` — on (the default): when a TUI tab opens a fresh
    /// session, send its opening (system prompt and tools) to the server as
    /// a one-token request in the background, so the server has it cached
    /// by the time the first prompt is typed (`ChatSession::prime_request`).
    pub prime: bool,
    pub auto_rebase: bool,
    pub auto_squash: bool,
    /// `[orangu].merge_commit` — off (the default): `merge` only fast-forwards
    /// (or rebases, through the forge) and `push` refuses to publish a merge
    /// commit; on: merge commits are allowed.
    pub merge_commit: bool,
    pub compile_workers: usize,
    pub terminal: String,
    pub platform: String,
    pub workspaces: WorkspacePlacement,
    pub drop_down: bool,
    /// Enable mouse capture in the terminal. When `true` (default), the TUI
    /// handles mouse scroll (for output scrolling) and double-click (to toggle
    /// collapsibles). Hold **Shift** while clicking/dragging to do native text
    /// selection and copy. Set to `false` to disable all mouse handling.
    pub mouse: bool,
    /// Wrap long TUI output at the visible window width. Disable this to keep
    /// long lines on one row and inspect them with horizontal panning.
    pub word_wrap: bool,
    pub semantic_budget_tokens: usize,
    /// How many levels of subagents may run below the main conversation.
    pub subagent_depth: usize,
    /// `[orangu].compact_at` — compact the conversation after a turn that
    /// leaves it this percent full of the context (85 unless set); `0`
    /// never.
    pub compact_at: u8,
    /// Whether subagents run in the background unless a call says otherwise.
    pub subagent_background: bool,
    pub theme: String,
    /// `[orangu].web_search`: where the `research_web` subagent searches, in
    /// order, local SearXNG instances first (see [`crate::web_search`]).
    /// Unset means the public engines; empty (`off`) leaves web search out.
    pub web_search: Vec<crate::web_search::Engine>,
    /// `[orangu].ssh`: whether `use_ssh` is offered, and who approves hosts.
    pub ssh: SshMode,
    pub shell: ShellConfig,
    /// Post-edit compiler checks and language server diagnostics.
    pub diagnostics: crate::diagnostics::DiagnosticsConfig,
    /// `[orangu].knowledge`: knowledge bundles to read besides the ones in
    /// `~/.orangu/knowledge/` and `<workspace>/.orangu/knowledge/`; a
    /// relative path is from the workspace (see [`crate::knowledge`]).
    pub knowledge: Vec<std::path::PathBuf>,
    /// `[orangu].speech_language`: the language spoken to the microphone, an
    /// ISO 639-1 code; `None` (`auto`) detects it.
    pub speech_language: Option<String>,
    /// `[orangu].reply_language`: the language answers are asked for in;
    /// `None` (`same`) leaves it to the model.
    pub reply_language: Option<String>,
    pub output: OutputMode,
    /// `[orangu].auto_send`: send a transcript at once rather than leave it
    /// in the input.
    pub auto_send: bool,
}

/// A configured Model Context Protocol server: one already running behind a
/// Streamable HTTP endpoint, or one orangu starts and talks to over stdio.
#[derive(Clone, Debug, Serialize)]
pub struct McpServerConfiguration {
    pub transport: McpTransport,
    pub startup_timeout_seconds: u64,
    pub tool_timeout_seconds: u64,
    pub enabled: bool,
    pub required: bool,
    pub enabled_tools: Vec<String>,
    pub disabled_tools: Vec<String>,
    pub approval_mode: McpApprovalMode,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "transport", rename_all = "lowercase")]
pub enum McpTransport {
    Http {
        endpoint: String,
    },
    Stdio {
        command: String,
        args: Vec<String>,
        // Often holds tokens.
        #[serde(skip)]
        env: Vec<(String, String)>,
        /// Relative to the workspace; the workspace when unset.
        cwd: Option<PathBuf>,
    },
}

impl McpTransport {
    /// The transport `/mcp add` means: a URL is HTTP, anything else is a
    /// command and its arguments.
    pub fn from_words(words: &[String]) -> Result<Self> {
        let Some((first, rest)) = words.split_first() else {
            return Err(anyhow!("MCP server needs an endpoint or a command"));
        };
        let lower = first.to_ascii_lowercase();
        if lower.starts_with("http://") || lower.starts_with("https://") {
            if !rest.is_empty() {
                return Err(anyhow!("an HTTP MCP endpoint takes no arguments"));
            }
            return Ok(Self::Http {
                endpoint: first.clone(),
            });
        }
        Ok(Self::Stdio {
            command: first.clone(),
            args: rest.to_vec(),
            env: Vec::new(),
            cwd: None,
        })
    }

    /// A stdio server's whole command line as a shell would read it: its
    /// environment, the command and arguments, and where it runs.
    pub fn command_line(&self) -> Option<String> {
        let Self::Stdio {
            command,
            args,
            env,
            cwd,
        } = self
        else {
            return None;
        };
        let quote = |word: &str| {
            if !word.is_empty()
                && word
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || "-_./:=@,+%".contains(c))
            {
                word.to_string()
            } else {
                format!("'{}'", word.replace('\'', r"'\''"))
            }
        };
        let mut words: Vec<String> = env
            .iter()
            .map(|(key, value)| format!("{key}={}", quote(value)))
            .collect();
        words.push(quote(command));
        words.extend(args.iter().map(|arg| quote(arg)));
        let mut line = words.join(" ");
        if let Some(cwd) = cwd {
            line.push_str(&format!(" (in {})", cwd.display()));
        }
        Some(line)
    }
}

impl ClientAppConfiguration {
    /// Returns the name of the first server configured with the given role.
    /// If no server specifies this role, returns the `default_server`.
    pub fn find_server_for_role(&self, role: &str) -> String {
        self.find_server_for_role_or(role, &self.default_server)
    }

    /// Returns the name of the first server configured with the given role,
    /// or `fallback` if no server specifies this role. Lets a caller prefer a
    /// dedicated role (e.g. `review`) while falling back to something more
    /// specific than the static config default — such as whatever server the
    /// interactive session is currently connected to — when no server opts
    /// into that role.
    pub fn find_server_for_role_or(&self, role: &str, fallback: &str) -> String {
        for (name, profile) in &self.llms {
            if profile.role == role {
                return name.clone();
            }
        }
        fallback.to_string()
    }

    /// The server section that can serve embeddings for semantic `/search`,
    /// resolved by role: a section whose `role` is `embeddings` wins; otherwise
    /// the default server serves it as part of the `all` role, and failing that
    /// any `all` server does. Returns `None` when no section qualifies.
    ///
    /// Whether the endpoint actually serves embeddings is confirmed by probing
    /// it at startup — this only names the candidate.
    pub fn embeddings_server(&self) -> Option<String> {
        for (name, profile) in &self.llms {
            if profile.role == "embeddings" {
                return Some(name.clone());
            }
        }
        if let Some(profile) = self.llms.get(&self.default_server)
            && matches!(profile.role.as_str(), "all" | "embeddings")
        {
            return Some(self.default_server.clone());
        }
        self.llms
            .iter()
            .find(|(_, profile)| profile.role == "all")
            .map(|(name, _)| name.clone())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct LlmConfiguration {
    pub endpoint: String,
    pub model: String,
    pub role: String,
    pub api_key: Option<String>,
    pub request_timeout_seconds: u64,
    pub max_tool_rounds: usize,
    /// Response-token cap for `/auto_review` requests; `0` disables the cap.
    pub review_max_tokens: u32,
    /// Response-token cap for normal chat/tool responses; `0` disables the cap.
    pub code_max_tokens: u32,
    pub system_prompt: String,
    pub model_verbosity: Option<String>,
    /// `speech`: the speech-to-text model's name, sent as `model` on
    /// `/v1/audio/transcriptions`; `None` when the section sets none.
    pub speech: Option<String>,
    /// Minimum confidence score (0–100) for `/auto_review` findings; findings
    /// below this threshold are silently dropped. `0` disables filtering.
    pub review_confidence_threshold: u32,
    /// Minimum confidence score (0–100) for `/auto_review` Security findings.
    /// Security findings between this and `review_confidence_threshold` are
    /// kept and marked as needing verification. `0` keeps every one.
    pub security_confidence_threshold: u32,
    /// When `/auto_review` builds the reviewed C/C++ project with sanitizers
    /// and runs its tests.
    pub review_sanitize: ReviewSanitize,
    /// Wall-clock limit for the `/auto_review` sanitizer pass, in seconds.
    pub review_sanitize_timeout: u64,
    /// How many `/auto_review` sanitizer reruns fail an allocation: rerun
    /// `n` fails the `n`th allocation of every test process. `0` turns the
    /// injection off.
    pub review_sanitize_alloc_failures: u32,
}

/// When `/auto_review` runs the sanitizer pass on C/C++ changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub enum ReviewSanitize {
    /// Never.
    Off,
    /// When a changed C/C++ file is reviewed in Deep mode.
    #[default]
    Deep,
    /// Whenever a C/C++ file is reviewed.
    Always,
}

impl FromStr for ReviewSanitize {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "off" | "false" | "0" | "no" => Ok(Self::Off),
            "deep" => Ok(Self::Deep),
            "always" | "on" | "true" | "1" | "yes" => Ok(Self::Always),
            other => Err(format!("expected off, deep, or always (got '{other}')")),
        }
    }
}

pub const CLIENT_SECTION: &str = "orangu";

pub fn default_virtual_width() -> usize {
    512
}

pub fn default_timeout() -> u64 {
    1_800
}

pub fn default_llm_max_tool_rounds() -> usize {
    10
}

pub fn default_mcp_timeout() -> u64 {
    30
}

/// Default `/auto_review` response cap: a verdict plus at most five one-line
/// findings fits comfortably. Raise it (with model thinking enabled) for
/// deeper reviews; `0` disables the cap.
pub fn default_review_max_tokens() -> u32 {
    512
}

pub fn default_review_confidence_threshold() -> u32 {
    80
}

pub fn default_security_confidence_threshold() -> u32 {
    50
}

pub fn default_review_sanitize_timeout() -> u64 {
    1_800
}

pub fn default_review_sanitize_alloc_failures() -> u32 {
    8
}

/// Default chat-response cap: `0`, no cap — normal coding responses are
/// open-ended.
pub fn default_code_max_tokens() -> u32 {
    0
}

pub fn default_drop_down() -> bool {
    true
}

pub fn default_word_wrap() -> bool {
    false
}

pub fn default_theme() -> String {
    "classic".to_string()
}

pub fn default_auto_downsample_lines() -> usize {
    300
}

pub fn default_diff_file_cap() -> usize {
    20
}

/// Ceiling on the `world_state_changes` fragment prepended to a turn, in
/// bytes. This is a prompt-size budget, not a memory one: every byte here is
/// prefilled by the server on the turn the working tree changes, so an
/// unbounded diff is unbounded response latency. `0` disables the cap.
pub fn default_world_state_max_bytes() -> usize {
    crate::context::world_state::DEFAULT_WORLD_STATE_MAX_BYTES
}

pub fn default_compression() -> bool {
    true
}

/// Default `/build` parallelism: `0`, meaning unused — no `-j`/`--jobs` flag is
/// passed and each toolchain falls back to its own default (Cargo's own
/// automatic parallelism, a bare serial `make`, ...).
/// Subagents may start subagents down to three levels below the main
/// conversation, as in Claude Code.
pub fn default_subagent_depth() -> usize {
    3
}

/// The deepest `subagent_depth` may go.
pub const MAX_SUBAGENT_DEPTH: usize = 10;

pub fn default_compile_workers() -> usize {
    0
}

pub fn parse_feedback_bool(s: &str) -> bool {
    matches!(s.trim().to_lowercase().as_str(), "on" | "true" | "1")
}

pub fn load_client_configuration(path: &Path) -> Result<ClientAppConfiguration> {
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read configuration {}", path.display()))?;
    let mut sections = parse_ini_sections(&contents)
        .with_context(|| format!("failed to parse configuration {}", path.display()))?;

    // The [orangu] section holds client-wide settings; every other section is
    // a named LLM profile.
    let client = sections.remove(CLIENT_SECTION).unwrap_or_default();

    let timeout = parse_client_field(&client, "timeout", default_timeout)?;
    let max_tool_rounds =
        parse_client_field(&client, "max_tool_rounds", default_llm_max_tool_rounds)?;
    let review_max_tokens =
        parse_client_field(&client, "review_max_tokens", default_review_max_tokens)?;
    let review_confidence_threshold = parse_client_field(
        &client,
        "review_confidence_threshold",
        default_review_confidence_threshold,
    )?;
    let security_confidence_threshold = parse_client_field(
        &client,
        "security_confidence_threshold",
        default_security_confidence_threshold,
    )?;
    let review_sanitize = parse_client_field(&client, "review_sanitize", ReviewSanitize::default)?;
    let review_sanitize_timeout = parse_client_field(
        &client,
        "review_sanitize_timeout",
        default_review_sanitize_timeout,
    )?;
    let review_sanitize_alloc_failures = parse_client_field(
        &client,
        "review_sanitize_alloc_failures",
        default_review_sanitize_alloc_failures,
    )?;
    let code_max_tokens = parse_client_field(&client, "code_max_tokens", default_code_max_tokens)?;
    let compression = client
        .get("compression")
        .map(|value| parse_feedback_bool(value))
        .unwrap_or_else(default_compression);
    let width = parse_client_field(&client, "width", default_virtual_width)?;
    let workspaces = parse_client_field(&client, "workspaces", WorkspacePlacement::default)?;
    let drop_down = client
        .get("drop_down")
        .map(|value| parse_feedback_bool(value))
        .unwrap_or_else(default_drop_down);
    let mouse = client
        .get("mouse")
        .map(|value| parse_feedback_bool(value))
        .unwrap_or(true);
    let word_wrap = client
        .get("word_wrap")
        .map(|value| parse_feedback_bool(value))
        .unwrap_or_else(default_word_wrap);
    let auto_downsample_lines = parse_client_field(
        &client,
        "auto_downsample_lines",
        default_auto_downsample_lines,
    )?;
    let diff_file_cap = parse_client_field(&client, "diff_file_cap", default_diff_file_cap)?;
    let world_state_max_bytes = parse_client_field(
        &client,
        "world_state_max_bytes",
        default_world_state_max_bytes,
    )?;
    let compile_workers = parse_client_field(&client, "compile_workers", default_compile_workers)?;
    let subagent_depth = parse_client_field(&client, "subagent_depth", default_subagent_depth)?;
    let subagent_background = parse_client_field(&client, "subagent_background", || false)?;
    let ssh = parse_client_field(&client, "ssh", SshMode::default)?;
    let shell = ShellConfig {
        mode: parse_client_field(&client, "shell", ShellMode::default)?,
        network: match client
            .get("shell_network")
            .map(|v| v.to_lowercase())
            .as_deref()
        {
            None | Some("off" | "false" | "0" | "no") => false,
            Some("on" | "true" | "1" | "yes") => true,
            Some(other) => {
                return Err(anyhow!(
                    "invalid value for [{CLIENT_SECTION}].shell_network: expected on or off, not '{other}'"
                ));
            }
        },
    };
    let compact_at = parse_client_field(&client, "compact_at", || DEFAULT_COMPACT_AT)?;
    let knowledge = client
        .get("knowledge")
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|path| !path.is_empty())
                .map(home_path)
                .collect()
        })
        .unwrap_or_default();
    if compact_at > 100 {
        return Err(anyhow!(
            "invalid value for [{CLIENT_SECTION}].compact_at: {compact_at} (0 to 100)"
        ));
    }
    if !(1..=MAX_SUBAGENT_DEPTH).contains(&subagent_depth) {
        return Err(anyhow!(
            "invalid value for [{CLIENT_SECTION}].subagent_depth: {subagent_depth} (1 to {MAX_SUBAGENT_DEPTH})"
        ));
    }
    let speech_language = parse_language_field(&client, "speech_language", "auto")?;
    let reply_language = parse_language_field(&client, "reply_language", "same")?;
    let output = parse_client_field(&client, "output", OutputMode::default)?;
    let auto_send = match client.get("auto_send").map(|v| v.to_lowercase()).as_deref() {
        None | Some("on" | "true" | "1" | "yes") => true,
        Some("off" | "false" | "0" | "no") => false,
        Some(other) => {
            return Err(anyhow!(
                "invalid value for [{CLIENT_SECTION}].auto_send: expected on or off, not '{other}'"
            ));
        }
    };
    let system_prompt = client.get("system_prompt").cloned().unwrap_or_default();
    let mcp_servers = parse_mcp_profiles(&mut sections)?;

    let semantic_budget_tokens = client
        .get("semantic_budget_tokens")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(16384);

    let theme = client.get("theme").cloned().unwrap_or_else(default_theme);
    let web_search = crate::web_search::parse_engines(client.get("web_search").map(String::as_str))
        .map_err(|err| anyhow!("invalid value for [{CLIENT_SECTION}].web_search: {err}"))?;
    let diagnostics = crate::diagnostics::DiagnosticsConfig {
        enabled: client
            .get("diagnostics")
            .is_none_or(|value| parse_feedback_bool(value)),
        command: client
            .get("diagnostics_command")
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty()),
        lsp_enabled: client
            .get("diagnostics_lsp")
            .is_none_or(|value| parse_feedback_bool(value)),
        lsp_servers: client
            .iter()
            .filter_map(|(key, value)| {
                let extension = key.strip_prefix("diagnostics_lsp_")?;
                let program = value.trim();
                (!program.is_empty()).then(|| (extension.to_owned(), program.to_owned()))
            })
            .collect(),
        timeout_seconds: parse_client_field(
            &client,
            "diagnostics_timeout",
            crate::diagnostics::default_timeout_seconds,
        )?,
    };
    // `[orangu].model` is the general default model id; a server section's own
    // `model` takes precedence over it.
    let default_model = client
        .get("model")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());

    normalize_client_configuration(ClientAppConfiguration {
        default_server: client
            .get("server")
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_default(),
        default_model: default_model.clone(),
        llms: parse_llm_profiles(
            sections,
            timeout,
            max_tool_rounds,
            review_max_tokens,
            review_confidence_threshold,
            security_confidence_threshold,
            (
                review_sanitize,
                review_sanitize_timeout,
                review_sanitize_alloc_failures,
            ),
            code_max_tokens,
            system_prompt,
            default_model,
        )?,
        mcp_servers,
        compression,
        auto_downsample_lines,
        diff_file_cap,
        world_state_max_bytes,
        quotes: client.get("quotes").cloned().unwrap_or_default(),
        width,
        banner: client
            .get("banner")
            .map(|value| value.parse().unwrap_or_default())
            .unwrap_or_default(),
        feedback: parse_feedback_bool(client.get("feedback").map(String::as_str).unwrap_or("")),
        prime: client
            .get("prime")
            .is_none_or(|value| parse_feedback_bool(value)),
        auto_rebase: parse_feedback_bool(
            client.get("auto_rebase").map(String::as_str).unwrap_or(""),
        ),
        auto_squash: parse_feedback_bool(
            client.get("auto_squash").map(String::as_str).unwrap_or(""),
        ),
        merge_commit: parse_feedback_bool(
            client.get("merge_commit").map(String::as_str).unwrap_or(""),
        ),
        semantic_budget_tokens,
        subagent_depth,
        compact_at,
        subagent_background,
        compile_workers,
        terminal: client.get("terminal").cloned().unwrap_or_default(),
        platform: client.get("platform").cloned().unwrap_or_default(),
        workspaces,
        drop_down,
        mouse,
        word_wrap,
        theme,
        web_search,
        ssh,
        shell,
        diagnostics,
        knowledge,
        speech_language,
        reply_language,
        output,
        auto_send,
    })
}

/// `path` with a leading `~` meaning the home directory.
fn home_path(path: &str) -> std::path::PathBuf {
    match (path.strip_prefix('~'), home::home_dir()) {
        (Some(rest), Some(home)) if rest.is_empty() || rest.starts_with(['/', '\\']) => {
            home.join(rest.trim_start_matches(['/', '\\']))
        }
        _ => std::path::PathBuf::from(path),
    }
}

/// Remove and parse the sections reserved for running HTTP MCP servers before the
/// remaining sections are treated as LLM profiles.
/// Whether `name` may name an MCP server: ASCII letters, digits, `_`, `-`.
pub fn valid_mcp_name(name: &str) -> bool {
    !name.is_empty()
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

const MCP_KEYS: &[&str] = &[
    "endpoint",
    "timeout",
    "startup_timeout",
    "tool_timeout",
    "enabled",
    "required",
    "enabled_tools",
    "disabled_tools",
    "approval_mode",
];
const MCP_STDIO_KEYS: &[&str] = &["command", "args", "env", "cwd"];

fn parse_mcp_profiles(
    sections: &mut HashMap<String, HashMap<String, String>>,
) -> Result<HashMap<String, McpServerConfiguration>> {
    let names = sections
        .keys()
        .filter_map(|section| section.strip_prefix("mcp.").map(str::to_string))
        .collect::<Vec<_>>();
    let mut profiles = HashMap::new();

    for name in names {
        let section_name = format!("mcp.{name}");
        let values = sections
            .remove(&section_name)
            .expect("MCP section disappeared while parsing");
        if !valid_mcp_name(&name) {
            return Err(anyhow!(
                "invalid MCP server name '{name}'; use ASCII letters, digits, '_' or '-'"
            ));
        }
        for key in values.keys() {
            if !MCP_KEYS.contains(&key.as_str()) && !MCP_STDIO_KEYS.contains(&key.as_str()) {
                return Err(anyhow!("unknown key [{section_name}].{key}"));
            }
        }
        let transport = parse_mcp_transport(&values, &section_name)?;
        profiles.insert(name, parse_mcp_profile(&values, &section_name, transport)?);
    }

    // An opt-in short profile for a service that already exposes MCP over HTTP.
    let shortcut_names = sections
        .iter()
        .filter(|(_, values)| {
            values
                .get("mcp")
                .is_some_and(|value| parse_feedback_bool(value))
        })
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    for name in shortcut_names {
        let values = sections
            .remove(&name)
            .expect("MCP shortcut section disappeared while parsing");
        if profiles.contains_key(&name) {
            return Err(anyhow!("MCP server '{name}' is configured more than once"));
        }
        for key in values.keys() {
            if key == "mcp" || MCP_KEYS.contains(&key.as_str()) {
                continue;
            }
            if MCP_STDIO_KEYS.contains(&key.as_str()) {
                return Err(anyhow!(
                    "[{name}].{key}: a stdio MCP server needs an [mcp.{name}] section"
                ));
            }
            return Err(anyhow!("unknown key [{name}].{key} for an MCP server"));
        }
        let endpoint = values
            .get("endpoint")
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .ok_or_else(|| anyhow!("[{name}].endpoint must not be empty for HTTP MCP"))?;
        let transport = McpTransport::Http { endpoint };
        profiles.insert(name.clone(), parse_mcp_profile(&values, &name, transport)?);
    }
    Ok(profiles)
}

fn parse_mcp_transport(
    values: &HashMap<String, String>,
    section_name: &str,
) -> Result<McpTransport> {
    let value = |key: &str| {
        values
            .get(key)
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
    };
    match (value("endpoint"), value("command")) {
        (Some(_), Some(_)) => Err(anyhow!(
            "[{section_name}] sets both endpoint and command; use endpoint for HTTP or command for stdio"
        )),
        (None, None) => Err(anyhow!(
            "[{section_name}] needs an endpoint (HTTP) or a command (stdio)"
        )),
        (Some(endpoint), None) => {
            if let Some(key) = ["args", "env", "cwd"]
                .into_iter()
                .find(|key| values.contains_key(*key))
            {
                return Err(anyhow!("[{section_name}].{key} needs a command"));
            }
            Ok(McpTransport::Http { endpoint })
        }
        (None, Some(command)) => {
            let words = |key: &str| -> Result<Vec<String>> {
                value(key)
                    .map(|value| split_words(&value))
                    .transpose()
                    .map_err(|err| anyhow!("invalid [{section_name}].{key}: {err}"))
                    .map(Option::unwrap_or_default)
            };
            let args = words("args")?;
            let env = words("env")?
                .into_iter()
                .map(|word| {
                    word.split_once('=')
                        .filter(|(key, _)| !key.is_empty())
                        .map(|(key, value)| (key.to_string(), value.to_string()))
                        .ok_or_else(|| {
                            anyhow!("invalid [{section_name}].env: every entry must be KEY=value")
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(McpTransport::Stdio {
                command,
                args,
                env,
                cwd: value("cwd").map(PathBuf::from),
            })
        }
    }
}

fn parse_mcp_profile(
    values: &HashMap<String, String>,
    section_name: &str,
    transport: McpTransport,
) -> Result<McpServerConfiguration> {
    let seconds = |key: &str| {
        values
            .get(key)
            .map(|value| value.trim().parse::<u64>())
            .transpose()
            .map_err(|err| anyhow!("invalid [{section_name}].{key}: {err}"))
    };
    let timeout_seconds = seconds("timeout")?.unwrap_or_else(default_mcp_timeout);
    let startup_timeout_seconds = seconds("startup_timeout")?.unwrap_or(timeout_seconds);
    let tool_timeout_seconds = seconds("tool_timeout")?.unwrap_or(timeout_seconds);
    if startup_timeout_seconds == 0 || tool_timeout_seconds == 0 {
        return Err(anyhow!(
            "[{section_name}] MCP timeouts must be greater than zero"
        ));
    }
    let flag = |key: &str, default: bool| {
        values
            .get(key)
            .map(|value| parse_feedback_bool(value))
            .unwrap_or(default)
    };
    let list = |key: &str| -> Vec<String> {
        values
            .get(key)
            .map(|value| {
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|name| !name.is_empty())
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default()
    };
    Ok(McpServerConfiguration {
        transport,
        startup_timeout_seconds,
        tool_timeout_seconds,
        enabled: flag("enabled", true),
        required: flag("required", false),
        enabled_tools: list("enabled_tools"),
        disabled_tools: list("disabled_tools"),
        approval_mode: parse_mcp_approval_mode(values.get("approval_mode"), section_name)?,
    })
}

fn parse_mcp_approval_mode(value: Option<&String>, section_name: &str) -> Result<McpApprovalMode> {
    match value.map(|value| value.trim().to_lowercase()).as_deref() {
        None | Some("auto") | Some("approve") => Ok(McpApprovalMode::Auto),
        Some("prompt") => Ok(McpApprovalMode::Prompt),
        Some("writes") => Ok(McpApprovalMode::Writes),
        Some("deny") => Ok(McpApprovalMode::Deny),
        Some(value) => Err(anyhow!(
            "invalid [{section_name}].approval_mode '{value}'; expected auto, prompt, writes, or deny"
        )),
    }
}

/// The words of a config value: whitespace separates them, `"…"` or `'…'`
/// groups, and a backslash is literal so Windows paths need no escaping.
pub fn split_words(value: &str) -> Result<Vec<String>> {
    let mut words = Vec::new();
    let mut current = String::new();
    let mut in_word = false;
    let mut quote = None;
    for ch in value.chars() {
        match quote {
            Some(open) if ch == open => quote = None,
            Some(_) => current.push(ch),
            None if ch == '"' || ch == '\'' => {
                quote = Some(ch);
                in_word = true;
            }
            None if ch.is_whitespace() => {
                if in_word {
                    words.push(std::mem::take(&mut current));
                    in_word = false;
                }
            }
            None => {
                current.push(ch);
                in_word = true;
            }
        }
    }
    if quote.is_some() {
        return Err(anyhow!("unterminated quote"));
    }
    if in_word {
        words.push(current);
    }
    Ok(words)
}

/// `words` written so that [`split_words`] reads them back.
pub fn join_words(words: &[String]) -> Result<String> {
    words
        .iter()
        .map(|word| {
            // A leading `#` or `;` would be read back as a comment.
            let plain = !word.is_empty()
                && !word.starts_with(['#', ';'])
                && !word
                    .chars()
                    .any(|ch| ch.is_whitespace() || ch == '"' || ch == '\'');
            if plain {
                Ok(word.clone())
            } else if !word.contains('"') {
                Ok(format!("\"{word}\""))
            } else if !word.contains('\'') {
                Ok(format!("'{word}'"))
            } else {
                Err(anyhow!("'{word}' holds both kinds of quote"))
            }
        })
        .collect::<Result<Vec<_>>>()
        .map(|words| words.join(" "))
}

pub const DEFAULT_PLATFORM: &str = "github";

/// Parse a typed value from the `[orangu]` section, falling back to `default`
/// when the key is absent. Profile names and values may freely contain `.`
/// and `:` — unlike a generic INI loader, this parser never treats those as
/// nested-key separators.
pub fn set_client_theme(path: &Path, new_theme: &str) -> Result<()> {
    let contents = std::fs::read_to_string(path)?;
    let mut lines: Vec<String> = contents.lines().map(|s| s.to_string()).collect();

    let mut in_orangu_section = false;
    let mut theme_line_index = None;
    let mut insert_index = None;

    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            let section = &trimmed[1..trimmed.len() - 1].trim();
            if *section == CLIENT_SECTION {
                in_orangu_section = true;
                insert_index = Some(i + 1); // After the section header
            } else if in_orangu_section {
                // Leaving the section
                break;
            }
        } else if in_orangu_section && !trimmed.is_empty() && !trimmed.starts_with('#') {
            insert_index = Some(i + 1); // Track the last active line in the section
            if let Some(stripped) = trimmed.strip_prefix("theme") {
                let after_key = &stripped.trim_start();
                if after_key.starts_with('=') {
                    theme_line_index = Some(i);
                    break;
                }
            }
        }
    }
    let new_line = format!("theme = {}", new_theme);

    if let Some(idx) = theme_line_index {
        lines[idx] = new_line;
    } else if let Some(idx) = insert_index {
        lines.insert(idx, new_line);
    } else {
        // [orangu] section doesn't exist at all, append it
        if !lines.is_empty() && !lines.last().unwrap().is_empty() {
            lines.push(String::new());
        }
        lines.push(format!("[{}]", CLIENT_SECTION));
        lines.push(new_line);
    }

    let new_contents = lines.join("\n") + "\n";
    std::fs::write(path, new_contents)?;
    Ok(())
}

/// The `[mcp.<name>]` lines that say how to reach `transport`.
fn mcp_transport_lines(transport: &McpTransport) -> Result<Vec<String>> {
    Ok(match transport {
        McpTransport::Http { endpoint } => {
            if endpoint.trim().is_empty() {
                return Err(anyhow!("MCP endpoint must not be empty"));
            }
            vec![format!("endpoint = {}", endpoint.trim())]
        }
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            if command.trim().is_empty() {
                return Err(anyhow!("MCP command must not be empty"));
            }
            let mut lines = vec![format!("command = {}", command.trim())];
            if !args.is_empty() {
                lines.push(format!("args = {}", join_words(args)?));
            }
            if !env.is_empty() {
                let env = env
                    .iter()
                    .map(|(key, value)| format!("{key}={value}"))
                    .collect::<Vec<_>>();
                lines.push(format!("env = {}", join_words(&env)?));
            }
            if let Some(cwd) = cwd {
                lines.push(format!("cwd = {}", cwd.display()));
            }
            lines
        }
    })
}

/// Add an MCP server without rewriting unrelated config.
pub fn add_mcp_server(path: &Path, name: &str, transport: &McpTransport) -> Result<()> {
    if !valid_mcp_name(name) {
        return Err(anyhow!(
            "invalid MCP server name '{name}'; use ASCII letters, digits, '_' or '-'"
        ));
    }
    let lines = mcp_transport_lines(transport)?;
    let contents = std::fs::read_to_string(path)?;
    let header = format!("[mcp.{name}]");
    if contents.lines().any(|line| line.trim() == header) {
        return Err(anyhow!("MCP server '{name}' is already configured"));
    }
    let addition = format!("{header}\n{}\n", lines.join("\n"));
    let separator = if contents.is_empty() || contents.ends_with("\n\n") {
        ""
    } else if contents.ends_with('\n') {
        "\n"
    } else {
        "\n\n"
    };
    std::fs::write(path, format!("{contents}{separator}{addition}"))?;
    Ok(())
}

/// Point an existing MCP server at a new endpoint or command. Removal is
/// intentionally not supported at runtime: disable it in configuration and
/// restart when it must go away.
pub fn modify_mcp_server(path: &Path, name: &str, transport: &McpTransport) -> Result<()> {
    let replacement = mcp_transport_lines(transport)?;
    let contents = std::fs::read_to_string(path)?;
    let header = format!("[mcp.{name}]");
    let mut lines = contents.lines().map(str::to_string).collect::<Vec<_>>();
    let Some(start) = lines.iter().position(|line| line.trim() == header) else {
        return Err(anyhow!("MCP server '{name}' is not configured"));
    };
    let end = lines[start + 1..]
        .iter()
        .position(|line| line.trim().starts_with('[') && line.trim().ends_with(']'))
        .map(|offset| start + 1 + offset)
        .unwrap_or(lines.len());
    // A new command keeps the server's env and cwd unless it gives its own.
    let mut replaced = vec!["endpoint", "command", "args", "env", "cwd"];
    if let McpTransport::Stdio { env, cwd, .. } = transport {
        replaced
            .retain(|key| !((*key == "env" && env.is_empty()) || (*key == "cwd" && cwd.is_none())));
    }
    let transport_key = |line: &str| {
        line.split_once('=')
            .is_some_and(|(key, _)| replaced.contains(&key.trim()))
    };
    let first = lines[start + 1..end]
        .iter()
        .position(|line| transport_key(line))
        .map(|offset| start + 1 + offset);
    let mut section = lines.drain(start + 1..end).collect::<Vec<_>>();
    section.retain(|line| !transport_key(line));
    // Where the old transport lines began, or after the last setting.
    let at = match first {
        Some(first) => first - start - 1,
        None => section
            .iter()
            .rposition(|line| !line.trim().is_empty())
            .map_or(0, |last| last + 1),
    };
    section.splice(at..at, replacement);
    lines.splice(start + 1..start + 1, section);
    std::fs::write(path, lines.join("\n") + "\n")?;
    Ok(())
}

fn parse_client_field<T: FromStr>(
    client: &HashMap<String, String>,
    key: &str,
    default: impl Fn() -> T,
) -> Result<T>
where
    T::Err: std::fmt::Display,
{
    match client.get(key) {
        Some(value) => value
            .trim()
            .parse::<T>()
            .map_err(|err| anyhow!("invalid value for [{CLIENT_SECTION}].{key}: {err}")),
        None => Ok(default()),
    }
}

/// A language code, or `None` for the `unset` word.
fn parse_language_field(
    client: &HashMap<String, String>,
    key: &str,
    unset: &str,
) -> Result<Option<String>> {
    let value = client
        .get(key)
        .map(|value| value.to_lowercase())
        .unwrap_or_default();
    if value.is_empty() || value == unset {
        return Ok(None);
    }
    if crate::speech::language_name(&value).is_none() {
        return Err(anyhow!(
            "invalid value for [{CLIENT_SECTION}].{key}: expected {unset} or an ISO 639-1 code \
             such as en or es, not '{value}'"
        ));
    }
    Ok(Some(value))
}

/// Minimal INI parser: `[section]` headers and `key = value` lines, with `#`
/// and `;` comments and blank lines ignored. An inline comment must follow
/// whitespace, so values such as URL fragments remain literal. Section names
/// and values may contain `.` or `:` (e.g. `Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M`).
pub fn parse_ini_sections(contents: &str) -> Result<HashMap<String, HashMap<String, String>>> {
    let mut sections: HashMap<String, HashMap<String, String>> = HashMap::new();
    let mut current: Option<String> = None;

    for (index, raw) in contents.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }

        if let Some(rest) = line.strip_prefix('[') {
            let name = rest
                .strip_suffix(']')
                .ok_or_else(|| anyhow!("line {}: malformed section header '{}'", index + 1, raw))?;
            let name = name.trim().to_string();
            current = Some(name.clone());
            sections.entry(name).or_default();
            continue;
        }

        let (key, value) = line.split_once('=').ok_or_else(|| {
            anyhow!(
                "line {}: expected 'key = value' but found '{}'",
                index + 1,
                raw
            )
        })?;
        let section = current.as_ref().ok_or_else(|| {
            anyhow!(
                "line {}: key '{}' appears before any [section]",
                index + 1,
                key.trim()
            )
        })?;
        sections
            .get_mut(section)
            .expect("current section was inserted")
            .insert(
                key.trim().to_string(),
                strip_inline_comment(value).trim().to_string(),
            );
    }

    Ok(sections)
}

fn strip_inline_comment(value: &str) -> &str {
    for (index, ch) in value.char_indices() {
        if matches!(ch, '#' | ';')
            && value[..index]
                .chars()
                .next_back()
                .is_some_and(char::is_whitespace)
        {
            return &value[..index];
        }
    }
    value
}

pub fn default_client_config_path() -> Option<PathBuf> {
    let cwd_path = std::env::current_dir().ok()?.join("orangu.conf");
    if cwd_path.exists() {
        return Some(cwd_path);
    }

    let config_path = home::home_dir()?.join(".orangu/orangu.conf");
    config_path.exists().then_some(config_path)
}

fn normalize_client_configuration(
    mut conf: ClientAppConfiguration,
) -> Result<ClientAppConfiguration> {
    conf.default_server = conf.default_server.trim().to_string();

    conf.platform = conf.platform.trim().to_lowercase();
    if conf.platform.is_empty() {
        conf.platform = DEFAULT_PLATFORM.to_string();
    }
    match conf.platform.as_str() {
        "github" | "gitlab" => {}
        other => {
            return Err(anyhow!(
                "Unsupported [{CLIENT_SECTION}].platform '{other}'; expected 'github' or 'gitlab'"
            ));
        }
    }

    if conf.llms.is_empty() {
        return Err(anyhow!("At least one named LLM profile must be defined"));
    }

    for llm in conf.llms.values_mut() {
        normalize_llm_configuration(llm)?;
    }

    // Each chat server must resolve to a distinct (endpoint, model) pair: a
    // server is one host serving one model, and `/model` cycles the models
    // that single host offers. Endpoints are compared canonically, so
    // `http://x` and `http://x/v1/` count as the same host. Two servers *may*
    // share a host as long as their `model` differs — this is how Ollama
    // serves several models off one endpoint, and how an orangu-coordinator
    // instance fronts several role-specific models behind a single proxy
    // address. An `embeddings` server is exempt entirely — it is selected by
    // role, never in the `/server` rotation, so it may share both endpoint and
    // model with a chat server.
    let mut endpoints: HashMap<(&str, &str), &str> = HashMap::new();
    for (name, llm) in &conf.llms {
        if llm.role == "embeddings" {
            continue;
        }
        let canonical = llm.endpoint.strip_suffix("/v1").unwrap_or(&llm.endpoint);
        let key = (canonical, llm.model.as_str());
        if let Some(existing) = endpoints.insert(key, name.as_str()) {
            return Err(anyhow!(
                "Servers '{existing}' and '{name}' share endpoint '{}' and model '{}'; servers sharing an endpoint must use distinct models",
                llm.endpoint,
                llm.model
            ));
        }
    }

    if conf.default_server.is_empty() {
        if conf.llms.len() == 1 {
            conf.default_server = conf
                .llms
                .keys()
                .next()
                .cloned()
                .ok_or_else(|| anyhow!("Missing server definition"))?;
        } else {
            return Err(anyhow!(
                "Client configuration must define [orangu].server when multiple servers are configured"
            ));
        }
    }

    if !conf.llms.contains_key(&conf.default_server) {
        return Err(anyhow!(
            "Server '{}' is not defined in the configuration",
            conf.default_server
        ));
    }

    Ok(conf)
}

#[allow(clippy::too_many_arguments)]
fn parse_llm_profiles(
    sections: HashMap<String, HashMap<String, String>>,
    timeout: u64,
    max_tool_rounds: usize,
    review_max_tokens: u32,
    review_confidence_threshold: u32,
    security_confidence_threshold: u32,
    (review_sanitize, review_sanitize_timeout, review_sanitize_alloc_failures): (
        ReviewSanitize,
        u64,
        u32,
    ),
    code_max_tokens: u32,
    system_prompt: String,
    default_model: Option<String>,
) -> Result<HashMap<String, LlmConfiguration>> {
    sections
        .into_iter()
        .map(|(name, values)| {
            // A server section's own `model` overrides the general
            // `[orangu].model`; fall back to it when the section omits one.
            let model = values
                .get("model")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .or_else(|| default_model.clone())
                .unwrap_or_default();
            let api_key = values
                .get("api_key")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());
            let role = values
                .get("role")
                .map(|value| value.trim().to_lowercase())
                .filter(|r| !r.is_empty())
                .unwrap_or_else(|| "all".to_string());

            let model_verbosity = values
                .get("model_verbosity")
                .map(|value| value.trim().to_lowercase())
                .filter(|value| !value.is_empty());
            let speech = values
                .get("speech")
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty());

            Ok((
                name,
                LlmConfiguration {
                    endpoint: values.get("endpoint").cloned().unwrap_or_default(),
                    model,
                    role,
                    api_key,
                    request_timeout_seconds: timeout,
                    max_tool_rounds,
                    review_max_tokens,
                    code_max_tokens,
                    system_prompt: system_prompt.clone(),
                    model_verbosity,
                    speech,
                    review_confidence_threshold,
                    security_confidence_threshold,
                    review_sanitize,
                    review_sanitize_timeout,
                    review_sanitize_alloc_failures,
                },
            ))
        })
        .collect()
}

fn normalize_llm_configuration(llm: &mut LlmConfiguration) -> Result<()> {
    llm.endpoint = llm.endpoint.trim().trim_end_matches('/').to_string();
    llm.model = llm.model.trim().to_string();
    llm.system_prompt = llm.system_prompt.trim().to_string();

    if let Some(ref v) = llm.model_verbosity {
        match v.as_str() {
            "terse" | "normal" | "verbose" => {}
            other => {
                return Err(anyhow!(
                    "model_verbosity must be terse, normal, or verbose (got '{other}')"
                ));
            }
        }
    }

    if llm.endpoint.is_empty() {
        return Err(anyhow!("LLM endpoint must not be empty"));
    }
    if llm.model.is_empty() {
        return Err(anyhow!("LLM model must not be empty"));
    }

    Ok(())
}

pub fn load_agents_instructions(workspace: &std::path::Path) -> String {
    let global_agents = home::home_dir()
        .map(|h| h.join(".orangu/AGENTS.md"))
        .unwrap_or_default();
    let local_agents = workspace.join("AGENTS.md");

    let mut agents_content = String::new();
    if global_agents.exists()
        && let Ok(content) = std::fs::read_to_string(&global_agents)
    {
        agents_content.push_str(&content);
        agents_content.push('\n');
    }
    if local_agents.exists()
        && let Ok(content) = std::fs::read_to_string(&local_agents)
    {
        agents_content.push_str(&content);
        agents_content.push('\n');
    }

    if agents_content.is_empty() {
        String::new()
    } else {
        format!(
            "\n\n# AGENTS.md instructions for project\n<INSTRUCTIONS>\n{}</INSTRUCTIONS>\n",
            agents_content
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn loads_language_server_diagnostics_settings() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu]\ndiagnostics_lsp = off\ndiagnostics_lsp_go = custom-gopls\ndiagnostics_lsp_py = off\n\n[test]\nendpoint = http://localhost:8100/v1\nmodel = test-model").unwrap();
        let config = load_client_configuration(file.path()).unwrap().diagnostics;
        assert!(!config.lsp_enabled);
        assert_eq!(config.lsp_servers["go"], "custom-gopls");
        assert_eq!(config.lsp_servers["py"], "off");
    }

    #[test]
    fn loads_ini_style_profiles() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = gemma\ntimeout = 45\nmax_tool_rounds = 12\n\n[gemma]\nendpoint = http://localhost:8100/v1\nmodel = ggml-org/gemma-4-E4B-it-GGUF\n\n[qwen]\nendpoint = http://localhost:8101/v1\nmodel = unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF\n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.default_server, "gemma");
        assert_eq!(conf.llms.len(), 2);
        assert_eq!(conf.llms["gemma"].request_timeout_seconds, 45);
        assert_eq!(conf.llms["gemma"].max_tool_rounds, 12);
        assert!(conf.compression);
        assert!(!conf.word_wrap);
        // Absent platform defaults to GitHub.
        assert_eq!(conf.platform, "github");
        // Absent theme keeps the original orangu UI as the named classic theme.
        assert_eq!(conf.theme, "classic");
        assert_eq!(conf.llms["gemma"].speech, None);
    }

    #[test]
    fn a_server_section_names_its_speech_model() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = m\nspeech = whisper-1 \n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.llms["main"].speech.as_deref(), Some("whisper-1"));
    }

    fn load_with(keys: &str) -> Result<ClientAppConfiguration> {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        write!(
            file,
            "[orangu]\nserver = main\n{keys}\n[main]\nendpoint = http://localhost:8100/v1\nmodel = m\n"
        )
        .unwrap();
        load_client_configuration(file.path())
    }

    #[test]
    fn the_speech_keys_have_defaults_and_are_read() {
        let conf = load_with("").unwrap();
        assert_eq!(conf.speech_language, None);
        assert_eq!(conf.reply_language, None);
        assert_eq!(conf.output, OutputMode::Text);
        assert!(conf.auto_send);

        let conf = load_with(
            "speech_language = AR\nreply_language = es\noutput = speech\nauto_send = off\n",
        )
        .unwrap();
        assert_eq!(conf.speech_language.as_deref(), Some("ar"));
        assert_eq!(conf.reply_language.as_deref(), Some("es"));
        assert_eq!(conf.output, OutputMode::Speech);
        assert!(!conf.auto_send);

        let conf = load_with("speech_language = auto\nreply_language = same\n").unwrap();
        assert_eq!((conf.speech_language, conf.reply_language), (None, None));
    }

    #[test]
    fn a_wrong_speech_key_is_named_with_what_it_takes() {
        for (line, expected) in [
            ("speech_language = spanish", "auto or an ISO 639-1 code"),
            ("reply_language = auto", "same or an ISO 639-1 code"),
            ("output = voice", "expected text or speech"),
            ("auto_send = maybe", "expected on or off"),
        ] {
            let error = load_with(&format!("{line}\n")).unwrap_err().to_string();
            let key = line.split(' ').next().unwrap();
            assert!(error.contains(key) && error.contains(expected), "{error}");
        }
    }

    #[test]
    fn compact_at_defaults_to_85_and_is_a_percentage() {
        let load = |extra: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n{extra}\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n"
            )
            .unwrap();
            load_client_configuration(file.path())
        };
        assert_eq!(load("").unwrap().compact_at, 85);
        assert_eq!(load("compact_at = 0").unwrap().compact_at, 0);
        assert_eq!(load("compact_at = 70").unwrap().compact_at, 70);
        assert!(load("compact_at = 101").is_err());
        assert!(load("compact_at = high").is_err());
    }

    #[test]
    fn knowledge_is_a_list_of_paths_and_empty_by_default() {
        let load = |extra: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n{extra}\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n"
            )
            .unwrap();
            load_client_configuration(file.path()).unwrap()
        };
        assert!(load("").knowledge.is_empty());
        let home = home::home_dir().unwrap();
        assert_eq!(
            load("knowledge = docs/kb, ~/bundles/retail ,").knowledge,
            [
                std::path::PathBuf::from("docs/kb"),
                home.join("bundles/retail")
            ]
        );
    }

    #[test]
    fn subagent_depth_defaults_to_three_and_is_bounded() {
        let load = |extra: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n{extra}\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n"
            )
            .unwrap();
            load_client_configuration(file.path())
        };
        assert_eq!(load("").unwrap().subagent_depth, 3);
        assert_eq!(load("subagent_depth = 1").unwrap().subagent_depth, 1);
        for bad in [
            "subagent_depth = 0",
            "subagent_depth = 11",
            "subagent_depth = deep",
        ] {
            assert!(load(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn parses_http_mcp_servers_without_treating_them_as_llms() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n\n[mcp.filesystem]\nendpoint = http://localhost:8101/mcp\ntimeout = 12\n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.llms.len(), 1);
        assert_eq!(conf.mcp_servers.len(), 1);
        let server = &conf.mcp_servers["filesystem"];
        assert_eq!(
            server.transport,
            McpTransport::Http {
                endpoint: "http://localhost:8101/mcp".into()
            }
        );
        assert_eq!(server.startup_timeout_seconds, 12);
        assert_eq!(server.tool_timeout_seconds, 12);
    }

    #[test]
    fn rejects_invalid_mcp_configuration() {
        let error = |section: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n\n{section}"
            )
            .unwrap();
            load_client_configuration(file.path())
                .unwrap_err()
                .to_string()
        };
        assert!(error("[mcp.bad]\nurl = x\n").contains("unknown key [mcp.bad].url"));
        assert!(error("[mcp.bad]\nendpoint = http://h/mcp\ncommand = x\n").contains("both"));
        assert!(error("[mcp.bad]\ntimeout = 5\n").contains("needs an endpoint"));
        assert!(
            error("[mcp.bad]\nendpoint = http://h/mcp\nargs = x\n")
                .contains("args needs a command")
        );
        let env = error("[mcp.bad]\ncommand = x\nenv = secret\n");
        assert!(env.contains("KEY=value") && !env.contains("secret"));
        assert!(error("[mcp.bad]\ncommand = x\nargs = \"open\n").contains("unterminated"));
        assert!(error("[bad]\nmcp = true\ncommand = x\n").contains("[mcp.bad] section"));
    }

    #[test]
    fn parses_stdio_mcp_server() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n\n[mcp.fs]\ncommand = npx\nargs = -y @modelcontextprotocol/server-filesystem \"C:\\My Files\" ''\nenv = TOKEN=a=b EMPTY=\ncwd = sub\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(
            conf.mcp_servers["fs"].transport,
            McpTransport::Stdio {
                command: "npx".into(),
                args: vec![
                    "-y".into(),
                    "@modelcontextprotocol/server-filesystem".into(),
                    r"C:\My Files".into(),
                    String::new(),
                ],
                env: vec![
                    ("TOKEN".into(), "a=b".into()),
                    ("EMPTY".into(), String::new())
                ],
                cwd: Some(PathBuf::from("sub")),
            }
        );
        assert_eq!(
            conf.mcp_servers["fs"].transport.command_line().unwrap(),
            r"TOKEN=a=b EMPTY='' npx -y @modelcontextprotocol/server-filesystem 'C:\My Files' '' (in sub)"
        );
        let http = McpTransport::Http {
            endpoint: "http://h".into(),
        };
        assert_eq!(http.command_line(), None);
    }

    #[test]
    fn words_round_trip() {
        let words: Vec<String> = [
            "a",
            r"C:\x y",
            "",
            "say \"hi\"",
            "it's",
            "#dev",
            ";x",
            "a#b",
        ]
        .map(String::from)
        .to_vec();
        assert_eq!(split_words(&join_words(&words).unwrap()).unwrap(), words);
        assert_eq!(
            split_words(r"C:\bin\tool.exe").unwrap(),
            [r"C:\bin\tool.exe"]
        );
    }

    #[test]
    fn parses_the_ssh_mode_with_prompt_by_default() {
        let parse = |line: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n{line}\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n"
            )
            .unwrap();
            load_client_configuration(file.path()).map(|conf| conf.ssh)
        };
        assert_eq!(parse("").unwrap(), SshMode::Prompt);
        assert_eq!(parse("ssh = auto").unwrap(), SshMode::Auto);
        assert_eq!(parse("ssh = deny").unwrap(), SshMode::Deny);
        assert!(parse("ssh = maybe").is_err());
    }

    #[test]
    fn parses_the_shell_policy_with_auto_by_default() {
        let parse = |lines: &str| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = main\n{lines}\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n"
            )
            .unwrap();
            load_client_configuration(file.path()).map(|conf| conf.shell)
        };
        assert_eq!(
            parse("").unwrap(),
            ShellConfig {
                mode: ShellMode::Auto,
                network: false
            }
        );
        for (word, mode) in [
            ("auto", ShellMode::Auto),
            ("prompt", ShellMode::Prompt),
            ("sandbox", ShellMode::Sandbox),
            ("deny", ShellMode::Deny),
        ] {
            assert_eq!(parse(&format!("shell = {word}")).unwrap().mode, mode);
        }
        assert!(parse("shell_network = on").unwrap().network);
        assert!(parse("shell = maybe").is_err());
        assert!(parse("shell_network = maybe").is_err());
    }

    #[test]
    fn parses_mcp_approval_modes() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n\n[mcp.safe]\nendpoint = http://localhost:8101/mcp\napproval_mode = writes\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(
            conf.mcp_servers["safe"].approval_mode,
            McpApprovalMode::Writes
        );
    }

    #[test]
    fn parses_theme_defaults_and_overrides() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\ntheme = random\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.theme, "random");
    }

    #[test]
    fn parses_web_search_engines_with_public_ones_by_default() {
        use crate::web_search::{DEFAULT_ENGINES, Engine};
        let web_search = |value: Option<&str>| {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            let line = value
                .map(|v| format!("web_search = {v}\n"))
                .unwrap_or_default();
            writeln!(
                file,
                "[orangu]\nserver = a\n{line}\n[a]\nendpoint = http://x/v1\nmodel = m\n"
            )
            .unwrap();
            load_client_configuration(file.path()).map(|conf| conf.web_search)
        };
        assert_eq!(web_search(None).unwrap(), DEFAULT_ENGINES);
        assert!(web_search(Some("off")).unwrap().is_empty());
        assert_eq!(
            web_search(Some("duckduckgo, http://localhost:8888/")).unwrap(),
            [
                Engine::Searxng("http://localhost:8888".into()),
                Engine::DuckDuckGo
            ]
        );
        let err = web_search(Some("altavista")).unwrap_err();
        assert!(err.to_string().contains("[orangu].web_search"), "{err}");
    }

    #[test]
    fn parses_inline_comments_without_changing_url_fragments() {
        let parsed = parse_ini_sections(
            "[orangu]\ntheme = classic  # bundled default\n\n[a]\nendpoint = http://x/v1#fragment ; ignored\nmodel = m\n",
        )
        .unwrap();
        assert_eq!(parsed[CLIENT_SECTION]["theme"], "classic");
        assert_eq!(parsed["a"]["endpoint"], "http://x/v1#fragment");
    }

    #[test]
    fn parses_word_wrap_on_and_off() {
        for (value, expected) in [("on", true), ("off", false)] {
            let mut file = tempfile::NamedTempFile::new().unwrap();
            writeln!(
                file,
                "[orangu]\nserver = a\nword_wrap = {value}\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
            )
            .unwrap();
            assert_eq!(
                load_client_configuration(file.path()).unwrap().word_wrap,
                expected
            );
        }
    }

    #[test]
    fn parses_review_and_code_max_tokens_with_defaults() {
        // Absent keys: reviews capped at 512 tokens, chat responses uncapped.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.llms["a"].review_max_tokens, 512);
        assert_eq!(conf.llms["a"].code_max_tokens, 0);

        // Explicit values land on every profile.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\nreview_max_tokens = 2048\ncode_max_tokens = 4096\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.llms["a"].review_max_tokens, 2048);
        assert_eq!(conf.llms["a"].code_max_tokens, 4096);
    }

    #[test]
    fn parses_compile_workers_with_default_and_override() {
        // Absent key defaults to 0 (unused: no job flag is passed).
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.compile_workers, 0);

        // An explicit 0 is accepted too, with the same meaning as the default.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\ncompile_workers = 0\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.compile_workers, 0);

        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\ncompile_workers = 12\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.compile_workers, 12);
    }

    #[test]
    fn parses_compression_with_default_and_override() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert!(conf.compression);

        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\ncompression = off\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert!(!conf.compression);
    }

    #[test]
    fn parses_workspaces_placement_with_default_and_validation() {
        // Absent key defaults to the top placement.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.workspaces, WorkspacePlacement::Top);

        // An explicit value is parsed case-insensitively.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\nworkspaces = Bottom\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.workspaces, WorkspacePlacement::Bottom);

        // An unknown value is rejected, naming the key.
        let mut bad = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            bad,
            "[orangu]\nserver = a\nworkspaces = middle\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let err = load_client_configuration(bad.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("invalid value for [orangu].workspaces"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn parses_and_validates_platform() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\nplatform = GitLab\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.platform, "gitlab");

        let mut bad = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            bad,
            "[orangu]\nserver = a\nplatform = bitbucket\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();
        let err = load_client_configuration(bad.path()).unwrap_err();
        assert!(
            err.to_string().contains("Unsupported [orangu].platform"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn loads_profiles_with_dots_and_colons_in_section_names() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M\n\n[Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M]\nendpoint = http://localhost:8100/v1\nmodel = bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M\n\n[Qwen_Qwen3.6-35B-A3B-GGUF]\nendpoint = http://localhost:8101/v1\nmodel = bartowski/Qwen_Qwen3.6-35B-A3B-GGUF\n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.default_server, "Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M");
        assert_eq!(conf.llms.len(), 2);
        assert!(
            conf.llms
                .contains_key("Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M")
        );
        assert!(conf.llms.contains_key("Qwen_Qwen3.6-35B-A3B-GGUF"));
        assert_eq!(
            conf.llms["Qwen_Qwen3.6-35B-A3B-GGUF"].model,
            "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"
        );
    }

    #[test]
    fn reports_invalid_numeric_client_field() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\ntimeout = soon\n\n[a]\nendpoint = http://x/v1\nmodel = m\n"
        )
        .unwrap();

        let err = load_client_configuration(file.path()).unwrap_err();
        assert!(
            format!("{err:#}").contains("invalid value for [orangu].timeout"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn parse_feedback_bool_recognises_truthy_and_falsy_values() {
        assert!(super::parse_feedback_bool("on"));
        assert!(super::parse_feedback_bool("true"));
        assert!(super::parse_feedback_bool("1"));
        assert!(!super::parse_feedback_bool("off"));
        assert!(!super::parse_feedback_bool("false"));
        assert!(!super::parse_feedback_bool("0"));
        assert!(!super::parse_feedback_bool(""));
    }

    #[test]
    fn requires_default_server_when_multiple_profiles_exist() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\n\n[gemma]\nendpoint = http://localhost:8100/v1\nmodel = ggml-org/gemma-4-E4B-it-GGUF\n\n[qwen]\nendpoint = http://localhost:8101/v1\nmodel = unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF\n"
        )
        .unwrap();

        let err = load_client_configuration(file.path()).unwrap_err();
        assert!(err.to_string().contains("must define [orangu].server"));
    }

    #[test]
    fn server_model_overrides_general_default_model() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = main\nmodel = general-default\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = server-specific\n\n[fallback]\nendpoint = http://localhost:8101/v1\n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.default_server, "main");
        assert_eq!(conf.default_model.as_deref(), Some("general-default"));
        // The server's own model wins over [orangu].model.
        assert_eq!(conf.llms["main"].model, "server-specific");
        // A server without its own model inherits [orangu].model.
        assert_eq!(conf.llms["fallback"].model, "general-default");
    }

    #[test]
    fn rejects_servers_sharing_an_endpoint_and_model() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://localhost:8100/v1\nmodel = one\n\n[b]\nendpoint = http://localhost:8100/v1\nmodel = one\n"
        )
        .unwrap();

        let err = load_client_configuration(file.path()).unwrap_err();
        assert!(
            err.to_string().contains("distinct models"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn endpoint_uniqueness_ignores_trailing_slash_and_v1_suffix() {
        // `http://x` and `http://x/v1/` normalise to the same endpoint.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://localhost:8100\nmodel = one\n\n[b]\nendpoint = http://localhost:8100/v1/\nmodel = one\n"
        )
        .unwrap();

        let err = load_client_configuration(file.path()).unwrap_err();
        assert!(
            err.to_string().contains("distinct models"),
            "unexpected error: {err:#}"
        );
    }

    #[test]
    fn servers_may_share_an_endpoint_with_distinct_models() {
        // An orangu-coordinator instance fronts several role-specific models
        // behind one proxy address; servers distinguish themselves by `model`
        // rather than by endpoint in that setup.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://localhost:9000/v1\nmodel = one\nrole = all\n\n[b]\nendpoint = http://localhost:9000/v1\nmodel = two\nrole = explorer\n"
        )
        .unwrap();

        let conf = load_client_configuration(file.path()).expect("shared coordinator endpoint");
        assert_eq!(conf.find_server_for_role("explorer"), "b");
        assert_eq!(conf.llms["a"].endpoint, conf.llms["b"].endpoint);
    }

    #[test]
    fn embeddings_server_may_share_a_chat_server_endpoint() {
        // Ollama serves chat and embeddings on one endpoint; an `embeddings`
        // server is exempt from the unique-endpoint rule, so this must load.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = chat\n\n[chat]\nendpoint = http://localhost:11434/v1\nmodel = llama3.1\n\n[embed]\nrole = embeddings\nendpoint = http://localhost:11434/v1\nmodel = nomic-embed-text\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).expect("shared embeddings endpoint");
        assert_eq!(conf.embeddings_server().as_deref(), Some("embed"));
    }

    #[test]
    fn parses_and_finds_roles() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\nrole = all\n\n[b]\nendpoint = http://y/v1\nmodel = n\nrole = explorer\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.find_server_for_role("explorer"), "b");
        assert_eq!(conf.find_server_for_role("review"), "a");
        assert_eq!(conf.find_server_for_role("missing"), "a"); // fallback

        // A custom fallback lets a caller prefer "whatever is currently
        // active" over the static config default when no server opts into
        // the role — e.g. review falling back to the live chat connection.
        assert_eq!(conf.find_server_for_role_or("explorer", "custom"), "b");
        assert_eq!(conf.find_server_for_role_or("review", "custom"), "custom");
    }

    #[test]
    fn embeddings_server_prefers_embeddings_role_then_default_all() {
        // An explicit `embeddings` role wins over the default `all` server.
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\nrole = all\n\n[e]\nendpoint = http://z/v1\nmodel = k\nrole = embeddings\n"
        )
        .unwrap();
        let conf = load_client_configuration(file.path()).unwrap();
        assert_eq!(conf.embeddings_server().as_deref(), Some("e"));

        // With no `embeddings` server, the default `all` server serves it.
        let mut file2 = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file2,
            "[orangu]\nserver = a\n\n[a]\nendpoint = http://x/v1\nmodel = m\nrole = all\n"
        )
        .unwrap();
        let conf2 = load_client_configuration(file2.path()).unwrap();
        assert_eq!(conf2.embeddings_server().as_deref(), Some("a"));
    }

    #[test]
    fn adds_and_modifies_mcp_profile_without_touching_other_sections() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "[orangu]\nserver = main\n\n[main]\nendpoint = http://localhost:8100/v1\nmodel = model\n").unwrap();
        let words = |line: &str| McpTransport::from_words(&split_words(line).unwrap()).unwrap();
        let http = words("http://localhost:8101/mcp");
        add_mcp_server(file.path(), "filesystem", &http).unwrap();
        let config = load_client_configuration(file.path()).unwrap();
        assert_eq!(config.mcp_servers["filesystem"].transport, http);

        let stdio = words("npx -y \"server fs\"");
        modify_mcp_server(file.path(), "filesystem", &stdio).unwrap();
        let config = load_client_configuration(file.path()).unwrap();
        assert_eq!(config.mcp_servers["filesystem"].transport, stdio);

        // A new command keeps the token and directory already configured.
        let contents = std::fs::read_to_string(file.path()).unwrap();
        std::fs::write(
            file.path(),
            contents.replace(
                "[mcp.filesystem]\n",
                "[mcp.filesystem]\nenv = TOKEN=t\ncwd = sub\n",
            ),
        )
        .unwrap();
        let args = words("npx -y other --channel #dev");
        modify_mcp_server(file.path(), "filesystem", &args).unwrap();
        let config = load_client_configuration(file.path()).unwrap();
        assert_eq!(
            config.mcp_servers["filesystem"].transport,
            McpTransport::Stdio {
                command: "npx".into(),
                args: ["-y", "other", "--channel", "#dev"]
                    .map(String::from)
                    .to_vec(),
                env: vec![("TOKEN".into(), "t".into())],
                cwd: Some(PathBuf::from("sub")),
            }
        );

        modify_mcp_server(
            file.path(),
            "filesystem",
            &words("http://localhost:8102/mcp"),
        )
        .unwrap();
        let contents = std::fs::read_to_string(file.path()).unwrap();
        assert!(contents.contains("[main]"));
        assert!(contents.contains("endpoint = http://localhost:8102/mcp"));
        assert!(!contents.contains("command") && !contents.contains("args"));
        assert!(!contents.contains("env") && !contents.contains("cwd"));
    }

    #[test]
    fn parses_explicit_short_http_mcp_server_profile() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(
            file,
            "[orangu]\nserver = orangu-server\n\n[orangu-server]\nendpoint = http://localhost:11434/v1\nmodel = model\n\n[qwen-server]\nendpoint = https://example.invalid/v1\nmodel = web-model\n\n[pgmoneta]\nmcp = true\nendpoint = http://localhost:8100/mcp\napproval_mode = writes\n"
        )
        .unwrap();
        let config = load_client_configuration(file.path()).unwrap();
        assert_eq!(config.llms.len(), 2);
        let mcp = &config.mcp_servers["pgmoneta"];
        assert_eq!(
            mcp.transport,
            McpTransport::Http {
                endpoint: "http://localhost:8100/mcp".into()
            }
        );
        assert_eq!(mcp.approval_mode, McpApprovalMode::Writes);
    }
}
