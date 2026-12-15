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

use crate::{
    config::LlmConfiguration,
    llm::{ChatMessage, LlmResponse, OpenAiClient, SlotRegistry, StreamMetrics},
    tools::ToolExecutor,
};
use anyhow::{Result, anyhow};

/// What a summarising pass asks the model — see [`ChatSession::summarise`].
const SUMMARY_REQUEST: &str = "The conversation is near the end of the context. Write a summary of \
everything above that a continuation of this work needs: the task and what the user asked for, \
decisions made and why, files read or changed and what changed in them, commands run and what \
they showed, and what is still to do. Be specific: names, paths, values. Do not call a tool; \
answer with the summary alone.";

/// What heads the summary in the transcript, so the model reads it as the
/// earlier turns it stands for.
const SUMMARY_HEADER: &str = "[Summary of the earlier conversation, which it replaces]";

/// A transcript's size in bytes: each message's text and its tool calls'
/// arguments.
fn transcript_bytes(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            m.content.len()
                + m.tool_calls.as_ref().map_or(0, |calls| {
                    calls
                        .iter()
                        .map(|c| {
                            c.function.name.len()
                                + serde_json::to_string(&c.function.arguments)
                                    .map_or(0, |a| a.len())
                        })
                        .sum()
                })
        })
        .sum()
}

/// The user's answer to an MCP tool call that asks for approval.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolApproval {
    Allow,
    /// Refused, with the user's reason for the model when they gave one.
    Deny(Option<String>),
}

impl ToolApproval {
    /// The tool result a refused call returns to the model.
    fn denial(reason: Option<&str>) -> String {
        match reason.map(str::trim).filter(|reason| !reason.is_empty()) {
            Some(reason) => format!("error: the user denied this MCP tool call: {reason}"),
            None => "error: MCP tool call denied by user".to_string(),
        }
    }
}

/// Asks the user, the way an MCP call is approved, before a `run_agent` call
/// starts stdio servers a project agent file defines. A refusal leaves the
/// agent to run without them.
fn approve_agent_servers(
    tools: &ToolExecutor,
    call: &crate::llm::ToolCall,
    ask: &mut impl FnMut(&crate::llm::ToolCall) -> ToolApproval,
) {
    let requests = tools.agent_servers_to_approve(call);
    if !requests.is_empty() {
        let allowed = ask(call) == ToolApproval::Allow;
        tools.decide_agent_servers(&requests, allowed);
    }
}

/// What a message sent in plan mode tells the model.
const PLAN_MODE_NOTE: &str = "[Plan mode: you can read and search but not change anything.      Explore, then call propose_plan with your plan and wait for the user's approval.]";

/// What `propose_plan` returns once the user approves the plan.
const PLAN_APPROVED: &str = "The user approved the plan. Plan mode is off: implement the plan now.";

/// What `propose_plan` returns when the user keeps planning.
fn plan_rejection(feedback: Option<&str>) -> String {
    match feedback.map(str::trim).filter(|feedback| !feedback.is_empty()) {
        Some(feedback) => format!(
            "The user did not approve the plan and is still in plan mode. Their feedback:              {feedback}
Revise the plan and propose it again."
        ),
        None => "The user did not approve the plan and is still in plan mode. Ask what to                  change, or revise the plan and propose it again."
            .to_string(),
    }
}

/// How many subagents of one turn run at the same time. Local inference
/// shares one machine between them, so more would mostly queue.
pub const MAX_PARALLEL_SUBAGENTS: usize = 4;

/// A tool's result as the tool message carries it.
fn render_tool_result(result: Result<String>) -> String {
    match result {
        Ok(result) => result,
        Err(err) => format!("error: {err:#}"),
    }
}

/// Runs `calls` concurrently, at most [`MAX_PARALLEL_SUBAGENTS`] at a time,
/// and returns their results in call order. Each runs on its own clone of
/// `tools` (clones share their state), and is aborted if the turn is.
async fn execute_concurrently(tools: &ToolExecutor, calls: &[crate::llm::ToolCall]) -> Vec<String> {
    let calls = calls
        .iter()
        .map(|call| {
            (
                call.function.name.clone(),
                call.function.arguments.clone().into_iter().collect(),
            )
        })
        .collect();
    let tools = tools.clone();
    run_concurrently(calls, MAX_PARALLEL_SUBAGENTS, move |name, arguments| {
        let tools = tools.clone();
        async move { tools.execute(&name, &arguments).await }
    })
    .await
}

/// What a run of calls that may overlap has in common.
///
/// A run is homogeneous: subagent starts overlap with subagent starts, and
/// read-only calls with read-only calls, but never across the two. A read
/// beside a writer would otherwise see a workspace the model had not asked it
/// to see yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BatchKind {
    Subagents,
    ReadsOnly,
}

/// Whether `call` is local and read-only, so it may overlap another such
/// call. `run_agent` counts only when it lists agents.
fn is_read_only(tools: &ToolExecutor, call: &crate::llm::ToolCall) -> bool {
    tools.parallel_safe(&call.function.name)
        || tools.lists_agents(&call.function.name, &call.function.arguments)
}

/// Whether `call` starts a subagent, as opposed to only listing agents.
fn starts_subagent(tools: &ToolExecutor, call: &crate::llm::ToolCall) -> bool {
    tools.runs_subagent(&call.function.name)
        && !tools.lists_agents(&call.function.name, &call.function.arguments)
}

/// The end (exclusive) of the run starting at `start`, and what the run is,
/// or `None` when that call must run alone.
fn parallel_run(
    tools: &ToolExecutor,
    calls: &[crate::llm::ToolCall],
    start: usize,
) -> Option<(usize, BatchKind)> {
    let first = &calls[start];
    let kind = if starts_subagent(tools, first) {
        BatchKind::Subagents
    } else if is_read_only(tools, first) && !tools.has_agent_hooks() {
        BatchKind::ReadsOnly
    } else {
        return None;
    };

    let mut continued_tasks: Vec<&str> = Vec::new();
    let mut end = start;
    while end < calls.len() {
        let call = &calls[end];
        let same_kind = match kind {
            BatchKind::Subagents => starts_subagent(tools, call),
            BatchKind::ReadsOnly => is_read_only(tools, call),
        };
        if !same_kind {
            break;
        }
        // Two continuations of one task are not independent: the first
        // restart wins and the second finds it running. Keep them in order.
        if call.function.name == "continue_agent" {
            let task = call
                .function
                .arguments
                .get("task")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            if continued_tasks.contains(&task) {
                break;
            }
            continued_tasks.push(task);
        }
        end += 1;
    }
    Some((end, kind))
}

/// Runs `run` on every call, at most `limit` at a time, each as its own
/// task; the rendered results come back in call order. A task that panics
/// becomes an error result rather than taking the turn down.
async fn run_concurrently<F, Fut>(
    calls: Vec<(String, serde_json::Map<String, serde_json::Value>)>,
    limit: usize,
    run: F,
) -> Vec<String>
where
    F: Fn(String, serde_json::Map<String, serde_json::Value>) -> Fut,
    Fut: std::future::Future<Output = Result<String>> + Send + 'static,
{
    let permits = std::sync::Arc::new(tokio::sync::Semaphore::new(limit.max(1)));
    let mut running = tokio::task::JoinSet::new();
    let mut indices = std::collections::HashMap::new();
    let count = calls.len();
    for (index, (name, arguments)) in calls.into_iter().enumerate() {
        let permits = permits.clone();
        let call = run(name, arguments);
        let handle = running.spawn(async move {
            let _permit = permits.acquire_owned().await;
            render_tool_result(call.await)
        });
        indices.insert(handle.id(), index);
    }
    let mut results = vec![None; count];
    while let Some(joined) = running.join_next_with_id().await {
        match joined {
            Ok((id, rendered)) => {
                if let Some(&index) = indices.get(&id) {
                    results[index] = Some(rendered);
                }
            }
            Err(err) => {
                if let Some(&index) = indices.get(&err.id()) {
                    results[index] = Some(format!("error: subagent failed: {err}"));
                }
            }
        }
    }
    results
        .into_iter()
        .map(|rendered| rendered.unwrap_or_else(|| "error: subagent did not finish".to_string()))
        .collect()
}

/// The contextual fragment compaction expires: a snapshot of the working tree
/// that was worth its tokens on the turn it announced and worth nothing after.
const WORLD_STATE_TAG: &str = "world_state_changes";

/// The opening-tag prefix, used as a cheap "is there anything to strip here"
/// test before doing any real work.
const FRAGMENT_OPEN: &str = "<world_state_changes";

/// What an evicted tool output is replaced with. Compared against as well as
/// written, so a second compaction pass does not count an already-evicted
/// message as more bytes it could reclaim.
const EVICTED_TOOL_OUTPUT: &str = "[Tool output evicted to save tokens]";

/// Replace a `<tag>…</tag>` contextual fragment inside `content` with a short
/// stub, in place. Matches [`crate::context::fragments::ContextualFragment`]'s
/// rendering, including the attribute form (`<tag k="v">`).
///
/// Only whole, well-formed fragments are touched; anything else is left
/// exactly as it was, so a user message that merely mentions the tag name is
/// never mangled.
fn strip_stale_fragment(content: &mut String, tag: &str) {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::with_capacity(content.len());
    let mut rest = content.as_str();
    let mut stripped = false;
    while let Some(start) = rest.find(&open) {
        // The opening tag must actually end (`>`) before the closing tag does.
        let after = &rest[start..];
        let Some(head_end) = after.find('>') else {
            break;
        };
        let Some(end) = after.find(&close) else { break };
        if end < head_end {
            break;
        }
        out.push_str(&rest[..start]);
        out.push_str(&format!("[{tag} from an earlier turn, dropped]"));
        rest = &after[end + close.len()..];
        stripped = true;
    }
    if stripped {
        out.push_str(rest);
        *content = out;
    }
}

pub struct ChatSession {
    messages: Vec<ChatMessage>,
    /// Cached LLM client, reused across prompts so the underlying HTTP
    /// connection pool survives between requests. Rebuilt only when the
    /// profile fields that shape the client change.
    client: Option<(ClientKey, OpenAiClient)>,

    /// The `id_slot` registry to pin this session's requests through, set via
    /// [`Self::with_slots`]. `None` (the default) means this session never
    /// pins a slot — the right choice for scratch/one-shot sessions
    /// (`/auto_review`, `explorer.rs`, tests) that gain nothing from it and
    /// would otherwise each pay a redundant `/props` probe.
    slots: Option<SlotRegistry>,
    /// This session's currently assigned slot, and the endpoint it was
    /// assigned for — re-resolved by [`Self::ensure_slot_assigned`] whenever
    /// the profile's endpoint changes (e.g. after `/server`).
    assigned_slot: Option<u32>,
    assigned_slot_endpoint: Option<String>,
    /// A plain client used only for the (at most once per endpoint) `/props`
    /// probe behind slot assignment — distinct from `client`'s
    /// [`OpenAiClient`], which is rebuilt on profile changes and not exposed.
    probe_client: reqwest::Client,

    pub model_verbosity_override: Option<String>,

    /// See [`Self::keep_turn_when_rounds_run_out`].
    keep_exhausted_turn: bool,

    /// What the context gauge knows: see [`Self::context_gauge`].
    context: ContextState,
}

/// How full this conversation's context is, as far as the server has said.
#[derive(Clone, Default)]
struct ContextState {
    /// Tokens the last response read and wrote.
    used: Option<u64>,
    /// `used` was scaled after a compaction rather than counted.
    estimated: bool,
    /// The endpoint `limit` was asked of, and what it answered.
    limit: Option<(String, Option<u64>)>,
    /// The "context is filling up" notice was shown, and is not shown again
    /// until the conversation drops below the warning level.
    warned: bool,
}

/// The subset of [`LlmConfiguration`] that the [`OpenAiClient`] is built from.
/// Two profiles producing the same key yield an interchangeable client.
#[derive(PartialEq, Eq)]
struct ClientKey {
    endpoint: String,
    model: String,
    api_key: Option<String>,
    request_timeout_seconds: u64,
    code_max_tokens: u32,
}

impl ClientKey {
    fn from_profile(profile: &LlmConfiguration) -> Self {
        Self {
            endpoint: profile.endpoint.clone(),
            model: profile.model.clone(),
            api_key: profile.api_key.clone(),
            request_timeout_seconds: profile.request_timeout_seconds,
            code_max_tokens: profile.code_max_tokens,
        }
    }
}

impl ChatSession {
    pub fn new(system_prompt: &str) -> Self {
        Self {
            messages: vec![ChatMessage::system(system_prompt)],
            client: None,
            slots: None,
            assigned_slot: None,
            assigned_slot_endpoint: None,
            probe_client: reqwest::Client::new(),

            model_verbosity_override: None,
            keep_exhausted_turn: false,
            context: ContextState::default(),
        }
    }

    /// How full the context is: the last response's tokens against the
    /// server's context size. `None` before the first response.
    pub fn context_gauge(&self) -> Option<crate::tui::context_gauge::ContextGauge> {
        let used = self.context.used?;
        Some(crate::tui::context_gauge::ContextGauge {
            used,
            limit: self.context.limit.as_ref().and_then(|(_, limit)| *limit),
            estimated: self.context.estimated,
        })
    }

    /// The gauge for a response that read and wrote `usage`, against what
    /// this session knows of the context size.
    pub fn context_gauge_for(
        &self,
        usage: crate::llm::TokenUsage,
    ) -> crate::tui::context_gauge::ContextGauge {
        crate::tui::context_gauge::ContextGauge {
            used: usage.prompt.saturating_add(usage.completion),
            limit: self.context.limit.as_ref().and_then(|(_, limit)| *limit),
            estimated: false,
        }
    }

    /// Records what a finished turn's last response read and wrote, which is
    /// what the conversation now holds.
    pub fn note_usage(&mut self, usage: crate::llm::TokenUsage) {
        self.context.used = Some(usage.prompt.saturating_add(usage.completion));
        self.context.estimated = false;
        self.rearm_context_warning();
    }

    /// Asks `profile`'s server for its context size once per endpoint, from
    /// `GET /props`. A server without it leaves the gauge without a limit.
    pub async fn learn_context_size(&mut self, profile: &LlmConfiguration) {
        if self
            .context
            .limit
            .as_ref()
            .is_some_and(|(endpoint, _)| *endpoint == profile.endpoint)
        {
            return;
        }
        let limit = crate::llm::probe_context_size(
            &self.probe_client,
            &profile.endpoint,
            profile.api_key.as_deref(),
        )
        .await;
        self.context.limit = Some((profile.endpoint.clone(), limit));
    }

    /// Whether the "context is filling up" notice is due: the gauge is at its
    /// warning level and the notice has not been shown since it got there.
    pub fn take_context_warning(&mut self) -> bool {
        let due = !self.context.warned && self.context_gauge().is_some_and(|gauge| gauge.is_high());
        self.context.warned |= due;
        due
    }

    fn rearm_context_warning(&mut self) {
        if !self.context_gauge().is_some_and(|gauge| gauge.is_high()) {
            self.context.warned = false;
        }
    }

    /// Drops what compaction can drop — stale working-tree snapshots and old
    /// tool output — now, whatever it reclaims. Returns the transcript's
    /// bytes before and after; the gauge scales its count to match until the
    /// next response counts it again.
    pub fn compact_now(&mut self) -> (usize, usize) {
        let bytes = |messages: &[ChatMessage]| -> usize {
            messages.iter().map(|message| message.content.len()).sum()
        };
        let before = bytes(&self.messages);
        self.apply_compaction();
        let after = bytes(&self.messages);
        if after < before
            && let Some(used) = self.context.used
        {
            self.context.used = Some((used as u128 * after as u128 / before as u128) as u64);
            self.context.estimated = true;
            self.rearm_context_warning();
        }
        (before, after)
    }

    /// The share of the context the turns a summary keeps word for word may
    /// take: a quarter.
    const SUMMARY_KEEP_DIVISOR: u64 = 4;

    /// The longest summary asked for, in tokens.
    const SUMMARY_MAX_TOKENS: u32 = 2048;

    /// Tokens a transcript of `bytes` holds, from what the server last
    /// counted for the whole transcript; four bytes a token before it has.
    fn tokens_of_bytes(&self, bytes: usize) -> u64 {
        let total = transcript_bytes(&self.messages);
        match self.context.used {
            Some(used) if total > 0 => (bytes as u128 * used as u128 / total as u128) as u64,
            _ => bytes as u64 / 4,
        }
    }

    /// Where a summary's kept turns begin: the earliest user message from
    /// which the rest of the transcript fits `keep` tokens — and the last
    /// user message whatever it costs, so the conversation still ends in a
    /// whole turn. `None` when that leaves nothing before it to summarise.
    fn summary_split(&self, keep: u64) -> Option<usize> {
        let users: Vec<usize> = (1..self.messages.len())
            .filter(|&i| self.messages[i].role == "user")
            .collect();
        let fits = |&i: &usize| self.tokens_of_bytes(transcript_bytes(&self.messages[i..])) <= keep;
        let split = users
            .iter()
            .copied()
            .find(fits)
            .or_else(|| users.last().copied())?;
        (split > 1).then_some(split)
    }

    /// Replaces the earlier turns of the conversation with a summary the
    /// model writes of them, keeping the system prompt and the latest turns —
    /// as many as fit a quarter of the context — word for word.
    ///
    /// The summary is asked for in the conversation itself, with its own
    /// system prompt and tools, so the request extends what the server has
    /// already processed and costs only the question and the answer. An
    /// answer that is a tool call, or empty, or an error leaves the
    /// transcript as it was. Returns the gauge's tokens before and after, or
    /// `None` when nothing was summarised.
    pub async fn summarise(
        &mut self,
        profile: &LlmConfiguration,
        tools: &ToolExecutor,
    ) -> Result<Option<(u64, u64)>> {
        let Some(limit) = self.context_gauge().and_then(|gauge| gauge.limit) else {
            return Ok(None);
        };
        let Some(split) = self.summary_split(limit / Self::SUMMARY_KEEP_DIVISOR) else {
            return Ok(None);
        };
        let probe_client = self.probe_client.clone();
        let id_slot = self.ensure_slot_assigned(profile, &probe_client).await;
        let client = OpenAiClient::from_profile(profile)?
            .with_max_tokens(Self::SUMMARY_MAX_TOKENS)
            .with_id_slot(id_slot);
        let mut asked = self.messages.clone();
        asked.push(ChatMessage::user(SUMMARY_REQUEST));
        let summary = match client
            .chat(
                &asked,
                &tools.definitions(),
                &mut |_: &str| {},
                &mut |_: StreamMetrics| {},
            )
            .await?
        {
            LlmResponse::Text(text) if !text.trim().is_empty() => text,
            _ => return Ok(None),
        };
        let before = self.context.used.unwrap_or_default();
        let before_bytes = transcript_bytes(&self.messages);
        let mut kept = self.messages.split_off(split);
        self.messages.truncate(1);
        kept[0].content = format!(
            "{SUMMARY_HEADER}\n\n{}\n\n---\n\n{}",
            summary.trim(),
            kept[0].content
        );
        self.messages.extend(kept);
        let after_bytes = transcript_bytes(&self.messages);
        let after = (before as u128 * after_bytes as u128 / before_bytes.max(1) as u128) as u64;
        self.context.used = Some(after);
        self.context.estimated = true;
        self.rearm_context_warning();
        Ok(Some((before, after)))
    }

    /// Keeps a turn that runs out of `max_tool_rounds` in the transcript
    /// instead of rolling it back, so the model can still be asked what it
    /// got done: a subagent's partial answer.
    pub fn keep_turn_when_rounds_run_out(mut self) -> Self {
        self.keep_exhausted_turn = true;
        self
    }

    /// A request that primes the server's prefix cache with this session's
    /// opening — its system prompt and `tool_definitions` — before the first
    /// turn: the messages a first turn sends, with the user's text empty and
    /// one token asked for. The rendered prompt then matches the first real
    /// turn's up to where the user's words begin, so the server's shared KV
    /// pages hold all of it when that turn arrives. On the CIX P1 that opening
    /// is ~1900 tokens and ~9 s of prefill.
    ///
    /// Returned as a future owning everything it needs, for the caller to
    /// spawn while the user types; its answer is dropped, and it touches
    /// nothing in this session. Not pinned to a slot: prefix pages are shared
    /// by every slot.
    pub fn prime_request(
        &self,
        profile: &LlmConfiguration,
        tool_definitions: Vec<crate::llm::ToolDefinition>,
    ) -> Result<impl std::future::Future<Output = ()> + Send + 'static> {
        let client = OpenAiClient::from_profile(profile)?.with_max_tokens(1);
        let mut messages = self.messages.clone();
        messages.push(ChatMessage::user(""));
        Ok(async move {
            let _ = client
                .chat(&messages, &tool_definitions, |_| {}, |_| {})
                .await;
        })
    }

    /// Attach a shared [`SlotRegistry`] so this session's requests pin to a
    /// specific orangu-server `id_slot`. Only the interactive per-tab session
    /// should call this — see the `slots` field doc.
    pub fn with_slots(mut self, slots: SlotRegistry) -> Self {
        self.slots = Some(slots);
        self
    }

    pub fn assigned_slot(&self) -> Option<u32> {
        self.assigned_slot
    }

    /// (Re)resolve `assigned_slot` for `profile`'s endpoint if a
    /// [`SlotRegistry`] is attached and the endpoint changed since the last
    /// assignment (e.g. a `/server` switch). A no-op returning `None` when no
    /// registry is attached. Called automatically by [`Self::prompt`] /
    /// [`Self::prompt_without_tools`]; Feature C's tab-activate/resume path
    /// calls it explicitly to resolve a slot before attempting a restore.
    pub async fn ensure_slot_assigned(
        &mut self,
        profile: &LlmConfiguration,
        client: &reqwest::Client,
    ) -> Option<u32> {
        let slots = self.slots.as_ref()?;
        if self.assigned_slot_endpoint.as_deref() != Some(profile.endpoint.as_str()) {
            self.assigned_slot = slots
                .assign_slot(client, &profile.endpoint, profile.api_key.as_deref())
                .await;
            self.assigned_slot_endpoint = Some(profile.endpoint.clone());
        }
        self.assigned_slot
    }

    /// Reacts to a server rejecting this session's pinned `id_slot`: forget
    /// what the endpoint was thought to have, re-resolve, and report the slot
    /// to retry with.
    ///
    /// `None` when there is nothing to retry differently — no registry, or the
    /// re-probe landed on the same slot — and the caller should let the error
    /// stand rather than send the same request twice.
    ///
    /// Behind an `orangu-coordinator` this is not a rare correction: one
    /// endpoint fronts several servers whose slot counts differ, `GET /props`
    /// answers for whichever was active when it was asked, and the *rejection*
    /// is the only statement of fact about the server actually serving this
    /// request. Left uncorrected it fails one request per session — for
    /// `/auto_review`, that was its whole-change conclusion, every run.
    async fn reassign_slot_after_rejection(
        &mut self,
        profile: &LlmConfiguration,
        previous: Option<u32>,
    ) -> Option<u32> {
        let slots = self.slots.clone()?;
        slots.forget(&profile.endpoint);
        self.assigned_slot = None;
        self.assigned_slot_endpoint = None;
        let probe_client = self.probe_client.clone();
        let next = self.ensure_slot_assigned(profile, &probe_client).await;
        (next != previous).then_some(next).flatten()
    }

    /// Replace this session's system prompt, in the system message where it
    /// belongs.
    ///
    /// Mid-conversation this used to *append* the new prompt as a **user**
    /// message prefixed `[System Update]`. That kept the server's prefix cache
    /// intact, which is the one thing it had going for it, and was wrong in
    /// every other way: the model was handed its own instructions in the
    /// user's voice, the original system message still carried the superseded
    /// prompt so the two contradicted each other, and a second `/verbosity`
    /// appended a third copy.
    ///
    /// Rewriting message zero does cost a re-prefill of the whole
    /// conversation — see [`Self::compact_transcript`] for why that is not
    /// done lightly. It is affordable here because of *when* this runs: only
    /// from `/server` and `/verbosity`,
    /// both explicit one-off commands. `/server` changes the endpoint, so that
    /// server's cache is cold regardless and the rewrite is free; `/verbosity`
    /// pays once, for a command whose entire purpose is to change how the
    /// model behaves from here on.
    ///
    /// An unchanged prompt is left strictly alone, so re-selecting the server
    /// you are already on — which `/server` explicitly supports — costs
    /// nothing.
    ///
    /// Appending a real `system` message instead was the other candidate and
    /// is not portable: several widely-used templates (Mistral's among them)
    /// call `raise_exception` on any system message that is not the first,
    /// which would turn a `/verbosity` into a failed request.
    pub fn set_system_prompt(&mut self, prompt: &str) {
        match self.messages.first_mut() {
            Some(message) if message.role == "system" => {
                if message.content != prompt {
                    message.content = prompt.to_string();
                }
            }
            _ => self.messages.insert(0, ChatMessage::system(prompt)),
        }
    }

    /// Ends the system prompt with the line asking for answers in `code`, or
    /// takes that line away.
    pub fn set_reply_language(&mut self, code: Option<&str>) {
        let current = match self.messages.first() {
            Some(message) if message.role == "system" => message.content.as_str(),
            _ => "",
        };
        let prompt = crate::speech::with_reply_line(current, code);
        if prompt != current {
            self.set_system_prompt(&prompt);
        }
    }

    pub fn clear(&mut self, system_prompt: &str) {
        self.messages.clear();
        self.messages.push(ChatMessage::system(system_prompt));
        self.context = ContextState {
            limit: self.context.limit.take(),
            ..ContextState::default()
        };
    }

    pub fn push_user(&mut self, content: &str) {
        self.messages.push(ChatMessage::user(content));
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn restore(&mut self, messages: Vec<ChatMessage>) {
        self.messages = messages;
        self.context.used = None;
        self.context.warned = false;
    }

    /// Carries another session's context state over, for a session rebuilt
    /// from its messages after a cancelled turn.
    pub fn keep_context_of(&mut self, other: &ChatSession) {
        self.context = other.context.clone();
    }

    pub fn checkpoint(&self) -> usize {
        self.messages.len()
    }

    pub fn rollback(&mut self, checkpoint: usize) {
        self.messages.truncate(checkpoint);
    }

    /// Floor on a compaction pass, in tokens: below this there is nothing
    /// worth the disruption, however the ratio below works out. Counted in
    /// tokens, since tokens are what the context holds and a byte of code is
    /// not a byte of prose.
    const COMPACT_MIN_RECLAIM_TOKENS: u64 = 1024;

    /// Compaction runs only when it can reclaim at least this fraction of the
    /// transcript — `2` meaning half of it.
    ///
    /// Compaction is not free on the server side. It rewrites history the
    /// server has already prefilled, and the prefix cache matches on a token-id
    /// *prefix*, so the first rewritten message forces everything after it to
    /// be processed again. Worse, evicting a message **shrinks** it, which drags
    /// the next turn's divergence point back to nearly the start of the
    /// transcript. Compacting whenever something became eligible — one message
    /// per turn, forever — measured **3.5× more prefill** over fourteen
    /// tool-using turns than never compacting at all, with nine consecutive
    /// turns reusing essentially nothing from cache.
    ///
    /// A fixed byte threshold is the wrong shape for this: too low and it is
    /// the old behaviour, too high and eviction never happens and the context
    /// grows without bound. A *ratio* is self-tuning. Paying one whole
    /// re-prefill to halve the transcript means the next pass cannot come due
    /// until it has roughly doubled again, so evictions get geometrically
    /// rarer as a conversation grows instead of arriving every turn.
    const COMPACT_MIN_RECLAIM_RATIO: usize = 2;

    /// Rewrite the transcript to drop what is no longer worth its tokens —
    /// but only once there is enough to drop to justify the re-prefill it
    /// costs. See [`Self::COMPACT_MIN_RECLAIM_RATIO`].
    pub fn compact_transcript(&mut self) {
        let reclaimable = self.compactable_bytes();
        if self.tokens_of_bytes(reclaimable) < Self::COMPACT_MIN_RECLAIM_TOKENS {
            return;
        }
        let transcript: usize = self.messages.iter().map(|m| m.content.len()).sum();
        if reclaimable * Self::COMPACT_MIN_RECLAIM_RATIO < transcript {
            return;
        }
        self.apply_compaction();
    }

    /// What [`Self::apply_compaction`] would remove, in bytes, without
    /// touching anything.
    fn compactable_bytes(&self) -> usize {
        let mut total = 0usize;
        let mut user_turns = 0;
        for msg in self.messages.iter().rev() {
            if msg.role == "user" {
                user_turns += 1;
                // Cheap gate first: only a message that actually carries a
                // fragment is worth copying to measure.
                if msg.content.contains(FRAGMENT_OPEN) {
                    let mut copy = msg.content.clone();
                    strip_stale_fragment(&mut copy, WORLD_STATE_TAG);
                    total += msg.content.len().saturating_sub(copy.len());
                }
            } else if Self::is_evictable_tool(msg, user_turns) {
                total += msg.content.len() - EVICTED_TOOL_OUTPUT.len();
            }
        }
        total
    }

    fn is_evictable_tool(msg: &ChatMessage, user_turns: usize) -> bool {
        msg.role == "tool"
            && user_turns > 3
            && msg.content.len() > 500
            && msg.content != EVICTED_TOOL_OUTPUT
    }

    fn apply_compaction(&mut self) {
        let mut user_turns = 0;
        for msg in self.messages.iter_mut().rev() {
            if msg.role == "user" {
                user_turns += 1;
                // A `world_state_changes` fragment describes what the working
                // tree looked like at one moment. It is worth its tokens on
                // the turn it announces and worth nothing afterwards — but
                // being part of a user message, nothing ever removed it, so
                // every turn's snapshot stayed in the transcript for the rest
                // of the session and was re-sent forever. A session that once
                // took an oversized fragment could not recover from it, even
                // after the code that produced it was fixed.
                //
                // Every user message present here is from an earlier turn:
                // compaction runs *before* [`Self::prompt`] appends the one
                // being sent now, so there is no live fragment to protect.
                strip_stale_fragment(&mut msg.content, WORLD_STATE_TAG);
            } else if Self::is_evictable_tool(msg, user_turns) {
                msg.content = EVICTED_TOOL_OUTPUT.to_string();
            }
        }
    }

    /// One-shot prompt with no tool definitions and a capped response length:
    /// a single chat round. The model cannot start tool-call rounds and cannot
    /// generate unbounded output — for requests whose prompt is self-contained
    /// (the content to work on is inline), such as `/auto_review`.
    ///
    /// `on_text_delta` and `on_stream_metrics` are forwarded to the streaming
    /// client, which fires them as the response arrives — they drive the live
    /// status display. The complete text is also returned at the end.
    /// A `max_response_tokens` of `0` disables the cap.
    pub async fn prompt_without_tools<F, G>(
        &mut self,
        user_input: &str,
        profile: &LlmConfiguration,
        max_response_tokens: u32,
        mut on_text_delta: F,
        mut on_stream_metrics: G,
    ) -> Result<String>
    where
        F: FnMut(&str),
        G: FnMut(StreamMetrics),
    {
        let probe_client = self.probe_client.clone();
        let id_slot = self.ensure_slot_assigned(profile, &probe_client).await;
        // Built per call rather than cached: the cached client is keyed for
        // the tool-enabled flow and carries that flow's response cap, not
        // this request's.
        let client = OpenAiClient::from_profile(profile)?
            .with_max_tokens(max_response_tokens)
            .with_id_slot(id_slot);
        let checkpoint = self.checkpoint();
        self.messages.push(ChatMessage::user(user_input));
        let mut outcome = client
            .chat(
                &self.messages,
                &[],
                &mut on_text_delta,
                &mut on_stream_metrics,
            )
            .await;
        // A slot this server does not have is the one failure worth resending
        // for: nothing was generated, the request is untouched, and the server
        // has just said what is wrong with it. See
        // `reassign_slot_after_rejection`.
        if let Err(err) = &outcome
            && crate::llm::is_slot_out_of_range(&format!("{err:#}"))
            && let Some(retry_slot) = self.reassign_slot_after_rejection(profile, id_slot).await
        {
            let client = OpenAiClient::from_profile(profile)?
                .with_max_tokens(max_response_tokens)
                .with_id_slot(Some(retry_slot));
            outcome = client
                .chat(
                    &self.messages,
                    &[],
                    &mut on_text_delta,
                    &mut on_stream_metrics,
                )
                .await;
        }
        match outcome {
            Ok(LlmResponse::Text(text)) => {
                self.messages.push(ChatMessage::assistant(&text));
                Ok(text)
            }
            Ok(LlmResponse::ToolCalls(_)) => {
                self.rollback(checkpoint);
                Err(anyhow!("the model attempted a tool call without tools"))
            }
            Err(err) => {
                self.rollback(checkpoint);
                Err(err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn prompt<F, G, H, I, J>(
        &mut self,
        user_input: &str,
        profile: &LlmConfiguration,
        tools: &ToolExecutor,
        mut on_text_delta: F,
        mut on_stream_metrics: G,
        mut on_tool_running: H,
        mut on_tool_call: I,
        mut on_mcp_approval: J,
    ) -> Result<String>
    where
        F: FnMut(&str),
        G: FnMut(StreamMetrics),
        H: FnMut(bool),
        I: FnMut(&crate::llm::ToolCall),
        J: FnMut(&crate::llm::ToolCall) -> ToolApproval,
    {
        self.compact_transcript();
        // Subagents this turn starts talk to the same connection.
        tools.set_active_profile(profile);

        let key = ClientKey::from_profile(profile);
        if self
            .client
            .as_ref()
            .is_none_or(|(cached, _)| *cached != key)
        {
            self.client = Some((key, OpenAiClient::from_profile(profile)?));
        }
        let probe_client = self.probe_client.clone();
        let id_slot = self.ensure_slot_assigned(profile, &probe_client).await;
        // Cheap clone: shares the underlying reqwest connection pool.
        // `id_slot` is applied to the clone, not the cached client, since the
        // assignment can change (e.g. after `/server`) without invalidating
        // the connection pool `ClientKey` intentionally leaves it out of.
        let client = self
            .client
            .as_ref()
            .expect("client populated above")
            .1
            .clone()
            .with_id_slot(id_slot);
        let mut tool_definitions = tools.definitions();
        let checkpoint = self.checkpoint();
        if tools.requires_plan_approval(crate::tools::PROPOSE_PLAN) {
            self.messages.push(ChatMessage::user(&format!(
                "{user_input}

{PLAN_MODE_NOTE}"
            )));
        } else {
            self.messages.push(ChatMessage::user(user_input));
        }

        // `mut`: a server that rejects this session's pinned slot gets one
        // more attempt through a client pinned to a slot it does have — see
        // `reassign_slot_after_rejection`. Only the first round can hit it (a
        // rejection generates nothing, so no round is ever completed by one),
        // and the flag makes that literal rather than incidental.
        let mut client = client;
        let mut slot_retried = false;
        for _ in 0..profile.max_tool_rounds {
            match client
                .chat(
                    &self.messages,
                    &tool_definitions,
                    &mut on_text_delta,
                    &mut on_stream_metrics,
                )
                .await
            {
                Ok(response) => match response {
                    LlmResponse::Text(text) => {
                        self.messages.push(ChatMessage::assistant(&text));
                        return Ok(text);
                    }
                    LlmResponse::ToolCalls(tool_calls) => {
                        self.messages
                            .push(ChatMessage::assistant_tool_calls(tool_calls.clone()));

                        on_tool_running(true);
                        let mut index = 0;
                        while index < tool_calls.len() {
                            // Consecutive calls of one kind are independent
                            // of each other: subagent starts, or read-only
                            // tools. Run those together; everything else
                            // runs in order, as the model asked.
                            if let Some((run_end, _)) = parallel_run(tools, &tool_calls, index)
                                && run_end - index >= 2
                            {
                                let batch = &tool_calls[index..run_end];
                                for tool_call in batch {
                                    on_tool_call(tool_call);
                                    approve_agent_servers(tools, tool_call, &mut on_mcp_approval);
                                }
                                let results = execute_concurrently(tools, batch).await;
                                for (tool_call, rendered) in batch.iter().zip(results) {
                                    self.messages
                                        .push(ChatMessage::tool_result(&tool_call.id, &rendered));
                                }
                                index = run_end;
                                continue;
                            }

                            let tool_call = &tool_calls[index];
                            index += 1;
                            on_tool_call(tool_call);
                            approve_agent_servers(tools, tool_call, &mut on_mcp_approval);
                            if tools.requires_plan_approval(&tool_call.function.name) {
                                let rendered = match on_mcp_approval(tool_call) {
                                    ToolApproval::Allow => {
                                        tools.set_plan_mode(false);
                                        tool_definitions = tools.definitions();
                                        PLAN_APPROVED.to_string()
                                    }
                                    ToolApproval::Deny(reason) => plan_rejection(reason.as_deref()),
                                };
                                self.messages
                                    .push(ChatMessage::tool_result(&tool_call.id, &rendered));
                                continue;
                            }
                            let approval = if tools.requires_mcp_approval(&tool_call.function.name)
                            {
                                on_mcp_approval(tool_call)
                            } else {
                                ToolApproval::Allow
                            };
                            let rendered = if let ToolApproval::Deny(reason) = &approval {
                                ToolApproval::denial(reason.as_deref())
                            } else {
                                render_tool_result(
                                    tools
                                        .execute(
                                            &tool_call.function.name,
                                            &tool_call
                                                .function
                                                .arguments
                                                .clone()
                                                .into_iter()
                                                .collect(),
                                        )
                                        .await,
                                )
                            };

                            self.messages
                                .push(ChatMessage::tool_result(&tool_call.id, &rendered));
                        }
                        if let Some(report) = tools.check_edits().await
                            && let Some(last) = self.messages.last_mut()
                            && last.role == "tool"
                        {
                            last.content.push_str("\n\n");
                            last.content.push_str(&report);
                        }
                        on_tool_running(false);
                    }
                },
                Err(err) => {
                    // A slot this server does not have: nothing was
                    // generated, the conversation is untouched, and the
                    // server has just said what is wrong with the request.
                    // Re-resolve and send it once more.
                    if !slot_retried
                        && crate::llm::is_slot_out_of_range(&format!("{err:#}"))
                        && let Some(retry_slot) =
                            self.reassign_slot_after_rejection(profile, id_slot).await
                    {
                        slot_retried = true;
                        client = client.with_id_slot(Some(retry_slot));
                        continue;
                    }
                    self.rollback(checkpoint);
                    return Err(err);
                }
            }
        }

        if !self.keep_exhausted_turn {
            self.rollback(checkpoint);
        }
        Err(anyhow::Error::new(RoundsExhausted {
            max: profile.max_tool_rounds,
        }))
    }
}

/// [`ChatSession::prompt`] used every round `max_tool_rounds` allows without
/// the model finishing. Whether the turn is still in the transcript depends
/// on [`ChatSession::keep_turn_when_rounds_run_out`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoundsExhausted {
    pub max: usize,
}

impl std::fmt::Display for RoundsExhausted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "model exceeded the configured max_tool_rounds ({})",
            self.max
        )
    }
}

impl std::error::Error for RoundsExhausted {}

#[cfg(test)]
mod tests {
    use super::{BatchKind, ChatSession, parallel_run, run_concurrently, strip_stale_fragment};
    use crate::config::LlmConfiguration;
    use crate::context::fragments::ContextualFragment;
    use crate::test_support::serve_chat_responses;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// The turn a fragment announces is the only turn it is worth anything
    /// on. Left in place it was re-sent for the rest of the session, so a
    /// session that once took an oversized one could never recover — which is
    /// exactly what a persisted, auto-resumed session did.
    ///
    /// The ordering here is the one [`ChatSession::prompt`] uses: compact the
    /// transcript, *then* append this turn. That is what makes "every
    /// fragment still in the history is stale" true.
    fn usage(prompt: u64, completion: u64) -> crate::llm::TokenUsage {
        crate::llm::TokenUsage { prompt, completion }
    }

    #[test]
    fn the_gauge_counts_the_last_response_and_warns_once() {
        let mut session = ChatSession::new("system");
        assert_eq!(
            session.context_gauge(),
            None,
            "nothing known before a reply"
        );
        session.context.limit = Some(("http://server".to_string(), Some(1_000)));

        session.note_usage(usage(500, 100));
        let gauge = session.context_gauge().unwrap();
        assert_eq!((gauge.used, gauge.limit), (600, Some(1_000)));
        assert!(!session.take_context_warning(), "60% is below the warning");

        session.note_usage(usage(800, 50));
        assert!(session.take_context_warning(), "85% warns");
        session.note_usage(usage(820, 50));
        assert!(!session.take_context_warning(), "and only once");

        // Dropping below the warning level and climbing back warns again.
        session.note_usage(usage(300, 0));
        session.note_usage(usage(900, 0));
        assert!(session.take_context_warning());

        session.clear("system");
        assert_eq!(session.context_gauge(), None);
        assert!(
            session.context.limit.is_some(),
            "clear keeps the context size"
        );
    }

    #[test]
    fn compacting_now_scales_the_count_until_the_next_reply() {
        let mut session = ChatSession::new("system");
        session.push_user("old question");
        session.messages.push(crate::llm::ChatMessage::tool_result(
            "call",
            &"x".repeat(10_000),
        ));
        for turn in 0..4 {
            session.push_user(&format!("question {turn}"));
            session
                .messages
                .push(crate::llm::ChatMessage::assistant("answer"));
        }
        session.note_usage(usage(4_000, 0));

        let (before, after) = session.compact_now();
        assert!(after < before / 4, "the old tool output was dropped");
        let gauge = session.context_gauge().unwrap();
        assert!(gauge.estimated);
        assert!(
            gauge.used < 1_000,
            "scaled with the transcript: {}",
            gauge.used
        );

        let (again_before, again_after) = session.compact_now();
        assert_eq!(again_before, again_after, "nothing left to drop");

        session.note_usage(usage(700, 10));
        assert!(!session.context_gauge().unwrap().estimated);
    }

    #[test]
    fn an_earlier_turns_world_state_fragment_is_dropped_on_the_next_turn() {
        let fragment = ContextualFragment::new("world_state_changes", &"x".repeat(100_000));
        let mut session = ChatSession::new("system");
        session.push_user(&format!("{}\n\nfirst question", fragment.render()));
        session
            .messages
            .push(crate::llm::ChatMessage::assistant("ok"));

        session.compact_transcript();
        session.push_user(&format!("{}\n\nsecond question", fragment.render()));

        let first = &session.messages()[1].content;
        assert!(!first.contains("xxxx"), "earlier fragment survived");
        assert!(first.contains("first question"), "the question was lost");
        assert!(first.contains("[world_state_changes from an earlier turn, dropped]"));

        // This turn's fragment is the live one and must reach the model.
        let newest = &session.messages()[3].content;
        assert!(newest.contains("xxxx"), "the live fragment was dropped");
        assert!(newest.contains("second question"));
    }

    /// The case that was actually on disk: a single resumed turn carrying a
    /// huge fragment, with nothing after it. It must be recoverable.
    #[test]
    fn a_resumed_session_recovers_from_one_oversized_fragment() {
        let fragment = ContextualFragment::new("world_state_changes", &"x".repeat(400_000));
        let mut session = ChatSession::new("system");
        session.push_user(&format!("{}\n\nthe question", fragment.render()));
        session
            .messages
            .push(crate::llm::ChatMessage::assistant(""));

        session.compact_transcript();

        let total: usize = session.messages().iter().map(|m| m.content.len()).sum();
        assert!(total < 1_000, "session still carries {total} bytes");
        assert!(session.messages()[1].content.contains("the question"));
    }

    /// Build a transcript of `turns` tool-using turns, each carrying a tool
    /// output of `tool_bytes`.
    fn tool_conversation(turns: usize, tool_bytes: usize) -> ChatSession {
        let mut session = ChatSession::new("system");
        for t in 0..turns {
            session.push_user(&format!("question {t}"));
            session
                .messages
                .push(crate::llm::ChatMessage::assistant("calling"));
            let mut tool = crate::llm::ChatMessage::assistant("");
            tool.role = "tool".into();
            tool.content = "x".repeat(tool_bytes);
            session.messages.push(tool);
            session
                .messages
                .push(crate::llm::ChatMessage::assistant(&format!("answer {t}")));
        }
        session
    }

    fn evicted_count(session: &ChatSession) -> usize {
        session
            .messages()
            .iter()
            .filter(|m| m.content == super::EVICTED_TOOL_OUTPUT)
            .count()
    }

    /// The regression this batching exists for: rewriting history the server
    /// has already prefilled costs a re-prefill of everything after the edit,
    /// so a backlog too small to be worth that must be left alone.
    #[test]
    fn a_small_backlog_is_not_worth_a_re_prefill_and_is_left_alone() {
        let mut session = tool_conversation(6, 2_000);
        assert!(
            session.tokens_of_bytes(session.compactable_bytes())
                < ChatSession::COMPACT_MIN_RECLAIM_TOKENS
        );

        let before: Vec<String> = session
            .messages()
            .iter()
            .map(|m| m.content.clone())
            .collect();
        session.compact_transcript();
        let after: Vec<String> = session
            .messages()
            .iter()
            .map(|m| m.content.clone())
            .collect();

        assert_eq!(before, after, "history was rewritten for a small saving");
        assert_eq!(evicted_count(&session), 0);
    }

    /// And when the backlog *is* worth it — here most of the transcript is old
    /// tool output — the whole of it goes in one pass. One expensive turn, not
    /// one expensive turn per evicted message.
    #[test]
    fn a_backlog_worth_half_the_transcript_is_cleared_in_a_single_pass() {
        let mut session = tool_conversation(12, 8 * 1024);
        let transcript: usize = session.messages().iter().map(|m| m.content.len()).sum();
        assert!(
            session.compactable_bytes() * ChatSession::COMPACT_MIN_RECLAIM_RATIO >= transcript,
            "test transcript does not actually meet the rule under test"
        );

        session.compact_transcript();
        let first = evicted_count(&session);
        assert!(first >= 8, "only {first} evicted in one pass");

        // Nothing new became eligible, so a second pass must be a no-op —
        // otherwise every turn would keep paying.
        let before: Vec<String> = session
            .messages()
            .iter()
            .map(|m| m.content.clone())
            .collect();
        session.compact_transcript();
        let after: Vec<String> = session
            .messages()
            .iter()
            .map(|m| m.content.clone())
            .collect();
        assert_eq!(before, after);
        assert_eq!(evicted_count(&session), first);
    }

    /// An already-evicted stub must not be counted as reclaimable, or the rule
    /// would stay satisfied forever and compaction would run on every single
    /// turn — exactly what it is meant to stop.
    #[test]
    fn an_already_evicted_message_is_not_counted_again() {
        let mut session = tool_conversation(12, 8 * 1024);
        session.compact_transcript();
        assert!(evicted_count(&session) > 0);
        assert!(
            session.tokens_of_bytes(session.compactable_bytes())
                < ChatSession::COMPACT_MIN_RECLAIM_TOKENS,
            "evicted stubs are still being counted as reclaimable"
        );
    }

    /// The shape the ratio exists to produce: after a pass, the transcript has
    /// to grow substantially before another comes due. A rule that fires again
    /// immediately is the old per-turn behaviour wearing a threshold.
    #[test]
    fn a_pass_buys_several_quiet_turns_before_the_next_one() {
        let mut session = tool_conversation(12, 8 * 1024);
        session.compact_transcript();
        let after_first = evicted_count(&session);

        let mut quiet = 0;
        for t in 0..4 {
            session.push_user(&format!("later question {t}"));
            let mut tool = crate::llm::ChatMessage::assistant("");
            tool.role = "tool".into();
            tool.content = "y".repeat(8 * 1024);
            session.messages.push(tool);
            session
                .messages
                .push(crate::llm::ChatMessage::assistant("ok"));
            session.compact_transcript();
            if evicted_count(&session) == after_first {
                quiet += 1;
            }
        }
        assert!(quiet >= 2, "only {quiet} of 4 follow-up turns were free");
    }

    /// What the prefix cache depends on: each turn's prompt is the previous
    /// turn's, extended — byte for byte — except on the turns compaction
    /// rewrites, and those are rare and each reclaims at least half.
    #[test]
    fn every_turn_extends_the_last_except_where_compaction_rewrites_it() {
        let fragment = ContextualFragment::new("world_state_changes", &"w".repeat(2_000));
        let mut session = ChatSession::new("system");
        let mut sent: Vec<crate::llm::ChatMessage> = Vec::new();
        let mut rewrites = 0;
        for turn in 0..40 {
            // As `prompt` does: compact, then append this turn.
            let before: usize = session.messages().iter().map(|m| m.content.len()).sum();
            session.compact_transcript();
            let after: usize = session.messages().iter().map(|m| m.content.len()).sum();
            let extends = session.messages().len() >= sent.len()
                && session.messages()[..sent.len()]
                    .iter()
                    .zip(&sent)
                    .all(|(a, b)| a.role == b.role && a.content == b.content);
            if !extends {
                rewrites += 1;
                assert!(
                    after * 2 <= before,
                    "turn {turn} rewrote the history to reclaim only {} of {before} bytes",
                    before - after
                );
            }
            session.push_user(&format!("{}\n\nquestion {turn}", fragment.render()));
            let mut tool = crate::llm::ChatMessage::assistant("");
            tool.role = "tool".into();
            tool.content = format!("output {turn} ").repeat(400);
            session.messages.push(tool);
            session
                .messages
                .push(crate::llm::ChatMessage::assistant(&format!(
                    "answer {turn}"
                )));
            sent = session.messages().to_vec();
        }
        // Every turn here adds a stale fragment and a large tool output, the
        // most compactable session there is; it rewrites on 9 of 40 turns.
        assert!(
            rewrites >= 1 && rewrites * 3 < 40,
            "{rewrites} of 40 turns rewrote the history"
        );
    }

    /// The system prompt belongs in the system message, mid-conversation or
    /// not. It used to arrive as a `user` message prefixed `[System Update]`,
    /// leaving the model with two contradicting sets of instructions — one of
    /// them apparently spoken by the user.
    #[test]
    fn a_mid_conversation_system_prompt_replaces_the_system_message() {
        let mut session = ChatSession::new("old instructions");
        session.push_user("a question");
        session
            .messages
            .push(crate::llm::ChatMessage::assistant("an answer"));

        session.set_system_prompt("new instructions");

        let roles: Vec<&str> = session.messages().iter().map(|m| m.role.as_str()).collect();
        assert_eq!(
            roles,
            ["system", "user", "assistant"],
            "a message was added"
        );
        assert_eq!(session.messages()[0].content, "new instructions");
        assert!(
            !session
                .messages()
                .iter()
                .any(|m| m.content.contains("[System Update]")),
            "the instructions leaked into the conversation as a user message"
        );
    }

    #[test]
    fn the_reply_language_is_one_line_of_the_system_message() {
        let mut session = ChatSession::new("instructions");
        session.set_reply_language(Some("es"));
        session.set_reply_language(Some("es"));
        assert_eq!(
            session.messages()[0].content,
            "instructions\n\nAnswer in Spanish (orangu's `reply_language`)."
        );
        session.set_reply_language(None);
        assert_eq!(session.messages()[0].content, "instructions");
        assert_eq!(session.messages().len(), 1);
    }

    /// Re-selecting the server you are already on is something `/server`
    /// explicitly supports, and it must not throw away the conversation's KV
    /// cache for nothing.
    #[test]
    fn an_unchanged_system_prompt_leaves_the_message_untouched() {
        let mut session = ChatSession::new("instructions");
        session.push_user("a question");
        let before = session.messages().to_vec();

        session.set_system_prompt("instructions");

        let after = session.messages();
        assert_eq!(before.len(), after.len());
        for (b, a) in before.iter().zip(after) {
            assert_eq!(b.role, a.role);
            assert_eq!(b.content, a.content);
        }
    }

    /// A session that somehow has no system message gets one, at the front.
    #[test]
    fn a_session_without_a_system_message_gains_one_at_the_front() {
        let mut session = ChatSession::new("system");
        session.messages.remove(0);
        session.push_user("a question");

        session.set_system_prompt("instructions");

        assert_eq!(session.messages()[0].role, "system");
        assert_eq!(session.messages()[0].content, "instructions");
        assert_eq!(session.messages()[1].role, "user");
    }

    #[test]
    fn a_message_merely_naming_the_tag_is_left_alone() {
        let mut content = "why does <world_state_changes> show up in my prompt?".to_string();
        let before = content.clone();
        strip_stale_fragment(&mut content, "world_state_changes");
        assert_eq!(content, before);
    }

    #[test]
    fn a_fragment_with_attributes_is_still_recognised() {
        let mut content = ContextualFragment::new("world_state_changes", "body")
            .with_attribute("hash", "abc")
            .render();
        strip_stale_fragment(&mut content, "world_state_changes");
        assert_eq!(
            content,
            "[world_state_changes from an earlier turn, dropped]"
        );
    }

    fn test_profile(endpoint: &str) -> LlmConfiguration {
        LlmConfiguration {
            endpoint: endpoint.to_string(),
            model: "test-model".to_string(),
            role: "all".to_string(),
            api_key: None,
            request_timeout_seconds: 5,
            max_tool_rounds: 10,
            review_max_tokens: 512,
            review_confidence_threshold: 80,
            security_confidence_threshold: 50,
            review_sanitize: Default::default(),
            review_sanitize_timeout: 1_800,
            review_sanitize_alloc_failures: 8,
            code_max_tokens: 0,
            system_prompt: "".to_string(),
            model_verbosity: None,
            speech: None,
        }
    }

    fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// Serve exactly one HTTP request on `listener`, answering with `sse_body`
    /// as a chat-completion event stream, and return the request body that the
    /// client sent.
    fn serve_one_chat_response(
        listener: TcpListener,
        sse_body: &'static str,
    ) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept connection");
            let mut request = Vec::new();
            let mut buffer = [0u8; 4096];
            let header_end = loop {
                let read = stream.read(&mut buffer).expect("read request");
                request.extend_from_slice(&buffer[..read]);
                if let Some(position) = find_subsequence(&request, b"\r\n\r\n") {
                    break position + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_ascii_lowercase();
            let content_length: usize = headers
                .lines()
                .find_map(|line| line.strip_prefix("content-length:"))
                .and_then(|value| value.trim().parse().ok())
                .unwrap_or(0);
            while request.len() < header_end + content_length {
                let read = stream.read(&mut buffer).expect("read body");
                request.extend_from_slice(&buffer[..read]);
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                sse_body.len(),
                sse_body,
            );
            stream
                .write_all(response.as_bytes())
                .expect("write response");
            String::from_utf8_lossy(&request[header_end..]).to_string()
        })
    }

    #[tokio::test]
    async fn prompt_without_tools_returns_text_and_caps_the_response() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_one_chat_response(
            listener,
            "data: {\"choices\":[{\"delta\":{\"content\":\"VERDICT: APPROVE\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n",
        );

        let mut session = ChatSession::new("system");
        let mut deltas = Vec::new();
        let response = session
            .prompt_without_tools(
                "review this",
                &test_profile(&endpoint),
                512,
                |delta| deltas.push(delta.to_string()),
                |_| {},
            )
            .await
            .expect("text response");
        assert_eq!(response, "VERDICT: APPROVE");
        // The streamed deltas reach the caller's callback as they arrive.
        assert_eq!(deltas.concat(), "VERDICT: APPROVE");

        // The exchange is recorded like a normal prompt.
        let roles: Vec<&str> = session
            .messages()
            .iter()
            .map(|message| message.role.as_str())
            .collect();
        assert_eq!(roles, ["system", "user", "assistant"]);

        // The request carries the response cap and no tool definitions.
        let body = server.join().expect("server thread");
        assert!(body.contains("\"max_tokens\":512"), "request body: {body}");
        assert!(!body.contains("\"tools\""), "request body: {body}");
    }

    #[tokio::test]
    async fn prompt_without_tools_with_zero_cap_omits_max_tokens() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_one_chat_response(
            listener,
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n",
        );

        let mut session = ChatSession::new("system");
        session
            .prompt_without_tools("review this", &test_profile(&endpoint), 0, |_| {}, |_| {})
            .await
            .expect("text response");

        // A zero cap means no cap: the request carries no max_tokens at all.
        let body = server.join().expect("server thread");
        assert!(!body.contains("max_tokens"), "request body: {body}");
    }

    #[tokio::test]
    async fn prompt_without_tools_rolls_back_when_the_model_calls_a_tool() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_one_chat_response(
            listener,
            "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call0\",\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n",
        );

        let mut session = ChatSession::new("system");
        let error = session
            .prompt_without_tools("review this", &test_profile(&endpoint), 512, |_| {}, |_| {})
            .await
            .expect_err("tool calls are rejected");
        assert!(
            error.to_string().contains("tool call"),
            "unexpected error: {error:#}"
        );
        // The failed exchange is rolled back; only the system prompt remains.
        assert_eq!(session.messages().len(), 1);
        let _ = server.join();
    }

    #[tokio::test]
    async fn prompt_without_tools_rolls_back_on_request_errors() {
        // The server accepts the connection and closes it without sending a
        // response, which fails the request deterministically on every
        // platform (no reliance on a freed port staying unbound).
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = std::thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept connection");
            drop(stream);
        });

        let mut session = ChatSession::new("system");
        let result = session
            .prompt_without_tools("review this", &test_profile(&endpoint), 512, |_| {}, |_| {})
            .await;
        assert!(result.is_err());
        // The failed exchange is rolled back; only the system prompt remains.
        assert_eq!(session.messages().len(), 1);
        let _ = server.join();
    }

    /// Two subagent calls in one turn go through the concurrent path, and
    /// their results come back in the order the model made the calls.
    #[tokio::test]
    async fn subagent_calls_of_one_turn_run_together_and_answer_in_order() {
        let agents_dir = tempfile::tempdir().unwrap();
        for (file, name, description) in [
            ("a.md", "api-designer", "Designs REST APIs."),
            ("r.md", "code-reviewer", "Reviews code quality."),
        ] {
            std::fs::write(
                agents_dir.path().join(file),
                format!("---\nname: {name}\ndescription: {description}\n---\nPrompt.\n"),
            )
            .unwrap();
        }
        let agents = crate::agents::custom::AgentRegistry::from_directories(&[(
            agents_dir.path().to_path_buf(),
            crate::agents::custom::AgentSource::User,
        )]);
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path()).with_custom_agents(agents);

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_chat_responses(
            listener,
            vec![
                r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call0","type":"function","function":{"name":"run_agent","arguments":"{\"agent\":\"list\",\"task\":\"review\"}"}},{"index":1,"id":"call1","type":"function","function":{"name":"run_agent","arguments":"{\"agent\":\"list\",\"task\":\"api\"}"}}]},"finish_reason":null}]}

data: [DONE]

"#
                .to_string(),
                crate::test_support::text_stream("done"),
            ],
        );

        let mut session = ChatSession::new("system");
        let mut announced = Vec::new();
        let answer = session
            .prompt(
                "find agents",
                &test_profile(&endpoint),
                &tools,
                |_| {},
                |_| {},
                |_| {},
                |call| announced.push(call.id.clone()),
                |_| crate::session::ToolApproval::Deny(None),
            )
            .await
            .expect("turn completes");
        assert_eq!(answer, "done");
        assert_eq!(announced, ["call0", "call1"]);

        let results: Vec<(&str, &str)> = session
            .messages()
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| (m.tool_call_id.as_deref().unwrap(), m.content.as_str()))
            .collect();
        assert_eq!(
            results,
            [
                ("call0", "- code-reviewer (writes): Reviews code quality."),
                ("call1", "- api-designer (writes): Designs REST APIs."),
            ]
        );
        // The executor learned the connection, for subagents to follow.
        assert_eq!(tools.active_profile().unwrap().endpoint, endpoint);
        assert_eq!(server.join().expect("server").len(), 2);
    }

    fn tool_call(id: &str, name: &str, arguments: serde_json::Value) -> crate::llm::ToolCall {
        crate::llm::ToolCall {
            id: id.to_string(),
            tool_type: "function".to_string(),
            function: crate::llm::ToolCallFunction {
                name: name.to_string(),
                arguments: arguments
                    .as_object()
                    .cloned()
                    .unwrap_or_default()
                    .into_iter()
                    .collect(),
            },
        }
    }

    /// Read-only calls are independent, so a turn that asks for several files
    /// runs them together. Anything that writes keeps the order the model
    /// asked for.
    #[test]
    fn read_only_calls_overlap_but_writes_do_not() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());

        let reads = vec![
            tool_call("a", "show_file", serde_json::json!({"path": "a.rs"})),
            tool_call("b", "list_directory", serde_json::json!({})),
        ];
        assert_eq!(
            parallel_run(&tools, &reads, 0),
            Some((2, BatchKind::ReadsOnly))
        );

        let mixed = vec![
            tool_call("a", "show_file", serde_json::json!({"path": "a.rs"})),
            tool_call("b", "create_file", serde_json::json!({"path": "b.rs"})),
        ];
        assert_eq!(
            parallel_run(&tools, &mixed, 0),
            Some((1, BatchKind::ReadsOnly))
        );
    }

    /// A read and a subagent in one turn are not overlapped: the subagent may
    /// write, and the read has to see what the model asked it to see.
    #[test]
    fn a_read_and_a_subagent_do_not_overlap() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());
        let calls = vec![
            tool_call("a", "show_file", serde_json::json!({"path": "a.rs"})),
            tool_call("b", "explore_repository", serde_json::json!({"query": "x"})),
        ];
        assert_eq!(
            parallel_run(&tools, &calls, 0),
            Some((1, BatchKind::ReadsOnly))
        );
    }

    /// Two continuations of one task are one task's work, not two: the second
    /// has to wait for the first. Different tasks may overlap.
    #[test]
    fn continuations_of_one_task_stay_in_order() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());
        let same = vec![
            tool_call(
                "a",
                "continue_agent",
                serde_json::json!({"task": "t1", "message": "one"}),
            ),
            tool_call(
                "b",
                "continue_agent",
                serde_json::json!({"task": "t1", "message": "two"}),
            ),
        ];
        assert_eq!(
            parallel_run(&tools, &same, 0),
            Some((1, BatchKind::Subagents))
        );

        let different = vec![
            tool_call(
                "a",
                "continue_agent",
                serde_json::json!({"task": "t1", "message": "one"}),
            ),
            tool_call(
                "b",
                "continue_agent",
                serde_json::json!({"task": "t2", "message": "two"}),
            ),
        ];
        assert_eq!(
            parallel_run(&tools, &different, 0),
            Some((2, BatchKind::Subagents))
        );
    }

    /// `run_agent` with `agent: "list"` only searches the registry, so it
    /// batches with other reads. Starting an agent still does not.
    #[test]
    fn listing_agents_is_read_only_but_starting_one_is_not() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());

        let listings = vec![
            tool_call(
                "a",
                "run_agent",
                serde_json::json!({"agent": "list", "task": "review"}),
            ),
            tool_call("b", "show_file", serde_json::json!({"path": "a.rs"})),
        ];
        assert_eq!(
            parallel_run(&tools, &listings, 0),
            Some((2, BatchKind::ReadsOnly))
        );

        // Case and surrounding spaces do not change what the call is.
        let upper = vec![
            tool_call(
                "a",
                "run_agent",
                serde_json::json!({"agent": " LIST ", "task": "review"}),
            ),
            tool_call("b", "list_directory", serde_json::json!({})),
        ];
        assert_eq!(
            parallel_run(&tools, &upper, 0),
            Some((2, BatchKind::ReadsOnly))
        );

        let starting = vec![
            tool_call(
                "a",
                "run_agent",
                serde_json::json!({"agent": "reviewer", "task": "review"}),
            ),
            tool_call("b", "show_file", serde_json::json!({"path": "a.rs"})),
        ];
        assert_eq!(
            parallel_run(&tools, &starting, 0),
            Some((1, BatchKind::Subagents))
        );

        // A listing and a start are different kinds, so they stay ordered.
        let mixed = vec![
            tool_call(
                "a",
                "run_agent",
                serde_json::json!({"agent": "list", "task": "review"}),
            ),
            tool_call(
                "b",
                "run_agent",
                serde_json::json!({"agent": "reviewer", "task": "review"}),
            ),
        ];
        assert_eq!(
            parallel_run(&tools, &mixed, 0),
            Some((1, BatchKind::ReadsOnly))
        );
    }

    /// A round that edits a file ends with one diagnostics report, on the
    /// round's last result; a round without edits gets none.
    #[tokio::test]
    async fn a_round_that_edits_files_ends_with_a_diagnostics_report() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path()).with_diagnostics(
            crate::diagnostics::DiagnosticsConfig {
                command: Some("echo 'notes.txt:1:1: error: checked'".to_string()),
                ..Default::default()
            },
        );
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_chat_responses(
            listener,
            vec![
                r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call0","type":"function","function":{"name":"create_file","arguments":"{\"path\":\"notes.txt\",\"content\":\"hi\"}"}},{"index":1,"id":"call1","type":"function","function":{"name":"list_directory","arguments":"{}"}}]},"finish_reason":null}]}

data: [DONE]

"#
                .to_string(),
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call2\",\"type\":\"function\",\"function\":{\"name\":\"list_directory\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n".to_string(),
                crate::test_support::text_stream("done"),
            ],
        );

        let mut session = ChatSession::new("system");
        let answer = session
            .prompt(
                "write notes",
                &test_profile(&endpoint),
                &tools,
                |_| {},
                |_| {},
                |_| {},
                |_| {},
                |_| crate::session::ToolApproval::Deny(None),
            )
            .await
            .expect("turn completes");
        assert_eq!(answer, "done");

        let reported: Vec<(&str, bool)> = session
            .messages()
            .iter()
            .filter(|m| m.role == "tool")
            .map(|m| {
                (
                    m.tool_call_id.as_deref().unwrap(),
                    m.content.contains("[diagnostics]"),
                )
            })
            .collect();
        assert_eq!(
            reported,
            [("call0", false), ("call1", true), ("call2", false)]
        );
        let last = &session
            .messages()
            .iter()
            .rfind(|m| m.tool_call_id.as_deref() == Some("call1"))
            .unwrap()
            .content;
        assert!(last.contains("notes.txt:1:1: error: checked"), "{last}");
        assert_eq!(server.join().expect("server").len(), 3);
    }

    /// Running out of rounds is a typed error. By default the turn is rolled
    /// back; a session told to keep it still has the work in its transcript,
    /// which is what a subagent's partial answer is made from.
    #[tokio::test]
    async fn an_exhausted_turn_is_rolled_back_unless_asked_to_keep_it() {
        const CALL: &str = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call0\",\"type\":\"function\",\"function\":{\"name\":\"list_directory\",\"arguments\":\"{}\"}}]},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n";
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());
        for keep in [false, true] {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
            let endpoint = format!("http://{}", listener.local_addr().expect("address"));
            let server = serve_chat_responses(listener, vec![CALL.to_string()]);
            let mut profile = test_profile(&endpoint);
            profile.max_tool_rounds = 1;
            let mut session = ChatSession::new("system");
            if keep {
                session = session.keep_turn_when_rounds_run_out();
            }
            let error = session
                .prompt(
                    "list it",
                    &profile,
                    &tools,
                    |_| {},
                    |_| {},
                    |_| {},
                    |_| {},
                    |_| crate::session::ToolApproval::Deny(None),
                )
                .await
                .expect_err("out of rounds");
            assert_eq!(
                error.downcast_ref::<super::RoundsExhausted>(),
                Some(&super::RoundsExhausted { max: 1 })
            );
            let roles: Vec<&str> = session.messages().iter().map(|m| m.role.as_str()).collect();
            if keep {
                assert_eq!(roles, ["system", "user", "assistant", "tool"]);
            } else {
                assert_eq!(roles, ["system"]);
            }
            let _ = server.join();
        }
    }

    /// Calls overlap up to the limit, results keep call order, and a call
    /// that panics becomes an error result.
    #[tokio::test]
    async fn run_concurrently_overlaps_up_to_the_limit_in_call_order() {
        let calls = |n: usize| -> Vec<(String, serde_json::Map<String, serde_json::Value>)> {
            (0..n)
                .map(|i| (format!("call{i}"), serde_json::Map::new()))
                .collect()
        };
        let sleepy = |name: String, _| async move {
            // Later calls finish first, so order cannot come from timing.
            let index: u64 = name[4..].parse().unwrap();
            tokio::time::sleep(std::time::Duration::from_millis(200 - index * 40)).await;
            Ok(format!("{name} done"))
        };

        let start = std::time::Instant::now();
        let results = run_concurrently(calls(4), 4, sleepy).await;
        let together = start.elapsed();
        assert_eq!(
            results,
            ["call0 done", "call1 done", "call2 done", "call3 done"]
        );
        assert!(
            together < std::time::Duration::from_millis(400),
            "{together:?}"
        );

        let start = std::time::Instant::now();
        let results = run_concurrently(calls(4), 1, sleepy).await;
        let one_at_a_time = start.elapsed();
        assert_eq!(results.len(), 4);
        assert!(
            one_at_a_time >= std::time::Duration::from_millis(560),
            "{one_at_a_time:?}"
        );

        let results = run_concurrently(calls(2), 2, |name: String, _| async move {
            if name == "call1" {
                panic!("boom");
            }
            Err::<String, _>(anyhow::anyhow!("no luck"))
        })
        .await;
        assert_eq!(results[0], "error: no luck");
        assert!(
            results[1].starts_with("error: subagent failed:"),
            "{}",
            results[1]
        );
    }
    /// A conversation that nears the end of its context: two old turns, and
    /// the latest whose text is long enough to need a quarter of it.
    fn nearly_full_session() -> ChatSession {
        let mut session = ChatSession::new("system");
        for turn in 0..3 {
            session.push_user(&format!("question {turn} {}", "x".repeat(400)));
            session
                .messages
                .push(crate::llm::ChatMessage::assistant(&"answer ".repeat(100)));
        }
        session.context.used = Some(900);
        session.context.limit = Some(("http://unused".to_string(), Some(1000)));
        session
    }

    /// The turns kept word for word are the latest that fit a quarter of the
    /// context, starting at a user message, and always the last turn.
    #[test]
    fn a_summary_keeps_the_latest_turns_that_fit() {
        let session = nearly_full_session();
        // Each turn is about 300 tokens of the 900: only the last fits 250,
        // and it is kept whatever it costs.
        assert_eq!(session.summary_split(250), Some(5));
        assert_eq!(session.summary_split(700), Some(3));
        // Everything fits: nothing before it to summarise.
        assert_eq!(session.summary_split(10_000), None);
        let mut short = ChatSession::new("system");
        short.push_user("only turn");
        assert_eq!(short.summary_split(0), None);
    }

    /// The summary is asked for in the conversation, with its tools, and
    /// takes the earlier turns' place inside the first kept user message;
    /// the gauge follows the shorter transcript.
    #[tokio::test]
    async fn a_summary_replaces_the_earlier_turns() {
        let workspace = tempfile::tempdir().unwrap();
        let tools = crate::tools::ToolExecutor::new(workspace.path());
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
        let endpoint = format!("http://{}", listener.local_addr().expect("address"));
        let server = serve_chat_responses(
            listener,
            vec![crate::test_support::text_stream("they asked two questions")],
        );
        let mut session = nearly_full_session();
        let (before, after) = session
            .summarise(&test_profile(&endpoint), &tools)
            .await
            .expect("summarised")
            .expect("something to summarise");
        let requests = server.join().unwrap();
        let asked = requests.last().expect("one request");
        assert!(asked.contains("\"tools\""), "asked with its tools: {asked}");
        assert!(
            asked.contains("question 0"),
            "asked of the whole conversation"
        );
        let roles: Vec<&str> = session.messages().iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant"]);
        let first = &session.messages()[1].content;
        assert!(first.starts_with(super::SUMMARY_HEADER), "{first}");
        assert!(first.contains("they asked two questions") && first.contains("question 2"));
        assert_eq!(before, 900);
        assert!(after < 450, "{after}");
        assert!(session.context_gauge().unwrap().estimated);
    }
}
