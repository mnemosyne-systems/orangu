//! Context compaction for stateless chat clients.
//!
//! A client of `/v1/chat/completions` or `/v1/messages` sends its whole
//! history on every turn. A history that outgrows the context is refused with
//! a `400`, and a client that cannot shorten it has nothing left but to start
//! over. A request that asks for compaction (`context_compaction: "auto"`, or
//! every request when `[orangu-server].context_compaction` is on) is
//! compacted instead: the model summarizes the oldest messages, the summary
//! joins the system message, and the turn runs on the summary plus the last
//! exchanges, which stay verbatim.
//!
//! The server keeps the summaries, keyed by the conversation prefix each one
//! replaces. The client keeps sending its whole history; every later turn finds
//! its summary here and renders the same compacted prompt, so prefix reuse in
//! the cache works across turns as it does without compaction. A restarted
//! server summarizes once more.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Mutex};

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::AppState;
use super::openai::{RenderOptions, RenderedChat, render_chat};
use crate::engine::chat_template::ChatMessage;
use crate::engine::generate::{GenerateRequest, StreamEvent};

/// What the summary is introduced with in the system message.
pub(crate) const NOTE: &str = "Summary of the earlier part of this conversation (its messages \
     were removed to fit the context window):\n\n";

/// What the model is asked to write the summary with; `{words}` is its length.
const ASK: &str = "Summarize our conversation so far so that it can continue from your summary \
     alone. Keep everything still needed: what I asked for and want, facts, names, numbers, \
     decisions, code and file names, and open questions. Write it in the language of the \
     conversation, in at most {words} words, and reply with the summary only.";

/// The share of the window the verbatim tail may take. The summary and the
/// room to answer take the rest, so the next compaction is many turns away.
const KEEP_SHARE: usize = 4;

/// The tokens a picture is counted as before a prompt holding it is rendered.
const IMAGE_TOKENS: usize = 768;

/// The tokens a message's framing is counted as, beyond its text.
const MESSAGE_TOKENS: usize = 8;

/// How many summaries the server remembers.
const CAPACITY: usize = 256;

/// How many times one request is rendered, compacted and rendered again.
const ATTEMPTS: usize = 4;

/// `[orangu-server].context_compaction`: whether a request that does not say
/// is compacted.
static DEFAULT_ON: AtomicBool = AtomicBool::new(false);

/// The summaries this server wrote.
static MEMORY: LazyLock<Memory> = LazyLock::new(|| Memory::new(CAPACITY));

/// Records `[orangu-server].context_compaction`. Called once, from `main`.
pub fn set_default(on: bool) {
    DEFAULT_ON.store(on, Ordering::Relaxed);
}

/// Whether a request's `context_compaction` asks for compaction: `"auto"` or
/// `true` does, `"off"` or `false` does not, and leaving it out takes the
/// server's default. `Err` names what is wrong with any other value.
pub(crate) fn requested(field: Option<&Value>) -> Result<bool, String> {
    match field {
        None | Some(Value::Null) => Ok(DEFAULT_ON.load(Ordering::Relaxed)),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(s)) if s == "auto" => Ok(true),
        Some(Value::String(s)) if s == "off" => Ok(false),
        Some(_) => Err("`context_compaction` must be \"auto\" or \"off\"".to_string()),
    }
}

type Key = [u8; 32];

/// Each summary with when it was last used, and the clock that counts uses.
type Remembered = (HashMap<Key, (String, u64)>, u64);

/// The summaries, by the conversation prefix each one replaces, the least
/// recently used dropped first.
struct Memory {
    capacity: usize,
    items: Mutex<Remembered>,
}

impl Memory {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            items: Mutex::new((HashMap::new(), 0)),
        }
    }

    /// `(k, summary)` for the longest remembered prefix among `keys[1..]`,
    /// `(0, None)` for none.
    fn find(&self, keys: &[Key]) -> (usize, Option<String>) {
        let mut guard = self.items.lock().unwrap_or_else(|p| p.into_inner());
        let (items, clock) = &mut *guard;
        for k in (1..keys.len()).rev() {
            if let Some((summary, used)) = items.get_mut(&keys[k]) {
                *clock += 1;
                *used = *clock;
                return (k, Some(summary.clone()));
            }
        }
        (0, None)
    }

    fn remember(&self, key: Key, summary: String) {
        let mut guard = self.items.lock().unwrap_or_else(|p| p.into_inner());
        let (items, clock) = &mut *guard;
        *clock += 1;
        items.insert(key, (summary, *clock));
        while items.len() > self.capacity {
            let Some(oldest) = items
                .iter()
                .min_by_key(|(_, (_, used))| *used)
                .map(|(k, _)| *k)
            else {
                break;
            };
            items.remove(&oldest);
        }
    }
}

/// A message as the bytes its key is hashed from: everything a template sees,
/// and its pictures.
fn canonical(message: &ChatMessage) -> Vec<u8> {
    let mut bytes = serde_json::to_vec(message).unwrap_or_default();
    for (url, at) in message.images.iter().zip(&message.image_at) {
        bytes.push(0);
        bytes.extend_from_slice(at.to_string().as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(url.as_bytes());
    }
    bytes
}

/// `keys[k]` names the leading messages and the conversation's first `k`
/// messages after them.
fn keys(lead: &[ChatMessage], conversation: &[ChatMessage]) -> Vec<Key> {
    let mut hasher = Sha256::new();
    for message in lead {
        hasher.update(canonical(message));
        hasher.update([0xff]);
    }
    let mut digest: Key = hasher.finalize().into();
    let mut keys = Vec::with_capacity(conversation.len() + 1);
    keys.push(digest);
    for message in conversation {
        let mut hasher = Sha256::new();
        hasher.update(digest);
        hasher.update(canonical(message));
        digest = hasher.finalize().into();
        keys.push(digest);
    }
    keys
}

/// The leading system and developer messages, and the rest.
fn split_lead(messages: &[ChatMessage]) -> (&[ChatMessage], &[ChatMessage]) {
    let n = messages
        .iter()
        .take_while(|m| m.role == "system" || m.role == "developer")
        .count();
    messages.split_at(n)
}

/// The leading messages with the summary appended to the system message, or
/// as one in front of them when there is none.
fn with_summary(lead: &[ChatMessage], summary: Option<&str>) -> Vec<ChatMessage> {
    let Some(summary) = summary else {
        return lead.to_vec();
    };
    let note = format!("{NOTE}{}", summary.trim());
    match lead.first() {
        Some(first) if first.role == "system" => {
            let mut first = first.clone();
            if first.content.trim().is_empty() {
                first.content = note;
            } else {
                first.content = format!("{}\n\n{note}", first.content.trim_end());
            }
            std::iter::once(first)
                .chain(lead[1..].iter().cloned())
                .collect()
        }
        _ => std::iter::once(ChatMessage::text("system", &note))
            .chain(lead.iter().cloned())
            .collect(),
    }
}

/// The message with each picture as a mark where it stood: a summary is read
/// from text.
fn without_images(message: &ChatMessage) -> ChatMessage {
    let mut plain = message.clone();
    if plain.images.is_empty() {
        return plain;
    }
    let mut at: Vec<usize> = plain.image_at.clone();
    at.sort_unstable();
    for offset in at.into_iter().rev() {
        let offset = offset.min(plain.content.len());
        if plain.content.is_char_boundary(offset) {
            plain.content.insert_str(offset, "[image]");
        }
    }
    plain.images.clear();
    plain.image_at.clear();
    plain
}

/// The characters a message's text holds, with its calls.
fn characters(message: &ChatMessage) -> usize {
    message.content.len()
        + message
            .tool_calls
            .as_ref()
            .map_or(0, |calls| calls.to_string().len())
}

/// A message's tokens by `ratio` tokens per character, before it is rendered.
fn estimate(message: &ChatMessage, ratio: f64) -> usize {
    (characters(message) as f64 * ratio) as usize
        + MESSAGE_TOKENS
        + message.images.len() * IMAGE_TOKENS
}

/// Where the verbatim tail begins: the earliest user turn after `done` whose
/// tail fits `keep` tokens, and never later than the last user turn. `None`
/// when nothing before that turn is left to summarize.
fn tail_start(
    conversation: &[ChatMessage],
    done: usize,
    cost: impl Fn(&ChatMessage) -> usize,
    keep: usize,
) -> Option<usize> {
    let users: Vec<usize> = (done..conversation.len())
        .filter(|&i| conversation[i].role == "user")
        .collect();
    let (&last, earlier) = users.split_last()?;
    let mut start = last;
    for &i in earlier.iter().rev() {
        if i <= done {
            break;
        }
        if conversation[i..].iter().map(&cost).sum::<usize>() > keep {
            break;
        }
        start = i;
    }
    (start > done).then_some(start)
}

/// The tokens one request's prompt and answer share: the model's context, or
/// the served tier or the device's room where that is less. The device's room
/// counts even with a context shift on, which would otherwise cut what this
/// summarizes.
fn window(state: &AppState) -> usize {
    let mut window = state.engine.model.config().n_ctx_train;
    if let Some((_, served)) = crate::engine::generate::context_tier() {
        window = window.min(served);
    }
    if let Some(ceiling) = crate::engine::generate::kv_device_token_ceiling() {
        window = window.min(ceiling);
    }
    window.max(1)
}

/// A conversation's rendering, as [`fit`] asks for it.
pub(crate) type Rendering<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<RenderedChat, Box<Response>>> + Send + 'a>,
>;

/// Whether a prompt of `tokens` leaves the answer less room than it asks for,
/// up to a quarter of the window.
fn under_pressure(tokens: usize, max_tokens: usize, window: usize) -> bool {
    tokens + max_tokens.min(window / 4).max(1) > window
}

/// The conversation rendered so that it fits, and the messages it was rendered
/// from when they are not `messages`. Renders `messages` through `render`;
/// when that leaves the answer too little room, the oldest messages are
/// summarized and the summary is rendered with the rest. What still does not
/// fit is returned as rendered, for the caller's own limits to refuse.
pub(crate) async fn fit<'a>(
    state: &AppState,
    role: crate::config::Role,
    messages: &[ChatMessage],
    tools: Option<&Value>,
    max_tokens: usize,
    render: impl Fn(Vec<ChatMessage>) -> Rendering<'a>,
) -> Result<(RenderedChat, Option<Vec<ChatMessage>>), Box<Response>> {
    let window = window(state);
    let (lead, conversation) = split_lead(messages);
    let keys = keys(lead, conversation);
    // A summary of the whole conversation would leave the request without its
    // question: only shorter prefixes count.
    let (mut done, mut summary) = MEMORY.find(&keys[..conversation.len()]);
    let compacted = |done: usize, summary: Option<&str>| -> Option<Vec<ChatMessage>> {
        summary.map(|summary| {
            with_summary(lead, Some(summary))
                .into_iter()
                .chain(conversation[done..].iter().cloned())
                .collect()
        })
    };
    let mut view = compacted(done, summary.as_deref());
    for _ in 0..ATTEMPTS {
        let shown: &[ChatMessage] = view.as_deref().unwrap_or(messages);
        let rendered = render(shown.to_vec()).await?;
        if !under_pressure(rendered.tokens.len(), max_tokens, window) {
            return Ok((rendered, view));
        }
        let chars = shown.iter().map(characters).sum::<usize>().max(1);
        let older = Summarizer {
            state,
            role,
            tools,
            lead,
            conversation,
            window,
            ratio: rendered.tokens.len() as f64 / chars as f64,
        };
        let Some((start, text)) = older.summarize(&keys, done, summary.as_deref()).await? else {
            return Ok((rendered, view));
        };
        done = start;
        summary = Some(text);
        view = compacted(done, summary.as_deref());
    }
    let shown = view.as_deref().unwrap_or(messages);
    Ok((render(shown.to_vec()).await?, view))
}

/// What summarizing one conversation's older messages needs.
struct Summarizer<'a> {
    state: &'a AppState,
    role: crate::config::Role,
    tools: Option<&'a Value>,
    lead: &'a [ChatMessage],
    conversation: &'a [ChatMessage],
    window: usize,
    ratio: f64,
}

impl Summarizer<'_> {
    /// Summarizes the conversation before its last exchanges, after the first
    /// `done` messages that `summary` already covers. `(new done, new
    /// summary)`, or `None` when nothing older is left to summarize.
    ///
    /// Each summary request holds only the messages it replaces, after the
    /// summary so far: a range too long for the window is halved.
    async fn summarize(
        &self,
        keys: &[Key],
        done: usize,
        summary: Option<&str>,
    ) -> Result<Option<(usize, String)>, Box<Response>> {
        let cost = |m: &ChatMessage| estimate(m, self.ratio);
        let Some(start) = tail_start(self.conversation, done, cost, self.window / KEEP_SHARE)
        else {
            return Ok(None);
        };
        let words = (self.window / 24).clamp(80, 400);
        let budget = (self.window / 8).clamp(160, 768);
        let ask = ASK.replace("{words}", &words.to_string());
        let ask_tokens = (ask.len() as f64 * self.ratio) as usize + MESSAGE_TOKENS;
        let mut covered = done;
        let mut text = summary.map(str::to_string);
        while covered < start {
            let head = with_summary(self.lead, text.as_deref());
            let room = self
                .window
                .saturating_sub(budget + 64 + ask_tokens)
                .saturating_sub(head.iter().map(cost).sum());
            // The longest range from `covered` whose request fits by the
            // estimate: each request is a generation, so as few as fit.
            let mut upto = covered + 1;
            while upto < start
                && self.conversation[covered..=upto]
                    .iter()
                    .map(cost)
                    .sum::<usize>()
                    <= room
            {
                upto += 1;
            }
            let part = loop {
                if let Some(part) = self
                    .once(&head, &self.conversation[covered..upto], &ask, budget)
                    .await?
                {
                    break part;
                }
                let half = covered + (upto - covered) / 2;
                if half <= covered {
                    // One message longer than the window: say it was there.
                    upto = covered + 1;
                    let mut kept = text
                        .as_deref()
                        .map_or(String::new(), |t| format!("{}\n\n", t.trim()));
                    kept.push_str(&format!(
                        "[a message of about {} tokens was too long to keep]",
                        cost(&self.conversation[covered])
                    ));
                    break kept;
                }
                upto = half;
            };
            covered = upto;
            text = Some(part);
        }
        let text = text.unwrap_or_default();
        MEMORY.remember(keys[start], text.clone());
        log::info!(
            "orangu-server: [compaction] {start} messages summarized into {} characters (context {} \
             tokens)",
            text.len(),
            self.window
        );
        Ok(Some((start, text)))
    }

    /// The model's summary of `head` and `part`, or `None` when they and the
    /// summary's room do not fit the window.
    async fn once(
        &self,
        head: &[ChatMessage],
        part: &[ChatMessage],
        ask: &str,
        budget: usize,
    ) -> Result<Option<String>, Box<Response>> {
        let mut messages: Vec<ChatMessage> = head.to_vec();
        messages.extend(part.iter().map(without_images));
        messages.push(ChatMessage::text("user", ask));
        // The summary is written without reasoning, after the same prefix the
        // conversation was rendered with, so the cache serves it.
        let options = RenderOptions {
            reasoning: Some((self.state.engine.reasoning_as(self.role), true)),
            ..Default::default()
        };
        let rendered = render_chat(self.state, self.role, &messages, self.tools, options).await?;
        if rendered.tokens.len() + budget > self.window {
            return Ok(None);
        }
        let sampling = crate::engine::sampling::SamplingParams {
            temperature: 0.3,
            top_p: 0.9,
            ..Default::default()
        };
        let mut rx = self
            .state
            .engine
            .generate(GenerateRequest {
                prompt_tokens: rendered.tokens,
                sampling,
                max_tokens: budget,
                stop_token_ids: self.state.engine.tokenizer.stop_token_ids(),
                role: Some(self.role),
                cache_point: rendered.cache_point,
                shared_point: rendered.shared_point,
                ..Default::default()
            })
            .await;
        let mut text = String::new();
        while let Some(event) = rx.recv().await {
            match event {
                StreamEvent::Token(piece) => text.push_str(&piece),
                StreamEvent::Done { .. } => break,
                StreamEvent::Overloaded => return Err(Box::new(super::overloaded_response())),
                StreamEvent::NoRoom(message) => {
                    return Err(Box::new(super::no_room_response(message)));
                }
                StreamEvent::Error(err) => {
                    return Err(Box::new(
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            format!("context compaction: {err}"),
                        )
                            .into_response(),
                    ));
                }
                StreamEvent::Reasoning(_)
                | StreamEvent::PromptProgress { .. }
                | StreamEvent::Timings(_)
                | StreamEvent::Logprob(_)
                | StreamEvent::ReasoningLogprob(_) => {}
            }
        }
        let text = text.trim();
        Ok(Some(if text.is_empty() {
            "[the earlier messages were removed to fit the context window]".to_string()
        } else {
            text.to_string()
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage::text(role, content)
    }

    #[test]
    fn the_field_takes_auto_off_and_booleans() {
        set_default(false);
        assert_eq!(requested(None), Ok(false));
        assert_eq!(requested(Some(&Value::Null)), Ok(false));
        assert_eq!(requested(Some(&Value::from("auto"))), Ok(true));
        assert_eq!(requested(Some(&Value::from("off"))), Ok(false));
        assert_eq!(requested(Some(&Value::from(true))), Ok(true));
        assert_eq!(requested(Some(&Value::from(false))), Ok(false));
        assert!(requested(Some(&Value::from("always"))).is_err());
        assert!(requested(Some(&Value::from(1))).is_err());
    }

    #[test]
    fn the_lead_is_the_leading_system_and_developer_messages() {
        let messages = [
            msg("system", "s"),
            msg("developer", "d"),
            msg("user", "u"),
            msg("system", "late"),
        ];
        let (lead, rest) = split_lead(&messages);
        assert_eq!(lead.len(), 2);
        assert_eq!(rest.len(), 2);
    }

    #[test]
    fn the_summary_joins_the_system_message_or_becomes_one() {
        let joined = with_summary(&[msg("system", "Be brief.")], Some(" gist "));
        assert_eq!(joined.len(), 1);
        assert_eq!(joined[0].content, format!("Be brief.\n\n{NOTE}gist"));

        let made = with_summary(&[msg("developer", "d")], Some("gist"));
        assert_eq!(made.len(), 2);
        assert_eq!(made[0].role, "system");
        assert_eq!(made[0].content, format!("{NOTE}gist"));

        assert_eq!(with_summary(&[], None).len(), 0);
    }

    #[test]
    fn a_key_names_a_prefix_and_nothing_after_it() {
        let lead = [msg("system", "s")];
        let a = [msg("user", "1"), msg("assistant", "2"), msg("user", "3")];
        let b = [
            msg("user", "1"),
            msg("assistant", "2"),
            msg("user", "other"),
        ];
        let (ka, kb) = (keys(&lead, &a), keys(&lead, &b));
        assert_eq!(ka.len(), 4);
        assert_eq!(ka[..3], kb[..3]);
        assert_ne!(ka[3], kb[3]);
        // The lead is part of every key.
        assert_ne!(keys(&[msg("system", "t")], &a)[1], ka[1]);
    }

    #[test]
    fn memory_finds_the_longest_prefix_and_forgets_the_least_used() {
        let memory = Memory::new(2);
        let k: Vec<Key> = (0..4u8).map(|i| [i; 32]).collect();
        memory.remember(k[1], "one".into());
        memory.remember(k[2], "two".into());
        assert_eq!(memory.find(&k), (2, Some("two".into())));
        // k[1] is now the least recently used, and goes first.
        memory.remember(k[3], "three".into());
        assert_eq!(memory.find(&k[..2]), (0, None));
        assert_eq!(memory.find(&k[..3]), (2, Some("two".into())));
        // Index 0 is the lead alone, which no summary replaces.
        let lone = Memory::new(2);
        lone.remember(k[0], "lead".into());
        assert_eq!(lone.find(&k), (0, None));
    }

    #[test]
    fn the_tail_starts_at_the_earliest_user_turn_that_fits() {
        let conversation = [
            msg("user", "a"),
            msg("assistant", "b"),
            msg("user", "c"),
            msg("assistant", "d"),
            msg("user", "e"),
        ];
        let each = |_: &ChatMessage| 10;
        // Three messages fit: the tail starts at the second user turn.
        assert_eq!(tail_start(&conversation, 0, each, 30), Some(2));
        // Only the last turn fits.
        assert_eq!(tail_start(&conversation, 0, each, 5), Some(4));
        // Everything fits, but the first turn has nothing before it.
        assert_eq!(tail_start(&conversation, 0, each, 1000), Some(2));
        // Already summarized up to the last turn: nothing older is left.
        assert_eq!(tail_start(&conversation, 4, each, 5), None);
        assert_eq!(tail_start(&[msg("user", "only")], 0, each, 5), None);
        assert_eq!(tail_start(&[msg("assistant", "x")], 0, each, 5), None);
    }

    #[test]
    fn pressure_reserves_up_to_a_quarter_of_the_window() {
        assert!(!under_pressure(700, 100, 1000));
        assert!(under_pressure(800, 300, 1000));
        // A large `max_tokens` is capped at a quarter of the window.
        assert!(!under_pressure(750, 32768, 1000));
        assert!(under_pressure(751, 32768, 1000));
        // The prompt alone over the window.
        assert!(under_pressure(1000, 0, 1000));
    }

    #[test]
    fn pictures_become_marks_where_they_stood() {
        let mut m = msg("user", "look  here");
        m.images = vec!["data:a".into(), "data:b".into()];
        m.image_at = vec![5, 10];
        let plain = without_images(&m);
        assert_eq!(plain.content, "look [image] here[image]");
        assert!(plain.images.is_empty() && plain.image_at.is_empty());
    }
}
