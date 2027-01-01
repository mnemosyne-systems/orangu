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

//! The tools a web console chat offers its model: downloading from the
//! web, cloning Git repositories, and reading what came down.
//!
//! Everything a chat fetches lands in its own download area,
//! `orangu-<session id>` in the system's temporary directory, which is also
//! the only place its reading tools look. A turn runs the calls the model
//! makes, gives it their results and lets it go on, up to [`MAX_ROUNDS`]
//! times; each call is written into the reply as one line, so the reader
//! sees what was fetched and where it went, and later turns read it too.

use serde_json::{Value, json};
use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use crate::engine::chat_template::{ChatMessage, ChatTemplate};
use crate::engine::tool_learn::LearnedCalls;
use orangu::tools::ToolExecutor;

/// The tools offered, by name.
pub const OFFERED: &[&str] = &[
    "download_url",
    "git_clone",
    "fetch_url",
    "show_file",
    "list_directory",
    "search_text",
];

/// Model calls in one turn before the reply must stand on what it has.
pub const MAX_ROUNDS: usize = 8;

/// The most of one tool result the model reads.
const MAX_RESULT_CHARS: usize = 16_000;

/// One chat's tools.
pub struct ConsoleTools {
    executor: ToolExecutor,
    area: PathBuf,
    /// The OpenAI-shaped `tools` array the template renders.
    pub definitions: Value,
    /// The call syntax read from the template, for a model with no parser.
    pub learned: Option<Arc<LearnedCalls>>,
}

impl ConsoleTools {
    /// The tools of session `id`.
    pub fn new(template: &ChatTemplate, id: &str) -> Self {
        let area = orangu::download::area_for(id);
        let executor = ToolExecutor::with_config(&area, false, 0, 20, None)
            .with_allowed_tools(OFFERED.iter().map(|name| name.to_string()).collect());
        executor.set_session_id(id);
        let offered: HashSet<&str> = OFFERED.iter().copied().collect();
        let definitions = Value::Array(
            executor
                .definitions()
                .into_iter()
                .filter(|d| offered.contains(d.function.name.as_str()))
                .filter_map(|d| serde_json::to_value(d).ok())
                .collect(),
        );
        ConsoleTools {
            executor,
            area,
            definitions,
            learned: template.learned_calls(),
        }
    }

    /// The text a special token spelling a call may contain.
    pub fn call_markers(&self) -> Vec<String> {
        self.learned.as_deref().map_or(Vec::new(), |l| l.markers())
    }

    /// Runs `call`, giving what the model reads and the line the reader
    /// sees.
    pub async fn run(&self, call: &Call) -> (String, String) {
        let arguments = match serde_json::from_str::<Value>(&call.arguments) {
            Ok(Value::Object(map)) => map,
            _ => {
                let error = format!("the arguments of {} are not a JSON object", call.name);
                return (format!("error: {error}"), step_line(call, Err(&error)));
            }
        };
        if let Err(err) = std::fs::create_dir_all(&self.area) {
            let error = format!("creating {}: {err}", self.area.display());
            return (format!("error: {error}"), step_line(call, Err(&error)));
        }
        match self.executor.execute(&call.name, &arguments).await {
            Ok(output) => {
                let line = step_line(call, Ok(&output));
                (truncate(&output, MAX_RESULT_CHARS), line)
            }
            Err(err) => {
                let error = format!("{err:#}");
                (format!("error: {error}"), step_line(call, Err(&error)))
            }
        }
    }
}

/// A call the model finished writing.
#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// The tool-call deltas of one reply, put back together.
#[derive(Default)]
pub struct Calls {
    by_index: BTreeMap<u64, Call>,
}

impl Calls {
    /// Takes in one delta of [`crate::http::chat_choice::ChoiceStream`].
    pub fn absorb(&mut self, delta: &Value) {
        let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) else {
            return;
        };
        for piece in calls {
            let Some(index) = piece.get("index").and_then(Value::as_u64) else {
                continue;
            };
            let call = self.by_index.entry(index).or_insert_with(|| Call {
                id: String::new(),
                name: String::new(),
                arguments: String::new(),
            });
            if let Some(id) = piece.get("id").and_then(Value::as_str) {
                call.id = id.to_string();
            }
            if let Some(name) = piece.pointer("/function/name").and_then(Value::as_str) {
                call.name = name.to_string();
            }
            if let Some(arguments) = piece.pointer("/function/arguments").and_then(Value::as_str) {
                call.arguments.push_str(arguments);
            }
        }
    }

    /// The calls that were finished: their arguments are whole JSON. A call
    /// the reply abandoned has already gone out as text.
    pub fn finished(self) -> Vec<Call> {
        self.by_index
            .into_values()
            .filter(|c| !c.name.is_empty() && serde_json::from_str::<Value>(&c.arguments).is_ok())
            .collect()
    }
}

/// The assistant turn that made `calls`, and the turns holding their
/// results, for the next round's prompt.
pub fn turn_messages(content: &str, calls: &[Call], results: &[String]) -> Vec<ChatMessage> {
    let mut assistant = ChatMessage::text("assistant", content.trim());
    assistant.tool_calls = Some(Value::Array(
        calls
            .iter()
            .map(|c| {
                json!({
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                })
            })
            .collect(),
    ));
    let mut messages = vec![assistant];
    for (call, result) in calls.iter().zip(results) {
        let mut message = ChatMessage::text("tool", result);
        message.tool_call_id = Some(call.id.clone());
        message.name = Some(call.name.clone());
        messages.push(message);
    }
    messages
}

/// The line a call leaves in the reply.
fn step_line(call: &Call, outcome: Result<&str, &str>) -> String {
    let arguments: Value = serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
    let subject = ["url", "path", "pattern"]
        .iter()
        .find_map(|key| arguments.get(key).and_then(Value::as_str))
        .unwrap_or("");
    let result = match outcome {
        Ok(output) => match serde_json::from_str::<Value>(output)
            .ok()
            .and_then(|v| v.get("path").and_then(Value::as_str).map(str::to_string))
        {
            Some(path) if path != subject => format!(" → `{}`", one_line(&path)),
            _ => String::new(),
        },
        Err(error) => format!(" — failed: {}", one_line(error)),
    };
    let subject = if subject.is_empty() {
        String::new()
    } else {
        format!(" {}", one_line(subject))
    };
    format!("\n\n> `{}`{subject}{result}\n\n", call.name)
}

fn one_line(text: &str) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    truncate(flat.trim(), 300)
}

fn truncate(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}…", &text[..cut]),
        None => text.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deltas_come_back_together_and_unfinished_calls_are_dropped() {
        let mut calls = Calls::default();
        calls.absorb(
            &json!({"tool_calls": [{"index": 0, "id": "c0", "type": "function",
            "function": {"name": "git_clone", "arguments": ""}}]}),
        );
        calls
            .absorb(&json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"url\":"}}]}));
        calls.absorb(
            &json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"https://x/y\"}"}}]}),
        );
        calls.absorb(
            &json!({"tool_calls": [{"index": 1, "id": "c1", "type": "function",
            "function": {"name": "download_url", "arguments": "{\"url\": \"http"}}]}),
        );
        calls.absorb(&json!({"content": "text"}));
        assert_eq!(
            calls.finished(),
            vec![Call {
                id: "c0".into(),
                name: "git_clone".into(),
                arguments: "{\"url\":\"https://x/y\"}".into(),
            }]
        );
    }

    #[test]
    fn a_step_line_names_the_call_and_where_it_went() {
        let call = Call {
            id: "c".into(),
            name: "git_clone".into(),
            arguments: r#"{"url":"https://github.com/a/b"}"#.into(),
        };
        assert_eq!(
            step_line(&call, Ok(r#"{"path":"/tmp/orangu-s/b","commit":"abc"}"#)),
            "\n\n> `git_clone` https://github.com/a/b → `/tmp/orangu-s/b`\n\n"
        );
        assert_eq!(
            step_line(&call, Err("git clone failed:\nnot found")),
            "\n\n> `git_clone` https://github.com/a/b — failed: git clone failed: not found\n\n"
        );
    }

    #[test]
    fn a_round_becomes_an_assistant_turn_and_its_results() {
        let calls = vec![Call {
            id: "c0".into(),
            name: "download_url".into(),
            arguments: r#"{"url":"https://x/a.txt"}"#.into(),
        }];
        let messages = turn_messages(" Fetching. ", &calls, &["{\"path\":\"/tmp/a.txt\"}".into()]);
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "assistant");
        assert_eq!(messages[0].content, "Fetching.");
        assert_eq!(
            messages[0].tool_calls.as_ref().unwrap()[0]["function"]["name"],
            "download_url"
        );
        assert_eq!(messages[1].role, "tool");
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("c0"));
    }

    #[test]
    fn only_the_offered_tools_are_declared() {
        let template = ChatTemplate::new("{{ messages }}".to_string());
        let tools = ConsoleTools::new(&template, "test-session");
        let names: Vec<&str> = tools
            .definitions
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|d| d.pointer("/function/name").and_then(Value::as_str))
            .collect();
        let mut expected: Vec<&str> = OFFERED.to_vec();
        expected.sort_unstable();
        let mut got = names.clone();
        got.sort_unstable();
        assert_eq!(got, expected);
        assert_eq!(tools.area, orangu::download::area_for("test-session"));
    }
}
