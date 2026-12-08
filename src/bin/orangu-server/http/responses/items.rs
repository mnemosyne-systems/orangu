//! A reply's pieces as Responses output items, and the stream events that
//! write them: the Responses counterpart of the Messages module's `Blocks`.

use super::store::new_id;
use crate::http::anthropic::Piece;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// A stream event: its name, and its data, which carries the same `type`.
pub(super) type Event = (&'static str, Value);

/// What the item being written is.
#[derive(Clone, Copy, PartialEq)]
enum Open {
    Reasoning,
    Message,
    Call { custom: bool },
}

pub(super) type Tidy = Box<dyn Fn(&str) -> String + Send>;

pub(super) struct Items {
    output: Vec<Value>,
    /// The item being written, always the last of `output`.
    open: Option<Open>,
    /// Server tool calls waiting for their result: their output index, by
    /// the call's id.
    pending: HashMap<String, usize>,
    /// The names of `custom` tools.
    custom: HashSet<String>,
    /// The namespace of each function tool declared in one, by name.
    namespaces: HashMap<String, String>,
    sequence: u64,
    /// Applied to the whole text of an item when it is done.
    tidy: Option<Tidy>,
}

impl Items {
    pub(super) fn new(custom: HashSet<String>, tidy: Option<Tidy>) -> Self {
        Self {
            output: Vec::new(),
            open: None,
            pending: HashMap::new(),
            custom,
            namespaces: HashMap::new(),
            sequence: 0,
            tidy,
        }
    }

    pub(super) fn namespaced(mut self, namespaces: HashMap<String, String>) -> Self {
        self.namespaces = namespaces;
        self
    }

    pub(super) fn output(&self) -> &[Value] {
        &self.output
    }

    /// An event, numbered in the order it is sent.
    pub(super) fn event(&mut self, kind: &'static str, mut data: Value) -> Event {
        data["type"] = json!(kind);
        data["sequence_number"] = json!(self.sequence);
        self.sequence += 1;
        (kind, data)
    }

    fn at(&self) -> usize {
        self.output.len().saturating_sub(1)
    }

    fn item_id(&self, index: usize) -> Value {
        self.output[index]["id"].clone()
    }

    /// Starts an item, closing the one being written.
    fn add(&mut self, item: Value, open: Option<Open>) -> Vec<Event> {
        let mut events = self.close();
        self.output.push(item.clone());
        self.open = open;
        let at = self.at();
        events.push(self.event(
            "response.output_item.added",
            json!({"output_index": at, "item": item}),
        ));
        events
    }

    fn done(&mut self, index: usize) -> Event {
        let item = self.output[index].clone();
        self.event(
            "response.output_item.done",
            json!({"output_index": index, "item": item}),
        )
    }

    fn tidied(&self, text: &str) -> String {
        match &self.tidy {
            Some(tidy) => tidy(text),
            None => text.to_string(),
        }
    }

    pub(super) fn push(&mut self, piece: Piece) -> Vec<Event> {
        match piece {
            Piece::Thinking(text) => self.reasoning(&text),
            Piece::Text(text) => self.text(&text),
            Piece::Citation(citation) => self.citation(&citation),
            Piece::CallOpen(block) => self.call_open(&block),
            Piece::CallInput(input) => self.call_input(&input),
            Piece::CallClose(block) => self.call_close(&block),
            Piece::Block(block) => self.block(&block),
        }
    }

    fn reasoning(&mut self, text: &str) -> Vec<Event> {
        let mut events = Vec::new();
        if self.open != Some(Open::Reasoning) {
            events = self.add(
                json!({"type": "reasoning", "id": new_id("rs_"), "summary": [],
                       "content": [{"type": "reasoning_text", "text": ""}]}),
                Some(Open::Reasoning),
            );
        }
        let at = self.at();
        if let Some(t) = self.output[at].pointer_mut("/content/0/text")
            && let Some(s) = t.as_str()
        {
            *t = json!(format!("{s}{text}"));
        }
        let id = self.item_id(at);
        events.push(self.event(
            "response.reasoning_text.delta",
            json!({"item_id": id, "output_index": at, "content_index": 0, "delta": text}),
        ));
        events
    }

    fn open_message(&mut self) -> Vec<Event> {
        let mut events = self.add(
            json!({"type": "message", "id": new_id("msg_"), "status": "in_progress",
                   "role": "assistant", "content": []}),
            Some(Open::Message),
        );
        let at = self.at();
        let part = json!({"type": "output_text", "text": "", "annotations": []});
        self.output[at]["content"] = json!([part]);
        let id = self.item_id(at);
        events.push(self.event(
            "response.content_part.added",
            json!({"item_id": id, "output_index": at, "content_index": 0, "part": part}),
        ));
        events
    }

    fn text(&mut self, text: &str) -> Vec<Event> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut events = Vec::new();
        if self.open != Some(Open::Message) {
            events = self.open_message();
        }
        let at = self.at();
        let part = &mut self.output[at]["content"][0];
        part["text"] = json!(format!(
            "{}{text}",
            part["text"].as_str().unwrap_or_default()
        ));
        let id = self.item_id(at);
        events.push(self.event(
            "response.output_text.delta",
            json!({"item_id": id, "output_index": at, "content_index": 0,
                   "delta": text, "logprobs": []}),
        ));
        events
    }

    /// A citation with a URL, as a `url_citation` of the text so far.
    fn citation(&mut self, citation: &Value) -> Vec<Event> {
        let Some(url) = citation.get("url").and_then(Value::as_str) else {
            return Vec::new();
        };
        let mut events = Vec::new();
        if self.open != Some(Open::Message) {
            events = self.open_message();
        }
        let at = self.at();
        let part = &mut self.output[at]["content"][0];
        let end = part["text"].as_str().unwrap_or_default().chars().count();
        let annotation = json!({"type": "url_citation", "url": url,
                                "title": citation.get("title").cloned().unwrap_or(json!("")),
                                "start_index": end, "end_index": end});
        let annotations = part["annotations"].as_array_mut();
        let index = annotations.as_ref().map_or(0, |a| a.len());
        if let Some(list) = annotations {
            list.push(annotation.clone());
        }
        let id = self.item_id(at);
        events.push(self.event(
            "response.output_text.annotation.added",
            json!({"item_id": id, "output_index": at, "content_index": 0,
                   "annotation_index": index, "annotation": annotation}),
        ));
        events
    }

    fn call_open(&mut self, block: &Value) -> Vec<Event> {
        let name = block["name"].as_str().unwrap_or_default();
        let custom = self.custom.contains(name);
        let item = if custom {
            json!({"type": "custom_tool_call", "id": new_id("ctc_"),
                   "call_id": block["id"], "name": name, "input": ""})
        } else {
            let mut item = json!({"type": "function_call", "id": new_id("fc_"), "call_id": block["id"],
                                  "name": name, "arguments": "", "status": "in_progress"});
            if let Some(namespace) = self.namespaces.get(name) {
                item["namespace"] = json!(namespace);
            }
            item
        };
        self.add(item, Some(Open::Call { custom }))
    }

    /// Input of a function call as it is written; a custom tool's input is
    /// sent whole once the call is, since what is written is its JSON.
    fn call_input(&mut self, input: &str) -> Vec<Event> {
        if input.is_empty() || self.open != Some(Open::Call { custom: false }) {
            return Vec::new();
        }
        let at = self.at();
        let args = &mut self.output[at]["arguments"];
        *args = json!(format!("{}{input}", args.as_str().unwrap_or_default()));
        let id = self.item_id(at);
        vec![self.event(
            "response.function_call_arguments.delta",
            json!({"item_id": id, "output_index": at, "delta": input}),
        )]
    }

    fn call_close(&mut self, block: &Value) -> Vec<Event> {
        let Some(Open::Call { custom }) = self.open else {
            return Vec::new();
        };
        self.open = None;
        let at = self.at();
        let id = self.item_id(at);
        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
        let mut events = Vec::new();
        if custom {
            let text = match input.get("input") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => String::new(),
            };
            self.output[at]["input"] = json!(text);
            events.push(self.event(
                "response.custom_tool_call_input.delta",
                json!({"item_id": id, "output_index": at, "delta": text}),
            ));
            events.push(self.event(
                "response.custom_tool_call_input.done",
                json!({"item_id": id, "output_index": at, "input": text}),
            ));
        } else {
            let arguments = input.to_string();
            self.output[at]["arguments"] = json!(arguments);
            self.output[at]["status"] = json!("completed");
            let name = self.output[at]["name"].clone();
            events.push(self.event(
                "response.function_call_arguments.done",
                json!({"item_id": id, "output_index": at, "name": name, "arguments": arguments}),
            ));
        }
        events.push(self.done(at));
        events
    }

    fn block(&mut self, block: &Value) -> Vec<Event> {
        let kind = block["type"].as_str().unwrap_or_default();
        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
        match kind {
            "tool_use" => {
                let mut events = self.call_open(block);
                if self.open == Some(Open::Call { custom: false }) {
                    events.extend(self.call_input(&input.to_string()));
                }
                events.extend(self.call_close(block));
                events
            }
            "server_tool_use" => {
                let action = match block["name"].as_str() {
                    Some("web_fetch") => json!({"type": "open_page", "url": input["url"]}),
                    _ => json!({"type": "search", "query": input["query"]}),
                };
                let mut events = self.add(
                    json!({"type": "web_search_call", "id": new_id("ws_"),
                           "status": "in_progress", "action": action}),
                    None,
                );
                let at = self.at();
                self.pending
                    .insert(block["id"].as_str().unwrap_or_default().to_string(), at);
                let id = self.item_id(at);
                for kind in [
                    "response.web_search_call.in_progress",
                    "response.web_search_call.searching",
                ] {
                    events.push(self.event(kind, json!({"item_id": id, "output_index": at})));
                }
                events
            }
            "mcp_tool_use" => {
                let mut events = self.add(
                    json!({"type": "mcp_call", "id": block["id"], "server_label": block["server_name"],
                           "name": block["name"], "arguments": input.to_string(),
                           "output": null, "error": null, "status": "in_progress"}),
                    None,
                );
                let at = self.at();
                self.pending
                    .insert(block["id"].as_str().unwrap_or_default().to_string(), at);
                let id = self.item_id(at);
                events.push(self.event(
                    "response.mcp_call.in_progress",
                    json!({"item_id": id, "output_index": at}),
                ));
                events
            }
            "web_search_tool_result" | "web_fetch_tool_result" | "mcp_tool_result" => {
                let call = block["tool_use_id"].as_str().unwrap_or_default();
                let Some(at) = self.pending.remove(call) else {
                    return Vec::new();
                };
                let mut events = self.close();
                let failed = block["is_error"] == true
                    || block["content"]["type"]
                        .as_str()
                        .is_some_and(|t| t.ends_with("_error"));
                let item = &mut self.output[at];
                item["status"] = json!(if failed { "failed" } else { "completed" });
                let finished = if kind == "mcp_tool_result" {
                    let text = block["content"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|p| p["text"].as_str())
                        .collect::<Vec<_>>()
                        .join("\n");
                    item[if failed { "error" } else { "output" }] = json!(text);
                    if failed {
                        "response.mcp_call.failed"
                    } else {
                        "response.mcp_call.completed"
                    }
                } else {
                    if let Some(results) = block["content"].as_array() {
                        item["action"]["sources"] = results
                            .iter()
                            .filter_map(|r| r["url"].as_str())
                            .map(|url| json!({"type": "url", "url": url}))
                            .collect();
                    }
                    "response.web_search_call.completed"
                };
                let id = self.item_id(at);
                events.push(self.event(finished, json!({"item_id": id, "output_index": at})));
                events.push(self.done(at));
                events
            }
            _ => Vec::new(),
        }
    }

    /// Finishes the item being written.
    pub(super) fn close(&mut self) -> Vec<Event> {
        let Some(open) = self.open.take() else {
            return Vec::new();
        };
        let at = self.at();
        let id = self.item_id(at);
        let mut events = Vec::new();
        match open {
            Open::Reasoning => {
                let text = self.output[at]["content"][0]["text"]
                    .as_str()
                    .unwrap_or_default();
                let text = self.tidied(text);
                self.output[at]["content"][0]["text"] = json!(text);
                events.push(self.event(
                    "response.reasoning_text.done",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "text": text}),
                ));
            }
            Open::Message => {
                let text = self.output[at]["content"][0]["text"]
                    .as_str()
                    .unwrap_or_default();
                let text = self.tidied(text);
                self.output[at]["content"][0]["text"] = json!(text);
                self.output[at]["status"] = json!("completed");
                events.push(self.event(
                    "response.output_text.done",
                    json!({"item_id": id, "output_index": at, "content_index": 0,
                           "text": text, "logprobs": []}),
                ));
                let part = self.output[at]["content"][0].clone();
                events.push(self.event(
                    "response.content_part.done",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "part": part}),
                ));
            }
            // A call cut off before its close.
            Open::Call { .. } => {}
        }
        events.push(self.done(at));
        events
    }

    /// The text of the reply's messages: the SDKs' `output_text`.
    pub(super) fn output_text(&self) -> String {
        self.output
            .iter()
            .filter(|item| item["type"] == "message")
            .flat_map(|item| item["content"].as_array().cloned().unwrap_or_default())
            .filter_map(|part| part["text"].as_str().map(str::to_string))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names(events: &[Event]) -> Vec<&'static str> {
        events.iter().map(|(name, _)| *name).collect()
    }

    #[test]
    fn a_reply_with_reasoning_text_and_a_streamed_call() {
        let mut items = Items::new(HashSet::new(), None);
        let mut events = Vec::new();
        for piece in [
            Piece::Thinking("hm".into()),
            Piece::Thinking("m".into()),
            Piece::Text("Let me".into()),
            Piece::Text(" check.".into()),
            Piece::CallOpen(
                json!({"type": "tool_use", "id": "toolu_a_0", "name": "get", "input": {}}),
            ),
            Piece::CallInput("{\"city\":".into()),
            Piece::CallInput("\"Oslo\"}".into()),
            Piece::CallClose(json!({"type": "tool_use", "id": "toolu_a_0", "name": "get",
                                    "input": {"city": "Oslo"}})),
        ] {
            events.extend(items.push(piece));
        }
        events.extend(items.close());
        assert_eq!(
            names(&events),
            vec![
                "response.output_item.added",
                "response.reasoning_text.delta",
                "response.reasoning_text.delta",
                "response.reasoning_text.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
            ]
        );
        for (n, (_, data)) in events.iter().enumerate() {
            assert_eq!(data["sequence_number"], n as u64);
        }
        let output = items.output();
        assert_eq!(output[0]["content"][0]["text"], "hmm");
        assert_eq!(output[1]["content"][0]["text"], "Let me check.");
        assert_eq!(output[1]["status"], "completed");
        assert_eq!(output[2]["call_id"], "toolu_a_0");
        assert_eq!(output[2]["arguments"], "{\"city\":\"Oslo\"}");
        assert_eq!(items.output_text(), "Let me check.");
        // What the stream ended with is what the response holds.
        assert_eq!(events[11].1["item"], output[1]);
        assert_eq!(events[16].1["item"], output[2]);
    }

    #[test]
    fn a_custom_tool_call_carries_its_input_string() {
        let mut items = Items::new(HashSet::from(["apply_patch".to_string()]), None);
        let block = json!({"type": "tool_use", "id": "toolu_b_0", "name": "apply_patch",
                           "input": {"input": "*** Begin Patch"}});
        let events = items.push(Piece::Block(block));
        assert_eq!(
            names(&events),
            vec![
                "response.output_item.added",
                "response.custom_tool_call_input.delta",
                "response.custom_tool_call_input.done",
                "response.output_item.done",
            ]
        );
        assert_eq!(items.output()[0]["type"], "custom_tool_call");
        assert_eq!(items.output()[0]["input"], "*** Begin Patch");
    }

    #[test]
    fn a_namespaced_call_carries_its_namespace() {
        let mut items = Items::new(HashSet::new(), None)
            .namespaced(HashMap::from([("spawn".to_string(), "agents".to_string())]));
        items.push(Piece::Block(
            json!({"type": "tool_use", "id": "toolu_b_1", "name": "spawn", "input": {}}),
        ));
        assert_eq!(items.output()[0]["namespace"], "agents");
    }

    #[test]
    fn a_search_is_done_when_its_result_comes() {
        let mut items = Items::new(HashSet::new(), None);
        let mut events = items.push(Piece::Block(json!({"type": "server_tool_use",
            "id": "srvtoolu_c_0", "name": "web_search", "input": {"query": "rust"}})));
        events.extend(items.push(Piece::Block(json!({"type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_c_0", "content": [{"type": "web_search_result", "url": "https://r.example"}]}))));
        events.extend(items.push(Piece::Text("Found.".into())));
        events.extend(items.close());
        let output = items.output();
        assert_eq!(output[0]["status"], "completed");
        assert_eq!(output[0]["action"]["query"], "rust");
        assert_eq!(
            output[0]["action"]["sources"][0]["url"],
            "https://r.example"
        );
        assert_eq!(output[1]["type"], "message");
        assert_eq!(names(&events)[3], "response.web_search_call.completed");
    }

    #[test]
    fn tidy_applies_to_whole_text() {
        let mut items = Items::new(
            HashSet::new(),
            Some(Box::new(|t: &str| t.trim().to_string())),
        );
        items.push(Piece::Text(" hi ".into()));
        items.close();
        assert_eq!(items.output()[0]["content"][0]["text"], "hi");
    }
}
