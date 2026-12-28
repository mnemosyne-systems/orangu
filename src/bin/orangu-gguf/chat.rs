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

//! Conversations to train on (`conversations`): each line of a JSONL file
//! rendered with the model's chat template, and split where the assistant
//! speaks. Only what the assistant says is learned; the rest is read.
//!
//! A turn's text is what rendering the conversation through it adds to
//! rendering it up to the turn with the prompt for a reply: the template's
//! own markup around the turn goes with it, its end of turn among it.

use anyhow::{Context, Result, ensure};
use orangu::engine::chat_template::{ChatMessage, ChatTemplate, Reasoning};
use serde::Deserialize;

#[derive(Deserialize)]
struct Line {
    messages: Vec<ChatMessage>,
    /// The tools the conversation offers, in the OpenAI shape a chat request
    /// sends them in.
    #[serde(default)]
    tools: Option<serde_json::Value>,
}

/// A chat template, and the spellings of the tokens it may name.
pub struct Renderer {
    template: ChatTemplate,
    bos: String,
    eos: String,
    /// The tools of a line that lists none.
    tools: Option<serde_json::Value>,
}

impl Renderer {
    pub fn new(template: &str, bos: String, eos: String) -> Self {
        Renderer {
            template: ChatTemplate::new(template.to_string()),
            bos,
            eos,
            tools: None,
        }
    }

    /// Offers `tools` to every line that does not list its own.
    pub fn with_tools(mut self, tools: Option<serde_json::Value>) -> Self {
        self.tools = tools;
        self
    }

    fn render(
        &self,
        messages: &[ChatMessage],
        tools: Option<&serde_json::Value>,
        prompt: bool,
    ) -> Result<String> {
        self.template.render_with_tools(
            messages,
            prompt,
            &self.bos,
            &self.eos,
            Reasoning::default(),
            tools,
        )
    }

    /// One JSONL line as text in pieces, each with whether it is learned.
    pub fn pieces(&self, line: &str) -> Result<Vec<(String, bool)>> {
        let line: Line =
            serde_json::from_str(line).context("not a {\"messages\": [...]} object")?;
        let messages = &line.messages;
        let tools = line
            .tools
            .as_ref()
            .or(self.tools.as_ref())
            .filter(|t| t.as_array().is_some_and(|a| !a.is_empty()));
        ensure!(
            messages.iter().any(|m| m.role == "assistant"),
            "no assistant turn"
        );
        let whole = self.render(messages, tools, false)?;
        let mut pieces = Vec::new();
        let mut at = 0;
        for (i, m) in messages.iter().enumerate() {
            if m.role != "assistant" {
                continue;
            }
            let prompt = self.render(&messages[..i], tools, true)?;
            let through = self.render(&messages[..=i], tools, false)?;
            ensure!(
                prompt.len() >= at
                    && through.starts_with(&prompt)
                    && whole.starts_with(&through)
                    && whole[..at] == prompt[..at],
                "the template renders turn {i} differently once more follows it"
            );
            pieces.push((whole[at..prompt.len()].to_string(), false));
            pieces.push((whole[prompt.len()..through.len()].to_string(), true));
            at = through.len();
        }
        pieces.push((whole[at..].to_string(), false));
        pieces.retain(|(text, _)| !text.is_empty());
        Ok(pieces)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    #[test]
    fn only_what_the_assistant_says_is_learned() {
        let r = Renderer::new(CHATML, String::new(), String::new());
        let line = r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."},{"role":"user","content":"Bye"},{"role":"assistant","content":"Bye."}]}"#;
        let pieces = r.pieces(line).unwrap();
        let learned: Vec<&str> = pieces
            .iter()
            .filter(|(_, l)| *l)
            .map(|(t, _)| t.as_str())
            .collect();
        assert_eq!(learned, ["Hello.<|im_end|>\n", "Bye.<|im_end|>\n"]);
        let text: String = pieces.iter().map(|(t, _)| t.as_str()).collect();
        assert!(text.starts_with("<|im_start|>system\nBe brief.<|im_end|>\n"));
        assert!(text.ends_with("<|im_start|>assistant\nBye.<|im_end|>\n"));
    }

    /// Without tools the default template is plain ChatML.
    #[test]
    fn the_default_template_without_tools_is_chatml() {
        let line = r#"{"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."}]}"#;
        let ours = Renderer::new(crate::vocab::CHAT_TEMPLATE, String::new(), String::new());
        let plain = Renderer::new(CHATML, String::new(), String::new());
        assert_eq!(ours.pieces(line).unwrap(), plain.pieces(line).unwrap());
    }

    /// A conversation with tools teaches the calls in the syntax the server
    /// reads back.
    #[test]
    fn a_tool_call_is_learned_in_the_syntax_the_server_reads() {
        let r = Renderer::new(crate::vocab::CHAT_TEMPLATE, String::new(), String::new());
        let line = r#"{"tools":[{"type":"function","function":{"name":"git_clone","parameters":{"type":"object","properties":{"url":{"type":"string"}},"required":["url"]}}}],
            "messages":[{"role":"system","content":"You are a coding assistant."},
            {"role":"user","content":"Get ripgrep."},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"git_clone","arguments":"{\"url\":\"https://github.com/BurntSushi/ripgrep\"}"}}]},
            {"role":"tool","tool_call_id":"c1","content":"{\"path\":\"ripgrep\"}"},
            {"role":"assistant","content":"Cloned into ripgrep."}]}"#;
        let pieces = r.pieces(line).unwrap();
        let text: String = pieces.iter().map(|(t, _)| t.as_str()).collect();
        assert!(text.starts_with("<|im_start|>system\nYou are a coding assistant.\n\n# Tools"));
        assert!(
            text.contains("<tools>\n{") && text.contains("\"git_clone\""),
            "{text}"
        );
        assert_eq!(text.matches("<|im_start|>system").count(), 1);

        let learned: Vec<&str> = pieces
            .iter()
            .filter(|(_, l)| *l)
            .map(|(t, _)| t.as_str())
            .collect();
        assert_eq!(learned.len(), 2);
        let split = orangu::engine::tool_calls::split(learned[0]);
        assert_eq!(split.calls.len(), 1, "{}", learned[0]);
        assert_eq!(split.calls[0].name, "git_clone");
        let arguments: serde_json::Value = serde_json::from_str(&split.calls[0].arguments).unwrap();
        assert_eq!(arguments["url"], "https://github.com/BurntSushi/ripgrep");
        assert_eq!(learned[1], "Cloned into ripgrep.<|im_end|>\n");
    }

    /// The manifest's tools go to the lines that list none, and a line's
    /// own list wins.
    #[test]
    fn a_line_without_tools_takes_the_manifests() {
        let ours = serde_json::json!([{"type": "function", "function": {"name": "download_url"}}]);
        let r = Renderer::new(crate::vocab::CHAT_TEMPLATE, String::new(), String::new())
            .with_tools(Some(ours));
        let text = |line: &str| -> String {
            r.pieces(line)
                .unwrap()
                .into_iter()
                .map(|(t, _)| t)
                .collect()
        };
        let plain = text(
            r#"{"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."}]}"#,
        );
        assert!(plain.contains("\"download_url\""), "{plain}");
        let own = text(
            r#"{"tools":[{"type":"function","function":{"name":"git_clone"}}],"messages":[{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello."}]}"#,
        );
        assert!(
            own.contains("\"git_clone\"") && !own.contains("download_url"),
            "{own}"
        );
    }

    #[test]
    fn a_line_without_a_reply_is_refused() {
        let r = Renderer::new(CHATML, String::new(), String::new());
        assert!(
            r.pieces(r#"{"messages":[{"role":"user","content":"Hi"}]}"#)
                .is_err()
        );
        assert!(r.pieces("[1, 2]").is_err());
    }
}
