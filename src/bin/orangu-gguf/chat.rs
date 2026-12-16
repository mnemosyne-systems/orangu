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
}

/// A chat template, and the spellings of the tokens it may name.
pub struct Renderer {
    template: ChatTemplate,
    bos: String,
    eos: String,
}

impl Renderer {
    pub fn new(template: &str, bos: String, eos: String) -> Self {
        Renderer {
            template: ChatTemplate::new(template.to_string()),
            bos,
            eos,
        }
    }

    fn render(&self, messages: &[ChatMessage], prompt: bool) -> Result<String> {
        self.template
            .render(messages, prompt, &self.bos, &self.eos, Reasoning::default())
    }

    /// One JSONL line as text in pieces, each with whether it is learned.
    pub fn pieces(&self, line: &str) -> Result<Vec<(String, bool)>> {
        let line: Line =
            serde_json::from_str(line).context("not a {\"messages\": [...]} object")?;
        let messages = &line.messages;
        ensure!(
            messages.iter().any(|m| m.role == "assistant"),
            "no assistant turn"
        );
        let whole = self.render(messages, false)?;
        let mut pieces = Vec::new();
        let mut at = 0;
        for (i, m) in messages.iter().enumerate() {
            if m.role != "assistant" {
                continue;
            }
            let prompt = self.render(&messages[..i], true)?;
            let through = self.render(&messages[..=i], false)?;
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
