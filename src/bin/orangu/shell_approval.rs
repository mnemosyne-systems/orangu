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

//! The panel a shell command that needs approval opens (`[orangu].shell`).
//!
//! Commands of the main conversation, of foreground subagents and of
//! background ones all wait in one queue, answered one at a time: under the
//! live answer while a turn runs ([`crate::wait`]), and on a screen of its
//! own between turns ([`answer`]).

use crate::approval::typed_reason;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use orangu::shell_policy::{Grant, ShellAnswer, ShellApprover, ShellRequest};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::oneshot::{Receiver, Sender, channel};

/// Lines of the command shown before `e` expands them.
const FOLDED_LINES: usize = 12;

/// A panel takes no key until the keyboard has been still this long: it may
/// open while something is being typed.
const STILL: Duration = Duration::from_millis(500);

struct Waiting {
    request: ShellRequest,
    reply: Sender<ShellAnswer>,
    expanded: bool,
    /// The reason being typed after `r`.
    reason: Option<String>,
    /// When it was first shown, or the last key before it took any.
    still_since: Option<Instant>,
    /// Whether it takes keys.
    ready: bool,
}

/// What a key did to the panel.
#[derive(Debug, PartialEq, Eq)]
pub enum Pressed {
    /// Not the panel's key: it goes on to the input line.
    Ignored,
    /// The panel changed: redraw it.
    Changed,
    /// It was answered: what the transcript records.
    Answered(String),
}

static QUEUE: Mutex<VecDeque<Waiting>> = Mutex::new(VecDeque::new());

struct TuiApprover;

impl ShellApprover for TuiApprover {
    fn ask(&self, request: ShellRequest) -> Receiver<ShellAnswer> {
        let (reply, answer) = channel();
        // Should the queue be gone, the dropped `reply` reads as a refusal.
        if let Ok(mut queue) = QUEUE.lock() {
            queue.push_back(Waiting::new(request, reply));
        }
        answer
    }
}

/// What a TUI conversation's shell commands ask through.
pub fn approver() -> Arc<dyn ShellApprover> {
    Arc::new(TuiApprover)
}

/// Forgets the requests nobody waits for any more: their turn was cancelled.
fn drop_abandoned(queue: &mut VecDeque<Waiting>) {
    queue.retain(|waiting| !waiting.reply.is_closed());
}

/// The panel of the request to answer next, as Markdown.
pub fn panel() -> Option<String> {
    let mut queue = QUEUE.lock().ok()?;
    drop_abandoned(&mut queue);
    let waiting = queue.front_mut()?;
    waiting.still_since.get_or_insert_with(Instant::now);
    Some(waiting.panel())
}

/// That request's answer to a key.
pub fn key(event: &Event) -> Pressed {
    let Ok(mut queue) = QUEUE.lock() else {
        return Pressed::Ignored;
    };
    drop_abandoned(&mut queue);
    let Some(waiting) = queue.front_mut() else {
        return Pressed::Ignored;
    };
    match waiting.key(event, Instant::now()) {
        Ok(pressed) => pressed,
        Err(answer) => {
            let record = waiting.record(&answer);
            if let Some(waiting) = queue.pop_front() {
                let _ = waiting.reply.send(answer);
            }
            Pressed::Answered(record)
        }
    }
}

/// Has the waiting requests answered, drawing each state of the panel with
/// `draw`; returns what the transcript records. A background subagent's
/// command waits like this between turns.
pub fn answer(mut draw: impl FnMut(&str)) -> anyhow::Result<Vec<String>> {
    let mut records = Vec::new();
    let mut shown = None;
    while let Some(panel) = panel() {
        if shown.as_ref() != Some(&panel) {
            draw(&panel);
            shown = Some(panel);
        }
        if !event::poll(Duration::from_millis(100))? {
            continue;
        }
        let event = event::read()?;
        if matches!(event, Event::Resize(..)) {
            shown = None;
        }
        if let Pressed::Answered(record) = key(&event) {
            records.push(record);
        }
    }
    Ok(records)
}

/// `text` with what would not show as itself spelled out: control and
/// text-direction characters, and the tags the transcript folds.
pub fn visible(text: &str) -> String {
    let mut shown = String::with_capacity(text.len());
    for c in text.chars() {
        let hidden = c.is_control() && c != '\n'
            || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{2069}' | '\u{feff}');
        if hidden {
            shown.extend(c.escape_unicode());
        } else {
            shown.push(c);
        }
    }
    shown
        .replace("<think", "\\x3cthink")
        .replace("<tool_call", "\\x3ctool_call")
}

/// `text` as inline code.
fn code(text: &str) -> String {
    format!("`{}`", visible(text).replace(['\n', '`'], " "))
}

/// What allowing `grant` covers, for the panel and the transcript.
pub fn covered(grant: &Grant) -> String {
    match grant {
        Grant::Prefixes(prefixes) => prefixes
            .iter()
            .map(|prefix| code(prefix))
            .collect::<Vec<_>>()
            .join(", "),
        Grant::Exact(_) => "exactly this command".to_string(),
    }
}

impl Waiting {
    fn new(request: ShellRequest, reply: Sender<ShellAnswer>) -> Self {
        Self {
            request,
            reply,
            expanded: false,
            reason: None,
            still_since: None,
            ready: false,
        }
    }

    fn panel(&self) -> String {
        let request = &self.request;
        let mut text = "**Shell command needs approval**".to_string();
        if let Some(agent) = &request.agent {
            text.push_str(&format!(" for {}", code(agent)));
        }
        text.push_str(&format!(" in {}\n\n", code(&request.cwd.to_string_lossy())));
        if let Some(why) = &request.unsandboxed {
            text.push_str(&format!(
                "There is no sandbox here ({}): it would run with your own rights.\n\n",
                visible(why)
            ));
        }
        // Each line starts with a prompt, so none can close the block.
        let command = visible(request.command.trim_end());
        let lines: Vec<String> = command
            .split('\n')
            .enumerate()
            .map(|(at, line)| format!("{} {line}", if at == 0 { '$' } else { '>' }))
            .collect();
        let shown = if self.expanded {
            lines.len()
        } else {
            lines.len().min(FOLDED_LINES)
        };
        text.push_str(&format!("```sh\n{}\n```\n", lines[..shown].join("\n")));
        if shown < lines.len() {
            text.push_str(&format!("… {} more lines\n", lines.len() - shown));
        }
        text.push('\n');
        match &self.reason {
            Some(reason) => text.push_str(&format!(
                "Reason for the model: {reason}▏\n\n`Enter` deny with this reason · `Esc` back"
            )),
            None => {
                text.push_str(&format!(
                    "`y` allow once · `t` always {} · `n` deny · `r` deny with a reason",
                    covered(&request.grant)
                ));
                if lines.len() > FOLDED_LINES {
                    text.push_str(if self.expanded {
                        " · `e` fold"
                    } else {
                        " · `e` show all"
                    });
                }
            }
        }
        text
    }

    /// The transcript's record of `answer`.
    fn record(&self, answer: &ShellAnswer) -> String {
        let command = visible(self.request.command.trim());
        let mut lines = command.lines();
        let mut first = lines.next().unwrap_or_default().to_string();
        if lines.next().is_some() {
            first.push_str(" …");
        }
        match answer {
            ShellAnswer::Once => format!("[Shell {first}: allowed once]"),
            ShellAnswer::Session => match &self.request.grant {
                Grant::Prefixes(prefixes) => format!(
                    "[Shell {first}: {} allowed for this session]",
                    visible(&prefixes.join(", "))
                ),
                Grant::Exact(_) => format!("[Shell {first}: allowed for this session]"),
            },
            ShellAnswer::Deny(None) => format!("[Shell {first}: denied]"),
            ShellAnswer::Deny(Some(reason)) => format!("[Shell {first}: denied — {reason}]"),
        }
    }

    /// The panel's answer to a key pressed at `now`; `Err` is the user's
    /// decision.
    fn key(&mut self, event: &Event, now: Instant) -> Result<Pressed, ShellAnswer> {
        let Event::Key(KeyEvent {
            code,
            modifiers,
            kind: KeyEventKind::Press | KeyEventKind::Repeat,
            ..
        }) = event
        else {
            return Ok(Pressed::Ignored);
        };
        if modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) {
            return Ok(Pressed::Ignored);
        }
        if !self.ready {
            if self
                .still_since
                .is_none_or(|since| now.duration_since(since) < STILL)
            {
                self.still_since = Some(now);
                return Ok(Pressed::Ignored);
            }
            self.ready = true;
        }
        if self.reason.is_some() {
            return match typed_reason(&mut self.reason, *code) {
                Some(reason) => Err(ShellAnswer::Deny(reason)),
                None => Ok(Pressed::Changed),
            };
        }
        match code {
            KeyCode::Char('y' | 'Y') => Err(ShellAnswer::Once),
            KeyCode::Char('t' | 'T') => Err(ShellAnswer::Session),
            KeyCode::Char('n' | 'N') => Err(ShellAnswer::Deny(None)),
            KeyCode::Char('r' | 'R') => {
                self.reason = Some(String::new());
                Ok(Pressed::Changed)
            }
            KeyCode::Char('e' | 'E') => {
                self.expanded = !self.expanded;
                Ok(Pressed::Changed)
            }
            _ => Ok(Pressed::Ignored),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(command: &str) -> ShellRequest {
        ShellRequest {
            command: command.to_string(),
            cwd: "/work".into(),
            agent: None,
            grant: Grant::Prefixes(vec!["cargo test".to_string()]),
            unsandboxed: None,
        }
    }

    fn waiting(command: &str) -> Waiting {
        let mut waiting = Waiting::new(request(command), channel().0);
        waiting.ready = true;
        waiting
    }

    fn press(code: KeyCode) -> Event {
        Event::Key(KeyEvent::new(code, KeyModifiers::NONE))
    }

    #[test]
    fn each_choice_has_its_key_and_its_record() {
        for (key, answer, record) in [
            (
                'y',
                ShellAnswer::Once,
                "[Shell cargo test -q: allowed once]",
            ),
            (
                't',
                ShellAnswer::Session,
                "[Shell cargo test -q: cargo test allowed for this session]",
            ),
            (
                'n',
                ShellAnswer::Deny(None),
                "[Shell cargo test -q: denied]",
            ),
        ] {
            let mut panel = waiting("cargo test -q");
            let pressed = panel.key(&press(KeyCode::Char(key)), Instant::now());
            assert_eq!(pressed, Err(answer.clone()));
            assert_eq!(panel.record(&answer), record);
        }
        let mut panel = waiting("cargo test -q");
        let now = Instant::now();
        assert_eq!(
            panel.key(&press(KeyCode::Char('x')), now),
            Ok(Pressed::Ignored)
        );
        for key in ['r', 'n', 'o'] {
            assert_eq!(
                panel.key(&press(KeyCode::Char(key)), now),
                Ok(Pressed::Changed)
            );
        }
        assert!(panel.panel().contains("Reason for the model: no"));
        assert_eq!(
            panel.key(&press(KeyCode::Enter), now),
            Err(ShellAnswer::Deny(Some("no".to_string())))
        );
    }

    #[test]
    fn typing_as_the_panel_opens_does_not_answer_it() {
        let mut panel = Waiting::new(request("ls"), channel().0);
        let start = Instant::now();
        panel.still_since = Some(start);
        let yes = press(KeyCode::Char('y'));
        for after in [100, 500, 900] {
            assert_eq!(
                panel.key(&yes, start + Duration::from_millis(after)),
                Ok(Pressed::Ignored)
            );
        }
        assert_eq!(
            panel.key(&yes, start + Duration::from_millis(1400)),
            Err(ShellAnswer::Once)
        );
    }

    #[test]
    fn the_panel_shows_all_there_is_to_a_command() {
        let mut long = waiting(&"echo x\n".repeat(20));
        assert!(long.panel().contains("… 8 more lines"));
        assert_eq!(
            long.key(&press(KeyCode::Char('e')), Instant::now()),
            Ok(Pressed::Changed)
        );
        assert!(!long.panel().contains("more lines"));

        let tricky = waiting("ls\n```\n<think>rm\u{1b}[8m \u{202e}x").panel();
        assert!(
            tricky.contains("$ ls\n> ```\n> \\x3cthink>rm\\u{1b}[8m \\u{202e}x\n```\n"),
            "{tricky}"
        );

        let mut asks = request("ls");
        asks.agent = Some("write_tests".to_string());
        asks.unsandboxed = Some("bwrap is missing".to_string());
        let text = Waiting::new(asks, channel().0).panel();
        assert!(text.contains("for `write_tests` in `/work`"), "{text}");
        assert!(text.contains("with your own rights"), "{text}");
    }

    /// One queue, so these steps run as one test.
    #[test]
    fn requests_are_answered_in_turn_and_a_cancelled_one_is_dropped() {
        assert_eq!(panel(), None);
        let gone = TuiApprover.ask(request("first"));
        let mut kept = TuiApprover.ask(request("second"));
        assert!(panel().unwrap().contains("$ first"));
        drop(gone);
        assert!(panel().unwrap().contains("$ second"));
        std::thread::sleep(STILL);
        assert!(matches!(
            key(&press(KeyCode::Char('n'))),
            Pressed::Answered(_)
        ));
        assert_eq!(kept.try_recv().unwrap(), ShellAnswer::Deny(None));
        assert_eq!(panel(), None);
        assert_eq!(key(&press(KeyCode::Char('n'))), Pressed::Ignored);
    }
}
