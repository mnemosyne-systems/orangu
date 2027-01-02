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

//! Native readline for editable text; small arrow-key menus for choices.

use anyhow::{Result, bail};
use crossterm::{
    cursor::{MoveToColumn, MoveToNextLine, MoveUp},
    event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
    execute,
    terminal::{self, Clear, ClearType},
};
use rustyline::{
    Config, Context, Editor, Helper,
    completion::{Completer, Pair},
    error::ReadlineError,
    highlight::Highlighter,
    hint::Hinter,
    history::DefaultHistory,
    validate::Validator,
};
use std::{
    borrow::Cow,
    io::{self, BufRead, Write},
};

pub trait Questions {
    fn text(&mut self, label: &str, default: &str, suggestions: &[String]) -> Result<String>;
    fn select(&mut self, label: &str, choices: &[String], default: &str) -> Result<String>;
    fn checklist(&mut self, choices: &[String]) -> Result<Vec<String>>;
    fn note(&mut self, text: &str) -> Result<()>;
}

fn prompt(label: &str, default: &str) -> String {
    if default.is_empty() {
        format!("{label}: ")
    } else {
        format!("{label} [{default}]: ")
    }
}

pub struct Lines<R, W> {
    pub input: R,
    pub output: W,
}

impl<R: BufRead, W: Write> Questions for Lines<R, W> {
    fn text(&mut self, label: &str, default: &str, _: &[String]) -> Result<String> {
        write!(self.output, "{}", prompt(label, default))?;
        self.output.flush()?;
        let mut line = String::new();
        if self.input.read_line(&mut line)? == 0 {
            bail!("input ended; no manifest written");
        }
        let value = line.trim();
        Ok(if value.is_empty() { default } else { value }.to_string())
    }
    fn select(&mut self, label: &str, choices: &[String], default: &str) -> Result<String> {
        self.note(
            &choices
                .iter()
                .enumerate()
                .map(|(i, c)| format!("{}. {c}", i + 1))
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
        loop {
            let answer = self.text(label, default, &[])?;
            if let Ok(index) = answer.parse::<usize>()
                && let Some(value) = index.checked_sub(1).and_then(|i| choices.get(i))
            {
                return Ok(value.clone());
            }
            if let Some(choice) = choices.iter().find(|c| c.eq_ignore_ascii_case(&answer)) {
                return Ok(choice.clone());
            }
            self.note("Choose a listed value or number.")?;
        }
    }
    fn checklist(&mut self, choices: &[String]) -> Result<Vec<String>> {
        for choice in choices {
            self.note(&format!("[x] {choice}"))?;
        }
        loop {
            let value = self.text("Tools (all, none, or comma-separated names)", "all", &[])?;
            if value.eq_ignore_ascii_case("all") {
                return Ok(choices.to_vec());
            }
            if value.eq_ignore_ascii_case("none") {
                return Ok(Vec::new());
            }
            let selected: Vec<String> = value.split(',').map(|s| s.trim().to_string()).collect();
            if selected.iter().all(|s| choices.contains(s)) {
                return Ok(choices
                    .iter()
                    .filter(|c| selected.contains(c))
                    .cloned()
                    .collect());
            }
            self.note("Choose tool names from the list.")?;
        }
    }
    fn note(&mut self, text: &str) -> Result<()> {
        writeln!(self.output, "{text}")?;
        Ok(())
    }
}

pub struct Terminal;

impl Questions for Terminal {
    fn text(&mut self, label: &str, default: &str, suggestions: &[String]) -> Result<String> {
        let config = Config::builder()
            .completion_type(rustyline::CompletionType::List)
            .build();
        let mut editor: Editor<Hints, DefaultHistory> = Editor::with_config(config)?;
        editor.set_helper(Some(Hints {
            suggestions: suggestions.to_vec(),
            default: default.to_string(),
        }));
        // Both arrows start suggesting on a blank line, then cycle in either
        // direction. Readline retains editing, Unicode, undo and cancellation.
        for (key, backwards) in [
            (rustyline::KeyCode::Up, true),
            (rustyline::KeyCode::Down, false),
        ] {
            if !suggestions.is_empty() {
                editor.bind_sequence(
                    rustyline::KeyEvent(key, rustyline::Modifiers::NONE),
                    rustyline::EventHandler::Conditional(Box::new(SourceCycle {
                        options: suggestions.to_vec(),
                        backwards,
                    })),
                );
            }
        }
        match editor.readline(&prompt(label, default)) {
            Ok(value) => Ok(if value.trim().is_empty() {
                default.to_string()
            } else {
                value.trim().to_string()
            }),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                bail!("input ended; no manifest written")
            }
            Err(error) => Err(error.into()),
        }
    }
    fn select(&mut self, label: &str, choices: &[String], default: &str) -> Result<String> {
        let menu = menu(
            label,
            choices,
            choices.iter().position(|c| c == default).unwrap_or(0),
            false,
        )?;
        Ok(choices[menu.cursor].clone())
    }
    fn checklist(&mut self, choices: &[String]) -> Result<Vec<String>> {
        if choices.is_empty() {
            return Ok(Vec::new());
        }
        let menu = menu(
            "Tools — Up/Down, Space to toggle, Enter to accept",
            choices,
            0,
            true,
        )?;
        Ok(choices
            .iter()
            .zip(menu.enabled)
            .filter(|(_, on)| *on)
            .map(|(name, _)| name.clone())
            .collect())
    }
    fn note(&mut self, text: &str) -> Result<()> {
        println!("{text}");
        Ok(())
    }
}

struct Hints {
    suggestions: Vec<String>,
    default: String,
}

struct SourceCycle {
    options: Vec<String>,
    backwards: bool,
}
impl SourceCycle {
    fn next(&self, line: &str) -> Option<String> {
        if self.options.is_empty() {
            return None;
        }
        let index = self
            .options
            .iter()
            .position(|s| s == line)
            .map_or(0, |index| {
                if self.backwards {
                    (index + self.options.len() - 1) % self.options.len()
                } else {
                    (index + 1) % self.options.len()
                }
            });
        Some(self.options[index].clone())
    }
}
impl rustyline::ConditionalEventHandler for SourceCycle {
    fn handle(
        &self,
        _: &rustyline::Event,
        _: rustyline::RepeatCount,
        _: bool,
        context: &rustyline::EventContext<'_>,
    ) -> Option<rustyline::Cmd> {
        Some(rustyline::Cmd::Replace(
            rustyline::Movement::WholeLine,
            self.next(context.line()),
        ))
    }
}
impl Completer for Hints {
    type Candidate = Pair;
    fn complete(
        &self,
        line: &str,
        pos: usize,
        _: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        Ok((
            0,
            self.suggestions
                .iter()
                .filter(|s| s.starts_with(&line[..pos]))
                .map(|s| Pair {
                    display: s.clone(),
                    replacement: s.clone(),
                })
                .collect(),
        ))
    }
}
impl Hinter for Hints {
    type Hint = String;
    fn hint(&self, line: &str, pos: usize, _: &Context<'_>) -> Option<String> {
        if pos != line.len() {
            return None;
        }
        if line.is_empty() {
            return (!self.default.is_empty()).then(|| self.default.clone());
        }
        self.suggestions
            .iter()
            .find(|s| s.starts_with(line))?
            .get(line.len()..)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }
}
impl Highlighter for Hints {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("\x1b[90m{hint}\x1b[0m"))
    }
}
impl Helper for Hints {}
impl Validator for Hints {}

struct RawMode;
impl Drop for RawMode {
    fn drop(&mut self) {
        let _ = terminal::disable_raw_mode();
    }
}

struct Menu {
    cursor: usize,
    enabled: Vec<bool>,
}
impl Menu {
    fn key(&mut self, code: KeyCode, multiple: bool) {
        match code {
            KeyCode::Up => {
                self.cursor = (self.cursor + self.enabled.len() - 1) % self.enabled.len()
            }
            KeyCode::Down => self.cursor = (self.cursor + 1) % self.enabled.len(),
            KeyCode::Char(' ') if multiple => {
                self.enabled[self.cursor] = !self.enabled[self.cursor]
            }
            _ => {}
        }
    }
}

fn menu(label: &str, choices: &[String], cursor: usize, multiple: bool) -> Result<Menu> {
    let mut state = Menu {
        cursor,
        enabled: vec![true; choices.len()],
    };
    let rows = choices
        .len()
        .min(terminal::size()?.1.saturating_sub(3).clamp(1, 10) as usize);
    println!("{label}");
    terminal::enable_raw_mode()?;
    let guard = RawMode;
    let mut output = io::stdout().lock();
    // CSI E moves the cursor without scrolling. Reserve space with real
    // line feeds so the menu can also open at the bottom of the terminal.
    for _ in 0..rows {
        output.write_all(b"\r\n")?;
    }
    loop {
        execute!(output, MoveUp(rows as u16))?;
        let first = state.cursor.saturating_sub(rows - 1);
        for (i, choice) in choices.iter().enumerate().skip(first).take(rows) {
            execute!(output, MoveToColumn(0), Clear(ClearType::CurrentLine))?;
            let marker = if i == state.cursor { ">" } else { " " };
            let checkbox = if multiple {
                if state.enabled[i] { "[x] " } else { "[ ] " }
            } else {
                ""
            };
            if choice == "Type" {
                write!(output, "{marker} {checkbox}\x1b[90mType\x1b[0m")?;
            } else {
                write!(output, "{marker} {checkbox}{choice}")?;
            }
            execute!(output, MoveToNextLine(1))?;
        }
        output.flush()?;
        if let Event::Key(key) = event::read()? {
            if key.kind == KeyEventKind::Release {
                continue;
            }
            if key.code == KeyCode::Esc
                || key.modifiers.contains(KeyModifiers::CONTROL)
                    && matches!(key.code, KeyCode::Char('c' | 'd'))
            {
                bail!("cancelled; no manifest written");
            }
            if key.code == KeyCode::Enter {
                break;
            }
            state.key(key.code, multiple);
        }
    }
    execute!(output, MoveUp(rows as u16))?;
    for _ in 0..rows {
        execute!(
            output,
            MoveToColumn(0),
            Clear(ClearType::CurrentLine),
            MoveToNextLine(1)
        )?;
    }
    execute!(output, MoveUp(rows as u16))?;
    drop(output);
    drop(guard);
    if !multiple {
        println!("{label}: {}", choices[state.cursor]);
    }
    Ok(state)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn either_source_arrow_suggests_and_wraps_without_accepting_a_blank() {
        for backwards in [true, false] {
            let cycle = SourceCycle {
                options: vec!["first".into(), "second".into()],
                backwards,
            };
            assert_eq!(cycle.next("").as_deref(), Some("first"));
            assert_eq!(cycle.next("first").as_deref(), Some("second"));
            assert_eq!(cycle.next("second").as_deref(), Some("first"));
        }
    }
    #[test]
    fn tools_start_enabled_and_arrows_and_space_select_independently() {
        let mut menu = Menu {
            cursor: 0,
            enabled: vec![true; 3],
        };
        menu.key(KeyCode::Up, true);
        assert_eq!(menu.cursor, 2);
        menu.key(KeyCode::Char(' '), true);
        menu.key(KeyCode::Down, true);
        assert_eq!(menu.cursor, 0);
        assert_eq!(menu.enabled, [true, true, false]);
    }
    #[test]
    fn redirected_input_has_no_escape_sequences_and_preserves_selected_tools() {
        let mut ui = Lines {
            input: &b"2\nType\na,b\n"[..],
            output: Vec::new(),
        };
        let choices = vec!["MIT".into(), "Type".into()];
        assert_eq!(ui.select("Licence", &choices, "MIT").unwrap(), "Type");
        assert_eq!(ui.select("Licence", &choices, "MIT").unwrap(), "Type");
        assert_eq!(
            ui.checklist(&["a".into(), "b".into(), "c".into()]).unwrap(),
            ["a", "b"]
        );
        assert!(!ui.output.contains(&27));
    }
    #[test]
    fn prompts_show_bracketed_defaults_only_when_non_empty() {
        assert_eq!(prompt("Training size", "1b"), "Training size [1b]: ");
        assert_eq!(prompt("Active size", "0"), "Active size [0]: ");
        assert_eq!(
            prompt("Base GGUF (blank for a new model)", ""),
            "Base GGUF (blank for a new model): "
        );
    }
}
