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

use rustyline::{
    CompletionType, Config, Context, EditMode, Helper,
    completion::{Completer, FilenameCompleter, Pair},
    highlight::Highlighter,
    hint::Hinter,
    validate::{ValidationContext, ValidationResult, Validator},
};

pub fn editor_config() -> Config {
    Config::builder()
        .history_ignore_space(true)
        .completion_type(CompletionType::Circular)
        .edit_mode(EditMode::Emacs)
        .build()
}

pub struct OranguHelper {
    file_completer: FilenameCompleter,
    commands: Vec<String>,
    models: Vec<String>,
}

impl OranguHelper {
    pub fn new(models: Vec<String>) -> Self {
        Self {
            file_completer: FilenameCompleter::new(),
            commands: vec![
                "/help".to_string(),
                "/manual".to_string(),
                "/disconnect".to_string(),
                "/reload".to_string(),
                "/restart".to_string(),
                "/list_files".to_string(),
                "/show_file".to_string(),
                "/tools".to_string(),
                "/model".to_string(),
                "/diff".to_string(),
                "/status".to_string(),
                "/log".to_string(),
                "/fetch".to_string(),
                "/add_repository".to_string(),
                "/pull".to_string(),
                "/rebase".to_string(),
                "/merge".to_string(),
                "/branch".to_string(),
                "/restore".to_string(),
                "/add_file".to_string(),
                "/delete_file".to_string(),
                "/move_file".to_string(),
                "/convert".to_string(),
                "/agents".to_string(),
                "/tasks".to_string(),
                "/fork".to_string(),
                "/plan".to_string(),
                "/cherry_pick".to_string(),
                "/revert".to_string(),
                "/commit".to_string(),
                "/amend".to_string(),
                "/push".to_string(),
                "/init_repo".to_string(),
                "/squash".to_string(),
                "/clear".to_string(),
                "/compact".to_string(),
                "/permissions".to_string(),
                "/undo".to_string(),
                "/rewind".to_string(),
                "/quit".to_string(),
            ],
            models,
        }
    }
}

impl Helper for OranguHelper {}

impl Validator for OranguHelper {
    fn validate(&self, _: &mut ValidationContext<'_>) -> rustyline::Result<ValidationResult> {
        Ok(ValidationResult::Valid(None))
    }
}

impl Highlighter for OranguHelper {}

impl Hinter for OranguHelper {
    type Hint = String;
}

impl Completer for OranguHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        ctx: &Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let mut pos = pos.min(line.len());
        while !line.is_char_boundary(pos) {
            pos -= 1;
        }

        if let Some(remainder) = line.strip_prefix("/model ")
            && pos >= 7
        {
            let prefix = &remainder[..pos - 7];
            let matches = self
                .models
                .iter()
                .filter(|model| model.starts_with(prefix))
                .map(|model| Pair {
                    display: model.clone(),
                    replacement: model.clone(),
                })
                .collect();
            return Ok((7, matches));
        }

        if line.starts_with('/') {
            let prefix = &line[..pos];
            let matches = self
                .commands
                .iter()
                .filter(|command| command.starts_with(prefix))
                .map(|command| Pair {
                    display: command.clone(),
                    replacement: command.clone(),
                })
                .collect();
            return Ok((0, matches));
        }

        self.file_completer.complete(line, pos, ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustyline::history::DefaultHistory;

    #[test]
    fn complete_clamps_out_of_bounds_and_mid_char_pos() {
        let helper = OranguHelper::new(vec!["gpt-4".to_string(), "café".to_string()]);
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        // Out-of-bounds pos on slash command
        let (start, matches) = helper.complete("/mo", 99, &ctx).unwrap();
        assert_eq!(start, 0);
        assert!(matches.iter().any(|m| m.display == "/model"));

        // Mid-UTF-8-character pos on /model argument ("/model café", 'é' is 2 bytes at 10..12)
        let (start, matches) = helper.complete("/model café", 11, &ctx).unwrap();
        assert_eq!(start, 7);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].display, "café");
    }

    #[test]
    fn complete_before_model_space_completes_command() {
        let helper = OranguHelper::new(vec!["gpt-4".to_string()]);
        let history = DefaultHistory::new();
        let ctx = Context::new(&history);

        let (start, matches) = helper.complete("/model gpt-4", 3, &ctx).unwrap();
        assert_eq!(start, 0);
        assert!(matches.iter().any(|m| m.display == "/model"));
    }
}
