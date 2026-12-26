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

use crate::*;

mod auto;
mod interactive;
mod publish;
mod report;
mod sanitize;
pub(crate) mod secrets;
mod security;

pub(crate) use auto::*;
pub(crate) use interactive::*;
pub(crate) use publish::*;
pub(crate) use report::*;
pub(crate) use security::*;

use std::cell::RefCell;

thread_local! {
    static CLIPBOARD: RefCell<Option<arboard::Clipboard>> = const { RefCell::new(None) };
}

/// Copy `text` to the system clipboard.
///
/// The display server's clipboard is used when one is reachable. Without one
/// (a headless machine, or a session over SSH), the text is handed to the
/// terminal emulator as an OSC 52 sequence, which puts it on the clipboard of
/// the machine the terminal runs on.
pub(crate) fn copy_to_clipboard(text: &str) -> Result<()> {
    if has_display() && copy_to_native_clipboard(text).is_ok() {
        return Ok(());
    }
    copy_via_osc52(text)
}

/// Whether a display server clipboard can be expected.
fn has_display() -> bool {
    if cfg!(any(target_os = "macos", target_os = "windows")) {
        return true;
    }
    ["DISPLAY", "WAYLAND_DISPLAY"]
        .iter()
        .any(|var| std::env::var_os(var).is_some_and(|value| !value.is_empty()))
}

fn copy_to_native_clipboard(text: &str) -> Result<()> {
    CLIPBOARD.with(|cb| {
        let mut cb_guard = cb.borrow_mut();
        if cb_guard.is_none() {
            match arboard::Clipboard::new() {
                Ok(c) => *cb_guard = Some(c),
                Err(e) => return Err(anyhow::anyhow!("failed to access the clipboard: {}", e)),
            }
        }
        if let Some(clipboard) = cb_guard.as_mut() {
            clipboard
                .set_text(text.to_string())
                .context("failed to write to the clipboard")?;
        }
        Ok(())
    })
}

/// Write `text` to the terminal's clipboard with an OSC 52 sequence.
fn copy_via_osc52(text: &str) -> Result<()> {
    use std::io::Write as _;
    let sequence = osc52_sequence(text, std::env::var_os("TMUX").is_some());
    let mut stdout = std::io::stdout().lock();
    stdout
        .write_all(sequence.as_bytes())
        .and_then(|()| stdout.flush())
        .context("failed to write to the terminal")
}

/// The OSC 52 "set clipboard" sequence for `text`. Inside tmux it is wrapped
/// in a passthrough so it reaches the outer terminal.
fn osc52_sequence(text: &str, tmux: bool) -> String {
    use base64::Engine as _;
    let encoded = base64::engine::general_purpose::STANDARD.encode(text);
    let osc = format!("\x1b]52;c;{encoded}\x07");
    if tmux {
        format!("\x1bPtmux;{}\x1b\\", osc.replace('\x1b', "\x1b\x1b"))
    } else {
        osc
    }
}

/// The human-readable status label for a file in the exit summary.
pub(crate) fn review_status_label(status: ReviewStatus) -> &'static str {
    match status {
        ReviewStatus::Approved => "Approved",
        ReviewStatus::Rejected => "Rejected",
        ReviewStatus::Unreviewed => "No review",
    }
}

#[cfg(test)]
mod clipboard_tests {
    use super::osc52_sequence;

    #[test]
    fn osc52_encodes_the_text_as_base64() {
        assert_eq!(osc52_sequence("hi", false), "\x1b]52;c;aGk=\x07");
    }

    #[test]
    fn osc52_inside_tmux_is_wrapped_in_a_passthrough() {
        assert_eq!(
            osc52_sequence("hi", true),
            "\x1bPtmux;\x1b\x1b]52;c;aGk=\x07\x1b\\"
        );
    }
}
