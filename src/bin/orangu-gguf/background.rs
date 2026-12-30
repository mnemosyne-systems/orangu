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
//! `--background`: the run detached from the terminal, with everything it
//! prints appended to a log file.
//!
//! The process's own stdout and stderr become the file, rather than each
//! line going through a logger, so what a child process or a panic prints
//! is in it too. What stops a run from starting is still reported on the
//! terminal; from there on nothing is.

use std::fmt::Arguments;
use std::io::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::Result;
#[cfg(unix)]
use {anyhow::Context, orangu::logging::LogTarget, std::path::PathBuf};

/// Whether this run is in the background.
static DETACHED: AtomicBool = AtomicBool::new(false);

/// The least time between two progress lines in the log.
const PROGRESS_EVERY: Duration = Duration::from_secs(10);

/// The log file: `[orangu-gguf].log_path` in this run's `orangu-gguf.conf`,
/// else `orangu-gguf.log` in the current directory.
#[cfg(unix)]
fn log_path() -> Result<PathBuf> {
    let configured = match crate::node::config_path() {
        Some(path) => {
            let text = std::fs::read_to_string(&path)
                .with_context(|| format!("reading {}", path.display()))?;
            crate::node::own_key(&text, "log_path")
        }
        None => None,
    };
    let target = LogTarget::from_keys("orangu-gguf", Some("file"), configured.as_deref())?;
    Ok(target
        .path()
        .context("the log is not a file")?
        .to_path_buf())
}

/// Detaches, and returns in the background process only: the one that was
/// started exits. Call it before any thread exists, as it forks.
#[cfg(unix)]
pub fn start() -> Result<()> {
    let path = log_path()?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating the log directory {}", parent.display()))?;
    }
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("opening the log file {}", path.display()))?;
    // Paths on the command line and in a manifest are relative to where the
    // run was started, and its files get the permissions they always do.
    let directory = std::env::current_dir().context("reading the current directory")?;
    // SAFETY: `umask` only swaps the process's mask, which is put back.
    let umask = unsafe {
        let mask = libc::umask(0);
        libc::umask(mask);
        mask
    };
    // Sixteen bits wide on macOS, thirty-two on Linux.
    #[allow(clippy::useless_conversion)]
    let umask = u32::from(umask);
    daemonize::Daemonize::new()
        .working_directory(directory)
        .umask(umask)
        .stdout(log.try_clone().context("sharing the log file")?)
        .stderr(log)
        .start()
        .context("starting in the background")?;
    DETACHED.store(true, Ordering::Relaxed);
    let command: Vec<String> = std::env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    println!(
        "{} orangu-gguf {} started, process {}: {}",
        chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
        orangu::build_info::id(),
        std::process::id(),
        command.join(" ")
    );
    Ok(())
}

#[cfg(not(unix))]
pub fn start() -> Result<()> {
    anyhow::bail!("--background is only supported on Unix-like platforms")
}

/// Shows how far something is: over the last such line on a terminal, and
/// as a line of its own now and then in the log.
pub fn progress(line: Arguments<'_>) {
    if !logged(line) {
        print!("\r{line}");
        let _ = std::io::stdout().flush();
    }
}

/// [`progress`] on stderr, for a run whose stdout is its result.
pub fn progress_stderr(line: Arguments<'_>) {
    if !logged(line) {
        eprint!("\r{line}");
    }
}

/// Whether this run has a log, where `line` is written when one is due.
fn logged(line: Arguments<'_>) -> bool {
    static LAST: Mutex<Option<Instant>> = Mutex::new(None);
    if !DETACHED.load(Ordering::Relaxed) {
        return false;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if due(*last, Instant::now()) {
        *last = Some(Instant::now());
        println!("{}", line.to_string().trim_end());
    }
    true
}

fn due(last: Option<Instant>, now: Instant) -> bool {
    last.is_none_or(|last| now.duration_since(last) >= PROGRESS_EVERY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_progress_line_is_due_first_and_then_now_and_then() {
        let now = Instant::now();
        assert!(due(None, now));
        assert!(!due(Some(now), now + PROGRESS_EVERY / 2));
        assert!(due(Some(now), now + PROGRESS_EVERY));
    }

    #[test]
    fn the_log_path_is_a_key_of_the_tools_own_section() {
        let key = |text: &str| crate::node::own_key(text, "log_path");
        assert_eq!(
            key("[orangu-gguf]\nlog_path = /var/log/gguf.log\n").as_deref(),
            Some("/var/log/gguf.log")
        );
        assert_eq!(key("[orangu-gguf]\nlog_path =\n"), None);
        assert_eq!(key("[workers]\nlog_path = /var/log/w.log\n"), None);
    }
}
