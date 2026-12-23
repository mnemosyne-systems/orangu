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

//! `orangu-server encrypt`: a credential encrypted, as the
//! `[virtual:<kind>:<name>]` sections take it. A PostgreSQL URL gets its
//! password, and the address of any other server gives its token.

use std::io::{BufRead as _, IsTerminal as _, Write as _};

use anyhow::{Context, Result, bail};
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use orangu::{
    datasource::{postgresql, token},
    secrets,
};

/// Asks for the password or token of `url` and prints the setting. All else goes to
/// stderr, so the output can be put into a file.
pub fn run(url: &str) -> Result<()> {
    // A mistake in the URL is told before the credential is asked for.
    let for_token = token::is_url(url);
    let what = if for_token { "token" } else { "password" };
    if !for_token {
        postgresql::check_for_password(url)
            .context("give the URL of a PostgreSQL database, or an http:// or https:// address")?;
    }
    let secret = if std::io::stdin().is_terminal() {
        let secret = ask(if for_token { "Token: " } else { "Password: " })?;
        if ask("Again: ")? != secret {
            bail!("the two {what}s differ");
        }
        secret
    } else {
        let mut line = String::new();
        std::io::stdin()
            .lock()
            .read_line(&mut line)
            .with_context(|| format!("reading the {what}"))?;
        line.trim_end_matches(['\n', '\r']).to_string()
    };
    if secret.is_empty() {
        bail!("no {what} was given");
    }
    let path = secrets::key_path()?;
    secrets::load_or_create_key(&path)?;
    let key = secrets::load_key(&path)?;
    if for_token {
        println!("token = {}", token::encrypt(url, &secret, &key)?);
        eprintln!("For the server of `embeddings`, write embeddings_key in place of token.");
    } else {
        println!("url = {}", postgresql::with_password(url, &secret, &key)?);
    }
    eprintln!(
        "Encrypted with {}. The server needs this file; keep it out of what the \
         configuration is shared with.",
        path.display()
    );
    Ok(())
}

/// Leaves the terminal as it was, however the reading ends.
struct Raw;

impl Drop for Raw {
    fn drop(&mut self) {
        let _ = crossterm::terminal::disable_raw_mode();
        eprintln!();
    }
}

/// One line from the terminal, which does not show it.
fn ask(prompt: &str) -> Result<String> {
    eprint!("{prompt}");
    std::io::stderr().flush()?;
    crossterm::terminal::enable_raw_mode().context("hiding what is typed")?;
    let _raw = Raw;
    let mut line = String::new();
    loop {
        let Event::Key(key) = event::read()? else {
            continue;
        };
        if key.kind == KeyEventKind::Release {
            continue;
        }
        match key.code {
            KeyCode::Enter => return Ok(line),
            KeyCode::Char('c' | 'd') if key.modifiers == KeyModifiers::CONTROL => {
                bail!("cancelled")
            }
            KeyCode::Char('u') if key.modifiers == KeyModifiers::CONTROL => line.clear(),
            KeyCode::Backspace => {
                line.pop();
            }
            KeyCode::Char(c) => line.push(c),
            _ => {}
        }
    }
}
