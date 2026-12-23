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

//! The bearer tokens the configuration holds for a source's server: each
//! encrypted, for one server alone.

use std::path::Path;

use anyhow::{Context, Result, bail};
use reqwest::{Url, header::HeaderValue};

use crate::secrets;

/// Whether `url` is of a server a token can be encrypted for.
pub fn is_url(url: &str) -> bool {
    purpose(url).is_ok()
}

/// `token` as the configuration holds it, for the server of `url`.
pub fn encrypt(url: &str, token: &str, key: &secrets::Key) -> Result<String> {
    if token.contains(char::is_whitespace) || HeaderValue::from_str(token).is_err() {
        bail!("a token has no spaces and no control characters");
    }
    secrets::encrypt(key, &purpose(url)?, token)
}

/// Refuses a `token` of the configuration that is in plain text. `setting` is
/// what it is called there.
pub(super) fn check(setting: &str, token: &str) -> Result<()> {
    if !token.starts_with(secrets::PREFIX) {
        bail!(
            "{setting}: is in plain text: run `orangu-server encrypt` with the server's address, \
             and use what it prints"
        );
    }
    Ok(())
}

/// The token to send to the server of `url`, encrypted with the key at `key`.
pub(super) fn open(
    setting: &str,
    url: &str,
    token: Option<&str>,
    key: &Path,
) -> Result<Option<String>> {
    let Some(token) = token else {
        return Ok(None);
    };
    check(setting, token)?;
    let key = secrets::load_key(key).with_context(|| setting.to_string())?;
    let token = secrets::decrypt(&key, &purpose(url)?, token).with_context(|| {
        format!(
            "{setting}: was not encrypted for this server, or with another key: run \
             `orangu-server encrypt` again"
        )
    })?;
    Ok(Some(token))
}

/// The server a token is for. It is encrypted for this alone, so with a
/// changed address it is of no use, and is not sent to another server.
fn purpose(url: &str) -> Result<String> {
    Url::parse(url.trim())
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
        .and_then(|url| {
            let (host, port) = (url.host_str()?, url.port_or_known_default()?);
            Some(format!("token {} {host} {port}", url.scheme()))
        })
        // The address is not quoted: it may hold a secret.
        .context("not an address that starts with http:// or https://")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_token_is_for_its_server() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.key");
        let key = secrets::load_or_create_key(&path).unwrap();
        let text = encrypt("https://docs.example.com/mcp", "t0ken", &key).unwrap();
        assert!(!text.contains("t0ken"));
        let open = |url: &str| open("token", url, Some(&text), &path);
        for same in [
            "https://docs.example.com/mcp",
            "HTTPS://Docs.Example.com:443/other?x=1",
        ] {
            assert_eq!(open(same).unwrap().as_deref(), Some("t0ken"), "{same}");
        }
        for other in [
            "http://docs.example.com/mcp",
            "https://evil.example.com/mcp",
            "https://docs.example.com:8443/mcp",
        ] {
            let error = format!("{:#}", open(other).unwrap_err());
            assert!(error.contains("token: was not encrypted for"), "{error}");
        }
        // One made for a database is none for a server.
        let password = secrets::encrypt(&key, "postgresql", "pw").unwrap();
        let url = "https://docs.example.com/mcp";
        assert!(super::open("token", url, Some(&password), &path).is_err());
        assert_eq!(super::open("token", url, None, &path).unwrap(), None);
        let gone = super::open("token", url, Some(&text), &dir.path().join("no.key"));
        assert!(format!("{:#}", gone.unwrap_err()).contains("token: the key"));
    }

    #[test]
    fn what_is_no_token_or_no_server_is_refused_without_quoting_it() {
        let plain = check("embeddings_key", "sk-secret")
            .unwrap_err()
            .to_string();
        assert!(plain.starts_with("embeddings_key: is in plain text"));
        assert!(!plain.contains("sk-secret"));
        for token in ["", "two words", "line\nbreak", "tab\t"] {
            assert!(encrypt("http://a", token, &[1; 32]).is_err(), "{token:?}");
        }
        assert!(is_url("http://localhost:8101") && is_url("https://a/mcp"));
        for url in ["postgresql://a@b/c", "localhost:8101", "docs", ""] {
            assert!(!is_url(url), "{url}");
        }
    }
}
