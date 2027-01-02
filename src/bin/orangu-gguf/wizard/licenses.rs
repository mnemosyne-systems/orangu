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

//! Repository suggestions and bounded, anonymous GitHub licence discovery.

use crate::manifest::{Permission, permission};
use reqwest::blocking::Client;
use serde_json::Value;
use std::{io::Read, time::Duration};

pub const PROJECTS: &[(&str, &str)] = &[
    ("https://github.com/git/git", "GPL-2.0-only"),
    ("https://github.com/python/cpython", "Python-2.0"),
    ("https://github.com/postgres/postgres", "PostgreSQL"),
    ("https://github.com/apache/spark", "Apache-2.0"),
    ("https://github.com/nginx/nginx", "BSD-2-Clause"),
    ("https://github.com/openssl/openssl", "Apache-2.0"),
    ("https://github.com/apache/httpd", "Apache-2.0"),
];

pub const COMMON: &[&str] = &[
    "MIT",
    "Apache-2.0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "GPL-2.0-only",
    "GPL-3.0-only",
    "LGPL-2.1-only",
    "MPL-2.0",
    "ISC",
    "Type",
];

/// Never sends credentials or follows a URL supplied by the source itself.
/// Unsupported hosts, unavailable metadata and ambiguous licences fall back
/// to the user's selection. A declared licence is a hint, not an audit.
pub fn detect(source: &str) -> Option<String> {
    let repo = github_repo(source)?;
    if let Some((_, license)) = PROJECTS
        .iter()
        .find(|(url, _)| github_repo(url).as_ref() == Some(&repo))
    {
        return (permission(license) == Permission::Approved).then(|| (*license).to_string());
    }
    let client = Client::builder()
        .user_agent(concat!("orangu-gguf/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(1))
        .timeout(Duration::from_secs(3))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .ok()?;
    fetch(
        &client,
        &format!("https://api.github.com/repos/{repo}/license"),
    )
}

fn github_repo(source: &str) -> Option<String> {
    let source = source
        .strip_prefix("git@github.com:")
        .map(|path| format!("https://github.com/{path}"))
        .unwrap_or_else(|| source.to_string());
    let url = reqwest::Url::parse(&source).ok()?;
    if url.host_str()? != "github.com"
        || !matches!(url.scheme(), "https" | "ssh")
        || url.password().is_some()
        || url.port().is_some()
        || !matches!(url.username(), "" | "git")
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return None;
    }
    let path = url.path().trim_matches('/').trim_end_matches(".git");
    let parts: Vec<_> = path.split('/').collect();
    if parts.len() != 2
        || parts.iter().any(|part| {
            part.is_empty()
                || *part == "."
                || *part == ".."
                || !part
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
    {
        return None;
    }
    Some(path.to_ascii_lowercase())
}

fn fetch(client: &Client, endpoint: &str) -> Option<String> {
    const LIMIT: u64 = 64 * 1024;
    let response = client
        .get(endpoint)
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .ok()?
        .error_for_status()
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let mut bytes = Vec::new();
    response.take(LIMIT + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > LIMIT {
        return None;
    }
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    let spdx = value.get("license")?.get("spdx_id")?.as_str()?;
    (permission(spdx) == Permission::Approved).then(|| spdx.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{io::Write, net::TcpListener};

    #[test]
    fn curated_projects_obey_the_same_licence_policy_as_downloaded_metadata() {
        for (url, license) in PROJECTS {
            assert_eq!(
                permission(license),
                Permission::Approved,
                "{url}: {license}"
            );
        }
    }

    #[test]
    fn only_repository_urls_on_github_are_used_for_detection() {
        for url in [
            "https://github.com/git/git.git",
            "git@github.com:git/git.git",
            "ssh://git@github.com/git/git",
        ] {
            assert_eq!(github_repo(url).as_deref(), Some("git/git"));
        }
        for url in [
            "http://github.com/git/git",
            "https://github.com.evil/git/git",
            "https://user:secret@github.com/git/git",
            "./git",
            "https://github.com/git/git/tree/main",
            "https://github.com/git/git?token=x",
        ] {
            assert!(github_repo(url).is_none(), "{url}");
        }
        assert_eq!(
            detect("git@github.com:git/git.git").as_deref(),
            Some("GPL-2.0-only")
        );
    }

    fn fixture(status: &str, body: String) -> Option<String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/license", listener.local_addr().unwrap());
        let status = status.to_string();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let mut request = [0; 4096];
            let _ = socket.read(&mut request);
            let _ = write!(
                socket,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        });
        let client = Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap();
        let result = fetch(&client, &endpoint);
        server.join().unwrap();
        result
    }

    #[test]
    fn approved_metadata_is_a_hint_and_every_other_response_falls_back() {
        assert_eq!(
            fixture("200 OK", r#"{"license":{"spdx_id":"MIT"}}"#.into()).as_deref(),
            Some("MIT")
        );
        for body in [
            r#"{"license":{"spdx_id":"NOASSERTION"}}"#,
            r#"{"license":{"spdx_id":"MIT OR Apache-2.0"}}"#,
            "not json",
        ] {
            assert!(fixture("200 OK", body.into()).is_none());
        }
        assert!(fixture("404 Not Found", "{}".into()).is_none());
    }

    #[test]
    fn approved_metadata_must_fit_within_the_response_limit() {
        let mut approved = r#"{"license":{"spdx_id":"MIT"}}"#.to_owned();
        let limit = 64 * 1024;
        approved.extend(std::iter::repeat_n(' ', limit - approved.len()));
        assert_eq!(fixture("200 OK", approved.clone()).as_deref(), Some("MIT"));
        approved.push(' ');
        assert!(fixture("200 OK", approved).is_none());
    }
}
