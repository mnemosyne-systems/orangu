// Copyright (C) 2027 The orangu community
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

//! Bringing something from the network onto the machine: a file from an
//! `http://` or `https://` URL (`download_url`), or a Git repository
//! (`git_clone`).
//!
//! Both write only inside the session's download area,
//! `orangu-<session id>` in the system's temporary directory, never in
//! the workspace, and only where nothing is yet unless asked to replace a
//! file. A download goes to a `.partial` file
//! that is renamed into place once whole, so an interrupted one is never
//! taken for the file. A clone runs `git` with the network transports
//! alone allowed — `file://` and `ext::`, which runs a command, are
//! refused — with no terminal prompt to hang on, and is shallow unless a
//! depth is given.

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;

/// The largest file `download_url` writes.
pub const MAX_DOWNLOAD_BYTES: u64 = 2 << 30;

/// How long a clone may run.
const CLONE_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadRequest {
    pub url: String,
    /// Where to write it in the download area; the URL's file name when
    /// absent.
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub overwrite: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DownloadResponse {
    pub path: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloneRequest {
    pub url: String,
    /// The directory to clone into; the repository's name when absent.
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub branch: Option<String>,
    /// Commits of history to fetch; `0` fetches all of it. `1` when absent.
    #[serde(default)]
    pub depth: Option<u32>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct CloneResponse {
    pub path: String,
    pub commit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub branch: Option<String>,
}

/// Whether `url` is one `download_url` fetches.
fn web_url(url: &str) -> Result<reqwest::Url> {
    let parsed = reqwest::Url::parse(url.trim()).map_err(|e| anyhow!("{url} is not a URL: {e}"))?;
    match parsed.scheme() {
        "http" | "https" => Ok(parsed),
        other => bail!("only http and https URLs can be downloaded, not {other}"),
    }
}

/// Whether `url` names a remote repository over a network transport:
/// `https://`, `http://`, `ssh://`, `git://`, or scp-like `user@host:path`.
pub fn is_remote_repository(url: &str) -> bool {
    let url = url.trim();
    if url.starts_with('-') {
        return false;
    }
    let lower = url.to_ascii_lowercase();
    if let Some((scheme, rest)) = lower.split_once("://") {
        return matches!(scheme, "https" | "http" | "ssh" | "git") && !rest.is_empty();
    }
    // scp-like: `user@host:path`, with no `::` (which names a transport).
    match url.split_once(':') {
        Some((host, path)) => {
            host.contains('@') && !host.contains('/') && !path.is_empty() && !path.starts_with(':')
        }
        None => false,
    }
}

/// The last non-empty segment of a URL's path, made safe as a file name.
fn last_segment(path: &str) -> Option<String> {
    let segment = path.trim_end_matches('/').rsplit(['/', ':']).next()?;
    let name: String = segment
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let name = name.trim_start_matches('.').to_string();
    (!name.is_empty()).then_some(name)
}

/// The file name a `Content-Disposition` header gives, if any.
fn disposition_name(header: &str) -> Option<String> {
    header
        .split(';')
        .map(str::trim)
        .find_map(|part| part.strip_prefix("filename="))
        .map(|name| name.trim_matches('"'))
        .and_then(last_segment)
}

/// The download area of session `id`.
pub fn area_for(id: &str) -> PathBuf {
    let id: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    std::env::temp_dir().join(format!("orangu-{id}"))
}

/// The path `raw` names inside `area`, which is made if it is not there.
fn place(area: &Path, raw: &str) -> Result<(PathBuf, String)> {
    std::fs::create_dir_all(area).with_context(|| format!("creating {}", area.display()))?;
    let path = crate::tools::resolve_workspace_path(area, raw)
        .map_err(|_| anyhow!("{raw} is outside the download area {}", area.display()))?;
    let shown = path.to_string_lossy().into_owned();
    Ok((path, shown))
}

/// `download_url`: the body of `request.url` written to a file in `area`.
pub async fn download(
    client: &reqwest::Client,
    area: &Path,
    request: DownloadRequest,
) -> Result<DownloadResponse> {
    let url = web_url(&request.url)?;
    // Checked before the request when the name is known, so a refusal
    // costs no transfer.
    if let Some(raw) = &request.path {
        let (path, _) = place(area, raw)?;
        refuse_existing(&path, request.overwrite)?;
    }
    let mut response = client
        .get(url.clone())
        .send()
        .await
        .and_then(|r| r.error_for_status())
        .with_context(|| format!("fetching {url}"))?;
    let raw = match &request.path {
        Some(raw) => raw.clone(),
        None => response
            .headers()
            .get(reqwest::header::CONTENT_DISPOSITION)
            .and_then(|v| v.to_str().ok())
            .and_then(disposition_name)
            .or_else(|| last_segment(response.url().path()))
            .unwrap_or_else(|| "index.html".to_string()),
    };
    let (path, shown) = place(area, &raw)?;
    refuse_existing(&path, request.overwrite)?;
    if response
        .content_length()
        .is_some_and(|n| n > MAX_DOWNLOAD_BYTES)
    {
        bail!("{url} is larger than {} GiB", MAX_DOWNLOAD_BYTES >> 30);
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);

    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let mut partial_name = path.file_name().unwrap_or_default().to_os_string();
    partial_name.push(".partial");
    let partial = path.with_file_name(partial_name);
    let written = async {
        let mut out = tokio::fs::File::create(&partial)
            .await
            .with_context(|| format!("creating {}", partial.display()))?;
        let mut bytes = 0u64;
        while let Some(chunk) = response
            .chunk()
            .await
            .with_context(|| format!("reading {url}"))?
        {
            bytes += chunk.len() as u64;
            if bytes > MAX_DOWNLOAD_BYTES {
                bail!("{url} is larger than {} GiB", MAX_DOWNLOAD_BYTES >> 30);
            }
            out.write_all(&chunk).await?;
        }
        out.flush().await?;
        Ok(bytes)
    }
    .await;
    let bytes = match written {
        Ok(bytes) => bytes,
        Err(err) => {
            let _ = tokio::fs::remove_file(&partial).await;
            return Err(err);
        }
    };
    tokio::fs::rename(&partial, &path)
        .await
        .with_context(|| format!("moving {} into place", partial.display()))?;
    Ok(DownloadResponse {
        path: shown,
        bytes,
        content_type,
    })
}

fn refuse_existing(path: &Path, overwrite: bool) -> Result<()> {
    if path.is_dir() {
        bail!("{} is a directory", path.display());
    }
    if path.exists() && !overwrite {
        bail!(
            "{} already exists; set overwrite to replace it",
            path.display()
        );
    }
    Ok(())
}

/// `git_clone`: `request.url` cloned into a new directory of `area`.
pub async fn clone(area: &Path, request: CloneRequest) -> Result<CloneResponse> {
    let url = request.url.trim().to_string();
    if !is_remote_repository(&url) {
        bail!(
            "{url} is not a remote repository: give an https://, http://, ssh://, git:// \
             or user@host:path URL"
        );
    }
    if let Some(branch) = &request.branch
        && (branch.is_empty() || branch.starts_with('-'))
    {
        bail!("{branch:?} is not a branch or tag name");
    }
    let raw = match &request.path {
        Some(raw) => raw.clone(),
        None => last_segment(url.trim_end_matches('/').trim_end_matches(".git"))
            .ok_or_else(|| anyhow!("{url} names no repository; give a path"))?,
    };
    let (path, shown) = place(area, &raw)?;
    if path.exists() {
        bail!("{} already exists", path.display());
    }
    if let Some(parent) = path.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .with_context(|| format!("creating {}", parent.display()))?;
    }

    let mut cmd = tokio::process::Command::new("git");
    // Network transports only: `file` would copy any repository on the
    // machine into the download area, and `ext` runs a command.
    cmd.args(["-c", "protocol.allow=never"]);
    for transport in ["https", "http", "ssh", "git"] {
        cmd.args(["-c", &format!("protocol.{transport}.allow=always")]);
    }
    cmd.args(["clone", "--quiet"]);
    match request.depth {
        Some(0) => {}
        Some(depth) => {
            cmd.args(["--depth", &depth.to_string()]);
        }
        None => {
            cmd.args(["--depth", "1"]);
        }
    }
    if let Some(branch) = &request.branch {
        cmd.args(["--branch", branch]);
    }
    cmd.arg("--").arg(&url).arg(&path);
    cmd.env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_ASKPASS", "")
        .env("SSH_ASKPASS", "")
        // An ssh remote that would ask for a password or a host key fails
        // instead of waiting for an answer nobody can give.
        .env("GIT_SSH_COMMAND", "ssh -o BatchMode=yes")
        .stdin(std::process::Stdio::null())
        .kill_on_drop(true);
    let output = tokio::time::timeout(CLONE_TIMEOUT, cmd.output())
        .await
        .map_err(|_| {
            anyhow!(
                "git clone {url} did not finish in {} s",
                CLONE_TIMEOUT.as_secs()
            )
        })?
        .context("running git")?;
    if !output.status.success() {
        let _ = tokio::fs::remove_dir_all(&path).await;
        bail!(
            "git clone {url} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let git = |args: &'static [&'static str]| {
        let path = path.clone();
        async move {
            tokio::process::Command::new("git")
                .arg("-C")
                .arg(&path)
                .args(args)
                .output()
                .await
                .ok()
                .filter(|o| o.status.success())
                .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        }
    };
    let commit = git(&["rev-parse", "HEAD"]).await.unwrap_or_default();
    let branch = git(&["rev-parse", "--abbrev-ref", "HEAD"])
        .await
        .filter(|b| b != "HEAD");
    Ok(CloneResponse {
        path: shown,
        commit,
        branch,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_network_transports_are_remote_repositories() {
        for url in [
            "https://github.com/a/b",
            "http://example.com/a.git",
            "ssh://git@example.com/a/b.git",
            "git://example.com/a",
            "git@github.com:a/b.git",
        ] {
            assert!(is_remote_repository(url), "{url}");
        }
        for url in [
            "file:///etc",
            "ext::sh -c touch% /tmp/pwned",
            "/home/me/repo",
            "../repo",
            "-uhelp",
            "C:\\repo",
            "https://",
        ] {
            assert!(!is_remote_repository(url), "{url}");
        }
    }

    #[test]
    fn a_session_area_is_in_the_temporary_directory() {
        assert_eq!(
            area_for("abc-123"),
            std::env::temp_dir().join("orangu-abc-123")
        );
        assert_eq!(area_for("../x"), std::env::temp_dir().join("orangu-___x"));
    }

    #[test]
    fn only_http_and_https_are_downloaded() {
        assert!(web_url("https://example.com/a.txt").is_ok());
        assert!(web_url("http://example.com/").is_ok());
        assert!(web_url("file:///etc/passwd").is_err());
        assert!(web_url("ftp://example.com/a").is_err());
        assert!(web_url("not a url").is_err());
    }

    #[test]
    fn names_come_from_the_url_or_the_header() {
        assert_eq!(
            last_segment("/a/b/report.pdf").as_deref(),
            Some("report.pdf")
        );
        assert_eq!(last_segment("/a/b/").as_deref(), Some("b"));
        assert_eq!(last_segment("/"), None);
        assert_eq!(last_segment("/..").as_deref(), None);
        assert_eq!(last_segment("/a b?.txt").as_deref(), Some("a_b_.txt"));
        assert_eq!(
            disposition_name("attachment; filename=\"repo-main.tar.gz\"").as_deref(),
            Some("repo-main.tar.gz")
        );
        assert_eq!(
            disposition_name("attachment; filename=\"../../.bashrc\"").as_deref(),
            Some("bashrc")
        );
    }

    /// One canned HTTP reply on a local port.
    fn serve_once(body: &'static [u8], headers: &'static str) -> String {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        std::thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut buf = [0u8; 4096];
                let _ = stream.read(&mut buf);
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n{headers}Connection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(body);
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_download_lands_in_the_area_under_its_name() {
        let dir = tempfile::tempdir().unwrap();
        let base = serve_once(b"hello", "Content-Type: text/plain\r\n");
        let reply = download(
            &reqwest::Client::new(),
            dir.path(),
            DownloadRequest {
                url: format!("{base}/docs/notes.txt"),
                path: None,
                overwrite: false,
            },
        )
        .await
        .unwrap();
        assert_eq!(reply.path, dir.path().join("notes.txt").to_string_lossy());
        assert_eq!(reply.bytes, 5);
        assert_eq!(reply.content_type.as_deref(), Some("text/plain"));
        assert_eq!(
            std::fs::read(dir.path().join("notes.txt")).unwrap(),
            b"hello"
        );
        assert!(!dir.path().join("notes.txt.partial").exists());
    }

    #[tokio::test]
    async fn a_download_names_itself_from_the_disposition() {
        let dir = tempfile::tempdir().unwrap();
        let base = serve_once(
            b"PK",
            "Content-Disposition: attachment; filename=\"repo-main.zip\"\r\n",
        );
        let reply = download(
            &reqwest::Client::new(),
            dir.path(),
            DownloadRequest {
                url: format!("{base}/zip/refs/heads/main"),
                path: None,
                overwrite: false,
            },
        )
        .await
        .unwrap();
        assert!(reply.path.ends_with("repo-main.zip"));
    }

    #[tokio::test]
    async fn a_download_keeps_inside_the_area_and_off_existing_files() {
        let dir = tempfile::tempdir().unwrap();
        let client = reqwest::Client::new();
        let outside = download(
            &client,
            dir.path(),
            DownloadRequest {
                url: "http://127.0.0.1:9/x".into(),
                path: Some("../x".into()),
                overwrite: false,
            },
        )
        .await;
        assert!(
            outside
                .unwrap_err()
                .to_string()
                .contains("outside the download area")
        );

        std::fs::write(dir.path().join("kept.txt"), "mine").unwrap();
        let existing = download(
            &client,
            dir.path(),
            DownloadRequest {
                url: "http://127.0.0.1:9/x".into(),
                path: Some("kept.txt".into()),
                overwrite: false,
            },
        )
        .await;
        assert!(existing.unwrap_err().to_string().contains("already exists"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("kept.txt")).unwrap(),
            "mine"
        );
    }

    #[tokio::test]
    async fn a_clone_refuses_local_and_command_transports() {
        let dir = tempfile::tempdir().unwrap();
        for url in ["file:///etc", "ext::sh -c id", "/tmp"] {
            let err = clone(
                dir.path(),
                CloneRequest {
                    url: url.into(),
                    path: Some("x".into()),
                    branch: None,
                    depth: None,
                },
            )
            .await
            .unwrap_err();
            assert!(err.to_string().contains("not a remote repository"), "{url}");
        }
        assert!(!dir.path().join("x").exists());
    }
}
