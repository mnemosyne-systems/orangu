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

use super::{Diagnostic, MAX_SHOWN, truncate};
use process_wrap::tokio::CommandWrap;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    path::Path,
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    time::{Instant, timeout, timeout_at},
};

const MAX_FILE: usize = 512 * 1024;
const MAX_FRAME: usize = 2 * 1024 * 1024;
const MAX_HEADER: usize = 4096;

fn server(extension: &str) -> Option<(&'static str, &'static str, &'static [&'static str])> {
    Some(match extension {
        "rs" => ("rust", "rust-analyzer", &[]),
        "py" | "pyi" => ("python", "pyright-langserver", &["--stdio"]),
        "go" => ("go", "gopls", &[]),
        "ts" | "mts" | "cts" => ("typescript", "typescript-language-server", &["--stdio"]),
        "tsx" => (
            "typescriptreact",
            "typescript-language-server",
            &["--stdio"],
        ),
        "js" | "mjs" | "cjs" => ("javascript", "typescript-language-server", &["--stdio"]),
        "jsx" => (
            "javascriptreact",
            "typescript-language-server",
            &["--stdio"],
        ),
        "c" => ("c", "clangd", &[]),
        "cc" | "cpp" | "cxx" | "hpp" => ("cpp", "clangd", &[]),
        _ => return None,
    })
}

pub(super) async fn check(
    workspace: &Path,
    edited: &BTreeSet<String>,
    overrides: &BTreeMap<String, String>,
) -> Vec<Diagnostic> {
    let Ok(root) = tokio::fs::canonicalize(workspace).await else {
        return Vec::new();
    };
    let Ok(root_uri) = reqwest::Url::from_directory_path(&root) else {
        return Vec::new();
    };
    let deadline = Instant::now() + Duration::from_secs(6);
    let mut found = Vec::new();
    for file in edited {
        if Instant::now() >= deadline || found.len() >= MAX_SHOWN {
            break;
        }
        let path = Path::new(file);
        let Some(extension) = path.extension().and_then(|ext| ext.to_str()) else {
            continue;
        };
        let Some((language, default, default_args)) = server(extension) else {
            continue;
        };
        let override_program = overrides.get(extension).map(String::as_str);
        if override_program == Some("off") {
            continue;
        }
        // Resolve before setting the workspace cwd. Overrides are program names,
        // with the same stdio arguments as the built-in server for this type.
        let program = override_program.unwrap_or(default);
        let Ok(mut command) = rmcp::transport::which_command(program) else {
            continue;
        };
        let per_file = deadline.min(Instant::now() + Duration::from_secs(3));
        let Ok(Ok(items)) = timeout_at(per_file, async {
            let canonical = tokio::fs::canonicalize(root.join(path)).await?;
            if !canonical.starts_with(&root) || !tokio::fs::metadata(&canonical).await?.is_file() {
                return Ok::<_, io::Error>(None);
            }
            let mut content = Vec::new();
            tokio::fs::File::open(&canonical)
                .await?
                .take(MAX_FILE as u64 + 1)
                .read_to_end(&mut content)
                .await?;
            if content.len() > MAX_FILE {
                return Ok(None);
            }
            let (Ok(content), Ok(uri)) = (
                String::from_utf8(content),
                reqwest::Url::from_file_path(canonical),
            ) else {
                return Ok(None);
            };
            command.args(default_args).current_dir(&root);
            probe(command, root_uri.as_str(), uri.as_str(), language, &content).await
        })
        .await
        else {
            continue;
        };
        if let Some(items) = items {
            found.extend(parse_errors(file, &items).take(MAX_SHOWN - found.len()));
        }
    }
    found
}

async fn probe(
    mut command: tokio::process::Command,
    root: &str,
    uri: &str,
    language: &str,
    text: &str,
) -> io::Result<Option<Value>> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    let mut wrapped = CommandWrap::from(command);
    #[cfg(unix)]
    wrapped.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    wrapped.wrap(process_wrap::tokio::JobObject);
    wrapped.wrap(process_wrap::tokio::KillOnDrop);
    let mut child = wrapped.spawn()?;
    let mut output = child.stdin().take().ok_or_else(protocol_error)?;
    let mut input = BufReader::new(child.stdout().take().ok_or_else(protocol_error)?);
    send(&mut output, json!({"id": 1, "method": "initialize", "params": {
        "processId": std::process::id(), "rootUri": root,
        "workspaceFolders": [{"uri": root, "name": "workspace"}],
        "capabilities": {"textDocument": {"publishDiagnostics": {"versionSupport": true}, "diagnostic": {}}}
    }})).await?;
    let capabilities = response(&mut input, &mut output, 1).await?;
    send(&mut output, json!({"method": "initialized", "params": {}})).await?;
    send(
        &mut output,
        json!({"method": "textDocument/didOpen", "params": {"textDocument": {
            "uri": uri, "languageId": language, "version": 1, "text": text
        }}}),
    )
    .await?;

    let items = if capabilities
        .pointer("/capabilities/diagnosticProvider")
        .is_some_and(Value::is_object)
    {
        let identifier = &capabilities["capabilities"]["diagnosticProvider"]["identifier"];
        let mut params = json!({"textDocument": {"uri": uri}});
        if identifier.is_string() {
            params["identifier"] = identifier.clone();
        }
        send(
            &mut output,
            json!({"id": 2, "method": "textDocument/diagnostic", "params": params}),
        )
        .await?;
        response(&mut input, &mut output, 2)
            .await?
            .get("items")
            .cloned()
    } else {
        let mut items = published(&mut input, &mut output, uri).await?;
        // Some servers publish provisional diagnostics while indexing.
        let settle = Instant::now() + Duration::from_millis(250);
        while let Ok(Ok(next)) = timeout_at(settle, published(&mut input, &mut output, uri)).await {
            items = next;
        }
        // A timed-out read may have consumed a partial frame. Do not read
        // another response on this stream.
        return Ok(Some(items));
    };

    let _ = timeout(Duration::from_millis(150), async {
        send(&mut output, json!({"id": 3, "method": "shutdown"})).await?;
        response(&mut input, &mut output, 3).await?;
        send(&mut output, json!({"method": "exit"})).await?;
        child.wait().await
    })
    .await;
    Ok(items)
}

async fn published(
    input: &mut (impl AsyncBufReadExt + Unpin),
    output: &mut (impl AsyncWriteExt + Unpin),
    uri: &str,
) -> io::Result<Value> {
    loop {
        let message = receive(input).await?;
        let params = &message["params"];
        if message["method"] == "textDocument/publishDiagnostics"
            && params["uri"].as_str() == Some(uri)
            && (params["version"].is_null() || params["version"] == 1)
            && params["diagnostics"].is_array()
        {
            return Ok(params["diagnostics"].clone());
        }
        reject_request(output, &message).await?;
    }
}

async fn response(
    input: &mut (impl AsyncBufReadExt + Unpin),
    output: &mut (impl AsyncWriteExt + Unpin),
    id: u32,
) -> io::Result<Value> {
    loop {
        let message = receive(input).await?;
        if message["id"] == id && message.get("method").is_none() {
            return message.get("result").cloned().ok_or_else(protocol_error);
        }
        reject_request(output, &message).await?;
    }
}

async fn reject_request(
    output: &mut (impl AsyncWriteExt + Unpin),
    message: &Value,
) -> io::Result<()> {
    if let Some(id) = message.get("id").filter(|_| message["method"].is_string()) {
        send(
            output,
            json!({"id": id, "error": {"code": -32601, "message": "Method not supported"}}),
        )
        .await?;
    }
    Ok(())
}

async fn send(output: &mut (impl AsyncWriteExt + Unpin), mut message: Value) -> io::Result<()> {
    message["jsonrpc"] = json!("2.0");
    let body = serde_json::to_vec(&message)?;
    output
        .write_all(format!("Content-Length: {}\r\n\r\n", body.len()).as_bytes())
        .await?;
    output.write_all(&body).await?;
    output.flush().await
}

async fn receive(input: &mut (impl AsyncBufReadExt + Unpin)) -> io::Result<Value> {
    let mut header = Vec::new();
    let mut length = None;
    let mut limited = input.take(MAX_HEADER as u64);
    loop {
        header.clear();
        if limited.read_until(b'\n', &mut header).await? == 0 {
            return Err(protocol_error());
        }
        if header == b"\r\n" {
            break;
        }
        let line = std::str::from_utf8(&header).map_err(io::Error::other)?;
        let (name, value) = line.split_once(':').ok_or_else(protocol_error)?;
        if name.eq_ignore_ascii_case("content-length") {
            if length.is_some() {
                return Err(protocol_error());
            }
            length = value.trim().parse::<usize>().ok();
            if length.is_none_or(|n| n > MAX_FRAME) {
                return Err(protocol_error());
            }
        }
    }
    let mut body = vec![0; length.ok_or_else(protocol_error)?];
    limited.into_inner().read_exact(&mut body).await?;
    serde_json::from_slice(&body).map_err(io::Error::other)
}

fn protocol_error() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid LSP message")
}

fn parse_errors<'a>(file: &'a str, items: &'a Value) -> impl Iterator<Item = Diagnostic> + 'a {
    items.as_array().into_iter().flatten().filter_map(|item| {
        if item["severity"] != 1 {
            return None;
        }
        let position = &item["range"]["start"];
        let one_based = |key| u32::try_from(position[key].as_u64()?).ok()?.checked_add(1);
        Some(Diagnostic {
            file: file.to_owned(),
            line: one_based("line"),
            column: one_based("character"),
            message: truncate(&item["message"].as_str()?.replace(char::is_control, " ")),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn frames_round_trip_utf8_and_reject_oversized_lengths() {
        let (mut writer, reader) = tokio::io::duplex(1024);
        let mut reader = BufReader::new(reader);
        send(&mut writer, json!({"method": "example", "params": "é"}))
            .await
            .unwrap();
        assert_eq!(receive(&mut reader).await.unwrap()["params"], "é");
        writer
            .write_all(b"Content-Length: 3000000\r\n\r\n")
            .await
            .unwrap();
        assert!(receive(&mut reader).await.is_err());
        writer
            .write_all(b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}")
            .await
            .unwrap();
        assert!(receive(&mut reader).await.is_err());
    }

    #[tokio::test]
    async fn ignores_other_files_and_stale_push_diagnostics() {
        let (mut server, client) = tokio::io::duplex(4096);
        let (input, mut output) = tokio::io::split(client);
        let mut input = BufReader::new(input);
        for (uri, version, message) in [
            ("file:///other.rs", 1, "other file"),
            ("file:///demo.rs", 0, "stale version"),
            ("file:///demo.rs", 1, "current error"),
        ] {
            send(&mut server, json!({
                "method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "version": version, "diagnostics": [{"message": message}]}
            })).await.unwrap();
        }
        let result = published(&mut input, &mut output, "file:///demo.rs")
            .await
            .unwrap();
        assert_eq!(result[0]["message"], "current error");
    }

    #[test]
    fn only_errors_are_reported_with_one_based_coordinates() {
        let items = json!([
            {"severity": 2, "message": "warning"},
            {"message": "unspecified"},
            {"severity": 1, "message": "bad\nvalue",
             "range": {"start": {"line": 5, "character": 9}}}
        ]);
        let errors: Vec<_> = parse_errors("main.rs", &items).collect();
        assert_eq!(
            errors,
            [Diagnostic {
                file: "main.rs".into(),
                line: Some(6),
                column: Some(10),
                message: "bad value".into(),
            }]
        );
    }

    #[tokio::test]
    async fn skips_missing_and_disabled_servers() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("example.rs"), "fn broken(").unwrap();
        let edits = BTreeSet::from(["example.rs".to_owned()]);
        for program in ["off", "orangu-nonexistent-lsp-regression-test"] {
            let overrides = BTreeMap::from([("rs".into(), program.into())]);
            assert!(check(root.path(), &edits, &overrides).await.is_empty());
        }
    }
}
