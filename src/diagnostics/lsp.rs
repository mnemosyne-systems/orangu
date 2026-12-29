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

use super::{Diagnostic, MAX_SHOWN, truncate};
use process_wrap::tokio::CommandWrap;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    io,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Mutex,
    time::Duration,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt, BufReader},
    time::{Instant, timeout_at},
};

const MAX_FILE: usize = 512 * 1024;
const MAX_FRAME: usize = 2 * 1024 * 1024;
const MAX_HEADER: usize = 4096;
const ROUND_BUDGET: Duration = Duration::from_secs(20);
const FILE_BUDGET: Duration = Duration::from_secs(5);
const MAX_PROBES: usize = 4;

#[derive(Default)]
pub(super) struct Report {
    pub errors: Vec<Diagnostic>,
    pub error_count: usize,
    pub unchecked_count: usize,
    pub unchecked: Vec<String>,
}

impl Report {
    fn record(&mut self, file: &str, items: &Value, incomplete: bool) {
        let found = super::dedup(parse_errors(file, items).collect());
        self.error_count += found.len();
        self.errors
            .extend(found.into_iter().take(MAX_SHOWN - self.errors.len()));
        if incomplete {
            self.note(file, "push diagnostics may be incomplete");
        }
    }

    fn unavailable(&mut self, file: &str, reason: &str) {
        self.note(
            file,
            &format!("diagnostics unavailable; file not checked ({reason})"),
        );
    }

    fn note(&mut self, file: &str, message: &str) {
        self.unchecked_count += 1;
        if self.unchecked.len() < MAX_SHOWN {
            let file = file.replace(char::is_control, " ");
            self.unchecked
                .push(truncate(&format!("language server: {file}: {message}.")));
        }
    }
}

fn server(extension: &str) -> Option<(&'static str, &'static str, &'static [&'static str])> {
    Some(match extension {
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

#[derive(Clone, Debug, Default)]
struct Project {
    initialization: Value,
    settings: Value,
}

/// Project metadata belongs to the conversation, not to a short-lived probe.
/// Cache failures too, so missing build flags do not trigger repeated scans.
type ProjectCache = BTreeMap<(PathBuf, PathBuf, &'static str), Result<Project, &'static str>>;

#[derive(Debug, Default)]
pub(super) struct Discovery {
    projects: Mutex<ProjectCache>,
}

impl Discovery {
    fn project(
        &self,
        root: &Path,
        file: &Path,
        language: &str,
        active: &[PathBuf],
    ) -> Result<Project, &'static str> {
        let kind = match language {
            "c" | "cpp" => "c",
            "python" => "python",
            _ => return Ok(Project::default()),
        };
        let directory = file.parent().ok_or("file has no parent directory")?;
        let key = (root.to_path_buf(), directory.to_path_buf(), kind);
        self.projects
            .lock()
            .map_err(|_| "project discovery state is unavailable")?
            .entry(key)
            .or_insert_with(|| project(root, file, language, active))
            .clone()
    }

    fn invalidate(&self, root: &Path, edited: &BTreeSet<String>) {
        if edited.iter().any(|file| {
            matches!(
                Path::new(file).file_name().and_then(|name| name.to_str()),
                Some(
                    "compile_commands.json"
                        | "compile_flags.txt"
                        | "pyrightconfig.json"
                        | "pyproject.toml"
                        | "pyvenv.cfg"
                )
            )
        }) && let Ok(mut projects) = self.projects.lock()
        {
            projects.retain(|(workspace, _, _), _| workspace != root);
        }
    }
}

/// Only check C/C++ with build flags, and Python with an identified environment.
fn project(
    root: &Path,
    file: &Path,
    language: &str,
    active: &[PathBuf],
) -> Result<Project, &'static str> {
    let ancestors = || {
        file.parent()
            .into_iter()
            .flat_map(Path::ancestors)
            .take_while(|dir| dir.starts_with(root))
    };
    let mut project = Project::default();
    if matches!(language, "c" | "cpp") {
        for dir in ancestors() {
            for db in [dir.to_path_buf(), dir.join("build")] {
                if db.join("compile_commands.json").is_file() {
                    project.initialization = json!({"compilationDatabasePath": db});
                    return Ok(project);
                }
            }
            if dir.join("compile_flags.txt").is_file() {
                return Ok(project);
            }
        }
        return Err("no compile_commands.json or compile_flags.txt found");
    }
    if language == "python" {
        let local = ancestors().flat_map(|dir| [dir.join(".venv"), dir.join("venv")]);
        let paths = if let Some(configured) = configured_python(root)? {
            python_environment([configured]).ok_or("configured Python environment not found")?
        } else {
            python_environment(local.chain(active.iter().cloned()))
                .ok_or("Python environment not found")?
        };
        // Pyright can run pythonPath to inspect the interpreter. Supply only
        // import directories from the environment, never its executable.
        project.settings = json!({"python": {"analysis": {
            "diagnosticMode": "openFilesOnly", "extraPaths": paths
        }}});
    }
    Ok(project)
}

/// A configured environment takes precedence; never fall back to an unrelated one.
fn configured_python(root: &Path) -> Result<Option<PathBuf>, &'static str> {
    let read = |name| {
        let mut bytes = Vec::new();
        let file = std::fs::File::open(root.join(name))
            .map_err(|_| "Python configuration is unreadable")?;
        std::io::Read::read_to_end(
            &mut std::io::Read::take(file, MAX_FILE as u64 + 1),
            &mut bytes,
        )
        .map_err(|_| "Python configuration is unreadable")?;
        if bytes.len() > MAX_FILE {
            return Err("Python configuration exceeds the size limit");
        }
        String::from_utf8(bytes).map_err(|_| "Python configuration is not UTF-8")
    };
    if root.join("pyrightconfig.json").is_file() {
        let config: Value = serde_json::from_str(&read("pyrightconfig.json")?)
            .map_err(|_| "Python environment configuration could not be resolved")?;
        if !config.is_object() || config.get("extends").is_some() {
            return Err("Python environment configuration could not be resolved");
        }
        if let Some(venv) = config.get("venv") {
            let venv = venv
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("Python environment configuration is invalid")?;
            let base = match config.get("venvPath") {
                Some(value) => value
                    .as_str()
                    .ok_or("Python environment configuration is invalid")?,
                None => ".",
            };
            return Ok(Some(root.join(base).join(venv)));
        }
    } else if root.join("pyproject.toml").is_file() {
        // No TOML parser dependency: leave unfamiliar environment declarations unchecked.
        let mut pyright = false;
        for line in read("pyproject.toml")?.lines().map(str::trim) {
            if line.starts_with('[') {
                pyright = line.split_once(']').is_some_and(|(header, _)| {
                    header.replace([' ', '\"', '\''], "") == "[tool.pyright"
                });
            }
            if pyright
                && line.split_once('=').is_some_and(|(key, _)| {
                    matches!(
                        key.trim().trim_matches(['"', '\'']),
                        "venv" | "venvPath" | "extends"
                    )
                })
            {
                return Err("Python environment configuration could not be resolved");
            }
        }
    }
    Ok(None)
}

fn python_environment(candidates: impl IntoIterator<Item = PathBuf>) -> Option<Vec<PathBuf>> {
    candidates.into_iter().find_map(|environment| {
        let python = environment.join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        if !(environment.join("pyvenv.cfg").is_file() || environment.join("conda-meta").is_dir())
            || !python.is_file()
        {
            return None;
        }
        let mut paths = BTreeSet::new();
        let libraries: &[&str] = if cfg!(windows) {
            &["Lib"]
        } else {
            &["lib", "lib64"]
        };
        for library in libraries {
            let lib = environment.join(library);
            let packages = lib.join("site-packages");
            if packages.is_dir() {
                paths.insert(packages);
            }
            if let Ok(entries) = std::fs::read_dir(lib) {
                for entry in entries.flatten() {
                    if entry.file_name().to_string_lossy().starts_with("python") {
                        let site = entry.path().join("site-packages");
                        if site.is_dir() {
                            paths.insert(site);
                        }
                    }
                }
            }
        }
        (!paths.is_empty()).then(|| paths.into_iter().collect())
    })
}

fn external_program(path: &Path, workspace: &Path) -> bool {
    path.is_absolute()
        && !path.starts_with(workspace)
        && path
            .canonicalize()
            .is_ok_and(|real| !real.starts_with(workspace))
}

pub(super) async fn check(
    workspace: &Path,
    edited: &BTreeSet<String>,
    overrides: &BTreeMap<String, String>,
    budget: Duration,
    discovery: &Discovery,
    shell: &crate::shell_policy::ShellPolicy,
) -> Report {
    let mut report = Report::default();
    let Ok(root) = tokio::fs::canonicalize(workspace).await else {
        return report;
    };
    let Ok(root_uri) = reqwest::Url::from_directory_path(&root) else {
        return report;
    };
    discovery.invalidate(&root, edited);
    let active: Vec<_> = [
        std::env::var_os("VIRTUAL_ENV"),
        std::env::var_os("CONDA_PREFIX"),
    ]
    .into_iter()
    .flatten()
    .map(PathBuf::from)
    .collect();
    let deadline = Instant::now() + budget.min(ROUND_BUDGET);
    let mut probes = 0;
    for file in edited {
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
        let Ok(resolved) = rmcp::transport::which_command(override_program.unwrap_or(default))
        else {
            continue;
        };
        let resolved = resolved.as_std();
        let program = resolved.get_program();
        if !external_program(Path::new(program), &root) {
            report.unavailable(file, "language server resolves inside the workspace");
            continue;
        }
        if probes >= MAX_PROBES {
            report.unavailable(file, "language-server file limit reached");
            continue;
        }
        if Instant::now() >= deadline {
            report.unavailable(file, "language-server time budget exhausted");
            continue;
        }
        let per_file = deadline.min(Instant::now() + FILE_BUDGET);
        let outcome = timeout_at(per_file, async {
            let mut command = super::checker_command(shell, program, &root)?;
            command.args(resolved.get_args()).args(default_args);

            let canonical = tokio::fs::canonicalize(root.join(path))
                .await
                .map_err(|_| "file is not readable")?;
            if !canonical.starts_with(&root) || !canonical.is_file() {
                return Err("file is outside the workspace or is not a regular file");
            }
            let mut project = discovery.project(&root, &canonical, language, &active)?;
            if language == "python" {
                // Pyright may probe Python for system paths. Give it a host
                // interpreter from PATH, never the project interpreter or a
                // bare command that could resolve against the project's cwd.
                let host_python = ["python3", "python"]
                    .into_iter()
                    .filter_map(|name| rmcp::transport::which_command(name).ok())
                    .map(|cmd| PathBuf::from(cmd.as_std().get_program()))
                    .find(|path| external_program(path, &root))
                    .ok_or("no Python interpreter on PATH outside the workspace")?;
                project.settings["python"]["pythonPath"] = json!(host_python);
                command.env_remove("PYTHONHOME").env_remove("PYTHONPATH");
            }
            let mut content = Vec::new();
            tokio::fs::File::open(&canonical)
                .await
                .map_err(|_| "file is not readable")?
                .take(MAX_FILE as u64 + 1)
                .read_to_end(&mut content)
                .await
                .map_err(|_| "file is not readable")?;
            if content.len() > MAX_FILE {
                return Err("file exceeds the language-server size limit");
            }
            let content = String::from_utf8(content).map_err(|_| "file is not UTF-8")?;
            let uri =
                reqwest::Url::from_file_path(canonical).map_err(|_| "file URI is unavailable")?;
            // A language server must not resolve child tools from the workspace
            // or from relative PATH entries after changing its working directory.
            if let Some(path) = std::env::var_os("PATH") {
                let safe_path = std::env::join_paths(
                    std::env::split_paths(&path).filter(|p| external_program(p, &root)),
                )
                .map_err(|_| "language-server PATH is invalid")?;
                command.env("PATH", safe_path);
            }
            probes += 1;
            probe(
                command,
                Document {
                    root: root_uri.as_str(),
                    uri: uri.as_str(),
                    language,
                    text: &content,
                },
                project,
                per_file,
            )
            .await
            .map_err(|_| "server failed or returned an invalid response")?
            .ok_or("server did not return a full diagnostic report")
        })
        .await;
        match outcome {
            Ok(Ok((items, incomplete))) => report.record(file, &items, incomplete),
            Ok(Err(reason)) => report.unavailable(file, reason),
            Err(_) => report.unavailable(
                file,
                "server did not become ready or finish before the deadline",
            ),
        }
    }
    report
}

#[derive(Clone, Copy)]
struct Document<'a> {
    root: &'a str,
    uri: &'a str,
    language: &'a str,
    text: &'a str,
}

async fn probe(
    mut command: tokio::process::Command,
    document: Document<'_>,
    project: Project,
    deadline: Instant,
) -> io::Result<Option<(Value, bool)>> {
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
    let mut input = Frames::new(BufReader::new(
        child.stdout().take().ok_or_else(protocol_error)?,
    ));
    let mut state = Workspace::new(document.language, project.settings);
    // Leave a small margin so a partial push result can be returned before
    // the outer watchdog cancels the probe.
    state.push_deadline = Some(deadline - Duration::from_millis(25));
    let items = session(
        &mut input,
        &mut output,
        document,
        project.initialization,
        &mut state,
    )
    .await?;
    let _ = timeout_at(
        (deadline - Duration::from_millis(5)).min(Instant::now() + Duration::from_millis(150)),
        async {
            send(&mut output, json!({"id": 0, "method": "shutdown"})).await?;
            response(&mut input, &mut output, 0, &mut state).await?;
            send(&mut output, json!({"method": "exit"})).await?;
            child.wait().await
        },
    )
    .await;
    Ok(items.map(|items| (items, state.incomplete)))
}

struct Workspace {
    ts: bool,
    incomplete: bool,
    push_deadline: Option<Instant>,
    refresh: u64,
    settings: Value,
}

impl Workspace {
    fn new(language: &str, settings: Value) -> Self {
        Self {
            ts: matches!(
                language,
                "typescript" | "typescriptreact" | "javascript" | "javascriptreact"
            ),
            incomplete: false,
            push_deadline: None,
            refresh: 0,
            settings,
        }
    }

    fn configuration(&self, section: Option<&str>) -> Value {
        section.filter(|s| !s.is_empty()).map_or_else(
            || self.settings.clone(),
            |section| {
                section
                    .split('.')
                    .fold(&self.settings, |value, key| &value[key])
                    .clone()
            },
        )
    }
}

async fn session(
    input: &mut Frames<impl AsyncReadExt + Unpin>,
    output: &mut (impl AsyncWriteExt + Unpin),
    document: Document<'_>,
    initialization: Value,
    state: &mut Workspace,
) -> io::Result<Option<Value>> {
    let Document {
        root,
        uri,
        language,
        text,
    } = document;
    send(
        output,
        json!({"id": 1, "method": "initialize", "params": {
            "processId": std::process::id(), "rootUri": root,
            "workspaceFolders": [{"uri": root, "name": "workspace"}],
            "initializationOptions": initialization,
            "capabilities": {
                "textDocument": {"publishDiagnostics": {"versionSupport": true}, "diagnostic": {}},
                "workspace": {"configuration": true, "diagnostics": {"refreshSupport": true}},
                "window": {"workDoneProgress": true}
            }
        }}),
    )
    .await?;
    let initialized = response(input, output, 1, state).await?;
    send(output, json!({"method": "initialized", "params": {}})).await?;
    if !state.settings.is_null() {
        send(output, json!({"method": "workspace/didChangeConfiguration", "params": {"settings": state.settings}})).await?;
    }
    send(
        output,
        json!({"method": "textDocument/didOpen", "params": {"textDocument": {
            "uri": uri, "languageId": language, "version": 1, "text": text
        }}}),
    )
    .await?;
    if initialized
        .pointer("/capabilities/diagnosticProvider")
        .is_some_and(Value::is_object)
    {
        let mut params = json!({"textDocument": {"uri": uri}});
        if let Some(identifier) = initialized
            .pointer("/capabilities/diagnosticProvider/identifier")
            .filter(|v| v.is_string())
        {
            params["identifier"] = identifier.clone();
        }
        let mut id = 2;
        loop {
            let refresh = state.refresh;
            send(
                output,
                json!({"id": id, "method": "textDocument/diagnostic", "params": params}),
            )
            .await?;
            let report = match response(input, output, id, state).await {
                Ok(report) => report,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                    id += 1;
                    continue;
                }
                Err(error) => return Err(error),
            };
            if state.refresh != refresh {
                id += 1;
                continue;
            }
            return Ok((report["kind"] == "full")
                .then(|| report.get("items").filter(|v| v.is_array()).cloned())
                .flatten());
        }
    }
    published(input, output, uri, 1, state).await.map(Some)
}

async fn published(
    input: &mut Frames<impl AsyncReadExt + Unpin>,
    output: &mut (impl AsyncWriteExt + Unpin),
    uri: &str,
    version: u32,
    state: &mut Workspace,
) -> io::Result<Value> {
    let mut items = None;
    let mut settle = None;
    let quiet = if state.ts {
        Duration::from_secs(2)
    } else {
        Duration::from_millis(250)
    };
    loop {
        let deadline = match (settle, state.push_deadline) {
            (Some(quiet_end), Some(limit)) => Some(Instant::min(quiet_end, limit)),
            (one, two) => one.or(two),
        };
        let next = if let Some(deadline) = deadline {
            match timeout_at(deadline, message(input, output, state)).await {
                Ok(message) => message?,
                Err(_) => {
                    // Push has no completion signal. In particular, tsserver
                    // can publish syntax and semantic reports separately.
                    state.incomplete = state.ts || settle != Some(deadline);
                    return items.ok_or_else(protocol_error);
                }
            }
        } else {
            message(input, output, state).await?
        };
        let params = &next["params"];
        if next["method"] == "textDocument/publishDiagnostics"
            && params["uri"].as_str() == Some(uri)
            && (params["version"].is_null() || params["version"] == version)
            && params["diagnostics"].is_array()
        {
            items = Some(params["diagnostics"].clone());
            settle = Some(Instant::now() + quiet);
        }
    }
}

async fn response(
    input: &mut Frames<impl AsyncReadExt + Unpin>,
    output: &mut (impl AsyncWriteExt + Unpin),
    id: u32,
    state: &mut Workspace,
) -> io::Result<Value> {
    loop {
        let next = message(input, output, state).await?;
        if next["id"] == id && next.get("method").is_none() {
            if matches!(
                next.pointer("/error/code").and_then(Value::as_i64),
                Some(-32801 | -32802)
            ) {
                return Err(io::Error::from(io::ErrorKind::Interrupted));
            }
            return next.get("result").cloned().ok_or_else(protocol_error);
        }
    }
}

async fn message(
    input: &mut Frames<impl AsyncReadExt + Unpin>,
    output: &mut (impl AsyncWriteExt + Unpin),
    state: &mut Workspace,
) -> io::Result<Value> {
    let next = input.receive().await?;
    let params = &next["params"];
    if next["method"] == "workspace/diagnostic/refresh" {
        state.refresh += 1;
    }
    if let Some(id) = next.get("id").filter(|_| next["method"].is_string()) {
        let result = match next["method"].as_str() {
            Some("workspace/configuration") => {
                let items = params["items"]
                    .as_array()
                    .filter(|items| items.len() <= 128)
                    .ok_or_else(protocol_error)?;
                Some(Value::Array(
                    items
                        .iter()
                        .map(|item| state.configuration(item["section"].as_str()))
                        .collect(),
                ))
            }
            Some("window/workDoneProgress/create") => Some(Value::Null),
            Some("workspace/diagnostic/refresh") => Some(Value::Null),
            _ => None,
        };
        send(
            output,
            match result {
                Some(result) => json!({"id": id, "result": result}),
                None => {
                    json!({"id": id, "error": {"code": -32601, "message": "Method not supported"}})
                }
            },
        )
        .await?;
    }
    Ok(next)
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

/// Partial frames stay owned by the reader when a settle/read deadline expires.
struct Frames<R> {
    input: R,
    pending: Vec<u8>,
}

impl<R: AsyncReadExt + Unpin> Frames<R> {
    fn new(input: R) -> Self {
        Self {
            input,
            pending: Vec::new(),
        }
    }

    async fn receive(&mut self) -> io::Result<Value> {
        loop {
            if let Some(end) = self.pending.windows(4).position(|b| b == b"\r\n\r\n") {
                let start = end + 4;
                if start > MAX_HEADER {
                    return Err(protocol_error());
                }
                let header = std::str::from_utf8(&self.pending[..end]).map_err(io::Error::other)?;
                let mut length = None;
                for line in header.split("\r\n") {
                    let (name, value) = line.split_once(':').ok_or_else(protocol_error)?;
                    if name.eq_ignore_ascii_case("content-length") {
                        if length.is_some() {
                            return Err(protocol_error());
                        }
                        let n = value.trim().parse::<usize>().map_err(io::Error::other)?;
                        if n > MAX_FRAME {
                            return Err(protocol_error());
                        }
                        length = Some(n);
                    }
                }
                let total = start + length.ok_or_else(protocol_error)?;
                if self.pending.len() >= total {
                    let message = serde_json::from_slice(&self.pending[start..total])
                        .map_err(io::Error::other)?;
                    self.pending.drain(..total);
                    return Ok(message);
                }
            } else if self.pending.len() >= MAX_HEADER {
                return Err(protocol_error());
            }
            let mut bytes = [0; 4096];
            // Tokio's read is cancellation-safe; bytes already read live in pending.
            let n = self.input.read(&mut bytes).await?;
            if n == 0 {
                return Err(protocol_error());
            }
            self.pending.extend_from_slice(&bytes[..n]);
        }
    }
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
mod tests;
