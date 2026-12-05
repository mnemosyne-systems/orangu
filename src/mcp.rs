// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.

//! Model Context Protocol client support over Streamable HTTP and stdio.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{Arc, RwLock},
    time::Duration,
};

use anyhow::{Context, Result, anyhow};
use process_wrap::tokio::CommandWrap;
use rmcp::{
    RoleClient, ServiceExt,
    model::{CallToolRequestParams, JsonObject},
    service::RunningService,
    transport::{
        StreamableHttpClientTransport, TokioChildProcess,
        streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tokio::{io::AsyncBufReadExt, sync::Mutex};

use crate::{
    config::{McpApprovalMode, McpServerConfiguration, McpTransport},
    llm::{FunctionDefinition, ToolDefinition},
};

const MAX_TOOL_NAME: usize = 64;
const MAX_RESULT_CHARS: usize = 20_000;
const MAX_STDERR_LINE: usize = 2_000;
// rmcp waits 3s for exit, then 3s after SIGTERM, before it kills.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(8);

struct McpServer {
    service: RunningService<RoleClient, ()>,
    timeout: Duration,
    instructions: String,
    /// A stdio server's process group, which outlives its leader.
    #[cfg(unix)]
    process_group: Option<u32>,
}

impl McpServer {
    /// Close the connection and, for a stdio server, end its process tree.
    async fn close(server: Arc<Self>) {
        match Arc::try_unwrap(server) {
            Ok(mut server) => {
                let _ = server.service.close_with_timeout(CLOSE_TIMEOUT).await;
                #[cfg(unix)]
                if let Some(group) = server.process_group {
                    // Safety: a plain syscall; ESRCH once the group is gone.
                    unsafe {
                        libc::killpg(group as libc::pid_t, libc::SIGKILL);
                    }
                }
            }
            // A call still holds it: the drop that follows kills the child.
            Err(server) => server.service.cancellation_token().cancel(),
        }
    }
}

// Every manager still alive, for [`shutdown_all`].
static MANAGERS: std::sync::Mutex<Vec<std::sync::Weak<McpManager>>> =
    std::sync::Mutex::new(Vec::new());

/// Shut down every live [`McpManager`]: call before the process exits or
/// execs, which would otherwise leave stdio servers running.
pub async fn shutdown_all() {
    let managers = {
        let mut managers = MANAGERS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        managers.retain(|manager| manager.strong_count() > 0);
        managers
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>()
    };
    for manager in managers {
        manager.shutdown().await;
    }
}

async fn close_all(servers: Vec<Arc<McpServer>>) {
    let closing = servers
        .into_iter()
        .map(|server| tokio::spawn(McpServer::close(server)))
        .collect::<Vec<_>>();
    for task in closing {
        let _ = task.await;
    }
}

#[derive(Clone)]
struct Route {
    server: Arc<McpServer>,
    server_name: String,
    tool_name: String,
    approval_required: bool,
}

/// The live MCP services and their translated function definitions for one
/// workspace. It is shared by clones of a [`ToolExecutor`](crate::tools::ToolExecutor).
pub struct McpManager {
    configurations: RwLock<HashMap<String, McpServerConfiguration>>,
    workspace: PathBuf,
    refresh_lock: Mutex<()>,
    state: RwLock<McpState>,
}

#[derive(Default)]
struct McpState {
    definitions: Vec<ToolDefinition>,
    routes: HashMap<String, Route>,
    status: Vec<String>,
    instructions: String,
    servers: Vec<Arc<McpServer>>,
}

impl McpManager {
    /// Connect to every configured MCP server. A single failure is returned as
    /// a warning instead of preventing the workspace from opening.
    pub async fn connect_all(
        configurations: &HashMap<String, McpServerConfiguration>,
        workspace: &Path,
    ) -> Result<(Arc<Self>, Vec<String>)> {
        let (state, warnings) = build_state(configurations, workspace).await?;
        let manager = Arc::new(Self {
            configurations: RwLock::new(configurations.clone()),
            workspace: workspace.to_path_buf(),
            refresh_lock: Mutex::new(()),
            state: RwLock::new(state),
        });
        let mut managers = MANAGERS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        managers.retain(|manager| manager.strong_count() > 0);
        managers.push(Arc::downgrade(&manager));
        drop(managers);
        Ok((manager, warnings))
    }

    /// Re-read the configured servers and atomically replace the exposed tool
    /// set. The previous services are closed in the background.
    pub async fn refresh(
        &self,
        configurations: &HashMap<String, McpServerConfiguration>,
    ) -> Result<Vec<String>> {
        let _refresh = self.refresh_lock.lock().await;
        let (state, warnings) = build_state(configurations, &self.workspace).await?;
        *self
            .configurations
            .write()
            .map_err(|_| anyhow!("MCP configuration lock poisoned"))? = configurations.clone();
        // The routes go with the rest, so each server is closed, not shared.
        let McpState { servers, .. } = std::mem::replace(
            &mut *self
                .state
                .write()
                .map_err(|_| anyhow!("MCP state lock poisoned"))?,
            state,
        );
        tokio::spawn(close_all(servers));
        Ok(warnings)
    }

    /// Close every service and end every stdio server's process tree. Call
    /// before exit or exec, which would otherwise leave them running.
    pub async fn shutdown(&self) {
        let _refresh = self.refresh_lock.lock().await;
        let McpState { servers, .. } = match self.state.write() {
            Ok(mut state) => std::mem::take(&mut *state),
            Err(_) => return,
        };
        close_all(servers).await;
    }

    /// Start a non-blocking refresh for the synchronous slash-command path.
    pub fn refresh_in_background(
        self: &Arc<Self>,
        configurations: HashMap<String, McpServerConfiguration>,
    ) {
        let manager = Arc::clone(self);
        tokio::spawn(async move {
            if let Err(error) = manager.refresh(&configurations).await
                && let Ok(mut state) = manager.state.write()
            {
                state.status.push(format!("× refresh failed: {error:#}"));
            }
        });
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.state
            .read()
            .map(|state| state.definitions.clone())
            .unwrap_or_default()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.state
            .read()
            .is_ok_and(|state| state.routes.contains_key(name))
    }

    /// The server and the server's own name for the exposed tool `name`.
    pub fn route_names(&self, name: &str) -> Option<(String, String)> {
        self.state
            .read()
            .ok()
            .and_then(|state| state.routes.get(name).cloned())
            .map(|route| (route.server_name, route.tool_name))
    }

    pub fn requires_approval(&self, name: &str) -> bool {
        self.state
            .read()
            .ok()
            .and_then(|state| state.routes.get(name).cloned())
            .is_some_and(|route| route.approval_required)
    }

    pub fn status(&self) -> String {
        self.state
            .read()
            .map(|state| {
                if state.status.is_empty() {
                    "No MCP servers configured.".to_string()
                } else {
                    state.status.join("\n")
                }
            })
            .unwrap_or_else(|_| "MCP status unavailable.".to_string())
    }

    pub fn instructions(&self) -> String {
        self.state
            .read()
            .map(|state| state.instructions.clone())
            .unwrap_or_default()
    }

    pub async fn execute(
        &self,
        exposed_name: &str,
        arguments: &Map<String, Value>,
    ) -> Result<String> {
        let route = self.route(exposed_name)?;
        let result = match call_route(&route, arguments).await {
            Ok(result) => result,
            Err(original_error) => {
                self.reconnect().await.with_context(|| {
                    format!(
                        "MCP server '{}' failed while running '{}': {original_error}; reconnect failed",
                        route.server_name, route.tool_name
                    )
                })?;
                let route = self.route(exposed_name)?;
                call_route(&route, arguments).await.with_context(|| {
                    format!(
                        "MCP server '{}' did not recover while running '{}'",
                        route.server_name, route.tool_name
                    )
                })?
            }
        };
        let rendered = render_result(&result)?;
        if result.is_error.unwrap_or(false) {
            return Err(anyhow!("MCP tool error: {rendered}"));
        }
        Ok(rendered)
    }

    fn route(&self, exposed_name: &str) -> Result<Route> {
        self.state
            .read()
            .map_err(|_| anyhow!("MCP state lock poisoned"))?
            .routes
            .get(exposed_name)
            .cloned()
            .ok_or_else(|| anyhow!("unknown MCP tool '{exposed_name}'"))
    }

    async fn reconnect(&self) -> Result<()> {
        let configurations = self
            .configurations
            .read()
            .map_err(|_| anyhow!("MCP configuration lock poisoned"))?
            .clone();
        self.refresh(&configurations).await.map(|_| ())
    }
}

async fn build_state(
    configurations: &HashMap<String, McpServerConfiguration>,
    workspace: &Path,
) -> Result<(McpState, Vec<String>)> {
    let mut names = configurations.keys().cloned().collect::<Vec<_>>();
    names.sort();

    let mut definitions = Vec::new();
    let mut routes = HashMap::new();
    let mut warnings = Vec::new();
    let mut status = Vec::new();
    let mut instructions = Vec::new();
    let mut used_names = HashSet::new();
    let mut servers = Vec::new();

    for server_name in names {
        let configuration = &configurations[&server_name];
        if !configuration.enabled {
            status.push(format!("○ {server_name}: disabled by configuration"));
            continue;
        }
        if configuration.approval_mode == McpApprovalMode::Deny {
            status.push(format!("○ {server_name}: denied by approval policy"));
            continue;
        }
        match connect_server(&server_name, configuration, workspace).await {
            Ok((server, mut tools)) => {
                // In name order, not the server's: the definitions are sorted
                // below, but which of two colliding tools keeps its name is
                // decided here, and a reconnect must not change the answer
                // (or the prompt prefix the tools are rendered into).
                tools.sort_by(|left, right| left.name.cmp(&right.name));
                if !server.instructions.is_empty() {
                    instructions.push(format!(
                        "# MCP server instructions: {server_name}\n{}",
                        server.instructions
                    ));
                }
                let tool_count = tools.len();
                let server = Arc::new(server);
                servers.push(server.clone());
                for tool in tools {
                    let original_name = tool.name.to_string();
                    if (!configuration.enabled_tools.is_empty()
                        && !configuration.enabled_tools.contains(&original_name))
                        || configuration.disabled_tools.contains(&original_name)
                    {
                        continue;
                    }
                    let exposed_name = exposed_tool_name(&server_name, &original_name);
                    if !used_names.insert(exposed_name.clone()) {
                        warnings.push(format!(
                                "MCP server '{server_name}' tool '{original_name}' was disabled because its exposed name '{exposed_name}' conflicts with another MCP tool"
                            ));
                        continue;
                    }
                    let description = tool
                        .description
                        .as_deref()
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("MCP tool {original_name} from {server_name}"));
                    definitions.push(ToolDefinition {
                        tool_type: "function".to_string(),
                        function: FunctionDefinition {
                            name: exposed_name.clone(),
                            description: format!("[MCP: {server_name}] {description}"),
                            parameters: Value::Object((*tool.input_schema).clone()),
                        },
                    });
                    routes.insert(
                        exposed_name,
                        Route {
                            server: server.clone(),
                            server_name: server_name.clone(),
                            tool_name: original_name,
                            approval_required: match configuration.approval_mode {
                                McpApprovalMode::Prompt => true,
                                McpApprovalMode::Writes => {
                                    tool.annotations
                                        .as_ref()
                                        .and_then(|annotations| annotations.read_only_hint)
                                        != Some(true)
                                }
                                McpApprovalMode::Auto | McpApprovalMode::Deny => false,
                            },
                        },
                    );
                }
                status.push(format!("● {server_name}: connected ({tool_count} tools)"));
            }
            Err(error) => {
                if configuration.required {
                    drop(routes);
                    close_all(servers).await;
                    return Err(anyhow!(
                        "required MCP server '{server_name}' failed: {error:#}"
                    ));
                }
                warnings.push(format!("MCP server '{server_name}' disabled: {error:#}"));
                status.push(format!("× {server_name}: {error}"));
            }
        }
    }
    definitions.sort_by(|left, right| left.function.name.cmp(&right.function.name));
    Ok((
        McpState {
            definitions,
            routes,
            status,
            instructions: instructions.join("\n\n"),
            servers,
        },
        warnings,
    ))
}

async fn call_route(
    route: &Route,
    arguments: &Map<String, Value>,
) -> Result<rmcp::model::CallToolResult> {
    let params = CallToolRequestParams::new(route.tool_name.clone())
        .with_arguments(arguments.clone() as JsonObject);
    tokio::time::timeout(route.server.timeout, route.server.service.call_tool(params))
        .await
        .map_err(|_| {
            anyhow!(
                "MCP server '{}' tool '{}' timed out after {}s",
                route.server_name,
                route.tool_name,
                route.server.timeout.as_secs()
            )
        })?
        .map_err(|error| {
            anyhow!(
                "MCP server '{}' tool '{}' failed: {error}",
                route.server_name,
                route.tool_name
            )
        })
}

async fn connect_server(
    name: &str,
    configuration: &McpServerConfiguration,
    workspace: &Path,
) -> Result<(McpServer, Vec<rmcp::model::Tool>)> {
    let startup_timeout = Duration::from_secs(configuration.startup_timeout_seconds);
    #[cfg(unix)]
    let mut process_group = None;
    let service = match &configuration.transport {
        McpTransport::Http { endpoint } => connect_http_server(endpoint, startup_timeout).await?,
        McpTransport::Stdio {
            command,
            args,
            env,
            cwd,
        } => {
            let directory = match cwd {
                Some(cwd) => workspace.join(cwd),
                None => workspace.to_path_buf(),
            };
            let transport = spawn_stdio_server(name, command, args, env, &directory)?;
            #[cfg(unix)]
            {
                process_group = transport.id();
            }
            let service = tokio::time::timeout(startup_timeout, ().serve(transport)).await;
            #[cfg(unix)]
            if !matches!(service, Ok(Ok(_)))
                && let Some(group) = process_group
            {
                // Safety: a plain syscall; ESRCH once the group is gone.
                unsafe {
                    libc::killpg(group as libc::pid_t, libc::SIGKILL);
                }
            }
            service
                .map_err(|_| {
                    anyhow!(
                        "initialization timed out after {}s",
                        startup_timeout.as_secs()
                    )
                })?
                .map_err(|error| anyhow!("initialization failed: {error}"))?
        }
    };
    let tools = tokio::time::timeout(startup_timeout, service.list_all_tools())
        .await
        .map_err(|_| {
            anyhow!(
                "tool discovery timed out after {}s",
                startup_timeout.as_secs()
            )
        })
        .and_then(|listed| listed.map_err(|error| anyhow!("tool discovery failed: {error}")));
    let instructions = service
        .peer_info()
        .and_then(|info| info.instructions.clone())
        .unwrap_or_default();
    let server = McpServer {
        service,
        timeout: Duration::from_secs(configuration.tool_timeout_seconds),
        instructions,
        #[cfg(unix)]
        process_group,
    };
    match tools {
        Ok(tools) => Ok((server, tools)),
        Err(error) => {
            McpServer::close(Arc::new(server)).await;
            Err(error)
        }
    }
}

async fn connect_http_server(
    endpoint: &str,
    startup_timeout: Duration,
) -> Result<RunningService<RoleClient, ()>> {
    let transport = StreamableHttpClientTransport::from_config(
        StreamableHttpClientTransportConfig::with_uri(endpoint.to_string()),
    );
    tokio::time::timeout(startup_timeout, ().serve(transport))
        .await
        .map_err(|_| {
            anyhow!(
                "initialization timed out after {}s",
                startup_timeout.as_secs()
            )
        })?
        .map_err(|error| anyhow!("initialization failed: {error}"))
}

/// Start a stdio server in its own process group (Unix) or job object
/// (Windows), so ending it ends everything it started, and log its stderr.
fn spawn_stdio_server(
    name: &str,
    command: &str,
    args: &[String],
    env: &[(String, String)],
    directory: &Path,
) -> Result<TokioChildProcess> {
    // Finds `npx.cmd` and other PATHEXT shims on Windows.
    let mut program = rmcp::transport::which_command(command)
        .map_err(|_| anyhow!("command '{command}' not found"))?;
    program
        .args(args)
        .envs(env.iter().map(|(key, value)| (key, value)))
        .current_dir(directory);
    let mut wrapped = CommandWrap::from(program);
    #[cfg(unix)]
    wrapped.wrap(process_wrap::tokio::ProcessGroup::leader());
    #[cfg(windows)]
    wrapped.wrap(process_wrap::tokio::JobObject);
    wrapped.wrap(process_wrap::tokio::KillOnDrop);
    let (transport, stderr) = TokioChildProcess::builder(wrapped)
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            anyhow!(
                "failed to start '{command}' in {}: {error}",
                directory.display()
            )
        })?;
    if let Some(stderr) = stderr {
        let name = name.to_string();
        tokio::spawn(async move {
            let mut reader = tokio::io::BufReader::new(stderr);
            let mut line = Vec::new();
            while matches!(reader.read_until(b'\n', &mut line).await, Ok(read) if read > 0) {
                let text = String::from_utf8_lossy(&line);
                log::info!(
                    "MCP server '{name}': {}",
                    truncate(text.trim_end(), MAX_STDERR_LINE)
                );
                line.clear();
            }
        });
    }
    Ok(transport)
}

fn exposed_tool_name(server: &str, original: &str) -> String {
    let sanitized = sanitize_name(original);
    let candidate = format!("mcp__{server}__{sanitized}");
    if candidate.len() <= MAX_TOOL_NAME && sanitized == original {
        return candidate;
    }
    let mut hasher = Sha256::new();
    hasher.update(server.as_bytes());
    hasher.update([0]);
    hasher.update(original.as_bytes());
    let hash = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let prefix = candidate.chars().take(52).collect::<String>();
    format!("{prefix}__{}", &hash[..10])
}

fn sanitize_name(name: &str) -> String {
    let mut output = String::new();
    let mut previous_replaced = false;
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '_' | '-') {
            output.push(character);
            previous_replaced = false;
        } else if !previous_replaced {
            output.push('_');
            previous_replaced = true;
        }
    }
    output
}

fn render_result(result: &rmcp::model::CallToolResult) -> Result<String> {
    let rendered = serde_json::to_string_pretty(result)?;
    Ok(truncate(&rendered, MAX_RESULT_CHARS))
}

fn truncate(text: &str, limit: usize) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    format!(
        "{}\n\n[truncated]",
        text.chars().take(limit).collect::<String>()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespaced_names_are_stable_and_safe() {
        assert_eq!(
            exposed_tool_name("files", "read_file"),
            "mcp__files__read_file"
        );
        let name = exposed_tool_name("files", "read.file");
        assert!(name.starts_with("mcp__files__read_file__"));
        assert!(name.len() <= MAX_TOOL_NAME);
    }

    // Answers initialize, tools/list and tools/call; the call returns the pid
    // of a child it leaves behind, which must not outlive shutdown.
    #[cfg(unix)]
    const STDIO_SERVER: &str = r#"
import json, subprocess, sys
child = subprocess.Popen(["sleep", "300"])
sys.stderr.write("started\n")
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg["method"]
    if method == "initialize":
        result = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}}, "serverInfo": {"name": "t", "version": "1"}}
    elif method == "tools/list":
        result = {"tools": [{"name": "pid", "inputSchema": {"type": "object"}}]}
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": str(child.pid)}]}
    else:
        result = {}
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}) + "\n")
    sys.stdout.flush()
"#;

    #[cfg(unix)]
    #[tokio::test]
    async fn stdio_server_runs_and_its_tree_ends_on_shutdown() {
        if rmcp::transport::which_command("python3").is_err() {
            return;
        }
        let workspace = tempfile::tempdir().unwrap();
        let configurations = HashMap::from([(
            "t".to_string(),
            McpServerConfiguration {
                transport: McpTransport::Stdio {
                    command: "python3".into(),
                    args: vec!["-c".into(), STDIO_SERVER.into()],
                    env: Vec::new(),
                    cwd: None,
                },
                startup_timeout_seconds: 10,
                tool_timeout_seconds: 10,
                enabled: true,
                required: true,
                enabled_tools: Vec::new(),
                disabled_tools: Vec::new(),
                approval_mode: McpApprovalMode::Auto,
            },
        )]);
        let (manager, warnings) = McpManager::connect_all(&configurations, workspace.path())
            .await
            .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        let output = manager.execute("mcp__t__pid", &Map::new()).await.unwrap();
        let output: Value = serde_json::from_str(&output).unwrap();
        let pid: libc::pid_t = output["content"][0]["text"]
            .as_str()
            .unwrap()
            .parse()
            .unwrap();
        let alive = || {
            // Safety: signal 0 only checks that the process exists.
            let exists = unsafe { libc::kill(pid, 0) == 0 };
            exists
                && !std::fs::read_to_string(format!("/proc/{pid}/stat"))
                    .is_ok_and(|stat| stat.contains(") Z "))
        };
        assert!(alive());

        manager.shutdown().await;
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while alive() && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(!alive(), "the server's child {pid} outlived shutdown");
        assert!(manager.definitions().is_empty());
    }
}
