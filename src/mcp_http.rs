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

//! The server's MCP client: one Streamable HTTP connection, with every step
//! held to a time limit. The Messages API's `mcp_servers` and the `mcp`
//! data source call their tools through it.

use std::time::Duration;

use rmcp::{
    RoleClient, ServiceError, ServiceExt,
    model::{CallToolRequestParams, CallToolResult, JsonObject, Tool},
    service::RunningService,
    transport::{
        StreamableHttpClientTransport, streamable_http_client::StreamableHttpClientTransportConfig,
    },
};
use serde_json::Value;

/// A connected MCP server.
pub struct McpHttp {
    service: RunningService<RoleClient, ()>,
    timeout: Duration,
}

/// Why a call has no result.
#[derive(Debug)]
pub enum CallError {
    TimedOut,
    /// The server answered with an error, and the connection is good.
    Refused(ServiceError),
    /// The connection failed.
    Broken(ServiceError),
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CallError::TimedOut => f.write_str("timed out"),
            CallError::Refused(err) | CallError::Broken(err) => write!(f, "failed: {err}"),
        }
    }
}

impl McpHttp {
    /// Connects to the server at `url`, called `name` in errors, with
    /// `token` as its bearer token. `timeout` limits this and each call.
    pub async fn connect(
        name: &str,
        url: &str,
        token: Option<&str>,
        timeout: Duration,
    ) -> Result<Self, String> {
        let mut config = StreamableHttpClientTransportConfig::with_uri(url.to_string());
        if let Some(token) = token {
            config = config.auth_header(token.to_string());
        }
        let transport = StreamableHttpClientTransport::from_config(config);
        let service = tokio::time::timeout(timeout, ().serve(transport))
            .await
            .map_err(|_| format!("MCP server '{name}' did not answer in time"))?
            .map_err(|err| format!("MCP server '{name}': {err}"))?;
        Ok(Self { service, timeout })
    }

    /// Every tool the server, called `name` in errors, offers.
    pub async fn tools(&self, name: &str) -> Result<Vec<Tool>, String> {
        tokio::time::timeout(self.timeout, self.service.list_all_tools())
            .await
            .map_err(|_| format!("MCP server '{name}' did not list its tools in time"))?
            .map_err(|err| format!("MCP server '{name}': listing tools: {err}"))
    }

    pub async fn call(
        &self,
        tool: &str,
        arguments: JsonObject,
    ) -> Result<CallToolResult, CallError> {
        let params = CallToolRequestParams::new(tool.to_string()).with_arguments(arguments);
        match tokio::time::timeout(self.timeout, self.service.call_tool(params)).await {
            Err(_) => Err(CallError::TimedOut),
            Ok(Ok(result)) => Ok(result),
            Ok(Err(err @ ServiceError::McpError(_))) => Err(CallError::Refused(err)),
            Ok(Err(err)) => Err(CallError::Broken(err)),
        }
    }
}

/// A result's content as one text: its text parts, and any other part as
/// JSON.
pub fn result_text(result: &CallToolResult) -> String {
    let value = serde_json::to_value(result).unwrap_or_default();
    let parts = value.get("content").and_then(Value::as_array);
    let texts: Vec<String> = parts
        .into_iter()
        .flatten()
        .map(|part| match part.get("text").and_then(Value::as_str) {
            Some(text) => text.to_string(),
            None => part.to_string(),
        })
        .collect();
    texts.join("\n")
}
