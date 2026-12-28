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

//! The `mcp` data source: a search tool of an MCP server.
//!
//! The tool is given the search text and answers in one of two forms: a list
//! of results, each with its own source, title and text, or plain text, one
//! passage a part.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use rmcp::model::{CallToolResult, JsonObject};
use serde_json::{Value, json};
use tokio::sync::Mutex;

use super::{BoxFuture, DataSource, Passage, Query};
use crate::mcp_http::{CallError, McpHttp};

/// How long connecting and each call may take: less than a request waits
/// for a source, so a connection that hangs is given up here and replaced.
const TIMEOUT: Duration = Duration::from_secs(8);

/// The bytes of one passage's text that are kept.
const MAX_PASSAGE_BYTES: usize = 64 * 1024;

/// Which tool is called, where, and how.
pub struct Call {
    /// The server's section, for errors.
    pub server: String,
    pub endpoint: String,
    pub token: Option<String>,
    pub tool: String,
    pub argument: String,
    pub limit_argument: Option<String>,
}

pub struct Mcp {
    call: Call,
    connection: Mutex<Option<Arc<McpHttp>>>,
}

impl Mcp {
    pub fn new(call: Call) -> Self {
        Self {
            call,
            connection: Mutex::default(),
        }
    }

    async fn connect(&self) -> Result<McpHttp> {
        let Call {
            server,
            endpoint,
            token,
            ..
        } = &self.call;
        McpHttp::connect(server, endpoint, token.as_deref(), TIMEOUT)
            .await
            .map_err(|err| anyhow!(err))
    }

    /// The kept connection, and whether it was there already.
    async fn connection(&self) -> Result<(Arc<McpHttp>, bool)> {
        let mut kept = self.connection.lock().await;
        if let Some(connection) = &*kept {
            return Ok((connection.clone(), true));
        }
        let connection = Arc::new(self.connect().await?);
        *kept = Some(connection.clone());
        Ok((connection, false))
    }

    async fn discard(&self, broken: &Arc<McpHttp>) {
        let mut kept = self.connection.lock().await;
        if kept.as_ref().is_some_and(|c| Arc::ptr_eq(c, broken)) {
            *kept = None;
        }
    }

    async fn ask(&self, query: &Query) -> Result<Vec<Passage>> {
        let mut arguments = JsonObject::new();
        arguments.insert(self.call.argument.clone(), json!(query.text));
        if let Some(limit) = &self.call.limit_argument {
            arguments.insert(limit.clone(), json!(query.limit));
        }
        loop {
            let (connection, kept) = self.connection().await?;
            // What the server says of a failure may quote the search text,
            // so none of it is passed on.
            let result = match connection.call(&self.call.tool, arguments.clone()).await {
                Ok(result) => result,
                Err(CallError::Refused(_)) => bail!("the tool refused the call"),
                Err(CallError::TimedOut) => {
                    self.discard(&connection).await;
                    bail!("the tool did not answer in {TIMEOUT:?}");
                }
                Err(CallError::Broken(_)) => {
                    self.discard(&connection).await;
                    // The server may have restarted since the last request.
                    if kept {
                        continue;
                    }
                    bail!("the connection failed");
                }
            };
            if result.is_error == Some(true) {
                bail!("the tool answered with an error");
            }
            let mut passages = passages(&result, &self.call);
            passages.truncate(query.limit);
            return Ok(passages);
        }
    }
}

impl DataSource for Mcp {
    /// Looks the tool and its arguments up. It is not called, and the
    /// connection is not kept: this runs before the server's own runtime.
    fn check(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            let Call {
                server,
                tool,
                argument,
                limit_argument,
                ..
            } = &self.call;
            let connection = self.connect().await?;
            let tools = connection.tools(server).await.map_err(|err| anyhow!(err))?;
            let Some(found) = tools.iter().find(|t| t.name == tool.as_str()) else {
                let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
                bail!(
                    "MCP server '{server}' has no tool '{tool}' (it has: {})",
                    names.join(", ")
                );
            };
            let given: Vec<&str> = [Some(argument), limit_argument.as_ref()]
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            let schema = &found.input_schema;
            if let Some(known) = schema.get("properties").and_then(Value::as_object)
                && let Some(unknown) = given.iter().find(|name| !known.contains_key(**name))
            {
                let names: Vec<&str> = known.keys().map(String::as_str).collect();
                bail!(
                    "the tool '{tool}' has no argument '{unknown}' (it has: {})",
                    names.join(", ")
                );
            }
            let missing = schema
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .find(|name| !given.contains(name));
            if let Some(missing) = missing {
                bail!("the tool '{tool}' needs the argument '{missing}', which nothing here sets");
            }
            let read_only = found.annotations.as_ref().and_then(|a| a.read_only_hint);
            if read_only == Some(false) {
                log::warn!(
                    "data source mcp: the tool '{tool}' of '{server}' says it changes things, and \
                     is called for every question"
                );
            }
            Ok(())
        })
    }

    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>> {
        Box::pin(self.ask(query))
    }
}

/// What a tool's result holds, best first as it stands there.
fn passages(result: &CallToolResult, call: &Call) -> Vec<Passage> {
    let value = serde_json::to_value(result).unwrap_or_default();
    let origin = format!("{}/{}", call.server, call.tool);
    let mut out = Vec::new();
    if let Some(listed) = value.get("structuredContent").and_then(results) {
        out.extend(listed.iter().filter_map(|r| of_result(r, &origin)));
        if !out.is_empty() {
            return out;
        }
    }
    for part in value["content"].as_array().into_iter().flatten() {
        // An embedded file names itself.
        let resource = &part["resource"];
        let (text, source) = match part["text"].as_str() {
            Some(text) => (text, origin.as_str()),
            None => match resource["text"].as_str() {
                Some(text) => (text, resource["uri"].as_str().unwrap_or(&origin)),
                None => continue,
            },
        };
        let json = serde_json::from_str::<Value>(text).ok();
        if let Some(listed) = json.as_ref().and_then(results) {
            let before = out.len();
            out.extend(listed.iter().filter_map(|r| of_result(r, source)));
            if listed.is_empty() || out.len() > before {
                continue;
            }
        }
        out.extend(passage(source, None, text));
    }
    out
}

/// The list of results `value` is or has.
fn results(value: &Value) -> Option<&Vec<Value>> {
    let list = value.as_array().or_else(|| {
        ["results", "passages", "documents", "items", "result"]
            .iter()
            .find_map(|key| value.get(key)?.as_array())
    })?;
    list.iter().all(Value::is_object).then_some(list)
}

fn of_result(result: &Value, origin: &str) -> Option<Passage> {
    let first = |keys: &[&str]| {
        keys.iter().find_map(|key| {
            result
                .get(key)?
                .as_str()
                .filter(|text| !text.trim().is_empty())
        })
    };
    let text = first(&["text", "body", "content", "snippet"])?;
    let source = first(&["source", "url", "uri", "path", "id"])
        .map(Cow::Borrowed)
        .or_else(|| {
            result["id"]
                .as_number()
                .map(|id| Cow::Owned(id.to_string()))
        })
        .unwrap_or(Cow::Borrowed(origin));
    passage(&source, first(&["title", "name"]), text)
}

fn passage(source: &str, title: Option<&str>, text: &str) -> Option<Passage> {
    let text = text[..text.floor_char_boundary(MAX_PASSAGE_BYTES)].trim();
    (!text.is_empty()).then(|| Passage {
        source: source.to_string(),
        title: title.map(str::to_string),
        text: text.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{McpFake, serve_mcp_fake};

    #[test]
    fn empty_fields_do_not_hide_later_values() {
        let result = json!({
            "text": "", "body": "valid content", "source": "  ",
            "url": "https://example.com", "title": "", "name": "Document"
        });
        let passage = of_result(&result, "docs/find").unwrap();
        assert_eq!(passage.text, "valid content");
        assert_eq!(passage.source, "https://example.com");
        assert_eq!(passage.title.as_deref(), Some("Document"));
        assert!(of_result(&json!({"text": "  ", "body": ""}), "docs/find").is_none());
    }

    fn schema() -> Value {
        json!({"type": "object", "required": ["query"],
               "properties": {"query": {"type": "string"}, "top": {"type": "integer"}}})
    }

    fn source(endpoint: &str) -> Mcp {
        Mcp::new(Call {
            server: "docs".into(),
            endpoint: endpoint.into(),
            token: Some("t0ken".into()),
            tool: "find".into(),
            argument: "query".into(),
            limit_argument: Some("top".into()),
        })
    }

    fn query() -> Query {
        Query {
            text: "secretword".into(),
            limit: 2,
        }
    }

    #[tokio::test]
    async fn a_tools_results_are_passages() {
        let listed = json!({"results": [
            {"url": "https://a", "title": "A", "text": "one"},
            {"url": "https://b", "title": "B"},
            {"id": "c", "snippet": "three"},
            {"id": "d", "snippet": "four"},
        ]});
        let fake = McpFake::new("find", schema(), move |arguments| {
            assert_eq!(*arguments, json!({"query": "secretword", "top": 2}));
            json!({"content": [{"type": "text", "text": listed.to_string()}]})
        });
        let source = source(&serve_mcp_fake(fake.clone()).await);
        source.check().await.unwrap();
        assert_eq!(fake.calls(), 0);
        let found = source.retrieve(&query()).await.unwrap();
        let expected = [("https://a", Some("A"), "one"), ("c", None, "three")];
        let found: Vec<_> = found
            .iter()
            .map(|p| (p.source.as_str(), p.title.as_deref(), p.text.as_str()))
            .collect();
        assert_eq!(found, expected);
        assert_eq!(fake.token(), "Bearer t0ken");
    }

    #[tokio::test]
    async fn a_structured_result_list_keeps_sources_and_titles() {
        let listed = json!([
            {"url": "https://example.com/a", "id": 41, "title": "A", "body": "one"},
            {"id": 42, "body": "two"},
        ]);
        let fake = McpFake::new("find", schema(), move |_| {
            json!({
                "structuredContent": {"result": listed},
                "content": listed.as_array().unwrap().iter().map(|entry| {
                    json!({"type": "text", "text": entry.to_string()})
                }).collect::<Vec<_>>()
            })
        });
        let source = source(&serve_mcp_fake(fake).await);
        let found = source
            .retrieve(&Query {
                limit: 4,
                ..query()
            })
            .await
            .unwrap();
        let found: Vec<_> = found
            .iter()
            .map(|p| (p.source.as_str(), p.title.as_deref(), p.text.as_str()))
            .collect();
        assert_eq!(
            found,
            [
                ("https://example.com/a", Some("A"), "one"),
                ("42", None, "two")
            ]
        );
    }

    #[test]
    fn result_wrappers_still_require_a_list_of_objects() {
        let call = source("").call;
        for wrapped in [json!("text"), json!([1, 2]), json!([{"body": "one"}, 2])] {
            let text = json!({"result": wrapped}).to_string();
            let response = serde_json::from_value(json!({
                "structuredContent": {"result": wrapped},
                "content": [{"type": "text", "text": text}]
            }))
            .unwrap();
            let found = passages(&response, &call);
            assert_eq!(found.len(), 1);
            assert_eq!(found[0].source, "docs/find");
            assert_eq!(found[0].text, text);
        }
    }

    #[test]
    fn an_unusable_structured_list_falls_back_to_content() {
        let call = source("").call;
        let listed = json!({"result": [{"id": 42, "answer": "one"}, {"body": " "}]});
        let text = listed.to_string();
        let response = serde_json::from_value(json!({
            "structuredContent": listed,
            "content": [
                {"type": "text", "text": "fallback"},
                {"type": "text", "text": text},
            ],
        }))
        .unwrap();

        let found = passages(&response, &call);
        let found: Vec<_> = found
            .iter()
            .map(|p| (p.source.as_str(), p.text.as_str()))
            .collect();
        assert_eq!(found, [("docs/find", "fallback"), ("docs/find", &text)]);
    }

    #[test]
    fn text_and_embedded_files_are_passages_too() {
        let call = source("").call;
        let read = |result: Value| passages(&serde_json::from_value(result).unwrap(), &call);
        let parts = read(json!({"content": [
            {"type": "text", "text": "plain"},
            {"type": "text", "text": " "},
            {"type": "text", "text": "{\"answer\": 42}"},
            {"type": "resource", "resource": {"uri": "file:///x", "text": "embedded"}},
        ]}));
        let found: Vec<_> = parts
            .iter()
            .map(|p| (p.source.as_str(), p.text.as_str()))
            .collect();
        assert_eq!(
            found,
            [
                ("docs/find", "plain"),
                ("docs/find", "{\"answer\": 42}"),
                ("file:///x", "embedded")
            ]
        );
        // The structured form is not repeated by the text beside it.
        let both = read(json!({
            "structuredContent": {"items": [{"path": "p", "content": "once"}]},
            "content": [{"type": "text", "text": "once"}]
        }));
        assert_eq!(both.len(), 1);
        assert_eq!(both[0].source, "p");
        assert!(read(json!({"content": [{"type": "text", "text": "[]"}]})).is_empty());
    }

    #[tokio::test]
    async fn what_the_tool_cannot_be_given_is_refused_at_startup() {
        let fake = McpFake::new("find", schema(), |_| json!({"content": []}));
        let endpoint = serve_mcp_fake(fake).await;
        let refused = async |change: fn(&mut Call)| {
            let mut source = source(&endpoint);
            change(&mut source.call);
            source.check().await.unwrap_err().to_string()
        };
        let tool = refused(|c| c.tool = "search".into()).await;
        assert!(tool.contains("no tool 'search' (it has: find)"), "{tool}");
        let argument = refused(|c| c.argument = "q".into()).await;
        assert!(argument.contains("no argument 'q'"), "{argument}");
        let missing = refused(|c| {
            c.argument = "top".into();
            c.limit_argument = None;
        })
        .await;
        assert!(missing.contains("needs the argument 'query'"), "{missing}");
    }

    #[tokio::test]
    async fn a_failure_does_not_quote_the_search_text() {
        let fake = McpFake::new("find", schema(), |arguments| {
            json!({"isError": true, "content": [{"type": "text",
                   "text": format!("cannot search for {arguments}")}]})
        });
        let source = source(&serve_mcp_fake(fake).await);
        let error = format!("{:#}", source.retrieve(&query()).await.unwrap_err());
        assert!(error.contains("answered with an error"), "{error}");
        assert!(!error.contains("secretword"), "{error}");
    }

    #[tokio::test]
    async fn a_connection_that_broke_is_replaced() {
        let answer = |_: &Value| json!({"content": [{"type": "text", "text": "found"}]});
        let fake = McpFake::new("find", schema(), answer);
        let source = source(&serve_mcp_fake(fake.clone()).await);
        assert_eq!(source.retrieve(&query()).await.unwrap().len(), 1);
        fake.break_next_call();
        assert_eq!(source.retrieve(&query()).await.unwrap().len(), 1);
        assert_eq!(fake.calls(), 2);
    }
}
