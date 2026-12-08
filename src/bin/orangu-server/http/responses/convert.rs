//! A Responses request's input, tools and options in the shape of a Messages
//! request, which then runs as `/v1/messages` does.

use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

/// A Responses `input` as Anthropic messages, and the text of its `system`
/// and `developer` messages, which Messages carries in `system`.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Conversation {
    pub(super) system: Vec<String>,
    pub(super) messages: Vec<Value>,
}

impl Conversation {
    /// Adds `block` to the last message when it has `role`, else starts one:
    /// a reply's text and its calls are one assistant turn, and the results
    /// of several calls one user turn.
    fn push(&mut self, role: &str, block: Value) {
        if let Some(last) = self.messages.last_mut()
            && last["role"] == role
            && let Some(content) = last["content"].as_array_mut()
        {
            content.push(block);
            return;
        }
        self.messages
            .push(json!({"role": role, "content": [block]}));
    }
}

/// `input`: a string, which is one user message, or a list of items.
pub(super) fn conversation(input: &Value) -> Result<Conversation, String> {
    let mut out = Conversation::default();
    match input {
        Value::Null => {}
        Value::String(text) => out.push("user", json!({"type": "text", "text": text})),
        Value::Array(items) => {
            for item in items {
                add_item(&mut out, item)?;
            }
        }
        _ => return Err("`input` must be a string or a list of items".into()),
    }
    Ok(out)
}

fn str_of<'a>(value: &'a Value, key: &str) -> Option<&'a str> {
    value.get(key).and_then(Value::as_str)
}

fn add_item(out: &mut Conversation, item: &Value) -> Result<(), String> {
    // An item with a role and no type is a message.
    let kind = str_of(item, "type").unwrap_or(if item.get("role").is_some() {
        "message"
    } else {
        ""
    });
    match kind {
        "message" => add_message(out, item),
        "function_call" | "custom_tool_call" => {
            let call_id = str_of(item, "call_id").ok_or("a call item needs a `call_id`")?;
            let name = str_of(item, "name").ok_or("a call item needs a `name`")?;
            let input = if kind == "custom_tool_call" {
                json!({"input": str_of(item, "input").unwrap_or_default()})
            } else {
                serde_json::from_str(str_of(item, "arguments").unwrap_or("{}"))
                    .unwrap_or_else(|_| json!({}))
            };
            out.push(
                "assistant",
                json!({"type": "tool_use", "id": call_id, "name": name, "input": input}),
            );
            Ok(())
        }
        "function_call_output" | "custom_tool_call_output" => {
            let call_id = str_of(item, "call_id").ok_or("a call output item needs a `call_id`")?;
            let content = match item.get("output") {
                Some(Value::Array(parts)) => Value::Array(
                    parts
                        .iter()
                        .map(content_block)
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                Some(Value::String(text)) => json!(text),
                Some(other) => json!(other.to_string()),
                None => json!(""),
            };
            out.push(
                "user",
                json!({"type": "tool_result", "tool_use_id": call_id, "content": content}),
            );
            Ok(())
        }
        "mcp_call" => {
            let id = str_of(item, "id").unwrap_or_default();
            let input: Value = serde_json::from_str(str_of(item, "arguments").unwrap_or("{}"))
                .unwrap_or_else(|_| json!({}));
            let error = str_of(item, "error");
            let text = error.or(str_of(item, "output")).unwrap_or_default();
            out.push(
                "assistant",
                json!({"type": "mcp_tool_use", "id": id, "name": str_of(item, "name"),
                       "server_name": str_of(item, "server_label"), "input": input}),
            );
            out.push(
                "assistant",
                json!({"type": "mcp_tool_result", "tool_use_id": id, "is_error": error.is_some(),
                       "content": [{"type": "text", "text": text}]}),
            );
            Ok(())
        }
        // Reasoning is not handed back to a template, and a search's results
        // are not carried by its item.
        "reasoning"
        | "web_search_call"
        | "mcp_list_tools"
        | "mcp_approval_request"
        | "mcp_approval_response" => Ok(()),
        "item_reference" => {
            Err("`item_reference` input items are not supported: send the item itself".into())
        }
        "" => Err("an input item needs a `type`".into()),
        other => Err(format!("input items of type `{other}` are not supported")),
    }
}

fn add_message(out: &mut Conversation, item: &Value) -> Result<(), String> {
    let role = str_of(item, "role").ok_or("a message item needs a `role`")?;
    let blocks: Vec<Value> = match item.get("content") {
        Some(Value::String(text)) => vec![json!({"type": "text", "text": text})],
        Some(Value::Array(parts)) => parts.iter().map(content_block).collect::<Result<_, _>>()?,
        _ => Vec::new(),
    };
    match role {
        "system" | "developer" => {
            let text: Vec<&str> = blocks.iter().filter_map(|b| str_of(b, "text")).collect();
            if blocks.len() != text.len() {
                return Err(format!("a {role} message carries only text"));
            }
            out.system.push(text.join("\n"));
        }
        "user" | "assistant" => {
            for block in blocks {
                out.push(role, block);
            }
        }
        other => {
            return Err(format!(
                "message role `{other}` is not one of user, assistant, system, developer"
            ));
        }
    }
    Ok(())
}

/// One content part as an Anthropic content block.
fn content_block(part: &Value) -> Result<Value, String> {
    match str_of(part, "type").unwrap_or_default() {
        "input_text" | "output_text" | "text" => Ok(json!({
            "type": "text",
            "text": str_of(part, "text").unwrap_or_default(),
        })),
        "refusal" => {
            Ok(json!({"type": "text", "text": str_of(part, "refusal").unwrap_or_default()}))
        }
        "input_image" => match str_of(part, "image_url") {
            Some(url) => Ok(json!({"type": "image", "source": {"type": "url", "url": url}})),
            None => Err(
                "an input_image needs an `image_url` (an http(s) or data: URL); \
                         file_id is not supported"
                    .into(),
            ),
        },
        "input_file" => {
            let data = str_of(part, "file_data")
                .and_then(|d| d.strip_prefix("data:application/pdf;base64,"))
                .ok_or("an input_file needs `file_data` as a data:application/pdf;base64 URL")?;
            let mut block = json!({"type": "document",
                                   "source": {"type": "base64", "media_type": "application/pdf", "data": data}});
            if let Some(name) = str_of(part, "filename") {
                block["title"] = json!(name);
            }
            Ok(block)
        }
        other => Err(format!("content parts of type `{other}` are not supported")),
    }
}

/// The tools of a Responses request as Messages declares them.
#[derive(Debug, Default)]
pub(super) struct Tools {
    pub(super) tools: Vec<Value>,
    pub(super) mcp_servers: Vec<Value>,
    /// The names of `custom` tools, whose calls carry one string.
    pub(super) custom: HashSet<String>,
    /// The namespace of each function tool declared inside a `namespace`
    /// tool, by name: its calls carry it.
    pub(super) namespaces: HashMap<String, String>,
}

fn function_tool(tool: &Value) -> Result<Value, String> {
    let name = str_of(tool, "name").ok_or("a function tool needs a `name`")?;
    let mut t = json!({
        "name": name,
        "input_schema": tool.get("parameters").cloned().unwrap_or_else(|| json!({"type": "object"})),
    });
    if let Some(d) = tool.get("description") {
        t["description"] = d.clone();
    }
    if tool.get("strict").and_then(Value::as_bool) == Some(true) {
        t["strict"] = json!(true);
    }
    Ok(t)
}

/// `declared` as Messages' tools. Without a search backend (`search`) a
/// `web_search` tool is left out rather than refused: clients such as Codex
/// declare it on every request.
pub(super) fn tools(declared: &[Value], search: bool) -> Result<Tools, String> {
    let mut out = Tools::default();
    for tool in declared {
        match str_of(tool, "type").unwrap_or_default() {
            "function" => out.tools.push(function_tool(tool)?),
            "namespace" => {
                let namespace = str_of(tool, "name").ok_or("a namespace tool needs a `name`")?;
                for inner in tool
                    .get("tools")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if str_of(inner, "type") != Some("function") {
                        return Err(format!(
                            "the namespace `{namespace}` holds a tool that is not a function"
                        ));
                    }
                    let function = function_tool(inner)?;
                    out.namespaces.insert(
                        function["name"].as_str().unwrap_or_default().to_string(),
                        namespace.to_string(),
                    );
                    out.tools.push(function);
                }
            }
            "custom" => {
                let name = str_of(tool, "name").ok_or("a custom tool needs a `name`")?;
                let description = str_of(tool, "description").unwrap_or_default();
                out.tools.push(json!({
                    "name": name,
                    "description": format!("{description}\nPass the tool's whole input as the string `input`.").trim_start(),
                    "input_schema": {"type": "object", "required": ["input"],
                                     "properties": {"input": {"type": "string"}}},
                }));
                out.custom.insert(name.to_string());
            }
            "web_search"
            | "web_search_preview"
            | "web_search_2025_08_26"
            | "web_search_preview_2025_03_11" => {
                if search {
                    out.tools
                        .push(json!({"type": "web_search_20250305", "name": "web_search"}));
                }
            }
            "mcp" => {
                let label =
                    str_of(tool, "server_label").ok_or("an mcp tool needs a `server_label`")?;
                let url = str_of(tool, "server_url")
                    .ok_or("an mcp tool needs a `server_url`; connectors are not supported")?;
                if tool.get("require_approval").and_then(Value::as_str) != Some("never") {
                    return Err(format!(
                        "the mcp tool `{label}` needs \"require_approval\": \"never\": this server \
                         calls MCP tools without asking"
                    ));
                }
                let mut server = json!({"type": "url", "url": url, "name": label});
                if let Some(token) = str_of(tool, "authorization") {
                    server["authorization_token"] = json!(token);
                }
                let allowed = match tool.get("allowed_tools") {
                    Some(Value::Array(names)) => Some(Value::Array(names.clone())),
                    Some(filter) => filter.get("tool_names").cloned(),
                    None => None,
                };
                if let Some(allowed) = allowed {
                    server["tool_configuration"] = json!({"allowed_tools": allowed});
                }
                out.mcp_servers.push(server);
            }
            other => {
                return Err(format!(
                    "tools of type `{other}` are not supported here: declare a function tool"
                ));
            }
        }
    }
    Ok(out)
}

/// `tool_choice` and `parallel_tool_calls` as Messages' `tool_choice`.
pub(super) fn tool_choice(
    choice: Option<&Value>,
    parallel: Option<bool>,
) -> Result<Option<Value>, String> {
    let mut out = match choice {
        None => None,
        Some(Value::String(mode)) => Some(match mode.as_str() {
            "auto" => json!({"type": "auto"}),
            "none" => json!({"type": "none"}),
            "required" => json!({"type": "any"}),
            other => {
                return Err(format!(
                    "tool_choice `{other}` is not one of auto, none, required"
                ));
            }
        }),
        Some(named) => match (str_of(named, "type"), str_of(named, "name")) {
            (Some("function" | "custom"), Some(name)) => {
                Some(json!({"type": "tool", "name": name}))
            }
            (Some(kind), _) if kind.starts_with("web_search") => {
                Some(json!({"type": "tool", "name": "web_search"}))
            }
            (Some(kind), _) => {
                return Err(format!("tool_choice of type `{kind}` is not supported"));
            }
            (None, _) => return Err("tool_choice names no tool".into()),
        },
    };
    if parallel == Some(false) {
        let choice = out.get_or_insert_with(|| json!({"type": "auto"}));
        if choice["type"] != "none" {
            choice["disable_parallel_tool_use"] = json!(true);
        }
    }
    Ok(out)
}

/// `reasoning.effort` as Messages' `thinking` and `output_config.effort`.
pub(super) fn reasoning(
    reasoning: Option<&Value>,
) -> Result<(Option<Value>, Option<&'static str>), String> {
    let Some(effort) = reasoning
        .and_then(|r| r.get("effort"))
        .filter(|e| !e.is_null())
    else {
        return Ok((None, None));
    };
    match effort.as_str().unwrap_or_default() {
        "none" => Ok((Some(json!({"type": "disabled"})), None)),
        "minimal" | "low" => Ok((None, Some("low"))),
        "medium" => Ok((None, Some("medium"))),
        "high" => Ok((None, Some("high"))),
        // Codex offers efforts past `xhigh`.
        "xhigh" | "max" | "ultra" => Ok((None, Some("xhigh"))),
        other => Err(format!(
            "reasoning.effort `{other}` is not one of none, minimal, low, medium, high, xhigh, \
             max, ultra"
        )),
    }
}

/// `text.format` as Messages' `output_config.format`: `None` for plain text.
pub(super) fn format(text: Option<&Value>) -> Result<Option<Value>, String> {
    let Some(format) = text.and_then(|t| t.get("format")).filter(|f| !f.is_null()) else {
        return Ok(None);
    };
    match str_of(format, "type") {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(
            json!({"type": "json_schema", "schema": {"type": "object"}}),
        )),
        Some("json_schema") => {
            let schema = format
                .get("schema")
                .ok_or("a json_schema text format needs a `schema`")?;
            Ok(Some(json!({"type": "json_schema", "schema": schema})))
        }
        _ => Err("text.format type must be text, json_object or json_schema".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_string_input_is_one_user_message() {
        let c = conversation(&json!("hi")).unwrap();
        assert_eq!(
            c.messages,
            vec![json!({"role": "user", "content": [{"type": "text", "text": "hi"}]})]
        );
    }

    #[test]
    fn developer_messages_become_system_text() {
        let c = conversation(&json!([
            {"role": "developer", "content": "be brief"},
            {"type": "message", "role": "system", "content": [{"type": "input_text", "text": "no lies"}]},
            {"role": "user", "content": [{"type": "input_text", "text": "q"},
                                        {"type": "input_image", "image_url": "data:image/png;base64,AA"}]},
        ]))
        .unwrap();
        assert_eq!(c.system, vec!["be brief", "no lies"]);
        assert_eq!(c.messages.len(), 1);
        assert_eq!(
            c.messages[0]["content"][1]["source"]["url"],
            "data:image/png;base64,AA"
        );
    }

    #[test]
    fn calls_and_their_outputs_pair_up_by_call_id() {
        let c = conversation(&json!([
            {"role": "user", "content": "weather?"},
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "checking"}]},
            {"type": "function_call", "call_id": "c1", "name": "get", "arguments": "{\"city\":\"Oslo\"}"},
            {"type": "function_call", "call_id": "c2", "name": "get", "arguments": "{\"city\":\"Rome\"}"},
            {"type": "function_call_output", "call_id": "c1", "output": "cold"},
            {"type": "function_call_output", "call_id": "c2", "output": "warm"},
        ]))
        .unwrap();
        assert_eq!(c.messages.len(), 3);
        let assistant = &c.messages[1]["content"];
        assert_eq!(assistant[0]["text"], "checking");
        assert_eq!(assistant[1]["id"], "c1");
        assert_eq!(assistant[2]["input"]["city"], "Rome");
        let results = &c.messages[2]["content"];
        assert_eq!(
            results[0],
            json!({"type": "tool_result", "tool_use_id": "c1", "content": "cold"})
        );
        assert_eq!(results[1]["tool_use_id"], "c2");
    }

    #[test]
    fn a_custom_call_carries_its_input_as_one_string() {
        let c = conversation(&json!([
            {"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": "*** Begin"},
            {"type": "custom_tool_call_output", "call_id": "c", "output": "done"},
        ]))
        .unwrap();
        assert_eq!(
            c.messages[0]["content"][0]["input"],
            json!({"input": "*** Begin"})
        );
        assert_eq!(c.messages[1]["content"][0]["tool_use_id"], "c");
    }

    #[test]
    fn unsupported_items_are_refused() {
        assert!(conversation(&json!([{"type": "item_reference", "id": "x"}])).is_err());
        assert!(conversation(&json!([{"type": "local_shell_call"}])).is_err());
        assert!(
            conversation(
                &json!([{"role": "user", "content": [{"type": "input_image", "file_id": "f"}]}])
            )
            .is_err()
        );
    }

    #[test]
    fn tools_map_or_are_refused() {
        let declared = [
            json!({"type": "function", "name": "f", "parameters": {"type": "object"}, "strict": true}),
            json!({"type": "custom", "name": "apply_patch"}),
            json!({"type": "web_search"}),
            json!({"type": "namespace", "name": "agents", "tools": [
                {"type": "function", "name": "spawn", "parameters": {"type": "object"}}]}),
        ];
        let t = tools(&declared, true).unwrap();
        assert_eq!(t.tools[0]["input_schema"], json!({"type": "object"}));
        assert_eq!(t.tools[0]["strict"], true);
        assert!(t.custom.contains("apply_patch"));
        assert_eq!(t.tools[2]["name"], "web_search");
        assert_eq!(t.tools[3]["name"], "spawn");
        assert_eq!(t.namespaces["spawn"], "agents");
        // Without a search backend the search tool is left out.
        let t = tools(&declared, false).unwrap();
        assert_eq!(t.tools.len(), 3);
        assert!(tools(&[json!({"type": "file_search"})], true).is_err());
        assert!(
            tools(
                &[json!({"type": "mcp", "server_label": "m", "server_url": "http://x"})],
                true
            )
            .is_err()
        );
        let mcp = tools(
            &[
                json!({"type": "mcp", "server_label": "m", "server_url": "http://x",
                     "require_approval": "never", "allowed_tools": ["a"]}),
            ],
            true,
        )
        .unwrap();
        assert_eq!(
            mcp.mcp_servers[0]["tool_configuration"]["allowed_tools"],
            json!(["a"])
        );
    }

    #[test]
    fn tool_choice_maps() {
        assert_eq!(
            tool_choice(Some(&json!("required")), None).unwrap(),
            Some(json!({"type": "any"}))
        );
        assert_eq!(
            tool_choice(Some(&json!({"type": "function", "name": "f"})), Some(false)).unwrap(),
            Some(json!({"type": "tool", "name": "f", "disable_parallel_tool_use": true}))
        );
        assert_eq!(
            tool_choice(None, Some(false)).unwrap(),
            Some(json!({"type": "auto", "disable_parallel_tool_use": true}))
        );
        assert_eq!(tool_choice(None, Some(true)).unwrap(), None);
    }

    #[test]
    fn reasoning_and_format_map() {
        assert_eq!(
            reasoning(Some(&json!({"effort": "none"}))).unwrap(),
            (Some(json!({"type": "disabled"})), None)
        );
        assert_eq!(
            reasoning(Some(&json!({"effort": "minimal"}))).unwrap(),
            (None, Some("low"))
        );
        assert_eq!(
            reasoning(Some(&json!({"effort": "ultra"}))).unwrap(),
            (None, Some("xhigh"))
        );
        assert!(reasoning(Some(&json!({"effort": "huge"}))).is_err());
        assert_eq!(
            format(Some(&json!({"format": {"type": "text"}}))).unwrap(),
            None
        );
        assert_eq!(
            format(Some(&json!({"format": {"type": "json_schema", "name": "x", "schema": {"type": "array"}}})))
                .unwrap(),
            Some(json!({"type": "json_schema", "schema": {"type": "array"}}))
        );
    }
}
