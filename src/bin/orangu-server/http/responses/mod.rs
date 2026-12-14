//! OpenAI's Responses API: `POST /v1/responses`, and the stored responses a
//! later request continues with `previous_response_id`.
//!
//! A request is translated into a `/v1/messages` request and run by that
//! module; the reply's pieces come back as Responses output items.
//!
//! On a workers channel a request may be served by another node than the one
//! the client asked. The record is then kept on the node asked, and a node
//! finds a response on any node of the channel (`peers`).

mod convert;
mod items;
pub mod peers;
mod store;

use super::AppState;
use super::anthropic::{self, MessagesRequest, Outcome, Piece};
use super::openai::{OpenAiBody, OpenAiRequest, unix_now, with_server_timing};
use axum::{
    Json,
    extract::{Path, Query, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response, sse::Event},
};
use items::{Items, Tidy};
use peers::{Deleted, Lookup};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use store::{Store, new_id};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponsesRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    input: Value,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    previous_response_id: Option<String>,
    #[serde(default = "stored_by_default")]
    store: bool,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    tools: Option<Vec<Value>>,
    #[serde(default)]
    tool_choice: Option<Value>,
    #[serde(default)]
    parallel_tool_calls: Option<bool>,
    #[serde(default)]
    max_output_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    /// `{"effort": …, "summary": …}`: only the effort changes anything.
    #[serde(default)]
    reasoning: Option<Value>,
    /// `{"format": …, "verbosity": …}`: only the format changes anything.
    #[serde(default)]
    text: Option<Value>,
    #[serde(default)]
    metadata: Option<Value>,
}

fn stored_by_default() -> bool {
    true
}

impl OpenAiRequest for ResponsesRequest {
    const ENDPOINT: &'static str = "/v1/responses";

    fn no_effect(key: &str, value: &Value) -> bool {
        match key {
            "user"
            | "service_tier"
            | "prompt_cache_key"
            | "prompt_cache_retention"
            | "safety_identifier"
            | "client_metadata"
            | "stream_options"
            | "include" => true,
            "truncation" => value == "disabled",
            "background" => value == false,
            _ => false,
        }
    }
}

/// OpenAI's error envelope.
fn error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    (
        status,
        Json(json!({"error": {"message": message.into(), "type": kind, "param": null, "code": null}})),
    )
        .into_response()
}

fn invalid(message: impl Into<String>) -> Response {
    error(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

fn not_found(id: &str) -> Response {
    error(
        StatusCode::NOT_FOUND,
        "invalid_request_error",
        format!("Response with id '{id}' not found."),
    )
}

/// What a client is told when a stored response was not found and some node
/// of the channel could not be asked: it may be there. `503`, so it asks
/// again, rather than `404`, so it does not drop the conversation.
fn unavailable() -> Response {
    let mut response = error(
        StatusCode::SERVICE_UNAVAILABLE,
        "api_error",
        "a stored response may be on a node of the channel that could not be asked; retry shortly",
    );
    response.headers_mut().insert(
        axum::http::header::RETRY_AFTER,
        axum::http::HeaderValue::from_static("1"),
    );
    response
}

/// An error from the Messages module, in OpenAI's envelope: its status and
/// headers (`Retry-After` on a full queue) kept.
async fn rewrap(response: Response) -> Response {
    let status = response.status();
    let headers = response.headers().clone();
    let body = anthropic::error_of(response).await;
    let mut wrapped = error(
        status,
        body["error"]["type"].as_str().unwrap_or("api_error"),
        body["error"]["message"].as_str().unwrap_or_default(),
    );
    for (name, value) in &headers {
        if name != axum::http::header::CONTENT_TYPE && name != axum::http::header::CONTENT_LENGTH {
            wrapped.headers_mut().insert(name, value.clone());
        }
    }
    wrapped
}

/// A request made ready, beside the Messages request to run: what the
/// stored record needs, and the response object as it starts.
struct Translated {
    custom: std::collections::HashSet<String>,
    namespaces: HashMap<String, String>,
    /// The conversation so far, this request's input included.
    conversation: convert::Conversation,
    input_items: Vec<Value>,
    response: Value,
}

fn translate(
    req: ResponsesRequest,
    history: Option<&Value>,
    state: &AppState,
) -> Result<(MessagesRequest, Translated), String> {
    let mut conversation = convert::Conversation::default();
    if let Some(record) = history {
        conversation.system = serde_json::from_value(record["system"].clone()).unwrap_or_default();
        conversation.messages =
            serde_json::from_value(record["messages"].clone()).unwrap_or_default();
    }
    let input = convert::conversation(&req.input)?;
    conversation.system.extend(input.system);
    conversation.messages.extend(input.messages);
    let tools = convert::tools(
        req.tools.as_deref().unwrap_or_default(),
        state.web_search != "off",
    )?;
    let choice = convert::tool_choice(req.tool_choice.as_ref(), req.parallel_tool_calls)?;
    let (thinking, effort) = convert::reasoning(req.reasoning.as_ref())?;
    let format = convert::format(req.text.as_ref())?;

    // `instructions` are this request's own: a later one does not inherit them.
    let system: Vec<&str> = req
        .instructions
        .as_deref()
        .into_iter()
        .chain(conversation.system.iter().map(String::as_str))
        .filter(|s| !s.is_empty())
        .collect();
    let mut body = json!({
        "messages": conversation.messages,
        "stream": req.stream,
    });
    let mut set = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            body[key] = value;
        }
    };
    set("model", req.model.clone().map(Value::from));
    set(
        "system",
        (!system.is_empty()).then(|| json!(system.join("\n\n"))),
    );
    set("max_tokens", req.max_output_tokens.map(Value::from));
    set("temperature", req.temperature.map(Value::from));
    set("top_p", req.top_p.map(Value::from));
    set(
        "tools",
        (!tools.tools.is_empty()).then(|| json!(tools.tools)),
    );
    set(
        "mcp_servers",
        (!tools.mcp_servers.is_empty()).then(|| json!(tools.mcp_servers)),
    );
    set("tool_choice", choice);
    set("thinking", thinking);
    let mut output_config = json!({});
    if let Some(effort) = effort {
        output_config["effort"] = json!(effort);
    }
    if let Some(format) = format {
        output_config["format"] = format;
    }
    set(
        "output_config",
        (output_config != json!({})).then_some(output_config),
    );
    let messages: MessagesRequest =
        serde_json::from_value(body).map_err(|err| format!("/v1/responses: {err}"))?;

    let input_items = match req.input {
        Value::String(text) => vec![json!({"type": "message", "role": "user",
                                           "content": [{"type": "input_text", "text": text}]})],
        Value::Array(items) => items,
        _ => Vec::new(),
    }
    .into_iter()
    .map(|mut item| {
        if item.get("id").is_none() {
            item["id"] = json!(new_id("item_"));
        }
        item
    })
    .collect();
    let response = json!({
        "id": new_id("resp_"),
        "object": "response",
        "created_at": unix_now(),
        "status": "in_progress",
        "error": null,
        "incomplete_details": null,
        "model": req.model.unwrap_or_else(|| state.model_label.clone()),
        "output": [],
        "instructions": req.instructions,
        "tools": req.tools.unwrap_or_default(),
        "tool_choice": req.tool_choice.unwrap_or(json!("auto")),
        "parallel_tool_calls": req.parallel_tool_calls.unwrap_or(true),
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_output_tokens": req.max_output_tokens,
        "previous_response_id": req.previous_response_id,
        "reasoning": req.reasoning.unwrap_or(json!({"effort": null, "summary": null})),
        "text": req.text.unwrap_or(json!({"format": {"type": "text"}})),
        "store": req.store,
        "metadata": req.metadata.unwrap_or(json!({})),
        "usage": null,
    });
    Ok((
        messages,
        Translated {
            custom: tools.custom,
            namespaces: tools.namespaces,
            conversation,
            input_items,
            response,
        },
    ))
}

/// The response as the reply left it.
fn finished(mut response: Value, items: &Items, outcome: &Outcome) -> Value {
    let (status, incomplete) = match outcome.stop_reason {
        // The reason is all some clients show, Codex among them.
        "max_tokens" => {
            let full = outcome.stats.as_ref().and_then(|s| s.context_full());
            let reason = full.unwrap_or_else(|| "max_output_tokens".to_string());
            ("incomplete", json!({"reason": reason}))
        }
        "pause_turn" => ("incomplete", json!({"reason": "max_tool_calls"})),
        _ => ("completed", Value::Null),
    };
    let usage = &outcome.usage;
    let count = |key: &str| usage[key].as_u64().unwrap_or(0);
    let cached = count("cache_read_input_tokens");
    let input = count("input_tokens") + cached;
    let output = count("output_tokens");
    response["status"] = json!(status);
    response["incomplete_details"] = incomplete;
    response["output"] = json!(items.output());
    response["output_text"] = json!(items.output_text());
    response["usage"] = json!({
        "input_tokens": input,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": output,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": input + output,
    });
    response
}

/// The node a routed request was asked of, when another node routed it here:
/// the record is kept there, where the client will ask for it.
fn home_of(headers: &HeaderMap) -> Option<String> {
    headers.get(super::FORWARDED_HEADER)?;
    headers
        .get(super::HOME_HEADER)?
        .to_str()
        .ok()
        .map(str::to_string)
}

/// Keeps a finished response, with the conversation it ends, for a later
/// `previous_response_id` and `GET`: on node `home` when a request was
/// routed from it, else here.
async fn save(
    state: &AppState,
    home: Option<&str>,
    translated: &Translated,
    response: &Value,
) -> Result<(), String> {
    let mut conversation = translated.conversation.messages.clone();
    conversation.extend(convert::conversation(&response["output"])?.messages);
    let id = response["id"].as_str().unwrap_or_default();
    let record = json!({
        "response": response,
        "input_items": translated.input_items,
        "system": translated.conversation.system,
        "messages": conversation,
    });
    if let Some(home) = home {
        match peers::send_home(state.api_key.as_deref(), home, id, &record).await {
            Ok(()) => return Ok(()),
            Err(why) => log::warn!(
                "orangu-server: responses: could not keep '{id}' where it was asked, keeping it \
                 here: {why}"
            ),
        }
    }
    Store::at(&state.api_data)
        .put(id, &record)
        .map_err(|err| format!("saving '{id}': {err}"))
}

enum Driven {
    Piece(Piece),
    Done(Outcome),
    Failed(Value),
}

pub async fn create(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    OpenAiBody(req): OpenAiBody<ResponsesRequest>,
) -> Response {
    let history = match &req.previous_response_id {
        Some(id) => match peers::find(&state, id).await {
            Lookup::Found(record) => Some(record),
            Lookup::Missing => return not_found(id),
            Lookup::Unavailable(_) => return unavailable(),
        },
        None => None,
    };
    let home = home_of(&headers);
    let stream = req.stream;
    let stored = req.store;
    let (messages, mut translated) = match translate(req, history.as_ref(), &state) {
        Ok(translated) => translated,
        Err(message) => return invalid(message),
    };
    let custom = std::mem::take(&mut translated.custom);
    let namespaces = std::mem::take(&mut translated.namespaces);
    let response = std::mem::take(&mut translated.response);
    let mut prepared = match anthropic::start(&state, &headers, messages).await {
        Ok(prepared) => prepared,
        Err(rejection) => return rewrap(*rejection).await,
    };

    if !stream {
        let tidy_state = state.clone();
        let tidy: Tidy =
            Box::new(move |t| tidy_state.engine.tokenizer.clean_up_tokenization_spaces(t));
        let mut items = Items::new(custom, Some(tidy)).namespaced(namespaces);
        let outcome = anthropic::drive(&state, &mut prepared, &mut |piece| {
            items.push(piece);
        })
        .await;
        let outcome = match outcome {
            Ok(outcome) => outcome,
            Err(rejection) => return rewrap(*rejection).await,
        };
        items.close();
        let response = finished(response, &items, &outcome);
        if stored && let Err(message) = save(&state, home.as_deref(), &translated, &response).await
        {
            return error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message);
        }
        return with_server_timing(Json(response).into_response(), outcome.stats.as_ref());
    }

    // As `/v1/messages` does: the reply is driven on a task of its own, and a
    // client that goes away drops the driver and the generation with it.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let driver_state = state.clone();
    tokio::spawn(async move {
        let pieces = tx.clone();
        let mut forward = |piece| {
            let _ = pieces.send(Driven::Piece(piece));
        };
        let driving = anthropic::drive(&driver_state, &mut prepared, &mut forward);
        let outcome = tokio::select! {
            outcome = driving => outcome,
            () = tx.closed() => return,
        };
        let _ = tx.send(match outcome {
            Ok(outcome) => Driven::Done(outcome),
            Err(response) => Driven::Failed(anthropic::error_of(*response).await),
        });
    });
    let stream = async_stream::stream! {
        let sse = |(name, data): items::Event| {
            Ok::<_, std::convert::Infallible>(Event::default().event(name).data(data.to_string()))
        };
        let mut items = Items::new(custom, None).namespaced(namespaces);
        let started = items.event("response.created", json!({"response": response}));
        yield sse(started);
        let progress = items.event("response.in_progress", json!({"response": response}));
        yield sse(progress);
        while let Some(driven) = rx.recv().await {
            match driven {
                Driven::Piece(piece) => {
                    for e in items.push(piece) {
                        yield sse(e);
                    }
                }
                Driven::Done(outcome) => {
                    for e in items.close() {
                        yield sse(e);
                    }
                    let done = finished(response.clone(), &items, &outcome);
                    if stored
                        && let Err(message) = save(&state, home.as_deref(), &translated, &done).await
                    {
                        eprintln!("orangu-server: [responses] {message}");
                    }
                    let kind = if done["status"] == "incomplete" {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    let last = items.event(kind, json!({"response": done}));
                    yield sse(last);
                    break;
                }
                Driven::Failed(failure) => {
                    for e in items.close() {
                        yield sse(e);
                    }
                    let message = failure["error"]["message"].as_str().unwrap_or("the reply failed").to_string();
                    let code = failure["error"]["type"].as_str().unwrap_or("api_error").to_string();
                    let e = items.event("error", json!({"code": code, "message": message, "param": null}));
                    yield sse(e);
                    let mut failed = response.clone();
                    failed["status"] = json!("failed");
                    failed["output"] = json!(items.output());
                    failed["error"] = json!({"code": code, "message": message});
                    let last = items.event("response.failed", json!({"response": failed}));
                    yield sse(last);
                    break;
                }
            }
        }
    };
    axum::response::sse::Sse::new(stream)
        .keep_alive(axum::response::sse::KeepAlive::default())
        .into_response()
}

pub async fn retrieve(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<HashMap<String, String>>,
) -> Response {
    if query.get("stream").is_some_and(|s| s == "true") {
        return invalid("streaming a stored response is not supported");
    }
    match peers::find(&state, &id).await {
        Lookup::Found(record) => Json(record["response"].clone()).into_response(),
        Lookup::Missing => not_found(&id),
        Lookup::Unavailable(_) => unavailable(),
    }
}

pub async fn delete(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    match peers::delete_everywhere(&state, &id).await {
        Deleted::Yes => {
            Json(json!({"id": id, "object": "response.deleted", "deleted": true})).into_response()
        }
        Deleted::No => not_found(&id),
        Deleted::Unavailable(_) => unavailable(),
    }
}

#[derive(Deserialize)]
pub struct ItemsQuery {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    order: Option<String>,
}

pub async fn input_items(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Query(query): Query<ItemsQuery>,
) -> Response {
    let record = match peers::find(&state, &id).await {
        Lookup::Found(record) => record,
        Lookup::Missing => return not_found(&id),
        Lookup::Unavailable(_) => return unavailable(),
    };
    let mut items = record["input_items"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    match query.order.as_deref() {
        None | Some("desc") => items.reverse(),
        Some("asc") => {}
        Some(other) => return invalid(format!("order `{other}` is not asc or desc")),
    }
    Json(list_page(
        items,
        query.after.as_deref(),
        query.limit.unwrap_or(20).clamp(1, 100),
    ))
    .into_response()
}

/// One page of `items`, after the item with id `after`.
fn list_page(items: Vec<Value>, after: Option<&str>, limit: usize) -> Value {
    let start = after
        .and_then(|after| items.iter().position(|i| i["id"] == after))
        .map_or(0, |at| at + 1);
    let end = (start + limit).min(items.len());
    let data = &items[start.min(end)..end];
    json!({
        "object": "list",
        "data": data,
        "first_id": data.first().map(|i| i["id"].clone()),
        "last_id": data.last().map(|i| i["id"].clone()),
        "has_more": end < items.len(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: Value) -> Result<ResponsesRequest, String> {
        let mut body = body;
        if let Some(fields) = body.as_object_mut() {
            fields.retain(|k, v| !ResponsesRequest::no_effect(k, v));
        }
        serde_json::from_value(body).map_err(|e| e.to_string())
    }

    #[test]
    fn fields_it_cannot_honour_are_refused() {
        assert!(parse(json!({"input": "hi", "include": ["reasoning.encrypted_content"],
                             "prompt_cache_key": "k", "truncation": "disabled", "background": false}))
        .is_ok());
        assert!(parse(json!({"input": "hi", "background": true})).is_err());
        assert!(parse(json!({"input": "hi", "conversation": "conv_1"})).is_err());
        assert!(parse(json!({"input": "hi", "truncation": "auto"})).is_err());
        assert!(parse(json!({"input": "hi", "prompt": {"id": "p"}})).is_err());
        assert!(parse(json!({"input": "hi", "store": false})).is_ok_and(|r| !r.store));
        assert!(parse(json!({"input": "hi"})).is_ok_and(|r| r.store));
    }

    #[test]
    fn the_finished_response_reports_usage_and_status() {
        let mut outcome = Outcome {
            stop_reason: "max_tokens",
            stop_sequence: None,
            usage: json!({"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 90}),
            stats: None,
        };
        let mut items = Items::new(Default::default(), None);
        items.push(Piece::Text("cut".into()));
        items.close();
        let done = finished(json!({"id": "resp_1"}), &items, &outcome);
        assert_eq!(done["status"], "incomplete");
        assert_eq!(done["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(done["usage"]["input_tokens"], 100);
        assert_eq!(done["usage"]["input_tokens_details"]["cached_tokens"], 90);
        assert_eq!(done["usage"]["total_tokens"], 105);
        assert_eq!(done["output_text"], "cut");

        let stats = crate::engine::generate::GenerateStats {
            prompt_tokens: 100,
            cached_tokens: 90,
            prompt_time: std::time::Duration::ZERO,
            generated_tokens: 5,
            generate_time: std::time::Duration::ZERO,
            dropped_tokens: 0,
            workers: Vec::new(),
            context_limit: Some(105),
        };
        let full = stats.context_full().unwrap();
        outcome.stats = Some(stats);
        let done = finished(json!({"id": "resp_1"}), &items, &outcome);
        assert_eq!(done["status"], "incomplete");
        assert_eq!(done["incomplete_details"]["reason"], full);
    }

    #[test]
    fn a_reply_joins_the_stored_conversation() {
        // What `save` keeps: the request's conversation, then the reply's
        // output items read back as Anthropic messages.
        let output = json!([
            {"type": "reasoning", "id": "rs_1", "summary": [], "content": []},
            {"type": "message", "id": "msg_1", "role": "assistant",
             "content": [{"type": "output_text", "text": "calling", "annotations": []}]},
            {"type": "function_call", "id": "fc_1", "call_id": "toolu_x_0", "name": "f", "arguments": "{}"},
        ]);
        let reply = convert::conversation(&output).unwrap();
        assert_eq!(reply.messages.len(), 1);
        assert_eq!(reply.messages[0]["role"], "assistant");
        assert_eq!(reply.messages[0]["content"][1]["id"], "toolu_x_0");
    }

    #[test]
    fn input_items_page() {
        let items: Vec<Value> = (0..5).map(|n| json!({"id": format!("i{n}")})).collect();
        let page = list_page(items.clone(), None, 2);
        assert_eq!(page["first_id"], "i0");
        assert_eq!(page["has_more"], true);
        let page = list_page(items, Some("i3"), 2);
        assert_eq!(page["data"], json!([{"id": "i4"}]));
        assert_eq!(page["has_more"], false);
    }
}
