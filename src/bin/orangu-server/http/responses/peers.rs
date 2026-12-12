//! Stored responses across the nodes of a workers channel. A request
//! routed to another node is stored on the node the client asked
//! ([`send_home`]); a response is found from any node ([`find`]), and
//! deleted on all of them ([`delete_everywhere`]). The endpoint the nodes
//! ask each other at works on the node's own store only, so a lookup never
//! goes round.

use super::store::{Store, valid_id};
use crate::http::AppState;
use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::{Value, json};
use std::{path::Path as FsPath, sync::Arc, time::Duration};
use tokio::task::JoinSet;

/// Where a node serves a stored response to the others of its channel.
pub const PATH: &str = "/v1/workers/responses";

/// The most a record handed to another node may hold. A record keeps the
/// turn's input twice and the whole conversation before it, so it outgrows
/// the request limit that a single turn is held to.
pub const RECORD_LIMIT: usize = crate::http::anthropic::batches::REQUEST_BODY_LIMIT;

fn client() -> &'static reqwest::Client {
    static CLIENT: std::sync::OnceLock<reqwest::Client> = std::sync::OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(30))
            .build()
            .unwrap_or_default()
    })
}

fn get_in(dir: &FsPath, id: &str) -> Response {
    match Store::at(dir).get(id) {
        Some(record) => Json(record).into_response(),
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

fn put_in(dir: &FsPath, id: &str, record: &Value) -> Response {
    if !valid_id(id) {
        return StatusCode::BAD_REQUEST.into_response();
    }
    match Store::at(dir).put(id, record) {
        Ok(()) => StatusCode::NO_CONTENT.into_response(),
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(json!({"error": err.to_string()})),
        )
            .into_response(),
    }
}

fn remove_in(dir: &FsPath, id: &str) -> Response {
    if Store::at(dir).delete(id) {
        StatusCode::NO_CONTENT.into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

/// `GET /v1/workers/responses/{id}`: the record, from this node's store.
pub async fn get(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    get_in(&state.api_data, &id)
}

/// `PUT /v1/workers/responses/{id}`: keeps a record another node served for
/// a client of this one.
pub async fn put(
    State(state): State<Arc<AppState>>,
    Path(id): Path<String>,
    Json(record): Json<Value>,
) -> Response {
    put_in(&state.api_data, &id, &record)
}

/// `DELETE /v1/workers/responses/{id}`: from this node's store.
pub async fn remove(State(state): State<Arc<AppState>>, Path(id): Path<String>) -> Response {
    remove_in(&state.api_data, &id)
}

/// Whether this node's own store holds response `id`.
pub fn held_here(dir: &FsPath, id: &str) -> bool {
    Store::at(dir).has(id)
}

fn url(base: &str, id: &str) -> String {
    format!("{base}{PATH}/{id}")
}

fn authorized(request: reqwest::RequestBuilder, key: Option<&str>) -> reqwest::RequestBuilder {
    match key {
        Some(key) => request.bearer_auth(key),
        None => request,
    }
}

/// What a search for a stored response came to.
#[derive(Debug, PartialEq)]
pub enum Lookup {
    Found(Value),
    /// No node holds it: every one asked said so.
    Missing,
    /// Not found, and these nodes could not be asked: it may be on one.
    Unavailable(Vec<String>),
}

/// The record of response `id`: this node's own, else the first any other
/// node of the channel answers with.
pub async fn find(state: &AppState, id: &str) -> Lookup {
    let peers = crate::workers::node::response_peers();
    find_in(&state.api_data, state.api_key.as_deref(), peers, id).await
}

async fn find_in(dir: &FsPath, key: Option<&str>, peers: Vec<String>, id: &str) -> Lookup {
    if let Some(record) = Store::at(dir).get(id) {
        return Lookup::Found(record);
    }
    if !valid_id(id) {
        return Lookup::Missing;
    }
    let mut asking = JoinSet::new();
    for base in peers {
        let request = authorized(client().get(url(&base, id)), key);
        asking.spawn(async move {
            let answer = request.send().await.map_err(|e| format!("{base}: {e}"))?;
            match answer.status() {
                StatusCode::OK => answer
                    .json::<Value>()
                    .await
                    .map(Some)
                    .map_err(|e| format!("{base}: {e}")),
                StatusCode::NOT_FOUND => Ok(None),
                other => Err(format!("{base} answered {other}")),
            }
        });
    }
    let mut failed = Vec::new();
    while let Some(done) = asking.join_next().await {
        match done {
            Ok(Ok(Some(record))) => return Lookup::Found(record),
            Ok(Ok(None)) => {}
            Ok(Err(why)) => failed.push(why),
            Err(why) => failed.push(why.to_string()),
        }
    }
    if failed.is_empty() {
        return Lookup::Missing;
    }
    log::warn!(
        "orangu-server: responses: '{id}' not found, and could not ask {}",
        failed.join("; ")
    );
    Lookup::Unavailable(failed)
}

/// Hands the record of response `id` to the node `home`, which the client
/// asked. `Err` when it cannot be reached or refuses, and the record stays
/// where it is.
pub async fn send_home(
    key: Option<&str>,
    home: &str,
    id: &str,
    record: &Value,
) -> Result<(), String> {
    let base = crate::workers::node::response_peer(home)
        .ok_or_else(|| format!("node {home} keeps no stored responses"))?;
    put_to(&base, key, id, record).await
}

async fn put_to(base: &str, key: Option<&str>, id: &str, record: &Value) -> Result<(), String> {
    let answer = authorized(client().put(url(base, id)).json(record), key)
        .send()
        .await
        .map_err(|e| format!("{base}: {e}"))?;
    if answer.status().is_success() {
        Ok(())
    } else {
        Err(format!("{base} answered {}", answer.status()))
    }
}

/// What deleting a stored response came to.
#[derive(Debug, PartialEq)]
pub enum Deleted {
    Yes,
    /// No node held it.
    No,
    /// These nodes could not be asked, so a copy may be left: deleting again
    /// finishes it.
    Unavailable(Vec<String>),
}

/// Deletes response `id` here and on every other node.
pub async fn delete_everywhere(state: &AppState, id: &str) -> Deleted {
    let peers = crate::workers::node::response_peers();
    delete_in(&state.api_data, state.api_key.as_deref(), peers, id).await
}

async fn delete_in(dir: &FsPath, key: Option<&str>, peers: Vec<String>, id: &str) -> Deleted {
    let mut found = Store::at(dir).delete(id);
    if !valid_id(id) {
        return if found { Deleted::Yes } else { Deleted::No };
    }
    let mut asking = JoinSet::new();
    for base in peers {
        let request = authorized(client().delete(url(&base, id)), key);
        asking.spawn(async move {
            let answer = request.send().await.map_err(|e| format!("{base}: {e}"))?;
            match answer.status() {
                status if status.is_success() => Ok(true),
                StatusCode::NOT_FOUND => Ok(false),
                other => Err(format!("{base} answered {other}")),
            }
        });
    }
    let mut failed = Vec::new();
    while let Some(done) = asking.join_next().await {
        match done {
            Ok(Ok(held)) => found |= held,
            Ok(Err(why)) => failed.push(why),
            Err(why) => failed.push(why.to_string()),
        }
    }
    if !failed.is_empty() {
        log::warn!(
            "orangu-server: responses: could not delete '{id}' on {}",
            failed.join("; ")
        );
        Deleted::Unavailable(failed)
    } else if found {
        Deleted::Yes
    } else {
        Deleted::No
    }
}

#[cfg(test)]
mod tests {
    use super::super::store::new_id;
    use super::*;
    use axum::{Router, routing::get as route_get};

    /// A node's endpoint over a real listener: its base URL and data folder.
    async fn node() -> (String, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(new_id("orangu-peers-"));
        let at = dir.clone();
        let router = Router::new().route(
            "/v1/workers/responses/{id}",
            route_get({
                let at = at.clone();
                move |Path(id): Path<String>| async move { get_in(&at, &id) }
            })
            .put({
                let at = at.clone();
                move |Path(id): Path<String>, Json(record): Json<Value>| async move {
                    put_in(&at, &id, &record)
                }
            })
            .delete(move |Path(id): Path<String>| async move { remove_in(&at, &id) })
            .layer(axum::extract::DefaultBodyLimit::max(RECORD_LIMIT)),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (base, dir)
    }

    fn mine() -> std::path::PathBuf {
        std::env::temp_dir().join(new_id("orangu-mine-"))
    }

    #[tokio::test]
    async fn a_record_goes_to_a_node_and_is_found_and_deleted_there() {
        let (base, theirs) = node().await;
        let me = mine();
        let id = new_id("resp_");
        let record = json!({"response": {"id": id}});
        put_to(&base, None, &id, &record).await.unwrap();
        assert!(Store::at(&theirs).get(&id).is_some());
        assert!(Store::at(&me).get(&id).is_none());
        let peers = vec![base.clone()];
        assert_eq!(
            find_in(&me, None, peers.clone(), &id).await,
            Lookup::Found(record.clone())
        );
        assert_eq!(delete_in(&me, None, peers.clone(), &id).await, Deleted::Yes);
        assert_eq!(
            find_in(&me, None, peers.clone(), &id).await,
            Lookup::Missing
        );
        assert_eq!(delete_in(&me, None, peers, &id).await, Deleted::No);
        let _ = std::fs::remove_dir_all(theirs);
    }

    #[tokio::test]
    async fn a_local_record_asks_nobody() {
        let me = mine();
        let id = new_id("resp_");
        let record = json!({"response": {"id": id}});
        assert!(!held_here(&me, &id));
        Store::at(&me).put(&id, &record).unwrap();
        assert!(held_here(&me, &id));
        assert!(!held_here(&me, "resp_../x"));
        let down = vec!["http://127.0.0.1:1".to_string()];
        assert_eq!(find_in(&me, None, down, &id).await, Lookup::Found(record));
        let _ = std::fs::remove_dir_all(me);
    }

    #[tokio::test]
    async fn a_bad_id_is_refused_and_never_asked_for() {
        let (base, theirs) = node().await;
        assert!(put_to(&base, None, "resp_..x", &json!({})).await.is_err());
        assert_eq!(
            find_in(&mine(), None, vec![base], "resp_..x").await,
            Lookup::Missing
        );
        let _ = std::fs::remove_dir_all(theirs);
    }

    /// A peer that cannot be reached does not hide another one's record.
    #[tokio::test]
    async fn an_unreachable_peer_does_not_hide_a_hit() {
        let (base, theirs) = node().await;
        let id = new_id("resp_");
        let record = json!({"response": {"id": id}});
        put_to(&base, None, &id, &record).await.unwrap();
        let down = "http://127.0.0.1:1".to_string();
        let peers = vec![down.clone(), base, down];
        assert_eq!(
            find_in(&mine(), None, peers, &id).await,
            Lookup::Found(record)
        );
        let _ = std::fs::remove_dir_all(theirs);
    }

    /// A peer that cannot be asked is not "not found": the lookup and the
    /// delete say so, so a client retries rather than gives up.
    #[tokio::test]
    async fn an_unreachable_peer_is_not_an_answer() {
        let (base, theirs) = node().await;
        let id = new_id("resp_");
        let down = "http://127.0.0.1:1".to_string();
        let peers = vec![base.clone(), down.clone()];
        assert!(matches!(
            find_in(&mine(), None, peers.clone(), &id).await,
            Lookup::Unavailable(failed) if failed.len() == 1
        ));
        assert!(matches!(
            delete_in(&mine(), None, peers, &id).await,
            Deleted::Unavailable(failed) if failed.len() == 1
        ));
        // Every peer answering that it has none is a plain miss.
        assert_eq!(
            find_in(&mine(), None, vec![base.clone()], &id).await,
            Lookup::Missing
        );
        assert_eq!(delete_in(&mine(), None, vec![base], &id).await, Deleted::No);
        let _ = std::fs::remove_dir_all(theirs);
    }

    /// A copy held here is deleted even when a peer cannot be asked, and
    /// the delete still says it is not done.
    #[tokio::test]
    async fn a_delete_with_a_peer_down_is_not_reported_done() {
        let me = mine();
        let id = new_id("resp_");
        Store::at(&me).put(&id, &json!({})).unwrap();
        let down = vec!["http://127.0.0.1:1".to_string()];
        assert!(matches!(
            delete_in(&me, None, down, &id).await,
            Deleted::Unavailable(_)
        ));
        assert!(Store::at(&me).get(&id).is_none());
        let _ = std::fs::remove_dir_all(me);
    }

    /// A record bigger than a request may be is still taken.
    #[tokio::test]
    async fn a_record_over_a_requests_limit_goes_home() {
        let (base, theirs) = node().await;
        let id = new_id("resp_");
        let big = json!({"input_items": "x".repeat(3 << 20)});
        put_to(&base, None, &id, &big).await.unwrap();
        assert_eq!(Store::at(&theirs).get(&id), Some(big));
        let _ = std::fs::remove_dir_all(theirs);
    }

    #[tokio::test]
    async fn a_record_with_no_node_to_hold_it_stays_home() {
        let sent = send_home(None, "no-such-node", &new_id("resp_"), &json!({})).await;
        assert!(sent.is_err());
    }
}
