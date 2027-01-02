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

//! Who may use the console: the sign-in, its session cookie, and the
//! `Host`/`Origin` check every request passes first.
//!
//! The two answer different attackers. The password keeps out another
//! machine that can reach the port. The header check keeps out a web page
//! open in the operator's own browser, which can reach the port wherever it
//! is bound, loopback included: it may send a request here from its own
//! origin, or point a name it controls at this address (DNS rebinding) and
//! so make its requests same-origin. The first shows in `Origin`, the second
//! in `Host`.
//!
//! A session is a signed value in the cookie rather than an entry in a
//! table, so it outlives the restart that loading another model is
//! (`crate::reexec`). The signature covers the password, which makes changing
//! the password the way to end every session.
//!
//! With `[keycloak]` a session also says whose it is ([`Caller`]). The guard
//! alone decides which chats and which requests a caller gets: a route added
//! to the console is the admins' until [`user_may`] lists it.

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv6Addr, SocketAddr},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use axum::{
    Json, Router,
    extract::{ConnectInfo, Extension, Query, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header, uri::Authority},
    middleware::Next,
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use hmac::{Hmac, KeyInit, Mac};
use orangu::secrets;
use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::{
    hidden_unless, html_escape,
    keycloak::{Failure, Flow, Keycloak, Person},
    sessions,
};

const SIGN_IN_HTML: &str = include_str!("assets/sign-in.html");

/// How long a sign-in lasts.
const SESSION_SECONDS: u64 = 30 * 24 * 60 * 60;

/// How long a sign-in through Keycloak lasts: a user it no longer lets in,
/// or a role it took away, counts until then.
const KEYCLOAK_SESSION_SECONDS: u64 = 10 * 60 * 60;

/// How long signing in at Keycloak may take.
const FLOW_SECONDS: u64 = 10 * 60;
const FLOW_PATH: &str = "/api/sign-in/keycloak";
/// Marks a sign-in already sent on to `console_url`, so that a proxy which
/// rewrites `Host` does not make it go round for ever.
const FLOW_MOVED: &str = "moved";
const CALLBACK_PATH: &str = "/api/sign-in/keycloak/callback";
const FLOW_PURPOSE: &str = "console keycloak sign-in";

/// Marks a `401` that means "sign in", so the page's script can tell it from
/// a `401` a route relays from somewhere else.
const SIGN_IN_HEADER: &str = "x-orangu-sign-in";

/// Wrong passwords in a row an address may send before it has to wait.
const FREE_ATTEMPTS: u32 = 5;
/// The first wait; each further wrong password doubles it, [`MAX_DOUBLINGS`]
/// times at most.
const FIRST_WAIT: Duration = Duration::from_secs(30);
const MAX_DOUBLINGS: u32 = 5;
/// An address that has sent nothing wrong for this long starts over. Longer
/// than the longest wait, or waiting it out would also clear the count.
const FORGET_AFTER: Duration = Duration::from_secs(60 * 60);
/// Addresses remembered at once.
const MAX_ADDRESSES: usize = 4096;

/// The rules one console is served under.
pub struct Access {
    /// `[web].password`, else `[orangu-server].api_key`. `None` leaves the
    /// console open.
    password: Option<String>,
    keycloak: Option<Keycloak>,
    /// Signs the session cookie — see [`load_key`].
    key: [u8; 32],
    hosts: Hosts,
    /// Browsers share cookies between the ports of a host, so the name
    /// carries the port: two servers on one machine keep a session each.
    cookie: String,
    /// Whether the console is served over TLS.
    secure: bool,
    failures: Mutex<HashMap<IpAddr, Failures>>,
}

/// Whose request this is; every one that reaches a handler carries it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Caller {
    /// Without `[keycloak]` the console is one user's, or shared by all.
    Everyone,
    /// Signed in with the password of a console that also has `[keycloak]`.
    Operator,
    Person(Person),
}

impl Caller {
    pub fn is_admin(&self) -> bool {
        match self {
            Self::Everyone | Self::Operator => true,
            Self::Person(person) => person.admin,
        }
    }

    /// The owner of a chat this caller starts.
    pub fn owner(&self) -> Option<&str> {
        match self {
            Self::Everyone | Self::Operator => None,
            Self::Person(person) => Some(&person.id),
        }
    }

    pub fn name(&self) -> Option<&str> {
        match self {
            Self::Everyone | Self::Operator => None,
            Self::Person(person) => Some(&person.name),
        }
    }

    /// Whether a chat of `owner` is this caller's to see. A chat nobody owns
    /// is from before `[keycloak]`, or the operator's.
    pub fn may_open(&self, owner: Option<&str>) -> bool {
        match (self, owner) {
            (Self::Everyone, _) => true,
            (_, None) => self.is_admin(),
            (_, Some(owner)) => self.owner() == Some(owner),
        }
    }
}

/// What a user who is not an admin may ask for.
fn user_may(method: &Method, path: &str) -> bool {
    if !path.starts_with("/api/") {
        return true;
    }
    path == "/api/sessions"
        || path.starts_with("/api/sessions/")
        || path.starts_with("/api/diagrams/")
        || matches!(
            path,
            "/api/sign-out" | "/api/transcriptions" | "/api/speech" | "/api/asset-version"
        )
        || (path == "/api/props" && matches!(*method, Method::GET | Method::HEAD))
}

/// The chat `path` is about, as it stands there.
fn chat_of(path: &str) -> Option<&str> {
    let id = path.strip_prefix("/api/sessions/")?.split('/').next()?;
    (id != "import").then_some(id)
}

/// The names one listener answers to.
pub struct Hosts {
    /// The config section whose `allowed_hosts` this is, for the refusal.
    section: &'static str,
    /// `allowed_hosts`, lowercase.
    allowed_hosts: Vec<String>,
    /// The names this machine goes by, lowercase — see [`machine_names`].
    machine_names: Vec<String>,
}

impl Hosts {
    pub fn new(section: &'static str, allowed_hosts: &[String]) -> Self {
        Self {
            section,
            allowed_hosts: allowed_hosts
                .iter()
                .map(|h| h.to_ascii_lowercase())
                .collect(),
            machine_names: sysinfo::System::host_name()
                .ok()
                .map(|name| machine_names(&name))
                .unwrap_or_default(),
        }
    }

    /// Whether a request naming `host` was meant for this server.
    ///
    /// An address literal always is: rebinding works by changing what a
    /// *name* resolves to, so a request that names an address has not been
    /// rebound. A name has to be one that is known to be this machine's.
    fn host_allowed(&self, host: &Authority) -> bool {
        let name = host_name(host);
        name.trim_matches(['[', ']']).parse::<IpAddr>().is_ok()
            || name == "localhost"
            || name.ends_with(".localhost")
            || self.machine_names.contains(&name)
            || self.allowed_hosts.contains(&name)
    }

    /// Whether a request from a page at `origin` may act on this console:
    /// only the console's own page may. A name in `[web].allowed_hosts` is
    /// accepted whatever `Host` says, for a proxy that rewrites `Host`.
    fn origin_allowed(&self, origin: &str, host: &Authority) -> bool {
        // `null` — a sandboxed page, a file — has no authority.
        let Some(origin) = origin
            .parse::<Uri>()
            .ok()
            .and_then(|uri| uri.authority().cloned())
        else {
            return false;
        };
        origin.as_str().eq_ignore_ascii_case(host.as_str())
            || self.allowed_hosts.contains(&host_name(&origin))
    }

    /// The answer to a request for a name this listener does not go by.
    fn refusal(&self, host: &Authority) -> Response {
        (
            StatusCode::FORBIDDEN,
            format!(
                "this server does not answer to the name '{}' here. Use its address, or add the \
                 name to allowed_hosts in the [{}] section of orangu-server.conf.\n",
                host_name(host),
                self.section
            ),
        )
            .into_response()
    }
}

struct Failures {
    count: u32,
    last: Instant,
    blocked_until: Option<Instant>,
}

#[derive(Debug, PartialEq)]
enum Refused {
    WrongPassword,
    Wait(Duration),
}

impl Access {
    pub fn new(
        password: Option<String>,
        keycloak: Option<crate::config::KeycloakConfiguration>,
        key: [u8; 32],
        allowed_hosts: &[String],
        port: u16,
        secure: bool,
    ) -> Self {
        let mut allowed_hosts = allowed_hosts.to_vec();
        allowed_hosts.extend(
            keycloak
                .as_ref()
                .and_then(|k| k.console_host())
                .map(str::to_string),
        );
        Self {
            password,
            keycloak: keycloak.map(Keycloak::new),
            key,
            hosts: Hosts::new(crate::config::WEB_SECTION, &allowed_hosts),
            cookie: format!("orangu_console_{port}"),
            secure,
            failures: Mutex::default(),
        }
    }

    /// Whether the console asks who is there.
    pub fn asks(&self) -> bool {
        self.password.is_some() || self.keycloak.is_some()
    }

    /// What the signature of a Keycloak session covers in place of a
    /// password: a change to the section ends every session.
    fn keycloak_credential(&self) -> Option<String> {
        self.keycloak
            .as_ref()
            .map(|keycloak| format!("keycloak {:?}", keycloak.config))
    }

    fn person_session(&self, person: &Person, expires: u64) -> Option<String> {
        let person = URL_SAFE_NO_PAD.encode(serde_json::to_vec(person).ok()?);
        let session = format!("{expires}.{person}");
        let signature = self
            .signature(&self.keycloak_credential()?, &session)
            .finalize()
            .into_bytes();
        Some(format!("{session}.{}", hex(&signature)))
    }

    fn person_of(&self, value: &str, now: u64) -> Option<Person> {
        if !self.session_valid(&self.keycloak_credential()?, value, now) {
            return None;
        }
        let person = value.split('.').nth(1)?;
        serde_json::from_slice(&URL_SAFE_NO_PAD.decode(person).ok()?).ok()
    }

    fn signature(&self, password: &str, session: &str) -> Hmac<Sha256> {
        let mut mac =
            Hmac::<Sha256>::new_from_slice(&self.key).expect("HMAC takes a key of any length");
        mac.update(&Sha256::digest(password.as_bytes()));
        mac.update(self.cookie.as_bytes());
        mac.update(b"\n");
        mac.update(session.as_bytes());
        mac
    }

    /// A session value valid until `expires` (Unix seconds).
    fn new_session(&self, password: &str, expires: u64) -> String {
        let nonce: [u8; 16] = rand::random();
        let session = format!("{expires}.{}", hex(&nonce));
        let signature = self.signature(password, &session).finalize().into_bytes();
        format!("{session}.{}", hex(&signature))
    }

    fn session_valid(&self, password: &str, value: &str, now: u64) -> bool {
        let Some((session, signature)) = value.rsplit_once('.') else {
            return false;
        };
        let Some(signature) = unhex(signature) else {
            return false;
        };
        self.signature(password, session)
            .verify_slice(&signature)
            .is_ok()
            && session
                .split_once('.')
                .and_then(|(expires, _)| expires.parse::<u64>().ok())
                .is_some_and(|expires| now < expires)
    }

    /// Whose session the request carries; `None` when it needs one.
    fn caller(&self, headers: &HeaderMap) -> Option<Caller> {
        if !self.asks() {
            return Some(Caller::Everyone);
        }
        let now = unix_now();
        cookies(headers, &self.cookie).find_map(|value| {
            let password = self.password.as_deref();
            if password.is_some_and(|password| self.session_valid(password, value, now)) {
                return Some(match self.keycloak {
                    Some(_) => Caller::Operator,
                    None => Caller::Everyone,
                });
            }
            self.person_of(value, now).map(Caller::Person)
        })
    }

    /// Checks one attempt from `peer`, counting it when it is wrong. The
    /// count is held for the whole check, so attempts sent at once are still
    /// counted one by one.
    fn check_password(
        &self,
        peer: Option<IpAddr>,
        presented: &str,
        now: Instant,
    ) -> Result<(), Refused> {
        let Some(password) = self.password.as_deref() else {
            return Ok(());
        };
        let peer = client_of(peer.unwrap_or(IpAddr::V6(Ipv6Addr::UNSPECIFIED)));
        let mut failures = self.failures.lock().unwrap();
        failures.retain(|_, f| now.saturating_duration_since(f.last) < FORGET_AFTER);
        if let Some(until) = failures.get(&peer).and_then(|f| f.blocked_until)
            && until > now
        {
            return Err(Refused::Wait(until - now));
        }
        // Digests, so that neither the contents nor the length of the
        // password shows in the time this takes.
        if crate::http::constant_time_eq(
            &Sha256::digest(presented.as_bytes()),
            &Sha256::digest(password.as_bytes()),
        ) {
            failures.remove(&peer);
            return Ok(());
        }
        if failures.len() >= MAX_ADDRESSES
            && !failures.contains_key(&peer)
            && let Some(oldest) = failures
                .iter()
                .min_by_key(|(_, f)| f.last)
                .map(|(addr, _)| *addr)
        {
            failures.remove(&oldest);
        }
        let entry = failures.entry(peer).or_insert(Failures {
            count: 0,
            last: now,
            blocked_until: None,
        });
        entry.count += 1;
        entry.last = now;
        if entry.count >= FREE_ATTEMPTS {
            let doublings = (entry.count - FREE_ATTEMPTS).min(MAX_DOUBLINGS);
            entry.blocked_until = Some(now + FIRST_WAIT * 2u32.pow(doublings));
        }
        Err(Refused::WrongPassword)
    }

    /// The `Set-Cookie` that stores `value` for `max_age` seconds; `0` ends
    /// it. `Lax` rather than `Strict`, so that following a link to the
    /// console from another page arrives signed in; what another page may
    /// *do* here is `Origin`'s to decide.
    fn set_cookie(&self, value: &str, max_age: u64, secure: bool) -> String {
        format!(
            "{}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax{}",
            self.cookie,
            if secure { "; Secure" } else { "" }
        )
    }

    /// Whether the page that sent `headers` came over TLS. A browser drops a
    /// `Secure` cookie set over plain HTTP.
    fn page_secure(&self, headers: &HeaderMap) -> bool {
        self.secure
            || headers
                .get(header::ORIGIN)
                .is_some_and(|origin| origin.as_bytes().starts_with(b"https://"))
    }

    fn console_url(&self) -> Option<&str> {
        self.keycloak.as_ref()?.config.console_url.as_deref()
    }

    /// As [`Self::page_secure`], for the sign-in through Keycloak, which
    /// happens at `console_url`.
    fn flow_secure(&self) -> bool {
        self.secure
            || self
                .console_url()
                .is_some_and(|url| url.starts_with("https://"))
    }
}

/// The values of the cookies called `name`.
fn cookies<'a>(headers: &'a HeaderMap, name: &'a str) -> impl Iterator<Item = &'a str> {
    headers
        .get_all(header::COOKIE)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(';'))
        .filter_map(|pair| pair.trim().split_once('='))
        .filter(move |(found, _)| *found == name)
        .map(|(_, value)| value)
}

/// One client per address — per /64 on IPv6, which is what one machine is
/// handed and may pick addresses from freely.
fn client_of(addr: IpAddr) -> IpAddr {
    match addr.to_canonical() {
        IpAddr::V6(v6) => IpAddr::V6(Ipv6Addr::from_bits(v6.to_bits() & (!0u128 << 64))),
        v4 => v4,
    }
}

/// The names a request may use for a machine called `hostname`: the name
/// itself, its first label, and that label under `.local`, which mDNS
/// answers. Nobody can register a name under `.local`, or one with no dot,
/// so neither can be rebound.
fn machine_names(hostname: &str) -> Vec<String> {
    let full = hostname.trim().trim_end_matches('.').to_ascii_lowercase();
    let label = full.split('.').next().unwrap_or_default().to_string();
    if label.is_empty() {
        return Vec::new();
    }
    vec![format!("{label}.local"), label, full]
}

/// The host part of an authority, comparable: lowercase, no port, no final
/// dot.
fn host_name(authority: &Authority) -> String {
    authority.host().trim_end_matches('.').to_ascii_lowercase()
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.len().is_multiple_of(2) || !text.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok())
        .collect()
}

/// The key sessions are signed with, kept in `~/.orangu/server/console.key`
/// so that they outlive the process, and created there on first use.
pub fn load_key() -> Result<secrets::Key> {
    let home = home::home_dir().context("failed to resolve home directory")?;
    secrets::load_or_create_key(&home.join(".orangu/server/console.key"))
}

/// Puts `router` behind `access`: adds the sign-in endpoints, and checks
/// every request, theirs included.
pub fn protect(router: Router, access: Arc<Access>) -> Router {
    router
        .merge(
            Router::new()
                .route("/api/sign-in", post(sign_in))
                .route("/api/sign-out", post(sign_out))
                .route(FLOW_PATH, get(keycloak_start))
                .route(CALLBACK_PATH, get(keycloak_callback))
                .with_state(access.clone()),
        )
        .layer(axum::middleware::from_fn_with_state(access, guard))
}

/// Puts `router` behind the `Host` check alone, for a listener that asks for
/// no password and changes nothing. A request that names no host passes: a
/// browser, which is all rebinding can use, always names one, and a plain
/// health probe may not.
pub fn protect_hosts(router: Router, hosts: Arc<Hosts>) -> Router {
    router.layer(axum::middleware::from_fn_with_state(hosts, guard_hosts))
}

async fn guard_hosts(State(hosts): State<Arc<Hosts>>, request: Request, next: Next) -> Response {
    match requested_host(&request) {
        Some(None) => bad_host(),
        Some(Some(host)) if !hosts.host_allowed(&host) => hosts.refusal(&host),
        _ => next.run(request).await,
    }
}

/// The host `request` names: `None` when it names none, `Some(None)` when
/// what it names is malformed. HTTP/2 carries it in the request target
/// instead of a header.
fn requested_host(request: &Request) -> Option<Option<Authority>> {
    match request.headers().get(header::HOST) {
        Some(value) => Some(value.to_str().ok().and_then(|v| v.parse().ok())),
        None => request.uri().authority().cloned().map(Some),
    }
}

fn bad_host() -> Response {
    (StatusCode::BAD_REQUEST, "the request names no valid Host\n").into_response()
}

/// What the sign-in page itself needs. Everything else needs a session,
/// a route nobody thought about included.
fn open_path(path: &str) -> bool {
    path.starts_with("/static/")
        || matches!(
            path,
            "/manifest.webmanifest" | "/api/sign-in" | FLOW_PATH | CALLBACK_PATH
        )
}

async fn guard(State(access): State<Arc<Access>>, request: Request, next: Next) -> Response {
    let mut response = check(&access, request, next).await;
    // Another site framing the console could have its visitor click through
    // to it without knowing.
    response.headers_mut().insert(
        header::X_FRAME_OPTIONS,
        HeaderValue::from_static("SAMEORIGIN"),
    );
    // A frame's own page is held to this too, so the page a preview shows
    // cannot take itself, and what was typed into it, to another address.
    response.headers_mut().insert(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static("frame-src 'none'"),
    );
    response
}

async fn check(access: &Access, mut request: Request, next: Next) -> Response {
    let headers = request.headers();
    let Some(host) = requested_host(&request).flatten() else {
        return (StatusCode::BAD_REQUEST, "the request names no valid Host\n").into_response();
    };
    if !access.hosts.host_allowed(&host) {
        return access.hosts.refusal(&host);
    }
    if let Some(origin) = headers.get(header::ORIGIN)
        && !origin
            .to_str()
            .is_ok_and(|origin| access.hosts.origin_allowed(origin, &host))
    {
        return (
            StatusCode::FORBIDDEN,
            "requests from another site are refused. Behind a proxy, add the console's public \
             name to allowed_hosts in the [web] section of orangu-server.conf.\n",
        )
            .into_response();
    }
    let path = request.uri().path();
    if open_path(path) {
        return next.run(request).await;
    }
    if let Some(caller) = access.caller(headers) {
        if !caller.is_admin() && !user_may(request.method(), path) {
            return (
                StatusCode::FORBIDDEN,
                "this takes an admin of the console\n",
            )
                .into_response();
        }
        if caller != Caller::Everyone
            && let Some(id) = chat_of(path)
            && !sessions::owner(id).is_ok_and(|owner| caller.may_open(owner.as_deref()))
        {
            return (StatusCode::NOT_FOUND, "there is no such chat\n").into_response();
        }
        request.extensions_mut().insert(caller);
        return next.run(request).await;
    }
    let refusal = [
        (SIGN_IN_HEADER, "required"),
        (header::CACHE_CONTROL.as_str(), "no-store"),
    ];
    if path == "/" && matches!(*request.method(), Method::GET | Method::HEAD) {
        return (
            StatusCode::UNAUTHORIZED,
            refusal,
            Html(sign_in_page(access, "")),
        )
            .into_response();
    }
    (
        StatusCode::UNAUTHORIZED,
        refusal,
        "sign in to the console\n",
    )
        .into_response()
}

fn sign_in_page(access: &Access, error: &str) -> String {
    SIGN_IN_HTML
        .replace(
            "{{PASSWORD_HIDDEN}}",
            hidden_unless(access.password.is_some()),
        )
        .replace(
            "{{KEYCLOAK_HIDDEN}}",
            hidden_unless(access.keycloak.is_some()),
        )
        .replace("{{ERROR}}", &html_escape(error))
}

#[derive(Deserialize)]
struct SignIn {
    password: String,
}

async fn sign_in(
    State(access): State<Arc<Access>>,
    peer: Option<axum::Extension<ConnectInfo<SocketAddr>>>,
    headers: HeaderMap,
    Json(request): Json<SignIn>,
) -> Response {
    let peer = peer.map(|peer| peer.0.0.ip());
    match access.check_password(peer, &request.password, Instant::now()) {
        Ok(()) => {
            let Some(password) = access.password.as_deref() else {
                return match access.keycloak {
                    Some(_) => (StatusCode::NOT_FOUND, "This console takes no password."),
                    None => (StatusCode::NO_CONTENT, ""),
                }
                .into_response();
            };
            let session = access.new_session(password, unix_now() + SESSION_SECONDS);
            (
                StatusCode::NO_CONTENT,
                [(
                    header::SET_COOKIE,
                    access.set_cookie(&session, SESSION_SECONDS, access.page_secure(&headers)),
                )],
            )
                .into_response()
        }
        Err(Refused::WrongPassword) => {
            log::warn!(
                "orangu-server: web console sign-in refused from {}",
                peer.map_or_else(|| "an unknown address".to_string(), |p| p.to_string())
            );
            (StatusCode::UNAUTHORIZED, "Wrong password.").into_response()
        }
        Err(Refused::Wait(wait)) => {
            let seconds = wait.as_secs() + 1;
            (
                StatusCode::TOO_MANY_REQUESTS,
                [(header::RETRY_AFTER, seconds.to_string())],
                format!("Too many wrong passwords. Try again in {seconds} seconds."),
            )
                .into_response()
        }
    }
}

/// Ends the session here. For someone who came through Keycloak the answer
/// names the page that ends the one there.
async fn sign_out(
    State(access): State<Arc<Access>>,
    Extension(caller): Extension<Caller>,
    request: Request,
) -> Response {
    let secure = access.page_secure(request.headers());
    let cleared = [(header::SET_COOKIE, access.set_cookie("", 0, secure))];
    if let (Caller::Person(_), Some(keycloak)) = (caller, &access.keycloak)
        && let Some(home) = access.address(&request)
    {
        match keycloak.sign_out_url(&format!("{home}/")).await {
            Ok(Some(url)) => {
                return (cleared, Json(serde_json::json!({ "url": url }))).into_response();
            }
            Ok(None) => {}
            Err(err) => log::warn!("orangu-server: Keycloak sign-out: {err:#}"),
        }
    }
    (StatusCode::NO_CONTENT, cleared).into_response()
}

impl Access {
    /// The console's address as the browser that sent `request` sees it.
    fn address(&self, request: &Request) -> Option<String> {
        if let Some(url) = self.console_url() {
            return Some(url.to_string());
        }
        let scheme = if self.secure { "https" } else { "http" };
        let host = requested_host(request).flatten()?;
        Some(format!("{scheme}://{host}"))
    }

    fn flow_cookie(&self, value: &str, max_age: u64) -> String {
        format!(
            "{}_flow={value}; Path={FLOW_PATH}; Max-Age={max_age}; HttpOnly; SameSite=Lax{}",
            self.cookie,
            if self.flow_secure() { "; Secure" } else { "" }
        )
    }

    /// The flow cookie holds secrets, so it is encrypted, with a key of its
    /// own.
    fn flow_key(&self) -> [u8; 32] {
        let mut mac =
            Hmac::<Sha256>::new_from_slice(&self.key).expect("HMAC takes a key of any length");
        mac.update(FLOW_PURPOSE.as_bytes());
        mac.finalize().into_bytes().into()
    }

    fn seal_flow(&self, flow: &Flow) -> Result<String> {
        secrets::encrypt(
            &self.flow_key(),
            FLOW_PURPOSE,
            &serde_json::to_string(flow)?,
        )
    }

    /// The sign-in `state` belongs to, when this browser started it.
    fn open_flow(&self, headers: &HeaderMap, state: &str, now: u64) -> Option<Flow> {
        let name = format!("{}_flow", self.cookie);
        cookies(headers, &name)
            .filter_map(|value| secrets::decrypt(&self.flow_key(), FLOW_PURPOSE, value))
            .filter_map(|flow| serde_json::from_str::<Flow>(&flow).ok())
            .find(|flow| {
                now < flow.expires
                    && crate::http::constant_time_eq(flow.state.as_bytes(), state.as_bytes())
            })
    }

    /// The sign-in page again, saying what went wrong.
    fn refused(&self, status: StatusCode, error: &str) -> Response {
        (
            status,
            [
                (header::CACHE_CONTROL, "no-store".to_string()),
                (header::SET_COOKIE, self.flow_cookie("", 0)),
            ],
            Html(sign_in_page(self, error)),
        )
            .into_response()
    }
}

/// Sends the browser on, storing `cookies`.
fn go_to(url: &str, cookies: &[String]) -> Response {
    let mut response = StatusCode::SEE_OTHER.into_response();
    let headers = response.headers_mut();
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-store"));
    if let Ok(url) = HeaderValue::from_str(url) {
        headers.insert(header::LOCATION, url);
    }
    for cookie in cookies {
        if let Ok(cookie) = HeaderValue::from_str(cookie) {
            headers.append(header::SET_COOKIE, cookie);
        }
    }
    response
}

const KEYCLOAK_FAILED: &str =
    "Signing in through Keycloak did not work. The server's log says why.";

async fn keycloak_start(State(access): State<Arc<Access>>, request: Request) -> Response {
    let Some(keycloak) = &access.keycloak else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Some(home) = access.address(&request) else {
        return bad_host();
    };
    // The flow cookie has to be set where Keycloak sends the browser back.
    if let Some(url) = access.console_url()
        && request.uri().query() != Some(FLOW_MOVED)
        && !requested_host(&request)
            .flatten()
            .is_some_and(|host| url.split_once("://").is_some_and(|(_, at)| host == at))
    {
        return go_to(&format!("{url}{FLOW_PATH}?{FLOW_MOVED}"), &[]);
    }
    let started = keycloak
        .start(format!("{home}{CALLBACK_PATH}"), unix_now() + FLOW_SECONDS)
        .await
        .and_then(|(url, flow)| Ok((url, access.seal_flow(&flow)?)));
    match started {
        Ok((url, flow)) => go_to(&url, &[access.flow_cookie(&flow, FLOW_SECONDS)]),
        Err(err) => {
            log::warn!("orangu-server: Keycloak sign-in: {err:#}");
            access.refused(StatusCode::BAD_GATEWAY, KEYCLOAK_FAILED)
        }
    }
}

#[derive(Deserialize)]
struct Callback {
    #[serde(default)]
    state: String,
    code: Option<String>,
    error: Option<String>,
}

async fn keycloak_callback(
    State(access): State<Arc<Access>>,
    Query(callback): Query<Callback>,
    headers: HeaderMap,
) -> Response {
    let Some(keycloak) = &access.keycloak else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let now = unix_now();
    let Some(flow) = access.open_flow(&headers, &callback.state, now) else {
        return access.refused(
            StatusCode::BAD_REQUEST,
            "This sign-in has expired or was started elsewhere. Try again.",
        );
    };
    let Some(code) = callback.code else {
        log::warn!(
            "orangu-server: Keycloak refused a sign-in: {:?}",
            callback.error.unwrap_or_default()
        );
        return access.refused(StatusCode::UNAUTHORIZED, "Keycloak did not sign you in.");
    };
    match keycloak.finish(&flow, &code, now).await {
        Ok(person) => {
            let Some(session) = access.person_session(&person, now + KEYCLOAK_SESSION_SECONDS)
            else {
                return StatusCode::INTERNAL_SERVER_ERROR.into_response();
            };
            go_to(
                "/",
                &[
                    access.set_cookie(&session, KEYCLOAK_SESSION_SECONDS, access.flow_secure()),
                    access.flow_cookie("", 0),
                ],
            )
        }
        Err(Failure::NotAllowed(name)) => {
            log::warn!("orangu-server: {name:?} lacks the role this console takes");
            access.refused(
                StatusCode::FORBIDDEN,
                &format!("{name} may not use this console."),
            )
        }
        Err(Failure::Broken(err)) => {
            log::warn!("orangu-server: Keycloak sign-in: {err:#}");
            access.refused(StatusCode::BAD_GATEWAY, KEYCLOAK_FAILED)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;

    fn access(password: Option<&str>) -> Access {
        let mut access = Access::new(
            password.map(str::to_string),
            None,
            [7; 32],
            &["Console.Example.com".to_string()],
            8200,
            false,
        );
        access.hosts.machine_names = machine_names("Den.home.example");
        access
    }

    fn host(text: &str) -> Authority {
        text.parse().unwrap()
    }

    #[test]
    fn an_address_or_a_known_name_is_an_allowed_host() {
        let access = access(None);
        for good in [
            "127.0.0.1:8200",
            "192.168.1.10:8200",
            "[::1]:8200",
            "localhost:8200",
            "LOCALHOST",
            "den:8200",
            "den.local:8200",
            "den.local.",
            "den.home.example",
            "console.example.com",
        ] {
            assert!(access.hosts.host_allowed(&host(good)), "{good}");
        }
        for bad in [
            "evil.example:8200",
            "127.0.0.1.evil.example",
            "localhost.evil.example",
            "den.evil.example",
            "notlocalhost",
        ] {
            assert!(!access.hosts.host_allowed(&host(bad)), "{bad}");
        }
    }

    #[test]
    fn only_the_consoles_own_page_is_an_allowed_origin() {
        let access = access(None);
        let here = host("192.168.1.10:8200");
        assert!(
            access
                .hosts
                .origin_allowed("http://192.168.1.10:8200", &here)
        );
        // A proxy that rewrites `Host` to the address it dials.
        assert!(
            access
                .hosts
                .origin_allowed("https://console.example.com", &here)
        );
        for bad in [
            "http://192.168.1.10:3000",
            "http://192.168.1.10",
            "http://evil.example",
            "null",
            "",
        ] {
            assert!(!access.hosts.origin_allowed(bad, &here), "{bad}");
        }
    }

    #[test]
    fn a_session_lasts_until_it_expires_or_the_password_changes() {
        let access = access(Some("secret"));
        let session = access.new_session("secret", 1_000);
        assert!(access.session_valid("secret", &session, 999));
        assert!(!access.session_valid("secret", &session, 1_000));
        assert!(!access.session_valid("changed", &session, 999));

        let later = session.replacen("1000.", "9999.", 1);
        assert!(!access.session_valid("secret", &later, 999));
        for bad in ["", ".", "1.2.3", "9999..", "9999.x.zz", "9999.x.é"] {
            assert!(!access.session_valid("secret", bad, 0), "{bad}");
        }

        let mut other = self::access(Some("secret"));
        other.key = [8; 32];
        assert!(!other.session_valid("secret", &session, 999));
    }

    #[test]
    fn wrong_passwords_make_only_their_own_address_wait() {
        let access = access(Some("secret"));
        let guesser = Some("192.168.1.66".parse().unwrap());
        let owner = Some("192.168.1.20".parse().unwrap());
        let start = Instant::now();
        for _ in 0..FREE_ATTEMPTS {
            assert_eq!(
                access.check_password(guesser, "guess", start),
                Err(Refused::WrongPassword)
            );
        }
        // Not even the right one is looked at while the wait runs.
        assert_eq!(
            access.check_password(guesser, "secret", start),
            Err(Refused::Wait(FIRST_WAIT))
        );
        assert_eq!(access.check_password(owner, "secret", start), Ok(()));

        let after = start + FIRST_WAIT;
        assert_eq!(
            access.check_password(guesser, "guess", after),
            Err(Refused::WrongPassword)
        );
        assert_eq!(
            access.check_password(guesser, "guess", after),
            Err(Refused::Wait(FIRST_WAIT * 2))
        );
        // The right password clears the count.
        let after = after + FIRST_WAIT * 2;
        assert_eq!(access.check_password(guesser, "secret", after), Ok(()));
        assert_eq!(
            access.check_password(guesser, "guess", after),
            Err(Refused::WrongPassword)
        );
        assert_eq!(access.check_password(guesser, "secret", after), Ok(()));
    }

    #[test]
    fn the_addresses_of_one_ipv6_network_count_as_one() {
        let one = client_of("2001:db8:1:2::1".parse().unwrap());
        assert_eq!(one, client_of("2001:db8:1:2:ffff::9".parse().unwrap()));
        assert_ne!(one, client_of("2001:db8:1:3::1".parse().unwrap()));
        assert_eq!(
            client_of("::ffff:10.0.0.1".parse().unwrap()),
            client_of("10.0.0.1".parse().unwrap())
        );
    }

    /// Serves a stand-in console behind `access`, returning its base URL.
    async fn serve(access: Access) -> String {
        let console = Router::new()
            .route("/", get(|| async { "the console" }))
            .route("/static/app.css", get(|| async { "css" }))
            .route(
                "/api/sessions",
                get(|| async { "chats" }).delete(|| async {}),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let app = protect(console, Arc::new(access));
        tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn a_password_guards_everything_but_the_sign_in_page() {
        let url = serve(access(Some("secret"))).await;
        let client = reqwest::Client::new();

        let page = client.get(&url).send().await.unwrap();
        assert_eq!(page.status(), 401);
        assert_eq!(page.headers()[SIGN_IN_HEADER], "required");
        assert_eq!(page.headers()["x-frame-options"], "SAMEORIGIN");
        assert_eq!(
            page.headers()["content-security-policy"],
            "frame-src 'none'"
        );
        assert!(page.text().await.unwrap().contains("/api/sign-in"));
        for path in ["/api/sessions", "/api/unheard-of", "/nothing"] {
            let refused = client.get(format!("{url}{path}")).send().await.unwrap();
            assert_eq!(refused.status(), 401, "{path}");
        }
        let css = client.get(format!("{url}/static/app.css")).send();
        assert_eq!(css.await.unwrap().status(), 200);

        let sign_in = |password: &str| {
            client
                .post(format!("{url}/api/sign-in"))
                .json(&serde_json::json!({ "password": password }))
                .send()
        };
        let wrong = sign_in("guess").await.unwrap();
        assert_eq!(wrong.status(), 401);
        assert!(!wrong.headers().contains_key("set-cookie"));

        let right = sign_in("secret").await.unwrap();
        assert_eq!(right.status(), 204);
        let cookie = right.headers()["set-cookie"].to_str().unwrap().to_string();
        assert!(cookie.contains("HttpOnly"), "{cookie}");
        assert!(cookie.contains("SameSite=Lax"), "{cookie}");
        let session = cookie.split(';').next().unwrap();
        let chats = client
            .get(format!("{url}/api/sessions"))
            .header("cookie", format!("other=1; {session}"))
            .send()
            .await
            .unwrap();
        assert_eq!(chats.status(), 200);

        let out = client
            .post(format!("{url}/api/sign-out"))
            .header("cookie", session)
            .send()
            .await
            .unwrap();
        let cookie = out.headers()["set-cookie"].to_str().unwrap();
        assert!(cookie.contains("Max-Age=0"), "{cookie}");
    }

    fn person(admin: bool) -> Person {
        Person {
            id: "u-1".to_string(),
            name: "Ada".to_string(),
            admin,
        }
    }

    fn with_keycloak(password: Option<&str>, url: &str) -> Access {
        let config = super::super::keycloak::tests::config(url);
        Access::new(
            password.map(str::to_string),
            Some(config),
            [7; 32],
            &[],
            8200,
            false,
        )
    }

    #[test]
    fn a_keycloak_session_says_whose_it_is_until_the_settings_change() {
        let access = with_keycloak(Some("secret"), "https://sso.example.com");
        let session = access.person_session(&person(false), 1_000).unwrap();
        assert_eq!(access.person_of(&session, 999), Some(person(false)));
        assert_eq!(access.person_of(&session, 1_000), None);
        // Neither kind of session passes for the other.
        assert!(!access.session_valid("secret", &session, 999));
        assert_eq!(
            access.person_of(&access.new_session("secret", 1_000), 999),
            None
        );

        let admin = access.person_session(&person(true), 1_000).unwrap();
        let (payload, _) = admin.rsplit_once('.').unwrap();
        let (_, signature) = session.rsplit_once('.').unwrap();
        assert_eq!(
            access.person_of(&format!("{payload}.{signature}"), 999),
            None
        );

        let mut stricter = with_keycloak(None, "https://sso.example.com");
        stricter.keycloak.as_mut().unwrap().config.role = Some("vip".to_string());
        assert_eq!(stricter.person_of(&session, 999), None);
    }

    #[test]
    fn a_user_gets_chats_and_nothing_that_changes_the_server() {
        for (method, path) in [
            (Method::GET, "/"),
            (Method::DELETE, "/api/sessions"),
            (Method::POST, "/api/sessions/import"),
            (Method::GET, "/api/props"),
            (Method::POST, "/api/speech"),
            (Method::POST, "/api/sign-out"),
        ] {
            assert!(user_may(&method, path), "{method} {path}");
        }
        for (method, path) in [
            (Method::POST, "/api/props"),
            (Method::GET, "/api/models"),
            (Method::POST, "/api/models/select"),
            (Method::POST, "/api/models/download"),
            (Method::PUT, "/api/mcps"),
            (Method::GET, "/api/mcps/files"),
            (Method::GET, "/api/system-report"),
            (Method::GET, "/api/workers"),
            (Method::GET, "/api/a-route-added-later"),
        ] {
            assert!(!user_may(&method, path), "{method} {path}");
        }
    }

    /// A stand-in Keycloak whose token endpoint takes the code `good` once
    /// its PKCE verifier matches, and grants `roles`.
    async fn fake_keycloak(roles: &'static [&'static str]) -> String {
        use serde_json::{Value, json};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let issuer = format!("{url}/realms/orangu");
        let endpoints = json!({
            "issuer": issuer,
            "authorization_endpoint": format!("{issuer}/auth"),
            "token_endpoint": format!("{issuer}/token"),
            "end_session_endpoint": format!("{issuer}/logout"),
        });
        // The code is the challenge and the nonce, as no browser is here to
        // tell this server of them.
        let token = move |body: String| {
            let issuer = issuer.clone();
            async move {
                let form = reqwest::Url::parse(&format!("http://form/?{body}")).unwrap();
                let form: HashMap<String, String> = form.query_pairs().into_owned().collect();
                let (challenge, nonce) = form["code"].split_once('~').unwrap_or_default();
                let proof =
                    URL_SAFE_NO_PAD.encode(Sha256::digest(form["code_verifier"].as_bytes()));
                if proof != challenge || form["client_secret"] != "s3cret & more" {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({"error": "invalid_grant"})),
                    );
                }
                let jwt =
                    |claims: Value| format!("e30.{}.x", URL_SAFE_NO_PAD.encode(claims.to_string()));
                let id = json!({
                    "iss": issuer, "aud": "console", "azp": "console", "sub": "u-1",
                    "name": "Ada <b>", "nonce": nonce, "exp": unix_now() + 60,
                });
                let access = json!({"realm_access": {"roles": roles}});
                (
                    StatusCode::OK,
                    Json(json!({"id_token": jwt(id), "access_token": jwt(access)})),
                )
            }
        };
        let app = Router::new()
            .route(
                "/realms/orangu/.well-known/openid-configuration",
                get(async move || Json(endpoints.clone())),
            )
            .route("/realms/orangu/token", post(token));
        tokio::spawn(async move { axum::serve(listener, app).await });
        url
    }

    fn browser() -> reqwest::Client {
        reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap()
    }

    fn stored_cookies(response: &reqwest::Response) -> String {
        response
            .headers()
            .get_all("set-cookie")
            .iter()
            .filter_map(|c| c.to_str().ok()?.split(';').next())
            .collect::<Vec<_>>()
            .join("; ")
    }

    /// Starts a sign-in: its cookie, the state, and a code Keycloak takes.
    async fn started(url: &str) -> (String, String, String) {
        let start = browser()
            .get(format!("{url}{FLOW_PATH}"))
            .send()
            .await
            .unwrap();
        assert_eq!(start.status(), 303);
        let to = reqwest::Url::parse(start.headers()["location"].to_str().unwrap()).unwrap();
        let query: HashMap<String, String> = to.query_pairs().into_owned().collect();
        assert_eq!(query["redirect_uri"], format!("{url}{CALLBACK_PATH}"));
        assert_eq!(query["code_challenge_method"], "S256");
        let code = format!("{}~{}", query["code_challenge"], query["nonce"]);
        (stored_cookies(&start), query["state"].clone(), code)
    }

    async fn called_back(url: &str, cookie: &str, state: &str, code: &str) -> reqwest::Response {
        browser()
            .get(format!("{url}{CALLBACK_PATH}?state={state}&code={code}"))
            .header("cookie", cookie)
            .send()
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn a_keycloak_user_signs_in_and_out() {
        let url = serve(with_keycloak(None, &fake_keycloak(&["user"]).await)).await;
        let page = browser()
            .get(&url)
            .send()
            .await
            .unwrap()
            .text()
            .await
            .unwrap();
        assert!(page.contains(FLOW_PATH));

        let (cookie, state, code) = started(&url).await;
        let done = called_back(&url, &cookie, &state, &code).await;
        assert_eq!(done.status(), 303);
        assert_eq!(done.headers()["location"], "/");
        let session = stored_cookies(&done);

        let send = |method: Method, path: &str| {
            browser()
                .request(method, format!("{url}{path}"))
                .header("cookie", &session)
                .send()
        };
        assert_eq!(send(Method::GET, "/").await.unwrap().status(), 200);
        assert_eq!(
            send(Method::GET, "/api/sessions").await.unwrap().status(),
            200
        );
        assert_eq!(
            send(Method::GET, "/api/models").await.unwrap().status(),
            403
        );
        for chat in ["00000000-0000-4000-8000-000000000000", "nonsense", ""] {
            let path = format!("/api/sessions/{chat}");
            assert_eq!(
                send(Method::GET, &path).await.unwrap().status(),
                404,
                "{chat}"
            );
        }

        let out = send(Method::POST, "/api/sign-out").await.unwrap();
        assert_eq!(out.status(), 200);
        assert!(stored_cookies(&out).ends_with('='));
        let next: serde_json::Value = out.json().await.unwrap();
        assert!(
            next["url"]
                .as_str()
                .unwrap()
                .contains("/realms/orangu/logout?client_id=console")
        );
    }

    #[tokio::test]
    async fn a_callback_this_browser_did_not_start_is_refused() {
        let url = serve(with_keycloak(None, &fake_keycloak(&["user"]).await)).await;
        let (cookie, state, code) = started(&url).await;
        let (_, other_state, other_code) = started(&url).await;
        for (cookie, state, code, status) in [
            ("", &state, &code, 400),
            (cookie.as_str(), &other_state, &code, 400),
            (cookie.as_str(), &state, &other_code, 502),
        ] {
            let refused = called_back(&url, cookie, state, code).await;
            assert_eq!(refused.status(), status);
            assert_eq!(stored_cookies(&refused), "orangu_console_8200_flow=");
        }
        let cancelled = browser()
            .get(format!(
                "{url}{CALLBACK_PATH}?state={state}&error=access_denied"
            ))
            .header("cookie", &cookie)
            .send();
        assert_eq!(cancelled.await.unwrap().status(), 401);
    }

    #[tokio::test]
    async fn a_user_without_the_role_is_told_so() {
        let url = serve(with_keycloak(None, &fake_keycloak(&["other"]).await)).await;
        let (cookie, state, code) = started(&url).await;
        let refused = called_back(&url, &cookie, &state, &code).await;
        assert_eq!(refused.status(), 403);
        let page = refused.text().await.unwrap();
        assert!(
            page.contains("Ada &lt;b&gt; may not use this console."),
            "{page}"
        );
    }

    #[tokio::test]
    async fn the_password_still_works_when_keycloak_is_down() {
        let url = serve(with_keycloak(Some("secret"), "http://127.0.0.1:9")).await;
        let start = browser().get(format!("{url}{FLOW_PATH}")).send();
        assert_eq!(start.await.unwrap().status(), 502);
        let right = browser()
            .post(format!("{url}/api/sign-in"))
            .json(&serde_json::json!({ "password": "secret" }))
            .send()
            .await
            .unwrap();
        assert_eq!(right.status(), 204);
        let models = browser()
            .get(format!("{url}/api/models"))
            .header("cookie", stored_cookies(&right))
            .send();
        // Past the guard; the stand-in console has no such route.
        assert_eq!(models.await.unwrap().status(), 404);
    }

    #[tokio::test]
    async fn with_a_console_url_keycloak_is_reached_from_there() {
        let mut access = with_keycloak(Some("secret"), &fake_keycloak(&["user"]).await);
        let config = &mut access.keycloak.as_mut().unwrap().config;
        config.console_url = Some("https://console.example.com".to_string());
        access.hosts.allowed_hosts = vec!["console.example.com".to_string()];
        let url = serve(access).await;
        let start = |path: String, host: Option<&'static str>| {
            let request = browser().get(format!("{url}{path}"));
            match host {
                Some(host) => request.header("host", host),
                None => request,
            }
            .send()
        };

        let moved = start(FLOW_PATH.to_string(), None).await.unwrap();
        assert_eq!(moved.status(), 303);
        assert_eq!(
            moved.headers()["location"],
            format!("https://console.example.com{FLOW_PATH}?{FLOW_MOVED}")
        );
        assert_eq!(stored_cookies(&moved), "");

        // There, and behind a proxy that rewrites `Host`.
        for (path, host) in [
            (FLOW_PATH.to_string(), Some("Console.example.com")),
            (format!("{FLOW_PATH}?{FLOW_MOVED}"), None),
        ] {
            let started = start(path, host).await.unwrap();
            let to = started.headers()["location"].to_str().unwrap();
            assert!(to.contains("/realms/orangu/auth?"), "{to}");
            let cookie = started.headers()["set-cookie"].to_str().unwrap();
            assert!(cookie.ends_with("; Secure"), "{cookie}");
        }

        let direct = browser()
            .post(format!("{url}/api/sign-in"))
            .header("origin", &url)
            .json(&serde_json::json!({ "password": "secret" }))
            .send()
            .await
            .unwrap();
        assert_eq!(direct.status(), 204);
        let cookie = direct.headers()["set-cookie"].to_str().unwrap();
        assert!(!cookie.contains("Secure"), "{cookie}");
    }

    #[tokio::test]
    async fn an_open_console_still_refuses_other_sites() {
        let url = serve(access(None)).await;
        let client = reqwest::Client::new();
        let sessions = format!("{url}/api/sessions");

        assert_eq!(client.get(&url).send().await.unwrap().status(), 200);
        let own = client.delete(&sessions).header("origin", &url);
        assert_eq!(own.send().await.unwrap().status(), 200);

        let foreign = client
            .delete(&sessions)
            .header("origin", "http://evil.example");
        assert_eq!(foreign.send().await.unwrap().status(), 403);
        let rebound = client.get(&sessions).header("host", "evil.example:8200");
        let rebound = rebound.send().await.unwrap();
        assert_eq!(rebound.status(), 403);
        assert!(rebound.text().await.unwrap().contains("allowed_hosts"));
    }

    #[tokio::test]
    async fn a_listener_behind_the_host_check_alone_names_its_own_section() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

        let hosts = Hosts::new("prometheus", &["stats.example.com".to_string()]);
        let app = protect_hosts(
            Router::new().route("/metrics", get(|| async { "up 1" })),
            Arc::new(hosts),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });

        let client = reqwest::Client::new();
        let get = |host: &str| {
            client
                .get(format!("http://{addr}/metrics"))
                .header("host", host)
                .send()
        };
        for good in ["127.0.0.1:8300", "stats.example.com"] {
            assert_eq!(get(good).await.unwrap().status(), 200, "{good}");
        }
        let refused = get("evil.example:8300").await.unwrap();
        assert_eq!(refused.status(), 403);
        assert!(refused.text().await.unwrap().contains("[prometheus]"));

        // A probe over HTTP/1.0 that names no host.
        let mut probe = tokio::net::TcpStream::connect(addr).await.unwrap();
        probe
            .write_all(b"GET /metrics HTTP/1.0\r\n\r\n")
            .await
            .unwrap();
        let mut answer = String::new();
        probe.read_to_string(&mut answer).await.unwrap();
        assert!(answer.contains("200 OK"), "{answer}");
    }

    #[test]
    fn the_cookie_is_secure_over_tls() {
        let mut access = access(Some("secret"));
        let page = |origin: &'static str| {
            HeaderMap::from_iter([(header::ORIGIN, HeaderValue::from_static(origin))])
        };
        assert!(!access.page_secure(&HeaderMap::new()));
        assert!(!access.page_secure(&page("http://192.168.1.5:8200")));
        assert!(access.page_secure(&page("https://console.example.com")));
        access.secure = true;
        assert!(access.page_secure(&HeaderMap::new()));
        assert!(!access.set_cookie("x", 1, false).contains("Secure"));
        assert!(access.set_cookie("x", 1, true).contains("; Secure"));
    }
}
