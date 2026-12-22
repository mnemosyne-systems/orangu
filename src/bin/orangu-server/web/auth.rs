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

use std::{
    collections::HashMap,
    net::{IpAddr, Ipv6Addr, SocketAddr},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, anyhow};
use axum::{
    Json, Router,
    extract::{ConnectInfo, Request, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header, uri::Authority},
    middleware::Next,
    response::{Html, IntoResponse, Response},
    routing::post,
};
use hmac::{Hmac, KeyInit, Mac};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const SIGN_IN_HTML: &str = include_str!("assets/sign-in.html");

/// How long a sign-in lasts.
const SESSION_SECONDS: u64 = 30 * 24 * 60 * 60;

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
        key: [u8; 32],
        allowed_hosts: &[String],
        port: u16,
        secure: bool,
    ) -> Self {
        Self {
            password,
            key,
            hosts: Hosts::new(crate::config::WEB_SECTION, allowed_hosts),
            cookie: format!("orangu_console_{port}"),
            secure,
            failures: Mutex::default(),
        }
    }

    /// Whether the console asks for a password.
    pub fn has_password(&self) -> bool {
        self.password.is_some()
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

    /// Whether the request carries a session, or needs none.
    fn signed_in(&self, headers: &HeaderMap) -> bool {
        let Some(password) = self.password.as_deref() else {
            return true;
        };
        headers
            .get_all(header::COOKIE)
            .iter()
            .filter_map(|v| v.to_str().ok())
            .flat_map(|v| v.split(';'))
            .filter_map(|pair| pair.trim().split_once('='))
            .filter(|(name, _)| *name == self.cookie)
            .any(|(_, value)| self.session_valid(password, value, unix_now()))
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
    fn set_cookie(&self, value: &str, max_age: u64) -> String {
        format!(
            "{}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Lax{}",
            self.cookie,
            if self.secure { "; Secure" } else { "" }
        )
    }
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
pub fn load_key() -> Result<[u8; 32]> {
    let dir = home::home_dir()
        .context("failed to resolve home directory")?
        .join(".orangu/server");
    std::fs::create_dir_all(&dir).with_context(|| format!("failed to create {}", dir.display()))?;
    load_key_from(&dir.join("console.key"))
}

fn load_key_from(path: &Path) -> Result<[u8; 32]> {
    use std::io::Write as _;

    match std::fs::read(path) {
        Ok(bytes) => {
            return bytes.try_into().map_err(|_| {
                anyhow!(
                    "{} is not a console key; delete it to have a new one made",
                    path.display()
                )
            });
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| format!("failed to read {}", path.display()));
        }
    }
    let key: [u8; 32] = rand::random();
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    options
        .open(path)
        .and_then(|mut file| file.write_all(&key))
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(key)
}

/// Puts `router` behind `access`: adds the sign-in endpoints, and checks
/// every request, theirs included.
pub fn protect(router: Router, access: Arc<Access>) -> Router {
    router
        .merge(
            Router::new()
                .route("/api/sign-in", post(sign_in))
                .route("/api/sign-out", post(sign_out))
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
    path.starts_with("/static/") || matches!(path, "/manifest.webmanifest" | "/api/sign-in")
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

async fn check(access: &Access, request: Request, next: Next) -> Response {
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
    if open_path(path) || access.signed_in(headers) {
        return next.run(request).await;
    }
    let refusal = [
        (SIGN_IN_HEADER, "required"),
        (header::CACHE_CONTROL.as_str(), "no-store"),
    ];
    if path == "/" && matches!(*request.method(), Method::GET | Method::HEAD) {
        return (StatusCode::UNAUTHORIZED, refusal, Html(SIGN_IN_HTML)).into_response();
    }
    (
        StatusCode::UNAUTHORIZED,
        refusal,
        "sign in to the console\n",
    )
        .into_response()
}

#[derive(Deserialize)]
struct SignIn {
    password: String,
}

async fn sign_in(
    State(access): State<Arc<Access>>,
    peer: Option<axum::Extension<ConnectInfo<SocketAddr>>>,
    Json(request): Json<SignIn>,
) -> Response {
    let peer = peer.map(|peer| peer.0.0.ip());
    match access.check_password(peer, &request.password, Instant::now()) {
        Ok(()) => {
            let Some(password) = access.password.as_deref() else {
                return StatusCode::NO_CONTENT.into_response();
            };
            let session = access.new_session(password, unix_now() + SESSION_SECONDS);
            (
                StatusCode::NO_CONTENT,
                [(
                    header::SET_COOKIE,
                    access.set_cookie(&session, SESSION_SECONDS),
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

async fn sign_out(State(access): State<Arc<Access>>) -> Response {
    (
        StatusCode::NO_CONTENT,
        [(header::SET_COOKIE, access.set_cookie("", 0))],
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::get;

    fn access(password: Option<&str>) -> Access {
        let mut access = Access::new(
            password.map(str::to_string),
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

    #[test]
    fn the_key_is_made_once_and_only_its_owner_can_read_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("console.key");
        let key = load_key_from(&path).unwrap();
        assert_eq!(load_key_from(&path).unwrap(), key);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        std::fs::write(&path, b"short").unwrap();
        assert!(load_key_from(&path).is_err());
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
        assert!(!access.set_cookie("x", 1).contains("Secure"));
        access.secure = true;
        assert!(access.set_cookie("x", 1).contains("; Secure"));
    }
}
