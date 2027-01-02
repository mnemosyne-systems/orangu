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

//! Signing in to the console through Keycloak: the OpenID Connect
//! authorization code flow with PKCE.
//!
//! The tokens come from Keycloak's own token endpoint, over TLS, never from
//! the browser. OpenID Connect Core 3.1.3.7 lets that connection vouch for
//! them in place of their signature, so only their claims are checked here.

use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use base64::{Engine as _, engine::general_purpose::URL_SAFE_NO_PAD};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::OnceCell;

use crate::config::{KeycloakConfiguration, sent_in_clear};

const TIMEOUT: Duration = Duration::from_secs(10);
/// How far Keycloak's clock may be behind this machine's.
const CLOCK_SKEW: u64 = 60;
const MAX_NAME_CHARS: usize = 100;

pub struct Keycloak {
    pub config: KeycloakConfiguration,
    client: reqwest::Client,
    endpoints: OnceCell<Endpoints>,
}

#[derive(Clone, Debug, Deserialize)]
struct Endpoints {
    issuer: String,
    authorization_endpoint: String,
    token_endpoint: String,
    end_session_endpoint: Option<String>,
}

/// What the callback needs to know of the sign-in it completes.
#[derive(Serialize, Deserialize)]
pub struct Flow {
    pub state: String,
    pub redirect_uri: String,
    pub expires: u64,
    nonce: String,
    verifier: String,
}

/// Who signed in.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Person {
    pub id: String,
    pub name: String,
    pub admin: bool,
}

#[derive(Debug)]
pub enum Failure {
    /// Keycloak knows the user, who may not use this console.
    NotAllowed(String),
    Broken(anyhow::Error),
}

impl From<anyhow::Error> for Failure {
    fn from(err: anyhow::Error) -> Self {
        Self::Broken(err)
    }
}

impl Keycloak {
    pub fn new(config: KeycloakConfiguration) -> Self {
        Self {
            config,
            client: reqwest::Client::builder()
                .timeout(TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .unwrap_or_default(),
            endpoints: OnceCell::new(),
        }
    }

    /// Fetched at the first sign-in, so that the server starts without
    /// Keycloak; a failure is not kept.
    async fn endpoints(&self) -> Result<&Endpoints> {
        self.endpoints
            .get_or_try_init(|| async {
                let issuer = self.config.issuer();
                let url = format!("{issuer}/.well-known/openid-configuration");
                let endpoints: Endpoints = self
                    .client
                    .get(&url)
                    .send()
                    .await
                    .and_then(|res| res.error_for_status())
                    .with_context(|| format!("failed to reach {url}"))?
                    .json()
                    .await
                    .with_context(|| format!("{url} is not an OpenID configuration"))?;
                if endpoints.issuer != issuer {
                    bail!(
                        "Keycloak calls itself {}, not {issuer}: set [keycloak].url to the \
                         address it goes by",
                        endpoints.issuer
                    );
                }
                if sent_in_clear(&endpoints.token_endpoint) {
                    bail!(
                        "Keycloak's token endpoint is {}, which is not https://: have the proxy \
                         in front of Keycloak tell it the scheme",
                        endpoints.token_endpoint
                    );
                }
                Ok(endpoints)
            })
            .await
    }

    /// Where to send the browser, and what to keep until it is back.
    pub async fn start(&self, redirect_uri: String, expires: u64) -> Result<(String, Flow)> {
        let endpoints = self.endpoints().await?;
        let flow = Flow {
            state: random(),
            redirect_uri,
            expires,
            nonce: random(),
            verifier: random(),
        };
        let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(flow.verifier.as_bytes()));
        let url = with_query(
            &endpoints.authorization_endpoint,
            &[
                ("response_type", "code"),
                ("scope", "openid profile"),
                ("client_id", &self.config.client_id),
                ("redirect_uri", &flow.redirect_uri),
                ("state", &flow.state),
                ("nonce", &flow.nonce),
                ("code_challenge", &challenge),
                ("code_challenge_method", "S256"),
            ],
        )?;
        Ok((url, flow))
    }

    pub async fn finish(&self, flow: &Flow, code: &str, now: u64) -> Result<Person, Failure> {
        let endpoints = self.endpoints().await?;
        let mut form = vec![
            ("grant_type", "authorization_code"),
            ("code", code),
            ("redirect_uri", flow.redirect_uri.as_str()),
            ("client_id", self.config.client_id.as_str()),
            ("code_verifier", flow.verifier.as_str()),
        ];
        if let Some(secret) = &self.config.client_secret {
            form.push(("client_secret", secret));
        }
        let response = self
            .client
            .post(&endpoints.token_endpoint)
            .header(
                reqwest::header::CONTENT_TYPE,
                "application/x-www-form-urlencoded",
            )
            .body(encoded(&form))
            .send()
            .await
            .context("failed to reach Keycloak's token endpoint")?;
        let status = response.status();
        let tokens: Value = response
            .json()
            .await
            .with_context(|| format!("Keycloak's token endpoint answered {status}"))?;
        if !status.is_success() {
            return Err(anyhow!(
                "Keycloak's token endpoint answered {status}: {} {}",
                tokens["error"].as_str().unwrap_or_default(),
                tokens["error_description"].as_str().unwrap_or_default()
            )
            .into());
        }
        let id = tokens["id_token"]
            .as_str()
            .and_then(claims)
            .context("Keycloak sent no ID token")?;
        self.check(&id, &endpoints.issuer, &flow.nonce, now)?;
        let access = tokens["access_token"]
            .as_str()
            .and_then(claims)
            .unwrap_or_default();
        self.person(&id, &access)
    }

    fn check(&self, id: &Value, issuer: &str, nonce: &str, now: u64) -> Result<()> {
        let client = self.config.client_id.as_str();
        if id["iss"] != issuer {
            bail!("the ID token is from another issuer");
        }
        let audience = match &id["aud"] {
            Value::Array(all) => all.iter().any(|aud| aud == client),
            aud => aud == client,
        };
        if !audience || id.get("azp").is_some_and(|azp| azp != client) {
            bail!("the ID token is for another client");
        }
        if id["exp"]
            .as_u64()
            .is_none_or(|exp| exp.saturating_add(CLOCK_SKEW) <= now)
        {
            bail!("the ID token has expired");
        }
        if id["nonce"] != nonce {
            bail!("the ID token belongs to another sign-in");
        }
        Ok(())
    }

    fn person(&self, id: &Value, access: &Value) -> Result<Person, Failure> {
        let subject = id["sub"]
            .as_str()
            .filter(|sub| !sub.is_empty())
            .context("the ID token names no user")?;
        let name: String = ["name", "preferred_username"]
            .iter()
            .find_map(|key| id[*key].as_str().filter(|name| !name.trim().is_empty()))
            .unwrap_or(subject)
            .chars()
            .take(MAX_NAME_CHARS)
            .collect();
        let has = |role: &Option<String>| {
            role.as_deref().is_some_and(|role| {
                [id, access]
                    .iter()
                    .any(|token| has_role(token, &self.config.client_id, role))
            })
        };
        let admin = has(&self.config.admin_role);
        if self.config.role.is_some() && !admin && !has(&self.config.role) {
            return Err(Failure::NotAllowed(name));
        }
        Ok(Person {
            id: subject.to_string(),
            name,
            admin,
        })
    }

    /// Where signing out of Keycloak itself happens.
    pub async fn sign_out_url(&self, back_to: &str) -> Result<Option<String>> {
        self.endpoints()
            .await?
            .end_session_endpoint
            .as_deref()
            .map(|endpoint| {
                with_query(
                    endpoint,
                    &[
                        ("client_id", &self.config.client_id),
                        ("post_logout_redirect_uri", back_to),
                    ],
                )
            })
            .transpose()
    }
}

/// Whether `token` holds `role`, as a role of the realm or of `client`.
fn has_role(token: &Value, client: &str, role: &str) -> bool {
    [
        &token["realm_access"]["roles"],
        &token["resource_access"][client]["roles"],
    ]
    .iter()
    .filter_map(|roles| roles.as_array())
    .flatten()
    .any(|held| held == role)
}

/// The claims of a JWT, whose signature is not looked at.
fn claims(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    serde_json::from_slice(&URL_SAFE_NO_PAD.decode(payload).ok()?).ok()
}

fn random() -> String {
    URL_SAFE_NO_PAD.encode(rand::random::<[u8; 32]>())
}

fn with_query(url: &str, pairs: &[(&str, &str)]) -> Result<String> {
    let mut url = reqwest::Url::parse(url).with_context(|| format!("'{url}' is not a URL"))?;
    url.query_pairs_mut().extend_pairs(pairs);
    Ok(url.into())
}

fn encoded(pairs: &[(&str, &str)]) -> String {
    with_query("http://form.invalid/", pairs)
        .ok()
        .and_then(|url| url.split_once('?').map(|(_, query)| query.to_string()))
        .unwrap_or_default()
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::json;

    pub fn config(url: &str) -> KeycloakConfiguration {
        KeycloakConfiguration {
            url: url.to_string(),
            realm: "orangu".to_string(),
            client_id: "console".to_string(),
            client_secret: Some("s3cret & more".to_string()),
            role: Some("user".to_string()),
            admin_role: Some("admin".to_string()),
            console_url: None,
        }
    }

    fn keycloak() -> Keycloak {
        Keycloak::new(config("https://sso.example.com"))
    }

    const ISSUER: &str = "https://sso.example.com/realms/orangu";

    fn id_token() -> Value {
        json!({
            "iss": ISSUER, "aud": "console", "azp": "console", "exp": 1_000,
            "nonce": "n", "sub": "u-1", "name": "Ada",
        })
    }

    #[test]
    fn only_a_fresh_token_for_this_client_and_sign_in_is_taken() {
        let keycloak = keycloak();
        let check = |id: &Value, now| keycloak.check(id, ISSUER, "n", now);
        assert!(check(&id_token(), 999).is_ok());
        assert!(check(&id_token(), 1_000 + CLOCK_SKEW).is_err());
        let mut several = id_token();
        several["aud"] = json!(["account", "console"]);
        assert!(check(&several, 999).is_ok());

        for (key, value) in [
            ("iss", json!("https://sso.example.com/realms/other")),
            ("aud", json!("other")),
            ("aud", json!(["other"])),
            ("aud", Value::Null),
            ("azp", json!("other")),
            ("nonce", json!("other")),
            ("nonce", Value::Null),
            ("exp", Value::Null),
        ] {
            let mut bad = id_token();
            bad[key] = value.clone();
            assert!(check(&bad, 999).is_err(), "{key} = {value}");
        }
    }

    #[test]
    fn roles_of_the_realm_and_of_this_client_count() {
        let keycloak = keycloak();
        let person = |access: Value| keycloak.person(&id_token(), &access);
        let user = person(json!({"realm_access": {"roles": ["user"]}})).unwrap();
        assert_eq!((user.name.as_str(), user.admin), ("Ada", false));
        let admin = json!({"resource_access": {"console": {"roles": ["admin"]}}});
        assert!(person(admin).unwrap().admin);

        for none in [
            json!({}),
            Value::Null,
            json!({"realm_access": {"roles": ["users"]}}),
            json!({"resource_access": {"other": {"roles": ["user", "admin"]}}}),
        ] {
            assert!(matches!(person(none), Err(Failure::NotAllowed(_))));
        }
    }

    #[test]
    fn without_role_settings_everyone_is_let_in_and_nobody_is_admin() {
        let mut keycloak = keycloak();
        keycloak.config.role = None;
        keycloak.config.admin_role = None;
        let access = json!({"realm_access": {"roles": ["admin"]}});
        assert!(!keycloak.person(&id_token(), &access).unwrap().admin);
    }

    #[tokio::test]
    async fn a_token_endpoint_without_tls_is_refused() {
        use axum::{Json, Router, routing::get};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let keycloak = Keycloak::new(config(&format!(
            "http://{}",
            listener.local_addr().unwrap()
        )));
        let issuer = keycloak.config.issuer();
        let endpoints = json!({
            "issuer": issuer,
            "authorization_endpoint": format!("{issuer}/auth"),
            "token_endpoint": "http://sso.example.com/realms/orangu/token",
        });
        let app = Router::new().route(
            "/realms/orangu/.well-known/openid-configuration",
            get(async move || Json(endpoints)),
        );
        tokio::spawn(async move { axum::serve(listener, app).await });
        let err = keycloak.endpoints().await.unwrap_err().to_string();
        assert!(err.contains("http://sso.example.com"), "{err}");
    }
}
