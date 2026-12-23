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

//! Data sources: what a virtual model attaches to a request.
//!
//! A source answers a search text with passages. Each kind is a module here,
//! compiled in and named by [`SourceKind`]. Each
//! `[virtual:<kind>:<name>]` section of `orangu-server.conf` is one instance of it,
//! read by [`SourceSection::parse`] and turned into a provider by
//! [`SourceSection::build`].

use std::collections::HashMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, bail};

pub mod directory;
pub mod mcp;
pub mod memory;
pub mod postgresql;
pub mod prometheus;
pub mod semantic;
pub mod token;
mod words;

use crate::secrets;
pub use crate::virtual_model::SourceKind;

/// A provider's answer in progress.
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Something a virtual model reads passages from.
pub trait DataSource: Send + Sync {
    /// Whether the source is reachable and readable. Run once, at startup.
    fn check(&self) -> BoxFuture<'_, Result<()>>;

    /// The passages that answer `query`, best first, at most `query.limit`.
    ///
    /// An error's text is logged at the default level, so it must not quote
    /// the query or a passage.
    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>>;
}

/// What a request searches a source for.
#[derive(Debug, Clone)]
pub struct Query {
    pub text: String,
    pub limit: usize,
}

/// One piece of a source's content.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Passage {
    /// Where it is from: a file's path under the root, or what a query names.
    pub source: String,
    pub title: Option<String>,
    pub text: String,
}

/// What the header of every data source section starts with:
/// `[virtual:<kind>:<name>]`.
const SECTION: &str = "virtual";

/// Whether a configuration section with this header is a data source's,
/// however the rest of it reads.
pub fn is_section(header: &str) -> bool {
    header.split(':').next().map(str::trim) == Some(SECTION)
}

/// The header a data source would have, when `header` is one without what it
/// starts with: `directory`, or `directory:policies`.
pub fn intended_section(header: &str) -> Option<String> {
    let (kind, name) = header.split_once(':').unwrap_or((header, ""));
    let kind = SourceKind::parse(kind.trim()).ok()?;
    let name = Some(name.trim()).filter(|name| !name.is_empty());
    Some(format!("{SECTION}:{kind}:{}", name.unwrap_or("main")))
}

/// One data source section of the configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceSection {
    /// What the source is called: `directory:policies` for the section
    /// `[virtual:directory:policies]`.
    pub name: String,
    pub configuration: SourceConfiguration,
}

impl SourceSection {
    /// Reads the section with this header, one [`is_section`] holds for.
    pub fn parse(header: &str, values: HashMap<String, String>) -> Result<Self> {
        let mut parts = header.splitn(3, ':').map(str::trim).skip(1);
        let (kind, name) = (parts.next(), parts.next());
        let (Some(kind), Some(name)) = (kind, name.filter(|name| !name.is_empty())) else {
            bail!("[{header}]: a data source is written [{SECTION}:<kind>:<name>]");
        };
        let kind = SourceKind::parse(kind).with_context(|| format!("[{header}]"))?;
        let name = format!("{kind}:{name}");
        let configuration = SourceConfiguration::parse(&format!("{SECTION}:{name}"), kind, values)?;
        Ok(Self {
            name,
            configuration,
        })
    }

    pub fn kind(&self) -> SourceKind {
        self.configuration.kind()
    }

    /// The section's header.
    pub fn header(&self) -> String {
        format!("{SECTION}:{}", self.name)
    }

    /// The provider the section describes, as
    /// [`build`](SourceConfiguration::build) makes it.
    pub fn build(&self, data: &Path) -> Result<Arc<dyn DataSource>> {
        self.configuration.build(&self.name, data)
    }
}

/// The settings of one data source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceConfiguration {
    /// `[virtual:directory:<name>]`
    Directory {
        model: String,
        path: PathBuf,
        /// The server that embeds, to search by meaning too.
        embeddings: Option<semantic::Embeddings>,
    },
    /// `[virtual:postgresql:<name>]`
    Postgresql {
        model: String,
        /// The connection URL, its password encrypted.
        url: String,
        query: String,
    },
    /// `[virtual:mcp:<name>]`
    Mcp {
        model: String,
        /// The section of the MCP server to ask.
        server: String,
        /// That server's endpoint, once the configuration has been matched
        /// up; empty until then.
        endpoint: String,
        tool: String,
        /// The tool's argument that takes the search text.
        argument: String,
        /// The one that takes how many passages are wanted, if any does.
        limit_argument: Option<String>,
        /// The server's bearer token, encrypted.
        token: Option<String>,
    },
    /// `[virtual:prometheus:<name>]`
    Prometheus {
        model: String,
        /// The address of the metrics themselves, `/metrics` and all.
        url: String,
        /// The endpoint's bearer token, encrypted.
        token: Option<String>,
    },
}

impl SourceConfiguration {
    /// Reads the keys of the section `name`. A missing or unknown key is an
    /// error that names it.
    fn parse(name: &str, kind: SourceKind, mut values: HashMap<String, String>) -> Result<Self> {
        if kind == SourceKind::Mcp && values.contains_key("endpoint") {
            bail!(
                "[{name}] is a data source and has no endpoint: give the MCP server a section of \
                 another name, and name that section as [{name}].server"
            );
        }
        let optional = |values: &mut HashMap<String, String>, key: &str| {
            values
                .remove(key)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
        };
        let (mut argument, mut limit_argument, mut token) = (None, None, None);
        if kind == SourceKind::Mcp {
            argument = optional(&mut values, "argument");
            limit_argument = optional(&mut values, "limit_argument");
        }
        if matches!(kind, SourceKind::Mcp | SourceKind::Prometheus) {
            token = optional(&mut values, "token");
        }
        // The other keys mean nothing without a server, and are refused as
        // unknown.
        let mut embeddings = None;
        if kind == SourceKind::Directory
            && let Some(endpoint) = optional(&mut values, "embeddings")
        {
            embeddings = Some(semantic::Embeddings {
                endpoint,
                model: optional(&mut values, "embeddings_model").unwrap_or_default(),
                key: optional(&mut values, "embeddings_key"),
            });
        }
        let mut required = |key: &str| {
            values
                .remove(key)
                .map(|value| value.trim().to_string())
                .filter(|value| !value.is_empty())
                .ok_or_else(|| anyhow!("[{name}].{key} must be set"))
        };
        let configuration = match kind {
            SourceKind::Directory => SourceConfiguration::Directory {
                model: required("model")?,
                path: expand_tilde(&required("path")?),
                embeddings,
            },
            SourceKind::Postgresql => SourceConfiguration::Postgresql {
                model: required("model")?,
                url: required("url")?,
                query: required("query")?,
            },
            SourceKind::Mcp => SourceConfiguration::Mcp {
                model: required("model")?,
                server: required("server")?,
                endpoint: String::new(),
                tool: required("tool")?,
                argument: argument.unwrap_or_else(|| "query".to_string()),
                limit_argument,
                token,
            },
            SourceKind::Prometheus => SourceConfiguration::Prometheus {
                model: required("model")?,
                url: required("url")?,
                token,
            },
        };
        if let Some(key) = values.keys().min() {
            bail!("[{name}].{key} is not a setting of this section");
        }
        if let SourceConfiguration::Postgresql { url, .. } = &configuration {
            postgresql::check_url(url).with_context(|| format!("[{name}]"))?;
        }
        if let Some((setting, token)) = configuration.token() {
            token::check(setting, token).with_context(|| format!("[{name}]"))?;
        }
        Ok(configuration)
    }

    pub fn kind(&self) -> SourceKind {
        match self {
            SourceConfiguration::Directory { .. } => SourceKind::Directory,
            SourceConfiguration::Postgresql { .. } => SourceKind::Postgresql,
            SourceConfiguration::Mcp { .. } => SourceKind::Mcp,
            SourceConfiguration::Prometheus { .. } => SourceKind::Prometheus,
        }
    }

    /// The bearer token these settings hold, and what it is called in them.
    fn token(&self) -> Option<(&'static str, &str)> {
        let (setting, token) = match self {
            SourceConfiguration::Directory { embeddings, .. } => {
                ("embeddings_key", &embeddings.as_ref()?.key)
            }
            SourceConfiguration::Postgresql { .. } => return None,
            SourceConfiguration::Mcp { token, .. }
            | SourceConfiguration::Prometheus { token, .. } => ("token", token),
        };
        Some((setting, token.as_deref()?))
    }

    /// The virtual model file this source feeds, as the section spells it.
    pub fn model(&self) -> &str {
        match self {
            SourceConfiguration::Directory { model, .. }
            | SourceConfiguration::Postgresql { model, .. }
            | SourceConfiguration::Mcp { model, .. }
            | SourceConfiguration::Prometheus { model, .. } => model,
        }
    }

    /// Whether both read from the same place: one directory, however its path
    /// is spelled, one database URL, one MCP server, or one metrics URL. Two sections may not,
    /// whatever else they set.
    pub fn reads_same(&self, other: &Self) -> bool {
        use SourceConfiguration::{Directory, Mcp, Postgresql, Prometheus};
        let canonical = |path: &PathBuf| std::fs::canonicalize(path).unwrap_or(path.clone());
        match (self, other) {
            (Directory { path: a, .. }, Directory { path: b, .. }) => canonical(a) == canonical(b),
            (Postgresql { url: a, .. }, Postgresql { url: b, .. }) => postgresql::same_url(a, b),
            (Mcp { endpoint: a, .. }, Mcp { endpoint: b, .. }) => {
                a.trim_end_matches('/') == b.trim_end_matches('/')
            }
            (Prometheus { url: a, .. }, Prometheus { url: b, .. }) => prometheus::same_url(a, b),
            _ => false,
        }
    }

    /// The provider these settings describe, for a source called `name`.
    /// `data` is where it may keep
    /// what it derives from its content. An error names the setting, and not
    /// the section, which the caller knows.
    fn build(&self, name: &str, data: &Path) -> Result<Arc<dyn DataSource>> {
        let key = secrets::key_path()?;
        let open =
            |url: &str, token: &Option<String>| token::open("token", url, token.as_deref(), &key);
        Ok(match self {
            SourceConfiguration::Directory {
                path, embeddings, ..
            } => Arc::new(directory::Directory::open(path, data, embeddings.as_ref())?),
            SourceConfiguration::Postgresql { url, query, .. } => {
                Arc::new(postgresql::Postgresql::open(url, query, &key)?)
            }
            SourceConfiguration::Mcp {
                server,
                endpoint,
                tool,
                argument,
                limit_argument,
                token,
                ..
            } => Arc::new(mcp::Mcp::new(mcp::Call {
                server: server.clone(),
                endpoint: endpoint.clone(),
                token: open(endpoint, token)?,
                tool: tool.clone(),
                argument: argument.clone(),
                limit_argument: limit_argument.clone(),
            })),
            SourceConfiguration::Prometheus { url, token, .. } => {
                let name = name.split_once(':').map_or(name, |(_, name)| name);
                Arc::new(prometheus::Prometheus::new(name, url, open(url, token)?)?)
            }
        })
    }
}

/// `~` as the home directory of whoever runs the server.
fn expand_tilde(path: &str) -> PathBuf {
    match (path.strip_prefix('~'), home::home_dir()) {
        (Some(rest), Some(home)) => home.join(rest.trim_start_matches('/')),
        _ => PathBuf::from(path),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn a_section_reads_into_its_settings() {
        let read = SourceConfiguration::parse(
            "directory",
            SourceKind::Directory,
            values(&[("model", "handbook.gguf"), ("path", "/srv/handbook")]),
        )
        .unwrap();
        assert_eq!(read.kind(), SourceKind::Directory);
        assert_eq!(read.model(), "handbook.gguf");
    }

    #[test]
    fn a_header_is_a_kind_and_a_name() {
        let parse =
            |header: &str| SourceSection::parse(header, values(&[("model", "m"), ("path", "/x")]));
        let read = parse("virtual: directory : policies ").unwrap();
        assert_eq!(read.name, "directory:policies");
        assert_eq!(read.header(), "virtual:directory:policies");
        assert_eq!(read.kind(), SourceKind::Directory);
        for header in [
            "virtual",
            "virtual:",
            "virtual:directory",
            "virtual:directory: ",
        ] {
            assert!(is_section(header), "{header}");
            let error = parse(header).unwrap_err().to_string();
            assert!(error.contains("[virtual:<kind>:<name>]"), "{error}");
        }
        let unknown = format!("{:#}", parse("virtual:postgres:main").unwrap_err());
        assert!(
            unknown.contains("unknown data source 'postgres'"),
            "{unknown}"
        );
        let error = SourceSection::parse("virtual:directory:a", values(&[("model", "m")]));
        let error = error.unwrap_err().to_string();
        assert!(error.contains("[virtual:directory:a].path"), "{error}");
        assert!(!is_section("directory") && !is_section("virtually:directory:a"));
        assert_eq!(
            intended_section("directory:a").unwrap(),
            "virtual:directory:a"
        );
        assert_eq!(intended_section("mcp").unwrap(), "virtual:mcp:main");
        assert_eq!(intended_section("docs"), None);
    }

    #[test]
    fn two_sections_read_the_same_whatever_else_they_set() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("sub")).unwrap();
        let of = |kind: SourceKind, pairs: &[(&str, &str)]| {
            let mut pairs = pairs.to_vec();
            if !pairs.iter().any(|(key, _)| *key == "model") {
                pairs.push(("model", "m"));
            }
            SourceConfiguration::parse("x", kind, values(&pairs)).unwrap()
        };
        let root = dir.path().display().to_string();
        let (sub, back) = (format!("{root}/sub"), format!("{root}/sub/.."));
        let plain = of(SourceKind::Directory, &[("path", &root)]);
        let more = [("path", &*back), ("model", "n"), ("embeddings", "http://e")];
        assert!(plain.reads_same(&of(SourceKind::Directory, &more)));
        assert!(!plain.reads_same(&of(SourceKind::Directory, &[("path", &sub)])));

        let query = |url, sql| of(SourceKind::Postgresql, &[("url", url), ("query", sql)]);
        let (one, two) = ("postgresql://r@db/a", "postgresql://r@db/b");
        assert!(query(one, "q").reads_same(&query(one, "r")));
        assert!(!query(one, "q").reads_same(&query(two, "q")));
        let tool = |at: &str, name| {
            let mut tool = of(SourceKind::Mcp, &[("server", "docs"), ("tool", name)]);
            if let SourceConfiguration::Mcp { endpoint, .. } = &mut tool {
                *endpoint = at.to_string();
            }
            tool
        };
        assert!(tool("http://a/mcp", "x").reads_same(&tool("http://a/mcp/", "y")));
        assert!(!tool("http://a/mcp", "x").reads_same(&tool("http://b/mcp", "x")));
        assert!(!tool("http://a/mcp", "x").reads_same(&plain));
        let metrics = |url| of(SourceKind::Prometheus, &[("url", url)]);
        let one = metrics("http://db1/metrics");
        assert!(one.reads_same(&metrics("HTTP://DB1:80/metrics/")));
        assert!(!one.reads_same(&metrics("http://db1:9100/metrics")));
    }

    #[test]
    fn a_missing_or_unknown_key_is_named() {
        let directory = |pairs| {
            SourceConfiguration::parse("directory", SourceKind::Directory, values(pairs))
                .unwrap_err()
                .to_string()
        };
        assert!(directory(&[("path", "/x")]).contains("[directory].model"));
        assert!(directory(&[("model", "m"), ("path", " ")]).contains("[directory].path"));
        let unknown = directory(&[("model", "m"), ("path", "/x"), ("paths", "/y")]);
        assert!(unknown.contains("[directory].paths"), "{unknown}");
        let url = SourceConfiguration::parse(
            "postgresql",
            SourceKind::Postgresql,
            values(&[("model", "m"), ("query", "SELECT 1")]),
        );
        assert!(url.unwrap_err().to_string().contains(".url must be set"));
    }

    #[test]
    fn an_embeddings_server_is_optional() {
        let parse = |more: &[(&str, &str)]| {
            let mut pairs = vec![("model", "m"), ("path", "/x")];
            pairs.extend(more);
            SourceConfiguration::parse("directory", SourceKind::Directory, values(&pairs))
        };
        let read = parse(&[("embeddings", "http://e"), ("embeddings_model", "small")]).unwrap();
        let SourceConfiguration::Directory { embeddings, .. } = read else {
            panic!("{read:?}");
        };
        assert_eq!(embeddings.unwrap().model, "small");
        let alone = parse(&[("embeddings_model", "small")]).unwrap_err();
        assert!(alone.to_string().contains("[directory].embeddings_model"));
    }

    #[test]
    fn a_token_in_plain_text_is_refused_by_name() {
        let parse = |kind, key, value| {
            let mut pairs = vec![("model", "m"), (key, value)];
            pairs.extend(match kind {
                SourceKind::Directory => vec![("path", "/x"), ("embeddings", "http://e")],
                SourceKind::Mcp => vec![("server", "docs"), ("tool", "find")],
                _ => vec![("url", "http://db1/metrics")],
            });
            SourceConfiguration::parse("x", kind, values(&pairs))
        };
        for (kind, key) in [
            (SourceKind::Directory, "embeddings_key"),
            (SourceKind::Mcp, "token"),
            (SourceKind::Prometheus, "token"),
        ] {
            assert!(parse(kind, key, "enc-v1-AAAA").is_ok());
            let error = format!("{:#}", parse(kind, key, "s3cret").unwrap_err());
            assert!(error.contains(&format!("[x]: {key}: ")), "{error}");
            assert!(!error.contains("s3cret"), "{error}");
        }
    }

    #[test]
    fn an_mcp_section_names_a_server_and_is_not_one() {
        let parse = |pairs| SourceConfiguration::parse("mcp", SourceKind::Mcp, values(pairs));
        let read = parse(&[("model", "m"), ("server", "docs"), ("tool", "find")]).unwrap();
        let SourceConfiguration::Mcp { argument, .. } = &read else {
            panic!("{read:?}");
        };
        assert_eq!(argument, "query");
        let server = parse(&[("endpoint", "http://localhost:1/mcp")]).unwrap_err();
        assert!(server.to_string().contains("another name"), "{server}");
        // The keys of one kind are not taken by another.
        let other = SourceConfiguration::parse(
            "directory",
            SourceKind::Directory,
            values(&[("model", "m"), ("path", "/x"), ("argument", "q")]),
        );
        assert!(
            other
                .unwrap_err()
                .to_string()
                .contains("[directory].argument")
        );
    }

    #[test]
    fn a_directory_that_cannot_be_read_is_named() {
        let data = tempfile::tempdir().unwrap();
        let gone = data.path().join("gone");
        let source = SourceConfiguration::Directory {
            model: "m".into(),
            path: gone.clone(),
            embeddings: None,
        };
        let error = format!(
            "{:#}",
            source.build("directory:x", data.path()).err().unwrap()
        );
        assert!(error.contains(&gone.display().to_string()), "{error}");
        assert!(error.contains("path: "), "{error}");
    }
}
