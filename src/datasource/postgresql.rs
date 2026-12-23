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

//! The `postgresql` data source: the rows a query returns.
//!
//! The query is the server's configuration. A request gives it two bound
//! parameters — `$1` the search text and `$2` the most rows wanted — and so
//! can be no SQL of its own. It runs in a read-only transaction with a
//! statement timeout, and answers with three text columns: source, title and
//! body, best first.
//!
//! The connection URL is in the configuration, with its password encrypted.
//! Neither appears in an error or a log.

use std::path::Path;
use std::str::FromStr;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use tokio::sync::Semaphore;
use tokio_postgres::error::SqlState;
use tokio_postgres::types::{ToSql, Type};
use tokio_postgres::{Client, Config, Row};

use super::{BoxFuture, DataSource, Passage, Query};
use crate::secrets;

/// How long a server is waited for, unless the URL says.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// How long one query may run on the server.
const STATEMENT_TIMEOUT: Duration = Duration::from_secs(8);

/// The connections in use at once; a further request waits for one.
const CONNECTIONS: usize = 8;

/// What the query is tried with at startup.
const PROBE: &str = "orangu";

const COLUMNS: &str = "source, title and body";

pub struct Postgresql {
    config: Config,
    query: String,
    idle: Mutex<Vec<Client>>,
    room: Semaphore,
}

/// A failure, and whether the connection it happened on is gone.
struct Failure {
    error: anyhow::Error,
    closed: bool,
}

impl Failure {
    /// What went wrong as the server names it. The message may quote the
    /// search text, so `quote` is for a text that is not a request's.
    fn new(error: tokio_postgres::Error, quote: bool) -> Self {
        // A server that ends the connection may say so before it is closed.
        let ended = [SqlState::ADMIN_SHUTDOWN, SqlState::CRASH_SHUTDOWN];
        let closed = error.is_closed() || error.code().is_some_and(|code| ended.contains(code));
        let described = match error.as_db_error() {
            Some(db) if quote => anyhow!("{} (SQLSTATE {})", db.message(), db.code().code()),
            Some(db) => {
                log::debug!("data source postgresql: {}", db.message());
                anyhow!("the query failed with SQLSTATE {}", db.code().code())
            }
            None => anyhow!("{}", with_causes(&error)),
        };
        Self {
            error: described,
            closed,
        }
    }
}

/// An error with what caused it: this client's own messages stop at "error
/// connecting to server".
fn with_causes(error: &dyn std::error::Error) -> String {
    let mut out = error.to_string();
    let mut cause = error.source();
    while let Some(next) = cause {
        let text = next.to_string();
        if !out.contains(&text) {
            out.push_str(": ");
            out.push_str(&text);
        }
        cause = next.source();
    }
    out
}

/// What a `url` that is none is refused with. The parser's own error is left
/// out: it can quote a piece of the URL.
const NOT_A_URL: &str = "url: not a PostgreSQL connection URL, as postgresql://user@host/database";

/// Reads a connection URL, and no other form a connection may be given in.
fn read(url: &str) -> Result<Config> {
    Some(url.trim())
        .filter(|url| url.starts_with("postgresql://") || url.starts_with("postgres://"))
        .and_then(|url| Config::from_str(url).ok())
        .context(NOT_A_URL)
}

/// Refuses a `url` of the configuration that is none, or that holds a
/// password in plain text.
pub(super) fn check_url(url: &str) -> Result<()> {
    match read(url)?.get_password() {
        Some(password) if !password.starts_with(secrets::PREFIX.as_bytes()) => bail!(
            "url: holds a password in plain text: run `orangu-server encrypt` with the URL \
             without it, and use the one it prints"
        ),
        _ => Ok(()),
    }
}

/// Refuses a URL [`with_password`] can put no password into.
pub fn check_for_password(url: &str) -> Result<()> {
    if read(url)?.get_password().is_some() {
        bail!("url: leave the password out, it is asked for");
    }
    if user_end(url).is_none() {
        bail!("url: name the user, as in postgresql://user@host/database");
    }
    Ok(())
}

/// `url` with `password` in it, encrypted.
pub fn with_password(url: &str, password: &str, key: &secrets::Key) -> Result<String> {
    check_for_password(url)?;
    let url = url.trim();
    let (user, rest) = url.split_at(user_end(url).context(NOT_A_URL)?);
    let password = secrets::encrypt(key, &purpose(&read(url)?), password)?;
    let user = user.trim_end_matches(':');
    Ok(format!("{user}:{password}{rest}"))
}

/// Where the user of a URL ends, when it names one: at the last `@` ahead of
/// the path.
fn user_end(url: &str) -> Option<usize> {
    let start = url.find("://")? + 3;
    let host_end = url[start..]
        .find(['/', '?'])
        .map_or(url.len(), |at| start + at);
    let at = start + url[start..host_end].rfind('@')?;
    (at > start).then_some(at)
}

/// Whom and where a password is for. It is encrypted for these alone, so in
/// a changed URL it is of no use, and is not sent to another server.
fn purpose(config: &Config) -> String {
    format!(
        "postgresql {:?} {:?} {:?} {:?}",
        config.get_user(),
        config.get_hosts(),
        config.get_hostaddrs(),
        ports(config),
    )
}

/// The ports, with the one a URL may leave out.
fn ports(config: &Config) -> &[u16] {
    match config.get_ports() {
        [] => &[5432],
        ports => ports,
    }
}

/// Whether two URLs are for the same database and user, however they are
/// spelled. Their passwords are not compared: one is encrypted differently
/// each time.
pub(super) fn same_url(a: &str, b: &str) -> bool {
    // With what a URL may leave out, as the client fills it in.
    let full = |url: &str| {
        let mut config = read(url).ok()?;
        config.password("");
        if config.get_ports().is_empty() {
            config.port(5432);
        }
        if config.get_dbname().is_none()
            && let Some(user) = config.get_user().map(str::to_string)
        {
            config.dbname(user);
        }
        Some(config)
    };
    // What is not a URL is refused where it is read.
    full(a).is_some_and(|a| full(b) == Some(a))
}

impl Postgresql {
    /// The source at a `url` of the configuration, whose password, if it has
    /// one, is encrypted with the key at `key`.
    pub fn open(url: &str, query: &str, key: &Path) -> Result<Self> {
        check_url(url)?;
        let mut source = Self::new(url.trim(), query).map_err(|_| anyhow!(NOT_A_URL))?;
        if let Some(password) = source.config.get_password() {
            let password = String::from_utf8_lossy(password);
            let key = secrets::load_key(key).context("url")?;
            let password = secrets::decrypt(&key, &purpose(&source.config), &password).context(
                "url: its password was not encrypted for this user, host and port, or with \
                 another key: run `orangu-server encrypt` again",
            )?;
            source.config.password(password);
        }
        Ok(source)
    }

    fn new(url: &str, query: &str) -> Result<Self> {
        let mut config = Config::from_str(url)?;
        if config.get_connect_timeout().is_none() {
            config.connect_timeout(CONNECT_TIMEOUT);
        }
        if config.get_application_name().is_none() {
            config.application_name("orangu-server");
        }
        Ok(Self {
            config,
            query: query.trim().trim_end_matches(';').to_string(),
            idle: Mutex::default(),
            room: Semaphore::new(CONNECTIONS),
        })
    }

    /// An idle connection that is still open.
    fn idle(&self) -> Option<Client> {
        let mut idle = self.idle.lock().unwrap_or_else(|p| p.into_inner());
        std::iter::from_fn(|| idle.pop()).find(|client| !client.is_closed())
    }

    async fn connect(&self, quote: bool) -> Result<Client> {
        let (client, connection) = self
            .config
            .connect(tls())
            .await
            .map_err(|error| Failure::new(error, quote).error)?;
        // Drives the connection until the client is dropped or the server
        // goes; either way the client says so when it is next asked.
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                log::debug!("data source postgresql: {}", with_causes(&error));
            }
        });
        Ok(client)
    }

    /// Runs the query for `text`. An idle connection the server has closed
    /// meanwhile is replaced once.
    async fn run(&self, text: &str, limit: usize, quote: bool) -> Result<Vec<Row>> {
        let _room = self.room.acquire().await?;
        if let Some(mut client) = self.idle() {
            match self.run_on(&mut client, text, limit, quote).await {
                Ok(rows) => {
                    self.keep(client);
                    return Ok(rows);
                }
                Err(failure) if failure.closed => {}
                Err(failure) => {
                    self.keep(client);
                    return Err(failure.error);
                }
            }
        }
        let mut client = self.connect(quote).await?;
        let result = self.run_on(&mut client, text, limit, quote).await;
        self.keep(client);
        result.map_err(|failure| failure.error)
    }

    fn keep(&self, client: Client) {
        if !client.is_closed() {
            self.idle
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(client);
        }
    }

    async fn run_on(
        &self,
        client: &mut Client,
        text: &str,
        limit: usize,
        quote: bool,
    ) -> Result<Vec<Row>, Failure> {
        let failed = |error| Failure::new(error, quote);
        // Dropped without a commit, the transaction is rolled back.
        let transaction = client
            .build_transaction()
            .read_only(true)
            .start()
            .await
            .map_err(failed)?;
        transaction
            .batch_execute(&format!(
                "SET LOCAL statement_timeout = {}",
                STATEMENT_TIMEOUT.as_millis()
            ))
            .await
            .map_err(failed)?;
        let statement = transaction.prepare(&self.query).await.map_err(failed)?;
        check_shape(
            statement.params(),
            statement.columns().iter().map(|column| column.type_()),
        )
        .map_err(|error| Failure {
            error,
            closed: false,
        })?;
        // PostgreSQL has no zero byte in a text.
        let text = text.replace('\0', " ");
        let limit = Limit(limit);
        let parameters: [&(dyn ToSql + Sync); 2] = [&text, &limit];
        let portal = transaction
            .bind(&statement, &parameters[..statement.params().len()])
            .await
            .map_err(failed)?;
        // The portal stops at the limit even when the query does not.
        transaction
            .query_portal(&portal, i32::try_from(limit.0).unwrap_or(i32::MAX))
            .await
            .map_err(failed)
    }
}

/// Refuses a query that does not take the search text or does not answer
/// with passages.
fn check_shape<'a>(
    parameters: &[Type],
    columns: impl ExactSizeIterator<Item = &'a Type>,
) -> Result<()> {
    match parameters {
        [text] | [text, _] if !<&str as ToSql>::accepts(text) => {
            bail!("$1 is the search text, and the query takes it as {text}")
        }
        [_, limit] if !Limit::accepts(limit) => {
            bail!("$2 is the number of rows wanted, and the query takes it as {limit}")
        }
        [_] | [_, _] => {}
        [] => bail!("the query does not use $1, the search text"),
        more => bail!(
            "the query has {} parameters; it is given $1, the search text, and $2, the number of \
             rows wanted",
            more.len()
        ),
    }
    let count = columns.len();
    if count != 3 {
        bail!("the query must return three columns, {COLUMNS}; it returns {count}");
    }
    for (column, name) in columns.zip(["source", "title", "body"]) {
        if !<&str as tokio_postgres::types::FromSql>::accepts(column) {
            bail!("the {name} column must be text, not {column}: cast it with ::text");
        }
    }
    Ok(())
}

/// The rows as passages. One without a body says nothing and is left out.
fn passages(rows: &[Row]) -> Result<Vec<Passage>> {
    rows.iter()
        .filter_map(|row| {
            let column = |at| row.try_get::<_, Option<String>>(at);
            let read = || -> Result<Option<Passage>, tokio_postgres::Error> {
                let (source, title, body) = (column(0)?, column(1)?, column(2)?);
                Ok(body
                    .filter(|body| !body.trim().is_empty())
                    .map(|text| Passage {
                        source: source.unwrap_or_else(|| "postgresql".to_string()),
                        title: title.filter(|title| !title.trim().is_empty()),
                        text,
                    }))
            };
            read().map_err(anyhow::Error::from).transpose()
        })
        .collect()
}

/// `$2` in whichever integer type the query takes it as.
#[derive(Debug)]
struct Limit(usize);

impl ToSql for Limit {
    fn to_sql(
        &self,
        ty: &Type,
        out: &mut tokio_postgres::types::private::BytesMut,
    ) -> Result<tokio_postgres::types::IsNull, Box<dyn std::error::Error + Sync + Send>> {
        match *ty {
            Type::INT2 => i16::try_from(self.0).unwrap_or(i16::MAX).to_sql(ty, out),
            Type::INT4 => i32::try_from(self.0).unwrap_or(i32::MAX).to_sql(ty, out),
            _ => i64::try_from(self.0).unwrap_or(i64::MAX).to_sql(ty, out),
        }
    }

    fn accepts(ty: &Type) -> bool {
        [Type::INT2, Type::INT4, Type::INT8].contains(ty)
    }

    tokio_postgres::types::to_sql_checked!();
}

/// TLS with the host's trusted roots, for a URL or a server that asks for it.
fn tls() -> tokio_postgres_rustls::MakeRustlsConnect {
    use tokio_rustls::rustls;
    static CONFIG: LazyLock<rustls::ClientConfig> = LazyLock::new(|| {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let mut roots = rustls::RootCertStore::empty();
        for certificate in rustls_native_certs::load_native_certs().certs {
            let _ = roots.add(certificate);
        }
        rustls::ClientConfig::builder()
            .with_root_certificates(roots)
            .with_no_client_auth()
    });
    tokio_postgres_rustls::MakeRustlsConnect::new(CONFIG.clone())
}

impl DataSource for Postgresql {
    fn check(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async {
            let rows = self.run(PROBE, 1, true).await?;
            passages(&rows)?;
            log::info!("data source postgresql: the query runs");
            Ok(())
        })
    }

    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>> {
        Box::pin(async move { passages(&self.run(&query.text, query.limit, false).await?) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A database these tests may create a schema in. Unset, as where no
    /// server runs, the tests that need one do nothing.
    const URL: &str = "ORANGU_TEST_POSTGRESQL_URL";

    /// A schema of this test's own with two tickets in it.
    struct Schema {
        url: String,
        name: String,
    }

    impl Schema {
        async fn new() -> Option<Self> {
            let url = std::env::var(URL).ok().or_else(|| {
                eprintln!("{URL} is not set: nothing tested");
                None
            })?;
            let name = format!("orangu_test_{}", uuid::Uuid::new_v4().simple());
            let schema = Self { url, name };
            schema
                .admin(&format!(
                    "CREATE SCHEMA {0};
                     CREATE TABLE {0}.tickets (id int, title text, body text);
                     INSERT INTO {0}.tickets VALUES
                       (1, 'Printer', 'The printer on floor two is jammed'),
                       (2, 'Badge', 'The badge reader rejects new badges'),
                       (3, NULL, NULL);",
                    schema.name
                ))
                .await;
            Some(schema)
        }

        async fn admin(&self, sql: &str) {
            let source = Postgresql::new(&self.url, "").unwrap();
            let client = source.connect(true).await.unwrap();
            client.batch_execute(sql).await.unwrap();
        }

        /// A source over `query`, `{t}` in it being the tickets.
        fn source(&self, query: &str) -> Postgresql {
            let query = query.replace("{t}", &format!("{}.tickets", self.name));
            // Named after the schema, so its connections can be told apart.
            let and = if self.url.contains('?') { '&' } else { '?' };
            let url = format!("{}{and}application_name={}", self.url, self.name);
            Postgresql::new(&url, &query).unwrap()
        }

        async fn drop(self) {
            self.admin(&format!("DROP SCHEMA {} CASCADE", self.name))
                .await;
        }
    }

    const SEARCH: &str = "SELECT 'ticket/' || id, title, body FROM {t} \
         WHERE to_tsvector('english', body) @@ plainto_tsquery('english', $1) LIMIT $2;";

    fn asked(text: &str, limit: usize) -> Query {
        Query {
            text: text.to_string(),
            limit,
        }
    }

    #[tokio::test]
    async fn rows_are_passages_and_sql_in_the_search_text_is_text() {
        let Some(schema) = Schema::new().await else {
            return;
        };
        let source = schema.source(SEARCH);
        source.check().await.unwrap();
        let found = source.retrieve(&asked("jammed printer", 5)).await.unwrap();
        assert_eq!(
            found,
            [Passage {
                source: "ticket/1".into(),
                title: Some("Printer".into()),
                text: "The printer on floor two is jammed".into(),
            }]
        );
        let hostile = format!("'; DROP TABLE {}.tickets; --\0", schema.name);
        assert!(
            source
                .retrieve(&asked(&hostile, 5))
                .await
                .unwrap()
                .is_empty()
        );
        assert_eq!(source.retrieve(&asked("badges", 5)).await.unwrap().len(), 1);
        // One connection served them all.
        assert_eq!(source.idle.lock().unwrap().len(), 1);
        schema.drop().await;
    }

    #[tokio::test]
    async fn a_query_that_writes_fails_and_writes_nothing() {
        let Some(schema) = Schema::new().await else {
            return;
        };
        let source = schema.source("DELETE FROM {t} WHERE body <> $1 RETURNING title, title, body");
        let error = source.check().await.unwrap_err().to_string();
        assert!(error.contains("read-only"), "{error}");
        let all = schema.source("SELECT title, title, body FROM {t} WHERE body <> $1");
        assert_eq!(all.retrieve(&asked("", 9)).await.unwrap().len(), 2);
        schema.drop().await;
    }

    #[tokio::test]
    async fn the_limit_holds_and_a_row_without_a_body_is_left_out() {
        let Some(schema) = Schema::new().await else {
            return;
        };
        // `$2` as another integer type, and not used at all.
        let typed = schema.source(
            "SELECT NULL, title, body FROM {t} WHERE $1 <> '' ORDER BY id DESC LIMIT $2::int4",
        );
        let found = typed.retrieve(&asked("x", 2)).await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].source, "postgresql");
        let unlimited = schema.source("SELECT title, title, body FROM {t} WHERE $1 <> ''");
        assert_eq!(unlimited.retrieve(&asked("x", 1)).await.unwrap().len(), 1);
        schema.drop().await;
    }

    #[tokio::test]
    async fn a_failed_request_does_not_quote_the_search_text() {
        let Some(schema) = Schema::new().await else {
            return;
        };
        let source = schema.source("SELECT title, title, body FROM {t} WHERE id = $1::text::int");
        let error = source.retrieve(&asked("walnut", 1)).await.unwrap_err();
        let error = format!("{error:#}");
        assert!(
            error.contains("22P02") && !error.contains("walnut"),
            "{error}"
        );
        schema.drop().await;
    }

    #[tokio::test]
    async fn a_connection_the_server_closed_is_replaced() {
        let Some(schema) = Schema::new().await else {
            return;
        };
        let source = schema.source(SEARCH);
        source.check().await.unwrap();
        schema
            // Only this test's, and an error when there is none to close.
            .admin(&format!(
                "SELECT 1 / count(pg_terminate_backend(pid)) FROM pg_stat_activity \
                 WHERE application_name = '{}'",
                schema.name
            ))
            .await;
        assert_eq!(source.retrieve(&asked("badges", 5)).await.unwrap().len(), 1);
        schema.drop().await;
    }

    #[test]
    fn a_password_is_taken_encrypted_only() {
        for plain in [
            "postgresql://reader:walnut@db/helpdesk",
            "postgresql://reader@db/helpdesk?password=walnut",
            "host=db user=reader password=walnut",
            "postgresql://reader:walnut@db:port/helpdesk",
        ] {
            let error = check_url(plain).unwrap_err().to_string();
            assert!(!error.contains("walnut"), "{error}");
        }
        let error = check_url("postgresql://reader:walnut@db/x").unwrap_err();
        assert!(error.to_string().contains("orangu-server encrypt"));
        check_url("postgresql://reader@db/helpdesk").unwrap();
        for refused in ["db/x", "postgresql://db/x", "postgresql://a:b@db/x"] {
            assert!(check_for_password(refused).is_err(), "{refused}");
        }
    }

    #[test]
    fn an_encrypted_password_is_for_its_user_and_host() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("secrets.key");
        let key = secrets::load_or_create_key(&path).unwrap();
        let open = |url: &str| Postgresql::open(url, "SELECT 1", &path);
        for url in [
            "postgresql://reader@db.example.com/helpdesk?sslmode=require",
            "postgres://reader@db.example.com",
            "postgresql://r%40x@%2Frun%2Fpostgresql/helpdesk",
            "postgresql://reader@db:5433?application_name=a@b",
        ] {
            let full = with_password(url, "wal:n@t/1", &key).unwrap();
            check_url(&full).unwrap();
            assert!(same_url(url, &full), "{full}");
            let source = open(&full).unwrap();
            assert_eq!(source.config.get_password(), Some(&b"wal:n@t/1"[..]));
        }
        let full = with_password("postgresql://reader@db/helpdesk", "walnut", &key).unwrap();
        // The rest of the URL may change, and the port be spelled out.
        assert!(open(&full.replace("/helpdesk", ":5432/sales?sslmode=require")).is_ok());
        for (from, to) in [
            ("reader", "writer"),
            ("@db", "@evil"),
            ("@db", "@db:5433"),
            ("/helpdesk", "/helpdesk?hostaddr=10.0.0.1"),
            ("v1-", "v1-A"),
        ] {
            let error = open(&full.replace(from, to)).err().unwrap();
            let error = format!("{error:#}");
            assert!(error.contains("encrypt` again"), "{to}: {error}");
        }
        let gone = Postgresql::open(&full, "SELECT 1", &dir.path().join("no.key"));
        let gone = format!("{:#}", gone.err().unwrap());
        assert!(gone.contains("no.key is not there"), "{gone}");
        assert!(open("postgresql://reader@db/helpdesk").is_ok());
    }

    #[test]
    fn one_url_is_the_same_however_it_is_spelled() {
        let same = |other| same_url("postgresql://reader:pw@db/helpdesk", other);
        assert!(same("postgresql://reader:other@db/helpdesk"));
        assert!(same("postgresql://reader@db/helpdesk"));
        assert!(same(" postgres://reader:pw@db/helpdesk\n"));
        assert!(same("postgresql://reader:pw@db:5432/helpdesk"));
        assert!(!same("postgresql://reader:pw@db:5433/helpdesk"));
        assert!(!same("postgresql://reader:pw@db/sales"));
        assert!(!same("postgresql://writer:pw@db/helpdesk"));
        assert!(!same_url("not a url", "not a url"));
    }

    #[test]
    fn a_query_of_another_shape_is_refused() {
        let text = [Type::TEXT, Type::TEXT, Type::VARCHAR];
        let refused = |parameters: &[Type], columns: &[Type]| {
            check_shape(parameters, columns.iter())
                .unwrap_err()
                .to_string()
        };
        assert!(check_shape(&[Type::TEXT, Type::INT4], text.iter()).is_ok());
        assert!(check_shape(&[Type::TEXT], text.iter()).is_ok());
        assert!(refused(&[], &text).contains("$1"));
        assert!(refused(&[Type::INT4, Type::INT8], &text).contains("int4"));
        assert!(refused(&[Type::TEXT, Type::TEXT], &text).contains("$2"));
        assert!(refused(&[Type::TEXT, Type::INT8, Type::TEXT], &text).contains("3 parameters"));
        assert!(refused(&[Type::TEXT], &text[..2]).contains("three columns"));
        let number = refused(&[Type::TEXT], &[Type::INT4, Type::TEXT, Type::TEXT]);
        assert!(
            number.contains("source") && number.contains("::text"),
            "{number}"
        );
    }

    #[tokio::test]
    async fn a_url_is_never_in_an_error() {
        // Nothing listens on port 1.
        let url = "postgresql://someone:walnut@127.0.0.1:1/things";
        let source = Postgresql::new(url, "SELECT 1").unwrap();
        let refused = format!("{:#}", source.check().await.unwrap_err());
        assert!(
            !refused.contains("walnut") && !refused.contains("someone"),
            "{refused}"
        );
    }
}
