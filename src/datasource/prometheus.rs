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

//! The `prometheus` data source: what a `/metrics` endpoint says right now.
//!
//! Every question reads the endpoint again, and each metric that fits the
//! question is one passage: what it is, and its series with their values. A
//! histogram's buckets mean little one by one, so a series of one is told as
//! its count, its average and a few quantiles.

use std::collections::{HashMap, HashSet};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use reqwest::{Client, Url, header};

use super::words::{Terms, by_words, words};
use super::{BoxFuture, DataSource, Passage, Query};

/// How long one reading may take: less than a request waits for a source.
const TIMEOUT: Duration = Duration::from_secs(8);

/// The largest answer read.
const MAX_BYTES: usize = 32 * 1024 * 1024;

/// The series of one metric a passage holds.
const MAX_SERIES: usize = 20;

/// The words of a question that name nothing. A metric's description is one
/// short sentence, where they would otherwise count as rare.
const FILLER: &[&str] = &[
    "a",
    "about",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "could",
    "current",
    "currently",
    "did",
    "do",
    "does",
    "for",
    "from",
    "give",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "many",
    "me",
    "much",
    "my",
    "now",
    "of",
    "on",
    "or",
    "please",
    "right",
    "show",
    "so",
    "tell",
    "that",
    "the",
    "there",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "which",
    "with",
    "you",
    "your",
];

pub struct Prometheus {
    /// What the passages say they are from, ahead of the metric.
    name: String,
    url: Url,
    token: Option<String>,
    client: Client,
}

/// Whether two addresses are one, however they are spelled.
pub(super) fn same_url(a: &str, b: &str) -> bool {
    let plain = |url: &str| {
        let mut url = Url::parse(url).ok()?;
        url.set_fragment(None);
        let path = url.path().trim_end_matches('/').to_string();
        url.set_path(&path);
        Some(url)
    };
    // What is not a URL is refused where it is used.
    a == b || plain(a).is_some_and(|a| plain(b) == Some(a))
}

impl Prometheus {
    pub fn new(name: &str, url: &str, token: Option<String>) -> Result<Self> {
        // None of these quotes the URL, which may hold a secret.
        let url = Url::parse(url)
            .ok()
            .filter(|url| matches!(url.scheme(), "http" | "https"))
            .context("url: not an address that starts with http:// or https://")?;
        if !url.username().is_empty() || url.password().is_some() {
            bail!("url: must not hold a user or a password");
        }
        Ok(Self {
            name: name.to_string(),
            url,
            token,
            // Each reading has a connection of its own: the first is made
            // before the server has its runtime, and most are far apart.
            client: Client::builder()
                .timeout(TIMEOUT)
                .pool_max_idle_per_host(0)
                .build()?,
        })
    }

    async fn read(&self) -> Result<String> {
        let mut request = self
            .client
            .get(self.url.clone())
            .header(header::ACCEPT, "text/plain;version=0.0.4,*/*;q=0.1");
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let mut response = request.send().await.map_err(reqwest::Error::without_url)?;
        if !response.status().is_success() {
            bail!("the endpoint answered {}", response.status());
        }
        let mut body = Vec::new();
        while let Some(part) = response
            .chunk()
            .await
            .map_err(reqwest::Error::without_url)?
        {
            if body.len() + part.len() > MAX_BYTES {
                bail!("the endpoint answers with more than {MAX_BYTES} bytes");
            }
            body.extend_from_slice(&part);
        }
        Ok(String::from_utf8_lossy(&body).into_owned())
    }

    async fn ask(&self, query: Option<&Query>) -> Result<Vec<Passage>> {
        let text = self.read().await?;
        let (name, query) = (self.name.clone(), query.cloned());
        tokio::task::spawn_blocking(move || {
            let metrics = parse(&text);
            if metrics.is_empty() {
                bail!("the answer holds no metrics: url must be that of the /metrics endpoint");
            }
            Ok(query.map_or_else(Vec::new, |query| search(&metrics, &name, &query)))
        })
        .await?
    }
}

impl DataSource for Prometheus {
    fn check(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move { self.ask(None).await.map(|_| ()).context("url") })
    }

    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>> {
        Box::pin(self.ask(Some(query)))
    }
}

/// One metric and its series.
#[derive(Default)]
struct Metric {
    name: String,
    help: String,
    kind: String,
    series: Vec<Series>,
}

type Labels = Vec<(String, String)>;

/// What one set of labels has. A histogram's and a summary's are told from
/// several samples, and have no `value`.
#[derive(Default)]
struct Series {
    labels: Labels,
    value: Option<f64>,
    count: Option<f64>,
    sum: Option<f64>,
    /// `(upper bound, observations up to it)`.
    buckets: Vec<(f64, f64)>,
    quantiles: Vec<(String, f64)>,
}

/// Reads the text exposition format, and OpenMetrics where it differs. A
/// line that is neither a sample nor a description is skipped.
fn parse(text: &str) -> Vec<Metric> {
    // A web page's style sheet has lines that read as samples.
    if text.trim_start().starts_with('<') {
        return Vec::new();
    }
    let mut metrics: Vec<Metric> = Vec::new();
    let mut by_name: HashMap<String, usize> = HashMap::new();
    let mut by_labels: HashMap<(usize, Labels), usize> = HashMap::new();
    for line in text.lines().map(str::trim) {
        if let Some(comment) = line.strip_prefix('#') {
            let mut words = comment.trim_start().splitn(3, char::is_whitespace);
            let (what, name) = (words.next(), words.next().unwrap_or_default());
            if !matches!(what, Some("HELP" | "TYPE")) || !is_name(name) {
                continue;
            }
            let said = words.next().unwrap_or_default().trim();
            let (_, metric) = metrics_at(&mut metrics, &mut by_name, name);
            match what {
                Some("HELP") => metric.help = unescape(said),
                _ => metric.kind = said.to_ascii_lowercase(),
            }
            continue;
        }
        let Some((name, mut labels, value)) = sample(line) else {
            continue;
        };
        // A sample belongs to the metric described under its name, or under
        // its name without the part that says which of its samples it is.
        let (of, part) = ["_bucket", "_sum", "_count", "_total", "_created"]
            .into_iter()
            .filter(|_| !by_name.contains_key(name))
            .find_map(|part| {
                let of = name.strip_suffix(part)?;
                let kind = &metrics[*by_name.get(of)?].kind;
                let has = match part {
                    "_bucket" => kind == "histogram",
                    "_sum" | "_count" => kind == "histogram" || kind == "summary",
                    "_total" => kind == "counter",
                    _ => matches!(kind.as_str(), "counter" | "histogram" | "summary"),
                };
                has.then_some((of, part))
            })
            .unwrap_or((name, ""));
        if part == "_created" {
            continue;
        }
        let (at, metric) = metrics_at(&mut metrics, &mut by_name, of);
        let mut take = |label: &str| {
            let at = labels.iter().position(|(name, _)| name == label)?;
            Some(labels.remove(at).1)
        };
        let bound = (part == "_bucket").then(|| take("le")).flatten();
        let quantile = (part.is_empty() && metric.kind == "summary")
            .then(|| take("quantile"))
            .flatten();
        let series = *by_labels.entry((at, labels)).or_insert_with_key(|key| {
            metric.series.push(Series {
                labels: key.1.clone(),
                ..Series::default()
            });
            metric.series.len() - 1
        });
        let series = &mut metric.series[series];
        match (part, quantile) {
            ("_bucket", _) => {
                if let Some(Ok(bound)) = bound.map(|bound| bound.parse()) {
                    series.buckets.push((bound, value));
                }
            }
            ("_sum", _) => series.sum = Some(value),
            ("_count", _) => series.count = Some(value),
            (_, Some(quantile)) => series.quantiles.push((quantile, value)),
            _ => series.value = Some(value),
        }
    }
    metrics.retain(|metric| !metric.series.is_empty());
    metrics
}

/// The metric called `name`, there from now on, and its place.
fn metrics_at<'a>(
    metrics: &'a mut Vec<Metric>,
    by_name: &mut HashMap<String, usize>,
    name: &str,
) -> (usize, &'a mut Metric) {
    let at = *by_name.entry(name.to_string()).or_insert_with(|| {
        metrics.push(Metric {
            name: name.to_string(),
            ..Metric::default()
        });
        metrics.len() - 1
    });
    (at, &mut metrics[at])
}

fn is_name(text: &str) -> bool {
    text.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_' || c == ':')
        && text
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':')
}

/// `name{label="value",…} value`, whatever follows the value.
fn sample(line: &str) -> Option<(&str, Labels, f64)> {
    let end = line.find(|c: char| c == '{' || c.is_whitespace())?;
    let (name, mut rest) = line.split_at(end);
    if !is_name(name) {
        return None;
    }
    rest = rest.trim_start();
    let mut labels = Labels::new();
    if let Some(inside) = rest.strip_prefix('{') {
        rest = inside.trim_start();
        while !rest.starts_with('}') {
            let (label, after) = rest.split_once('=')?;
            let quoted = after.trim_start().strip_prefix('"')?;
            let mut escaped = false;
            let close = quoted.find(|c| {
                let closes = c == '"' && !escaped;
                escaped = c == '\\' && !escaped;
                closes
            })?;
            labels.push((label.trim().to_string(), unescape(&quoted[..close])));
            rest = quoted[close + 1..].trim_start();
            rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
        }
        rest = &rest[1..];
    }
    let value = rest.split_whitespace().next()?.parse().ok()?;
    Some((name, labels, value))
}

fn unescape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some(other) => out.push(other),
                None => out.push('\\'),
            },
            _ => out.push(c),
        }
    }
    out
}

/// The metrics that share words with the question, the best first.
fn search(metrics: &[Metric], name: &str, query: &Query) -> Vec<Passage> {
    let asked: Vec<String> = apart(&query.text)
        .split_whitespace()
        .filter(|word| !FILLER.contains(word))
        .map(singular)
        .collect();
    let terms: Vec<Terms> = metrics
        .iter()
        .map(|metric| {
            let mut seen = HashSet::new();
            let labels: Vec<&str> = metric
                .series
                .iter()
                .flat_map(|series| &series.labels)
                .flat_map(|(label, value)| [label.as_str(), value])
                .filter(|text| seen.insert(*text))
                .collect();
            // Many series are not many words about the metric: each word of
            // the labels counts once.
            let mut seen = HashSet::new();
            let labels: Vec<String> = plain(&labels.join(" "))
                .split_whitespace()
                .filter(|word| seen.insert(word.to_string()))
                .take(64)
                .map(str::to_string)
                .collect();
            Terms::of(&[
                (&plain(&metric.name), 2),
                (&plain(&metric.help), 1),
                (&labels.join(" "), 1),
            ])
        })
        .collect();
    let terms: Vec<&Terms> = terms.iter().collect();
    let asked = asked.join(" ");
    by_words(&terms, &asked)
        .into_iter()
        .take(query.limit)
        .map(|at| {
            let metric = &metrics[at];
            Passage {
                source: format!("{name}/{}", metric.name),
                title: Some(metric.help.clone()).filter(|help| !help.is_empty()),
                text: told(metric, name, &asked),
            }
        })
        .collect()
}

/// A text as words in lower case: names are taken apart at `_`, at `/`, and
/// where a capital starts a word, as in `MemFree`.
fn apart(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 8);
    let mut before = ' ';
    for c in text.chars() {
        if c.is_uppercase() && before.is_lowercase() {
            out.push(' ');
        }
        match c.is_alphanumeric() {
            true => out.extend(c.to_lowercase()),
            false => out.push(' '),
        }
        before = c;
    }
    out
}

/// A word without the `s` of a plural, so `connections` finds `connection`.
fn singular(word: &str) -> String {
    match word.strip_suffix('s') {
        Some(one) if one.chars().count() > 2 && !one.ends_with('s') => one.to_string(),
        _ => word.to_string(),
    }
}

fn plain(text: &str) -> String {
    let words: Vec<String> = apart(text).split_whitespace().map(singular).collect();
    words.join(" ")
}

/// A metric's passage: which source it is from, its type, and a line for each
/// series. Those whose labels the question names come first.
fn told(metric: &Metric, name: &str, asked: &str) -> String {
    let asked: HashSet<u64> = words(asked).into_iter().collect();
    let mut series: Vec<(usize, &Series)> = metric
        .series
        .iter()
        .map(|series| {
            let labels: HashSet<u64> = series
                .labels
                .iter()
                .flat_map(|(label, value)| words(&plain(&format!("{label} {value}"))))
                .collect();
            (labels.intersection(&asked).count(), series)
        })
        .collect();
    series.sort_by_key(|(named, _)| std::cmp::Reverse(*named));
    let kind = match metric.kind.as_str() {
        "counter" => "counter, the total since the program started",
        "histogram" | "summary" => "observations since the program started",
        "gauge" => "gauge, the value right now",
        _ => "the value right now",
    };
    let mut out = format!("{name}: {kind}.\n");
    for (_, series) in series.iter().take(MAX_SERIES) {
        let labels: Vec<String> = series
            .labels
            .iter()
            .map(|(label, value)| format!("{label}=\"{value}\""))
            .collect();
        let labels = match labels.is_empty() {
            true => metric.name.clone(),
            false => labels.join(", "),
        };
        out.push_str(&format!("{labels}: {}\n", series.told()));
    }
    if series.len() > MAX_SERIES {
        out.push_str(&format!(
            "({MAX_SERIES} of {} series are shown.)\n",
            series.len()
        ));
    }
    out.trim_end().to_string()
}

impl Series {
    fn told(&self) -> String {
        let mut parts: Vec<String> = self.value.iter().map(f64::to_string).collect();
        let count = self.count.or(self.buckets.last().map(|(_, count)| *count));
        if let Some(count) = count {
            parts.push(format!("count {count}"));
        }
        if let Some(sum) = self.sum {
            parts.push(format!("sum {sum}"));
            if let Some(count) = count.filter(|count| *count > 0.0) {
                parts.push(format!("average {}", short(sum / count)));
            }
        }
        for (name, share) in [("median", 0.5), ("95th percentile", 0.95)] {
            match quantile(&self.buckets, share) {
                Some((bound, true)) => parts.push(format!("{name} above {}", short(bound))),
                Some((value, false)) => parts.push(format!("{name} about {}", short(value))),
                None => {}
            }
        }
        for (quantile, value) in self.quantiles.iter().filter(|(_, value)| !value.is_nan()) {
            parts.push(format!("quantile {quantile} is {value}"));
        }
        parts.join(", ")
    }
}

/// The value `share` of the observations are below, taken as evenly spread
/// within its bucket, or the highest bound and `true` when it is above that.
fn quantile(buckets: &[(f64, f64)], share: f64) -> Option<(f64, bool)> {
    let mut buckets = buckets.to_vec();
    buckets.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total = buckets.last().map(|(_, count)| *count)?;
    if total.is_nan() || total <= 0.0 {
        return None;
    }
    let rank = share * total;
    let (mut low, mut below) = (None, 0.0);
    for (bound, count) in buckets {
        if count >= rank {
            if bound.is_infinite() {
                return low.map(|low| (low, true));
            }
            let low = low.unwrap_or(if bound > 0.0 { 0.0 } else { bound });
            let within = (rank - below) / (count - below);
            return Some((low + (bound - low) * within, false));
        }
        (low, below) = (Some(bound), count);
    }
    None
}

/// A number worked out here, to three digits that count.
fn short(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return value.to_string();
    }
    let digits = 2 - value.abs().log10().floor() as i32;
    if digits <= 0 {
        return format!("{value:.0}");
    }
    let text = format!("{value:.*}", digits as usize);
    text.trim_end_matches('0').trim_end_matches('.').to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, http::HeaderMap, http::StatusCode, routing::get};
    use std::sync::{Arc, Mutex};

    const PAGE: &str = r#"
# HELP node_load1 1m load average.
# TYPE node_load1 gauge
node_load1 0.42
# HELP node_memory_MemFree_bytes Memory information field MemFree_bytes.
# TYPE node_memory_MemFree_bytes gauge
node_memory_MemFree_bytes 8.3e+09
# HELP node_filesystem_avail_bytes Filesystem space available to non-root users.
# TYPE node_filesystem_avail_bytes gauge
node_filesystem_avail_bytes{device="/dev/sda1",mountpoint="/"} 100
node_filesystem_avail_bytes{device="/dev/sdb1",mountpoint="/srv/data"} 200
# HELP pg_connections Open connections.
# TYPE pg_connections gauge
pg_connections{state="idle",note="a \"b\", c\\d}"} 7 1766650000000
# HELP http_seconds How long requests took.
# TYPE http_seconds histogram
http_seconds_bucket{path="/a",le="0.1"} 50
http_seconds_bucket{path="/a",le="0.5"} 90
http_seconds_bucket{path="/a",le="+Inf"} 100
http_seconds_sum{path="/a"} 20
http_seconds_count{path="/a"} 100
"#;

    fn query(text: &str) -> Query {
        Query {
            text: text.into(),
            limit: 2,
        }
    }

    fn found(page: &str, text: &str) -> Vec<Passage> {
        search(&parse(page), "db1", &query(text))
    }

    #[test]
    fn the_metric_a_question_is_about_comes_first() {
        for (question, metric) in [
            ("What is the load average?", "node_load1"),
            ("How much memory is free?", "node_memory_MemFree_bytes"),
            (
                "how much filesystem space is available",
                "node_filesystem_avail_bytes",
            ),
            ("Is there an open connection?", "pg_connections"),
            ("node_load1", "node_load1"),
        ] {
            let found = found(PAGE, question);
            assert_eq!(found[0].source, format!("db1/{metric}"), "{question}");
        }
        assert!(found(PAGE, "What is the parental leave?").is_empty());
        let load = &found(PAGE, "load")[0];
        assert_eq!(load.title.as_deref(), Some("1m load average."));
        assert_eq!(
            load.text,
            "db1: gauge, the value right now.\nnode_load1: 0.42"
        );
        let free = &found(PAGE, "free memory")[0];
        assert!(free.text.ends_with(": 8300000000"), "{}", free.text);
    }

    #[test]
    fn labels_are_read_and_the_series_asked_for_comes_first() {
        let connections = &found(PAGE, "connections")[0].text;
        assert!(
            connections.ends_with(r#"state="idle", note="a "b", c\d}": 7"#),
            "{connections}"
        );
        let space = &found(PAGE, "filesystem space on /srv/data")[0].text;
        let first = space.lines().nth(1).unwrap();
        assert_eq!(first, r#"device="/dev/sdb1", mountpoint="/srv/data": 200"#);
    }

    #[test]
    fn a_metric_of_many_series_is_cut_and_says_so() {
        let mut page = "# TYPE jobs_total counter\n".to_string();
        for at in 0..50 {
            page.push_str(&format!("jobs_total{{queue=\"q{at}\"}} {at}\n"));
        }
        let text = &found(&page, "jobs of q42")[0].text;
        assert_eq!(text.lines().count(), MAX_SERIES + 2);
        assert!(text.contains("total since"), "{text}");
        assert!(
            text.lines()
                .nth(1)
                .unwrap()
                .starts_with("queue=\"q42\": 42")
        );
        assert!(text.ends_with("(20 of 50 series are shown.)"), "{text}");
    }

    #[test]
    fn a_histogram_is_told_by_what_its_buckets_say() {
        let text = &found(PAGE, "how long do requests take")[0].text;
        assert_eq!(
            text.lines().nth(1).unwrap(),
            "path=\"/a\": count 100, sum 20, average 0.2, median about 0.1, \
             95th percentile above 0.5"
        );
        assert_eq!(quantile(&[(1.0, 0.0), (3.0, 4.0)], 0.5), Some((2.0, false)));
        assert_eq!(quantile(&[(1.0, 0.0), (f64::INFINITY, 0.0)], 0.5), None);
        assert_eq!(quantile(&[(f64::INFINITY, 3.0)], 0.5), None);
        assert_eq!(
            [12345.6, 0.012345, 2.0].map(short),
            ["12346", "0.0123", "2"]
        );
    }

    #[test]
    fn a_summary_openmetrics_and_untyped_samples_are_read() {
        let page = "# TYPE rpc summary\nrpc{quantile=\"0.5\"} 3\nrpc{quantile=\"0.9\"} NaN\n\
                    rpc_sum 40\nrpc_count 10\n\
                    # TYPE hits counter\nhits_total 5 # {trace=\"x\"} 1\nhits_created 1.7e9\n\
                    plain 1\nother_count 2\n# EOF\n";
        let metrics = parse(page);
        let told: Vec<(&str, String)> = metrics
            .iter()
            .map(|metric| {
                assert_eq!(metric.series.len(), 1, "{}", metric.name);
                (metric.name.as_str(), metric.series[0].told())
            })
            .collect();
        let expected = [
            ("rpc", "count 10, sum 40, average 4, quantile 0.5 is 3"),
            ("hits", "5"),
            ("plain", "1"),
            ("other_count", "2"),
        ];
        assert_eq!(told, expected.map(|(name, told)| (name, told.to_string())));
        assert!(parse("\n<html><style>\npadding: 0 1rem;\n</style></html>").is_empty());
        for broken in [
            "x{",
            "x{a",
            "x{a=\"b",
            "x{a=\"b\"",
            "x{}",
            "x",
            "x{,} 1",
            "{} 1",
        ] {
            assert!(parse(broken).is_empty(), "{broken}");
        }
    }

    /// Serves what `page` holds, and tells the last `Authorization` header.
    async fn serve(page: Arc<Mutex<String>>) -> (String, Arc<Mutex<String>>) {
        let seen: Arc<Mutex<String>> = Arc::default();
        let kept = seen.clone();
        let app = Router::new().route(
            "/metrics",
            get(move |headers: HeaderMap| async move {
                let token = headers.get("authorization").and_then(|v| v.to_str().ok());
                *kept.lock().unwrap() = token.unwrap_or_default().to_string();
                let page = page.lock().unwrap().clone();
                match page.is_empty() {
                    true => (StatusCode::INTERNAL_SERVER_ERROR, "secretword".to_string()),
                    false => (StatusCode::OK, page),
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        (format!("http://{address}/metrics"), seen)
    }

    #[tokio::test]
    async fn every_question_reads_the_values_of_that_moment() {
        let page = Arc::new(Mutex::new("load 1\n".to_string()));
        let (url, token) = serve(page.clone()).await;
        let source = Prometheus::new("db1", &url, Some("t0ken".into())).unwrap();
        source.check().await.unwrap();
        assert_eq!(*token.lock().unwrap(), "Bearer t0ken");
        let value = |now: u8| format!("db1: the value right now.\nload: {now}");
        let ask = async || source.retrieve(&query("load")).await;
        assert_eq!(ask().await.unwrap()[0].text, value(1));
        *page.lock().unwrap() = "load 2\n".into();
        assert_eq!(ask().await.unwrap()[0].text, value(2));
        page.lock().unwrap().clear();
        let failed = format!("{:#}", ask().await.unwrap_err());
        assert!(failed.contains("500"), "{failed}");
        assert!(!failed.contains("secretword"), "{failed}");
    }

    #[tokio::test]
    async fn an_address_without_metrics_is_refused() {
        let refused = |url: &str| Prometheus::new("x", url, None).err().unwrap().to_string();
        assert!(refused("db1:9100/metrics").contains("http://"));
        assert!(!refused("http://me:pa55@db1/metrics").contains("pa55"));
        let page = Arc::new(Mutex::new("<html>hello</html>".to_string()));
        let (url, _) = serve(page).await;
        let source = Prometheus::new("x", &url, None).unwrap();
        let error = format!("{:#}", source.check().await.unwrap_err());
        assert!(error.contains("no metrics"), "{error}");
        let gone = Prometheus::new("x", "http://127.0.0.1:1/metrics?key=pa55", None).unwrap();
        let error = format!("{:#}", gone.check().await.unwrap_err());
        assert!(!error.contains("pa55"), "{error}");
    }
}
