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

//! Passages by meaning: the vectors an embeddings server gives a directory's
//! passages, and how close a question's own vector is to them.
//!
//! Embedding many documents takes far longer than a start or a request
//! should, so a thread of its own does it, a few passages at a time. A file
//! it has not reached yet is found by its words alone. The vectors are kept
//! on disk beside the text they belong to.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};

use crate::embeddings::client::EmbeddingClient;

/// How long a question's vector is waited for before the words decide alone.
const QUESTION_TIMEOUT_SECONDS: u64 = 3;

/// How long one batch of passages may take.
const BATCH_TIMEOUT_SECONDS: u64 = 300;

/// How long the server may take to show that it still embeds.
const PROBE_TIMEOUT: Duration = Duration::from_secs(60);

/// How long a file the server does not embed is left alone.
const RETRY: Duration = Duration::from_secs(600);

/// The passages embedded in one request.
const BATCH: usize = 8;

/// The embeddings server of a `directory` source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Embeddings {
    pub endpoint: String,
    /// The model to ask it for; a server of one model needs none.
    pub model: String,
    /// Its API key, encrypted.
    pub key: Option<String>,
}

/// A file's passages to embed.
pub(super) struct Job {
    /// The file's cache key.
    pub key: String,
    /// What the log calls the file.
    pub name: String,
    pub texts: Vec<String>,
}

/// Unit vectors, one for each passage of a file.
type Vectors = Arc<Vec<Vec<f32>>>;

pub(super) struct Semantic {
    settings: Embeddings,
    api_key: Option<String>,
    client: EmbeddingClient,
    vectors: Arc<Mutex<HashMap<String, Vectors>>>,
    jobs: mpsc::Sender<Vec<Job>>,
    /// Whether work is waiting for the thread: it needs telling only once.
    waiting: Arc<AtomicBool>,
}

impl Semantic {
    /// Starts the thread that embeds, keeping its vectors in `cache`.
    pub(super) fn start(settings: &Embeddings, cache: &Path) -> Result<Self> {
        let api_key = super::token::open(
            "embeddings_key",
            &settings.endpoint,
            settings.key.as_deref(),
            &crate::secrets::key_path()?,
        )?;
        let vectors: Arc<Mutex<HashMap<String, Vectors>>> = Arc::default();
        let waiting: Arc<AtomicBool> = Arc::default();
        let (jobs, work) = mpsc::channel::<Vec<Job>>();
        let worker = Worker {
            client: client(settings, &api_key, BATCH_TIMEOUT_SECONDS)?,
            cache: cache.to_path_buf(),
            model: suffix(settings),
            vectors: vectors.clone(),
            waiting: waiting.clone(),
        };
        std::thread::Builder::new()
            .name("datasource-embed".to_string())
            .spawn(move || worker.run(work))
            .context("starting the thread that embeds")?;
        Ok(Self {
            client: client(settings, &api_key, QUESTION_TIMEOUT_SECONDS)?,
            settings: settings.clone(),
            api_key,
            vectors,
            jobs,
            waiting,
        })
    }

    /// Whether the server embeds. Its client is this call's own: the check
    /// runs before the server has its runtime.
    pub(super) async fn check(&self) -> Result<()> {
        client(&self.settings, &self.api_key, 60)?
            .embed_one("check")
            .await
            .context("embeddings")?;
        Ok(())
    }

    /// Embeds what `files` (cache key, name and texts) has no vectors for.
    pub(super) fn request<'a, T: Iterator<Item = String>>(
        &self,
        files: impl Iterator<Item = (&'a str, &'a str, T)>,
    ) {
        if self.waiting.swap(true, Ordering::AcqRel) {
            return;
        }
        let missing: Vec<Job> = {
            let known = self.vectors.lock().unwrap_or_else(|p| p.into_inner());
            files
                .filter(|(key, _, _)| !known.contains_key(*key))
                .map(|(key, name, texts)| Job {
                    key: key.to_string(),
                    name: name.to_string(),
                    texts: texts.collect(),
                })
                .filter(|job| !job.texts.is_empty())
                .collect()
        };
        if missing.is_empty() || self.jobs.send(missing).is_err() {
            self.waiting.store(false, Ordering::Release);
        }
    }

    /// The vector of a question, or nothing when the server does not give
    /// one in time. What it says of that may quote the question, so the log
    /// does not.
    pub(super) async fn question(&self, text: &str) -> Option<Vec<f32>> {
        match self.client.embed_one(text).await {
            Ok(vector) => unit(vector),
            Err(_) => {
                log::warn!(
                    "data source directory: the embeddings server gave no vector for a question, \
                     which is searched for by its words alone"
                );
                None
            }
        }
    }

    /// The vectors of the file with the cache key `key`.
    pub(super) fn of(&self, key: &str) -> Option<Vectors> {
        let known = self.vectors.lock().unwrap_or_else(|p| p.into_inner());
        known.get(key).cloned()
    }

    /// Whether a cache file holds this server's vectors of a file in `used`.
    pub(super) fn keeps(&self, name: &str, used: impl Fn(&str) -> bool) -> bool {
        name.strip_suffix(&suffix(&self.settings)).is_some_and(used)
    }
}

fn client(
    settings: &Embeddings,
    api_key: &Option<String>,
    seconds: u64,
) -> Result<EmbeddingClient> {
    EmbeddingClient::new(
        &settings.endpoint,
        &settings.model,
        api_key.clone(),
        seconds,
    )
}

/// The end of a cache file's name: another server or model has other vectors.
fn suffix(settings: &Embeddings) -> String {
    let of = Sha256::digest(format!("{}\n{}", settings.endpoint, settings.model));
    let short: String = of[..8].iter().map(|b| format!("{b:02x}")).collect();
    format!("-{short}.vec")
}

struct Worker {
    client: EmbeddingClient,
    cache: PathBuf,
    model: String,
    vectors: Arc<Mutex<HashMap<String, Vectors>>>,
    waiting: Arc<AtomicBool>,
}

impl Worker {
    /// Works until the source is gone.
    fn run(self, work: mpsc::Receiver<Vec<Job>>) {
        let runtime = match tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime,
            Err(err) => {
                log::warn!("data source directory: nothing is embedded: {err}");
                return;
            }
        };
        // The files the server did not embed, and when, by cache key: a file
        // that changes is tried again at once.
        let mut refused: HashMap<String, Instant> = HashMap::new();
        while let Ok(jobs) = work.recv() {
            self.waiting.store(false, Ordering::Release);
            refused.retain(|_, at| at.elapsed() < RETRY);
            let mut embedded = 0;
            for job in jobs {
                if self.known(&job.key) || refused.contains_key(&job.key) {
                    continue;
                }
                match self.embed(&runtime, &job) {
                    Ok(passages) => embedded += passages,
                    // The file's own fault must not keep the others waiting.
                    Err(err) if self.answers(&runtime) => {
                        log::warn!(
                            "data source directory: {} is found by its words alone: {err:#}",
                            job.name
                        );
                        refused.insert(job.key, Instant::now());
                    }
                    Err(err) => {
                        log::warn!(
                            "data source directory: embedding stopped until the next question: \
                             {err:#}"
                        );
                        // Not at once again for the questions of an outage.
                        std::thread::sleep(Duration::from_secs(1));
                        break;
                    }
                }
            }
            if embedded > 0 {
                log::info!("data source directory: {embedded} passage(s) embedded");
            }
        }
    }

    fn known(&self, key: &str) -> bool {
        let known = self.vectors.lock().unwrap_or_else(|p| p.into_inner());
        known.contains_key(key)
    }

    /// Whether the server embeds at all, asked when it did not embed a file.
    fn answers(&self, runtime: &tokio::runtime::Runtime) -> bool {
        let probe =
            async { tokio::time::timeout(PROBE_TIMEOUT, self.client.embed_one("check")).await };
        let answer = runtime.block_on(probe).ok().and_then(Result::ok);
        answer.and_then(unit).is_some()
    }

    /// Gives a file its vectors, from the cache or the server; returns how
    /// many the server made.
    fn embed(&self, runtime: &tokio::runtime::Runtime, job: &Job) -> Result<usize> {
        let path = self.cache.join(format!("{}{}", job.key, self.model));
        let kept = std::fs::read(&path)
            .ok()
            .and_then(|bytes| read_vectors(&bytes, job.texts.len()));
        let (vectors, made) = match kept {
            Some(vectors) => (vectors, 0),
            None => {
                let mut vectors = Vec::with_capacity(job.texts.len());
                for batch in job.texts.chunks(BATCH) {
                    // The server's own words may quote a passage.
                    let of_batch = runtime
                        .block_on(self.client.embed(batch))
                        .map_err(|_| anyhow!("the embeddings server did not embed a passage"))?;
                    for vector in of_batch {
                        vectors.push(unit(vector).context("a vector of zeros")?);
                    }
                }
                if vectors.iter().any(|v| v.len() != vectors[0].len()) {
                    bail!("vectors of different lengths");
                }
                let bytes: Vec<u8> = vectors
                    .iter()
                    .flatten()
                    .flat_map(|x| x.to_le_bytes())
                    .collect();
                if let Err(err) = super::directory::keep(&path, &bytes) {
                    log::debug!("data source directory: {}: {err:#}", path.display());
                }
                let made = vectors.len();
                (vectors, made)
            }
        };
        self.vectors
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .insert(job.key.clone(), Arc::new(vectors));
        Ok(made)
    }
}

fn read_vectors(bytes: &[u8], count: usize) -> Option<Vec<Vec<f32>>> {
    let width = bytes.len().checked_div(count)?;
    if width == 0 || width % 4 != 0 || width * count != bytes.len() {
        return None;
    }
    let vector = |bytes: &[u8]| {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|x| f32::from_le_bytes(*x))
            .collect()
    };
    Some(bytes.chunks_exact(width).map(vector).collect())
}

/// `vector` at length one, so a product of two is their cosine.
fn unit(mut vector: Vec<f32>) -> Option<Vec<f32>> {
    let length = vector.iter().map(|x| x * x).sum::<f32>().sqrt();
    if !length.is_finite() || length == 0.0 {
        return None;
    }
    vector.iter_mut().for_each(|x| *x /= length);
    Some(vector)
}

/// How alike two unit vectors are; vectors of two models are not.
pub(super) fn likeness(a: &[f32], b: &[f32]) -> Option<f32> {
    (a.len() == b.len()).then(|| a.iter().zip(b).map(|(x, y)| x * y).sum())
}
