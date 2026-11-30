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

//! What a node knows of itself as a worker: how fast it runs its layers
//! ([`super::speed::measure`]) and the samples of its weights a probe
//! answer carries ([`super::identity`]).
//!
//! Both cost seconds — a 27B model's speed is timed through real layers, and
//! its samples are read from every tensor of the file — and neither is of
//! any use until another node of the channel is there to divide with. So a
//! node starts with what the start-up cache (`engine::probe_cache`) kept
//! for the same model, devices and build, and finds the rest only once a
//! peer shows itself; what it finds is kept for the next start.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, RwLock};
use std::time::Duration;

use orangu::workers::protocol::NodeSetup;

use super::speed::Speed;

/// The cache entries' names.
const SPEED: &str = "workers speed";
const CONTENT: &str = "workers content";

/// A node's own worker facts, in one place.
pub struct Facts {
    /// What the cached entries are kept under; `None` keeps nothing.
    key: Option<String>,
    /// Whether the speed is to be measured at all: not for a node sharing
    /// by memory, one configured with rates, or a model that cannot be split.
    speed_wanted: bool,
    speed: RwLock<Option<Speed>>,
    /// Held while the speed is measured, so a second caller waits for the
    /// first one's answer rather than timing the layers again.
    measuring: Mutex<()>,
    /// Whether this node holds the whole model to sample: on a channel,
    /// with every byte of the file on disk.
    content_wanted: bool,
    content: Mutex<Option<[u8; 32]>>,
    /// Signalled when the samples' hash is found.
    content_found: Condvar,
    hashing: AtomicBool,
}

impl Facts {
    /// The facts the cache holds under `key` — only those wanted.
    pub fn load(key: Option<String>, speed_wanted: bool, content_wanted: bool) -> Self {
        let kept = |what: &str| {
            key.as_deref()
                .and_then(|key| orangu::engine::probe_cache::value(what, key))
        };
        let speed = speed_wanted
            .then(|| kept(SPEED).and_then(|v| speed_from_json(&v)))
            .flatten();
        let content = content_wanted
            .then(|| kept(CONTENT).and_then(|v| content_from_json(&v)))
            .flatten();
        Self {
            key,
            speed_wanted,
            speed: RwLock::new(speed),
            measuring: Mutex::new(()),
            content_wanted,
            content: Mutex::new(content),
            content_found: Condvar::new(),
            hashing: AtomicBool::new(false),
        }
    }

    /// The speed, when known.
    pub fn speed(&self) -> Option<Speed> {
        *self.speed.read().unwrap()
    }

    /// Whether the speed is wanted and not known yet.
    pub fn speed_missing(&self) -> bool {
        self.speed_wanted && self.speed().is_none()
    }

    /// The speed, measured by `measure` now when it is wanted and not known
    /// — waiting for a measurement already running instead of starting
    /// another — and kept once found.
    pub fn ensure_speed(&self, measure: impl FnOnce() -> Option<Speed>) -> Option<Speed> {
        if !self.speed_missing() {
            return self.speed();
        }
        let _measuring = self.measuring.lock().unwrap();
        if !self.speed_missing() {
            return self.speed();
        }
        let speed = measure()?;
        *self.speed.write().unwrap() = Some(speed);
        if let Some(key) = &self.key {
            orangu::engine::probe_cache::keep_value(SPEED, key, speed_to_json(&speed));
        }
        Some(speed)
    }

    /// `base` — the node's configured setup — with the measured rates in,
    /// when there are any.
    pub fn setup(&self, base: &NodeSetup) -> NodeSetup {
        let mut setup = base.clone();
        if let Some(speed) = self.speed() {
            setup.decode_rate = speed.decode;
            setup.prompt_rate = speed.prompt;
            setup.decode_fixed_ms = speed.decode_fixed_ms;
            setup.prompt_fixed_ms = speed.prompt_fixed_ms;
        }
        setup
    }

    /// Whether this node holds the whole model to sample.
    pub fn holds_content(&self) -> bool {
        self.content_wanted
    }

    /// The samples' hash, when known; zeros until then, as for a node
    /// with part of the model.
    pub fn content(&self) -> [u8; 32] {
        self.content.lock().unwrap().unwrap_or([0; 32])
    }

    /// [`content`](Self::content), waiting up to `wait` for a hash being
    /// found — wanted, not known, and being hashed.
    pub fn content_within(&self, wait: Duration) -> [u8; 32] {
        let content = self.content.lock().unwrap();
        if content.is_some() || !self.content_wanted || !self.hashing.load(Ordering::Acquire) {
            return content.unwrap_or([0; 32]);
        }
        let (content, _) = self
            .content_found
            .wait_timeout_while(content, wait, |c| c.is_none())
            .unwrap();
        content.unwrap_or([0; 32])
    }

    /// Whether the caller is the one to hash the samples now: they are
    /// wanted, not known, and nobody is hashing them already.
    pub fn start_hashing(&self) -> bool {
        self.content_wanted
            && self.content.lock().unwrap().is_none()
            && !self.hashing.swap(true, Ordering::AcqRel)
    }

    /// The samples' hash, found by the caller [`start_hashing`] chose.
    pub fn keep_content(&self, hash: [u8; 32]) {
        let mut content = self.content.lock().unwrap();
        if content.is_some() {
            return;
        }
        *content = Some(hash);
        drop(content);
        self.content_found.notify_all();
        if let Some(key) = &self.key {
            orangu::engine::probe_cache::keep_value(CONTENT, key, content_to_json(&hash));
        }
    }
}

fn speed_to_json(speed: &Speed) -> serde_json::Value {
    serde_json::json!({
        "decode": speed.decode,
        "prompt": speed.prompt,
        "decode_fixed_ms": speed.decode_fixed_ms,
        "prompt_fixed_ms": speed.prompt_fixed_ms,
    })
}

fn speed_from_json(value: &serde_json::Value) -> Option<Speed> {
    let field = |name: &str| value[name].as_f64().map(|v| v as f32);
    let speed = Speed {
        decode: field("decode")?,
        prompt: field("prompt")?,
        decode_fixed_ms: field("decode_fixed_ms")?,
        prompt_fixed_ms: field("prompt_fixed_ms")?,
    };
    (speed.decode > 0.0 && speed.prompt > 0.0).then_some(speed)
}

fn content_to_json(hash: &[u8; 32]) -> serde_json::Value {
    serde_json::Value::String(hash.iter().map(|b| format!("{b:02x}")).collect())
}

fn content_from_json(value: &serde_json::Value) -> Option<[u8; 32]> {
    let text = value.as_str()?;
    if text.len() != 64 {
        return None;
    }
    let mut hash = [0u8; 32];
    for (i, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(text.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    (hash != [0; 32]).then_some(hash)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn speed() -> Speed {
        Speed {
            decode: 73.1,
            prompt: 1.5,
            decode_fixed_ms: 0.5,
            prompt_fixed_ms: 11.3,
        }
    }

    #[test]
    fn a_kept_speed_and_content_read_back_as_written() {
        assert_eq!(speed_from_json(&speed_to_json(&speed())), Some(speed()));
        let hash: [u8; 32] = std::array::from_fn(|i| i as u8 * 7 + 1);
        assert_eq!(content_from_json(&content_to_json(&hash)), Some(hash));
        assert_eq!(content_from_json(&serde_json::json!("00")), None);
    }

    #[test]
    fn the_speed_is_measured_once_and_only_when_wanted() {
        let facts = Facts::load(None, true, false);
        assert!(facts.speed_missing());
        assert_eq!(facts.ensure_speed(|| Some(speed())), Some(speed()));
        assert_eq!(
            facts.ensure_speed(|| panic!("measured twice")),
            Some(speed())
        );
        let base = NodeSetup::default();
        assert_eq!(facts.setup(&base).decode_rate, speed().decode);

        let unwanted = Facts::load(None, false, false);
        assert_eq!(unwanted.ensure_speed(|| panic!("not wanted")), None);
        assert_eq!(unwanted.setup(&base), base);
    }

    #[test]
    fn content_is_hashed_once_and_zero_until_then() {
        let facts = Facts::load(None, false, true);
        assert_eq!(facts.content(), [0; 32]);
        assert!(facts.start_hashing());
        assert!(!facts.start_hashing());
        let waiter = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| facts.content_within(Duration::from_secs(10)));
            facts.keep_content([9; 32]);
            waiter.join().unwrap()
        });
        assert_eq!(waiter, [9; 32]);
        assert_eq!(facts.content(), [9; 32]);
        assert_eq!(
            Facts::load(None, false, true).content_within(Duration::from_secs(10)),
            [0; 32],
            "nobody hashing: no wait"
        );
        assert!(!Facts::load(None, false, false).start_hashing());
    }
}
