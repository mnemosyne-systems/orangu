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

//! A data source held in memory: passages given at construction, searched by
//! the words they share with the query. For tests of what attaches passages.

use std::sync::Mutex;

use anyhow::{Result, anyhow};

use super::{BoxFuture, DataSource, Passage, Query};

#[derive(Default)]
pub struct Memory {
    passages: Mutex<Vec<Passage>>,
    failure: Mutex<Option<String>>,
    asked: Mutex<Vec<String>>,
}

impl Memory {
    pub fn new(passages: Vec<Passage>) -> Self {
        Self {
            passages: Mutex::new(passages),
            ..Default::default()
        }
    }

    /// Replaces the content.
    pub fn set(&self, passages: Vec<Passage>) {
        *self.passages.lock().unwrap() = passages;
    }

    /// Makes every later query fail with `message`, or succeed again.
    pub fn fail(&self, message: Option<&str>) {
        *self.failure.lock().unwrap() = message.map(str::to_string);
    }

    /// The search text of every query so far.
    pub fn asked(&self) -> Vec<String> {
        self.asked.lock().unwrap().clone()
    }
}

impl DataSource for Memory {
    fn check(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>> {
        Box::pin(async move {
            self.asked.lock().unwrap().push(query.text.clone());
            if let Some(message) = &*self.failure.lock().unwrap() {
                return Err(anyhow!("{message}"));
            }
            let words: Vec<String> = words(&query.text).collect();
            Ok(self
                .passages
                .lock()
                .unwrap()
                .iter()
                .filter(|p| self::words(&p.text).any(|w| words.contains(&w)))
                .take(query.limit)
                .cloned()
                .collect())
        })
    }
}

fn words(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
}
