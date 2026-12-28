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

//! Passages by their words: what a text is found by, and which texts a
//! question's words fit best.

use std::collections::{HashMap, HashSet};

/// The distinct words of a query that are ranked by.
const MAX_QUERY_TERMS: usize = 256;

/// BM25's term-frequency saturation and length normalisation.
const K1: f64 = 1.2;
const B: f64 = 0.75;

/// Fewer passages than this are few: what most of them have may be what the
/// question is about.
const FEW_PASSAGES: usize = 10;

/// The words of a question that name nothing. In a few passages, or in short
/// ones, they would otherwise count as rare.
pub(super) const FILLER: &[&str] = &[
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

/// The words of one passage.
pub(super) struct Terms {
    /// `(hash of the word, times it appears)`, by hash.
    counts: Vec<(u64, u32)>,
    length: u32,
}

impl Terms {
    /// The words of `texts`, each counted as often as its text's weight.
    pub(super) fn of(texts: &[(&str, u32)]) -> Self {
        let mut counts: HashMap<u64, u32> = HashMap::new();
        let mut length = 0;
        for (text, weight) in texts {
            for word in words(text) {
                *counts.entry(word).or_default() += weight;
                length += weight;
            }
        }
        let mut counts: Vec<(u64, u32)> = counts.into_iter().collect();
        counts.sort_unstable();
        Self { counts, length }
    }

    fn count(&self, term: u64) -> u32 {
        self.counts
            .binary_search_by_key(&term, |(t, _)| *t)
            .map_or(0, |at| self.counts[at].1)
    }
}

/// A text's words, hashed: runs of letters and digits in lower case, and for
/// a script written without spaces every pair of neighbouring characters.
pub(super) fn words(text: &str) -> Vec<u64> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut previous: Option<char> = None;
    let mut alone = false;
    let end = |word: &mut String, out: &mut Vec<u64>| {
        if !word.is_empty() {
            out.push(hash(word));
            word.clear();
        }
    };
    let single = |previous: Option<char>, alone: bool, out: &mut Vec<u64>| {
        if let Some(c) = previous.filter(|_| alone) {
            out.push(hash(&c.to_string()));
        }
    };
    for c in text.chars() {
        if is_unspaced(c) {
            end(&mut word, &mut out);
            match previous {
                Some(before) => {
                    out.push(hash(&format!("{before}{c}")));
                    alone = false;
                }
                None => alone = true,
            }
            previous = Some(c);
            continue;
        }
        single(previous.take(), alone, &mut out);
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        } else {
            end(&mut word, &mut out);
        }
    }
    single(previous, alone, &mut out);
    end(&mut word, &mut out);
    out
}

/// Han, Hiragana, Katakana and Thai.
fn is_unspaced(c: char) -> bool {
    matches!(c,
        '\u{0e00}'..='\u{0e7f}'
        | '\u{3040}'..='\u{30ff}'
        | '\u{3400}'..='\u{4dbf}'
        | '\u{4e00}'..='\u{9fff}'
        | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{3134f}')
}

fn hash(word: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = rustc_hash::FxHasher::default();
    word.hash(&mut hasher);
    hasher.finish()
}

/// Which of `chunks` share words with `query`, the best first, by BM25.
pub(super) fn by_words(chunks: &[&Terms], query: &str) -> Vec<usize> {
    let mut seen = HashSet::new();
    let mut terms = words(query);
    terms.retain(|term| seen.insert(*term));
    terms.truncate(MAX_QUERY_TERMS);

    if chunks.is_empty() || terms.is_empty() {
        return Vec::new();
    }
    let total = chunks.len() as f64;
    let average = chunks.iter().map(|c| c.length as f64).sum::<f64>() / total;
    let mut found: Vec<(u64, usize)> = terms
        .into_iter()
        .map(|term| {
            let having = chunks.iter().filter(|c| c.count(term) > 0).count();
            (term, having)
        })
        .filter(|(_, having)| *having > 0)
        .collect();
    let filler: HashSet<u64> = FILLER.iter().map(|word| hash(word)).collect();
    if found.iter().any(|(term, _)| !filler.contains(term)) {
        found.retain(|(term, _)| !filler.contains(term));
    }
    // A word most passages have says nothing about which one is meant. On its
    // own it would make every passage an answer to every question.
    if chunks.len() >= FEW_PASSAGES && found.iter().any(|(_, having)| having * 2 <= chunks.len()) {
        found.retain(|(_, having)| having * 2 <= chunks.len());
    }
    let mut scored: Vec<(f64, usize)> = chunks
        .iter()
        .enumerate()
        .filter_map(|(at, chunk)| {
            let score: f64 = found
                .iter()
                .map(|&(term, having)| {
                    let times = chunk.count(term) as f64;
                    let having = having as f64;
                    let rarity = (1.0 + (total - having + 0.5) / (having + 0.5)).ln();
                    let long = 1.0 - B + B * chunk.length as f64 / average.max(1.0);
                    rarity * times * (K1 + 1.0) / (times + K1 * long)
                })
                .sum();
            (score > 0.0).then_some((score, at))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, at)| at).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found(passages: &[(&str, &str)], question: &str) -> Vec<usize> {
        let terms: Vec<Terms> = passages
            .iter()
            .map(|(title, text)| Terms::of(&[(title, 2), (text, 1)]))
            .collect();
        by_words(&terms.iter().collect::<Vec<_>>(), question)
    }

    #[test]
    fn a_few_passages_are_found_by_what_most_of_them_have() {
        let question = "How long is parental leave?";
        let short = [
            ("", "Parental leave: 26 weeks."),
            ("", "HR handles parental leave."),
            ("", "Coffee is free."),
        ];
        assert_eq!(found(&short, question), [0, 1]);
        let mut sections = vec![
            ("Parental leave", "Parental leave is 26 weeks."),
            (
                "Parental leave",
                "Ask HR for parental leave 8 weeks before.",
            ),
            ("Canteen", "A long table is in the hall. How is the food?"),
        ];
        assert_eq!(found(&sections, question), [0, 1, 2]);
        // Nothing but filler is still searched for.
        assert_eq!(found(&short, "What is there?"), [2]);
        // In many passages, a word most of them have is left out.
        sections.extend([("Parental leave", "Forms."); 8]);
        assert_eq!(found(&sections, question), [2]);
    }
}
