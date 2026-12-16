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

//! Which documents are nearly the same.
//!
//! Two documents are as alike as the share of their shingles they have in
//! common: the runs of [`SHINGLE`] words of either, counted once (the Jaccard
//! index). Space does not count, so a file that was only indented again is a
//! copy.
//!
//! Comparing every pair is out of the question, so each document has a
//! signature — the least value of each of [`BANDS`] × [`ROWS`] hashes over its
//! shingles, which two documents share as often as they are alike — and only
//! documents with a whole band of it in common are looked at (MinHash and
//! locality-sensitive hashing). A signature proposes and never decides: the
//! shingles themselves are compared before a document is called a copy.

use rustc_hash::FxHashMap;

/// Words in a shingle.
const SHINGLE: usize = 5;
/// Bands of a signature, and the values in each. Of two documents 0.8 alike
/// one pair in 20,000 has no band in common, at 0.7 one in 100.
const BANDS: usize = 25;
const ROWS: usize = 5;
const VALUES: usize = BANDS * ROWS;
/// The least likeness the bands find reliably.
pub const LEAST: f64 = 0.7;
/// How far below what is asked for a signature's estimate may be and the
/// shingles are still compared: about three standard deviations.
pub const SLACK: f64 = 0.12;
/// Documents looked at for one band's value. Boilerplate that thousands of
/// files share would otherwise compare each with all.
const LOOKED_AT: usize = 512;

pub type Signature = [u32; VALUES];

/// A document's shingles, as sorted hashes, each once.
pub fn shingles(text: &str) -> Vec<u64> {
    let mut words = [0u64; SHINGLE];
    let mut n = 0usize;
    let mut out = Vec::with_capacity(text.len() / 5);
    let mut push = |word: u64| {
        words[n % SHINGLE] = word;
        n += 1;
        if n >= SHINGLE {
            out.push(joined((0..SHINGLE).map(|i| words[(n + i) % SHINGLE])));
        }
    };
    let mut word: Option<u64> = None;
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            word = Some(mixed(word.unwrap_or(0), c as u64));
            continue;
        }
        if let Some(word) = word.take() {
            push(word);
        }
        if !c.is_whitespace() {
            push(mixed(1, c as u64));
        }
    }
    if let Some(word) = word {
        push(word);
    }
    // Too short for a shingle: all of it is one.
    if (1..SHINGLE).contains(&n) {
        out.push(joined(words[..n].iter().copied()));
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn mixed(a: u64, b: u64) -> u64 {
    (a.rotate_left(5) ^ b).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn joined(words: impl Iterator<Item = u64>) -> u64 {
    let x = words.fold(0, mixed);
    let x = (x ^ (x >> 32)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
    x ^ (x >> 32)
}

/// The least of every hash over `shingles`, or `None` without any.
pub fn signature(shingles: &[u64]) -> Option<Box<Signature>> {
    if shingles.is_empty() {
        return None;
    }
    // Fixed, so that the same files are copies of each other on every run.
    let factor: [u32; VALUES] =
        std::array::from_fn(|i| (joined([i as u64, 1].into_iter())) as u32 | 1);
    let offset: [u32; VALUES] = std::array::from_fn(|i| joined([i as u64, 2].into_iter()) as u32);
    let mut least = Box::new([u32::MAX; VALUES]);
    for &shingle in shingles {
        let x = (shingle >> 32) as u32;
        for i in 0..VALUES {
            least[i] = least[i].min(x.wrapping_mul(factor[i]).wrapping_add(offset[i]));
        }
    }
    Some(least)
}

/// How alike two documents are, by their shingles.
pub fn likeness(a: &[u64], b: &[u64]) -> f64 {
    let (mut i, mut j, mut both) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        both += usize::from(x == y);
        i += usize::from(x <= y);
        j += usize::from(y <= x);
    }
    let either = a.len() + b.len() - both;
    if either == 0 {
        1.0
    } else {
        both as f64 / either as f64
    }
}

/// The documents kept so far, found by what they have in common.
pub struct Index {
    /// The last document with each band's value.
    last: FxHashMap<(u8, u64), u32>,
    signatures: Vec<Signature>,
    /// For each document and band, the one before it with the same value.
    before: Vec<[u32; BANDS]>,
    /// The caller's number for each document.
    names: Vec<usize>,
}

const NONE: u32 = u32::MAX;

impl Index {
    pub fn new() -> Self {
        Index {
            last: FxHashMap::default(),
            signatures: Vec::new(),
            before: Vec::new(),
            names: Vec::new(),
        }
    }

    fn band(signature: &Signature, band: usize) -> (u8, u64) {
        let values = &signature[band * ROWS..(band + 1) * ROWS];
        (band as u8, joined(values.iter().map(|&v| u64::from(v))))
    }

    /// The documents that look at least `least` like this one, each with how
    /// alike the signatures make them, the most alike first.
    pub fn candidates(&self, signature: &Signature, least: f64) -> Vec<(f64, usize)> {
        let mut found: Vec<u32> = Vec::new();
        for band in 0..BANDS {
            let mut at = self.last.get(&Self::band(signature, band)).copied();
            for _ in 0..LOOKED_AT {
                let Some(n) = at.filter(|&n| n != NONE) else {
                    break;
                };
                found.push(n);
                at = Some(self.before[n as usize][band]);
            }
        }
        found.sort_unstable();
        found.dedup();
        let mut close: Vec<(usize, u32)> = found
            .into_iter()
            .map(|n| {
                let theirs = &self.signatures[n as usize];
                let same = signature.iter().zip(theirs.iter()).filter(|(a, b)| a == b);
                (same.count(), n)
            })
            .filter(|&(same, _)| same as f64 >= least * VALUES as f64)
            .collect();
        close.sort_unstable_by_key(|&(same, n)| (std::cmp::Reverse(same), n));
        close
            .into_iter()
            .map(|(same, n)| (same as f64 / VALUES as f64, self.names[n as usize]))
            .collect()
    }

    pub fn insert(&mut self, name: usize, signature: Box<Signature>) {
        let n = self.names.len() as u32;
        let before = std::array::from_fn(|band| {
            self.last
                .insert(Self::band(&signature, band), n)
                .unwrap_or(NONE)
        });
        self.before.push(before);
        self.signatures.push(*signature);
        self.names.push(name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(range: std::ops::Range<usize>) -> String {
        range.map(|i| format!("word{i} ")).collect()
    }

    #[test]
    fn likeness_is_the_share_of_runs_of_words_in_common() {
        let of = |a: &str, b: &str| likeness(&shingles(a), &shingles(b));
        assert_eq!(of("fn a() { b }", "fn  a()\n{\n\tb\n}"), 1.0);
        assert_eq!(of("one two", "one two"), 1.0);
        assert_eq!(of("one two", "two one"), 0.0);
        // 96 runs each; a word changed in the middle is in five of them.
        let a = words(0..100);
        let b = a.replace("word50 ", "other ");
        assert!((of(&a, &b) - 91.0 / 101.0).abs() < 1e-12);
        assert_eq!(of(&a, &words(200..300)), 0.0);
        assert!(shingles(" \n\t").is_empty() && signature(&[]).is_none());
        // The same word over and over is one run.
        assert_eq!(shingles(&"a ".repeat(50)).len(), 1);
    }

    /// Every pair as alike as asked for is proposed, and the estimate keeps
    /// out those far from it.
    #[test]
    fn near_copies_are_proposed_and_others_are_not() {
        let mut index = Index::new();
        let text = |i: usize| words(i * 1000..i * 1000 + 400);
        for i in 0..200 {
            index.insert(i, signature(&shingles(&text(i))).unwrap());
        }
        for i in 0..200 {
            // One word in 60 changed: about 0.85 alike.
            let near: String = text(i)
                .split_inclusive(' ')
                .enumerate()
                .map(|(n, w)| {
                    if n % 60 == 30 {
                        "new ".into()
                    } else {
                        w.to_string()
                    }
                })
                .collect();
            let near = shingles(&near);
            let alike = likeness(&near, &shingles(&text(i)));
            assert!((0.8..0.9).contains(&alike), "{alike}");
            let found = index.candidates(&signature(&near).unwrap(), 0.8 - SLACK);
            assert_eq!(found.len(), 1);
            assert!(found[0].1 == i && (found[0].0 - alike).abs() < SLACK);
            // Half of it is another document's.
            let half = words(i * 1000..i * 1000 + 200) + &words(900_000..900_200);
            let half = signature(&shingles(&half)).unwrap();
            assert!(index.candidates(&half, 0.8 - SLACK).is_empty());
        }
    }
}
