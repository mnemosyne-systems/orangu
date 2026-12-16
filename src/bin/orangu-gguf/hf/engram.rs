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
//! What an Engram checkpoint's hashing is computed from, worked out from its
//! configuration and tokenizer as the model's own code does: the checkpoint
//! holds the tables, not how a token finds its row in them.
//!
//! - **The token map.** The hash is over a compressed vocabulary in which
//!   tokens that read alike — by case, accents, width or surrounding space —
//!   are one entry ([`token_map`]).
//! - **The bucket counts.** Every head of every n-gram order has a prime
//!   number of rows, no prime used twice ([`primes`]).
//! - **The multipliers.** One odd number per position of the n-gram, drawn
//!   from a random generator seeded by the layer ([`multipliers`]).

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, anyhow, bail};
use serde_json::Value;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::is_combining_mark;

/// Whether `n` is prime.
fn is_prime(n: u64) -> bool {
    if n < 4 {
        return n >= 2;
    }
    !n.is_multiple_of(2)
        && (3..)
            .step_by(2)
            .take_while(|d| d * d <= n)
            .all(|d| !n.is_multiple_of(d))
}

/// The bucket counts of `layers` layers, each `(ngram - 1) * heads` long:
/// for every n-gram order, the first `heads` primes from `vocab` up that no
/// head before has.
pub fn primes(layers: usize, ngram: usize, heads: usize, vocab: u64) -> Vec<Vec<u64>> {
    let mut seen = HashSet::new();
    (0..layers)
        .map(|_| {
            let mut sizes = Vec::with_capacity(ngram.saturating_sub(1) * heads);
            for _ in 1..ngram {
                let mut at = vocab;
                for _ in 0..heads {
                    while !is_prime(at) || seen.contains(&at) {
                        at += 1;
                    }
                    seen.insert(at);
                    sizes.push(at);
                    at += 1;
                }
            }
            sizes
        })
        .collect()
}

/// The generator the multipliers are drawn from: a 128-bit congruential
/// state with a permuted 64-bit output (PCG64), seeded from an integer.
struct Pcg64 {
    state: u128,
    increment: u128,
}

impl Pcg64 {
    const MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

    fn new(seed: u64) -> Self {
        let words = seed_words(seed);
        let wide = |at: usize| (u128::from(words[at]) << 64) | u128::from(words[at + 1]);
        let mut rng = Self {
            state: 0,
            increment: (wide(2) << 1) | 1,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(wide(0));
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next(&mut self) -> u64 {
        self.step();
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }

    /// A number below `bound`, each as likely as any other: the top half of
    /// a 128-bit product, drawn again where the bottom half is one of the few
    /// that would favour some numbers.
    fn below(&mut self, bound: u64) -> u64 {
        let uneven = bound.wrapping_neg() % bound;
        loop {
            let product = u128::from(self.next()) * u128::from(bound);
            if product as u64 >= uneven {
                return (product >> 64) as u64;
            }
        }
    }
}

/// The four 64-bit words a seed is spread over before it seeds a generator.
fn seed_words(seed: u64) -> [u64; 4] {
    const POOL: usize = 4;
    let mut constant = 0x43b0_d7e5u32;
    let mut hash = |value: u32| {
        let value = value ^ constant;
        constant = constant.wrapping_mul(0x931e_8875);
        let value = value.wrapping_mul(constant);
        value ^ (value >> 16)
    };
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0].map(&mut hash);
    for from in 0..POOL {
        for to in 0..POOL {
            if from != to {
                let mixed = pool[to]
                    .wrapping_mul(0xca01_f9dd)
                    .wrapping_sub(hash(pool[from]).wrapping_mul(0x4973_f715));
                pool[to] = mixed ^ (mixed >> 16);
            }
        }
    }
    let mut constant = 0x8b51_f9ddu32;
    let mut word = |i: usize| {
        let value = pool[i % POOL] ^ constant;
        constant = constant.wrapping_mul(0x58f3_8ded);
        let value = value.wrapping_mul(constant);
        u64::from(value ^ (value >> 16))
    };
    std::array::from_fn(|i| {
        let low = word(2 * i);
        low | (word(2 * i + 1) << 32)
    })
}

/// The multipliers of one layer's hash, one per position of the n-gram: odd,
/// and small enough that one times a compressed token id fits 63 bits.
pub fn multipliers(layer: usize, ngram: usize, compressed_vocab: usize) -> Result<Vec<u64>> {
    let bound = (i64::MAX as u64)
        .checked_div(compressed_vocab as u64)
        .map(|b| b / 2)
        .filter(|&b| b > u64::from(u32::MAX))
        .ok_or_else(|| anyhow!("a compressed vocabulary of {compressed_vocab} cannot be hashed"))?;
    let mut rng = Pcg64::new(10007 * layer as u64);
    Ok((0..ngram).map(|_| rng.below(bound) * 2 + 1).collect())
}

/// The text two tokens must share to be one entry of the compressed
/// vocabulary: compatibility forms composed, then taken apart, the accents
/// dropped, in lower case, each run of spaces and line breaks one space, and
/// none at either end. A token that is all space is one space.
fn normalized(text: &str) -> String {
    let composed: String = text.nfkc().collect();
    let lower: String = composed
        .nfd()
        .filter(|&c| !is_combining_mark(c))
        .flat_map(char::to_lowercase)
        .collect();
    let mut out = String::with_capacity(lower.len());
    let mut in_run = false;
    for c in lower.chars() {
        let space = matches!(c, ' ' | '\t' | '\r' | '\n');
        if !space {
            out.push(c);
        } else if !in_run {
            out.push(' ');
        }
        in_run = space;
    }
    if out == " " {
        return out;
    }
    out.trim().to_string()
}

/// Each token's entry in the compressed vocabulary, numbered as they first
/// appear, and how many there are. `tokenizer` is `tokenizer.json`; a token
/// that is not whole text is an entry of its own.
pub fn token_map(tokenizer: &Value) -> Result<(Vec<u32>, usize)> {
    let mut by_id: HashMap<u64, &str> = HashMap::new();
    for (text, id) in tokenizer["model"]["vocab"]
        .as_object()
        .context("tokenizer.json has no vocab")?
    {
        by_id.insert(id.as_u64().context("a token has no id")?, text);
    }
    for entry in tokenizer["added_tokens"].as_array().into_iter().flatten() {
        if let (Some(id), Some(text)) = (entry["id"].as_u64(), entry["content"].as_str()) {
            by_id.insert(id, text);
        }
    }
    let byte_of: HashMap<char, u8> = orangu::engine::tokenizer::byte_to_unicode_table()
        .into_iter()
        .zip(0..=255u8)
        .collect();
    let mut entries: HashMap<String, u32> = HashMap::new();
    let mut map = Vec::with_capacity(by_id.len());
    for id in 0..by_id.len() as u64 {
        let Some(&token) = by_id.get(&id) else {
            bail!("the tokenizer has {} tokens and none is {id}", by_id.len());
        };
        // A token with a character outside the byte alphabet is its own text.
        let bytes: Option<Vec<u8>> = token.chars().map(|c| byte_of.get(&c).copied()).collect();
        let text = match bytes {
            Some(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            None => token.to_string(),
        };
        let key = if text.contains('\u{fffd}') {
            token.to_string()
        } else {
            Some(normalized(&text))
                .filter(|t| !t.is_empty())
                .unwrap_or(text)
        };
        let next = entries.len() as u32;
        map.push(*entries.entry(key).or_insert(next));
    }
    Ok((map, entries.len()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_constants_are_the_published_ones() {
        // DeepSeek-V4.1-Flash: layers 1 and 14, up to four tokens, eight
        // heads each, 99,092 entries in the compressed vocabulary.
        assert_eq!(
            multipliers(1, 4, 99092).unwrap(),
            [
                76632096046245,
                4839876093313,
                35959672319349,
                73987337458391
            ]
        );
        assert_eq!(
            multipliers(14, 4, 99092).unwrap(),
            [
                67716810739261,
                51510806800915,
                30921347202721,
                82619226485591
            ]
        );
        let sizes = primes(2, 4, 8, 16_000_000);
        assert_eq!(
            sizes[0][..8],
            [
                16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183
            ]
        );
        let rows: Vec<u64> = sizes.iter().map(|s| s.iter().sum()).collect();
        assert_eq!(rows, [384_006_168, 384_016_682]);
    }

    #[test]
    fn tokens_that_read_alike_share_an_entry() {
        let tokenizer = serde_json::json!({
            "model": {"vocab": {
                "The": 0, "\u{120}the": 1, "th\u{c3}\u{a9}": 2, "\u{120}": 3, "\u{10a}\u{10a}": 4, "\u{c3}": 5
            }},
            "added_tokens": [
                {"id": 6, "content": "<\u{ff5c}THE\u{ff5c}>"},
                {"id": 7, "content": "<|the|>"}
            ]
        });
        let (map, entries) = token_map(&tokenizer).unwrap();
        assert_eq!(map, [0, 0, 0, 1, 1, 2, 3, 3]);
        assert_eq!(entries, 4);
    }
}
