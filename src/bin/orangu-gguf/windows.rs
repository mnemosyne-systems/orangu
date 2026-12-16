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

//! Which window of the token stream a sequence trains on.
//!
//! A pass over the corpus cuts the stream into windows that follow one
//! another and visits each once, in an order the seed gives. The stream is
//! read as a ring that starts somewhere else every pass, so the cuts fall on
//! other tokens each time, and the few tokens a whole number of windows
//! leaves over are others too.
//!
//! Where a manifest weighs its sources ([`Mix`]), what is drawn equally often
//! is a ring of its own, with passes of its own, and the rings take turns in
//! proportion to their shares. An epoch is then as many tokens as the rings
//! hold: one that is drawn less often is not read whole in it, and one drawn
//! more often is read again.
//!
//! The order is computed rather than kept: a permutation of any number of
//! windows takes no memory, and a run that resumes carries on from the count
//! of the windows drawn.

use crate::model::Rng;
use crate::pack::Tokens;
use std::ops::Range;

/// Parts of the stream that are drawn equally often, read as one ring.
#[derive(Debug, Clone, PartialEq)]
pub struct Ring {
    pub ranges: Vec<Range<usize>>,
    /// Its share of the sequences.
    pub share: f64,
}

impl Ring {
    pub fn tokens(&self) -> usize {
        self.ranges.iter().map(Range::len).sum()
    }
}

/// How often each part of the stream is drawn.
#[derive(Debug, Clone, PartialEq)]
pub struct Mix {
    rings: Vec<Ring>,
}

impl Mix {
    /// A mix of parts of the stream, each with how often one of its tokens is
    /// drawn relative to the others'. Those that are never drawn are left out.
    pub fn new(parts: impl IntoIterator<Item = (Range<usize>, f64)>) -> Self {
        let mut rings: Vec<Ring> = Vec::new();
        let mut often: Vec<f64> = Vec::new();
        for (range, rate) in parts {
            if range.is_empty() || rate <= 0.0 {
                continue;
            }
            let at = often.iter().position(|&r| r == rate).unwrap_or_else(|| {
                often.push(rate);
                rings.push(Ring {
                    ranges: Vec::new(),
                    share: 0.0,
                });
                often.len() - 1
            });
            let ranges = &mut rings[at].ranges;
            match ranges.last_mut() {
                Some(last) if last.end == range.start => last.end = range.end,
                _ => ranges.push(range),
            }
        }
        let drawn = |ring: &Ring, rate: f64| ring.tokens() as f64 * rate;
        let all: f64 = rings.iter().zip(&often).map(|(r, &o)| drawn(r, o)).sum();
        for (ring, &rate) in rings.iter_mut().zip(&often) {
            ring.share = drawn(ring, rate) / all;
        }
        Mix { rings }
    }

    /// Tokens an epoch trains on: all those that are drawn at all.
    pub fn tokens(&self) -> usize {
        self.rings.iter().map(Ring::tokens).sum()
    }

    /// A number that is another for another mix.
    fn name(&self) -> u64 {
        self.rings.iter().fold(0, |name, ring| {
            let name = mixed(name, ring.share.to_bits());
            ring.ranges.iter().fold(name, |name, range| {
                mixed(mixed(name, range.start as u64), range.end as u64)
            })
        })
    }
}

/// How far a run has come through its windows, as a checkpoint keeps it: the
/// count, and what it was counted over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cursor {
    pub drawn: u64,
    /// Tokens a window trains on.
    pub sequence: u64,
    /// Tokens in an epoch.
    pub tokens: u64,
    /// Which mix they were drawn from.
    pub mix: u64,
}

/// The windows of a run, in the order they are trained on.
#[derive(Debug, Clone)]
pub struct Windows {
    seed: u64,
    mix: Mix,
    /// For each ring, the windows drawn from it, and how far behind its share
    /// it is.
    turns: Vec<(u64, f64)>,
    cursor: Cursor,
}

impl Windows {
    /// The windows of `sequence` tokens over `mix`, from the first. It holds
    /// at least one.
    pub fn new(seed: u64, sequence: usize, mix: Mix) -> Self {
        let tokens = mix.tokens();
        assert!(sequence > 0 && tokens >= sequence, "no window fits");
        Windows {
            seed,
            turns: vec![(0, 0.0); mix.rings.len()],
            cursor: Cursor {
                drawn: 0,
                sequence: sequence as u64,
                tokens: tokens as u64,
                mix: mix.name(),
            },
            mix,
        }
    }

    /// Carries on from where `from` was counted. `false` when that was over
    /// another stream, mix or other windows: its epochs are then taken as
    /// done, the one it was in included, and a new one starts.
    pub fn resume(&mut self, from: Cursor) -> bool {
        let same = Cursor {
            drawn: from.drawn,
            ..self.cursor
        } == from;
        let drawn = if same {
            from.drawn
        } else {
            let theirs = (from.tokens / from.sequence.max(1)).max(1);
            from.drawn.div_ceil(theirs) * self.per_epoch()
        };
        self.turns.fill((0, 0.0));
        for _ in 0..drawn {
            self.turn();
        }
        self.cursor.drawn = drawn;
        same
    }

    pub fn cursor(&self) -> Cursor {
        self.cursor
    }

    /// Windows in an epoch.
    pub fn per_epoch(&self) -> u64 {
        self.cursor.tokens / self.cursor.sequence
    }

    /// The ring whose turn it is, and the windows drawn from it before.
    fn turn(&mut self) -> (usize, u64) {
        let mut next = 0;
        for (i, ring) in self.mix.rings.iter().enumerate() {
            self.turns[i].1 += ring.share;
            if self.turns[i].1 > self.turns[next].1 {
                next = i;
            }
        }
        let (drawn, behind) = &mut self.turns[next];
        *behind -= 1.0;
        *drawn += 1;
        (next, *drawn - 1)
    }

    /// The next window: its ring, and where in that it starts.
    fn draw(&mut self) -> (usize, usize) {
        let (ring, drawn) = self.turn();
        self.cursor.drawn += 1;
        let tokens = self.mix.rings[ring].tokens() as u64;
        let per_pass = (tokens / self.cursor.sequence).max(1);
        let seed = match ring {
            0 => self.seed,
            _ => mixed(self.seed, !(ring as u64)),
        };
        let key = mixed(seed, drawn / per_pass);
        let first = mixed(key, 0) % tokens;
        let window = permuted(key, drawn % per_pass, per_pass);
        let at = (first + window * self.cursor.sequence) % tokens;
        (ring, at as usize)
    }

    /// The first `count` ids from where the next window starts.
    pub fn next(&mut self, tokens: &Tokens, count: usize) -> Vec<u32> {
        let (ring, at) = self.draw();
        tokens.window_in(&self.mix.rings[ring].ranges, at, count)
    }
}

fn mixed(a: u64, b: u64) -> u64 {
    Rng::new(Rng::new(a).next_u64() ^ b).next_u64()
}

/// Where `n` goes in the permutation of `0..of` that `key` names: a Feistel
/// network over the least even number of bits that holds `of`, applied again
/// for as long as it lands outside.
fn permuted(key: u64, n: u64, of: u64) -> u64 {
    debug_assert!(n < of);
    let half = (u64::BITS - (of - 1).leading_zeros()).div_ceil(2).max(1);
    let mask = (1u64 << half) - 1;
    let mut at = n;
    loop {
        let (mut left, mut right) = (at >> half, at & mask);
        for round in 1..=4 {
            let next = left ^ (mixed(key ^ (round << 56), right) & mask);
            left = right;
            right = next;
        }
        at = left << half | right;
        if at < of {
            return at;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_permutation_reaches_every_place_once() {
        for of in [1u64, 2, 3, 7, 64, 65, 1000, 4097] {
            let mut seen = vec![false; of as usize];
            for n in 0..of {
                let at = permuted(9, n, of) as usize;
                assert!(
                    !std::mem::replace(&mut seen[at], true),
                    "{at} twice of {of}"
                );
            }
        }
    }

    /// The one ring of a corpus without weights.
    fn whole(tokens: usize) -> Mix {
        Mix::new([(0..tokens, 1.0)])
    }

    /// In one pass every token but the remainder is trained on, once; the
    /// order is not the stream's, and the next pass has another.
    #[test]
    fn a_pass_trains_on_every_token_once() {
        let (sequence, tokens) = (16, 16 * 50 + 7);
        let mut windows = Windows::new(3, sequence, whole(tokens));
        let mut passes = Vec::new();
        for _ in 0..3 {
            let mut times = vec![0; tokens];
            let starts: Vec<usize> = (0..windows.per_epoch()).map(|_| windows.draw().1).collect();
            for &at in &starts {
                for i in 0..sequence {
                    times[(at + i) % tokens] += 1;
                }
            }
            assert!(times.iter().all(|&t| t <= 1));
            assert_eq!(times.iter().filter(|&&t| t == 0).count(), 7);
            assert!(
                starts
                    .windows(2)
                    .any(|w| w[1] != (w[0] + sequence) % tokens)
            );
            passes.push(starts);
        }
        assert_ne!(passes[0], passes[1]);
        assert_ne!(passes[1], passes[2]);
    }

    /// Parts of one rate are one ring, wherever they lie; a rate of nothing
    /// is never drawn.
    #[test]
    fn a_mix_is_one_ring_for_each_rate() {
        let even = Mix::new([(0..10, 2.0), (10..10, 5.0), (10..30, 2.0)]);
        assert_eq!(even, whole(30));
        let mix = Mix::new([(0..10, 1.0), (10..30, 2.0), (30..40, 1.0), (40..99, 0.0)]);
        assert_eq!(mix.rings[0].ranges, [0..10, 30..40]);
        assert_eq!(
            (mix.rings[1].ranges.len(), &mix.rings[1].ranges[0]),
            (1, &(10..30))
        );
        assert_eq!(mix.tokens(), 40);
        assert!((mix.rings[1].share - 2.0 / 3.0).abs() < 1e-12);
    }

    /// Each ring gets its share of the windows at any point, and none of its
    /// tokens a second time before all have had their turn.
    #[test]
    fn rings_take_turns_by_their_shares() {
        let sequence = 8;
        let mix = Mix::new([(0..800, 1.0), (800..1200, 4.0), (1200..1600, 0.5)]);
        let mut windows = Windows::new(7, sequence, mix.clone());
        let mut times: Vec<Vec<u32>> = mix.rings.iter().map(|r| vec![0; r.tokens()]).collect();
        let mut count = [0u32; 3];
        for n in 1..=2000u32 {
            let (ring, at) = windows.draw();
            count[ring] += 1;
            for i in 0..sequence {
                let len = times[ring].len();
                times[ring][(at + i) % len] += 1;
            }
            for (ring, &count) in mix.rings.iter().zip(&count) {
                assert!((f64::from(count) - ring.share * f64::from(n)).abs() <= 1.0);
            }
            for times in &times {
                let (least, most) = (times.iter().min().unwrap(), times.iter().max().unwrap());
                assert!(most - least <= 1);
            }
        }
    }

    #[test]
    fn a_resumed_run_draws_what_an_uninterrupted_one_does() {
        for mix in [whole(1000), Mix::new([(0..700, 1.0), (700..1000, 3.0)])] {
            let mut whole = Windows::new(5, 8, mix.clone());
            let expected: Vec<_> = (0..300).map(|_| whole.draw()).collect();
            let mut first = Windows::new(5, 8, mix.clone());
            let mut drawn: Vec<_> = (0..131).map(|_| first.draw()).collect();
            let mut second = Windows::new(5, 8, mix);
            assert!(second.resume(first.cursor()));
            drawn.extend((0..169).map(|_| second.draw()));
            assert_eq!(drawn, expected);
        }
    }

    /// Over another stream, or with other weights, the count means nothing,
    /// so a new epoch starts.
    #[test]
    fn another_stream_starts_a_new_epoch() {
        let mut before = Windows::new(5, 8, whole(1000));
        for _ in 0..130 {
            before.draw();
        }
        let weighted = Mix::new([(0..500, 1.0), (500..1000, 2.0)]);
        for mix in [whole(2000), weighted] {
            let mut after = Windows::new(5, 8, mix);
            assert!(!after.resume(before.cursor()));
            assert_eq!(after.cursor().drawn, 2 * after.per_epoch());
        }
    }
}
