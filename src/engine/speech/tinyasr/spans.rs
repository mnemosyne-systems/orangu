// Copyright (C) 2027 The orangu community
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

//! What TinyASR hears at once: a recording cut at its pauses.
//!
//! A pause of [`PAUSE`] may end an utterance: the decoder is asked, and
//! when it declines, the span grows to the next pause and is heard again
//! from its start. A pause of [`LONG_PAUSE`] always ends one. No span is
//! longer than [`LONGEST`]: a longer utterance is cut at its longest pause
//! in the second half, or where the last five seconds are quietest, and
//! goes on in the next span.

use crate::engine::speech::silero::CHUNK;
use std::ops::Range;

const RATE: usize = crate::engine::speech::wav::SAMPLE_RATE as usize;
const PAUSE: usize = 15 * CHUNK;
const LONG_PAUSE: usize = 94 * CHUNK;
const LONGEST: usize = 20 * RATE;
/// Sound kept before the first speech, before a later utterance's, and
/// after the last speech of a span.
const LEAD_IN: usize = RATE;
const NEXT_LEAD_IN: usize = RATE / 5;
const TAIL: usize = 3840;
/// Spans start on the encoder's 40 ms frames.
const GRID: usize = 640;
const QUIET_SEARCH: usize = 5 * RATE;
const QUIET_WINDOW: usize = RATE / 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    /// A pause the decoder may take for the end.
    Pause,
    /// The utterance is over.
    Final,
    /// The utterance goes on in the next span.
    Limit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub samples: Range<usize>,
    pub end: End,
    /// For [`End::Limit`]: the speech region the cut follows, if it falls
    /// in a pause.
    cut: Option<usize>,
}

pub struct Planner<'a> {
    audio: &'a [f32],
    speech: &'a [Range<usize>],
    /// Whether the decoder can tell the end of an utterance.
    asks: bool,
    start: usize,
    /// The open span's first speech region, and its last one so far.
    first: usize,
    region: usize,
}

fn on_grid(sample: usize) -> usize {
    (sample + GRID / 2) / GRID * GRID
}

impl<'a> Planner<'a> {
    pub fn new(audio: &'a [f32], speech: &'a [Range<usize>], asks: bool) -> Self {
        let start = speech
            .first()
            .map_or(0, |s| on_grid(s.start.saturating_sub(LEAD_IN)));
        Self {
            audio,
            speech,
            asks,
            start,
            first: 0,
            region: 0,
        }
    }

    /// The silence after speech region `i`; endless after the last.
    fn pause_after(&self, i: usize) -> usize {
        self.speech
            .get(i + 1)
            .map_or(usize::MAX, |next| next.start - self.speech[i].end)
    }

    fn end_after(&self, i: usize) -> usize {
        let next = self.speech.get(i + 1).map_or(usize::MAX, |s| s.start);
        (self.speech[i].end + TAIL)
            .min(self.start + LONGEST)
            .min(self.audio.len())
            .min(next)
    }

    /// The span to hear now; [`Planner::heard`] moves on from it.
    pub fn next(&mut self) -> Option<Span> {
        while self.region < self.speech.len() {
            let i = self.region;
            if self.speech[i].end - self.start > LONGEST {
                let mut cut = None;
                for k in self.first..i {
                    let late = self.speech[k].end >= self.start + LONGEST / 2;
                    if late && cut.is_none_or(|c| self.pause_after(k) > self.pause_after(c)) {
                        cut = Some(k);
                    }
                }
                let end = cut.map_or_else(|| self.quietest(), |k| self.end_after(k));
                return Some(Span {
                    samples: self.start..end,
                    end: End::Limit,
                    cut,
                });
            }
            let pause = self.pause_after(i);
            if pause >= if self.asks { PAUSE } else { LONG_PAUSE } {
                return Some(Span {
                    samples: self.start..self.end_after(i),
                    end: if pause >= LONG_PAUSE {
                        End::Final
                    } else {
                        End::Pause
                    },
                    cut: None,
                });
            }
            self.region += 1;
        }
        None
    }

    /// Moves on from `span`; `ended` is whether its utterance is over.
    pub fn heard(&mut self, span: &Span, ended: bool) {
        let end = span.samples.end;
        match (span.end, span.cut) {
            (End::Limit, Some(k)) => self.open(k + 1, end),
            (End::Limit, None) => {
                self.start = end;
                self.first = self.region;
            }
            _ if ended && self.region + 1 < self.speech.len() => self.open(self.region + 1, end),
            _ => self.region += 1,
        }
    }

    /// Starts a span at speech region `i`, not before `end`.
    fn open(&mut self, i: usize, end: usize) {
        let lead = self.speech[i].start.saturating_sub(NEXT_LEAD_IN);
        self.start = on_grid(lead).max(end);
        self.first = i;
        self.region = i;
    }

    /// The quietest tenth of a second in the last five of the longest span.
    fn quietest(&self) -> usize {
        let from = self.start + LONGEST - QUIET_SEARCH;
        let energy = |w: &[f32; QUIET_WINDOW]| w.iter().map(|&v| v as f64 * v as f64).sum::<f64>();
        let until = (self.start + LONGEST).min(self.audio.len());
        let windows = self.audio[from..until].as_chunks::<QUIET_WINDOW>().0;
        // The last window would leave a cut the limit makes anyway.
        let count = windows.len().saturating_sub(1);
        windows
            .iter()
            .take(count)
            .enumerate()
            .min_by(|a, b| energy(a.1).total_cmp(&energy(b.1)))
            .map_or(until, |(i, _)| from + i * QUIET_WINDOW)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every span, `answer` saying whether a pause ended the utterance.
    fn plan(
        audio: &[f32],
        speech: &[Range<usize>],
        asks: bool,
        answer: impl Fn(usize) -> bool,
    ) -> Vec<(Range<usize>, End)> {
        let mut planner = Planner::new(audio, speech, asks);
        let mut out = Vec::new();
        while let Some(span) = planner.next() {
            planner.heard(&span, span.end == End::Final || answer(out.len()));
            out.push((span.samples, span.end));
            assert!(out.len() < 100, "the plan does not end");
        }
        out
    }

    #[test]
    fn a_pause_ends_an_utterance_only_when_the_decoder_says_so() {
        let audio = vec![0.0; 10 * RATE];
        let speech = [2 * RATE..3 * RATE, 4 * RATE..5 * RATE];
        let first = RATE..3 * RATE + TAIL;
        assert_eq!(
            plan(&audio, &speech, true, |_| false),
            vec![
                (first.clone(), End::Pause),
                (RATE..5 * RATE + TAIL, End::Final)
            ]
        );
        assert_eq!(
            plan(&audio, &speech, true, |_| true),
            vec![
                (first, End::Pause),
                (
                    on_grid(4 * RATE - NEXT_LEAD_IN)..5 * RATE + TAIL,
                    End::Final
                )
            ]
        );
        assert_eq!(
            plan(&audio, &speech, false, |_| true),
            vec![(RATE..5 * RATE + TAIL, End::Final)]
        );
    }

    #[test]
    fn three_seconds_of_silence_always_end_an_utterance() {
        let audio = vec![0.0; 10 * RATE];
        let speech = [0..RATE, RATE + LONG_PAUSE..6 * RATE];
        let spans = plan(&audio, &speech, false, |_| false);
        assert_eq!(spans.len(), 2);
        assert_eq!(spans[0], (0..RATE + TAIL, End::Final));
    }

    #[test]
    fn long_speech_is_cut_at_a_pause_or_where_it_is_quiet() {
        // A short pause at 15 s, none that ends an utterance.
        let audio = vec![0.1; 30 * RATE];
        let speech = [0..15 * RATE, 15 * RATE + 2 * CHUNK..30 * RATE];
        let spans = plan(&audio, &speech, true, |_| true);
        assert_eq!(spans[0], (0..15 * RATE + 2 * CHUNK, End::Limit));
        assert_eq!(spans[1].0.start, spans[0].0.end);
        assert_eq!(spans.last().unwrap().1, End::Final);

        let mut audio = vec![0.1; 50 * RATE];
        audio[17 * RATE..17 * RATE + QUIET_WINDOW].fill(0.0);
        let spans = plan(&audio, std::slice::from_ref(&(0..50 * RATE)), true, |_| {
            true
        });
        assert_eq!(spans[0], (0..17 * RATE, End::Limit));
        assert!(spans.iter().all(|(s, _)| s.len() <= LONGEST));
        assert!(spans.windows(2).all(|w| w[0].0.end == w[1].0.start));
        assert_eq!(spans.last().unwrap().0.end, 50 * RATE);
    }

    #[test]
    fn no_speech_is_nothing_to_hear() {
        assert!(plan(&[0.0; 1000], &[], true, |_| true).is_empty());
    }
}
