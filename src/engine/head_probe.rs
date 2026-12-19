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
//! Whether a model's own multi-token-prediction head is worth drafting
//! with on this machine, and how many tokens a draft should have.
//!
//! A head saves time where a verify over several rows costs little more
//! than a step and the head costs little beside the model. Neither holds
//! everywhere: a small model spends much of a step in its output
//! projection, which every drafted token runs again, and a pass over a few
//! rows costs a processor nearly a step a row. So both are timed once, with
//! the passes drafting makes, and the head is used where it comes out ahead.

use std::time::{Duration, Instant};

use anyhow::Result;

use super::arch::{ModelForward, MtpHead};

/// How much faster than plain decoding drafting must come out to be used.
const MARGIN: f64 = 1.05;

/// Times each pass is measured; the fastest counts.
const ROUNDS: usize = 4;

/// Positions read before anything is timed.
const CONTEXT: usize = 8;

/// Tokens a verify of `len` drafted ones is expected to yield, the model's
/// own included, where each is accepted `accepted` of the time given the ones
/// before it ([`MtpHead::expected_acceptance`]).
fn expected(len: usize, accepted: f64) -> f64 {
    (0..=len).map(|d| accepted.powi(d as i32)).sum()
}

/// The draft length with the most tokens a second, or `None` where a plain
/// step of `step` beats them all. `passes` holds `(length, time of a draft
/// and its verify)`.
fn choose(step: Duration, passes: &[(usize, Duration)], accepted: f64) -> Option<usize> {
    let rate = |tokens: f64, took: Duration| tokens / took.as_secs_f64().max(1e-9);
    let (len, best) = passes
        .iter()
        .map(|&(len, took)| (len, rate(expected(len, accepted), took)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    (best > MARGIN * rate(1.0, step)).then_some(len)
}

/// The length `head` should draft at for `model`, up to `longest` tokens,
/// or `None` where decoding without it is faster — and whether the counted
/// rounds ran on weights already in memory
/// ([`super::probe_cache::ReadWatch::warm`]), which an answer worth keeping
/// needs.
///
/// Runs on caches of its own, so nothing a request holds is touched. A first
/// round of every pass is not counted: it reads the weights in.
pub fn draft_length(
    model: &dyn ModelForward,
    head: &dyn MtpHead,
    longest: usize,
) -> Result<(Option<usize>, bool)> {
    let lengths: Vec<usize> = [1, 2, 4]
        .into_iter()
        .filter(|&l| l < longest)
        .chain([longest])
        .collect();
    let rows = CONTEXT + (ROUNDS + 1) * (1 + lengths.iter().map(|l| l + 1).sum::<usize>());
    let width = head.state_width();

    let mut cache = model.new_kv_cache(rows);
    let mut pos = CONTEXT;
    // Token 0 exists in every vocabulary, and what a pass costs does not
    // depend on which token it reads.
    model.forward(&mut cache, &[0; CONTEXT], 0, 0)?;
    let mut step = Duration::MAX;
    let mut verifies = vec![Duration::MAX; lengths.len()];
    let mut reads = None;
    for round in 0..=ROUNDS {
        if round == 1 {
            reads = Some(super::probe_cache::ReadWatch::start());
        }
        let keep = |best: &mut Duration, took: Duration| {
            if round > 0 {
                *best = took.min(*best);
            }
        };
        let started = Instant::now();
        model.forward(&mut cache, &[0], pos, 0)?;
        keep(&mut step, started.elapsed());
        pos += 1;
        for (&len, best) in lengths.iter().zip(&mut verifies) {
            let tokens = vec![0; len + 1];
            let started = Instant::now();
            if cache.has_recurrent() {
                let _checkpoint = cache.rollback_point(pos)?;
                cache.keep_verify_rows();
            }
            model.forward_all_logits_with_states(&mut cache, &tokens, pos, 0)?;
            cache.end_verify_rows();
            keep(best, started.elapsed());
            pos += len + 1;
        }
    }

    // A drafted token is one pass of the head; the rows a verify accepted go
    // in with the next draft's first.
    let mut cache = head.new_kv_cache(CONTEXT + ROUNDS + 1);
    head.forward(&mut cache, &[0; CONTEXT], &vec![0.0; CONTEXT * width], 0, 0)?;
    let mut draft = Duration::MAX;
    let model_warm = reads
        .as_ref()
        .is_none_or(super::probe_cache::ReadWatch::warm);
    let mut head_reads = None;
    for round in 0..=ROUNDS {
        if round == 1 {
            head_reads = Some(super::probe_cache::ReadWatch::start());
        }
        let started = Instant::now();
        let pos = CONTEXT + round;
        head.forward(&mut cache, &[0], &vec![0.0; width], pos, 0)?;
        if round > 0 {
            draft = draft.min(started.elapsed());
        }
    }

    let passes: Vec<(usize, Duration)> = lengths
        .iter()
        .zip(&verifies)
        .map(|(&len, &verify)| (len, verify + draft * len as u32))
        .collect();
    log::debug!("draft head probe: a step {step:?}, a drafted token {draft:?}, passes {passes:?}");
    let warm = model_warm
        && head_reads
            .as_ref()
            .is_none_or(super::probe_cache::ReadWatch::warm);
    Ok((choose(step, &passes, head.expected_acceptance()), warm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_head_is_used_where_drafting_is_faster() {
        let ms = Duration::from_millis;
        // A verify that costs a step a row, and a head, never pays.
        assert_eq!(choose(ms(20), &[(1, ms(45)), (2, ms(68))], 0.8), None);
        // One that costs little more than a step does, the longer the better
        // while the rows stay cheap.
        assert_eq!(choose(ms(20), &[(1, ms(24)), (2, ms(28))], 0.8), Some(2));
        assert_eq!(choose(ms(20), &[(1, ms(24)), (2, ms(50))], 0.8), Some(1));
        // A tie is not worth a second way to decode.
        assert_eq!(choose(ms(20), &[(1, ms(36))], 0.8), None);
        assert_eq!(choose(ms(20), &[], 0.8), None);
        // The same passes, under a head that guesses right less often.
        assert_eq!(choose(ms(20), &[(1, ms(32))], 0.8), Some(1));
        assert_eq!(choose(ms(20), &[(1, ms(32))], 0.6), None);
    }
}
