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

//! Which cores a request's CPU work runs on, chosen by measurement — the
//! worker pool per phase that `hardware::big_cores` left as the open task.
//!
//! On a machine with big and little cores, rayon's default is one worker
//! per core, and a compute-bound step split evenly across them finishes
//! when the slowest core does. Whether that costs or pays is the
//! workload's and the machine's question: on the CIX P1 (8 × A720 + 4 ×
//! A520) the little cores once helped a prompt, and since the tiled
//! attention and the prompt-weight copies they no longer do (prompts 231 tok/s at 2048 tokens
//! on twelve workers, 229 on the eight big cores), while they cost the CPU
//! backend's decode a third of its rate (8.2 tok/s on twelve, 12.6 on the
//! eight — task 9).
//!
//! So beside the global pool — every core, what the loader and everything
//! outside a request use — a machine with two kinds of core gets a second
//! pool pinned to the big ones, and where the cores decode, the decode is
//! timed in both once the model is loaded, on the model's own one-token
//! steps. A request that decodes on the cores then runs inside the faster,
//! its prompt too (they share the request's thread); one that decodes on a
//! device runs on its own thread (see [`for_request`]).
//!
//! Not built when `threads` (or `--threads`, `ORANGU_THREADS`) sizes the
//! pool, or `ORANGU_EXPERT_BIG_CORES=1` pins it: those are decisions, and a
//! measurement does not overrule them. `ORANGU_CPU_POOLS=0` turns it off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU8, Ordering};

/// Which pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pool {
    /// The global pool: every core.
    All,
    /// The big cores only, pinned.
    Big,
}

impl Pool {
    fn code(self) -> u8 {
        match self {
            Self::All => 0,
            Self::Big => 1,
        }
    }

    fn from_code(code: u8) -> Self {
        if code == 1 { Self::Big } else { Self::All }
    }
}

/// The every-core pool a request runs in when it does not run on the big
/// cores — the same size as the global one, but a pool a request can run
/// *inside*: a request on a tokio thread hands each of a decode step's
/// hundreds of parallel regions to the global pool from outside (queue,
/// wake, latch), and one on a pool worker splits them from its own deque.
/// On the CIX P1 that alone took the CPU backend's decode from 12.6 to
/// 17.5 tok/s on the same eight cores.
static ALL: OnceLock<rayon::ThreadPool> = OnceLock::new();

/// The big-core pool, when this machine has one.
static BIG: OnceLock<(rayon::ThreadPool, usize)> = OnceLock::new();

/// The pool the cores' decode measured faster in.
static DECODE: AtomicU8 = AtomicU8::new(0);

/// Whether a request's decode runs on the cores (`main`'s decode decision).
static DECODE_ON_CPU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// How much faster the big cores must be to take a phase: a little, since
/// fewer workers also leave the little cores to everything else.
const BIG_WITHIN: f64 = 1.02;

/// Builds the request pools — called by `main` when the global pool is the
/// default one: every core (`all` workers), and the big cores when this
/// machine's cores are of two kinds. `pin` restricts a worker to the cores
/// given.
pub fn init(all: usize, big_cores: Option<Vec<usize>>, pin: fn(&[usize])) {
    if !crate::engine::env::flag_on_unless_disabled("ORANGU_CPU_POOLS") {
        return;
    }
    if let Ok(pool) = rayon::ThreadPoolBuilder::new()
        .num_threads(all)
        .thread_name(|i| format!("orangu-cpu-{i}"))
        .build()
    {
        let _ = ALL.set(pool);
    }
    let Some(big_cores) = big_cores.filter(|c| !c.is_empty()) else {
        return;
    };
    let n = big_cores.len();
    let built = rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .thread_name(|i| format!("orangu-big-{i}"))
        .start_handler(move |_| pin(&big_cores))
        .build();
    if let Ok(pool) = built {
        let _ = BIG.set((pool, n));
    }
}

/// Runs `f` inside `pool`: the big cores when that pool exists, else every
/// core's request pool, else here.
pub fn in_pool<T: Send>(pool: Pool, f: impl FnOnce() -> T + Send) -> T {
    match (pool, BIG.get(), ALL.get()) {
        (Pool::Big, Some((big, _)), _) => big.install(f),
        (_, _, Some(all)) => all.install(f),
        _ => f(),
    }
}

/// Times `time` in each pool and keeps the faster for `phase`, reporting it
/// as an `[adapt]` line. `None` from either timing keeps every core. With
/// `kept_as`, an answer from an earlier start of this build for this model
/// (`engine::probe_cache::model_key`) is taken instead of timing, and a new
/// one is kept under that name.
fn choose(
    phase: &'static str,
    what: &str,
    kept_as: Option<&str>,
    mut time: impl FnMut(Pool) -> Option<f64>,
) -> Pool {
    let Some((_, n_big)) = BIG.get() else {
        return Pool::All;
    };
    let all_threads = ALL
        .get()
        .map_or_else(rayon::current_num_threads, |p| p.current_num_threads());
    let key = kept_as.zip(crate::engine::probe_cache::model_key());
    if let Some(big) = key.and_then(|(name, key)| crate::engine::probe_cache::choice(name, key)) {
        let chosen = if big { Pool::Big } else { Pool::All };
        crate::engine::adapt::note(
            phase,
            match chosen {
                Pool::Big => format!("the {n_big} big cores"),
                Pool::All => format!("all {all_threads} cores"),
            },
            "measured at an earlier start, kept in probes.json".to_string(),
        );
        return chosen;
    }
    let reads = crate::engine::probe_cache::ReadWatch::start();
    let (Some(all), Some(big)) = (time(Pool::All), time(Pool::Big)) else {
        return Pool::All;
    };
    let chosen = if big <= all * BIG_WITHIN {
        Pool::Big
    } else {
        Pool::All
    };
    if let Some((name, key)) = key {
        reads.keep_if_warm(phase, || {
            crate::engine::probe_cache::keep_choice(name, key, chosen == Pool::Big, big, all)
        });
    }
    crate::engine::adapt::note(
        phase,
        match chosen {
            Pool::Big => format!("the {n_big} big cores"),
            Pool::All => format!("all {all_threads} cores"),
        },
        format!(
            "{what} takes {:.1} ms on all {all_threads} cores, {:.1} ms on the {n_big} big ones",
            all * 1e3,
            big * 1e3
        ),
    );
    chosen
}

/// Decides the decode pool, where the cores decode — or, called with the
/// two timings `main`'s decode decision already took, records them. Timed
/// every start: the same timings decide whether the cores decode at all.
pub fn choose_decode(what: &str, time: impl FnMut(Pool) -> Option<f64>) {
    DECODE.store(
        choose("cpu pool (decode)", what, None, time).code(),
        Ordering::Relaxed,
    );
}

/// Whether there is a big-core pool to choose at all.
pub fn available() -> bool {
    BIG.get().is_some()
}

/// Records where a request's decode runs, so [`for_request`] picks its pool.
pub fn set_decode_on_cpu(on_cpu: bool) {
    DECODE_ON_CPU.store(on_cpu, Ordering::Relaxed);
}

/// Runs a whole request — its prompt and its answer — in the decode pool
/// when the cores decode; on the calling thread when a device does.
///
/// A request inside a pool is one of its jobs, and a worker waiting in a
/// `join` runs whatever job is queued — another request among them. A
/// decoding request taken up that way waits on the decode rendezvous with
/// the stolen piece of a prompt's parallel loop beneath it, and the prompt
/// waits for that piece until the request's whole answer is done. When the
/// cores decode, their steps' hundreds of parallel regions are what the
/// pool pays for; a device's steps have a few, so its requests stay out:
/// their regions go to the global pool from this thread, which blocks
/// without taking up other work.
pub fn for_request<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    if !DECODE_ON_CPU.load(Ordering::Relaxed) {
        return f();
    }
    in_pool(Pool::from_code(DECODE.load(Ordering::Relaxed)), f)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_a_big_pool_everything_runs_here() {
        // No `init` in the test process: `Big` falls back to the caller.
        let here = std::thread::current().id();
        assert_eq!(in_pool(Pool::Big, || std::thread::current().id()), here);
        assert_eq!(for_request(|| 7), 7);
    }
}
