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

//! The shape of a model named by its size: `35B-A4B` is 35 billion
//! parameters, of which a token passes through 4 billion.
//!
//! [`sized`] picks the width, the depth and the mixture of experts whose
//! exact counts are the name's, to [`CLOSE`]. Among the shapes that are, it
//! takes the one nearest the proportions in [`unlikeness`]. Every comparison
//! is built from sums, products and quotients, so a name gives the same
//! shape on every machine.

use crate::model4::{Arch, Config, Size};
use crate::moe::Moe;
use anyhow::{Context, Result, bail};

/// The parameters of a model without its multi-token-prediction head, and
/// those a token passes through: all but the experts it is not sent to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Counts {
    pub total: usize,
    pub active: usize,
}

impl Counts {
    /// `35B-A4B`.
    pub fn label(&self) -> String {
        format!("{}-A{}", count_label(self.total), count_label(self.active))
    }
}

/// A count as a model's name gives it: `35B`, `1.1B`, `343M`.
pub fn count_label(count: usize) -> String {
    crate::write::size_label(count)
}

/// How far from its name a model's counts may be, as a fraction.
const CLOSE: f64 = 0.015;

/// What a name asks for: `35B-A4B`, or `35B` for an active count chosen
/// here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Asked {
    pub total: usize,
    pub active: Option<usize>,
}

/// `35B`, `1.5B`, `400M` or `1T` as a count.
fn count(text: &str) -> Option<usize> {
    let unit = match text.chars().last()?.to_ascii_uppercase() {
        'M' => 1e6,
        'B' => 1e9,
        'T' => 1e12,
        _ => return None,
    };
    let digits = &text[..text.len() - 1];
    if !digits.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
        return None;
    }
    let value: f64 = digits.parse().ok()?;
    let value = (value * unit).round();
    (1e6..=1e14).contains(&value).then_some(value as usize)
}

impl Asked {
    /// Reads a size's name, in either case and with or without the `-GGUF`
    /// a repository's has; `None` when it is not one.
    pub fn parse(text: &str) -> Option<Asked> {
        let text = text.trim().to_ascii_uppercase();
        let text = text.strip_suffix("-GGUF").unwrap_or(&text);
        match text.split_once("-A") {
            None => Some(Asked {
                total: count(text)?,
                active: None,
            }),
            Some((total, active)) => Some(Asked {
                total: count(total)?,
                active: Some(count(active)?),
            }),
        }
    }

    /// The name of the model found for this size, which has `counts`.
    pub fn name(&self, counts: &Counts) -> String {
        Counts {
            total: self.total,
            active: self.active.unwrap_or(counts.active),
        }
        .label()
    }

    fn label(&self) -> String {
        match self.active {
            None => count_label(self.total),
            Some(active) => Counts {
                total: self.total,
                active,
            }
            .label(),
        }
    }
}

/// The value at `x` of the line through `points`, level past either end.
fn between(points: &[(f64, f64)], x: f64) -> f64 {
    let (first, last) = (points[0], points[points.len() - 1]);
    if x <= first.0 {
        return first.1;
    }
    for pair in points.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if x <= b.0 {
            return a.1 + (b.1 - a.1) * (x - a.0) / (b.0 - a.0);
        }
    }
    last.1
}

/// How far apart two positive numbers are: 0 when equal, 1 when one is
/// twice the other.
fn apart(a: f64, b: f64) -> f64 {
    if a > b { a / b - 1.0 } else { b / a - 1.0 }
}

/// The share of its parameters a model of `total` uses for a token, where
/// its name does not say.
fn active_share(total: f64) -> f64 {
    between(
        &[
            (25e6, 0.7),
            (250e6, 0.45),
            (1e9, 0.33),
            (7e9, 0.2),
            (35e9, 0.115),
            (235e9, 0.09),
            (1e12, 0.032),
        ],
        total,
    )
}

/// The blocks a model `hidden` wide usually has.
fn depth(hidden: f64) -> f64 {
    between(
        &[
            (256.0, 4.0),
            (768.0, 8.0),
            (1024.0, 16.0),
            (2048.0, 40.0),
            (4096.0, 60.0),
            (16384.0, 96.0),
        ],
        hidden,
    )
}

/// A model `hidden` wide and `layers` deep, every width but the experts'
/// following from the hidden one: heads 128 wide that cover it, a value
/// width of the delta rule twice it, and one key/value head to at least four
/// query heads past the smallest models.
fn backbone(hidden: usize, layers: usize) -> Size {
    let head_dim = if hidden <= 256 { 64 } else { 128 };
    let heads = hidden / head_dim;
    let kv_heads = [8, 4]
        .into_iter()
        .find(|kv| kv * 4 <= heads && heads.is_multiple_of(*kv))
        .unwrap_or(2);
    Size {
        key: "sized",
        hidden,
        layers,
        heads,
        kv_heads,
        head_dim,
        hc: if hidden < 1024 { 2 } else { 4 },
        hc_rank: if hidden <= 256 { 32 } else { 64 },
        experts: 0,
        experts_used: 0,
        expert_ffn: 256,
        shared_ffn: hidden,
        aux_coef: 0.001,
        ssm_k_heads: heads,
        ssm_v_heads: 2 * heads,
        ssm_dim: head_dim,
        idx_top_k: match hidden {
            ..=256 => 128,
            257..1024 => 256,
            _ => 2048,
        },
        peak_lr_micro: match hidden {
            ..=256 => 1000,
            257..=512 => 850,
            513..=768 => 700,
            _ => (300 * 1024 / hidden).max(100) as u32,
        },
    }
}

/// A shape the search holds against the others.
struct Candidate {
    size: Size,
    counts: Counts,
    /// What one block's routed experts take a token through.
    routed: usize,
}

/// How far a candidate is from the proportions of the models it is like:
/// 0 is none. The counts and the depth for the width weigh most; then the
/// share of a token's parameters that are routed experts, how many experts it
/// uses, and how wide they and the shared one are.
fn unlikeness(c: &Candidate, asked: &Asked, wanted_active: f64) -> f64 {
    let size = &c.size;
    let active = c.counts.active as f64;
    let used = if asked.total < 2_000_000_000 {
        4.0
    } else {
        8.0
    };
    let routed = (c.routed * size.layers) as f64 / active;
    2.0 * apart(c.counts.total as f64, asked.total as f64)
        + 2.0 * apart(active, wanted_active)
        + 2.0 * apart(size.layers as f64, depth(size.hidden as f64))
        + apart(routed, 0.4)
        + 0.5 * apart(size.experts_used as f64, used)
        + apart(size.expert_ffn as f64, size.hidden as f64 / 2.0)
        + 0.5 * apart(size.shared_ffn as f64, size.hidden as f64)
        + if size.experts_used.is_power_of_two() {
            0.0
        } else {
            0.1
        }
        + if size.experts.is_multiple_of(8) {
            0.0
        } else {
            0.05
        }
}

/// The widest model and the deepest one searched.
const MOST_HIDDEN: usize = 16384;
const MOST_LAYERS: usize = 128;

/// Expert widths searched.
const WIDTHS: [usize; 10] = [256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192];

/// The shape of `asked` for `arch` over a vocabulary of `vocab` tokens. The
/// parts of the mixture `moe` names are kept as they are, and the rest fitted
/// around them.
pub fn sized(arch: Arch, asked: &Asked, vocab: usize, moe: &Moe) -> Result<Size> {
    if asked.active.is_some_and(|a| a >= asked.total) {
        bail!(
            "training_size {}: the parameters a token uses have to be fewer than all of them",
            asked.label()
        );
    }
    let wanted_active = asked.active.map_or_else(
        || asked.total as f64 * active_share(asked.total as f64),
        |a| a as f64,
    );
    let pinned = |value: Option<usize>, all: &[usize]| value.map_or(all.to_vec(), |v| vec![v]);
    let widths = pinned(moe.width, &WIDTHS);
    let every_used: Vec<usize> = (1..=32).collect();
    let uses = pinned(moe.used, &every_used);

    let mut best: Option<(f64, Size)> = None;
    let mut nearest: Option<(f64, Counts)> = None;
    for hidden in (256..=MOST_HIDDEN).step_by(256) {
        // Without experts the count is a line in the depth, the pattern of
        // blocks repeating every four.
        let bare = |layers: usize, shared_ffn: usize| {
            let size = Size {
                shared_ffn,
                ..backbone(hidden, layers)
            };
            Config::from_size(arch, &size, vocab, 0, 4096).parameters()
        };
        let halves = [1, 2, 3, 4].map(|n| (n * hidden / 2).next_multiple_of(256));
        let mut shared = pinned(moe.shared_width, &halves);
        shared.dedup();
        for &shared_ffn in &shared {
            let four = bare(4, shared_ffn);
            let period = bare(8, shared_ffn) - four;
            if four > 2 * asked.total && nearest.is_some() {
                continue;
            }
            for layers in (4..=MOST_LAYERS).step_by(4) {
                let dense = four + (layers / 4 - 1) * period;
                if dense > 2 * asked.total && nearest.is_some() {
                    break;
                }
                for &expert_ffn in &widths {
                    // An expert in every block, with its row of the router.
                    let expert = 3 * hidden * expert_ffn;
                    let of_all = layers * (expert + hidden);
                    let room = asked.total.saturating_sub(dense) as f64 / of_all as f64;
                    let experts = moe.experts.unwrap_or(room.round() as usize);
                    for &experts_used in &uses {
                        let experts = experts.clamp(2, 512);
                        if experts_used > experts
                            || (experts_used == experts && moe.experts.is_none())
                        {
                            continue;
                        }
                        let total = dense + experts * of_all;
                        let counts = Counts {
                            total,
                            active: total - (experts - experts_used) * layers * expert,
                        };
                        let candidate = Candidate {
                            size: Size {
                                experts,
                                experts_used,
                                expert_ffn,
                                shared_ffn,
                                ..backbone(hidden, layers)
                            },
                            counts,
                            routed: experts_used * expert,
                        };
                        let miss = apart(total as f64, asked.total as f64)
                            + apart(counts.active as f64, wanted_active);
                        if nearest.is_none_or(|(m, _)| miss < m) {
                            nearest = Some((miss, counts));
                        }
                        if apart(total as f64, asked.total as f64) > CLOSE
                            || (asked.active.is_some()
                                && apart(counts.active as f64, wanted_active) > CLOSE)
                        {
                            continue;
                        }
                        let score = unlikeness(&candidate, asked, wanted_active);
                        if best.is_none_or(|(b, _)| score < b) {
                            best = Some((score, candidate.size));
                        }
                    }
                }
            }
        }
    }
    let (_, size) = best.with_context(|| {
        format!(
            "no {} model of {vocab} tokens is {}{}",
            arch.name(),
            asked.label(),
            match nearest {
                Some((_, counts)) => format!(" — the nearest is {}", counts.label()),
                None => String::new(),
            }
        )
    })?;
    Ok(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model4::{SIZES, size_named};

    fn counts(arch: Arch, size: &Size, vocab: usize) -> Counts {
        Config::from_size(arch, size, vocab, 0, 8192).counts()
    }

    #[test]
    fn a_name_is_read_in_every_form_it_is_written() {
        let both = |total, active| {
            Some(Asked {
                total,
                active: Some(active),
            })
        };
        assert_eq!(Asked::parse("35B-A4B"), both(35_000_000_000, 4_000_000_000));
        assert_eq!(Asked::parse("35b-a4b"), Asked::parse("35B-A4B"));
        assert_eq!(Asked::parse("35B-A4B-GGUF"), Asked::parse("35B-A4B"));
        assert_eq!(Asked::parse("1.5B-A400M"), both(1_500_000_000, 400_000_000));
        assert_eq!(
            Asked::parse("7B"),
            Some(Asked {
                total: 7_000_000_000,
                active: None
            })
        );
        for not in [
            "", "B", "smoke", "35", "35B-4B", "35B-A", "-1B", "1e3B", "0B", "é",
        ] {
            assert_eq!(Asked::parse(not), None, "{not:?}");
        }
    }

    /// The count is the layout's own with the experts a token is not sent to
    /// taken out, and a head changes neither number.
    #[test]
    fn the_active_count_leaves_out_the_experts_not_used() {
        for arch in Arch::ALL {
            for size in SIZES {
                let cfg = Config::from_size(arch, size, 32768, 0, 8192);
                let counts = cfg.counts();
                let used_only = Config {
                    experts: cfg.experts_used,
                    ..cfg.clone()
                };
                // The router keeps a row for every expert.
                let rows = (cfg.experts - cfg.experts_used) * cfg.hidden * cfg.layers;
                assert_eq!(counts.total, cfg.parameters());
                assert_eq!(counts.active, used_only.parameters() + rows);
                assert_eq!(Config { mtp: true, ..cfg }.counts(), counts);
            }
        }
    }

    /// Any size, on both architectures: the shape found reads as the name
    /// asked for, and is one the trainer and every weight format take.
    #[test]
    fn a_name_gives_a_model_of_that_name() {
        for arch in Arch::ALL {
            for name in [
                "50M-A30M",
                "120M",
                "300M-A90M",
                "500M",
                "1B-A300M",
                "1.5B-A400M",
                "3B-A500M",
                "4B",
                "7B-A1B",
                "8B-A1B",
                "14B-A2B",
                "21B-A3B",
                "30B-A3B",
                "35B-A3B",
                "35B-A4B",
                "80B-A3B",
                "120B-A12B",
                "235B-A22B",
                "400B-A17B",
                "1T-A32B",
                "2T",
            ] {
                let asked = Asked::parse(name).unwrap();
                let size =
                    sized(arch, &asked, 32768, &Moe::default()).unwrap_or_else(|e| panic!("{e:#}"));
                let counts = counts(arch, &size, 32768);
                println!(
                    "{} {name}: {} {} — {} wide, {} blocks, {} heads, {} of {} experts {} wide, shared {}",
                    arch.name(),
                    counts.total,
                    counts.active,
                    size.hidden,
                    size.layers,
                    size.heads,
                    size.experts_used,
                    size.experts,
                    size.expert_ffn,
                    size.shared_ffn
                );
                let label = asked.name(&counts);
                assert!(
                    label == name || label.starts_with(&format!("{name}-A")),
                    "{name} gave {label}"
                );
                let close =
                    |count: usize, asked: usize| (count as f64 / asked as f64 - 1.0).abs() < 0.016;
                assert!(close(counts.total, asked.total), "{name}: {counts:?}");
                assert!(
                    asked.active.is_none_or(|a| close(counts.active, a)),
                    "{name}: {counts:?}"
                );
                assert!(counts.active < counts.total);
                Moe::default().applied_to(&size).unwrap();
                assert_eq!(size.heads % size.kv_heads, 0);
                assert_eq!(size.ssm_v_heads % size.ssm_k_heads, 0);
                assert!(size.experts_used < size.experts);
                for width in [size.hidden, size.expert_ffn, size.shared_ffn] {
                    assert_eq!(width % 256, 0);
                }
            }
        }
    }

    /// A checkpoint is taken up only by a run of its own shape, so a name
    /// has to go on giving the shape it gave.
    #[test]
    fn a_name_keeps_its_shape() {
        for (arch, name, shape) in [
            (Arch::Qwen4Exp, "35B-A4B", [2048, 40, 131, 8, 1024, 2048]),
            (Arch::Qwen35Moe, "35B-A4B", [2304, 44, 104, 5, 1024, 2304]),
            (Arch::Qwen4Exp, "1B-A300M", [1024, 12, 41, 4, 512, 1024]),
            (Arch::Qwen35Moe, "1B-A300M", [1024, 12, 28, 3, 768, 1536]),
        ] {
            let asked = Asked::parse(name).unwrap();
            let s = sized(arch, &asked, 32768, &Moe::default()).unwrap();
            let found = [
                s.hidden,
                s.layers,
                s.experts,
                s.experts_used,
                s.expert_ffn,
                s.shared_ffn,
            ];
            assert_eq!(found, shape, "{} {name}", arch.name());
        }
    }

    /// What the mixture names is kept, and the rest fitted around it.
    #[test]
    fn a_named_mixture_is_kept() {
        let asked = Asked::parse("35B-A4B").unwrap();
        let moe = Moe::parse("experts=128,used=8,balance=0.01").unwrap();
        for arch in Arch::ALL {
            let size = sized(arch, &asked, 32768, &moe).unwrap();
            assert_eq!((size.experts, size.experts_used), (128, 8));
            let counts = counts(arch, &size, 32768);
            assert_eq!(counts.label(), "35B-A4B");
        }
    }

    #[test]
    fn what_cannot_be_a_size_is_refused_with_the_nearest() {
        let refuse = |name: &str, moe: &str| {
            let moe = if moe.is_empty() {
                Moe::default()
            } else {
                Moe::parse(moe).unwrap()
            };
            sized(Arch::Qwen35Moe, &Asked::parse(name).unwrap(), 32768, &moe)
                .unwrap_err()
                .to_string()
        };
        assert!(refuse("4B-A4B", "").contains("fewer than all"));
        let small = refuse("2M", "");
        assert!(small.contains("the nearest is"), "{small}");
        let pinned = refuse("35B-A4B", "experts=2,used=1,width=256");
        assert!(pinned.contains("35B-A4B"), "{pinned}");
    }

    /// The named sizes keep the shapes they have.
    #[test]
    fn a_named_size_is_not_searched_for() {
        assert!(size_named("1b").is_some());
        assert!(size_named("35B-A4B").is_none());
    }
}
