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

//! How sure a mean measured over chunks of a text is.
//!
//! What a model does at one token is not independent of what it does at the
//! next, and the KL of single tokens is heavy-tailed, so tokens are not the
//! unit an uncertainty can be counted in. The chunks are: each is read with a
//! fresh context, and the mean over one is a sum of hundreds of tokens. The
//! interval is Student's over the chunks' means.

/// A mean and the interval it lies in.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    pub mean: f64,
    /// Half the interval's width; infinite from a single value.
    pub half: f64,
}

impl Interval {
    /// The interval of the mean of `values` that lies wholly below the true
    /// mean with a chance of `error`, and wholly above it with the same.
    pub fn of(values: &[f64], error: f64) -> Self {
        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n.max(1.0);
        if values.len() < 2 {
            return Interval {
                mean,
                half: f64::INFINITY,
            };
        }
        let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        Interval {
            mean,
            half: student(error, values.len() - 1) * (variance / n).sqrt(),
        }
    }

    pub fn low(&self) -> f64 {
        self.mean - self.half
    }

    pub fn high(&self) -> f64 {
        self.mean + self.half
    }
}

/// The value Student's t with `freedom` degrees of freedom exceeds with a
/// chance of `error`, for an `error` under a half.
fn student(error: f64, freedom: usize) -> f64 {
    debug_assert!(error > 0.0 && error < 0.5 && freedom > 0);
    let (mut low, mut high) = (0.0f64, 1.0f64);
    while above(high, freedom) > error {
        high *= 2.0;
    }
    for _ in 0..100 {
        let middle = (low + high) / 2.0;
        if above(middle, freedom) > error {
            low = middle;
        } else {
            high = middle;
        }
    }
    high
}

/// The chance that Student's t with `freedom` degrees of freedom exceeds
/// `t ≥ 0`: for a whole number of them the distribution is a finite sum.
fn above(t: f64, freedom: usize) -> f64 {
    let angle = (t / (freedom as f64).sqrt()).atan();
    let (sin, cos) = angle.sin_cos();
    // The terms go up by two powers of the cosine, from its first for an odd
    // number of degrees and from none for an even one.
    let odd = freedom % 2 == 1;
    let mut term = if odd { cos } else { 1.0 };
    let mut sum = 0.0;
    for k in 0..freedom / 2 {
        sum += term;
        let k = k as f64;
        term *= cos
            * cos
            * if odd {
                (2.0 * k + 2.0) / (2.0 * k + 3.0)
            } else {
                (2.0 * k + 1.0) / (2.0 * k + 2.0)
            };
    }
    let within = if odd {
        (angle + sin * sum) * std::f64::consts::FRAC_2_PI
    } else {
        sin * sum
    };
    (1.0 - within) / 2.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values of the printed tables.
    #[test]
    fn student_matches_the_tables() {
        for (error, freedom, expected) in [
            (0.05, 1, 6.314),
            (0.05, 2, 2.920),
            (0.05, 3, 2.353),
            (0.025, 4, 2.776),
            (0.05, 15, 1.753),
            (0.025, 30, 2.042),
            (0.005, 7, 3.499),
        ] {
            let t = student(error, freedom);
            assert!((t - expected).abs() < 1e-3, "{error} {freedom}: {t}");
        }
    }

    #[test]
    fn an_interval_is_as_wide_as_its_values_are_spread() {
        let i = Interval::of(&[1.0, 2.0, 3.0], 0.05);
        assert_eq!(i.mean, 2.0);
        assert!((i.half - 2.920 / 3f64.sqrt()).abs() < 1e-3);
        assert_eq!(Interval::of(&[0.5; 4], 0.05).half, 0.0);
        assert_eq!(Interval::of(&[0.5], 0.05).high(), f64::INFINITY);
    }
}
