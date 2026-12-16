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

//! The optimizer's two moments, and how many bytes they take.
//!
//! AdamW keeps two numbers for every parameter, a running mean of its gradient
//! and one of its square. As `f32` they are half of a run's state and two
//! thirds of a checkpoint. They steer a step and are not part of the model, so
//! a manifest can have them kept shorter ([`Moments`]):
//!
//! - `bf16` drops the lower half of each float, rounding to the nearest.
//! - `8bit` keeps a byte for each: a small float whose exponents are counted
//!   from a byte that [`BLOCK`] neighbours share. Of the second moment it keeps the
//!   root, which spans half the exponents. An update moves a mean by less than
//!   such a byte's step, and would be lost each time if the nearest were taken;
//!   so a value goes up or down by a chance that is right on average. The
//!   chance is a function of the step and the parameter, so a run is the same
//!   every time, on any number of threads, and after it is resumed.
//!
//! Either way a step is computed in `f32` and the weights see its exact result;
//! only what is carried to the next step is rounded.

use rayon::prelude::*;
use serde::Deserialize;

/// How the moments are kept: the manifest's `moments`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
pub enum Moments {
    #[default]
    #[serde(rename = "f32")]
    F32,
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "8bit")]
    Byte,
}

/// Values that are coded together.
pub const BLOCK: usize = 64;
/// Bytes of a block of [`Moments::Byte`]: the shared exponent, and the values.
const BYTE_BLOCK: usize = BLOCK + 1;
/// Blocks a thread takes at a time.
const BLOCKS: usize = 256;

impl Moments {
    pub fn name(self) -> &'static str {
        match self {
            Moments::F32 => "f32",
            Moments::Bf16 => "bf16",
            Moments::Byte => "8bit",
        }
    }

    /// Bytes one moment of `n` parameters takes.
    pub fn bytes(self, n: usize) -> usize {
        match self {
            Moments::F32 => n * 4,
            Moments::Bf16 => n * 2,
            Moments::Byte => n.div_ceil(BLOCK) * BYTE_BLOCK,
        }
    }

    /// The number in a checkpoint that says how its moments are kept.
    pub fn code(self) -> u64 {
        self as u64
    }

    pub fn of_code(code: u64) -> Option<Self> {
        [Moments::F32, Moments::Bf16, Moments::Byte]
            .into_iter()
            .find(|m| m.code() == code)
    }

    /// Rewrites `from`, the bytes of a moment kept as `self`, as `to` in `out`.
    /// They start at a block.
    pub fn convert(self, from: &[u8], to: Moments, out: &mut [u8], n: usize, second: bool) {
        let mut values = [0f32; BLOCK];
        for at in (0..n).step_by(BLOCK) {
            let len = BLOCK.min(n - at);
            let part = |m: Moments| m.bytes(at)..m.bytes(at + len);
            values.fill(0.0);
            self.read(&from[part(self)], &mut values, second);
            to.write(&mut out[part(to)], &values, second);
        }
    }

    fn read(self, from: &[u8], values: &mut [f32; BLOCK], second: bool) {
        match self {
            Moments::F32 => {
                for (v, b) in values.iter_mut().zip(from.as_chunks::<4>().0) {
                    *v = f32::from_le_bytes(*b);
                }
            }
            Moments::Bf16 => Bf16::read(from, values),
            Moments::Byte if second => {
                read_root(from, values);
                values.iter_mut().for_each(|v| *v *= *v);
            }
            Moments::Byte => read_signed(from, values),
        }
    }

    fn write(self, to: &mut [u8], values: &[f32; BLOCK], second: bool) {
        // Half of a step, whatever the step: to the nearest.
        let nearest = [1 << 31; BLOCK];
        match self {
            Moments::F32 => {
                for (b, v) in to.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                    *b = v.to_le_bytes();
                }
            }
            Moments::Bf16 => Bf16::write(to, values),
            Moments::Byte if second => write_root(to, &values.map(f32::sqrt), &nearest),
            Moments::Byte => write_signed(to, values, &nearest),
        }
    }
}

/// What a step of AdamW needs beside the state.
#[derive(Debug, Clone, Copy)]
pub struct Step<'a> {
    pub step: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub lr: f32,
    /// What the gradient is multiplied by first.
    pub scale: f32,
    /// How much the weights from a parameter on decay, ordered by the
    /// parameter.
    pub decay: &'a [(usize, f32)],
}

/// One step over the parameters from `start` on, with both moments kept as
/// `kept`, not `f32`. `start` is at a block.
pub fn apply(
    kept: Moments,
    step: &Step,
    start: usize,
    params: &mut [f32],
    grads: &[f32],
    first: &mut [u8],
    second: &mut [u8],
) {
    debug_assert!(start.is_multiple_of(BLOCK));
    let bytes = kept.bytes(BLOCK) * BLOCKS;
    params
        .par_chunks_mut(BLOCK * BLOCKS)
        .zip(grads.par_chunks(BLOCK * BLOCKS))
        .zip(first.par_chunks_mut(bytes))
        .zip(second.par_chunks_mut(bytes))
        .enumerate()
        .for_each(|(n, (((p, g), m), v))| {
            let start = start + n * BLOCK * BLOCKS;
            match kept {
                Moments::Bf16 => blocks::<Bf16>(step, start, p, g, m, v),
                Moments::Byte => blocks::<Byte>(step, start, p, g, m, v),
                Moments::F32 => unreachable!("f32 moments are stepped where they lie"),
            }
        });
}

/// One way to keep a block of both moments.
trait Keep {
    const BYTES: usize;
    /// The first moment, and the second's root or the second itself.
    fn load(m: &[u8], v: &[u8], first: &mut [f32; BLOCK], second: &mut [f32; BLOCK]);
    /// Stores what [`stepped`] left; `at` is the block's first parameter.
    fn store(
        m: &mut [u8],
        v: &mut [u8],
        first: &[f32; BLOCK],
        second: &[f32; BLOCK],
        step: u64,
        at: usize,
    );
}

fn blocks<K: Keep>(
    step: &Step,
    start: usize,
    params: &mut [f32],
    grads: &[f32],
    first: &mut [u8],
    second: &mut [u8],
) {
    let decay = step.decay;
    let mut next = decay.partition_point(|&(from, _)| from <= start);
    let mut rate = [next.checked_sub(1).map_or(0.0, |i| decay[i].1); BLOCK];
    let (mut m, mut v) = ([0f32; BLOCK], [0f32; BLOCK]);
    let state = first.chunks_mut(K::BYTES).zip(second.chunks_mut(K::BYTES));
    for (n, ((p, g), (kept_m, kept_v))) in params
        .chunks_mut(BLOCK)
        .zip(grads.chunks(BLOCK))
        .zip(state)
        .enumerate()
    {
        let at = start + n * BLOCK;
        let mut changed = false;
        while let Some(&(from, r)) = decay.get(next)
            && from < at + BLOCK
        {
            rate[from - at..].fill(r);
            next += 1;
            changed = true;
        }
        K::load(kept_m, kept_v, &mut m, &mut v);
        if let (Ok(p), Ok(g)) = (
            <&mut [f32; BLOCK]>::try_from(&mut *p),
            <&[f32; BLOCK]>::try_from(g),
        ) {
            stepped(step, p, g, &mut m, &mut v, &rate);
        } else {
            let (mut whole, mut gradient) = ([0f32; BLOCK], [0f32; BLOCK]);
            whole[..p.len()].copy_from_slice(p);
            gradient[..g.len()].copy_from_slice(g);
            stepped(step, &mut whole, &gradient, &mut m, &mut v, &rate);
            p.copy_from_slice(&whole[..p.len()]);
        }
        K::store(kept_m, kept_v, &m, &v, step.step, at);
        if changed {
            rate = [rate[BLOCK - 1]; BLOCK];
        }
    }
}

/// AdamW over one block, in `f32`.
#[inline(always)]
fn stepped(
    step: &Step,
    p: &mut [f32; BLOCK],
    g: &[f32; BLOCK],
    m: &mut [f32; BLOCK],
    v: &mut [f32; BLOCK],
    decay: &[f32; BLOCK],
) {
    let correction1 = 1.0 - step.beta1.powi(step.step as i32);
    let correction2 = 1.0 - step.beta2.powi(step.step as i32);
    for i in 0..BLOCK {
        let g = g[i] * step.scale;
        m[i] = step.beta1 * m[i] + (1.0 - step.beta1) * g;
        v[i] = step.beta2 * v[i] + (1.0 - step.beta2) * g * g;
        let m_hat = m[i] / correction1;
        let v_hat = v[i] / correction2;
        p[i] -= step.lr * (m_hat / (v_hat.sqrt() + step.eps) + decay[i] * p[i]);
    }
}

struct Bf16;

impl Bf16 {
    fn read(from: &[u8], values: &mut [f32; BLOCK]) {
        for (v, b) in values.iter_mut().zip(from.as_chunks::<2>().0) {
            *v = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        }
    }

    /// To the nearest, and to the even one of two as near.
    fn write(to: &mut [u8], values: &[f32; BLOCK]) {
        for (b, v) in to.as_chunks_mut::<2>().0.iter_mut().zip(values) {
            let bits = v.to_bits();
            let up = 0x7FFF + ((bits >> 16) & 1);
            *b = ((bits.wrapping_add(up) >> 16) as u16).to_le_bytes();
        }
    }
}

impl Keep for Bf16 {
    const BYTES: usize = BLOCK * 2;

    fn load(m: &[u8], v: &[u8], first: &mut [f32; BLOCK], second: &mut [f32; BLOCK]) {
        Bf16::read(m, first);
        Bf16::read(v, second);
    }

    fn store(
        m: &mut [u8],
        v: &mut [u8],
        first: &[f32; BLOCK],
        second: &[f32; BLOCK],
        _: u64,
        _: usize,
    ) {
        Bf16::write(m, first);
        Bf16::write(v, second);
    }
}

struct Byte;

impl Keep for Byte {
    const BYTES: usize = BYTE_BLOCK;

    fn load(m: &[u8], v: &[u8], first: &mut [f32; BLOCK], second: &mut [f32; BLOCK]) {
        read_signed(m, first);
        read_root(v, second);
        second.iter_mut().for_each(|v| *v *= *v);
    }

    fn store(
        m: &mut [u8],
        v: &mut [u8],
        first: &[f32; BLOCK],
        second: &[f32; BLOCK],
        step: u64,
        at: usize,
    ) {
        let key = mixed(step as u32 ^ ((at as u64 >> 32) as u32).rotate_left(16));
        let mut chance = [0u32; BLOCK];
        for (i, c) in chance.iter_mut().enumerate() {
            *c = mixed((at as u32).wrapping_add(i as u32) ^ key);
        }
        write_signed(m, first, &chance);
        chance.iter_mut().for_each(|c| *c = mixed(!*c));
        write_root(v, &second.map(f32::sqrt), &chance);
    }
}

#[inline(always)]
fn mixed(x: u32) -> u32 {
    let x = (x ^ (x >> 15)).wrapping_mul(0x85EB_CA77);
    let x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE3D);
    x ^ (x >> 16)
}

/// A byte is the top bits of a float whose exponent is counted from the
/// block's: `MANTISSA` bits of it are the mantissa's, and the other values it
/// takes are sixteen powers of two, up to the block's largest. What is smaller
/// than all of them is nothing.
const SIGNED_SHIFT: u32 = 23 - 3;
const ROOT_SHIFT: u32 = 23 - 4;

/// The exponent a block's values are counted from, which none of them reaches
/// when it is rounded up.
#[inline(always)]
fn top(values: &[f32; BLOCK], shift: u32) -> u8 {
    let mut most = 0u32;
    for v in values {
        most = most.max(v.to_bits() & 0x7FFF_FFFF);
    }
    ((most + (1 << shift) - 1) >> 23) as u8
}

/// The bits of the float just below the smallest a block has.
#[inline(always)]
fn base(top: u8) -> i32 {
    (i32::from(top) - 15) << 23
}

#[inline(always)]
fn write_signed(to: &mut [u8], values: &[f32; BLOCK], chance: &[u32; BLOCK]) {
    let top = top(values, SIGNED_SHIFT);
    let base = base(top);
    to[0] = top;
    let mut codes = [0u8; BLOCK];
    for i in 0..BLOCK {
        let bits = values[i].to_bits();
        let up = (chance[i] >> (32 - SIGNED_SHIFT)) as i32;
        let code = ((bits & 0x7FFF_FFFF) as i32 - base + up) >> SIGNED_SHIFT;
        codes[i] = code.clamp(0, 127) as u8 | ((bits >> 24) as u8 & 0x80);
    }
    to[1..].copy_from_slice(&codes);
}

#[inline(always)]
fn read_signed(from: &[u8], values: &mut [f32; BLOCK]) {
    let base = base(from[0]);
    let Ok(codes) = <&[u8; BLOCK]>::try_from(&from[1..]) else {
        return;
    };
    for i in 0..BLOCK {
        let code = i32::from(codes[i] & 0x7F);
        let bits = (base + (code << SIGNED_SHIFT)).max(0) as u32;
        let bits = if code == 0 { 0 } else { bits };
        values[i] = f32::from_bits(bits | u32::from(codes[i] & 0x80) << 24);
    }
}

/// Values that are not negative. One that is not zero stays so: the step
/// divides by it.
#[inline(always)]
fn write_root(to: &mut [u8], values: &[f32; BLOCK], chance: &[u32; BLOCK]) {
    let top = top(values, ROOT_SHIFT);
    let base = base(top);
    to[0] = top;
    let mut codes = [0u8; BLOCK];
    for i in 0..BLOCK {
        let bits = values[i].to_bits() as i32;
        let up = (chance[i] >> (32 - ROOT_SHIFT)) as i32;
        let code = (bits - base + up) >> ROOT_SHIFT;
        codes[i] = code.clamp(i32::from(bits != 0), 255) as u8;
    }
    to[1..].copy_from_slice(&codes);
}

#[inline(always)]
fn read_root(from: &[u8], values: &mut [f32; BLOCK]) {
    let base = base(from[0]);
    let Ok(codes) = <&[u8; BLOCK]>::try_from(&from[1..]) else {
        return;
    };
    for i in 0..BLOCK {
        let code = i32::from(codes[i]);
        let bits = (base + (code << ROOT_SHIFT)).max(0) as u32;
        values[i] = f32::from_bits(if code == 0 { 0 } else { bits });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values over ten powers of ten, of both signs.
    fn values() -> [f32; BLOCK] {
        std::array::from_fn(|i| {
            let size = 10f32.powf(-3.0 - (i % 5) as f32) * (1.0 + i as f32 * 0.013);
            if i % 3 == 0 { -size } else { size }
        })
    }

    #[test]
    fn a_value_comes_back_to_the_bits_kept() {
        let wanted = values();
        for (kept, second, off) in [
            (Moments::F32, false, 0.0),
            (Moments::Bf16, false, 1.0 / 256.0),
            (Moments::Bf16, true, 1.0 / 256.0),
            // Half a step of an eighth, and of a sixteenth squared.
            (Moments::Byte, false, 1.0 / 16.0),
            (Moments::Byte, true, 1.0 / 15.5),
        ] {
            let wanted = if second { wanted.map(f32::abs) } else { wanted };
            let mut bytes = vec![0u8; kept.bytes(BLOCK)];
            kept.write(&mut bytes, &wanted, second);
            let mut back = [0f32; BLOCK];
            kept.read(&bytes, &mut back, second);
            for (a, b) in back.iter().zip(&wanted) {
                assert!((a - b).abs() <= b.abs() * off, "{kept:?} {second}: {a} {b}");
            }
            // What is kept is kept exactly when it is written again.
            let mut again = vec![0u8; bytes.len()];
            kept.write(&mut again, &back, second);
            assert_eq!(again, bytes, "{kept:?}");
        }
        let mut bytes = vec![7u8; BYTE_BLOCK];
        Moments::Byte.write(&mut bytes, &[0.0; BLOCK], true);
        let mut back = [1f32; BLOCK];
        Moments::Byte.read(&bytes, &mut back, true);
        assert_eq!(back, [0.0; BLOCK]);
    }

    /// Rounding up and down evens out, which is what lets a mean follow
    /// updates smaller than a byte's step.
    #[test]
    fn a_byte_is_right_on_average() {
        let wanted = values();
        let roots = wanted.map(f32::abs);
        let (mut first, mut second) = ([0f64; BLOCK], [0f64; BLOCK]);
        const TIMES: u64 = 4000;
        for step in 1..=TIMES {
            let (mut m, mut v) = ([0u8; BYTE_BLOCK], [0u8; BYTE_BLOCK]);
            Byte::store(&mut m, &mut v, &wanted, &roots.map(|r| r * r), step, 640);
            let (mut a, mut b) = ([0f32; BLOCK], [0f32; BLOCK]);
            read_signed(&m, &mut a);
            read_root(&v, &mut b);
            for i in 0..BLOCK {
                first[i] += f64::from(a[i]) / TIMES as f64;
                second[i] += f64::from(b[i]) / TIMES as f64;
            }
        }
        for i in 0..BLOCK {
            assert!((first[i] / f64::from(wanted[i]) - 1.0).abs() < 0.005);
            assert!((second[i] / f64::from(roots[i]) - 1.0).abs() < 0.003);
        }
    }

    /// A root that is small beside its block's is never taken for zero.
    #[test]
    fn a_step_never_divides_by_a_root_rounded_away() {
        let mut values = [1e-12f32; BLOCK];
        values[0] = 1.0;
        let mut bytes = [0u8; BYTE_BLOCK];
        write_root(&mut bytes, &values, &[0; BLOCK]);
        let mut back = [0f32; BLOCK];
        read_root(&bytes, &mut back);
        assert!(back.iter().all(|&v| v > 0.0));
    }

    #[test]
    fn one_kind_is_rewritten_as_another() {
        let n = 3 * BLOCK + 10;
        let values: Vec<f32> = (0..n).map(|i| 1e-3 * (1.0 + i as f32)).collect();
        let from: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        for second in [false, true] {
            for to in [Moments::Bf16, Moments::Byte] {
                let mut kept = vec![0u8; to.bytes(n)];
                Moments::F32.convert(&from, to, &mut kept, n, second);
                let mut back = vec![0u8; n * 4];
                to.convert(&kept, Moments::F32, &mut back, n, second);
                for (b, v) in back.as_chunks::<4>().0.iter().zip(&values) {
                    assert!((f32::from_le_bytes(*b) / v - 1.0).abs() < 0.07);
                }
            }
        }
    }
}
