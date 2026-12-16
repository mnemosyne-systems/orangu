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

//! How parameters and gradients travel between training nodes, smaller
//! than as plain floats and exactly as they are.
//!
//! Parameters go as the change since the version a node already holds: each
//! float's bits XORed with the old ones. A step moves a weight a little, so
//! the sign, the exponent and the top of the mantissa are mostly unchanged
//! and the XOR's high bytes are mostly zero. The XOR is split into byte
//! planes (every float's lowest byte, then every second byte, and so on),
//! and the two high planes of each block are deflated, or kept as they are
//! where that is smaller. The two low planes, the bottom of the mantissa,
//! change like noise and are kept as they are without trying. Blocks are
//! coded and decoded in parallel.
//!
//! Gradients go block-sparse: a bitmap of the blocks of [`GRAIN`] floats
//! that hold any bit set, then those blocks. The embedding rows of tokens a
//! sequence never had, and the experts it never chose, are all zero and do
//! not travel. A negative zero has a bit set, so it is sent as it is.

use std::io::{Read, Write};

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;

/// Floats in one independently coded block of a parameter change.
const BLOCK: usize = 1 << 18;

/// Floats a bit of a sparse gradient's bitmap stands for.
pub const GRAIN: usize = 256;

/// A plane as it is.
const STORED: u8 = 0;
/// A plane deflated.
const DEFLATED: u8 = 1;
/// The low planes, which are not tried with deflate.
const LOW: usize = 2;
/// A plane of zeros.
const ZERO: u8 = 2;

/// `new`'s bits against `old`'s, coded: what [`apply_change`] turns `old`
/// into `new` with.
pub fn encode_change(old: &[f32], new: &[f32]) -> Vec<u8> {
    assert_eq!(old.len(), new.len());
    let blocks: Vec<Vec<u8>> = old
        .par_chunks(BLOCK)
        .zip(new.par_chunks(BLOCK))
        .map(|(old, new)| encode_block(old, new))
        .collect();
    let mut out = Vec::with_capacity(8 + blocks.iter().map(|b| b.len() + 8).sum::<usize>());
    out.extend_from_slice(&(old.len() as u64).to_le_bytes());
    for b in &blocks {
        out.extend_from_slice(&(b.len() as u64).to_le_bytes());
    }
    for b in &blocks {
        out.extend_from_slice(b);
    }
    out
}

fn encode_block(old: &[f32], new: &[f32]) -> Vec<u8> {
    let x: Vec<u32> = old
        .iter()
        .zip(new)
        .map(|(o, w)| o.to_bits() ^ w.to_bits())
        .collect();
    let mut out = Vec::new();
    for p in 0..4 {
        let plane: Vec<u8> = x.iter().map(|v| (v >> (8 * p)) as u8).collect();
        let plane = &plane[..];
        if plane.iter().all(|&b| b == 0) {
            out.push(ZERO);
            continue;
        }
        if p < LOW {
            out.push(STORED);
            out.extend_from_slice(&(plane.len() as u64).to_le_bytes());
            out.extend_from_slice(plane);
            continue;
        }
        let mut z = flate2::write::DeflateEncoder::new(
            Vec::with_capacity(plane.len() / 2),
            flate2::Compression::fast(),
        );
        z.write_all(plane).expect("a Vec takes every write");
        let deflated = z.finish().expect("a Vec takes every write");
        let (kind, bytes) = if deflated.len() < plane.len() {
            (DEFLATED, &deflated[..])
        } else {
            (STORED, plane)
        };
        out.push(kind);
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(bytes);
    }
    out
}

/// One plane's bytes into their place in each float's XOR.
fn add_plane(x: &mut [u32], plane: &[u8], p: usize) {
    for (x, &b) in x.iter_mut().zip(plane) {
        *x |= u32::from(b) << (8 * p);
    }
}

/// The parameters a change from [`encode_change`] is for.
pub fn change_len(data: &[u8]) -> Result<usize> {
    let mut r = data;
    Ok(take_u64(&mut r)? as usize)
}

/// Turns `params`, the old version, into the new one [`encode_change`]
/// coded against it.
pub fn apply_change(params: &mut [f32], data: &[u8]) -> Result<()> {
    let mut r = data;
    let n = take_u64(&mut r)? as usize;
    if n != params.len() {
        bail!("a change of {n} parameters is not for {}", params.len());
    }
    let count = n.div_ceil(BLOCK);
    let mut blocks = Vec::with_capacity(count);
    let lens: Vec<usize> = (0..count)
        .map(|_| take_u64(&mut r).map(|l| l as usize))
        .collect::<Result<_>>()?;
    for len in lens {
        if len > r.len() {
            bail!("a parameter change is cut short");
        }
        let (head, rest) = r.split_at(len);
        blocks.push(head);
        r = rest;
    }
    if !r.is_empty() {
        bail!("a parameter change has {} bytes too many", r.len());
    }
    params
        .par_chunks_mut(BLOCK)
        .zip(blocks.into_par_iter())
        .try_for_each(|(params, block)| apply_block(params, block))
}

fn apply_block(params: &mut [f32], mut r: &[u8]) -> Result<()> {
    let n = params.len();
    let mut x = vec![0u32; n];
    let mut plane = vec![0u8; n];
    for p in 0..4 {
        let kind = *r.first().ok_or_else(|| anyhow!("a plane is missing"))?;
        r = &r[1..];
        if kind == ZERO {
            continue;
        }
        let len = take_u64(&mut r)? as usize;
        if len > r.len() {
            bail!("a plane is cut short");
        }
        let (bytes, rest) = r.split_at(len);
        r = rest;
        match kind {
            STORED if len == n => add_plane(&mut x, bytes, p),
            DEFLATED => {
                let mut z = flate2::read::DeflateDecoder::new(bytes);
                z.read_exact(&mut plane)?;
                if z.read(&mut [0u8])? != 0 {
                    bail!("a plane inflates to more than {n} bytes");
                }
                add_plane(&mut x, &plane, p);
            }
            _ => bail!("a plane of kind {kind} and {len} bytes is not one of {n}"),
        }
    }
    if !r.is_empty() {
        bail!("a block has {} bytes too many", r.len());
    }
    for (p, x) in params.iter_mut().zip(&x) {
        *p = f32::from_bits(p.to_bits() ^ x);
    }
    Ok(())
}

/// `grads` with its all-zero blocks of [`GRAIN`] floats left out.
pub fn encode_sparse(grads: &[f32]) -> Vec<u8> {
    let grains: Vec<bool> = grads
        .par_chunks(GRAIN)
        .map(|g| g.iter().any(|v| v.to_bits() != 0))
        .collect();
    let head = 8 + grains.len().div_ceil(8);
    let end = head
        + grads
            .chunks(GRAIN)
            .zip(&grains)
            .filter(|(_, k)| **k)
            .map(|(g, _)| g.len() * 4)
            .sum::<usize>();
    let mut out = vec![0u8; end];
    out[..8].copy_from_slice(&(grads.len() as u64).to_le_bytes());
    for (i, _) in grains.iter().enumerate().filter(|(_, k)| **k) {
        out[8 + i / 8] |= 1 << (i % 8);
    }
    // Kept grains copied in runs a thread each.
    let (_, body) = out.split_at_mut(head);
    let mut runs: Vec<(&[f32], &mut [u8])> = Vec::new();
    let mut body = body;
    for (g, &k) in grads.chunks(GRAIN).zip(&grains) {
        if k {
            let (dst, rest) = std::mem::take(&mut body).split_at_mut(g.len() * 4);
            runs.push((g, dst));
            body = rest;
        }
    }
    runs.par_chunks_mut(1024).for_each(|run| {
        for (g, dst) in run.iter_mut() {
            dst.copy_from_slice(bytemuck::cast_slice(g));
        }
    });
    out
}

/// Fills `grads` from what [`encode_sparse`] wrote, zero where it left out.
pub fn decode_sparse(grads: &mut [f32], data: &[u8]) -> Result<()> {
    let mut r = data;
    let n = take_u64(&mut r)? as usize;
    if n != grads.len() {
        bail!("a gradient of {n} floats is not one of {}", grads.len());
    }
    let count = n.div_ceil(GRAIN);
    let bytes = count.div_ceil(8);
    if r.len() < bytes {
        bail!("a sparse gradient is cut short");
    }
    let (bits, mut values) = r.split_at(bytes);
    for (i, g) in grads.chunks_mut(GRAIN).enumerate() {
        if bits[i / 8] & (1 << (i % 8)) == 0 {
            g.fill(0.0);
            continue;
        }
        let len = g.len() * 4;
        if values.len() < len {
            bail!("a sparse gradient is cut short");
        }
        let (head, rest) = values.split_at(len);
        for (v, b) in g.iter_mut().zip(head.as_chunks::<4>().0) {
            *v = f32::from_le_bytes(*b);
        }
        values = rest;
    }
    if !values.is_empty() {
        bail!("a sparse gradient has {} bytes too many", values.len());
    }
    Ok(())
}

fn take_u64(r: &mut &[u8]) -> Result<u64> {
    if r.len() < 8 {
        bail!("a coded message is cut short");
    }
    let (head, rest) = r.split_at(8);
    *r = rest;
    Ok(u64::from_le_bytes(head.try_into()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.1
            })
            .collect()
    }

    /// A step's change comes back to the bit, specials and odd lengths
    /// included, and is smaller than the floats.
    #[test]
    fn a_change_is_applied_to_the_bit() {
        for n in [0, 1, 255, BLOCK, BLOCK * 2 + 77] {
            let old = noise(n, 1);
            let mut new: Vec<f32> = old
                .iter()
                .zip(noise(n, 2))
                .map(|(o, d)| o - d * 1e-3)
                .collect();
            if n > 4 {
                new[0] = -0.0;
                new[1] = f32::NAN;
                new[2] = f32::INFINITY;
                new[3] = f32::from_bits(1);
            }
            let coded = encode_change(&old, &new);
            let mut got = old.clone();
            apply_change(&mut got, &coded).unwrap();
            assert!(
                got.iter()
                    .zip(&new)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{n}"
            );
            if n >= BLOCK {
                assert!(coded.len() < n * 4, "{} of {}", coded.len(), n * 4);
            }
        }
        let same = noise(BLOCK, 3);
        assert!(encode_change(&same, &same).len() < 64);
    }

    /// A change for another length, or cut short, is refused.
    #[test]
    fn a_damaged_change_is_refused() {
        let old = noise(1000, 1);
        let new = noise(1000, 2);
        let coded = encode_change(&old, &new);
        assert!(apply_change(&mut old.clone()[..999], &coded).is_err());
        assert!(apply_change(&mut old.clone(), &coded[..coded.len() - 1]).is_err());
    }

    /// Zero blocks are left out and come back zero; a negative zero and a
    /// short last block travel as they are.
    #[test]
    fn a_sparse_gradient_comes_back_to_the_bit() {
        let n = GRAIN * 10 + 7;
        let mut g = vec![0.0f32; n];
        g[GRAIN * 3 + 5] = 1.5;
        g[GRAIN * 6] = -0.0;
        g[n - 1] = -2.0;
        let coded = encode_sparse(&g);
        assert_eq!(coded.len(), 8 + 2 + (2 * GRAIN + 7) * 4);
        let mut got = vec![9.0f32; n];
        decode_sparse(&mut got, &coded).unwrap();
        assert!(got.iter().zip(&g).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(decode_sparse(&mut got[..n - 1], &coded).is_err());
        assert!(decode_sparse(&mut got, &coded[..coded.len() - 1]).is_err());
    }
}
