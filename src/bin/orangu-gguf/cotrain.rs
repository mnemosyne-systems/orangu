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

//! A training step's sequences spread over the channel's gguf nodes.
//!
//! Every step, each claimed node is sent the model's parameters, then takes
//! sequences one at a time from the step's list, while this node takes its
//! share of what is left, up to as many as it runs side by side: a faster
//! node takes more of them.
//! Once the list is empty this node also runs the sequences the others are
//! still at; a node it beats to one, or that ran none, is released, so a
//! node that costs more in transfer than it gives in compute does not stay
//! in the run. Each sequence's gradient is computed
//! from zero and comes back whole; the step's gradient is their sum in
//! sequence order, exactly as on one machine, so the weights a run
//! produces do not depend on how many nodes took part. A node that is lost
//! leaves its sequence to this one.
//!
//! What travels is coded by [`crate::wire`] when a node can take it (its
//! `open` answers with the version of the parameters it holds): a node that
//! holds the last step's parameters is sent their change, where that is
//! faster on its link than the floats, and every gradient comes back
//! without its zero blocks. A node that joined late, missed a step or
//! cannot take a change is sent the floats. [`Coding`] is read from
//! `ORANGU_GGUF_WIRE`. Either way a node ends the transfer holding the
//! same bits.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use rayon::prelude::*;

use crate::aligned::Aligned;
use crate::jobs::{Bytes, Reader, call_cut};
use crate::model4::{Arch, Model};
use crate::node::Claimed;
use crate::train::Network;

/// Floats in one message: parameters and gradients travel in pieces of at
/// most this many.
const PIECE: usize = 32 << 20;

/// How often a claimed link's reader wakes so it can notice that the link was
/// cut. On Windows a `shutdown` does not always wake a read already in
/// progress, so the socket is read with this timeout and the cut flag is
/// checked between reads.
const CUT_POLL: Duration = Duration::from_millis(100);

/// What a node holds for training: a model, and the gradient of the last
/// sequence it ran.
pub trait Trainee: Send {
    fn kind(&self) -> u32;
    fn config(&self) -> Vec<u8>;
    /// Parameters, as many as the gradient has.
    fn len(&self) -> usize;
    /// Writes `values` into the parameters from `offset`.
    fn load(&mut self, offset: usize, values: &[f32]) -> Result<()>;
    /// Runs one window, keeping its gradient; returns its loss.
    fn run(&mut self, window: &[u32], sequence: usize) -> f32;
    /// Floats `offset..offset + count` of the kept gradient.
    fn gradient(&self, offset: usize, count: usize) -> Result<&[f32]>;
    /// Applies a coded change to the parameters from `offset`.
    fn change(&mut self, offset: usize, data: &[u8]) -> Result<()>;
    /// The version of the parameters held: 0 for none known, or the
    /// complement of a version whose change is still arriving.
    fn version(&self) -> u64;
    fn set_version(&mut self, version: u64);
}

struct Held<N: Network> {
    model: N,
    grads: Aligned,
    version: u64,
}

impl<N: Network + Send> Trainee for Held<N> {
    fn kind(&self) -> u32 {
        N::kind(self.model.config())
    }
    fn config(&self) -> Vec<u8> {
        let mut out = Vec::new();
        N::write_config(&mut out, self.model.config()).expect("a Vec takes every write");
        out
    }
    fn len(&self) -> usize {
        self.grads.len()
    }
    fn load(&mut self, offset: usize, values: &[f32]) -> Result<()> {
        let (params, _) = self.model.parts();
        let end = offset
            .checked_add(values.len())
            .filter(|&end| end <= params.len())
            .ok_or_else(|| anyhow!("parameters {offset}+{} do not fit", values.len()))?;
        params[offset..end].copy_from_slice(values);
        Ok(())
    }
    fn run(&mut self, window: &[u32], sequence: usize) -> f32 {
        self.grads.fill(0.0);
        let (inputs, targets) = crate::train::inputs_and_targets(window, sequence);
        self.model.pass(&inputs, &targets, Some(&mut self.grads))
    }
    fn gradient(&self, offset: usize, count: usize) -> Result<&[f32]> {
        offset
            .checked_add(count)
            .filter(|&end| end <= self.grads.len())
            .map(|end| &self.grads[offset..end])
            .ok_or_else(|| anyhow!("gradient {offset}+{count} is out of range"))
    }
    fn change(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        let (params, _) = self.model.parts();
        let count = crate::wire::change_len(data)?;
        let end = offset
            .checked_add(count)
            .filter(|&end| end <= params.len())
            .ok_or_else(|| anyhow!("a change of parameters {offset}+{count} does not fit"))?;
        crate::wire::apply_change(&mut params[offset..end], data)
    }
    fn version(&self) -> u64 {
        self.version
    }
    fn set_version(&mut self, version: u64) {
        self.version = version;
    }
}

/// A model of `kind` and `config`, its parameters zero until loaded.
pub fn trainee(kind: u32, config: &[u8]) -> Result<Box<dyn Trainee>> {
    if Arch::of_kind(kind & !crate::model4::beside_a_file(kind)).is_none() {
        bail!("a gguf node does not train models of kind {kind}");
    }
    let cfg = Model::read_config(kind, &mut &config[..])?;
    let len = Model::parameters(&cfg)?;
    crate::state::node_holds(len)?;
    let model = Model::assemble(cfg, Aligned::zeros(len))?;
    Ok(Box::new(Held {
        grads: Aligned::zeros(model.gradient_len()),
        model,
        version: 0,
    }))
}

/// When the step this node is in last started: the parameters' first
/// piece, or the end of a pass.
static SINCE: std::sync::LazyLock<Mutex<Instant>> =
    std::sync::LazyLock::new(|| Mutex::new(Instant::now()));

/// A node's answer to a training job: `open` (kind and config), `weights`
/// (an offset and floats), `pass` (a window and the sequence length; the
/// loss back), `gradient` (an offset and a count; the floats back).
/// `open` answers with the version of the parameters held. `version` names
/// the parameters just sent as floats; `change` (the version held, the new
/// one, an offset and a coded change) turns them into the next step's, and
/// answers with the seconds it took; `sparse` is `gradient` coded without
/// its zero blocks.
pub fn serve(
    held: &mut Option<Box<dyn Trainee>>,
    name: &str,
    r: &mut Reader<'_>,
) -> Result<Vec<u8>> {
    match name {
        "open" => {
            let kind = u32::try_from(r.u64()?)?;
            let config = r.blob()?;
            if !held
                .as_ref()
                .is_some_and(|t| t.kind() == kind && t.config() == config)
            {
                *held = Some(trainee(kind, config)?);
                eprintln!(
                    "train: a model of kind {kind} opened, {} parameters",
                    held.as_ref().map_or(0, |t| t.len())
                );
            }
            Ok(held
                .as_ref()
                .map_or(0, |t| t.version())
                .to_le_bytes()
                .to_vec())
        }
        "version" => {
            let t = held
                .as_mut()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            t.set_version(r.u64()?);
            Ok(Vec::new())
        }
        "change" => {
            let t = held
                .as_mut()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            let (from, to) = (r.u64()?, r.u64()?);
            let offset = r.u64()? as usize;
            let data = r.blob()?;
            let expected = if offset == 0 { from } else { !to };
            if t.version() != expected {
                t.set_version(0);
                bail!("the parameters held are not the ones this change is from");
            }
            let began = Instant::now();
            if offset == 0 {
                *SINCE.lock().unwrap() = began;
            }
            t.set_version(0);
            t.change(offset, data)?;
            let count = crate::wire::change_len(data)?;
            if offset + count == t.len() {
                t.set_version(to);
                eprintln!(
                    "train: parameters changed, {:.0} MB in {:.1} s after the first piece",
                    t.len() as f64 * 4.0 / 1e6,
                    SINCE.lock().unwrap().elapsed().as_secs_f64()
                );
            } else {
                t.set_version(!to);
            }
            Ok(began.elapsed().as_secs_f64().to_le_bytes().to_vec())
        }
        "sparse" => {
            let t = held
                .as_ref()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            let offset = r.u64()? as usize;
            let count = r.u64()? as usize;
            Ok(crate::wire::encode_sparse(t.gradient(offset, count)?))
        }
        "weights" => {
            let t = held
                .as_mut()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            let offset = r.u64()? as usize;
            let values = r.floats()?;
            if offset == 0 {
                *SINCE.lock().unwrap() = Instant::now();
            }
            t.set_version(0);
            t.load(offset, &values)?;
            if offset + values.len() == t.len() {
                eprintln!(
                    "train: parameters received, {:.0} MB in {:.1} s after the first piece",
                    t.len() as f64 * 4.0 / 1e6,
                    SINCE.lock().unwrap().elapsed().as_secs_f64()
                );
            }
            Ok(Vec::new())
        }
        "pass" => {
            let t = held
                .as_mut()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            let window = r.tokens()?;
            let sequence = r.u64()? as usize;
            if sequence == 0 || window.len() != sequence + 1 {
                bail!(
                    "a window of {} tokens is not a sequence of {sequence}",
                    window.len()
                );
            }
            #[cfg(test)]
            let pause = tests::REMOTE_PAUSE_MS.load(std::sync::atomic::Ordering::Relaxed);
            #[cfg(test)]
            tests::pause_remote(pause);
            let began = Instant::now();
            let loss = t.run(&window, sequence);
            #[cfg(test)]
            if pause != 0 {
                tests::SLOW_PASS_DONE.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            eprintln!(
                "train: a sequence of {sequence} tokens ran in {:.1} s, loss {loss:.4}",
                began.elapsed().as_secs_f64()
            );
            *SINCE.lock().unwrap() = Instant::now();
            Ok(loss.to_le_bytes().to_vec())
        }
        "gradient" => {
            let t = held
                .as_ref()
                .ok_or_else(|| anyhow!("no model is open to train"))?;
            let offset = r.u64()? as usize;
            let count = r.u64()? as usize;
            let piece = bytemuck::cast_slice(t.gradient(offset, count)?).to_vec();
            if offset + count == t.len() {
                eprintln!(
                    "train: gradient sent, {:.0} MB in {:.1} s after the pass",
                    t.len() as f64 * 4.0 / 1e6,
                    SINCE.lock().unwrap().elapsed().as_secs_f64()
                );
            }
            Ok(piece)
        }
        other => bail!("a gguf node does not take train-{other}"),
    }
}

/// Sends `model`'s kind, config and parameters to `link`, stopping early if
/// the link is cut; whether the node codes what it sends back, and the
/// bytes sent.
fn send_model<N: Network>(
    link: &mut Claimed,
    model: &N,
    wire: &Wire,
    cut: &AtomicBool,
) -> Result<(bool, u64)> {
    let mut open = Bytes::default();
    open.u64(u64::from(N::kind(model.config())));
    let mut config = Vec::new();
    N::write_config(&mut config, model.config())?;
    open.blob(&config);
    let answer = call_cut(link, "train-open", open.0, cut)?;
    // A node that answers with nothing takes floats only.
    let held = <[u8; 8]>::try_from(answer.as_slice())
        .ok()
        .map(u64::from_le_bytes)
        .filter(|_| wire.coding != Coding::Off);
    let params = model.params();
    let plain = params.len() as u64 * 4;
    let began = Instant::now();
    if held.is_some_and(|h| wire.takes_change(h, &link.found.name)) {
        let mut sent = 0;
        for (i, piece) in params.chunks(PIECE).enumerate() {
            let data = wire.piece(i, piece);
            let mut w = Bytes::default();
            w.u64(wire.version);
            w.u64(wire.next);
            w.u64((i * PIECE) as u64);
            w.blob(data);
            sent += data.len() as u64;
            let took = call_cut(link, "train-change", w.0, cut)?;
            if let Ok(secs) = <[u8; 8]>::try_from(took.as_slice()) {
                wire.decoded(piece.len() as u64 * 4, f64::from_le_bytes(secs));
            }
        }
        wire.count(|t| {
            t.sent += sent;
            t.plain_sent += plain;
            t.changes += 1;
        });
        return Ok((true, sent));
    }
    for (i, piece) in params.chunks(PIECE).enumerate() {
        let mut w = Bytes::default();
        w.u64((i * PIECE) as u64);
        w.floats(piece);
        call_cut(link, "train-weights", w.0, cut)?;
    }
    if held.is_some() {
        let mut w = Bytes::default();
        w.u64(wire.next);
        call_cut(link, "train-version", w.0, cut)?;
    }
    wire.moved(&link.found.name, plain, began.elapsed().as_secs_f64());
    wire.count(|t| {
        t.sent += plain;
        t.plain_sent += plain;
        t.capable += usize::from(held.is_some());
    });
    Ok((held.is_some(), plain))
}

/// Runs `window` on `link` and brings its gradient back in `grads`, coded
/// if `sparse`, with the seconds the pass and the gradient's transfer took
/// and the bytes it came back in.
fn remote_pass(
    link: &mut Claimed,
    window: &[u32],
    sequence: usize,
    mut grads: Aligned,
    sparse: bool,
    wire: &Wire,
    cut: &AtomicBool,
) -> Result<(f32, Aligned, f64, f64, u64)> {
    let mut w = Bytes::default();
    w.tokens(window);
    w.u64(sequence as u64);
    let began = Instant::now();
    let loss = call_cut(link, "train-pass", w.0, cut)?;
    let passed = began.elapsed().as_secs_f64();
    let began = Instant::now();
    let loss = f32::from_le_bytes(
        loss.as_slice()
            .try_into()
            .map_err(|_| anyhow!("a loss came back as {} bytes", loss.len()))?,
    );
    let mut received = 0;
    for (i, piece) in grads.chunks_mut(PIECE).enumerate() {
        let mut w = Bytes::default();
        w.u64((i * PIECE) as u64);
        w.u64(piece.len() as u64);
        let job = if sparse {
            "train-sparse"
        } else {
            "train-gradient"
        };
        let data = call_cut(link, job, w.0, cut)?;
        received += data.len() as u64;
        if sparse {
            crate::wire::decode_sparse(piece, &data)?;
            continue;
        }
        if data.len() != piece.len() * 4 {
            bail!("a gradient piece came back as {} bytes", data.len());
        }
        for (g, b) in piece.iter_mut().zip(data.as_chunks::<4>().0) {
            *g = f32::from_le_bytes(*b);
        }
    }
    let fetched = began.elapsed().as_secs_f64();
    let plain = grads.len() as u64 * 4;
    wire.moved(&link.found.name, received, fetched);
    wire.count(|t| {
        t.received += received;
        t.plain_received += plain;
    });
    Ok((loss, grads, passed, fetched, received))
}

/// How parameters and gradients travel: `ORANGU_GGUF_WIRE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Coding {
    /// Floats both ways, as a node that cannot code is sent.
    Off,
    /// Gradients sparse; a change where the link is slow enough for coding
    /// it to pay.
    Auto,
    /// Gradients sparse, and a change to every node that holds the last
    /// parameters.
    On,
}

impl Coding {
    /// `0` or `off`, `1` or `on`, anything else `auto`.
    pub fn from_env() -> Self {
        match std::env::var("ORANGU_GGUF_WIRE").as_deref() {
            Ok("0" | "off") => Coding::Off,
            Ok("1" | "on") => Coding::On,
            _ => Coding::Auto,
        }
    }
}

/// What a step moved, in bytes.
#[derive(Debug, Clone, Copy, Default)]
pub struct Traffic {
    pub sent: u64,
    /// What `sent` would have been as floats.
    pub plain_sent: u64,
    pub received: u64,
    pub plain_received: u64,
    /// Nodes sent a change.
    pub changes: usize,
    /// Nodes sent floats that code.
    pub capable: usize,
}

/// What a run's coordinator keeps between steps for [`crate::wire`]: the
/// parameters every node that took the last step holds, and how fast each
/// link and the coding ran.
pub struct Wire {
    pub coding: Coding,
    /// The parameters as of `version`, while any node codes.
    last: Option<Aligned>,
    /// The version of `last`, 0 for none; and the version this step sends.
    version: u64,
    next: u64,
    /// This step's change, coded once per piece for every node.
    pieces: Vec<OnceLock<Vec<u8>>>,
    /// Bytes a second each link last moved plain data at.
    rates: Mutex<HashMap<String, f64>>,
    /// Bytes coded here, and decoded on the nodes, and the seconds each
    /// took.
    coded: Mutex<(u64, f64)>,
    decoded: Mutex<(u64, f64)>,
    /// A change's size against the floats', the last time one was coded.
    ratio: f64,
    traffic: Mutex<Traffic>,
}

impl Wire {
    pub fn new(coding: Coding) -> Self {
        // Versions start somewhere this run alone uses, below the top bit so
        // a version's complement is never one.
        let base = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64)
            ^ (u64::from(std::process::id()) << 32);
        let base = (base >> 2).max(1);
        Self {
            coding,
            last: None,
            version: 0,
            next: base,
            pieces: Vec::new(),
            rates: Mutex::new(HashMap::new()),
            coded: Mutex::new((0, 0.0)),
            decoded: Mutex::new((0, 0.0)),
            ratio: 0.65,
            traffic: Mutex::new(Traffic::default()),
        }
    }

    /// A new step, sending `len` parameters.
    fn begin(&mut self, len: usize) {
        self.pieces = (0..len.div_ceil(PIECE)).map(|_| OnceLock::new()).collect();
        *self.traffic.lock().unwrap() = Traffic::default();
    }

    /// The step is over and its nodes hold `params`: kept for the next
    /// step's change while any node codes.
    fn end(&mut self, params: &[f32]) -> Traffic {
        let traffic = *self.traffic.lock().unwrap();
        let (coded, plain) = self
            .pieces
            .iter()
            .enumerate()
            .filter_map(|(i, p)| {
                p.get()
                    .map(|c| (c.len(), PIECE.min(params.len() - i * PIECE) * 4))
            })
            .fold((0, 0), |(c, p), (dc, dp)| (c + dc, p + dp));
        if plain > 0 {
            self.ratio = coded as f64 / plain as f64;
        }
        self.pieces.clear();
        if traffic.changes + traffic.capable == 0 {
            self.last = None;
            self.version = 0;
        } else {
            let last = self
                .last
                .get_or_insert_with(|| Aligned::zeros(params.len()));
            last.par_chunks_mut(1 << 16)
                .zip(params.par_chunks(1 << 16))
                .for_each(|(l, p)| l.copy_from_slice(p));
            self.version = self.next;
        }
        self.next = self.next.wrapping_add(1).max(1) & (u64::MAX >> 1);
        traffic
    }

    /// Whether a node holding `held` is sent a change over `link`.
    fn takes_change(&self, held: u64, link: &str) -> bool {
        if self.last.is_none() || held != self.version || self.version == 0 {
            return false;
        }
        match self.coding {
            Coding::Off => false,
            Coding::On => true,
            Coding::Auto => {
                let Some(&rate) = self.rates.lock().unwrap().get(link) else {
                    return false;
                };
                // Until measured, about what a few cores reach.
                let per_byte = |m: &Mutex<(u64, f64)>| {
                    let (bytes, secs) = *m.lock().unwrap();
                    if bytes > 0 { secs / bytes as f64 } else { 1e-9 }
                };
                // A piece is coded while the one before it travels, so the
                // slower of the two is what a byte costs.
                let travel = self.ratio / rate + per_byte(&self.decoded);
                per_byte(&self.coded).max(travel) < 1.0 / rate
            }
        }
    }

    /// Piece `i` of the change to `piece`, coded by the first node to need
    /// it.
    fn piece(&self, i: usize, piece: &[f32]) -> &[u8] {
        self.pieces[i].get_or_init(|| {
            let last = self
                .last
                .as_ref()
                .expect("a change is only sent against kept parameters");
            let at = i * PIECE;
            let began = Instant::now();
            let coded = crate::wire::encode_change(&last[at..at + piece.len()], piece);
            let mut c = self.coded.lock().unwrap();
            c.0 += piece.len() as u64 * 4;
            c.1 += began.elapsed().as_secs_f64();
            coded
        })
    }

    fn decoded(&self, bytes: u64, secs: f64) {
        let mut c = self.decoded.lock().unwrap();
        c.0 += bytes;
        c.1 += secs;
    }

    /// `link` moved `bytes` in `secs`.
    fn moved(&self, link: &str, bytes: u64, secs: f64) {
        if secs > 0.0 && bytes > 0 {
            self.rates
                .lock()
                .unwrap()
                .insert(link.to_string(), bytes as f64 / secs);
        }
    }

    fn count(&self, f: impl FnOnce(&mut Traffic)) {
        f(&mut self.traffic.lock().unwrap());
    }
}

struct Shared {
    next: usize,
    retry: Vec<usize>,
    /// Windows a node is at, with the node's index in the links.
    running: Vec<(usize, usize, Instant)>,
    /// Windows this node also runs because their node is still at them.
    again: Vec<usize>,
    pending: BTreeMap<usize, (f32, Aligned)>,
    losses: Vec<f32>,
    /// Gradient buffers free for the next window.
    pool: Vec<Aligned>,
}

impl Shared {
    /// Whether window `i`'s result is in.
    fn done(&self, i: usize) -> bool {
        i < self.losses.len() || self.pending.contains_key(&i)
    }
}

/// One step's result: each window's loss, in order; how many windows each
/// node ran (this one first); and which claimed links were released on
/// purpose or lost, as indices into the links the step was given. Released
/// and lost links are gone from that list too. `released` and `lost` are
/// read by callers that need to tell the two apart (the step's tests do);
/// production logging already happens as each link goes.
#[cfg_attr(not(test), allow(dead_code))]
pub struct Step {
    pub losses: Vec<f32>,
    pub ran: Vec<usize>,
    pub released: Vec<usize>,
    pub lost: Vec<usize>,
    pub traffic: Traffic,
}

/// One step's gradient into `grads` (zero on the way in), each of `windows`
/// run here or on one of `links` and the results added in window order.
/// This node runs its share of the windows still to start, up to `at_once`
/// side by side, in buffers from `spare`; once none is left to start, it
/// runs the windows the nodes are still at, and a node it finishes one
/// before (its connection cut, its pass not waited for), or that ran none,
/// is released. `counted` is called after each window. Lost and released
/// links are removed, and reported separately so a caller can tell a link
/// that failed from one this step let go on purpose.
#[allow(clippy::too_many_arguments)]
pub fn step<N: Network>(
    model: &N,
    links: &mut Vec<Claimed>,
    windows: &[Vec<u32>],
    sequence: usize,
    grads: &mut [f32],
    spare: &mut Vec<Aligned>,
    at_once: usize,
    counted: &(dyn Fn() + Sync),
    wire: &mut Wire,
) -> Result<Step> {
    let len = grads.len();
    wire.begin(model.params().len());
    // Coded beside the step, piece by piece in order, when a node is expected
    // to take it: a link sends each piece once it is there, and this node's
    // own passes do not wait for the rest.
    let codes = links
        .iter()
        .any(|l| wire.takes_change(wire.version, &l.found.name));
    let coding: &Wire = wire;
    let keep = spare.len();
    let shared = Mutex::new(Shared {
        next: 0,
        retry: Vec::new(),
        running: Vec::new(),
        again: Vec::new(),
        pending: BTreeMap::new(),
        losses: Vec::with_capacity(windows.len()),
        pool: std::mem::take(spare),
    });
    let buffer = || {
        shared
            .lock()
            .unwrap()
            .pool
            .pop()
            .unwrap_or_else(|| Aligned::zeros(len))
    };
    let grads = Mutex::new(grads);
    // The next window to start, for `link` or (`None`) for this node.
    let pick = |link: Option<usize>| -> Option<usize> {
        let mut s = shared.lock().unwrap();
        let i = loop {
            match s.retry.pop() {
                Some(i) if s.done(i) || s.again.contains(&i) => continue,
                Some(i) => break Some(i),
                None => {
                    break (s.next < windows.len()).then(|| {
                        s.next += 1;
                        s.next - 1
                    });
                }
            }
        }?;
        if let Some(l) = link {
            s.running.push((i, l, Instant::now()));
        }
        Some(i)
    };
    // Adds every result that is next in order; a window's gradient is taken
    // as it is when it is the first. A window already in is dropped
    // (`None`); otherwise the links still at it are returned, with when
    // they started it.
    let deliver = |i: usize, loss: f32, part: Aligned| -> Option<Vec<(usize, Instant)>> {
        let mut s = shared.lock().unwrap();
        let overtaken: Vec<(usize, Instant)> = s
            .running
            .iter()
            .filter(|&&(w, _, _)| w == i)
            .map(|&(_, l, at)| (l, at))
            .collect();
        s.running.retain(|&(w, _, _)| w != i);
        if s.done(i) {
            // Back to the pool zero, as every buffer in it is.
            let mut part = part;
            part.par_chunks_mut(1 << 16).for_each(|c| c.fill(0.0));
            s.pool.push(part);
            return None;
        }
        counted();
        s.pending.insert(i, (loss, part));
        let mut sum = grads.lock().unwrap();
        while let Some((loss, mut part)) = {
            let at = s.losses.len();
            s.pending.remove(&at)
        } {
            let first = s.losses.is_empty();
            // Added in, and left zero for the pool.
            sum.par_chunks_mut(1 << 16)
                .zip(part.par_chunks_mut(1 << 16))
                .for_each(|(sum, part)| {
                    if first {
                        sum.copy_from_slice(part);
                    } else {
                        for (s, p) in sum.iter_mut().zip(part.iter()) {
                            *s += p;
                        }
                    }
                    part.fill(0.0);
                });
            s.losses.push(loss);
            s.pool.push(part);
        }
        Some(overtaken)
    };
    let names: Vec<String> = links.iter().map(|l| l.found.name.clone()).collect();
    // Each link's socket, to cut a link this node has overtaken.
    let sockets: Vec<_> = links.iter().map(|l| l.link.tcp.clone()).collect();
    let cut: Vec<AtomicBool> = (0..links.len()).map(|_| AtomicBool::new(false)).collect();
    let mut ran = vec![0usize; links.len() + 1];
    let lost = Mutex::new(vec![false; links.len()]);
    // Per link beaten to a window: how long it had been at it, and how long
    // it took here.
    let mut slow: Vec<Option<(f64, f64)>> = vec![None; links.len()];
    std::thread::scope(|scope| {
        if codes {
            scope.spawn(|| {
                let began = Instant::now();
                for (i, piece) in model.params().chunks(PIECE).enumerate() {
                    coding.piece(i, piece);
                }
                eprintln!(
                    "train: parameters' change coded in {:.1} s, beside the step",
                    began.elapsed().as_secs_f64()
                );
            });
        }
        let mut handles = Vec::new();
        for (l, link) in links.iter_mut().enumerate() {
            let (pick, deliver, buffer, shared, lost, cut) =
                (&pick, &deliver, &buffer, &shared, &lost, &cut);
            let wire = coding;
            handles.push(scope.spawn(move || {
                let mut count = 0;
                let name = link.found.name.clone();
                let began = Instant::now();
                // Read with a short timeout so a cut is noticed even when the
                // platform does not wake a read already in progress.
                if let Err(e) = link.link.tcp.set_read_timeout(Some(CUT_POLL)) {
                    eprintln!("train: {name}: cannot set the read timeout: {e:#}");
                }
                let (sparse, sent) = match send_model(link, model, wire, &cut[l]) {
                    Ok(sent) => sent,
                    Err(e) => {
                        eprintln!("train: {name} left out: {e:#}");
                        lost.lock().unwrap()[l] = true;
                        return count;
                    }
                };
                let secs = began.elapsed().as_secs_f64();
                eprintln!(
                    "train: {name}: parameters sent, {:.0} MB in {secs:.1} s ({:.0} MB/s)",
                    sent as f64 / 1e6,
                    sent as f64 / 1e6 / secs.max(1e-9)
                );
                while let Some(i) = pick(Some(l)) {
                    match remote_pass(link, &windows[i], sequence, buffer(), sparse, wire, &cut[l])
                    {
                        Ok((loss, part, passed, fetched, received)) => {
                            let used = deliver(i, loss, part).is_some();
                            eprintln!(
                                "train: {name}: sequence {i} ran in {passed:.1} s there, \
                                 gradient {:.0} MB back in {fetched:.1} s ({:.0} MB/s){}",
                                received as f64 / 1e6,
                                received as f64 / 1e6 / fetched.max(1e-9),
                                if used { "" } else { "; already done here" }
                            );
                            if used {
                                count += 1;
                            }
                        }
                        Err(_) if cut[l].load(Ordering::Relaxed) => {
                            shared.lock().unwrap().running.retain(|&(w, _, _)| w != i);
                            return count;
                        }
                        Err(e) => {
                            eprintln!(
                                "train: {} was lost ({e:#}); its sequence runs here",
                                link.found.name
                            );
                            let mut s = shared.lock().unwrap();
                            s.running.retain(|&(w, _, _)| w != i);
                            if !s.done(i) {
                                s.retry.push(i);
                            }
                            lost.lock().unwrap()[l] = true;
                            return count;
                        }
                    }
                }
                count
            }));
        }
        let mut local = 0;
        loop {
            // This node's share of what is still to start, so the nodes
            // still in the step have some left when they are ready.
            let live = handles.iter().filter(|h| !h.is_finished()).count();
            let unstarted = {
                let s = shared.lock().unwrap();
                windows.len() - s.next + s.retry.len()
            };
            let share = unstarted.div_ceil(live + 1).clamp(1, at_once.max(1));
            let mut group: Vec<usize> = std::iter::from_fn(|| pick(None)).take(share).collect();
            if group.is_empty() {
                let mut s = shared.lock().unwrap();
                let ahead: Vec<usize> = s
                    .running
                    .iter()
                    .map(|&(w, _, _)| w)
                    .filter(|&w| !s.again.contains(&w) && !s.done(w))
                    .take(at_once.max(1))
                    .collect();
                for &w in &ahead {
                    if let Some(&(_, l, at)) = s.running.iter().find(|r| r.0 == w) {
                        eprintln!(
                            "train: sequence {w} runs here too; {} has been at it {:.1} s",
                            names[l],
                            at.elapsed().as_secs_f64()
                        );
                    }
                }
                s.again.extend(&ahead);
                group = ahead;
            }
            if group.is_empty() {
                // A link lost after the list ran out leaves its window here.
                if handles.iter().all(|h| h.is_finished())
                    && shared.lock().unwrap().retry.is_empty()
                {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
                continue;
            }
            #[cfg(test)]
            std::thread::sleep(std::time::Duration::from_millis(
                tests::LOCAL_PAUSE_MS.load(std::sync::atomic::Ordering::Relaxed),
            ));
            let began = Instant::now();
            let mut parts: Vec<Aligned> = group.iter().map(|_| buffer()).collect();
            let losses: Vec<f32> = parts
                .par_iter_mut()
                .zip(group.par_iter())
                .map(|(part, &i)| {
                    // Zero: every buffer the pool holds is.
                    let (inputs, targets) = crate::train::inputs_and_targets(&windows[i], sequence);
                    model.pass(&inputs, &targets, Some(&mut part[..]))
                })
                .collect();
            eprintln!(
                "train: this node ran sequences {group:?} in {:.1} s",
                began.elapsed().as_secs_f64()
            );
            for ((&i, loss), part) in group.iter().zip(losses).zip(parts) {
                if let Some(overtaken) = deliver(i, loss, part) {
                    local += 1;
                    let here = began.elapsed().as_secs_f64();
                    for (l, at) in overtaken {
                        slow[l] = Some((at.elapsed().as_secs_f64(), here));
                        // Its pass is not waited for: the link is cut, and
                        // its thread ends when its read fails.
                        cut[l].store(true, Ordering::Relaxed);
                        let _ = sockets[l].shutdown(std::net::Shutdown::Both);
                    }
                }
            }
        }
        ran[0] = local;
        for (l, h) in handles.into_iter().enumerate() {
            ran[l + 1] = h.join().unwrap_or(0);
        }
    });
    let lost = lost.into_inner().unwrap();
    let mut released = Vec::new();
    let mut lost_links = Vec::new();
    let mut at = 0;
    links.retain(|link| {
        let l = at;
        at += 1;
        let idle = ran[at] == 0;
        let reason = if lost[at - 1] {
            lost_links.push(l);
            None
        } else if let Some((there, here)) = slow[at - 1] {
            released.push(l);
            Some(format!(
                "a sequence it had been at for {there:.1} s took {here:.1} s here"
            ))
        } else if idle {
            released.push(l);
            Some("the step's sequences were all taken before it was ready".to_string())
        } else {
            None
        };
        if let Some(reason) = reason {
            eprintln!("train: {} released: {reason}", link.found.name);
        }
        !lost[at - 1] && slow[at - 1].is_none() && !idle
    });
    let mut s = shared.into_inner().unwrap();
    s.pool.truncate(keep);
    *spare = s.pool;
    if s.losses.len() != windows.len() {
        bail!(
            "{} of {} sequences came back",
            s.losses.len(),
            windows.len()
        );
    }
    let traffic = wire.end(model.params());
    eprintln!(
        "train: step traffic: {:.0} of {:.0} MB of parameters sent ({} of {} nodes a change), \
         {:.0} of {:.0} MB of gradients back",
        traffic.sent as f64 / 1e6,
        traffic.plain_sent as f64 / 1e6,
        traffic.changes,
        traffic.changes + traffic.capable,
        traffic.received as f64 / 1e6,
        traffic.plain_received as f64 / 1e6,
    );
    Ok(Step {
        losses: s.losses,
        ran,
        released,
        lost: lost_links,
        traffic,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::model4;
    use crate::node::{Settings, Worker, claim};
    use std::sync::atomic::AtomicU64;

    /// How long this node waits before each of its own windows, so the
    /// others take some.
    pub static LOCAL_PAUSE_MS: AtomicU64 = AtomicU64::new(0);

    /// How long a node waits before each window it is sent, so this one
    /// overtakes it.
    pub static REMOTE_PAUSE_MS: AtomicU64 = AtomicU64::new(0);

    /// Set when a node's pass that had a test-only pause finished.
    pub static SLOW_PASS_DONE: AtomicBool = AtomicBool::new(false);

    /// Waits out a remote pass's test-only pause, ending early once the test
    /// clears `REMOTE_PAUSE_MS`. The worker is detached, so this lets it
    /// finish and exit soon after the test rather than sleeping the full
    /// pause.
    pub fn pause_remote(pause: u64) {
        let deadline = Instant::now() + Duration::from_millis(pause);
        while REMOTE_PAUSE_MS.load(Ordering::Relaxed) != 0 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            std::thread::sleep(left.min(Duration::from_millis(50)));
        }
    }

    /// The tests that set the pauses above run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    /// `nodes - 1` claimed in-process nodes.
    fn nodes(nodes: usize, name: &str) -> Vec<Claimed> {
        let found: Vec<_> = (0..nodes - 1)
            .map(|_| {
                let addr = Worker::start(settings()).unwrap().1;
                orangu::workers::channel::probe(
                    addr,
                    &orangu::workers::channel::channel_hash("cotrain", Some("s")),
                    None,
                )
                .unwrap()
            })
            .collect();
        let links = claim(&settings(), name, &found, "train");
        assert_eq!(links.len(), nodes - 1);
        links
    }

    /// Weights after several steps are the same, to the bit, sent as floats
    /// or as changes, on one, two and three nodes; a node that missed a step
    /// is sent the floats, and the weights are still the same.
    #[test]
    fn weights_are_the_same_coded_or_not() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // This node waits before each of its windows, so the others keep
        // taking some however loaded the machine is, and none is released.
        struct Unpause;
        impl Drop for Unpause {
            fn drop(&mut self) {
                LOCAL_PAUSE_MS.store(0, Ordering::Relaxed);
            }
        }
        let _unpause = Unpause;
        LOCAL_PAUSE_MS.store(300, Ordering::Relaxed);
        let start = model4::Model::new(model4::tests::tiny(), 11);
        let vocab = start.cfg.vocab;
        let sequence = 10;
        let len = start.params().len();
        let windows = |step: usize| -> Vec<Vec<u32>> {
            (0..6)
                .map(|w| {
                    (0..=sequence)
                        .map(|i| ((step * 7 + w * 5 + i * 3 + 1) % vocab) as u32)
                        .collect()
                })
                .collect()
        };
        let train = |nodes: usize, coding: Coding, miss: bool| -> (Vec<u32>, Vec<Traffic>) {
            let mut model = model4::Model::new(model4::tests::tiny(), 11);
            let mut links = self::nodes(nodes, &format!("w{nodes}{coding:?}{miss}"));
            let mut wire = Wire::new(coding);
            let mut traffic = Vec::new();
            let mut aside = Vec::new();
            for at in 0..4 {
                // The last node sits out the second step.
                if miss && at == 1 {
                    aside.push(links.pop().unwrap());
                }
                if miss && at == 2 {
                    links.append(&mut aside);
                }
                let mut grads = Aligned::zeros(len);
                let mut spare = vec![Aligned::zeros(len)];
                let step = step(
                    &model,
                    &mut links,
                    &windows(at),
                    sequence,
                    &mut grads,
                    &mut spare,
                    1,
                    &|| {},
                    &mut wire,
                )
                .unwrap();
                assert!(step.lost.is_empty() && step.released.is_empty());
                traffic.push(step.traffic);
                let (params, _) = model.parts();
                for (p, g) in params.iter_mut().zip(grads.iter()) {
                    *p -= 0.05 * g;
                }
            }
            (
                model.params().iter().map(|p| p.to_bits()).collect(),
                traffic,
            )
        };
        let (alone, _) = train(1, Coding::Off, false);
        for nodes in [2, 3] {
            let (plain, traffic) = train(nodes, Coding::Off, false);
            assert_eq!(plain, alone, "{nodes} nodes, floats");
            assert!(
                traffic
                    .iter()
                    .all(|t| t.changes == 0 && t.received == t.plain_received)
            );
            let (coded, traffic) = train(nodes, Coding::On, false);
            assert_eq!(coded, alone, "{nodes} nodes, coded");
            // Floats the first step, a change to every node after it.
            assert_eq!(traffic[0].changes, 0);
            assert!(traffic[1..].iter().all(|t| t.changes == nodes - 1));
            assert!(traffic[1..].iter().all(|t| t.sent < t.plain_sent));
            let back: (u64, u64) = traffic
                .iter()
                .fold((0, 0), |(r, p), t| (r + t.received, p + t.plain_received));
            // The test model's gradients have no zero block: at most the
            // bitmap is added.
            assert!(back.0 <= back.1 + back.1 / 1000, "{back:?}");
        }
        let (missed, traffic) = train(3, Coding::On, true);
        assert_eq!(missed, alone, "a node that missed a step");
        let changes: Vec<usize> = traffic.iter().map(|t| t.changes).collect();
        assert_eq!(changes, vec![0, 1, 1, 2]);
    }

    /// A change goes to a node holding the last parameters, under `auto`
    /// only over a link slow enough for coding to pay.
    #[test]
    fn a_change_goes_where_it_pays() {
        let mut wire = Wire::new(Coding::Auto);
        assert!(!wire.takes_change(0, "slow"), "nothing kept yet");
        wire.begin(4);
        wire.count(|t| t.capable = 1);
        wire.end(&[1.0; 4]);
        let held = wire.version;
        wire.moved("slow", 100_000_000, 1.0);
        wire.moved("fast", 5_000_000_000, 1.0);
        assert!(wire.takes_change(held, "slow"));
        assert!(!wire.takes_change(held, "fast"));
        assert!(!wire.takes_change(held, "unmeasured"));
        assert!(!wire.takes_change(held + 1, "slow"), "another version held");
        wire.coding = Coding::On;
        assert!(wire.takes_change(held, "fast"));
        assert!(!wire.takes_change(held + 1, "fast"));
        wire.coding = Coding::Off;
        assert!(!wire.takes_change(held, "slow"));

        // Coding as long as the change takes to travel, which together are
        // longer than the floats: it is done while the pieces travel, so it
        // still pays.
        wire.coding = Coding::Auto;
        wire.moved("even", 1_000_000_000, 1.0);
        *wire.decoded.lock().unwrap() = (1_000_000_000, 0.1);
        *wire.coded.lock().unwrap() = (1_000_000_000, 0.6);
        assert!(wire.takes_change(held, "even"));
        *wire.coded.lock().unwrap() = (1_000_000_000, 1.1);
        assert!(
            !wire.takes_change(held, "even"),
            "coding slower than the floats"
        );
    }

    fn settings() -> Settings {
        Settings {
            name: "cotrain".to_string(),
            secret: Some("s".to_string()),
            host: "127.0.0.1".to_string(),
            port: 0,
            server_port: 0,
            networks: Vec::new(),
            peers: Vec::new(),
            scan: false,
            tls: None,
        }
    }

    /// A step's gradient and losses are the same, to the bit, on one, two
    /// and three nodes, and the same as the single-machine loop's; a node
    /// this one beats to its sequence is released, and the step is still
    /// the same.
    #[test]
    fn a_step_is_the_same_on_one_two_and_three_nodes() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let model = model4::Model::new(model4::tests::tiny(), 7);
        let vocab = model.cfg.vocab;
        let sequence = 12;
        let windows: Vec<Vec<u32>> = (0..12)
            .map(|w| {
                (0..=sequence)
                    .map(|i| ((w * 5 + i * 3 + 1) % vocab) as u32)
                    .collect()
            })
            .collect();
        let len = model.params().len();
        let mut alone = Aligned::zeros(len);
        let mut spare = vec![Aligned::zeros(len)];
        let losses = crate::train::batch_gradient(
            &model,
            &windows,
            sequence,
            &mut alone,
            &mut spare,
            2,
            &|| {},
        );
        LOCAL_PAUSE_MS.store(40, std::sync::atomic::Ordering::Relaxed);
        for nodes in [1, 2, 3] {
            let workers: Vec<_> = (0..nodes - 1)
                .map(|_| Worker::start(settings()).unwrap().1)
                .collect();
            let found: Vec<_> = workers
                .iter()
                .map(|addr| {
                    orangu::workers::channel::probe(
                        *addr,
                        &orangu::workers::channel::channel_hash("cotrain", Some("s")),
                        None,
                    )
                    .unwrap()
                })
                .collect();
            let mut links = claim(&settings(), &format!("top{nodes}"), &found, "train");
            assert_eq!(links.len(), nodes - 1);
            let mut grads = Aligned::zeros(len);
            let mut spare = vec![Aligned::zeros(len)];
            let step = step(
                &model,
                &mut links,
                &windows,
                sequence,
                &mut grads,
                &mut spare,
                2,
                &|| {},
                &mut Wire::new(Coding::On),
            )
            .unwrap();
            assert!(step.lost.is_empty(), "{nodes} nodes lost {:?}", step.lost);
            assert_eq!(
                step.released.len() + step.lost.len() + links.len(),
                nodes - 1,
                "{nodes} nodes: claimed links went missing"
            );
            assert_eq!(step.ran.iter().sum::<usize>(), windows.len());
            for l in 0..nodes - 1 {
                if step.ran[l + 1] == 0 {
                    assert!(
                        step.released.contains(&l),
                        "{nodes} nodes: link {l} ran nothing but was not released"
                    );
                }
            }
            assert_eq!(
                step.losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>(),
                losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>(),
                "{nodes} nodes"
            );
            assert!(
                grads
                    .iter()
                    .zip(alone.iter())
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{nodes} nodes: the gradient differs"
            );
        }
        // The slow node's pass is far longer than any local pass, even on a
        // loaded machine, so the step returning before that pass finishes is
        // a property of the step and not of the machine's speed.
        REMOTE_PAUSE_MS.store(15000, std::sync::atomic::Ordering::Relaxed);
        SLOW_PASS_DONE.store(false, std::sync::atomic::Ordering::SeqCst);
        let addr = Worker::start(settings()).unwrap().1;
        let found = orangu::workers::channel::probe(
            addr,
            &orangu::workers::channel::channel_hash("cotrain", Some("s")),
            None,
        )
        .unwrap();
        let mut links = claim(&settings(), "slow", &[found], "train");
        assert_eq!(links.len(), 1);
        let mut grads = Aligned::zeros(len);
        let mut spare = vec![Aligned::zeros(len)];
        let step = step(
            &model,
            &mut links,
            &windows,
            sequence,
            &mut grads,
            &mut spare,
            2,
            &|| {},
            &mut Wire::new(Coding::Auto),
        )
        .unwrap();
        assert!(
            !SLOW_PASS_DONE.load(std::sync::atomic::Ordering::SeqCst),
            "the step waited for the slow node's pass"
        );
        REMOTE_PAUSE_MS.store(0, std::sync::atomic::Ordering::Relaxed);
        LOCAL_PAUSE_MS.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(links.is_empty(), "the slow node was kept");
        assert!(step.lost.is_empty(), "the slow node was lost");
        assert_eq!(step.released, vec![0], "the slow node was not released");
        assert_eq!(step.ran, vec![windows.len(), 0]);
        assert_eq!(
            step.losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>(),
            losses.iter().map(|l| l.to_bits()).collect::<Vec<_>>()
        );
        assert!(
            grads
                .iter()
                .zip(alone.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "the gradient differs"
        );
    }
}
