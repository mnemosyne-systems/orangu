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

//! Where a model is read: the cards the server would choose, or the cores.
//!
//! A model runs on a card when the weights the card would hold fit its free
//! memory. When they fit no one card but do fit the cards together, its
//! layers are spread over them in order, each card filled before the next;
//! otherwise it runs on the cores: a chunk is read at its full width, and a
//! model cut between a card and the cores answers that slower than the cores
//! alone. A mixture's routed experts stay in the host's memory and do not
//! count. The cards are Vulkan's (Metal's on Apple), or with `cuda` or
//! `rocm` that API's, one card. Devices round sums differently, so a run that
//! has to give the same bits on every machine asks for the cores
//! (`--device cpu`).

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail};
use orangu::engine::arch::ModelForward;
use orangu::engine::backend::{
    Backend, CpuBackend, CudaBackend, MultiDeviceBackend, VulkanBackend, device,
    device_resident_split, unsupported_tensor_types,
};
use orangu::engine::footprint::DeviceFootprint;
use orangu::engine::loader::LoadedModel;

/// The API the cards are reached through by default.
const API: wgpu::Backends = if cfg!(target_vendor = "apple") {
    wgpu::Backends::METAL
} else {
    wgpu::Backends::VULKAN
};

/// Room kept on a card beside the weights, for the cache and the scratch of
/// one chunk.
const ROOM: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Api {
    Wgpu,
    Cuda,
    Rocm,
}

#[derive(Clone)]
struct Card {
    index: usize,
    name: String,
    /// Bytes not yet planned for, where the driver reports its memory.
    free: Option<u64>,
}

impl Card {
    fn of(c: &device::DeviceCandidate) -> Self {
        Card {
            index: c.index,
            name: c.name.clone(),
            free: c.vram_total_bytes.map(|total| {
                total
                    .saturating_sub(c.vram_used_bytes().unwrap_or(0))
                    .saturating_sub(ROOM)
            }),
        }
    }

    fn fits(&self, bytes: u64) -> bool {
        self.free.is_none_or(|free| bytes <= free)
    }

    fn take(&mut self, bytes: u64) {
        if let Some(free) = &mut self.free {
            *free = free.saturating_sub(bytes);
        }
    }
}

/// Where a run's models are read.
#[derive(Clone)]
pub struct Place {
    api: Api,
    /// The best first; none for the cores.
    cards: Vec<Card>,
}

/// A backend to build a model on, its name, and the device of each of its
/// layers when it is spread over several.
pub type Chosen = (Arc<dyn Backend>, String, Option<Vec<usize>>);

impl Place {
    /// The cores.
    pub fn cpu() -> Self {
        Place {
            api: Api::Wgpu,
            cards: Vec::new(),
        }
    }

    /// What `--device` asks for: `cpu`, `auto`, a card by its number or a
    /// part of its name, or either of those after `cuda:` or `rocm:` (`cuda`
    /// alone is `cuda:auto`).
    pub fn choose(request: &str) -> Result<Self> {
        let request = request.trim();
        if request.eq_ignore_ascii_case("cpu") {
            return Ok(Self::cpu());
        }
        let (api, rest) = match request.split_once(':').unwrap_or((request, "auto")) {
            (api, rest) if api.eq_ignore_ascii_case("cuda") => (Api::Cuda, rest),
            (api, rest) if api.eq_ignore_ascii_case("rocm") => (Api::Rocm, rest),
            _ => (Api::Wgpu, request),
        };
        let wanted = device::DeviceRequest::parse(rest);
        let found = |api: Api| -> Result<Vec<Card>> {
            let cards = match api {
                Api::Wgpu => VulkanBackend::devices(API),
                Api::Cuda => CudaBackend::devices(),
                Api::Rocm => rocm_devices()?,
            };
            let chosen = match device::select_all(&cards, &wanted) {
                Ok(found) => found,
                Err(_) if wanted.is_auto() => Vec::new(),
                Err(e) => bail!("--device {request}: {e}"),
            };
            // Another API's card is one card: only Vulkan's are spread over.
            let most = if api == Api::Wgpu { usize::MAX } else { 1 };
            Ok(chosen
                .iter()
                .take(most)
                .map(|&at| Card::of(&cards[at]))
                .collect())
        };
        let mut cards = found(api)?;
        let mut api = api;
        // As the server goes on: the cards it would use after Vulkan's.
        if cards.is_empty() && api == Api::Wgpu && wanted.is_auto() {
            for next in [Api::Cuda, Api::Rocm] {
                if let Ok(more) = found(next)
                    && !more.is_empty()
                {
                    (api, cards) = (next, more);
                    break;
                }
            }
        }
        Ok(Place { api, cards })
    }

    /// Where a model just trained is read: the cores when training was kept on
    /// them (`ORANGU_GGUF_DEVICE=cpu`).
    pub fn trained() -> Result<Self> {
        let kept = std::env::var("ORANGU_GGUF_DEVICE").as_deref() == Ok("cpu");
        Self::choose(if kept { "cpu" } else { "auto" })
    }

    pub fn is_cpu(&self) -> bool {
        self.cards.is_empty()
    }

    pub fn name(&self) -> String {
        match self.cards.as_slice() {
            [] => format!("the cores ({} threads)", rayon::current_num_threads()),
            [card] => card.name.clone(),
            cards => cards
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>()
                .join(" + "),
        }
    }

    /// Builds `loaded` where it is to be read, and takes what it needs from
    /// the cards' free memory.
    ///
    /// Every model gets a device of its own: a card's caches know a weight by
    /// its address, which a tensor replaced since may have taken over.
    pub fn open(&mut self, loaded: &LoadedModel) -> Result<Opened> {
        let (backend, on, layers) = self.backend(loaded)?;
        let model = match layers {
            Some(layers) => {
                let mut spread = loaded.clone();
                spread.set_layer_devices(layers);
                orangu::engine::build::model(&spread, &backend)?
            }
            None => orangu::engine::build::model(loaded, &backend)?,
        };
        Ok(Opened::new(model, on))
    }

    /// The backend [`Self::open`] builds `loaded` on. A model spread over
    /// several cards is built only once [`LoadedModel::set_layer_devices`]
    /// has the devices this returns.
    pub fn backend(&mut self, loaded: &LoadedModel) -> Result<Chosen> {
        let (weights, _) = device_resident_split(loaded.resident_tensor_sizes());
        let types = || loaded.tensor_types();
        let Some(head) = self.cards.first_mut() else {
            return Ok(cpu());
        };
        if head.fits(weights) {
            let backend: Arc<dyn Backend> = match self.api {
                Api::Wgpu => Arc::new(
                    VulkanBackend::try_init_selected(API, &[head.index])
                        .with_context(|| format!("{} could not be brought up", head.name))?,
                ),
                Api::Cuda => Arc::new(
                    CudaBackend::try_init_index(head.index)
                        .with_context(|| format!("{} could not be brought up", head.name))?,
                ),
                Api::Rocm => rocm_backend(head.index, &head.name)?,
            };
            if unsupported_tensor_types(types(), &*backend).is_empty() {
                head.take(weights);
                return Ok((backend, head.name.clone(), None));
            }
            return Ok(cpu());
        }
        if self.api != Api::Wgpu || self.cards.len() < 2 {
            return Ok(cpu());
        }
        let per_layer = DeviceFootprint::weights_per_layer(loaded, loaded.config.n_layer);
        // The embedding, the output head and their norms stay on the first.
        let others = weights.saturating_sub(per_layer.iter().sum());
        let free: Vec<Option<u64>> = self.cards.iter().map(|c| c.free).collect();
        let Some(layers) = spread(&per_layer, others, &free) else {
            return Ok(cpu());
        };
        let mut devices: Vec<Arc<dyn Backend>> = Vec::new();
        for card in &self.cards {
            let gpu = VulkanBackend::try_init_selected(API, &[card.index])
                .with_context(|| format!("{} could not be brought up", card.name))?;
            if !unsupported_tensor_types(types(), &gpu).is_empty() {
                return Ok(cpu());
            }
            devices.push(Arc::new(gpu));
        }
        for (at, card) in self.cards.iter_mut().enumerate() {
            let mine = layers.iter().zip(&per_layer).filter(|(d, _)| **d == at);
            let bytes: u64 = mine.map(|(_, b)| b).sum::<u64>() + if at == 0 { others } else { 0 };
            card.take(bytes);
        }
        let name = self.name();
        Ok((
            Arc::new(MultiDeviceBackend::new(devices)),
            name,
            Some(layers),
        ))
    }
}

fn cpu() -> Chosen {
    (Arc::new(CpuBackend), Place::cpu().name(), None)
}

/// The device of each of the layers of `per_layer` bytes, filling the cards of
/// `free` bytes in order, the first holding `first` more: `None` when they
/// do not fit, or fit the first card alone.
fn spread(per_layer: &[u64], first: u64, free: &[Option<u64>]) -> Option<Vec<usize>> {
    let room: Vec<u64> = free.iter().map(|f| f.unwrap_or(u64::MAX)).collect();
    let mut left = room.first()?.checked_sub(first)?;
    let mut at = 0;
    let mut layers = Vec::with_capacity(per_layer.len());
    for &bytes in per_layer {
        while bytes > left {
            at += 1;
            left = *room.get(at)?;
        }
        left -= bytes;
        layers.push(at);
    }
    (at > 0).then_some(layers)
}

#[cfg(feature = "rocm")]
fn rocm_devices() -> Result<Vec<device::DeviceCandidate>> {
    Ok(orangu::engine::backend::RocmBackend::devices())
}

#[cfg(not(feature = "rocm"))]
fn rocm_devices() -> Result<Vec<device::DeviceCandidate>> {
    bail!("--device rocm: this build has no ROCm (rebuild with `--features rocm`)")
}

#[cfg(feature = "rocm")]
fn rocm_backend(index: usize, name: &str) -> Result<Arc<dyn Backend>> {
    Ok(Arc::new(
        orangu::engine::backend::RocmBackend::try_init_index(index)
            .with_context(|| format!("{name} could not be brought up"))?,
    ))
}

#[cfg(not(feature = "rocm"))]
fn rocm_backend(_index: usize, _name: &str) -> Result<Arc<dyn Backend>> {
    unreachable!("no ROCm card is chosen without ROCm")
}

/// The logits at every position of a chunk.
pub type Rows = Vec<Vec<f32>>;

/// A model where it is read.
///
/// It is read on a thread of its own: the engine keeps a device's scratch
/// buffers by thread, and two models here are on two devices.
pub struct Opened {
    chunks: Option<Sender<Job>>,
    reader: Option<JoinHandle<()>>,
    /// The device, for the log.
    pub on: String,
}

type Job = (Vec<u32>, Sender<Result<Rows>>);

impl Opened {
    fn new(model: Arc<dyn ModelForward>, on: String) -> Self {
        let (chunks, jobs) = channel::<Job>();
        let reader = std::thread::spawn(move || {
            for (chunk, answer) in jobs {
                // Nobody waiting for an answer is no reason to stop.
                let _ = answer.send(crate::kl::rows(&*model, &chunk));
            }
        });
        Opened {
            chunks: Some(chunks),
            reader: Some(reader),
            on,
        }
    }

    /// Starts reading `chunk` from a fresh context; its rows come back by the
    /// receiver.
    pub fn start(&self, chunk: &[u32]) -> Receiver<Result<Rows>> {
        let (answer, rows) = channel();
        // A reader that is gone shows as an answer that never comes.
        if let Some(chunks) = &self.chunks {
            let _ = chunks.send((chunk.to_vec(), answer));
        }
        rows
    }

    /// Every position's logits of `chunk`, read from a fresh context.
    pub fn rows(&self, chunk: &[u32]) -> Result<Rows> {
        finish(self.start(chunk))
    }
}

/// Waits for what [`Opened::start`] began.
pub fn finish(rows: Receiver<Result<Rows>>) -> Result<Rows> {
    rows.recv()
        .context("reading the model stopped; the reason is above")?
}

impl Drop for Opened {
    /// The card's memory is free once this returns.
    fn drop(&mut self) {
        self.chunks = None;
        if let Some(reader) = self.reader.take() {
            let _ = reader.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Layers go to the first card while they fit, then the next; a model
    /// the first holds alone, or the cards together cannot, is not spread.
    #[test]
    fn layers_fill_the_cards_in_order() {
        let free = [Some(10), Some(100)];
        assert_eq!(spread(&[3, 3, 3, 3], 2, &free), Some(vec![0, 0, 1, 1]));
        assert_eq!(spread(&[3, 3], 2, &free), None);
        assert_eq!(spread(&[60, 60], 0, &free), None);
        assert_eq!(spread(&[3, 3, 3], 11, &free), None);
        // A card that reports no memory takes what is left.
        assert_eq!(
            spread(&[8, 8, 8], 0, &[Some(10), None]),
            Some(vec![0, 1, 1])
        );
    }
}
