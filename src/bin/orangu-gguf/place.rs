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

//! Where a model is read: the card the server would choose, or the cores.
//!
//! A model runs on the card when the weights the card would hold fit its free
//! memory, and on the cores otherwise: a chunk is read at its full width, and
//! a model cut between the two answers that slower than the cores alone. A
//! mixture's routed experts stay in the host's memory and do not count.
//! Devices round sums differently, so a run that has to give the same bits on
//! every machine asks for the cores (`--device cpu`).

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::thread::JoinHandle;

use anyhow::{Context, Result, bail};
use orangu::engine::arch::ModelForward;
use orangu::engine::backend::{
    Backend, CpuBackend, VulkanBackend, device, device_resident_split, unsupported_tensor_types,
};
use orangu::engine::loader::LoadedModel;

/// The API the cards are reached through.
const API: wgpu::Backends = if cfg!(target_vendor = "apple") {
    wgpu::Backends::METAL
} else {
    wgpu::Backends::VULKAN
};

/// Room kept on a card beside the weights, for the cache and the scratch of
/// one chunk.
const ROOM: u64 = 1 << 30;

#[derive(Clone)]
struct Card {
    index: usize,
    name: String,
    /// Bytes not yet planned for, where the driver reports its memory.
    free: Option<u64>,
}

/// Where a run's models are read.
#[derive(Clone)]
pub struct Place {
    card: Option<Card>,
}

impl Place {
    /// The cores.
    pub fn cpu() -> Self {
        Place { card: None }
    }

    /// What `--device` asks for: `cpu`, `auto`, or a card by its number or a
    /// part of its name.
    pub fn choose(request: &str) -> Result<Self> {
        if request.trim().eq_ignore_ascii_case("cpu") {
            return Ok(Self::cpu());
        }
        let request = device::DeviceRequest::parse(request);
        let cards = VulkanBackend::devices(API);
        let chosen = match device::select_all(&cards, &request) {
            Ok(found) => found.first().map(|&at| &cards[at]),
            Err(_) if request.is_auto() => None,
            Err(e) => bail!("--device {request}: {e}"),
        };
        Ok(Place {
            card: chosen.map(|c| Card {
                index: c.index,
                name: c.name.clone(),
                free: c.vram_total_bytes.map(|total| {
                    total
                        .saturating_sub(c.vram_used_bytes().unwrap_or(0))
                        .saturating_sub(ROOM)
                }),
            }),
        })
    }

    /// Where a model just trained is read: the cores when training was kept on
    /// them (`ORANGU_GGUF_DEVICE=cpu`).
    pub fn trained() -> Result<Self> {
        let kept = std::env::var("ORANGU_GGUF_DEVICE").as_deref() == Ok("cpu");
        Self::choose(if kept { "cpu" } else { "auto" })
    }

    pub fn is_cpu(&self) -> bool {
        self.card.is_none()
    }

    pub fn name(&self) -> String {
        match &self.card {
            Some(card) => card.name.clone(),
            None => format!("the cores ({} threads)", rayon::current_num_threads()),
        }
    }

    /// Builds `loaded` where it is to be read, and takes what it needs from
    /// the card's free memory.
    ///
    /// Every model gets a device of its own: a card's caches know a weight by
    /// its address, which a tensor replaced since may have taken over.
    pub fn open(&mut self, loaded: &LoadedModel) -> Result<Opened> {
        let (backend, on) = self.backend(loaded)?;
        let model = orangu::engine::build::model(loaded, &backend)?;
        Ok(Opened::new(model, on))
    }

    /// The backend [`Self::open`] builds `loaded` on, and its name.
    pub fn backend(&mut self, loaded: &LoadedModel) -> Result<(Arc<dyn Backend>, String)> {
        if let Some(card) = &mut self.card {
            let (weights, _) = device_resident_split(loaded.resident_tensor_sizes());
            if card.free.is_none_or(|free| weights <= free) {
                let gpu = VulkanBackend::try_init_selected(API, &[card.index])
                    .with_context(|| format!("{} could not be brought up", card.name))?;
                if unsupported_tensor_types(loaded.tensor_types(), &gpu).is_empty() {
                    if let Some(free) = &mut card.free {
                        *free -= weights;
                    }
                    return Ok((Arc::new(gpu), card.name.clone()));
                }
            }
        }
        Ok((Arc::new(CpuBackend), Place::cpu().name()))
    }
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
