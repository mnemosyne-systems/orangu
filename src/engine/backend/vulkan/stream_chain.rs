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

//! A narrow pass's residual *streams* kept on the device across
//! consecutive layers, for a model whose sub-layers read a fixed weighted
//! sum of several streams and write back into all of them.
//!
//! The chain is recorded into one command buffer for as long as nothing on
//! the host needs an answer. Two things do: a mixture-of-experts layer,
//! whose router logits and latent row come home so the host can evaluate
//! the routed experts, and an attention layer, whose projections do. Each
//! is one readback a layer. The shared expert is submitted on its own right
//! behind that readback's submission, so the device runs it while the host
//! works on the routed ones.
//!
//! A pass is one decode token, or a few rows: a verify's, which follow each
//! other in one sequence, or a batch's, each in its own. Every row is
//! recorded as one token would be, over resources of its own, and they share
//! the submissions and the readbacks.
//!
//! The gated delta product steps its state in the cache's device mirror
//! (`VulkanStateMirror`), the same one the gated-delta layers use, so
//! snapshots and rollbacks need nothing of their own.

use super::*;
use crate::engine::kv_cache::{DeviceStateAccess, Fresh};

/// The most streams [`StreamMeta`] has room for.
const MAX_STREAMS: usize = 4;

/// One sub-layer's stream weights: the sum it reads, the weight each stream
/// gives its output, and `[n, n]` row-major, how the streams mix.
#[derive(Clone, Copy)]
pub struct StreamWeights<'a> {
    pub read: &'a [f32],
    pub write: &'a [f32],
    pub mix: &'a [f32],
}

/// A gated delta product's weights and widths — see
/// `shader_source_gated_product_step`.
#[derive(Clone, Copy)]
pub struct GatedProduct<'a> {
    pub n_head: usize,
    pub key: usize,
    pub value: usize,
    pub steps: usize,
    pub d_conv: usize,
    pub l2_eps: f32,
    pub wq: &'a QuantMatrix,
    pub wk: &'a QuantMatrix,
    pub wv: &'a QuantMatrix,
    pub wg: &'a QuantMatrix,
    pub beta: &'a QuantMatrix,
    pub alpha: &'a QuantMatrix,
    pub conv1d: &'a [f32],
    pub dt_bias: &'a [f32],
    pub a: &'a [f32],
    pub norm: &'a [f32],
}

impl GatedProduct<'_> {
    fn channels(&self) -> usize {
        self.n_head * (self.key + self.steps * (self.key + self.value))
    }

    fn inner(&self) -> usize {
        self.n_head * self.value
    }
}

#[derive(Clone, Copy)]
pub enum ChainMixer<'a> {
    Product(GatedProduct<'a>),
    /// Attention the host evaluates: the projections run here.
    Attention {
        wq: &'a QuantMatrix,
        wk: &'a QuantMatrix,
        wv: &'a QuantMatrix,
    },
}

/// The device's half of a latent mixture of experts; `ChainFfn`'s `up` and
/// `down` are its shared expert.
#[derive(Clone, Copy)]
pub struct ChainMoe<'a> {
    pub read: &'a [f32],
    pub norm: &'a [f32],
    pub gate_inp: &'a QuantMatrix,
    pub latent_down: &'a QuantMatrix,
    pub latent_up: &'a QuantMatrix,
}

/// A gate-less feed-forward with the clamped squared ReLU.
#[derive(Clone, Copy)]
pub struct ChainFfn<'a> {
    pub norm: &'a [f32],
    pub streams: StreamWeights<'a>,
    pub up: &'a QuantMatrix,
    pub down: &'a QuantMatrix,
    pub moe: Option<ChainMoe<'a>>,
}

/// One layer, as the chain runs it.
#[derive(Clone, Copy)]
pub struct ChainLayer<'a> {
    pub eps: f32,
    pub relu_clamp: f32,
    pub norm: &'a [f32],
    pub streams: StreamWeights<'a>,
    pub mixer: ChainMixer<'a>,
    pub wo: &'a QuantMatrix,
    pub ffn: Option<ChainFfn<'a>>,
}

impl<'a> ChainLayer<'a> {
    fn weights(&self) -> Vec<&'a QuantMatrix> {
        let mut all = vec![self.wo];
        match self.mixer {
            ChainMixer::Product(p) => all.extend([p.wq, p.wk, p.wv, p.wg, p.beta, p.alpha]),
            ChainMixer::Attention { wq, wk, wv } => all.extend([wq, wk, wv]),
        }
        if let Some(f) = self.ffn {
            all.extend([f.up, f.down]);
            if let Some(m) = f.moe {
                all.extend([m.gate_inp, m.latent_down, m.latent_up]);
            }
        }
        all
    }
}

/// The most rows a chain takes. Each reads a layer's weights again, where a
/// wider pass's kernels read them once.
pub const MAX_ROWS: usize = 8;

/// One row of a pass: the slot its sequence decodes in, and how many of the
/// pass's rows precede it in that sequence.
#[derive(Clone, Copy)]
pub struct ChainRow {
    pub slot: usize,
    pub index: usize,
}

impl ChainRow {
    /// The slot this row's cached resources go by: its sequence's own for
    /// the first, one past any real slot's for those behind it.
    fn resources(&self) -> usize {
        self.slot | (self.index << 16)
    }
}

/// What a mixture layer's router hands the host, a row after a row.
pub struct Routed {
    pub logits: Vec<f32>,
    pub latent: Vec<f32>,
}

/// What an attention layer's projections hand the host, a row after a row.
pub struct Projected {
    /// The normed rows the projections read.
    pub x: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub routed: Option<Routed>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StreamMeta {
    n_embd: u32,
    n_stream: u32,
    /// The write kernel adds its second input when this is 1.
    two_inputs: u32,
    eps: f32,
    weights: [f32; MAX_STREAMS],
    mix: [[f32; MAX_STREAMS]; MAX_STREAMS],
}

type Entry = Arc<Mutex<CachedOpResources>>;

fn lock(entry: &Entry) -> std::sync::MutexGuard<'_, CachedOpResources> {
    entry.lock().unwrap_or_else(|p| p.into_inner())
}

/// Projections that read one input row, which lives in the first one's own
/// input region.
struct Fan {
    entries: Vec<Entry>,
    /// Every projection but the first: its bind group over the shared row,
    /// and over the shared quantized row where both are on the integer dot.
    shared: Vec<SharedInputDispatch>,
}

struct ProductResources {
    layout: RecurrentScratch,
    proj: wgpu::Buffer,
    consts: wgpu::Buffer,
    meta: wgpu::Buffer,
    conv: wgpu::ComputePipeline,
    step: wgpu::ComputePipeline,
    /// Both kernels' bind group, over the state mirror's scratch it was
    /// built for: another sequence's cache brings another mirror.
    bound: Mutex<Option<(wgpu::Buffer, wgpu::BindGroup)>>,
}

struct MoeResources {
    read: wgpu::BindGroup,
    fan: Fan,
    latent_up: Entry,
}

struct FfnResources {
    read: wgpu::BindGroup,
    up: Entry,
    activate: wgpu::BindGroup,
    down: Entry,
    write: wgpu::BindGroup,
    moe: Option<MoeResources>,
}

/// One layer's bind groups and buffers, for one slot.
pub(super) struct LayerResources {
    read: wgpu::BindGroup,
    fan: Fan,
    product: Option<ProductResources>,
    wo: Entry,
    write: wgpu::BindGroup,
    ffn: Option<FfnResources>,
}

/// A layer by its output projection (`QuantMatrix::cache_key`), and the slot.
type LayerKey = ((usize, usize), usize);

/// Heads, key, value, sub-steps, convolution width.
type ProductKey = (u32, u32, u32, u32, u32);

/// The chain's state on the backend.
#[derive(Default)]
pub(super) struct StreamChains {
    layers: Mutex<HashMap<LayerKey, Arc<LayerResources>>>,
    /// The streams themselves, one buffer a slot and width.
    streams: Mutex<HashMap<(usize, usize), wgpu::Buffer>>,
    /// Where a readback's pieces are copied together, by the first row's
    /// slot and the size.
    gathers: Mutex<HashMap<(usize, u64), wgpu::Buffer>>,
    /// Each product layer's constants, which every row reads.
    consts: Mutex<HashMap<(usize, usize), wgpu::Buffer>>,
    product_pipelines: Mutex<HashMap<ProductKey, (wgpu::ComputePipeline, wgpu::ComputePipeline)>>,
    kernels: std::sync::OnceLock<StreamKernels>,
}

impl StreamChains {
    /// Forgets every bind group over a cached op's buffers, with the ops.
    pub(super) fn clear(&self) {
        self.layers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

struct StreamKernels {
    read: wgpu::ComputePipeline,
    write: wgpu::ComputePipeline,
    activate: wgpu::ComputePipeline,
}

/// How many workgroups of 256 cover `elems`.
fn groups_of_256(elems: usize) -> u32 {
    (elems as u32).div_ceil(256)
}

impl VulkanBackend {
    fn elem4_pipeline(&self, label: &str, source: String) -> wgpu::ComputePipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        self.device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&self.elem4_pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
    }

    fn stream_kernels(&self) -> &StreamKernels {
        self.stream_chains.kernels.get_or_init(|| StreamKernels {
            read: self.elem4_pipeline(
                "orangu-server stream read pipeline",
                vulkan_shaders::shader_source_stream_read(),
            ),
            write: self.elem4_pipeline(
                "orangu-server stream write pipeline",
                vulkan_shaders::shader_source_stream_write(),
            ),
            activate: self.elem4_pipeline(
                "orangu-server clamped squared relu pipeline",
                vulkan_shaders::shader_source_clamped_relu_squared(),
            ),
        })
    }

    /// Whether [`StreamChain`] can run `layer` on this device: every weight
    /// resident here in a type with a kernel, and the widths inside what
    /// the kernels and the device's workgroups hold.
    pub fn chains_streams(&self, layer: &ChainLayer<'_>) -> bool {
        let n = layer.streams.read.len();
        let limits = self.device.limits();
        let product_fits = match layer.mixer {
            ChainMixer::Product(p) => {
                // Sub-steps' keys and the query, their products, a head's row.
                let vectors = p.steps + 1;
                let shared = (vectors * p.key + vectors * vectors + p.value) * 4;
                p.value <= 256.min(limits.max_compute_invocations_per_workgroup as usize)
                    && p.value <= limits.max_compute_workgroup_size_x as usize
                    && shared <= limits.max_compute_workgroup_storage_size as usize
                    && p.n_head <= limits.max_compute_workgroups_per_dimension as usize
                    && (1..=8).contains(&p.d_conv)
                    && (1..=8).contains(&p.steps)
            }
            ChainMixer::Attention { .. } => true,
        };
        !self.q4_k_mmvq
            && (1..=MAX_STREAMS).contains(&n)
            && limits.max_compute_invocations_per_workgroup >= 256
            && product_fits
            && layer
                .weights()
                .iter()
                .all(|w| SUPPORTED_TYPES.contains(&w.ggml_type()) && !self.is_streamed(w))
    }

    fn storage_with(&self, label: &str, values: &[f32]) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: (values.len().max(4) as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&buffer, 0, bytemuck::cast_slice(values));
        buffer
    }

    fn fan(&self, weights: &[&QuantMatrix], slot: usize) -> Fan {
        let entries: Vec<Entry> = weights.iter().map(|w| self.op_entry_for(w, slot)).collect();
        let shared = {
            let first = lock(&entries[0]);
            let q8 = self
                .entry_on_integer_dot(weights[0], &first)
                .then(|| first.mmvq.as_ref())
                .flatten();
            weights[1..]
                .iter()
                .zip(&entries[1..])
                .map(|(w, entry)| {
                    let g = lock(entry);
                    let float = self.matmul_bind_group_with_input(
                        w,
                        &first.x_buffer,
                        first.x_offset,
                        first.x_len,
                        &g,
                    );
                    let integer = q8.filter(|_| self.entry_on_integer_dot(w, &g)).map(|m| {
                        self.matmul_bind_group_with_input(w, &m.q8_buffer, 0, m.q8_len, &g)
                    });
                    (float, integer)
                })
                .collect()
        };
        Fan { entries, shared }
    }

    fn record_fan(&self, pass: &mut wgpu::ComputePass<'_>, weights: &[&QuantMatrix], fan: &Fan) {
        let first = lock(&fan.entries[0]);
        self.record_entry_quantize(pass, weights[0], &first);
        self.record_entry_matmul(pass, weights[0], &first);
        for ((w, entry), (float, integer)) in
            weights[1..].iter().zip(&fan.entries[1..]).zip(&fan.shared)
        {
            let g = lock(entry);
            match integer {
                Some(bg) => self.record_mmvq_matmul_shared(pass, w, &g, bg),
                None => self.record_matmul_shared_input(
                    pass,
                    w,
                    &g,
                    float,
                    &first.x_buffer,
                    first.x_offset,
                ),
            }
        }
    }

    fn record_one(&self, pass: &mut wgpu::ComputePass<'_>, w: &QuantMatrix, entry: &Entry) {
        let g = lock(entry);
        self.record_entry_quantize(pass, w, &g);
        self.record_entry_matmul(pass, w, &g);
    }

    fn product_resources(
        &self,
        p: &GatedProduct<'_>,
        wo: &QuantMatrix,
        rms_eps: f32,
    ) -> ProductResources {
        let (channels, inner) = (p.channels(), p.inner());
        let layout = RecurrentScratch {
            state_len: inner * p.key,
            tail_len: inner,
            conv_len: channels * (p.d_conv - 1),
            inputs_len: channels,
        };
        let consts = self
            .stream_chains
            .consts
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(wo.cache_key())
            .or_insert_with(|| {
                self.storage_with(
                    "orangu-server gated product constants",
                    &[p.conv1d, p.dt_bias, p.a, p.norm].concat(),
                )
            })
            .clone();
        let key: ProductKey = (
            p.n_head as u32,
            p.key as u32,
            p.value as u32,
            p.steps as u32,
            p.d_conv as u32,
        );
        let (conv, step) = self
            .stream_chains
            .product_pipelines
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_insert_with(|| {
                (
                    self.elem4_pipeline(
                        "orangu-server gated product conv pipeline",
                        vulkan_shaders::shader_source_gated_product_conv(
                            channels as u32,
                            key.4,
                            layout.conv_off() as u32,
                            layout.inputs_off() as u32,
                        ),
                    ),
                    self.elem4_pipeline(
                        "orangu-server gated product step pipeline",
                        vulkan_shaders::shader_source_gated_product_step(
                            key.0, key.1, key.2, key.3, key.4,
                        ),
                    ),
                )
            })
            .clone();
        ProductResources {
            proj: self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("orangu-server gated product projections"),
                size: ((channels + inner + (p.steps + 1) * p.n_head) as u64) * 4,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            consts,
            meta: self.fresh_uniform(
                bytemuck::bytes_of(&ElemMeta {
                    len: layout.inputs_off() as u32,
                    aux: 0,
                    extra: rms_eps,
                    out_scale: p.l2_eps,
                }),
                "orangu-server gated product meta",
            ),
            conv,
            step,
            layout,
            bound: Mutex::new(None),
        }
    }

    fn stream_meta(&self, meta: StreamMeta) -> wgpu::Buffer {
        self.fresh_uniform(bytemuck::bytes_of(&meta), "orangu-server stream meta")
    }

    fn stream_read_bind_group(
        &self,
        streams: &wgpu::Buffer,
        read: &[f32],
        norm: &[f32],
        eps: f32,
        into: &Entry,
    ) -> wgpu::BindGroup {
        let mut meta = StreamMeta {
            n_embd: norm.len() as u32,
            n_stream: read.len() as u32,
            two_inputs: 0,
            eps,
            weights: [0.0; MAX_STREAMS],
            mix: [[0.0; MAX_STREAMS]; MAX_STREAMS],
        };
        meta.weights[..read.len()].copy_from_slice(read);
        let g = lock(into);
        self.elem4_bind_group(
            streams,
            &self.storage_with("orangu-server stream norm", norm),
            BindSrc::Slice(&g.x_buffer, g.x_offset, g.x_len),
            &self.stream_meta(meta),
        )
    }

    fn stream_write_bind_group(
        &self,
        streams: &wgpu::Buffer,
        weights: StreamWeights<'_>,
        n_embd: usize,
        first: &Entry,
        second: Option<&Entry>,
    ) -> wgpu::BindGroup {
        let n = weights.write.len();
        let mut meta = StreamMeta {
            n_embd: n_embd as u32,
            n_stream: n as u32,
            two_inputs: u32::from(second.is_some()),
            eps: 0.0,
            weights: [0.0; MAX_STREAMS],
            mix: [[0.0; MAX_STREAMS]; MAX_STREAMS],
        };
        meta.weights[..n].copy_from_slice(weights.write);
        for (row, mix) in meta.mix.iter_mut().zip(weights.mix.chunks_exact(n)) {
            row[..n].copy_from_slice(mix);
        }
        let output = |e: &Entry| {
            let g = lock(e);
            (g.output_buffer.clone(), g.output_offset, g.output_len)
        };
        let a = output(first);
        let b = second.map_or_else(|| a.clone(), output);
        self.elem4_bind_group(
            BindSrc::Slice(&a.0, a.1, a.2),
            BindSrc::Slice(&b.0, b.1, b.2),
            streams,
            &self.stream_meta(meta),
        )
    }

    fn chain_layer(
        &self,
        layer: &ChainLayer<'_>,
        slot: usize,
        streams: &wgpu::Buffer,
    ) -> Arc<LayerResources> {
        let key = (layer.wo.cache_key(), slot);
        let held = |m: &Mutex<HashMap<_, Arc<LayerResources>>>| {
            m.lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get(&key)
                .cloned()
        };
        if let Some(r) = held(&self.stream_chains.layers) {
            return r;
        }
        let n_embd = layer.norm.len();
        let fan = self.fan(&mixer_weights(&layer.mixer), slot);
        let wo = self.op_entry_for(layer.wo, slot);
        let ffn = layer.ffn.map(|f| {
            let up = self.op_entry_for(f.up, slot);
            let down = self.op_entry_for(f.down, slot);
            let moe = f.moe.map(|m| {
                let fan = self.fan(&[m.latent_down, m.gate_inp], slot);
                MoeResources {
                    read: self.stream_read_bind_group(
                        streams,
                        m.read,
                        m.norm,
                        layer.eps,
                        &fan.entries[0],
                    ),
                    fan,
                    latent_up: self.op_entry_for(m.latent_up, slot),
                }
            });
            let activate = {
                let (u, d) = (lock(&up), lock(&down));
                let src = BindSrc::Slice(&u.output_buffer, u.output_offset, u.output_len);
                let again = BindSrc::Slice(&u.output_buffer, u.output_offset, u.output_len);
                self.elem4_bind_group(
                    src,
                    again,
                    BindSrc::Slice(&d.x_buffer, d.x_offset, d.x_len),
                    &self.elem_meta_buffer_aux_extra(f.up.out_dim as u32, 0, layer.relu_clamp),
                )
            };
            FfnResources {
                read: self.stream_read_bind_group(streams, f.streams.read, f.norm, layer.eps, &up),
                write: self.stream_write_bind_group(
                    streams,
                    f.streams,
                    n_embd,
                    &down,
                    moe.as_ref().map(|m| &m.latent_up),
                ),
                up,
                activate,
                down,
                moe,
            }
        });
        let built = Arc::new(LayerResources {
            read: self.stream_read_bind_group(
                streams,
                layer.streams.read,
                layer.norm,
                layer.eps,
                &fan.entries[0],
            ),
            product: match &layer.mixer {
                ChainMixer::Product(p) => Some(self.product_resources(p, layer.wo, layer.eps)),
                ChainMixer::Attention { .. } => None,
            },
            write: self.stream_write_bind_group(streams, layer.streams, n_embd, &wo, None),
            fan,
            wo,
            ffn,
        });
        self.stream_chains
            .layers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(key)
            .or_insert(built)
            .clone()
    }
}

fn mixer_weights<'a>(mixer: &ChainMixer<'a>) -> Vec<&'a QuantMatrix> {
    match *mixer {
        // The order the product's kernels read the projections in.
        ChainMixer::Product(p) => vec![p.wq, p.wk, p.wv, p.wg, p.beta, p.alpha],
        ChainMixer::Attention { wq, wk, wv } => vec![wq, wk, wv],
    }
}

/// The streams of a pass's rows on their way through consecutive layers of
/// one device — see the module's own description. Dropped without
/// [`Self::finish`], it loses them.
pub struct StreamChain<'a> {
    vk: &'a VulkanBackend,
    rows: Vec<ChainRow>,
    /// Elements in one row's streams.
    width: usize,
    /// One buffer a row.
    streams: Vec<wgpu::Buffer>,
    encoder: wgpu::CommandEncoder,
}

/// Pieces of a readback: where each is, and how many values.
type Pieces = Vec<(wgpu::Buffer, u64, usize)>;

impl<'a> StreamChain<'a> {
    /// Takes the rows' streams, `[n_rows, n_stream, n_embd]`, to the device.
    pub fn start(vk: &'a VulkanBackend, rows: &[ChainRow], streams: &[f32]) -> Self {
        let width = streams.len() / rows.len();
        let mut held = vk
            .stream_chains
            .streams
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let buffers: Vec<wgpu::Buffer> = rows
            .iter()
            .zip(streams.chunks_exact(width))
            .map(|(row, values)| {
                let buffer = held.entry((row.resources(), width)).or_insert_with(|| {
                    vk.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("orangu-server residual streams"),
                        size: (width as u64) * 4,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    })
                });
                vk.queue
                    .write_buffer(buffer, 0, bytemuck::cast_slice(values));
                buffer.clone()
            })
            .collect();
        drop(held);
        Self {
            vk,
            rows: rows.to_vec(),
            width,
            streams: buffers,
            encoder: vk.new_encoder("orangu-server stream chain"),
        }
    }

    /// Whether the chain is on `vk`.
    pub fn is_on(&self, vk: &VulkanBackend) -> bool {
        std::ptr::eq(self.vk, vk)
    }

    /// Each row's resources for `layer`.
    fn resources(&self, layer: &ChainLayer<'_>) -> Vec<Arc<LayerResources>> {
        self.rows
            .iter()
            .zip(&self.streams)
            .map(|(row, streams)| self.vk.chain_layer(layer, row.resources(), streams))
            .collect()
    }

    /// Records row `row` through a gated-product layer's mixer, its state
    /// stepped in place. `of` is how many rows its sequence has in this
    /// pass; where `keep` is set, the state behind each of them but the last
    /// is kept on the mirror (`DeviceStateMirror::restore_row`).
    ///
    /// [`Self::finish_products`] ends the layer once every row is in.
    pub fn product_row(
        &mut self,
        layer: &ChainLayer<'_>,
        row: usize,
        state: DeviceStateAccess<'_>,
        of: usize,
        keep: bool,
    ) {
        let ChainMixer::Product(p) = layer.mixer else {
            unreachable!("a product layer holds a product mixer");
        };
        let vk = self.vk;
        let res = vk.chain_layer(layer, self.rows[row].resources(), &self.streams[row]);
        let product = res.product.as_ref().expect("built with a product mixer");
        let kernels = vk.stream_kernels();
        let n_embd = layer.norm.len();

        let (mirror, fresh) = vk.state_mirror(state, product.layout);
        let scratch = mirror.scratch.clone();
        *fresh = Fresh::Device;
        let bound = {
            let mut held = product
                .bound
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            match &*held {
                Some((of, bg)) if *of == scratch => bg.clone(),
                _ => {
                    let bg = vk.elem4_bind_group(
                        &product.proj,
                        &product.consts,
                        &scratch,
                        &product.meta,
                    );
                    *held = Some((scratch.clone(), bg.clone()));
                    bg
                }
            }
        };

        {
            let mut pass = chain_pass(&mut self.encoder);
            record_read(&mut pass, kernels, &res.read);
            vk.record_fan(&mut pass, &mixer_weights(&layer.mixer), &res.fan);
            // Ahead of the mixer's write-back: the router reads the streams
            // the mixer read.
            record_router(vk, &mut pass, kernels, layer, &res);
        }
        let mut at = 0u64;
        for entry in &res.fan.entries {
            let g = lock(entry);
            self.encoder.copy_buffer_to_buffer(
                &g.output_buffer,
                g.output_offset,
                &product.proj,
                at,
                g.output_len,
            );
            at += g.output_len;
        }
        {
            let mut pass = chain_pass(&mut self.encoder);
            pass.set_pipeline(&product.conv);
            pass.set_bind_group(0, &bound, &[]);
            pass.dispatch_workgroups(groups_of_256(p.channels()), 1, 1);
            pass.set_pipeline(&product.step);
            pass.dispatch_workgroups(p.n_head as u32, 1, 1);
        }
        let index = self.rows[row].index;
        if keep {
            if index + 1 < of {
                mirror.record_row_state(&mut self.encoder, index, of - 1);
            }
            mirror.row_states_current.store(
                (index + 1).min(of - 1),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        {
            let g = lock(&res.wo);
            self.encoder.copy_buffer_to_buffer(
                &scratch,
                (product.layout.tail_off() as u64) * 4,
                &g.x_buffer,
                g.x_offset,
                (p.inner() as u64) * 4,
            );
        }
        let mut pass = chain_pass(&mut self.encoder);
        vk.record_one(&mut pass, layer.wo, &res.wo);
        record_write(&mut pass, kernels, &res.write, n_embd);
    }

    /// The rest of a gated-product layer whose rows are all recorded. A
    /// mixture layer returns what the host routes on, its shared expert
    /// already submitted, and ends with [`Self::finish_moe`].
    pub fn finish_products(&mut self, layer: &ChainLayer<'_>) -> Option<Routed> {
        let ffn = layer.ffn?;
        let vk = self.vk;
        let rows = self.resources(layer);
        if ffn.moe.is_none() {
            for res in &rows {
                record_ffn(vk, &mut self.encoder, layer, res);
            }
            return None;
        }
        let pieces = routed_pieces(&rows, layer);
        let all = self.read_home(pieces, |vk| {
            let mut encoder = vk.new_encoder("orangu-server shared expert");
            for res in &rows {
                record_ffn(vk, &mut encoder, layer, res);
            }
            submit(vk, encoder);
        });
        let (logits, _) = routed_widths(layer);
        let (logits, latent) = all.split_at(logits * rows.len());
        Some(Routed {
            logits: logits.to_vec(),
            latent: latent.to_vec(),
        })
    }

    /// An attention layer's projections (and its router's, on a mixture
    /// layer), home for the host to attend with.
    /// [`Self::finish_attention`] takes the layer on from there.
    pub fn project_attention(&mut self, layer: &ChainLayer<'_>) -> Projected {
        let vk = self.vk;
        let rows = self.resources(layer);
        let weights = mixer_weights(&layer.mixer);
        let n_embd = layer.norm.len();
        {
            let kernels = vk.stream_kernels();
            let mut pass = chain_pass(&mut self.encoder);
            for res in &rows {
                record_read(&mut pass, kernels, &res.read);
                vk.record_fan(&mut pass, &weights, &res.fan);
                record_router(vk, &mut pass, kernels, layer, res);
            }
        }
        let mut pieces: Pieces = Vec::new();
        for res in &rows {
            let g = lock(&res.fan.entries[0]);
            pieces.push((g.x_buffer.clone(), g.x_offset, n_embd));
        }
        for (i, w) in weights.iter().enumerate() {
            for res in &rows {
                let g = lock(&res.fan.entries[i]);
                pieces.push((g.output_buffer.clone(), g.output_offset, w.out_dim));
            }
        }
        pieces.extend(routed_pieces(&rows, layer));
        let all = self.read_home(pieces, |_| {});
        let n = rows.len();
        let mut rest = all.as_slice();
        let mut next = |width: usize| {
            let (head, tail) = rest.split_at(width * n);
            rest = tail;
            head.to_vec()
        };
        let (x, q, k, v) = (
            next(n_embd),
            next(weights[0].out_dim),
            next(weights[1].out_dim),
            next(weights[2].out_dim),
        );
        let (logits, latent) = routed_widths(layer);
        let routed = (logits > 0).then(|| Routed {
            logits: next(logits),
            latent: next(latent),
        });
        Projected { x, q, k, v, routed }
    }

    /// The rest of an attention layer from the host's attention output, a
    /// row after a row: the output projection, the write-back, and the
    /// feed-forward — a mixture layer's shared expert submitted at once, to
    /// run beside the host's routed ones.
    pub fn finish_attention(&mut self, layer: &ChainLayer<'_>, attended: &[f32]) {
        let vk = self.vk;
        let rows = self.resources(layer);
        for (res, values) in rows.iter().zip(attended.chunks_exact(layer.wo.in_dim)) {
            {
                let g = lock(&res.wo);
                vk.queue
                    .write_buffer(&g.x_buffer, g.x_offset, bytemuck::cast_slice(values));
            }
            let mut pass = chain_pass(&mut self.encoder);
            vk.record_one(&mut pass, layer.wo, &res.wo);
            record_write(&mut pass, vk.stream_kernels(), &res.write, layer.norm.len());
            drop(pass);
            record_ffn(vk, &mut self.encoder, layer, res);
        }
        if layer.ffn.is_some_and(|f| f.moe.is_some()) {
            submit(vk, self.take_encoder());
        }
    }

    /// Ends a mixture layer with the routed experts' normed sums, in the
    /// latent width, a row after a row.
    pub fn finish_moe(&mut self, layer: &ChainLayer<'_>, sums: &[f32]) {
        let vk = self.vk;
        let Some(m) = layer.ffn.and_then(|f| f.moe) else {
            unreachable!("a mixture layer has its router");
        };
        let rows = self.resources(layer);
        let mut pass = chain_pass(&mut self.encoder);
        for (res, sum) in rows.iter().zip(sums.chunks_exact(m.latent_up.in_dim)) {
            let ffn = res.ffn.as_ref().expect("built with a feed-forward");
            let moe = ffn.moe.as_ref().expect("built with a router");
            {
                let g = lock(&moe.latent_up);
                vk.queue
                    .write_buffer(&g.x_buffer, g.x_offset, bytemuck::cast_slice(sum));
            }
            vk.record_one(&mut pass, m.latent_up, &moe.latent_up);
            record_write(&mut pass, vk.stream_kernels(), &ffn.write, layer.norm.len());
        }
    }

    /// The streams, home.
    pub fn finish(mut self) -> Vec<f32> {
        let pieces = self
            .streams
            .iter()
            .map(|b| (b.clone(), 0, self.width))
            .collect();
        self.read_home(pieces, |_| {})
    }

    fn take_encoder(&mut self) -> wgpu::CommandEncoder {
        std::mem::replace(
            &mut self.encoder,
            self.vk.new_encoder("orangu-server stream chain"),
        )
    }

    /// Submits what is recorded and brings `pieces` home back to back, with
    /// `meanwhile` run between the submission and its wait.
    fn read_home(&mut self, pieces: Pieces, meanwhile: impl FnOnce(&VulkanBackend)) -> Vec<f32> {
        let len: usize = pieces.iter().map(|p| p.2).sum();
        let bytes = (len as u64) * 4;
        let gather = self
            .vk
            .stream_chains
            .gathers
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry((self.rows[0].slot, bytes))
            .or_insert_with(|| {
                self.vk.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("orangu-server stream chain gather"),
                    size: bytes,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                })
            })
            .clone();
        let mut at = 0u64;
        for (buffer, offset, len) in &pieces {
            let bytes = (*len as u64) * 4;
            self.encoder
                .copy_buffer_to_buffer(buffer, *offset, &gather, at, bytes);
            at += bytes;
        }
        let encoder = self.take_encoder();
        crate::engine::decode_stages::scope(
            crate::engine::decode_stages::Stage::DeviceSubmit,
            || {
                self.vk
                    .submit_and_readback_meanwhile(encoder, &gather, 0, len, || meanwhile(self.vk))
                    .0
            },
        )
    }
}

impl VulkanStateMirror {
    /// Records a copy of the state as the pass recorded so far leaves it,
    /// behind row `row` of `rows` kept ones, for `restore_row`.
    fn record_row_state(&self, encoder: &mut wgpu::CommandEncoder, row: usize, rows: usize) {
        let l = self.layout;
        let (state, conv) = ((l.state_len as u64) * 4, (l.conv_len as u64) * 4);
        let kept = self.row_states_for(rows);
        let at = (row as u64) * (state + conv);
        encoder.copy_buffer_to_buffer(&self.scratch, 0, &kept, at, state);
        if conv > 0 {
            encoder.copy_buffer_to_buffer(
                &self.scratch,
                (l.conv_off() as u64) * 4,
                &kept,
                at + state,
                conv,
            );
        }
    }
}

fn submit(vk: &VulkanBackend, encoder: wgpu::CommandEncoder) {
    vk.queue.submit(Some(encoder.finish()));
    vk.submission_count
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    crate::engine::decode_stages::record_submission();
}

fn chain_pass(encoder: &mut wgpu::CommandEncoder) -> wgpu::ComputePass<'_> {
    encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("orangu-server stream chain pass"),
        timestamp_writes: None,
    })
}

fn record_read(pass: &mut wgpu::ComputePass<'_>, kernels: &StreamKernels, bg: &wgpu::BindGroup) {
    // One workgroup: the norm is a sum over the whole row.
    pass.set_pipeline(&kernels.read);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(1, 1, 1);
}

fn record_write(
    pass: &mut wgpu::ComputePass<'_>,
    kernels: &StreamKernels,
    bg: &wgpu::BindGroup,
    n_embd: usize,
) {
    pass.set_pipeline(&kernels.write);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(groups_of_256(n_embd), 1, 1);
}

fn record_router(
    vk: &VulkanBackend,
    pass: &mut wgpu::ComputePass<'_>,
    kernels: &StreamKernels,
    layer: &ChainLayer<'_>,
    res: &LayerResources,
) {
    if let (Some(m), Some(moe)) = (
        layer.ffn.and_then(|f| f.moe),
        res.ffn.as_ref().and_then(|f| f.moe.as_ref()),
    ) {
        record_read(pass, kernels, &moe.read);
        vk.record_fan(pass, &[m.latent_down, m.gate_inp], &moe.fan);
    }
}

/// The feed-forward from its own read of the streams; written back unless
/// routed experts are still to be added.
fn record_ffn(
    vk: &VulkanBackend,
    encoder: &mut wgpu::CommandEncoder,
    layer: &ChainLayer<'_>,
    res: &LayerResources,
) {
    let (Some(f), Some(ffn)) = (layer.ffn, &res.ffn) else {
        return;
    };
    let kernels = vk.stream_kernels();
    let mut pass = chain_pass(encoder);
    record_read(&mut pass, kernels, &ffn.read);
    vk.record_one(&mut pass, f.up, &ffn.up);
    pass.set_pipeline(&kernels.activate);
    pass.set_bind_group(0, &ffn.activate, &[]);
    pass.dispatch_workgroups(groups_of_256(f.up.out_dim), 1, 1);
    vk.record_one(&mut pass, f.down, &ffn.down);
    if f.moe.is_none() {
        record_write(&mut pass, kernels, &ffn.write, layer.norm.len());
    }
}

/// `(router logits, latent row)`, both zero on a layer without a mixture.
fn routed_widths(layer: &ChainLayer<'_>) -> (usize, usize) {
    layer
        .ffn
        .and_then(|f| f.moe)
        .map_or((0, 0), |m| (m.gate_inp.out_dim, m.latent_down.out_dim))
}

/// Every row's router logits, then every row's latent row; nothing on a
/// layer without a mixture.
fn routed_pieces(rows: &[Arc<LayerResources>], layer: &ChainLayer<'_>) -> Pieces {
    let (logits, latent) = routed_widths(layer);
    let mut pieces = Pieces::new();
    for (i, len) in [(1, logits), (0, latent)] {
        for moe in rows
            .iter()
            .filter_map(|r| r.ffn.as_ref().and_then(|f| f.moe.as_ref()))
        {
            let g = lock(&moe.fan.entries[i]);
            pieces.push((g.output_buffer.clone(), g.output_offset, len));
        }
    }
    pieces
}
