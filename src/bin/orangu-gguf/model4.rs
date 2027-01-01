// Copyright (C) 2027 The orangu community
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

//! The Qwen hybrids, `qwen4exp` and `qwen35moe`, forward and backward.
//!
//! Both alternate gated full attention with the gated delta rule and feed
//! every block through routed experts. They differ in the residual around
//! those sub-layers, and in the delta rule's output gate ([`Arch`]).
//!
//! **`qwen35moe`** has one stream: each sub-layer reads its RMSNorm and is
//! added back, and an output norm precedes the output projection. The delta
//! rule's output gate is a SiLU.
//!
//! **`qwen4exp`**'s residual is `hc` streams wide. Every sub-layer is wrapped by a
//! hyper-connection: an in-mix that reads the streams and hands the
//! sub-layer one vector, and an out-mix that adds the sub-layer's output
//! back into every stream with a weight of its own. A last in-mix, with no
//! out-mix, collapses the streams for the output projection; there is no
//! output norm.
//!
//! The in-mix, per token, over `x` = the `hc` streams of `hidden` values:
//!
//! ```text
//! n     = rmsnorm of each stream, times a gamma spanning all of them
//! low   = silu((n · down) / hc)                  [hc·hidden → rank]
//! gate  = sigmoid(low · up)                      [rank → hc·hidden]
//! out   = mean over streams of (gate ⊙ n)
//! inj   = n · inject                             [hc·hidden → hc]
//! ```
//!
//! and the out-mix adds `2·sigmoid(inj[c] / hc)` times the sub-layer's
//! output to stream `c`: an all-zero `inject` is the plain residual add.
//!
//! Every `interval`-th block mixes tokens with gated full attention: each
//! head's query has its output gate beside it, Q and K are normed per head
//! and rotated over the first `rope_dim` of the head, and the attention
//! output is multiplied by `sigmoid(gate)`. The others use the gated delta
//! rule (see [`Model::delta_forward`]). `qwen4exp` adds a sparse-attention
//! indexer to every attention block and an n-gram hash embedding to one
//! block, and its delta rule's output gate is a sigmoid.
//!
//! Either may carry a **multi-token-prediction head** ([`Config::mtp`]): one
//! more attention block past the last, trained beside the model. At position
//! `p` it reads token `p` and the model's own state at `p - 1` (zeros before
//! the first), each RMS-normed, side by side through `nextn.eh_proj`, and
//! predicts token `p + 1` through the model's output projection. The state is
//! the one the engine hands it: the streams before their last in-mix for
//! `qwen4exp`, the output norm's row for `qwen35moe`.
//!
//! This is the arithmetic the engine runs (`engine::arch::qwen4exp`,
//! `qwen35moe`, `qwen_hybrid`), so a file trained here is served as it was
//! trained. Everything is `f32` on the CPU, and each operation's backward is
//! written beside its forward and held to finite differences; the products,
//! attention and norms both share are [`crate::model`]'s. A block's intermediates are kept for its backward
//! while the process's activation budget has room, and recomputed from the
//! block's input otherwise.

use crate::accel;
use crate::aligned::Aligned;
use crate::frozen::{Weight, in_file};
use crate::gemm::{View, task_product};
use crate::model::{
    self, Rng, attention, attention_backward, grad_slice, matmul, matmul_add_dw, matmul_add_dx,
    silu,
};
use crate::stages::{Stage, time};
use crate::train::IGNORED;
use crate::vector::{self, V8};
use rayon::prelude::*;

/// The architecture a model is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    /// Hyper-connected streams, an indexer on every attention block, and an
    /// n-gram hash embedding.
    Qwen4Exp,
    /// One residual stream, each sub-layer behind an RMSNorm.
    Qwen35Moe,
    /// One residual stream of attention and a SwiGLU, or routed experts.
    /// These are adapted, never trained whole.
    Llama,
    Qwen2,
    Qwen3,
    Qwen3Moe,
}

impl Arch {
    /// The architectures a run trains whole.
    pub const ALL: [Arch; 2] = [Arch::Qwen4Exp, Arch::Qwen35Moe];
    /// Those only a LoRA is trained on, beside a model's file.
    pub const ADAPTED: [Arch; 4] = [Arch::Llama, Arch::Qwen2, Arch::Qwen3, Arch::Qwen3Moe];

    /// `general.architecture`, and what a manifest calls it.
    pub fn name(self) -> &'static str {
        match self {
            Arch::Qwen4Exp => "qwen4exp",
            Arch::Qwen35Moe => "qwen35moe",
            Arch::Llama => "llama",
            Arch::Qwen2 => "qwen2",
            Arch::Qwen3 => "qwen3",
            Arch::Qwen3Moe => "qwen3moe",
        }
    }

    /// Whether only a LoRA is trained on it.
    pub fn only_adapted(self) -> bool {
        Arch::ADAPTED.contains(&self)
    }

    /// The architecture a model file says it is of.
    pub fn of_file(name: &str) -> Option<Arch> {
        let mut all = Arch::ALL.into_iter().chain(Arch::ADAPTED);
        all.find(|a| a.name() == name)
    }

    pub fn named(name: &str) -> Option<Arch> {
        Arch::ALL.into_iter().find(|a| a.name() == name)
    }

    /// The checkpoint's version field for this architecture, without or
    /// with a multi-token-prediction head.
    pub fn kind(self, mtp: bool) -> u32 {
        match (self, mtp) {
            (Arch::Qwen4Exp, false) => 2,
            (Arch::Qwen35Moe, false) => 3,
            (Arch::Qwen4Exp, true) => 4,
            (Arch::Qwen35Moe, true) => 5,
            // No head is trained on these.
            (Arch::Llama, _) => 6,
            (Arch::Qwen2, _) => 7,
            (Arch::Qwen3, _) => 8,
            (Arch::Qwen3Moe, _) => 9,
        }
    }

    /// The architecture a checkpoint of `kind` is of, and whether it has a
    /// multi-token-prediction head.
    pub fn of_kind(kind: u32) -> Option<(Arch, bool)> {
        Arch::ALL
            .into_iter()
            .flat_map(|a| [(a, false), (a, true)])
            .chain(Arch::ADAPTED.map(|a| (a, false)))
            .find(|&(a, mtp)| a.kind(mtp) == kind)
    }
}

/// What a model that is only adapted has or has not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plain {
    /// The dense feed-forward's width; 0 where every block routes experts.
    pub ffn: usize,
    /// Biases on the query, key and value projections.
    pub bias: bool,
    /// Norms on each head's query and key.
    pub qk_norm: bool,
    /// The output projection is the token embedding.
    pub tied: bool,
    /// The file divides the rotation's frequencies by a tensor of its own.
    pub rope_factors: bool,
}

/// Everything needed to build and train one model.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub arch: Arch,
    pub vocab: usize,
    pub hidden: usize,
    /// The routed experts, how many each token uses, and their width.
    pub experts: usize,
    pub experts_used: usize,
    pub expert_ffn: usize,
    /// The shared expert's width.
    pub shared_ffn: usize,
    /// The load-balancing term's weight (the checkpoint's
    /// `router_aux_loss_coef`). A training knob, not part of the model.
    pub aux_coef: f32,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `hyper_connection.count`: the residual's streams; one for
    /// `qwen35moe`.
    pub hc: usize,
    /// `hyper_connection.low_rank`: the in-mix's inner width; 0 for
    /// `qwen35moe`, which has none.
    pub hc_rank: usize,
    pub context: usize,
    pub rope_base: f32,
    /// How many of each head's dimensions are rotated, from its start.
    pub rope_dim: usize,
    pub eps: f32,
    /// `full_attention_interval`: every this-many-th block attends, the
    /// rest run the delta rule.
    pub interval: usize,
    /// The delta rule's key heads (`ssm.group_count`).
    pub ssm_k_heads: usize,
    /// Its value heads (`ssm.time_step_rank`), a multiple of the key heads.
    pub ssm_v_heads: usize,
    /// One key or value head's width (`ssm.state_size`).
    pub ssm_dim: usize,
    /// The short convolution's kernel (`ssm.conv_kernel`).
    pub conv: usize,
    /// Tokens in one chunk of the delta rule's chunked form; its state is
    /// kept before each. A training knob, not part of the model.
    pub chunk: usize,
    /// The sparse-attention indexer: its heads, their width, how many
    /// positions a query attends past the incomplete block, and how many
    /// positions one scored block covers (`attention.compress_ratios`). All
    /// 0 for `qwen35moe`, which attends every earlier position.
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub idx_top_k: usize,
    pub ratio: usize,
    /// The indexer's loss weight. A training knob, not part of the model.
    pub idx_coef: f32,
    /// The n-gram hash embedding, on one block, or none.
    pub ple: Option<PleConfig>,
    /// Whether a multi-token-prediction head follows the last block.
    pub mtp: bool,
    /// The file the weights stay in when a LoRA is trained beside them.
    pub beside: Option<crate::frozen::Beside>,
    /// Set for the architectures that are only adapted.
    pub plain: Option<Plain>,
}

impl Config {
    /// The blocks a file counts: the model's own and the head's.
    pub fn blocks(&self) -> usize {
        self.layers + usize::from(self.mtp)
    }

    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The width of the residual: every stream side by side.
    pub fn wide(&self) -> usize {
        self.hc * self.hidden
    }

    /// The delta rule's query and key width, and its value width.
    pub fn key_dim(&self) -> usize {
        self.ssm_k_heads * self.ssm_dim
    }

    pub fn value_dim(&self) -> usize {
        self.ssm_v_heads * self.ssm_dim
    }

    /// The channels the short convolution runs over: Q, K and V.
    pub fn channels(&self) -> usize {
        2 * self.key_dim() + self.value_dim()
    }

    /// Whether block `l` attends (rather than running the delta rule). The
    /// multi-token-prediction head's always does.
    pub fn is_full(&self, l: usize) -> bool {
        l >= self.layers || (l + 1).is_multiple_of(self.interval)
    }

    /// The attention kernels' view of the shape.
    fn attention(&self) -> model::Heads {
        model::Heads {
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
        }
    }

    /// The delta rule's output gate.
    fn output_gate(&self) -> OutputGate {
        match self.arch {
            Arch::Qwen4Exp => OutputGate::Sigmoid,
            _ => OutputGate::Silu,
        }
    }

    /// The stages the in-mix and the out-mix are timed as, forward and
    /// backward.
    fn mix_stages(&self) -> [Stage; 2] {
        match self.arch {
            Arch::Qwen4Exp => [Stage::HcMix, Stage::HcMixBackward],
            _ => [Stage::RmsNorm, Stage::RmsNormBackward],
        }
    }

    fn combine_stages(&self) -> [Stage; 2] {
        match self.arch {
            Arch::Qwen4Exp => [Stage::HcCombine, Stage::HcCombineBackward],
            _ => [Stage::Residual, Stage::ResidualBackward],
        }
    }

    /// The model's parameters, a LoRA's pairs not among them.
    pub fn parameters(&self) -> usize {
        Layout::new(self).total
    }

    /// The parameters a run trains, and those whose gradient it forms: the
    /// same unless a LoRA is trained.
    pub fn trained(&self) -> anyhow::Result<(usize, usize)> {
        let full = Layout::new(self);
        match &self.beside {
            None => Ok((full.total, full.total)),
            Some(beside) => {
                let pairs = crate::lora::Lora::new(self, &full.specs, &beside.lora)?.len();
                Ok((pairs, Layout::beside_a_file(self, pairs).total))
            }
        }
    }

    /// The model's parameters and those a token passes through, without a
    /// multi-token-prediction head.
    pub fn counts(&self) -> crate::sizing::Counts {
        let total = Config {
            mtp: false,
            ..self.clone()
        }
        .parameters();
        let expert = 3 * self.hidden * self.expert_ffn;
        crate::sizing::Counts {
            total,
            active: total - (self.experts - self.experts_used) * expert * self.layers,
        }
    }
}

/// A named training size: the shape of the network, without the vocabulary
/// and context a run supplies.
#[derive(Debug, Clone, Copy)]
pub struct Size {
    pub key: &'static str,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub hc: usize,
    pub hc_rank: usize,
    pub experts: usize,
    pub experts_used: usize,
    pub expert_ffn: usize,
    pub shared_ffn: usize,
    /// The load-balancing term's weight in the objective.
    pub aux_coef: f32,
    pub ssm_k_heads: usize,
    pub ssm_v_heads: usize,
    pub ssm_dim: usize,
    pub idx_top_k: usize,
    /// Peak learning rate, in millionths.
    pub peak_lr_micro: u32,
}

impl Size {
    pub fn peak_lr(&self) -> f32 {
        self.peak_lr_micro as f32 * 1e-6
    }
}

/// The sizes a manifest names, of either architecture: `qwen35moe` takes
/// the same widths, blocks and experts and has no streams or indexer. A
/// manifest's `moe` changes the experts. Every `hidden`, expert width and
/// shared width is a multiple of 256, the K-quants' super-block. Each has three
/// delta-rule blocks to one attention block; `qwen4exp` has an indexer on
/// every attention block, and the n-gram hash embedding on block 1.
///
/// `tiny` is the shape a first run on a machine wants. `smoke` is the one a
/// change is measured on: grouped-query attention, value heads that share
/// key heads, more experts than a token takes, and an indexer that selects
/// at the sequence lengths it trains at.
pub const SIZES: &[Size] = &[
    Size {
        key: "tiny",
        hidden: 256,
        layers: 4,
        heads: 4,
        kv_heads: 2,
        head_dim: 64,
        hc: 2,
        hc_rank: 32,
        experts: 8,
        experts_used: 2,
        expert_ffn: 256,
        shared_ffn: 256,
        aux_coef: 0.001,
        ssm_k_heads: 2,
        ssm_v_heads: 4,
        ssm_dim: 64,
        idx_top_k: 128,
        peak_lr_micro: 1000,
    },
    Size {
        key: "smoke",
        hidden: 768,
        layers: 8,
        heads: 6,
        kv_heads: 2,
        head_dim: 128,
        hc: 2,
        hc_rank: 64,
        experts: 16,
        experts_used: 4,
        expert_ffn: 512,
        shared_ffn: 512,
        aux_coef: 0.001,
        ssm_k_heads: 4,
        ssm_v_heads: 8,
        ssm_dim: 128,
        idx_top_k: 256,
        peak_lr_micro: 700,
    },
    Size {
        key: "1b",
        hidden: 1024,
        layers: 16,
        heads: 8,
        kv_heads: 2,
        head_dim: 128,
        hc: 4,
        hc_rank: 64,
        experts: 32,
        experts_used: 4,
        expert_ffn: 512,
        shared_ffn: 1024,
        aux_coef: 0.001,
        ssm_k_heads: 8,
        ssm_v_heads: 16,
        ssm_dim: 128,
        idx_top_k: 2048,
        peak_lr_micro: 300,
    },
];

pub fn size_named(key: &str) -> Option<&'static Size> {
    SIZES.iter().find(|s| s.key.eq_ignore_ascii_case(key))
}

/// The n-gram hash's per-position multipliers: large odd constants, so the
/// fold of one position cannot cancel another's low bits.
const PLE_MULTIPLIERS: [u64; 3] = [
    0x9E37_79B9_7F4A_7C15,
    0xC2B2_AE3D_27D4_EB4F,
    0x1656_67B1_9E37_79F9,
];

/// Each hash head's rows: distinct primes, so two heads of one n-gram width
/// collide on different pairs of n-grams.
const PLE_ROWS: [u64; 4] = [8191, 8209, 8219, 8221];

impl Config {
    /// The `arch` model of `size` over a vocabulary of `vocab` tokens, `eos`
    /// the one that cuts the n-grams, attending `context` positions.
    pub fn from_size(arch: Arch, size: &Size, vocab: usize, eos: u32, context: usize) -> Self {
        let cfg = Config {
            arch,
            vocab,
            hidden: size.hidden,
            experts: size.experts,
            experts_used: size.experts_used,
            expert_ffn: size.expert_ffn,
            shared_ffn: size.shared_ffn,
            aux_coef: size.aux_coef,
            layers: size.layers,
            heads: size.heads,
            kv_heads: size.kv_heads,
            head_dim: size.head_dim,
            hc: size.hc,
            hc_rank: size.hc_rank,
            context,
            rope_base: model::rope_base_for(context),
            rope_dim: size.head_dim / 4,
            eps: 1e-6,
            interval: 4,
            ssm_k_heads: size.ssm_k_heads,
            ssm_v_heads: size.ssm_v_heads,
            ssm_dim: size.ssm_dim,
            conv: 4,
            chunk: 64,
            idx_heads: 4,
            idx_dim: 64,
            idx_top_k: size.idx_top_k,
            ratio: 4,
            idx_coef: 0.01,
            ple: Some(PleConfig {
                layer: 1,
                ngram: 3,
                heads_per_ngram: 2,
                kernel: 4,
                multipliers: PLE_MULTIPLIERS.to_vec(),
                sizes: PLE_ROWS.to_vec(),
                eos,
            }),
            mtp: false,
            beside: None,
            plain: None,
        };
        match arch {
            Arch::Qwen4Exp => cfg,
            _ => cfg.single_stream(),
        }
    }

    /// This model as `qwen35moe`: the same blocks on one plain residual,
    /// without the indexer and the n-gram embedding.
    fn single_stream(self) -> Self {
        Config {
            arch: Arch::Qwen35Moe,
            hc: 1,
            hc_rank: 0,
            idx_heads: 0,
            idx_dim: 0,
            idx_top_k: 0,
            ratio: 0,
            idx_coef: 0.0,
            ple: None,
            ..self
        }
    }
}

fn put(out: &mut impl std::io::Write, v: u64) -> anyhow::Result<()> {
    out.write_all(&v.to_le_bytes())?;
    Ok(())
}

/// The bit of a checkpoint's version field that says it holds a LoRA's
/// pairs, and its shape the file they are beside.
const BESIDE_A_FILE: u32 = 1 << 8;

/// That bit of `kind`.
pub fn beside_a_file(kind: u32) -> u32 {
    kind & BESIDE_A_FILE
}

impl crate::train::Network for Model {
    type Config = Config;

    fn kind(cfg: &Config) -> u32 {
        let beside = if cfg.beside.is_some() {
            BESIDE_A_FILE
        } else {
            0
        };
        cfg.arch.kind(cfg.mtp) | beside
    }
    fn config(&self) -> &Config {
        &self.cfg
    }
    fn params(&self) -> &[f32] {
        &self.params[..self.pairs().unwrap_or(self.params.len())]
    }
    fn parts(&mut self) -> (&mut [f32], &[TensorSpec]) {
        match &self.frozen {
            Some(frozen) => {
                let pairs = frozen.lora.len();
                (&mut self.params[..pairs], &frozen.lora.specs)
            }
            None => (&mut self.params, &self.layout.specs),
        }
    }
    fn gradient_len(&self) -> usize {
        self.layout.total
    }
    fn weights_change(&self) -> bool {
        self.frozen.is_none()
    }
    fn pass(&self, inputs: &[u32], targets: &[u32], grads: Option<&mut [f32]>) -> f32 {
        self.forward_backward(inputs, targets, grads).ce
    }
    fn evaluate(&self, inputs: &[u32], targets: &[u32]) -> (f32, Option<crate::train::HeadScore>) {
        let loss = self.forward_backward(inputs, targets, None);
        (loss.ce, loss.head)
    }
    fn block_ranges(&self) -> Vec<std::ops::Range<usize>> {
        // A LoRA's gradient is small, and a block's is in two places of it.
        match self.frozen {
            Some(_) => Vec::new(),
            None => crate::train::ranges_by_block(&self.layout.specs),
        }
    }
    fn pass_blocks(
        &self,
        inputs: &[u32],
        targets: &[u32],
        grads: &mut [f32],
        block_done: &crate::train::BlockDone<'_>,
    ) -> f32 {
        self.forward_backward_with(inputs, targets, Some(grads), Some(block_done))
            .ce
    }
    fn parameters(cfg: &Config) -> anyhow::Result<usize> {
        Ok(cfg.trained()?.0)
    }
    fn assemble(cfg: Config, params: Aligned) -> anyhow::Result<Self> {
        let Some(beside) = &cfg.beside else {
            return Ok(Model {
                layout: Layout::new(&cfg),
                cfg,
                params,
                frozen: None,
            });
        };
        let lora = crate::lora::Lora::new(&cfg, &Layout::new(&cfg).specs, &beside.lora)?;
        anyhow::ensure!(
            params.len() == lora.len(),
            "{} values for {} of pairs",
            params.len(),
            lora.len()
        );
        let layout = Layout::beside_a_file(&cfg, lora.len());
        let frozen = crate::frozen::Frozen::open(beside, &layout.specs, lora)?;
        let mut all = Aligned::state(layout.total, Aligned::zeros)?;
        all[..params.len()].copy_from_slice(&params);
        frozen.fill(&layout.specs, &mut all)?;
        Ok(Model {
            cfg,
            layout,
            params: all,
            frozen: Some(frozen),
        })
    }
    fn write_config(out: &mut impl std::io::Write, cfg: &Config) -> anyhow::Result<()> {
        for v in [
            cfg.vocab,
            cfg.hidden,
            cfg.experts,
            cfg.experts_used,
            cfg.expert_ffn,
            cfg.shared_ffn,
            cfg.layers,
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.hc,
            cfg.hc_rank,
            cfg.context,
            cfg.rope_dim,
            cfg.interval,
            cfg.ssm_k_heads,
            cfg.ssm_v_heads,
            cfg.ssm_dim,
            cfg.conv,
            cfg.chunk,
            cfg.idx_heads,
            cfg.idx_dim,
            cfg.idx_top_k,
            cfg.ratio,
        ] {
            put(out, v as u64)?;
        }
        for v in [cfg.aux_coef, cfg.rope_base, cfg.eps, cfg.idx_coef] {
            out.write_all(&v.to_le_bytes())?;
        }
        match &cfg.ple {
            None => put(out, 0)?,
            Some(p) => {
                put(out, 1)?;
                for v in [
                    p.layer,
                    p.ngram,
                    p.heads_per_ngram,
                    p.kernel,
                    p.eos as usize,
                ] {
                    put(out, v as u64)?;
                }
                for list in [&p.multipliers, &p.sizes] {
                    put(out, list.len() as u64)?;
                    for &v in list.iter() {
                        put(out, v)?;
                    }
                }
            }
        }
        if let Some(p) = &cfg.plain {
            put(out, p.ffn as u64)?;
            for v in [p.bias, p.qk_norm, p.tied, p.rope_factors] {
                put(out, u64::from(v))?;
            }
        }
        if let Some(beside) = &cfg.beside {
            put(out, beside.lora.rank as u64)?;
            put(out, u64::from(beside.lora.alpha.to_bits()))?;
            put(out, beside.file.path.len() as u64)?;
            out.write_all(beside.file.path.as_bytes())?;
            put(out, beside.file.size)?;
            out.write_all(&beside.file.digest)?;
        }
        Ok(())
    }
    fn read_config(kind: u32, input: &mut impl std::io::Read) -> anyhow::Result<Config> {
        use crate::train::{read_bytes, read_u64};
        let (arch, mtp) = Arch::of_kind(kind & !BESIDE_A_FILE)
            .ok_or_else(|| anyhow::anyhow!("no model of kind {kind} is trained here"))?;
        let mut u = [0usize; 24];
        for v in u.iter_mut() {
            *v = read_u64(input)? as usize;
        }
        let mut f = [0f32; 4];
        for v in f.iter_mut() {
            *v = f32::from_le_bytes(read_bytes(input)?);
        }
        let ple = match read_u64(input)? {
            0 => None,
            _ => {
                let mut p = [0usize; 5];
                for v in p.iter_mut() {
                    *v = read_u64(input)? as usize;
                }
                let mut lists = [Vec::new(), Vec::new()];
                for list in lists.iter_mut() {
                    let n = read_u64(input)?;
                    anyhow::ensure!(n <= 1 << 16, "a checkpoint's n-gram hash is corrupt");
                    for _ in 0..n {
                        list.push(read_u64(input)?);
                    }
                }
                let [multipliers, sizes] = lists;
                Some(PleConfig {
                    layer: p[0],
                    ngram: p[1],
                    heads_per_ngram: p[2],
                    kernel: p[3],
                    eos: p[4] as u32,
                    multipliers,
                    sizes,
                })
            }
        };
        let plain = if arch.only_adapted() {
            let ffn = read_u64(input)? as usize;
            let mut has = [false; 4];
            for v in has.iter_mut() {
                *v = read_u64(input)? != 0;
            }
            let [bias, qk_norm, tied, rope_factors] = has;
            Some(Plain {
                ffn,
                bias,
                qk_norm,
                tied,
                rope_factors,
            })
        } else {
            None
        };
        let beside = if kind & BESIDE_A_FILE == 0 {
            None
        } else {
            let lora = crate::lora::Settings {
                rank: read_u64(input)? as usize,
                alpha: f32::from_bits(read_u64(input)? as u32),
            };
            let len = read_u64(input)?;
            anyhow::ensure!(len <= 1 << 16, "a checkpoint's model file has no name");
            let mut path = vec![0u8; len as usize];
            input.read_exact(&mut path)?;
            Some(crate::frozen::Beside {
                file: crate::jobs::ModelRef {
                    path: String::from_utf8(path)?,
                    size: read_u64(input)?,
                    digest: read_bytes(input)?,
                },
                lora,
            })
        };
        Ok(Config {
            arch,
            vocab: u[0],
            hidden: u[1],
            experts: u[2],
            experts_used: u[3],
            expert_ffn: u[4],
            shared_ffn: u[5],
            layers: u[6],
            heads: u[7],
            kv_heads: u[8],
            head_dim: u[9],
            hc: u[10],
            hc_rank: u[11],
            context: u[12],
            rope_dim: u[13],
            interval: u[14],
            ssm_k_heads: u[15],
            ssm_v_heads: u[16],
            ssm_dim: u[17],
            conv: u[18],
            chunk: u[19],
            idx_heads: u[20],
            idx_dim: u[21],
            idx_top_k: u[22],
            ratio: u[23],
            aux_coef: f[0],
            rope_base: f[1],
            eps: f[2],
            idx_coef: f[3],
            ple,
            mtp,
            beside,
            plain,
        })
    }
}

/// One parameter tensor's place in the flat buffer, and its GGUF shape.
pub use model::TensorSpec;

/// What stands between the residual and a sub-layer: a norm over the
/// streams, and the hyper-connection's mix of them when there is one.
#[derive(Debug, Clone, Copy)]
pub struct MixerOffsets {
    pub norm: usize,
    /// `None` for a plain residual: the sub-layer reads the norm.
    pub streams: Option<StreamOffsets>,
}

/// A hyper-connection mixer's projections.
#[derive(Debug, Clone, Copy)]
pub struct StreamOffsets {
    pub down: usize,
    pub up: usize,
    /// `None` on the final collapse, which writes nothing back.
    pub inject: Option<usize>,
}

/// A full-attention block's token mixer.
#[derive(Debug, Clone, Copy)]
pub struct FullOffsets {
    /// `[Q(head_dim), gate(head_dim)]` per head, or the query alone where
    /// the output is not `gated`.
    pub wq: usize,
    pub gated: bool,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    /// The query, key and value projections' biases.
    pub bias: Option<[usize; 3]>,
    /// The gains of each head's query and key norm.
    pub qk_norm: Option<[usize; 2]>,
    pub indexer: Option<IndexerOffsets>,
}

/// The sparse-attention indexer's projections, `[idx_heads · idx_dim,
/// hidden]` and `[idx_dim, hidden]`, and their norms.
#[derive(Debug, Clone, Copy)]
pub struct IndexerOffsets {
    pub q: usize,
    pub k: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    /// Whether the attention reads what the indexer selects. `false` for the
    /// multi-token-prediction head, which the engine runs densely.
    pub selects: bool,
}

/// A delta-rule block's token mixer.
#[derive(Debug, Clone, Copy)]
pub struct LinearOffsets {
    /// `[q | k | v]`, `channels` rows.
    pub qkv: usize,
    /// The output gate `z`, `value_dim` rows.
    pub gate: usize,
    pub beta: usize,
    pub alpha: usize,
    /// `[channels, conv]`.
    pub conv: usize,
    /// The decay rate's logarithm per value head; the file carries
    /// `ssm_a = -exp(this)`.
    pub a_log: usize,
    pub dt: usize,
    pub norm: usize,
    pub out: usize,
}

/// How a block mixes tokens.
#[derive(Debug, Clone, Copy)]
pub enum TokenMixer {
    Full(FullOffsets),
    Linear(LinearOffsets),
}

/// One block's parameter offsets.
#[derive(Debug, Clone, Copy)]
pub struct LayerOffsets {
    pub attn_mix: MixerOffsets,
    pub ffn_mix: MixerOffsets,
    pub mixer: TokenMixer,
    pub ffn: FfnOffsets,
    /// The n-gram hash embedding's own tensors, on its block.
    pub ple: Option<PleOffsets>,
}

/// The n-gram hash embedding's settings: the block it feeds, the hash, and
/// its convolution. The hash's constants are the model's own, written into
/// the file for the engine to hash with.
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    pub layer: usize,
    /// The longest n-gram; every width from 2 up to it has its heads.
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// The convolution's taps, `ngram` positions apart.
    pub kernel: usize,
    /// Per n-gram position, the multiplier it is hashed with.
    pub multipliers: Vec<u64>,
    /// Per head, its rows of the table.
    pub sizes: Vec<u64>,
    /// The token that cuts the n-grams: a predecessor at or before it
    /// reads as this token.
    pub eos: u32,
}

impl PleConfig {
    /// How many table rows each token gathers.
    pub fn heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Where each head's rows start in the one table.
    pub fn offsets(&self) -> Vec<u64> {
        self.sizes
            .iter()
            .scan(0u64, |at, &s| {
                let start = *at;
                *at += s;
                Some(start)
            })
            .collect()
    }

    /// The table's rows.
    pub fn rows(&self) -> usize {
        self.sizes.iter().sum::<u64>() as usize
    }

    /// The table rows each token gathers, `[t, heads]`: per n-gram width
    /// `n`, the token and its `n - 1` predecessors folded into one value
    /// `(t₀·m₀) ^ (t₁·m₁) ^ …`, taken modulo each of that width's heads'
    /// sizes and offset into the head's rows. A predecessor before the
    /// sequence, or at or before an EOS, reads as EOS. The engine's
    /// `NgramHash::rows`.
    pub fn hash(&self, tokens: &[u32]) -> Vec<usize> {
        let (n_gram, eos, heads) = (self.ngram, self.eos, self.heads());
        let offsets = self.offsets();
        let mut rows = vec![0usize; tokens.len() * heads];
        for (i, &token) in tokens.iter().enumerate() {
            let mut ctx = vec![token as u64; n_gram];
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
                let tok = if cut {
                    eos
                } else {
                    i.checked_sub(s).map_or(eos, |j| tokens[j])
                };
                *slot = tok as u64;
                cut |= tok == eos;
            }
            for n in 2..=n_gram {
                let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
                for (c, m) in ctx[1..n].iter().zip(&self.multipliers[1..n]) {
                    mixed ^= c.wrapping_mul(*m);
                }
                for g in 0..self.heads_per_ngram {
                    let head = (n - 2) * self.heads_per_ngram + g;
                    rows[i * heads + head] = (mixed % self.sizes[head] + offsets[head]) as usize;
                }
            }
        }
        rows
    }
}

/// The n-gram hash embedding's tensors on its block.
#[derive(Debug, Clone, Copy)]
pub struct PleOffsets {
    /// `[hc · hidden, hidden]` and `[hidden, hidden]`.
    pub key: usize,
    pub value: usize,
    /// `[hc · hidden]` each.
    pub norm_key: usize,
    pub norm_query: usize,
    pub norm_conv: usize,
    /// `[hc · hidden, kernel]`.
    pub conv: usize,
}

/// How a block transforms a token.
#[derive(Debug, Clone, Copy)]
pub enum FfnOffsets {
    Moe(MoeOffsets),
    Dense(SwigluOffsets),
}

/// A SwiGLU's matrices.
#[derive(Debug, Clone, Copy)]
pub struct SwigluOffsets {
    pub gate: usize,
    pub up: usize,
    pub down: usize,
}

/// A shared expert: its gate's `[hidden]`, and its SwiGLU.
#[derive(Debug, Clone, Copy)]
pub struct SharedOffsets {
    pub gate: usize,
    pub expert: SwigluOffsets,
}

/// A block's routed feed-forward.
#[derive(Debug, Clone, Copy)]
pub struct MoeOffsets {
    /// `[experts, hidden]`.
    pub router: usize,
    /// `[experts, expert_ffn, hidden]` each, `down` `[experts, hidden, expert_ffn]`.
    pub gate_exps: usize,
    pub up_exps: usize,
    pub down_exps: usize,
    pub shared: Option<SharedOffsets>,
}

/// The multi-token-prediction head's own tensors, beside its block's.
#[derive(Debug, Clone, Copy)]
pub struct MtpOffsets {
    /// `[hidden]`: the gain of the token embedding's norm.
    pub enorm: usize,
    /// `[hc · hidden]`: the gain of the state's, every stream normed alone.
    pub hnorm: usize,
    /// `[hidden, 2 · hidden]`: the embedding, then one stream's state.
    pub eh_proj: usize,
    /// In front of the output projection, as the model's own
    /// [`Layout::head`].
    pub head: MixerOffsets,
}

/// Where every parameter lives in one flat `f32` buffer.
#[derive(Debug, Clone)]
pub struct Layout {
    pub specs: Vec<TensorSpec>,
    pub tok_embd: usize,
    /// The model's blocks, then the multi-token-prediction head's.
    pub layers: Vec<LayerOffsets>,
    pub mtp: Option<MtpOffsets>,
    pub head: MixerOffsets,
    /// The n-gram table, `[rows, hidden / heads]`, when there is one.
    pub ple_table: Option<usize>,
    /// The token embedding's, where the two are one.
    pub output: usize,
    /// What the rotation's frequencies are divided by, `[rope_dim / 2]`.
    pub rope_factors: Option<usize>,
    /// Values in memory.
    pub total: usize,
}

/// Places tensors one after another in the flat buffer.
struct Builder {
    specs: Vec<TensorSpec>,
    at: usize,
    /// Where they go instead when the large ones stay in a file.
    beside: Option<crate::frozen::Offsets>,
}

impl Builder {
    fn push(&mut self, name: String, dims: Vec<usize>) -> usize {
        let len = dims.iter().product::<usize>();
        let offset = match &mut self.beside {
            Some(offsets) => offsets.take(&name, len),
            None => self.at,
        };
        self.at += len;
        self.specs.push(TensorSpec {
            name,
            offset,
            dims: dims.into_iter().map(|d| d as u64).collect(),
        });
        offset
    }

    /// The tensors in front of a sub-layer, or of the output projection
    /// when `inject` is false. `plain` names a plain residual's norm; a
    /// hyper-connection's are `{prefix}_norm`, `_down`, `_up` and
    /// `_inject`.
    fn mixer(
        &mut self,
        cfg: &Config,
        block: &str,
        prefix: &str,
        plain: &str,
        inject: bool,
    ) -> MixerOffsets {
        let (w, r) = (cfg.wide(), cfg.hc_rank);
        match cfg.arch {
            Arch::Qwen4Exp => {
                let mut p =
                    |part: &str, dims| self.push(format!("{block}{prefix}_{part}.weight"), dims);
                MixerOffsets {
                    norm: p("norm", vec![w]),
                    streams: Some(StreamOffsets {
                        down: p("down", vec![w, r]),
                        up: p("up", vec![r, w]),
                        inject: inject.then(|| p("inject", vec![w, cfg.hc])),
                    }),
                }
            }
            _ => MixerOffsets {
                norm: self.push(format!("{block}{plain}.weight"), vec![w]),
                streams: None,
            },
        }
    }
}

impl Layout {
    /// Every tensor in memory, one after another.
    pub fn new(cfg: &Config) -> Self {
        Layout::with(cfg, None)
    }

    /// The small tensors in memory after `pairs` values of a LoRA's pairs,
    /// and the large ones in the model's file.
    fn beside_a_file(cfg: &Config, pairs: usize) -> Self {
        Layout::with(cfg, Some(crate::frozen::Offsets::after(pairs)))
    }

    fn with(cfg: &Config, beside: Option<crate::frozen::Offsets>) -> Self {
        let mut b = Builder {
            specs: Vec::new(),
            at: 0,
            beside,
        };
        let (h, q, kv) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim());
        let (ne, fe, fs) = (cfg.experts, cfg.expert_ffn, cfg.shared_ffn);
        let (ch, vd, nv) = (cfg.channels(), cfg.value_dim(), cfg.ssm_v_heads);
        let tok_embd = b.push("token_embd.weight".into(), vec![h, cfg.vocab]);
        let mut layers = Vec::with_capacity(cfg.blocks());
        let mut mtp = None;
        for l in 0..cfg.blocks() {
            let block = format!("blk.{l}.");
            let attn_mix = b.mixer(cfg, &block, "hc_attn", "attn_norm", true);
            let ffn_norm = match cfg.plain {
                Some(_) => "ffn_norm",
                None => "post_attention_norm",
            };
            let ffn_mix = b.mixer(cfg, &block, "hc_ffn", ffn_norm, true);
            let mut p = |suffix: &str, dims: Vec<usize>| b.push(format!("blk.{l}.{suffix}"), dims);
            let mixer = if cfg.is_full(l) {
                TokenMixer::Full(FullOffsets {
                    wq: p(
                        "attn_q.weight",
                        vec![h, if cfg.plain.is_some() { q } else { 2 * q }],
                    ),
                    gated: cfg.plain.is_none(),
                    wk: p("attn_k.weight", vec![h, kv]),
                    wv: p("attn_v.weight", vec![h, kv]),
                    wo: p("attn_output.weight", vec![q, h]),
                    bias: cfg.plain.is_some_and(|plain| plain.bias).then(|| {
                        [
                            p("attn_q.bias", vec![q]),
                            p("attn_k.bias", vec![kv]),
                            p("attn_v.bias", vec![kv]),
                        ]
                    }),
                    qk_norm: cfg.plain.is_none_or(|plain| plain.qk_norm).then(|| {
                        ["attn_q_norm.weight", "attn_k_norm.weight"]
                            .map(|name| p(name, vec![cfg.head_dim]))
                    }),
                    indexer: match cfg.arch {
                        Arch::Qwen4Exp => Some(IndexerOffsets {
                            q: p(
                                "indexer.q_proj.weight",
                                vec![h, cfg.idx_heads * cfg.idx_dim],
                            ),
                            k: p("indexer.k_proj.weight", vec![h, cfg.idx_dim]),
                            q_norm: p("indexer.q_norm.weight", vec![cfg.idx_dim]),
                            k_norm: p("indexer.k_norm.weight", vec![cfg.idx_dim]),
                            selects: l < cfg.layers,
                        }),
                        _ => None,
                    },
                })
            } else {
                TokenMixer::Linear(LinearOffsets {
                    qkv: p("attn_qkv.weight", vec![h, ch]),
                    gate: p("attn_gate.weight", vec![h, vd]),
                    beta: p("ssm_beta.weight", vec![h, nv]),
                    alpha: p("ssm_alpha.weight", vec![h, nv]),
                    conv: p("ssm_conv1d.weight", vec![cfg.conv, ch]),
                    a_log: p("ssm_a_log", vec![nv]),
                    dt: p("ssm_dt.bias", vec![nv]),
                    norm: p("ssm_norm.weight", vec![cfg.ssm_dim]),
                    out: p("ssm_out.weight", vec![vd, h]),
                })
            };
            layers.push(LayerOffsets {
                attn_mix,
                ffn_mix,
                mixer,
                ffn: match cfg.plain {
                    Some(Plain { ffn, .. }) if ffn > 0 => FfnOffsets::Dense(SwigluOffsets {
                        gate: p("ffn_gate.weight", vec![h, ffn]),
                        up: p("ffn_up.weight", vec![h, ffn]),
                        down: p("ffn_down.weight", vec![ffn, h]),
                    }),
                    _ => FfnOffsets::Moe(MoeOffsets {
                        router: p("ffn_gate_inp.weight", vec![h, ne]),
                        gate_exps: p("ffn_gate_exps.weight", vec![h, fe, ne]),
                        up_exps: p("ffn_up_exps.weight", vec![h, fe, ne]),
                        down_exps: p("ffn_down_exps.weight", vec![fe, h, ne]),
                        shared: cfg.plain.is_none().then(|| SharedOffsets {
                            gate: p("ffn_gate_inp_shexp.weight", vec![h]),
                            expert: SwigluOffsets {
                                gate: p("ffn_gate_shexp.weight", vec![h, fs]),
                                up: p("ffn_up_shexp.weight", vec![h, fs]),
                                down: p("ffn_down_shexp.weight", vec![fs, h]),
                            },
                        }),
                    }),
                },
                ple: cfg.ple.as_ref().filter(|p| p.layer == l).map(|p| {
                    let w = cfg.wide();
                    PleOffsets {
                        key: b.push(format!("blk.{l}.ple_key.weight"), vec![h, w]),
                        value: b.push(format!("blk.{l}.ple_value.weight"), vec![h, h]),
                        norm_key: b.push(format!("blk.{l}.ple_norm_key.weight"), vec![w]),
                        norm_query: b.push(format!("blk.{l}.ple_norm_query.weight"), vec![w]),
                        norm_conv: b.push(format!("blk.{l}.ple_norm_conv.weight"), vec![w]),
                        conv: b.push(format!("blk.{l}.ple_conv1d.weight"), vec![p.kernel, w]),
                    }
                }),
            });
            // The head's own tensors inside its block's run.
            if l >= cfg.layers {
                mtp = Some(MtpOffsets {
                    enorm: b.push(format!("{block}nextn.enorm.weight"), vec![h]),
                    hnorm: b.push(format!("{block}nextn.hnorm.weight"), vec![cfg.wide()]),
                    eh_proj: b.push(format!("{block}nextn.eh_proj.weight"), vec![2 * h, h]),
                    head: b.mixer(
                        cfg,
                        &block,
                        "nextn.hc_head",
                        "nextn.shared_head_norm",
                        false,
                    ),
                });
            }
        }
        let head = b.mixer(cfg, "", "output_hc", "output_norm", false);
        let output = match cfg.plain {
            Some(Plain { tied: true, .. }) => tok_embd,
            _ => b.push("output.weight".into(), vec![h, cfg.vocab]),
        };
        let rope_factors = cfg
            .plain
            .is_some_and(|plain| plain.rope_factors)
            .then(|| b.push("rope_freqs.weight".into(), vec![cfg.rope_dim / 2]));
        let ple_table = cfg.ple.as_ref().map(|p| {
            b.push(
                "per_layer_token_embd.weight".into(),
                vec![h / p.heads(), p.rows()],
            )
        });
        Layout {
            specs: b.specs,
            tok_embd,
            layers,
            mtp,
            head,
            ple_table,
            output,
            rope_factors,
            total: b.beside.map_or(b.at, |offsets| offsets.memory),
        }
    }
}

/// Which dimensions of a head are rotated, and how fast.
struct Rotation {
    /// The angle between two positions, for each pair.
    freqs: Vec<f32>,
    /// Whether a pair is two neighbours (`2i` against `2i + 1`) instead of
    /// `i` against `i + rope_dim / 2`.
    neighbours: bool,
}

impl Rotation {
    /// Of a head's first `rope_dim`, each frequency divided by its entry of
    /// `factors`.
    fn new(rope_dim: usize, base: f32, factors: Option<&[f32]>, neighbours: bool) -> Self {
        let freqs = (0..rope_dim / 2).map(|i| {
            let freq = base.powf(-2.0 * i as f32 / rope_dim as f32);
            factors.map_or(freq, |f| freq / f[i])
        });
        Rotation {
            freqs: freqs.collect(),
            neighbours,
        }
    }
}

/// Rotary position embedding over the first dimensions of each head, the
/// rest left as they are: the engine's `rope_apply_inplace`. Position is the
/// row. `inverse` negates the sine, which is the rotation's transpose and so
/// its backward.
fn rotate(x: &mut [f32], heads: usize, head_dim: usize, rotation: &Rotation, inverse: bool) {
    let Rotation { freqs, neighbours } = rotation;
    let half = freqs.len();
    x.par_chunks_mut(heads * head_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            for (i, &freq) in freqs.iter().enumerate() {
                let (mut sin, cos) = (pos as f32 * freq).sin_cos();
                if inverse {
                    sin = -sin;
                }
                let (one, other) = if *neighbours {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + half)
                };
                for head in row.chunks_exact_mut(head_dim) {
                    let (a, b) = (head[one], head[other]);
                    head[one] = a * cos - b * sin;
                    head[other] = a * sin + b * cos;
                }
            }
        });
}

/// Adds `bias` to every row of `x`.
fn add_bias(x: &mut [f32], bias: &[f32]) {
    x.par_chunks_mut(bias.len())
        .for_each(|row| vector::update(row, [bias], |v, [b]| v + b));
}

/// [`add_bias`]'s backward: the rows of `dy` summed into `grad`.
fn bias_backward(grad: &mut [f32], dy: &[f32]) {
    for row in dy.chunks(grad.len()) {
        vector::update(grad, [row], |g, [d]| g + d);
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// What the delta rule's output gate makes of its projection: the engine's
/// `OutputGate`.
#[derive(Clone, Copy, PartialEq)]
enum OutputGate {
    Silu,
    Sigmoid,
}

impl OutputGate {
    /// The gate's value, eight lanes at a time.
    #[inline(always)]
    fn value(self, z: V8) -> V8 {
        match self {
            OutputGate::Silu => z * z.sigmoid(),
            OutputGate::Sigmoid => z.sigmoid(),
        }
    }

    /// The gradient `d` of the gate's value, carried to `z`.
    #[inline(always)]
    fn through(self, d: V8, z: V8) -> V8 {
        let (s, one) = (z.sigmoid(), V8::splat(1.0));
        match self {
            OutputGate::Silu => d * s * (one + z * (one - s)),
            OutputGate::Sigmoid => d * s * (one - s),
        }
    }
}

/// `silu` of eight lanes.
#[inline(always)]
fn silu8(v: V8) -> V8 {
    v * v.sigmoid()
}

/// A causal convolution's kernel (`[channels, taps]`) laid out a tap at a
/// time (`[taps, channels]`), so a token's row is read along.
fn taps_first(kernel: &[f32], ch: usize, kw: usize) -> Vec<f32> {
    let mut taps = vec![0.0f32; ch * kw];
    for (c, row) in kernel.chunks_exact(kw).enumerate() {
        for (j, &w) in row.iter().enumerate() {
            taps[j * ch + c] = w;
        }
    }
    taps
}

/// Columns of a norm's gain gradient summed by one task.
const GAMMA_BLOCK: usize = 64;

/// An in-mix's intermediates, for its backward.
#[derive(Default)]
struct MixCache {
    /// `[t, wide]` — each stream normed, times the gamma.
    normed: Aligned,
    /// `[t * hc]` — each stream's `1/rms`.
    scales: Aligned,
    /// `[t, rank]` — `(normed · down) / hc`, before the `silu`.
    pre: Aligned,
    /// `[t, rank]`.
    low: Aligned,
    /// `[t, wide]` — `sigmoid(low · up)`.
    gate: Aligned,
    /// `[t, hc]` — the out-mix's raw weights; empty without an inject.
    inject: Aligned,
}

/// Full attention's intermediates.
#[derive(Default)]
struct AttnCache {
    q_pre: Aligned,
    k_pre: Aligned,
    q_rms: Aligned,
    k_rms: Aligned,
    q_rope: Aligned,
    k_rope: Aligned,
    v: Aligned,
    ctx: Aligned,
    /// `[t, q]` — each head's output gate, before its sigmoid.
    q_gate: Aligned,
    /// `[t, q]` — the attention output, gated.
    gated: Aligned,
    /// Per query, the positions it attends, when the indexer chose them;
    /// `None` when every visible position is attended.
    selection: Option<Vec<Vec<usize>>>,
    /// The indexer's loss for this block.
    idx_loss: f32,
    /// Per query and head, its probabilities over its selection.
    sel_probs: Vec<Vec<f32>>,
    indexer: IndexerCache,
}

/// The delta rule's intermediates. The recurrent state itself is kept only
/// before every `chunk` tokens; the backward recomputes a chunk's products
/// from it.
#[derive(Default)]
struct DeltaCache {
    /// `[t, channels]` — the projection the convolution reads.
    mixed: Aligned,
    /// `[t, channels]` — the convolution's output, before its `silu`.
    conv: Aligned,
    /// `[t, k_heads]` each — the query and key norms, before the floor.
    q_len: Aligned,
    k_len: Aligned,
    /// `[t, key_dim]` — the queries (normalized and scaled) and keys
    /// (normalized) the recurrence reads; `[t, value_dim]` the values.
    q: Aligned,
    k: Aligned,
    v: Aligned,
    /// `[t, v_heads]`.
    beta: Aligned,
    /// `[t, v_heads]` — `alpha + dt`, which gives the decay.
    g: Aligned,
    /// `[t, value_dim]` — the recurrence's output, its norm's scales, the
    /// normed output, and the output gate before its sigmoid.
    o: Aligned,
    o_rms: Aligned,
    o_normed: Aligned,
    z: Aligned,
    /// `[t, value_dim]` — `o_normed ⊙ gate(z)`, what `ssm_out` reads.
    y: Aligned,
    /// Per value head, its state before each chunk, `[chunks, dim, dim]`.
    checkpoints: Vec<Aligned>,
}

/// A block's token mixer's intermediates.
enum MixerCache {
    Full(AttnCache),
    Linear(DeltaCache),
}

/// One block's intermediates.
struct LayerCache {
    /// The n-gram embedding, on its block.
    ple: Option<PleCache>,
    attn_mix: MixCache,
    /// `[t, hidden]` — what the token mixer reads, and what it gives back.
    attn_in: Aligned,
    attn_out: Aligned,
    mixer: MixerCache,
    /// `[t, wide]` — the streams after the token mixer's out-mix.
    mid: Aligned,
    ffn_mix: MixCache,
    ffn_in: Aligned,
    ffn: FfnCache,
    ffn_out: Aligned,
    out: Aligned,
}

/// Bytes a cache holds on the heap.
trait Held {
    fn held(&self) -> usize;
}

impl Held for Aligned {
    fn held(&self) -> usize {
        self.len() * 4
    }
}

impl Held for Vec<f32> {
    fn held(&self) -> usize {
        self.capacity() * 4
    }
}

impl Held for Vec<usize> {
    fn held(&self) -> usize {
        self.capacity() * std::mem::size_of::<usize>()
    }
}

impl<T: Copy> Held for Vec<Vec<T>> {
    fn held(&self) -> usize {
        self.capacity() * std::mem::size_of::<Vec<T>>()
            + self
                .iter()
                .map(|v| v.capacity() * std::mem::size_of::<T>())
                .sum::<usize>()
    }
}

impl<T: Held> Held for Option<T> {
    fn held(&self) -> usize {
        self.as_ref().map_or(0, Held::held)
    }
}

impl Held for MixCache {
    fn held(&self) -> usize {
        [
            &self.normed,
            &self.scales,
            &self.pre,
            &self.low,
            &self.gate,
            &self.inject,
        ]
        .iter()
        .map(|a| a.held())
        .sum()
    }
}

impl Held for AttnCache {
    fn held(&self) -> usize {
        [
            &self.q_pre,
            &self.k_pre,
            &self.q_rms,
            &self.k_rms,
            &self.q_rope,
            &self.k_rope,
            &self.v,
            &self.ctx,
            &self.q_gate,
            &self.gated,
        ]
        .iter()
        .map(|a| a.held())
        .sum::<usize>()
            + self.selection.held()
            + self.sel_probs.held()
            + self.indexer.held()
    }
}

impl Held for DeltaCache {
    fn held(&self) -> usize {
        [
            &self.mixed,
            &self.conv,
            &self.q_len,
            &self.k_len,
            &self.q,
            &self.k,
            &self.v,
            &self.beta,
            &self.g,
            &self.o,
            &self.o_rms,
            &self.o_normed,
            &self.z,
            &self.y,
        ]
        .iter()
        .map(|a| a.held())
        .sum::<usize>()
            + self.checkpoints.iter().map(Held::held).sum::<usize>()
    }
}

impl Held for IndexerCache {
    fn held(&self) -> usize {
        [
            &self.pooled,
            &self.pooled_rms,
            &self.blocks,
            &self.q_raw,
            &self.q_rms,
            &self.queries,
        ]
        .iter()
        .map(|a| a.held())
        .sum::<usize>()
            + self.pred.held()
            + self.target.held()
    }
}

impl Held for PleCache {
    fn held(&self) -> usize {
        [
            &self.embd,
            &self.key,
            &self.value,
            &self.key_n,
            &self.key_s,
            &self.query,
            &self.query_s,
            &self.gated,
            &self.normed,
            &self.normed_s,
            &self.conv,
            &self.out,
        ]
        .iter()
        .map(|a| a.held())
        .sum::<usize>()
            + self.rows.held()
            + self.score.held()
    }
}

impl Held for MoeCache {
    fn held(&self) -> usize {
        [
            &self.probs,
            &self.shared.gate,
            &self.shared.up,
            &self.shared.act,
            &self.s_out,
        ]
        .iter()
        .map(|a| a.held())
        .sum::<usize>()
            + self.chosen.held()
            + self.sums.held()
            + self.members.held()
            + self
                .experts
                .iter()
                .map(|e| e.xin.held() + e.gate.held() + e.up.held() + e.act.held() + e.out.held())
                .sum::<usize>()
            + self.s_score.held()
            + self.share.held()
    }
}

impl Held for SwigluCache {
    fn held(&self) -> usize {
        self.gate.held() + self.up.held() + self.act.held()
    }
}

impl Held for FfnCache {
    fn held(&self) -> usize {
        match self {
            FfnCache::Moe(c) => c.held(),
            FfnCache::Dense(c) => c.held(),
        }
    }
}

impl Held for LayerCache {
    fn held(&self) -> usize {
        self.ple.held()
            + self.attn_mix.held()
            + self.attn_in.held()
            + self.attn_out.held()
            + match &self.mixer {
                MixerCache::Full(c) => c.held(),
                MixerCache::Linear(c) => c.held(),
            }
            + self.mid.held()
            + self.ffn_mix.held()
            + self.ffn_in.held()
            + self.ffn.held()
            + self.ffn_out.held()
            + self.out.held()
    }
}

/// Bytes of block intermediates every pass in the process holds for its
/// backward, against [`model::activation_budget`].
static KEPT_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// A block's intermediates, counted against the budget until dropped.
struct Kept {
    cache: LayerCache,
    bytes: usize,
}

impl Kept {
    /// `cache` kept when the limit has room for it ([`model::cache_limit`])
    /// and the machine keeps its reserve ([`model::room_for`]).
    fn new(cache: LayerCache) -> Option<Kept> {
        use std::sync::atomic::Ordering::Relaxed;
        let bytes = cache.held();
        let limit = model::cache_limit();
        let before = KEPT_BYTES
            .try_update(Relaxed, Relaxed, |k| {
                (k + bytes <= limit).then_some(k + bytes)
            })
            .ok()?;
        if !model::room_for(bytes) {
            KEPT_BYTES.fetch_sub(bytes, Relaxed);
            return None;
        }
        model::cache_held(before + bytes);
        Some(Kept { cache, bytes })
    }
}

impl Drop for Kept {
    fn drop(&mut self) {
        KEPT_BYTES.fetch_sub(self.bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Weights one generator draws at initialization.
const INIT_CHUNK: usize = 1 << 16;

/// A model: its shape, its layout, and one flat parameter buffer.
pub struct Model {
    pub cfg: Config,
    pub layout: Layout,
    /// Every weight, or a LoRA's pairs and then the small tensors of the
    /// model they are beside.
    pub params: Aligned,
    /// The file the large weights are in, when a LoRA is trained.
    pub frozen: Option<crate::frozen::Frozen>,
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// `softplus`'s derivative, with the same cut-over.
fn softplus_grad(x: f32) -> f32 {
    if x > 20.0 { 1.0 } else { sigmoid(x) }
}

/// `x / max(|x|, eps)` and its length, in place.
fn l2_normalize(x: &mut [f32], eps: f32) -> f32 {
    let len = x.iter().map(|v| v * v).sum::<f32>().sqrt();
    let n = len.max(eps);
    for v in x.iter_mut() {
        *v /= n;
    }
    len
}

/// [`l2_normalize`]'s backward: the gradient of `x` from that of its
/// normalized `y` and `x`'s length.
fn l2_normalize_backward(dy: &[f32], y: &[f32], len: f32, eps: f32, dx: &mut [f32]) {
    if len > eps {
        let dot: f32 = dy.iter().zip(y).map(|(a, b)| a * b).sum();
        for ((d, &g), &v) in dx.iter_mut().zip(dy).zip(y) {
            *d += (g - v * dot) / len;
        }
    } else {
        for (d, &g) in dx.iter_mut().zip(dy) {
            *d += g / eps;
        }
    }
}

impl Model {
    /// Random initial weights: Normal(0, 0.02) for the projections, the
    /// two that write into the streams scaled by `1/sqrt(2 * layers)`; the
    /// norms at one; the out-mix weights at zero, so every block starts as
    /// a plain residual add into every stream. The delta rule's decay rates
    /// start between 1 and 16 (`A_log = ln A`), its time steps between
    /// 0.001 and 0.1 (through the inverse of `softplus`), and its
    /// convolution at the scale of its kernel.
    #[cfg(test)]
    pub fn new(cfg: Config, seed: u64) -> Self {
        Model::create(cfg, seed).expect("memory for the weights")
    }

    /// An untrained model of `cfg`, where the run's state is kept.
    pub fn create(cfg: Config, seed: u64) -> anyhow::Result<Self> {
        let layout = Layout::new(&cfg);
        let mut params = Aligned::state(layout.total, Aligned::zeros)?;
        let mut rng = Rng::new(seed);
        let residual = 1.0 / ((2 * cfg.layers) as f32).sqrt();
        for spec in &layout.specs {
            let slice = &mut params[spec.offset..spec.offset + spec.len()];
            let name = spec.name.as_str();
            if name.ends_with("ssm_a_log") {
                for v in slice.iter_mut() {
                    *v = (1.0 + 15.0 * rng.next_f32()).ln();
                }
                continue;
            }
            if name.ends_with("ssm_dt.bias") {
                for v in slice.iter_mut() {
                    let dt = (0.001f32.ln() + (0.1f32.ln() - 0.001f32.ln()) * rng.next_f32()).exp();
                    // softplus⁻¹(dt).
                    *v = dt + (-(-dt).exp_m1()).ln();
                }
                continue;
            }
            if name.ends_with("ffn_gate_inp_shexp.weight") {
                for v in slice.iter_mut() {
                    *v = rng.normal() * 0.02;
                }
                continue;
            }
            if spec.dims.len() == 1 {
                slice.fill(1.0);
                continue;
            }
            if name.ends_with("_inject.weight") {
                continue;
            }
            let std = if name.ends_with("ssm_conv1d.weight") {
                1.0 / (cfg.conv as f32).sqrt()
            } else if name.ends_with("attn_output.weight")
                || name.ends_with("ssm_out.weight")
                || name.ends_with("ffn_down_exps.weight")
                || name.ends_with("ffn_down_shexp.weight")
                // Not the hyper-connection's `hc_ffn_down`.
                || name.ends_with(".ffn_down.weight")
            {
                0.02 * residual
            } else {
                0.02
            };
            // In chunks side by side, each drawn from its own generator
            // seeded from the run's seed, the tensor and the chunk: the same
            // weights however many threads draw them.
            let tensor = rng.next_u64();
            slice
                .par_chunks_mut(INIT_CHUNK)
                .enumerate()
                .for_each(|(chunk, values)| {
                    let mut rng =
                        Rng::new(tensor ^ (chunk as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    for v in values {
                        *v = rng.normal() * std;
                    }
                });
        }
        Ok(Model {
            cfg,
            layout,
            params,
            frozen: None,
        })
    }

    /// The model of `cfg`'s file with a LoRA's untrained pairs beside it.
    pub fn adapted(cfg: Config, seed: u64) -> anyhow::Result<Self> {
        let beside = cfg
            .beside
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("a LoRA needs the model it is trained beside"))?;
        let pairs = crate::lora::Lora::new(&cfg, &Layout::new(&cfg).specs, &beside.lora)?;
        let pairs = pairs.draw(seed)?;
        <Model as crate::train::Network>::assemble(cfg, pairs)
    }

    /// Values of a LoRA's pairs, the first of the parameters.
    fn pairs(&self) -> Option<usize> {
        self.frozen.as_ref().map(|f| f.lora.len())
    }

    /// The weight of `len` values at `offset`, to multiply with.
    fn weight(&self, offset: usize, len: usize) -> Weight<'_> {
        match &self.frozen {
            Some(frozen) if in_file(offset) => frozen.weight(&self.params, offset, len),
            _ => Weight::trained(self.tensor(offset, len)),
        }
    }

    /// Where the gradient of the `len` values at `offset` goes, as an offset
    /// and a length: none for a weight that is neither trained nor adapted.
    fn gradient_of(&self, offset: usize, len: usize) -> (usize, usize) {
        match &self.frozen {
            Some(frozen) if in_file(offset) => {
                let range = frozen.gradient(offset, len);
                (range.start, range.len())
            }
            _ => (offset, len),
        }
    }

    /// The gradient of the weight of `len` values at `offset`.
    fn weight_grad<'a>(&self, grads: &'a mut [f32], offset: usize, len: usize) -> &'a mut [f32] {
        let (offset, len) = self.gradient_of(offset, len);
        grad_slice(grads, offset, len)
    }

    /// Row `row` of the `width`-wide table at `offset`.
    fn table_row(&self, offset: usize, width: usize, row: usize) -> std::borrow::Cow<'_, [f32]> {
        match &self.frozen {
            Some(frozen) if in_file(offset) => frozen.row(offset, width, row),
            _ => self.tensor(offset + row * width, width).into(),
        }
    }

    fn tensor(&self, offset: usize, len: usize) -> &[f32] {
        &self.params[offset..offset + len]
    }

    /// An in-mix's down projection (`[rank, wide]` at `down`) with the
    /// out-mix's inject (`[hc, wide]`) below it when there is one: the one
    /// matrix both take their products with `normed` through.
    fn joined(&self, down: usize, inject: Option<usize>) -> Aligned {
        let (w, r, hc) = (self.cfg.wide(), self.cfg.hc_rank, self.cfg.hc);
        let rows = r + inject.map_or(0, |_| hc);
        let mut out = Aligned::to_overwrite(rows * w);
        out[..r * w].copy_from_slice(self.tensor(down, r * w));
        if let Some(inj) = inject {
            out[r * w..].copy_from_slice(self.tensor(inj, hc * w));
        }
        out
    }

    /// The in-mix of `m` over `x` (`[t, wide]`): the one vector the
    /// sub-layer reads, and the intermediates. For a plain residual that
    /// vector is the RMSNorm of `x`.
    fn mix(&self, m: MixerOffsets, x: &[f32], t: usize) -> (Aligned, MixCache) {
        let cfg = &self.cfg;
        let Some(o) = m.streams else {
            let gamma = self.tensor(m.norm, cfg.hidden);
            let (out, scales) = model::rmsnorm_forward(x, gamma, t, cfg.hidden, cfg.eps);
            return (
                out,
                MixCache {
                    scales,
                    ..Default::default()
                },
            );
        };
        let (h, hc, w, r) = (cfg.hidden, cfg.hc, cfg.wide(), cfg.hc_rank);
        let gamma = self.tensor(m.norm, w);
        let mut normed = Aligned::to_overwrite(t * w);
        let mut scales = Aligned::to_overwrite(t * hc);
        normed
            .par_chunks_mut(h)
            .zip(scales.par_iter_mut())
            .zip(x.par_chunks(h))
            .enumerate()
            .for_each(|(row, ((out, scale), xs))| {
                let c = row % hc;
                let mean = vector::sum([xs], |[v]| v * v) / h as f32;
                let s = 1.0 / (mean + cfg.eps).sqrt();
                *scale = s;
                let (g, s) = (&gamma[c * h..(c + 1) * h], V8::splat(s));
                vector::map(out, [xs, g], |[v, g]| v * s * g);
            });
        // The down projection and the out-mix's raw weights are one product
        // over `normed`, their rows side by side: `hc` more columns cost
        // next to nothing beside `rank`, and `normed` is read once.
        let joined_w = self.joined(o.down, o.inject);
        let width = joined_w.len() / w;
        let mut joined = Aligned::to_overwrite(t * width);
        model::matmul_here(&mut joined, &normed, &joined_w, t, w, width);
        let inv = 1.0 / hc as f32;
        let iv = V8::splat(inv);
        let mut pre = Aligned::to_overwrite(t * r);
        let mut low = Aligned::to_overwrite(t * r);
        pre.par_chunks_mut(r)
            .zip(low.par_chunks_mut(r))
            .zip(joined.par_chunks(width))
            .for_each(|((pre, low), joined)| {
                vector::map(pre, [&joined[..r]], |[p]| p * iv);
                vector::map(low, [pre], |[p]| p * p.sigmoid());
            });
        let mut inject = Aligned::zeros(0);
        if o.inject.is_some() {
            inject = Aligned::to_overwrite(t * hc);
            inject
                .par_chunks_mut(hc)
                .zip(joined.par_chunks(width))
                .for_each(|(inject, joined)| inject.copy_from_slice(&joined[r..]));
        }
        drop(joined);
        // The gate's sigmoid in the same pass as the mean it weighs.
        let mut gate = Aligned::to_overwrite(t * w);
        matmul(&mut gate, &low, self.tensor(o.up, w * r), t, r, w);
        let mut out = Aligned::zeros(t * h);
        let norms: &[f32] = &normed;
        out.par_chunks_mut(h)
            .zip(gate.par_chunks_mut(w))
            .enumerate()
            .for_each(|(i, (dst, gates))| {
                vector::update(gates, [], |v, []| v.sigmoid());
                for c in 0..hc {
                    let at = i * w + c * h;
                    vector::update(
                        dst,
                        [&gates[c * h..(c + 1) * h], &norms[at..at + h]],
                        |d, [g, n]| (g * n).mul_add(iv, d),
                    );
                }
            });
        (
            out,
            MixCache {
                normed,
                scales,
                pre,
                low,
                gate,
                inject,
            },
        )
    }

    /// The in-mix's backward: adds into `dx` (`[t, wide]`) and the mixer's
    /// parameter gradients, from the gradient of its output and (with an
    /// inject) of its out-mix weights.
    #[allow(clippy::too_many_arguments)]
    fn mix_backward(
        &self,
        m: MixerOffsets,
        x: &[f32],
        c: &MixCache,
        d_out: &[f32],
        d_inject: Option<&[f32]>,
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let Some(o) = m.streams else {
            let h = cfg.hidden;
            model::rmsnorm_backward(
                dx,
                grad_slice(grads, m.norm, h),
                d_out,
                x,
                self.tensor(m.norm, h),
                &c.scales,
                t,
                h,
            );
            return;
        };
        let (h, hc, w, r) = (cfg.hidden, cfg.hc, cfg.wide(), cfg.hc_rank);
        let iv = V8::splat(1.0 / hc as f32);
        let one = V8::splat(1.0);
        // out = mean over streams of gate ⊙ normed.
        let mut d_normed = Aligned::to_overwrite(t * w);
        let mut d_gate_pre = Aligned::to_overwrite(t * w);
        let (gates, norms): (&[f32], &[f32]) = (&c.gate, &c.normed);
        d_normed
            .par_chunks_mut(w)
            .zip(d_gate_pre.par_chunks_mut(w))
            .enumerate()
            .for_each(|(i, (dn, dg))| {
                let dy = &d_out[i * h..(i + 1) * h];
                for s in 0..hc {
                    let row = i * w + s * h..i * w + (s + 1) * h;
                    let (g, n) = (&gates[row.clone()], &norms[row]);
                    let span = s * h..(s + 1) * h;
                    vector::map(&mut dn[span.clone()], [dy, g], |[y, g]| y * iv * g);
                    // Through the sigmoid.
                    vector::map(&mut dg[span], [dy, g, n], |[y, g, n]| {
                        y * iv * n * g * (one - g)
                    });
                }
            });
        // gate = sigmoid(low · up).
        matmul_add_dw(grad_slice(grads, o.up, w * r), &d_gate_pre, &c.low, t, r, w);
        let mut d_low = Aligned::zeros(t * r);
        matmul_add_dx(&mut d_low, &d_gate_pre, self.tensor(o.up, w * r), t, r, w);
        // low = silu(pre), pre = (normed · down) / hc.
        let mut d_pre = Aligned::to_overwrite(t * r);
        d_pre
            .par_chunks_mut(r)
            .zip(d_low.par_chunks(r).zip(c.pre.par_chunks(r)))
            .for_each(|(d_pre, (d_low, pre))| {
                vector::map(d_pre, [d_low, pre], |[dl, p]| {
                    let s = p.sigmoid();
                    dl * s * (one + p * (one - s)) * iv
                });
            });
        // The down projection and the inject together, as in the forward:
        // one product for their gradients and one for `normed`'s.
        let inject = o.inject.zip(d_inject);
        let joined_w = self.joined(o.down, inject.map(|(inj, _)| inj));
        let width = joined_w.len() / w;
        let d_joined = match inject {
            None => d_pre,
            Some((_, d_inj)) => {
                let mut joined = Aligned::to_overwrite(t * width);
                joined
                    .par_chunks_mut(width)
                    .zip(d_pre.par_chunks(r).zip(d_inj.par_chunks(hc)))
                    .for_each(|(joined, (p, j))| {
                        joined[..r].copy_from_slice(p);
                        joined[r..].copy_from_slice(j);
                    });
                joined
            }
        };
        let mut g_joined = Aligned::zeros(width * w);
        matmul_add_dw(&mut g_joined, &d_joined, &c.normed, t, w, width);
        let add = |dst: &mut [f32], src: &[f32]| {
            dst.par_chunks_mut(w)
                .zip(src.par_chunks(w))
                .for_each(|(d, s)| vector::update(d, [s], |o, [v]| o + v));
        };
        add(grad_slice(grads, o.down, r * w), &g_joined[..r * w]);
        if let Some((inj, _)) = inject {
            add(grad_slice(grads, inj, hc * w), &g_joined[r * w..]);
        }
        model::matmul_add_dx_here(&mut d_normed, &d_joined, &joined_w, t, w, width);
        // The grouped norm: each stream normed alone, one gamma across all.
        // Blocks of `NORM_ROWS` tokens side by side, each giving its rows'
        // input gradient and its share of the gamma's gradient, summed over
        // its tokens in order in the same pass; the shares are then added in
        // block order, so neither depends on the thread count.
        const NORM_ROWS: usize = 32;
        let gamma = self.tensor(m.norm, w);
        let shares: Vec<Vec<f32>> = dx
            .par_chunks_mut(w * NORM_ROWS)
            .enumerate()
            .map(|(block, dx_rows)| {
                let mut share = vec![0.0f32; w];
                for (at, dx_row) in dx_rows.chunks_mut(w).enumerate() {
                    let i = block * NORM_ROWS + at;
                    let (dn_row, x_row) = (&d_normed[i * w..(i + 1) * w], &x[i * w..(i + 1) * w]);
                    for s in 0..hc {
                        let range = s * h..(s + 1) * h;
                        let (xs, dn, g) = (
                            &x_row[range.clone()],
                            &dn_row[range.clone()],
                            &gamma[range.clone()],
                        );
                        let sc = c.scales[i * hc + s];
                        let inner = vector::sum([g, dn, xs], |[g, d, x]| g * d * x);
                        let coeff = V8::splat(sc * sc * sc * inner / h as f32);
                        let sc = V8::splat(sc);
                        vector::update(&mut dx_row[range.clone()], [g, dn, xs], |o, [g, d, x]| {
                            o + (sc * g * d - coeff * x)
                        });
                        vector::update(&mut share[range], [dn, xs], |o, [d, x]| o + d * x * sc);
                    }
                }
                share
            })
            .collect();
        grad_slice(grads, m.norm, w)
            .par_chunks_mut(GAMMA_BLOCK)
            .enumerate()
            .for_each(|(block, out)| {
                let col = block * GAMMA_BLOCK;
                for share in &shares {
                    let share = &share[col..col + out.len()];
                    vector::update(out, [share], |o, [s]| o + s);
                }
            });
    }

    /// The out-mix: `x` (`[t, wide]`) with `sub` (`[t, hidden]`) added into
    /// every stream with weight `2·sigmoid(inject / hc)`, written into a new
    /// buffer in one pass. A plain residual adds `sub` as it is.
    fn combined(&self, x: &[f32], sub: &[f32], inject: &[f32]) -> Aligned {
        let (h, hc, w) = (self.cfg.hidden, self.cfg.hc, self.cfg.wide());
        let mut out = Aligned::to_overwrite(x.len());
        if self.cfg.arch != Arch::Qwen4Exp {
            out.par_chunks_mut(h)
                .zip(x.par_chunks(h).zip(sub.par_chunks(h)))
                .for_each(|(row, (x, sub))| vector::map(row, [x, sub], |[o, v]| o + v));
            return out;
        }
        out.par_chunks_mut(w)
            .zip(x.par_chunks(w))
            .enumerate()
            .for_each(|(i, (row, x_row))| {
                let sub = &sub[i * h..(i + 1) * h];
                for s in 0..hc {
                    let wgt = V8::splat(2.0 * sigmoid(inject[i * hc + s] / hc as f32));
                    vector::map(
                        &mut row[s * h..(s + 1) * h],
                        [&x_row[s * h..(s + 1) * h], sub],
                        |[o, v]| wgt.mul_add(v, o),
                    );
                }
            });
        out
    }

    /// The out-mix's backward: the gradients of the sub-layer's output and
    /// of the raw out-mix weights. The streams' own gradient passes through
    /// unchanged, and is the sub-layer's own for a plain residual.
    fn combine_backward(
        &self,
        dx: &[f32],
        sub: &[f32],
        inject: &[f32],
        t: usize,
    ) -> (Aligned, Aligned) {
        if self.cfg.arch != Arch::Qwen4Exp {
            return (Aligned::from_slice(dx), Aligned::zeros(0));
        }
        let (h, hc, w) = (self.cfg.hidden, self.cfg.hc, self.cfg.wide());
        let mut d_sub = Aligned::zeros(t * h);
        let mut d_inject = Aligned::to_overwrite(t * hc);
        d_sub
            .par_chunks_mut(h)
            .zip(d_inject.par_chunks_mut(hc))
            .enumerate()
            .for_each(|(i, (ds, di))| {
                let sub = &sub[i * h..(i + 1) * h];
                for s in 0..hc {
                    let sg = sigmoid(inject[i * hc + s] / hc as f32);
                    let wgt = V8::splat(2.0 * sg);
                    let row = &dx[i * w + s * h..i * w + (s + 1) * h];
                    vector::update(ds, [row], |o, [v]| wgt.mul_add(v, o));
                    let dot = vector::sum([row, sub], |[v, u]| v * u);
                    di[s] = dot * 2.0 * sg * (1.0 - sg) / hc as f32;
                }
            });
        (d_sub, d_inject)
    }

    /// How attention's heads are rotated.
    fn rotation(&self) -> Rotation {
        let cfg = &self.cfg;
        let factors = self
            .layout
            .rope_factors
            .map(|at| self.tensor(at, cfg.rope_dim / 2));
        Rotation::new(
            cfg.rope_dim,
            cfg.rope_base,
            factors,
            cfg.arch == Arch::Llama,
        )
    }

    /// Full attention over `x` (`[t, hidden]`).
    fn attn_forward(&self, o: FullOffsets, x: &[f32], t: usize) -> (Aligned, AttnCache) {
        let cfg = &self.cfg;
        let (h, qd, kvd, hd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let shape = cfg.attention();
        // `attn_q` gives each head its query and, beside it, its output
        // gate: `[Q(head_dim), gate(head_dim)]` per head.
        let width = if o.gated { 2 * qd } else { qd };
        let mut joint = Aligned::to_overwrite(t * width);
        let mut k = Aligned::to_overwrite(t * kvd);
        let mut v = Aligned::to_overwrite(t * kvd);
        self.weight(o.wq, width * h)
            .forward(&mut joint, x, t, h, width);
        self.weight(o.wk, kvd * h).forward(&mut k, x, t, h, kvd);
        self.weight(o.wv, kvd * h).forward(&mut v, x, t, h, kvd);
        if let Some([bq, bk, bv]) = o.bias {
            add_bias(&mut joint, self.tensor(bq, width));
            add_bias(&mut k, self.tensor(bk, kvd));
            add_bias(&mut v, self.tensor(bv, kvd));
        }
        let (q, q_gate) = if o.gated {
            let mut q = Aligned::to_overwrite(t * qd);
            let mut q_gate = Aligned::to_overwrite(t * qd);
            joint
                .par_chunks(2 * hd)
                .zip(q.par_chunks_mut(hd).zip(q_gate.par_chunks_mut(hd)))
                .for_each(|(pair, (qh, gh))| {
                    qh.copy_from_slice(&pair[..hd]);
                    gh.copy_from_slice(&pair[hd..]);
                });
            (q, q_gate)
        } else {
            (joint, Aligned::zeros(0))
        };
        // What the norms' backward reads is kept only where there are norms.
        let none = || Aligned::zeros(0);
        let (q, mut q_rope, q_rms, k, mut k_rope, k_rms) = match o.qk_norm {
            Some([qn, kn]) => {
                let (q_rope, q_rms) =
                    model::rmsnorm_forward(&q, self.tensor(qn, hd), t * cfg.heads, hd, cfg.eps);
                let (k_rope, k_rms) =
                    model::rmsnorm_forward(&k, self.tensor(kn, hd), t * cfg.kv_heads, hd, cfg.eps);
                (q, q_rope, q_rms, k, k_rope, k_rms)
            }
            None => (none(), q, none(), none(), k, none()),
        };
        let rotation = self.rotation();
        rotate(&mut q_rope, cfg.heads, hd, &rotation, false);
        rotate(&mut k_rope, cfg.kv_heads, hd, &rotation, false);
        let (selection, idx_loss, indexer) = match o.indexer {
            Some(io) => time(Stage::Indexer, || {
                self.indexer_forward(io, x, &q_rope, &k_rope, t)
            }),
            None => Default::default(),
        };
        let (ctx, sel_probs) = match &selection {
            None => (attention(&q_rope, &k_rope, &v, &shape, t), Vec::new()),
            Some(sel) => {
                attention_selected(&q_rope, &k_rope, &v, sel, (cfg.heads, cfg.kv_heads, hd))
            }
        };
        let (ctx, gated) = if o.gated {
            let mut gated = Aligned::zeros(t * qd);
            gated
                .par_chunks_mut(qd)
                .zip(ctx.par_chunks(qd).zip(q_gate.par_chunks(qd)))
                .for_each(|(gated, (ctx, q_gate))| {
                    for ((g, &c), &z) in gated.iter_mut().zip(ctx).zip(q_gate) {
                        *g = c * sigmoid(z);
                    }
                });
            (ctx, gated)
        } else {
            (none(), ctx)
        };
        let mut out = Aligned::to_overwrite(t * h);
        self.weight(o.wo, h * qd)
            .forward(&mut out, &gated, t, qd, h);
        (
            out,
            AttnCache {
                q_pre: q,
                k_pre: k,
                q_rms,
                k_rms,
                q_rope,
                k_rope,
                v,
                ctx,
                q_gate,
                gated,
                selection,
                idx_loss,
                sel_probs,
                indexer,
            },
        )
    }

    /// [`Self::attn_forward`]'s backward: adds the gradient of its input
    /// into `dx`.
    #[allow(clippy::too_many_arguments)]
    fn attn_backward(
        &self,
        o: FullOffsets,
        x: &[f32],
        c: &AttnCache,
        d_out: &[f32],
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let (h, qd, kvd, hd) = (cfg.hidden, cfg.q_dim(), cfg.kv_dim(), cfg.head_dim);
        let shape = cfg.attention();
        let mut d_gated = Aligned::zeros(t * qd);
        self.weight(o.wo, h * qd).backward(
            &mut d_gated,
            self.weight_grad(grads, o.wo, h * qd),
            d_out,
            &c.gated,
            t,
            qd,
            h,
        );
        let (d_ctx, d_q_gate) = if o.gated {
            let mut d_ctx = Aligned::zeros(t * qd);
            let mut d_q_gate = Aligned::zeros(t * qd);
            // A token's row per task: elementwise, so the split changes no bit.
            d_ctx
                .par_chunks_mut(qd)
                .zip(d_q_gate.par_chunks_mut(qd))
                .zip(d_gated.par_chunks(qd))
                .zip(c.q_gate.par_chunks(qd).zip(c.ctx.par_chunks(qd)))
                .for_each(|(((d_ctx, d_q_gate), d_gated), (q_gate, ctx))| {
                    for i in 0..qd {
                        let s = sigmoid(q_gate[i]);
                        d_ctx[i] = d_gated[i] * s;
                        d_q_gate[i] = d_gated[i] * ctx[i] * s * (1.0 - s);
                    }
                });
            (d_ctx, d_q_gate)
        } else {
            (d_gated, Aligned::zeros(0))
        };
        let (mut d_q, mut d_k, d_v) = match &c.selection {
            None => attention_backward(&c.q_rope, &c.k_rope, &c.v, &d_ctx, &shape, t),
            Some(sel) => attention_selected_backward(
                &c.q_rope,
                &c.k_rope,
                &c.v,
                sel,
                &c.sel_probs,
                &d_ctx,
                (cfg.heads, cfg.kv_heads, hd),
            ),
        };
        if let Some(io) = o.indexer {
            time(Stage::IndexerBackward, || {
                self.indexer_backward(io, x, &c.indexer, grads, t)
            });
        }
        let rotation = self.rotation();
        rotate(&mut d_q, cfg.heads, hd, &rotation, true);
        rotate(&mut d_k, cfg.kv_heads, hd, &rotation, true);
        let (d_q_pre, d_k_pre) = match o.qk_norm {
            Some([qn, kn]) => {
                let mut d_q_pre = Aligned::zeros(t * qd);
                model::rmsnorm_backward(
                    &mut d_q_pre,
                    grad_slice(grads, qn, hd),
                    &d_q,
                    &c.q_pre,
                    self.tensor(qn, hd),
                    &c.q_rms,
                    t * cfg.heads,
                    hd,
                );
                let mut d_k_pre = Aligned::zeros(t * kvd);
                model::rmsnorm_backward(
                    &mut d_k_pre,
                    grad_slice(grads, kn, hd),
                    &d_k,
                    &c.k_pre,
                    self.tensor(kn, hd),
                    &c.k_rms,
                    t * cfg.kv_heads,
                    hd,
                );
                (d_q_pre, d_k_pre)
            }
            None => (d_q, d_k),
        };
        let (d_joint, width) = if o.gated {
            let mut d_joint = Aligned::to_overwrite(t * 2 * qd);
            d_joint
                .par_chunks_mut(2 * hd)
                .zip(d_q_pre.par_chunks(hd).zip(d_q_gate.par_chunks(hd)))
                .for_each(|(pair, (dq, dg))| {
                    pair[..hd].copy_from_slice(dq);
                    pair[hd..].copy_from_slice(dg);
                });
            (d_joint, 2 * qd)
        } else {
            (d_q_pre, qd)
        };
        if let Some([bq, bk, bv]) = o.bias {
            bias_backward(grad_slice(grads, bq, width), &d_joint);
            bias_backward(grad_slice(grads, bk, kvd), &d_k_pre);
            bias_backward(grad_slice(grads, bv, kvd), &d_v);
        }
        for (w_at, dy, n) in [
            (o.wq, &d_joint, width),
            (o.wk, &d_k_pre, kvd),
            (o.wv, &d_v, kvd),
        ] {
            let grad = self.weight_grad(grads, w_at, n * h);
            self.weight(w_at, n * h).backward(dx, grad, dy, x, t, h, n);
        }
    }

    /// The sparse-attention indexer over `x` (`[t, hidden]`): which
    /// positions each query attends (`None` while every visible position
    /// fits the budget), and its loss.
    ///
    /// A block's key is the mean of its `ratio` positions' raw keys, normed
    /// and rotated at the block's first position; a query is normed per
    /// head and rotated at its own. A block's score is the sum over heads of
    /// `relu(query · key)`. The loss is the KL divergence from the full
    /// attention's own mass on each complete block (`q_rope`, `k_rope`:
    /// every head's probabilities, averaged over heads, summed over the
    /// block, renormalized) to the softmax of the scores, averaged over the
    /// queries that see a complete block. Its gradient reaches the
    /// indexer's own weights only: the attention is its target, not its
    /// student.
    fn indexer_forward(
        &self,
        o: IndexerOffsets,
        x: &[f32],
        q_rope: &[f32],
        k_rope: &[f32],
        t: usize,
    ) -> (Option<Vec<Vec<usize>>>, f32, IndexerCache) {
        let cfg = &self.cfg;
        let (h, d, nh, r) = (cfg.hidden, cfg.idx_dim, cfg.idx_heads, cfg.ratio);
        let mut keys = Aligned::to_overwrite(t * d);
        matmul(&mut keys, x, self.tensor(o.k, d * h), t, h, d);
        let n_blocks = t / r;
        let mut pooled = Aligned::zeros(n_blocks * d);
        for b in 0..n_blocks {
            for p in b * r..(b + 1) * r {
                for j in 0..d {
                    pooled[b * d + j] += keys[p * d + j] / r as f32;
                }
            }
        }
        let (mut blocks, pooled_rms) =
            model::rmsnorm_forward(&pooled, self.tensor(o.k_norm, d), n_blocks, d, cfg.eps);
        for b in 0..n_blocks {
            rope_at(
                &mut blocks[b * d..(b + 1) * d],
                d,
                cfg.rope_dim,
                cfg.rope_base,
                b * r,
                false,
            );
        }
        let mut q_raw = Aligned::zeros(t * nh * d);
        matmul(&mut q_raw, x, self.tensor(o.q, nh * d * h), t, h, nh * d);
        let (mut queries, q_rms) =
            model::rmsnorm_forward(&q_raw, self.tensor(o.q_norm, d), t * nh, d, cfg.eps);
        queries
            .par_chunks_mut(nh * d)
            .enumerate()
            .for_each(|(i, row)| rope_at(row, d, cfg.rope_dim, cfg.rope_base, i, false));
        let score = |i: usize, b: usize| -> f32 {
            (0..nh)
                .map(|hh| {
                    let qv = &queries[i * nh * d + hh * d..i * nh * d + (hh + 1) * d];
                    let kv = &blocks[b * d..(b + 1) * d];
                    vector::sum([qv, kv], |[a, c]| a * c).max(0.0)
                })
                .sum()
        };

        // The selection, once a query sees more than the budget.
        let budget = cfg.idx_top_k / r;
        let selection = (o.selects && n_blocks > budget).then(|| {
            (0..t)
                .into_par_iter()
                .map(|i| {
                    let visible = i + 1;
                    let scores: Vec<f32> = (0..visible / r).map(|b| score(i, b)).collect();
                    select_positions(&scores, visible, r, budget)
                })
                .collect::<Vec<_>>()
        });

        // The loss, against the full attention's mass per block. A task is
        // `CHUNK` queries: each head's scores against every key up to the
        // chunk's last query are one matrix product, as in the attention,
        // and so are each indexer head's scores against the blocks; the
        // heads are added in head order. The loss's terms are then added in
        // query order.
        const CHUNK: usize = 64;
        let (heads, kv_heads, hd) = (cfg.heads, cfg.kv_heads, cfg.head_dim);
        let (qd, kvd, group) = (heads * hd, kv_heads * hd, heads / kv_heads);
        let scale = V8::splat(1.0 / (hd as f32).sqrt());
        let per_query: Vec<Option<QueryLoss>> = (0..t.div_ceil(CHUNK))
            .into_par_iter()
            .flat_map_iter(|chunk| {
                let first = chunk * CHUNK;
                let last = (first + CHUNK).min(t);
                let (rows, reach, width) = (last - first, last, last / r);
                let mut mass = vec![0.0f32; rows * width];
                let mut probs = Aligned::to_overwrite(rows * reach);
                for hh in 0..heads {
                    let kh = hh / group;
                    task_product(
                        &mut probs,
                        View {
                            data: &q_rope[first * qd + hh * hd..],
                            row: qd,
                            col: 1,
                        },
                        View {
                            data: &k_rope[kh * hd..],
                            row: 1,
                            col: kvd,
                        },
                        rows,
                        reach,
                        hd,
                        false,
                    );
                    for (at, (row, m)) in probs
                        .chunks_exact_mut(reach)
                        .zip(mass.chunks_exact_mut(width))
                        .enumerate()
                    {
                        let seen = first + at + 1;
                        let exps = &mut row[..seen];
                        vector::update(exps, [], |v, []| v * scale);
                        let share = 1.0 / (vector::exp_shifted(exps) * heads as f32);
                        for (b, m) in m[..seen / r].iter_mut().enumerate() {
                            *m += vector::sum([&exps[b * r..(b + 1) * r]], |[e]| e) * share;
                        }
                    }
                }
                let mut scores = vec![0.0f32; rows * width];
                if width > 0 {
                    let mut head = Aligned::to_overwrite(rows * width);
                    for hh in 0..nh {
                        task_product(
                            &mut head,
                            View {
                                data: &queries[first * nh * d + hh * d..],
                                row: nh * d,
                                col: 1,
                            },
                            View {
                                data: &blocks,
                                row: 1,
                                col: d,
                            },
                            rows,
                            width,
                            d,
                            false,
                        );
                        for (s, v) in scores.iter_mut().zip(head.iter()) {
                            *s += v.max(0.0);
                        }
                    }
                }
                (0..rows)
                    .map(|at| {
                        let scored = (first + at + 1) / r;
                        if scored == 0 {
                            return None;
                        }
                        let mass = &mass[at * width..at * width + scored];
                        let mass_sum: f32 = mass.iter().sum();
                        let tgt: Vec<f32> = mass
                            .iter()
                            .map(|m| m / mass_sum.max(f32::MIN_POSITIVE))
                            .collect();
                        let mut p = scores[at * width..at * width + scored].to_vec();
                        let sum = V8::splat(vector::exp_shifted(&mut p));
                        vector::update(&mut p, [], |v, []| v / sum);
                        let terms: Vec<f64> = tgt
                            .iter()
                            .zip(&p)
                            .filter(|&(&a, _)| a > 0.0)
                            .map(|(&a, &b)| (a * (a.ln() - b.max(f32::MIN_POSITIVE).ln())) as f64)
                            .collect();
                        Some((p, tgt, terms))
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut pred = vec![Vec::new(); t];
        let mut target = vec![Vec::new(); t];
        let mut total = 0.0f64;
        let mut counted = 0usize;
        for (i, query) in per_query.into_iter().enumerate() {
            let Some((p, tgt, terms)) = query else {
                continue;
            };
            for term in terms {
                total += term;
            }
            pred[i] = p;
            target[i] = tgt;
            counted += 1;
        }
        let loss = if counted == 0 {
            0.0
        } else {
            cfg.idx_coef * (total / counted as f64) as f32
        };
        (
            selection,
            loss,
            IndexerCache {
                pooled,
                pooled_rms,
                blocks,
                q_raw,
                q_rms,
                queries,
                pred,
                target,
                counted,
            },
        )
    }

    /// The indexer loss's gradient, into the indexer's own weights.
    fn indexer_backward(
        &self,
        o: IndexerOffsets,
        x: &[f32],
        c: &IndexerCache,
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let (h, d, nh, r) = (cfg.hidden, cfg.idx_dim, cfg.idx_heads, cfg.ratio);
        if c.counted == 0 {
            return;
        }
        let n_blocks = t / r;
        let unit = cfg.idx_coef / c.counted as f32;
        let mut d_queries = Aligned::zeros(t * nh * d);
        let mut d_blocks = Aligned::zeros(n_blocks * d);
        // Each query's own gradient, the queries side by side, and which of
        // its scores passed the ReLU.
        let passed: Vec<Vec<bool>> = d_queries
            .par_chunks_mut(nh * d)
            .enumerate()
            .map(|(i, dq)| {
                let mut passed = vec![false; c.pred[i].len() * nh];
                for (b, (&p, &tg)) in c.pred[i].iter().zip(&c.target[i]).enumerate() {
                    let ds = V8::splat(unit * (p - tg));
                    let kv = &c.blocks[b * d..(b + 1) * d];
                    for hh in 0..nh {
                        let at = i * nh * d + hh * d;
                        let qv = &c.queries[at..at + d];
                        if vector::sum([qv, kv], |[a, k]| a * k) > 0.0 {
                            passed[b * nh + hh] = true;
                            vector::update(&mut dq[hh * d..(hh + 1) * d], [kv], |o, [k]| {
                                ds.mul_add(k, o)
                            });
                        }
                    }
                }
                passed
            })
            .collect();
        // Each block's gradient, the blocks side by side, its terms in
        // query order and within a query in head order.
        d_blocks.par_chunks_mut(d).enumerate().for_each(|(b, db)| {
            for (i, ((pred, target), passed)) in
                c.pred.iter().zip(&c.target).zip(&passed).enumerate()
            {
                let (Some(&p), Some(&tg)) = (pred.get(b), target.get(b)) else {
                    continue;
                };
                let ds = V8::splat(unit * (p - tg));
                for hh in 0..nh {
                    if passed[b * nh + hh] {
                        let at = i * nh * d + hh * d;
                        vector::update(db, [&c.queries[at..at + d]], |o, [q]| ds.mul_add(q, o));
                    }
                }
            }
        });
        d_queries
            .par_chunks_mut(nh * d)
            .enumerate()
            .for_each(|(i, row)| rope_at(row, d, cfg.rope_dim, cfg.rope_base, i, true));
        let mut d_q_raw = Aligned::zeros(t * nh * d);
        model::rmsnorm_backward(
            &mut d_q_raw,
            grad_slice(grads, o.q_norm, d),
            &d_queries,
            &c.q_raw,
            self.tensor(o.q_norm, d),
            &c.q_rms,
            t * nh,
            d,
        );
        matmul_add_dw(
            grad_slice(grads, o.q, nh * d * h),
            &d_q_raw,
            x,
            t,
            h,
            nh * d,
        );
        for b in 0..n_blocks {
            rope_at(
                &mut d_blocks[b * d..(b + 1) * d],
                d,
                cfg.rope_dim,
                cfg.rope_base,
                b * r,
                true,
            );
        }
        let mut d_pooled = Aligned::zeros(n_blocks * d);
        model::rmsnorm_backward(
            &mut d_pooled,
            grad_slice(grads, o.k_norm, d),
            &d_blocks,
            &c.pooled,
            self.tensor(o.k_norm, d),
            &c.pooled_rms,
            n_blocks,
            d,
        );
        let mut d_keys = Aligned::zeros(t * d);
        for b in 0..n_blocks {
            for p in b * r..(b + 1) * r {
                for j in 0..d {
                    d_keys[p * d + j] = d_pooled[b * d + j] / r as f32;
                }
            }
        }
        matmul_add_dw(grad_slice(grads, o.k, d * h), &d_keys, x, t, h, d);
    }

    /// The n-gram hash embedding added into the streams `x` (`[t, wide]`):
    ///
    /// ```text
    /// e      = the hashed rows of every head, side by side      [hidden]
    /// key    = gnorm(e · key);  query = gnorm(x)                 [wide]
    /// gate_c = ple_gate(key_c · query_c / sqrt(hidden))          per stream
    /// g_c    = (e · value) · gate_c
    /// x_c   += g_c + silu(dilated causal conv(gnorm(g))_c)
    /// ```
    ///
    /// `gnorm` normalizes each stream alone with a gamma across all of
    /// them; the convolution's taps are `ngram` positions apart, the last
    /// on the current token. The engine's `forward_ple`.
    fn ple_forward(&self, p: &PleConfig, o: PleOffsets, x: &[f32], tokens: &[u32]) -> PleCache {
        let cfg = &self.cfg;
        let (t, h, hc, w) = (tokens.len(), cfg.hidden, cfg.hc, cfg.wide());
        let hd = h / p.heads();
        let table = self.layout.ple_table.expect("a PLE block has a table");
        let rows = p.hash(tokens);
        let mut embd = Aligned::zeros(t * h);
        embd.par_chunks_mut(h)
            .zip(rows.par_chunks(p.heads()))
            .for_each(|(row, token_rows)| {
                for (head, &r) in token_rows.iter().enumerate() {
                    row[head * hd..(head + 1) * hd].copy_from_slice(&self.table_row(table, hd, r));
                }
            });
        let mut key = Aligned::to_overwrite(t * w);
        let mut value = Aligned::to_overwrite(t * h);
        matmul(&mut key, &embd, self.tensor(o.key, w * h), t, h, w);
        matmul(&mut value, &embd, self.tensor(o.value, h * h), t, h, h);
        let (key_n, key_s) = grouped_norm(&key, self.tensor(o.norm_key, w), hc, h, cfg.eps);
        let (query, query_s) = grouped_norm(x, self.tensor(o.norm_query, w), hc, h, cfg.eps);
        let scale = 1.0 / (h as f32).sqrt();
        // A token at a time, the tokens side by side.
        let mut score = vec![0.0f32; t * hc];
        let mut gated = Aligned::zeros(t * w);
        score
            .par_chunks_mut(hc)
            .zip(gated.par_chunks_mut(w))
            .enumerate()
            .for_each(|(i, (score, gated))| {
                for c in 0..hc {
                    let at = i * w + c * h;
                    let s: f32 = key_n[at..at + h]
                        .iter()
                        .zip(&query[at..at + h])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale;
                    score[c] = s;
                    let gate = ple_gate(s);
                    for (g, &v) in gated[c * h..(c + 1) * h].iter_mut().zip(&value[i * h..]) {
                        *g = v * gate;
                    }
                }
            });
        let (normed, normed_s) = grouped_norm(&gated, self.tensor(o.norm_conv, w), hc, h, cfg.eps);
        let (kw, dil) = (p.kernel, p.ngram);
        let taps = taps_first(self.tensor(o.conv, w * kw), w, kw);
        // Each channel's taps in order, the tokens side by side.
        let mut conv = Aligned::zeros(t * w);
        conv.par_chunks_mut(w).enumerate().for_each(|(i, row)| {
            for (k, tap) in taps.chunks_exact(w).enumerate() {
                if let Some(src) = i.checked_sub((kw - 1 - k) * dil) {
                    let m = &normed[src * w..(src + 1) * w];
                    for ((o, &wt), &m) in row.iter_mut().zip(tap).zip(m) {
                        *o += wt * m;
                    }
                }
            }
        });
        let mut out = Aligned::from_slice(x);
        out.par_chunks_mut(w)
            .zip(gated.par_chunks(w).zip(conv.par_chunks(w)))
            .for_each(|(out, (gated, conv))| {
                for ((o, &g), &cv) in out.iter_mut().zip(gated).zip(conv) {
                    *o += g + silu(cv);
                }
            });
        PleCache {
            rows,
            embd,
            key,
            value,
            key_n,
            key_s,
            query,
            query_s,
            score,
            gated,
            normed,
            normed_s,
            conv,
            out,
        }
    }

    /// [`Self::ple_forward`]'s backward: `d` is the gradient of its output
    /// streams on the way in, and of its input streams on the way out.
    #[allow(clippy::too_many_arguments)]
    fn ple_backward(
        &self,
        p: &PleConfig,
        o: PleOffsets,
        x: &[f32],
        c: &PleCache,
        d: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let (h, hc, w) = (cfg.hidden, cfg.hc, cfg.wide());
        let hd = h / p.heads();
        let (kw, dil) = (p.kernel, p.ngram);
        // x_out = x + gated + silu(conv(normed)): `d` passes straight through.
        let mut d_gated = Aligned::from_slice(d);
        let mut d_conv = Aligned::zeros(t * w);
        d_conv
            .par_chunks_mut(w)
            .zip(d.par_chunks(w).zip(c.conv.par_chunks(w)))
            .for_each(|(d_conv, (d, conv))| {
                for ((dc, &dv), &v) in d_conv.iter_mut().zip(d).zip(conv) {
                    let s = sigmoid(v);
                    *dc = dv * s * (1.0 + v * (1.0 - s));
                }
            });
        // Token `i` reads row `i − (kw − 1 − k)·dil` through tap `k`. The
        // input's gradient gathered a row at a time from the later tokens,
        // the latest first; the kernel's in blocks of channels side by
        // side, over the tokens in order. The sums' order is the one a
        // single pass over the tokens gives.
        let taps = taps_first(self.tensor(o.conv, w * kw), w, kw);
        let mut d_normed = Aligned::zeros(t * w);
        d_normed
            .par_chunks_mut(w)
            .enumerate()
            .for_each(|(src, d_normed)| {
                for k in (0..kw).rev() {
                    let i = src + (kw - 1 - k) * dil;
                    if i < t {
                        let g = &d_conv[i * w..(i + 1) * w];
                        for ((o, &wt), &g) in d_normed.iter_mut().zip(&taps[k * w..]).zip(g) {
                            *o += wt * g;
                        }
                    }
                }
            });
        grad_slice(grads, o.conv, w * kw)
            .par_chunks_mut(CONV_BLOCK * kw)
            .enumerate()
            .for_each(|(block, d_kernel)| {
                let (c0, width) = (block * CONV_BLOCK, d_kernel.len() / kw);
                for i in 0..t {
                    let g = &d_conv[i * w + c0..i * w + c0 + width];
                    for k in 0..kw {
                        if let Some(src) = i.checked_sub((kw - 1 - k) * dil) {
                            let m = &c.normed[src * w + c0..src * w + c0 + width];
                            for (cc, (&m, &g)) in m.iter().zip(g).enumerate() {
                                d_kernel[cc * kw + k] += m * g;
                            }
                        }
                    }
                }
            });
        let gamma = self.tensor(o.norm_conv, w).to_vec();
        grouped_norm_backward(
            &mut d_gated,
            grad_slice(grads, o.norm_conv, w),
            &d_normed,
            &c.gated,
            &gamma,
            &c.normed_s,
            (hc, h),
        );
        // gated_c = value · gate(score_c).
        let scale = 1.0 / (h as f32).sqrt();
        let mut d_value = Aligned::zeros(t * h);
        let mut d_key_n = Aligned::zeros(t * w);
        let mut d_query = Aligned::zeros(t * w);
        d_value
            .par_chunks_mut(h)
            .zip(d_key_n.par_chunks_mut(w).zip(d_query.par_chunks_mut(w)))
            .enumerate()
            .for_each(|(i, (d_value, (d_key_n, d_query)))| {
                for cc in 0..hc {
                    let at = i * w + cc * h;
                    let s = c.score[i * hc + cc];
                    let gate = ple_gate(s);
                    let mut dot = 0.0f32;
                    for j in 0..h {
                        d_value[j] += d_gated[at + j] * gate;
                        dot += d_gated[at + j] * c.value[i * h + j];
                    }
                    let ds = dot * ple_gate_grad(s) * scale;
                    for j in 0..h {
                        d_key_n[cc * h + j] = ds * c.query[at + j];
                        d_query[cc * h + j] = ds * c.key_n[at + j];
                    }
                }
            });
        let gamma_q = self.tensor(o.norm_query, w).to_vec();
        grouped_norm_backward(
            d,
            grad_slice(grads, o.norm_query, w),
            &d_query,
            x,
            &gamma_q,
            &c.query_s,
            (hc, h),
        );
        let gamma_k = self.tensor(o.norm_key, w).to_vec();
        let mut d_key = Aligned::zeros(t * w);
        grouped_norm_backward(
            &mut d_key,
            grad_slice(grads, o.norm_key, w),
            &d_key_n,
            &c.key,
            &gamma_k,
            &c.key_s,
            (hc, h),
        );
        let mut d_embd = Aligned::zeros(t * h);
        matmul_add_dw(grad_slice(grads, o.key, w * h), &d_key, &c.embd, t, h, w);
        matmul_add_dx(&mut d_embd, &d_key, self.tensor(o.key, w * h), t, h, w);
        matmul_add_dw(
            grad_slice(grads, o.value, h * h),
            &d_value,
            &c.embd,
            t,
            h,
            h,
        );
        matmul_add_dx(&mut d_embd, &d_value, self.tensor(o.value, h * h), t, h, h);
        let table = self.layout.ple_table.expect("a PLE block has a table");
        if in_file(table) {
            return;
        }
        let table = grad_slice(grads, table, p.rows() * hd);
        for (i, token_rows) in c.rows.chunks(p.heads()).enumerate() {
            for (head, &r) in token_rows.iter().enumerate() {
                for j in 0..hd {
                    table[r * hd + j] += d_embd[i * h + head * hd + j];
                }
            }
        }
    }

    /// The gated delta rule over `x` (`[t, hidden]`):
    ///
    /// ```text
    /// [q|k|v] = silu(causal depthwise conv(x · qkv))
    /// q, k    = per key head: x / max(|x|, eps); q also × 1/sqrt(dim)
    /// beta    = sigmoid(x · beta);  decay = exp(softplus(x · alpha + dt) · A)
    /// per value head, its state S [dim, dim] from zero:
    ///     S ← decay·S;  d ← beta·(v − kᵀS);  S ← S + k dᵀ;  o ← qᵀS
    /// out     = (rmsnorm(o) per head · norm) ⊙ gate(x · gate) · out
    /// ```
    ///
    /// with `A = −exp(A_log)`, and value head `h` reading key head
    /// `h mod k_heads` (the heads tiled). The engine's `qwen_hybrid`
    /// recurrence, token for token.
    fn delta_forward(&self, o: LinearOffsets, x: &[f32], t: usize) -> (Aligned, DeltaCache) {
        let cfg = &self.cfg;
        let (h, ch, kd, vd) = (cfg.hidden, cfg.channels(), cfg.key_dim(), cfg.value_dim());
        let (nk, nv, dim, kw) = (cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_dim, cfg.conv);
        let mut mixed = Aligned::to_overwrite(t * ch);
        let mut z = Aligned::to_overwrite(t * vd);
        let mut braw = Aligned::to_overwrite(t * nv);
        let mut alpha = Aligned::to_overwrite(t * nv);
        self.weight(o.qkv, ch * h).forward(&mut mixed, x, t, h, ch);
        self.weight(o.gate, vd * h).forward(&mut z, x, t, h, vd);
        narrow_product(&mut braw, x, self.tensor(o.beta, nv * h), t, h, nv);
        narrow_product(&mut alpha, x, self.tensor(o.alpha, nv * h), t, h, nv);

        // The causal convolution: the kernel's last tap weighs the current
        // token, and positions before the sequence read as zero. Each
        // channel's taps in order.
        let taps = taps_first(self.tensor(o.conv, ch * kw), ch, kw);
        let mut conv = Aligned::to_overwrite(t * ch);
        conv.par_chunks_mut(ch).enumerate().for_each(|(i, row)| {
            row.fill(0.0);
            for (j, tap) in taps.chunks_exact(ch).enumerate() {
                if let Some(src) = (i + j + 1).checked_sub(kw) {
                    let m = &mixed[src * ch..(src + 1) * ch];
                    vector::update(row, [tap, m], |o, [w, m]| w.mul_add(m, o));
                }
            }
        });
        let scale = 1.0 / (dim as f32).sqrt();
        let mut q = Aligned::to_overwrite(t * kd);
        let mut k = Aligned::to_overwrite(t * kd);
        let mut v = Aligned::to_overwrite(t * vd);
        let mut q_len = Aligned::zeros(t * nk);
        let mut k_len = Aligned::zeros(t * nk);
        q.par_chunks_mut(kd)
            .zip(k.par_chunks_mut(kd))
            .zip(v.par_chunks_mut(vd))
            .zip(q_len.par_chunks_mut(nk).zip(k_len.par_chunks_mut(nk)))
            .zip(conv.par_chunks(ch))
            .for_each(|((((q, k), v), (q_len, k_len)), row)| {
                vector::map(q, [&row[..kd]], |[c]| silu8(c));
                vector::map(k, [&row[kd..2 * kd]], |[c]| silu8(c));
                vector::map(v, [&row[2 * kd..]], |[c]| silu8(c));
                for head in 0..nk {
                    let r = head * dim..(head + 1) * dim;
                    q_len[head] = l2_normalize(&mut q[r.clone()], cfg.eps);
                    k_len[head] = l2_normalize(&mut k[r.clone()], cfg.eps);
                    for v in &mut q[r] {
                        *v *= scale;
                    }
                }
            });
        let a_log = self.tensor(o.a_log, nv);
        let dt = self.tensor(o.dt, nv);
        let mut beta = Aligned::zeros(t * nv);
        let mut g = Aligned::zeros(t * nv);
        beta.par_chunks_mut(nv)
            .zip(g.par_chunks_mut(nv))
            .zip(braw.par_chunks(nv).zip(alpha.par_chunks(nv)))
            .for_each(|((beta, g), (braw, alpha))| {
                for hv in 0..nv {
                    beta[hv] = sigmoid(braw[hv]);
                    g[hv] = alpha[hv] + dt[hv];
                }
            });

        // The recurrence, a value head at a time in its chunked form; the
        // state before every chunk is kept for the backward.
        let chunk = cfg.chunk.max(1);
        let heads: Vec<(Vec<f32>, Aligned)> = time(Stage::DeltaRecurrence, || {
            (0..nv)
                .into_par_iter()
                .map(|hv| {
                    let hk = hv % nk;
                    let (beta, log_decay) = head_gates(&beta, &g, a_log[hv], hv, nv);
                    let x = HeadIn {
                        q: &q[hk * dim..],
                        k: &k[hk * dim..],
                        qk_row: kd,
                        v: &v[hv * dim..],
                        v_row: vd,
                        beta: &beta,
                        log_decay: &log_decay,
                        dim,
                        chunk,
                    };
                    let mut out = vec![0.0f32; t * dim];
                    let mut states = Aligned::to_overwrite(x.chunks() * dim * dim);
                    delta_head_forward(&x, &mut out, &mut states);
                    (out, states)
                })
                .collect()
        });
        let mut o_all = Aligned::to_overwrite(t * vd);
        o_all.par_chunks_mut(vd).enumerate().for_each(|(i, row)| {
            for (hv, (out, _)) in heads.iter().enumerate() {
                row[hv * dim..(hv + 1) * dim].copy_from_slice(&out[i * dim..(i + 1) * dim]);
            }
        });
        let checkpoints: Vec<Aligned> = heads.into_iter().map(|(_, states)| states).collect();

        // The gated norm, per head, and the output projection.
        let (o_normed, o_rms) =
            model::rmsnorm_forward(&o_all, self.tensor(o.norm, dim), t * nv, dim, cfg.eps);
        let gate = cfg.output_gate();
        let mut y = Aligned::to_overwrite(t * vd);
        y.par_chunks_mut(vd)
            .zip(o_normed.par_chunks(vd).zip(z.par_chunks(vd)))
            .for_each(|(y, (o_normed, z))| {
                vector::map(y, [o_normed, z], |[n, z]| n * gate.value(z));
            });
        let mut out = Aligned::to_overwrite(t * h);
        self.weight(o.out, h * vd).forward(&mut out, &y, t, vd, h);
        (
            out,
            DeltaCache {
                mixed,
                conv,
                q_len,
                k_len,
                q,
                k,
                v,
                beta,
                g,
                o: o_all,
                o_rms,
                o_normed,
                z,
                y,
                checkpoints,
            },
        )
    }

    /// [`Self::delta_forward`]'s backward: adds the gradient of its input
    /// into `dx`. The recurrence is run back a chunk at a time from the
    /// state kept before the chunk.
    #[allow(clippy::too_many_arguments)]
    fn delta_backward(
        &self,
        o: LinearOffsets,
        x: &[f32],
        c: &DeltaCache,
        d_out: &[f32],
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let (h, ch, kd, vd) = (cfg.hidden, cfg.channels(), cfg.key_dim(), cfg.value_dim());
        let (nk, nv, dim, kw) = (cfg.ssm_k_heads, cfg.ssm_v_heads, cfg.ssm_dim, cfg.conv);

        // The output projection, the gate and the per-head norm.
        let mut d_y = Aligned::zeros(t * vd);
        self.weight(o.out, h * vd).backward(
            &mut d_y,
            self.weight_grad(grads, o.out, h * vd),
            d_out,
            &c.y,
            t,
            vd,
            h,
        );
        let mut d_normed = Aligned::to_overwrite(t * vd);
        let gate = cfg.output_gate();
        let mut d_z = Aligned::to_overwrite(t * vd);
        d_normed
            .par_chunks_mut(vd)
            .zip(d_z.par_chunks_mut(vd))
            .enumerate()
            .for_each(|(i, (d_normed, d_z))| {
                let r = i * vd..(i + 1) * vd;
                let (dy, z, n) = (&d_y[r.clone()], &c.z[r.clone()], &c.o_normed[r]);
                vector::map(d_normed, [dy, z], |[d, z]| d * gate.value(z));
                vector::map(d_z, [dy, z, n], |[d, z, n]| gate.through(d * n, z));
            });
        let mut d_o = Aligned::zeros(t * vd);
        model::rmsnorm_backward(
            &mut d_o,
            grad_slice(grads, o.norm, dim),
            &d_normed,
            &c.o,
            self.tensor(o.norm, dim),
            &c.o_rms,
            t * nv,
            dim,
        );

        // Back through time, a value head at a time, a chunk at a time from
        // the state kept before it.
        let chunk = cfg.chunk.max(1);
        let a_log = self.tensor(o.a_log, nv);
        let per_head: Vec<HeadGrads> = time(Stage::DeltaRecurrenceBackward, || {
            (0..nv)
                .into_par_iter()
                .map(|hv| {
                    let hk = hv % nk;
                    let (beta, log_decay) = head_gates(&c.beta, &c.g, a_log[hv], hv, nv);
                    let x = HeadIn {
                        q: &c.q[hk * dim..],
                        k: &c.k[hk * dim..],
                        qk_row: kd,
                        v: &c.v[hv * dim..],
                        v_row: vd,
                        beta: &beta,
                        log_decay: &log_decay,
                        dim,
                        chunk,
                    };
                    delta_head_backward(&x, &c.checkpoints[hv], &d_o[hv * dim..])
                })
                .collect()
        });

        // Each key head's gradient is the sum over the value heads reading
        // it, taken in head order.
        let mut d_q = Aligned::zeros(t * kd);
        let mut d_k = Aligned::zeros(t * kd);
        let mut d_v = Aligned::to_overwrite(t * vd);
        let mut d_braw = Aligned::to_overwrite(t * nv);
        let mut d_g = Aligned::to_overwrite(t * nv);
        // A token at a time; each key head's sum over its value heads in
        // head order.
        d_q.par_chunks_mut(kd)
            .zip(d_k.par_chunks_mut(kd))
            .zip(d_v.par_chunks_mut(vd))
            .zip(d_braw.par_chunks_mut(nv).zip(d_g.par_chunks_mut(nv)))
            .enumerate()
            .for_each(|(i, (((d_q, d_k), d_v), (d_braw, d_g)))| {
                for (hv, gr) in per_head.iter().enumerate() {
                    let hk = hv % nk;
                    let a = -a_log[hv].exp();
                    for j in 0..dim {
                        d_q[hk * dim + j] += gr.q[i * dim + j];
                        d_k[hk * dim + j] += gr.k[i * dim + j];
                        d_v[hv * dim + j] = gr.v[i * dim + j];
                    }
                    let at = i * nv + hv;
                    let b = c.beta[at];
                    d_braw[hv] = gr.beta[i] * b * (1.0 - b);
                    // log decay = softplus(g) · a.
                    let dl = gr.log_decay[i];
                    d_g[hv] = dl * a * softplus_grad(c.g[at]);
                }
            });
        // A head at a time, over the tokens in order: a = −exp(a_log), so
        // da/da_log = a.
        let d_a_log: Vec<f32> = per_head
            .par_iter()
            .enumerate()
            .map(|(hv, gr)| {
                let a = -a_log[hv].exp();
                let mut sum = 0.0f32;
                for (i, &dl) in gr.log_decay.iter().enumerate().take(t) {
                    let at = i * nv + hv;
                    sum += dl * softplus(c.g[at]) * a;
                }
                sum
            })
            .collect();
        for (dst, src) in grad_slice(grads, o.a_log, nv).iter_mut().zip(&d_a_log) {
            *dst += src;
        }
        {
            let d_dt = grad_slice(grads, o.dt, nv);
            for i in 0..t {
                for hv in 0..nv {
                    d_dt[hv] += d_g[i * nv + hv];
                }
            }
        }

        // The normalizations, the silu and the convolution.
        let scale = 1.0 / (dim as f32).sqrt();
        let mut d_act = Aligned::zeros(t * ch);
        d_act.par_chunks_mut(ch).enumerate().for_each(|(i, d_act)| {
            for head in 0..nk {
                let r = i * kd + head * dim..i * kd + (head + 1) * dim;
                // q carries the scale after its normalization.
                let qn: Vec<f32> = c.q[r.clone()].iter().map(|v| v / scale).collect();
                let dqn: Vec<f32> = d_q[r.clone()].iter().map(|v| v * scale).collect();
                l2_normalize_backward(
                    &dqn,
                    &qn,
                    c.q_len[i * nk + head],
                    cfg.eps,
                    &mut d_act[head * dim..(head + 1) * dim],
                );
                l2_normalize_backward(
                    &d_k[r.clone()],
                    &c.k[r],
                    c.k_len[i * nk + head],
                    cfg.eps,
                    &mut d_act[kd + head * dim..kd + (head + 1) * dim],
                );
            }
            d_act[2 * kd..].copy_from_slice(&d_v[i * vd..(i + 1) * vd]);
        });
        let mut d_conv = Aligned::to_overwrite(t * ch);
        d_conv
            .par_chunks_mut(ch)
            .zip(d_act.par_chunks(ch).zip(c.conv.par_chunks(ch)))
            .for_each(|(d_conv, (d_act, conv))| {
                let one = V8::splat(1.0);
                vector::map(d_conv, [d_act, conv], |[da, cv]| {
                    let s = cv.sigmoid();
                    da * s * (one + cv * (one - s))
                });
            });
        // Token `i` reads rows `i + 1 − kw ..= i` through taps `0..kw`. The
        // input's gradient gathered a row at a time, from the later tokens
        // in order; the kernel's a channel at a time, over the tokens in
        // order.
        let taps = taps_first(self.tensor(o.conv, ch * kw), ch, kw);
        let mut d_mixed = Aligned::zeros(t * ch);
        d_mixed
            .par_chunks_mut(ch)
            .enumerate()
            .for_each(|(src, d_mixed)| {
                for i in src..(src + kw).min(t) {
                    let tap = &taps[(src + kw - 1 - i) * ch..][..ch];
                    let g = &d_conv[i * ch..(i + 1) * ch];
                    vector::update(d_mixed, [tap, g], |o, [w, g]| w.mul_add(g, o));
                }
            });
        // Blocks of channels side by side, so each token's row is read
        // along rather than one channel down every row; each tap's sums a
        // row of the block, added into the kernel's gradient at the end.
        grad_slice(grads, o.conv, ch * kw)
            .par_chunks_mut(CONV_BLOCK * kw)
            .enumerate()
            .for_each(|(block, d_kernel)| {
                let (c0, width) = (block * CONV_BLOCK, d_kernel.len() / kw);
                let mut sums = vec![0.0f32; kw * width];
                for i in 0..t {
                    let g = &d_conv[i * ch + c0..i * ch + c0 + width];
                    for (j, sum) in sums.chunks_exact_mut(width).enumerate() {
                        if let Some(src) = (i + j + 1).checked_sub(kw) {
                            let m = &c.mixed[src * ch + c0..src * ch + c0 + width];
                            vector::update(sum, [m, g], |o, [m, g]| m.mul_add(g, o));
                        }
                    }
                }
                for (j, sum) in sums.chunks_exact(width).enumerate() {
                    for (cc, &s) in sum.iter().enumerate() {
                        d_kernel[cc * kw + j] += s;
                    }
                }
            });

        // The four projections of the input.
        for (w_at, dy, n) in [
            (o.qkv, &d_mixed, ch),
            (o.gate, &d_z, vd),
            (o.beta, &d_braw, nv),
            (o.alpha, &d_g, nv),
        ] {
            let grad = self.weight_grad(grads, w_at, n * h);
            self.weight(w_at, n * h).backward(dx, grad, dy, x, t, h, n);
        }
    }

    /// The routed feed-forward over `x` (`[t, hidden]`): a softmax router,
    /// the top `experts_used` experts by probability (ties to the lower
    /// index) weighted by their probabilities renormalized over the chosen
    /// ones, each a SwiGLU; plus a shared SwiGLU expert gated per token by
    /// `sigmoid(x · shared_gate)`. The engine's `MoeFfn`.
    fn moe_forward(&self, m: MoeOffsets, x: &[f32], t: usize) -> (Aligned, MoeCache) {
        let cfg = &self.cfg;
        let (h, ne, k) = (cfg.hidden, cfg.experts, cfg.experts_used);
        let mut probs = Aligned::to_overwrite(t * ne);
        matmul(&mut probs, x, self.tensor(m.router, ne * h), t, h, ne);
        let (chosen, sums): (Vec<Vec<(usize, f32)>>, Vec<f32>) = probs
            .par_chunks_mut(ne)
            .map(|row| {
                let sum = V8::splat(vector::exp_shifted(row));
                vector::update(row, [], |v, []| v / sum);
                let mut order: Vec<usize> = (0..ne).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                order.truncate(k);
                let sum: f32 = order.iter().map(|&e| row[e]).sum();
                let s = sum.max(WEIGHT_FLOOR);
                (order.into_iter().map(|e| (e, row[e] / s)).collect(), sum)
            })
            .unzip();

        // Each expert's tokens together, in expert order.
        let mut members: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (i, picks) in chosen.iter().enumerate() {
            for (slot, &(e, _)) in picks.iter().enumerate() {
                members[e].push((i, slot));
            }
        }
        let experts: Vec<ExpertCache> =
            time(Stage::MoeExperts, || match self.card_for_experts(t) {
                // Divided between the card and the processor, side by side, in
                // proportion to what each has been measured to manage — or all
                // on the processor, where that has been measured faster.
                Some(card) => {
                    let on_card =
                        split_experts(&members, accel::card_share(accel::Split::ExpertsForward));
                    let mine: Vec<Vec<(usize, usize)>> = (0..ne)
                        .map(|e| {
                            if on_card[e] {
                                members[e].clone()
                            } else {
                                Vec::new()
                            }
                        })
                        .collect();
                    let ((from_card, card_secs), (from_cpu, cpu_secs)) = rayon::join(
                        || timed(|| self.experts_on_card(card, m, x, &mine)),
                        || {
                            timed(|| {
                                (0..ne)
                                    .into_par_iter()
                                    .map(|e| {
                                        (!on_card[e])
                                            .then(|| self.expert_forward(m, x, &members, e))
                                    })
                                    .collect::<Vec<_>>()
                            })
                        },
                    );
                    let rows = |card: bool| {
                        (0..ne)
                            .filter(|&e| on_card[e] == card)
                            .map(|e| members[e].len())
                            .sum()
                    };
                    accel::measured(
                        accel::Split::ExpertsForward,
                        (rows(true), card_secs),
                        (rows(false), cpu_secs),
                    );
                    from_card
                        .into_iter()
                        .zip(from_cpu)
                        .map(|(card, cpu)| cpu.unwrap_or(card))
                        .collect()
                }
                None => (0..ne)
                    .into_par_iter()
                    .map(|e| self.expert_forward(m, x, &members, e))
                    .collect(),
            });

        // The shared expert and its gate.
        let (shared, s_out, s_score) = match m.shared {
            Some(s) => {
                let (s_out, shared) = self.swiglu_forward(s.expert, x, t, cfg.shared_ffn);
                let shared_w = self.tensor(s.gate, h);
                let s_score: Vec<f32> = (0..t)
                    .into_par_iter()
                    .map(|i| {
                        x[i * h..(i + 1) * h]
                            .iter()
                            .zip(shared_w)
                            .map(|(a, b)| a * b)
                            .sum()
                    })
                    .collect();
                (shared, s_out, s_score)
            }
            None => (SwigluCache::default(), Aligned::zeros(0), Vec::new()),
        };

        // Shared expert first, then the routed ones in the order chosen.
        let mut out = Aligned::to_overwrite(t * h);
        let mut position = vec![vec![0usize; k]; t];
        for rows in &members {
            for (r, &(i, slot)) in rows.iter().enumerate() {
                position[i][slot] = r;
            }
        }
        out.par_chunks_mut(h).enumerate().for_each(|(i, dst)| {
            match s_score.get(i) {
                Some(&score) => {
                    let g = sigmoid(score);
                    for (d, &s) in dst.iter_mut().zip(&s_out[i * h..(i + 1) * h]) {
                        *d = g * s;
                    }
                }
                None => dst.fill(0.0),
            }
            for (slot, &(e, wgt)) in chosen[i].iter().enumerate() {
                let r = position[i][slot];
                for (d, &v) in dst.iter_mut().zip(&experts[e].out[r * h..(r + 1) * h]) {
                    *d += wgt * v;
                }
            }
        });

        // The load-balancing term: experts_count · Σ share · mean probability,
        // the share counted over every routing slot.
        let mut share = vec![0.0f32; ne];
        for (e, rows) in members.iter().enumerate() {
            share[e] = rows.len() as f32 / (t * k) as f32;
        }
        let mut mean = vec![0.0f32; ne];
        for row in probs.chunks(ne) {
            for (m_e, &p) in mean.iter_mut().zip(row) {
                *m_e += p / t as f32;
            }
        }
        let aux =
            cfg.aux_coef * ne as f32 * share.iter().zip(&mean).map(|(a, b)| a * b).sum::<f32>();
        (
            out,
            MoeCache {
                probs,
                chosen,
                sums,
                members,
                experts,
                shared,
                s_out,
                s_score,
                share,
                aux,
            },
        )
    }

    /// A SwiGLU of the model's over `x` (`[t, hidden]`), `f` wide inside.
    fn swiglu_forward(
        &self,
        o: SwigluOffsets,
        x: &[f32],
        t: usize,
        f: usize,
    ) -> (Aligned, SwigluCache) {
        let h = self.cfg.hidden;
        let mut gate = Aligned::to_overwrite(t * f);
        let mut up = Aligned::to_overwrite(t * f);
        self.weight(o.gate, f * h).forward(&mut gate, x, t, h, f);
        self.weight(o.up, f * h).forward(&mut up, x, t, h, f);
        let mut act = Aligned::to_overwrite(t * f);
        act.par_chunks_mut(f)
            .zip(gate.par_chunks(f).zip(up.par_chunks(f)))
            .for_each(|(act, (gate, up))| {
                vector::map(act, [gate, up], |[g, u]| g * g.sigmoid() * u);
            });
        let mut out = Aligned::to_overwrite(t * h);
        self.weight(o.down, h * f).forward(&mut out, &act, t, f, h);
        (out, SwigluCache { gate, up, act })
    }

    /// [`Self::swiglu_forward`]'s backward: adds the gradient of its input
    /// into `dx`.
    #[allow(clippy::too_many_arguments)]
    fn swiglu_backward_of(
        &self,
        o: SwigluOffsets,
        x: &[f32],
        c: &SwigluCache,
        d_out: &[f32],
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
        f: usize,
    ) {
        let h = self.cfg.hidden;
        let [g_gate, g_up, g_down] = regions(
            grads,
            [
                self.gradient_of(o.gate, f * h),
                self.gradient_of(o.up, f * h),
                self.gradient_of(o.down, h * f),
            ],
        );
        swiglu_backward(
            (
                self.weight(o.gate, f * h),
                self.weight(o.up, f * h),
                self.weight(o.down, h * f),
            ),
            (g_gate, g_up, g_down),
            (h, f),
            x,
            (&c.gate, &c.up, &c.act),
            d_out,
            dx,
            t,
        );
    }

    /// The shared expert's backward, and its gate's.
    #[allow(clippy::too_many_arguments)]
    fn shared_backward(
        &self,
        o: SharedOffsets,
        x: &[f32],
        c: &MoeCache,
        d_out: &[f32],
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let h = self.cfg.hidden;
        let mut d_s_out = Aligned::to_overwrite(t * h);
        let mut d_score = vec![0.0f32; t];
        d_s_out
            .par_chunks_mut(h)
            .zip(d_score.par_iter_mut())
            .enumerate()
            .for_each(|(i, (d_s_out, d_score))| {
                let g = sigmoid(c.s_score[i]);
                let dy = &d_out[i * h..(i + 1) * h];
                let so = &c.s_out[i * h..(i + 1) * h];
                let gv = V8::splat(g);
                vector::map(d_s_out, [dy], |[y]| y * gv);
                let dot = vector::sum([dy, so], |[y, o]| y * o);
                *d_score = dot * g * (1.0 - g);
            });
        {
            let shared_w = self.tensor(o.gate, h);
            // Each column's gradient summed over the tokens in order, and
            // each token's input gradient on its own row.
            grad_slice(grads, o.gate, h)
                .par_chunks_mut(GAMMA_BLOCK)
                .enumerate()
                .for_each(|(block, d_w)| {
                    let col = block * GAMMA_BLOCK;
                    for (i, &score) in d_score.iter().enumerate() {
                        let (score, at) = (V8::splat(score), i * h + col);
                        vector::update(d_w, [&x[at..at + d_w.len()]], |o, [v]| o + score * v);
                    }
                });
            dx.par_chunks_mut(h)
                .zip(d_score.par_iter())
                .for_each(|(dx, &score)| {
                    for (d, &w) in dx.iter_mut().zip(shared_w) {
                        *d += score * w;
                    }
                });
        }
        let fs = self.cfg.shared_ffn;
        self.swiglu_backward_of(o.expert, x, &c.shared, &d_s_out, dx, grads, t, fs);
    }

    /// [`Self::moe_forward`]'s backward, the load-balancing term's included:
    /// adds the gradient of its input into `dx`. The choice of experts is
    /// held fixed; the gradient reaches the router through the chosen
    /// experts' weights and through the balancing term.
    #[allow(clippy::too_many_arguments)]
    fn moe_backward(
        &self,
        m: MoeOffsets,
        x: &[f32],
        c: &MoeCache,
        d_out: &[f32],
        dx: &mut [f32],
        grads: &mut [f32],
        t: usize,
    ) {
        let cfg = &self.cfg;
        let (h, ne, k, fe) = (cfg.hidden, cfg.experts, cfg.experts_used, cfg.expert_ffn);
        if let Some(shared) = m.shared {
            self.shared_backward(shared, x, c, d_out, dx, grads, t);
        }

        // The routed experts, all at once: each writes only its own
        // matrices' gradients. What they give back for their tokens — the
        // input gradient and each chosen weight's gradient — is added in
        // expert order afterwards, the order one expert at a time adds it.
        let [g_gate, g_up, g_down] = regions(
            grads,
            [
                self.gradient_of(m.gate_exps, ne * fe * h),
                self.gradient_of(m.up_exps, ne * fe * h),
                self.gradient_of(m.down_exps, ne * h * fe),
            ],
        );
        let chunks: Vec<(usize, ExpertGrads<'_>)> = per_expert(g_gate, ne)
            .zip(per_expert(g_up, ne))
            .zip(per_expert(g_down, ne))
            .map(|((a, b), d)| (a, b, d))
            .enumerate()
            .collect();
        let given: Vec<Option<(Aligned, Vec<f32>)>> = time(Stage::MoeExpertsBackward, || {
            match self.card_for_experts(t) {
                // Divided as the forward is, by its own measured rates.
                Some(card) => {
                    let on_card =
                        split_experts(&c.members, accel::card_share(accel::Split::ExpertsBackward));
                    let (card_chunks, cpu_chunks): (Vec<_>, Vec<_>) =
                        chunks.into_iter().partition(|(e, _)| on_card[*e]);
                    let ((from_card, card_secs), (from_cpu, cpu_secs)) = rayon::join(
                        || timed(|| self.experts_backward_on_card(card, m, c, d_out, card_chunks)),
                        || {
                            timed(|| {
                                cpu_chunks
                                    .into_par_iter()
                                    .map(|(e, grads)| {
                                        (e, self.expert_backward(m, c, d_out, e, grads))
                                    })
                                    .collect::<Vec<_>>()
                            })
                        },
                    );
                    let rows = |card: bool| {
                        (0..ne)
                            .filter(|&e| on_card[e] == card)
                            .map(|e| c.members[e].len())
                            .sum()
                    };
                    accel::measured(
                        accel::Split::ExpertsBackward,
                        (rows(true), card_secs),
                        (rows(false), cpu_secs),
                    );
                    let mut given: Vec<Option<(Aligned, Vec<f32>)>> =
                        (0..ne).map(|_| None).collect();
                    for (e, g) in from_card.into_iter().chain(from_cpu) {
                        given[e] = g;
                    }
                    given
                }
                None => chunks
                    .into_par_iter()
                    .map(|(e, grads)| self.expert_backward(m, c, d_out, e, grads))
                    .collect(),
            }
        });
        // Each token's row in each of its experts' lists, then each token's
        // share added in expert order, the tokens side by side.
        let mut row_in = vec![vec![0usize; k]; t];
        for rows in &c.members {
            for (r, &(i, slot)) in rows.iter().enumerate() {
                row_in[i][slot] = r;
            }
        }
        let mut d_weight = vec![vec![0.0f32; k]; t];
        dx.par_chunks_mut(h)
            .zip(d_weight.par_iter_mut())
            .enumerate()
            .for_each(|(i, (dx, d_weight))| {
                let mut picks: Vec<(usize, usize)> = c.chosen[i]
                    .iter()
                    .enumerate()
                    .map(|(slot, &(e, _))| (e, slot))
                    .collect();
                picks.sort_unstable();
                for (e, slot) in picks {
                    let Some((d_xin, dots)) = &given[e] else {
                        continue;
                    };
                    let r = row_in[i][slot];
                    d_weight[slot] = dots[r];
                    vector::update(dx, [&d_xin[r * h..(r + 1) * h]], |o, [v]| o + v);
                }
            });

        // The router: through the renormalized weights, the balancing term,
        // and the softmax.
        let mut d_logits = Aligned::zeros(t * ne);
        let balance = cfg.aux_coef * ne as f32 / t as f32;
        for i in 0..t {
            let p = &c.probs[i * ne..(i + 1) * ne];
            let mut dp: Vec<f32> = c.share.iter().map(|s| balance * s).collect();
            let s = c.sums[i];
            if s > WEIGHT_FLOOR {
                let along: f32 = c.chosen[i]
                    .iter()
                    .zip(&d_weight[i])
                    .map(|(&(_, w), &dw)| w * dw)
                    .sum();
                for (&(e, _), &dw) in c.chosen[i].iter().zip(&d_weight[i]) {
                    dp[e] += (dw - along) / s;
                }
            } else {
                for (&(e, _), &dw) in c.chosen[i].iter().zip(&d_weight[i]) {
                    dp[e] += dw / WEIGHT_FLOOR;
                }
            }
            let inner: f32 = p.iter().zip(&dp).map(|(a, b)| a * b).sum();
            for e in 0..ne {
                d_logits[i * ne + e] = p[e] * (dp[e] - inner);
            }
        }
        matmul_add_dw(grad_slice(grads, m.router, ne * h), &d_logits, x, t, h, ne);
        matmul_add_dx(dx, &d_logits, self.tensor(m.router, ne * h), t, h, ne);
    }

    /// One routed expert's forward on the processor, over its tokens.
    fn expert_forward(
        &self,
        m: MoeOffsets,
        x: &[f32],
        members: &[Vec<(usize, usize)>],
        e: usize,
    ) -> ExpertCache {
        let cfg = &self.cfg;
        let (h, fe) = (cfg.hidden, cfg.expert_ffn);
        let rows = &members[e];
        let m_n = rows.len();
        let mut xin = Aligned::to_overwrite(m_n * h);
        for (r, &(i, _)) in rows.iter().enumerate() {
            xin[r * h..(r + 1) * h].copy_from_slice(&x[i * h..(i + 1) * h]);
        }
        let mut gate = Aligned::to_overwrite(m_n * fe);
        let mut up = Aligned::to_overwrite(m_n * fe);
        if !rows.is_empty() {
            self.weight(m.gate_exps + e * fe * h, fe * h)
                .forward(&mut gate, &xin, m_n, h, fe);
            self.weight(m.up_exps + e * fe * h, fe * h)
                .forward(&mut up, &xin, m_n, h, fe);
        }
        let mut act = Aligned::to_overwrite(m_n * fe);
        vector::map(&mut act, [&gate, &up], |[g, u]| g * g.sigmoid() * u);
        let mut out = Aligned::to_overwrite(m_n * h);
        if !rows.is_empty() {
            self.weight(m.down_exps + e * h * fe, h * fe)
                .forward(&mut out, &act, m_n, fe, h);
        }
        ExpertCache {
            xin,
            gate,
            up,
            act,
            out,
        }
    }

    /// One routed expert's backward on the processor: adds into its own
    /// matrices' gradients, and gives back its tokens' input gradient and
    /// the gradients of their weights.
    fn expert_backward(
        &self,
        m: MoeOffsets,
        c: &MoeCache,
        d_out: &[f32],
        e: usize,
        (g_gate, g_up, g_down): ExpertGrads<'_>,
    ) -> Option<(Aligned, Vec<f32>)> {
        let cfg = &self.cfg;
        let (h, fe) = (cfg.hidden, cfg.expert_ffn);
        let rows = &c.members[e];
        if rows.is_empty() {
            return None;
        }
        let ec = &c.experts[e];
        let m_n = rows.len();
        let mut d_eout = Aligned::to_overwrite(m_n * h);
        let mut dots = vec![0.0f32; m_n];
        for (r, &(i, slot)) in rows.iter().enumerate() {
            let wgt = c.chosen[i][slot].1;
            let dy = &d_out[i * h..(i + 1) * h];
            let eo = &ec.out[r * h..(r + 1) * h];
            let mut dot = 0.0f32;
            for j in 0..h {
                d_eout[r * h + j] = wgt * dy[j];
                dot += dy[j] * eo[j];
            }
            dots[r] = dot;
        }
        let mut d_xin = Aligned::zeros(m_n * h);
        swiglu_backward(
            (
                self.weight(m.gate_exps + e * fe * h, fe * h),
                self.weight(m.up_exps + e * fe * h, fe * h),
                self.weight(m.down_exps + e * h * fe, h * fe),
            ),
            (g_gate, g_up, g_down),
            (h, fe),
            &ec.xin,
            (&ec.gate, &ec.up, &ec.act),
            &d_eout,
            &mut d_xin,
            m_n,
        );
        Some((d_xin, dots))
    }

    /// The card the routed experts of `t` tokens are divided with: none when
    /// there is none worth it, or when their matrices or their rows are more
    /// than one of its buffers holds.
    fn card_for_experts(&self, t: usize) -> Option<&'static accel::Accel> {
        let cfg = &self.cfg;
        let (h, fe) = (cfg.hidden, cfg.expert_ffn);
        let rows = t * cfg.experts_used;
        // The pairs are not given to a card.
        if self.frozen.is_some() {
            return None;
        }
        accel::for_split(rows, fe, h)
            .filter(|card| card.holds(rows * h.max(fe) + cfg.experts * fe * h))
    }

    /// The routed experts' forward on a card: every expert's tokens stacked
    /// in expert order, and each of the three products one dispatch over
    /// all the experts.
    fn experts_on_card(
        &self,
        card: &accel::Accel,
        m: MoeOffsets,
        x: &[f32],
        members: &[Vec<(usize, usize)>],
    ) -> Vec<ExpertCache> {
        let cfg = &self.cfg;
        let (h, ne, fe) = (cfg.hidden, cfg.experts, cfg.expert_ffn);
        let (starts, total) = stack_starts(members);
        let order: Vec<usize> = members.iter().flatten().map(|&(i, _)| i).collect();
        let mut xin = Aligned::to_overwrite(total * h);
        xin.par_chunks_mut(h)
            .zip(order.par_iter())
            .for_each(|(row, &i)| row.copy_from_slice(&x[i * h..(i + 1) * h]));
        let parts = |a_width: usize, b_size: usize, c_width: usize, depth: usize| {
            members
                .iter()
                .enumerate()
                .filter(|(_, rows)| !rows.is_empty())
                .map(|(e, rows)| accel::Part {
                    a: starts[e] * a_width,
                    rows: rows.len(),
                    b: e * b_size,
                    c: starts[e] * c_width,
                    depth,
                })
                .collect::<Vec<_>>()
        };
        let mut gate = Aligned::to_overwrite(total * fe);
        let mut up = Aligned::to_overwrite(total * fe);
        let into = parts(h, fe * h, fe, h);
        for (out, w) in [(&mut gate, m.gate_exps), (&mut up, m.up_exps)] {
            card.grouped(
                out,
                View {
                    data: &xin,
                    row: h,
                    col: 1,
                },
                View {
                    data: self.tensor(w, ne * fe * h),
                    row: 1,
                    col: h,
                },
                fe,
                &into,
                false,
                true,
            );
        }
        let mut act = Aligned::to_overwrite(total * fe);
        act.par_chunks_mut(fe)
            .zip(gate.par_chunks(fe).zip(up.par_chunks(fe)))
            .for_each(|(act, (gate, up))| {
                vector::map(act, [gate, up], |[g, u]| g * g.sigmoid() * u);
            });
        let mut out = Aligned::to_overwrite(total * h);
        card.grouped(
            &mut out,
            View {
                data: &act,
                row: fe,
                col: 1,
            },
            View {
                data: self.tensor(m.down_exps, ne * h * fe),
                row: 1,
                col: fe,
            },
            h,
            &parts(fe, h * fe, h, fe),
            false,
            true,
        );
        let take = |all: &Aligned, width: usize, e: usize| {
            Aligned::from_slice(&all[starts[e] * width..(starts[e] + members[e].len()) * width])
        };
        (0..ne)
            .into_par_iter()
            .map(|e| ExpertCache {
                xin: take(&xin, h, e),
                gate: take(&gate, fe, e),
                up: take(&up, fe, e),
                act: take(&act, fe, e),
                out: take(&out, h, e),
            })
            .collect()
    }

    /// The routed experts' backward on a card, for the experts `grads`
    /// names, stacked as [`Self::experts_on_card`] stacks them: adds each
    /// one's matrices' gradients into the slices given for it, and gives
    /// back each one's input gradient and the gradients of its tokens'
    /// weights.
    fn experts_backward_on_card(
        &self,
        card: &accel::Accel,
        m: MoeOffsets,
        c: &MoeCache,
        d_out: &[f32],
        mut grads: Vec<(usize, ExpertGrads<'_>)>,
    ) -> Vec<(usize, Option<ExpertGiven>)> {
        let cfg = &self.cfg;
        let (h, ne, fe) = (cfg.hidden, cfg.experts, cfg.expert_ffn);
        grads.retain(|(e, _)| !c.members[*e].is_empty());
        let used: Vec<usize> = grads.iter().map(|(e, _)| *e).collect();
        let mut mine: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for &e in &used {
            mine[e] = c.members[e].clone();
        }
        let (starts, total) = stack_starts(&mine);
        let stack = |width: usize, of: &dyn Fn(&ExpertCache) -> &Aligned| {
            let mut all = Aligned::to_overwrite(total * width);
            for &e in &used {
                let at = starts[e] * width;
                all[at..at + mine[e].len() * width].copy_from_slice(of(&c.experts[e]));
            }
            all
        };
        let xin = stack(h, &|ec| &ec.xin);
        let gate = stack(fe, &|ec| &ec.gate);
        let up = stack(fe, &|ec| &ec.up);
        let act = stack(fe, &|ec| &ec.act);
        let out = stack(h, &|ec| &ec.out);
        // Each routed row's output gradient, and the dot its weight's
        // gradient is.
        let rows: Vec<(usize, usize)> = mine.iter().flatten().copied().collect();
        let mut d_eout = Aligned::to_overwrite(total * h);
        let mut dots = vec![0.0f32; total];
        d_eout
            .par_chunks_mut(h)
            .zip(dots.par_iter_mut())
            .enumerate()
            .for_each(|(r, (d, dot))| {
                let (i, slot) = rows[r];
                let wgt = c.chosen[i][slot].1;
                let dy = &d_out[i * h..(i + 1) * h];
                let eo = &out[r * h..(r + 1) * h];
                let mut sum = 0.0f32;
                for j in 0..h {
                    d[j] = wgt * dy[j];
                    sum += dy[j] * eo[j];
                }
                *dot = sum;
            });
        // Rows of a stack against an expert's matrix.
        let by_rows = |a_width: usize, b_size: usize, c_width: usize, depth: usize| {
            used.iter()
                .map(|&e| accel::Part {
                    a: starts[e] * a_width,
                    rows: mine[e].len(),
                    b: e * b_size,
                    c: starts[e] * c_width,
                    depth,
                })
                .collect::<Vec<_>>()
        };
        // An expert's matrix gradient, summed over its rows; the `i`th
        // product's result is the `i`th used expert's.
        let by_matrix = |a_width: usize, rows: usize, b_width: usize, c_size: usize| {
            used.iter()
                .enumerate()
                .map(|(i, &e)| accel::Part {
                    a: starts[e] * a_width,
                    rows,
                    b: starts[e] * b_width,
                    c: i * c_size,
                    depth: mine[e].len(),
                })
                .collect::<Vec<_>>()
        };
        let add_into = |dst: &mut [f32], got: &[f32]| {
            for (o, v) in dst.iter_mut().zip(got) {
                *o += v;
            }
        };
        // out = act · Dᵀ: into D and into act.
        card.grouped_with(
            used.len() * h * fe,
            View {
                data: &d_eout,
                row: 1,
                col: h,
            },
            View {
                data: &act,
                row: fe,
                col: 1,
            },
            fe,
            &by_matrix(h, h, fe, h * fe),
            false,
            &mut |i, got| add_into(grads[i].1.2, got),
        );
        let mut d_act = Aligned::to_overwrite(total * fe);
        card.grouped(
            &mut d_act,
            View {
                data: &d_eout,
                row: h,
                col: 1,
            },
            View {
                data: self.tensor(m.down_exps, ne * h * fe),
                row: fe,
                col: 1,
            },
            fe,
            &by_rows(h, h * fe, fe, h),
            false,
            true,
        );
        let mut d_gate = Aligned::to_overwrite(total * fe);
        let mut d_up = Aligned::to_overwrite(total * fe);
        d_gate
            .par_chunks_mut(fe)
            .zip(d_up.par_chunks_mut(fe))
            .zip(d_act.par_chunks(fe))
            .zip(gate.par_chunks(fe).zip(up.par_chunks(fe)))
            .for_each(|(((d_gate, d_up), d_act), (gate, up))| {
                for i in 0..d_act.len() {
                    let g = gate[i];
                    let s = sigmoid(g);
                    d_up[i] = d_act[i] * silu(g);
                    d_gate[i] = d_act[i] * up[i] * s * (1.0 + g * (1.0 - s));
                }
            });
        // gate = x · Gᵀ, up = x · Uᵀ: into G, U and x.
        let mut d_xin = Aligned::to_overwrite(total * h);
        for (which, w_at, dy) in [(0, m.gate_exps, &d_gate), (1, m.up_exps, &d_up)] {
            card.grouped_with(
                used.len() * fe * h,
                View {
                    data: dy,
                    row: 1,
                    col: fe,
                },
                View {
                    data: &xin,
                    row: h,
                    col: 1,
                },
                h,
                &by_matrix(fe, fe, h, fe * h),
                false,
                &mut |i, got| {
                    let dst: &mut [f32] = if which == 0 {
                        grads[i].1.0
                    } else {
                        grads[i].1.1
                    };
                    add_into(dst, got)
                },
            );
            card.grouped(
                &mut d_xin,
                View {
                    data: dy,
                    row: fe,
                    col: 1,
                },
                View {
                    data: self.tensor(w_at, ne * fe * h),
                    row: h,
                    col: 1,
                },
                h,
                &by_rows(fe, fe * h, h, fe),
                which == 1,
                true,
            );
        }
        used.iter()
            .map(|&e| {
                let (from, len) = (starts[e], mine[e].len());
                (
                    e,
                    Some((
                        Aligned::from_slice(&d_xin[from * h..(from + len) * h]),
                        dots[from..from + len].to_vec(),
                    )),
                )
            })
            .collect()
    }

    /// The dense feed-forward's width.
    fn dense_ffn(&self) -> usize {
        self.cfg.plain.map_or(0, |plain| plain.ffn)
    }

    /// One block's forward, over the streams `x`.
    fn layer_forward(&self, l: usize, x: &[f32], tokens: &[u32], t: usize) -> LayerCache {
        let o = self.layout.layers[l];
        let ([mix, _], [combine, _]) = (self.cfg.mix_stages(), self.cfg.combine_stages());
        // The n-gram embedding first, on its block.
        let ple = match (self.cfg.ple.as_ref(), o.ple) {
            (Some(p), Some(po)) => Some(time(Stage::Ple, || self.ple_forward(p, po, x, tokens))),
            _ => None,
        };
        let x: &[f32] = ple.as_ref().map_or(x, |c| &c.out);
        let (attn_in, attn_mix) = time(mix, || self.mix(o.attn_mix, x, t));
        let (attn_out, mixer) = match o.mixer {
            TokenMixer::Full(f) => {
                let (out, c) = time(Stage::FullAttention, || self.attn_forward(f, &attn_in, t));
                (out, MixerCache::Full(c))
            }
            TokenMixer::Linear(lo) => {
                let (out, c) = time(Stage::DeltaRule, || self.delta_forward(lo, &attn_in, t));
                (out, MixerCache::Linear(c))
            }
        };
        let mid = time(combine, || self.combined(x, &attn_out, &attn_mix.inject));
        let (ffn_in, ffn_mix) = time(mix, || self.mix(o.ffn_mix, &mid, t));
        let (ffn_out, ffn) = time(Stage::Moe, || match o.ffn {
            FfnOffsets::Moe(m) => {
                let (out, c) = self.moe_forward(m, &ffn_in, t);
                (out, FfnCache::Moe(Box::new(c)))
            }
            FfnOffsets::Dense(s) => {
                let (out, c) = self.swiglu_forward(s, &ffn_in, t, self.dense_ffn());
                (out, FfnCache::Dense(c))
            }
        });
        let out = time(combine, || self.combined(&mid, &ffn_out, &ffn_mix.inject));
        LayerCache {
            ple,
            attn_mix,
            attn_in,
            attn_out,
            mixer,
            mid,
            ffn_mix,
            ffn_in,
            ffn,
            ffn_out,
            out,
        }
    }

    /// One block's backward: the gradient of its input streams, and its
    /// parameter gradients added into `grads`.
    #[allow(clippy::too_many_arguments)]
    fn layer_backward(
        &self,
        l: usize,
        x: &[f32],
        tokens: &[u32],
        dout: &[f32],
        t: usize,
        grads: &mut [f32],
        kept: Option<&LayerCache>,
    ) -> Aligned {
        let h = self.cfg.hidden;
        let o = self.layout.layers[l];
        let ([_, mix], [_, combine]) = (self.cfg.mix_stages(), self.cfg.combine_stages());
        // The forward's own intermediates when they were kept, else the
        // same arithmetic again.
        let rebuilt;
        let c = match kept {
            Some(c) => c,
            None => {
                rebuilt = self.layer_forward(l, x, tokens, t);
                &rebuilt
            }
        };
        let x_in: &[f32] = c.ple.as_ref().map_or(x, |p| &p.out);

        // The feed-forward's out-mix and the feed-forward.
        let (d_ffn_out, d_ffn_inject) = time(combine, || {
            self.combine_backward(dout, &c.ffn_out, &c.ffn_mix.inject, t)
        });
        let mut d_mid = Aligned::from_slice(dout);
        let mut d_ffn_in = Aligned::zeros(t * h);
        time(Stage::MoeBackward, || match (o.ffn, &c.ffn) {
            (FfnOffsets::Moe(m), FfnCache::Moe(mc)) => {
                self.moe_backward(m, &c.ffn_in, mc, &d_ffn_out, &mut d_ffn_in, grads, t)
            }
            (FfnOffsets::Dense(s), FfnCache::Dense(sc)) => {
                let (dx, f) = (&mut d_ffn_in, self.dense_ffn());
                self.swiglu_backward_of(s, &c.ffn_in, sc, &d_ffn_out, dx, grads, t, f)
            }
            _ => unreachable!("a block's cache is of its own kind"),
        });
        time(mix, || {
            self.mix_backward(
                o.ffn_mix,
                &c.mid,
                &c.ffn_mix,
                &d_ffn_in,
                Some(&d_ffn_inject),
                &mut d_mid,
                grads,
                t,
            )
        });

        // The token mixer's out-mix and the token mixer.
        let (d_attn_out, d_attn_inject) = time(combine, || {
            self.combine_backward(&d_mid, &c.attn_out, &c.attn_mix.inject, t)
        });
        let mut dx = d_mid;
        let mut d_attn_in = Aligned::zeros(t * h);
        match (o.mixer, &c.mixer) {
            (TokenMixer::Full(f), MixerCache::Full(ac)) => {
                time(Stage::FullAttentionBackward, || {
                    self.attn_backward(f, &c.attn_in, ac, &d_attn_out, &mut d_attn_in, grads, t)
                })
            }
            (TokenMixer::Linear(lo), MixerCache::Linear(dc)) => {
                time(Stage::DeltaRuleBackward, || {
                    self.delta_backward(lo, &c.attn_in, dc, &d_attn_out, &mut d_attn_in, grads, t)
                })
            }
            _ => unreachable!("a block's cache is of its own kind"),
        }
        time(mix, || {
            self.mix_backward(
                o.attn_mix,
                x_in,
                &c.attn_mix,
                &d_attn_in,
                Some(&d_attn_inject),
                &mut dx,
                grads,
                t,
            )
        });
        if let (Some(p), Some(po), Some(pc)) = (self.cfg.ple.as_ref(), o.ple, c.ple.as_ref()) {
            time(Stage::PleBackward, || {
                self.ple_backward(p, po, x, pc, &mut dx, grads, t)
            });
        }
        dx
    }

    #[cfg(test)]
    /// The next-token logits at every position, `[t, vocab]`.
    pub fn logits(&self, tokens: &[u32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (t, h, hc, w) = (tokens.len(), cfg.hidden, cfg.hc, cfg.wide());
        let embd = self.layout.tok_embd;
        let mut x = time(Stage::Embed, || {
            let mut x = Aligned::zeros(t * w);
            for (i, &tok) in tokens.iter().enumerate() {
                let row = self.table_row(embd, h, tok as usize);
                for s in 0..hc {
                    x[i * w + s * h..i * w + (s + 1) * h].copy_from_slice(&row);
                }
            }
            x
        });
        for l in 0..cfg.layers {
            x = self.layer_forward(l, &x, tokens, t).out;
        }
        let (collapsed, _) = self.mix(self.layout.head, &x, t);
        let mut logits = Aligned::zeros(t * cfg.vocab);
        self.weight(self.layout.output, cfg.vocab * h).forward(
            &mut logits,
            &collapsed,
            t,
            h,
            cfg.vocab,
        );
        logits.to_vec()
    }

    /// The multi-token-prediction head's logits at every position.
    #[cfg(test)]
    fn head_logits(&self, tokens: &[u32]) -> Vec<f32> {
        let (t, h, vocab) = (tokens.len(), self.cfg.hidden, self.cfg.vocab);
        let mut x = Aligned::zeros(0);
        for l in 0..self.cfg.layers {
            if l == 0 {
                x = Aligned::zeros(t * self.cfg.wide());
                for (i, row) in x.chunks_mut(h).enumerate() {
                    let tok = tokens[i / self.cfg.hc] as usize;
                    row.copy_from_slice(&self.table_row(self.layout.tok_embd, h, tok));
                }
            }
            x = self.layer_forward(l, &x, tokens, t).out;
        }
        let state = match self.cfg.arch {
            Arch::Qwen4Exp => x,
            _ => self.mix(self.layout.head, &x, t).0,
        };
        let head = self.layout.mtp.expect("a model with a head");
        let c = self.mtp_forward(head, &state, tokens, tokens, false, None);
        let mut logits = Aligned::zeros(t * vocab);
        let out_w = self.tensor(self.layout.output, vocab * h);
        let (collapsed, _) = self.mix(head.head, &c.out, t);
        matmul(&mut logits, &collapsed, out_w, t, h, vocab);
        logits.to_vec()
    }

    /// The architecture's metadata, as the engine reads it (`qwen4exp.*`,
    /// `qwen35moe.*` and so on).
    pub fn file_metadata(&self) -> Vec<(String, orangu::gguf::GgufValue)> {
        use orangu::gguf::GgufValue as V;
        let cfg = &self.cfg;
        let key = |k: &str| format!("{}.{k}", cfg.arch.name());
        let u = |v: usize| V::U32(v as u32);
        if let Some(plain) = &cfg.plain {
            let mut m = vec![
                (
                    "general.architecture".to_string(),
                    V::String(cfg.arch.name().into()),
                ),
                (key("block_count"), u(cfg.layers)),
                (key("context_length"), u(cfg.context)),
                (key("embedding_length"), u(cfg.hidden)),
                (key("feed_forward_length"), u(plain.ffn)),
                (key("vocab_size"), u(cfg.vocab)),
                (key("attention.head_count"), u(cfg.heads)),
                (key("attention.head_count_kv"), u(cfg.kv_heads)),
                (key("attention.key_length"), u(cfg.head_dim)),
                (key("attention.value_length"), u(cfg.head_dim)),
                (key("attention.layer_norm_rms_epsilon"), V::F32(cfg.eps)),
                (key("rope.dimension_count"), u(cfg.rope_dim)),
                (key("rope.freq_base"), V::F32(cfg.rope_base)),
            ];
            if cfg.experts > 0 {
                m.extend([
                    (key("expert_count"), u(cfg.experts)),
                    (key("expert_used_count"), u(cfg.experts_used)),
                    (key("expert_feed_forward_length"), u(cfg.expert_ffn)),
                ]);
            }
            return m;
        }
        let mut m = vec![
            (
                "general.architecture".to_string(),
                V::String(cfg.arch.name().into()),
            ),
            (key("block_count"), u(cfg.blocks())),
            (key("context_length"), u(cfg.context)),
            (key("embedding_length"), u(cfg.hidden)),
            (key("vocab_size"), u(cfg.vocab)),
            (key("attention.head_count"), u(cfg.heads)),
            (key("attention.head_count_kv"), u(cfg.kv_heads)),
            (
                key("rope.dimension_sections"),
                V::Array(vec![
                    V::I32((cfg.rope_dim / 2) as i32),
                    V::I32(0),
                    V::I32(0),
                    V::I32(0),
                ]),
            ),
            (key("rope.freq_base"), V::F32(cfg.rope_base)),
            (key("attention.layer_norm_rms_epsilon"), V::F32(cfg.eps)),
            (key("expert_count"), u(cfg.experts)),
            (key("expert_used_count"), u(cfg.experts_used)),
            (key("attention.key_length"), u(cfg.head_dim)),
            (key("attention.value_length"), u(cfg.head_dim)),
            (key("expert_feed_forward_length"), u(cfg.expert_ffn)),
            (key("expert_shared_feed_forward_length"), u(cfg.shared_ffn)),
            (key("ssm.conv_kernel"), u(cfg.conv)),
            (key("ssm.state_size"), u(cfg.ssm_dim)),
            (key("ssm.group_count"), u(cfg.ssm_k_heads)),
            (key("ssm.time_step_rank"), u(cfg.ssm_v_heads)),
            (key("ssm.inner_size"), u(cfg.value_dim())),
            (key("full_attention_interval"), u(cfg.interval)),
            (key("rope.dimension_count"), u(cfg.rope_dim)),
        ];
        if cfg.arch == Arch::Qwen4Exp {
            m.extend([
                (key("hyper_connection.count"), u(cfg.hc)),
                (key("hyper_connection.low_rank"), u(cfg.hc_rank)),
                (key("attention.indexer.head_count"), u(cfg.idx_heads)),
                (key("attention.indexer.key_length"), u(cfg.idx_dim)),
                (key("attention.indexer.top_k"), u(cfg.idx_top_k)),
                (
                    key("attention.compress_ratios"),
                    V::Array(
                        (0..cfg.blocks())
                            .map(|l| V::I32(if cfg.is_full(l) { cfg.ratio as i32 } else { 0 }))
                            .collect(),
                    ),
                ),
            ]);
        }
        if cfg.mtp {
            m.push((key("nextn_predict_layers"), u(1)));
        }
        if let Some(p) = &cfg.ple {
            let u64s = |v: &[u64]| V::Array(v.iter().map(|&x| V::U64(x)).collect());
            m.extend([
                (key("ple.layers"), V::Array(vec![V::I32(p.layer as i32)])),
                (key("ple.ngram_size"), u(p.ngram)),
                (key("ple.heads_per_ngram"), u(p.heads_per_ngram)),
                (key("ple.conv_kernel"), u(p.kernel)),
                (key("ple.eos_token_id"), u(p.eos as usize)),
                (
                    key("embedding_length_per_layer_input"),
                    u(cfg.hidden / p.heads()),
                ),
                (key("ple.layer_multipliers"), u64s(&p.multipliers)),
                (key("ple.head_offsets"), u64s(&p.offsets())),
                (key("ple.head_vocab_sizes"), u64s(&p.sizes)),
            ]);
        }
        m
    }
    /// Every tensor as the file names and shapes it. The delta rule's decay
    /// rate is trained as its logarithm `ssm_a_log` and written as `ssm_a`.
    pub fn file_specs(&self) -> Vec<(String, Vec<u64>)> {
        self.layout
            .specs
            .iter()
            .map(|s| match s.name.strip_suffix("ssm_a_log") {
                Some(prefix) => (format!("{prefix}ssm_a"), s.dims.clone()),
                None => (s.name.clone(), s.dims.clone()),
            })
            .collect()
    }

    /// The values of the file's tensor `name`: `ssm_a = −exp(A_log)`, every
    /// other tensor as trained, a LoRA's pairs added in.
    pub fn file_values(&self, name: &str) -> Option<Vec<f32>> {
        let (trained, decay) = match name.strip_suffix("ssm_a") {
            Some(prefix) => (format!("{prefix}ssm_a_log"), true),
            None => (name.to_string(), false),
        };
        let s = self.layout.specs.iter().find(|s| s.name == trained)?;
        if let Some(frozen) = self.frozen.as_ref().filter(|_| in_file(s.offset)) {
            return frozen.merged(&self.params, s.offset).ok();
        }
        let values = &self.params[s.offset..s.offset + s.len()];
        Some(if decay {
            values.iter().map(|v| -v.exp()).collect()
        } else {
            values.to_vec()
        })
    }

    /// Runs the whole network over one sequence: the mean cross-entropy of
    /// predicting `targets` and the experts' load-balancing term, with the
    /// gradient of their sum added into `grads` when one is supplied.
    pub fn forward_backward(
        &self,
        tokens: &[u32],
        targets: &[u32],
        grads: Option<&mut [f32]>,
    ) -> Loss {
        self.forward_backward_with(tokens, targets, grads, None)
    }

    /// [`Self::forward_backward`], calling `block_done(l, grads)` once block
    /// `l`'s backward is done: nothing after it writes its tensors'
    /// gradients.
    fn forward_backward_with(
        &self,
        tokens: &[u32],
        targets: &[u32],
        grads: Option<&mut [f32]>,
        block_done: Option<&crate::train::BlockDone<'_>>,
    ) -> Loss {
        let cfg = &self.cfg;
        let (t, h, hc, w) = (tokens.len(), cfg.hidden, cfg.hc, cfg.wide());
        let [mix, mix_backward] = cfg.mix_stages();
        // The streams start as `hc` copies of the token's embedding.
        let mut x = Aligned::zeros(t * w);
        for (i, &tok) in tokens.iter().enumerate() {
            let row = self.table_row(self.layout.tok_embd, h, tok as usize);
            for s in 0..hc {
                x[i * w + s * h..i * w + (s + 1) * h].copy_from_slice(&row);
            }
        }
        let mut inputs: Vec<Aligned> = Vec::with_capacity(cfg.layers + 1);
        let mut aux = 0.0f32;
        let mut idx = 0.0f32;
        // A block's intermediates are kept for its backward while the
        // process's budget for them has room; the rest are recomputed.
        let mut kept: Vec<Option<Kept>> = Vec::with_capacity(cfg.layers);
        // Where the weights are in a file, a block's are asked for while the
        // one before it runs.
        let on_disk = if crate::aligned::on_disk() && self.frozen.is_none() {
            crate::train::ranges_by_block(&self.layout.specs)
        } else {
            Vec::new()
        };
        let ask = |l: usize| {
            if let Some(block) = on_disk.get(l) {
                crate::aligned::will_need(&self.params[block.clone()]);
            }
        };
        for l in 0..cfg.layers {
            ask(l + 1);
            inputs.push(std::mem::take(&mut x));
            let mut c = self.layer_forward(l, &inputs[l], tokens, t);
            aux += c.ffn.aux();
            if let MixerCache::Full(ac) = &c.mixer {
                idx += ac.idx_loss;
            }
            x = std::mem::take(&mut c.out);
            kept.push(if grads.is_some() { Kept::new(c) } else { None });
        }
        let (collapsed, head_mix) = time(mix, || self.mix(self.layout.head, &x, t));
        let want = grads.is_some();
        let mut grads = grads;
        // Each head's backward runs with its forward, a chunk of rows at a
        // time, so no pass holds a head's `[t, vocab]` logits whole.
        let main = self.head(&collapsed, targets, 1.0, grads.as_deref_mut());
        let ce = main.ce;
        let head = self.layout.mtp.map(|m| {
            let state = match cfg.arch {
                Arch::Qwen4Exp => &x,
                _ => &collapsed,
            };
            self.mtp_forward(m, state, tokens, targets, want, grads.as_deref_mut())
        });
        if let Some(c) = &head {
            aux += c.aux;
            idx += c.idx_loss;
        }
        let loss = Loss {
            ce,
            aux,
            indexer: idx,
            head: head.as_ref().map(|c| crate::train::HeadScore {
                loss: c.ce,
                agreed: if want {
                    0.0
                } else {
                    agreement(&main.top, &c.top)
                },
            }),
        };
        let Some(grads) = grads else { return loss };

        // The head first: the gradient it gives the model's state is part of
        // what the model's own backward starts from.
        let d_state = self.layout.mtp.zip(head).map(|(m, c)| {
            let d = self.mtp_backward(m, c, tokens, grads, t);
            if let Some(done) = block_done {
                done(cfg.layers, grads);
            }
            d
        });
        let mut d_collapsed = main
            .dx
            .expect("a head given a gradient returns its input's");
        let mut dx = Aligned::zeros(t * w);
        if let Some(d) = d_state {
            let into = match cfg.arch {
                Arch::Qwen4Exp => &mut dx,
                _ => &mut d_collapsed,
            };
            vector::update(into, [&d[..]], |v, [d]| v + d);
        }
        time(mix_backward, || {
            self.mix_backward(
                self.layout.head,
                &x,
                &head_mix,
                &d_collapsed,
                None,
                &mut dx,
                grads,
                t,
            )
        });
        for l in (0..cfg.layers).rev() {
            // Short of memory: what is still held goes back now, and the
            // blocks it was for are recomputed.
            if model::under_pressure() && kept.iter().any(Option::is_some) {
                kept.iter_mut().for_each(|k| *k = None);
                crate::aligned::give_back_pooled();
            }
            if l > 0 {
                ask(l - 1);
            }
            let cache = kept.pop().flatten();
            dx = self.layer_backward(
                l,
                &inputs[l],
                tokens,
                &dx,
                t,
                grads,
                cache.as_ref().map(|k| &k.cache),
            );
            if let Some(done) = block_done {
                done(l, grads);
            }
        }
        time(Stage::EmbedBackward, || {
            if in_file(self.layout.tok_embd) {
                return;
            }
            let d_embd = grad_slice(grads, self.layout.tok_embd, cfg.vocab * h);
            for (i, &tok) in tokens.iter().enumerate() {
                let row = &mut d_embd[tok as usize * h..(tok as usize + 1) * h];
                for s in 0..hc {
                    for j in 0..h {
                        row[j] += dx[i * w + s * h + j];
                    }
                }
            }
        });
        loss
    }

    /// The output projection over `x` (`[t, hidden]`) and the mean
    /// cross-entropy of `targets`, a chunk of [`head_rows`] rows at a time.
    /// Given `grads`, each chunk's backward follows its forward: the output
    /// weight's gradient, `weight` times the mean's, is added into `grads`,
    /// and the gradient of `x` comes back. Without, each row's largest logit
    /// does.
    fn head(&self, x: &[f32], targets: &[u32], weight: f32, grads: Option<&mut [f32]>) -> Head {
        let (t, h, vocab) = (targets.len(), self.cfg.hidden, self.cfg.vocab);
        let at = self.layout.output;
        let out_w = self.weight(at, vocab * h);
        // The mean is over the targets that are learned.
        let ignored = targets.iter().filter(|&&id| id == IGNORED).count();
        let counted = (t - ignored).max(1);
        let inv = weight / counted as f32;
        let mut grads = grads.map(|g| self.weight_grad(g, at, vocab * h));
        let mut dx = grads.as_ref().map(|_| Aligned::zeros(t * h));
        let mut top = Vec::new();
        let mut losses: Vec<f64> = Vec::with_capacity(t);
        let rows = head_rows(vocab);
        let mut logits = Aligned::to_overwrite(rows.min(t) * vocab);
        for first in (0..t).step_by(rows) {
            let n = rows.min(t - first);
            let (x, targets) = (&x[first * h..(first + n) * h], &targets[first..first + n]);
            let logits = &mut logits[..n * vocab];
            let want = grads.is_some();
            time(Stage::OutputHead, || {
                out_w.forward(logits, x, n, h, vocab);
                if !want {
                    let chunk: Vec<u32> = logits
                        .par_chunks(vocab)
                        .map(|row| {
                            row.iter()
                                .enumerate()
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map_or(0, |(i, _)| i as u32)
                        })
                        .collect();
                    top.extend(chunk);
                }
                // Each row's softmax side by side; the losses summed in row
                // order once every chunk is in.
                let chunk: Vec<f64> = logits
                    .par_chunks_mut(vocab)
                    .zip(targets.par_iter())
                    .map(|(row, &target)| {
                        if target == IGNORED {
                            if want {
                                row.fill(0.0);
                            }
                            return 0.0;
                        }
                        let sum = vector::exp_shifted(row);
                        let loss =
                            ((row[target as usize] / sum).max(f32::MIN_POSITIVE) as f64).ln();
                        if want {
                            let scale = V8::splat(inv / sum);
                            vector::update(row, [], |v, []| v * scale);
                            row[target as usize] -= inv;
                        }
                        loss
                    })
                    .collect();
                losses.extend(chunk);
            });
            if let (Some(grad), Some(dx)) = (grads.as_deref_mut(), dx.as_mut()) {
                time(Stage::OutputHeadBackward, || {
                    out_w.backward(
                        &mut dx[first * h..(first + n) * h],
                        grad,
                        logits,
                        x,
                        n,
                        h,
                        vocab,
                    )
                });
            }
        }
        let loss = -losses.iter().sum::<f64>();
        Head {
            ce: (loss / counted as f64) as f32,
            dx,
            top,
        }
    }

    /// The multi-token-prediction head over the model's `state` (`[t, hc ·
    /// hidden]`): position `p` reads token `p` beside the state at `p - 1`.
    /// `keep` holds its intermediates for [`Self::mtp_backward`].
    fn mtp_forward(
        &self,
        o: MtpOffsets,
        state: &[f32],
        tokens: &[u32],
        targets: &[u32],
        keep: bool,
        grads: Option<&mut [f32]>,
    ) -> MtpCache {
        let cfg = &self.cfg;
        let (t, h, hc, w) = (tokens.len(), cfg.hidden, cfg.hc, cfg.wide());
        let (before, embd, s_rms, e_rms, pair, input) = time(Stage::MtpJoin, || {
            let mut before = Aligned::zeros(t * w);
            before[w..].copy_from_slice(&state[..(t - 1) * w]);
            let mut embd = Aligned::to_overwrite(t * h);
            for (row, &tok) in embd.chunks_mut(h).zip(tokens) {
                row.copy_from_slice(&self.table_row(self.layout.tok_embd, h, tok as usize));
            }
            let (s_norm, s_rms) = grouped_norm(&before, self.tensor(o.hnorm, w), hc, h, cfg.eps);
            let (e_norm, e_rms) =
                model::rmsnorm_forward(&embd, self.tensor(o.enorm, h), t, h, cfg.eps);
            // One row per token and stream: the embedding, then the state.
            let mut pair = Aligned::to_overwrite(t * hc * 2 * h);
            pair.par_chunks_mut(2 * h).enumerate().for_each(|(r, row)| {
                let i = r / hc;
                row[..h].copy_from_slice(&e_norm[i * h..(i + 1) * h]);
                row[h..].copy_from_slice(&s_norm[r * h..(r + 1) * h]);
            });
            let mut input = Aligned::to_overwrite(t * w);
            let proj = self.tensor(o.eh_proj, 2 * h * h);
            matmul(&mut input, &pair, proj, t * hc, 2 * h, h);
            (before, embd, s_rms, e_rms, pair, input)
        });
        let mut block = self.layer_forward(cfg.layers, &input, tokens, t);
        let aux = block.ffn.aux();
        let idx_loss = match &block.mixer {
            MixerCache::Full(c) => c.idx_loss,
            MixerCache::Linear(_) => 0.0,
        };
        let out = std::mem::take(&mut block.out);
        let block = if keep { Kept::new(block) } else { None };
        let [mix, _] = cfg.mix_stages();
        let (collapsed, head_mix) = time(mix, || self.mix(o.head, &out, t));
        let Head { ce, dx, top } = self.head(&collapsed, targets, MTP_WEIGHT, grads);
        MtpCache {
            before,
            embd,
            s_rms,
            e_rms,
            pair,
            input,
            block,
            out,
            head_mix,
            d_collapsed: dx,
            top,
            ce,
            aux,
            idx_loss,
        }
    }

    /// [`Self::mtp_forward`]'s backward: the gradient of the model's state,
    /// and every other gradient added into `grads`.
    fn mtp_backward(
        &self,
        o: MtpOffsets,
        c: MtpCache,
        tokens: &[u32],
        grads: &mut [f32],
        t: usize,
    ) -> Aligned {
        let cfg = &self.cfg;
        let (h, hc, w, vocab) = (cfg.hidden, cfg.hc, cfg.wide(), cfg.vocab);
        let d_collapsed = c
            .d_collapsed
            .expect("a head given a gradient returns its input's");
        let mut d_out = Aligned::zeros(t * w);
        let [_, mix_backward] = cfg.mix_stages();
        time(mix_backward, || {
            self.mix_backward(
                o.head,
                &c.out,
                &c.head_mix,
                &d_collapsed,
                None,
                &mut d_out,
                grads,
                t,
            )
        });
        let d_input = self.layer_backward(
            cfg.layers,
            &c.input,
            tokens,
            &d_out,
            t,
            grads,
            c.block.as_ref().map(|k| &k.cache),
        );
        time(Stage::MtpJoinBackward, || {
            let proj = self.tensor(o.eh_proj, 2 * h * h);
            matmul_add_dw(
                grad_slice(grads, o.eh_proj, 2 * h * h),
                &d_input,
                &c.pair,
                t * hc,
                2 * h,
                h,
            );
            let mut d_pair = Aligned::zeros(t * hc * 2 * h);
            matmul_add_dx(&mut d_pair, &d_input, proj, t * hc, 2 * h, h);
            // The embedding went to every stream, the state to its own.
            let mut d_e = Aligned::zeros(t * h);
            let mut d_s = Aligned::to_overwrite(t * w);
            for (r, row) in d_pair.chunks(2 * h).enumerate() {
                let i = r / hc;
                for (e, d) in d_e[i * h..(i + 1) * h].iter_mut().zip(&row[..h]) {
                    *e += d;
                }
                d_s[r * h..(r + 1) * h].copy_from_slice(&row[h..]);
            }
            let mut d_embd = Aligned::zeros(t * h);
            model::rmsnorm_backward(
                &mut d_embd,
                grad_slice(grads, o.enorm, h),
                &d_e,
                &c.embd,
                self.tensor(o.enorm, h),
                &c.e_rms,
                t,
                h,
            );
            if !in_file(self.layout.tok_embd) {
                let table = grad_slice(grads, self.layout.tok_embd, vocab * h);
                for (row, &tok) in d_embd.chunks(h).zip(tokens) {
                    let at = tok as usize * h;
                    for (g, d) in table[at..at + h].iter_mut().zip(row) {
                        *g += d;
                    }
                }
            }
            let mut d_before = Aligned::zeros(t * w);
            grouped_norm_backward(
                &mut d_before,
                grad_slice(grads, o.hnorm, w),
                &d_s,
                &c.before,
                self.tensor(o.hnorm, w),
                &c.s_rms,
                (hc, h),
            );
            // Position `p` read the state at `p - 1`; the last state was
            // read by none.
            let mut d_state = Aligned::zeros(t * w);
            d_state[..(t - 1) * w].copy_from_slice(&d_before[w..]);
            d_state
        })
    }
}

/// The multi-token-prediction head's intermediates.
struct MtpCache {
    /// `[t, hc · hidden]`: the model's state one position back.
    before: Aligned,
    /// `[t, hidden]`: the tokens' embeddings.
    embd: Aligned,
    /// The two norms' reciprocal RMS, per stream and per token.
    s_rms: Aligned,
    e_rms: Aligned,
    /// `[t · hc, 2 · hidden]`: the normed pair.
    pair: Aligned,
    /// The block's input and output streams, and its intermediates when
    /// there was room for them.
    input: Aligned,
    block: Option<Kept>,
    out: Aligned,
    head_mix: MixCache,
    /// As [`Model::head`] returns them.
    d_collapsed: Option<Aligned>,
    top: Vec<u32>,
    ce: f32,
    aux: f32,
    idx_loss: f32,
}

/// The share of positions at which two heads' largest logits are the same
/// token.
fn agreement(a: &[u32], b: &[u32]) -> f32 {
    let same = a.iter().zip(b).filter(|(a, b)| a == b).count();
    same as f32 / a.len().max(1) as f32
}

/// What [`Model::head`] returns: the mean cross-entropy, and the gradient of
/// the head's input when it was given one, or else each row's largest logit.
struct Head {
    ce: f32,
    dx: Option<Aligned>,
    top: Vec<u32>,
}

/// The logits [`Model::head`] makes at once: a pass's largest buffer, and
/// the largest operand its products give a card.
const HEAD_LOGIT_BYTES: usize = 64 << 20;

/// Rows of `vocab` logits that fit [`HEAD_LOGIT_BYTES`].
fn head_rows(vocab: usize) -> usize {
    (HEAD_LOGIT_BYTES / 4 / vocab.max(1)).max(1)
}

/// One query's share of the indexer loss: its predicted and target
/// distributions over the blocks, and the loss's terms in block order.
type QueryLoss = (Vec<f32>, Vec<f32>, Vec<f64>);

/// The smallest sum the chosen experts' probabilities are divided by.
const WEIGHT_FLOOR: f32 = 6.103_515_6e-5;

/// The multi-token-prediction head's weight in the objective, beside the
/// model's own cross-entropy.
const MTP_WEIGHT: f32 = 0.3;

/// What a pass costs: the cross-entropy of the next token, the experts'
/// load-balancing term, and the multi-token-prediction head's own
/// cross-entropy. Training follows the gradient of their sum.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loss {
    pub ce: f32,
    pub aux: f32,
    /// The sparse-attention indexer's loss, which trains the indexer alone.
    pub indexer: f32,
    /// The multi-token-prediction head, when there is one. Its agreement is
    /// 0 on a pass that computes gradients.
    pub head: Option<crate::train::HeadScore>,
}

impl Loss {
    /// What the gradient is of.
    #[cfg(test)]
    pub fn objective(&self) -> f32 {
        self.ce + self.aux + self.indexer + self.weighted_head()
    }

    /// The head's share of the objective.
    #[cfg(test)]
    pub(crate) fn weighted_head(&self) -> f32 {
        self.head.map_or(0.0, |h| MTP_WEIGHT * h.loss)
    }
}

/// One expert's intermediates over the tokens routed to it.
struct ExpertCache {
    xin: Aligned,
    gate: Aligned,
    up: Aligned,
    act: Aligned,
    out: Aligned,
}

/// A SwiGLU's intermediates.
#[derive(Default)]
struct SwigluCache {
    gate: Aligned,
    up: Aligned,
    act: Aligned,
}

/// A feed-forward's intermediates.
enum FfnCache {
    Moe(Box<MoeCache>),
    Dense(SwigluCache),
}

impl FfnCache {
    /// The experts' load-balancing term.
    fn aux(&self) -> f32 {
        match self {
            FfnCache::Moe(c) => c.aux,
            FfnCache::Dense(_) => 0.0,
        }
    }
}

/// The routed feed-forward's intermediates.
struct MoeCache {
    /// `[t, experts]` — the router's probabilities.
    probs: Aligned,
    /// Per token, the chosen experts and their renormalized weights.
    chosen: Vec<Vec<(usize, f32)>>,
    /// Per token, the chosen probabilities' sum before the floor.
    sums: Vec<f32>,
    /// Per expert, its tokens: `(token, slot in that token's choice)`.
    members: Vec<Vec<(usize, usize)>>,
    experts: Vec<ExpertCache>,
    /// The shared expert's, empty without one, as the two after it are.
    shared: SwigluCache,
    s_out: Aligned,
    /// Per token, the shared expert's gate before the sigmoid.
    s_score: Vec<f32>,
    /// Per expert, its share of the routing slots.
    share: Vec<f32>,
    aux: f32,
}

/// A SwiGLU's backward: `out = (silu(x·G) ⊙ x·U)·D` with the matrices
/// `(G, U, D)` and their gradients `grads`, widths `(hidden, inner)`. Adds
/// the gradient of `x` into `dx` and of the three matrices into `grads`.
#[allow(clippy::too_many_arguments)]
fn swiglu_backward(
    (w_gate, w_up, w_down): (Weight<'_>, Weight<'_>, Weight<'_>),
    (g_gate, g_up, g_down): (&mut [f32], &mut [f32], &mut [f32]),
    (h, f): (usize, usize),
    x: &[f32],
    (gate, up, act): (&[f32], &[f32], &[f32]),
    d_out: &[f32],
    dx: &mut [f32],
    t: usize,
) {
    let mut d_act = Aligned::zeros(t * f);
    w_down.backward(&mut d_act, g_down, d_out, act, t, f, h);
    let mut d_gate = Aligned::to_overwrite(t * f);
    let mut d_up = Aligned::to_overwrite(t * f);
    d_gate
        .par_chunks_mut(f)
        .zip(d_up.par_chunks_mut(f))
        .zip(d_act.par_chunks(f))
        .zip(gate.par_chunks(f).zip(up.par_chunks(f)))
        .for_each(|(((d_gate, d_up), d_act), (gate, up))| {
            for i in 0..d_act.len() {
                let g = gate[i];
                let s = sigmoid(g);
                d_up[i] = d_act[i] * silu(g);
                d_gate[i] = d_act[i] * up[i] * s * (1.0 + g * (1.0 - s));
            }
        });
    for (grad, w, dy) in [(g_gate, w_gate, &d_gate), (g_up, w_up, &d_up)] {
        w.backward(dx, grad, dy, x, t, h, f);
    }
}

/// One routed expert's gate, up and down gradients.
type ExpertGrads<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32]);

/// What a routed expert's backward gives back: its tokens' input gradient
/// and the gradients of their weights.
type ExpertGiven = (Aligned, Vec<f32>);

/// `body`'s result and the seconds it took.
fn timed<T>(body: impl FnOnce() -> T) -> (T, f64) {
    let started = std::time::Instant::now();
    let out = body();
    (out, started.elapsed().as_secs_f64())
}

/// Which experts go to the card: from the first, until the card holds
/// `share` of the routed rows.
fn split_experts(members: &[Vec<(usize, usize)>], share: f64) -> Vec<bool> {
    let total: usize = members.iter().map(Vec::len).sum();
    let goal = (total as f64 * share).round() as usize;
    let mut taken = 0;
    members
        .iter()
        .map(|rows| {
            let take = taken < goal;
            if take {
                taken += rows.len();
            }
            take
        })
        .collect()
}

/// Where each expert's rows start when every expert's tokens are stacked
/// in expert order, and how many rows there are in all.
fn stack_starts(members: &[Vec<(usize, usize)>]) -> (Vec<usize>, usize) {
    let mut starts = Vec::with_capacity(members.len());
    let mut total = 0;
    for rows in members {
        starts.push(total);
        total += rows.len();
    }
    (starts, total)
}

/// Disjoint mutable views of `grads` at `(offset, len)` each, in the order
/// asked for. Ranges that overlap are a layout error.
fn regions<const N: usize>(grads: &mut [f32], at: [(usize, usize); N]) -> [&mut [f32]; N] {
    let mut order: [usize; N] = std::array::from_fn(|i| i);
    order.sort_by_key(|&i| at[i].0);
    let mut out: [Option<&mut [f32]>; N] = std::array::from_fn(|_| None);
    let mut rest = grads;
    let mut taken = 0;
    for &i in &order {
        let (offset, len) = at[i];
        assert!(offset >= taken, "gradient regions overlap");
        let (_, tail) = rest.split_at_mut(offset - taken);
        let (region, tail) = tail.split_at_mut(len);
        out[i] = Some(region);
        rest = tail;
        taken = offset + len;
    }
    out.map(|r| r.expect("every region is taken"))
}

/// `grads` in `experts` equal parts, empty ones where there is none.
fn per_expert(grads: &mut [f32], experts: usize) -> impl Iterator<Item = &mut [f32]> {
    let each = grads.len() / experts;
    let mut rest = grads;
    (0..experts).map(move |_| {
        let (part, tail) = std::mem::take(&mut rest).split_at_mut(each);
        rest = tail;
        part
    })
}

/// [`rope_partial`] on one row at position `pos`.
fn rope_at(
    row: &mut [f32],
    head_dim: usize,
    rope_dim: usize,
    base: f32,
    pos: usize,
    inverse: bool,
) {
    let half = rope_dim / 2;
    for i in 0..half {
        let freq = base.powf(-2.0 * i as f32 / rope_dim as f32);
        let (mut sin, cos) = (pos as f32 * freq).sin_cos();
        if inverse {
            sin = -sin;
        }
        for head in row.chunks_exact_mut(head_dim) {
            let (a, b) = (head[i], head[i + half]);
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

/// Which of a query's `visible` positions it attends, ascending: every member
/// of the `budget` best blocks by score (`block_scores[b]` for positions
/// `b·ratio..(b+1)·ratio`), ties to the earlier one, and the incomplete tail
/// block. The engine's `select_positions`.
fn select_positions(
    block_scores: &[f32],
    visible: usize,
    ratio: usize,
    budget: usize,
) -> Vec<usize> {
    let complete = visible / ratio;
    if complete <= budget {
        return (0..visible).collect();
    }
    let mut blocks: Vec<usize> = (0..complete).collect();
    blocks.sort_by(|&a, &b| block_scores[b].total_cmp(&block_scores[a]));
    blocks.truncate(budget);
    blocks.sort_unstable();
    blocks
        .into_iter()
        .flat_map(|b| b * ratio..(b + 1) * ratio)
        .chain(complete * ratio..visible)
        .collect()
}

/// Attention over each query's own `selection` of positions (GQA, scale
/// `1/sqrt(head_dim)`): `[t, heads·head_dim]` out, and the probabilities.
fn attention_selected(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    selection: &[Vec<usize>],
    (heads, kv_heads, hd): (usize, usize, usize),
) -> (Aligned, Vec<Vec<f32>>) {
    let t = selection.len();
    let (qd, kvd, group) = (heads * hd, kv_heads * hd, heads / kv_heads);
    let scale = 1.0 / (hd as f32).sqrt();
    // A query head per task, written straight into its slot of `ctx`.
    let mut ctx = Aligned::zeros(t * qd);
    let probs: Vec<Vec<f32>> = ctx
        .par_chunks_mut(hd)
        .enumerate()
        .map(|(th, out)| {
            let (i, h) = (th / heads, th % heads);
            let kh = h / group;
            let qv = &q[i * qd + h * hd..i * qd + (h + 1) * hd];
            let sel = &selection[i];
            let mut p: Vec<f32> = sel
                .iter()
                .map(|&j| {
                    vector::sum(
                        [qv, &k[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]],
                        |[a, b]| a * b,
                    ) * scale
                })
                .collect();
            let sum = V8::splat(vector::exp_shifted(&mut p));
            vector::update(&mut p, [], |v, []| v / sum);
            for (&j, &pj) in sel.iter().zip(&p) {
                let pj = V8::splat(pj);
                vector::update(
                    out,
                    [&v[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]],
                    |o, [vv]| pj.mul_add(vv, o),
                );
            }
            p
        })
        .collect();
    (ctx, probs)
}

/// [`attention_selected`]'s backward: the gradients of `q`, `k` and `v`.
#[allow(clippy::type_complexity)]
fn attention_selected_backward(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    selection: &[Vec<usize>],
    probs: &[Vec<f32>],
    d_ctx: &[f32],
    (heads, kv_heads, hd): (usize, usize, usize),
) -> (Aligned, Aligned, Aligned) {
    let t = selection.len();
    let (qd, kvd, group) = (heads * hd, kv_heads * hd, heads / kv_heads);
    let scale = 1.0 / (hd as f32).sqrt();
    // By query: its own gradient, and each score's gradient `ds`, per head.
    let mut dq = Aligned::zeros(t * qd);
    let ds: Vec<Vec<Vec<f32>>> = dq
        .par_chunks_mut(qd)
        .enumerate()
        .map(|(i, dq)| {
            let sel = &selection[i];
            (0..heads)
                .map(|h| {
                    let kh = h / group;
                    let p = &probs[i * heads + h];
                    let dc = &d_ctx[i * qd + h * hd..i * qd + (h + 1) * hd];
                    let dp: Vec<f32> = sel
                        .iter()
                        .map(|&j| {
                            vector::sum(
                                [dc, &v[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]],
                                |[a, b]| a * b,
                            )
                        })
                        .collect();
                    let inner = V8::splat(vector::sum([p, &dp], |[a, b]| a * b));
                    let mut ds = vec![0.0f32; p.len()];
                    let sc = V8::splat(scale);
                    vector::map(&mut ds, [p, &dp], |[p, dp]| p * (dp - inner) * sc);
                    let row = &mut dq[h * hd..(h + 1) * hd];
                    for (&j, &d) in sel.iter().zip(&ds) {
                        let d = V8::splat(d);
                        vector::update(
                            row,
                            [&k[j * kvd + kh * hd..j * kvd + (kh + 1) * hd]],
                            |o, [kk]| d.mul_add(kk, o),
                        );
                    }
                    ds
                })
                .collect()
        })
        .collect();

    // By key: every query that selected it, in query order, and within a
    // query its heads in order — each element takes its terms in the order
    // a single pass over the queries gives them.
    let mut readers: Vec<Vec<(usize, usize)>> = vec![Vec::new(); t];
    for (i, sel) in selection.iter().enumerate() {
        for (n, &j) in sel.iter().enumerate() {
            readers[j].push((i, n));
        }
    }
    let mut dk = Aligned::zeros(t * kvd);
    let mut dv = Aligned::zeros(t * kvd);
    dk.par_chunks_mut(kvd)
        .zip(dv.par_chunks_mut(kvd))
        .zip(readers.par_iter())
        .for_each(|((dk, dv), readers)| {
            for &(i, n) in readers {
                for h in 0..heads {
                    let kh = h / group;
                    let p = V8::splat(probs[i * heads + h][n]);
                    let ds = V8::splat(ds[i][h][n]);
                    let dc = &d_ctx[i * qd + h * hd..i * qd + (h + 1) * hd];
                    let qv = &q[i * qd + h * hd..i * qd + (h + 1) * hd];
                    let span = kh * hd..(kh + 1) * hd;
                    vector::update(&mut dv[span.clone()], [dc], |o, [d]| p.mul_add(d, o));
                    vector::update(&mut dk[span], [qv], |o, [qq]| ds.mul_add(qq, o));
                }
            }
        });
    (dq, dk, dv)
}

/// The indexer's intermediates for one full-attention block.
#[derive(Default)]
struct IndexerCache {
    /// `[blocks, idx_dim]` — each complete block's mean key, its norm's
    /// scale, and the normed, rotated block key.
    pooled: Aligned,
    pooled_rms: Aligned,
    blocks: Aligned,
    /// `[t, idx_heads · idx_dim]` — the raw queries, their norms' scales,
    /// and the normed, rotated queries.
    q_raw: Aligned,
    q_rms: Aligned,
    queries: Aligned,
    /// Per query, the softmax of its block scores and the attention's own
    /// mass per block — the indexer's prediction and target.
    pred: Vec<Vec<f32>>,
    target: Vec<Vec<f32>>,
    /// Queries the loss is averaged over.
    counted: usize,
}

/// `out[t, n] = x[t, k] · w[n, k]ᵀ` for an `n` of a few columns (the
/// delta rule's beta and alpha, one a value head): each row's `n` dot
/// products, the rows side by side. A general product packs for wide sides
/// and spends its time there.
fn narrow_product(out: &mut [f32], x: &[f32], w: &[f32], t: usize, k: usize, n: usize) {
    debug_assert_eq!((out.len(), x.len(), w.len()), (t * n, t * k, n * k));
    out.par_chunks_mut(n)
        .zip(x.par_chunks(k))
        .for_each(|(row, xs)| {
            for (o, ws) in row.iter_mut().zip(w.chunks_exact(k)) {
                *o = vector::sum([xs, ws], |[a, b]| a * b);
            }
        });
}

/// Each `h`-wide stream of `x` (`[rows, hc·h]`) RMS-normed alone, times a
/// gamma spanning every stream: the output and each stream's `1/rms`.
fn grouped_norm(x: &[f32], gamma: &[f32], hc: usize, h: usize, eps: f32) -> (Aligned, Aligned) {
    let mut out = Aligned::to_overwrite(x.len());
    let mut scales = Aligned::to_overwrite(x.len() / h);
    out.par_chunks_mut(h)
        .zip(scales.par_iter_mut())
        .zip(x.par_chunks(h))
        .enumerate()
        .for_each(|(row, ((o, s), xs))| {
            let c = row % hc;
            let mean = xs.iter().map(|v| v * v).sum::<f32>() / h as f32;
            *s = 1.0 / (mean + eps).sqrt();
            for ((ov, &v), &g) in o.iter_mut().zip(xs).zip(&gamma[c * h..(c + 1) * h]) {
                *ov = v * *s * g;
            }
        });
    (out, scales)
}

/// [`grouped_norm`]'s backward: adds into `dx` and `d_gamma`.
fn grouped_norm_backward(
    dx: &mut [f32],
    d_gamma: &mut [f32],
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    scales: &[f32],
    (hc, h): (usize, usize),
) {
    // The rows side by side.
    dx.par_chunks_mut(h)
        .zip(dy.par_chunks(h).zip(x.par_chunks(h)))
        .enumerate()
        .for_each(|(row, (dxr, (dyr, xr)))| {
            let c = row % hc;
            let g = &gamma[c * h..(c + 1) * h];
            let s = scales[row];
            let inner: f32 = (0..h).map(|j| g[j] * dyr[j] * xr[j]).sum();
            let coeff = s * s * s * inner / h as f32;
            for j in 0..h {
                dxr[j] += s * g[j] * dyr[j] - coeff * xr[j];
            }
        });
    // Blocks of a stream's columns side by side, each column's sum over its
    // stream's rows in order.
    let rows = dy.len() / h;
    d_gamma
        .par_chunks_mut(GAMMA_BLOCK)
        .enumerate()
        .for_each(|(block, out)| {
            let col = block * GAMMA_BLOCK;
            let mut a = 0;
            while a < out.len() {
                let c = (col + a) / h;
                let b = ((c + 1) * h - col).min(out.len());
                let j0 = col + a - c * h;
                for row in (c..rows).step_by(hc) {
                    let s = scales[row];
                    let (dyr, xr) = (&dy[row * h + j0..], &x[row * h + j0..]);
                    for (k, o) in out[a..b].iter_mut().enumerate() {
                        *o += dyr[k] * xr[k] * s;
                    }
                }
                a = b;
            }
        });
}

/// The PLE gate: `sigmoid(sign(s) · sqrt(max(|s|, 1e-6)))`.
fn ple_gate(s: f32) -> f32 {
    sigmoid(s.signum() * s.abs().max(1e-6).sqrt())
}

/// [`ple_gate`]'s derivative.
fn ple_gate_grad(s: f32) -> f32 {
    let g = ple_gate(s);
    if s.abs() <= 1e-6 {
        0.0
    } else {
        g * (1.0 - g) * 0.5 / s.abs().sqrt()
    }
}

/// The n-gram hash embedding's intermediates.
struct PleCache {
    rows: Vec<usize>,
    /// `[t, hidden]` — the gathered rows, side by side.
    embd: Aligned,
    /// `[t, wide]` the raw key, `[t, hidden]` the value.
    key: Aligned,
    value: Aligned,
    key_n: Aligned,
    key_s: Aligned,
    query: Aligned,
    query_s: Aligned,
    /// `[t, hc]` — each stream's score.
    score: Vec<f32>,
    /// `[t, wide]` — the gated value in every stream, and its norm.
    gated: Aligned,
    normed: Aligned,
    normed_s: Aligned,
    /// `[t, wide]` — the convolution, before its `silu`.
    conv: Aligned,
    /// `[t, wide]` — the streams after the embedding is added.
    out: Aligned,
}

/// Channels of the delta rule's convolution whose kernel gradient one task
/// sums: a quarter of a kilobyte of each token's row.
const CONV_BLOCK: usize = 64;

/// One value head's gradients from the recurrence, a row per token: those
/// of its queries, keys and values, of its `beta`, and of the log of its
/// decay.
struct HeadGrads {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: Vec<f32>,
    log_decay: Vec<f32>,
}

impl HeadGrads {
    fn new(t: usize, dim: usize) -> HeadGrads {
        HeadGrads {
            q: vec![0.0; t * dim],
            k: vec![0.0; t * dim],
            v: vec![0.0; t * dim],
            beta: vec![0.0; t],
            log_decay: vec![0.0; t],
        }
    }
}

/// One value head's `beta` and log decay per token, from `[t, v_heads]`
/// rows: the log decay is `softplus(g)·a` with `a = −exp(a_log)`, whose
/// exponential is the decay.
fn head_gates(beta: &[f32], g: &[f32], a_log: f32, hv: usize, nv: usize) -> (Vec<f32>, Vec<f32>) {
    let a = -a_log.exp();
    (
        beta.iter().skip(hv).step_by(nv).copied().collect(),
        g.iter()
            .skip(hv)
            .step_by(nv)
            .map(|&g| softplus(g) * a)
            .collect(),
    )
}

/// One value head's inputs to the gated delta rule over a sequence: token
/// `i`'s query and key at `q[i * qk_row..]` and `k[i * qk_row..]`, its value
/// at `v[i * v_row..]`, each `dim` wide, and one `beta` and log decay a
/// token.
struct HeadIn<'a> {
    q: &'a [f32],
    k: &'a [f32],
    qk_row: usize,
    v: &'a [f32],
    v_row: usize,
    beta: &'a [f32],
    log_decay: &'a [f32],
    dim: usize,
    chunk: usize,
}

impl HeadIn<'_> {
    fn tokens(&self) -> usize {
        self.beta.len()
    }
    fn chunks(&self) -> usize {
        self.tokens().div_ceil(self.chunk)
    }
    /// Chunk `c`'s first token and its length.
    fn span(&self, c: usize) -> (usize, usize) {
        let start = c * self.chunk;
        (start, (start + self.chunk).min(self.tokens()) - start)
    }
}

/// Rows `start..` of a matrix whose rows are `stride` apart.
fn rows_at(data: &[f32], start: usize, stride: usize) -> View<'_> {
    View {
        data: &data[start * stride..],
        row: stride,
        col: 1,
    }
}

/// A matrix of `stride`-wide rows.
fn rows(data: &[f32], stride: usize) -> View<'_> {
    rows_at(data, 0, stride)
}

/// `m`'s transpose, read in place.
fn transposed(m: View<'_>) -> View<'_> {
    View {
        data: m.data,
        row: m.col,
        col: m.row,
    }
}

/// One value head's chunk of the gated delta rule in its chunked form, and
/// the working space it is computed in, kept across a head's chunks.
///
/// Over a chunk of `n` tokens from the state `S₀` (`[dim, dim]`, a row per
/// key index), with `Lᵣ` the sum of the log decays of the chunk's tokens
/// up to `r`, `γᵣ = e^Lᵣ` and `Eᵣⱼ = e^(Lᵣ − Lⱼ)` for `j ≤ r`:
///
/// - the corrections `D` solve `(I + A) D = U`, with `Aᵣⱼ = βᵣ Eᵣⱼ kᵣ·kⱼ`
///   for `j < r` and `Uᵣ = βᵣ (vᵣ − γᵣ kᵣS₀)`: `D = T U`, where
///   `T = (I + A)⁻¹` is lower triangular, found by forward substitution;
/// - the outputs are `Oᵣ = γᵣ qᵣS₀ + Σⱼ≤ᵣ Eᵣⱼ (qᵣ·kⱼ) Dⱼ`;
/// - the state after the chunk is `γₙ₋₁ S₀ + Σⱼ e^(Lₙ₋₁ − Lⱼ) kⱼ Dⱼᵀ`.
///
/// A token at a time this is the recurrence `S ← decay·S`,
/// `d ← β(v − kᵀS)`, `S ← S + k dᵀ`, `out ← qᵀS`. Every factor of decay
/// is a later token's over an earlier one's, never above one. The backward
/// needs only the state before each chunk.
struct Chunk {
    dim: usize,
    /// `[n]`: the chunk's `beta`, its running log decay, and the gradient
    /// of the latter.
    beta: Vec<f32>,
    ll: Vec<f32>,
    d_ll: Vec<f32>,
    /// `[n]`: one row of `A`.
    row: Vec<f32>,
    /// `[n, n]`: `K Kᵀ`, `Q Kᵀ`, `E`, `M = E ⊙ Q Kᵀ` (`j ≤ r`) and `T`;
    /// then the backward's.
    kk: Vec<f32>,
    qk: Vec<f32>,
    e: Vec<f32>,
    m: Vec<f32>,
    t: Vec<f32>,
    dm: Vec<f32>,
    da: Vec<f32>,
    p: Vec<f32>,
    x: Vec<f32>,
    /// `[n, dim]`: `K S₀`, `Q S₀`, `U`, `D`; then the backward's.
    ks: Vec<f32>,
    qs: Vec<f32>,
    u: Vec<f32>,
    d: Vec<f32>,
    dd: Vec<f32>,
    du: Vec<f32>,
    kg: Vec<f32>,
    scratch: Vec<f32>,
}

impl Chunk {
    fn new(chunk: usize, dim: usize) -> Chunk {
        let (square, wide) = (chunk * chunk, chunk * dim);
        Chunk {
            dim,
            beta: vec![0.0; chunk],
            ll: vec![0.0; chunk],
            d_ll: vec![0.0; chunk],
            row: vec![0.0; chunk],
            kk: vec![0.0; square],
            qk: vec![0.0; square],
            e: vec![0.0; square],
            m: vec![0.0; square],
            t: vec![0.0; square],
            dm: vec![0.0; square],
            da: vec![0.0; square],
            p: vec![0.0; square],
            x: vec![0.0; square],
            ks: vec![0.0; wide],
            qs: vec![0.0; wide],
            u: vec![0.0; wide],
            d: vec![0.0; wide],
            dd: vec![0.0; wide],
            du: vec![0.0; wide],
            kg: vec![0.0; wide],
            scratch: vec![0.0; wide],
        }
    }

    /// The chunk's products from its inputs and `s0`: everything but its
    /// outputs and the state after it.
    fn prepare(&mut self, x: &HeadIn, start: usize, n: usize, s0: &[f32]) {
        let dim = self.dim;
        let (q, k) = (rows_at(x.q, start, x.qk_row), rows_at(x.k, start, x.qk_row));
        let mut sum = 0.0f32;
        for r in 0..n {
            sum += x.log_decay[start + r];
            self.ll[r] = sum;
            self.beta[r] = x.beta[start + r];
        }
        task_product(&mut self.kk, k, transposed(k), n, n, dim, false);
        task_product(&mut self.qk, q, transposed(k), n, n, dim, false);
        for r in 0..n {
            for j in 0..n {
                let at = r * n + j;
                let e = if j <= r {
                    (self.ll[r] - self.ll[j]).exp()
                } else {
                    0.0
                };
                self.e[at] = e;
                self.m[at] = e * self.qk[at];
            }
        }
        // (I + A) T = I a row at a time: Tᵣ = eᵣ − Σⱼ<ᵣ Aᵣⱼ Tⱼ.
        for r in 0..n {
            for j in 0..r {
                self.row[j] = self.beta[r] * self.e[r * n + j] * self.kk[r * n + j];
            }
            self.t[r * n..(r + 1) * n].fill(0.0);
            self.t[r * n + r] = 1.0;
            for c in 0..r {
                let mut s = 0.0f32;
                for j in c..r {
                    s += self.row[j] * self.t[j * n + c];
                }
                self.t[r * n + c] = -s;
            }
        }
        let state = rows(s0, dim);
        task_product(&mut self.ks, k, state, n, dim, dim, false);
        task_product(&mut self.qs, q, state, n, dim, dim, false);
        for r in 0..n {
            let (b, gamma) = (self.beta[r], self.ll[r].exp());
            let v = &x.v[(start + r) * x.v_row..][..dim];
            let (u, ks) = (&mut self.u[r * dim..(r + 1) * dim], &self.ks[r * dim..]);
            for a in 0..dim {
                u[a] = b * (v[a] - gamma * ks[a]);
            }
        }
        task_product(
            &mut self.d,
            rows(&self.t, n),
            rows(&self.u, dim),
            n,
            dim,
            n,
            false,
        );
    }

    /// The chunk's outputs into `out` (`[n, dim]`), and the state after it
    /// into `next` when there is one.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &mut self,
        x: &HeadIn,
        start: usize,
        n: usize,
        s0: &[f32],
        out: &mut [f32],
        next: Option<&mut [f32]>,
    ) {
        self.prepare(x, start, n, s0);
        let dim = self.dim;
        for r in 0..n {
            let gamma = self.ll[r].exp();
            for (o, &s) in out[r * dim..(r + 1) * dim]
                .iter_mut()
                .zip(&self.qs[r * dim..])
            {
                *o = gamma * s;
            }
        }
        task_product(out, rows(&self.m, n), rows(&self.d, dim), n, dim, n, true);
        if let Some(next) = next {
            let last = self.ll[n - 1];
            for r in 0..n {
                let w = (last - self.ll[r]).exp();
                for a in 0..dim {
                    self.scratch[r * dim + a] = w * self.d[r * dim + a];
                }
            }
            let gamma = last.exp();
            for (dst, &s) in next.iter_mut().zip(s0) {
                *dst = gamma * s;
            }
            let k = rows_at(x.k, start, x.qk_row);
            task_product(
                next,
                transposed(k),
                rows(&self.scratch, dim),
                dim,
                dim,
                n,
                true,
            );
        }
    }

    /// The chunk's backward: from `s0`, the gradient of its outputs (token
    /// `i`'s at `d_out[i * x.v_row..]`) and `g`, that of the state after
    /// it, writes its tokens' rows of `gr` and the gradient of `s0` into
    /// `g_before`.
    #[allow(clippy::too_many_arguments)]
    fn backward(
        &mut self,
        x: &HeadIn,
        start: usize,
        n: usize,
        s0: &[f32],
        d_out: &[f32],
        g: &[f32],
        g_before: &mut [f32],
        gr: &mut HeadGrads,
    ) {
        self.prepare(x, start, n, s0);
        let dim = self.dim;
        let (q, k) = (rows_at(x.q, start, x.qk_row), rows_at(x.k, start, x.qk_row));
        let d_o = rows_at(d_out, start, x.v_row);
        let span = start * dim..(start + n) * dim;
        let (gq, gk, gv) = (
            &mut gr.q[span.clone()],
            &mut gr.k[span.clone()],
            &mut gr.v[span],
        );
        self.d_ll[..n].fill(0.0);

        // The state after the chunk: γₙ₋₁ S₀ + Kᵀ diag(w) D.
        task_product(
            &mut self.dd,
            transposed(rows(&self.m, n)),
            d_o,
            n,
            dim,
            n,
            false,
        );
        task_product(&mut self.kg, k, rows(g, dim), n, dim, dim, false);
        let last = self.ll[n - 1];
        for j in 0..n {
            let w = (last - self.ll[j]).exp();
            let mut dw = 0.0f32;
            for a in 0..dim {
                let at = j * dim + a;
                dw += self.kg[at] * self.d[at];
                self.dd[at] += w * self.kg[at];
                self.scratch[at] = w * self.d[at];
            }
            self.d_ll[j] -= dw * w;
            self.d_ll[n - 1] += dw * w;
        }
        task_product(
            gk,
            rows(&self.scratch, dim),
            transposed(rows(g, dim)),
            n,
            dim,
            dim,
            false,
        );
        let gamma = last.exp();
        let mut along = 0.0f32;
        for (dst, (&gs, &s)) in g_before.iter_mut().zip(g.iter().zip(s0)) {
            *dst = gamma * gs;
            along += gs * s;
        }
        self.d_ll[n - 1] += gamma * along;

        // The outputs' γᵣ qᵣS₀.
        for r in 0..n {
            let gamma = self.ll[r].exp();
            let o = &d_out[(start + r) * x.v_row..][..dim];
            let mut along = 0.0f32;
            for (a, &d) in o.iter().enumerate() {
                self.scratch[r * dim + a] = gamma * d;
                along += self.qs[r * dim + a] * d;
            }
            self.d_ll[r] += gamma * along;
        }
        task_product(
            g_before,
            transposed(q),
            rows(&self.scratch, dim),
            dim,
            dim,
            n,
            true,
        );
        task_product(
            gq,
            rows(&self.scratch, dim),
            transposed(rows(s0, dim)),
            n,
            dim,
            dim,
            false,
        );

        // The outputs' M D, and D = T U with T = (I + A)⁻¹.
        task_product(
            &mut self.dm,
            d_o,
            transposed(rows(&self.d, dim)),
            n,
            n,
            dim,
            false,
        );
        task_product(
            &mut self.du,
            transposed(rows(&self.t, n)),
            rows(&self.dd, dim),
            n,
            dim,
            n,
            false,
        );
        task_product(
            &mut self.p,
            rows(&self.dd, dim),
            transposed(rows(&self.u, dim)),
            n,
            n,
            dim,
            false,
        );
        task_product(
            &mut self.x,
            transposed(rows(&self.t, n)),
            rows(&self.p, n),
            n,
            n,
            n,
            false,
        );
        // −(Tᵀ dT) Tᵀ is A's gradient.
        task_product(
            &mut self.da,
            rows(&self.x, n),
            transposed(rows(&self.t, n)),
            n,
            n,
            n,
            false,
        );

        // U = diag(β) (V − diag(γ) K S₀).
        for r in 0..n {
            let (b, gamma) = (self.beta[r], self.ll[r].exp());
            let v = &x.v[(start + r) * x.v_row..][..dim];
            let (mut d_beta, mut along) = (0.0f32, 0.0f32);
            for (a, &va) in v.iter().enumerate() {
                let at = r * dim + a;
                let du = self.du[at];
                gv[at] = b * du;
                d_beta += du * (va - gamma * self.ks[at]);
                along += du * self.ks[at];
                self.scratch[at] = -b * gamma * du;
            }
            gr.beta[start + r] = d_beta;
            self.d_ll[r] -= b * gamma * along;
        }
        task_product(
            gk,
            rows(&self.scratch, dim),
            transposed(rows(s0, dim)),
            n,
            dim,
            dim,
            true,
        );
        task_product(
            g_before,
            transposed(k),
            rows(&self.scratch, dim),
            dim,
            dim,
            n,
            true,
        );

        // A and M through E, K Kᵀ and Q Kᵀ: `p` takes K Kᵀ's gradient, `x`
        // Q Kᵀ's.
        for r in 0..n {
            let b = self.beta[r];
            let mut d_beta = 0.0f32;
            for j in 0..n {
                let at = r * n + j;
                let (mut d_e, mut pk, mut pq) = (0.0f32, 0.0f32, 0.0f32);
                if j < r {
                    let da = -self.da[at];
                    d_e += da * b * self.kk[at];
                    d_beta += da * self.e[at] * self.kk[at];
                    pk = da * b * self.e[at];
                }
                if j <= r {
                    let dm = self.dm[at];
                    d_e += dm * self.qk[at];
                    pq = dm * self.e[at];
                    let s = d_e * self.e[at];
                    self.d_ll[r] += s;
                    self.d_ll[j] -= s;
                }
                self.p[at] = pk;
                self.x[at] = pq;
            }
            gr.beta[start + r] += d_beta;
        }
        // K Kᵀ is symmetric: its gradient's lower half mirrored.
        for r in 0..n {
            for j in 0..r {
                self.p[j * n + r] = self.p[r * n + j];
            }
        }
        task_product(gk, rows(&self.p, n), k, n, dim, n, true);
        task_product(gq, rows(&self.x, n), k, n, dim, n, true);
        task_product(gk, transposed(rows(&self.x, n)), q, n, dim, n, true);

        // Lᵣ sums the log decays up to r.
        let mut sum = 0.0f32;
        for r in (0..n).rev() {
            sum += self.d_ll[r];
            gr.log_decay[start + r] = sum;
        }
    }
}

/// One value head's outputs into `out` (`[t, dim]`), and the state before
/// each chunk into `states` (`[chunks, dim, dim]`, the first all zeros).
fn delta_head_forward(x: &HeadIn, out: &mut [f32], states: &mut [f32]) {
    let (dim, size) = (x.dim, x.dim * x.dim);
    let mut work = Chunk::new(x.chunk.min(x.tokens()).max(1), dim);
    states[..size].fill(0.0);
    for c in 0..x.chunks() {
        let (start, n) = x.span(c);
        let (before, after) = states.split_at_mut((c + 1) * size);
        work.forward(
            x,
            start,
            n,
            &before[c * size..],
            &mut out[start * dim..(start + n) * dim],
            after.get_mut(..size),
        );
    }
}

/// [`delta_head_forward`]'s backward, from the states it kept and the
/// gradient of its outputs (token `i`'s at `d_out[i * x.v_row..]`).
fn delta_head_backward(x: &HeadIn, states: &[f32], d_out: &[f32]) -> HeadGrads {
    let (dim, size) = (x.dim, x.dim * x.dim);
    let mut work = Chunk::new(x.chunk.min(x.tokens()).max(1), dim);
    let mut gr = HeadGrads::new(x.tokens(), dim);
    let mut g = vec![0.0f32; size];
    let mut before = vec![0.0f32; size];
    for c in (0..x.chunks()).rev() {
        let (start, n) = x.span(c);
        work.backward(
            x,
            start,
            n,
            &states[c * size..(c + 1) * size],
            d_out,
            &g,
            &mut before,
            &mut gr,
        );
        std::mem::swap(&mut g, &mut before);
    }
    gr
}

/// One token of one head's gated delta rule, on a `[k.len(), out.len()]`
/// state `S` (row `b` the key index, column `a` the value index), summed in
/// the engine's `delta_head_step` order: `S ← decay·S`,
/// `d ← beta·(v − kᵀS)`, `S ← S + k dᵀ`, `out ← qᵀS`. `out` arrives
/// zeroed. The reference the chunked form is held to.
#[cfg(test)]
fn delta_step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    beta: f32,
    decay: f32,
    out: &mut [f32],
) {
    let dim = out.len();
    let mut sk = vec![0.0f32; dim];
    for (row, &kb) in state.chunks_exact_mut(dim).zip(k) {
        for (s, ska) in row.iter_mut().zip(sk.iter_mut()) {
            *s *= decay;
            *ska += kb * *s;
        }
    }
    let d: Vec<f32> = v.iter().zip(&sk).map(|(&va, &s)| beta * (va - s)).collect();
    for ((row, &ki), &qi) in state.chunks_exact_mut(dim).zip(k).zip(q) {
        for ((s, &dj), o) in row.iter_mut().zip(&d).zip(out.iter_mut()) {
            *s += ki * dj;
            *o += qi * *s;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// What a tensor's gradient is of: the indexer's loss for the
    /// indexer's own weights, the rest of the objective for every other.
    fn along(name: &str, loss: Loss) -> f32 {
        if name.contains("indexer.") {
            loss.indexer
        } else {
            loss.ce + loss.aux + loss.weighted_head()
        }
    }

    /// [`tiny`] as either architecture.
    pub(crate) fn tiny_of(arch: Arch) -> Config {
        match arch {
            Arch::Qwen4Exp => tiny(),
            Arch::Qwen35Moe => tiny().single_stream(),
            _ => plain_of(arch),
        }
    }

    /// A tiny model of an architecture that is only adapted, each with what
    /// sets it apart: Llama's rotation with factors of its own, the biases
    /// of Qwen2, the norms of Qwen3, and the routed experts of its mixture.
    fn plain_of(arch: Arch) -> Config {
        let moe = arch == Arch::Qwen3Moe;
        Config {
            arch,
            experts: if moe { 4 } else { 0 },
            experts_used: if moe { 2 } else { 0 },
            expert_ffn: if moe { 6 } else { 0 },
            shared_ffn: 0,
            aux_coef: if moe { 0.01 } else { 0.0 },
            rope_dim: 4,
            interval: 1,
            ssm_k_heads: 0,
            ssm_v_heads: 0,
            ssm_dim: 0,
            conv: 0,
            plain: Some(Plain {
                ffn: if moe { 0 } else { 12 },
                bias: arch == Arch::Qwen2,
                qk_norm: matches!(arch, Arch::Qwen3 | Arch::Qwen3Moe),
                tied: arch == Arch::Qwen3,
                rope_factors: arch == Arch::Llama,
            }),
            ..tiny().single_stream()
        }
    }

    /// [`tiny_of`] every architecture that is only adapted.
    pub(crate) fn every_plain() -> impl Iterator<Item = Config> {
        Arch::ADAPTED.into_iter().map(tiny_of)
    }

    pub(crate) fn tiny() -> Config {
        Config {
            arch: Arch::Qwen4Exp,
            vocab: 11,
            hidden: 8,
            experts: 4,
            experts_used: 2,
            expert_ffn: 6,
            shared_ffn: 5,
            aux_coef: 0.01,
            layers: 2,
            heads: 2,
            kv_heads: 1,
            head_dim: 4,
            hc: 3,
            hc_rank: 5,
            context: 64,
            rope_base: 10000.0,
            rope_dim: 2,
            eps: 1e-5,
            interval: 2,
            ssm_k_heads: 1,
            ssm_v_heads: 2,
            ssm_dim: 4,
            conv: 3,
            chunk: 3,
            idx_heads: 2,
            idx_dim: 4,
            idx_top_k: 8,
            ratio: 2,
            idx_coef: 0.3,
            ple: Some(PleConfig {
                layer: 0,
                ngram: 3,
                heads_per_ngram: 2,
                kernel: 2,
                multipliers: vec![1_000_003, 2_000_029, 3_000_017],
                sizes: vec![5, 7, 11, 13],
                eos: 10,
            }),
            mtp: false,
            beside: None,
            plain: None,
        }
    }

    /// [`tiny_of`] with the head counts a size like `7B-A1B` is given, which
    /// are no powers of two.
    pub(crate) fn many_headed(arch: Arch) -> Config {
        Config {
            hidden: 40,
            heads: 10,
            kv_heads: 2,
            ssm_k_heads: 10,
            ssm_v_heads: 20,
            mtp: true,
            ..tiny_of(arch)
        }
    }

    /// Every shape a run trains: either architecture, without a
    /// multi-token-prediction head and with one, and with many heads.
    pub(crate) fn every_tiny() -> impl Iterator<Item = Config> {
        Arch::ALL.into_iter().flat_map(|arch| {
            let [without, with] = [false, true].map(|mtp| Config {
                mtp,
                ..tiny_of(arch)
            });
            [without, with, many_headed(arch)]
        })
    }

    /// A target marked as ignored adds nothing: the loss is the mean over the
    /// others, and two halves' gradients weighted by their counts add up to
    /// the whole one's.
    #[test]
    fn ignored_targets_are_not_learned() {
        use crate::train::IGNORED;
        let cfg = Config {
            aux_coef: 0.0,
            ..tiny_of(Arch::Qwen35Moe)
        };
        let model = Model::new(cfg.clone(), 5);
        let tokens: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        let targets: Vec<u32> = vec![1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
        let first: Vec<u32> = (0..10)
            .map(|i| if i < 4 { targets[i] } else { IGNORED })
            .collect();
        let rest: Vec<u32> = (0..10)
            .map(|i| if i < 4 { IGNORED } else { targets[i] })
            .collect();
        let logits = model.logits(&tokens);
        let v = cfg.vocab;
        let ce = |i: usize| {
            let row = &logits[i * v..(i + 1) * v];
            let top = row.iter().cloned().fold(f32::MIN, f32::max);
            let sum: f32 = row.iter().map(|x| (x - top).exp()).sum();
            -(row[targets[i] as usize] - top - sum.ln())
        };
        let want: f32 = (0..4).map(ce).sum::<f32>() / 4.0;
        let got = model.forward_backward(&tokens, &first, None).ce;
        assert!((got - want).abs() < 1e-4, "{got} vs {want}");
        let grad = |t: &[u32]| {
            let mut g = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, t, Some(&mut g));
            g
        };
        let (a, b, all) = (grad(&first), grad(&rest), grad(&targets));
        let mut largest = 0f32;
        for ((&a, &b), &all) in a.iter().zip(b.iter()).zip(all.iter()) {
            largest = largest.max(all.abs());
            assert!(
                (4.0 * a + 6.0 * b - 10.0 * all).abs() < 1e-4 * (1.0 + 10.0 * all.abs()),
                "{a} {b} {all}"
            );
        }
        assert!(largest > 1e-3);
        let none = vec![IGNORED; 10];
        assert_eq!(model.forward_backward(&tokens, &none, None).ce, 0.0);
    }

    /// Every tensor's largest gradient against a central difference.
    #[test]
    fn gradients_match_finite_differences() {
        for tiny in every_tiny().chain(every_plain()) {
            let mut model = Model::new(tiny, 7);
            // Every matrix at one moderate scale, the out-mix weights off zero:
            // at initialization some paths are products of several small
            // projections, too faint for a finite difference to see.
            let mut rng = Rng::new(3);
            for spec in model.layout.specs.clone() {
                if spec.dims.len() == 2 {
                    for v in &mut model.params[spec.offset..spec.offset + spec.len()] {
                        *v = rng.normal() * 0.5;
                    }
                }
            }
            let tokens: Vec<u32> = vec![1, 5, 2, 9, 4, 4, 7, 3];
            let targets: Vec<u32> = vec![5, 2, 9, 4, 4, 7, 3, 1];
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for spec in model.layout.specs.clone() {
                // Part of the rotation, not a weight.
                if spec.name == "rope_freqs.weight" {
                    continue;
                }
                let (at, analytic) = (spec.offset..spec.offset + spec.len())
                    .map(|i| (i, grads[i]))
                    .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                    .unwrap();
                assert!(
                    analytic.abs() > 1e-6,
                    "{} {} is not connected to the loss",
                    model.cfg.arch.name(),
                    spec.name
                );
                let eps = 1e-3f32;
                let original = model.params[at];
                model.params[at] = original + eps;
                let up = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                model.params[at] = original - eps;
                let down = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                model.params[at] = original;
                let numeric = (up - down) / (2.0 * eps);
                let noise = f32::EPSILON * up.abs().max(1.0) / eps;
                let difference = (numeric - analytic).abs();
                assert!(
                    difference <= noise + 1e-2 * analytic.abs(),
                    "{}[{}]: analytic {analytic}, numeric {numeric}",
                    spec.name,
                    at - spec.offset
                );
            }
        }
    }

    /// The partial rotation is the engine's, position by position, and its
    /// inverse undoes it.
    #[test]
    fn the_partial_rotation_is_the_engines() {
        let (heads, hd, rd, base, rows) = (2, 8, 4, 10000.0f32, 5);
        let original: Vec<f32> = (0..rows * heads * hd)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let mut ours = original.clone();
        let rotation = Rotation::new(rd, base, None, false);
        rotate(&mut ours, heads, hd, &rotation, false);
        for pos in 0..rows {
            let mut theirs = original[pos * heads * hd..(pos + 1) * heads * hd].to_vec();
            orangu::engine::tensor::rope_apply_inplace(&mut theirs, heads, hd, rd, pos, base);
            for (a, b) in ours[pos * heads * hd..(pos + 1) * heads * hd]
                .iter()
                .zip(&theirs)
            {
                assert!((a - b).abs() < 1e-6, "position {pos}: {a} vs {b}");
            }
        }
        rotate(&mut ours, heads, hd, &rotation, true);
        for (a, b) in ours.iter().zip(&original) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    /// One step of the recurrence is the engine's, value for value.
    #[test]
    fn the_delta_step_is_the_engines() {
        let dim = 4;
        let wave =
            |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * k).sin()).collect() };
        let (q, k, v) = (wave(dim, 0.7), wave(dim, 1.3), wave(dim, 0.4));
        let mut ours = wave(dim * dim, 0.21);
        let mut theirs = ours.clone();
        let mut out_ours = vec![0.0; dim];
        let mut out_theirs = vec![0.0; dim];
        let (mut sk, mut d) = (vec![0.0; dim], vec![0.0; dim]);
        delta_step(&mut ours, &q, &k, &v, 0.6, 0.9, &mut out_ours);
        orangu::engine::arch::qwen_hybrid::delta_head_step(
            &mut theirs,
            &q,
            &k,
            &v,
            0.6,
            0.9,
            &mut out_theirs,
            &mut sk,
            &mut d,
        );
        assert_eq!(ours, theirs);
        assert_eq!(out_ours, out_theirs);
    }

    /// The whole model on the card — every product, routed experts
    /// included — gives the processor's loss and gradients, to rounding.
    #[test]
    fn the_card_trains_what_the_processor_trains() {
        // Every token through every expert; then more experts than there are
        // tokens, so that some are sent none.
        for (tiny, experts, experts_used) in
            every_tiny().flat_map(|c| [(c.clone(), 4, 4), (c, 48, 1)])
        {
            if accel::card().is_none() {
                println!("no card; skipping");
                return;
            }
            let model = Model::new(
                Config {
                    experts,
                    experts_used,
                    ..tiny
                },
                17,
            );
            let vocab = model.cfg.vocab as u32;
            let tokens: Vec<u32> = (0..40).map(|i| (i * 7) % vocab).collect();
            let targets: Vec<u32> = tokens.iter().map(|t| (t + 1) % vocab).collect();
            let on = |name: &'static str| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(4)
                    .thread_name(move |i| format!("{name}-{i}"))
                    .build()
                    .unwrap();
                pool.install(|| {
                    let mut g = Aligned::zeros(model.layout.total);
                    let loss = model.forward_backward(&tokens, &targets, Some(&mut g));
                    (loss.objective(), g.to_vec())
                })
            };
            let (cpu_loss, cpu) = on(accel::FORCE_CPU);
            let (card_loss, card) = on(accel::FORCE_CARD);
            assert!(
                (cpu_loss - card_loss).abs() <= 1e-4 * cpu_loss.abs(),
                "{cpu_loss} vs {card_loss}"
            );
            let scale = cpu.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for spec in &model.layout.specs {
                for at in spec.offset..spec.offset + spec.len() {
                    assert!(
                        (cpu[at] - card[at]).abs() <= 1e-3 * scale,
                        "{}[{}]: processor {}, card {}",
                        spec.name,
                        at - spec.offset,
                        cpu[at],
                        card[at]
                    );
                }
            }
        }
    }

    /// Kept intermediates and recomputed ones give the same gradients, bit
    /// for bit.
    #[test]
    fn kept_intermediates_change_nothing() {
        for tiny in every_tiny() {
            use std::sync::atomic::Ordering::Relaxed;
            let tokens: Vec<u32> = vec![1, 5, 2, 9, 4, 4, 7, 3, 2, 8];
            let targets: Vec<u32> = vec![5, 2, 9, 4, 4, 7, 3, 2, 8, 1];
            let model = Model::new(tiny, 11);
            let grads = || {
                let mut g = Aligned::zeros(model.layout.total);
                let loss = model
                    .forward_backward(&tokens, &targets, Some(&mut g))
                    .objective();
                (loss, g.to_vec())
            };
            let kept = grads();
            // A budget already spent keeps nothing.
            KEPT_BYTES.fetch_add(usize::MAX / 2, Relaxed);
            let recomputed = grads();
            KEPT_BYTES.fetch_sub(usize::MAX / 2, Relaxed);
            assert_eq!(kept, recomputed);
        }
    }

    /// Every element of the delta rule's own parameters against a central
    /// difference, not just each tensor's largest.
    #[test]
    fn every_delta_rule_parameter_has_its_gradient() {
        for tiny in every_tiny() {
            // Every token uses every expert: a finite difference must not move
            // a token from one expert to another, which is a jump, not a slope.
            let cfg = Config {
                experts_used: 4,
                ..tiny
            };
            let mut model = Model::new(cfg, 9);
            let tokens: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6];
            let targets: Vec<u32> = vec![1, 4, 1, 5, 9, 2, 6, 5];
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for spec in model.layout.specs.clone() {
                let n = spec.name.as_str();
                if !(n.ends_with("ssm_a_log")
                    || n.ends_with("ssm_dt.bias")
                    || n.ends_with("ssm_conv1d.weight")
                    || n.ends_with("ssm_norm.weight"))
                {
                    continue;
                }
                for at in spec.offset..spec.offset + spec.len() {
                    let eps = 1e-3f32;
                    let original = model.params[at];
                    model.params[at] = original + eps;
                    let up = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                    model.params[at] = original - eps;
                    let down = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                    model.params[at] = original;
                    let numeric = (up - down) / (2.0 * eps);
                    let noise = f32::EPSILON * up.abs().max(1.0) / eps;
                    assert!(
                        (numeric - grads[at]).abs() <= noise + 1e-2 * grads[at].abs(),
                        "{n}[{}]: analytic {}, numeric {numeric}",
                        at - spec.offset,
                        grads[at]
                    );
                }
            }
        }
    }

    /// One head's inputs for the chunked form's checks: `t` tokens `dim`
    /// wide, the queries and keys of unit length, the decays in (0, 1).
    /// In order: `q`, `k`, `v`, `beta`, the log decay.
    fn head_inputs(t: usize, dim: usize) -> [Vec<f32>; 5] {
        let wave =
            |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * k).sin()).collect() };
        let unit = |mut x: Vec<f32>| {
            for row in x.chunks_exact_mut(dim) {
                let len = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                row.iter_mut().for_each(|v| *v /= len);
            }
            x
        };
        let q = unit(wave(t * dim, 0.7));
        let k = unit(wave(t * dim, 1.3));
        let v = wave(t * dim, 0.4);
        let beta: Vec<f32> = (0..t)
            .map(|i| 0.3 + 0.4 * (i as f32 * 0.9).sin().abs())
            .collect();
        let log_decay: Vec<f32> = (0..t)
            .map(|i| -0.05 - 0.3 * (i as f32 * 0.5).cos().abs())
            .collect();
        [q, k, v, beta, log_decay]
    }

    /// The chunked form gives the recurrence's outputs, and its states
    /// before each chunk, to rounding: for chunks that divide the sequence,
    /// that do not, and one longer than it.
    /// Only the projections that write into the residual start small: the
    /// hyper-connection's own `hc_ffn_down` is not one of them.
    #[test]
    fn only_residual_writers_start_small() {
        let model = Model::new(tiny(), 1);
        let spread = |name: &str| -> f32 {
            let spec = model.layout.specs.iter().find(|s| s.name == name).unwrap();
            let values = model.tensor(spec.offset, spec.len());
            (values.iter().map(|v| v * v).sum::<f32>() / values.len() as f32).sqrt()
        };
        let full = spread("blk.0.hc_attn_down.weight");
        assert!((full - 0.02).abs() < 0.002, "{full}");
        assert!((spread("blk.0.hc_ffn_down.weight") - full).abs() < 0.002);
        assert!(spread("blk.0.ssm_out.weight") < 0.8 * full);
    }

    #[test]
    fn the_chunked_form_is_the_recurrence() {
        let (t, dim) = (11, 8);
        let [q, k, v, beta, log_decay] = head_inputs(t, dim);
        let mut state = vec![0.0f32; dim * dim];
        let mut expected = vec![0.0f32; t * dim];
        let mut states = Vec::new();
        for i in 0..t {
            states.push(state.clone());
            let r = i * dim..(i + 1) * dim;
            delta_step(
                &mut state,
                &q[r.clone()],
                &k[r.clone()],
                &v[r.clone()],
                beta[i],
                log_decay[i].exp(),
                &mut expected[r],
            );
        }
        for chunk in [1, 3, 4, 11, 16] {
            let x = HeadIn {
                q: &q,
                k: &k,
                qk_row: dim,
                v: &v,
                v_row: dim,
                beta: &beta,
                log_decay: &log_decay,
                dim,
                chunk,
            };
            let mut out = vec![f32::NAN; t * dim];
            let mut kept = vec![f32::NAN; x.chunks() * dim * dim];
            delta_head_forward(&x, &mut out, &mut kept);
            for (i, (a, b)) in out.iter().zip(&expected).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                    "chunk {chunk}, out[{i}]: {a} vs {b}"
                );
            }
            for c in 0..x.chunks() {
                let size = dim * dim;
                for (a, b) in kept[c * size..(c + 1) * size]
                    .iter()
                    .zip(&states[c * chunk])
                {
                    assert!(
                        (a - b).abs() <= 1e-5 * (1.0 + b.abs()),
                        "chunk {chunk}, state {c}: {a} vs {b}"
                    );
                }
            }
        }
    }

    /// Every input of the chunked form against a central difference of
    /// `Σ w ⊙ out`, over chunks that do and do not divide the sequence.
    #[test]
    fn the_chunked_backward_is_its_finite_difference() {
        let (t, dim) = (7, 4);
        let [q, k, v, beta, log_decay] = head_inputs(t, dim);
        let w: Vec<f32> = (0..t * dim).map(|i| (i as f32 * 0.37).cos()).collect();
        for chunk in [3, 7] {
            let loss = |inputs: [&[f32]; 5]| {
                let x = HeadIn {
                    q: inputs[0],
                    k: inputs[1],
                    qk_row: dim,
                    v: inputs[2],
                    v_row: dim,
                    beta: inputs[3],
                    log_decay: inputs[4],
                    dim,
                    chunk,
                };
                let mut out = vec![0.0f32; t * dim];
                let mut states = vec![0.0f32; x.chunks() * dim * dim];
                delta_head_forward(&x, &mut out, &mut states);
                (out.iter().zip(&w).map(|(o, w)| o * w).sum::<f32>(), states)
            };
            let inputs = [
                q.clone(),
                k.clone(),
                v.clone(),
                beta.clone(),
                log_decay.clone(),
            ];
            let (_, states) = loss([&q, &k, &v, &beta, &log_decay]);
            let x = HeadIn {
                q: &q,
                k: &k,
                qk_row: dim,
                v: &v,
                v_row: dim,
                beta: &beta,
                log_decay: &log_decay,
                dim,
                chunk,
            };
            let gr = delta_head_backward(&x, &states, &w);
            let analytic = [&gr.q, &gr.k, &gr.v, &gr.beta, &gr.log_decay];
            for (which, name) in ["q", "k", "v", "beta", "log_decay"].iter().enumerate() {
                for at in 0..inputs[which].len() {
                    let eps = 1e-2f32;
                    let mut moved = inputs.clone();
                    moved[which][at] += eps;
                    let up = loss([&moved[0], &moved[1], &moved[2], &moved[3], &moved[4]]).0;
                    moved[which][at] -= 2.0 * eps;
                    let down = loss([&moved[0], &moved[1], &moved[2], &moved[3], &moved[4]]).0;
                    let numeric = (up - down) / (2.0 * eps);
                    let got = analytic[which][at];
                    assert!(
                        (numeric - got).abs() <= 2e-3 + 2e-2 * got.abs(),
                        "chunk {chunk}, {name}[{at}]: analytic {got}, numeric {numeric}"
                    );
                }
            }
        }
    }

    /// The delta rule's chunk changes its arithmetic, not its answer: the
    /// gradients of a chunk a token long, of three, and of one spanning
    /// the sequence agree to rounding.
    #[test]
    fn the_chunk_changes_the_gradient_only_by_rounding() {
        let tokens: Vec<u32> = (0..24).map(|i| (i * 7 % 11) as u32).collect();
        let targets: Vec<u32> = (0..24).map(|i| (i * 5 % 11) as u32).collect();
        let gradient = |chunk: usize| {
            let model = Model::new(Config { chunk, ..tiny() }, 9);
            let mut grads = Aligned::zeros(model.layout.total);
            let loss = model
                .forward_backward(&tokens, &targets, Some(&mut grads))
                .objective();
            (loss, grads.to_vec())
        };
        let (loss, reference) = gradient(100);
        assert!(reference.iter().any(|g| *g != 0.0));
        for chunk in [1, 3, 20] {
            let (other_loss, other) = gradient(chunk);
            assert!(
                (other_loss - loss).abs() <= 1e-5 * loss.abs(),
                "chunk {chunk}: loss {other_loss} vs {loss}"
            );
            let scale = reference.iter().fold(0.0f32, |m, g| m.max(g.abs()));
            for (i, (a, b)) in other.iter().zip(&reference).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4 * scale,
                    "chunk {chunk}, gradient {i}: {a} vs {b}"
                );
            }
        }
    }

    /// Every element of the router, the shared gate and the experts against
    /// a central difference, the balancing term included. Every token uses
    /// every expert, so a difference cannot move a token between experts.
    #[test]
    fn every_routing_parameter_has_its_gradient() {
        for tiny in every_tiny() {
            let cfg = Config {
                experts_used: 4,
                aux_coef: 0.5,
                ..tiny
            };
            let mut model = Model::new(cfg, 13);
            let tokens: Vec<u32> = vec![2, 7, 1, 8, 2, 8, 1, 8];
            let targets: Vec<u32> = vec![7, 1, 8, 2, 8, 1, 8, 2];
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for spec in model.layout.specs.clone() {
                let n = spec.name.as_str();
                if !(n.contains("ffn_gate_inp") || n.contains("_exps") || n.contains("_shexp")) {
                    continue;
                }
                for at in (spec.offset..spec.offset + spec.len()).step_by(7) {
                    let eps = 1e-3f32;
                    let original = model.params[at];
                    model.params[at] = original + eps;
                    let up = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                    model.params[at] = original - eps;
                    let down = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                    model.params[at] = original;
                    let numeric = (up - down) / (2.0 * eps);
                    let noise = f32::EPSILON * up.abs().max(1.0) / eps;
                    assert!(
                        (numeric - grads[at]).abs() <= noise + 1e-2 * grads[at].abs(),
                        "{n}[{}]: analytic {}, numeric {numeric}",
                        at - spec.offset,
                        grads[at]
                    );
                }
            }
        }
    }

    /// The routing rule: the top `experts_used` by probability, ties to the
    /// lower index, weighted by their probabilities over the chosen ones.
    #[test]
    fn a_token_takes_its_most_probable_experts() {
        let model = Model::new(tiny(), 17);
        let (h, ne) = (model.cfg.hidden, model.cfg.experts);
        let x: Vec<f32> = (0..3 * h).map(|i| (i as f32 * 0.31).cos()).collect();
        let FfnOffsets::Moe(m) = model.layout.layers[0].ffn else {
            unreachable!("its blocks route experts");
        };
        let (_, c) = model.moe_forward(m, &x, 3);
        for i in 0..3 {
            let p = &c.probs[i * ne..(i + 1) * ne];
            assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
            let want: Vec<usize> = order[..model.cfg.experts_used].to_vec();
            let got: Vec<usize> = c.chosen[i].iter().map(|&(e, _)| e).collect();
            assert_eq!(got, want);
            let total: f32 = c.chosen[i].iter().map(|&(_, w)| w).sum();
            assert!((total - 1.0).abs() < 1e-5);
        }
    }

    /// The selection rule, on the engine's own cases: a short context sees
    /// everything, the tail is always attended and the budget buys whole
    /// blocks, and equal scores break towards the earlier position.
    #[test]
    fn the_selection_is_the_engines() {
        assert_eq!(select_positions(&[0.0], 5, 4, 1), vec![0, 1, 2, 3, 4]);
        // Ten visible, blocks of 4: positions 8 and 9 are the tail,
        // taken with the better block.
        assert_eq!(
            select_positions(&[1.0, 3.0], 10, 4, 1),
            vec![4, 5, 6, 7, 8, 9]
        );
        assert_eq!(
            select_positions(&[2.0, 2.0], 10, 4, 1),
            vec![0, 1, 2, 3, 8, 9]
        );
    }

    /// Attention over a selection of every visible position is the dense
    /// causal attention, forward and back; and its gradient matches a
    /// central difference on a real selection.
    #[test]
    fn attention_over_a_selection() {
        let cfg = tiny();
        let (heads, kvh, hd, t) = (cfg.heads, cfg.kv_heads, cfg.head_dim, 6);
        let wave =
            |n: usize, k: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * k).sin()).collect() };
        let (q, k, v) = (
            wave(t * heads * hd, 0.37),
            wave(t * kvh * hd, 0.53),
            wave(t * kvh * hd, 0.29),
        );
        let all: Vec<Vec<usize>> = (0..t).map(|i| (0..=i).collect()).collect();
        let (ctx, probs) = attention_selected(&q, &k, &v, &all, (heads, kvh, hd));
        let dense = attention(&q, &k, &v, &cfg.attention(), t);
        for (a, b) in ctx.iter().zip(dense.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        let d_ctx = wave(t * heads * hd, 0.71);
        let (dq, dk, dv) =
            attention_selected_backward(&q, &k, &v, &all, &probs, &d_ctx, (heads, kvh, hd));
        let (eq, ek, ev) = attention_backward(&q, &k, &v, &d_ctx, &cfg.attention(), t);
        for (a, b) in dq
            .iter()
            .chain(dk.iter())
            .chain(dv.iter())
            .zip(eq.iter().chain(ek.iter()).chain(ev.iter()))
        {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        // A real selection: the loss `sum(d_ctx ⊙ ctx)` against a central
        // difference in every input.
        let sel: Vec<Vec<usize>> = (0..t)
            .map(|i| (0..=i).filter(|j| j % 2 == 0 || *j == i).collect())
            .collect();
        let (_, probs) = attention_selected(&q, &k, &v, &sel, (heads, kvh, hd));
        let (dq, dk, dv) =
            attention_selected_backward(&q, &k, &v, &sel, &probs, &d_ctx, (heads, kvh, hd));
        let loss = |q: &[f32], k: &[f32], v: &[f32]| -> f32 {
            let (c, _) = attention_selected(q, k, v, &sel, (heads, kvh, hd));
            c.iter().zip(&d_ctx).map(|(a, b)| a * b).sum()
        };
        let eps = 1e-3f32;
        for (which, grad) in [(0, &dq), (1, &dk), (2, &dv)] {
            for at in 0..grad.len() {
                let mut ins = [q.clone(), k.clone(), v.clone()];
                ins[which][at] += eps;
                let up = loss(&ins[0], &ins[1], &ins[2]);
                ins[which][at] -= 2.0 * eps;
                let down = loss(&ins[0], &ins[1], &ins[2]);
                let numeric = (up - down) / (2.0 * eps);
                assert!(
                    (numeric - grad[at]).abs() < 2e-3 + 1e-2 * grad[at].abs(),
                    "input {which}[{at}]: {} vs {numeric}",
                    grad[at]
                );
            }
        }
    }

    /// The narrow product is the product it stands for.
    #[test]
    fn the_narrow_product_is_its_definition() {
        let (t, k, n) = (37, 2 * GAMMA_BLOCK + 13, 3);
        let mut rng = Rng::new(11);
        let mut fill = |len: usize| (0..len).map(|_| rng.normal()).collect::<Vec<f32>>();
        let (x, w) = (fill(t * k), fill(n * k));
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-4 * (1.0 + b.abs());
        let mut out = vec![0.0; t * n];
        narrow_product(&mut out, &x, &w, t, k, n);
        for i in 0..t {
            for s in 0..n {
                let want: f32 = (0..k).map(|j| x[i * k + j] * w[s * k + j]).sum();
                assert!(close(out[i * n + s], want), "product ({i}, {s})");
            }
        }
    }

    /// The indexer learns where the attention looks: training lowers its
    /// KL divergence from the attention's own mass per block.
    #[test]
    fn the_indexer_learns_where_attention_looks() {
        let mut model = Model::new(
            Config {
                idx_coef: 1.0,
                ..tiny()
            },
            21,
        );
        let tokens: Vec<u32> = vec![1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4];
        let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
        let first = model.forward_backward(&tokens, &targets, None).indexer;
        let idx: Vec<std::ops::Range<usize>> = model
            .layout
            .specs
            .iter()
            .filter(|s| s.name.contains("indexer."))
            .map(|s| s.offset..s.offset + s.len())
            .collect();
        for _ in 0..300 {
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for r in &idx {
                for i in r.clone() {
                    model.params[i] -= 2.0 * grads[i];
                }
            }
        }
        let last = model.forward_backward(&tokens, &targets, None).indexer;
        assert!(last < first * 0.7, "indexer loss {first} -> {last}");
    }

    /// With the budget below the sequence, attention reads only what the
    /// indexer selects, and the model still learns.
    #[test]
    fn a_sparse_model_learns_too() {
        let mut model = Model::new(
            Config {
                idx_top_k: 2,
                ..tiny()
            },
            23,
        );
        let tokens: Vec<u32> = (0..16).map(|i| (i % 4) as u32 + 1).collect();
        let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
        let first = model.forward_backward(&tokens, &targets, None).ce;
        for _ in 0..200 {
            let mut grads = Aligned::zeros(model.layout.total);
            model.forward_backward(&tokens, &targets, Some(&mut grads));
            for (p, g) in model.params.iter_mut().zip(grads.iter()) {
                *p -= 0.5 * g;
            }
        }
        let last = model.forward_backward(&tokens, &targets, None).ce;
        assert!(last < first * 0.5, "loss {first} -> {last}");
    }

    /// The hash puts every head in its own slice of the table, and an EOS
    /// cuts the context before it but not the token itself.
    #[test]
    fn the_ngram_hash_keeps_heads_apart_and_stops_at_eos() {
        let p = tiny().ple.unwrap();
        let offsets = p.offsets();
        let rows = p.hash(&[1, 2, 3, 10, 4, 5]);
        for token in rows.chunks(p.heads()) {
            for (h, &r) in token.iter().enumerate() {
                assert!(r as u64 >= offsets[h] && (r as u64) < offsets[h] + p.sizes[h]);
            }
        }
        // After the EOS, 4 sees no predecessors: it hashes as the first
        // token of a sequence would.
        let fresh = p.hash(&[4]);
        assert_eq!(&rows[4 * p.heads()..5 * p.heads()], &fresh[..]);
        // The EOS itself still sees the token before it.
        let eos_alone = p.hash(&[10]);
        assert_ne!(&rows[3 * p.heads()..4 * p.heads()], &eos_alone[..]);
    }

    /// Every few elements of the n-gram embedding's tensors, the table
    /// included, against a central difference. Routing held fixed.
    #[test]
    fn every_ple_parameter_has_its_gradient() {
        let mut model = Model::new(
            Config {
                experts_used: 4,
                ..tiny()
            },
            31,
        );
        let tokens: Vec<u32> = vec![1, 2, 3, 1, 2, 3, 10, 4];
        let targets: Vec<u32> = vec![2, 3, 1, 2, 3, 10, 4, 5];
        let mut grads = Aligned::zeros(model.layout.total);
        model.forward_backward(&tokens, &targets, Some(&mut grads));
        let mut checked = 0;
        for spec in model.layout.specs.clone() {
            if !(spec.name.contains("ple_") || spec.name.contains("per_layer_token_embd")) {
                continue;
            }
            for at in (spec.offset..spec.offset + spec.len()).step_by(3) {
                let eps = 3e-4f32;
                let original = model.params[at];
                model.params[at] = original + eps;
                let up = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                model.params[at] = original - eps;
                let down = along(&spec.name, model.forward_backward(&tokens, &targets, None));
                model.params[at] = original;
                let numeric = (up - down) / (2.0 * eps);
                let noise = f32::EPSILON * up.abs().max(1.0) / eps;
                assert!(
                    (numeric - grads[at]).abs() <= noise + 1e-2 * grads[at].abs(),
                    "{}[{}]: analytic {}, numeric {numeric}",
                    spec.name,
                    at - spec.offset,
                    grads[at]
                );
                checked += 1;
            }
        }
        assert!(checked > 100);
    }

    /// Writes `model` as an F32 `qwen4exp` file the engine can load.
    pub(crate) fn write_f32(model: &Model, path: &std::path::Path) {
        let plans: Vec<crate::write::TensorPlan> = model
            .file_specs()
            .into_iter()
            .map(|(name, dims)| crate::write::TensorPlan {
                name,
                dims,
                ggml_type: orangu::quantize::GGML_TYPE_F32,
            })
            .collect();
        crate::write::write(
            path,
            &model.file_metadata(),
            &plans,
            |p| Ok(model.file_values(&p.name).unwrap()),
            &|_, _, _| {},
        )
        .unwrap();
    }

    /// A trained model, written out and served by the engine, gives the
    /// trainer's own logits at every position: densely, and with the
    /// indexer choosing what attention reads.
    #[test]
    fn the_engine_serves_what_was_trained() {
        for arch in Arch::ALL {
            // The indexer reading everything and selecting; then a token sent
            // to one expert, to all of them, and to a few of many.
            for (top_k, experts, experts_used) in
                [(8, 4, 2), (2, 4, 2), (2, 6, 1), (2, 3, 3), (2, 40, 5)]
            {
                let mut model = Model::new(
                    Config {
                        idx_top_k: top_k,
                        experts,
                        experts_used,
                        ..tiny_of(arch)
                    },
                    41,
                );
                let tokens: Vec<u32> = vec![1, 2, 3, 1, 2, 3, 10, 4, 5, 6];
                let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
                for _ in 0..30 {
                    let mut grads = Aligned::zeros(model.layout.total);
                    model.forward_backward(&tokens, &targets, Some(&mut grads));
                    for (p, g) in model.params.iter_mut().zip(grads.iter()) {
                        *p -= 0.3 * g;
                    }
                }
                let dir = tempfile::tempdir().unwrap();
                let path = dir.path().join("q4.gguf");
                write_f32(&model, &path);
                let loaded = orangu::engine::loader::LoadedModel::open(&path).unwrap();
                let backend: std::sync::Arc<dyn orangu::engine::backend::Backend> =
                    std::sync::Arc::new(orangu::engine::backend::CpuBackend);
                let served = orangu::engine::build::model(&loaded, &backend).unwrap();
                let mut cache = served.new_kv_cache(64);
                let theirs = served
                    .forward_all_logits(&mut cache, &tokens, 0, 0)
                    .unwrap();
                let ours = model.logits(&tokens);
                let v = model.cfg.vocab;
                assert_eq!(theirs.len(), tokens.len());
                assert!(theirs.iter().all(|r| r.len() == v));
                // Not a model that answers the same whatever it was trained to.
                let fresh = Model::new(
                    Config {
                        idx_top_k: top_k,
                        experts,
                        experts_used,
                        ..tiny_of(arch)
                    },
                    41,
                )
                .logits(&tokens);
                assert!(fresh.iter().zip(&ours).any(|(a, b)| (a - b).abs() > 1e-2));
                for (i, row) in theirs.iter().enumerate() {
                    for (j, (&a, &b)) in row.iter().zip(&ours[i * v..(i + 1) * v]).enumerate() {
                        assert!(
                            (a - b).abs() < 1e-3 * (1.0 + b.abs()),
                            "{} top_k {top_k}, {experts_used} of {experts} experts, position {i}, logit {j}: engine {a}, trainer {b}",
                            arch.name()
                        );
                    }
                }
            }
        }
    }

    /// The multi-token-prediction head, trained and written into the model's
    /// own file, and driven by the engine a token at a time from the model's
    /// states, gives the trainer's own predictions at every position — past
    /// the indexer's budget too, which a head's attention does not select
    /// by.
    #[test]
    fn the_engine_runs_the_head_that_was_trained() {
        for tiny in every_tiny().filter(|c| c.mtp) {
            let arch = tiny.arch;
            let cfg = Config {
                idx_top_k: tiny.idx_top_k.min(2),
                ..tiny
            };
            let mut model = Model::new(cfg.clone(), 43);
            let tokens: Vec<u32> = vec![1, 2, 3, 1, 2, 3, 10, 4, 5, 6];
            let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
            let first = model
                .forward_backward(&tokens, &targets, None)
                .head
                .unwrap();
            for _ in 0..30 {
                let mut grads = Aligned::zeros(model.layout.total);
                model.forward_backward(&tokens, &targets, Some(&mut grads));
                for (p, g) in model.params.iter_mut().zip(grads.iter()) {
                    *p -= 0.3 * g;
                }
            }
            let last = model
                .forward_backward(&tokens, &targets, None)
                .head
                .unwrap();
            assert!(last.loss < first.loss, "{} -> {}", first.loss, last.loss);

            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("mtp.gguf");
            write_f32(&model, &path);
            let loaded = orangu::engine::loader::LoadedModel::open(&path).unwrap();
            let backend: std::sync::Arc<dyn orangu::engine::backend::Backend> =
                std::sync::Arc::new(orangu::engine::backend::CpuBackend);
            let served = orangu::engine::build::model(&loaded, &backend).unwrap();
            let head = served.load_mtp_head(&loaded, &backend).unwrap();
            let width = head.state_width();
            assert_eq!(width, cfg.wide());
            let mut cache = served.new_kv_cache(64);
            let (logits, states) = served
                .forward_all_logits_with_states(&mut cache, &tokens, 0, 0)
                .unwrap();
            // The model itself is served as it is without the head.
            for (row, ours) in logits.iter().zip(model.logits(&tokens).chunks(cfg.vocab)) {
                for (a, b) in row.iter().zip(ours) {
                    assert!((a - b).abs() < 1e-3 * (1.0 + b.abs()), "{a} vs {b}");
                }
            }
            let ours = model.head_logits(&tokens);
            let before = [vec![0.0; width], states].concat();
            let mut cache = head.new_kv_cache(64);
            for (p, ours) in ours.chunks(cfg.vocab).enumerate() {
                let state = &before[p * width..(p + 1) * width];
                let step = head
                    .forward(&mut cache, &tokens[p..=p], state, p, 0)
                    .unwrap();
                for (j, (a, b)) in step.logits.iter().zip(ours).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-3 * (1.0 + b.abs()),
                        "{} position {p}, logit {j}: engine {a}, trainer {b}",
                        arch.name()
                    );
                }
            }
        }
    }

    /// A model with a head is the one without it and a block more: every
    /// other tensor keeps its name and shape.
    #[test]
    fn a_head_adds_its_block_and_changes_nothing_else() {
        for arch in Arch::ALL {
            let plain = Model::new(tiny_of(arch), 1);
            let with = Model::new(
                Config {
                    mtp: true,
                    ..tiny_of(arch)
                },
                1,
            );
            let (head, rest): (Vec<_>, Vec<_>) = with
                .file_specs()
                .into_iter()
                .partition(|(name, _)| name.starts_with("blk.2."));
            assert_eq!(rest, plain.file_specs());
            let ends = ["nextn.hc_head_up.weight", "nextn.shared_head_norm.weight"];
            for part in [
                "attn_q.weight",
                "ffn_gate_exps.weight",
                "nextn.enorm.weight",
                "nextn.hnorm.weight",
                "nextn.eh_proj.weight",
                ends[arch as usize],
            ] {
                assert!(
                    head.iter().any(|(n, _)| n.ends_with(part)),
                    "{part}: {head:?}"
                );
            }
            let metadata = with.file_metadata();
            let get = |key: &str| {
                let key = format!("{}.{key}", arch.name());
                let value = metadata.iter().find(|(k, _)| *k == key);
                value.and_then(|(_, v)| v.as_u64())
            };
            assert_eq!(get("block_count"), Some(3));
            assert_eq!(get("nextn_predict_layers"), Some(1));
            let plain = plain.file_metadata();
            assert!(!plain.iter().any(|(k, _)| k.contains("nextn")));
        }
    }

    /// A checkpoint gives back the model it was written from, the n-gram
    /// hash included, and is refused by name by a run of another
    /// architecture.
    #[test]
    fn a_checkpoint_round_trips() {
        use crate::train::{Optimizer, load, peek, save};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("checkpoint.bin");
        let refusal = |cfg: &Config| {
            load::<Model>(&path, cfg, crate::moments::Moments::F32)
                .err()
                .unwrap()
                .to_string()
        };
        let drawn =
            crate::windows::Windows::new(1, 8, crate::windows::Mix::new([(0..100, 1.0)])).cursor();
        for cfg in every_tiny().filter(|c| c.mtp) {
            let model = Model::new(cfg.clone(), 9);
            save(&path, &model, &Optimizer::new(model.layout.total), 5, drawn).unwrap();
            let (back, _, _) = load::<Model>(&path, &cfg, crate::moments::Moments::F32).unwrap();
            assert_eq!(back.cfg, cfg);
            assert_eq!(&back.params[..], &model.params[..]);
        }
        for (arch, other) in [
            (Arch::Qwen4Exp, Arch::Qwen35Moe),
            (Arch::Qwen35Moe, Arch::Qwen4Exp),
        ] {
            let cfg = tiny_of(arch);
            let model = Model::new(cfg.clone(), 9);
            let optimizer = Optimizer::new(model.layout.total);
            save(&path, &model, &optimizer, 3, drawn).unwrap();
            assert_eq!(peek(&path).unwrap(), 3);
            let (back, _, step) = load::<Model>(&path, &cfg, crate::moments::Moments::F32).unwrap();
            assert_eq!(step, 3);
            assert_eq!(back.cfg, cfg);
            assert_eq!(&back.params[..], &model.params[..]);
            // A run that wants a head does not take up one without.
            let err = refusal(&Config {
                mtp: true,
                ..cfg.clone()
            });
            assert!(
                err.contains(&format!("trains a {}-with-MTP-head one", arch.name())),
                "{err}"
            );
            let err = refusal(&tiny_of(other));
            assert!(
                err.contains(&format!("holds a {} model", arch.name()))
                    && err.contains(&format!("trains a {} one", other.name())),
                "{err}"
            );
        }
        // A kind that is not trained here is refused by its name.
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        let err = refusal(&tiny());
        assert!(err.contains("holds a qwen3 model"), "{err}");
    }

    /// The tensors of a `qwen35moe` file are the ones its reader asks for:
    /// the norms of a plain residual, and none of the streams', the
    /// indexer's or the n-gram embedding's.
    #[test]
    fn a_single_stream_model_has_its_own_tensors() {
        let model = Model::new(tiny_of(Arch::Qwen35Moe), 1);
        let names: Vec<String> = model.file_specs().into_iter().map(|(n, _)| n).collect();
        for name in [
            "output_norm.weight",
            "blk.0.attn_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.1.attn_norm.weight",
            "blk.1.post_attention_norm.weight",
        ] {
            assert!(names.iter().any(|n| n == name), "missing {name}");
        }
        for part in ["hc_", "output_hc", "indexer.", "ple_", "per_layer"] {
            assert!(!names.iter().any(|n| n.contains(part)), "{part}: {names:?}");
        }
        for (key, _) in model.file_metadata() {
            assert!(
                key == "general.architecture" || key.starts_with("qwen35moe."),
                "{key}"
            );
            for part in [
                "hyper_connection",
                "indexer",
                "compress",
                "ple",
                "per_layer",
            ] {
                assert!(!key.contains(part), "{key}");
            }
        }
    }

    /// Every parameter is in exactly one tensor.
    #[test]
    fn the_layout_covers_every_parameter_exactly_once() {
        for tiny in every_tiny() {
            let layout = Layout::new(&tiny);
            let mut at = 0;
            for spec in &layout.specs {
                assert_eq!(spec.offset, at, "{}", spec.name);
                at += spec.len();
            }
            assert_eq!(at, layout.total);
        }
    }

    /// A later token changes no earlier position's logits.
    #[test]
    fn a_position_reads_no_later_token() {
        for tiny in every_tiny() {
            let model = Model::new(tiny, 3);
            let a: Vec<u32> = vec![1, 2, 3, 4, 5, 6];
            let mut b = a.clone();
            b[4] = 9;
            let (la, lb) = (model.logits(&a), model.logits(&b));
            let at = 4 * model.cfg.vocab;
            assert_eq!(la[..at], lb[..at]);
            assert_ne!(la[at..], lb[at..]);
        }
    }

    /// An untrained model's loss is the uniform distribution's, within the
    /// slack its initialization leaves.
    #[test]
    fn an_untrained_model_starts_near_uniform_loss() {
        for tiny in every_tiny() {
            let model = Model::new(tiny, 11);
            let tokens: Vec<u32> = (0..16).map(|i| (i * 7 % 11) as u32).collect();
            let targets: Vec<u32> = (0..16).map(|i| ((i + 1) * 7 % 11) as u32).collect();
            let loss = model.forward_backward(&tokens, &targets, None).ce;
            let uniform = (model.cfg.vocab as f32).ln();
            assert!((loss - uniform).abs() < 0.5, "{loss} against {uniform}");
        }
    }

    /// Every size builds, and is the size its name says.
    #[test]
    fn the_sizes_are_what_they_say() {
        for arch in Arch::ALL {
            for size in SIZES {
                let cfg = Config::from_size(arch, size, 32768, 0, 8192);
                let p = cfg.parameters();
                let with = Config {
                    mtp: true,
                    ..cfg.clone()
                }
                .parameters();
                println!(
                    "{} {}: {p}, with a head {with}, {}",
                    arch.name(),
                    size.key,
                    cfg.counts().label()
                );
                // A head is a block and what joins it, not a second model.
                assert!(with > p && with - p < 2 * p / cfg.layers, "{with} {p}");
                if size.key == "1b" {
                    assert!((0.7e9..1.5e9).contains(&(p as f64)), "1b is {p}");
                }
                assert_eq!(cfg.heads % cfg.kv_heads, 0, "{}", size.key);
                // A row length 256 does not divide cannot be a K-quant.
                for width in [cfg.hidden, cfg.expert_ffn, cfg.shared_ffn] {
                    assert_eq!(width % 256, 0, "{}: {width}", size.key);
                }
            }
        }
    }

    /// A zero out-mix is the plain residual add, per stream.
    #[test]
    fn a_zero_injection_adds_the_output_to_every_stream() {
        let model = Model::new(tiny(), 1);
        let (h, hc) = (model.cfg.hidden, model.cfg.hc);
        let sub: Vec<f32> = (0..h).map(|j| j as f32).collect();
        let x = model.combined(&Aligned::zeros(hc * h), &sub, &vec![0.0; hc]);
        for s in 0..hc {
            assert_eq!(&x[s * h..(s + 1) * h], &sub[..]);
        }
    }

    /// Training lowers the loss on a repeating sequence.
    #[test]
    fn a_tiny_model_learns_a_repeating_sequence() {
        for tiny in every_tiny() {
            let mut model = Model::new(tiny, 5);
            let tokens: Vec<u32> = (0..16).map(|i| (i % 4) as u32 + 1).collect();
            let targets: Vec<u32> = tokens[1..].iter().copied().chain([1]).collect();
            let first = model.forward_backward(&tokens, &targets, None).ce;
            for _ in 0..200 {
                let mut grads = Aligned::zeros(model.layout.total);
                model.forward_backward(&tokens, &targets, Some(&mut grads));
                for (p, g) in model.params.iter_mut().zip(grads.iter()) {
                    *p -= 0.5 * g;
                }
            }
            let last = model.forward_backward(&tokens, &targets, None).ce;
            assert!(last < first * 0.5, "loss {first} -> {last}");
        }
    }
}
