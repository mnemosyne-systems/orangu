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

//! GLM-5.3-Flash (`general.architecture = "glm5-next"`, or `"glm5next"`
//! in files converted before that name), e.g.
//! `unsloth/GLM-5.3-Flash-GGUF`.
//!
//! Four things this engine already had, strung together in a way it had
//! not:
//!
//! * **The trunk alternates** three Kimi Delta Attention layers with one
//!   absorbed multi-head latent attention layer — the pair in
//!   [`engine::arch::kda`](super::kda), shared with `engine::arch::kimi3`
//!   and `engine::arch::bailingmoe`. Which layer is which is read from the
//!   per-layer `attention.head_count_kv` array, where `0` marks a recurrent
//!   one. Two small things are new and declared, not guessed: the KDA
//!   output gate is factored through a `kda.head_dim` bottleneck the way
//!   the decay gate already was ([`kda::GLM5NEXT_KDA_NAMES`]), and the
//!   latent attention rotates **nothing at all** — `rope.dimension_count`
//!   is `0`, so the query is entirely "nope" and the compressed key/value
//!   is the whole cache row.
//! * **There is no residual vector.** The state between sub-layers is
//!   `hyper_connection.count` parallel streams, mixed down to one vector on
//!   the way into each sub-layer and scattered back on the way out —
//!   [`engine::arch::hyper`](super::hyper), the same mHC formulation as
//!   `engine::arch::deepseek4`. The one difference is the end: DeepSeek-V4
//!   collapses the bundle with a mixer of its own, and this model takes the
//!   plain mean.
//! * **The latent layers attend sparsely**, choosing positions with a
//!   lightning indexer — [`engine::arch::indexer`](super::indexer), shared
//!   with `engine::arch::glm`. Here it is the *pooled* form: positions are
//!   grouped into fixed `attention.indexer.kpool` pools, one pooled key
//!   stands for each, and the cut is over whole pools with the query's own
//!   trailing partial pool always attended.
//! * **The FFN** is a leading dense SwiGLU block
//!   (`leading_dense_block_count`), then routed + shared-expert SwiGLU MoE
//!   on every remaining layer — [`super::swiglu_moe_ffn`]. Its
//!   `swiglu_clamp_exp`/`_shexp` limit is upstream's *pre-activation*
//!   clamp ([`super::SwigluLimit::PreActivation`]), the same branch
//!   DeepSeek-V4 takes, and it applies to the dense blocks too.
//!
//! Transcribed from the upstream `glm5-next` graph, cross-read against two
//! independent implementations of it, which agree on every formula used
//! here.
//!
//! Deliberately **not** implemented: the NextN/multi-token-prediction block
//! this file ships inside its `block_count`, trimmed the way every other
//! architecture here trims one — the trunk stops before it and its tensors
//! are never read. Nor the vision tower shipped beside the model as a
//! separate file, which is out of scope for this engine as a whole.

use anyhow::{Context, Result};
use std::sync::Arc;

use super::Seqs;
use super::ffn::{FfnLimits, LayerFfn};
use super::hyper::{HyperConnection, HyperScratch, HyperShape};
use super::indexer::{Indexer, IndexerShape};
use super::kda::{GLM5NEXT_KDA_NAMES, KdaLayer, KdaShape, MlaLayer, MlaShape};
use super::{ExpertRouting, ModelForward, SwigluLimit};
use crate::engine::backend::Backend;
use crate::engine::kv_cache::{KvCache, RecurrentSpec};
use crate::engine::loader::{LoadedModel, ModelConfig, QuantMatrix};
use crate::engine::tensor;

/// One latent-attention layer: the absorbed MLA block plus the lightning
/// indexer that decides what it may attend. The indexer is `Option` because
/// a file converted without indexer weights still describes a runnable
/// model — a dense one.
struct Sparse {
    mla: Box<MlaLayer>,
    indexer: Option<Indexer>,
}

enum Attn {
    Kda(Box<KdaLayer>),
    Mla(Box<Sparse>),
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    hc_attn: HyperConnection,
    hc_ffn: HyperConnection,
    attn: Attn,
    ffn: LayerFfn,
    /// This layer's `swiglu_clamp_exp` / `swiglu_clamp_shexp` entries. The
    /// expert limit applies to the dense blocks as well.
    limits: FfnLimits,
}

pub struct Glm5Model {
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    tok_embeddings: QuantMatrix,
    output_norm: Vec<f32>,
    output_weight: QuantMatrix,
    hyper: HyperShape,
    kda: KdaShape,
    mla: MlaShape,
    indexer: IndexerShape,
    routing: ExpertRouting,
    kv_dims: Vec<(usize, usize)>,
    /// The layer that writes each of [`Self::kv_dims`]' slots.
    slot_owner: Vec<usize>,
    recurrent_specs: Vec<RecurrentSpec>,
    /// The layer each of [`Self::recurrent_specs`] belongs to.
    recurrent_owner: Vec<usize>,
    layers: Vec<Layer>,
}

/// The buffers every layer of a forward pass reuses, so the trunk allocates
/// once per pass rather than several times per layer.
#[derive(Default)]
struct Scratch {
    hc: HyperScratch,
    kda: super::kda::KdaScratch,
    mla: super::kda::MlaScratch,
    ffn: super::FfnScratch,
    attn_out: Vec<f32>,
    ffn_out: Vec<f32>,
}

impl Glm5Model {
    pub fn load_with_backend(loaded: &LoadedModel, backend: Arc<dyn Backend>) -> Result<Self> {
        let n_head = loaded.config.n_head;
        let rope_dim = loaded.config.rope_dim;
        // The graph is position-free: no rotation anywhere, in either the
        // latent attention or the indexer. Position enters only through the
        // causal mask, the recurrent layers' order of arrival, and the
        // indexer's intra-pool bias. A file that declared rotary dimensions
        // would be a different model, and running it as this one would be
        // wrong rather than a load failure.
        anyhow::ensure!(
            rope_dim == 0,
            "GLM-5.3-Flash is position-free: rope.dimension_count must be 0, not {rope_dim}"
        );

        // `block_count` counts the NextN/MTP block; the trunk stops before
        // it. Running one as a trunk layer would be silently wrong rather
        // than a load failure — its tensors are all present and correctly
        // shaped.
        let n_layer_nextn = loaded.metadata_u64("nextn_predict_layers").unwrap_or(0) as usize;
        anyhow::ensure!(
            n_layer_nextn < loaded.config.n_layer,
            "nextn_predict_layers ({n_layer_nextn}) must be fewer than block_count ({})",
            loaded.config.n_layer
        );
        let n_layer = loaded.config.n_layer - n_layer_nextn;

        let hyper = HyperShape::from_gguf(loaded)?;

        let kda_head_dim = loaded
            .metadata_u64("kda.head_dim")
            .context("missing kda.head_dim")? as usize;
        let d_conv = loaded
            .metadata_u64("ssm.conv_kernel")
            .context("missing ssm.conv_kernel")? as usize;
        anyhow::ensure!(d_conv > 0, "ssm.conv_kernel must be at least 1");
        let gate_lower_bound = loaded.metadata_f32("kda.gate_lower_bound").unwrap_or(-5.0);
        anyhow::ensure!(
            gate_lower_bound < 0.0,
            "kda.gate_lower_bound must be negative (got {gate_lower_bound}): the unbounded \
             softplus gate has no released checkpoint to verify against"
        );
        let kda = KdaShape {
            n_head,
            head_dim: kda_head_dim,
            d_inner: kda_head_dim * n_head,
            d_conv,
            gate_lower_bound: Some(gate_lower_bound),
            eps: loaded.config.rms_eps,
            // The reference hard-codes this one rather than reusing the
            // model's RMS epsilon, which is `1e-5` here.
            l2_eps: 1e-6,
        };

        let kv_lora_rank = loaded
            .metadata_u64("attention.kv_lora_rank")
            .context("missing attention.kv_lora_rank")? as usize;
        let head_k_mla = loaded
            .metadata_u64("attention.key_length_mla")
            .context("missing attention.key_length_mla (this build requires MLA)")?
            as usize;
        let head_v_mla = loaded
            .metadata_u64("attention.value_length_mla")
            .context("missing attention.value_length_mla (this build requires MLA)")?
            as usize;
        let mla = MlaShape {
            n_head,
            kv_lora_rank,
            head_k_mla,
            head_v_mla,
            // Nothing rotates, so a cache row is the compressed key/value
            // and nothing else.
            kv_row: kv_lora_rank,
            rope: None,
            rope_dim: 0,
            freq_factors: None,
            // The *query head's* width, not the wider compressed row's.
            kq_scale: 1.0 / (head_k_mla as f32).sqrt(),
            eps: loaded.config.rms_eps,
        };

        let indexer = IndexerShape::from_gguf(loaded, None)?;
        let kpool = loaded
            .metadata_u64("attention.indexer.kpool")
            .context("missing attention.indexer.kpool")? as usize;
        anyhow::ensure!(kpool > 0, "attention.indexer.kpool must be at least 1");
        anyhow::ensure!(
            indexer.top_k.is_multiple_of(kpool),
            "attention.indexer.top_k ({}) must be a multiple of attention.indexer.kpool \
             ({kpool}): the cut is spent in whole pools",
            indexer.top_k
        );

        // `attention.head_count_kv` is a per-layer array here: 0 marks a
        // KDA (recurrent) layer, non-zero a latent-attention one.
        let head_count_kv = loaded
            .metadata_array_u64("attention.head_count_kv")
            .context("missing the per-layer attention.head_count_kv array")?;
        anyhow::ensure!(
            head_count_kv.len() >= n_layer,
            "attention.head_count_kv has {} entries, fewer than the {n_layer} trunk layers",
            head_count_kv.len()
        );

        let n_expert = loaded
            .metadata_u64("expert_count")
            .context("missing expert_count")? as usize;
        let routing = ExpertRouting::from_gguf(loaded)?;
        let n_layer_dense_lead = loaded
            .metadata_u64("leading_dense_block_count")
            .unwrap_or(0) as usize;
        let clamp_exp = loaded
            .metadata_array_f32("swiglu_clamp_exp")
            .unwrap_or_default();
        let clamp_shexp = loaded
            .metadata_array_f32("swiglu_clamp_shexp")
            .unwrap_or_else(|| clamp_exp.clone());

        let tok_embeddings = loaded
            .matrix("token_embd.weight")
            .context("loading token_embd.weight")?;
        let (output_norm, _) = loaded
            .tensor("output_norm.weight")
            .context("loading output_norm.weight")?;
        // A file may tie the output projection to the embedding table
        // rather than carry its own.
        let output_weight = match loaded.matrix("output.weight") {
            Ok(matrix) => matrix,
            Err(_) => tok_embeddings.clone(),
        };

        let mut kv_dims: Vec<(usize, usize)> = Vec::new();
        let mut slot_owner = Vec::new();
        let mut recurrent_specs = Vec::new();
        let mut recurrent_owner = Vec::new();
        let mut layers = Vec::with_capacity(n_layer);
        for (i, &kv_heads) in head_count_kv.iter().take(n_layer).enumerate() {
            let get = |suffix: &str| -> Result<Vec<f32>> {
                let name = format!("blk.{i}.{suffix}");
                Ok(loaded
                    .tensor(&name)
                    .with_context(|| format!("loading {name}"))?
                    .0)
            };

            let attn = if kv_heads == 0 {
                recurrent_specs.push(kda.recurrent_spec());
                recurrent_owner.push(i);
                Attn::Kda(Box::new(KdaLayer::load(
                    loaded,
                    i,
                    &kda,
                    &GLM5NEXT_KDA_NAMES,
                    recurrent_specs.len() - 1,
                )?))
            } else {
                kv_dims.push((mla.kv_row, 1));
                slot_owner.push(i);
                let mla_layer = MlaLayer::load(loaded, i, &mla, kv_dims.len() - 1)?;
                // Two slots per indexer: one row per token, carrying the
                // key and the pooling gate that cannot be recomputed from
                // it, and one row per completed pool.
                let layer_indexer = if loaded
                    .matrix(&format!("blk.{i}.indexer.attn_k.weight"))
                    .is_ok()
                {
                    kv_dims.push((indexer.head_size, 1));
                    let state_slot = kv_dims.len() - 1;
                    kv_dims.push((indexer.head_size, kpool));
                    let pool_slot = kv_dims.len() - 1;
                    slot_owner.extend([i, i]);
                    Some(Indexer::load(
                        loaded,
                        i,
                        Some(kpool),
                        &indexer,
                        state_slot,
                        pool_slot,
                    )?)
                } else {
                    None
                };
                Attn::Mla(Box::new(Sparse {
                    mla: Box::new(mla_layer),
                    indexer: layer_indexer,
                }))
            };

            let ffn = LayerFfn::load(loaded, i, i < n_layer_dense_lead, Some(n_expert))?;

            layers.push(Layer {
                attn_norm: get("attn_norm.weight")?,
                ffn_norm: get("ffn_norm.weight")?,
                hc_attn: HyperConnection::load(loaded, &format!("blk.{i}.hc_attn"))?,
                hc_ffn: HyperConnection::load(loaded, &format!("blk.{i}.hc_ffn"))?,
                attn,
                ffn,
                limits: {
                    let exp = SwigluLimit::pre_activation(clamp_exp.get(i).copied().unwrap_or(0.0));
                    FfnLimits {
                        dense: exp,
                        exp,
                        shexp: SwigluLimit::pre_activation(
                            clamp_shexp.get(i).copied().unwrap_or(0.0),
                        ),
                    }
                },
            });
        }

        Ok(Self {
            config: loaded.config.clone(),
            backend,
            tok_embeddings,
            output_norm,
            output_weight,
            hyper,
            kda,
            mla,
            indexer,
            routing,
            kv_dims,
            slot_owner,
            recurrent_specs,
            recurrent_owner,
            layers,
        })
    }

    /// Runs `tokens` through every trunk layer, collapses the stream bundle
    /// and returns each token's final normed hidden state (`[n_tokens,
    /// n_embd]`) — what the output projection consumes.
    /// Every layer over `tokens`, to the final norm: one sequence's run, or
    /// one token for each of a batch's rows, every projection and expert read
    /// once for all of them and each row's state and keys its own.
    fn run_layers(&self, seqs: &mut Seqs<'_, '_>, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_tokens = tokens.len();
        let mut x = self.hyper.seed(&self.token_embeddings(tokens)?, n_tokens);
        self.run_range(seqs, &mut x, n_tokens, 0..self.layers.len())?;
        Ok(self.collapse(&x, n_tokens))
    }

    /// `[n_tokens, n_embd]`.
    fn token_embeddings(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        let n_embd = self.config.n_embd;
        let mut embeddings = vec![0f32; tokens.len() * n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            anyhow::ensure!(
                tok < self.config.n_vocab,
                "token id {tok} is out of vocab range"
            );
            embeddings[t * n_embd..(t + 1) * n_embd].copy_from_slice(&self.tok_embeddings.row(tok));
        }
        Ok(embeddings)
    }

    fn run_range(
        &self,
        seqs: &mut Seqs<'_, '_>,
        x: &mut [f32],
        n_tokens: usize,
        layers: std::ops::Range<usize>,
    ) -> Result<()> {
        // **Hold the card's clock, and stamp the dispatches.** This family
        // orchestrates from the host — the delta rule, the routed experts
        // and the projections all run on the cores — and hands the card a
        // few small dispatches per token. Between them it parks, and the
        // host then waits on the wake-up rather than on the kernel; the
        // same shape in `arch::bailingmoe` was measured that way. The span
        // is what lets `ORANGU_GPU_TIMESTAMPS=ops` see this family at all,
        // since nothing here records a chain that resolves its own stamps.
        //
        // Not measured on this architecture: the files it serves do not fit
        // this machine. The reasoning is the shape, and `ORANGU_CLOCK_HOLD=0`
        // turns the hold off.
        let _clock = super::hold_clock_for_step(self.backend.as_ref(), n_tokens);
        let _ops = super::OpSpan::open(self.backend.as_ref(), seqs.pos(0));
        let mut scratch = Scratch::default();
        for il in layers.start..layers.end.min(self.layers.len()) {
            self.forward_layer(il, &self.layers[il], seqs, x, n_tokens, &mut scratch)?;
        }
        Ok(())
    }

    /// The mean of the streams, then the final norm: `[n_tokens, n_embd]`.
    fn collapse(&self, x: &[f32], n_tokens: usize) -> Vec<f32> {
        let mut out = Vec::new();
        self.hyper.mean_into(&mut out, x, n_tokens);
        tensor::rmsnorm_inplace(
            &mut out,
            &self.output_norm,
            n_tokens,
            self.config.n_embd,
            self.config.rms_eps,
        );
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer(
        &self,
        il: usize,
        layer: &Layer,
        seqs: &mut Seqs<'_, '_>,
        x: &mut [f32],
        n_tokens: usize,
        scratch: &mut Scratch,
    ) -> Result<()> {
        let decode = crate::engine::backend::DecodeKernels::for_batch(
            self.backend.as_ref(),
            seqs.is_batch(),
        );
        let backend: &dyn Backend = &decode;
        let n_embd = self.config.n_embd;
        let eps = self.config.rms_eps;
        let Scratch {
            hc:
                HyperScratch {
                    residual,
                    post,
                    comb,
                    flat,
                    mixes,
                    collapsed_attn,
                    collapsed_ffn,
                },
            kda: kda_scratch,
            mla: mla_scratch,
            ffn: ffn_scratch,
            attn_out,
            ffn_out,
        } = scratch;

        // A genuine copy, unlike the norm inputs: the out-mix writes `x`
        // while still reading the streams as they were before this
        // sub-layer. Only the *allocation* is hoisted here, not the copy.
        residual.clear();
        residual.extend_from_slice(x);
        self.hyper.collapse_into(
            backend,
            collapsed_attn,
            &layer.hc_attn,
            x,
            n_tokens,
            Some((post, comb)),
            flat,
            mixes,
        );
        let cur = collapsed_attn;
        tensor::rmsnorm_inplace(cur, &layer.attn_norm, n_tokens, n_embd, eps);
        match &layer.attn {
            Attn::Kda(kda) => kda.forward_into(
                backend,
                attn_out,
                kda_scratch,
                &self.kda,
                seqs,
                cur,
                n_tokens,
            ),
            Attn::Mla(sparse) => {
                // The query first, because the indexer's own query is
                // projected off its LoRA intermediate — then the cut, then
                // the attention over what survived it.
                sparse
                    .mla
                    .project_query_into(backend, mla_scratch, &self.mla, cur, n_tokens);
                let selection = sparse.indexer.as_ref().map(|ix| {
                    let inputs = ix.inputs(
                        backend,
                        &self.indexer,
                        mla_scratch.qr(),
                        cur,
                        n_tokens,
                        &|t| seqs.pos(t),
                    );
                    (0..n_tokens)
                        .map(|t| {
                            let pos = seqs.pos(t);
                            ix.select(&self.indexer, seqs.cache(t), &inputs, t, pos)
                        })
                        .collect::<Vec<Vec<usize>>>()
                });
                sparse.mla.attend_into(
                    backend,
                    attn_out,
                    mla_scratch,
                    &self.mla,
                    seqs,
                    cur,
                    n_tokens,
                    selection.as_deref(),
                );
            }
        }
        self.hyper
            .expand(x, attn_out, residual, post, comb, n_tokens);

        residual.clear();
        residual.extend_from_slice(x);
        self.hyper.collapse_into(
            backend,
            collapsed_ffn,
            &layer.hc_ffn,
            x,
            n_tokens,
            Some((post, comb)),
            flat,
            mixes,
        );
        let cur = collapsed_ffn;
        tensor::rmsnorm_inplace(cur, &layer.ffn_norm, n_tokens, n_embd, eps);
        layer.ffn.forward_into(
            backend,
            &self.routing,
            ffn_out,
            ffn_scratch,
            cur,
            n_tokens,
            n_embd,
            layer.limits,
            il,
        );
        self.hyper
            .expand(x, ffn_out, residual, post, comb, n_tokens);
        Ok(())
    }
}

impl ModelForward for Glm5Model {
    fn vulkan_backend(&self) -> Option<&crate::engine::backend::vulkan::VulkanBackend> {
        self.backend.as_wgpu()
    }

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn n_trunk_layer(&self) -> usize {
        self.layers.len()
    }

    fn new_kv_cache(&self, capacity: usize) -> KvCache {
        KvCache::new_mixed_strided(capacity, &self.kv_dims, &self.recurrent_specs)
    }

    fn forward(
        &self,
        cache: &mut KvCache,
        tokens: &[u32],
        start_pos: usize,
        _slot_id: usize,
    ) -> Result<Vec<f32>> {
        anyhow::ensure!(!tokens.is_empty(), "forward called with no tokens");
        let hidden = self.run_layers(&mut Seqs::One { cache, start_pos }, tokens)?;
        let n_embd = self.config.n_embd;
        let last = &hidden[(tokens.len() - 1) * n_embd..];
        Ok(self.backend.matmul(last, 1, &self.output_weight))
    }

    /// The streams pass between nodes whole, and every slot and recurrent
    /// state belongs to the one layer that writes it, so any cut is exact.
    fn supports_layer_split(&self) -> bool {
        true
    }

    fn stream_width(&self, _at: usize) -> usize {
        self.hyper.count * self.config.n_embd
    }

    fn new_kv_cache_for_layers(&self, layers: std::ops::Range<usize>, capacity: usize) -> KvCache {
        let dims: Vec<(usize, usize)> = self
            .kv_dims
            .iter()
            .zip(&self.slot_owner)
            .map(|(&(dim, stride), il)| (if layers.contains(il) { dim } else { 0 }, stride))
            .collect();
        let specs: Vec<RecurrentSpec> = self
            .recurrent_specs
            .iter()
            .zip(&self.recurrent_owner)
            .map(|(spec, il)| {
                if layers.contains(il) {
                    *spec
                } else {
                    RecurrentSpec::delta_net(0, 0, 0, 0)
                }
            })
            .collect();
        KvCache::new_mixed_strided(capacity, &dims, &specs)
    }

    fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        Ok(self
            .hyper
            .seed(&self.token_embeddings(tokens)?, tokens.len()))
    }

    fn forward_layers(
        &self,
        cache: &mut KvCache,
        mut hidden: Vec<f32>,
        tokens: &[u32],
        layers: std::ops::Range<usize>,
        start_pos: usize,
    ) -> Result<Vec<f32>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == tokens.len() * width,
            "hidden state holds {} values, expected {} rows of {width}",
            hidden.len(),
            tokens.len()
        );
        self.run_range(
            &mut Seqs::One { cache, start_pos },
            &mut hidden,
            tokens.len(),
            layers,
        )?;
        Ok(hidden)
    }

    fn final_norm(&self, hidden: Vec<f32>, n_rows: usize) -> Result<Vec<f32>> {
        let width = self.stream_width(0);
        anyhow::ensure!(
            hidden.len() == n_rows * width,
            "hidden state holds {} values, expected {n_rows} rows of {width}",
            hidden.len()
        );
        Ok(self.collapse(&hidden, n_rows))
    }

    fn head(&self, hidden: &[f32], n_rows: usize) -> Result<Vec<Vec<f32>>> {
        let x = self.final_norm(hidden.to_vec(), n_rows)?;
        Ok(x.chunks_exact(self.config.n_embd)
            .map(|h| self.backend.matmul(h, 1, &self.output_weight))
            .collect())
    }

    fn forward_hidden_states(&self, tokens: &[u32]) -> Result<Vec<f32>> {
        anyhow::ensure!(
            !tokens.is_empty(),
            "forward_hidden_states called with no tokens"
        );
        let mut cache = self.new_kv_cache(tokens.len());
        self.run_layers(
            &mut Seqs::One {
                cache: &mut cache,
                start_pos: 0,
            },
            tokens,
        )
    }

    /// Every layer runs on the host's turn of the step, so a batch is the
    /// same layer loop with each row's state and keys on its own cache.
    fn batches_decode(&self) -> bool {
        true
    }

    /// One decode step for several sequences: every projection and expert
    /// read once for all the rows, each row's recurrence, indexer and
    /// attention on its own cache, and one vocabulary projection for every
    /// row.
    fn forward_decode_batch(
        &self,
        rows: &mut [super::DecodeRow<'_>],
        tokens: &[u32],
    ) -> Result<Option<Vec<Vec<f32>>>> {
        let n_rows = rows.len();
        if n_rows < 2 || tokens.len() != n_rows {
            return Ok(None);
        }
        let hidden = self.run_layers(&mut Seqs::Rows(rows), tokens)?;
        let backend = crate::engine::backend::DecodeKernels::for_batch(self.backend.as_ref(), true);
        let flat = backend.matmul(&hidden, n_rows, &self.output_weight);
        let n_vocab = flat.len() / n_rows;
        Ok(Some(
            flat.chunks_exact(n_vocab).map(<[f32]>::to_vec).collect(),
        ))
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;
    use crate::gguf::GgufValue;
    use crate::gguf_write::TensorPlan;

    const VOCAB: u64 = 300;
    const EMBD: u64 = 64;
    const HC: u64 = 4;
    const HEADS: u64 = 4;
    const KDA_DIM: u64 = 8;
    const D_INNER: u64 = HEADS * KDA_DIM;
    const D_CONV: u64 = 4;
    const Q_LORA: u64 = 16;
    const KV_LORA: u64 = 16;
    const HEAD_K: u64 = 16;
    const HEAD_V: u64 = 16;
    const IDX_HEADS: u64 = 2;
    const IDX_DIM: u64 = 16;
    const KPOOL: u64 = 2;
    const EXPERTS: u64 = 4;
    const FF: u64 = 16;
    /// `attention.head_count_kv`: 0 marks a KDA layer.
    const KV_HEADS: [u32; 5] = [1, 0, 0, 0, 1];

    fn weights(name: &str, n: usize, scale: f32) -> Vec<f32> {
        let mut h: u64 = name.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        });
        (0..n)
            .map(|_| {
                h ^= h << 13;
                h ^= h >> 7;
                h ^= h << 17;
                ((h >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn synthetic_model() -> Glm5Model {
        let p = |s: &str| format!("glm5-next.{s}");
        let metadata: Vec<(String, GgufValue)> = vec![
            (
                "general.architecture".into(),
                GgufValue::String("glm5-next".into()),
            ),
            (p("vocab_size"), GgufValue::U32(VOCAB as u32)),
            (p("block_count"), GgufValue::U32(KV_HEADS.len() as u32)),
            (p("context_length"), GgufValue::U32(256)),
            (p("embedding_length"), GgufValue::U32(EMBD as u32)),
            (p("feed_forward_length"), GgufValue::U32(FF as u32)),
            (p("attention.head_count"), GgufValue::U32(HEADS as u32)),
            (
                p("attention.head_count_kv"),
                GgufValue::Array(KV_HEADS.iter().map(|&h| GgufValue::U32(h)).collect()),
            ),
            (p("attention.key_length"), GgufValue::U32(HEAD_K as u32)),
            (p("attention.value_length"), GgufValue::U32(HEAD_V as u32)),
            (p("rope.dimension_count"), GgufValue::U32(0)),
            (p("rope.freq_base"), GgufValue::F32(10000.0)),
            (p("attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-5)),
            (p("attention.layer_norm_epsilon"), GgufValue::F32(1e-6)),
            (p("kda.head_dim"), GgufValue::U32(KDA_DIM as u32)),
            (p("ssm.conv_kernel"), GgufValue::U32(D_CONV as u32)),
            (p("kda.gate_lower_bound"), GgufValue::F32(-5.0)),
            (p("attention.kv_lora_rank"), GgufValue::U32(KV_LORA as u32)),
            (p("attention.key_length_mla"), GgufValue::U32(HEAD_K as u32)),
            (
                p("attention.value_length_mla"),
                GgufValue::U32(HEAD_V as u32),
            ),
            (
                p("attention.indexer.head_count"),
                GgufValue::U32(IDX_HEADS as u32),
            ),
            (
                p("attention.indexer.key_length"),
                GgufValue::U32(IDX_DIM as u32),
            ),
            (p("attention.indexer.top_k"), GgufValue::U32(4)),
            (p("attention.indexer.kpool"), GgufValue::U32(KPOOL as u32)),
            (p("expert_count"), GgufValue::U32(EXPERTS as u32)),
            (p("expert_used_count"), GgufValue::U32(2)),
            (p("expert_gating_func"), GgufValue::U32(2)),
            (p("expert_feed_forward_length"), GgufValue::U32(FF as u32)),
            (p("expert_shared_count"), GgufValue::U32(1)),
            (p("expert_weights_scale"), GgufValue::F32(2.0)),
            (p("expert_weights_norm"), GgufValue::Bool(true)),
            (p("leading_dense_block_count"), GgufValue::U32(1)),
            (p("hyper_connection.count"), GgufValue::U32(HC as u32)),
            (p("hyper_connection.sinkhorn_iterations"), GgufValue::U32(3)),
            (p("hyper_connection.epsilon"), GgufValue::F32(1e-6)),
        ];

        let mut plans: Vec<(TensorPlan, f32)> = Vec::new();
        let mut add = |name: String, dims: &[u64], scale: f32| {
            plans.push((
                TensorPlan {
                    name,
                    dims: dims.to_vec(),
                    ggml_type: crate::engine::quant::GGML_TYPE_F32,
                },
                scale,
            ));
        };
        // A scale of 0 marks a norm weight, written as ones.
        add("token_embd.weight".into(), &[EMBD, VOCAB], 1.0);
        add("output_norm.weight".into(), &[EMBD], 0.0);
        add("output.weight".into(), &[EMBD, VOCAB], 0.3);
        let mix = (2 + HC) * HC;
        for (i, &kv_heads) in KV_HEADS.iter().enumerate() {
            let mut layer = |s: &str, dims: &[u64], scale: f32| {
                add(format!("blk.{i}.{s}"), dims, scale);
            };
            layer("attn_norm.weight", &[EMBD], 0.0);
            for hc in ["hc_attn", "hc_ffn"] {
                layer(&format!("{hc}_fn.weight"), &[HC * EMBD, mix], 0.2);
                layer(&format!("{hc}_base.weight"), &[mix], 0.3);
                layer(&format!("{hc}_scale.weight"), &[3], 0.5);
            }
            if kv_heads == 0 {
                for part in ["q", "k", "v"] {
                    layer(&format!("attn_{part}.weight"), &[EMBD, D_INNER], 0.3);
                    layer(
                        &format!("ssm_conv1d_{part}.weight"),
                        &[D_CONV, D_INNER],
                        0.4,
                    );
                }
                layer("ssm_a", &[HEADS], 0.5);
                layer("ssm_f_a.weight", &[EMBD, KDA_DIM], 0.3);
                layer("ssm_f_b.weight", &[KDA_DIM, D_INNER], 0.3);
                layer("ssm_g_a.weight", &[EMBD, KDA_DIM], 0.3);
                layer("ssm_g_b.weight", &[KDA_DIM, D_INNER], 0.3);
                layer("ssm_dt.bias", &[D_INNER], 0.5);
                layer("ssm_beta.weight", &[EMBD, HEADS], 0.3);
                layer("ssm_norm.weight", &[KDA_DIM], 0.0);
                layer("attn_output.weight", &[D_INNER, EMBD], 0.3);
            } else {
                layer("attn_q_a.weight", &[EMBD, Q_LORA], 0.3);
                layer("attn_q_a_norm.weight", &[Q_LORA], 0.0);
                layer("attn_q_b.weight", &[Q_LORA, HEADS * HEAD_K], 0.3);
                layer("attn_kv_a_mqa.weight", &[EMBD, KV_LORA], 0.3);
                layer("attn_kv_a_norm.weight", &[KV_LORA], 0.0);
                layer("attn_k_b.weight", &[HEAD_K, KV_LORA, HEADS], 0.3);
                layer("attn_v_b.weight", &[KV_LORA, HEAD_V, HEADS], 0.3);
                layer("attn_output.weight", &[HEADS * HEAD_V, EMBD], 0.3);
                layer(
                    "indexer.attn_q_b.weight",
                    &[Q_LORA, IDX_HEADS * IDX_DIM],
                    0.5,
                );
                layer("indexer.attn_k.weight", &[EMBD, IDX_DIM], 0.5);
                layer("indexer.k_norm.weight", &[IDX_DIM], 0.0);
                layer("indexer.k_norm.bias", &[IDX_DIM], 0.1);
                layer("indexer.proj.weight", &[EMBD, IDX_HEADS], 0.5);
                layer("indexer_compressor_ape.weight", &[IDX_DIM, KPOOL], 0.3);
                layer("indexer_compressor_gate.weight", &[EMBD, IDX_DIM], 0.3);
            }
            layer("ffn_norm.weight", &[EMBD], 0.0);
            if i == 0 {
                layer("ffn_gate.weight", &[EMBD, FF], 0.3);
                layer("ffn_up.weight", &[EMBD, FF], 0.3);
                layer("ffn_down.weight", &[FF, EMBD], 0.3);
            } else {
                layer("ffn_gate_inp.weight", &[EMBD, EXPERTS], 0.5);
                layer("exp_probs_b.bias", &[EXPERTS], 0.1);
                layer("ffn_gate_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
                layer("ffn_up_exps.weight", &[EMBD, FF, EXPERTS], 0.3);
                layer("ffn_down_exps.weight", &[FF, EMBD, EXPERTS], 0.3);
                layer("ffn_gate_shexp.weight", &[EMBD, FF], 0.3);
                layer("ffn_up_shexp.weight", &[EMBD, FF], 0.3);
                layer("ffn_down_shexp.weight", &[FF, EMBD], 0.3);
            }
        }

        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "orangu-glm5-synthetic-{}-{}.gguf",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let scales: std::collections::HashMap<String, f32> =
            plans.iter().map(|(t, s)| (t.name.clone(), *s)).collect();
        let tensors: Vec<TensorPlan> = plans.into_iter().map(|(t, _)| t).collect();
        crate::gguf_write::write(
            &path,
            &metadata,
            &tensors,
            |t| {
                let scale = scales[&t.name];
                Ok(if scale == 0.0 {
                    vec![1.0; t.elements()]
                } else {
                    weights(&t.name, t.elements(), scale)
                })
            },
            &|_, _, _| {},
        )
        .expect("write the synthetic model");
        let loaded = LoadedModel::open(&path).expect("open the synthetic model");
        std::fs::remove_file(&path).ok();
        Glm5Model::load_with_backend(&loaded, Arc::new(crate::engine::backend::CpuBackend))
            .expect("build the synthetic model")
    }

    /// Long enough for the indexer to cut whole pools.
    #[test]
    fn the_pieces_compute_what_one_pass_does_at_every_split() {
        let model = synthetic_model();
        let tokens: Vec<u32> = (0..16).map(|i| 17 + i * 11 % 250).collect();
        let cuts = crate::engine::arch::split_checks::check_every_split(&model, &tokens, 11);
        assert_eq!(cuts, vec![1, 2, 3, 4]);
    }
}
