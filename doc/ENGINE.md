# The inference engine: a contributor's map

`orangu-server` carries twenty-five architecture modules across twenty-seven
servable architecture families — twenty-four language models, two diffusion
transformers, one for pictures and one for video, and one speech model, each
of the last three with a module of its own outside `engine::arch` — and six
device backends.
Each one documents itself well; what has been missing is the thing you need
*first* — where they sit, which of them you have to touch, and which rules are
not visible from the module you happen to be reading.

This is an orientation document, not a reference. It says where to look and
what will bite you. The module doc comments say how each piece works, and they
are the authority wherever this and they disagree.

## The shape, in one page

A generating request travels through four layers, and each one has a single
job:

```
http::openai / http::native      the wire format (OpenAI-shaped, or native)
        |
engine::generate::run            the decode loop: sample, stream, stop
        |
engine::arch::<architecture>     the forward pass: this model's graph
        |
engine::backend::<device>        the arithmetic: matmul, on a device
```

Two of those are extension points, and the whole engine is arranged so that
you only ever add to one at a time:

- **`ModelForward`** (`engine::arch`) — a model architecture. Given tokens and
  a KV cache, produce logits.
- **`Backend`** (`engine::backend`) — a device. Given a quantized matrix and
  some activations, produce a product.

Everything else — slots, admission, prefix reuse, sampling, streaming,
metrics — is shared and architecture-agnostic. If you find yourself needing to
change `engine::generate` to add a model, stop and check: that has almost
always meant the architecture was fighting an abstraction rather than using
it.

## Adding an architecture

Three edits and one implementation.

**1. Recognise the name.** `engine::loader` maps a file's
`general.architecture` string onto an `ArchFamily` through a set of constant
lists (`LLAMA_STYLE_ARCHITECTURES`, `GEMMA_ARCHITECTURES`, and so on). A
family is a *forward pass*, not a vendor: `llama`, `qwen2`, `qwen3`, `mistral`
and `qwen3vl` are all one family because they are the same graph.

Adding a name to an existing list is the cheapest possible change and is
usually the right one. Adding a new family is what you do when the graph
differs.

**Do not add a name you have not checked against a real checkpoint.** Beside
those lists sits a second, shorter list — `KNOWN_UNSUPPORTED` — of names that
look like they belong to a supported family and do not: `glm4` beside
`glm-dsa`, `kimi-linear` beside `kimi-k3`, and `phi2`/`phimoe` beside `phi3`.
Each refuses with its own reason. They are there because nothing downstream
would catch the mistake: the loader
validates quantization types, not graphs, so a wrong name loads if the tensors
happen to be named the same and then generates confident nonsense. That is also
why there is no configuration option to map one architecture onto another.

The list shrinks the honest way. `nemotron_h` was on it until its dense FFN
was implemented and checked against a real file; a test asserts nothing can be
both supported and listed, so the entry had to go in the same change.

**2. Construct it.** `build_model` in `main.rs` is a single `match` over
`ArchFamily`. One arm each, and the same function loads both halves of a
speculative pair, so an architecture reachable as the served model is
automatically reachable as a draft.

**3. Implement `ModelForward`.** Four methods are required:

| method | what it must do |
| :-- | :-- |
| `config` | hand back the `ModelConfig` read from the file |
| `new_kv_cache` | build a cache with this architecture's own per-layer shape |
| `forward` | tokens in, last position's logits out, cache extended |
| `forward_hidden_states` | one-shot pass returning final hidden states, for embeddings |

Six more are defaulted, and each is an opt-in capability rather than a hole to
fill. Skipping one costs a feature, never correctness:

| method | overriding it buys | who overrides it today |
| :-- | :-- | :-- |
| `n_trunk_layer` | correct layer count on files carrying a trailing draft block | `deepseek4`, `glm`, `glm5`, `nemotron`, the three Qwen 3.5-family modules |
| `vulkan_backend` | GPU timing and tuning reports reach `/props` and `/gpu-timings` | most GPU-capable modules |
| `forward_maybe_sampling` | device-side argmax, so a greedy decode step never reads back a whole vocabulary | `llama`, `gemma`, `mistral`, `phi` |
| `forward_all_logits` | **multi-position decode** — speculative decoding needs it on *both* halves of a pair | `gemma`, `deepseek4`, `glm`, `muse`, `muse_spark` |
| `post_pool_projection` | extra adapter layers after embedding pooling | `gemma` |

Start with the four required methods and nothing else. A correct architecture
that gives up every fast path is a finished contribution; the optional methods
are separate, measurable follow-ups.

## Reuse the shared machinery

Almost every graph is assembled from pieces that already exist, and the pieces
carry hard-won behaviour that a local reimplementation will not:

- `engine::attention::attention` — grouped-query attention with the sliding
  window, the causal mask and the KV-cache reads already right. Four modules
  read the cache directly instead, and all four do it because their attention
  genuinely differs (latent attention, sparse indexers, delta-net) — that is
  scope, not preference.
- `engine::arch::rms_norm_rows`, `swiglu_ffn`, `top_k_indices` — the ordinary
  building blocks.
- `engine::arch::route` and `evaluate_routed_experts*` — mixture-of-experts
  routing, expert batching and the expert budget.
- `engine::kv_cache::KvCache` — per-layer dims, strides, recurrent state, the
  device mirror.
- `engine::hadamard` — Prism's `prism.hadamard.*` fold: the metadata, the
  activation-side rotation, and the ledger that proves coverage.

Three modules are worth reading before writing a fourth of anything:
`llama.rs` is the plain case, `gemma.rs` the elaborate one, and `qwen_hybrid.rs`
is a *shared trunk* — `qwen35`, `qwen35moe` and `qwen3next` are 80–170 lines
each because they delegate to it. If your new architecture is a variant of an
existing one, that is the pattern to copy. `qwen4exp` is the partial case
worth reading next: it reuses that trunk's two sub-layers and its MoE FFN
but not its block, because what brackets a sub-layer there is a
hyper-connection mixer rather than a norm — so the trunk exposes the
sub-layers on their own (`FullAttn::forward`, `Recurrent::forward`) and
`qwen4exp.rs` carries only what has no counterpart.

`glm5.rs` is what the shared parts add up to, and worth reading for that
alone: its trunk is `kda`'s two half-layers, its residual is `hyper`, its
attention mask is `indexer`, its FFN is `swiglu_moe_ffn`, and what is left is
a few hundred lines of assembly. Each of those four was extracted from a
module that already had it — `hyper` out of `deepseek4`, `indexer` out of
`glm` — rather than written for it. That is the shape a new architecture
should aim for: if a piece of it looks like a piece of something else, move
the piece out and share it, in the same change.

## The rules that are not obvious

These are the ones that have actually cost debugging time. Every one of them
is invisible from inside the module where it bites.

**A KV cache's `len` is not what the host holds.** The fused GPU decode path
writes a token's key and value straight into the device mirror, so `len` runs
ahead of the host `k`/`v` buffers by one row per decode step. Anything reading
the host side must bound itself by `KvCache::host_committed_len`. Bounding by
`len` indexes off the end of the buffer — a live crash on the commonest
workload there is, a growing conversation on a GPU.

**A layer's `len` is rows, not tokens.** A block-compressed slot has a
`stride`, and one row stands for `stride` tokens. Convert through it; several
helpers exist that already do.

**A folded file's weights are not in the basis you think.** A file
carrying `prism.hadamard.*` (Prism's `Ternary-Bonsai-2`) stores every
projection Hadamard-rotated, and a matmul against it is wrong unless its
input went through `engine::hadamard` first. The trunk that applies it
(`qwen_hybrid`) keeps a `Rotation` beside each folded weight and proves at
load, through `FoldLedger::finish`, that every folded name in the file was
claimed by a transform site; `build_model` refuses such a file for every
other architecture. If you add a matmul to a folded architecture, route its
weight through the ledger — an unclaimed one fails the load, which is the
point.

**Some tensors never go to a device.** `is_cpu_only_tensor` names them —
routed and shared expert weights. Shared-expert matmuls must go through
`matmul_host_fallback` rather than `Backend::matmul`, or a GPU backend is
handed a tensor type it has no kernel for.

**Multi-position forwards must keep their KV rows on the host.** That is what
separates `forward_all_logits` from a single-token `forward`, and it is why
speculative decoding requires it on both models rather than only the one being
verified.

**A trailing block is not always a layer.** A file's `block_count` can include
a multi-token-prediction block the forward pass never runs. Override
`n_trunk_layer` and the banner, the footprint and the placement plan all agree.

## Adding a backend

Smaller than it looks: `Backend` has exactly **one** required method,
`matmul`. Everything else — batching, the decode-specific variants, type
support, the `wgpu` downcasts — is defaulted, and the defaults are correct if
slow.

`cpu.rs` is the reference implementation and the one every other backend is
checked against. `vulkan.rs` is the flagship and is very large; it is not the
place to learn the trait from.

`supports_type` is worth overriding early: a backend that claims a quantization
it cannot decode fails inside a matmul partway through the first request,
where the error has no useful context. Declaring the truth makes it a startup
error naming the type.

### Weight types by backend

| Backend | Reads |
| :-- | :-- |
| CPU | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, I32, IQ1_M, BF16, Q4_0_4_4, Q4_0_4_8, Q4_0_8_8, IQ4_NL_4_4, IQ4_NL_4_8, IQ4_NL_8_8, MXFP4, NVFP4, Q2_0, F8_E4M3, IQ1_XS, IQ1_XXS, IQ1_XXXS |
| Vulkan, Metal, DX12 | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, BF16, MXFP4, NVFP4, Q2_0 |
| CUDA, ROCm, OpenCL | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL, IQ3_S, IQ2_S, IQ4_XS, IQ1_M, BF16 |

`doc_tables.rs` holds this table, the architecture counts and the HTTP endpoint
table to the code. A change to a route, an `ArchFamily` variant or a backend's
`supports_type` fails there until the documentation follows.

## Testing conventions

The engine's tests are unusually load-bearing, because almost nothing here
fails loudly — a wrong forward pass produces plausible text.

- **Cross-check against something independent.** A test that shares the
  component under test proves nothing; a fast-because-wrong prefill once
  survived more than a thousand of them. `doc/DEVELOPERS.md` documents the
  reference-fixture convention for capturing vectors from an independent
  implementation.
- **Test at model-shaped dimensions.** Head counts and hidden sizes of 2 and 4
  hide indexing bugs that only appear at real ratios.
- **Prove the test bites.** Break the fix deliberately and watch the test fail.
  Several tests in this tree passed for the wrong reason until someone did
  that, and the ones that survived it say so in their doc comments.
- **Smoke-test with enough tokens.** Short generations miss the chunking, the
  cache growth steps and the window boundaries.

## The module map

Architectures, by what they are rather than by name:

| module | shape |
| :-- | :-- |
| `llama` | plain GQA + RoPE + RMSNorm + SwiGLU — the baseline |
| `mistral`, `phi` | the same family with their own tensor layouts |
| `granite` | that baseline with embedding, residual, logit and attention scales |
| `gemma` | QK-norm, per-layer sliding/full attention, cross-layer KV sharing, per-layer embeddings, GEGLU, logit softcapping, optional MoE |
| `qwen_hybrid` | shared trunk: full attention alternating with gated-DeltaNet |
| `qwen35`, `qwen35moe`, `qwen3next` | thin modules over that trunk — dense, MoE, and a different MoE layout |
| `qwen4exp` | that trunk's two sub-layers on a four-stream hyper-connection residual, with indexer-selected block-sparse attention and an n-gram-hash per-layer embedding |
| `deepseek4` | multi-head latent attention, block-compressed KV, routed experts |
| `deepseek41` | that block with compressed keys and indexer choices shared across layers, and an n-gram-hash Engram embedding |
| `dsa` | shared trunk: latent attention restricted to what a sparse-attention indexer picks, then dense-lead / shared-expert MoE |
| `glm`, `mistral_large4` | thin loaders onto that trunk — GLM-5 as declared, and Mistral Large 4 with SSMax, NoPE layers, shared key/value rows, learned rotary frequencies and a logit softcap |
| `ffn` | shared FFN: dense SwiGLU for the leading layers, routed + shared-expert SwiGLU after (or `swiglu_oai` on all three, with per-expert scales) |
| `minimax_m3` | grouped attention with half-rotated heads, block-sparse past the first `top_k` blocks via a per-group indexer, on that FFN |
| `flint` | grouped attention with a learned sink per head, rotated sliding-window layers beside unrotated full-attention ones, on that FFN |
| `position` | shared positional terms: YaRN as a file declares it, the log-position attention temperature, SSMax |
| `kda` | shared half-layers: Kimi Delta Attention, and absorbed latent attention with an optional rotation and output gate |
| `kimi3`, `bailingmoe` | thin modules over that pair — cross-layer residuals with latent experts, and Ling 3.0's rotated latent attention with group-limited experts |
| `hyper` | shared residual: a bundle of hyper-connected streams in place of the residual vector |
| `indexer` | shared selection: the lightning indexer, over single positions or over pools of them |
| `glm5` | that pair of half-layers, on that residual, choosing what to attend with that indexer |
| `inkling`, `muse` | their own attention or framing variants |
| `inkling2` | `inkling`'s rotation-free attention on block attention residuals, with clipped queries and keys, an attention sink, SiTU experts and an optional looped core |
| `muse_spark` | `muse`'s attention in front of a latent mixture of experts, on a norm-preserving (`alpha`/`beta`) residual |
| `nemotron` | one sub-layer per block, rectangular SSM state, gate-less squared-ReLU FFN — routed (`nemotron_h_moe`) or dense (`nemotron_h`) |
| `nemochonk` | a gated delta product or an indexed MQA, then a dense or latent-expert clamped squared-ReLU FFN, on static hyper-connection streams |
| `dflash` | not a servable model — a draft sidecar that resolves to its target |

Thirty-two modules above, twenty-five architecture modules: `qwen_hybrid`, `kda`,
`hyper`, `indexer`, `dsa`, `ffn` and `position` are shared parts, not
architectures of their own.
Twenty-eight `ArchFamily` variants, twenty-seven *servable* families: `dflash` is a
module and a variant but resolves to the model it drafts for rather than
serving itself, and `QwenImage`, `Ltxv` and `Qwen3Tts` are variants whose
modules live outside `engine::arch` altogether (below). Those are the two
conventions every count in the documentation uses, and `doc_tables.rs` holds
those counts to `ArchFamily`.

One family is not in the table because it is not a `ModelForward`:
`qwen_image`, Qwen-Image's diffusion transformer, lives in `engine::image`.
It has no tokens, no vocabulary and no KV cache; what it computes is a
velocity for a latent picture, conditioned on a prompt's hidden states. The
pipeline around it (`engine::image::Pipeline`) reuses the language-model
engine for exactly the part that *is* a language model — the Qwen2.5-VL text
encoder is an ordinary `qwen2vl` load through `arch::llama`, read through
`ModelForward::forward_hidden_states` — and adds what has no counterpart: the
dual-stream transformer (`image::transformer`), the Wan VAE read from
`safetensors` (`image::vae`), the flow-matching schedule
(`image::scheduler`) and PNG/JPEG/GIF/WebP/SVG in and out (`image::codec`). Every
matmul in all of that still goes through `Backend::matmul`, so a new device
backend serves pictures without knowing they exist. `main.rs`'s `prepare`
builds the served `Engine` from the encoder and hangs the pipeline on
`Engine::image`; `build_model` refuses the family, since nothing else may
reach it.

`qwen_image_2_1`, Qwen-Image 2.1, is the same family with its own three
parts: a single-stream, block-causal transformer (`image::transformer21`)
whose prompt is run through every block once per picture and kept as
per-layer keys and values — the prompt is causal and modulated at `t = 0`,
so a step only runs the picture's tokens, attending over `[prompt | picture]`
(`image::transformer::attention` is the rectangular, optionally causal
form of the blocked kernel); a Qwen3-VL-8B encoder read through
`ModelForward::forward_hidden_states_pre_norm`, since the model was trained
on the last layer before the final norm; and an RGBA VAE with
parameter-free resampling shortcuts (`image::vae21`), which reuses
`image::vae`'s convolution machinery. Editing adds `image::qwen3vl`: the
Qwen3-VL vision tower from the encoder's `mmproj-*.gguf` (opened with
`LoadedModel::open_projector`), and a reference forward of the `qwen3vl`
text model with the picture's tokens in it — interleaved M-RoPE and the
DeepStack additions, which the served `arch::llama` path has no use for;
on text alone it agrees with that path and with llama.cpp. The reference
picture's latents then enter `transformer21::prefill_segments` as a
bidirectional block inside the causal prompt. Its GGUFs carry no metadata, so
`orangu::model_spec::architecture_of` names the file from its tensors, and
the loader strips the `model.diffusion_model.` prefix they are written
under. `image::Variant` is what the pipeline switches on.

`flux2_klein`, FLUX.2 [klein] 4B, is the family's third set of parts. Its
GGUF says `flux` and is named by its tensors. The transformer
(`image::flux2`) is five dual-stream blocks and twenty single-stream ones
(one `linear1` for `q | k | v | mlp`, one `linear2` for the joined
attention and gated-SiLU feed-forward), modulated by three linears shared
by every block, with four-axis rotary positions (`t, row, column, index`,
`theta = 2000`). The text encoder is a Qwen3-4B read through
`image::qwen3vl::TextModel::forward_layers_masked` — the same reference
forward, with one rotary axis — since the model reads layers 9, 18 and 27
of a prompt padded to 512 tokens under a padding mask, neither of which
the served path exposes. The VAE (`image::vae_flux2`) is the 2-D
`AutoencoderKL` with GroupNorm, 32 latent channels and a batch-statistics
normalisation of the 2x2-patchified latent, on `image::vae`'s
convolutions; `scheduler::flux2_sigmas` is the schedule, its shift fitted
to the step count as well as the token count.

`moss_image`, MOSS-Image, is the fourth. The transformer (`image::moss`)
is forty-two single-stream blocks over `[image | text]`, all modulated by
one `shared_block_modulation` linear over the time embedding, with a
soft-capped gated feed-forward (`4 tanh(g/4) σ(g) · 25 tanh(h/25)`) and
four-axis rotate-half rotary positions (`r, f, h, w`, base 10000; the
picture centred on its grid and placed after the text on `f`). The text
encoder is Qwen3.5-9B, the server's `qwen35` model read through
`ModelForward::forward_hidden_states` (the trunk's layer loop and final
norm); the transformer's two-block text refiner runs once per prompt
(`MossTransformer::embed_text`), not once per step. The VAE is
`image::vae_flux2` loading MOSS's small-decoder file; the latent tokens
are FLUX.2's. `scheduler::moss_sigmas` shifts by 5 and snaps to the
thousand training levels, so a large step count can run fewer steps, and
the guidance pass skips block 22 (`MOSS_UNCOND_SKIP`).

`minimax_h3_image`, MiniMax-H3-Image, is the fifth. Its GGUFs say
`hyvid`; `model_spec::architecture_from_tensors` names it by
`video_patch_proj` with `condition_proj` and no `audio_patch_proj` (the
MiniMax-H3 video model's). The transformer (`image::minimax_h3`) is fifty
single-stream blocks over `[text | picture]` with a 7168-wide attention
(56 heads of 128) in a 5376-wide stream, a SwiGLU feed-forward, and
three-axis rotate-half rotary positions over the first 96 of each head's
values (`rope.inv_freq`; text at `(i, 0, 0)`, the picture at the text's
length with its rows and columns spread over a 32-unit side by aspect
ratio). Each block's `adaln_proj` writes picture, text and audio
modulation sets from eight curve coordinates interpolated out of
`adaln_t_table` at `t = 1 - sigma` (the checkpoint's "pruned" curve form,
no SiLU); a two-block text refiner runs once per prompt
(`H3Transformer::embed_text`). The output layer holds six heads, the base
and one offset per distilled step, weighted by `pdd_head_weights`, and
the velocity is their negated sum. The text encoder is Qwen3-VL-32B-
Instruct read through `qwen3vl::TextModel::forward_layers_masked` at layer
50 on the bare prompt. The VAE (`image::vae_h3`) is a 24-block ViT
decoder with four register tokens, weightless q/k RMS norms and a
two-axis base-100 rotary over half of each 64-wide head, decoded in
16-cell tiles overlapping by a quarter with smootherstep blending, as the
reference does. `scheduler::minimax_h3_sigmas` is the six release levels,
resampled for another count.

`ltxv`, LTX-2.5's audio-video diffusion transformer, is the other family
outside the table, in `engine::video`. It draws a clip's frames and its
sound together: two token streams, video and audio, through 48 blocks that
attend to the prompt and to each other. The pipeline
(`engine::video::Pipeline`) again reuses the language-model engine for the
text encoder — LTX's Gemma 4 12B, an ordinary `gemma4` load, every layer's
hidden state read (`video::text::all_hidden_states`) and projected by the
two heads its GGUF carries — and adds the transformer
(`video::transformer`, over the shared pieces in `video::ops`), the latent
upscaler of the two-stage recipe (`video::upscaler`), the convolutional
video VAE (`video::vae`, reusing `image::vae`'s convolution machinery), the
audio VAE and vocoder (`video::audio`), and an AV1-and-FLAC MP4 writer
(`video::mp4`, `video::flac`; AV1 through `rav1e`, no system codec). Unlike
the picture pipeline it runs on `CpuBackend` whatever the encoder was
placed on. `prepare` hangs it on `Engine::video`; `build_model` refuses the
family.

`qwen3tts`, Qwen3-TTS, is the third, in `engine::audio`: text to speech.
(Speech to text, Whisper and TinyASR, is `engine::speech`.)
Its file holds the *talker*, a Qwen3 decoder that writes codebook 0 of a
12 Hz speech codec one frame at a time, and the *code predictor*, a small
decoder that fills codebooks 1–15 of each frame from the talker's hidden
state; both are `audio::stack`, a Qwen3 transformer run over input
embeddings with its own key/value cache. Two kinds of companion GGUF sit
beside it: the codec's decoder (`qwen3tts_tokenizer`, `audio::codec`),
sixteen codes a frame back to 24 kHz sound, and the voice packs
(`qwen3tts.voicepack`), each a speaker embedding with a reference
transcript and its codec codes. The pipeline (`engine::audio::Pipeline`)
prompts the talker in context — the reference transcript and the new text
over the reference recording's frames — and runs on `CpuBackend`
whatever `backend` says. Nothing in it is a language model the engine
could serve, so `main.rs`'s `prepare_audio` builds the `Engine` around
`audio::placeholder`, a `ModelForward` that describes the talker's shape
and runs nothing, and hangs the pipeline on `Engine::audio`; the HTTP
layer refuses the text endpoints before they reach it.

Backends, and they are not six of a kind:

- `cpu` — the reference implementation, and what every other backend is
  checked against.
- `vulkan` — the flagship, written entirely against portable `wgpu` and WGSL:
  every pipeline, the fused decode and prefill submissions, GPU sampling.
  Large. Not the place to learn the trait from.
- `metal` — the same kernels as `vulkan`, on a different `wgpu` backend
  rather than a reimplementation. `dx12` reaches them the same way.
- `cuda`, `opencl`, `rocm` — separate, smaller `matmul`-focused
  implementations, each in its own kernel language.
- `multi` — not a device at all: the wrapper that routes each layer's weights
  to whichever device holds them, which is what makes `device_split` work
  without a single line of any forward pass changing.

## Where to start

The [server manual lists supported GGUF architectures](manual/en/46-server.md#supported-gguf-architectures).

- A new model that is an existing graph: add its name to a family list.
- A new graph: copy the closest module, strip it to the four required methods,
  and get greedy output matching an independent implementation before adding a
  single fast path.
- A new device: implement `matmul` and `supports_type`, and check it against
  `cpu`.
