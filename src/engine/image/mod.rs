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

//! Text-to-image and image-to-image with Qwen-Image — the pipeline a
//! `qwen_image` GGUF is served through.
//!
//! A `qwen_image` file is one third of a model. It holds the diffusion
//! transformer ([`transformer`]), which denoises a *latent* picture under
//! the guidance of a prompt's hidden states. Those hidden states come from a
//! Qwen2.5-VL-7B text encoder, an ordinary `qwen2vl` GGUF served through
//! the usual `arch::llama` path and read through
//! `ModelForward::forward_hidden_states` — the same call an embeddings
//! request makes, which is why the whole language-model engine is reused
//! rather than a second encoder written. And the latent becomes pixels
//! through the Qwen-Image VAE ([`vae`]), a `safetensors` file. The server
//! finds the two companions in the models directory ([`Companions`]), or
//! where the configuration points.
//!
//! Generation is diffusers' `QwenImagePipeline`, step for step:
//! encode the prompt (and the negative one), start from seeded Gaussian
//! noise (or from the attached picture's latent, noised to the chosen
//! `strength`), and walk the flow-matching schedule ([`scheduler`]) — at
//! every step one transformer pass per prompt, classifier-free guidance
//! combining the two with the norm-preserving rescale Qwen-Image uses, one
//! Euler step — then decode and write PNG or JPEG ([`codec`]).
//!
//! One picture at a time: the transformer is 20 billion parameters and a
//! step is a full pass over them, so two requests interleaved would be
//! slower than two in turn. Concurrent callers queue on the pipeline's lock.
//!
//! **Qwen-Image 2.1** (`qwen_image_2_1`, [`Variant::QwenImage21`]) goes
//! through the same pipeline with three different parts: a 7-billion-
//! parameter single-stream transformer ([`transformer21`]) conditioned on a
//! Qwen3-VL-8B encoder's hidden states *before* its final norm, and its own
//! RGBA VAE ([`vae21`]) with 64 latent channels at a sixteenth of the
//! picture. Its latent tokens are the VAE's cells as they are (no 2x2
//! packing), its prompt is run through the transformer once per picture
//! rather than once per step (see [`transformer21`]'s module doc), and its
//! guidance is plain classifier-free guidance — the release samples without
//! any, forty steps.
//!
//! **FLUX.2 [klein]** (`flux2_klein`, [`Variant::Flux2Klein`]) goes through
//! it with a third set: a 4-billion-parameter transformer of dual- and
//! single-stream blocks ([`flux2`]) conditioned on three of a Qwen3-4B
//! encoder's layers side by side, the prompt padded to 512 tokens
//! ([`qwen3vl::TextModel::forward_layers_masked`] — the padding is part of
//! what the transformer attends to), and the FLUX.2 VAE ([`vae_flux2`]):
//! 32 latent channels at an eighth of the picture, 2x2 cells folded into a
//! 128-wide token and normalised by the VAE's own batch statistics. Its
//! schedule's shift is fitted to the step count as well as the size
//! ([`scheduler::flux2_sigmas`]) and its guidance is plain — the base
//! model's release settings are fifty steps at 4, the step-distilled
//! [klein] four without guidance.
//!
//! **MOSS-Image** (`moss_image`, [`Variant::MossImage`]) goes through it
//! with a fourth: a 5-billion-parameter single-stream transformer
//! ([`moss`]) conditioned on a Qwen3.5-9B encoder's final hidden states for
//! the whole chat-framed prompt (the encoder is the server's `qwen35`
//! language model, read through `ModelForward::forward_hidden_states`),
//! refined once per prompt by the transformer's own text blocks, and the
//! FLUX.2 VAE family's latents (its own small-decoder VAE, [`vae_flux2`]).
//! Its schedule is a fixed shift of 5 snapped to the thousand training
//! levels ([`scheduler::moss_sigmas`]) and its guidance runs the negative
//! prompt with one block skipped ([`MOSS_UNCOND_SKIP`]) — fifty steps at
//! guidance 3.
//!
//! **MiniMax-H3-Image** (`minimax_h3_image`, [`Variant::MiniMaxH3Image`])
//! goes through it with a fifth: a 33-billion-parameter single-stream
//! transformer ([`minimax_h3`]) conditioned on the fiftieth layer of a
//! Qwen3-VL-32B-Instruct encoder for the bare prompt (no chat framing; read
//! through [`qwen3vl::TextModel::forward_layers_masked`]), refined once per
//! prompt by the transformer's own text blocks, and its own vision-
//! transformer VAE ([`vae_h3`]): 24 latent channels at a sixteenth of the
//! picture, 2x2 cells folded into a 96-wide token, so a token covers 32
//! pixels. It is distilled to six steps of a fixed schedule
//! ([`scheduler::minimax_h3_sigmas`]) without guidance, its output layer a
//! head per step.

pub mod codec;
pub mod encoded_cache;
pub mod flux2;
pub mod lora;
pub mod minimax_h3;
pub mod moss;
pub mod qwen3vl;
pub use crate::safetensors;
pub mod scheduler;
pub mod stepcache;
pub mod transformer;
pub mod transformer21;
pub mod vae;
pub mod vae21;
pub mod vae_flux2;
pub mod vae_h3;

use crate::engine::arch::ModelForward;
use crate::engine::backend::Backend;
use crate::engine::loader::LoadedModel;
use crate::engine::tokenizer::Tokenizer;
use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

pub use codec::ImageFormat;
use flux2::Flux2Transformer;
use minimax_h3::H3Transformer;
use moss::MossTransformer;
use scheduler::{Noise, ScheduleConfig};
use transformer::{ForwardInput, QwenImageTransformer};
use transformer21::QwenImage21Transformer;
use vae::{Feature, LATENTS_MEAN, LATENTS_STD, QwenImageVae, SPATIAL_COMPRESSION, Z_DIM};
use vae_flux2::Flux2Vae;
use vae_h3::H3ImageVae;
use vae21::QwenImage21Vae;

/// The text encoder's chat framing around a prompt — diffusers'
/// `prompt_template_encode`. The hidden states of the framing itself are
/// dropped ([`Pipeline::encode_prompt`]); only the prompt's own tokens
/// condition the picture, but they are encoded *in this context*.
const PROMPT_TEMPLATE_PREFIX: &str = "<|im_start|>system\nDescribe the image by detailing the \
     color, shape, size, texture, quantity, text, spatial relationships of the objects and \
     background:<|im_end|>\n<|im_start|>user\n";
const PROMPT_TEMPLATE_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";
/// diffusers' `tokenizer_max_length`: how much of a prompt is read.
const MAX_PROMPT_TOKENS: usize = 1024;

/// Qwen-Image 2.1's framing — `QwenImage21Pipeline.prompt_template_t2i`.
/// Only the system turn is dropped from the hidden states: the user turn's
/// own framing and the assistant cue stay, as diffusers keeps them.
const PROMPT21_SYSTEM: &str =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
const PROMPT21_USER_PREFIX: &str = "<|im_start|>user\n";

fn edit_picture_tags(count: usize) -> String {
    (1..=count)
        .map(|n| format!("<image{n}><|vision_start|><|image_pad|><|vision_end|>"))
        .collect()
}

/// FLUX.2 [klein]'s framing: the Qwen3 chat template around a user turn,
/// `add_generation_prompt` with `enable_thinking = False` (the empty
/// thought). Nothing is dropped: every token conditions the picture.
const FLUX2_PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
/// The length every FLUX.2 prompt is truncated or padded to —
/// `max_sequence_length`.
const FLUX2_PROMPT_TOKENS: usize = 512;
/// The text encoder layers the transformer reads, side by side —
/// `text_encoder_out_layers`.
const FLUX2_TEXT_LAYERS: [usize; 3] = [9, 18, 27];

/// MOSS-Image's framing: the Qwen3.5 chat template around a trimmed user
/// turn, `add_generation_prompt` with `enable_thinking = True` (an open
/// thought). Nothing is dropped: every token conditions the picture.
const MOSS_PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n";
/// `max_sequence_length`: the most of a rendered prompt the encoder reads.
const MOSS_PROMPT_TOKENS: usize = 4096;
/// The block (zero-based) the negative branch skips —
/// `uncond_skip_layers`'s release default.
pub const MOSS_UNCOND_SKIP: [usize; 1] = [22];

/// The most of a MiniMax-H3-Image prompt the encoder reads. The prompt is
/// read bare, without a chat template.
const MINIMAX_H3_PROMPT_TOKENS: usize = 4096;

/// Which picture model the pipeline serves — decided by the transformer
/// file's architecture, and deciding every companion and default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Variant {
    /// `qwen_image`: Qwen-Image (`2512`, `Edit-2511`) — dual-stream,
    /// 20 billion parameters, Qwen2.5-VL-7B encoder, RGB VAE.
    QwenImage,
    /// `qwen_image_2_1`: Qwen-Image 2.1 — single-stream and block-causal,
    /// 7 billion parameters, Qwen3-VL-8B encoder, RGBA VAE.
    QwenImage21,
    /// `flux2_klein`: FLUX.2 [klein] 4B — dual- then single-stream, Qwen3-4B
    /// encoder, the FLUX.2 VAE.
    Flux2Klein,
    /// `moss_image`: MOSS-Image — single-stream, 5 billion parameters,
    /// Qwen3.5-9B encoder, the FLUX.2 latent space.
    MossImage,
    /// `minimax_h3_image`: MiniMax-H3-Image — single-stream, 33 billion
    /// parameters, Qwen3-VL-32B encoder, its own vision-transformer VAE.
    MiniMaxH3Image,
}

impl Variant {
    /// The variant a transformer's `general.architecture` names.
    pub fn from_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            "qwen_image" => Some(Self::QwenImage),
            crate::model_spec::QWEN_IMAGE_21_ARCHITECTURE => Some(Self::QwenImage21),
            crate::model_spec::FLUX2_KLEIN_ARCHITECTURE => Some(Self::Flux2Klein),
            crate::model_spec::MOSS_IMAGE_ARCHITECTURE => Some(Self::MossImage),
            crate::model_spec::MINIMAX_H3_IMAGE_ARCHITECTURE => Some(Self::MiniMaxH3Image),
            _ => None,
        }
    }

    pub fn architecture(self) -> &'static str {
        match self {
            Self::QwenImage => "qwen_image",
            Self::QwenImage21 => crate::model_spec::QWEN_IMAGE_21_ARCHITECTURE,
            Self::Flux2Klein => crate::model_spec::FLUX2_KLEIN_ARCHITECTURE,
            Self::MossImage => crate::model_spec::MOSS_IMAGE_ARCHITECTURE,
            Self::MiniMaxH3Image => crate::model_spec::MINIMAX_H3_IMAGE_ARCHITECTURE,
        }
    }

    /// Whether a transformer file of this variant is a step-distilled
    /// checkpoint, by its name (its weights are laid out like the base
    /// model's): Qwen-Image 2.1 Turbo, or a FLUX.2 [klein] that is not the
    /// `base` one.
    pub fn is_step_distilled(self, file_name: &str) -> bool {
        match self {
            Self::QwenImage | Self::MossImage | Self::MiniMaxH3Image => false,
            Self::QwenImage21 => crate::model_spec::is_turbo(file_name),
            Self::Flux2Klein => crate::model_spec::is_distilled_klein(file_name),
        }
    }

    /// Pixels one latent token covers along each side, which a picture's
    /// size must be a multiple of: Qwen-Image's VAE cell is 8 pixels and its
    /// transformer packs 2x2 cells into a token; Qwen-Image 2.1's cell is 16
    /// pixels, one token each, and diffusers still rounds to 32. FLUX.2's
    /// cell is 8 pixels, 2x2 of them a token, and MOSS-Image's the same.
    /// MiniMax-H3-Image's cell is 16 pixels, 2x2 of them a token.
    pub fn size_unit(self) -> usize {
        match self {
            Self::QwenImage => 2 * SPATIAL_COMPRESSION,
            Self::QwenImage21 => 2 * vae21::SPATIAL_COMPRESSION,
            Self::Flux2Klein | Self::MossImage => 2 * vae_flux2::SPATIAL_COMPRESSION,
            Self::MiniMaxH3Image => 2 * vae_h3::SPATIAL_COMPRESSION,
        }
    }

    /// Pixels one transformer token covers along each side: 16 for every
    /// model but MiniMax-H3-Image, whose tokens are 32.
    pub fn token_pixels(self) -> usize {
        match self {
            Self::MiniMaxH3Image => 2 * vae_h3::SPATIAL_COMPRESSION,
            Self::QwenImage | Self::QwenImage21 | Self::Flux2Klein | Self::MossImage => 16,
        }
    }

    /// The smallest picture area, in pixels, the variant draws well: 512x512
    /// for MiniMax-H3-Image, whose pictures fall apart below it; none for
    /// the others.
    pub fn min_generation_area(self) -> usize {
        match self {
            Self::MiniMaxH3Image => 512 * 512,
            Self::QwenImage | Self::QwenImage21 | Self::Flux2Klein | Self::MossImage => 0,
        }
    }

    /// The largest picture area, in pixels, the variant draws: its makers'
    /// native size. Qwen-Image 2512's largest preset is 1328x1328; Qwen-Image
    /// 2.1, FLUX.2 [klein] and MOSS-Image are made for up to 4 megapixels
    /// (2048x2048); MiniMax-H3-Image draws about 16 megapixels (4096x4096)
    /// directly. A larger request is drawn at this area instead (see
    /// [`Variant::capped_size`]): scaling a picture up is left to a picture
    /// editor.
    pub fn max_generation_area(self) -> usize {
        match self {
            Self::QwenImage => 1328 * 1328,
            Self::QwenImage21 | Self::Flux2Klein | Self::MossImage => 2048 * 2048,
            Self::MiniMaxH3Image => 4096 * 4096,
        }
    }

    /// The size a `width` x `height` request comes back at: the request
    /// itself, or for one larger than `max_generation_area` the same aspect
    /// ratio shrunk to fit it, each side rounded down to a multiple of
    /// `size_unit` (and at least one unit).
    pub fn capped_size(self, width: usize, height: usize) -> (usize, usize) {
        let ceiling = self.max_generation_area();
        let area = width.saturating_mul(height);
        if area <= ceiling {
            return (width, height);
        }
        let unit = self.size_unit();
        let scale = (ceiling as f64 / area as f64).sqrt();
        // The epsilon keeps an exact fit (2160 * 0.7111… = 1536) from
        // landing a unit short on a rounding error.
        let side = |v: usize| ((v as f64 * scale + 1e-6) as usize / unit).max(1) * unit;
        (side(width), side(height))
    }

    /// The canvas a `width` x `height` request is drawn on: the request
    /// with each side rounded up to a multiple of `size_unit`, or for one
    /// smaller than `min_generation_area` the same aspect ratio scaled up to
    /// it and rounded up the same way. The picture is fitted back to the
    /// request afterwards (see [`fit_to_request`]).
    pub fn generation_canvas(self, width: usize, height: usize) -> (usize, usize) {
        let unit = self.size_unit();
        let floor = self.min_generation_area();
        if width * height >= floor {
            return (round_up(width, unit), round_up(height, unit));
        }
        let scale = (floor as f64 / (width * height) as f64).sqrt();
        let side = |v: usize| (v as f64 * scale / unit as f64).ceil() as usize * unit;
        (side(width), side(height))
    }

    /// The architecture and width of the text encoder the transformer reads.
    pub fn text_encoder(self) -> (&'static str, u64) {
        match self {
            Self::QwenImage => (TEXT_ENCODER_ARCHITECTURE, TEXT_ENCODER_WIDTH),
            Self::QwenImage21 => ("qwen3vl", 4096),
            Self::Flux2Klein => ("qwen3", crate::model_spec::FLUX2_KLEIN_TEXT_ENCODER_WIDTH),
            Self::MossImage => ("qwen35", crate::model_spec::MOSS_IMAGE_TEXT_ENCODER_WIDTH),
            Self::MiniMaxH3Image => (
                "qwen3vl",
                crate::model_spec::MINIMAX_H3_IMAGE_TEXT_ENCODER_WIDTH,
            ),
        }
    }

    /// Where `orangu-server download` fetches the companions from.
    fn text_encoder_download(self) -> (&'static str, &'static str) {
        match self {
            Self::QwenImage => (TEXT_ENCODER_REPO, TEXT_ENCODER_DEFAULT_TAG),
            Self::QwenImage21 => (
                crate::model_download::QWEN_IMAGE_21_TEXT_ENCODER_REPO,
                crate::model_download::QWEN_IMAGE_21_TEXT_ENCODER_TAG,
            ),
            Self::Flux2Klein => (
                crate::model_download::FLUX2_KLEIN_TEXT_ENCODER_REPO,
                crate::model_download::FLUX2_KLEIN_TEXT_ENCODER_TAG,
            ),
            Self::MossImage => (
                crate::model_download::MOSS_IMAGE_TEXT_ENCODER_REPO,
                crate::model_download::MOSS_IMAGE_TEXT_ENCODER_TAG,
            ),
            Self::MiniMaxH3Image => (
                crate::model_download::MINIMAX_H3_IMAGE_TEXT_ENCODER_REPO,
                crate::model_download::MINIMAX_H3_IMAGE_TEXT_ENCODER_TAG,
            ),
        }
    }

    fn vae_download(self) -> (&'static str, &'static str) {
        match self {
            Self::QwenImage => (VAE_REPO, VAE_FILE),
            Self::QwenImage21 => (
                crate::model_download::QWEN_IMAGE_21_VAE_REPO,
                crate::model_download::QWEN_IMAGE_21_VAE_FILE,
            ),
            Self::Flux2Klein => (
                crate::model_download::FLUX2_VAE_REPO,
                crate::model_download::FLUX2_VAE_FILE,
            ),
            Self::MossImage => (
                crate::model_download::MOSS_IMAGE_VAE_REPO,
                crate::model_download::MOSS_IMAGE_VAE_FILE,
            ),
            Self::MiniMaxH3Image => (
                crate::model_download::MINIMAX_H3_IMAGE_VAE_REPO,
                crate::model_download::MINIMAX_H3_IMAGE_VAE_FILE,
            ),
        }
    }

    /// The model's own release settings, before the configuration: see
    /// [`ImageDefaults::default`] for Qwen-Image's. Qwen-Image 2.1's are
    /// forty steps without guidance (`true_cfg_scale = 1.0`, "meant to be
    /// sampled without guidance"); FLUX.2 [klein] base's are fifty at
    /// guidance 4; MOSS-Image's fifty at guidance 3; MiniMax-H3-Image's the
    /// six it was distilled for, without guidance.
    pub fn release_steps_and_cfg(self) -> (usize, f32) {
        match self {
            Self::QwenImage => {
                let d = ImageDefaults::default();
                (d.steps, d.cfg_scale)
            }
            Self::QwenImage21 => (40, 1.0),
            Self::Flux2Klein => (50, 4.0),
            Self::MossImage => (50, 3.0),
            Self::MiniMaxH3Image => (6, 1.0),
        }
    }

    /// The release settings of a step-distilled checkpoint
    /// ([`Pipeline::turbo`]), without guidance: the eight steps Qwen-Image
    /// 2.1 Turbo was distilled for, the four of a distilled FLUX.2 [klein].
    /// No MOSS-Image checkpoint is step-distilled: its release settings.
    pub fn turbo_steps_and_cfg(self) -> (usize, f32) {
        match self {
            Self::Flux2Klein => (4, 1.0),
            Self::MossImage | Self::MiniMaxH3Image => self.release_steps_and_cfg(),
            Self::QwenImage | Self::QwenImage21 => (8, 1.0),
        }
    }

    /// The blank a negative prompt left empty is encoded as: a single
    /// space for the Qwen models (what their own examples pass), the empty
    /// string for FLUX.2 and MOSS-Image, whose pipelines guide against `""`.
    fn blank_negative(self) -> &'static str {
        match self {
            Self::Flux2Klein | Self::MossImage | Self::MiniMaxH3Image => "",
            Self::QwenImage | Self::QwenImage21 => " ",
        }
    }

    /// Multiply-adds per image token per transformer pass — see
    /// [`MACS_PER_TOKEN_PASS`].
    fn macs_per_token_pass(self) -> f64 {
        match self {
            Self::QwenImage => MACS_PER_TOKEN_PASS,
            // `4 × 4096² + 3 × 4096 × 12288` per block, thirty-two blocks.
            Self::QwenImage21 => 7.0e9,
            // `4 × 3072² + 3 × 3072 × 9216` per block, twenty-five blocks.
            Self::Flux2Klein => 3.1e9,
            // `4 × 3072² + 3 × 3072 × 8192` per block, forty-two blocks.
            Self::MossImage => 4.8e9,
            // `5376 × 3 × 7168 + 7168 × 5376 + 3 × 5376 × 14336` per block,
            // fifty blocks, over a 32-pixel token: a quarter of it per
            // 16-pixel cell, the unit the rate model counts in.
            Self::MiniMaxH3Image => 4.8e9,
        }
    }
}

/// The architecture string of the text encoder the pipeline needs.
pub const TEXT_ENCODER_ARCHITECTURE: &str = "qwen2vl";
/// The width of its hidden states, which is what tells a Qwen2.5-VL-7B
/// apart from the 3B (2048) and 72B (8192) in a models directory.
pub const TEXT_ENCODER_WIDTH: u64 = 3584;

/// Where the pipeline gets its companions from — the same places
/// `orangu-server download` fetches them from beside a `qwen_image` model.
pub const TEXT_ENCODER_REPO: &str = crate::model_download::QWEN_IMAGE_TEXT_ENCODER_REPO;
pub const TEXT_ENCODER_DEFAULT_TAG: &str = crate::model_download::QWEN_IMAGE_TEXT_ENCODER_TAG;
pub const VAE_REPO: &str = crate::model_download::QWEN_IMAGE_VAE_REPO;
pub const VAE_FILE: &str = crate::model_download::QWEN_IMAGE_VAE_FILE;

/// Where the server put the text encoder's layers: its backend and the split
/// plan's device per layer (empty when it is not split). A pipeline that
/// opens the encoder's file a second time — FLUX.2 [klein]'s masked encoder,
/// Qwen-Image 2.1's vision path — places that copy the same way. Unplaced,
/// every layer would go to the first device and push the transformer, which
/// runs every step, out of the card's memory.
#[derive(Clone)]
pub struct EncoderPlacement {
    pub backend: Arc<dyn Backend>,
    pub layer_devices: Vec<usize>,
}

impl EncoderPlacement {
    /// Maps the encoder's file with this placement's layer plan, ready for
    /// a model to be built from it on [`Self::backend`].
    fn open(&self, path: &Path) -> Result<LoadedModel> {
        let mut weights = LoadedModel::open(path)?;
        if !self.layer_devices.is_empty() {
            weights.set_layer_devices(self.layer_devices.clone());
        }
        Ok(weights)
    }
}

/// The two files a picture model cannot generate without — and, for
/// Qwen-Image 2.1, the one that lets it edit a picture.
#[derive(Debug, Clone)]
pub struct Companions {
    pub text_encoder: PathBuf,
    pub vae: PathBuf,
    /// The text encoder's vision projector (`mmproj-*.gguf`): with it, a
    /// picture attached to a `qwen_image_2_1` request is *read* — the model
    /// edits it — rather than drawn over. `None` for Qwen-Image, or when
    /// there is none (or `[orangu-server].vision = none`).
    pub vision: Option<PathBuf>,
}

impl Companions {
    /// Finds both companions of a `variant` model: the configured path or
    /// spec when there is one, otherwise the models directory is searched —
    /// for a text encoder GGUF of the right architecture and width (the
    /// largest, when there are several quantizations), and for the VAE by
    /// its tensors rather than its name.
    pub fn locate(
        models_dir: &Path,
        variant: Variant,
        text_encoder: Option<&str>,
        vae: Option<&str>,
        vision: Option<&str>,
    ) -> Result<Self> {
        let text_encoder = match text_encoder {
            Some(spec) => {
                crate::model_spec::resolve_load_target(models_dir, spec)
                    .with_context(|| format!("resolving text_encoder '{spec}'"))?
                    .0
            }
            None => find_text_encoder(models_dir, variant)?,
        };
        let vae = match vae {
            Some(path) => {
                let path = PathBuf::from(path);
                let path = if path.is_absolute() {
                    path
                } else {
                    models_dir.join(path)
                };
                ensure!(path.is_file(), "vae {} is not a file", path.display());
                path
            }
            None => find_vae(models_dir, variant)?,
        };
        let vision = match (variant, vision) {
            (
                Variant::QwenImage
                | Variant::Flux2Klein
                | Variant::MossImage
                | Variant::MiniMaxH3Image,
                _,
            )
            | (_, Some("none")) => None,
            (Variant::QwenImage21, Some(path)) => {
                let path = PathBuf::from(path);
                let path = if path.is_absolute() {
                    path
                } else {
                    models_dir.join(path)
                };
                ensure!(
                    crate::model_spec::is_qwen3vl_8b_projector(&path),
                    "vision {} is not a Qwen3-VL-8B vision projector (an mmproj GGUF)",
                    path.display()
                );
                Some(path)
            }
            (Variant::QwenImage21, None) => {
                crate::model_spec::find_qwen3vl_8b_projector(models_dir, &text_encoder)
            }
        };
        Ok(Self {
            text_encoder,
            vae,
            vision,
        })
    }
}

fn find_text_encoder(models_dir: &Path, variant: Variant) -> Result<PathBuf> {
    let found = match variant {
        Variant::QwenImage => crate::model_spec::find_qwen_image_text_encoder(models_dir),
        Variant::QwenImage21 => crate::model_spec::find_qwen_image21_text_encoder(models_dir),
        Variant::Flux2Klein => crate::model_spec::find_flux2_klein_text_encoder(models_dir),
        Variant::MossImage => crate::model_spec::find_moss_image_text_encoder(models_dir),
        Variant::MiniMaxH3Image => {
            crate::model_spec::find_minimax_h3_image_text_encoder(models_dir)
        }
    };
    let (architecture, width) = variant.text_encoder();
    let (repo, tag) = variant.text_encoder_download();
    let name = match variant {
        Variant::QwenImage => "Qwen2.5-VL-7B",
        Variant::QwenImage21 => "Qwen3-VL-8B",
        Variant::Flux2Klein => "Qwen3-4B",
        Variant::MossImage => "Qwen3.5-9B",
        Variant::MiniMaxH3Image => "Qwen3-VL-32B-Instruct",
    };
    found.ok_or_else(|| {
        anyhow::anyhow!(
            "no {name} text encoder ({architecture}, width {width}) found under {}. A {} model \
             is conditioned on that encoder's hidden states; download one with `orangu-server \
             download {repo}:{tag}` or point [orangu-server].text_encoder at it",
            models_dir.display(),
            variant.architecture(),
        )
    })
}

fn find_vae(models_dir: &Path, variant: Variant) -> Result<PathBuf> {
    let (found, what) = match variant {
        Variant::QwenImage => (
            crate::model_spec::find_qwen_image_vae(models_dir),
            "Qwen-Image VAE (a .safetensors with the Wan decoder)",
        ),
        Variant::QwenImage21 => (
            crate::model_spec::find_qwen_image21_vae(models_dir),
            "Qwen-Image 2.1 VAE (a .safetensors with a 64-channel, RGBA decoder)",
        ),
        Variant::Flux2Klein => (
            crate::model_spec::find_flux2_vae(models_dir),
            "FLUX.2 VAE (a .safetensors with a 32-channel decoder and its latent batch statistics)",
        ),
        // Its own small-decoder VAE, else any FLUX.2 VAE: the same latents.
        Variant::MossImage => (
            crate::model_spec::find_moss_image_vae(models_dir)
                .or_else(|| crate::model_spec::find_flux2_vae(models_dir)),
            "MOSS-Image or FLUX.2 VAE (a .safetensors with a 32-channel decoder and its latent \
             batch statistics)",
        ),
        Variant::MiniMaxH3Image => (
            crate::model_spec::find_minimax_h3_image_vae(models_dir),
            "MiniMax-H3-Image VAE (a .safetensors with a 24-channel vision-transformer decoder)",
        ),
    };
    let (repo, file) = variant.vae_download();
    found.ok_or_else(|| {
        anyhow::anyhow!(
            "no {what} found under {}. It turns the model's latents into pixels; \
             `orangu-server download` of a {} model fetches {repo}'s {file} beside it, or point \
             [orangu-server].vae at the file",
            models_dir.display(),
            variant.architecture(),
        )
    })
}

/// One linear of the transformer, timed on a device and on the CPU — the
/// measurement `backend = auto` makes before committing a picture pipeline
/// to a GPU.
///
/// A picture is prefill-shaped work, hundreds of tokens through every
/// linear, and whether a given GPU beats the CPU at it is a question about
/// the two kernels on the two chips, not about the GPU existing: on a
/// board whose integrated Mali shares the CPU's memory and whose CPU has
/// `i8mm`, the device ran a 256-token step 7.8× *slower* than the CPU.
/// So rather than a rule about device classes, the pipeline runs the same
/// linear both ways and keeps the faster. See [`calibrate`].
#[derive(Debug, Clone, Copy)]
pub struct Calibration {
    /// The tensor's shape, for the log line.
    pub in_dim: usize,
    pub out_dim: usize,
    pub n_tokens: usize,
    /// The second run on each: the first pays for pipeline compilation and
    /// the weight upload, which a picture pays once too but which is not
    /// the per-step cost being compared. `device` is `None` when no device
    /// was offered — an explicit `backend = cpu`, where only the estimate
    /// below is wanted.
    pub device: Option<std::time::Duration>,
    pub cpu: std::time::Duration,
    /// The model's multiply-adds per image token per pass, which scales the
    /// linear's time up to a whole pass.
    pub macs_per_token_pass: f64,
}

impl Calibration {
    pub fn cpu_wins(&self) -> bool {
        self.device.is_none_or(|device| self.cpu <= device)
    }

    /// A first guess at the pipeline's rate in latent-token passes per
    /// second, from the winner's time on the calibration linear. A pass
    /// over one image token is about 6.8 G multiply-adds through the
    /// token-wide linears, and the
    /// calibration linear is `in_dim × out_dim` of them per token — so the
    /// ratio scales the measured time up to a whole pass. Attention adds
    /// to it at larger pictures, so this is a floor on the time, refined
    /// by the first real picture ([`Pipeline::rate`]).
    pub fn token_passes_per_second(&self) -> f64 {
        let winner = match self.device {
            Some(device) if device < self.cpu => device,
            _ => self.cpu,
        };
        let linear_macs = (self.in_dim * self.out_dim) as f64;
        let pass_seconds_per_token =
            winner.as_secs_f64() / self.n_tokens as f64 * (self.macs_per_token_pass / linear_macs);
        1.0 / pass_seconds_per_token.max(1e-9)
    }
}

/// Multiply-adds per image token per transformer pass, the token-wide
/// linears of every block: `3 × 3072² + 3072² + 2 × 3072 × 12288` per block,
/// sixty blocks.
const MACS_PER_TOKEN_PASS: f64 = 6.8e9;

/// Which tensor [`calibrate`] times: the first block's image MLP input
/// projection, the widest linear a step runs and the largest share of it
/// (`mlp` is over half of every pass). Qwen-Image 2.1's is the fused
/// `gate_up` (or, in diffusers' own layout, its `proj` half).
fn calibration_tensor(transformer: &LoadedModel) -> &'static str {
    [
        "transformer_blocks.0.img_mlp.net.0.proj.weight",
        "transformer_blocks.0.img_mlp.gate_up.weight",
        "transformer_blocks.0.img_mlp.proj.weight",
        Flux2Transformer::CALIBRATION_TENSOR,
        MossTransformer::CALIBRATION_TENSOR,
        H3Transformer::CALIBRATION_TENSOR,
    ]
    .into_iter()
    .find(|name| transformer.has_tensor(name))
    .unwrap_or("transformer_blocks.0.img_mlp.net.0.proj.weight")
}
/// The token count [`calibrate`] runs — a 256×256 picture's worth, the
/// smallest size worth generating.
const CALIBRATION_TOKENS: usize = 256;

/// One of the text encoder's own linears, timed at a prompt's width on
/// `device` and on the CPU: `(device, cpu)`, each the second of two runs.
/// What a split asks of every device before giving it encoder layers — a
/// device slower than the cores at this shape only makes every prompt
/// slower. `None` when the encoder has none of the tensors looked for.
pub fn time_encoder_linear(
    encoder: &LoadedModel,
    device: &dyn Backend,
    n_tokens: usize,
) -> Option<(std::time::Duration, std::time::Duration)> {
    let w = [
        "blk.0.ffn_up.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.attn_q.weight",
    ]
    .iter()
    .find_map(|name| encoder.matrix(name).ok())?;
    Some(time_linear(&w, device, n_tokens))
}

/// `w` over `n_tokens` rows on `device` and on the CPU: `(device, cpu)`,
/// each the second of two runs.
pub fn time_linear(
    w: &crate::engine::loader::QuantMatrix,
    device: &dyn Backend,
    n_tokens: usize,
) -> (std::time::Duration, std::time::Duration) {
    let x: Vec<f32> = (0..n_tokens * w.in_dim)
        .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.031)
        .collect();
    let time = |backend: &dyn Backend| {
        let op = crate::engine::backend::MatmulOp { x: &x, n_tokens, w };
        let _ = backend.matmul_batch(std::slice::from_ref(&op));
        let started = Instant::now();
        let _ = backend.matmul_batch(std::slice::from_ref(&op));
        started.elapsed()
    };
    (time(device), time(&crate::engine::backend::CpuBackend))
}

impl Variant {
    /// About how many tokens one prompt puts through the text encoder: the
    /// width [`time_encoder_linear`] measures at.
    pub fn encoder_tokens(self) -> usize {
        match self {
            Self::Flux2Klein => FLUX2_PROMPT_TOKENS,
            Self::QwenImage | Self::QwenImage21 | Self::MossImage | Self::MiniMaxH3Image => 64,
        }
    }
}

/// Times [`CALIBRATION_TENSOR`] through `device` (when one is offered) and
/// through the CPU at [`CALIBRATION_TOKENS`] tokens, on synthetic
/// activations. Each is run twice and the second timed; the whole thing is
/// well under a second on the CPU and a few seconds on a slow device — a
/// startup cost that saves hours when it says no, and that seeds the wait
/// estimate a picture is announced with.
pub fn calibrate(transformer: &LoadedModel, device: Option<&dyn Backend>) -> Result<Calibration> {
    let tensor = calibration_tensor(transformer);
    let w = transformer
        .matrix(tensor)
        .with_context(|| format!("picture model calibration tensor {tensor}"))?;
    let variant =
        Variant::from_architecture(&transformer.config.architecture).unwrap_or(Variant::QwenImage);
    let macs_per_token_pass = variant.macs_per_token_pass();
    // The CPU half on the kernel a step runs: a Qwen-Image 2.1 that holds
    // the per-row `int8` copy (one byte per multiply-add of a token pass)
    // runs its block linears on that, not on the file's weights.
    let rowi8 = (variant == Variant::QwenImage21
        && transformer21::use_rowi8(macs_per_token_pass as u64))
    .then(|| crate::engine::vecdot::RowI8::quantize(w.out_dim, w.in_dim, |o| w.row(o)));
    let n_tokens = CALIBRATION_TOKENS;
    let x: Vec<f32> = (0..n_tokens * w.in_dim)
        .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.031)
        .collect();
    let time = |backend: &dyn Backend| -> std::time::Duration {
        let op = crate::engine::backend::MatmulOp {
            x: &x,
            n_tokens,
            w: &w,
        };
        let _ = backend.matmul_batch(std::slice::from_ref(&op));
        let started = Instant::now();
        let _ = backend.matmul_batch(std::slice::from_ref(&op));
        started.elapsed()
    };
    let cpu = match &rowi8 {
        Some(rows) => {
            let _ = crate::engine::vecdot::matmul_rowi8(&x, n_tokens, rows);
            let started = Instant::now();
            let _ = crate::engine::vecdot::matmul_rowi8(&x, n_tokens, rows);
            started.elapsed()
        }
        None => time(&crate::engine::backend::CpuBackend),
    };
    Ok(Calibration {
        in_dim: w.in_dim,
        out_dim: w.out_dim,
        n_tokens,
        device: device.map(time),
        cpu,
        macs_per_token_pass,
    })
}

/// Where `[orangu-server].image_lora` points: a path as given, a path
/// under the models directory, or a `<user>/<repo>:<file>` reference
/// resolved through the hub-cache layout `download` writes
/// (`models--<user>--<repo>/snapshots/<commit>/<file>`).
pub fn resolve_lora(models_dir: &Path, spec: &str) -> Result<PathBuf> {
    let direct = PathBuf::from(spec);
    if direct.is_file() {
        return Ok(direct);
    }
    let under_models = models_dir.join(spec);
    if under_models.is_file() {
        return Ok(under_models);
    }
    if let Some((repo, file)) = spec.split_once(':')
        && repo.matches('/').count() == 1
    {
        let snapshots = models_dir
            .join(format!("models--{}", repo.replace('/', "--")))
            .join("snapshots");
        if let Ok(entries) = std::fs::read_dir(&snapshots) {
            for entry in entries.flatten() {
                let candidate = entry.path().join(file);
                if candidate.is_file() {
                    return Ok(candidate);
                }
            }
        }
        bail!(
            "image_lora {spec}: {file} is not under {}; fetch it with `orangu-server download {spec}`",
            snapshots.display()
        );
    }
    bail!(
        "image_lora {spec}: no such file, as given or under {}",
        models_dir.display()
    )
}

/// Server-wide defaults a request may override — `[orangu-server].image_*`.
#[derive(Debug, Clone)]
pub struct ImageDefaults {
    pub width: usize,
    pub height: usize,
    pub steps: usize,
    pub cfg_scale: f32,
    pub negative_prompt: String,
    pub strength: f32,
    /// The seed a picture is drawn from when the request names none —
    /// `None` draws one, as every request did before the key existed.
    pub seed: Option<u64>,
    /// The container a picture comes back in when the request names none
    /// and no attachment sets it.
    pub format: ImageFormat,
}

impl Default for ImageDefaults {
    /// Qwen-Image's own release settings: 1024x1024, 50 steps, true CFG 4.0
    /// against a blank negative prompt, and diffusers' image-to-image
    /// `strength` of 0.6.
    fn default() -> Self {
        Self {
            width: 1024,
            height: 1024,
            steps: 50,
            cfg_scale: 4.0,
            negative_prompt: " ".to_string(),
            strength: 0.6,
            seed: None,
            format: ImageFormat::Png,
        }
    }
}

/// One generation.
#[derive(Debug, Clone)]
pub struct ImageRequest {
    pub prompt: String,
    /// `None` takes the server default; `Some("")` is a blank prompt too.
    pub negative_prompt: Option<String>,
    /// The size the picture comes back at: what was asked for, or for a
    /// request past the model's largest, that capped (see `capped_from`).
    pub width: usize,
    pub height: usize,
    /// The size asked for when it was larger than the model draws, and
    /// `width` x `height` is it capped to the model's largest area.
    pub capped_from: Option<(usize, usize)>,
    pub steps: usize,
    /// `<= 1` runs the positive prompt alone — half the work, no guidance.
    pub cfg_scale: f32,
    /// `None` draws one, and the result reports which.
    pub seed: Option<u64>,
    pub format: ImageFormat,
    /// Pictures to start from, for image-to-image or an edit.
    pub init: Option<InitImage>,
}

#[derive(Debug, Clone)]
pub struct InitImage {
    /// PNG, JPEG or SVG bytes, in attachment order; never empty.
    pub pictures: Vec<Vec<u8>>,
    /// How much of the schedule to run: `1.0` ignores the picture's content
    /// entirely (pure noise), `0.0` returns it unchanged.
    pub strength: f32,
}

impl InitImage {
    pub fn first(&self) -> &[u8] {
        self.pictures.first().map_or(&[], Vec::as_slice)
    }
}

#[derive(Debug, Clone)]
pub struct GeneratedImage {
    pub bytes: Vec<u8>,
    pub format: ImageFormat,
    pub width: usize,
    pub height: usize,
    /// The request's [`ImageRequest::capped_from`]: the size asked for,
    /// when the picture is smaller because the model draws no larger.
    pub capped_from: Option<(usize, usize)>,
    pub seed: u64,
    pub steps: usize,
    pub elapsed: std::time::Duration,
    pub timings: Timings,
}

impl GeneratedImage {
    /// `WIDTHxHEIGHT`, for a reply.
    pub fn size(&self) -> String {
        format!("{}x{}", self.width, self.height)
    }

    /// The size asked for as `WIDTHxHEIGHT`, when the picture was capped
    /// below it — what a reply's `requested_size` carries.
    pub fn requested_size(&self) -> Option<String> {
        self.capped_from.map(|(w, h)| format!("{w}x{h}"))
    }
}

/// Where a generation's time went, phase by phase — what `orangu-bench
/// --image` reads to say which of the three models a slow picture is slow
/// in, and what the log line prints beside the total.
#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    /// Encoding the prompt (and the negative one, under guidance) through
    /// the text encoder — plus, for image-to-image, encoding the attached
    /// picture through the VAE.
    pub encode: std::time::Duration,
    /// The denoising loop: every transformer pass, both prompts when
    /// guided, and the Euler steps between them.
    pub denoise: std::time::Duration,
    /// Unpacking the latent, the VAE decode, and writing the file format.
    pub decode: std::time::Duration,
    /// The denoising loop's transformer passes by operation class — see
    /// [`transformer::Stages`].
    pub stages: transformer::Stages,
}

/// Where a generation is, for a progress bar. `step` is `0` for the
/// announcement before the first step, whose `seconds_per_step` is the
/// estimate from [`Pipeline::seconds_per_step`].
#[derive(Debug, Clone, Copy)]
pub struct Progress {
    /// Steps finished so far, and the total the request will run.
    pub step: usize,
    pub steps: usize,
    /// Seconds per step so far, for an estimate of what is left.
    pub seconds_per_step: f64,
    /// Seconds of work still ahead of the first step — the step-0 event's
    /// estimate of the encode (an edit's is most of a step's worth); `0`
    /// once steps run.
    pub pending_seconds: f64,
}

impl Progress {
    /// The estimated seconds left.
    pub fn eta_seconds(&self) -> f64 {
        self.pending_seconds + self.seconds_per_step * self.steps.saturating_sub(self.step) as f64
    }
}

/// What the pipeline has learned about its own speed, for saying how long
/// a picture will take before it starts.
///
/// A transformer pass is not one rate: the linears cost the same per token
/// at every size, attention costs more per token the more tokens there are
/// (it is quadratic), so a rate measured on a 256-token picture is
/// optimistic for a 4,096-token one by nearly 2×. The model here is the
/// two parts kept apart — seconds per token pass for everything but
/// attention, and seconds per token pass for attention *at the size it was
/// measured*, scaled by the ratio of sizes — plus the VAE decode per pixel
/// and the prompt encode, which the steps' rate never covered. Each
/// finished picture replaces all of it from its own `Timings`; the startup
/// calibration seeds the linear part and takes the rest from this board's
/// measured shares.
#[derive(Debug, Clone, Copy)]
pub struct RateModel {
    /// Seconds per latent-token pass, attention excluded.
    pub linear_per_token_pass: f64,
    /// Seconds per latent-token pass spent in attention, measured at
    /// `attention_tokens` tokens; at `n` tokens it is `× n /
    /// attention_tokens`.
    pub attention_per_token_pass: f64,
    pub attention_tokens: f64,
    /// Seconds of VAE decode per output pixel.
    pub decode_per_pixel: f64,
    /// Seconds of prompt encoding per picture.
    pub encode: f64,
    /// Seconds of an edit's encode — vision tower, VAE encode, the prompts
    /// with the picture in them, the prefixes — per reference latent
    /// token, once an edit was measured.
    pub edit_encode_per_token: Option<f64>,
    /// The share of steps that ran the transformer in the last picture —
    /// the rest reused its passes (`image_cache`); `1` with the cache off.
    pub run_share: f64,
}

/// The share of steps expected to run the transformer before a picture
/// has measured it under `image_cache = easy`: 15–17 of 40 on this board,
/// rounded up.
const RUN_SHARE_SEED: f64 = 0.45;

/// The fewest latent tokens a picture may have to teach the [`RateModel`]:
/// below this the pass is weight-bound and says nothing about the per-token
/// rate a real picture runs at.
const RATE_MODEL_MIN_TOKENS: usize = 64;

impl RateModel {
    /// From the startup calibration alone: its rate is the linears'; the
    /// rest are this board's shares at 256 tokens — attention a tenth of
    /// the linears' time there, the VAE 30 µs a pixel, the encoder two
    /// seconds — refined by the first picture.
    pub fn from_calibration(token_passes_per_second: f64) -> Self {
        let linear = 1.0 / token_passes_per_second.max(1e-9);
        Self {
            linear_per_token_pass: linear,
            attention_per_token_pass: 0.1 * linear,
            attention_tokens: 256.0,
            decode_per_pixel: 30e-6,
            encode: 2.0,
            edit_encode_per_token: None,
            run_share: RUN_SHARE_SEED,
        }
    }

    /// The share of a picture's steps that will run the transformer: `1`
    /// with the step cache off, the last picture's share with it on.
    pub fn step_share(&self) -> f64 {
        if stepcache::configured() == stepcache::ImageCache::Off {
            1.0
        } else {
            self.run_share.clamp(0.05, 1.0)
        }
    }

    /// Seconds one denoising step takes at `n_tokens` latent tokens and
    /// `passes_per_step` transformer passes.
    pub fn seconds_per_step(&self, n_tokens: usize, passes_per_step: f64) -> f64 {
        self.seconds_per_step_over(n_tokens, n_tokens, passes_per_step)
    }

    /// [`RateModel::seconds_per_step`] with each token attending to `keys`
    /// — an edit's picture tokens also read the reference's.
    pub fn seconds_per_step_over(&self, n_tokens: usize, keys: usize, passes_per_step: f64) -> f64 {
        let n = n_tokens as f64;
        let attention =
            self.attention_per_token_pass * keys as f64 / self.attention_tokens.max(1.0);
        n * passes_per_step * (self.linear_per_token_pass + attention)
    }

    /// Seconds of an edit's encode with a reference of `reference_tokens`
    /// latent tokens: as the last edit measured it, or before one, 1.7
    /// passes over the reference per prompt (this board at 1024²: 104 s
    /// against a 63 s step).
    pub fn edit_encode(&self, reference_tokens: usize, passes_per_step: f64) -> f64 {
        match self.edit_encode_per_token {
            Some(per_token) => per_token * reference_tokens as f64,
            None => 1.7 * self.seconds_per_step(reference_tokens, passes_per_step),
        }
    }

    /// The whole picture: encode, the steps, the decode.
    pub fn seconds_for(&self, width: usize, height: usize, steps: usize, passes: f64) -> f64 {
        let n_tokens = (width / 16) * (height / 16);
        self.encode
            + self.seconds_per_step(n_tokens, passes) * steps as f64 * self.step_share()
            + self.decode_per_pixel * (width * height) as f64
    }

    /// Latent-token passes per second at `n_tokens`, for `/props`.
    pub fn token_passes_per_second(&self, n_tokens: usize) -> f64 {
        let per_step = self.seconds_per_step(n_tokens, 1.0);
        if per_step > 0.0 {
            n_tokens as f64 / per_step
        } else {
            0.0
        }
    }
}

impl Pipeline {
    /// The latent tokens of the references the attached pictures would be
    /// edited from — `0` when they would not be (no vision tower, or not
    /// readable), as the step-0 estimate counts it.
    fn reference_tokens(&self, request: &ImageRequest) -> usize {
        let Some(init) = request.init.as_ref().filter(|_| self.edits()) else {
            return 0;
        };
        init.pictures
            .iter()
            .map(|bytes| {
                codec::dimensions(bytes).map_or(0, |dims| {
                    let (w, h) = reference_size(dims, request.width * request.height);
                    (w / 16) * (h / 16)
                })
            })
            .sum()
    }

    /// The current [`RateModel`], if any.
    pub fn rate_model(&self) -> Option<RateModel> {
        *self
            .rate
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The rate at the defaults' size, latent-token passes per second, for
    /// `/props`.
    pub fn token_passes_per_second(&self) -> Option<f64> {
        let d = self.defaults();
        let (width, height) = self.variant.generation_canvas(d.width, d.height);
        self.rate_model()
            .map(|m| m.token_passes_per_second((width / 16) * (height / 16)))
    }

    /// The estimated wall time of a whole picture at the server defaults
    /// — the wait the console's user is looking at — or `None` before any
    /// rate is known. It is costed at the canvas the picture is drawn on,
    /// which is what the steps run over.
    pub fn estimated_default_seconds(&self) -> Option<f64> {
        let d = self.defaults();
        let (width, height) = self.variant.generation_canvas(d.width, d.height);
        let passes = if d.cfg_scale > 1.0 { 2.0 } else { 1.0 };
        self.rate_model()
            .map(|m| m.seconds_for(width, height, d.steps, passes))
    }
}

/// The transformer and VAE of one [`Variant`]. There is one per server, so
/// the variants' difference in size costs nothing.
#[allow(clippy::large_enum_variant)]
enum Model {
    QwenImage {
        transformer: QwenImageTransformer,
        vae: QwenImageVae,
    },
    QwenImage21 {
        transformer: QwenImage21Transformer,
        vae: QwenImage21Vae,
    },
    Flux2Klein {
        transformer: Flux2Transformer,
        vae: Flux2Vae,
        /// The Qwen3 encoder read through the reference forward, which
        /// takes the padding mask and returns inner layers.
        text: qwen3vl::TextModel,
    },
    MossImage {
        transformer: MossTransformer,
        vae: Flux2Vae,
    },
    MiniMaxH3Image {
        transformer: H3Transformer,
        vae: H3ImageVae,
        /// The Qwen3-VL encoder read through the reference forward, which
        /// returns an inner layer.
        text: qwen3vl::TextModel,
    },
}

/// A prompt as the transformer reads it: Qwen-Image's text-encoder hidden
/// states, re-read every step, or Qwen-Image 2.1's prompt already run
/// through every block (see [`transformer21`]).
enum Condition {
    Hidden(Vec<f32>),
    Prefix(transformer21::Prefix),
}

/// Qwen3-VL's vision tower and the text model that reads its tokens — what
/// Qwen-Image 2.1 edits with.
struct Vision {
    tower: qwen3vl::VisionTower,
    text: qwen3vl::TextModel,
}

/// A picture Qwen-Image 2.1 edits, prepared once per request: as the
/// vision tower read it, and as VAE latents for the transformer.
struct Reference {
    vision: qwen3vl::VisionOutput,
    /// `[rows * cols, 64]`, normalised, row-major.
    latents: Vec<f32>,
    rows: usize,
    cols: usize,
}

pub fn max_pictures(variant: Variant, edits: bool) -> usize {
    match (variant, edits) {
        (Variant::MiniMaxH3Image, _) => 0,
        (_, true) => usize::MAX,
        (_, false) => 1,
    }
}

pub fn too_many_pictures(count: usize, max: usize) -> String {
    match max {
        0 => "this picture model draws from text alone and takes no attached picture".into(),
        1 => format!(
            "{count} pictures were attached, but this picture model starts from one: only an \
             edit (Qwen-Image 2.1 with its vision projector) reads several"
        ),
        max => format!("{count} pictures were attached; this picture model reads at most {max}"),
    }
}

/// `value` rounded up to a multiple of `unit`.
fn round_up(value: usize, unit: usize) -> usize {
    value.div_ceil(unit) * unit
}

/// A picture drawn on `unit`-rounded canvas, brought to the `width` x
/// `height` asked for. A canvas that is only the request rounded up to the
/// unit is centre-cropped — 1920x1080 is drawn at 1920x1088 and loses four
/// rows top and bottom, no pixel resampled. A larger canvas (the
/// `min_generation_area` floor) is scaled down until it just covers the
/// request, then centre-cropped the same way, so nothing is stretched.
pub fn fit_to_request(
    picture: Feature,
    width: usize,
    height: usize,
    unit: usize,
) -> Result<Feature> {
    if (picture.width, picture.height) == (width, height) {
        return Ok(picture);
    }
    let rounded = (round_up(width, unit), round_up(height, unit));
    let picture = if (picture.width, picture.height) == rounded {
        picture
    } else {
        let scale =
            (width as f64 / picture.width as f64).max(height as f64 / picture.height as f64);
        let cover = |v: usize, at_least: usize| ((v as f64 * scale).round() as usize).max(at_least);
        codec::resize(
            &picture,
            cover(picture.width, width),
            cover(picture.height, height),
        )?
    };
    Ok(codec::crop_centre(&picture, width, height))
}

/// The size a reference picture is read at: its own proportions at the
/// picture's area, sides rounded to 32 — diffusers' `calculate_dimensions`,
/// at the target's area rather than its fixed 1024², so a small (fast)
/// picture reads a small reference.
pub fn reference_size((width, height): (usize, usize), area: usize) -> (usize, usize) {
    let area = match reference_cap() {
        ReferenceCap::Output => area,
        // Its own pixels at most — upsampling it adds none — though never
        // below 256², where the vision tower's grid grows thin.
        ReferenceCap::Source => area.min((width * height).max(256 * 256)),
        ReferenceCap::Area(cap) => area.min(cap),
    };
    let ratio = width.max(1) as f64 / height.max(1) as f64;
    let w = (area as f64 * ratio).sqrt();
    let h = w / ratio;
    let round = |v: f64| ((v / 32.0).round().max(1.0) as usize) * 32;
    (round(w), round(h))
}

/// `[orangu-server].image_reference_size`: the area an edit's reference
/// is read at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReferenceCap {
    /// The picture's own area (diffusers reads 1024² whatever it gets).
    Output,
    /// The picture's area, but no more than the attached picture's own —
    /// the default: upsampling a reference adds no information, only
    /// prefix tokens and keys in every step.
    #[default]
    Source,
    /// The picture's area, but no more than this many pixels.
    Area(usize),
}

impl ReferenceCap {
    /// `output`, `source`, or `WIDTHxHEIGHT`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "output" => Some(Self::Output),
            "source" => Some(Self::Source),
            other => {
                crate::engine::settings::parse_image_size(other).map(|(w, h)| Self::Area(w * h))
            }
        }
    }
}

static REFERENCE_CAP: std::sync::Mutex<ReferenceCap> = std::sync::Mutex::new(ReferenceCap::Source);

/// Set once by `main`.
pub fn set_reference_cap(cap: ReferenceCap) {
    *REFERENCE_CAP.lock().unwrap_or_else(|p| p.into_inner()) = cap;
}

/// The cap, `ORANGU_IMAGE_REFERENCE` over the configuration.
fn reference_cap() -> ReferenceCap {
    std::env::var("ORANGU_IMAGE_REFERENCE")
        .ok()
        .and_then(|v| ReferenceCap::parse(&v))
        .unwrap_or_else(|| *REFERENCE_CAP.lock().unwrap_or_else(|p| p.into_inner()))
}

pub struct Pipeline {
    model: Model,
    pub variant: Variant,
    /// Present when a Qwen-Image 2.1 model has its vision projector: an
    /// attached picture is then edited.
    vision: Option<Vision>,
    /// The text encoder — the server's `ModelForward`, shared with the
    /// `Engine` that also answers embeddings with it.
    encoder: Arc<dyn ModelForward>,
    tokenizer: Arc<Tokenizer>,
    /// What a request gets when it does not say — the config's picture
    /// keys as the server came up, and since then whatever `POST /props`
    /// (the console's Image settings) last set. Read with [`Pipeline::
    /// defaults`], a clone: a request is built from one consistent set.
    defaults: RwLock<ImageDefaults>,
    /// The defaults as configured — what a reset goes back to.
    pub configured: ImageDefaults,
    pub companions: Companions,
    /// The adapter the transformer carries, for `/props` — set by `prepare`
    /// after the load, which is where the file was resolved.
    pub adapter: Option<PathBuf>,
    /// Whether the transformer is a step-distilled checkpoint
    /// ([`Variant::is_step_distilled`]): Qwen-Image 2.1 Turbo, which samples
    /// on its own fixed schedule ([`scheduler::QWEN_IMAGE_21_TURBO`]), or a
    /// distilled FLUX.2 [klein], whose schedule is the base model's at its
    /// own few steps — set by `prepare` after the load, which is where the
    /// file name is known.
    pub turbo: bool,
    /// One generation at a time — see the module doc.
    busy: Mutex<()>,
    /// Latent-token passes per second, as last measured: seeded from the
    /// startup calibration, replaced by every finished picture's own rate.
    /// What the step-0 progress event and `/props` announce a wait from.
    rate: Mutex<Option<RateModel>>,
}

impl Pipeline {
    // Eight parameters: the three models, the two companions' record, the
    // backend, the defaults, the seed rate and the adapter — each a thing
    // `prepare` resolved separately, and a struct for them would only move
    // the same eight names one line down.
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        transformer: &LoadedModel,
        companions: Companions,
        encoder: Arc<dyn ModelForward>,
        encoder_placement: EncoderPlacement,
        tokenizer: Arc<Tokenizer>,
        backend: Arc<dyn Backend>,
        defaults: ImageDefaults,
        rate: Option<RateModel>,
        lora: Option<lora::Lora>,
        merge_lora: bool,
        mut merged_cache: Option<lora::MergedCache>,
        vae_precision: vae::VaePrecision,
    ) -> Result<Self> {
        let variant =
            Variant::from_architecture(&transformer.config.architecture).ok_or_else(|| {
                anyhow::anyhow!(
                    "{} is not a picture model this pipeline serves",
                    transformer.config.architecture
                )
            })?;
        let (_, text_width) = variant.text_encoder();
        if variant == Variant::MiniMaxH3Image {
            ensure!(
                lora.is_none(),
                "no adapter is served for {}: set [orangu-server].image_lora = none",
                variant.architecture()
            );
            let transformer = H3Transformer::load(transformer, backend.clone())
                .context("building the minimax_h3_image transformer")?;
            ensure!(
                transformer.config.txt_dim == encoder.config().n_embd,
                "the transformer reads {}-wide text states but the text encoder produces {} \
                 (MiniMax-H3-Image reads Qwen3-VL-32B-Instruct: point \
                 [orangu-server].text_encoder at it)",
                transformer.config.txt_dim,
                encoder.config().n_embd
            );
            let weights = encoder_placement
                .open(&companions.text_encoder)
                .context("mapping the text encoder")?;
            ensure!(
                weights.config.n_layer >= crate::model_spec::MINIMAX_H3_IMAGE_TEXT_LAYER,
                "the text encoder has {} layers; the transformer reads layer {}",
                weights.config.n_layer,
                crate::model_spec::MINIMAX_H3_IMAGE_TEXT_LAYER
            );
            let text = qwen3vl::TextModel::load(&weights, encoder_placement.backend.clone())?;
            let vae = H3ImageVae::load(&companions.vae, backend, vae_precision)
                .context("loading the VAE")?;
            return Ok(Self::assemble(
                Model::MiniMaxH3Image {
                    transformer,
                    vae,
                    text,
                },
                variant,
                encoder,
                tokenizer,
                defaults,
                companions,
                rate,
            ));
        }
        if variant == Variant::MossImage {
            ensure!(
                lora.is_none(),
                "no adapter is served for {}: set [orangu-server].image_lora = none",
                variant.architecture()
            );
            let transformer = MossTransformer::load(transformer, backend.clone())
                .context("building the moss_image transformer")?;
            ensure!(
                transformer.config.txt_dim == encoder.config().n_embd,
                "the transformer reads {}-wide text states but the text encoder produces {} \
                 (MOSS-Image reads Qwen3.5-9B: point [orangu-server].text_encoder at it)",
                transformer.config.txt_dim,
                encoder.config().n_embd
            );
            let vae = Flux2Vae::load(&companions.vae, backend, vae_precision)
                .context("loading the VAE")?;
            return Ok(Self::assemble(
                Model::MossImage { transformer, vae },
                variant,
                encoder,
                tokenizer,
                defaults,
                companions,
                rate,
            ));
        }
        if variant == Variant::Flux2Klein {
            ensure!(
                lora.is_none(),
                "no adapter is served for {}: set [orangu-server].image_lora = none",
                variant.architecture()
            );
            let transformer = Flux2Transformer::load(transformer, backend.clone())
                .context("building the flux2_klein transformer")?;
            let layers = FLUX2_TEXT_LAYERS.len();
            ensure!(
                transformer.config.txt_dim == layers * encoder.config().n_embd,
                "the transformer reads {}-wide text states — {layers} layers of a {}-wide encoder \
                 — but the text encoder is {} wide{}",
                transformer.config.txt_dim,
                transformer.config.txt_dim / layers,
                encoder.config().n_embd,
                if transformer.config.txt_dim == layers * 4096 {
                    " (a FLUX.2 [klein] 9B reads Qwen3-8B: point [orangu-server].text_encoder at it)"
                } else {
                    ""
                }
            );
            let weights = encoder_placement
                .open(&companions.text_encoder)
                .context("mapping the text encoder")?;
            let text = qwen3vl::TextModel::load(&weights, encoder_placement.backend.clone())?;
            ensure!(
                FLUX2_TEXT_LAYERS
                    .iter()
                    .all(|&l| l <= weights.config.n_layer),
                "the text encoder has {} layers; the transformer reads layer {}",
                weights.config.n_layer,
                FLUX2_TEXT_LAYERS[layers - 1]
            );
            let vae = Flux2Vae::load(&companions.vae, backend, vae_precision)
                .context("loading the VAE")?;
            return Ok(Self::assemble(
                Model::Flux2Klein {
                    transformer,
                    vae,
                    text,
                },
                variant,
                encoder,
                tokenizer,
                defaults,
                companions,
                rate,
            ));
        }
        if variant == Variant::QwenImage21 {
            ensure!(
                lora.is_none(),
                "no adapter is published for {}: set [orangu-server].image_lora = none",
                variant.architecture()
            );
            let transformer = QwenImage21Transformer::load(transformer, backend.clone())
                .context("building the qwen_image_2_1 transformer")?;
            ensure!(
                transformer.config.txt_dim as u64 == text_width
                    && encoder.config().n_embd as u64 == text_width,
                "the transformer reads {}-wide text states but the text encoder produces {}",
                transformer.config.txt_dim,
                encoder.config().n_embd
            );
            let mut vae = QwenImage21Vae::load(&companions.vae, backend.clone(), vae_precision)
                .context("loading the VAE")?;
            vae.choose_backend();
            let vision = match &companions.vision {
                Some(path) => {
                    let tower = qwen3vl::VisionTower::load(path, backend.clone())?;
                    ensure!(
                        tower.out_width as u64 == text_width,
                        "the vision projector writes {}-wide tokens for a {text_width}-wide \
                         text encoder",
                        tower.out_width
                    );
                    let weights = encoder_placement
                        .open(&companions.text_encoder)
                        .context("mapping the text encoder for the vision path")?;
                    let text = qwen3vl::TextModel::load(&weights, encoder_placement.backend)?;
                    Some(Vision { tower, text })
                }
                None => None,
            };
            let mut pipeline = Self::assemble(
                Model::QwenImage21 { transformer, vae },
                variant,
                encoder,
                tokenizer,
                defaults,
                companions,
                rate,
            );
            pipeline.vision = vision;
            return Ok(pipeline);
        }
        let started = Instant::now();
        let merging = lora.is_some() && merge_lora;
        let hit = merged_cache.as_ref().is_some_and(|c| c.is_hit());
        let transformer = QwenImageTransformer::load(
            transformer,
            backend.clone(),
            lora,
            merge_lora,
            merged_cache.as_mut(),
        )
        .context("building the qwen_image transformer")?;
        if merging {
            if hit {
                log::info!(
                    "orangu-server: [image] LoRA merge read from {} in {:.0} s",
                    merged_cache
                        .as_ref()
                        .map(|c| c.path().display().to_string())
                        .unwrap_or_default(),
                    started.elapsed().as_secs_f64()
                );
            } else {
                log::info!(
                    "orangu-server: [image] LoRA merged into the transformer's weights in {:.0} s",
                    started.elapsed().as_secs_f64()
                );
                if let Some(cache) = merged_cache.as_mut() {
                    let writing = Instant::now();
                    match cache.flush() {
                        Ok(bytes) if bytes > 0 => log::info!(
                            "orangu-server: [image] merged weights cached at {} ({}, {:.0} s) — \
                             the next start skips the merge",
                            cache.path().display(),
                            crate::format::format_bytes(bytes),
                            writing.elapsed().as_secs_f64()
                        ),
                        Ok(_) => {}
                        Err(err) => log::warn!(
                            "orangu-server: [image] the merged weights could not be cached at {}: \
                             {err:#} — every start will merge again",
                            cache.path().display()
                        ),
                    }
                }
            }
        }
        ensure!(
            transformer.config.txt_dim as u64 == text_width
                && encoder.config().n_embd as u64 == text_width,
            "the transformer reads {}-wide text states but the text encoder produces {}",
            transformer.config.txt_dim,
            encoder.config().n_embd
        );
        let vae = QwenImageVae::load(&companions.vae, backend, vae_precision)
            .context("loading the VAE")?;
        Ok(Self::assemble(
            Model::QwenImage { transformer, vae },
            variant,
            encoder,
            tokenizer,
            defaults,
            companions,
            rate,
        ))
    }

    fn assemble(
        model: Model,
        variant: Variant,
        encoder: Arc<dyn ModelForward>,
        tokenizer: Arc<Tokenizer>,
        defaults: ImageDefaults,
        companions: Companions,
        rate: Option<RateModel>,
    ) -> Self {
        let mut defaults = defaults;
        let (width, height) = variant.capped_size(defaults.width, defaults.height);
        if (width, height) != (defaults.width, defaults.height) {
            log::warn!(
                "orangu-server: [image] image_size {}x{} is larger than {} draws; pictures \
                 default to {width}x{height}",
                defaults.width,
                defaults.height,
                variant.architecture()
            );
            defaults.width = width;
            defaults.height = height;
        }
        Self {
            model,
            variant,
            vision: None,
            encoder,
            tokenizer,
            configured: defaults.clone(),
            defaults: RwLock::new(defaults),
            companions,
            adapter: None,
            turbo: false,
            busy: Mutex::new(()),
            rate: Mutex::new(rate),
        }
    }

    pub fn transformer_config(&self) -> &transformer::TransformerConfig {
        match &self.model {
            Model::QwenImage { transformer, .. } => &transformer.config,
            Model::QwenImage21 { transformer, .. } => &transformer.config,
            Model::Flux2Klein { transformer, .. } => &transformer.config,
            Model::MossImage { transformer, .. } => &transformer.config,
            Model::MiniMaxH3Image { transformer, .. } => &transformer.config,
        }
    }

    /// See [`Variant::size_unit`].
    pub fn size_unit(&self) -> usize {
        self.variant.size_unit()
    }

    /// The current picture defaults.
    pub fn defaults(&self) -> ImageDefaults {
        self.defaults
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Replaces the picture defaults — `POST /props`. Validation is the
    /// caller's (`http::images::apply_settings`): what arrives here is a
    /// set a request could be built from.
    pub fn set_defaults(&self, defaults: ImageDefaults) {
        *self
            .defaults
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = defaults;
    }

    /// Runs one short prompt through the text encoder, the way a picture
    /// does, so its weights are on their device before the first request.
    /// They are placed on first use, and from a cold disk that is most of a
    /// start-up; done here, after the server answers, it overlaps the idle
    /// time instead. Holds the picture lock, so a request that arrives
    /// meanwhile waits for it rather than racing it.
    pub fn warm_encoder(&self) -> Result<()> {
        let _turn = self
            .busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        const PROMPT: &str = "a cat";
        match &self.model {
            Model::QwenImage { .. } => self.encode_prompt(PROMPT).map(drop),
            Model::QwenImage21 { .. } => self.encode_prompt21(PROMPT).map(drop),
            Model::MossImage { .. } => self.encode_prompt_moss(PROMPT).map(drop),
            Model::Flux2Klein { text, .. } => self
                .encode_prompt_flux2(text, PROMPT, &AtomicBool::new(false))
                .map(drop),
            Model::MiniMaxH3Image { text, .. } => self
                .encode_prompt_h3(text, PROMPT, &AtomicBool::new(false))
                .map(drop),
        }
    }

    /// A prompt's conditioning: the text encoder's final hidden states for
    /// the prompt's own tokens, `[n, 3584]`.
    fn encode_prompt(&self, prompt: &str) -> Result<Vec<f32>> {
        let prefix = self.tokenizer.encode(PROMPT_TEMPLATE_PREFIX, false);
        let text = format!("{PROMPT_TEMPLATE_PREFIX}{prompt}{PROMPT_TEMPLATE_SUFFIX}");
        let mut tokens = self.tokenizer.encode(&text, false);
        ensure!(
            tokens.starts_with(&prefix),
            "the prompt template did not tokenize as a prefix of the prompt"
        );
        // diffusers truncates the whole rendered text to `max_length +
        // drop_idx`, so the suffix goes first on a long prompt.
        tokens.truncate(prefix.len() + MAX_PROMPT_TOKENS);
        let width = self.encoder.config().n_embd;
        let hidden = self
            .encoder
            .forward_hidden_states(&tokens)
            .context("running the text encoder")?;
        ensure!(
            hidden.len() == tokens.len() * width,
            "text encoder returned the wrong shape"
        );
        let mut out = hidden;
        out.drain(..prefix.len() * width);
        ensure!(!out.is_empty(), "the prompt encoded to no tokens");
        Ok(out)
    }

    /// Qwen-Image 2.1's conditioning: the Qwen3-VL encoder's last decoder
    /// layer, *before* its final norm, for everything after the system turn
    /// — `[n, 4096]`. A prompt longer than [`MAX_PROMPT_TOKENS`] is cut there
    /// (diffusers reads any length; this bounds a pass's memory).
    fn encode_prompt21(&self, prompt: &str) -> Result<Vec<f32>> {
        let system = self.tokenizer.encode(PROMPT21_SYSTEM, false);
        let text =
            format!("{PROMPT21_SYSTEM}{PROMPT21_USER_PREFIX}{prompt}{PROMPT_TEMPLATE_SUFFIX}");
        let mut tokens = self.tokenizer.encode(&text, false);
        ensure!(
            tokens.starts_with(&system),
            "the prompt template did not tokenize as a prefix of the prompt"
        );
        tokens.truncate(system.len() + MAX_PROMPT_TOKENS);
        let width = self.encoder.config().n_embd;
        let mut hidden = self
            .encoder
            .forward_hidden_states_pre_norm(&tokens)
            .context("running the text encoder")?;
        ensure!(
            hidden.len() == tokens.len() * width,
            "text encoder returned the wrong shape"
        );
        hidden.drain(..system.len() * width);
        ensure!(!hidden.is_empty(), "the prompt encoded to no tokens");
        Ok(hidden)
    }

    /// FLUX.2 [klein]'s conditioning: the prompt in the Qwen3 chat template,
    /// truncated or padded with `<|endoftext|>` to [`FLUX2_PROMPT_TOKENS`],
    /// and the encoder's [`FLUX2_TEXT_LAYERS`] side by side for every token
    /// — padding included, as diffusers hands them to the transformer —
    /// `[512, 3 × width]`.
    fn encode_prompt_flux2(
        &self,
        text: &qwen3vl::TextModel,
        prompt: &str,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let rendered = format!("{PROMPT21_USER_PREFIX}{prompt}{FLUX2_PROMPT_SUFFIX}");
        let mut tokens = self.tokenizer.encode(&rendered, false);
        tokens.truncate(FLUX2_PROMPT_TOKENS);
        let n_real = tokens.len();
        ensure!(n_real > 0, "the prompt encoded to no tokens");
        let pad = self.tokenizer.encode("<|endoftext|>", false);
        ensure!(
            pad.len() == 1,
            "the text encoder's tokenizer has no <|endoftext|> token to pad with"
        );
        tokens.resize(FLUX2_PROMPT_TOKENS, pad[0]);
        text.forward_layers_masked(&tokens, n_real, &FLUX2_TEXT_LAYERS, Some(cancel))
            .context("running the text encoder")
    }

    /// MOSS-Image's conditioning: the prompt in the Qwen3.5 chat template
    /// with an open thought, the encoder's final hidden states for every
    /// token — `[n, 4096]`, before the transformer's text blocks.
    fn encode_prompt_moss(&self, prompt: &str) -> Result<Vec<f32>> {
        let rendered = format!(
            "{PROMPT21_USER_PREFIX}{}{MOSS_PROMPT_SUFFIX}",
            prompt.trim()
        );
        let mut tokens = self.tokenizer.encode(&rendered, false);
        tokens.truncate(MOSS_PROMPT_TOKENS);
        ensure!(!tokens.is_empty(), "the prompt encoded to no tokens");
        let width = self.encoder.config().n_embd;
        let hidden = self
            .encoder
            .forward_hidden_states(&tokens)
            .context("running the text encoder")?;
        ensure!(
            hidden.len() == tokens.len() * width,
            "text encoder returned the wrong shape"
        );
        Ok(hidden)
    }

    /// MiniMax-H3-Image's conditioning: the bare prompt (no chat template)
    /// through the encoder's first [`crate::model_spec::
    /// MINIMAX_H3_IMAGE_TEXT_LAYER`] layers — `[n, 5120]`, before the
    /// transformer's text blocks.
    fn encode_prompt_h3(
        &self,
        text: &qwen3vl::TextModel,
        prompt: &str,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let mut tokens = self.tokenizer.encode(prompt, false);
        tokens.truncate(MINIMAX_H3_PROMPT_TOKENS);
        ensure!(!tokens.is_empty(), "the prompt encoded to no tokens");
        let n = tokens.len();
        text.forward_layers_masked(
            &tokens,
            n,
            &[crate::model_spec::MINIMAX_H3_IMAGE_TEXT_LAYER],
            Some(cancel),
        )
        .context("running the text encoder")
    }

    /// A prompt as the transformer reads it (see [`Condition`]).
    fn condition(&self, prompt: &str, cancel: &AtomicBool) -> Result<Condition> {
        match &self.model {
            Model::QwenImage { .. } => Ok(Condition::Hidden(self.encode_prompt(prompt)?)),
            Model::MossImage { transformer, .. } => {
                let started = Instant::now();
                let hidden = self.encode_prompt_moss(prompt)?;
                let encoded = started.elapsed();
                if cancelled(Some(cancel)) {
                    bail!("cancelled");
                }
                let text = transformer.embed_text(&hidden)?;
                log::info!(
                    "orangu-server: [image] prompt: text encoder {:.1}s, text blocks {:.1}s \
                     ({} tokens)",
                    encoded.as_secs_f64(),
                    (started.elapsed() - encoded).as_secs_f64(),
                    hidden.len() / self.encoder.config().n_embd.max(1),
                );
                Ok(Condition::Hidden(text))
            }
            Model::MiniMaxH3Image {
                transformer, text, ..
            } => {
                let started = Instant::now();
                let hidden = self.encode_prompt_h3(text, prompt, cancel)?;
                let encoded = started.elapsed();
                if cancelled(Some(cancel)) {
                    bail!("cancelled");
                }
                let refined = transformer.embed_text(&hidden)?;
                log::info!(
                    "orangu-server: [image] prompt: text encoder {:.1}s, text blocks {:.1}s \
                     ({} tokens)",
                    encoded.as_secs_f64(),
                    (started.elapsed() - encoded).as_secs_f64(),
                    hidden.len() / transformer.config.txt_dim.max(1),
                );
                Ok(Condition::Hidden(refined))
            }
            Model::Flux2Klein { text, .. } => {
                let started = Instant::now();
                let hidden = self.encode_prompt_flux2(text, prompt, cancel)?;
                log::info!(
                    "orangu-server: [image] prompt: text encoder {:.1}s",
                    started.elapsed().as_secs_f64()
                );
                Ok(Condition::Hidden(hidden))
            }
            Model::QwenImage21 { transformer, .. } => {
                let started = Instant::now();
                let hidden = self.encode_prompt21(prompt)?;
                let encoded = started.elapsed();
                let prefix = transformer.prefill(&hidden, Some(cancel))?;
                log::info!(
                    "orangu-server: [image] prompt: text encoder {:.1}s, transformer prefix {:.1}s \
                     ({} tokens)",
                    encoded.as_secs_f64(),
                    (started.elapsed() - encoded).as_secs_f64(),
                    hidden.len() / self.encoder.config().n_embd.max(1),
                );
                Ok(Condition::Prefix(prefix))
            }
        }
    }

    /// Whether an attached picture is edited — read by the text encoder's
    /// vision tower and placed in the transformer's prompt — rather than
    /// drawn over from a noised copy of it (`strength`).
    pub fn edits(&self) -> bool {
        self.vision.is_some()
    }

    pub fn max_pictures(&self) -> usize {
        max_pictures(self.variant, self.edits())
    }

    /// An attached picture prepared for editing a `(width, height)`
    /// picture: read by the vision tower, and encoded (the posterior's
    /// mean, as diffusers takes it) to latents.
    fn prepare_reference(
        &self,
        bytes: &[u8],
        width: usize,
        height: usize,
        cancel: &AtomicBool,
    ) -> Result<Reference> {
        let (Some(vision), Model::QwenImage21 { vae, .. }) = (&self.vision, &self.model) else {
            bail!("this picture model does not edit pictures");
        };
        let dims = codec::dimensions(bytes).context("reading the attached picture")?;
        let (w, h) = reference_size(dims, width * height);
        // The encoder sees the picture on white, as the processor flattens
        // an RGBA one; the VAE reads all four channels.
        let rgb = codec::decode_to_feature(bytes, w, h).context("reading the attached picture")?;
        let started = Instant::now();
        let seen = vision
            .tower
            .encode(&rgb, Some(cancel))
            .context("reading the attached picture through the vision tower")?;
        let tower = started.elapsed();
        let rgba =
            codec::decode_to_rgba_feature(bytes, w, h).context("reading the attached picture")?;
        let (mean, _) = vae
            .encode_unless(&rgba, Some(cancel))
            .context("encoding the attached picture")?;
        log::info!(
            "orangu-server: [image] reference {w}x{h}: vision tower {:.1}s, VAE encode {:.1}s",
            tower.as_secs_f64(),
            (started.elapsed() - tower).as_secs_f64()
        );
        let mut latents = mean.data;
        normalize_latent21(&mut latents);
        Ok(Reference {
            vision: seen,
            latents,
            rows: h / vae21::SPATIAL_COMPRESSION,
            cols: w / vae21::SPATIAL_COMPRESSION,
        })
    }

    /// Qwen-Image 2.1's conditioning for an edit: diffusers'
    /// `prompt_template_ti2i` — each picture's `<|image_pad|>` run inside
    /// the user turn — through the text encoder with the vision tokens in
    /// it, then through the transformer with the pictures' latents where
    /// the encoder read them.
    fn condition_edit(
        &self,
        prompt: &str,
        references: &[Reference],
        cancel: &AtomicBool,
    ) -> Result<Condition> {
        let (Some(vision), Model::QwenImage21 { transformer, .. }) = (&self.vision, &self.model)
        else {
            bail!("this picture model does not edit pictures");
        };
        ensure!(!references.is_empty(), "an edit needs a picture");
        let system = self.tokenizer.encode(PROMPT21_SYSTEM, false);
        let text = format!(
            "{PROMPT21_SYSTEM}{PROMPT21_USER_PREFIX}{}{prompt}{PROMPT_TEMPLATE_SUFFIX}",
            edit_picture_tags(references.len())
        );
        let mut tokens = self.tokenizer.encode(&text, false);
        ensure!(
            tokens.starts_with(&system),
            "the prompt template did not tokenize as a prefix of the prompt"
        );
        let pad = self.tokenizer.encode("<|image_pad|>", false);
        ensure!(
            pad.len() == 1,
            "the text encoder's tokenizer has no <|image_pad|> token"
        );
        let pad = pad[0];
        // The template's pads precede the prompt, so the first ones are the pictures'.
        let pads: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|&(_, &t)| t == pad)
            .map(|(i, _)| i)
            .take(references.len())
            .collect();
        ensure!(
            pads.len() == references.len(),
            "the prompt template lost its pictures: {} of {}",
            pads.len(),
            references.len()
        );
        let mut starts = Vec::with_capacity(references.len());
        let mut shift = 0usize;
        for (&at, reference) in pads.iter().zip(references) {
            let (rows, cols) = reference.vision.grid;
            let slots = rows * cols;
            ensure!(
                slots * 4 == reference.rows * reference.cols,
                "the vision tower read {slots} cells of a {}x{} latent",
                reference.rows,
                reference.cols
            );
            let at = at + shift;
            tokens.splice(at..at + 1, std::iter::repeat_n(pad, slots));
            starts.push(at);
            shift += slots - 1;
        }
        let started = Instant::now();
        let pictures: Vec<qwen3vl::PromptPicture<'_>> = starts
            .iter()
            .zip(references)
            .map(|(&start, reference)| qwen3vl::PromptPicture {
                start,
                vision: &reference.vision,
            })
            .collect();
        let hidden = vision
            .text
            .forward_pre_norm(&tokens, &pictures, Some(cancel))?;
        let width = self.encoder.config().n_embd;
        ensure!(
            hidden.len() == tokens.len() * width,
            "text encoder returned the wrong shape"
        );
        let mut segments = Vec::new();
        let mut from = system.len();
        for (&at, reference) in starts.iter().zip(references) {
            if at > from {
                segments.push(transformer21::Segment::Text(
                    &hidden[from * width..at * width],
                ));
            }
            segments.push(transformer21::Segment::Picture {
                latents: &reference.latents,
                rows: reference.rows,
                cols: reference.cols,
            });
            let (rows, cols) = reference.vision.grid;
            from = at + rows * cols;
        }
        if from < tokens.len() {
            segments.push(transformer21::Segment::Text(&hidden[from * width..]));
        }
        let text = started.elapsed();
        let prefix = transformer.prefill_segments(&segments, Some(cancel))?;
        log::info!(
            "orangu-server: [image] edit prompt: text encoder {:.1}s over {} tokens, \
             transformer prefix {:.1}s over {} tokens",
            text.as_secs_f64(),
            tokens.len(),
            (started.elapsed() - text).as_secs_f64(),
            prefix.n_txt
        );
        Ok(Condition::Prefix(prefix))
    }

    fn take_stages(&self) -> transformer::Stages {
        match &self.model {
            Model::QwenImage { transformer, .. } => transformer.take_stages(),
            Model::QwenImage21 { transformer, .. } => transformer.take_stages(),
            Model::Flux2Klein { transformer, .. } => transformer.take_stages(),
            Model::MossImage { transformer, .. } => transformer.take_stages(),
            Model::MiniMaxH3Image { transformer, .. } => transformer.take_stages(),
        }
    }

    /// One velocity prediction for `latents` under `condition`, for a step
    /// from `sigma` to `sigma_next` (MiniMax-H3-Image picks its output heads
    /// by both). `negative` marks the guidance branch, which MOSS-Image runs
    /// with [`MOSS_UNCOND_SKIP`] left out.
    #[allow(clippy::too_many_arguments)]
    fn velocity(
        &self,
        latents: &[f32],
        grid: (usize, usize),
        condition: &Condition,
        sigma: f32,
        sigma_next: f32,
        negative: bool,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        match (&self.model, condition) {
            (Model::QwenImage { transformer, .. }, Condition::Hidden(txt)) => {
                transformer.forward(&ForwardInput {
                    img: latents,
                    grid,
                    txt,
                    sigma,
                    cancel: Some(cancel),
                })
            }
            (Model::QwenImage21 { transformer, .. }, Condition::Prefix(prefix)) => transformer
                .forward(&transformer21::ForwardInput {
                    img: latents,
                    grid,
                    prefix,
                    sigma,
                    cancel: Some(cancel),
                }),
            (Model::Flux2Klein { transformer, .. }, Condition::Hidden(txt)) => {
                transformer.forward(&flux2::ForwardInput {
                    img: latents,
                    grid,
                    txt,
                    sigma,
                    cancel: Some(cancel),
                })
            }
            (Model::MossImage { transformer, .. }, Condition::Hidden(txt)) => {
                transformer.forward(&moss::ForwardInput {
                    img: latents,
                    grid,
                    txt,
                    sigma,
                    skip: if negative { &MOSS_UNCOND_SKIP } else { &[] },
                    cancel: Some(cancel),
                })
            }
            (Model::MiniMaxH3Image { transformer, .. }, Condition::Hidden(txt)) => transformer
                .forward(&minimax_h3::ForwardInput {
                    img: latents,
                    grid,
                    txt,
                    sigma,
                    sigma_next,
                    cancel: Some(cancel),
                }),
            _ => bail!("a prompt encoded for one picture model was given to the other"),
        }
    }

    /// Whether a guided step runs its two passes side by side: FLUX.2
    /// [klein] with its linears on a device, where one pass's host attention
    /// and element-wise work fill the time the other waits on the device.
    /// The others keep one pass at a time (Qwen-Image 2.1 overlaps inside
    /// its pass already). `ORANGU_IMAGE_PASS_OVERLAP=0` turns it off.
    fn passes_overlap(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| {
            crate::engine::env::flag_on_unless_disabled("ORANGU_IMAGE_PASS_OVERLAP")
        });
        on && matches!(&self.model, Model::Flux2Klein { transformer, .. } if transformer.on_device())
    }

    /// Classifier-free guidance of `positive` by `negative`: Qwen-Image's
    /// with its norm rescale ([`guide`]), the others' plain.
    fn guide(&self, positive: &mut [f32], negative: &[f32], scale: f32, token_width: usize) {
        match self.variant {
            Variant::QwenImage => guide(positive, negative, scale, token_width),
            Variant::QwenImage21
            | Variant::Flux2Klein
            | Variant::MossImage
            | Variant::MiniMaxH3Image => {
                for (p, n) in positive.iter_mut().zip(negative) {
                    *p = n + scale * (*p - n);
                }
            }
        }
    }

    /// The clean latent tokens of an attached picture at `(width,
    /// height)`: encoded, sampled from the posterior as diffusers draws it,
    /// normalised, and laid out as the transformer's tokens.
    fn latent_from_picture(
        &self,
        bytes: &[u8],
        width: usize,
        height: usize,
        noise: &mut Noise,
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>> {
        let sample = |mean: Feature, logvar: Feature, noise: &mut Noise| -> Vec<f32> {
            let mut z = mean.data;
            for ((v, lv), n) in z
                .iter_mut()
                .zip(&logvar.data)
                .zip(noise.normals(logvar.data.len()))
            {
                *v += (0.5 * lv.clamp(-30.0, 20.0)).exp() * n;
            }
            z
        };
        match &self.model {
            Model::QwenImage { vae, .. } => {
                let rgb = codec::decode_to_feature(bytes, width, height)
                    .context("reading the attached picture")?;
                let (mean, logvar) = vae
                    .encode_unless(&rgb, Some(cancel))
                    .context("encoding the attached picture")?;
                let mut z = sample(mean, logvar, noise);
                normalize_latent(&mut z);
                Ok(pack_latent(
                    &z,
                    height / SPATIAL_COMPRESSION,
                    width / SPATIAL_COMPRESSION,
                ))
            }
            Model::QwenImage21 { vae, .. } => {
                let rgba = codec::decode_to_rgba_feature(bytes, width, height)
                    .context("reading the attached picture")?;
                let (mean, logvar) = vae
                    .encode_unless(&rgba, Some(cancel))
                    .context("encoding the attached picture")?;
                let mut z = sample(mean, logvar, noise);
                normalize_latent21(&mut z);
                Ok(z)
            }
            Model::Flux2Klein { vae, .. } | Model::MossImage { vae, .. } => {
                let rgb = codec::decode_to_feature(bytes, width, height)
                    .context("reading the attached picture")?;
                let (mean, logvar) = vae
                    .encode_unless(&rgb, Some(cancel))
                    .context("encoding the attached picture")?;
                let z = sample(mean, logvar, noise);
                let (h8, w8) = (
                    height / vae_flux2::SPATIAL_COMPRESSION,
                    width / vae_flux2::SPATIAL_COMPRESSION,
                );
                let mut tokens = pack_patches(&z, h8, w8, vae_flux2::Z_DIM);
                normalize_flux2(&mut tokens, vae);
                Ok(tokens)
            }
            Model::MiniMaxH3Image { .. } => bail!(
                "{} draws from text alone: its VAE is published without the encoder an \
                 attached picture would need",
                self.variant.architecture()
            ),
        }
    }

    /// The picture a finished latent decodes to: RGB for Qwen-Image, FLUX.2
    /// and MOSS-Image, RGBA for Qwen-Image 2.1, in `[-1, 1]`.
    fn picture_from_latent(
        &self,
        latents: &[f32],
        width: usize,
        height: usize,
        cancel: &AtomicBool,
    ) -> Result<Feature> {
        match &self.model {
            Model::QwenImage { vae, .. } => {
                let (h8, w8) = (height / SPATIAL_COMPRESSION, width / SPATIAL_COMPRESSION);
                let mut z = unpack_latent(latents, h8, w8);
                denormalize_latent(&mut z);
                vae.decode_unless(&Feature::new(h8, w8, Z_DIM, z), Some(cancel))
            }
            Model::QwenImage21 { transformer, vae } => {
                // The step's device scratch goes before the VAE takes the
                // card.
                transformer.release_pass_scratch();
                let (h16, w16) = (
                    height / vae21::SPATIAL_COMPRESSION,
                    width / vae21::SPATIAL_COMPRESSION,
                );
                let mut z = latents.to_vec();
                denormalize_latent21(&mut z);
                vae.decode_unless(&Feature::new(h16, w16, vae21::Z_DIM, z), Some(cancel))
            }
            Model::Flux2Klein { vae, .. } | Model::MossImage { vae, .. } => {
                if let Model::Flux2Klein { transformer, .. } = &self.model {
                    transformer.release_pass_scratch();
                }
                let (h8, w8) = (
                    height / vae_flux2::SPATIAL_COMPRESSION,
                    width / vae_flux2::SPATIAL_COMPRESSION,
                );
                let mut tokens = latents.to_vec();
                denormalize_flux2(&mut tokens, vae);
                let z = unpack_patches(&tokens, h8, w8, vae_flux2::Z_DIM);
                vae.decode_unless(&Feature::new(h8, w8, vae_flux2::Z_DIM, z), Some(cancel))
            }
            Model::MiniMaxH3Image { vae, .. } => {
                let (h16, w16) = (
                    height / vae_h3::SPATIAL_COMPRESSION,
                    width / vae_h3::SPATIAL_COMPRESSION,
                );
                let mut z = unpack_patches(latents, h16, w16, vae_h3::Z_DIM);
                vae_h3::denormalize(&mut z);
                vae.decode_unless(&Feature::new(h16, w16, vae_h3::Z_DIM, z), Some(cancel))
            }
        }
    }

    /// Runs one request to a finished picture, reporting after every step
    /// and stopping early (with an error) once `cancel` is set.
    pub fn generate(
        &self,
        request: &ImageRequest,
        progress: &mut dyn FnMut(Progress),
        cancel: &AtomicBool,
    ) -> Result<GeneratedImage> {
        let _turn = self
            .busy
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let started = Instant::now();
        let unit = self.size_unit();
        ensure!(
            request.width > 0 && request.height > 0,
            "image size must be at least 1x1 (got {}x{})",
            request.width,
            request.height
        );
        // Requests arrive capped (`Variant::capped_size`); one that is not
        // would be hours past what the model was made to draw.
        ensure!(
            request.width * request.height <= self.variant.max_generation_area(),
            "{}x{} is larger than {} draws ({} pixels at most)",
            request.width,
            request.height,
            self.variant.architecture(),
            self.variant.max_generation_area()
        );
        ensure!(request.steps > 0, "steps must be at least 1");
        ensure!(!request.prompt.trim().is_empty(), "the prompt is empty");
        ensure!(
            request.init.is_none() || self.variant != Variant::MiniMaxH3Image,
            "{} draws from text alone: its VAE is published without the encoder an attached \
             picture would need",
            self.variant.architecture()
        );
        if let Some(init) = &request.init {
            ensure!(
                !init.pictures.is_empty(),
                "no attached picture to start from"
            );
            ensure!(
                init.pictures.len() <= self.max_pictures(),
                "{}",
                too_many_pictures(init.pictures.len(), self.max_pictures())
            );
        }
        // One token per 16 pixels along each side for all but MiniMax-H3-
        // Image: 2x2 eight-pixel cells packed, or one sixteen-pixel cell.
        // Its tokens are 2x2 sixteen-pixel cells, 32 pixels.
        // A side that is not a multiple of the unit is drawn rounded up and
        // cropped back after the VAE; a request below the variant's
        // smallest good area is drawn on a larger canvas and scaled back
        // down.
        let (width, height) = self
            .variant
            .generation_canvas(request.width, request.height);
        let cell = self.variant.token_pixels();
        let grid = (height / cell, width / cell);
        let n_tokens = grid.0 * grid.1;
        // The rate model counts sixteen-pixel cells whatever a token covers.
        let rate_tokens = (height / 16) * (width / 16);
        let seed = request.seed.unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0)
        });

        let mut timings = Timings::default();
        // The wait, before any of it is spent: a step-0 progress event
        // carrying the per-step estimate from the last measured rate, so a
        // console can show "about 40 minutes" the moment the prompt is sent
        // rather than after the first step (which at 1024 pixels is itself
        // minutes away). `steps` here is the requested count; image-to-image
        // trims it below, and the real events from the loop take over.
        // An edit's picture tokens attend to the reference's as well, and
        // its encode runs the reference through the vision tower, the VAE
        // and every block before the first step.
        let passes_per_step = if request.cfg_scale > 1.0 { 2.0 } else { 1.0 };
        let reference_tokens = self.reference_tokens(request);
        let keys = rate_tokens + reference_tokens;
        if let Some(rate) = self.rate_model() {
            progress(Progress {
                step: 0,
                steps: request.steps,
                // A reused step costs next to nothing: the share that runs.
                seconds_per_step: rate.seconds_per_step_over(rate_tokens, keys, passes_per_step)
                    * rate.step_share(),
                pending_seconds: if reference_tokens > 0 {
                    rate.edit_encode(reference_tokens, passes_per_step)
                } else {
                    rate.encode
                },
            });
        }
        // Whatever a previous, cancelled pass left behind is not this
        // picture's.
        let _ = self.take_stages();
        // Attached pictures under Qwen-Image 2.1 with its vision tower are
        // edited: read once here, placed in both prompts' prefixes, and the
        // picture drawn from noise over the whole schedule.
        let references = match (&request.init, self.edits()) {
            (Some(init), true) => init
                .pictures
                .iter()
                .enumerate()
                .map(|(i, bytes)| {
                    self.prepare_reference(bytes, request.width, request.height, cancel)
                        .with_context(|| format!("attached picture {}", i + 1))
                })
                .collect::<Result<Vec<_>>>()?,
            _ => Vec::new(),
        };
        let condition = |prompt: &str| -> Result<Condition> {
            if references.is_empty() {
                self.condition(prompt, cancel)
            } else {
                self.condition_edit(prompt, &references, cancel)
            }
        };
        let positive = condition(&request.prompt)?;
        let guided = request.cfg_scale > 1.0;
        let negative = if guided {
            let text = request
                .negative_prompt
                .clone()
                .unwrap_or_else(|| self.defaults().negative_prompt);
            // An empty negative prompt still encodes to something: the
            // template frames it. Each model's own blank is used for it (and
            // for the other model's), so a blank stays a blank rather than
            // an error.
            let text = if text.trim().is_empty() {
                self.variant.blank_negative().to_string()
            } else {
                text
            };
            Some(condition(&text)?)
        } else {
            None
        };
        // Qwen-Image 2.1's prompt pass is encoding, not a step: out of the
        // steps' account.
        let _ = self.take_stages();
        if cancelled(Some(cancel)) {
            bail!("cancelled");
        }

        let sigmas = if self.variant == Variant::Flux2Klein {
            scheduler::flux2_sigmas(request.steps, n_tokens)
        } else if self.variant == Variant::MossImage {
            scheduler::moss_sigmas(request.steps)
        } else if self.variant == Variant::MiniMaxH3Image {
            scheduler::minimax_h3_sigmas(request.steps)
        } else if self.turbo {
            scheduler::resample(&scheduler::QWEN_IMAGE_21_TURBO, request.steps)
        } else {
            scheduler::sigmas(&ScheduleConfig::QWEN_IMAGE, request.steps, n_tokens)
        };
        // The steps the schedule holds: MOSS-Image's snapping can merge
        // levels, leaving fewer than were asked for.
        let steps = sigmas.len() - 1;
        let mut noise = Noise::seeded(seed);
        let token_width = self.transformer_config().in_channels;
        let mut latents = noise.normals(n_tokens * token_width);
        let mut first_step = 0;
        if let Some(init) = request.init.as_ref().filter(|_| references.is_empty()) {
            let clean =
                self.latent_from_picture(init.first(), width, height, &mut noise, cancel)?;
            first_step = scheduler::first_step_for_strength(steps, init.strength);
            if first_step >= steps {
                // Strength 0: nothing to run; the picture comes straight back
                // through the VAE.
                latents = clean;
            } else {
                latents = scheduler::scale_noise(&clean, &latents, sigmas[first_step]);
            }
        }

        let steps_to_run = steps - first_step;
        timings.encode = started.elapsed();
        let loop_started = Instant::now();
        // Steps that may reuse the last pass's residual (task 4): the
        // guided velocity is the cached function, so a reused step skips
        // both passes.
        let mut cache = stepcache::StepCache::new(stepcache::configured(), steps_to_run);
        for (done, i) in (first_step..steps).enumerate() {
            if cancelled(Some(cancel)) {
                bail!("cancelled");
            }
            let (sigma, sigma_next) = (sigmas[i], sigmas[i + 1]);
            let reused = cache.as_mut().and_then(|c| c.reuse(done, &latents));
            let velocity = match reused {
                Some(velocity) => velocity,
                None => {
                    let (velocity, unguided) = match &negative {
                        Some(negative) if self.passes_overlap() => std::thread::scope(|scope| {
                            let unguided = scope.spawn(|| {
                                self.velocity(
                                    &latents, grid, negative, sigma, sigma_next, true, cancel,
                                )
                            });
                            let velocity = self.velocity(
                                &latents, grid, &positive, sigma, sigma_next, false, cancel,
                            );
                            let unguided = unguided
                                .join()
                                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                            (velocity, Some(unguided))
                        }),
                        Some(negative) => {
                            let velocity = self.velocity(
                                &latents, grid, &positive, sigma, sigma_next, false, cancel,
                            );
                            let unguided = velocity.is_ok().then(|| {
                                self.velocity(
                                    &latents, grid, negative, sigma, sigma_next, true, cancel,
                                )
                            });
                            (velocity, unguided)
                        }
                        None => (
                            self.velocity(
                                &latents, grid, &positive, sigma, sigma_next, false, cancel,
                            ),
                            None,
                        ),
                    };
                    let mut velocity = velocity?;
                    if let Some(unguided) = unguided {
                        self.guide(&mut velocity, &unguided?, request.cfg_scale, token_width);
                    }
                    if let Some(cache) = cache.as_mut() {
                        cache.record(done, &latents, &velocity);
                    }
                    velocity
                }
            };
            scheduler::euler_step(&mut latents, &velocity, sigma, sigma_next);
            progress(Progress {
                step: done + 1,
                steps: steps_to_run,
                seconds_per_step: loop_started.elapsed().as_secs_f64() / (done + 1) as f64,
                pending_seconds: 0.0,
            });
        }

        timings.denoise = loop_started.elapsed();
        let skipped = cache.as_ref().map_or(0, |c| c.skipped);
        if skipped > 0 {
            log::info!(
                "orangu-server: [image] step cache: {skipped} of {steps_to_run} step(s) reused \
                 the last pass"
            );
        }
        timings.stages = self.take_stages();
        // The measured rates, for the next picture's estimate — the
        // denoising loop split into attention and the rest by the stage
        // account, the decode per pixel, the encode as it was.
        // Only from a picture big enough to be compute-bound: a 16-pixel
        // warmup is one token, whose pass is a read of every weight — a
        // per-token cost 200× the real one, which once extrapolated to a
        // 256-pixel picture as an hour and a half.
        if steps_to_run > 0
            && timings.denoise.as_secs_f64() > 0.0
            && rate_tokens >= RATE_MODEL_MIN_TOKENS
        {
            let passed = steps_to_run - skipped;
            let token_passes = (rate_tokens * passed.max(1)) as f64 * passes_per_step;
            let attention = timings.stages.attention.as_secs_f64();
            let linear = (timings.denoise.as_secs_f64() - attention).max(0.0);
            let mut rate = self
                .rate
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let previous = *rate;
            // An edit's encode is its own figure: the text-to-image one
            // stays what the last plain picture measured.
            let edited = (!references.is_empty())
                .then(|| references.iter().map(|r| r.rows * r.cols).sum::<usize>());
            let encode = timings.encode.as_secs_f64();
            *rate = Some(RateModel {
                linear_per_token_pass: linear / token_passes,
                attention_per_token_pass: attention / token_passes,
                attention_tokens: (rate_tokens + edited.unwrap_or(0)) as f64,
                decode_per_pixel: timings.decode.as_secs_f64() / (width * height) as f64,
                encode: match (edited, previous) {
                    (Some(_), Some(p)) => p.encode,
                    _ => encode,
                },
                edit_encode_per_token: match edited {
                    Some(tokens) if tokens > 0 => Some(encode / tokens as f64),
                    _ => previous.and_then(|p| p.edit_encode_per_token),
                },
                run_share: match cache.as_ref() {
                    Some(_) => passed as f64 / steps_to_run as f64,
                    None => previous.map_or(RUN_SHARE_SEED, |p| p.run_share),
                },
            });
        }

        let decode_started = Instant::now();
        let _ = vae::take_conv_clock();
        let mut picture = self
            .picture_from_latent(&latents, width, height, cancel)
            .context("decoding the picture")?;
        picture = fit_to_request(picture, request.width, request.height, unit)?;
        let vae_done = decode_started.elapsed();
        let convs = vae::take_conv_clock();
        let bytes = codec::encode(
            &picture,
            request.format,
            Some(&codec::PictureMetadata {
                seed,
                steps: steps_to_run,
                width: request.width,
                height: request.height,
            }),
        )?;
        timings.decode = decode_started.elapsed();
        log::info!(
            "orangu-server: [image] decode {:.1}s: convolutions {:.1}s (im2col {:.1}s over \
             {:.1} GB of bands, matmul {:.1}s for {:.0} G multiply-adds, bias and copy {:.1}s), \
             rest of the VAE {:.1}s, {} {:.1}s",
            timings.decode.as_secs_f64(),
            convs.total().as_secs_f64(),
            convs.im2col.as_secs_f64(),
            convs.band_bytes as f64 / 1e9,
            convs.matmul.as_secs_f64(),
            convs.macs as f64 / 1e9,
            convs.rest.as_secs_f64(),
            vae_done.saturating_sub(convs.total()).as_secs_f64(),
            request.format.extension(),
            (timings.decode - vae_done).as_secs_f64(),
        );
        log::info!(
            "orangu-server: [image] {}x{}{} in {:.1}s: encode {:.1}s, {} step(s) {:.1}s \
             ({:.1}s each), decode {:.1}s",
            request.width,
            request.height,
            match (
                (width, height) != (request.width, request.height),
                request.capped_from
            ) {
                (true, Some((w, h))) => format!(" (asked for {w}x{h}, drawn at {width}x{height})"),
                (true, None) => format!(" (drawn at {width}x{height})"),
                (false, Some((w, h))) => format!(" (asked for {w}x{h})"),
                (false, None) => String::new(),
            },
            started.elapsed().as_secs_f64(),
            timings.encode.as_secs_f64(),
            steps_to_run,
            timings.denoise.as_secs_f64(),
            timings.denoise.as_secs_f64() / steps_to_run.max(1) as f64,
            timings.decode.as_secs_f64(),
        );
        let st = &timings.stages;
        let pct =
            |d: std::time::Duration| 100.0 * d.as_secs_f64() / st.total().as_secs_f64().max(1e-9);
        log::info!(
            "orangu-server: [image] {} transformer pass(es): modulation {:.0}%, qkv {:.0}%, \
             attention {:.0}%, out {:.0}%, mlp {:.0}%, other {:.0}%, lora {:.0}%",
            st.passes,
            pct(st.modulation),
            pct(st.qkv),
            pct(st.attention),
            pct(st.out),
            pct(st.mlp),
            pct(st.other),
            pct(st.lora),
        );
        if !st.lane_busy.is_zero() {
            log::info!(
                "orangu-server: [image] overlap: the device lane ran heads {:.1}s and tails \
                 {:.1}s (output projection {:.1}s, feed-forward {:.1}s, its own host work \
                 {:.1}s) and waited \
                 {:.1}s on the attention ({:.1}s of it the first chunks'); the host waited \
                 {:.1}s on the last tails",
                st.lane_heads.as_secs_f64(),
                st.lane_busy.saturating_sub(st.lane_heads).as_secs_f64(),
                st.lane_out.as_secs_f64(),
                st.lane_mlp.as_secs_f64(),
                st.lane_busy
                    .saturating_sub(st.lane_heads + st.lane_out + st.lane_mlp)
                    .as_secs_f64(),
                st.lane_idle.as_secs_f64(),
                st.first_chunk.as_secs_f64(),
                st.mlp.as_secs_f64(),
            );
        }
        Ok(GeneratedImage {
            bytes,
            format: request.format,
            width: request.width,
            height: request.height,
            capped_from: request.capped_from,
            seed,
            steps: steps_to_run,
            elapsed: started.elapsed(),
            timings,
        })
    }
}

/// What the client is told when a picture's generation panicked: the
/// captured panic, unless the GPU device was lost — a loss unwinds the
/// picture as a panic too (often `wgpu`'s own, inside `Device::poll`), and
/// then the client is told the server is restarting, never shown the panic.
fn panicked_message() -> String {
    if crate::device_lost::is_lost() {
        return crate::device_lost::CLIENT_MESSAGE.to_string();
    }
    crate::panic_capture::take_last_panic_detail()
        .unwrap_or_else(|| "image generation panicked".to_string())
}

/// What a background generation reports, in order: progress after every
/// step, then exactly one of `Done` or `Error`.
#[derive(Debug)]
pub enum ImageEvent {
    Progress(Progress),
    /// Boxed: the picture carries its bytes and its timings, and every
    /// progress event would otherwise be sized for them.
    Done(Box<GeneratedImage>),
    Error(String),
}

/// Set once the server is shutting down: every picture in flight stops at
/// its next block or VAE layer — seconds — rather than at its next step,
/// which at 1024 px is minutes the exit would otherwise wait for (the
/// runtime joins the blocking thread a picture runs on).
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

/// Tells every running and future picture to stop.
pub fn request_shutdown() {
    SHUTDOWN.store(true, Ordering::Relaxed);
}

/// Whether the request's own flag, or the server's, says stop.
pub fn cancelled(cancel: Option<&AtomicBool>) -> bool {
    SHUTDOWN.load(Ordering::Relaxed) || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Stops a background generation when dropped — held by whoever is reading
/// its events, so a client that disconnects mid-picture stops the work at
/// the next step rather than running the remaining minutes for nobody.
pub struct CancelOnDrop(Arc<AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

impl Pipeline {
    /// Runs `request` on a blocking thread, streaming [`ImageEvent`]s back.
    /// Both HTTP endpoints and the web console read the same channel.
    pub fn spawn(
        self: &Arc<Self>,
        request: ImageRequest,
    ) -> (tokio::sync::mpsc::Receiver<ImageEvent>, CancelOnDrop) {
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        let cancel = Arc::new(AtomicBool::new(false));
        let pipeline = self.clone();
        let flag = cancel.clone();
        tokio::task::spawn_blocking(move || {
            let progress_tx = tx.clone();
            let mut progress = |p: Progress| {
                // A full channel means the reader is slower than the steps;
                // dropping a progress frame is fine, the next one supersedes it.
                let _ = progress_tx.try_send(ImageEvent::Progress(p));
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pipeline.generate(&request, &mut progress, &flag)
            }));
            let event = match result {
                Ok(Ok(image)) => ImageEvent::Done(Box::new(image)),
                Ok(Err(err)) => ImageEvent::Error(format!("{err:#}")),
                Err(_) => ImageEvent::Error(panicked_message()),
            };
            let _ = tx.blocking_send(event);
        });
        (rx, CancelOnDrop(cancel))
    }
}

/// Classifier-free guidance with Qwen-Image's norm rescale: the guided
/// velocity `neg + scale * (pos - neg)` is scaled back, per token, to the
/// length of the positive prediction.
fn guide(positive: &mut [f32], negative: &[f32], scale: f32, token_width: usize) {
    for (pos, neg) in positive
        .chunks_mut(token_width)
        .zip(negative.chunks(token_width))
    {
        let cond_norm = pos.iter().map(|v| v * v).sum::<f32>().sqrt();
        for (p, n) in pos.iter_mut().zip(neg) {
            *p = n + scale * (*p - n);
        }
        let noise_norm = pos.iter().map(|v| v * v).sum::<f32>().sqrt();
        if noise_norm > 0.0 {
            let k = cond_norm / noise_norm;
            for p in pos.iter_mut() {
                *p *= k;
            }
        }
    }
}

/// `(z - mean) / std`, per channel, on a channel-last latent.
fn normalize_latent(z: &mut [f32]) {
    for px in z.chunks_mut(Z_DIM) {
        for ((v, m), s) in px.iter_mut().zip(&LATENTS_MEAN).zip(&LATENTS_STD) {
            *v = (*v - m) / s;
        }
    }
}

fn denormalize_latent(z: &mut [f32]) {
    for px in z.chunks_mut(Z_DIM) {
        for ((v, m), s) in px.iter_mut().zip(&LATENTS_MEAN).zip(&LATENTS_STD) {
            *v = *v * s + m;
        }
    }
}

/// [`normalize_latent`] for Qwen-Image 2.1's 64 channels.
fn normalize_latent21(z: &mut [f32]) {
    for px in z.chunks_mut(vae21::Z_DIM) {
        for ((v, m), s) in px
            .iter_mut()
            .zip(&vae21::LATENTS_MEAN)
            .zip(&vae21::LATENTS_STD)
        {
            *v = (*v - m) / s;
        }
    }
}

fn denormalize_latent21(z: &mut [f32]) {
    for px in z.chunks_mut(vae21::Z_DIM) {
        for ((v, m), s) in px
            .iter_mut()
            .zip(&vae21::LATENTS_MEAN)
            .zip(&vae21::LATENTS_STD)
        {
            *v = *v * s + m;
        }
    }
}

/// FLUX.2's latent normalisation, on patchified tokens: `(z - mean) / std`
/// per channel by the VAE's batch statistics.
fn normalize_flux2(tokens: &mut [f32], vae: &Flux2Vae) {
    for row in tokens.chunks_mut(vae_flux2::PATCHED) {
        for ((v, m), s) in row.iter_mut().zip(&vae.bn_mean).zip(&vae.bn_std) {
            *v = (*v - m) / s;
        }
    }
}

fn denormalize_flux2(tokens: &mut [f32], vae: &Flux2Vae) {
    for row in tokens.chunks_mut(vae_flux2::PATCHED) {
        for ((v, m), s) in row.iter_mut().zip(&vae.bn_mean).zip(&vae.bn_std) {
            *v = *v * s + m;
        }
    }
}

/// diffusers' `_pack_latents`: a channel-last `[h8 * w8, 16]` latent into
/// `[(h8/2) * (w8/2), 64]` tokens, each a 2x2 patch with features ordered
/// `(channel, dy, dx)`.
pub fn pack_latent(z: &[f32], h8: usize, w8: usize) -> Vec<f32> {
    pack_patches(z, h8, w8, Z_DIM)
}

/// The inverse of [`pack_latent`].
pub fn unpack_latent(tokens: &[f32], h8: usize, w8: usize) -> Vec<f32> {
    unpack_patches(tokens, h8, w8, Z_DIM)
}

/// A channel-last `[h8 * w8, channels]` latent as `[(h8/2) * (w8/2),
/// 4 * channels]` tokens, each a 2x2 patch with features ordered
/// `(channel, dy, dx)` — Qwen-Image's `_pack_latents`, and FLUX.2's
/// `_patchify_latents` followed by `_pack_latents`.
pub fn pack_patches(z: &[f32], h8: usize, w8: usize, channels: usize) -> Vec<f32> {
    debug_assert_eq!(z.len(), h8 * w8 * channels);
    let (rows, cols) = (h8 / 2, w8 / 2);
    let width = channels * 4;
    let mut out = vec![0.0f32; rows * cols * width];
    for r in 0..rows {
        for q in 0..cols {
            let token = &mut out[(r * cols + q) * width..(r * cols + q + 1) * width];
            for c in 0..channels {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = (2 * r + dy) * w8 + (2 * q + dx);
                        token[c * 4 + dy * 2 + dx] = z[px * channels + c];
                    }
                }
            }
        }
    }
    out
}

/// The inverse of [`pack_patches`].
pub fn unpack_patches(tokens: &[f32], h8: usize, w8: usize, channels: usize) -> Vec<f32> {
    let (rows, cols) = (h8 / 2, w8 / 2);
    let width = channels * 4;
    debug_assert_eq!(tokens.len(), rows * cols * width);
    let mut z = vec![0.0f32; h8 * w8 * channels];
    for r in 0..rows {
        for q in 0..cols {
            let token = &tokens[(r * cols + q) * width..(r * cols + q + 1) * width];
            for c in 0..channels {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let px = (2 * r + dy) * w8 + (2 * q + dx);
                        z[px * channels + c] = token[c * 4 + dy * 2 + dx];
                    }
                }
            }
        }
    }
    z
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edit_tags_its_pictures_in_order() {
        assert_eq!(
            edit_picture_tags(1),
            "<image1><|vision_start|><|image_pad|><|vision_end|>"
        );
        let two = edit_picture_tags(2);
        assert_eq!(two.matches("<|image_pad|>").count(), 2);
        assert!(two.find("<image1>").unwrap() < two.find("<image2>").unwrap());
        assert!(edit_picture_tags(0).is_empty());
    }

    #[test]
    fn the_pictures_a_request_may_carry_follow_the_model() {
        assert_eq!(max_pictures(Variant::QwenImage21, true), usize::MAX);
        assert_eq!(max_pictures(Variant::QwenImage21, false), 1);
        assert_eq!(max_pictures(Variant::QwenImage, false), 1);
        assert_eq!(max_pictures(Variant::Flux2Klein, false), 1);
        assert_eq!(max_pictures(Variant::MossImage, false), 1);
        assert_eq!(max_pictures(Variant::MiniMaxH3Image, false), 0);
        assert!(too_many_pictures(2, 1).contains("starts from one"));
        assert!(too_many_pictures(1, 0).contains("text alone"));
    }

    #[test]
    fn a_small_minimax_h3_request_is_drawn_on_a_larger_canvas() {
        let h3 = Variant::MiniMaxH3Image;
        assert_eq!(h3.generation_canvas(256, 256), (512, 512));
        assert_eq!(h3.generation_canvas(512, 512), (512, 512));
        assert_eq!(h3.generation_canvas(1024, 768), (1024, 768));
        let (w, h) = h3.generation_canvas(384, 192);
        assert_eq!((w, h), (736, 384));
        assert_eq!(Variant::QwenImage.generation_canvas(256, 256), (256, 256));
        // Below the floor and off the unit: the floor's canvas, rounded up.
        assert_eq!(h3.generation_canvas(200, 100), (736, 384));
    }

    const VARIANTS: [Variant; 5] = [
        Variant::QwenImage,
        Variant::QwenImage21,
        Variant::Flux2Klein,
        Variant::MossImage,
        Variant::MiniMaxH3Image,
    ];

    /// A side off the model's unit is drawn rounded up to it: 1080 is
    /// 1088 on a 16-pixel model and 1088 on a 32-pixel one too; 768 and
    /// 1920 are already on both.
    #[test]
    fn a_size_off_the_unit_is_drawn_rounded_up() {
        assert_eq!(Variant::Flux2Klein.size_unit(), 16);
        assert_eq!(Variant::QwenImage21.size_unit(), 32);
        assert_eq!(
            Variant::Flux2Klein.generation_canvas(1920, 1080),
            (1920, 1088)
        );
        assert_eq!(
            Variant::QwenImage21.generation_canvas(1920, 1080),
            (1920, 1088)
        );
        assert_eq!(
            Variant::QwenImage21.generation_canvas(1000, 750),
            (1024, 768)
        );
        assert_eq!(Variant::MossImage.generation_canvas(1000, 750), (1008, 752));
        assert_eq!(Variant::QwenImage.generation_canvas(1024, 768), (1024, 768));
        assert_eq!(Variant::QwenImage21.generation_canvas(17, 1), (32, 32));
        for variant in VARIANTS {
            let unit = variant.size_unit();
            for (w, h) in [(1920, 1080), (1366, 768), (1000, 1000), (3840, 2160)] {
                let (cw, ch) = variant.generation_canvas(w, h);
                assert!(cw >= w && ch >= h, "{variant:?} {w}x{h} -> {cw}x{ch}");
                assert!(cw.is_multiple_of(unit) && ch.is_multiple_of(unit));
            }
        }
    }

    /// The standard sizes the issue asks for, on every model: at or under
    /// the model's largest area they come back as asked; past it, at the
    /// same proportions inside that area, on the unit.
    #[test]
    fn a_size_past_the_largest_area_is_capped_to_it() {
        for variant in VARIANTS {
            assert_eq!(variant.capped_size(1024, 768), (1024, 768), "{variant:?}");
            assert_eq!(variant.capped_size(1, 1), (1, 1));
        }
        // 1920x1080 is 2.07 megapixels: past Qwen-Image 2512's 1328².
        assert_eq!(Variant::QwenImage.capped_size(1920, 1080), (1760, 992));
        assert_eq!(Variant::QwenImage21.capped_size(1920, 1080), (1920, 1080));
        assert_eq!(Variant::Flux2Klein.capped_size(1920, 1080), (1920, 1080));
        // 3840x2160 is 8.3 megapixels: 2.1, [klein] and MOSS-Image draw
        // 4, MiniMax-H3-Image 16.
        assert_eq!(Variant::QwenImage21.capped_size(3840, 2160), (2720, 1536));
        assert_eq!(Variant::Flux2Klein.capped_size(3840, 2160), (2720, 1536));
        assert_eq!(Variant::MossImage.capped_size(3840, 2160), (2720, 1536));
        assert_eq!(
            Variant::MiniMaxH3Image.capped_size(3840, 2160),
            (3840, 2160)
        );
        assert_eq!(
            Variant::MiniMaxH3Image.capped_size(8192, 8192),
            (4096, 4096)
        );
        // A square exactly at the area is not shrunk by a rounding error.
        assert_eq!(Variant::QwenImage21.capped_size(4096, 4096), (2048, 2048));
        assert_eq!(Variant::QwenImage.capped_size(2656, 2656), (1328, 1328));
        for variant in VARIANTS {
            let unit = variant.size_unit();
            for (w, h) in [(3840, 2160), (2160, 3840), (16384, 16), (5000, 5000)] {
                let (cw, ch) = variant.capped_size(w, h);
                assert!(
                    cw * ch <= variant.max_generation_area(),
                    "{variant:?} {w}x{h} -> {cw}x{ch}"
                );
                if (cw, ch) == (w, h) {
                    continue;
                }
                assert!(cw.is_multiple_of(unit) && ch.is_multiple_of(unit));
                assert!(cw >= unit && ch >= unit);
                // The proportions stay within a unit's rounding.
                let asked = w as f64 / h as f64;
                let got = cw as f64 / ch as f64;
                assert!(
                    (got / asked - 1.0).abs() < 0.05 || ch == unit || cw == unit,
                    "{variant:?} {w}x{h} -> {cw}x{ch}"
                );
                // A capped size is drawn as it is: on the unit already.
                assert_eq!(variant.generation_canvas(cw, ch), (cw, ch));
            }
        }
    }

    fn numbered(width: usize, height: usize) -> Feature {
        // Each pixel's first channel is its index, so a crop shows where it
        // was taken from.
        let mut data = Vec::with_capacity(width * height * 3);
        for i in 0..width * height {
            data.extend([i as f32, 0.0, 0.0]);
        }
        Feature::new(height, width, 3, data)
    }

    /// 1920x1080 drawn at 1920x1088 loses four rows top and bottom: the
    /// pixels are the canvas's own, none resampled.
    #[test]
    fn a_rounded_canvas_is_cropped_to_the_middle() {
        let canvas = numbered(1920, 1088);
        let picture = fit_to_request(canvas, 1920, 1080, 16).unwrap();
        assert_eq!((picture.width, picture.height), (1920, 1080));
        assert_eq!(picture.data[0], (4 * 1920) as f32);
        let last = (1920 * 1080 - 1) * 3;
        assert_eq!(picture.data[last], (1083 * 1920 + 1919) as f32);

        // Both sides off the unit: 1000x750 on 32 is drawn at 1024x768.
        let canvas = numbered(1024, 768);
        let picture = fit_to_request(canvas, 1000, 750, 32).unwrap();
        assert_eq!((picture.width, picture.height), (1000, 750));
        assert_eq!(picture.data[0], (9 * 1024 + 12) as f32);

        // A canvas already the request's size is returned as it is.
        let canvas = numbered(64, 32);
        let picture = fit_to_request(canvas.clone(), 64, 32, 16).unwrap();
        assert_eq!(picture.data, canvas.data);
    }

    /// The `min_generation_area` canvas is scaled down to cover the
    /// request and then cropped, so its proportions are kept.
    #[test]
    fn a_floor_canvas_is_scaled_down_then_cropped() {
        let h3 = Variant::MiniMaxH3Image;
        let (w, h) = h3.generation_canvas(200, 100);
        let canvas = Feature::new(h, w, 3, vec![0.25; w * h * 3]);
        let picture = fit_to_request(canvas, 200, 100, h3.size_unit()).unwrap();
        assert_eq!((picture.width, picture.height), (200, 100));
        assert!(picture.data.iter().all(|v| (v - 0.25).abs() < 1e-3));
    }

    /// The rate model scales attention with the token count and the rest
    /// linearly: a step at four times the tokens of the measurement costs
    /// four times the linears and sixteen times the attention, and the
    /// whole picture adds the encode and a per-pixel decode.
    /// A picture unwound by a lost device tells the client the server is
    /// restarting, not the panic that carried the loss.
    #[test]
    fn a_lost_device_is_reported_without_the_panic() {
        crate::device_lost::reset_for_test();
        let _ = std::panic::catch_unwind(|| {
            crate::device_lost::fail("a test", "Parent device is lost");
        });
        assert_eq!(
            super::panicked_message(),
            crate::device_lost::CLIENT_MESSAGE
        );
        crate::device_lost::reset_for_test();
        assert_ne!(
            super::panicked_message(),
            crate::device_lost::CLIENT_MESSAGE
        );
    }

    #[test]
    fn the_rate_model_grows_attention_with_the_token_count() {
        let m = RateModel {
            linear_per_token_pass: 0.02,
            attention_per_token_pass: 0.004,
            attention_tokens: 1024.0,
            decode_per_pixel: 30e-6,
            encode: 2.0,
            edit_encode_per_token: None,
            run_share: 1.0,
        };
        let at_1024 = m.seconds_per_step(1024, 1.0);
        assert!((at_1024 - 1024.0 * 0.024).abs() < 1e-9);
        let at_4096 = m.seconds_per_step(4096, 1.0);
        assert!((at_4096 - 4096.0 * (0.02 + 0.016)).abs() < 1e-6);
        assert!(at_4096 > 4.0 * at_1024);
        // Guidance doubles the passes, and the picture adds encode and decode.
        let picture = m.seconds_for(1024, 1024, 8, 2.0);
        assert!((picture - (2.0 + 8.0 * 2.0 * at_4096 + 30e-6 * 1024.0 * 1024.0)).abs() < 1e-3);
        // Seeded from a calibration alone, the shape is the same.
        let seeded = RateModel::from_calibration(40.0);
        assert!((seeded.linear_per_token_pass - 0.025).abs() < 1e-9);
        assert!(seeded.seconds_per_step(256, 1.0) > 256.0 * 0.025);
        // An edit's picture tokens read the reference too: attention over
        // twice the keys, the linears unchanged.
        let edit = m.seconds_per_step_over(4096, 8192, 1.0);
        assert!((edit - 4096.0 * (0.02 + 0.032)).abs() < 1e-6);
        // Its encode: 1.7 passes over the reference until one is measured.
        assert!((m.edit_encode(4096, 1.0) - 1.7 * at_4096).abs() < 1e-6);
        let measured = RateModel {
            edit_encode_per_token: Some(0.025),
            ..m
        };
        assert!((measured.edit_encode(4096, 1.0) - 102.4).abs() < 1e-9);
    }

    #[test]
    fn packing_is_a_bijection_with_the_diffusers_feature_order() {
        let (h8, w8) = (4, 6);
        let z: Vec<f32> = (0..h8 * w8 * Z_DIM).map(|i| i as f32).collect();
        let tokens = pack_latent(&z, h8, w8);
        assert_eq!(tokens.len(), (h8 / 2) * (w8 / 2) * 64);
        // Token (0,0), channel c=1, dy=1, dx=0 — feature c*4 + dy*2 + dx —
        // is pixel (y=1, x=0) channel 1.
        let (c, dy, dx, y, x) = (1, 1, 0, 1, 0);
        assert_eq!(tokens[c * 4 + dy * 2 + dx], z[(y * w8 + x) * Z_DIM + c]);
        // Token (row 1, col 2) of the 2x3 grid sits at pixels (2..4, 4..6).
        let (row, col, cols) = (1, 2, 3);
        let t = &tokens[(row * cols + col) * 64..(row * cols + col + 1) * 64];
        assert_eq!(t[5 * 4 + 3], z[(3 * w8 + 5) * Z_DIM + 5]);
        assert_eq!(unpack_latent(&tokens, h8, w8), z);
    }

    #[test]
    fn guidance_keeps_the_positive_predictions_length() {
        let mut pos = vec![3.0f32, 4.0, 0.0, 0.0];
        let neg = vec![0.0f32, 0.0, 0.0, 0.0];
        guide(&mut pos, &neg, 4.0, 4);
        // 4x the positive, scaled back to length 5: the same vector.
        assert!((pos[0] - 3.0).abs() < 1e-5 && (pos[1] - 4.0).abs() < 1e-5);
        let mut pos = vec![1.0f32, 0.0];
        let neg = vec![0.0f32, 1.0];
        guide(&mut pos, &neg, 2.0, 2);
        // neg + 2 (pos - neg) = (2, -1), length sqrt(5), scaled to 1.
        let len = (pos[0] * pos[0] + pos[1] * pos[1]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!(pos[0] > 0.0 && pos[1] < 0.0);
    }

    #[test]
    fn latent_normalisation_round_trips() {
        let mut z: Vec<f32> = (0..Z_DIM * 2).map(|i| i as f32 * 0.25 - 1.0).collect();
        let original = z.clone();
        normalize_latent(&mut z);
        assert!((z[0] - (original[0] - LATENTS_MEAN[0]) / LATENTS_STD[0]).abs() < 1e-6);
        denormalize_latent(&mut z);
        for (a, b) in z.iter().zip(&original) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    /// One small picture end to end on the CPU: prompt in, PNG out. Slow
    /// (minutes: two transformer passes over 20B parameters at 256 tokens)
    /// and needing three real files, so ignored by default.
    ///
    /// Run with `ORANGU_TEST_QWEN_IMAGE_MODEL=/path/to/qwen-image-2512-Q4_K_M.gguf
    /// cargo test --release --bin orangu-server a_small_picture -- --ignored`
    /// — or a `qwen-image-2.1-*.gguf`, whose companions are its own; the
    /// encoder and VAE are found under `ORANGU_TEST_QWEN_IMAGE_MODELS_DIR`,
    /// or the hub-cache root the model sits in. `ORANGU_TEST_QWEN_IMAGE_STEPS`
    /// and `ORANGU_TEST_QWEN_IMAGE_PROMPT` change the two steps and the
    /// prompt, for a look at a real picture.
    #[test]
    #[ignore]
    fn a_small_picture_is_generated_end_to_end_on_the_cpu() {
        let model = std::env::var("ORANGU_TEST_QWEN_IMAGE_MODEL")
            .expect("set ORANGU_TEST_QWEN_IMAGE_MODEL");
        let model = PathBuf::from(model);
        let models_dir = std::env::var("ORANGU_TEST_QWEN_IMAGE_MODELS_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                // `<models>/models--x--y/snapshots/<commit>/<file>`.
                model
                    .ancestors()
                    .nth(4)
                    .expect("the model sits in a hub-cache layout")
                    .to_path_buf()
            });
        let transformer = LoadedModel::open(&model).expect("transformer");
        let variant =
            Variant::from_architecture(&transformer.config.architecture).expect("a picture model");
        let companions =
            Companions::locate(&models_dir, variant, None, None, None).expect("companions");
        let backend: Arc<dyn Backend> = Arc::new(crate::engine::backend::CpuBackend);
        let encoder_loaded = LoadedModel::open(&companions.text_encoder).expect("encoder");
        let encoder: Arc<dyn ModelForward> = Arc::new(
            crate::engine::arch::llama::LlamaModel::load_with_backend(
                &encoder_loaded,
                backend.clone(),
            )
            .expect("build encoder"),
        );
        let gguf = crate::gguf::GgufFile::open(&companions.text_encoder).expect("encoder gguf");
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf).expect("tokenizer"));
        let pipeline = Pipeline::load(
            &transformer,
            companions,
            encoder,
            EncoderPlacement {
                backend: backend.clone(),
                layer_devices: Vec::new(),
            },
            tokenizer,
            backend,
            ImageDefaults::default(),
            None,
            None,
            true,
            None,
            vae::VaePrecision::default(),
        )
        .expect("pipeline");

        let steps = std::env::var("ORANGU_TEST_QWEN_IMAGE_STEPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);
        let mut steps_seen = 0;
        let image = pipeline
            .generate(
                &ImageRequest {
                    prompt: std::env::var("ORANGU_TEST_QWEN_IMAGE_PROMPT")
                        .unwrap_or_else(|_| "a red circle on a white background".into()),
                    negative_prompt: None,
                    width: 256,
                    height: 256,
                    capped_from: None,
                    steps,
                    cfg_scale: 1.0,
                    seed: Some(1),
                    format: ImageFormat::Png,
                    init: None,
                },
                &mut |p| {
                    steps_seen = p.step;
                    eprintln!(
                        "step {}/{} ({:.1}s per step)",
                        p.step, p.steps, p.seconds_per_step
                    );
                },
                &AtomicBool::new(false),
            )
            .expect("generate");
        assert_eq!(steps_seen, steps);
        assert_eq!((image.width, image.height), (256, 256));
        assert_eq!(codec::dimensions(&image.bytes).unwrap(), (256, 256));
        let out = std::env::temp_dir().join("orangu-qwen-image-test.png");
        std::fs::write(&out, &image.bytes).unwrap();
        eprintln!("wrote {} in {:?}", out.display(), image.elapsed);
        // A generated picture is not a constant: every channel must vary.
        let rgb = codec::decode_to_feature(&image.bytes, 256, 256).unwrap();
        for c in 0..3 {
            let values: Vec<f32> = rgb.data.iter().skip(c).step_by(3).copied().collect();
            let min = values.iter().cloned().fold(f32::INFINITY, f32::min);
            let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            assert!(max - min > 0.05, "channel {c} is flat ({min}..{max})");
        }
    }

    #[test]
    fn the_prompt_template_is_diffusers_own() {
        // The exact string, since the encoder's hidden states depend on it
        // and a changed word would silently condition every picture on
        // different context.
        assert!(PROMPT_TEMPLATE_PREFIX.starts_with("<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"));
        assert_eq!(
            PROMPT_TEMPLATE_SUFFIX,
            "<|im_end|>\n<|im_start|>assistant\n"
        );
    }
}
