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

//! `orangu-server download <user>/<model>[:quant]`: downloads a GGUF model
//! from the Hugging Face Hub into the configured `models` directory, laid
//! out exactly the way llama.cpp's own `-hf`/`--hf-repo` downloads into —
//! `models--<user>--<model>/{blobs,refs,snapshots}` — so `list`/`show`
//! already read what this writes, and llama.cpp itself recognizes it as
//! already downloaded rather than fetching it again.
//!
//! Mirrors llama.cpp's own `common/download.cpp`/`common/hf-cache.cpp`
//! (verified directly against that source, not guessed): the same two Hub
//! API calls (`/api/models/<repo>/refs` for the commit, `/api/models/<repo>/tree/<commit>?recursive=true`
//! for the file listing), the same file-selection rules (excluding
//! `mmproj`/`imatrix`/`mtp-` files and draft sidecars such as
//! `dflash-`/`dspark-`/`eagle3-` from being treated as "the model", the
//! same `["Q4_K_M", "Q8_0"]` default tag preference when no `:quant` is
//! given, the same shard-sibling collection for a multi-part model), the
//! same best-matching-`mmproj`-sibling selection (`find_best_sibling`:
//! prefer the deepest directory shared with the model, then the closest
//! quantization bit-depth) — llama-server's own `-hf` already auto-fetches
//! this file the first time a vision-capable model is launched with an
//! image-related flag, so fetching it up front means `LLAMA_CACHE=<models>`
//! already has everything ready offline — and the same on-disk layout
//! (content-addressed blobs, a relative symlink per snapshot file). Not
//! mirrored: `preset.ini` repos and Docker registry sources — both out of
//! scope for a first version of a "download the model" command.
//!
//! A **multi-token-prediction draft head** is fetched with the model
//! ([`find_best_mtp`]), which is this engine's own decision rather than a
//! mirrored one: the server attaches whichever head sits beside the weights,
//! so a head nobody downloaded is a feature that silently never happens. See
//! `engine::arch::qwen4exp_mtp`.
//!
//! Every file is fetched in 64 MiB pieces, each a ranged request of its own,
//! over a shared set of connections (`ORANGU_DOWNLOAD_CONNECTIONS`, 8 by
//! default) — so even a single-file model streams over several at once, and
//! an interrupted download resumes from the pieces it finished. Each file
//! reports its own progress line on a shared [`ProgressBoard`]. Every file
//! gets a line from the first draw onwards, whether or not a connection has
//! picked it up yet, so all of them stay visible at once until the last one
//! is done.
//!
//! A complete file is held against the digest the Hub lists for it before it
//! is moved into place. One that does not match is deleted and fails the
//! download, so it is never loaded.

use crate::gguf::GgufFile;
use crate::model_verify::Digest;

use anyhow::{Context, Result, anyhow, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::{IsTerminal, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// Where the Hub is: `HF_ENDPOINT` when set — the variable the Hub's own
/// clients read, for a mirror or a local server in tests — else
/// huggingface.co. A constant that formats to the current value, so every
/// URL built with `{HUB_ENDPOINT}` follows it.
const HUB_ENDPOINT: HubEndpoint = HubEndpoint;

struct HubEndpoint;

impl std::fmt::Display for HubEndpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let configured = std::env::var("HF_ENDPOINT")
            .ok()
            .filter(|value| !value.trim().is_empty());
        f.write_str(
            configured
                .as_deref()
                .map(|value| value.trim().trim_end_matches('/'))
                .unwrap_or("https://huggingface.co"),
        )
    }
}
/// The same fallback preference order llama.cpp's own `find_best_model`
/// uses when a `download` target names a repo but no `:quant` — asked for
/// in that order, first match wins.
pub const DEFAULT_TAG_PREFERENCE: &[&str] = &["Q4_K_M", "Q8_0"];

/// One file's line of a [`DownloadSnapshot`] — the structured form of the
/// text [`Slot::line`] renders for a terminal.
#[derive(Clone, Serialize)]
pub struct DownloadFile {
    /// The repo-relative path of the file, as [`Slot::label`].
    pub label: String,
    /// Its real size from the repository listing.
    pub size: u64,
    /// How many of those bytes are on disk right now.
    pub downloaded: u64,
    /// `queued`, `downloading`, `retrying`, `verifying`, or `done`.
    pub state: &'static str,
    /// How many bytes have been checked, when `state` is `verifying`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified: Option<u64>,
    /// Which retry attempt this file is waiting out, when `state` is
    /// `retrying`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct RepoUpdateInfo {
    pub commit: String,
    pub files: Vec<RepoFile>,
}

/// Where a download is right now, for a caller with no terminal to draw a
/// [`ProgressBoard`] on — the same numbers the board's own `Total` line is
/// built from, as data rather than text.
#[derive(Clone, Default, Serialize)]
pub struct DownloadSnapshot {
    pub files: Vec<DownloadFile>,
    pub total_bytes: u64,
    pub done_bytes: u64,
    pub percent: u64,
    /// Seconds remaining at the rate this run has actually transferred at,
    /// or `None` before there is enough of one to extrapolate from — the
    /// same rule [`ProgressBoard::eta`] uses for its own text.
    pub eta_secs: Option<u64>,
}

/// A live, shared view of an in-progress [`download_model_reporting`] run.
/// Passing one both redirects the [`ProgressBoard`] away from stdout
/// entirely (a server has no terminal to draw an in-place-updating block
/// on, and would only spam its log) and makes the same state readable at
/// any moment from another thread — which is what the web console's model
/// manager polls.
#[derive(Default)]
pub struct DownloadProgress {
    snapshot: Mutex<DownloadSnapshot>,
}

impl DownloadProgress {
    pub fn snapshot(&self) -> DownloadSnapshot {
        self.snapshot.lock().unwrap().clone()
    }

    fn publish(&self, snapshot: DownloadSnapshot) {
        *self.snapshot.lock().unwrap() = snapshot;
    }
}

/// Downloads `spec` (`<user>/<model>[:quant]`) from the Hugging Face Hub
/// into `models_dir`, and returns the local path of the primary model file
/// (the first shard, for a multi-part model) once every selected file
/// (every shard, plus a bundled `mmproj` sidecar if the repo has one) is in
/// place. Used both by `orangu-server download` (which only cares that the
/// files land on disk) and model-spec resolution ahead of serving (which
/// also needs the resulting path to load).
pub fn download_model(models_dir: &Path, spec: &str) -> Result<PathBuf> {
    download_model_reporting(models_dir, spec, None)
}

/// [`download_model`], reporting into `progress` as it goes instead of onto
/// a terminal. Blocking exactly as `download_model` is — a caller inside an
/// async runtime has to run it on a blocking thread, and reads `progress`
/// from wherever it likes meanwhile.
pub fn download_model_reporting(
    models_dir: &Path,
    spec: &str,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<PathBuf> {
    let (repo, tag) = split_repo_tag(spec)?;
    // `<user>/<repo>:<file>.safetensors` names one file rather than a
    // quantization — a LoRA for the picture pipeline — and fetches it into
    // the same cache layout, where `[orangu-server].image_lora` finds it.
    if let Some(file) = tag.as_deref().filter(|t| t.ends_with(".safetensors")) {
        eprintln!("Fetching {file} from {repo}");
        return download_repo_file(models_dir, &repo, file, progress);
    }
    let client = build_client(None)?;
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());

    let commit = resolve_commit(&client, &repo, token.as_deref())?;
    let files = list_repo_files(&client, &repo, &commit, token.as_deref())?;
    let mut selected = select_files_to_download(&files, tag.as_deref())
        .with_context(|| format!("no matching GGUF file in {repo}"))?;
    let primary_path = selected[0].path.clone();

    if let Some(mmproj) = find_best_mmproj(&files, &selected[0].path) {
        selected.push(mmproj);
    }
    // Fetched with the model rather than on demand, for the reason the
    // `mmproj` sidecar above is: the server attaches whichever head it finds
    // beside the weights, and a head that was never downloaded is a feature
    // that silently does not happen. It is a fraction of the model's size.
    if let Some(mtp) = find_best_mtp(&files) {
        selected.push(mtp);
    }

    let repo_dir = models_dir.join(repo_folder_name(&repo));
    let blobs_dir = repo_dir.join("blobs");
    let snapshot_dir = repo_dir.join("snapshots").join(&commit);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("failed to create {}", blobs_dir.display()))?;
    fs::create_dir_all(&snapshot_dir)
        .with_context(|| format!("failed to create {}", snapshot_dir.display()))?;
    let refs_dir = repo_dir.join("refs");
    fs::create_dir_all(&refs_dir)
        .with_context(|| format!("failed to create {}", refs_dir.display()))?;
    fs::write(refs_dir.join("main"), &commit)
        .with_context(|| format!("failed to write {}", refs_dir.join("main").display()))?;

    // Every selected file gets a board line, in selection order, whether or
    // not this run has to fetch it — the skipped ones included, so the
    // `[index/total]` counter runs over one visible block instead of naming
    // a file that scrolled past above it. Every file's size, and how much of
    // it is already on disk, is known here — before a single byte is
    // fetched — so the `Total` line starts out telling the truth instead of
    // discovering it as threads free up.
    let mut slots = Vec::with_capacity(selected.len());
    let mut tasks = Vec::new();
    for (index, file) in selected.iter().enumerate() {
        let digest = file.digest()?;
        let blob_path = blobs_dir.join(&file.oid);
        let already_downloaded =
            blob_path.is_file() && fs::metadata(&blob_path)?.len() == file.size;
        // What an interrupted earlier run left behind, which this one resumes
        // from rather than re-fetches: the pieces of its `.part` it recorded
        // as complete, measured against the file's real size from the
        // repository listing.
        let resumed = resumed_bytes(&blob_path, file.size);

        slots.push(Slot {
            label: file.path.clone(),
            size: file.size,
            downloaded: if already_downloaded {
                file.size
            } else {
                resumed
            },
            state: if already_downloaded {
                SlotState::Skipped
            } else {
                SlotState::Queued
            },
        });
        if !already_downloaded {
            tasks.push(DownloadTask {
                label: file.path.clone(),
                url: format!(
                    "{HUB_ENDPOINT}/{repo}/resolve/{commit}/{}",
                    urlencode_path(&file.path)
                ),
                blob_path,
                size: file.size,
                digest: Some(digest),
                slot: index,
            });
        }
    }

    // What this run still has to write, before it writes any of it: every
    // file's real size less whatever of it is already on disk. Checked
    // against the free space up front rather than discovered part-way
    // through a multi-hour download that then dies with ENOSPC — and with
    // dozens of shards streaming at once, the one that fails first is rarely
    // the one that filled the disk.
    let needed: u64 = slots.iter().map(|s| s.size - s.downloaded).sum();
    check_space(&blobs_dir, needed, crate::os::available_space(&blobs_dir))?;

    let board = Mutex::new(ProgressBoard::new(slots, progress.clone()));
    // Drawn even when there's nothing left to fetch: a repo that's already
    // fully downloaded still says so, file by file.
    board.lock().unwrap().draw();
    if !tasks.is_empty() {
        download_all(&client, &tasks, token.as_deref(), &board)?;
    }

    for file in &selected {
        let blob_path = blobs_dir.join(&file.oid);
        let snapshot_path = snapshot_dir.join(&file.path);
        if let Some(parent) = snapshot_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        if !snapshot_path.exists() {
            link_or_copy(&blob_path, &snapshot_path, &file.oid, &file.path)?;
        }
    }

    let path = snapshot_dir.join(primary_path);
    // Inventory metadata must never turn a completed multi-gigabyte
    // download into a reported failure merely because the home directory is
    // unavailable. A later successful load gets another chance to create
    // the record and, most importantly, its LAST_USED value.
    if let Err(err) = crate::model_registry::record_download(spec, &path) {
        eprintln!("warning: could not update ~/.orangu/models: {err:#}");
    }
    // A qwen_image model is a third of a model on its own — see
    // [`download_image_companions`]. Fetched after the model is recorded so
    // a failed companion (the VAE repository being down) leaves what was
    // downloaded usable by anything that does not need it.
    if let Ok(gguf) = GgufFile::open_summary(&path)
        && let Some(architecture) = crate::model_spec::architecture_of(&gguf)
        && crate::model_spec::is_image_architecture(&architecture)
    {
        download_image_companions(models_dir, &architecture, progress.clone())?;
    }
    if let Ok(gguf) = GgufFile::open_summary(&path)
        && let Some(architecture) = crate::model_spec::architecture_of(&gguf)
        && crate::model_spec::is_video_architecture(&architecture)
    {
        download_video_companions(models_dir, &architecture, progress.clone())?;
    }
    if let Ok(gguf) = GgufFile::open_summary(&path)
        && let Some(architecture) = crate::model_spec::architecture_of(&gguf)
        && crate::model_spec::is_audio_architecture(&architecture)
    {
        download_audio_companions(models_dir, &path, progress)?;
    }
    Ok(path)
}

/// `general.architecture` of a Qwen-Image diffusion transformer.
pub const QWEN_IMAGE_ARCHITECTURE: &str = "qwen_image";
/// The text encoder a `qwen_image` model conditions on: Qwen2.5-VL-7B,
/// whose final hidden states the transformer was trained against. Any
/// quantization of it serves; this is the one fetched when none is present.
pub const QWEN_IMAGE_TEXT_ENCODER_REPO: &str = "unsloth/Qwen2.5-VL-7B-Instruct-GGUF";
pub const QWEN_IMAGE_TEXT_ENCODER_TAG: &str = "Q4_K_M";
/// The Qwen-Image VAE, as ComfyUI and stable-diffusion.cpp publish it — a
/// `safetensors`, since nobody converts a VAE to GGUF.
pub const QWEN_IMAGE_VAE_REPO: &str = "Comfy-Org/Qwen-Image_ComfyUI";
pub const QWEN_IMAGE_VAE_FILE: &str = "split_files/vae/qwen_image_vae.safetensors";
/// Qwen-Image-Lightning, the publishers' step distillation of the model as
/// a low-rank adapter: a picture in 8 unguided steps instead of 50 guided
/// ones. Served by default when present — the base model's own settings
/// are hours on a CPU — so it is fetched with the model.
pub const QWEN_IMAGE_LIGHTNING_REPO: &str = "lightx2v/Qwen-Image-2512-Lightning";
pub const QWEN_IMAGE_LIGHTNING_FILE: &str =
    "Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors";

/// The text encoder a `qwen_image_2_1` model conditions on: Qwen3-VL-8B,
/// whose last decoder layer's hidden states (before the final norm) the
/// transformer reads. `UD-Q4_K_XL` is the one the model's publishers
/// measured it with; any quantization serves.
pub const QWEN_IMAGE_21_TEXT_ENCODER_REPO: &str = "unsloth/Qwen3-VL-8B-Instruct-GGUF";
pub const QWEN_IMAGE_21_TEXT_ENCODER_TAG: &str = "UD-Q4_K_XL";
/// The text encoder's vision half, for editing a picture: fetched with the
/// encoder by [`download_model_reporting`] (its best-matching `mmproj`
/// sibling), and on its own when the encoder is already there without one.
pub const QWEN_IMAGE_21_VISION_FILE: &str = "mmproj-F16.gguf";
/// The Qwen-Image 2.1 VAE — its own, RGBA and 64 latent channels; the
/// Qwen-Image VAE above does not fit it.
pub const QWEN_IMAGE_21_VAE_REPO: &str = "unsloth/Qwen-Image-2.1-FP8";
pub const QWEN_IMAGE_21_VAE_FILE: &str = "vae/qwen_image_2.1_vae_bf16.safetensors";

/// The text encoder a `flux2_klein` 4B model conditions on: Qwen3-4B, three
/// of whose layers the transformer reads. `Q8_0` keeps those inner layers
/// close to the `bf16` original; any quantization serves.
pub const FLUX2_KLEIN_TEXT_ENCODER_REPO: &str = "unsloth/Qwen3-4B-GGUF";
pub const FLUX2_KLEIN_TEXT_ENCODER_TAG: &str = "Q8_0";
/// The FLUX.2 VAE, in diffusers' naming, from the model's own repository —
/// ungated, and the same VAE every FLUX.2 model decodes with.
pub const FLUX2_VAE_REPO: &str = "black-forest-labs/FLUX.2-klein-base-4B";
pub const FLUX2_VAE_FILE: &str = "vae/diffusion_pytorch_model.safetensors";

/// The text encoder a `moss_image` model conditions on: Qwen3.5-9B, whose
/// final hidden states the transformer reads. `Q8_0` is the quantization
/// the transformer's own GGUFs were evaluated with.
pub const MOSS_IMAGE_TEXT_ENCODER_REPO: &str = "unsloth/Qwen3.5-9B-GGUF";
pub const MOSS_IMAGE_TEXT_ENCODER_TAG: &str = "Q8_0";
/// MOSS-Image's VAE: FLUX.2's encoder with a smaller decoder, from the
/// model's own repository.
pub const MOSS_IMAGE_VAE_REPO: &str = "OpenMOSS-Team/MOSS-Image-Base";
pub const MOSS_IMAGE_VAE_FILE: &str = "vae/diffusion_pytorch_model.safetensors";

/// The text encoder a `minimax_h3_image` model conditions on: MiniMax-H3's
/// text encoder is Qwen3-VL-32B-Instruct unchanged, so the language model's
/// own GGUF serves (the copy MiniMax publishes beside its video GGUFs has
/// neither metadata nor a tokenizer). `Q4_K_M` is the quantization the
/// transformer's GGUFs were measured with.
pub const MINIMAX_H3_IMAGE_TEXT_ENCODER_REPO: &str = "unsloth/Qwen3-VL-32B-Instruct-GGUF";
pub const MINIMAX_H3_IMAGE_TEXT_ENCODER_TAG: &str = "Q4_K_M";
/// MiniMax-H3-Image's VAE, from the model's own repository.
pub const MINIMAX_H3_IMAGE_VAE_REPO: &str = "MiniMaxAI/MiniMax-H3-Image";
pub const MINIMAX_H3_IMAGE_VAE_FILE: &str = "vae/diffusion_pytorch_model.safetensors";

/// Fetches what a picture model (`architecture`, one of
/// [`crate::model_spec::IMAGE_ARCHITECTURES`]) needs beside it and does not
/// carry. For `qwen_image`: the Qwen2.5-VL-7B text encoder (a `qwen2vl`
/// GGUF, itself a model `list` shows and the server can serve on its own),
/// the VAE, and the Lightning adapter the server uses by default. For
/// `qwen_image_2_1`: the Qwen3-VL-8B text encoder with its vision projector
/// (`mmproj`, for editing a picture) and its own VAE — there is no adapter
/// for it. For `flux2_klein`: the Qwen3-4B text encoder and the FLUX.2 VAE.
/// For `moss_image`: the Qwen3.5-9B text encoder and MOSS-Image's VAE.
/// For `minimax_h3_image`: the Qwen3-VL-32B-Instruct text encoder and the
/// model's own VAE. Each is skipped when the models directory already
/// holds one — a second quantization of the encoder is a choice, not a
/// default — so a re-download, or a second checkpoint, fetches nothing
/// twice.
///
/// Public so `orangu-server` can offer the same fetch to a directory that
/// has the model and lacks a companion.
pub fn download_image_companions(
    models_dir: &Path,
    architecture: &str,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<()> {
    if architecture == crate::model_spec::MINIMAX_H3_IMAGE_ARCHITECTURE {
        if crate::model_spec::find_minimax_h3_image_text_encoder(models_dir).is_none() {
            eprintln!(
                "Fetching the text encoder a {architecture} model needs \
                 ({MINIMAX_H3_IMAGE_TEXT_ENCODER_REPO}:{MINIMAX_H3_IMAGE_TEXT_ENCODER_TAG})"
            );
            download_model_reporting(
                models_dir,
                &format!(
                    "{MINIMAX_H3_IMAGE_TEXT_ENCODER_REPO}:{MINIMAX_H3_IMAGE_TEXT_ENCODER_TAG}"
                ),
                progress.clone(),
            )
            .with_context(|| format!("downloading the {architecture} text encoder"))?;
        }
        if crate::model_spec::find_minimax_h3_image_vae(models_dir).is_none() {
            eprintln!(
                "Fetching the VAE a {architecture} model needs ({MINIMAX_H3_IMAGE_VAE_REPO})"
            );
            download_repo_file(
                models_dir,
                MINIMAX_H3_IMAGE_VAE_REPO,
                MINIMAX_H3_IMAGE_VAE_FILE,
                progress,
            )
            .with_context(|| format!("downloading the {architecture} VAE"))?;
        }
        return Ok(());
    }
    if architecture == crate::model_spec::MOSS_IMAGE_ARCHITECTURE {
        if crate::model_spec::find_moss_image_text_encoder(models_dir).is_none() {
            eprintln!(
                "Fetching the text encoder a {architecture} model needs \
                 ({MOSS_IMAGE_TEXT_ENCODER_REPO}:{MOSS_IMAGE_TEXT_ENCODER_TAG})"
            );
            download_model_reporting(
                models_dir,
                &format!("{MOSS_IMAGE_TEXT_ENCODER_REPO}:{MOSS_IMAGE_TEXT_ENCODER_TAG}"),
                progress.clone(),
            )
            .with_context(|| format!("downloading the {architecture} text encoder"))?;
        }
        if crate::model_spec::find_moss_image_vae(models_dir).is_none() {
            eprintln!("Fetching the VAE a {architecture} model needs ({MOSS_IMAGE_VAE_REPO})");
            download_repo_file(
                models_dir,
                MOSS_IMAGE_VAE_REPO,
                MOSS_IMAGE_VAE_FILE,
                progress,
            )
            .with_context(|| format!("downloading the {architecture} VAE"))?;
        }
        return Ok(());
    }
    if architecture == crate::model_spec::FLUX2_KLEIN_ARCHITECTURE {
        if crate::model_spec::find_flux2_klein_text_encoder(models_dir).is_none() {
            eprintln!(
                "Fetching the text encoder a {architecture} model needs \
                 ({FLUX2_KLEIN_TEXT_ENCODER_REPO}:{FLUX2_KLEIN_TEXT_ENCODER_TAG})"
            );
            download_model_reporting(
                models_dir,
                &format!("{FLUX2_KLEIN_TEXT_ENCODER_REPO}:{FLUX2_KLEIN_TEXT_ENCODER_TAG}"),
                progress.clone(),
            )
            .with_context(|| format!("downloading the {architecture} text encoder"))?;
        }
        if crate::model_spec::find_flux2_vae(models_dir)
            .is_none_or(|path| crate::model_spec::is_moss_image_vae(&path))
        {
            eprintln!("Fetching the VAE a {architecture} model needs ({FLUX2_VAE_REPO})");
            download_repo_file(models_dir, FLUX2_VAE_REPO, FLUX2_VAE_FILE, progress)
                .with_context(|| format!("downloading the {architecture} VAE"))?;
        }
        return Ok(());
    }
    if architecture == crate::model_spec::QWEN_IMAGE_21_ARCHITECTURE {
        if crate::model_spec::find_qwen_image21_text_encoder(models_dir).is_none() {
            eprintln!(
                "Fetching the text encoder a {architecture} model needs \
                 ({QWEN_IMAGE_21_TEXT_ENCODER_REPO}:{QWEN_IMAGE_21_TEXT_ENCODER_TAG})"
            );
            download_model_reporting(
                models_dir,
                &format!("{QWEN_IMAGE_21_TEXT_ENCODER_REPO}:{QWEN_IMAGE_21_TEXT_ENCODER_TAG}"),
                progress.clone(),
            )
            .with_context(|| format!("downloading the {architecture} text encoder"))?;
        }
        if let Some(encoder) = crate::model_spec::find_qwen_image21_text_encoder(models_dir)
            && crate::model_spec::find_qwen3vl_8b_projector(models_dir, &encoder).is_none()
        {
            eprintln!(
                "Fetching the text encoder's vision half, for editing pictures \
                 ({QWEN_IMAGE_21_TEXT_ENCODER_REPO}:{QWEN_IMAGE_21_VISION_FILE})"
            );
            download_repo_file(
                models_dir,
                QWEN_IMAGE_21_TEXT_ENCODER_REPO,
                QWEN_IMAGE_21_VISION_FILE,
                progress.clone(),
            )
            .with_context(|| format!("downloading the {architecture} vision projector"))?;
        }
        if crate::model_spec::find_qwen_image21_vae(models_dir).is_none() {
            eprintln!("Fetching the VAE a {architecture} model needs ({QWEN_IMAGE_21_VAE_REPO})");
            download_repo_file(
                models_dir,
                QWEN_IMAGE_21_VAE_REPO,
                QWEN_IMAGE_21_VAE_FILE,
                progress,
            )
            .with_context(|| format!("downloading the {architecture} VAE"))?;
        }
        return Ok(());
    }
    if crate::model_spec::find_qwen_image_text_encoder(models_dir).is_none() {
        eprintln!(
            "Fetching the text encoder a qwen_image model needs \
             ({QWEN_IMAGE_TEXT_ENCODER_REPO}:{QWEN_IMAGE_TEXT_ENCODER_TAG})"
        );
        download_model_reporting(
            models_dir,
            &format!("{QWEN_IMAGE_TEXT_ENCODER_REPO}:{QWEN_IMAGE_TEXT_ENCODER_TAG}"),
            progress.clone(),
        )
        .context("downloading the qwen_image text encoder")?;
    }
    if crate::model_spec::find_qwen_image_vae(models_dir).is_none() {
        eprintln!("Fetching the VAE a qwen_image model needs ({QWEN_IMAGE_VAE_REPO})");
        download_repo_file(
            models_dir,
            QWEN_IMAGE_VAE_REPO,
            QWEN_IMAGE_VAE_FILE,
            progress.clone(),
        )
        .context("downloading the qwen_image VAE")?;
    }
    if crate::model_spec::find_qwen_image_lightning(models_dir).is_none() {
        eprintln!(
            "Fetching the Lightning adapter a qwen_image model is served with \
             ({QWEN_IMAGE_LIGHTNING_REPO}:{QWEN_IMAGE_LIGHTNING_FILE})"
        );
        download_repo_file(
            models_dir,
            QWEN_IMAGE_LIGHTNING_REPO,
            QWEN_IMAGE_LIGHTNING_FILE,
            progress,
        )
        .context("downloading the qwen_image Lightning adapter")?;
    }
    Ok(())
}

/// Where `orangu-server download` fetches an `ltxv` model's companions:
/// the model's own repository, which publishes them beside the GGUFs,
/// without a gate.
pub const LTX_COMPANION_REPO: &str = "unsloth/LTX-2.5-GGUF";
/// LTX-2.5's own Gemma 4 12B, with the two heads that project its hidden
/// states for the transformer — `bf16`, which the server converts to a
/// GGUF at its first start.
pub const LTX_TEXT_ENCODER_FILE: &str =
    "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
/// The convolutional video VAE — the lighter of the two LTX-2.5 publishes,
/// and the one this engine runs.
pub const LTX_VIDEO_VAE_FILE: &str = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";
/// The audio VAE and its vocoder, in one file.
pub const LTX_AUDIO_VAE_FILE: &str = "vae/ltx-2.5-audio-vae-bf16.safetensors";
/// The ×2 latent upscaler the distilled two-stage recipe refines with.
pub const LTX_UPSCALER_FILE: &str =
    "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";

/// Fetches what a video model (`ltxv`) needs beside it: LTX's Gemma 4 text
/// encoder, the video VAE, the audio VAE and the latent upscaler — each
/// skipped when the models directory already holds one (an encoder as a
/// GGUF, or as the published `safetensors`).
pub fn download_video_companions(
    models_dir: &Path,
    architecture: &str,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<()> {
    let have_encoder = |dir: &Path| {
        crate::model_spec::find_ltx_text_encoder(dir)
            .or_else(|| crate::model_spec::find_ltx_text_encoder_safetensors(dir))
    };
    type Find<'a> = &'a dyn Fn(&Path) -> Option<PathBuf>;
    let files: [(&str, Find, &str); 4] = [
        (LTX_TEXT_ENCODER_FILE, &have_encoder, "text encoder"),
        (
            LTX_VIDEO_VAE_FILE,
            &crate::model_spec::find_ltx_video_vae,
            "video VAE",
        ),
        (
            LTX_AUDIO_VAE_FILE,
            &crate::model_spec::find_ltx_audio_vae,
            "audio VAE",
        ),
        (
            LTX_UPSCALER_FILE,
            &crate::model_spec::find_ltx_spatial_upscaler,
            "latent upscaler",
        ),
    ];
    for (file, find, what) in files {
        if find(models_dir).is_none() {
            eprintln!(
                "Fetching the {what} a {architecture} model needs ({LTX_COMPANION_REPO}:{file})"
            );
            download_repo_file(models_dir, LTX_COMPANION_REPO, file, progress.clone())
                .with_context(|| format!("downloading the {architecture} {what}"))?;
        }
    }
    Ok(())
}

/// Where `orangu-server download` fetches a `qwen3tts` model's companions:
/// the 12 Hz speech codec, in `F16` as its publisher recommends, and the
/// voice packs.
pub const QWEN3TTS_CODEC_REPO: &str = "cstr/qwen3-tts-tokenizer-12hz-GGUF";
pub const QWEN3TTS_CODEC_FILE: &str = "qwen3-tts-tokenizer-12hz.gguf";
pub const QWEN3TTS_VOICES_REPO: &str = "cstr/qwen3-tts-voices-GGUF";

/// The voice pack made for a talker `width` wide: the 1.7B models' packs
/// are 2048 wide, the 0.6B models' 1024.
pub fn qwen3tts_voice_file(width: usize) -> Option<&'static str> {
    match width {
        2048 => Some("qwen3-tts-voice-1.7b-designed.gguf"),
        1024 => Some("qwen3-tts-voice-0.6b-designed.gguf"),
        _ => None,
    }
}

/// Fetches what a speech model (`qwen3tts`, at `model`) needs beside it:
/// the speech codec, and a voice pack of its talker's width — each skipped
/// when the models directory already holds one.
pub fn download_audio_companions(
    models_dir: &Path,
    model: &Path,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<()> {
    if crate::model_spec::find_qwen3tts_codec(models_dir).is_none() {
        eprintln!(
            "Fetching the speech codec a qwen3tts model needs \
             ({QWEN3TTS_CODEC_REPO}:{QWEN3TTS_CODEC_FILE})"
        );
        download_repo_file(
            models_dir,
            QWEN3TTS_CODEC_REPO,
            QWEN3TTS_CODEC_FILE,
            progress.clone(),
        )
        .context("downloading the qwen3tts speech codec")?;
    }
    let width = crate::model_spec::qwen3tts_talker_width(model);
    let have_voice = crate::model_spec::find_qwen3tts_voicepacks(models_dir)
        .iter()
        .any(|pack| width.is_some() && crate::model_spec::qwen3tts_voicepack_width(pack) == width);
    if !have_voice && let Some(file) = width.and_then(qwen3tts_voice_file) {
        eprintln!("Fetching a voice for a qwen3tts model ({QWEN3TTS_VOICES_REPO}:{file})");
        download_repo_file(models_dir, QWEN3TTS_VOICES_REPO, file, progress)
            .context("downloading a qwen3tts voice pack")?;
    }
    Ok(())
}

/// Fetches one named file from a repository into the same hub-cache layout
/// [`download_model_reporting`] uses (`models--<owner>--<name>/snapshots/
/// <commit>/<path>`), for the files that are not GGUF models: the
/// Qwen-Image VAE. Returns where the file landed.
pub fn download_repo_file(
    models_dir: &Path,
    repo: &str,
    file_path: &str,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<PathBuf> {
    let snapshot = download_repo_files(models_dir, repo, &|path, _| path == file_path, progress)?;
    Ok(snapshot.join(file_path))
}

/// Fetches every file of a repository that `wanted` accepts, given its path
/// and the paths of all the repository's files, into the hub-cache layout, the way [`download_repo_file`] fetches one — a model
/// checkpoint that is not GGUF: its `config.json`, tokenizer files and
/// safetensors shards. Returns the snapshot directory. A file already
/// complete in the blob store is not fetched again, and a partial one
/// resumes.
pub fn download_repo_files(
    models_dir: &Path,
    repo: &str,
    wanted: &dyn Fn(&str, &[String]) -> bool,
    progress: Option<Arc<DownloadProgress>>,
) -> Result<PathBuf> {
    let client = build_client(None)?;
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let commit = resolve_commit(&client, repo, token.as_deref())?;
    let files = list_repo_files(&client, repo, &commit, token.as_deref())?;
    let paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    let files: Vec<RepoFile> = files
        .into_iter()
        .filter(|f| wanted(&f.path, &paths))
        .collect();
    if files.is_empty() {
        bail!("{repo} has no file this download wants");
    }

    let repo_dir = models_dir.join(repo_folder_name(repo));
    let blobs_dir = repo_dir.join("blobs");
    let snapshot_dir = repo_dir.join("snapshots").join(&commit);
    fs::create_dir_all(&blobs_dir)
        .with_context(|| format!("failed to create {}", blobs_dir.display()))?;
    fs::create_dir_all(&snapshot_dir)
        .with_context(|| format!("failed to create {}", snapshot_dir.display()))?;
    let refs_dir = repo_dir.join("refs");
    fs::create_dir_all(&refs_dir)
        .with_context(|| format!("failed to create {}", refs_dir.display()))?;
    fs::write(refs_dir.join("main"), &commit)
        .with_context(|| format!("failed to write {}", refs_dir.join("main").display()))?;

    let mut slots = Vec::with_capacity(files.len());
    let mut tasks = Vec::new();
    let mut needed = 0u64;
    for (slot, file) in files.iter().enumerate() {
        let digest = file.digest()?;
        let blob_path = blobs_dir.join(&file.oid);
        let done = blob_path.is_file() && fs::metadata(&blob_path)?.len() == file.size;
        let resumed = resumed_bytes(&blob_path, file.size);
        let downloaded = if done { file.size } else { resumed };
        needed += file.size - downloaded;
        slots.push(Slot {
            label: file.path.clone(),
            size: file.size,
            downloaded,
            state: if done {
                SlotState::Skipped
            } else {
                SlotState::Queued
            },
        });
        if !done {
            tasks.push(DownloadTask {
                label: file.path.clone(),
                url: format!(
                    "{HUB_ENDPOINT}/{repo}/resolve/{commit}/{}",
                    urlencode_path(&file.path)
                ),
                blob_path,
                size: file.size,
                digest: Some(digest),
                slot,
            });
        }
    }
    check_space(&blobs_dir, needed, crate::os::available_space(&blobs_dir))?;
    let board = Mutex::new(ProgressBoard::new(slots, progress));
    board.lock().unwrap().draw();
    if !tasks.is_empty() {
        download_all(&client, &tasks, token.as_deref(), &board)?;
    }
    for file in &files {
        let snapshot_path = snapshot_dir.join(&file.path);
        if let Some(parent) = snapshot_path.parent() {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create {}", parent.display()))?;
        }
        if !snapshot_path.exists() {
            link_or_copy(
                &blobs_dir.join(&file.oid),
                &snapshot_path,
                &file.oid,
                &file.path,
            )?;
        }
    }
    Ok(snapshot_dir)
}

/// How long one shard's header fetch may take before
/// [`RemoteModel::headers`] gives up on it. Generous for a few hundred
/// kilobytes, because the timeout covers connecting and redirect-following
/// too, but bounded: planning a download is a courtesy the download itself
/// must never wait indefinitely on.
const HEADER_FETCH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// A model on the Hub resolved down to the files that make it up, with none
/// of them downloaded.
///
/// The point of the type is [`headers`](Self::headers): a GGUF file states
/// what it needs in its tensor table, which sits at the front, so what a
/// model would cost to run here is answerable *before* fetching it rather
/// than after. `orangu-server download` uses this to plan a repo against
/// this machine before spending the bandwidth on it.
///
/// Resolution is exactly [`download_model`]'s — the same commit lookup, the
/// same file listing, the same [`select_files_to_download`] rules — so the
/// files described here are the files a download would actually place. The
/// one deliberate difference is the `mmproj` sidecar: [`download_model`]
/// fetches it, and this leaves it out, because it is a separate
/// CLIP-architecture model whose tensors would be counted as this model's
/// weights by anything reading the tables below.
pub struct RemoteModel {
    pub repo: String,
    pub commit: String,
    /// The model's own shards, in shard order. Never empty — resolution
    /// fails rather than returning a model with no files.
    pub shards: Vec<RepoFile>,
    client: reqwest::blocking::Client,
    token: Option<String>,
}

/// Resolves `spec` (`<user>/<model>[:quant]`) to a [`RemoteModel`] without
/// downloading anything: two Hub API calls, the same two
/// [`download_model`] makes before it starts fetching.
pub fn resolve_remote_model(spec: &str) -> Result<RemoteModel> {
    let (repo, tag) = split_repo_tag(spec)?;
    let client = build_client(Some(HEADER_FETCH_TIMEOUT))?;
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let commit = resolve_commit(&client, &repo, token.as_deref())?;
    let files = list_repo_files(&client, &repo, &commit, token.as_deref())?;
    let shards = select_files_to_download(&files, tag.as_deref())
        .with_context(|| format!("no matching GGUF file in {repo}"))?
        .into_iter()
        .cloned()
        .collect::<Vec<_>>();
    Ok(RemoteModel {
        repo,
        commit,
        shards,
        client,
        token,
    })
}

impl RemoteModel {
    /// What downloading this model would transfer, across every shard.
    pub fn total_bytes(&self) -> u64 {
        self.shards.iter().map(|f| f.size).sum()
    }

    /// Each shard's GGUF header, in shard order, fetched as the iterator is
    /// advanced.
    ///
    /// Lazy on purpose: a consumer that fails on shard 1 — an architecture
    /// it cannot read, a truncated table — never pays for the remaining ten.
    /// A failure is yielded rather than swallowed, since a header that will
    /// not parse is exactly the kind of thing worth knowing before the
    /// download and not after it.
    pub fn headers(&self) -> impl Iterator<Item = Result<GgufFile>> + '_ {
        self.shards.iter().map(move |file| self.header(file))
    }

    /// The first `len` bytes of tensor `name`'s data, with its entry and the
    /// header of the shard that holds it — `None` when no shard has it. Two
    /// ranged requests per shard looked at: the header, and the slice.
    pub fn tensor_prefix(
        &self,
        name: &str,
        len: u64,
    ) -> Result<Option<(GgufFile, crate::gguf::TensorInfo, Vec<u8>)>> {
        for file in &self.shards {
            let header = self.header(file)?;
            let Some(tensor) = header.tensors.iter().find(|t| t.name == name).cloned() else {
                continue;
            };
            let url = format!(
                "{HUB_ENDPOINT}/{}/resolve/{}/{}",
                self.repo,
                self.commit,
                urlencode_path(&file.path)
            );
            let start = header.data_offset + tensor.offset;
            let len = len.min(file.size.saturating_sub(start));
            let mut bytes = Vec::with_capacity(len as usize);
            ranged(
                &self.client,
                &url,
                self.token.as_deref(),
                Some((start, len)),
            )?
            .read_to_end(&mut bytes)
            .with_context(|| format!("failed reading {name} from {url}"))?;
            return Ok(Some((header, tensor, bytes)));
        }
        Ok(None)
    }

    /// One shard's header. Streams the file and stops at the end of the
    /// tensor table — dropping the response cancels the rest of the
    /// transfer, so this costs the header rather than the file.
    fn header(&self, file: &RepoFile) -> Result<GgufFile> {
        let url = format!(
            "{HUB_ENDPOINT}/{}/resolve/{}/{}",
            self.repo,
            self.commit,
            urlencode_path(&file.path)
        );
        // Not `authed_get`: that asks for JSON, and this asks for the front
        // of a binary file.
        let request = match &self.token {
            Some(token) => self.client.get(&url).bearer_auth(token),
            None => self.client.get(&url),
        };
        let response = request
            .send()
            .with_context(|| format!("failed to fetch the header of {}", file.path))?
            .error_for_status()
            .with_context(|| format!("failed to fetch the header of {}", file.path))?;
        GgufFile::read_from(std::io::BufReader::new(response))
            .with_context(|| format!("failed to parse the GGUF header of {}", file.path))
    }
}

fn build_client(timeout: Option<std::time::Duration>) -> Result<reqwest::blocking::Client> {
    let mut builder = reqwest::blocking::Client::builder()
        .user_agent(concat!("orangu-server/", env!("CARGO_PKG_VERSION")));
    if let Some(timeout) = timeout {
        builder = builder.timeout(timeout);
    }
    builder.build().context("failed to build HTTP client")
}

/// Resolves `main`'s live commit for each of `repos` (every distinct
/// Hugging Face repo id `list` found under the models directory — deduped
/// by repo, not by `(repo, commit)`, so a repo with several `:quant` rows
/// cached at different commits is still only queried once), in parallel,
/// returning a `repo -> commit` map. `orangu-server list` compares each
/// row's own `local_commit` against this map when rendering, so only the
/// rows actually behind get marked `(Refresh)` — a repo with one stale and
/// one current row doesn't mark both just because they share a repo id.
///
/// Every failure — no network, DNS, a rate limit, a repo that's since gone
/// private — is swallowed per-repo rather than propagated: unlike
/// `download`, `list` must still print its table when offline, just without
/// any refresh markers, so one flaky lookup (or no connectivity at all)
/// can't fail the whole command. Each request is capped with a short
/// timeout for the same reason — an unreachable Hub shouldn't make `list`
/// hang.
pub fn latest_repo_updates(repos: &[String]) -> std::collections::HashMap<String, RepoUpdateInfo> {
    if repos.is_empty() {
        return std::collections::HashMap::new();
    }
    let client = match build_client(Some(std::time::Duration::from_secs(5))) {
        Ok(client) => client,
        Err(_) => return std::collections::HashMap::new(),
    };
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());

    repos
        .par_iter()
        .filter_map(|repo| {
            let commit = resolve_commit(&client, repo, token.as_deref()).ok()?;
            let files = list_repo_files(&client, repo, &commit, token.as_deref()).ok()?;
            Some((repo.clone(), RepoUpdateInfo { commit, files }))
        })
        .collect()
}

/// When each of `repos` was created on the Hub, in Unix seconds. A repo that
/// cannot be looked up is left out: like [`latest_repo_updates`], this runs
/// under `list` and `suggest`, which must still answer when offline.
pub fn repo_created_times(repos: &[String]) -> std::collections::HashMap<String, u64> {
    if repos.is_empty() {
        return std::collections::HashMap::new();
    }
    let client = match build_client(Some(std::time::Duration::from_secs(5))) {
        Ok(client) => client,
        Err(_) => return std::collections::HashMap::new(),
    };
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());

    repos
        .par_iter()
        .filter_map(|repo| {
            let url = format!("{HUB_ENDPOINT}/api/models/{repo}?expand[]=createdAt");
            let body: serde_json::Value = authed_get(&client, &url, token.as_deref())
                .send()
                .ok()?
                .error_for_status()
                .ok()?
                .json()
                .ok()?;
            Some((
                repo.clone(),
                parse_hub_time(body.get("createdAt")?.as_str()?)?,
            ))
        })
        .collect()
}

/// A Hub timestamp (`2026-08-13T08:28:40.000Z`) as Unix seconds.
fn parse_hub_time(text: &str) -> Option<u64> {
    let time = chrono::DateTime::parse_from_rfc3339(text).ok()?;
    u64::try_from(time.timestamp()).ok()
}

pub fn latest_commits(repos: &[String]) -> std::collections::HashMap<String, String> {
    latest_repo_updates(repos)
        .into_iter()
        .map(|(repo, update)| (repo, update.commit))
        .collect()
}

/// Splits a `download` argument into `(repo, tag)`, e.g.
/// `"unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL"` ->
/// `("unsloth/gemma-4-26B-A4B-it-qat-GGUF", Some("UD-Q4_K_XL"))`. `repo`
/// must have exactly one `/`, the same `<user>/<model>` shape llama.cpp's
/// own `-hf` flag requires. A Hub page URL is accepted too — see
/// [`strip_hub_url`].
fn split_repo_tag(spec: &str) -> Result<(String, Option<String>)> {
    let spec = strip_hub_url(spec);
    let (repo, tag) = match spec.split_once(':') {
        Some((repo, tag)) => (repo.to_string(), Some(tag.to_string())),
        None => (spec.to_string(), None),
    };
    if repo.matches('/').count() != 1 {
        bail!("'{spec}' is not a valid <user>/<model>[:quant] reference");
    }
    Ok((repo, tag))
}

/// Reduces a model's Hub page URL, as copied from the browser, to the
/// `<user>/<model>[:quant]` reference `download` takes:
/// `"https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF"` ->
/// `"unsloth/Qwen-Image-2.1-GGUF"`. Anything else comes back unchanged.
pub fn strip_hub_url(spec: &str) -> &str {
    let spec = spec.trim();
    let rest = spec
        .strip_prefix("https://")
        .or_else(|| spec.strip_prefix("http://"))
        .unwrap_or(spec);
    let rest = rest.strip_prefix("www.").unwrap_or(rest);
    match rest.strip_prefix("huggingface.co/") {
        Some(repo) => repo.trim_end_matches('/'),
        None => spec,
    }
}

/// `models--<user>--<model>`, the Hugging Face hub cache's own directory
/// naming convention (`repo_id.replace("/", "--")`, prefixed) — the same
/// one `models::hf_repo_id_from_path` reverses when reading a cache back.
pub fn repo_folder_name(repo: &str) -> String {
    format!("models--{}", repo.replace('/', "--"))
}

#[derive(Deserialize)]
struct RefsResponse {
    branches: Vec<Branch>,
}

#[derive(Deserialize)]
struct Branch {
    name: String,
    #[serde(rename = "targetCommit")]
    target_commit: String,
}

/// Resolves `repo`'s `main` branch to a commit sha via
/// `GET /api/models/<repo>/refs`, falling back to the first branch listed
/// if there's no `main` (mirrors `hf_cache::get_repo_commit`).
fn resolve_commit(
    client: &reqwest::blocking::Client,
    repo: &str,
    token: Option<&str>,
) -> Result<String> {
    let url = format!("{HUB_ENDPOINT}/api/models/{repo}/refs");
    let response = authed_get(client, &url, token)
        .send()
        .with_context(|| format!("failed to reach Hugging Face for {repo}"))?;
    // A repo that doesn't exist at all can 401 rather than 404 when
    // unauthenticated — Hugging Face returns the same status for "doesn't
    // exist" as for "exists but is private", to avoid leaking which. Only
    // read that way without a token already in hand; with one, a 401 means
    // the token itself was rejected, not that the repo is missing.
    match (response.status(), token) {
        (reqwest::StatusCode::NOT_FOUND, _) => bail!("repository not found: {repo}"),
        (reqwest::StatusCode::UNAUTHORIZED, None) => {
            bail!("repository not found: {repo} (if it's private or gated, set HF_TOKEN)")
        }
        (reqwest::StatusCode::UNAUTHORIZED, Some(_)) => {
            bail!("authentication failed for {repo} — check HF_TOKEN")
        }
        _ => {}
    }
    let response = response
        .error_for_status()
        .with_context(|| format!("failed to list refs for {repo}"))?;
    let refs: RefsResponse = response
        .json()
        .with_context(|| format!("unexpected response listing refs for {repo}"))?;

    refs.branches
        .iter()
        .find(|b| b.name == "main")
        .or_else(|| refs.branches.first())
        .map(|b| b.target_commit.clone())
        .ok_or_else(|| anyhow!("{repo} has no branches to download from"))
}

#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    oid: Option<String>,
    size: Option<u64>,
    lfs: Option<LfsInfo>,
}

#[derive(Deserialize)]
struct LfsInfo {
    oid: String,
    size: u64,
}

#[derive(Debug, Clone)]
pub struct RepoFile {
    pub path: String,
    /// The content hash this file is stored under — the LFS oid (sha256)
    /// for large files, the plain git blob oid (sha1) otherwise. Doubles as
    /// the blob's filename in the cache, exactly like the real Hugging Face
    /// hub cache.
    pub oid: String,
    pub size: u64,
}

impl RepoFile {
    /// What the file has to hash to. An id that is no digest is refused: the
    /// file could not be checked, and the id is about to name a path.
    fn digest(&self) -> Result<Digest> {
        Digest::parse(&self.oid)
            .with_context(|| format!("the Hub lists no usable digest for {}", self.path))
    }
}

/// The digest of every file of `repo` at `commit`, by path, as the Hub lists
/// them.
pub fn published_digests(
    repo: &str,
    commit: &str,
) -> Result<std::collections::HashMap<String, Digest>> {
    let client = build_client(Some(HEADER_FETCH_TIMEOUT))?;
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let files = list_repo_files(&client, repo, commit, token.as_deref())?;
    Ok(files
        .into_iter()
        .filter_map(|file| Some((file.path.clone(), Digest::parse(&file.oid)?)))
        .collect())
}

/// Lists every file in `repo`@`commit` via `GET /api/models/<repo>/tree/<commit>?recursive=true`.
fn list_repo_files(
    client: &reqwest::blocking::Client,
    repo: &str,
    commit: &str,
    token: Option<&str>,
) -> Result<Vec<RepoFile>> {
    let url = format!("{HUB_ENDPOINT}/api/models/{repo}/tree/{commit}?recursive=true");
    let response = authed_get(client, &url, token)
        .send()
        .with_context(|| format!("failed to list files in {repo}"))?
        .error_for_status()
        .with_context(|| format!("failed to list files in {repo}"))?;
    let entries: Vec<TreeEntry> = response
        .json()
        .with_context(|| format!("unexpected response listing files in {repo}"))?;

    Ok(entries
        .into_iter()
        .filter(|entry| entry.kind == "file")
        .filter_map(|entry| {
            let (oid, size) = match entry.lfs {
                Some(lfs) => (lfs.oid, lfs.size),
                None => (entry.oid?, entry.size.unwrap_or(0)),
            };
            Some(RepoFile {
                path: entry.path,
                oid,
                size,
            })
        })
        .collect())
}

fn authed_get(
    client: &reqwest::blocking::Client,
    url: &str,
    token: Option<&str>,
) -> reqwest::blocking::RequestBuilder {
    let request = client.get(url).header("Accept", "application/json");
    match token {
        Some(token) => request.bearer_auth(token),
        None => request,
    }
}

/// Whether `path` names a standalone model file rather than a companion
/// sidecar — excludes multimodal projectors, imatrix calibration data,
/// multi-token-prediction draft heads, and draft sidecars such as
/// `dflash`/`dspark`/`eagle3`.
///
/// Shared with `model_spec` so that what `list` treats as a sidecar on disk
/// is exactly what a download never selects as "the model".
pub(crate) fn is_model_gguf(path: &str) -> bool {
    if !path.to_lowercase().ends_with(".gguf") {
        return false;
    }
    let filename = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    !filename.contains("mmproj")
        && !filename.contains("imatrix")
        && !filename.starts_with("mtp-")
        && !filename.starts_with("dflash-")
        && !filename.starts_with("dspark-")
        && !filename.starts_with("eagle3-")
}

/// Parses a GGUF shard suffix (`-NNNNN-of-NNNNN.gguf`), returning
/// `(prefix, index, total)` — e.g. `"model-00002-of-00004.gguf"` ->
/// `("model", 2, 4)`. `None` for an unsharded file, which callers treat as
/// shard 1 of 1.
fn shard_info(path: &str) -> Option<(String, u32, u32)> {
    let stem = path.strip_suffix(".gguf")?;
    static SHARD_SUFFIX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let pattern =
        SHARD_SUFFIX.get_or_init(|| regex::Regex::new(r"^(.+)-(\d{5})-of-(\d{5})$").unwrap());
    let captures = pattern.captures(stem)?;
    Some((
        captures[1].to_string(),
        captures[2].parse().ok()?,
        captures[3].parse().ok()?,
    ))
}

/// Picks which file(s) to download: the primary model file matching `tag`
/// (or, when `tag` is `None`, the first of [`DEFAULT_TAG_PREFERENCE`] that
/// exists, falling further back to the first model file found at all), plus
/// every other shard belonging to that same multi-part model. Mirrors
/// llama.cpp's `find_best_model` + `get_split_files`.
pub(crate) fn select_files_to_download<'a>(
    files: &'a [RepoFile],
    tag: Option<&str>,
) -> Result<Vec<&'a RepoFile>> {
    let model_files: Vec<&RepoFile> = files.iter().filter(|f| is_model_gguf(&f.path)).collect();
    if model_files.is_empty() {
        bail!("no GGUF model files found in this repository");
    }

    let primary = match tag {
        Some(tag) => find_by_tag(&model_files, tag).ok_or_else(|| {
            anyhow!(
                "no file matching quant '{tag}'; available:{}",
                available_tags(&model_files)
            )
        })?,
        None => DEFAULT_TAG_PREFERENCE
            .iter()
            .find_map(|tag| find_by_tag(&model_files, tag))
            .or_else(|| first_primary_shard(&model_files))
            .ok_or_else(|| anyhow!("no downloadable model file found"))?,
    };

    let Some((prefix, _, total)) = shard_info(&primary.path) else {
        return Ok(vec![primary]);
    };
    let mut shards: Vec<(&RepoFile, u32)> = files
        .iter()
        .filter_map(|f| match shard_info(&f.path) {
            Some((p, index, t)) if p == prefix && t == total => Some((f, index)),
            _ => None,
        })
        .collect();
    shards.sort_by_key(|(_, index)| *index);
    Ok(shards.into_iter().map(|(f, _)| f).collect())
}

/// A file matches `tag` when the tag text appears in its path immediately
/// followed by `.` or `-` (so `"Q4_K_M"` matches `"model-Q4_K_M.gguf"` and
/// `"model-Q4_K_M-00001-of-00004.gguf"`, the same substring rule llama.cpp
/// uses), and it's shard 1 (or unsharded) — never a later shard on its own.
/// A trailing `.gguf` on the tag is ignored, so a filename copied from the
/// Hub (`"UD-Q4_K_XL.gguf"`, or the whole `"flint-v1.1-UD-Q4_K_XL.gguf"`)
/// names the file it was copied from.
fn find_by_tag<'a>(model_files: &[&'a RepoFile], tag: &str) -> Option<&'a RepoFile> {
    let tag_lower = tag.to_lowercase();
    let tag_lower = tag_lower.strip_suffix(".gguf").unwrap_or(&tag_lower);
    if tag_lower.is_empty() {
        return None;
    }
    model_files
        .iter()
        .find(|f| {
            let path_lower = f.path.to_lowercase();
            path_lower.match_indices(&tag_lower).any(|(index, _)| {
                matches!(
                    path_lower.as_bytes().get(index + tag_lower.len()),
                    Some(b'.') | Some(b'-')
                )
            }) && matches!(shard_info(&f.path), None | Some((_, 1, _)))
        })
        .copied()
}

fn first_primary_shard<'a>(model_files: &[&'a RepoFile]) -> Option<&'a RepoFile> {
    model_files
        .iter()
        .find(|f| matches!(shard_info(&f.path), None | Some((_, 1, _))))
        .copied()
}

/// The trailing quant tag of a (possibly sharded) path, e.g.
/// `"model-Q4_K_M-00001-of-00003.gguf"` -> `Some("Q4_K_M")` — mirrors
/// llama.cpp's `get_gguf_split_info`'s own `tag` field (shard suffix
/// stripped first, then the last `-`/`.`-delimited segment).
fn trailing_tag(path: &str) -> Option<String> {
    let prefix = match shard_info(path) {
        Some((prefix, _, _)) => prefix,
        None => path.strip_suffix(".gguf").unwrap_or(path).to_string(),
    };
    static TAG_SUFFIX: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    let pattern = TAG_SUFFIX.get_or_init(|| regex::Regex::new(r"[-.]([A-Za-z0-9_]+)$").unwrap());
    pattern.captures(&prefix).map(|c| c[1].to_uppercase())
}

/// The quantization's bit depth extracted from its tag, e.g. `"Q4_K_M"` ->
/// `4`, `"BF16"`/`"F16"` -> `16`, `"F32"` -> `32` — mirrors llama.cpp's
/// `extract_quant_bits` (first run of digits in the tag).
fn extract_quant_bits(path: &str) -> i64 {
    let Some(tag) = trailing_tag(path) else {
        return 0;
    };
    let digits: String = tag
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().unwrap_or(0)
}

/// Picks the best sibling GGUF whose path contains `keyword` (e.g.
/// `"mmproj"`) — preferring the deepest directory shared with `model_path`,
/// then the closest quantization bit-depth. Mirrors llama.cpp's own
/// `find_best_sibling`/`find_best_mmproj` exactly, so this selects the same
/// file llama-server's own `-hf` would auto-fetch anyway when it needs one.
fn find_best_sibling<'a>(
    files: &'a [RepoFile],
    model_path: &str,
    keyword: &str,
) -> Option<&'a RepoFile> {
    let model_parts: Vec<&str> = model_path.split('/').collect();
    let model_dir = &model_parts[..model_parts.len().saturating_sub(1)];
    let model_bits = extract_quant_bits(model_path);

    let mut best: Option<&RepoFile> = None;
    let mut best_depth = 0usize;
    let mut best_diff = i64::MAX;

    for f in files {
        let path_lower = f.path.to_lowercase();
        if !path_lower.ends_with(".gguf") || !path_lower.contains(keyword) {
            continue;
        }
        let sib_parts: Vec<&str> = f.path.split('/').collect();
        let sib_dir = &sib_parts[..sib_parts.len().saturating_sub(1)];

        let depth = model_dir
            .iter()
            .zip(sib_dir.iter())
            .take_while(|(a, b)| a == b)
            .count();
        if depth != sib_dir.len() {
            // sib_dir isn't a prefix of model_dir — not a valid sibling.
            continue;
        }

        let diff = (extract_quant_bits(&f.path) - model_bits).abs();
        if best.is_none() || depth > best_depth || (depth == best_depth && diff < best_diff) {
            best = Some(f);
            best_depth = depth;
            best_diff = diff;
        }
    }
    best
}

fn find_best_mmproj<'a>(files: &'a [RepoFile], model_path: &str) -> Option<&'a RepoFile> {
    find_best_sibling(files, model_path, "mmproj")
}

/// The quantizations of a multi-token-prediction head worth having, best
/// first — the same shape as [`DEFAULT_TAG_PREFERENCE`], and chosen for the
/// same kind of reason: a draft step is dominated by the output projection,
/// which is cheaper to execute at 8 bits than at 16, so the widest head is
/// both the largest file and the slowest drafter. A head outside this list
/// is still taken when nothing in it exists.
const MTP_TAG_PREFERENCE: &[&str] = &["Q8_0", "Q4_K_M"];

/// Picks the multi-token-prediction draft head to fetch alongside the model,
/// or `None` when the repository ships none.
///
/// **Not [`find_best_sibling`].** That one requires the sidecar's directory
/// to be a prefix of the model's, which is exactly what an MTP head is not:
/// the heads sit in their own `MTP/` folder while the model sits in a
/// per-quantization one, so the two directories share no prefix and a
/// sibling search finds nothing. A repository carries heads for one model,
/// so the whole listing is the right place to look — and there is nothing to
/// match a head against, which is why this takes no model path.
///
/// `shared-` heads win. They carry no token embedding and no output
/// projection of their own, borrowing the served model's — around 1.3 GB
/// less to download and hold, drafting identically. Among equals, the
/// preferred quantization, then the smaller file.
fn find_best_mtp(files: &[RepoFile]) -> Option<&RepoFile> {
    let heads: Vec<&RepoFile> = files.iter().filter(|f| is_mtp_head(&f.path)).collect();
    let rank = |f: &RepoFile| -> (bool, usize, u64) {
        let filename = f.path.rsplit('/').next().unwrap_or(&f.path).to_lowercase();
        let tag = trailing_tag(&f.path).unwrap_or_default();
        (
            // `false` sorts first, so the preferred half of each pair is the
            // negation of what is wanted.
            !filename.contains("shared-"),
            MTP_TAG_PREFERENCE
                .iter()
                .position(|t| *t == tag)
                .unwrap_or(MTP_TAG_PREFERENCE.len()),
            f.size,
        )
    };
    heads.into_iter().min_by_key(|f| rank(f))
}

/// Whether `path` names a multi-token-prediction draft head — the `mtp-`
/// prefix [`is_model_gguf`] excludes from being "the model". Public because
/// the listing keeps heads out of `list` by the same rule the download
/// fetched them by, so the two can never disagree about what a head is.
pub fn is_mtp_head(path: &str) -> bool {
    let filename = path.rsplit('/').next().unwrap_or(path).to_lowercase();
    filename.ends_with(".gguf") && filename.starts_with("mtp-")
}

/// Lists the quant tags found among `model_files`'s own filenames, shown in
/// an error when a requested `:quant` doesn't exist. A tag is what follows
/// the name every model file shares (`"flint-v1.1-"` in
/// `"flint-v1.1-UD-Q4_K_XL.gguf"` gives `"UD-Q4_K_XL"`), so each one listed
/// can be passed back as `:quant` as is, one per line. With a single file there is no
/// shared name to strip, and the last `-`/`.` segment is the tag.
fn available_tags(model_files: &[&RepoFile]) -> String {
    let stems: Vec<String> = model_files
        .iter()
        .filter_map(|f| {
            let name = f.path.rsplit('/').next()?;
            Some(match shard_info(name) {
                Some((prefix, _, _)) => prefix,
                None => name.strip_suffix(".gguf")?.to_string(),
            })
        })
        .collect();
    let shared = shared_name_len(&stems);
    let mut tags: Vec<String> = stems
        .iter()
        .filter_map(|stem| {
            let tag = match shared {
                Some(len) if len < stem.len() => &stem[len..],
                _ => &stem[stem.rfind(['-', '.'])? + 1..],
            };
            Some(tag.to_uppercase())
        })
        .collect();
    tags.sort();
    tags.dedup();
    if tags.is_empty() {
        " (none found)".to_string()
    } else {
        tags.iter().map(|tag| format!("\n  {tag}")).collect()
    }
}

/// The length of the name `stems` all begin with, ending just after a `-`
/// or `.` — `None` when there are fewer than two distinct stems or they
/// share no such name.
fn shared_name_len(stems: &[String]) -> Option<usize> {
    let first = stems.first()?;
    if stems.iter().all(|s| s == first) {
        return None;
    }
    let common = stems.iter().skip(1).fold(first.len(), |len, stem| {
        first
            .bytes()
            .zip(stem.bytes())
            .take(len)
            .take_while(|(a, b)| a.eq_ignore_ascii_case(b))
            .count()
    });
    let common = first.floor_char_boundary(common);
    first[..common].rfind(['-', '.']).map(|index| index + 1)
}

/// Percent-encodes a repo-relative path for use in a URL, leaving `/`
/// itself unescaped (each segment is encoded, the separators are not).
fn urlencode_path(path: &str) -> String {
    path.split('/')
        .map(percent_encode)
        .collect::<Vec<_>>()
        .join("/")
}

fn percent_encode(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// One file still needing a fetch, everything [`download_with_resume`]
/// needs to run independently of the others on its own thread: `label` is
/// shown in progress text (the repo-relative path), `slot` is which line of
/// the [`ProgressBoard`] this file reports on — its 0-based position among
/// *every* selected file, not among the ones being fetched, so a file
/// skipped as already downloaded still owns its own line.
struct DownloadTask {
    label: String,
    url: String,
    blob_path: PathBuf,
    size: u64,
    /// What the finished file has to hash to; `None` only for a timed probe,
    /// which throws away what it fetched.
    digest: Option<Digest>,
    slot: usize,
}

/// Where one file is in its own download, which is what its line on the
/// [`ProgressBoard`] says. A file that hasn't started yet is [`Queued`], not
/// blank: only so many connections run at once, so a
/// 34-shard model otherwise showed a couple of dozen empty lines between the
/// handful actually in flight.
///
/// [`Queued`]: SlotState::Queued
#[derive(Clone, Copy)]
enum SlotState {
    /// Already on disk at the right size, so this run never fetches it. Reads
    /// exactly like [`Done`] — from the outside a file that's on disk is
    /// downloaded, however it got there — and is a state of its own only so
    /// non-interactive output can log these up front, since they never pass
    /// through [`ProgressBoard::update`].
    ///
    /// [`Done`]: SlotState::Done
    Skipped,
    Queued,
    /// Being fetched. How far along is [`Slot::downloaded`], not part of the
    /// state — a failed attempt waiting to be retried is still this state,
    /// with `retry` set, since it's the same file with the same bytes on
    /// disk, and the retry resumes from them rather than starting over.
    Downloading {
        retry: Option<Retry>,
    },
    /// All of it on disk, and being held against its digest.
    Verifying {
        verified: u64,
    },
    Done,
}

/// An attempt that failed and is waiting out [`DOWNLOAD_RETRY_DELAY`] before
/// the next one.
#[derive(Clone, Copy)]
struct Retry {
    attempt: u32,
    secs: u64,
}

/// One file's line on the board: everything needed to render it, so the
/// board never has to parse text it printed earlier to know what a file is
/// doing. Every selected file has one, including the skipped ones — a
/// `[35/35]` that scrolls past above the board is a file the user then has
/// to go looking for.
struct Slot {
    label: String,
    /// This file's real size, from the repository listing (an LFS object's
    /// own size for the files that matter here) — never anything measured on
    /// disk.
    size: u64,
    /// How many of those bytes are on disk right now: whatever an interrupted
    /// earlier run left in the `.part` to begin with, then the running count
    /// as this run streams it, and `size` once it's complete. Bytes, not a
    /// percentage, because `Total` subtracts them from the real total — a
    /// per-file percentage would round away up to a gigabyte a shard.
    downloaded: u64,
    state: SlotState,
}

impl Slot {
    fn line(&self, index: usize, total: usize) -> String {
        let Slot { label, state, .. } = self;
        let percent = self.percent();
        match state {
            // A file waiting on a thread with nothing on disk yet is just
            // queued; one that a previous run got partway through says how
            // far, since that's already progress against the total.
            SlotState::Queued if self.downloaded == 0 => {
                format!("Queued {label} [{index}/{total}]")
            }
            SlotState::Queued => format!("Queued {label}: {percent}% [{index}/{total}]"),
            SlotState::Downloading { retry: None } => {
                format!("Downloading {label}: {percent}% [{index}/{total}]")
            }
            SlotState::Downloading {
                retry: Some(Retry { attempt, secs }),
            } => format!(
                "Downloading {label}: {percent}% (retry {attempt}/{DOWNLOAD_RETRIES} in {secs}s) [{index}/{total}]"
            ),
            SlotState::Verifying { verified } => {
                let percent = (verified * 100)
                    .checked_div(self.size)
                    .unwrap_or(0)
                    .min(100);
                format!("Verifying {label}: {percent}% [{index}/{total}]")
            }
            SlotState::Done | SlotState::Skipped => {
                format!("Downloaded {label}: 100% [{index}/{total}]")
            }
        }
    }

    /// This file's own progress, for its own line — its bytes on disk against
    /// its real size.
    fn percent(&self) -> u64 {
        (self.downloaded * 100)
            .checked_div(self.size)
            .unwrap_or(0)
            .min(100)
    }
}

/// Tracks one in-place-updating terminal line per file being downloaded, so
/// several can report progress at once without their redraws clobbering each
/// other. A single [`Mutex`] around the whole board (rather than one per
/// line) means each update is an atomic "set this file's state, then redraw
/// every line" — no interleaving of two threads' writes.
struct ProgressBoard {
    /// One per selected file, in the order they were selected — the shards
    /// in shard order, then a bundled `mmproj` last — so a line's position
    /// in the block is also its `[index/total]`.
    slots: Vec<Slot>,
    /// How many lines the previous draw actually wrote, and so how far up the
    /// cursor has to move to overwrite them. Zero before the first draw,
    /// which must not move up at all — there's nothing above it yet.
    drawn: usize,
    /// Whether progress is being drawn to a terminal at all. Piped or
    /// redirected output gets one plain line per *completed* file instead:
    /// cursor movement means nothing in a file, and a redraw per percent per
    /// shard would bury the log in thousands of lines.
    interactive: bool,
    /// When this run started, for the `Total` line's ETA.
    started: std::time::Instant,
    /// Bytes this run has actually pulled off the network, counted as they're
    /// read. The ETA divides by *this*, not by how much of the model is now
    /// complete: a file already on disk, and the bytes a resumed `.part`
    /// contributes the moment its first percentage lands, are progress this
    /// run never spent any time on. Crediting them to its first seconds
    /// projected a download speed nothing had reached — a 1.4 TiB model
    /// resuming from a third of a terabyte read as minutes remaining.
    ///
    /// An atomic rather than a plain field: it's incremented per 64 KiB chunk
    /// by every download thread at once, which would otherwise mean taking
    /// the board's mutex thousands of times a second.
    transferred: Arc<AtomicU64>,
    /// Set when the caller wants the state as data rather than as output
    /// (see [`DownloadProgress`]). Its presence turns *all* printing off,
    /// interactive and logged alike: the one caller that passes it is a
    /// running server, where the in-place redraws would be escape-sequence
    /// noise and the per-file log lines would go somewhere nobody is
    /// watching.
    sink: Option<Arc<DownloadProgress>>,
}

impl ProgressBoard {
    fn new(slots: Vec<Slot>, sink: Option<Arc<DownloadProgress>>) -> Self {
        Self {
            slots,
            drawn: 0,
            interactive: sink.is_none() && std::io::stdout().is_terminal(),
            started: std::time::Instant::now(),
            transferred: Arc::new(AtomicU64::new(0)),
            sink,
        }
    }

    /// Hands the sink, if there is one, everything its holder could want to
    /// know right now. Called from every state change (via [`Self::update`])
    /// and from the one up-front [`Self::draw`], so a poll never sees a
    /// board older than the last transition.
    fn publish(&self) {
        let Some(sink) = &self.sink else { return };
        let elapsed = self.started.elapsed();
        let total_bytes: u64 = self.slots.iter().map(|s| s.size).sum();
        let done_bytes: u64 = self.slots.iter().map(|s| s.downloaded).sum();
        sink.publish(DownloadSnapshot {
            files: self
                .slots
                .iter()
                .map(|slot| DownloadFile {
                    label: slot.label.clone(),
                    size: slot.size,
                    downloaded: slot.downloaded,
                    state: match slot.state {
                        SlotState::Skipped | SlotState::Done => "done",
                        SlotState::Queued => "queued",
                        SlotState::Downloading { retry: None } => "downloading",
                        SlotState::Downloading { retry: Some(_) } => "retrying",
                        SlotState::Verifying { .. } => "verifying",
                    },
                    verified: match slot.state {
                        SlotState::Verifying { verified } => Some(verified),
                        _ => None,
                    },
                    retry: match slot.state {
                        SlotState::Downloading {
                            retry: Some(Retry { attempt, .. }),
                        } => Some(attempt),
                        _ => None,
                    },
                })
                .collect(),
            total_bytes,
            done_bytes,
            percent: (done_bytes * 100).checked_div(total_bytes).unwrap_or(0),
            eta_secs: self
                .eta(done_bytes, total_bytes, elapsed)
                .map(|eta| eta.as_secs()),
        });
    }

    /// `slot` now has `downloaded` of its bytes on disk and is streaming —
    /// which also clears any retry marker the line was carrying, since bytes
    /// are moving again.
    fn progress(&mut self, slot: usize, downloaded: u64) {
        self.slots[slot].downloaded = downloaded;
        self.update(slot, SlotState::Downloading { retry: None });
    }

    /// `slot`'s file is all on disk, and `verified` of its bytes are checked.
    fn verifying(&mut self, slot: usize, verified: u64) {
        self.slots[slot].downloaded = self.slots[slot].size;
        self.update(slot, SlotState::Verifying { verified });
    }

    /// `slot`'s file is complete: all of its real size is on disk, and is
    /// what the Hub published.
    fn finished(&mut self, slot: usize) {
        self.slots[slot].downloaded = self.slots[slot].size;
        self.update(slot, SlotState::Done);
    }

    /// Moves `slot` to `state` and redraws every line, so the whole board
    /// is one flush behind whatever just changed.
    fn update(&mut self, slot: usize, state: SlotState) {
        self.slots[slot].state = state;
        self.publish();
        if self.sink.is_some() {
            return;
        }
        if !self.interactive {
            // A file finishing, and a download stalling into a retry, are the
            // only two transitions worth a line in a log — the percentages in
            // between would be thousands of them.
            let worth_logging = matches!(
                state,
                SlotState::Done | SlotState::Downloading { retry: Some(_), .. }
            );
            if worth_logging {
                println!("{}", self.slots[slot].line(slot + 1, self.slots.len()));
            }
            return;
        }
        self.draw();
    }

    /// Marks `slot`'s attempt as failed and waiting `secs` before the next
    /// one. Its bytes on disk are untouched — the retry resumes from them
    /// rather than restarting the file — so the line keeps its percentage.
    fn set_retry(&mut self, slot: usize, attempt: u32, secs: u64) {
        self.update(
            slot,
            SlotState::Downloading {
                retry: Some(Retry { attempt, secs }),
            },
        );
    }

    /// Writes the whole board and flushes it. Called once before any file
    /// starts — so every file queued for this run is on screen from the
    /// outset rather than appearing only as a thread frees up — and again on
    /// every state change after that.
    fn draw(&mut self) {
        self.publish();
        if self.sink.is_some() {
            return;
        }
        if !self.interactive {
            // Only ever reached by the single up-front call — `update`
            // returns before drawing when output isn't a terminal. Files
            // already on disk never reach `update` at all, so this is where
            // they're logged.
            for (i, slot) in self.slots.iter().enumerate() {
                if matches!(slot.state, SlotState::Skipped) {
                    println!("{}", slot.line(i + 1, self.slots.len()));
                }
            }
            return;
        }
        let frame = self.frame(
            terminal_rows().map_or(usize::MAX, |rows| rows.saturating_sub(1)),
            self.started.elapsed(),
        );
        let mut out = std::io::stdout();
        if self.drawn > 0 {
            // Move the cursor back up to the first line so every line below
            // gets overwritten rather than appended below the last draw.
            write!(out, "\x1b[{}A", self.drawn).ok();
        }
        for line in &frame {
            // \x1b[2K clears the line first — a shorter new line (e.g. once
            // a percentage's digit count shrinks, which can't happen here,
            // but also just a differently-sized final "Downloaded" message)
            // otherwise leaves stray trailing characters from the old one.
            writeln!(out, "\r\x1b[2K{line}").ok();
        }
        if frame.len() < self.drawn {
            // The frame just got shorter — the terminal was resized down to
            // where only the aggregate line fits. Erase everything below the
            // cursor, or the tail of the taller previous draw stays on screen
            // forever, frozen at whatever it last said.
            write!(out, "\x1b[J").ok();
        }
        self.drawn = frame.len();
        out.flush().ok();
    }

    /// The block of lines to draw, given how many rows there is `room` to
    /// draw into: one line per file, every file, so nothing being downloaded
    /// is invisible, closed by a `Total` line for the run as a whole.
    ///
    /// The one case that can't have them all is a terminal with fewer rows
    /// than there are files — redrawing in place needs the whole block to
    /// stay on screen, since a block that scrolls off the top can't be moved
    /// back up to, and the redraws would smear down the screen instead. There
    /// the per-file lines drop away and the `Total` line stands alone: it's
    /// the one line that still accounts for every file.
    fn frame(&self, room: usize, elapsed: std::time::Duration) -> Vec<String> {
        let total = self.slots.len();
        let mut lines: Vec<String> = self
            .slots
            .iter()
            .enumerate()
            .map(|(i, slot)| slot.line(i + 1, total))
            .collect();
        lines.push(self.total_line(elapsed));
        if lines.len() <= room {
            return lines;
        }
        vec![self.total_line(elapsed)]
    }

    /// The run as a whole on one line: bytes on disk against the real total
    /// (so a 5 GiB shard half fetched counts for more than a finished
    /// 200 MiB one), how the files themselves are spread across
    /// done/active/queued, and an ETA once there's enough of a download rate
    /// to project one from.
    fn total_line(&self, elapsed: std::time::Duration) -> String {
        let total_bytes: u64 = self.slots.iter().map(|s| s.size).sum();
        let done_bytes: u64 = self.slots.iter().map(|s| s.downloaded).sum();
        let percent = (done_bytes * 100).checked_div(total_bytes).unwrap_or(0);
        let done = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, SlotState::Done | SlotState::Skipped))
            .count();
        let queued = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, SlotState::Queued))
            .count();
        let active = self.slots.len() - done - queued;
        let eta = match self.eta(done_bytes, total_bytes, elapsed) {
            Some(eta) => format!(", ETA {}", format_eta(eta)),
            None => String::new(),
        };
        format!(
            "Total {percent}%: {done}/{} files ({} of {}), {active} active, {queued} queued{eta}",
            self.slots.len(),
            crate::format::format_bytes(done_bytes),
            crate::format::format_bytes(total_bytes),
        )
    }

    /// How long the bytes still outstanding — every file's, queued ones
    /// included — should take at the rate this run has actually transferred
    /// at. `None` until there's something to extrapolate from (the first
    /// seconds of a run project wildly) and once there's nothing left.
    fn eta(
        &self,
        done_bytes: u64,
        total_bytes: u64,
        elapsed: std::time::Duration,
    ) -> Option<std::time::Duration> {
        const MIN_ELAPSED: std::time::Duration = std::time::Duration::from_secs(5);

        let remaining = total_bytes.checked_sub(done_bytes).filter(|r| *r > 0)?;
        let transferred = self.transferred.load(Ordering::Relaxed);
        if elapsed < MIN_ELAPSED || transferred == 0 {
            return None;
        }
        let per_second = transferred as f64 / elapsed.as_secs_f64();
        Some(std::time::Duration::from_secs_f64(
            remaining as f64 / per_second,
        ))
    }
}

/// An ETA as `2h:05m`, or just `23m` under an hour — a download measured
/// in seconds isn't worth a number, so anything under a minute is `<1m`.
fn format_eta(eta: std::time::Duration) -> String {
    let minutes = eta.as_secs() / 60;
    match (minutes / 60, minutes % 60) {
        (0, 0) => "<1m".to_string(),
        (0, minutes) => format!("{minutes}m"),
        (hours, minutes) => format!("{hours}h:{minutes:02}m"),
    }
}

/// Refuses a download that wouldn't fit: `needed` bytes to write into `dir`,
/// with `available` bytes free there (`None` where the platform can't say,
/// which passes — an unanswerable question is not a reason to refuse work
/// that may well fit).
///
/// The margin is deliberately none: this catches the download that can't
/// possibly fit, not the one that fits with little to spare. Anything else
/// writing to the same filesystem meanwhile is beyond what a check before
/// the fact can promise.
fn check_space(dir: &Path, needed: u64, available: Option<u64>) -> Result<()> {
    let Some(available) = available else {
        return Ok(());
    };
    if needed <= available {
        return Ok(());
    }
    bail!(
        "not enough free space in {}: {} needed, {} free (short by {})",
        dir.display(),
        crate::format::format_bytes(needed),
        crate::format::format_bytes(available),
        crate::format::format_bytes(needed - available),
    )
}

/// Where a blob's partial download lives until it's complete. Blob filenames
/// are bare content hashes with no extension of their own for
/// `Path::with_extension` to replace, so just append directly.
fn part_path(blob: &Path) -> PathBuf {
    PathBuf::from(format!("{}.part", blob.display()))
}

/// The terminal's height in rows, or `None` when output isn't a terminal at
/// all (nothing to fit the board into).
fn terminal_rows() -> Option<usize> {
    terminal_size::terminal_size().map(|(_, terminal_size::Height(rows))| usize::from(rows))
}

/// How much of a file one request fetches. Every file is cut into pieces of
/// this size and every piece is a ranged request of its own, so a single
/// large GGUF streams over several connections at once rather than one —
/// a CDN caps what one connection carries well below what a fast link can
/// take. Large enough that the request (and the Hub's redirect) in front of
/// each piece costs nothing next to its transfer; small enough that an
/// interrupted run loses little, since a piece is recorded only once whole.
const DOWNLOAD_CHUNK: u64 = 64 * 1024 * 1024;

/// How many connections a download keeps open when
/// `ORANGU_DOWNLOAD_CONNECTIONS` does not say: enough to fill a link several
/// times what one connection to the Hub carries, few enough to stay polite.
const DEFAULT_DOWNLOAD_CONNECTIONS: usize = 8;
const MAX_DOWNLOAD_CONNECTIONS: usize = 64;

/// How many requests a download runs at once, across every file it fetches:
/// `ORANGU_DOWNLOAD_CONNECTIONS` when set to a positive number, else
/// [`DEFAULT_DOWNLOAD_CONNECTIONS`]. A link one connection already fills
/// gains nothing from more; `1` fetches one piece at a time.
fn download_connections() -> usize {
    std::env::var("ORANGU_DOWNLOAD_CONNECTIONS")
        .ok()
        .and_then(|value| value.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(DEFAULT_DOWNLOAD_CONNECTIONS)
        .min(MAX_DOWNLOAD_CONNECTIONS)
}

/// The size of the buffer a piece is read into and written out of: whole
/// megabytes per `write`, rather than whatever a TLS record happened to
/// carry.
const DOWNLOAD_BUFFER: usize = 1024 * 1024;

/// How often a piece in flight notes how far it has got, so an interrupted
/// run loses at most this much of each piece rather than all of it — with
/// several connections streaming, every one of them is partway through a
/// piece nearly all the time.
const DOWNLOAD_CHECKPOINT: u64 = 8 * 1024 * 1024;

/// Beside a blob's `.part`, how far each of its pieces has got — `<piece>
/// <bytes>` a line, appended as they land, the furthest one counting — so a
/// later run fetches only the rest.
fn chunks_path(blob: &Path) -> PathBuf {
    PathBuf::from(format!("{}.part.chunks", blob.display()))
}

/// The byte range `[start, end)` of piece `chunk` of a `size`-byte file.
fn chunk_range(chunk: u64, size: u64, chunk_size: u64) -> (u64, u64) {
    let start = chunk * chunk_size;
    (start, (start + chunk_size).min(size))
}

/// How many bytes from the start of each piece of a `size`-byte blob are
/// already on disk in its `.part`.
///
/// What the record says, or — for a `.part` with no record, which an earlier
/// version wrote front to back by appending — whatever lies inside it. Either
/// way only within the `.part`'s actual length: a record whose `.part` has
/// gone, or was never sized, vouches for nothing.
fn chunk_progress(blob: &Path, size: u64, chunk_size: u64) -> Vec<u64> {
    let count = size.div_ceil(chunk_size);
    let Ok(len) = fs::metadata(part_path(blob)).map(|m| m.len()) else {
        return vec![0; count as usize];
    };
    let on_disk = |chunk: u64, bytes: u64| {
        let (start, end) = chunk_range(chunk, size, chunk_size);
        bytes.min(end - start).min(len.saturating_sub(start))
    };
    match fs::read_to_string(chunks_path(blob)) {
        Ok(record) => {
            let mut progress = vec![0; count as usize];
            for line in record.lines() {
                let Some((chunk, bytes)) = line.trim().split_once(' ') else {
                    continue;
                };
                let (Ok(chunk), Ok(bytes)) = (chunk.parse::<u64>(), bytes.parse::<u64>()) else {
                    continue;
                };
                if chunk < count {
                    let slot = &mut progress[chunk as usize];
                    *slot = (*slot).max(on_disk(chunk, bytes));
                }
            }
            progress
        }
        Err(_) => (0..count).map(|chunk| on_disk(chunk, u64::MAX)).collect(),
    }
}

/// How much of the blob at `blob` an earlier run already left on disk, as
/// [`chunk_progress`] counts it — what this run resumes from rather than
/// re-fetches.
fn resumed_bytes(blob: &Path, size: u64) -> u64 {
    chunk_progress(blob, size, DOWNLOAD_CHUNK).iter().sum()
}

/// One file of a [`download_all`] run, opened for its pieces to be written
/// into: its `.part` sized in full, its record of how far each piece has
/// got, and the counters every connection working on it shares.
struct PartFile<'a> {
    task: &'a DownloadTask,
    part: PathBuf,
    record: Mutex<Option<fs::File>>,
    /// The pieces still to fetch, in file order, each with how many of its
    /// bytes are already on disk.
    pending: Vec<(u64, u64)>,
    /// Pieces not yet complete; whoever completes the last finalizes it.
    remaining: AtomicU64,
    /// Bytes on disk, the resumed ones included — this file's board line.
    downloaded: AtomicU64,
    /// The whole percentage last put on the board, so a redraw happens per
    /// percent rather than per buffer.
    reported: AtomicU64,
    /// When to stop fetching, part-way or not — set only by a timed probe.
    deadline: Option<std::time::Instant>,
}

impl<'a> PartFile<'a> {
    /// Sizes `task`'s `.part` to the whole file — sparse where nothing is
    /// written yet — after first making sure its record says what is already
    /// there: a `.part` an earlier version wrote by appending has no record,
    /// and once sized in full its length would no longer say how far it got.
    fn open(
        task: &'a DownloadTask,
        chunk_size: u64,
        deadline: Option<std::time::Instant>,
    ) -> Result<Self> {
        let part = part_path(&task.blob_path);
        let record_path = chunks_path(&task.blob_path);
        let progress = chunk_progress(&task.blob_path, task.size, chunk_size);
        let listed: String = progress
            .iter()
            .enumerate()
            .filter(|(_, bytes)| **bytes > 0)
            .map(|(chunk, bytes)| format!("{chunk} {bytes}\n"))
            .collect();
        fs::write(&record_path, listed)
            .with_context(|| format!("failed to write {}", record_path.display()))?;
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&part)
            .with_context(|| format!("failed to open {}", part.display()))?;
        file.set_len(task.size)
            .with_context(|| format!("failed to size {}", part.display()))?;
        let record = OpenOptions::new()
            .append(true)
            .open(&record_path)
            .with_context(|| format!("failed to open {}", record_path.display()))?;
        let pending: Vec<(u64, u64)> = (0..progress.len() as u64)
            .map(|chunk| (chunk, progress[chunk as usize]))
            .filter(|&(chunk, bytes)| {
                let (start, end) = chunk_range(chunk, task.size, chunk_size);
                bytes < end - start
            })
            .collect();
        Ok(Self {
            task,
            part,
            record: Mutex::new(Some(record)),
            remaining: AtomicU64::new(pending.len() as u64),
            pending,
            downloaded: AtomicU64::new(progress.iter().sum()),
            reported: AtomicU64::new(u64::MAX),
            deadline,
        })
    }

    /// Puts this file's byte count on its board line, but only when that
    /// moves it to a new whole percent: the board redraws every line on
    /// every update. Read under the board's lock, so two connections
    /// reporting at once can never put the smaller count up last.
    fn report(&self, board: &Mutex<ProgressBoard>, force: bool) {
        let size = self.task.size.max(1);
        let percent = (self.downloaded.load(Ordering::Relaxed) * 100 / size).min(100);
        if self.reported.swap(percent, Ordering::Relaxed) != percent || force {
            let mut board = board.lock().unwrap();
            board.progress(self.task.slot, self.downloaded.load(Ordering::Relaxed));
        }
    }

    /// Records that the first `bytes` of piece `chunk` are on disk. Called
    /// only after they are written, so the record never runs ahead of the
    /// `.part`.
    fn note(&self, chunk: u64, bytes: u64) -> Result<()> {
        if let Some(record) = self.record.lock().unwrap().as_mut() {
            writeln!(record, "{chunk} {bytes}").with_context(|| {
                format!(
                    "failed to write {}",
                    chunks_path(&self.task.blob_path).display()
                )
            })?;
        }
        Ok(())
    }

    /// Notes piece `chunk` (`len` bytes) as complete — on disk first, so a
    /// run that dies now still has it — and, if it was the last one,
    /// finalizes the file.
    fn complete(&self, chunk: u64, len: u64, board: &Mutex<ProgressBoard>) -> Result<()> {
        self.note(chunk, len)?;
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.finalize(board)?;
        }
        Ok(())
    }

    /// Moves the complete `.part` into place as the blob and drops its record,
    /// once it is what the Hub published. If it is not, both are deleted:
    /// which piece is wrong is unknown, so there is nothing to resume from.
    fn finalize(&self, board: &Mutex<ProgressBoard>) -> Result<()> {
        // Closed before it's removed: Windows refuses to delete an open file.
        drop(self.record.lock().unwrap().take());
        self.verify(board)?;
        fs::rename(&self.part, &self.task.blob_path)
            .with_context(|| format!("failed to finalize {}", self.task.blob_path.display()))?;
        fs::remove_file(chunks_path(&self.task.blob_path)).ok();
        board.lock().unwrap().finished(self.task.slot);
        Ok(())
    }

    fn verify(&self, board: &Mutex<ProgressBoard>) -> Result<()> {
        let Some(digest) = &self.task.digest else {
            return Ok(());
        };
        let label = &self.task.label;
        board.lock().unwrap().verifying(self.task.slot, 0);
        let mut shown = 0;
        // Outside the board's lock but for the redraw, one per percent, so
        // the other files go on downloading meanwhile.
        let matches = digest.matches(&self.part, &mut |verified| {
            let percent = verified * 100 / self.task.size.max(1);
            if percent != shown {
                shown = percent;
                board.lock().unwrap().verifying(self.task.slot, verified);
            }
        })?;
        if matches {
            return Ok(());
        }
        fs::remove_file(&self.part)
            .with_context(|| format!("failed to delete {}", self.part.display()))?;
        fs::remove_file(chunks_path(&self.task.blob_path)).ok();
        bail!(
            "{label} does not match the {} the Hub lists for it; the download was damaged on \
             the way or on this disk and has been deleted, so download it again",
            digest.name()
        );
    }
}

/// Downloads every task, each cut into [`DOWNLOAD_CHUNK`] pieces fetched over
/// [`download_connections`] connections at once — shared by every file
/// rather than per file, so a model with dozens of shards doesn't open
/// hundreds of simultaneous connections, and a single-file model still gets
/// all of them. Pieces are taken in file order, so the files complete about
/// one after another rather than all near the end.
///
/// Each file reports into its own line of the shared `board` (which already
/// has a line for every selected file, this run's tasks and the files it had
/// nothing to do among them) so every file's progress stays visible at once
/// until all are done. Returns the first error encountered, if any; pieces
/// already in flight still run to completion, and how far every piece got is
/// recorded, so a later run only re-fetches what is actually missing.
fn download_all(
    client: &reqwest::blocking::Client,
    tasks: &[DownloadTask],
    token: Option<&str>,
    board: &Mutex<ProgressBoard>,
) -> Result<()> {
    download_chunked(
        client,
        tasks,
        token,
        board,
        DOWNLOAD_CHUNK,
        download_connections(),
        None,
    )
}

fn download_chunked(
    client: &reqwest::blocking::Client,
    tasks: &[DownloadTask],
    token: Option<&str>,
    board: &Mutex<ProgressBoard>,
    chunk_size: u64,
    connections: usize,
    deadline: Option<std::time::Instant>,
) -> Result<()> {
    let files = tasks
        .iter()
        .map(|task| PartFile::open(task, chunk_size, deadline))
        .collect::<Result<Vec<_>>>()?;
    // An empty file, or one an earlier run got all of without moving into
    // place, has no piece to fetch and so no connection to finalize it.
    for file in files.iter().filter(|f| f.pending.is_empty()) {
        file.finalize(board)?;
    }
    let pieces: Vec<(&PartFile, u64, u64)> = files
        .iter()
        .flat_map(|file| {
            file.pending
                .iter()
                .map(move |&(chunk, already)| (file, chunk, already))
        })
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    // Taken once: every connection adds to it per buffer without going
    // anywhere near the board's mutex.
    let transferred = board.lock().unwrap().transferred.clone();
    std::thread::scope(|scope| {
        for _ in 0..connections.min(pieces.len()) {
            scope.spawn(|| {
                while failed.lock().unwrap().is_none() && !past(deadline) {
                    let Some(&(file, chunk, already)) =
                        pieces.get(next.fetch_add(1, Ordering::Relaxed))
                    else {
                        break;
                    };
                    let (start, end) = chunk_range(chunk, file.task.size, chunk_size);
                    let result = fetch_chunk(
                        client,
                        file,
                        chunk,
                        (start, end),
                        already,
                        token,
                        board,
                        &transferred,
                    )
                    .and_then(|()| file.complete(chunk, end - start, board));
                    match result {
                        Err(err) if err.is::<Stopped>() => break,
                        Err(err) => {
                            failed.lock().unwrap().get_or_insert(err);
                        }
                        Ok(()) => {}
                    }
                }
            });
        }
    });
    match failed.into_inner().unwrap() {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

/// How many times a single piece is retried after a transient failure (a
/// dropped connection, a rate limit, a truncated stream) before giving up.
/// A large multi-shard model streams for long enough that at least one piece
/// hitting a blip is the norm, not the exception; each retry resumes from
/// the last byte written rather than restarting the piece.
const DOWNLOAD_RETRIES: u32 = 8;
/// The wait before the first retry, doubling with each one after up to
/// [`DOWNLOAD_RETRY_MAX_DELAY`]: a blip is over in a second and costs only
/// that, while a Hub that is really struggling still gets minutes to recover
/// before the download gives up.
const DOWNLOAD_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(1);
const DOWNLOAD_RETRY_MAX_DELAY: std::time::Duration = std::time::Duration::from_secs(30);

/// How long to wait before retry `attempt` (1-based).
fn retry_delay(attempt: u32) -> std::time::Duration {
    DOWNLOAD_RETRY_DELAY
        .saturating_mul(1 << (attempt - 1).min(16))
        .min(DOWNLOAD_RETRY_MAX_DELAY)
}

/// Why a piece stopped short on purpose: its run's deadline passed. Not a
/// failure — never retried, never reported.
#[derive(Debug)]
struct Stopped;

impl std::fmt::Display for Stopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("stopped at the deadline")
    }
}

impl std::error::Error for Stopped {}

fn past(deadline: Option<std::time::Instant>) -> bool {
    deadline.is_some_and(|deadline| std::time::Instant::now() >= deadline)
}

/// A file on the Hub to time downloads against — what `orangu-bench
/// --download-probe` fetches, resolved once rather than per point.
pub struct ProbeTarget {
    pub repo: String,
    pub path: String,
    pub size: u64,
    url: String,
    token: Option<String>,
}

/// Resolves `spec` — `<user>/<repo>:<path>`, the file's path inside the
/// repository — to a [`ProbeTarget`] at the repository's current commit.
pub fn probe_target(spec: &str) -> Result<ProbeTarget> {
    let (repo, path) = split_repo_tag(spec)?;
    let path = path.with_context(|| format!("{spec} names no file: want <user>/<repo>:<path>"))?;
    let client = build_client(None)?;
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let commit = resolve_commit(&client, &repo, token.as_deref())?;
    let files = list_repo_files(&client, &repo, &commit, token.as_deref())?;
    let file = files
        .iter()
        .find(|f| f.path == path)
        .ok_or_else(|| anyhow!("{repo} has no file {path}"))?;
    Ok(ProbeTarget {
        url: format!(
            "{HUB_ENDPOINT}/{repo}/resolve/{commit}/{}",
            urlencode_path(&path)
        ),
        size: file.size,
        repo,
        path,
        token,
    })
}

/// Downloads `target` for at most `window` the way `orangu-server download`
/// would — the same pieces, the same connections, written into `dir` — then
/// throws away what it wrote. Returns how many bytes arrived and how long
/// that took: the window, or less when the whole file arrived first.
pub fn probe_download(
    target: &ProbeTarget,
    dir: &Path,
    connections: usize,
    window: std::time::Duration,
) -> Result<(u64, std::time::Duration)> {
    let blob_path = dir.join(format!("orangu-download-probe-{}", std::process::id()));
    let clear = || {
        for path in [
            blob_path.clone(),
            part_path(&blob_path),
            chunks_path(&blob_path),
        ] {
            fs::remove_file(path).ok();
        }
    };
    // Never resumed: each point starts from nothing, or it would be timing
    // the bytes the previous one left.
    clear();
    let task = DownloadTask {
        label: target.path.clone(),
        url: target.url.clone(),
        blob_path: blob_path.clone(),
        size: target.size,
        digest: None,
        slot: 0,
    };
    let slots = vec![Slot {
        label: task.label.clone(),
        size: task.size,
        downloaded: 0,
        state: SlotState::Queued,
    }];
    // A sink, so the board stays quiet: the bench prints its own table.
    let board = Mutex::new(ProgressBoard::new(
        slots,
        Some(Arc::new(DownloadProgress::default())),
    ));
    let transferred = board.lock().unwrap().transferred.clone();
    let client = build_client(None)?;
    let started = std::time::Instant::now();
    let result = download_chunked(
        &client,
        &[task],
        target.token.as_deref(),
        &board,
        DOWNLOAD_CHUNK,
        connections.clamp(1, MAX_DOWNLOAD_CONNECTIONS),
        Some(started + window),
    );
    let elapsed = started.elapsed();
    clear();
    result?;
    Ok((transferred.load(Ordering::Relaxed), elapsed))
}

/// Fetches piece `chunk` of `file` — bytes `[start, end)`, the first
/// `already` of them on disk from an earlier run — into its place in the
/// `.part`, retrying a failed attempt quietly up to [`DOWNLOAD_RETRIES`]
/// times with [`retry_delay`] between tries — each picking up at the last
/// byte the one before wrote. The retry status shows in place on the file's
/// own progress line rather than scrolling new output, so a stall stays
/// visible without becoming noise. Only once every retry is exhausted does
/// the error propagate and fail the whole command.
#[allow(clippy::too_many_arguments)]
fn fetch_chunk(
    client: &reqwest::blocking::Client,
    file: &PartFile,
    chunk: u64,
    (start, end): (u64, u64),
    already: u64,
    token: Option<&str>,
    board: &Mutex<ProgressBoard>,
    transferred: &AtomicU64,
) -> Result<()> {
    let mut written = already;
    let mut attempt = 0;
    file.report(board, true);
    loop {
        match fetch_chunk_attempt(
            client,
            file,
            chunk,
            start,
            end,
            token,
            board,
            transferred,
            &mut written,
        ) {
            Ok(()) => return Ok(()),
            Err(err) if err.is::<Stopped>() => return Err(err),
            Err(_) if attempt < DOWNLOAD_RETRIES => {
                attempt += 1;
                let delay = retry_delay(attempt);
                board
                    .lock()
                    .unwrap()
                    .set_retry(file.task.slot, attempt, delay.as_secs());
                std::thread::sleep(delay);
            }
            Err(err) => return Err(err),
        }
    }
}

/// One attempt at the rest of piece `chunk` of `file` — bytes `[start, end)`,
/// the first `written` of them already on disk: a ranged request whose body
/// is written where it belongs, a megabyte at a time, with `written` advanced
/// only past what is actually written — so the retry after a failure resumes
/// exactly there — and noted in the record every [`DOWNLOAD_CHECKPOINT`], so
/// the next run does too. A server that ignores the range and sends the
/// whole file still works, by skipping to where the piece resumes.
#[allow(clippy::too_many_arguments)]
fn fetch_chunk_attempt(
    client: &reqwest::blocking::Client,
    file: &PartFile,
    chunk: u64,
    start: u64,
    end: u64,
    token: Option<&str>,
    board: &Mutex<ProgressBoard>,
    transferred: &AtomicU64,
    written: &mut u64,
) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let from = start + *written;
    let label = &file.task.label;
    let response = authed_get(client, &file.task.url, token)
        .header("Range", format!("bytes={from}-{}", end - 1))
        .send()
        .with_context(|| format!("failed to download {label}"))?
        .error_for_status()
        .with_context(|| format!("failed to download {label}"))?;
    let ranged = response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let mut body = response;
    if !ranged && from > 0 {
        let skipped = std::io::copy(&mut (&mut body).take(from), &mut std::io::sink())
            .with_context(|| format!("failed to download {label}"))?;
        if skipped != from {
            bail!("download of {label} ended early — will retry");
        }
    }
    let mut body = body.take(end - from);

    let mut out = OpenOptions::new()
        .write(true)
        .open(&file.part)
        .with_context(|| format!("failed to open {}", file.part.display()))?;
    out.seek(SeekFrom::Start(from))
        .with_context(|| format!("failed to seek {}", file.part.display()))?;
    let mut buf = vec![0u8; DOWNLOAD_BUFFER];
    loop {
        // Filled as far as the body allows before each write. A read that
        // fails part-way still has its bytes written first, so the retry
        // doesn't fetch them again.
        let mut filled = 0;
        let mut failure = None;
        while filled < buf.len() {
            match body.read(&mut buf[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                Err(err) => {
                    failure = Some(err);
                    break;
                }
            }
        }
        if filled > 0 {
            out.write_all(&buf[..filled])
                .with_context(|| format!("failed to write {}", file.part.display()))?;
            let before = *written;
            *written += filled as u64;
            if *written / DOWNLOAD_CHECKPOINT != before / DOWNLOAD_CHECKPOINT {
                file.note(chunk, *written)?;
            }
            file.downloaded.fetch_add(filled as u64, Ordering::Relaxed);
            // Only what this run actually pulled down — bytes a previous
            // run left in the `.part` are not this run's throughput.
            transferred.fetch_add(filled as u64, Ordering::Relaxed);
            file.report(board, false);
        }
        if past(file.deadline) {
            return Err(Stopped.into());
        }
        if let Some(err) = failure {
            return Err(err).with_context(|| format!("failed to download {label}"));
        }
        if filled < buf.len() {
            break;
        }
    }

    // A connection that drops mid-stream often ends with a clean end of body
    // rather than an error. Treat a short piece as a failure so it's retried
    // (and resumed) rather than recorded as if it were complete.
    if body.limit() > 0 {
        bail!(
            "download of {label} ended early ({} bytes short of {end}) — will retry",
            body.limit()
        );
    }
    Ok(())
}

/// Points `link` (a `snapshots/<commit>/<file>` path) at `blob` (a
/// `blobs/<oid>` path) with a relative symlink — exactly how the real
/// Hugging Face hub cache does it, so the file is portable if the whole
/// `models` directory is moved. Falls back to a plain copy if symlinks
/// aren't available (e.g. Windows without developer mode enabled).
fn link_or_copy(blob: &Path, link: &Path, oid: &str, file_path: &str) -> Result<()> {
    // From `snapshots/<commit>/<file_path>`, `..` once per path component of
    // `file_path` (including the filename) reaches `snapshots/<commit>/`,
    // then two more reach the repo root, then descend into `blobs/<oid>`.
    let ups = "../".repeat(file_path.matches('/').count() + 2);
    let target = format!("{ups}blobs/{oid}");
    // Windows only resolves symlink targets with backslash separators: a
    // forward-slash target creates a link that Windows itself cannot follow
    // (every native read fails with "the filename, directory name, or volume
    // label syntax is incorrect"), so the model would be invisible to `list`
    // and unreadable by llama-server, even though POSIX-emulating shells
    // resolve it fine.
    #[cfg(windows)]
    let target = target.replace('/', "\\");

    #[cfg(unix)]
    let symlink_result = std::os::unix::fs::symlink(&target, link);
    #[cfg(windows)]
    let symlink_result = std::os::windows::fs::symlink_file(&target, link);
    #[cfg(not(any(unix, windows)))]
    let symlink_result: std::io::Result<()> = Err(std::io::Error::other("symlinks unsupported"));

    if symlink_result.is_ok() {
        return Ok(());
    }
    fs::copy(blob, link)
        .map(|_| ())
        .with_context(|| format!("failed to place {}", link.display()))
}

/// Where a [`PartialModel`]'s bytes come from: the Hub, or another machine
/// that holds the whole file. The library knows the Hub; any other source
/// is supplied by its caller.
pub trait RangeSource: Send + Sync {
    /// What the source is called in messages, and what it is remembered by
    /// once it has been dropped for bad data.
    fn key(&self) -> String;

    /// Bytes `offset..offset + len` of the file: exactly `len` of them, or
    /// an error.
    fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>>;

    /// The most one [`Self::read`] is asked for.
    fn chunk(&self) -> u64 {
        8 << 20
    }
}

/// The Hub's copy of a model file, by HTTP byte range.
struct HubSource {
    client: reqwest::blocking::Client,
    token: Option<String>,
    /// The file's URL, once `spec` has been resolved on the Hub. A source
    /// built from a spec alone resolves it on first use, so a Hub that
    /// cannot be reached costs nothing until every other source failed.
    url: Mutex<Option<String>>,
    spec: String,
    /// The size the file must have: the one every other source serves.
    size: u64,
}

impl HubSource {
    /// A source for `url`, already resolved.
    fn resolved(url: String, size: u64, client: reqwest::blocking::Client) -> Self {
        Self {
            client,
            token: std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()),
            url: Mutex::new(Some(url)),
            spec: String::new(),
            size,
        }
    }

    /// A source for `spec`, resolved on first use, whose file must hold
    /// `size` bytes.
    fn lazy(spec: &str, size: u64) -> Result<Self> {
        Ok(Self {
            client: partial_client()?,
            token: std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()),
            url: Mutex::new(None),
            spec: spec.to_string(),
            size,
        })
    }

    fn url(&self) -> Result<String> {
        let mut url = self.url.lock().unwrap();
        if let Some(url) = url.as_ref() {
            return Ok(url.clone());
        }
        let found = resolve_single_file(&self.client, &self.spec, self.token.as_deref())?;
        if found.size != self.size {
            bail!(
                "the Hub's {} holds {} bytes, the file being fetched {}",
                found.file_path,
                found.size,
                self.size
            );
        }
        *url = Some(found.url.clone());
        Ok(found.url)
    }
}

impl RangeSource for HubSource {
    fn key(&self) -> String {
        "the Hub".to_string()
    }

    fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
        let url = self.url()?;
        let mut out = Vec::with_capacity(len as usize);
        ranged(
            &self.client,
            &url,
            self.token.as_deref(),
            Some((offset, len)),
        )?
        .take(len)
        .read_to_end(&mut out)
        .with_context(|| format!("failed reading {url}"))?;
        if out.len() as u64 != len {
            bail!("{url} ended {} bytes early", len - out.len() as u64);
        }
        Ok(out)
    }

    /// Larger than a peer's: every read is a request of its own.
    fn chunk(&self) -> u64 {
        64 << 20
    }
}

/// The HTTP client of a partial model's Hub source. A node fetching in part
/// may have no way out at all, and then the Hub is the last of its sources:
/// a connection that cannot be made fails within a bounded time, and the
/// node goes back to looking for a peer.
fn partial_client() -> Result<reqwest::blocking::Client> {
    reqwest::blocking::Client::builder()
        .user_agent(concat!("orangu-server/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()
        .context("failed to build HTTP client")
}

/// A single-file model on the Hub, as `spec` names it.
struct HubFile {
    repo: String,
    commit: String,
    file_path: String,
    size: u64,
    url: String,
}

/// Resolves `spec` (`<user>/<model>[:quant]`) on the Hub to its one file;
/// a model split in shards is refused.
fn resolve_single_file(
    client: &reqwest::blocking::Client,
    spec: &str,
    token: Option<&str>,
) -> Result<HubFile> {
    let (repo, tag) = split_repo_tag(spec)?;
    let commit = resolve_commit(client, &repo, token)?;
    let files = list_repo_files(client, &repo, &commit, token)?;
    let selected = select_files_to_download(&files, tag.as_deref())
        .with_context(|| format!("no matching GGUF file in {repo}"))?;
    if selected.len() != 1 {
        bail!(
            "{spec} is split in {} shards; a range download takes a single-file model",
            selected.len()
        );
    }
    let file = selected[0];
    let url = format!(
        "{HUB_ENDPOINT}/{repo}/resolve/{commit}/{}",
        urlencode_path(&file.path)
    );
    Ok(HubFile {
        repo,
        commit,
        file_path: file.path.clone(),
        size: file.size,
        url,
    })
}

/// What a source other than the Hub says of the file it serves: where the
/// partial copy goes, and how large it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileOffer {
    /// The file's name, without any directory.
    pub name: String,
    /// The snapshot it belongs to: the Hub commit its directory is named
    /// after, when the source knows it.
    pub commit: String,
    pub size: u64,
}

/// Whether `name` is a model file a peer may serve whole: a `.gguf` that is
/// not one shard of several.
pub fn single_file_model(name: &str) -> bool {
    name.ends_with(".gguf") && shard_info(name).is_none()
}

/// Checks a header just put in place: the file at the path holds it, and
/// holes where the tensors go. An error drops the source it came from.
pub type HeaderCheck<'a> = &'a dyn Fn(&Path) -> Result<()>;

/// A model file fetched in part: its header and whichever tensors a
/// caller asks for, written where they belong in a sparse file of the full
/// size, the rest left as holes. A worker of a `[workers]` tree runs a range
/// of layers and needs little of the rest: it fetches what building the
/// model reads, then its own layers when a parent assigns them.
///
/// The bytes come from a list of [`RangeSource`]s, tried in order: another
/// machine that holds the file, then the Hub. A source that fails is
/// skipped for the rest of that fetch; one that serves another header than
/// the one in place, or whose tensors a caller finds wrong
/// ([`Self::forget`]), is dropped for good.
///
/// The file is `<snapshot>/<name>.gguf.partial`, beside where the whole file
/// would go and never mistaken for it — `list` and a plain start look for
/// `.gguf`. Beside it, `<name>.gguf.partial.fetched` lists the tensors
/// already in place, one name a line, so a restart fetches only the rest.
/// One file only: a model split in shards is refused.
pub struct PartialModel {
    path: PathBuf,
    record: PathBuf,
    /// Where the tensor data begins, and a hash of every byte before it:
    /// what a source must serve before any of its tensors are taken.
    data_offset: u64,
    header_digest: [u8; 32],
    sources: Mutex<Vec<Arc<dyn RangeSource>>>,
    /// The keys of sources dropped for bad data.
    rejected: Mutex<std::collections::HashSet<String>>,
    /// The keys of sources whose header matched the one in place.
    vouched: Mutex<std::collections::HashSet<String>>,
    /// Each tensor's absolute byte range in the file, padding included, and
    /// its dimensions.
    extents: Vec<(String, u64, u64, Vec<u64>)>,
    /// The tensors in place, each with the key of the source it came from;
    /// `None` for one an earlier run fetched.
    fetched: Mutex<std::collections::HashMap<String, Option<String>>>,
}

impl PartialModel {
    /// Opens `spec` (`<user>/<model>[:quant]`) in part: resolves it on the
    /// Hub, and fetches its header into a new sparse file — or reopens the
    /// one an earlier run left, keeping what it fetched.
    pub fn open(models_dir: &Path, spec: &str) -> Result<Self> {
        let client = partial_client()?;
        let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
        let file = resolve_single_file(&client, spec, token.as_deref())?;
        let (path, record) = partial_paths(models_dir, &file.repo, &file.commit, &file.file_path)?;
        let hub: Arc<dyn RangeSource> = Arc::new(HubSource::resolved(file.url, file.size, client));
        Self::start(path, record, file.size, vec![hub], None)
    }

    /// Opens `spec` in part from `sources` — other machines that hold the
    /// file `offer` describes — and then the Hub, when `hub` is set, resolved
    /// only if every other source fails. `check` vets the header each source
    /// gives before it is kept, and the one an earlier run left.
    pub fn open_offered(
        models_dir: &Path,
        spec: &str,
        offer: &FileOffer,
        mut sources: Vec<Arc<dyn RangeSource>>,
        hub: bool,
        check: HeaderCheck<'_>,
    ) -> Result<Self> {
        let (repo, _) = split_repo_tag(spec)?;
        let commit = if offer.commit.is_empty() {
            "peer"
        } else {
            offer.commit.as_str()
        };
        if !single_file_model(&offer.name)
            || offer.name.contains(['/', '\\'])
            || commit.contains(['/', '\\', '.'])
        {
            bail!(
                "a peer offers '{}' at '{commit}': not a single model file",
                offer.name
            );
        }
        let (path, record) = partial_paths(models_dir, &repo, commit, &offer.name)?;
        if hub {
            sources.push(Arc::new(HubSource::lazy(spec, offer.size)?));
        }
        Self::start(path, record, offer.size, sources, Some(check))
    }

    /// Fetches the header of a `size`-byte file into `path` from the first
    /// of `sources` that serves one `check` accepts — or reopens the one an
    /// earlier run left there.
    fn start(
        path: PathBuf,
        record: PathBuf,
        size: u64,
        sources: Vec<Arc<dyn RangeSource>>,
        check: Option<HeaderCheck<'_>>,
    ) -> Result<Self> {
        let mut rejected = std::collections::HashSet::new();
        let mut vouched = std::collections::HashSet::new();
        let reuse = path.metadata().is_ok_and(|m| m.len() == size)
            && record.exists()
            && match check.map(|check| check(&path)) {
                Some(Err(error)) => {
                    log::warn!(
                        "orangu: the partial model {} is set aside: {error:#}",
                        path.display()
                    );
                    false
                }
                _ => true,
            };
        let header = if reuse {
            GgufFile::open(&path)
                .with_context(|| format!("failed to read the header of {}", path.display()))?
        } else {
            let _ = fs::remove_file(&record);
            let mut failure = None;
            let mut header = None;
            for source in &sources {
                match fetch_header(source.as_ref(), size, &path).and_then(|header| {
                    if let Some(check) = check {
                        check(&path)?;
                    }
                    Ok(header)
                }) {
                    Ok(fetched) => {
                        vouched.insert(source.key());
                        header = Some(fetched);
                        break;
                    }
                    Err(error) => {
                        log::warn!(
                            "orangu: {} did not serve the model's header: {error:#}",
                            source.key()
                        );
                        rejected.insert(source.key());
                        failure = Some(error);
                    }
                }
            }
            let Some(header) = header else {
                return Err(failure.unwrap_or_else(|| anyhow!("nowhere to fetch the model from")));
            };
            fs::write(&record, "")
                .with_context(|| format!("failed to create {}", record.display()))?;
            header
        };
        let header_digest = {
            use sha2::{Digest, Sha256};
            let mut front = vec![0u8; header.data_offset as usize];
            fs::File::open(&path)
                .and_then(|mut file| file.read_exact(&mut front))
                .with_context(|| format!("failed to read {}", path.display()))?;
            Sha256::digest(&front).into()
        };
        let mut by_offset: Vec<_> = header.tensors.iter().collect();
        by_offset.sort_by_key(|t| t.offset);
        let extents = by_offset
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let start = header.data_offset + t.offset;
                let end = by_offset
                    .get(i + 1)
                    .map_or(size, |next| header.data_offset + next.offset);
                (
                    t.name.clone(),
                    start,
                    end.saturating_sub(start),
                    t.dims.clone(),
                )
            })
            .collect();
        let fetched = fs::read_to_string(&record)
            .unwrap_or_default()
            .lines()
            .filter(|l| !l.is_empty())
            .map(|name| (name.to_string(), None))
            .collect();
        Ok(Self {
            path,
            record,
            data_offset: header.data_offset,
            header_digest,
            sources: Mutex::new(sources),
            rejected: Mutex::new(rejected),
            vouched: Mutex::new(vouched),
            extents,
            fetched: Mutex::new(fetched),
        })
    }

    /// The sparse file, to open as the model.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether every tensor is in place.
    pub fn complete(&self) -> bool {
        let fetched = self.fetched.lock().unwrap();
        self.extents
            .iter()
            .all(|(name, _, len, _)| *len == 0 || fetched.contains_key(name))
    }

    /// Puts `sources` first, in their order, ahead of the ones already
    /// known; a source already known by the same key keeps its place among
    /// them instead. A dropped source stays dropped.
    pub fn prefer(&self, preferred: Vec<Arc<dyn RangeSource>>) {
        let mut sources = self.sources.lock().unwrap();
        let mut ordered: Vec<Arc<dyn RangeSource>> = Vec::new();
        for source in preferred.into_iter().chain(sources.drain(..)) {
            if !ordered.iter().any(|known| known.key() == source.key()) {
                ordered.push(source);
            }
        }
        *sources = ordered;
    }

    /// Drops the source named `key` for good.
    pub fn reject(&self, key: &str) {
        self.rejected.lock().unwrap().insert(key.to_string());
    }

    /// Fetches every tensor `wanted` picks (by name and dimensions) that is
    /// not in place yet, and answers how many bytes that took. Neighbouring
    /// tensors go in one run. Each is recorded as fetched once its bytes
    /// are written.
    pub fn fetch(&self, wanted: impl Fn(&str, &[u64]) -> bool) -> Result<u64> {
        let missing: Vec<(String, u64, u64)> = {
            let fetched = self.fetched.lock().unwrap();
            self.extents
                .iter()
                .filter(|(name, _, len, dims)| {
                    *len > 0 && wanted(name, dims) && !fetched.contains_key(name)
                })
                .map(|(name, start, len, _)| (name.clone(), *start, *len))
                .collect()
        };
        if missing.is_empty() {
            return Ok(0);
        }
        // Runs of tensors that follow one another in the file.
        let mut runs: Vec<(u64, u64, Vec<String>)> = Vec::new();
        for (name, start, len) in missing {
            match runs.last_mut() {
                Some((run_start, run_len, names)) if *run_start + *run_len == start => {
                    *run_len += len;
                    names.push(name);
                }
                _ => runs.push((start, len, vec![name])),
            }
        }
        let out = self.open_for_writing()?;
        let mut total = 0u64;
        for (start, len, names) in runs {
            let key = self.copy_in(&out, start, len)?;
            total += len;
            let mut record = OpenOptions::new()
                .append(true)
                .open(&self.record)
                .with_context(|| format!("failed to open {}", self.record.display()))?;
            let mut fetched = self.fetched.lock().unwrap();
            for name in names {
                writeln!(record, "{name}")
                    .with_context(|| format!("failed to write {}", self.record.display()))?;
                fetched.insert(name, Some(key.clone()));
            }
        }
        Ok(total)
    }

    /// Fetches the byte ranges `ranges` (`(offset, len)`) into place
    /// without recording any tensor as fetched — samples of tensors, for a
    /// caller to check before the tensors are needed whole — and answers
    /// the keys of the sources they came from.
    pub fn fetch_bytes(&self, ranges: &[(u64, u64)]) -> Result<Vec<String>> {
        let out = self.open_for_writing()?;
        let mut used: Vec<String> = Vec::new();
        for &(start, len) in ranges {
            if len == 0 {
                continue;
            }
            let key = self.copy_in(&out, start, len)?;
            if !used.contains(&key) {
                used.push(key);
            }
        }
        Ok(used)
    }

    /// Takes every tensor `wanted` picks out of the record, to be fetched
    /// again — what a caller does when the bytes fail its check — and, with
    /// `drop_sources`, drops for good the sources they came from. Answers
    /// those sources' keys; a tensor an earlier run fetched names none.
    pub fn forget(
        &self,
        wanted: impl Fn(&str, &[u64]) -> bool,
        drop_sources: bool,
    ) -> Result<Vec<String>> {
        let mut dropped: Vec<String> = Vec::new();
        let mut fetched = self.fetched.lock().unwrap();
        for (name, _, _, dims) in &self.extents {
            if !wanted(name, dims) {
                continue;
            }
            if let Some(Some(key)) = fetched.remove(name)
                && !dropped.contains(&key)
            {
                dropped.push(key);
            }
        }
        let mut names: Vec<&String> = fetched.keys().collect();
        names.sort();
        let mut listing = String::new();
        for name in names {
            listing.push_str(name);
            listing.push('\n');
        }
        fs::write(&self.record, listing)
            .with_context(|| format!("failed to write {}", self.record.display()))?;
        drop(fetched);
        if drop_sources {
            let mut rejected = self.rejected.lock().unwrap();
            for key in &dropped {
                rejected.insert(key.clone());
            }
        }
        Ok(dropped)
    }

    fn open_for_writing(&self) -> Result<fs::File> {
        OpenOptions::new()
            .write(true)
            .open(&self.path)
            .with_context(|| format!("failed to open {}", self.path.display()))
    }

    /// Copies bytes `start..start + len` into place from the first source
    /// that serves them, and answers its key. A source is asked for tensor
    /// bytes only once it has served the header in place, byte for byte.
    fn copy_in(&self, out: &fs::File, start: u64, len: u64) -> Result<String> {
        let sources = self.sources.lock().unwrap().clone();
        let mut failure = None;
        for source in sources {
            let key = source.key();
            if self.rejected.lock().unwrap().contains(&key) {
                continue;
            }
            let copied = self
                .vouch(source.as_ref())
                .and_then(|()| copy_from(source.as_ref(), out, start, len));
            match copied {
                Ok(()) => {
                    out.sync_data()
                        .with_context(|| format!("failed to write {}", self.path.display()))?;
                    return Ok(key);
                }
                Err(error) => {
                    log::warn!(
                        "orangu: {key} could not serve bytes {start}..{} of the model; trying \
                         the next source: {error:#}",
                        start + len
                    );
                    failure = Some(error);
                }
            }
        }
        Err(failure
            .unwrap_or_else(|| anyhow!("no source is left to serve the model from"))
            .context(format!(
                "no source served bytes {start}..{} of the model",
                start + len
            )))
    }

    /// Makes sure `source` serves the header in place, dropping it for good
    /// when it serves another.
    fn vouch(&self, source: &dyn RangeSource) -> Result<()> {
        use sha2::{Digest, Sha256};
        let key = source.key();
        if self.vouched.lock().unwrap().contains(&key) {
            return Ok(());
        }
        let mut hash = Sha256::new();
        let mut at = 0u64;
        while at < self.data_offset {
            let n = source.chunk().max(1).min(self.data_offset - at);
            hash.update(source.read(at, n)?);
            at += n;
        }
        let digest: [u8; 32] = hash.finalize().into();
        if digest != self.header_digest {
            self.reject(&key);
            bail!("{key} serves another model file");
        }
        self.vouched.lock().unwrap().insert(key);
        Ok(())
    }
}

/// Where the partial copy of `file_path` of `repo` at `commit` goes, and its
/// record.
fn partial_paths(
    models_dir: &Path,
    repo: &str,
    commit: &str,
    file_path: &str,
) -> Result<(PathBuf, PathBuf)> {
    let snapshot_dir = models_dir
        .join(repo_folder_name(repo))
        .join("snapshots")
        .join(commit);
    fs::create_dir_all(&snapshot_dir)
        .with_context(|| format!("failed to create {}", snapshot_dir.display()))?;
    let name = Path::new(file_path)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_path.to_string());
    Ok((
        snapshot_dir.join(format!("{name}.partial")),
        snapshot_dir.join(format!("{name}.partial.fetched")),
    ))
}

/// Fetches the front of a `size`-byte file from `source` in growing slices
/// until the tensor table parses — a large vocabulary makes a header of
/// many megabytes — and writes it into a new sparse file at `path`.
fn fetch_header(source: &dyn RangeSource, size: u64, path: &Path) -> Result<GgufFile> {
    let key = source.key();
    let mut want = (8u64 << 20).min(size);
    let mut front: Vec<u8> = Vec::new();
    let header = loop {
        while (front.len() as u64) < want {
            let at = front.len() as u64;
            let n = source.chunk().max(1).min(want - at);
            front.extend(source.read(at, n)?);
        }
        match GgufFile::read_from(std::io::Cursor::new(&front)) {
            Ok(header) if header.data_offset <= front.len() as u64 => break header,
            Ok(_) | Err(_) if want < size => want = (want * 4).min(size),
            Ok(_) => bail!("{key}: the tensor data starts past the end of the file"),
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("failed to parse the GGUF header from {key}"));
            }
        }
    };
    let mut out = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("failed to create {}", path.display()))?;
    out.set_len(size)
        .with_context(|| format!("failed to size {}", path.display()))?;
    out.write_all(&front[..header.data_offset as usize])
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(header)
}

/// Copies bytes `start..start + len` of `source`'s file to the same place in
/// `out`, a chunk at a time.
fn copy_from(source: &dyn RangeSource, out: &fs::File, start: u64, len: u64) -> Result<()> {
    use std::io::{Seek, SeekFrom};
    let mut out = out;
    out.seek(SeekFrom::Start(start))
        .context("failed to seek in the partial model")?;
    let mut at = start;
    let end = start + len;
    while at < end {
        let n = source.chunk().max(1).min(end - at);
        let bytes = source.read(at, n)?;
        if bytes.len() as u64 != n {
            bail!("{} sent {} bytes for {n}", source.key(), bytes.len());
        }
        out.write_all(&bytes)
            .context("failed to write a fetched range")?;
        at += n;
    }
    Ok(())
}

/// `GET url`, of `bytes` when given, as a stream.
fn ranged(
    client: &reqwest::blocking::Client,
    url: &str,
    token: Option<&str>,
    bytes: Option<(u64, u64)>,
) -> Result<reqwest::blocking::Response> {
    let mut request = client.get(url);
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    if let Some((start, len)) = bytes {
        request = request.header("Range", format!("bytes={start}-{}", start + len - 1));
    }
    let response = request
        .send()
        .with_context(|| format!("failed to fetch {url}"))?
        .error_for_status()
        .with_context(|| format!("failed to fetch {url}"))?;
    if bytes.is_some() && response.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        bail!("{url} does not answer range requests");
    }
    Ok(response)
}

#[cfg(test)]
mod tests {

    /// A GGUF of `tensors` (`name`, f32 values), `general.architecture`
    /// only, data aligned to 32.
    fn tiny_gguf(tensors: &[(&str, Vec<f32>)]) -> Vec<u8> {
        let mut out = Vec::new();
        let string = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        string(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        string(&mut out, "llama");
        let mut offset = 0u64;
        for (name, values) in tensors {
            string(&mut out, name);
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(values.len() as u64).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            offset += (values.len() as u64 * 4).div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, values) in tensors {
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out
    }

    /// Serves `body` at any path, honouring `Range: bytes=a-b`, counting
    /// the bytes it sends, until the test ends.
    fn serve(body: Vec<u8>) -> (String, Arc<AtomicU64>) {
        use std::io::BufRead;
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/m.gguf", listener.local_addr().unwrap());
        let sent = Arc::new(AtomicU64::new(0));
        let counted = sent.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                let mut range = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        let (a, b) = value.trim().split_once('-').unwrap();
                        range = Some((a.parse::<usize>().unwrap(), b.parse::<usize>().unwrap()));
                    }
                }
                let (status, slice) = match range {
                    Some((a, b)) => ("206 Partial Content", &body[a..=b.min(body.len() - 1)]),
                    None => ("200 OK", &body[..]),
                };
                counted.fetch_add(slice.len() as u64, Ordering::Relaxed);
                let mut stream = stream;
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    slice.len()
                );
                let _ = stream.write_all(slice);
            }
        });
        (url, sent)
    }

    /// Fetches `body` from `url` into a blob in `dir` the way `download_all`
    /// does, in 1000-byte pieces over four connections.
    fn fetch_chunked(dir: &Path, url: &str, body: &[u8]) -> PathBuf {
        fetch_expecting(dir, url, body, sha256(body)).unwrap();
        dir.join("blob")
    }

    fn sha256(body: &[u8]) -> Digest {
        use sha2::Digest as _;
        let hex: String = sha2::Sha256::digest(body)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        Digest::parse(&hex).unwrap()
    }

    /// [`fetch_chunked`], held against `digest`.
    fn fetch_expecting(dir: &Path, url: &str, body: &[u8], digest: Digest) -> Result<()> {
        let blob = dir.join("blob");
        let task = DownloadTask {
            label: "m.gguf".to_string(),
            url: url.to_string(),
            blob_path: blob.clone(),
            size: body.len() as u64,
            digest: Some(digest),
            slot: 0,
        };
        let slots = vec![Slot {
            label: task.label.clone(),
            size: task.size,
            downloaded: resumed_bytes(&blob, task.size),
            state: SlotState::Queued,
        }];
        let board = Mutex::new(ProgressBoard::new(
            slots,
            Some(Arc::new(DownloadProgress::default())),
        ));
        download_chunked(
            &build_client(None).unwrap(),
            &[task],
            None,
            &board,
            1000,
            4,
            None,
        )
    }

    /// What is not what the Hub lists is deleted and never put in place, on
    /// arrival as well as when an earlier run had left all of it; the next
    /// run starts over and succeeds.
    #[test]
    fn a_damaged_download_is_deleted_not_kept() {
        let body = patterned(10_500);
        let (url, sent) = serve(body.clone());
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("blob");
        let error = fetch_expecting(dir.path(), &url, &body, sha256(b"other")).unwrap_err();
        assert!(error.to_string().contains("SHA-256"), "{error}");
        for path in [blob.clone(), part_path(&blob), chunks_path(&blob)] {
            assert!(!path.exists(), "{}", path.display());
        }

        let mut flipped = body.clone();
        flipped[4321] ^= 1;
        fs::write(part_path(&blob), &flipped).unwrap();
        let before = sent.load(Ordering::Relaxed);
        assert!(fetch_expecting(dir.path(), &url, &body, sha256(&body)).is_err());
        assert_eq!(sent.load(Ordering::Relaxed), before);
        assert!(!part_path(&blob).exists());

        fetch_chunked(dir.path(), &url, &body);
        assert_eq!(fs::read(&blob).unwrap(), body);
    }

    #[test]
    fn a_file_without_a_usable_digest_is_refused() {
        assert!(file("m.gguf", &"a".repeat(64), 1).digest().is_ok());
        assert!(file("config.json", &"a".repeat(40), 1).digest().is_ok());
        assert!(file("m.gguf", "../../../x", 1).digest().is_err());
    }

    fn patterned(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 31 % 251) as u8).collect()
    }

    /// A file arrives whole over several connections, every piece in its
    /// place, and leaves neither its `.part` nor its record behind.
    #[test]
    fn hub_times_parse_to_unix_seconds() {
        assert_eq!(
            parse_hub_time("2025-04-28T07:55:09.000Z"),
            Some(1_745_826_909)
        );
        assert_eq!(parse_hub_time("yesterday"), None);
    }

    #[test]
    fn a_file_downloads_in_pieces() {
        let body = patterned(10_500);
        let (url, sent) = serve(body.clone());
        let dir = tempfile::tempdir().unwrap();
        let blob = fetch_chunked(dir.path(), &url, &body);
        assert_eq!(fs::read(&blob).unwrap(), body);
        assert_eq!(sent.load(Ordering::Relaxed), body.len() as u64);
        assert!(!part_path(&blob).exists());
        assert!(!chunks_path(&blob).exists());
    }

    /// A resumed download fetches only what its record does not cover: the
    /// pieces it never started, and the rest of the one it got partway into.
    #[test]
    fn a_resumed_download_fetches_only_what_is_missing() {
        let body = patterned(10_000);
        let (url, sent) = serve(body.clone());
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("blob");
        let mut part = vec![0u8; body.len()];
        for (from, to) in [(0, 1000), (2000, 3000), (5000, 6000), (7000, 7400)] {
            part[from..to].copy_from_slice(&body[from..to]);
        }
        fs::write(part_path(&blob), &part).unwrap();
        // The furthest line for a piece counts; one past the piece is capped.
        fs::write(
            chunks_path(&blob),
            "0 1000\n2 1000\n5 1000\n7 200\n7 400\n9 0\n",
        )
        .unwrap();
        let progress = chunk_progress(&blob, 10_000, 1000);
        assert_eq!(progress, [1000, 0, 1000, 0, 0, 1000, 0, 400, 0, 0]);
        fetch_chunked(dir.path(), &url, &body);
        assert_eq!(fs::read(&blob).unwrap(), body);
        assert_eq!(sent.load(Ordering::Relaxed), 6600);
    }

    /// A `.part` an earlier version appended to, with no record, keeps
    /// every byte it holds.
    #[test]
    fn an_appended_part_resumes_where_it_ended() {
        let body = patterned(10_000);
        let (url, sent) = serve(body.clone());
        let dir = tempfile::tempdir().unwrap();
        let blob = dir.path().join("blob");
        fs::write(part_path(&blob), &body[..3500]).unwrap();
        fetch_chunked(dir.path(), &url, &body);
        assert_eq!(fs::read(&blob).unwrap(), body);
        assert_eq!(sent.load(Ordering::Relaxed), 6500);
    }

    /// Retries start at a second and back off to half a minute.
    #[test]
    fn retries_back_off() {
        let secs: Vec<u64> = (1..=DOWNLOAD_RETRIES)
            .map(|attempt| retry_delay(attempt).as_secs())
            .collect();
        assert_eq!(secs, [1, 2, 4, 8, 16, 30, 30, 30]);
    }

    /// A partial model fetches its header, then only the tensors asked
    /// for — each where it belongs, the rest left as zeros — and a reopened
    /// one keeps what was fetched.
    #[test]
    fn a_partial_model_fetches_only_what_is_asked_for() {
        let tensors = [
            ("token_embd.weight", vec![1.0f32; 100]),
            ("blk.0.attn_norm.weight", vec![2.0; 8]),
            ("blk.0.ffn_down.weight", vec![3.0; 200]),
            ("blk.1.ffn_down.weight", vec![4.0; 200]),
            ("output_norm.weight", vec![5.0; 8]),
        ];
        let body = tiny_gguf(&tensors);
        let (url, sent) = serve(body.clone());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf.partial");
        let record = dir.path().join("m.gguf.partial.fetched");
        let open = || {
            let hub: Arc<dyn RangeSource> = Arc::new(HubSource::resolved(
                url.clone(),
                body.len() as u64,
                build_client(None).unwrap(),
            ));
            PartialModel::start(
                path.clone(),
                record.clone(),
                body.len() as u64,
                vec![hub],
                None,
            )
            .unwrap()
        };
        let partial = open();
        assert!(!partial.complete());
        let fetched = partial
            .fetch(|name, _| !name.starts_with("blk.") || name.ends_with("_norm.weight"))
            .unwrap();
        assert!(fetched > 0 && fetched < body.len() as u64 / 2, "{fetched}");
        let header = GgufFile::open(&path).unwrap();
        let on_disk = fs::read(&path).unwrap();
        assert_eq!(on_disk.len(), body.len());
        for t in &header.tensors {
            let at = (header.data_offset + t.offset) as usize;
            let len = t.element_count() as usize * 4;
            let expect_present = !t.name.starts_with("blk.") || t.name.ends_with("_norm.weight");
            if expect_present {
                assert_eq!(on_disk[at..at + len], body[at..at + len], "{}", t.name);
            } else {
                assert!(on_disk[at..at + len].iter().all(|b| *b == 0), "{}", t.name);
            }
        }
        // Again: nothing more to fetch for the same names.
        assert_eq!(
            partial.fetch(|name, _| !name.starts_with("blk.")).unwrap(),
            0
        );

        // Reopened, it knows what it has, and fetches a layer on demand.
        drop(partial);
        let before = sent.load(Ordering::Relaxed);
        let partial = open();
        assert_eq!(
            sent.load(Ordering::Relaxed),
            before,
            "no header fetched again"
        );
        partial.fetch(|name, _| name.starts_with("blk.1.")).unwrap();
        partial.fetch(|_, _| true).unwrap();
        assert!(partial.complete());
        assert_eq!(fs::read(&path).unwrap(), body);
    }

    /// A model file in memory, served a few bytes a read: wrong from
    /// `corrupt_from` on, or failing every read.
    struct Memory {
        key: &'static str,
        body: Vec<u8>,
        corrupt_from: Option<usize>,
        fail: bool,
        served: AtomicU64,
    }

    impl Memory {
        fn new(key: &'static str, body: &[u8]) -> Arc<Self> {
            Arc::new(Self {
                key,
                body: body.to_vec(),
                corrupt_from: None,
                fail: false,
                served: AtomicU64::new(0),
            })
        }

        fn corrupt(key: &'static str, body: &[u8], from: usize) -> Arc<Self> {
            Arc::new(Self {
                corrupt_from: Some(from),
                ..Arc::into_inner(Self::new(key, body)).unwrap()
            })
        }

        fn failing(key: &'static str, body: &[u8]) -> Arc<Self> {
            Arc::new(Self {
                fail: true,
                ..Arc::into_inner(Self::new(key, body)).unwrap()
            })
        }

        fn served(&self) -> u64 {
            self.served.load(Ordering::Relaxed)
        }
    }

    impl RangeSource for Memory {
        fn key(&self) -> String {
            self.key.to_string()
        }

        fn read(&self, offset: u64, len: u64) -> Result<Vec<u8>> {
            if self.fail {
                bail!("{} is unreachable", self.key);
            }
            let (offset, len) = (offset as usize, len as usize);
            let mut out = self.body[offset..offset + len].to_vec();
            if let Some(from) = self.corrupt_from {
                for (i, byte) in out.iter_mut().enumerate() {
                    if offset + i >= from {
                        *byte ^= 0xff;
                    }
                }
            }
            self.served.fetch_add(len as u64, Ordering::Relaxed);
            Ok(out)
        }

        fn chunk(&self) -> u64 {
            100
        }
    }

    fn layered_body() -> Vec<u8> {
        tiny_gguf(&[
            ("token_embd.weight", vec![1.0f32; 100]),
            ("blk.0.attn_norm.weight", vec![2.0; 8]),
            ("blk.0.ffn_down.weight", vec![3.0; 200]),
            ("blk.1.ffn_down.weight", vec![4.0; 200]),
            ("output_norm.weight", vec![5.0; 8]),
        ])
    }

    fn offer(body: &[u8]) -> FileOffer {
        FileOffer {
            name: "m-Q4_K_M.gguf".to_string(),
            commit: "abc123".to_string(),
            size: body.len() as u64,
        }
    }

    fn sources(list: &[&Arc<Memory>]) -> Vec<Arc<dyn RangeSource>> {
        list.iter()
            .map(|m| (*m).clone() as Arc<dyn RangeSource>)
            .collect()
    }

    /// A model a peer serves arrives whole from it, with no Hub at all,
    /// where the Hub's copy would go.
    #[test]
    fn a_partial_model_fetches_from_a_peer() {
        let body = layered_body();
        let peer = Memory::new("peer", &body);
        let dir = tempfile::tempdir().unwrap();
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model:Q4_K_M",
            &offer(&body),
            sources(&[&peer]),
            false,
            &|_| Ok(()),
        )
        .unwrap();
        assert_eq!(
            partial.path(),
            dir.path()
                .join("models--user--model/snapshots/abc123/m-Q4_K_M.gguf.partial")
        );
        partial.fetch(|_, _| true).unwrap();
        assert!(partial.complete());
        assert_eq!(fs::read(partial.path()).unwrap(), body);
        // The header's first read takes up to 8 MiB, here the whole file;
        // the tensors come after it.
        let header = GgufFile::read_from(std::io::Cursor::new(&body)).unwrap();
        assert_eq!(peer.served(), 2 * body.len() as u64 - header.data_offset);
    }

    /// A source that fails is passed over for the next, for the header and
    /// for every tensor; one whose header the caller refuses is never asked
    /// again.
    #[test]
    fn a_failing_source_falls_through_to_the_next() {
        let body = layered_body();
        let down = Memory::failing("down", &body);
        let refused = Memory::new("refused", &body);
        let good = Memory::new("good", &body);
        let dir = tempfile::tempdir().unwrap();
        let asked = std::sync::atomic::AtomicUsize::new(0);
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model",
            &offer(&body),
            sources(&[&down, &refused, &good]),
            false,
            &|_| {
                // The first header to arrive — `refused`'s — is refused.
                if asked.fetch_add(1, Ordering::Relaxed) == 0 {
                    bail!("not the model the channel serves");
                }
                Ok(())
            },
        )
        .unwrap();
        let refused_before = refused.served();
        partial.fetch(|_, _| true).unwrap();
        assert_eq!(fs::read(partial.path()).unwrap(), body);
        assert_eq!(
            refused.served(),
            refused_before,
            "refused is never asked again"
        );
        assert!(good.served() >= body.len() as u64 - 1);

        // Every source down: the fetch fails, and nothing is recorded.
        let dir = tempfile::tempdir().unwrap();
        let only = Memory::new("only", &body);
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model",
            &offer(&body),
            sources(&[&only]),
            false,
            &|_| Ok(()),
        )
        .unwrap();
        partial.prefer(sources(&[&down]));
        partial.reject("only");
        assert!(partial.fetch(|_, _| true).is_err());
        assert!(!partial.complete());
    }

    /// Bytes the caller finds wrong are fetched again from the next source,
    /// and the source that sent them is never asked again.
    #[test]
    fn a_corrupt_source_is_replaced() {
        let body = layered_body();
        let header = GgufFile::read_from(std::io::Cursor::new(&body)).unwrap();
        // Right header, wrong weights.
        let liar = Memory::corrupt("liar", &body, header.data_offset as usize);
        let honest = Memory::new("honest", &body);
        let dir = tempfile::tempdir().unwrap();
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model",
            &offer(&body),
            sources(&[&liar, &honest]),
            false,
            &|_| Ok(()),
        )
        .unwrap();
        let layer_one = |name: &str, _: &[u64]| name.starts_with("blk.1.");
        partial.fetch(layer_one).unwrap();
        let tensor = header
            .tensors
            .iter()
            .find(|t| t.name == "blk.1.ffn_down.weight")
            .unwrap();
        let at = (header.data_offset + tensor.offset) as usize;
        let read = |path: &Path| fs::read(path).unwrap()[at..at + 800].to_vec();
        assert_ne!(read(partial.path()), body[at..at + 800], "the liar's bytes");
        assert_eq!(partial.forget(layer_one, true).unwrap(), ["liar"]);
        let honest_before = honest.served();
        partial.fetch(layer_one).unwrap();
        assert_eq!(read(partial.path()), body[at..at + 800]);
        assert!(honest.served() > honest_before);
        let liar_before = liar.served();
        partial.fetch(|_, _| true).unwrap();
        assert_eq!(liar.served(), liar_before);
        assert_eq!(fs::read(partial.path()).unwrap(), body);
    }

    /// A source serving another file than the one whose header is in place
    /// is dropped before any of its tensors are taken.
    #[test]
    fn a_source_with_another_header_is_never_used() {
        let body = layered_body();
        let other = tiny_gguf(&[
            ("token_embd.weight", vec![9.0f32; 100]),
            ("blk.0.attn_norm.weight", vec![9.0; 8]),
            ("blk.0.ffn_down.weight", vec![9.0; 200]),
            ("blk.1.ffn_down.weight", vec![9.0; 200]),
            ("output_nrom.weight", vec![9.0; 8]),
        ]);
        assert_eq!(other.len(), body.len());
        let right = Memory::new("right", &body);
        let wrong = Memory::new("wrong", &other);
        let dir = tempfile::tempdir().unwrap();
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model",
            &offer(&body),
            sources(&[&right]),
            false,
            &|_| Ok(()),
        )
        .unwrap();
        partial.prefer(sources(&[&wrong]));
        partial.fetch(|_, _| true).unwrap();
        assert_eq!(fs::read(partial.path()).unwrap(), body);
        let header = GgufFile::read_from(std::io::Cursor::new(&body)).unwrap();
        assert!(
            wrong.served() <= header.data_offset,
            "only its header was read"
        );
    }

    /// Samples of tensors are fetched without the tensors counting as in
    /// place.
    #[test]
    fn fetched_bytes_are_not_recorded() {
        let body = layered_body();
        let peer = Memory::new("peer", &body);
        let dir = tempfile::tempdir().unwrap();
        let partial = PartialModel::open_offered(
            dir.path(),
            "user/model",
            &offer(&body),
            sources(&[&peer]),
            false,
            &|_| Ok(()),
        )
        .unwrap();
        let header = GgufFile::read_from(std::io::Cursor::new(&body)).unwrap();
        let at = header.data_offset;
        assert_eq!(partial.fetch_bytes(&[(at, 16)]).unwrap(), ["peer"]);
        let on_disk = fs::read(partial.path()).unwrap();
        assert_eq!(
            on_disk[at as usize..at as usize + 16],
            body[at as usize..at as usize + 16]
        );
        assert!(partial.fetch(|_, _| true).unwrap() > 0);
        assert!(partial.complete());
    }

    /// A peer may offer only a plain single-file name.
    #[test]
    fn an_offer_names_one_file() {
        let body = layered_body();
        let peer = Memory::new("peer", &body);
        let dir = tempfile::tempdir().unwrap();
        for (name, commit) in [
            ("../m.gguf", "abc"),
            ("m-00001-of-00002.gguf", "abc"),
            ("m.bin", "abc"),
            ("m.gguf", ".."),
        ] {
            let offer = FileOffer {
                name: name.to_string(),
                commit: commit.to_string(),
                size: body.len() as u64,
            };
            assert!(
                PartialModel::open_offered(
                    dir.path(),
                    "user/model",
                    &offer,
                    sources(&[&peer]),
                    false,
                    &|_| Ok(()),
                )
                .is_err(),
                "{name} at {commit}"
            );
        }
        assert!(single_file_model("m-Q4_K_M.gguf"));
    }
    use super::*;

    const MIB: u64 = 1024 * 1024;

    /// A board of equally-sized 1 MiB files, each given as the state it's in
    /// and how many of its bytes are on disk — built the way the real one is,
    /// with every file's real size and starting position known at
    /// construction.
    fn board_with(files: Vec<(SlotState, u64)>) -> ProgressBoard {
        let count = files.len();
        ProgressBoard::new(
            files
                .into_iter()
                .enumerate()
                .map(|(i, (state, downloaded))| Slot {
                    label: format!("model-{:05}-of-{count:05}.gguf", i + 1),
                    size: MIB,
                    downloaded,
                    state,
                })
                .collect(),
            None,
        )
    }

    fn board_of(count: usize) -> ProgressBoard {
        board_with(vec![(SlotState::Queued, 0); count])
    }

    /// Long enough for the ETA to be worth projecting; short enough that the
    /// arithmetic in these tests stays obvious.
    const MINUTE: std::time::Duration = std::time::Duration::from_secs(60);

    /// Every file has a line from the very first draw, before any of them
    /// has started — only so many connections run at once, and the waiting
    /// ones used to render as blank lines.
    #[test]
    fn every_file_has_a_line_before_anything_starts() {
        let board = board_of(34);

        let frame = board.frame(usize::MAX, std::time::Duration::ZERO);

        assert_eq!(frame.len(), 35, "34 files plus the Total line");
        assert!(
            frame[..34].iter().all(|line| line.starts_with("Queued ")),
            "{frame:?}"
        );
        assert_eq!(frame[17], "Queued model-00018-of-00034.gguf [18/34]");
    }

    /// A file's own line carries its own state; the others stay put. A file
    /// waiting on a retry stays a `Downloading` line, at the percentage it
    /// had reached, with the retry as a note on that same line. The `Total`
    /// line closes the block whatever they say.
    #[test]
    fn each_line_follows_its_own_files_state() {
        let board = board_with(vec![
            (SlotState::Skipped, MIB),
            (SlotState::Downloading { retry: None }, MIB / 2),
            (
                SlotState::Downloading {
                    retry: Some(Retry {
                        attempt: 2,
                        secs: 30,
                    }),
                },
                MIB / 4,
            ),
        ]);
        board.transferred.store(MIB, Ordering::Relaxed);

        assert_eq!(
            board.frame(usize::MAX, MINUTE),
            vec![
                // A file already on disk is downloaded, however it got there.
                "Downloaded model-00001-of-00003.gguf: 100% [1/3]",
                "Downloading model-00002-of-00003.gguf: 50% [2/3]",
                "Downloading model-00003-of-00003.gguf: 25% (retry 2/8 in 30s) [3/3]",
                "Total 58%: 1/3 files (1.75 MiB of 3.00 MiB), 2 active, 0 queued, ETA 1m",
            ]
        );
    }

    /// A retry keeps the bytes the file had already reached — it resumes from
    /// them — and the marker clears again once bytes move.
    #[test]
    fn a_retry_annotates_the_line_it_is_already_on() {
        let mut board = board_with(vec![(SlotState::Downloading { retry: None }, MIB / 2)]);

        board.set_retry(0, 1, 30);
        assert_eq!(
            board.slots[0].line(1, 1),
            "Downloading model-00001-of-00001.gguf: 50% (retry 1/8 in 30s) [1/1]"
        );
        assert_eq!(board.slots[0].downloaded, MIB / 2, "no bytes were dropped");

        board.progress(0, MIB * 3 / 4);
        assert_eq!(
            board.slots[0].line(1, 1),
            "Downloading model-00001-of-00001.gguf: 75% [1/1]"
        );
    }

    /// The ETA covers every byte still outstanding — the queued files
    /// included, not just whatever is in flight.
    #[test]
    fn the_eta_accounts_for_every_file_still_outstanding() {
        // 1 MiB transferred in a minute, 2 MiB still to go.
        let two_queued = board_with(vec![
            (SlotState::Skipped, MIB),
            (SlotState::Done, MIB),
            (SlotState::Queued, 0),
            (SlotState::Queued, 0),
        ]);
        two_queued.transferred.store(MIB, Ordering::Relaxed);
        assert_eq!(
            two_queued.frame(usize::MAX, MINUTE).pop().unwrap(),
            "Total 50%: 2/4 files (2.00 MiB of 4.00 MiB), 0 active, 2 queued, ETA 2m"
        );

        // The same run with one fewer file still to fetch, at the same rate:
        // an ETA that only covered what was in flight wouldn't move at all.
        let one_queued = board_with(vec![
            (SlotState::Skipped, MIB),
            (SlotState::Done, MIB),
            (SlotState::Queued, 0),
        ]);
        one_queued.transferred.store(MIB, Ordering::Relaxed);
        assert_eq!(
            one_queued.frame(usize::MAX, MINUTE).pop().unwrap(),
            "Total 66%: 2/3 files (2.00 MiB of 3.00 MiB), 0 active, 1 queued, ETA 1m"
        );
    }

    /// Bytes that were already on disk are progress, but they are not
    /// throughput: dividing by them projected minutes left on a download with
    /// a terabyte to go. Only what this run pulled off the network counts.
    #[test]
    fn bytes_already_on_disk_are_not_this_runs_throughput() {
        let board = board_with(vec![
            (SlotState::Downloading { retry: None }, MIB * 3 / 4);
            4
        ]);
        // 3 MiB of 4 MiB is on disk, but only 64 KiB of it came down the wire
        // this minute — so the 1 MiB left is a quarter of an hour away, not
        // the seconds that 3 MiB/min would have projected.
        board.transferred.store(64 * 1024, Ordering::Relaxed);

        assert_eq!(
            board.frame(usize::MAX, MINUTE).pop().unwrap(),
            "Total 75%: 0/4 files (3.00 MiB of 4.00 MiB), 4 active, 0 queued, ETA 16m"
        );
    }

    /// A file an earlier run got partway through is counted from the `.part`
    /// on disk, before any thread picks it up — the `Total` line starts out
    /// telling the truth instead of climbing as threads free up.
    #[test]
    fn a_resumed_file_counts_before_a_thread_picks_it_up() {
        let board = board_with(vec![(SlotState::Queued, MIB / 4), (SlotState::Queued, 0)]);

        let frame = board.frame(usize::MAX, MINUTE);

        assert_eq!(frame[0], "Queued model-00001-of-00002.gguf: 25% [1/2]");
        assert_eq!(frame[1], "Queued model-00002-of-00002.gguf [2/2]");
        assert_eq!(
            frame[2],
            "Total 12%: 0/2 files (256.00 KiB of 2.00 MiB), 0 active, 2 queued"
        );
    }

    /// No ETA is shown until this run has actually transferred something to
    /// project from, and none once there's nothing left to fetch.
    #[test]
    fn an_eta_needs_both_a_rate_and_something_left_to_fetch() {
        let mut board = board_of(2);
        board.progress(0, MIB / 2);

        let nothing_transferred = board.frame(usize::MAX, MINUTE);
        assert!(
            !nothing_transferred.last().unwrap().contains("ETA"),
            "{nothing_transferred:?}"
        );

        board.transferred.store(MIB / 2, Ordering::Relaxed);
        let too_early = board.frame(usize::MAX, std::time::Duration::from_secs(1));
        assert!(!too_early.last().unwrap().contains("ETA"), "{too_early:?}");

        board.finished(0);
        board.finished(1);
        let finished = board.frame(usize::MAX, MINUTE);
        assert!(!finished.last().unwrap().contains("ETA"), "{finished:?}");
    }

    /// A download that can't fit is refused before it writes anything —
    /// filling the disk halfway through a multi-hour fetch of a model this
    /// size is a slow, confusing way to find out.
    #[test]
    fn a_download_that_cannot_fit_is_refused_up_front() {
        let dir = std::path::Path::new("/models");

        assert!(
            check_space(dir, 10 * MIB, Some(10 * MIB)).is_ok(),
            "exact fit"
        );
        assert!(check_space(dir, 10 * MIB, Some(11 * MIB)).is_ok());
        // Nothing left to fetch always fits, even on a full disk.
        assert!(check_space(dir, 0, Some(0)).is_ok());
        // A platform that can't answer is not a reason to refuse.
        assert!(check_space(dir, u64::MAX, None).is_ok());

        let err = check_space(dir, 11 * MIB, Some(10 * MIB)).expect_err("does not fit");
        assert_eq!(
            err.to_string(),
            "not enough free space in /models: 11.00 MiB needed, 10.00 MiB free (short by 1.00 MiB)"
        );
    }

    /// What's checked is what's left to write, not the model's full size: a
    /// resumed run only needs room for the bytes it hasn't fetched yet.
    #[test]
    fn the_space_needed_is_what_is_left_to_write() {
        let board = board_with(vec![
            (SlotState::Skipped, MIB),
            (SlotState::Queued, MIB / 4),
            (SlotState::Queued, 0),
        ]);

        let needed: u64 = board.slots.iter().map(|s| s.size - s.downloaded).sum();

        assert_eq!(
            needed,
            MIB + MIB * 3 / 4,
            "3 MiB of model, 1.25 MiB on disk"
        );
    }

    #[test]
    fn an_eta_is_hours_and_minutes_only_past_the_hour() {
        use std::time::Duration;

        assert_eq!(format_eta(Duration::from_secs(30)), "<1m");
        assert_eq!(format_eta(Duration::from_secs(23 * 60)), "23m");
        assert_eq!(format_eta(Duration::from_secs(59 * 60 + 59)), "59m");
        assert_eq!(format_eta(Duration::from_secs(60 * 60)), "1h:00m");
        assert_eq!(format_eta(Duration::from_secs(2 * 3600 + 5 * 60)), "2h:05m");
        assert_eq!(format_eta(Duration::from_secs(30 * 3600)), "30h:00m");
    }

    /// A board taller than the terminal can't be redrawn in place — it would
    /// scroll off the top and smear — so it collapses to the `Total` line,
    /// which still accounts for every file.
    #[test]
    fn a_board_taller_than_the_terminal_collapses_to_the_total_line() {
        let mut board = board_of(34);
        board.finished(0);
        board.progress(1, MIB / 2);
        board.transferred.store(MIB + MIB / 2, Ordering::Relaxed);

        let frame = board.frame(23, MINUTE);

        assert_eq!(
            frame,
            vec!["Total 4%: 1/34 files (1.50 MiB of 34.00 MiB), 1 active, 32 queued, ETA 21m"]
        );
        assert_eq!(
            board.frame(35, MINUTE).len(),
            35,
            "35 rows of room fits 34 files plus the Total line"
        );
        assert_eq!(
            board.frame(34, MINUTE).len(),
            1,
            "one row short of the whole block is not enough"
        );
    }

    #[test]
    fn split_repo_tag_separates_an_optional_quant() {
        assert_eq!(
            split_repo_tag("unsloth/gemma-4-26B-A4B-it-qat-GGUF:UD-Q4_K_XL").unwrap(),
            (
                "unsloth/gemma-4-26B-A4B-it-qat-GGUF".to_string(),
                Some("UD-Q4_K_XL".to_string())
            )
        );
        assert_eq!(
            split_repo_tag("Qwen/Qwen3.6-35B-A3B").unwrap(),
            ("Qwen/Qwen3.6-35B-A3B".to_string(), None)
        );
    }

    #[test]
    fn split_repo_tag_rejects_anything_without_exactly_one_slash() {
        assert!(split_repo_tag("no-slash-at-all").is_err());
        assert!(split_repo_tag("too/many/slashes").is_err());
    }

    #[test]
    fn split_repo_tag_accepts_a_hub_page_url() {
        assert_eq!(
            split_repo_tag("https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF").unwrap(),
            ("unsloth/Qwen-Image-2.1-GGUF".to_string(), None)
        );
        assert_eq!(
            split_repo_tag("http://www.huggingface.co/unsloth/Qwen-Image-2.1-GGUF/").unwrap(),
            ("unsloth/Qwen-Image-2.1-GGUF".to_string(), None)
        );
        assert_eq!(
            split_repo_tag("https://huggingface.co/unsloth/Qwen-Image-2.1-GGUF:Q4_K_M").unwrap(),
            (
                "unsloth/Qwen-Image-2.1-GGUF".to_string(),
                Some("Q4_K_M".to_string())
            )
        );
    }

    #[test]
    fn repo_folder_name_matches_the_hub_cache_convention() {
        assert_eq!(
            repo_folder_name("ggml-org/embeddinggemma-300M-GGUF"),
            "models--ggml-org--embeddinggemma-300M-GGUF"
        );
    }

    #[test]
    fn is_model_gguf_excludes_sidecar_files() {
        assert!(is_model_gguf("model-Q4_K_M.gguf"));
        assert!(is_model_gguf("sub/model-Q4_K_M.gguf"));
        assert!(!is_model_gguf("mmproj-model-bf16.gguf"));
        assert!(!is_model_gguf("model.imatrix.gguf"));
        assert!(!is_model_gguf("mtp-model-q8_0.gguf"));
        assert!(!is_model_gguf("dflash-model-q8_0.gguf"));
        assert!(!is_model_gguf("dspark-model-q8_0.gguf"));
        assert!(!is_model_gguf("eagle3-model-q8_0.gguf"));
        assert!(!is_model_gguf("README.md"));
    }

    #[test]
    fn shard_info_parses_the_suffix_and_leaves_unsharded_files_alone() {
        assert_eq!(
            shard_info("model-00002-of-00004.gguf"),
            Some(("model".to_string(), 2, 4))
        );
        assert_eq!(shard_info("model-Q4_K_M.gguf"), None);
        // Not a valid shard suffix (not 5 digits) — left untouched.
        assert_eq!(shard_info("model-1-of-4.gguf"), None);
    }

    fn file(path: &str, oid: &str, size: u64) -> RepoFile {
        RepoFile {
            path: path.to_string(),
            oid: oid.to_string(),
            size,
        }
    }

    #[test]
    fn select_files_to_download_honors_an_explicit_tag() {
        let files = vec![
            file("model-Q4_K_M.gguf", "a", 1),
            file("model-Q8_0.gguf", "b", 2),
        ];
        let selected = select_files_to_download(&files, Some("Q8_0")).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].path, "model-Q8_0.gguf");
    }

    #[test]
    fn select_files_to_download_errors_when_the_requested_tag_is_absent() {
        let files = vec![file("model-Q4_K_M.gguf", "a", 1)];
        let err = select_files_to_download(&files, Some("Q8_0")).unwrap_err();
        assert!(err.to_string().contains("Q4_K_M"), "{err}");
    }

    fn flint_files() -> Vec<RepoFile> {
        vec![
            file("BF16/flint-v1.1-BF16-00001-of-00003.gguf", "a", 1),
            file("BF16/flint-v1.1-BF16-00002-of-00003.gguf", "b", 1),
            file("flint-v1.1-Q8_0.gguf", "c", 1),
            file("flint-v1.1-UD-IQ1_M.gguf", "d", 1),
            file("flint-v1.1-UD-Q4_K_XL.gguf", "e", 1),
            file("imatrix_unsloth.gguf_file", "f", 1),
        ]
    }

    #[test]
    fn select_files_to_download_accepts_a_tag_ending_in_gguf() {
        let files = flint_files();
        for tag in [
            "UD-Q4_K_XL.gguf",
            "UD-Q4_K_XL",
            "Q4_K_XL",
            "flint-v1.1-UD-Q4_K_XL.gguf",
        ] {
            let selected = select_files_to_download(&files, Some(tag)).unwrap();
            assert_eq!(selected[0].path, "flint-v1.1-UD-Q4_K_XL.gguf", "{tag}");
        }
        assert!(select_files_to_download(&files, Some(".gguf")).is_err());
    }

    #[test]
    fn available_tags_keeps_everything_after_the_shared_name() {
        let files = flint_files();
        let model_files: Vec<&RepoFile> = files.iter().filter(|f| is_model_gguf(&f.path)).collect();
        assert_eq!(
            available_tags(&model_files),
            "\n  BF16\n  Q8_0\n  UD-IQ1_M\n  UD-Q4_K_XL"
        );
        let single = [file("model-Q4_K_M.gguf", "a", 1)];
        let single: Vec<&RepoFile> = single.iter().collect();
        assert_eq!(available_tags(&single), "\n  Q4_K_M");
    }

    #[test]
    fn available_tags_clamps_shared_prefix_to_char_boundary() {
        let leading = vec![file("α-Q4_K_M.gguf", "a", 1), file("β-Q8_0.gguf", "b", 2)];
        let leading_refs: Vec<&RepoFile> = leading.iter().collect();
        assert_eq!(available_tags(&leading_refs), "\n  Q4_K_M\n  Q8_0");
        assert!(select_files_to_download(&leading, Some("missing")).is_err());

        let after_sep = [
            file("model-é-Q4_K_M.gguf", "a", 1),
            file("model-ê-Q8_0.gguf", "b", 2),
        ];
        let after_sep_refs: Vec<&RepoFile> = after_sep.iter().collect();
        assert_eq!(
            available_tags(&after_sep_refs),
            "\n  \u{00c9}-Q4_K_M\n  \u{00ca}-Q8_0"
        );
    }

    #[test]
    fn select_files_to_download_prefers_q4_k_m_then_q8_0_by_default() {
        let files = vec![
            file("model-Q8_0.gguf", "a", 1),
            file("model-Q4_K_M.gguf", "b", 2),
            file("model-F16.gguf", "c", 3),
        ];
        let selected = select_files_to_download(&files, None).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].path, "model-Q4_K_M.gguf");
    }

    #[test]
    fn select_files_to_download_falls_back_to_the_first_model_file() {
        let files = vec![
            file("mmproj-model-bf16.gguf", "a", 1),
            file("model-F16.gguf", "b", 2),
        ];
        let selected = select_files_to_download(&files, None).unwrap();
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].path, "model-F16.gguf");
    }

    #[test]
    fn select_files_to_download_collects_every_shard_in_order() {
        let files = vec![
            file("model-Q4_K_M-00002-of-00003.gguf", "b", 2),
            file("model-Q4_K_M-00003-of-00003.gguf", "c", 3),
            file("model-Q4_K_M-00001-of-00003.gguf", "a", 1),
            file("other-Q4_K_M-00001-of-00002.gguf", "x", 9),
        ];
        let selected = select_files_to_download(&files, Some("Q4_K_M")).unwrap();
        assert_eq!(
            selected.iter().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            vec![
                "model-Q4_K_M-00001-of-00003.gguf",
                "model-Q4_K_M-00002-of-00003.gguf",
                "model-Q4_K_M-00003-of-00003.gguf",
            ]
        );
    }

    #[test]
    fn select_files_to_download_never_picks_a_non_first_shard_as_primary() {
        // Only shard 2 of 2 happens to mention the tag in this contrived
        // case; the algorithm must not treat it as a standalone primary.
        let files = vec![file("model-Q4_K_M-00002-of-00002.gguf", "b", 2)];
        assert!(select_files_to_download(&files, Some("Q4_K_M")).is_err());
    }

    #[test]
    fn select_files_to_download_errors_without_any_model_files() {
        let files = vec![file("README.md", "a", 1), file("mmproj-x.gguf", "b", 2)];
        assert!(select_files_to_download(&files, None).is_err());
    }

    #[test]
    fn extract_quant_bits_reads_the_first_digit_run_in_the_tag() {
        assert_eq!(extract_quant_bits("model-Q4_K_M.gguf"), 4);
        assert_eq!(extract_quant_bits("mmproj-BF16.gguf"), 16);
        assert_eq!(extract_quant_bits("mmproj-F32.gguf"), 32);
        assert_eq!(extract_quant_bits("model-Q8_0-00001-of-00003.gguf"), 8);
        assert_eq!(extract_quant_bits("no-digits-here.gguf"), 0);
    }

    #[test]
    fn find_best_mmproj_prefers_the_closest_quant_bit_depth() {
        // Mirrors the real unsloth/Qwen3.6-35B-A3B-GGUF layout: three
        // top-level mmproj variants alongside the selected top-level model
        // file — llama-server's own `-hf` picks BF16 here too (closest bit
        // depth to Q4_K_M's 4, tie broken by listing order).
        let files = vec![
            file("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "m", 1),
            file("mmproj-BF16.gguf", "a", 2),
            file("mmproj-F16.gguf", "b", 3),
            file("mmproj-F32.gguf", "c", 4),
        ];
        let best = find_best_mmproj(&files, "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf").unwrap();
        assert_eq!(best.path, "mmproj-BF16.gguf");
    }

    #[test]
    fn find_best_mmproj_prefers_a_deeper_shared_directory() {
        let files = vec![
            file("Q4_K_M/model-Q4_K_M.gguf", "m", 1),
            file("mmproj-F16.gguf", "a", 2),
            file("Q4_K_M/mmproj-F16.gguf", "b", 3),
        ];
        let best = find_best_mmproj(&files, "Q4_K_M/model-Q4_K_M.gguf").unwrap();
        assert_eq!(best.path, "Q4_K_M/mmproj-F16.gguf");
    }

    #[test]
    fn find_best_mmproj_returns_none_without_a_sidecar() {
        let files = vec![file("model-Q4_K_M.gguf", "m", 1)];
        assert!(find_best_mmproj(&files, "model-Q4_K_M.gguf").is_none());
    }

    /// The real `unsloth/Qwen3.8-Flash-Next-GGUF` layout: the heads live in
    /// their own `MTP/` folder, the model in a per-quantization one. The
    /// `shared-` head is the one to take, and `Q8_0` over `Q4_K_M`.
    #[test]
    fn find_best_mtp_prefers_a_shared_head_at_the_preferred_quant() {
        let files = vec![
            file(
                "UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
                "m",
                1,
            ),
            file("MTP/mtp-Qwen3.8-Flash-Next-BF16.gguf", "a", 7_770_760_320),
            file("MTP/mtp-Qwen3.8-Flash-Next-Q4_K_M.gguf", "b", 2_786_204_800),
            file("MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", "c", 4_137_429_120),
            file(
                "MTP/mtp-Qwen3.8-Flash-Next-shared-BF16.gguf",
                "d",
                5_227_963_456,
            ),
            file(
                "MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf",
                "e",
                1_907_151_936,
            ),
            file(
                "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf",
                "f",
                2_786_568_256,
            ),
        ];
        let best = find_best_mtp(&files).unwrap();
        assert_eq!(best.path, "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf");
    }

    /// The head sits in a directory that shares no prefix with the model's,
    /// which is precisely what `find_best_sibling` rejects — so a repository
    /// laid out this way must not be searched with it.
    #[test]
    fn the_sibling_search_cannot_see_a_head_in_its_own_folder() {
        let files = vec![
            file("UD-Q4_K_XL/model-UD-Q4_K_XL.gguf", "m", 1),
            file("MTP/mtp-model-shared-Q8_0.gguf", "a", 2),
        ];
        assert!(find_best_sibling(&files, "UD-Q4_K_XL/model-UD-Q4_K_XL.gguf", "mtp-").is_none());
        assert!(find_best_mtp(&files).is_some());
    }

    /// A repository with no head at all — every other model in the models
    /// directory — must add nothing to the download.
    #[test]
    fn find_best_mtp_returns_none_without_a_head() {
        let files = vec![
            file("model-Q4_K_M.gguf", "m", 1),
            file("mmproj-F16.gguf", "p", 2),
        ];
        assert!(find_best_mtp(&files).is_none());
    }

    /// Only the `mtp-` prefix names a head. A model whose own name merely
    /// contains the letters is a model.
    #[test]
    fn is_mtp_head_reads_the_prefix_not_the_whole_name() {
        assert!(is_mtp_head("MTP/mtp-model-shared-Q8_0.gguf"));
        assert!(is_mtp_head("mtp-model-Q8_0.gguf"));
        assert!(!is_mtp_head("model-mtp-Q8_0.gguf"));
        assert!(!is_mtp_head("MTP/README.md"));
    }

    #[test]
    fn urlencode_path_escapes_special_characters_but_not_slashes() {
        assert_eq!(
            urlencode_path("sub/model file.gguf"),
            "sub/model%20file.gguf"
        );
        assert_eq!(
            urlencode_path("bartowski/model-Q4_K_M.gguf"),
            "bartowski/model-Q4_K_M.gguf"
        );
    }
}
