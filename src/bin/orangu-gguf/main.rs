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

//! `orangu-gguf` — builds a model file.
//!
//! Two jobs, one binary, because they are two ends of the same pipeline:
//!
//! - Given a **manifest** of permissively-licensed repositories, train a
//!   model from random weights and write it as a GGUF file. Clone, train a
//!   tokenizer, pack the corpus, pretrain, export — every stage on disk in
//!   a work directory, so a run that stops picks up where it left off.
//! - Given an existing **model**, write it out at a different weight
//!   format: a K-quant or one of the two wide I-quants, from the
//!   full-precision file.
//!
//! What comes out is an ordinary GGUF file that `orangu-server` serves
//! natively, with no conversion step in between and nothing to install
//! beside this binary.
//!
//! The training is honest but it is not small. Everything runs on the CPU
//! in `f32`; the sizes and what each one costs are in the manual. `smoke`
//! finishes in minutes and exists to prove the pipeline end to end, and the
//! sizes above it are measured in days.

use anyhow::{Context, Result, bail};
use clap::Parser;
use orangu::gguf::GgufValue;
use orangu::profiling::profile;
use orangu::shell_completions;
use rayon::prelude::*;
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

mod accel;
mod aligned;
mod auto;
mod background;
mod bf16;
mod chat;
mod choose;
mod corpus;
mod cotrain;
mod eval;
mod frozen;
mod gemm;
mod gpu;
mod hf;
mod imatrix;
mod init;
mod inspect;
mod interval;
mod jobs;
mod kl;
mod lora;
mod manifest;
mod model;
mod model4;
mod moe;
mod moments;
mod node;
mod npu;
mod optimize;
mod pack;
mod pipeline;
mod place;
mod quant;
mod shards;
mod shell;
mod similar;
mod sizing;
mod speed;
mod spread;
mod stages;
mod state;
mod train;
mod vector;
mod virtual_model;
mod vocab;
mod wikipedia;
mod windows;
mod wire;
mod wizard;
mod write;

use manifest::Manifest;
use model4::{Arch, Config, Model};
use quant::Ftype;

/// The help text, with the two-letter short options in the column they
/// belong in. `{about-with-newline}`, `{usage-heading}`, `{usage}` and
/// `{positionals}` are filled in by the parser; the options are not.
const HELP: &str = "\
{about-with-newline}
{usage-heading} {usage}

Arguments:
{positionals}

Commands:
  wizard [FILE]               Ask questions and write a training YAML manifest

Options:
  -m,  --model <PATH>          Convert this GGUF file, checkpoint directory or HF repo instead of training
  -a,  --architecture <ARCH>   Architecture trained, overriding the manifest: qwen4exp or qwen35moe
  -ts, --training-size <SIZE>  Training size for this run, overriding the manifest
       --moe <KEY=VALUE,...>   Mixture of experts trained, overriding the manifest: experts=16,used=4
       --mtp                   Train a multi-token-prediction head in the model, overriding the manifest
       --no-mtp                Leave the multi-token-prediction head out, when training or converting
  -q,  --quantization <QUANT>  Weight format written, overriding the manifest
  -cs, --context-size <N>      Context length the model declares, overriding the manifest
  -o,  --output <FILE>         Where the model is written, overriding the manifest
       --imatrix <FILE>        Fit the quantization to this importance matrix file or HF repo
       --calibration <FILE>    Measure an importance matrix over this text and fit the quantization to it
       --imatrix-out <FILE>    With --calibration, write the measured importance matrix here and stop
       --list-quantizations    List the weight formats a manifest's quantization accepts
       --max-size <SIZE>       With -q auto, the most bytes of weights the file may take
       --max-kl <NATS>         With -q auto, the most KL from the source over the calibration text
       --kl-chunks <N>         With -q auto or --kl, the 512-token chunks of the text KL is measured over
       --tensor-type <PATTERN=TYPE>
                               Write tensors whose name matches PATTERN as TYPE (repeatable)
       --info <FILE>           Print a compact summary of a model file
       --dump <FILE>           Print a model file's metadata and tensor table
       --hash <FILE>           Print a content hash of every tensor in a model file
       --compare <A> <B>       Compare two model files' metadata and tensors
       --split-max-size <SIZE> Write the model as shards of at most SIZE each
       --split-max-tensors <N> Write the model as shards of at most N tensors each
       --keep-split            Write a shard set as the source set is cut
       --merge <FILE>          Join a shard set, named by its first shard, into one file
       --virtual <MANIFEST>    Write the virtual model this JSON manifest describes to -o
  -f,  --force                 With --virtual, replace an existing file without asking
       --set <KEY=TYPE:VALUE>  Set a metadata key, in place when no format is given (repeatable)
       --delete <KEY>          Delete a metadata key, in place when no format is given (repeatable)
       --override-kv <KEY=TYPE:VALUE>
                               Write this metadata key into the output (repeatable)
       --pure                  Quantize every tensor that may be to the format's base type
       --allow-requantize      Accept a quantized source, rounding its tensors a second time
       --worker                Join the [workers] channel as a node that takes a share of building a model
       --channel               List the nodes of the [workers] channel, servers and gguf nodes
       --config <FILE>         Read [workers] from this file instead of orangu-gguf.conf
       --background            Run in the background, with all output in the log file and none on the console
       --perplexity <TEXT>     Print the perplexity of the -m model over this text
       --kl <SOURCE> <CANDIDATE>
                               Print how far CANDIDATE's predictions are from SOURCE's over --text
       --text <FILE>           With --kl, the text both models read
       --device <DEVICE>       Where --kl, --perplexity, -q auto and --calibration read: auto, cpu, or a card by number or name
       --kl-save               With --kl, record the result in CANDIDATE's metadata
       --flamegraph <PATH>     Record a CPU flamegraph of the run and render it here
       --flamegraph-freq <HZ>  Sampling frequency in Hz for --flamegraph [default: 999]
       --flamegraph-call-graph <MODE>
                               Call-graph mode for --flamegraph: fp or dwarf [default: fp]
       --flamegraph-png        Also render a PNG beside the flamegraph SVG
  -s,  --shell-completions     Print shell completion script for the detected shell and exit
  -h,  --help                  Print help
  -V,  --version               Print version
";

#[derive(Parser, Debug)]
#[command(
    name = "orangu-gguf",
    version = orangu::build_info::id(),
    about = "Build a model from a manifest, or convert one to another weight format",
    // Nothing sensible happens with no arguments — there is no manifest to
    // read and no model to convert — so show what the arguments are rather
    // than a one-line complaint about their absence.
    arg_required_else_help = true,
    args_conflicts_with_subcommands = true,
    // The options block is written out rather than generated, for one
    // reason: `-ts` and `-cs` are two letters behind a single dash, and an
    // argument parser's flags column has room for one. They are what this
    // tool is documented to take, so they are what its help shows.
    // `every_option_appears_in_the_help` is what keeps this block honest.
    help_template = HELP
)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,

    /// JSON or YAML manifest describing the model and what to train on.
    #[arg(value_name = "MANIFEST")]
    manifest: Option<PathBuf>,

    /// Convert this GGUF file, checkpoint directory or HF repo instead of training.
    #[arg(short = 'm', long, value_name = "PATH")]
    model: Option<PathBuf>,

    /// Architecture trained, overriding the manifest: `qwen4exp` or `qwen35moe`.
    #[arg(short = 'a', long, value_name = "ARCH", conflicts_with = "model")]
    architecture: Option<String>,

    /// Training size for this run, overriding the manifest.
    #[arg(long = "training-size", value_name = "SIZE")]
    training_size: Option<String>,

    /// Mixture of experts trained, overriding the manifest: `experts=16,used=4`.
    #[arg(long, value_name = "KEY=VALUE,...", value_parser = moe::Moe::parse, conflicts_with = "model")]
    moe: Option<moe::Moe>,

    /// Train a multi-token-prediction head in the model, overriding the manifest.
    #[arg(long, conflicts_with_all = ["model", "no_mtp"])]
    mtp: bool,

    /// Leave the multi-token-prediction head out, when training or converting.
    #[arg(long = "no-mtp")]
    no_mtp: bool,

    /// Weight format written, overriding the manifest.
    #[arg(short = 'q', long, value_name = "QUANT")]
    quantization: Option<String>,

    /// Context length the model declares, overriding the manifest.
    #[arg(long = "context-size", value_name = "N")]
    context_size: Option<String>,

    /// Where the model is written, overriding the manifest.
    #[arg(short = 'o', long, value_name = "FILE")]
    output: Option<PathBuf>,

    /// Fit the quantization to this importance matrix file or HF repo.
    #[arg(long, value_name = "FILE")]
    imatrix: Option<PathBuf>,

    /// Measure an importance matrix over this text and fit the quantization to it.
    #[arg(long, value_name = "FILE")]
    calibration: Option<PathBuf>,

    /// With --calibration, write the measured importance matrix here and stop.
    #[arg(long = "imatrix-out", value_name = "FILE", requires = "calibration")]
    imatrix_out: Option<PathBuf>,

    /// List the weight formats a manifest's `quantization` accepts and exit.
    #[arg(long = "list-quantizations")]
    list_quantizations: bool,

    /// With -q auto, the most bytes of weights the file may take.
    #[arg(long = "max-size", value_name = "SIZE")]
    max_size: Option<String>,

    /// With -q auto, the most KL from the source over the calibration text.
    #[arg(long = "max-kl", value_name = "NATS")]
    max_kl: Option<f64>,

    /// With -q auto or --kl, the 512-token chunks of the text KL is measured over.
    #[arg(long = "kl-chunks", value_name = "N", value_parser = clap::value_parser!(u32).range(2..))]
    kl_chunks: Option<u32>,

    /// Write tensors whose name matches PATTERN as TYPE (repeatable).
    #[arg(long = "tensor-type", value_name = "PATTERN=TYPE")]
    tensor_type: Vec<String>,

    /// Print a compact summary of a model file.
    #[arg(long, value_name = "FILE", conflicts_with_all = [
        "dump", "hash", "compare", "perplexity", "kl", "worker", "channel",
        "merge", "virtual_model", "model", "manifest", "list_quantizations", "shell_completions"
    ])]
    info: Option<PathBuf>,

    /// Print a model file's metadata and tensor table.
    #[arg(long, value_name = "FILE")]
    dump: Option<PathBuf>,

    /// Print a content hash of every tensor in a model file.
    #[arg(long, value_name = "FILE")]
    hash: Option<PathBuf>,

    /// Compare two model files' metadata and tensors.
    #[arg(long, num_args = 2, value_names = ["A", "B"])]
    compare: Option<Vec<PathBuf>>,

    /// Write the model as shards of at most SIZE each.
    #[arg(long = "split-max-size", value_name = "SIZE")]
    split_max_size: Option<String>,

    /// Write the model as shards of at most N tensors each.
    #[arg(long = "split-max-tensors", value_name = "N")]
    split_max_tensors: Option<usize>,

    /// Write a shard set as the source set is cut.
    #[arg(long = "keep-split")]
    keep_split: bool,

    /// Join a shard set, named by its first shard, into one file.
    #[arg(long, value_name = "FILE")]
    merge: Option<PathBuf>,

    /// Write the virtual model this JSON manifest describes to `-o`.
    #[arg(long = "virtual", value_name = "MANIFEST", requires = "output", conflicts_with_all = ["manifest", "model"])]
    virtual_model: Option<PathBuf>,

    /// With `--virtual`, replace an existing file without asking.
    #[arg(short = 'f', long, requires = "virtual_model")]
    force: bool,

    /// Set a metadata key, in place when no format is given (repeatable).
    #[arg(long, value_name = "KEY=TYPE:VALUE")]
    set: Vec<String>,

    /// Delete a metadata key, in place when no format is given (repeatable).
    #[arg(long, value_name = "KEY")]
    delete: Vec<String>,

    /// Write this metadata key into the output (repeatable).
    #[arg(long = "override-kv", value_name = "KEY=TYPE:VALUE")]
    override_kv: Vec<String>,

    /// Quantize every tensor that may be to the format's base type.
    #[arg(long)]
    pure: bool,

    /// Accept a quantized source, rounding its tensors a second time.
    #[arg(long = "allow-requantize")]
    allow_requantize: bool,

    /// Join the [workers] channel as a node that takes a share of building a model.
    #[arg(long)]
    worker: bool,

    /// List the nodes of the [workers] channel, servers and gguf nodes.
    #[arg(long)]
    channel: bool,

    /// Read [workers] from this file instead of orangu-gguf.conf.
    #[arg(long, value_name = "FILE")]
    config: Option<PathBuf>,

    /// Run in the background, with all output in the log file and none on the console.
    #[arg(long)]
    background: bool,

    /// Print the perplexity of the -m model over this text.
    #[arg(long, value_name = "TEXT", requires = "model")]
    perplexity: Option<PathBuf>,

    /// Print how far CANDIDATE's predictions are from SOURCE's over --text.
    #[arg(long, num_args = 2, value_names = ["SOURCE", "CANDIDATE"], requires = "text")]
    kl: Option<Vec<PathBuf>>,

    /// Where --kl, --perplexity, -q auto and --calibration read: auto, cpu, a card by number or name, cuda[:N], rocm[:N].
    #[arg(long, value_name = "DEVICE")]
    device: Option<String>,

    /// With --kl, the text both models read.
    #[arg(long, value_name = "FILE", requires = "kl")]
    text: Option<PathBuf>,

    /// With --kl, record the result in CANDIDATE's metadata.
    #[arg(long = "kl-save", requires = "kl")]
    kl_save: bool,

    /// Record a CPU flamegraph of the run and render it here.
    #[arg(long, value_name = "PATH")]
    flamegraph: Option<PathBuf>,

    /// Sampling frequency in Hz for `--flamegraph`.
    #[arg(long = "flamegraph-freq", default_value_t = 999, value_name = "HZ")]
    flamegraph_freq: u32,

    /// Call-graph mode for `--flamegraph`: `fp` or `dwarf`.
    #[arg(
        long = "flamegraph-call-graph",
        default_value = "fp",
        value_name = "MODE"
    )]
    flamegraph_call_graph: String,

    /// Also render a PNG beside the flamegraph SVG.
    #[arg(long = "flamegraph-png", default_value_t = false)]
    flamegraph_png: bool,

    /// Print the shell completion script for the detected shell and exit.
    #[arg(short = 's', long = "shell-completions")]
    shell_completions: bool,
}

/// This binary's three completion scripts, for the shared
/// `-s`/`--shell-completions` detection in `orangu::shell_completions`.
const COMPLETION_SCRIPTS: shell_completions::Scripts = shell_completions::Scripts {
    bash: shell::BASH,
    zsh: shell::ZSH,
    fish: shell::FISH,
    powershell: shell::POWERSHELL,
};

/// A fixed glibc `mmap` threshold, so freed activations leave the per-thread arenas.
fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `mallopt` only changes allocator parameters.
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 1 << 20);
    }
}

#[derive(clap::Subcommand, Debug)]
enum Command {
    /// Ask questions and write a training YAML manifest without starting training.
    Wizard {
        /// New YAML file to create; existing files are never overwritten.
        #[arg(default_value = "training.yaml")]
        file: PathBuf,
        /// Use the tiny pipeline shape and a recursive local directory source.
        #[arg(long, group = "trial", conflicts_with = "smoke")]
        tiny: bool,
        /// Use the smoke pipeline shape and a recursive local directory source.
        #[arg(long, group = "trial")]
        smoke: bool,
        /// Directory to train on in tiny/smoke mode; defaults to the current directory.
        #[arg(long, value_name = "DIR", requires = "trial")]
        directory: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let args = Args::parse_from(normalize(std::env::args_os()));

    if let Some(Command::Wizard {
        file,
        tiny,
        smoke,
        directory,
    }) = &args.command
    {
        let preset = if *tiny {
            Some("tiny")
        } else if *smoke {
            Some("smoke")
        } else {
            None
        };
        return wizard::run(
            file,
            wizard::Options {
                preset,
                directory: directory.clone(),
            },
            prepare_wizard,
        );
    }

    if args.shell_completions {
        return shell_completions::print("orangu-gguf", &COMPLETION_SCRIPTS);
    }

    node::configure(args.config.clone());
    if args.background {
        background::start()?;
        // There is nobody to ask.
        if let (Some(_), Some(output), false) = (&args.virtual_model, &args.output, args.force)
            && output.exists()
        {
            bail!(
                "{} exists; --background needs --force to replace it",
                output.display()
            );
        }
    }

    tune_allocator();
    stages::init();
    stages::machine();
    stages::phase("start");

    if args.list_quantizations {
        for ftype in Ftype::ALL {
            println!("{:<8} {}", ftype.name(), ftype.description());
        }
        return Ok(());
    }
    if let Some(text) = &args.perplexity {
        let model = listed(
            args.model
                .as_deref()
                .context("--perplexity needs -m MODEL")?,
        )?;
        let place = place::Place::choose(args.device.as_deref().unwrap_or("auto"))?;
        let links = jobs::claim_for("perplexity");
        let tally = jobs::perplexity(&model, text, kl::CHUNK, &place, links)?;
        let (perplexity, error) = tally.perplexity();
        println!(
            "perplexity {perplexity:.4} +/- {error:.5}, {} tokens scored in windows of {}",
            tally.count,
            kl::CHUNK
        );
        return Ok(());
    }
    if let (Some(pair), Some(text)) = (&args.kl, &args.text) {
        let (source, candidate) = (listed(&pair[0])?, listed(&pair[1])?);
        let place = place::Place::choose(args.device.as_deref().unwrap_or("auto"))?;
        let request = eval::Request {
            source: &source,
            candidate: &candidate,
            text,
            chunks: args.kl_chunks.map(|n| n as usize),
            place: &place,
        };
        let compared = request.run()?;
        eval::print(&compared);
        if args.kl_save {
            request.save(&compared)?;
            println!("recorded in        {}", candidate.display());
        }
        return Ok(());
    }
    if args.worker || args.channel {
        let settings = node::Settings::load(args.config.as_deref())?.ok_or_else(|| {
            anyhow::anyhow!(
                "no channel to join: give orangu-gguf.conf a [workers] section with a name \
                 (and the secret, when the channel has one)"
            )
        })?;
        return if args.worker {
            node::Worker::serve(settings)
        } else {
            node::list(&settings)
        };
    }
    if let Some(path) = &args.info {
        return inspect::info(&listed(path)?);
    }
    if let Some(path) = &args.dump {
        return inspect::dump(&listed(path)?);
    }
    if let Some(manifest) = &args.virtual_model {
        return virtual_model::write(manifest, args.output.as_deref(), |output| {
            Ok(args.force || confirm(&format!("Overwrite {}? [y/N]: ", output.display()))?)
        });
    }
    if let Some(path) = &args.hash {
        return inspect::hash(&listed(path)?);
    }
    if let Some(pair) = &args.compare {
        return inspect::compare(&listed(&pair[0])?, &listed(&pair[1])?);
    }
    let layout = layout_of(&args)?;
    if let Some(path) = &args.merge {
        return merge(&listed(path)?, args.output.as_deref(), &layout);
    }

    match (&args.manifest, &args.model) {
        (Some(manifest), None) => build(&args, manifest),
        (None, Some(model)) => {
            // Nothing here has a manifest to take a default from, so the
            // command line keeps one of its own.
            // `-q auto` chooses within the standard `Q4_K_M`, planned first.
            let requested = args.quantization.as_deref().unwrap_or("bf16");
            let auto = requested.eq_ignore_ascii_case("auto").then_some(());
            let options = optimize::Options {
                max_bytes: args
                    .max_size
                    .as_deref()
                    .map(optimize::parse_size)
                    .transpose()?,
                max_kl: args.max_kl,
                kl_chunks: args.kl_chunks.map(|n| n as usize),
                device: args.device.clone(),
                text: args.calibration.clone(),
                overrides: args
                    .tensor_type
                    .iter()
                    .map(|t| optimize::parse_override(t))
                    .collect::<Result<_>>()?,
            };
            if auto.is_none()
                && (options.max_bytes.is_some()
                    || options.max_kl.is_some()
                    || options.kl_chunks.is_some())
            {
                bail!("--max-size, --max-kl and --kl-chunks go with -q auto");
            }
            match (auto, &args.imatrix, &args.calibration) {
                (Some(()), _, None) => bail!(
                    "-q auto needs --calibration TEXT: it measures each choice's KL over that text"
                ),
                (None, Some(_), Some(_)) => bail!(
                    "--imatrix and --calibration are alternatives, except with -q auto, where \
                     the matrix comes from --imatrix and the KL is measured over --calibration"
                ),
                _ => {}
            }
            let ftype = if auto.is_some() {
                Ftype::Q4KM
            } else {
                Ftype::parse(requested)?
            };
            let matrix = args
                .imatrix
                .as_deref()
                .map(imatrix::Loaded::open)
                .transpose()?;
            // A matrix given with --imatrix is used as it is; the text is
            // then only what -q auto measures KL over.
            let place = || place::Place::choose(args.device.as_deref().unwrap_or("auto"));
            let calibrated = |source: &Path| -> Result<Option<imatrix::Loaded>> {
                args.calibration
                    .as_deref()
                    .filter(|_| args.imatrix.is_none())
                    .map(|text| {
                        imatrix::Loaded::open(&imatrix::measure(source, text, None, &place()?)?)
                    })
                    .transpose()
            };
            // `--imatrix-out`: measure into that file and stop.
            let measure_only = |source: &Path| -> Result<Option<()>> {
                let (Some(out), Some(text)) = (&args.imatrix_out, &args.calibration) else {
                    return Ok(None);
                };
                let written = imatrix::measure(source, text, Some(out), &place()?)?;
                println!("wrote {}", written.display());
                Ok(Some(()))
            };
            // A file or checkpoint directory here; then a model the server
            // lists, by name or NR; then a Hugging Face repository.
            let file = if model.is_file() {
                Some(model.clone())
            } else if !model.exists() {
                listed(model).ok()
            } else {
                None
            };
            if let Some(path) = file {
                // No format: the tensors are copied as stored.
                if args.quantization.is_none()
                    && (layout.split.is_set()
                        || layout.keep_split
                        || layout.no_mtp
                        || !layout.edits.is_empty())
                {
                    return rewrite(&path, args.output.as_deref(), &layout);
                }
                if measure_only(&path)?.is_some() {
                    return Ok(());
                }
                let measured = calibrated(&path)?;
                return convert(
                    args.output.as_deref(),
                    &path,
                    ftype,
                    measured.as_ref().or(matrix.as_ref()),
                    &options,
                    auto.is_some(),
                    &layout,
                );
            }
            match hf::locate(model)? {
                Some(checkpoint) => {
                    // A checkpoint is measured as the BF16 file it converts
                    // to, which is kept beside the result.
                    let measured = match &args.calibration {
                        Some(_) => {
                            let source =
                                hf::run(&checkpoint, None, Ftype::Bf16, None, !layout.no_mtp)?;
                            if measure_only(&source)?.is_some() {
                                return Ok(());
                            }
                            calibrated(&source)?
                        }
                        None => None,
                    };
                    let matrix = measured.as_ref().or(matrix.as_ref());
                    if auto.is_some() {
                        // Chosen from the BF16 file the checkpoint converts to.
                        let source = hf::run(&checkpoint, None, Ftype::Bf16, None, !layout.no_mtp)?;
                        return convert(
                            args.output.as_deref(),
                            &source,
                            ftype,
                            matrix,
                            &options,
                            true,
                            &layout,
                        );
                    }
                    if layout.pure || layout.requantize || layout.keep_split {
                        bail!(
                            "--pure, --allow-requantize and --keep-split apply to a GGUF source; \
                             convert the checkpoint first"
                        );
                    }
                    let written = hf::run(
                        &checkpoint,
                        args.output.clone(),
                        ftype,
                        matrix,
                        !layout.no_mtp,
                    )?;
                    finish_checkpoint(&written, &layout)
                }
                None => bail!(
                    "{} is not a model file, a checkpoint or a listed model",
                    model.display()
                ),
            }
        }
        (Some(_), Some(_)) => bail!(
            "give a manifest to train from, or --model to convert an existing file — not both"
        ),
        (None, None) => bail!(
            "nothing to do: pass a manifest to train from, or --model to convert an \
             existing file — orangu-gguf --help lists both"
        ),
    }
}

/// Fill known training settings without loading weights or starting a run.
fn prepare_wizard(value: &mut serde_json::Value) -> Result<()> {
    let manifest = Manifest::parse(&serde_json::to_string(value)?)?;
    let mut settings = manifest::wizard_defaults();
    settings.as_object_mut().unwrap().extend(
        value
            .as_object()
            .context("wizard manifest is not an object")?
            .clone(),
    );
    *value = settings;
    let (experts, used, width, shared_width, balance, learning_rate) =
        if let Some(path) = &manifest.init {
            let init = init::Init::open(path)?;
            value["architecture"] = init.cfg.arch.name().into();
            value["training_size"] = init.label().into();
            value["context_size"] = init.cfg.context.to_string().into();
            value["vocab_size"] = init.cfg.vocab.into();
            value["mtp"] = init.cfg.mtp.into();
            value["sequence_length"] = manifest.sequence_length.min(init.cfg.context).into();
            value["lora"] = serde_json::to_value(&manifest.lora)?;
            (
                init.cfg.experts,
                init.cfg.experts_used,
                init.cfg.expert_ffn,
                init.cfg.shared_ffn,
                init.cfg.aux_coef,
                init::LEARNING_RATE,
            )
        } else {
            let (_, size, _) = shape(&manifest, manifest.vocab_size)?;
            (
                size.experts,
                size.experts_used,
                size.expert_ffn,
                size.shared_ffn,
                size.aux_coef,
                size.peak_lr(),
            )
        };
    if experts > 0 {
        value["moe"] = serde_json::json!({"experts":experts,"used":used,"width":width,"shared_width":shared_width});
        value["moe"]["balance"] = serde_json::from_str(&balance.to_string())?;
    }
    value["learning_rate"] = serde_json::from_str(&learning_rate.to_string())?;
    for (repo, parsed) in value["repositories"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(&manifest.repositories)
    {
        repo["weight"] = parsed.weight.into();
    }
    let result = Manifest::parse(&serde_json::to_string(value)?)?;
    parse_context(&result.context_size)?;
    Ftype::parse(&result.quantization)?;
    Ok(())
}

/// The layout and metadata options of the command line.
fn layout_of(args: &Args) -> Result<Layout> {
    let mut edits = Vec::new();
    for text in args.set.iter().chain(&args.override_kv) {
        edits.push(shards::parse_set(text)?);
    }
    for key in &args.delete {
        edits.push(shards::Edit::Delete(key.clone()));
    }
    if args.split_max_tensors == Some(0) {
        bail!("--split-max-tensors 0 would put no tensor anywhere");
    }
    let max_bytes = args
        .split_max_size
        .as_deref()
        .map(optimize::parse_size)
        .transpose()?;
    if max_bytes == Some(0) {
        bail!("--split-max-size 0 would put no tensor anywhere");
    }
    Ok(Layout {
        split: shards::Split {
            max_bytes,
            max_tensors: args.split_max_tensors,
        },
        keep_split: args.keep_split,
        pure: args.pure,
        requantize: args.allow_requantize,
        no_mtp: args.no_mtp,
        edits,
    })
}

/// Asks `prompt` on the terminal; anything but yes, and no answer, is a no.
fn confirm(prompt: &str) -> Result<bool> {
    use std::io::Write;
    print!("{prompt}");
    std::io::stdout().flush().ok();
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .context("reading the answer")?;
    Ok(matches!(line.trim().to_lowercase().as_str(), "y" | "yes"))
}

/// Writes `source` again with every tensor as stored: cut into new shards,
/// or with its metadata changed — in place, when no output is named and
/// nothing is re-cut.
fn rewrite(source: &Path, output: Option<&Path>, layout: &Layout) -> Result<()> {
    if layout.pure || layout.requantize {
        bail!("--pure and --allow-requantize go with -q: without a format nothing is quantized");
    }
    if layout.keep_split && layout.split.is_set() {
        bail!("--keep-split keeps the source's shards; --split-max-* cuts new ones — give one");
    }
    let set = layout.open(source)?;
    if layout.no_mtp && output.is_none() && !layout.split.is_set() {
        bail!("--no-mtp writes a new file: name it with --output");
    }
    if !layout.split.is_set() && output.is_none() {
        if layout.edits.is_empty() {
            bail!("nothing to change: name an output, a shard limit or a metadata edit");
        }
        let first = &set.paths[0];
        let in_place = shards::edit(first, &layout.edits)?;
        println!(
            "{} {}",
            if in_place {
                "edited in place:"
            } else {
                "the header changed size, so the file was rewritten:"
            },
            first.display()
        );
        return Ok(());
    }
    let mut metadata = set.metadata.clone();
    shards::apply(&mut metadata, &layout.edits)?;
    let groups = if layout.split.is_set() {
        copy_groups(&set, &metadata, &layout.split)?
    } else {
        set.shard_groups()
    };
    let output = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| source.with_file_name(format!("{}.gguf", shards::set_stem(source))));
    write_copy(&set, &output, &metadata, &groups)
}

/// The shards a byte-for-byte copy of `set` is cut into.
fn copy_groups(
    set: &shards::Source,
    metadata: &[(String, GgufValue)],
    split: &shards::Split,
) -> Result<Vec<Vec<usize>>> {
    let sizes: Vec<u64> = (0..set.tensors.len())
        .map(|i| write::aligned(set.bytes(i).len() as u64, set.alignment))
        .collect();
    let records: Vec<(&str, &[u64], u32)> = set
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t.dims.as_slice(), t.ggml_type))
        .collect();
    let head = shards::mtp_tensors(metadata, set.tensors.iter().map(|t| t.name.as_str()));
    Ok(shards::groups(
        &sizes,
        &head,
        split,
        shards::overheads(metadata, &records, set.alignment)?,
    ))
}

/// `--merge`: a shard set into one file, or re-cut to new limits.
fn merge(source: &Path, output: Option<&Path>, layout: &Layout) -> Result<()> {
    if layout.pure || layout.requantize || layout.keep_split {
        bail!(
            "--merge copies tensors as stored: --pure, --allow-requantize and --keep-split do not apply"
        );
    }
    let set = layout.open(source)?;
    if !set.is_split() {
        bail!(
            "{} is one file, not the first shard of a set",
            source.display()
        );
    }
    let mut metadata = set.metadata.clone();
    shards::apply(&mut metadata, &layout.edits)?;
    let groups = copy_groups(&set, &metadata, &layout.split)?;
    let output = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| source.with_file_name(format!("{}.gguf", shards::set_stem(source))));
    write_copy(&set, &output, &metadata, &groups)
}

fn write_copy(
    set: &shards::Source,
    output: &Path,
    metadata: &[(String, GgufValue)],
    groups: &[Vec<usize>],
) -> Result<()> {
    let started = Instant::now();
    println!(
        "source      {} ({} tensors in {} file{})",
        set.paths[0].display(),
        set.tensors.len(),
        set.paths.len(),
        if set.paths.len() == 1 { "" } else { "s" }
    );
    let count = groups.len();
    println!(
        "output      {} ({count} file{})\n",
        shards::shard_path(output, 0, count).display(),
        if count == 1 { "" } else { "s" }
    );
    let written = shards::copy(set, output, metadata, groups)?;
    println!(
        "\nwrote {} in {count} file{} in {}",
        bytes(written),
        if count == 1 { "" } else { "s" },
        train::format_duration(started.elapsed().as_secs_f64())
    );
    Ok(())
}

/// A checkpoint's converted file, cut into shards or edited as asked.
fn finish_checkpoint(written: &Path, layout: &Layout) -> Result<()> {
    if layout.split.is_set() {
        let set = shards::Source::open(written)?;
        let mut metadata = set.metadata.clone();
        shards::apply(&mut metadata, &layout.edits)?;
        let groups = copy_groups(&set, &metadata, &layout.split)?;
        if groups.len() > 1 {
            write_copy(&set, written, &metadata, &groups)?;
            drop(set);
            fs::remove_file(written).with_context(|| format!("removing {}", written.display()))?;
            return Ok(());
        }
    }
    if !layout.edits.is_empty() {
        shards::edit(written, &layout.edits)?;
    }
    Ok(())
}

/// A model file named by path, or by the name or NR `orangu-server list`
/// shows for it in the configured models directory.
pub(crate) fn listed(model: &Path) -> Result<PathBuf> {
    if model.is_file() {
        return Ok(model.to_path_buf());
    }
    let models = hf::models_dir().with_context(|| {
        format!(
            "{} is not a file, and no models directory is configured to look it up in",
            model.display()
        )
    })?;
    orangu::model_spec::resolve_show_target(&models, &model.to_string_lossy())
}

/// Rewrites the two multi-letter short options into their long spellings.
///
/// `-ts` and `-cs` are what the tool is documented to take, and a single
/// dash followed by two letters is a *group of two short flags* to any
/// ordinary argument parser — `-ts` would be `-t -s`. Rewriting them here
/// keeps both spellings working without inventing a second parser.
fn normalize(args: impl Iterator<Item = OsString>) -> Vec<OsString> {
    args.map(|arg| {
        let Some(text) = arg.to_str() else { return arg };
        let (name, rest) = match text.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => (text, None),
        };
        let long = match name {
            "-ts" => "--training-size",
            "-cs" => "--context-size",
            _ => return arg,
        };
        match rest {
            Some(value) => OsString::from(format!("{long}={value}")),
            None => OsString::from(long),
        }
    })
    .collect()
}

/// Parses a context length, which is conventionally written in thousands
/// (`256k`) rather than as the 262144 it means.
fn parse_context(value: &str) -> Result<usize> {
    let text = value.trim().to_ascii_lowercase();
    let (digits, multiplier) = match text.strip_suffix('k') {
        Some(digits) => (digits, 1024),
        None => match text.strip_suffix('m') {
            Some(digits) => (digits, 1024 * 1024),
            None => (text.as_str(), 1),
        },
    };
    let count: f64 = digits
        .parse()
        .with_context(|| format!("{value:?} is not a context length"))?;
    let tokens = (count * multiplier as f64) as usize;
    if tokens == 0 {
        bail!("a context length of zero is not a context length");
    }
    Ok(tokens)
}

/// Checks that the tokenizer can reproduce corpus text exactly.
///
/// A byte-level vocabulary has no excuse for losing anything: every byte
/// has a token. A round trip that does not come back identical means the
/// merge table and the encoder disagree, which shows up later only as a
/// model that was trained on token sequences no prompt will ever produce.
fn verify_round_trip(encoder: &dyn pack::Encode, files: &[PathBuf]) -> Result<()> {
    let sampled: Vec<&PathBuf> = files
        .iter()
        .step_by((files.len() / 16).max(1))
        .take(16)
        .collect();
    // Sixteen independent documents, and reading one is I/O — there is no
    // reason for them to take turns.
    let failed: Vec<&PathBuf> = sampled
        .par_iter()
        .filter(|path| {
            let Some(text) = corpus::read_document(path) else {
                return false;
            };
            let sample: String = text.chars().take(4000).collect();
            encoder.decode(&encoder.encode(&sample)) != sample
        })
        .copied()
        .collect();
    if let Some(path) = failed.first() {
        bail!(
            "the tokenizer does not reproduce {}: its vocabulary and merge table disagree, or it \
             changes the text it reads",
            path.display()
        );
    }
    println!("tokenizer: round-trips {} sampled documents", sampled.len());
    Ok(())
}

/// The full pipeline: corpus, tokenizer, packed tokens, training, export.
/// Starts sampling this process, if the run asked for a flamegraph.
///
/// The pool is warmed first, and that is not a nicety. `perf record -p`
/// attaches to the threads that exist at the moment it starts and never
/// picks up ones created later, and rayon builds its workers lazily — on a
/// run whose corpus is already packed, the first parallel region is inside
/// training, so a recorder started before it would sample the main thread
/// and nothing else, and still produce a confident-looking flamegraph of a
/// program doing one thing at a time.
fn start_profile(args: &Args, label: &str) -> Result<Option<profile::Recorder>> {
    let Some(path) = &args.flamegraph else {
        return Ok(None);
    };
    rayon::broadcast(|_| {});
    let recorder = profile::Recorder::start(profile::Options {
        svg: path.clone(),
        pid: std::process::id(),
        freq: args.flamegraph_freq,
        call_graph: args.flamegraph_call_graph.clone(),
        png: args.flamegraph_png,
        title: format!("orangu-gguf · {label}"),
        keep_data: false,
    })?;
    Ok(Some(recorder))
}

/// Renders what was recorded, and says what it saw.
///
/// Reported rather than propagated: a run that trained for hours and then
/// could not render its profile has still produced the model, and losing
/// that to a missing `perf` would be the wrong trade.
fn finish_profile(recorder: Option<profile::Recorder>) {
    let Some(recorder) = recorder else { return };
    match recorder.finish() {
        Ok(summary) => {
            println!(
                "\nprofile    {} ({} samples, {:.1} cores busy)",
                summary.svg.display(),
                summary.samples,
                summary.cores_busy
            );
            println!("           {}", summary.folded.display());
            if let Some(png) = &summary.png {
                println!("           {}", png.display());
            }
        }
        Err(why) => eprintln!("\nprofile    not written: {why:#}"),
    }
}

/// The command line's overrides, applied onto the manifest rather than
/// carried beside it, so everything downstream reads one description of the
/// run.
fn override_manifest(manifest: &mut Manifest, args: &Args) {
    for (field, given) in [
        (&mut manifest.architecture, &args.architecture),
        (&mut manifest.training_size, &args.training_size),
        (&mut manifest.quantization, &args.quantization),
        (&mut manifest.context_size, &args.context_size),
    ] {
        if let Some(value) = given {
            field.clone_from(value);
        }
    }
    if let Some(moe) = &args.moe {
        manifest.moe.update(moe);
    }
    if args.mtp || args.no_mtp {
        manifest.mtp = args.mtp;
    }
    if let Some(output) = &args.output {
        manifest.output = Some(output.clone());
    }
}

fn build(args: &Args, manifest_path: &Path) -> Result<()> {
    let started = Instant::now();
    let mut manifest = Manifest::load(manifest_path)?;
    override_manifest(&mut manifest, args);

    let ftype = Ftype::parse(&manifest.quantization)?;
    // Refused here rather than at the end: the matrix is measured on the
    // trained model, so without a text to measure it over the run would
    // train for nothing.
    if ftype.needs_importance() && manifest.calibration.is_none() {
        bail!(
            "{} needs an importance matrix: give the manifest a \"calibration\" text to \
             measure it over",
            ftype.name()
        );
    }
    let init = manifest.init.as_deref().map(init::Init::open).transpose()?;
    if let Some(init) = &init
        && init.cfg.arch.only_adapted()
        && manifest.lora.is_none()
    {
        bail!(
            "{} is {}, whose weights are not trained here, only a LoRA beside them: give the \
             manifest a \"lora\"",
            init.path.display(),
            init.cfg.arch.name()
        );
    }
    // A LoRA is trained beside the file's weights, which stay in it.
    let from_file = |init: &init::Init| -> Result<Config> {
        Ok(Config {
            beside: match &manifest.lora {
                Some(settings) => Some(frozen::Beside {
                    file: jobs::ModelRef::of(&init.path)?,
                    lora: settings.clone(),
                }),
                None => None,
            },
            ..init.cfg.clone()
        })
    };
    let (expected, name) = match &init {
        Some(init) => (from_file(init)?, init.label()),
        None => {
            let (arch, size, name) = shape(&manifest, manifest.vocab_size)?;
            let context = parse_context(&manifest.context_size)?;
            let cfg = Config {
                mtp: manifest.mtp,
                ..Config::from_size(arch, &size, manifest.vocab_size, 0, context)
            };
            (cfg, name)
        }
    };
    let context = expected.context;

    let work = match &manifest.work_dir {
        Some(dir) => dir.clone(),
        None => default_work_dir(manifest_path)?,
    };
    fs::create_dir_all(&work)
        .with_context(|| format!("creating the work directory {}", work.display()))?;
    let corpus_dir = work.join("corpus");
    let vocab_path = work.join("tokenizer.json");
    let mut streams = pack::Streams::of(&work);
    if let Some(init) = &init {
        streams.tokenizer = init.stamp();
        if !manifest.conversations.is_empty() {
            streams.tokenizer += &format!(":{}", chat_stamp(&manifest, init)?);
            if manifest.has_corpus() {
                streams.tokenizer += ":corpus";
            }
        }
    }
    let checkpoint_path = work.join("checkpoint.bin");
    let near = manifest.near_duplicates;

    println!("manifest    {}", manifest_path.display());
    println!(
        "corpus      {} repositories under {}",
        manifest.repositories.len(),
        manifest.licences().join(", ")
    );
    // Excluded rather than fatal, but never silent: a corpus that is
    // quietly smaller than the manifest says is a run nobody can
    // reproduce.
    for repo in &manifest.excluded {
        println!(
            "            excluded {} ({}) — not an OSI-approved licence",
            repo.url, repo.license
        );
    }
    println!("work        {}", work.display());
    let counts = expected.counts();
    if let Some(init) = &init {
        println!("from        {}", init.path.display());
    }
    println!(
        "model       {name} {}, context {context}",
        expected.arch.name()
    );
    println!(
        "parameters  {}, {} of them active for a token",
        counts.total, counts.active
    );
    println!(
        "blocks      {} of them {} wide, {} heads",
        expected.layers, expected.hidden, expected.heads
    );
    match expected.plain {
        Some(plain) if expected.experts == 0 => println!("feed-forward {} wide", plain.ffn),
        Some(_) => println!(
            "experts     {} of {} a token, {} wide",
            expected.experts_used, expected.experts, expected.expert_ffn
        ),
        None => println!(
            "experts     {} of {} a token, {} wide, beside a shared one {} wide",
            expected.experts_used, expected.experts, expected.expert_ffn, expected.shared_ffn
        ),
    }
    if expected.mtp {
        println!(
            "MTP head    one more block of {} parameters, in the model's own file",
            expected.parameters() - counts.total
        );
    }
    println!("output      {}", ftype.name());
    // Before anything is fetched: what cannot be held cannot be trained.
    let repeated = manifest.checkpoint_every > 0
        && manifest
            .steps
            .is_none_or(|steps| steps > manifest.checkpoint_every);
    state::settle(
        &state::Need {
            parameters: expected.trained()?.1,
            // A LoRA's gradient is not handed over a block at a time.
            blocks: match manifest.lora {
                Some(_) => 1,
                None => expected.blocks(),
            },
            training: !manifest.export_only,
            moments: manifest.moments,
            checkpoints: if manifest.export_only {
                0
            } else if repeated && !checkpoint_path.exists() {
                2
            } else {
                1
            },
        },
        manifest.state,
        &work,
    )?;
    // The devices this machine offers, in the order this tool would use
    // them. Training sends its large matrix products to the discrete card
    // (`accel`) and runs the rest on the CPU.
    let devices = gpu::devices();
    let usable: Vec<String> = devices
        .iter()
        .filter(|d| d.class != gpu::Class::Other)
        .map(|d| format!("{} ({:?})", d.name, d.class))
        .collect();
    if usable.is_empty() {
        println!("devices     CPU only");
    } else {
        println!("devices     CPU, and {}", usable.join(", "));
    }
    println!();

    // Everything from here to the written file is inside the profile, so a
    // manifest with no steps left to run profiles corpus preparation and one
    // with steps profiles training — which is how the two are told apart
    // without a second flag that could disagree with the manifest.
    let recorder = start_profile(args, &name)?;
    let outcome = (|| -> Result<()> {
        // The channel is searched for nodes to share the steps while the
        // corpus, the tokenizer and the model are made ready.
        jobs::claim_ahead("train");
        let (wikipedia_source, vocabulary, vocab_len) = if let Some(init) =
            init.as_ref().filter(|_| !manifest.has_corpus())
        {
            let size = pack_chat(&manifest, init, &streams)?;
            (None, None, size)
        } else {
            // 1. The corpus. A PDF's text is extracted once, into the work
            // directory.
            corpus::keep_pdf_text(work.join("pdf-text"));
            let mut roots: Vec<corpus::Root> = if manifest.offline {
                vec![corpus::Root::repository(
                    corpus_dir.clone(),
                    manifest.max_file_size,
                )]
            } else {
                corpus::fetch_all(&manifest, &corpus_dir, manifest.jobs)?
                    .into_iter()
                    .map(|path| corpus::Root::repository(path, manifest.max_file_size))
                    .collect()
            };

            // Prose, if the manifest asked for it. It lands inside the corpus
            // directory as plain text, so every stage after this one treats it as
            // one more source and nothing downstream needs to know where it came
            // from.
            let mut wikipedia_source: Option<String> = None;
            if let Some(settings) = &manifest.wikipedia {
                // Beside the clones, not inside them: it is not a repository, and
                // keeping it separate is what lets it be walked under its own
                // rules.
                let dir = work.join("wikipedia");
                if manifest.offline {
                    println!(
                        "\nwikipedia: offline — using what is already in {}",
                        dir.display()
                    );
                } else {
                    println!(
                        "\nwikipedia: {}wiki, up to {} of article text",
                        settings.language,
                        bytes(settings.max_bytes)
                    );
                    let report = wikipedia::fetch(&dir, settings, &|report| {
                        crate::background::progress(format_args!(
                            "  {} articles, {} across {} shards    ",
                            report.articles,
                            bytes(report.bytes),
                            report.shards
                        ));
                    })?;
                    println!(
                        "\nwikipedia: {} articles, {} across {} shards",
                        report.articles,
                        bytes(report.bytes),
                        report.shards
                    );
                    wikipedia_source = Some(report.source);
                }
                roots.push(corpus::Root::generated(dir));
            }
            let (files, report) = corpus::scan(&roots, &corpus::Exclude::new(&manifest.exclude)?);
            println!(
                "\ncorpus: {} files ({} skipped by name, {} too large, {} excluded)",
                report.kept, report.skipped_extension, report.skipped_large, report.excluded
            );
            if files.is_empty() {
                if let Some(why) = streams.stale(near).filter(|_| streams.tokens.exists()) {
                    bail!(
                        "{} cannot be used ({why}) and has to be packed again, but the corpus has no \
                         files: put it back in {}, or fetch it with \"offline\": false",
                        streams.tokens.display(),
                        corpus_dir.display()
                    );
                }
                bail!("the corpus has no files to train on");
            }
            stages::phase("corpus walked");
            if (init.is_none() && !vocab_path.exists())
                || streams.stale(near).is_some()
                || manifest.rebuild
            {
                corpus::extract_pdfs(&files);
                stages::phase("PDF text extracted");
            }

            // 2. The tokenizer: the model file's, or one trained here.
            let file_tokenizer = init.as_ref().map(init::Init::tokenizer).transpose()?;
            let trained = file_tokenizer.is_none() && (manifest.rebuild || !vocab_path.exists());
            let vocabulary = if file_tokenizer.is_some() {
                None
            } else if !trained {
                println!("tokenizer: reusing {}", vocab_path.display());
                Some(vocab::Vocab::load(&vocab_path)?)
            } else {
                println!(
                    "tokenizer: sampling up to {} of corpus text",
                    bytes(manifest.tokenizer_sample)
                );
                let started = std::time::Instant::now();
                let sample = pack::sample(&files, manifest.tokenizer_sample);
                let sampled: u64 = sample.iter().map(|s| s.len() as u64).sum();
                println!(
                    "tokenizer: training {} tokens on {} from {} documents, read in {:.1} s",
                    manifest.vocab_size,
                    bytes(sampled),
                    sample.len(),
                    started.elapsed().as_secs_f64()
                );
                let started = std::time::Instant::now();
                let vocabulary = vocab::train(&sample, manifest.vocab_size, &|done, total| {
                    crate::background::progress(format_args!("  merges {done}/{total}"));
                })?;
                println!();
                println!(
                    "tokenizer: merges learned in {:.1} s",
                    started.elapsed().as_secs_f64()
                );
                vocabulary.save(&vocab_path)?;
                stages::phase("tokenizer trained");
                Some(vocabulary)
            };
            let vocab_encoder = vocabulary.as_ref().map(vocab::Vocab::encoder).transpose()?;
            let (encoder, vocab_len): (&dyn pack::Encode, usize) =
                match (&vocab_encoder, &file_tokenizer, &vocabulary) {
                    (Some(e), _, Some(v)) => (e, v.len()),
                    (_, Some(f), _) => (f, f.len()),
                    _ => unreachable!("a tokenizer is trained, reused or the file's"),
                };
            match &init {
                Some(init) => println!(
                    "tokenizer: {} tokens, from {}",
                    vocab_len,
                    init.path.display()
                ),
                None => println!("tokenizer: {vocab_len} tokens"),
            }
            verify_round_trip(encoder, &files)?;

            // 3. The packed token streams. Ids mean nothing under another
            // vocabulary, so a new one packs them again too.
            let stale = if trained {
                Some("the tokenizer is new")
            } else {
                streams.stale(near)
            };
            if let Some(why) = stale {
                println!("packing: {why}");
                let started = std::time::Instant::now();
                let documents =
                    pack::documents(&files, &roots, &corpus_dir, &work.join("wikipedia"));
                let pack = |chats: Option<&pack::Chats<'_>>| {
                    pack::pack(&documents, encoder, &streams, near, chats, &|line| {
                        crate::background::progress(format_args!("  {line}    "));
                    })
                };
                let report = match (&init, &file_tokenizer) {
                    (Some(init), Some(tokenizer)) if !manifest.conversations.is_empty() => {
                        with_chats(&manifest, init, tokenizer, |chats| pack(Some(chats)))?
                    }
                    _ => pack(None)?,
                };
                println!(
                    "\npacked: {} documents, {} tokens ({} duplicates, {} near-duplicates of {}, {} \
                     unreadable) in {:.1} s",
                    report.documents,
                    report.tokens,
                    report.duplicates,
                    report.near_duplicates,
                    bytes(report.near_bytes),
                    report.unreadable,
                    started.elapsed().as_secs_f64()
                );
                if report.pooled > 0 {
                    println!(
                        "packed: {} of the sources are too small to hold text back from alone, and \
                         are taken as one",
                        report.pooled
                    );
                }
                if let Some(chat) = &report.chat {
                    print_chats(chat);
                }
            } else {
                println!("packed: reusing {}", streams.tokens.display());
            }
            drop(vocab_encoder);
            (wikipedia_source, vocabulary, vocab_len)
        };
        let (tokens, parts, validation) = streams.open()?;
        let (mix, shares) = pack::mix(&parts, &manifest, &corpus_dir)?;
        let held: Vec<String> = validation
            .groups
            .iter()
            .map(|(group, range)| format!("{} of {}", range.len(), group.name()))
            .collect();
        println!(
            "packed: {} tokens to train on, {}",
            tokens.len(),
            if held.is_empty() {
                "too few to hold any back for validation".to_string()
            } else {
                format!("held back for validation: {}", held.join(", "))
            }
        );
        for line in shares {
            println!("  {line}");
        }

        // 4. The model, over the vocabulary there is, which a small corpus
        // leaves short of the one asked for.
        let (shape, label, learning_rate) = match (&init, &vocabulary) {
            (Some(init), _) => (from_file(init)?, init.label(), init::LEARNING_RATE),
            (None, Some(vocabulary)) => {
                let (arch, size, label) = shape(&manifest, vocabulary.len())?;
                let cfg = Config {
                    mtp: manifest.mtp,
                    ..Config::from_size(arch, &size, vocabulary.len(), vocabulary.eos, context)
                };
                (cfg, label, size.peak_lr())
            }
            (None, None) => unreachable!("a tokenizer is trained or reused"),
        };
        if init.is_none() && vocab_len != manifest.vocab_size {
            let counts = shape.counts();
            println!(
                "model: {label}, {} parameters and {} active over {} tokens",
                counts.total, counts.active, vocab_len
            );
        }
        let sequence = manifest.sequence_length.min(context);
        if mix.tokens() < (sequence + 1) * 4 {
            bail!(
                "the corpus is {} tokens — too few to train a sequence of {sequence} on",
                mix.tokens()
            );
        }
        let steps = match manifest.steps {
            Some(steps) => steps,
            None => {
                let per_step = (manifest.batch * sequence) as f64;
                ((mix.tokens() as f64 * manifest.epochs) / per_step).ceil() as u64
            }
        };
        let options = train::Options {
            steps,
            batch: manifest.batch,
            sequence,
            peak_lr: manifest.learning_rate.unwrap_or(learning_rate),
            // Trained weights are moved from the start; random ones are
            // warmed into.
            warmup: match init {
                Some(_) => (steps / 100).clamp(1, 100),
                None => (steps / 20).clamp(1, 2000),
            },
            // A pair is not decayed: that would pull the model back to the
            // file's.
            weight_decay: if manifest.lora.is_some() { 0.0 } else { 0.1 },
            grad_clip: 1.0,
            seed: manifest.seed,
            log_every: manifest.log_every,
            eval_every: manifest.eval_every,
            checkpoint_every: manifest.checkpoint_every,
            validate_first: init.is_some(),
        };
        let output = manifest.output.clone().unwrap_or_else(|| {
            PathBuf::from(format!("{}-{label}-{}.gguf", manifest.name, ftype.name()))
        });
        let run = Run {
            manifest: &manifest,
            manifest_path,
            work: &work,
            checkpoint: &checkpoint_path,
            tokens: &tokens,
            mix: &mix,
            validation: &validation,
            tokenizer: match (&init, &vocabulary) {
                (Some(init), _) => init.tokenizer_metadata(),
                (None, Some(vocabulary)) => tokenizer_metadata(vocabulary, &manifest.chat_template),
                (None, None) => unreachable!("a tokenizer is trained or reused"),
            },
            init: init.as_ref(),
            options: &options,
            ftype,
            label: &label,
            wikipedia_source: wikipedia_source.as_deref(),
            output: &output,
        };
        stages::phase("corpus, tokenizer and tokens ready");
        let written = train_and_write(&run, shape)?;
        println!(
            "\nwrote {} ({}) in {}",
            output.display(),
            bytes(written),
            train::format_duration(started.elapsed().as_secs_f64())
        );
        Ok(())
    })();
    finish_profile(recorder);
    outcome
}

/// Where a LoRA run writes its pairs: beside the model, named after it.
fn lora_dir(output: &Path) -> PathBuf {
    let stem = output
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    output.with_file_name(format!("{stem}-lora"))
}

/// The chat template conversations are rendered with: the model file's, or
/// the manifest's where it has none.
fn chat_template(manifest: &Manifest, init: &init::Init) -> String {
    init.chat_template()
        .unwrap_or_else(|| manifest.chat_template.clone())
}

/// What tells these conversations, rendered this way, from others.
fn chat_stamp(manifest: &Manifest, init: &init::Init) -> Result<String> {
    use std::hash::{Hash, Hasher};
    let mut hasher = rustc_hash::FxHasher::default();
    chat_template(manifest, init).hash(&mut hasher);
    if let Some(tools) = manifest.tool_definitions()? {
        tools.to_string().hash(&mut hasher);
    }
    for file in &manifest.conversations {
        fs::read(file)
            .with_context(|| format!("reading {}", file.display()))?
            .hash(&mut hasher);
    }
    Ok(format!("{:016x}", hasher.finish()))
}

/// Hands `body` the manifest's conversations, rendered as `init`'s model is
/// served them and read with its `tokenizer`.
fn with_chats<T>(
    manifest: &Manifest,
    init: &init::Init,
    tokenizer: &init::FileTokenizer,
    body: impl FnOnce(&pack::Chats<'_>) -> Result<T>,
) -> Result<T> {
    let template = chat_template(manifest, init);
    if template.is_empty() {
        bail!(
            "{} has no chat template to render conversations with: give the manifest a \
             \"chat_template\"",
            init.path.display()
        );
    }
    let renderer = chat::Renderer::new(
        &template,
        tokenizer.spelling(init.token_id("bos")),
        tokenizer.spelling(init.token_id("eos")),
    )
    .with_tools(manifest.tool_definitions()?);
    body(&pack::Chats {
        files: &manifest.conversations,
        pieces: &|line| renderer.pieces(line),
        encode: &|text| tokenizer.encode_markup(text),
        eos: pack::Encode::eos(tokenizer),
    })
}

/// Packs the manifest's conversations, unless they are packed already: the
/// tokens the model takes.
fn pack_chat(manifest: &Manifest, init: &init::Init, streams: &pack::Streams) -> Result<usize> {
    let tokenizer = init.tokenizer()?;
    println!(
        "tokenizer: {} tokens, from {}",
        tokenizer.len(),
        init.path.display()
    );
    let Some(why) = streams.stale(1.0) else {
        println!("packed: reusing {}", streams.tokens.display());
        return Ok(tokenizer.len());
    };
    println!("packing: {why}");
    let report = with_chats(manifest, init, &tokenizer, |chats| {
        pack::pack_conversations(chats, streams)
    })?;
    print_chats(&report);
    Ok(tokenizer.len())
}

/// What was packed of the conversations, and what was not.
fn print_chats(report: &pack::ChatReport) {
    println!(
        "packed: {} conversations, {} tokens of which {} are learned, {} held back",
        report.conversations, report.tokens, report.learned, report.held
    );
    if let Some(why) = &report.first_refusal {
        println!(
            "packed: {} lines left out, the first: {why}",
            report.refused
        );
    }
}

/// The architecture a manifest names and the shape of its size, over a
/// vocabulary of `vocab` tokens: one of the named sizes, or the one found for
/// a size like `35B-A4B`, with the manifest's mixture of experts. Last the
/// size as the model's name gives it.
fn shape(manifest: &Manifest, vocab: usize) -> Result<(Arch, model4::Size, String)> {
    let (architecture, size) = (&manifest.architecture, &manifest.training_size);
    let arch = Arch::named(architecture).ok_or_else(|| {
        anyhow::anyhow!(
            "unknown architecture {architecture:?} — one of: {}",
            Arch::ALL.map(Arch::name).join(", ")
        )
    })?;
    let asked = match model4::size_named(size) {
        Some(_) => None,
        None => sizing::Asked::parse(size),
    };
    let found = match (model4::size_named(size), asked) {
        (Some(named), _) => *named,
        (None, Some(asked)) => sizing::sized(arch, &asked, vocab, &manifest.moe)?,
        (None, None) => {
            let keys: Vec<&str> = model4::SIZES.iter().map(|s| s.key).collect();
            bail!(
                "unknown {architecture} training size {size:?} — one of: {}, or a size \
                 such as 35B-A4B",
                keys.join(", ")
            )
        }
    };
    let size = manifest.moe.applied_to(&found)?;
    let counts = Config::from_size(arch, &size, vocab, 0, 8192).counts();
    let name = asked.map_or_else(|| counts.label(), |asked| asked.name(&counts));
    Ok((arch, size, name))
}

/// What one build's training and export read.
struct Run<'a> {
    manifest: &'a Manifest,
    manifest_path: &'a Path,
    work: &'a Path,
    checkpoint: &'a Path,
    tokens: &'a pack::Tokens,
    mix: &'a windows::Mix,
    validation: &'a pack::Validation,
    /// The model file's `tokenizer.*` keys.
    tokenizer: Vec<(String, GgufValue)>,
    /// The model file the weights start from.
    init: Option<&'a init::Init>,
    options: &'a train::Options,
    ftype: Ftype,
    /// The model's size as its name gives it: `35B-A4B`.
    label: &'a str,
    wikipedia_source: Option<&'a str>,
    output: &'a Path,
}

/// Trains a model of `cfg` — from its checkpoint when the manifest resumes
/// — and writes it out: the bytes written.
fn train_and_write(run: &Run, cfg: Config) -> Result<u64> {
    let (manifest, options) = (run.manifest, run.options);
    let steps = options.steps;
    if manifest.export_only && !run.checkpoint.exists() {
        bail!(
            "\"export_only\" has nothing to export: {} does not exist",
            run.checkpoint.display()
        );
    }
    let (mut network, mut optimizer, start_step) =
        if (manifest.resume || manifest.export_only) && run.checkpoint.exists() {
            let (network, optimizer, step) =
                train::load::<Model>(run.checkpoint, &cfg, manifest.moments)?;
            println!("resuming from step {step}");
            (network, optimizer, step)
        } else {
            // A checkpoint in the way stops the run — but only when there
            // is something in it to lose. One left by a run that reached its
            // last step has nothing unfinished in it, and refusing to start
            // over that would make a repeatable stage un-repeatable.
            if run.checkpoint.exists() && !manifest.rebuild {
                let reached = train::peek(run.checkpoint)?;
                if reached < steps {
                    bail!(
                        "{} already holds a checkpoint, stopped at step {reached} of {steps}.\n  \
                         To continue it, set \"resume\": true in {}.\n  \
                         To start over, set \"rebuild\": true there, or delete the file.",
                        run.checkpoint.display(),
                        run.manifest_path.display()
                    );
                }
                println!("replacing the finished checkpoint at step {reached}");
            }
            let network = match run.init {
                Some(_) if cfg.beside.is_some() => Model::adapted(cfg, manifest.seed)?,
                Some(init) => {
                    let network = init.load()?;
                    println!("weights from {}", init.path.display());
                    network
                }
                None => Model::create(cfg, manifest.seed)?,
            };
            stages::phase("model initialized");
            let optimizer =
                train::Optimizer::create(train::Network::params(&network).len(), manifest.moments)?;
            stages::phase("optimizer state allocated");
            (network, optimizer, 0)
        };
    let parameters = network.cfg.parameters();
    if let Some(frozen) = &network.frozen {
        println!(
            "lora: rank {}, alpha {}, {} parameters beside {parameters} that stay as they are, {} \
             of them read from the file",
            frozen.lora.settings.rank,
            frozen.lora.settings.alpha,
            frozen.lora.len(),
            bytes(frozen.file_bytes())
        );
    }
    let mut order = windows::Windows::new(options.seed, options.sequence, run.mix.clone());
    if start_step > 0 && !manifest.export_only {
        let carried_on = match train::drawn(run.checkpoint)? {
            Some(cursor) => order.resume(cursor),
            None => false,
        };
        if !carried_on {
            println!(
                "the checkpoint's windows were drawn from other tokens or with other weights: a new \
                 epoch starts"
            );
        }
    }

    if manifest.export_only {
        println!("\nexporting {parameters} parameters as they stand\n");
    } else {
        println!(
            "\ntraining {parameters} parameters for {steps} steps of {} x {} tokens",
            options.batch, options.sequence
        );
        // What the backward will keep rather than recompute. Printed
        // because it is the one setting that trades memory for time, and a
        // run that quietly took a gigabyte should say so.
        let budget = model::activation_budget();
        let reserve = bytes(model::memory_reserve() as u64);
        if budget == 0 {
            println!("activations recomputed (ORANGU_GGUF_CACHE_MIB=0)");
        } else if model::activation_budget_set() {
            println!(
                "activations recomputed in the first step, then cached up to {} as the memory it \
                 left allows, leaving {reserve} free",
                bytes(budget as u64)
            );
        } else {
            println!(
                "activations recomputed in the first step, then cached as the memory it left \
                 allows, leaving {reserve} free"
            );
        }
        println!();
        train::run(
            &mut network,
            &mut optimizer,
            run.tokens,
            run.validation,
            &mut order,
            options,
            run.checkpoint,
            start_step,
        )?;
    }
    if let Some(frozen) = &network.frozen {
        let dir = lora_dir(run.output);
        frozen.lora.save(train::Network::params(&network), &dir)?;
        println!("lora: written to {}", dir.display());
    }
    // The last checkpoint: on its own thread, beside the model file, since
    // neither changes the weights.
    let final_checkpoint = !manifest.export_only;

    // 5. The model file.
    let metadata = |ftype| {
        let mut out = model_metadata(
            manifest,
            network.cfg.arch.name(),
            ftype,
            run.label,
            run.wikipedia_source,
        );
        out.extend(match run.init {
            // The file's own say more than the shape that is trained.
            Some(init) if network.cfg.plain.is_some() => init.architecture_metadata(),
            _ => architecture_metadata(&network),
        });
        out
    };
    std::thread::scope(|scope| {
        let saver = final_checkpoint.then(|| {
            scope.spawn(|| train::save(run.checkpoint, &network, &optimizer, steps, order.cursor()))
        });
        let written = (|| -> Result<u64> {
            match &manifest.calibration {
                None => export(
                    run.output,
                    &network,
                    &run.tokenizer,
                    metadata(run.ftype),
                    run.ftype,
                ),
                // Measured as BF16 in the work directory, then written at the
                // manifest's format fitted to what it measured.
                Some(text) => {
                    let full = run
                        .work
                        .join(format!("{}-{}-BF16.gguf", manifest.name, run.label));
                    export(
                        &full,
                        &network,
                        &run.tokenizer,
                        metadata(Ftype::Bf16),
                        Ftype::Bf16,
                    )?;
                    let measured = imatrix::measure(
                        &full,
                        text,
                        Some(&run.work.join("calibration.imatrix.gguf")),
                        &place::Place::trained()?,
                    )?;
                    let matrix = imatrix::Loaded::open(&measured)?;
                    convert(
                        Some(run.output),
                        &full,
                        run.ftype,
                        Some(&matrix),
                        &optimize::Options::default(),
                        false,
                        &Layout::default(),
                    )?;
                    Ok(fs::metadata(run.output)
                        .with_context(|| format!("reading {}", run.output.display()))?
                        .len())
                }
            }
        })();
        if let Some(saver) = saver {
            saver
                .join()
                .map_err(|_| anyhow::anyhow!("the checkpoint writer panicked"))??;
        }
        written
    })
}

/// The `<architecture>.*` keys of a trained model.
fn architecture_metadata(network: &Model) -> Vec<(String, GgufValue)> {
    let mut keys = network.file_metadata();
    keys.retain(|(k, _)| k != "general.architecture");
    keys
}

/// Writes a trained model out at `ftype`.
fn export(
    path: &Path,
    network: &Model,
    tokenizer: &[(String, GgufValue)],
    mut metadata: Vec<(String, GgufValue)>,
    ftype: Ftype,
) -> Result<u64> {
    metadata.extend(tokenizer.iter().cloned());

    let model = quant::Model::from_metadata(&metadata);
    let specs = network.file_specs();
    let inputs: Vec<quant::Tensor<'_>> = specs
        .iter()
        .map(|(name, dims)| quant::Tensor {
            name,
            dims,
            source: quant::GGML_TYPE_F32,
        })
        .collect();
    let mut plans = Vec::with_capacity(specs.len());
    let mut fallbacks = Vec::new();
    for ((name, dims), plan) in specs
        .iter()
        .zip(quant::plan_tensors(ftype, &inputs, &model))
    {
        if let Some(from) = plan.fallback_from {
            fallbacks.push(format!(
                "{name}: {} does not divide {}, wrote {}",
                quant::type_name(from),
                dims[0],
                quant::type_name(plan.ggml_type)
            ));
        }
        plans.push(write::TensorPlan {
            name: name.clone(),
            dims: dims.clone(),
            ggml_type: plan.ggml_type,
        });
    }
    for line in &fallbacks {
        println!("note: {line}");
    }
    println!(
        "\nwriting {} tensors, {} of weights",
        plans.len(),
        bytes(write::planned_bytes(&plans))
    );

    imatrix::require(ftype, &plans, None)?;
    let written = write::write(
        path,
        &metadata,
        &plans,
        |plan| {
            network
                .file_values(&plan.name)
                .ok_or_else(|| anyhow::anyhow!("no weights for {}", plan.name))
        },
        &|n, total, plan| {
            crate::background::progress(format_args!(
                "  writing {}/{total} {} as {}    ",
                n + 1,
                plan.name,
                quant::type_name(plan.ggml_type)
            ));
        },
    )?;
    println!();
    stages::phase(&format!(
        "model file written, {:.0} MB",
        written as f64 / 1e6
    ));
    Ok(written)
}

/// The general and provenance keys of a trained model.
fn model_metadata(
    manifest: &Manifest,
    arch: &str,
    ftype: Ftype,
    label: &str,
    wikipedia_source: Option<&str>,
) -> Vec<(String, GgufValue)> {
    let mut out: Vec<(String, GgufValue)> = vec![
        (
            "general.architecture".into(),
            GgufValue::String(arch.into()),
        ),
        ("general.type".into(), GgufValue::String("model".into())),
        (
            "general.name".into(),
            GgufValue::String(format!("{}-{label}", manifest.name)),
        ),
        ("general.size_label".into(), GgufValue::String(label.into())),
        (
            "general.file_type".into(),
            GgufValue::U32(ftype.file_type()),
        ),
        ("general.quantization_version".into(), GgufValue::U32(2)),
    ];
    if let Some(license) = &manifest.license {
        out.push(("general.license".into(), GgufValue::String(license.clone())));
    }
    if let Some(description) = &manifest.description {
        out.push((
            "general.description".into(),
            GgufValue::String(description.clone()),
        ));
    }

    // Provenance, in this tool's own namespace: a model trained from other
    // people's repositories should carry the list of them, and the licences
    // it was taken under, inside the file rather than in a note beside it.
    out.push((
        "orangu.training.repository_count".into(),
        GgufValue::U32(manifest.repositories.len() as u32),
    ));
    out.push((
        "orangu.training.repositories".into(),
        GgufValue::Array(
            manifest
                .repositories
                .iter()
                .map(|r| GgufValue::String(r.url.clone()))
                .collect(),
        ),
    ));
    if let Some(settings) = &manifest.wikipedia {
        out.push((
            "orangu.training.wikipedia".into(),
            GgufValue::String(
                wikipedia_source
                    .map(|source| source.to_string())
                    .unwrap_or_else(|| format!("{}wiki", settings.language)),
            ),
        ));
    }
    out.push((
        "orangu.training.licenses".into(),
        GgufValue::Array(
            manifest
                .licences()
                .into_iter()
                .map(GgufValue::String)
                .collect(),
        ),
    ));
    out
}

/// The vocabulary keys, in the shape a `"gpt2"`-model file carries them.
///
/// `chat_template` is written as `tokenizer.chat_template` unless it is
/// empty, which is how a manifest asks for a file with no template at all.
fn tokenizer_metadata(vocabulary: &vocab::Vocab, chat_template: &str) -> Vec<(String, GgufValue)> {
    let mut out = vec![
        (
            "tokenizer.ggml.model".into(),
            GgufValue::String("gpt2".into()),
        ),
        (
            "tokenizer.ggml.pre".into(),
            GgufValue::String(vocab::PRE_TYPE.into()),
        ),
        (
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array(
                vocabulary
                    .tokens
                    .iter()
                    .map(|t| GgufValue::String(t.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array(
                vocabulary
                    .token_type
                    .iter()
                    .map(|&t| GgufValue::I32(t))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.merges".into(),
            GgufValue::Array(
                vocabulary
                    .merges
                    .iter()
                    .map(|m| GgufValue::String(m.clone()))
                    .collect(),
            ),
        ),
        (
            "tokenizer.ggml.bos_token_id".into(),
            GgufValue::U32(vocabulary.bos),
        ),
        (
            "tokenizer.ggml.eos_token_id".into(),
            GgufValue::U32(vocabulary.eos),
        ),
        (
            "tokenizer.ggml.add_bos_token".into(),
            GgufValue::Bool(false),
        ),
        (
            "tokenizer.ggml.add_eos_token".into(),
            GgufValue::Bool(false),
        ),
    ];
    // The turn ends on `<|im_end|>` and the document ends on `<|endoftext|>`;
    // a chat client needs to be told which is which, or it generates past the
    // end of the answer and into the next turn it invented.
    if let Some(eot) = vocabulary.id_of(vocab::CHATML[1]) {
        out.push(("tokenizer.ggml.eot_token_id".into(), GgufValue::U32(eot)));
    }
    if !chat_template.is_empty() {
        out.push((
            "tokenizer.chat_template".into(),
            GgufValue::String(chat_template.to_string()),
        ));
    }
    out
}

/// Rewrites an existing model at another weight format.
/// Chunks of the calibration text `-q auto` measures KL over.
const KL_CHUNKS: usize = 16;

/// How a written file is laid out and labelled, beyond its weight format.
#[derive(Debug, Default)]
struct Layout {
    /// Shards no larger than this.
    split: shards::Split,
    /// A shard set written as the source set is cut.
    keep_split: bool,
    /// One type for every quantizable tensor (`--pure`).
    pure: bool,
    /// Quantized source tensors are read back and quantized again.
    requantize: bool,
    /// The multi-token-prediction head is left out.
    no_mtp: bool,
    /// Metadata changes, in order.
    edits: Vec<shards::Edit>,
}

impl Layout {
    /// The model at `path`, without its multi-token-prediction head when
    /// that is left out.
    fn open(&self, path: &Path) -> Result<shards::Source> {
        let mut set = shards::Source::open(path)?;
        if self.no_mtp {
            set.drop_mtp()?;
        }
        Ok(set)
    }
}

fn convert(
    output: Option<&Path>,
    source: &Path,
    ftype: Ftype,
    matrix: Option<&imatrix::Loaded>,
    options: &optimize::Options,
    auto: bool,
    layout: &Layout,
) -> Result<()> {
    let started = Instant::now();
    let format = if auto { "auto" } else { ftype.name() };
    let set = layout.open(source)?;
    let file = set.as_file();
    let architecture = file
        .metadata
        .iter()
        .find(|(k, _)| k == "general.architecture")
        .and_then(|(_, v)| match v {
            GgufValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "unknown".to_string());
    let model = quant::Model {
        imatrix: matrix.is_some(),
        pure: layout.pure,
        ..quant::Model::from_metadata(&file.metadata)
    };
    let layers = model.layers;
    if layout.keep_split && !set.is_split() {
        bail!(
            "--keep-split needs a shard set to keep: {} is one file",
            source.display()
        );
    }
    if layout.keep_split && layout.split.is_set() {
        bail!("--keep-split keeps the source's shards; --split-max-* cuts new ones — give one");
    }

    let output = output
        .map(Path::to_path_buf)
        .unwrap_or_else(|| source.with_file_name(format!("{}-{}.gguf", base_name(source), format)));

    // Every metadata key comes across unchanged except the ones that
    // describe the encoding, which are now this file's, not the source's.
    let mut metadata: Vec<(String, GgufValue)> = file
        .metadata
        .iter()
        .filter(|(k, _)| {
            k != "general.file_type"
                && k != "general.quantization_version"
                && !k.starts_with("quantize.imatrix.")
                && !k.starts_with("quantize.auto.")
                && !k.starts_with(eval::PREFIX)
        })
        .cloned()
        .collect();
    metadata.push((
        "general.file_type".into(),
        GgufValue::U32(ftype.file_type()),
    ));
    metadata.push(("general.quantization_version".into(), GgufValue::U32(2)));

    // Quantized tensors read back are rounded twice; done only when asked.
    let mut quantized: Vec<u32> = file
        .tensors
        .iter()
        .map(|t| t.ggml_type)
        .filter(|&t| !quant::is_unquantized(t))
        .collect();
    quantized.sort_unstable();
    quantized.dedup();
    let quantized: Vec<&str> = quantized.iter().map(|&t| quant::type_name(t)).collect();

    println!(
        "source      {} ({architecture}, {layers} blocks{})",
        source.display(),
        if set.is_split() {
            format!(", {} shards", set.paths.len())
        } else {
            String::new()
        }
    );
    println!("output      {} ({})\n", output.display(), format);
    if !quantized.is_empty() {
        if !layout.requantize {
            bail!(
                "{} holds {} tensors — quantizing them again rounds them twice. Quantize from \
                 the F32, F16 or BF16 file, or pass --allow-requantize",
                source.display(),
                quantized.join(", ")
            );
        }
        println!(
            "warning: requantizing from {}: each tensor is rounded twice, and the result is \
             worse than quantizing the original once\n",
            quantized.join(", ")
        );
    }

    // Listed block by block, the order the mixture's counters run in.
    let mut ordered: Vec<&orangu::gguf::TensorInfo> = file.tensors.iter().collect();
    quant::sort_for_quantizing(&mut ordered, |t| t.name.as_str());
    let inputs: Vec<quant::Tensor<'_>> = ordered
        .iter()
        .map(|t| quant::Tensor {
            name: &t.name,
            dims: &t.dims,
            source: t.ggml_type,
        })
        .collect();
    let mut plans = Vec::with_capacity(ordered.len());
    for (tensor, plan) in ordered
        .iter()
        .zip(quant::plan_tensors(ftype, &inputs, &model))
    {
        if let Some(from) = plan.fallback_from {
            println!(
                "note: {}: {} does not divide {}, writing {}",
                tensor.name,
                quant::type_name(from),
                tensor.dims[0],
                quant::type_name(plan.ggml_type)
            );
        }
        plans.push(write::TensorPlan {
            name: tensor.name.clone(),
            dims: tensor.dims.clone(),
            ggml_type: plan.ggml_type,
        });
    }

    let index: std::collections::HashMap<&str, usize> = set
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i))
        .collect();
    let open = |plan: &write::TensorPlan| -> Result<shards::Rows<'_>> {
        let &i = index
            .get(plan.name.as_str())
            .ok_or_else(|| anyhow::anyhow!("{} vanished from the source", plan.name))?;
        Ok(set.rows(i, layout.requantize))
    };

    if auto {
        let text = options
            .text
            .as_deref()
            .context("-q auto needs --calibration TEXT")?;
        let wanted = options.kl_chunks.unwrap_or(KL_CHUNKS);
        let text = kl::Text::open(source, text, wanted)?;
        // One chunk says nothing about how far the next would differ.
        if text.chunks() < 2 {
            bail!(
                "-q auto needs a calibration text of at least two chunks of {} tokens",
                kl::CHUNK
            );
        }
        if text.chunks() < wanted {
            println!(
                "note: the calibration text has {} chunks of the {wanted} to measure KL over: \
                 fewer choices can be shown to be within the limit\n",
                text.chunks()
            );
        }
        let summary = optimize::select(
            &file,
            source,
            &text,
            &mut plans,
            |name| matrix.and_then(|m| m.matrix.get(name)).map(<[f32]>::to_vec),
            open,
            &place::Place::choose(options.device.as_deref().unwrap_or("auto"))?,
            options,
        )?;
        optimize::print(&summary, &plans);
        metadata.extend(summary.metadata());
        if let Some((_, value)) = metadata.iter_mut().find(|(k, _)| k == "general.file_type") {
            *value = GgufValue::U32(optimize::file_type(&plans));
        }
    }

    optimize::apply_overrides(&mut plans, &options.overrides)?;
    imatrix::settle_head(ftype, &metadata, &mut plans, matrix);
    imatrix::require(ftype, &plans, matrix)?;
    if let Some(matrix) = matrix {
        matrix.apply(&plans, &mut metadata)?;
    }
    shards::apply(&mut metadata, &layout.edits)?;

    // The shards: the source's own, or cut to the limits given.
    let head = shards::mtp_tensors(&metadata, plans.iter().map(|p| p.name.as_str()));
    let groups: Vec<Vec<usize>> = if layout.keep_split {
        let shard_of: Vec<usize> = plans
            .iter()
            .map(|p| set.shard_of[index[p.name.as_str()]])
            .collect();
        shards::kept_groups(&shard_of, &head, set.paths.len())
    } else {
        let sizes: Vec<u64> = plans
            .iter()
            .map(|p| write::aligned(p.bytes() as u64, 32))
            .collect();
        let records: Vec<(&str, &[u64], u32)> = plans
            .iter()
            .map(|p| (p.name.as_str(), p.dims.as_slice(), p.ggml_type))
            .collect();
        shards::groups(
            &sizes,
            &head,
            &layout.split,
            shards::overheads(&metadata, &records, 32)?,
        )
    };
    let count = groups.len();
    for no in 0..count {
        let path = shards::shard_path(&output, no, count);
        if set.paths.contains(&path) {
            bail!("that would overwrite {} with itself", path.display());
        }
    }
    println!(
        "writing {} tensors, {} of weights{}",
        plans.len(),
        bytes(write::planned_bytes(&plans)),
        if count > 1 {
            format!(", in {count} shards")
        } else {
            String::new()
        }
    );

    // Nodes of a channel take pieces of the tensors worth dividing.
    let mut spread = if plans.iter().any(|p| quant::block_size(p.ggml_type) > 1) {
        spread::Spread::start(source, layout.requantize, jobs::claim_for("quantize"))?
    } else {
        None
    };
    let mut written = 0u64;
    for (no, group) in groups.iter().enumerate() {
        let path = shards::shard_path(&output, no, count);
        let keys = shards::shard_metadata(&metadata, no, count, plans.len());
        let part: Vec<write::TensorPlan> = group.iter().map(|&i| plans[i].clone()).collect();
        let progress = |n: usize, total: usize, plan: &write::TensorPlan| {
            crate::background::progress(format_args!(
                "  writing {}/{total} {} as {}    ",
                n + 1,
                plan.name,
                quant::type_name(plan.ggml_type)
            ));
        };
        let importance = |plan: &write::TensorPlan| matrix.and_then(|m| m.for_plan(plan));
        written += match spread.as_mut() {
            Some(spread) => {
                write::write_with(
                    &path,
                    &keys,
                    &part,
                    |plan, sink| {
                        let rows =
                            || -> Result<Box<dyn auto::Rows + '_>> { Ok(Box::new(open(plan)?)) };
                        spread.tensor(plan, &rows, importance(plan), sink)
                    },
                    &progress,
                )?
                .bytes
            }
            None => {
                let sources: Vec<usize> = part.iter().map(|p| index[p.name.as_str()]).collect();
                let (bytes, times) = pipeline::write(
                    &path,
                    &keys,
                    &part,
                    &pipeline::Input {
                        set: &set,
                        tensors: &sources,
                        requantize: layout.requantize,
                        slab: pipeline::SLAB,
                    },
                    &importance,
                    &progress,
                )?;
                if stages::enabled() {
                    println!("\n{times}");
                }
                bytes
            }
        };
        if count > 1 {
            println!("\n  wrote {}", path.display());
        }
    }

    if let Some(spread) = spread {
        spread.finish();
    }
    let was: u64 = set
        .paths
        .iter()
        .map(|p| fs::metadata(p).map(|m| m.len()))
        .sum::<std::io::Result<u64>>()?;
    println!(
        "\nwrote {} ({}, was {}) in {}",
        shards::shard_path(&output, 0, count).display(),
        bytes(written),
        bytes(was),
        train::format_duration(started.elapsed().as_secs_f64())
    );
    Ok(())
}

/// A source file's name with any weight format it already names stripped
/// off, so converting `m-BF16.gguf` produces `m-Q4_K_M.gguf` rather than
/// `m-BF16-Q4_K_M.gguf`, which claims two formats and is neither.
fn base_name(source: &Path) -> String {
    without_format(&shards::set_stem(source))
}

/// `stem` with a weight format it ends in (`-BF16`, `-Q4_K_M`, …) taken
/// off: a checkpoint published as `Model-BF16` converts to `Model-Q4_K_M`.
fn without_format(stem: &str) -> String {
    // The formats this tool writes, and the ones it does not but may well
    // be handed: a file called `model-Q8_0.gguf` is a perfectly good source
    // and its conversion should be `model-Q4_K_M.gguf`, not
    // `model-q8_0-Q4_K_M.gguf`.
    const RETIRED: [&str; 8] = [
        "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "IQ3_M", "IQ2_M",
    ];
    let written = Ftype::ALL.iter().map(|f| f.name());
    for name in written.chain(RETIRED) {
        let suffix = format!("-{name}");
        if stem.len() > suffix.len() && stem.to_ascii_uppercase().ends_with(&suffix) {
            return stem[..stem.len() - suffix.len()].to_string();
        }
    }
    stem.to_string()
}

/// `~/.orangu/gguf/<manifest name>` — beside the rest of the editor's own
/// state, and one directory per manifest so two builds do not share a
/// corpus.
fn default_work_dir(manifest: &Path) -> Result<PathBuf> {
    let home = home::home_dir().context("no home directory to put the work directory in")?;
    let name = manifest
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    Ok(home.join(".orangu").join("gguf").join(name))
}

fn bytes(count: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = count as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{count} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wizard_is_separate_from_training_and_conversion() {
        let args = Args::try_parse_from(["orangu-gguf", "wizard"]).unwrap();
        assert!(
            matches!(args.command, Some(Command::Wizard { file, .. }) if file == Path::new("training.yaml"))
        );
        let args = Args::try_parse_from(["orangu-gguf", "wizard", "my training.yml"]).unwrap();
        assert!(
            matches!(args.command, Some(Command::Wizard { file, .. }) if file == Path::new("my training.yml"))
        );
        for given in [
            vec!["orangu-gguf", "wizard", "-m", "a.gguf"],
            vec!["orangu-gguf", "wizard", "--worker"],
            vec!["orangu-gguf", "wizard", "--info", "a.gguf"],
            vec!["orangu-gguf", "wizard", "-q", "bf16"],
            vec!["orangu-gguf", "wizard", "one.yaml", "two.yaml"],
        ] {
            assert!(Args::try_parse_from(given.clone()).is_err(), "{given:?}");
        }
        let help = Args::try_parse_from(["orangu-gguf", "wizard", "--help"]).unwrap_err();
        assert_eq!(help.kind(), clap::error::ErrorKind::DisplayHelp);
        assert!(help.to_string().contains("training.yaml"));
        assert!(Args::try_parse_from(["orangu-gguf", "wizard", "--tiny", "--smoke"]).is_err());
        assert!(Args::try_parse_from(["orangu-gguf", "wizard", "--directory", "."]).is_err());
        assert!(
            Args::try_parse_from(["orangu-gguf", "wizard", "--tiny", "--directory", "."]).is_ok()
        );
    }

    #[test]
    fn wizard_defaults_pass_the_training_readers() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("training.yaml");
        let input = "\n\n\n\n\n\n\n\n\n./my corpus\nMIT\n\n";
        let mut questions = wizard::ui::Lines {
            input: input.as_bytes(),
            output: Vec::new(),
        };
        let mut value = wizard::collect(&mut questions, &[], |_| None).unwrap();
        prepare_wizard(&mut value).unwrap();
        let yaml = wizard::render(&value).unwrap();
        std::fs::write(&path, yaml).unwrap();
        let manifest = Manifest::load(&path).unwrap();
        let (_, size, _) = shape(&manifest, manifest.vocab_size).unwrap();
        assert_eq!(parse_context(&manifest.context_size).unwrap(), 262144);
        assert!(Ftype::parse(&manifest.quantization).is_ok());
        assert_eq!(manifest.moe.experts, Some(32));
        assert_eq!(manifest.moe.used, Some(4));
        assert_eq!(manifest.learning_rate, Some(size.peak_lr()));
        assert_eq!(
            (
                manifest.log_every,
                manifest.eval_every,
                manifest.checkpoint_every
            ),
            (60, 200, 200)
        );
    }

    #[test]
    fn wizard_custom_active_moe_and_mtp_settings_pass_the_size_resolver() {
        let input = "3B\n1B\n16\nYes\ncustom-model\n\n\n\n\n./corpus\nMIT\n\n";
        let mut questions = wizard::ui::Lines {
            input: input.as_bytes(),
            output: Vec::new(),
        };
        let mut value = wizard::collect(&mut questions, &[], |_| None).unwrap();
        prepare_wizard(&mut value).unwrap();
        let manifest = Manifest::parse_yaml(&wizard::render(&value).unwrap()).unwrap();
        assert_eq!(manifest.training_size, "3B-A1B");
        assert_eq!(manifest.moe.experts, Some(16));
        assert!(manifest.mtp);
        assert!(shape(&manifest, manifest.vocab_size).is_ok());
    }

    #[test]
    fn wizard_conversation_tools_match_the_training_tool_registry() {
        let tools = orangu::tools::ToolExecutor::new(Path::new("."))
            .definitions()
            .into_iter()
            .map(|tool| tool.function.name)
            .collect::<Vec<_>>();
        let mut questions = wizard::ui::Lines {
            input: &b"\n\n\n\nadapted\nbase.gguf\nchat.jsonl\n\n\n\n\n"[..],
            output: Vec::new(),
        };
        let value = wizard::collect(&mut questions, &tools, |_| None).unwrap();
        let manifest = Manifest::parse(&serde_json::to_string(&value).unwrap()).unwrap();
        assert_eq!(manifest.tools, tools);
        assert_eq!(
            manifest
                .tool_definitions()
                .unwrap()
                .unwrap()
                .as_array()
                .unwrap()
                .len(),
            tools.len()
        );
    }

    #[test]
    fn info_accepts_a_file_without_a_training_manifest() {
        let args = Args::try_parse_from(["orangu-gguf", "--info", "my model.gguf"]).unwrap();
        assert_eq!(args.info, Some(PathBuf::from("my model.gguf")));
        assert!(args.manifest.is_none());
        assert!(Args::try_parse_from(["orangu-gguf", "--info"]).is_err());
        let conflict = Args::try_parse_from([
            "orangu-gguf",
            "--info",
            "a.gguf",
            "--virtual",
            "virtual.json",
            "-o",
            "out.gguf",
        ])
        .unwrap_err();
        assert_eq!(conflict.kind(), clap::error::ErrorKind::ArgumentConflict);
        for flag in ["--dump", "--hash"] {
            assert!(
                Args::try_parse_from(["orangu-gguf", "--info", "a.gguf", flag, "b.gguf"]).is_err()
            );
        }
        assert!(
            Args::try_parse_from([
                "orangu-gguf",
                "--info",
                "a.gguf",
                "--compare",
                "b.gguf",
                "c.gguf"
            ])
            .is_err()
        );
        // In particular, inspection must not fall through to --kl-save first.
        let conflict = Args::try_parse_from([
            "orangu-gguf",
            "--info",
            "a.gguf",
            "--kl",
            "b.gguf",
            "c.gguf",
            "--text",
            "sample.txt",
            "--kl-save",
        ])
        .unwrap_err();
        assert_eq!(conflict.kind(), clap::error::ErrorKind::ArgumentConflict);
        for flag in [
            "--worker",
            "--channel",
            "--list-quantizations",
            "--shell-completions",
        ] {
            assert!(Args::try_parse_from(["orangu-gguf", "--info", "a.gguf", flag]).is_err());
        }
    }

    /// Every flag clap parses is offered by all three hand-written
    /// completion scripts — see `orangu::shell_completions::unoffered`.
    /// The two-letter `-ts`/`-cs` are not clap's to know about, so they
    /// are checked by name.
    #[test]
    fn every_flag_is_offered_by_every_completion_script() {
        use clap::CommandFactory;
        let missing = shell_completions::unoffered(&Args::command(), &COMPLETION_SCRIPTS);
        assert!(missing.is_empty(), "not offered: {missing:?}");
        for flag in ["-ts", "-cs"] {
            assert!(
                COMPLETION_SCRIPTS.bash.contains(&format!("{flag} ")),
                "bash: {flag}"
            );
            assert!(
                COMPLETION_SCRIPTS.zsh.contains(&format!("{{{flag},")),
                "zsh: {flag}"
            );
            assert!(
                COMPLETION_SCRIPTS
                    .fish
                    .contains(&format!("-o {} ", &flag[1..])),
                "fish: {flag}"
            );
            assert!(
                COMPLETION_SCRIPTS
                    .powershell
                    .contains(&format!("@('{flag}', ")),
                "powershell: {flag}"
            );
        }
    }

    #[test]
    fn completion_script_detects_each_supported_shell() {
        for (shell, marker) in [
            ("/bin/bash", "bash completion for orangu-gguf"),
            ("/usr/bin/zsh", "#compdef orangu-gguf"),
            ("/usr/local/bin/fish", "fish completion for orangu-gguf"),
            ("pwsh", "PowerShell completion for orangu-gguf"),
            (
                r"C:\WINDOWS\System32\WindowsPowerShell\v1.0\powershell.exe",
                "PowerShell completion for orangu-gguf",
            ),
        ] {
            let script =
                shell_completions::script("orangu-gguf", shell, false, &COMPLETION_SCRIPTS)
                    .expect(shell);
            assert!(script.contains(marker), "{shell} -> {marker}");
        }
    }

    fn normalized(args: &[&str]) -> Vec<String> {
        normalize(args.iter().map(OsString::from))
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    /// `-ts` and `-cs` are two letters behind one dash, which every
    /// argument parser reads as two flags. They have to survive anyway.
    #[test]
    fn the_two_letter_short_options_become_their_long_spellings() {
        assert_eq!(
            normalized(&["orangu-gguf", "m.json", "-ts", "1b", "-cs", "8192"]),
            vec![
                "orangu-gguf",
                "m.json",
                "--training-size",
                "1b",
                "--context-size",
                "8192"
            ]
        );
        assert_eq!(
            normalized(&["orangu-gguf", "-ts=1b", "-cs=8k"]),
            vec!["orangu-gguf", "--training-size=1b", "--context-size=8k"]
        );
        // Anything else is left exactly as it was.
        assert_eq!(
            normalized(&["orangu-gguf", "-q", "q6_k", "-m", "a.gguf"]),
            vec!["orangu-gguf", "-q", "q6_k", "-m", "a.gguf"]
        );
    }

    #[test]
    fn both_spellings_of_every_option_parse_to_the_same_thing() {
        let short = Args::parse_from(normalize(
            [
                "orangu-gguf",
                "m.json",
                "-ts",
                "1b",
                "-cs",
                "8k",
                "-q",
                "q6_k",
            ]
            .iter()
            .map(OsString::from),
        ));
        let long = Args::parse_from(normalize(
            [
                "orangu-gguf",
                "m.json",
                "--training-size",
                "1b",
                "--context-size",
                "8k",
                "--quantization",
                "q6_k",
            ]
            .iter()
            .map(OsString::from),
        ));
        assert_eq!(short.training_size, long.training_size);
        assert_eq!(short.context_size, long.context_size);
        assert_eq!(short.quantization, long.quantization);
    }

    /// A bare manifest path sets no overrides at all: everything a run
    /// does comes out of the file, which is the whole point of the format.
    /// The options block in [`HELP`] is hand-written, so nothing but a
    /// test stops it drifting from the arguments it describes. An option
    /// added without a line here fails this.
    #[test]
    fn every_option_appears_in_the_help() {
        use clap::CommandFactory;
        let command = Args::command();
        let rendered = command.clone().render_help().to_string();
        for arg in command.get_arguments() {
            if let Some(long) = arg.get_long() {
                assert!(
                    rendered.contains(&format!("--{long}")),
                    "--{long} is not in the help block"
                );
            }
            if let Some(short) = arg.get_short() {
                assert!(
                    rendered.contains(&format!("-{short},")),
                    "-{short} is not in the help block"
                );
            }
        }
        // And the two spellings the argv rewrite exists for, in the column
        // an argument parser has no room for them in.
        assert!(rendered.contains("-ts, --training-size"), "{rendered}");
        assert!(rendered.contains("-cs, --context-size"), "{rendered}");
    }

    /// With nothing to go on, say what the arguments are rather than
    /// complaining that there were none.
    #[test]
    fn no_arguments_shows_the_help() {
        let error = Args::try_parse_from(["orangu-gguf"]).unwrap_err();
        assert_eq!(
            error.kind(),
            clap::error::ErrorKind::DisplayHelpOnMissingArgumentOrSubcommand
        );
        let rendered = error.to_string();
        assert!(rendered.contains("Usage: orangu-gguf"), "{rendered}");
        assert!(rendered.contains("--model"), "{rendered}");

        // An argument that is enough on its own still works.
        assert!(Args::try_parse_from(["orangu-gguf", "--list-quantizations"]).is_ok());
    }

    #[test]
    fn a_bare_manifest_path_overrides_nothing() {
        let args = Args::parse_from(normalize(
            ["orangu-gguf", "m.json"].iter().map(OsString::from),
        ));
        assert_eq!(args.manifest.as_deref(), Some(Path::new("m.json")));
        assert!(args.architecture.is_none());
        assert!(args.training_size.is_none());
        assert!(args.moe.is_none());
        assert!(!args.mtp && !args.no_mtp);
        assert!(args.quantization.is_none());
        assert!(args.context_size.is_none());
        assert!(args.output.is_none());

        // And the manifest's own defaults are the documented ones.
        let manifest =
            Manifest::parse(r#"{"repositories": [{"url": "u", "license": "MIT"}]}"#).unwrap();
        assert_eq!(manifest.training_size, "1b");
        assert_eq!(parse_context(&manifest.context_size).unwrap(), 262_144);
        assert_eq!(Ftype::parse(&manifest.quantization).unwrap(), Ftype::Bf16);
    }

    /// `-a` picks the architecture over the manifest's, and has no meaning
    /// when a model is converted rather than trained.
    #[test]
    fn the_architecture_is_taken_from_the_command_line() {
        for given in [
            ["m.json", "-a", "qwen35moe"].as_slice(),
            &["m.json", "--architecture", "qwen35moe"],
            &["m.json", "--architecture=qwen35moe"],
        ] {
            let args = Args::parse_from(normalize(
                std::iter::once("orangu-gguf")
                    .chain(given.iter().copied())
                    .map(OsString::from),
            ));
            let mut manifest =
                Manifest::parse(r#"{"repositories": [{"url": "u", "license": "MIT"}]}"#).unwrap();
            assert_eq!(manifest.architecture, "qwen4exp");
            override_manifest(&mut manifest, &args);
            let (arch, size, _) = shape(&manifest, 32768).unwrap();
            assert_eq!((arch, size.key), (Arch::Qwen35Moe, "1b"), "{given:?}");
        }
        assert!(Args::try_parse_from(["orangu-gguf", "-m", "a.gguf", "-a", "qwen35moe"]).is_err());
    }

    /// `--moe` changes the parts of the manifest's mixture it names and
    /// leaves the others, and has no meaning when a model is converted.
    #[test]
    fn the_mixture_is_taken_from_the_manifest_and_the_command_line() {
        let args = Args::parse_from(["orangu-gguf", "m.json", "--moe", "used=2,balance=0.01"]);
        let mut manifest = Manifest::parse(
            r#"{"training_size": "smoke", "moe": {"experts": 24, "used": 6},
                "repositories": [{"url": "u", "license": "MIT"}]}"#,
        )
        .unwrap();
        override_manifest(&mut manifest, &args);
        let (arch, size, name) = shape(&manifest, 32768).unwrap();
        let cfg = Config::from_size(arch, &size, 32768, 0, 8192);
        assert_eq!(
            (cfg.experts, cfg.experts_used, cfg.expert_ffn, cfg.aux_coef),
            (24, 2, 512, 0.01)
        );
        assert_eq!(name, cfg.counts().label());
        for refused in [
            ["orangu-gguf", "-m", "a.gguf", "--moe", "used=2"].as_slice(),
            &["orangu-gguf", "m.json", "--moe", "16"],
        ] {
            assert!(Args::try_parse_from(refused).is_err(), "{refused:?}");
        }
    }

    /// `--mtp` and `--no-mtp` decide over the manifest either way; only the
    /// second says anything about a model that is converted.
    #[test]
    fn the_mtp_head_is_taken_from_the_manifest_and_the_command_line() {
        for (field, option, expected) in [
            ("false", None, false),
            ("true", None, true),
            ("false", Some("--mtp"), true),
            ("true", Some("--no-mtp"), false),
        ] {
            let args = Args::parse_from(["orangu-gguf", "m.json"].into_iter().chain(option));
            let mut manifest = Manifest::parse(&format!(
                r#"{{"mtp": {field}, "repositories": [{{"url": "u", "license": "MIT"}}]}}"#
            ))
            .unwrap();
            override_manifest(&mut manifest, &args);
            assert_eq!(manifest.mtp, expected, "{field} {option:?}");
        }
        let parse = |given: &[&str]| Args::try_parse_from([&["orangu-gguf"], given].concat());
        assert!(parse(&["-m", "a.gguf", "--no-mtp"]).is_ok());
        assert!(parse(&["-m", "a.gguf", "--mtp"]).is_err());
        assert!(parse(&["m.json", "--mtp", "--no-mtp"]).is_err());
    }

    /// The completion scripts offer every architecture there is.
    #[test]
    fn every_architecture_is_offered_by_every_completion_script() {
        for script in [shell::BASH, shell::ZSH, shell::FISH, shell::POWERSHELL] {
            for arch in Arch::ALL {
                assert!(script.contains(arch.name()), "{}", arch.name());
            }
        }
    }

    #[test]
    fn context_lengths_parse_the_way_they_are_written() {
        assert_eq!(parse_context("256k").unwrap(), 262_144);
        assert_eq!(parse_context("8192").unwrap(), 8192);
        assert_eq!(parse_context("1M").unwrap(), 1_048_576);
        assert_eq!(parse_context("0.5k").unwrap(), 512);
        assert!(parse_context("0").is_err());
        assert!(parse_context("wide").is_err());
    }

    #[test]
    fn a_conversion_replaces_the_format_in_the_name_rather_than_stacking_it() {
        assert_eq!(base_name(Path::new("/m/model-BF16.gguf")), "model");
        assert_eq!(base_name(Path::new("/m/model-q8_0.gguf")), "model");
        assert_eq!(base_name(Path::new("/m/model.gguf")), "model");
        // A name that is only a format keeps it, rather than becoming
        // nothing at all.
        assert_eq!(base_name(Path::new("/m/BF16.gguf")), "BF16");
        assert_eq!(
            without_format("Ministral-3-3B-Instruct-2512-BF16"),
            "Ministral-3-3B-Instruct-2512"
        );
    }

    /// Without a template a chat endpoint refuses the request outright, so
    /// a freshly trained model reads as broken in every chat client. The
    /// turn token has to be declared with it, or generation runs past the
    /// end of the answer.
    #[test]
    fn the_file_carries_a_chat_template_and_the_turn_token() {
        let vocabulary = vocab::Vocab {
            tokens: vec![
                "a".into(),
                vocab::END_OF_TEXT.into(),
                vocab::CHATML[0].into(),
                vocab::CHATML[1].into(),
            ],
            merges: Vec::new(),
            token_type: vec![1, 3, 3, 3],
            bos: 1,
            eos: 1,
        };

        let keys = tokenizer_metadata(&vocabulary, vocab::CHAT_TEMPLATE);
        let template = keys
            .iter()
            .find(|(k, _)| k == "tokenizer.chat_template")
            .map(|(_, v)| v.clone())
            .expect("no tokenizer.chat_template");
        assert!(matches!(template, GgufValue::String(ref t) if t.contains("<|im_start|>")));
        assert!(
            keys.iter()
                .any(|(k, v)| k == "tokenizer.ggml.eot_token_id" && matches!(v, GgufValue::U32(3)))
        );

        // A manifest asking for no template gets a file with none, rather
        // than one carrying a format its model was never trained on.
        let bare = tokenizer_metadata(&vocabulary, "");
        assert!(!bare.iter().any(|(k, _)| k == "tokenizer.chat_template"));
    }

    #[test]
    fn byte_counts_read_as_sizes() {
        assert_eq!(bytes(512), "512 B");
        assert_eq!(bytes(1536), "1.5 KiB");
        assert_eq!(bytes(4 << 30), "4.0 GiB");
    }

    /// The command line as documented has to actually reach the pipeline:
    /// the architecture keys a trained model carries are the ones the
    /// inference side reads back.
    #[test]
    fn the_metadata_names_every_key_the_reader_needs() {
        let manifest = Manifest::parse(
            r#"{"name":"n","license":"Apache-2.0","repositories":[{"url":"u","license":"MIT"}]}"#,
        )
        .unwrap();
        for arch in Arch::ALL {
            let network = Model::new(model4::tests::tiny_of(arch), 1);
            let mut metadata = model_metadata(&manifest, arch.name(), Ftype::Bf16, "28M-A9M", None);
            metadata.extend(architecture_metadata(&network));
            let keys: Vec<&str> = metadata.iter().map(|(k, _)| k.as_str()).collect();
            for required in [
                "general.architecture",
                "general.file_type",
                "general.license",
                "orangu.training.repositories",
            ] {
                assert_eq!(
                    keys.iter().filter(|k| **k == required).count(),
                    1,
                    "{required} in {keys:?}"
                );
            }
            for suffix in [
                "context_length",
                "embedding_length",
                "block_count",
                "attention.head_count",
                "attention.head_count_kv",
                "attention.key_length",
                "attention.layer_norm_rms_epsilon",
                "rope.freq_base",
                "rope.dimension_count",
                "vocab_size",
                "expert_count",
                "expert_used_count",
                "full_attention_interval",
                "ssm.conv_kernel",
                "ssm.state_size",
                "ssm.group_count",
                "ssm.time_step_rank",
            ] {
                let required = format!("{}.{suffix}", arch.name());
                assert!(
                    keys.contains(&required.as_str()),
                    "{required} is missing from {keys:?}"
                );
            }
        }
    }

    /// The trainer takes the two hybrids and names them when it refuses
    /// another.
    #[test]
    fn a_manifest_names_one_of_the_two_architectures() {
        let of = |architecture: &str, size: &str| {
            let mut manifest =
                Manifest::parse(r#"{"repositories": [{"url": "u", "license": "MIT"}]}"#).unwrap();
            manifest.architecture = architecture.into();
            manifest.training_size = size.into();
            shape(&manifest, 32768)
        };
        for arch in Arch::ALL {
            let (got, size, _) = of(arch.name(), "smoke").unwrap();
            assert_eq!((got, size.key), (arch, "smoke"));
            let (got, _, name) = of(arch.name(), "35b-a4b").unwrap();
            assert_eq!((got, name.as_str()), (arch, "35B-A4B"));
        }
        let err = of("qwen3", "tiny").unwrap_err().to_string();
        assert!(
            err.contains("qwen3") && err.contains("qwen4exp, qwen35moe"),
            "{err}"
        );
        let err = of("qwen35moe", "large").unwrap_err().to_string();
        assert!(err.contains("tiny, smoke, 1b"), "{err}");
    }
}
