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

//! Interactive `--init` flow that writes `~/.orangu/orangu-server.conf`.

use crate::config::{
    BUNDLED_HOST, DEFAULT_DRAFT_TOKENS, DEFAULT_READ_SIZE, HOST_ALL, HOST_ALL_ALIAS,
    KEYCLOAK_SECTION, KeycloakConfiguration, KvCache, PROMETHEUS_SECTION, Role, WEB_SECTION,
    WORKERS_SECTION, WebAccess, default_delete, default_download, default_host,
    default_npu_cache_gb, default_npu_precompile, default_port, default_prometheus_port,
    default_reexec, default_web_port, default_workers_port, is_public_host,
};
use crate::workers::protocol::ActivationFormat;
use anyhow::{Context, Result, anyhow};
use orangu::logging::{LOG_TYPES, LogTarget, default_log_path};
use rustyline::{
    Config, Context as RlContext, Editor, Helper,
    completion::{Completer, FilenameCompleter, Pair},
    error::ReadlineError,
    highlight::Highlighter,
    hint::Hinter,
    history::DefaultHistory,
    validate::Validator,
};
use std::borrow::Cow;
use std::io::{IsTerminal, Write};
use std::net::IpAddr;
use std::path::{Path, PathBuf};

/// Grey ANSI truecolor used for the `model` and `host` prompts' inline
/// ghost-text hints (`ModelCompleter`/`HostCompleter`'s own
/// `highlight_hint`) — the same color `src/tui/screen.rs`'s
/// own `GHOST_TEXT` uses for orangu's main chat REPL, duplicated here rather
/// than exported from there for the same reason `DirCompleter` is
/// duplicated from `orangu-coordinator`'s wizard: it's a one-line constant
/// and each `--init` wizard is its own self-contained binary.
const GHOST_TEXT: &str = "\x1b[38;2;120;120;120m";

const ANSI_RESET: &str = "\x1b[0m";

pub fn run_init() -> Result<()> {
    println!("orangu-server configuration");
    println!("============================\n");

    let models = prompt_dir("models", huggingface_cache_dir().as_deref())?;
    let groups = orangu::model_spec::scan_models_dir(Path::new(&models))
        .map(|models| orangu::model_spec::group_models(&models))
        .unwrap_or_default();
    // The catalogue's models that fit here and are not installed, offered
    // after the installed ones: a spec not yet downloaded is fetched when
    // the server first starts with it.
    let catalogue = catalogue_offer(&groups);
    let model = prompt_model(&groups, &catalogue)?;
    let drafter = orangu::model_catalogue::entry_for(model.split(':').next().unwrap_or(&model))
        .and_then(|e| match e.drafter {
            Some(orangu::model_catalogue::Drafter::Model(d)) => Some(d),
            _ => None,
        });
    // A picture generator's role is not a choice (`Role::fixed_by_model`):
    // the file decides it, so the prompt is answered rather than asked —
    // echoed in the `key: value` shape the answered prompt would have had.
    // Whether it is one is read off the same `SUPPORTED` column the
    // server's own picker shows, so a spec that isn't installed yet (no
    // row) is asked for a role like any language model.
    let support =
        nr_of(&groups, &model).and_then(|nr| crate::model_support(&groups).into_iter().nth(nr - 1));
    let image_model = support.as_ref().is_some_and(|support| support.image);
    let video_model = support.as_ref().is_some_and(|support| support.video);
    let audio_model = support.as_ref().is_some_and(|support| support.audio);
    let image_variant = support
        .and_then(|support| support.architecture)
        .and_then(|arch| crate::engine::image::Variant::from_architecture(&arch))
        .unwrap_or(crate::engine::image::Variant::QwenImage);
    let role = if image_model {
        println!("role: {}", Role::Image.label());
        Role::Image
    } else if video_model {
        println!("role: {}", Role::Video.label());
        Role::Video
    } else if audio_model {
        println!("role: {}", Role::Audio.label());
        Role::Audio
    } else {
        prompt_role(
            &format!("role [{}]: ", Role::default().label()),
            Role::default(),
        )?
    };
    // The picture pipeline's own keys, asked only when there is a picture
    // pipeline to configure — for a language model they would be seven
    // questions with no effect. Each answered by Enter unless the operator
    // wants something other than Qwen-Image's release settings, and written
    // only then, like every other default below.
    let image = if role == Role::Image {
        let turbo = image_variant.is_step_distilled(&model);
        Some(prompt_image_keys(Path::new(&models), image_variant, turbo)?)
    } else {
        None
    };
    let video = if role == Role::Video {
        Some(prompt_video_keys()?)
    } else {
        None
    };
    let host = prompt_host(&default_host())?;
    let port = prompt_line("port", &default_port().to_string())?;
    // Empty leaves the server open. On a widened address the label says what
    // that means: a key is the difference between a private tool and a
    // published inference engine.
    let api_key = if is_public_host(&host) {
        prompt_line(
            "api_key (blank = no authentication, and the server is reachable off this machine)",
            "",
        )?
    } else {
        prompt_line("api_key (blank = no authentication)", "")?
    };
    let serving = prompt_serving_keys(role, drafter.unwrap_or(""))?;
    // A storage knob rather than a deployment one, so it is asked after
    // everything that decides *what* is served and *where*, and answered by
    // pressing Enter unless the operator has measured their own drive. The
    // unit is in the label because KiB against MiB is exactly the mistake
    // this prompt would otherwise invite.
    let read_size = prompt_line("read_size (KiB)", &DEFAULT_READ_SIZE.to_string())?;
    // Last of the `[orangu-server]` keys: where the server says what it has
    // to say is a deployment question, and the answer that matters — a file
    // — is the one a `--daemon` run needs, since detached it has no console.
    let log = prompt_log_target()?;

    // The web console is a section of its own, so it is one yes/no question
    // rather than a port that has to be guessed at (and `0` remembered as
    // the way to decline). Declining writes no `[web]` section at all.
    let web = if prompt_bool("Add web console", true)? {
        // This machine only, wherever the API went: the console reads chats
        // and changes the server, so putting it on the network is an answer
        // somebody gives rather than one they inherit.
        let web_host = prompt_host(BUNDLED_HOST)?;
        let web_port = prompt_line("port", &default_web_port().to_string())?;
        let reexec = prompt_bool("reexec", default_reexec())?;
        let delete = prompt_bool("delete", default_delete())?;
        let download = prompt_bool("download", default_download())?;
        let access = prompt_web_access(&web_host, !api_key.trim().is_empty())?;
        Some((web_host, web_port, reexec, delete, download, access))
    } else {
        None
    };

    // A section of its own, the same shape as the web console above. On by
    // default; declining writes no `[prometheus]` section at all.
    let metrics = if prompt_bool("Add Prometheus metrics", true)? {
        // This machine only, like the console: the port checks no key.
        let metrics_host = prompt_host(BUNDLED_HOST)?;
        let metrics_port = prompt_line("port", &default_prometheus_port().to_string())?;
        let allow_open = is_public_host(&metrics_host)
            && prompt_bool(
                "allow_open (other machines can read the metrics, without a password)",
                false,
            )?;
        let allowed_hosts = prompt_allowed_hosts(PROMETHEUS_SECTION)?;
        Some((metrics_host, metrics_port, allow_open, allowed_hosts))
    } else {
        None
    };

    // The same shape again: on by default, and declining writes no
    // `[workers]` section at all.
    let workers = if prompt_bool("Add workers", true)? {
        let workers_host = prompt_host(&host)?;
        let workers_port = prompt_line("port", &default_workers_port().to_string())?;
        // Every node of a tree is found on the same channel, and listens on
        // the same port.
        let name = prompt_line(
            &format!(
                "channel name (the same on every node; all listen on port {})",
                workers_port.trim()
            ),
            DEFAULT_CHANNEL,
        )?;
        // The same warning the API key gives: a blank secret on a widened
        // address lets anything that reaches the port take part.
        // None (the default), a generated one, or one typed in — the same on
        // every node of the tree, so a generated one is shown to be copied.
        let secret = match prompt_choice(
            "secret (none, generate or type)",
            "none",
            &["none", "generate", "type"],
        )?
        .as_str()
        {
            "generate" => {
                let secret = new_secret();
                println!("secret: {secret} (give every node of the tree the same)");
                secret
            }
            "type" => prompt_required("secret (the same on every node of the tree)")?,
            _ => String::new(),
        };
        let activations = prompt_choice(
            "activations",
            ActivationFormat::default().label(),
            &ActivationFormat::NAMES,
        )?;
        let activations = ActivationFormat::parse(&activations).unwrap_or_default();
        Some(WorkersAnswers {
            host: workers_host,
            port: workers_port,
            name: name.trim().to_string(),
            secret: Some(secret.trim().to_string()).filter(|s| !s.is_empty()),
            activations,
        })
    } else {
        None
    };

    let mut contents = format!("[orangu-server]\nmodels = {models}\n");
    if !model.is_empty() {
        contents.push_str(&format!("model = {model}\n"));
    }
    if role != Role::default() {
        contents.push_str(&format!("role = {}\n", role.label()));
    }
    if let Some(image) = &image {
        contents.push_str(&image.render());
    }
    if let Some(video) = &video {
        contents.push_str(&video.render());
    }
    contents.push_str(&format!("host = {host}\nport = {port}\n"));
    if !api_key.trim().is_empty() {
        contents.push_str(&format!("api_key = {}\n", api_key.trim()));
    }
    contents.push_str(&serving.render());
    // Written only when it differs from the default, the same rule `role`
    // and the `[web]` booleans follow — a config file full of restated
    // defaults hides the two lines that were actually chosen.
    if read_size.trim() != DEFAULT_READ_SIZE.to_string() {
        contents.push_str(&format!("read_size = {}\n", read_size.trim()));
    }
    // `console` is the default and is omitted like every other default
    // above. A file's `log_path` is written even when it is the loader's
    // own default, because that default moves with the directory the server
    // is started from: the file this wizard showed is the file the config
    // should keep naming.
    if let Some(path) = log.path() {
        contents.push_str(&format!(
            "log_type = {}\nlog_path = {}\n",
            log.log_type(),
            path.display()
        ));
    }
    if let Some((web_host, web_port, reexec, delete, download, access)) = &web {
        // `host` and `port` together, the same pair `[orangu-server]` writes
        // unconditionally above — a section that names where it listens
        // reads better than one that leaves half of it implied.
        contents.push_str(&format!(
            "\n[{WEB_SECTION}]\nhost = {web_host}\nport = {web_port}\n"
        ));
        // Written only when it differs from the default, matching how `role`
        // is handled above and how `--init` stays terse generally.
        if *reexec != default_reexec() {
            contents.push_str(&format!(
                "reexec = {}\n",
                if *reexec { "yes" } else { "no" }
            ));
        }
        if *delete != default_delete() {
            contents.push_str(&format!(
                "delete = {}\n",
                if *delete { "yes" } else { "no" }
            ));
        }
        if *download != default_download() {
            contents.push_str(&format!(
                "download = {}\n",
                if *download { "yes" } else { "no" }
            ));
        }
        contents.push_str(&render_web_access(access));
        if let Some(keycloak) = &access.keycloak {
            contents.push_str(&render_keycloak(keycloak));
        }
    }
    if let Some((metrics_host, metrics_port, allow_open, allowed_hosts)) = &metrics {
        contents.push_str(&format!(
            "\n[{PROMETHEUS_SECTION}]\nhost = {metrics_host}\nport = {}\n",
            metrics_port.trim()
        ));
        if *allow_open {
            contents.push_str("allow_open = yes\n");
        }
        contents.push_str(&render_allowed_hosts(allowed_hosts));
    }
    if let Some(workers) = &workers {
        contents.push_str(&workers.render());
    }

    println!("\nConfiguration to write:\n");
    println!("{contents}");

    if !prompt_bool_yes_default("Write this configuration?")? {
        println!("Aborted. No changes written.");
        return Ok(());
    }

    let dir = home::home_dir()
        .context("failed to resolve home directory")?
        .join(".orangu");
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create directory {}", dir.display()))?;
    let path = dir.join("orangu-server.conf");
    std::fs::write(&path, contents)
        .with_context(|| format!("failed to write {}", path.display()))?;
    println!("Wrote {}", path.display());

    Ok(())
}

/// Where Hugging Face downloads land by default (`~/.cache/huggingface/hub`
/// on Linux/macOS, `%USERPROFILE%\.cache\huggingface\hub` on Windows) — the
/// same directory llama.cpp's own `-hf` falls back to when
/// `LLAMA_CACHE`/`HF_HUB_CACHE`/etc. aren't set. Offered as `--init`'s
/// default `models` value so pointing `orangu-server` at whatever's likely
/// already there is just pressing Enter — and taken outright, for the same
/// reason, as the models directory of a bundled server started with no
/// config file (`config::bundled_configuration`) and of a `bundle` run that
/// has no config file to read one from.
pub(crate) fn huggingface_cache_dir() -> Option<PathBuf> {
    Some(
        home::home_dir()?
            .join(".cache")
            .join("huggingface")
            .join("hub"),
    )
}

struct DirCompleter {
    inner: FilenameCompleter,
    /// What an empty line ghosts, when the prompt has a default worth
    /// previewing (`log_path`); `None` (`models`) leaves the empty line to
    /// the filesystem, which ghosts the first entry of the current
    /// directory.
    empty_line: Option<String>,
}

impl Completer for DirCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        ctx: &RlContext<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        self.inner.complete(line, pos, ctx)
    }
}

impl Hinter for DirCompleter {
    type Hint = String;

    /// Ghost-suggests the rest of the directory being typed, from the same
    /// [`FilenameCompleter`] TAB completes with — so what the grey text
    /// previews and what TAB fills in can never disagree.
    fn hint(&self, line: &str, pos: usize, ctx: &RlContext<'_>) -> Option<String> {
        // Only hint when the cursor is at the end of the line — matching
        // `rustyline`'s own `HistoryHinter` convention: a hint previewing
        // what comes *after* the cursor makes no sense while editing
        // earlier in the middle of an already-typed path.
        if pos < line.len() {
            return None;
        }
        if line.is_empty() && self.empty_line.is_some() {
            return self.empty_line.clone();
        }
        let (start, candidates) = self.inner.complete(line, pos, ctx).ok()?;
        let candidate = candidates.first()?;
        let typed = line.get(start..pos)?;
        candidate
            .replacement
            .strip_prefix(typed)
            .filter(|suffix| !suffix.is_empty())
            .map(str::to_string)
    }
}

impl Highlighter for DirCompleter {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("{GHOST_TEXT}{hint}{ANSI_RESET}"))
    }
}
impl Validator for DirCompleter {}
impl Helper for DirCompleter {}

/// Prompts for `log_type` (TAB-completing `console`/`file`, ghosting the
/// default `console`), and — only on `file`, since nothing else reads it —
/// for `log_path`, with the same filesystem completion and ghost text the
/// `models` prompt has and the loader's own [`default_log_path`]
/// (`orangu-server.log` in the current directory) ghosted on the empty
/// line. A `log_type` that is neither of the two re-prompts, as
/// [`LogTarget::from_keys`] would reject it at load time anyway; the path is
/// accepted as typed, since the server creates the file (and a directory
/// that isn't there yet) when it starts.
fn prompt_log_target() -> Result<LogTarget> {
    let default = LogTarget::default();
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<OptionCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(OptionCompleter {
        options: LOG_TYPES.iter().map(|option| option.to_string()).collect(),
        default: Some(default.log_type().to_string()),
    }));
    let log_type = loop {
        let value = match editor.readline(&format!("log_type [{}]: ", default.log_type())) {
            Ok(line) => line.trim().to_lowercase(),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                return Err(anyhow!("aborted: reached end of input"));
            }
            Err(err) => return Err(err.into()),
        };
        if value.is_empty() {
            break default.log_type().to_string();
        }
        if LOG_TYPES.contains(&value.as_str()) {
            break value;
        }
        println!("'{value}' is not one of: {}.", LOG_TYPES.join(", "));
    };
    if log_type == default.log_type() {
        return Ok(default);
    }
    let path = prompt_path("log_path", &default_log_path(crate::config::SERVER_SECTION))?;
    LogTarget::from_keys(crate::config::SERVER_SECTION, Some(&log_type), Some(&path))
}

/// Prompts for a filesystem path with the same TAB completion and ghost
/// text as [`prompt_dir`], and `default` — shown in the label and ghosted
/// on the empty line, so what Enter takes is visible before it is pressed —
/// kept on an empty entry. Creates nothing: the path names a file the
/// server opens itself.
fn prompt_path(label: &str, default: &Path) -> Result<String> {
    let default = default.display().to_string();
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<DirCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(DirCompleter {
        inner: FilenameCompleter::new(),
        empty_line: Some(default.clone()),
    }));

    let value = match editor.readline(&format!("{label} [{default}]: ")) {
        Ok(line) => line.trim().to_string(),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            return Err(anyhow!("aborted: reached end of input"));
        }
        Err(err) => return Err(err.into()),
    };
    Ok(if value.is_empty() { default } else { value })
}

fn prompt_dir(label: &str, default: Option<&std::path::Path>) -> Result<String> {
    let default_display = default.map(|d| d.display().to_string());
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<DirCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(DirCompleter {
        inner: FilenameCompleter::new(),
        empty_line: None,
    }));

    loop {
        let prompt_label = match &default_display {
            Some(d) => format!("{label} [{d}]: "),
            None => format!("{label} []: "),
        };
        let value = match editor.readline(&prompt_label) {
            Ok(line) => line.trim().to_string(),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                return Err(anyhow!("aborted: reached end of input"));
            }
            Err(err) => return Err(err.into()),
        };
        let value = if value.is_empty() {
            match &default_display {
                Some(d) => d.clone(),
                None => {
                    println!("A value is required.");
                    continue;
                }
            }
        } else {
            value
        };
        // A directory that isn't there yet is simply created, silently —
        // only a failure is worth a line, since that's the one case the
        // prompt comes back for.
        let path = PathBuf::from(&value);
        if !path.is_dir()
            && let Err(err) = std::fs::create_dir_all(&path)
        {
            println!("failed to create '{value}': {err}");
            continue;
        }
        return Ok(value);
    }
}

/// A rustyline helper that TAB-completes the whole line against a fixed set
/// of options — the five role names for [`prompt_role`], and `console`/
/// `file` for [`prompt_log_target`] — matching the typed prefix case-
/// insensitively. Mirrors `orangu`'s own `OptionCompleter`
/// (`src/bin/orangu/init.rs`), duplicated here rather than shared since
/// each `--init` wizard is a separate, self-contained binary.
struct OptionCompleter {
    options: Vec<String>,
    /// What an empty line means, ghosted so pressing Enter has a visible
    /// effect before it is pressed. `None` leaves an empty line unhinted.
    default: Option<String>,
}

impl Completer for OptionCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &RlContext<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let prefix = line[..pos].to_lowercase();
        let matches = self
            .options
            .iter()
            .filter(|option| option.to_lowercase().starts_with(&prefix))
            .map(|option| Pair {
                display: option.clone(),
                replacement: option.clone(),
            })
            .collect();
        Ok((0, matches))
    }
}

impl Hinter for OptionCompleter {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, _ctx: &RlContext<'_>) -> Option<String> {
        // Same end-of-line rule as every other hinter here.
        if pos < line.len() {
            return None;
        }
        if line.is_empty() {
            return self.default.clone();
        }
        let prefix = line.to_lowercase();
        let candidate = self
            .options
            .iter()
            .find(|option| option.to_lowercase().starts_with(&prefix))?;
        candidate
            .get(line.len()..)
            .filter(|suffix| !suffix.is_empty())
            .map(str::to_string)
    }
}

impl Highlighter for OptionCompleter {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("{GHOST_TEXT}{hint}{ANSI_RESET}"))
    }
}
impl Validator for OptionCompleter {}
impl Helper for OptionCompleter {}

/// Prompts for the optional `model` key — only consulted in `--daemon`
/// mode — TAB-completing over the models already
/// installed under `models_dir`: every `NR` *and* every `MODEL` label,
/// both in exactly the order `orangu-server list` prints them (both call
/// the same `group_models`, which sorts by label — nothing here re-sorts),
/// and the same pairing `orangu-server`'s own shell completion uses for
/// `show`/`download`'s argument. The `MODEL` labels also drive an inline
/// grey ghost suggestion while typing (see [`ModelCompleter`]), so the
/// prompt opens already previewing the first installed model. Like
/// [`prompt_dir`], doesn't require the typed
/// value to be one of them: a local path or a `<user>/<model>[:quant]`
/// Hugging Face spec not yet downloaded is equally valid, and an empty
/// entry is fine too — daemon mode is the only thing that needs it.
///
/// The one case that isn't asked at all is a `models_dir` holding exactly
/// one model (see [`sole_model`]) — there's nothing to choose between, so
/// it's taken and echoed as a plain `model: <label>` line rather than
/// typed out.
fn prompt_model(groups: &[orangu::model_spec::ModelGroup], catalogue: &[String]) -> Result<String> {
    if catalogue.is_empty()
        && let Some(only) = sole_model(groups)
    {
        // Echoed in the same `key: value` shape as the prompts around it,
        // so the transcript reads as if it had been answered.
        println!("model: {}", only.label);
        return Ok(only.label.clone());
    }

    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<ModelCompleter, DefaultHistory> = Editor::with_config(config)?;
    let mut options = model_completion_options(groups);
    let mut labels = model_hint_options(groups);
    options.extend(catalogue.iter().cloned());
    labels.extend(catalogue.iter().cloned());
    editor.set_helper(Some(ModelCompleter { options, labels }));

    match editor.readline("model []: ") {
        Ok(line) => Ok(line.trim().to_string()),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            Err(anyhow!("aborted: reached end of input"))
        }
        Err(err) => Err(err.into()),
    }
}

/// The catalogue's models that fit this machine and are not in `groups`,
/// printed as a table, their specs returned for the `model` prompt to
/// offer after the installed ones.
fn catalogue_offer(groups: &[orangu::model_spec::ModelGroup]) -> Vec<String> {
    let cpu = orangu::hardware::detect_cpu();
    let gpus = orangu::hardware::detect_gpus(cpu.total_memory_bytes);
    let installed = |repo: &str| {
        groups.iter().any(|g| {
            g.hf_repo
                .as_deref()
                .is_some_and(|r| r.eq_ignore_ascii_case(repo))
        })
    };
    let fit: Vec<_> = crate::suggest::catalogue_for(&cpu, &gpus)
        .into_iter()
        .filter(|(e, _)| !installed(e.repo))
        .collect();
    if fit.is_empty() {
        return Vec::new();
    }
    println!("Catalogue models that fit this machine (fetched on first start):");
    let width = fit.iter().map(|(e, _)| e.spec().len()).max().unwrap_or(0);
    for (e, context) in &fit {
        println!(
            "  {:<width$}  {:>7}  {:>6} tokens  {}",
            e.spec(),
            orangu::model_catalogue::format_size(e.file_bytes),
            context,
            e.roles.join(","),
        );
    }
    println!();
    fit.into_iter().map(|(e, _)| e.spec()).collect()
}

/// TAB-completes the `model` prompt over `options` — every `NR` and every
/// `MODEL` label, per [`model_completion_options`] — while ghost-suggesting
/// from `labels` alone ([`model_hint_options`]). The split is deliberate: an
/// `NR` is a two-keystroke shorthand someone types on purpose, a model name
/// is the thing worth previewing, so an empty line opens already ghosting
/// the first installed model rather than the digit `1`.
struct ModelCompleter {
    options: Vec<String>,
    labels: Vec<String>,
}

impl Completer for ModelCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &RlContext<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let prefix = line[..pos].to_lowercase();
        let matches = self
            .options
            .iter()
            .filter(|option| option.to_lowercase().starts_with(&prefix))
            .map(|option| Pair {
                display: option.clone(),
                replacement: option.clone(),
            })
            .collect();
        Ok((0, matches))
    }
}

impl Hinter for ModelCompleter {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, _ctx: &RlContext<'_>) -> Option<String> {
        // Same "only at the end of the line" rule as `HostCompleter::hint`.
        if pos < line.len() {
            return None;
        }
        let prefix = line.to_lowercase();
        let candidate = self
            .labels
            .iter()
            .find(|label| label.to_lowercase().starts_with(&prefix))?;
        candidate
            .get(line.len()..)
            .filter(|suffix| !suffix.is_empty())
            .map(str::to_string)
    }
}

impl Highlighter for ModelCompleter {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("{GHOST_TEXT}{hint}{ANSI_RESET}"))
    }
}
impl Validator for ModelCompleter {}
impl Helper for ModelCompleter {}

/// The model to take without asking: `Some` only when the models directory
/// holds exactly one — the same one-row-per-model grouping `orangu-server
/// list` prints, so "one model" means one *label*, however many `.gguf`
/// files (a sharded model's parts) back it. Two or more is a real choice
/// and gets prompted for; none is handled by each caller in turn — here,
/// leaving the `model` key empty (equally valid: only `--daemon` consults
/// it at all); in `main.rs`, the "no models found" error.
///
/// Shared with `main.rs`'s own `select_model_interactively`, so a plain
/// `orangu-server` run and the `--init` wizard agree on when there's
/// nothing to ask.
pub(crate) fn sole_model(
    groups: &[orangu::model_spec::ModelGroup],
) -> Option<&orangu::model_spec::ModelGroup> {
    match groups {
        [only] => Some(only),
        _ => None,
    }
}

/// Turns `group_models`'s output into TAB-completion candidates: `NR` (its
/// 1-based position — `resolve_show_target`'s own NR resolution counts the
/// exact same way) immediately followed by that row's `MODEL:QUANT`
/// ([`qualified_label`]), for every group in turn — the same NR-then-MODEL pairing, in the same
/// order, `orangu-server`'s own shell completion for `show`/`download`
/// prints from `orangu-server list`'s output (`awk 'NR>1 {print $1; print
/// $2}'`). Split out from [`prompt_model`] so this ordering claim is
/// actually checked, not just asserted in a doc comment.
fn model_completion_options(groups: &[orangu::model_spec::ModelGroup]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    groups
        .iter()
        .enumerate()
        .flat_map(|(index, group)| [(index + 1).to_string(), qualified_label(group)])
        // Two snapshots of one repo at one quantization would still collide;
        // each distinct candidate is offered once, in first-seen order, so
        // the NR-then-MODEL ordering above holds for everything that
        // survives. (Every such row keeps its own `NR` regardless.)
        .filter(|option| seen.insert(option.clone()))
        .collect()
}

/// A group's `MODEL` column with its `QUANT` appended —
/// `unsloth/gemma-4-E2B-it-GGUF:Q4_K_M` — which is what the prompt offers
/// and what an answer gets written to the config as.
///
/// The bare label is not enough. A repo with several quantizations on disk
/// prints the same `MODEL` on every one of their rows, so offering that
/// would list one name eight times over and — worse — write a `model =`
/// value that resolves to whichever of them comes first, rather than the one
/// picked. `<repo>:<quant>` is a spelling
/// [`orangu::model_spec::ModelGroup::matches_label`] already accepts, so it
/// resolves straight back to this exact row.
///
/// Falls back to the plain label where that spelling wouldn't resolve: a
/// model outside the Hugging Face cache layout has no repo id to qualify,
/// and one whose file says nothing about its scheme has no quantization to
/// qualify it with.
fn qualified_label(group: &orangu::model_spec::ModelGroup) -> String {
    match (&group.hf_repo, &group.quantization) {
        (Some(repo), Some(quant)) => format!("{repo}:{quant}"),
        _ => group.label.clone(),
    }
}

/// What the `model` prompt ghost-suggests from: the `MODEL:QUANT` labels
/// only ([`qualified_label`]), in `group_models` order — so the first one is the first row `orangu-server
/// list` prints, and it's what an empty line previews. Deliberately not
/// [`model_completion_options`]'s NR-and-label interleaving: its first entry
/// is the digit `1`, which is a shorthand to type, not a model to preview.
fn model_hint_options(groups: &[orangu::model_spec::ModelGroup]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    groups
        .iter()
        .map(qualified_label)
        .filter(|label| seen.insert(label.clone()))
        .collect()
}

/// The model prompt of `orangu-server`'s own interactive startup picker,
/// with `default` (the `NR` of whatever `[orangu-server].model` names, when
/// it names something installed) pre-selected — ghosted on the empty line,
/// and returned when Enter is pressed on nothing.
///
/// The pre-selection shows *only* as the ghost: no `[61]` after the label
/// as well. The bracketed form is right for a prompt whose default can't be
/// previewed any other way (`--init`'s `port`, `host`, and the rest), but
/// here it would print the same value twice on one line, once in a place the
/// answer can't be typed and once where it can.
///
/// TAB completes over every `NR` *and* every `MODEL:QUANT`
/// ([`model_completion_options`]) — the same candidates `--init`'s own
/// `model` prompt offers — so anything the prompt suggests is also something
/// the caller accepts. Returns the answer as typed; resolving it is the
/// caller's job, since it accepts more spellings than are offered.
pub(crate) fn prompt_model_nr(
    groups: &[orangu::model_spec::ModelGroup],
    default: Option<&str>,
) -> Result<String> {
    // The blank line separating the table above from the prompt, printed
    // rather than folded into the prompt string — `echo_answer` rewrites the
    // prompt's own line afterwards, and a leading newline in it would make
    // that rewrite land a line too high.
    println!();
    let label = "Model: ";
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<OptionCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(OptionCompleter {
        options: model_completion_options(groups),
        default: default.map(str::to_string),
    }));

    let value = match editor.readline(label) {
        Ok(line) => line.trim().to_string(),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            return Err(anyhow!("aborted: reached end of input"));
        }
        Err(err) => return Err(err.into()),
    };
    match (value.is_empty(), default) {
        (true, Some(default)) => Ok(default.to_string()),
        (true, None) => Err(anyhow!("no model selected")),
        (false, _) => Ok(value),
    }
}

/// Rewrites the line a prompt was just answered on so it reads
/// `<label><value>`.
///
/// Without this, answering a ghost-only prompt with Enter leaves `Model: `
/// with nothing after it: the ghost is a hint, not part of the line, so it
/// vanishes the moment Enter is pressed and takes the record of what was
/// chosen with it. The startup transcript is the only place that says which
/// model and role this server came up on before the banner prints, so it has
/// to survive.
///
/// Idempotent for a typed answer — rewriting `Model: 61` as `Model: 61`
/// changes nothing on screen — so the caller doesn't have to know which of
/// the two happened. Skipped entirely when stdout isn't a terminal: there is
/// no line to move back up to in a pipe or a log file, and the escape codes
/// would be the only thing that landed there.
pub(crate) fn echo_answer(label: &str, value: &str) {
    if !std::io::stdout().is_terminal() {
        return;
    }
    print!("{}", answer_line(label, value));
    let _ = std::io::stdout().flush();
}

/// The escape sequence [`echo_answer`] writes: up onto the line `readline`
/// just left behind, clear it, write it out again with the value that was
/// actually taken. Split out so the cursor arithmetic is testable — it is
/// the part that quietly ruins the line above if `label` ever grows a
/// newline of its own.
fn answer_line(label: &str, value: &str) -> String {
    debug_assert!(
        !label.contains('\n'),
        "a label with a newline would put the rewrite on the wrong line"
    );
    format!("\x1b[1A\r\x1b[2K{label}{value}\n")
}

/// Where `spec` sits in `groups` as an `NR`, or `None` when it names
/// nothing installed — a repo that hasn't been downloaded yet, most often,
/// which has no row to point at and is left to the caller to fetch.
///
/// Accepts every spelling the listing itself does: an `NR`, a `MODEL` label,
/// the `MODEL:QUANT` spelling [`qualified_label`] offers, and a path to any
/// of a model's shards.
pub(crate) fn nr_of(groups: &[orangu::model_spec::ModelGroup], spec: &str) -> Option<usize> {
    if let Ok(nr) = spec.parse::<usize>() {
        return (nr >= 1 && nr <= groups.len()).then_some(nr);
    }
    let path = std::fs::canonicalize(spec).ok();
    groups
        .iter()
        .position(|group| {
            group.matches_label(spec)
                || qualified_label(group) == spec
                || path.as_ref().is_some_and(|path| {
                    group
                        .paths
                        .iter()
                        .any(|shard| std::fs::canonicalize(shard).is_ok_and(|s| s == *path))
                })
        })
        .map(|index| index + 1)
}

/// Prompts for a [`Role`], TAB-completing over the five role names a
/// language model can take — `image` is not offered, because it is never
/// chosen: it is the role of a `qwen_image` model, fixed by the file
/// ([`Role::fixed_by_model`]), and every caller of this prompt has already
/// established the model is not one —
/// (dropdown-style: an empty `TAB` press lists every option, matching
/// `rustyline`'s `CompletionType::List`) and defaulting to [`Role::All`] on
/// an empty entry. `prompt` is the exact readline prompt text to show —
/// callers word it for their own context: `run_init`'s wizard (`role`'s
/// only consulted in `--daemon` mode) versus
/// `main.rs`'s plain interactive startup (`select_role_interactively`,
/// where the chosen role takes effect immediately for this run). Unlike
/// `model`'s free-form spec, `role` has a fixed, small set of valid
/// values, so (unlike [`prompt_dir`], which just creates a path that isn't
/// there yet) an unrecognized entry here just re-prompts:
/// there's no sensible way to "use" a role that isn't one of the five
/// on offer — and `image`, typed here, is refused for the same reason it
/// is not listed.
pub(crate) fn prompt_role(prompt: &str, default: Role) -> Result<Role> {
    let options: Vec<String> = [
        Role::All,
        Role::Code,
        Role::Review,
        Role::Explorer,
        Role::Embedding,
    ]
    .iter()
    .map(|role| role.label().to_string())
    .collect();

    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<OptionCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(OptionCompleter {
        options,
        default: Some(default.label().to_string()),
    }));

    loop {
        let value = match editor.readline(prompt) {
            Ok(line) => line.trim().to_string(),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                return Err(anyhow!("aborted: reached end of input"));
            }
            Err(err) => return Err(err.into()),
        };
        if value.is_empty() {
            return Ok(default);
        }
        match Role::parse(&value) {
            Ok(role) if role.fixed_by_model() => {
                println!(
                    "the {} role is not chosen: it is the role of a qwen_image model, which \
                     takes it on its own (expected all, code, review, explorer, or embedding)",
                    role.label()
                );
                continue;
            }
            Ok(role) => return Ok(role),
            Err(err) => {
                println!("{err}");
                continue;
            }
        }
    }
}

/// One candidate offered at the `host` prompt: `value` is what lands in the
/// config file (and what the ghost text completes to), `display` is the
/// annotated form the TAB list shows — an address on its own says nothing
/// about which interface it belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HostOption {
    value: String,
    display: String,
}

/// TAB-completes (and ghost-suggests) the `host` prompt over
/// [`host_completion_options`]'s candidates: [`HOST_ALL`], its `*` alias,
/// and every address this machine's network interfaces actually have.
/// Matches the whole typed line case-insensitively, like `OptionCompleter`
/// — but, unlike it, also renders a real `hint()`, so an empty line
/// previews `all` in grey and pressing Enter takes it.
struct HostCompleter {
    options: Vec<HostOption>,
}

impl HostCompleter {
    /// The first candidate whose value starts with everything typed so far,
    /// shared by `complete`'s single-candidate case and `hint`.
    fn matches<'a>(&'a self, prefix: &str) -> impl Iterator<Item = &'a HostOption> + 'a {
        let prefix = prefix.to_lowercase();
        self.options
            .iter()
            .filter(move |option| option.value.to_lowercase().starts_with(&prefix))
    }
}

impl Completer for HostCompleter {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &RlContext<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let matches = self
            .matches(&line[..pos])
            .map(|option| Pair {
                display: option.display.clone(),
                replacement: option.value.clone(),
            })
            .collect();
        Ok((0, matches))
    }
}

impl Hinter for HostCompleter {
    type Hint = String;

    fn hint(&self, line: &str, pos: usize, _ctx: &RlContext<'_>) -> Option<String> {
        // Same "only at the end of the line" rule `orangu-coordinator`'s own
        // hinting helpers use: a preview of what comes after the cursor is
        // meaningless while editing earlier in the line.
        if pos < line.len() {
            return None;
        }
        let candidate = self.matches(line).next()?;
        candidate
            .value
            .get(line.len()..)
            .filter(|suffix| !suffix.is_empty())
            .map(str::to_string)
    }
}

impl Highlighter for HostCompleter {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("{GHOST_TEXT}{hint}{ANSI_RESET}"))
    }
}
impl Validator for HostCompleter {}
impl Helper for HostCompleter {}

/// This machine's interfaces as `(name, address)` pairs, or nothing at all
/// if the platform won't say — the `host` prompt only *assists* typing, so a
/// failed enumeration costs the address candidates and nothing else
/// ([`HOST_ALL`] and its alias are added by [`host_completion_options`]
/// regardless). IPv6 link-local (`fe80::`) addresses are already filtered
/// out by `if_addrs` itself (its `link-local` feature, left off): they can't
/// be bound without a scope id, so they'd only be noise here.
fn local_interfaces() -> Vec<(String, IpAddr)> {
    if_addrs::get_if_addrs()
        .unwrap_or_default()
        .into_iter()
        .map(|interface| (interface.name.clone(), interface.ip()))
        .collect()
}

/// Orders the `host` prompt's candidates: [`HOST_ALL`] first — it's the
/// default, so it's also what ghosts on an empty line — then its `*` alias,
/// then every routable interface address (IPv4 before IPv6, since that's
/// what a `host = ` line almost always holds), and finally the loopback
/// addresses, which are the *narrowest* choice and so the least likely one
/// to be after at a prompt whose whole point is picking what to expose.
/// Duplicates collapse (an interface may report the same address more than
/// once, and a second interface may repeat the first's) keeping the earliest
/// occurrence, so the list stays as short as what the machine really offers.
///
/// Split out from [`prompt_host`] so the ordering is unit-testable without a
/// live rustyline session or a machine with any particular interfaces.
fn host_completion_options(interfaces: &[(String, IpAddr)]) -> Vec<HostOption> {
    let mut addresses: Vec<&(String, IpAddr)> = interfaces.iter().collect();
    addresses
        .sort_by_key(|(name, ip)| (ip.is_loopback(), ip.is_ipv6(), name.clone(), ip.to_string()));

    let mut options = vec![
        HostOption {
            value: HOST_ALL.to_string(),
            display: format!("{HOST_ALL} (every network interface)"),
        },
        HostOption {
            value: HOST_ALL_ALIAS.to_string(),
            display: format!("{HOST_ALL_ALIAS} (alias for {HOST_ALL})"),
        },
    ];
    for (name, ip) in addresses {
        let value = ip.to_string();
        if options.iter().any(|option| option.value == value) {
            continue;
        }
        options.push(HostOption {
            display: format!("{value} ({name})"),
            value,
        });
    }
    options
}

/// Prompts for `host`, ghost-texting/TAB-completing over
/// [`host_completion_options`]. Anything typed is accepted as-is — a
/// hostname the machine resolves, or an address on an interface that only
/// exists once this config is deployed elsewhere, are both legitimate, and
/// `bind` reports the ones that aren't at startup.
fn prompt_host(default: &str) -> Result<String> {
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<HostCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(HostCompleter {
        options: host_completion_options(&local_interfaces()),
    }));

    let value = match editor.readline(&format!("host [{default}]: ")) {
        Ok(line) => line.trim().to_string(),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            return Err(anyhow!("aborted: reached end of input"));
        }
        Err(err) => return Err(err.into()),
    };
    Ok(if value.is_empty() {
        default.to_string()
    } else {
        value
    })
}

/// The `[orangu-server]` keys a picture generator reads, as the wizard
/// collected them — `None` where Enter took the default, so [`render`]
/// (`ImageKeys::render`) can leave that line out of the file.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ImageKeys {
    /// `text_encoder`: the `qwen2vl` GGUF, when not the one found under
    /// `models`.
    pub text_encoder: Option<String>,
    /// `vision`: the projector, or `none`, when not the one found beside the
    /// text encoder.
    pub vision: Option<String>,
    /// `vae`: the `.safetensors`, when not the one found under `models`.
    pub vae: Option<String>,
    /// `image_lora`: `none`, or an adapter named instead of the one found
    /// under `models` (`auto`, the default, is left out).
    pub image_lora: Option<String>,
    /// `image_lora_merge`, when `no` (the default folds the adapter in).
    pub image_lora_merge: Option<bool>,
    /// `vae_precision`, when `f32` (the default is `int8`).
    pub vae_precision: Option<String>,
    /// `image_weights`, when not `auto`.
    pub image_weights: Option<String>,
    /// `image_cache`, when not `easy`.
    pub image_cache: Option<String>,
    /// `image_size`, as typed (`WIDTHxHEIGHT` or one side).
    pub size: Option<String>,
    pub steps: Option<usize>,
    pub cfg_scale: Option<f32>,
    pub negative_prompt: Option<String>,
    pub strength: Option<f32>,
    /// `image_seed`, when one was given (Enter draws a new one each time).
    pub seed: Option<u64>,
    /// `image_format`, when not `png`.
    pub format: Option<String>,
    /// `image_reference_size`, when not `source`.
    pub reference_size: Option<String>,
}

impl ImageKeys {
    /// The lines for the config file — one per key that was answered with
    /// something other than its default, in the order the wizard asked
    /// them; nothing at all when every prompt was Enter.
    pub fn render(&self) -> String {
        let mut out = String::new();
        if let Some(path) = &self.text_encoder {
            out.push_str(&format!("text_encoder = {path}\n"));
        }
        if let Some(path) = &self.vision {
            out.push_str(&format!("vision = {path}\n"));
        }
        if let Some(path) = &self.vae {
            out.push_str(&format!("vae = {path}\n"));
        }
        if let Some(spec) = &self.image_lora {
            out.push_str(&format!("image_lora = {spec}\n"));
        }
        if let Some(merge) = self.image_lora_merge {
            out.push_str(&format!(
                "image_lora_merge = {}\n",
                if merge { "yes" } else { "no" }
            ));
        }
        if let Some(precision) = &self.vae_precision {
            out.push_str(&format!("vae_precision = {precision}\n"));
        }
        if let Some(weights) = &self.image_weights {
            out.push_str(&format!("image_weights = {weights}\n"));
        }
        if let Some(cache) = &self.image_cache {
            out.push_str(&format!("image_cache = {cache}\n"));
        }
        if let Some(size) = &self.size {
            out.push_str(&format!("image_size = {size}\n"));
        }
        if let Some(steps) = self.steps {
            out.push_str(&format!("image_steps = {steps}\n"));
        }
        if let Some(cfg_scale) = self.cfg_scale {
            out.push_str(&format!("image_cfg_scale = {cfg_scale}\n"));
        }
        if let Some(prompt) = &self.negative_prompt {
            out.push_str(&format!("image_negative_prompt = {prompt}\n"));
        }
        if let Some(strength) = self.strength {
            out.push_str(&format!("image_strength = {strength}\n"));
        }
        if let Some(seed) = self.seed {
            out.push_str(&format!("image_seed = {seed}\n"));
        }
        if let Some(format) = &self.format {
            out.push_str(&format!("image_format = {format}\n"));
        }
        if let Some(size) = &self.reference_size {
            out.push_str(&format!("image_reference_size = {size}\n"));
        }
        out
    }
}

/// The `[orangu-server]` keys a video model's pipeline reads, as the wizard
/// collected them: `None` wherever the answer was the default, so
/// [`VideoKeys::render`] leaves that line out.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct VideoKeys {
    /// `text_encoder`: LTX's Gemma 4 GGUF, when not the one found under
    /// `models`.
    pub text_encoder: Option<String>,
    /// `vae`, `audio_vae`, `upscaler`: the `.safetensors` files, or `none`
    /// for the two that may be left out, when not the ones found.
    pub vae: Option<String>,
    pub audio_vae: Option<String>,
    pub upscaler: Option<String>,
    /// `video_size`, as typed.
    pub size: Option<String>,
    pub seconds: Option<f64>,
    pub fps: Option<u32>,
    pub audio: Option<bool>,
    pub two_stage: Option<bool>,
    pub quality: Option<usize>,
}

impl VideoKeys {
    /// One line per key answered with something other than its default.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let yes_no = |b: bool| if b { "yes" } else { "no" };
        for (key, value) in [
            ("text_encoder", &self.text_encoder),
            ("vae", &self.vae),
            ("audio_vae", &self.audio_vae),
            ("upscaler", &self.upscaler),
            ("video_size", &self.size),
        ] {
            if let Some(value) = value {
                out.push_str(&format!("{key} = {value}\n"));
            }
        }
        if let Some(seconds) = self.seconds {
            out.push_str(&format!("video_seconds = {seconds}\n"));
        }
        if let Some(fps) = self.fps {
            out.push_str(&format!("video_fps = {fps}\n"));
        }
        if let Some(audio) = self.audio {
            out.push_str(&format!("video_audio = {}\n", yes_no(audio)));
        }
        if let Some(two) = self.two_stage {
            out.push_str(&format!("video_two_stage = {}\n", yes_no(two)));
        }
        if let Some(quality) = self.quality {
            out.push_str(&format!("video_quality = {quality}\n"));
        }
        out
    }
}

/// Asks for every `[orangu-server]` key the video pipeline reads, each
/// defaulting to what the server does without it
/// (`engine::video::VideoDefaults`, and the companions found under
/// `models` by their contents). A value that would not load is re-asked.
fn prompt_video_keys() -> Result<VideoKeys> {
    let d = crate::engine::video::VideoDefaults::default();
    let optional = |value: String| (!value.trim().is_empty()).then(|| value.trim().to_string());
    let text_encoder = optional(prompt_line(
        "text_encoder (blank = LTX's Gemma 4 GGUF found under models)",
        "",
    )?);
    let vae = optional(prompt_line(
        "vae (blank = the LTX video VAE found under models)",
        "",
    )?);
    let audio_vae = optional(prompt_line(
        "audio_vae (blank = the one found under models; none = silent clips)",
        "",
    )?);
    let upscaler = optional(prompt_line(
        "upscaler (blank = the one found under models; none = one stage)",
        "",
    )?);
    let default_size = format!("{}x{}", d.width, d.height);
    let size = loop {
        let value = prompt_line("video_size", &default_size)?;
        if crate::config::parse_video_size(&value).is_some() {
            break (value != default_size).then_some(value);
        }
        println!("Please give WIDTHxHEIGHT, both multiples of 32 (64 for the two-stage recipe).");
    };
    let default_seconds = d.frames as f64 / d.fps as f64;
    let seconds = loop {
        let value = prompt_line("video_seconds", &format!("{default_seconds:.2}"))?;
        match value.parse::<f64>() {
            Ok(s) if s > 0.0 && s <= 60.0 => {
                break ((s - default_seconds).abs() > 0.01).then_some(s);
            }
            _ => println!("Please give a number of seconds, more than 0 and at most 60."),
        }
    };
    let fps = loop {
        let value = prompt_line("video_fps", &d.fps.to_string())?;
        match value.parse::<u32>() {
            Ok(f) if (1..=60).contains(&f) => break (f != d.fps).then_some(f),
            _ => println!("Please give whole frames per second, 1 to 60."),
        }
    };
    let audio = prompt_bool("video_audio — the clip's sound", d.audio)?;
    let two_stage = prompt_bool(
        "video_two_stage — the distilled two-stage recipe",
        d.two_stage,
    )?;
    let quality = loop {
        let value = prompt_line(
            "video_quality (AV1 quantizer, 0 best to 255)",
            &d.quality.to_string(),
        )?;
        match value.parse::<usize>() {
            Ok(q) if q <= 255 => break (q != d.quality).then_some(q),
            _ => println!("Please give a number from 0 to 255."),
        }
    };
    Ok(VideoKeys {
        text_encoder,
        vae,
        audio_vae,
        upscaler,
        size,
        seconds,
        fps,
        audio: (audio != d.audio).then_some(audio),
        two_stage: (two_stage != d.two_stage).then_some(two_stage),
        quality,
    })
}

/// Asks for every `[orangu-server]` key the picture pipeline reads, each
/// defaulting to what the server uses when the key is absent
/// (`engine::image::ImageDefaults`, and auto-detection under `models` for
/// the two companion files). A value that would not load is re-asked, with
/// the same wording the config loader would have rejected it with.
///
/// A Qwen-Image 2.1 or FLUX.2 [klein] model (`variant`) has its own
/// encoder, no adapter to ask about, and its own release steps and guidance
/// to offer.
fn prompt_image_keys(
    models_dir: &Path,
    variant: crate::engine::image::Variant,
    turbo: bool,
) -> Result<ImageKeys> {
    use crate::engine::image::Variant;
    let defaults = crate::engine::image::ImageDefaults::default();
    let (encoder_arch, _) = variant.text_encoder();
    let text_encoder = prompt_line(
        &format!("text_encoder (blank = the {encoder_arch} GGUF found under models)"),
        "",
    )?;
    // Only Qwen-Image 2.1 reads attached pictures through a projector.
    let vision = if variant == Variant::QwenImage21 {
        prompt_line(
            "vision (blank = the mmproj found beside the text encoder; none = draw over attached pictures)",
            "",
        )?
    } else {
        String::new()
    };
    let vae = prompt_line("vae (blank = the .safetensors VAE found under models)", "")?;
    // `auto` is the Lightning adapter under `models` — fetched with the
    // model, and what the server serves when the key is absent — so the
    // prompt says which file that is, or that there is none to find.
    // Qwen-Image 2.1 has none: nothing to ask.
    let found = match variant {
        Variant::QwenImage => orangu::model_spec::find_qwen_image_lightning(models_dir),
        Variant::QwenImage21
        | Variant::Flux2Klein
        | Variant::MossImage
        | Variant::MiniMaxH3Image => None,
    };
    let image_lora = if variant != Variant::QwenImage {
        "auto".to_string()
    } else {
        prompt_line(
            &match &found {
                Some(path) => format!(
                    "image_lora (auto = {}; none = the base model, 50 guided steps)",
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .unwrap_or("the adapter")
                ),
                None => "image_lora (auto = the Lightning adapter under models — none there yet, \
                     `orangu-server download` of the model fetches it; none = the base model)"
                    .to_string(),
            },
            "auto",
        )?
    };
    let image_lora = if image_lora == "auto" {
        String::new()
    } else {
        image_lora
    };
    let adapter_name = if image_lora.is_empty() {
        found
            .as_deref()
            .and_then(|path| path.file_name())
            .and_then(|name| name.to_str())
            .map(str::to_string)
    } else if image_lora == "none" {
        None
    } else {
        Some(image_lora.clone())
    };
    // The merge question only means something once there is an adapter.
    let image_lora_merge = if adapter_name.is_none() {
        true
    } else {
        prompt_bool(
            "image_lora_merge (fold the adapter into the weights at startup)",
            true,
        )?
    };
    let vae_precision = prompt_checked("vae_precision (int8 or f32)", "int8", |value| {
        crate::engine::image::vae::VaePrecision::parse(value)
            .map(|_| ())
            .ok_or_else(|| anyhow!("expected int8 or f32"))
    })?;
    let image_weights = if variant == Variant::QwenImage21 {
        prompt_choice("image_weights", "auto", &["auto", "int8", "file"])?
    } else {
        "auto".to_string()
    };
    let image_cache = prompt_checked(
        "image_cache (easy, easy:<threshold> or off)",
        "easy",
        |value| crate::engine::image::stepcache::ImageCache::parse(value).map(|_| ()),
    )?;
    let default_size = format!("{}x{}", defaults.width, defaults.height);
    let size = prompt_checked("image_size", &default_size, |value| {
        crate::config::parse_image_size(value)
            .map(|_| ())
            .ok_or_else(|| {
                anyhow!(
                    "expected WIDTHxHEIGHT or one side, each from {} to {}",
                    crate::config::MIN_IMAGE_SIDE,
                    crate::config::MAX_IMAGE_SIDE
                )
            })
    })?;
    // A step-distilled adapter is made for a step count and no guidance,
    // and says the count in its file name (`…-8steps-…`): the server takes
    // those under it when the keys are absent, and the prompts offer the
    // same, so Enter is what the server would do anyway and writes nothing.
    let (suggested_steps, suggested_cfg) = match adapter_name
        .as_deref()
        .and_then(orangu::model_spec::lightning_steps)
    {
        Some(steps) => (steps, 1.0),
        None if turbo => variant.turbo_steps_and_cfg(),
        None => variant.release_steps_and_cfg(),
    };
    let steps = prompt_checked(
        "image_steps",
        &suggested_steps.to_string(),
        |value| match value.parse::<usize>() {
            Ok(steps) if steps > 0 => Ok(()),
            _ => Err(anyhow!("expected a positive whole number")),
        },
    )?;
    let cfg_scale =
        prompt_checked(
            "image_cfg_scale",
            &suggested_cfg.to_string(),
            |value| match value.parse::<f32>() {
                Ok(scale) if scale.is_finite() && scale >= 0.0 => Ok(()),
                _ => Err(anyhow!("expected a number of 0 or more")),
            },
        )?;
    // The default is a single blank, which a prompt can neither show nor
    // distinguish from Enter — so the prompt shows nothing, and only a
    // real negative prompt is written.
    let negative_prompt = prompt_line("image_negative_prompt", "")?;
    let strength =
        prompt_checked(
            "image_strength",
            &defaults.strength.to_string(),
            |value| match value.parse::<f32>() {
                Ok(strength) if (0.0..=1.0).contains(&strength) => Ok(()),
                _ => Err(anyhow!("expected a number between 0 and 1")),
            },
        )?;
    // Empty (the default) draws a new seed per picture, which is what the
    // server does without the key; a seed written here makes every picture
    // reproducible until it is changed.
    let seed = prompt_checked("image_seed", "", |value| {
        if value.is_empty() || value.parse::<u64>().is_ok() {
            Ok(())
        } else {
            Err(anyhow!("expected a whole number from 0 to {}", u64::MAX))
        }
    })?;
    let format = prompt_checked(
        "image_format (png, jpeg, gif, webp or svg)",
        defaults.format.name(),
        |value| {
            crate::engine::image::ImageFormat::parse(value)
                .map(|_| ())
                .ok_or_else(|| anyhow!("expected png, jpeg, gif, webp or svg"))
        },
    )?;
    let reference_size = prompt_checked(
        "image_reference_size (source, output or WIDTHxHEIGHT)",
        "source",
        |value| {
            crate::engine::image::ReferenceCap::parse(value)
                .map(|_| ())
                .ok_or_else(|| anyhow!("expected source, output or WIDTHxHEIGHT"))
        },
    )?;
    Ok(ImageKeys {
        text_encoder: Some(text_encoder).filter(|value| !value.is_empty()),
        vision: Some(vision).filter(|value| !value.is_empty()),
        vae: Some(vae).filter(|value| !value.is_empty()),
        image_weights: Some(image_weights.to_lowercase()).filter(|value| value != "auto"),
        image_cache: Some(image_cache.to_lowercase()).filter(|value| value != "easy"),
        reference_size: Some(reference_size.to_lowercase()).filter(|value| value != "source"),
        image_lora: Some(image_lora).filter(|value| !value.is_empty()),
        image_lora_merge: Some(image_lora_merge).filter(|merge| !merge),
        vae_precision: Some(vae_precision).filter(|value| {
            crate::engine::image::vae::VaePrecision::parse(value)
                != Some(crate::engine::image::vae::VaePrecision::default())
        }),
        size: Some(size).filter(|value| {
            crate::config::parse_image_size(value) != Some((defaults.width, defaults.height))
        }),
        steps: Some(steps.parse::<usize>().expect("checked"))
            .filter(|steps| *steps != suggested_steps),
        cfg_scale: Some(cfg_scale.parse::<f32>().expect("checked"))
            .filter(|scale| *scale != suggested_cfg),
        negative_prompt: Some(negative_prompt)
            .filter(|prompt| !prompt.is_empty() && prompt != defaults.negative_prompt.trim()),
        strength: Some(strength.parse::<f32>().expect("checked"))
            .filter(|strength| *strength != defaults.strength),
        seed: Some(seed)
            .filter(|seed| !seed.is_empty())
            .map(|seed| seed.parse::<u64>().expect("checked")),
        format: crate::engine::image::ImageFormat::parse(&format)
            .filter(|format| *format != defaults.format)
            .map(|format| format.name().to_string()),
    })
}

/// The `[orangu-server]` keys that decide how requests are served and on
/// what hardware, as answered: each `Some` only when it differs from the
/// loader's default, so the file names only what was chosen.
#[derive(Debug, Default, PartialEq)]
pub struct ServingKeys {
    pub tls_cert: Option<String>,
    pub tls_key: Option<String>,
    pub slots: Option<String>,
    pub queue_limit: Option<String>,
    pub context: Option<String>,
    pub kv_cache: Option<String>,
    pub draft_model: Option<String>,
    pub draft_tokens: Option<String>,
    pub reasoning_effort: Option<String>,
    pub backend: Option<String>,
    pub device: Option<String>,
    pub device_split: Option<String>,
    pub threads: Option<String>,
    pub prefill_backend: Option<String>,
    pub mlp_unroll: Option<String>,
    pub npu_cache_gb: Option<String>,
    pub npu_precompile: Option<String>,
}

impl ServingKeys {
    /// The lines for the config file, in the order the wizard asks them.
    pub fn render(&self) -> String {
        [
            ("tls_cert", &self.tls_cert),
            ("tls_key", &self.tls_key),
            ("slots", &self.slots),
            ("queue_limit", &self.queue_limit),
            ("context", &self.context),
            ("kv_cache", &self.kv_cache),
            ("draft_model", &self.draft_model),
            ("draft_tokens", &self.draft_tokens),
            ("reasoning_effort", &self.reasoning_effort),
            ("backend", &self.backend),
            ("device", &self.device),
            ("device_split", &self.device_split),
            ("threads", &self.threads),
            ("prefill_backend", &self.prefill_backend),
            ("mlp_unroll", &self.mlp_unroll),
            ("npu_cache_gb", &self.npu_cache_gb),
            ("npu_precompile", &self.npu_precompile),
        ]
        .into_iter()
        .filter_map(|(key, value)| value.as_ref().map(|value| format!("{key} = {value}\n")))
        .collect()
    }
}

/// Backends `[orangu-server].backend` accepts.
const BACKENDS: &[&str] = &[
    "auto", "cpu", "vulkan", "metal", "dx12", "cuda", "opencl", "rocm", "npu",
];
/// `[orangu-server].prefill_backend` values.
const PREFILL_BACKENDS: &[&str] = &["device", "cpu", "auto"];
/// `[orangu-server].mlp_unroll`: `auto` leaves the key out and lets the
/// backend decide per quantized type.
const MLP_UNROLL: &[&str] = &["auto", "yes", "no"];

/// `Some(value)` unless `value` is `default` (or blank, when the default is
/// the key being absent).
fn changed(value: String, default: &str) -> Option<String> {
    Some(value).filter(|value| !value.is_empty() && value != default)
}

/// Asks for the serving and hardware keys, each with the default the loader
/// applies when it is absent. A picture model is asked only the keys that
/// apply to it; its own keys come from [`prompt_image_keys`].
/// `drafter` is the draft model the catalogue pairs with the chosen model,
/// offered as `draft_model`'s default; empty for none.
fn prompt_serving_keys(role: Role, drafter: &str) -> Result<ServingKeys> {
    let text = !role.fixed_by_model();
    let tls_cert = prompt_line("tls_cert (blank = plain HTTP)", "")?;
    let tls_key = if tls_cert.is_empty() {
        String::new()
    } else {
        prompt_required("tls_key")?
    };
    let default_slots = role.default_slots().to_string();
    let slots = prompt_checked("slots", &default_slots, |value| {
        match value.parse::<usize>() {
            Ok(slots) if slots > 0 => Ok(()),
            _ => Err(anyhow!("expected a whole number of 1 or more")),
        }
    })?;
    let default_queue_limit = crate::config::DEFAULT_QUEUE_LIMIT.to_string();
    let queue_limit = prompt_checked(
        "queue_limit (0 = unbounded)",
        &default_queue_limit,
        |value| {
            value
                .parse::<usize>()
                .map(|_| ())
                .map_err(|_| anyhow!("expected a whole number"))
        },
    )?;
    let mut keys = ServingKeys {
        tls_cert: changed(tls_cert, ""),
        tls_key: changed(tls_key, ""),
        slots: changed(slots, &default_slots),
        queue_limit: changed(queue_limit, &default_queue_limit),
        ..ServingKeys::default()
    };
    if text {
        let context = prompt_checked(
            "context (blank = whatever the card has left)",
            "",
            |value| match value.parse::<usize>() {
                _ if value.is_empty() => Ok(()),
                Ok(context) if context > 0 => Ok(()),
                _ => Err(anyhow!("expected a whole number of tokens, 1 or more")),
            },
        )?;
        let kv_tags: Vec<&str> = KvCache::ALL.iter().map(|kv| kv.tag()).collect();
        let kv_cache = prompt_choice("kv_cache", KvCache::default().tag(), &kv_tags)?;
        let draft_model = if drafter.is_empty() {
            prompt_line("draft_model (blank = no speculative decoding)", "")?
        } else {
            let answer = prompt_line("draft_model (none = no speculative decoding)", drafter)?;
            if answer.eq_ignore_ascii_case("none") {
                String::new()
            } else {
                answer
            }
        };
        let default_draft_tokens = DEFAULT_DRAFT_TOKENS.to_string();
        let draft_tokens = if draft_model.is_empty() {
            String::new()
        } else {
            prompt_checked("draft_tokens", &default_draft_tokens, |value| {
                match value.parse::<usize>() {
                    Ok(tokens) if tokens > 0 => Ok(()),
                    _ => Err(anyhow!("expected a whole number of 1 or more")),
                }
            })?
        };
        let reasoning_effort =
            prompt_line("reasoning_effort (blank = the chat template's own)", "")?;
        keys.context = changed(context, "");
        keys.kv_cache = changed(kv_cache, KvCache::default().tag());
        keys.draft_model = changed(draft_model, "");
        keys.draft_tokens = changed(draft_tokens, &default_draft_tokens);
        keys.reasoning_effort = changed(reasoning_effort, "");
    }
    let backend = prompt_choice("backend", "auto", BACKENDS)?;
    let device = prompt_line("device (an index, part of a name, or auto)", "auto")?;
    let device_split = prompt_checked(
        "device_split (off, auto, all, or ratios such as 3,1)",
        "off",
        |value| {
            crate::engine::placement::SplitMode::parse(value)
                .map(|_| ())
                .map_err(|err| anyhow!("{err}"))
        },
    )?;
    let threads = prompt_checked(
        "threads (blank = one per logical core)",
        "",
        |value| match value.parse::<usize>() {
            _ if value.is_empty() => Ok(()),
            Ok(threads) if threads > 0 => Ok(()),
            _ => Err(anyhow!("expected a whole number of 1 or more")),
        },
    )?;
    keys.backend = changed(backend, "auto");
    keys.device = changed(device, "auto");
    keys.device_split = changed(device_split, "off");
    keys.threads = changed(threads, "");
    if text {
        let prefill_backend = prompt_choice("prefill_backend", "device", PREFILL_BACKENDS)?;
        let mlp_unroll = prompt_choice("mlp_unroll", "auto", MLP_UNROLL)?;
        keys.prefill_backend = changed(prefill_backend, "device");
        keys.mlp_unroll = changed(mlp_unroll, "auto");
    }
    let default_cache_gb = format!("{:.1}", default_npu_cache_gb());
    let npu_cache_gb = prompt_checked(
        "npu_cache_gb (GiB)",
        &default_cache_gb,
        |value| match value.parse::<f64>() {
            Ok(gb) if gb >= 0.0 => Ok(()),
            _ => Err(anyhow!("expected a number of GiB, 0 or more")),
        },
    )?;
    let npu_precompile = prompt_bool("npu_precompile", default_npu_precompile())?;
    keys.npu_cache_gb = changed(npu_cache_gb, &default_cache_gb);
    keys.npu_precompile = (npu_precompile != default_npu_precompile())
        .then(|| if npu_precompile { "yes" } else { "no" }.to_string());
    Ok(keys)
}

/// Asks for one of `options` (case-insensitively), ghosting `default` on the
/// empty line and TAB-completing the rest; anything else re-asks.
fn prompt_choice(label: &str, default: &str, options: &[&str]) -> Result<String> {
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<OptionCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(OptionCompleter {
        options: options.iter().map(|option| option.to_string()).collect(),
        default: Some(default.to_string()),
    }));
    loop {
        let value = match editor.readline(&format!("{label} [{default}]: ")) {
            Ok(line) => line.trim().to_lowercase(),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                return Err(anyhow!("aborted: reached end of input"));
            }
            Err(err) => return Err(err.into()),
        };
        if value.is_empty() {
            return Ok(default.to_string());
        }
        if options.contains(&value.as_str()) {
            return Ok(value);
        }
        println!("'{value}' is not one of: {}.", options.join(", "));
    }
}

/// Asks until a non-empty value is entered.
fn prompt_required(label: &str) -> Result<String> {
    loop {
        let value = prompt_line(label, "")?;
        if !value.is_empty() {
            return Ok(value);
        }
        println!("{label} is required.");
    }
}

/// [`prompt_line`] that keeps asking until `check` accepts the answer —
/// for the keys the config loader would refuse at startup, where a wizard
/// that wrote them anyway would only move the error to a worse time.
fn prompt_checked(
    label: &str,
    default: &str,
    check: impl Fn(&str) -> Result<()>,
) -> Result<String> {
    loop {
        let value = prompt_line(label, default)?;
        match check(&value) {
            Ok(()) => return Ok(value),
            Err(err) => println!("invalid {label} '{value}': {err}"),
        }
    }
}

/// The channel `--init` offers: any name works, as long as every node of
/// a tree has the same.
const DEFAULT_CHANNEL: &str = "orangu";

/// The `[workers]` answers.
struct WorkersAnswers {
    host: String,
    port: String,
    name: String,
    secret: Option<String>,
    activations: ActivationFormat,
}

impl WorkersAnswers {
    /// The section as `--init` writes it: `name` when there is one, and
    /// `secret` and `activations` only when they are not the defaults.
    fn render(&self) -> String {
        let mut section = format!(
            "\n[{WORKERS_SECTION}]\nhost = {}\nport = {}\n",
            self.host,
            self.port.trim()
        );
        if !self.name.is_empty() {
            section.push_str(&format!("name = {}\n", self.name));
        }
        if let Some(secret) = &self.secret {
            section.push_str(&format!("secret = {secret}\n"));
        }
        if self.activations != ActivationFormat::default() {
            section.push_str(&format!("activations = {}\n", self.activations.label()));
        }
        section
    }
}

/// Asks who may use the console, which matters once `host` puts it where
/// other machines reach it: then it takes a password, or an explicit answer
/// that it needs none. `has_api_key`: whether the API's key, which the
/// console takes when it has no password of its own, already answers that.
fn prompt_web_access(host: &str, has_api_key: bool) -> Result<WebAccess> {
    let mut access = WebAccess::default();
    if prompt_bool("Sign in with Keycloak", false)? {
        access.keycloak = Some(prompt_keycloak()?);
        access.password = Some(prompt_line(
            "password (blank = Keycloak only; one still works when Keycloak is down)",
            "",
        )?);
    } else if !is_public_host(host) {
        let label = match has_api_key {
            true => "password (blank = the api_key)",
            false => "password (blank = none, only this machine can connect)",
        };
        access.password = Some(prompt_line(label, "")?);
    } else if has_api_key {
        access.password = Some(prompt_line("password (blank = the api_key)", "")?);
    } else {
        match prompt_choice(
            "password (generate, type or none; the console is reachable off this machine)",
            "generate",
            &["generate", "type", "none"],
        )?
        .as_str()
        {
            "type" => access.password = Some(prompt_required("password")?),
            "none" => access.allow_open = true,
            _ => {
                let password = new_secret();
                println!("password: {password}");
                access.password = Some(password);
            }
        }
    }
    access.password = access
        .password
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty());
    access.allowed_hosts = prompt_allowed_hosts(WEB_SECTION)?;
    Ok(access)
}

/// Asks for the `[keycloak]` keys until they are ones the loader accepts.
fn prompt_keycloak() -> Result<KeycloakConfiguration> {
    loop {
        let mut answers = std::collections::HashMap::new();
        for (key, label) in [
            ("url", "url (Keycloak's address, https://…)"),
            ("realm", "realm"),
            ("client_id", "client_id"),
        ] {
            answers.insert(key.to_string(), prompt_required(label)?);
        }
        for (key, label) in [
            ("client_secret", "client_secret (blank = a public client)"),
            ("role", "role (needed to sign in; blank = the whole realm)"),
            (
                "admin_role",
                "admin_role (needed to change models and settings; blank = nobody)",
            ),
            (
                "console_url",
                "console_url (the console's address behind a proxy; blank = as requested)",
            ),
        ] {
            answers.insert(key.to_string(), prompt_line(label, "")?);
        }
        let secret = answers["client_secret"].clone();
        match KeycloakConfiguration::parse(&answers) {
            // Not the environment's, which is not to be written down.
            Ok(keycloak) => {
                return Ok(KeycloakConfiguration {
                    client_secret: Some(secret).filter(|s| !s.is_empty()),
                    ..keycloak
                });
            }
            Err(error) => println!("{error}"),
        }
    }
}

fn render_keycloak(keycloak: &KeycloakConfiguration) -> String {
    let mut section = format!(
        "\n[{KEYCLOAK_SECTION}]\nurl = {}\nrealm = {}\nclient_id = {}\n",
        keycloak.url, keycloak.realm, keycloak.client_id
    );
    for (key, value) in [
        ("client_secret", &keycloak.client_secret),
        ("role", &keycloak.role),
        ("admin_role", &keycloak.admin_role),
        ("console_url", &keycloak.console_url),
    ] {
        if let Some(value) = value {
            section.push_str(&format!("{key} = {value}\n"));
        }
    }
    section
}

/// Asks which names, besides addresses and this machine's own, `section`'s
/// port answers to, until they are ones the loader accepts. A proxy in front
/// of a loopback port needs its name here too, so `host` does not matter.
fn prompt_allowed_hosts(section: &str) -> Result<Vec<String>> {
    loop {
        let names = prompt_line(
            "allowed_hosts (other names it is reached by, comma-separated)",
            "",
        )?;
        match crate::config::parse_allowed_hosts(section, &names) {
            Ok(names) => return Ok(names),
            Err(error) => println!("{error}"),
        }
    }
}

/// The `allowed_hosts` line; none for no names.
fn render_allowed_hosts(names: &[String]) -> String {
    if names.is_empty() {
        String::new()
    } else {
        format!("allowed_hosts = {}\n", names.join(", "))
    }
}

/// The `[web]` lines `access` comes to; none for the defaults.
fn render_web_access(access: &WebAccess) -> String {
    let mut lines = String::new();
    if let Some(password) = &access.password {
        lines.push_str(&format!("password = {password}\n"));
    }
    if access.allow_open {
        lines.push_str("allow_open = yes\n");
    }
    lines.push_str(&render_allowed_hosts(&access.allowed_hosts));
    lines
}

/// A random `[workers].secret` or console password: 128 bits as hex.
fn new_secret() -> String {
    let bits: [u8; 16] = rand::random();
    bits.iter().map(|b| format!("{b:02x}")).collect()
}

/// Prompts for a plain value (no filesystem completion), reusing `default`
/// on an empty entry.
fn prompt_line(label: &str, default: &str) -> Result<String> {
    let mut editor: Editor<(), DefaultHistory> = Editor::new()?;
    let value = match editor.readline(&format!("{label} [{default}]: ")) {
        Ok(line) => line.trim().to_string(),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            return Err(anyhow!("aborted: reached end of input"));
        }
        Err(err) => return Err(err.into()),
    };
    Ok(if value.is_empty() {
        default.to_string()
    } else {
        value
    })
}

/// A yes/no prompt whose default is `default` — shown as `[Y/n]` or
/// `[y/N]` so which way Enter goes is visible, the same convention
/// `delete`/`refresh`'s own confirmations use.
fn prompt_bool(label: &str, default: bool) -> Result<bool> {
    let hint = if default { "Y/n" } else { "y/N" };
    let mut editor: Editor<(), DefaultHistory> = Editor::new()?;
    loop {
        let value = match editor.readline(&format!("{label} [{hint}]: ")) {
            Ok(line) => line.trim().to_lowercase(),
            Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
                return Err(anyhow!("aborted: reached end of input"));
            }
            Err(err) => return Err(err.into()),
        };
        match value.as_str() {
            "" => return Ok(default),
            "y" | "yes" => return Ok(true),
            "n" | "no" => return Ok(false),
            _ => println!("Please answer yes or no."),
        }
    }
}

fn prompt_bool_yes_default(label: &str) -> Result<bool> {
    let mut editor: Editor<(), DefaultHistory> = Editor::new()?;
    let value = match editor.readline(&format!("{label} [Y/n]: ")) {
        Ok(line) => line.trim().to_lowercase(),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            return Err(anyhow!("aborted: reached end of input"));
        }
        Err(err) => return Err(err.into()),
    };
    Ok(value.is_empty() || value == "y" || value == "yes")
}

#[cfg(test)]
mod tests {
    /// The `api_key` prompt warns exactly when the address it just wrote
    /// makes the server reachable off this machine.
    #[test]
    fn the_key_prompt_warns_only_for_an_address_reachable_off_this_machine() {
        for public in [
            "all",
            "0.0.0.0",
            "::",
            "192.168.1.10",
            "10.0.0.1",
            "nonsense",
        ] {
            assert!(is_public_host(public), "{public:?} should warn");
        }
        for private in ["127.0.0.1", "::1", "  127.0.0.1  ", "localhost"] {
            assert!(!is_public_host(private), "{private:?} should not warn");
        }
    }

    use super::*;

    /// What the wizard writes about console access is what the loader reads
    /// back, and a console left at its defaults writes nothing.
    #[test]
    fn the_console_access_lines_round_trip() {
        assert_eq!(render_web_access(&WebAccess::default()), "");
        let access = WebAccess {
            password: Some("open sesame".to_string()),
            allow_open: true,
            allowed_hosts: vec!["a.example.com".to_string(), "box".to_string()],
            keycloak: None,
        };
        let sections = orangu::config::parse_ini_sections(&format!(
            "[{WEB_SECTION}]\n{}",
            render_web_access(&access)
        ))
        .unwrap();
        assert_eq!(sections[WEB_SECTION]["password"], "open sesame");
        assert_eq!(sections[WEB_SECTION]["allow_open"], "yes");
        assert_eq!(
            crate::config::parse_allowed_hosts(
                WEB_SECTION,
                &sections[WEB_SECTION]["allowed_hosts"]
            )
            .unwrap(),
            access.allowed_hosts
        );
    }

    #[test]
    fn the_keycloak_section_round_trips() {
        let mut keycloak = KeycloakConfiguration {
            url: "https://sso.example.com".to_string(),
            realm: "orangu".to_string(),
            client_id: "console".to_string(),
            client_secret: None,
            role: Some("user".to_string()),
            admin_role: Some("boss".to_string()),
            console_url: Some("https://console.example.com".to_string()),
        };
        for role in [Some("user".to_string()), None] {
            keycloak.role = role;
            let sections = orangu::config::parse_ini_sections(&render_keycloak(&keycloak)).unwrap();
            assert_eq!(
                KeycloakConfiguration::parse(&sections[KEYCLOAK_SECTION]).unwrap(),
                keycloak
            );
        }
    }

    use orangu::model_spec::ModelGroup;

    fn group(label: &str) -> ModelGroup {
        ModelGroup {
            label: label.to_string(),
            size_bytes: 0,
            quantization: None,
            errors: Vec::new(),
            representative_path: PathBuf::new(),
            paths: Vec::new(),
            hf_repo: None,
            local_commit: None,
        }
    }

    /// The exact claim `model_completion_options`'s own doc comment makes:
    /// `["1", "<first label>", "2", "<second label>", ...]` — matching
    /// `orangu-server list`'s NR column (1-based position in `group_models`'s
    /// already-sorted-by-label output) paired with its MODEL column, the
    /// same pairing order `orangu-server -s`'s own bash/zsh/fish completion
    /// scripts use for `show`/`download`'s argument.
    #[test]
    fn pairs_each_nr_with_its_label_in_group_models_order() {
        let groups = vec![
            group("Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M"),
            group("bartowski/gemma-4-12B-it-GGUF:Q4_K_M"),
            group("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"),
        ];
        assert_eq!(
            model_completion_options(&groups),
            vec![
                "1".to_string(),
                "Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M".to_string(),
                "2".to_string(),
                "bartowski/gemma-4-12B-it-GGUF:Q4_K_M".to_string(),
                "3".to_string(),
                "unsloth/gemma-4-E2B-it-GGUF:Q4_K_M".to_string(),
            ]
        );
    }

    /// A real hub-cache group, whose `MODEL` column is the bare repo and
    /// whose quantization is a column of its own.
    fn hub_group(repo: &str, quant: &str) -> ModelGroup {
        ModelGroup {
            label: repo.to_string(),
            size_bytes: 0,
            quantization: Some(quant.to_string()),
            errors: Vec::new(),
            representative_path: PathBuf::new(),
            paths: Vec::new(),
            hf_repo: Some(repo.to_string()),
            local_commit: None,
        }
    }

    /// A repo with several quantizations on disk prints the same bare
    /// `MODEL` on every one of their rows. Offering *that* would list one
    /// name once per quantization — and write a `model =` value resolving to
    /// whichever came first rather than the one picked. Each row is offered
    /// as `MODEL:QUANT` instead, which names it exactly.
    #[test]
    fn each_quantization_is_offered_as_its_own_qualified_label() {
        let repo = "unsloth/gemma-4-E2B-it-GGUF";
        let groups = vec![
            hub_group(repo, "Q4_K_M"),
            hub_group(repo, "Q6_K"),
            hub_group(repo, "Q8_0"),
        ];

        assert_eq!(
            model_completion_options(&groups),
            vec![
                "1".to_string(),
                format!("{repo}:Q4_K_M"),
                "2".to_string(),
                format!("{repo}:Q6_K"),
                "3".to_string(),
                format!("{repo}:Q8_0"),
            ]
        );
        // And nothing is offered twice.
        assert_eq!(
            model_hint_options(&groups),
            vec![
                format!("{repo}:Q4_K_M"),
                format!("{repo}:Q6_K"),
                format!("{repo}:Q8_0"),
            ]
        );
    }

    /// `<repo>:<quant>` only resolves for a model that *has* a repo and a
    /// quantization; anything else keeps the plain label, which is the
    /// spelling that does resolve for it.
    #[test]
    fn a_model_with_nothing_to_qualify_keeps_its_plain_label() {
        // A `.gguf` copied in by hand: no hub-cache repo id.
        assert_eq!(qualified_label(&group("my-local-model")), "my-local-model");

        // A hub-cache model whose file says nothing about its scheme.
        let mut no_quant = hub_group("user/model", "Q4_K_M");
        no_quant.quantization = None;
        assert_eq!(qualified_label(&no_quant), "user/model");
    }

    #[test]
    fn empty_groups_give_no_completion_options() {
        assert!(model_completion_options(&[]).is_empty());
        assert!(model_hint_options(&[]).is_empty());
    }

    /// A configuration that already names a model and a role should cost one
    /// Enter each at startup, not a retype — so `nr_of` has to find the row
    /// whatever spelling the config used.
    #[test]
    fn finds_the_row_a_configured_model_names_however_it_is_spelled() {
        let repo = "bartowski/Llama-3.2-3B-Instruct-GGUF";
        let groups = vec![
            hub_group("Qwen/Qwen2.5-0.5B-Instruct-GGUF", "Q4_K_M"),
            hub_group(repo, "IQ3_M"),
            hub_group(repo, "Q4_K_M"),
        ];

        // The `MODEL:QUANT` spelling the prompt itself offers.
        assert_eq!(nr_of(&groups, &format!("{repo}:Q4_K_M")), Some(3));
        assert_eq!(nr_of(&groups, &format!("{repo}:IQ3_M")), Some(2));
        // A bare `MODEL`, which two rows share — first match, exactly as
        // every other bare-label resolution in the codebase.
        assert_eq!(nr_of(&groups, repo), Some(2));
        // An `NR` as written.
        assert_eq!(nr_of(&groups, "1"), Some(1));
    }

    /// Out-of-range numbers and unknown names have no row to point at, and
    /// must say so rather than picking one.
    #[test]
    fn a_configured_model_that_names_no_row_has_no_nr() {
        let groups = vec![hub_group("user/model", "Q4_K_M")];
        assert_eq!(nr_of(&groups, "2"), None);
        assert_eq!(nr_of(&groups, "0"), None);
        assert_eq!(nr_of(&groups, "user/not-installed-yet"), None);
        assert_eq!(nr_of(&[], "1"), None);
    }

    /// Enter on a ghost leaves the prompt line blank — the hint was never
    /// part of the line. The answer has to be written back onto it, one line
    /// up from where `readline` left the cursor, or the startup transcript
    /// never says which model and role this server came up on.
    #[test]
    fn rewrites_the_answered_line_one_line_up() {
        assert_eq!(answer_line("Model: ", "61"), "\x1b[1A\r\x1b[2KModel: 61\n");
        assert_eq!(answer_line("Role: ", "all"), "\x1b[1A\r\x1b[2KRole: all\n");
    }

    fn option_hinter(default: Option<&str>) -> OptionCompleter {
        OptionCompleter {
            options: ["all", "code", "review", "explorer", "embedding"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
            default: default.map(str::to_string),
        }
    }

    /// The pre-selected value is ghosted on an empty line, so what Enter is
    /// about to do is visible before it is pressed.
    #[test]
    fn ghosts_the_pre_selected_option_on_an_empty_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(
            option_hinter(Some("review")).hint("", 0, &ctx).as_deref(),
            Some("review")
        );
        // Nothing pre-selected, nothing ghosted.
        assert_eq!(option_hinter(None).hint("", 0, &ctx), None);
    }

    /// Once something is typed the ghost follows the options, not the
    /// pre-selection — otherwise typing `e` under a `review` default would
    /// preview `review`, which is not what Enter would then do.
    #[test]
    fn typing_ghosts_the_matching_option_not_the_default() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hinter = option_hinter(Some("review"));
        // `explorer` precedes `embedding` in the offered order, so a bare
        // `e` previews the first of the two rather than either at random.
        assert_eq!(hinter.hint("e", 1, &ctx).as_deref(), Some("xplorer"));
        assert_eq!(hinter.hint("emb", 3, &ctx).as_deref(), Some("edding"));
        assert_eq!(hinter.hint("zzz", 3, &ctx), None);
        assert_eq!(hinter.hint("review", 3, &ctx), None, "not at end of line");
    }

    fn dir_hinter() -> DirCompleter {
        DirCompleter {
            inner: FilenameCompleter::new(),
            empty_line: None,
        }
    }

    /// The `models` prompt ghost-suggests the rest of the directory being
    /// typed, from the same completer TAB fills in from — so pointing at a
    /// models directory is a prefix and a keypress, not a full path typed
    /// out.
    #[test]
    fn hints_the_remainder_of_a_directory_being_typed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("models-directory")).unwrap();
        // `MAIN_SEPARATOR`, not a literal `/`: rustyline's own
        // `filename_complete` splits the typed path on that constant alone,
        // so on Windows a `/` is not a separator at all — the whole string
        // reads as one file name in the current directory, nothing matches,
        // and there is no hint to assert about.
        let sep = std::path::MAIN_SEPARATOR;
        let typed = format!("{}{sep}models-dir", dir.path().display());

        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hint = dir_hinter()
            .hint(&typed, typed.len(), &ctx)
            .expect("a real subdirectory prefix should ghost the rest of its name");
        // A directory's completion carries a trailing separator of its own,
        // so this is a prefix check rather than an equality one.
        assert!(
            format!("{typed}{hint}")
                .starts_with(&format!("{}{sep}models-directory", dir.path().display())),
            "hint {hint:?} did not complete {typed:?}"
        );
    }

    /// A `Hinter` with no `Highlighter` behind it produces a hint nobody can
    /// see — which is exactly what the `models` prompt used to do. Assert
    /// the grey is actually applied.
    #[test]
    fn renders_the_directory_hint_in_grey() {
        let rendered = dir_hinter().highlight_hint("ectory");
        assert_eq!(rendered, format!("{GHOST_TEXT}ectory{ANSI_RESET}"));
    }

    /// Same end-of-line rule the other hinters follow: a preview of what
    /// comes *after* the cursor means nothing while editing before it.
    #[test]
    fn does_not_hint_a_directory_before_the_end_of_the_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(dir_hinter().hint("/tmp/x", 2, &ctx), None);
    }

    fn model_hinter() -> ModelCompleter {
        let groups = vec![
            group("Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M"),
            group("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"),
        ];
        ModelCompleter {
            options: model_completion_options(&groups),
            labels: model_hint_options(&groups),
        }
    }

    /// An empty line ghosts the first *model*, not the `1` that
    /// `model_completion_options` puts first — the prompt opens already
    /// previewing something worth pressing Tab for.
    #[test]
    fn hints_the_first_model_on_an_empty_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(
            model_hinter().hint("", 0, &ctx).as_deref(),
            Some("Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M")
        );
    }

    /// Typing a label's prefix ghosts the rest of it, case-insensitively;
    /// an `NR` (which no label starts with) ghosts nothing rather than
    /// something misleading, and TAB still completes it.
    #[test]
    fn hints_the_remainder_of_a_matching_model_label() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hinter = model_hinter();
        assert_eq!(
            hinter.hint("unsloth/", 8, &ctx).as_deref(),
            Some("gemma-4-E2B-it-GGUF:Q4_K_M")
        );
        assert_eq!(
            hinter.hint("qwen/", 5, &ctx).as_deref(),
            Some("Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M")
        );
        assert_eq!(hinter.hint("2", 1, &ctx), None);
        assert_eq!(hinter.hint("bartowski/", 10, &ctx), None);
    }

    /// Both `NR`s and labels still TAB-complete, even though only the labels
    /// are ghosted.
    #[test]
    fn completes_both_an_nr_and_a_label() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let completer = model_hinter();
        let (_, nr) = completer.complete("2", 1, &ctx).unwrap();
        assert_eq!(
            nr.iter().map(|pair| &pair.replacement).collect::<Vec<_>>(),
            vec!["2"]
        );
        let (_, label) = completer.complete("unsl", 4, &ctx).unwrap();
        assert_eq!(
            label
                .iter()
                .map(|pair| &pair.replacement)
                .collect::<Vec<_>>(),
            vec!["unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"]
        );
    }

    /// Editing mid-line suppresses the ghost, same rule as the `host`
    /// prompt's own hinter.
    #[test]
    fn does_not_hint_a_model_before_the_end_of_the_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(model_hinter().hint("unsloth/", 3, &ctx), None);
    }

    /// One installed model is not a choice — both interactive paths take it
    /// instead of prompting for it.
    #[test]
    fn a_single_installed_model_is_selected_without_asking() {
        let groups = vec![group("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M")];
        assert_eq!(
            sole_model(&groups).map(|group| group.label.as_str()),
            Some("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M")
        );
    }

    /// The picture keys land in the file only where something other than
    /// the default was typed — Enter through every prompt writes nothing,
    /// the same rule `role` and the `[web]` booleans follow — and in the
    /// order they were asked.
    #[test]
    fn image_keys_are_written_only_when_they_differ_from_the_defaults() {
        assert_eq!(ImageKeys::default().render(), "");
        let keys = ImageKeys {
            text_encoder: None,
            vae: Some("/srv/vae/qwen_image_vae.safetensors".to_string()),
            image_lora: None,
            image_lora_merge: None,
            vae_precision: Some("f32".to_string()),
            size: Some("512x512".to_string()),
            steps: Some(20),
            cfg_scale: None,
            negative_prompt: Some("blurry".to_string()),
            strength: Some(0.8),
            seed: Some(42),
            format: Some("webp".to_string()),
            vision: Some("none".to_string()),
            image_weights: Some("int8".to_string()),
            image_cache: Some("off".to_string()),
            reference_size: Some("output".to_string()),
        };
        assert_eq!(
            keys.render(),
            "vision = none\nvae = /srv/vae/qwen_image_vae.safetensors\nvae_precision = f32\n\
             image_weights = int8\nimage_cache = off\nimage_size = 512x512\n\
             image_steps = 20\nimage_negative_prompt = blurry\nimage_strength = 0.8\n\
             image_seed = 42\nimage_format = webp\nimage_reference_size = output\n"
        );
        let keys = ImageKeys {
            image_lora: Some("lightx2v/Qwen-Image-2512-Lightning:x-8steps.safetensors".to_string()),
            image_lora_merge: Some(false),
            steps: Some(8),
            cfg_scale: Some(1.0),
            ..ImageKeys::default()
        };
        assert_eq!(
            keys.render(),
            "image_lora = lightx2v/Qwen-Image-2512-Lightning:x-8steps.safetensors\n\
             image_lora_merge = no\nimage_steps = 8\nimage_cfg_scale = 1\n"
        );
    }

    /// Enter through every serving prompt writes nothing.
    #[test]
    fn serving_keys_left_at_their_defaults_write_nothing() {
        assert_eq!(ServingKeys::default().render(), "");
        assert_eq!(changed("auto".to_string(), "auto"), None);
        assert_eq!(changed(String::new(), ""), None);
        assert_eq!(
            changed("vulkan".to_string(), "auto"),
            Some("vulkan".to_string())
        );
    }

    /// The `[workers]` section the wizard writes loads back as entered.
    #[test]
    fn the_workers_section_the_wizard_writes_loads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("orangu-server.conf");
        let models = dir.path().display().to_string();
        let mut answers = WorkersAnswers {
            host: "127.0.0.1".to_string(),
            port: " 9000 ".to_string(),
            name: DEFAULT_CHANNEL.to_string(),
            secret: None,
            activations: ActivationFormat::default(),
        };
        let write = |answers: &WorkersAnswers| {
            std::fs::write(
                &path,
                format!("[orangu-server]\nmodels = {models}\n{}", answers.render()),
            )
            .unwrap();
            crate::config::load_server_configuration(&path, None, false).unwrap()
        };
        let conf = write(&answers);
        let loaded = conf.workers.unwrap();
        assert_eq!(loaded.host, "127.0.0.1");
        assert_eq!(loaded.port, 9000);
        assert_eq!(loaded.name.as_deref(), Some(DEFAULT_CHANNEL));
        assert_eq!(loaded.secret, None);
        assert_eq!(loaded.activations, ActivationFormat::F16);
        assert!(conf.mcp_servers.is_empty());
        assert!(!answers.render().contains("secret"));
        assert!(!answers.render().contains("activations"));

        answers.secret = Some("s3cret".to_string());
        answers.activations = ActivationFormat::Q8_0;
        answers.name = "lab".to_string();
        let loaded = write(&answers).workers.unwrap();
        assert_eq!(loaded.name.as_deref(), Some("lab"));
        assert_eq!(loaded.secret.as_deref(), Some("s3cret"));
        assert_eq!(loaded.activations, ActivationFormat::Q8_0);
    }

    /// The defaults the prompts offer are the ones the loader applies, and
    /// every value they write loads.
    #[test]
    fn serving_keys_the_wizard_writes_load_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("orangu-server.conf");
        let models = dir.path().display().to_string();

        std::fs::write(&path, format!("[orangu-server]\nmodels = {models}\n")).unwrap();
        let defaults = crate::config::load_server_configuration(&path, None, false).unwrap();
        assert_eq!(defaults.slots, Role::default().default_slots());
        assert_eq!(defaults.queue_limit, crate::config::DEFAULT_QUEUE_LIMIT);
        assert_eq!(defaults.context, None);
        assert_eq!(defaults.kv_cache.tag(), KvCache::default().tag());
        assert_eq!(defaults.draft_tokens, DEFAULT_DRAFT_TOKENS);
        assert_eq!(defaults.reasoning_effort, None);
        assert_eq!(defaults.threads, None);
        assert_eq!(defaults.npu_precompile, default_npu_precompile());
        assert_eq!(
            format!("{:.1}", defaults.npu_cache_gb),
            format!("{:.1}", default_npu_cache_gb())
        );

        let keys = ServingKeys {
            slots: Some("2".to_string()),
            queue_limit: Some("8".to_string()),
            context: Some("16384".to_string()),
            kv_cache: Some("q8_0".to_string()),
            draft_model: Some("org/draft".to_string()),
            draft_tokens: Some("6".to_string()),
            reasoning_effort: Some("low".to_string()),
            backend: Some("cpu".to_string()),
            device: Some("1".to_string()),
            device_split: Some("3,1".to_string()),
            threads: Some("4".to_string()),
            prefill_backend: Some("auto".to_string()),
            mlp_unroll: Some("no".to_string()),
            npu_cache_gb: Some("2.5".to_string()),
            npu_precompile: Some("no".to_string()),
            ..ServingKeys::default()
        };
        std::fs::write(
            &path,
            format!("[orangu-server]\nmodels = {models}\n{}", keys.render()),
        )
        .unwrap();
        let loaded = crate::config::load_server_configuration(&path, None, false).unwrap();
        assert_eq!(loaded.slots, 2);
        assert_eq!(loaded.queue_limit, 8);
        assert_eq!(loaded.context, Some(16384));
        assert_eq!(loaded.kv_cache.tag(), "q8_0");
        assert_eq!(loaded.draft_tokens, 6);
        assert_eq!(loaded.threads, Some(4));
        assert_eq!(loaded.mlp_unroll, Some(false));
        assert!(!loaded.npu_precompile);

        for backend in BACKENDS {
            std::fs::write(
                &path,
                format!("[orangu-server]\nmodels = {models}\nbackend = {backend}\n"),
            )
            .unwrap();
            crate::config::load_server_configuration(&path, None, false).unwrap();
        }
        for prefill in PREFILL_BACKENDS {
            std::fs::write(
                &path,
                format!("[orangu-server]\nmodels = {models}\nprefill_backend = {prefill}\n"),
            )
            .unwrap();
            crate::config::load_server_configuration(&path, None, false).unwrap();
        }
    }

    /// Two models — or none at all — still go to the prompt: picking one of
    /// several is exactly the choice `--init` is there to ask, and an empty
    /// directory has nothing to offer.
    #[test]
    fn several_or_no_installed_models_still_prompt() {
        let groups = vec![
            group("bartowski/gemma-4-12B-it-GGUF:Q4_K_M"),
            group("unsloth/gemma-4-E2B-it-GGUF:Q4_K_M"),
        ];
        assert!(sole_model(&groups).is_none());
        assert!(sole_model(&[]).is_none());
    }

    fn interface(name: &str, ip: &str) -> (String, IpAddr) {
        (name.to_string(), ip.parse().unwrap())
    }

    fn values(options: &[HostOption]) -> Vec<&str> {
        options.iter().map(|option| option.value.as_str()).collect()
    }

    /// The exact order `host_completion_options`'s doc comment claims:
    /// `all`, `*`, routable IPv4, routable IPv6, then loopback last.
    #[test]
    fn offers_all_first_and_loopback_last() {
        let interfaces = [
            interface("lo", "127.0.0.1"),
            interface("wlan0", "192.168.1.10"),
            interface("lo", "::1"),
            interface("eth0", "10.0.0.5"),
            interface("eth0", "2001:db8::5"),
        ];
        assert_eq!(
            values(&host_completion_options(&interfaces)),
            vec![
                "all",
                "*",
                "10.0.0.5",
                "192.168.1.10",
                "2001:db8::5",
                "127.0.0.1",
                "::1",
            ]
        );
    }

    /// A machine that reports the same address twice — the same interface
    /// listed once per address family, or two interfaces bridged onto one
    /// address — must not offer it twice.
    #[test]
    fn collapses_duplicate_addresses() {
        let interfaces = [
            interface("eth0", "10.0.0.5"),
            interface("eth0", "10.0.0.5"),
            interface("docker0", "10.0.0.5"),
        ];
        assert_eq!(
            values(&host_completion_options(&interfaces)),
            vec!["all", "*", "10.0.0.5"]
        );
    }

    /// The TAB list names the interface an address belongs to; the value
    /// written into the config is the bare address.
    #[test]
    fn labels_each_address_with_its_interface() {
        let options = host_completion_options(&[interface("wlan0", "192.168.1.10")]);
        let address = options.last().unwrap();
        assert_eq!(address.value, "192.168.1.10");
        assert_eq!(address.display, "192.168.1.10 (wlan0)");
    }

    /// Enumeration failing (or a machine with no interfaces at all) still
    /// leaves the two values that don't come from the machine.
    #[test]
    fn always_offers_all_and_its_alias() {
        assert_eq!(values(&host_completion_options(&[])), vec!["all", "*"]);
    }

    fn host_hinter() -> HostCompleter {
        HostCompleter {
            options: host_completion_options(&[interface("wlan0", "192.168.1.10")]),
        }
    }

    /// An empty line ghosts the default outright, so `--init`'s `host`
    /// prompt shows what Enter is about to accept.
    #[test]
    fn hints_the_default_on_an_empty_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(host_hinter().hint("", 0, &ctx).as_deref(), Some("all"));
    }

    /// Typing a real address's prefix ghosts the rest of it — the point of
    /// enumerating the interfaces in the first place.
    #[test]
    fn hints_the_remainder_of_a_matching_address() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hinter = host_hinter();
        assert_eq!(hinter.hint("192.", 4, &ctx).as_deref(), Some("168.1.10"));
        // Nothing this machine has starts with `172.` — no ghost at all,
        // rather than a misleading one.
        assert_eq!(hinter.hint("172.", 4, &ctx), None);
    }

    /// Editing mid-line suppresses the hint, matching `rustyline`'s own
    /// `HistoryHinter` convention.
    #[test]
    fn does_not_hint_before_the_end_of_the_line() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        assert_eq!(host_hinter().hint("192.168.1.10", 3, &ctx), None);
    }

    /// The ghost is rendered in grey and resets afterwards, so the rest of
    /// the prompt isn't left tinted.
    #[test]
    fn renders_the_hint_in_grey() {
        let rendered = host_hinter().highlight_hint("all");
        assert_eq!(rendered, format!("{GHOST_TEXT}all{ANSI_RESET}"));
    }

    fn log_type_hinter() -> OptionCompleter {
        OptionCompleter {
            options: LOG_TYPES.iter().map(|option| option.to_string()).collect(),
            default: Some(LogTarget::default().log_type().to_string()),
        }
    }

    /// The `log_type` prompt opens ghosting `console` — the default, and
    /// what Enter takes — completes either value from a prefix in any
    /// casing, and ghosts nothing for a prefix neither starts with.
    #[test]
    fn log_type_prompt_ghosts_the_default_and_completes_both_values() {
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hinter = log_type_hinter();
        assert_eq!(hinter.hint("", 0, &ctx).as_deref(), Some("console"));
        assert_eq!(hinter.hint("f", 1, &ctx).as_deref(), Some("ile"));
        assert_eq!(hinter.hint("F", 1, &ctx).as_deref(), Some("ile"));
        assert_eq!(hinter.hint("syslog", 6, &ctx), None);
        assert_eq!(hinter.hint("fi", 1, &ctx), None, "not mid-line");

        let (_, candidates) = hinter.complete("", 0, &ctx).unwrap();
        assert_eq!(
            candidates
                .iter()
                .map(|pair| pair.replacement.as_str())
                .collect::<Vec<_>>(),
            vec!["console", "file"]
        );
    }

    /// The `log_path` prompt ghosts its default on the empty line — the
    /// file the loader would pick on its own — and hands the line over to
    /// the filesystem the moment something is typed, exactly like the
    /// `models` prompt.
    #[test]
    fn log_path_prompt_ghosts_its_default_on_an_empty_line_only() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("logs")).unwrap();
        let history = DefaultHistory::new();
        let ctx = RlContext::new(&history);
        let hinter = DirCompleter {
            inner: FilenameCompleter::new(),
            empty_line: Some("/srv/orangu-server.log".to_string()),
        };
        assert_eq!(
            hinter.hint("", 0, &ctx).as_deref(),
            Some("/srv/orangu-server.log")
        );

        let prefix = dir.path().join("lo");
        let line = prefix.to_str().unwrap();
        assert_eq!(
            hinter.hint(line, line.len(), &ctx).as_deref(),
            Some(format!("gs{}", std::path::MAIN_SEPARATOR).as_str())
        );
        // A prompt with no default of its own keeps the filesystem's
        // answer on the empty line.
        assert_ne!(
            dir_hinter().hint("", 0, &ctx).as_deref(),
            Some("/srv/orangu-server.log")
        );
    }
}
