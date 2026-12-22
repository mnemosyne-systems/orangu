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

//! Interactive `--init` flow that writes `~/.orangu/orangu.conf`.
//!
//! It asks for the endpoint, auto-detects a model the server advertises, and
//! then walks every `[orangu]` and server option, showing its default. A value
//! left at its default is omitted from the file, so the generated config stays
//! minimal; only what the user changed (plus the always-required keys) is
//! written. The server is always `orangu-server`, so no server type
//! selection is asked for.

use crate::quotes::QUOTE_OPTIONS;
use anyhow::{Context, Result, anyhow};
use orangu::{
    config::{
        CLIENT_SECTION, DEFAULT_PLATFORM, default_code_max_tokens, default_compile_workers,
        default_drop_down, default_llm_max_tool_rounds, default_review_max_tokens, default_theme,
        default_timeout, default_virtual_width, default_word_wrap,
    },
    llm::normalized_openai_endpoint,
};
use rustyline::{
    Config, Context as RlContext, Editor, Helper,
    completion::{Completer, Pair},
    error::ReadlineError,
    highlight::Highlighter,
    hint::Hinter,
    history::DefaultHistory,
    validate::Validator,
};
use serde::Deserialize;
use std::{
    borrow::Cow,
    io::{self, Write},
    time::Duration,
};

/// The single server section the wizard creates; `[orangu].server` points at it.
const SERVER_SECTION: &str = "main-server";

/// Valid values for `[orangu].banner`, offered for completion and validated.
const BANNER_OPTIONS: &[&str] = &["left", "center", "right"];

/// Valid values for `[orangu].platform`, offered for completion and validated.
const PLATFORM_OPTIONS: &[&str] = &["github", "gitlab"];

/// Valid values for `[orangu].shell`, offered for completion and validated.
const SHELL_OPTIONS: &[&str] = &["auto", "prompt", "sandbox", "deny"];

/// Valid values for `[orangu].workspaces` (the workspace tab placement), offered
/// for completion and validated. Must stay in step with the placements the
/// loader accepts (see `orangu::workspaces::WorkspacePlacement`).
const WORKSPACE_OPTIONS: &[&str] = &["top", "bottom", "left", "right"];

/// The non-concrete `theme` value: not a palette of its own, but a draw from
/// the ones that are.
const THEME_SELECTOR: &str = orangu::tui::Theme::RANDOM_SELECTOR;

/// Theme values the wizard offers for `theme`: every theme compiled into the
/// binary, plus the selector. Derived from the runtime list so the wizard's
/// completion and ghost hints can never drift from the shipped themes. User
/// theme files can still be selected at runtime with `/theme` or `-t`/`--theme`,
/// but the wizard only writes known-good bundled values.
fn theme_options() -> Vec<String> {
    let mut options = orangu::tui::Theme::built_in_theme_names();
    options.push(THEME_SELECTOR.to_string());
    options
}

/// Borrow an owned option list for the `&[&str]` prompt helpers.
fn option_refs(options: &[String]) -> Vec<&str> {
    options.iter().map(String::as_str).collect()
}

/// Bundled skills that will be installed into `~/.orangu/skills/` during `--init`
/// if they do not already exist.
const BUNDLED_SKILLS: &[(&str, &str)] = &[(
    "debugging",
    include_str!("../../../contrib/skills/debugging/SKILL.md"),
)];

/// Bundled comment templates that will be installed into `~/.orangu/comments/`
/// during `--init` if they do not already exist. The committer merge flow ends
/// on one of the `*merged.md` templates (by whether the branch was squashed
/// and/or rebased), or — when the rebase failed — one of the `please-*.md`
/// templates (by what the branch still needs), and greets a first-time
/// contributor with `welcome.md`. `crossport.md` is there for `comment` by
/// hand.
const BUNDLED_COMMENTS: &[(&str, &str)] = &[
    ("merged.md", "Merged.\n\nThanks for your contribution !\n"),
    (
        "rebased-merged.md",
        "Rebased and merged.\n\nThanks for your contribution !\n",
    ),
    (
        "squashed-merged.md",
        "Squashed and merged.\n\nThanks for your contribution !\n",
    ),
    (
        "squashed-rebased-merged.md",
        "Squashed, rebased and merged.\n\nThanks for your contribution !\n",
    ),
    ("please-rebase.md", "Please, rebase\n"),
    ("please-squash.md", "Please, squash\n"),
    ("please-squash-rebase.md", "Please, squash and rebase\n"),
    ("welcome.md", "Welcome to the community !\n"),
    ("crossport.md", "Please, cross-port to the other projects\n"),
];

/// Subset of an OpenAI-compatible `/v1/models` response, enough to pull out the
/// first advertised model id for pre-filling the `Model` prompt.
#[derive(Debug, Default, Deserialize)]
struct ModelsResponse {
    #[serde(default)]
    data: Vec<ModelEntry>,
    #[serde(default)]
    models: Vec<ModelEntry>,
}

#[derive(Debug, Deserialize)]
struct ModelEntry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    model: String,
    #[serde(default)]
    name: String,
}

/// Offered at the `Endpoint` prompt: a local `orangu-server` on its default port.
const DEFAULT_ENDPOINT: &str = "http://localhost:8100";

/// Grey ANSI truecolor for inline ghost-text hints, the same color the chat
/// REPL and the coordinator's wizard use.
const GHOST_TEXT: &str = "\x1b[38;2;120;120;120m";
const ANSI_RESET: &str = "\x1b[0m";

/// Run the interactive configuration wizard and write `~/.orangu/orangu.conf`.
pub async fn run_init() -> Result<()> {
    println!("orangu configuration");
    println!("====================\n");

    let url = with_http_scheme(&prompt_ghosted("Endpoint", DEFAULT_ENDPOINT)?);

    // Ask the server which models it serves and pre-fill the first one. The
    // user can accept it or type a different identifier.
    let model = match detect_model(&url).await {
        Some(detected) => prompt_ghosted("Model", &detected)?,
        None => prompt_required("Model: ")?,
    };

    // `[orangu]` client-wide options. Each carries the default the loader would
    // apply; values left unchanged are not written to the file below. Numeric
    // and fixed-option keys are validated so the wizard never writes a config
    // the loader would later reject.
    let timeout = prompt_number::<u64>("timeout", default_timeout())?;
    let max_tool_rounds = prompt_number::<usize>("max_tool_rounds", default_llm_max_tool_rounds())?;
    let review_max_tokens = prompt_number::<u32>("review_max_tokens", default_review_max_tokens())?;
    let code_max_tokens = prompt_number::<u32>("code_max_tokens", default_code_max_tokens())?;
    let compile_workers = prompt_number::<usize>("compile_workers", default_compile_workers())?;
    let quotes = prompt_with_options("quotes", "none", QUOTE_OPTIONS)?;
    let width = prompt_number::<usize>("width", default_virtual_width())?;
    let banner = prompt_with_options("banner", "left", BANNER_OPTIONS)?;
    let theme_options = theme_options();
    let default_theme = default_theme();
    let theme = prompt_with_options("theme", &default_theme, &option_refs(&theme_options))?;
    let workspaces = prompt_with_options("workspaces", "top", WORKSPACE_OPTIONS)?;
    let drop_down = prompt_bool("drop_down", default_drop_down())?;
    let word_wrap = prompt_bool("word_wrap", default_word_wrap())?;
    let feedback = prompt_bool("feedback", false)?;
    let auto_rebase = prompt_bool("auto_rebase", false)?;
    let auto_squash = prompt_bool("auto_squash", false)?;
    let merge_commit = prompt_bool("merge_commit", false)?;
    let terminal = prompt_with_default("terminal", "")?;
    let platform = prompt_with_options("platform", DEFAULT_PLATFORM, PLATFORM_OPTIONS)?;
    let shell = prompt_with_options("shell", "auto", SHELL_OPTIONS)?;
    let shell_network = shell == "sandbox" && prompt_bool("shell_network", false)?;

    // Server-section option.
    let api_key = prompt_with_default("api_key", "")?;

    // Build the `[orangu]` section. `server` and `model` are always written;
    // every other key is added only when it differs from its default.
    let mut client = vec![
        format!("server = {SERVER_SECTION}"),
        format!("model = {model}"),
    ];
    if timeout != default_timeout() {
        client.push(format!("timeout = {timeout}"));
    }
    if max_tool_rounds != default_llm_max_tool_rounds() {
        client.push(format!("max_tool_rounds = {max_tool_rounds}"));
    }
    if review_max_tokens != default_review_max_tokens() {
        client.push(format!("review_max_tokens = {review_max_tokens}"));
    }
    if code_max_tokens != default_code_max_tokens() {
        client.push(format!("code_max_tokens = {code_max_tokens}"));
    }
    if compile_workers != default_compile_workers() {
        client.push(format!("compile_workers = {compile_workers}"));
    }
    if quotes != "none" {
        client.push(format!("quotes = {quotes}"));
    }
    if width != default_virtual_width() {
        client.push(format!("width = {width}"));
    }
    if banner != "left" {
        client.push(format!("banner = {banner}"));
    }
    if theme != default_theme {
        client.push(format!("theme = {theme}"));
    }
    if workspaces != "top" {
        client.push(format!("workspaces = {workspaces}"));
    }
    if drop_down != default_drop_down() {
        let value = if drop_down { "on" } else { "off" };
        client.push(format!("drop_down = {value}"));
    }
    if word_wrap != default_word_wrap() {
        let value = if word_wrap { "on" } else { "off" };
        client.push(format!("word_wrap = {value}"));
    }
    if feedback {
        client.push("feedback = on".to_string());
    }
    if auto_rebase {
        client.push("auto_rebase = on".to_string());
    }
    if auto_squash {
        client.push("auto_squash = on".to_string());
    }
    if merge_commit {
        client.push("merge_commit = on".to_string());
    }
    if !terminal.is_empty() {
        client.push(format!("terminal = {terminal}"));
    }
    if platform != DEFAULT_PLATFORM {
        client.push(format!("platform = {platform}"));
    }
    if shell != "auto" {
        client.push(format!("shell = {shell}"));
    }
    if shell_network {
        client.push("shell_network = on".to_string());
    }

    // Build the server section. `endpoint` is always written; the model is
    // inherited from `[orangu].model`, so it is not repeated here. `api_key` is
    // added only when one was supplied.
    let mut server = vec![format!("endpoint = {url}")];
    if !api_key.is_empty() {
        server.push(format!("api_key = {api_key}"));
    }

    let contents = format!(
        "[{CLIENT_SECTION}]\n{}\n\n[{SERVER_SECTION}]\n{}\n",
        client.join("\n"),
        server.join("\n"),
    );

    report_optional_tools(&platform);
    if crate::option_keys::ACTIVE {
        println!("\n{}", option_key_advice());
    }

    println!("\nConfiguration to write:\n");
    println!("{contents}");

    if !prompt_bool("Write this configuration?", true)? {
        println!("Aborted. No changes written.");
        return Ok(());
    }

    let dir = home::home_dir()
        .context("failed to resolve home directory")?
        .join(".orangu");
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("failed to create directory {}", dir.display()))?;
    let path = dir.join("orangu.conf");
    std::fs::write(&path, contents)
        .with_context(|| format!("failed to write {}", path.display()))?;
    println!("Wrote {}", path.display());

    let skills_dir = dir.join("skills");
    for (name, content) in BUNDLED_SKILLS {
        let skill_dir = skills_dir.join(name);
        if let Err(e) = std::fs::create_dir_all(&skill_dir) {
            eprintln!(
                "Warning: failed to create skill directory {}: {}",
                skill_dir.display(),
                e
            );
            continue;
        }
        let skill_path = skill_dir.join("SKILL.md");
        if !skill_path.exists() {
            if let Err(e) = std::fs::write(&skill_path, content) {
                eprintln!(
                    "Warning: failed to write skill {}: {}",
                    skill_path.display(),
                    e
                );
            } else {
                println!(
                    "Installed bundled skill '{name}' to {}",
                    skill_path.display()
                );
            }
        }
    }

    install_comment_templates(&dir.join("comments"));

    Ok(())
}

/// Install the [`BUNDLED_COMMENTS`] templates into `comments_dir`, leaving any
/// template already there untouched. Failures are warnings: the configuration
/// is already written.
fn install_comment_templates(comments_dir: &std::path::Path) {
    if let Err(e) = std::fs::create_dir_all(comments_dir) {
        eprintln!(
            "Warning: failed to create comment directory {}: {}",
            comments_dir.display(),
            e
        );
        return;
    }
    for (name, content) in BUNDLED_COMMENTS {
        let path = comments_dir.join(name);
        if path.exists() {
            continue;
        }
        match std::fs::write(&path, content) {
            Ok(()) => println!("Installed comment template to {}", path.display()),
            Err(e) => eprintln!(
                "Warning: failed to write comment template {}: {}",
                path.display(),
                e
            ),
        }
    }
}

/// On a Mac, the terminal setting the `Alt+…` keys need.
fn option_key_advice() -> &'static str {
    "On a Mac, orangu's Alt+… keys are pressed with Option, and the terminal must send \
     Option as Meta for them to work: in Terminal.app, Settings → Profiles → Keyboard → \
     \"Use Option as Meta key\"; in iTerm2, Settings → Profiles → Keys → General → Left \
     Option key → \"Esc+\". Other terminals are listed under \"Alt on macOS\" in /manual."
}

/// Print whether each optional external tool documented under "Optional
/// external tools" in the manual is detected on this system, and whether it is
/// actually wired up to be used. Shown just before the configuration preview so
/// the user can see which integrations orangu will pick up:
///
/// * `git lg` for `/log` — used when the `lg` alias is set in `~/.gitconfig`.
/// * `delta` for `/diff` — used when it is the configured Git diff pager.
/// * `bat` for `/show_file` — used automatically whenever it is installed,
///   under either the `bat` or the `batcat` name.
/// * `gh`/`glab` for the forge commands — used for the selected `platform`.
///
/// Each line reads `No` when the tool is absent, `Yes (Used)` when installed
/// and active, or `Yes (Not used)` when installed but not configured to be
/// used.
fn report_optional_tools(platform: &str) {
    let delta_installed = command_available("delta");
    let bat_installed = crate::render::BAT_COMMANDS
        .iter()
        .any(|command| command_available(command));
    let gh_installed = command_available("gh");
    let glab_installed = command_available("glab");

    println!("\nDetected optional tools:\n");
    // `git lg` has no separate binary: the alias in `~/.gitconfig` both
    // installs and activates it, so it is only ever absent or used.
    let lg = git_lg_configured();
    println!("  git lg: {}", tool_status(lg, lg));
    // delta is only used when it resolves as the Git diff pager.
    println!(
        "  delta:  {}",
        tool_status(
            delta_installed,
            delta_installed && delta_is_git_diff_pager()
        )
    );
    // bat needs no configuration; orangu uses it whenever it is installed
    // (as `bat`, or as `batcat` on Debian/Ubuntu).
    println!("  bat:    {}", tool_status(bat_installed, bat_installed));
    // gh/glab are selected by `[orangu].platform`.
    println!(
        "  gh:     {}",
        tool_status(gh_installed, gh_installed && platform == "github")
    );
    println!(
        "  glab:   {}",
        tool_status(glab_installed, glab_installed && platform == "gitlab")
    );
}

/// Format a detection result for the wizard: `No` when the tool is not
/// installed, `Yes (Used)` when installed and active, or `Yes (Not used)` when
/// installed but not configured to be used.
fn tool_status(installed: bool, used: bool) -> &'static str {
    match (installed, used) {
        (false, _) => "No",
        (true, true) => "Yes (Used)",
        (true, false) => "Yes (Not used)",
    }
}

/// Whether the `lg` Git alias is configured globally, matching the check `/log`
/// uses to decide between `git lg` and the plain `git log` fallback.
fn git_lg_configured() -> bool {
    std::process::Command::new("git")
        .args(["config", "--global", "--get", "alias.lg"])
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// Whether `command --version` runs successfully, used to detect an optional
/// executable on `PATH`. A missing binary (or any spawn failure) reports
/// `false`.
fn command_available(command: &str) -> bool {
    std::process::Command::new(command)
        .arg("--version")
        .output()
        .map(|output| output.status.success())
        .unwrap_or(false)
}

/// Whether `delta` is the effective Git diff pager in `~/.gitconfig`, mirroring
/// how `/diff` resolves a pager: `pager.diff` wins over `core.pager`, and an
/// interactive pager (`less`, `more`, …) is skipped so the next candidate is
/// considered. Only the global config is inspected, since the wizard runs
/// outside any particular repository.
fn delta_is_git_diff_pager() -> bool {
    for key in ["pager.diff", "core.pager"] {
        let Some(value) = git_global_config(key) else {
            continue;
        };
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        let executable = pager_executable(value);
        // An interactive pager cannot run non-interactively, so orangu ignores
        // it and falls through to the next key.
        if matches!(executable, "less" | "more" | "most" | "lv") {
            continue;
        }
        return executable == "delta";
    }
    false
}

/// Read a single value from the global Git configuration (`~/.gitconfig`),
/// returning `None` when the key is unset or Git cannot be run.
fn git_global_config(key: &str) -> Option<String> {
    let output = std::process::Command::new("git")
        .args(["config", "--global", "--get", key])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// The bare executable name of a configured pager command, dropping any
/// directory prefix and arguments (e.g. `/usr/bin/delta --side-by-side` →
/// `delta`).
fn pager_executable(command: &str) -> &str {
    let first = command.split_whitespace().next().unwrap_or(command);
    first.rsplit(['/', '\\']).next().unwrap_or(first)
}

/// Prefix `http://` onto an endpoint entered without a scheme
/// (`localhost:8100`); one that already names `http://` or `https://` is kept.
fn with_http_scheme(endpoint: &str) -> String {
    let lower = endpoint.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        endpoint.to_string()
    } else {
        format!("http://{endpoint}")
    }
}

/// Query the server's `/v1/models` endpoint and return the first advertised
/// model id. Any failure (unreachable host, non-success status, empty list) is
/// reported as `None` so the caller can fall back to a manual prompt.
async fn detect_model(url: &str) -> Option<String> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .ok()?;
    let endpoint = normalized_openai_endpoint(url);
    let response = client
        .get(format!("{endpoint}/v1/models"))
        .send()
        .await
        .ok()?;
    if !response.status().is_success() {
        return None;
    }
    let models = response.json::<ModelsResponse>().await.ok()?;
    models
        .data
        .iter()
        .chain(models.models.iter())
        .find_map(|entry| {
            if !entry.id.is_empty() {
                Some(entry.id.clone())
            } else if !entry.model.is_empty() {
                Some(entry.model.clone())
            } else if !entry.name.is_empty() {
                Some(entry.name.clone())
            } else {
                None
            }
        })
}

/// Read a line from stdin after printing `label`. A closed stdin (EOF, e.g.
/// Ctrl-D) is reported as an error rather than an empty line, so callers abort
/// instead of looping forever (`prompt_required`) or silently accepting every
/// default — including the final write confirmation — on truncated input.
fn prompt(label: &str) -> Result<String> {
    print!("{label}");
    io::stdout().flush()?;
    let mut line = String::new();
    let read = io::stdin()
        .read_line(&mut line)
        .context("failed to read from standard input")?;
    if read == 0 {
        return Err(anyhow!("aborted: reached end of input"));
    }
    Ok(line.trim().to_string())
}

/// Prompt until a non-empty value is entered.
fn prompt_required(label: &str) -> Result<String> {
    loop {
        let value = prompt(label)?;
        if !value.is_empty() {
            return Ok(value);
        }
        println!("A value is required.");
    }
}

/// Prompt showing `default` in brackets; an empty entry keeps the default.
fn prompt_with_default(label: &str, default: &str) -> Result<String> {
    let value = prompt(&format!("{label} [{default}]: "))?;
    if value.is_empty() {
        Ok(default.to_string())
    } else {
        Ok(value)
    }
}

/// Prompt for a value that must parse as `T` (e.g. a `u64`/`usize`), re-prompting
/// on anything that does not. EOF aborts, an empty entry keeps `default`.
fn prompt_number<T>(label: &str, default: T) -> Result<T>
where
    T: std::str::FromStr + std::fmt::Display,
{
    loop {
        let value = prompt(&format!("{label} [{default}]: "))?;
        if value.is_empty() {
            return Ok(default);
        }
        match value.parse::<T>() {
            Ok(parsed) => return Ok(parsed),
            Err(_) => println!("'{value}' is not a valid whole number."),
        }
    }
}

/// Like [`prompt_with_default`], but ghosts `default` on the empty line; Tab
/// accepts it, and an empty entry keeps it. Any other value is taken as typed.
fn prompt_ghosted(label: &str, default: &str) -> Result<String> {
    let mut editor = option_editor(&[default])?;
    if let Some(helper) = editor.helper_mut() {
        helper.default = Some(default.to_string());
    }
    let value = read_line(&mut editor, &format!("{label} [{default}]: "))?;
    Ok(if value.is_empty() {
        default.to_string()
    } else {
        value
    })
}

/// Build a line editor that offers TAB completion over `options`.
fn option_editor(options: &[&str]) -> Result<Editor<OptionCompleter, DefaultHistory>> {
    let config = Config::builder()
        .completion_type(rustyline::CompletionType::List)
        .build();
    let mut editor: Editor<OptionCompleter, DefaultHistory> = Editor::with_config(config)?;
    editor.set_helper(Some(OptionCompleter {
        options: options.iter().map(|s| s.to_string()).collect(),
        default: None,
    }));
    Ok(editor)
}

/// Read one trimmed line from `editor`, mapping a closed stdin (EOF / Ctrl-C)
/// to the same abort error the plain prompts raise.
fn read_line(editor: &mut Editor<OptionCompleter, DefaultHistory>, prompt: &str) -> Result<String> {
    match editor.readline(prompt) {
        Ok(line) => Ok(line.trim().to_string()),
        Err(ReadlineError::Eof | ReadlineError::Interrupted) => {
            Err(anyhow!("aborted: reached end of input"))
        }
        Err(err) => Err(err.into()),
    }
}

/// Like [`prompt_with_default`], but offers TAB completion over `options` and
/// accepts only one of them (case-insensitively), re-prompting otherwise. Used
/// for keys with a fixed set of valid values (e.g. `quotes`, `banner`,
/// `platform`). EOF aborts, an empty entry keeps `default`.
fn prompt_with_options(label: &str, default: &str, options: &[&str]) -> Result<String> {
    let mut editor = option_editor(options)?;
    loop {
        let value = read_line(&mut editor, &format!("{label} [{default}]: "))?;
        if value.is_empty() {
            return Ok(default.to_string());
        }
        if options
            .iter()
            .any(|option| option.eq_ignore_ascii_case(&value))
        {
            return Ok(value);
        }
        println!(
            "'{value}' is not valid; choose one of: {}",
            options.join(", ")
        );
    }
}

/// A rustyline helper that completes the whole line against a fixed option set,
/// matching the typed prefix case-insensitively (so `y` completes to `Yes`).
/// `default`, when set, is ghosted on the empty line.
struct OptionCompleter {
    options: Vec<String>,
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

    fn hint(&self, line: &str, pos: usize, _ctx: &RlContext<'_>) -> Option<Self::Hint> {
        if pos != line.len() {
            return None;
        }
        if line.is_empty() {
            return self.default.clone();
        }
        let prefix = line.to_lowercase();
        self.options
            .iter()
            .find(|option| {
                option.to_lowercase().starts_with(&prefix) && !option.eq_ignore_ascii_case(line)
            })
            .map(|option| option[line.len()..].to_string())
            .filter(|suffix| !suffix.is_empty())
    }
}

impl Highlighter for OptionCompleter {
    fn highlight_hint<'h>(&self, hint: &'h str) -> Cow<'h, str> {
        Cow::Owned(format!("{GHOST_TEXT}{hint}{ANSI_RESET}"))
    }
}
impl Validator for OptionCompleter {}
impl Helper for OptionCompleter {}

/// Prompt for a Yes/No value, accepting `Yes`/`Y`/`No`/`N` case-insensitively
/// with TAB completion over `Yes`/`No`. An empty entry keeps `default`.
fn prompt_bool(label: &str, default: bool) -> Result<bool> {
    let default_label = if default { "Yes" } else { "No" };
    let mut editor = option_editor(&["Yes", "No"])?;
    loop {
        let value = read_line(
            &mut editor,
            &format!("{label} (Yes/No) [{default_label}]: "),
        )?;
        if value.is_empty() {
            return Ok(default);
        }
        match value.to_lowercase().as_str() {
            "yes" | "y" => return Ok(true),
            "no" | "n" => return Ok(false),
            _ => println!("Please answer Yes/Y or No/N."),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BUNDLED_COMMENTS, THEME_SELECTOR, WORKSPACE_OPTIONS, install_comment_templates,
        pager_executable, theme_options, tool_status, with_http_scheme,
    };

    #[test]
    fn endpoint_without_a_scheme_gets_http() {
        assert_eq!(with_http_scheme("localhost:8100"), "http://localhost:8100");
        assert_eq!(
            with_http_scheme("10.0.0.2:8100/v1"),
            "http://10.0.0.2:8100/v1"
        );
        assert_eq!(
            with_http_scheme("http://localhost:8100"),
            "http://localhost:8100"
        );
        assert_eq!(
            with_http_scheme("https://example.com/v1"),
            "https://example.com/v1"
        );
        assert_eq!(
            with_http_scheme("HTTPS://example.com"),
            "HTTPS://example.com"
        );
    }

    #[test]
    fn shell_options_are_all_valid_and_start_with_the_default() {
        use crate::init::SHELL_OPTIONS;
        use orangu::config::ShellMode;
        for option in SHELL_OPTIONS {
            assert!(option.parse::<ShellMode>().is_ok(), "{option}");
        }
        assert_eq!(SHELL_OPTIONS[0].parse(), Ok(ShellMode::default()));
    }

    #[test]
    fn workspace_options_are_all_valid_placements() {
        // Every value the wizard offers (and Tab-completes) must parse as a
        // placement the loader accepts, so the wizard never writes a config the
        // loader would later reject and the two lists never drift apart.
        for option in WORKSPACE_OPTIONS {
            assert!(
                option
                    .parse::<orangu::workspaces::WorkspacePlacement>()
                    .is_ok(),
                "wizard offers an invalid workspaces value: {option}"
            );
        }
    }

    #[test]
    fn theme_options_cover_every_built_in_theme() {
        // The wizard must offer — and therefore Tab-complete and ghost — every
        // theme compiled into the binary, and nothing the runtime wouldn't
        // accept.
        let built_in = orangu::tui::Theme::built_in_theme_names();
        let available = orangu::tui::Theme::available_theme_names();
        let offered = theme_options();
        for theme in &built_in {
            assert!(
                offered.contains(theme),
                "wizard omits the built-in theme: {theme}"
            );
        }
        for option in &offered {
            assert!(
                available.contains(option),
                "wizard offers an unknown theme value: {option}"
            );
        }
        assert!(offered.contains(&THEME_SELECTOR.to_string()));
    }

    #[test]
    fn theme_defaults_to_classic() {
        // Pressing Enter at the wizard's `theme` prompt must land on the
        // original orangu look, not on whichever theme happens to be first.
        assert_eq!(orangu::config::default_theme(), "classic");
    }

    #[test]
    fn option_completer_ghosts_matching_suffix() {
        let completer = super::OptionCompleter {
            options: theme_options(),
            default: None,
        };
        let history = rustyline::history::DefaultHistory::new();
        let ctx = rustyline::Context::new(&history);
        assert_eq!(
            rustyline::hint::Hinter::hint(&completer, "tok", 3, &ctx),
            Some("yonight".to_string())
        );
        assert_eq!(
            rustyline::hint::Hinter::hint(&completer, "random", 6, &ctx),
            None
        );
    }

    #[test]
    fn option_completer_ghosts_the_default_on_an_empty_line() {
        let completer = super::OptionCompleter {
            options: vec![super::DEFAULT_ENDPOINT.to_string()],
            default: Some(super::DEFAULT_ENDPOINT.to_string()),
        };
        let history = rustyline::history::DefaultHistory::new();
        let ctx = rustyline::Context::new(&history);
        assert_eq!(
            rustyline::hint::Hinter::hint(&completer, "", 0, &ctx),
            Some("http://localhost:8100".to_string())
        );
        assert_eq!(
            rustyline::hint::Hinter::hint(&completer, "http://loc", 10, &ctx),
            Some("alhost:8100".to_string())
        );
        assert_eq!(
            rustyline::hint::Hinter::hint(&completer, "10.0.0.2", 8, &ctx),
            None
        );
    }

    #[test]
    fn comment_templates_are_installed_without_overwriting() {
        let dir = tempfile::tempdir().expect("dir");
        let comments = dir.path().join("comments");
        std::fs::create_dir_all(&comments).expect("comments");
        std::fs::write(comments.join("merged.md"), "mine\n").expect("merged");
        install_comment_templates(&comments);
        assert_eq!(
            std::fs::read_to_string(comments.join("merged.md")).expect("merged"),
            "mine\n"
        );
        for (name, content) in BUNDLED_COMMENTS.iter().skip(1) {
            assert_eq!(
                std::fs::read_to_string(comments.join(name)).expect("template"),
                *content
            );
        }
    }

    #[test]
    fn tool_status_reports_install_and_usage() {
        assert_eq!(tool_status(false, false), "No");
        assert_eq!(tool_status(true, true), "Yes (Used)");
        assert_eq!(tool_status(true, false), "Yes (Not used)");
    }

    #[test]
    fn pager_executable_strips_path_and_arguments() {
        assert_eq!(pager_executable("delta"), "delta");
        assert_eq!(pager_executable("delta --side-by-side"), "delta");
        assert_eq!(pager_executable("/usr/bin/delta --width=90"), "delta");
        assert_eq!(pager_executable("less"), "less");
    }
}
