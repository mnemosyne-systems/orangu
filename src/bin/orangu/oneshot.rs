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

//! `orangu -p "<prompt>"`: send one prompt to the configured server, stream the
//! answer to stdout and exit — no terminal UI, no session on disk. The prompt is
//! assembled exactly as the interactive client assembles it (system prompt,
//! skills index, `AGENTS.md`, tool definitions), so what it measures is what the
//! prompt area does.
//!
//! What the prompt area handles itself, `-p` handles itself too: the input is
//! first offered to the same parser and dispatcher the interactive client uses,
//! so a slash command (`-p "/export pr"`), its natural-language form
//! (`-p "show git status"`), and a skill invocation (`-p "/code-review auth"`,
//! which expands to the skill's prompt and *is* sent to the model) all behave
//! the way they do at the prompt. Only text that resolves to no local command
//! reaches the server. Commands that exist purely to change the running
//! session, and those that need the terminal interface, are refused by name
//! rather than reported as a silent success — see [`session_only_reason`] and
//! the interactive arm of [`run_outcome`].

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow};

use crate::commands::{
    AfterTurn, AutoReviewOptions, CommandContext, CommandOutcome, CommandState, ExportTarget,
    LocalCommand, McpSubcommand, ReviewLaunch, current_terminal_width, parse_local_command,
    system_prompt,
};
use crate::dispatch::{handle_command, run_after_turn, run_duplicates_scan};
use crate::export;
use crate::git::{
    Forge, ReviewReports, discover_git_root, fetch_issue_details, fetch_pull_request_details,
    git_commit_id,
};
use crate::input::ViewportState;
use crate::models::{
    coordinator_role_profile, detect_embeddings_server, is_active_connection_a_coordinator,
    review_prompt_profile,
};
use crate::review::{
    GhCli, ReviewChrome, ReviewReport, ReviewVerdict, auto_review_exit_output, check_pull_request,
    publish_review, run_auto_review_mode,
};
use crate::stats::UsageStats;
use orangu::{
    config::{ClientAppConfiguration, LlmConfiguration},
    llm::{StreamMetrics, normalized_openai_endpoint},
    session::ChatSession,
    skills::SkillRegistry,
    tools::ToolExecutor,
};

/// Everything the run loop already resolved before it knew this was a one-shot:
/// the loaded config, where it came from, and the workspace the prompt runs
/// against.
pub(crate) struct OneshotContext {
    pub(crate) config: ClientAppConfiguration,
    pub(crate) config_path: PathBuf,
    pub(crate) workspace: PathBuf,
    /// Optional workflow role. A coordinator receives the role name directly;
    /// a plain setup uses the first server configured for that role.
    pub(crate) role: Option<String>,
    /// `-q`: print nothing at all, and let the exit code carry the result.
    pub(crate) quiet: bool,
}

/// A reusable one-shot environment. Ordinary `-p` creates one for its single
/// input; a workflow keeps one per job so natural-language steps share the
/// same conversation and MCP/tool connections.
pub(crate) struct OneshotSession {
    config: ClientAppConfiguration,
    config_path: PathBuf,
    workspace: PathBuf,
    quiet: bool,
    server: String,
    profile: LlmConfiguration,
    tools: ToolExecutor,
    skills: SkillRegistry,
    session: ChatSession,
    /// `--plain`: someone is at the keyboard, so an MCP call that needs
    /// approval asks rather than being refused.
    ask_approval: bool,
}

/// What the `-p` text turned out to be.
#[derive(Debug)]
enum Resolution {
    /// orangu handled it locally; nothing goes to the model.
    Handled,
    /// Text for the model — the prompt as typed, or a skill's expansion of it.
    Prompt(String),
    /// Text for the model, and a step orangu runs itself once the model has
    /// answered.
    PromptThen(String, AfterTurn),
}

/// Where a one-shot's own output goes — the terminal, or under `-q` nowhere at
/// all. Failures never travel through here: they go up as `Err` for `main` to
/// print on stderr, so `-q` silences a success without ever hiding a failure.
#[derive(Clone, Copy)]
struct Console {
    quiet: bool,
}

impl Console {
    /// A finished block of command output, with a single trailing newline —
    /// the output window's line handling has no equivalent here.
    fn block(self, text: &str) {
        let text = text.trim_end_matches('\n');
        if self.quiet || text.is_empty() {
            return;
        }
        println!("{text}");
    }

    /// One line of a streaming command, printed as it is produced.
    fn line(self, text: &str) {
        if self.quiet {
            return;
        }
        println!("{}", text.trim_end_matches('\n'));
        let _ = std::io::stdout().flush();
    }

    /// A piece of the model's answer, as it streams in.
    fn delta(self, text: &str) {
        if self.quiet {
            return;
        }
        print!("{text}");
        let _ = std::io::stdout().flush();
    }

    /// A diagnostic — what the run is talking to, which tools it called, what
    /// it cost. On stderr, so it stays out of piped output even without `-q`.
    fn note(self, text: &str) {
        if self.quiet {
            return;
        }
        eprintln!("{text}");
    }
}

/// `/auto_review` rejected the patch: exit status 1.
#[derive(Debug)]
struct PatchRejected;

impl std::fmt::Display for PatchRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(ReviewVerdict::Rejected.sentence())
    }
}

impl std::error::Error for PatchRejected {}

/// `/auto_review` reached no verdict: exit status 2, so CI can tell an outage
/// from a rejected patch.
#[derive(Debug)]
pub(crate) struct ReviewNotCompleted;

impl std::fmt::Display for ReviewNotCompleted {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the review was not completed")
    }
}

pub(crate) async fn run_prompt(
    prompt: &str,
    context: OneshotContext,
    resume: Option<PathBuf>,
) -> Result<()> {
    let result = answer_prompt(prompt, context, resume).await;
    if matches!(
        parse_local_command(prompt),
        Some(LocalCommand::AutoReview(..))
    ) {
        return result.map_err(mark_not_completed);
    }
    result
}

/// Remove the `--json` report of an earlier run, so it cannot pass for the one
/// `prompt` asks for.
pub(crate) fn discard_old_review(prompt: &str) -> Result<()> {
    if let Some(LocalCommand::AutoReview(_, _, _, options)) = parse_local_command(prompt)
        && let Some(path) = options.json
        && let Err(err) = std::fs::remove_file(path)
        && err.kind() != std::io::ErrorKind::NotFound
    {
        return Err(err).with_context(|| format!("failed to replace {path}"));
    }
    Ok(())
}

fn mark_not_completed(error: anyhow::Error) -> anyhow::Error {
    if error.is::<PatchRejected>() {
        error
    } else {
        error.context(ReviewNotCompleted)
    }
}

/// `resume` is a stored session's directory (`-r <UUID>`): the prompt continues
/// that conversation, and the conversation is saved back when it is answered.
async fn answer_prompt(
    prompt: &str,
    context: OneshotContext,
    resume: Option<PathBuf>,
) -> Result<()> {
    let mut session = OneshotSession::new(context).await?;
    let Some(dir) = resume else {
        return session.run(prompt).await;
    };
    let messages_path = dir.join("messages");
    let stored = crate::session_store::load_session_messages(&messages_path)?;
    if !stored.is_empty() {
        session.session.restore(stored);
    }
    session.run(prompt).await?;
    crate::session_store::save_session_messages(&messages_path, session.session.messages())?;
    let metadata_path = dir.join("metadata");
    if let Some(mut metadata) = crate::session_store::load_session_metadata(&metadata_path)? {
        metadata.last_updated_at = crate::session_store::current_unix_timestamp();
        crate::session_store::save_session_metadata(&metadata_path, &metadata)?;
    }
    Ok(())
}

/// `--plain`: the conversation as plain lines, one prompt after another,
/// with no full-screen interface — for screen readers, and for terminals
/// that redraw poorly. Each answer streams to stdout as it is written;
/// notes go to stderr. A line ending in `\` goes on to the next one.
/// `/quit`, `exit` or end of input leaves.
pub(crate) async fn run_plain(context: OneshotContext) -> Result<()> {
    let mut session = OneshotSession::new(context).await?;
    session.ask_approval = true;
    let shell = session.tools.shell().config();
    session.tools = session
        .tools
        .with_shell(shell, Some(Arc::new(PlainApprover)));
    eprintln!(
        "orangu, plain mode. Type a prompt and press Enter; end a line with \\ to go on to \
         the next. /quit or Ctrl+D leaves."
    );
    loop {
        let Some(input) = read_plain_prompt().await? else {
            break;
        };
        let input = input.trim();
        if input.is_empty() {
            continue;
        }
        if matches!(input, "/quit" | "quit" | "exit") {
            break;
        }
        if let Err(err) = session.run(input).await {
            eprintln!("Error: {err:#}");
        }
        println!();
    }
    Ok(())
}

/// One prompt from stdin, `> ` first; continuation lines (after a line
/// ending in `\`) are joined with line breaks. `None` at end of input.
async fn read_plain_prompt() -> Result<Option<String>> {
    tokio::task::spawn_blocking(|| -> Result<Option<String>> {
        let stdin = std::io::stdin();
        let mut prompt = String::new();
        let mut marker = "> ";
        loop {
            print!("{marker}");
            std::io::stdout().flush()?;
            let mut line = String::new();
            if stdin.read_line(&mut line)? == 0 {
                return Ok((!prompt.is_empty()).then_some(prompt));
            }
            let line = line.trim_end_matches(['\n', '\r']);
            match line.strip_suffix('\\') {
                Some(head) => {
                    prompt.push_str(head);
                    prompt.push('\n');
                    marker = "… ";
                }
                None => {
                    prompt.push_str(line);
                    return Ok(Some(prompt));
                }
            }
        }
    })
    .await?
}

/// `--plain`'s question before a shell command that needs approval.
struct PlainApprover;

impl orangu::shell_policy::ShellApprover for PlainApprover {
    fn ask(
        &self,
        request: orangu::shell_policy::ShellRequest,
    ) -> tokio::sync::oneshot::Receiver<orangu::shell_policy::ShellAnswer> {
        let (reply, answer) = tokio::sync::oneshot::channel();
        tokio::task::spawn_blocking(move || {
            let _ = reply.send(ask_shell_approval(&request));
        });
        answer
    }
}

fn ask_shell_approval(
    request: &orangu::shell_policy::ShellRequest,
) -> orangu::shell_policy::ShellAnswer {
    use orangu::shell_policy::ShellAnswer;
    let who = request.agent.as_deref().unwrap_or("The model");
    eprintln!(
        "\n{who} asks to run this shell command in {}:",
        request.cwd.display()
    );
    eprintln!("{}", crate::shell_approval::visible(&request.command));
    if let Some(why) = &request.unsandboxed {
        eprintln!("There is no sandbox here ({why}): it would run with your own rights.");
    }
    eprint!(
        "Allow it? y = yes, t = always {}, n [reason] = no: ",
        crate::shell_approval::covered(&request.grant)
    );
    let _ = std::io::stderr().flush();
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return ShellAnswer::Deny(None);
    }
    let answer = answer.trim();
    match answer.chars().next().map(|c| c.to_ascii_lowercase()) {
        Some('y') => ShellAnswer::Once,
        Some('t') => ShellAnswer::Session,
        _ => ShellAnswer::Deny(refusal_reason(answer)),
    }
}

/// The reason after the `n` of a refusal, if any was given.
fn refusal_reason(answer: &str) -> Option<String> {
    answer
        .strip_prefix(['n', 'N'])
        .map(str::trim)
        .filter(|reason| !reason.is_empty())
        .map(str::to_string)
}

/// `--plain`'s question before an MCP call that needs approval: the tool,
/// its server and arguments, then y (once), t (this tool from now on), or
/// n (no; anything after it is the reason the model is given).
fn ask_tool_approval(
    tool_call: &orangu::llm::ToolCall,
    tools: &ToolExecutor,
) -> orangu::session::ToolApproval {
    use orangu::session::ToolApproval;
    let servers = tools.agent_servers_to_approve(tool_call);
    if let Some(first) = servers.first() {
        eprintln!(
            "\nThe project agent {} would start these MCP servers:",
            first.agent
        );
        for request in &servers {
            eprintln!("  {}: {}", request.server, request.command_line);
        }
        eprint!("Start them? y = yes, for this session; n = run the agent without them: ");
        let _ = std::io::stderr().flush();
        let mut answer = String::new();
        let _ = std::io::stdin().read_line(&mut answer);
        return if answer.trim().to_ascii_lowercase().starts_with('y') {
            ToolApproval::Allow
        } else {
            ToolApproval::Deny(None)
        };
    }
    let name = &tool_call.function.name;
    let server = tools
        .mcp_route(name)
        .map(|(server, _)| format!(" on server {server}"))
        .unwrap_or_default();
    eprintln!("\nThe model asks to run the MCP tool {name}{server} with:");
    let arguments = serde_json::to_string_pretty(&tool_call.function.arguments)
        .unwrap_or_else(|_| format!("{:?}", tool_call.function.arguments));
    eprintln!("{arguments}");
    eprint!("Allow it? y = yes, t = always this tool, n [reason] = no: ");
    let _ = std::io::stderr().flush();
    let mut answer = String::new();
    if std::io::stdin().read_line(&mut answer).is_err() {
        return ToolApproval::Deny(None);
    }
    let answer = answer.trim();
    match answer.chars().next().map(|c| c.to_ascii_lowercase()) {
        Some('y') => ToolApproval::Allow,
        Some('t') => {
            tools.grant_mcp_tool(name);
            ToolApproval::Allow
        }
        _ => ToolApproval::Deny(refusal_reason(answer)),
    }
}

impl OneshotSession {
    pub(crate) async fn new(context: OneshotContext) -> Result<Self> {
        let OneshotContext {
            config,
            config_path,
            workspace,
            role,
            quiet,
        } = context;
        let console = Console { quiet };

        let server = role
            .as_deref()
            .map(|role| config.find_server_for_role(role))
            .unwrap_or_else(|| config.default_server.clone());
        let configured_profile = config
            .llms
            .get(&server)
            .ok_or_else(|| anyhow!("missing configured server {server}"))?
            .clone();
        let profile = match role.as_deref() {
            Some(role) => {
                let endpoint = normalized_openai_endpoint(&configured_profile.endpoint);
                let http_client = reqwest::Client::builder()
                    .timeout(Duration::from_secs(3))
                    .build()?;
                if is_active_connection_a_coordinator(
                    &http_client,
                    &config,
                    &server,
                    Some(&endpoint),
                )
                .await
                {
                    coordinator_role_profile(&configured_profile, &endpoint, role)
                } else {
                    configured_profile
                }
            }
            None => configured_profile,
        };

        let (mcp, mcp_warnings) =
            orangu::mcp::McpManager::connect_all(&config.mcp_servers, &workspace).await?;
        for warning in mcp_warnings {
            console.note(&format!("Warning: {warning}"));
        }
        let tools = orangu::tools::ToolExecutor::with_config(
            &workspace,
            config.compression,
            config.auto_downsample_lines,
            config.diff_file_cap,
            None,
        )
        .with_mcp(mcp.clone())
        .with_workspace_agents()
        .with_web_search(config.web_search.clone())
        .with_diagnostics(config.diagnostics.clone())
        .with_ssh(orangu::ssh::SshSessions::for_mode(config.ssh, None))
        .with_shell(config.shell, None)
        .with_llms(config.llms.clone())
        .with_subagent_depth(config.subagent_depth);
        let (tools, agent_prompt) = match orangu::agents::custom::main_agent() {
            Some(name) => orangu::subagents::as_main_agent(tools, name)?,
            None => (tools, String::new()),
        };
        let skills = orangu::skills::SkillRegistry::discover(&workspace);
        // Skills load through `use_skill`, user skills included.
        let tools = tools.with_skills(std::sync::Arc::new(skills.clone()));
        let tools = tools.with_knowledge(std::sync::Arc::new(
            orangu::knowledge::KnowledgeRegistry::discover(&workspace, &config.knowledge),
        ));

        // The same system prompt the interactive client builds for a tab.
        let mut system = system_prompt(&profile, None).to_string();
        let index = skills.system_prompt_index();
        if !index.is_empty() {
            system.push_str("\n\n");
            system.push_str(&index);
        }
        system.push_str(&orangu::config::load_agents_instructions(&workspace));
        system.push_str(&agent_prompt);
        if !mcp.instructions().is_empty() {
            system.push_str("\n\n");
            system.push_str(&mcp.instructions());
        }

        let definitions = tools.definitions();
        let tools_bytes = serde_json::to_string(&definitions).map_or(0, |json| json.len());
        console.note(&format!(
            "server {server} ({}) model {} — workspace {}",
            profile.endpoint,
            profile.model,
            workspace.display()
        ));
        console.note(&format!(
            "sending {} chars of system prompt and {} tool definitions ({tools_bytes} chars)",
            system.chars().count(),
            definitions.len(),
        ));

        Ok(Self {
            config,
            config_path,
            workspace,
            quiet,
            server,
            profile,
            tools,
            skills,
            session: ChatSession::new(&system),
            ask_approval: false,
        })
    }

    pub(crate) async fn run(&mut self, input: &str) -> Result<()> {
        let console = Console { quiet: self.quiet };

        // Anything orangu answers on its own is answered here, before a single
        // byte goes to the server.
        let (prompt, after_turn) = match run_local_command(
            input,
            LocalRun {
                config: &self.config,
                config_path: &self.config_path,
                workspace: &self.workspace,
                server: &self.server,
                profile: &self.profile,
                tools: &self.tools,
                skills: &self.skills,
                console,
            },
        )
        .await?
        {
            Resolution::Handled => return Ok(()),
            Resolution::Prompt(text) => (text, None),
            Resolution::PromptThen(text, step) => (text, Some(step)),
        };
        let prompt = orangu::subagents::with_agent_mentions(&prompt, &self.tools);

        let http_client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?;
        let is_coordinator = is_active_connection_a_coordinator(
            &http_client,
            &self.config,
            &self.server,
            Some(&self.profile.endpoint),
        )
        .await;
        // Resolve the candidate without loading an embedding model for every
        // ordinary one-shot prompt. The tool's first request checks capability.
        let embeddings_server = if is_coordinator {
            Some(self.server.clone())
        } else {
            self.config.embeddings_server()
        };
        self.tools.configure_semantic_search(
            embeddings_server
                .as_ref()
                .and_then(|name| self.config.llms.get(name)),
            is_coordinator,
            self.config.compile_workers,
            self.config.semantic_budget_tokens,
        )?;

        let ask_approval = self.ask_approval;
        let tools_for_approval = &self.tools.clone();
        let metrics = Arc::new(Mutex::new(StreamMetrics::default()));
        let collected = Arc::clone(&metrics);
        let started = Instant::now();
        let mut first_delta: Option<std::time::Duration> = None;

        let result = self
            .session
            .prompt(
                &prompt,
                &self.profile,
                &self.tools,
                |delta| {
                    if first_delta.is_none() {
                        first_delta = Some(started.elapsed());
                    }
                    console.delta(delta);
                },
                move |update| {
                    if let Ok(mut state) = collected.lock() {
                        state.merge(update);
                    }
                },
                |_running| {},
                |tool_call| {
                    console.note(&format!("[tool] {}", tool_call.function.name));
                },
                |tool_call| {
                    if ask_approval {
                        ask_tool_approval(tool_call, tools_for_approval)
                    } else {
                        orangu::session::ToolApproval::Deny(None)
                    }
                },
            )
            .await;

        console.delta("\n");
        let elapsed = started.elapsed();
        let metrics = metrics.lock().ok().map(|state| state.clone());
        report_timings(console, elapsed, first_delta, metrics.as_ref());

        let answer = result?;
        // The command's own tail, once the model has answered — a failure
        // here is the one-shot's failure, so a script sees it.
        if let Some(step) = after_turn {
            console.block(&run_after_turn(step, &self.workspace, &answer)?);
        }
        Ok(())
    }
}

/// What the local-command path needs that the run loop would normally hold in
/// its own locals.
struct LocalRun<'a> {
    config: &'a ClientAppConfiguration,
    config_path: &'a Path,
    workspace: &'a Path,
    /// The configured server section the one-shot runs against.
    server: &'a str,
    profile: &'a LlmConfiguration,
    tools: &'a ToolExecutor,
    skills: &'a SkillRegistry,
    console: Console,
}

/// Offer the `-p` text to the interactive dispatcher and, when it is a command,
/// run it here. Returns the text to send to the model when it is not.
async fn run_local_command(input: &str, run: LocalRun<'_>) -> Result<Resolution> {
    let profile = run.profile;

    if let Some(command) = parse_local_command(input)
        && let Some(reason) = session_only_reason(&command)
    {
        return Err(anyhow!("'{}' {reason}", input.trim()));
    }
    let review_options = match parse_local_command(input) {
        Some(LocalCommand::AutoReview(_, _, _, options)) => {
            crate::terminal::set_headless();
            Some(options)
        }
        _ => None,
    };
    discard_old_review(input)?;

    // `/search` is the one command that needs a resolved embeddings connection,
    // so the probes it costs stay off the path of every other one.
    let endpoint = normalized_openai_endpoint(&profile.endpoint);
    let (is_coordinator, embeddings_server) =
        if matches!(parse_local_command(input), Some(LocalCommand::Search(_))) {
            let http_client = reqwest::Client::builder()
                .timeout(Duration::from_secs(3))
                .build()?;
            let is_coordinator = is_active_connection_a_coordinator(
                &http_client,
                run.config,
                run.server,
                Some(&endpoint),
            )
            .await;
            let embeddings = detect_embeddings_server(run.config, run.server, is_coordinator).await;
            (is_coordinator, embeddings)
        } else {
            (false, String::new())
        };

    let mut active_model = run.server.to_string();
    let mut active_model_id = profile.model.clone();
    let mut current_endpoint = Some(endpoint);
    // A command's LLM context (the `/diff` output a follow-up question would
    // build on, say) has nowhere to go in a one-shot: there is no next turn.
    let mut session = ChatSession::new("");
    let mut detect_model = false;
    let forge = Forge::from_platform(&run.config.platform);
    let session_dir = absent_session_dir();

    let outcome = handle_command(
        input,
        CommandState {
            active_model: &mut active_model,
            active_model_id: &mut active_model_id,
            current_endpoint: &mut current_endpoint,
            session: &mut session,
            detect_model: &mut detect_model,
        },
        CommandContext {
            startup_model: run.server,
            startup_endpoint: &profile.endpoint,
            llms: &run.config.llms,
            tools: run.tools,
            workspace: run.workspace,
            session_dir: &session_dir,
            embeddings_server: &embeddings_server,
            is_coordinator,
            usage_stats: &UsageStats::new(),
            // Empty means "not detected": `/model` reports the configured id
            // rather than a server's list, which a one-shot never fetches.
            available_models: &[],
            virtual_width: current_terminal_width(),
            auto_rebase: run.config.auto_rebase,
            auto_squash: run.config.auto_squash,
            merge_commit: run.config.merge_commit,
            compile_workers: run.config.compile_workers,
            compression: run.config.compression,
            terminal: &run.config.terminal,
            forge,
            review_reports: ReviewReports::default(),
            skills: run.skills,
            semantic_budget_tokens: run.config.semantic_budget_tokens,
            config_path: run.config_path,
        },
    )?;

    if let CommandOutcome::AutoReview(launch) = outcome {
        return run_headless_auto_review(launch, &review_options.unwrap_or_default(), forge, &run)
            .await;
    }
    if let Some(options) = &review_options
        && matches!(outcome, CommandOutcome::Output(_))
    {
        let report = ReviewReport::nothing_to_review(options.base, head_commit(run.workspace));
        write_review_json(options, &report)?;
    }

    run_outcome(
        outcome,
        input,
        run.workspace,
        &active_model_id,
        forge,
        run.console,
    )
    .await
}

/// `/auto_review` with no terminal: the unattended run `/schedule` already
/// uses, drawing nothing, with the report's Markdown on stdout. A rejected
/// patch fails the run, so a CI job can gate on the exit code.
async fn run_headless_auto_review(
    launch: ReviewLaunch,
    options: &AutoReviewOptions<'_>,
    forge: Forge,
    run: &LocalRun<'_>,
) -> Result<Resolution> {
    let head = head_commit(run.workspace);
    let pull_request = match options.comment {
        None => None,
        Some(_) if forge != Forge::GitHub => {
            return Err(anyhow!("--comment supports only GitHub for now"));
        }
        Some(number) => {
            let repo_root = discover_git_root(run.workspace)
                .ok_or_else(|| anyhow!("--comment needs a Git repository"))?;
            let head = head.clone().ok_or_else(|| anyhow!("HEAD has no commit"))?;
            check_pull_request(
                &mut GhCli {
                    repo_root: &repo_root,
                },
                &repo_root,
                number,
                &head,
            )?;
            Some((number, repo_root, head))
        }
    };
    let endpoint = normalized_openai_endpoint(&run.profile.endpoint);
    let http_client = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()?;
    let is_coordinator =
        is_active_connection_a_coordinator(&http_client, run.config, run.server, Some(&endpoint))
            .await;
    let profile = review_prompt_profile(
        run.config,
        run.server,
        &run.profile.model,
        &endpoint,
        is_coordinator,
    )
    .ok_or_else(|| anyhow!("unknown server '{}'", run.server))?;
    // Nothing is drawn; the size only feeds the layout code the run shares
    // with the terminal interface.
    let mut viewport = ViewportState::new(run.config.width, 120, 40);
    let chrome = ReviewChrome {
        current_model: orangu::tui::display_model_name(is_coordinator, &run.profile.model),
        prompt_branch: None,
        pending_count: 0,
        skills: run.skills,
        word_wrap: run.config.word_wrap,
    };
    let state = run_auto_review_mode(
        launch,
        &profile,
        &mut UsageStats::new(),
        &mut viewport,
        chrome,
        run.workspace,
        &run.config.terminal,
        run.config.feedback,
        run.config.compression,
        run.config.diff_file_cap,
        run.tools.compression_metrics.clone(),
        run.tools.compression_store.clone(),
        run.skills,
        orangu::llm::SlotRegistry::default(),
        run.tools.graph_store.clone(),
        run.tools.graph_status.clone(),
        true,
        &mut |_| {},
    )
    .await?;

    let (_, markdown) = auto_review_exit_output(&state);
    run.console.block(&markdown);
    let report = ReviewReport::new(&state, options.base, head);
    write_review_json(options, &report)?;
    // With no file reviewed there is nothing worth a comment.
    if let Some((number, repo_root, head)) = pull_request
        && report.not_reviewed() < report.files.len()
    {
        publish_review(
            &mut GhCli {
                repo_root: &repo_root,
            },
            number,
            &head,
            &report,
        )?;
        run.console
            .note(&format!("commented on pull request #{number}"));
    }
    match report.verdict {
        ReviewVerdict::Approved => Ok(Resolution::Handled),
        ReviewVerdict::Rejected => Err(PatchRejected.into()),
        ReviewVerdict::Incomplete if report.not_reviewed() == 0 => {
            Err(anyhow!("the pass over the whole change failed"))
        }
        ReviewVerdict::Incomplete => Err(anyhow!(
            "{} of {} files not reviewed",
            report.not_reviewed(),
            report.files.len()
        )),
    }
}

fn head_commit(workspace: &Path) -> Option<String> {
    git_commit_id(&discover_git_root(workspace)?, "HEAD")
}

fn write_review_json(options: &AutoReviewOptions<'_>, report: &ReviewReport) -> Result<()> {
    let Some(path) = options.json else {
        return Ok(());
    };
    std::fs::write(path, serde_json::to_string_pretty(report)? + "\n")
        .with_context(|| format!("failed to write {path}"))
}

/// `-p` keeps no session on disk, so there is no directory for the per-session
/// settings a few commands persist. Those commands are refused before dispatch
/// (see [`session_only_reason`]); this path only satisfies [`CommandContext`],
/// and deliberately names a directory that is never created — a write to it
/// fails, and every such write is already ignored.
fn absent_session_dir() -> PathBuf {
    std::env::temp_dir().join("orangu-oneshot-no-session")
}

/// Commands whose whole effect is on the running session — the connection, the
/// active server or model, the theme, the prompt mode, or the verbosity. A one-shot exits the
/// moment the command is done, so running them would change nothing anyone
/// could see; say that instead of reporting a silent success.
fn session_only_reason(command: &LocalCommand<'_>) -> Option<&'static str> {
    match command {
        LocalCommand::Disconnect | LocalCommand::Reload => {
            Some("only changes the running session, which -p does not keep")
        }
        LocalCommand::SetModelId(_) | LocalCommand::SetServer(_) => Some(
            "only changes the running session, which -p does not keep; \
             select the server in orangu.conf, or pass --config",
        ),
        // A bare `/theme` lists the themes instead of setting one, so it is
        // left to run.
        LocalCommand::SetTheme(name) if !name.trim().is_empty() => {
            Some("only changes the running session's theme; -p renders no interface")
        }
        // A bare `/license` reports the licence in force, which is a
        // perfectly good thing to ask a one-shot; setting one is not, because
        // the choice is remembered *per session* and `-p` keeps none.
        LocalCommand::License(args) if !args.trim().is_empty() => Some(
            "only changes the running session's licence, which -p does not keep; \
             the workspace's own licence is what a one-shot writes",
        ),
        LocalCommand::SetVerbosity(_) | LocalCommand::Mode(_) => {
            Some("only changes the running session's system prompt, which -p does not keep")
        }
        _ => None,
    }
}

/// Reject an explicit workflow slash command when its failure can be known
/// before configuration is loaded or a job starts. Unknown names may still be
/// workspace skills, so discovery is part of this otherwise static check.
pub(crate) fn validate_workflow_input(input: &str, skills: &SkillRegistry) -> Result<()> {
    let input = input.trim();
    if !input.starts_with('/') {
        return Ok(());
    }

    let Some(command) = parse_local_command(input) else {
        let name = input[1..]
            .split_once(char::is_whitespace)
            .map_or(&input[1..], |(name, _)| name);
        if !name.is_empty() && skills.find(name).is_some() {
            return Ok(());
        }
        return Err(anyhow!(
            "unknown command or workspace skill '{input}'; use /help to see available commands"
        ));
    };

    if let Some(reason) = session_only_reason(&command) {
        return Err(anyhow!("'{input}' {reason}"));
    }
    if terminal_only(&command) {
        return Err(anyhow!(
            "'{input}' needs the terminal interface and cannot run in a workflow"
        ));
    }
    if let LocalCommand::AutoReview(_, _, _, options) = &command
        && let Some(error) = &options.error
    {
        return Err(anyhow!("'{input}': {error}"));
    }
    if invalid_static_arguments(&command) {
        return Err(anyhow!("'{input}' has missing or invalid arguments"));
    }
    if matches!(
        command,
        LocalCommand::Export(
            ExportTarget::Console | ExportTarget::Review | ExportTarget::AutoReview
        )
    ) {
        return Err(anyhow!(
            "'{input}' exports interactive session state that a workflow does not have"
        ));
    }

    Ok(())
}

fn terminal_only(command: &LocalCommand<'_>) -> bool {
    matches!(
        command,
        LocalCommand::Restart
            | LocalCommand::Review
            | LocalCommand::Manual
            | LocalCommand::Clear
            | LocalCommand::Copy(_)
            | LocalCommand::Quit
            | LocalCommand::Session(Some(_))
            | LocalCommand::Workspace(Some(_))
            | LocalCommand::CreateWorkspace(_)
            | LocalCommand::DeleteWorkspace
            | LocalCommand::PendingList
            | LocalCommand::PendingDelete(Some(_))
    )
}

fn invalid_static_arguments(command: &LocalCommand<'_>) -> bool {
    matches!(
        command,
        LocalCommand::ShowFile(path) if path.trim().is_empty()
    ) || matches!(
        command,
        LocalCommand::OpenFile(path) if path.trim().is_empty()
    ) || matches!(
        command,
        LocalCommand::Grep(None)
            | LocalCommand::Infill(None)
            | LocalCommand::Search(None)
            | LocalCommand::Pull(None)
            | LocalCommand::Comment(None)
            | LocalCommand::CommentAll(None)
            | LocalCommand::Close(None)
            | LocalCommand::Issue(None)
            | LocalCommand::IssueCreate(None)
            | LocalCommand::GetComments(None)
            | LocalCommand::Merge(None)
            | LocalCommand::Restore(None)
            | LocalCommand::CreateFile(None)
            | LocalCommand::DeleteFile(None)
            | LocalCommand::MoveFile(None)
            | LocalCommand::Convert(None)
            | LocalCommand::CreateDirectory(None)
            | LocalCommand::MoveDirectory(None)
            | LocalCommand::DeleteDirectory(None)
            | LocalCommand::CherryPick(None)
            | LocalCommand::Revert(None)
            | LocalCommand::Commit(None)
            | LocalCommand::Amend(None)
            | LocalCommand::Prune(None)
            | LocalCommand::Shell(None)
            | LocalCommand::PendingDelete(None)
            | LocalCommand::Mcp(McpSubcommand::Usage)
    )
}

/// Carry out what the dispatcher decided, printing to stdout instead of to the
/// output window.
async fn run_outcome(
    outcome: CommandOutcome,
    input: &str,
    workspace: &Path,
    model_id: &str,
    forge: Forge,
    console: Console,
) -> Result<Resolution> {
    match outcome {
        CommandOutcome::Unhandled => Ok(Resolution::Prompt(input.to_string())),
        CommandOutcome::SkillInvoked { prompt, .. } => Ok(Resolution::Prompt(prompt)),
        CommandOutcome::ModelPrompt(prompt) => Ok(Resolution::Prompt(prompt)),
        CommandOutcome::ModelPromptThen { prompt, then } => {
            Ok(Resolution::PromptThen(prompt, then))
        }
        CommandOutcome::Quiet => Ok(Resolution::Handled),
        CommandOutcome::Output(text)
        | CommandOutcome::MarkdownOutput(text)
        | CommandOutcome::OutputWithLlmContext { display: text, .. }
        | CommandOutcome::WideOutputWithLlmContext { display: text, .. } => {
            console.block(&text);
            Ok(Resolution::Handled)
        }
        // A failed command exits non-zero, so `orangu -p` composes in a script
        // the way any other command-line tool does.
        CommandOutcome::OutputError(message) => Err(anyhow!("{}", message.trim_end())),
        CommandOutcome::Blocking(work) => {
            // Off the runtime's thread: the work may drive a future of its own.
            console.block(&tokio::task::spawn_blocking(work).await??);
            Ok(Resolution::Handled)
        }
        CommandOutcome::Streaming(work, _control) => {
            // Off-thread so a long `/shell` or `/build` prints as it goes
            // rather than all at once at the end. Cancellation is the terminal's
            // job here (Ctrl-C ends the process), so the control is unused.
            let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel::<String>();
            let handle = tokio::task::spawn_blocking(move || work(sender));
            while let Some(line) = receiver.recv().await {
                console.line(&line);
            }
            handle.await??;
            Ok(Resolution::Handled)
        }
        CommandOutcome::Duplicates(threshold) => {
            console.block(&run_duplicates_scan(workspace, threshold)?.to_console());
            Ok(Resolution::Handled)
        }
        CommandOutcome::Export(target) => {
            let path = export_path(target, workspace, model_id, forge)?;
            console.block(&format!("Exported to {}", path.display()));
            Ok(Resolution::Handled)
        }
        CommandOutcome::Review(_)
        | CommandOutcome::AutoReview(_)
        | CommandOutcome::Manual
        | CommandOutcome::Cleared
        | CommandOutcome::Copy(_)
        | CommandOutcome::Quit
        | CommandOutcome::Restart
        | CommandOutcome::SwitchSession(_)
        | CommandOutcome::SwitchWorkspace(_)
        | CommandOutcome::SwitchWorkspaceTab(_)
        | CommandOutcome::ChangeWorkspace(_)
        | CommandOutcome::OpenWorkspaceTab(_)
        | CommandOutcome::CloseWorkspaceTab
        | CommandOutcome::PendingList
        | CommandOutcome::PendingDelete(_) => Err(anyhow!(
            "'{}' needs the terminal interface; run orangu without -p",
            input.trim()
        )),
    }
}

/// Write the requested export and return the file it landed in. The targets a
/// one-shot cannot serve are the ones that export something the session
/// accumulated: the console window, and a review report.
fn export_path(
    target: ExportTarget,
    workspace: &Path,
    model_id: &str,
    forge: Forge,
) -> Result<PathBuf> {
    match target {
        ExportTarget::Pr => {
            let prs = fetch_pull_request_details(workspace, forge)?;
            export::export_pr(workspace, &prs, model_id)
        }
        ExportTarget::Issue => {
            let issues = fetch_issue_details(workspace, forge)?;
            export::export_issue(workspace, &issues, model_id)
        }
        ExportTarget::Statistics(total) => export::export_statistics(workspace, model_id, total),
        ExportTarget::Duplicates => {
            let report = run_duplicates_scan(workspace, orangu::duplicates::DEFAULT_THRESHOLD)?;
            export::export_duplicates(workspace, &report, model_id)
        }
        ExportTarget::Console => Err(anyhow!(
            "There is no console output to export with -p; /export console \
             writes the interactive output window"
        )),
        ExportTarget::Review | ExportTarget::AutoReview => Err(anyhow!(
            "There is no review to export with -p; /review and /auto_review \
             need the terminal interface"
        )),
    }
}

/// The line that makes a slow answer diagnosable: how long the server spent on
/// the prompt (and how much of it came from its KV cache) against how long it
/// spent generating.
fn report_timings(
    console: Console,
    elapsed: std::time::Duration,
    first_delta: Option<std::time::Duration>,
    metrics: Option<&StreamMetrics>,
) {
    let mut parts = vec![format!("total {:.1}s", elapsed.as_secs_f64())];
    if let Some(first) = first_delta {
        parts.push(format!("first token {:.1}s", first.as_secs_f64()));
    }
    if let Some(progress) = metrics.and_then(|m| m.prompt_progress.as_ref()) {
        parts.push(format!(
            "prompt {} tokens ({} cached) in {:.1}s",
            progress.total,
            progress.cache,
            progress.time_ms as f64 / 1000.0
        ));
    }
    if let Some(rate) = metrics.and_then(|m| m.prompt_per_second) {
        parts.push(format!("prefill {rate:.1} t/s"));
    }
    if let Some(rate) = metrics.and_then(|m| m.predicted_per_second) {
        parts.push(format!("decode {rate:.1} t/s"));
    }
    console.note(&format!("[{}]", parts.join(" | ")));
    // Its own line, above the rates rather than inside them: this is not a
    // measurement of the turn, it is a warning that the answer above is not
    // the whole answer — and if what was cut off was a tool call, the call
    // never closed, so nothing ran and nothing was written.
    if let Some(notice) = metrics.and_then(|m| m.cut_off_notice()) {
        console.note(&format!("[{notice}]"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The refusal decision as `-p` makes it: parse the typed line first, so a
    /// change in what a line parses to shows up here.
    fn reason_for(input: &str) -> Option<&'static str> {
        session_only_reason(&parse_local_command(input).expect("a local command"))
    }

    #[test]
    fn a_review_without_a_verdict_is_told_apart_from_a_rejection() {
        let rejected = mark_not_completed(PatchRejected.into());
        assert!(!rejected.is::<ReviewNotCompleted>());
        let failed = mark_not_completed(anyhow!("server unreachable"));
        assert!(failed.is::<ReviewNotCompleted>());
        assert!(format!("{failed:#}").contains("server unreachable"));
    }

    #[test]
    fn a_workflow_refuses_bad_auto_review_options() {
        let skills = SkillRegistry::default();
        for input in ["/auto_review --comment 0", "/auto_review --nope 1"] {
            assert!(validate_workflow_input(input, &skills).is_err(), "{input}");
        }
        assert!(validate_workflow_input("/auto_review --comment 1", &skills).is_ok());
    }

    #[test]
    fn an_old_review_report_is_removed() {
        let dir = tempfile::tempdir().expect("dir");
        let path = dir.path().join("review.json");
        let prompt = format!("/auto_review --json {}", path.display());
        std::fs::write(&path, "{}").expect("write");
        discard_old_review("/status").expect("another command");
        assert!(path.exists());
        discard_old_review(&prompt).expect("remove");
        assert!(!path.exists());
        discard_old_review(&prompt).expect("nothing to remove");
        assert!(
            discard_old_review(&format!("/auto_review --json {}", dir.path().display())).is_err()
        );
    }

    #[test]
    fn session_only_commands_are_refused_by_name() {
        for input in [
            "/disconnect",
            "/reload",
            "/model gemma",
            "/server llama",
            "/theme dark",
            "/license MIT",
            "/verbosity terse",
            "/verbosity",
            "/developer",
            "/committer",
        ] {
            assert!(reason_for(input).is_some(), "{input} should be refused");
        }
    }

    #[test]
    fn commands_that_do_something_outside_the_session_run() {
        // A bare `/theme` lists the available themes instead of setting one,
        // and `/model`/`/server` without an argument only report.
        for input in [
            "/theme",
            "/license",
            "/model",
            "/server",
            "/status",
            "/export pr",
            "/export issue",
            "/help",
            "/diff",
            "/usage",
        ] {
            assert!(reason_for(input).is_none(), "{input} should run");
        }
    }

    #[tokio::test]
    async fn text_the_dispatcher_does_not_claim_goes_to_the_model() {
        let resolution = run_outcome(
            CommandOutcome::Unhandled,
            "explain the prefill path",
            Path::new("."),
            "gemma",
            Forge::GitHub,
            Console { quiet: false },
        )
        .await
        .expect("unhandled input resolves");

        match resolution {
            Resolution::Prompt(prompt) => assert_eq!(prompt, "explain the prefill path"),
            _ => panic!("expected the prompt to reach the model"),
        }
    }

    #[tokio::test]
    async fn a_skill_invocation_sends_its_expansion() {
        let resolution = run_outcome(
            CommandOutcome::SkillInvoked {
                name: "code-review".to_string(),
                prompt: "Review focus: auth".to_string(),
            },
            "/code-review auth",
            Path::new("."),
            "gemma",
            Forge::GitHub,
            Console { quiet: false },
        )
        .await
        .expect("a skill resolves");

        match resolution {
            Resolution::Prompt(prompt) => assert_eq!(prompt, "Review focus: auth"),
            _ => panic!("expected the skill prompt to reach the model"),
        }
    }

    #[tokio::test]
    async fn an_interactive_outcome_is_refused_rather_than_dropped() {
        let error = run_outcome(
            CommandOutcome::Manual,
            "/manual",
            Path::new("."),
            "gemma",
            Forge::GitHub,
            Console { quiet: false },
        )
        .await
        .expect_err("the manual needs a terminal");

        assert!(
            error.to_string().contains("needs the terminal interface"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_failed_command_is_an_error_not_a_printed_line() {
        let error = run_outcome(
            CommandOutcome::OutputError("Unknown command '/bogus'.".to_string()),
            "/bogus",
            Path::new("."),
            "gemma",
            Forge::GitHub,
            Console { quiet: false },
        )
        .await
        .expect_err("a failed command exits non-zero");

        assert!(error.to_string().contains("/bogus"), "{error}");
    }

    #[test]
    fn exports_of_session_state_say_why_they_cannot_run() {
        for target in [
            ExportTarget::Console,
            ExportTarget::Review,
            ExportTarget::AutoReview,
        ] {
            let error = export_path(target, Path::new("."), "gemma", Forge::GitHub)
                .expect_err("nothing to export");
            assert!(error.to_string().contains("-p"), "{error}");
        }
    }
}
