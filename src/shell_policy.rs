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

//! Whether and how a shell command the model wrote may run
//! (`[orangu].shell`).
//!
//! Every command of `run_shell_command` passes [`ShellPolicy::admit`], in
//! the main conversation and in subagents alike: it runs at once (`auto`),
//! after the user agreed (`prompt`), inside bubblewrap (`sandbox`), or not
//! at all (`deny`). Where the policy wants an answer and nobody can give one,
//! the command is refused.

use crate::config::{ShellConfig, ShellMode};
use anyhow::{Result, anyhow};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// The program that builds the sandbox.
const BWRAP: &str = "bwrap";

/// What `t` at an approval prompt allows for the rest of the session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Grant {
    /// Every command made only of these, each a program with, where it has
    /// one, its subcommand: `cargo test`, `rg`.
    Prefixes(Vec<String>),
    /// Exactly this command line.
    Exact(String),
}

/// A command waiting for the user's answer.
#[derive(Clone, Debug)]
pub struct ShellRequest {
    pub command: String,
    pub cwd: PathBuf,
    /// Who wants to run it, when it is not the main conversation: a
    /// subagent's name.
    pub agent: Option<String>,
    /// What [`ShellAnswer::Session`] would allow.
    pub grant: Grant,
    /// Why the command would run outside the sandbox `shell = sandbox` asks
    /// for.
    pub unsandboxed: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ShellAnswer {
    Once,
    /// This command, and what its [`Grant`] covers from now on.
    Session,
    /// Refused, with the user's reason for the model when they gave one.
    Deny(Option<String>),
}

/// Who answers for the user. A dropped sender reads as a refusal.
pub trait ShellApprover: Send + Sync {
    fn ask(&self, request: ShellRequest) -> tokio::sync::oneshot::Receiver<ShellAnswer>;
}

/// How an admitted command runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// With the user's own rights.
    Direct,
    Sandboxed,
}

/// One conversation's shell policy, shared with its subagents.
pub struct ShellPolicy {
    config: ShellConfig,
    approver: Option<Arc<dyn ShellApprover>>,
    /// Command prefixes and whole command lines allowed for this session.
    grants: Mutex<BTreeSet<String>>,
    /// Holds questions to one at a time, so an answer that allows more is
    /// known before the next one is asked.
    asking: tokio::sync::Mutex<()>,
    /// Why there is no sandbox here, tried once.
    sandbox: OnceLock<std::result::Result<(), String>>,
}

impl Default for ShellPolicy {
    fn default() -> Self {
        Self::new(ShellConfig::default(), None)
    }
}

impl ShellPolicy {
    /// `approver` is whoever can answer for the user, if anyone.
    pub fn new(config: ShellConfig, approver: Option<Arc<dyn ShellApprover>>) -> Self {
        Self {
            config,
            approver,
            grants: Mutex::default(),
            asking: tokio::sync::Mutex::new(()),
            sandbox: OnceLock::new(),
        }
    }

    pub fn config(&self) -> ShellConfig {
        self.config
    }

    /// Whether any command could run here: not with `deny`, nor where an
    /// answer is needed and nobody can give it.
    pub fn offered(&self) -> bool {
        match self.config.mode {
            ShellMode::Auto => true,
            ShellMode::Deny => false,
            ShellMode::Prompt => self.approver.is_some(),
            ShellMode::Sandbox => self.approver.is_some() || self.sandbox().is_ok(),
        }
    }

    /// What the tool's description adds about how its commands run.
    pub fn description(&self) -> &'static str {
        if self.config.mode != ShellMode::Sandbox || self.sandbox().is_err() {
            return "";
        }
        if self.config.network {
            " It runs in a sandbox: only the workspace, without its .git, and a private /tmp are \
             writable."
        } else {
            " It runs in a sandbox: only the workspace, without its .git, and a private /tmp are \
             writable, and there is no network."
        }
    }

    /// Decides whether `command` may run in `cwd`, asking the user where the
    /// policy says so.
    pub async fn admit(&self, command: &str, cwd: &Path, agent: Option<&str>) -> Result<Admission> {
        let unsandboxed = match self.config.mode {
            ShellMode::Auto => return Ok(Admission::Direct),
            ShellMode::Deny => {
                return Err(anyhow!("shell commands are off ([orangu].shell = deny)"));
            }
            ShellMode::Prompt => None,
            ShellMode::Sandbox => match self.sandbox() {
                Ok(()) => return Ok(Admission::Sandboxed),
                Err(reason) => Some(reason.to_string()),
            },
        };
        let Some(approver) = &self.approver else {
            return Err(match unsandboxed {
                Some(reason) => anyhow!(
                    "the command was not run: [orangu].shell = sandbox, and there is no sandbox \
                     here ({reason})"
                ),
                None => anyhow!(
                    "the command was not run: [orangu].shell = prompt, and nobody can be asked here"
                ),
            });
        };
        let _asking = self.asking.lock().await;
        if self.granted(command) {
            return Ok(Admission::Direct);
        }
        let grant = grant_for(command);
        let answer = approver
            .ask(ShellRequest {
                command: command.to_string(),
                cwd: cwd.to_path_buf(),
                agent: agent.map(str::to_string),
                grant: grant.clone(),
                unsandboxed,
            })
            .await
            .unwrap_or(ShellAnswer::Deny(None));
        match answer {
            ShellAnswer::Once => Ok(Admission::Direct),
            ShellAnswer::Session => {
                if let Ok(mut grants) = self.grants.lock() {
                    match grant {
                        Grant::Prefixes(prefixes) => grants.extend(prefixes),
                        Grant::Exact(line) => {
                            grants.insert(line);
                        }
                    }
                }
                Ok(Admission::Direct)
            }
            ShellAnswer::Deny(reason) => Err(
                match reason
                    .as_deref()
                    .map(str::trim)
                    .filter(|reason| !reason.is_empty())
                {
                    Some(reason) => anyhow!("the user denied this command: {reason}"),
                    None => anyhow!("the user denied this command"),
                },
            ),
        }
    }

    fn granted(&self, command: &str) -> bool {
        self.grants.lock().is_ok_and(|grants| {
            grants.contains(command.trim())
                || match grant_for(command) {
                    Grant::Prefixes(prefixes) => {
                        prefixes.iter().all(|prefix| grants.contains(prefix))
                    }
                    Grant::Exact(_) => false,
                }
        })
    }

    /// What was allowed for this session, sorted.
    pub fn grants(&self) -> Vec<String> {
        self.grants
            .lock()
            .map(|grants| grants.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Withdraws one grant; `false` when there was none by that name.
    pub fn revoke(&self, name: &str) -> bool {
        self.grants
            .lock()
            .is_ok_and(|mut grants| grants.remove(name.trim()))
    }

    /// Withdraws every grant; returns how many there were.
    pub fn clear(&self) -> usize {
        self.grants
            .lock()
            .map(|mut grants| std::mem::take(&mut *grants).len())
            .unwrap_or_default()
    }

    /// Whether the sandbox works here, or why it does not.
    pub fn sandbox(&self) -> std::result::Result<(), &str> {
        self.sandbox
            .get_or_init(probe_sandbox)
            .as_ref()
            .map(|_| ())
            .map_err(String::as_str)
    }

    /// The command that runs `program` in `cwd` as `admission` says; its
    /// arguments are the caller's to add.
    pub fn command(
        &self,
        admission: Admission,
        program: impl AsRef<std::ffi::OsStr>,
        workspace: &Path,
        cwd: &Path,
    ) -> Result<tokio::process::Command> {
        match admission {
            Admission::Direct => {
                let mut command = tokio::process::Command::new(program);
                command.current_dir(cwd);
                Ok(command)
            }
            Admission::Sandboxed => self.sandboxed(program.as_ref(), workspace, cwd),
        }
    }

    /// `workspace` writable, `/tmp` its own, the rest of the file system
    /// read-only.
    fn sandboxed(
        &self,
        program: &std::ffi::OsStr,
        workspace: &Path,
        cwd: &Path,
    ) -> Result<tokio::process::Command> {
        // The mounts are laid over each other by their real paths.
        let workspace = workspace.canonicalize()?;
        let cwd = cwd.canonicalize()?;
        if workspace.parent().is_none() {
            return Err(anyhow!(
                "the sandbox cannot confine a command to a workspace that is the whole file system"
            ));
        }
        let mut command = tokio::process::Command::new(BWRAP);
        command
            .args(BASE_ARGS)
            .args(sandbox_mounts(&workspace, self.config.network));
        if !self.config.network {
            command.arg("--unshare-net");
        }
        command.arg("--chdir").arg(cwd).arg("--").arg(program);
        command.env("TMPDIR", "/tmp");
        for name in SESSION_VARIABLES {
            command.env_remove(name);
        }
        Ok(command)
    }
}

/// The file system read-only, and none of the host's processes, sockets or
/// devices: the sockets under `/run` and `/tmp` (the session bus, container
/// engines, the display) would otherwise run programs outside.
const BASE_ARGS: &[&str] = &[
    "--ro-bind",
    "/",
    "/",
    "--dev",
    "/dev",
    "--proc",
    "/proc",
    "--tmpfs",
    "/tmp",
    "--tmpfs",
    "/run",
    "--unshare-pid",
    "--unshare-ipc",
    "--die-with-parent",
    "--new-session",
];

/// Parts of `/run` programs need: the system profile where a distribution
/// keeps it there.
const RUN_ENTRIES: &[&str] = &["/run/current-system"];

/// Where `/etc/resolv.conf` may point, for name lookups.
const RESOLVER_ENTRIES: &[&str] = &[
    "/run/systemd/resolve/resolv.conf",
    "/run/systemd/resolve/stub-resolv.conf",
    "/run/NetworkManager/resolv.conf",
    "/run/NetworkManager/no-stub-resolv.conf",
    "/run/resolvconf/resolv.conf",
];

/// They name sockets the sandbox leaves out.
const SESSION_VARIABLES: &[&str] = &[
    "DBUS_SESSION_BUS_ADDRESS",
    "XDG_RUNTIME_DIR",
    "SSH_AUTH_SOCK",
    "WAYLAND_DISPLAY",
    "DISPLAY",
];

/// The mounts over the read-only file system, in order.
fn sandbox_mounts(workspace: &Path, network: bool) -> Vec<std::ffi::OsString> {
    let mut mounts = Vec::new();
    let mut add = |kind: &str, path: &Path| {
        mounts.push(kind.into());
        mounts.push(path.into());
        if kind != "--tmpfs" {
            mounts.push(path.into());
        }
    };
    for entry in RUN_ENTRIES
        .iter()
        .chain(network.then_some(RESOLVER_ENTRIES).into_iter().flatten())
    {
        let entry = Path::new(entry);
        if entry.exists() {
            add("--ro-bind", entry);
        }
    }
    add("--bind", workspace);
    // Git runs programs its configuration and hooks name, and orangu runs
    // Git outside the sandbox. A mount of its own also keeps `.git` from
    // being renamed to make way for another.
    if let Ok(git) = workspace.join(".git").canonicalize() {
        add("--ro-bind", &git);
    }
    mounts
}

/// Starts an empty sandbox; the error is why that failed.
fn probe_sandbox() -> std::result::Result<(), String> {
    if !cfg!(target_os = "linux") {
        return Err("it needs bubblewrap, which runs on Linux only".to_string());
    }
    let output = std::process::Command::new(BWRAP)
        .args(BASE_ARGS)
        .args(["--unshare-net", "--", "true"])
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|err| match err.kind() {
            std::io::ErrorKind::NotFound => "bubblewrap (bwrap) is not installed".to_string(),
            _ => format!("bubblewrap did not start: {err}"),
        })?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    Err(format!(
        "bubblewrap does not work here: {}",
        stderr.lines().next().unwrap_or("no reason given").trim()
    ))
}

/// Programs whose first argument is a subcommand, so what is allowed is that
/// one subcommand.
const WITH_SUBCOMMANDS: &[&str] = &[
    "apt",
    "brew",
    "bun",
    "bundle",
    "cargo",
    "composer",
    "conda",
    "deno",
    "dnf",
    "docker",
    "dotnet",
    "flutter",
    "gem",
    "gh",
    "git",
    "glab",
    "go",
    "gradle",
    "helm",
    "just",
    "kubectl",
    "make",
    "mix",
    "mvn",
    "ninja",
    "npm",
    "pip",
    "pip3",
    "pnpm",
    "podman",
    "poetry",
    "rustup",
    "swift",
    "systemctl",
    "task",
    "terraform",
    "uv",
    "yarn",
    "zig",
];

/// Programs that run whatever their arguments say, so allowing them by name
/// would allow everything.
const RUNS_ANYTHING: &[&str] = &[
    ".", "ash", "awk", "bash", "builtin", "bunx", "busybox", "chroot", "command", "csh", "dash",
    "doas", "env", "eval", "exec", "find", "fish", "flock", "gawk", "ionice", "ksh", "lua", "nice",
    "node", "nohup", "npx", "nsenter", "parallel", "perl", "php", "pkexec", "pwsh", "python",
    "python2", "python3", "ruby", "sed", "setsid", "sh", "source", "ssh", "stdbuf", "strace", "su",
    "sudo", "tclsh", "time", "timeout", "unshare", "watch", "xargs", "zsh",
];

/// What allowing `command` for the session would cover: its programs, when
/// it is nothing but plain commands, else only the very same line.
fn grant_for(command: &str) -> Grant {
    let prefixes = if cfg!(windows) {
        // PowerShell reads a command line by other rules.
        None
    } else {
        simple_commands(command).and_then(|commands| {
            commands
                .iter()
                .map(|words| prefix_of(words))
                .collect::<Option<BTreeSet<_>>>()
        })
    };
    match prefixes {
        Some(prefixes) if !prefixes.is_empty() => Grant::Prefixes(prefixes.into_iter().collect()),
        _ => Grant::Exact(command.trim().to_string()),
    }
}

/// The program of one plain command, with its subcommand where it has them.
fn prefix_of(words: &[String]) -> Option<String> {
    let program = words.first()?;
    let name = program.rsplit('/').next()?;
    if name.is_empty()
        // `PATH=. cargo test` is not `cargo test`.
        || program.contains(['=', '*', '?', '[', '~', ' '])
        || RUNS_ANYTHING.contains(&name)
    {
        return None;
    }
    if !WITH_SUBCOMMANDS.contains(&name) {
        return Some(program.clone());
    }
    let Some(subcommand) = words.get(1) else {
        return Some(program.clone());
    };
    // An option first (`git -c alias.x=!sh x`) can change what the
    // subcommand means.
    let plain = subcommand.starts_with(|c: char| c.is_ascii_alphanumeric())
        && subcommand
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | ':' | '.'));
    plain.then(|| format!("{program} {subcommand}"))
}

/// Splits a command line into the plain commands `&&`, `||`, `;`, `|` and
/// line ends join, each as its words. `None` when it holds anything else the
/// shell would act on: an expansion, a redirection to a file, a group, a
/// background job.
fn simple_commands(line: &str) -> Option<Vec<Vec<String>>> {
    /// Redirections that write no file.
    const HARMLESS: &[&str] = &["2>&1", "2>/dev/null", "&>/dev/null", ">/dev/null"];

    let mut commands = Vec::new();
    let mut words: Vec<String> = Vec::new();
    let mut word: Option<String> = None;
    let mut rest = line;
    while let Some(c) = rest.chars().next() {
        if word.is_none()
            && let Some(redirection) = HARMLESS.iter().find(|r| rest.starts_with(**r))
        {
            let after = &rest[redirection.len()..];
            if after.is_empty() || after.starts_with([' ', '\t', '\n', ';', '|', '&']) {
                rest = after;
                continue;
            }
        }
        let mut taken = c.len_utf8();
        match c {
            ' ' | '\t' => words.extend(word.take()),
            '\n' | ';' | '|' | '&' => {
                if rest.starts_with("&&") || rest.starts_with("||") {
                    taken = 2;
                } else if c == '&' || rest.starts_with("|&") {
                    return None;
                }
                words.extend(word.take());
                if !words.is_empty() {
                    commands.push(std::mem::take(&mut words));
                }
            }
            '\'' => {
                let end = rest[1..].find('\'')?;
                word.get_or_insert_default().push_str(&rest[1..1 + end]);
                taken = end + 2;
            }
            '"' => {
                let end = rest[1..].find('"')?;
                let quoted = &rest[1..1 + end];
                if quoted.contains(['$', '`', '\\', '!']) {
                    return None;
                }
                word.get_or_insert_default().push_str(quoted);
                taken = end + 2;
            }
            '$' | '`' | '\\' | '<' | '>' | '(' | ')' | '{' | '}' | '#' | '!' => return None,
            c if c.is_control() => return None,
            c => word.get_or_insert_default().push(c),
        }
        rest = &rest[taken..];
    }
    words.extend(word);
    if !words.is_empty() {
        commands.push(words);
    }
    Some(commands)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scripted {
        answers: Mutex<Vec<ShellAnswer>>,
        asked: Mutex<Vec<ShellRequest>>,
    }

    impl Scripted {
        /// Gives `answers` in order, and none after that.
        fn new(answers: &[ShellAnswer]) -> Arc<Self> {
            let mut answers = answers.to_vec();
            answers.reverse();
            Arc::new(Self {
                answers: Mutex::new(answers),
                asked: Mutex::default(),
            })
        }

        fn asked(&self) -> Vec<String> {
            let asked = self.asked.lock().unwrap();
            asked.iter().map(|r| r.command.clone()).collect()
        }
    }

    impl ShellApprover for Scripted {
        fn ask(&self, request: ShellRequest) -> tokio::sync::oneshot::Receiver<ShellAnswer> {
            let (reply, answer) = tokio::sync::oneshot::channel();
            self.asked.lock().unwrap().push(request);
            if let Some(next) = self.answers.lock().unwrap().pop() {
                let _ = reply.send(next);
            }
            answer
        }
    }

    fn policy(mode: ShellMode, approver: Option<Arc<Scripted>>) -> ShellPolicy {
        ShellPolicy::new(
            ShellConfig {
                mode,
                network: false,
            },
            approver.map(|approver| approver as Arc<dyn ShellApprover>),
        )
    }

    async fn admit(policy: &ShellPolicy, command: &str) -> Result<Admission> {
        policy.admit(command, Path::new("/"), None).await
    }

    #[tokio::test]
    async fn auto_asks_nobody_and_deny_runs_nothing() {
        let auto = ShellPolicy::default();
        assert!(auto.offered());
        assert_eq!(auto.description(), "");
        assert_eq!(admit(&auto, "ls").await.unwrap(), Admission::Direct);

        let approver = Scripted::new(&[ShellAnswer::Once]);
        let deny = policy(ShellMode::Deny, Some(approver.clone()));
        assert!(!deny.offered());
        assert!(admit(&deny, "ls").await.is_err());
        assert!(approver.asked().is_empty());
    }

    #[tokio::test]
    async fn prompt_refuses_where_nobody_can_answer() {
        let policy = policy(ShellMode::Prompt, None);
        assert!(!policy.offered());
        let error = admit(&policy, "ls").await.unwrap_err().to_string();
        assert!(error.contains("nobody can be asked"), "{error}");
    }

    #[tokio::test]
    async fn prompt_follows_the_answers() {
        let approver = Scripted::new(&[
            ShellAnswer::Once,
            ShellAnswer::Deny(Some("use rg".to_string())),
            ShellAnswer::Session,
        ]);
        let policy = policy(ShellMode::Prompt, Some(approver.clone()));
        assert!(policy.offered());
        assert_eq!(
            admit(&policy, "cargo test").await.unwrap(),
            Admission::Direct
        );
        let error = admit(&policy, "cargo test").await.unwrap_err().to_string();
        assert_eq!(error, "the user denied this command: use rg");
        admit(&policy, "cargo test --lib").await.unwrap();
        // On Windows a grant is always the exact command line.
        let (granted, covered) = if cfg!(windows) {
            ("cargo test --lib", "cargo test --lib")
        } else {
            ("cargo test", "cargo test -q 2>&1")
        };
        assert_eq!(policy.grants(), [granted]);

        // Covered now, but nothing more than that; and no answer is a no.
        admit(&policy, covered).await.unwrap();
        assert_eq!(approver.asked().len(), 3);
        for other in ["cargo publish", "cargo test; rm -rf x", "cargo test > x"] {
            assert!(admit(&policy, other).await.is_err(), "{other}");
        }
        assert_eq!(approver.asked().len(), 6);

        assert!(policy.revoke(granted));
        assert!(!policy.revoke(granted));
        assert!(admit(&policy, granted).await.is_err());
        assert_eq!(policy.clear(), 0);
    }

    #[tokio::test]
    async fn a_line_with_more_than_plain_commands_is_allowed_only_as_it_is() {
        let line = "for f in *; do echo $f; done";
        let approver = Scripted::new(&[ShellAnswer::Session]);
        let policy = policy(ShellMode::Prompt, Some(approver.clone()));
        admit(&policy, line).await.unwrap();
        admit(&policy, line).await.unwrap();
        assert!(admit(&policy, "for f in *; do rm $f; done").await.is_err());
        assert_eq!(policy.grants(), [line]);
    }

    #[tokio::test]
    async fn without_a_sandbox_its_mode_asks_or_refuses() {
        let approver = Scripted::new(&[ShellAnswer::Once]);
        for approver in [None, Some(approver.clone())] {
            let policy = policy(ShellMode::Sandbox, approver.clone());
            policy.sandbox.set(Err("no bwrap".to_string())).unwrap();
            assert_eq!(policy.offered(), approver.is_some());
            assert_eq!(policy.description(), "");
            let answer = admit(&policy, "ls").await;
            assert_eq!(answer.is_ok(), approver.is_some());
            if let Err(error) = answer {
                assert!(error.to_string().contains("no bwrap"), "{error}");
            }
        }
        let asked = approver.asked.lock().unwrap();
        assert_eq!(asked[0].unsandboxed.as_deref(), Some("no bwrap"));
    }

    #[cfg(not(windows))]
    #[test]
    fn what_a_session_grant_covers() {
        let prefixes = |line: &str| match grant_for(line) {
            Grant::Prefixes(prefixes) => prefixes.join(","),
            Grant::Exact(exact) => {
                assert_eq!(exact, line.trim());
                "exact".to_string()
            }
        };
        for (line, expected) in [
            ("ls -la", "ls"),
            ("cargo test --lib 2>&1 | tail -20", "cargo test,tail"),
            ("cd sub && rg 'a|b;c' src || true", "cd,rg,true"),
            ("git diff HEAD~1 -- \"a b\"", "git diff"),
            ("grep -r x . 2>/dev/null", "grep"),
            ("./check.sh fast", "./check.sh"),
            ("npm run build:all\nls", "ls,npm run"),
            // Not their programs' to allow.
            ("git -c alias.x=!sh x", "exact"),
            ("sudo ls", "exact"),
            ("/bin/bash -c ls", "exact"),
            ("find . -delete", "exact"),
            ("X=1 cargo test", "exact"),
            // More than plain commands.
            ("echo $(rm x)", "exact"),
            ("echo \"$HOME\"", "exact"),
            ("echo `id`", "exact"),
            ("ls > out", "exact"),
            ("ls 2>/dev/nullx", "exact"),
            ("cat < in", "exact"),
            ("sleep 9 &", "exact"),
            ("(ls)", "exact"),
            ("{ ls; }", "exact"),
            ("l\\s", "exact"),
            ("echo 'open", "exact"),
            ("ls # note", "exact"),
            ("", "exact"),
        ] {
            assert_eq!(prefixes(line), expected, "{line}");
        }
    }

    /// Skipped where bubblewrap cannot run, as in some containers.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn the_sandbox_keeps_a_command_in_the_workspace() {
        let policy = policy(ShellMode::Sandbox, None);
        if let Err(reason) = policy.sandbox() {
            eprintln!("skipped: {reason}");
            return;
        }
        assert!(policy.offered());
        assert!(policy.description().contains("no network"));
        assert_eq!(admit(&policy, "ls").await.unwrap(), Admission::Sandboxed);

        let root = tempfile::tempdir().unwrap();
        let workspace = root.path().join("w");
        std::fs::create_dir_all(workspace.join(".git")).unwrap();
        std::fs::write(workspace.join(".git/config"), "[core]\n").unwrap();
        let run = async |line: &str| {
            policy
                .sandboxed("sh".as_ref(), &workspace, &workspace)
                .unwrap()
                .args(["-c", line])
                .output()
                .await
                .unwrap()
                .status
                .success()
        };
        assert!(run("echo x > inside && cat .git/config && echo x > /tmp/t").await);
        assert!(workspace.join("inside").exists());
        for refused in [
            "echo x > /etc/orangu-test",
            "echo x > .git/config",
            "echo x > .git/commondir",
            "mv .git other",
        ] {
            assert!(!run(refused).await, "{refused}");
        }
        let beside = root.path().join("beside");
        run(&format!("echo x > {}", beside.display())).await;
        assert!(!beside.exists());

        assert!(
            policy
                .sandboxed("sh".as_ref(), Path::new("/"), Path::new("/"))
                .is_err()
        );
    }
}
