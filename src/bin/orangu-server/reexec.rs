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

//! Loading a different model by replacing this process with a new one.
//!
//! The web console's model manager can load a model that isn't the one this
//! server started on. Rather than swapping the model *inside* the running
//! process, it `execve`s this binary again with the new model in `argv` —
//! which means the model is loaded by `main::prepare`, the same code that
//! already runs at startup, and there is never a second load path to keep in
//! step with it.
//!
//! Three properties make that a handover rather than a restart:
//!
//! - **The listening sockets survive.** Both are already bound before the
//!   exec, and their `FD_CLOEXEC` flag is cleared so they stay open across
//!   it; the new image picks them back up from their descriptors
//!   ([`INHERIT_FDS_VAR`]) instead of binding. The port is therefore never
//!   unbound, so nothing can take it in between and a client's next
//!   connection is simply queued in the listen backlog until the new image
//!   starts accepting.
//! - **The process identity survives.** `execve` replaces the image but
//!   keeps the pid, so a supervisor (systemd, a `--daemon` launcher, a shell
//!   job) goes on tracking the same process. A `--daemon` server stays
//!   detached, since the exec inherits its already-detached session.
//! - **A failed load falls back.** The previous model spec travels in
//!   [`FALLBACK_MODEL_VAR`]; if the new image can't load its model it execs
//!   once more with that, and only then gives up. Bounded to a single retry,
//!   so a genuinely broken pair can't loop.
//!
//! What does *not* survive is anything held only in memory: requests in
//! flight are cut off (which is why the handover refuses while any slot is
//! busy), and unsaved slot KV-caches are gone. Chat sessions are on disk and
//! come back untouched.
//!
//! Unix only — `execve` and descriptor inheritance have no Windows
//! equivalent here. [`supported`] says so, and the endpoint refuses rather
//! than pretending.

use anyhow::{Result, anyhow, bail};
use std::{
    ffi::OsString,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use crate::config::Role;

/// Names the already-bound listening sockets handed to the new image, as
/// `api:<fd>` or `api:<fd>,web:<fd>`. Read exactly once, at the top of
/// `main` (see [`take_inherited`]), and removed from the environment there
/// so nothing downstream — a child process, a second handover — can act on a
/// stale value.
pub const INHERIT_FDS_VAR: &str = "ORANGU_INHERIT_FDS";

/// The model spec to fall back to when the newly exec'd image cannot load
/// the model it was given. Set by [`Handover::exec`] to whatever was loaded
/// before it, and *not* set on the fallback attempt itself, which is what
/// bounds the retry to one.
pub const FALLBACK_MODEL_VAR: &str = "ORANGU_FALLBACK_MODEL";

/// The model spec a handover could not load, set on the fallback image: a
/// `[workers]` node told to switch to it (`crate::workers`) does not
/// try again, and says why.
pub const REFUSED_MODEL_VAR: &str = "ORANGU_REFUSED_MODEL";

/// [`REFUSED_MODEL_VAR`], as this process started with it.
pub fn refused_model() -> Option<String> {
    std::env::var(REFUSED_MODEL_VAR)
        .ok()
        .filter(|v| !v.is_empty())
}

/// The role the fallback model is served in, beside [`FALLBACK_MODEL_VAR`]
/// — the role of the image that set it, which is the role that model was
/// working in. Needed because the role is the model's own for a picture
/// generator (`Role::fixed_by_model`): the flag the failed image was
/// started with was chosen for the model that failed, and may be exactly
/// the one the fallback refuses.
pub const FALLBACK_ROLE_VAR: &str = "ORANGU_FALLBACK_ROLE";

/// Whether this build can hand over at all. `false` on non-Unix, where the
/// model manager has no Load button, for the same reason `[web].reexec = no`
/// removes it.
pub const fn supported() -> bool {
    cfg!(unix)
}

/// Listening sockets inherited from the process this one replaced — raw
/// descriptors, not [`std::net::TcpListener`]s, so a [`prepare`] that fails
/// before it gets to them leaves them open for the fallback exec to hand on
/// again.
///
/// [`prepare`]: crate::prepare
#[derive(Clone, Copy, Debug, Default)]
pub struct InheritedFds {
    pub api: Option<i32>,
    pub web: Option<i32>,
    pub metrics: Option<i32>,
}

static INHERITED: OnceLock<InheritedFds> = OnceLock::new();
static FALLBACK: OnceLock<Option<String>> = OnceLock::new();
static FALLBACK_ROLE: OnceLock<Option<Role>> = OnceLock::new();

/// Reads [`INHERIT_FDS_VAR`], [`FALLBACK_MODEL_VAR`] and
/// [`FALLBACK_ROLE_VAR`] and removes all three from the environment.
///
/// **Must be called from the very top of `main`,** on the only thread that
/// exists yet and before anything else could read the environment — the same
/// condition that makes `main`'s own `set_var("RUST_BACKTRACE", ...)` sound.
/// Everything afterwards reads the parsed values through [`inherited`] and
/// [`fallback_model`], never the environment again.
///
/// # Safety
///
/// The caller must guarantee no other thread exists.
pub unsafe fn take_inherited() {
    let fds = std::env::var(INHERIT_FDS_VAR)
        .ok()
        .map(|value| parse_inherit_fds(&value))
        .unwrap_or_default();
    let fallback = std::env::var(FALLBACK_MODEL_VAR)
        .ok()
        .filter(|value| !value.is_empty());
    let fallback_role = std::env::var(FALLBACK_ROLE_VAR)
        .ok()
        .and_then(|value| Role::parse(&value).ok());
    unsafe {
        std::env::remove_var(INHERIT_FDS_VAR);
        std::env::remove_var(FALLBACK_MODEL_VAR);
        std::env::remove_var(FALLBACK_ROLE_VAR);
    }
    let _ = INHERITED.set(fds);
    let _ = FALLBACK.set(fallback);
    let _ = FALLBACK_ROLE.set(fallback_role);
}

pub fn inherited() -> InheritedFds {
    INHERITED.get().copied().unwrap_or_default()
}

/// The model to try when the one this image was given fails to load, or
/// `None` — which is both "this is an ordinary start" and "this *is* already
/// the fallback attempt".
pub fn fallback_model() -> Option<&'static str> {
    FALLBACK.get().and_then(|f| f.as_deref())
}

/// The role [`fallback_model`] was serving in, when a handover said.
pub fn fallback_role() -> Option<Role> {
    FALLBACK_ROLE.get().copied().flatten()
}

/// The role a handover starts `path` in: the model's own when it has one
/// (a `qwen_image` file is always `image`), and otherwise this process's —
/// unless that is itself a model's own role, which a language model cannot
/// take, in which case the default. Nobody is at a prompt to ask during a
/// handover, so the answer has to be derivable.
pub fn role_for_model(current: Role, path: &Path) -> Role {
    let required = orangu::gguf::GgufFile::open_summary(path)
        .ok()
        .and_then(|gguf| orangu::model_spec::architecture_of(&gguf))
        .and_then(|architecture| Role::required_by(Some(&architecture)));
    match required {
        Some(role) => role,
        None if current.fixed_by_model() => Role::default(),
        None => current,
    }
}

fn parse_inherit_fds(value: &str) -> InheritedFds {
    let mut fds = InheritedFds::default();
    for part in value.split(',') {
        let Some((name, number)) = part.split_once(':') else {
            continue;
        };
        let Ok(fd) = number.trim().parse::<i32>() else {
            continue;
        };
        match name.trim() {
            "api" => fds.api = Some(fd),
            "web" => fds.web = Some(fd),
            "metrics" => fds.metrics = Some(fd),
            _ => {}
        }
    }
    fds
}

/// A listener for `addr`: the inherited descriptor when there is a usable
/// one, otherwise a fresh bind.
///
/// The descriptor is checked with `F_GETFD` before it is adopted rather than
/// trusted: a handover that got as far as binding and then failed leaves a
/// closed number behind, and adopting *that* would hand out a listener on
/// whatever the number has since been recycled for.
#[cfg(unix)]
pub fn adopt_or_bind(fd: Option<i32>, addr: &str) -> Result<std::net::TcpListener> {
    use std::os::fd::FromRawFd;

    if let Some(fd) = fd
        && unsafe { libc::fcntl(fd, libc::F_GETFD) } != -1
    {
        // Safe: the descriptor was verified open just above, it was a
        // listening socket in the process that handed it over, and this is
        // the only place that adopts it (`INHERITED` is a `OnceLock` read
        // once per listener).
        return Ok(unsafe { std::net::TcpListener::from_raw_fd(fd) });
    }
    std::net::TcpListener::bind(addr).map_err(|err| anyhow!("failed to bind {addr}: {err}"))
}

#[cfg(not(unix))]
pub fn adopt_or_bind(_fd: Option<i32>, addr: &str) -> Result<std::net::TcpListener> {
    std::net::TcpListener::bind(addr).map_err(|err| anyhow!("failed to bind {addr}: {err}"))
}

/// Everything needed to start this server again with a different model:
/// captured once, in `serve`, while the values are all still in hand.
///
/// The flags are re-derived from what this process actually *resolved*, not
/// from the `argv` it was given — the workspace as an absolute path (a
/// `--daemon` process has since moved to `/`, so a relative one would mean
/// something else), and the role as an explicit flag (it may have been
/// answered at an interactive prompt rather than passed at all).
// Every field below feeds `argv`, and `argv` feeds `exec` — which on a
// platform without `execve` is a stub that only reports it cannot run. The
// type still has to exist there (whether a handover is possible is decided
// at run time, by `supported`), so the fields are genuinely unused rather
// than merely appearing so, and saying that beats a Windows release build
// carrying three dead-code warnings from a module that is working correctly.
#[cfg_attr(not(unix), allow(dead_code))]
pub struct Handover {
    /// This binary. `current_exe`, not `argv[0]`, which a caller can set to
    /// anything and a `PATH` lookup may not resolve the same way twice.
    exe: PathBuf,
    /// `--config`, when one was given. Omitted otherwise so the new image
    /// runs the same default-path search this one did.
    config: Option<PathBuf>,
    /// `--host`/`--port`/`--web`, when they were given.
    listen: Listen,
    /// `--workspace`, always passed, always absolute.
    workspace: PathBuf,
    /// `--all`/`--code`/`--review`/`--explorer`/`--embedding`/`--image`:
    /// the role this process is in, which is the fallback's role and the
    /// starting point of [`role_for_model`] for the next one.
    role: Role,
    /// The model this process is serving — what the new image falls back to
    /// if it cannot load the one it is being given.
    current_model: String,
    fds: InheritedFds,
}

/// The `--host`/`--port`/`--web` overrides this run was started with, if any.
///
/// Normally moot on a handover — both listeners are inherited, so nothing is
/// bound and no address is consulted. It matters in exactly the case the
/// adoption check exists for: a descriptor that didn't survive, where the
/// new image binds instead. Without these it would bind whatever its config
/// file names, which is not where this server has been answering.
#[derive(Clone, Debug, Default)]
pub struct Listen {
    pub host: Option<String>,
    pub api: Option<u16>,
    pub web: Option<u16>,
    pub metrics: Option<u16>,
}

impl Handover {
    pub fn new(
        config: Option<PathBuf>,
        listen: Listen,
        workspace: PathBuf,
        role: Role,
        current_model: String,
        fds: InheritedFds,
    ) -> Result<Self> {
        Ok(Self {
            exe: std::env::current_exe()?,
            config,
            listen,
            workspace,
            role,
            current_model,
            fds,
        })
    }

    /// The model this process is currently serving.
    pub fn current_model(&self) -> &str {
        &self.current_model
    }

    /// The role this process is serving in.
    pub fn role(&self) -> Role {
        self.role
    }

    /// The command line the new image gets: `model`, served in `role`.
    #[cfg_attr(not(unix), allow(dead_code))]
    fn argv(&self, model: &str, role: Role) -> Vec<OsString> {
        let mut argv: Vec<OsString> = vec![model.into()];
        if let Some(config) = &self.config {
            argv.push("--config".into());
            argv.push(config.into());
        }
        if let Some(host) = &self.listen.host {
            argv.push("--host".into());
            argv.push(host.into());
        }
        if let Some(port) = self.listen.api {
            argv.push("--port".into());
            argv.push(port.to_string().into());
        }
        if let Some(web) = self.listen.web {
            argv.push("--web".into());
            argv.push(web.to_string().into());
        }
        if let Some(metrics) = self.listen.metrics {
            argv.push("--metrics".into());
            argv.push(metrics.to_string().into());
        }
        argv.push("--workspace".into());
        argv.push((&self.workspace).into());
        if let Some(flag) = role_flag(role) {
            argv.push(flag.into());
        }
        // Deliberately not `--daemon`: this process has already detached, and
        // the exec inherits that. Passing it again would fork a *second*
        // time, orphaning the pid a supervisor is watching.
        argv
    }

    #[cfg_attr(not(unix), allow(dead_code))]
    fn inherit_value(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(fd) = self.fds.api {
            parts.push(format!("api:{fd}"));
        }
        if let Some(fd) = self.fds.web {
            parts.push(format!("web:{fd}"));
        }
        if let Some(fd) = self.fds.metrics {
            parts.push(format!("metrics:{fd}"));
        }
        (!parts.is_empty()).then(|| parts.join(","))
    }

    /// Replaces this process with one serving `model` in `role` (see
    /// [`role_for_model`]). Returns only on failure — on success there is
    /// no "after" to return to.
    ///
    /// `fallback` is the spec the new image should try if it cannot load
    /// `model`, in this process's own role; `None` on a fallback attempt
    /// itself, which is what stops the retry from looping.
    #[cfg(unix)]
    pub fn exec(&self, model: &str, role: Role, fallback: Option<&str>) -> anyhow::Error {
        self.exec_refusing(model, role, fallback, None)
    }

    /// [`Self::exec`], telling the new image that `refused` could not be
    /// loaded ([`REFUSED_MODEL_VAR`]).
    #[cfg(unix)]
    pub fn exec_refusing(
        &self,
        model: &str,
        role: Role,
        fallback: Option<&str>,
        refused: Option<&str>,
    ) -> anyhow::Error {
        use std::os::unix::process::CommandExt;

        // Rust opens every socket with `SOCK_CLOEXEC`, so without this the
        // kernel would close both listeners the instant the image is
        // replaced — and the new one would find nothing to adopt and have to
        // bind again, reopening exactly the window this whole approach
        // exists to avoid.
        for fd in [self.fds.api, self.fds.web, self.fds.metrics]
            .into_iter()
            .flatten()
        {
            if unsafe { libc::fcntl(fd, libc::F_SETFD, 0) } == -1 {
                return anyhow!(
                    "failed to clear FD_CLOEXEC on descriptor {fd}: {}",
                    std::io::Error::last_os_error()
                );
            }
        }

        let mut command = std::process::Command::new(&self.exe);
        command.args(self.argv(model, role));
        match self.inherit_value() {
            Some(value) => command.env(INHERIT_FDS_VAR, value),
            None => command.env_remove(INHERIT_FDS_VAR),
        };
        match fallback {
            Some(fallback) => command
                .env(FALLBACK_MODEL_VAR, fallback)
                .env(FALLBACK_ROLE_VAR, self.role.label()),
            None => command
                .env_remove(FALLBACK_MODEL_VAR)
                .env_remove(FALLBACK_ROLE_VAR),
        };
        match refused {
            Some(refused) => command.env(REFUSED_MODEL_VAR, refused),
            None => command.env_remove(REFUSED_MODEL_VAR),
        };

        // `exec` replaces this image; anything it returns is the reason it
        // could not.
        anyhow!(
            "failed to re-execute {}: {}",
            self.exe.display(),
            command.exec()
        )
    }

    #[cfg(not(unix))]
    pub fn exec(&self, model: &str, _role: Role, _fallback: Option<&str>) -> anyhow::Error {
        // Names both the target and this binary, which is also what keeps
        // `exe` from reading as dead on a platform whose `exec` is a stub.
        anyhow!(
            "cannot load '{model}': replacing {} needs execve, which this platform does not have",
            self.exe.display()
        )
    }

    #[cfg(not(unix))]
    pub fn exec_refusing(
        &self,
        model: &str,
        role: Role,
        fallback: Option<&str>,
        _refused: Option<&str>,
    ) -> anyhow::Error {
        self.exec(model, role, fallback)
    }
}

#[cfg_attr(not(unix), allow(dead_code))]
fn role_flag(role: Role) -> Option<&'static str> {
    match role {
        Role::All => Some("--all"),
        Role::Code => Some("--code"),
        Role::Review => Some("--review"),
        Role::Explorer => Some("--explorer"),
        Role::Embedding => Some("--embedding"),
        Role::Image => Some("--image"),
        Role::Video => Some("--video"),
        Role::Audio => None,
    }
}

/// Rejects a model that this build plainly cannot load, from its header
/// alone — before anything irreversible happens.
///
/// This is the check that makes a handover safe to attempt: once the image
/// is replaced there is no going back to the model that was working, so the
/// obvious failures are caught while it still is. It is the same judgement
/// the `SUPPORTED` column reports
/// (`engine::loader::model_load_support`), so a row the manager shows as
/// loadable is exactly a row this accepts.
///
/// It is *not* exhaustive, which is what [`FALLBACK_MODEL_VAR`] is for: a
/// GPU backend with no kernel for one of the model's tensor types, or a
/// model too large for the machine, can only be discovered by loading it.
pub fn precheck(path: &Path) -> Result<()> {
    let gguf = orangu::gguf::GgufFile::open(path)?;
    let (architecture, unsupported_quant) = crate::engine::loader::model_load_support(&gguf);
    let Some(architecture) = architecture else {
        bail!("{} names no architecture", path.display());
    };
    if let Some(quant) = unsupported_quant {
        bail!("this build has no dequantizer for tensor type {quant}");
    }
    crate::engine::loader::resolve_arch_family(&architecture)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_both_descriptors_and_ignores_anything_else() {
        let fds = parse_inherit_fds("api:3,web:4,metrics:5");
        assert_eq!(fds.api, Some(3));
        assert_eq!(fds.web, Some(4));
        assert_eq!(fds.metrics, Some(5));

        // Web UI and metrics disabled: only the API listener is handed over.
        let fds = parse_inherit_fds("api:3");
        assert_eq!(fds.api, Some(3));
        assert_eq!(fds.web, None);
        assert_eq!(fds.metrics, None);

        // Anything unparseable is dropped rather than guessed at — the
        // caller then binds, which is correct behavior, not a failure.
        let fds = parse_inherit_fds("api:notanumber,junk,web:");
        assert_eq!(fds.api, None);
        assert_eq!(fds.web, None);
        assert_eq!(parse_inherit_fds("").api, None);
    }

    /// The new image has to be given back everything this one *resolved*,
    /// not everything it was told: a `--daemon` process has moved to `/`, so
    /// its workspace only survives as an absolute path, and a role answered
    /// at an interactive prompt was never a flag in the first place.
    #[test]
    fn argv_carries_the_resolved_workspace_and_role_and_never_daemonizes_again() {
        let handover = Handover {
            exe: PathBuf::from("/usr/bin/orangu-server"),
            config: Some(PathBuf::from("/etc/orangu-server.conf")),
            listen: Listen {
                host: Some("0.0.0.0".to_string()),
                api: Some(9100),
                web: Some(9200),
                metrics: Some(9300),
            },
            workspace: PathBuf::from("/srv/project"),
            role: Role::Review,
            current_model: "user/old".to_string(),
            fds: InheritedFds {
                api: Some(3),
                web: Some(4),
                metrics: Some(5),
            },
        };

        let argv: Vec<String> = handover
            .argv("user/new:Q4_K_M", handover.role)
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        assert_eq!(
            argv,
            [
                "user/new:Q4_K_M",
                "--config",
                "/etc/orangu-server.conf",
                "--host",
                "0.0.0.0",
                "--port",
                "9100",
                "--web",
                "9200",
                "--metrics",
                "9300",
                "--workspace",
                "/srv/project",
                "--review",
            ]
        );
        assert!(!argv.iter().any(|arg| arg == "--daemon"));
        assert_eq!(
            handover.inherit_value().as_deref(),
            Some("api:3,web:4,metrics:5")
        );
    }

    /// A server started with no `--config` must not gain one: it did its own
    /// default-path search, and the new image has to do the same one.
    #[test]
    fn argv_omits_a_config_flag_that_was_never_given() {
        let handover = Handover {
            exe: PathBuf::from("/usr/bin/orangu-server"),
            config: None,
            listen: Listen::default(),
            workspace: PathBuf::from("/srv"),
            role: Role::All,
            current_model: "user/old".to_string(),
            fds: InheritedFds {
                api: Some(3),
                web: None,
                metrics: None,
            },
        };

        let argv: Vec<String> = handover
            .argv("user/new", handover.role)
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();

        assert!(!argv.iter().any(|arg| arg == "--config"), "{argv:?}");
        // Same reasoning for the address: this run took its config file's, so
        // the new image has to do its own lookup rather than be pinned to a
        // host or port that was never asked for.
        assert!(!argv.iter().any(|arg| arg == "--host"), "{argv:?}");
        assert!(!argv.iter().any(|arg| arg == "--port"), "{argv:?}");
        assert!(!argv.iter().any(|arg| arg == "--web"), "{argv:?}");
        assert!(!argv.iter().any(|arg| arg == "--metrics"), "{argv:?}");
        // Web UI and metrics disabled — only the API descriptor travels.
        assert_eq!(handover.inherit_value().as_deref(), Some("api:3"));
    }

    /// The flag on the new image's command line is the role the *next*
    /// model is served in, not this one's: a handover onto a picture
    /// generator says `--image` whatever this process is, and one off it
    /// falls back to `--all`, since a language model cannot take `--image`
    /// and nobody is at a prompt to choose.
    #[test]
    fn a_handover_takes_the_role_the_next_model_needs() {
        let handover = Handover {
            exe: PathBuf::from("/usr/bin/orangu-server"),
            config: None,
            listen: Listen::default(),
            workspace: PathBuf::from("/srv"),
            role: Role::Code,
            current_model: "user/old".to_string(),
            fds: InheritedFds::default(),
        };
        let argv: Vec<String> = handover
            .argv("user/pictures", Role::Image)
            .into_iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        assert_eq!(argv.last().map(String::as_str), Some("--image"));

        // A file that is not a GGUF at all names no architecture, so it is
        // treated as a language model: the current role stays, unless the
        // current role is the picture generator's own.
        let not_a_model = std::env::temp_dir().join("orangu-reexec-not-a-model.gguf");
        std::fs::write(&not_a_model, b"nothing").unwrap();
        assert_eq!(role_for_model(Role::Code, &not_a_model), Role::Code);
        assert_eq!(role_for_model(Role::Image, &not_a_model), Role::All);
        let _ = std::fs::remove_file(&not_a_model);
    }
}
