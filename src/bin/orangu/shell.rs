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

pub const BASH: &str = r#"# bash completion for orangu
#
# Quick setup — add to ~/.bashrc:
#   eval "$(SHELL=bash orangu -s)"
#
# Or write once to the bash-completion drop-in directory:
#   SHELL=bash orangu -s > ~/.local/share/bash-completion/completions/orangu

# Keep each path as one candidate, without word splitting or glob expansion.
_orangu_paths() {
    local candidate
    while IFS= read -r candidate; do
        COMPREPLY+=("$candidate")
    done
}

# Remove shell quotes and backslash escapes from a completion prefix.
_orangu_dequote() {
    local word="$1" out="" quote="" ch next
    local i=0 len=${#word}
    while (( i < len )); do
        ch="${word:i:1}"
        if [[ "$quote" == "'" ]]; then
            if [[ "$ch" == "'" ]]; then
                quote=""
            else
                out+="$ch"
            fi
        elif [[ "$quote" == '"' ]]; then
            if [[ "$ch" == '"' ]]; then
                quote=""
            elif [[ "$ch" == '\' && $((i + 1)) -lt $len ]]; then
                next="${word:i+1:1}"
                case "$next" in
                    '"'|'\'|'$'|'`') out+="$next"; i=$((i + 1)) ;;
                    *) out+="$ch" ;;
                esac
            else
                out+="$ch"
            fi
        else
            case "$ch" in
                "'"|'"') quote="$ch" ;;
                '\')
                    if (( i + 1 < len )); then
                        i=$((i + 1))
                        out+="${word:i:1}"
                    fi
                    ;;
                *) out+="$ch" ;;
            esac
        fi
        i=$((i + 1))
    done
    printf '%s' "$out"
}

_orangu() {
    local cur prev
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    COMPREPLY=()

    case "$prev" in
        -c|--config)
            # Configuration file (orangu.conf).
            _orangu_paths < <(compgen -f -- "$cur")
            return 0
            ;;
        --agent|--agents)
            # An agent name, or agents as JSON: nothing to offer.
            return 0
            ;;
        --workflow)
            # YAML workflow file.
            _orangu_paths < <(compgen -f -- "$cur")
            return 0
            ;;
        -w|--workspace)
            # Workspace root: unique workspaces from past sessions in
            # ~/.orangu/sessions, extracted from each session's metadata.
            local sessions_dir="${HOME}/.orangu/sessions"
            if [[ -d "$sessions_dir" ]]; then
                local prefix candidate
                prefix=$(_orangu_dequote "$cur")
                while IFS= read -r candidate; do
                    [[ "$candidate" == "$prefix"* ]] && COMPREPLY+=("$candidate")
                done < <(sed -n 's/.*"workspace":"\([^"]*\)".*/\1/p' \
                    "$sessions_dir"/*/metadata 2>/dev/null | sort -u)
            fi
            return 0
            ;;
        -r|--resume)
            # Session UUID: scan ~/.orangu/sessions, newest first
            local sessions_dir="${HOME}/.orangu/sessions"
            if [[ -d "$sessions_dir" ]]; then
                local uuids
                uuids=$(command ls -1t "$sessions_dir" 2>/dev/null)
                COMPREPLY=( $(compgen -W "$uuids" -- "$cur") )
            fi
            return 0
            ;;
        -t|--theme)
            COMPREPLY=( $(compgen -W "classic modern_dark modern_light oranguday tokyonight rosepine-moon high_contrast monochrome random" -- "$cur") )
            _orangu_paths < <(compgen -f -- "$cur")
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W \
            "-c --config -t --theme -w --workspace -r --resume -a --all --developer --committer -p --prompt --plain --agent --agents --workflow --dry-run -q --quiet -l --list -i --init -s --shell-completions -h --help -V --version" -- "$cur") )
        return 0
    fi
    COMPREPLY=( $(compgen -W "status pause resume clear" -- "$cur") )
}

complete -o filenames -F _orangu orangu
"#;

pub const ZSH: &str = r#"#compdef orangu
# zsh completion for orangu
#
# Write once to a directory on fpath:
#   mkdir -p ~/.zsh/completions
#   SHELL=zsh orangu -s > ~/.zsh/completions/_orangu
#
# In ~/.zshrc, add the directory before initializing completion:
#   fpath=(~/.zsh/completions $fpath)
#   autoload -Uz compinit && compinit

# Completes session UUIDs from ~/.orangu/sessions, newest first.
_orangu_sessions() {
    local sessions_dir="${HOME}/.orangu/sessions"
    local -a uuids
    [[ -d $sessions_dir ]] && uuids=( $sessions_dir/*(/Nom:t) )
    _describe -t sessions 'session' uuids
}

# Completes unique workspace roots from past sessions in ~/.orangu/sessions,
# extracted from each session's metadata.
_orangu_workspaces() {
    local sessions_dir="${HOME}/.orangu/sessions"
    [[ -d $sessions_dir ]] || return
    local -a workspaces
    workspaces=( ${(fu)"$(sed -n 's/.*"workspace":"\([^"]*\)".*/\1/p' \
        $sessions_dir/*/metadata(N) 2>/dev/null)"} )
    compadd -a workspaces
}

_orangu_themes() {
    local -a themes
    themes=(classic modern_dark modern_light oranguday tokyonight rosepine-moon high_contrast monochrome random)
    compadd -a themes
    _files -g '*.theme'
}

_orangu() {
    _arguments -s \
        '(-c --config)'{-c,--config}'[Path to the configuration file (orangu.conf)]:config file:_files' \
        '(-t --theme)'{-t,--theme}'[Override the TUI theme with a name or .theme file]:theme:_orangu_themes' \
        '(-w --workspace)'{-w,--workspace}'[Workspace root for local tools]:workspace:_orangu_workspaces' \
        '(-r --resume)'{-r,--resume}'[Resume a session by UUID, or pick one from a list]::session uuid:_orangu_sessions' \
        '(-a --all)'{-a,--all}'[Reopen the workspace tabs from the previous run]' \
        '(--developer --committer)--developer[Open the prompt in developer mode (the default)]' \
        '(--developer --committer)--committer[Open the prompt in committer mode]' \
        '(-p --prompt)'{-p,--prompt}'[Run one prompt or command, print the result and exit]:prompt:' \
        '--plain[Chat in plain lines, without the full-screen interface]' \
        '--agent[Run the conversation as a custom agent]:agent name:' \
        '--agents[Define custom agents for this run, as JSON]:agents JSON:' \
        '--workflow[Validate and execute every job in a YAML workflow]:workflow file:_files' \
        '--dry-run[Validate the workflow without executing it]' \
        '(-q --quiet)'{-q,--quiet}'[Print nothing on success; the exit code is the result]' \
        '(-l --list)'{-l,--list}'[List all stored sessions as a table and exit]' \
        '(-i --init)'{-i,--init}'[Interactively create ~/.orangu/orangu.conf and exit]' \
        '(-s --shell-completions)'{-s,--shell-completions}'[Print shell completion script for the detected shell and exit]' \
        '(-h --help)'{-h,--help}'[Print help]' \
        '(-V --version)'{-V,--version}'[Print version]' \
        '1:command:(status pause resume clear)'
}

_orangu "$@"
"#;

pub const FISH: &str = r#"# fish completion for orangu
#
# Quick setup — add to ~/.config/fish/config.fish:
#   env SHELL=fish orangu -s | source
#
# Or write once to the fish completions directory:
#   env SHELL=fish orangu -s > ~/.config/fish/completions/orangu.fish

# Completes session UUIDs from ~/.orangu/sessions, newest first.
function __orangu_sessions
    set -l sessions_dir "$HOME/.orangu/sessions"
    test -d "$sessions_dir"; or return
    path basename (path sort --reverse --key=mtime $sessions_dir/*/)
end

# Completes unique workspace roots from past sessions in ~/.orangu/sessions,
# extracted from each session's metadata.
function __orangu_workspaces
    set -l sessions_dir "$HOME/.orangu/sessions"
    test -d "$sessions_dir"; or return
    sed -n 's/.*"workspace":"\([^"]*\)".*/\1/p' $sessions_dir/*/metadata 2>/dev/null | sort -u
end

complete -c orangu -s c -l config           -r                          -d 'Path to the configuration file (orangu.conf)'
complete -c orangu -s t -l theme             -r -a 'classic modern_dark modern_light oranguday tokyonight rosepine-moon high_contrast monochrome random' -d 'Override the TUI theme with a name or .theme file'
complete -c orangu -s t -l theme             -r -a '(__fish_complete_path)' -d 'Theme file'
complete -c orangu -s w -l workspace         -x -a '(__orangu_workspaces)' -d 'Workspace root for local tools'
complete -c orangu -s r -l resume            -x -a '(__orangu_sessions)'   -d 'Resume a session by UUID, or pick one from a list'
complete -c orangu -s a -l all                                            -d 'Reopen the workspace tabs from the previous run'
complete -c orangu      -l developer                                      -d 'Open the prompt in developer mode (the default)'
complete -c orangu      -l committer                                      -d 'Open the prompt in committer mode'
complete -c orangu -s p -l prompt            -x                           -d 'Run one prompt or command, print the result and exit'
complete -c orangu      -l plain                                          -d 'Chat in plain lines, without the full-screen interface'
complete -c orangu      -l agent           -x                           -d 'Run the conversation as a custom agent'
complete -c orangu      -l agents          -x                           -d 'Define custom agents for this run, as JSON'
complete -c orangu      -l workflow        -r -a '(__fish_complete_path)' -d 'Validate and execute every job in a YAML workflow'
complete -c orangu      -l dry-run                                        -d 'Validate the workflow without executing it'
complete -c orangu -s q -l quiet                                          -d 'Print nothing on success; the exit code is the result'
complete -c orangu -s l -l list                                           -d 'List all stored sessions as a table and exit'
complete -c orangu -s i -l init                                           -d 'Interactively create ~/.orangu/orangu.conf and exit'
complete -c orangu -s s -l shell-completions                              -d 'Print shell completion script for the detected shell and exit'
complete -c orangu -s h -l help                                           -d 'Print help'
complete -c orangu -s V -l version                                        -d 'Print version'
complete -c orangu -f -a 'status pause resume clear'                      -d 'Manage workflow loops'
"#;

pub const POWERSHELL: &str = r#"# PowerShell completion for orangu
#
# Quick setup - add to your $PROFILE (notepad $PROFILE):
#   orangu -s | Out-String | Invoke-Expression
#
# Or write once to a file and dot-source it from $PROFILE:
#   orangu -s > "$HOME\orangu.ps1"
#   # $PROFILE: . "$HOME\orangu.ps1"

Register-ArgumentCompleter -Native -CommandName 'orangu' -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    # Every word typed before the one under the cursor; $words[0] is the
    # command itself, so $prev is that when nothing else has been typed.
    $words = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text })
    if ($wordToComplete -ne '' -and $words.Count -gt 1) {
        $words = $words[0..($words.Count - 2)]
    }
    $prev = $words[-1]

    $flags = @(
        @('-c', '--config', 'Path to the configuration file (orangu.conf)'),
        @('-t', '--theme', 'Override the TUI theme with a name or .theme file'),
        @('-w', '--workspace', 'Workspace root for local tools'),
        @('-r', '--resume', 'Resume a session by UUID, or pick one from a list'),
        @('-a', '--all', 'Reopen the workspace tabs from the previous run'),
        @('--developer', 'Open the prompt in developer mode (the default)'),
        @('--committer', 'Open the prompt in committer mode'),
        @('-p', '--prompt', 'Run one prompt or command, print the result and exit'),
        @('--plain', 'Chat in plain lines, without the full-screen interface'),
        @('--agent', 'Run the conversation as a custom agent'),
        @('--agents', 'Define custom agents for this run, as JSON'),
        @('--workflow', 'Validate and execute every job in a YAML workflow'),
        @('--dry-run', 'Validate the workflow without executing it'),
        @('-q', '--quiet', 'Print nothing on success; the exit code is the result'),
        @('-l', '--list', 'List all stored sessions as a table and exit'),
        @('-i', '--init', 'Interactively create ~/.orangu/orangu.conf and exit'),
        @('-s', '--shell-completions', 'Print shell completion script for the detected shell and exit'),
        @('-h', '--help', 'Print help'),
        @('-V', '--version', 'Print version')
    )
    $subcommands = @(
        @('status', 'Show the saved loop state for every job in a workflow'),
        @('pause', 'Pause every active loop in a workflow at its next safe boundary'),
        @('resume', 'Resume every paused or failed loop in a workflow'),
        @('clear', 'Cancel every saved loop in a workflow')
    )

    function Offer([string[]]$candidates) {
        foreach ($candidate in $candidates) {
            if ($candidate -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($candidate, $candidate, 'ParameterValue', $candidate)
            }
        }
    }

    # Session UUIDs from ~/.orangu/sessions, newest first.
    function Sessions {
        $dir = "$HOME/.orangu/sessions"
        if (Test-Path $dir) {
            Get-ChildItem $dir -Directory | Sort-Object LastWriteTime -Descending | ForEach-Object { $_.Name }
        }
    }

    # Unique workspace roots from past sessions in ~/.orangu/sessions,
    # extracted from each session's metadata.
    function Workspaces {
        $dir = "$HOME/.orangu/sessions"
        if (Test-Path $dir) {
            Get-ChildItem $dir -Directory | ForEach-Object {
                $metadata = Join-Path $_.FullName 'metadata'
                if (Test-Path $metadata) {
                    Select-String -Path $metadata -Pattern '"workspace":"([^"]*)"' | ForEach-Object { $_.Matches[0].Groups[1].Value }
                }
            } | Sort-Object -Unique
        }
    }

    switch ($prev) {
        { $_ -in '-c', '--config', '--workflow' } { return }   # a file: PowerShell's own completion takes over
        { $_ -in '-w', '--workspace' } { return Offer (Workspaces) }
        { $_ -in '-r', '--resume' } { return Offer (Sessions) }
        { $_ -in '-t', '--theme' } { return Offer @('classic', 'modern_dark', 'modern_light', 'oranguday', 'tokyonight', 'rosepine-moon', 'high_contrast', 'monochrome', 'random') }
        { $_ -in '-p', '--prompt' } { return }
        { $_ -in '--agent', '--agents' } { return }
    }

    if ($wordToComplete.StartsWith('-')) {
        foreach ($flag in $flags) {
            $tooltip = $flag[-1]
            foreach ($name in $flag[0..($flag.Count - 2)]) {
                if ($name -like "$wordToComplete*") {
                    [System.Management.Automation.CompletionResult]::new($name, $name, 'ParameterName', $tooltip)
                }
            }
        }
        return
    }

    foreach ($subcommand in $subcommands) {
        if ($subcommand[0] -like "$wordToComplete*") {
            [System.Management.Automation.CompletionResult]::new($subcommand[0], $subcommand[0], 'ParameterValue', $subcommand[1])
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::{BASH, FISH, POWERSHELL, ZSH};

    /// The scripts are hand-written, so a new command-line option reaches them
    /// only if someone remembers. Ask clap what the options actually are.
    #[test]
    fn every_shell_completes_every_command_line_option() {
        use clap::CommandFactory;

        for argument in crate::Args::command().get_arguments() {
            // Hidden options — `--build-manual`, `--build-cheatsheet` — are
            // repository development tools, not workspace features: they stay
            // out of `--help` and out of the completions with it.
            if argument.is_hide_set() {
                continue;
            }
            let Some(long) = argument.get_long() else {
                continue;
            };
            // fish spells the long form `-l <name>`; the others spell it out.
            for (shell, script, needle) in [
                ("bash", BASH, format!("--{long}")),
                ("zsh", ZSH, format!("--{long}")),
                ("fish", FISH, format!("-l {long}")),
                ("powershell", POWERSHELL, format!("'--{long}'")),
            ] {
                assert!(
                    script.contains(&needle),
                    "{shell} completion omits the option: --{long}"
                );
            }

            let Some(short) = argument.get_short() else {
                continue;
            };
            // zsh pairs the two forms and fish flags the short one; bash lists
            // it as a bare word, so match whole words there rather than a
            // substring (`-t` lives inside `--theme`).
            assert!(
                BASH.split(|c: char| c.is_whitespace() || c == '"')
                    .any(|word| word == format!("-{short}")),
                "bash completion omits the short option: -{short}"
            );
            for (shell, script, needle) in [
                ("zsh", ZSH, format!("{{-{short},--{long}}}")),
                ("fish", FISH, format!("-s {short} ")),
                (
                    "powershell",
                    POWERSHELL,
                    format!("@('-{short}', '--{long}'"),
                ),
            ] {
                assert!(
                    script.contains(&needle),
                    "{shell} completion omits the short option: -{short}"
                );
            }
        }
    }

    #[test]
    fn every_shell_completes_all_built_in_themes() {
        // The scripts are emitted verbatim, so their theme lists are the one
        // place that can silently fall behind `BUILT_IN_THEMES`. Adding a
        // shipped theme must add it here too.
        for theme in orangu::tui::Theme::built_in_theme_names() {
            for (shell, script) in [
                ("bash", BASH),
                ("zsh", ZSH),
                ("fish", FISH),
                ("powershell", POWERSHELL),
            ] {
                assert!(
                    script.contains(&theme),
                    "{shell} completion omits the built-in theme: {theme}"
                );
            }
        }
    }

    #[test]
    fn every_shell_completes_the_workflow_lifecycle_actions() {
        // `loop` is a workflow-language step, not a CLI subcommand: the only
        // positional commands are the `orangu --workflow FILE <action>`
        // lifecycle actions.
        for (shell, script) in [
            ("bash", BASH),
            ("zsh", ZSH),
            ("fish", FISH),
            ("powershell", POWERSHELL),
        ] {
            assert!(
                !script.contains("__orangu_using_loop") && !script.contains("--until"),
                "{shell} completion still mentions the removed loop interface"
            );
            for value in ["status", "pause", "resume", "clear"] {
                assert!(script.contains(value), "{shell} completion omits {value}");
            }
        }
    }

    #[cfg(unix)]
    fn complete(home: &std::path::Path, cwd: &std::path::Path, args: &[&str]) -> Vec<String> {
        let script = format!(
            "{BASH}\n{}",
            r#"
COMP_WORDS=(orangu "$@")
COMP_CWORD=$((${#COMP_WORDS[@]} - 1))
_orangu
for candidate in "${COMPREPLY[@]}"; do printf '%s\0' "$candidate"; done
"#
        );
        let output = std::process::Command::new("bash")
            .args(["--noprofile", "--norc", "-c", &script, "completion-test"])
            .args(args)
            .env("HOME", home)
            .env("LC_ALL", "C")
            .env_remove("BASH_ENV")
            .current_dir(cwd)
            .output()
            .expect("Bash is required to test its completion script");
        assert!(
            output.status.success(),
            "bash failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut results: Vec<String> = output
            .stdout
            .split(|&b| b == 0)
            .filter(|item| !item.is_empty())
            .map(|item| String::from_utf8_lossy(item).into_owned())
            .collect();
        results.sort();
        results
    }

    #[cfg(unix)]
    #[test]
    fn bash_preserves_spaces_and_wildcards_in_paths_and_workspaces() {
        let root = tempfile::tempdir().unwrap();
        let home = root.path().join("home");
        let session = home.join(".orangu/sessions/sess-1");
        std::fs::create_dir_all(&session).unwrap();
        std::fs::write(
            session.join("metadata"),
            r#"{"workspace":"/tmp/my [workspace] path"}"#,
        )
        .unwrap();

        let cwd = root.path().join("cwd");
        std::fs::create_dir(&cwd).unwrap();
        std::fs::write(cwd.join("my [file].conf"), []).unwrap();
        std::fs::write(cwd.join("my other.conf"), []).unwrap();

        assert_eq!(
            complete(&home, &cwd, &["-c", "my "]),
            ["my [file].conf", "my other.conf"]
        );
        assert_eq!(
            complete(&home, &cwd, &["--workflow", "my ["]),
            ["my [file].conf"]
        );
        assert_eq!(
            complete(&home, &cwd, &["-t", "my "]),
            ["my [file].conf", "my other.conf"]
        );
        assert_eq!(complete(&home, &cwd, &["-t", "tok"]), ["tokyonight"]);
        assert_eq!(
            complete(&home, &cwd, &["-w", "/tmp/my ["]),
            ["/tmp/my [workspace] path"]
        );
        for quoted in [r#""/tmp/my ["#, "'/tmp/my ", r"/tmp/my\ ["] {
            assert_eq!(
                complete(&home, &cwd, &["-w", quoted]),
                ["/tmp/my [workspace] path"],
                "failed for workspace prefix {quoted}"
            );
        }

        let reg = std::process::Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-c",
                &format!("{BASH}\ncomplete -p orangu"),
            ])
            .env_remove("BASH_ENV")
            .output()
            .unwrap();
        assert!(reg.status.success());
        assert!(
            String::from_utf8_lossy(&reg.stdout).contains("-o filenames"),
            "{}",
            String::from_utf8_lossy(&reg.stdout)
        );
    }
}
