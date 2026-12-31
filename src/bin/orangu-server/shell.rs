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

//! Hand-written shell completion scripts, mirroring `orangu`'s own
//! `-s`/`--shell-completions` (`src/bin/orangu/shell.rs`): the positional
//! `model` argument (and `show`'s/`delete`'s/`refresh`'s/`bundle`'s own
//! arguments) are
//! completed by shelling back out to `orangu-server list` itself and reading
//! its first two columns (NR and MODEL). This only ever depends on
//! `orangu-server` itself being on `$PATH` — no clap-generated completion
//! machinery is involved. The PowerShell script does the same through
//! `Register-ArgumentCompleter -Native`, and is kept to ASCII: Windows
//! PowerShell decodes a native command's output in the console's code
//! page, which would garble a tooltip's dash.
//!
//! `prune`'s own argument is completed differently: directly against
//! `~/.orangu/server/sessions/*` (each entry a UUID directory), newest
//! first, plus the literal `all` — the same trick `orangu`'s own scripts
//! use to complete its `-r`/`--resume`'s session UUIDs
//! (`src/bin/orangu/shell.rs`). No process invocation involved (unlike the
//! model-completion trick above), since `prune` itself may prompt on stdin
//! when run with no argument — piping its output into a completion
//! function the way `list`'s is used for models would risk the completion
//! hanging on that prompt.

pub const BASH: &str = r#"# bash completion for orangu-server
#
# Quick setup — add to ~/.bashrc:
#   eval "$(SHELL=bash orangu-server -s)"
#
# Or write once to the bash-completion drop-in directory:
#   SHELL=bash orangu-server -s > ~/.local/share/bash-completion/completions/orangu-server

# Completes the positional MODEL argument (and `show`'s/`delete`'s/
# `refresh`'s/`verify`'s/`bundle`'s own arguments) with every NR and MODEL from
# `orangu-server list`'s output.
_orangu_server_models() {
    orangu-server list 2>/dev/null | awk 'NR>1 {print $1; print $2}'
}

# Completes `prune`'s own argument: every session UUID under
# ~/.orangu/server/sessions, newest first, plus the literal "all".
_orangu_server_sessions() {
    local sessions_dir="${HOME}/.orangu/server/sessions"
    local uuids=""
    if [[ -d "$sessions_dir" ]]; then
        uuids=$(command ls -1t "$sessions_dir" 2>/dev/null)
    fi
    printf 'all\n%s\n' "$uuids"
}

# Keep each path as one candidate, without word splitting or glob expansion.
_orangu_server_paths() {
    local candidate
    while IFS= read -r candidate; do
        COMPREPLY+=("$candidate")
    done
}

_orangu_server() {
    local cur prev
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    COMPREPLY=()

    if [[ "$prev" == "refresh" || "$prev" == "verify" ]]; then
        COMPREPLY=( $(compgen -W "--all $(_orangu_server_models)" -- "$cur") )
        return 0
    fi

    if [[ "$prev" == "show" || "$prev" == "plan" || "$prev" == "delete" ]]; then
        COMPREPLY=( $(compgen -W "$(_orangu_server_models)" -- "$cur") )
        return 0
    fi

    if [[ "$prev" == "prune" ]]; then
        COMPREPLY=( $(compgen -W "$(_orangu_server_sessions)" -- "$cur") )
        return 0
    fi

    if [[ "$prev" == "bundle" ]]; then
        COMPREPLY=( $(compgen -W "$(_orangu_server_models)" -- "$cur") )
        return 0
    fi

    case "$prev" in
        -c|--config|-o|--output|--binary)
            _orangu_server_paths < <(compgen -f -- "$cur")
            return 0
            ;;
        -w|--workspace)
            _orangu_server_paths < <(compgen -d -- "$cur")
            return 0
            ;;
        --host)
            COMPREPLY=( $(compgen -W "all 0.0.0.0 127.0.0.1" -- "$cur") )
            return 0
            ;;
        --sort)
            if [[ " ${COMP_WORDS[*]} " == *" suggest "* ]]; then
                COMPREPLY=( $(compgen -W "best" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "size last-used best" -- "$cur") )
            fi
            return 0
            ;;
        --device-split)
            COMPREPLY=( $(compgen -W "off auto all cpu" -- "$cur") )
            return 0
            ;;
        -p|--port|--web|--device|--context|--threads|--metrics)
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W \
            "-c --config -w --workspace --host -p --port --web --device --device-split --context --threads --metrics -i --init -s --shell-completions -d --daemon \
             --all --code --review --explorer --embedding --image --video -o --output --binary --deep --sort -y --yes -h --help -V --version" -- "$cur") )
        return 0
    fi

    if [[ $COMP_CWORD -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "$(_orangu_server_models) system suggest list show plan download delete refresh verify bundle prune encrypt help" -- "$cur") )
        return 0
    fi
}

complete -o filenames -F _orangu_server orangu-server
"#;

pub const ZSH: &str = r#"#compdef orangu-server
# zsh completion for orangu-server
#
# Write once to a directory on fpath:
#   mkdir -p ~/.zsh/completions
#   SHELL=zsh orangu-server -s > ~/.zsh/completions/_orangu-server
#
# In ~/.zshrc, add the directory before initializing completion:
#   fpath=(~/.zsh/completions $fpath)
#   autoload -Uz compinit && compinit

# Completes the positional MODEL argument (and `show`'s/`delete`'s/
# `refresh`'s/`verify`'s/`bundle`'s own arguments) with every NR and MODEL from
# `orangu-server list`'s output.
_orangu_server_models() {
    local -a candidates
    candidates=( ${(f)"$(orangu-server list 2>/dev/null | awk 'NR>1 {print $1; print $2}')"} )
    compadd -a candidates
}

# Completes `prune`'s own argument: every session UUID under
# ~/.orangu/server/sessions, newest first, plus the literal "all".
_orangu_server_sessions() {
    local sessions_dir="${HOME}/.orangu/server/sessions"
    local -a uuids
    [[ -d $sessions_dir ]] && uuids=( $sessions_dir/*(/Nom:t) )
    compadd all
    compadd -a uuids
}

_orangu_server_commands() {
    _values 'command' \
        'system[Detect the machine'"'"'s CPU and GPU(s)]' \
        'suggest[Suggest a GGUF model size for this machine'"'"'s hardware]' \
        'list[List every .gguf file under the models directory]' \
        'show[Print a GGUF file'"'"'s full metadata]' \
        'plan[Report what a model needs to run here, without loading it]' \
        'download[Download a GGUF model from Hugging Face]' \
        'delete[Delete a GGUF model from disk]' \
        'refresh[Delete a GGUF model and download it again]' \
        'verify[Check a model on disk against its published digests]' \
        'bundle[Write a self-contained executable carrying the server and a model]' \
        'prune[Delete chat sessions]' \
        'encrypt[Encrypt a password or token of a data source]' \
        'help[Print this message or the help of the given subcommand(s)]'
}

_orangu_server() {
    local curcontext="$curcontext" state line

    _arguments -C \
        '(-c --config)'{-c,--config}'[Path to the configuration file (orangu-server.conf)]:config file:_files' \
        '(-w --workspace)'{-w,--workspace}'[Root directory the server operates in (default: the current directory)]:workspace:_files -/' \
        '--host[Address to bind: all, 0.0.0.0, or a literal address (overrides the config file)]:host:(all 0.0.0.0 127.0.0.1)' \
        '(-p --port)'{-p,--port}'[Port the HTTP API listens on (overrides the config file)]:port:' \
        '--web[Port the web console listens on, 0 to disable it (overrides the config file)]:port:' \
        '--device[GPU device to use exclusively: an index, part of its name, or auto]:device:' \
        '--device-split[Spread the model'"'"'s layers across the selected devices: off, auto, all, cpu, or shares like 3,1]:mode:(off auto all cpu)' \
        '--context[Context (tokens) one request must fit on the device; layers move to the host to make room]:tokens:' \
        '--threads[Worker threads for every CPU path (default: one per logical core)]:n:' \
        '--metrics[Port a dedicated /metrics listener binds to, 0 to disable it (overrides the config file)]:port:' \
        '(-i --init)'{-i,--init}'[Interactively create ~/.orangu/orangu-server.conf and exit]' \
        '(-s --shell-completions)'{-s,--shell-completions}'[Print shell completion script for the detected shell and exit]' \
        '(-d --daemon)'{-d,--daemon}'[Run in the background, detached from the terminal]' \
        '(--all --code --review --explorer --embedding --image --video)--all[General-purpose role (default)]' \
        '(--all --code --review --explorer --embedding --image --video)--code[Coding role]' \
        '(--all --code --review --explorer --embedding --image --video)--review[Code review role]' \
        '(--all --code --review --explorer --embedding --image --video)--explorer[Exploration role]' \
        '(--all --code --review --explorer --embedding --image --video)--embedding[Embeddings-only role]' \
        '(--all --code --review --explorer --embedding --image --video)--image[Image generation role (qwen_image, qwen_image_2_1 models)]' \
        '(--all --code --review --explorer --embedding --image --video)--video[Video generation role (ltxv models)]' \
        '(-o --output)'{-o,--output}'[Where bundle writes the bundled executable]:output:_files' \
        '--binary[The executable bundle embeds the model into]:binary:_files' \
        '--deep[Also verify plan'"'"'s shards and architecture]' \
        '--sort[Order list or suggest rows while preserving their NR]:field:(size last-used best)' \
        '(-y --yes)'{-y,--yes}'[Skip a confirmation prompt (download/delete/bundle/prune)]' \
        '(-h --help)'{-h,--help}'[Print help]' \
        '(-V --version)'{-V,--version}'[Print version]' \
        '1: :->command' \
        '2: :->arg' \
        && return 0

    case $state in
        command)
            _alternative \
                'models:model:_orangu_server_models' \
                'commands:command:_orangu_server_commands'
            ;;
        arg)
            [[ ${line[1]} == show || ${line[1]} == plan || ${line[1]} == delete || ${line[1]} == bundle ]] && _orangu_server_models
            if [[ ${line[1]} == refresh || ${line[1]} == verify ]]; then
                compadd -- --all
                _orangu_server_models
            fi
            [[ ${line[1]} == prune ]] && _orangu_server_sessions
            ;;
    esac
}

_orangu_server "$@"
"#;

pub const FISH: &str = r#"# fish completion for orangu-server
#
# Quick setup — add to ~/.config/fish/config.fish:
#   env SHELL=fish orangu-server -s | source
#
# Or write once to the fish completions directory:
#   env SHELL=fish orangu-server -s > ~/.config/fish/completions/orangu-server.fish

# Completes the positional MODEL argument (and `show`'s/`delete`'s/
# `refresh`'s/`verify`'s/`bundle`'s own arguments) with every NR and MODEL from
# `orangu-server list`'s output.
function __orangu_server_models
    orangu-server list 2>/dev/null | awk 'NR>1 {print $1; print $2}'
end

# Completes `prune`'s own argument: every session UUID under
# ~/.orangu/server/sessions, newest first, plus the literal "all".
function __orangu_server_sessions
    echo all
    set -l sessions_dir "$HOME/.orangu/server/sessions"
    test -d "$sessions_dir"; or return
    path basename (path sort --reverse --key=mtime $sessions_dir/*/)
end

complete -c orangu-server -n '__fish_use_subcommand' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_use_subcommand' -a system   -d 'Detect the machine\'s CPU and GPU(s)'
complete -c orangu-server -n '__fish_use_subcommand' -a suggest  -d 'Suggest a GGUF model size for this machine\'s hardware'
complete -c orangu-server -n '__fish_use_subcommand' -a list     -d 'List every .gguf file under the models directory'
complete -c orangu-server -n '__fish_use_subcommand' -a show     -d 'Print a GGUF file\'s full metadata'
complete -c orangu-server -n '__fish_use_subcommand' -a plan     -d 'Report what a model needs to run here, without loading it'
complete -c orangu-server -n '__fish_use_subcommand' -a download -d 'Download a GGUF model from Hugging Face'
complete -c orangu-server -n '__fish_use_subcommand' -a delete   -d 'Delete a GGUF model from disk'
complete -c orangu-server -n '__fish_use_subcommand' -a refresh  -d 'Delete a GGUF model and download it again'
complete -c orangu-server -n '__fish_use_subcommand' -a verify   -d 'Check a model on disk against its published digests'
complete -c orangu-server -n '__fish_use_subcommand' -a bundle   -d 'Write a self-contained executable carrying the server and a model'
complete -c orangu-server -n '__fish_use_subcommand' -a prune    -d 'Delete chat sessions'
complete -c orangu-server -n '__fish_use_subcommand' -a encrypt  -d 'Encrypt a password or token of a data source'
complete -c orangu-server -n '__fish_use_subcommand' -a help     -d 'Print this message or the help of the given subcommand(s)'
complete -c orangu-server -n '__fish_seen_subcommand_from show' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from plan' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from delete' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from refresh' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from refresh' -l all -d 'Refresh every model that needs it'
complete -c orangu-server -n '__fish_seen_subcommand_from verify' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from verify' -l all -d 'Check every downloaded file'
complete -c orangu-server -n '__fish_seen_subcommand_from bundle' -a '(__orangu_server_models)'
complete -c orangu-server -n '__fish_seen_subcommand_from prune' -a '(__orangu_server_sessions)'

complete -c orangu-server -s c -l config              -r -d 'Path to the configuration file (orangu-server.conf)'
complete -c orangu-server -s w -l workspace -x -a '(__fish_complete_directories)' -d 'Root directory the server operates in (default: the current directory)'
complete -c orangu-server      -l host                -x -a 'all 0.0.0.0 127.0.0.1' -d 'Address to bind (overrides the config file)'
complete -c orangu-server -s p -l port                -x -d 'Port the HTTP API listens on (overrides the config file)'
complete -c orangu-server      -l web                 -x -d 'Port the web console listens on, 0 to disable it (overrides the config file)'
complete -c orangu-server      -l device              -x -d 'GPU device to use exclusively: an index, part of its name, or auto'
complete -c orangu-server      -l device-split        -x -a 'off auto all cpu' -d 'Spread the model\'s layers across the selected devices: off, auto, all, cpu, or shares like 3,1'
complete -c orangu-server      -l context             -x -d 'Context (tokens) one request must fit on the device; layers move to the host to make room'
complete -c orangu-server      -l threads             -x -d 'Worker threads for every CPU path (default: one per logical core)'
complete -c orangu-server      -l metrics             -x -d 'Port a dedicated /metrics listener binds to, 0 to disable it (overrides the config file)'
complete -c orangu-server -s i -l init                    -d 'Interactively create ~/.orangu/orangu-server.conf and exit'
complete -c orangu-server -s s -l shell-completions       -d 'Print shell completion script for the detected shell and exit'
complete -c orangu-server -s d -l daemon                  -d 'Run in the background, detached from the terminal'
complete -c orangu-server      -l all                     -d 'General-purpose role (default)'
complete -c orangu-server      -l code                    -d 'Coding role'
complete -c orangu-server      -l review                  -d 'Code review role'
complete -c orangu-server      -l explorer                -d 'Exploration role'
complete -c orangu-server      -l embedding               -d 'Embeddings-only role'
complete -c orangu-server      -l image                   -d 'Image generation role (qwen_image, qwen_image_2_1 models)'
complete -c orangu-server      -l video                   -d 'Video generation role (ltxv models)'
complete -c orangu-server -s o -l output              -r -d 'Where bundle writes the bundled executable'
complete -c orangu-server      -l binary              -r -d 'The executable bundle embeds the model into'
complete -c orangu-server -l deep                         -d 'Also verify plan\'s shards and architecture'
complete -c orangu-server -n '__fish_seen_subcommand_from list' -l sort -x -a 'size last-used best' -d 'Order rows while preserving their NR'
complete -c orangu-server -n '__fish_seen_subcommand_from suggest' -l sort -x -a 'best' -d 'Rank the installed models for this machine'
complete -c orangu-server -s y -l yes                     -d 'Skip a confirmation prompt (download/delete/bundle/prune)'
complete -c orangu-server -s h -l help                    -d 'Print help'
complete -c orangu-server -s V -l version                 -d 'Print version'
"#;

pub const POWERSHELL: &str = r#"# PowerShell completion for orangu-server
#
# Quick setup - add to your $PROFILE (notepad $PROFILE):
#   orangu-server -s | Out-String | Invoke-Expression
#
# Or write once to a file and dot-source it from $PROFILE:
#   orangu-server -s > "$HOME\orangu-server.ps1"
#   # $PROFILE: . "$HOME\orangu-server.ps1"

Register-ArgumentCompleter -Native -CommandName 'orangu-server' -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    # Every word typed before the one under the cursor; $words[0] is the
    # command itself, so $prev is that when nothing else has been typed.
    $words = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text })
    if ($wordToComplete -ne '' -and $words.Count -gt 1) {
        $words = $words[0..($words.Count - 2)]
    }
    $prev = $words[-1]

    $flags = @(
        @('-c', '--config', 'Path to the configuration file (orangu-server.conf)'),
        @('-w', '--workspace', 'Root directory the server operates in (default: the current directory)'),
        @('--host', 'Address to bind: all, 0.0.0.0, or a literal address (overrides the config file)'),
        @('-p', '--port', 'Port the HTTP API listens on (overrides the config file)'),
        @('--web', 'Port the web console listens on, 0 to disable it (overrides the config file)'),
        @('--device', 'GPU device to use exclusively: an index, part of its name, or auto'),
        @('--device-split', 'Spread the model''s layers across the selected devices: off, auto, all, cpu, or shares like 3,1'),
        @('--context', 'Context (tokens) one request must fit on the device; layers move to the host to make room'),
        @('--threads', 'Worker threads for every CPU path (default: one per logical core)'),
        @('--metrics', 'Port a dedicated /metrics listener binds to, 0 to disable it (overrides the config file)'),
        @('-i', '--init', 'Interactively create ~/.orangu/orangu-server.conf and exit'),
        @('-s', '--shell-completions', 'Print shell completion script for the detected shell and exit'),
        @('-d', '--daemon', 'Run in the background, detached from the terminal'),
        @('--all', 'General-purpose role (default)'),
        @('--code', 'Coding role'),
        @('--review', 'Code review role'),
        @('--explorer', 'Exploration role'),
        @('--embedding', 'Embeddings-only role'),
        @('--image', 'Image generation role (qwen_image, qwen_image_2_1 models)'),
        @('--video', 'Video generation role (ltxv models)'),
        @('-o', '--output', 'Where bundle writes the bundled executable'),
        @('--binary', 'The executable bundle embeds the model into'),
        @('--deep', 'Also verify plan''s shards and architecture'),
        @('--sort', 'Order list or suggest rows while preserving their NR'),
        @('-y', '--yes', 'Skip a confirmation prompt (download/delete/bundle/prune)'),
        @('-h', '--help', 'Print help'),
        @('-V', '--version', 'Print version')
    )
    $subcommands = @(
        @('system', 'Detect the machine''s CPU and GPU(s)'),
        @('suggest', 'Suggest a GGUF model size for this machine''s hardware'),
        @('list', 'List every .gguf file under the models directory'),
        @('show', 'Print a GGUF file''s full metadata'),
        @('plan', 'Report what a model needs to run here, without loading it'),
        @('download', 'Download a GGUF model from Hugging Face'),
        @('delete', 'Delete a GGUF model from disk'),
        @('refresh', 'Delete a GGUF model and download it again'),
        @('verify', 'Check a model on disk against its published digests'),
        @('bundle', 'Write a self-contained executable carrying the server and a model'),
        @('prune', 'Delete chat sessions'),
        @('encrypt', 'Encrypt a password or token of a data source'),
        @('help', 'Print this message or the help of the given subcommand(s)')
    )

    function Offer([string[]]$candidates) {
        foreach ($candidate in $candidates) {
            if ($candidate -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($candidate, $candidate, 'ParameterValue', $candidate)
            }
        }
    }

    # The positional MODEL argument (and show's/plan's/delete's/refresh's/verify's/
    # bundle's own arguments): every NR and MODEL from `orangu-server list`.
    function Models {
        & orangu-server list 2>$null | Select-Object -Skip 1 | ForEach-Object {
            $columns = -split $_
            if ($columns.Count -ge 2) { $columns[0]; $columns[1] }
        }
    }

    # prune's own argument: every session UUID under
    # ~/.orangu/server/sessions, newest first, plus the literal "all".
    function Sessions {
        'all'
        $dir = "$HOME/.orangu/server/sessions"
        if (Test-Path $dir) {
            Get-ChildItem $dir -Directory | Sort-Object LastWriteTime -Descending | ForEach-Object { $_.Name }
        }
    }

    switch ($prev) {
        { $_ -in 'show', 'plan', 'delete', 'bundle' } { return Offer (Models) }
        { $_ -in 'refresh', 'verify' } { return Offer (@('--all') + @(Models)) }
        'prune' { return Offer (Sessions) }
        { $_ -in '-c', '--config', '-o', '--output', '--binary', '-w', '--workspace' } { return }   # a path: PowerShell's own completion takes over
        '--host' { return Offer @('all', '0.0.0.0', '127.0.0.1') }
        '--sort' { return Offer @('size', 'last-used', 'best') }
        '--device-split' { return Offer @('off', 'auto', 'all', 'cpu') }
        { $_ -in '-p', '--port', '--web', '--device', '--context', '--threads', '--metrics' } { return }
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

    if ($words.Count -eq 1) {
        Offer (Models)
        foreach ($subcommand in $subcommands) {
            if ($subcommand[0] -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($subcommand[0], $subcommand[0], 'ParameterValue', $subcommand[1])
            }
        }
    }
}
"#;

#[cfg(all(test, unix))]
mod tests {
    use super::BASH;
    use std::{fs, process::Command};

    fn complete(args: &[&str], files: &[&str], dirs: &[&str]) -> Vec<String> {
        let dir = tempfile::tempdir().unwrap();
        for name in files {
            fs::write(dir.path().join(name), []).unwrap();
        }
        for name in dirs {
            fs::create_dir(dir.path().join(name)).unwrap();
        }
        let script = format!(
            "{BASH}\n{}",
            r#"
COMP_WORDS=(orangu-server "$@")
COMP_CWORD=$((${#COMP_WORDS[@]} - 1))
_orangu_server
for candidate in "${COMPREPLY[@]}"; do printf '%s\0' "$candidate"; done
"#
        );
        let output = Command::new("bash")
            .args(["--noprofile", "--norc", "-c", &script, "completion-test"])
            .args(args)
            .env("LC_ALL", "C")
            .env_remove("BASH_ENV")
            .current_dir(dir.path())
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

    #[test]
    fn bash_preserves_spaces_and_wildcards_in_paths() {
        assert_eq!(
            complete(&["-c", "my "], &["my [config].conf", "my other.conf"], &[]),
            ["my [config].conf", "my other.conf"]
        );
        assert_eq!(
            complete(&["--binary", "my ["], &["my [bin]"], &[]),
            ["my [bin]"]
        );
        assert_eq!(
            complete(&["-w", "my "], &["my file.txt"], &["my [workspace]"]),
            ["my [workspace]"]
        );

        let reg = Command::new("bash")
            .args([
                "--noprofile",
                "--norc",
                "-c",
                &format!("{BASH}\ncomplete -p orangu-server"),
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
