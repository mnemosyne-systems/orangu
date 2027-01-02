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

//! Hand-written shell completion scripts, mirroring `orangu`'s and
//! `orangu-server`'s own `-s`/`--shell-completions`. The positional
//! `MANIFEST` completes `.json`, `.yaml` and `.yml` files, `-m`/`--model` `.gguf` files, and
//! `-q`/`--quantization` the weight formats — those by shelling back out to
//! `orangu-gguf --list-quantizations` itself and reading its first column,
//! the same trick `orangu-server`'s scripts use for models, so the list
//! never has to be repeated here. `-ts` and `-cs` — the two-letter short
//! options `main.rs`'s `normalize` rewrites — are offered alongside their
//! long forms. No clap-generated completion machinery is involved. The
//! PowerShell script is kept to ASCII: Windows PowerShell decodes a native
//! command's output in the console's code page, which would garble a
//! tooltip's dash.
//!
//! `every_flag_is_offered_by_every_completion_script` (`main.rs`) is what
//! keeps these three scripts in step with the parser.

pub const BASH: &str = r#"# bash completion for orangu-gguf
#
# Quick setup — add to ~/.bashrc:
#   eval "$(SHELL=bash orangu-gguf -s)"
#
# Or write once to the bash-completion drop-in directory:
#   SHELL=bash orangu-gguf -s > ~/.local/share/bash-completion/completions/orangu-gguf

# Completes -q/--quantization with every weight format from
# `orangu-gguf --list-quantizations`'s output.
_orangu_gguf_quantizations() {
    orangu-gguf --list-quantizations 2>/dev/null | awk '{print $1}'
}

# Keep each path as one candidate, without word splitting or glob expansion.
_orangu_gguf_paths() {
    local candidate
    while IFS= read -r candidate; do
        COMPREPLY+=("$candidate")
    done
    compopt -o filenames 2>/dev/null || true
}

_orangu_gguf() {
    local cur prev candidate
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    COMPREPLY=()

    # These options take two paths, so their first value also precedes a path.
    if (( COMP_CWORD > 2 )) && [[ "$prev" != -* && "$cur" != -* ]]; then
        case "${COMP_WORDS[COMP_CWORD-2]}" in
            --compare|--kl) prev="${COMP_WORDS[COMP_CWORD-2]}" ;;
        esac
    fi

    if [[ "${COMP_WORDS[1]}" == wizard ]]; then
        if [[ "$prev" == --directory ]]; then
            _orangu_gguf_paths < <(compgen -d -- "$cur")
        elif [[ "$cur" == -* ]]; then
            COMPREPLY=( $(compgen -W "--tiny --smoke --directory -h --help" -- "$cur") )
        else
            _orangu_gguf_paths < <(compgen -f -- "$cur")
        fi
        return 0
    fi

    case "$prev" in
        --device)
            COMPREPLY=( $(compgen -W "auto cpu cuda rocm" -- "$cur") )
            return 0
            ;;
        -m|--model)
            _orangu_gguf_paths < <(
                compgen -f -X '!*.gguf' -- "$cur"
                compgen -d -- "$cur"
            )
            return 0
            ;;
        -o|--output|--imatrix|--calibration|--imatrix-out|--flamegraph|--info|--dump|--hash|--compare|--merge|--virtual|--config|--perplexity|--kl|--text)
            _orangu_gguf_paths < <(compgen -f -- "$cur")
            return 0
            ;;
        -q|--quantization)
            COMPREPLY=( $(compgen -W "$(_orangu_gguf_quantizations)" -- "$cur") )
            return 0
            ;;
        -a|--architecture)
            COMPREPLY=( $(compgen -W "qwen4exp qwen35moe" -- "$cur") )
            return 0
            ;;
        --flamegraph-call-graph)
            COMPREPLY=( $(compgen -W "fp dwarf" -- "$cur") )
            return 0
            ;;
        -ts|--training-size|--moe|-cs|--context-size|--flamegraph-freq|--split-max-size|--split-max-tensors|--kl-chunks|--set|--delete|--override-kv)
            return 0
            ;;
    esac

    if [[ "$cur" == -* ]]; then
        COMPREPLY=( $(compgen -W \
            "-m --model -a --architecture -ts --training-size --moe --mtp --no-mtp -q --quantization -cs --context-size -o --output --imatrix --calibration --imatrix-out --list-quantizations --max-size --max-kl --kl-chunks --tensor-type \
             --info --dump --hash --compare --split-max-size --split-max-tensors --keep-split --merge --virtual -f --force --set --delete --override-kv --pure --allow-requantize --worker --channel --config --background --perplexity --kl --text --device --kl-save --flamegraph --flamegraph-freq --flamegraph-call-graph --flamegraph-png -s --shell-completions -h --help -V --version" -- "$cur") )
        return 0
    fi

    if [[ "$COMP_CWORD" == 1 ]]; then
        while IFS= read -r candidate; do COMPREPLY+=("$candidate"); done < <(compgen -W wizard -- "$cur")
    fi
    _orangu_gguf_paths < <(
        compgen -f -X '!*.json' -- "$cur"
        compgen -f -X '!*.yaml' -- "$cur"
        compgen -f -X '!*.yml' -- "$cur"
        compgen -d -- "$cur"
    )
}

complete -F _orangu_gguf orangu-gguf
"#;

pub const ZSH: &str = r#"#compdef orangu-gguf
# zsh completion for orangu-gguf
#
# Write once to a directory on fpath:
#   mkdir -p ~/.zsh/completions
#   SHELL=zsh orangu-gguf -s > ~/.zsh/completions/_orangu-gguf
#
# In ~/.zshrc, add the directory before initializing completion:
#   fpath=(~/.zsh/completions $fpath)
#   autoload -Uz compinit && compinit

# Completes -q/--quantization with every weight format from
# `orangu-gguf --list-quantizations`'s output.
_orangu_gguf_quantizations() {
    local -a candidates
    candidates=( ${(f)"$(orangu-gguf --list-quantizations 2>/dev/null | awk '{print $1}')"} )
    compadd -a candidates
}

_orangu_gguf_manifest_or_command() {
    _alternative 'commands:command:(wizard)' 'manifests:manifest:_files -g "*.(json|yaml|yml)"'
}

_orangu_gguf() {
    if [[ "$words[2]" == wizard ]]; then
        local -a words=("${words[@]:1}")
        local CURRENT=$(( CURRENT - 1 ))
        _arguments '(--smoke)--tiny[Use the tiny shape and a recursive directory source]' \
            '(--tiny)--smoke[Use the smoke shape and a recursive directory source]' \
            '--directory[Directory for tiny/smoke mode]:directory:_files -/' \
            '(-h --help)'{-h,--help}'[Print help]' '1:training YAML:_files'
        return
    fi
    _arguments \
        '(-m --model)'{-m,--model}'[Convert this GGUF file, checkpoint directory or HF repo instead of training]:model:_files -g "*.gguf"' \
        '(-a --architecture)'{-a,--architecture}'[Architecture trained, overriding the manifest]:architecture:(qwen4exp qwen35moe)' \
        '(-ts --training-size)'{-ts,--training-size}'[Training size for this run, overriding the manifest]:size:' \
        '--moe[Mixture of experts trained, overriding the manifest]:key=value,...:' \
        '(--no-mtp)--mtp[Train a multi-token-prediction head in the model, overriding the manifest]' \
        '(--mtp)--no-mtp[Leave the multi-token-prediction head out, when training or converting]' \
        '(-q --quantization)'{-q,--quantization}'[Weight format written, overriding the manifest]:quantization:_orangu_gguf_quantizations' \
        '(-cs --context-size)'{-cs,--context-size}'[Context length the model declares, overriding the manifest]:n:' \
        '(-o --output)'{-o,--output}'[Where the model is written, overriding the manifest]:output:_files' \
        '--imatrix[Fit the quantization to this importance matrix file or HF repo]:imatrix:_files' \
        '--calibration[Measure an importance matrix over this text and fit the quantization to it]:calibration:_files' \
        '--imatrix-out[With --calibration, write the measured importance matrix here and stop]:imatrix-out:_files' \
        '--list-quantizations[List the weight formats a manifest'"'"'s quantization accepts]' \
        '--max-size[With -q auto, the most bytes of weights the file may take]:size:' \
        '--max-kl[With -q auto, the most KL from the source over the calibration text]:nats:' \
        '--kl-chunks[With -q auto or --kl, the 512-token chunks of the text KL is measured over]:chunks:' \
        '*--tensor-type[Write tensors whose name matches PATTERN as TYPE (repeatable)]:pattern=type:' \
        '--info[Print a compact summary of a model file]:model:_files -g "*.gguf"' \
        '--dump[Print a model file'"'"'s metadata and tensor table]:model:_files -g "*.gguf"' \
        '--hash[Print a content hash of every tensor in a model file]:model:_files -g "*.gguf"' \
        '--compare[Compare two model files'"'"' metadata and tensors]:a:_files -g "*.gguf":b:_files -g "*.gguf"' \
        '--split-max-size[Write the model as shards of at most SIZE each]:size:' \
        '--split-max-tensors[Write the model as shards of at most N tensors each]:n:' \
        '--keep-split[Write a shard set as the source set is cut]' \
        '--merge[Join a shard set, named by its first shard, into one file]:model:_files -g "*.gguf"' \
        '--virtual[Write the virtual model this JSON manifest describes to -o]:manifest:_files -g "*.json"' \
        '(-f --force)'{-f,--force}'[With --virtual, replace an existing file without asking]' \
        '*--set[Set a metadata key, in place when no format is given (repeatable)]:key=type\:value:' \
        '*--delete[Delete a metadata key, in place when no format is given (repeatable)]:key:' \
        '*--override-kv[Write this metadata key into the output (repeatable)]:key=type\:value:' \
        '--pure[Quantize every tensor that may be to the format'"'"'s base type]' \
        '--allow-requantize[Accept a quantized source, rounding its tensors a second time]' \
        '--worker[Join the \[workers\] channel as a node that takes a share of building a model]' \
        '--channel[List the nodes of the \[workers\] channel, servers and gguf nodes]' \
        '--config[Read \[workers\] from this file instead of orangu-gguf.conf]:file:_files' \
        '--background[Run in the background, with all output in the log file and none on the console]' \
        '--perplexity[Print the perplexity of the -m model over this text]:text:_files' \
        '--kl[Print how far CANDIDATE'"'"'s predictions are from SOURCE'"'"'s over --text]:source:_files -g "*.gguf":candidate:_files -g "*.gguf"' \
        '--text[With --kl, the text both models read]:text:_files' \
        '--device[Where --kl, --perplexity, -q auto and --calibration read: auto, cpu, a card by number or name, cuda[:N], rocm[:N]]:device:(auto cpu cuda rocm)' \
        '--kl-save[With --kl, record the result in CANDIDATE'"'"'s metadata]' \
        '--flamegraph[Record a CPU flamegraph of the run and render it here]:path:_files' \
        '--flamegraph-freq[Sampling frequency in Hz for --flamegraph]:hz:' \
        '--flamegraph-call-graph[Call-graph mode for --flamegraph]:mode:(fp dwarf)' \
        '--flamegraph-png[Also render a PNG beside the flamegraph SVG]' \
        '(-s --shell-completions)'{-s,--shell-completions}'[Print shell completion script for the detected shell and exit]' \
        '(-h --help)'{-h,--help}'[Print help]' \
        '(-V --version)'{-V,--version}'[Print version]' \
        '1:manifest or command:_orangu_gguf_manifest_or_command'
}

_orangu_gguf "$@"
"#;

pub const FISH: &str = r#"# fish completion for orangu-gguf
#
# Quick setup — add to ~/.config/fish/config.fish:
#   env SHELL=fish orangu-gguf -s | source
#
# Or write once to the fish completions directory:
#   env SHELL=fish orangu-gguf -s > ~/.config/fish/completions/orangu-gguf.fish

# Completes -q/--quantization with every weight format from
# `orangu-gguf --list-quantizations`'s output.
function __orangu_gguf_quantizations
    orangu-gguf --list-quantizations 2>/dev/null | awk '{print $1}'
end

# The positional MANIFEST: a JSON or YAML file.
complete -c orangu-gguf -n '__fish_is_first_arg' -f -a wizard -d 'Create a training YAML manifest'
complete -c orangu-gguf -n '__fish_seen_subcommand_from wizard' -l tiny -d 'Use the tiny shape and a recursive directory source'
complete -c orangu-gguf -n '__fish_seen_subcommand_from wizard' -l smoke -d 'Use the smoke shape and a recursive directory source'
complete -c orangu-gguf -n '__fish_seen_subcommand_from wizard' -l directory -r -a '(__fish_complete_directories)' -d 'Directory for tiny/smoke mode'
complete -c orangu-gguf -n '__fish_is_first_arg' -k -a '(__fish_complete_suffix .json; __fish_complete_suffix .yaml; __fish_complete_suffix .yml)'
complete -c orangu-gguf -s m -l model              -r -k -a '(__fish_complete_suffix .gguf)' -d 'Convert this GGUF file, checkpoint directory or HF repo instead of training'
complete -c orangu-gguf -s a -l architecture       -x -a 'qwen4exp qwen35moe' -d 'Architecture trained, overriding the manifest'
complete -c orangu-gguf -o ts -l training-size     -x -d 'Training size for this run, overriding the manifest'
complete -c orangu-gguf      -l moe                -x -d 'Mixture of experts trained, overriding the manifest'
complete -c orangu-gguf      -l mtp                -d 'Train a multi-token-prediction head in the model, overriding the manifest'
complete -c orangu-gguf      -l no-mtp             -d 'Leave the multi-token-prediction head out, when training or converting'
complete -c orangu-gguf -s q -l quantization       -x -a '(__orangu_gguf_quantizations)' -d 'Weight format written, overriding the manifest'
complete -c orangu-gguf -o cs -l context-size      -x -d 'Context length the model declares, overriding the manifest'
complete -c orangu-gguf -s o -l output             -r -d 'Where the model is written, overriding the manifest'
complete -c orangu-gguf      -l imatrix            -r -d 'Fit the quantization to this importance matrix file or HF repo'
complete -c orangu-gguf      -l calibration        -r -d 'Measure an importance matrix over this text and fit the quantization to it'
complete -c orangu-gguf      -l imatrix-out        -r -d 'With --calibration, write the measured importance matrix here and stop'
complete -c orangu-gguf      -l list-quantizations    -d 'List the weight formats a manifest\'s quantization accepts'
complete -c orangu-gguf      -l max-size           -r -d 'With -q auto, the most bytes of weights the file may take'
complete -c orangu-gguf      -l max-kl             -r -d 'With -q auto, the most KL from the source over the calibration text'
complete -c orangu-gguf      -l kl-chunks           -r -d 'With -q auto or --kl, the 512-token chunks of the text KL is measured over'
complete -c orangu-gguf      -l tensor-type        -r -d 'Write tensors whose name matches PATTERN as TYPE (repeatable)'
complete -c orangu-gguf      -l info               -r -k -a '(__fish_complete_suffix .gguf)' -d 'Print a compact summary of a model file'
complete -c orangu-gguf      -l dump               -r -k -a '(__fish_complete_suffix .gguf)' -d 'Print a model file\'s metadata and tensor table'
complete -c orangu-gguf      -l hash               -r -k -a '(__fish_complete_suffix .gguf)' -d 'Print a content hash of every tensor in a model file'
complete -c orangu-gguf      -l compare            -r -k -a '(__fish_complete_suffix .gguf)' -d 'Compare two model files\' metadata and tensors'
complete -c orangu-gguf      -l split-max-size     -r -d 'Write the model as shards of at most SIZE each'
complete -c orangu-gguf      -l split-max-tensors  -r -d 'Write the model as shards of at most N tensors each'
complete -c orangu-gguf      -l keep-split            -d 'Write a shard set as the source set is cut'
complete -c orangu-gguf      -l merge              -r -k -a '(__fish_complete_suffix .gguf)' -d 'Join a shard set, named by its first shard, into one file'
complete -c orangu-gguf      -l virtual            -r -k -a '(__fish_complete_suffix .json)' -d 'Write the virtual model this JSON manifest describes to -o'
complete -c orangu-gguf -s f -l force                 -d 'With --virtual, replace an existing file without asking'
complete -c orangu-gguf      -l set                -r -d 'Set a metadata key, in place when no format is given (repeatable)'
complete -c orangu-gguf      -l delete             -r -d 'Delete a metadata key, in place when no format is given (repeatable)'
complete -c orangu-gguf      -l override-kv        -r -d 'Write this metadata key into the output (repeatable)'
complete -c orangu-gguf      -l pure                  -d 'Quantize every tensor that may be to the format\'s base type'
complete -c orangu-gguf      -l allow-requantize      -d 'Accept a quantized source, rounding its tensors a second time'
complete -c orangu-gguf      -l worker                -d 'Join the [workers] channel as a node that takes a share of building a model'
complete -c orangu-gguf      -l channel               -d 'List the nodes of the [workers] channel, servers and gguf nodes'
complete -c orangu-gguf      -l config             -r -d 'Read [workers] from this file instead of orangu-gguf.conf'
complete -c orangu-gguf      -l background            -d 'Run in the background, with all output in the log file and none on the console'
complete -c orangu-gguf      -l perplexity         -r -d 'Print the perplexity of the -m model over this text'
complete -c orangu-gguf      -l kl                 -r -k -a '(__fish_complete_suffix .gguf)' -d 'Print how far CANDIDATE\'s predictions are from SOURCE\'s over --text'
complete -c orangu-gguf      -l text               -r -d 'With --kl, the text both models read'
complete -c orangu-gguf      -l device             -r -a 'auto cpu cuda rocm' -d 'Where --kl, --perplexity, -q auto and --calibration read: auto, cpu, a card by number or name, cuda[:N], rocm[:N]'
complete -c orangu-gguf      -l kl-save               -d 'With --kl, record the result in CANDIDATE\'s metadata'
complete -c orangu-gguf      -l flamegraph         -r -d 'Record a CPU flamegraph of the run and render it here'
complete -c orangu-gguf      -l flamegraph-freq    -x -d 'Sampling frequency in Hz for --flamegraph'
complete -c orangu-gguf      -l flamegraph-call-graph -x -a 'fp dwarf' -d 'Call-graph mode for --flamegraph'
complete -c orangu-gguf      -l flamegraph-png        -d 'Also render a PNG beside the flamegraph SVG'
complete -c orangu-gguf -s s -l shell-completions     -d 'Print shell completion script for the detected shell and exit'
complete -c orangu-gguf -s h -l help                  -d 'Print help'
complete -c orangu-gguf -s V -l version               -d 'Print version'
"#;

pub const POWERSHELL: &str = r#"# PowerShell completion for orangu-gguf
#
# Quick setup - add to your $PROFILE (notepad $PROFILE):
#   orangu-gguf -s | Out-String | Invoke-Expression
#
# Or write once to a file and dot-source it from $PROFILE:
#   orangu-gguf -s > "$HOME\orangu-gguf.ps1"
#   # $PROFILE: . "$HOME\orangu-gguf.ps1"

Register-ArgumentCompleter -Native -CommandName 'orangu-gguf' -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)

    # Every word typed before the one under the cursor; $words[0] is the
    # command itself, so $prev is that when nothing else has been typed.
    $words = @($commandAst.CommandElements | ForEach-Object { $_.Extent.Text })
    if ($wordToComplete -ne '' -and $words.Count -gt 1) {
        $words = $words[0..($words.Count - 2)]
    }
    $prev = $words[-1]

    if ($words.Count -gt 1 -and $words[1] -eq 'wizard') {
        if ($wordToComplete.StartsWith('-')) {
            foreach ($name in @('--tiny', '--smoke', '--directory', '-h', '--help')) {
                if ($name -like "$wordToComplete*") {
                    [System.Management.Automation.CompletionResult]::new($name, $name, 'ParameterName', 'Print help')
                }
            }
        }
        return
    }

    $flags = @(
        @('-m', '--model', 'Convert this GGUF file, checkpoint directory or HF repo instead of training'),
        @('-a', '--architecture', 'Architecture trained, overriding the manifest'),
        @('-ts', '--training-size', 'Training size for this run, overriding the manifest'),
        @('--moe', 'Mixture of experts trained, overriding the manifest'),
        @('--mtp', 'Train a multi-token-prediction head in the model, overriding the manifest'),
        @('--no-mtp', 'Leave the multi-token-prediction head out, when training or converting'),
        @('-q', '--quantization', 'Weight format written, overriding the manifest'),
        @('-cs', '--context-size', 'Context length the model declares, overriding the manifest'),
        @('-o', '--output', 'Where the model is written, overriding the manifest'),
        @('--imatrix', 'Fit the quantization to this importance matrix file or HF repo'),
        @('--calibration', 'Measure an importance matrix over this text and fit the quantization to it'),
        @('--imatrix-out', 'With --calibration, write the measured importance matrix here and stop'),
        @('--list-quantizations', 'List the weight formats a manifest''s quantization accepts'),
        @('--max-size', 'With -q auto, the most bytes of weights the file may take'),
        @('--max-kl', 'With -q auto, the most KL from the source over the calibration text'),
        @('--kl-chunks', 'With -q auto or --kl, the 512-token chunks of the text KL is measured over'),
        @('--tensor-type', 'Write tensors whose name matches PATTERN as TYPE (repeatable)'),
        @('--info', 'Print a compact summary of a model file'),
        @('--dump', 'Print a model file''s metadata and tensor table'),
        @('--hash', 'Print a content hash of every tensor in a model file'),
        @('--compare', 'Compare two model files'' metadata and tensors'),
        @('--split-max-size', 'Write the model as shards of at most SIZE each'),
        @('--split-max-tensors', 'Write the model as shards of at most N tensors each'),
        @('--keep-split', 'Write a shard set as the source set is cut'),
        @('--merge', 'Join a shard set, named by its first shard, into one file'),
        @('--virtual', 'Write the virtual model this JSON manifest describes to -o'),
        @('-f', 'With --virtual, replace an existing file without asking'),
        @('--force', 'With --virtual, replace an existing file without asking'),
        @('--set', 'Set a metadata key, in place when no format is given (repeatable)'),
        @('--delete', 'Delete a metadata key, in place when no format is given (repeatable)'),
        @('--override-kv', 'Write this metadata key into the output (repeatable)'),
        @('--pure', 'Quantize every tensor that may be to the format''s base type'),
        @('--allow-requantize', 'Accept a quantized source, rounding its tensors a second time'),
        @('--worker', 'Join the [workers] channel as a node that takes a share of building a model'),
        @('--channel', 'List the nodes of the [workers] channel, servers and gguf nodes'),
        @('--config', 'Read [workers] from this file instead of orangu-gguf.conf'),
        @('--background', 'Run in the background, with all output in the log file and none on the console'),
        @('--perplexity', 'Print the perplexity of the -m model over this text'),
        @('--kl', 'Print how far CANDIDATE''s predictions are from SOURCE''s over --text'),
        @('--text', 'With --kl, the text both models read'),
        @('--device', 'Where --kl, --perplexity, -q auto and --calibration read: auto, cpu, a card by number or name, cuda[:N], rocm[:N]'),
        @('--kl-save', 'With --kl, record the result in CANDIDATE''s metadata'),
        @('--flamegraph', 'Record a CPU flamegraph of the run and render it here'),
        @('--flamegraph-freq', 'Sampling frequency in Hz for --flamegraph'),
        @('--flamegraph-call-graph', 'Call-graph mode for --flamegraph: fp or dwarf'),
        @('--flamegraph-png', 'Also render a PNG beside the flamegraph SVG'),
        @('-s', '--shell-completions', 'Print shell completion script for the detected shell and exit'),
        @('-h', '--help', 'Print help'),
        @('-V', '--version', 'Print version')
    )

    function Offer([string[]]$candidates) {
        foreach ($candidate in $candidates) {
            if ($candidate -like "$wordToComplete*") {
                [System.Management.Automation.CompletionResult]::new($candidate, $candidate, 'ParameterValue', $candidate)
            }
        }
    }

    # -q/--quantization: every weight format from `orangu-gguf --list-quantizations`.
    function Quantizations {
        & orangu-gguf --list-quantizations 2>$null | ForEach-Object { (-split $_)[0] }
    }

    switch ($prev) {
        # A path (the manifest, a model, an output): PowerShell's own completion takes over.
        { $_ -in '-m', '--model', '-o', '--output', '--imatrix', '--calibration', '--imatrix-out', '--flamegraph', '--info', '--dump', '--hash', '--compare', '--merge', '--virtual', '--config', '--perplexity', '--kl', '--text' } { return }
        { $_ -in '-q', '--quantization' } { return Offer (Quantizations) }
        { $_ -in '-a', '--architecture' } { return Offer @('qwen4exp', 'qwen35moe') }
        '--flamegraph-call-graph' { return Offer @('fp', 'dwarf') }
        { $_ -in '-ts', '--training-size', '--moe', '-cs', '--context-size', '--flamegraph-freq' } { return }
    }

    if ($words.Count -eq 1 -and -not $wordToComplete.StartsWith('-')) {
        Offer @('wizard')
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
    }
}
"#;

#[cfg(all(test, unix))]
mod tests {
    use super::BASH;
    use std::{fs, process::Command};

    /// Exercise the shipped script in Bash, not a reimplementation of its matching.
    fn complete(previous: &[&str], prefix: &str, files: &[&str], dirs: &[&str]) -> Vec<String> {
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
COMP_WORDS=(orangu-gguf "$@")
COMP_CWORD=$((${#COMP_WORDS[@]} - 1))
_orangu_gguf
for candidate in "${COMPREPLY[@]}"; do printf '%s\0' "$candidate"; done
"#
        );
        let output = Command::new("bash")
            .args(["--noprofile", "--norc", "-c", &script, "completion-test"])
            .args(previous)
            .arg(prefix)
            .env("LC_ALL", "C")
            .env_remove("BASH_ENV")
            .current_dir(dir.path())
            .output()
            .expect("Bash is required to test its completion script");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stderr.is_empty(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let mut matches: Vec<_> = output
            .stdout
            .split(|b| *b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8(s.to_vec()).unwrap())
            .collect();
        matches.sort();
        matches
    }

    #[test]
    fn bash_keeps_spaces_tabs_and_backslashes_in_model_paths() {
        for flag in ["-m", "--model"] {
            for name in ["my model.gguf", "my\tmodel.gguf", "my\\model.gguf"] {
                assert_eq!(
                    complete(&[flag], "my", &[name, "my notes.txt"], &[]),
                    [name]
                );
            }
            assert_eq!(complete(&[flag], "my", &[], &["my models"]), ["my models"]);
        }
    }

    #[test]
    fn bash_keeps_file_arguments_in_one_candidate() {
        for flag in [
            "-o",
            "--output",
            "--imatrix",
            "--calibration",
            "--imatrix-out",
            "--flamegraph",
            "--info",
            "--dump",
            "--hash",
            "--compare",
            "--merge",
            "--virtual",
            "--config",
            "--perplexity",
            "--kl",
            "--text",
        ] {
            assert_eq!(
                complete(&[flag], "my", &["my file.txt"], &[]),
                ["my file.txt"],
                "{flag}"
            );
        }
    }

    #[test]
    fn bash_completes_the_second_compare_and_kl_path() {
        let files = [
            "reference model.gguf",
            "candidate [1].gguf",
            "candidate a.yaml",
        ];
        for flag in ["--compare", "--kl"] {
            assert_eq!(
                complete(&[flag, files[0]], "candidate [", &files, &[]),
                ["candidate [1].gguf"],
                "{flag}"
            );
            assert_eq!(
                complete(&[flag, files[0], files[1]], "candidate", &files, &[]),
                ["candidate a.yaml"],
                "{flag}"
            );
        }
    }

    #[test]
    fn bash_keeps_manifest_paths_and_extension_filters() {
        assert_eq!(
            complete(
                &[],
                "my",
                &[
                    "my a.json",
                    "my b.yaml",
                    "my c.yml",
                    "my notes.txt",
                    "my model.gguf"
                ],
                &["my manifests"]
            ),
            ["my a.json", "my b.yaml", "my c.yml", "my manifests"]
        );
    }

    #[test]
    fn bash_does_not_expand_wildcard_characters_in_candidates() {
        for (previous, suffix) in [
            (&["-m"][..], "gguf"),
            (&["--output"][..], "gguf"),
            (&[][..], "yaml"),
        ] {
            let literal = format!("weights[1].{suffix}");
            let other = format!("weights1.{suffix}");
            assert_eq!(
                complete(previous, "weights[", &[&literal, &other], &[]),
                [literal]
            );
        }
    }

    #[test]
    fn bash_returns_no_candidates_when_nothing_matches() {
        for previous in [&[][..], &["-m"][..], &["--output"][..]] {
            assert!(complete(previous, "missing", &["model.gguf"], &[]).is_empty());
        }
    }

    #[test]
    fn bash_offers_the_wizard_and_its_file_argument() {
        assert_eq!(complete(&[], "wiz", &[], &[]), ["wizard"]);
        assert_eq!(
            complete(&["wizard"], "my", &["my training.yaml"], &[]),
            ["my training.yaml"]
        );
        assert_eq!(complete(&["wizard"], "--he", &[], &[]), ["--help"]);
        assert!(complete(&["wizard"], "--mo", &[], &[]).is_empty());
        assert_eq!(complete(&["wizard"], "--ti", &[], &[]), ["--tiny"]);
        assert_eq!(complete(&["wizard"], "--sm", &[], &[]), ["--smoke"]);
        assert_eq!(complete(&["wizard"], "--di", &[], &[]), ["--directory"]);
    }

    #[test]
    fn bash_still_completes_flags_and_fixed_values() {
        assert_eq!(complete(&[], "--qua", &[], &[]), ["--quantization"]);
        assert_eq!(
            complete(&["-a"], "qwen", &[], &[]),
            ["qwen35moe", "qwen4exp"]
        );
        assert_eq!(complete(&["--device"], "c", &[], &[]), ["cpu", "cuda"]);
        assert_eq!(complete(&[], "--inf", &[], &[]), ["--info"]);
        assert_eq!(complete(&[], "--virt", &[], &[]), ["--virtual"]);
    }
}
