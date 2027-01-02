\newpage

# Building a model

`orangu-gguf` builds a model file. It has two jobs, and they are the two
ends of one pipeline:

- **Train one from nothing.** Given a JSON manifest of
  permissively-licensed repositories, it clones them, trains a tokenizer on
  what it finds, packs the text into tokens, pretrains a transformer from
  random weights, and writes the result as a GGUF file that
  `orangu-server` serves directly.
- **Convert one you already have.** Given an existing full-precision model
  — a GGUF file, or a Hugging Face checkpoint directory — it writes it out
  at the weight format you ask for: `BF16`, `Q6_K`, `Q4_K_M`, or any of
  the dozen in *Weight formats* below.

There is nothing to install beside the binary, and no conversion step
between the two: what training produces is already the file the server
loads.

## Quick start

Generate a training manifest by answering a few questions:

```sh
orangu-gguf wizard my-training.yaml
```

Without a filename, the wizard creates `training.yaml`. The main questions
come first, with these defaults:

```text
Training size [1b]: 1b
Active size [0]: 0
Mixture of Experts [0]: 0
Multi-Token Prediction [No]: No
```

Enter accepts the grey default. Total size accepts parameter counts such
as `1B`, `3B` or `27T`, up to `27T`. Active size accepts `0` for the normal
size selection, or a count up to `854B` that is smaller than the total.
An expert count of `0` retains the engine's automatic mixture; an explicit
count is from 2 to 512 (at least the preset's active experts when a named
size such as `1b` is chosen). For example, total `3B`, active `1B`, 16 experts and
MTP `Yes` produce `training_size: 3B-A1B`, `moe: {experts: 16}` and
`mtp: true`, with the other mixture settings filled by the size resolver.
The training engine validates whether the requested shape can be built.

Model name, an optional base GGUF, architecture, context, weight format
and sources follow. Context choices range from `32k` through `1M`, with
`256k` selected by default. Training runs on the CPU and larger sizes can
take days.

For a small pipeline trial, keep the tiny/smoke shapes out of the main
size questions and select one explicitly:

```sh
orangu-gguf wizard --tiny --directory ./my-project tiny-training.yaml
orangu-gguf wizard --smoke smoke-training.yaml
```

These modes skip the four size questions and suggest the chosen directory
as the source; without `--directory`, they use the current directory.
Declare its licence and confirm the manifest as usual. The directory is
saved as an absolute path. When training is explicitly started later,
the normal corpus loader reads it recursively with its usual file and
directory exclusions. The wizard itself does not traverse or train on it.

The wizard validates and previews the YAML, then asks before saving. It
never replaces an existing file, downloads training sources or starts training.
End the input or decline to save to leave no manifest behind. Source
licences must be OSI-approved identifiers; the wizard does not inspect
the sources' licence files or enable `allow_any_license`.

At **Source**, Up/Down suggests large open source projects and Tab completes
their URLs. Known suggestions include their declared licence. For another
GitHub Git URL, the wizard tries the repository's public licence metadata
with an anonymous HTTPS request, a three-second timeout and a 64 KiB limit.
It sends no credentials and follows no redirects. Offline, unsupported,
ambiguous or missing metadata falls back to the licence menu. Confirm or
change the suggested licence; **Type**, at the end, accepts another
OSI-approved SPDX identifier. These are declarations, not a legal audit
of every file in a source.

Giving a **Base GGUF** creates a LoRA adaptation manifest. Add conversation
JSONL files to enable the **Tools** checklist: every available tool starts
`[x]`; use Up/Down and Space to toggle `[x]` / `[ ]`, then Enter to accept.
The selected names populate `tools` for conversations without their own
tool list. Tools are omitted from a new-model corpus run because they
require conversations and a base model. Generating YAML never executes a
tool. With redirected input, menus accept names or numbers; the tools
answer accepts `all`, `none` or comma-separated names without ANSI codes.

The generated YAML groups settings under comments and fills the normal
training defaults, including batching, corpus preparation, progress and
checkpoint intervals. Model size supplies the MoE settings and learning
rate. A base model supplies its architecture, context and vocabulary;
LoRA settings use the training parser's defaults. `epochs` determines the
step count once the corpus is packed. Work and output paths retain the
normal training defaults. Formats needing calibration and other advanced
settings can be added to the YAML afterward.

Review the generated file, then train with it:

```sh
orangu-gguf my-training.yaml
```

Rewrite a model you already have at 4-bit:

```sh
orangu-gguf -m ./my-model-BF16.gguf -q q4_k_m
```

Train a small one, end to end, from three repositories:

```sh
cat > corpus.json <<'JSON'
{
  "name": "my-model",
  "training_size": "smoke",
  "context_size": "8k",
  "repositories": [
    { "url": "https://github.com/BurntSushi/ripgrep",  "license": "MIT" },
    { "url": "https://github.com/sharkdp/fd",          "license": "Apache-2.0" },
    { "url": "https://github.com/rust-lang/rustlings", "license": "MIT" }
  ]
}
JSON

orangu-gguf corpus.json
```

The manifest is the whole command: the size, the context length, the weight
format, the corpus and the schedule all live in it, and everything it does
not mention takes a documented default. How long
a run takes and how much memory it uses depend on the machine (see
[Which size for what](#which-size-for-what)). `smoke` exists to
prove the whole pipeline works on your machine before you commit a week to
it; `tiny` is a smaller shape again, for when
the question is only whether the tool runs at all. Any other size is named by
its parameters, as in `35B-A4B`; see
[Example: XB-AYB / MoE / MTP](#example-xb-ayb-moe-mtp). Then serve what came
out, whose file name carries the size:

```sh
orangu-server ./my-model-*-BF16.gguf
```

## Supported formats

Every format `orangu-gguf` reads or writes, in one place. The sections
after this one say how each is used.

### What a model is trained on

The manifest itself is JSON or YAML. Each source it names is one of:

| Source | How it is named |
|:---|:---|
| A Git repository | a remote (`https://…`, `git@…`) or a local path containing `.git` |
| A directory of files | a local path |
| An archive | `.tar.gz`, `.tgz`, `.tar.bz2`, `.tbz2`, `.tbz`, `.tar`, `.zip`, local or remote |
| A PDF | a `.pdf` path or URL |

Inside a source, these files are trained on:

| Kind | Files |
|:---|:---|
| Documents | `.pdf` (its text layer), `.md`, `.rst`, `.adoc`, `.txt`, `.html` |
| Source code | `.c`, `.h`, `.cc`, `.cpp`, `.cxx`, `.hpp`, `.cs`, `.go`, `.hs`, `.java`, `.js`, `.jsx`, `.mjs`, `.ts`, `.tsx`, `.kt`, `.lua`, `.ml`, `.php`, `.pl`, `.py`, `.r`, `.rb`, `.rs`, `.scala`, `.swift`, `.zig`, `.sql`, `.css` |
| Scripts and configuration | `.sh`, `.bash`, `.zsh`, `.vim`, `.toml`, `.yaml`, `.yml` |
| Files known by name | `Makefile`, `makefile`, `Dockerfile`, `CMakeLists.txt`, `README`, `LICENSE`, `COPYING` |
| Compressed | any of the above as `.gz` or `.bz2`, judged by the name underneath |

Extensions are matched without regard to case. Left out, and counted in
the corpus line: other file types; minified and bundled files (`.min.`,
`.bundle.`) and lock files (`.lock`); files that are not UTF-8 or contain
a NUL byte; files over `max_file_size` (PDFs excepted); PDFs without a
text layer (scans); and generated or vendored trees (`.git`, `.hg`,
`.svn`, `.venv`, `__pycache__`, `build`, `dist`, `node_modules`, `out`,
`target`, `third_party`, `vendor`).

### What is converted

| Input | Accepted |
|:---|:---|
| GGUF | one file, or a shard set named by its first shard; F32, F16 or BF16 weights, or quantized ones with `--allow-requantize` |
| Hugging Face checkpoint | `*.safetensors` weights in F32, F16, BF16, FP8 (`F8_E4M3`, `F8_E5M2`) or packed FP4, the last two with their scales, one file or a shard set with `model.safetensors.index.json` (`consolidated.safetensors.index.json` for Mistral Large 4), beside `config.json`, `tokenizer.json` (`tiktoken.model` for Kimi K3) and `tokenizer_config.json`; a local directory or a repository name |
| A listed model | a name or `NR` from `orangu-server list` |

The architectures a checkpoint may be are listed under
[Converting a Hugging Face checkpoint](#converting-a-hugging-face-checkpoint).

### Importance matrices and calibration text

| Input | Accepted |
|:---|:---|
| `--imatrix` | a GGUF importance matrix (`*.imatrix.gguf`), the older binary format (`*.imatrix`, `*.dat`), or a Hugging Face repository that publishes either |
| `--calibration` | a UTF-8 text file |

### What is written

| Output | Format |
|:---|:---|
| Model | GGUF, one file or shards cut by `--split-max-size` or `--split-max-tensors`; any weight format in [Weight formats](#weight-formats), and `orangu-gguf --list-quantizations` lists them |
| Importance matrix | GGUF, from `--imatrix-out` |
| Training checkpoint | `checkpoint.bin` in the work directory, read back to resume |

## The manifest

The manifest is the whole build. Every setting of a run lives in it, the
training material lives under `repositories`, and nothing is passed on the
command line that the file cannot say — which is what makes a build
reproducible. The file *is* the description of the model, and re-running it
months later against a newer binary produces the same thing.

Reproducible means bit-for-bit, and it does not depend on the machine's
parallel width: the same manifest and the same `seed` write the same file
on one core or on thirty-two.

A manifest is JSON, or YAML when its name ends in `.yaml` or `.yml`; the
keys are the same in both.

The smallest useful manifest is the material and nothing else, because
every other field has a default:

```json
{
  "repositories": [
    { "url": "https://github.com/owner/repo", "license": "MIT" }
  ]
}
```

That trains a 1B model at a 256k context and writes it as BF16. The full
form says everything out loud:

```json
{
  "name": "orangu-code",
  "license": "Apache-2.0",
  "description": "A small code model trained on permissive Rust and C.",

  "architecture": "qwen4exp",
  "training_size": "1b",
  "moe": { "experts": 32, "used": 4 },
  "mtp": true,
  "context_size": "256k",
  "quantization": "bf16",
  "vocab_size": 32768,

  "sequence_length": 2048,
  "batch": 4,
  "epochs": 1,
  "seed": 1,
  "checkpoint_every": 200,

  "repositories": [
    { "url": "https://github.com/owner/repo", "license": "MIT" },
    { "url": "https://github.com/other/repo", "license": "ISC", "branch": "stable" }
  ]
}
```

An unknown key is an error rather than being ignored. A misspelled
`traning_size` that silently trained the default size for a week is a worse
outcome than a parse failure.

### Identity

| Field | Default | Meaning |
|:---|:---|:---|
| `name` | `orangu` | The model's name, and the stem of the file written |
| `license` | *(none)* | The licence the **model** is published under. Absent writes no such key rather than inventing one |
| `description` | *(none)* | Free text, written into the file |

### The model

| Field | Default | Meaning |
|:---|:---|:---|
| `init` | *(none)* | A model file to start from instead of random weights: `qwen4exp` or `qwen35moe`, or with `lora` `llama`, `qwen2`, `qwen3` and `qwen3moe`; see [Starting from a model](#starting-from-a-model) |
| `lora` | *(none)* | Train low-rank adapters on the `init` model instead of its weights, written as a `peft` directory too: `{"rank": 16, "alpha": 32}`. See [LoRA](#lora) |
| `conversations` | *(none)* | JSONL files of conversations to train on, alone or beside the repositories, learning only what the assistant says; needs `init`. See [Training on conversations](#training-on-conversations) |
| `tools` | *(none)* | orangu tools, by name, offered to every conversation that lists none of its own, such as `download_url` and `git_clone`; needs `conversations`. See [Tools in conversations](#tools-in-conversations) |
| `architecture` | `qwen4exp` | `qwen4exp` or `qwen35moe`; see [Sizes](#sizes) |
| `training_size` | `1b` | `tiny`, `smoke`, `1b`, or any size by its name, such as `35B-A4B`, for either architecture; see [Any size, by its name](#any-size-by-its-name) |
| `moe` | *(per size)* | The mixture of experts, where it differs from the size's own; see [Mixture of experts](#mixture-of-experts) |
| `mtp` | `true` | Train a multi-token-prediction head in the model; see [Multi-token prediction](#multi-token-prediction) |
| `context_size` | `256k` | The context length the model declares. Accepts `8192`, `8k`, `1M` |
| `quantization` | `bf16` | The weight format written |
| `calibration` | *(none)* | A text the trained model reads before it is written, measuring the importance matrix the weights are fitted to; required by the formats below three bits |
| `vocab_size` | `32768` | Tokens in a newly trained vocabulary |
| `chat_template` | *(ChatML)* | The Jinja2 template written as `tokenizer.chat_template`; `""` writes none |

### Training

| Field | Default | Meaning |
|:---|:---|:---|
| `sequence_length` | `2048` | Tokens per training sequence |
| `batch` | `4` | Sequences per optimizer step |
| `steps` | *(from `epochs`)* | Optimizer steps to run |
| `epochs` | `1` | Passes over the corpus, when `steps` is absent; see [What a run trains on](#what-a-run-trains-on) |
| `learning_rate` | *(per size)* | Peak learning rate; `2e-5` with `init` |
| `seed` | `1` | Weight initialization and the order of the training sequences |
| `log_every` | `60` | Seconds between progress lines; `0` prints only the last step |
| `eval_every` | `200` | Steps between validation passes; `0` disables |
| `checkpoint_every` | `200` | Steps between checkpoints; `0` disables |
| `resume` | `false` | Continue from the checkpoint in the work directory |
| `export_only` | `false` | Write the model from the checkpoint without training further |

`log_every` is in **seconds**, unlike `eval_every` and `checkpoint_every`.
A step is seconds at `tiny` and minutes at `1b`, so a count of steps is a
different amount of output at every size — and it is worst at the size that
runs for days, which is the one somebody is watching to see that it is
still alive. A run prints a line a minute:

```
step 47/200  loss 7.6696  lr 9.23e-4  |g| 1.687  2.4k tok/s  elapsed 0d:0h:0m:20s  eta 0d:0h:1m:5s
```

The interval is wall-clock and holds *inside* a step as well as between
them — at the larger sizes one step is minutes, and a line that waited for a
step boundary would not arrive on any schedule you could predict. Those
lines name the step in flight and carry the last finished step's numbers:

```
step 1/411527  elapsed 0d:0h:4m:0s
```

The estimate is against **tokens**, not against finished steps. Tokens are
counted as each sequence lands, so it moves during a step as well as at the
end of one — the difference between an estimate and a number that stands
still for four minutes and then jumps — and it is against the run's own
average rate, so a slow patch shows up as the estimate lengthening rather
than as a rate the next line contradicts.

Whatever the interval, the last step always prints, and its rate is the
run's rather than the last minute's. Validation and checkpoints stay on
step counts: those are work the run does, not a report on it.

### What a run trains on

One epoch trains on every token once. The packed tokens are cut into sequences
of `sequence_length`, and the sequences are visited in an order `seed` gives;
only a remainder shorter than one sequence is left out. Every epoch cuts in
other places and has an order of its own. With `steps` set, the run stops or
goes on to the next epoch wherever the steps end. With [weights](#weights-and-the-mixture)
an epoch is as many tokens, and some are read more often than others.

A resumed run carries on at the sequence after its checkpoint's last. If the
corpus, its weights or `sequence_length` have changed since, the count no longer means
anything: a new epoch starts, and the run says so.

**One percent of every source is held back for validation** and never trained
on: of each repository, of its PDFs, and of the Wikipedia slice. Short files are
held back whole; a long one, such as a PDF or a Wikipedia shard, gives its
end. A source of less than about 50,000 tokens is too small to give a piece on
its own; such sources are taken together, as one source, and give their
pieces from whichever of them the turn falls on. A file
that shares much of its text with another is never chosen: having trained on
the other, the model would be measured on what it remembers. The choice
does not depend on `seed`, so runs that differ only in it are measured on the
same text.

Every `eval_every` steps the run prints the loss on that text. With more than
one kind of text in the corpus, each has a figure of its own:

```
  validation loss <all> (code <loss>, prose <loss>, PDF <loss>)
```

`code` is everything in the repositories but PDFs, their documentation
included, and `prose` is Wikipedia. The first figure weighs each by its share
of the corpus.

### The corpus

| Field | Default | Meaning |
|:---|:---|:---|
| `repositories` | *(required)* | The training material — see below |
| `wikipedia` | *(absent)* | English (or another language's) Wikipedia, as prose to train on beside the code |
| `jobs` | `4` | Repositories cloned at once |
| `near_duplicates` | `0.8` | How alike two files are from which only one is trained on, from `0.7` to `1`; see [Copies](#copies) |
| `mixture` | *(by size)* | The share of the training that is `code`, `prose`, `pdf` and `conversations`; see [Weights and the mixture](#weights-and-the-mixture) |
| `max_file_size` | `1048576` | Largest corpus file read, in bytes |
| `tokenizer_sample` | `268435456` | Bytes of corpus text the tokenizer is trained on |
| `offline` | `false` | Use the corpus already in the work directory; clone and update nothing |
| `rebuild` | `false` | Retrain the tokenizer and repack, discarding what is there |
| `allow_any_license` | `false` | Train on sources whose licence is not an OSI-approved one, instead of excluding them |

#### Copies

Public repositories hold the same files many times over: vendored libraries,
licence texts, generated code. A file with the same text as another is trained
on once. So is one that is nearly the same, such as a file with another version
in its header.

How alike two files are is the share of their runs of five words that they have
in common, whatever the space between the words. From `near_duplicates` on,
only one of them is kept: the first by the name of its source. A higher value keeps
more of them, and at `1` only files that differ in nothing but their spacing
are left out.

The run prints how many files it left out and their size, and
`near-duplicates.tsv` in the work directory lists each one with the file that
was kept and how alike they are. A short file that is mostly a licence header
can count as a copy of another with the same header; look there if you miss
one. A shard of Wikipedia is compared as one file, not by its articles.

#### Weights and the mixture

Without either field, every token of the corpus is trained on equally often.
`weight` on a repository changes how often its text is read, and `mixture` says
how much of the training is code, prose, PDFs and conversations:

```yaml
mixture:
  code: 0.7
  prose: 0.3
repositories:
  - url: https://github.com/owner/main-project
    license: MIT
    weight: 3
  - url: https://github.com/owner/other
    license: MIT
```

A token of `main-project` is read three times as often as one of `other`, and
seven sequences in ten are code. Only proportions matter, so `7` and `3` say the
same as `0.7` and `0.3`. Every kind of text the corpus has needs a share, and `0` leaves
it out. `code` is everything in the repositories but PDFs, as it is for the
validation loss.

An epoch is as many tokens as the corpus has, less any kind with a share of
`0`. What is drawn more often is read more than once in it, and what is drawn less
often is not read whole. No token comes round again before all the others drawn
as often as it have had their turn. The run prints the share of each kind and
weighted repository, and how often an epoch reads it:

```
  <name>: <share>% of the training, each token <n> times an epoch
```

A small source with a large share is read many times over, and the model then
learns it by heart.

Changing a weight or the mixture does not pack the corpus again. Validation
holds back the same text whatever they are, and weighs each kind by its size, so
runs with different mixtures can be compared.

### Paths

| Field | Default | Meaning |
|:---|:---|:---|
| `work_dir` | `~/.orangu/gguf/<manifest>` | Corpus, tokenizer, packed tokens and checkpoints |
| `output` | `<name>-<size>-<format>.gguf` | Where to write the model |
| `moments` | `f32` | How the optimizer's two moments are kept: `f32`, or `bf16` or `8bit` for less memory and smaller checkpoints; see [Smaller state](#smaller-state) |
| `state` | `memory` | Where the weights, the gradient and the optimizer's moments are while training: `memory`, or `disk` for files in the work directory; see [Larger than memory](#larger-than-memory) |

### The training material

Each entry of `repositories` names a repository and the licence it is
under:

| Field | Meaning |
|:---|:---|
| `url` | The source — a Git remote, a local repository, a directory of files, an archive, or a PDF |
| `license` | The SPDX identifier the source is under. Required |
| `branch` | A branch or tag to clone instead of the default. Git sources only |
| `weight` | How often its text is trained on, relative to the others'; `1` when absent. See [Weights and the mixture](#weights-and-the-mixture) |

Files a source holds can be left out with `exclude`, a list of glob
patterns beside `repositories`. A pattern without a `/` matches a file's
name wherever it is (`*.sh`, `CHANGELOG*`); one with a `/` matches its
path inside the source, where `*` stops at a `/` and `**` crosses any
number of them (`docs/old/*.md`, `tests/**`). The corpus line counts what
was excluded, beside what was skipped by name and by size:

```yaml
exclude:
  - "*.sh"
  - "vendor/**"
```

**A source is not always a repository**, and `orangu-gguf` works out which
it is by looking rather than assuming:

| `url` | What happens |
|:---|:---|
| `https://…`, `git@…` | `git clone --depth 1` into the work directory; a later run fetches the newest commit of its branch into that clone and resets to it |
| a local path containing `.git` | the same clone, which Git makes nearly free by hard-linking |
| a local directory | **read where it is** — a corpus directory can be tens of gigabytes, and copying it to look at it would be absurd |
| `*.tar.gz`, `*.tgz`, `*.tar.bz2`, `*.tar`, `*.zip` | unpacked into the work directory, downloading it first if it is remote |
| `*.pdf` | its text is trained on; a remote one is downloaded into the work directory, a local one is read where it is |

A PDF inside a source is read as its text too, whatever its size on disk
(`max_file_size` is for source files). Each PDF's text is extracted once
and kept under `pdf-text/` in the work directory; a PDF with no text layer
(a scan) is reported and left out. A manual in YAML:

```yaml
name: postgresql
repositories:
  - url: https://www.postgresql.org/files/documentation/pdf/19/postgresql-19-US.pdf
    license: PostgreSQL
  - url: https://github.com/postgres/postgres
    license: PostgreSQL
```

#### Training from PDF files

A model can be trained from PDF files alone. Put them in a directory and
name the directory as the source:

```json
{
  "name": "standards",
  "vocab_size": 8192,
  "allow_any_license": true,
  "repositories": [
    { "url": "/data/train", "license": "LicenseRef-Proprietary" }
  ]
}
```

Every `*.pdf` under the directory is found, however deep, and its text is
what the tokenizer and the model learn from. Plain text and source files
in the same directory are trained on beside them. Documents such as
standards, specifications and books are seldom under an OSI-approved
licence, so a manifest that trains on them sets `allow_any_license`.

The PDFs are extracted side by side, and the pages of each one side by
side, before the tokenizer is trained. The text is kept, so a later run
starts from it, and a PDF that changes is extracted again. Running
headers, page numbers and the leader dots of a table of contents are left
out. Each PDF reports a line as it is extracted, and one line sums up the
step:

```
corpus: /data/train/manual.pdf: <pages> pages, <MiB> MiB of PDF, <MiB> MiB of text in <s> s
corpus: <n> PDFs, <n> extracted (<MiB> MiB of text) in <s> s, <n> kept from earlier runs
```

Files inside a source may be compressed: a `.gz` or `.bz2` is read
through, and what decides whether it is training text is the name
*underneath* — `main.rs.gz` is Rust, `logo.png.gz` is still a picture. An
archive entry that tries to climb out of its directory is dropped rather
than unpacked.

**The licence is checked, not decorated.** A source is trained on if its
declared licence is one of the OSI-approved ones
(<https://opensource.org/license>, by SPDX identifier, deprecated
spellings like `GPL-3.0` included). Copyleft is in that set: what a corpus
licence decides is not whether a model can be trained but what the trained
weights may then be published under, and that is the manifest author's
call, not this tool's. Every licence in the corpus is written into the
finished model's metadata, so the question can be answered from the file
itself.

Anything that is *not* an OSI-approved identifier — an unrecognised name, a
source-available licence that is not open source, or a compound expression
like `MIT OR Apache-2.0`, where which licence you are relying on is a
choice this tool will not make for you — is **excluded from the corpus**
and named in the run's output. Excluded rather than fatal, because one odd
entry in a list of hundreds should not stop a run; named rather than
dropped, because a corpus quietly smaller than the manifest says is a
training run nobody can reproduce. Excluding *everything* is an error.
Setting `"allow_any_license": true` trains on them anyway; it sits in the
same file as the declarations it overrides, which is where a decision like
that belongs.

What is checked is the licence the manifest *declares*. `orangu-gguf` does
not read each repository's own `LICENSE` file to confirm the claim; making
that claim correctly is the manifest author's job, which is exactly why the
field is mandatory rather than inferred.

The list of repositories and the set of licences they were taken under are
written into the finished model file, so the weights carry their own
provenance rather than a note beside them.

### English, and where it comes from

A corpus of source code teaches a model to write code and nothing else —
not to follow an instruction, not to explain what it wrote, not to write a
sentence. Adding `wikipedia` to the manifest fixes that:

```json
"wikipedia": { "language": "en", "max_bytes": 8589934592 }
```

| Field | Default | Meaning |
|:---|:---|:---|
| `language` | `en` | The wiki's language code: `en`, `de`, `simple` |
| `max_bytes` | `8589934592` (8 GiB) | How much *extracted article text* to take |
| `date` | *(newest)* | A dump date (`YYYYMMDD`) to pin |

**Which dump, and why it matters.** Wikimedia publishes the same articles
several ways, and only one of them is already what a language model should
read:

| Dump | What is in it |
|:---|:---|
| `mediawiki_content_current` | Raw wikitext: templates, infoboxes, tables, `[[File:…\|thumb\|300px\|…]]` embeds. Needs a wikitext parser, and a hand-written one leaks citation markup into the corpus |
| `mediawiki_content_history` | The same wikitext, but *every revision of every page* — 3,374 files against 19, and the same article dozens of times over with small edits |
| **`cirrus_search_index`** | **The article text with all of that already resolved — plain running prose, line-delimited JSON, sharded, updated weekly** |

The third is what `orangu-gguf` reads, because it is the only one that
needs no parser to be wrong in. Only namespace-0 pages are taken, and only
the article `text`; the dump's `auxiliary_text` — where image captions,
table cells and navbox links live — is deliberately not read. Measured over
a thousand consecutive articles of the real dump, that leaves one mention
of an image file name (inside a citation URL) and no markup at all.

Text is written into `<work_dir>/wikipedia/` a shard at a time, and a shard
already there is not fetched again — so an interrupted download resumes,
and a second run costs nothing. The stream stops at `max_bytes`, so the cap
is what you download, not what you filter afterwards. Roughly: a gigabyte
of compressed shard yields most of a gigabyte of prose.

Wikipedia text is CC BY-SA 4.0. That is not a software licence and never
goes through the repository gate, but it is written into the model's
provenance alongside the corpus's other licences, because it bears on the
same question they do.

### A ready-made corpus, and the scripts that build it

`contrib/orangu-model/` is the whole thing ready to run: two manifests,
and a script per stage from the smoke test through BF16 to both
quantizations, plus one that installs the result. Its own `README.md` covers the settings and what each stage
costs; this is the summary.

`contrib/orangu-model/corpus.json` is the training list — this project's
own family, the large codebases it is written against, and the top of
GitHub in the three languages they are written in:

| Project | Licence |
|:---|:---|
| pgagroal, pgmoneta, pgexporter, pgvictoria | BSD-3-Clause |
| pgmoneta_mcp, orangu | **GPL-3.0-or-later** |
| pgopr, billetsys | **EPL-2.0** |
| linux | **GPL-2.0-only** |
| postgres | PostgreSQL |
| quarkus, wildfly | Apache-2.0 |

Beside them are the most-starred open source projects on GitHub in each of
**C**, **Rust** and **Java** — 54 more, from `scrcpy`, `git`, `FFmpeg` and
`php-src` through `rust`, `deno`, `ripgrep` and `alacritty` to
`spring-boot`, `guava`, `ghidra` and `dubbo`. Sixty-six in all.

Every one of them is open source, so every one trains. Nineteen are
copyleft — five of those AGPL — which bears on the licence of the finished
weights, and `corpus.json` answers that: the model is `Apache-2.0`, which
is what the file's `general.license` says.

A few of the most-starred projects in those languages are *not* in the
list, and each for the same reason — the gate is an OSI-approved SPDX
identifier, and they do not have one. `hello-algo` is CC BY-NC-SA
(non-commercial), `LeetCodeAnimation` carries no licence at all,
`advanced-java` is CC BY-SA, `curl` is under its own `curl` licence, and
`wrk` is under a *modified* Apache 2.0. Adding any of them means saying so
deliberately with `allow_any_license`.

The stages, in order:

```sh
cd contrib/orangu-model
./00-smoke.sh       # the whole pipeline, on a small corpus
./10-bf16.sh        # the real run, entirely per corpus.json
./20-q6_k.sh
./30-q4_k_m.sh
./install.sh        # into the models directory, so the server can see them
```

The scripts hold no settings of their own — everything is in the two
manifests, so changing the run means editing `corpus.json` rather than
hunting through shell. `install.sh` is the exception to "everything is in
the manifest", and only because the setting it needs is not a property of
the model: it reads the models directory out of `orangu-server.conf`, the
same file and the same key the server reads, and lays each file out as
`models--<org>--<model>-<size>-GGUF/snapshots/<rev>/` so that
`orangu-server list` shows it as `mnemosynesystems/orangu-smoke-GGUF:Q4_K_M`
rather than as a bare filename — which is also the form `--model` takes. Its
own `README.md` has the details. `00-smoke.sh` uses `corpus-smoke.json` — the four
smallest permissive projects, about 20 MB — so it clones in seconds and
keeps its output in `smoke/`. Its result is meant to be gibberish; what it
proves is that every stage runs on this machine, which is worth knowing
before committing days to the next one. Both quantization stages read the
**BF16** file rather than each other, and find it in the current directory
unless you name one.

Expect the real corpus to take a while and a fair amount of disk: the Linux
kernel alone is over a gigabyte of source at `--depth 1`, and the whole set
is several. It is also worth being honest about its scale — it is a corpus
of hundreds of millions of tokens, which is a real training set for
`smoke`, and short of the budget the `1b` size wants from a single pass
(see **Sizes** below).

## Virtual models

`--virtual` writes a virtual model: a file without weights that names a base
model and the data sources attached to its requests.

```sh
orangu-gguf --virtual handbook.json -o ~/models/handbook.gguf
```

When the file is already there, it asks before it is replaced; `-f` or
`--force` replaces it without asking.

Its manifest is not the one training reads. The fields are in the *Virtual model internals* chapter, and serving the file is the
*Virtual models* chapter.

## The command line

There is almost none of it, and that is the point. Training reads the
manifest:

```sh
orangu-gguf corpus.json
```

Converting an existing model has no manifest to read, so it takes what it
needs as arguments:

```sh
orangu-gguf -m ./my-model-BF16.gguf -q q4_k_m
```

| Option | What it does |
|:---|:---|
| `-m`, `--model` | Convert this file, listed model, checkpoint directory or Hugging Face repository instead of training |
| `-a`, `--architecture` | Override the manifest's architecture for this run: `qwen4exp` or `qwen35moe` |
| `-ts`, `--training-size` | Override the manifest's size for this run: `smoke`, or `35B-A4B` |
| `--moe KEY=VALUE,...` | Override parts of the manifest's mixture of experts: `experts=16,used=4`; see [Mixture of experts](#mixture-of-experts) |
| `--mtp`, `--no-mtp` | Train the model with or without a multi-token-prediction head, whatever the manifest says. With `-m`, `--no-mtp` leaves the source's head out of the file written; see [Multi-token prediction](#multi-token-prediction) |
| `-q`, `--quantization` | Override the weight format written |
| `-cs`, `--context-size` | Override the declared context length |
| `-o`, `--output` | Override where the model is written |
| `--imatrix FILE` | Fit the quantization to an importance matrix: a file, or a Hugging Face repository that publishes one |
| `--calibration FILE` | Measure an importance matrix over this text and fit the quantization to it; with `-q auto`, also the text its KL is measured over |
| `--imatrix-out FILE` | With `--calibration`, write the measured matrix here and stop |
| `--max-size SIZE` | With `-q auto`, the most bytes of weights the file may take |
| `--max-kl NATS` | With `-q auto`, the most KL from the source over the calibration text, in nats |
| `--kl-chunks N` | With `-q auto` or `--kl`, the chunks of 512 tokens of the text that KL is measured over |
| `--tensor-type PATTERN=TYPE` | Write tensors whose name matches `PATTERN` as `TYPE` (repeatable) |
| `--list-quantizations` | Print the weight formats and exit |
| `--info MODEL` | Print a compact summary: file size, architecture, parameters, tensor types and available model dimensions |
| `--dump MODEL` | Print a model file's metadata and tensor table |
| `--hash MODEL` | Print a SHA-256 of every tensor's stored bytes |
| `--compare A B` | Compare two model files; exits non-zero when they differ |
| `--split-max-size SIZE`, `--split-max-tensors N` | Write the model as shards; see [Shards and metadata](#shards-and-metadata) |
| `--keep-split` | Write a shard set cut where the source set is cut |
| `--merge FIRST` | Join a shard set into one file |
| `--virtual MANIFEST` | Write the virtual model a JSON manifest describes to `-o`; see the *Virtual model internals* chapter |
| `-f`, `--force` | With `--virtual`, replace an existing file without asking |
| `--set`, `--delete`, `--override-kv` | Change metadata, in place or in the file written |
| `--pure` | Quantize every tensor that may be to the format's base type |
| `--allow-requantize` | Accept a quantized source |
| `--worker` | Join the `[workers]` channel as a gguf node; see [Several machines](#several-machines) |
| `--channel` | List the channel's nodes, servers and gguf nodes |
| `--config FILE` | Read this file instead of `orangu-gguf.conf` |
| `--background` | Run in the background, with all output in the log file and none on the console; see [In the background](#in-the-background) |
| `--perplexity TEXT` | Print the perplexity of the `-m` model over the text, divided over the channel's gguf nodes when there are any |
| `--kl SOURCE CANDIDATE` | Print how far one file's predictions are from another's over `--text`, divided the same way; see [Comparing the answers](#comparing-the-answers) |
| `--text FILE` | With `--kl`, the text both models read |
| `--device DEVICE` | Where `--kl`, `--perplexity`, `-q auto` and `--calibration` read the models; see [Where models are read](#where-models-are-read) |
| `--kl-save` | With `--kl`, record the result in the candidate's metadata |
| `-s`, `--shell-completions` | Print the shell completion script and exit |

The overrides exist for the one-off — trying `smoke` before committing
to `1b`, or writing a second quantization of a model you already have.
Anything you want to keep belongs in the manifest, where the next run will
still find it. The file name carries the size but not the architecture or the
multi-token-prediction head, so give `-a`, `--moe` and `--no-mtp` runs of one
manifest an `-o` of their own. `-ts` and `-cs` are two letters behind a single dash, which
most tools read as two separate short flags; they are accepted here anyway,
in both the `-ts 1b` and `-ts=1b` spellings, alongside the long forms.

`-s`/`--shell-completions` prints a bash/zsh/fish/PowerShell completion script for the
shell detected from `$SHELL` — the same switch every orangu binary has (see
the Shell completions chapter). It completes the manifest with `.json`
files, `-m` with `.gguf` files, `-q` with the weight formats (by shelling
back out to `orangu-gguf --list-quantizations`), `-o`, `--imatrix` and `--flamegraph`
with files, and offers `-ts`/`-cs` alongside their long forms:

```sh
# bash — add to ~/.bashrc:
eval "$(SHELL=bash orangu-gguf -s)"
# zsh — write once to a directory on fpath:
mkdir -p ~/.zsh/completions
SHELL=zsh orangu-gguf -s > ~/.zsh/completions/_orangu-gguf
# In ~/.zshrc, add the directory before initializing completion:
# fpath=(~/.zsh/completions $fpath)
# autoload -Uz compinit && compinit
# fish — add to ~/.config/fish/config.fish:
env SHELL=fish orangu-gguf -s | source
# PowerShell — add to $PROFILE:
orangu-gguf -s | Out-String | Invoke-Expression
```

### In the background

`--background` detaches the run from the terminal, so it goes on when the
terminal is closed. It goes with any other option:

```sh
orangu-gguf corpus.json --background
tail -f orangu-gguf.log
```

The command returns at once and prints nothing. Everything the run would have
printed, errors included, is appended to the log file: `log_path` in the
`[orangu-gguf]` section of `orangu-gguf.conf`, else `orangu-gguf.log` in the
directory the run was started from.

```ini
[orangu-gguf]
log_path = ~/logs/orangu-gguf.log
```

A run's first line in the log has the time, the process id to stop it with,
and its arguments. Progress that a terminal shows on one changing line is
written a line at a time.

Errors are in the log too, also those that stop the run at once, such as a
manifest that does not exist, so look there when a run is not running. When
the file `--config` names cannot be read, that is said in `orangu-gguf.log`.
Only options that do not parse and a log file that cannot be written are
reported on the terminal, with a non-zero exit. There is nobody to ask, so
`--virtual` needs `--force` to replace a file.

`--background` is not available on Windows.

## Converting a Hugging Face checkpoint

A Hugging Face checkpoint — `config.json`, `tokenizer.json`,
`tokenizer_config.json` and the `*.safetensors` weights, one file or a
shard set with its `model.safetensors.index.json` — converts the same way a
GGUF file does. Name the repository:

```sh
orangu-gguf -m Qwen/Qwen3-0.6B -q bf16
```

It is looked for in the models directory — `[orangu-gguf].models` in
`orangu-gguf.conf`, else the one `orangu-server` serves from
(`[orangu-server].models` in `orangu-server.conf`) — and downloaded there when
it is not, in the same layout `orangu-server download` uses, so a second
conversion of the same model fetches nothing. A local checkpoint directory
works too: `orangu-gguf -m ./Qwen3-0.6B -q bf16`.

The file is written to `<models>/orangu-converted/<name>-<format>.gguf`,
where `orangu-server list` shows it as `<name>-<format>` and the server
serves it by that name; `-o` writes it elsewhere.

`-m` takes, in this order: a model file; a model `orangu-server list`
shows, by `MODEL` name or `NR`; a checkpoint directory; a Hugging Face
repository.

An FP8 checkpoint converts too. Each `F8_E4M3` or `F8_E5M2` weight is read
multiplied by its scales: a `weight_scale_inv` of one scale per block, or a
`weight_scale` (or `.scale`, or `.qscale_weight`) of one scale for the weight,
one per row, or one per block. Scales may be floats or `F8_E8M0` exponents,
which some checkpoints store as plain bytes.
The activation scales (`input_scale`) only matter when running in FP8 and
are not written. The file is written in the weight format `-q` asks for, as
from any other checkpoint.

The routed experts of DeepSeek V4, V4.1 and Kimi K3 are published as packed
four-bit floats (FP4), with a scale per 32 values. A quantized file keeps them
as they are, in GGUF's `MXFP4`, wherever the format asked for would give that
tensor a type of the same size or larger: the values are the published ones to
the bit. A format smaller than that quantizes them, and `F32`, `F16` and
`BF16` write them out as floats, so such a file can be calibrated and
quantized again.

MiniMax-M3's experts are FP4 as well, with an eight-bit scale per 16 values,
and are kept the same way as `NVFP4`. Each of their matrices also has one scale
of its own, which every format holds beside the stack
(`blk.N.ffn_*_exps.scale`).

Architectures converted:

| Checkpoint | Written as |
|:---|:---|
| `LlamaForCausalLM`, `LLaMAForCausalLM`, `MistralForCausalLM` | `llama` |
| `Mistral3ForConditionalGeneration`, `Ministral3ForCausalLM` | `mistral3` |
| `GraniteForCausalLM` | `granite` |
| `Qwen2ForCausalLM` | `qwen2` |
| `Qwen2VLForConditionalGeneration`, `Qwen2_5_VLForConditionalGeneration` | `qwen2vl` |
| `Qwen3ForCausalLM` | `qwen3` |
| `Qwen3VLForConditionalGeneration` | `qwen3vl` |
| `Qwen3MoeForCausalLM` | `qwen3moe` |
| `Phi3ForCausalLM` | `phi3` |
| `GemmaForCausalLM` | `gemma` |
| `Gemma3ForConditionalGeneration`, `Gemma3ForCausalLM` | `gemma3` |
| `Gemma3TextModel` | `gemma-embedding` |
| `Gemma4ForConditionalGeneration`, `Gemma4ForCausalLM` | `gemma4` |
| `EmbeddingGemma2Model` | `gemma-embedding2` |
| `Qwen3_5ForConditionalGeneration`, `Qwen3_5ForCausalLM` | `qwen35` |
| `Qwen3_5MoeForConditionalGeneration`, `Qwen3_5MoeForCausalLM` | `qwen35moe` |
| `Qwen4ExpForConditionalGeneration`, `Qwen4ExpForCausalLM` | `qwen4exp` |
| `BailingMoeV3ForCausalLM` | `bailingmoe3` |
| `DeepseekV4ForCausalLM` | `deepseek4` |
| `DeepseekV41ForCausalLM` | `deepseek41` |
| `KimiK3ForConditionalGeneration` | `kimi-k3` |
| `Qwen3NextForCausalLM` | `qwen3next` |
| `MiniMaxM3SparseForConditionalGeneration`, `MiniMaxM3SparseForCausalLM` | `minimax-m3` |
| `GlmMoeDsaForCausalLM` | `glm-dsa` |
| `Glm5NextForConditionalGeneration` | `glm5-next` |
| `MistralLarge4ForConditionalGeneration` | `mistral-large4` |
| `NemotronHForCausalLM` | `nemotron_h`, `nemotron_h_moe` |
| `NemoChonk` | `nemochonk` |
| `FlintForCausalLM` | `flint` |
| `MuseGlimmerForConditionalGeneration` | `muse-glimmer` |
| `MuseSparkForConditionalGeneration` | `muse-spark` |
| `InklingForConditionalGeneration` | `inkling` |
| `Inkling2ForConditionalGeneration` | `inkling2` |
| `Inkling2LoopForConditionalGeneration` | `inkling2_loop` |
| `WhisperForConditionalGeneration` | `whisper` |

Any other is refused by name, and Gemma 2 because `orangu-server` does not cap
attention logits as it needs. So is a checkpoint tensor the
converter has no place for, rather than being left out of a file that
would then load and answer wrong.

The exception is a vision or audio tower: it is a file of its own, so the
conversion leaves it out. The draft heads of DeepSeek V4 and V4.1, of
Qwen3-Next, of Inkling and Inkling 2 (`mtp.*`) and the draft model of Mistral
Large 4 (`mtp_dspark.*`) are left out as well.

Mistral Large 4's settings are read from its `params.json`, which goes with the
names its weights have. NemoChonk's checkpoint has only a `params.json`, which
names no class, and is known by what is in it. Its tokenizer is read from
`tekken.json`.

EmbeddingGemma's last two projections are in directories of their own,
`2_Dense` and `3_Dense`, which belong beside its `config.json`.

Inkling 2's `NVFP4` experts are kept as MiniMax-M3's are. Its `MXFP8` ones are
read and written in the planned format.

DeepSeek V4, V4.1 and Kimi K3 are published without a chat template, so the
file has none. `--override-kv tokenizer.chat_template=str:TEMPLATE` writes one.

A `Qwen3_5`, `Qwen3_5Moe`, `Qwen4Exp`, `GlmMoeDsa` or `Glm5Next` checkpoint's
multi-token-prediction
head is written into the same file as the model, as its last block; `--no-mtp`
leaves it out. See [Multi-token prediction](#multi-token-prediction).

The tokenizer is BPE: byte-level (GPT-2 style), or with byte fallback
(`▁` for a space, `<0xNN>` tokens) as Gemma writes it. Kimi K3's
`tiktoken.model` is written as a byte-level one. A byte-level
tokenizer's pre-tokenizer — how text is cut into
words before merging — is recognised from its definition in
`tokenizer.json`, and one that is not recognised is an error rather than a
guess, since a wrong guess tokenizes every prompt slightly differently from
how the model was trained. The special tokens, whether BOS and EOS are
added, and the chat template come from `tokenizer.json`'s post-processor,
then `tokenizer_config.json`, then `config.json`, in that order of
authority. A token `tokenizer_config.json` adds that `tokenizer.json` lacks
is written too. `add_bos_token` and `add_eos_token` are always written: with
nothing in the checkpoint asking for them, the tokenizer adds neither, and
the file says so. A turn that ends on a token other than EOS — `<|end|>`,
`<turn|>` — is written as `tokenizer.ggml.eot_token_id`, from
`tokenizer_config.json`'s `eot_token` or the first stop token in
`generation_config.json`, so the server stops at the end of the turn. The
sampling defaults in `generation_config.json` are written as
`general.sampling.*`.

The licence in the model card's front matter (`README.md`) is written as
`general.license` when the card is there.

`--info` summarizes a file without printing its vocabulary arrays or tensor
rows. It uses the same parameter counts as `--dump`, excluding the
multi-token-prediction head. MoE files also show the active parameter count.
Available context, layer, embedding, attention and expert metadata is shown;
missing fields are omitted. Counts for a split file are labelled as shard
counts. The summary reader skips large metadata arrays and does not map or
read tensor payloads.

```sh
orangu-gguf --info model.gguf
```

`--compare` is how a conversion is checked. Two files of the same model at
the same weight format hold the same bytes in every tensor; where the
formats differ, the largest difference between the values read back is
printed instead, as a share of the largest value — the format's rounding
when the weights are the same, and far more when they are not. Every
metadata key that differs, or is on one side only, is named, and for a list
the first entry that differs. Both sides are files, or models by the name
`orangu-server list` shows:

```sh
orangu-gguf --compare SmolLM2-360M-Instruct-F16 bartowski/SmolLM2-360M-Instruct-GGUF:F16
```

### Comparing the answers

`--compare` says how far the weights of two files are apart. `--kl` says what
that does to the model: both files read the same text, and what each predicts
for the next token is compared at every token.

```sh
orangu-gguf --kl my-model-BF16.gguf my-model-Q4_K_M.gguf --text sample.txt
```

| Line | What it says |
|:---|:---|
| `KL` | How far the candidate's predictions are from the source's on average, in nats, and the range the true value lies in with 95% certainty for text like this |
| `99th percentile` | The KL that one token in a hundred exceeds: the few places where the file is far off |
| `top-1 agreement` | How often both find the same token likeliest |
| `perplexity` | The candidate's and the source's own perplexity over the text, scored as `--perplexity` does |

A file compared with itself gives a KL of exactly zero. The KL is the number to
compare formats by. Perplexity measures how well a model predicts the text, so
a quantized file can score better than its source by luck; it cannot have a
lower KL than zero.

The text is read in chunks of 512 tokens, all of it, or the last `--kl-chunks`
of them. Two files are only comparable over the same text and the same chunks.
Use text of the kind the model will read, and not the text its importance
matrix was measured on, which flatters the file. Both models are open at the same
time, and are read on the card when there is one. Files with different vocabularies are refused,
and so is a file whose predictions are not finite numbers.

`--kl-save` records the result in the candidate, in place of an earlier one.
When the header has no room for it, the file is rewritten beside itself, which
needs its size in free space. Quantizing the file again leaves the keys out.

| Key | What it holds |
|:---|:---|
| `quantize.eval.source`, `quantize.eval.text` | Names of the source file and of the text |
| `quantize.eval.chunks`, `quantize.eval.tokens` | Chunks and tokens read |
| `quantize.eval.kl` | Mean KL |
| `quantize.eval.kl_low`, `quantize.eval.kl_high` | Its 95% interval; left out for a single chunk |
| `quantize.eval.kl_99th_percentile` | The KL that one token in a hundred exceeds |
| `quantize.eval.top1_agreement` | Share of tokens where both find the same token likeliest |
| `quantize.eval.perplexity`, `quantize.eval.perplexity_source` | Both perplexities |

### Where models are read

`--kl`, `--perplexity`, `-q auto` and `--calibration` read models on the card
`orangu-server` would choose, or on the CPU when there is none. Each prints where
it reads. A
model is read on the best card when its weights fit the card's free memory. When
they fit no one card but do fit the cards together, the layers are spread over
them, the best card filled first, and the next ones after it. Otherwise the model
is read on the CPU. A mixture's routed experts stay in the computer's memory and do
not count. The cards are Vulkan's (Metal's on a Mac); a machine without either
uses CUDA, then ROCm, as `orangu-server` does. For `--kl` the candidate is placed first. When the source does not fit
beside it, the source is read on the CPU at the same time; the figures then
include the difference between the two devices. `--device cpu` leaves it out.

| `--device` | Where |
|:---|:---|
| `auto` | The best card, or the cards together, else the CPU; the default |
| `cpu` | The CPU |
| a number or a part of a name | That card, alone |
| `cuda`, `cuda:N` or `cuda:NAME` | A CUDA card: the best, or that one |
| `rocm`, `rocm:N` or `rocm:NAME` | A ROCm card, in a build with the `rocm` feature |

A CUDA or ROCm card runs the matrix products, and the CPU the rest of the model.
Models are spread over Vulkan's cards only.

**Compare numbers from the same device only.** A card and a CPU multiply the
same weights with different kernels, which round differently, and by different
amounts for each weight format. A format can measure closer to its source on
one than on the other. `cpu` gives the same bits on every machine with the same
kind of CPU; use it where a result has to be repeated exactly. An importance
matrix differs little between them: every device counts the same rows, and the
sums differ by the rounding alone. CUDA and ROCm count them on the CPU, from the
inputs they are sent.

On a channel, every node reads on its own best device, or on its CPU when the
run asks for `cpu`.

## Sizes

Both architectures come in the same three named sizes, and in
[any other size](#any-size-by-its-name) by its parameter counts; all share one
vocabulary, so a tokenizer trained once carries across them. Every model is a
mixture of experts, so it has two counts: all its parameters, and the ones
**active** for a token, which leave out the experts the token is not sent to.
A model's name gives both, `35B-A4B` being 35 billion parameters of which 4
billion are active. The parameter counts in the tables are for the
default 32,768-token vocabulary; a smaller one takes two tensors down with
it, which is most of what `tiny` is. They leave out the
[multi-token-prediction head](#multi-token-prediction), which adds about one
block.

Every hidden and feed-forward width is a multiple of **256**, and that is a
requirement rather than a preference: 256 is the K-quants' super-block, and
a row length it does not divide cannot be a K-quant at all. The
feed-forward *down* projection is the one that decides it, because its row
length is the feed-forward width rather than the hidden one.

### `qwen4exp`, the default

A hybrid of attention and the gated delta rule, three delta-rule blocks to
one attention block, with routed experts in every feed-forward:

- **Hyper-connections.** The residual is several streams wide; each
  sub-layer reads a learned mix of them and writes back into each with a
  learned weight.
- **Gated attention** with partial rotary positions, and a **sparse-attention
  indexer** on every attention block that picks which earlier blocks of
  positions a query reads once the context passes its budget.
- **The gated delta rule**: a short causal convolution, then a recurrent
  state per value head, with a learned decay and step size.
- **Routed experts** behind a softmax router, with a shared expert beside
  them, trained with a load-balancing term.
- **An n-gram hash embedding** on block 1: each token and its predecessors
  hashed into a table, gated into the streams.

| Size | Hidden | Streams | Blocks | Heads | KV heads | Experts (used) | Expert width | Parameters |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `tiny` | 256 | 2 | 4 | 4 | 2 | 8 (2) | 256 | 28M-A23M |
| `smoke` | 768 | 2 | 8 | 6 | 2 | 16 (4) | 512 | 246M-A133M |
| `1b` | 1024 | 4 | 16 | 8 | 2 | 32 (4) | 512 | 1.1B-A368M |

### `qwen35moe`

The same hybrid on an ordinary residual: attention and the gated delta rule
in the same three-to-one pattern, and the same routed experts in every
feed-forward. Each sub-layer reads an RMSNorm of the one residual stream
and is added back to it, and an output norm precedes the output projection.
It has no hyper-connections, no sparse-attention indexer and no n-gram hash
embedding, so an attention block always reads every earlier position. The
delta rule's output gate is a SiLU, where `qwen4exp`'s is a sigmoid.

| Size | Hidden | Blocks | Heads | KV heads | Experts (used) | Expert width | Parameters |
|:---|---:|---:|---:|---:|---:|---:|:---|
| `tiny` | 256 | 4 | 4 | 2 | 8 (2) | 256 | 25M-A20M |
| `smoke` | 768 | 8 | 6 | 2 | 16 (4) | 512 | 234M-A121M |
| `1b` | 1024 | 16 | 8 | 2 | 32 (4) | 512 | 1B-A335M |

### Any size, by its name

`training_size` also takes the size itself, for either architecture: all the
parameters, then `-A` and the active ones, each with `M`, `B` or `T`.

```yaml
training_size: 35B-A4B
```

| Written | Trains |
|:---|:---|
| `35B-A4B` | 35 billion parameters, 4 billion active for a token |
| `1.5B-A400M` | 1.5 billion, 400 million active |
| `7B` | 7 billion, with the active count a model of that size usually has |
| `35b-a4b`, `35B-A4B-GGUF` | The same as `35B-A4B` |

The trainer finds the width, the depth and the mixture of experts that have
those counts, each within 1.5%. Of the shapes that do, it takes the one most
like other models of that size, with the parameters that belong together kept
in proportion. The same name, architecture and vocabulary give the same shape
every time. What `moe` names is kept as it is and the rest is found around it.
A size that no shape has is refused, and the nearest one that has is named:
the vocabulary and the smallest blocks set a floor of some twenty million
parameters, and a small active count needs a large share of the model to be
experts.

The run's header prints the shape before anything is fetched:

```
model       35B-A4B qwen4exp, context 262144
parameters  34906551680, 3952588160 of them active for a token
blocks      40 of them 2048 wide, 16 heads
experts     8 of 131 a token, 1024 wide, beside a shared one 2048 wide
```

The counts leave out the [multi-token-prediction head](#multi-token-prediction),
so a model has one name with and without it. The name becomes part of
`general.name` and of the file, `<name>-35B-A4B-BF16.gguf`, and is
`general.size_label`. `--dump` counts any GGUF file the same way.

A corpus too small for the vocabulary asked for leaves the model with fewer
tokens, and the shape is then found over those.

### Mixture of experts

Every block's feed-forward, in either architecture, is a mixture of
experts: a router sends each token to a few of the block's experts, and a
shared expert takes every token. The tables above give each size's own
mixture. `moe` in the manifest changes it, and a key left out keeps the
size's value:

```json
"training_size": "1b",
"moe": { "experts": 64, "used": 4, "width": 512, "shared_width": 1024, "balance": 0.001 }
```

| Key | `tiny` | `smoke` | `1b` | Meaning |
|:---|---:|---:|---:|:---|
| `experts` | 8 | 16 | 32 | Routed experts in each block, from 2 to 512 |
| `used` | 2 | 4 | 4 | Experts each token is sent to, at most `experts` |
| `width` | 256 | 512 | 512 | A routed expert's hidden width, a multiple of 256 |
| `shared_width` | 256 | 512 | 1024 | The shared expert's hidden width, a multiple of 256 |
| `balance` | 0.001 | 0.001 | 0.001 | The weight of the load-balancing term; `0` turns it off |

With a size given by its name, such as `35B-A4B`, a key left out is chosen to
reach the counts.

`--moe` changes the same keys for one run, over whatever the manifest says:

```sh
orangu-gguf manifest.json -ts smoke --moe experts=32,used=2 -o smoke-32x2.gguf
```

What each one costs:

- **`experts`** adds parameters. A token still passes through only `used`
  of them, so serving does no more arithmetic for it; a training step does
  take longer, because it updates every parameter whatever the tokens used,
  and the smaller the batch the more that counts. Each expert is 3 × hidden × `width` parameters in every
  block, and training holds four numbers for each parameter, so it is
  memory that limits it. Each expert also sees a smaller part of the
  corpus, so more of them need more text.
- **`used`** adds work to every token, in training and in serving, and no
  parameters.
- **`width`** adds both.
- **`shared_width`** adds both too, for every token.
- **`balance`** keeps the router from settling on a few experts and leaving
  the rest untrained. It is part of the objective only, and is not written
  into the model.

The mixture is part of what a checkpoint holds, so `resume` and
`export_only` need the one the run was started with, `balance` included; a
different one is refused. The corpus, the tokenizer and the packed tokens
do not depend on it and are reused. A value that cannot be trained is
refused before anything is fetched, and the run's header prints the mixture
in use:

```
experts     2 of 32 a token, 512 wide, beside a shared one 512 wide
```

### Multi-token prediction

Either architecture trains with a **multi-token-prediction (MTP) head**: one
more block, of the same shape as the model's attention blocks, that predicts
the token *after* the one the model itself predicts. It reads the token at a
position together with the model's own state at the position before it, and
predicts through the model's token embedding and output projection, so the
block and the few small tensors that join the two are all it adds. A server
can use its guesses as drafts and check several of them at once.

It is on by default. `"mtp": false` in the manifest trains without one, and
`--mtp` or `--no-mtp` decides for one run:

```sh
orangu-gguf manifest.json -ts smoke --no-mtp -o smoke-plain.gguf
```

The head trains together with the model. Its loss is added to the model's
with a weight of 0.3, and its gradient reaches the model's blocks too. That
is one more block of work and memory in every step. The loss printed for a
step is the objective, head included. When the run measures its held-out
text it reports the model's own loss, and the head on a line of its own: its
loss, and at how many positions its choice is the one the model makes there,
which is how often a draft of one token would be accepted.

The head is part of what a checkpoint holds. `resume` and `export_only` need
the setting the run was started with, and a checkpoint of the other kind is
refused: to continue a run that has no head, set `"mtp": false`.

**In the file.** The head is in the model's own file, never in one beside
it. It is the last block: `block_count` counts it,
`<architecture>.nextn_predict_layers` is `1`, and its tensors are
`blk.N.*` with `N` one past the model's last layer, the `blk.N.nextn.*` ones
joining the state and the token in front of the block and normalizing its
result behind it. A reader that does not use the head stops one block early.

In a shard set the whole head is in the **first** shard, whatever the limit
on a shard's size or tensor count; see
[Shards and metadata](#shards-and-metadata).

**Converting.** `-m` keeps the head a source has, from a checkpoint or a GGUF
file, and quantizes it like any other block. `--no-mtp` writes the model
without it:

```sh
orangu-gguf -m model-BF16.gguf --no-mtp -o model-BF16-plain.gguf
```

An importance matrix measured by running the model says nothing about the
head, which the model's own pass does not run. A head tensor whose format
cannot be written without importances is written as `Q4_K` instead.

**Serving.** `orangu-server` finds the head in the file and uses it where
the model's passes give it the state it reads; see
[Multi-token-prediction heads](#multi-token-prediction-heads). The answer is
the same with and without it.

### Which size for what

The two small ones have different jobs. `tiny` answers "does this machine
run the tool at all", and it answers it soonest. `smoke`
answers "does this machine run the tool *properly*", because the things that
go wrong quietly need a model shaped like a real one to go wrong in: it has
fewer key/value heads than query heads, so grouped-query attention is
actually grouped; three query heads to a key/value head, so the group is not
a power of two and an index that works by alignment stops working; eight
blocks; and matrices larger than a last-level cache, which is what makes a
measurement taken on it mean anything at the sizes below. It
also routes each token to 4 of 16 experts, and `qwen4exp`'s indexer selects
at the sequence lengths it trains on.

**These are real training runs, and they cost what training costs.**
The arithmetic is 32-bit floating point on every processor core, and the
large matrix products are shared with a GPU when the machine has one that
helps. How long a run takes depends on
the machine, the number of steps, and the tokens in each (`batch` times
`sequence_length`); fetching the corpus comes on top. The lines printed as
training runs give the pace on yours. The real sizes take far longer than
the two small ones on a corpus large enough to be worth it.

They need memory to match. Training holds
four numbers per parameter (the weight, its gradient, and the optimizer's
two moments), so a 1B-parameter run needs roughly 16 GB before activations.
[Smaller moments](#smaller-state) take less. A run whose state does not fit in the memory that is free is refused at the
start; see [Larger than memory](#larger-than-memory).
Each sequence of the batch that runs at once adds up to one more gradient.
Memory beyond that is used to keep activations, which makes a step faster,
and an eighth of the machine's memory is left free for everything else. On a
machine with little memory, `ORANGU_GGUF_CACHE_MIB=0`,
`ORANGU_GGUF_SEQUENCES=1`, `ORANGU_GGUF_POOL_MIB=0` and
`ORANGU_GGUF_MAPPED_POOL_MIB=0` use the least, for slower steps.
`checkpoint_every` and `resume` exist because a run that long will be
interrupted.

### Starting from a model

`init` names a model file to train further instead of starting from random
weights, on the corpus the manifest gives:

```yaml
init: /srv/models/base-tiny-F32.gguf
learning_rate: 2e-5
```

The file has to be `qwen4exp` or `qwen35moe` and hold every tensor its
metadata says the model has, at the shapes it says; any other file is refused,
naming what it lacks or what does not fit. A `llama`, `qwen2`, `qwen3` or
`qwen3moe` file is taken too, for a [LoRA](#lora) only: its weights are not
trained here, and a run from one without `lora` is refused. Mixtures of these
whose experts are weighed in another way than the softmax of the chosen ones
are refused as well. Its weights are read at whatever
type they are stored in. `F32` starts from exactly what was written; `BF16` or a
quantized type starts from what `orangu-server` would serve of it.

The file decides the model: `architecture`, `training_size`, `moe`, `mtp`,
`vocab_size` and `context_size` are not used. Its tokenizer packs the corpus,
and its `tokenizer.*` keys, chat template among them, are written into the new
model as they are. Streams packed with another tokenizer are packed again.

A run from a file warms up over a hundredth of its steps, at most 100, and
peaks at `2e-5` unless `learning_rate` says otherwise. The validation loss is
printed before the first step as well, so what the steps did can be read off.

Only the model is taken from the file. A checkpoint in the work directory
holds its own weights, and `resume` continues from it as from any other.

### Training on conversations

`conversations` lists JSONL files with one conversation a line, in the shape
chat requests take:

```json
{"messages": [{"role": "user", "content": "Sort these words: tiger apple"}, {"role": "assistant", "content": "apple tiger"}]}
```

```yaml
init: /srv/models/base-tiny-F32.gguf
conversations:
  - /srv/data/chat.jsonl
```

A line may carry `tools` beside `messages`, the tools the conversation
offers in the shape chat requests send them, and its assistant turns
`tool_calls` and the `tool` turns that answer them. A model learns to call
tools from such conversations:

```json
{"tools": [{"type": "function", "function": {"name": "git_clone", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}}], "messages": [{"role": "user", "content": "Get ripgrep."}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "git_clone", "arguments": "{\"url\": \"https://github.com/BurntSushi/ripgrep\"}"}}]}, {"role": "tool", "tool_call_id": "c1", "content": "{\"path\": \"/tmp/orangu-1/ripgrep\"}"}, {"role": "assistant", "content": "Cloned into /tmp/orangu-1/ripgrep."}]}
```

#### Tools in conversations

`tools` in the manifest names orangu tools, and every conversation that
lists no `tools` of its own is offered them, with the definitions orangu
gives its model. A line's own `tools` wins. An unknown or repeated name is
an error, and so is `tools` without `conversations`:

```json
{
  "init": "/srv/models/base-tiny-F32.gguf",
  "conversations": ["/srv/data/fetching.jsonl"],
  "tools": ["download_url", "git_clone"]
}
```

```yaml
init: /srv/models/base-tiny-F32.gguf
conversations:
  - /srv/data/fetching.jsonl
tools:
  - download_url
  - git_clone
```

The names are those of the *Tools* chapter: `show_file`, `create_file`,
`modify_file`, `move_file`, `delete_file`, `create_directory`,
`move_directory`, `delete_directory`, `convert_document`, `download_url`,
`git_clone`, `list_directory` and `fetch_url` among them; the error for an
unknown name lists them all. Changing `tools` packs the conversations again.

Each conversation is rendered with the chat template of the `init` file, or
with `chat_template` when the file has none, and read with its tokenizer:
the text a model is served is the text it is trained on. The model reads all
of it and learns only what the assistant says, with the template's end of turn
after each reply. A conversation without an assistant turn, or one whose
template renders an earlier turn differently once more follows it, is left out,
and the run says how many were and why the first was.

One conversation in twenty is held back for validation, and its loss too is
taken on the assistant's turns only. Changing the files or the template packs
them again.

A model trained on conversations alone can forget what it knew. With
`repositories` or `wikipedia` beside them, that text is read again during the
run, packed with the `init` file's tokenizer and learned in full, while the
conversations keep their marks. `mixture` says how much of each:

```yaml
init: /srv/models/base-tiny-F32.gguf
conversations:
  - /srv/data/chat.jsonl
repositories:
  - url: https://github.com/owner/repo
    license: MIT
mixture:
  conversations: 0.8
  code: 0.2
```

The validation loss is then printed for the conversations and the corpus
apart:

```
  validation loss <all> (code <loss>, conversations <loss>)
```

### LoRA

`lora` trains a pair of small matrices beside each projection of the `init`
model and leaves its weights as they are:

```yaml
init: /srv/models/base-tiny-F32.gguf
conversations:
  - /srv/data/chat.jsonl
lora:
  rank: 16
  alpha: 32
learning_rate: 2e-3
```

The pairs are on attention's projections, the delta rule's
(`in_proj_qkv`, `in_proj_z`, `out_proj`), every expert's, routed and
shared, or the feed-forward's, and the output head (`lm_head`) where it is not
the token embedding; the multi-token-prediction block is not adapted. The output head is what learns to write tokens the model has not
written before, such as a chat template's. Each projection is
used as `W + (alpha / rank) · B · A`, where `A` starts random and `B` at zero,
so the model starts as the file has it. Only the pairs are stepped, and
without weight decay.

Two things are written: the model with the pairs merged in, at `output`, and
the pairs themselves as a `peft` directory beside it, named after it with
`-lora` (`adapter_model.safetensors` and `adapter_config.json`). That directory
is what `orangu-server`'s `text_lora` reads onto the `init` model; see the
server's [own fine-tune](46-server.md#your-own-fine-tune-text_lora).

The `init` file can have any type, quantized ones included. Its weights are
read from the file as they are needed, in the type it has them in, and are
never written: what a run holds in memory is the pairs with their gradient and
moments, the small tensors, and what the activation cache keeps. The file's own
pages are the system's to keep or drop, so a run is fastest when the file fits
in memory beside the rest.

A checkpoint holds the pairs, their moments and the place in the data.
`resume` continues from it, beside the same `init` file and with the same
`lora` settings.

The merged model of a `llama`, `qwen2`, `qwen3` or `qwen3moe` file keeps that
file's own metadata.

The merged model is written in the format the run asks for, so beside a quantized
`init` file its weights are rounded once more. The server does the same when it
merges the pairs itself.

### Smaller state

The two moments are running means of each weight's gradient and of its square.
They steer the training and are not part of the model, and `moments` has them
kept in fewer bytes:

| `moments` | Bytes a parameter while training | In a checkpoint |
|:---|:---|:---|
| `f32` | 16 | 12 |
| `bf16` | 12 | 8 |
| `8bit` | 10 | 6 |

```yaml
moments: bf16
```

Every step is still computed in full precision, and only what is carried to the
next one is rounded. The model is therefore not the same bit for bit as with
`f32`, but it is the same on every run of the same manifest. `bf16` stays
close to `f32`. `8bit` rounds much more coarsely: it keeps three bits of a
moment's fraction, and rounds up or down by a chance that is right on average.

`moments` can be changed between a run and its continuation: a checkpoint that
holds them another way is taken over, and the run says so. Going back to `f32`
does not bring back what was rounded off.

### Larger than memory

Before anything is fetched, the run compares what its state takes, 16 bytes
for every parameter unless [`moments`](#smaller-state) makes it less, with the memory that is free, and is refused when it does
not fit. The manifest can have the state kept in files in the work directory
instead, which the system reads and writes as training goes through them:

```yaml
state: disk
work_dir: /data/my-model
```

The trained model is the same either way, and the header says which it is:

```
state       560.0 GB in files under /data/my-model
```

**This is hard on the disk, so it is never chosen for you.** Every step reads
and writes the whole state, without pause for as long as the run lasts:

- Use a fast internal disk. An external USB drive may not stand the load: one
  that drops its connection takes its filesystem offline, and everything else
  on it with it.
- It wears a solid state disk, by about 12 bytes for each parameter in every
  step (8 with `bf16` moments, 6 with `8bit`), and checkpoints come on top.
- The disk sets the pace. A larger `batch` makes more of each step, since the
  optimizer runs once for all its sequences.

The disk has to hold the state and the checkpoints, 12 bytes a parameter each
with `f32` moments, of which there are two while one replaces another; a run the disk has no room
for is refused at the start too. The files have no names and are gone when the
run ends, however it ends. What survives an interruption, or a disk that fails
under the run, is the last checkpoint. `state: disk` is not available on
Windows.

A gguf node that helps a run holds the weights and one gradient in its memory,
8 bytes a parameter, and is left out when it has less free.

### Example: XB-AYB / MoE / MTP

A model with all three, active parameters by name, a mixture of experts and a
multi-token-prediction head, is one YAML file. `X` is all its parameters and
`Y` the ones active for a token:

```yaml
# model.yaml
name: my-model
license: Apache-2.0

architecture: qwen4exp        # or qwen35moe
training_size: 35B-A4B        # XB-AYB
mtp: true                     # the multi-token-prediction head
context_size: 256k
quantization: bf16

vocab_size: 32768
sequence_length: 2048
batch: 4
epochs: 1
checkpoint_every: 200
work_dir: /data/my-model      # room for the corpus and the checkpoints
# state: disk                 # when the memory is too small; see above

repositories:
  - url: https://github.com/owner/repo
    license: MIT
```

```sh
orangu-gguf model.yaml                                          # my-model-35B-A4B-BF16.gguf
orangu-gguf -m my-model-35B-A4B-BF16.gguf -q q4_k_m             # my-model-35B-A4B-Q4_K_M.gguf
orangu-server my-model-35B-A4B-Q4_K_M.gguf
```

The mixture needs no line of its own: `X` and `Y` decide it. To choose parts of
it yourself, name them, and the rest is found around them:

```yaml
moe:
  experts: 128                # routed experts in each block
  used: 8                     # of which a token is sent to
```

The finished file belongs in a repository named for it,
`my-model-35B-A4B-GGUF`. `contrib/orangu-model/install.sh` lays it out under
such a name for `orangu-server list`.

**How X and Y come about.** Every token goes through the model's *backbone*:
the embeddings, the attention and delta-rule blocks, the routers and the shared
experts. It is sent to `used` of the routed experts in each block and passes the
others by:

```
one expert  = 3 × hidden × width
Y (active)  = backbone + blocks × used    × one expert
X (total)   = backbone + blocks × experts × one expert
```

For the `qwen4exp` `35B-A4B` above, an expert is 3 × 2048 × 1024, or 6.3M
parameters. With 40 blocks, the 8 experts used are 2.0B and the 131 there are
33.0B; the backbone is the other 1.9B.

**Choosing X**, what the model can hold. Take the largest that all of these
allow:

| Limit | What X takes | 35B |
|:---|:---|---:|
| Text | At least 20 tokens of corpus for each parameter | 700B tokens |
| Training state, in memory, or on disk with `state: disk` | 16 GB for each billion | 560 GB |
| Checkpoints on disk | 12 GB for each billion, twice | 840 GB |
| The file served, `bf16` | 2 GB for each billion | 70 GB |
| The file served, `q4_k_m` | About 0.6 GB for each billion | 21 GB |

Text is usually the first to run out. The run prints how many tokens it packed;
a twentieth of that is the X it supports. With an MTP head the first three grow
by about one block: 1/40 for a model of 40.

**Choosing Y**, what each token costs. The work of a token, in training and in
serving, follows `Y` and hardly `X`, so `Y` is the speed you need on the
machine that will serve the model: as fast as a model of `Y` parameters without
a mixture, where memory holds all `X`. At the same `X`, a larger `Y` is the
more capable model. These proportions are a good start, and what `training_size: 35B` without
an `-A` picks by itself:

| X | Y | Share active |
|:---|:---|---:|
| 250M | 110M | 45% |
| 1B | 330M | 33% |
| 7B | 1.4B | 20% |
| 35B | 4B | 11.5% |
| 235B | 21B | 9% |

- **`Y` too close to `X`** leaves few experts to choose from, and the model
  costs almost what one without a mixture does.
- **`Y` too small for `X`** leaves a thin backbone and a great many experts,
  each seeing little of the text. At the extreme no shape has those counts, and
  the run names the nearest that does.

**Trying it first.** Before committing to a size, train a small one of the same
kind and then a few steps of the real one:

```sh
orangu-gguf model.yaml -ts 300M-A90M -o trial.gguf
```

The header of each run shows the shape and what its state takes. The lines it
prints give the tokens it trains a second, and 20 × `X` tokens at that rate is
the time the real run wants. Use a `work_dir` of its own for the trial, or
delete its `checkpoint.bin` before the real run.

### How much text

A model is only as good as the token budget it saw. Below roughly 20 tokens
of training data per parameter, a run is not worth evaluating; the sizes
above earn their keep well past that.

## Weight formats

| `-q` | Bits per weight | Use it when |
|:---|:---|:---|
| `bf16` | 16 | The reference file. Quantize *from* this. |
| `f16` | 16 | Same size as `bf16`, less exponent range. |
| `f32` | 32 | Twice the size, no more accurate in practice. |
| `q8_0` | ~8.5 | The closest quantized file to `bf16`, for when quality comes before size. |
| `q6_k` | ~6.6 | Close to `bf16`, and a fifth smaller than `q8_0`. |
| `q5_k_m` | ~5.7 | Half the size of `bf16`, nothing visibly lost. |
| `q5_k_s` | ~5.6 | As above, without the reinforced tensors. |
| `q4_k_m` | ~4.8 | The size and quality sweet spot. |
| `q4_k_s` | ~4.7 | A little smaller than `q4_k_m`, a little weaker. |
| `iq4_nl` | ~4.5 | Four bits on rows a K-quant's 256-wide block will not divide. |
| `iq4_xs` | ~4.3 | The smallest four-bit file. |
| `q3_k_l` | ~4.3 | Three bits with the most reinforcement. |
| `q3_k_m` | ~4.0 | Three bits, usable; the model is now measurably worse. |
| `q3_k_s` | ~3.6 | Three bits throughout. |
| `q2_k` | ~3.2 | The smallest K-quant. Expect to notice. |
| `iq3_m` | ~3.7 | The best three-bit lattice file. |
| `iq3_s` | ~3.5 | Three-bit lattice throughout. |
| `iq3_xs` | ~3.3 | Between `iq3_s` and `iq3_xxs`. |
| `iq3_xxs` | ~3.1 | The smallest three-bit file. Needs `--imatrix`. |
| `q2_k_s` | ~2.9 | Two bits with less reinforcement. Needs `--imatrix`. |
| `iq2_m` | ~2.7 | The smallest file most models still answer well from. Needs `--imatrix`. |
| `iq2_s` | ~2.5 | Needs `--imatrix`. |
| `iq2_xs` | ~2.3 | Needs `--imatrix`. |
| `iq2_xxs` | ~2.1 | Needs `--imatrix`. |
| `iq1_m` | ~1.8 | For models too large to fit any other way. Needs `--imatrix`. |
| `iq1_s` | ~1.6 | The smallest file; a much weaker model. Needs `--imatrix`. |
| `auto` | ~4.5 | A type per tensor, chosen for this machine's speed within `q4_k_m`'s quality and size (below). Not in `--list-quantizations`. |

`--list-quantizations` prints the same table with a line on each. Bits per
weight are approximate and for a whole file, mixture included — which is why
`q3_k_l` and `iq4_xs` land so close together, and why every K-quant reads
higher than its own block would suggest. The exact figure depends on how
much of a model is vocabulary.

### What the suffix means

A `Q4_K_M` file is not a file of `Q4_K` tensors. The `_S`, `_M` and `_L` are
*mixtures*: which tensors are carried above the file's base format, and by
how much. They are the standard spellings — a model published as `Q4_K_M`
anywhere means the same mixture this writes, tensor for tensor — and the
tensors that earn the extra bits are always the same ones:

- **The vocabulary projection** (`output.weight`) is six bits in every
  quantized file (five in the `IQ1`, `IQ2` and `IQ3_XXS` files), eight when
  its rows are not a multiple of 256. It is the last thing before the
  softmax, where an error becomes a wrong token directly. A model without
  one reads its token embedding as the output, and that embedding is
  carried the same way. A `Q8_0` file carries it at eight bits, like the rest.
- **The value and down projections** are reinforced on the outer blocks,
  and on every third block in between. An error there lands on every token
  that attends through them. A mixture's experts are placed by the block
  they sit in. Blocks count in number order, and a quantized file lists its
  tensors that way, block by block, whatever order its source had.
- **Norms are never quantized**, in any format, and neither are a
  mixture's router and the other small tensors that steer the rest; they
  keep the type they had in the source.

`_S` reinforces least, `_M` more, `_L` most; `Q8_0`, `Q6_K`, `IQ4_NL` and `IQ4_XS`
have no variants because there is nothing above them worth spending on.
Grouped-query attention shifts the rules slightly: it makes the value
projection small, so carrying it high costs almost nothing, and the mixtures
spend there whenever the model has four or more query heads per key/value
head. A model with eight experts carries its key and value projections at
eight bits.

A row a K-quant's 256-wide block does not divide falls back to the 32-wide
type of about the same precision: `Q2_K` and `Q3_K` to `Q4_0`, `Q4_K` to
`Q5_0`, `Q5_K` to `Q5_1`, `Q6_K` to `Q8_0`, `IQ4_XS` and the lattice types
to `IQ4_NL`; and to `f16` when not even 32 divides it. Each one is reported
as a `note:` while the file is written. `orangu-server show --tensors`
prints what a finished file actually contains.

### Fitting to an importance matrix

```sh
orangu-gguf -m HuggingFaceTB/SmolLM2-360M-Instruct -q q4_k_m \
    --imatrix bartowski/SmolLM2-360M-Instruct-GGUF
```

An *importance matrix* records, for every input column of every weight
matrix, the mean squared activation that reached it while the model read a
calibration text. With one, each block is fitted to keep the errors that
matter least: a column the model leans on gets a closer fit, at the expense
of columns it barely reads. The file is the same size and the same format;
it is the choice of levels that changes. Publishers who make quantized
files with one usually publish it beside them, and `--imatrix` takes either
that file or the repository's name. A named repository's matrix is found in
the models directory, or downloaded into it the first time.

Both matrix formats are read: the GGUF one (`*imatrix*.gguf`) and the older
binary `.imatrix`. A mixture's experts each have their own importances,
and each expert is fitted to its own.

Every K-quant (`Q2_K` to `Q6_K`), every lattice type, both 4-bit codebook types (`IQ4_NL`,
`IQ4_XS`) and the 32-wide fallbacks except `Q8_0` use the matrix; `q8_0`, `bf16`,
`f16` and `f32` ignore it. With a matrix, an `IQ4_NL` or `IQ4_XS` file
leaves its first blocks' down projections at four bits instead of
reinforcing them, as the fit already protects them. Tensors the matrix has
no entry for, the token embedding typically among them, are written as
they would be without one. A matrix measured on a different model is
refused, by the first tensor whose shape does not match. The line
`importance` in the output says how many tensors were fitted, and the
written file records which matrix it was (`quantize.imatrix.file`, with the
calibration text's name, entry and chunk counts beside it).

### Measuring an importance matrix

```sh
orangu-gguf -m Qwen/Qwen3-0.6B -q iq2_m --calibration calib.txt
orangu-gguf -m 3 --calibration calib.txt --imatrix-out model.imatrix.gguf
```

`--calibration` measures the matrix instead of taking a published one: the
model reads the text, and every weight matrix of every block records the
squared activations that reached each of its input columns. The text is
cut into chunks of 512 tokens, each read from the start with a fresh
context; a leftover shorter than a chunk is not read. Any text of the kind
the model will be asked to handle works; a few hundred kilobytes, a few
hundred chunks, is typical. For a mixture each expert records only the
tokens routed to it. Each chunk starts with the model's BOS token when the
model takes one.

The model runs inside `orangu-gguf`, with the same forward pass
`orangu-server` serves it with, on the card when it fits there and on the CPU
otherwise (see [Where models are read](#where-models-are-read)). It needs no
GPU. It ends by saying how many of the blocks' weight matrices
were reached: one that is never multiplied (a convolution, say) has no
entry. A GGUF source is measured as it is;
a checkpoint is first written as BF16 to `<models>/orangu-converted/`, and
that file is measured. The matrix is kept there too, as
`<model>.<text>.imatrix.gguf`, and reused while it is newer than both the
model and the text. A matrix measured on a card names it (`imatrix.device`), and
`--device cpu` measures again instead of reusing one. With `--imatrix-out FILE` the matrix is written there
instead and nothing is converted: it can then be given to any number of
conversions with `--imatrix`. It is in the GGUF importance-matrix format
(`<tensor>.in_sum2`, `<tensor>.counts`, `imatrix.datasets`,
`imatrix.chunk_count`, `imatrix.chunk_size`), which other quantizers read
too. `--calibration` and `--imatrix` are alternatives, except with `-q auto`,
where the matrix comes from `--imatrix` and the text is read for the KL.

A manifest takes the same text as `"calibration"`. The trained model is
then written as BF16 into the work directory, measured there
(`calibration.imatrix.gguf`), and written at the manifest's `quantization`
fitted to that matrix. A format below three bits without a `calibration`
is refused before training starts, not after.

### The lattice I-quants

The lattice I-quants — `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
`IQ3_XXS`, `IQ3_S` — store each group of four or eight weights as one index
into a fixed codebook of points, with the signs kept apart. Below about
three bits that search only lands anywhere useful when it is told which
weights matter, so `IQ1_*`, `IQ2_*`, `IQ3_XXS` and `Q2_K_S` need an
importance matrix (`--imatrix`); without one they are refused, naming the
first tensor that needs it, rather than written to look fine and answer
badly. The token embedding and the output projection are never held to it.
`IQ3_S`, `IQ3_XS` and `IQ3_M` can be written without one and are better
with one.

### Choosing for this machine: `-q auto`

```sh
orangu-gguf -m ./Qwen3-0.6B-BF16.gguf -q auto --calibration calib.txt
orangu-gguf -m ./model-BF16.gguf -q auto --imatrix model.imatrix.gguf --calibration calib.txt
```

The standard mixtures spend bits by rule, the same on every machine. `-q
auto` spends them by measurement, on the machine that will run the file:
each tensor gets its own type, chosen so the file decodes and reads prompts
as fast as this machine can run it, while its KL divergence from the source
stays within the standard `q4_k_m`'s and its size within the standard
file's. The standard file is the one made from the same source with the
same importance matrix. A file is written for one machine; on another its
choices are still valid, just not chosen for it.

It needs a calibration text: the KL is measured over it. With
`--calibration` alone the importance matrix is measured over the same text
(as for any `-q`); with `--imatrix` as well, the matrix is that file and the
text is only read for the KL. The KL is measured on the end of the text,
16 chunks of 512 tokens, on the card when there is one ([Where models are
read](#where-models-are-read)).
`--kl-chunks` sets another number. A shorter text is used as far as it
goes, and has to hold at least two chunks. The source's predictions are kept in
memory while the choice is made: two bytes for each token of the vocabulary, at
every token of the text.

What is measured:

- **What each type costs each tensor in error.** Every tensor is encoded
  at every candidate type and read back, and the difference is weighed by
  the importance matrix, so it counts where the model reads. A large tensor
  is measured on a sample of its rows.
- **What a unit of error costs in KL, per role.** The source is read over
  the text, then the standard mixture, held in memory; then, one role at a
  time (every block's value projection, the output projection, …), that
  role is lowered about a quarter in size and read again. The KL it adds,
  per unit of error it adds, is the role's weight. Four chunks are read for
  it, since the weights only lead the choice. It differs between
  models: an output projection tied to the token embedding, or one
  architecture's value projection, can cost several times what the same
  error costs in another.
- **What each type costs in time**, at the model's own shapes, on the device
  the model will decode on (the card the server would choose, else the
  cores): one token's product and one prompt chunk's, through the same
  kernels the server runs, on each kernel family a card offers, since the
  server chooses one for the whole file. When the standard file is larger
  than the card can hold beside its KV pages, a mixture's routed experts
  are timed on the cores instead, where the server keeps them, and do not
  count against the card's room. The answers are kept for a week, per
  device, driver and build, so the next file for this machine starts from
  them.

Types are chosen a role at a time: every block's value projection gets one
type, every block's down projection one, and so on. A role whose blocks
are of different types can decode slower than either type would alone.
Every role starts at its fastest type, and the change that buys the most
predicted KL for the least added time is made, one role at a time, until
the prediction is back within the standard file's. Neither the
file's size nor the weights the card holds may grow past the standard's,
nor past the card's memory less room for its KV pages, and neither a
decoded token nor a prompt token may take longer than the standard file's.
A card picks its decode kernels and its prompt kernels apart, each for the
whole file, and each is priced on the family it would pick. A smaller type is
not always a faster one — the cards' fastest kernels are for `Q4_K`, `Q5_K`
and `Q6_K` — so the types below those are considered only when
`--max-size` asks for a file smaller than the standard one.

The choice is then held in memory and measured over the same text as the
standard file. Two means over a sample of text always differ a little by
chance, so the two are compared token by token, and the difference is given
with the interval it lies in, from how much it varies between the chunks. The
choice is taken when the whole interval is at most 5% of the standard's KL above
the standard. Otherwise it is chosen again under a tighter budget, up to four
rounds in all; a round that its first chunks show to be past the limit is not
read to the end. The chance that any of the rounds takes a choice that is
really past the limit is held to about one in twenty, as far as the text is like
what the model will read.

When no round is shown to be within the limit, the standard `q4_k_m` is what is
written, and the output says so. A choice can be refused although it is as good:
more chunks make the interval narrower, and more of them can be shown.

With `--max-kl` the choice's own KL is held to the number given, the upper end
of its interval included, and is not compared with the standard's.

| Option | What it does |
|:---|:---|
| `--max-size SIZE` | The most bytes of weights the file may take (`2.2G`, `2300M`); smaller than the standard file's brings in the three-bit and smaller types |
| `--max-kl NATS` | The most KL from the source over the text, instead of the standard file's |
| `--kl-chunks N` | Chunks of 512 tokens the KL is measured over, at least 2; `16` by default |
| `--tensor-type PATTERN=TYPE` | Write every tensor whose name matches the regular expression as `TYPE`; repeatable, the last match wins. Works with every `-q`, and `-q auto` keeps those types |

The output shows the standard file's KL, then a line for each round: the KL
predicted and measured, the difference from the standard with its interval and
the most it may be, and whether the choice was `taken` or `not shown` to be
within the limit. It ends with the types chosen, the change in predicted time
and in size, and two more readings of the standard file and of the choice: the
KL that one token in a hundred exceeds, and how often the source's likeliest
token stays the likeliest. A mean can hide a few tokens that are far off; these
do not.

The file records what it was measured on and how it did:

| Key | What it holds |
|:---|:---|
| `quantize.auto.kl_chunks`, `quantize.auto.kl_tokens` | Chunks and tokens of the text that were read |
| `quantize.auto.kl`, `quantize.auto.kl_standard` | Mean KL of the file, and of the standard `q4_k_m` |
| `quantize.auto.kl_99th_percentile` | The KL that one token in a hundred exceeds |
| `quantize.auto.top1_agreement` | Share of tokens where the source's likeliest token is the file's |
| `quantize.auto.kept_standard` | Whether no choice was taken, so the file is the standard mixture |

Time is predicted, not measured: serve the file and compare it with
`orangu-bench` to see it. The file records `general.file_type` as the
standard name of the type most of its weights are in, and the name it is
written to ends in `-auto`. The model is held in memory twice while the
choice is made — the source, and the encodings being measured.

### What is not written, and why

The format defines more types than this writes; one group is left out
deliberately, and one family of names is not offered.

The four- and five-bit **round-number quantizations** — `Q4_0`, `Q4_1`, `Q5_0`,
`Q5_1` — are the generation before the K-quants, and none of them is a file
type here. `Q4_K_M` and `Q5_K_M` are about the same size and more accurate.
Asking for one names its replacement rather than failing as unknown. They
appear inside K-quant files as the fallback for rows a 256-wide block does not
divide. `Q8_0` is of the same generation and is written: no K-quant is as
accurate.

You may also see `_XL` or `UD-` on models published elsewhere. They are not
standard suffixes: they belong to one vendor's dynamic quantizations, whose
per-tensor choices are their own, so they are not offered here.

Converting works from a full-precision file. Quantizing an
already-quantized model would round twice and produce something worse than
quantizing the original once, so it is refused with a message saying which
file to start from instead, unless `--allow-requantize` is given ([Shards and
metadata](#shards-and-metadata)).

## Shards and metadata

A model too large for one file is a **shard set**:
`model-00001-of-00003.gguf`, `model-00002-of-00003.gguf`,
`model-00003-of-00003.gguf`. The first shard carries every metadata key;
each shard says which it is and how many there are. Wherever this tool
reads a model, the first shard stands for the whole set, and
`orangu-server` serves a set the same way.

| Option | What it does |
|:---|:---|
| `--split-max-size SIZE` | Write the model as shards of at most `SIZE` each (`300M`, `4G`), headers included |
| `--split-max-tensors N` | Write the model as shards of at most `N` tensors each |
| `--keep-split` | Write a shard set cut where the source set is cut |
| `--merge FIRST` | Join a shard set into one file |
| `--set KEY=TYPE:VALUE` | Set a metadata key (repeatable) |
| `--delete KEY` | Delete a metadata key (repeatable) |
| `--override-kv KEY=TYPE:VALUE` | Write this metadata key into the output (repeatable) |
| `--pure` | Quantize every tensor that may be to the format's base type |
| `--allow-requantize` | Accept a quantized source, rounding its tensors a second time |

With a format (`-q`), the split options cut the file being written. Without
one, nothing is converted: every tensor is copied as stored, so splitting a
file and merging it back gives the original byte for byte.

```sh
# A 4 GB limit per file, converting as it goes:
orangu-gguf -m model-BF16.gguf -q q4_k_m --split-max-size 4G
# A file cut into shards as it is, and joined again:
orangu-gguf -m model-Q4_K_M.gguf --split-max-size 2G
orangu-gguf --merge model-Q4_K_M-00001-of-00003.gguf
# A shard set quantized into a set cut the same way:
orangu-gguf -m model-BF16-00001-of-00004.gguf -q q6_k --keep-split
```

A single tensor larger than the limit has a shard to itself. A
multi-token-prediction head is never divided: all of it is in the first
shard, which is larger than the limit when the head alone is. A converted
Hugging Face checkpoint is written whole and then cut, so it needs room for
both for a moment.

**Metadata.** `TYPE` is one of `u8`, `i8`, `u16`, `i16`, `u32`, `i32`,
`u64`, `i64`, `f32`, `f64`, `bool` and `str`, or `int` and `float`, which
take the type the key already has: `--set llama.context_length=int:4096`
keeps it the `u32` it was. With no format given, `--set` and `--delete`
change the file itself: in place when the new header fills the same space as
the old (the header is padded, so changing a number usually does);
otherwise the file is rewritten beside itself and renamed over it, its
tensors copied unchanged. On a shard set they change the first shard. With
`-o`, the original is left alone and the changed copy written there. With a
format, `--set`, `--delete` and `--override-kv` all apply to the file being
written. The `split.*` keys belong to the shard set and cannot be set.

**`--pure`** skips the mixture: no tensor is carried above the format's base
type, and a tensor whose rows the base type's block does not divide still
falls back to the narrower type, as always.

**`--allow-requantize`.** A quantized source is refused unless this is
given, because each tensor is then rounded twice and the result is worse
than quantizing the full-precision original once. With it, the tool warns,
naming the source's types, and goes ahead.

## Several machines

`orangu-gguf` joins the same `[workers]` channel as `orangu-server` (see
*Workers*). A channel then holds two kinds of node: **servers**, which serve
models, and **gguf nodes**, which take a share of building a model file.
Both answer the same probe, so each kind finds the other.

The settings live in `orangu-gguf.conf` — `./orangu-gguf.conf`, then
`~/.orangu/orangu-gguf.conf`, or the file `--config` names. It leads with
an `[orangu-gguf]` section, as `orangu-server.conf` leads with
`[orangu-server]`, followed by a `[workers]` section spelled as the
server's:

```ini
[orangu-gguf]
models = /data/models

[workers]
name = lab
secret = a-long-shared-secret
```

`[orangu-gguf]`:

| Key | Default | Meaning |
|:---|:---|:---|
| `models` | `[orangu-server].models` | The models directory checkpoints are found in and downloaded to |
| `log_path` | `orangu-gguf.log` in the current directory | The file a `--background` run writes its output to; see [In the background](#in-the-background) |

`[workers]`:

| Key | Default | Meaning |
|:---|:---|:---|
| `name` | *(none)* | The channel. Without it `orangu-gguf` joins none |
| `secret` | *(none)* | The channel's shared secret, as the servers have it |
| `host` | `0.0.0.0` | The address `--worker` listens on; `all` and `*` are every interface |
| `port` | `8401` | The port `--worker` listens on, and gguf nodes are looked for on |
| `server_port` | `8400` | The port the channel's servers listen on |
| `network` | this machine's networks | The IPv4 networks to look on, `10.0.0.0/24,…` |
| `peers` | *(none)* | `host:port` entries asked as well, as `ORANGU_WORKERS_PEERS` is |
| `scan` | `on` | `off` asks only `peers`; with peers and no `network`, it is off |
| `tls_cert`, `tls_key`, `tls_ca` | *(none)* | TLS between nodes, as the servers use it |

The model is not in this file and the file is not in the manifest: which
machines do the work is not a property of the model, and the same manifest
builds the same file on any set of them.

**`--worker`** runs this machine as a gguf node until it is stopped. Its
port is 8401 so it can run beside a server on 8400.

**`--channel`** lists the channel's nodes:

```text
$ orangu-gguf --channel
channel 'lab': 3 nodes

kind    name                         address                state        load  does
server  10.0.0.5:8400                10.0.0.5:8400          free           3%  serves unsloth/Qwen3-8B-GGUF Q4_K_M
gguf    10.0.0.6:8401                10.0.0.6:8401          free           0%  imatrix, kl, perplexity, quantize, train
gguf    10.0.0.7:8401                10.0.0.7:8401          working      100%  imatrix, kl, perplexity, quantize, train
```

A gguf node is claimed by the rules a server's workers are: a top about to
claim asks each free node for a lease first; a free node promises itself
for ten seconds to the lowest id that asked, so two tops starting together
do not split the nodes between them; then the top proves the secret and the
node proves it back. A claimed node works for that top until the top lets
go, and answers probes as `working` meanwhile. A node more than 80% busy is
not claimed. A server never claims a gguf node as one of its workers, and a
gguf top never takes over a server.

**What is divided.** Measuring an importance matrix (`--calibration`, and a
manifest's `calibration`), `--perplexity` and `--kl` run in chunks of 512 tokens
that do not depend on each other. With a channel configured, `orangu-gguf`
claims the free gguf nodes, runs chunks itself, and hands the next chunk to
whichever node is free. Each chunk is measured from nothing and the chunks
are added up in chunk order, alone or divided, so with `--device cpu` one, two or
three nodes write the same matrix byte for byte and print the same perplexity
and KL. A node
that is lost has its chunk run again elsewhere. Every node reads its own
copy of the model, for `--kl` of both: the same file, at the same path or by name under its
models directory, checked by size and a hash of its first 16 MiB. The
nodes should be the same kind of CPU: a different one can round a sum
differently. Each node prints how many chunks it ran and how much it sent.

**Quantizing** a GGUF file (`-m FILE -q TYPE`) divides tensors by rows.
Every row encodes on its own, so a tensor's rows are cut into pieces,
encoded on several nodes, and written in row order: the file is the same,
byte for byte, as one machine writes. Each node reads the rows from its own
copy of the source, found as above, and sends back only the encoded bytes;
the top sends the piece's importance values with it.

Whether a tensor is divided is decided per type, tensor by tensor, and
printed with the numbers it was made from whenever it changes. Each link's
round trip and bandwidth are timed when the run starts.

- *Alone* is the tensor's size over how fast this machine encoded that type
  by itself, first timed on a few rows.
- *Divided*, until the type has been divided past its first tensor, takes
  each node to be as fast as this one, behind its link's measured latency
  and bandwidth and the time it takes to read the tensor. After that it is
  the measured pace of the tensors of that type that were divided, from
  the first piece sent to the last one back. The first divided tensor of a
  type is not counted: the nodes build the type's tables during it.
- A tensor is divided when that is at least 10% sooner. Tensors too small
  to give every node four pieces are encoded alone.

At the end, the run prints how many tensors of each type were divided and
how many pieces each node encoded.

**Training** divides each step's sequences. At the start of every step the
top sends each claimed node the model's configuration and parameters; each
node then takes the step's sequences one at a time, and the top takes its
share of those still to start, up to as many as it runs side by side
alone, so a faster node runs more of them. A sequence's gradient is computed from zero
and sent back whole, and the step's gradient is the sum of the sequences'
gradients in sequence order, alone or divided. On nodes with the same kind
of CPU and with every product on the CPU, one, two or three nodes therefore
write the same checkpoints and the same model. A node that is lost has its
sequence run on the top, and the run continues without it. Each step moves
the parameters to every node and one gradient back per sequence a node
runs. When no sequence is left to start, the top also runs the ones the
nodes are still at; a node whose sequence the top finishes first, or that
ran none of the step's sequences, is released with a `train: … released`
line, so a node whose link or
processor costs more than it gives leaves the run after one step. At the
end the run prints how many sequences each node ran.

What travels is coded where both sides can, and arrives with the same bits:

- **Parameters** go to a node that holds the last step's as their change:
  each value's bits against the old ones, with the high bytes, which a step
  rarely moves, compressed. A node that joined late, missed a step or runs
  an older `orangu-gguf` is sent the values themselves.
- **Gradients** come back without their blocks of zeros: the embedding rows
  of tokens a sequence did not have, and the experts it did not choose.

`ORANGU_GGUF_WIRE` chooses:

| Value | Parameters | Gradients |
|---|---|---|
| `auto` *(default)* | the change, over a link where coding and sending it is measured to take less time than sending the values | without zero blocks |
| `on` or `1` | the change, to every node that holds the last step's | without zero blocks |
| `off` or `0` | the values | the values |

With a node that codes, the top keeps a copy of the last step's parameters:
4 bytes a parameter more memory. The change is coded beside the step, a piece
at a time and in order: each piece is sent as soon as it is coded, while the
next is coded, and the top's own sequences start at once. A byte of the change
costs the slower of coding it and sending and decoding it, and `auto` sends the
change where that is less than sending the value: on a slow link the change,
on a fast one the values.

Every step, the top prints `train:` lines on standard error: the time the
parameters took to reach each node and the rate, each sequence a node ran
with its pass time and the gradient's transfer time, the sequences the top
ran and how long they took, and the sequences it also runs because a node
is still at them, then the step's traffic: the bytes of parameters sent
and of gradients back, each against what they are as values, and how many
nodes were sent a change. A `--worker` prints its own side: the model it
opened, the parameters received or changed, each pass with its time and
loss, and each gradient sent.

`--perplexity TEXT` with `-m MODEL` prints the perplexity of the model over
the text: windows of 512 tokens, each scored from its middle on.

## What comes out

A GGUF file of the manifest's architecture, `qwen4exp` or `qwen35moe`, which
`orangu-server` serves. A `qwen4exp` file carries the hash constants of its
n-gram embedding among its keys, so the server hashes exactly as training
did.

The tokenizer is a byte-level BPE vocabulary trained on your corpus and
carried inside the file. Every byte has a token, so there is no input it
cannot represent. `<|endoftext|>` separates documents during training and
is the model's stop token; `<|im_start|>` and `<|im_end|>` are in the
vocabulary from the start, and the file declares the ChatML template that
uses them.

The template also declares tools. Given a request's `tools`, it lists them
in a system turn, and it writes each call an assistant turn makes as a
`<tool_call>` span holding one JSON object with the call's `name` and
`arguments`, the syntax the server reads calls back in. Without tools a
conversation renders as plain ChatML. This is what lets a model trained
here call `orangu`'s tools, such as `download_url` and `git_clone`, once
it has been taught to with [conversations](#training-on-conversations).

That template is about the *file*, not the model. A chat endpoint has no
way to turn a list of messages into a prompt without one, and refuses the
request rather than guessing — so a model with no template cannot be opened
in the web console or any other chat client at all, which makes a perfectly
good file look broken. Writing the template makes the file serveable
everywhere. It does not make the model an instruct model: a pretrained base
model has never been taught what a conversation is, and its answers will
read like the corpus continuing rather than like a reply. Instruction
tuning is the step that earns those tokens, and it is not what this tool
does. Set `"chat_template": ""` for a file that carries none, and
`"chat_template": "<jinja>"` for one of your own.

`--context-size` sets the context length the file declares and scales the
rotary base to match it. It is not the same thing as the sequence length
trained on (`sequence_length`, 2048 by default): a longer declared
context costs nothing at training time and lets the model be *used* further
out than it was trained, with the quality falling off the further past the
training window you go.

## The work directory

Every stage lands on disk, so a run that stops can be picked up:

```
~/.orangu/gguf/<manifest>/
  corpus/            one directory per cloned repository
  wikipedia/         article text, one shard per file
  pdf-text/          the text of each PDF read, extracted once
  tokenizer.json     the trained vocabulary and merge table
  tokens.bin         the packed tokens to train on
  validation.bin     the tokens held back for validation
  tokens.json        what the two hold, source by source; written last
  near-duplicates.tsv the files left out as near-copies, and which was kept
  checkpoint.bin     weights, optimizer state, and the step reached
```

Re-running the same command reuses each of these. A checkpoint left by a run
that reached its last step is replaced, and the run says so; a checkpoint
from an *interrupted* run stops the command instead, because silently
discarding days of compute is the worse mistake. Set `"resume": true` to
continue from that one, or `"rebuild": true` to throw the tokenizer and the
packed tokens away and start from nothing. `"offline": true` skips cloning
entirely, which is what to use once the corpus is on disk and you would
rather not talk to the network again.

Deleting a stage is a supported way to redo it: remove `tokens.bin` to
repack, remove `tokenizer.json` to retrain the vocabulary, which repacks too.
Tokens that are incomplete, packed in a format this version does not read, or
packed with another `near_duplicates`, are packed again by themselves, and the run says why. That needs the corpus:
when its files are gone, the run stops and says so. A token takes two bytes in
`tokens.bin` and `validation.bin` when the vocabulary has at most 65,536
tokens, and four otherwise. Removing
`corpus/` or `wikipedia/` fetches that source again — and removing one
shard out of `wikipedia/` fetches just that shard.
