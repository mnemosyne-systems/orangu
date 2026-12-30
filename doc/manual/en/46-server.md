\newpage

# Inference server

`orangu-server` loads a GGUF model and serves an OpenAI-compatible HTTP
API — both the OpenAI-compatible endpoints (`/v1/chat/completions`,
`/v1/responses`, `/v1/completions`, `/v1/embeddings`, `/v1/models`) and its own
native ones (`/health`, `/props`, `/slots`, `/metrics`, `/completion`,
`/tokenize`, `/detokenize`, `/embedding`, `/apply-template`). Every one of
them is documented, field by field, in the _HTTP endpoints_ chapter.

`orangu-server` _is_ the inference engine: GGUF loading, tokenization, the
transformer forward pass, sampling, and request scheduling are implemented
directly in Rust, with no dependency on any C or C++ inference library.
`orangu-coordinator` (see the Coordinator chapter) sits in front of it,
starting and stopping an `orangu-server` process on demand for machines
that only have the resources to keep one model resident at a time — this
chapter covers `orangu-server` itself.

It's also the machine's GGUF inventory tool — the `system`/`suggest`/
`list`/`show`/`download`/`delete`/`refresh`/`verify` subcommands (below) answer the
questions that matter when _getting_, _choosing_, and _cleaning up_ a model,
before or after serving. Those eight read (or write) GGUF files directly off
disk and query the local machine, no model loaded and no HTTP listener bound;
`download` and `refresh` talk to the Hugging Face Hub to fetch a model, and
`list` talks to it too — before printing its table, to check whether a newer commit
exists for each Hugging Face-backed model already on disk (see **`list` and
`show`** below). If the Hub is unreachable, `list` still prints the table;
it just skips the check silently rather than failing the command. `verify` asks
it only for a file whose digest the disk does not state.

One further subcommand is neither serving nor inventory: `bundle` writes a
single executable carrying both this server and a model, which then runs with
no models directory and no configuration file at all. See **Bundling** below.

## Quick start

```sh
orangu-server unsloth/gemma-4-E2B-it-GGUF
```

The model argument is resolved the same way `show`/`download` resolve one:
an existing local `.gguf` path, an `NR`/`MODEL` label already under the
configured `models` directory (see `orangu-server list`), or a
`<user>/<model>[:quant]` Hugging Face repo — fetched into `models` first if
it isn't already cached there. No separate download step is needed.

Leave it off entirely and `orangu-server` lists every `.gguf` model under
the configured `models` directory and prompts for one by `NR`, then —
unless `--all`/`--code`/`--review`/`--explorer`/`--embedding`/`--image`/`--video`
was passed, and unless the model is a picture, video or speech generator,
whose role is `image`, `video` or `audio` without asking — prompts for a role too (see below), TAB-completing
over the five names a language model can take (dropdown-style: an empty
`TAB` press lists all five) and defaulting to `all` on an empty entry:

```sh
orangu-server
```

```
NR  MODEL                            QUANT   SIZE        SUPPORTED
 1  Qwen/Qwen2.5-0.5B-Instruct-GGUF  Q4_K_M  468.64 MiB  Yes (qwen2)
 2  unsloth/gemma-4-E2B-it-GGUF      Q4_K_M  2.89 GiB    Yes (gemma4)

Select a model (NR): 2
role [all]:
```

When the directory holds exactly one model there is nothing to choose
between, so the `NR` prompt is skipped — the table is still printed (it
names the model and whether this build supports it), and the run goes
straight on to the role prompt:

```
NR  MODEL                            QUANT   SIZE        SUPPORTED
 1  Qwen/Qwen2.5-0.5B-Instruct-GGUF  Q4_K_M  468.64 MiB  Yes (qwen2)

model: Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M
role [all]:
```

On startup, `orangu-server` prints the same OS/CPU/GPU report `system`
does, followed by the model/UI/API/workspace summary:

```
OS
  Name             : Fedora Linux
  ...

CPU
  Model            : AMD Ryzen 7 4800H with Radeon Graphics
  ...

GPU
  [0] AMD Navi 14 [Radeon RX 5500/5500M / Pro 5300/5300M/5500M]
      ...

Model      unsloth/gemma-4-E2B-it-GGUF:Q4_K_M (llama arch, CPU/AVX2, 26 layers, 8192 ctx)
UI         disabled
API        http://0.0.0.0:8100
Metrics    disabled
Workers    primary @ http://0.0.0.0:8400
API key    No
TLS        No
Speech     No
TTS        No
Workspace  /home/user/src/orangu
Frequency  Powersave
Note       Running on battery (64% remaining). Sustained decode is exactly the workload
           platform power management clocks down, so throughput here is not what this
           machine does on mains — and a long generation will empty the battery. Plug in
           before measuring anything.
```

The model line names the model as `MODEL:QUANT` — the quantization the
resolved file is actually stored at, the same value `list`'s `QUANT` column
shows, appended unless the model was named with a `:tag` of its own already.
Its second field names the backend the forward pass actually
ran on: `CPU`/`CPU/AVX2`, or `Vulkan/<adapter name>`, `Metal/<device name>`,
`DX12/<adapter name>`, `CUDA/<device name>`,
`OpenCL/<device name>`, `ROCm/<device name>` when the matching GPU backend
was used (see **GPU backend** below). Above the banner, a GPU backend also
lists every device it saw and marks the one it took — see **Choosing a
device**. The `Workers` line names the channel this node joins
(`[workers].name`) and the address its worker listener binds
(`[workers].host` and `port`); without a `[workers]` section it reads
`disabled`. The workspace line is the directory
tree this server operates in (see **Workspace** below).

`API key` and `TLS` are the two deployment gates, each simply `Yes` or `No`,
reported on every start rather than only when something is missing — a row
that always has a value is one you can check, where a warning that appears
conditionally is one you learn to expect the absence of. Read them against
the address on the line above: two `No`s beside a loopback bind are the
default and are fine, and the same two beside `0.0.0.0` mean the machine is
serving an inference engine to the network unauthenticated and in the clear.
`api_key` and `tls_cert`/`tls_key` under **Configuration** below are the
settings that answer them. With a web console there is a third row, `UI
sign-in`: whether the console asks for a password or a Keycloak account (see **Signing in** below).

`Speech` and `TTS` say whether a speech-to-text model (`speech`) and a
text-to-speech model (`tts`) were loaded beside the model. See the
*Speech to text* chapter.

`Frequency` is the CPU's scaling governor: it decides whether a core holds
its clock through the bursty CPU work between GPU submissions, so
`Performance` is what makes a throughput number comparable and anything else
is worth seeing before reading one. Change it with `sudo cpupower
frequency-set -g performance`; the server cannot, the file being root-owned
`sysfs`. On a machine with no `cpufreq` at all the row is absent rather than
guessed.

An AMD GPU has the same kind of setting and it is **not** on the banner:
`power_dpm_force_performance_level`, which at its default `auto` lets the
core clock idle down between submissions — and decode submits in short
bursts with gaps, which is exactly the pattern that setting reads as idle.
Check it per card and pin it before measuring anything:

```sh
cat /sys/class/drm/card1/device/power_dpm_force_performance_level
echo high | sudo tee /sys/class/drm/card1/device/power_dpm_force_performance_level
```

`auto` and `low` let the clock drop; `high`, `manual` and the `profile_*`
levels hold it up. Card numbering is the kernel's, not this server's — a
machine with a discrete card and an integrated one has both, and only the
card actually serving the model matters (the GPU listing above the banner
names the one that was taken). The setting does not survive a reboot.

The server does not change it — the file is root-owned — and no longer
warns about it either: it used to print one `Note` per card on every start,
which on a machine with a discrete card and an integrated one is two lines
saying the same thing, every time, whether or not the card in question was
the one serving the model.

`Note` lines are machine _conditions_ that will hold throughput down,
printed only when there is something to say — a clean, plugged-in, cool
machine prints none. There are two: running on battery, and a component
already close to its critical temperature before any work has started.
Neither has a command as a fix — one is answered by a cable and the other
by airflow — and both are printed because they explain a slow number that
would otherwise look like the engine's fault.

Machine _settings_ are not notes. They have a value on every start rather
than only on the starts where they are wrong, so printing them as warnings
meant the reader saw nothing on a well-configured machine and a wall of
repeated text on a badly-configured one. The CPU governor is the
`Frequency` row above; AMD GPU power levels are documented above rather
than printed, one line per card, every time the server starts.

The thermal note fires only against a threshold the platform itself
declares, and only within a tenth of it. Most sensors declare none, so a
hot reading with no declared limit is reported in the `POWER` section and
not warned about: silicon runs hot under load, and a fixed limit invented
here would fire on machines that are working perfectly.

Every completed request logs a throughput line, orangu-server-style:

```
orangu-server: [slot 0] prompt 42 tokens in 0.18s (233.33 tok/s), generated 128 tokens in 4.31s (29.70 tok/s)
```

**Reading the model ahead.** A model whose weights are read from their
file while it serves — on the CPU, a split's layers on the host, or a
picture model, whose encoder and transformer reach their devices on the
first picture — would otherwise read them from disk on the first
requests. Once it is ready the server reads its model files through in
the background at the lowest disk priority, when they fit in half the
available memory, and says so (`reading the model files ahead …`); a
request that arrives meanwhile still goes first. A model copied whole to a
GPU at startup has read its files already, and is not read again.
`ORANGU_PREFETCH=0` turns the read-ahead off.

## GGUF inventory

Eight subcommands cover getting, sizing, choosing, keeping current, and
cleaning up a model, all sharing the same `orangu-server.conf` and its
`models` directory (see **Configuration** below).

Each of them names itself in the **terminal title** while it runs —
`orangu-server download`, `orangu-server list`, `orangu-server prune`, and
so on (`orangu-server init` for `-i`) — so a backgrounded or unfocused
terminal still says which mode that process is in. Serving keeps the plain
`orangu-server`, set as soon as the model starts resolving rather than only
once it's loaded. The title is left alone entirely when output isn't going
to a terminal (`orangu-server list > models.txt`, or under `--daemon`), and
is cleared again when the command finishes.

**`download`** fetches a model from Hugging Face into the configured
`models` directory, laid out **exactly** the way the standard GGUF
`-hf`/`--hf-repo` downloads into —
`models--<user>--<model>/{blobs,refs,snapshots}`, content-addressed blobs
with a relative symlink per file — so `list`/`show` already read what this
writes, and other GGUF tools recognize it as already downloaded rather
than fetching it again:

```sh
orangu-server download unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M
orangu-server download someone/Model-GGUF   # no :quant -> prefers Q4_K_M, then Q8_0
```

A repo in the model catalogue (the models `suggest` lists) fetched without a
`:quant` takes the catalogue's quantization instead — `orangu-server download
unsloth/Qwen3.6-35B-A3B-GGUF` fetches `UD-Q4_K_M`. `--with-drafter` also
fetches the drafter the catalogue pairs with it: a smaller model of the same
vocabulary, or a multi-token-prediction head from the model's own repo, which
the server attaches from beside the model. A draft model is written into the
configuration as `draft_model` when its `[orangu-server].model` is the model
just downloaded and it sets no `draft_model` yet; otherwise the command
prints the line to add and changes nothing. The catalogue pairs only drafters
the server uses by default, so a head it leaves off (the gemma-4 assistant
heads, below) is not fetched. For a model the catalogue pairs with nothing it
says so; prompt lookup drafts for every model without a download.

Every download **plans the model against this machine first**, and prints
what it found before fetching anything:

```
Download   unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M · 4f2c9ab · 18.30 GiB
Model      qwen3 · 1 shard · 17.04 GiB on disk
Dense      3.12 GiB — attention, norms, embeddings, shared experts. Must be resident.
Experts    13.92 GiB — 128 per layer x 48 layers, 111.40 MiB each. Can stream.
Per token  891.20 MiB of experts (8 of 128 per layer, 48 layers)
This box   24.41 GiB RAM available, 3.98 GiB VRAM (AMD Radeon RX 5500M)
Verdict    fits entirely in RAM (7.37 GiB to spare); nothing needs to stream
Device     3.12 GiB of weights on a 3.98 GiB GPU — fits, 878.08 MiB spare
```

This is the same report `plan` gives for a model already on disk, and it
costs the same almost-nothing: a GGUF file states what it needs in its
**tensor table**, which sits at the front, so each shard's header — a few
hundred kilobytes — is enough to answer the question. Only the headers are
transferred; the rest of the connection is dropped. Planning a 1.3 TiB repo
therefore takes seconds, not the download.

The point of doing it _before_ rather than after is that the answer can
still change the decision. **Dense** is what every token touches, so it has
to be resident; **Experts** are touched a handful at a time, so on a
mixture-of-experts model they can stream from disk. A model whose experts
don't fit is slow. A model whose _dense_ part doesn't fit will not work at
all, and that is the only case that stops to ask:

```
Verdict    will NOT work: the dense part alone is 12.4 GiB short of RAM, and it is touched by every token

This model cannot run on this machine. Download anyway? [y/N]:
```

Anything but `y`/`yes` — including an empty line, or no terminal at all —
leaves the model unfetched. `-y`/`--yes` downloads without asking, for
scripts and for the case where you're fetching a model for a _different_
machine. A model that merely has to stream its experts never prompts: that
is the workload the streaming path exists for, not a problem.

Planning is a courtesy and never a gate. If the Hub can't be reached, the
repo is private, or a header won't parse, the reason is printed on one line
and the download proceeds anyway — whatever the real problem is, the
download itself is about to report it better.

```
Downloading Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf: 47% [1/1]
Total 47%: 0/1 files (8.60 GiB of 18.30 GiB), 1 active, 0 queued, ETA 12m
```

If the repository also ships a multimodal projector (`mmproj-*.gguf`,
needed for vision/audio input), it's fetched alongside the model too — the
same best-matching one orangu-server's own `-hf` would auto-fetch on first
launch anyway, so `LLAMA_CACHE=<models>` already has it ready offline
instead of needing a live fetch the first time a vision-capable model is
launched. A multi-part model's every shard (and a bundled `mmproj`)
downloads concurrently rather than one at a time, and every file is fetched
in 64 MiB pieces over several connections at once — 8 by default, or
`ORANGU_DOWNLOAD_CONNECTIONS` — which on a fast link is several times what
one connection to the Hub carries; on a link one connection already fills,
`ORANGU_DOWNLOAD_CONNECTIONS=1` loses nothing (`orangu-bench --download-probe`
measures which a link is; see the *Benchmarking* chapter). An interrupted download
picks up where each piece left off next time, and a failed request is
retried after 1 s, backing off to 30 s. Set `HF_TOKEN` in the environment
for a private or gated repository, and `HF_ENDPOINT` to download from a
mirror instead of huggingface.co.

A sharded model shows **one line per file**, all of them from the start and
all of them in one block, closed by a `Total` line for the run as a whole.
A file is `Queued` until a connection picks it up, `Downloading` while it
streams, and `Downloaded` once it's on disk — including a file that was
already there when the command started, which is simply downloaded as far as
anything else is concerned. A file that has fully arrived is `Verifying` until
it is known to be the one published (below). Those four are the whole
vocabulary: an attempt
that failed and is waiting to retry is still `Downloading`, at the
percentage it had already reached, with the retry noted on that same line —
a retry resumes from the bytes on disk rather than starting the file over.
Every line is rewritten in place as that file's own state changes:

```
Downloaded UD-Q8_K_XL/Kimi-K3-UD-Q8_K_XL-00001-of-00034.gguf: 100% [1/35]
Verifying UD-Q8_K_XL/Kimi-K3-UD-Q8_K_XL-00002-of-00034.gguf: 63% [2/35]
Downloading UD-Q8_K_XL/Kimi-K3-UD-Q8_K_XL-00003-of-00034.gguf: 12% (retry 1/8 in 1s) [3/35]
Queued UD-Q8_K_XL/Kimi-K3-UD-Q8_K_XL-00004-of-00034.gguf [4/35]
...
Downloaded mmproj-BF16.gguf: 100% [35/35]
Total 12%: 2/35 files (7.12 GiB of 58.30 GiB), 2 active, 31 queued, ETA 2h:47m
```

`Total` is **bytes**, not an average of the per-file percentages: how much
of the model is on disk against what all of it really weighs. So a 5 GiB
shard half fetched counts for more than a finished 200 MiB one, and nothing
is rounded away.

Both of those numbers are known **before the first byte is fetched** — the
sizes from the repository listing (an LFS file's own object size, never
anything measured on disk), what's already there from any `.part` an
interrupted earlier run left behind. So the `Total` line is accurate from
the moment it appears rather than climbing as threads free up, and a file a
previous run got partway through says so while it waits: `Queued
…-00002-of-00034.gguf: 23% [2/35]`.

The **ETA** is that difference — the real total minus what's downloaded, so
every outstanding byte including the queued files' — divided by the rate
**this** run has actually pulled off the network. Bytes that were already on
disk are progress but not throughput: counting them as speed would have a
resumed terabyte-sized download claim to be minutes from finishing. It reads
`2h:47m` past the hour and `47m` under it, and appears once there are a
few seconds of real transfer to extrapolate from — before that, and once
everything is fetched, there's no ETA on the line at all.

**Every file is verified before it is put in place.** The Hub lists a digest
for each: the SHA-256 of a large file, the Git blob id, a SHA-1, of a small
one. The finished file is read back and held against it. One that does not
match is deleted, the command fails and says which file it was, and nothing is
loaded; running the download again fetches that file afresh. This holds for
every download: a model named on the command line that has to be fetched first,
its companion files, the web console's download box and `orangu-gguf`.
A file already complete on disk is skipped by its size alone; `verify` (below)
is what reads it. A `[workers]` node that fetches only its own part of a model
has no digest for a part, so what it fetches is not verified.

Before a single byte is fetched, the free space on the filesystem holding
the `models` directory is checked against what this run still has to write
— the model's real total less whatever is already on disk. A download that
can't possibly fit is refused there and then, rather than filling the disk
somewhere in the middle of a multi-hour fetch:

```
error: not enough free space in /mnt/ai/models/models--unsloth--Kimi-K3-GGUF/blobs:
       1.31 TiB needed, 103.08 GiB free (short by 1.21 TiB)
```

The free space counted is what's available to _your_ user, not counting the
root-only reserve. There's no safety margin beyond that: the check catches
the download that cannot fit, not the one that fits with little to spare,
and it can't account for anything else writing to the same filesystem while
the download runs. On a platform that can't report free space (Windows), the
check is skipped rather than guessed at.

Redrawing in place needs the whole block on screen at once, so a model with
more files than the terminal has rows drops the per-file lines and leaves
the `Total` line standing alone — it accounts for all of them anyway.
Making the window taller (or having fewer files than rows) brings the
per-file lines back. When output isn't a terminal at all (`orangu-server
download ... | tee log`), there's no cursor movement or redraws: a plain
line per file as it finishes, plus one whenever a download stalls into a
retry, so a slow run still says why.

**`system`** detects the machine's operating system, CPU, GPU(s) and NPU — the
same report printed at the top of every attached `orangu-server` startup
(see **Quick start** above):

```sh
orangu-server system
```

```
OS
  Name             : Fedora Linux
  Version          : 44
  Kernel           : 7.1.3-200.fc44.x86_64
  Distribution     : fedora
  Machine          : Micro-Star International Co., Ltd. Bravo 15 A4DDR
  Hostname         : orangu
  Uptime           : 20d 07h
  Load average     : 4.80, 4.09, 3.25
  Swap total       : 16.00 GiB
  Swap used        : 13.23 GiB
  Huge pages       : madvise
  Page size        : 4.00 KiB
  Open files       : 1048576 (max 1048576)
  Models           : /home/orangu/models
  Models used      : 42.31 GiB
  Models free      : 118.92 GiB
  Built for        : x86_64-linux-gnu

CPU
  Model            : AMD Ryzen 7 4800H with Radeon Graphics
  Vendor           : AuthenticAMD
  Architecture     : x86_64
  Physical cores   : 8
  Logical cores    : 16
  Frequency        : 4.29 GHz
  Memory total     : 62.19 GiB
  Memory available : 36.19 GiB
  SSE4.2           : Yes
  AVX2             : Yes
  AVX512           : No

POWER
  Source           : Mains (battery 98%)
  k10temp Tctl     : 70.8 °C
  acpitz_0 temp1   : 58.0 °C
  amdgpu junction  : 52.0 °C (critical 100.0 °C)

GPU
  [0] AMD Navi 14 [Radeon RX 5500/5500M / Pro 5300/5300M/5500M]
      Memory type  : Dedicated
      VRAM total   : 3.98 GiB
      VRAM used    : 3.71 GiB
      Driver       : amdgpu
```

The `OS` section leads: which OS this is frames how everything under it
should be read. It reports the distribution/OS name and version, the
kernel, the machine's own vendor and product, hostname, uptime, load
average, swap, the transparent-hugepage policy, page size, the open-file
limit (`RLIMIT_NOFILE`, soft and hard), and the target this binary was
built for — which isn't always the machine it runs on, an
`x86_64` build on an `aarch64` Mac being under Rosetta.

The three `Models` lines are the disk side of the same picture: the
configured `[orangu-server].models` directory, the space its contents take
(everything under it, with a blob shared by several snapshot revisions
counted once — not just the `.gguf` files `list` shows), and the free space
left on the filesystem holding it, which is what the next `download` has to
fit into. They need a config file to know which directory to measure, so on
a machine that has none — `system` deliberately runs without one — those
three lines are left out and the rest of the report is unchanged.

Every field is best-effort and every platform answers a different subset;
whatever the running platform can't answer simply gets no line rather than
a line saying `unknown`. Linux answers all of them, macOS all but the
hugepage line (a Linux concept), and Windows the portable ones — name,
edition, build, hostname, uptime, swap. Nothing here shells out: the
portable fields come from [`sysinfo`](https://docs.rs/sysinfo), the POSIX
ones from `libc`, and the Linux-specific ones from plain `procfs`/`sysfs`
file reads.

The `POWER` section answers the two environmental questions that change
what the same model on the same machine will do. **Source** is where the
power is coming from: on battery, the platform's own power management drops
both the CPU governor and the GPU clock, and a sustained decode loop is
exactly the workload those are tuned to suppress — so a throughput figure
measured on battery is not a figure about this machine. A machine with no
battery reads `Mains`, which is what it means for every decision made from
it; a platform that would not say reads `Unknown`, never a blank.

Under it are the three warmest temperature sensors, hottest first, each
with the critical threshold beside it where the platform declares one (most
sensors do not). A machine can report a dozen sensors and the only one
anybody acts on is the one closest to its limit, so the rest are left out.
Temperatures come from [`sysinfo`](https://docs.rs/sysinfo), which reads
them on every supported platform; the power source does not, because
`sysinfo` has no battery or AC-line API — that half is `sysfs` on Linux,
`pmset` on macOS, and `GetSystemPowerStatus` on Windows.

The section is omitted entirely on a machine that reports neither a source
nor a sensor, which is the normal state inside a container.

The `CPU` section's instruction-set rows are the ones that exist on the
architecture the binary was built for, and nothing else: `SSE4.2`, `AVX2`
and `AVX512` on x86, `NEON`, `SVE`, `SVE2`, `DotProd`, `I8MM`, `FP16` and
`BF16` on AArch64. Three `No` rows for AVX on an ARM board are not an
inventory — they describe instruction sets that CPU could never have had —
so they are omitted rather than answered. These rows report what the
_hardware_ offers, which is a wider question than what orangu's own kernels
will use: `engine::vecdot` has x86 paths and no AArch64 ones, so an ARM
machine can honestly report `SVE2` here and still run the scalar matmul,
and the startup banner's own instruction-set field (which reports
_dispatch_, not capability) will say `scalar` there.

GPU detection has no single cross-platform API, so it layers several
best-effort sources: `nvidia-smi` for NVIDIA (Linux and Windows), Linux's
`/sys/class/drm` for everything else on Linux (AMD, Intel, and any other
PCI display device), and native OS tools (`system_profiler`/PowerShell's
`Win32_VideoController`) on macOS and Windows. When none of those finds
anything, the Vulkan loader is asked directly, as a last resort — every
source above it reads an _OS_ description of a PCI device, and an SoC has
neither. On a CIX P1 board the `/sys/class/drm/cardN` nodes are ACPI
display controllers with no `vendor` file and the Mali GPU has no DRM node
at all, so the machine reported no GPU whatsoever and then ran the model on
it through Vulkan anyway; the driver doing the work is the one source
guaranteed to know the device exists. It fills a hole rather than merging
with the others, because the two name the same card differently
(`Advanced Micro Devices, Inc. [AMD/ATI] Navi 14` against `AMD Radeon RX
5500M (RADV NAVI14)`) and there is no reliable key to join them on.

When even Vulkan answers nothing, the kernel driver itself is read — one
layer further down, for one layer further of the same problem. A board
running Arm's own `mali` kbase driver has no Vulkan loader to ask: Mesa has
no Vulkan driver for kbase (its `panvk` drives the mainline
`panfrost`/`panthor` interface instead), and the proprietary one ships with
a BSP most images leave out. An Orange Pi 5 (RK3588, Mali-G610) is exactly
that machine — `/dev/mali0` and a `mali` platform driver, no `libvulkan`
anywhere — and it reported no GPU at all:

```
GPU
  [0] ARM Mali-G610
      Memory type  : Shared
      VRAM total   : 15.59 GiB
      Driver       : mali
```

That comes from `gpuinfo`, the single line kbase publishes on its platform
device (`Mali-G610 4 cores r0p0 0x0A080607`) — the driver's own answer to
"what is this chip", and so the best source there is on such a board. It is
keyed on that file rather than on anything that merely looks like a GPU,
because an SoC's platform bus is full of nodes and two on this same RK3588
are traps: `/sys/class/drm/card0` is the display controller (a scanout
engine, not a GPU) and `card1` is the NPU, which registers a DRM render node
of its own.

A machine where nothing at all answers gets no `GPU` section — the CPU
inventory is the whole report — rather than a heading over a "none
detected" line. `Memory type` tells apart a
genuine dedicated card from an integrated GPU/APU sharing the CPU's system
RAM — a `Shared` GPU's `VRAM total` is always reported as the machine's
total system RAM regardless of what its own platform query said, since
that's the real ceiling on how much it can actually draw on.

### The GPU is checked before it is trusted

A driver can compile correct code incorrectly, and when it does the result is
not a crash — it is quietly wrong numbers. So at startup each tuned decode
kernel and the cooperative attention kernel are given a known answer and
compared against the CPU. Any that disagree are dropped, and the reference
kernel — which computes the same thing more slowly — is used instead:

```
orangu-server: [vulkan] this device computes the tuned Q4_K decode kernels incorrectly; falling back to the reference kernel for Q4_K
orangu-server: [vulkan] this device computes the cooperative attention kernel incorrectly; rebuilding without it
```

This is not hypothetical or vendor-specific. On the Mali-G720 this was
written against, the block-unroll kernels for `Q4_K`/`Q5_K`/`Q6_K` return
wrong products at decode shapes — `Q6_K` drops a whole super-block's
contribution, `Q4_K` comes back with the wrong sign — and prefill attention
was off by up to 160%. The generated WGSL was read line by line against the
reference decoder and is correct, so there is nothing to fix in the shader.
Without the check, a `Q4_K_M` model, the most common quantization anyone
runs, produced quietly degraded output on that board with no error anywhere.

The check costs a few milliseconds and runs on **every** device, not just
ones already known to be broken — a check that only ran where a problem was
expected would not have found this one. If a type still disagrees with every
tuned kernel disabled, that is said loudly, because then the fallback is not
a fallback and `backend = cpu` is the only correct answer.

### NPU

A machine with a neural processing unit gets an `NPU` section too:

```
NPU
  Model            : Arm China X2_1204MP3
  Cores            : 3
  Clusters         : 1
  Partitions       : 1
  Runtime          : /usr/share/cix/lib/libnoe.so.0
  Inference        : precompiled graphs (not GGUF models)
```

One family can be _run on_: an Arm China Zhouyi AIPU reached through CIX's
NOE user-mode driver, which is the stack shipped on CIX P1/CD8180 boards
(kernel-side `aipu.ko` behind `/dev/aipu`). `libnoe` is opened at _runtime_
rather than linked — it ships with a board BSP, lives off the default loader
path, and exists on approximately no other machine — so its absence is an
ordinary "no NPU" answer and not an error. `ORANGU_NPU_LIB` points the probe
at a specific library when a BSP is installed somewhere it does not guess.

A second family is Rockchip's RKNPU, on boards like the RK3588 — detected the
same way and, unlike NOE, usable as a backend:

```
NPU
  Model            : Rockchip RK3588 RKNPU
  Cores            : 3
  Driver           : RKNPU
  Runtime          : /usr/lib/librknnrt.so
  Inference        : matmul offload (backend = npu)
```

That is read out of the kernel driver's sysfs node, which is the opposite of
the choice made for NOE and for the same reason — it is the better source
here. `librknnrt` has no "describe the device" entry point: every query it
offers needs a context, and a context needs a compiled `.rknn` model, so
asking the library what the hardware is would mean loading a model in order
to print a report. The driver meanwhile publishes the device and its device
tree node unconditionally. A node with no driver bound to it is not reported,
since the SoC's `.dtsi` declares one on every RK3588 board whether or not the
module is loaded; the core count is counted from the per-core names the node
carries (three `npuN_irq` interrupts on an RK3588, one `npu_irq` on an
RK3568) rather than looked up per SoC.

The rows a source cannot answer are absent rather than filled in — a sysfs
node knows nothing of clusters or partitions, and a printed `1` would be a
claim nobody made.

Detection is two separate probes, not one with a flag, and that is what keeps
the two stacks apart: everything that dispatches NOE work gates on the NOE
probe, so a Rockchip board is never sent at a runtime that does not speak NOE,
and the RKNPU backend is never handed a Zhouyi part. Other vendors' NPUs
(Intel's, Qualcomm's Hexagon) have entirely separate stacks again and are not
detected at all: such a machine reports no NPU rather than a wrong one.

### Setting an Orange Pi 5 up

Both accelerators ship present and unusable: the NPU sits behind a
`root:render` device node that nobody is a member of, and the GPU has a kernel
driver and no userspace driver at all. `contrib/orangepi5.sh` does both halves
and checks its work:

```sh
sudo ./contrib/orangepi5.sh            # groups + Mali userspace driver
./contrib/orangepi5.sh --check         # report only, changes nothing
sudo ./contrib/orangepi5.sh --uninstall
```

Group membership is granted at login, so the shell you ran it from still does
not have it — log out and back in, or use `sg render -c "sg video -c
'orangu-server'"` in the meantime.

Without that access, `orangu-server` falls back to the CPU and says why
(`present but unreachable (/dev/dri/renderD129 is not readable by this user)`).
It does not fail: both vendor probes check the device node before loading the
vendor library, which is not politeness — Arm's Mali blob _segmentation faults_
rather than returning an error when it cannot open `/dev/mali0`, and once that
blob is installed as the system `libOpenCL.so` every process that enumerates
OpenCL devices is exposed to it.

### `backend = npu` on an RK3588

`librknnrt` exposes `rknn_matmul_create` / `rknn_matmul_run`, which is exactly
the per-operation `C = A × B` seam the forward pass needs — so on a Rockchip
board the NPU is a real matmul backend rather than an inventory line. `auto`
tries it before any GPU.

**It is a prefill accelerator, and only that.** Measured on an Orange Pi 5
(RK3588, 16 GiB) serving `gemma-4-E2B-it` at `Q4_K_M`, every configuration
producing identical text:

| backend              | decode     | prefill (fresh 1976-token prompt) |
| -------------------- | ---------- | --------------------------------- |
| `cpu`                | 5.27 tok/s | 16.4 tok/s                        |
| `npu`                | 5.12 tok/s | **21.2 tok/s**                    |
| `opencl` (Mali-G610) | 0.82 tok/s | 9.3 tok/s                         |

Decode is bandwidth-bound and the device loses it outright: its fixed cost is
about 0.4 ms per call against a decode step that is nothing but small
matmuls, and it reads a requantized copy of each weight at 1 byte per element
where the CPU reads the `Q4_K` original at 0.56. So every decode and every
call narrower than `ORANGU_NPU_MIN_TOKENS` (16) goes to the CPU backend, and
prefill keeps the device — where int8 at 512 tokens is 1190 GFLOP/s against
roughly 65 from eight Cortex-A55s.

Weights are offloaded one at a time as the forward pass meets them, as int8
with a symmetric scale per output channel, until `ORANGU_NPU_WEIGHTS_GB`
(default 1.5) is spent; everything else stays on the CPU. **How much fits is
the biggest lever on what the backend is worth**, because the device stops
handing out memory near 2 GiB across all contexts:

| `ORANGU_NPU_WEIGHTS_GB`              | prefill    | vs `cpu` |
| ------------------------------------ | ---------- | -------- |
| 0 (control: every matmul on the CPU) | 16.3 tok/s | 0.99×    |
| 1.0                                  | 19.4 tok/s | 1.18×    |
| 1.5 (default)                        | 21.2 tok/s | 1.29×    |
| 1.75                                 | 22.2 tok/s | 1.35×    |

`ORANGU_NPU_MODE=fp16` selects `float16 × float16 → float32` instead of int8.
It needs no requantization of a GGUF weight at all, so it is the fallback if
int8 ever costs visible quality — at about a quarter of int8's throughput and
twice the bytes per weight. `fp16 × int8` and every int4 variant are rejected
by this runtime as unsupported on RK3588, so the mixed-precision path that
would have given int8's density with fp16's activations does not exist here.
`ORANGU_RKNN_LIB` points the probe and the backend at a specific
`librknnrt.so` when the SDK is installed somewhere neither guesses.

Three things about this are worth knowing before trusting a number from it.

A weight only reaches the device when its shape fits the _enforced_ alignment
— `K` a multiple of 32 elements, `N` a multiple of 32 for int8 or 16 for fp16
— which is not what the vendor header documents (it says 16 and 8, and states
a maximum `K` of 10240 that the runtime does not enforce and that real weights
exceed correctly). So nothing is taken on trust: every offloaded weight is
checked against a host reference before it is used, and declined if it
disagrees. Mixed residency is the normal case here, not a degraded one.

Accuracy is two separate questions. The device computes what it is asked to
within about 1e-6; quantizing the operands is the real cost and it is the
backend's own choice. One scale per activation _tensor_ was enough to stop
this model being able to count to twenty — one per _token_, which is what it
does, produces output identical to the CPU's.

And measure prefill on a prompt the server has not seen. Warming up on the
same text reads the prefix cache and reports about eight times what the cores
can actually do, which made this very speed-up look like a regression.

**The last line is the important one, and it is precise.** orangu _can_
run work on the NPU, in two ways.

`orangu::npu::NpuRuntime` loads a compiled graph, binds inputs, executes and
reads the outputs back — verified on real hardware against the vendor's own
demo graphs, including a 968 MiB Stable Diffusion UNet at ~2.2 s/inference
and an int8 face-embedding model at ~6.5 ms steady state. It accepts either
a `.cix` container (`load_graph`) or a bare AIPU executable already in
memory (`load_graph_bytes`).

`orangu::npu_ort` _produces_ such an executable. It emits a small ONNX model
for a linear projection — or a chain of them — compiles it through ONNX
Runtime's Zhouyi execution provider, and extracts the compiled binary from
the EPContext node the provider writes. Measured end to end, including the
`f32` to `uint8` conversion on both sides: a 256-token by 1024x1024
projection compiles in ~194 ms and then runs in **2.2 ms (247 GFLOP/s)**.

Two things matter more than the headline number.

**Convert with SIMD.** The conversion between the host's row-major `f32` and
the channels-major `uint8` the device reads is a transpose, and done naively
it cost more than the inference it fed. Tiled 16x16 and done in NEON
registers — quantize four lanes at a time, transpose in four `trn` stages,
never touching memory in between — it took 128x512x512 from 1.43 ms to
0.69 ms, against 0.29 ms for the device alone.

**Fuse consecutive layers.** `compile_stack` puts a whole chain in one graph,
so intermediates never leave the device. Three 512x512 layers over 128
tokens: **0.68 ms fused against 1.87 ms as separate graphs, a 2.75x
difference**, at 295 GFLOP/s — and roughly half the artifact bytes, since
each separate graph carries its own scaffolding. The lesson generalizes: this
device wants subgraphs, not single operations, which is precisely why
orangu's per-matmul `Backend` seam is the wrong shape for it.

There is no `Relu` node in a fused stack, and none is needed. A hidden
layer's output is quantized over `[0, bound]`, which puts its zero point at
zero, and `QuantizeLinear` into `uint8` clamps at zero — so the rectifier
_is_ the quantization. That is also the only form that compiles: an explicit
`Relu` between a convolution and its `QuantizeLinear` makes the provider
reject the convolution, because its QDQ node group no longer ends where the
builder expects.

Both halves of a Gemma 4 pair have been run this way, from their own GGUF
weights rather than synthetic ones — `orangu::gguf::GgufFile::read_tensor`
dequantizes `Q8_0` straight out of the file:

| work                                      | shape                    | time    | rate             |
| ----------------------------------------- | ------------------------ | ------- | ---------------- |
| `v.blk.0` FFN, fused (the projector)      | 196 patches x 768 x 3072 | 3.53 ms | **~790 GFLOP/s** |
| `blk.0.attn_output.weight` (the model)    | 128 tok x 2048 x 2560    | 2.14 ms | ~625 GFLOP/s     |
| `v.blk.0.ffn_down.weight` (the projector) | 196 patches x 3072 x 768 | 2.79 ms | ~330 GFLOP/s     |

The projector is the better-shaped work of the two, for a reason worth
stating: a vision encoder runs a **fixed** 196 patches every time, so one
compiled graph serves forever, where a language model needs one graph per
token count. It also ships an activation range beside every weight —
`v.blk.0.ffn_down.input_min` and friends — which is exactly the calibration a
static quantizer would otherwise have to guess at.

A whole **feed-forward block** fuses into one graph — `compile_gated_ffn`
emits `down(gelu(gate(x)) * up(x))`, the shape both Gemma 4 models use. That
is a diamond, not a chain: `gate` and `up` read the same input and a
multiply joins them, which is why it has its own builder. Measured on the
projector's first vision block, 196 patches through 768 -> 3072 -> 768:
**3.5 ms, ~790 GFLOP/s**, from an 11.5 MB artifact that took 2.6 s to
compile. That is the largest share of a transformer layer's arithmetic
running as a single graph invocation.

Two things had to be discovered rather than assumed, and both are recorded
here because neither is guessable from the vendor's headers.

**The provider registers no `Gelu` builder.** The string is in the library,
but the registration table maps 77 op types and `Gelu` is not among them —
`Erf`, `Add` and `Mul` are, so GELU is spelled out as
`0.5 * x * (1 + erf(x / sqrt(2)))`. The `* 0.5` folds exactly into the
`down` weights, which are quantized anyway, costing nothing.

**A QDQ tensor carries exactly one quantization.** Reading one tensor at two
scales looks like a way to fold a constant multiply in for free, and it
compiles — and then computes something else: 91% wrong against a CPU
reference, against 0.5% once the two multiplies were made real operations.
A graph that compiles is not a graph that is right.

### Preparation happens at startup, not by hand

None of this is something to run. When a model is served and a multimodal
projector sits beside it, the server checks whether that projector's vision
blocks are compiled for this machine's NPU and compiles the ones that are
not — before the weights are mapped, and only ever once:

```
orangu-server: [npu] compiling 16 vision block(s) of mmproj-gemma-4-E4B-it-Q8_0.gguf at 196 tokens — one time, a few seconds each
orangu-server: [npu] 16 block(s) compiled in 41s, cached in /home/pgmoneta/.orangu/npu
```

Every start after that is silent and free: the check is a cache lookup, and
a machine with no NPU pays only a probe that fails immediately. `npu_precompile
= off` in `[orangu-server]` turns it off.

The compiling runs in a **child process**, which is not an implementation
detail. The compiler loads the vendor's ONNX Runtime provider and the runtime
loads NOE; each carries its own copy of the same user-mode driver, and
whichever loads first captures the other's symbol bindings — in one process
that yields wrong answers rather than errors. So the server re-runs its own
executable to compile and only ever reads the cache itself. That is what the
hidden `npu-compile` and `npu-run` subcommands are for: they are how this
talks to itself across a process boundary, not a workflow anyone follows.

Only a projector is prepared, and the reason is worth stating. A compiled
graph has exactly one static shape, and a vision encoder's shape never
varies — 224x224 at patch 16 is always 196 patches — so one compile serves
every image forever. A language model's token count is a property of each
request, so nothing is precompiled for one.

The cache lives in `~/.orangu/npu`, keyed by a fingerprint of the model's
tensor table and by token count. A rebuilt or different GGUF misses rather
than silently running another model's weights.

The whole vision tower of the Gemma 4 projector, all 16 blocks, measured
through the same path:

```
16 block(s): 53.37 ms total, 831.8 GFLOP/s aggregate
```

That is 180 MB of cache, about 40 seconds to compile once, and a few
milliseconds to load each block.

**What this cannot do is calibrate honestly.** Static quantization wants
activations from real inputs; with none to hand it synthesizes them uniformly
across each layer's range, which is the worst case for quantization error
rather than a typical one. That is enough to compile a block and measure it,
and not enough to deploy one — see below.

**The accuracy cost is real and should be measured before it is relied on.**
The device carries one scale per tensor where `Q8_0` carries one per 32
weights, and that shows: against an `f32` reference, worst-case error was
~10% of the largest output on a single projection, and ~11% through a whole
fused feed-forward block — so the eight quantized stages a block needs cost
little more than one projection does. Those runs drive the layer with
activations spread uniformly across the whole calibrated range, which is the
worst case rather than the typical one — real activations concentrate — but
per-tensor `uint8` is inherently coarser than the quantization the GGUF
already carries, and no amount of engineering changes that.

One tuning result is worth keeping, because it points the opposite way to
intuition. Activation ranges are measured on the host and widened by a
margin for values the calibration did not reach. Narrowing that margin looks
like free precision; measured on the real block it went the other way — 1.25
gave 10% error, 1.10 gave 18%, 1.02 gave 24%. Saturation costs far more than
coarseness, so the rule is to calibrate on enough data that the range is
real, then leave room for the tail.

Chained layers need **calibration**, not a derived bound. A single layer can
assume its own worst case; chained, each layer's worst case becomes the
next's assumed input and the bound compounds until the real activations
quantize to nothing — a two-layer stack built that way returned all zeros.
`compile_stack` therefore runs the layers on the host in `f32` over
representative input and quantizes each activation to the range observed.

What orangu does not do is serve a **GGUF** model there, for reasons that
are about the engine rather than the device.

A compiled graph has one fixed shape. Every distinct (weight matrix, token
count) pair needs its own compile, at roughly 100-250 ms each, and a 4B
model has hundreds of projections — so serving needs an ahead-of-time
compile pass whose artifacts are cached, not a backend that compiles on
demand. That pass does not exist yet.

Compiling and executing also cannot share a process. `libnoe.so.0` carries
its own copy of the vendor user-mode driver, and 342 of its symbols collide
with the `libaipu_driver.so` the execution provider loads; whichever is
loaded first with `RTLD_GLOBAL` captures those bindings for both. The
failures this produces are shape-dependent and not always errors, which is
what makes the rule strict: compile in one process, serve in another.

And the device is an integer engine. Each tensor a graph declares carries a
single `scale` and `zero_point` for the whole tensor, where GGUF's K-quants
carry a scale per 32-256 element block. NPU-resident weights would have to
be requantized, losing the K-quant scheme.

`backend = npu` is therefore recognized but always fails at startup, with
that explanation rather than `invalid value` — someone who has just seen the
device listed here should not be left wondering whether it was a typo. It is
also not in the `auto` order, so nothing selects it by accident.

One more thing is worth knowing before the payoff is assumed. The NPU shares
system DDR with the CPU and the GPU, so it has no bandwidth advantage for
_decode_, which is bandwidth-bound; only prefill is compute-bound enough to
have headroom. The measurements agree: at a decode-sized projection (8
tokens, 64x32) the NPU takes 0.111 ms against 0.034 ms for a naive scalar
CPU loop, and only becomes worth the trip at prefill shapes.

**`suggest`** estimates a GGUF model _size_ (parameter count, not a
specific model yet) likely to run comfortably on this machine, printed as a
table — one row per context length, one column per quantization — sized
against two budgets: dedicated GPU VRAM alone (its table is skipped
entirely on a machine with no dedicated GPU at all, rather than printing a
useless 0 B budget of nothing but `-`), and the machine's total — the
largest single memory pool on it, GPU or system RAM:

```sh
orangu-server suggest
```

```
Suggested model size (Dedicated)
  Estimated budget : 3.98 GiB

  Context  Suggestion (Q2_K)  Suggestion (Q4_K_M)  Suggestion (Q8_0)
  -------  -----------------  -------------------  -----------------
  1K       ~9B parameters     ~4B parameters       ~3B parameters
  ...

  Catalogue models that fit, with the context that fits:
    (decode estimate: weights read at <rate> GB/s on <card>, measured here)
    unsloth/gemma-4-E2B-it-GGUF:Q4_K_M            3.1 GB    8K  ~<n> tok/s  all,code,review
    unsloth/Qwen3-4B-GGUF:Q4_K_M                  2.5 GB   16K  ~<n> tok/s  all,code  draft_model unsloth/Qwen3-0.6B-GGUF:Q4_K_M
    ...
```

Under each budget's table come the models of a small curated catalogue that
fit it — each a model this server serves, at the quantization `download`
fetches for it, with its file's size, the largest context up to the one it
is sized for whose memory fits beside the file, the roles it suits, and the
drafter that pairs with it where there is one. A model listed at a shorter
context than another of its size has a larger cache per token.

**The decode estimate is measured on this machine.** A decode step reads
every weight a token touches once, so its rate is close to how fast the
decode kernel reads weights, divided by the bytes a token touches. The first
is measured: `suggest` runs the server's own one-token `Q4_K` kernel over
256 MiB of weights on the card the server would choose, and on the cores,
for a second and a half each, and keeps the result per device and driver in
`~/.orangu/server/tuning/speed-<key>.json`, so only the first run pays for
it. The second comes from the catalogue: the file, or for a mixture of
experts (`…-A3B`) the share its active parameters are, and for a gemma-4 `E`
model (`…-E2B`) its effective ones. The `Dedicated` table prices its models
at the card's rate, the `Total` table at the rate of the pool it names. It
is a best case — the weights alone, at depth zero, one stream — and attention
at depth, layers moved to the host and a busy machine are slower. Delete the
file to measure again.

Both budgets are a **largest single pool**, never a sum of pools: a model
is loaded onto one device and runs on one backend, with no tensor split
across two GPUs and no partial-offload split of layers between a GPU and
the CPU, so no run can draw on a discrete card's VRAM _and_ system RAM (or
on two cards) at once. Dedicated VRAM is one of the
candidates for it, which makes the `Dedicated` table above the _fast_
subset of this one rather than a separate machine.

Each budget names the pool it came from — `3.98 GiB (Navi 14 [Radeon RX
5500M])`, or `62.19 GiB (system RAM)`. On a machine with several GPUs a
bare byte count is a number whose most plausible misreading (the iGPU,
which reports the whole of system RAM as its memory) is off by an order of
magnitude.

The memory-estimation formula mirrors [Sam McLeod's GGUF VRAM
Estimator](https://smcleod.net/vram-estimator/): model weight bytes scale
as parameters × bits-per-weight ÷ 8, KV cache bytes scale with context
length × layers × hidden size, plus a small fixed runtime overhead. Both
budgets are sized against total memory rather than what happens to be free
right now, so treat them as hardware ceilings, not promises.

Every figure in the table is _estimated_, and the report closes by saying
so. No model has been chosen at this point, so there is no file to read:
layer count and hidden size are themselves derived from the parameter count
via the standard transformer approximation. This is a size class, not an
answer about a particular model. Once you have picked one, `download` reads
that repo's real tensor tables before fetching it — and `plan` does the
same for a model already on disk. Both give the exact figures this table can
only approximate.

`--sort best` answers the question for the models already installed. It
prints the machine's report, then the top 10 installed models that run here,
one row per repo, using the same ranking as `list --sort best` (below):

```sh
orangu-server suggest --sort best
```

```
Best installed models (top 10)
  Memory           : 62.19 GiB RAM, 3.98 GiB GPU
  Context          : 8192

 NR  MODEL                                  QUANT    SIZE       LAST_USED         DATE        FIT      SUPPORTED
106  unsloth/Qwen3.8-27B-GGUF               Q4_K_M   15.33 GiB  2026-10-27 05:44  2026-08-13  RAM      Yes (qwen35)
...
```

Fewer than 10 rows means fewer than 10 installed repos run on this machine.
Unlike plain `suggest`, this form reads the configured `models` directory.

**`list`** recursively scans the configured `models` directory for `.gguf`
files and prints one row per model (a multi-shard model collapses into a
single row, with `SIZE` summed across shards):

```sh
orangu-server list
orangu-server list --sort size       # largest first
orangu-server list --sort last-used  # most recently used first; Never last
orangu-server list --sort best       # fits this machine first, then newest
```

```
NR  MODEL                                        QUANT   SIZE        LAST_USED        SUPPORTED
 1  unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF    Q4_K_M  17.28 GiB   2026-08-24 15:42  Yes (qwen3)
 2  unsloth/Qwen3-Coder-480B-A35B-Instruct-GGUF  Q4_K_M  270.14 GiB  Never             Yes (qwen3)
 3  ggml-org/gemma-4-12B-it-GGUF                 Q4_K_M  7.14 GiB    2026-08-21 09:16  Yes (gemma4)
 4  unsloth/GLM-5.2-GGUF                         Q4_K_M  433.83 GiB  Never             Yes (glm-dsa)
 5  unsloth/GLM-5.3-Flash-GGUF                   IQ1_M   90.88 GiB   Never             Yes (glm5-next)
 6  unsloth/GLM-4.6-GGUF                         Q4_K_M  204.15 GiB  Never             No (glm4moe)
```

By default, `NR` numbers models alphabetically by `MODEL`, starting from 1 — a
shorthand for `show` so you don't have to retype a long `MODEL` string.
`--sort size` and `--sort last-used` reorder the rows but retain those default
numbers; ties stay alphabetical and models never used sort after dated rows.

`--sort best` ranks every installed model for this machine and adds two
columns. Models group by whether they run here, and within each group newer
comes first:

- `FIT` weighs the file's real tensor tables, plus the KV cache for the
  configured `context` (8192 tokens when none is set), against total memory.
  `GPU` means what a backend uploads fits on the largest dedicated card, `RAM`
  that all of it fits in system RAM, and `GPU+RAM` that it fits only across
  both. These rank first. `Streams` follows: the dense part fits and the
  experts are read from disk as they are routed, so the model runs slowly.
  Then come `No`, a model too large to run, and `-`, a file this build cannot
  serve (including companions).
- `DATE` is when the model's Hugging Face repo was created, which is looked up
  once and kept in `~/.orangu/models`. A date with a `~` is the file's own
  modification date, used when there is no repo or no answer from the Hub.
  A repo's date is that of the upload, so a recent re-upload of an old model
  counts as new.

The version in a model's name refines the date. Inside one family a higher
version always ranks above a lower one: `Qwen3.8` above `Qwen3.5`, whatever
order their repos were created in. A family is the name before its first number
(`qwen`, `gemma`, `deepseek-v`), and a size such as `27B` is not a version.
Rows of the same repo rank the card first, then the quantizations `download`
prefers (`Q4_K_M`, `Q8_0`), then other quantizations before plain floats, and
larger before smaller.
When a file was downloaded by `-hf`/`--hf-repo`, `MODEL` is the repo id to
hand back to `-hf`: `<user>/<model>`. The `:quant` tag is left off — `QUANT`
shows it in the next column — so two quantizations of one repo print the same
`MODEL` and are told apart by their `QUANT` cells. Both spellings resolve
against what's on disk, so `unsloth/gemma-4-E2B-it-GGUF` and
`unsloth/gemma-4-E2B-it-GGUF:Q4_K_M` name the same local model; use the
tagged form (or the row's `NR`) to pick one particular quantization of a repo
that has several, and to ask for one that isn't downloaded yet. The
companion files `download` fetches beside a model — a multimodal projector
(`mmproj-*.gguf`) and a multi-token-prediction head (`MTP/mtp-*.gguf`, see
**Multi-token-prediction heads** below) — don't count as models of their own:
each is meant to be loaded _alongside_ a base model, not to stand in as one,
so neither gets a row, and both go with the repo once its last model is
deleted.

`QUANT` is the quantization the model's file name states: the trailing run
of letters, digits and underscores after the last `-` or `.`, once any shard
suffix is stripped. That is the same tag a `:quant` suffix names, so the two
always agree. It is shown only when it reads as a quantization (`Q4_K_M`,
`IQ2_XXS`, `TQ1_0`, `F16`, ...). A name that ends in something else
(`gemma-4-E2B-it`) falls back to the `ggml_type` holding the most tensor
_elements_ across every shard. The fallback is coarser, which is why the name
wins when there is one: a real `Q4_K_M` model can have `Q5_K` or `Q6_K` as its
most common type, and the fallback cannot tell `Q4_K_S` from `Q4_K_M`, since
both store most tensors as `Q4_K`. A file that fails to parse (a truncated
download, or not a GGUF file) is still listed, with its error in place of
`QUANT` and `SIZE`, so one bad file does not stop the scan.

`SUPPORTED` says whether this build can actually load the model's
architecture — `Yes (<arch>)` or `No (<arch>)`. The name usually comes from
`general.architecture` (e.g. `qwen3`, `gemma4`, `glm-dsa`). Some image models
are identified by their tensors (see [Supported GGUF architectures](#supported-gguf-architectures)).
A `No` row (like
the `glm4moe` one above — an ordinary GQA-with-experts model that shares a
name with the supported `glm-dsa` and none of its graph) is printed greyed
rather than hidden: you can still
select it, but loading it will fail with a clear "not yet supported" error,
so the column tells you that up front. A file that only serves beside a
model — a speech model's codec or voice pack — is `Companion (<arch>)`,
here `Companion (qwen3tts)`, and is never served on its own. The greying is only emitted to a
terminal — piped or redirected output stays plain text, so the shell
completion scripts that read `list` by column keep working.

`LAST_USED` is the local date and time at which that model last completed
server startup. `show`, `plan`, shell completion, and failed startup attempts
do not change it. `Never` means the model has not been successfully served
since tracking was introduced. The versioned JSON file `~/.orangu/models`
stores the model name, canonical path, download time, and last-use time.
Downloads create records, manually installed models acquire one when first
served, and deleting a model removes its record.

For every row that names a Hugging Face repo, `list` also checks that repo's
current `main` commit against the one the local copy was downloaded at, in
parallel across every distinct repo on the list. A row that's behind gets a
trailing `(Refresh)` marker after its last column:

```
NR  MODEL                                      QUANT   SIZE       LAST_USED        SUPPORTED
 1  unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF  Q4_K_M  17.28 GiB  2026-08-24 15:42  Yes (qwen3) (Refresh)
 2  ggml-org/gemma-4-12B-it-GGUF               Q4_K_M  7.14 GiB   Never             Yes (gemma4)
```

`refresh` (below) is the command that acts on it. The check needs the Hub to
be reachable: when it isn't, `list` still prints its table and simply skips
the check, silently, rather than failing or leaving a stale marker. A model
outside the Hugging Face hub cache layout has no repo to check against and
never gets a marker.

**`show`** prints a GGUF file's full metadata — every key/value pair in the
file, not just the well-known keys. Omit the argument entirely to pick one
interactively (`list`'s own table, then an `NR` prompt):

```sh
orangu-server show 3                                     # NR from `list`
orangu-server show unsloth/Qwen3-Coder-Next-GGUF          # MODEL from `list`
orangu-server show Qwen3-Coder-30B-A3B-Instruct.gguf      # bare name under `models`
orangu-server show ./relative/or/absolute/path.gguf
orangu-server show 3 --tensors   # also list every tensor's shape/type/offset
orangu-server show 3 --full      # print full arrays instead of a preview
orangu-server show 3 --path      # only the file path(s), every shard, one per line
orangu-server show               # no argument: list, then pick an NR interactively
```

Array-valued metadata (e.g. `tokenizer.ggml.tokens`, which routinely holds
well over 100,000 entries) is truncated to a short preview by default —
`--full` disables that. Tensor data itself is never read, only the header,
metadata, and tensor-info table, so `list`/`show` stay fast even against
multi-gigabyte model files.

**`plan`** reports what a model already on disk would need to run here —
**without loading it**. It resolves its argument exactly as `show` does,
and prints the same report `download` prints before fetching a model:

```sh
orangu-server plan 4                       # NR from `list`
orangu-server plan unsloth/GLM-5.2-GGUF    # MODEL from `list`
orangu-server plan                         # no argument: list, then pick an NR
orangu-server plan 4 --deep                # also verify shards and architecture
orangu-server plan 4 --deep --json         # one JSON line, for a program
```

```
Model      glm-dsa · 11 shards · 433.83 GiB on disk
Dense      10.24 GiB — attention, norms, embeddings, shared experts. Must be resident.
Experts    423.59 GiB — 256 per layer x 75 layers, 22.60 MiB each. Can stream.
Per token  13.24 GiB of experts (8 of 256 per layer, 75 layers)
This box   62.19 GiB RAM available, 3.98 GiB VRAM (AMD Radeon RX 5500M)
Verdict    runnable by streaming: dense fits, 371.64 GiB of experts do not and will
           come off disk at 13.24 GiB per token, the storage under the model sets the speed
Device     6.14 GiB too large for this GPU (3.98 GiB) — the driver will page weights
           in and out on every token, which is slow rather than fatal. A smaller
           quantization, or `backend = cpu`, avoids it.
```

Only the GGUF tensor tables are read — a few hundred kilobytes at the head
of each shard — so planning that 434 GiB model costs about as long as `ls`,
not a thirty-minute load.

A last line prices the KV cache in each storage choice, at the configured
`context` or otherwise at 8192 tokens, for choosing `kv_cache` and
`kv_cache_values`. It says so when `backend` names one where `kv_cache` has no
effect.

`--json` prints the verdict as one line a program can act on — the
coordinator asks it before every start: `runs`, the `problems` that stop it,
and the arithmetic behind it. The model is placed card by card. The weights a
device backend uploads, with their KV cache, fill each dedicated card in turn;
`devices` lists each card's `memory_bytes` and `placed_bytes`. What the cards
cannot hold runs from the machine's memory, beside the weights no card takes
and the host KV pool. The KV cache is counted for every slot (`slots`) at the
configured `[orangu-server].context` (`context`; with `--deep`, which opens the
model to price it, and zero when it is unset): `kv_device_bytes` at two bytes
an element on the cards, and `kv_host_bytes` as the pool's `f32` rows, up to
the pool's size. `device_needs_bytes` is what wants a card, `host_needs_bytes`
what only the machine's memory holds, and `memory_needs_bytes` the machine's
memory needed in all, against `memory_bytes`. `runs` is false when that is more
than the machine has, and with `--deep` when a shard is missing or the
architecture unknown. `needs_bytes` and `capacity_bytes` give the two
together: everything the model needs, against the machine's memory plus its
dedicated cards' (`device_memory_bytes`, zero under `backend = cpu`).
`kv_bytes_per_token` gives one token's
KV bytes in each storage choice.

The split is the answer, not the file size. **Dense** weights are touched by
every token, so they must be resident. **Experts** on a mixture-of-experts
model are touched a handful at a time, so they can live on disk and be
fetched as the router asks for them; **Per token** is how much of them one
token pulls, which is what decides whether streaming is usable rather than
merely possible. A model whose dense part doesn't fit will not work at any
speed; a model whose experts don't fit is slow, and how slow depends on the
storage under it.

Each figure is printed in whichever unit suits it, the same way `list`
prints a model's size and the server prints its startup weight lines — so a
per-expert figure reads `22.60 MiB` while the per-token total above it reads
`13.24 GiB`, and a 318 MiB embedding model keeps its precision instead of
collapsing to `0.3 GiB`.

No yes/no verdict is offered beyond that wording, deliberately: weights page
in lazily, so a model that exceeds memory is slow rather than broken, and a
flat "no" would be wrong about exactly the case orangu's expert streaming
exists for.

**Two ceilings, reported separately.** `Verdict` is about system RAM and
`Device` is about the GPU, because a model has to clear both and they fail
differently. Too big for RAM is fatal. Too big for the card is the driver
paging weights in and out on every token — slow rather than broken, and
otherwise invisible until you notice the tokens crawling. A dense 21 GiB
model on a machine with 44 GiB of RAM and a 4 GiB card clears the first
comfortably and fails the second by 17 GiB, and only the `Device` line says
so:

```
This box   44.71 GiB RAM available, 3.98 GiB VRAM (Navi 14 [Radeon RX 5500M])
Verdict    fits in RAM with 23.74 GiB to spare
Device     16.98 GiB too large for this GPU (3.98 GiB) — the driver will page weights
           in and out on every token, which is slow rather than fatal. A smaller
           quantization, or `backend = cpu`, avoids it.
```

The GPU named is the largest **dedicated** one — the same card
`orangu-server` itself would select, since a discrete GPU outranks an
integrated one. An integrated GPU is deliberately not a candidate: it
reports the whole of system RAM as its memory, which is already on the RAM
line beside it, so counting it would both double-count and hide the real
ceiling behind a number an order of magnitude too large. On a machine with
no dedicated card there is no second ceiling and no `Device` line.

What the `Device` figure weighs is not the `Dense` figure. Routed _and_
shared experts have no GPU path, so on a mixture-of-experts model the card
holds less than the dense part — shared experts run for every token and
still live in host memory. The draft head, likewise, is charged to neither.

`--deep` adds a check that the plan is worth acting on: every shard present
and non-empty, and the architecture one this build actually implements.

```
Check      11 shard(s) readable, architecture supported
```

**`delete`** removes a model from disk, resolving its argument the same
way `show` does (or, omitted, the same interactive `list` + `NR` prompt
bare `orangu-server` uses to pick a model to serve — here picking one to
remove instead), and always against every shard the model is made of, so a
multi-shard model is deleted atomically rather than leaving orphans behind:

```sh
orangu-server delete 3                                     # NR from `list`
orangu-server delete unsloth/Qwen3-Coder-Next-GGUF          # MODEL from `list`
orangu-server delete Qwen3-Coder-30B-A3B-Instruct.gguf      # bare name under `models`
orangu-server delete                                        # no argument: interactive
```

```
Delete 'unsloth/Qwen3-Coder-Next-GGUF' (Q4_K_M, 4 files, 17.28 GiB) from /home/you/models? [y/N]: y
Deleted 'unsloth/Qwen3-Coder-Next-GGUF' (Q4_K_M, 4 files, 17.28 GiB)
```

Asks for confirmation first (`[y/N]`, defaulting to **No**) unless
`-y`/`--yes` is given. When a file lives under a Hugging Face hub cache,
its target blob is reclaimed too — but only when no other snapshot left in
that repo still references it — and any now-empty `snapshots/<rev>/` or
`models--<user>--<model>/` directory left behind is cleaned up, never
anything above the configured `models` directory itself.

**`refresh`** downloads a model again at its repo's newer commit — what a
`(Refresh)` marker in `list` asks for. It is `delete` plus `download` of the
same `<user>/<model>:<quant>` spec, in one step:

```sh
orangu-server refresh 3                                        # NR from `list`
orangu-server refresh unsloth/Qwen3-Coder-Next-GGUF             # MODEL from `list`
orangu-server refresh bartowski/Llama-3.2-1B-Instruct-GGUF:Q6_K # one quantization of several on disk
orangu-server refresh --all                                     # every model marked (Refresh)
orangu-server refresh                                           # no argument: interactive
```

```
Deleted 'unsloth/Qwen3-Coder-Next-GGUF' (4 files, 17.28 GiB)
Downloaded to /home/you/models/models--unsloth--Qwen3-Coder-Next-GGUF/snapshots/<newcommit>/...
```

Nothing is deleted until the Hub has been asked. `refresh` compares the
repo's file hashes against the ones on disk — the same comparison `list`
marks `(Refresh)` from, per file rather than per commit, so a commit that
touched only another quantization doesn't count — and a model already at the
latest revision is a no-op:

```
$ orangu-server refresh 3
'unsloth/Qwen3-Coder-Next-GGUF' is already at its repo's latest revision; nothing to do.
```

Offline, or with the repo unreachable for any other reason, `refresh` does
nothing at all rather than guessing. "Not known to be behind" is not the same
as "current", and acting on the guess would delete a model that then could
not be downloaded again:

```
$ orangu-server refresh 3
Could not reach Hugging Face for 'unsloth/Qwen3-Coder-Next-GGUF:Q4_K_M', so there is no way to tell whether 'unsloth/Qwen3-Coder-Next-GGUF' is behind its repo; nothing was changed.
```

When a refresh does go ahead, the local copy really does go first. A changed
repo means a full second copy on disk, not a cheap blob-sharing snapshot, so deleting first means a 17 GiB
model needs 17 GiB free to refresh rather than 34 — at the cost that an
interrupted download leaves the model missing rather than stale. Re-running
`refresh` (or `download`, which resumes from the `.part` file left behind)
is what recovers from that.

The argument resolves the way `delete`'s does, with one difference: a `MODEL`
name that matches more than one row is an error rather than a first-match.
Since `refresh` deletes what it then downloads, silently picking a row would
refresh the wrong quantization _and_ leave the one you meant untouched:

```
$ orangu-server refresh bartowski/Llama-3.2-1B-Instruct-GGUF
error: 'bartowski/Llama-3.2-1B-Instruct-GGUF' names 2 models on disk (Q4_K_M, Q6_K); name the quantization too — 'bartowski/Llama-3.2-1B-Instruct-GGUF:Q4_K_M' — or use an NR from 'orangu-server list'
```

With no argument, `refresh` prints `list`'s table with every row that is
_already_ current greyed out — the inverse of what `list` greys — so the only
`NR`s standing out are the ones worth refreshing, and prompts for one. When
nothing is behind, or the Hub couldn't be reached at all, it says so instead
of opening a picker whose every choice would be a no-op. A model that didn't
come from Hugging Face has no repo to refresh from; naming one is an error,
raised before anything is deleted.

`refresh --all` performs the same Hub check once, then refreshes every row
that would carry `(Refresh)` in `list`. Already-current and hand-copied models
are left alone. A repository that could not be reached is reported and
skipped: an unknown remote state is never treated as stale, so an offline or
partly unreachable run does not delete models speculatively. `--all` cannot
be combined with a model argument. `refresh` does not prompt, and accepts
`-y`/`--yes` without effect.

**`verify`** reads a model's files back from the disk and holds them against
the digests the Hub publishes, the same check a download ends with. It finds
what has gone wrong since: a failing disk, a file cut short or changed.

```sh
orangu-server verify 3                                  # NR from `list`
orangu-server verify unsloth/Qwen3-Coder-Next-GGUF:Q4_K_M # MODEL from `list`
orangu-server verify --all                              # every downloaded file
orangu-server verify                                    # no argument: interactive
```

```
OK       u/model-GGUF: model-Q4_K_M-00001-of-00002.gguf (SHA-256)
DAMAGED  u/model-GGUF: model-Q4_K_M-00002-of-00002.gguf: does not match its SHA-256
OK       u/model-GGUF: mmproj-F16.gguf (SHA-256)

2 file(s) OK, 1 damaged or unreadable, 0 with nothing to check against

To replace what is damaged, delete:
  /home/you/models/models--u--model-GGUF/blobs/4f1c…
and download again, which fetches only what is missing:
  orangu-server download u/model-GGUF:Q4_K_M
error: 1 file(s) damaged or unreadable
```

| Result | Meaning |
| :-- | :-- |
| `OK` | The file is what the Hub published |
| `DAMAGED` | It is not |
| `FAILED` | It could not be read; the reason follows |
| `UNKNOWN` | There is nothing to hold it against, such as a `.gguf` copied in by hand |

A model is checked with every shard and the sidecars beside it (`mmproj`, a
draft head). `--all` checks every downloaded file, including what an image,
video or speech model takes from other repositories, and reads a file two
revisions share once. `verify` changes nothing on disk, and exits with an
error when a file is damaged or cannot be read, or when it could check nothing
at all. Every byte is read, so a large model takes as long as the disk needs;
on Linux what the system still holds of the file in memory is dropped first,
except what a running server is using, so that it is the disk that is read.

The cache names each file after its digest, so no network is needed. Where the
cache holds copies instead of links (Windows without developer mode), the Hub
is asked, and offline such a file is `UNKNOWN`.

The digests come from the Hub, as the files do. They show that a file is the
one the repository holds, not that the repository can be trusted.

## Bundling: the server and a model as one file

```sh
orangu-server bundle unsloth/gemma-4-E2B-it-GGUF:Q4_K_M --all -y
```

```
Model      unsloth/gemma-4-E2B-it-GGUF:Q4_K_M (2.89 GiB)
Role       all
Binary     /usr/local/bin/orangu-server (57.10 MiB, x86_64)
Output     ./orangu-server-bundle-x86_64 (2.95 GiB)
Wrote ./orangu-server-bundle-x86_64 (2.95 GiB)
```

`bundle` writes a **new executable** carrying both this server and the model
it should serve. Running it needs nothing else — no models directory, no
download step, and no `orangu-server.conf`:

```sh
chmod +x orangu-server-bundle-x86_64
./orangu-server-bundle-x86_64
```

```
Model      unsloth/gemma-4-E2B-it-GGUF:Q4_K_M (gemma4 arch, CPU/AVX2, 30 layers, 32768 ctx)
Bundled    2.89 GiB embedded in /home/you/orangu-server-bundle-x86_64
UI         http://127.0.0.1:8200
API        http://127.0.0.1:8100
Metrics    disabled
Workers    disabled
API key    No
TLS        No
Speech     No
TTS        No
Workspace  /home/you
Frequency  Performance
```

One file to copy to a machine, and a working OpenAI-compatible server on it.
The model is _inside_ the binary — not downloaded on first run, not extracted
to a cache directory, not referenced from one — so the binary is as large as
the model, and copying it copies everything.

### Choosing the model and the role

Both come from the command line, or from the same prompts an ordinary
interactive `orangu-server` start uses:

```sh
orangu-server bundle                                    # prompts for model, then role
orangu-server bundle 3 --code                           # NR from `list`, coding role
orangu-server bundle ./my-model.gguf -o ./my-server     # a local file, a chosen output name
orangu-server bundle unsloth/gemma-4-E2B-it-GGUF:Q4_K_M # a repo, fetched first if not cached
```

With no model argument, `bundle` prints the same table `list` does and
prompts for one, with `unsloth/gemma-4-E2B-it-GGUF:Q4_K_M` ghosted as the
answer an empty line takes. Unlike the serving picker, an empty (or missing)
`models` directory is not an error: nothing has to be installed to bundle,
since the answer is a spec and a spec that names a Hugging Face repo is
fetched.

The role prompt follows, exactly as at startup, unless
`--all`/`--code`/`--review`/`--explorer`/`--embedding` was passed. Those work
both after the subcommand (`bundle <model> --code`) and before it
(`--code bundle <model>`). `-y`/`--yes` skips the role prompt as well as the
confirmation, taking `all`. The role travels _with_ the bundle: a `--code`
bundle comes up in the coding role wherever it's run, with no flag needed.

`-o`/`--output` chooses where to write; the default is
`./orangu-server-bundle-<arch>`, never the running binary's own name, so a
`bundle` run in a directory holding one can't overwrite it. `--binary` names a
_different_ executable to bundle into — a build for another platform, which
can't be run here to bundle itself.

### Baking in the address

`bundle` takes `--host`, `--port`, `--web` and `--metrics` too, and
records them _in_ the bundle — exactly as it records the role. A bundle is
started without a config file, so where it listens has to be decidable when
it is built, not only when it is run. (The `Listen` summary line below
reports only the API and console addresses; a baked-in `--metrics`
still takes effect at startup, same as every other resolved setting — see
its own `Metrics` banner line.)

```sh
orangu-server bundle <model> --all --host all -y   # LAN-reachable wherever it lands
orangu-server --host all bundle <model> --all -y   # the same, before the subcommand
orangu-server bundle <model> --all --web 0 -y      # API only, no web console
```

```
Model      unsloth/gemma-4-E2B-it-GGUF:Q4_K_M (2.89 GiB)
Role       all
Listen     API all:8100, console all:8200
```

The `Listen` line spells out in full where the bundle will listen,
defaults included. The console is on that address only when the bundle is
started with a password for it, `ORANGU_WEB_PASSWORD` or `ORANGU_API_KEY` in
its environment; without one it is served on `127.0.0.1`. Without any of these
flags a bundle keeps the built-in `127.0.0.1:8100` and `127.0.0.1:8200`.

The address is checked at build time rather than left for the target machine's
`bind` to reject: `--host` accepts `all`, `*`, or a literal IP address, and a
hostname or a typo is an error while there is still somebody to tell. Whatever
is baked in is a _default_, not a lock — the same
`--host`/`--port`/`--web`/`--metrics` flags at run time still override
it, and so does a config file.

### The architecture is in the name

The default output is `orangu-server-bundle-x86_64`,
`orangu-server-bundle-aarch64`, `orangu-server-bundle-x86_64.exe`, and so on.
A bundle is a file that gets copied around, and its one hard requirement is a
machine that can run it, so a directory holding bundles for three platforms has
to stay readable; three files called `orangu-server-bundle` would not be. It
also stops a cross-bundling run from writing over the bundle it made a moment
ago for a different target.

The architecture is read out of the **binary being bundled**, not taken from
the machine doing the bundling — ELF's `e_machine`, Mach-O's `cputype` (a
universal binary is named `universal`), or PE's `Machine`, which also decides
the `.exe` suffix. That is what makes `--binary` work: cross-bundling an
`aarch64` build on an `x86_64` host produces `orangu-server-bundle-aarch64`,
not a mislabelled `x86_64`. `bundle` prints the detected architecture on its
`Binary` line, so a wrong reading is visible before anything is written. An
executable format it doesn't recognize falls back to this machine's own
architecture rather than refusing to bundle.

### What a bundled server does differently

Only what it has to:

- **No config file is required.** With none found, a bundled server uses the
  address it was bundled with — `127.0.0.1:8100` for the API and
  `127.0.0.1:8200` for the web console unless `bundle` was given
  `--host`/`--port`/`--web` — plus the Hugging Face hub cache as its `models`
  directory, and the role the bundle was built with. Loopback rather than the usual `all`: a binary somebody
  downloaded and ran should not put itself on every interface of a network
  it knows nothing about. An `orangu-server.conf` that _is_ found is used in
  full, exactly as for any other server — including `host = all` to opt back
  in.
- **It serves its own model without asking.** There is nothing to choose
  between, so no model prompt and no role prompt appear. Naming a model on
  the command line still overrides it
  (`./orangu-server-bundle-x86_64 ./other.gguf`), and `--daemon` works with no
  `[orangu-server].model` key, since the bundle answers the question that
  key exists for.
- **The embedded model can't be deleted.** It isn't a file in the models
  directory, so it has no row in the web console's model manager and no
  Delete button anywhere; the console marks the header `bundled` instead of
  leaving an unexplained gap. Removing it means removing the binary.
- **Loading a different model still works.** The console's **Load** button
  re-executes the bundle with another model, as always; if that model fails
  to load, the fallback comes back to the embedded one rather than going to
  the network for it.

Everything else — endpoints, roles, backends, the web console, sessions — is
the same server, because it _is_ the same binary with bytes after it.

### Overriding the address and ports

`--host`, `--port`, `--web` and `--metrics` override whatever the config
file (or, for a bundle, the built-in defaults) resolved to:

```sh
./orangu-server-bundle-x86_64 --host all              # the API on every interface, not just loopback
ORANGU_WEB_PASSWORD=… ./orangu-server-bundle-x86_64 --host all  # the web console too
./orangu-server-bundle-x86_64 --host 0.0.0.0          # the same thing, spelled out
./orangu-server-bundle-x86_64 --port 9100 --web 9300  # both listeners moved
./orangu-server-bundle-x86_64 --web 0                 # web console off
./orangu-server-bundle-x86_64 --metrics 9400     # dedicated, unauthenticated /metrics
```

`--host` takes `all` (or `*`) for every network interface, or a literal
address — the same values `[orangu-server].host` accepts. It is how a bundle
that was not built with an address of its own gets exposed to the network for
one run, without writing a config file for it; to make that a bundle's
_default_, pass the same flags to `bundle` itself (see **Baking in the
address** above).

It moves the **web console with the API**, since the two share an address
unless something says otherwise. There are two exceptions. A config file that
set `[web].host` explicitly keeps that address, so an API deliberately
separated from the console cannot be exposed in a way that quietly exposes the
console too. And a console without a password stays on `127.0.0.1` (see
**Signing in** below). Use `--web 0` to turn the console off entirely when only
the API should be reachable.

`--metrics` moves with `--host` too, unless the config file sets
`[prometheus].host`, but only a config with `[prometheus].allow_open = yes`
serves it beyond `127.0.0.1`. It is `0` (disabled) unless a config file or
this flag names a port, since that listener carries no `api_key` check at all
— see **Monitoring: `/metrics` and `/ready`** above.

Where to listen is the setting that is routinely per-_run_ rather than
per-machine — a second server alongside one already on 8100, a port a firewall
happens to allow, a bundle that should be reachable from the LAN for one
afternoon — and a bundle may have no config file to edit. All four flags apply
to an ordinary `orangu-server` too.

### How it works

The bundle is the server's program image, byte for byte, with the model's
`.gguf` bytes appended after it and a manifest and 32-byte footer after
those:

```text
[ program image      ]  unchanged — the OS loader reads this and stops
[ padding to 4 KiB   ]
[ shard 1 .gguf      ]  and further shards for a split model
[ manifest (JSON)    ]  model, quantization, role, where each shard landed
[ manifest offset+len, magic ]
```

Appending to an executable leaves it runnable: the loader reads the program
headers at the front and never looks past what they describe. At startup the
server seeks to the last 32 bytes of its own file, and either finds the magic
— in which case the model is memory-mapped straight out of the executable,
with no copy and no unpacking — or doesn't, in which case it is an ordinary
`orangu-server`. Shards start on a 4 KiB boundary, so a bundled model's
tensor data is aligned exactly as it would be in a file of its own.

Because the manifest records where the program image ends, a bundle can be
bundled again: `./orangu-server-bundle-x86_64 bundle <other-model>` replaces the
model rather than stacking a second one behind the first.

On macOS the copied program image is re-signed ad-hoc (`codesign --force
--sign -`) _before_ the model is appended to it — `codesign` writes the new
signature at the end of the image it is given, so signing afterwards would
write it straight over the payload. Signing first leaves the model outside
the signed range, where the kernel never looks. If `codesign` isn't
available, `bundle` says so and names the command to run — without it macOS
kills the bundle on sight.

Releases ship the ordinary `orangu-server`, which includes `bundle`; the
bundles themselves are built locally, from whichever model suits the machine.

## Container image: the whole stack

`contrib/docker` builds one Podman or Docker image holding
`orangu-coordinator`, `orangu-server` and every model a coordinator
configuration names, found with `show <model> --path`:

```sh
cd contrib/docker
make CONFIG=~/.orangu/orangu-coordinator.conf    # build orangu:rocky10
make run                                         # http://localhost:9000/v1
```

Where a bundle is one server and one model in one file, the image is the
coordinator and all its profiles. The *Container image* chapter covers
building, the distros, running it and connecting `orangu`.

## Configuration

`orangu-server.conf`:

```ini
[orangu-server]
models = ~/models
model = unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
host = all
port = 8100
slots = 4
api_key = a-long-random-string
tls_cert = ~/certs/cert.pem
tls_key = ~/certs/key.pem
queue_limit = 16
context_shift = no
backend = auto
device = auto
kv_cache = f16
read_size = 8192
role = all
log_type = console

[web]
port = 8200
reexec = yes

[prometheus]
port = 8300
```

- `models` — the base directory a model spec resolves into: what `list`/
  `show` scan (recursively) for `.gguf` files, `download` fetches into, and
  the serving path resolves the CLI's positional `model` argument against.
  Required by every subcommand except `system` and a plain `suggest` (pure
  hardware inventory, no models directory involved) and a `show` given a
  direct path. `-i`/`--init` prompts for it with TAB-completion over real
  filesystem paths and an inline grey ghost suggestion of the directory
  being typed, so pointing at one is a prefix and a keypress rather than a
  full path typed out.
- `model` — a model spec, the same shape as the CLI's positional argument
  (a local `.gguf` path, an `NR`/`MODEL` label, or a `<user>/<model>
[:quant]` Hugging Face repo). **Required by `--daemon`**, which has no
  terminal to prompt on — unless the binary is a bundle, which carries its
  own model and so needs no key to name one. A `--daemon` run that _is_ given
  a positional model argument uses that instead of this key. An attached run
  still takes its model from the CLI argument when one is given; when none is, the interactive picker
  **pre-selects this one** — its `NR` is shown as the prompt's default and
  ghosted on the empty line, so a config that already names a model is one
  Enter away rather than a row to find. Type a different `NR` (or a label,
  or a path) to override it. A model the config names but that isn't
  installed has no row to point at; its spec is offered as written instead,
  and Enter fetches it exactly as `orangu-server <spec>` would. `-i`/`--init` prompts for it with
  TAB-completion over the models already installed under `models`, and an
  inline grey ghost suggestion that opens on the first of them and narrows
  as you type — unless exactly one is installed there, which is taken
  without asking. Each is offered as `MODEL:QUANT`
  (`unsloth/gemma-4-E2B-it-GGUF:Q4_K_M`), not as the bare `MODEL`: a repo
  with several quantizations on disk prints the same `MODEL` on every one of
  their rows, so the bare name would be listed once per quantization and
  would resolve to whichever came first rather than the one picked.
- `host`/`port` — the bind address, printed on startup. `host` defaults to
  `all` (`*` is accepted as an alias for it), which binds every network
  interface on the machine — the API and the web UI are then reachable from
  anywhere that can route to it, not just from this machine. Give a literal
  address instead to narrow that down: `127.0.0.1` keeps the server on the
  loopback interface only, and any other address of a local interface binds
  just that one. `-i`/`--init` prompts for it with TAB-completion (and an
  inline grey ghost suggestion) over `all`, `*`, and every address this
  machine's interfaces actually have, each shown with the interface it
  belongs to. `--host` on the command line overrides this for one run
  (`--host all` exposes a server a config keeps on loopback, and moves
  `[web].host` with it unless that key was set explicitly), `-p`/`--port`
  overrides `port`, `--web` overrides `[web].port`, and `--metrics`
  overrides `[prometheus].port` — see **Overriding the
  address and ports** above.
- `slots` — how many requests generate concurrently, each with its own KV
  cache (default `4`; `1` for `review`, which serves one request at a time,
  and for an image model, which draws one picture at a time; `8` for
  `embedding`). Decoding requests share one forward pass a step, so four
  agents get about twice the tokens of one; requests that arrive together
  with the same new prompt build it once; and a long prompt makes way for the
  others' decode steps between its layers. The KV pool is shared rather than
  split, so a slot costs a single request nothing. A request whose prompt
  the pool cannot hold beside what the running requests hold waits for
  them to give pages back, rather than starting beside them on a cache of
  its own that crowds the card for all of them; a prompt larger than the
  whole pool starts at once on a cache of its own. A request is promised
  its prompt and then each step's rows as it reaches them, not its whole
  `max_tokens`, so a large answer cap keeps nobody waiting; when the
  running answers outgrow the pool, the most recently started request
  gives its pages back, waits for the older ones and resumes where it was,
  reusing what of its own work is still cached. `1` serves one request at
  a time.
- `tls_cert` / `tls_key` — PEM paths for serving **HTTPS** instead of HTTP.
  Both or neither: setting one alone is a startup error rather than a
  half-enabled server, because the alternative is serving in the clear while
  the config looks like it does not. The banner then reads `API
https://…` and `TLS Yes`, and a certificate that will not load is a
  startup failure naming
  the file — a server that quietly fell back to plain HTTP because a key was
  unreadable is the failure worth being loud about. Any PEM key works
  (PKCS#8, PKCS#1 or SEC1), since which one a tool emits is not something you
  choose. Terminating TLS in a reverse proxy in front of the server remains
  perfectly valid and is what most fleets do; this exists so that a single
  binary on one machine, with no package manager, is not forced into one.

                        ```sh
                        openssl req -x509 -newkey rsa:2048 -nodes -days 365 \
                          -subj "/CN=your-host" -addext "subjectAltName=DNS:your-host" \
                          -keyout key.pem -out cert.pem
                        ```

- `api_key` — the bearer token every request must carry. Unset by default,
  which leaves the server open; that is right for the loopback address it also
  defaults to, and becomes wrong the moment `host` is widened. Nothing about
  binding to a network should silently also mean publishing an inference
  engine, so set this whenever you set `host`. The startup banner's `API key`
  row reports which it is on every start, `Yes` or `No`, on the line under
  the address it gates. Clients send it as
  `Authorization: Bearer <key>` — the orangu client already does, from its own
  `api_key`, and so does every OpenAI-shaped client — or as `x-api-key: <key>`,
  which is what Anthropic SDKs send. **`ORANGU_API_KEY`
  overrides the file**, which is the spelling a real deployment wants: a
  secret in a config file is a secret on disk and in every backup of it. Only
  `/health` and `/ready` stay reachable without the key: they say the process
  is up and whether it can take work, and a probe that needs a credential is a
  probe that fails before credentials are distributed. Everything else —
  `/v1/*`, `/metrics`, `/slots`, `/v1/shutdown` — answers `401` with
  `WWW-Authenticate: Bearer`.
- `web_search` — the SearXNG instance (its base URL, with the JSON output
  format enabled) the Anthropic-compatible `web_search` server tool
  searches, or `off`, the default.
- `code_execution` — how the Anthropic-compatible `code_execution` server
  tool runs the code a model writes: `bwrap` runs each command in a
  bubblewrap sandbox (no network, nothing of the host but `/usr` and a few
  `/etc` files, read-only, and the container's own `/workspace`), and
  `off`, the default, refuses a request that declares the tool. The same
  sandbox runs a Managed Agents session's `bash` and `grep` tools, with the
  server's network when the session's environment is `unrestricted`; with
  `off`, a session of an agent that has them on is refused. `bwrap` has
  to be installed and unprivileged user namespaces allowed. The code still
  runs as the server's user, on the server's CPU and memory, so turn it on
  only for clients trusted to run code there.
- `api_data` — the directory the Anthropic-compatible Files, Message
  Batches, Skills and Managed Agents APIs and code execution store their
  data in: uploaded files under `files/`, batches under `batches/`, skills
  under `skills/`, code execution containers under `containers/`, agents,
  environments and sessions under `agents/`, `environments/` and
  `sessions/`. Default `~/.orangu/api`.
  What is stored there stays until it is deleted through the API — a
  container until 30 days after its last use.
- `context_shift` — `yes` lets a conversation outgrow the context window, by
  dropping its oldest tokens, instead of refusing the prompt or ending the reply
  at the window (default `no`; see **Context shift** below). `context_keep` is
  how many of the first tokens always stay (default `0`, which keeps the first
  token only), and `context_shift_drop` is the share of the rest one step drops
  (default `0.5`). `context_shift_keep_rows` — `yes` shortens the pause a shift
  makes in a reply, at the price of an inexact one (default `no`).
- `context_compaction` — `on` summarizes the oldest messages of a
  `/v1/chat/completions` or `/v1/messages` conversation that outgrows the
  context window, for every request that does not set `context_compaction`
  itself (default `off`; see **Context compaction** below).
- `queue_limit` — how many requests may **wait** for a slot before the server
  starts refusing (default `16`; `0` is unbounded). Beyond the limit a request is
  answered immediately with `503 Service Unavailable` and `Retry-After: 1`
  rather than joining the queue. The default leaves room for a burst of agents
  beyond the slots; a shared server may want a tighter number, because
  without one overload turns into every client waiting
  indefinitely with nothing to tell them why. A `503` arriving in milliseconds
  is more useful than a token arriving in minutes. Requests pinned to a slot
  with `id_slot` bypass the limit — they are waiting for one specific slot's
  warm cache, not competing for admission. Current depth and the limit are
  both on `/metrics`.
- `kv_cache` — how the KV cache is stored. On the Vulkan-family backends
  (Vulkan, Metal, DX12) it is the device mirror: `f16` (the default), `q8_0`,
  or `f32`. The KV cache is re-read in full by every attention dispatch and
  grows with context, so its storage width multiplies attention's memory
  traffic directly. `q8_0` is about **44% smaller than `f16`** and cuts
  attention's read bandwidth at long context — measured −32% attention GPU
  time at ~295 tokens, the saving growing as the cache grows, at a slight cost
  at short context from the per-write quantize. It is the only setting here
  that is **lossy**: it changes generated text, which is why it is not the
  default and why it is worth choosing deliberately rather than being switched
  on for you. Set it when memory is the binding constraint — it buys context
  and concurrent `slots` out of the same VRAM. `f32` is larger and slower than
  `f16` for no measured quality gain, and exists mainly because it is what an
  adapter without `f16` support falls back to anyway.

    On the CPU backend only `q8_0` changes anything: it stores full pages of the
    cache at 8 bits a value, about 72% smaller than the `f32` used otherwise.
    `f16` and `f32` both leave the rows as `f32`, because `f16` makes host
    attention slower. See `kv_cache_values` for what else the CPU backend takes
    and which models it applies to.

    A GPU server also keeps full pages of the cache in system memory, for reuse
    and for restarts. When the whole model runs on one GPU, those pages use the
    GPU's format: `f16` takes half the host memory of `f32`, and `q8_0` a little
    over a quarter. A model spread over several devices, and a model whose
    architecture reads its cache directly, keeps `f32` pages in system memory.

    `q8_0` on a GPU needs a cache row that is a whole number of 32-element
    blocks. A model with other rows keeps `f16`, and startup says so.

    When memory leaves one request less than 16384 tokens, and the model could
    hold more, startup warns, and suggests `q8_0` where it would raise the limit.
    Where host memory sets the limit and the host pages stay `f32`, the warning
    names `ORANGU_KV_POOL_BYTES` instead, the host memory the cache may take.

    On CUDA, OpenCL and ROCm the key has no effect. `ORANGU_KV_CACHE` overrides
    it for one run.
- `kv_cache_values` — how the **values** of the KV cache are stored, where they
  should differ from the keys: `f32`, `q8_0` or `q4_0`.
  Unset, values follow `kv_cache`. Keys and values do not need the same
  precision: keys decide which rows attention reads, while values are averaged
  together, so values lose little at 4 bits and keys lose a lot. That is why
  `q4_0` is offered here and `kv_cache` refuses it.

    On the CPU backend:

    | `kv_cache` | `kv_cache_values` | KV bytes per element | Quality |
    | :-- | :-- | :-- | :-- |
    | *(default)* | *(unset)* | 4 | exact |
    | `f32` | `q4_0` | 2.31 | small loss |
    | `q8_0` | `f32` | 2.56 | small loss, larger on some models |
    | `q8_0` | *(unset)* | 1.13 | small loss, larger on some models |
    | `q8_0` | `q4_0` | 0.88 | as `q8_0`, slightly more |

    On a Vulkan-family GPU the values are the keys' own format or `q4_0`; any
    other pair is refused at startup:

    | `kv_cache` | `kv_cache_values` | KV bytes per element | Quality |
    | :-- | :-- | :-- | :-- |
    | `f16` | *(unset)* | 2 | the default |
    | `f16` | `q4_0` | 1.31 | more than `q8_0`, clear on some models |
    | `q8_0` | *(unset)* | 1.13 | small loss, larger on some models |
    | `q8_0` | `q4_0` | 0.88 | as `f16` with `q4_0` |

    Choose `q4_0` there to hold a longer conversation, or more of them, in the
    same video memory. Where the keys cannot be compact, because a row is not a
    whole number of 32-element blocks, the values are not either. On CUDA,
    OpenCL and ROCm the key is refused. `ORANGU_KV_CACHE_VALUES` overrides it
    for one run.

    Over 512-token windows of English text, every combination stayed within 0.7%
    of `f32` in perplexity on gemma-4 E4B, Ministral-3 3B and Qwen3 4B. An older
    model is more sensitive: Qwen2.5-Coder 0.5B rose 2.2% with `q8_0` keys and
    `q4_0` values, against 0.1% with `f32` keys. How much a model loses is a property of the model, so measure yours with
    `orangu-bench --perplexity` before relying on a lossy setting.

    Speed stays close to `f32`, and differences of a few percent either way depend
    on the model and the depth. Choose these formats for the context they buy, not
    for speed.

    Only the last, unfinished page of a cache stays `f32`, so the footprint
    follows the table at any useful context. The compact formats apply to the
    `llama`, `gemma`, `phi`, `mistral` and `muse` families. Other architectures log a
    warning and keep `f32`, and a recurrent model has no pages to compact.
    `orangu-server plan` prints what each choice takes for the model.
- `read_size` — the smallest explicit read of a model file, **in KiB**.
  Default `8192`, which is 8 MiB; `4` — one page — disables widening. Must be a
  positive multiple of `4`, because a read has to be a whole number of pages;
  anything else is refused rather than quietly rounded.

    It exists because throughput on real storage is not proportional to how
    much you ask for — it is closer to a step. Below some device-specific
    request size every read costs a full round trip, and the device delivers a
    small read and a large one in nearly the same time; above it the block
    layer splits the request into several commands and issues them together,
    and throughput jumps. On the storage this default was measured against the
    step sits at 512 KiB: reads at or below it ran at 15–28 MB/s and reads from
    1 MiB up ran at 206–214 MB/s, an eight-fold difference from request size
    alone. Where that step falls depends on the controller, the bus, and any
    bridge in front of it, which is why this is a key and not a constant.

    A span smaller than `read_size` is widened outward to it and the wanted
    bytes taken from the middle — so neighbouring weights arrive with the one
    that was asked for, at no extra cost on a device that charges per request.
    A span larger than `read_size` is read as itself rather than being split.

    **The default widens, because widening was measured to win where it
    matters.** On a mixture-of-experts model read cold — the case this key exists
    for — 8 MiB gave **+36% decode tok/s** over not widening, and it made the
    result far steadier: three runs spanning 7.89–8.44 tok/s against 2.25–8.65
    without it. Large sequential reads hold the device in its fast regime;
    scattered small ones let it drop out, and that variance costs more than the
    wasted bytes. Warm, where nothing reaches the disk, the two are within noise.

    It does read more than it uses — an expert slice may be a few hundred KiB
    inside an 8 MiB window — so on storage that charges per byte rather than per
    request, lower it. Measure rather than assume, and **interleave the arms**:
    run sequentially, this same comparison reported the opposite result, because
    drives degrade measurably across a session and whichever arm goes second
    loses.

    Only the **explicit** read routes use it (`ORANGU_EXPERT_READ=pread` or
    `direct`, or the `direct` route the server picks itself for a model whose
    token's experts outgrow memory — see **Muse-Spark**). The default route is
    the memory mapping, where request size is the kernel's readahead to
    decide, so on most deployments this key changes nothing.

- `backend` — `auto` (the default), `cpu`, `vulkan`, `metal`, `dx12`,
  `cuda`, `opencl`,
  `rocm`, or `npu` (Rockchip RKNPU — a prefill accelerator; see **NPU**
  below, and read the measurements there first). `auto` tries the NPU, then
  every GPU backend compiled into this build, in order
  (Vulkan, CUDA, OpenCL, then ROCm if built with the `rocm` feature),
  falling back to the CPU backend silently if none is found. **On macOS the
  order starts with Metal**, which is the only GPU API Apple ships — Vulkan
  is still tried behind it, for a Mac running MoltenVK. **On Windows DX12
  is tried behind Vulkan**, ahead of CUDA and OpenCL. Naming a
  backend explicitly fails to start instead of falling back, for when GPU
  inference was asked for specifically. See **GPU backend** below.
  Under `auto`, when that is one GPU, **where a token is decoded is then
  measured**: the model is also built on the CPU backend (a view of the
  same mapped weights) and a few one-token decode steps are timed on each;
  decode moves to the cores only when they are at least 1.1× faster, and
  the device's copy is released. The `[adapt] decode:` line says what was
  measured, with the cores timed in their best worker pool. On the CIX
  P1 the eight big cores now out-decode the Mali (`gemma-4-E2B`: ~46 against
  ~64 ms a step, and faster at every depth to 4096), so decode moves to them;
  `backend = vulkan` keeps the GPU. `ORANGU_DECODE_PROBE=0` skips it and keeps the
  device. A device win is remembered for the same device, driver, model
  file (by its content) and build (`~/.orangu/server/tuning/probes.json`, for a week), so a
  restart skips the measurement; the `[adapt] decode:` line says so.
  When decode leaves a GPU idle, **the output head may be shared with it**
  (gemma): a fresh backend on the GPU takes a share of the head's rows, and
  each token's head runs on the cores and on the GPU at once, where the two
  together read memory faster than the cores alone. The share is measured on
  the head. The split is kept only if whole decode steps get ≥ 1.05× faster,
  and the `[adapt] output head:` line says which. On the CIX P1 it is not
  kept: the Mali's clock governor holds it at 72 MHz at decode's duty cycle,
  and the split made a step twice as slow. The check costs ~1.1 s at
  start-up. `ORANGU_HEAD_SPLIT=0` skips it.
- `device` — _which card_, when `backend` finds more than one: `auto` (the
  default — every device on the machine, best first, one of which runs the
  model), an index as printed at startup, or any part of the device's name.
  Naming one makes it exclusive. See **Choosing a device** below.
  `--device` on the command line overrides this, and `ORANGU_DEVICE`
  overrides the config file, for one run.
- `device_split` — whether one model's layers are spread across those
  devices: `off` (the default), `auto`, `all`, `cpu`, or explicit
  proportions like `3,1`. A split buys capacity at a real cost in speed —
  see **Splitting a model across devices** below. `--device-split` and
  `ORANGU_DEVICE_SPLIT` override it for one run.
- `prefill_backend` — `auto` (the default: when the model loads, a
  64-token prompt through its first two layers — one 64-token GEMM at the
  FFN gate's shape for the architectures other than Gemma's — is timed on
  each backend, the faster one takes the prompts, and the log says which
  and by how much — every machine decides for itself), `device` (a prompt runs
  where decode runs) or `cpu` (multi-token passes run on the CPU backend
  while single-token decode stays on the selected device). It matters on
  a board whose device does a prompt's GEMMs slower than its cores do and
  whose memory the two share: on the CIX P1's Mali `gemma-4-E2B` prefills
  at 19–26 tok/s on the device and 110–145 on the cores, and the 27B
  ternary model at 1.6 against 10, with decode unchanged on the device;
  on a discrete card the probe keeps the prompts on the card. Honoured by
  the dense Gemma family (not its MoE or embedding models) and the Qwen
  3.5-family trunk (`qwen35`, `qwen35moe`, `qwen3next`, `qwen4exp`);
  other architectures prefill where they decode.
  `ORANGU_HYBRID_PREFILL_CPU=1` is `cpu` from the environment. When the
  prompts land on the CPU, an NPU's feed-forward blocks are timed against
  the CPU's own GEMMs too, per token at the width each side really runs,
  and left out unless the NPU wins by a quarter (see `ORANGU_NPU_FFN`).
- `prompt_weights` — `auto` (the default), `copy` or `file`: how the
  weights a prompt multiplies on the CPU are held. `auto` builds copies
  laid out for the cores' matrix instructions, each kind on its own
  measurement: per-row `int8` copies of the K-quant projections (a byte a
  weight, one scale per row, for the 8 × 8 `smmla` tile), and `bf16`
  copies of the matrices the file stores unquantized (`F32`/`F16`/`BF16`,
  for the 8 × 8 `bfmmla` tile — not `int8`, which would quantize weights
  the file keeps exact). A kind is built when prompts run on the CPU, the
  CPU has its instruction, all copies take at most half the memory
  available after load, and the kind's widest matrix measures at least
  10% faster through a copy at load; decode keeps the file's weights. On
  the CIX P1 with `gemma-4-E2B`: 1.86 GB of `int8` copies, the projections
  1.6–1.9× faster within about 1% (relative RMS) of the file's product,
  and 0.08 GB of `bf16` copies of the per-layer-embedding matrices,
  2.4–3.7× faster within 0.15%; all built in 0.9 s. `copy` builds them
  wherever the CPU has the instruction, unmeasured; `file` never does.
  `ORANGU_PROMPT_WEIGHTS` overrides it for one run. In a `[workers]` tree the
  top-level node decides, and each node builds the copies of its own layers
  only, once a plan gives it some.
- `prefix_warmup` — `on` (the default) or `off`: remember, per model, the
  prompt prefixes requests reuse from the cache (at least 256 tokens, the
  four most reused, as token ids in
  `~/.orangu/server/<fingerprint>/warm-prefixes.json`), and after a restart
  prefill them again in the background while the listener already takes
  requests — so a client's fixed opening (the `orangu` system prompt and
  tools, ~1900 tokens) is cached before its first request. A request that
  arrives during the warm-up waits for it, never longer than its own cold
  prefill would have taken. `ORANGU_PREFIX_WARMUP` overrides it.
- `fetch_private` — `off` (the default) or `on`: whether the URLs the server
  fetches for a request — a picture or a document named by URL, a
  `web_fetch` call — may reach loopback, private, link-local and other
  reserved addresses. Off, a name is resolved and only its public addresses
  are used, a literal address must be public, and each redirect is checked
  the same way, so a client with the API key cannot reach this machine or
  the network behind it through the server. MCP servers and the search
  backend are configured addresses and are not checked.

Every choice the server makes about the machine it is on — where prompts
run, the core classes, the attention kernel, the prompt weights, the NPU
— is logged as one `[adapt]` line with what it measured, and listed under
`adapt` in `GET /props`:

```text
orangu-server: [adapt] prompts: on the cpu — a 64-token 1536x6144 GEMM takes 14.2 ms on the device, 3.2 ms on the cpu
orangu-server: [adapt] cores: 12 worker threads — 8 × Cortex-A720 (2.2–2.6 GHz, capacity 866–1024) + 4 × Cortex-A520 (1.8 GHz, capacity 279)
orangu-server: [adapt] prompt attention: int8 scores, bf16 values (smmla + bfmmla) — the cores have i8mm and bf16
orangu-server: [adapt] prompt weights (K-quant): int8 copies of 245 matrices (1.86 GB; all copies built in 0.9 s) — a 256-token 12288x1536 GEMM takes 7.2 ms through an int8 copy, 12.5 ms on the file's weights; 1.85 GB of 21.5 available
orangu-server: [adapt] prompt weights (float): bf16 copies of 71 matrices (0.08 GB; all copies built in 0.9 s) — a 256-token 1536x8960 GEMM takes 9.6 ms through a bf16 copy, 37.0 ms on the file's weights; 0.08 GB of 21.5 available
orangu-server: [adapt] npu: not used (ORANGU_NPU_FFN=1 uses it anyway) — a feed-forward block takes 13.8 ms for 128 tokens on the NPU (0.108 ms a token), 24.3 ms for 384 on the cpu (0.063 ms a token); it must be 1.25× faster a token
```

- `threads` — how many worker threads every CPU path shares: the CPU
  matmul, the MoE expert loop, and the per-expert fan-out. Unset (the
  default) means one per logical core for loading, and a request that
  decodes on the cores runs inside a worker pool chosen by measurement —
  every core, or on a machine with big and little cores the big ones —
  reported as an `[adapt] cpu pool (decode)` line (`ORANGU_CPU_POOLS=0`
  runs it on the one pool). Setting it pins that one pool size. `--threads` and `ORANGU_THREADS`
  override it for one run.
- `role` — `all` (the default), `code`, `review`, `explorer`,
  `embedding`, `image`, `video` or `audio`. See **Roles** below. Resolved in this order: an
  explicit CLI flag (`--all`/`--code`/`--review`/`--explorer`/`--embedding`/
  `--image`/`--video`) wins everywhere and skips the prompt entirely; failing that,
  `--daemon` takes this key directly, having no terminal to prompt on; and
  an attached run with no flag uses it to **pre-select the interactive
  `role` prompt** — ghosted on the empty line, TAB-completing over the
  five names a language model can take, and overridable by typing another.
  That prompt only appears when no model was given on the CLI either; an
  attached run that names a model and no role flag is `all`, as before.
  `image` is the exception to all of that: it is the role of a `qwen_image`
  model, which comes up in it whatever this key says is missing, and
  which refuses any _other_ value here (under `--daemon`) or on the CLI —
  see **Image generation** below. `video` is the same for an `ltxv` model —
  see **Video generation** — and `audio` for a `qwen3tts` model — see
  **Speech generation**.
- `log_type` / `log_path` — where the server's output goes. `console` (the
  default) is exactly what it has always printed: the startup banner, a
  progress line rewritten once a second while a request runs, each request's
  completion line (`orangu-server: [slot 0] prompt 41 tokens in 0.31s ...`),
  and every note or warning along the way. `file` appends all of that to
  `log_path` instead — each line stamped with a time and a level, `INFO` for
  what the console puts on stdout and `WARN`/`ERROR` for what it puts on
  stderr — except the once-a-second progress, which a file has no use for: a
  file gets each request's completed line and nothing in between. `log_path`
  defaults to `orangu-server.log` in the directory the server was started
  from, so `log_type = file` alone is enough; a leading `~` is expanded, a
  directory that isn't there yet is created, and a file that already exists
  is appended to. It is opened before `--daemon` detaches, so an unwritable
  path is a startup error on the terminal. This is the setting a **`--daemon`**
  run wants: detached, its stdout is `/dev/null`, so with the console as its
  log a daemon logs nothing at all. Fatal `error:` lines the process exits on
  stay on stderr — they are for the terminal that started it — and a
  subcommand's own output (`list`, `show`, ...) is not logging and is
  unaffected. `INFO` lines are what the console prints on stdout, `WARN` and
  `ERROR` what it prints on stderr. Rotate the file with whatever the machine
  already rotates logs with; the keys are read once at startup, so a
  rotated-away file is picked up again on the next start. A coordinator logging to a file hands the same file to every
  `orangu-server` it starts (see the Coordinator chapter), and the two append
  to it line by line.

    ```text
    2026-09-16 23:36:41 INFO  Model      unsloth/gemma-4-E2B-it-GGUF:Q4_K_M (gemma4 arch, Vulkan, 30 layers, 32768 ctx)
    2026-09-16 23:36:41 INFO  Mode       all
    2026-09-16 23:36:41 INFO  API        http://0.0.0.0:8100
    2026-09-16 23:37:02 INFO  orangu-server: [slot 0] prompt 41 tokens in 0.31s (132.26 tok/s), generated 64 tokens in 3.10s (20.65 tok/s)
    2026-09-16 23:52:00 INFO  shutting down
    ```

### Every key, in one place

The prose above explains the ones with real trade-offs; this is the reference.
Every key is optional except `models`, and an unset key takes the default
shown.

| `[orangu-server]`       | default                                    | what it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| :---------------------- | :----------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `models`                | _required_                                 | base directory model specs resolve against                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `model`                 | —                                          | model to serve when none is given on the command line (required for `--daemon`)                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `host`                  | `all`                                      | bind address; `all` (or `*`) means every interface, a literal address narrows it                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `port`                  | `8100`                                     | HTTP API port                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `role`                  | `all`                                      | `all`, `code`, `review`, `explorer`, `embedding`, `image`, `video`, `audio`; read under `--daemon`, an image model is always `image`, a video model always `video`, a speech model always `audio`                                                                                                                                                                                                                                                                                                    |
| `slots`                 | `4`; `1` review/image/video/audio, `8` embedding | concurrent requests, each with its own KV cache                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `context_shift`         | `no`                                       | drop the oldest tokens when a conversation outgrows the window, instead of refusing or stopping |
| `context_keep`          | `0`                                        | first tokens a context shift always keeps; at least the first token, at most half the window |
| `context_shift_drop`    | `0.5`                                      | share of the tokens after those that one step of a context shift drops, above `0`, up to `1` |
| `context_shift_keep_rows` | `no`                                     | during a reply, move the rows a context shift keeps instead of reading their tokens again; inexact, experimental |
| `context_compaction`    | `off`                                      | summarize a chat conversation's oldest messages when it outgrows the window, for requests that do not set `context_compaction` themselves |
| `queue_limit`           | `16`                                       | requests allowed to wait for a slot before `503`; `0` is unbounded                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `context`               | —                                          | tokens one request must fit on the device; when the card cannot hold that much KV cache beside the weights, the largest context tier below it that fits is served instead, with every layer on the card, and `/props` reports it under `context_tier`                                                                                                                                                                                                                                                |
| `api_key`               | —                                          | bearer token every request must carry; unset leaves the server open                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `tls_cert` / `tls_key`  | —                                          | PEM paths for serving HTTPS; both or neither                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `reasoning_effort`      | — (the template decides)                   | how hard a reasoning model is asked to think, in its own template's words; see **Roles** below                                                                                                                                                                                                                                                                                                                                                                                                       |
| `prefix_warmup`         | `yes`                                      | prefill the prompt prefixes requests reused again in the background after a restart; `ORANGU_PREFIX_WARMUP` overrides it                                                                                                                                                                                                                                                                                                                                                                             |
| `fetch_private`         | `no`                                       | let the URLs a request makes the server fetch (pictures, documents, `web_fetch`) reach private and local addresses |
| `draft_model`           | —                                          | a second, smaller model whose guesses the served model verifies                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `draft_tokens`          | `4`                                        | tokens the draft proposes per verification                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `speech`                | —                                          | a speech-to-text model loaded beside the served one, for `/v1/audio/transcriptions` (see _Speech recognition_)                                                                                                                                                                                                                                                                                                                                                                                       |
| `tts`                   | —                                          | a `qwen3tts` model loaded beside the served one, for `/v1/audio/speech`; `codec` and `voices` apply to it                                                                                                                                                                                                                                                                                                                                                                                            |
| `backend`               | `auto`                                     | `auto`, `cpu`, `vulkan`, `metal`, `dx12`, `cuda`, `opencl`, `rocm`, `npu`                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `device`                | `auto`                                     | which card: an index, part of a name, or `auto`                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `device_split`          | `off`                                      | spread one model across several devices: `off`, `auto`, `all`, or a ratio list such as `3,1`                                                                                                                                                                                                                                                                                                                                                                                                         |
| `threads`               | one per logical core                       | CPU worker threads                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `kv_cache`              | `f16`                                      | KV cache storage: `f16`, `q8_0`, or `f32` on a Vulkan-family device; on the CPU backend `q8_0` compacts it and the others leave it `f32`                                                                                                                                                                                                                                                                                                                                                             |
| `kv_cache_values`       | follows `kv_cache`                         | how KV values are stored, `f32`, `q8_0`, or `q4_0`; on a Vulkan-family device `q4_0` or the keys' format                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `read_size`             | `8192`                                     | widen an explicit read of a model file to this many **KiB** (8 MiB); `4` disables widening                                                                                                                                                                                                                                                                                                                                                                                                           |
| `prefill_backend`       | `auto`                                     | where prompt passes run: `auto` (whichever backend a prompt-shaped GEMM timed at load favours), `device`, or `cpu`                                                                                                                                                                                                                                                                                                                                                                                   |
| `prompt_weights`        | `auto`                                     | how the weights a prompt multiplies on the CPU are held: `auto` (copies for the cores' matrix instructions, kept when they measure at least 10% faster and fit in half the free memory), `copy` (unmeasured), or `file` (no copy). For a video model `auto` means `file`: its encoder reads one prompt a clip                                                                                                                                                                                        |
| `mlp_unroll`            | decided at startup                         | force the GPU's block-unroll decode kernels on or off; unset, each quantized type is checked against the CPU and dropped if wrong                                                                                                                                                                                                                                                                                                                                                                    |
| `npu_precompile`        | `yes`                                      | whether this model may use the NPU at all; `no` neither compiles nor loads blocks                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `npu_cache_gb`          | a quarter of memory, 1–16                  | GiB of compiled NPU blocks one model may use; `0` stops compiling but still loads cached blocks                                                                                                                                                                                                                                                                                                                                                                                                      |
| `text_encoder`          | largest found                              | the text encoder GGUF: `qwen2vl` for `qwen_image`, `qwen3vl` for `qwen_image_2_1`, `qwen3` (Qwen3-4B) for `flux2_klein`, `qwen35` (Qwen3.5-9B) for `moss_image`, `qwen3vl` (Qwen3-VL-32B-Instruct) for `minimax_h3_image`, LTX's Gemma 4 with its projection heads for `ltxv` (a GGUF, or the published `.safetensors`, converted once)                                                                                                                                                                                                                                                                                                      |
| `vae`                   | first found                                | the model's VAE (`.safetensors`): Qwen-Image's, Qwen-Image 2.1's own, FLUX.2's, MOSS-Image's, MiniMax-H3-Image's, or LTX's convolutional video VAE for `ltxv`                                                                                                                                                                                                                                                                                                                                                                                    |
| `vision`                | found beside the model or text encoder     | the vision projector (`mmproj-*.gguf`): a gemma-4 model reads chat pictures with it (see **Pictures in a chat**), a `qwen_image_2_1` model edits attached pictures with it; `none` reads no pictures, or draws over them |
| `vision_tokens`         | `280`                                      | the most prompt tokens one chat picture becomes, `70` to `1120`; a larger picture is read at a smaller size |
| `image_lora`            | `auto`                                     | the adapter applied to the picture transformer: `auto` the Lightning file under `models` (fetched with the model; a picture in 8 unguided steps), `none` the base model, or a `.safetensors` (or 4-step variant, rougher)                                                                                                                                                                                                                                                                            |
| `image_lora_merge`      | `yes`                                      | fold the adapter into the weights at startup (a few minutes once, then no cost per pass); `no` applies it in `f32` every pass                                                                                                                                                                                                                                                                                                                                                                        |
| `text_lora`             | `none`                                     | a `peft` LoRA merged into the chat model's weights at startup: `adapter_model.safetensors` or the directory holding it, absolute or under `models`; attention, delta-rule, feed-forward and expert projections and `lm_head`, cached under `models/orangu-merged/` |
| `image_weights`         | `auto`                                     | how a `qwen_image_2_1` transformer's linears are held: `auto` per-row `int8` on the 8 × 8 `int8` tile (`i8mm`, `dotprod` or `AVX2`) when the transformer runs on the CPU and total memory is at least three times the 7 GB copy, `int8` whenever it runs on the CPU, `file` the file's K-quants (no copy); a transformer on a GPU keeps the file's; ~1.4–1.9× a step                                                                                                                                 |
| `vae_precision`         | `int8`                                     | the VAE's convolutions as `Q6_K` on the `int8` kernel (3–4× faster decode), or `f32` as stored (exact); an `ltxv` model's video VAE follows it too                                                                                                                                                                                                                                                                                                                                                   |
| `image_cache`           | `easy`                                     | whether a step may reuse the last transformer pass rather than run one (EasyCache): `easy` (the default, threshold 0.08) or `easy:<threshold>` a step whose predicted change since the last pass stays under the threshold takes the last two passes' residual extrapolated to it, and `off` runs every step; at 0.08 about 2.4× a 40-step 1024² picture and 3.6× a 512² edit, the picture close to the uncached one but not identical; 0.05 is closer at 2×, 0.1 and above start to ghost lettering |
| `image_reference_size`  | `source`                                   | the area an edit reads its reference at: `source` the picture's area but never more than the attached picture's own (upsampling adds nothing but tokens), `output` the picture's area (diffusers reads 1024²), or `WIDTHxHEIGHT` a cap; a 256² picture edited at 1024² encodes in 6 s rather than 84 and steps in 50 s rather than 79                                                                                                                                                                |
| `image_size`            | `1024x1024`                                | a picture's size when the request does not say; any `WIDTHxHEIGHT` (see **Picture sizes** below)                                                                                                                                                                                                                                                                                                                                                                                                     |
| `image_steps`           | `50`; the adapter's under one              | denoising steps                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `image_cfg_scale`       | `4`; `1` under an adapter                  | classifier-free guidance; `1` turns it off                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `image_negative_prompt` | a space                                    | what a picture is pushed away from                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `image_strength`        | `0.6`                                      | how much of the schedule an attached picture goes through                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `image_seed`            | unset (a new seed per picture)             | the seed a picture is drawn from when the request does not say; the same seed, with the same build, model, steps, guidance and size, draws the same picture                                                                                                                                                                                                                                                                                                                                          |
| `image_format`          | `png`                                      | the format a picture comes back in: `png`, `jpeg`, `gif`, `webp` or `svg`                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `audio_vae`             | first found                                | LTX's audio VAE and vocoder (`.safetensors`) an `ltxv` model voices its clips with; `none` makes every clip silent                                                                                                                                                                                                                                                                                                                                                                                   |
| `upscaler`              | first found                                | LTX's ×2 latent upscaler (`.safetensors`) the two-stage recipe refines with; `none` draws every clip in one stage at its full size                                                                                                                                                                                                                                                                                                                                                                   |
| `video_size`            | `768x448`                                  | a clip's size when the request does not say; multiples of 32, 64 in two stages                                                                                                                                                                                                                                                                                                                                                                                                                       |
| `video_seconds`         | `5` (121 frames)                           | a clip's length; snapped to 8k + 1 frames. Or `video_frames`, not both                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `video_frames`          | `121`                                      | a clip's length in frames; snapped to 8k + 1                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| `video_fps`             | `24`                                       | frames per second, 1 to 60                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `video_audio`           | `yes`                                      | put the sound in the file, when the audio VAE is there                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `video_two_stage`       | `yes`                                      | the distilled two-stage recipe (half size, upscale, refine), when the upscaler is there                                                                                                                                                                                                                                                                                                                                                                                                              |
| `video_quality`         | `80`                                       | the AV1 encoder's quantizer: `0` (best) to `255` (smallest file)                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `codec`                 | largest found                              | the speech codec GGUF (`qwen3tts_tokenizer`) a `qwen3tts` model decodes its frames with; absolute or relative to `models`                                                                                                                                                                                                                                                                                                                                                                            |
| `voices`                | every pack found                           | a voice pack file (`qwen3tts.voicepack`) or a directory of them; unset takes every pack under `models` made for the model's width                                                                                                                                                                                                                                                                                                                                                                    |
| `audio_voice`           | the first voice loaded                     | the voice a speech request gets when it names none                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `audio_language`        | `auto`                                     | `auto` or a language the model names: `chinese`, `english`, `french`, `german`, `italian`, `japanese`, `korean`, `portuguese`, `russian`, `spanish` (or their ISO codes)                                                                                                                                                                                                                                                                                                                             |
| `audio_format`          | `wav`                                      | the format speech comes back in: `wav`, `flac` or `pcm` (16-bit mono at 24 kHz)                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `audio_temperature`     | `0.9`                                      | codebook 0's sampling temperature, `0` (greedy) to `2`                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `audio_top_k`           | `50`                                       | codebook 0's top-k, `1` or more                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `audio_repetition_penalty` | `1.05`                                     | codebook 0's repetition penalty, `1` to `2`                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| `audio_max_seconds`     | `120`                                      | the longest clip of speech, above `0` and at most `600`                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| `log_type`              | `console`                                  | where the server's output goes: `console`, or `file` to append it — stamped, and without the once-a-second progress line — to `log_path`; what a `--daemon` needs, since detached it otherwise logs nothing                                                                                                                                                                                                                                                                                          |
| `log_path`              | `orangu-server.log` in the start directory | the file `log_type = file` writes to; `~` is expanded, a missing directory created                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `web`                   | `0`                                        | the pre-section spelling of `[web].port`, still honored when the file has no `[web]` section and ignored when it does                                                                                                                                                                                                                                                                                                                                                                                |

| `[web]`         | default                        | what it does                                      |
| :-------------- | :----------------------------- | :------------------------------------------------ |
| `port`          | `8200`                         | web console port; `0` disables it                 |
| `host`          | follows `[orangu-server].host` | bind address for the console alone                |
| `reexec`        | `yes`                          | let the console switch the served model           |
| `delete`        | `yes`                          | let the console delete models from disk           |
| `download`      | `yes`                          | let the console download models from Hugging Face |
| `password`      | `[orangu-server].api_key`      | password the console asks for                     |
| `allow_open`    | `no`                           | serve other machines without a password           |
| `allowed_hosts` | none                           | further names the console answers to              |

| `[keycloak]`    | default                    | what it does                                                |
| :-------------- | :------------------------- | :---------------------------------------------------------- |
| `url`           | _required_                 | Keycloak's address                                          |
| `realm`         | _required_                 | the realm people sign in to                                 |
| `client_id`     | _required_                 | the console's client in that realm                          |
| `client_secret` | none                       | its secret; none for a public client                        |
| `role`          | none, so the whole realm   | role it takes to sign in                                    |
| `admin_role`    | none, so nobody            | role it takes to manage models and change server settings   |
| `console_url`   | the address asked for      | the console's address as browsers see it, behind a proxy    |

| `[prometheus]`  | default                        | what it does                                                                                 |
| :-------------- | :----------------------------- | :------------------------------------------------------------------------------------------- |
| `port`          | `8300`                         | dedicated, **unauthenticated** Prometheus `/metrics` port; the section's absence disables it |
| `host`          | follows `[orangu-server].host` | bind address for the metrics listener alone                                                  |
| `allow_open`    | `no`                           | serve the metrics to other machines                                                          |
| `allowed_hosts` | none                           | further names the metrics listener answers to                                                |

| `[workers]`           | default                        | what it does                                                                                         |
| :-------------------- | :----------------------------- | :--------------------------------------------------------------------------------------------------- |
| `host`                | follows `[orangu-server].host` | address this server binds for its parent                                                             |
| `port`                | `8400`                         | port this server binds for its parent                                                                |
| `name`                | none                           | the channel this node is found on and finds other nodes on; the same on every node                   |
| `network`             | this machine's networks        | optional: IPv4 networks to scan, `address/prefix`, comma-separated, none wider than /16              |
| `scan`                | `600`                          | seconds between scans of the networks for the nodes of the channel                                   |
| `release`             | `300`                          | seconds a node keeps the workers it claimed with no request running                                  |
| `secret`              | none                           | shared secret parent and worker prove to each other                                                  |
| `activations`         | `f16`                          | hidden-state encoding between nodes: `f32`, `f16` or `q8_0`                                          |
| `timeout`             | `60`                           | seconds one decode step may take on a worker's subtree; a prompt's forward gets four times this or more |
| `connect_timeout`     | `10`                           | seconds reaching a worker may take                                                                   |
| `local_layers`        | `auto`                         | layers this node runs itself; `0` = pure coordinator                                                 |
| `download`            | `full`                         | `range` fetches only the layers a parent assigns; such a node only works for others                  |
| `shares`              | `decode`                       | what layers are divided by: measured `decode` or `prompt` speed, or `memory` alone                   |
| `head`                | `auto`                         | which node applies the output head while a tree decodes: `auto`, `top`, or `last`                    |
| `tls_cert`, `tls_key` | none                           | certificate and key the worker listener serves TLS with                                              |
| `tls_ca`              | `tls_cert`                     | certificates trusted when dialing workers, which is then over TLS                                    |

Every section that is none of the above — not `[orangu-server]`, `[web]`,
`[keycloak]`, `[prometheus]`, or `[workers]` — and no data source
(`[virtual:<kind>:<name>]`) is read as an **MCP server**, named after
the section. These are an inventory for the web console's **Settings › MCP**
pane, which lists them and edits them — **Add**, and each row's **Edit** and
**Delete**, each through a small form with its own **OK** and **Cancel**; the
dialog's **Save** then writes the list to this file, one section at a time
and nothing else touched (comments and spacing included), and says in a
pop-up where it wrote and that a restart is what reads it. The server
connects to one only when an `mcp` data source names it (see the *Virtual
models* chapter); any other entry changes nothing about inference. A section
with no `endpoint` is rejected at startup, which is also what a misspelled
section name looks like. So are two MCP servers with the same name or the same
`endpoint`. The pane refuses the same things before writing. A name is the section header, so a renamed server is
a deleted one and an added one.

| `[<mcp-name>]`  | default    | what it does                                                        |
| :-------------- | :--------- | :------------------------------------------------------------------ |
| `endpoint`      | _required_ | URL of the MCP service, as shown in the console                     |
| `enabled`       | `yes`      | whether the console reports it as enabled                           |
| `approval_mode` | `writes`   | approval policy recorded for it: `auto`, `prompt`, `writes`, `deny` |

Environment variables override the file where one exists: `ORANGU_API_KEY` for
`api_key`, `ORANGU_WEB_PASSWORD` for `[web].password`, `ORANGU_KEYCLOAK_SECRET` for
`[keycloak].client_secret` and `ORANGU_KV_CACHE` for
`kv_cache`. They exist so a secret or a
sweep does not have to be written into a file — see the tuning-variable table
in the _Inference server internals_ chapter for the rest.

### Monitoring: `/metrics` and `/ready`

`/metrics` is Prometheus text — slot and queue gauges, four latency
histograms, and counters for requests by outcome and for prompt, cached and
generated tokens. `/ready` is the readiness probe a load balancer wants, and
is a different question from `/health`'s liveness. Both are documented, metric
by metric, in the _HTTP endpoints_ chapter.

**A dedicated metrics port.** A `[prometheus]` section — presence alone,
same as `[web]` — binds a second listener that serves the identical
Prometheus text on its own port: nothing new to scrape, just a second place
to reach it from:

```ini
[prometheus]
port = 8300
```

No `[prometheus]` section (default), and worth being deliberate about adding
one: this listener carries **no `api_key` check**, even when one is
configured for everything else — the point is a scrape target that doesn't
need the bearer token. It serves this machine alone until `allow_open = yes`
lets others read it, which belongs only where that is actually fine: behind a
firewall, or on an interface a scraper alone can reach. Its `host` defaults to `[orangu-server].host` (and follows
`--host`); set `[prometheus].host` to bind it elsewhere, as `[web].host`
does. `--metrics` overrides the config file's port for one run, the same way
`--port`/`--web` do.

### Damaged and hostile model files

A model file comes from outside, and the server treats what it holds that way. A
damaged GGUF is refused with an error at `list`, `show` or startup: a tensor with
more than 16 dimensions, arrays nested more than 16 deep, a `general.alignment`
that is not a power of two up to 1 GiB, or a string or array running past the end
of the file.

A chat template is limited too. One over 256 KiB is refused, and one render may
run 100 million instructions, which stops a template that never finishes in about
ten seconds. A request that hits either limit gets an error. The limit is far past
a real conversation: the costliest template in use, `gemma-4`'s, takes around 30
million for 5000 messages.

### Context shift

Without this setting, a prompt longer than the context window is refused, and a
reply that fills the window ends there with `finish_reason: "length"`. With
`context_shift = yes`, the server drops the conversation's oldest tokens and
carries on instead:

```ini
[orangu-server]
context_shift = yes
context_keep = 256
context_shift_drop = 0.5
context_shift_keep_rows = no
```

The window is the model's context length, or the device's room for one request
where that is less. The first `context_keep` tokens always stay, because that is
where a system prompt is. Set it to cover yours: the default keeps only the first
token, so a long conversation otherwise loses its instructions. `/completion` and
`/infill` can set their own `n_keep` per request.

**What is dropped is gone.** The model can no longer see those tokens, so it can
lose track of what it was told earlier. A cut also falls wherever the count
lands, usually in the middle of a message, not between turns. That is why this is
off by default, and why a client that can summarize its own history, as `orangu`
does, gets better results by doing that first. With this on, a too-long prompt is
no longer refused, so a client that shortens a prompt in response to that refusal
never sees one: its whole prompt is cut here instead. `/auto_review` is one, and
loses the start of a too-long review rather than a file's surrounding context.

**During a reply**, when the window fills, the server drops one step and reads
what stays again before writing the next token. The reply pauses for that read,
and otherwise continues as if nothing happened: stop strings, `logprobs`, a
required tool call's name and a JSON constraint all carry on from where they
were. Speculation carries on too: a verify never picks a token past the window,
so nothing it picked is left for the shift to take back. A sampled reply draws
each token by its place in the whole conversation, the dropped tokens counted,
so the positions the window counts again after a shift draw afresh. `max_tokens` still ends the reply. The read covers every family, recurrent
and hybrid models too, because the state is computed from the kept tokens rather
than patched, so the tokens after a shift are the ones a fresh request for that
shorter conversation produces. A model whose layers other nodes hold (see
**The `[workers]` section**) does not shift during a reply, and ends it at the
window as usual.

**`context_shift_keep_rows = yes`** makes that pause short, and is experimental.
The server moves the rows of the tokens that stay to their new positions and
reads one token, instead of reading them all again. The price is exactness: a
moved row was computed while the dropped tokens could still be seen, so some of
what they said lives on in it, and the reply can differ from the one a fresh
read gives. The rows serve the rest of that reply only. No other request gets
them, and the conversation's next turn reads its shortened prompt afresh. It
applies to models that run in the `llama` family's implementation and hold their
whole cache on one node; every other model reads again as described above.

**Across turns, reuse is automatic.** Steps have a fixed size, so where the cuts
fall depends only on the window and on how long the conversation is. When a
client sends the whole conversation again next turn, the same cut is made, the
trimmed prompt begins with what the previous turn left in the cache, and only the
new tokens are read. There is nothing to turn on. The exception is a turn that
adds enough to pass the next step: it cuts again, and everything after that cut
is read afresh. A larger `context_shift_drop` makes those turns rarer and each of
them drop more.

Reuse only ever takes rows computed from exactly the same tokens in the same
order. A client that shortens its own history produces a different sequence, and
the part after its change is read afresh. Rows after a dropped stretch were
computed while the model could see that stretch, so splicing them onto a shorter
conversation would give answers that differ from a fresh read. The server does
not do it for a prompt, and inside a reply only with `context_shift_keep_rows`.

A reply reports what was dropped, as `context_dropped_tokens` in `usage` and
`timings`, and the log has a line for each shift. `prompt_tokens` counts what was
left of the prompt after the cut, and the two together are what the client sent.

### Context compaction

A client of `/v1/chat/completions` or `/v1/messages` sends its whole
conversation on every turn. When that conversation outgrows the context window
it is refused with a `400`, and a client that cannot shorten its own history has
to start over. With compaction, the server shortens it instead: the model
summarizes the oldest messages, the summary is added to the system message, and
the turn runs on the summary and the last exchanges, which stay word for word.

A request asks for it with `context_compaction`:

```json
{"messages": [...], "context_compaction": "auto"}
```

`"auto"` (or `true`) compacts when needed and `"off"` (or `false`) never does.
A request that leaves the field out follows the server's setting, which is off
unless the configuration turns it on:

```ini
[orangu-server]
context_compaction = on
```

**When it happens.** The conversation is compacted when its prompt leaves the
answer less room than `max_tokens` asks for, up to a quarter of the window. The
window is the model's context length, or the device's room for one request where
that is less. The verbatim tail starts at a user turn and takes up to a quarter
of the window. Everything before it is summarized, without its pictures, in as
few requests as fit, and a single message too long to summarize is replaced by
a note that it was there. When nothing older than the last user turn is left to
summarize and the prompt still does not fit, the request is refused as it would
be without compaction.

**Across turns, the summary is reused.** The server remembers each summary under
the exact messages it replaces (the leading system messages and the
conversation up to that point). The client goes on sending its whole history;
the next turn finds the same summary and renders the same shortened prompt, so
that prompt is served from the cache and only the new messages are read. A new
summary is written only when the shortened conversation outgrows the window in
turn. The server keeps the most recently used 256 summaries in memory; after a
restart, a conversation is summarized once more.

**What a summary loses.** A summary keeps what the model judges is still needed
(requests, facts, names, numbers, decisions, code and file names, open
questions), but it is the model's own wording, and details it leaves out are
gone for the rest of the conversation. Writing it is a generation, which takes
time when it happens. Clients that manage their own history, as `orangu` does,
do not need this. Where both are on, compaction applies first, and a context
shift (see **Context shift**) handles only what still does not fit.

The log has a line for each summary written.

### Your own fine-tune: `text_lora`

A LoRA is a small set of extra weights, trained on top of a base model,
that changes how it writes: your codebase's style, a house format for
answers, a domain's vocabulary. `text_lora` takes one trained with
Hugging Face `peft` and merges it into the chat model's weights at
startup, so the server answers as the fine-tuned model at the base
model's speed.

```ini
[orangu-server]
model = Qwen/Qwen3-1.7B-GGUF:Q8_0
text_lora = adapters/my-codebase
```

The value is the directory `peft` saved (`model.save_pretrained(...)`
writes `adapter_model.safetensors` and `adapter_config.json` there), or
the `.safetensors` file itself, absolute or relative to `models`. The
adapter must have been trained on the **same base model** the GGUF was
converted from; one trained on another model fails at startup on a shape
mismatch or a missing tensor. `text_lora = none`, or no key, runs the base
model.

At startup the adapter is read, matched to the model's tensors and merged:

```
[text] LoRA …/adapters/my-codebase/adapter_model.safetensors (196 linears, merged in …s)
```

Each adapted linear is dequantized, the adapter's product added, and
encoded again in the weight's own type (`Q4_K` stays `Q4_K`). The merged
tensors are written under `<models>/orangu-merged/`, keyed by both files'
path, size and modification time, so the next start maps them instead of
merging again:

```
[text] LoRA …/adapters/my-codebase/adapter_model.safetensors (196 linears, merge read from cache in …s)
```

Changing either file, or replacing it with a new download, invalidates
the entry. Delete `orangu-merged/` to reclaim the space; it is rebuilt on
the next start. The first merge holds the merged weights in memory until
they are written, so it needs about as much free memory as the adapted
tensors take in the file. Merging rounds the weights a second time: the
answers are the fine-tune's, within the quantization's precision, not a
bit-exact copy of the `peft` model.

What is adapted: the attention projections (`q_proj`, `k_proj`, `v_proj`,
`o_proj`), the feed-forward ones (`gate_proj`, `up_proj`, `down_proj`) and
`lm_head` — the `target_modules` a `peft` run usually names. On `qwen35`,
`qwen35moe` and `qwen4exp` also the delta rule's `linear_attn.in_proj_qkv`,
`in_proj_z` and `out_proj`, the shared expert's projections
(`mlp.shared_expert.gate_proj` and the rest), and routed experts one at a time
(`mlp.experts.<n>.gate_proj`, `up_proj`, `down_proj`), each merged into its
slice of the file's stacked expert tensor. An adapter with routed experts is
merged at every start, not read from `orangu-merged/`. `orangu-gguf` writes
adapters of this kind (see its `lora`). The scale is
`lora_alpha / r` from `adapter_config.json` (`lora_alpha / √r` with
`use_rslora`). Anything that cannot be merged exactly is refused at
startup with the reason, rather than half-applied:

- embedding adapters (`embed_tokens` in `target_modules`), DoRA
  (`use_dora`) and `modules_to_save`;
- per-module ranks or alphas (`rank_pattern`, `alpha_pattern`);
- a linear the GGUF fuses with others, such as Phi-3's single `qkv_proj`;
- `lm_head` on a model whose output layer shares the embedding table;
- weights in a type orangu has no encoder for.

The adapter applies to the served chat model only: not to a
`draft_model`, and not on `[workers]` nodes, which load their layers
themselves. One adapter is served at a time; switching is a restart.

### Speculative decoding (`draft_model`)

A small model guesses the next few tokens; the served model checks all of them
in one forward and keeps the longest prefix it would have produced itself.
Wrong guesses are discarded, so **the answer is exactly the answer you would
have got without it** — only the time taken changes.

```ini
[orangu-server]
draft_model = unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
draft_tokens = 4
```

`draft_model` takes the same kind of spec as `model` — a path, an `NR`/`MODEL`
label, or a Hugging Face repo. `draft_tokens` is how many tokens it proposes
per verification; `ORANGU_SPEC_DRAFT` overrides it for one run.

**Requirements, both checked at startup rather than discovered later.** The
pair must share a vocabulary — speculation compares token _ids_, so two models
that disagree about what an id means produce wrong or needlessly slow output
with nothing to see — and both must be an architecture with a multi-position
forward (the Llama family — `llama`, `qwen2`, `qwen3`, `qwen3moe`, `mistral`,
`granite`, `qwen2vl`, `qwen3vl` — and `gemma4`, `deepseek4`, `deepseek41`, `glm-dsa`, `mistral-large4`, `minimax-m3`,
`flint`, `muse-glimmer` today). Either
failure stops the server with a message naming what is wrong.

**Speculation runs for greedy, sampled and constrained requests alike.** A drafted token is
accepted only when it equals what the request's own sampler picks at that
position, and the sampler's random draw for a position depends on the seed and
the position alone — not on how many draws came before — so the verifier picks
at every drafted position what plain decoding would have picked from the same
logits. The verify computes those logits for several tokens in one pass. Its
`Q4_K` and `Q6_K` multi-token kernels give each token bit for bit what the
one-token kernels give it; the short-row `Q4_K` form, the prompt GEMM's tiles
and the other weight types sum in a different order. So the output is plain
decoding's up to that rounding: where two tokens score within rounding of each
other, a reply with a draft can take the other one. Under a `response_format` constraint the verifier picks
each position in order and the grammar advances once per pick, so at every
position it has seen exactly the tokens accepted before it; a drafted token the
grammar forbids differs from the pick and ends the accepted run. A hybrid model — `qwen35`, `qwen35moe`,
`qwen3next`, `qwen4exp`, `nemotron_h_moe`, `nemochonk`, `kimi3`, `inkling` and the other
linear-attention families — carries a state with no per-position history, and
a verify steps it through every drafted token. Such a model speculates
where it verifies on its device: a dense `qwen35` file on a Vulkan card runs
the whole draft through every layer at once with its state on the card,
and keeps the state behind each drafted token, so when part of a draft is
rejected the state behind the last accepted token is put back and nothing
runs again, so it decodes faster with speculation than without, on prose
and on a reply that echoes its context alike. `nemochonk` speculates with prompt
lookup too: its layers keep the state behind each drafted token wherever they
run. Elsewhere — a mixture-of-experts hybrid, the
other recurrent families, the CPU — the verify is the model's host prompt
path, which costs more than the decode steps the draft saves, so those
speculate only with `ORANGU_SPEC_RECURRENT=1`: the state is saved before
each verify (on the device, where it lives there), and when part of a draft
is rejected it goes back to that copy and the accepted tokens run again.
`ORANGU_SPEC_RECURRENT=0` turns it off everywhere. Either way the output is
what plain decoding emits, up to the same rounding. A draft
model that is itself hybrid is not used — its state cannot be cut back to an
accepted prefix — and prompt lookup drafts in its place. A hybrid model's own
multi-token-prediction head is used (`qwen4exp`, and a `qwen35` or
`qwen35moe` that is split across devices or on the CPU, see
`ORANGU_QWEN35_MTP`). Both speculate
with it by default. On a Vulkan card `qwen4exp` verifies each recurrent layer
over a draft's rows as one device submission, keeping the state behind every
row there, and its head drafts one token a verify unless `draft_tokens` or
`ORANGU_SPEC_DRAFT` says otherwise: each further row adds its own routed
experts on the host. The head's own cache is attention rows alone, and while
a verify runs on the host each recurrent layer keeps its state behind every
row, so a partly rejected draft returns to the last accepted row instead of
running the accepted tokens again. No drafter is built for a model split
across nodes of a tree.

**Whether it pays is a question about your hardware, not about the models.**
Measured here on a 4 GiB card with a target that does not fit on it
(`gemma-4-12B-it:Q4_K_M`, 1.43 tok/s unassisted):

| drafter                                 |    tok/s | accepted per verification |
| :-------------------------------------- | -------: | ------------------------: |
| none (`ORANGU_SPECULATIVE=0`)           |     1.43 |                         — |
| prompt lookup (the default)             | **3.01** |                      1.67 |
| `draft_model` (`gemma-4-E4B`), 4 tokens |     1.02 |                      2.15 |
| `draft_model` (`gemma-4-E4B`), 8 tokens |     0.67 |                      2.56 |

The draft model _predicts better_ than prompt-lookup and still loses, because
each of its guesses costs a forward pass through a second set of weights
competing for the same device memory the target already overflows. Prompt
lookup — which copies a continuation out of the context and calls no model at
all — wins outright here. A draft model is worth its cost when it is small
enough not to disturb the target's residency; when in doubt, measure both, and
read the acceptance line the server logs at the end of each request:

```text
orangu-server: [speculative/draft model] 43 drafted tokens accepted over 20 steps (2.15 extra tokens/forward)
```

A target that fits on its device has a fast decode step, and a verify pass
over five positions costs a few of them; there a draft pays only when it is
accepted deep — a reply that writes out a file it was given, with a rename,
accepts two to four extra tokens per verification — and a draft model rarely
pays at all.

**The pair shares the card.** The draft's weights, and a cache that follows
every context the served model holds, are charged against the device before
its KV pages are sized, so a pair that fills the card advertises a shorter
context than the served model alone — the `[kv] one request may hold up to`
line at startup says how much.

Prompt-lookup speculation needs no second model and is on unless
`ORANGU_SPECULATIVE=0`; each draft is verified only while verifying is the
faster way to the next tokens (`ORANGU_SPEC_ADAPTIVE`), and only as far
as its tokens are likely to be taken: where the earlier occurrences of the
context continue differently, the drafted token is a guess between them, and
a draft that starts with such guesses is a plain step instead. So it costs little
where nothing echoes and pays where a reply copies its context. A model whose
verify runs its layers on the host (a mixture of experts in the Llama family)
verifies only over rows the host holds: rows its device decode steps left on the
card are brought home first, and where they cannot be the step is a plain one. While
several requests share a batched decode step, a model that batches its
decode steps verifies a draft as extra rows of that step, so the other requests step with it and
pay only the time the verify adds; elsewhere the batch waits for a verify,
which must then beat the whole step. See the
_Inference server internals_ chapter. Setting `draft_model` takes precedence
over it.

### Multi-token-prediction heads

Some models ship a **draft head** of their own: one decoder block, trained
alongside the model, that predicts the token _after_ the one just produced.
It is either in the model's own file, as the block after its last layer — how
`orangu-gguf` writes one, see
[Multi-token prediction](#multi-token-prediction) — or in a file of its own:
`unsloth/Qwen3.8-Flash-Next-GGUF` carries several in an `MTP/` folder, and
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` one beside its model folders.

There is nothing to configure. A head in the model's file is found there, in
the first shard or any other. Otherwise `orangu-server download` fetches the
best head in the repository along with the weights, and the server attaches
whichever head it finds beside the model it is serving:

```text
orangu-server: multi-token-prediction head mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf attached (4 drafted tokens per verification)
```

A head in the model's own file is timed first. As the server starts, it
measures a decode step against drafting with the head and checking the
drafts, at several draft lengths, and uses the head at the fastest length if
that beats decoding without it. Where it does not — often a small model, or a
processor that gains little from checking several tokens at once — the server
says so and decodes without the head:

```text
orangu-server: multi-token-prediction head in the model's own file not used: decoding without it is faster on this machine
```

The answer is kept in the probe cache (`ORANGU_PROBE_CACHE`) under the model
file, the device and the build, so a later start takes it without timing the
head again. A NemoChonk head is timed the same way although it is a file of
its own, since that model's verify costs far more than a step; it also drafts
only while drafting pays, and ends a draft at the first token it is unsure of.
A start that finds the model still on storage does not time the
head, and decodes without it until a start with the model in memory has. Setting `draft_tokens` or `ORANGU_SPEC_DRAFT` attaches it at that
length without timing it. A model whose architecture has no head support here, or
whose passes do not export the state the head reads, is served as if the file
had none.

A head is not a second model. It reads the token just produced **and the
served model's own hidden state at the position before it**, which is what
lets one block stand in for a whole trunk — so it is smaller than any draft
model worth having, needs no vocabulary check (it predicts through the served
model's own output projection), and guesses far better, because it was trained
against these exact states. Verification is unchanged: every guess is checked
against what the served model would itself have said, so **the answer is the
answer you would have got without it**.

Two heads of each quantization are usually released. A `shared-` one carries
no token embedding and no output projection, borrowing the served model's —
around 1.3 GB smaller, and what the download picks. A self-contained one
carries its own copies and drafts identically.

`draft_tokens` sets how many tokens a head proposes per verification, the same
knob a `draft_model` uses; `ORANGU_SPEC_DRAFT` overrides it for one run. Left
unset, a model may prefer its own length for its head (`qwen4exp` drafts one).
A head drafts through the served model's output projection, its own copy
left unread: the two are the same projection, the served one is already on
the device, and a draft only proposes (`ORANGU_MTP_OWN_OUTPUT=1` uses the
head's own). A
configured `draft_model` takes precedence over the head, and the head takes
precedence over prompt lookup — all three guess at the same tokens, so running
more than one only turns the loser's misses into a second wasted verification.
`ORANGU_NO_MTP=1` turns the head off, which is how to measure what it is
worth.

Two limits are worth knowing, and none of them can affect what is emitted:

- A head sees only the prompt the server actually forwarded for this request.
  A prefix served out of the KV cache (a follow-up turn in the same
  conversation) never reaches it, because the hidden states it would pair
  those positions with were not recomputed. Those positions are held aside
  and kept out of the head's attention rather than filled with zeros — the
  head drafts a little less well on such a turn, and cannot draft anything
  wrong.
- Speculation of any kind trades spare capacity for latency, so it is worth
  most at one request at a time and can be a net loss under real concurrency,
  where there is no spare capacity to trade. If this server is busy, measure
  it against `ORANGU_NO_MTP=1` before assuming it helps.

**gemma-4 assistant heads** (`MTP/mtp-gemma-4-*.gguf`, beside the `gemma4`
models) are a different kind: a few narrow blocks with query projections
only, which attend over the served model's own keys and values instead of
keeping a cache, and draft every guess at the position the served model is
about to fill. orangu-server drives them, but **leaves them off** unless
`ORANGU_MTP_ASSISTANT=1`:

```text
orangu-server: multi-token-prediction head …/MTP/mtp-gemma-4-E2B-it-Q8_0.gguf not attached: the gemma-4 assistant head is off unless ORANGU_MTP_ASSISTANT=1: …
```

Each draft starts from the hidden state the served model's last verify
exported, so with the head on every step is a verify through the path that
exports it, and on a model that fits its device that verify costs more than
the steps the accepted guesses save. On replies it decodes slower than prompt
lookup, which the head would replace — on a model split across devices as
well as on one that fits; a reply that copies its context closely is where
it comes out ahead.

Naming a head file as the model serves the model it drafts for instead, the
same redirect a `dflash` sidecar gets: a head has one block and no trunk, so
there is nothing else the request could mean.

### DFlash drafts

A **DFlash** draft (`general.architecture = dflash`, such as
`Anbeeld/gemma4-12B-it-DFlash-GGUF` for `gemma-4-12b-it`) is a few decoder
blocks that draft a whole run of tokens in one pass. It reads the served
model's residual stream at the inputs of the layers its file names
(`dflash.target_layers`), and drafts through the served model's own token
embedding and output head. Name it as the `draft_model`:

```ini
[orangu-server]
draft_model = Anbeeld/gemma4-12B-it-DFlash-GGUF:Q4_K_M
draft_tokens = 2
```

```text
orangu-server: multi-token-prediction head gemma4-12B-it-DFlash-Q4_K_M.gguf attached (2 drafted tokens per verification)
```

It attaches the way a multi-token-prediction head does, not as a second model:

- **Context.** Every position the served model commits, prompt and reply,
  passes its tapped layer inputs through the draft's `fc` projection into
  the draft's own small cache.
- **Draft.** The token the served model is about to read, followed by mask
  tokens, goes through the draft's blocks in one pass, attending to that
  cache and to the whole block at once. The draft's guess at each mask is
  read off the served model's output head.
- **Copies.** Where the reply repeats its context, prompt lookup drafts the
  step instead, at its own width. Through a long copy the draft's cache
  catches up in one batch when the copy ends (`ORANGU_SPEC_COPY_CONTEXT` in
  the _Inference server internals_ chapter).

Every step is a verify, since the next draft starts from the layer inputs
this verify exports. That makes a short draft the one that pays: a draft of 2
on prose, where prompt lookup rarely finds anything to copy. Wider drafts
are accepted less often per token and verify more rows. The draft's blocks
run on the CPU.

Only a `gemma4` model exports the layer inputs. On any other architecture the
draft is not attached and the startup log says why. A file with the DFlash2
convolution and selector, or the DSpark Markov head, is refused, since those
heads are not run. `ORANGU_NO_MTP=1` turns the draft off for a run.

### Pictures in a chat

A gemma-4 model reads pictures through its vision tower, the
`mmproj-*.gguf` that `orangu-server download` fetches with it. At startup
the server looks for one in the model's directory, the directory above it
and the repository's other revisions, and takes the one whose projection is
the model's width; `vision = <path>` (absolute, or under `models`) names
one instead, and `vision = none` reads no pictures. It reports which:

```
orangu-server: vision …/mmproj-BF16.gguf (up to 280 tokens a picture)
```

A picture is read at its own proportions, each side a multiple of 48
pixels, as 70 to `vision_tokens` (default `280`, at most `1120`) prompt
tokens framed by the model's picture markers; a larger picture is read at a
smaller size. More tokens show the model more detail, and cost a longer
read through the tower and a longer prompt. The tower runs on the model's
own backend, one picture at a time, and logs each picture it reads:

```
orangu-server: [vision] a picture read as 192 tokens in 5.87s
```

A picture is read once: the server keeps the rows of recent pictures
(up to 512 MiB of them), and the same picture in the next turn is the same
prompt tokens, which the prompt cache reuses like repeated text. On 12B,
26B-A4B and 31B the sliding-window layers attend across a picture both
ways, as the model was trained to; E2B and E4B read it in order, as they
were. A prompt chunk never ends inside a picture.

Where pictures come from — the HTTP endpoints, Managed Agents and the web
console — is in the HTTP chapter's **Pictures** section. A picture sent to
a model that reads none is refused with a `400`.

### The `[web]` section

The built-in web console (see **Web UI** below) is configured in its own
section, and **having that section at all is what enables it**. A config
with no `[web]` binds no second listener; `-i`/`--init` asks
`Add web console` and then `host`, `port`, `reexec`, `delete`, `download`,
whether to sign in with Keycloak, `password` and `allowed_hosts`, or writes no section at all.

```ini
[web]
host = 127.0.0.1
port = 8200
reexec = yes
delete = yes
download = yes
password = correct horse battery staple
```

- `port` — where the console listens, bound alongside `[orangu-server].port`
  rather than instead of it. Defaults to `8200` when the section is present
  but says nothing, which is also what `-i`/`--init` offers.
- `host` — the address it binds, prompted for with the same interface
  completion and ghost suggestion `[orangu-server].host` gets, and defaulting
  to `127.0.0.1`, this machine only. **When the key is absent it falls back
  to `[orangu-server].host`**. Reaching the console from another machine also
  takes a password — see **Signing in** below.
- `password` — what the console asks for before it shows anything. Unset, it
  is `[orangu-server].api_key`, unless there is a `[keycloak]` section (see
  **Signing in with Keycloak** below); with none of these, the console asks for nothing and
  serves this machine alone. `ORANGU_WEB_PASSWORD` overrides the file.
- `allow_open` — serve other machines without a password (default `no`, same
  spellings as `reexec`). Anyone who can reach the port can then read every
  chat, and load, download and delete models; the log says so at startup and
  the console on every page.
- `allowed_hosts` — names, separated by commas, the console answers to besides
  its addresses and the machine's own name. A reverse proxy's public name goes
  here, and so does a name the local DNS gives the machine:
  `allowed_hosts = console.example.com, den.lan`. Names only, without
  `http://`, a port or wildcards.
- `reexec` — whether the console's model manager may load a different model
  (default `yes`; `no`/`true`/`false`/`on`/`off`/`1`/`0` are all accepted).
  On a `[workers]` node it is also whether the node may switch to its
  parent's model.
  Loading one restarts this process on it, so a deployment that needs the
  server it started to stay the server it started — behind a supervisor, or
  where one specific model is the point of the process — sets `no`, and every
  row's **Load** button is gone. Removed rather than disabled, for the same
  reason `delete` below removes its own: a control that can never do anything
  on this server explains less than its absence does. Non-Unix platforms have
  no `execve` and behave as though it were `no`. See **Loading a different
  model** below.
- `delete` — whether the console's model manager may delete models (default
  `yes`, same spellings). Set `no` and every row's **Delete** button is
  gone, and the endpoint behind it refuses. Its own key rather than riding
  on `reexec` because the two are genuinely separate wishes: deleting a
  model is the one irreversible thing the console can do, and a deployment
  may well want a model switch allowed while the models directory stays
  read-only. It governs **models only** — History's own delete controls are
  unconditional, since a chat session is the console's own scratch data
  rather than a file on disk something else put there.
- `download` — whether the console's model manager may download models
  from Hugging Face (default `yes`, same spellings). Set `no` and the
  download box above the table is gone, and the endpoint behind it refuses.
  Its own key for the same reason `delete` is: a download is the one thing
  the console can do that reaches out to the internet and fills the models
  directory, and a deployment may well want that directory to hold only what
  was put there by hand. It is independent of `delete`. The **Refresh** markers are unaffected — they only
  look the repo up, and `orangu-server refresh` is still what acts on one.

`web = <port>` under `[orangu-server]` is what this replaced, and still
works: a configuration written against it goes on serving the console on
that port, with every `[web]` key at its default. A `[web]` section
takes precedence over it wherever both appear.

### Signing in

A console that has a password shows a sign-in page and nothing else until it
is given. The eye in the password field shows what has been typed. The
password is `[web].password`, or `[orangu-server].api_key` when
that is unset. Signing in lasts 30 days, across restarts and model switches,
and the button at the right of the top bar signs that browser out. To end every
session, change the password, or delete `~/.orangu/server/console.key` and
restart the server.

**Without a password or Keycloak, the console serves this machine alone.** Where the
configuration or `--host` puts it on another address, it listens on
`127.0.0.1` instead and the log says so; the API is not affected.
`allow_open = yes` serves it on that address all the same.

To use the console from a phone or another computer:

```ini
[web]
host = all
port = 8200
password = correct horse battery staple
```

Five wrong passwords in a row make the address they came from wait 30 seconds,
and each further one twice as long, up to 16 minutes.

The password and the chats cross the network as they are typed unless the
server serves HTTPS: with `tls_cert` and `tls_key` set, the console is served
over TLS with the same certificate as the API. From outside the local network,
reach the console through SSH or a VPN rather than an open port:

```sh
ssh -L 8200:127.0.0.1:8200 you@server     # then open http://localhost:8200
```

#### Signing in with Keycloak

With a `[keycloak]` section the sign-in page has a **Sign in with Keycloak**
button, and everyone who signs in has chats of their own:

```ini
[web]
host = all
port = 8200

[keycloak]
url = https://sso.example.com
realm = orangu
client_id = orangu-console
client_secret = …
role = orangu-user
admin_role = orangu-admin
```

In Keycloak's admin console, in the realm:

1. Create a client of type **OpenID Connect** with the client ID above. Leave
   **Standard flow** on; nothing else is needed. With **Client authentication**
   on, its **Credentials** tab has the secret; with it off, leave
   `client_secret` out.
2. Set **Valid redirect URIs** to
   `https://console.example.com/api/sign-in/keycloak/callback` and **Valid post
   logout redirect URIs** to `https://console.example.com/`, with the address
   people open the console at.
3. Create the two roles, as roles of the realm or of the client, and give them
   to people or groups.

`role` is what it takes to sign in; without it, everyone in the realm may.
`admin_role` is what it takes to load, download and delete models, to change
the picture, clip and speech defaults and the MCP servers, and to see the
Monitor and Workers panes; it includes `role`. **Without `admin_role` nobody
who signs in through Keycloak is an admin.** Everyone else gets their chats and
the settings of a chat.

Roles are read from the tokens' `realm_access` and `resource_access` claims,
which Keycloak's `roles` client scope adds by default. A client set to use
lightweight access tokens leaves them out, and nobody has a role then.

- **Whose chats.** Nobody sees the chats of another user, admins included.
  Admins do see the chats that belong to nobody: those from before the
  `[keycloak]` section, and those of the password below. Chats are still plain
  files in `~/.orangu/server/sessions`, open to whoever can read the files of
  the server's user.
- **The password.** `[orangu-server].api_key` no longer opens the console. A
  `[web].password` does, as an admin: a way in when Keycloak is down.
- **How long.** Signing in lasts 10 hours. A user disabled in Keycloak, or one
  who lost a role, keeps what they had until then. Any change to the
  `[keycloak]` section ends every session made through it.
- **Signing out** goes on to Keycloak, which asks whether to sign out there
  too.
- **Behind a proxy** that serves the console over TLS, set `console_url =
  https://console.example.com`, so that Keycloak sends people back there.
  Signing in through Keycloak from any other address moves to that one.
- **`url`** has to be the address Keycloak calls itself by, and `https://`
  unless it is on this machine. So does the token endpoint Keycloak names.

The API is not affected: it takes the `api_key` as before.

#### Which requests are answered

A web page open in the same browser could
otherwise send requests to the console, even one on `127.0.0.1`. So, with or
without a password, the console answers a request only when

- the address it was sent to is an IP address, `localhost`, this machine's
  name (also with `.local`), or a name in `allowed_hosts`; and
- it comes from the console's own page, or from no page at all.

Anything else gets a `403`. When a browser shows *this server does not answer
to the name …*, add that name to `allowed_hosts`.

### The `[prometheus]` section

A second, dedicated Prometheus listener, configured the same way as `[web]`
above — **having this section at all is what enables it**. A config with no
`[prometheus]` binds no third listener; `-i`/`--init` asks `Add Prometheus
metrics` and then `host`, `port`, for a `host` other machines can reach
`allow_open`, and `allowed_hosts`, or writes no section at all. See **Monitoring: `/metrics` and `/ready`** above for what it serves
and why it carries no `api_key` check.

```ini
[prometheus]
host = all
port = 8300
allow_open = yes
allowed_hosts = metrics.example.com
```

- `host` — the address it binds. **When the key is absent it falls back to
  `[orangu-server].host`**, and `--host` moves it along with the API. Set it
  explicitly to keep the keyless metrics port somewhere the API isn't — an
  API on `all` with metrics on `127.0.0.1` or a private scrape interface. An
  explicit `host` stands even under `--host`, the same as `[web].host`.
- `port` — where the listener binds, alongside `[orangu-server].port` rather
  than instead of it. Defaults to `8300` when the section is present but
  says nothing. `GET /` on this
  port serves a small static page linking to `/metrics`, so a browser
  doesn't land on a 404; nothing else is served.
- `allow_open` — let other machines read the metrics (default `no`, same
  spellings as `[web].reexec`). There is no password to set instead: the port
  asks for none, and a scraper with the `api_key` can use the API's own
  `/metrics`. While it is `no`, a listener that `host` or `--host` puts on
  another address listens on `127.0.0.1` and the log says so; a `[workers]`
  node then does not report it as a scrape target either.
- `allowed_hosts` — names, separated by commas, the listener answers to
  besides its addresses, `localhost` and the machine's own name. A scraper
  whose target is any other name — a DNS name, a container's service name —
  gets a `403` until that name is here. `[workers].advertise_host` is accepted
  without being listed. Names only, without `http://`, a port or wildcards.

### The `[virtual:<kind>:<name>]` sections

The data sources of virtual models. The kind is `directory` for documents,
`postgresql` for a query on a database, `mcp` for a tool of an MCP server, or
`prometheus` for the metrics of another program. Each names the virtual model's file it feeds, and that model is
served under its own name beside the one the server loads. A kind may
have several sections with a name each, such as `[virtual:directory:policies]`, that read
from different places. The keys are in the *Virtual models* chapter.

### The `[workers]` section

Lets the `orangu-server` nodes of one network serve as one. Nodes with
the same `name` — a channel — find each other by scanning their networks
on the same `port`. A request goes to the node that serves it fastest: a
node that holds the model alone serves it alone, or sends it to a node that
decodes it faster. A model no node holds alone, or one the measured speeds
predict faster divided, is divided: the node a request reaches claims the
free nodes of its channel, runs a contiguous range of the layers and hands
the rest to them. It tokenizes, samples and streams; the hidden states
travel to each worker and back for every prefill chunk and every generated
token (*Workers* chapter, **Alone or divided**).

Like `[web]` and `[prometheus]`, a config with no `[workers]` section has
none. `-i`/`--init` asks `Add workers` (default yes), then `host`, `port`,
the channel `name` (`orangu`), `secret` and `activations`, or writes no
section at all. `secret` is `none` (the default), `generate` — a random
one, shown so the same can be given to every node — or `type`.

```ini
[workers]
host = all
port = 8400
name = lab
secret = a-long-random-string
activations = f16
```

**Roles follow from requests.** A node with a `[workers]` section listens
on `host`:`port` for probes and for a node that claims it. Every node of a
channel can take requests: one that holds the model serves or routes them,
and claims workers for them only when dividing is predicted faster; one that
does not claims workers for them and becomes top-level until it lets them
go. A listener on an address reachable from other machines
without a `secret` is warned about at startup. A `workers` or `standby`
key is refused at startup with a message pointing to `name`.

- `host` — the address this server binds for its parent. **When the key
  is absent it falls back to `[orangu-server].host`.**
- `port` — the port it binds, alongside `[orangu-server].port`. Defaults to
  `8400` when the section is present but says nothing.
- `name` — the channel. At start and every `scan` seconds the node probes `port` on every
  address of its IPv4 networks (`network`, or each of this machine's
  networks other than loopback and link-local, cut to the /22 around its
  own address when wider), at most 64 at a time with a 300 ms connect
  timeout, sending a hash of the name (keyed by `secret` when one is set);
  a node on the same channel answers
  with its name, what it is doing (`idle`, `leading`, `serving` or
  `worker_only`), its load, whether it holds the model alone, its API
  port, and its model — the layout's hash, and a hash of samples of every
  layer's weights. A node that answers at several addresses is one node,
  reached at the one that answered faster; the others are its alternates,
  probed with it, and it moves to one only when it answers at least twice
  as fast or its own address stops answering. The answer also names the
  model as its `/v1/models` lists it, with its quantization. Nodes work
  together only on the same model: a request is routed only to a node whose
  model matches in both, and only a node with the same layout is claimed,
  its weights then compared layer by layer. A request whose `model` field
  names another model that a node of the channel serves goes to that node,
  and `/v1/models` lists the channel's other models too (*Workers* chapter,
  **Several models on one channel**). The nodes found are asked again every two seconds. Blank or absent
  joins no channel: the node serves alone.
- `network` — optional: the networks a scan looks at, as comma-separated
  `address/prefix` IPv4 networks (`192.168.1.0/24, 10.0.0.0/22`), each
  scanned whole. None may be wider than /16. Without it the node scans its
  own interfaces' networks.
- `scan` — seconds between two scans of the networks for the nodes of the
  channel (default `600`). A node that starts between two scans is found
  sooner: its own scan probes this node, which probes it back on `port`.
- `release` — seconds a node keeps the workers it claimed with no request
  running on it (default `300`); then it lets them go, free for another
  node to claim.
- **Load.** A node's load is the larger of its slots in use (its own
  requests and the forwards it runs for another node, over `slots`) and how
  busy its processors are: the CPU, and the busiest GPU where the driver
  reports `gpu_busy_percent`. A node that holds the model keeps a request
  unless another node of its channel that holds it too, and is free, comes
  out at most 0.9 of it in time a token over `1 − load` (each node's time
  for the model alone, from the decode speed it measured and its probe
  answer carries); a node that does not hold it sends the request to the
  fastest one that does that way. Where a node of the two measured no
  speed, by load alone: kept unless the other is at least 0.1 less busy,
  and sent to the least busy one that holds the model. The routed requests are
  `/v1/chat/completions`, `/v1/completions`, `/v1/messages`,
  `/completion`, `/infill`, `/embedding` and `/v1/embeddings`; a routed
  request carries `x-orangu-forwarded` and is not routed again, and the
  API key is checked before routing and passed on. A web console chat turn
  without pictures is routed too: its node sends the prompt's tokens to
  the other node's `POST /v1/workers/generate` with its own API key. A
  node that cannot be reached serves the request here. A node that does
  not hold the model, with no free node that does, sends the request to a
  node that leads a tree of the model and is not fully busy. When it
  claims workers, a node leaves out any with a load above 0.8, and counts
  each node's speed at `1 − load` (at least 5%) when it sizes their
  shares. Before claiming, it asks each free node to promise itself to it
  for 10 seconds; a free node is promised to the lowest node id that asks,
  so of two nodes that claim at once one wins and the other routes to it.
  Of two trees of the same model, the one with fewer workers lets them go
  as soon as it is idle.
- `secret` — a shared secret that parent and worker prove to each other
  when they connect (HMAC-SHA256 over fresh random nonces; the secret
  itself never crosses the network). A node with a secret refuses a peer
  that cannot prove it. The secret also keys the channel's hash, so only
  nodes that share it answer each other's probes, and a node that knows
  just the name learns nothing. Blank or absent authenticates nobody, and
  `-i`/`--init` says so when `host` is reachable off this machine. Use the
  same value on every node of a channel.
- `activations` — how hidden states travel between nodes: `f16` (the
  default), `f32` (exact: a split model computes bit for bit what an
  unsplit one does, at twice the traffic), or `q8_0` (a quarter of `f32`,
  at a small accuracy cost). On a gigabit link the format hardly shows:
  a 128-token part of Llama-3.2-3B is 7 ms of `f16` on the wire against
  about a second of compute. Choose `q8_0` for slow links such as Wi-Fi.
- `timeout` — seconds one decode step may take on a worker that still
  answers, its whole subtree included, before the worker counts as lost
  (default `60`). A prompt's forward gets four times this, and once more for
  each further 128 tokens. A worker that says nothing at all for 15 seconds
  (or `timeout`, if shorter) with a request out counts as lost sooner, whatever
  this is set to.
- `connect_timeout` — seconds reaching a worker may take (default `10`).
- `download` — `full` (the default) or `range`. With `range`, on a node with
  no workers of its own and no copy of the model, the model is fetched in
  part: at start what building it reads, then the layers each assignment
  hands it, into a sparse `<name>.gguf.partial`. The bytes come from the
  nodes of its channel that hold the whole file — the node that claimed it
  first — and from Hugging Face only when none of them can serve them, so a
  channel without internet needs just one node with the model on disk.
  Such a node serves only as a worker. A model split in shards is refused.
- `shares` — what a node divides its layers by between itself and its
  workers: `decode` (the default), `prompt` or `memory`. With `decode` or
  `prompt`, each node times the model's first layers at start, on the
  processor its layers run on — a decode step, and a 128-token prompt
  chunk — and every share is sized by that speed, as far as its memory
  holds; with `memory`, by memory alone and nothing is timed. A node with
  only part of the model on disk (`download = range`) does not time, and a
  tree with such a node shares by memory. `GET /v1/workers` shows what a
  plan followed, and each node's processors (CPU, GPUs, NPU) and speeds.
- `head` — which node applies the output head: `auto` (the default),
  `top` or `last`. `last` has the
  node with the final layer send logits back instead of its layers'
  output, so the top-level node skips the model's largest matrix — worth
  it for a weak top-level node and a large vocabulary; `auto` does so when
  that node measured the faster decode. That node then keeps the output
  head in memory.
- `local_layers` — how many of this node's layers it runs itself rather
  than handing to its workers: `auto` (the default, a share sized from its
  own capacity like any worker's) or a number; `0` makes the node a pure
  coordinator.
- `tls_cert` / `tls_key` — PEM certificate and key the worker listener
  serves TLS with. Both or neither. The certificate has to name the address
  parents dial (a DNS name or an IP `subjectAltName`) and be a server
  certificate (`basicConstraints=CA:FALSE`): rustls refuses a certificate
  that is its own authority as a server's.
- `tls_ca` — PEM certificates this node trusts when it dials its workers,
  and so dials them with TLS. Without it, a node that has a `tls_cert`
  trusts that, so a tree sharing one certificate needs only
  `tls_cert`/`tls_key` on every node. With neither, it dials in the clear,
  and a worker behind TLS is left out. TLS keeps what travels between nodes
  private; who may take part is still `secret`'s job.

**How a tree forms.**

- **Every node runs its own model.** Start each one as usual, with the
  same model. A parent checks, by content, that each child's copy is the
  same file, quantization included (see below), and leaves out a child
  that differs, cannot be reached, or fails the `secret`.
- **A node that cannot hold the model claims workers for a request.** When
  a request starts and its last scan found free nodes it does not hold yet,
  it dials them and divides the layers (see **Memory** below), in the order
  of the nodes' names. `local_layers` overrides this node's own share. The
  plan is logged, e.g.
  `workers plan: a:8400 0..8, b:8400 8..16, c:8400 16..24`.
- **Claimed by another node, a node becomes a worker.** It runs the range
  it is assigned and answers the forwards. Meanwhile a request that runs
  the model and reaches it is sent to the node that claimed it, and every
  other endpoint except `/health`, `/ready`, `/metrics` and `/v1/workers`
  answers `503`; `/ready` says `serving a parent orangu-server`. When that
  node lets it go or disconnects, it serves its own API again.
- **A tree is one level deep.** A worker serves one node at a time, and a
  node leading workers of its own refuses to be claimed.

**When a worker is lost.**

- A free node takes its place: the next plan gives the lost worker's layers
  to a free node of the channel, if any — every free node takes a share when
  the tree forms, so this is one that joined since or was too busy to claim.
- Otherwise a request in flight is still not lost with it. The top-level node plans again
  over the workers that answer, rebuilds the sequence on
  the new plan by running its tokens through again, and carries on. Tokens
  already sent stay sent.
- The rebuilt cache comes from one prefill rather than token-by-token
  decoding, so its rounding differs slightly: a greedy continuation can
  pick a different near-tie from the one an uninterrupted run would have.
- A worker that comes back is taken back by the node above it within
  about 30 seconds, once no request has run for two seconds, and never in
  the middle of one. A slot's conversation continued after that is
  replayed through the new plan once.
- Two failures in a row leave a worker out for 2 minutes, doubling up to 30.
  A failure is a connection lost with a request out, or a failed handshake on
  a connection the worker took; a worker that cannot be reached or that refuses
  does not count. A request served without a replay forgives the workers it
  used, and so does an hour without a failure. `/v1/workers` shows
  `failures_in_a_row` and `left_out_seconds`.
- Until the plan is repaired, `/ready` answers `503` with
  `a worker was lost`.
- A worker takes its parent for gone, lets go of its layers and serves its own
  API again when the parent's connection closes; when the parent, found on the
  channel, answers none of 3 probes in a row (2 seconds apart) and its
  connection has been quiet for 15 seconds; or when the connection carries
  nothing for 60 seconds. A parent that misses a probe, or whose API a request
  sent on to it could not reach, is suspect: `/ready` says `serving a parent
  orangu-server that does not answer` and `/v1/workers` shows `"suspect": true`
  under `parent`.

**A prompt a node cannot hold is refused before it runs.** The top-level node
asks every node for room for the whole prompt and one answer token. A node
that has too little, even after letting go of conversations idle for 30 seconds,
sends back a `503` naming itself and the shortfall.

**A conversation's next turn reuses its rows on the workers.** Each slot
keeps its last conversation, as a single server does. On a top-level node
with workers, the rows of the workers' layers stay on the workers, under the
conversation's session. The slot's next request takes that session over,
rolled back to the part of the prompt that matches, so only the new tokens
go through the tree. A worker drops a session nobody has used for ten
minutes; a conversation taken up after that is rebuilt by replaying its
tokens, as a lost worker's are.

**Conversations share a prompt they have in common.** A request whose
prompt another slot's conversation matches at least 64 tokens further than
its own slot's — the same system prompt, most often — copies that prefix
instead of computing it, and the other conversation keeps its own. In a
tree every worker copies its own rows. A single server without paged KV
shares the same way.

**The prefix cache on a tree.** A top-level node with workers has a prefix
cache of its own, on unless `ORANGU_PREFIX_CACHE=0`: each entry keeps a
session on every worker, held there until the node drops the entry, oldest
first when a worker has no room for a prompt (see the workers chapter).
When the node lets its workers go and when it stops, every node saves its
part of each entry under `~/.orangu/server/<model header hash>/tree-prefixes/`,
at most four entries a node, the oldest deleted first. A later claim of the
same nodes keeps the split the entries were saved on while every node still
holds its share, and puts the entries back in the cache; otherwise the tree
is cut afresh and the saved entries are deleted. The top-level node sends a
worker nothing to save or open unless its handshake listed the `prefixes`
feature and, to open one, that entry for the layers it runs; every node
checks a file against its model, layers, cache shape and context before it
uses it.

**Off while delegating.** Paged KV and MTP heads are switched off on a
top-level node with workers. Slot
save refuses a slot whose rows are on the workers, and a restored slot is
not reused there: a file holds only this node's rows.

`GET /v1/workers` shows a node's place in its tree: its role, the layers
it runs, the plan below it and what its shares followed, each configured
worker, the processors and measured speed of every node, and any worker
the plan has lost; the web console shows the same under **Settings › Workers**,
with a graph of the channel above the tables: nodes coloured by state and
sized by load, the claimed links with their round trip, bandwidth and
encryption, and where the last console turn ran with its time at each node
(see the workers chapter).
`/metrics` adds the `orangu_server_worker*` families: per worker,
the round trip of a forward, bytes each way, failures, and whether it is
up; per node, plans and mid-request recoveries. When a request finishes,
the top-level node logs where its time went, locally and at each worker
(network and subtree included), for prefill and decode separately, and
tells the client too: `timings.workers` in the answer, and a
`Server-Timing` header on a whole (not streamed) answer. With
several slots, one decode step of every slot goes as a single message per
worker, at every level of the tree (`ORANGU_DECODE_BATCH=0` sends them one
by one).

A top-level node switches between its tree and serving alone through
`POST /props` with `{"workers": {"enabled": false}}` (or `true`): alone is
the model's own paths, as without `[workers]`, and the workers are let go
meanwhile. Only between requests (`409` otherwise). `orangu-bench --workers
compare` measures both ways.

The _Workers_ chapter of the manual walks through setting up a tree.

**Memory.** Each node holds only the layers it runs: weights are read, and
uploaded to a GPU, the first time a layer runs. A node with a `[workers]`
section never reads, uploads or times the whole model at startup. It skips:

- the decode-speed probes;
- the host preload;
- the NPU precompile (`npu_precompile` is off);
- the automatic device/host split of an oversized model;
- the prefix warm-up.

Shares are sized by each node's budget for weights (90% of GPU memory, or
80% of RAM without one; a worker counts with its subtree's total, and the
top-level node with what its embedding and head leave) and cut by the
layers' own sizes. A share over budget is logged as a warning naming the
node. When a new plan moves layers away, the node lets go of their host
pages; a GPU keeps what it uploaded until the process ends.

**Throughput.** A request's forwards run through the machines one after
another, but a worker link carries many requests at once (protocol v2: each
frame carries a request id), so with several `slots` each machine works on a
different request at the same time. A prompt chunk before the last is
answered as soon as a node's own layers are done and continues down the tree
in the background, so a long prompt is pipelined: stage _k_ works on chunk
_i_ while stage _k+1_ works on chunk _i−1_. A failure there answers the
sequence's next forward, where recovery takes over. The top cuts a prompt
into 128-token parts for this (`ORANGU_WORKERS_CHUNK`; `0` keeps the
engine's chunks). A node keeps two parts per stage below it and holds the next
one back until there is room, so a slow stage slows the nodes above it rather
than leaving a backlog (`ORANGU_WORKERS_WINDOW`; `0` is no bound).
`ORANGU_WORKERS_PIPELINE=0` turns the pipelining off.

**Clock.** A node waits in bursts while the nodes below compute, and a
frequency governor then clocks its cores down: on the development board a
two-node tree on separate cores decoded at 163 ms a token against 103 ms
with the clock held. On a machine that is only a node, use the
`performance` governor. `ORANGU_WORKERS_CLOCK=1` holds the clock without
root, with one idle-priority spinner per core while a request runs. Leave
it off where nodes share a machine's cores: the spinners then take the cores
another node computes on (118 ms a token without, 237 with).
`ORANGU_WORKERS_TRACE=1` makes every worker log its own share of each
request as the request ends.

**Testing a channel on one machine.** `ORANGU_WORKERS_PEERS`, a
comma-separated `host:port` list, makes a node probe just those addresses,
every two seconds, instead of scanning its networks: several nodes on one
machine, each on its own `[workers].port`, then find each other.
`ORANGU_WORKERS_BUDGET_MIB` caps a node's memory budget for weights, so a
model it could hold is split as on smaller machines.
`ORANGU_WORKERS_DIVIDE=always` divides every model over the free nodes,
whatever its size and speed. A routed request's
answer carries `x-orangu-routed-to`, the API of the node that served it.

**Every node of one tree needs the same model installed, quantization
included.** A channel can hold several models, each with its own tree; a
node is claimed only by a node of its own model. Each worker resolves the
parent's model spec in its own `models` directory. When it connects, the parent compares the child's copy with its
own by content, not by file name: the tensor types and shapes, and samples
of the weights in the layers the child will run. A different quantization,
or the same one from another release, is refused with a message naming
both models.

Llama-family models (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `mistral`,
`qwen2vl`, `qwen3vl`, `granite`), Phi-3 (`phi3`), Qwen3.5 dense (`qwen35`),
the Qwen3.5 mixture (`qwen35moe`), Qwen3-Next (`qwen3next`) and Gemma 4
(`gemma4`) can be split so far. A node with another architecture serves alone, with a warning, and
refuses to work for a parent. Picture models are not delegated. The embedding role is: an embeddings
request runs through the tree like a prompt, and the top applies the final
norm and the pooling.

**Gemma 4 cannot be cut everywhere.** Its last layers reuse the KV cache of
the last KV-owning layer of their attention type, so the planner never
separates them from those layers, and a node assigned such a cut refuses
it. On E2B the only allowed cuts are before layers 1–13, which keeps layers
13–34 on one node; on E4B they are 1–22; the 12B, the 31B and the 26B-A4B
mixture share no KV and can be cut anywhere. Each worker recomputes a layer's per-layer embedding input from
the token ids it is sent.

`-c`/`--config` picks a config file explicitly; without it, `./orangu-server.conf`
then `~/.orangu/orangu-server.conf` are tried, in that order — the same
order every subcommand above resolves it in too, not just serving.
`-i`/`--init` writes `~/.orangu/orangu-server.conf` interactively — it also
prompts for `role` (TAB-completing over the five names a language model
can take, defaulting to `all`), right after `model`, and only writes the
`role =` line when a non-default value was chosen; an image model answers
`image` on its own and is then asked the picture pipeline's keys, each
written only when it differs from the default (see **Image generation**), and
a video model answers `video` and is asked the video pipeline's keys the
same way (see **Video generation**), and a speech model answers `audio`
(see **Speech generation**). It then
asks for every other `[orangu-server]` key with the default the server applies
without it — `api_key`, `tls_cert` (and, with one, `tls_key`), `slots`,
`queue_limit`, `context`, `kv_cache`, `draft_model` (and, with one,
`draft_tokens`), `reasoning_effort`, `backend`, `device`, `device_split`,
`threads`, `prefill_backend`, `mlp_unroll`, `npu_cache_gb`, `npu_precompile`,
`read_size` — and writes only the ones answered with something else. **On
an address other than loopback the `api_key` prompt says that a blank
answer leaves the server reachable off this machine**; blank writes no key.
It also asks `Add Prometheus
metrics` (default yes) — declining
writes no `[prometheus]` section at all; accepting prompts for a `host`
(suggesting `127.0.0.1`), a `port` (suggesting `8300`), for a `host` other
machines can reach `allow_open` (default no), and `allowed_hosts` (blank for
none), and writes a `[prometheus]`
section.
Then `Add workers` (default yes) — declining writes no `[workers]` section;
accepting prompts for a `host` (defaulting to the API's), a `port`
(suggesting `8400`), the channel `name` (suggesting `orangu`), then
`secret` (`none`, the default, writes none; `generate` writes
a random one and shows it; `type` asks for it) and `activations` (TAB-completing
`f32`/`f16`/`q8_0`, written only when not `f16`). A `models`
directory that doesn't exist yet is created, parents included, rather than
refused. The last `[orangu-server]`
prompt is `log_type` (TAB-completing `console`/`file`, ghosting `console`),
followed — only on `file` — by `log_path`, which TAB-completes real
filesystem paths as you type and ghosts its default, `orangu-server.log` in
the current directory, on the empty line; a `file` log's `log_path` is
always written, since that default moves with the directory the server is
started from. `-d`/`--daemon` detaches
from the terminal and runs in the background (Unix-only) — it requires
`model` to be set in the config, since there's no attached terminal left to
pass a CLI argument to or prompt on; the config and model are resolved, the
log file opened, and both listeners bound, _before_ detaching, so a bad
config, an unwritable `log_path` or a port already in use is still reported
to the invoking terminal rather than silently lost. The command returns
once the server is listening, with status 0, or with the error and a
non-zero status. A daemon with the
console as its log logs nothing at all — set `log_type = file` to keep its
output. A daemon runs under a small watchdog process, which starts the
server again when it ends after it was listening in any way but a clean
exit or `SIGTERM`/`SIGINT` — a panic, the OOM killer's `SIGKILL`, a lost
GPU's exit 75 — after 1, 2, 4 … seconds, at most a minute, the wait
starting over once a run lasted ten minutes. The new server logs why the
last one ended, and a `[workers]` node shows it as `last_crash` in
`/v1/workers`; on a channel, the next scan finds it again. `SIGTERM` or
`SIGINT` sent to the watchdog stops the server with it. `-h`/`--help` and `-V`/`--version` are also available. `-s`/
`--shell-completions` prints a bash/zsh/fish/PowerShell completion script for the
shell detected from `$SHELL` (or, with no `$SHELL` as on Windows, from
`$PSModulePath` — see the Shell completions chapter) — covering every flag above, the
subcommand names, and the positional `model` argument plus `show`'s,
`delete`'s, `refresh`'s and `verify`'s own arguments, all completed by shelling
out to `orangu-server list` itself. `-w`/`--workspace` completes directories
(only), and `-c`/`--config` any file, in all three shells.

## Workspace

`-w`/`--workspace` sets the root directory `orangu-server` operates in —
the same concept, spelled the same way, as `orangu`'s own `-w`/`--workspace`
(see the Workspaces chapter):

```sh
orangu-server -w ~/src/orangu unsloth/gemma-4-E2B-it-GGUF
orangu-server --workspace ~/src/orangu unsloth/gemma-4-E2B-it-GGUF
```

It is a run-time parameter only — there is no `orangu-server.conf` key for
it. Without the argument the current working directory is used. Either way
the path is made absolute against the directory the server was started in
and normalized (`.` and `..` segments folded away, symlinks left alone),
then checked to be an existing directory — a typo fails at startup, while
there's still a terminal to report it on, rather than at first use. With
`--daemon` this all happens _before_ detaching, so a relative path still
means what it meant in the launching shell.

The resolved path is printed on the startup banner, reported as
`workspace` by `GET /props`, and included in the web UI's saved debug
report. It is the root every workspace-scoped feature operates in: the
file-lifecycle API (the five `*_file` and three `*_directory` endpoints —
see the _HTTP endpoints_ chapter) refuses any path that resolves outside it,
and the features built on top of it later will do the same.

## Roles

`--all`/`--code`/`--review`/`--explorer`/`--embedding`/`--image`/`--video`
(mutually exclusive; `--all` is the default) hint at which of
`orangu-server`'s own features matter for a given deployment. Five of them
are a choice made for a language model; `--image` is not a choice at all —
it is the role of a `qwen_image` picture generator, which takes it on its
own and cannot take another (see **Image generation**), and `--video` is
the same for an `ltxv` video generator (see **Video generation**). A
`qwen3tts` speech generator has no flag: it takes the `audio` role on its
own (see **Speech generation**). These mirror `orangu`'s conventional
deployment roles (`all`/`code`/`review`/`explorer`/`embeddings`), but a
single `orangu-server` process serves whatever model it's given rather than
picking one — so unlike a real `orangu-server` process per role, this only
adjusts the handful of things that are actually role-specific in an engine
that doesn't have `orangu-server`'s `--fit`/`--tools`/`--webui-mcp-proxy`/
`-sm`/`--cache-reuse`/`-ctk`/`-ctv` equivalents at all:

- **Default slot count**, when the config doesn't set `slots` explicitly.
  `embedding` defaults to `8` (embedding requests are typically short,
  cheap, and bursty compared to open-ended generation); every other role
  keeps the previous flat default of `1`.
- **Default sampling parameters**, when a request doesn't specify its own
  `temperature`/`top_p`/`top_k`/`min_p`. `explorer` defaults to
  `temperature=0.7, top_p=0.8, top_k=20, min_p=0` (broader, more varied
  output); every other role keeps the engine's existing defaults
  (`temperature=0.8, top_k=40, top_p=0.95, min_p=0.05`).

    The **repetition penalty is off by default** (`repeat_penalty=1.0`) for
    every role. It is applied per token id, so it weighs most on whichever
    token repeats most — and in source code that is the newline. Left on, it
    pushes line breaks down far enough that the model substitutes whatever else
    fits, which in a block comment is a rule of dashes or a `|`; the visible
    result is code that comes back with `---------------` runs where its line
    breaks should be. Ask for a penalty per request when a workload actually
    needs one, rather than paying it on output whose whitespace carries
    meaning.

    All three generation endpoints — `/completion`, `/v1/completions` and
    `/v1/chat/completions` — accept `temperature`, `top_p`, `top_k`, `min_p`,
    `repeat_penalty` and `seed`, and an omitted field keeps the role's default
    rather than resetting to zero. The two `/v1/` endpoints used to accept
    fewer: a request naming one they lacked was **silently ignored**, since
    unknown JSON keys are dropped rather than refused. That is worth knowing
    even now it is fixed, because it is indistinguishable from a setting that
    had no effect — if a knob appears to do nothing, check that the endpoint
    names it before concluding anything about the knob.

- **Whether the generation endpoints are served at all.** `embedding`
  disables `/v1/chat/completions`, `/v1/completions`, and `/completion` —
  a clear `501` instead of silently running text generation against a
  model that isn't meant for it. Every other role leaves them on
  (`/v1/embeddings`/`/embedding` stay available regardless of role too —
  they just work if the loaded model supports it).
- **Reasoning suppression, `review` only.** Approximates real llama-
  server's `--reasoning-budget 0 --reasoning off`: `/v1/chat/completions`
  (and `/apply-template`, so it shows the same thing that will actually be
  sent) passes `enable_thinking: false` into the chat template — the
  kwarg convention several reasoning-capable models' own templates check
  (Qwen3's among them) to skip whatever preamble tells the model to think
  first — _and_ appends an empty, already-closed `<think>\n\n</think>\n\n`
  block right after the rendered prompt, so generation resumes immediately
  past any thinking phase rather than entering one. `<think>`/`</think>`
  is a near-universal convention (DeepSeek-R1, QwQ, Qwen3, GLM) but not a
  guaranteed one — a model using a different tag, or none at all, won't be
  affected by the prefill half of this.

    A model whose format makes reasoning a _separate message_ rather than a
    tagged span — `muse-glimmer`, which addresses one message `to=self` and
    the next `to=user`, and `inkling`, which opens one with
    `<|content_thinking|>` and the next with `<|content_text|>` — is handled
    exactly rather than approximated: the reasoning message is dropped from
    the reply, and no `<think>` block is prefilled (that prefill would land
    inside the message header the first format leaves open, or ahead of the
    marker that types the body in the second, and the reply came back empty
    when it did). A `<think>`-tagging model is now handled exactly too, as a
    second line of defence behind the prefill: a block the model opens
    anyway is recognised and its body dropped, rather than reaching the
    caller because the tags around it were hidden.

**Reasoning is separated from the answer for every role.** Suppressing it
is one question; telling the two apart is another, and it applies whether
or not the reasoning is shown. `<think>`/`</think>`, `to=self`, and
`<|content_thinking|>` all mark a body the model addressed to itself, and
that body now leaves the engine as its own kind of event. What each
endpoint does with it:

- `/v1/chat/completions` puts it in `reasoning_content` — on the message
  when the response is whole, and on the delta while streaming — leaving
  `content` as the answer alone. A client that does not know the field
  ignores it and sees only the answer, which is the point.
- The **web console** shows it in a collapsed _Thinking_ pane above the
  answer, so the answer's code blocks are what the reader sees first.
- `/completion` and `/v1/completions` are raw endpoints with one text
  field and no message shape to split across, so thinking stays in it —
  a caller that prefilled `<think>` there asked for exactly that text
  back.

Left unmarked, a chain of thought arrives as the answer, and for a model
that thinks at length that is most of the reply: asked to implement a
doubly linked list, one 27B reasoning model spent over eight thousand
tokens inside `<think>` — drafting the program three times and checking
its own index arithmetic — before writing a word of the answer.

**`reasoning_effort`** is the other half of that. It is passed straight
into the chat template as the same-named variable (and as
`reasoning_strength`, the name Muse-Glimmer-30B's template reads), and it
defaults to `medium` rather than to nothing, because _nothing_ is not
neutral: it hands the choice to the template, and a template's own default can be the most
expensive setting it has. Qwen3.x's asks for
`reasoning_effort|default('xhigh')` and prepends a system message telling
the model to think carefully, validate its assumptions and consider
alternatives.

Measured on `Qwen3.8-27B`, same prompt ("implement a doubly linked list in
C") and same machine, the difference is not a matter of degree:

| `reasoning_effort`             |                       thinking | answer          |
| :----------------------------- | -----------------------------: | :-------------- |
| left to the template (`xhigh`) | still going at **8192** tokens | never written   |
| `low`                          |                 **184** tokens | written in full |

At `xhigh` the reply was the model talking to itself — drafting the program
three times and checking its own index arithmetic — and the console showed
a Thinking pane and nothing else, because there was nothing else.

`medium` is the default rather than `low` because the point is to stop
asking for the maximum, not to start asking for the minimum. Ask for either
end explicitly:

```ini
[orangu-server]
models = ~/models
reasoning_effort = low
```

The levels are the template's vocabulary, not this server's — Qwen3.x
accepts `xhigh`, `medium` and `low` and raises on anything else, other
templates spell theirs `high`/`medium`/`low`. So the two cases are treated
differently: a level **you** asked for that the template rejects comes back
as a `400` carrying the template's own complaint, while the _default_ is
simply dropped and the prompt rendered again without it — a default this
server picked has no business breaking a model whose scale is spelled
differently.

`code` behaves identically to `all` today — no `orangu-server` feature is
`code`-specific yet beyond what `all` already provides.

`image` is what a `qwen_image` model is served as: every chat turn and
`/v1/images/generations` draw a picture, one at a time (a single slot),
with the engine's default sampling and no reasoning to suppress. An
`x-orangu-role` header cannot move a request off it, or onto it.

`video` is what an `ltxv` model is served as: every chat turn and
`/v1/videos` make a clip, one at a time (a single slot; a second request
waits for the first), with no sampling to tune and no reasoning to
suppress. The header cannot move a request off it or onto it either.

`audio` is what a `qwen3tts` model is served as: every chat turn and
`/v1/audio/speech` speak their text, one clip at a time (a single slot),
with the speech model's own sampling and no reasoning to suppress. The
header cannot move a request off it or onto it either. A speech-to-text
model (`whisper`, `tinyasr`) served alone is `audio` too, answering
`/v1/audio/transcriptions` only.

The role in effect is, in order: the model's own, when it has one (a
`qwen_image` file is always `image`, an `ltxv` file always `video`, a
`qwen3tts` file always `audio`, and an explicit flag or `--daemon`
config key saying otherwise is an error rather than overridden); or
whichever CLI flag was passed; or, if none was and this is an attached run
with no model given on the command line either, whatever's typed at the
interactive `role [all]: ` prompt; or, in `--daemon` mode only (no attached
terminal to prompt on), the config file's own `role` key; or, failing all
three, `all`.

## GPU backend

`orangu-server` can run the forward pass on a GPU as well as on the CPU.
Five GPU backends are available, chosen via `backend` in the config (or
`auto`, the default — see **Configuration** above for the fallback order):

- **Vulkan** (`backend = vulkan`) — the most mature and heavily tuned of
  the five. Weight tensors are uploaded once and cached on the GPU for the
  model's lifetime rather than re-uploaded per request, and a decode
  step's matrix multiplications, attention, RoPE, and normalization are
  fused together into as few GPU submissions as practical, cutting the
  amount of CPU/GPU round-tripping a naive implementation would otherwise
  pay for on every generated token. Reaches AMD GPUs through Mesa's RADV
  driver with no AMD-specific code needed, and reaches NVIDIA/Intel GPUs
  the same way, wherever a working Vulkan driver is installed — no Vulkan
  SDK is needed to _build_ `orangu-server`, only a Vulkan driver to _run_
  it on a GPU. Verified end-to-end against real AMD hardware.
- **Metal** (`backend = metal`, Apple GPUs; the default on macOS) — the
  Vulkan backend's engine and its kernels, running on Apple hardware. Not
  a separate, smaller implementation: the compute shaders, the cached
  GPU-resident weights, the fused decode and prefill submissions, split-k
  attention and GPU sampling are all written against portable `wgpu` and
  WGSL, and this backend simply brings that same code up on a Metal device
  instead of a Vulkan one. So everything listed for Vulkan above is live
  here too, and both get every future optimization at the same time. macOS
  ships no Vulkan driver, which is why `auto` prefers Metal there and why
  a Mac previously fell all the way back to the CPU backend. Verified on
  each push by CI's macOS runner: the same per-quantization-type
  cross-checks against the CPU backend that gate the Vulkan path, plus a
  whole-model prefill and a batched decode on a real GGUF.
- **CUDA** (`backend = cuda`, NVIDIA GPUs), **OpenCL** (`backend = opencl`,
  any OpenCL-capable GPU), and **ROCm** (`backend = rocm`, AMD GPUs via
  HIP) — each real and working, cross-checked in automated tests against
  the CPU backend's own output, but scoped more narrowly than Vulkan and
  Metal: a
  straightforward dequantizing matmul kernel without Vulkan's fused,
  GPU-resident optimizations. None of the three has been run against real
  NVIDIA/OpenCL/ROCm hardware during development, so treat them as
  functional but less proven than the Vulkan path until verified on your
  own hardware. ROCm additionally requires building with the `rocm`
  Cargo feature, since it's off by default in a plain build.

On macOS, `backend = auto` needs no configuration: it finds the machine's
Metal device and runs the model on the GPU. Earlier releases fell back to
the CPU there, because Apple ships no Vulkan driver and Metal had no
backend yet.

- **DX12** (`backend = dx12`, Windows) — the Vulkan backend's engine and
  kernels again, this time on Direct3D 12: the same WGSL, translated to
  HLSL instead of SPIR-V. Like Metal, it is not a reimplementation, so
  every fused GPU-resident path is live on it. It exists for the Windows
  machine whose GPU has a working D3D12 driver but no Vulkan one, which
  until now ran on the CPU without ever saying why. Untested against real
  hardware during development — treat it as the CUDA/OpenCL/ROCm backends
  are treated until verified on your own machine.

On macOS, `backend = auto` needs no configuration: it finds the machine's
Metal device and runs the model on the GPU. Earlier releases fell back to
the CPU there, because Apple ships no Vulkan driver and Metal had no
backend yet.

Naming a `backend` explicitly fails to start rather than silently falling
back to the CPU, for when GPU inference was asked for specifically.
Startup prints which backend actually ran the model (see **Quick start**
above).

### Choosing a device

`backend` picks the _API_. On a machine with more than one GPU — a laptop
with a discrete card beside the CPU's integrated one, or a workstation
with two cards — something also has to pick the _device_, and `device`
does.

Startup prints every processor in the machine — the CPU and every device
the chosen backend reports, the devices **in the order it ranked them** —
and says what each one is doing:

```
orangu-server: [vulkan] 1: AMD Radeon RX 5500M (RADV NAVI14) [discrete, 4.00 GiB, 0000:03:00.0] <- in use
orangu-server: [vulkan] 0: AMD Radeon Graphics (RADV RENOIR) [integrated, 21.06 GiB, 0000:08:00.0] — selected, idle
orangu-server: [vulkan] 2: llvmpipe (LLVM 22.1.8, 256 bits) [software, 62.19 GiB] — not selected: software rasterizer
orangu-server: [cpu] AMD Ryzen 7 4800H [8 cores / 16 threads, AVX2, 62.19 GiB RAM, 16 worker threads (default)] — not running layers
```

The CPU line is printed even when a GPU is doing the work: the tokenizer,
the sampler and — on a split model — attention all run there, so its core
count, instruction set and worker-thread count are part of what a
throughput number means. `threads` sizes that worker pool. The instruction
set named is the `int8` matmul kernel the engine will actually run — on
ARM `i8mm (smmla)`, `dotprod (sdot)` or `NEON`; on x86-64 `AVX-512 VNNI`,
`AVX2`, `SSE4.1` or `scalar` — after the instruction has passed a
self-test on this machine, not merely what the CPU advertises. On a
machine with big and little cores (Linux reports a `cpu_capacity` per
core) the worker count is qualified — `12 worker threads (default: 8 big

- 4 little cores)`— because the little cores run the same tasks at a
third of the speed, which is part of what a number from that machine
means.`ORANGU_EXPERT_BIG_CORES=1` keeps the workers on the big cluster
  instead, one per big core: measured faster for decode alone and slower
  for prefill and pictures, so it is not the default.

The number at the start of each line is the device's _enumeration_ index —
the thing `device = <n>` names — which is why the lines are not in
numerical order. Here the discrete card is device 1 and the iGPU is device
0, and the ranking puts them the other way round.

`selected, idle` is not a bug. `device = auto` selects **every** hardware
device on the machine, best first; one of them runs the model. The others
are reported so a second card cannot sit in a machine unnoticed while a
throughput number is taken on the first, and so the order a future
device-splitting placement pass would walk is visible now.

Left to itself (`device = auto`, the default), orangu ranks them:

1. **discrete** GPUs — a card with its own VRAM. Largest first.
2. GPUs the driver did not classify, then **virtual** (passthrough) ones.
3. **integrated** GPUs — an iGPU or APU, whose "VRAM" is a slice of the
   same system RAM the CPU is using. Real, and much better than nothing,
   but last among GPUs.
4. **software** rasterizers (llvmpipe, lavapipe, WARP) are **never**
   chosen automatically. They are a CPU pretending to be a GPU, and
   orangu's own CPU backend is faster. They can still be named
   explicitly, which is a legitimate way to exercise the GPU code path on
   a machine without a GPU.

Note that class beats size: an integrated GPU routinely reports the
machine's whole system RAM as its memory, which would otherwise make it
look like the biggest device on the machine.

This matters more than it sounds. Before orangu ranked devices, it asked
the driver for a "high-performance" adapter and took whatever came back —
and on a dual-GPU machine that is routinely the integrated one. A
throughput number from an unnamed device is not a throughput number, which
is why the inventory above is printed on every start rather than hidden
behind a flag.

#### Pinning one device

Naming a device makes it **exclusive**: that device and nothing else is
selected, so the inventory shows every other one as `not selected`. Three
ways to say it, in order of precedence — the command line wins over the
environment, which wins over the config file:

```sh
orangu-server --device 1 model.gguf          # this run
ORANGU_DEVICE=1 orangu-server model.gguf     # this run, for a sweep script
```

```ini
[orangu-server]
backend = vulkan
device = 1
```

```ini
# The same choice, spelled so it survives a driver reordering the list
device = Radeon RX 5500M
```

A name match is case-insensitive and matches on any substring, but must
match exactly one device: two identical cards are an error telling you to
use an index, rather than a silent pick between them.

The environment form is what a benchmark sweep uses to walk a machine's
cards without editing anything:

```sh
ORANGU_DEVICE=0 orangu-server model.gguf
ORANGU_DEVICE=1 orangu-server model.gguf
```

A device that does not exist is a **startup error listing the devices that
do**, never a fall-back to a different one — an A/B between two cards is
worthless if one of the runs quietly measured the wrong card. The same
applies under `backend = auto`: a backend can only be chosen by satisfying
`device`, so a request no backend could satisfy stops the server rather
than dropping to the CPU.

The full device list is also in `GET /props`, so a benchmark result
carries the machine's other cards alongside the one that produced it.

By default one device still runs the whole model. `device` chooses
_which_; **`device_split` is what spreads one model across several** — see
**Splitting a model across devices** below.

#### What the model puts on the device

Under the inventory, a GPU backend reports what this particular model costs
on the device it chose:

```
orangu-server: [vulkan] weights 2.26 GiB on device, 18.35 GiB in host memory (routed experts)
orangu-server: [vulkan] 2.26 GiB of 4.00 GiB used by weights, 1.74 GiB free — room for about 88064 tokens of F16 KV across 1 slot
```

Three things worth reading off it:

- **Weights on device** is exact, not an estimate: it is the sum of the
  tensor bytes a GPU backend uploads, from the model's own tensor table.
- **In host memory** appears only for mixture-of-experts models. Routed
  expert tensors have no GPU path at all, so they never count against
  VRAM. That is why a 20 GiB MoE model reports 2.26 GiB on a 4 GiB card,
  and why judging such a model by its file size is misleading in both
  directions.
- **Room for about N tokens** is the headroom divided by what a thousand
  tokens of KV cache costs, across the configured `slots`, capped at the
  context the model was trained for. It is the number to act on when
  choosing `slots` or a context length.

If the weights alone are larger than the device, a fourth line says so and
by how much. That is a **warning, not a refusal** — the driver will page
weights in and out of VRAM on every token, which is slow rather than
broken, and refusing to start would turn a working (if slow)
configuration into a failed one. The same numbers are in `GET /props`
under `gpu.footprint`.

What is deliberately _not_ claimed: whether the model "fits". The KV cache
is allocated per request at that request's own size, the transient compute
buffers grow to whatever the widest prefill needed, and weights reach the
device lazily — so a yes/no verdict at startup would be a guess dressed as
a fact. Headroom and what it buys are decidable; a verdict is not.

### Splitting a model across devices

`device_split` spreads one model's layers over the selected devices. It is
**off by default**, and the reason is in the next paragraph rather than
buried at the end.

```ini
[orangu-server]
device_split = auto
```

```sh
orangu-server --device-split all model.gguf       # this run
ORANGU_DEVICE_SPLIT=3,1 orangu-server model.gguf  # this run, for a sweep
```

| Value  | Meaning                                                                                                                                                                        |
| :----- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `off`  | One device runs the whole model. **The default.**                                                                                                                              |
| `auto` | Split only when the weights do not fit the first device — the case where the alternative is the driver paging VRAM on every token.                                             |
| `all`  | Always split across every selected device, in proportion to each one's memory.                                                                                                 |
| `cpu`  | Fill the devices with as many layers as fit, in order, and run the rest **on the CPU**. llama.cpp's partial offload (`-ngl`), decided from capacity rather than typed by hand. |
| `3,1`  | Explicit proportions, one per selected device, in the order the inventory lists them. Relative, not absolute: `3,1` is three quarters and one quarter. `0` excludes a device.  |

A picture model's text encoder counts its transformer as already on the
selected device: whether the encoder must be split, and how much of it the
first device may take, are decided against what the transformer leaves
there, since the transformer runs every step and the encoder once a
picture. The startup log says how much the head device held back and for
what (`[vulkan] the head device plans against … after … for the picture
transformer, which runs every step`). An explicit `device_split` ratio is
honoured as given.

Startup says what it did, and what it cost:

```
[vulkan] split: layers 0-1 -> AMD Radeon RX 5500M, layers 2-15 -> AMD Radeon Graphics
[vulkan] AMD Radeon RX 5500M: 279.54 MiB weights of 4.00 GiB, 2 layers
[vulkan] AMD Radeon RX 5500M: 3.73 GiB free after weights — room for the full
         131072-token context in F16 KV for its 2 layers
[vulkan] AMD Radeon Graphics: 483.27 MiB weights of 21.06 GiB, 14 layers
[vulkan] AMD Radeon Graphics: 20.59 GiB free after weights — room for the full
         131072-token context in F16 KV for its 14 layers
[vulkan] a split model keeps its per-layer GPU work — fused attention, fused FFN,
         the device-side KV cache — but gives up the whole-step decode submission,
         which cannot span devices, and the hidden state crosses the bus 1 time
         per token. It buys capacity, not speed.
```

The **free after weights** line is per device and is the one to read before a
long-context run. A device's share of the KV cache is not its share of the
layers — `kv_dim` varies down a model's depth, and a device holding a quarter
of the layers can be holding half the cache — so the layer counts above cannot
be turned into this number by hand.

When the plan gives a device more than it has, that is said outright rather
than left to be inferred from two figures that happen not to fit:

```
[vulkan] AMD Radeon RX 5500M: 5.49 GiB weights of 4.00 GiB, 36 layers
[vulkan] AMD Radeon RX 5500M: 0 B free after weights — about 0 tokens of F16 KV
         for its 36 layers
[vulkan] AMD Radeon RX 5500M: the weights placed here are 1.49 GiB larger than
         the device — the driver will page them on every token. Give this device
         a smaller share (device_split = <ratios>) or add a device.
```

That is gemma-4-12B at `--device-split 3,1` on a 4 GiB card, and it is worth
recognising, because the throughput it produces looks like a slow engine rather
than a placement to change.

**A split model is slower**, though not as much as it once was. Work scoped
to a single layer — fused attention, the fused FFN chain, the device-side
KV cache — runs on the card that layer's weights are on. What a split gives
up is the work that _spans_ layers: the whole-step decode submission, which
records every layer into one command buffer and takes a decode step from
about 37 GPU submissions down to one. That cannot span devices.

Measured on this project's dev machine, release build, a 0.5B model split
3:1 over two GPUs: **21.2 tok/s split against 41.8 unsplit** — and 12.1
with the split's GPU paths disabled, so they are worth about **+75%**. What
remains is the second device's own speed and one hand-off per boundary.

That applies to the llama, phi, mistral and gemma families — measured at
+47% to +75% on the first three, with identical output. The one exclusion
is **gemma models with per-layer embeddings** (gemma-3n / `E2B`), which
take the slower path when split; dense gemma-4 is unaffected.

What a split buys is **capacity**: a model larger than any single card runs
at all, rather than the driver paging VRAM on every token.

A split mixture-of-experts model runs its routed experts on the host.
`nemochonk` is the exception: for a long prompt, the routed experts of every
layer are streamed to the first card, whichever device the layer is on
(`ORANGU_EXPERT_GEMM_TOKENS`).

That is why `off` is the default and why `auto` splits only when the model
does not fit. If a model fits one card, put it on one card.

Two things worth knowing before reaching for `all`:

- **Shares follow reported memory**, and an integrated GPU reports the
  machine's whole system RAM. On a laptop with a 4 GiB discrete card beside
  an iGPU claiming 21 GiB, `all` puts most of the model on the _slower_
  device. What that costs depends on the model, and the range is wide: on a
  0.5B, `all` gave 18.5 tok/s against 20.3 for `--device-split 3,1` — about
  **10%**. On Llama-3.2-1B the same comparison was 24.2 against 35.2 — **45%**,
  because `all` had put 14 of 16 layers on the integrated card. Explicit
  proportions are the answer if you want that back; the default is left alone
  because one machine's ratio is not a throughput model for anyone else's.
  Read the per-device lines above to see where the layers actually went — and
  the server now says so itself: when the largest share lands on an integrated
  device while a discrete one is present, it prints a line naming both.

    **The gap widens with concurrency**, which the single-stream figures above
    understate. On Qwen2.5-Coder-0.5B, `all` (4 layers discrete, 20 integrated)
    against an explicit `20,4`:

    |           | `device_split = all` | `device_split = 20,4` |          |
    | :-------- | -------------------: | --------------------: | -------: |
    | 1 stream  |           22.7 tok/s |            31.7 tok/s |     1.4x |
    | 4 streams |           46.8 tok/s |            92.2 tok/s | **2.0x** |

    The reason is that the integrated card is the bottleneck stage, and at one
    stream it is only partly loaded; adding streams saturates it sooner than it
    saturates the discrete card. So the worse the placement, the more concurrency
    costs you.

- **Layers are handed out in contiguous runs**, never interleaved, so the
  hidden state crosses the bus once per boundary — twice for three devices,
  not once per layer.

A model that fits its card with no room for even 2048 tokens of context could not
serve a prompt, so with nothing asked for it is treated as one that does not fit:
layers move to the host until there is room, as `device_split = cpu` does. Setting
`device_split` or `context` yourself takes that decision over. On a small card this
can be slower than running on the CPU alone, so compare with `backend = cpu`.

On a split model a verify runs on the host, so speculation skips any step whose rows
are still on the devices, and that step decodes as usual.

#### Overflowing onto the CPU

`device_split = cpu` is the one mode that is a _fill_ rather than a share,
and it has to be: the host's budget is system RAM, so giving it a
proportional share would hand it most of the model. Instead each device
takes as many layers as fit and the CPU takes what is left:

```
[cpu] AMD Ryzen 7 4800H [8 cores / 16 threads, AVX2, 62.19 GiB RAM, 16 worker threads (default)] — overflow tier
[vulkan] split: layers 0-1 -> AMD Radeon RX 5500M, layers 2-47 -> AMD Radeon Graphics, layers 48-92 -> AMD Ryzen 7 4800H
[vulkan] AMD Radeon RX 5500M: 3.10 GiB weights of 4.00 GiB, 2 layers
[vulkan] AMD Radeon Graphics: 16.68 GiB weights of 21.06 GiB, 46 layers
[vulkan] AMD Ryzen 7 4800H: 16.28 GiB weights, 45 layers
```

That is a 36 GiB model placed on a machine whose largest card is 4 GiB —
which without this would have run entirely on the GPU with the driver
paging VRAM on every token.

Each device is filled to **80% of its memory**, leaving the rest for the KV
cache and the compute buffers, and the first device is charged for the
token embeddings and `lm_head` as well as its layers (they always live
there). The 80% is a heuristic and the only one here: the KV cache cannot be
sized until the model is built, and the model cannot be built until
placement is decided. Explicit proportions set the boundary exactly if you
would rather do it by hand.

A device has to earn its layers in this mode. Before the fill, one of the
model's own largest layer linears is timed at one token — the width a
decode runs at — on each device and on the CPU, and a device slower than
the CPU gets no layers: the host runs them instead. An integrated GPU
reads the same memory the CPU does, so on a model whose experts already
run on the host it can lose outright, and its layers would only add a
device boundary to every token. Each verdict is logged:

```
[split] blk.N.<tensor> x 1 token: <device> … ms, cpu … ms — layers may go there
[split] blk.N.<tensor> x 1 token: <device> … ms, cpu … ms — no layers there, the CPU takes them
```

An explicit ratio is honoured as given, without the timing.

Only the `wgpu` backends (`vulkan`, `metal`, `dx12`) can be split. Asking
for a split on `cpu`/`cuda`/`opencl`/`rocm` is a startup error naming the
limitation rather than a silent single-device run. Because every device in
a split comes from one API's own enumeration, a model can never be spread
across two vendors' kernels — which would make its output depend on which
layers landed where.

`GET /props` reports the split under `gpu`: the per-device layer counts,
weights and capacities, and how many boundary crossings a token costs.

`ORANGU_NO_SPLIT_FUSION=1` puts a split model's per-layer work back on the
CPU — the behaviour splits had before per-layer fusion existed. It is there
so the change can be measured from one binary, and as an escape hatch if a
driver turns out to dislike two devices recording fused chains at once.

### Expert tiers

A mixture-of-experts model is mostly experts, and orangu keeps them in host
memory: routed expert tensors have no GPU path at all, which is why the
footprint above reports a 20 GiB MoE model as 2.26 GiB on a 4 GiB card. A
hot subset is kept in owned RAM under a byte budget by orangu's own
residency tier, which learns a routing profile that survives a restart.

The obvious next step is a _device_ expert tier — hot experts in spare
VRAM. Whether that is worth anything depends entirely on how much of the
routing it would actually serve, so on a MoE model a GPU backend prints
what such a tier would hold:

```
[vulkan] a device expert tier in the free VRAM would hold 1531 of 30720 experts (5.0%, 893.19 MiB)
[vulkan] no routing profile, so that is also its expected hit rate — a tier filled
         by heat serves far more traffic than one filled by size
[vulkan] projection only: experts run on the CPU, and no tier is active.
```

`ORANGU_GPU_EXPERTS=1` routes routed-expert matmuls to the GPU, batching
them across experts. On this project's dev machine that measured **~1.55×
faster** than the CPU path on a 35B-A3B model — but only _with_ the
batching; one dispatch per expert is 1.5× _slower_.

The tier is **bounded**: half the device's free memory after the dense
weights, chosen up front, with everything else staying on the host path.
Startup says what it holds — `expert tier: 15978 of 30720 experts on device
(9.40 GiB)`.

The set is filled from a routing profile when `ORANGU_EXPERT_USAGE` names
one, and by size otherwise — the startup line says which.

Still off by default: every measurement so far is on an integrated GPU
whose memory is system RAM, gemma's MoE is not converted, and the profile
path has not been exercised end to end.

**The tier itself is a projection, not a feature.** No device expert tier
runs today.
The lines exist because the alternative is that "would a VRAM expert tier
help on this machine?" can only be answered by building one first — and the
answer above (5% of a 4 GiB card, on a 20 GiB model) is one an operator can
act on without waiting for that.

Read it as a floor. It assumes no routing profile, so every expert is
equally likely and coverage equals the share of experts held. With a real
profile a small tier serves disproportionately more traffic: colibri, whose
design this follows, measured the same 150 GB tier at 0.94–1.64 tok/s
filled hottest-first against 0.29 tok/s filled without routing heat.

Two things a large coverage number would _not_ settle, and which is why
orangu is not building this on the strength of the projection alone:

- an expert matmul dispatched per expert per layer is a GPU round trip per
  expert per layer, which has to be batched to be worth anything;
- orangu's host expert path is a tuned AVX2/rayon matmul, and colibri's own
  conclusion is that a GPU expert tier "earns its VRAM only when the CPU is
  the weak link".

### When the GPU device is lost

A graphics driver can reset the device out from under a running process —
a GPU hang, a compositor crash, `amdgpu` recovering a wedged queue. Vulkan
(and Metal) surface this as a _lost device_: every buffer map, poll, and
submission on it fails from then on, and the API offers no way to
re-create it in place. The weights uploaded to that device are gone with
it, and no request in flight can finish correctly.

`orangu-server` treats it as exactly that — a fault it cannot repair, and
one that a fresh process does not have. It is detected however the graphics
API reports it: as an error where `wgpu` returns one, and otherwise from
`wgpu`'s own fatal panic, which is what `Device::poll` raises instead of
returning:

1. The request that hit it is failed with one sentence: _"the server lost
   its GPU device (the graphics driver reset it) and is restarting; retry
   in a moment"_. No panic text, no backtrace.
2. The real detail — which readback was in flight, the driver's own error
   — is written to `orangu-server`'s own log, which is where a diagnosis is
   made. Check `dmesg` there too; a device is rarely lost without the
   kernel saying why.
3. The process exits with status `75` (`EX_TEMPFAIL`, "retry later") about
   two seconds later, once that error has reached the client.

What causes it here is worth knowing, because it is preventable rather than
random. The reset is a **job timeout**: `amdgpu` gives a submission ~10
seconds on the ring, and one that stops finishing in time gets the ring reset
with this process named as the guilty context — `radv/amdgpu: The CS has been
cancelled because the context is lost` in the log.

`orangu-server` therefore feeds a prompt to the model in chunks. A chunk is
bounded by **time**, not just by token count, because the two are not
proportional: a prefill chunk attends over everything before it, so the cost of
a token climbs with how deep into the prompt it is. Measured on a 4 GiB
RX 5500M, a fixed 512-token chunk took

| position |                chunk time |
| -------: | ------------------------: |
|      512 |                     2.3 s |
|    3 584 |                     5.1 s |
|    6 656 |                **10.1 s** |
|    7 680 | **11.7 s** → device reset |

so a token-count limit alone stops protecting anything past a few thousand
tokens. Each chunk is now timed, and the next one is scaled by the rate just
measured to hold roughly `ORANGU_PREFILL_CHUNK_MS` (default 3000) per
submission; `ORANGU_PREFILL_BATCH` (512 here) remains the ceiling. A prompt
opens with a small probe chunk rather than a full-width one, since nothing
knows the machine's cost curve in advance and a full-width chunk at a deep
position is exactly the submission that hangs.

All of that is about a device that can be reset out from under a submission,
and it applies only where there is one. **Where there is not — the CPU
backend — the timing is dropped and the width is flat**, because the quotient
the sizer adapts on is a per-token rate only while the model is in RAM. When
weights stream from disk, a pass costs about the same whatever it contains, so
a narrow chunk reports a huge apparent rate and the next chunk shrinks to
match; the fixed cost is then paid again over fewer tokens. That does not
converge to something slow, it collapses: a 1,016-token prompt reached the
16-token floor on the first chunk and read a 1.23 GiB model **63.8 times**,
prefilling at 0.8 tok/s where one pass manages 45.7.

The flat width itself is then chosen from residency, because the two regimes
disagree. Resident, a narrow chunk is both faster and smaller — 10.6% faster
at 8,001 tokens across three interleaved pairs, and 1,988 MB peak against
2,967 — since a smaller working set pages less. Streamed, every extra pass
re-reads what is not cached, and one pass wins by a factor: 1.29 GiB against
4.97. So a resident model keeps the narrow width and a streamed one takes the
whole prompt in a single pass. Setting `ORANGU_PREFILL_BATCH` fixes the width
in either case.

On the same card, a 48 000-token prompt that previously reset the device at
position 7 680 now completes in 163 chunks with a slowest submission of 3.3 s,
the width falling 512 → 382 → 297 → 239 → 192 as the context grows. Prefill
throughput at ordinary prompt lengths is unchanged (227 / 201 / 164 tok/s at
4k / 8k / 16k, against 229 / 209 / 161 before).

If you still see resets, lower `ORANGU_PREFILL_CHUNK_MS`.

**An embeddings input runs through the same chunks.** `/v1/embeddings` feeds
the text in chunks sized by the same sizer, each attending over the positions
before it through a KV cache, so a long input to a causal embedding model
(the Qwen3 embedding family, served by the llama-family architecture) stays
under the timeout exactly as a prompt does: on the card measured above,
Qwen3-Embedding-0.6B embeds 23 000 tokens, where a single pass resets the
device at 8 192. A **bidirectional** model — `gemma-embedding` and
`gemma-embedding2` (embeddinggemma), every token attending to every other —
cannot be split without changing its vectors, so it runs in one pass, with
a full-context mirror on its sliding-window layers too.

Under `orangu-coordinator` that is the whole recovery: it restarts a
profile whose `orangu-server` has stopped on the very next request, so the
model comes back on a working device at full speed, and a request that was
in flight during the swap is retried once rather than failed (see the
Coordinator chapter). Run standalone, `orangu-server` needs a supervisor —
systemd's `Restart=on-failure`, a container restart policy, or a shell
loop — to come back on its own.

Earlier versions had no such handling: a lost device surfaced as a Rust
panic and backtrace _as the reply text_, and the process stayed up with a
dead GPU, so every request after it failed the same way.

## Web UI

Add a `[web]` section to the config (or answer `Add web console` in
`--init`) and visit `http://<host>:<port>/` for a small built-in chat UI:
an input box, a scrolling transcript, a **New Chat** button, and a
**History** button that lists previous chat sessions — sessions with no
messages in them are left out, so History only ever shows conversations
that actually happened. It's a plain server-rendered HTML/CSS/JS page (no
build step, no WASM) served by the same binary — a chat turn calls
straight into the model in process, never making an HTTP hop to the
API's own `port`.

Each assistant reply is rendered from markdown to HTML server-side,
including syntax-highlighted fenced code blocks.

### Code blocks

Every fenced code block carries a footer at its lower right — the file
name, a **copy** button and a **download** button, in the same place and the
same dimmed style as the controls under a finished answer. They copy or save
that block, and only that block, whole, so a reply containing four files
takes four clicks instead of four hand-made selections over a scrolling
code window. A finished HTML page or SVG picture has a **preview** button as
well.

The name is taken from the reply itself where the model gave one, in this
order:

1. The fence's info string, in any of the three forms models use:

    ````
    ```rust src/main.rs
    ```rust:src/main.rs
    ```rust title="src/main.rs"
    ````

    A fence that is _only_ a file name (` ```Makefile `,
    ` ```main.rs `) counts too.

2. The block's first line, when it is a comment holding nothing but a
   name — `// src/lib.rs`, `# File: app/models.py`,
   `<!-- index.html -->`, `/* main.c */`.

3. Failing both, a generated `orangu-snippet-<n>.<ext>`, numbered by the
   block's position in the reply and extended from the fence's language
   (`rust` saves as `.rs`, `python` as `.py`). A language the highlighter
   doesn't know is used as its own extension where it reads like one, and
   `.txt` otherwise.

Only the file name is kept, never a directory — the browser saves into
your download directory regardless — and a candidate that isn't plainly a
file name is turned down in favour of the generated one, so an ordinary
explanatory comment on line one costs nothing.

#### Copying

**Copy** on a code block puts its text on the clipboard as it is on screen,
the licence header below included. **Copy** in an answer's footer, beside its
save control, takes the whole answer as the Markdown the model wrote, without
its thinking and without licence headers. The icon turns into a check mark
for a moment once the text is on the clipboard, and into a cross when the
browser refused.

Both also work when the console is opened over plain HTTP from another
machine, where browsers withhold their clipboard interface from a page.

#### Previewing a page or a picture

The eye on an HTML or SVG block shows the page or picture in place of its
source; clicking it again brings the source back and stops the page. Drag the
preview's lower right corner to make it taller. Copy and download keep acting
on the source.

A block has the button when it is tagged `html` or `svg`, when its name ends
in `.html`, `.htm`, `.xhtml` or `.svg`, or when an untagged or `xml` fence
starts as an HTML page or an SVG picture does. It appears once the whole
answer is complete, and not on a block the answer was cut off in.

A preview runs the page's own scripts, but shut in:

- It cannot reach the console: not its page, its session or its API
- It cannot load anything over the network or send anything out, submit a
  form, open a window or go to another address. A page that takes a script,
  a style sheet, a font or a picture from the web shows without it;
  what is written into the page itself, `data:` pictures included, works.
  WebRTC and frames inside the page are switched off for the same reason
- It has no storage of its own, so a page that depends on `localStorage`
  fails there

To see such a page in full, download it and open the file.

#### The licence header

Every code block is shown with **the workspace's own licence** at the top of
it, written as a comment in that block's own language — in the block itself,
highlighted and selectable like the rest of the code, so what the copy and
download buttons give you is exactly what is on screen:

```rust
// Copyright (C) 2026 Jane Roe
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
...
```

The licence and the copyright holder are read from the tree this server was
rooted at (`-w`/`--workspace`) when it started: its `Cargo.toml`,
`pyproject.toml` or `package.json` `license` field, or failing that its
`LICENSE`/`COPYING` file. A workspace whose licence cannot be established —
none declared, one this server has no header for, or a dual licence such as
`MIT OR Apache-2.0`, where which of the two a header should name is the
project's choice and not this server's — gets **no header at all**, and the
block is shown exactly as the model wrote it.

The licence text is compiled into the binary as a string, not read from a
file beside it — there is nothing to install, nothing to go missing, and
nothing a running server can be pointed at. Changing the licence, or the
copyright holder on it, means changing that string and rebuilding. `<YEAR>`
in it is filled in when the message is rendered, not when the server was
built, so a console left running over New Year's Eve keeps writing the
right year.

The comment syntax follows the file name — `//` for Rust and C-family
languages, `#` for shells and configuration formats, `--` for SQL and Lua,
`;;` for Lisps, `%` for TeX and Erlang, `REM` for batch files, and a
delimited `<!-- -->`, `/* */` or `(* *)` block for languages with no line
comment at all. A shebang or an XML declaration keeps the first line; the
licence goes directly beneath it.

This is the same header, from the same place, that `orangu`'s `create_file`
tool puts on a file it generates — see **Licence headers** in the Tools
chapter.

The reply as the model wrote it is untouched: the licence is added when the
message is rendered, so the text stored in the session, replayed as context
on the next turn, copied by the answer's **Copy** and written by **Save as
Markdown** stays exactly what came out of the model.

A block whose comment syntax isn't known is shown with **no** header rather
than a guessed one — `.json` and `.csv` have no comments to put it in, and
an extension like `.m` (Objective-C or MATLAB, depending) has two
incompatible answers. That is also what an untagged fence gets, since its
generated `.txt` name says nothing about the language: tagging the fence is
what earns the header.

### Diagrams

A fenced code block tagged `mermaid` (or `mmd`) is drawn as a diagram
instead of printed as code:

````
```mermaid
flowchart TD
    A[Start] --> B{Is it working?}
    B -->|Yes| C[Ship it]
    B -->|No| D[Debug]
    D --> B
```
````

All of [Mermaid](https://mermaid.js.org/)'s diagram families are
supported — flowcharts, sequence, class, state, ER, Gantt, pie, mindmap,
gitgraph, journey, timeline, quadrant, sankey, xychart, block,
requirement, C4, packet, radar, and treemap.

Drawing happens on the server, in Rust, with no browser, Node, or network
access involved, so diagrams work on a fully offline machine like the rest
of the console. They follow the light/dark theme toggle, and each diagram
carries a collapsed **Diagram source** disclosure holding the Mermaid text
the model wrote; the copy button under the diagram takes that text.

A diagram doesn't have to be tagged. An **untagged** fence whose first line
is a Mermaid header — models don't always add the tag — is drawn too. A
fence tagged as something else is left alone: if the model said `bash`,
you get `bash`, even when the contents would parse as a diagram.

PlantUML source is supported with `plantuml`, `puml`, or `pu` fences:

````
```plantuml
@startuml
actor User
participant API
database Store
User -> API: Save document
API -> Store: INSERT
Store --> API: OK
API --> User: Saved
@enduml
```
````

This is a clean-room Rust implementation: it does not download PlantUML,
start Java, invoke Graphviz, or contact a rendering server. The current
compatibility surface covers sequence diagrams (participants, messages,
notes and groups), class/object/interface diagrams (members, aliases and UML
relationships), component/deployment/use-case/state graphs, and modern
activity syntax. Cosmetic `skinparam` and direction hints are accepted where
they do not change topology. Unsupported structural syntax stays an ordinary
code block, so the console never substitutes an incomplete picture.

| Syntax family                                                                                                     | Status                                             |
| ----------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| Sequence: participants, aliases, messages, notes, `alt`/`opt`/`loop` groups                                       | Supported                                          |
| Class, object and interface declarations; members and common UML relationships                                    | Supported                                          |
| Component, deployment, use-case and state graphs                                                                  | Supported                                          |
| Activity: `start`/`stop`, actions, branches, `while` and `repeat` loops                                           | Supported                                          |
| Simple cosmetic `skinparam` blocks and layout direction hints                                                     | Accepted when they do not alter diagram topology   |
| Nested packages/components, multiline titles, stereotypes, activation bars, rich notes and common arrow modifiers | Supported                                          |
| Gantt, mindmap/WBS, timing, JSON/YAML, Salt and preprocessing/includes                                            | Not supported (planned as separate follow-up work) |

PlantUML diagrams provide both SVG and PNG downloads. Both formats are made
locally from the same layout and have light and dark variants. They are
served from the console's in-memory diagram cache rather than embedded in
streamed HTML or attachment JSON. Untagged
PlantUML is recognised only by a leading `@startuml` and closing `@enduml`;
the explicit guards keep prose containing `A -> B` from becoming a diagram.

### Diagrams in attached files

Diagrams are also detected in files you attach, and drawn under that
message's file chips. Two shapes are recognised:

- **A file that is one diagram** — a `.mmd`/`.mermaid` or `.puml` export, or
  a plain text file holding nothing but diagram source. There is no fence to
  go on, so this is recognised from the diagram guards/header itself.
- **A document containing diagrams** — a Markdown design doc with
  ` ```mermaid ` or ` ```plantuml ` blocks in it. Untagged
  blocks are checked the same way replies are; blocks tagged as another
  language are left alone.

Each attached file the server could read becomes an expandable chip: click
it to see what was actually sent to the model — any diagrams as pictures,
then the extracted text itself. It starts collapsed, so a message stays
readable no matter how large the file was.

A file nothing could be read from — a binary, or a format with no text
extractor — stays a plain chip with no expand control, since there would
be nothing behind it.

This matters because an attachment is otherwise invisible to you: its text
goes to the model, and the message shows only the file's name and size.
What you attached would have been the one part of your own message you
couldn't see.

Content appears as soon as the file is sent — you don't need to reload —
and comes back on a later visit through **History**. Up to 32 diagrams are
drawn per file; a document with more says so rather than quietly showing
only the first few.

Diagrams are left-aligned and scaled to fit the message. Real diagrams run
large — an ER diagram with a dozen entities is around 2700 pixels wide,
several times a message's width — so each one carries a **download**
button, the same save icon an answer has, giving you the SVG at full
resolution (and PNG for PlantUML). The button saves the variant matching your
current theme, and the file is the exact diagram on screen.

### Diagrams in the answer

Ask a model to render an attached diagram and it will typically explain it
in words rather than reproducing the Mermaid — the explanation is useful,
but on its own it leaves you without the picture. So when an answer holds
no diagram of its own, the diagrams from that turn's attachments are shown
beneath it, at full size, each captioned with the file it came from. You
get the explanation and then the picture.

If the model _does_ write a Mermaid or PlantUML block, that is what you see and
nothing is added — the answer is never second-guessed or duplicated. The
caption exists so a picture drawn from your file never reads as one the
model produced, and the reply's saved text stays exactly what the model
wrote, which is also what **Save as Markdown** and the next turn's context
see.

While a reply is streaming in, the **Send** button becomes a **Stop** (×)
button; clicking it cancels the request, at the next token, or at the end
of the prompt chunk in progress while the prompt is being read. Whatever
text had already
streamed in stays on screen, marked as stopped, but since the turn never
reached completion it isn't saved — a stopped reply won't reappear if you
reload or revisit it from **History**.

### Keyboard shortcuts

`?` (outside a text box) lists them. On a Mac they use `⌘` where others use
`Ctrl`, and none of them is a key the browser keeps for itself:

| Key | Action |
| :-- | :-- |
| `Ctrl+Shift+O` | New chat |
| `Ctrl+K` | Search chats: opens History with the cursor in its search box |
| `Ctrl+B` | Show or hide History |
| `Ctrl+.` | This chat's settings (the **Chat** tab of **Settings**) |
| `/` | Put the cursor in the message box |
| `↑` | In an empty message box: edit the last question |
| `Esc` | Stop the answer being written, or cancel a recording; with a window or dropdown open, close it instead |
| `?` | The list of shortcuts |

The buttons with a shortcut name it in their tooltip.

### On a phone

The console works on a phone's browser, for example to chat with the model on
a home machine from elsewhere in the house. Below 700 pixels wide it becomes a
single column: answers take the full width, **History** fills the screen
under the top bar, **Settings** takes the whole screen with
its sections as a row of tabs, and the Models, MCP and Workers tables show
each row as a card. On a touch screen every button is at least 44 pixels
across, and the input stays above the on-screen keyboard.

Another machine reaches the console only when it has a password — see
**Signing in** above. The phone then opens `http://<the server's address>:8200`.

The console can be installed as an app: the browser's **Add to Home Screen**
(or **Install**) puts it on the home screen with its own icon, opening without
the browser's bars. It is the same page, so the server has to be reachable,
as for the browser.

### Answer statistics and the context gauge

Under each answer, its footer gives the rate it was written at, how many
tokens it took and how long. Clicking the token count opens a line under the
footer with the rest: how many tokens of the conversation were read for it
(and how many of those a cache already held), how long until the first token,
the rate, and the time in all. The figures are kept with the chat, so a
reloaded or reopened chat shows them too.

Once the chat has an answer, the input's lower right corner shows how much of
the model's context the conversation fills, for example `ctx 2.3k/131k`: the
last answer's prompt and output against the context one request gets. From
80% it turns red, as a sign to start a new chat before the model runs out of
room.

### Editing a question and regenerating an answer

The last question and its answer carry two small buttons:

- **Edit** (the pencil under the question) turns it into a text box with its
  wording. **Send** (or `Enter`; `Shift+Enter` for a new line) answers the new
  wording in place of the old; **Cancel** (or `Esc`) leaves it as it was. Files
  attached to the question stay attached
- **Regenerate** (the circular arrow under the answer) answers the same
  question again

Neither throws the earlier version away. Once the last turn has more than one
version, its answer shows `‹ 2/3 ›`: the arrows switch between them, question
and answer together, and the version shown is the one the next question
follows on from. Sending a new question keeps the version on screen and drops
the others — only the last turn has versions. Stopping an edit or a
regeneration before it finishes leaves the turn as it was.

### Tools in a chat

A chat's model can download files from the web and clone Git repositories,
and read what it fetched. It is offered six tools, the same as `orangu`'s
tools of those names (see the *Tools* chapter): `download_url`, `git_clone`,
`fetch_url`, `show_file`, `list_directory` and `search_text`.

Everything a chat fetches goes in its own download area,
`orangu-<SESSION_ID>` in the system's temporary directory
(`/tmp/orangu-<SESSION_ID>` on Linux), and its reading tools look nowhere
else. Deleting the chat, or **Clear all**, deletes its area too.

Each call is shown in the answer as one line naming the tool, what it was
given and where the result went, or why it failed, and the model goes on
from the result. A turn makes at most eight rounds of calls; the answer
after the eighth stands on what it has.

The tools are declared through the model's chat template, and its calls
are read back in the syntax the template teaches. A model whose template
renders no tools is offered none it can see, and answers as before.

### Chat settings

The **Chat** tab of **Settings** (or `Ctrl+.`) holds this chat's own
settings, used from its next message on:

- **Model** — who answers this chat: the server's model, or a virtual model with
  its data (see the *Virtual models* chapter); shown when there is one
- **System prompt** — sent ahead of the conversation on every turn of the chat
- **Temperature**, **Top P**, **Min P** — how the answer is sampled
- **Max tokens** — the longest an answer may be

An empty field takes the server's default, shown in it in grey. The
dialog's **Save** keeps the settings with the chat, so they are still there
after a reload or when the chat is reopened from **History**; a new chat
starts from the defaults, and **Reset** empties the fields. The tab's icon is
coloured while the chat has settings of its own. They apply to a language
model; picture, clip and speech models keep their own settings in the
**Image**, **Video** and **Audio** tabs.

**Preset** fills the sampling fields: **Precise** (temperature 0.2) and
**Creative** (temperature 1.1) are built in, and **Save as…** keeps the
fields as a named preset of your own (the model and the system prompt are not
part of a preset). Your presets are kept in this browser; **Delete** forgets the
selected one.

Chat sessions persist as one directory per session at
`~/.orangu/server/sessions/<uuid>/chat.json`, so **History** survives a
restart.

History finds, renames and moves chats as well:

- The box at the top searches the chats' titles and messages as you type; a
  chat found by its messages shows the words around the match
- The pencil on a row renames the chat: `Enter` (or clicking elsewhere) keeps
  the new title, `Esc` the old one. A renamed chat keeps its title from then on
- The download arrow on a row exports the chat as **Markdown**, to read or
  share, or as **JSON**, which includes its pictures and can be brought back
- **Import…** in the footer adds a chat exported as JSON, on this server or
  another, as a new chat

History can clean them up too: each row carries a **cross** that deletes
that one chat, and the dropdown's footer a small **Clear all** that deletes
every one. Both confirm first, and neither is gated by `[web].delete` —
that switch is about models, files on disk something else put there, while
a chat session is the console's own scratch data. Deleting the chat
currently on screen starts a fresh empty one in its place; the dropdown
stays open, so several can be cleared in a row.

## Image generation

This section is the reference; the _Image generation_ chapter that
follows _Building a model_ is the walk-through — what to download, how
to start, what the console's settings do.

`orangu-server` also serves **Qwen-Image**, a text-to-image model, from the
same GGUF inventory: a file whose `general.architecture` is `qwen_image`
(e.g. `unsloth/Qwen-Image-2512-GGUF`, `list`'s `Yes (qwen_image)`). Point
the server at it exactly as at a language model — `orangu-server 16`, or
`model = unsloth/Qwen-Image-2512-GGUF:Q4_K_M` — and every chat turn is
answered with a picture instead of text.

**Qwen-Image 2.1** — the recommended model — is served the same way:
`unsloth/Qwen-Image-2.1-GGUF` (`list`'s `Yes (qwen_image_2_1)`), whose
GGUFs carry no metadata at all and are recognised by their tensors. It is
a 7-billion-parameter single-stream transformer that draws with an alpha
channel, and it has its own two companions, found the same way as below:

- **The text encoder** — Qwen3-VL-8B-Instruct, a `qwen3vl` GGUF of width
  4096 (any quantization; `download` fetches
  `unsloth/Qwen3-VL-8B-Instruct-GGUF:UD-Q4_K_XL`, and an embedding model
  of the same shape is never picked). The transformer reads its last
  layer _before_ the final norm.
- **The VAE** — `vae/qwen_image_2.1_vae_bf16.safetensors` from
  `unsloth/Qwen-Image-2.1-FP8` (the same file as
  `Comfy-Org/Qwen-Image-2.1`'s): RGBA, 64 latent channels at a sixteenth
  of the picture's side. Qwen-Image's VAE does not fit it.
- **The vision projector** — an `mmproj-*.gguf` from
  `unsloth/Qwen3-VL-8B-Instruct-GGUF` (`download` of the encoder brings
  the one matching its quantization; `mmproj-F16.gguf` is fetched when the
  encoder is there without one). With it, a picture attached to a request
  is **edited**: the encoder reads it with the prompt (through its vision
  tower, `engine::image::qwen3vl`), and its latents stand in the
  transformer's prompt where the encoder read it. Found beside the text
  encoder first; `vision = <path>` names one, `vision = none` turns
  editing off (an attachment is then a starting point, as for
  Qwen-Image).

There is no adapter for 2.1 (`image_lora = auto` finds none; naming one is
an error), and none is needed: its release settings — the defaults when
the config leaves them out — are forty steps without guidance. It draws
in 32-pixel units, up to 2048 × 2048 (see **Picture sizes** below).
`orangu-server download unsloth/Qwen-Image-2.1-GGUF:Q4_K_M`
fetches the three files.

**FLUX.2 [klein] 4B** is served the same way: `unsloth/FLUX.2-klein-base-4B-GGUF`
(`list`'s `Yes (flux2_klein)`). Its GGUFs say `flux`, FLUX.1's name, and are
recognised by their tensors (global modulation, no guidance embedder — a
FLUX.1 or FLUX.2 [dev] file stays `No (flux)`). It is a 4-billion-parameter
transformer of five dual-stream and twenty single-stream blocks
(`engine::image::flux2`), with two companions found the same way:

- **The text encoder** — Qwen3-4B, a `qwen3` GGUF of width 2560 (any
  quantization; `download` fetches `unsloth/Qwen3-4B-GGUF:Q8_0`, and an
  embedding model of the same shape is never picked). The prompt is put in
  the Qwen3 chat template, padded or cut to 512 tokens, and the
  transformer reads layers 9, 18 and 27 side by side; the padding stays in
  what it attends to, as the reference pipeline hands it over.
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `black-forest-labs/FLUX.2-klein-base-4B` (or ComfyUI's
  `flux2-vae.safetensors`, in the original naming): 32 latent channels at
  an eighth of the picture, normalised by the VAE's own batch statistics.

Its release settings are fifty steps at guidance 4 for the `base`
checkpoint, four without guidance for a step-distilled [klein] (a file
without `base` in its name); it draws in 16-pixel units, up to
2048 × 2048; a blank negative prompt is the empty one. There is no adapter and no editing: an attached
picture is a starting point. `orangu-server download
unsloth/FLUX.2-klein-base-4B-GGUF:Q4_K_M` fetches the three files.

**MOSS-Image** is served the same way: `unsloth/MOSS-Image-Base-GGUF`
(`list`'s `Yes (moss_image)`). It is a 5-billion-parameter single-stream
transformer of forty-two blocks sharing one timestep modulation, with a
two-block text refiner of its own (`engine::image::moss`), and two
companions found the same way:

- **The text encoder** — Qwen3.5-9B, a `qwen35` GGUF of width 4096 whose
  header names it Qwen3.5 (any quantization; `download` fetches
  `unsloth/Qwen3.5-9B-GGUF:Q8_0`). It is the server's language model,
  read for its final hidden states. The prompt is put in the Qwen3.5 chat
  template with an open thought, and every token of it conditions the
  picture.
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `OpenMOSS-Team/MOSS-Image-Base`: FLUX.2's encoder and latent statistics
  with a smaller decoder. A FLUX.2 VAE is used when it is missing.

Its release settings are fifty steps at guidance 3, the negative pass
skipping block 22; the schedule's levels are shifted by 5 and snapped to
the thousand it was trained at. It draws in 16-pixel units, up to
2048 × 2048; a blank negative prompt is the empty one. There is no adapter and no editing.
`orangu-server download unsloth/MOSS-Image-Base-GGUF:Q8_0` fetches the
three files.

**MiniMax-H3-Image** is served the same way:
`unsloth/MiniMax-H3-Image-GGUF` (`list`'s `Yes (minimax_h3_image)`; the
files say `hyvid`, and the picture model is told apart from MiniMax-H3's
video model by its missing audio input). It is a 33-billion-parameter
single-stream transformer of fifty blocks over `[text | picture]`, each
modulating text and picture tokens with their own `shift, scale, gate`
sets read off a tabulated time curve, with a two-block text refiner of
its own and an output head per distilled step (`engine::image::minimax_h3`),
and two companions found the same way:

- **The text encoder** — Qwen3-VL-32B-Instruct, a `qwen3vl` GGUF of width
  5120 whose header names the instruct model (any quantization;
  `download` fetches `unsloth/Qwen3-VL-32B-Instruct-GGUF:Q4_K_M`).
  MiniMax-H3's encoder is that model unchanged. The bare prompt, without
  a chat template, is read at the encoder's fiftieth layer.
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `MiniMaxAI/MiniMax-H3-Image`: 24 latent channels at 16 pixels a cell,
  decoded by a 24-block vision transformer in overlapping 256-pixel tiles
  (`engine::image::vae_h3`).

Its release settings are six steps without guidance on the schedule the
heads were distilled on; another step count resamples it and blends the
heads. It draws in 32-pixel units, from 512 × 512 up to 4096 × 4096.
There is no adapter, and an attached
picture is refused: the VAE is published without an encoder.
`orangu-server download unsloth/MiniMax-H3-Image-GGUF:UD-Q4_K_XL` fetches
the three files.

Everything below applies to every picture model except where it names
Qwen-Image's own files.

A `qwen_image` file is one third of the model, and the other two thirds
are found beside it in the models directory:

- **The text encoder** — Qwen2.5-VL-7B-Instruct, a `qwen2vl` GGUF (any
  quantization; `unsloth/Qwen2.5-VL-7B-Instruct-GGUF`). The picture is
  conditioned on this model's hidden states, so it is loaded as the
  server's language model through the ordinary path: `/v1/embeddings`
  still works, and `list` shows it as a model of its own that can be
  served alone.
- **The VAE** — `qwen_image_vae.safetensors` from
  `Comfy-Org/Qwen-Image_ComfyUI`, the same file ComfyUI and
  stable-diffusion.cpp use. Nobody publishes it as GGUF, so the server
  reads the `safetensors` as published. It is recognised by its tensors,
  not its name.
- **The Lightning adapter** — `Qwen-Image-2512-Lightning-8steps-V1.0-bf16.
safetensors` from `lightx2v/Qwen-Image-2512-Lightning`, the publishers'
  step distillation of the model. Not strictly a third of it — the base
  model draws without it — but what the server serves by default, since
  the base model's own fifty guided steps are hours on a CPU; see _Eight
  steps instead of fifty_ below.

`orangu-server download unsloth/Qwen-Image-2512-GGUF:Q4_K_M` fetches all
four, skipping a companion the directory already holds — a second
quantization of the encoder is a choice, not a default. The web console's
model manager downloads the same way. Two keys name a companion explicitly
when the directory holds several, or when they live elsewhere:

```ini
[orangu-server]
model = unsloth/Qwen-Image-2512-GGUF:Q4_K_M
text_encoder = unsloth/Qwen2.5-VL-7B-Instruct-GGUF:Q8_0
vae = /srv/models/qwen_image_vae.safetensors
```

`text_encoder` takes the same kind of spec as `model`; `vae` a path,
absolute or relative to `models`. Left out, the largest text encoder under
`models` is used, and the first VAE found. The two are reported at
startup and on `/props` under `image`.

**The VAE runs in `int8` too.** Its convolutions are stored as `f32`; by
default the server encodes them as six-bit `Q6_K` at load (rows zero-padded
to the kernel's 256-wide blocks) and runs them against eight-bit
activations on the same kernel as the transformer, each pixel's window
gathered straight into the quantizer rather than laid out as a table
first — a decode three to four times faster on an `i8mm` core (512 px:
10.6 → 2.7 s; 1024 px: 35 → 16 s), the picture within a level or two of a
pixel of the exact one. `vae_precision = f32` keeps the exact path.

### Eight steps instead of fifty: `image_lora`

Qwen-Image needs fifty guided steps — a hundred transformer passes — for
a picture. Its publishers distil that into **Qwen-Image-Lightning**: a
low-rank adapter (a LoRA, 850 MB of `safetensors`) which, applied to the
same weights, makes a picture in 4 or 8 steps with guidance off. That is
twelve times fewer passes than the release settings, and the picture is,
if anything, cleaner. So it is the default: `download` of the model
fetches the 8-step file beside it, and a server with no `image_lora` key
serves the Lightning adapter it finds under `models` — the most steps
when there are several — at that many steps with guidance off:

```
[image] LoRA …/Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors (720 linears adapted; found under models — image_lora = none runs the base model)
[image] a picture at the defaults (1024x1024, 8 steps, guidance off) takes about 23 min here; image_size = 512x512 would be about 4 min
```

A models directory without the file gets the base model and a warning
naming the `download` that fetches the adapter. `image_lora = none` runs
the base model at its fifty guided steps by choice; `image_lora = <file>`
names another adapter — a path (absolute or relative to `models`) or the
`<user>/<repo>:<file>` reference `download` fetched — with the same
rule for the steps: a Lightning file's count and guidance off, anything
else Qwen-Image's settings, and `image_steps` / `image_cfg_scale` in the
file over either.

```sh
orangu-server download lightx2v/Qwen-Image-2512-Lightning:Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors
```

```ini
[orangu-server]
model = unsloth/Qwen-Image-2512-GGUF:Q4_K_M
image_lora = lightx2v/Qwen-Image-2512-Lightning:Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors
```

The adapter is read once at startup (`[image] LoRA … (720 linears
adapted)`) and, by default,
**merged into the weights** — each adapted linear dequantized, the
low-rank product added, and encoded again in its own type (`[image] LoRA
merged into the transformer's weights in 165 s` on the development
board) — so every pass then runs at the base model's speed. The merged
tensors are kept under `<models>/orangu-merged/`, keyed by both files'
identities, so the merge is paid once: the next start maps them in
seconds (`[image] LoRA merge read from …`). Delete the directory to
reclaim the space (8.6 GiB for this model); it is rebuilt on demand. The merge rounds the weights a second time; the picture is a
different, equally good one, not the same one nudged. `image_lora_merge =
no` applies the adapter in `f32` on every pass instead — exact, at a tenth
to a quarter of each pass on the CPU. `image_steps` and
`image_cfg_scale` are what the adapter was trained for: the base model at
eight unguided steps produces noise, the adapted one a picture. Any LoRA
in the usual `safetensors` layout (`<linear>.lora_down.weight` /
`lora_up.weight` / `alpha`, or `lora_A`/`lora_B`) works the same way; one
naming linears this transformer lacks is applied where it matches and
warns about the rest.

Measured on the development board (twelve ARM cores, no GPU): a 512-pixel
picture in 3½ minutes, a 1024-pixel one in 19 min 35 s (145 s a step — the
rate falls with size as attention grows) — where the base model's
release settings were about three hours.

The same repository holds a **4-step** file (the config above). It halves
the wait — 512 px in 2 minutes, 1024 px in 10 — and the picture shows it:
a faint grain over fur and skin, softer detail, a flatter background, more
so the larger the picture. Take it when a fast draft is the point; the
8-step file is the one fetched and served by default. (With both under
`models` and no key, the 8-step one is served: the most steps wins.)

### The `image` role

An image model is not served in a role you pick: it is always `image`, and
`--image` is the flag that says so.

- `orangu-server 16` (or a config `model =`) with no role flag comes up in
  it, printing `Role: image` where the role prompt would otherwise have
  been, and the banner's `Mode` line says `image`.
- `orangu-server` with no model prompts from the table as usual; picking
  an image model settles the role, so the role prompt is skipped.
- `orangu-server --image` lists only the image models, so every row is
  one the role serves. The `Model:` prompt pre-selects the config's
  `model =` when it is one of them; beside the usual language-model
  config it offers the most recently used image model instead (the first,
  when none has been used), so Enter is a picture generator. With no
  image model under `models`, it says so and stops. The other five flags do
  the reverse — `--all`, `--code`, `--review`, `--explorer` and
  `--embedding` grey the image models, since a picture generator cannot
  come up in a language model's role: `orangu-server --code 16` is an
  error that says so, and so is `--image` on a language model (and their
  prompt pre-selects the first language model when the config names a
  picture one).
- Under `--daemon`, the config's `role` key stands in for the flag, with
  the same rules: `role = code` beside an image `model` is refused, and a
  missing key is `image`.
- `bundle` refuses an image model (three files do not fit one bundle) and
  refuses `--image`.

`--init` follows the same rule. Picking an image model at its `model`
prompt answers `role: image` on its own, and then asks for every key of
the picture pipeline — `text_encoder`, `vision` (Qwen-Image 2.1), `vae`,
`image_lora` (and, with an adapter, `image_lora_merge`), `vae_precision`,
`image_weights` (Qwen-Image 2.1), `image_cache`, `image_size`,
`image_steps`, `image_cfg_scale`, `image_negative_prompt`,
`image_strength`, `image_seed`, `image_format`, `image_reference_size` — each defaulting to what the server does
without it;
Enter on all of them writes none of them, like every other default the
wizard leaves out. `image_lora` offers `auto` and says which Lightning
file that is under `models` (or that there is none yet), and the two
prompts after it offer what the server takes under that adapter — the
step count its name carries (`image_steps [8]`) and `image_cfg_scale
[1]` — or, after `none`, Qwen-Image's own `50` and `4`. A language model
is asked none of these.

### What a request gets

Six keys set what a picture request gets when it does not say. The
defaults are the model's own release settings — Qwen-Image 2.1's forty
unguided steps, Qwen-Image's and FLUX.2 [klein] base's fifty at guidance 4, MOSS-Image's fifty at guidance 3, MiniMax-H3-Image's six unguided — except that under a
Lightning adapter — the default, when one is under `models` — `image_steps`
and `image_cfg_scale` follow the adapter (its step count, guidance off)
unless the file sets them:

| `[orangu-server]`       | default                                         |                                                                                                                                                                                                                                                                                      |
| :---------------------- | :---------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `image_size`            | `1024x1024`                                     | `WIDTHxHEIGHT` (or one side for a square), each side from 16 to 16384: `1920x1080` and `3840x2160` are sizes too. See **Picture sizes** below for how one the model does not draw directly comes out                                                                                                                                 |
| `image_steps`           | `50` (2.1: `40`); the adapter's (`8`) under one | denoising steps; the time a picture takes is close to linear in this                                                                                                                                                                                                                 |
| `image_cfg_scale`       | `4` (2.1: `1`); `1` under an adapter            | classifier-free guidance: how far the picture is pushed towards the prompt and away from the negative one. `1` turns guidance off, which halves the work per step                                                                                                                    |
| `image_negative_prompt` | a single space                                  | what the picture is pushed away from; only read when guidance is on                                                                                                                                                                                                                  |
| `image_strength`        | `0.6`                                           | for a picture started from an attached one: how much of the schedule to run — `1` ignores the attachment's content, `0` returns it unchanged                                                                                                                                         |
| `image_format`          | `png`                                           | the container a picture comes back in when the request names none: `png`, `jpeg`, `gif` (one frame, 256 colours), `webp` (lossless) or `svg` (a document of the picture's size with the pixels inside as PNG — there is no pixels-to-vector) — an attached picture's own format wins |

The web console sends none of these, so for it they _are_ the settings.
`/v1/images/generations` takes every one of them per request.

### Picture sizes

Any `WIDTHxHEIGHT` is a size, but each model draws in a unit and up to an
area of its own, and the size is fitted to them rather than refused:

| model | unit | largest area | smallest area |
| :-- | :-- | :-- | :-- |
| Qwen-Image 2512 | 16 | 1328 × 1328 (1.8 megapixels) | — |
| Qwen-Image 2.1 | 32 | 2048 × 2048 (4.2 megapixels) | — |
| FLUX.2 [klein] | 16 | 2048 × 2048 | — |
| MOSS-Image | 16 | 2048 × 2048 | — |
| MiniMax-H3-Image | 32 | 4096 × 4096 (16.8 megapixels) | 512 × 512 |

- **A side off the unit** is drawn rounded up to it, and the picture is
  cropped back to the size asked for, from the middle: 1920 × 1080 is
  drawn at 1920 × 1088 and loses four rows top and bottom. Nothing is
  stretched or resampled.
- **A size past the largest area** comes back at that area instead, at
  the same proportions, each side on the unit: 3840 × 2160 on Qwen-Image
  2.1 is a 2720 × 1536 picture. The reply says so — the console's caption
  (*2720x1536 (3840x2160 asked; the largest this model draws)*), and the
  API's `requested_size` — and the log line names both. The model is not
  asked for more than it was made to draw, and the picture is not scaled
  up: that is for a picture editor (GIMP, for one) to do.
- **A size under the smallest area** (MiniMax-H3-Image, whose pictures fall
  apart below 512 × 512) is drawn at that area and scaled down to the size
  asked for.

The largest areas are the models' own: Qwen-Image 2512's largest preset,
the 2048 × 2048 Qwen-Image 2.1 is native at and FLUX.2 [klein] and
MOSS-Image are made for, and the 16 megapixels MiniMax-H3-Image draws
directly. `/props` reports them as `image.size_unit`, `image.min_area` and
`image.max_area`. An `image_size` past the largest is capped the same
way, with a warning at startup, and the time estimates are worked out at
the size the picture is drawn at.

**Time.** The transformer is 20 billion parameters and every step is a full
pass over them for every image token — 4096 tokens at 1024x1024 — twice
when guidance is on. That is minutes per picture on a GPU and hours on a
CPU at the defaults; the console shows a step counter and an estimate as
it goes, and **Stop** cancels at the next step. For a quick look, reduce
`image_size` (512x512 is a quarter of the tokens) and `image_steps`, or set
`image_cfg_scale = 1`. The transformer runs on the same backend as the
encoder — unless the two together exceed an automatically chosen device,
in which case the transformer and VAE run on the CPU and the startup log
says so (`--device` overrides that) — and the whole file is read through
`mmap` like every other model: the Q4_K_M is 12.3 GiB on disk and needs
about that much memory, plus the encoder's.

**`backend = auto` measures before it commits a picture to a GPU.** A
picture is prefill-shaped work — hundreds of tokens through every linear
— and whether a GPU beats the CPU at that is a fact about the two chips,
not about the GPU existing: an integrated GPU sharing the CPU's memory,
beside a CPU with an `int8` matrix unit, can be several times _slower_.
So with `auto`, the server times one of the transformer's own linears on
the device and on the CPU at startup (`[image] calibration 3072x12288 x
256 tokens: device 352 ms, cpu 39 ms — the CPU: the whole pipeline runs
there`) and, when the CPU wins, runs the encoder, transformer and VAE all
on the CPU — the banner's backend then reads `CPU (calibrated: faster
than the device for pictures)`. When the text encoder is split across
several devices, the transformer is timed on each of them and on the CPU
and runs whole on the fastest (`[image] transformer placement: …`) — the
device it runs fastest on, which need not be the one it fits on best. The
VAE times one of its own convolutions on the device and on the CPU and
keeps the faster (`[image] VAE placement: …`). It then times one of its
wide, low-resolution convolutions with the windows gathered on the device
and, when that is faster, runs those there while the rest stay put
(`[image] VAE wide convolutions: …`). An
explicit `backend = vulkan` (or `--device`) is honoured as given,
calibration or not.

**The wait is said up front.** The same calibration seeds an estimate of
the pipeline's rate, and the startup log says what the configured defaults
cost at it — `[image] a picture at the defaults (1024x1024, 50 steps,
guidance on) takes about 3 h 32 min here; image_size = 512x512, image_steps
= 20, image_cfg_scale = 1 would be about 11 min` — with the cheaper
settings spelled out whenever the default is over a quarter of an hour.
Every picture then refines the rate from its own steps, and every request
is announced with it: the console shows _Starting · 6s_ beside the
blinking robot the moment the prompt is sent (a `step` 0 progress event,
see the HTTP reference), the time counting down second by second and
reset by each step's own estimate (_Step 3/8 · 2m 05s_).

### In the web console

Type a prompt and send it: the reply is the picture, at `image_size`,
with a save control under it that downloads the full-size file, and a
caption with the size, steps and seed. It is kept beside the session at
`~/.orangu/server/sessions/<uuid>/files/` and comes back on a later visit
through **History**. While it is drawn the robot blinks beside a
countdown — _Starting · 22s_, then _Step 2/4 · 11s_ — the server's own
estimate, corrected at every step.

**Settings › Image** (the gear in the topbar) is where the picture's
settings live: the size (256 × 256 up to 3840 × 2160, landscape and
portrait, or any `WIDTHxHEIGHT`; a preset larger than the served model
draws is greyed, with the size it would come out at), the steps (4, 8, 20, 40, 50, or a number), the guidance
(off, Qwen-Image's 4, 6, or a value), the negative prompt, the strength an
attached picture is followed at, and the format the picture comes back
in (PNG, JPEG, GIF, WebP or SVG) — each with an (i) that explains it on
hover, under a line that says what a picture at those settings costs on
this server, from its measured rate, before any is sent. The dialog's
footer — **Save** at its left, **Cancel** at its right — is shared by
every pane: Save makes what the panes hold the server's (here, the
defaults every turn from then on draws at, from any browser) and closes;
Cancel (or ×, or Escape) drops the edits. The pane's **Reset** puts
the form back to the configuration file's values, for Save to apply. The
usual rhythm on a slow machine: 512 × 512 and 4 steps for a preview of
the prompt in two minutes (256 × 256 is faster still, but the model
wanders off the prompt at that size — a cat asked for, a man drawn), then
1024 × 1024 for the picture. The pane's
header names the adapter the server carries (`…-8steps-…`); on a
language model the pane is greyed. The same settings are `GET`/`POST
/props` in the _HTTP endpoints_ chapter.

**Attach** a picture — the menu's **Image** item, or **File**; PNG, JPEG,
GIF, WebP and SVG are read — and the model starts from it instead of from
noise, at the attachment's own size (snapped to 16 pixels, and scaled down
to `image_size`'s longer side when it is larger), running `image_strength`
of the schedule. The reply comes back in the same format the picture
arrived in: a JPEG stays a JPEG, a PNG a PNG, a GIF a GIF (one frame, 256
colours), a WebP a lossless WebP, an SVG an SVG — drawn first, and the
picture comes back as an SVG document carrying it as PNG, there being no
pixels-to-vector. An animated GIF or WebP is read as its first frame. The attachment itself shows as a thumbnail under
your message.

Attaching a picture to a _language_ model's chat sends it to the model when
the model reads pictures (see **Pictures in a chat**); otherwise the model is
told a picture was attached and not shown to it, so it does not guess at the
contents.

### Through the API

`POST /v1/images/generations` is OpenAI's Images API — `prompt`, `n`,
`size`, `output_format` (`png`, `jpeg`, `gif` or `webp`), `response_format: "b64_json"`
— plus the knobs above per request (`steps`, `cfg_scale`,
`negative_prompt`, `seed`) and, in place of OpenAI's multipart
`/v1/images/edits`, an `image` (a `data:` URL or bare base64 of a PNG,
JPEG, GIF, WebP or SVG) with a `strength` to start from. `stream: true` reports a
step at a time. `POST /v1/chat/completions` on an image server answers the
last user message with the picture as a markdown image over a `data:` URL
— which any chat client that renders markdown shows inline — and takes a
picture from an `image_url` content part. Both are documented field by
field in the _HTTP endpoints_ chapter.

## Video generation

This section is the reference; the _Video generation_ chapter that
follows _Image generation_ is the walk-through — what to download, how to
start, what the console's settings do.

`orangu-server` also serves **LTX-2.5**, Lightricks' audio-video diffusion
transformer, from the same GGUF inventory: a file whose
`general.architecture` is `ltxv` (`unsloth/LTX-2.5-GGUF`, `list`'s
`Yes (ltxv)`). Point the server at it exactly as at a language model —
`orangu-server --video`, or `model = unsloth/LTX-2.5-GGUF:Q4_K_M` — and
every chat turn is answered with a clip instead of text: an MP4 of AV1
video with a FLAC sound track, made without an external encoder. The
picture and the sound are drawn together by the same transformer.

An `ltxv` file carries the transformer and its two text connectors. The
rest are its four companions, found beside it in the models directory:

- **The text encoder** — LTX's own Gemma 4 12B with the two heads that
  project its hidden states for the transformer
  (`text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors`).
  Every layer's hidden state is read, not only the last, and the heads
  live in this file, so a plain Gemma 4 GGUF does not fit. The first start
  that needs it converts it to a `gemma4` GGUF (`Q6_K`, norms in `f32`)
  under `<models>/orangu-converted/` — llama.cpp's conversion for Gemma 4,
  a few minutes once — and loads that as the server's language model
  through the ordinary path; `list` shows it as `Yes (gemma4)`. A GGUF
  of the encoder made elsewhere is used as it is.
- **The video VAE** — `vae/ltx-2.5-video-vae-conv-bf16.safetensors`: the
  convolutional decoder that turns the latents into frames. LTX-2.5's
  diffusion decoder, which Lightricks also publishes, is not run.
- **The audio VAE** — `vae/ltx-2.5-audio-vae-bf16.safetensors`: the
  spectrogram decoder and the vocoder. Optional; without it every clip is
  silent.
- **The latent upscaler** —
  `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors`:
  doubles the first stage's latent for the second. Optional; without it
  every clip is drawn in one stage at its full size.

`orangu-server download unsloth/LTX-2.5-GGUF:Q4_K_M` fetches all five,
skipping a companion the directory already holds; the web console's model
manager downloads the same way. The companions come from the same
repository as the transformer, `unsloth/LTX-2.5-GGUF`, which is not
gated.

Each companion is recognised by its contents, not its name: the text
encoder by its Gemma 4 architecture and its projection heads, the VAEs
and the upscaler by their tensors. Four keys name them explicitly when
they live elsewhere:

```ini
[orangu-server]
model = unsloth/LTX-2.5-GGUF:Q4_K_M
text_encoder = /srv/ltx/gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf
vae = /srv/ltx/ltx-2.5-video-vae-conv-bf16.safetensors
audio_vae = /srv/ltx/ltx-2.5-audio-vae-bf16.safetensors
upscaler = none
```

`text_encoder` takes the same kind of spec as `model`; `vae`,
`audio_vae` and `upscaler` a path, absolute or relative to `models`.
`audio_vae = none` makes every clip silent and `upscaler = none` draws
every clip in one stage. A named `vae` that is not LTX's convolutional
video VAE is refused at startup. Left out, the largest LTX text encoder
under `models` is used, and the first of each of the others. All four are
reported at startup and on `/props` under `video`:

```
ltxv text encoder …/gemma4-12b-with-proj-ltx-2.5-Q4_K_M.gguf
ltxv video VAE …/vae/ltx-2.5-video-vae-conv-bf16.safetensors (int8)
ltxv audio VAE …/vae/ltx-2.5-audio-vae-bf16.safetensors
ltxv latent upscaler …/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors
```

A missing audio VAE or upscaler is not an error: the line says so and
names the `download` that fetches it. A missing text encoder or video VAE
is.

**`vae_precision` applies to the video VAE too.** Its convolutions are
requantized to `int8` by default, where the CPU has the tile for it;
`vae_precision = f32` keeps them as the file has them. The startup line
names the one in use.

**The video pipeline runs on the CPU.** The transformer is 13 GiB and
more at the quantizations worth serving, past what a card holds beside
the text encoder, so the transformer, the VAEs, the upscaler and the file
encoder run on the CPU whatever `backend` says. The text encoder, which
reads one prompt a clip, stays on the CPU too under `backend = auto` (an
explicit `backend` places it as asked), and under `prompt_weights = auto`
it keeps the file's weights rather than building copies: on a board
whose GPU shares the RAM, those two would take 20 GB of the memory the
transformer runs in, to save seconds a clip.

### Two stages

The distilled checkpoint was made for a two-stage recipe, and the server
runs it whenever the upscaler is there and `video_two_stage` is on:

1. **Stage 1** draws the clip's latent at half its width and height, and
   the sound's latent, from noise in eight steps on the fixed schedule
   the model was distilled for, without guidance.
2. **The upscaler** doubles the video latent's width and height.
3. **Stage 2** noises both latents back part of the way and refines them
   at the full size in three more steps.

Width and height must then be multiples of 64, so that half of them is a
multiple of the model's 32. Without the upscaler, or with
`video_two_stage = no`, all eight steps run at the full size, and
multiples of 32 are enough. The decoders then turn the latents into
frames and a stereo waveform, and the two are written into one MP4.

### The `video` role

A video model is not served in a role you pick: it is always `video`, and
`--video` is the flag that says so. The rules are the image role's:

- `orangu-server` with a video model given (or a config `model =`) and no
  role flag comes up in it, and the banner's `Mode` line says `video`.
- `orangu-server` with no model prompts from the table as usual; picking
  a video model settles the role, so the role prompt is skipped.
- `orangu-server --video` lists only the video models and pre-selects the
  most recently used one (or the first), so Enter is a video generator.
  Every other flag greys the video
  models: `--image` or `--code` on an `ltxv` model is an error that says
  so, and so is `--video` on a language model or an image model.
- Under `--daemon`, the config's `role` key stands in for the flag, with
  the same rules: `role = code` beside a video `model` is refused, and a
  missing key is `video`.
- `bundle` refuses a video model (five files do not fit one bundle) and
  refuses `--video`.

`--init` follows the same rule. Picking a video model at its `model`
prompt answers `role: video` on its own, and then asks for every key of
the video pipeline — `text_encoder`, `vae`, `audio_vae`, `upscaler`,
`video_size`, `video_seconds`, `video_fps`, `video_audio`,
`video_two_stage`, `video_quality` — each defaulting to what the server
does without it. Enter on all of them writes none of them.

### What a request gets

Seven keys set what a clip gets when the request does not say:

| `[orangu-server]` | default | |
| :-- | :-- | :-- |
| `video_size` | `768x448` | `WIDTHxHEIGHT` (or one number for a square), both multiples of 32 — a latent pixel — and of 64 when the clip is drawn in two stages. A size that does not fit the stages in use is refused when a clip is asked for |
| `video_seconds` | `5` | the clip's length, turned into frames at `video_fps` and snapped to the nearest 8k + 1: five seconds at 24 fps is 120 frames, drawn as 121 |
| `video_frames` | `121` | the length in frames instead, snapped the same way (100 is drawn as 97). Set `video_seconds` or `video_frames`, not both |
| `video_fps` | `24` | frames per second, a whole number from 1 to 60. The model is trained at 24 |
| `video_audio` | `yes` | whether the sound is decoded into the file. The model draws it either way; `no`, or no audio VAE, makes a silent clip |
| `video_two_stage` | `yes` | the two-stage recipe above, when the upscaler is there; `no` draws all eight steps at the full size |
| `video_quality` | `80` | the AV1 encoder's quantizer, `0` (best) to `255` (smallest file) |

The model draws time in steps of eight frames, plus the first frame on
its own, which is why a clip has 8k + 1 frames; the caption under a clip
and the API's answer give the frames actually drawn. The web console
sends none of these, so for it they _are_ the settings, and
`/v1/videos` takes every one of them per request.

**The wait is said up front.** At startup the server times one
transformer block's feed-forward and seeds an estimate of the pipeline's rate from
it, and the startup log says what a clip at the configured defaults costs
at that rate:

```
[video] a clip at the defaults (768x448, 121 frames at 24 fps, two stages, with sound) takes about … here
```

The estimate counts the steps of each stage, which grow with the clip's
tokens and, through attention, a little faster than in proportion, plus
the prompt, the decoders and the file. Every finished clip replaces the
startup figures with its own measurements, and every request is
announced with the estimate and counted down as it runs.

**One clip at a time**, and it can be stopped: the console's Stop button,
a closed tab, `DELETE /v1/videos/{id}` or Ctrl+C on the server ends the
work at the next transformer block.

### In the web console

Type a prompt and send it: the reply is the clip in the browser's own
player, with a save control under it that downloads the MP4, and a
caption with the size, frames, frame rate, length, whether it has sound,
and the seed. It is kept beside the session at
`~/.orangu/server/sessions/<uuid>/files/` and comes back on a later visit
through **History**. While it is made the robot blinks beside the phase
and a countdown — _Encoding_, _Stage 1 · step 3/11_, _Upscaling_,
_Stage 2_, _Decoding_, _Sound_, _Encoding the file_ — the server's own
estimate, corrected at every step.

**Settings › Video** is where the clip's settings live: the size (512 ×
320 up to 1280 × 704, or any `WIDTHxHEIGHT`), the length in seconds, the
frame rate (24, 25, 30), sound on or off (greyed without the audio VAE),
two stages on or off (greyed without the upscaler), and the AV1 quality
— each with an (i) that explains it on hover, under a line that gives the
frame count and what a clip at those settings costs on this server, from
its measured rate. **Save** makes them the server's defaults until it
restarts, and **Reset** puts the form back to the configuration file's
values, as on the Image pane. On a model that is not a video model the
pane holds only a note saying so. The same settings are `GET`/`POST /props` in the _HTTP
endpoints_ chapter.

The console's attach menu offers no picture to start a clip from: the
server makes clips from text only.

### Through the API

`POST /v1/videos` is OpenAI's Videos API — `prompt`, `seconds` and
`size` — plus the knobs above per request (`frames`, `fps`, `seed`,
`audio`, `two_stage`, `quality`). A clip is minutes of work, so it is a
job: the request answers at once with a `video` object
(`status: "queued"`), `GET /v1/videos/{id}` reports its `progress`, its
`phase` and this server's `eta_seconds`, and `GET /v1/videos/{id}/content`
returns the MP4 once it is `completed`, with `Range` support so a player
can seek. `DELETE /v1/videos/{id}` cancels a running clip or drops a
finished one, and `GET /v1/videos` lists them. `stream: true` keeps the
connection open and sends progress events until the clip is done. Jobs
are kept in memory, the last sixteen, and a restart forgets them.

`POST /v1/chat/completions` on a video server takes the last user message
as the prompt, runs it as a `/v1/videos` job and answers with a markdown
link to the clip's content, the job itself under `videos`. Both are
documented field by field in the _HTTP endpoints_ chapter.

## Speech generation

This section is the reference; the _Speech generation_ chapter that
follows _Video generation_ is the walk-through — what to download, how to
start, what the console's settings do.

`orangu-server` also serves **Qwen3-TTS**, a text-to-speech model, from
the same GGUF inventory: a file whose `general.architecture` is
`qwen3tts` (`cstr/qwen3-tts-1.7b-base-GGUF` or
`cstr/qwen3-tts-0.6b-base-GGUF`, `list`'s `Yes (qwen3tts)`). Point the
server at it exactly as at a language model —
`model = cstr/qwen3-tts-1.7b-base-GGUF:Q8_0` — and every chat turn is
answered with the text spoken instead of a reply: 24 kHz mono speech, as
WAV, FLAC or raw PCM.

A `qwen3tts` file carries three parts: the **talker**, a Qwen3 decoder
that writes codebook 0 of a 12 Hz speech codec one frame at a time; the
**code predictor**, which fills codebooks 1–15 of each frame; and a
speaker encoder, which is not used. The rest are its companions, found
beside it in the models directory:

- **The speech codec** — a GGUF whose `general.architecture` is
  `qwen3tts_tokenizer` (`cstr/qwen3-tts-tokenizer-12hz-GGUF`,
  `qwen3-tts-tokenizer-12hz.gguf`). It turns a frame's 16 codes, 12.5
  frames a second, into 24 kHz mono sound. The largest one found is
  used, so the `F16` file is taken over a `q8_0` one beside it.
- **The voice packs** — GGUFs whose `general.architecture` is
  `qwen3tts.voicepack` (`cstr/qwen3-tts-voices-GGUF`):
  `qwen3-tts-voice-1.7b-designed.gguf` for the 1.7B talker (a
  2048-wide speaker embedding), `qwen3-tts-voice-0.6b-designed.gguf` for
  the 0.6B (1024 wide). A pack holds a speaker embedding plus a
  reference transcript and its codec codes. A pack made for another
  talker width is skipped, with a log line saying so. A voice a pack
  calls `default` is named after its file instead — the file stem
  without its `qwen3-tts-voice-` prefix, so `1.7b-designed` — and a name
  that is already taken gets a numeric suffix.

`list` shows the codec and the voice packs as `Companion (qwen3tts)`.
They are never served on their own. `orangu-server download
cstr/qwen3-tts-1.7b-base-GGUF:Q8_0` also fetches the codec, when no codec
is under the models directory, and a voice pack of the model's width,
when none of that width is there; the web console's model manager
downloads the same way.

Each companion is recognised by its `general.architecture`, not its
name. Two keys name them explicitly when they live elsewhere:

```ini
[orangu-server]
model = cstr/qwen3-tts-1.7b-base-GGUF:Q8_0
codec = /srv/tts/qwen3-tts-tokenizer-12hz.gguf
voices = /srv/tts/voices
```

`codec` is a path, absolute or relative to `models`. `voices` is a voice
pack file, or a directory searched for them. Left out, the largest codec
under `models` is used, and every voice pack under `models` made for the
model's width. Both are reported at startup:

```
qwen3tts codec …/qwen3-tts-tokenizer-12hz.gguf
qwen3tts voice pack …/qwen3-tts-voice-1.7b-designed.gguf
```

A missing codec, or no voice pack at all, is an error at startup that
names the repository to download it from. A named `codec` that is not the
speech codec, or a named `voices` file that is not a voice pack, is
refused.

**The speech pipeline runs on the CPU.** The talker, the code predictor
and the codec run on the CPU whatever `backend` and `device` say, and the
language-model startup — placement, the probes, the KV pool, the
warm-up — does not apply.

### How a clip is made

Generation is in-context voice cloning. The voice's reference transcript
and the text to speak are laid over the reference recording's codec
frames, and the talker continues from there in that voice, a frame at a
time: codebook 0 is sampled from the talker with top-k `50` at
temperature `0.9` and a repetition penalty of `1.05` (all three
configurable, below), and the code predictor fills the other fifteen with
its own top-k `50` at `0.9`, which is fixed. The codec then decodes the
frames into sound.

A clip ends when the model ends it, at `audio_max_seconds` (or the
request's `max_seconds`), or at a runaway guard of 8 seconds plus 1.2
seconds a text token — whichever comes first. A clip cut short is logged.
Each clip logs one line:

```
orangu-server: [audio] 4.6 s of speech (58 frames, voice …, language …, seed …) in … s — prompt (… rows) … s, speaking … s, decoding … s
```

### The `audio` role

A speech model is not served in a role you pick: it is always `audio`,
and there is no flag for it. The rules are otherwise the image role's:

- `orangu-server` with a speech model given (or a config `model =`) and
  no role flag comes up in it, and the banner's `Mode` line says `audio`.
- `orangu-server` with no model prompts from the table as usual; picking
  a speech model settles the role, so the role prompt is skipped.
- Every role flag greys the speech models: `--code` on a `qwen3tts`
  model is an error that says so.
- Under `--daemon`, the config's `role` key stands in for the flag, with
  the same rules: `role = code` beside a speech `model` is refused, and a
  missing key is `audio`.
- `bundle` refuses a speech model (it needs its codec and voice packs
  beside it, and a bundle carries one file).

`--init` follows the same rule: picking a speech model at its `model`
prompt answers `role: audio` on its own.

The default slot count is `1`: one clip at a time.

### What a request gets

Seven keys set what a clip gets when the request does not say:

| `[orangu-server]` | default | |
| :-- | :-- | :-- |
| `audio_voice` | the first voice loaded | the voice a request gets when it names none |
| `audio_language` | `auto` | `auto`, or a language the model names: `chinese`, `english`, `french`, `german`, `italian`, `japanese`, `korean`, `portuguese`, `russian`, `spanish`. The ISO codes `zh`, `en`, `fr`, `de`, `it`, `ja`, `ko`, `pt`, `ru` and `es` are accepted too |
| `audio_format` | `wav` | `wav`, `flac`, or `pcm` — bare 16-bit little-endian mono at 24 kHz |
| `audio_temperature` | `0.9` | codebook 0's temperature, `0` to `2`; `0` is greedy |
| `audio_top_k` | `50` | codebook 0's top-k, `1` or more |
| `audio_repetition_penalty` | `1.05` | codebook 0's repetition penalty, `1` to `2` |
| `audio_max_seconds` | `120` | the longest clip, above `0` and at most `600` |

The web console sends none of these, so for it they _are_ the settings,
and `/v1/audio/speech` takes every one of them per request.

### In the web console

Type a message and send it: the message is the text, and the reply is it
spoken, in the browser's own audio player with a download button under
it, and a caption with the length, the voice, the language and the seed
(and "— cut at the length limit" when the clip was cut). It is kept
beside the session at `~/.orangu/server/sessions/<uuid>/files/` as WAV,
or FLAC when the default format is `flac` (a `pcm` default is kept as
WAV), and comes back on a later visit through **History**. While it is
made the progress reads _Reading the text_, _Speaking — N s so far_ and
_Decoding_; Stop cancels it.

**Settings › Audio** is where the speech settings live. Its **General**
tab holds the voice (with the pack's description under it), the
language, the format (WAV or FLAC) and the longest reply in seconds; its
**Advanced** tab the model's sampling: the temperature, the top-k and
the repetition penalty. **Save** makes
them the server's defaults until it restarts, and **Reset** puts the form
back to the configuration file's values, as on the Video pane. On a
server with no speech model the pane is greyed with a note saying
so. The same settings are `GET`/`POST /props` in the _HTTP endpoints_
chapter.

### Through the API

`POST /v1/audio/speech` is OpenAI's speech API — `input`, `voice` (a
name, or `{"id": name}`), `response_format` (`wav`, `flac` or `pcm`) and
`speed` (`1.0` only) — plus the knobs above per request (`language`,
`temperature`, `top_k`, `repetition_penalty`, `max_seconds`) and `seed`.
The answer is the audio itself, with headers naming the voice, the seed,
the frame count, the sample rate and whether the model ended the clip.
`GET /v1/audio/voices` lists the voices, the languages and the formats.

`POST /v1/chat/completions` on a speech server speaks the last user
message and answers in OpenAI's audio-output shape: the message's
`audio` holds the clip as base64 with its transcript. Both are
documented field by field in the _HTTP endpoints_ chapter.

### Beside a language model

`tts = cstr/qwen3-tts-1.7b-base-GGUF:Q8_0` loads the speech model next
to a chat model, and `speech` a speech-to-text model (see _Speech
recognition_). `/v1/audio/speech`, `/v1/audio/voices` and
`/v1/audio/transcriptions` then work on the chat server, and the console
gets a microphone beside **+** and a **Play** button on each answer. With
the output mode in **Settings › Audio** set to **Speech**, answers play by
themselves.

### What it does not do

- **Cloning from your own recording.** That needs the codec's encoder and
  the speaker encoder; only voice packs are used.
- **Steering by a description.** `instructions` is refused: a Base model
  cannot be steered by one, and there is no voice design.
- **Another speed.** `speed` other than `1.0` is refused.
- **MP3, Opus or AAC.** The formats are WAV, FLAC and raw PCM.
- **Streaming the clip as it is spoken.** The clip is sent whole, once it
  is made.

## Model management

**Settings › Models** (the gear in the topbar) is a panel showing the
models directory from the same scan as `orangu-server list`, with its core
numbered inventory fields:

|             |                                                                  |
| :---------- | :--------------------------------------------------------------- |
| `NR`        | the row number, the same one `list` gives the same model         |
| `MODEL`     | what to pass to `show`/`delete`/`refresh` on the command line    |
| `QUANT`     | the quantization the file is stored at, `-` when it says nothing |
| `SIZE`      | summed across every shard                                        |
| `SUPPORTED` | e.g. `Yes (llama)`, `No (glm4moe)`, `No (llama, TQ1_0)`          |

Those strings come from the same code that prints them in the terminal, so
the two tables cannot end up saying different things about the same file. A
model this build cannot load is greyed, exactly as `list` greys it, and a
file whose header wouldn't parse shows its `error:` in place of the last
three columns — again as `list` does. The row this server actually loaded is
tinted and marked **loaded**; a row whose Hugging Face repo has a newer
revision is marked **Refresh**, `list`'s own marker (`orangu-server refresh`
is what acts on it).

Above the table sits the loaded model with its architecture, backend, layer
count, context length, role and slot count, and the models directory with how
much of its filesystem is used and free.

Two icon buttons per row — hover either for what it does:

| Icon          | Tooltip        |                                                                                         |
| :------------ | :------------- | :-------------------------------------------------------------------------------------- |
| play triangle | **Load ...**   | serve this model instead — see below. Absent entirely when `[web].reexec` is off        |
| document      | **Show ...**   | this file's full GGUF metadata — `orangu-server show`                                   |
| waste basket  | **Delete ...** | remove every shard — `orangu-server delete`. Absent entirely when `[web].delete` is off |

The loaded model's row shows a check mark where its **Load** button would
be (and is named **loaded** beside its own name, which is what says so when
there are no Load buttons at all). **Delete** is disabled on it: its weights are memory-mapped by
the running engine, so removing the file would leave this process reading
something that no longer has a name. It asks for confirmation naming the
model and its size, and reclaims the Hugging Face hub-cache blobs too when
nothing else still references them.

**Show** opens a scrolling pane with the file's metadata, and has two toggles
of its own — **Include tensors** (`show --tensors`: every tensor's name,
shape, type and offset) and **Expand truncated arrays** (`show --full`: every
element, including a 100,000-entry vocabulary) — plus a **Save** button that
downloads what is on screen as a text file.

Above the table, a text box takes a `user/model:QUANT` Hugging Face repo and
downloads it. Without `:QUANT` it prefers `Q4_K_M` then `Q8_0`, exactly as
`orangu-server download` does. The download runs in the background — closing
the panel, or the browser tab, does not stop it — and reports its progress
per file, with an overall percentage and ETA, in the panel: the same numbers
`download`'s own terminal progress board draws, as data rather than as
in-place-updating text. A file that has arrived reads `verifying` until its
digest is checked. One download runs at a time; starting a second while
one is in flight is refused rather than queued, since two fetches into the
same directory would compete for the same disk and the same free-space
check. An interrupted one resumes from its `.part` file the next time it is
asked for. Set `download = no` in the `[web]` section and the text box
is gone entirely, and the endpoint behind it refuses.

**Rescan** (the circular arrow in the panel header) re-reads the models
directory. The panel does not re-read it on its own: opening every GGUF
header under a directory holding a few dozen models takes seconds, and
nothing there changes by itself. A delete or a finished download refreshes
the listing automatically; **Rescan** is for a `.gguf` that arrived some
other way. The **Refresh** markers come from one Hugging Face request per
distinct repo, made when the panel opens and when **Rescan** is pressed,
never on the poll — an unreachable Hub marks nothing, since "unknown" is not
"behind".

### Loading a different model

**Load** serves a different model without you going back to the terminal.
It does that by **restarting the server on it** — the process replaces
itself (`execve`) with a new one started on the chosen model, rather than
swapping the model inside the running process. That is deliberate: the new
model is loaded by exactly the same code that loads one at startup, so there
is no second load path that could behave differently from a normal start.

Three things survive the restart, which is what makes it a handover rather
than a stop and start:

- **The listening sockets.** Both are kept open across the restart and
  picked back up by the new process, so neither port is ever unbound.
  Nothing can take the port in between, and a client connecting during the
  load simply waits rather than getting "connection refused". Measured on a
  400-request probe across a live handover: every request answered, except
  the single one already in flight at the moment of the switch.
- **The process id.** `execve` replaces the program but keeps the pid, so
  systemd, a `--daemon` launcher, or a shell job goes on tracking the same
  process. A `--daemon` server stays detached.
- **Everything on disk.** Chat history, downloaded models, saved slot
  KV-caches.

What does not survive is anything held only in memory. Requests in flight
are cut off, which is why **Load** refuses while any slot is still
generating — finish or stop the reply, then load. (A request that has
arrived but has not yet been given a slot can still be caught by the switch;
the window is small and the client simply retries.)

The server keeps everything about itself that was not the model: the same
**role**, workspace, host, ports, backend and slot count it was started
with, whether they came from the command line, the config file, or an
interactive prompt. Only the model changes.

Before switching, the console checks what it can while the current model is
still working — that the file resolves, and that its header names an
architecture and quantization this build can read (the same judgement the
`SUPPORTED` column reports). Some failures can only be found by actually
loading: a GPU backend with no kernel for one of the model's tensor types,
or a model too large for the machine. If that happens the server restarts
once more on the model it was serving before, and the console says so
rather than leaving you with a dead port.

The switch is not written anywhere: restart the server and it comes back on
whatever the command line or `model` in `orangu-server.conf` names. To make
a choice permanent, set `model` in the config.

Set `reexec = no` in the `[web]` section to turn this off — the **Load**
buttons are then gone entirely, and the endpoint behind them refuses. It is
also unavailable on non-Unix platforms, which have no `execve`.

The panel is guarded like the rest of the `[web]` port (see **Signing in**
above): whoever may chat may also use it. To let people chat without managing
models, turn off `reexec`, `delete` and `download`.

## Session management

```sh
orangu-server prune            # list sessions, pick one (or 'all') interactively
orangu-server prune all        # delete every non-active session
orangu-server prune 3          # NR from prune's own listing
orangu-server prune <uuid>     # a specific session id
orangu-server prune all -y     # skip the confirmation prompt
```

`prune` deletes chat sessions from `~/.orangu/server/sessions/`. Needs no
config file and loads no model. Every invocation, regardless of its own
argument, first removes any non-active session with an empty chat history
(a **New Chat** click that was never sent to) **and** any persisted slot
KV-cache file (`~/.orangu/server/<fingerprint>/slots/`, written by the
`?action=save` endpoint) untouched for over 30 days, reporting the space
reclaimed. Those slot files are a pure reprefill-avoidance cache, so an
over-eager sweep only ever costs a one-time prefill; age is used rather than
session-liveness because a slot file is named by the _client's_ session id,
which the server can't cross-reference. With no argument, it lists
the rest as a numbered table, newest first, and prompts for an `NR` or
`all`; `all` deletes every remaining session except **active** ones —
sessions a currently-running `orangu-server` is still using. Each session
directory holds a `session.json` naming the process that last touched it, and
a session is active when that process is still running, checked by pid _and_
start time so that a reused pid does not count. The check runs against the
process table each time `prune` runs, not from a snapshot taken at startup.
Naming an active session explicitly refuses rather than deleting it. `-y`/`--yes` skips the confirmation prompt, the same flag `delete` uses.

## Encrypting a password or token

```sh
orangu-server encrypt 'postgresql://reader@db.example.com/helpdesk?sslmode=require'
orangu-server encrypt https://docs.example.com/mcp
```

`encrypt` asks for the password of a PostgreSQL URL and prints the `url` line of
a `[virtual:postgresql:<name>]` section with the password encrypted. For the
address of any other server, it asks for the bearer token and prints the `token` line.
The key is
`~/.orangu/server/secrets.key`, made at the first use. Needs no config file. See
the *Virtual models* chapter for what this protects.

## Shutting it down

Four equivalent ways: `Ctrl+C`, `SIGINT` (`kill -INT <pid>`), `SIGTERM`
(`kill <pid>`, what a service manager sends), or `POST /v1/shutdown`
(loopback-only — refused from a non-localhost peer, the same safety rule
`orangu-coordinator`'s own shutdown endpoint uses). On the way out the
server keeps its prefix caches: `ORANGU_PREFIX_CACHE_DIR`'s snapshot, and a
`[workers]` tree's saved on every node. Both
the API and (if enabled) the web UI listener stop together, and the
process is gone within a few seconds whatever it was doing: a picture in
flight stops at its next transformer block or VAE layer rather than at its
next step (minutes, at 1024 px), and NPU preparation stops between two
graphs or two measured blocks rather than after the set. Measured on the
development board: idle 0.2 s; a 1024-pixel picture in flight 1.2 s; the
same with the NPU compiling and binding in the background 2.5 s (it was
107 s and 26 s).

## What a request cost

Every generation endpoint reports what the request cost — `usage` in OpenAI's
shape, `timings` and `prompt_progress` in the ecosystem's — so a client never
has to infer it from its own wall clock, which cannot separate prompt
processing from generation, nor a cache hit from real work. Those objects,
and the request fields that shape a turn (`stop`, `n`, `logprobs`, `logit_bias`,
`cache_prompt`, `id_slot`, `timings_per_token`, `return_progress`,
`response_format`, `tools`, `tool_choice`), are documented in the _HTTP
endpoints_ chapter, which is the one place each is described.

A chat request's prompt is turned into tokens once per part, not once per
request. The server keeps the tokens of the sixteen most recent chat prompts,
each up to its last special token, and a prompt that begins with one of them
encodes only what follows it. A conversation's next turn repeats the last one
and adds to it, so a long session spends its tokenizer time on the new turn
alone, and a client running several subagents finds each conversation's own.
The tokens are the same as encoding the whole prompt; where the encoder could
join text across the boundary, the prompt is encoded in full.

## Endpoint reference

Every endpoint this server exposes — the OpenAI-compatible ones, the native
ones, the diagnostic ones, the eight file-lifecycle ones, and the web
console's own `/api/…` surface — is documented in the _HTTP endpoints_
chapter, field by field, alongside the rules (bearer token, queue `503`, TLS)
that apply to all of them.

## Scope

The table lists the GGUF architectures that Orangu serves, for twenty-seven
servable architecture families and the speech recognizers. Run
`orangu-server list` to see the `SUPPORTED` result for your installed build
and local model. The check covers the architecture and tensor types that
can be inspected from the GGUF header. Backend limits and required companion
files still apply.

### Supported GGUF architectures

| Family | Architecture reported by `orangu-server list` |
| :--- | :--- |
| Llama-style text models | `llama`, `mistral`, `qwen2`, `qwen2vl`, `qwen3`, `qwen3moe`, `qwen3vl` |
| Gemma | `gemma`, `gemma2`, `gemma3`, `gemma4` |
| Gemma embeddings | `gemma-embedding`, `gemma-embedding2` |
| Qwen 3.5 / 3.6 | `qwen35`, `qwen35moe` |
| Qwen3-Next | `qwen3next` |
| Qwen4 preview | `qwen4exp` |
| DeepSeek-V4 and V4.1 | `deepseek4`, `deepseek41` |
| GLM-5 and GLM-5.3-Flash | `glm-dsa`, `glm5-next`, `glm5next` |
| Kimi K3 | `kimi-k3` |
| Phi-3 and Phi-4-mini | `phi3` |
| Ministral 3 | `mistral3` |
| Mistral Large 4 | `mistral-large4` |
| MiniMax M3 | `minimax-m3` |
| Flint | `flint` |
| IBM Granite | `granite` |
| Muse Glimmer and Muse Spark | `muse-glimmer`, `muse-spark` |
| Inkling and Inkling 2 | `inkling`, `inkling2`, `inkling2_loop` |
| Nemotron-H | `nemotron_h`, `nemotron_h_moe` |
| NemoChonk | `nemochonk` |
| Ling 3.0 | `bailingmoe3` |
| [Image generation](#image-generation) | `qwen_image`, `qwen_image_2_1`, `flux2_klein`, `moss_image`, `minimax_h3_image` |
| [Video generation](#video-generation) | `ltxv` |
| [Speech generation](#speech-generation) | `qwen3tts` |
| Speech recognition | `whisper`, `tinyasr` |

Most files use the listed name in `general.architecture`. Orangu recognizes
FLUX.2 [klein] files labeled `flux` and MiniMax-H3-Image files labeled `hyvid`
by their tensor names and reports `flux2_klein` and `minimax_h3_image`,
respectively. TinyASR files are labeled `audiocpp` and name their family in
`audiocpp.model_spec.family`; Orangu reports them as `tinyasr`. It also
recognizes Qwen-Image 2.1 by its tensors when
`general.architecture` is missing or set to `qwen_image`.

Whisper and TinyASR can be served on their own in the `audio` role for
`/v1/audio/transcriptions` or loaded alongside another model with `speech`.

The Llama-style `qwen2vl` and `qwen3vl` entries cover their text backbones
with text-only input. The Gemma embedding entries are embeddings-only.
`qwen4exp` runs on the CPU. [DFlash](#dflash-drafts) uses `dflash` for draft
sidecars paired with a target model. See the [engine guide](../../ENGINE.md)
for implementation details.

### Model files and tensor types

Supported tensor types include
`F32`/`F16`/`BF16`/`F8_E4M3`/`MXFP8`/`Q8_0`/`Q4_0`/`Q5_0`/`MXFP4`/`NVFP4`/`Q2_0`/`PQ2_0`/`PTQ1_0`/`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K` and the
`IQ1_S`/`IQ1_M`/`IQ1_XS`/`IQ1_XXS`/`IQ1_XXXS`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS` tensors. Weight matrices and embedding tables are read lazily from the
memory-mapped file (dequantized one row at a time, on demand) rather than
eagerly resident, so even large models fit in modest RAM. A model split
across several files (`<name>-00001-of-000NN.gguf` …) is loaded from every
shard — the shard count comes from the `split.count` metadata key, and each
shard is mapped separately. Type id 43 is read two ways: as plain one-byte
`F8_E4M3`, or — when the tensor's bytes in the file include one more byte per
32 elements — as `MXFP8`, blocks of an E8M0 power-of-two scale followed by 32
`F8_E4M3` values. `list` shows such a tensor's type as `MXFP8`.

`orangu-server list` also recognizes `dflash` draft GGUFs such as the
DeepSeek-V4-Flash DSpark sidecar. A draft carries no token embeddings and no
output projection — it reads the target model's hidden states (the layers
`dflash.target_layers` names) and drafts through the target's own embedding
table and LM head — so there is no standalone model in the file to serve.
Selecting one therefore serves the _paired target model_ from the same
Hugging Face repo, downloading it first if the models directory does not
have it yet; the startup banner names the model actually being served.
Named as the `draft_model` of a `gemma4` model instead, a `dflash` draft is
run as one (see **DFlash drafts** above).

The Qwen4 preview (`qwen4exp`, e.g. `unsloth/Qwen3.8-Flash-Next-GGUF`) runs
on the CPU path only. Its two sub-layers are the ones the Qwen 3.5 family
already uses — full attention with a joint query+gate projection and a
partial rotary on every fourth layer, a gated delta net on the rest — and
its FFN is the same softmax-routed experts plus a sigmoid-gated shared
expert as `qwen35moe`, here at 512 experts and top-10. Both are shared
implementations, not copies. Three things around them are new.

The release also ships **multi-token-prediction draft heads** in an `MTP/`
folder, and this engine runs them — see **Multi-token-prediction heads**
above. A head is one more block of exactly this shape with a small pre-mix in
front of it, so it reuses everything below.

**Hyper-connections.** There is no residual _vector_. The state carried
between sub-layers is `hyper_connection.count` (4) parallel streams,
seeded as four copies of the token embedding, and there is no
`output_norm.weight` in the file at all: every layer norm has been replaced
by the mixer that reads the streams. Each mixer normalizes them, gates them
through a `hyper_connection.low_rank` bottleneck, and averages them into
the one vector its sub-layer sees; the sub-layer's output is then scattered
back across all four, weighted per stream by a projection of the same
normalized input. Those scatter weights are `2 * sigmoid(..)`, so they
centre on 1 and an untrained injection would reproduce the plain residual
add exactly. The final mixer is the model's output norm.

DeepSeek-V4 has four streams too, and shares none of this code: it mixes at
full rank and normalizes its stream-combination matrix with Sinkhorn
iterations, where this is a low-rank gate with a plain mean. The two agree
on the idea and on none of the arithmetic.

**Query-sparse attention.** Every full-attention layer carries an indexer —
four heads of its own small query and key projections — that scores whole
blocks of `attention.compress_ratios` (4) consecutive cached positions,
each block represented by the mean of its members' keys, and the real
attention then sees only the best `attention.indexer.top_k` (2048) of them
plus the always-visible incomplete tail. Up to `top_k + 4 - 1` cached
positions the selection cannot change the answer — every visible position
is chosen — so short contexts skip the indexer entirely and take the
ordinary dense path.

**Per-layer embeddings.** The layers named by `ple.layers` (layer 1 alone,
in the released checkpoints) inject a second embedding read from
`per_layer_token_embd.weight`, a 320-million-row n-gram hash table. Each
token and its two predecessors are folded into one 64-bit value per n-gram
width, each of the sixteen hash heads looks that value up in its own slice
of the table, and the sixteen 160-wide rows concatenate into a second
`n_embd` vector. That vector is gated against the residual streams, run
through a causal convolution dilated by the n-gram size, and added back.
Because the hash is over _token ids_, the cache carries the last two ids of
a sequence alongside its key/value and recurrent state, so a chunked
prefill's seam and a decode step hash the same n-grams a single-shot
prefill would.

The table is `mmap`ped and read one row at a time like every other tensor
here, so its ~26 GiB of the file is never resident: sixteen rows per token
are all that is ever touched. It does mean the on-disk size overstates what
the forward pass streams, and understates nothing.

Like every recurrent family here it has no per-position history, so a
cached prompt prefix is reusable only in full; it speculates with its
multi-token-prediction head where one ships beside it, and otherwise only
with `ORANGU_SPEC_RECURRENT`. The
multi-section RoPE these files declare (`rope.dimension_sections`) is run
as plain rope, which is exact for text-only input; image and video input is
out of scope, and with it `ple.image_token_id`, which only names the
placeholder id a vision batch would hash.

Ternary Bonsai 2 (`prism-ml/Ternary-Bonsai-2-27B-gguf`) is a `qwen35` file
with two things no other release here has, both declared in its header.
**Prism's ternary types**: `PQ2_0` (ggml type 142) is `Q2_0`'s 2-bit field
and `PTQ1_0` (143) is `TQ1_0`'s base-3 trit packing, each with one `f16`
scale per **128** weights rather than ggml's 64 and 256 — 2.13 and 1.75
bits per weight, 7.2 and 5.9 GB for 27B parameters. They carry private ids
because a stock ggml would read a `PQ2_0` tensor as `Q2_0` with the wrong
scale stride; here they are read on the CPU (NEON-unpacked into the same
int8 dot kernels every other type uses) and on Vulkan/Metal, where each has
an element-wise kernel for prefill and a word-reading block-hoisted one for
decode. **Hadamard-folded weights** (`prism.hadamard.*`): every projection
— 401 tensors, in the `F16` release as much as the ternary ones — is stored
in a rotated input basis (a normalized Sylvester–Walsh–Hadamard transform
over 1024-wide blocks, with a fixed ±1 sign per input channel folded in),
which is what lets a ternary quantization of it hold up. The engine applies
the matching rotation to each such projection's input just before the
matmul, once per shared input (Q/K/V, gate/up, the joint QKV and gate), the
inverse to every looked-up embedding row, and the head-order regrouping the
file's `gdn_v_grouped` flag asks of the delta-net output — on the host, in
`f32`, for every backend, at under 3% of a decode step. Every folded
weight is checked off against a transform site at load, so a file that
folds something this build does not transform is refused naming the tensor
rather than served in the wrong basis; the Qwen 3.5-family dense trunk is
the one that applies it, and `list` says `No (qwen35, prism.hadamard: …)`
for a fold variant this build does not know. Without any of this the `F16`
file loads as an ordinary `qwen35` and generates fluent nonsense — which is
also what upstream `llama.cpp` does with it. A compiled NPU feed-forward
block is never used on a folded file, for the same reason.

Where the 27B stands on the development board (CIX P1, 8 big + 4 little
cores, Mali-G720), `PTQ1_0`, `orangu-bench`: **2.0 tok/s decode and 9.8
tok/s prefill on the CPU backend with `threads = 8`** (the fused `sdot`
trit kernel and the `i8mm` K GEMM; 0.2 tok/s the day the format first
decoded), and **3.9 tok/s decode on Vulkan with `ORANGU_BUSY_POLL=1`**
for either file (the `PTQ1_0` one repacked at load, see below; the
token submitted eight layers at a time so the device never waits for
the host's encoding), the fastest decode on the board (0.7 the day the format
first ran there) — with `prefill_backend = auto` the same server puts
the prompts on the cores and prefills at **9–10 tok/s** (1.6 on the
device) while decoding on the device.
Prism's own `llama.cpp` fork — the
only other engine that reads these files — measured through the same
`orangu-bench` two-engine sweep on the same board: 0.22 tok/s decode and
0.41 prefill on Vulkan for `PTQ1_0` (0.79 / 1.47 for `PQ2_0`), and a CPU
path that does not answer a prompt in twenty minutes. On that Mali the ternary decode kernels are bound by
instructions per weight, not bytes: the float kernels streamed at 7.5
GB/s where `Q8_0` streams at 37, and the integer-dot kernels that
replaced them (`dot4I8Packed` over trits packed four to a word, the
activations quantized to `int8` by a dispatch per token in the layout
`main`'s own i8 kernels read; built wherever the device executes the
packed dot natively, `ORANGU_TERNARY_IDOT=0` keeps the float ones,
`ORANGU_TERNARY_I8=0` the in-kernel quantize) doubled that; a `PTQ1_0`
file is repacked as `PQ2_0` when it loads for a Vulkan device (lossless,
21% more bytes, `ORANGU_TERNARY_REPACK=0` keeps the file's format),
because the device's `PTQ1_0` kernel is bound by the base-3 unpacking
and its `PQ2_0` one is not — either file then decodes at 3.9 tok/s. What the Vulkan token still pays for
is now the device: a token is one submission — the residual stream,
the norms, the recurrent sub-layer (projections, conv step, delta rule,
gated norm, fold, `ssm_out`; the state and conv history resident between
tokens), the attention sub-layer and the dense FFN all recorded on the
device, one readback for the head — and the kernels are ~80% of it.
`ORANGU_BUSY_POLL=1` (now the default) matters more than before, not
less: one long wait a token lets the core clock down for the head and
the sampling that follow. Prefill on the device is
bounded at ~150 GFLOP/s by its GEMMs, so for prompts the CPU backend is
the faster one on this board. On a big.LITTLE board set
`threads` to the number of big cores for this model: the little cores are
4.5× slower on the kernel and finish their rows last.

Kimi-K3 (`kimi-k3`) runs on the CPU path only. Three layers in every four
are Kimi Delta Attention — a gated delta-net whose per-token state is a
matrix rather than a growing key/value list, so those layers cost nothing
per token of context — and every fourth is absorbed multi-head latent
attention like `glm-dsa`'s, minus the RoPE (this model rotates nothing; the
`rope.dimension_count` key only names how the cached key splits) and plus a
sigmoid gate on the attention output. Four further mechanisms have no
counterpart elsewhere here. **Cross-layer residual attention**: every
`attn_res.block_size`th layer banks its raw input and the residual stream
restarts from that layer's attention output, with each half-layer re-mixing
the stream against every banked checkpoint by a softmax over per-checkpoint
scores. **Latent MoE**: the routed experts run at `expert_latent_length`
rather than at `n_embd`, so the FFN input is projected down, run, normed and
projected back up — while the _router_ still scores the full-width input.
**The situ activation** replaces SwiGLU throughout: a soft-clipped SiLU on
the gate branch, and the same soft clip on the up branch when
`activation.situ_linear_beta` is positive. **A full-rank KDA gate**, where
Kimi-Linear factors the same gate into two matrices. The delta-net state is
what dominates memory: a fixed `kda.head_dim`-squared matrix per head per
recurrent layer, about 440 MiB per sequence for Kimi-K3, allocated up front
and independent of context length. The multimodal projector these repos ship
alongside the text weights (`mmproj-*.gguf`) is not used: gemma-4 is the only
family here that reads pictures.

GLM with DeepSeek sparse attention (`glm-dsa`) runs on the CPU path only.
Its block shape is an ordinary pre-norm transformer, and its FFN is the same
routed-experts-plus-shared-expert MoE as `qwen35moe` (dense for the first
`leading_dense_block_count` layers); what is different is the attention.
Keys and values are stored _compressed_: one `attention.kv_lora_rank`-wide
vector per token plus a shared rotary part serves every head, so even
GLM-5.2's 79 layers keep a small cache. Rather than decompressing that back into
per-head keys, the query is pushed through the key-decompression matrix
(`attn_k_b`) so it can be dotted against the compressed vector directly, and
the attention output is pushed back through `attn_v_b` afterwards — which is
also why the cache is K-only, the value being the leading part of the same
row. On top of that, a lightning indexer (a small 32-head attention with its
own per-token key cache) scores every earlier position and the real
attention attends only the `attention.indexer.top_k` best; only some layers
score, the rest reusing the previous scoring layer's choice
(`attention.indexer.types`, defaulted from the reference config when the
file omits it, as GLM-5.2's quants do). Below `indexer.top_k` positions the
selection cannot change the answer — every visible position is chosen — so
the scoring pass is skipped there. The multi-token-prediction block these
files carry (`blk.78` in GLM-5.2) is a draft head and is not run.

Mistral Large 4 (`mistral-large4`) runs on the CPU path only, and on the
same trunk as `glm-dsa`: despite the name its block is GLM-5's, not Mistral
3's — absorbed latent attention over a compressed key/value cache, a
per-token lightning indexer choosing what each layer attends (layers marked
off in `attention.indexer.types` reuse the last scoring layer's choice), one
leading dense FFN block and then routed experts with an always-on shared
one. What it shares with Mistral 3 is its rotary convention: YaRN read from
the same keys, with consecutive-pair rotation. Six things are its own, all
declared in the file. The attention query has no low-rank bottleneck, so
the indexer LayerNorms the layer input itself before projecting its query.
Both queries carry SSMax, a learned per-head scale `s · log(pos + 1) + b`.
Every fourth layer is unrotated (`attention.rope_pattern`): its query head
is all non-rotary and its cache row is the compressed vector alone. Some
layers attend the key/value rows an earlier unrotated layer wrote
(`attention.kv_source_map`) and keep no cache of their own. The rotary
frequencies are divided by learned factors (`rope_freqs.weight`), shared by
every layer and the indexer. And the logits pass through
`final_logit_softcapping`. Numbers in a prompt split into right-aligned
groups of three digits (`tokenizer.ggml.pre = "tekken-num3"`), so `12345` is
`12` then `345`. The vision tower shipped beside it is a separate file and
is not loaded.

MiniMax-M3 (`minimax-m3`) is a pre-norm stack whose attention is grouped
(64 query heads over 4 key/value heads of 128) with an RMSNorm on each query
and key head and rotation on the leading `rope.dimension_count` values of each
head only. From layer `leading_dense_block_count` on, attention is
block-sparse: positions are cut into `attention.indexer.block_size` blocks, a
small indexer — one query head per key/value group and one key per token, each
normed and rotated the same way — scores every visible position, a block takes
its best position's score, and each group attends its
`attention.indexer.top_k` best blocks, its own block always among them. A
query that sees no more blocks than that attends all of them, which is
ordinary causal attention, so the first `top_k × block_size` positions (2048
in MiniMax-M3.1-Flash) take the dense path on whichever processor attention
runs on; past that, the selection and the attention over it run on the host.
The feed-forward is dense for the leading layers and then sigmoid-routed
experts with a selection-only bias, renormalized and scaled, beside one
always-on shared expert — all three with the `swiglu_oai` activation
(`min(g, 7) · sigmoid(1.702 · min(g, 7)) · (clamp(u, −7, 7) + 1)`). The
routed experts are NVFP4, whose per-tensor scale the file stores beside each
expert stack (`ffn_*_exps.scale`, one value per expert) and which is applied
to that expert's output; on the host they take a fused integer dot (16-value
sub-blocks against `int8` activations) rather than being dequantized, and
the GPU has no NVFP4 kernel. A raw completion gets no BOS token, and reasoning is
framed by `<mm:think>`/`</mm:think>`; a role that suppresses reasoning
prefills `</mm:think>` alone, which is what the model's own template writes for
a turn without it. Tool calls are read from its `<invoke name="…">` blocks,
with one element per argument. The vision tower shipped beside it is a
separate file and is not loaded.

Flint (`flint`) is a pre-norm stack whose attention is grouped (32 query
heads over 4 key/value heads of 128 in flint-v1.1) with an RMSNorm on each
query and key head. `attention.sliding_window_pattern` names, per layer,
whether attention sees the last `attention.sliding_window` positions (the
query's own included) or the whole prefix, and `attention.rope_pattern`
whether the layer rotates; in flint-v1.1 the two agree, so the
sliding-window layers rotate the whole head and the full-attention layers
carry no position at all. Each query head has a learned sink: one more
logit in its softmax, which takes a share of the attention and contributes
no value. Attention runs on the host, on every processor configuration. The
feed-forward is dense on the first `leading_dense_block_count` layers and
then sigmoid-routed experts, renormalized and scaled, beside an always-on
shared expert (the file's `expert_shared_count` shared experts stored as one
wider network). A turn ends at the next turn's role marker — `<|user|>`,
`<|observation|>` or `<|developer|>` — which the file lists in
`tokenizer.ggml.eog_token_ids`, and generation stops on every token that
list names. Reasoning is framed by `<think>`/`</think>`, and tool calls are
read from `<tool_call>` blocks with `<arg_key>`/`<arg_value>` pairs.

GLM-5.3-Flash (`glm5-next`) runs on the CPU path only, and is the model in
this server assembled most nearly out of parts other models here already
brought. A file that declares `glm5next` carries the same tensors and keys
under that prefix, and loads as the same model. Its trunk is the `kimi-k3` / `bailingmoe3` pair — three Kimi Delta
Attention layers to every one absorbed latent attention layer, read from the
per-layer `attention.head_count_kv` array where `0` marks a recurrent one —
with the KDA output gate factored through a `kda.head_dim` bottleneck the
way the decay gate already was. Its residual is `deepseek4`'s: not a vector
but `hyper_connection.count` parallel streams, mixed down to one vector on
the way into each sub-layer and scattered back on the way out, by weights a
low-rank projection predicts per token and a Sinkhorn normalization makes
doubly stochastic. Its FFN is the leading-dense-then-routed-experts MoE of
`glm-dsa`, under `deepseek4`'s pre-activation `swiglu_clamp_exp` limit,
which here applies to the dense blocks too.

Three things are its own. **Nothing rotates.** `rope.dimension_count` is
`0`: the latent layers are position-free, and position reaches the model
only through the causal mask, the order the recurrent layers see tokens in,
and the indexer's intra-pool bias below. **The indexer is pooled.** Where
`glm-dsa` scores every earlier position one by one, this one groups
positions into fixed pools of `attention.indexer.kpool` and scores one
pooled key per pool — a per-channel convex mix of its members' keys,
weighted by a softmax over a second, independent gate projection plus a
learned intra-pool position bias. The cut then takes whole pools, never part
of one, and the query's own trailing incomplete pool is attended on top of
the `attention.indexer.top_k` budget rather than out of it. Below
`indexer.top_k` positions the selection cannot change the answer — every
visible pool fits, and the pools plus the tail are exactly the causal
window — so the scoring pass is skipped there. **The streams collapse to a
mean**, where `deepseek4` collapses them with a mixer of its own. The
multi-token-prediction block these files carry (`blk.45`) is a draft head
and is not run, and the vision tower shipped beside them
(`mmproj-*.gguf`) is a separate model that this server does not load.

Serving it needs nothing new. Its vocabulary is the `glm4` byte-level BPE
pre-tokenizer this server already had, and its template opens the reply
inside a `<think>` block that the model closes itself — so a
reasoning-suppressing role (`--review`) separates reasoning from answer
here exactly as it does for the other `<think>`-marked families, and every
other role reports the reasoning apart from the answer (`reasoning_content`
on the chat endpoints, a collapsed _Thinking_ pane in the console). Tool calls
come back in the
`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`
form GLM and Ling 3.0 share, already parsed. Like every recurrent family
here it has no per-position history, so a cached prompt prefix is reusable
only in full and it speculates only with `ORANGU_SPEC_RECURRENT`. Embeddings requests are not implemented.

DeepSeek-V4 (`deepseek4`) runs on the CPU path only, and differs from every
other family here in four ways at once: the residual stream is
`hyper_connection.count` parallel streams rather than one, mixed down and
back out per half-layer by weights the model predicts per token (the
out-mix is made doubly stochastic by a Sinkhorn normalization);
`attention.head_count_kv` is 1 and the value _is_ the key, so all 64 query
heads attend one shared vector per token, whose trailing RoPE dimensions are
rotated back out of the attention output again; `attention.compress_ratios`
gives each layer a sliding window plus either whole 128-token compressed
blocks or 4-token blocks chosen by the model's own lightning indexer, both
pooled by a per-dimension softmax over their members; and the first
`hash_layer_count` layers pick their experts from an integer
`ffn_gate_tid2eid` table indexed by token id rather than by score. Its
compressed blocks live in the same positional KV cache as its per-token
keys — one row per block — so context rollback, prefix reuse, and slot
persistence cover all of it. That cache is wide: on top of the shared
512-wide key each layer keeps its compressor's per-token value/score rows,
which for `DeepSeek-V4-Flash-0731` works out to roughly half a megabyte per
token of context across all 43 layers, allocated up front for the
prompt-plus-`max_tokens` budget of each request.

DeepSeek-V4.1 (`deepseek41`) runs on the CPU path only. It keeps
DeepSeek-V4's streams, shared key/value vector and experts, and changes five
things. Each sub-layer collapses the streams with the _previous_ sub-layer's
in-mix (the first attention reads stream 0, and the final collapse uses the
last FFN's in-mix, with no separate head). Compression ratios are `2` and
`1`, without overlap, and only the layers in
`attention.kv_source_layers` compress: every later compressed layer up to the
next source attends that source's blocks, each a normed latent followed by
an indexer key projected from it. Likewise only the layers in
`attention.indexer.source_layers` score the blocks, and the layers after
each reuse its `attention.indexer.top_k` choice. Past
`attention.indexer.candidate_source_layer`, a scoring layer considers only the
`candidate_top_k_blocks` blocks of `candidate_block_size` positions the
candidate source ranked best. And before each `ple.layers` layer, every
token gathers rows from one large table (`per_layer_token_embd`, stored as
`MXFP8`) at positions hashed from it and its predecessors in a compressed
vocabulary (`engram.token_map`). Those rows give every stream a gated value.
The table is read a row at a time and never loaded whole. The token ids the
hash reads back are kept in the positional KV cache beside the keys, so
rollback, prefix reuse and slot persistence cover them as well.
A DeepSeek-V4.1 prompt is prefilled in full-width chunks of 2,048 tokens
rather than chunks sized to the per-submission time budget: each pass reads
every layer's routed experts, so narrower chunks would add passes without
shortening any. `ORANGU_CHUNK_POLICY` and `ORANGU_PREFILL_BATCH` still
override both.

Muse-Glimmer (`muse-glimmer`) runs on the CPU path only. It is a dense
grouped-query decoder, and most of what it adds to the ordinary block it
borrows from families already here: a norm on both sides of each
sub-layer (`attn_norm`/`post_attention_norm`, `ffn_norm`/`post_ffw_norm`)
as Gemma has; per-head query and key norms; a sliding window of 2048 on
three layers in every four, the fourth attending the whole prefix
(`attention.sliding_window_pattern`); and a sigmoid gate on the attention
output as Kimi-K3 and Qwen3.5 carry — here its own `attn_gate` tensor,
projected from the same normed layer input as query/key/value and
multiplied into the attention output before the output projection. What
has no counterpart elsewhere here is that **the rotation runs on the
sliding-window layers only**: the full-attention quarter rotates nothing,
and nothing in the file says so. Its output logits are scaled
(`logit_scale`) and then soft-capped (`final_logit_softcapping`), and its
token embeddings are normalized on the way in. The multimodal projector
shipped beside the text weights (`mmproj-*.gguf`) is not used: gemma-4 is the
only family here that reads pictures.

This model's prompt format is worth knowing about, because an assistant
turn is several _messages_ rather than one. The chat template ends the
generation prompt at `<|start|>assistant` and leaves the model to write its
own recipient — `to=self` for a reasoning message, `to=user` for the
answer, `to=<tool>` for a tool call — before the `<|message|>` that starts
the text. The markers are control tokens and are filtered out like any
others; the recipient is ordinary text, and it is dropped too, so a reply
never begins ` to=user`.

Which messages you see is the server's **role**, the same switch that
governs reasoning everywhere else. A reasoning-suppressing role
(`--review`) shows the message addressed to you and nothing else; every
other role reports the reasoning in `reasoning_content`, apart from the
answer — the same treatment a `<think>`-style model's reasoning gets here.
Note that this model reasons on every turn: its template writes the
`reasoning_effort` level into the system block as its reasoning strength and
does not read the `enable_thinking` flag, so `--review` is what turns the
reasoning off in the reply, not in the generation.

Its tool calls — an `atem:`-namespaced `invoke` block — come back parsed
into `tool_calls`.

Muse-Spark (`muse-spark`, e.g. `unsloth/Muse-Spark-Open-816B-A42B-GGUF`)
runs on the CPU path only: every matmul still goes to the selected
backend, but no fused layer chain can express its layer. Its attention is
Muse-Glimmer's — the same gate, per-head query and key norms, and rotation
on the sliding-window layers only — with one addition: a weightless norm
over each head of the attention output, before the gate. Its sliding-window
pattern is a per-layer list rather than a period (46 of its 62 layers
attend a window of 2048), and the rotated layers take
`rope.freq_base_swa`. Behind the attention, every layer is a mixture of
experts — 256 of them, 8 per token, sigmoid-routed with a selection bias —
whose experts run in a narrower _latent_ space: the router scores the
full-width normed input, while the experts read it projected down
(`ffn_latent_down`, 8192 to 4096) and normed, and their sum is projected
back up (`ffn_latent_up`). Each expert's output is normalized before its
router weight applies; there is no shared expert. The norms after each
sub-layer differ from Muse-Glimmer's too: the post-attention one has no
weight, the post-FFN one scales before it normalizes, and both use the
file's `post_norm_epsilon`. And the residual is not an add: each sub-layer
leaves `stream × alpha + branch × beta`, with per-channel vectors the
converter resolved from one learned gate so that `alpha² + beta² = 1`.
The token embeddings are normalized on the way in and the logits scaled
and soft-capped, as for Muse-Glimmer.

Its prompt format, the dropped recipient and the role's choice of messages
are Muse-Glimmer's, above. Its template writes the reasoning strength into
the system block from `reasoning_effort` — `low`, `medium`, `high` or
`xhigh` — so this server's default, `medium`, applies unless
`[orangu-server].reasoning_effort` names another.

The `UD-Q4_K_XL` quant is 471 GiB in twelve shards, with about 42B
parameters active per token. Everything but the expert stacks — attention,
the latent projections, the routers, the embeddings and the output
projection — is about 21 GiB, and one token selects about 14 GiB of
experts. On a machine where those 14 GiB do not fit beside the 21 (31 GiB
of memory, say) no expert is still cached when it is wanted again, so the
server reads them with `O_DIRECT` into a small cache of its own and leaves
the page cache to the 21 GiB, which are wanted every token — the startup
line `[experts] … read with O_DIRECT` says so. Measured there on the CPU:
7.8 s a token, against 20.2 reading the experts through the mapping, where
they push the dense weights out of the page cache and the disk reads
41 GiB a token instead of 20. The drive is then busy almost nine tenths
of the time, at about 2 GiB/s, so little is left to win in software:
reading ahead on threads of its own was tried and decoded no faster.
`ORANGU_EXPERT_READ=mmap` restores the mapping.

Inkling (`inkling`, e.g. `unsloth/Inkling-Small-GGUF`) runs on the CPU path
only, and is the first architecture here that **rotates nothing** — no
layer applies a rotary embedding. Position reaches attention two other
ways. The first is a learned relative-position bias: each layer projects
its input to a small per-head vector and mixes it against a per-layer bank
into one additive term per query/key _distance_, so a key further back than
the bank is wide contributes no bias at all and a short bank still serves a
long prefix. The second is a causal depthwise short convolution — four of
them per layer, of the width `inkling.shortconv_kernel` gives: on the raw
key and value projections, and on the output of each sub-layer before its
residual add. Each carries the previous few inputs forward, which is state
that outlives a decode step, so it lives in the same per-sequence recurrent
slot Qwen3.5's linear-attention layers use. That state has no per-position
history, so it speculates only with `ORANGU_SPEC_RECURRENT`, exactly as for
the other recurrent families here.

The rest is assembled from parts already present: an alternating
sliding-window/full-attention pattern read per layer, per-head query and
key norms, `dense_block_count` leading dense layers, and sigmoid-routed
experts with a selection bias. Two things differ from every other
mixture-of-experts model here. The router emits one logit per routed expert
**plus** one per shared expert, and the selected routed weights are
normalized together with the shared ones rather than among themselves.
And the full-attention layers multiply every score by a factor that grows
with the context (`inkling.log_scaling_n_floor`,
`inkling.log_scaling_alpha`), so a long conversation attends differently
from a short one; below the floor that factor is exactly 1, which is why a
short prompt cannot tell whether it is implemented at all.

Its vocabulary is padded — `inkling.unpadded_vocab_size` names how many of
its rows are real tokens — and the padding rows are masked out of the
logits, since one of them can otherwise win an argmax and decode to
nothing. The audio and image inputs the model was trained for are out of
scope, as they are for every architecture but gemma-4: the
`mmproj-*.gguf` shipped beside the text weights is a separate model this
server does not load, and the audio embedding table is not part of the text
GGUF at all.

This model's prompt format types each message _body_ with a control token:
`<|content_thinking|>` opens the model's reasoning, `<|content_text|>` the
answer, and `<|end_message|>` closes either. The markers are filtered out
of the reply like any other control token, and which bodies you see is the
server's **role**, the same switch that governs reasoning everywhere else.
A reasoning-suppressing role (`--review`) shows the answer alone; every
other role reports the reasoning in `reasoning_content`, apart from the
answer. The model
reasons on every turn regardless — its template writes a thinking-effort
line into the system block and never reads the `enable_thinking` flag — so
`--review` turns the reasoning off in the reply, not in the generation.

Not implemented for this model: parsing its JSON tool invocations back
into `tool_calls` (a `<|content_invoke_tool_json|>` body
reaches you as its literal JSON).

Inkling 2 (`inkling2` and `inkling2_loop`, e.g.
`unsloth/Inkling-2-Mini-GGUF`) rotates nothing either, and takes position
from the same two places. What reaches a sub-layer is an attention over
depth: the outputs of the earlier blocks and the current stream, mixed by a
learned query. A file with a looped core keeps separate key/value and
convolution state for every pass, so its cache holds more layer slots than
the file has layers. Matrix products run on the selected backend and the
attention loop runs on the host. The vision projector shipped beside the
text weights is not loaded.

NemoChonk (`nemochonk`, e.g. `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`)
is a hybrid whose block is a mixer and, on most blocks, an FFN, each
chosen by the file's per-layer arrays: where `attention.head_count_kv` is
zero the mixer is a **gated delta product** — a delta-rule recurrence that
takes three key/value/strength updates per token, decays its state before
the first and is read by the query after the last — and elsewhere it is an
unrotated multi-query attention (one key/value head) whose positions are
chosen by a lightning indexer once a query can see more than
`attention.indexer.top_k` of them. The FFN is a two-matrix squared-ReLU FFN
where `feed_forward_length` is nonzero, a **latent mixture of experts**
where `expert_feed_forward_length` is (the routed experts run
`moe_latent_size` wide, beside a full-width shared expert), and absent
where both are zero. Every squared ReLU is soft-clamped,
`relu(16·tanh(x/16))²`. The residual is not one vector but
`hyper_connection.count` streams, all seeded with the token's embedding:
each sub-layer reads a fixed weighted sum of them and writes its output back
through a fixed mixing matrix, and the head reads them with its own
weights. Nothing is rotated anywhere. Only the attention blocks keep
per-position cache rows (plus the indexer's one narrow key per position);
the delta-product blocks keep a fixed-size state, so a long conversation
costs far less cache than its context length suggests. Where consecutive
layers are on a GPU, a decode step keeps the streams there between them and
leaves only the attention and the routed experts to the host; a smaller
`--context` leaves the card room for more such layers. Concurrent slots
decode as one batched step. The model writes its reasoning between
`[THINK]` and `[/THINK]`, which is returned as reasoning, and its tool calls
as `[TOOL_CALLS]NAME[ARGS]{…}`. Prompt lookup is on
although its verify runs partly on the host, so a reply that copies its
context decodes faster. The multi-token-prediction head (`mtp-*.gguf`) beside
the model is timed at start-up and used only where drafting with it is faster
than decoding; it then takes the place of prompt lookup. The vision projector
(`mmproj-*.gguf`) is not loaded.

Nemotron-H (`nemotron_h_moe` and the dense `nemotron_h`, e.g.
`bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` and
`bartowski/nvidia_NVIDIA-Nemotron-Nano-9B-v2-GGUF`) runs on the CPU
path only, and breaks the assumption every other architecture here shares:
a block is **not** an attention sub-layer plus an FFN sub-layer. It is one
or the other — or neither. Each block holds exactly one mixer under one
norm and one residual, and the file's own per-layer metadata says which:
where `feed_forward_length` is nonzero the block is a mixture-of-experts
FFN, where it is zero and `attention.head_count_kv` is nonzero the block is
self-attention, and where both are zero the block is a selective
state-space mixer. On the 30B-A3B model that is 23 state-space blocks, 23
expert blocks and just **6 attention blocks** across 52 layers, so the
great majority of the sequence mixing is recurrent and the key/value cache
covers a sixth of the depth. A long conversation therefore costs far less
cache here than its context length suggests.

Position enters this model **only** through the recurrence. There is no
rotary embedding on any layer — the attention blocks are unrotated, and the
`rope.dimension_count` and `rope.freq_base` the file still carries are
vestigial. What carries order instead is the state-space block: a causal
convolution `ssm.conv_kernel` taps wide over the projected input, then a
per-head recurrence whose state decays by a learned, input-dependent
timestep. That state is `ssm.inner_size / ssm.time_step_rank` by
`ssm.state_size` per head — rectangular, unlike the square accumulator the
gated-DeltaNet families here carry — and it is fixed, independent of how
long the conversation gets. Like every recurrent family here it has no
per-position history, so it speculates only with `ORANGU_SPEC_RECURRENT`.

Its expert layers differ from every other mixture-of-experts model here in
one respect worth naming: the FFN has **no gate projection**. Both the
routed experts and the single shared expert are squared ReLU —
`down(relu(up(x))^2)` — a two-matrix FFN rather than the three-matrix
SwiGLU everything else uses, and the shared branch is added at full
strength rather than being folded into the routing weights. The routing
itself is the familiar one: sigmoid probabilities, a correction bias that
steers the selection only, top-k, then normalization and a scale.

The file also carries a trailing multi-token-prediction block — an extra
`block_count` entry holding a self-contained draft head that predicts two
tokens ahead. Nothing in the trunk reads it. This server does run such heads
(see **Multi-token-prediction heads** above), but only where one is released
as its own file with a graph the engine implements; this one is a block of an
architecture whose head shape has no implementation here, so it is left on
disk. `plan`
reports it on its own `Draft head` line rather than folding it into either
of the two figures that decide whether a model is usable: it is neither
weight that must be resident nor weight that can stream, because it is never
read at all.

That shape is not unique to this model. `glm-dsa` and the whole Qwen 3.5
family do the same, and `unsloth/Qwen3.8-27B-GGUF` is the plainest example:
`block_count` is 65, `blk.64` is the draft head, and the trunk is the 64
blocks before it. All of them are handled the same way — the head is
identified from `nextn_predict_layers`, and the trunk stops before it. Only
[drafting](#multi-token-prediction-heads) reads it, for the architectures
whose head this server runs.

Not implemented for this model: embeddings requests, and reporting its
reasoning separately as `reasoning_content`. It reasons inline before
answering, with no marker tokens around the reasoning, so a
reasoning-suppressing role cannot separate the two.

Ling 3.0 (`bailingmoe3`, e.g. `bartowski/Ling-3.0-tiny-GGUF` and
`bartowski/Ling-3.0-flash-GGUF`) runs on the CPU path only. Its trunk is a
hybrid, and the file says so per layer: `attention.head_count_kv` is an
_array_, and a `0` entry marks a recurrent Kimi Delta Attention layer while
a nonzero one marks a full-attention layer. Three of the first for every one
of the second, so on the 24-layer tiny model six layers carry a key/value
cache and eighteen do not — a long conversation costs a quarter of the
cache its context length suggests. Like every recurrent family here it has
no per-position history, so it speculates only with `ORANGU_SPEC_RECURRENT`.

The delta-net layers are the same Kimi Delta Attention `unsloth/Kimi-K3-GGUF`
uses, and they share one implementation with it: a short causal convolution
`ssm.conv_kernel` taps wide over each of the query, key and value
projections, then a delta rule whose state decays **per dimension** rather
than by one scalar per head, then a gated per-head norm. What is specific
here is the _safe gate_ (`kda.safe_gate`): the log-decay is
`kda.gate_lower_bound * sigmoid(..)` rather than an unbounded
`-exp(A_log) * softplus(..)`, so the per-dimension decay lives strictly
between `e^lower_bound` and 1 and cannot reach 0 and erase the state.

The full-attention layers are multi-head latent attention in its absorbed
form — one compressed vector per token stands in for both key and value,
and each head's query is pushed through that head's key decompression up
front, so the cache never has to be expanded. Two things separate them from
Kimi-K3's: they **do** rotate (NORM-paired RoPE over
`rope.dimension_count` of each query head's tail and of the shared key
half), and their sigmoid output gate is one scalar per head rather than one
per value dimension.

Its experts are where the new shared machinery went. The routing is
DeepSeek-V3's — sigmoid probabilities, an `exp_probs_b` bias that steers the
selection but never the weights, renormalization, then
`expert_weights_scale` — plus **group-limited selection**, which no
architecture here had before: the experts are cut into
`expert_group_count` contiguous groups (8 on both released models), each
group is scored by the sum of its _two_ best members, only the best
`expert_group_used_count` groups (4) survive, and the top-k then runs over
those alone. A strong expert in a weak group is therefore not selected —
which is the point, and which a router that quietly ignored the grouping
would get wrong while still producing fluent text.

Tool calling works in the model's own format: it writes a call as
`<tool_call>name<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`,
which this server already parsed — with the wrinkle that this vocabulary
spells all six of those delimiters as _tokens_ rather than as text, so they
have to be exempted from the suppression that hides every other structural
token. Without that exemption the call reaches the parser as loose prose
and quietly becomes chat rather than an invocation.

Reasoning is inline, as it is for every `<think>`-tagged model here: the
tags themselves are vocabulary tokens and are hidden, but the reasoning
between them arrives as part of the answer rather than as a separate
`reasoning_content` field. A reasoning-suppressing role (`--review`) does
stop it at the source — the model's own template closes the block
immediately when `enable_thinking` is false, so nothing is generated to
hide.

Not implemented for this model: embeddings requests, and the trailing
multi-token-prediction head `Ling-3.0-flash` carries inside its
`block_count`, which is trimmed exactly as every other draft head here is.

A quantization label names the file's _dominant_ type, not its only one. A
K-quant block is 256 elements wide, so every tensor it covers needs a row
length divisible by 256; where a model's rows aren't, upstream's quantizer
substitutes a narrower type row by row. `unsloth/Qwen2.5-Coder-0.5B-Instruct-GGUF:Q2_K`
is the common case — its `embedding_length` is 896, which is 28 blocks of 32
but not a multiple of 256, so the file that download produces is mostly
`IQ4_NL` and `Q5_0`, with `Q3_K` only on the 4864-wide `ffn_down` rows and
`Q8_0` on the embedding table. Every one of those types is read, so the model
loads and runs; what the label predicts is the size, not a single tensor type.

Type coverage differs by backend. Only `cpu` reads every type listed above.
`vulkan` and `metal` — the same kernels — cover all of them except the three
`IQ1_*` types below `IQ1_S` (`IQ1_XS`, `IQ1_XXS`, `IQ1_XXXS`); `cuda`,
`opencl`, and `rocm` cover the float types, the legacy quants,
`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`, and `IQ4_NL`. What's missing in each case
is the `IQ*` types that index a lattice codebook the backend has no uploaded
buffer for. A model carrying a type the selected backend lacks is refused at
startup, naming each missing type, rather than failing partway through the
first request.

`IQ1_S`, `IQ1_M` and `IQ2_XXS` were in that missing list until recently, and
what they cost was whole models rather than speed: a "dynamic" 2-bit build
such as `unsloth/Qwen3.8-27B-GGUF:IQ2_XXS` is 96 `IQ1_M` and 48 `IQ2_XXS`
tensors, so the startup check refused the GPU for the entire file. All three
now have kernels, at the price of a codebook buffer that grew from about 15
KiB to about 33 KiB.

Six further types load that upstream cannot read at all: `Q4_0_4_4`,
`Q4_0_4_8`, `Q4_0_8_8`, and the `IQ4_NL_4_4`/`_4_8`/`_8_8` equivalents.
ggml retired those ids and upstream refuses such a file outright
("TYPE*Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking"). They are
ARM-SIMD \_pre-repacked* `Q4_0`/`IQ4_NL`: the packing interleaves 4 or 8
rows, and for the `Q4_0` family also flips a bit per nibble. That is a
lossless permutation, so orangu undoes it once when the model opens and
serves the result as ordinary `Q4_0`/`IQ4_NL`. Quality is identical to a
plain build of the same weights — bit-identical, not merely close — and no
GPU backend needs a kernel for any of them. One consequence worth knowing:
those tensors are held in memory rather than read from the mapped file,
because interleaving rows leaves no row with a contiguous range to be lazy
about.

Three further types are narrower still, and come from _outside_ the
upstream type numbering: `IQ1_XS`, `IQ1_XXS` and `IQ1_XXXS`, at 1.4375,
1.3125 and 1.1875 bits per weight. They are how a "dynamic" 1-bit release of a
very large mixture-of-experts model gets under its size target — the expert
stacks of `unsloth/Qwen3.8-2.4T-A95B-GGUF:Q1_0` are stored as `IQ1_XXXS`,
38 bytes per 256 weights. Each narrows exactly one field of `IQ1_S`, its
codebook index, from 11 bits to 10, 9 and 8, selecting from a 1024-, 512-
or 256-point subset of the same 2048-point lattice `IQ1_S` itself indexes.
Every other field keeps its `IQ1_S` meaning — the `f16` super-block scale,
the 3-bit sub-block scale, the `±0.125` delta — so orangu reads all three
through the same code path, bit-for-bit against the reference
implementation on both random blocks and real model tensors. Their ids are
64, 65 and 66, deliberately above the 42..63 range left free for upstream to
grow into, so a build without them rejects such a file rather than
misreading it; `list` prints anything in that gap as `reserved(N)` for the
same reason.

Not yet built, and out of scope for now: `/rerank`, LoRA for language models,
and audio input. Pictures reach a gemma-4 model through `image_url` parts, and
slots are saved and restored with `POST /slots/{id}?action=save|restore`.

See the Developer information chapter for how the GPU backends, request
scheduler, model forward passes, and GGUF inventory tooling work
internally.
