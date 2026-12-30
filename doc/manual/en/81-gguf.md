\newpage

# Model building internals

This chapter is the developer's view of `orangu-gguf`
(`src/bin/orangu-gguf/`) — how the pipeline is put together, which
decisions are load-bearing, and what the tests are actually proving. The
user-facing chapter is *Building a model*.

## The modules

| Module | What it owns |
|:---|:---|
| `main.rs` | The command line, and the two pipelines (train, convert). |
| `manifest.rs` | The JSON manifest: every setting of a run, its default, and the licence policy. |
| `corpus.rs` | Cloning, and the walk that decides what counts as training text. |
| `wikipedia.rs` | Prose: which Wikimedia dump, and streaming article text out of it. |
| `vocab.rs` | Byte-level BPE: training the merges, and encoding with them. |
| `pack.rs` | Corpus text to token streams on disk, in two or four bytes a token behind a header, where each source's tokens lie, the share of each held back for validation, with the sources too small for one taken as one, how often each is drawn, conversations after the documents, and reading windows back. |
| `similar.rs` | Which documents are nearly the same: MinHash signatures propose, the shingles themselves decide. |
| `windows.rs` | Which window of the tokens each sequence trains on: every one once a pass, in an order computed from the seed; with weights, a ring of its own for each rate, which take turns. |
| `pipeline.rs` | Writing a GGUF file's tensors at other types: reading, encoding and writing overlapped, a slab of rows at a time. |
| `moe.rs` | The manifest's `moe` and `--moe`: which parts of a size's mixture of experts they change, and what is refused. |
| `sizing.rs` | Sizes by their name: reading `35B-A4B`, the shape that has those counts, and what counts as active. |
| `chat.rs` | The manifest's `conversations`: a JSONL line rendered with the chat template and split into what is read and what is learned. In a packed stream the top bit of an id marks a token not learned (`train::UNTRAINED`); its target is `train::IGNORED`, which the output head neither counts nor takes a gradient from. |
| `lora.rs` | The manifest's `lora`: a pair beside each adapted projection, which are the parameters such a run trains, and the `peft` directory, with the delta rule's value heads and Llama's query and key rows in the checkpoint's order. |
| `frozen.rs` | The weights a LoRA is trained beside: read from the mapped `init` file in its own type, a slab at a time, forward and transposed, with the pairs' part of each product and their gradients from the activations (`dB = s·dYᵀ·(X·Aᵀ)`, `dA = s·(dY·B)ᵀ·X`). |
| `init.rs` | The manifest's `init`: a model file's shape from its metadata, its tensors checked against that shape and read as `f32`, and its tokenizer for packing. The architectures that are only adapted take what their file leaves out as the server does. |
| `state.rs` | The manifest's `state`: in memory or in files of the work directory, and what is refused. |
| `model4.rs` | The two architectures trained whole, `qwen4exp` and `qwen35moe`, and the four only adapted, `llama`, `qwen2`, `qwen3` and `qwen3moe` (`Config::plain`): sizes, parameter layout, forward, backward. |
| `model.rs` | What both are computed with: the processor's matrix products, attention, RMSNorm, and the activation cache with its memory reserve. |
| `vector.rs` | Eight `f32` lanes with one recipe on every processor, so the elementwise loops round the same everywhere. |
| `gemm.rs` | Matrix products over strided operands, through the `rten_gemm` library. |
| `gpu.rs` | Finding the GPUs and their order, and the GPU matrix product measured against the processor's. |
| `accel.rs` | Training's products on a GPU: the kernels, the staging buffers, the weights kept on the card, and whether the routed experts are divided with it. |
| `npu.rs` | Training's products on a Rockchip NPU. |
| `aligned.rs` | The cache-line-aligned `f32` buffer, the pools that hand freed buffers out again, and the buffers kept in files. |
| `moments.rs` | AdamW's moments in BF16 or in a byte each, and the step over them. |
| `train.rs` | AdamW, the schedule, the loop, the fold of a batch's gradients, and the checkpoint. |
| `cotrain.rs` | A step's sequences spread over the gguf nodes of a `[workers]` channel. `Wire` keeps the last step's parameters and their version, codes the change once a step for every node, on a thread beside the step and a piece at a time so each is sent as it is ready, and decides per link (`Coding`, from `ORANGU_GGUF_WIRE`) from the link's measured rate and the coding's; a node answers `open` with the version it holds, so one that missed a step, or an older node that answers with nothing, is sent floats. |
| `wire.rs` | What co-training sends: a parameter change as the XOR of the bits, split into byte planes with the high two deflated, in blocks coded in parallel; a gradient as a bitmap of non-zero blocks and those blocks. Both are exact, negative zeros included. |
| `stages.rs` | `ORANGU_GGUF_STAGES`: elapsed time by stage. |
| `background.rs` | `--background`: the process detached with its output in the log file, and the progress lines of a terminal or a log. |
| `quant.rs` | Float encodings, block quantizations, and the per-tensor type rules. |
| `auto.rs`, `speed.rs`, `choose.rs`, `kl.rs`, `interval.rs`, `optimize.rs` | `-q auto`: what each type costs a tensor in error, what it costs in time on this machine, the choice between them, the KL divergence that checks it, how sure that is, and the order it all runs in. |
| `write.rs` | The GGUF writer, shared with the library (`orangu::gguf_write`). |
| `shards.rs` | Shard sets: model files split over several shards, and their metadata. |
| `node.rs`, `jobs.rs`, `spread.rs` | `--worker`: a gguf node on a channel, the importance, perplexity and KL chunks divided over the nodes, and quantization divided by rows. |
| `hf/` | Hugging Face checkpoints: `mod.rs` the conversion and its transforms, `llama.rs`, `phi.rs`, `gemma.rs`, `gemma3.rs`, `qwen35.rs`, `qwen4.rs` (both with the multi-token-prediction head), `glm.rs` (likewise), `bailing.rs`, `deepseek.rs`, `embeddinggemma.rs`, `flint.rs`, `inkling.rs`, `inkling2.rs`, `kimi.rs`, `minimax.rs`, `mistral4.rs`, `muse.rs`, `nemochonk.rs`, `nemotron.rs`, `qwen3next.rs` and `whisper.rs` the architectures' tables, `CONVERTED` in `mod.rs` the classes they are for, which a test holds against the architectures the server loads, `engram.rs` what a DeepSeek V4.1 file's table lookup hashes with, `reference.rs` the tests that compare a converted tiny checkpoint with reference logits (`testdata/`), `tokenizer.rs` `tokenizer.json` as `tokenizer.*` keys. |
| `inspect.rs` | `--info`, `--dump`, `--hash` and `--compare`. |
| `virtual_model.rs` | `--virtual`: a manifest checked against its base model and written as a virtual model's file, whose format is the library's (`orangu::virtual_model`). |
| `place.rs` | Where a model is read: a card (Vulkan or Metal, else CUDA or ROCm), Vulkan's cards together (`spread` fills them in order; `MultiDeviceBackend` and `LoadedModel::set_layer_devices`, on a clone when the loaded model is shared), or the cores; each model on a thread and a device of its own. |
| `eval.rs` | `--kl`: two files' predictions compared over a text, and the `quantize.eval.*` keys. |
| `imatrix.rs` | Importance matrices for `--imatrix` and `--calibration`: both file formats, measuring one (`orangu::engine::calibrate`, which runs the model through the library's engine where `place.rs` puts it while `orangu::engine::importance` records every block matmul's inputs; on a card `VulkanBackend::record_importance` adds the squares up beside each matmul and they are read back once a chunk, from every card of a spread model (`Backend::cards`); CUDA, ROCm and OpenCL record their host inputs), finding or downloading a repository's matrix, checking it against the planned tensors, and the `quantize.imatrix.*` keys. The weighted encoders are `encode_weighted` in `src/quantize.rs`, and the lattice types' in `src/quantize_lattice.rs`. |
| `shell.rs` | The bash/zsh/fish/PowerShell completion scripts `-s` prints. |

Each stage's output is a file in the work directory, and each stage reads
the previous stage's file rather than a value passed to it. That is what
makes the pipeline restartable at any point, and it is why the stages have
no shared state to speak of.

## The manifest is the interface

`Manifest` in `manifest.rs` is not a list of repositories with a few extras
bolted on — it is the whole description of a run, and every field but
`repositories` carries a `serde` default. That has two consequences worth
keeping:

- **The defaults live in exactly one place.** Not in `clap`, not in the
  scripts, not in the manual. A `default_*` function per field is verbose
  and it is the reason `a_manifest_of_material_alone_takes_every_default`
  can assert the whole set at once.
- **`deny_unknown_fields` is load-bearing.** A misspelled key that parsed
  and was ignored would train the default for a week and report success.

The command line keeps four overrides and the convert mode, and `build`
applies those overrides *onto* the manifest before anything reads it — so
there is one description of the run downstream, not a manifest plus a
parallel set of arguments that could disagree with it.

## Two kinds of corpus root

`corpus::Root` carries a per-directory file-size cap, and the reason is a
bug worth remembering. The cap — skip anything over a megabyte — is a
heuristic about *repositories*, where a large file is a minified bundle or
a generated table. Applied to the prose this tool downloads itself it threw
away every Wikipedia shard, silently: the run reported "1 too large" and
trained on a corpus a twentieth the size it should have been.

Cloned repositories get `Root::repository` and the cap; the prose
directory gets `Root::generated` and no cap. The prose also lives *beside*
`corpus/` rather than inside it, so the two roots never overlap and the
offline path (which walks `corpus/` whole) cannot pick prose up under the
wrong rules.

## The two architectures

A manifest's `architecture`, or `-a` on the command line, picks one of two
(`Arch`), both in `model4.rs`.

**`qwen4exp`** is the default. Its residual is several
streams wide, and every sub-layer sits between two hyper-connection steps:
an in-mix that reads the streams into one vector, and an out-mix that adds
the sub-layer's output back into each stream with a weight of its own.
Between the two is either a token mixer or the feed-forward:

- **The token mixer** is the gated delta rule in most blocks, and gated
  full attention in every `interval`-th. The delta rule is a recurrence over
  the tokens, computed a chunk of tokens at a time as matrix products from
  the state before each chunk. The chunk changes the result only by
  rounding, and `the_chunked_form_is_the_recurrence` holds it to the
  token-by-token definition.
- **The feed-forward** routes each token to a few experts beside a shared
  one. A router that sends everything to the same experts trains only
  those, so a load-balancing term is added to the objective; it is a
  training knob and not part of the written model. A `Size` carries its
  mixture, and the manifest's `moe` (`moe.rs`) makes a `Size` with parts of
  it replaced, so everything from `Config` on sees one description. The
  routed experts stay on the processor when their matrices would not fit
  one of the card's buffers (`card_for_experts`).

**`qwen35moe`** is the same module with the parts around the sub-layers
taken away. Its residual is one stream: the in-mix is an RMSNorm
(`attn_norm`, `post_attention_norm`), the out-mix a plain add, and an output
norm takes the place of the last in-mix. It has no indexer and no n-gram
embedding, and the delta rule's output gate is a SiLU rather than a sigmoid
(`OutputGate`). `Config::arch` decides each of these; the token mixers, the
experts and every product under them are the same code.

**`llama`, `qwen2`, `qwen3` and `qwen3moe`** are the same module once more,
for a LoRA beside a downloaded file only (`Arch::ADAPTED`, `Config::plain`).
Every block attends (`interval` 1), with no output gate, Q/K norms only where
the file has them, Qwen2's biases, and a dense SwiGLU (`SwigluOffsets`) or
routed experts without a shared one. A tied head reads the token embedding.
Llama rotates neighbouring pairs and divides by `rope_freqs` where the file
has it (`Rotation`). `init` takes these files and `build` refuses them without
`lora`, since no weight of theirs is stepped. `the_trainer_answers_as_the_references`
holds the forward to the reference logits of `hf/testdata`, and
`the_server_merges_what_was_trained` the pairs to what the server merges.

The server runs both, with the same arithmetic, so a file this tool writes
is served without a conversion step. `the_engine_serves_what_was_trained`
holds it to that: it trains a tiny model of each, loads the written file
with the engine, and compares the logits at every position.

**The multi-token-prediction head** is one more block behind either
(`Config::mtp`, `MtpOffsets`). `mtp_forward` norms the token's embedding and
the model's state one position earlier, joins them through `eh_proj`, and
runs an ordinary full-attention block over the result; `mtp_backward` hands
the gradient back to the state and the embedding, so the trunk learns from
it. Position `p` reads token `p` and the state at `p - 1`, and its target is
the model's own at `p`. The state is what the server exports: the streams
after the last block for `qwen4exp`, the residual after the output norm for
`qwen35moe`. A `qwen4exp` head carries an indexer, trained to predict where
its attention looks, while the attention itself reads every earlier
position, as the server runs it.

A head wired wrongly still gives right answers, since every draft is
checked, so nothing downstream would show the mistake.
`the_engine_runs_the_head_that_was_trained` is what does: it trains a tiny
model of each with a head, drives the head with the server's engine from the
written file, and compares its logits at every position with the trainer's.

## Forward and backward

There is no autodiff framework here. Each operation's backward is written
beside its forward, in `model4.rs` and `model.rs`, and the whole network is
one flat `f32` buffer (`Layout`) rather than a tree of tensors — so the gradient, and both
of AdamW's moments, are arrays of exactly the same length, and none of them
needs to know the architecture.

**Activations are kept while memory allows, and recomputed otherwise.** The
forward pass always keeps each block's *input*, and keeps a block's
intermediates while the cache has room for them; for the other blocks the
backward pass re-runs `layer_forward` on the input. Both give the same
gradients bit for bit, so how much is kept decides only the speed.

The room follows the machine. The first step keeps nothing and runs one of
the batch's sequences at a time, so its lowest point of free memory measures
what a sequence takes. More sequences then run at once on half of what that
step left above the reserve, and the cache grows into the other half. After
each step the cache moves by the step's lowest point of free memory: it
grows by half of what was left above the reserve, or shrinks by what was
missing. A step that went below the reserve, or kept fewer blocks
to stay above it, prints an `activations kept up to` line. When free memory
falls below half the reserve inside a step, the backward drops every
intermediate it still holds and recomputes them.
`ORANGU_GGUF_CACHE_MIB` and `ORANGU_GGUF_RESERVE_MIB`, under *Devices*, set
the ceiling and the reserve.

The probabilities of attention over every earlier position are never kept,
only recomputed in the backward, because the alternative is a
`[heads, tokens, tokens]` array that grows with the *square* of the sequence
length and would be the largest thing in the process. Where `qwen4exp`'s
indexer selects the positions a query reads, the probabilities over that
selection are kept with the block's other intermediates.

### The test that matters

`gradients_match_finite_differences` takes the largest-magnitude gradient
entry in *every* parameter tensor and compares it against a central
difference of the loss. It is the only thing standing between a wrong
derivative and a training run that looks healthy and learns nothing — a
wrong backward does not crash, it just converges to something worse, over
days.

Two details of that test are deliberate:

- The step is `1e-3`. A central difference has two error terms pulling in
  opposite directions: truncation, which falls with the square of the step,
  and the floating-point noise of subtracting two nearly equal losses,
  which grows as the step shrinks. At `1e-2` the truncation term alone is
  larger than the tolerance.
- The tolerance is absolute *plus* relative. The norms' gradients are
  genuinely tiny, and for those the noise floor — `f32::EPSILON * loss /
  step` — is the whole budget.

`attention_is_causal` is the other structural check: truncating the input
before an edited position must leave the loss bit-identical, which it can
only do if no earlier position ever saw a later one.

## The tokenizer's one hard constraint

The vocabulary is trained with the *same* pre-tokenizer split that a reader
applies. `SPLIT_PATTERN` in `vocab.rs` is the generic pattern, and the file
declares `tokenizer.ggml.pre = "gpt-2"`, which is what the reader resolves
to that pattern. Both also leave the last character of a whitespace run for
the word after it, so an indented line's word takes a space with it.

Getting this wrong does not fail loudly. It produces merges that the
encoder can never reproduce, so every prompt tokenizes into sequences the
model was not trained on, and the model appears merely bad. If the split
pattern on either side ever changes, they change together or not at all.

`Splitter` applies that pattern by hand rather than by DFA, because it is
one fixed expression run over every byte of the corpus twice. It is a
scanner for exactly the pattern's four classes and five alternatives — and
it is only a scanner where it can be sure: `\p{L}` outside ASCII is a
Unicode table, not a range, so any match that could involve a non-ASCII
byte is handed back to the pattern itself and the scan resumes after it.
The two must agree byte for byte, and three tests say so, one of them over
whatever corpus is on the machine.

Encoding merges by rescanning for the lowest-ranked pair — quadratic, and
the fastest thing there is at the length of a word. Past `RESCAN_MAX` bytes
it switches to a heap over a linked list, which is the same algorithm the
engine's tokenizer uses. Both paths must produce the same ids; a test runs
the same input through each.

The merge loop keeps pair counts incrementally with a lazily-validated
heap: a pair's count changes as other merges consume it, so the heap holds
stale entries by design and a popped entry is checked against the current
count before it is used. When a word is rewritten, its *whole* pair
multiset is subtracted and the new one added — doing it wholesale rather
than per-occurrence is what keeps a repeated symbol (`aaa` merging `aa`)
correct without a special case.

## The matrix products

Most of training's arithmetic is three products: the forward
(`matmul`, `x · wᵀ`), the input's gradient (`matmul_add_dx`, `dy · w`) and
the weight's gradient (`matmul_add_dw`, `dyᵀ · x`). A product goes to a GPU or
an NPU when that is the better place for it (see *Devices*), and otherwise
runs on the processor.

The forward packs the weights into panels two vectors wide
(`forward_packed`). A register tile holds several token rows, and each step
of the inner loop loads one panel line that all of its rows use. That
matters because a plain dot product needs two loads for every fused
multiply-add, which makes the loads its ceiling rather than the arithmetic.
A task takes a block of tokens by a few panels, sized so the panels stay in
the second-level cache while every tile passes over them. Products narrower
than a panel run as dot products over a few token rows at a time (`tile`).

Attention and the delta rule work on pieces of larger buffers, with a stride
between rows or columns. They go through `gemm::library`, which takes both
operands as strided views and needs no copy first.

`bf16_versus_f32_matmul`, an ignored test, times a product against one whose
weights take half the bytes. Run it before narrowing anything to save memory
traffic: it says whether the bytes are what a product waits for.

## Reductions run in a fixed order

A float sum is not associative, so a reduction whose grouping depends on
which thread stole what gives an answer that depends on it too. Two places
in the training loop reduce across the parallel split — the gradient norm,
and the weight gradient of every RMSNorm — and both sum partials by index
rather than through `par_iter().sum()` or `fold`/`reduce`, whose leaves are
whatever the work-stealing left behind.

This is not fastidiousness. The gradient norm scales every gradient through
the clip, so a difference in its last bits is a difference in the weights on
the next step, and compounding by the one after. The norm backward's groups are a
fixed 32 rows for the same reason — a thread-count dependent split would
make the answer depend on the thread count.

`the_same_seed_gives_the_same_weights_at_any_thread_count` trains a small
model of each architecture on one thread and on eight and compares the weights bit for bit.
A model that small has only one partial in its gradient norm, so the check
for that one is external: train a few steps and hash the written GGUF, at
one thread and at many.

**This holds on the processor, not across devices.** A GPU or an NPU rounds
a product differently from the processor, and which of them takes a product
or an expert can follow from measured times, which differ from run to run.
Those differences start in the last bits and compound over the steps, so two
runs of one seed on a machine with such a device can end with different
weights. `ORANGU_GGUF_DEVICE=cpu` keeps every product on the processor
when the answer has to be the same.

On a processor that multiplies `bf16` matrices itself (`BFMMLA` on Arm, as
on a Cortex-A720), every product whose sides are all at least 64 rounds
its two operands to `bf16` and sums in `f32`: the weights, their gradients
and the optimizer stay `f32`. That is two to three times the processor's
`f32` rate on the large products. The products inside attention, the
sparse-attention indexer's target and the delta rule, a chunk of positions
by a head's width, take the same path on the thread that runs their head,
when every side is at least 16; the softmax and the delta rule's state stay
`f32`. The answer still does not
depend on the thread count, but it is not the `f32` path's answer;
`ORANGU_GGUF_BF16=0` keeps the products in `f32`, and a line at the start
of a run says when `bf16` is in use.

## The mixture rules

`Q4_K_M` is not a file of `Q4_K` tensors. `plan_tensors` in `quant.rs`
decides every tensor's type in file order, and its `mixture` holds the rules.
Taking `Q4_K_M` on a dense model as the example:

| Tensor | Type |
|:---|:---|
| any 1-D tensor and every norm | `F32`, in every file type |
| `output.weight` | `Q6_K`; `Q8_0` in a `Q8_0` file; `Q5_K` in `IQ3_XXS` and the lattice types below it |
| `token_embd.weight` | the file's base type, or the output's type when there is no separate `output.weight` |
| `attn_v` / `ffn_down` in an outer block, or every third one between | `Q6_K` |
| everything else | `Q4_K` |

"Outer block, or every third one between" is `use_more_bits`: the first
eighth, the last eighth, and every third block in the middle. Spending the
extra bits there rather than spreading them evenly is what the M is; `_S`
spends less and `_L` more, and `mixture` holds one arm per file type
saying exactly where.

The rules need more than a tensor's name, so the planner is given a `Model`:
the architecture, the layer and head counts, the number of experts, and
whether an importance matrix is in use. Grouped-query attention is one
reason: with four or more query heads to a key/value head the value
projection is small enough that carrying it above the base type is nearly
free, and several of the mixtures take that trade. Experts are another: they
are not stored in layer order, so their layer comes from the name rather
than from a running count.

A block quantization needs its block to divide the row length, and a row
that 256 does not divide cannot be a K-quant or a lattice type at all.
`fallback` then picks the 32-wide type of about the same precision: a
K-quant becomes one of the round-number types, a lattice type or `IQ4_XS`
becomes `IQ4_NL`, and a row that 32 does not divide either becomes `F16`. The
plan records what it replaced, so the run *reports* the fallback rather than
silently writing a different file than the name promises.

### The multi-token-prediction block

`block_count` counts a head, so the rules that place a tensor by its block
see the head as the last one. Two things are its own. `shards.rs` gives
`groups` the head's tensors (`MtpBlocks`) as belonging in the first shard,
and every way of cutting a file goes through there. `imatrix::settle_head`
writes a head tensor as `Q4_K` where its type needs importances and the
matrix has none, which is every matrix measured by running the model.

### The types that are refused

`Ftype::parse` has two kinds of no. A round-number quantization other than
`Q8_0` (`Q4_0`, `Q5_1` and their family) is refused as a file type, naming the
format to use instead.
Everything else it does not know is refused as unknown, with the list of
what it does.

A third refusal depends on the run rather than the name. `IQ1_*`, `IQ2_*`,
`IQ3_XXS` and `Q2_K_S` need an importance matrix: at that width the search
only lands anywhere useful when it is told which weights matter, and a file
written without one loads, serves, and answers badly. A manifest that asks
for one of them without a `calibration` text is refused before training
starts (`Ftype::needs_importance`). A conversion is refused by
`imatrix::require`, which names the first tensor that has no importances.

Quantizing an already-quantized file is refused rather than supported.
Rounding twice is worse than rounding once from the original, and a tool
that quietly does the worse thing is a trap.

## Finding out where the time goes

Two instruments, and they answer different questions. Using the wrong one
is how an expensive stage stays invisible.

### `--flamegraph`: which code the CPUs are in

```sh
orangu-gguf manifest.json --flamegraph run.svg
```

Samples this process for the whole build — corpus, tokenizer, packing,
training and the write — and renders the flamegraph, the folded stacks
beside it, and a PNG with `--flamegraph-png`. There is no shell pipeline
and no external script: `perf record` is the only outside program, and
everything after it is `orangu::profiling`, which `orangu-bench` uses for
the same job on a running server.

A manifest with no steps left to run therefore profiles corpus
preparation, and one with steps profiles training — which is how the two
are told apart without a flag that could disagree with the manifest.

The thread pool is warmed before sampling starts, deliberately. `perf
record -p` attaches to the threads that exist at that instant and never
picks up ones created later, and rayon builds its workers on first use —
so on a run whose corpus is already packed, a recorder started any earlier
would sample the main thread and nothing else, and still produce a
perfectly confident-looking flamegraph of a program doing one thing at a
time.

### `ORANGU_GGUF_STAGES`: where the seconds go

```sh
ORANGU_GGUF_STAGES=1 orangu-gguf manifest.json
```

prints a table after the run: seconds in each stage of a training step,
its share of the run, and how many times it was entered. Each stage is
timed on the calling thread, around its parallel region rather than inside
it, so what it reports is elapsed time. When several of a batch's sequences
run at once their stages overlap, and the shares add up to more than the
run; `ORANGU_GGUF_SEQUENCES=1` runs them one at a time.

**This is the one that finds a narrow stage.** A profiler counts where the
CPUs are, so a stage running on one thread while the others sit idle takes
few of the samples and much of the time. Read the two together —
the profiler says which code, the table says whether it is slow because it
is *slow* or slow because it is *narrow*.

A conversion of a GGUF file prints one line instead, for each file written:
how long the reader, the encoder and the writer each worked, and how long the
encoder waited for the other two. The three overlap, so they add up to more
than the conversion. The reader and the encoder share the cores, and the
reader's time includes waiting for them. The encoder waiting for the reader
means the source's disk sets the pace; waiting for the writer, the output's.

### Conversion in slabs

`pipeline.rs` cuts each tensor into slabs of whole rows, 64 MiB of `f32` each.
A thread decodes the next slab while the current one is encoded, and
`gguf_write::write_with` writes the encoded pieces from a thread of its own.
The queues between them are bounded, so a conversion holds a few slabs however
large the largest tensor is, and what has been read of the source is dropped
from the process's memory.

Every type encodes a row on its own, so the bytes do not depend on where a
tensor is cut. A row fitted to an importance matrix is told its place in the
whole tensor, which decides the expert it belongs to.

A conversion divided over a channel's nodes decides what to divide from a timed
sample of rows, and reads and sends slabs as well. `-q auto` ranks a tensor's
rows a slab at a time and then reads only the rows it measures. A Hugging Face
checkpoint is read as its tensors are mapped and shares only the writer thread.

The predictions `-q auto` compares with are kept as each token's likeliest
entries and a sample of the rest, drawn in proportion to their probability, so
they do not grow with the vocabulary.

### Devices

Training runs on every processor core and shares its matrix products with
the accelerators the machine has:

- **A discrete graphics card** takes the large products, and the routed
  experts of a mixture-of-experts layer are divided between it and the
  processor in proportion to the speed each side measures, or stay on the
  processor alone where that measures faster. The forward and the backward
  each choose for themselves: their first calls alternate between the two
  ways, and a call now and then tries the other way again. At the end
  of a run a line for the forward and one for the backward report how many
  of their calls were divided, the rate of whole calls either way, each
  side's rate and the card's share.
- **An integrated GPU**, on a machine without a discrete card, takes the
  card's place when it runs a product faster than the processor does. The
  GPU has three kinds of product kernel: one stages its operands through
  workgroup memory, one reads them directly a float at a time, and one
  reads them four floats at a time; the last two each come with a 32 and a
  64 output tile per workgroup. The four-float kernel needs offsets, strides and
  depths that are multiples of four, and a product without them takes the
  fastest of the others. At the start one product is timed four times
  with each kernel, in turn, and on the processor, the best of each
  counting, and so is the fixed cost of one call. A
  line reports every rate, the call cost and the choice, and the fastest
  kernel is the one used. An integrated GPU slower than the
  processor, but at least a quarter of its rate, takes a share of the
  mixture-of-experts layers instead, divided as for a discrete card, while
  every other product stays on the processor. When no GPU comes up, a line names the adapters that were
  seen, or the error the integrated one gave.
- **A Rockchip NPU** multiplies in fp16 with fp32 sums, each operand
  scaled by a power of two so small gradients keep their precision. Each
  product shape is timed on the NPU and on the processor, and from then on
  runs on whichever was faster.
- **A CIX (Zhouyi) NPU** runs int8 graphs compiled with their weights
  fixed. Training's weights change every step, so it is not used, and a
  line at the start says so.

| Variable | Effect |
|---|---|
| `ORANGU_GGUF_DEVICE=cpu` | Keep every product on the processor. |
| `ORANGU_GGUF_DEVICE=integrated` | Pass over a discrete card, so the integrated GPU is the one probed and used. |
| `ORANGU_GGUF_BF16=0` | Keep the processor's products in `f32` where it could multiply them in `bf16`. |
| `ORANGU_GGUF_CARD_SHARE=0.4` | Give the card this fraction of the routed experts of every mixture-of-experts layer, instead of measuring. `0` measures: a training run times these layers divided between the card and the processor and on the processor alone, uses the faster way for the forward and for the backward, and tries the other now and then. |
| `ORANGU_GGUF_CARD_MIN_MFLOP` | Smallest product sent to the card, in MFLOP. |
| `ORANGU_GGUF_CARD_RESIDENT_MIB` | Card memory for weights kept between products. |
| `ORANGU_GGUF_CARD_SETS` | Sets of staging buffers the card's products share; a product waits while all are in use. Each set grows to the largest product it has carried. The default is 2. |
| `ORANGU_GGUF_NPU_MIN_MFLOP` | Smallest product offered to the NPU, in MFLOP. |
| `ORANGU_NPU_WEIGHTS_GB` | NPU memory for product buffers, in GiB. |
| `ORANGU_GGUF_SEQUENCES` | How many of a batch's sequences run at once, each with a gradient buffer of its own; `0` runs one in the first step and sizes it from what that step left above `ORANGU_GGUF_RESERVE_MIB`. |
| `ORANGU_GGUF_CACHE_MIB` | The most memory for block intermediates kept from the forward pass for the backward, in MiB, shared by the sequences that run at once; blocks past it are recomputed. `0` recomputes every block. By default there is no ceiling: the cache is empty in the first step and follows what each step leaves above `ORANGU_GGUF_RESERVE_MIB`. |
| `ORANGU_GGUF_RESERVE_MIB` | Memory left free for the rest of the machine, in MiB. A block's intermediates are kept only while the memory available stays above it after them; after each step the cache grows by half of what the step left above it, or shrinks by what it fell short. Below half of it within a step, the intermediates still held are dropped and recomputed. The default is an eighth of the machine's memory, and at least 4096. |
| `ORANGU_GGUF_MAPPED_POOL_MIB` | Freed buffers of 2 MiB and more kept for reuse by any thread, in MiB. The default is half the machine's memory; while free memory is below `ORANGU_GGUF_RESERVE_MIB` the pool is emptied and keeps nothing. |
| `ORANGU_GGUF_PREFAULT_BLOCKS` | How many blocks ahead of a sequence's backward pass its gradient memory is made ready, on a thread of its own; `0` leaves that to the backward pass. The default is 2. |

## Sizes by name

`sizing::sized` goes over the widths, depths, expert widths, experts used and
shared widths, works out how many experts each needs for the total, and keeps
the shapes whose two counts are within `CLOSE` of the name. The count without
experts is a straight line in the depth, so two layouts for each width give all
of them. `unlikeness` ranks what is left: how near the counts are, the depth
usual for the width, the share of a token's parameters that are experts, and
how many and how wide those are.

The result is part of what a checkpoint is checked against, so a change to the
search breaks `resume` for runs already started. `a_name_keeps_its_shape` pins
a few for that reason. The search adds, multiplies and divides, and calls no
library function whose rounding differs between systems.

`Config::counts` is the one definition of *active*: everything but the routed
experts a token is not sent to, and no multi-token-prediction head.
`inspect::counts` is the same over a file's tensors.

## Moments in fewer bytes

`moments.rs` keeps the moments as `bf16` or `8bit` in the same `Aligned` buffers,
as bytes. The floats are stepped where they lie and never pass through it. The
others go block by block: 64 values of both moments are read into `f32`, stepped,
and written back. Blocks follow one another over the whole flat buffer whatever
tensors they belong to, so weight decay is looked up by position.

An `8bit` block is a shared exponent and a byte a value. The byte is the top of
an `f32` with its exponent counted from the shared one, so coding is integer
arithmetic on the float's bits. Of the second moment it holds the root. A root
that is not zero is never coded as zero, because the step divides by it. Rounding
to the nearest would lose an update smaller than half a byte's step every time,
so the rounding takes a chance that is right on average: a hash of the step and
the parameter's position, which keeps a run the same on any number of threads and
after it is resumed.

## State in files

The weights, the gradient and the two moments are each an `Aligned::state`. It
is a shared mapping of an unlinked file once `aligned::keep_state_in` has been
called, and otherwise the buffer its caller names, so nothing that computes
knows where they are. `state::settle` calls it for a manifest whose
`state` is `disk`, and refuses a state that does not fit before the corpus is
fetched. It does not move one to disk by itself: the load is heavy enough to
take an external drive offline.

Three things differ with the state in files. The optimizer goes through each
tensor a window at a time and asks for the next one, so every core works where
the disk is being read. A pass asks for a block's weights while the block before
it runs. And the gradient is not zeroed before a step that copies the first
sequence's over it. None of them changes a value: on the processor alone, the
model is the same bit for bit.

Per-sequence gradients stay in memory. Each is as long as the model but holds
only the blocks not yet folded, and is mapped without reserving its whole
length.

## The writer's invariant

Every tensor's data offset follows from the types and shapes alone, so the
whole header can be written before any weight is encoded — which is what
makes writing a file larger than memory ordinary rather than special. The
write loop asserts, per tensor, that the bytes written so far match the
offset the header recorded. A header that disagrees with the data by one
padding byte produces a file that reads back as plausible noise, and that
is a bad thing to find out about later.

## The checkpoint

`ORANGUCK`, which architecture it holds, the step, the config, then the
parameters and AdamW's two moments. The top byte of a moment's count says how
it is kept (`moments.rs`): zero for `f32`, so those are written like any other
floats. The file is written to a temporary file and renamed into
place, so an interrupted write cannot replace a complete checkpoint with
half of one.

Loading refuses a checkpoint of the other architecture, one with a
multi-token-prediction head where the run has none or the other way round,
or one whose config differs from the run's in any field. Resuming into a mismatched architecture would produce weights that
are numerically fine and completely meaningless.

## Extending it

- **A new named size**: add a `Size` to `SIZES` in `model4.rs`; both
  architectures take it. Any other size needs none, as `sizing.rs` finds it. The head count must divide by the key/value head
  count, and the hidden and both expert widths by 256 —
  `the_sizes_are_what_they_say` checks both. `tiny` and `smoke` are not two names for the same idea:
  `tiny` is the shape the unit tests use, and `smoke` is the shape a
  change is *measured* on, which is why it has grouped attention and
  matrices past a last-level cache.
- **A new weight format**: add an `Ftype` variant, its `file_type` number,
  its per-tensor rules in `mixture`, a block encoder, and its fallback
  in `fallback`. The round-trip test's tolerance should be set just above the
  error the encoder actually achieves, not loosely enough to hide a
  regression.
- **A new architecture**: a relative of these two is a variant of `Arch`,
  with a name, a checkpoint kind of its own and the parts it has in
  `Layout` and `file_metadata`; add it to the completion scripts. One that
  shares less is a module of its own behind `Network` in `train.rs`, which
  the loop and the checkpoint see it through. Give it a finite-difference test over everything its `Layout`
  lists, as both architectures have, so a new tensor is checked the moment
  it exists.
