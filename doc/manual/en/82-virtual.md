\newpage

# Virtual model internals

How a virtual model's file is made and laid out, how its data reaches a
prompt, and how to add a data source. Using one is the *Virtual models*
chapter.

## The base model

A virtual model has no weights. `base_model` names the model it runs on, in
any spelling `orangu-server` takes for a model: a path, a `MODEL` label from
`orangu-server list`, or `<user>/<model>:<quant>`. Name the quantization when
more than one is on disk, since the name alone means the first of them. An
`NR` changes with the models on disk and does not belong in a file.

Any model `orangu-server` can chat with is a base model. It must have a chat
template, because passages are attached to a chat message, and it cannot be
virtual itself. What makes a good one is following the passages it is given,
and a context that holds `max_tokens` for every turn of a conversation. The
small `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` is enough to try things out; use a
larger model where the answers matter.

A base model can also be one you make: train or convert it with `orangu-gguf`
(see *Building a model*), and name its file.

```sh
orangu-gguf -m ./my-model-BF16.gguf -q q4_k_m -o ~/models/my-model.gguf
```

## The manifest

```sh
orangu-gguf --virtual handbook.json -o ~/models/handbook.gguf
orangu-gguf --dump ~/models/handbook.gguf
```

| Field | Default | |
|:---|:---|:---|
| `name` | *required* | What a client sends as `model`. Unique on its server |
| `base_model` | *required* | The model it runs on |
| `instructions` | none | Added to the system message of every request |
| `max_tokens` | `2048` | The most prompt tokens the passages of one message take |
| `sources` | *required* | At least one of `{"source": …, "limit": …}`, highest priority first |

`source` is `directory`, `postgresql`, `mcp` or `prometheus`, each at most once, and `limit` is the
most passages a request takes from each configuration section of that kind (`5`). An unknown field is an error.

The base model is checked when it is on this machine: one without a chat
template is refused. When it is not, the file is written with a warning, since
the server may be another machine.

## The file

A GGUF file with metadata and no tensors:

| Key | Type | |
|:---|:---|:---|
| `general.architecture` | string | `orangu-virtual` |
| `general.name` | string | `name` |
| `orangu.virtual.version` | u32 | `1` |
| `orangu.virtual.base_model` | string | `base_model` |
| `orangu.virtual.instructions` | string | `instructions`; left out when there are none |
| `orangu.virtual.max_tokens` | u32 | `max_tokens` |
| `orangu.virtual.sources` | string array | The sources, highest priority first |
| `orangu.virtual.source.<source>.limit` | u32 | That source's `limit` |

`orangu::virtual_model` (`src/virtual_model.rs`) reads and writes it, and
refuses another version, a file with tensors, and a source it does not know or
that is named twice.

## From startup to prompt

| Module | What it owns |
|:---|:---|
| `src/virtual_model.rs` | The file and the manifest, and what may be a base model |
| `src/datasource/` | The `DataSource` trait, the settings of each kind, and the providers |
| `src/bin/orangu-server/virtual_models.rs` | Startup: matches files, sections and the loaded model |
| `src/bin/orangu-server/http/attach.rs` | Requests: search, trim, attach, remember, count |

`virtual_models::load` runs once the model is known and before its weights
are read, so a mistake stops the start early. The base model is compared as a
file, whatever it is called. Each source's `check` runs here.

Every section headed `[virtual:<kind>:<name>]` is a `SourceSection` with a provider
of its own, called `<kind>:<name>` wherever a client can see it. Reading the configuration
refuses a header that is there twice, and two sections for which
`SourceConfiguration::reads_same` holds: a directory is compared by its
resolved path, a database by its URL without the password, a metrics endpoint by its URL, and an MCP
server by its endpoint,
whatever else the sections set. A directory's cache therefore
belongs to one section.

`attach::Virtual` serves one virtual model:

- `attach_to_chat` is called by Chat Completions and `/apply-template` before
  compaction and rendering. Passages go in front of the message's text,
  between `<passage>` tags their own text cannot close.
- `attach_to_messages` is called first in `anthropic::prepare`, which
  `/v1/messages`, `count_tokens`, batches, sessions and `/v1/responses` share.
  Passages become `search_result` blocks, which the citation numbering then
  reads as it does a client's own.

- `attach_to_session` is called by the web console for a chat whose settings
  name the virtual model. It searches for the messages as they were typed, and
  attaches to them as the model reads them, with their files.

All sources are asked at once, each with a timeout. Passages are kept in the
file's order of sources, sections of one kind in turn, until `max_tokens`, counted with the model's own
tokenizer; the one that crosses it is cut.

What a message was given is remembered under a hash of the conversation up to
it, as the client sends it: without system messages and `cache_control`, which
change from turn to turn. Conversations that start alike have that hash in
common, so once there is a reply, the passages are remembered under its text
too, or under the id of its call if it has no text, and that is looked for
first. Later turns get the same passages back, so the
rendered prompt has the same start. The last message is always searched for
again, except when tool results or a started reply follow it. The memory holds
the most recently used messages and is lost on a restart, after which older
turns go without.

On a workers channel, a request naming a virtual model is served by the node
it reached: the data sources are that node's.

## Adding a data source

```rust
pub trait DataSource: Send + Sync {
    fn check(&self) -> BoxFuture<'_, Result<()>>;
    fn retrieve<'a>(&'a self, query: &'a Query) -> BoxFuture<'a, Result<Vec<Passage>>>;
}

pub struct Query { pub text: String, pub limit: usize }
pub struct Passage { pub source: String, pub title: Option<String>, pub text: String }
```

`check` answers at startup whether the source can be reached and read.
`retrieve` returns at most `limit` passages, best first.

1. Add the kind to `SourceKind` in `src/virtual_model.rs`. Its name is the one
   in the file and the second part of its configuration sections' headers. Any
   header that starts with `virtual:` is a data source's, and never read as an MCP
   server.
2. Add its settings to `SourceConfiguration` in `src/datasource/mod.rs`, with
   the keys `parse` requires, what two sections may not share in `reads_same`,
   and the provider `build` makes.
3. Write the provider as a module in `src/datasource/`.
4. Document the section in the *Virtual models* chapter and in
   `doc/etc/orangu-server.conf`.

Rules a provider follows:

- An error names the setting, and not the section: the caller adds that.
- An error's text goes to the log. It never quotes the search text, a passage,
  or a credential.
- Blocking work runs in `spawn_blocking`.
- A credential is never in the configuration in plain text. It is encrypted with
  `orangu::secrets`, for the place it is used at.
- The search text is data: bind it, never paste it into a query or a command.

The `directory` source ranks with BM25 (`datasource::words`). With an embeddings server,
`datasource::semantic` embeds the passages on a thread of its own, keeps the
vectors beside the extracted text, and ranks by cosine. The two rankings are
taken in turn: adding up their ranks instead lets passages that are middling in
both push out one that is best in words.

A PDF is read whole with `pdf::extract_whole`, and not with the reader of the
chat tools, which takes a window of pages and speaks to a model. Pages that look
like scans are left to the thread `datasource-ocr`; until it has read them the
file has a key of its own, `…-unscanned`, and nothing is kept on disk for it. The
key of a PDF includes whether OCR is installed, so installing it reads PDFs again.

The `postgresql` source keeps its password in the URL as `enc-v1-` and the
base64url of a nonce and AES-256-GCM's output, over the password filled up with
zeros to a multiple of 32 bytes. The user, hosts and ports are authenticated
with it, so an edited URL cannot send the password to another server.
`src/secrets.rs` holds this and the key file, and `orangu-server encrypt` is
its command.

Bearer tokens are kept the same way, by `datasource::token`, with the scheme, host
and port of the server authenticated. The `mcp` source takes these from the
endpoint of the section it names, so its token is opened when the source is
built, and not when its section is read.

The `mcp` source calls its tool through `orangu::mcp_http`, the client the
Messages API's `mcp_servers` use. It connects at the first request, keeps the
connection, and replaces one that breaks.

The `prometheus` source reads the text exposition format, and OpenMetrics where
it differs, on a connection of its own for each question. It ranks metrics with
the same BM25 as the documents, after taking names apart, dropping a plural's
`s`, and leaving out the filler words of the question, which would count as rare
in descriptions of one sentence.

`datasource::memory` is a provider over passages in memory, for tests.

## Tests

`http/virtual_tests.rs` makes a tiny base model, serves it with a directory
through the real router and engine, and reads the reply: the model's answer
depends on whether a passage reached its prompt.

The PostgreSQL provider's tests need a database they may create a schema in,
and pass without testing anything when none is given:

```sh
ORANGU_TEST_POSTGRESQL_URL=postgresql://user:password@localhost/database \
  cargo test --profile release-with-debug --lib datasource -- --nocapture
```
