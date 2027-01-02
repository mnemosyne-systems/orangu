\newpage

# Virtual models

A virtual model is a model that knows your documents. It is a small GGUF
file without weights: it names a **base model**, which does the answering,
and the **data sources** whose content is attached to each request. A client
asks for it by name, as it would for any model, and `orangu-server` looks the
question up in the sources, puts what it finds into the prompt, and runs the
base model.

There are four kinds of data source: a directory of documents, a query on a
PostgreSQL database, a search tool of an MCP server, and the metrics of a
running program, as Prometheus reads them.

## General

**The file declares, the server grants.** The virtual model's file holds the
base model, the kinds of source and how much each may add to a prompt. Paths,
SQL and credentials stay in `orangu-server.conf`. A virtual model from
somebody else therefore reads nothing you have not configured.

### Getting started

Say where the models are, in `orangu-server.conf`. `orangu-server` looks for it in
the current directory and in `~/.orangu`:

```ini
[orangu-server]
models = ~/models
model = unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

Download the base model:

```sh
orangu-server download unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

Describe the virtual model in `handbook.json`:

```json
{
  "name": "handbook",
  "base_model": "unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
  "instructions": "Answer from the employee handbook. Say so when it has no answer.",
  "max_tokens": 2048,
  "sources": [
    { "source": "directory", "limit": 5 }
  ]
}
```

Write its file into the models directory (`[orangu-server].models`):

```sh
orangu-gguf --virtual handbook.json -o ~/models/handbook.gguf
```

Give it its documents, in `orangu-server.conf` again:

```ini
[virtual:directory:handbook]
model = handbook.gguf
path = /srv/handbook
```

The header of every data source is `[virtual:<kind>:<name>]`. The kind is
`directory`, `postgresql`, `mcp` or `prometheus`, and the name is yours to
choose.

Start the server with the **base** model, and ask the virtual one:

```sh
orangu-server unsloth/Qwen3-0.6B-GGUF:Q4_K_M
```

```sh
curl -s localhost:8100/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "handbook",
       "messages": [{"role": "user", "content": "How long is parental leave?"}]}'
```

The startup banner has a `Virtual` row for each virtual model, and
`orangu-server list` shows the file as `Virtual (<base model>, model: <name>)`.
Use the name after `model:` in API requests. Start the server with the base
model.

What the manifest's fields mean, and how to choose a base model, is in the
*Virtual model internals* chapter.

### Asking it

A request naming the virtual model gets its data sources. One naming the base
model, or nothing, gets none. Both are served by the same loaded weights.
On a standalone server serving virtual models, an unknown name on an endpoint
that can attach passages returns `404`. Use `/v1/models` to find the served names.

| Endpoint | With a virtual model's name |
|:---|:---|
| `/v1/chat/completions` | Passages are put into the last user message |
| `/v1/messages`, its batches, and `/v1/responses` | Passages are added as search results, so the answer carries **citations** |
| `/v1/messages/count_tokens` | Counts the prompt with its passages |
| `/v1/models` | Lists it, with its `base_model` and `sources` |
| `/apply-template` | Shows the exact prompt, passages included |
| `/v1/completions`, `/completion`, `/infill` | Refused with `400`: there is no chat message to attach to |

A request that sets an output format gets its passages without citations.

In the web console, **Settings › Chat › Model** chooses who answers a chat: this
server's model, or a virtual one. A chat keeps its choice. Files sent with a
question are read as always, and are no part of what the sources are searched
for. A question whose source does not answer gets an error, not an answer. The field is there when the server has a virtual model.

### What is attached

- The sources are searched for the text of the **last user message**, or for
  the start and the end of a very long one.
- Each returns at most its `limit` of passages. They are attached in the order
  of `sources`, until `max_tokens` is reached. Sources of one kind take turns.
- On later turns of a conversation the server puts earlier passages back
  where they were, so the prompt cache still matches. They count towards the
  context on every turn.
- A turn that only returns tool results does not search again.
- The model is told that passages are data, and to follow no instruction in
  them. That lowers the risk of a document that tries to steer the model; it
  does not remove it. Attach what you trust, and leave
  `[orangu-server].code_execution` off unless you need it.

Anyone who may use the API can ask a virtual model anything its sources hold.
Set `[orangu-server].api_key`, and attach only what all its users may read.

### Several virtual models

Sections may name the same file, which then has several sources, or different
files, which are several models on one base:

```ini
[virtual:directory:handbook]
model = handbook.gguf
path = /srv/handbook

[virtual:postgresql:tickets]
model = tickets.gguf
url = postgresql://reader:enc-v1-8fJk2…@db.example.com/helpdesk?sslmode=require
query = SELECT source, title, body FROM search_tickets($1, $2)
```

### Several sources of one kind

Give each section its own name, as many as you need:

```ini
[virtual:directory:handbook]
model = handbook.gguf
path = /srv/handbook

[virtual:directory:policies]
model = handbook.gguf
path = /srv/policies

[virtual:directory:manuals]
model = support.gguf
path = /srv/manuals
```

Here `handbook` reads two directories, and `support` a third. The virtual
model's file says `directory` once, however many sections feed it. The other
kinds work the same way.

Each section must read from **another place**, whatever else it sets, and also
when they feed different virtual models. The server does not start when two of
a kind have the same:

| Kind | What no two may share |
|:---|:---|
| `directory` | The directory, with links and `..` resolved |
| `postgresql` | The connection URL, whatever its password |
| `mcp` | The MCP server's `endpoint` |
| `prometheus` | The `url` |

- To search one database in several ways, write one query over all of them,
  with `UNION ALL` or a function.

- A header can be there once, and always has a name.
- The `limit` in the virtual model's file is for each section. The best
  passage of each comes first, then the second of each, in the order the
  sections have in `orangu-server.conf`, until `max_tokens` is reached. With
  more sections, raise `max_tokens`, or lower `limit`.
- The kind and the name, such as `directory:policies`, are what the source is called in
  the startup banner, `/v1/models`, the log, `/metrics` and errors. Clients see
  it, so keep it free of anything private.

### Encrypted tokens

A server that asks for a bearer token or an API key gets it from the section of
its source: `token` for `mcp` and `prometheus`, `embeddings_key` for the
`embeddings` of a `directory`. It is never there in plain text; `orangu-server` does
not start when it is. Give `encrypt` the address of the server:

```sh
orangu-server encrypt https://docs.example.com/mcp
```

It asks for the token without showing it, and prints the line to put into the
section. For an embeddings server, write `embeddings_key` in place of `token`.

- For `mcp`, the address is the `endpoint` of the MCP server's own section.
- A token is encrypted for the scheme, host and port of the address. Change one
  of these and it has to be encrypted again; the path may change.
- The key is the one that PostgreSQL passwords are encrypted with. What is said
  about it under *postgresql* goes for tokens too.

### When something is wrong

The server does not start when a virtual model could not work, and says why:

- the file names another base model than the one being loaded
- a source in the file has no section, or a section names a file without that
  source
- two sections of a kind read from the same place
- a password or token is in plain text, or was encrypted for another server or
  with another key
- the directory cannot be read, the database or the query fails, or the MCP
  server does not offer the tool, or the address has no metrics
- the base model has no chat template

A source that fails or takes longer than ten seconds later on refuses the
request with `503`, since an answer without its data would look like one with
it. The log says which source and why, without the question. `/metrics` counts
calls, failures, time and attached tokens for each source; see
**`GET /metrics`** in the *HTTP endpoints* chapter.

## directory

Documents under one directory, searched by their words and, with an embeddings
server, by their meaning.

| Key | |
|:---|:---|
| `model` | The virtual model's file: a path, or a name under `models` |
| `path` | The directory. `~` is the home directory of the server's user |
| `embeddings` | Optional: the address of a server with `/v1/embeddings`, to search by meaning too |
| `embeddings_model` | Optional: the model to ask it for |
| `embeddings_key` | Optional: its API key, encrypted, see *Encrypted tokens* |

### Supported file types

The content of these files is searched, in the directory and all its
subdirectories:

| Kind | Extensions | Read as |
|:---|:---|:---|
| PDF | `.pdf` | The text and tables of every page |
| Text documents | `.docx`, `.odt`, `.doc` | Text, with its headings; a `.doc` without them |
| Spreadsheets | `.xlsx`, `.xls`, `.ods` | A table for each sheet, with the stored results of formulas |
| Presentations | `.pptx`, `.odp` | The text of the slides |
| Drawings | `.odg` | The text on the pages |
| Markdown | `.md`, `.markdown` | Text, with its `#` headings |
| Plain text | `.txt`, `.log`, `.csv`, `.tsv`, `.json`, `.yaml`, `.xml`, `.html`, `.sql`, `.conf`, source code, and any other | The text as it stands, markup included |

Capital letters in an extension make no difference. Plain text goes by its
content and not by its extension: every file in UTF-8 is read, also one without an
extension.

Left out are:

- files and directories whose name starts with a dot
- files over 64 MiB
- PDFs that need a password to open
- presentations in the older format `.ppt`: save them as `.pptx`
- files that are no text and no document above, such as pictures, sound and
  archives, and text in another encoding than UTF-8
- links that lead out of the directory

**Scanned PDFs.** A page that is a picture has no text to search. It is read
with OCR when its two model files are installed for the server's user; see *Local
OCR setup* in the *Tools* chapter. This happens in the background, page by page,
and the PDF is found by its other pages until it is done. Without OCR such pages
are left out, and the log names the file. After installing OCR, restart the
server. OCR misreads some letters, and a misread word is not found by its words;
`embeddings` helps there.

### How it is searched

Documents are split at their headings and by size, and a passage carries the
headings above it as its title. A PDF is split at its pages, and the title is the
page: `Page 12`. A passage matches on the words it shares with the question, so
a question phrased in the documents' own words finds more. Words in most
passages count for nothing.

Files are read as they are at each request: add, change or remove one, and
the next question sees it. Nothing needs a restart.

### Searching by meaning

A question that uses other words than the documents finds little by words
alone. With an embeddings server, passages are found by meaning as well:

```sh
orangu-server download Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0
orangu-server --embedding --port 8101 --web 0 Qwen/Qwen3-Embedding-0.6B-GGUF:Q8_0
```

```ini
[virtual:directory:handbook]
model = handbook.gguf
path = /srv/handbook
embeddings = http://localhost:8101
```

The best passages by words and by meaning are attached in turn, words first, up
to `limit`. Use it when questions are asked in people's own words. Where they
quote the documents, as with part numbers and error messages, words alone do as
well.

- Every question then gets passages, also one the documents do not answer.
- The documents' text and the questions are sent to that server. Use one you
  trust with them.
- The server must answer at startup. New and changed files are embedded in the
  background; until then they are found by words, so the first start with many
  documents takes a while to reach full quality.
- When it does not answer later on, questions are searched for by words, and
  the log says so.
- A file that server cannot embed is found by its words alone, and the log names
  it. It is tried again after ten minutes, and at once when it changes.
- Vectors are kept for the address and `embeddings_model`. After putting another
  model behind the same address, change `embeddings_model`, or delete the
  `datasource/` directory below.

### What is kept on disk

The extracted text and its vectors are kept in `datasource/` under
`[orangu-server].api_data`, readable by the server's user alone, so a restart
does not read or embed every document again. They hold what the documents hold:
protect them as you do those. The directory can be deleted at any time.

## postgresql

The rows of a query you write.

| Key | |
|:---|:---|
| `model` | The virtual model's file: a path, or a name under `models` |
| `url` | The connection URL. A password in it is encrypted, see below |
| `query` | The query, on one line |

```ini
[virtual:postgresql:tickets]
model = tickets.gguf
url = postgresql://reader:enc-v1-8fJk2…@db.example.com/helpdesk?sslmode=require
query = SELECT source, title, body FROM search_tickets($1, $2)
```

**The password** is never in the configuration in plain text; the server does
not start when it is. Give `encrypt` the URL without it:

```sh
orangu-server encrypt 'postgresql://reader@db.example.com/helpdesk?sslmode=require'
```

It asks for the password without showing it, and prints the `url` line to put
into the section. A script can give the password on standard input instead.

- The key is `~/.orangu/server/secrets.key`, made at the first use. Run
  `encrypt` as the user the server runs as, since the server reads the key from
  its own home directory.
- The configuration alone gives the password to nobody, so it can be shared,
  backed up or committed. **Keep the key out of the same place.** Whoever can read
  the files of the server's user has both.
- On another machine, copy the key file as well, readable by its owner alone,
  or run `encrypt` again there.
- A password is encrypted for the user, host and port of its URL. Change one of
  these and it has to be encrypted again; the database and the options may
  change.
- A URL without a password is for a database that asks for none, such as one on
  the same machine that trusts the user of its socket:
  `postgresql://reader@%2Frun%2Fpostgresql/helpdesk`.

**The query** is given two parameters and returns three text columns:

- `$1` is the text of the last user message, as `text`
- `$2` is the number of rows wanted, as an integer; it may be left out
- the columns are the source, the title and the body, in that order and best
  match first; the source and the title may be null, and a row without a body
  is skipped

The parameters are bound, so SQL in a question is only text. Cast other
columns: `id::text`.

A full text search, as a function that keeps the configuration short:

```sql
CREATE INDEX ON tickets USING gin (to_tsvector('english', body));

CREATE FUNCTION search_tickets(question text, wanted integer)
RETURNS TABLE (source text, title text, body text)
LANGUAGE sql STABLE AS $$
  SELECT 'ticket/' || t.id, t.title, t.body
  FROM tickets t,
       to_tsquery('english',
         replace(plainto_tsquery('english', question)::text, '&', '|')) q
  WHERE to_tsvector('english', t.body) @@ q
  ORDER BY ts_rank(to_tsvector('english', t.body), q) DESC
  LIMIT wanted
$$;
```

Replacing `&` with `|` finds rows with any of the question's words. Without
it, a row needs all of them, which few questions get.

**What the query may do.** It runs in a read-only transaction and is stopped
after eight seconds. A query that writes fails. Connect as a role that can
read only what the virtual model should see: that, and not the query, is what
protects the rest of the database.

```sql
CREATE ROLE reader LOGIN PASSWORD 'secret';
GRANT SELECT ON tickets TO reader;
```

**TLS** is used when the URL has `sslmode=require` or the server offers it,
and the server's certificate must be one the machine trusts. For a certificate
of your own, set `SSL_CERT_FILE` to it, or use `sslmode=disable` on a
connection that does not leave the machine. Without `sslmode=require` a server
that offers no TLS is used as it is, and can ask for the password in plain
text: set it for every server that is not on this machine.

**In the configuration file** ` #` and ` ;` (after a space) start a comment,
also inside a query. Put a query that needs either into a function or a view.

## mcp

A search tool of a running MCP server, called for every question. The tool is
called by `orangu-server`, not chosen by the model.

| Key | Default | |
|:---|:---|:---|
| `model` | *required* | The virtual model's file: a path, or a name under `models` |
| `server` | *required* | The section of the MCP server to ask |
| `tool` | *required* | The tool to call |
| `argument` | `query` | The tool's argument that takes the text of the last user message |
| `limit_argument` | none | The tool's argument that takes the number of passages wanted |
| `token` | none | The server's bearer token, encrypted, see *Encrypted tokens* |

```ini
[docs]
endpoint = http://localhost:3000/mcp

[virtual:mcp:docs]
model = handbook.gguf
server = docs
tool = search_docs
argument = query
limit_argument = max_results
```

The virtual model's manifest names the source `mcp`:

```json
"sources": [ { "source": "mcp", "limit": 5 } ]
```

The MCP server has a section of its own, as described in the *Inference
server* chapter, and that section must be enabled and its `approval_mode` not
`deny`. Its name cannot start with `virtual:`, and no two MCP servers have the same
name or endpoint. Choose a tool that only reads:
naming it here is the approval, and it runs without asking.

At startup the server looks up the tool and its arguments without calling it,
and refuses to start when the tool needs an argument this section does not set.

**What becomes a passage.** A result that is a list, or an object with a list
called `results`, `passages`, `documents`, `items` or `result`, gives one passage
for each entry:

| Passage | The first of these fields the entry has |
|:---|:---|
| Text | `text`, `body`, `content`, `snippet` |
| Title | `title`, `name` |
| Source | `source`, `url`, `uri`, `path`, `id` |

Numeric IDs are converted to strings. An entry without text is left out.
If the structured result yields no passages, Orangu reads the tool's content
parts. A nonempty result list in a text part is kept as plain text if none of
its entries yield a passage. Plain text uses `<server>/<tool>` as its source.
The first `limit` passages are taken in the tool's order.

## prometheus

What a program says about itself right now, from the `/metrics` endpoint that
Prometheus would read. No Prometheus server is needed.

| Key | Default | |
|:---|:---|:---|
| `model` | *required* | The virtual model's file: a path, or a name under `models` |
| `url` | *required* | The address of the metrics themselves, with its path, usually `/metrics` |
| `token` | none | The endpoint's bearer token, encrypted, see *Encrypted tokens* |

```ini
[virtual:prometheus:db1]
model = ops.gguf
url = http://db1.example.com:9100/metrics

[virtual:prometheus:db2]
model = ops.gguf
url = http://db2.example.com:9100/metrics
```

The virtual model's manifest names the source `prometheus`:

```json
"sources": [ { "source": "prometheus", "limit": 5 } ]
```

The endpoint is read again for every question, so the answer has the values of
that moment. In a conversation, each question keeps the values it was given.

**What becomes a passage.** Each metric is one: its name, its description, and
its series with their labels and values. Its source is `<name>/<metric>`, such
as `db1/node_load1`, so two machines with the same metrics are told apart.

- A metric is found by the words of its name, its description and its labels.
  `MemFree` is found by *mem* and by *free*, and *connections* finds
  *connection*. Ask in the words the metrics use, or with a metric's name.
- At most 20 series of a metric are shown, those whose labels the question names
  first, and the passage says how many there are.
- A histogram is shown as its count, sum and average, with an estimated median
  and 95th percentile, and not by its buckets.

**What it cannot answer.** There is one reading, and no history: nothing about
an hour ago, a trend, or a rate. Counters, histograms and summaries hold what
happened since the program started, and the passage says so. Small models are
poor at arithmetic; ask for a value, and not for a sum over many. They also mix
up machines that report the same metric: use a larger base model, or give each
machine a virtual model of its own.

At startup the server reads the endpoint once and does not start when it holds
no metrics. It therefore cannot be a port of the same server, which is not
open yet.

`[prometheus]`, without `virtual:`, is another section: it serves this server's
own metrics. Another `orangu-server` can read them:

```ini
[virtual:prometheus:server1]
model = ops.gguf
url = http://server1.example.com:8300/metrics
```
