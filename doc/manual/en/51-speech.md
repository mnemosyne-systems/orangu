\newpage

# Speech recognition

orangu turns speech into text with speech-to-text models run on its own
engine: the spectrogram, the audio encoder and the decoder are all
orangu's code, and nothing beyond the models directory is needed. A
model is one GGUF file, and orangu tells its family from
`general.architecture`. This chapter covers the families, which models
to use, how to convert one, how to transcribe with it, and how to serve
it.

A WAV file transcribes from the command line, `orangu-server` answers
`/v1/audio/transcriptions`, and you can speak to the web console and the
terminal client (see **Speaking to orangu**).

## Quick start

The recommended models, fetched into the models directory:

```sh
# Chat
orangu-server download unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
# Speech to text: Whisper is safetensors, so it is fetched and converted once
orangu-gguf -m openai/whisper-large-v3-turbo -q q6_k -o ~/models/whisper-large-v3-turbo-q6_k.gguf
# Text to speech: the model, its codec and its voice pack
orangu-server download cstr/qwen3-tts-1.7b-base-GGUF:Q8_0
```

and named in `orangu-server.conf`, where `speech` and `tts` are found
under `models` the way `model` is:

```ini
[orangu-server]
models = ~/models
model = unsloth/gemma-4-E2B-it-GGUF:Q4_K_M
speech = whisper-large-v3-turbo-q6_k.gguf
tts = cstr/qwen3-tts-1.7b-base-GGUF:Q8_0
```

`orangu-server` then starts with `Speech Yes` and `TTS Yes` in its
startup lines.

## Model families

Speech-to-text models come in a few families. Many of them share their
first half, an audio encoder over a log-mel spectrogram, which orangu
reads from the same `audio.*` tensors whichever family carries it; what
turns the encoder's output into text is each family's own.

| Family | `general.architecture` | How it writes text | In orangu |
|---|---|---|---|
| Whisper | `whisper` | Its own text decoder, attending to the audio encoder | **Yes** |
| TinyASR | `tinyasr` | Voice activity detection, a Zipformer2 encoder and a transducer; told the language, never detects it | **Yes** |
| Higgs Audio v3 | `higgs-stt` | The shared audio encoder into a Qwen3 language model | Not yet |
| Voxtral Mini | `voxtral` | The shared audio encoder into a Mistral language model | Not yet |
| Qwen3-ASR | `qwen3asr` | Its own audio encoder into a Qwen3 language model | Not yet |
| Parakeet | `parakeet` | A Conformer encoder and a transducer | Not yet |
| wav2vec2 | `wav2vec2` | An encoder over the raw sound, letters by CTC | Not yet |
| Kyutai STT, Voxtral Realtime | `kyutai-stt`, `voxtral4b` | Streaming: text while the sound comes in | Not yet |

A file of a family orangu does not read yet is refused with its
architecture named. TinyASR files say `audiocpp` in
`general.architecture` and `tinyasr` in `audiocpp.model_spec.family`;
orangu goes by the second.

## Whisper models

Any Hugging Face checkpoint of `WhisperForConditionalGeneration`
converts. These are the ones to choose from:

| Model | Parameters | F16 file | Mel bins | Notes |
|---|---|---|---|---|
| `openai/whisper-tiny` | 39M | 77 MB | 80 | Fast; English only in practice |
| `openai/whisper-base` | 74M | 145 MB | 80 | |
| `openai/whisper-small` | 244M | 485 MB | 80 | |
| `openai/whisper-medium` | 769M | 1.5 GB | 80 | |
| `openai/whisper-large-v3` | 1.55B | 3.1 GB | 128 | The most accurate |
| `openai/whisper-large-v3-turbo` | 809M | 1.6 GB | 128 | **Recommended**: large-v3's encoder, a four-layer decoder |

`whisper-large-v3-turbo` is the model to take for anything but English:
it is nearly as accurate as `large-v3` and decodes several times faster.
The small models are useful for trying things out, but they lose most
languages other than English.

The English-only checkpoints (`whisper-tiny.en` and the rest) and
distilled ones (`distil-whisper/*`) have the same architecture and
convert, but have not been tested yet.

## TinyASR models

TinyASR comes in packs of one to four languages, each a single GGUF that
holds the recognizer, its vocabulary and the voice activity detector.
They are small, run on the CPU, and write punctuation and capitals.
Nothing is converted:

```sh
orangu-server download amx-community/TinyASR-GGUF:Q8_0
orangu-server transcribe tinyasr-en-ru-uk-q8_0.gguf recording.wav --language ru
```

or, in `orangu-server.conf`, beside a chat model or as `model` on its own:

```ini
speech = amx-community/TinyASR-GGUF:Q8_0
```

| Pack | Languages |
|---|---|
| `ar` | `ar`, and regional ones such as `ar-EG` |
| `en-es-it-pt` | `en`, `es`, `it`, `pt` |
| `en-fa` | `en`, `fa` |
| `en-km` | `en`, `km` |
| `en-ru-uk` | `en`, `ru`, `uk` |
| `fr-de` | `fr`, `de` |
| `hi-mr-ur` | `hi`, `mr`, `ur`, `hi-Deva`, `mr-Deva` |
| `id-ms` | `id`, `ms` |
| `pl-cs-sk` | `pl`, `cs`, `sk` |
| `tr-az` | `tr`, `az` |
| `uz` | `uz-Latn`, `uz-Latin-Russian`, `uz-Cyrl`, `en` |
| `zh` | `zh-Hans`, `zh-Hant` |

`en-ru-uk` and `fr-de` have been tested with orangu. `en-ru-uk` is the
one pack published as `Q8_0`, `F16` and `F32` as well as `Q4_0`; the
other packs are `Q4_0` only and share one repository, so fetch the file
of the pack you want into the models directory and name that file in
`speech`.

What differs from Whisper:

- **The language has to be named**, with `--language`, `language` on a
  request, or `speech_language` in the client and the console. A request
  without it is refused with the pack's languages listed. English words in
  the other languages' speech are written as English.
- **The sound is cut at its pauses**, not every thirty seconds. Three
  seconds of silence end an utterance; the `en-ru-uk` and `en-es-it-pt`
  packs can also tell at a pause of half a second that the speaker has
  finished. An utterance longer than twenty seconds is cut at a pause or
  where it is quietest, and its text goes on across the cut.
- **`verbose_json` has one segment per utterance**, with its times.
- **Silence and noise without speech give no text**, as nothing is decoded
  where nobody speaks.
- **`--full-window` changes nothing.**
- **The model runs on the CPU whole**, whatever device the chat model is
  on: its matrices are too small to gain from one.

TinyASR's weights are under the GPL, version 3 or later, and its voice
activity detector's under the MIT license.

## Converting a model

Whisper is published as safetensors, not GGUF, so a model is converted
once with `orangu-gguf`. Download the checkpoint's `config.json`,
`generation_config.json`, `tokenizer.json`, `tokenizer_config.json` and
`model.safetensors` into one directory, or let `orangu-gguf` fetch them
by naming the repository:

```sh
orangu-gguf -m openai/whisper-large-v3-turbo -q q6_k -o whisper-large-v3-turbo-q6_k.gguf
```

`q6_k` is the one to use on the CPU: it encodes about half again as
fast as `f16` and transcribes the same. `f16` keeps the weights as
they are published. Either way the convolutions and the position tables
keep the checkpoint's type; they are small, and quantizing them is not
worth it.

The audio encoder is written under `audio.*` and the text decoder as a
language model is (`token_embd`, `blk.N.*`, `output_norm`), the same
layout the other families' GGUFs use.

## Transcribing a file

```sh
orangu-server transcribe whisper-large-v3-turbo-q6_k.gguf recording.wav
```

The text goes to standard output, and the model's family, the detected
language and the timings to standard error:

```
Write a hello world example in Python
whisper, language en, 3.5s of audio; load 0.37s, mel 0.01s, encode 13.82s, decode 1.14s (7 tokens)
encoder (1000 positions): conv 0.10s, norm+gelu 0.58s, matmul 11.04s, attention 1.33s, cross k/v 0.29s
```

`--language` names the spoken language (`en`, `ar`, `de`, ...) instead
of detecting it; TinyASR needs it. Detection listens to the first thirty seconds, so name
the language when a recording starts with silence or music.

Whisper encodes a window shorter than thirty seconds only as far as its
sound goes, plus a second, and never less than twenty seconds: below
that, speech other than English loses words. `--full-window` encodes every
window in full, as the encoder was trained, at about half again the time
for a short recording.

The file is a WAV: 8, 16, 24 or 32-bit integer or 32 and 64-bit float
samples, any number of channels (mixed to mono) and any sample rate
(resampled to 16 kHz).

## Serving speech

`orangu-server` loads a speech model beside its chat model with
`speech`, and a `qwen3tts` text-to-speech model with `tts` (see _Speech
generation_; `codec` and `voices` apply to it as they do to a `qwen3tts`
server):

```ini
[orangu-server]
models = ~/models
model = unsloth/gemma-4-E4B-it-GGUF:Q4_K_M
speech = whisper-large-v3-turbo-q6_k.gguf
tts = cstr/qwen3-tts-1.7b-base-GGUF:Q8_0
```

Both take a path or a model spec, as `model` does, resolved under
`models`. The `tts` model and the speech model's decoder run on the CPU;
the speech model's encoder runs on the chat model's GPU when it fits
there (below). There is no role flag for speech: a server whose `model`
is a speech model serves it alone, with no chat, on the CPU.

`POST /v1/audio/transcriptions` is OpenAI's: a multipart form with the
WAV as `file`, and `model`, `language` and `response_format` (`json`,
`text` or `verbose_json`). A server has one speech model, so any `model`
is taken, `whisper-1` included:

```sh
curl -F file=@recording.wav -F model=whisper-1 http://localhost:8100/v1/audio/transcriptions
```

```json
{"text":"Write a hello world example in Python","language":"en"}
```

`GET /v1/models` lists `speech` and `tts` under `capabilities`, and
`/props` names the speech model and its languages under `speech`.

In `orangu.conf`, a server section's `speech` is the name the client
sends as `model` on transcriptions. Behind `orangu-coordinator`, a
profile's `speech` and `tts` are passed to its server, and
transcriptions go to the profile with a `speech`, and `/v1/audio/speech`
and `/v1/audio/voices` to the profile with a `tts`.

### Where the encoder runs

A TinyASR model runs on the CPU. Whisper's audio encoder is the slow half
of a transcription. When the chat
model runs on a Vulkan or Metal device, the encoder runs there too, with
the cross-attention keys and values it hands the decoder. The decoder
writes one token at a time, which the CPU does sooner than a round trip
to a device, so it stays on the CPU.

On the device the encoder holds its weights and the buffers it encodes
a window with: about 600 MiB for `whisper-large-v3-turbo` at `q6_k`
(523 MiB of weights, 73 MiB working), and 40 MiB for `whisper-tiny` at
`f16`. It is placed after the chat model, and only where it moves no
layer of the chat model, shortens no context set with `context` and
takes no slot away. What it holds comes out of the KV cache's spare
room, so a server with no `context` set may take a shorter longest
request than it would without `speech`.

The server also times one of the encoder's layers on the device and on
the CPU as it starts, and an encoder that fits but runs slower there, as
it can on an integrated GPU, stays on the CPU. The log says where it
runs:

```
orangu-server: speech encoder on Vulkan/<device>: 523.07 MiB of weights, 73.24 MiB working
orangu-server: speech encoder on the CPU: it needs 622.46 MiB of device memory and 310.00 MiB is left beside the chat model and its KV cache
```

The encoder also stays on the CPU on a CPU server, when the chat model
is spread over several devices, and on the CUDA, ROCm and OpenCL
backends, which have no memory plan to count it in.
`orangu-server plan --json` counts it as `speech_device_bytes`.
## Speaking to orangu

**In the web console**, the microphone beside **+** records: click it,
speak, and click it again. `Esc` cancels. Browsers give the microphone to
pages on `https` or `localhost` only, so on a plain `http` address the
button is off and its tooltip says why. `tls_cert` covers the API port,
not the console: put an HTTPS reverse proxy in front of it, or tunnel it
with `ssh -L 8200:localhost:8200 <host>`.

**In the terminal client**, `Ctrl+S` records. It stops at a second
`Ctrl+S` or after 1.5 seconds of silence, and `Esc` cancels. It needs
`speech` in the server's section of `orangu.conf`:

```ini
[orangu]
server = main-server
speech_language = auto
reply_language = same
output = text
auto_send = on

[main-server]
endpoint = http://localhost:8100/v1
model = unsloth/gemma-4-E4B-it-GGUF:Q4_K_M
speech = whisper-large-v3-turbo-q6_k.gguf
```

| Key | Default | |
|---|---|---|
| `speech_language` | `auto` | The language you speak, as a code such as `en`; `auto` detects it, which TinyASR cannot |
| `reply_language` | `same` | The language of the answers; `same` leaves it to the model |
| `output` | `text` | `speech` also reads each final answer aloud |
| `auto_send` | `on` | `off` leaves the transcript in the input to edit |

The console has the same four under **Settings > Audio**, saved in the
browser.

The terminal client uses the system's own sound tools, the first one
found:

| System | Records | Plays |
|---|---|---|
| Linux | `pw-record`, `parecord`, `arecord` | `pw-play`, `paplay`, `aplay` |
| WSL | `parecord` | `paplay` |
| macOS | Not yet | `afplay` |

On Debian and Ubuntu, WSL included, `parecord` and `paplay` are in
`pulseaudio-utils`.

Answers are read aloud when the server has a `tts` model: the final
answer only, without its code blocks. A new message or recording stops
it. Qwen3-TTS speaks Chinese, English, French, German, Italian, Japanese,
Korean, Portuguese, Russian and Spanish; an answer in any other language
stays text, and orangu says why. A clip ends at the server's
`audio_max_seconds`, and orangu says so when an answer was longer.

Speech is made on the CPU and plays once the whole clip is ready. On a
laptop the 0.6B model took 20 to 30 times the length of the clip, over a
minute for one sentence, so `output = text` with **Play** suits long
answers better.

## Languages

Which languages a model hears is the model's own: Whisper's are the
ones its tokenizer lists, from `en` to `yue`, and TinyASR's the ones of
its pack. These are the ones Whisper was
tested with in orangu so far, each by saying "Write a Hello World example in
Python":

| Language | Code | whisper-tiny | whisper-large-v3-turbo |
|---|---|---|---|
| English | `en` | Correct | Correct |
| Arabic | `ar` | Not usable | Correct; detected without `--language` |

A language not in the table is very likely to work with
`whisper-large-v3-turbo`, but has not been checked yet.

## What to expect, and what not

Of Whisper; what differs with TinyASR is listed under _TinyASR models_.

- **Thirty-second windows.** The audio encoder reads sound thirty
  seconds at a time. A longer recording is cut into back-to-back windows
  and the texts joined, with no overlap yet: speech that crosses a
  boundary can be cut in two, or a model can leave out the sentence it
  falls in.
- **The encoder is slow on the CPU.** It takes about fifteen seconds for
  a short recording and twenty per thirty seconds with
  `whisper-large-v3-turbo` at `q6_k` on a laptop's CPU; the decoder is
  quick. On a GPU its matmuls move to the device, and its attention and
  norms stay on the CPU. How fast that is has not been measured on a
  real GPU yet.
- **Silence gives no text, when the model says so.** A window the model
  hears as silence (a no-speech probability above 0.6) is not decoded, so
  a silent clip transcribes to nothing rather than to a phrase like
  "Thank you." `whisper-large-v3-turbo` gives silence a no-speech
  probability near 0, and can still write a word like "you" for it.
- **No timestamps yet**, and no `srt` or `vtt` output; `verbose_json`
  has one segment per thirty-second window.
- **WAV only.** FLAC, MP3 and the browser's formats are not read yet.
