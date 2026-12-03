\newpage

# Speech recognition

orangu turns speech into text with speech-to-text models run on its own
engine: the spectrogram, the audio encoder and the decoder are all
orangu's code, and nothing beyond the models directory is needed. A
model is one GGUF file, and orangu tells its family from
`general.architecture`. This chapter covers the families, which models
to use, how to convert one, and how to transcribe with it.

Speech recognition is new. Today a model converts and a WAV file
transcribes from the command line; the `/v1/audio/transcriptions`
endpoint, push-to-talk in the terminal (Ctrl-S) and a microphone button
in the web console are being built on top of it.

## Model families

Speech-to-text models come in a few families. Many of them share their
first half, an audio encoder over a log-mel spectrogram, which orangu
reads from the same `audio.*` tensors whichever family carries it; what
turns the encoder's output into text is each family's own.

| Family | `general.architecture` | How it writes text | In orangu |
|---|---|---|---|
| Whisper | `whisper` | Its own text decoder, attending to the audio encoder | **Yes** |
| Higgs Audio v3 | `higgs-stt` | The shared audio encoder into a Qwen3 language model | Not yet |
| Voxtral Mini | `voxtral` | The shared audio encoder into a Mistral language model | Not yet |
| Qwen3-ASR | `qwen3asr` | Its own audio encoder into a Qwen3 language model | Not yet |
| Parakeet | `parakeet` | A Conformer encoder and a transducer | Not yet |
| wav2vec2 | `wav2vec2` | An encoder over the raw sound, letters by CTC | Not yet |
| Kyutai STT, Voxtral Realtime | `kyutai-stt`, `voxtral4b` | Streaming: text while the sound comes in | Not yet |

A file of a family orangu does not read yet is refused with its
architecture named.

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
of detecting it. Detection listens to the first thirty seconds, so name
the language when a recording starts with silence or music.

A window shorter than thirty seconds is encoded only as far as its sound
goes, plus a second, and never less than twenty seconds: below that,
speech other than English loses words. `--full-window` encodes every
window in full, as the encoder was trained, at about half again the time
for a short recording.

The file is a WAV: 8, 16, 24 or 32-bit integer or 32 and 64-bit float
samples, any number of channels (mixed to mono) and any sample rate
(resampled to 16 kHz).

## Languages

Which languages a model hears is the model's own: Whisper's are the
ones its tokenizer lists, from `en` to `yue`. These are the ones tested
with orangu so far, each by saying "Write a Hello World example in
Python":

| Language | Code | whisper-tiny | whisper-large-v3-turbo |
|---|---|---|---|
| English | `en` | Correct | Correct |
| Arabic | `ar` | Not usable | Correct; detected without `--language` |

A language not in the table is very likely to work with
`whisper-large-v3-turbo`, but has not been checked yet.

## What to expect, and what not

- **Thirty-second windows.** The audio encoder reads sound thirty
  seconds at a time. A longer recording is cut into back-to-back windows
  and the texts joined, with no overlap yet: speech that crosses a
  boundary can be cut in two, or a model can leave out the sentence it
  falls in.
- **The CPU only, for now.** The encoder runs on the CPU and takes about
  fifteen seconds for a short recording and twenty per thirty seconds
  with `whisper-large-v3-turbo` at `q6_k` on a laptop; the decoder is
  quick. The GPU backends come next.
- **No timestamps yet**, and no `srt` or `vtt` output.
- **WAV only.** FLAC, MP3 and the browser's formats are not read yet.
