\newpage

# Image generation

`orangu-server` draws pictures as well as text. Point it at an image
model and every chat turn in the web console — and every
`/v1/chat/completions` or `/v1/images/generations` request — is answered
with a picture instead of a reply. This chapter is the practical side:
what to download, how to start the server, and what the web console's
settings do. The *Inference server* chapter's **Image generation** section
has the reference for every key, and the *HTTP endpoints* chapter the
API; the *Inference server internals* chapter says how the pipeline is
built.

For clips with sound, see the *Video generation* chapter, and for speech,
the *Speech generation* chapter.

![A 512 × 512 picture from the prompt "Create an image of a cat", eight
steps on a twelve-core ARM board](images/orangu-image-cat.png)

## The model, in four files

The recommended image model is **Qwen-Image 2.1** (Alibaba's 2026
text-to-image and image-editing model: a 7-billion-parameter transformer,
better typography and portraits than its predecessor, pictures with
**transparency**, and edits of a picture you give it), served from GGUF
like any language model. It needs three companions beside it, and the
server fetches all four with one command:

```sh
orangu-server download unsloth/Qwen-Image-2.1-GGUF:Q4_K_M
```

- **The transformer** — `qwen-image-2.1-Q4_K_M.gguf` from
  `unsloth/Qwen-Image-2.1-GGUF`, 3.9 GiB: the model that draws.
- **The text encoder** — `Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf` from
  `unsloth/Qwen3-VL-8B-Instruct-GGUF`, 4.8 GiB: the picture is
  conditioned on this model's reading of the prompt. Any quantization of
  it serves; one already under `models` is used rather than fetched.
- **The vision projector** — `mmproj-F16.gguf` from the same
  `unsloth/Qwen3-VL-8B-Instruct-GGUF`, 1.1 GiB: the text encoder's eyes,
  which let the model read a picture you attach and *edit* it (see
  **Editing a picture** below). Any of the repository's `mmproj-*.gguf`
  serves — downloading the encoder brings the one matching its
  quantization, and one already beside the encoder is used. Without it the
  model still draws; an attached picture is then only a starting point.
- **The VAE** — `vae/qwen_image_2.1_vae_bf16.safetensors` from
  `unsloth/Qwen-Image-2.1-FP8`, 644 MiB: turns the model's latents into
  RGBA pixels, and an attached picture's pixels back into latents.

A companion the models directory already holds is skipped, so a second
quantization fetches only itself. Any quantization of the transformer
works — `list` shows them as `Yes (qwen_image_2_1)`; `Q4_K_M` is the one
measured here. The text encoder is an ordinary language model — `list`
shows it, and it can be served alone — and the VAE is read as published.
The server recognises the model by its tensors, whatever the file's
metadata says.

There is no step-distilled adapter for 2.1, and none is needed: the model
is released to run forty steps *without* guidance, one transformer pass
each, and its prompt is run through the transformer once per picture
rather than once per step.

**Turbo.** `unsloth/Qwen-Image-2.1-Turbo-GGUF` is the step-distilled
checkpoint of the same model: the same transformer shape, the same three
companions, and pictures in **eight** steps instead of forty — five times
fewer transformer passes.

```sh
orangu-server download unsloth/Qwen-Image-2.1-Turbo-GGUF:Q4_K_M
```

`list` shows it as `Yes (qwen_image_2_1)` too. The server tells it apart
by `turbo` in the file name, and then samples on the fixed eight-step
schedule it was distilled for, with guidance off; `image_steps` and
`image_cfg_scale` left out of the configuration default to `8` and `1`
(`--init` suggests the same). Another step count reads that schedule at
evenly spaced points, which keeps its shape but is not what it was trained
for. `/props` reports `image.turbo`.

**Memory.** Serving at `Q4_K_M` takes about 10 GB of resident memory,
most of it the transformer and the encoder mapped from disk and shared
with the page cache — 11 GB with the vision projector — and 7 GB more
for the 8-bit copy of the transformer that makes it about twice as fast,
which the server makes only when the transformer runs on the CPU, the CPU
has an 8-bit matrix kernel (`i8mm`, `dotprod` or `AVX2`) and the machine has 21 GB
or more; a GPU keeps the file's own weights. A machine with 16 GB is
enough. Once it is ready the server reads its model files through in the
background, at the lowest disk priority, when they fit in half the
available memory (`reading the model files ahead …`): the
encoder and the transformer reach their devices on the first picture,
and from RAM rather than from a slow disk if any idle time has passed.

**Time.** A picture is minutes on a CPU, not seconds. On the twelve-core
ARM board this manual's numbers come from, a step costs 4.8 s at
256 × 256, 9.6 s at 512 × 512 and 50 s at 1024 × 1024. By default
(`image_cache = easy`) over half the steps reuse the last transformer
passes rather than run their own, so the defaults (1024 × 1024, forty
steps) take about 14 minutes and 512 × 512 at twenty steps about two.
The picture is close to, but not the same as, the one every step would
give; `image_cache = off` runs them all (about 34 minutes at the
defaults). Those numbers take a copy of the transformer's
weights as 8-bit integers (7 GB) that the server makes at startup when
the transformer runs on the CPU and the machine has at least 21 GB (`image_weights`, see the *Inference
server* chapter); without it a step is about twice as long at 512 × 512. A discrete GPU is faster; an integrated one usually is not, and the
server measures before it commits: under `backend = auto` it times one
transformer linear on the device and on the CPU and keeps whichever wins,
saying so at startup (`[image] calibration …`). When the text encoder has
to be split across several devices, it is planned against what the
transformer leaves on the selected one — the transformer runs every step,
the encoder once a picture, so the transformer is given the faster
memory first (`[vulkan] the head device plans against … for the picture
transformer`). The transformer is then timed on each of the devices
and on the CPU and runs whole on the fastest (`[image] transformer
placement …`) — not necessarily the device it fits on best. The VAE is
timed the same way, on one of its own convolutions, and runs on the CPU
when the CPU is faster there (`[image] VAE placement …`). Its wide,
low-resolution convolutions are timed again on the device, and run there
when the device is faster for them (`[image] VAE wide convolutions …`). With the
transformer on a device, each block's attention runs on the CPU in
chunks of the picture's tokens while the device runs the output
projection and the feed-forward layers of the chunks already done, so
the two work at the same time (`ORANGU_IMAGE_OVERLAP=0` runs them one
after the other). `ORANGU_IMAGE_DEVICE_HEADS=auto` also gives the device a
measured share of each block's attention heads (a number fixes the
share); it is off by default, since on the cards measured it made the
step less steady without making it faster. The log's `[image] overlap: …`
line says how the two sides waited on each other. Each block's
feed-forward layers run on the device as one submission, their
intermediate never coming back to the host. A transformer larger than its
card keeps as many leading blocks on it as fit and streams the rest
through a region of the card's memory, a block's weights crossing the bus
once a call rather than being read from host memory by every kernel
(`[image] transformer blocks … streamed`). The wait is never a
surprise: the startup log says what a picture at the defaults costs on
this machine, and the console counts it down.

The server answers before the text encoder's weights are on their device.
They are placed on first use, and reading them from a cold disk can take a
minute, so the server encodes one short prompt in the background as soon as
it is listening (`[image] text encoder ready in …`). A picture asked for in
the meantime waits for that to finish. The encoder only reads prompts into
hidden states: it has no paged KV cache and no prompt lookup, and its output
head is never used.

When the encoder has to be split (`device_split = cpu`, which the server
chooses itself when the transformer fills the selected card), each device is
first timed on one of the encoder's own linears at a prompt's width, and so is
the CPU. A device slower than the CPU gets no layers; the CPU runs them
instead (`[image] text encoder linear x 64 tokens: … — no layers there, the
CPU takes them`). An integrated GPU often loses this comparison: on the
machine this was measured on, a prompt took 6.6 s with the encoder on the
integrated GPU and 1.3 s on the CPU. An explicit `device_split` ratio is used
as given, without timing.

A VAE published as `bf16`, and a `BF16` vision projector, are converted at
load to the formats the kernels read. The first start writes the results to
`~/.orangu/cache/encoded/`, and later starts read them back
(`[image] re-encoded weights: 396 read back (1.60 GiB), 0 encoded and kept`).
An entry is named by a hash of the weights it was made from and of the
server build, so a changed model or a new build makes new entries rather than
reusing old ones. The directories of all but the two most recently started
builds are deleted. `ORANGU_IMAGE_ENCODED_CACHE=0` turns the cache off.

### Transparent pictures

Qwen-Image 2.1 draws with an alpha channel, and decides from the prompt
whether to use it. Its publishers' wording is the one to use:

> This is an RGBA image with transparency. *A cute cartoon dragon
> sticker.* The image has alpha channel and the background is
> transparent.

PNG, WebP, GIF and SVG keep the transparency; JPEG, which has none, shows
the picture on white.

### Editing a picture

Attach a picture and Qwen-Image 2.1 **edits** it: the text encoder reads
the picture together with the prompt, the picture's latents sit beside the
prompt inside the transformer, and a new picture is drawn that keeps what
the prompt does not ask to change — *make the apple green*, *change the
background to a beach*, *replace the text "BLOOM" with "orangu"*,
*remove the background*. The picture comes back at the attachment's
proportions, the longer side at the configured size.

![Editing: the picture on the left, attached with "Make the apple green.
Keep everything else the same.", gives the one on the right — 256 × 256,
twenty steps, under two minutes on the twelve-core ARM board](images/orangu-image-edit.png)

Write the prompt as an instruction. The transparency wording above works
here too: an edit of a transparent picture, or one asked to become
transparent (*remove the background*), comes back with its alpha
channel.

An edit costs a little more than a picture from a prompt alone: the
attachment is read once (about six seconds at 256 × 256, a minute and a
half at 1024 × 1024), and every step attends over its tokens as well as
the prompt's. The attachment is read at the picture's size but never
larger than it is itself (`image_reference_size = source`): a 256 × 256
photo edited into a 1024 × 1024 picture is read at 256 × 256, which is
as fast as a picture from a prompt alone and no less faithful, since
upsampling it adds nothing to read. `image_reference_size = output`
reads every attachment at the picture's size, as diffusers does. *Strength* does not apply — the whole schedule is run, the
attachment guiding it rather than being noised over.

#### Several pictures

Attach more than one picture and the edit reads **all of them**, in the
order they were attached: the prompt can name them as *picture 1*,
*picture 2* and so on — *put the person from picture 1 and the person
from picture 2 side by side in one portrait*. Each is read on its own at
the picture's size (as above), so they may differ in size and
proportions; the result takes the **first** attachment's proportions and
format unless the request names its own `size`. Every extra picture adds
its own read before the first step and its tokens to every step, so two
references cost roughly twice the encode of one.

Only an edit reads several pictures. A model that starts from an
attachment (Qwen-Image 2512, Qwen-Image 2.1 without its vision
projector, FLUX.2 [klein], MOSS-Image) starts from one, and a request
with more is refused with a message saying so rather than silently using
one of them; MiniMax-H3-Image takes none.

Without the vision projector (or with `vision = none` in the
configuration) an attachment is a starting point instead, as for
Qwen-Image 2512: see **Drawing** below.

### Qwen-Image 2512, the previous model

The earlier **Qwen-Image** (the 2512 release, 20 billion parameters) is
still served, as `qwen_image`, with four files:

```sh
orangu-server download unsloth/Qwen-Image-2512-GGUF:Q4_K_M
```

fetches the transformer (12.3 GiB), its text encoder
`unsloth/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M` (4.4 GiB), its VAE
`Comfy-Org/Qwen-Image_ComfyUI`'s `qwen_image_vae.safetensors` (243 MiB),
and the **Lightning adapter**
`lightx2v/Qwen-Image-2512-Lightning`'s
`Qwen-Image-2512-Lightning-8steps-V1.0-bf16.safetensors` (811 MiB), which
makes a picture in eight unguided steps instead of fifty guided ones. It
takes about 16 GB of resident memory with the adapter merged in, and at
the defaults (1024 × 1024, eight steps) about 20 minutes on the same
board. The two models' companions are different files and do not mix;
each finds its own.

### FLUX.2 [klein] 4B

**FLUX.2 [klein] 4B** (Black Forest Labs' compact text-to-image model, 4
billion parameters, Apache 2.0) is served as `flux2_klein`. It is the
smallest of the picture models — the quickest to draw and the lightest to hold —
and needs two companions, which the download fetches beside it:

```sh
orangu-server download unsloth/FLUX.2-klein-base-4B-GGUF:Q4_K_M
```

- **The transformer** — `flux-2-klein-base-4b-Q4_K_M.gguf` from
  `unsloth/FLUX.2-klein-base-4B-GGUF`, 2.3 GiB (`Q8_0` is 4.1 GiB).
- **The text encoder** — `Qwen3-4B-Q8_0.gguf` from `unsloth/Qwen3-4B-GGUF`,
  4.0 GiB. The picture is conditioned on three of its inner layers, which
  is why the 8-bit file is the one fetched; any quantization of Qwen3-4B
  under `models` is used instead (not Qwen3-Embedding-4B, which `list`
  marks as an embedding model).
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `black-forest-labs/FLUX.2-klein-base-4B`, 160 MiB. ComfyUI's
  `flux2-vae.safetensors` is read too.

`list` shows the transformer as `Yes (flux2_klein)`. Its file says
`flux`, the name FLUX.1 files carry as well; the server recognises
[klein] by its tensors, and a FLUX.1 or FLUX.2 [dev] file stays
`No (flux)`.

The `base` checkpoint is the undistilled model and is released to run
**fifty steps at guidance 4** — two transformer passes a step — which is
what `image_steps` and `image_cfg_scale` default to under it. A
step-distilled [klein] (a file without `base` in its name) defaults to
**four steps without guidance**. It draws in 16-pixel units, up to
2048 × 2048 (4 megapixels, Black Forest Labs' limit), and a
blank negative prompt is the empty one FLUX.2 is guided against. Every
prompt is read as 512 tokens — padded or cut — so a long prompt costs no
more than a short one, and words past the 512th are not read.

With the transformer on a graphics card, a guided step's two passes run
side by side (`ORANGU_IMAGE_PASS_OVERLAP=0` runs them one after the other),
and each block's attention is split by heads: the card takes a share
while the CPU computes the rest, the share measured each pass so both
sides finish together. `ORANGU_FLUX2_DEVICE_HEADS` fixes the card's
count instead (`0` keeps attention on the CPU); `ORANGU_IMAGE_HEADS_TRACE=1`
prints each pass's split. The CPU's share of the attention runs on a
thread pool of its own, so the other pass's lighter work is not held up
behind it (`ORANGU_FLUX2_ATTENTION_POOL=0` turns that off).

[klein] does not draw transparency, and an attached picture is a
starting point rather than an edit (see **Strength** below). There is no
adapter for it: `image_lora` stays `auto` (nothing) or `none`.

### MOSS-Image

**MOSS-Image Base** (OpenMOSS's text-to-image model: a 5-billion-parameter
transformer that renders text in pictures well and reads JSON layout
prompts, Apache 2.0) is served as `moss_image`. It needs two companions,
which the download fetches beside it:

```sh
orangu-server download unsloth/MOSS-Image-Base-GGUF:Q8_0
```

- **The transformer** — `MOSS-Image-Base-Q8_0.gguf` from
  `unsloth/MOSS-Image-Base-GGUF`, 5.1 GiB (`Q4_K_M` is 3.0 GiB; the
  8-bit file is the closest to the original).
- **The text encoder** — `Qwen3.5-9B-Q8_0.gguf` from
  `unsloth/Qwen3.5-9B-GGUF`, 8.9 GiB. Any quantization of Qwen3.5-9B
  under `models` is used instead; a fine-tune of the same shape (such as
  Ornith 1.5 9B) is not picked unless `text_encoder` names it.
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `OpenMOSS-Team/MOSS-Image-Base`, 240 MiB: FLUX.2's latent space with a
  smaller decoder. Without it, the FLUX.2 VAE decodes the same latents.

`list` shows the transformer as `Yes (moss_image)`. It is released to run
**fifty steps at guidance 3**, which is what `image_steps` and
`image_cfg_scale` default to under it; the negative pass of every step
leaves out block 22, as the reference pipeline does. It draws in 16-pixel
units, up to 2048 × 2048, and a blank negative prompt is the empty one. The prompt is
read in full (up to 4,096 tokens), so a JSON layout fits.

MOSS-Image does not draw transparency, and an attached picture is a
starting point rather than an edit. There is no adapter for it:
`image_lora` stays `auto` (nothing) or `none`. On a laptop with a 4 GB
RX 5500M a 512 × 512 picture at twenty guided steps takes about seven
minutes, the transformer on the card and the encoder on the integrated
GPU.

### MiniMax-H3-Image

**MiniMax-H3-Image** (MiniMax's text-to-image model: a 33-billion-parameter
transformer distilled to six steps without guidance) is served as
`minimax_h3_image`. It needs two companions, which the download fetches
beside it:

```sh
orangu-server download unsloth/MiniMax-H3-Image-GGUF:UD-Q4_K_XL
```

- **The transformer** — `minimax_h3_image_pruned-UD-Q4_K_XL.gguf` from
  `unsloth/MiniMax-H3-Image-GGUF`, 12.7 GiB (`UD-Q2_K_XL` is 8.1 GiB,
  `Q8_0` 20.5 GiB).
- **The text encoder** — `Qwen3-VL-32B-Instruct-Q4_K_M.gguf` from
  `unsloth/Qwen3-VL-32B-Instruct-GGUF`, 18.4 GiB. MiniMax-H3's text encoder
  is Qwen3-VL-32B-Instruct unchanged; the picture is conditioned on its
  fiftieth layer. Any quantization of it under `models` is used instead
  (not the Thinking model). The `qwen3vl_32b_minimax_h3-*.gguf` files of
  `unsloth/MiniMax-H3-GGUF` carry no tokenizer and are not read.
- **The VAE** — `vae/diffusion_pytorch_model.safetensors` from
  `MiniMaxAI/MiniMax-H3-Image`, 2.2 GiB: a vision-transformer decoder with
  16 pixels to a latent cell, run in 256-pixel tiles.

`list` shows the transformer as `Yes (minimax_h3_image)`. Its file says
`hyvid`, the name the MiniMax-H3 video GGUFs carry as well; the server
recognises the picture model by its tensors, and a video file stays
`No (hyvid)`.

It is released to run **six steps without guidance**, which is what
`image_steps` and `image_cfg_scale` default to under it; each step uses the
output head the model was distilled with for it, so another step count is
an approximation. It draws in **32-pixel** units, and the prompt is
read as written — no chat template — up to 4,096 tokens.

The model falls apart on small canvases: its makers give 4 megapixels and
up as its working range. A request under 512 × 512 in area is drawn at the
same aspect ratio on a canvas of at least that area and scaled down to the
requested size, so a 256 × 256 picture costs as much as a 512 × 512 one.
Larger sizes give more detail and cost more time, up to the 16 megapixels
(4096 × 4096) it draws directly: 3840 × 2160 is drawn whole.

MiniMax-H3-Image does not draw transparency, and it draws from text
alone: a request with an attached picture is refused, because the
published VAE has no encoder. There is no adapter for it: `image_lora`
stays `auto` (nothing) or `none`. Hold about 34 GiB of memory for the
three files. On a laptop with a 4 GB RX 5500M a 512 × 512 picture takes
about seven minutes, a minute a step.

## Starting the server

The image model is served in its own role, `image`, and `--image` is the
flag that asks for it:

```sh
orangu-server --image
```

That prints a table of the image models alone and pre-selects the one
used most recently (the first, when none has been) — Enter takes it. The
server then reports the companions it found and the wait:

```
qwen_image_2_1 text encoder …/Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf
qwen_image_2_1 VAE …/vae/qwen_image_2.1_vae_bf16.safetensors (int8)
[image] a picture at the defaults (1024x1024, 40 steps, guidance off) takes about 1 h 52 min here; image_size = 512x512, image_steps = 20, image_cfg_scale = 1 would be about 8 min
```

The first estimate comes from a startup calibration and is on the
pessimistic side; after the first picture it is the measured rate.

A configuration that names the model directly does the same without the
table, and `orangu-server -i` writes one — pick the image model at its
`model` prompt and the wizard asks for the picture keys, each offering
what the server does without it:

```ini
[orangu-server]
models = ~/.cache/huggingface/hub
model = unsloth/Qwen-Image-2.1-GGUF:Q4_K_M

[web]
port = 8200
```

Nothing else is needed: the defaults are the model's own — 1024 × 1024,
forty steps, guidance off. A config for this board would add
`image_size = 512x512` and `image_steps = 20` for pictures in minutes.
(For Qwen-Image 2512 the adapter under `models` is used because it is
there, `image_lora = auto`, and with it the steps and guidance the adapter
was made for: 8, off.) The keys, should you want them, are in
the *Inference server* chapter's **What a request gets**: `image_size`,
`image_steps`, `image_cfg_scale`, `image_negative_prompt`,
`image_strength`, `image_format`, and `image_lora` (`auto`, `none` for
the base model at its fifty guided steps, or another adapter's file —
the 4-step Lightning file halves the wait for a rougher picture).

The picker will not serve an image model in a language model's role
(`--code 16` is an error that says so), nor a language model under
`--image`; `bundle` refuses image models, which do not fit one file.

## In the web console

Open the console (`http://<host>:8200`, or whatever `[web].port` says). From
another machine this takes a `password` in the `[web]` section — see **Signing
in** in the *Inference server* chapter.
The topbar names the model; the gear at its right is **Settings**.

### Downloading from the console

**Settings › Models** is the model manager: the same table as
`orangu-server list`, with a download box above it. Type
`unsloth/Qwen-Image-2.1-GGUF:Q4_K_M` and press the download button; the
transformer and its three companions arrive together, with progress per
file. When it is there, its row's **Load** button restarts the
server on it — the console reconnects on its own — and from then on the
model name in the topbar is the image model and the pane's header says
`image` beside it.

### Picture settings

**Settings › Image** holds what every picture gets when the prompt does
not say otherwise. Each row has an **(i)** that explains it on hover.

![Settings › Image](images/orangu-image-settings.png)

| setting | choices | |
| :-- | :-- | :-- |
| **Size** | 256 × 256 up to 3840 × 2160 (HD, Full HD, QHD and 4K UHD, landscape and portrait), or *Other…* for any `WIDTHxHEIGHT` | Any size is drawn: one that is not a multiple of the model's unit (32 pixels for Qwen-Image 2.1 and MiniMax-H3-Image, 16 for the others) is drawn a few pixels bigger and cropped back, so 1920 × 1080 is 1920 × 1080. A preset larger than the served model draws is greyed, and names the size it would come out at; see **Sizes** below. 1024 × 1024 is the default; 2048 × 2048 is 2.1's native size, and hours on a CPU. 512 × 512 is a preview in minutes |
| **Steps** | 4, 8, 20, 40, 50, or a number | The time is linear in them. Qwen-Image 2.1 is made for 40, and 20 is a usable draft. For 2512, the 8-step adapter is made for 8, the 4-step file for 4, and the base model without an adapter needs 50. FLUX.2 [klein] base is made for 50, a distilled [klein] for 4, MOSS-Image for 50, MiniMax-H3-Image for 6 |
| **Seed** | a number, or empty | The number a picture is drawn from. The same seed draws the same picture again — but only with the same build, model, steps, guidance and size; change any of those and the seed alone does not bring it back. Empty (the default) draws a new one per picture, and the caption under each picture shows the seed it used |
| **Guidance** | Off, 4, 6, or a number | Classifier-free guidance pushes the picture towards the prompt and away from the negative one; it doubles the work of every step. Qwen-Image 2.1 is released to run with it off (stable-diffusion.cpp's examples use 6). For 2512: off under a Lightning adapter, which was trained without it, and 4 for the base model. FLUX.2 [klein] base: 4; a distilled [klein]: off; MOSS-Image: 3; MiniMax-H3-Image: off |
| **Negative prompt** | text | What the picture is pushed away from — *blurry, text, extra limbs*. Read only when guidance is on |
| **Strength** | 0 – 1 | For a picture started from an attached one (not an edit — see **Editing a picture**): how much of the schedule to run over it. 1 ignores the attachment's content and keeps only its size; 0 returns it unchanged; 0.6 keeps the composition and redraws the rest |
| **Format** | PNG, JPEG, GIF, WebP, SVG | What the picture comes back as. PNG and WebP are lossless and keep a transparent picture's alpha, JPEG smaller (a transparent picture on white), GIF one frame on 256 colours, SVG a document of the picture's size carrying it as PNG (there is no pixels-to-vector). A picture started from an attachment comes back in the attachment's own format |

Under the rows a line says what a picture at these settings costs on
this server — from the server's own measured rate, at the size the
picture is drawn at, before anything is sent — and updates as you change
them.

#### Sizes

Each model draws up to an area of its own: 1328 × 1328 for Qwen-Image
2512, 2048 × 2048 for Qwen-Image 2.1, FLUX.2 [klein] and MOSS-Image, and
4096 × 4096 for MiniMax-H3-Image. A larger size — typed under *Other…*,
set as `image_size`, or sent to the API — comes back at that area
instead, at the same proportions: 3840 × 2160 on Qwen-Image 2.1 is a
2720 × 1536 picture, and its caption says *2720x1536 (3840x2160 asked;
the largest this model draws)*. orangu does not scale a picture up: open
it in a picture editor such as GIMP for that. **Reset** puts the form back to
the configuration file's values.

The dialog's footer is shared by every pane: **Save** makes what the
panes hold the server's — these become the defaults every turn draws at,
from any browser, until the server restarts — and closes; **Cancel** (or
the ×, or Escape) drops the edits.

The usual rhythm on a slow machine: set **512 × 512** and **20 steps**,
Save, and send the prompt for a draft in a few minutes; when the
composition is right, set **1024 × 1024** and **40 steps** and send it
again for the picture. (With Qwen-Image 2512 and its adapter: 512 × 512
at 4 steps, then 1024 × 1024 at 8.) A seed is drawn per picture unless
**Seed** holds one, and every caption shows the seed it used; type it back
under **Seed** (or send `seed` to the API) to draw the same picture
again — with the same build, model, steps, guidance and size. A PNG also
carries the seed, steps and size as `tEXt` metadata, so a file saved out
of the console still says how it was made.

### Drawing

Type a prompt and send it. The robot blinks beside a countdown —
*Starting · 8m 20s*, then *Step 2/20 · 7m 05s* — which is the server's
estimate, corrected at every step. The reply is the picture at the size
set, with a save control under it that downloads the full-size file and
a caption with the size, steps and seed. Pictures are kept beside the
session and come back through **History**.

**Attach** a picture (the **+** menu's *Image* item; PNG, JPEG, GIF,
WebP and SVG are read) and, with Qwen-Image 2.1 and its vision projector,
the prompt edits it — see **Editing a picture** above; attach several
and the edit reads them all, in order. With Qwen-Image 2512, or 2.1
without the projector, the model instead starts from the one attachment
rather than from noise, running *Strength* of the schedule — a rough
sketch redrawn as a painting, or a photograph in another style. Either
way the picture keeps the (first) attachment's proportions and comes
back in its format.

A long picture can be stopped with the console's Stop button, or by
closing the tab: the work ends within seconds, at the next transformer
block. Ctrl+C on the server ends it as quickly, whatever it was doing.

### MCP servers, while you are there

**Settings › MCP** is the same dialog's third pane, unrelated to
pictures: the MCP servers named in `orangu-server.conf` for orangu
clients to use, with Add, Edit and Delete, written to the file by the
same Save. It is described with the configuration in the *Inference
server* chapter.

## Through the API

Everything the console does, a client can:

- `POST /v1/images/generations` is OpenAI's Images API with the local
  model's knobs added (`size`, `steps`, `cfg_scale`, `negative_prompt`,
  `seed`, `output_format`, and an `image` — one picture or an array of
  them — with `strength` to start from). `stream: true` sends a progress event per step, the first one
  — step 0 — carrying the estimate before any work.
- `POST /v1/chat/completions` on the same server treats the last user
  message as the prompt, and its `image_url` parts, in order, as the
  pictures to edit or start from; the answer is the picture as a markdown
  image.
- `GET /props` reports the companions, the adapter, the defaults, the
  measured rate and what a picture costs at it; `POST /props` sets the
  defaults — it is what the Image pane's Save calls.

All three are documented field by field in the *HTTP endpoints* chapter.

## What to expect, and what not

- **The first picture after a start is slower to announce than to draw.**
  The estimate comes from a startup calibration until a picture has been
  drawn; from then on it is within a few percent.
- **Qwen-Image 2.1 reads the prompt once.** Its prompt is run through
  the transformer before the first step and kept, so a long prompt costs
  seconds up front and nothing per step; guidance on runs the negative
  prompt the same way and doubles every step.
- **The first start with an adapter merges it** (Qwen-Image 2512) — the low-rank adapter is
  folded into the transformer's weights, a couple of minutes once — and
  keeps the result under `<models>/orangu-merged/` (8.6 GiB), so every
  later start maps it in seconds. Delete the directory to reclaim the
  space; it is rebuilt on demand.
- **Guidance and the negative prompt are optional.** Qwen-Image 2.1 and
  the 2512 Lightning adapter both run with guidance off, and then the
  negative prompt is not read; turning guidance on doubles the time.
- **The adapter's steps are the adapter's** (Qwen-Image 2512). The 8-step file at 4 steps
  draws, but softer; the 4-step file is the one made for 4 — half the
  wait of the 8-step one, for a visibly rougher picture at 1024 × 1024.
- **Small is not a preview of large.** Below 512 pixels the model drifts
  from the prompt; use 512 × 512 to check a prompt, not 256.
