// Writes the model the tests run: a real GGUF the real engine loads, small
// enough to make on the spot, whose answers are known in advance.
//
// It is a llama whose attention and feed-forward weights are zero, so what
// comes out of the network depends on the last token alone. Every
// token has its own random direction, and a token's row in the output matrix
// is the direction of the token it follows: the model walks a fixed chain.
// Each reply is such a chain, one token to a word, and the chat template picks
// the chain by looking at the question, ending the prompt in that reply's own
// marker token.
import { writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { REPLIES, SYSTEM_REPLY, DEFAULT_REPLY, FILE_NEEDLE } from "./replies.js";

const WIDTH = 256;
const HEADS = 4;
const CONTEXT = 131072;
// Work that changes nothing but the pace: an answer has to last long enough
// for a test to stop it, and come slowly enough for the page to keep up. The
// zeros are in the file once, however many tensors read them.
const LAYERS = 4;
const FEED_FORWARD = 8192;
const NORMAL = 1;
const CONTROL = 3;

// GPT-2's byte alphabet: a printable character for each byte.
function byteAlphabet() {
  const own = [];
  for (let b = 33; b <= 126; b++) own.push(b);
  for (let b = 161; b <= 172; b++) own.push(b);
  for (let b = 174; b <= 255; b++) own.push(b);
  const chars = [];
  let extra = 0;
  for (let b = 0; b < 256; b++) {
    chars.push(String.fromCodePoint(own.includes(b) ? b : 256 + extra++));
  }
  return chars;
}

function vocabulary() {
  const alphabet = byteAlphabet();
  const encode = (text) => [...Buffer.from(text, "utf8")].map((b) => alphabet[b]).join("");
  const tokens = [];
  const types = [];
  const follows = new Map(); // token -> the token before it
  const add = (text, type) => tokens.push(text) && types.push(type) && tokens.length - 1;
  for (const char of alphabet) add(char, NORMAL);
  const end = add("<|end|>", CONTROL);
  const special = {
    "<think>": add("<think>", CONTROL),
    "</think>": add("</think>", CONTROL),
  };
  for (const role of ["system", "user", "assistant"]) add(`<|${role}|>`, CONTROL);

  const chain = (name, { text, repeat }) => {
    let previous = add(`<|reply-${name}|>`, CONTROL);
    let first = null;
    for (const word of text.match(/<\/?think>|\s*(?:(?!<\/?think>)\S)+|\s+/g)) {
      const token = special[word] ?? add(encode(word), NORMAL);
      follows.set(token, previous);
      first ??= token;
      previous = token;
    }
    // Several replies end, each in a token of its own that stops the answer.
    if (!repeat) follows.set(add(`<|end-${name}|>`, CONTROL), previous);
    else loops.push([previous, first]);
  };
  const loops = [];
  for (const [name, reply] of Object.entries(REPLIES)) chain(name, reply);
  chain("system", SYSTEM_REPLY);
  chain("default", DEFAULT_REPLY);
  const ends = tokens.flatMap((t, i) => (/^<\|end/.test(t) ? [i] : []));
  return { tokens, types, follows, loops, end, ends };
}

function template() {
  const cases = Object.entries(REPLIES).map(
    ([name, reply]) => [reply.when ?? `'[${name}]' in q`, `<|reply-${name}|>`],
  );
  cases.push(["messages[0].role == 'system' and '[system]' in q", "<|reply-system|>"]);
  const picks = cases.map(([when, marker], i) => `{%- ${i ? "elif" : "if"} ${when} -%}${marker}`).join("");
  return (
    "{%- set q = messages[-1].content -%}{%- set turns = messages | selectattr('role', 'equalto', 'user') | list | length -%}" +
    "{%- for m in messages -%}{{ '<|' + m.role + '|>' + m.content + '<|end|>' }}{%- endfor -%}" +
    `<|assistant|>${picks}{%- else -%}<|reply-default|>{%- endif -%}`
  ).replaceAll("FILE_NEEDLE", FILE_NEEDLE);
}

// A small deterministic generator, so every run writes the same file.
function random(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Writer {
  parts = [];
  length = 0;
  push(buffer) {
    this.parts.push(buffer);
    this.length += buffer.length;
  }
  u32(value) {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(value);
    this.push(b);
  }
  u64(value) {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(value));
    this.push(b);
  }
  f32(value) {
    const b = Buffer.alloc(4);
    b.writeFloatLE(value);
    this.push(b);
  }
  string(text) {
    const b = Buffer.from(text, "utf8");
    this.u64(b.length);
    this.push(b);
  }
  pad(to) {
    this.push(Buffer.alloc((to - (this.length % to)) % to));
  }
}

export function writeModel(path) {
  const { tokens, types, follows, loops, end, ends } = vocabulary();
  const next = random(20261222);
  const embedding = new Float32Array(tokens.length * WIDTH).map(() => (next() < 0.5 ? -1 : 1));
  const output = new Float32Array(tokens.length * WIDTH);
  const point = (token, previous) => {
    for (let i = 0; i < WIDTH; i++) output[token * WIDTH + i] += 0.5 * embedding[previous * WIDTH + i];
  };
  for (const [token, previous] of follows) point(token, previous);
  for (const [last, first] of loops) point(first, last);

  const zeros = (...shape) => ({ shape, data: null });
  const ones = () => ({ shape: [WIDTH], data: new Float32Array(WIDTH).fill(1) });
  const tensors = {
    "token_embd.weight": { shape: [WIDTH, tokens.length], data: embedding },
    "output_norm.weight": ones(),
    "output.weight": { shape: [WIDTH, tokens.length], data: output },
  };
  for (let layer = 0; layer < LAYERS; layer++) {
    Object.assign(tensors, {
      [`blk.${layer}.attn_norm.weight`]: ones(),
      [`blk.${layer}.attn_q.weight`]: zeros(WIDTH, WIDTH),
      [`blk.${layer}.attn_k.weight`]: zeros(WIDTH, WIDTH / HEADS),
      [`blk.${layer}.attn_v.weight`]: zeros(WIDTH, WIDTH / HEADS),
      [`blk.${layer}.attn_output.weight`]: zeros(WIDTH, WIDTH),
      [`blk.${layer}.ffn_norm.weight`]: ones(),
      [`blk.${layer}.ffn_gate.weight`]: zeros(WIDTH, FEED_FORWARD),
      [`blk.${layer}.ffn_up.weight`]: zeros(WIDTH, FEED_FORWARD),
      [`blk.${layer}.ffn_down.weight`]: zeros(FEED_FORWARD, WIDTH),
    });
  }

  const text = (value) => (w) => (w.u32(8), w.string(value));
  const u32 = (value) => (w) => (w.u32(4), w.u32(value));
  const f32 = (value) => (w) => (w.u32(6), w.f32(value));
  const bool = (value) => (w) => (w.u32(7), w.push(Buffer.from([value ? 1 : 0])));
  const list = (type, values, put) => (w) => {
    w.u32(9);
    w.u32(type);
    w.u64(values.length);
    for (const value of values) put(w, value);
  };
  const metadata = {
    "general.architecture": text("llama"),
    "general.name": text("orangu webtest"),
    "general.alignment": u32(32),
    "general.file_type": u32(0),
    "llama.context_length": u32(CONTEXT),
    "llama.embedding_length": u32(WIDTH),
    "llama.block_count": u32(LAYERS),
    "llama.feed_forward_length": u32(FEED_FORWARD),
    "llama.attention.head_count": u32(HEADS),
    "llama.attention.head_count_kv": u32(1),
    "llama.attention.layer_norm_rms_epsilon": f32(1e-5),
    "llama.rope.dimension_count": u32(WIDTH / HEADS),
    "llama.rope.freq_base": f32(10000),
    "llama.vocab_size": u32(tokens.length),
    "tokenizer.ggml.model": text("gpt2"),
    "tokenizer.ggml.pre": text("gpt-2"),
    "tokenizer.ggml.tokens": list(8, tokens, (w, t) => w.string(t)),
    "tokenizer.ggml.token_type": list(5, types, (w, t) => w.u32(t)),
    "tokenizer.ggml.merges": list(8, [], () => {}),
    "tokenizer.ggml.eos_token_id": u32(end),
    "tokenizer.ggml.eog_token_ids": list(5, ends, (w, t) => w.u32(t)),
    "tokenizer.ggml.add_bos_token": bool(false),
    "tokenizer.chat_template": text(template()),
  };

  const w = new Writer();
  w.push(Buffer.from("GGUF"));
  w.u32(3);
  w.u64(Object.keys(tensors).length);
  w.u64(Object.keys(metadata).length);
  for (const [key, put] of Object.entries(metadata)) {
    w.string(key);
    put(w);
  }
  // The zeros first, then each tensor that has data of its own.
  const blocks = [new Float32Array(WIDTH * FEED_FORWARD)];
  const aligned = (n) => Math.ceil(n / 32) * 32;
  let offset = aligned(blocks[0].byteLength);
  for (const [name, { shape, data }] of Object.entries(tensors)) {
    w.string(name);
    w.u32(shape.length);
    for (const size of shape) w.u64(size);
    w.u32(0); // F32
    w.u64(data ? offset : 0);
    if (data) {
      blocks.push(data);
      offset += aligned(data.byteLength);
    }
  }
  w.pad(32);
  for (const data of blocks) {
    w.push(Buffer.from(data.buffer));
    w.pad(32);
  }
  writeFileSync(path, Buffer.concat(w.parts));
}

// A virtual model on `base`, reading a directory: metadata and no weights.
export function writeVirtual(path, name, base) {
  const w = new Writer();
  const text = (key, value) => (w.string(key), w.u32(8), w.string(value));
  const u32 = (key, value) => (w.string(key), w.u32(4), w.u32(value));
  w.push(Buffer.from("GGUF"));
  w.u32(3);
  w.u64(0);
  w.u64(7);
  text("general.architecture", "orangu-virtual");
  text("general.name", name);
  u32("orangu.virtual.version", 1);
  text("orangu.virtual.base_model", base);
  u32("orangu.virtual.max_tokens", 2048);
  w.string("orangu.virtual.sources");
  w.u32(9);
  w.u32(8);
  w.u64(1);
  w.string("directory");
  u32("orangu.virtual.source.directory.limit", 5);
  w.pad(32);
  writeFileSync(path, Buffer.concat(w.parts));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const path = process.argv[2] ?? "webtest.gguf";
  writeModel(path);
  console.log(path);
}
