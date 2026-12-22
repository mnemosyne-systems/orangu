// The panes of a server with picture, clip, speech or worker roles. The
// models these need are far too large for a test, so what the server says
// about them is made up here; everything the page does with it is real.
import { test, expect } from "../lib/console.js";

test.describe("Image", () => {
  const defaults = { size: "1024x1024", steps: 20, cfg_scale: 4, seed: null, negative_prompt: " ", strength: 0.6, format: "png" };
  const rate = { linear_per_token_pass: 1e-4, attention_per_token_pass: 1e-4, attention_tokens: 4096, encode: 1, decode_per_pixel: 1e-6, step_share: 1 };
  let posted;
  test.beforeEach(async ({ closed, page }) => {
    posted = await closed.props((props) => {
      props.image = { defaults: { ...defaults }, configured: { ...defaults, steps: 8 }, size_unit: 16, min_area: 0, max_area: 2048 * 2048, rate, lora: null };
    });
    await closed.open();
    await closed.openSettings("image");
    await expect(page.locator("#image-form")).toBeVisible();
  });

  test("shows the server's defaults and an estimate that follows them", async ({ page }) => {
    await expect(page.locator("#image-size")).toHaveValue("1024x1024");
    await expect(page.locator("#image-steps")).toHaveValue("20");
    const estimate = page.locator("#image-estimate");
    await expect(estimate).toHaveText(/^About .* a picture/);
    const before = await estimate.textContent();
    await page.locator("#image-steps").selectOption("50");
    await expect(estimate).not.toHaveText(before);
  });

  test("a size over the model's limit cannot be picked", async ({ page }) => {
    await expect(page.locator('#image-size option[value="3840x2160"]')).toHaveJSProperty("disabled", true);
    await expect(page.locator('#image-size option[value="512x512"]')).toHaveJSProperty("disabled", false);
  });

  test("Other… takes a value of one's own", async ({ closed, page }) => {
    await expect(page.locator("#image-size-custom")).toBeHidden();
    await page.locator("#image-size").selectOption("custom");
    await expect(page.locator("#image-size-custom")).toBeFocused();
    await page.locator("#image-size-custom").fill("640x384");
    await page.locator("#image-seed").fill("42");
    await closed.saveSettings();
    await expect(closed.settings).toBeHidden();
    expect(posted).toEqual([{ image: { ...defaults, size: "640x384", seed: "42" } }]);
  });

  test("Reset goes back to the configuration", async ({ page }) => {
    await page.locator("#image-reset-btn").click();
    await expect(page.locator("#image-steps")).toHaveValue("8");
    await expect(page.locator("#image-status")).toContainText("Save to apply");
  });

  test("saving without a change sends nothing", async ({ closed }) => {
    await closed.saveSettings();
    await expect(closed.settings).toBeHidden();
    expect(posted).toEqual([]);
  });

  test("the strength is shown beside its slider", async ({ page }) => {
    await page.locator("#image-strength").fill("0.25");
    await expect(page.locator("#image-strength-value")).toHaveText("0.25");
  });

  test("a refusal keeps the dialog open and says why", async ({ closed, page }) => {
    await page.route("**/api/props", (route) => (route.request().method() === "POST" ? route.fulfill({ status: 400, body: "steps must be positive" }) : route.fallback()));
    await page.locator("#image-steps").selectOption("4");
    await closed.saveSettings();
    await expect(page.locator("#image-status")).toHaveText("steps must be positive");
    await expect(closed.settings).toBeVisible();
  });
});

test.describe("Video", () => {
  const defaults = { size: "768x448", seconds: 5.04, frames: 121, fps: 24, audio: true, two_stage: true, quality: 80 };
  const rate = { per_step: 1, per_token: 1e-3, per_token_sq: 0, encode: 1, decode_per_pixel: 1e-8, other_per_pixel: 1e-8, audio_per_second: 0.1 };
  let posted;
  test.beforeEach(async ({ closed, page }) => {
    posted = await closed.props((props) => {
      props.video = { defaults: { ...defaults }, configured: { ...defaults }, rate, audio_vae: "a", upscaler: "u" };
    });
    await closed.open();
    await closed.openSettings("video");
    await expect(page.locator("#video-form")).toBeVisible();
  });

  test("shows the defaults and an estimate", async ({ page }) => {
    await expect(page.locator("#video-size")).toHaveValue("768x448");
    await expect(page.locator("#video-model")).toContainText("with sound · two stages");
    await expect(page.locator("#video-estimate")).toHaveText(/^121 frames \(5\.0 s\)\. About /);
  });

  test("a size the model cannot draw is said at once", async ({ page }) => {
    await page.locator("#video-size").selectOption("custom");
    await page.locator("#video-size-custom").fill("700x400");
    await expect(page.locator("#video-estimate")).toHaveText("Width and height must be multiples of 64 for two stages.");
    await page.locator("#video-two-stage").uncheck();
    await expect(page.locator("#video-estimate")).toHaveText("Width and height must be multiples of 32.");
  });

  test("Save sends the settings", async ({ closed, page }) => {
    await page.locator("#video-seconds").selectOption("2");
    await page.locator("#video-audio").uncheck();
    await closed.saveSettings();
    await expect(closed.settings).toBeHidden();
    expect(posted).toEqual([{ video: { size: "768x448", seconds: 2, fps: 24, audio: false, two_stage: true, quality: 80 } }]);
  });
});

test.describe("Audio", () => {
  const defaults = { voice: "anna", language: "auto", format: "wav", temperature: 0.9, max_seconds: 120, top_k: 50, repetition_penalty: 1.05 };
  const speaking = (props) => {
    props.tts = true;
    props.audio = {
      defaults: { ...defaults },
      configured: { ...defaults },
      sample_rate: 24000,
      languages: ["auto", "english", "german"],
      voices: [{ name: "anna", description: "A calm voice" }, { name: "bert", description: "A deep voice" }],
    };
    props.speech = { languages: ["en", "de"] };
  };
  // A tenth of a second of silence.
  const clip = () => {
    const wav = Buffer.alloc(44 + 3200);
    wav.write("RIFF", 0);
    wav.writeUInt32LE(36 + 3200, 4);
    wav.write("WAVEfmt ", 8);
    wav.writeUInt32LE(16, 16);
    wav.writeUInt16LE(1, 20);
    wav.writeUInt16LE(1, 22);
    wav.writeUInt32LE(16000, 24);
    wav.writeUInt32LE(32000, 28);
    wav.writeUInt16LE(2, 32);
    wav.writeUInt16LE(16, 34);
    wav.write("data", 36);
    wav.writeUInt32LE(3200, 40);
    return wav;
  };

  test("the voice, its description and the advanced settings", async ({ closed, page }) => {
    const posted = await closed.props(speaking);
    await closed.open();
    await closed.openSettings("audio");
    await expect(page.locator("#audio-model")).toHaveText("2 voices · 24 kHz");
    await expect(page.locator("#audio-voice-description")).toHaveText("A calm voice");
    await page.locator("#audio-voice").selectOption("bert");
    await expect(page.locator("#audio-voice-description")).toHaveText("A deep voice");
    await expect(page.locator("#audio-top-k")).toBeHidden();
    await page.locator("#audio-advanced-tab").click();
    await page.locator("#audio-top-k").fill("10");
    await closed.saveSettings();
    await expect(closed.settings).toBeHidden();
    expect(posted).toEqual([{ audio: { ...defaults, voice: "bert", top_k: 10 } }]);
  });

  test("this browser's own choices are kept in it", async ({ closed, page }) => {
    await closed.props(speaking);
    await closed.open();
    await closed.openSettings("audio");
    await page.locator("#voice-reply-language").selectOption("de");
    await page.locator("#voice-auto-send").uncheck();
    await closed.saveSettings();
    await page.reload();
    await closed.openSettings("audio");
    await expect(page.locator("#voice-reply-language")).toHaveValue("de");
    await expect(page.locator("#voice-auto-send")).not.toBeChecked();
  });

  test("Play reads an answer aloud, fetching it once", async ({ closed, page }) => {
    await page.addInitScript(() => (HTMLMediaElement.prototype.play = function () { window.played = (window.played ?? 0) + 1; return Promise.resolve(); }));
    await closed.props(speaking);
    let fetched = 0;
    await page.route("**/api/speech", (route) => (fetched++, route.fulfill({ contentType: "audio/wav", body: clip() })));
    await closed.open();
    await closed.ask("[one]");
    await closed.answer.getByLabel("Play answer").click();
    await expect.poll(() => page.evaluate(() => window.played)).toBe(1);
    await closed.answer.getByLabel("Stop", { exact: true }).click();
    await closed.answer.getByLabel("Play answer").click();
    await expect.poll(() => page.evaluate(() => window.played)).toBe(2);
    expect(fetched).toBe(1);
  });

  test("speech that fails is said under the answer", async ({ closed, page }) => {
    await closed.props(speaking);
    await page.route("**/api/speech", (route) => route.fulfill({ status: 500, json: { error: { message: "no codec" } } }));
    await closed.open();
    await closed.ask("[one]");
    await closed.answer.getByLabel("Play answer").click();
    await expect(closed.answer.locator(".speech-note")).toHaveText("Not spoken: no codec.");
  });

  test("a server without a voice offers no Play", async ({ ui }) => {
    await ui.ask("[one]");
    await expect(ui.answer.locator(".speak-btn")).toBeHidden();
    await expect(ui.page.locator("#mic-btn")).toBeHidden();
  });

  test("a microphone the browser refuses is said", async ({ closed, page }) => {
    await page.addInitScript(() => {
      MediaDevices.prototype.getUserMedia = () => Promise.reject(new DOMException("no", "NotAllowedError"));
    });
    await closed.props(speaking);
    await closed.open();
    await page.getByLabel("Speak a message").click();
    await expect(page.locator("#notice-text")).toHaveText("The browser did not allow the microphone.");
    await page.locator("#notice-ok").click();
    await expect(page.getByLabel("Speak a message")).toBeEnabled();
  });

  // A tone stands in for a voice. The browser's own audio runs on the clock of
  // the machine's sound device, which may be missing or asleep, so a timer
  // hands the tone to the console's recorder instead.
  const microphone = () => {
    const RATE = 48000;
    MediaDevices.prototype.getUserMedia = async () => ({ getTracks: () => [{ stop() {} }] });
    let Recorder;
    window.AudioWorkletProcessor = class {};
    window.registerProcessor = (_, processor) => (Recorder = processor);
    window.AudioContext = class {
      sampleRate = RATE;
      audioWorklet = { addModule: (url) => import(url) };
      createMediaStreamSource = () => ({ connect: (node) => node.start(this) });
      resume = async () => {};
      close = async () => clearInterval(this.timer);
    };
    window.AudioWorkletNode = class {
      constructor() {
        const { port1, port2 } = new MessageChannel();
        this.port = port1;
        this.recorder = Object.assign(new Recorder(), { port: port2 });
      }
      connect() {}
      start(context) {
        let at = 0;
        context.timer = setInterval(() => {
          const samples = Float32Array.from({ length: RATE / 50 }, () => Math.sin((2 * Math.PI * 440 * at++) / RATE) / 2);
          this.recorder.process([[samples]]);
        }, 20);
      }
    };
  };

  test("what is spoken is transcribed and sent", async ({ closed, page }) => {
    await page.addInitScript(microphone);
    await closed.props(speaking);
    await page.route("**/api/transcriptions", (route) => route.fulfill({ json: { text: " [one] ", language: "en" } }));
    await closed.open();
    await page.getByLabel("Speak a message").click();
    await expect(closed.input).toHaveAttribute("placeholder", /^Listening, \d+ s$/);
    await page.waitForTimeout(700);
    await page.getByLabel("Stop recording").click();
    await expect(closed.text).toHaveText("Answer number one.");
    await expect(closed.questions).toHaveText("[one]");
  });

  test("Esc drops a recording", async ({ closed, page }) => {
    await page.addInitScript(microphone);
    await closed.props(speaking);
    await closed.open();
    await page.getByLabel("Speak a message").click();
    await expect(page.getByLabel("Stop recording")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByLabel("Speak a message")).toBeEnabled();
    await expect(closed.questions).toHaveCount(0);
  });
});

test.describe("Workers", () => {
  test("a server on its own says so", async ({ ui, page }) => {
    await ui.openSettings("workers");
    await expect(page.locator("#workers-summary")).toHaveText("This server has no [workers] section; it runs every layer itself.");
    await expect(page.locator("#workers-graph")).toBeEmpty();
  });

  test("a tree is drawn, with its plan and the state of each worker", async ({ ui, page }) => {
    await page.route("**/api/workers", (route) =>
      route.fulfill({
        json: {
          role: "top", name: "alpha", node: "n1", model: "demo", quant: "Q4_K_M", listen: "127.0.0.1:8400", leading: true, load: 0.5,
          plan: [{ node: "alpha", layers: [0, 20] }, { node: "beta", layers: [20, 32] }],
          workers: [
            { name: "beta", address: "10.0.0.2:8400", connected: true, node: "n2", subtree_nodes: 1, link: { rtt_ms: 0.4, mb_per_s: 110 }, tls: false, setups: [] },
            { name: "gamma", address: "10.0.0.3:8400", connected: false, setups: [] },
          ],
        },
      }),
    );
    await ui.openSettings("workers");
    await expect(page.locator("#workers-role")).toHaveText("top alpha (n1)");
    await expect(page.locator("#workers-plan tbody tr")).toHaveCount(2);
    await expect(page.locator("#workers-plan")).toContainText("20–31");
    await expect(page.locator("#workers-list")).toContainText("Unreachable");
    await expect(page.locator(".wk-graph .wk-name")).toHaveText(["alpha", "beta", "gamma"]);
    await expect(page.locator(".wk-graph")).toContainText("0.4 ms · 110 MB/s");
  });

  test("a channel lists every node, its processors and where the last turn ran", async ({ ui, page }) => {
    const found = { address: "10.0.0.9:8400", alternates: ["10.1.0.9:8400"], same_model: true, holds_model: true, load: 0.25, probe_ms: 1.5 };
    await page.route("**/api/workers", (route) =>
      route.fulfill({
        json: {
          role: "top", name: "alpha", node: "n1", model: "demo", channel: "lab", load: 0.5, holds_model: true, scanned_seconds_ago: 3,
          setup: { name: "alpha", devices: [{ name: "Card", in_use: true, memory_bytes: 8 * 2 ** 30 }, { name: "Chip", in_use: false, cores: 8 }], decode_gb_per_s: 12.345, prompt_gb_per_s: null },
          found: [
            { ...found, name: "delta", state: "idle" },
            { ...found, name: "omega", address: "10.0.0.8:8400", alternates: [], state: "other", same_model: false, load: null, probe_ms: null },
          ],
        },
      }),
    );
    await ui.openSettings("workers");
    const channel = page.locator("#workers-channel");
    await expect(channel).toContainText("channel 'lab' — load 50% — holds the model — scanned 3 s ago");
    const row = (name) => channel.locator("tbody tr", { hasText: name });
    await expect(row("delta").locator("td")).toHaveText(["delta", "10.0.0.9:8400 (also 10.1.0.9:8400)", "Idle", "25%", "Same, whole", "1.5 ms"]);
    await expect(row("omega").locator("td")).toHaveText(["omega", "10.0.0.8:8400", "Another model — not used", "—", "Another model — not used", "—"]);
    await expect(page.locator("#workers-hardware tbody td")).toHaveText(["alpha", "Card (8 GiB)", "Chip (8 cores)", "12.35", "—"]);
  });

  test("Refresh asks again", async ({ ui, page }) => {
    await ui.openSettings("workers");
    const asked = page.waitForRequest("**/api/workers");
    await page.locator("#workers-refresh-btn").click();
    await asked;
  });
});
