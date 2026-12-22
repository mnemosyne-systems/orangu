// How an answer is shown, and how it is taken out of the page.
import { readFile } from "node:fs/promises";
import { test, expect } from "../lib/console.js";

const saved = async (download) => readFile(await (await download).path(), "utf8");

test("Markdown is laid out", async ({ ui }) => {
  await ui.ask("[markdown]");
  const { text } = ui;
  await expect(text.locator("h1")).toHaveText("A heading");
  await expect(text.locator("strong")).toHaveText("bold");
  await expect(text.locator("em")).toHaveText("slanted");
  await expect(text.locator("p code")).toHaveText("inline");
  await expect(text.locator("ul li")).toHaveText(["first point", "second point"]);
  await expect(text.locator("ol li")).toHaveText(["step one", "step two"]);
  await expect(text.locator("blockquote")).toHaveText("quoted words");
  await expect(text.locator("a")).toHaveAttribute("href", "https://example.com/page");
  await expect(text.locator("table tr")).toHaveCount(3);
  await expect(text.locator("table")).toContainText("Durian");
});

test("a reloaded answer looks the same", async ({ ui, page }) => {
  await ui.ask("[markdown]");
  const before = await ui.text.innerHTML();
  await page.reload();
  await expect(ui.text.locator("h1")).toBeVisible();
  expect(await ui.text.innerHTML()).toBe(before);
});

test("math is typeset", async ({ ui }) => {
  await ui.ask("[math]");
  await expect(ui.text.locator(".katex")).toHaveCount(2);
  await expect(ui.text.locator(".katex-block .katex-display")).toHaveCount(1);
  await expect(ui.text.locator(".katex-error")).toHaveCount(0);
});

test("HTML in an answer is shown, never run", async ({ ui, page }) => {
  await ui.ask("[inject]");
  await expect(ui.text).toContainText("Careful:");
  await expect(ui.text.locator("img, script")).toHaveCount(0);
  const link = ui.text.locator("a");
  if (await link.count()) await link.click();
  expect(await page.evaluate(() => window.pwned)).toBeUndefined();
});

test("HTML in a question is shown, never run", async ({ ui, page }) => {
  const question = '<img src=x onerror="window.pwned=1"><b>bold</b>';
  await ui.ask(question);
  await expect(ui.questions).toHaveText(question);
  await page.reload();
  await expect(ui.questions).toHaveText(question);
  await expect(ui.questions.locator("img, b")).toHaveCount(0);
  expect(await page.evaluate(() => window.pwned)).toBeUndefined();
});

test.describe("thinking", () => {
  test("is folded away above the answer", async ({ ui }) => {
    await ui.ask("[think]");
    await expect(ui.text).toHaveText("The answer is forty-two.");
    const pane = ui.answer.locator(".thinking");
    await expect(pane).toBeVisible();
    await expect(pane.locator(".thinking-body")).toBeHidden();
    await pane.locator("summary").click();
    await expect(pane.locator(".thinking-body")).toHaveText("First I weigh the options.");
  });

  test("comes back with the chat", async ({ ui, page }) => {
    await ui.ask("[think]");
    await page.reload();
    await ui.answer.locator(".thinking summary").click();
    await expect(ui.answer.locator(".thinking-body")).toHaveText("First I weigh the options.");
  });

  test("has no pane when there was none", async ({ ui }) => {
    await ui.ask("hi");
    await expect(ui.answer.locator(".thinking")).toBeHidden();
  });

  test("stays out of what is copied", async ({ ui }) => {
    await ui.ask("[think]");
    await ui.answer.getByLabel("Copy answer as Markdown").click();
    expect(await ui.pasted()).toBe("The answer is forty-two.");
  });
});

test.describe("taking an answer out", () => {
  test("Copy takes the Markdown the model wrote", async ({ ui }) => {
    await ui.ask("[markdown]");
    const copy = ui.answer.locator(".gen-time .copy-btn");
    await copy.click();
    await expect(copy).toHaveAttribute("aria-label", "Copied");
    expect(await ui.pasted()).toMatch(/^# A heading\n\nSome \*\*bold\*\*[^]*\| Durian \| 5 \|\n?$/);
    await expect(copy).toHaveAttribute("aria-label", "Copy answer as Markdown");
  });

  // Over plain HTTP from another machine the page has no `navigator.clipboard`.
  test("Copy works without the clipboard interface", async ({ closed, page }) => {
    await page.addInitScript(() => Object.defineProperty(Navigator.prototype, "clipboard", { value: undefined }));
    await closed.open();
    await closed.ask("[one]");
    await closed.answer.locator(".gen-time .copy-btn").click();
    await expect(closed.answer.locator(".gen-time .copy-btn")).toHaveAttribute("aria-label", "Copied");
    expect(await closed.pasted()).toBe("Answer number one.");
    await expect(page.locator(".copy-box")).toHaveCount(0);
  });

  test("Copy says so when the browser refuses", async ({ closed, page }) => {
    await page.addInitScript(() => {
      Object.defineProperty(Navigator.prototype, "clipboard", { value: undefined });
      Document.prototype.execCommand = () => false;
    });
    await closed.open();
    await closed.ask("[one]");
    await closed.answer.locator(".gen-time .copy-btn").click();
    await expect(closed.answer.locator(".gen-time .copy-btn")).toHaveAttribute("aria-label", "The browser refused to copy");
  });

  test("Save writes the Markdown", async ({ ui, page }) => {
    await ui.ask("[markdown]");
    const download = page.waitForEvent("download");
    await ui.answer.getByLabel("Save answer as Markdown").click();
    expect((await download).suggestedFilename()).toMatch(/^orangu-answer-.*\.md$/);
    expect(await saved(download)).toContain("Some **bold**");
  });

  test("the menu saves plain text", async ({ ui, page }) => {
    await ui.ask("[markdown]");
    await ui.answer.getByLabel("Choose answer save format").click();
    const download = page.waitForEvent("download");
    await ui.answer.getByRole("menuitem", { name: "Text" }).click();
    expect((await download).suggestedFilename()).toMatch(/\.txt$/);
    const text = await saved(download);
    expect(text).toMatch(/^A heading\n+Some bold, some slanted and some inline text with a link\.\n+first point\nsecond point\n+step one\nstep two\n+quoted words\n+Fruit\tCount\nMango\t3\nDurian\t5$/);
    await expect(ui.answer.locator(".save-format-menu")).toBeHidden();
  });

  test("the menu opens a page to print as PDF", async ({ ui, page, context }) => {
    // The print dialog would wait for a person.
    await context.addInitScript(() => (window.print = () => (window.printed = true)));
    await ui.ask("[code]");
    await ui.answer.getByLabel("Choose answer save format").click();
    const popup = page.waitForEvent("popup");
    await ui.answer.getByRole("menuitem", { name: "PDF" }).click();
    const print = await popup;
    await expect(print.locator(".pdf-answer")).toContainText('println!("a < b && c")');
    await expect(print.locator(".gen-time, .gen-stats-body, button:visible")).toHaveCount(0);
  });

  test("the menu closes at Esc and at a click elsewhere", async ({ ui, page }) => {
    await ui.ask("[one]");
    const open = ui.answer.getByLabel("Choose answer save format");
    const menu = ui.answer.locator(".save-format-menu");
    await open.click();
    await page.keyboard.press("Escape");
    await expect(menu).toBeHidden();
    await open.click();
    await ui.questions.click();
    await expect(menu).toBeHidden();
  });
});

test.describe("code blocks", () => {
  const block = (ui, text) => ui.text.locator(".code-block", { hasText: text });

  test("carry the name the model gave, or a numbered one", async ({ ui }) => {
    await ui.ask("[code]");
    await expect(ui.text.locator(".code-name")).toHaveText(["main.rs", "orangu-snippet-2.py"]);
  });

  test("are highlighted, with their characters intact", async ({ ui }) => {
    await ui.ask("[code]");
    await expect(block(ui, "println").locator("pre")).toContainText('println!("a < b && c");');
    expect(await block(ui, "println").locator("pre span[style]").count()).toBeGreaterThan(1);
  });

  test("copy one at a time", async ({ ui }) => {
    await ui.ask("[code]");
    await block(ui, "println").getByLabel("Copy code").click();
    expect(await ui.pasted()).toBe('fn main() {\n    println!("a < b && c");\n}\n');
    await block(ui, "two").getByLabel("Copy code").click();
    expect(await ui.pasted()).toBe('print("two")\n');
  });

  test("download under their name", async ({ ui, page }) => {
    await ui.ask("[code]");
    const download = page.waitForEvent("download");
    await block(ui, "println").locator(".code-dl").click();
    expect((await download).suggestedFilename()).toBe("main.rs");
    expect(await saved(download)).toBe('fn main() {\n    println!("a < b && c");\n}\n');
  });

  test("still copy after a reload", async ({ ui, page }) => {
    await ui.ask("[json]");
    await page.reload();
    await ui.text.getByLabel("Copy code").click();
    expect(await ui.pasted()).toBe('{"plain": true}\n');
  });
});

test.describe("preview", () => {
  const eye = (ui) => ui.text.locator(".code-view");
  const frame = (ui) => ui.text.frameLocator(".code-preview iframe");

  test("shows a page in place of its source, and back", async ({ ui }) => {
    await ui.ask("[html]");
    await eye(ui).click();
    await expect(frame(ui).locator("h1")).toHaveText("Preview heading");
    await expect(ui.text.locator("pre")).toBeHidden();
    await frame(ui).locator("button").click();
    await expect(frame(ui).locator("button")).toHaveText("pressed");
    await expect(eye(ui)).toHaveAttribute("aria-label", "Show code");
    await eye(ui).click();
    await expect(ui.text.locator("iframe")).toHaveCount(0);
    await expect(ui.text.locator("pre")).toBeVisible();
  });

  test("shows a picture", async ({ ui }) => {
    await ui.ask("[svg]");
    await eye(ui).click();
    await expect(frame(ui).locator("#box")).toBeVisible();
  });

  test("copies the source while the page is shown", async ({ ui }) => {
    await ui.ask("[html]");
    await eye(ui).click();
    await ui.text.getByLabel("Copy code").click();
    expect(await ui.pasted()).toMatch(/^<!DOCTYPE html>\n<h1>Preview heading/);
  });

  test("is not offered for other code", async ({ ui }) => {
    await ui.ask("[code]");
    await expect(eye(ui)).toHaveCount(0);
  });

  test("is not offered for a page still being written", async ({ ui }) => {
    await ui.events({ type: "token", keep: 0, add: '<div class="code-block"><pre>x</pre><button class="code-view" hidden><svg></svg></button></div>' });
    await ui.start("hi");
    await expect(ui.text.locator(".code-block")).toBeVisible();
    await expect(eye(ui)).toBeHidden();
  });

  // Each page tries one way out. The listener is the server under test, which
  // would answer any of them.
  test.describe("keeps a page shut in", () => {
    const attempts = {
      "loading a script": (url) => `<script src="${url}"></script>`,
      "loading a picture": (url) => `<img src="${url}">`,
      "loading a style sheet": (url) => `<link rel="stylesheet" href="${url}">`,
      "a frame": (url) => `<iframe src="${url}"></iframe>`,
      "fetch": (url) => `<script>fetch("${url}", { mode: "no-cors" }).catch(() => {})</script>`,
      "a beacon": (url) => `<script>navigator.sendBeacon("${url}", "x")</script>`,
      "a form": (url) => `<form id="f" method="post" action="${url}"><input name="a"></form><script>f.submit()</script>`,
      "going there": (url) => `<script>location.href = "${url}"</script>`,
      "a refresh": (url) => `<meta http-equiv="refresh" content="0;url=${url}">`,
      "a new window": (url) => `<script>window.open("${url}")</script>`,
      "taking the console along": (url) => `<script>top.location = "${url}"</script>`,
    };
    for (const [what, attempt] of Object.entries(attempts)) {
      test(what, async ({ ui, page, context }) => {
        const out = `${ui.server.url}/static/icon.svg?escaped`;
        const reached = [];
        context.on("response", (response) => response.url().includes("escaped") && reached.push(response.url()));
        await showPage(ui, `<p>shown</p>${attempt(out)}`);
        await page.waitForTimeout(500);
        expect(reached).toEqual([]);
        expect(page.url()).toBe(`${ui.server.url}/`);
        expect(context.pages()).toHaveLength(1);
        // Being refused is an error in the previewed page, not in the console.
        ui.errors.length = 0;
      });
    }

    test("the console, its cookies and its storage", async ({ ui, page }) => {
      const result = await tryOut(ui, page, {
        page: "parent.document.title",
        cookies: "document.cookie",
        storage: "localStorage.length",
      });
      expect(Object.values(result)).toEqual(["SecurityError", "SecurityError", "SecurityError"]);
    });

    test("WebRTC", async ({ ui, page }) => {
      const result = await tryOut(ui, page, {
        plain: "typeof RTCPeerConnection",
        prefixed: "typeof webkitRTCPeerConnection",
      });
      expect(result).toEqual({ plain: "undefined", prefixed: "undefined" });
    });

    test("frames added later, hidden ones included", async ({ ui, page }) => {
      await page.evaluate(() => addEventListener("message", (event) => event.data === "inner" && (window.inner = true)));
      const inner = "<script>top.postMessage('inner', '*')<\\/script>";
      await showPage(
        ui,
        `<div id="a"></div><div id="b"></div><script>
          const add = (root) => { const f = document.createElement("iframe"); f.srcdoc = "${inner}"; root.append(f); };
          add(a);
          add(b.attachShadow({ mode: "closed" }));
        </script><div><template shadowrootmode="closed"><iframe srcdoc="<script>top.postMessage('inner', '*')</script>"></iframe></template></div>`,
      );
      await page.waitForTimeout(500);
      expect(await page.evaluate(() => window.inner)).toBeUndefined();
    });
  });

  // Puts `html` on the page as the finished answer and previews it.
  async function showPage(ui, html) {
    const escaped = html.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    await ui.events({
      type: "done",
      html: `<div class="code-block"><pre>${escaped}</pre><button type="button" class="code-view" hidden><svg></svg></button></div>`,
      content: "",
      generation_ms: 1,
    });
    await ui.start("hi");
    await eye(ui).click();
    await expect(ui.text.locator("iframe")).toBeVisible();
  }

  // What each expression comes to inside a preview, or the error it throws.
  async function tryOut(ui, page, expressions) {
    await page.evaluate(() => addEventListener("message", (event) => (window.result = event.data)));
    const tries = Object.entries(expressions).map(([name, js]) => `try { r.${name} = String(${js}) } catch (e) { r.${name} = e.name }`);
    await showPage(ui, `<script>const r = {}; ${tries.join(";")}; parent.postMessage(r, "*")</script>`);
    await expect.poll(() => page.evaluate(() => window.result)).toBeTruthy();
    return page.evaluate(() => window.result);
  }
});

test.describe("diagrams", () => {
  for (const [kind, source] of [["mermaid", "flowchart TD"], ["plantuml", "Alice -> Bob: hello"]]) {
    test(`${kind} is drawn, for either theme, with its source kept`, async ({ ui, page }) => {
      await ui.ask(`[${kind}]`);
      const figure = ui.text.locator(`.${kind}-diagram`);
      await page.emulateMedia({ colorScheme: "light" });
      await expect(figure.locator(`.${kind}-light`)).toBeVisible();
      await expect(figure.locator(`.${kind}-dark`)).toBeHidden();
      expect(await figure.locator(`.${kind}-light`).evaluate((img) => img.decode().then(() => img.naturalWidth))).toBeGreaterThan(0);
      await page.emulateMedia({ colorScheme: "dark" });
      await expect(figure.locator(`.${kind}-dark`)).toBeVisible();
      await figure.getByLabel("Copy diagram source").click();
      expect(await ui.pasted()).toContain(source);
    });
  }

  test("download as the picture on screen", async ({ ui, page }) => {
    await ui.ask("[mermaid]");
    const download = page.waitForEvent("download");
    await ui.text.locator(".diagram-dl:visible").first().click();
    expect((await download).suggestedFilename()).toBe("orangu-diagram.svg");
    expect(await saved(download)).toContain("<svg");
  });
});
