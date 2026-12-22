// The page itself: theme, keyboard, small screens, and what it is made of.
import { test, expect } from "../lib/console.js";

test.describe("theme", () => {
  for (const scheme of ["light", "dark"]) {
    test(`follows a ${scheme} system until one is picked`, async ({ ui, page }) => {
      const other = scheme === "dark" ? "light" : "dark";
      const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor);
      await page.emulateMedia({ colorScheme: scheme });
      await page.reload();
      const followed = await background();
      const toggle = page.locator("#theme-toggle-btn");
      await expect(toggle).toHaveAttribute("aria-label", `Switch to ${other} mode`);
      await toggle.click();
      await expect(page.locator("html")).toHaveAttribute("data-theme", other);
      expect(await background()).not.toBe(followed);
      await page.reload();
      await expect(page.locator("html")).toHaveAttribute("data-theme", other);
      await expect(toggle).toHaveAttribute("aria-label", `Switch to ${scheme} mode`);
      await expect(ui.input).toBeVisible();
    });
  }
});

test.describe("keyboard", () => {
  test("Ctrl+Shift+O starts a new chat", async ({ ui, page }) => {
    await ui.ask("[one]");
    await page.keyboard.press("ControlOrMeta+Shift+O");
    await expect(ui.transcript).toBeEmpty();
  });

  test("Ctrl+K searches the chats", async ({ ui, page }) => {
    await page.keyboard.press("ControlOrMeta+K");
    await expect(ui.history).toBeVisible();
    await expect(page.locator("#history-search")).toBeFocused();
  });

  test("Ctrl+B shows and hides History", async ({ ui, page }) => {
    await page.keyboard.press("ControlOrMeta+B");
    await expect(ui.history).toBeVisible();
    await page.keyboard.press("ControlOrMeta+B");
    await expect(ui.history).toBeHidden();
  });

  test("Ctrl+. opens and closes this chat's settings", async ({ ui, page }) => {
    await page.keyboard.press("ControlOrMeta+.");
    await expect(page.locator("#chat-panel")).toBeVisible();
    await page.keyboard.press("ControlOrMeta+.");
    await expect(ui.settings).toBeHidden();
  });

  test("/ goes to the message box, and types in it", async ({ ui, page }) => {
    await ui.input.blur();
    await page.keyboard.press("/");
    await expect(ui.input).toBeFocused();
    await expect(ui.input).toHaveValue("");
    await page.keyboard.press("/");
    await expect(ui.input).toHaveValue("/");
  });

  test("? lists the shortcuts, and Esc closes the list", async ({ ui, page }) => {
    await ui.input.blur();
    await page.keyboard.press("?");
    const list = page.locator("#shortcuts-overlay");
    await expect(list).toBeVisible();
    await expect(list.locator("tr")).toHaveCount(8);
    await expect(page.locator("#shortcuts-close")).toBeFocused();
    await page.keyboard.press("Escape");
    await expect(list).toBeHidden();
  });

  test("? is only a character in the message box", async ({ ui, page }) => {
    await ui.input.focus();
    await page.keyboard.press("?");
    await expect(ui.input).toHaveValue("?");
    await expect(page.locator("#shortcuts-overlay")).toBeHidden();
  });

  test("Up in an empty box edits the last question", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.input.focus();
    await page.keyboard.press("ArrowUp");
    await expect(ui.transcript.locator(".edit-box")).toBeFocused();
  });

  test("Up in a box with text does not", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.input.fill("draft");
    await page.keyboard.press("ArrowUp");
    await expect(ui.transcript.locator(".edit-box")).toHaveCount(0);
  });

  test("Esc closes the settings before it stops an answer", async ({ ui, page }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await page.keyboard.press("ControlOrMeta+.");
    await expect(ui.settings).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(ui.settings).toBeHidden();
    await expect(ui.send).toHaveAttribute("aria-label", "Stop");
    await page.keyboard.press("Escape");
    await ui.idle();
  });
});

test.describe("on any screen", () => {
  const sizes = { "a phone": { width: 360, height: 640 }, "a tablet": { width: 768, height: 1024 }, "a desktop": { width: 1440, height: 900 } };
  for (const [what, viewport] of Object.entries(sizes)) {
    test.describe(what, () => {
      test.use({ viewport });
      const overflow = (page) => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);

      test("the page never scrolls sideways", async ({ ui, page }) => {
        await ui.ask("[wide]");
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        await ui.openHistory();
        expect(await overflow(page)).toBeLessThanOrEqual(0);
        await page.locator("#history-btn").click();
        for (const pane of ["chat", "mcps", "models", "monitor", "workers"]) {
          await ui.openSettings(pane);
          expect(await overflow(page), pane).toBeLessThanOrEqual(0);
          await page.locator("#settings-cancel-btn").click();
        }
      });

      test("the message box and every button in the bars are on it", async ({ ui, page }) => {
        await ui.ask("[markdown]");
        const buttons = page.locator("#topbar button:visible, #composer button:visible, #input");
        for (const button of await buttons.all()) await expect(button).toBeInViewport({ ratio: 1 });
      });

      test("the newest answer is in sight", async ({ ui }) => {
        await ui.ask("[markdown]");
        await ui.ask("[markdown]");
        await ui.ask("[one]");
        await expect(ui.text).toBeInViewport();
      });
    });
  }
});

test.describe("what it is made of", () => {
  test("nothing is loaded from another machine", async ({ closed, page }) => {
    const elsewhere = [];
    page.on("request", (request) => {
      if (!request.url().startsWith(closed.server.url) && !/^(data|blob):/.test(request.url())) elsewhere.push(request.url());
    });
    await closed.open();
    await closed.ask("[markdown]");
    await closed.ask("[math]");
    await closed.ask("[mermaid]");
    expect(elsewhere).toEqual([]);
  });

  test("every file it asks for is there", async ({ closed, page }) => {
    const missing = [];
    page.on("response", (response) => response.status() >= 400 && missing.push(`${response.status()} ${response.url()}`));
    await closed.open();
    await closed.ask("[math]");
    expect(missing).toEqual([]);
  });

  test("it can be installed as an app", async ({ ui, request }) => {
    const manifest = await (await request.get(`${ui.server.url}/manifest.webmanifest`)).json();
    expect(manifest.icons.length).toBeGreaterThan(0);
    for (const { src } of manifest.icons) expect((await request.get(new URL(src, ui.server.url).href)).ok()).toBe(true);
  });

  test("every button and field has a name for a screen reader", async ({ ui, page }) => {
    await ui.ask("[code]");
    await ui.openHistory();
    const nameless = await page.evaluate(() => {
      const named = (el) =>
        el.getAttribute("aria-label") || el.getAttribute("aria-labelledby") || el.title || el.textContent.trim() || el.placeholder || el.labels?.length;
      return [...document.querySelectorAll("button, input, select, textarea")]
        .filter((el) => el.type !== "file" && el.type !== "hidden" && !named(el))
        .map((el) => el.outerHTML.slice(0, 120));
    });
    expect(nameless).toEqual([]);
  });

  test("answers are announced as they arrive", async ({ ui }) => {
    await expect(ui.transcript).toHaveAttribute("aria-live", "polite");
  });

  test("links in an answer leave the console open", async ({ ui }) => {
    await ui.ask("[markdown]");
    await expect(ui.text.locator("a")).toHaveAttribute("target", "_blank");
    await expect(ui.text.locator("a")).toHaveAttribute("rel", /noopener/);
  });
});
