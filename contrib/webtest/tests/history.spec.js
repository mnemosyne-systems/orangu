import { readFile } from "node:fs/promises";
import { test, expect } from "../lib/console.js";

const titles = (ui) => ui.history.locator(".history-title");

test("an unused chat is not listed", async ({ ui }) => {
  await ui.openHistory();
  await expect(ui.history.locator(".history-empty")).toHaveText("No previous chats yet.");
  await expect(ui.page.locator("#history-clear-btn")).toBeHidden();
});

test("chats are listed by their first question, newest first", async ({ ui }) => {
  await ui.ask("[one] older");
  await ui.page.waitForTimeout(1100); // the times are whole seconds
  await ui.newChat();
  await ui.ask("[two] newer");
  await ui.openHistory();
  await expect(titles(ui)).toHaveText(["[two] newer", "[one] older"]);
  await expect(ui.history.locator(".history-date").first()).not.toBeEmpty();
});

test("a chat reopens from History and goes on", async ({ ui }) => {
  await ui.ask("[one]");
  await ui.newChat();
  await ui.ask("[two]");
  await ui.openHistory();
  await ui.chats.filter({ hasText: "[one]" }).click();
  await expect(ui.history).toBeHidden();
  await expect(ui.text).toHaveText("Answer number one.");
  await ui.ask("[turn]");
  await expect(ui.text).toHaveText("This is the second question.");
});

test("another browser sees the same chats", async ({ ui, browser }) => {
  await ui.ask("[one] shared");
  const other = await browser.newPage();
  await other.goto(ui.server.url);
  await other.locator("#history-btn").click();
  await other.locator(".history-item").click();
  await expect(other.locator(".answer")).toHaveText("Answer number one.");
  await other.close();
});

test.describe("search", () => {
  test.beforeEach(async ({ ui }) => {
    await ui.ask("[one] about Mangoes");
    await ui.newChat();
    await ui.ask("[two] about rivers");
    await ui.openHistory();
    await expect(ui.chats).toHaveCount(2);
  });

  const search = (ui, text) => ui.page.locator("#history-search").fill(text);

  test("finds a title, whatever its case", async ({ ui }) => {
    await search(ui, "mangoes");
    await expect(titles(ui)).toHaveText(["[one] about Mangoes"]);
  });

  test("finds words of an answer and shows where", async ({ ui }) => {
    await search(ui, "number two");
    await expect(titles(ui)).toHaveText(["[two] about rivers"]);
    await expect(ui.history.locator(".history-snippet")).toContainText("number two");
  });

  test("says when nothing matches, and emptying it lists all", async ({ ui }) => {
    await search(ui, "zebra");
    await expect(ui.history.locator(".history-empty")).toHaveText("No chat matches.");
    await search(ui, "");
    await expect(ui.chats).toHaveCount(2);
  });
});

test.describe("rename", () => {
  const box = (ui) => ui.history.locator(".history-rename");
  test.beforeEach(async ({ ui }) => {
    await ui.ask("[one]");
    await ui.openHistory();
    await ui.chats.getByLabel(/^Rename/).click();
    await expect(box(ui)).toBeFocused();
    await box(ui).fill("My title");
  });

  test("Enter keeps the new title, through a reload and a next question", async ({ ui, page }) => {
    await box(ui).press("Enter");
    await expect(titles(ui)).toHaveText(["My title"]);
    await page.reload();
    await ui.ask("[two]");
    await ui.openHistory();
    await expect(titles(ui)).toHaveText(["My title"]);
  });

  test("Escape keeps the old one", async ({ ui }) => {
    await box(ui).press("Escape");
    await expect(titles(ui)).toHaveText(["[one]"]);
  });

  test("clicking elsewhere keeps the new one", async ({ ui, page }) => {
    await page.locator("#history-search").click();
    await expect(titles(ui)).toHaveText(["My title"]);
  });

  test("an empty title changes nothing", async ({ ui }) => {
    await box(ui).fill("   ");
    await box(ui).press("Enter");
    await expect(titles(ui)).toHaveText(["[one]"]);
  });

  test("a title is shown as text, not as HTML", async ({ ui, page }) => {
    await box(ui).fill('<img src=x onerror="window.pwned=1">');
    await box(ui).press("Enter");
    await expect(titles(ui)).toHaveText(['<img src=x onerror="window.pwned=1">']);
    expect(await page.evaluate(() => window.pwned)).toBeUndefined();
  });
});

test.describe("delete", () => {
  test("removes the chat once confirmed", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.newChat();
    await ui.ask("[two]");
    await ui.openHistory();
    page.once("dialog", (dialog) => {
      expect(dialog.message()).toContain('Delete "[one]"?');
      dialog.accept();
    });
    await ui.chats.filter({ hasText: "[one]" }).getByLabel(/^Delete/).click();
    await expect(titles(ui)).toHaveText(["[two]"]);
    await expect(ui.text).toHaveText("Answer number two.");
  });

  test("keeps it when not", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.openHistory();
    page.once("dialog", (dialog) => dialog.dismiss());
    await ui.chats.getByLabel(/^Delete/).click();
    await expect(ui.chats).toHaveCount(1);
  });

  test("the open chat gives way to a new one", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.openHistory();
    page.once("dialog", (dialog) => dialog.accept());
    await ui.chats.getByLabel(/^Delete/).click();
    await expect(ui.transcript).toBeEmpty();
    await ui.ask("[turn]");
    await expect(ui.text).toHaveText("This is the first question.");
  });

  test("Clear all removes every chat", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.newChat();
    await ui.ask("[two]");
    await ui.openHistory();
    page.once("dialog", (dialog) => dialog.accept());
    await page.locator("#history-clear-btn").click();
    await expect(ui.history.locator(".history-empty")).toBeVisible();
    await expect(ui.transcript).toBeEmpty();
    await page.reload();
    await ui.openHistory();
    await expect(ui.chats).toHaveCount(0);
  });

  test("Clear all keeps them when not confirmed", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.openHistory();
    page.once("dialog", (dialog) => dialog.dismiss());
    await page.locator("#history-clear-btn").click();
    await expect(ui.chats).toHaveCount(1);
  });
});

test.describe("export and import", () => {
  async function exported(ui, label) {
    await ui.openHistory();
    await ui.chats.getByLabel(/^Export/).click();
    const download = ui.page.waitForEvent("download");
    await ui.page.locator(".history-export-menu").getByText(label).click();
    return download;
  }

  test("Markdown holds the questions and the answers", async ({ ui }) => {
    await ui.ask("[one]");
    const file = await exported(ui, "Markdown");
    expect(file.suggestedFilename()).toMatch(/\.md$/);
    const text = await readFile(await file.path(), "utf8");
    expect(text).toContain("[one]");
    expect(text).toContain("Answer number one.");
  });

  test("a chat exported as JSON comes back as a copy", async ({ ui, page }) => {
    await ui.ask("[one]");
    const path = await (await exported(ui, "JSON")).path();
    await page.locator("#history-import-input").setInputFiles({ name: "chat.json", mimeType: "application/json", buffer: await readFile(path) });
    await expect(ui.history).toBeHidden();
    await expect(ui.text).toHaveText("Answer number one.");
    await ui.ask("[turn]");
    await expect(ui.text).toHaveText("This is the second question.");
    await ui.openHistory();
    await expect(ui.chats).toHaveCount(2);
  });

  test("the export menu closes at a second click", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.openHistory();
    await ui.chats.getByLabel(/^Export/).click();
    await expect(page.locator(".history-export-menu")).toBeVisible();
    await ui.chats.getByLabel(/^Export/).click();
    await expect(page.locator(".history-export-menu")).toHaveCount(0);
  });

  for (const [what, content, message] of [
    ["a file that is not JSON", "not json", "bad.json is not a JSON file."],
    ["JSON that is not a chat", "{}", "Could not import bad.json"],
  ]) {
    test(`${what} is refused with the reason`, async ({ ui, page }) => {
      await ui.openHistory();
      const said = page.waitForEvent("dialog");
      await page.locator("#history-import-input").setInputFiles({ name: "bad.json", mimeType: "application/json", buffer: Buffer.from(content) });
      const dialog = await said;
      expect(dialog.message()).toContain(message);
      await dialog.accept();
      await expect(ui.chats).toHaveCount(0);
    });
  }
});

test.describe("the panel", () => {
  test("closes at a click elsewhere", async ({ ui }) => {
    await ui.openHistory();
    await ui.transcript.click();
    await expect(ui.history).toBeHidden();
  });

  test("its button says whether it is open", async ({ ui, page }) => {
    const button = page.locator("#history-btn");
    await ui.openHistory();
    await expect(button).toHaveAttribute("aria-expanded", "true");
    await button.click();
    await expect(ui.history).toBeHidden();
    await expect(button).toHaveAttribute("aria-expanded", "false");
  });
});
