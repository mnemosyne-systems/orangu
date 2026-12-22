import { FILE_NEEDLE } from "../lib/replies.js";
import { test, expect } from "../lib/console.js";

const PIXEL = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");
const ledger = { name: "ledger.txt", mimeType: "text/plain", buffer: Buffer.from(`entry: ${FILE_NEEDLE}\n`) };

const staged = (page) => page.locator("#attachments .attachment-chip");
const attach = (page, kind, files) => page.locator(`#attach-input-${kind}`).setInputFiles(files);

test("the menu opens, and closes at Esc and at a click elsewhere", async ({ ui, page }) => {
  const [button, menu] = [page.locator("#attach-btn"), page.locator("#attach-menu")];
  await button.click();
  await expect(menu.getByRole("menuitem")).toHaveText(["Document", "Image", "File"]);
  await expect(button).toHaveAttribute("aria-expanded", "true");
  await page.keyboard.press("Escape");
  await expect(menu).toBeHidden();
  await button.click();
  await ui.transcript.click();
  await expect(menu).toBeHidden();
  await expect(button).toHaveAttribute("aria-expanded", "false");
});

for (const kind of ["Document", "Image", "File"]) {
  test(`${kind} opens the browser's file dialog`, async ({ ui, page }) => {
    await page.locator("#attach-btn").click();
    const chooser = page.waitForEvent("filechooser");
    await ui.page.getByRole("menuitem", { name: kind }).click();
    expect((await chooser).isMultiple()).toBe(true);
    await expect(page.locator("#attach-menu")).toBeHidden();
  });
}

test("the model reads an attached document", async ({ ui, page }) => {
  await attach(page, "document", ledger);
  await expect(staged(page)).toContainText("ledger.txt");
  await ui.ask("[file]");
  await expect(ui.text).toHaveText("I can read the attached ledger.");
  await expect(staged(page)).toHaveCount(0);
  await expect(ui.questions.locator(".chip-name")).toHaveText("ledger.txt");
});

test("what was read from it unfolds under the question, after a reload too", async ({ ui, page }) => {
  await attach(page, "document", ledger);
  await ui.ask("[file]");
  await page.reload();
  await ui.questions.locator("summary").click();
  await expect(ui.questions.locator(".attachment-text")).toContainText(FILE_NEEDLE);
});

test("it stays with the question through an edit", async ({ ui, page }) => {
  await attach(page, "document", ledger);
  await ui.ask("[one]");
  await ui.questions.getByLabel("Edit question").click();
  await ui.transcript.locator(".edit-box").fill("[file]");
  await ui.transcript.locator(".edit-box").press("Enter");
  await expect(ui.text).toHaveText("I can read the attached ledger.");
  await expect(ui.questions.locator(".chip-name")).toHaveText("ledger.txt");
});

test("a file can be sent without a word", async ({ ui, page }) => {
  await attach(page, "document", ledger);
  await ui.send.click();
  await ui.finished();
  await expect(ui.questions.locator(".chip-name")).toHaveText("ledger.txt");
});

test("a staged file can be taken back", async ({ ui, page }) => {
  await attach(page, "document", [ledger, { ...ledger, name: "other.txt" }]);
  await expect(staged(page)).toHaveCount(2);
  await page.getByLabel("Remove ledger.txt").click();
  await expect(staged(page)).toHaveText(/other\.txt/);
  await page.getByLabel("Remove other.txt").click();
  await expect(page.locator("#attachments")).toBeHidden();
  await ui.send.click();
  await expect(ui.questions).toHaveCount(0);
});

test("the same file can be picked again after taking it back", async ({ ui, page }) => {
  await attach(page, "document", ledger);
  await page.getByLabel("Remove ledger.txt").click();
  await attach(page, "document", ledger);
  await expect(staged(page)).toHaveCount(1);
  await expect(ui.input).toBeVisible();
});

test("a picture is shown as itself", async ({ ui, page }) => {
  await attach(page, "image", { name: "dot.png", mimeType: "image/png", buffer: PIXEL });
  await expect(staged(page).locator("img")).toHaveAttribute("alt", "dot.png");
  await ui.ask("hi");
  await expect(ui.questions.locator(".image-chip img")).toBeVisible();
  await page.reload();
  const picture = ui.questions.locator(".image-chip img");
  await expect(picture).toBeVisible();
  expect(await picture.evaluate((img) => img.decode().then(() => img.naturalWidth))).toBe(1);
});

test("a file over the limit is skipped, and the others kept", async ({ closed, page }) => {
  await page.route(`${closed.server.url}/`, async (route) => {
    const res = await route.fetch();
    const body = (await res.text()).replace(/(__ORANGU_MAX_ATTACHMENT_BYTES__ = )\d+/, "$11048576");
    await route.fulfill({ response: res, body });
  });
  await closed.open();
  const said = page.waitForEvent("dialog");
  // The page waits for the dialog, and so would this call.
  const staging = attach(page, "file", [{ name: "big.bin", mimeType: "", buffer: Buffer.alloc(1048577) }, ledger]);
  const dialog = await said;
  expect(dialog.message()).toBe('"big.bin" is larger than 1 MB and was skipped.');
  await dialog.accept();
  await staging;
  await expect(staged(page)).toHaveText(/ledger\.txt/);
});

test("a diagram in an attached file is drawn in the answer", async ({ ui, page }) => {
  await attach(page, "document", { name: "plan.md", mimeType: "text/markdown", buffer: Buffer.from("# Plan\n\n```mermaid\nflowchart TD\n    A --> B\n```\n") });
  await ui.ask("hi");
  await expect(ui.answer.locator("figure.mermaid-diagram")).toHaveCount(1);
  await expect(ui.answer.locator(".diagram-provenance")).toHaveText("From plan.md");
  await page.reload();
  await expect(ui.answer.locator(".diagram-provenance")).toHaveText("From plan.md");
});

test("a file name is shown as text, not as HTML", async ({ ui, page }) => {
  await attach(page, "file", { ...ledger, name: "<img src=x onerror=pwned=1>.txt" });
  await ui.ask("hi");
  await expect(ui.questions.locator(".chip-name")).toHaveText("<img src=x onerror=pwned=1>.txt");
  expect(await page.evaluate(() => window.pwned)).toBeUndefined();
});
