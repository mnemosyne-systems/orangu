// What the tests import: Playwright's `test` with a server of its own for
// each test, and the console opened on it.
import { test as base, expect } from "@playwright/test";
import { saveCoverage } from "./coverage.js";
import { Server } from "./server.js";

export { expect };

export class Console {
  constructor(page, server) {
    this.page = page;
    this.server = server;
    this.errors = []; // what the page's scripts did not catch
    this.input = page.locator("#input");
    this.send = page.locator("#send-btn");
    this.transcript = page.locator("#transcript");
    this.questions = page.locator(".message.user");
    this.answers = page.locator(".message.assistant");
    this.answer = this.answers.last();
    this.text = this.answer.locator(".answer");
    this.history = page.locator("#history-panel");
    this.chats = page.locator(".history-item");
    this.settings = page.locator("#settings-overlay");
  }

  async open() {
    await this.page.goto(this.server.url);
    // The chat the page starts with exists once its id has been kept.
    await expect.poll(() => this.sessionId()).toBeTruthy();
  }

  sessionId() {
    return this.page.evaluate(() => localStorage.getItem("orangu-session-id"));
  }

  async start(question) {
    await this.input.fill(question);
    await this.input.press("Enter");
  }

  // Asks and waits until the answer is complete.
  async ask(question) {
    const before = await this.answers.count();
    await this.start(question);
    await expect(this.answers).toHaveCount(before + 1);
    await this.finished();
  }

  async finished() {
    await expect(this.answer.locator(".gen-duration")).toBeVisible();
    await this.idle();
  }

  async idle() {
    await expect(this.send).toHaveAttribute("aria-label", "Send");
  }

  async newChat() {
    const before = await this.sessionId();
    await this.page.locator("#new-chat-btn").click();
    await expect.poll(() => this.sessionId()).not.toBe(before);
  }

  async openHistory() {
    await this.page.locator("#history-btn").click();
    await expect(this.history).toBeVisible();
  }

  async openSettings(pane) {
    await this.page.locator("#settings-btn").click();
    await this.page.locator(`.settings-tab[data-pane="${pane}"]`).click();
    await expect(this.page.locator(`#${pane}-panel`)).toBeVisible();
  }

  saveSettings() {
    return this.page.locator("#settings-save-btn").click();
  }

  // Pastes into the message box, as the way to read the clipboard that works
  // in every browser, and empties it again.
  async pasted() {
    await this.input.fill("");
    await this.input.press("ControlOrMeta+V");
    const text = await this.input.inputValue();
    await this.input.fill("");
    return text;
  }

  // The page's own answer to `/api/props`, changed by `change`: how the tests
  // see the panes of a server with picture, clip or speech models. Returns
  // the bodies the page posts back.
  async props(change) {
    const posted = [];
    await this.page.route("**/api/props", async (route) => {
      const props = await (await fetch(`${this.server.url}/api/props`)).json();
      change(props);
      if (route.request().method() === "POST") {
        const body = route.request().postDataJSON();
        posted.push(body);
        for (const [kind, settings] of Object.entries(body)) Object.assign(props[kind].defaults, settings);
      }
      await route.fulfill({ json: props });
    });
    return posted;
  }

  // Answers the next questions with these events in place of the server's.
  events(...events) {
    return this.page.route("**/api/sessions/*/messages", (route) =>
      route.fulfill({
        contentType: "text/event-stream",
        body: events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(""),
      }),
    );
  }
}

export const test = base.extend({
  // Overridden with `test.use({ serverOptions: { … } })`.
  serverOptions: [{}, { option: true }],

  server: async ({ serverOptions }, use, testInfo) => {
    const server = await Server.start(serverOptions);
    await use(server);
    await server.stop();
    if (testInfo.status !== testInfo.expectedStatus) {
      await testInfo.attach("orangu-server output", { body: server.output, contentType: "text/plain" });
    }
  },

  // The console, not yet opened. An error the page's script does not catch
  // fails the test, whatever it was looking at.
  closed: async ({ page, server }, use, testInfo) => {
    const ui = new Console(page, server);
    page.on("pageerror", (err) => ui.errors.push(err.message));
    const covered = process.env.COVERAGE && page.coverage;
    if (covered) await covered.startJSCoverage({ resetOnNavigation: false });
    await use(ui);
    if (covered) saveCoverage(await covered.stopJSCoverage(), testInfo.testId);
    expect(ui.errors, "uncaught errors in the page").toEqual([]);
  },

  // The console, opened on an empty chat.
  ui: async ({ closed }, use) => {
    await closed.open();
    await use(closed);
  },
});
