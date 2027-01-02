import { test as base, expect, Console } from "../lib/console.js";
import { Keycloak } from "../lib/keycloak.js";

const test = base.extend({
  web: [[], { option: true }],
  settings: [["role = user", "admin_role = admin"], { option: true }],
  keycloak: async ({}, use) => {
    const keycloak = await Keycloak.start({ ada: ["user"], bob: ["user"], root: ["admin"], eve: [] });
    await use(keycloak);
    await keycloak.stop();
  },
  serverOptions: async ({ keycloak, web, settings }, use) => use({ web, sections: keycloak.section(...settings) }),
});

async function signIn(page, url, user) {
  await page.goto(url);
  await page.locator("#sign-in-keycloak").click();
  await expect(page).toHaveTitle("Keycloak");
  await page.locator("input").fill(user);
  await page.locator("button").click();
}

// A second person, in a browser of their own.
async function another(browser, server, user) {
  const page = await (await browser.newContext()).newPage();
  await signIn(page, server.url, user);
  const ui = new Console(page, server);
  await expect(ui.input).toBeVisible();
  return ui;
}

test("a user signs in, chats, and signs out of both", async ({ page, closed }) => {
  await signIn(page, closed.server.url, "ada");
  await expect(closed.input).toBeVisible();
  await expect(page).toHaveURL(`${closed.server.url}/`);
  await expect(page.locator("#sign-out-btn")).toHaveAttribute("title", "Sign out ada");
  await closed.ask("hi");
  await expect(closed.text).toHaveText("Hello from the test model.");
  await page.reload();
  await expect(closed.input).toBeVisible();

  await page.locator("#sign-out-btn").click();
  await expect(page).toHaveTitle("Logged out");
  await page.locator("a").click();
  await expect(page.locator("#sign-in-keycloak")).toBeVisible();
});

test("only Keycloak is offered without a password", async ({ page, closed }) => {
  await page.goto(closed.server.url);
  await expect(page.locator("#sign-in-keycloak")).toBeVisible();
  await expect(page.locator("#sign-in-password")).toBeHidden();
  await expect(page.locator("#sign-in-btn")).toBeHidden();
});

test("a user without the role is told so", async ({ page, closed }) => {
  await signIn(page, closed.server.url, "eve");
  await expect(page.locator("#sign-in-error")).toHaveText("eve may not use this console.");
  await expect(closed.input).toHaveCount(0);
});

test("giving up at Keycloak leads back to the sign-in page", async ({ page, closed }) => {
  await signIn(page, closed.server.url, "");
  await expect(page.locator("#sign-in-error")).not.toBeEmpty();
  await expect(page.locator("#sign-in-keycloak")).toBeVisible();
});

test("a Keycloak that is down is said so", async ({ page, closed, keycloak }) => {
  await keycloak.stop();
  await page.goto(closed.server.url);
  await page.locator("#sign-in-keycloak").click();
  await expect(page.locator("#sign-in-error")).not.toBeEmpty();
});

test("nobody sees, or reaches, the chats of another", async ({ page, closed, browser }) => {
  await signIn(page, closed.server.url, "ada");
  await closed.ask("hi");
  const id = await closed.sessionId();
  await closed.openHistory();
  await expect(closed.chats).toHaveCount(1);

  for (const user of ["bob", "root"]) {
    const other = await another(browser, closed.server, user);
    const { request } = other.page;
    expect(await (await request.get(`${closed.server.url}/api/sessions`)).json()).toEqual([]);
    const chat = `${closed.server.url}/api/sessions/${id}`;
    const tries = [
      request.get(chat),
      request.get(`${chat}/export?format=json`),
      request.get(`${chat}/files/1-0.png`),
      request.patch(chat, { data: { title: "x" } }),
      request.put(`${chat}/settings`, { data: {} }),
      request.post(`${chat}/versions/0`),
      request.post(`${chat}/messages`, { data: { content: "hi" } }),
      request.delete(chat),
    ];
    for (const res of await Promise.all(tries)) expect(res.status(), `${user}: ${res.url()}`).toBe(404);
    expect((await request.delete(`${closed.server.url}/api/sessions`)).ok()).toBe(true);
    // A chat id left in the browser by someone else gives way to a new chat.
    await other.page.evaluate((other) => localStorage.setItem("orangu-session-id", other), id);
    await other.page.reload();
    await expect.poll(() => other.sessionId()).not.toBe(id);
    await other.page.context().close();
  }
  expect((await page.request.get(`${closed.server.url}/api/sessions/${id}`)).status()).toBe(200);
});

test("a user gets the settings of a chat only", async ({ page, closed }) => {
  await signIn(page, closed.server.url, "ada");
  await expect(closed.input).toBeVisible();
  await page.evaluate(() => localStorage.setItem("orangu-settings-pane", "models"));
  await page.locator("#settings-btn").click();
  await expect(page.locator("#chat-panel")).toBeVisible();
  for (const pane of ["mcps", "models", "monitor", "image", "video", "workers"]) {
    await expect(page.locator(`.settings-tab[data-pane="${pane}"]`)).toBeHidden();
  }
  const { request } = page;
  const { url } = closed.server;
  for (const path of ["models", "mcps", "monitor", "workers", "system-report", "models/metadata?model=x"]) {
    expect((await request.get(`${url}/api/${path}`)).status(), path).toBe(403);
  }
  expect((await request.post(`${url}/api/props`, { data: {} })).status()).toBe(403);
  expect((await request.post(`${url}/api/models/select`, { data: { model: "x" } })).status()).toBe(403);
  expect((await request.delete(`${url}/api/models`, { data: { model: "x" } })).status()).toBe(403);
});

test("a user saves a chat's settings on an image server", async ({ page, closed }) => {
  const defaults = { size: "1024x1024", steps: 20, cfg_scale: 1, negative_prompt: "", strength: 0.62, seed: null, format: "png" };
  await page.route("**/api/props", async (route) => {
    if (route.request().method() !== "GET") return route.continue();
    const props = await (await route.fetch()).json();
    props.image = { defaults, configured: defaults, size_unit: 16, min_area: 0, max_area: 2048 * 2048, rate: null, lora: null };
    await route.fulfill({ json: props });
  });
  await signIn(page, closed.server.url, "ada");
  await expect(closed.input).toBeVisible();
  const loaded = page.waitForFunction(() => document.getElementById("image-strength-value").textContent === "0.62");
  await closed.openSettings("chat");
  await loaded;
  await page.locator("#chat-system-prompt").fill("Be brief.");
  await closed.saveSettings();
  await expect(page.locator("#settings-overlay")).toBeHidden();
});

test("an admin gets them all", async ({ page, closed }) => {
  await signIn(page, closed.server.url, "root");
  await expect(closed.input).toBeVisible();
  await closed.openSettings("models");
  await expect(page.locator("#models-table")).toContainText("webtest");
});

test.describe("without role settings", () => {
  test.use({ settings: [[], { option: true }] });

  test("the whole realm gets in and nobody is an admin", async ({ page, closed }) => {
    await signIn(page, closed.server.url, "eve");
    await expect(closed.input).toBeVisible();
    expect((await page.request.get(`${closed.server.url}/api/models`)).status()).toBe(403);
    expect(closed.server.output).toContain("admin_role is not set");
  });
});

test.describe("with a password too", () => {
  test.use({ web: [["password = fallback"], { option: true }] });

  test("the password signs in an admin, whose chats admins share", async ({ page, closed, browser }) => {
    await page.goto(closed.server.url);
    await page.locator("#sign-in-password").fill("fallback");
    await page.locator("#sign-in-btn").click();
    await closed.ask("hi");
    expect((await page.request.get(`${closed.server.url}/api/models`)).status()).toBe(200);
    const id = await closed.sessionId();
    for (const [user, status] of [["root", 200], ["ada", 404]]) {
      const other = await another(browser, closed.server, user);
      expect((await other.page.request.get(`${closed.server.url}/api/sessions/${id}`)).status(), user).toBe(status);
      await other.page.context().close();
    }
  });
});
