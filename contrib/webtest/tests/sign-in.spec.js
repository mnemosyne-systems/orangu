import { test, expect } from "../lib/console.js";

const PASSWORD = "correct horse battery";
const field = "#sign-in-password";

async function signIn(page, password) {
  await page.locator(field).fill(password);
  await page.locator("#sign-in-btn").click();
}

test.describe("with a password", () => {
  test.use({ serverOptions: { web: [`password = ${PASSWORD}`] } });

  test.beforeEach(async ({ closed, page }) => {
    await page.goto(closed.server.url);
    await expect(page).toHaveTitle("Sign in · orangu-server");
  });

  test("the sign-in page stands in for the console", async ({ page }) => {
    await expect(page.locator(field)).toBeFocused();
    await expect(page.locator("#composer")).toHaveCount(0);
  });

  test("the right password opens the console", async ({ page, closed }) => {
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
    await closed.ask("hi");
    await expect(closed.text).toHaveText("Hello from the test model.");
  });

  test("Enter signs in", async ({ page, closed }) => {
    await page.locator(field).fill(PASSWORD);
    await page.locator(field).press("Enter");
    await expect(closed.input).toBeVisible();
  });

  test("a wrong password is refused and can be corrected", async ({ page, closed }) => {
    await signIn(page, "wrong");
    await expect(page.locator("#sign-in-error")).not.toBeEmpty();
    await expect(page.locator("#sign-in-btn")).toBeEnabled();
    await expect(closed.input).toHaveCount(0);
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
  });

  test("a password of the wrong case is refused", async ({ page }) => {
    await signIn(page, PASSWORD.toUpperCase());
    await expect(page.locator("#sign-in-error")).not.toBeEmpty();
  });

  test("an empty password is not sent", async ({ page }) => {
    let sent = false;
    page.on("request", (request) => (sent ||= request.url().endsWith("/api/sign-in")));
    await page.locator("#sign-in-btn").click();
    await expect(page.locator(`${field}:invalid`)).toHaveCount(1);
    expect(sent).toBe(false);
  });

  test("the eye shows and hides the password", async ({ page }) => {
    const eye = page.locator("#sign-in-eye");
    await page.locator(field).fill("secret");
    await expect(page.locator(field)).toHaveAttribute("type", "password");
    await eye.click();
    await expect(page.locator(field)).toHaveAttribute("type", "text");
    await expect(eye).toHaveAttribute("aria-label", "Hide password");
    await expect(eye).toHaveAttribute("aria-pressed", "true");
    await eye.click();
    await expect(page.locator(field)).toHaveAttribute("type", "password");
    await expect(page.locator(field)).toHaveValue("secret");
  });

  test("a shown password is hidden again when it is sent", async ({ page }) => {
    await page.locator("#sign-in-eye").click();
    await signIn(page, "wrong");
    await expect(page.locator("#sign-in-error")).not.toBeEmpty();
    await expect(page.locator(field)).toHaveAttribute("type", "password");
  });

  test("guessing is slowed down, for the right password too", async ({ page, closed }) => {
    for (let i = 0; i < 6; i++) {
      await page.request.post(`${closed.server.url}/api/sign-in`, { data: { password: `guess ${i}` } });
    }
    const refused = await page.request.post(`${closed.server.url}/api/sign-in`, { data: { password: PASSWORD } });
    expect(refused.status()).toBe(429);
    expect(Number(refused.headers()["retry-after"])).toBeGreaterThan(0);
    await signIn(page, PASSWORD);
    await expect(page.locator("#sign-in-error")).not.toBeEmpty();
    await expect(closed.input).toHaveCount(0);
  });

  test("a server that does not answer is said so", async ({ page }) => {
    await page.route("**/api/sign-in", (route) => route.abort());
    await signIn(page, PASSWORD);
    await expect(page.locator("#sign-in-error")).toHaveText("The server did not answer.");
  });

  test("the session outlives the page and a new tab", async ({ page, closed, context }) => {
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
    await page.reload();
    await expect(closed.input).toBeVisible();
    const tab = await context.newPage();
    await tab.goto(closed.server.url);
    await expect(tab.locator("#input")).toBeVisible();
  });

  test("the cookie is kept from scripts and other sites", async ({ page, closed, context }) => {
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
    const [cookie] = await context.cookies();
    expect(cookie).toMatchObject({ name: `orangu_console_${closed.server.port}`, httpOnly: true, sameSite: "Lax" });
    expect(await page.evaluate(() => document.cookie)).toBe("");
  });

  test("signing out closes the console, in every tab", async ({ page, closed, context }) => {
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
    const tab = await context.newPage();
    await tab.goto(closed.server.url);
    await tab.locator("#sign-out-btn").click();
    await expect(tab.locator(field)).toBeVisible();
    // The first tab finds out at its next request.
    await page.locator("#new-chat-btn").click();
    await expect(page.locator(field)).toBeVisible();
  });

  test("a session that ended while asking leads back to the sign-in page", async ({ page, closed, context }) => {
    await signIn(page, PASSWORD);
    await expect(closed.input).toBeVisible();
    await context.clearCookies();
    await closed.start("hi");
    await expect(page.locator(field)).toBeVisible();
  });

  test("a made-up cookie opens nothing", async ({ page, closed, context }) => {
    await context.addCookies([{ name: `orangu_console_${closed.server.port}`, value: "9999999999.forged", url: closed.server.url }]);
    await page.reload();
    await expect(page.locator(field)).toBeVisible();
  });

  for (const path of ["/api/sessions", "/api/props", "/api/models", "/api/mcps", "/api/monitor", "/api/workers", "/api/system-report", "/api/no-such-route"]) {
    test(`${path} needs a session`, async ({ page, closed }) => {
      const res = await page.request.get(closed.server.url + path);
      expect(res.status()).toBe(401);
      expect(res.headers()["x-orangu-sign-in"]).toBe("required");
    });
  }

  for (const path of ["/static/app.css", "/static/icon.svg", "/manifest.webmanifest"]) {
    test(`${path} does not`, async ({ page, closed }) => {
      expect((await page.request.get(closed.server.url + path)).status()).toBe(200);
    });
  }

  test("the sign-in page follows the theme picked in the console", async ({ page }) => {
    await page.evaluate(() => localStorage.setItem("orangu-theme", "dark"));
    await page.reload();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  });
});

test.describe("without a password", () => {
  test("the console opens at once and offers no signing out", async ({ ui, page }) => {
    await expect(ui.input).toBeVisible();
    await expect(page.locator("#sign-out-btn")).toBeHidden();
    await expect(page.locator("#open-notice")).toBeHidden();
  });
});

test.describe("requests from elsewhere", () => {
  test("a host name that is not this machine's is refused", async ({ server, request }) => {
    const res = await request.get(server.url, { headers: { Host: "evil.example" } });
    expect(res.status()).toBe(403);
  });

  test("another site's page cannot act on the console", async ({ server, request }) => {
    const res = await request.delete(`${server.url}/api/sessions`, { headers: { Origin: "https://evil.example" } });
    expect(res.status()).toBe(403);
  });

  test("the console's own page can", async ({ server, request }) => {
    const res = await request.post(`${server.url}/api/sessions`, { headers: { Origin: server.url } });
    expect(res.ok()).toBe(true);
  });

  test("another site cannot frame the console", async ({ server, request }) => {
    const headers = (await request.get(server.url)).headers();
    expect(headers["x-frame-options"]).toBe("SAMEORIGIN");
    expect(headers["content-security-policy"]).toBe("frame-src 'none'");
  });
});

test.describe("with allowed_hosts", () => {
  test.use({ serverOptions: { web: ["allowed_hosts = console.example"] } });

  test("a name listed there is let in, and only that one", async ({ server, request }) => {
    expect((await request.get(server.url, { headers: { Host: "console.example" } })).status()).toBe(200);
    expect((await request.get(server.url, { headers: { Host: "www.console.example" } })).status()).toBe(403);
  });
});
