import { rmSync } from "node:fs";
import { test, expect } from "../lib/console.js";

test.describe("the dialog", () => {
  test("opens on Models, then on the pane last used", async ({ ui, page }) => {
    await page.locator("#settings-btn").click();
    await expect(page.locator("#models-panel")).toBeVisible();
    await page.locator('.settings-tab[data-pane="chat"]').click();
    await expect(page.locator("#models-panel")).toBeHidden();
    await expect(page.locator('.settings-tab[data-pane="chat"]')).toHaveAttribute("aria-pressed", "true");
    await page.locator("#settings-cancel-btn").click();
    await page.reload();
    await page.locator("#settings-btn").click();
    await expect(page.locator("#chat-panel")).toBeVisible();
    await expect(ui.settings).toBeVisible();
  });

  const ways = {
    "the cross": (page) => page.locator("#settings-close-btn").click(),
    Cancel: (page) => page.locator("#settings-cancel-btn").click(),
    Esc: (page) => page.keyboard.press("Escape"),
    "a click beside it": (page) => page.locator("#settings-overlay").click({ position: { x: 3, y: 3 } }),
  };
  for (const [name, close] of Object.entries(ways)) {
    test(`${name} closes it and drops what was changed`, async ({ ui, page }) => {
      await ui.openSettings("chat");
      await page.locator("#chat-temperature").fill("1.5");
      await close(page);
      await expect(ui.settings).toBeHidden();
      await ui.openSettings("chat");
      await expect(page.locator("#chat-temperature")).toHaveValue("");
    });
  }

  for (const pane of ["image", "video", "audio"]) {
    test(`${pane} is not offered by a server without such a model`, async ({ ui, page }) => {
      await page.locator("#settings-btn").click();
      const tab = page.locator(`.settings-tab[data-pane="${pane}"]`);
      await expect(tab).toHaveClass(/unavailable/);
      await tab.click({ force: true });
      await expect(page.locator(`#${pane}-panel`)).toBeHidden();
      await expect(ui.settings).toBeVisible();
    });
  }
});

test.describe("chat settings", () => {
  test.beforeEach(({ ui }) => ui.openSettings("chat"));

  test("a system prompt reaches the model", async ({ ui, page }) => {
    await page.locator("#chat-system-prompt").fill("Be brief.");
    await ui.saveSettings();
    await expect(ui.settings).toBeHidden();
    await ui.ask("[system]");
    await expect(ui.text).toHaveText("I was given a system prompt.");
  });

  test("they belong to the chat and are kept with it", async ({ ui, page }) => {
    await page.locator("#chat-system-prompt").fill("Be brief.");
    await page.locator("#chat-temperature").fill("0.5");
    await ui.saveSettings();
    await expect(ui.settings).toBeHidden();
    await ui.ask("[one]");
    await page.reload();
    await ui.openSettings("chat");
    await expect(page.locator("#chat-system-prompt")).toHaveValue("Be brief.");
    await expect(page.locator("#chat-temperature")).toHaveValue("0.5");
    await expect(page.locator('.settings-tab[data-pane="chat"]')).toHaveClass(/has-settings/);
    await page.keyboard.press("Escape");
    await ui.newChat();
    await ui.ask("[system]");
    await expect(ui.text).toHaveText("Hello from the test model.");
    await ui.openSettings("chat");
    await expect(page.locator("#chat-system-prompt")).toHaveValue("");
  });

  test("the server's defaults are shown in the empty fields", async ({ page }) => {
    for (const id of ["temperature", "top-p", "min-p", "max-tokens"]) {
      await expect(page.locator(`#chat-${id}`)).toHaveAttribute("placeholder", /^\d/);
    }
  });

  test("a value the server refuses is said and keeps the dialog open", async ({ ui, page }) => {
    await page.locator("#chat-temperature").fill("9");
    await ui.saveSettings();
    await expect(page.locator("#chat-settings-status")).not.toBeEmpty();
    await expect(ui.settings).toBeVisible();
  });

  test("Reset empties the fields and Save makes it so", async ({ ui, page }) => {
    await page.locator("#chat-system-prompt").fill("Be brief.");
    await ui.saveSettings();
    await expect(ui.settings).toBeHidden();
    await ui.openSettings("chat");
    await page.locator("#chat-settings-reset").click();
    await expect(page.locator("#chat-system-prompt")).toHaveValue("");
    await ui.saveSettings();
    await expect(ui.settings).toBeHidden();
    await ui.ask("[system]");
    await expect(ui.text).toHaveText("Hello from the test model.");
  });

  test("a built-in preset fills the sampling fields, not the prompt", async ({ page }) => {
    await page.locator("#chat-system-prompt").fill("Mine.");
    await page.locator("#chat-preset").selectOption("Precise");
    await expect(page.locator("#chat-temperature")).toHaveValue("0.2");
    await expect(page.locator("#chat-top-p")).toHaveValue("0.9");
    await expect(page.locator("#chat-system-prompt")).toHaveValue("Mine.");
    await expect(page.locator("#chat-preset-delete")).toBeDisabled();
  });

  test("an own preset is kept in the browser until it is deleted", async ({ ui, page }) => {
    await page.locator("#chat-temperature").fill("0.33");
    page.once("dialog", (dialog) => dialog.accept("Steady"));
    await page.locator("#chat-preset-save").click();
    await expect(page.locator("#chat-preset")).toHaveValue("Steady");
    await page.reload();
    await ui.openSettings("chat");
    await page.locator("#chat-preset").selectOption("Steady");
    await expect(page.locator("#chat-temperature")).toHaveValue("0.33");
    await page.locator("#chat-preset-delete").click();
    await expect(page.locator("#chat-preset option", { hasText: "Steady" })).toHaveCount(0);
  });

  test("a preset without a name is not kept", async ({ page }) => {
    const before = await page.locator("#chat-preset option").count();
    page.once("dialog", (dialog) => dialog.accept("  "));
    await page.locator("#chat-preset-save").click();
    await expect(page.locator("#chat-preset option")).toHaveCount(before);
  });
});

test.describe("MCP servers", () => {
  const row = (page, name) => page.locator("#mcps-table tbody tr", { hasText: name });
  const fill = async (page, name, endpoint) => {
    await page.locator("#mcps-form-name").fill(name);
    await page.locator("#mcps-form-endpoint").fill(endpoint);
    await page.locator("#mcps-form-ok").click();
  };

  test.describe("none configured", () => {
    test.beforeEach(({ ui }) => ui.openSettings("mcps"));

    test("says so", async ({ page }) => {
      await expect(page.locator("#mcps-table")).toHaveText("No MCP servers are configured.");
    });

    test("one that is added is written to the configuration file", async ({ ui, page }) => {
      await page.locator("#mcps-add-btn").click();
      await fill(page, "tracker", "http://127.0.0.1:9/mcp");
      await expect(row(page, "tracker")).toContainText("Enabled");
      await expect(page.locator("#mcps-status")).toContainText("Save writes it");
      expect(ui.server.readConfig()).not.toContain("tracker");
      await ui.saveSettings();
      await expect(page.locator("#notice-title")).toHaveText("MCP servers saved");
      await page.locator("#notice-ok").click();
      await expect(page.locator("#notice-overlay")).toBeHidden();
      expect(ui.server.readConfig()).toMatch(/\[tracker\][^[]*http:\/\/127\.0\.0\.1:9\/mcp/);
      // The rest of the file is left alone.
      expect(ui.server.readConfig()).toContain("threads = 2");
    });

    test("one that is added and not saved is not written", async ({ ui, page }) => {
      await page.locator("#mcps-add-btn").click();
      await fill(page, "tracker", "http://127.0.0.1:9/mcp");
      await expect(row(page, "tracker")).toBeVisible();
      await page.locator("#settings-cancel-btn").click();
      expect(ui.server.readConfig()).not.toContain("tracker");
      await ui.openSettings("mcps");
      await expect(page.locator("#mcps-table")).toHaveText("No MCP servers are configured.");
    });

    for (const name of ["a]b", "[x", "k=v", "a#b", "a;b", "web", "orangu-server"]) {
      test(`"${name}" is refused as a name`, async ({ page }) => {
        await page.locator("#mcps-add-btn").click();
        await fill(page, name, "http://127.0.0.1:9/mcp");
        await expect(page.locator("#mcps-form-status")).toContainText("The name is the [section]");
        await expect(page.locator("#mcps-form")).toBeVisible();
      });
    }

    test("Cancel closes the form", async ({ page }) => {
      await page.locator("#mcps-add-btn").click();
      await expect(page.locator("#mcps-form-name")).toBeFocused();
      await page.locator("#mcps-form-cancel").click();
      await expect(page.locator("#mcps-form")).toBeHidden();
    });
  });

  test.describe("one configured", () => {
    test.use({ serverOptions: { sections: ["[notes]", "endpoint = http://127.0.0.1:9/notes", "enabled = false", "approval_mode = prompt"] } });
    test.beforeEach(({ ui }) => ui.openSettings("mcps"));

    test("is listed with its state", async ({ page }) => {
      await expect(row(page, "notes")).toContainText("http://127.0.0.1:9/notes");
      await expect(row(page, "notes")).toContainText("Disabled");
      await expect(row(page, "notes")).toContainText("prompt");
    });

    test("can be edited, except its name", async ({ ui, page }) => {
      await row(page, "notes").getByRole("button", { name: "Edit" }).click();
      await expect(page.locator("#mcps-form-title")).toHaveText("Edit notes");
      await expect(page.locator("#mcps-form-name")).toBeDisabled();
      await page.locator("#mcps-form-enabled").check();
      await page.locator("#mcps-form-approval").selectOption("deny");
      await page.locator("#mcps-form-ok").click();
      await expect(row(page, "notes")).toContainText("Enabled");
      await ui.saveSettings();
      await expect(page.locator("#notice-overlay")).toBeVisible();
      expect(ui.server.readConfig()).toMatch(/\[notes\][^[]*approval_mode = deny/);
    });

    test("cannot be added a second time", async ({ page }) => {
      await page.locator("#mcps-add-btn").click();
      await fill(page, "notes", "http://127.0.0.1:9/again");
      await expect(page.locator("#mcps-form-status")).toHaveText("There is already a server named notes.");
    });

    test("is deleted after a question, and kept at Cancel", async ({ ui, page }) => {
      await row(page, "notes").getByRole("button", { name: "Delete" }).click();
      await expect(page.locator("#mcps-confirm-text")).toHaveText("Delete notes from the configuration?");
      await page.locator("#mcps-confirm-cancel").click();
      await expect(row(page, "notes")).toBeVisible();
      await row(page, "notes").getByRole("button", { name: "Delete" }).click();
      await page.locator("#mcps-confirm-ok").click();
      await expect(row(page, "notes")).toHaveCount(0);
      await ui.saveSettings();
      await expect(page.locator("#notice-overlay")).toBeVisible();
      expect(ui.server.readConfig()).not.toContain("[notes]");
    });

    test("saving without a change writes nothing", async ({ ui, page }) => {
      const before = ui.server.readConfig();
      await ui.saveSettings();
      await expect(ui.settings).toBeHidden();
      await expect(page.locator("#notice-overlay")).toBeHidden();
      expect(ui.server.readConfig()).toBe(before);
    });
  });
});

test.describe("Models", () => {
  test.use({ serverOptions: { models: ["webtest.gguf", "second.gguf"] } });
  const row = (page, name) => page.locator("#models-table tbody tr", { hasText: name });
  test.beforeEach(async ({ ui, page }) => {
    await ui.openSettings("models");
    await expect(row(page, "webtest")).toBeVisible();
  });

  test("lists the directory and marks the one being served", async ({ ui, page }) => {
    await expect(page.locator("#models-table tbody tr")).toHaveCount(2);
    await expect(row(page, "webtest").locator(".models-badge.loaded")).toHaveText("loaded");
    await expect(row(page, "second").locator(".models-badge.loaded")).toHaveCount(0);
    await expect(page.locator("#models-current")).toContainText("llama");
    await expect(page.locator("#models-dir")).toContainText(ui.server.models);
  });

  test("the one being served cannot be deleted", async ({ page }) => {
    await expect(row(page, "webtest").getByLabel("This is the model this server is serving")).toBeDisabled();
  });

  test("another can, once confirmed", async ({ ui, page }) => {
    page.once("dialog", (dialog) => dialog.dismiss());
    await row(page, "second").getByLabel(/^Delete/).click();
    await expect(row(page, "second")).toBeVisible();
    page.once("dialog", (dialog) => {
      expect(dialog.message()).toContain("This cannot be undone.");
      dialog.accept();
    });
    await row(page, "second").getByLabel(/^Delete/).click();
    await expect(row(page, "second")).toHaveCount(0);
    const { existsSync } = await import("node:fs");
    expect(existsSync(`${ui.server.models}/second.gguf`)).toBe(false);
    expect(existsSync(`${ui.server.models}/webtest.gguf`)).toBe(true);
  });

  test("a file's metadata is shown, saved and closed", async ({ page }) => {
    await row(page, "second").getByLabel(/^Show/).click();
    const body = page.locator("#models-metadata-body");
    await expect(body).toContainText("general.architecture");
    await expect(body).not.toContainText("blk.0.attn_q.weight");
    await page.getByLabel("Include tensors").click();
    await expect(body).toContainText("blk.0.attn_q.weight");
    const download = page.waitForEvent("download");
    await page.getByLabel("Save metadata").click();
    expect((await download).suggestedFilename()).toMatch(/^orangu-second.*-metadata-.*\.txt$/);
    // Esc closes the metadata first and the dialog second.
    await page.keyboard.press("Escape");
    await expect(page.locator("#models-metadata")).toBeHidden();
    await expect(page.locator("#settings-overlay")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.locator("#settings-overlay")).toBeHidden();
  });

  test("a file added to the directory appears after a rescan", async ({ ui, page }) => {
    const { copyFileSync } = await import("node:fs");
    copyFileSync(`${ui.server.models}/second.gguf`, `${ui.server.models}/third.gguf`);
    await page.locator("#models-reload-btn").click();
    await expect(row(page, "third")).toBeVisible();
  });

  test("a download that cannot start says why", async ({ page }) => {
    await page.locator("#models-download-input").fill("someone/a-model:Q4_K_M");
    await page.locator("#models-download-btn").click();
    await expect(page.locator(".models-notice.error, .models-job-failed").first()).toBeVisible({ timeout: 20_000 });
  });

  test("a running download shows how far it is", async ({ ui, page }) => {
    await page.route(/\/api\/models(\?.*)?$/, async (route) => {
      const data = await (await fetch(`${ui.server.url}/api/models`)).json();
      const files = [{ label: "part.gguf", state: "downloading", size: 200, downloaded: 84, verified: 0, retry: 0 }];
      data.job = { spec: "someone/model", state: "running", progress: { percent: 42, done_bytes: 84, total_bytes: 200, files } };
      await route.fulfill({ json: data });
    });
    await expect(page.locator("#models-job")).toContainText("someone/model");
    await expect(page.locator(".models-job-header")).toContainText("42%");
    await expect(page.locator(".models-job-file")).toContainText("part.gguf");
    await expect(page.locator(".models-progress-fill")).toHaveAttribute("style", /42%/);
  });

  test("loading another model restarts the server on it, with the chats kept", async ({ ui, page }) => {
    test.slow();
    await page.keyboard.press("Escape");
    await ui.ask("[one]");
    await ui.openSettings("models");
    page.once("dialog", (dialog) => dialog.accept());
    await row(page, "second").getByLabel(/^Load/).click();
    await expect(page.locator("#models-notice")).toContainText("Now serving", { timeout: 40_000 });
    await expect(page.locator("#model-name")).toContainText("second");
    await page.keyboard.press("Escape");
    await ui.ask("[turn]");
    await expect(ui.text).toHaveText("This is the second question.");
  });
});

test.describe("Monitor", () => {
  test("shows the machine and the server", async ({ ui, page }) => {
    await ui.openSettings("monitor");
    await expect(page.locator(".monitor-section")).toHaveText(["Server", "CPU", "Memory", "GPU", "NPU", "Power", "OS"]);
    await expect(page.locator("#monitor-body")).toContainText("webtest");
    await expect(page.locator("#monitor-updated")).toHaveText(/^updated /);
  });

  test("keeps itself up to date, only while it is open", async ({ ui, page }) => {
    let asked = 0;
    page.on("request", (request) => (asked += request.url().endsWith("/api/monitor") ? 1 : 0));
    await ui.openSettings("monitor");
    await expect.poll(() => asked).toBeGreaterThan(1);
    await page.keyboard.press("Escape");
    await page.waitForTimeout(500);
    const then = asked;
    await page.waitForTimeout(2500);
    expect(asked).toBe(then);
  });

  test("an error is said in its place", async ({ ui, page }) => {
    await page.route("**/api/monitor", (route) => route.fulfill({ status: 500, body: "no sensors" }));
    await ui.openSettings("monitor");
    await expect(page.locator("#monitor-body")).toHaveText("no sensors");
  });
});

test.describe("a chat's model", () => {
  test.describe("with a virtual model", () => {
    test.use({ serverOptions: { documents: { "codes.md": "# Codes\n\nThe gate opens to walnut.\n" } } });

    test("answers from its data, on every later turn too", async ({ ui, page }) => {
      await ui.ask("[data] What opens the gate?");
      await expect(ui.text).toHaveText("Hello from the test model.");
      await ui.openSettings("chat");
      await expect(page.locator("#chat-model option")).toHaveText(["This server's model", "handbook (directory:handbook)"]);
      await page.locator("#chat-model").selectOption("handbook");
      await ui.saveSettings();
      await expect(ui.settings).toBeHidden();
      await ui.ask("[data] What opens the gate?");
      await expect(ui.text).toHaveText("I was given a passage.");
      await expect(ui.questions.last()).not.toContainText("walnut");

      await page.reload();
      await ui.openSettings("chat");
      await expect(page.locator("#chat-model")).toHaveValue("handbook");
      await page.locator("#chat-preset").selectOption("Precise");
      await expect(page.locator("#chat-model")).toHaveValue("handbook");
      await page.locator("#chat-settings-reset").click();
      await ui.saveSettings();
      await expect(ui.settings).toBeHidden();
      await ui.ask("[data] What opens the gate?");
      await expect(ui.text).toHaveText("Hello from the test model.");
    });

    test("gives an error, not an answer, when its data cannot be read", async ({ ui, page, server }) => {
      await ui.openSettings("chat");
      await page.locator("#chat-model").selectOption("handbook");
      await ui.saveSettings();
      await expect(ui.settings).toBeHidden();
      rmSync(server.documents, { recursive: true });
      const failed = page.waitForResponse((response) => response.url().endsWith("/messages"));
      await ui.start("[data] What opens the gate?");
      expect(await (await failed).text()).toBe("the directory:handbook data source of 'handbook' is not available");
      await expect(page.locator(".message.error")).toBeVisible();
    });
  });

  test("is not offered by a server that has only one", async ({ ui, page }) => {
    await ui.openSettings("chat");
    await expect(page.locator("#chat-model")).toBeHidden();
  });
});
