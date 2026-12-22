import { test, expect } from "../lib/console.js";

test("a question gets its answer", async ({ ui }) => {
  await ui.ask("hi there");
  await expect(ui.questions).toHaveText("hi there");
  await expect(ui.text).toHaveText("Hello from the test model.");
  await expect(ui.input).toHaveValue("");
});

test("the send button sends too", async ({ ui }) => {
  await ui.input.fill("[one]");
  await ui.send.click();
  await expect(ui.text).toHaveText("Answer number one.");
});

test("Shift+Enter starts a new line instead of sending", async ({ ui }) => {
  await ui.input.fill("first");
  await ui.input.press("Shift+Enter");
  await ui.input.pressSequentially("second");
  await expect(ui.input).toHaveValue("first\nsecond");
  await expect(ui.questions).toHaveCount(0);
  await ui.input.press("Enter");
  await ui.finished();
  expect(await ui.questions.evaluate((el) => el.messageText)).toBe("first\nsecond");
});

for (const [what, text] of [["nothing", ""], ["blanks", "  \n "]]) {
  test(`${what} is not sent`, async ({ ui }) => {
    await ui.input.fill(text);
    await ui.send.click();
    await ui.input.press("Enter");
    await expect(ui.questions).toHaveCount(0);
    await expect(ui.answers).toHaveCount(0);
  });
}

test("the model sees the whole conversation", async ({ ui }) => {
  for (const nth of ["first", "second", "third"]) {
    await ui.ask("[turn]");
    await expect(ui.text).toHaveText(`This is the ${nth} question.`);
  }
  await ui.newChat();
  await ui.ask("[turn]");
  await expect(ui.text).toHaveText("This is the first question.");
});

test("a reload brings the chat back", async ({ ui, page }) => {
  await ui.ask("[one]");
  await ui.ask("[two]");
  await page.reload();
  await expect(ui.questions).toHaveText(["[one]", "[two]"]);
  await expect(page.locator(".answer")).toHaveText(["Answer number one.", "Answer number two."]);
  await ui.ask("[turn]");
  await expect(ui.text).toHaveText("This is the third question.");
});

test("a chat the server no longer has gives way to a new one", async ({ ui, page }) => {
  await page.evaluate(() => localStorage.setItem("orangu-session-id", "00000000-0000-4000-8000-000000000000"));
  await page.reload();
  await expect.poll(() => ui.sessionId()).not.toBe("00000000-0000-4000-8000-000000000000");
  await ui.ask("hi");
  await expect(ui.text).toHaveText("Hello from the test model.");
});

test("New chat empties the page", async ({ ui }) => {
  await ui.ask("hi");
  await ui.newChat();
  await expect(ui.transcript).toBeEmpty();
});

test.describe("stopping", () => {
  test("Stop ends the answer and keeps what was written", async ({ ui, page }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await expect(ui.send).toHaveAttribute("aria-label", "Stop");
    await expect(ui.input).toBeDisabled();
    await ui.send.click();
    await expect(page.locator(".truncated-notice")).toHaveText("⏹️ Stopped.");
    await ui.idle();
    await expect(ui.input).toBeEnabled();
    const written = await ui.text.textContent();
    await page.waitForTimeout(300);
    expect(await ui.text.textContent()).toBe(written);
  });

  test("Esc stops too", async ({ ui, page }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await page.keyboard.press("Escape");
    await expect(page.locator(".truncated-notice")).toHaveText("⏹️ Stopped.");
    await ui.idle();
  });

  test("the next question is answered after a stop", async ({ ui }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await ui.send.click();
    await ui.idle();
    await ui.ask("[one]");
    await expect(ui.text).toHaveText("Answer number one.");
  });

  test("the server stops writing as well", async ({ ui, page }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await ui.send.click();
    await ui.idle();
    await expect
      .poll(async () => (await (await page.request.get(`${ui.server.url}/api/monitor`)).json()).server.slots_busy)
      .toBe(0);
  });

  test("stopping before anything arrived leaves no empty answer", async ({ ui, page }) => {
    await page.route("**/messages", () => {}); // never answered
    await ui.start("hi");
    await expect(ui.answers).toHaveCount(1);
    await ui.send.click();
    await expect(ui.answers).toHaveCount(0);
    await ui.idle();
  });
});

test.describe("while an answer is being written", () => {
  test("the rate is shown", async ({ ui }) => {
    await ui.start("[long]");
    await expect(ui.answer.locator(".gen-tps")).toHaveText(/t\/s$/);
    await ui.send.click();
  });

  test("attaching and other chats wait", async ({ ui, page }) => {
    await ui.start("[long]");
    await expect(ui.text).toContainText("word5");
    await expect(page.locator("#attach-btn")).toBeDisabled();
    const id = await ui.sessionId();
    await page.keyboard.press("ControlOrMeta+Shift+O");
    expect(await ui.sessionId()).toBe(id);
    await ui.send.click();
  });
});

test.describe("limits", () => {
  test("an answer cut off at the token limit says so", async ({ ui, page }) => {
    await ui.openSettings("chat");
    await page.locator("#chat-max-tokens").fill("5");
    await ui.saveSettings();
    await expect(ui.settings).toBeHidden();
    await ui.ask("[long]");
    await expect(page.locator(".truncated-notice")).toContainText("cut off at the token limit");
    await expect(ui.text).toHaveText("word0 word1 word2 word3 word4");
  });

  test("an answer that ends by itself does not", async ({ ui, page }) => {
    await ui.ask("hi");
    await expect(page.locator(".truncated-notice")).toHaveCount(0);
  });
});

test.describe("statistics", () => {
  test("the footer folds open to what the answer took", async ({ ui }) => {
    await ui.ask("[one]");
    const toggle = ui.answer.locator(".gen-stats");
    const body = ui.answer.locator(".gen-stats-body");
    await expect(toggle).toHaveText("3 tokens");
    await expect(body).toBeHidden();
    await toggle.click();
    await expect(body).toBeVisible();
    await expect(body).toHaveText(/prompt \d+ tokens.* · first token after .*s · (.* t\/s · )?.*s in all$/);
    await toggle.click();
    await expect(body).toBeHidden();
  });

  test("they come back with the chat", async ({ ui, page }) => {
    await ui.ask("[one]");
    await page.reload();
    await expect(ui.answer.locator(".gen-stats")).toHaveText("3 tokens");
  });

  test("the context gauge grows with the chat and starts over with a new one", async ({ ui, page }) => {
    const gauge = page.locator("#context-gauge");
    const used = async () => Number(/ctx (\d+)\//.exec(await gauge.textContent())[1]);
    await expect(gauge).toBeHidden();
    await ui.ask("[one]");
    await expect(gauge).toHaveText(/^ctx \d+\/\d+k$/);
    const first = await used();
    await ui.ask("[two]");
    expect(await used()).toBeGreaterThan(first);
    await expect(gauge).not.toHaveClass(/high/);
    await ui.newChat();
    await expect(gauge).toBeHidden();
  });

  test("the gauge warns when the context is nearly full", async ({ closed, page }) => {
    await closed.props((props) => (props.context = 12));
    await closed.open();
    await closed.ask("hi");
    await expect(page.locator("#context-gauge")).toHaveClass(/high/);
  });
});

test.describe("failures", () => {
  // What failed is also written to the browser's console, and is not a fault
  // of the page.
  test("a failed request shows the error and leaves the page usable", async ({ ui, page }) => {
    await page.route("**/messages", (route) => route.abort());
    await ui.start("hi");
    await expect(page.locator(".message.error")).toContainText("🦧");
    await ui.idle();
    await page.unroute("**/messages");
    await ui.ask("[one]");
    await expect(ui.text).toHaveText("Answer number one.");
  });

  test("a refusal by the server does too", async ({ ui, page }) => {
    await page.route("**/messages", (route) => route.fulfill({ status: 503, body: "busy" }));
    await ui.start("hi");
    await expect(page.locator(".message.error")).toBeVisible();
    await ui.idle();
  });

  test("an error in the middle of an answer replaces it", async ({ ui, page }) => {
    await ui.events({ type: "token", keep: 0, add: "<p>half an" }, { type: "error", message: "the engine stopped" });
    await ui.start("hi");
    await expect(page.locator(".message.error")).toContainText("🦧");
    await expect(page.locator(".message.error")).not.toContainText("half an");
  });

  test("the debug report holds the error, the chat and the system", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.events({ type: "error", message: "the engine stopped" });
    await ui.start("the question that failed");
    const download = page.waitForEvent("download");
    await page.locator(".message.error .save-md-btn").click();
    const file = await download;
    expect(file.suggestedFilename()).toMatch(/^orangu-debug-report-.*\.txt$/);
    const { readFile } = await import("node:fs/promises");
    const report = await readFile(await file.path(), "utf8");
    for (const part of ["the engine stopped", "the question that failed", "Answer number one.", "webtest", "Architecture"]) {
      expect(report).toContain(part);
    }
  });

  test("a server that goes away and comes back is not fatal", async ({ ui, page, context }) => {
    await ui.ask("[one]");
    await context.setOffline(true);
    await ui.start("[two]");
    await expect(page.locator(".message.error")).toBeVisible();
    await context.setOffline(false);
    await page.reload();
    await expect(page.locator(".answer")).toHaveText(["Answer number one."]);
  });
});

test.describe("a newer server", () => {
  test("offers a reload, and only then", async ({ ui, page }) => {
    await expect(page.locator("#reload-btn")).toBeHidden();
    await page.route("**/api/asset-version", (route) => route.fulfill({ json: { version: "another build" } }));
    await page.reload();
    await expect(page.locator("#reload-btn")).toBeVisible();
    await page.unroute("**/api/asset-version");
    await page.locator("#reload-btn").click();
    await expect(page.locator("#reload-btn")).toBeHidden();
    await expect(ui.input).toBeVisible();
  });
});

test.describe("a picture being drawn", () => {
  test("shows its steps and the time left", async ({ ui, page }) => {
    await ui.events({ type: "progress", step: 3, steps: 8, phase: "drawing", eta_seconds: 95 });
    await ui.start("a cat");
    await expect(page.locator(".image-progress-label")).toHaveText(/^Drawing · step 3\/8 · 1m 3\ds$/);
  });

  test("a long one counts down in hours", async ({ ui, page }) => {
    await ui.events({ type: "progress", step: 1, steps: 8, phase: "drawing", eta_seconds: 7265 });
    await ui.start("a cat");
    await expect(page.locator(".image-progress-label")).toHaveText(/· 2h 01m 0\ds$/);
  });
});

test.describe("editing and regenerating", () => {
  const edit = (ui) => ui.questions.last().getByLabel("Edit question");
  const box = (ui) => ui.transcript.locator(".edit-box");

  test("an edited question is answered anew, with both versions kept", async ({ ui }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await expect(box(ui)).toHaveValue("[one]");
    await expect(box(ui)).toBeFocused();
    await box(ui).fill("[two]");
    await ui.transcript.getByRole("button", { name: "Send" }).click();
    await expect(ui.text).toHaveText("Answer number two.");
    await ui.finished();
    await expect(ui.questions).toHaveText(["[two]"]);
    await expect(ui.answer.locator(".version-label")).toHaveText("2/2");
    await ui.answer.getByLabel("Previous version").click();
    await expect(ui.text).toHaveText("Answer number one.");
    await expect(ui.questions).toHaveText(["[one]"]);
    await expect(ui.answer.locator(".version-label")).toHaveText("1/2");
    await expect(ui.answer.getByLabel("Previous version")).toBeDisabled();
    await ui.answer.getByLabel("Next version").click();
    await expect(ui.text).toHaveText("Answer number two.");
    await expect(ui.answer.getByLabel("Next version")).toBeDisabled();
  });

  test("Enter sends the edit", async ({ ui }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await box(ui).fill("[two]");
    await box(ui).press("Enter");
    await expect(ui.text).toHaveText("Answer number two.");
  });

  for (const how of ["Cancel", "Escape"]) {
    test(`${how} leaves the question as it was`, async ({ ui }) => {
      await ui.ask("[one]");
      await edit(ui).click();
      await box(ui).fill("something else");
      if (how === "Cancel") await ui.transcript.getByRole("button", { name: "Cancel" }).click();
      else await box(ui).press("Escape");
      await expect(ui.questions).toHaveText(["[one]"]);
      await expect(ui.text).toHaveText("Answer number one.");
      await expect(edit(ui)).toBeVisible();
    });
  }

  test("an unchanged or emptied edit asks nothing", async ({ ui }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await box(ui).press("Enter");
    await expect(box(ui)).toHaveCount(0);
    await expect(ui.answer.locator(".version-label")).toHaveCount(0);
    await edit(ui).click();
    await box(ui).fill("");
    await box(ui).press("Enter");
    await expect(box(ui)).toBeVisible();
  });

  test("Regenerate answers again, seeing no more of the chat than before", async ({ ui }) => {
    await ui.ask("hi");
    await ui.ask("[turn]");
    await ui.answer.getByLabel("Regenerate answer").click();
    await expect(ui.answer.locator(".version-label")).toHaveText("2/2");
    await expect(ui.text).toHaveText("This is the second question.");
    await expect(ui.questions).toHaveCount(2);
  });

  test("only the last turn can be changed", async ({ ui, page }) => {
    await ui.ask("[one]");
    await ui.ask("[two]");
    await expect(page.getByLabel("Edit question")).toHaveCount(1);
    await expect(page.getByLabel("Regenerate answer")).toHaveCount(1);
    await expect(ui.questions.first().getByLabel("Edit question")).toHaveCount(0);
  });

  test("the versions come back with the chat", async ({ ui, page }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await box(ui).fill("[two]");
    await box(ui).press("Enter");
    await ui.finished();
    await ui.answer.getByLabel("Previous version").click();
    await expect(ui.text).toHaveText("Answer number one.");
    await page.reload();
    await expect(ui.text).toHaveText("Answer number one.");
    await expect(ui.answer.locator(".version-label")).toHaveText("1/2");
  });

  test("the next question follows the version shown and drops the others", async ({ ui, page }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await box(ui).fill("[two]");
    await box(ui).press("Enter");
    await ui.finished();
    await ui.answer.getByLabel("Previous version").click();
    await expect(ui.text).toHaveText("Answer number one.");
    await ui.ask("[turn]");
    await expect(ui.text).toHaveText("This is the second question.");
    await expect(page.locator(".version-label")).toHaveCount(0);
    await page.reload();
    await expect(ui.questions).toHaveText(["[one]", "[turn]"]);
  });

  test("a stopped edit leaves the turn as it was", async ({ ui }) => {
    await ui.ask("[one]");
    await edit(ui).click();
    await box(ui).fill("[long]");
    await box(ui).press("Enter");
    await expect(ui.text).toContainText("word5");
    await ui.send.click();
    await expect(ui.questions).toHaveText(["[one]"]);
    await expect(ui.text).toHaveText("Answer number one.");
  });
});
