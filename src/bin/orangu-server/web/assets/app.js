(() => {
  "use strict";

  // Every request passes through here: one refused for want of a session —
  // it ran out, or the password or Keycloak settings changed — reloads the page, which the
  // server answers with the sign-in page.
  const plainFetch = window.fetch.bind(window);
  async function fetch(...args) {
    const res = await plainFetch(...args);
    if (res.status === 401 && res.headers.get("x-orangu-sign-in")) location.reload();
    return res;
  }

  document.getElementById("sign-out-btn").addEventListener("click", async () => {
    const res = await fetch("/api/sign-out", { method: "POST" });
    // Keycloak has a session of its own to end.
    if (res.status === 200) location.href = (await res.json()).url;
    else location.reload();
  });

  const transcript = document.getElementById("transcript");
  const input = document.getElementById("input");
  const composer = document.getElementById("composer");
  const sendBtn = document.getElementById("send-btn");
  const reloadBtn = document.getElementById("reload-btn");
  const newChatBtn = document.getElementById("new-chat-btn");
  const historyBtn = document.getElementById("history-btn");
  const historyPanel = document.getElementById("history-panel");
  const historyList = document.getElementById("history-list");
  const historyClearBtn = document.getElementById("history-clear-btn");
  const historySearch = document.getElementById("history-search");
  const historyImportBtn = document.getElementById("history-import-btn");
  const historyImportInput = document.getElementById("history-import-input");
  const themeToggleBtn = document.getElementById("theme-toggle-btn");
  const attachBtn = document.getElementById("attach-btn");
  const attachMenu = document.getElementById("attach-menu");
  const attachmentsEl = document.getElementById("attachments");
  const attachInputs = {
    document: document.getElementById("attach-input-document"),
    image: document.getElementById("attach-input-image"),
    file: document.getElementById("attach-input-file"),
  };

  // `versions`/`activeVersion`: how many versions the last turn has (0
  // until it is edited or regenerated) and which one is shown.
  const state = { sessionId: null, busy: false, abortController: null, versions: 0, activeVersion: 0 };

  // Files staged for the next message. Each entry is
  // {name, mime, size, data} where `data` is base64 of the raw bytes — the
  // server decodes it and extracts text (documents) or notes it as a
  // reference (binaries), since the engine is text-only.
  let pendingAttachments = [];
  const MAX_ATTACHMENT_BYTES = Number(window.__ORANGU_MAX_ATTACHMENT_BYTES__) || 25 * 1024 * 1024;

  // Swapped into #send-btn by setBusy() below — Send while idle, a plain
  // "X" while a reply is streaming so the same button can cancel it.
  const SEND_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>`;
  const STOP_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`;
  // Shown in each assistant message's footer, next to the generation time.
  // The primary action saves the raw Markdown; its adjacent menu offers
  // plain text and the browser's PDF print flow.
  const SAVE_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>`;
  const SPEAK_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>`;
  const EDIT_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`;
  const REGENERATE_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>`;
  const COPY_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>`;
  const COPIED_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="20 6 9 17 4 12"/></svg>`;
  const SAVE_MENU_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`;
  let openSaveMenu = null;

  document.addEventListener("click", (event) => {
    if (openSaveMenu && !openSaveMenu.control.contains(event.target)) {
      openSaveMenu.close();
    }
  });

  const THEME_KEY = "orangu-theme";

  function effectiveTheme() {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") return saved;
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }

  function renderThemeToggle() {
    const dark = effectiveTheme() === "dark";
    const label = dark ? "Switch to light mode" : "Switch to dark mode";
    themeToggleBtn.textContent = dark ? "☀️" : "🌙";
    themeToggleBtn.setAttribute("aria-label", label);
    themeToggleBtn.setAttribute("title", label);
  }

  themeToggleBtn.addEventListener("click", () => {
    localStorage.setItem(THEME_KEY, effectiveTheme() === "dark" ? "light" : "dark");
    document.documentElement.setAttribute("data-theme", effectiveTheme());
    renderThemeToggle();
  });

  renderThemeToggle();

  function escapeHtml(text) {
    return text
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  function addMessage(role, text, attachments) {
    const el = document.createElement("div");
    el.className = `message ${role}`;
    el.textContent = text;
    // Kept for Edit, which shows the question again with its files.
    el.messageText = text;
    el.messageAttachments = attachments || [];
    appendAttachmentChips(el, attachments);
    transcript.appendChild(el);
    transcript.scrollTop = transcript.scrollHeight;
    return el;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }

  // Whether an attachment is a picture the console shows as itself: a
  // staged one carries its bytes (`data`, base64) and a sent one the URL
  // the server kept it at (`image_url`).
  function imageSrcOf(att) {
    if (att.image_url) return att.image_url;
    if (att.data && /^image\/(png|jpeg|jpg|gif|webp|svg\+xml)$/.test(att.mime || "")) {
      return `data:${att.mime};base64,${att.data}`;
    }
    return null;
  }

  // One attachment chip: name + size, and (staged only) a remove button.
  // A picture is a thumbnail instead, its name and size on hover — the
  // picture says more than either.
  function makeAttachmentChip(att, onRemove) {
    const chip = document.createElement("span");
    chip.className = "attachment-chip";

    const imageSrc = imageSrcOf(att);
    if (imageSrc) {
      chip.classList.add("image-chip");
      const img = document.createElement("img");
      img.src = imageSrc;
      img.alt = att.name;
      img.title = `${att.name} (${att.mime || "image"}, ${formatSize(att.size)})`;
      chip.appendChild(img);
    } else {
      const name = document.createElement("span");
      name.className = "chip-name";
      name.textContent = att.name;
      name.title = att.mime ? `${att.name} (${att.mime})` : att.name;

      const size = document.createElement("span");
      size.className = "chip-size";
      size.textContent = formatSize(att.size);

      chip.append(name, size);
    }

    if (onRemove) {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chip-remove";
      remove.setAttribute("aria-label", `Remove ${att.name}`);
      remove.textContent = "×";
      remove.addEventListener("click", onRemove);
      chip.appendChild(remove);
    }
    return chip;
  }

  // Display-only attachments under a sent (or reloaded) user message.
  // Replaces any previous strip, so the `attachments` SSE event can swap
  // the plain chips this renders at send time for the server's richer
  // views once the file has actually been read.
  function appendAttachmentChips(el, attachments) {
    const previous = el.querySelector(":scope > .message-attachments");
    if (previous) previous.remove();
    if (!attachments || attachments.length === 0) return;
    const container = document.createElement("div");
    container.className = "message-attachments";
    for (const att of attachments) {
      container.appendChild(makeAttachmentEntry(att));
    }
    el.appendChild(container);
  }

  // One sent attachment. When the server could read the file, the chip
  // becomes the summary of a collapsed panel holding what it read —
  // diagrams as pictures, then the extracted text. When it couldn't (a
  // binary or unrecognised type: no MIME we can do anything with, nothing
  // extracted) there is nothing behind an expand control, so the chip stays
  // a plain chip and no control is offered.
  //
  // Collapsed by default: the point of a chip is that a message stays
  // readable regardless of how much was attached to it.
  function makeAttachmentEntry(att) {
    const hasDiagrams = att.diagrams && att.diagrams.length > 0;
    const hasText = typeof att.text === "string" && att.text.length > 0;
    if (!hasDiagrams && !hasText) return makeAttachmentChip(att, null);

    const details = document.createElement("details");
    details.className = "attachment-details";

    const summary = document.createElement("summary");
    summary.appendChild(makeAttachmentChip(att, null));
    details.appendChild(summary);

    const body = document.createElement("div");
    body.className = "attachment-body";
    if (hasDiagrams) {
      for (const diagram of att.diagrams) {
        body.appendChild(makeDiagram(diagram, att.name));
      }
      if (att.diagrams_capped) {
        const note = document.createElement("p");
        note.className = "diagram-note";
        note.textContent = `Showing the first ${att.diagrams.length} diagrams in ${att.name}.`;
        body.appendChild(note);
      }
    }
    if (hasText) {
      // Exactly the text that went to the model. `textContent`, so an
      // uploaded file's contents can never be markup here.
      const pre = document.createElement("pre");
      pre.className = "attachment-text";
      const code = document.createElement("code");
      code.textContent = att.text;
      pre.appendChild(code);
      body.appendChild(pre);
    }
    details.appendChild(body);
    return details;
  }

  // The same markup `render.rs` emits for a diagram in a reply, so one set
  // of CSS rules covers both: an <img> per theme plus the collapsed source.
  function makeDiagram(diagram, fileName) {
    const kind = diagram.kind || "mermaid";
    const name = kind === "plantuml" ? "PlantUML" : "Mermaid";
    const figure = document.createElement("figure");
    figure.className = `${kind}-diagram`;

    for (const theme of ["light", "dark"]) {
      const img = document.createElement("img");
      img.className = `${kind}-${theme}`;
      img.src = diagram[theme];
      img.alt = fileName ? `${name} diagram from ${fileName}` : `${name} diagram`;
      // Natural size, so a wide diagram stays legible and the figure
      // scrolls instead of scaling it down. See `web::mermaid`.
      if (diagram.width > 0) {
        img.width = Math.round(diagram.width);
        img.height = Math.round(diagram.height);
      }
      figure.appendChild(img);
    }

    // Same download control `render.rs` puts on a diagram in a reply: the
    // picture is scaled to the message, so this is how the full-resolution
    // original gets out. One per theme, so the saved file matches what's on
    // screen. Plain anchors onto the `data:` URI already in the <img>.
    const actions = document.createElement("div");
    actions.className = "diagram-actions";
    for (const theme of ["light", "dark"]) {
      for (const format of ["svg", "png"]) {
        const href = format === "svg" ? diagram[theme] : diagram[`${theme}_png`];
        if (!href) continue;
        const link = document.createElement("a");
        link.className = `diagram-dl diagram-dl-${theme}`;
        link.href = href;
        link.download = fileName ? `${fileName}.${format}` : `orangu-diagram.${format}`;
        link.title = `Download ${format.toUpperCase()}`;
        link.setAttribute("aria-label", `Download diagram as ${format.toUpperCase()}`);
        link.innerHTML = SAVE_ICON + (kind === "plantuml" ? `<span>${format.toUpperCase()}</span>` : "");
        actions.appendChild(link);
      }
    }
    actions.appendChild(createCopyButton("Copy diagram source"));
    figure.appendChild(actions);

    const details = document.createElement("details");
    details.className = "diagram-source";
    const summary = document.createElement("summary");
    summary.textContent = "Diagram source";
    const pre = document.createElement("pre");
    const code = document.createElement("code");
    code.textContent = diagram.source;
    pre.appendChild(code);
    details.append(summary, pre);
    figure.appendChild(details);

    return figure;
  }

  // Re-render the staged-attachment strip above the input from
  // `pendingAttachments`, each chip removable.
  function renderPendingAttachments() {
    attachmentsEl.innerHTML = "";
    for (const att of pendingAttachments) {
      attachmentsEl.appendChild(
        makeAttachmentChip(att, () => {
          pendingAttachments = pendingAttachments.filter((a) => a !== att);
          renderPendingAttachments();
        }),
      );
    }
    attachmentsEl.hidden = pendingAttachments.length === 0;
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        // readAsDataURL gives "data:<mime>;base64,XXXX" — keep just XXXX.
        const result = String(reader.result);
        const comma = result.indexOf(",");
        resolve(comma >= 0 ? result.slice(comma + 1) : result);
      };
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
  }

  async function stageFiles(fileList) {
    for (const file of Array.from(fileList || [])) {
      if (file.size > MAX_ATTACHMENT_BYTES) {
        window.alert(`"${file.name}" is larger than ${Math.round(MAX_ATTACHMENT_BYTES / (1024 * 1024))} MB and was skipped.`);
        continue;
      }
      try {
        const data = await readFileAsBase64(file);
        pendingAttachments.push({ name: file.name, mime: file.type || "", size: file.size, data });
      } catch (err) {
        console.error("failed to read attachment", file.name, err);
      }
    }
    renderPendingAttachments();
  }

  function addRenderedMessage(role, html, reasoningHtml) {
    const el = document.createElement("div");
    el.className = `message ${role}`;
    if (role === "assistant") {
      // An assistant bubble is two panes, always in this order: what the
      // model thought, then what it answered. Separate elements rather than
      // one blob of HTML because they arrive as separate streams and are
      // updated independently — and because the thinking has to be
      // collapsible, which a run of sibling <p>s cannot be.
      el.appendChild(buildThinkingPane());
      const answer = document.createElement("div");
      answer.className = "answer";
      answer.innerHTML = html ?? "";
      el.appendChild(answer);
      setThinkingHtml(el, reasoningHtml ?? "");
    } else {
      el.innerHTML = html;
    }
    transcript.appendChild(el);
    transcript.scrollTop = transcript.scrollHeight;
    return el;
  }

  // The collapsed chain-of-thought pane. A <details> so it costs no
  // JavaScript to open and closes by default: for a reasoning model the
  // thinking is routinely several times the length of the answer, and left
  // open it buries what the reader asked for. Hidden entirely — not merely
  // empty — until there is thinking to show, so a non-reasoning model's
  // replies look exactly as they did.
  function buildThinkingPane() {
    const details = document.createElement("details");
    details.className = "thinking";
    details.hidden = true;
    const summary = document.createElement("summary");
    summary.className = "thinking-summary";
    summary.textContent = "Thinking";
    const body = document.createElement("div");
    body.className = "thinking-body";
    details.appendChild(summary);
    details.appendChild(body);
    return details;
  }

  // Turns the placeholder bubble (`addMessage("assistant", "🤖")`) into the
  // two-pane shape the moment the first thing to put in it arrives. Doing it
  // here rather than at send time keeps the placeholder exactly as it was —
  // an emoji and nothing else — for the whole of the prompt-processing wait.
  function ensurePanes(assistantEl) {
    if (answerBodyOf(assistantEl)) return;
    assistantEl.textContent = "";
    assistantEl.appendChild(buildThinkingPane());
    const answer = document.createElement("div");
    answer.className = "answer";
    assistantEl.appendChild(answer);
  }

  function thinkingBodyOf(assistantEl) {
    return assistantEl.querySelector(".thinking-body");
  }

  function answerBodyOf(assistantEl) {
    return assistantEl.querySelector(".answer");
  }

  function setThinkingHtml(assistantEl, html) {
    const details = assistantEl.querySelector(".thinking");
    const body = thinkingBodyOf(assistantEl);
    if (!details || !body) return;
    body.innerHTML = html;
    details.hidden = html === "";
  }

  // Applies one streamed delta: keep the first `keep` UTF-16 units of what
  // is already on screen, append the rest. The server renders the whole
  // message every token and sends only where the two renders diverge —
  // sending it whole came to 590 MB for one long reply — so the string
  // rebuilt here is byte-for-byte the server's own render, and the "done"
  // event replaces it wholesale to guarantee that.
  function applyHtmlDelta(previous, payload) {
    const keep = Number.isInteger(payload.keep) ? payload.keep : 0;
    return previous.slice(0, keep) + (payload.add ?? "");
  }

  // Shortest colon-separated D:H:M:S form that fits — leading all-zero
  // units are dropped entirely rather than shown as "0:", so a typical
  // few-second generation reads as "12s", not "0:00:00:12".
  function formatDuration(ms) {
    let totalSeconds = Math.round(ms / 1000);
    const days = Math.floor(totalSeconds / 86400);
    totalSeconds -= days * 86400;
    const hours = Math.floor(totalSeconds / 3600);
    totalSeconds -= hours * 3600;
    const minutes = Math.floor(totalSeconds / 60);
    const seconds = totalSeconds - minutes * 60;
    const pad = (n) => String(n).padStart(2, "0");

    if (days > 0) return `${days}:${pad(hours)}:${pad(minutes)}:${pad(seconds)}`;
    if (hours > 0) return `${hours}:${pad(minutes)}:${pad(seconds)}`;
    if (minutes > 0) return `${minutes}:${pad(seconds)}`;
    return `${seconds}s`;
  }

  // Triggers the browser's native download ("Save As", depending on the
  // user's download-prompt setting) for `content` as a standalone
  // `.md` file — a Blob + object URL fed through a throwaway anchor's
  // `download` attribute, the standard way to save client-side-only
  // content without a server round trip.
  function downloadMarkdown(content) {
    const blob = new Blob([content], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date()
      .toISOString()
      .replace(/[:T]/g, "-")
      .slice(0, 19);
    a.href = url;
    a.download = `orangu-answer-${stamp}.md`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // Same download mechanism as `downloadMarkdown`, plain text instead of
  // markdown — used for the error-bubble debug report below.
  function downloadTextFile(content, filenamePrefix) {
    const blob = new Blob([content], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    const stamp = new Date()
      .toISOString()
      .replace(/[:T]/g, "-")
      .slice(0, 19);
    a.href = url;
    a.download = `${filenamePrefix}-${stamp}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // A code block's text, for its copy and download buttons and its preview.
  //
  // It comes from the DOM rather than a copy carried alongside it: the
  // transcript's HTML is replaced wholesale on every streamed token, so a
  // second copy of every code block would ride along in each of those
  // frames. `textContent` is the block exactly as rendered — licence header
  // included, since `render.rs` puts that on the source it highlights — so
  // what is copied or saved is what the reader was looking at. The
  // highlighter's <span>s contribute no text of their own, and the leading
  // newline is the one syntect opens its <pre> with.
  function codeBlockText(pre) {
    const body = (pre.textContent ?? "").replace(/^\n/, "");
    return body.endsWith("\n") ? body : `${body}\n`;
  }

  // Saves one code block, named by the footer `render.rs` put under it —
  // same Blob + object-URL mechanism as `downloadMarkdown`, a real file
  // name instead of a timestamp.
  function downloadCodeBlock(text, fileName) {
    const blob = new Blob([text], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = fileName || "orangu-snippet.txt";
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  // Delegated from the transcript, once, rather than bound per button:
  // every streamed token reassigns the message's `innerHTML`, which would
  // throw away a listener attached to the button itself.
  transcript.addEventListener("click", (event) => {
    const button = event.target.closest?.(".code-dl, .copy-btn, .code-view");
    if (!button) return;
    const block = button.closest(".code-block, figure");
    const pre = block?.querySelector("pre");
    if (!pre) return;
    if (button.matches(".code-dl")) downloadCodeBlock(codeBlockText(pre), button.dataset.fileName);
    else if (button.matches(".code-view")) togglePreview(block, pre, button);
    else copyFrom(button, codeBlockText(pre));
  });

  // Browsers offer `navigator.clipboard` only over HTTPS and on the machine
  // itself. A console opened over plain HTTP from another machine copies
  // through a selected text box instead.
  async function copyText(text) {
    if (navigator.clipboard) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Refused, by a permission for one: the text box may still do.
      }
    }
    const focused = document.activeElement;
    const box = document.createElement("textarea");
    box.className = "copy-box";
    box.readOnly = true;
    box.value = text;
    document.body.appendChild(box);
    box.focus({ preventScroll: true });
    box.select();
    let copied = false;
    try {
      copied = document.execCommand("copy");
    } catch {
      // Reported by the caller, like a refusal.
    }
    box.remove();
    focused?.focus?.({ preventScroll: true });
    return copied;
  }

  // Copies `text` and says on the button itself how that went.
  async function copyFrom(button, text) {
    const label = (button.dataset.label ??= button.title);
    const copied = await copyText(text);
    const show = (icon, title) => {
      button.innerHTML = icon;
      button.title = title;
      button.setAttribute("aria-label", title);
    };
    show(copied ? COPIED_ICON : STOP_ICON, copied ? "Copied" : "The browser refused to copy");
    clearTimeout(button.copyTimer);
    button.copyTimer = setTimeout(() => show(COPY_ICON, label), 2000);
  }

  function createCopyButton(label) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "copy-btn";
    button.innerHTML = COPY_ICON;
    button.setAttribute("aria-label", label);
    button.title = label;
    return button;
  }

  // What a previewed page may do: run its own scripts and styles and show
  // pictures it carries itself. It can load nothing and send nothing.
  const PREVIEW_POLICY =
    "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; " +
    "img-src data: blob:; font-src data:; media-src data: blob:; form-action 'none'; base-uri 'none'";

  // WebRTC is outside what that policy covers, so it is taken away before
  // the page's own scripts run — and frames with it, as each would bring a
  // copy of its own. Shadow roots declared in markup are left as plain
  // templates: a closed one would hide a frame from the search.
  const PREVIEW_GUARD = `<script>(() => {
    delete window.RTCPeerConnection;
    delete window.webkitRTCPeerConnection;
    const drop = (node) => {
      if (/^i?frame$/i.test(node.nodeName)) node.remove();
      else node.querySelectorAll?.("iframe, frame").forEach((el) => el.remove());
    };
    const watch = (root) =>
      new MutationObserver((records) => records.forEach((record) => record.addedNodes.forEach(drop)))
        .observe(root, { childList: true, subtree: true });
    watch(document);
    const attachShadow = Element.prototype.attachShadow;
    Element.prototype.attachShadow = function (options) {
      const root = attachShadow.call(this, options);
      watch(root);
      return root;
    };
    const plain = (html) => String(html).replace(/shadowrootmode/gi, "data-shadow");
    for (const [owner, names] of [
      [Document.prototype, ["write", "writeln"]],
      [Document, ["parseHTMLUnsafe"]],
      [Element.prototype, ["setHTMLUnsafe"]],
      [ShadowRoot.prototype, ["setHTMLUnsafe"]],
    ]) {
      for (const name of names) {
        const original = owner[name];
        if (!original) continue;
        owner[name] = function (...html) {
          return original.call(this, plain(html.join("")));
        };
      }
    }
    document.currentScript.remove();
  })()</script>`;

  // Swaps a code block between its source and the page or picture it
  // describes. Without `allow-same-origin` the frame is a stranger to the
  // console: it reaches neither its page, its cookies nor its API. The
  // policy comes first in the document, before anything the model wrote,
  // and the console's own policy (web/auth.rs) keeps the frame from
  // navigating elsewhere.
  function togglePreview(block, pre, button) {
    const shown = block.querySelector(".code-preview");
    if (shown) {
      shown.remove();
    } else {
      const holder = document.createElement("div");
      holder.className = "code-preview";
      const frame = document.createElement("iframe");
      frame.setAttribute("sandbox", "allow-scripts");
      frame.referrerPolicy = "no-referrer";
      frame.title = "Preview";
      frame.srcdoc =
        `<!doctype html><meta http-equiv="Content-Security-Policy" content="${PREVIEW_POLICY}">` +
        `<meta http-equiv="x-dns-prefetch-control" content="off"><style>svg{max-width:100%}</style>${PREVIEW_GUARD}` +
        codeBlockText(pre).replace(/shadowrootmode/gi, "data-shadow");
      holder.appendChild(frame);
      pre.after(holder);
    }
    pre.hidden = !shown;
    const label = shown ? "Show preview" : "Show code";
    button.setAttribute("aria-pressed", String(!shown));
    button.setAttribute("aria-label", label);
    button.title = label;
  }

  // Previews wait for the whole answer: until then every token replaces the
  // transcript's HTML, and the frame with it.
  function offerPreviews(assistantEl) {
    for (const button of answerBodyOf(assistantEl)?.querySelectorAll(".code-view") ?? []) {
      button.hidden = false;
    }
  }

  // The answer alone, as it leaves the console: a copy of the bubble without
  // the thinking, the footer and the controls, and with the source of every
  // code block, previewed or not.
  function answerCopy(assistantEl) {
    const answer = assistantEl.cloneNode(true);
    answer
      .querySelectorAll(
        ".thinking, .gen-time, .gen-stats-body, .turn-actions, .speech-note, .diagram-actions, .diagram-source, .mermaid-source, .code-preview",
      )
      .forEach((el) => el.remove());
    answer.querySelectorAll("pre[hidden]").forEach((el) => el.removeAttribute("hidden"));
    return answer;
  }

  // Plain text is taken from the rendered answer rather than naively
  // stripping Markdown: that preserves readable tables, code, and links. The
  // copy has to be in the page while it is read, out of sight: `innerText`
  // puts the line breaks where the layout has them, and what is not in the
  // page has no layout.
  function renderedAnswerText(assistantEl) {
    const answer = answerCopy(assistantEl);
    answer.querySelectorAll(".code-footer").forEach((el) => el.remove());
    answer.classList.add("off-screen");
    document.body.appendChild(answer);
    const text = answer.innerText;
    answer.remove();
    return text.trim();
  }

  // Browser PDF generation is intentionally native: it is available offline,
  // preserves the rendered Markdown, and lets the user pick their normal
  // printer or "Save to PDF" destination. It happens in a new window, so
  // the console stays exactly where it was after saving.
  function printAnswerAsPdf(assistantEl) {
    // Open synchronously from the menu click, before any document work, so
    // browsers recognize this as a user-initiated popup rather than blocking
    // it. The new window is entirely local and has no opener relationship.
    const pdfWindow = window.open("", "_blank");
    if (!pdfWindow) return;
    pdfWindow.opener = null;

    const answer = answerCopy(assistantEl);
    answer.classList.add("pdf-answer");

    pdfWindow.document.open();
    pdfWindow.document.write(`<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>orangu answer</title>
<link rel="stylesheet" href="/static/katex/katex.min.css">
<link rel="stylesheet" href="/static/app.css">
<style>
  body { padding: 24px; background: #fff; color: #000; }
  .pdf-answer { max-width: none; width: auto; padding: 0; border: none; background: none; color: #000; }
  .pdf-answer .code-footer button { display: none; }
  @media print { body { padding: 0; } }
</style>
</head>
<body>${answer.outerHTML}</body>
</html>`);
    pdfWindow.document.close();
    pdfWindow.addEventListener("load", () => {
      pdfWindow.focus();
      pdfWindow.print();
    }, { once: true });
  }

  function addSaveMenuItem(menu, label, onClick) {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "save-format-item";
    item.setAttribute("role", "menuitem");
    item.textContent = label;
    item.addEventListener("click", onClick);
    menu.appendChild(item);
  }

  // A split button keeps Markdown as the one-click default while making the
  // other answer formats discoverable without a dialog.
  function createAnswerSaveControl(assistantEl, rawContent) {
    const control = document.createElement("div");
    control.className = "save-control";

    const markdown = document.createElement("button");
    markdown.type = "button";
    markdown.className = "save-md-btn";
    markdown.innerHTML = SAVE_ICON;
    markdown.setAttribute("aria-label", "Save answer as Markdown");
    markdown.setAttribute("title", "Save answer as Markdown");
    markdown.addEventListener("click", () => downloadMarkdown(rawContent ?? ""));
    control.appendChild(markdown);

    const menu = document.createElement("div");
    menu.className = "save-format-menu";
    menu.setAttribute("role", "menu");
    menu.hidden = true;
    addSaveMenuItem(menu, "Markdown", () => downloadMarkdown(rawContent ?? ""));
    addSaveMenuItem(menu, "Text", () => downloadTextFile(renderedAnswerText(assistantEl), "orangu-answer"));
    addSaveMenuItem(menu, "PDF", () => printAnswerAsPdf(assistantEl));

    const menuButton = document.createElement("button");
    menuButton.type = "button";
    menuButton.className = "save-menu-btn";
    menuButton.innerHTML = SAVE_MENU_ICON;
    menuButton.setAttribute("aria-label", "Choose answer save format");
    menuButton.setAttribute("title", "Choose answer save format");
    const close = () => {
      menu.hidden = true;
      menuButton.setAttribute("aria-expanded", "false");
      if (openSaveMenu?.control === control) openSaveMenu = null;
    };
    menu.addEventListener("click", close);
    menuButton.setAttribute("aria-haspopup", "menu");
    menuButton.setAttribute("aria-expanded", "false");
    menuButton.addEventListener("click", () => {
      if (menu.hidden) {
        if (openSaveMenu) openSaveMenu.close();
        menu.hidden = false;
        menuButton.setAttribute("aria-expanded", "true");
        openSaveMenu = { control, close };
      } else {
        close();
      }
    });
    control.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        close();
        menuButton.focus();
      }
    });
    control.append(menuButton, menu);
    return control;
  }

  // The whole visible transcript, read back out of the DOM rather than
  // kept in a parallel JS structure — `state` deliberately holds nothing
  // but `sessionId`/`busy`/`abortController` (see its own declaration), and
  // the DOM is the one place a turn that *failed* (never persisted to the
  // session file — `sessions::append_turn` only runs on success, see
  // `web/mod.rs`) still exists at all, alongside every earlier, actually-
  // persisted turn. Good enough for a debug report: plain rendered text,
  // not the raw markdown/HTML.
  function collectConversationText() {
    const parts = [];
    for (const child of transcript.children) {
      const role = child.classList.contains("user")
        ? "user"
        : child.classList.contains("assistant")
          ? "assistant"
          : child.classList.contains("error")
            ? "error"
            : "unknown";
      const text = (child.innerText ?? child.textContent ?? "").trim();
      parts.push(`[${role}]\n${text}`);
    }
    return parts.length > 0 ? parts.join("\n\n") : "(empty)";
  }

  // Everything a bug report needs beyond "it broke": the server's own
  // `orangu-server system` report plus model/backend identity (`/api/
  // system-report`, fetched fresh so it reflects VRAM/RAM *right now*, not
  // whatever it was at server startup), the full visible conversation, and
  // the error's own detail — for a panic, `detail` is already the real
  // message plus a captured backtrace (`panic_capture`, `engine::
  // generate::Engine::generate`), not just the generic "task panicked"
  // note `tokio::task::JoinError`'s own `Display` would otherwise give.
  async function buildDebugReport(detail) {
    let systemReport = "(failed to fetch: /api/system-report unreachable)";
    try {
      const res = await fetch("/api/system-report", { cache: "no-store" });
      systemReport = res.ok
        ? await res.text()
        : `(failed to fetch: HTTP ${res.status})`;
    } catch (err) {
      systemReport = `(failed to fetch: ${err})`;
    }
    const detailText =
      detail instanceof Error ? detail.stack || detail.message : String(detail ?? "");

    return [
      "orangu-server web UI debug report",
      `Generated: ${new Date().toISOString()}`,
      "",
      "== System ==",
      systemReport.trimEnd(),
      "",
      "== Conversation ==",
      collectConversationText(),
      "",
      "== Error detail ==",
      detailText,
    ].join("\n");
  }

  // Mirrors `addTimingFooter`'s own shape (a `.gen-time` bar with a save
  // button) but for an error bubble: no generation time to show, and the
  // save button assembles/downloads the debug report above instead of a
  // single answer's raw markdown.
  function addErrorFooter(assistantEl, detail) {
    const footer = document.createElement("div");
    footer.className = "gen-time";

    const saveBtn = document.createElement("button");
    saveBtn.type = "button";
    saveBtn.className = "save-md-btn";
    saveBtn.innerHTML = SAVE_ICON;
    saveBtn.setAttribute("aria-label", "Save debug report");
    saveBtn.setAttribute("title", "Save debug report");
    saveBtn.addEventListener("click", () => {
      buildDebugReport(detail)
        .then((report) => downloadTextFile(report, "orangu-debug-report"))
        .catch((err) => console.error("failed to build debug report:", err));
    });
    footer.appendChild(saveBtn);

    assistantEl.appendChild(footer);
  }

  // Appended once generation finishes (streamed replies only know their
  // own time and raw text at the "done" event; history reloads know both
  // right away from the loaded session) — deliberately its own element
  // rather than baked into the rendered markdown, so it survives
  // `assistantEl.innerHTML = payload.html` reassignments during streaming
  // and never gets treated as message content (copy/paste, markdown
  // re-render, ...).
  // A token count in a few characters: 950, 1.2k, 18k.
  function shortCount(count) {
    if (count < 1000) return String(count);
    if (count < 10000) return `${(count / 1000).toFixed(1)}k`;
    if (count < 1000000) return `${Math.floor(count / 1000)}k`;
    return `${(count / 1000000).toFixed(1)}M`;
  }

  // A short wait to a tenth of a second; anything longer as the footer
  // shows it.
  function preciseDuration(ms) {
    return ms < 10000 ? `${(ms / 1000).toFixed(1)}s` : formatDuration(ms);
  }

  // What answering took (web/sessions.rs, `AnswerStats`): the tokens
  // written, folded open for the prompt, the wait and the rate.
  // Returns the toggle for the footer and the line it opens, which goes
  // under the footer.
  function statsDetails(stats, ms) {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "gen-stats";
    toggle.textContent = `${stats.output_tokens} tokens`;
    toggle.title = "Show what this answer took";
    toggle.setAttribute("aria-expanded", "false");
    const body = document.createElement("div");
    body.className = "gen-stats-body";
    body.hidden = true;
    toggle.addEventListener("click", () => {
      body.hidden = !body.hidden;
      toggle.setAttribute("aria-expanded", String(!body.hidden));
    });
    const parts = [];
    const cached = stats.cached_tokens ? `, ${shortCount(stats.cached_tokens)} cached` : "";
    parts.push(`prompt ${shortCount(stats.prompt_tokens)} tokens${cached}`);
    parts.push(`first token after ${preciseDuration(stats.prompt_ms)}`);
    if (ms > 0) parts.push(`${(stats.output_tokens / (ms / 1000)).toFixed(1)} t/s`);
    parts.push(`${preciseDuration(stats.prompt_ms + ms)} in all`);
    body.textContent = parts.join(" · ");
    return { toggle, body };
  }

  function addTimingFooter(assistantEl, ms, rawContent, tpsText, stats) {
    if (ms == null) return;
    const footer = document.createElement("div");
    footer.className = "gen-time";
    // The server's own count beats the live estimate.
    if (stats && ms > 0) tpsText = `${(stats.output_tokens / (ms / 1000)).toFixed(1)} t/s`;

    // Left-aligned tokens-per-second, kept from the live readout so the
    // final footer shows the same figure the counter settled on (only
    // freshly streamed replies have it — history reloads pass nothing).
    if (tpsText) {
      const rate = document.createElement("span");
      rate.className = "gen-tps";
      rate.textContent = tpsText;
      footer.appendChild(rate);
    }

    const details = stats ? statsDetails(stats, ms) : null;
    if (details) footer.appendChild(details.toggle);

    const time = document.createElement("span");
    time.className = "gen-duration";
    time.textContent = formatDuration(ms);
    footer.appendChild(time);

    footer.appendChild(createSpeakButton(assistantEl, rawContent));
    const copy = createCopyButton("Copy answer as Markdown");
    copy.addEventListener("click", () => copyFrom(copy, rawContent ?? ""));
    footer.appendChild(copy);
    footer.appendChild(createAnswerSaveControl(assistantEl, rawContent));

    assistantEl.appendChild(footer);
    if (details) assistantEl.appendChild(details.body);
  }

  // While a code block is still filling up during streaming, keep it
  // scrolled to its latest line (like `tail -f`) instead of leaving it
  // pinned to the top — the horizontal/vertical scrollbars (`.message
  // pre` in app.css) stay available throughout for manual scrolling.
  function pinCodeBlocksToLatest(el) {
    for (const pre of el.querySelectorAll("pre")) {
      pre.scrollTop = pre.scrollHeight;
    }
  }

  // Typesets every `<span/div class="katex-source" data-tex="...">`
  // placeholder `render.rs` emits for `$...$`/`$$...$$` math — in place,
  // via KaTeX's own `render()` (bundled locally, see index.html; no CDN,
  // this has to work fully offline). `data-tex` round-trips through the
  // DOM already HTML-entity-decoded, so no unescaping is needed here.
  // Malformed TeX (`throwOnError: false`) just leaves the element's
  // existing escaped-source text in place instead of blanking it.
  function renderMathIn(el) {
    if (typeof katex === "undefined") return;
    for (const node of el.querySelectorAll(".katex-source")) {
      try {
        katex.render(node.dataset.tex, node, {
          throwOnError: false,
          displayMode: node.classList.contains("katex-block"),
        });
      } catch (err) {
        console.error("katex render failed:", err);
      }
    }
  }

  // Puts the diagrams from a turn's attachments into that turn's answer.
  //
  // Asked to render an attached diagram, models reliably answer "Here is
  // the rendered content" and then *describe* it in prose — the explanation
  // is right, but no Mermaid comes back, so there is nothing in the reply
  // for the renderer to draw. The picture the reader asked for exists; it
  // just came from the file rather than the model.
  //
  // Two rules keep this honest. It only fires when the answer contains no
  // diagram of its own, so a model that does emit Mermaid is never
  // second-guessed or duplicated. And each figure is captioned with the
  // file it came from, so nothing here reads as something the model drew —
  // the saved message text stays exactly what the model wrote, which is
  // also what the Save-as-Markdown button and the next turn's context see.
  function appendAttachedDiagramsToAnswer(assistantEl, attachments) {
    if (!attachments || attachments.length === 0) return;
    if (assistantEl.querySelector(".mermaid-diagram, .plantuml-diagram")) return;

    for (const att of attachments) {
      for (const diagram of att.diagrams || []) {
        const figure = makeDiagram(diagram, att.name);
        const caption = document.createElement("figcaption");
        caption.className = "diagram-provenance";
        caption.textContent = `From ${att.name}`;
        figure.appendChild(caption);
        assistantEl.appendChild(figure);
      }
    }
  }

  // sendBtn stays enabled throughout a request — while idle it submits the
  // form, while busy its click handler (below) cancels the in-flight
  // request instead, so it can't be disabled the way `input` is.
  function setBusy(busy) {
    state.busy = busy;
    input.disabled = busy;
    attachBtn.disabled = busy;
    sendBtn.classList.toggle("stop", busy);
    sendBtn.innerHTML = busy ? STOP_ICON : SEND_ICON;
    sendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
    sendBtn.setAttribute("title", busy ? "Stop" : "Send");
  }

  // Aborting the fetch closes the SSE connection, which drops the server's
  // receiver on the generation channel — the engine notices the next time
  // it tries to send a token and stops decoding right there (cooperative,
  // not instant, but no explicit server-side cancel endpoint is needed).
  function stopGeneration() {
    if (state.abortController) {
      state.abortController.abort();
    }
  }

  async function createSession() {
    const res = await fetch("/api/sessions", { method: "POST" });
    if (!res.ok) throw new Error(`failed to create session (${res.status})`);
    return res.json();
  }

  // Swaps the empty transcript in without touching History's own
  // visibility — the delete paths below need exactly this and must not
  // close the panel out from under someone tidying up several chats.
  async function startFreshSession() {
    stopPlayback();
    const session = await createSession();
    resetVoiceForSession(session.id);
    state.sessionId = session.id;
    localStorage.setItem("orangu-session-id", session.id);
    transcript.innerHTML = "";
    applyChatSettings(session.settings);
    showContextGauge(null);
  }

  async function newChat() {
    await startFreshSession();
    hideHistory();
  }

  async function loadSession(id) {
    const res = await fetch(`/api/sessions/${encodeURIComponent(id)}`);
    if (!res.ok) throw new Error(`failed to load session (${res.status})`);
    renderSession(await res.json());
    hideHistory();
  }

  // Shows another version of the last turn.
  async function showVersion(index) {
    if (state.busy || !state.sessionId) return;
    const res = await fetch(
      `/api/sessions/${encodeURIComponent(state.sessionId)}/versions/${index}`,
      { method: "POST" },
    );
    if (!res.ok) throw new Error(`failed to switch version (${res.status})`);
    const scroll = transcript.scrollTop;
    renderSession(await res.json());
    transcript.scrollTop = scroll;
  }

  function renderSession(session) {
    stopPlayback();
    resetVoiceForSession(session.id);
    state.sessionId = session.id;
    localStorage.setItem("orangu-session-id", session.id);
    transcript.innerHTML = "";
    let lastStats = null;
    // Diagrams from the attachments on the turn being answered, so a
    // reloaded answer carries the same picture a live one did.
    let pendingTurnDiagrams = [];
    for (const message of session.messages) {
      if (message.role === "assistant") {
        const el = addRenderedMessage("assistant", message.html || escapeHtml(message.content), message.reasoning_html);
        renderMathIn(el);
        offerPreviews(el);
        appendAttachedDiagramsToAnswer(el, pendingTurnDiagrams);
        addTimingFooter(el, message.generation_ms, message.content, null, message.stats);
        lastStats = message.stats || null;
        pendingTurnDiagrams = [];
      } else {
        addMessage(message.role, message.content, message.attachments);
        pendingTurnDiagrams = message.attachments || [];
      }
    }
    state.versions = session.versions || 0;
    state.activeVersion = session.active_version || 0;
    decorateLastTurn();
    applyChatSettings(session.settings);
    showContextGauge(lastStats);
  }

  // The last question and its answer.
  function lastTurnElements() {
    const answer = transcript.lastElementChild;
    if (!answer || !answer.classList.contains("assistant")) return null;
    const question = answer.previousElementSibling;
    if (!question || !question.classList.contains("user")) return null;
    return { question, answer };
  }

  function clearTurnControls() {
    for (const el of transcript.querySelectorAll(".turn-actions")) el.remove();
  }

  function turnButton(icon, label, onClick) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "turn-btn";
    button.innerHTML = icon;
    button.setAttribute("aria-label", label);
    button.setAttribute("title", label);
    button.addEventListener("click", () => {
      if (!state.busy) onClick();
    });
    return button;
  }

  // Edit under the last question, Regenerate and the version switcher under
  // its answer. Only the last turn has them.
  function decorateLastTurn() {
    clearTurnControls();
    const turn = lastTurnElements();
    if (!turn || turn.answer.classList.contains("error")) return;

    const questionActions = document.createElement("div");
    questionActions.className = "turn-actions";
    questionActions.appendChild(turnButton(EDIT_ICON, "Edit question", () => editQuestion(turn.question)));
    turn.question.appendChild(questionActions);

    const answerActions = document.createElement("div");
    answerActions.className = "turn-actions";
    if (state.versions > 1) {
      const switcher = document.createElement("span");
      switcher.className = "version-switch";
      const previous = turnButton("‹", "Previous version", () =>
        showVersion(state.activeVersion - 1).catch((err) => console.error(err)),
      );
      previous.disabled = state.activeVersion === 0;
      const label = document.createElement("span");
      label.className = "version-label";
      label.textContent = `${state.activeVersion + 1}/${state.versions}`;
      const next = turnButton("›", "Next version", () =>
        showVersion(state.activeVersion + 1).catch((err) => console.error(err)),
      );
      next.disabled = state.activeVersion >= state.versions - 1;
      switcher.append(previous, label, next);
      answerActions.appendChild(switcher);
    }
    answerActions.appendChild(
      turnButton(REGENERATE_ICON, "Regenerate answer", () => {
        sendMessage(turn.question.messageText ?? "", [], "regenerate", turn.question.messageAttachments)
          .catch((err) => console.error(err));
      }),
    );
    turn.answer.appendChild(answerActions);
  }

  // Turns the last question into a text box; saving answers the new wording
  // as another version of the turn.
  function editQuestion(questionEl) {
    clearTurnControls();
    const original = questionEl.messageText ?? "";
    const attachments = questionEl.messageAttachments || [];
    questionEl.classList.add("editing");
    questionEl.textContent = "";
    const box = document.createElement("textarea");
    box.className = "edit-box";
    box.value = original;
    box.rows = Math.min(12, Math.max(2, original.split("\n").length));
    const actions = document.createElement("div");
    actions.className = "edit-actions";
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.textContent = "Cancel";
    const save = document.createElement("button");
    save.type = "button";
    save.className = "primary";
    save.textContent = "Send";
    actions.append(cancel, save);
    questionEl.append(box, actions);
    box.focus();
    box.setSelectionRange(box.value.length, box.value.length);

    const restore = () => {
      questionEl.classList.remove("editing");
      questionEl.textContent = original;
      appendAttachmentChips(questionEl, attachments);
      decorateLastTurn();
    };
    const submit = () => {
      const text = box.value.trim();
      if (!text && attachments.length === 0) return;
      if (text === original.trim()) {
        restore();
        return;
      }
      sendMessage(text, [], "edit", attachments).catch((err) => console.error(err));
    };
    cancel.addEventListener("click", restore);
    save.addEventListener("click", submit);
    box.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submit();
      } else if (event.key === "Escape") {
        event.preventDefault();
        restore();
      }
    });
  }

  function formatDate(unixSeconds) {
    return new Date(unixSeconds * 1000).toLocaleString();
  }

  function historyTitle(session) {
    return session.title || "New chat";
  }

  async function refreshHistory() {
    const query = historySearch.value.trim();
    const res = await fetch(query ? `/api/sessions?q=${encodeURIComponent(query)}` : "/api/sessions");
    if (!res.ok) return;
    const sessions = await res.json();
    // A search can come back after the box changed again: show only the
    // answer to what it holds now.
    if (query !== historySearch.value.trim()) return;
    // Nothing to clear is the only reason Clear all ever hides — deleting
    // sessions is unconditional, unlike the model manager's own Delete.
    if (!query) historyClearBtn.hidden = sessions.length === 0;
    historyList.innerHTML = "";
    if (sessions.length === 0) {
      const empty = document.createElement("div");
      empty.className = "history-empty";
      empty.textContent = query ? "No chat matches." : "No previous chats yet.";
      historyList.appendChild(empty);
      return;
    }
    for (const session of sessions) {
      const item = document.createElement("div");
      item.className = "history-item";
      const text = document.createElement("div");
      text.className = "history-item-text";
      const title = document.createElement("div");
      title.className = "history-title";
      title.textContent = historyTitle(session);
      const date = document.createElement("div");
      date.className = "history-date";
      date.textContent = formatDate(session.updated_at);
      text.appendChild(title);
      if (session.snippet) {
        const snippet = document.createElement("div");
        snippet.className = "history-snippet";
        snippet.textContent = session.snippet;
        text.appendChild(snippet);
      }
      text.appendChild(date);
      item.appendChild(text);
      item.addEventListener("click", () => {
        if (item.classList.contains("renaming")) return;
        loadSession(session.id).catch((err) => console.error(err));
      });
      item.appendChild(historyAction(EDIT_ICON, `Rename "${historyTitle(session)}"`, () => {
        renameInPlace(item, title, session);
      }));
      const exportBtn = historyAction(SAVE_ICON, `Export "${historyTitle(session)}"`, () => {
        toggleExportMenu(exportBtn, session);
      });
      item.appendChild(exportBtn);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "history-delete";
      remove.innerHTML = ICON.close;
      remove.title = `Delete "${historyTitle(session)}"`;
      remove.setAttribute("aria-label", remove.title);
      remove.addEventListener("click", (event) => {
        // The row itself opens the chat — without this, deleting one would
        // load it on the way out.
        event.stopPropagation();
        deleteSession(session).catch((err) => console.error(err));
      });
      item.appendChild(remove);
      historyList.appendChild(item);
    }
  }

  function historyAction(icon, label, onClick) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "history-delete history-action";
    button.innerHTML = icon;
    button.title = label;
    button.setAttribute("aria-label", label);
    button.addEventListener("click", (event) => {
      event.stopPropagation();
      onClick();
    });
    return button;
  }

  // The title turns into a text box: Enter or leaving it saves, Esc keeps
  // the old title.
  function renameInPlace(item, titleEl, session) {
    if (item.classList.contains("renaming")) return;
    item.classList.add("renaming");
    const box = document.createElement("input");
    box.type = "text";
    box.className = "history-rename";
    box.value = session.title;
    box.setAttribute("aria-label", "New title");
    titleEl.replaceWith(box);
    box.focus();
    box.select();
    let done = false;
    const finish = async (save) => {
      if (done) return;
      done = true;
      const title = box.value.trim();
      if (save && title && title !== session.title) {
        const res = await fetch(`/api/sessions/${encodeURIComponent(session.id)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title }),
        });
        if (!res.ok) console.error("failed to rename session", await res.text());
      }
      await refreshHistory();
    };
    box.addEventListener("click", (event) => event.stopPropagation());
    box.addEventListener("keydown", (event) => {
      event.stopPropagation();
      if (event.key === "Enter") finish(true).catch((err) => console.error(err));
      if (event.key === "Escape") finish(false).catch((err) => console.error(err));
    });
    box.addEventListener("blur", () => finish(true).catch((err) => console.error(err)));
  }

  let openExportMenu = null;

  function closeExportMenu() {
    if (openExportMenu) openExportMenu.remove();
    openExportMenu = null;
  }

  // Markdown to read or share, JSON (with the chat's pictures) to import.
  function toggleExportMenu(anchor, session) {
    const wasFor = openExportMenu && openExportMenu.dataset.session;
    closeExportMenu();
    if (wasFor === session.id) return;
    const menu = document.createElement("div");
    menu.className = "history-export-menu";
    menu.dataset.session = session.id;
    for (const [label, format] of [["Markdown", "markdown"], ["JSON", "json"]]) {
      const link = document.createElement("a");
      link.href = `/api/sessions/${encodeURIComponent(session.id)}/export?format=${format}`;
      link.textContent = label;
      link.setAttribute("download", "");
      link.addEventListener("click", (event) => {
        event.stopPropagation();
        closeExportMenu();
      });
      menu.appendChild(link);
    }
    anchor.closest(".history-item").after(menu);
    openExportMenu = menu;
  }

  async function importHistory(file) {
    let body;
    try {
      body = JSON.parse(await file.text());
    } catch {
      window.alert(`${file.name} is not a JSON file.`);
      return;
    }
    const res = await fetch("/api/sessions/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      window.alert(`Could not import ${file.name}: ${await res.text()}`);
      return;
    }
    const imported = await res.json();
    historySearch.value = "";
    await loadSession(imported.id);
  }

  // Deleting the session a reply is still streaming into would otherwise
  // see the server write the finished turn back out on "done" —
  // `save_session` recreates the directory — and the chat someone just
  // deleted would reappear a few seconds later. Stopping first is exactly
  // what the Stop button does: the turn never completes, so nothing is
  // persisted.
  function stopIfGeneratingInto(id) {
    if (state.busy && id === state.sessionId) stopGeneration();
  }

  // Both delete paths keep the panel open and re-list afterwards, so the
  // row disappearing is the confirmation. If what went was the chat
  // currently on screen, a fresh empty session takes its place — the
  // transcript would otherwise go on showing a conversation that no longer
  // exists, and the next message sent would 404 against its id.
  async function deleteSession(session) {
    if (
      !window.confirm(`Delete "${historyTitle(session)}"?\n\nThis cannot be undone.`)
    ) {
      return;
    }
    stopIfGeneratingInto(session.id);
    const res = await fetch(`/api/sessions/${encodeURIComponent(session.id)}`, {
      method: "DELETE",
    });
    if (!res.ok) {
      console.error("failed to delete session", await res.text());
      return;
    }
    if (session.id === state.sessionId) await startFreshSession();
    await refreshHistory();
  }

  async function clearHistory() {
    if (!window.confirm("Delete every saved chat?\n\nThis cannot be undone.")) return;
    stopIfGeneratingInto(state.sessionId);
    const res = await fetch("/api/sessions", { method: "DELETE" });
    if (!res.ok) {
      console.error("failed to clear history", await res.text());
      return;
    }
    // Unconditionally, not just when the current chat was in the list: an
    // unsent new chat isn't listed but its directory went with the rest.
    await startFreshSession();
    await refreshHistory();
  }

  function showHistory() {
    refreshHistory().catch((err) => console.error(err));
    historyPanel.hidden = false;
    historyBtn.setAttribute("aria-expanded", "true");
  }

  function hideHistory() {
    historyPanel.hidden = true;
    historyBtn.setAttribute("aria-expanded", "false");
  }

  // Shown in the chat on any failure — the real detail always goes to the
  // browser console (console.error) instead, for whoever's actually
  // debugging it; a chat bubble full of a stack trace or a template-
  // rendering error isn't useful to someone just trying to send a message.
  // The footer's Save button (below) is where that detail actually goes
  // for someone who *does* want it, bundled into a full debug report.
  const FAILURE_MESSAGE = "🦧";

  function showFailure(assistantEl, consoleLabel, detail) {
    console.error(consoleLabel, detail);
    clearImageProgress(assistantEl);
    assistantEl.className = "message error";
    assistantEl.textContent = FAILURE_MESSAGE;
    addErrorFooter(assistantEl, detail);
  }

  // The wait for a picture being generated — see the `progress` event in
  // `sendMessage`. The blinking robot stays, as for any answer still on
  // its way, and beside it the time left counts down second by second:
  // the server says once per step how long it expects the rest to take
  // (`eta_seconds`), and a step can be minutes apart, so the clock runs
  // locally between events and is set from each new one. Built once per
  // answer and updated in place.
  function showImageProgress(assistantEl, payload) {
    let box = assistantEl.querySelector(":scope > .image-progress");
    if (!box) {
      assistantEl.textContent = "";
      box = document.createElement("span");
      box.className = "image-progress";
      const robot = document.createElement("span");
      robot.className = "image-progress-robot";
      robot.textContent = "🤖";
      const label = document.createElement("span");
      label.className = "image-progress-label";
      box.append(robot, label);
      assistantEl.appendChild(box);
      box.timer = setInterval(() => renderImageProgress(box), 1000);
    }
    box.step = Number(payload.step) || 0;
    box.phase = payload.phase || null;
    box.steps = Number(payload.steps) || 0;
    const eta = Number(payload.eta_seconds);
    // Step 0 is the server's announcement before the first step — its
    // estimate from the last measured rate — so the wait is on screen the
    // moment the prompt is sent, not after a first step that may itself be
    // minutes away.
    box.deadline = Number.isFinite(eta) && eta > 0 ? Date.now() + eta * 1000 : null;
    renderImageProgress(box);
  }

  function renderImageProgress(box) {
    const { step, steps, deadline, phase } = box;
    let text = steps > 0 && step > 0 ? `Step ${step}/${steps}` : "Starting";
    // A video model names what is running — the prompt, a stage, the
    // decoders, the file — since a clip spends minutes outside the steps.
    if (phase) text = `${phase.charAt(0).toUpperCase()}${phase.slice(1)}` + (steps > 0 && step > 0 ? ` · step ${step}/${steps}` : "");
    if (deadline !== null) {
      const left = Math.max(0, Math.round((deadline - Date.now()) / 1000));
      text += left > 0 ? ` · ${formatCountdown(left)}` : " · any moment now";
    }
    box.querySelector(".image-progress-label").textContent = text;
  }

  function clearImageProgress(assistantEl) {
    const box = assistantEl.querySelector(":scope > .image-progress");
    if (box) {
      clearInterval(box.timer);
      box.remove();
    }
  }

  // `4h 21m 03s`, `19m 35s`, `6s` — every field the clock ticks through is
  // shown, so a countdown never jumps when an hour or a minute rolls over.
  function formatCountdown(seconds) {
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const rest = seconds % 60;
    const pad = (n) => String(n).padStart(2, "0");
    if (hours > 0) return `${hours}h ${pad(minutes)}m ${pad(rest)}s`;
    if (minutes > 0) return `${minutes}m ${pad(rest)}s`;
    return `${rest}s`;
  }

  // `mode` is "send" for a new turn, or "edit"/"regenerate" for another
  // version of the last one, which replaces it on screen; `shownAttachments`
  // are that question's files, which the server keeps.
  async function sendMessage(text, attachments, mode = "send", shownAttachments = null) {
    attachments = attachments || [];
    stopPlayback();
    const heard = takeHeard(text);
    const replyLanguage = answerLanguage();
    if (!state.sessionId) {
      await newChat();
    }
    clearTurnControls();
    if (mode !== "send") {
      const turn = lastTurnElements();
      if (turn) {
        turn.answer.remove();
        turn.question.remove();
      }
    }
    // Kept so the "attachments" event below can hang diagrams off the user's
    // own message once the server has drawn them (the browser only has the
    // raw file bytes; extraction and rendering are server-side).
    const userEl = addMessage("user", text, shownAttachments || attachments);
    const assistantEl = addMessage("assistant", "🤖");
    assistantEl.classList.add("pending");
    assistantEl.speech = { language: replyLanguage, heard };
    setBusy(true);
    const controller = new AbortController();
    state.abortController = controller;

    // Live tokens-per-second for this answer's footer. orangu-server emits
    // one SSE "token" event per generated token, so counting those events
    // is the token count with no extra server plumbing. The clock starts on
    // the first token (not on send, which would fold prompt-processing
    // latency into the rate) and that first token is excluded from the
    // count, so the figure is steady-state inter-token throughput.
    let tpsStarted = false;
    let tpsStartMs = 0;
    let tpsCount = 0;
    let liveFooter = null;
    // The reader's copy of each pane's rendered HTML, rebuilt from the
    // deltas the server sends — see `applyHtmlDelta`.
    let answerHtml = "";
    let reasoningHtml = "";
    // The server's view of this turn's uploads, as sent by the "attachments"
    // event — kept so the finished answer can carry their diagrams.
    let turnAttachments = [];
    // Set once the server has saved the turn: only then does it get the
    // last turn's controls.
    let turnFinished = false;
    const tpsText = () => {
      if (!tpsStarted || tpsCount === 0) return null;
      const elapsed = (performance.now() - tpsStartMs) / 1000;
      return elapsed > 0 ? `${(tpsCount / elapsed).toFixed(1)} t/s` : null;
    };

    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/messages`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          content: text,
          attachments: attachments.map((a) => ({ name: a.name, mime: a.mime, data: a.data })),
          mode,
          reply_language: replyLanguage,
        }),
        signal: controller.signal,
      });
      if (!res.ok || !res.body) {
        const detail = await res.text().catch(() => "");
        throw new Error(`request failed (${res.status})${detail ? `: ${detail}` : ""}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let sseBuffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        sseBuffer += decoder.decode(value, { stream: true });
        const events = sseBuffer.split("\n\n");
        sseBuffer = events.pop() ?? "";
        for (const raw of events) {
          const line = raw.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          const payload = JSON.parse(line.slice("data: ".length));
          if (payload.type === "attachments") {
            // Sent before the first token: the browser only ever had the raw
            // bytes, so this is the first time it learns what the server
            // read out of them. Swaps the plain chips rendered at send time
            // for expandable ones. The assistant bubble stays "pending" —
            // nothing has been generated yet — so this deliberately sits
            // above the type check below.
            turnAttachments = payload.attachments || [];
            appendAttachmentChips(userEl, turnAttachments);
            continue;
          }
          if (payload.type === "progress") {
            // An image model reports once per denoising step rather than
            // per token: the step count and a countdown of the estimate
            // left beside the robot (the bubble's own blink comes off — the
            // robot inside the box blinks by itself, the clock does not),
            // until the picture lands in the `done` event like any other
            // answer.
            assistantEl.classList.remove("pending");
            showImageProgress(assistantEl, payload);
            transcript.scrollTop = transcript.scrollHeight;
            continue;
          }
          assistantEl.classList.remove("pending");
          if (payload.type === "reasoning" || payload.type === "token" || payload.type === "done") {
            ensurePanes(assistantEl);
            if (payload.type === "done") {
              clearImageProgress(assistantEl);
              // The finished documents, whole — see `applyHtmlDelta`.
              reasoningHtml = payload.reasoning_html ?? "";
              answerHtml = payload.html ?? "";
            } else if (payload.type === "reasoning") {
              reasoningHtml = applyHtmlDelta(reasoningHtml, payload);
            } else {
              answerHtml = applyHtmlDelta(answerHtml, payload);
            }
            // Only the pane that changed is reassigned. The other keeps its
            // DOM — and with it its already-typeset math and the scroll
            // position of any code block the reader had scrolled by hand.
            if (payload.type !== "token") setThinkingHtml(assistantEl, reasoningHtml);
            if (payload.type !== "reasoning") answerBodyOf(assistantEl).innerHTML = answerHtml;
            pinCodeBlocksToLatest(assistantEl);
            renderMathIn(assistantEl);
            if (payload.type !== "done") {
              if (!tpsStarted) {
                tpsStarted = true;
                tpsStartMs = performance.now();
              } else {
                tpsCount += 1;
              }
              // Thinking counts: it is tokens the model generated and time
              // the reader waited, and a rate that stalled at zero for the
              // whole think would be the least useful moment to stop
              // reporting one.
              const text = tpsText();
              if (text) {
                if (!liveFooter) {
                  liveFooter = document.createElement("div");
                  liveFooter.className = "gen-time";
                  const rate = document.createElement("span");
                  rate.className = "gen-tps";
                  liveFooter.appendChild(rate);
                }
                liveFooter.firstChild.textContent = text;
                assistantEl.appendChild(liveFooter);
              }
            }
            if (payload.type === "done") {
              // The live readout is its own element outside the panes, so
              // the per-token `innerHTML` reassignments never touched it and
              // it has to go explicitly — otherwise the final footer below
              // would stack under a second, stale tokens-per-second line.
              if (liveFooter) {
                liveFooter.remove();
                liveFooter = null;
              }
              // Only once the answer is final: an answer still mid-sentence
              // hasn't yet had its chance to produce a diagram of its own.
              appendAttachedDiagramsToAnswer(assistantEl, turnAttachments);
              offerPreviews(assistantEl);
              if (payload.truncated) {
                const notice = document.createElement("p");
                notice.className = "truncated-notice";
                notice.textContent = payload.context_full
                  ? `⚠️ Response was cut off: ${payload.context_full}.`
                  : "⚠️ Response was cut off at the token limit.";
                assistantEl.appendChild(notice);
              }
              addTimingFooter(assistantEl, payload.generation_ms, payload.content, tpsText(), payload.stats);
              if (payload.stats) showContextGauge(payload.stats);
              if (payload.route) noteWorkersTurn(payload.route);
              state.versions = payload.versions || 0;
              state.activeVersion = payload.active_version || 0;
              turnFinished = true;
              if (voice.canSpeak && audioPrefs().output === "speech") {
                playAnswer(assistantEl, payload.content ?? "");
              }
            }
            transcript.scrollTop = transcript.scrollHeight;
          } else if (payload.type === "error") {
            showFailure(assistantEl, "orangu-server generation error:", payload.message);
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        // User-initiated stop, not a failure — leave whatever text already
        // streamed in place (marked as stopped) instead of showing the
        // failure bubble. If nothing had arrived yet, drop the placeholder.
        const hadContent = !assistantEl.classList.contains("pending");
        assistantEl.classList.remove("pending");
        clearImageProgress(assistantEl);
        if (hadContent) {
          const notice = document.createElement("p");
          notice.className = "truncated-notice";
          notice.textContent = "⏹️ Stopped.";
          assistantEl.appendChild(notice);
        } else {
          assistantEl.remove();
        }
      } else {
        showFailure(assistantEl, "orangu-server request failed:", err);
      }
    } finally {
      setBusy(false);
      state.abortController = null;
      // A turn that did not finish was not saved. An edit or regeneration
      // stopped by hand shows the turn as the server still has it; otherwise
      // nothing on screen offers to change a turn the server does not have.
      if (turnFinished) {
        decorateLastTurn();
      } else if (mode !== "send" && controller.signal.aborted) {
        await loadSession(state.sessionId).catch((err) => console.error(err));
      }
    }
  }

  // While busy, sendBtn is a Stop button: intercept its click before the
  // browser's default submit action fires, so it cancels instead of
  // re-submitting the (disabled, empty) composer.
  sendBtn.addEventListener("click", (event) => {
    if (state.busy) {
      event.preventDefault();
      stopGeneration();
    }
  });

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.busy) return;
    const text = input.value.trim();
    if (!text && pendingAttachments.length === 0) return;
    const attachments = pendingAttachments;
    pendingAttachments = [];
    renderPendingAttachments();
    input.value = "";
    sendMessage(text, attachments).catch((err) => console.error(err));
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });

  newChatBtn.addEventListener("click", () => {
    newChat().catch((err) => console.error(err));
  });

  // Attach ("+") button: toggle the Document/File menu; each item opens the
  // matching hidden <input type=file>.
  function setAttachMenu(open) {
    attachMenu.hidden = !open;
    attachBtn.setAttribute("aria-expanded", open ? "true" : "false");
  }

  attachBtn.addEventListener("click", (event) => {
    event.stopPropagation();
    setAttachMenu(attachMenu.hidden);
  });

  for (const item of attachMenu.querySelectorAll("button[data-attach]")) {
    item.addEventListener("click", () => {
      setAttachMenu(false);
      attachInputs[item.dataset.attach].click();
    });
  }

  for (const inputEl of Object.values(attachInputs)) {
    inputEl.addEventListener("change", () => {
      // Copied first: emptying the input empties its list too.
      const files = Array.from(inputEl.files);
      inputEl.value = ""; // allow re-picking the same file later
      stageFiles(files).catch((err) => console.error(err));
    });
  }

  // Close the menu on an outside click or Escape.
  document.addEventListener("click", (event) => {
    if (!attachMenu.hidden && event.target !== attachBtn && !attachMenu.contains(event.target)) {
      setAttachMenu(false);
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") setAttachMenu(false);
  });

  reloadBtn.addEventListener("click", () => {
    window.location.reload();
  });

  // The Reload button stays hidden (see index.html) until the running
  // server's assets no longer match what this page was loaded with —
  // otherwise there's nothing for it to fix.
  const ASSET_VERSION = window.__ORANGU_ASSET_VERSION__;
  const UPDATE_CHECK_INTERVAL_MS = 60000;

  async function checkForUpdate() {
    if (!reloadBtn.hidden) return;
    try {
      const res = await fetch("/api/asset-version", { cache: "no-store" });
      if (!res.ok) return;
      const { version } = await res.json();
      if (version && version !== ASSET_VERSION) {
        reloadBtn.hidden = false;
      }
    } catch {
      // Server unreachable right now — nothing to report.
    }
  }

  setInterval(() => checkForUpdate().catch((err) => console.error(err)), UPDATE_CHECK_INTERVAL_MS);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") checkForUpdate().catch((err) => console.error(err));
  });
  checkForUpdate().catch((err) => console.error(err));

  historyBtn.addEventListener("click", () => {
    if (historyPanel.hidden) {
      showHistory();
    } else {
      hideHistory();
    }
  });

  historyClearBtn.addEventListener("click", () => {
    clearHistory().catch((err) => console.error(err));
  });

  let historySearchTimer = null;
  historySearch.addEventListener("input", () => {
    clearTimeout(historySearchTimer);
    historySearchTimer = setTimeout(() => refreshHistory().catch((err) => console.error(err)), 200);
  });
  historyImportBtn.addEventListener("click", () => historyImportInput.click());
  historyImportInput.addEventListener("change", () => {
    const [file] = historyImportInput.files;
    historyImportInput.value = "";
    if (file) importHistory(file).catch((err) => console.error(err));
  });

  // ---------------------------------------------------------------- models

  // The model manager (see web/models.rs): `orangu-server list`'s own table
  // as the view — NR / MODEL / QUANT / SIZE / SUPPORTED, the same strings
  // the CLI prints, rendered server-side so the two cannot disagree — plus
  // Show and Delete per row and a download box above it. Every action is an
  // icon button whose label lives in its `title`/`aria-label`, matching the
  // rest of this UI's chrome.

  // Settings: one dialog of panes — this chat's settings, MCP servers, the
  // model manager, the picture, clip and speech settings, the workers —
  // picked from the brand-brown column on its left.
  // The overlay is shared; each pane keeps its own state below, and the
  // model manager's polling runs only while its pane is the one shown.
  const settingsBtn = document.getElementById("settings-btn");
  const settingsOverlay = document.getElementById("settings-overlay");
  const settingsCloseBtn = document.getElementById("settings-close-btn");
  const settingsSaveBtn = document.getElementById("settings-save-btn");
  const settingsCancelBtn = document.getElementById("settings-cancel-btn");
  const settingsTabs = Array.from(document.querySelectorAll("#settings-nav .settings-tab"));
  const settingsPanes = {
    chat: document.getElementById("chat-panel"),
    mcps: document.getElementById("mcps-panel"),
    models: document.getElementById("models-panel"),
    monitor: document.getElementById("monitor-panel"),
    image: document.getElementById("image-panel"),
    video: document.getElementById("video-panel"),
    audio: document.getElementById("audio-panel"),
    workers: document.getElementById("workers-panel"),
  };
  const modelsOverlay = settingsOverlay;
  const modelsReloadBtn = document.getElementById("models-reload-btn");
  const modelsDirEl = document.getElementById("models-dir");
  const modelsCurrentEl = document.getElementById("models-current");
  const modelsTableEl = document.getElementById("models-table");
  const modelsJobEl = document.getElementById("models-job");
  const modelsNoticeEl = document.getElementById("models-notice");
  const modelsDownloadForm = document.getElementById("models-download-form");
  const modelsDownloadInput = document.getElementById("models-download-input");
  const modelsMetadataEl = document.getElementById("models-metadata");
  const modelsMetadataTitle = document.getElementById("models-metadata-title");
  const modelsMetadataBody = document.getElementById("models-metadata-body");
  const modelsMetadataTensorsBtn = document.getElementById("models-metadata-tensors-btn");
  const modelsMetadataFullBtn = document.getElementById("models-metadata-full-btn");
  const modelsMetadataSaveBtn = document.getElementById("models-metadata-save-btn");
  const modelsMetadataCloseBtn = document.getElementById("models-metadata-close-btn");

  const ICON = {
    // Load — a play triangle: start serving this one.
    load: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="6 3 20 12 6 21 6 3"/></svg>`,
    // The loaded row's marker, in place of its Load button.
    loaded: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>`,
    // Show — a document with lines on it, for "this file's metadata".
    show: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8Z"/><polyline points="14 2 14 8 20 8"/><line x1="8" y1="13" x2="16" y2="13"/><line x1="8" y1="17" x2="14" y2="17"/></svg>`,
    trash: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>`,
    close: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>`,
  };

  // How often the panel re-reads /api/models while it's open. A download's
  // progress is the only thing that moves on its own, and it moves in
  // megabytes, so a second is plenty. The poll deliberately does *not* pass
  // `rescan` — re-reading the models directory opens every GGUF header under
  // it (seconds, on a directory holding a few dozen models), and nothing on
  // disk changes on its own. A rescan is asked for exactly where the
  // directory can have changed: when the panel opens, after an action, and
  // from the Rescan button.
  const MODELS_POLL_MS = 1000;

  const modelsState = {
    open: false,
    timer: null,
    busy: false,
    // Row numbers the Hub says are behind their repo, applied to the next
    // listing — `list`'s own `(Refresh)` marker.
    behind: new Set(),
    // Which model's metadata the viewer is showing, and how — kept so the
    // tensors/full toggles can re-fetch the same target.
    metadata: { model: null, title: "", tensors: false, full: false, text: "" },
    // What the table was last built from. The poll runs once a second and
    // the table almost never changes between two of them — rebuilding it
    // anyway would drop hover state and any tooltip the pointer is resting
    // on, once a second, for nothing.
    tableSignature: null,
    // Set across a Load: the poll below expects failures then, and must not
    // report them as the panel breaking.
    handingOver: false,
  };

  function formatBytes(bytes) {
    if (bytes == null) return "";
    const units = ["B", "KiB", "MiB", "GiB", "TiB"];
    let value = bytes;
    let unit = 0;
    while (value >= 1024 && unit < units.length - 1) {
      value /= 1024;
      unit += 1;
    }
    return `${unit === 0 ? value : value.toFixed(1)} ${units[unit]}`;
  }

  function formatEta(seconds) {
    if (seconds == null) return "";
    const minutes = Math.floor(seconds / 60);
    if (minutes < 1) return "<1m";
    if (minutes < 60) return `${minutes}m`;
    return `${Math.floor(minutes / 60)}h:${String(minutes % 60).padStart(2, "0")}m`;
  }

  function iconButton(icon, label, onClick, extraClass) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `icon-btn row-btn${extraClass ? ` ${extraClass}` : ""}`;
    btn.innerHTML = icon;
    btn.setAttribute("aria-label", label);
    btn.title = label;
    if (onClick) btn.addEventListener("click", onClick);
    return btn;
  }

  // A transient line above the table: the result of the last action, or the
  // reason it was refused. Errors carry the server's own message verbatim —
  // "this model is currently loaded", "not enough free space", and the like
  // are exactly what the user needs to read.
  function modelsNotice(message, kind) {
    modelsNoticeEl.textContent = message;
    modelsNoticeEl.className = kind === "error" ? "models-notice error" : "models-notice";
    modelsNoticeEl.hidden = !message;
  }

  // Every mutating action goes through here: it serializes them (one at a
  // time, so a delete can't race the load that would have made it legal),
  // shows the outcome, and re-reads the listing afterwards either way.
  async function modelsAction(label, request) {
    if (modelsState.busy) return;
    modelsState.busy = true;
    modelsNotice(`${label}…`);
    modelsOverlay.classList.add("busy");
    try {
      const res = await request();
      const text = await res.text();
      if (!res.ok) {
        modelsNotice(text.trim() || `failed (${res.status})`, "error");
      } else {
        let message = "";
        try {
          message = JSON.parse(text).message || "";
        } catch {
          message = "";
        }
        modelsNotice(message);
      }
    } catch (err) {
      modelsNotice(String(err), "error");
    } finally {
      modelsState.busy = false;
      modelsOverlay.classList.remove("busy");
      // A rescan, not a cached read: an action is exactly what changes the
      // models directory.
      await refreshModels(true);
    }
  }

  // Which of the listed rows is actually serving requests, and on what.
  function renderCurrent(current, loading) {
    modelsCurrentEl.innerHTML = "";
    const name = document.createElement("div");
    name.className = "models-current-name";
    name.textContent = current.display;
    const detail = document.createElement("div");
    detail.className = "models-subtle";
    detail.textContent =
      `${current.architecture} · ${current.backend} · ${current.n_layer} layers · ` +
      `${current.n_ctx} ctx · ${current.role} · ${current.slots} slot(s)` +
      // A bundled server's model is inside the executable rather than in the
      // directory below, so it has no row to be marked "loaded" on and no
      // Delete button anywhere — which needs saying, or the listing reads as
      // if none of these models were serving anything.
      (current.bundled ? " · bundled" : "");
    detail.title = current.bundled
      ? `embedded in ${current.path}`
      : current.path;
    modelsCurrentEl.append(name, detail);
    if (loading) {
      const notice = document.createElement("div");
      notice.className = "models-loading";
      notice.textContent = `Loading ${loading}… the server is restarting itself on it.`;
      modelsCurrentEl.appendChild(notice);
    }
  }

  function renderJob(job) {
    modelsJobEl.innerHTML = "";
    modelsJobEl.hidden = !job;
    if (!job) return;

    const header = document.createElement("div");
    header.className = "models-job-header";
    const title = document.createElement("span");
    title.textContent = job.spec;
    header.appendChild(title);

    const p = job.progress || {};
    if (job.state === "running") {
      const summary = document.createElement("span");
      summary.className = "models-subtle";
      const eta = formatEta(p.eta_secs);
      summary.textContent =
        `${p.percent ?? 0}% — ${formatBytes(p.done_bytes || 0)} of ` +
        `${formatBytes(p.total_bytes || 0)}${eta ? `, ETA ${eta}` : ""}`;
      header.appendChild(summary);
    } else {
      const state = document.createElement("span");
      state.className = job.state === "failed" ? "models-job-failed" : "models-subtle";
      state.textContent = job.message || job.state;
      header.appendChild(state);
      // Only a finished job can be dismissed — there is no cancellation, and
      // a dismiss button that hid a live download would be a lie.
      header.appendChild(
        iconButton(ICON.close, "Dismiss", () =>
          modelsAction("Dismissing", () => fetch("/api/models/job", { method: "DELETE" })),
        ),
      );
    }
    modelsJobEl.appendChild(header);

    if (job.state === "running") {
      modelsJobEl.appendChild(progressBar(p.percent ?? 0));
      for (const file of p.files || []) {
        const line = document.createElement("div");
        line.className = "models-job-file";
        const name = document.createElement("span");
        name.className = "models-job-file-name";
        name.textContent = file.label;
        name.title = file.label;
        const status = document.createElement("span");
        status.className = "models-subtle";
        const percent = file.size ? Math.min(100, Math.floor((file.downloaded * 100) / file.size)) : 0;
        status.textContent =
          file.state === "done"
            ? "100%"
            : file.state === "retrying"
              ? `${percent}% (retry ${file.retry})`
              : file.state === "verifying"
                ? `verifying ${file.size ? Math.floor((file.verified * 100) / file.size) : 0}%`
                : file.state === "queued"
                  ? "queued"
                  : `${percent}%`;
        line.append(name, status);
        modelsJobEl.appendChild(line);
      }
    }
  }

  function progressBar(percent) {
    const track = document.createElement("div");
    track.className = "models-progress";
    const fill = document.createElement("div");
    fill.className = "models-progress-fill";
    fill.style.width = `${Math.max(0, Math.min(100, percent))}%`;
    track.appendChild(fill);
    return track;
  }

  // `orangu-server list`, as a table: the same five columns, the same
  // strings (the server sends `quant`/`size`/`supported` already formatted
  // by the CLI's own code), the same greying of a row this build can't
  // load, the same `(Refresh)` marker on a row whose repo has moved on, and
  // the same `error:` row replacing the cells for a file whose header
  // wouldn't parse. Two icons per row: Show and Delete.
  function renderTable(models, canLoad, canDelete, canDownload, loading) {
    modelsTableEl.innerHTML = "";
    if (models.length === 0) {
      const empty = document.createElement("div");
      empty.className = "models-empty";
      empty.textContent = canDownload
        ? "No models here yet — download one above."
        : "No models here yet.";
      modelsTableEl.appendChild(empty);
      return;
    }

    const table = document.createElement("table");
    const head = document.createElement("thead");
    head.innerHTML =
      "<tr><th class='num'>NR</th><th>MODEL</th><th>QUANT</th>" +
      "<th class='num'>SIZE</th><th>SUPPORTED</th><th></th></tr>";
    table.appendChild(head);
    const body = document.createElement("tbody");

    for (const model of models) {
      const row = document.createElement("tr");
      if (model.loaded) row.classList.add("loaded");
      // `list` greys a row it can't load; an error row is greyed too, since
      // there is nothing there to load either.
      if (!model.loadable || model.error) row.classList.add("unsupported");

      const nr = document.createElement("td");
      nr.className = "num";
      nr.textContent = model.nr;

      const label = document.createElement("td");
      label.className = "models-label";
      label.textContent = model.label;
      label.title = model.path;
      if (model.loaded) {
        const badge = document.createElement("span");
        badge.className = "models-badge loaded";
        badge.textContent = "loaded";
        badge.title = "The model this server is serving";
        label.appendChild(badge);
      }
      if (model.refresh) {
        const badge = document.createElement("span");
        badge.className = "models-badge";
        badge.textContent = "Refresh";
        badge.title =
          "This repo has a newer revision on Hugging Face — " +
          "`orangu-server refresh` downloads it again";
        label.appendChild(badge);
      }

      row.append(nr, label);

      if (model.error) {
        // `list` drops SIZE and SUPPORTED entirely for an unreadable file
        // and prints the error across the rest of the line.
        const error = document.createElement("td");
        error.colSpan = 3;
        error.textContent = `error: ${model.error}`;
        error.title = model.error;
        error.className = "models-row-error";
        row.appendChild(error);
      } else {
        const quant = document.createElement("td");
        quant.textContent = model.quant;

        const size = document.createElement("td");
        size.className = "num";
        size.textContent = model.size;

        const supported = document.createElement("td");
        supported.textContent = model.supported;

        row.append(quant, size, supported);
      }

      const actions = document.createElement("td");
      actions.className = "models-actions";

      // Nothing at all when `[web].reexec` is off (or the platform has no
      // execve): no Load button, and no check mark in its place either —
      // which row is serving is already on the row itself, as the `loaded`
      // badge beside its name. A column of permanently dead buttons explains
      // nothing that the config file doesn't explain better.
      if (canLoad) {
        if (model.loaded) {
          const marker = iconButton(ICON.loaded, "Currently loaded", null, "is-loaded");
          marker.disabled = true;
          actions.appendChild(marker);
        } else {
          const load = iconButton(ICON.load, `Load ${rowTitle(model)}`, () => {
            if (
              !window.confirm(
                `Load "${rowTitle(model)}"?\n\nThe server restarts itself on this model. ` +
                  `Chat history is kept; anything still generating is not.`,
              )
            ) {
              return;
            }
            loadModel(model);
          });
          // Disabled, not removed, for the two reasons that *are* conditional
          // — a handover already running, and a model this build can't load —
          // so the button says which rather than the click discovering it.
          if (loading) {
            load.disabled = true;
            load.title = `Already loading ${loading}`;
          } else if (!model.loadable) {
            load.disabled = true;
            load.title = "This build cannot load this model";
          }
          load.setAttribute("aria-label", load.title);
          actions.appendChild(load);
        }
      }

      actions.appendChild(
        iconButton(ICON.show, `Show ${model.label}`, () =>
          showMetadata(String(model.nr), rowTitle(model)),
        ),
      );

      // Same for Delete: switched off in the config means no button, not a
      // dead one.
      if (!canDelete) {
        row.appendChild(actions);
        body.appendChild(row);
        continue;
      }

      const remove = iconButton(
        ICON.trash,
        `Delete ${model.label}`,
        () => {
          if (
            !window.confirm(
              `Delete "${rowTitle(model)}" (${model.size})?\n\nThis cannot be undone.`,
            )
          ) {
            return;
          }
          modelsAction(`Deleting ${model.label}`, () =>
            fetch("/api/models", {
              method: "DELETE",
              headers: { "Content-Type": "application/json" },
              // Addressed by `nr`, not by label: a repo with several
              // quantizations on disk prints the same bare MODEL on every
              // one of their rows, so a label would delete whichever came
              // first rather than the row that was clicked. `path` is what
              // the server checks the row against — see ModelRequest::path
              // in web/models.rs.
              body: JSON.stringify({ model: String(model.nr), path: model.path }),
            }),
          );
        },
        "danger",
      );
      // The loaded model's weights are mapped by the running engine, so
      // deleting the file would leave it reading something with no name.
      remove.disabled = model.loaded;
      if (model.loaded) {
        remove.title = "This is the model this server is serving";
        remove.setAttribute("aria-label", remove.title);
      }
      actions.appendChild(remove);

      row.appendChild(actions);
      body.appendChild(row);
    }
    table.appendChild(body);
    modelsTableEl.appendChild(stackable(table));
  }

  // How a row is named in a confirmation dialog and above its metadata:
  // MODEL:QUANT, since MODEL alone can name several rows.
  function rowTitle(model) {
    return model.quant && model.quant !== "-" ? `${model.label}:${model.quant}` : model.label;
  }

  // Load: the server replaces itself with a new process serving the chosen
  // model (see reexec.rs). Its listening socket survives the exec, so the
  // port never goes away — but the connection this page has open at that
  // moment does not, and neither does the response to the request that
  // asked for it. So both "got the 202" and "the connection died" mean the
  // same thing here, and both are followed by waiting for the new image.
  async function loadModel(model) {
    if (modelsState.busy) return;
    modelsState.busy = true;
    modelsState.handingOver = true;
    modelsOverlay.classList.add("busy");
    modelsNotice(`Loading ${rowTitle(model)}…`);
    const before = model.path;
    try {
      const res = await fetch("/api/models/select", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        // By `nr`, like every other row action — see the Delete button.
        body: JSON.stringify({ model: String(model.nr), path: model.path }),
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => "");
        modelsNotice(detail.trim() || `failed (${res.status})`, "error");
        return;
      }
    } catch {
      // Reset before the reply arrived — the handover beat it. Fall through
      // and find out from the new image.
    }
    const current = await waitForServer();
    if (!current) {
      modelsNotice(
        "The server did not come back. It may still be loading, or the model may have failed " +
          "to load and it fell back — check its output.",
        "error",
      );
    } else if (current.path === before) {
      modelsNotice(`Now serving ${current.display}.`);
    } else {
      // Came back on something else: the load failed and the fallback took
      // over (see ORANGU_FALLBACK_MODEL in reexec.rs).
      modelsNotice(
        `${rowTitle(model)} did not load — the server fell back to ${current.display}.`,
        "error",
      );
    }
    modelsState.busy = false;
    modelsState.handingOver = false;
    modelsOverlay.classList.remove("busy");
    await refreshModels(true).catch(() => {});
  }

  // Polls until the replacement process answers, and returns what it is
  // serving. The wait is generous because a cold load of a large model on a
  // slow disk genuinely takes minutes — and it costs nothing to wait, since
  // the alternative is telling the user it failed while it is still working.
  const HANDOVER_TIMEOUT_MS = 300000;

  async function waitForServer() {
    const deadline = Date.now() + HANDOVER_TIMEOUT_MS;
    // The old image is still answering for the grace period before it execs,
    // so don't accept the very first reply as proof it came back.
    await new Promise((resolve) => setTimeout(resolve, 1000));
    while (Date.now() < deadline) {
      try {
        const res = await fetch("/api/models", { cache: "no-store" });
        if (res.ok) {
          const data = await res.json();
          if (!data.loading) return data.current;
        }
      } catch {
        // Not accepting yet — the exec is in flight, or the model is loading.
      }
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    return null;
  }

  async function refreshModels(rescan) {
    const res = await fetch(`/api/models${rescan ? "?rescan=true" : ""}`, { cache: "no-store" });
    if (!res.ok) {
      modelsNotice(`could not read the models directory (${res.status})`, "error");
      return;
    }
    const data = await res.json();
    const dir = [
      data.models_dir,
      data.disk_used_bytes != null ? `${formatBytes(data.disk_used_bytes)} used` : null,
      data.disk_available_bytes != null ? `${formatBytes(data.disk_available_bytes)} free` : null,
    ]
      .filter(Boolean)
      .join(" · ");
    modelsDirEl.textContent = dir;
    modelsDirEl.title = data.models_dir;
    // The Hub lookup runs on its own schedule (see refreshUpdateBadges), so
    // its answer is merged onto whatever listing is current.
    for (const model of data.models) {
      model.refresh = modelsState.behind.has(model.nr);
    }
    renderCurrent(data.current, data.loading);
    renderJob(data.job);
    // `[web].download` off means no download box at all, the same
    // rule Load and Delete follow — not a box that only ever refuses.
    modelsDownloadForm.hidden = !data.can_download;
    // `can_load`/`loading` change what a row's Load button does, so they
    // are part of what the table is compared on, not just the rows.
    const signature = JSON.stringify([
      data.models,
      data.can_load,
      data.can_delete,
      data.can_download,
      data.loading ?? null,
    ]);
    if (signature !== modelsState.tableSignature) {
      modelsState.tableSignature = signature;
      renderTable(data.models, data.can_load, data.can_delete, data.can_download, data.loading);
    }
    // The topbar name follows the loaded model, so a handover is visible
    // without reloading the page.
    document.getElementById("model-name").textContent = data.current.display;
  }

  // `list`'s own `(Refresh)` marker. Once per panel opening rather than on
  // every poll: it is one network round trip per distinct repo, and a repo
  // does not gain a new revision while someone is looking at a table. A
  // failure is silent — "unknown" is not "behind", the same rule
  // `orangu-server list` follows.
  async function refreshUpdateBadges() {
    try {
      const res = await fetch("/api/models/updates", { cache: "no-store" });
      if (!res.ok) return;
      const { behind } = await res.json();
      modelsState.behind = new Set(behind || []);
      if (modelsState.open) await refreshModels(false);
    } catch {
      // Offline, or the Hub is unreachable — leave every badge off.
    }
  }

  // `model` is the row's NR (exact — see the load button above); `title` is
  // what to call it on screen.
  async function showMetadata(model, title) {
    modelsState.metadata.model = model;
    modelsState.metadata.title = title ?? modelsState.metadata.title;
    modelsMetadataEl.hidden = false;
    modelsMetadataTitle.textContent = modelsState.metadata.title;
    modelsMetadataBody.textContent = "Loading…";
    const params = new URLSearchParams({ model });
    if (modelsState.metadata.tensors) params.set("tensors", "true");
    if (modelsState.metadata.full) params.set("full", "true");
    try {
      const res = await fetch(`/api/models/metadata?${params}`, { cache: "no-store" });
      const text = await res.text();
      modelsState.metadata.text = res.ok ? text : "";
      modelsMetadataBody.textContent = res.ok ? text : `Could not read it: ${text.trim()}`;
      modelsMetadataBody.scrollTop = 0;
    } catch (err) {
      modelsMetadataBody.textContent = String(err);
    }
  }

  function toggleMetadataOption(key, button) {
    modelsState.metadata[key] = !modelsState.metadata[key];
    button.setAttribute("aria-pressed", modelsState.metadata[key] ? "true" : "false");
    button.classList.toggle("pressed", modelsState.metadata[key]);
    if (modelsState.metadata.model) {
      showMetadata(modelsState.metadata.model).catch((err) => console.error(err));
    }
  }

  modelsMetadataTensorsBtn.addEventListener("click", () =>
    toggleMetadataOption("tensors", modelsMetadataTensorsBtn),
  );
  modelsMetadataFullBtn.addEventListener("click", () =>
    toggleMetadataOption("full", modelsMetadataFullBtn),
  );
  modelsMetadataSaveBtn.addEventListener("click", () => {
    if (!modelsState.metadata.text) return;
    const name = (modelsState.metadata.title || "model").replace(/[^\w.-]+/g, "-");
    downloadTextFile(modelsState.metadata.text, `orangu-${name}-metadata`);
  });
  modelsMetadataCloseBtn.addEventListener("click", () => {
    modelsMetadataEl.hidden = true;
    modelsState.metadata.model = null;
  });

  modelsDownloadForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const repo = modelsDownloadInput.value.trim();
    if (!repo) return;
    modelsDownloadInput.value = "";
    modelsAction(`Starting download of ${repo}`, () =>
      fetch("/api/models/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo }),
      }),
    ).catch((err) => console.error(err));
  });

  function openModels() {
    modelsState.open = true;
    modelsNotice("");
    refreshModels(true).catch((err) => console.error(err));
    refreshUpdateBadges().catch((err) => console.error(err));
    modelsState.timer = setInterval(() => {
      // `loadModel` drives its own polling across a handover, and every
      // request in that window is expected to fail.
      if (modelsState.handingOver) return;
      refreshModels(false).catch((err) => console.error(err));
    }, MODELS_POLL_MS);
  }

  function closeModels() {
    modelsState.open = false;
    modelsMetadataEl.hidden = true;
    modelsState.metadata.model = null;
    if (modelsState.timer) {
      clearInterval(modelsState.timer);
      modelsState.timer = null;
    }
  }

  modelsReloadBtn.addEventListener("click", () => {
    modelsNotice("");
    refreshModels(true).catch((err) => console.error(err));
    refreshUpdateBadges().catch((err) => console.error(err));
  });

  document.addEventListener("click", (event) => {
    if (
      !historyPanel.hidden &&
      !historyPanel.contains(event.target) &&
      // historyBtn.contains(), not `!== historyBtn` — a click lands on the
      // button's inner <svg>/<path>, never the <button> element itself, so
      // the strict equality check always treated it as an outside click
      // and closed the panel the instant showHistory() had just opened it.
      !historyBtn.contains(event.target)
    ) {
      hideHistory();
    }
  });

  // ------------------------------------------------------------ mcps --
  // The MCP servers the configuration file names. The pane edits a draft
  // of the list — Add, Edit and Delete each through a small form with its
  // own OK and Cancel — and the dialog's Save writes the draft to the file
  // (`PUT /api/mcps`), which the server rewrites one section at a time.
  // This server never connects to an MCP server itself, so a written
  // change is complete the moment it is in the file; a server started from
  // the file afterwards is what reads it, and Save's pop-up says so.
  const mcpsTable = document.getElementById("mcps-table");
  const mcpsPath = document.getElementById("mcps-path");
  const mcpsAddBtn = document.getElementById("mcps-add-btn");
  const mcpsForm = document.getElementById("mcps-form");
  const mcpsFormTitle = document.getElementById("mcps-form-title");
  const mcpsFormName = document.getElementById("mcps-form-name");
  const mcpsFormEndpoint = document.getElementById("mcps-form-endpoint");
  const mcpsFormEnabled = document.getElementById("mcps-form-enabled");
  const mcpsFormApproval = document.getElementById("mcps-form-approval");
  const mcpsFormCancel = document.getElementById("mcps-form-cancel");
  const mcpsFormStatus = document.getElementById("mcps-form-status");
  const mcpsConfirm = document.getElementById("mcps-confirm");
  const mcpsConfirmText = document.getElementById("mcps-confirm-text");
  const mcpsConfirmOk = document.getElementById("mcps-confirm-ok");
  const mcpsConfirmCancel = document.getElementById("mcps-confirm-cancel");
  const mcpsStatus = document.getElementById("mcps-status");
  // `saved`: the list as the server last reported it; `draft`: the list
  // with the pane's edits, what Save sends. `editing`: the name of the row
  // an open form is for, `""` for a new one, `null` when the form is
  // closed. `path`: the configuration file, `null` when there is none to
  // write (a bundled binary), which makes the pane read-only.
  const mcpsState = { saved: [], draft: [], editing: null, path: null, pendingDelete: null };

  function mcpsDirty() {
    return JSON.stringify(mcpsState.draft) !== JSON.stringify(mcpsState.saved);
  }

  const ICON_EDIT = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4Z"/></svg>`;
  const ICON_DELETE = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4h6v2"/></svg>`;

  function renderMcps() {
    const writable = !!mcpsState.path;
    mcpsPath.textContent = mcpsState.path || "no configuration file — read-only";
    mcpsAddBtn.disabled = !writable;
    if (!mcpsState.draft.length) {
      mcpsTable.textContent = "No MCP servers are configured.";
      return;
    }
    const table = document.createElement("table");
    table.innerHTML = "<thead><tr><th>Name</th><th>Endpoint</th><th>Status</th><th>Approval</th><th></th></tr></thead>";
    const body = document.createElement("tbody");
    mcpsState.draft.forEach((mcp) => {
      const row = document.createElement("tr");
      [mcp.name, mcp.endpoint, mcp.enabled ? "Enabled" : "Disabled", mcp.approval_mode].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.appendChild(cell);
      });
      const action = document.createElement("td");
      const edit = document.createElement("button");
      edit.type = "button";
      edit.className = "mcps-action";
      edit.innerHTML = `${ICON_EDIT} Edit`;
      edit.disabled = !writable;
      edit.addEventListener("click", () => openMcpForm(mcp.name));
      const del = document.createElement("button");
      del.type = "button";
      del.className = "mcps-action";
      del.innerHTML = `${ICON_DELETE} Delete`;
      del.disabled = !writable;
      del.addEventListener("click", () => askDeleteMcp(mcp.name));
      action.append(edit, del);
      row.appendChild(action);
      body.appendChild(row);
    });
    table.appendChild(body);
    mcpsTable.replaceChildren(stackable(table));
  }

  // The form, for a new server (`name` empty) or the named one's values.
  function openMcpForm(name) {
    closeMcpConfirm();
    mcpsState.editing = name;
    const mcp = mcpsState.draft.find((m) => m.name === name);
    mcpsFormTitle.textContent = mcp ? `Edit ${mcp.name}` : "Add an MCP server";
    mcpsFormName.value = mcp ? mcp.name : "";
    // The name is the section header, and a renamed section is another
    // section: to rename, delete and add.
    mcpsFormName.disabled = !!mcp;
    mcpsFormEndpoint.value = mcp ? mcp.endpoint : "";
    mcpsFormEnabled.checked = mcp ? mcp.enabled : true;
    mcpsFormApproval.value = mcp ? mcp.approval_mode : "writes";
    mcpsFormStatus.textContent = "";
    mcpsForm.hidden = false;
    (mcp ? mcpsFormEndpoint : mcpsFormName).focus();
  }

  function closeMcpForm() {
    mcpsState.editing = null;
    mcpsForm.hidden = true;
  }

  // OK: into the draft, after the checks the server would make, so a
  // mistake is said here rather than at Save.
  mcpsForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const name = mcpsFormName.value.trim();
    const endpoint = mcpsFormEndpoint.value.trim();
    if (!name) {
      mcpsFormStatus.textContent = "A name is needed.";
      return;
    }
    if (/[\[\]=#;]/.test(name) || name === "orangu-server" || name === "web") {
      mcpsFormStatus.textContent = "The name is the [section] in the file: no [ ] = # ; and not orangu-server or web.";
      return;
    }
    if (!endpoint) {
      mcpsFormStatus.textContent = "An endpoint is needed.";
      return;
    }
    const entry = { name, endpoint, enabled: mcpsFormEnabled.checked, approval_mode: mcpsFormApproval.value };
    if (mcpsState.editing === "") {
      if (mcpsState.draft.some((m) => m.name === name)) {
        mcpsFormStatus.textContent = `There is already a server named ${name}.`;
        return;
      }
      mcpsState.draft.push(entry);
      mcpsState.draft.sort((a, b) => a.name.localeCompare(b.name));
    } else {
      const index = mcpsState.draft.findIndex((m) => m.name === mcpsState.editing);
      if (index >= 0) mcpsState.draft[index] = entry;
    }
    closeMcpForm();
    renderMcps();
    mcpsStatus.textContent = mcpsDirty() ? "Changed — Save writes it to the configuration file." : "";
  });
  mcpsFormCancel.addEventListener("click", closeMcpForm);
  mcpsAddBtn.addEventListener("click", () => openMcpForm(""));

  function askDeleteMcp(name) {
    closeMcpForm();
    mcpsState.pendingDelete = name;
    mcpsConfirmText.textContent = `Delete ${name} from the configuration?`;
    mcpsConfirm.hidden = false;
    mcpsConfirmOk.focus();
  }

  function closeMcpConfirm() {
    mcpsState.pendingDelete = null;
    mcpsConfirm.hidden = true;
  }

  mcpsConfirmOk.addEventListener("click", () => {
    mcpsState.draft = mcpsState.draft.filter((m) => m.name !== mcpsState.pendingDelete);
    closeMcpConfirm();
    renderMcps();
    mcpsStatus.textContent = mcpsDirty() ? "Changed — Save writes it to the configuration file." : "";
  });
  mcpsConfirmCancel.addEventListener("click", closeMcpConfirm);

  async function openMcps() {
    closeMcpForm();
    closeMcpConfirm();
    mcpsStatus.textContent = "";
    mcpsTable.textContent = "Loading…";
    const res = await fetch("/api/mcps", { cache: "no-store" });
    if (!res.ok) throw new Error(await res.text());
    const inventory = await res.json();
    mcpsState.saved = inventory.servers;
    mcpsState.draft = inventory.servers.map((m) => ({ ...m }));
    mcpsState.path = inventory.path;
    renderMcps();
  }

  // Save's share: the draft to the file. The answer is the file's own
  // list, read back, and where it went.
  async function saveMcps() {
    const res = await fetch("/api/mcps", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(mcpsState.draft),
    });
    if (!res.ok) throw new Error(await res.text());
    const inventory = await res.json();
    mcpsState.saved = inventory.servers;
    mcpsState.draft = inventory.servers.map((m) => ({ ...m }));
    renderMcps();
    return inventory;
  }

  // ------------------------------------------------------- workers --
  // Settings › Workers: the tree this server heads or serves in, read-only —
  // the `[workers]` section is the configuration file's.
  const workersRole = document.getElementById("workers-role");
  const workersSummary = document.getElementById("workers-summary");
  const workersPlan = document.getElementById("workers-plan");
  const workersList = document.getElementById("workers-list");
  const workersHardware = document.getElementById("workers-hardware");
  const workersChannel = document.getElementById("workers-channel");
  const workersGraph = document.getElementById("workers-graph");
  const workersPanel = document.getElementById("workers-panel");
  // The last console turn's routing and its time at each node, from its
  // `done` event; drawn over the topology until the next turn replaces it.
  let workersLastTurn = null;
  // What each node of a channel is doing, as the scan reports it; `other`
  // is the console's own word for a node serving a different model, which
  // is never claimed whatever its state.
  const workerStates = {
    idle: "Idle",
    leading: "Leading workers",
    serving: "Working for another node",
    worker_only: "Worker only (part of the model)",
    other: "Another model — not used",
  };
  document.getElementById("workers-refresh-btn").addEventListener("click", () => {
    openWorkers().catch((err) => { workersSummary.textContent = err.message; });
  });

  // Gives each cell its column's heading, so a narrow screen can show a
  // row as a card of labelled lines (app.css, `table.stackable`).
  function stackable(table) {
    const headings = [...table.querySelectorAll("thead th")].map((th) => th.textContent.trim());
    for (const row of table.querySelectorAll("tbody tr")) {
      [...row.children].forEach((cell, index) => {
        if (headings[index]) cell.dataset.label = headings[index];
      });
    }
    table.classList.add("stackable");
    return table;
  }

  function workersTable(headings, rows) {
    const table = document.createElement("table");
    const head = document.createElement("tr");
    for (const heading of headings) {
      const cell = document.createElement("th");
      cell.textContent = heading;
      head.appendChild(cell);
    }
    table.createTHead().appendChild(head);
    const body = table.createTBody();
    for (const values of rows) {
      const row = body.insertRow();
      for (const value of values) row.insertCell().textContent = value;
    }
    return stackable(table);
  }

  function layerSpan(layers) {
    return layers ? `${layers[0]}–${layers[1] - 1}` : "—";
  }

  // "layer 11" for a share of one, "layers 0–10" for more: a span from a
  // layer to itself reads as a typo.
  function layersLabel(layers) {
    if (layers && layers[1] - layers[0] === 1) return `layer ${layers[0]}`;
    return `layers ${layerSpan(layers)}`;
  }

  function renderWorkers(status) {
    workersPlan.replaceChildren();
    workersList.replaceChildren();
    workersHardware.replaceChildren();
    workersChannel.replaceChildren();
    workersGraph.replaceChildren();
    if (status.role === "none") {
      workersRole.textContent = "";
      workersSummary.textContent = "This server has no [workers] section; it runs every layer itself.";
      return;
    }
    const name = status.name ? `${status.name} (${status.node})` : status.node;
    workersRole.textContent = status.role === "worker" ? `worker ${name}` : `top ${name}`;
    const parts = [];
    if (status.model) parts.push(status.quant ? `${status.model} · ${status.quant}` : status.model);
    if (status.listen) parts.push(`listening on ${status.listen}`);
    if (status.shares) parts.push(`shares by ${status.shares}`);
    if (status.role === "worker") parts.push(`${layersLabel(status.layers)} for a parent`);
    if (status.lost && status.lost.length) parts.push(`lost: ${status.lost.join(", ")}`);
    workersSummary.textContent = parts.join(" — ");
    renderTopology(status);
    renderChannel(status);
    if (status.plan && status.plan.length) {
      workersPlan.appendChild(workersTable(
        ["Node", "Layers", "Count"],
        status.plan.map((e) => [e.node, layerSpan(e.layers), String(e.layers[1] - e.layers[0])]),
      ));
    } else {
      workersPlan.textContent = status.role === "worker"
        ? "The parent plans the tree."
        : "No plan — the model runs on this server alone.";
    }
    const standby = (status.standby || []).map((w) => [
      w.address,
      w.standing_in_for
        ? `Standby, standing in for ${w.standing_in_for}`
        : (w.connected ? "Standby, connected" : "Standby"),
      "—",
      "—",
    ]);
    if ((status.workers && status.workers.length) || standby.length) {
      workersList.appendChild(workersTable(
        ["Address", "Status", "Node id", "Nodes below"],
        (status.workers || []).map((w) => [
          w.address,
          w.connected ? "Connected" : "Unreachable",
          w.node || "—",
          w.subtree_nodes == null ? "—" : String(w.subtree_nodes),
        ]).concat(standby),
      ));
    } else {
      workersList.textContent = status.channel
        ? "No workers claimed: the node a request reaches divides the model over every free "
          + "node of its channel, whatever the model's size, and this node has claimed none."
        : "No workers.";
    }
    // Every node's processors and measured speed: this one, then each
    // worker's subtree.
    const setups = (status.setup ? [status.setup] : [])
      .concat(...(status.workers || []).map((w) => w.setups || []));
    const device = (d) => {
      const extra = [];
      if (d.cores) extra.push(`${d.cores} cores`);
      if (d.memory_bytes) extra.push(`${(d.memory_bytes / 2 ** 30).toFixed(0)} GiB`);
      return extra.length ? `${d.name} (${extra.join(", ")})` : d.name;
    };
    const rate = (r) => (r == null ? "—" : r.toFixed(2));
    if (setups.length) {
      workersHardware.appendChild(workersTable(
        ["Node", "Runs on", "Also has", "Decode GB/s", "Prompt GB/s"],
        setups.map((s) => [
          s.name,
          s.devices.filter((d) => d.in_use).map(device).join(", ") || "—",
          s.devices.filter((d) => !d.in_use).map(device).join(", ") || "—",
          rate(s.decode_gb_per_s),
          rate(s.prompt_gb_per_s),
        ]),
      ));
    }
  }

  // A console turn just finished: keep where it ran, and redraw the pane
  // when it is the one open, so the overlay follows the conversation.
  function noteWorkersTurn(route) {
    workersLastTurn = route;
    if (!workersPanel.hidden) {
      openWorkers().catch((err) => { workersSummary.textContent = err.message; });
    }
  }

  const SVG_NS = "http://www.w3.org/2000/svg";
  function svgEl(name, attrs, text) {
    const el = document.createElementNS(SVG_NS, name);
    for (const [key, value] of Object.entries(attrs || {})) el.setAttribute(key, String(value));
    if (text != null) el.textContent = text;
    return el;
  }

  // The nodes and links the status describes, before any of it is placed:
  // this node, the parent it works for, each worker it claimed with the
  // nodes below that worker, its standbys, and every other node the scan
  // found. A node is matched to its scan entry by name or by any of its
  // addresses, since a worker's link names it by the address it was dialled
  // on and the plan names it by its configured name.
  function topologyModel(status) {
    const found = status.found || [];
    const plan = status.plan || [];
    const claimed = new Set();
    const scanned = (name, address) => found.find((f) => (name && f.name === name)
      || (address && (f.address === address || (f.alternates || []).includes(address))));
    const layersOf = (name) => {
      const entry = plan.find((e) => e.node === name);
      return entry ? entry.layers : null;
    };
    const node = (name, address, state) => {
      const f = scanned(name, address);
      if (f) claimed.add(f);
      const label = name || (f && f.name) || address || "?";
      return {
        label,
        keys: [name, address].concat(f ? [f.name, f.address, ...(f.alternates || [])] : []).filter(Boolean),
        // A node of another model is never claimed, whatever it is busy
        // with, so that is the one fact its colour gives.
        state: f ? (f.same_model ? f.state : "other") : state,
        load: f ? f.load : null,
        layers: layersOf(label),
        api: f ? f.api : null,
        children: [],
      };
    };
    const ownName = status.name || status.node;
    const self = {
      label: ownName,
      keys: [status.name, status.node].filter(Boolean),
      state: status.role === "worker" ? "serving" : (status.leading ? "leading" : "idle"),
      load: status.load,
      layers: status.role === "worker" ? status.layers : layersOf(ownName),
      api: null,
      self: true,
      children: [],
    };
    const parent = status.parent
      ? { node: node(status.parent.name, null, "leading"), suspect: status.parent.suspect }
      : null;
    const branches = (status.workers || []).map((w) => {
      const n = node(w.name || (w.setups && w.setups[0] && w.setups[0].name), w.address, "serving");
      // A worker's own setup comes first; the rest are the nodes below it.
      n.children = (w.setups || []).slice(1).map((s) => node(s.name, null, "serving"));
      return { node: n, kind: w.connected ? "claimed" : "lost", link: w.link, tls: w.tls };
    }).concat((status.standby || []).map((w) => ({
      node: node(null, w.address, "idle"),
      kind: "standby",
      link: null,
      tls: null,
    })));
    const others = found.filter((f) => !claimed.has(f)).map((f) => node(f.name, f.address, f.state));
    return { self, parent, branches, others };
  }

  // Settings › Workers' graph: the channel as this node sees it, in plain
  // SVG drawn from the status, coloured by the theme's own variables.
  function renderTopology(status) {
    const model = topologyModel(status);
    if (!status.channel && !model.branches.length && !model.parent) return;
    const turn = workersLastTurn;
    const all = [model.self, ...(model.parent ? [model.parent.node] : [])]
      .concat(...model.branches.map((b) => [b.node, ...b.node.children]), model.others);
    // The last turn's time at each node, matched by any name the node goes
    // by; a time that matches no node drawn here still reaches the caption.
    const stageOf = new Map();
    const unplaced = [];
    for (const stage of (turn && turn.workers) || []) {
      const at = all.find((n) => n.keys.includes(stage.node));
      if (at) stageOf.set(at, (stageOf.get(at) || 0) + stage.ms);
      else unplaced.push(stage);
    }
    const routedTo = turn
      ? (turn.routed_to ? all.find((n) => n.api === turn.routed_to) : model.self)
      : null;

    const width = 720;
    const row = 86;
    const top = 40;
    const x = model.parent ? { parent: 80, self: 250, worker: 480, below: 650 }
      : { self: 90, worker: 370, below: 610 };
    const rows = model.branches.reduce((sum, b) => sum + Math.max(1, b.node.children.length), 0);
    const treeHeight = Math.max(1, rows) * row;
    const perLine = 6;
    const otherRows = Math.ceil(model.others.length / perLine);
    const othersTop = top + treeHeight + (otherRows ? 40 : 0);
    const height = othersTop + otherRows * row + 20;

    const svg = svgEl("svg", {
      viewBox: `0 0 ${width} ${height}`,
      class: "wk-graph",
      role: "img",
      "aria-label": "Topology of the workers channel",
    });
    const edges = svgEl("g");
    const nodes = svgEl("g");
    svg.append(edges, nodes);

    const fmt = (ms) => (ms >= 100 ? `${Math.round(ms)} ms` : `${ms.toFixed(1)} ms`);
    // A node's radius follows its load, so the busy ones stand out at a
    // glance; a node that reports none is drawn at the smallest size.
    const radius = (load) => 12 + 14 * Math.min(1, Math.max(0, load || 0));
    const place = (n, px, py) => {
      n.x = px;
      n.y = py;
      n.r = radius(n.load);
    };
    const drawNode = (n) => {
      const g = svgEl("g", { class: "wk-node-group" });
      const facts = [workerStates[n.state] || n.state];
      if (n.load != null) facts.push(`load ${Math.round(n.load * 100)}%`);
      if (n.layers) facts.push(layersLabel(n.layers));
      if (stageOf.has(n)) facts.push(`last turn ${fmt(stageOf.get(n))}`);
      if (n === routedTo) facts.push("the last console turn ran here");
      g.appendChild(svgEl("title", {}, `${n.label}${n.self ? " (this node)" : ""}\n${facts.join("\n")}`));
      if (n === routedTo) {
        g.appendChild(svgEl("circle", { cx: n.x, cy: n.y, r: n.r + 6, class: "wk-routed" }));
      }
      g.appendChild(svgEl("circle", {
        cx: n.x,
        cy: n.y,
        r: n.r,
        class: `wk-node wk-${n.state in workerStates ? n.state : "other"}${n.self ? " wk-self" : ""}`,
      }));
      g.appendChild(svgEl("text", { x: n.x, y: n.y + n.r + 15, class: "wk-name" }, n.label));
      const sub = [];
      if (n.layers) sub.push(layersLabel(n.layers));
      if (n.load != null) sub.push(`${Math.round(n.load * 100)}%`);
      if (sub.length) {
        g.appendChild(svgEl("text", { x: n.x, y: n.y + n.r + 29, class: "wk-sub" }, sub.join(" · ")));
      }
      if (stageOf.has(n)) {
        g.appendChild(svgEl("text", { x: n.x, y: n.y - n.r - 10, class: "wk-stage" }, fmt(stageOf.get(n))));
      }
      nodes.appendChild(g);
    };
    const drawEdge = (a, b, kind, lines, active) => {
      edges.appendChild(svgEl("line", {
        x1: a.x, y1: a.y, x2: b.x, y2: b.y,
        class: `wk-edge wk-edge-${kind}${active ? " wk-edge-active" : ""}`,
      }));
      // Nearer the far end than the middle, where edges fanning out of one
      // node have spread apart enough for two lines of text each. A plate
      // in the graph's background sits under the text, sized from its
      // length since the graph is not on the page yet to be measured.
      const lx = a.x + (b.x - a.x) * 0.6;
      const ly = a.y + (b.y - a.y) * 0.6;
      if (lines.length) {
        const w = Math.max(...lines.map((line) => line.length)) * 6 + 10;
        const h = lines.length * 13 + 4;
        edges.appendChild(svgEl("rect", {
          x: lx - w / 2,
          y: ly - 15 - (lines.length - 1) * 6,
          width: w,
          height: h,
          rx: 4,
          class: "wk-edge-plate",
        }));
      }
      lines.forEach((line, i) => {
        edges.appendChild(svgEl("text", {
          x: lx,
          y: ly - 5 + i * 13 - (lines.length - 1) * 6,
          class: "wk-edge-label",
        }, line));
      });
    };

    place(model.self, x.self, top + treeHeight / 2);
    if (model.parent) {
      place(model.parent.node, x.parent, top + treeHeight / 2);
      drawEdge(model.parent.node, model.self, model.parent.suspect ? "lost" : "claimed",
        [model.parent.suspect ? "parent, not answering" : "parent"], false);
    }
    let at = 0;
    for (const b of model.branches) {
      const span = Math.max(1, b.node.children.length);
      place(b.node, x.worker, top + (at + span / 2) * row);
      b.node.children.forEach((c, i) => place(c, x.below, top + (at + i + 0.5) * row));
      at += span;
      let lines;
      if (b.kind === "standby") lines = ["standby"];
      else if (b.kind === "lost") lines = ["unreachable"];
      else {
        const timing = b.link
          ? `${b.link.rtt_ms.toFixed(1)} ms · ${Math.round(b.link.mb_per_s)} MB/s`
          : "not timed";
        lines = [timing, b.tls ? "TLS" : "plain TCP"];
      }
      drawEdge(model.self, b.node, b.kind, lines, stageOf.has(b.node));
      for (const c of b.node.children) drawEdge(b.node, c, "below", [], stageOf.has(b.node));
    }
    if (model.others.length) {
      svg.appendChild(svgEl("text", { x: 12, y: othersTop - 16, class: "wk-band" }, "Elsewhere on the channel"));
      const step = width / perLine;
      model.others.forEach((n, i) => {
        place(n, step / 2 + (i % perLine) * step, othersTop + 34 + Math.floor(i / perLine) * row);
      });
    }
    for (const n of all) if (n.x != null) drawNode(n);
    workersGraph.appendChild(svg);

    const legend = document.createElement("div");
    legend.className = "wk-legend";
    for (const [state, text] of Object.entries(workerStates)) {
      const item = document.createElement("span");
      const swatch = document.createElement("i");
      swatch.className = `wk-swatch wk-${state}`;
      item.append(swatch, text);
      legend.appendChild(item);
    }
    const sizes = document.createElement("span");
    sizes.textContent = "Size: load · solid line: claimed link · dashed: unreachable · dotted: standby";
    legend.appendChild(sizes);
    workersGraph.appendChild(legend);

    const caption = document.createElement("p");
    caption.className = "mcps-note";
    if (!turn) {
      caption.textContent = "Send a console turn to see where it runs and its time at each node.";
    } else {
      const where = turn.routed_to
        ? (routedTo ? routedTo.label : turn.routed_to)
        : `${model.self.label} (this node)`;
      const times = (turn.workers || []).map((s) => {
        const at = all.find((n) => n.keys.includes(s.node));
        return `${at ? at.label : s.node} ${fmt(s.ms)}`;
      });
      caption.textContent = `Last console turn: ran on ${where}`
        + (times.length ? ` — ${times.join(", ")}` : " — no tree, the model ran on one node")
        + (unplaced.length ? ". Times for nodes not drawn here are listed but not placed." : ".");
    }
    workersGraph.appendChild(caption);
  }

  // The channel this node is on, how busy it is, and every other node the
  // last scan found: where requests go, and which nodes can be claimed.
  function renderChannel(status) {
    if (!status.channel) {
      workersChannel.textContent = "Not on a channel: set [workers].name to find other nodes.";
      return;
    }
    const load = (value) => (value == null ? "—" : `${Math.round(value * 100)}%`);
    const own = [`channel '${status.channel}'`, `load ${load(status.load)}`];
    own.push(status.holds_model ? "holds the model" : "does not hold the model alone");
    if (status.leading) own.push("leading workers");
    if (status.scanned_seconds_ago != null) own.push(`scanned ${status.scanned_seconds_ago} s ago`);
    const note = document.createElement("p");
    note.className = "mcps-note";
    note.textContent = own.join(" — ");
    workersChannel.appendChild(note);
    const found = status.found || [];
    if (!found.length) {
      workersChannel.appendChild(document.createTextNode("No other node found on the channel yet."));
      return;
    }
    workersChannel.appendChild(workersTable(
      ["Node", "Address", "State", "Load", "Model", "Probe"],
      found.map((f) => [
        f.name,
        f.alternates && f.alternates.length
          ? `${f.address} (also ${f.alternates.join(", ")})`
          : f.address,
        workerStates[f.state] || f.state,
        load(f.load),
        !f.same_model ? "Another model — not used" : (f.holds_model ? "Same, whole" : "Same"),
        f.probe_ms == null ? "—" : `${f.probe_ms.toFixed(1)} ms`,
      ]),
    ));
  }

  async function openWorkers() {
    workersSummary.textContent = "Loading…";
    const res = await fetch("/api/workers", { cache: "no-store" });
    if (!res.ok) throw new Error(await res.text());
    renderWorkers(await res.json());
  }

  // -------------------------------------------------------- notice --
  // One pop-up with one button, for the word after a Save that wrote the
  // configuration file.
  const noticeOverlay = document.getElementById("notice-overlay");
  const noticeTitle = document.getElementById("notice-title");
  const noticeText = document.getElementById("notice-text");
  const noticeOk = document.getElementById("notice-ok");

  function showNotice(title, text) {
    noticeTitle.textContent = title;
    noticeText.textContent = text;
    noticeOverlay.hidden = false;
    noticeOk.focus();
  }
  noticeOk.addEventListener("click", () => { noticeOverlay.hidden = true; });
  noticeOverlay.addEventListener("click", (event) => {
    if (event.target === noticeOverlay) noticeOverlay.hidden = true;
  });

  // ---------------------------------------------------------- image --
  // The picture settings: the defaults every chat turn on an image model
  // gets, which the server holds (`GET`/`POST /api/props`, the API's
  // `/props`) so a choice made here is what the next prompt draws — a
  // 256-pixel, 4-step preview, then the full picture. The estimate under
  // the controls is the server's own rate model applied to what is
  // selected, before anything is sent. Nothing here reaches the server
  // until the dialog's Save; Cancel drops the edits, and the pane's own
  // Reset only puts the form back to the configuration's values.
  const imageForm = document.getElementById("image-form");
  const imageNone = document.getElementById("image-none");
  const imageModelEl = document.getElementById("image-model");
  const imageSize = document.getElementById("image-size");
  const imageSizeCustom = document.getElementById("image-size-custom");
  const imageSteps = document.getElementById("image-steps");
  const imageStepsCustom = document.getElementById("image-steps-custom");
  const imageSeed = document.getElementById("image-seed");
  const imageCfg = document.getElementById("image-cfg");
  const imageCfgCustom = document.getElementById("image-cfg-custom");
  const imageNegative = document.getElementById("image-negative");
  const imageStrength = document.getElementById("image-strength");
  const imageStrengthValue = document.getElementById("image-strength-value");
  const imageFormat = document.getElementById("image-format");
  const imageEstimate = document.getElementById("image-estimate");
  const imageStatus = document.getElementById("image-status");
  const imageResetBtn = document.getElementById("image-reset-btn");
  const imageTab = settingsTabs.find((tab) => tab.dataset.pane === "image");
  // The last `/api/props` answer's `image` object, or `null` for a
  // language model.
  let imageProps = null;

  // A select with an "Other…" row: the value is one of the options, or
  // whatever the input beside it says once "Other…" is chosen.
  function selectWithCustom(select, custom, value) {
    const text = String(value);
    const option = Array.from(select.options).find((o) => o.value === text);
    if (option) {
      select.value = text;
      custom.hidden = true;
    } else {
      select.value = "custom";
      custom.hidden = false;
      custom.value = text;
    }
  }
  function customValue(select, custom) {
    return select.value === "custom" ? custom.value.trim() : select.value;
  }
  for (const [select, custom] of [
    [imageSize, imageSizeCustom],
    [imageSteps, imageStepsCustom],
    [imageCfg, imageCfgCustom],
  ]) {
    select.addEventListener("change", () => {
      custom.hidden = select.value !== "custom";
      if (!custom.hidden) custom.focus();
      renderImageEstimate();
    });
    custom.addEventListener("input", renderImageEstimate);
  }
  imageStrength.addEventListener("input", () => {
    imageStrengthValue.textContent = Number(imageStrength.value).toFixed(2);
  });

  function fillImageForm(d) {
    selectWithCustom(imageSize, imageSizeCustom, d.size);
    selectWithCustom(imageSteps, imageStepsCustom, d.steps);
    selectWithCustom(imageCfg, imageCfgCustom, d.cfg_scale);
    // A string, so a u64 seed is handed back exactly as the server gave it.
    imageSeed.value = d.seed == null ? "" : String(d.seed);
    imageNegative.value = d.negative_prompt.trim();
    imageStrength.value = d.strength;
    imageStrengthValue.textContent = Number(d.strength).toFixed(2);
    imageFormat.value = d.format || "png";
    renderImageEstimate();
  }

  // What the form says now, as `POST /api/props`' `image` object.
  function imageFormSettings() {
    const cfg = Number(customValue(imageCfg, imageCfgCustom));
    const seed = imageSeed.value.trim();
    return {
      size: customValue(imageSize, imageSizeCustom),
      steps: Number(customValue(imageSteps, imageStepsCustom)),
      cfg_scale: Number.isFinite(cfg) ? cfg : 1,
      negative_prompt: imageNegative.value.trim() || " ",
      strength: Number(imageStrength.value),
      // Empty is "draw a new one" — sent as null so it also clears a seed
      // set in the configuration. A string keeps a u64 exact in transit.
      seed: seed === "" ? null : seed,
      format: imageFormat.value,
    };
  }

  // The size a `width` x `height` picture comes back at on the served
  // model — past `/props`' `max_area` the same proportions inside it, on
  // the unit — as `Variant::capped_size` works it out.
  function imageCapped(width, height) {
    const unit = (imageProps && imageProps.size_unit) || 16;
    const ceiling = imageProps && imageProps.max_area;
    if (!ceiling || width * height <= ceiling) return [width, height];
    const scale = Math.sqrt(ceiling / (width * height));
    const side = (v) => Math.max(1, Math.floor((v * scale + 1e-6) / unit)) * unit;
    return [side(width), side(height)];
  }

  // The canvas it is drawn on: each side rounded up to the unit, or under
  // `min_area` that area at the same proportions — `generation_canvas`.
  function imageCanvas(width, height) {
    [width, height] = imageCapped(width, height);
    const unit = (imageProps && imageProps.size_unit) || 16;
    const floor = (imageProps && imageProps.min_area) || 0;
    const scale = width * height < floor ? Math.sqrt(floor / (width * height)) : 1;
    const side = (v) => Math.ceil((v * scale) / unit) * unit;
    return [side(width), side(height)];
  }

  // The server's rate model (see `/props`' `rate`) over the form's
  // settings: encode + steps × tokens × passes × (linear + attention
  // scaled to this size) + decode per pixel.
  function renderImageEstimate() {
    if (!imageProps) return;
    const rate = imageProps.rate;
    const settings = imageFormSettings();
    const match = /^(\d+)x(\d+)$/.exec(settings.size);
    if (!match || !Number.isFinite(settings.steps) || settings.steps < 1) {
      imageEstimate.textContent = "";
      return;
    }
    if (!rate) {
      imageEstimate.textContent = "No rate measured yet — the first picture teaches it.";
      return;
    }
    // Costed at the canvas the steps run over, as the server costs it.
    const [width, height] = imageCanvas(Number(match[1]), Number(match[2]));
    const tokens = Math.floor(width / 16) * Math.floor(height / 16);
    const passes = settings.cfg_scale > 1 ? 2 : 1;
    const attention = rate.attention_per_token_pass * tokens / Math.max(rate.attention_tokens, 1);
    const step = tokens * passes * (rate.linear_per_token_pass + attention);
    // `step_share`: the steps that run the transformer (the step cache
    // reuses the rest), 1 from a server without the field.
    const share = Number.isFinite(rate.step_share) ? rate.step_share : 1;
    const seconds = rate.encode + step * settings.steps * share + rate.decode_per_pixel * width * height;
    imageEstimate.textContent = `About ${formatCountdown(Math.round(seconds))} a picture at these settings on this server.`;
  }

  async function loadImageProps() {
    const res = await fetch("/api/props", { cache: "no-store" });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    imageProps = props.image;
    renderImageProps(props);
  }

  function renderImageProps(props) {
    const image = props.image;
    imageTab.classList.toggle("unavailable", !image);
    imageTab.title = image ? "" : "Not an image model";
    imageNone.hidden = !!image;
    imageForm.hidden = !image;
    if (!image) {
      imageModelEl.textContent = props.model || "";
      return;
    }
    // Every size is drawn (off the unit it is drawn rounded up and cropped
    // back), but past the model's largest area it would come back smaller
    // than it says: those presets are offered greyed, named with what the
    // model draws instead.
    for (const option of imageSize.options) {
      const match = /^(\d+)x(\d+)$/.exec(option.value);
      if (!match) continue;
      if (!option.dataset.label) option.dataset.label = option.textContent;
      const asked = [Number(match[1]), Number(match[2])];
      const [w, h] = imageCapped(asked[0], asked[1]);
      const capped = w !== asked[0] || h !== asked[1];
      option.disabled = capped;
      option.textContent = capped
        ? `${option.dataset.label} (this model draws at most ${w} × ${h})`
        : option.dataset.label;
    }
    imageSizeCustom.placeholder = "WIDTHxHEIGHT";
    const lora = image.lora;
    imageModelEl.textContent = lora
      ? `${props.model} · ${lora.path.split(/[\\/]/).pop()}${lora.steps ? ` (${lora.steps}-step)` : ""}`
      : `${props.model} · base model, no adapter`;
    fillImageForm(image.defaults);
  }

  // Whether the form differs from what the server holds — what Save has
  // to send. A language model has no form, and nothing to send.
  function imageFormDirty() {
    if (!imageProps) return false;
    const d = imageProps.defaults;
    const f = imageFormSettings();
    return (
      f.size !== d.size ||
      f.steps !== d.steps ||
      Math.abs(f.cfg_scale - d.cfg_scale) > 1e-6 ||
      f.negative_prompt.trim() !== d.negative_prompt.trim() ||
      Math.abs(f.strength - d.strength) > 1e-6 ||
      (f.seed == null ? "" : String(f.seed)) !== (d.seed == null ? "" : String(d.seed)) ||
      f.format !== (d.format || "png")
    );
  }

  async function postImageProps(settings) {
    imageStatus.textContent = "Saving…";
    const res = await fetch("/api/props", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: settings }),
    });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    imageProps = props.image;
    renderImageProps(props);
    const d = props.image.defaults;
    const eta = props.image.estimated_default_seconds;
    imageStatus.textContent = `Set: ${d.size}, ${d.steps} steps, guidance ${d.cfg_scale > 1 ? d.cfg_scale : "off"}${
      Number.isFinite(eta) ? ` — about ${formatCountdown(Math.round(eta))} a picture` : ""
    }.`;
  }

  // Enter in a field is Save, the same as the button in the column.
  imageForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings();
  });
  // Back to the configuration file's values — in the form only; Save is
  // what makes them the server's.
  imageResetBtn.addEventListener("click", () => {
    if (!imageProps) return;
    fillImageForm(imageProps.configured);
    imageStatus.textContent = "Reset to the configuration — Save to apply.";
  });

  // ---------------------------------------------------------- video --
  // The clip settings: the defaults every chat turn on a video model gets,
  // as `POST /api/props` takes them. Like the Image pane: a form filled
  // from the server's answer, an estimate from its rate model, Reset to the
  // configuration, and the dialog's Save.
  const videoForm = document.getElementById("video-form");
  const videoNone = document.getElementById("video-none");
  const videoModelEl = document.getElementById("video-model");
  const videoSize = document.getElementById("video-size");
  const videoSizeCustom = document.getElementById("video-size-custom");
  const videoSeconds = document.getElementById("video-seconds");
  const videoSecondsCustom = document.getElementById("video-seconds-custom");
  const videoFps = document.getElementById("video-fps");
  const videoAudio = document.getElementById("video-audio");
  const videoTwoStage = document.getElementById("video-two-stage");
  const videoQuality = document.getElementById("video-quality");
  const videoQualityCustom = document.getElementById("video-quality-custom");
  const videoEstimate = document.getElementById("video-estimate");
  const videoStatus = document.getElementById("video-status");
  const videoResetBtn = document.getElementById("video-reset-btn");
  const videoTab = settingsTabs.find((tab) => tab.dataset.pane === "video");
  // The last `/api/props` answer's `video` object, or `null` for any
  // other model.
  let videoProps = null;

  for (const [select, custom] of [
    [videoSize, videoSizeCustom],
    [videoSeconds, videoSecondsCustom],
    [videoQuality, videoQualityCustom],
  ]) {
    select.addEventListener("change", () => {
      custom.hidden = select.value !== "custom";
      if (!custom.hidden) custom.focus();
      renderVideoEstimate();
    });
    custom.addEventListener("input", renderVideoEstimate);
  }
  for (const el of [videoFps, videoAudio, videoTwoStage]) {
    el.addEventListener("change", renderVideoEstimate);
  }

  // The frame count the model draws: `8 k + 1`, nearest.
  function snapFrames(frames) {
    const k = Math.floor((Math.max(1, frames) - 1 + 4) / 8);
    return k * 8 + 1;
  }

  function fillVideoForm(d) {
    selectWithCustom(videoSize, videoSizeCustom, d.size);
    const seconds = Math.round(Number(d.seconds) * 10) / 10;
    selectWithCustom(videoSeconds, videoSecondsCustom, Number.isInteger(seconds) ? seconds : seconds.toFixed(1));
    videoFps.value = String(d.fps);
    if (videoFps.value !== String(d.fps)) {
      const option = document.createElement("option");
      option.value = String(d.fps);
      option.textContent = `${d.fps} fps`;
      videoFps.appendChild(option);
      videoFps.value = String(d.fps);
    }
    videoAudio.checked = !!d.audio;
    videoTwoStage.checked = !!d.two_stage;
    selectWithCustom(videoQuality, videoQualityCustom, d.quality);
    renderVideoEstimate();
  }

  // What the form says now, as `POST /api/props`' `video` object.
  function videoFormSettings() {
    return {
      size: customValue(videoSize, videoSizeCustom),
      seconds: Number(customValue(videoSeconds, videoSecondsCustom)),
      fps: Number(videoFps.value),
      audio: videoAudio.checked,
      two_stage: videoTwoStage.checked,
      quality: Number(customValue(videoQuality, videoQualityCustom)),
    };
  }

  // The server's rate model (see `/props`' `video.rate`) over the form:
  // encode, then each stage's steps at its tokens (a quarter of them in
  // stage 1 of two), then the decoders per pixel and per second of sound.
  function renderVideoEstimate() {
    if (!videoProps) return;
    const rate = videoProps.rate;
    const s = videoFormSettings();
    const match = /^(\d+)x(\d+)$/.exec(s.size);
    if (!match || !rate || !(s.seconds > 0) || !(s.fps > 0)) {
      videoEstimate.textContent = "";
      return;
    }
    const width = Number(match[1]);
    const height = Number(match[2]);
    const two = s.two_stage && !!videoProps.upscaler;
    const unit = two ? 64 : 32;
    if (width % unit !== 0 || height % unit !== 0) {
      videoEstimate.textContent = `Width and height must be multiples of ${unit}${two ? " for two stages" : ""}.`;
      return;
    }
    const frames = snapFrames(Math.round(s.seconds * s.fps));
    const latentFrames = (frames - 1) / 8 + 1;
    const scale = two ? 2 : 1;
    const t1 = latentFrames * (height / 32 / scale) * (width / 32 / scale);
    const step = (n) => rate.per_step + rate.per_token * n + rate.per_token_sq * n * n;
    let seconds = rate.encode + 8 * step(t1);
    if (two) seconds += 3 * step(t1 * 4);
    seconds += width * height * frames * (rate.decode_per_pixel + rate.other_per_pixel);
    if (s.audio && videoProps.audio_vae) seconds += rate.audio_per_second * frames / 24;
    videoEstimate.textContent =
      `${frames} frames (${(frames / s.fps).toFixed(1)} s). About ${formatCountdown(Math.round(seconds))} a clip at these settings on this server.`;
  }

  async function loadVideoProps() {
    const res = await fetch("/api/props", { cache: "no-store" });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    videoProps = props.video;
    renderVideoProps(props);
  }

  function renderVideoProps(props) {
    const video = props.video;
    videoTab.classList.toggle("unavailable", !video);
    videoTab.title = video ? "" : "Not a video model";
    videoNone.hidden = !!video;
    videoForm.hidden = !video;
    if (!video) {
      videoModelEl.textContent = props.model || "";
      return;
    }
    videoAudio.disabled = !video.audio_vae;
    videoTwoStage.disabled = !video.upscaler;
    const parts = [props.model];
    parts.push(video.audio_vae ? "with sound" : "silent (no audio VAE)");
    parts.push(video.upscaler ? "two stages" : "one stage (no upscaler)");
    videoModelEl.textContent = parts.join(" · ");
    fillVideoForm(video.defaults);
  }

  function videoFormDirty() {
    if (!videoProps) return false;
    const d = videoProps.defaults;
    const f = videoFormSettings();
    return (
      f.size !== d.size ||
      snapFrames(Math.round(f.seconds * f.fps)) !== d.frames ||
      f.fps !== d.fps ||
      f.audio !== d.audio ||
      f.two_stage !== d.two_stage ||
      f.quality !== d.quality
    );
  }

  async function postVideoProps(settings) {
    videoStatus.textContent = "Saving…";
    const res = await fetch("/api/props", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video: settings }),
    });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    videoProps = props.video;
    renderVideoProps(props);
    const d = props.video.defaults;
    const eta = props.video.estimated_default_seconds;
    videoStatus.textContent = `Set: ${d.size}, ${d.frames} frames at ${d.fps} fps${
      Number.isFinite(eta) ? ` — about ${formatCountdown(Math.round(eta))} a clip` : ""
    }.`;
  }

  videoForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings();
  });
  videoResetBtn.addEventListener("click", () => {
    if (!videoProps) return;
    fillVideoForm(videoProps.configured);
    videoStatus.textContent = "Reset to the configuration — Save to apply.";
  });

  // ---------------------------------------------------------- audio --
  // The speech settings: the defaults every chat turn on a speech model
  // gets, as `POST /api/props` takes them. Like the Video pane: a form
  // filled from the server's answer, Reset to the configuration, and the
  // dialog's Save.
  const audioForm = document.getElementById("audio-form");
  const audioNone = document.getElementById("audio-none");
  const audioModelEl = document.getElementById("audio-model");
  const audioVoice = document.getElementById("audio-voice");
  const audioVoiceDescription = document.getElementById("audio-voice-description");
  const audioLanguage = document.getElementById("audio-language");
  const audioFormat = document.getElementById("audio-format");
  const audioTemperature = document.getElementById("audio-temperature");
  const audioMaxSeconds = document.getElementById("audio-max-seconds");
  const audioTopK = document.getElementById("audio-top-k");
  const audioRepetitionPenalty = document.getElementById("audio-repetition-penalty");
  const audioSubtabs = [
    [document.getElementById("audio-general-tab"), document.getElementById("audio-general")],
    [document.getElementById("audio-advanced-tab"), document.getElementById("audio-advanced")],
  ];
  const audioStatus = document.getElementById("audio-status");
  const audioResetBtn = document.getElementById("audio-reset-btn");
  const audioTab = settingsTabs.find((tab) => tab.dataset.pane === "audio");
  // The last `/api/props` answer's `audio` object, or `null` for any other
  // model.
  let audioProps = null;

  function fillSelect(select, values, label) {
    select.replaceChildren();
    for (const value of values) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = label(value);
      select.appendChild(option);
    }
  }

  function capitalised(word) {
    return word ? `${word.charAt(0).toUpperCase()}${word.slice(1)}` : word;
  }

  function showAudioSubtab(selected) {
    for (const [tab, panel] of audioSubtabs) {
      const on = tab === selected;
      tab.setAttribute("aria-selected", String(on));
      panel.hidden = !on;
    }
  }
  for (const [tab] of audioSubtabs) {
    tab.addEventListener("click", () => showAudioSubtab(tab));
  }

  function renderAudioVoiceDescription() {
    const voice = (audioProps?.voices || []).find((v) => v.name === audioVoice.value);
    audioVoiceDescription.textContent = voice?.description || "";
  }
  audioVoice.addEventListener("change", renderAudioVoiceDescription);

  // The voice a default of `null` means: the first one loaded.
  function audioDefaultVoice(d) {
    return d.voice || audioProps?.voices?.[0]?.name || "";
  }

  function fillAudioForm(d) {
    audioVoice.value = audioDefaultVoice(d);
    audioLanguage.value = d.language || "auto";
    // The console keeps WAV or FLAC; a `pcm` default (the API's bare
    // samples) is kept as WAV.
    audioFormat.value = d.format === "flac" ? "flac" : "wav";
    audioTemperature.value = String(d.temperature);
    audioMaxSeconds.value = String(Math.round(Number(d.max_seconds)));
    audioTopK.value = String(d.top_k);
    audioRepetitionPenalty.value = String(d.repetition_penalty);
    renderAudioVoiceDescription();
  }

  // What the form says now, as `POST /api/props`' `audio` object.
  function audioFormSettings() {
    return {
      voice: audioVoice.value,
      language: audioLanguage.value,
      format: audioFormat.value,
      temperature: Number(audioTemperature.value),
      max_seconds: Number(audioMaxSeconds.value),
      top_k: Number(audioTopK.value),
      repetition_penalty: Number(audioRepetitionPenalty.value),
    };
  }

  async function loadAudioProps() {
    const res = await fetch("/api/props", { cache: "no-store" });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    audioProps = props.audio;
    renderAudioProps(props);
  }

  function renderAudioProps(props) {
    const audio = props.audio;
    const available = !!(audio || props.speech);
    audioTab.classList.toggle("unavailable", !available);
    audioTab.title = available ? "" : "No speech models";
    audioNone.hidden = available;
    fillVoiceForm(props);
    audioForm.hidden = !audio;
    if (!audio) {
      audioModelEl.textContent = props.model || "";
      return;
    }
    fillSelect(audioVoice, audio.voices.map((v) => v.name), (name) => name);
    fillSelect(audioLanguage, audio.languages, (lang) => (lang === "auto" ? "Auto — from the text" : capitalised(lang)));
    const voices = audio.voices.length;
    audioModelEl.textContent = [
      ...(props.speech_only ? [props.model] : []),
      `${voices} voice${voices === 1 ? "" : "s"}`,
      `${Math.round(audio.sample_rate / 1000)} kHz`,
    ].join(" · ");
    fillAudioForm(audio.defaults);
  }

  function audioFormDirty() {
    if (!audioProps) return false;
    const d = audioProps.defaults;
    const f = audioFormSettings();
    return (
      f.voice !== audioDefaultVoice(d) ||
      f.language !== d.language ||
      f.format !== (d.format === "flac" ? "flac" : "wav") ||
      f.temperature !== Number(d.temperature) ||
      f.max_seconds !== Math.round(Number(d.max_seconds)) ||
      f.top_k !== Number(d.top_k) ||
      f.repetition_penalty !== Number(d.repetition_penalty)
    );
  }

  async function postAudioProps(settings) {
    audioStatus.textContent = "Saving…";
    const res = await fetch("/api/props", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ audio: settings }),
    });
    if (!res.ok) throw new Error(await res.text());
    const props = await res.json();
    audioProps = props.audio;
    renderAudioProps(props);
    const d = props.audio.defaults;
    audioStatus.textContent = `Set: voice ${audioDefaultVoice(d)}, ${d.language}, ${d.format.toUpperCase()}.`;
  }

  audioForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings();
  });
  audioResetBtn.addEventListener("click", () => {
    if (!audioProps) return;
    fillAudioForm(audioProps.configured);
    audioStatus.textContent = "Reset to the configuration — Save to apply.";
  });

  // ------------------------------------------------------------ voice --
  // The microphone beside "+", and answers read aloud. What the reader
  // chose is kept in this browser.
  const micBtn = document.getElementById("mic-btn");
  const INPUT_PLACEHOLDER = input.placeholder;
  const AUDIO_PREFS_KEY = "orangu-audio";
  const SPEECH_RATE = 16000;
  // The server takes 25 MB, about 13 minutes.
  const LONGEST_RECORDING_MS = 600000;
  const voice = { mic: "idle", canSpeak: false, canChat: true, capture: null, heard: null, playback: null };

  function audioPrefs() {
    let saved = {};
    try {
      saved = JSON.parse(localStorage.getItem(AUDIO_PREFS_KEY)) || {};
    } catch {
      // Nothing usable saved.
    }
    return { output: "text", speech_language: "auto", reply_language: "same", auto_send: true, ...saved };
  }

  function answerLanguage() {
    const language = audioPrefs().reply_language;
    return language === "same" ? undefined : language;
  }

  const voiceForm = document.getElementById("voice-form");
  const voiceFields = {
    output: document.getElementById("voice-output"),
    speech_language: document.getElementById("voice-speech-language"),
    reply_language: document.getElementById("voice-reply-language"),
    auto_send: document.getElementById("voice-auto-send"),
  };

  function showVoice(props) {
    voice.canSpeak = !!props.tts && !props.speech_only && !props.image && !props.video;
    voice.canChat = !props.speech_only || !!props.audio;
    document.body.classList.toggle("can-speak", voice.canSpeak);
    micBtn.hidden = !props.speech;
    setMic(voice.mic);
  }

  function fillVoiceForm(props) {
    voiceForm.hidden = props.speech_only || !(props.speech || props.audio);
    if (voiceForm.hidden) return;
    const names = new Map(props.languages.map((l) => [l.code, l.name]));
    const byName = (a, b) => names.get(a).localeCompare(names.get(b));
    const heard = (props.speech?.languages || []).filter((code) => names.has(code)).sort(byName);
    fillSelect(voiceFields.speech_language, ["auto", ...heard], (code) => names.get(code) || (props.speech?.detects_language === false ? "Choose one — this model cannot detect it" : "Auto — from the sound"));
    fillSelect(voiceFields.reply_language, ["same", ...[...names.keys()].sort(byName)], (code) => names.get(code) || "Same — up to the model");
    document.getElementById("voice-output-field").hidden = !voice.canSpeak;
    document.getElementById("voice-speech-language-field").hidden = !props.speech;
    document.getElementById("voice-auto-send-field").hidden = !props.speech;
    const prefs = audioPrefs();
    voiceFields.output.value = prefs.output;
    voiceFields.speech_language.value = prefs.speech_language;
    voiceFields.reply_language.value = prefs.reply_language;
    voiceFields.auto_send.checked = prefs.auto_send;
  }

  function saveVoiceForm() {
    if (voiceForm.hidden) return;
    const prefs = {
      output: voiceFields.output.value || "text",
      speech_language: voiceFields.speech_language.value || "auto",
      reply_language: voiceFields.reply_language.value || "same",
      auto_send: voiceFields.auto_send.checked,
    };
    try {
      localStorage.setItem(AUDIO_PREFS_KEY, JSON.stringify(prefs));
    } catch {
      // A private window; the defaults stay.
    }
  }
  voiceForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings();
  });

  // Browsers hand out the microphone on https and localhost only.
  function micRefusal() {
    if (window.isSecureContext && navigator.mediaDevices?.getUserMedia) return null;
    return "The microphone needs https or localhost: browsers refuse it on a plain http address";
  }

  function setMic(mode, placeholder) {
    voice.mic = mode;
    const refusal = micRefusal();
    const label = {
      idle: refusal || "Speak a message",
      starting: "Waiting for the microphone",
      recording: "Stop recording",
      transcribing: "Transcribing",
    }[mode];
    micBtn.disabled = !!refusal || mode === "starting" || mode === "transcribing";
    micBtn.classList.toggle("recording", mode === "recording");
    micBtn.classList.toggle("transcribing", mode === "transcribing");
    micBtn.setAttribute("aria-label", label);
    micBtn.title = label;
    input.placeholder = placeholder || INPUT_PLACEHOLDER;
  }

  async function startRecording() {
    stopPlayback();
    setMic("starting");
    const capture = {
      stream: null, context: null, chunks: [], timer: null, abort: new AbortController(),
    };
    voice.capture = capture;
    try {
      capture.stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      });
      if (voice.capture !== capture) {
        releaseCapture(capture);
        return;
      }
      capture.context = new AudioContext();
      await capture.context.audioWorklet.addModule("/static/recorder.js");
      if (voice.capture !== capture) return;
      const recorder = new AudioWorkletNode(capture.context, "recorder");
      const listening = new Promise((resolve) => {
        recorder.port.onmessage = (event) => {
          capture.chunks.push(event.data);
          resolve();
        };
      });
      capture.context.createMediaStreamSource(capture.stream).connect(recorder);
      recorder.connect(capture.context.destination);
      await capture.context.resume();
      // The first words are lost if "Listening" shows before sound arrives.
      await Promise.race([listening, new Promise((resolve) => setTimeout(resolve, 5000))]);
    } catch (err) {
      releaseCapture(capture);
      if (voice.capture !== capture) return;
      voice.capture = null;
      setMic("idle");
      showNotice("Microphone", {
        NotAllowedError: "The browser did not allow the microphone.",
        NotFoundError: "No microphone was found.",
      }[err.name] || err.message);
      return;
    }
    if (voice.capture !== capture) return;
    const started = performance.now();
    const tick = () => {
      const elapsed = performance.now() - started;
      if (elapsed >= LONGEST_RECORDING_MS) finishRecording();
      else setMic("recording", `Listening, ${Math.floor(elapsed / 1000)} s`);
    };
    tick();
    capture.timer = setInterval(tick, 500);
  }

  function releaseCapture(capture) {
    clearInterval(capture.timer);
    capture.timer = null;
    for (const track of capture.stream?.getTracks() || []) track.stop();
    capture.stream = null;
    capture.context?.close();
    capture.context = null;
  }

  function cancelRecording() {
    const capture = voice.capture;
    voice.capture = null;
    if (capture) {
      capture.abort.abort();
      releaseCapture(capture);
    }
    setMic("idle");
  }

  function resetVoiceForSession(id) {
    if (state.sessionId === id) return;
    if (voice.capture) cancelRecording();
    voice.heard = null;
  }

  async function finishRecording() {
    const capture = voice.capture;
    if (voice.mic !== "recording" || !capture) return;
    const sampleRate = capture.context.sampleRate;
    releaseCapture(capture);
    // A muted microphone gives zeros, in which a model still finds words.
    if (!capture.chunks.some((chunk) => chunk.some((s) => Math.abs(s) > 1e-4))) {
      voice.capture = null;
      setMic("idle", "The microphone gave no sound");
      return;
    }
    setMic("transcribing", "Transcribing…");
    let note;
    try {
      const sound = resample(capture.chunks, sampleRate, SPEECH_RATE);
      if (!spoken(sound)) {
        note = "No speech was heard";
        return;
      }
      const prefs = audioPrefs();
      const form = new FormData();
      form.append("file", wavBlob(sound, SPEECH_RATE), "speech.wav");
      form.append("response_format", "json");
      if (prefs.speech_language !== "auto") form.append("language", prefs.speech_language);
      const res = await fetch("/api/transcriptions", {
        method: "POST", body: form, signal: capture.abort.signal,
      });
      if (!res.ok) throw new Error(await apiError(res));
      const { text, language } = await res.json();
      if (voice.capture !== capture) return;
      if (text) takeTranscript(text.trim(), language, prefs.auto_send);
      else note = "No speech was heard";
    } catch (err) {
      if (voice.capture === capture) showNotice("Could not transcribe", err.message);
    } finally {
      if (voice.capture === capture) {
        voice.capture = null;
        setMic("idle", note);
      }
    }
  }

  function takeTranscript(text, language, send) {
    const typed = input.value.trimEnd();
    input.value = typed ? `${typed} ${text}` : text;
    voice.heard = { text, language };
    if (send && voice.canChat && !state.busy) composer.requestSubmit();
    else input.focus();
  }

  // The language the message was spoken in, when it holds the transcript.
  function takeHeard(message) {
    if (!voice.heard || !message.includes(voice.heard.text)) return undefined;
    const { language } = voice.heard;
    voice.heard = null;
    return language || undefined;
  }

  async function apiError(res) {
    const body = await res.text();
    try {
      return JSON.parse(body).error.message;
    } catch {
      return body || `failed (${res.status})`;
    }
  }

  // `chunks` joined at `to` Hz: a Hann-windowed sinc whose cutoff is the
  // lower of the two rates' limits, so nothing folds back as noise.
  function resample(chunks, from, to) {
    const sound = new Float32Array(chunks.reduce((n, chunk) => n + chunk.length, 0));
    let at = 0;
    for (const chunk of chunks) {
      sound.set(chunk, at);
      at += chunk.length;
    }
    if (from === to) return sound;
    const cutoff = Math.min(1, to / from);
    const reach = 16 / cutoff;
    const out = new Float32Array(Math.floor((sound.length * to) / from));
    for (let i = 0; i < out.length; i++) {
      const center = (i * from) / to;
      const last = Math.min(sound.length - 1, Math.floor(center + reach));
      let sum = 0;
      let total = 0;
      for (let j = Math.max(0, Math.ceil(center - reach)); j <= last; j++) {
        const x = (j - center) * cutoff * Math.PI;
        const weight = (x === 0 ? 1 : Math.sin(x) / x) * (0.5 + 0.5 * Math.cos((Math.PI * (j - center)) / reach));
        sum += sound[j] * weight;
        total += weight;
      }
      out[i] = total ? sum / total : 0;
    }
    return out;
  }

  // Whether anything stands out from the room, a soft voice included: a
  // model finds words in a recording of nothing but noise.
  function spoken(sound) {
    const size = SPEECH_RATE / 50;
    const levels = [];
    for (let at = 0; at + size <= sound.length; at += size) {
      levels.push(Math.sqrt(sound.subarray(at, at + size).reduce((sum, s) => sum + s * s, 0) / size));
    }
    const floor = [...levels].sort((a, b) => a - b)[Math.floor(levels.length / 10)];
    const threshold = Math.min(Math.max(floor * 3, 0.0015), 0.03);
    return levels.filter((level, i) => i > 0 && level > threshold && levels[i - 1] > threshold).length >= 8;
  }

  // 16-bit mono WAV.
  function wavBlob(sound, rate) {
    const view = new DataView(new ArrayBuffer(44 + sound.length * 2));
    const ascii = (at, text) => [...text].forEach((c, i) => view.setUint8(at + i, c.charCodeAt(0)));
    ascii(0, "RIFF");
    view.setUint32(4, 36 + sound.length * 2, true);
    ascii(8, "WAVEfmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    ascii(36, "data");
    view.setUint32(40, sound.length * 2, true);
    sound.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 32767, true));
    return new Blob([view], { type: "audio/wav" });
  }

  micBtn.addEventListener("click", () => {
    if (voice.mic === "recording") finishRecording();
    else if (voice.mic === "idle") startRecording();
  });

  function createSpeakButton(assistantEl, content) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "speak-btn";
    button.addEventListener("click", () => {
      if (voice.playback?.el === assistantEl) stopPlayback();
      else playAnswer(assistantEl, content ?? "");
    });
    setSpeakButton(button, false);
    return button;
  }

  function setSpeakButton(button, active, preparing = false) {
    if (!button) return;
    const label = active ? "Stop" : "Play answer";
    button.innerHTML = active && !preparing ? STOP_ICON : SPEAK_ICON;
    button.classList.toggle("preparing", preparing);
    button.setAttribute("aria-label", label);
    button.title = preparing ? "Preparing speech — click to stop" : label;
  }

  // Reads an answer aloud; the clip is made once and kept for the next time.
  async function playAnswer(el, content) {
    stopPlayback();
    const playback = { el, controller: new AbortController(), audio: null };
    voice.playback = playback;
    const button = el.querySelector(".speak-btn");
    setSpeakButton(button, true, true);
    el.querySelector(".speech-note")?.remove();
    try {
      if (!el.clip) {
        const res = await fetch("/api/speech", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content, ...el.speech }),
          signal: playback.controller.signal,
        });
        if (!res.ok) throw new Error(`Not spoken: ${await apiError(res)}.`);
        el.cutShort = res.headers.get("x-orangu-finished") === "false";
        el.clip = await res.blob();
      }
      if (voice.playback !== playback) return;
      playback.audio = new Audio(URL.createObjectURL(el.clip));
      playback.audio.addEventListener("ended", () => {
        if (voice.playback === playback) stopPlayback();
      });
      setSpeakButton(button, true);
      if (el.cutShort) {
        addSpeechNote(el, "The speech stopped at its length limit (Settings > Audio); the rest is not read aloud.");
      }
      await playback.audio.play();
    } catch (err) {
      if (voice.playback !== playback) return;
      stopPlayback();
      addSpeechNote(el, err.name === "NotAllowedError" ? "The browser blocked playback; press Play." : err.message);
    }
  }

  function addSpeechNote(el, text) {
    const note = document.createElement("p");
    note.className = "speech-note";
    note.textContent = text;
    el.querySelector(".speech-note")?.remove();
    el.appendChild(note);
  }

  function stopPlayback() {
    const playback = voice.playback;
    if (!playback) return;
    voice.playback = null;
    playback.controller.abort();
    if (playback.audio) {
      playback.audio.pause();
      URL.revokeObjectURL(playback.audio.src);
    }
    setSpeakButton(playback.el.querySelector(".speak-btn"), false);
  }

  // ------------------------monitor -----------------------------------
  // live CPU / GPU / NPU inventory. Polled from /api/monitor
  // only while the pane is shown same pattern as the model manager's
  // MODELS_POLL_MS loop. A refresh is one blocking probe server-side
  // (~250 ms CPU sampling window), so 2 s keeps the bars live without
  // stacking requests.
  const MONITOR_POLL_MS = 2000;
  const monitorBody = document.getElementById("monitor-body");
  const monitorUpdated = document.getElementById("monitor-updated");
  const monitorReloadBtn = document.getElementById("monitor-reload-btn");
  const monitorState = { open: false, timer: null, busy: false };

  function monitorBar(pct) {
    const wrap = document.createElement("div");
    wrap.className = "monitor-bar";
    const fill = document.createElement("span");
    const clamped = Math.max(0, Math.min(100, Number(pct) || 0));
    fill.style.width = `${clamped.toFixed(1)}%`;
    // Traffic-light fill: calm green, amber past 70, red past 90.
    fill.classList.add(clamped >= 90 ? "crit" : clamped >= 70 ? "warn" : "ok");
    wrap.appendChild(fill);
    return wrap;
  }

  function monitorRow(label, value) {
    const row = document.createElement("div");
    row.className = "monitor-row";
    const key = document.createElement("span");
    key.className = "monitor-key";
    key.textContent = label;
    const val = document.createElement("span");
    val.className = "monitor-value";
    val.textContent = value;
    row.append(key, val);
    return row;
  }

  function monitorSection(title) {
    const h = document.createElement("h3");
    h.className = "monitor-section";
    h.textContent = title;
    monitorBody.appendChild(h);
  }

  function renderMonitor(view) {
    monitorBody.innerHTML = "";
    // Server first: what is serving, and whether it has room.
    monitorSection("Server");
    monitorBody.append(
      monitorRow("Model", view.server.model || "—"),
      monitorRow("Backend", `${view.server.architecture || "—"} · ${view.server.backend || "—"} · ${view.server.role || "—"}`),
      monitorRow("Slots", `${view.server.slots_busy}/${view.server.slots_total} busy · ${view.server.queued} queued`),
    );
    // CPU: identity row, then the live rate, then per-core bars.
    monitorSection("CPU");
    const cores = view.cpu.physical_cores != null
      ? `${view.cpu.physical_cores} physical / ${view.cpu.logical_cores} logical`
      : `${view.cpu.logical_cores} logical`;
    monitorBody.append(
      monitorRow("Model", view.cpu.brand || "—"),
      monitorRow("Cores", `${cores}${view.cpu.governor ? ` · ${view.cpu.governor}` : ""}`),
      monitorRow("Usage", `${view.cpu.usage_pct.toFixed(1)}%`),
    );
    monitorBody.appendChild(monitorBar(view.cpu.usage_pct));
    if (view.cpu.per_core_pct && view.cpu.per_core_pct.length > 1) {
      const grid = document.createElement("div");
      grid.className = "monitor-cores";
      view.cpu.per_core_pct.forEach((pct, i) => {
        const cell = document.createElement("div");
        cell.className = "monitor-core";
        cell.title = `C${i + 1}: ${pct.toFixed(1)}%`;
        const bar = monitorBar(pct);
        bar.classList.add("monitor-core-bar");
        const label = document.createElement("span");
        label.className = "monitor-core-label";
        label.textContent = `C${i + 1} ${pct.toFixed(0)}%`;
        cell.append(bar, label);
        grid.appendChild(cell);
      });
      monitorBody.appendChild(grid);
    }
    // Memory: host totals plus this process's own RSS.
    monitorSection("Memory");
    const used = view.memory.total_bytes - view.memory.available_bytes;
    const usedPct = view.memory.total_bytes ? (100 * used) / view.memory.total_bytes : 0;
    monitorBody.append(
      monitorRow("RAM", `${formatBytes(used)} / ${formatBytes(view.memory.total_bytes)} (${usedPct.toFixed(1)}%)`),
    );
    monitorBody.appendChild(monitorBar(usedPct));
    monitorBody.append(
      monitorRow("Server RSS", view.memory.process_bytes != null ? formatBytes(view.memory.process_bytes) : "—"),
      monitorRow("Swap", `${formatBytes(view.memory.swap_used_bytes)} / ${formatBytes(view.memory.swap_total_bytes)}`),
    );
    // GPUs: one block per device `used` is present on NVIDIA only.
    monitorSection("GPU");
    if (!view.gpus.length) {
      monitorBody.appendChild(monitorRow("Devices", "none detected"));
    }
    for (const gpu of view.gpus) {
      const title = gpu.vendor ? `${gpu.vendor} ${gpu.name}` : gpu.name;
      monitorBody.appendChild(monitorRow("Device", `${title} (${gpu.memory_kind})`));
      if (gpu.total_bytes != null) {
        const gpuUsed = gpu.used_bytes || 0;
        const gpuPct = gpu.total_bytes ? (100 * gpuUsed) / gpu.total_bytes : 0;
        monitorBody.appendChild(monitorRow("VRAM", `${formatBytes(gpuUsed)} / ${formatBytes(gpu.total_bytes)}`));
        monitorBody.appendChild(monitorBar(gpuPct));
      }
      if (gpu.driver) monitorBody.appendChild(monitorRow("Driver", gpu.driver));
    }
    // NPU: at most one device see hardware::format_report.
    monitorSection("NPU");
    if (view.npu) {
      monitorBody.append(
        monitorRow("Device", `${view.npu.vendor} ${view.npu.target}`),
        monitorRow("Cores", String(view.npu.cores)),
        monitorRow("Stack", view.npu.stack === "rknpu" ? "matmul offload (backend = npu)" : "precompiled graphs (not GGUF models)"),
      );
      if (view.npu.driver) monitorBody.appendChild(monitorRow("Driver", view.npu.driver));
    } else {
      monitorBody.appendChild(monitorRow("Device", "none detected"));
    }
    // Power + thermals, warmest first as the probe reports them.
    monitorSection("Power");
    monitorBody.appendChild(monitorRow(
      "Source",
      view.power.source + (view.power.battery_pct != null ? ` · ${view.power.battery_pct}%` : ""),
    ));
    for (const t of view.power.thermals) {
      monitorBody.appendChild(monitorRow(
        t.label,
        t.critical_celsius != null
          ? `${t.celsius.toFixed(1)} °C (crit ${t.critical_celsius.toFixed(0)} °C)`
          : `${t.celsius.toFixed(1)} °C`,
      ));
    }
    // OS last: framing, not live state.
    monitorSection("OS");
    monitorBody.append(
      monitorRow("System", view.os.name + (view.os.version ? ` ${view.os.version}` : "")),
      monitorRow("Uptime", formatCountdown(view.os.uptime_seconds)),
    );
    if (view.os.load_one != null) {
      monitorBody.appendChild(monitorRow(
        "Load",
        `${view.os.load_one.toFixed(2)} / ${view.os.load_five.toFixed(2)} / ${view.os.load_fifteen.toFixed(2)}`,
      ));
    }
    // Group each section heading with its rows into a card. The render
    // above stays flat (one append per row), this pass wraps them, so the
    // section order never has to be repeated in two places.
    let card = null;
    for (const node of Array.from(monitorBody.childNodes)) {
      if (node.classList && node.classList.contains("monitor-section")) {
        card = document.createElement("div");
        card.className = "monitor-card";
        card.appendChild(node);
        monitorBody.appendChild(card);
      } else if (card) {
        card.appendChild(node);
      }
    }
    const now = new Date();
    monitorUpdated.textContent = `updated ${now.toLocaleTimeString()}`;
  }

  async function refreshMonitor() {
    if (monitorState.busy) return;
    monitorState.busy = true;
    try {
      const res = await fetch("/api/monitor", { cache: "no-store" });
      if (!res.ok) throw new Error(await res.text());
      renderMonitor(await res.json());
    } catch (err) {
      monitorBody.textContent = String(err && err.message ? err.message : err);
    } finally {
      monitorState.busy = false;
    }
  }

  function openMonitor() {
    monitorState.open = true;
    monitorBody.textContent = "Loading…";
    refreshMonitor().catch((err) => console.error(err));
    monitorState.timer = setInterval(() => {
      if (monitorState.open) refreshMonitor().catch((err) => console.error(err));
    }, MONITOR_POLL_MS);
  }

  function closeMonitor() {
    monitorState.open = false;
    if (monitorState.timer) {
      clearInterval(monitorState.timer);
      monitorState.timer = null;
    }
  }

  monitorReloadBtn.addEventListener("click", () => {
    refreshMonitor().catch((err) => console.error(err));
  });

  // ------------------------------------------------------- settings --
  let settingsPane = null;

  // `keepForm`: switch to the pane without refilling its form from the
  // server — for showing a refused Save beside the value that was refused.
  function showSettingsPane(name, keepForm = false) {
    if (settingsPane === "models" && name !== "models") closeModels();
    if (settingsPane === "monitor" && name !== "monitor") closeMonitor();
    settingsPane = name;
    for (const tab of settingsTabs) {
      tab.setAttribute("aria-pressed", tab.dataset.pane === name ? "true" : "false");
    }
    for (const [key, pane] of Object.entries(settingsPanes)) {
      pane.hidden = key !== name;
    }
    if (name === "models") openModels();
    if (name === "monitor") openMonitor();
    if (name === "chat" && !keepForm) showChatPane();
    // A draft with edits survives a look at another pane; a clean one is
    // re-read, in case the file changed.
    if (name === "mcps" && !keepForm && !mcpsDirty()) {
      openMcps().catch((err) => { mcpsTable.textContent = err.message; });
    }
    if (name === "image" && !keepForm) {
      imageStatus.textContent = "";
      loadImageProps().catch((err) => { imageStatus.textContent = err.message; });
    }
    if (name === "video" && !keepForm) {
      videoStatus.textContent = "";
      loadVideoProps().catch((err) => { videoStatus.textContent = err.message; });
    }
    if (name === "audio" && !keepForm) {
      audioStatus.textContent = "";
      loadAudioProps().catch((err) => { audioStatus.textContent = err.message; });
    }
    if (name === "workers") {
      openWorkers().catch((err) => { workersSummary.textContent = err.message; });
    }
    try {
      localStorage.setItem("orangu-settings-pane", name);
    } catch {
      // A private window; the pane just isn't remembered.
    }
  }

  // `pane`: the one to show first, else the one shown last.
  function openSettings(pane = null) {
    settingsOverlay.hidden = false;
    settingsBtn.setAttribute("aria-expanded", "true");
    if (!pane) {
      try {
        pane = localStorage.getItem("orangu-settings-pane");
      } catch {
        // As above.
      }
    }
    if (!settingsPanes[pane]) pane = "models";
    if (document.body.hasAttribute("data-limited") && pane !== "audio") pane = "chat";
    showSettingsPane(pane);
    // The Image tab is greyed on a language model; that is learnt from
    // `/api/props`, asked once the dialog is open so the other panes never
    // wait on it.
    loadImageProps().catch((err) => console.error(err));
    loadVideoProps().catch((err) => console.error(err));
    loadAudioProps().catch((err) => console.error(err));
  }

  function closeSettings() {
    if (settingsPane === "models") closeModels();
    if (settingsPane === "monitor") closeMonitor();
    // Whatever the MCP pane still held is dropped: Save has written it by
    // now, and Cancel means not to.
    closeMcpForm();
    closeMcpConfirm();
    mcpsState.draft = mcpsState.saved.map((m) => ({ ...m }));
    settingsPane = null;
    settingsOverlay.hidden = true;
    settingsBtn.setAttribute("aria-expanded", "false");
  }

  // Save: every pane's pending edits go to the server, then the dialog
  // closes — the chat's settings, the picture, clip and speech forms when
  // they differ from what the server holds, and the MCP list; the model
  // manager acts as it goes. A refused value keeps the dialog open with
  // the reason under the form.
  async function saveSettings() {
    const limited = document.body.hasAttribute("data-limited");
    if (chatFormDirty()) {
      try {
        await saveChatSettings(chatSettingsFromForm());
      } catch (err) {
        showSettingsPane("chat", true);
        chatStatus.textContent = err.message;
        return;
      }
    }
    if (!limited && imageFormDirty()) {
      try {
        await postImageProps(imageFormSettings());
      } catch (err) {
        showSettingsPane("image", true);
        imageStatus.textContent = err.message;
        return;
      }
    }
    if (!limited && videoFormDirty()) {
      try {
        await postVideoProps(videoFormSettings());
      } catch (err) {
        showSettingsPane("video", true);
        videoStatus.textContent = err.message;
        return;
      }
    }
    if (!limited && audioFormDirty()) {
      try {
        await postAudioProps(audioFormSettings());
      } catch (err) {
        showSettingsPane("audio", true);
        audioStatus.textContent = err.message;
        return;
      }
    }
    saveVoiceForm();
    let written = null;
    if (!limited && mcpsDirty()) {
      try {
        written = await saveMcps();
      } catch (err) {
        showSettingsPane("mcps", true);
        mcpsStatus.textContent = err.message;
        return;
      }
    }
    closeSettings();
    if (written) {
      showNotice(
        "MCP servers saved",
        `Written to ${written.path}. orangu-server reads its MCP servers when it starts, so restart it for the change to apply.`,
      );
    }
  }

  // Cancel (and the corner's ×, and Escape): the edits are dropped — the
  // form is refilled from the server the next time the pane opens.
  function cancelSettings() {
    closeSettings();
  }

  settingsBtn.addEventListener("click", () => {
    if (settingsOverlay.hidden) {
      openSettings();
    } else {
      cancelSettings();
    }
  });
  settingsCloseBtn.addEventListener("click", cancelSettings);
  settingsSaveBtn.addEventListener("click", () => {
    saveSettings().catch((err) => console.error(err));
  });
  settingsCancelBtn.addEventListener("click", cancelSettings);
  for (const tab of settingsTabs) {
    tab.addEventListener("click", () => {
      if (tab.classList.contains("unavailable")) return;
      showSettingsPane(tab.dataset.pane);
    });
  }
  // Clicking the backdrop closes; clicking inside the dialog does not.
  // Escape closes the model manager's metadata viewer first, if it's open,
  // so one key doesn't throw away two levels at once.
  settingsOverlay.addEventListener("click", (event) => {
    if (event.target === settingsOverlay) cancelSettings();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || settingsOverlay.hidden) return;
    if (settingsPane === "models" && !modelsMetadataEl.hidden) {
      modelsMetadataEl.hidden = true;
      modelsState.metadata.model = null;
    } else {
      cancelSettings();
    }
  });

  // --------------------------------------------------------- context gauge

  // How much of the model's context the chat fills: the last answer's
  // prompt and output against the context one request gets. Hidden until
  // an answer has been counted.
  const contextGauge = document.getElementById("context-gauge");
  const CONTEXT_WARN = 0.8;
  let contextLimit = null;
  let gaugeStats = null;

  function showContextGauge(stats) {
    gaugeStats = stats;
    composer.classList.toggle("has-gauge", Boolean(stats));
    if (!stats) {
      contextGauge.hidden = true;
      return;
    }
    const used = stats.prompt_tokens + stats.output_tokens;
    contextGauge.textContent = contextLimit
      ? `ctx ${shortCount(used)}/${shortCount(contextLimit)}`
      : `ctx ${shortCount(used)}`;
    const high = contextLimit && used / contextLimit >= CONTEXT_WARN;
    contextGauge.classList.toggle("high", Boolean(high));
    contextGauge.title = high
      ? "This chat fills most of the model's context; start a new chat before it runs out"
      : "How much of the model's context this chat fills";
    contextGauge.hidden = false;
  }

  // ------------------------------------------------------- chat settings

  // This chat's own system prompt and sampling settings (web/sessions.rs,
  // `ChatSettings`), the Settings dialog's Chat pane. An empty field is
  // unset: the server's default, shown as the placeholder, applies.
  const chatTab = settingsTabs.find((tab) => tab.dataset.pane === "chat");
  const chatSettingsForm = document.getElementById("chat-settings-form");
  const chatPreset = document.getElementById("chat-preset");
  const chatPresetSave = document.getElementById("chat-preset-save");
  const chatPresetDelete = document.getElementById("chat-preset-delete");
  const chatStatus = document.getElementById("chat-settings-status");
  const chatModelField = document.getElementById("chat-model-field");
  const chatFields = {
    model: document.getElementById("chat-model"),
    system_prompt: document.getElementById("chat-system-prompt"),
    temperature: document.getElementById("chat-temperature"),
    top_p: document.getElementById("chat-top-p"),
    min_p: document.getElementById("chat-min-p"),
    max_tokens: document.getElementById("chat-max-tokens"),
  };
  const NUMBER_FIELDS = ["temperature", "top_p", "min_p", "max_tokens"];
  const BUILT_IN_PRESETS = {
    Precise: { temperature: 0.2, top_p: 0.9, min_p: 0.05 },
    Creative: { temperature: 1.1, top_p: 0.98, min_p: 0.02 },
  };
  const PRESETS_KEY = "orangu-chat-presets";
  let chatSettings = {};

  function userPresets() {
    try {
      return JSON.parse(localStorage.getItem(PRESETS_KEY) || "{}") || {};
    } catch {
      return {};
    }
  }

  function storeUserPresets(presets) {
    try {
      localStorage.setItem(PRESETS_KEY, JSON.stringify(presets));
    } catch {
      // Storage unavailable: the preset lasts until the page is closed.
    }
  }

  function allPresets() {
    return { ...BUILT_IN_PRESETS, ...userPresets() };
  }

  function renderPresets(selected = "") {
    chatPreset.innerHTML = "";
    const none = document.createElement("option");
    none.value = "";
    none.textContent = "—";
    chatPreset.appendChild(none);
    for (const name of Object.keys(allPresets())) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      chatPreset.appendChild(option);
    }
    chatPreset.value = selected;
    chatPresetDelete.disabled = !(selected in userPresets());
  }

  async function loadChatDefaults() {
    try {
      const res = await fetch("/api/props");
      if (!res.ok) return;
      const props = await res.json();
      showVoice(props);
      contextLimit = props.context || null;
      showContextGauge(gaugeStats);
      virtualModels = props.virtual_models || [];
      renderChatModels(chatFields.model.value || chatSettings.model);
      const defaults = props.chat || {};
      for (const name of NUMBER_FIELDS) {
        if (defaults[name] !== undefined) chatFields[name].placeholder = String(defaults[name]);
      }
      if (defaults.max_tokens) chatFields.max_tokens.max = String(defaults.max_tokens);
    } catch {
      // The placeholders stay empty; the server still applies its defaults.
    }
  }

  // The models a chat can be answered by: the served one, and the virtual
  // ones on it. `chosen` is kept in the list when it is no longer served, so
  // the form says what the chat holds.
  let virtualModels = [];
  function renderChatModels(chosen = "") {
    const option = (value, text) => {
      const element = document.createElement("option");
      element.value = value;
      element.textContent = text;
      return element;
    };
    const options = [option("", "This server's model")];
    for (const { name, sources } of virtualModels) {
      options.push(option(name, `${name} (${sources.join(", ")})`));
    }
    if (chosen && !virtualModels.some((model) => model.name === chosen)) {
      options.push(option(chosen, `${chosen} (not served)`));
    }
    chatFields.model.replaceChildren(...options);
    chatFields.model.value = chosen;
    chatModelField.hidden = options.length === 1;
  }

  function fillChatSettings(settings) {
    renderChatModels(settings.model);
    chatFields.system_prompt.value = settings.system_prompt || "";
    for (const name of NUMBER_FIELDS) {
      chatFields[name].value = settings[name] ?? "";
    }
  }

  function chatSettingsFromForm() {
    const settings = {};
    if (chatFields.model.value) settings.model = chatFields.model.value;
    const prompt = chatFields.system_prompt.value.trim();
    if (prompt) settings.system_prompt = prompt;
    for (const name of NUMBER_FIELDS) {
      const raw = chatFields[name].value.trim();
      if (raw !== "") settings[name] = Number(raw);
    }
    return settings;
  }

  // Whether the form differs from what the chat holds — what Save sends.
  function chatFormDirty() {
    const form = chatSettingsFromForm();
    const keys = new Set([...Object.keys(form), ...Object.keys(chatSettings)]);
    return [...keys].some((key) => form[key] !== chatSettings[key]);
  }

  // Called whenever another chat is shown. The Chat tab is coloured while
  // the chat has settings of its own.
  function applyChatSettings(settings) {
    chatSettings = settings || {};
    chatTab.classList.toggle("has-settings", Object.keys(chatSettings).length > 0);
    fillChatSettings(chatSettings);
    renderPresets();
    chatStatus.textContent = "";
  }

  // Throws with the server's reason when it refuses them.
  async function saveChatSettings(settings) {
    if (!state.sessionId) return;
    const res = await fetch(`/api/sessions/${encodeURIComponent(state.sessionId)}/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(settings),
    });
    if (!res.ok) {
      throw new Error((await res.text()) || `failed (${res.status})`);
    }
    applyChatSettings(await res.json());
  }

  // The pane opened: the form shows what the chat holds.
  function showChatPane() {
    fillChatSettings(chatSettings);
    renderPresets();
    chatStatus.textContent = "";
  }
  chatPreset.addEventListener("change", () => {
    const preset = allPresets()[chatPreset.value];
    if (preset) fillChatSettings({ ...chatSettingsFromForm(), ...preset });
    chatPresetDelete.disabled = !(chatPreset.value in userPresets());
  });
  chatPresetSave.addEventListener("click", () => {
    const name = (window.prompt("Name for this preset") || "").trim();
    if (!name) return;
    const settings = chatSettingsFromForm();
    delete settings.system_prompt;
    delete settings.model;
    const presets = userPresets();
    presets[name] = settings;
    storeUserPresets(presets);
    renderPresets(name);
  });
  chatPresetDelete.addEventListener("click", () => {
    const presets = userPresets();
    delete presets[chatPreset.value];
    storeUserPresets(presets);
    renderPresets();
  });
  document.getElementById("chat-settings-reset").addEventListener("click", () => {
    fillChatSettings({});
    renderPresets();
  });
  // Enter in a field saves, as the dialog's Save does.
  chatSettingsForm.addEventListener("submit", (event) => {
    event.preventDefault();
    saveSettings().catch((err) => console.error(err));
  });
  loadChatDefaults();
  renderPresets();

  // ------------------------------------------------------ keyboard shortcuts

  // Cmd on a Mac, Ctrl elsewhere; none of these is a key the browser keeps
  // for itself (new tab, new window, close tab, reload).
  const IS_MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
  const MOD = IS_MAC ? "⌘" : "Ctrl";
  const SHORTCUTS = [
    { keys: `${MOD}+Shift+O`, what: "New chat", button: newChatBtn },
    { keys: `${MOD}+K`, what: "Search chats" },
    { keys: `${MOD}+B`, what: "Show or hide History", button: historyBtn },
    { keys: `${MOD}+.`, what: "This chat's settings" },
    { keys: "/", what: "Type a message" },
    { keys: "↑", what: "Edit the last question (in an empty message box)" },
    { keys: "Esc", what: "Drop the recording, stop the answer being written, or close what is open" },
    { keys: "?", what: "This list" },
  ];
  const shortcutsOverlay = document.getElementById("shortcuts-overlay");
  const shortcutsTable = document.getElementById("shortcuts-table");

  for (const { keys, what } of SHORTCUTS) {
    const row = shortcutsTable.insertRow();
    const key = row.insertCell();
    for (const [index, part] of keys.split("+").entries()) {
      if (index > 0) key.append("+");
      const kbd = document.createElement("kbd");
      kbd.textContent = part;
      key.appendChild(kbd);
    }
    row.insertCell().textContent = what;
  }
  // The buttons say their shortcut in their tooltip.
  for (const { keys, button } of SHORTCUTS) {
    if (button) button.title = `${button.getAttribute("aria-label")} (${keys})`;
  }

  function showShortcuts() {
    shortcutsOverlay.hidden = false;
    document.getElementById("shortcuts-close").focus();
  }

  function hideShortcuts() {
    shortcutsOverlay.hidden = true;
  }

  document.getElementById("shortcuts-close").addEventListener("click", hideShortcuts);
  shortcutsOverlay.addEventListener("click", (event) => {
    if (event.target === shortcutsOverlay) hideShortcuts();
  });

  function typingInField(target) {
    return (
      target instanceof HTMLElement &&
      (target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName))
    );
  }

  function somethingOpen() {
    return (
      !shortcutsOverlay.hidden ||
      !settingsOverlay.hidden ||
      !historyPanel.hidden ||
      !attachMenu.hidden ||
      Boolean(transcript.querySelector(".editing"))
    );
  }

  // In the capture phase, so it sees what is open before the panels' own
  // Escape handlers close it.
  document.addEventListener(
    "keydown",
    (event) => {
      const mod = IS_MAC ? event.metaKey : event.ctrlKey;
      const key = event.key.toLowerCase();
      if (mod && event.shiftKey && key === "o") {
        event.preventDefault();
        if (!state.busy) newChat().catch((err) => console.error(err));
      } else if (mod && !event.shiftKey && key === "k") {
        event.preventDefault();
        if (historyPanel.hidden) showHistory();
        historySearch.focus();
        historySearch.select();
      } else if (mod && !event.shiftKey && key === "b") {
        event.preventDefault();
        historyBtn.click();
      } else if (mod && !event.shiftKey && key === ".") {
        event.preventDefault();
        if (settingsOverlay.hidden) openSettings("chat");
        else if (settingsPane === "chat") cancelSettings();
        else showSettingsPane("chat");
      } else if (event.key === "Escape" && !shortcutsOverlay.hidden) {
        event.preventDefault();
        hideShortcuts();
      } else if (event.key === "Escape" && voice.mic === "recording" && !somethingOpen()) {
        event.preventDefault();
        cancelRecording();
      } else if (event.key === "Escape" && state.busy && !somethingOpen()) {
        event.preventDefault();
        stopGeneration();
      } else if (!mod && !event.altKey && !typingInField(event.target) && !somethingOpen()) {
        if (event.key === "/") {
          event.preventDefault();
          input.focus();
        } else if (event.key === "?") {
          event.preventDefault();
          showShortcuts();
        }
      } else if (
        event.key === "ArrowUp" &&
        event.target === input &&
        input.value === "" &&
        !state.busy
      ) {
        const turn = lastTurnElements();
        if (turn) {
          event.preventDefault();
          editQuestion(turn.question);
        }
      }
    },
    true,
  );

  (async function init() {
    const savedId = localStorage.getItem("orangu-session-id");
    if (savedId) {
      try {
        await loadSession(savedId);
        return;
      } catch {
        // Stale/missing session — fall through to creating a new one.
      }
    }
    await newChat();
  })().catch((err) => console.error(err));
})();
