// Copyright (C) 2026 The orangu community
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program. If not, see <https://www.gnu.org/licenses/>.

//! Renders a chat message's markdown to HTML, with fenced code blocks
//! syntax-highlighted — the web UI's equivalent of `orangu`'s own
//! `render_markdown_for_console` (`src/bin/orangu/render.rs`), same
//! `to_mdast`-then-walk structure, targeting HTML instead of ANSI.
//!
//! Every text-ish node is HTML-escaped; the one exception is `Node::Html`
//! (a model emitting a literal `<tag>` in its markdown), which is escaped
//! too rather than passed through — chat output is untrusted content, and
//! this is a chat window, not a document renderer.
//!
//! Reference-style links/images (`[text][id]` with a separate `[id]: url`
//! definition) are not resolved — direct `[text](url)` links and fenced
//! code, which cover the overwhelming majority of real LLM markdown
//! output, are what this targets.
//!
//! `$...$`/`$$...$$` math is parsed (off by default in the `markdown`
//! crate's own GFM preset, turned on explicitly in [`parse_options`]) into
//! `<span class="katex-source" data-tex="...">`/`<div class="katex-source
//! katex-block" data-tex="...">` placeholders, holding the raw TeX
//! source both as a `data-tex` attribute and as escaped fallback text.
//! `app.js` finds these after inserting the HTML and calls `katex.render`
//! on each in place — actual typesetting is a client-side, JS-only step
//! (no server-side TeX engine exists in Rust); the escaped fallback text
//! is what stays visible if that JS step is ever skipped (KaTeX fails to
//! load, `render()` throws on malformed TeX, ...) rather than an empty
//! element.
//!
//! Mermaid and PlantUML blocks go the other way and are drawn here on the
//! server by [`super::mermaid`] and [`super::plantuml`]. A block that doesn't
//! parse falls back to the ordinary highlighted code block.
//!
//! Every code block that stays a code block is wrapped as a *code window*
//! — the source under its licence header (`orangu::license`), highlighted,
//! over a footer naming the file it saves as and a `.code-dl` button. The
//! name is derived here (see [`Renderer::code_file_name`]); the saving is
//! `app.js`'s, which reads the `<pre>`'s text back out on click rather than
//! the server embedding a second, base64 copy of it in every streamed
//! frame. Since the licence is in that text already, what is saved is
//! exactly what the reader was looking at.

use super::{mermaid, plantuml};
use markdown::{
    ParseOptions,
    mdast::{Code, List, ListItem, Node},
    to_mdast,
};
use std::{cell::Cell, sync::OnceLock};
use syntect::{
    highlighting::{Theme, ThemeSet},
    html::highlighted_html_for_string,
    parsing::{SyntaxReference, SyntaxSet},
};

struct HighlightAssets {
    syntaxes: SyntaxSet,
    theme: Theme,
}

fn highlight_assets() -> &'static HighlightAssets {
    static ASSETS: OnceLock<HighlightAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let syntaxes = SyntaxSet::load_defaults_newlines();
        let themes = ThemeSet::load_defaults();
        let theme = themes
            .themes
            .get("base16-ocean.dark")
            .cloned()
            .or_else(|| themes.themes.values().next().cloned())
            .unwrap_or_default();
        HighlightAssets { syntaxes, theme }
    })
}

/// `ParseOptions::gfm()` plus math (`math_text`/`math_flow`), which GFM
/// itself leaves off — without these, `$...$`/`$$...$$` isn't recognized
/// as math at all and passes through as plain literal text (backslashes,
/// braces and all), which is what made LaTeX-heavy replies unreadable
/// before this.
fn parse_options() -> ParseOptions {
    let mut options = ParseOptions::gfm();
    options.constructs.math_text = true;
    options.constructs.math_flow = true;
    options
}

/// Renders `text` (a chat message's raw content) to an HTML fragment safe
/// to inject into the transcript. Falls back to escaped plain text wrapped
/// in a `<p>` if the markdown fails to parse.
pub fn render_markdown_to_html(
    text: &str,
    project_licence: Option<&orangu::license::Project>,
) -> String {
    render(text, project_licence, false)
}

/// Renders a message's *reasoning* — everything
/// `engine::generate::StreamEvent::Reasoning` carried — with one difference
/// from [`render_markdown_to_html`]: a line break in the source is a line
/// break on screen.
///
/// A chain of thought is a scratchpad, not a document. The model is not
/// writing markdown in there; it is writing notes, and its notes are full
/// of code it never bothered to fence, because it is talking to itself:
///
/// ```text
/// Let's design: #include <stdio.h>
/// #include <stdlib.h>
///
/// typedef struct Node { int data; struct Node *prev; struct Node *next; } Node;
/// ```
///
/// CommonMark folds those single newlines into spaces, and the two
/// `#include`s come out on one line — a reported symptom, and the reason
/// this exists. Fenced blocks in the thinking still become code windows;
/// what changes is only what happens to the code that was never fenced.
///
/// Deliberately *not* how the answer is rendered. There the model is
/// writing markdown on purpose, and a soft break folding into a space is
/// what it means by one.
pub fn render_reasoning_to_html(text: &str) -> String {
    // No project licence, ever: a draft the model wrote to itself, and
    // often rewrote twice more, is not a file for this project.
    render(&fence_unfenced_code(text), None, true)
}

/// Puts a fence around each run of unfenced code in the model's notes, so
/// the rest of this file renders it as a code window like any other.
///
/// The model does fence code in its thinking sometimes — one measured reply
/// opened nineteen blocks in there — but only sometimes, because it is
/// writing to itself and a fence is a courtesy to a reader. What arrives
/// otherwise is a paragraph as far as CommonMark is concerned, so its
/// indentation is stripped as a lazy continuation and, without
/// [`render_reasoning_to_html`]'s line breaks, its newlines fold into
/// spaces as well:
///
/// ```text
/// Let's design: #include <stdio.h> #include <stdlib.h> typedef struct …
/// ```
///
/// Rewriting the *source* rather than special-casing the walk is what keeps
/// that from needing a second kind of code block: once the run carries a
/// fence, it is an ordinary `Node::Code` and picks up the window, the
/// footer and the download with it. It also keeps
/// [`unterminated_fence_start`] honest, which reads the same text this
/// produces.
///
/// Deliberately confined to the thinking pane. An answer is markdown the
/// model wrote on purpose, and second-guessing its formatting there is how
/// a paragraph that happens to end in a semicolon becomes a code listing.
/// Here the cost of a wrong guess is a few dimmed lines in a collapsed pane
/// set in the wrong face.
fn fence_unfenced_code(text: &str) -> String {
    let ends_with_newline = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    let kinds = classify_lines(&lines);

    let mut out = String::with_capacity(text.len() + 16);
    let mut index = 0;
    while index < lines.len() {
        let Some(end) = code_run_end(&kinds, index) else {
            out.push_str(lines[index]);
            out.push('\n');
            index += 1;
            continue;
        };
        // Untagged: the notes could be C, Python or a shell transcript, and
        // naming the wrong language is worse than naming none. An untagged
        // fence is still offered to the diagram renderers, but a run that
        // got here looks like code by the very rules that would have to
        // fail for `looks_like_diagram` to succeed.
        out.push_str("```\n");
        for line in &lines[index..end] {
            out.push_str(line);
            out.push('\n');
        }
        out.push_str("```\n");
        index = end;
    }
    if !ends_with_newline {
        out.pop();
    }
    out
}

/// What one line of the notes is, for [`fence_unfenced_code`].
#[derive(Clone, Copy, PartialEq)]
enum LineKind {
    /// Already inside a fence, or the fence line itself — left alone.
    Fenced,
    /// Blank. Joins a run only when code follows it.
    Blank,
    Code,
    Prose,
}

/// Classifies every line, tracking fence state so an already-fenced block
/// is passed through untouched.
fn classify_lines(lines: &[&str]) -> Vec<LineKind> {
    // (fence character, length) of the block currently open.
    let mut open: Option<(char, usize)> = None;
    lines
        .iter()
        .map(|line| {
            let indent = line.len() - line.trim_start_matches(' ').len();
            let rest = &line[indent.min(line.len())..];
            if indent <= 3
                && let Some(fence) = rest.chars().next().filter(|c| *c == '`' || *c == '~')
            {
                let len = rest.chars().take_while(|c| *c == fence).count();
                if len >= 3 {
                    match open {
                        Some((open_fence, open_len))
                            if fence == open_fence
                                && len >= open_len
                                && rest[len..].trim().is_empty() =>
                        {
                            open = None;
                        }
                        Some(_) => {}
                        None => open = Some((fence, len)),
                    }
                    return LineKind::Fenced;
                }
            }
            if open.is_some() {
                return LineKind::Fenced;
            }
            if line.trim().is_empty() {
                return LineKind::Blank;
            }
            if looks_like_code_line(line) {
                LineKind::Code
            } else {
                LineKind::Prose
            }
        })
        .collect()
}

/// Where the code run starting at `start` ends, or `None` if none does.
///
/// A run is at least **two** code lines — one line ending in a semicolon is
/// as likely to be a sentence as a statement — and may contain blank lines,
/// but never ends on one: a listing keeps its internal spacing without
/// swallowing the paragraph break after it.
fn code_run_end(kinds: &[LineKind], start: usize) -> Option<usize> {
    if kinds[start] != LineKind::Code {
        return None;
    }
    let mut end = start;
    let mut code_lines = 0;
    for (offset, kind) in kinds[start..].iter().enumerate() {
        match kind {
            LineKind::Code => {
                code_lines += 1;
                end = start + offset + 1;
            }
            LineKind::Blank => {}
            LineKind::Prose | LineKind::Fenced => break,
        }
    }
    (code_lines >= 2).then_some(end)
}

/// Whether one line reads as code rather than prose.
///
/// Kept blunt on purpose. Everything here is something a sentence does not
/// do: end in a semicolon or a brace, or open with a preprocessor
/// directive. The last is why `#` is checked for a *non*-space after it —
/// `# Heading` is markdown, `#include` is not.
fn looks_like_code_line(line: &str) -> bool {
    let line = line.trim();
    if let Some(rest) = line.strip_prefix('#') {
        return !rest.starts_with(' ') && !rest.is_empty();
    }
    line.ends_with(';') || line.ends_with('{') || line.ends_with('}')
}

fn render(
    text: &str,
    project_licence: Option<&orangu::license::Project>,
    line_breaks: bool,
) -> String {
    if text.is_empty() {
        return String::new();
    }
    let text = &align_fenced_block_indent(text);
    let renderer = Renderer {
        open_fence_start: unterminated_fence_start(text),
        code_blocks_seen: Cell::new(0),
        project_licence,
        line_breaks,
    };
    match to_mdast(text, &parse_options()) {
        Ok(tree) => renderer.render_node(&tree),
        Err(_) => format!("<p>{}</p>", escape_html(text)),
    }
}

/// Pads the interior of a fenced block out to its opening fence's
/// indentation, so a line the model indented one space short does not throw
/// the whole block away.
///
/// A fence inside a list item is indented to the item's content column, and
/// CommonMark measures everything after it against that column. A line with
/// *less* indentation is not under-indented content — it is the end of the
/// list item, which takes the open fence down with it. One missing space is
/// enough. Observed, from `gemma-4-E2B-it` asked for a K-D tree:
///
/// ```text
/// 3.  **Run:**
///     ```bash
///    ./kdtree
///     ```
/// ```
///
/// Three spaces where the item's content column is four. What the reader got
/// was an empty code window followed by the paragraph `./kdtree ```` ``` ````
/// — the block's one line of content and its own closing fence, rendered as
/// prose. Every strict CommonMark renderer does this; it is the model that
/// is wrong. But the model is what this console renders, a missing space is
/// not a thing a reader can act on, and losing the command someone is meant
/// to run is a poor trade for standards compliance.
///
/// Deliberately narrow. It pads only lines that are *inside* a fence and
/// *shallower* than the fence that opened them, so a well-formed document is
/// untouched, and only for a block that actually closes — an unterminated
/// fence is the streaming case, where every token would otherwise re-decide
/// what the block contains.
fn align_fenced_block_indent(text: &str) -> String {
    let ends_with_newline = text.ends_with('\n');
    let mut out: Vec<String> = Vec::new();
    // The fence currently open: its character, length and indentation, plus
    // the interior lines seen so far. Held back rather than emitted, because
    // whether to pad them is not known until the block closes.
    let mut open: Option<(char, usize, usize)> = None;
    let mut held: Vec<&str> = Vec::new();

    for line in text.lines() {
        let indent = line.len() - line.trim_start_matches(' ').len();
        let rest = &line[indent..];
        let fence = rest
            .chars()
            .next()
            .filter(|c| *c == '`' || *c == '~')
            .map(|c| (c, rest.chars().take_while(|x| *x == c).count()))
            .filter(|(_, len)| *len >= 3);

        match (open, fence) {
            // A closing fence: same character, at least as long, nothing but
            // an info-string-free tail. The interior is now known to be a
            // block, so it goes out padded.
            (Some((open_char, open_len, open_indent)), Some((c, len)))
                if c == open_char && len >= open_len && rest[len..].trim().is_empty() =>
            {
                let shift = indent_deficit(&held, open_indent);
                for interior in held.drain(..) {
                    out.push(shift_right(interior, shift));
                }
                out.push(line.to_string());
                open = None;
            }
            // Any other line while a fence is open is its content.
            (Some(_), _) => held.push(line),
            // An opening fence. Only one at a non-zero indent can have
            // content shallower than itself, but the state is tracked either
            // way so an inner ``` is not mistaken for a fence of its own.
            (None, Some((c, len))) => {
                open = Some((c, len, indent));
                out.push(line.to_string());
            }
            (None, None) => out.push(line.to_string()),
        }
    }
    // Still open at the end: the block never closed, so its lines go out
    // exactly as they arrived.
    out.extend(held.into_iter().map(str::to_string));

    let mut joined = out.join("\n");
    if ends_with_newline {
        joined.push('\n');
    }
    joined
}

/// How far a block's interior has to move right to clear `open_indent`.
///
/// Measured from the *shallowest* line, and applied to the whole block
/// rather than per line, because the block's internal indentation is the
/// code's shape. Padding each short line up to the fence on its own would
/// flatten it: a body indented four spaces under its `if` came out three
/// when only the `if` line was short.
fn indent_deficit(interior: &[&str], open_indent: usize) -> usize {
    interior
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() - line.trim_start_matches(' ').len())
        .min()
        .map_or(0, |shallowest| open_indent.saturating_sub(shallowest))
}

/// `line` moved right by `shift` spaces. A blank line stays blank rather
/// than becoming trailing whitespace.
fn shift_right(line: &str, shift: usize) -> String {
    if shift == 0 || line.trim().is_empty() {
        return line.to_string();
    }
    format!("{}{line}", " ".repeat(shift))
}

/// Carries the one piece of whole-document context the walk needs: where a
/// still-unclosed fence begins, if the text ends inside one. Everything else
/// a node needs to render is local to it.
struct Renderer<'a> {
    /// The licence of the workspace this server is rooted at, or `None` when
    /// it has none this program can write a header for. A downloaded code
    /// block is a file for *that* project, so it carries that project's
    /// licence or no licence at all — never a default one.
    project_licence: Option<&'a orangu::license::Project>,
    /// Whether a soft line break renders as `<br>` rather than folding into
    /// a space — see [`render_reasoning_to_html`], which is the only thing
    /// that sets it.
    line_breaks: bool,
    /// Byte offset of the opening fence of a code block that never closes —
    /// which, mid-stream, is every code block the model is still typing.
    /// See [`unterminated_fence_start`].
    open_fence_start: Option<usize>,
    /// How many code blocks have been rendered so far, which is what numbers
    /// the ones with no name of their own (`orangu-snippet-2.py`). Counted
    /// during the walk rather than passed down, because the walk is
    /// recursive and a code block can sit at any depth (inside a list item,
    /// a blockquote, ...) — a `Cell` keeps `render_node` taking `&self`.
    code_blocks_seen: Cell<usize>,
}

/// Finds the opening fence of a trailing, still-unclosed code block.
///
/// This exists for streaming. The transcript is re-rendered on every token,
/// so a ```` ```mermaid ```` block is seen dozens of times while it fills in
/// one line at a time, and CommonMark says an unclosed fence runs to the end
/// of the document — the AST alone can't tell a half-typed diagram from a
/// finished one.
///
/// The failure this prevents is worse than it first looks. A half-written
/// diagram usually still *parses* — `flowchart TD` plus one edge is valid
/// Mermaid — so without this the reader watches a diagram redraw, reflow and
/// jump on every token until the fence closes, and each of those throwaway
/// states costs a full layout that the cache can never hit (the source is
/// different every time).
///
/// Returns the offset of the opening fence line's first backtick/tilde,
/// which matches the `position.start.offset` mdast gives that block.
fn unterminated_fence_start(text: &str) -> Option<usize> {
    // (offset of the opening fence, its fence character, its length)
    let mut open: Option<(usize, char, usize)> = None;
    let mut offset = 0;

    for line in text.split_inclusive('\n') {
        let content = line.trim_end_matches(['\n', '\r']);
        let indent = content.len() - content.trim_start_matches(' ').len();
        let rest = &content[indent..];
        // Four spaces or more makes it an indented code block, not a fence.
        if indent <= 3
            && let Some(fence) = rest.chars().next().filter(|c| *c == '`' || *c == '~')
        {
            let len = rest.chars().take_while(|c| *c == fence).count();
            if len >= 3 {
                match open {
                    // A closing fence uses the same character, is at least
                    // as long, and carries no info string.
                    Some((_, open_fence, open_len)) => {
                        if fence == open_fence && len >= open_len && rest[len..].trim().is_empty() {
                            open = None;
                        }
                    }
                    None => open = Some((offset + indent, fence, len)),
                }
            }
        }
        offset += line.len();
    }

    open.map(|(start, _, _)| start)
}

impl Renderer<'_> {
    fn render_node(&self, node: &Node) -> String {
        match node {
            Node::Root(root) => self.render_block_nodes(&root.children),
            Node::Paragraph(paragraph) => {
                format!("<p>{}</p>", self.render_inline_nodes(&paragraph.children))
            }
            Node::Heading(heading) => {
                let level = heading.depth.clamp(1, 6);
                format!(
                    "<h{level}>{}</h{level}>",
                    self.render_inline_nodes(&heading.children)
                )
            }
            Node::Blockquote(blockquote) => {
                format!(
                    "<blockquote>{}</blockquote>",
                    self.render_block_nodes(&blockquote.children)
                )
            }
            Node::List(list) => self.render_list(list),
            Node::ListItem(item) => self.render_list_item(item),
            Node::Code(code) => self.render_code(code),
            Node::ThematicBreak(_) => "<hr>".to_string(),
            Node::Table(table) => self.render_table(&table.children),
            Node::Definition(_) => String::new(),
            Node::Break(_) => "<br>".to_string(),
            _ => self.render_inline_node(node),
        }
    }

    fn render_block_nodes(&self, nodes: &[Node]) -> String {
        nodes.iter().map(|node| self.render_node(node)).collect()
    }

    fn render_inline_nodes(&self, nodes: &[Node]) -> String {
        nodes
            .iter()
            .map(|node| self.render_inline_node(node))
            .collect()
    }

    fn render_inline_node(&self, node: &Node) -> String {
        match node {
            // Only *inline* text goes through here, so this cannot reach
            // the inside of a code block — those carry their own newlines
            // through `render_code_block`'s `<pre>`.
            Node::Text(text) if self.line_breaks => escape_html(&text.value).replace('\n', "<br>"),
            Node::Text(text) => escape_html(&text.value),
            Node::Strong(strong) => {
                format!(
                    "<strong>{}</strong>",
                    self.render_inline_nodes(&strong.children)
                )
            }
            Node::Emphasis(emphasis) => {
                format!("<em>{}</em>", self.render_inline_nodes(&emphasis.children))
            }
            Node::Delete(delete) => {
                format!("<del>{}</del>", self.render_inline_nodes(&delete.children))
            }
            Node::InlineCode(code) => format!("<code>{}</code>", escape_html(&code.value)),
            Node::InlineMath(math) => render_math(&math.value, false),
            Node::Link(link) => format!(
                "<a href=\"{}\" target=\"_blank\" rel=\"noopener noreferrer\">{}</a>",
                escape_attr(&link.url),
                self.render_inline_nodes(&link.children)
            ),
            Node::LinkReference(link) => self.render_inline_nodes(&link.children),
            Node::Image(image) => render_image(&image.url, &image.alt),
            Node::ImageReference(image) => format!("[image: {}]", escape_html(&image.alt)),
            Node::FootnoteReference(reference) => {
                format!("[^{}]", escape_html(&reference.identifier))
            }
            Node::Break(_) => "<br>".to_string(),
            Node::Html(html) => escape_html(&html.value),
            Node::Math(math) => render_math(&math.value, true),
            _ => self.render_node(node),
        }
    }

    fn render_list(&self, list: &List) -> String {
        let tag = if list.ordered { "ol" } else { "ul" };
        let items: String = list
            .children
            .iter()
            .filter_map(|child| match child {
                Node::ListItem(item) => Some(self.render_list_item(item)),
                _ => None,
            })
            .collect();
        format!("<{tag}>{items}</{tag}>")
    }

    fn render_list_item(&self, item: &ListItem) -> String {
        // A "tight" list item (no blank lines between items in the source) whose
        // content is a single paragraph renders that paragraph's inline content
        // directly, skipping the <p> wrapper — matches how CommonMark HTML
        // renderers distinguish tight from loose lists, instead of every
        // one-line item picking up a paragraph's extra vertical margin.
        if !item.spread
            && let [Node::Paragraph(paragraph)] = item.children.as_slice()
        {
            return format!("<li>{}</li>", self.render_inline_nodes(&paragraph.children));
        }
        format!("<li>{}</li>", self.render_block_nodes(&item.children))
    }

    /// Routes a fenced block to a diagram renderer or the syntax highlighter.
    ///
    /// A `mermaid` block is only offered to [`super::mermaid`] once its
    /// fence has closed — see [`unterminated_fence_start`] for why a
    /// still-streaming block must not be drawn even though it would often
    /// parse. Until then, and for anything that fails to render, it stays an
    /// ordinary code block.
    ///
    /// Two ways in. A `mermaid`/`mmd` tag is taken at its word. An
    /// **untagged** fence is checked against [`mermaid::looks_like_diagram`]
    /// first, because models do emit diagrams into a bare ```` ``` ````
    /// fence and a diagram served as a wall of code is the failure worth
    /// avoiding. A fence tagged anything else is left alone: an explicit
    /// `bash` or `json` is the model saying what it wrote, and second-
    /// guessing it is how a shell transcript ends up drawn as a flowchart.
    fn render_code(&self, code: &Code) -> String {
        let language = code
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|l| !l.is_empty());
        let diagram_language = language.map(str::to_ascii_lowercase);

        if self.fence_is_closed(code) {
            match diagram_language.as_deref() {
                Some("mermaid" | "mmd") => {
                    if let Some(diagram) = mermaid::render(&code.value) {
                        return render_diagram(diagram, &code.value);
                    }
                }
                Some("plantuml" | "puml" | "pu") => {
                    if let Some(diagram) = plantuml::render(&code.value) {
                        return render_plantuml_diagram(&diagram, &code.value);
                    }
                }
                None if plantuml::looks_like_diagram(&code.value) => {
                    if let Some(diagram) = plantuml::render(&code.value) {
                        return render_plantuml_diagram(&diagram, &code.value);
                    }
                }
                None if mermaid::looks_like_diagram(&code.value) => {
                    if let Some(diagram) = mermaid::render(&code.value) {
                        return render_diagram(diagram, &code.value);
                    }
                }
                _ => {}
            }
        }

        self.render_code_block(code, language)
    }

    /// A fenced block rendered as a *code window*: the licensed source,
    /// highlighted, over a footer naming the file it saves as and the buttons
    /// that copy it and save it.
    ///
    /// A finished HTML page or SVG picture also gets a preview button. It is
    /// sent hidden: `app.js` shows it once the whole answer is complete, as
    /// the transcript is replaced on every token until then.
    ///
    /// The licence header (`orangu::license`) is put on here, in the block
    /// the reader sees, rather than added on the way out of the download
    /// button. It is part of the code as far as the console is concerned:
    /// visible, highlighted, selectable, and in the text the download reads
    /// back out of the `<pre>` — so what gets saved is exactly what was on
    /// screen. Only the rendering is affected; the message stored in the
    /// session and replayed as context stays what the model actually wrote.
    ///
    /// The footer sits under the block on the right, dimmed, the same shape
    /// and place the answer footer's own save control has — a download in
    /// this console is a small icon at the lower right of the thing it
    /// saves, and a code block is no exception.
    ///
    /// The text is already on screen, so this is purely about getting it
    /// back out. Selecting it by hand is where that goes wrong — a code
    /// block scrolls in both directions (`.message pre` in `app.css`), so a
    /// drag over a long listing selects a window of it, silently. The button
    /// hands over the block verbatim.
    ///
    /// The markup is a header plus the body; `app.js` reads the text back
    /// out of the `<pre>` on click rather than the server embedding a second
    /// copy of it as a `data:` URI. The transcript's HTML is re-rendered and
    /// re-sent on *every streamed token*, and a `data:` URI would put a
    /// base64 copy of every code block in the reply into each of those
    /// frames.
    fn render_code_block(&self, code: &Code, language: Option<&str>) -> String {
        let assets = highlight_assets();
        let syntax = language.and_then(|language| {
            assets
                .syntaxes
                .find_syntax_by_token(language)
                .or_else(|| assets.syntaxes.find_syntax_by_extension(language))
        });

        // The name has to be read from what the model wrote, before the
        // licence goes on: `file_name_from_first_line` looks at line one,
        // and line one is about to become `// MIT License`.
        let name = self.code_file_name(code, language, syntax);
        let source = orangu::license::apply(&code.value, &name, self.project_licence);

        let plain = || format!("<pre><code>{}</code></pre>", escape_html(&source));
        let body = match syntax {
            Some(syntax) => {
                highlighted_html_for_string(&source, &assets.syntaxes, syntax, &assets.theme)
                    .unwrap_or_else(|_| plain())
            }
            None => plain(),
        };

        let (text, attr) = (escape_html(&name), escape_attr(&name));
        let preview = if self.fence_is_closed(code) && is_previewable(&name, language, &code.value)
        {
            format!(
                "<button type=\"button\" class=\"code-view\" aria-pressed=\"false\" \
                 title=\"Show preview\" aria-label=\"Show preview\" hidden>{PREVIEW_ICON}</button>"
            )
        } else {
            String::new()
        };
        format!(
            "<div class=\"code-block\">{body}\
             <div class=\"code-footer\"><span class=\"code-name\">{text}</span>\
             {preview}{}\
             <button type=\"button\" class=\"code-dl\" data-file-name=\"{attr}\" \
             title=\"Download {attr}\" aria-label=\"Download code as {attr}\">{SAVE_ICON}</button>\
             </div></div>",
            copy_button("Copy code"),
        )
    }

    /// The name a code block downloads as.
    ///
    /// Preference order is how sure the name is: what the model wrote on the
    /// fence, then what it wrote in the block's first-line comment, then a
    /// generated `orangu-snippet-<n>.<ext>`. The counter advances for every
    /// block, named or not, so the number is the block's position in the
    /// reply — two blocks never race for the same generated name, and a
    /// stable name means re-rendering mid-stream doesn't renumber the ones
    /// already on screen.
    fn code_file_name(
        &self,
        code: &Code,
        language: Option<&str>,
        syntax: Option<&SyntaxReference>,
    ) -> String {
        let index = self.code_blocks_seen.get() + 1;
        self.code_blocks_seen.set(index);
        declared_file_name(language, code.meta.as_deref())
            .or_else(|| file_name_from_first_line(&code.value))
            .unwrap_or_else(|| {
                format!(
                    "orangu-snippet-{index}.{}",
                    default_extension(language, syntax)
                )
            })
    }

    /// True unless this block is the one the document ends inside of.
    ///
    /// A node with no position info is treated as closed: positions are
    /// always present for parsed input, and guessing "still streaming" for a
    /// block that isn't would suppress the diagram permanently rather than
    /// for one more token.
    fn fence_is_closed(&self, code: &Code) -> bool {
        let Some(open_fence_start) = self.open_fence_start else {
            return true;
        };
        code.position
            .as_ref()
            .is_none_or(|position| position.start.offset != open_fence_start)
    }

    fn render_table(&self, rows: &[Node]) -> String {
        let mut html = String::from("<table>");
        for (index, row) in rows.iter().enumerate() {
            let Node::TableRow(row) = row else { continue };
            let cell_tag = if index == 0 { "th" } else { "td" };
            html.push_str("<tr>");
            for cell in &row.children {
                let Node::TableCell(cell) = cell else {
                    continue;
                };
                html.push_str(&format!(
                    "<{cell_tag}>{}</{cell_tag}>",
                    self.render_inline_nodes(&cell.children)
                ));
            }
            html.push_str("</tr>");
        }
        html.push_str("</table>");
        html
    }
}

/// An image in an answer — a picture a `qwen_image` model made, kept
/// beside the session (`/api/sessions/{id}/files/...`) or carried inline
/// as a `data:` URL — with the same save control a diagram gets, since the
/// transcript scales it down and the full-size original is the point.
///
/// A `<span>`, not a `<figure>`: the image is inline content inside the
/// paragraph markdown put it in, and a block element there would be
/// closed early by the browser's parser and land outside its paragraph.
fn render_image(url: &str, alt: &str) -> String {
    let extension = image_extension(url);
    if extension == "mp4" {
        return render_video(url, alt);
    }
    if extension == "wav" || extension == "flac" {
        return render_audio(url, alt, &extension);
    }
    format!(
        "<span class=\"answer-image\"><img src=\"{url}\" alt=\"{alt}\" loading=\"lazy\">\
         <a class=\"diagram-dl\" href=\"{url}\" download=\"orangu-image.{extension}\" \
         title=\"Download {upper}\" aria-label=\"Download image as {upper}\">{SAVE_ICON}</a></span>",
        url = escape_attr(url),
        alt = escape_attr(alt),
        upper = extension.to_ascii_uppercase(),
    )
}

/// A clip in an answer — an `ltxv` model's MP4, kept beside the session —
/// as a player with the same save control a picture gets. `preload=
/// "metadata"` reads the index and the first frame, not the clip.
fn render_video(url: &str, alt: &str) -> String {
    format!(
        "<span class=\"answer-image answer-video\"><video src=\"{url}\" controls \
         preload=\"metadata\" playsinline title=\"{alt}\"></video>\
         <a class=\"diagram-dl\" href=\"{url}\" download=\"orangu-video.mp4\" \
         title=\"Download MP4\" aria-label=\"Download video as MP4\">{SAVE_ICON}</a></span>",
        url = escape_attr(url),
        alt = escape_attr(alt),
    )
}

/// A recording in an answer — a speech model's WAV or FLAC, kept beside
/// the session — as a player with the same save control a picture gets,
/// and the text it speaks as its title.
fn render_audio(url: &str, alt: &str, extension: &str) -> String {
    let upper = extension.to_ascii_uppercase();
    format!(
        "<span class=\"answer-image answer-audio\"><audio src=\"{url}\" controls \
         preload=\"metadata\" title=\"{alt}\"></audio>\
         <a class=\"diagram-dl\" href=\"{url}\" download=\"orangu-speech.{extension}\" \
         title=\"Download {upper}\" aria-label=\"Download speech as {upper}\">{SAVE_ICON}</a></span>",
        url = escape_attr(url),
        alt = escape_attr(alt),
    )
}

/// The file extension a saved copy of `url` should get: from the MIME type
/// of a `data:` URL, else the URL's own extension, else `png`.
fn image_extension(url: &str) -> String {
    if let Some(rest) = url.strip_prefix("data:") {
        let mime = rest.split([';', ',']).next().unwrap_or("");
        return match mime {
            "image/jpeg" | "image/jpg" => "jpg",
            "image/svg+xml" => "svg",
            "image/gif" => "gif",
            "image/webp" => "webp",
            _ => "png",
        }
        .to_string();
    }
    let path = url.split(['?', '#']).next().unwrap_or(url);
    match path.rsplit('.').next() {
        Some(ext) if ext.len() <= 4 && ext.chars().all(|c| c.is_ascii_alphanumeric()) => {
            ext.to_ascii_lowercase()
        }
        _ => "png".to_string(),
    }
}

/// Wraps a rendered diagram: one `<img>` per theme (`app.css` shows the one
/// matching the console's current theme — an `<img>` can't inherit the
/// page's CSS variables, so the choice has to be made between two finished
/// pictures) plus the source in a collapsed `<details>`.
///
/// The `<details>` is not decoration. Turning the code block into an image
/// would otherwise take away both the screen-reader-legible content and the
/// reader's only way to copy the diagram source back out.
fn render_diagram(diagram: &mermaid::Diagram, source: &str) -> String {
    // The diagram's own viewBox size. Not to force full size — `app.css`
    // scales it to the message — but so the browser knows the aspect ratio
    // and reserves the right box before the image decodes, instead of
    // reflowing the transcript when it lands.
    let size = if diagram.width > 0.0 {
        format!(
            " width=\"{:.0}\" height=\"{:.0}\"",
            diagram.width, diagram.height
        )
    } else {
        String::new()
    };
    format!(
        "<figure class=\"mermaid-diagram\">\
         <img class=\"mermaid-light\" src=\"{light}\" alt=\"Mermaid diagram\"{size}>\
         <img class=\"mermaid-dark\" src=\"{dark}\" alt=\"Mermaid diagram\"{size}>\
         <div class=\"diagram-actions\">{}{}{}</div>\
         <details class=\"mermaid-source\"><summary>Diagram source</summary>\
         <pre><code>{}</code></pre></details>\
         </figure>",
        download_link(&diagram.light, "diagram-dl-light"),
        download_link(&diagram.dark, "diagram-dl-dark"),
        copy_button("Copy diagram source"),
        escape_html(source),
        light = escape_attr(&diagram.light),
        dark = escape_attr(&diagram.dark),
    )
}

fn render_plantuml_diagram(diagram: &plantuml::Diagram, source: &str) -> String {
    let size = if diagram.width > 0.0 {
        format!(
            " width=\"{:.0}\" height=\"{:.0}\"",
            diagram.width, diagram.height
        )
    } else {
        String::new()
    };
    format!(
        "<figure class=\"plantuml-diagram\">\
         <img class=\"plantuml-light\" src=\"{light}\" alt=\"PlantUML diagram\"{size}>\
         <img class=\"plantuml-dark\" src=\"{dark}\" alt=\"PlantUML diagram\"{size}>\
         <div class=\"diagram-actions\">{}{}{}{}{}</div>\
         <details class=\"diagram-source\"><summary>Diagram source</summary>\
         <pre><code>{}</code></pre></details>\
         </figure>",
        format_download_link(&diagram.light, "diagram-dl-light", "svg"),
        format_download_link(&diagram.light_png, "diagram-dl-light", "png"),
        format_download_link(&diagram.dark, "diagram-dl-dark", "svg"),
        format_download_link(&diagram.dark_png, "diagram-dl-dark", "png"),
        copy_button("Copy diagram source"),
        escape_html(source),
        light = escape_attr(&diagram.light),
        dark = escape_attr(&diagram.dark),
    )
}

/// The download control on a diagram, mirroring the answer footer's
/// Save-as-Markdown button.
///
/// The picture in the transcript is scaled to the message, which for a large
/// diagram means well below its real resolution — this is how the full-size
/// original gets out. It's a plain anchor onto the same `data:` URI the
/// `<img>` already carries, so saving needs no JavaScript and no round trip,
/// and the file is the exact SVG being displayed.
///
/// One per theme, toggled by the same rules that pick the image, so the
/// saved file matches what's on screen rather than always being the light
/// version.
fn download_link(data_uri: &str, class: &str) -> String {
    format!(
        "<a class=\"diagram-dl {class}\" href=\"{}\" download=\"orangu-diagram.svg\" \
         title=\"Download SVG\" aria-label=\"Download diagram as SVG\">{SAVE_ICON}</a>",
        escape_attr(data_uri)
    )
}

fn format_download_link(data_uri: &str, class: &str, format: &str) -> String {
    let upper = format.to_ascii_uppercase();
    format!(
        "<a class=\"diagram-dl {class}\" href=\"{}\" download=\"orangu-plantuml.{format}\" \
         title=\"Download {upper}\" aria-label=\"Download diagram as {upper}\">{SAVE_ICON}<span>{upper}</span></a>",
        escape_attr(data_uri)
    )
}

/// Copies the text of the `<pre>` it belongs to. `app.js` reads that text on
/// click, so the button carries no copy of it.
fn copy_button(label: &str) -> String {
    format!(
        "<button type=\"button\" class=\"copy-btn\" title=\"{label}\" \
         aria-label=\"{label}\">{COPY_ICON}</button>"
    )
}

/// Whether a code block is something a browser can show as a page: HTML or SVG
/// by its name or its fence, or, when the fence says nothing or only `xml`, by how
/// it starts.
fn is_previewable(name: &str, language: Option<&str>, source: &str) -> bool {
    let known = |kind: &str| {
        ["html", "htm", "xhtml", "svg"]
            .iter()
            .any(|known| kind.eq_ignore_ascii_case(known))
    };
    let extension = name.rsplit_once('.').map(|(_, extension)| extension);
    if extension.is_some_and(known) || language.is_some_and(known) {
        return true;
    }
    if language.is_some_and(|language| !language.eq_ignore_ascii_case("xml")) {
        return false;
    }
    let mut rest = source.trim_start();
    if rest.starts_with("<?xml") {
        rest = rest
            .split_once("?>")
            .map_or("", |(_, rest)| rest.trim_start());
    }
    ["<!doctype html", "<html", "<svg"].iter().any(|start| {
        rest.get(..start.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(start))
    })
}

/// The same glyphs `app.js` uses for its own copy button and for a preview's.
const COPY_ICON: &str = "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" \
     stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\" aria-hidden=\"true\">\
     <rect x=\"9\" y=\"9\" width=\"13\" height=\"13\" rx=\"2\"/>\
     <path d=\"M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1\"/></svg>";

const PREVIEW_ICON: &str = "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" \
     stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\" aria-hidden=\"true\">\
     <path d=\"M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z\"/>\
     <circle cx=\"12\" cy=\"12\" r=\"3\"/></svg>";

/// The same glyph `app.js` uses for its own save buttons — kept identical so
/// a diagram's download, a code block's, and an answer's all read as the
/// same action.
const SAVE_ICON: &str = "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" \
     stroke-width=\"2\" stroke-linecap=\"round\" stroke-linejoin=\"round\" aria-hidden=\"true\">\
     <path d=\"M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4\"/>\
     <polyline points=\"7 10 12 15 17 10\"/><line x1=\"12\" y1=\"15\" x2=\"12\" y2=\"3\"/></svg>";

/// Shared by both math node kinds — `display` picks `$$...$$`'s block
/// `<div>` (KaTeX's centered, enlarged display mode) vs. `$...$`'s inline
/// `<span>`. `katex-block`, not `katex-display` — KaTeX's own generated
/// markup uses `katex-display` internally for display-mode output, and
/// `katex.render()` inserts that markup as a *child* of this element
/// rather than replacing it, so reusing the same class name here would
/// leave two different `.katex-display` elements nested inside each
/// other. See this module's own doc comment for what `app.js` does with
/// the `katex-source`/`data-tex` markers this produces.
fn render_math(tex: &str, display: bool) -> String {
    let tag = if display { "div" } else { "span" };
    let class = if display {
        "katex-source katex-block"
    } else {
        "katex-source"
    };
    format!(
        "<{tag} class=\"{class}\" data-tex=\"{}\">{}</{tag}>",
        escape_attr(tex),
        escape_html(tex)
    )
}

/// Extension-less file names common enough to be worth recognising — the
/// only names accepted without a `.ext`, so that a bare `rust` or `bash`
/// info string stays a language rather than becoming a file.
const BARE_FILE_NAMES: [&str; 8] = [
    "Makefile",
    "Dockerfile",
    "Rakefile",
    "Gemfile",
    "Justfile",
    "Vagrantfile",
    "Jenkinsfile",
    "Procfile",
];

/// A file name the model spelled out on the fence itself.
///
/// Three shapes are in circulation and all three are read here:
/// ```` ```rust src/main.rs ````, ```` ```rust:src/main.rs ```` and
/// ```` ```rust title="src/main.rs" ````. The info string's first word is
/// what mdast calls `lang`; whatever follows it is `meta`.
fn declared_file_name(language: Option<&str>, meta: Option<&str>) -> Option<String> {
    if let Some(language) = language {
        if let Some((_, rest)) = language.split_once(':')
            && let Some(name) = clean_file_name(rest)
        {
            return Some(name);
        }
        // A fence tagged with the file name and nothing else — ```Makefile,
        // ```main.rs. A plain ```rust has no dot and isn't a known bare
        // name, so it falls through.
        if let Some(name) = clean_file_name(language) {
            return Some(name);
        }
    }

    meta?.split_whitespace().find_map(|token| {
        let value = token
            .split_once('=')
            .filter(|(key, _)| {
                matches!(
                    key.to_ascii_lowercase().as_str(),
                    "title" | "file" | "filename" | "name" | "path"
                )
            })
            .map_or(token, |(_, value)| value);
        clean_file_name(value)
    })
}

/// A file name in the block's own first line, which is how a model labels a
/// snippet when the fence carries only the language: `// src/main.rs`,
/// `# app/models.py`, `<!-- index.html -->`.
///
/// Only a comment whose body is a *single* token is considered. That guard
/// is what keeps `# Install the dependencies first` from naming a file, and
/// it's why an ordinary explanatory comment on line one costs nothing —
/// the block just falls back to a generated name.
fn file_name_from_first_line(value: &str) -> Option<String> {
    let line = value.lines().find(|line| !line.trim().is_empty())?.trim();
    // Longest marker first, so `#!` isn't read as `#` and `;;` not as `;`.
    let markers = [
        "<!--", "\"\"\"", "/*", "//", "--", "#!", ";;", "#", ";", "%",
    ];
    let body = markers
        .iter()
        .find_map(|marker| line.strip_prefix(marker))?
        .trim()
        .trim_end_matches("-->")
        .trim_end_matches("*/")
        .trim();

    // `// File: src/main.rs` is as common as the bare form.
    let body = ["filename:", "file:", "path:", "name:"]
        .iter()
        .find_map(|label| {
            body.get(..label.len())
                .filter(|head| head.eq_ignore_ascii_case(label))
                .map(|_| body[label.len()..].trim())
        })
        .unwrap_or(body);

    let mut tokens = body.split_whitespace();
    let token = tokens.next()?;
    if tokens.next().is_some() {
        return None;
    }
    clean_file_name(token.trim_end_matches([':', ',', ';', '.']))
}

/// Reduces a candidate to a bare, safe file name, or turns it down.
///
/// Only the last path component survives: the button saves one file, and a
/// `download` attribute containing a separator is ignored by the browser
/// anyway. Everything that isn't plainly a file name is rejected rather
/// than guessed at — a confidently wrong name on a saved file is worse
/// than a numbered one.
fn clean_file_name(raw: &str) -> Option<String> {
    let raw = raw.trim().trim_matches(['"', '\'', '`']);
    // A URL's last component can look exactly like a file name.
    if raw.is_empty() || raw.contains("://") {
        return None;
    }
    let name = raw.rsplit(['/', '\\']).next()?.trim();
    if name.is_empty()
        || name.len() > 64
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '+'))
    {
        return None;
    }
    if BARE_FILE_NAMES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(name))
    {
        return Some(name.to_string());
    }

    let (stem, extension) = name.rsplit_once('.')?;
    // A dotfile (`.gitignore`) is the one shape with no stem. Requiring one
    // otherwise, and requiring the extension to start with a letter, is what
    // keeps a comment reading `# 3.14` from naming a file `3.14`.
    let named = !stem.is_empty() || name.starts_with('.');
    // Looser than [`is_plausible_extension`], which sizes a *generated*
    // extension: `.gitignore` is a real name and nine characters long.
    let plausible = (1..=12).contains(&extension.len())
        && extension.starts_with(|c: char| c.is_ascii_alphabetic())
        && extension.chars().all(|c| c.is_ascii_alphanumeric());
    (named && plausible).then(|| name.to_string())
}

/// Fence tags that are not their own extension and that the highlighter
/// can't resolve either — it ships Sublime's syntax definitions, which
/// cover neither TypeScript nor Kotlin nor PowerShell, and a tag it can't
/// resolve would otherwise be taken at its word (`.typescript`).
///
/// Only tags that are *wrong* without an entry belong here; anything the
/// highlighter resolves (`rust`, `bash`, `haskell`) already comes out right
/// and stays out of the table. `web::license` keys the comment syntax off
/// the extension this produces, so a missing entry costs the snippet its
/// licence header as well as its name — see that module's own consistency
/// test.
const LANGUAGE_EXTENSIONS: &[(&str, &str)] = &[
    ("batch", "bat"),
    ("csharp", "cs"),
    ("elisp", "el"),
    ("elixir", "ex"),
    ("emacs-lisp", "el"),
    ("fortran", "f90"),
    ("fsharp", "fs"),
    ("golang", "go"),
    ("julia", "jl"),
    ("kotlin", "kt"),
    ("matlab", "m"),
    ("objc", "m"),
    ("objective-c", "m"),
    ("ocaml", "ml"),
    ("pascal", "pas"),
    ("plaintext", "txt"),
    ("powershell", "ps1"),
    ("protobuf", "proto"),
    ("racket", "rkt"),
    ("scheme", "scm"),
    ("shell", "sh"),
    ("terraform", "tf"),
    ("text", "txt"),
    ("typescript", "ts"),
];

/// The extension a generated name gets.
///
/// Taken from the resolved syntax definition, which already carries the
/// real-world extensions for every language the highlighter knows, so
/// `rust` becomes `.rs` without a hand-written table. [`LANGUAGE_EXTENSIONS`]
/// covers the tags it can't resolve and that aren't their own extension;
/// any other unresolved tag is used as its own extension where it reads
/// like one, which is right far more often than `.txt` is.
fn default_extension(language: Option<&str>, syntax: Option<&SyntaxReference>) -> String {
    let language = language.map(|language| language.to_ascii_lowercase());
    let language = language.as_deref();

    // A linear scan, not a binary search: the table is small, and this way
    // it cannot go silently wrong if the alphabetical order below slips.
    if let Some(extension) = language.and_then(|language| {
        LANGUAGE_EXTENSIONS
            .iter()
            .find(|(tag, _)| *tag == language)
            .map(|(_, extension)| *extension)
    }) {
        return extension.to_string();
    }

    syntax
        .and_then(|syntax| {
            syntax
                .file_extensions
                .iter()
                .map(String::as_str)
                .find(|extension| is_plausible_extension(extension))
        })
        .or_else(|| language.filter(|language| is_plausible_extension(language)))
        .unwrap_or("txt")
        .to_ascii_lowercase()
}

fn is_plausible_extension(candidate: &str) -> bool {
    !candidate.is_empty()
        && candidate.len() <= 8
        && candidate.starts_with(|c: char| c.is_ascii_alphabetic())
        && candidate.chars().all(|c| c.is_ascii_alphanumeric())
}

fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

fn escape_attr(text: &str) -> String {
    escape_html(text).replace('"', "&quot;")
}

#[cfg(test)]
mod tests {
    /// An MIT project to render against, built on disk because
    /// `license::Project` is only ever constructed by detecting one — there
    /// is deliberately no way to assert a licence a project does not have.
    fn mit_workspace() -> tempfile::TempDir {
        let dir = tempfile::tempdir().expect("workspace");
        std::fs::write(
            dir.path().join("Cargo.toml"),
            "[package]\nlicense = \"MIT\"\nauthors = [\"Example Holder\"]\n",
        )
        .expect("manifest");
        dir
    }

    fn mit_project() -> orangu::license::Project {
        orangu::license::Project::detect(mit_workspace().path()).expect("detected")
    }

    /// The rendering tests are about markup, not licensing, so they all run
    /// against the same MIT project.
    fn render_markdown_to_html_t(text: &str) -> String {
        render_markdown_to_html(text, Some(&mit_project()))
    }

    use super::*;
    use base64::Engine as _;

    #[test]
    fn renders_emphasis_and_paragraphs() {
        let html = render_markdown_to_html_t("Hello **bold** and *italic*.");
        assert!(html.contains("<strong>bold</strong>"));
        assert!(html.contains("<em>italic</em>"));
        assert!(html.starts_with("<p>"));
    }

    #[test]
    fn renders_headings_lists_and_links() {
        let html =
            render_markdown_to_html_t("# Title\n\n- one\n- two\n\n[docs](https://example.com)");
        assert!(html.contains("<h1>Title</h1>"));
        assert!(html.contains("<li>one</li>"));
        assert!(html.contains("<li>two</li>"));
        assert!(html.contains("href=\"https://example.com\""));
        assert!(html.contains("target=\"_blank\""));
    }

    #[test]
    fn renders_multi_paragraph_list_items_with_paragraph_wrappers() {
        // A list item with more than one block (two paragraphs, blank line
        // between them) keeps each paragraph's <p> wrapper — only a tight
        // item whose sole content is one paragraph gets unwrapped.
        let html = render_markdown_to_html_t("- one\n\n  two");
        assert!(html.contains("<p>one</p>"));
        assert!(html.contains("<p>two</p>"));
    }

    /// The reported symptom, exactly: a model sketching C in its chain of
    /// thought writes one `#include` per line and fences none of it, and
    /// CommonMark folds those newlines into spaces. The answer keeps
    /// CommonMark's rule; the thinking does not.
    #[test]
    fn reasoning_keeps_the_line_breaks_the_model_typed() {
        let notes = "Let's design: #include <stdio.h>\n#include <stdlib.h>";
        let thinking = render_reasoning_to_html(notes);
        assert!(
            thinking.contains("&lt;stdio.h&gt;<br>#include"),
            "a line break in the notes must survive: {thinking}"
        );
        // The same text as an *answer* is markdown, and a soft break there
        // means a space — which is what the model meant by one.
        assert!(!render_markdown_to_html_t(notes).contains("<br>"));
    }

    /// The reported case: a fence inside a list item whose content line is
    /// one space shallower than the item's content column. Strict
    /// CommonMark ends the list item there, closing the block empty and
    /// spilling its content and its own closing fence into a paragraph —
    /// the reader saw `./kdtree ``` ` sitting outside the snippet.
    #[test]
    fn a_content_line_indented_short_stays_in_its_code_block() {
        let html = render_markdown_to_html_t(
            "3.  **Run:**\n    ```bash\n   ./kdtree\n    ```\n\n### Next\n",
        );
        assert!(html.contains("./kdtree"), "{html}");
        // Inside the block, not after it.
        assert!(!html.contains("<p>./kdtree"), "{html}");
        // And the closing fence is a fence, not prose.
        assert!(!html.contains("```</p>"), "{html}");
        // The list item and what follows it survive.
        assert!(html.contains("<h3>Next</h3>"), "{html}");
    }

    /// The block moves as a whole, by the amount its *shallowest* line is
    /// short, so the code's own relative indentation survives. Padding each
    /// short line up to the fence instead would flatten it — a body indented
    /// four under its `if` came out three.
    #[test]
    fn realigning_a_block_keeps_its_inner_indentation() {
        assert_eq!(
            super::align_fenced_block_indent(
                "1.  Run:\n    ```c\n   if (x) {\n       f();\n   }\n    ```\n"
            ),
            "1.  Run:\n    ```c\n    if (x) {\n        f();\n    }\n    ```\n"
        );
    }

    /// A well-formed document must come out byte-identical — the pass is a
    /// repair, not a reformatter.
    #[test]
    fn a_correctly_indented_document_is_untouched() {
        let text = "Intro\n\n1.  Run:\n    ```bash\n    ./x\n    ```\n\nEnd\n";
        assert_eq!(super::align_fenced_block_indent(text), text);
        let plain = "```c\nint main(void){}\n```\n";
        assert_eq!(super::align_fenced_block_indent(plain), plain);
    }

    /// An unterminated fence is the streaming case: nothing is padded,
    /// because what the block contains is not yet known and every token
    /// would otherwise re-decide it.
    #[test]
    fn an_unterminated_fence_is_left_exactly_as_it_arrived() {
        let text = "1.  Run:\n    ```bash\n   ./kdtree\n";
        assert_eq!(super::align_fenced_block_indent(text), text);
    }

    /// The reported case, end to end: notes with an unfenced C sketch in
    /// them come back with the sketch in a code window and the prose around
    /// it still prose.
    #[test]
    fn unfenced_code_in_the_notes_gets_a_code_window() {
        let notes = "Let's design:\n#include <stdio.h>\n#include <stdlib.h>\n\n                     typedef struct Node {\n    int data;\n    struct Node *prev;\n                     } Node;\n\nThat is the shape.";
        let html = render_reasoning_to_html(notes);
        assert_eq!(html.matches("class=\"code-block\"").count(), 1);
        // Indentation survives, which is the thing a paragraph destroys.
        assert!(html.contains("    int data;"), "{html}");
        // The prose on either side stays prose.
        assert!(html.contains("<p>Let's design:</p>"), "{html}");
        assert!(html.contains("<p>That is the shape.</p>"), "{html}");
    }

    /// One line ending in a semicolon is as likely to be a sentence as a
    /// statement, so a run has to be at least two lines long. Prose must
    /// not turn into a listing.
    #[test]
    fn a_single_code_looking_line_stays_prose() {
        let html = render_reasoning_to_html("We need a list; that is all.\nThen answer.");
        assert!(!html.contains("code-block"), "{html}");
    }

    /// `# Heading` is markdown and `#include` is not — the discriminator is
    /// the space, and getting it wrong would put every heading in the
    /// model's notes in a code box.
    #[test]
    fn a_markdown_heading_is_not_a_preprocessor_directive() {
        let html = render_reasoning_to_html("# Plan\n# Steps\n\nDone.");
        assert!(!html.contains("code-block"), "{html}");
        assert!(html.contains("<h1>"), "{html}");
    }

    /// Line breaks are the only difference for text that is not code. A
    /// fence in the thinking still becomes a code window, and nothing
    /// inside it gains a `<br>` — the `<pre>` already carries its own
    /// newlines.
    #[test]
    fn reasoning_still_renders_fenced_code_as_a_code_window() {
        let html = render_reasoning_to_html("Draft:\n\n```c\nint a;\nint b;\n```");
        assert!(html.contains("class=\"code-block\""));
        assert!(!html.contains("int a;<br>"));
    }

    /// A draft the model wrote to itself is not a file for this project,
    /// so it never picks up a licence header — unlike the same block in an
    /// answer, which does.
    #[test]
    fn reasoning_code_carries_no_licence_header() {
        let html = render_reasoning_to_html("```c\nint main(void){}\n```");
        assert!(!html.contains("MIT License"));
        assert!(render_markdown_to_html_t("```c\nint main(void){}\n```").contains("MIT License"));
    }

    #[test]
    fn renders_fenced_code_with_syntax_highlighting() {
        let html = render_markdown_to_html_t("```rust\nfn main() {}\n```");
        assert!(html.contains("code-block"));
        assert!(html.contains("fn"));
    }

    #[test]
    fn renders_unknown_language_code_as_plain_pre() {
        let html = render_markdown_to_html_t("```notalanguage\nplain text\n```");
        assert!(html.contains("<pre><code>"));
        assert!(html.contains("plain text"));
    }

    /// Every code block, highlighted or not, is a downloadable window.
    #[test]
    fn every_code_block_carries_a_download_button() {
        for source in [
            "```rust\nfn main() {}\n```",
            "```notalanguage\nplain text\n```",
            "```\nno tag at all\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            assert!(html.contains("class=\"code-block\""), "{html}");
            assert!(html.contains("class=\"code-dl\""), "{html}");
            assert!(html.contains("data-file-name="), "{html}");
        }
    }

    /// Every code block can be copied, and so can a diagram's source.
    #[test]
    fn every_code_block_and_diagram_carries_a_copy_button() {
        for source in [
            "```rust\nfn main() {}\n```",
            "```\nno tag at all\n```",
            "```mermaid\nflowchart TD\n    A --> B\n```",
            "```plantuml\n@startuml\nAlice -> Bob: hi\n@enduml\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            assert_eq!(html.matches("class=\"copy-btn\"").count(), 1, "{html}");
        }
    }

    /// A page or a picture can be previewed however the model tagged it.
    #[test]
    fn a_finished_page_or_picture_carries_a_hidden_preview_button() {
        for source in [
            "```html\n<p>hi</p>\n```",
            "```HTML\n<p>hi</p>\n```",
            "```html:public/index.html\n<p>hi</p>\n```",
            "```index.html\n<p>hi</p>\n```",
            "```svg\n<svg></svg>\n```",
            "```xml\n<?xml version=\"1.0\"?>\n<svg></svg>\n```",
            "```\n<!DOCTYPE html>\n<p>hi</p>\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            let button = html
                .split_once("class=\"code-view\"")
                .unwrap_or_else(|| panic!("no preview for {source:?}: {html}"))
                .1;
            let tag = button.split_once('>').expect("the tag ends").0;
            assert!(tag.ends_with(" hidden"), "{tag}");
        }
    }

    #[test]
    fn other_code_and_an_unfinished_page_carry_no_preview_button() {
        for source in [
            "```rust\nfn main() {}\n```",
            "```xml\n<rss/>\n```",
            "```\nplain text\n```",
            "```\n<é\n```",
            "```js\n<html>\n```",
            "```html\n<p>still being wri",
        ] {
            let html = render_markdown_to_html_t(source);
            assert!(!html.contains("code-view"), "{source:?}: {html}");
        }
    }

    /// The licence is in the block the reader sees, not bolted on at save
    /// time — so it is highlighted, selectable, and already in the text the
    /// download button reads back out.
    #[test]
    fn a_code_block_is_rendered_with_its_licence_header() {
        let html = render_markdown_to_html_t("```rust\nfn main() {}\n```");
        assert!(html.contains("MIT License"), "{html}");
        assert!(html.contains("Copyright (c)"), "{html}");
        assert!(html.contains("fn"), "{html}");
    }

    /// A format with nowhere to put a comment is shown as written — a
    /// displayed `.json` that doesn't parse would be worse than an
    /// unlicensed one.
    #[test]
    fn a_block_that_cannot_carry_a_comment_is_rendered_untouched() {
        let html = render_markdown_to_html_t("```json\n{\"a\": 1}\n```");
        assert!(!html.contains("MIT License"), "{html}");

        let untagged = render_markdown_to_html_t("```\nplain text\n```");
        assert!(!untagged.contains("MIT License"), "{untagged}");
    }

    /// The name is read off line one, and line one is exactly what the
    /// licence header displaces — so it has to be taken first.
    #[test]
    fn the_licence_does_not_hide_a_first_line_file_name() {
        let html = render_markdown_to_html_t("```rust\n// src/lib.rs\nfn f() {}\n```");
        assert!(html.contains("data-file-name=\"lib.rs\""), "{html}");
        assert!(html.contains("MIT License"), "{html}");
    }

    /// A model that wrote its own header must not get a second one.
    #[test]
    fn a_block_that_already_carries_the_licence_gets_no_second_copy() {
        let source = orangu::license::apply("fn main() {}\n", "main.rs", Some(&mit_project()));
        let html = render_markdown_to_html_t(&format!("```rust\n{source}```"));
        assert_eq!(html.matches("MIT License").count(), 1, "{html}");
    }

    /// A diagram is not a code window and never reaches the licensing path.
    #[test]
    fn a_diagram_is_not_licensed() {
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B\n```");
        assert!(html.contains("mermaid-diagram"), "{html}");
        assert!(!html.contains("MIT License"), "{html}");
    }

    /// The three ways a model spells a file name onto the fence.
    #[test]
    fn takes_the_file_name_off_the_fence() {
        for source in [
            "```rust src/main.rs\nfn main() {}\n```",
            "```rust:src/main.rs\nfn main() {}\n```",
            "```rust title=\"src/main.rs\"\nfn main() {}\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            assert!(html.contains("data-file-name=\"main.rs\""), "{html}");
            assert!(html.contains(">main.rs</span>"), "{html}");
        }
    }

    /// A fence that is *only* a file name, with the language left implied.
    #[test]
    fn takes_a_bare_file_name_fence() {
        let html = render_markdown_to_html_t("```Makefile\nall:\n\techo hi\n```");
        assert!(html.contains("data-file-name=\"Makefile\""), "{html}");
    }

    /// Failing that, the block's own first-line comment.
    #[test]
    fn takes_the_file_name_off_a_first_line_comment() {
        let cases = [
            ("```rust\n// src/lib.rs\nfn f() {}\n```", "lib.rs"),
            ("```python\n# File: app/models.py\nx = 1\n```", "models.py"),
            ("```html\n<!-- index.html -->\n<p>hi</p>\n```", "index.html"),
            (
                "```c\n/* main.c */\nint main(void) { return 0; }\n```",
                "main.c",
            ),
        ];
        for (source, expected) in cases {
            let html = render_markdown_to_html_t(source);
            assert!(
                html.contains(&format!("data-file-name=\"{expected}\"")),
                "{source} -> {html}"
            );
        }
    }

    /// The guard that keeps the first-line rule from firing on prose. A
    /// wrong name on a saved file is worse than a numbered one.
    #[test]
    fn a_prose_comment_does_not_name_the_file() {
        for source in [
            "```bash\n# Install the dependencies first\nnpm i\n```",
            "```python\n# roughly 3.14\nx = 1\n```",
            "```js\n// see https://example.com/docs.html\nlet x = 1;\n```",
            "```c\n#include <stdio.h>\nint main(void) { return 0; }\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            assert!(
                html.contains("data-file-name=\"orangu-snippet-1."),
                "{html}"
            );
        }
    }

    /// With no name anywhere, the extension comes from the highlighter's own
    /// syntax definitions and the number from the block's position.
    #[test]
    fn generated_names_number_and_extend_by_language() {
        let html = render_markdown_to_html_t(
            "```rust\nfn main() {}\n```\n\ntext\n\n```python\nx = 1\n```",
        );
        assert!(
            html.contains("data-file-name=\"orangu-snippet-1.rs\""),
            "{html}"
        );
        assert!(
            html.contains("data-file-name=\"orangu-snippet-2.py\""),
            "{html}"
        );
    }

    /// A tag the highlighter has no definition for still beats `.txt` as an
    /// extension when it reads like one; a tag that doesn't, doesn't.
    #[test]
    fn unknown_language_falls_back_to_the_tag_then_txt() {
        let html = render_markdown_to_html_t("```zigzag\nconst x = 1;\n```");
        assert!(
            html.contains("data-file-name=\"orangu-snippet-1.zigzag\""),
            "{html}"
        );

        let html = render_markdown_to_html_t("```++\nwhat\n```");
        assert!(
            html.contains("data-file-name=\"orangu-snippet-1.txt\""),
            "{html}"
        );
    }

    /// A name is attacker-supplied text like everything else in a reply.
    #[test]
    fn rejects_a_file_name_that_is_not_one() {
        let html = render_markdown_to_html_t("```rust ../../etc/passwd\nfn main() {}\n```");
        assert!(!html.contains("passwd"), "{html}");

        let html =
            render_markdown_to_html_t("```rust \"><script>alert(1)</script>\nfn f() {}\n```");
        assert!(!html.contains("<script>"), "{html}");
    }

    /// A diagram block doesn't consume a snippet number — it isn't a code
    /// window and has its own download.
    #[test]
    fn a_diagram_does_not_take_a_snippet_number() {
        let html = render_markdown_to_html_t(
            "```mermaid\nflowchart TD\n    A --> B\n```\n\n```rust\nfn main() {}\n```",
        );
        assert!(html.contains("mermaid-diagram"), "{html}");
        assert!(
            html.contains("data-file-name=\"orangu-snippet-1.rs\""),
            "{html}"
        );
    }

    /// The two halves have to agree. this module picks the file name from the
    /// fence's language; `orangu::license` picks the comment from that name.
    /// If they drift, a snippet in a mainstream language saves with no
    /// licence header at all and nothing else notices.
    #[test]
    fn every_name_render_generates_for_a_common_language_gets_a_header() {
        for language in [
            "rust",
            "python",
            "javascript",
            "typescript",
            "tsx",
            "jsx",
            "go",
            "golang",
            "java",
            "c",
            "c++",
            "cpp",
            "csharp",
            "c#",
            "fsharp",
            "bash",
            "sh",
            "shell",
            "zsh",
            "ruby",
            "php",
            "sql",
            "yaml",
            "yml",
            "toml",
            "ini",
            "html",
            "xml",
            "css",
            "scss",
            "lua",
            "kotlin",
            "swift",
            "scala",
            "haskell",
            "perl",
            "r",
            "erlang",
            "elixir",
            "clojure",
            "racket",
            "scheme",
            "elisp",
            "ocaml",
            "pascal",
            "fortran",
            "julia",
            "nim",
            "zig",
            "dart",
            "vue",
            "svelte",
            "proto",
            "protobuf",
            "graphql",
            "terraform",
            "powershell",
            "batch",
            "latex",
            "tex",
            "markdown",
            "make",
            "makefile",
            "dockerfile",
        ] {
            let html = render_markdown_to_html_t(&format!("```{language}\nplaceholder\n```"));
            let name = html
                .split("data-file-name=\"")
                .nth(1)
                .and_then(|rest| rest.split('"').next())
                .unwrap_or_else(|| panic!("{language}: no file name in {html}"));
            assert!(
                orangu::license::header_for(name, &mit_project()).is_some(),
                "{language} saves as {name}, which has no licence header"
            );
        }
    }

    #[test]
    fn escapes_html_in_plain_text_to_prevent_injection() {
        let html = render_markdown_to_html_t("<script>alert(1)</script>");
        assert!(!html.contains("<script>"));
        assert!(html.contains("&lt;script&gt;"));
    }

    #[test]
    fn escapes_html_inside_inline_and_block_code() {
        let html = render_markdown_to_html_t("`<b>x</b>`");
        assert!(!html.contains("<code><b>"));
        assert!(html.contains("&lt;b&gt;"));
    }

    #[test]
    fn escapes_quotes_in_link_and_image_attributes() {
        let html = render_markdown_to_html_t("![alt\"](http://x/\"y)");
        assert!(!html.contains("\"y\""));
        assert!(html.contains("&quot;"));
    }

    /// A picture in an answer renders as an image with a save control whose
    /// file name follows the picture's own format — a JPEG from the session
    /// store saves as `.jpg`, a PNG data URL as `.png`.
    #[test]
    fn images_get_a_save_control_in_their_own_format() {
        let html = render_markdown_to_html_t("![a cat](/api/sessions/x/files/1-0.jpg)");
        assert!(html.contains(
            "<span class=\"answer-image\"><img src=\"/api/sessions/x/files/1-0.jpg\" alt=\"a cat\""
        ));
        assert!(html.contains("download=\"orangu-image.jpg\""));
        let html = render_markdown_to_html_t("![x](data:image/png;base64,AAAA)");
        assert!(html.contains("download=\"orangu-image.png\""));
        assert_eq!(image_extension("data:image/jpeg;base64,AA"), "jpg");
        assert_eq!(image_extension("https://x/y.svg?v=1"), "svg");
        assert_eq!(image_extension("https://x/y"), "png");
    }

    /// A speech model's reply is a recording: a player, saved in its own
    /// format, titled with the text it speaks.
    #[test]
    fn recordings_get_a_player_and_a_save_control() {
        let html = render_markdown_to_html_t("![Hello there](/api/sessions/x/files/1-0.wav)");
        assert!(html.contains(
            "<span class=\"answer-image answer-audio\"><audio src=\"/api/sessions/x/files/1-0.wav\" \
             controls preload=\"metadata\" title=\"Hello there\">"
        ));
        assert!(html.contains("download=\"orangu-speech.wav\""));
        let html = render_markdown_to_html_t("![x](/api/sessions/x/files/1-0.flac)");
        assert!(html.contains("download=\"orangu-speech.flac\""));
    }

    #[test]
    fn renders_inline_math_as_a_katex_source_span() {
        let html = render_markdown_to_html_t(r"The set $A \to B$ is finite.");
        assert!(html.contains(r#"<span class="katex-source" data-tex="A \to B">"#));
        // Escaped fallback content too, so the raw TeX is at least legible
        // if the client-side katex.render() pass never runs.
        assert!(html.contains(r"A \to B</span>"));
        assert!(!html.contains("katex-block"));
    }

    #[test]
    fn renders_block_math_as_a_katex_block_div() {
        let html = render_markdown_to_html_t("$$\n\\sum_{i=0}^n i\n$$");
        assert!(html.contains(r#"<div class="katex-source katex-block" data-tex="#));
        assert!(html.contains(r"\sum_{i=0}^n i"));
    }

    #[test]
    fn renders_a_closed_mermaid_block_as_a_diagram() {
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B\n```");
        assert!(html.contains("<figure class=\"mermaid-diagram\">"));
        assert!(html.contains("<img class=\"mermaid-light\" src=\"data:image/svg+xml;base64,"));
        assert!(html.contains("<img class=\"mermaid-dark\" src=\"data:image/svg+xml;base64,"));
        // The source survives as copyable, screen-reader-legible text.
        assert!(html.contains("flowchart TD"));
    }

    #[test]
    fn renders_plantuml_with_svg_and_png_downloads() {
        let html =
            render_markdown_to_html_t("```plantuml\n@startuml\nAlice -> Bob: hello\n@enduml\n```");
        assert!(
            html.contains("<figure class=\"plantuml-diagram\">"),
            "{html}"
        );
        assert!(html.contains("class=\"plantuml-light\" src=\"/api/diagrams/"));
        assert!(html.contains("download=\"orangu-plantuml.svg\""));
        assert!(html.contains("download=\"orangu-plantuml.png\""));
        assert!(html.contains("/light.png"));
        assert!(html.contains("Alice -&gt; Bob") || html.contains("Alice -&gt; Bob: hello"));
    }

    #[test]
    fn plantuml_fence_tags_are_case_insensitive() {
        let html =
            render_markdown_to_html_t("```PlantUML\n@startuml\nAlice -> Bob: hello\n@enduml\n```");
        assert!(
            html.contains("<figure class=\"plantuml-diagram\">"),
            "{html}"
        );
    }

    #[test]
    fn plantuml_streaming_and_fallback_match_mermaid_behaviour() {
        let open = render_markdown_to_html_t("```plantuml\n@startuml\nAlice -> Bob: hi\n@enduml");
        assert!(!open.contains("plantuml-diagram"), "{open}");
        let unsupported = render_markdown_to_html_t(
            "```plantuml\n@startuml\n!include https://example.com/theme.puml\nA -> B\n@enduml\n```",
        );
        assert!(!unsupported.contains("plantuml-diagram"), "{unsupported}");
        assert!(unsupported.contains("!include"));
    }

    #[test]
    fn leaves_a_still_streaming_mermaid_block_as_code() {
        // Exactly what arrives token by token: an opening fence with no
        // closing one yet. This fragment is *valid* Mermaid — that is the
        // point. Drawing it would show a diagram that reshapes on every
        // token, at a full layout each time, so the guard has to key on the
        // fence rather than on whether the source happens to parse.
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B");
        assert!(!html.contains("mermaid-diagram"), "{html}");
        assert!(html.contains("flowchart TD"));
    }

    #[test]
    fn renders_a_diagram_once_the_closing_fence_arrives() {
        // The same block one token later — the transition the test above
        // guards has to actually complete, or diagrams would never appear.
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B\n```\n");
        assert!(html.contains("mermaid-diagram"), "{html}");
    }

    #[test]
    fn keeps_an_earlier_diagram_while_a_later_block_streams() {
        // Only the trailing unclosed fence is held back; a diagram the model
        // already finished must not blink out while it types the next block.
        let html = render_markdown_to_html_t(
            "```mermaid\nflowchart TD\n    A --> B\n```\n\nthen\n\n```rust\nfn main() {",
        );
        assert!(html.contains("mermaid-diagram"), "{html}");
    }

    #[test]
    fn falls_back_to_a_code_block_when_the_diagram_does_not_parse() {
        // Models emit near-miss Mermaid often enough that this is the
        // difference between a readable reply and a blank frame.
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A[[[--->>> ???\n```");
        assert!(!html.contains("mermaid-diagram"), "{html}");
        assert!(html.contains("A[[["), "{html}");
    }

    #[test]
    fn leaves_non_mermaid_code_blocks_alone() {
        let html = render_markdown_to_html_t("```rust\nfn main() {}\n```");
        assert!(!html.contains("mermaid-diagram"));
        assert!(html.contains("code-block"));
    }

    #[test]
    fn every_diagram_carries_a_full_resolution_download() {
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B\n```");
        // One control per theme, so the saved file matches the visible
        // image rather than always being the light one.
        assert!(html.contains("diagram-dl diagram-dl-light"), "{html}");
        assert!(html.contains("diagram-dl diagram-dl-dark"), "{html}");
        assert!(html.contains("download=\"orangu-diagram.svg\""), "{html}");

        // The link has to be the same data URI as the image it sits under —
        // the picture is scaled to the message, so this is the only route
        // to full resolution, and a broken href would fail silently.
        let href = html
            .split("<a class=\"diagram-dl diagram-dl-light\" href=\"")
            .nth(1)
            .and_then(|rest| rest.split('"').next())
            .expect("download href");
        assert!(html.contains(&format!("class=\"mermaid-light\" src=\"{href}\"")));

        // And it must decode to a whole SVG document, not a truncated one.
        let svg = String::from_utf8(
            base64::engine::general_purpose::STANDARD
                .decode(href.strip_prefix("data:image/svg+xml;base64,").unwrap())
                .expect("valid base64"),
        )
        .expect("utf-8");
        assert!(svg.starts_with("<svg"), "{svg}");
        assert!(svg.trim_end().ends_with("</svg>"));
    }

    #[test]
    fn diagram_images_declare_their_aspect_ratio() {
        // width/height come from the viewBox so the browser reserves the
        // right box before the image decodes; `app.css` scales it down from
        // there. Without them a large diagram reflows the transcript when
        // it lands.
        let html = render_markdown_to_html_t("```mermaid\nflowchart TD\n    A --> B\n```");
        assert!(
            html.contains(" width=\"") && html.contains(" height=\""),
            "{html}"
        );
    }

    #[test]
    fn renders_a_diagram_from_an_untagged_fence() {
        // Models don't always tag the fence; a diagram served as a wall of
        // code is the failure this avoids.
        let html = render_markdown_to_html_t("```\nflowchart TD\n    A --> B\n```");
        assert!(html.contains("mermaid-diagram"), "{html}");
    }

    #[test]
    fn leaves_an_untagged_fence_that_is_not_a_diagram_as_code() {
        for source in [
            "```\n$ npm install\n$ npm run build\n```",
            // merman renders this one; only the header gate stops it.
            "```\ngraph is a data structure of nodes and edges\n```",
            "```\ninfo: build succeeded\n```",
        ] {
            let html = render_markdown_to_html_t(source);
            assert!(!html.contains("mermaid-diagram"), "{source} -> {html}");
        }
    }

    #[test]
    fn respects_an_explicit_non_mermaid_tag() {
        // Tagged `bash` but holding valid Mermaid: the tag is the model
        // saying what it wrote, and overriding it is how a shell transcript
        // ends up drawn as a flowchart.
        let html = render_markdown_to_html_t("```bash\ngraph LR\n    A --> B\n```");
        assert!(!html.contains("mermaid-diagram"), "{html}");
    }

    #[test]
    fn finds_only_a_trailing_unterminated_fence() {
        assert_eq!(unterminated_fence_start("```rust\nfn main() {}\n```"), None);
        assert_eq!(
            unterminated_fence_start("text\n\n```rust\nfn main() {"),
            Some(6)
        );
        // A tilde fence isn't closed by a backtick one, and a longer fence
        // isn't closed by a shorter one.
        assert_eq!(unterminated_fence_start("~~~\nx\n```"), Some(0));
        assert_eq!(unterminated_fence_start("````\nx\n```"), Some(0));
        // A closing fence takes no info string.
        assert_eq!(unterminated_fence_start("```\nx\n``` js"), Some(0));
        assert_eq!(unterminated_fence_start("no code here"), None);
    }

    #[test]
    fn escapes_html_special_characters_inside_math_source() {
        let html = render_markdown_to_html_t(r"$a < b \& c > d$");
        assert!(html.contains("data-tex=\"a &lt; b \\&amp; c &gt; d\""));
        assert!(!html.contains("$a < b"));
    }
}
