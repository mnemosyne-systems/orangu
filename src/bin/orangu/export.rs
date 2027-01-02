// Copyright (C) 2027 The orangu community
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

//! The `/export` tool.
//!
//! Renders either the console output window (`export console`) or the last
//! review report (`export review`) to a PDF saved in the root of the
//! workspace as `{repository}-{branch}-console.pdf` or
//! `{repository}-{branch}-review.pdf` — and, likewise, a duplicate-code
//! report, the open pull requests (`export pr`), the open issues (`export
//! issue`), and the activity statistics.
//!
//! Every page carries a header band with `{repository}-{branch}` and a footer
//! band with `orangu {version} ({model})` — both in white on the orangu brand
//! colour, the footer's `orangu` linking to the project site.
//!
//! Text is set in **Red Hat Text** (embedded from `assets/fonts`, SIL OFL), so
//! the brand typeface ships in the binary and needs no system fonts. If the
//! embedded font cannot be loaded the export falls back to the closest
//! printpdf-native face, Helvetica. The PDF keeps the Markdown formatting as
//! much as it can: the console export prints the output window line for line
//! (ANSI styling removed); the review export renders the report's Markdown with
//! brand-coloured headings, bold/italic emphasis, lists, code blocks, block
//! quotes, and tables. Lines wrap to the page using real glyph metrics — prose
//! on word boundaries, code hard at the margin — across as many pages as needed.
//! A review export (both `/review` and `/auto_review`) adds a final source
//! appendix: the code around each finding (the `/show_file` view, 3 lines before
//! and after) with line numbers, grouped by category. Only the finding's
//! recorded line(s) are syntax-highlighted and bold; the context lines are left
//! plain.

use anyhow::{Context, Result};
use markdown::{
    ParseOptions,
    mdast::{Code, Heading, Image, Link, List, ListItem, Node, Paragraph},
    to_mdast,
};
use printpdf::{
    Actions, BorderArray, BuiltinFont, Color, Destination, Line, LinePoint, LinkAnnotation, Mm, Op,
    PaintMode, ParsedFont, PdfDocument, PdfFontHandle, PdfPage, PdfSaveOptions, Point, Polygon,
    PolygonRing, Pt, RawImage, Rect, Rgb, TextItem, WindingOrder, XObjectTransform,
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

use syntect::easy::HighlightLines;
use syntect::highlighting::{Theme, ThemeSet};

use orangu::duplicates::{DuplicatesReport, FunctionLocation};
use orangu::tui::TranscriptLine;

use crate::VERSION;
use crate::git::{
    ChangedFile, ForgeWeb, IssueComment, IssueDetail, PullRequestCheck, PullRequestDetail,
    PullRequestReviewer, discover_git_root, forge_web_from_origin, git_repository_name,
    workspace_branch_name,
};
use crate::render::{SyntaxHighlightAssets, syntax_highlight_assets};

/// One finding in the `/auto_review` source appendix: the category it belongs
/// to, the finding's Markdown text, and the source code around the finding's
/// line (the `/show_file` view — 3 lines before and after), as plain lines with
/// the line number they start at and the file path (for syntax detection).
/// `code` is empty when the finding has no resolvable file or line. Built by
/// `AutoReviewState::export_appendix`.
#[derive(Clone, Debug)]
pub struct AutoReviewAppendixEntry {
    pub category: String,
    pub finding: String,
    /// The file path, for syntax detection (empty when the finding has none).
    pub path: String,
    /// The 1-based line number of the first row of `code` (0 when `code` is empty).
    pub start_line: usize,
    /// The plain source lines around the finding (the ±3-line window).
    pub code: Vec<String>,
    /// The inclusive 1-based line range the finding recorded — the line(s)
    /// syntax-highlighted in the appendix; the surrounding context is left
    /// plain. `None` when the finding carries no line.
    pub highlight: Option<(usize, usize)>,
}

// --- Embedded brand font (Red Hat Text, SIL OFL — see assets/fonts/LICENSE) ---
const FONT_REGULAR: &[u8] = include_bytes!("../../../assets/fonts/RedHatText-Regular.ttf");
const FONT_BOLD: &[u8] = include_bytes!("../../../assets/fonts/RedHatText-Bold.ttf");
const FONT_ITALIC: &[u8] = include_bytes!("../../../assets/fonts/RedHatText-Italic.ttf");
const FONT_BOLD_ITALIC: &[u8] = include_bytes!("../../../assets/fonts/RedHatText-BoldItalic.ttf");

// --- Page geometry (A4, in millimetres) ---
pub(crate) const PAGE_WIDTH_MM: f32 = 210.0;
pub(crate) const PAGE_HEIGHT_MM: f32 = 297.0;
pub(crate) const MARGIN_MM: f32 = 18.0;
pub(crate) const USABLE_WIDTH_MM: f32 = PAGE_WIDTH_MM - 2.0 * MARGIN_MM;

pub(crate) const PT_TO_MM: f32 = 25.4 / 72.0;

pub(crate) const BODY_SIZE: f32 = 10.0;
pub(crate) const CODE_SIZE: f32 = 9.0;
const BAND_TEXT_SIZE: f32 = 11.0;
/// Indent (mm) added per level of list/quote nesting.
const INDENT_MM: f32 = 6.0;

// --- Header/footer bands ---
const HEADER_BAND_MM: f32 = 11.0;
const FOOTER_BAND_MM: f32 = 11.0;
/// Gap between a band and the page content.
const CONTENT_GAP_MM: f32 = 5.0;
/// First content baseline / lowest content baseline.
pub(crate) const CONTENT_TOP_MM: f32 = PAGE_HEIGHT_MM - HEADER_BAND_MM - CONTENT_GAP_MM;
pub(crate) const CONTENT_BOTTOM_MM: f32 = FOOTER_BAND_MM + CONTENT_GAP_MM;

/// The orangu brand colour (`ORANGU_BROWN`, rgb 139/90/43): the band fill, plus
/// the title and headings, so the PDF matches the terminal banner.
pub(crate) const BRAND_COLOR: (f32, f32, f32) = (139.0 / 255.0, 90.0 / 255.0, 43.0 / 255.0);
pub(crate) const TEXT_COLOR: (f32, f32, f32) = (0.0, 0.0, 0.0);
pub(crate) const WHITE: (f32, f32, f32) = (1.0, 1.0, 1.0);
/// Overall-status banner colours (the terminal's status green/red).
const STATUS_GREEN: (f32, f32, f32) = (80.0 / 255.0, 200.0 / 255.0, 120.0 / 255.0);
const STATUS_RED: (f32, f32, f32) = (220.0 / 255.0, 80.0 / 255.0, 80.0 / 255.0);
/// A still-running CI check (`gh pr checks`'s "pending" bucket) — amber,
/// between the pass/fail greens and reds.
const STATUS_AMBER: (f32, f32, f32) = (230.0 / 255.0, 165.0 / 255.0, 40.0 / 255.0);
const GRID_COLOR: (f32, f32, f32) = (0.6, 0.6, 0.6);

const ORANGU_URL: &str = "https://mnemosyne-systems.github.io/orangu/";

/// The resolution an embedded image is placed at before being scaled to the
/// width its page gives it.
const IMAGE_DPI: f32 = 300.0;

/// The overall patch verdict shown on the review export's first page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Approved,
    Rejected,
    Incomplete,
}

/// One run of text with a single style. A style differs by weight and slant,
/// which select a Red Hat Text variant (or its Helvetica fallback).
#[derive(Clone)]
pub(crate) struct Span {
    text: String,
    bold: bool,
    italic: bool,
    /// An explicit RGB fill colour. `None` uses the block's default colour
    /// (brand for headings, black for body); set only for syntax-highlighted
    /// appendix code so its runs carry their own colours.
    color: Option<(f32, f32, f32)>,
    /// The URL this run links to. A Markdown link becomes a run carrying its
    /// destination, which the page turns into a clickable annotation over
    /// exactly the text it drew — so the manual reads `orangu`, not
    /// `orangu (https://…)`.
    link: Option<String>,
}

impl Span {
    fn plain(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            bold: false,
            italic: false,
            color: None,
            link: None,
        }
    }

    /// A run in a chosen weight and slant, for callers that lay out their own
    /// text (the documents in [`crate::docs`]) rather than flow Markdown.
    pub(crate) fn styled(text: impl Into<String>, bold: bool, italic: bool) -> Self {
        Self {
            text: text.into(),
            bold,
            italic,
            color: None,
            link: None,
        }
    }

    pub(crate) fn text(&self) -> &str {
        &self.text
    }

    pub(crate) fn bold(&self) -> bool {
        self.bold
    }
}

/// Parse Markdown into its syntax tree, GFM tables and all. An unparseable
/// document yields an empty root rather than an error: the callers here render
/// what they can.
pub(crate) fn parse_markdown(markdown: &str) -> Node {
    to_mdast(markdown, &ParseOptions::gfm()).unwrap_or_else(|_| {
        Node::Root(markdown::mdast::Root {
            children: Vec::new(),
            position: None,
        })
    })
}

/// Replace reference-style links and images (`[label][id]`, with a matching
/// `[id]: url` definition elsewhere in the document) by their inline
/// equivalents, so they render with their URLs instead of as bare labels.
pub(crate) fn resolve_reference_links(tree: &mut Node) {
    let mut definitions = BTreeMap::new();
    collect_link_definitions(tree, &mut definitions);
    if !definitions.is_empty() {
        replace_reference_nodes(tree, &definitions);
    }
}

/// Every `[id]: url` definition in `node`, by identifier.
pub(crate) fn collect_link_definitions(node: &Node, definitions: &mut BTreeMap<String, String>) {
    if let Node::Definition(definition) = node {
        definitions.insert(definition.identifier.clone(), definition.url.clone());
    }
    if let Some(children) = node.children() {
        for child in children {
            collect_link_definitions(child, definitions);
        }
    }
}

fn replace_reference_nodes(node: &mut Node, definitions: &BTreeMap<String, String>) {
    let Some(children) = node.children_mut() else {
        return;
    };
    for child in children {
        let replacement = match child {
            Node::LinkReference(reference) => definitions.get(&reference.identifier).map(|url| {
                Node::Link(Link {
                    children: std::mem::take(&mut reference.children),
                    position: None,
                    url: url.clone(),
                    title: None,
                })
            }),
            Node::ImageReference(reference) => definitions.get(&reference.identifier).map(|url| {
                Node::Image(Image {
                    position: None,
                    alt: std::mem::take(&mut reference.alt),
                    url: url.clone(),
                    title: None,
                })
            }),
            _ => None,
        };
        if let Some(replacement) = replacement {
            *child = replacement;
        }
        replace_reference_nodes(child, definitions);
    }
}

/// A logical line to be laid out: its styled spans, the font size, the leading
/// indent (mm) of the first and continuation (wrapped) lines, and the gap left
/// after it. `word_wrap` breaks on spaces for prose; code lines wrap hard at the
/// margin so their layout is preserved.
#[derive(Clone)]
pub(crate) struct Block {
    spans: Vec<Span>,
    size: f32,
    indent_mm: f32,
    hanging_mm: f32,
    word_wrap: bool,
    space_after_mm: f32,
    /// When set, every drawn line of this block is underlined and made a
    /// clickable hyperlink to this URL (used for the duplicates export's source
    /// links). `None` for ordinary text.
    link: Option<String>,
}

impl Block {
    /// Replace the block's text with a single plain run. The manual numbers
    /// its headings (`1.2 Getting Started`) after the Markdown has been
    /// rendered, and this is how the number gets in.
    pub(crate) fn set_text(&mut self, text: &str) {
        self.spans = vec![Span::plain(text)];
    }

    fn paragraph(spans: Vec<Span>) -> Self {
        Self {
            spans,
            size: BODY_SIZE,
            indent_mm: 0.0,
            hanging_mm: 0.0,
            word_wrap: true,
            space_after_mm: BODY_SIZE * 0.5 * PT_TO_MM,
            link: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
struct StyledChar {
    ch: char,
    bold: bool,
    italic: bool,
    color: Option<(f32, f32, f32)>,
    /// The index, among the spans this line was laid out from, of the linked
    /// run this character belongs to. Wrapping moves characters between
    /// lines, so the annotation can only be placed once the line is known.
    link: Option<usize>,
}

/// The console output window as plain text, one line per transcript line,
/// with the terminal styling removed.
pub fn console_text(transcript: &[TranscriptLine]) -> String {
    let mut text = String::new();
    for line in transcript {
        text.push_str(&strip_ansi(line.as_str()));
        text.push('\n');
    }
    text
}

/// Where `/copy to <file>` writes: `~/` is the home directory, an absolute
/// path is kept, and a relative path is under the workspace root.
pub fn copy_file_path(workspace: &Path, file: &str) -> PathBuf {
    if let Some(rest) = file.strip_prefix("~/")
        && let Some(home) = home::home_dir()
    {
        return home.join(rest);
    }
    let path = Path::new(file);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        workspace.join(path)
    }
}

/// Write the console output window as plain text to `file`.
pub fn copy_console_to_file(
    workspace: &Path,
    transcript: &[TranscriptLine],
    file: &str,
) -> Result<PathBuf> {
    let path = copy_file_path(workspace, file);
    std::fs::write(&path, console_text(transcript))
        .with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

/// Export the console output window to a PDF in the workspace root.
pub fn export_console(
    workspace: &Path,
    transcript: &[TranscriptLine],
    model: &str,
) -> Result<PathBuf> {
    let mut blocks = Vec::new();
    if transcript.is_empty() {
        blocks.push(Block::paragraph(vec![Span::plain(
            "(the output window is empty)",
        )]));
    }
    for line in transcript {
        let text = strip_ansi(line.as_str());
        let bold = matches!(line, TranscriptLine::UserInput(_));
        blocks.push(Block {
            spans: vec![Span {
                text,
                bold,
                italic: false,
                color: None,
                link: None,
            }],
            size: BODY_SIZE,
            indent_mm: 0.0,
            hanging_mm: 0.0,
            // Mirror the terminal: hard-wrap long lines instead of reflowing words.
            word_wrap: false,
            space_after_mm: 0.0,
            link: None,
        });
    }
    let mut pdf = Pdf::new(&header_label(workspace), model)?;
    pdf.draw_blocks(&blocks);
    let path = export_file_path(workspace, "console");
    pdf.save(&path)?;
    Ok(path)
}

/// Export the last review report (Markdown) to a PDF in the workspace root.
///
/// The first page is a summary: repository, branch, date/time, an entry count
/// per category, and a green/red Approved/Rejected banner. The second page is a
/// table of contents. Each category then starts on its own page, so the first
/// category (`Overall`) opens on page 3. A non-empty `appendix` (built for both
/// `/review` and `/auto_review`) adds a final source appendix — the code around
/// each finding, the recorded line syntax-highlighted and bold — on its own
/// page, listed in the contents; an empty `appendix` adds none.
pub fn export_review(
    workspace: &Path,
    markdown: &str,
    model: &str,
    appendix: &[AutoReviewAppendixEntry],
) -> Result<PathBuf> {
    let sections = parse_sections(markdown);
    let verdict = overall_verdict(markdown);
    let repository = repository_display(workspace);
    let branch = branch_display(workspace);

    let mut pdf = Pdf::new(&header_label(workspace), model)?;

    // Page 1 — summary.
    pdf.draw_info_page(&repository, &branch, &sections, verdict);

    // The categories start on page 3, each on its own page; compute where each
    // one lands so the table of contents (page 2) can point at it.
    let mut starts = Vec::with_capacity(sections.len());
    let mut page = 3;
    for section in &sections {
        starts.push(page);
        page += paginate(&section.blocks, &pdf.fonts);
    }

    // The appendix (when present) follows the categories on its own page.
    let appendix_blocks = build_appendix_blocks(appendix);
    let mut appendix_start = (!appendix_blocks.is_empty()).then_some(page);

    // A table of contents longer than page 2 pushes every chapter back.
    let mut toc_entries: Vec<(&str, bool)> = sections
        .iter()
        .map(|section| (section.title.as_str(), false))
        .collect();
    if appendix_start.is_some() {
        toc_entries.push(("Appendix", false));
    }
    let toc_extra = toc_page_count(&toc_entries, &pdf.fonts) - 1;
    starts.iter_mut().for_each(|start| *start += toc_extra);
    if let Some(start) = appendix_start.as_mut() {
        *start += toc_extra;
    }

    // Page 2 — table of contents: every category, then the appendix.
    let mut toc_rows: Vec<(&str, usize, Option<TocIcon>)> = sections
        .iter()
        .map(|section| section.title.as_str())
        .zip(starts.iter().copied())
        .map(|(title, start)| (title, start, None))
        .collect();
    if let Some(start) = appendix_start {
        toc_rows.push(("Appendix", start, None));
    }
    pdf.new_page();
    pdf.draw_toc(&toc_rows);

    // Pages 3+ — one category per page, then the appendix.
    for section in &sections {
        pdf.new_page();
        pdf.draw_blocks(&section.blocks);
    }
    if !appendix_blocks.is_empty() {
        pdf.new_page();
        pdf.draw_blocks(&appendix_blocks);
    }

    let path = export_file_path(workspace, "review");
    pdf.save(&path)?;
    Ok(path)
}

/// Export a duplicate-code report to a PDF in the workspace root as
/// `{repository}-{branch}-duplicates.pdf`.
///
/// Laid out like the review export:
///
/// - **Page 1 — summary.** A table of the repository, branch, generation
///   date/time, the threshold used, and the file/function/pair counts.
/// - **Page 2 — table of contents.** One entry per similarity chapter with the
///   page it starts on.
/// - **Page 3 onward — the chapters.** The candidate pairs are grouped by their
///   similarity percentage; each `{n}% similar` chapter starts on its own page
///   and lists its pairs (the two function names and their source locations).
///
/// A report with no pairs is a summary page followed by a short note.
pub fn export_duplicates(
    workspace: &Path,
    report: &DuplicatesReport,
    model: &str,
) -> Result<PathBuf> {
    let repository = repository_display(workspace);
    let branch = branch_display(workspace);
    let mut pdf = Pdf::new(&header_label(workspace), model)?;

    // Page 1 — summary statistics.
    pdf.draw_duplicates_info_page(&repository, &branch, report);

    if report.pairs.is_empty() {
        pdf.new_page();
        pdf.draw_blocks(&[Block::paragraph(vec![Span::plain(format!(
            "No function pairs met the {}% similarity threshold.",
            report.threshold_percent()
        ))])]);
        let path = export_file_path(workspace, "duplicates");
        pdf.save(&path)?;
        return Ok(path);
    }

    // One chapter (title + blocks) per similarity percentage, each on its own
    // page. Source locations link to the forge when one is known.
    let linker = SourceLinker::new(workspace);
    let chapters = build_duplicate_chapters(report, &linker);

    // The chapters start on page 3, each on its own page; compute where each one
    // lands so the table of contents (page 2) can point at it.
    let mut starts = Vec::with_capacity(chapters.len());
    let mut page = 3;
    for (_, blocks) in &chapters {
        starts.push(page);
        page += paginate(blocks, &pdf.fonts);
    }

    let toc_entries: Vec<(&str, bool)> = chapters
        .iter()
        .map(|(title, _)| (title.as_str(), false))
        .collect();
    let toc_extra = toc_page_count(&toc_entries, &pdf.fonts) - 1;
    starts.iter_mut().for_each(|start| *start += toc_extra);

    // Page 2 — table of contents (each entry links to its chapter).
    let toc_rows: Vec<(&str, usize, Option<TocIcon>)> = chapters
        .iter()
        .map(|(title, _)| title.as_str())
        .zip(starts.iter().copied())
        .map(|(title, start)| (title, start, None))
        .collect();
    pdf.new_page();
    pdf.draw_toc(&toc_rows);

    // Pages 3+ — one chapter per page.
    for (_, blocks) in &chapters {
        pdf.new_page();
        pdf.draw_blocks(blocks);
    }

    let path = export_file_path(workspace, "duplicates");
    pdf.save(&path)?;
    Ok(path)
}

/// Export a report of every open pull/merge request to `{repository}-pr.pdf`
/// in the workspace root. Unlike the other exports, the filename carries no
/// branch — the report covers the whole repository, not one branch.
///
/// `prs` is fetched from the forge by the caller.
///
/// - **Page 1 — pull request status.** The repository name, generation time,
///   and the open pull requests broken down by status: open, ready for
///   review, and conflicting.
/// - **Page 2 — table of contents.** One entry per open pull request, `#N
///   Title`, linking to its page.
/// - **Page 3 onward — one page per pull request** (more when it changes
///   many files or has many checks): its title linking to the forge, a table
///   of author, dates, branches, draft/conflict/CI status, comment count,
///   assignees, reviewers (with their review state), and labels, then the
///   changed files — full path, one per line, with additions in green and
///   deletions in red — every comment, oldest first, each body rendered
///   from its Markdown, and finally the CI checks, name
///   and coloured status aligned in a borderless two-column table.
/// - **Last chapter — changed files.** Every file changed by the open pull
///   requests, with its added and removed lines summed across all of them,
///   then a table of the total lines added and removed.
///   Left out when the forge returned no changed files.
///
/// A repository with no open pull requests still gets its status page,
/// followed by a short note instead of a table of contents and PR pages.
pub fn export_pr(workspace: &Path, prs: &[PullRequestDetail], model: &str) -> Result<PathBuf> {
    let repository = repository_display(workspace);
    let mut pdf = Pdf::new(&header_label(workspace), model)?;

    pdf.draw_pr_stats_page(&repository, prs);

    let path = export_pr_file_path(workspace);
    if prs.is_empty() {
        pdf.new_page();
        pdf.draw_blocks(&[Block::paragraph(vec![Span::plain(
            "No open pull requests.",
        )])]);
        pdf.save(&path)?;
        return Ok(path);
    }

    // One page (more when a pull request touches many files or has many
    // comments) per pull request; compute where each lands so the table of
    // contents (page 2) can point at it. The header (title + field table) is
    // a fixed height drawn ahead of the changed-files list, so the files are
    // paginated from however much room is left on that first page; the
    // comments follow from wherever the files left off.
    let titles: Vec<String> = prs
        .iter()
        .map(|pr| format!("#{} {}", pr.number, pr.title))
        .collect();
    let mut starts = Vec::with_capacity(prs.len());
    let mut page = 3;
    for pr in prs {
        starts.push(page);
        let header_height = pr_header_height_mm(pr, &pdf.fonts);
        let start_cursor = (CONTENT_TOP_MM - header_height).max(CONTENT_BOTTOM_MM);
        let (mut pages_for_pr, cursor_after_files) = paginate_from(
            &build_changed_file_blocks(&pr.files),
            &pdf.fonts,
            start_cursor,
        );
        let (comment_pages, cursor_after_comment) = paginate_from(
            &build_comment_blocks(&pr.comments),
            &pdf.fonts,
            cursor_after_files,
        );
        // The "Checks" heading, then either the checks table or the "No
        // checks reported." fallback line — mirroring `draw_check_section`.
        let (heading_pages, cursor_after_heading) = paginate_from(
            std::slice::from_ref(&checks_heading_block()),
            &pdf.fonts,
            cursor_after_comment,
        );
        let (rows_pages, _) = if pr.checks.is_empty() {
            paginate_from(
                std::slice::from_ref(&no_checks_block()),
                &pdf.fonts,
                cursor_after_heading,
            )
        } else {
            paginate_checks_rows(&pr.checks, cursor_after_heading)
        };
        // Each `paginate_*` counts the page it started on, already counted
        // by the previous section's last page — only pages beyond that are
        // new.
        pages_for_pr += (comment_pages - 1) + (heading_pages - 1) + (rows_pages - 1);
        page += pages_for_pr;
    }
    // The changed-files chapter follows the last pull request.
    let all_files = total_changed_files(prs);
    let mut files_start = page;

    let mut toc_entries: Vec<(&str, bool)> =
        titles.iter().map(|title| (title.as_str(), true)).collect();
    if !all_files.is_empty() {
        toc_entries.push((CHANGED_FILES_TITLE, false));
    }
    let toc_extra = toc_page_count(&toc_entries, &pdf.fonts) - 1;
    starts.iter_mut().for_each(|start| *start += toc_extra);
    files_start += toc_extra;

    let mut toc_rows: Vec<(&str, usize, Option<TocIcon>)> = titles
        .iter()
        .map(String::as_str)
        .zip(starts.iter().copied())
        .zip(prs.iter())
        .map(|((title, start), pr)| (title, start, Some(pr_toc_icon(pr))))
        .collect();
    if !all_files.is_empty() {
        toc_rows.push((CHANGED_FILES_TITLE, files_start, None));
    }
    pdf.new_page();
    pdf.draw_toc(&toc_rows);

    for pr in prs {
        pdf.new_page();
        pdf.draw_pr_detail_page(pr);
    }

    if !all_files.is_empty() {
        pdf.new_page();
        debug_assert_eq!(pdf.current_page(), files_start);
        pdf.draw_changed_files_chapter(&all_files);
    }

    pdf.save(&path)?;
    Ok(path)
}

/// The linked title heading (`#N Title`, linking to the forge) for a pull
/// request's detail page.
fn pr_title_block(pr: &PullRequestDetail) -> Block {
    detail_title_block(pr.number, &pr.title, &pr.url)
}

/// The linked title heading (`#N Title`, linking to the forge) for an
/// issue's detail page.
fn issue_title_block(issue: &IssueDetail) -> Block {
    detail_title_block(issue.number, &issue.title, &issue.url)
}

/// A detail page's title heading — `#N Title` in bold, clickable when the
/// entry has a `url` — shared by the pull request and issue reports.
fn detail_title_block(number: u64, title: &str, url: &str) -> Block {
    let title_size = BODY_SIZE + 3.5;
    Block {
        spans: vec![Span {
            text: format!("#{number} {title}"),
            bold: true,
            italic: false,
            color: None,
            link: None,
        }],
        size: title_size,
        indent_mm: 0.0,
        hanging_mm: 0.0,
        word_wrap: true,
        space_after_mm: title_size * 0.6 * PT_TO_MM,
        link: (!url.is_empty()).then(|| url.to_string()),
    }
}

/// A [`Pdf::draw_kv_table`] row's value: plain text for most rows; a URL for
/// a pull request's "Link" row, drawn brand-coloured and clickable; a URL
/// followed by plain text (for the stats page's "Oldest"/"Newest" rows — the
/// pull request's link, then its creation date); a count of added (green `+`)
/// or removed (red `-`) lines; or — for a pull request's
/// "Reviewers" row — the reviewer list itself, drawn with a status icon per
/// name instead of the review state spelled out.
#[derive(Clone, Debug, PartialEq, Eq)]
enum RowValue {
    Text(String),
    Link(String),
    LinkWithText(String, String),
    Added(u64),
    Removed(u64),
    Reviewers(Vec<PullRequestReviewer>),
}

/// A reviewer's status, reduced to the icon [`Pdf::draw_review_icon`] draws:
/// a green checkmark for an approval, a red "X" for a change request (or, on
/// GitLab, a still-outstanding review request), and a "?" for anything else —
/// a comment, a still-pending GitHub review request, or a dismissed review,
/// none of which are a meaningful verdict either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReviewIcon {
    Check,
    Cross,
    Question,
}

fn review_icon(state: &str) -> ReviewIcon {
    match state {
        "Approved" => ReviewIcon::Check,
        "Changes requested" | "Requested" => ReviewIcon::Cross,
        _ => ReviewIcon::Question,
    }
}

/// The icon [`Pdf::draw_toc`] draws after a table of contents entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TocIcon {
    Check,
    Cross,
    Skull,
}

/// A pull request's table of contents icon: a skull when it has merge
/// conflicts, a red "X" when it is a draft or its CI is failing (see
/// [`ci_passing`]), and a green checkmark otherwise (a `None`/unknown
/// mergeable state is not treated as a conflict).
fn pr_toc_icon(pr: &PullRequestDetail) -> TocIcon {
    if pr.conflicting == Some(true) {
        TocIcon::Skull
    } else if pr.draft || !ci_passing(pr) {
        TocIcon::Cross
    } else {
        TocIcon::Check
    }
}

/// The rows of a pull request's header table: author, dates, branch,
/// draft/conflict/CI status, comment count, assignees, reviewers (as a status
/// icon per name), and labels — whatever the forge returned. Each row carries
/// whether its value should render bold: `Draft`/`Conflicts` are bold when
/// `Yes`, and `CI` is bold when `No`, so a draft, a conflict, or a failing
/// check catches the eye.
/// The rows of the pull request export's page 1 status table: the
/// repository, generation time, the open/ready/conflicting counts, and — when
/// there is at least one open pull request with a known creation date — the
/// oldest and newest, each a clickable link to the pull request followed by
/// its creation date.
fn pr_stats_rows(repository: &str, prs: &[PullRequestDetail]) -> Vec<(String, RowValue, bool)> {
    let ready = prs.iter().filter(|pr| !pr.draft).count();
    let conflicts = prs.iter().filter(|pr| pr.conflicting == Some(true)).count();
    let mut rows = vec![
        (
            "Repository".to_string(),
            RowValue::Text(repository.to_string()),
            false,
        ),
        (
            "Generated".to_string(),
            RowValue::Text(format_timestamp()),
            false,
        ),
        (
            "Open".to_string(),
            RowValue::Text(prs.len().to_string()),
            false,
        ),
        (
            "Ready".to_string(),
            RowValue::Text(ready.to_string()),
            false,
        ),
        (
            "Conflicts".to_string(),
            RowValue::Text(conflicts.to_string()),
            false,
        ),
    ];
    let (oldest, newest) = oldest_and_newest(prs);
    rows.extend(oldest_and_newest_rows(
        prs.len(),
        oldest.map(|pr| (pr.url.as_str(), pr.created_at.as_str())),
        newest.map(|pr| (pr.url.as_str(), pr.created_at.as_str())),
    ));
    rows
}

/// The "Oldest" and "Newest" rows of a status page, each the entry's link
/// followed by its creation date. With exactly one open entry, "Oldest" and
/// "Newest" would be the same — showing it twice is redundant, so "Oldest"
/// is left empty rather than repeating "Newest". With none at all, both fall
/// back to "N/A" via [`link_or_na`].
fn oldest_and_newest_rows(
    count: usize,
    oldest: Option<(&str, &str)>,
    newest: Option<(&str, &str)>,
) -> [(String, RowValue, bool); 2] {
    let oldest_value = if count == 1 {
        RowValue::Text(String::new())
    } else {
        link_or_na(oldest)
    };
    [
        ("Oldest".to_string(), oldest_value, false),
        ("Newest".to_string(), link_or_na(newest), false),
    ]
}

/// A pull request or issue as an "Oldest"/"Newest" row value: its `(url,
/// created_at)` as a link and creation date, or `"N/A"` when there is none
/// (nothing open, or nothing with a known creation date).
fn link_or_na(entry: Option<(&str, &str)>) -> RowValue {
    match entry {
        Some((url, created_at)) => RowValue::LinkWithText(url.to_string(), created_at.to_string()),
        None => RowValue::Text("N/A".to_string()),
    }
}

/// The oldest and newest pull request by `created_at` — see
/// [`oldest_and_newest_by`].
fn oldest_and_newest(
    prs: &[PullRequestDetail],
) -> (Option<&PullRequestDetail>, Option<&PullRequestDetail>) {
    oldest_and_newest_by(prs, |pr| &pr.created_at)
}

/// The oldest and newest entry by the `created_at` string each yields (an
/// ISO-ish `YYYY-MM-DD HH:MM:SS`, which sorts lexicographically) — `None`
/// for either when no entry has a known (non-empty) creation date. The same
/// entry is returned for both when there is only one.
fn oldest_and_newest_by<T>(
    entries: &[T],
    created_at: impl Fn(&T) -> &str,
) -> (Option<&T>, Option<&T>) {
    let mut oldest: Option<&T> = None;
    let mut newest: Option<&T> = None;
    for entry in entries {
        let created = created_at(entry);
        if created.is_empty() {
            continue;
        }
        if oldest.is_none_or(|current| created < created_at(current)) {
            oldest = Some(entry);
        }
        if newest.is_none_or(|current| created > created_at(current)) {
            newest = Some(entry);
        }
    }
    (oldest, newest)
}

/// Whether a pull request's CI is passing: `false` when at least one check's
/// bucket is `"fail"`. Pending/running checks, skipped/cancelled ones, and no
/// checks at all (nothing configured) are not treated as a failure — only an
/// actual failing check flips this to `false`.
fn ci_passing(pr: &PullRequestDetail) -> bool {
    !pr.checks.iter().any(|check| check.bucket == "fail")
}

fn pr_header_rows(pr: &PullRequestDetail) -> Vec<(String, RowValue, bool)> {
    let conflicts = match pr.conflicting {
        Some(true) => "Yes",
        Some(false) => "No",
        None => "Unknown",
    };
    let draft = if pr.draft { "Yes" } else { "No" };
    let ci = if ci_passing(pr) { "Yes" } else { "No" };
    vec![
        (
            "Author".to_string(),
            RowValue::Text(non_empty(pr.author.clone(), "unknown")),
            false,
        ),
        ("Link".to_string(), RowValue::Link(pr.url.clone()), false),
        (
            "Created".to_string(),
            RowValue::Text(non_empty(pr.created_at.clone(), "unknown")),
            false,
        ),
        (
            "Updated".to_string(),
            RowValue::Text(non_empty(pr.updated_at.clone(), "unknown")),
            false,
        ),
        ("Branch".to_string(), RowValue::Text(pr.head.clone()), false),
        (
            "Draft".to_string(),
            RowValue::Text(draft.to_string()),
            draft == "Yes",
        ),
        (
            "Conflicts".to_string(),
            RowValue::Text(conflicts.to_string()),
            conflicts == "Yes",
        ),
        ("CI".to_string(), RowValue::Text(ci.to_string()), ci == "No"),
        (
            "Comments".to_string(),
            RowValue::Text(pr.comment_count.to_string()),
            false,
        ),
        (
            "Assignees".to_string(),
            RowValue::Text(list_or_none(&pr.assignees)),
            false,
        ),
        (
            "Reviewers".to_string(),
            RowValue::Reviewers(pr.reviewers.clone()),
            false,
        ),
        (
            "Labels".to_string(),
            RowValue::Text(list_or_none(&pr.labels)),
            false,
        ),
    ]
}

/// The vertical space (mm) a pull request page's fixed header — the title
/// heading plus the field table — occupies, before the changed-files list
/// starts. Mirrors [`Pdf::draw_pr_detail_page`]'s layout exactly, so the
/// table of contents can compute accurate page numbers without drawing.
fn pr_header_height_mm(pr: &PullRequestDetail, fonts: &DocFonts) -> f32 {
    detail_header_height_mm(&pr_title_block(pr), pr_header_rows(pr).len(), fonts)
}

/// The vertical space (mm) an issue page's fixed header — the title heading
/// plus the field table — occupies, before the description starts. Mirrors
/// [`Pdf::draw_issue_detail_page`]'s layout exactly, so the table of
/// contents can compute accurate page numbers without drawing.
fn issue_header_height_mm(issue: &IssueDetail, fonts: &DocFonts) -> f32 {
    detail_header_height_mm(
        &issue_title_block(issue),
        issue_header_rows(issue).len(),
        fonts,
    )
}

/// The height (mm) of a detail page's `title` heading (however many lines it
/// wraps to) followed by a [`Pdf::draw_kv_table`] of `row_count` rows.
fn detail_header_height_mm(title: &Block, row_count: usize, fonts: &DocFonts) -> f32 {
    let title_line_height = title.size * 1.35 * PT_TO_MM;
    let title_lines = wrap_block(title, fonts).len() as f32;
    let title_height = title_lines * title_line_height + title.space_after_mm;

    let row_height = BODY_SIZE * 1.9 * PT_TO_MM;
    let table_height = row_count as f32 * row_height + 8.0;

    title_height + table_height
}

/// Extra breathing room (mm), on top of a block's normal trailing gap, left
/// after the last block of a detail page section — so the section that
/// follows doesn't crowd it. Added to the last block's `space_after_mm` so
/// both the real draw (`draw_blocks`) and the table of contents' page-count
/// simulation (`paginate_from`, which also sums `space_after_mm`) account for
/// it identically.
const SECTION_GAP_MM: f32 = 6.0;

/// The title of the pull request report's last chapter, in the table of
/// contents and as its heading.
const CHANGED_FILES_TITLE: &str = "Changed Files";

/// Every file changed by `prs`, sorted by path, with its added and removed
/// lines summed across all of the pull requests that change it.
fn total_changed_files(prs: &[PullRequestDetail]) -> Vec<ChangedFile> {
    let mut totals: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for file in prs.iter().flat_map(|pr| &pr.files) {
        let (additions, deletions) = totals.entry(&file.path).or_default();
        *additions += file.additions;
        *deletions += file.deletions;
    }
    totals
        .into_iter()
        .map(|(path, (additions, deletions))| ChangedFile {
            path: path.to_string(),
            additions,
            deletions,
        })
        .collect()
}

/// The rows of the table closing the changed-files chapter: the lines added
/// and removed across all of `files`.
fn changed_lines_rows(files: &[ChangedFile]) -> Vec<(String, RowValue, bool)> {
    vec![
        (
            "Total lines added".to_string(),
            RowValue::Added(files.iter().map(|file| file.additions).sum()),
            false,
        ),
        (
            "Total lines removed".to_string(),
            RowValue::Removed(files.iter().map(|file| file.deletions).sum()),
            false,
        ),
    ]
}

/// One line per changed file: its full path, then its added-line count in
/// green and removed-line count in red. Empty when the forge did not return a
/// diff (GitLab's merge-request list endpoint never does).
fn build_changed_file_blocks(files: &[ChangedFile]) -> Vec<Block> {
    let mut blocks: Vec<Block> = files
        .iter()
        .map(|file| Block {
            spans: vec![
                Span::plain(format!("{}  ", file.path)),
                Span {
                    text: format!("+{}", file.additions),
                    bold: false,
                    italic: false,
                    color: Some(STATUS_GREEN),
                    link: None,
                },
                Span::plain("  "),
                Span {
                    text: format!("-{}", file.deletions),
                    bold: false,
                    italic: false,
                    color: Some(STATUS_RED),
                    link: None,
                },
            ],
            size: BODY_SIZE,
            indent_mm: 0.0,
            hanging_mm: 4.0,
            word_wrap: false,
            space_after_mm: BODY_SIZE * 0.25 * PT_TO_MM,
            link: None,
        })
        .collect();
    if let Some(last) = blocks.last_mut() {
        last.space_after_mm += SECTION_GAP_MM;
    }
    blocks
}

/// A CI check's colour and label, from its `gh pr checks --json bucket`
/// category (GitLab job statuses are folded onto the same categories by
/// `git::forge::gitlab_job_bucket` before reaching here, so this stays
/// forge-agnostic). Anything unrecognised — including GitLab statuses with
/// no clean mapping — renders as a neutral "UNKNOWN" in grid grey rather than
/// guessing at pass or fail.
fn check_status_style(bucket: &str) -> (&'static str, (f32, f32, f32)) {
    match bucket {
        "pass" => ("PASS", STATUS_GREEN),
        "fail" => ("FAIL", STATUS_RED),
        "pending" => ("PENDING", STATUS_AMBER),
        "skipping" => ("SKIPPED", GRID_COLOR),
        "cancel" => ("CANCELLED", GRID_COLOR),
        _ => ("UNKNOWN", GRID_COLOR),
    }
}

/// The bold "Checks" label that precedes the pull request report's final
/// section, whether it renders as the checks table or (when the forge
/// reported none) the "No checks reported." fallback line.
fn checks_heading_block() -> Block {
    section_heading_block("Checks")
}

/// A bold body-sized label introducing a detail page section (the pull
/// request report's "Checks", the issue report's "Description", both
/// reports' "Comments").
fn section_heading_block(text: &str) -> Block {
    Block {
        spans: vec![Span {
            text: text.to_string(),
            bold: true,
            italic: false,
            color: None,
            link: None,
        }],
        size: BODY_SIZE,
        indent_mm: 0.0,
        hanging_mm: 0.0,
        word_wrap: true,
        space_after_mm: BODY_SIZE * 0.5 * PT_TO_MM,
        link: None,
    }
}

/// The "No checks reported." line standing in for the checks table when the
/// forge returned none — matching the "No comments." line of the comments
/// section.
fn no_checks_block() -> Block {
    Block::paragraph(vec![Span::plain("No checks reported.")])
}

/// The row height (mm) of the checks table, matching the field table's own
/// row rhythm (`draw_kv_table`) so every tabular section in the report reads
/// at the same scale.
const CHECKS_ROW_HEIGHT_MM: f32 = BODY_SIZE * 1.9 * PT_TO_MM;

/// The checks table's column divider (mm): the margin plus the widest check
/// name plus a gap, so every row's status lines up regardless of how long
/// its name is — capped so an unusually long name can't squeeze the status
/// column (its widest label, "CANCELLED") off the page.
fn checks_divider_mm(checks: &[PullRequestCheck], fonts: &DocFonts) -> f32 {
    let x0 = MARGIN_MM;
    let x1 = PAGE_WIDTH_MM - MARGIN_MM;
    let name_width = checks
        .iter()
        .map(|check| fonts.text_width_mm(&check.name, false, false, BODY_SIZE))
        .fold(0.0_f32, f32::max);
    (x0 + name_width + 10.0).min(x1 - 30.0)
}

/// Simulate [`Pdf::draw_checks_rows`]'s page-break logic exactly (one row
/// per check, breaking to a fresh page whenever a row would run past the
/// bottom margin), so the table of contents can compute accurate page
/// numbers without drawing. Returns the page count and the cursor position
/// after the last row.
fn paginate_checks_rows(checks: &[PullRequestCheck], start_cursor_y: f32) -> (usize, f32) {
    let mut pages = 1;
    let mut cursor_y = start_cursor_y;
    for _ in checks {
        if cursor_y - CHECKS_ROW_HEIGHT_MM < CONTENT_BOTTOM_MM {
            pages += 1;
            cursor_y = CONTENT_TOP_MM;
        }
        cursor_y -= CHECKS_ROW_HEIGHT_MM;
    }
    if !checks.is_empty() {
        cursor_y -= 8.0;
    }
    (pages, cursor_y)
}

/// The trailing gap (mm) after each Authors-table row, matching the
/// changed-files list's per-line rhythm.
const AUTHOR_ROW_GAP_MM: f32 = BODY_SIZE * 0.25 * PT_TO_MM;

fn list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".to_string()
    } else {
        items.join(", ")
    }
}

/// The "Comments" section of a pull request's or issue's detail page: the
/// bold heading, then every comment, oldest first — a header line with the
/// author in bold and the date, then the body rendered from its Markdown like
/// an issue's description — or a "No comments." line when there are none.
/// The section flows across pages like any other blocks; its last block
/// carries the extra gap ahead of whatever follows.
fn build_comment_blocks(comments: &[IssueComment]) -> Vec<Block> {
    let mut blocks = vec![section_heading_block("Comments")];
    if comments.is_empty() {
        blocks.push(Block::paragraph(vec![Span::plain("No comments.")]));
    }
    for (index, comment) in comments.iter().enumerate() {
        if index > 0
            && let Some(last) = blocks.last_mut()
        {
            last.space_after_mm += SECTION_GAP_MM;
        }
        blocks.push(Block {
            spans: vec![
                Span {
                    text: comment.author.clone(),
                    bold: true,
                    italic: false,
                    color: None,
                    link: None,
                },
                Span {
                    text: format!("  {}", comment.date),
                    bold: false,
                    italic: false,
                    color: Some(GRID_COLOR),
                    link: None,
                },
            ],
            size: BODY_SIZE,
            indent_mm: 0.0,
            hanging_mm: 0.0,
            word_wrap: true,
            space_after_mm: BODY_SIZE * 0.25 * PT_TO_MM,
            link: None,
        });
        if comment.body.trim().is_empty() {
            continue;
        }
        let mut tree = parse_markdown(&comment.body);
        resolve_reference_links(&mut tree);
        if let Node::Root(root) = &tree {
            render_block_nodes(&root.children, 0, &mut blocks);
        }
    }
    if let Some(last) = blocks.last_mut() {
        last.space_after_mm += SECTION_GAP_MM;
    }
    blocks
}

/// Export a report of every open issue to a PDF in the workspace root as
/// `{repository}-issue.pdf`. `issues` is fetched from the forge by the
/// caller.
///
/// - **Page 1 — issue status.** The repository name, generation time, and
///   the open issues broken down by status: open, assigned, and unassigned,
///   then the oldest and newest.
/// - **Page 2 — table of contents.** One entry per open issue, `#N Title`,
///   linking to its page.
/// - **Page 3 onward — one page per issue** (more when its description is
///   long): its title linking to the forge, a table of author, link, dates,
///   milestone, comment count, assignees, and labels, then the description
///   rendered from its Markdown, and finally every comment, oldest first,
///   each body rendered from its Markdown too.
///
/// A repository with no open issues still gets its status page, followed by
/// a short note instead of a table of contents and issue pages.
pub fn export_issue(workspace: &Path, issues: &[IssueDetail], model: &str) -> Result<PathBuf> {
    let repository = repository_display(workspace);
    let mut pdf = Pdf::new(&header_label(workspace), model)?;

    pdf.draw_issue_stats_page(&repository, issues);

    let path = export_issue_file_path(workspace);
    if issues.is_empty() {
        pdf.new_page();
        pdf.draw_blocks(&[Block::paragraph(vec![Span::plain("No open issues.")])]);
        pdf.save(&path)?;
        return Ok(path);
    }

    // One page (more when an issue has a long description or many comments)
    // per issue; compute where each lands so the table of contents (page 2)
    // can point at it. The header (title + field table) is a fixed height
    // drawn ahead of the description, so the description is paginated from
    // however much room is left on that first page; the comments follow from
    // wherever the description left off.
    let titles: Vec<String> = issues
        .iter()
        .map(|issue| format!("#{} {}", issue.number, issue.title))
        .collect();
    let mut starts = Vec::with_capacity(issues.len());
    let mut page = 3;
    for issue in issues {
        starts.push(page);
        let header_height = issue_header_height_mm(issue, &pdf.fonts);
        let start_cursor = (CONTENT_TOP_MM - header_height).max(CONTENT_BOTTOM_MM);
        let (description_pages, cursor_after_description) = paginate_from(
            &build_issue_description_blocks(issue),
            &pdf.fonts,
            start_cursor,
        );
        let (comment_pages, _) = paginate_from(
            &build_comment_blocks(&issue.comments),
            &pdf.fonts,
            cursor_after_description,
        );
        page += description_pages + comment_pages - 1;
    }

    let toc_entries: Vec<(&str, bool)> =
        titles.iter().map(|title| (title.as_str(), false)).collect();
    let toc_extra = toc_page_count(&toc_entries, &pdf.fonts) - 1;
    starts.iter_mut().for_each(|start| *start += toc_extra);

    let toc_rows: Vec<(&str, usize, Option<TocIcon>)> = titles
        .iter()
        .map(String::as_str)
        .zip(starts.iter().copied())
        .map(|(title, start)| (title, start, None))
        .collect();
    pdf.new_page();
    pdf.draw_toc(&toc_rows);

    for issue in issues {
        pdf.new_page();
        pdf.draw_issue_detail_page(issue);
    }

    pdf.save(&path)?;
    Ok(path)
}

/// The rows of the issue export's page 1 status table: the repository,
/// generation time, the open/assigned/unassigned counts, and — when there is
/// at least one open issue with a known creation date — the oldest and
/// newest, each a clickable link to the issue followed by its creation date.
fn issue_stats_rows(repository: &str, issues: &[IssueDetail]) -> Vec<(String, RowValue, bool)> {
    let assigned = issues
        .iter()
        .filter(|issue| !issue.assignees.is_empty())
        .count();
    let mut rows = vec![
        (
            "Repository".to_string(),
            RowValue::Text(repository.to_string()),
            false,
        ),
        (
            "Generated".to_string(),
            RowValue::Text(format_timestamp()),
            false,
        ),
        (
            "Open".to_string(),
            RowValue::Text(issues.len().to_string()),
            false,
        ),
        (
            "Assigned".to_string(),
            RowValue::Text(assigned.to_string()),
            false,
        ),
        (
            "Unassigned".to_string(),
            RowValue::Text((issues.len() - assigned).to_string()),
            false,
        ),
    ];
    let (oldest, newest) = oldest_and_newest_by(issues, |issue| &issue.created_at);
    rows.extend(oldest_and_newest_rows(
        issues.len(),
        oldest.map(|issue| (issue.url.as_str(), issue.created_at.as_str())),
        newest.map(|issue| (issue.url.as_str(), issue.created_at.as_str())),
    ));
    rows
}

/// The rows of an issue's header table: author, link, dates, milestone,
/// comment count, assignees, and labels — whatever the forge returned. The
/// `Assignees` value is bold when the issue has none, so an unassigned issue
/// catches the eye.
fn issue_header_rows(issue: &IssueDetail) -> Vec<(String, RowValue, bool)> {
    vec![
        (
            "Author".to_string(),
            RowValue::Text(non_empty(issue.author.clone(), "unknown")),
            false,
        ),
        ("Link".to_string(), RowValue::Link(issue.url.clone()), false),
        (
            "Created".to_string(),
            RowValue::Text(non_empty(issue.created_at.clone(), "unknown")),
            false,
        ),
        (
            "Updated".to_string(),
            RowValue::Text(non_empty(issue.updated_at.clone(), "unknown")),
            false,
        ),
        (
            "Milestone".to_string(),
            RowValue::Text(non_empty(issue.milestone.clone(), "none")),
            false,
        ),
        (
            "Comments".to_string(),
            RowValue::Text(issue.comment_count.to_string()),
            false,
        ),
        (
            "Assignees".to_string(),
            RowValue::Text(list_or_none(&issue.assignees)),
            issue.assignees.is_empty(),
        ),
        (
            "Labels".to_string(),
            RowValue::Text(list_or_none(&issue.labels)),
            false,
        ),
    ]
}

/// The issue page's "Description" section: the bold heading, then the
/// issue's body rendered from its Markdown (headings, emphasis, lists, code
/// blocks, quotes, and tables, like the review export) — or a "No
/// description." line when it has none. The last block carries the extra
/// gap ahead of the comments, as the changed-files list does.
fn build_issue_description_blocks(issue: &IssueDetail) -> Vec<Block> {
    let mut blocks = vec![section_heading_block("Description")];
    if issue.body.trim().is_empty() {
        blocks.push(Block::paragraph(vec![Span::plain("No description.")]));
    } else {
        let mut tree = parse_markdown(&issue.body);
        resolve_reference_links(&mut tree);
        if let Node::Root(root) = &tree {
            render_block_nodes(&root.children, 0, &mut blocks);
        }
    }
    if let Some(last) = blocks.last_mut() {
        last.space_after_mm += SECTION_GAP_MM;
    }
    blocks
}

/// `{repository}-issue.pdf` in the workspace root — no branch, like the pr
/// export, since the report covers every open issue in the repository, not
/// one branch.
fn export_issue_file_path(workspace: &Path) -> PathBuf {
    let repository = non_empty(sanitize(&repository_display(workspace)), "workspace");
    workspace.join(format!("{repository}-issue.pdf"))
}

/// `{repository}-pr.pdf` in the workspace root — no branch, since the report
/// covers every open pull request in the repository, not one branch.
fn export_pr_file_path(workspace: &Path) -> PathBuf {
    let repository = non_empty(sanitize(&repository_display(workspace)), "workspace");
    workspace.join(format!("{repository}-pr.pdf"))
}

/// `{repository}-statistics.pdf` in the workspace root — no branch, like the
/// pr export, since the activity history covers the whole repository, not one
/// branch.
fn export_statistics_file_path(workspace: &Path) -> PathBuf {
    let repository = non_empty(sanitize(&repository_display(workspace)), "workspace");
    workspace.join(format!("{repository}-statistics.pdf"))
}

/// Export the persistent, cross-session activity history to a PDF: a
/// **Total** page (**Repository Activity** and **Token Usage** tables), a
/// two-layer table of contents (years with their months nested beneath), an
/// all-time **Activity** heatmap and **Authors** breakdown, then one section
/// per calendar year — newest first — with that year's totals, heatmap,
/// monthly token bar chart, and Authors, followed by one page per month
/// ("July, 2026") with the month's totals, heatmap, and Authors, and finally
/// an **Author Details** appendix with one page per commit author. `total`
/// aggregates every workspace's turn log instead of just this one; commit
/// history (and so every Authors breakdown and the appendix) is only merged
/// in for the single-workspace report.
pub fn export_statistics(workspace: &Path, model: &str, total: bool) -> Result<PathBuf> {
    let records = if total {
        crate::activity_log::read_all_workspaces_activity()
    } else {
        crate::activity_log::read_activity(workspace)
    };
    let mut summary = crate::activity_log::summarize(&records);
    let commits = if total {
        Vec::new()
    } else {
        crate::git::commit_history(workspace)
    };
    if !total {
        crate::activity_log::merge_commit_history(&mut summary, &commits);
    }
    // Newest first — years, and the months within each year.
    let mut years = crate::activity_log::year_breakdown(&summary);
    years.reverse();
    for year in &mut years {
        year.months.reverse();
    }

    // The table of contents' entries (label, indent): the fixed sections,
    // then each year with its months nested beneath.
    let mut toc: Vec<(String, f32)> = vec![("Activity".to_string(), 0.0)];
    if !summary.by_author.is_empty() {
        toc.push(("Authors".to_string(), 0.0));
    }
    for year in &years {
        toc.push((year.year.to_string(), 0.0));
        for &(month, _) in &year.months {
            toc.push((
                format!("{}, {}", MONTH_NAMES[(month - 1) as usize], year.year),
                6.0,
            ));
        }
    }
    if !summary.by_author.is_empty() {
        toc.push(("Author Details".to_string(), 0.0));
    }

    // Sections flow across pages (long Authors lists, variable month pages),
    // so the table of contents' page numbers come from rendering twice: the
    // first pass draws with placeholder numbers and records where each entry
    // actually lands, the second draws the real thing. The layout is
    // identical in both passes — page numbers only change the digits drawn in
    // the contents' right column.
    let (_, entry_pages) = render_statistics(
        workspace, model, total, &summary, &commits, &years, &toc, None,
    )?;
    let (pdf, _) = render_statistics(
        workspace,
        model,
        total,
        &summary,
        &commits,
        &years,
        &toc,
        Some(&entry_pages),
    )?;

    let path = export_statistics_file_path(workspace);
    pdf.save(&path)?;
    Ok(path)
}

/// One full rendering pass of the statistics PDF (see [`export_statistics`]).
/// `entry_pages` is `None` on the first, measuring pass (the table of
/// contents shows placeholder numbers) and the recorded numbers on the
/// second. Returns the built document and the page each table-of-contents
/// entry starts on, in `toc` order.
#[allow(clippy::too_many_arguments)]
fn render_statistics(
    workspace: &Path,
    model: &str,
    total: bool,
    summary: &crate::activity_log::ActivitySummary,
    commits: &[crate::git::CommitStat],
    years: &[crate::activity_log::YearSummary],
    toc: &[(String, f32)],
    entry_pages: Option<&[usize]>,
) -> Result<(Pdf, Vec<usize>)> {
    let total_llm_ms: u64 = summary.per_day.values().map(|d| d.llm_ms).sum();
    let total_tool_ms: u64 = summary.per_day.values().map(|d| d.tool_ms).sum();
    let max_tokens = summary
        .per_day
        .values()
        .map(|d| d.tokens)
        .max()
        .unwrap_or(0);
    let today = crate::activity_log::today();

    // The header band reads `{repository}-statistics` — no branch, matching
    // the repository-wide file name, since the history covers the whole
    // repository rather than one branch.
    let header = format!("{}-statistics", repository_display(workspace));
    let mut pdf = Pdf::new(&header, model)?;

    // Page 1 — Total: Repository Activity, then Token Usage.
    pdf.draw_block(&heading(
        if total {
            "Total (all workspaces)"
        } else {
            "Total"
        },
        BODY_SIZE + 5.0,
    ));
    pdf.draw_block(&heading("Repository Activity", BODY_SIZE + 2.0));
    pdf.draw_kv_table(&[
        (
            "Total commits".to_string(),
            RowValue::Text(summary.total_commits.to_string()),
            false,
        ),
        (
            "Days active".to_string(),
            RowValue::Text(summary.days_active.to_string()),
            false,
        ),
        (
            "Current streak".to_string(),
            RowValue::Text(format!(
                "{} day{}",
                summary.current_streak,
                if summary.current_streak == 1 { "" } else { "s" }
            )),
            true,
        ),
        (
            "Longest streak".to_string(),
            RowValue::Text(format!(
                "{} day{}",
                summary.longest_streak,
                if summary.longest_streak == 1 { "" } else { "s" }
            )),
            true,
        ),
    ]);
    pdf.draw_block(&heading("Token Usage", BODY_SIZE + 2.0));
    pdf.draw_kv_table(&[
        (
            "Total sessions".to_string(),
            RowValue::Text(summary.total_sessions.to_string()),
            false,
        ),
        (
            "Total turns".to_string(),
            RowValue::Text(summary.total_turns.to_string()),
            false,
        ),
        (
            "Total tokens".to_string(),
            RowValue::Text(summary.total_tokens.to_string()),
            false,
        ),
        (
            "LLM time".to_string(),
            RowValue::Text(crate::stats::format_duration(
                std::time::Duration::from_millis(total_llm_ms),
            )),
            false,
        ),
        (
            "Tool time".to_string(),
            RowValue::Text(crate::stats::format_duration(
                std::time::Duration::from_millis(total_tool_ms),
            )),
            false,
        ),
    ]);

    // Page 2 onward — the table of contents.
    let placeholder = vec![1; toc.len()];
    pdf.new_page();
    pdf.draw_toc_nested(toc, entry_pages.unwrap_or(&placeholder));

    let mut recorded = Vec::with_capacity(toc.len());

    // All-time activity heatmap.
    pdf.new_page();
    recorded.push(pdf.current_page());
    pdf.draw_activity_heatmap(summary);

    // All-time Authors.
    if !summary.by_author.is_empty() {
        pdf.new_page();
        recorded.push(pdf.current_page());
        pdf.draw_by_author_table(&summary.by_author, BODY_SIZE + 5.0);
    }

    // One section per year (newest first): the year's totals, heatmap,
    // monthly token bar chart, and Authors — then one page per month.
    for year in years {
        let year_first = days_from_civil(year.year, 1, 1).max(0) as u64;
        let year_last = (days_from_civil(year.year + 1, 1, 1) - 1).max(0) as u64;

        pdf.new_page();
        recorded.push(pdf.current_page());
        pdf.draw_block(&heading(&year.year.to_string(), BODY_SIZE + 5.0));
        pdf.draw_block(&heading("Yearly Total", BODY_SIZE + 2.0));
        pdf.draw_kv_table(&[
            (
                "Tokens".to_string(),
                RowValue::Text(year.tokens.to_string()),
                false,
            ),
            (
                "Commits".to_string(),
                RowValue::Text(year.commits.to_string()),
                false,
            ),
        ]);
        pdf.draw_block(&heading("Activity", BODY_SIZE + 2.0));
        pdf.draw_range_heatmap(summary, year_first, year_last.min(today), max_tokens);
        // The year's monthly token usage, chronological left to right (the
        // months list itself is newest first for the pages below).
        let month_buckets: Vec<BucketTotals> = year
            .months
            .iter()
            .rev()
            .map(|(month, totals)| BucketTotals {
                label: format!("{:04}-{:02}", year.year, month),
                tokens: totals.tokens,
            })
            .collect();
        pdf.draw_monthly_bar_chart(&month_buckets);
        let year_authors = crate::activity_log::authors_in_range(commits, year_first, year_last);
        if !year_authors.is_empty() {
            pdf.draw_by_author_table(&year_authors, BODY_SIZE + 2.0);
        }

        // One page per month, newest first.
        for &(month, totals) in &year.months {
            let (month_first, month_last) = month_day_range(year.year, month);

            pdf.new_page();
            recorded.push(pdf.current_page());
            pdf.draw_block(&heading(
                &format!("{}, {}", MONTH_NAMES[(month - 1) as usize], year.year),
                BODY_SIZE + 5.0,
            ));
            pdf.draw_kv_table(&[
                (
                    "Tokens".to_string(),
                    RowValue::Text(totals.tokens.to_string()),
                    false,
                ),
                (
                    "Commits".to_string(),
                    RowValue::Text(totals.commits.to_string()),
                    false,
                ),
            ]);
            pdf.draw_block(&heading("Activity", BODY_SIZE + 2.0));
            pdf.draw_range_heatmap(summary, month_first, month_last.min(today), max_tokens);
            let month_authors =
                crate::activity_log::authors_in_range(commits, month_first, month_last);
            if !month_authors.is_empty() {
                pdf.draw_by_author_table(&month_authors, BODY_SIZE + 2.0);
            }
        }
    }

    // Appendix — one page per commit author: their totals, then a yearly
    // commit breakdown, mirroring the review/auto-review appendix pattern of
    // one entry per item rather than a single combined page.
    for (index, author) in summary.by_author.iter().enumerate() {
        pdf.new_page();
        if index == 0 {
            recorded.push(pdf.current_page());
        }
        pdf.draw_author_appendix_page(author);
    }

    Ok((pdf, recorded))
}

/// One month's token total, a bar of the monthly token usage chart.
struct BucketTotals {
    label: String,
    tokens: usize,
}

/// Resolves source locations to forge (GitHub/GitLab) web URLs. Built once per
/// export: the forge web base, the ref to link at, and the workspace's path
/// relative to the repository root (so locations relative to the scan root map
/// to repository-relative paths).
struct SourceLinker {
    forge: Option<ForgeWeb>,
    git_ref: String,
    /// The workspace relative to the git root, forward-slashed, with a trailing
    /// `/` (empty when the workspace is the git root).
    prefix: String,
}

impl SourceLinker {
    fn new(workspace: &Path) -> Self {
        let git_root = discover_git_root(workspace);
        let forge = git_root.as_deref().and_then(forge_web_from_origin);
        // Link at the current branch; `HEAD` (the default branch on both forges)
        // when not on one.
        let git_ref = workspace_branch_name(workspace)
            .filter(|branch| !branch.is_empty())
            .unwrap_or_else(|| "HEAD".to_string());
        let prefix = git_root
            .as_deref()
            .and_then(|root| workspace.strip_prefix(root).ok())
            .map(|relative| {
                let text = relative.to_string_lossy().replace('\\', "/");
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{text}/")
                }
            })
            .unwrap_or_default();
        SourceLinker {
            forge,
            git_ref,
            prefix,
        }
    }

    /// The forge URL for a scan-root-relative location, or `None` when there is
    /// no recognised forge.
    fn url(&self, location: &FunctionLocation) -> Option<String> {
        let forge = self.forge.as_ref()?;
        let path = format!(
            "{}{}",
            self.prefix,
            location.path.to_string_lossy().replace('\\', "/")
        );
        Some(forge.blob_url(&self.git_ref, &path, location.start_line, location.end_line))
    }
}

/// Group a report's pairs (already sorted most-similar first, so equal
/// percentages are contiguous) into `(title, blocks)` chapters — one per
/// distinct similarity percentage. Each chapter opens with its `{n}% similar`
/// heading, then per pair a `a <-> b` sub-heading and the two source-location
/// lines (`path:start–end`, linked to the forge when available).
fn build_duplicate_chapters(
    report: &DuplicatesReport,
    linker: &SourceLinker,
) -> Vec<(String, Vec<Block>)> {
    let mut chapters: Vec<(String, Vec<Block>)> = Vec::new();
    for pair in &report.pairs {
        let title = format!("{}% similar", pair.percent());
        if chapters.last().is_none_or(|(last, _)| last != &title) {
            let heading = heading(&title, BODY_SIZE + 3.5);
            chapters.push((title, vec![heading]));
        }
        let blocks = &mut chapters.last_mut().expect("chapter pushed above").1;
        blocks.push(heading(
            &format!("{}  <->  {}", pair.a.name, pair.b.name),
            BODY_SIZE + 1.0,
        ));
        blocks.push(location_block(&pair.a, linker));
        blocks.push(location_block(&pair.b, linker));
    }
    chapters
}

/// A single source-location line: `path:start–end` (a single line number when
/// the range is one line), drawn in the brand colour and linked to the forge
/// when `linker` resolves a URL, otherwise plain text.
fn location_block(location: &FunctionLocation, linker: &SourceLinker) -> Block {
    let range = if location.start_line == location.end_line {
        location.start_line.to_string()
    } else {
        format!("{}–{}", location.start_line, location.end_line)
    };
    let text = format!("{}:{}", location.path.display(), range);
    let url = linker.url(location);
    Block {
        spans: vec![Span {
            text,
            bold: false,
            italic: false,
            color: url.as_ref().map(|_| BRAND_COLOR),
            link: None,
        }],
        size: BODY_SIZE,
        indent_mm: 0.0,
        hanging_mm: 0.0,
        word_wrap: false,
        space_after_mm: BODY_SIZE * 0.25 * PT_TO_MM,
        link: url,
    }
}

/// The `{repository}-{branch}` shown in the page header band, using the real
/// (unsanitized) names.
fn header_label(workspace: &Path) -> String {
    format!(
        "{}-{}",
        repository_display(workspace),
        branch_display(workspace)
    )
}

/// `{repository}-{branch}-{kind}.pdf` in the workspace root, with the names
/// sanitized for use in a filename.
fn export_file_path(workspace: &Path, kind: &str) -> PathBuf {
    let repository = non_empty(sanitize(&repository_display(workspace)), "workspace");
    let branch = non_empty(sanitize(&branch_display(workspace)), "nobranch");
    workspace.join(format!("{repository}-{branch}-{kind}.pdf"))
}

/// The repository name, for display. Taken from the `origin` remote (so a repo
/// cloned into a differently named directory still exports under its own name),
/// falling back to the Git root — else the workspace — directory name.
pub(crate) fn repository_display(workspace: &Path) -> String {
    let root = discover_git_root(workspace).unwrap_or_else(|| workspace.to_path_buf());
    let name = git_repository_name(&root).unwrap_or_else(|| {
        root.file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default()
    });
    non_empty(name, "workspace")
}

/// The current branch name, for display (`nobranch` when not on one).
pub(crate) fn branch_display(workspace: &Path) -> String {
    non_empty(
        workspace_branch_name(workspace).unwrap_or_default(),
        "nobranch",
    )
}

fn non_empty(value: String, fallback: &str) -> String {
    if value.is_empty() {
        fallback.to_string()
    } else {
        value
    }
}

/// Make a string safe for a filename: keep alphanumerics, `-`, `_`, and `.`;
/// turn everything else (including the `/` in `feature/x`) into `-`, and
/// collapse runs of `-`.
pub(crate) fn sanitize(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

// --- Markdown -> blocks ---

/// A top-level section of the review report (a category), with its rendered
/// blocks and the number of entries (list items) it contains.
struct Section {
    title: String,
    blocks: Vec<Block>,
    entry_count: usize,
}

/// Split the report Markdown into sections at its top-most heading level — for
/// the auto review report that is each `## Category`. Content before the first
/// such heading (or a report with no headings) becomes a single section.
fn parse_sections(markdown: &str) -> Vec<Section> {
    let root = match to_mdast(markdown, &ParseOptions::gfm()) {
        Ok(Node::Root(root)) => root,
        // A document we cannot parse still exports as one verbatim section.
        _ => {
            let blocks = markdown
                .lines()
                .map(|line| Block::paragraph(vec![Span::plain(line)]))
                .collect();
            return vec![Section {
                title: "Review".to_string(),
                blocks,
                entry_count: 0,
            }];
        }
    };

    let min_depth = root
        .children
        .iter()
        .filter_map(|node| match node {
            Node::Heading(heading) => Some(heading.depth),
            _ => None,
        })
        .min();

    let mut sections: Vec<Section> = Vec::new();
    let mut nodes: Vec<&Node> = Vec::new();
    let mut title: Option<String> = None;
    for node in &root.children {
        let is_break = matches!((node, min_depth), (Node::Heading(h), Some(d)) if h.depth == d);
        if is_break {
            if title.is_some() || !nodes.is_empty() {
                sections.push(build_section(title.take(), &nodes));
                nodes.clear();
            }
            if let Node::Heading(heading) = node {
                title = Some(heading_text(&heading.children));
            }
        }
        nodes.push(node);
    }
    if title.is_some() || !nodes.is_empty() {
        sections.push(build_section(title.take(), &nodes));
    }
    if sections.is_empty() {
        sections.push(Section {
            title: "Review".to_string(),
            blocks: Vec::new(),
            entry_count: 0,
        });
    }
    sections
}

fn build_section(title: Option<String>, nodes: &[&Node]) -> Section {
    let mut blocks = Vec::new();
    for node in nodes {
        render_block_node(node, 0, &mut blocks);
    }
    let entry_count = nodes.iter().copied().map(count_list_items).sum();
    Section {
        title: title.unwrap_or_else(|| "Report".to_string()),
        blocks,
        entry_count,
    }
}

/// Count the list items (entries) anywhere within `node`, each once.
fn count_list_items(node: &Node) -> usize {
    let mut count = 0;
    if let Node::List(list) = node {
        count += list
            .children
            .iter()
            .filter(|child| matches!(child, Node::ListItem(_)))
            .count();
    }
    if let Some(children) = node.children() {
        for child in children {
            count += count_list_items(child);
        }
    }
    count
}

/// The plain text of a heading's inline children, for a section title.
fn heading_text(children: &[Node]) -> String {
    let mut spans = Vec::new();
    collect_inline(children, false, false, &mut spans);
    spans
        .into_iter()
        .map(|span| span.text)
        .collect::<String>()
        .trim()
        .to_string()
}

/// The overall patch verdict, read from the report's conclusion text.
fn overall_verdict(markdown: &str) -> Verdict {
    let lower = markdown.to_lowercase();
    if lower.contains("rejects this patch") || lower.contains("patch rejected") {
        Verdict::Rejected
    } else if lower.contains("approves this patch") || lower.contains("patch approved") {
        Verdict::Approved
    } else if lower.contains("could not review all of this patch") {
        Verdict::Incomplete
    } else if lower.contains("reject") {
        Verdict::Rejected
    } else {
        Verdict::Approved
    }
}

/// The current UTC date and time as `YYYY-MM-DD HH:MM:SS UTC`.
fn format_timestamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64;
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} UTC")
}

/// Convert a count of days since the Unix epoch to a `(year, month, day)`
/// proleptic-Gregorian date (Howard Hinnant's `civil_from_days`). Also used by
/// `crate::activity_log` to group `/statistics` activity into calendar years
/// and months.
pub(crate) fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    (year + i64::from(month <= 2), month, day)
}

/// The inverse of [`civil_from_days`]: a proleptic-Gregorian `(year, month,
/// day)` date to its count of days since the Unix epoch (Howard Hinnant's
/// `days_from_civil`). Used to turn `/statistics`' calendar years and months
/// back into the day ranges their heatmaps and Authors breakdowns cover.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let yoe = year - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The inclusive day range of one calendar month, for `/statistics`' month
/// pages.
fn month_day_range(year: i64, month: i64) -> (u64, u64) {
    let first = days_from_civil(year, month, 1);
    let (next_year, next_month) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    let last = days_from_civil(next_year, next_month, 1) - 1;
    (first.max(0) as u64, last.max(0) as u64)
}

/// Month names for `/statistics`' month page headings ("January, 2023").
const MONTH_NAMES: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];

pub(crate) fn render_block_nodes(nodes: &[Node], level: usize, blocks: &mut Vec<Block>) {
    for node in nodes {
        render_block_node(node, level, blocks);
    }
}

fn render_block_node(node: &Node, level: usize, blocks: &mut Vec<Block>) {
    match node {
        Node::Heading(heading) => blocks.push(heading_block(heading, level)),
        Node::Paragraph(paragraph) => {
            blocks.push(paragraph_block(&paragraph.children, level));
        }
        Node::List(list) => render_list(list, level, blocks),
        Node::Code(code) => render_code(code, level, blocks),
        Node::Blockquote(quote) => render_blockquote(&quote.children, level, blocks),
        Node::ThematicBreak(_) => blocks.push(Block {
            spans: vec![Span::plain("—".repeat(40))],
            size: BODY_SIZE,
            indent_mm: level as f32 * INDENT_MM,
            hanging_mm: level as f32 * INDENT_MM,
            word_wrap: false,
            space_after_mm: BODY_SIZE * 0.5 * PT_TO_MM,
            link: None,
        }),
        Node::Table(_) => render_table(node, level, blocks),
        // Definitions carry no printable text; anything else is treated as inline.
        Node::Definition(_) => {}
        _ => {
            let spans = inline_spans_of(node);
            if !spans.is_empty() {
                blocks.push(paragraph_block_from_spans(spans, level));
            }
        }
    }
}

fn heading_block(heading: &Heading, level: usize) -> Block {
    let size = match heading.depth {
        1 => BODY_SIZE + 5.0,
        2 => BODY_SIZE + 3.5,
        3 => BODY_SIZE + 2.0,
        4 => BODY_SIZE + 1.0,
        _ => BODY_SIZE + 0.5,
    };
    let mut spans = Vec::new();
    collect_inline(&heading.children, true, false, &mut spans);
    Block {
        spans,
        size,
        indent_mm: level as f32 * INDENT_MM,
        hanging_mm: level as f32 * INDENT_MM,
        word_wrap: true,
        space_after_mm: size * 0.45 * PT_TO_MM,
        link: None,
    }
}

fn paragraph_block(children: &[Node], level: usize) -> Block {
    let mut spans = Vec::new();
    collect_inline(children, false, false, &mut spans);
    paragraph_block_from_spans(spans, level)
}

fn paragraph_block_from_spans(spans: Vec<Span>, level: usize) -> Block {
    Block {
        spans,
        indent_mm: level as f32 * INDENT_MM,
        hanging_mm: level as f32 * INDENT_MM,
        ..Block::paragraph(Vec::new())
    }
}

fn render_list(list: &List, level: usize, blocks: &mut Vec<Block>) {
    let mut number = list.start.unwrap_or(1);
    for child in &list.children {
        let Node::ListItem(item) = child else {
            continue;
        };
        let marker = if list.ordered {
            let marker = format!("{number}.");
            number += 1;
            marker
        } else {
            "•".to_string()
        };
        render_list_item(item, &marker, level, blocks);
    }
}

fn render_list_item(item: &ListItem, marker: &str, level: usize, blocks: &mut Vec<Block>) {
    // Continuation lines hang under the text, past an approximate marker width.
    let marker_allowance = (marker.chars().count() + 1) as f32 * BODY_SIZE * 0.5 * PT_TO_MM;
    let indent_mm = level as f32 * INDENT_MM;
    let mut marker_used = false;
    for child in &item.children {
        match child {
            Node::Paragraph(Paragraph { children, .. }) => {
                let mut spans = Vec::new();
                if !marker_used {
                    spans.push(Span::plain(format!("{marker} ")));
                    marker_used = true;
                }
                collect_inline(children, false, false, &mut spans);
                blocks.push(Block {
                    spans,
                    size: BODY_SIZE,
                    indent_mm,
                    hanging_mm: indent_mm + marker_allowance,
                    word_wrap: true,
                    space_after_mm: BODY_SIZE * 0.3 * PT_TO_MM,
                    link: None,
                });
            }
            Node::List(sub) => render_list(sub, level + 1, blocks),
            other => render_block_node(other, level + 1, blocks),
        }
    }
    if !marker_used {
        blocks.push(Block {
            spans: vec![Span::plain(marker.to_string())],
            size: BODY_SIZE,
            indent_mm,
            hanging_mm: indent_mm + marker_allowance,
            word_wrap: true,
            space_after_mm: BODY_SIZE * 0.3 * PT_TO_MM,
            link: None,
        });
    }
}

fn render_code(code: &Code, level: usize, blocks: &mut Vec<Block>) {
    let base = level as f32 * INDENT_MM + INDENT_MM;
    let lines: Vec<&str> = if code.value.is_empty() {
        vec![""]
    } else {
        code.value.lines().collect()
    };
    let last = lines.len().saturating_sub(1);
    for (index, line) in lines.iter().enumerate() {
        blocks.push(Block {
            spans: vec![Span::plain((*line).to_string())],
            size: CODE_SIZE,
            indent_mm: base,
            hanging_mm: base,
            word_wrap: false,
            space_after_mm: if index == last {
                CODE_SIZE * 0.5 * PT_TO_MM
            } else {
                0.0
            },
            link: None,
        });
    }
}

fn render_blockquote(children: &[Node], level: usize, blocks: &mut Vec<Block>) {
    let start = blocks.len();
    render_block_nodes(children, level, blocks);
    // Prefix every line the quote produced with a "> " marker span.
    for block in &mut blocks[start..] {
        block.spans.insert(0, Span::plain("> "));
        block.hanging_mm += BODY_SIZE * PT_TO_MM;
    }
}

fn render_table(node: &Node, level: usize, blocks: &mut Vec<Block>) {
    let rendered = crate::render::render_table(node.children().map(Vec::as_slice).unwrap_or(&[]));
    let base = level as f32 * INDENT_MM;
    for line in rendered.lines() {
        blocks.push(Block {
            spans: vec![Span::plain(line.to_string())],
            size: CODE_SIZE,
            indent_mm: base,
            hanging_mm: base,
            word_wrap: false,
            space_after_mm: 0.0,
            link: None,
        });
    }
    if !rendered.is_empty()
        && let Some(last) = blocks.last_mut()
    {
        last.space_after_mm = BODY_SIZE * 0.5 * PT_TO_MM;
    }
}

// --- Auto review source appendix ---

/// Render the `/auto_review` source appendix: an `Appendix` page, then per
/// category that has findings a heading, and under each finding its Markdown
/// text followed by the syntax-highlighted source code around the finding (the
/// `/show_file` view — 3 lines before and after). Empty when there are no
/// entries, so the export adds no appendix for an interactive `/review`.
fn build_appendix_blocks(appendix: &[AutoReviewAppendixEntry]) -> Vec<Block> {
    if appendix.is_empty() {
        return Vec::new();
    }
    // The assets are resolved once; the syntax is per file (so it varies by
    // entry) and is resolved inside `highlight_code_blocks`.
    let assets = syntax_highlight_assets();

    let mut blocks = vec![heading("Appendix", BODY_SIZE + 5.0)];
    let mut current: Option<&str> = None;
    for entry in appendix {
        if current != Some(entry.category.as_str()) {
            blocks.push(heading(&entry.category, BODY_SIZE + 3.5));
            current = Some(entry.category.as_str());
        }
        blocks.push(finding_block(&entry.finding));
        blocks.extend(highlight_code_blocks(entry, assets));
    }
    blocks
}

/// A finding's Markdown text as a body paragraph block, so its `**path:line**`
/// location renders bold like in the report.
fn finding_block(finding: &str) -> Block {
    paragraph_block_from_spans(inline_markdown_spans(finding), 0)
}

/// Parse one line of inline Markdown into styled spans, reusing the report's
/// `collect_inline`. Falls back to a single plain span when it does not parse.
fn inline_markdown_spans(text: &str) -> Vec<Span> {
    match to_mdast(text, &ParseOptions::gfm()) {
        Ok(Node::Root(root)) => {
            let mut spans = Vec::new();
            for node in &root.children {
                if let Node::Paragraph(paragraph) = node {
                    collect_inline(&paragraph.children, false, false, &mut spans);
                }
            }
            if spans.is_empty() {
                vec![Span::plain(text)]
            } else {
                spans
            }
        }
        _ => vec![Span::plain(text)],
    }
}

/// A light syntect theme for the appendix — dark, readable colours on the white
/// page — loaded once. The shared `syntax_highlight_assets` theme is tuned for
/// the dark terminal, so on paper its colours are too faint; this picks a light
/// theme (GitHub-style) instead. `None` when no light theme can be loaded, in
/// which case the recorded line falls back to bold black.
fn appendix_theme() -> Option<&'static Theme> {
    static THEME: OnceLock<Option<Theme>> = OnceLock::new();
    THEME
        .get_or_init(|| {
            let themes = ThemeSet::load_defaults();
            ["InspiredGitHub", "Solarized (light)", "base16-ocean.light"]
                .iter()
                .find_map(|name| themes.themes.get(*name).cloned())
        })
        .as_ref()
}

/// Syntax-highlight a finding's source-code window into code blocks, with a grey
/// line-number gutter like `/show_file`. Only the recorded line is emphasised —
/// drawn bold and, when a light theme is available, syntax-coloured in the
/// file's language (otherwise bold black) — while the surrounding context is
/// left plain. Each line is one hard-wrapped `CODE_SIZE` block, mirroring
/// `render_code`. Empty when the entry has no code.
fn highlight_code_blocks(
    entry: &AutoReviewAppendixEntry,
    assets: &SyntaxHighlightAssets,
) -> Vec<Block> {
    if entry.code.is_empty() {
        return Vec::new();
    }
    let extension = Path::new(&entry.path)
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("");
    // A light theme keeps the colours readable on the page; without one the
    // recorded line is drawn bold black.
    let mut highlighter = appendix_theme().map(|theme| {
        let syntax = assets
            .syntaxes
            .find_syntax_by_extension(extension)
            .unwrap_or_else(|| assets.syntaxes.find_syntax_plain_text());
        HighlightLines::new(syntax, theme)
    });

    let last_line = entry.start_line + entry.code.len() - 1;
    let gutter_width = last_line.to_string().len();
    let base = INDENT_MM;
    let last = entry.code.len().saturating_sub(1);
    let mut blocks = Vec::with_capacity(entry.code.len());
    for (index, line) in entry.code.iter().enumerate() {
        let line_no = entry.start_line + index;
        let recorded = entry
            .highlight
            .is_some_and(|(start, end)| line_no >= start && line_no <= end);
        // The grey line-number gutter, then the source. Every line is fed to the
        // highlighter so its parse state stays correct; only the recorded line
        // keeps the (bold) syntax colours, the context is left plain.
        let mut spans = vec![Span {
            text: format!("{line_no:>gutter_width$}  "),
            bold: false,
            italic: false,
            color: Some(GRID_COLOR),
            link: None,
        }];
        let ranges = highlighter
            .as_mut()
            .and_then(|highlighter| highlighter.highlight_line(line, &assets.syntaxes).ok());
        match (recorded, ranges) {
            // Recorded line with a light theme: bold, syntax-coloured.
            (true, Some(ranges)) => spans.extend(ranges.iter().map(|(style, text)| Span {
                text: (*text).to_string(),
                bold: true,
                italic: false,
                color: Some(syntect_rgb(style.foreground)),
                link: None,
            })),
            // Recorded line without a theme: bold black so it still stands out.
            (true, None) => spans.push(Span {
                text: line.clone(),
                bold: true,
                italic: false,
                color: None,
                link: None,
            }),
            // Context line: plain.
            (false, _) => spans.push(Span::plain(line.clone())),
        }
        blocks.push(Block {
            spans,
            size: CODE_SIZE,
            indent_mm: base,
            hanging_mm: base,
            word_wrap: false,
            space_after_mm: if index == last {
                CODE_SIZE * 0.5 * PT_TO_MM
            } else {
                0.0
            },
            link: None,
        });
    }
    blocks
}

/// A syntect highlight colour as a 0..1 RGB triple for printpdf.
fn syntect_rgb(color: syntect::highlighting::Color) -> (f32, f32, f32) {
    (
        f32::from(color.r) / 255.0,
        f32::from(color.g) / 255.0,
        f32::from(color.b) / 255.0,
    )
}

pub(crate) fn inline_spans_of(node: &Node) -> Vec<Span> {
    let mut spans = Vec::new();
    collect_inline(std::slice::from_ref(node), false, false, &mut spans);
    spans
}

fn collect_inline(nodes: &[Node], bold: bool, italic: bool, out: &mut Vec<Span>) {
    for node in nodes {
        match node {
            Node::Text(text) => push_span(out, &text.value, bold, italic),
            Node::InlineCode(code) => push_span(out, &code.value, bold, italic),
            Node::InlineMath(math) => push_span(out, &math.value, bold, italic),
            Node::Strong(strong) => collect_inline(&strong.children, true, italic, out),
            Node::Emphasis(emphasis) => collect_inline(&emphasis.children, bold, true, out),
            Node::Delete(delete) => collect_inline(&delete.children, bold, italic, out),
            // A link is drawn as its label alone, in the brand colour, with
            // the destination carried on the runs so the page can make them
            // clickable. A link with no label falls back to its URL: there
            // would be nothing to click otherwise.
            Node::Link(link) => {
                let mut label = Vec::new();
                collect_inline(&link.children, bold, italic, &mut label);
                if label.is_empty() {
                    push_span(&mut label, &link.url, bold, italic);
                }
                if !link.url.is_empty() {
                    for span in &mut label {
                        span.color = Some(BRAND_COLOR);
                        span.link = Some(link.url.clone());
                    }
                }
                out.append(&mut label);
            }
            Node::Image(image) => {
                push_span(
                    out,
                    &format!("[image: {}] ({})", image.alt, image.url),
                    bold,
                    italic,
                );
            }
            Node::Break(_) => push_span(out, " ", bold, italic),
            other => {
                if let Some(children) = other.children() {
                    collect_inline(children, bold, italic, out);
                } else if let Some(value) = inline_value(other) {
                    push_span(out, value, bold, italic);
                }
            }
        }
    }
}

fn inline_value(node: &Node) -> Option<&str> {
    match node {
        Node::Html(html) => Some(&html.value),
        Node::Math(math) => Some(&math.value),
        _ => None,
    }
}

/// Append `text` to `out`, turning newlines into spaces and merging into a
/// trailing span when the style matches.
fn push_span(out: &mut Vec<Span>, text: &str, bold: bool, italic: bool) {
    let normalized = text.replace(['\n', '\r'], " ");
    if normalized.is_empty() {
        return;
    }
    match out.last_mut() {
        // A linked run is never extended: the text after a link is not part
        // of it, and merging would put it under the same annotation.
        Some(last) if last.bold == bold && last.italic == italic && last.link.is_none() => {
            last.text.push_str(&normalized)
        }
        _ => out.push(Span {
            text: normalized,
            bold,
            italic,
            color: None,
            link: None,
        }),
    }
}

// --- Fonts & measurement ---

/// The four faces used for drawing, plus the matching width measurer. Either
/// the embedded Red Hat Text family or, if it cannot be loaded, the builtin
/// Helvetica family.
struct DocFonts {
    regular: PdfFontHandle,
    bold: PdfFontHandle,
    italic: PdfFontHandle,
    bold_italic: PdfFontHandle,
    measurer: Measurer,
}

impl DocFonts {
    fn font(&self, bold: bool, italic: bool) -> &PdfFontHandle {
        match (bold, italic) {
            (true, true) => &self.bold_italic,
            (true, false) => &self.bold,
            (false, true) => &self.italic,
            (false, false) => &self.regular,
        }
    }

    fn char_width_mm(&self, ch: char, bold: bool, italic: bool, size: f32) -> f32 {
        self.measurer.char_width_mm(ch, bold, italic, size)
    }

    fn text_width_mm(&self, text: &str, bold: bool, italic: bool, size: f32) -> f32 {
        text.chars()
            .map(|ch| self.char_width_mm(ch, bold, italic, size))
            .sum()
    }
}

/// Measures glyph advances for line breaking and positioning.
enum Measurer {
    /// Real metrics parsed from the embedded Red Hat Text faces, indexed by
    /// `(bold, italic)` as `bold + italic * 2`.
    Embedded(Box<[ttf_parser::Face<'static>; 4]>),
    /// No font metrics available (Helvetica fallback): approximate every glyph
    /// as half an em, which is close to a proportional sans-serif average.
    Approximate,
}

impl Measurer {
    fn char_width_mm(&self, ch: char, bold: bool, italic: bool, size: f32) -> f32 {
        match self {
            Measurer::Embedded(faces) => {
                let face = &faces[usize::from(bold) + usize::from(italic) * 2];
                let units = f32::from(face.units_per_em());
                let advance = face
                    .glyph_index(ch)
                    .and_then(|glyph| face.glyph_hor_advance(glyph))
                    .map_or(units * 0.5, f32::from);
                advance / units * size * PT_TO_MM
            }
            Measurer::Approximate => size * 0.5 * PT_TO_MM,
        }
    }
}

/// Load the embedded Red Hat Text family into `doc`, falling back to the closest
/// printpdf-native face (Helvetica) if it cannot be embedded or parsed.
fn load_fonts(doc: &mut PdfDocument) -> Result<DocFonts> {
    if let Some(fonts) = load_embedded_fonts(doc) {
        return Ok(fonts);
    }
    Ok(DocFonts {
        regular: PdfFontHandle::Builtin(BuiltinFont::Helvetica),
        bold: PdfFontHandle::Builtin(BuiltinFont::HelveticaBold),
        italic: PdfFontHandle::Builtin(BuiltinFont::HelveticaOblique),
        bold_italic: PdfFontHandle::Builtin(BuiltinFont::HelveticaBoldOblique),
        measurer: Measurer::Approximate,
    })
}

/// Parse and register one embedded face, returning its document font handle.
///
/// `ParsedFont::from_bytes` retains the font's source bytes, which
/// `doc.add_font` needs to embed the actual font program (rather than an
/// empty `FontFile`/`FontFile2` stream — a PDF with the right layout but no
/// visible text).
fn add_external_font(doc: &mut PdfDocument, bytes: &'static [u8]) -> Option<PdfFontHandle> {
    let parsed = ParsedFont::from_bytes(bytes, 0, &mut Vec::new())?;
    Some(PdfFontHandle::External(doc.add_font(&parsed)))
}

fn load_embedded_fonts(doc: &mut PdfDocument) -> Option<DocFonts> {
    let regular = add_external_font(doc, FONT_REGULAR)?;
    let bold = add_external_font(doc, FONT_BOLD)?;
    let italic = add_external_font(doc, FONT_ITALIC)?;
    let bold_italic = add_external_font(doc, FONT_BOLD_ITALIC)?;
    let faces = Box::new([
        ttf_parser::Face::parse(FONT_REGULAR, 0).ok()?,
        ttf_parser::Face::parse(FONT_BOLD, 0).ok()?,
        ttf_parser::Face::parse(FONT_ITALIC, 0).ok()?,
        ttf_parser::Face::parse(FONT_BOLD_ITALIC, 0).ok()?,
    ]);
    Some(DocFonts {
        regular,
        bold,
        italic,
        bold_italic,
        measurer: Measurer::Embedded(faces),
    })
}

// --- Layout & PDF output ---

/// Incremental PDF builder: owns the document and fonts, tracks the current
/// page and the content cursor, and draws every page's header/footer bands.
pub(crate) struct Pdf {
    doc: PdfDocument,
    fonts: DocFonts,
    header: String,
    footer: String,
    /// The part of the footer that is underlined and clickable, with the URL it
    /// opens: the reports link their leading `orangu`, the project's own
    /// documents link the whole line.
    footer_link: (String, String),
    /// Drawing operations accumulated for the page currently being built.
    ops: Vec<Op>,
    /// Pages already finished (flushed by `new_page`/`save`), in order.
    pages: Vec<PdfPage>,
    cursor_y: f32,
    /// The page each `#anchor` names, for documents whose Markdown links
    /// within itself. Empty until a caller that knows its own layout — the
    /// manual, which learns the pages on a first pass — sets it.
    anchors: BTreeMap<String, usize>,
}

impl Pdf {
    fn new(header: &str, model: &str) -> Result<Self> {
        Self::with_footer(
            header,
            &format!("orangu {VERSION} ({model})"),
            ("orangu", ORANGU_URL),
        )
    }

    /// A document whose footer band carries `footer` rather than the reports'
    /// running `orangu {version} ({model})`. `link` is the leading part of the
    /// footer to underline and the URL it opens.
    pub(crate) fn with_footer(header: &str, footer: &str, link: (&str, &str)) -> Result<Self> {
        let mut doc = PdfDocument::new("orangu export");
        let fonts = load_fonts(&mut doc)?;
        let mut pdf = Pdf {
            doc,
            fonts,
            header: header.to_string(),
            footer: footer.to_string(),
            footer_link: (link.0.to_string(), link.1.to_string()),
            ops: Vec::new(),
            pages: Vec::new(),
            cursor_y: CONTENT_TOP_MM,
            anchors: BTreeMap::new(),
        };
        pdf.draw_furniture();
        Ok(pdf)
    }

    /// Finish the page under construction, pushing its accumulated ops as a new
    /// `PdfPage`.
    fn finish_page(&mut self) {
        let ops = std::mem::take(&mut self.ops);
        self.pages
            .push(PdfPage::new(Mm(PAGE_WIDTH_MM), Mm(PAGE_HEIGHT_MM), ops));
    }

    /// Start a fresh page (with its bands) and reset the content cursor.
    pub(crate) fn new_page(&mut self) {
        self.finish_page();
        self.cursor_y = CONTENT_TOP_MM;
        self.draw_furniture();
    }

    /// The 1-based number of the page currently being drawn — what a
    /// table-of-contents entry for content drawn now should point at.
    pub(crate) fn current_page(&self) -> usize {
        self.pages.len() + 1
    }

    pub(crate) fn draw_blocks(&mut self, blocks: &[Block]) {
        for block in blocks {
            self.draw_block(block);
        }
    }

    fn draw_block(&mut self, block: &Block) {
        let line_height = block.size * 1.35 * PT_TO_MM;
        // Headings (the only blocks larger than the body) carry the brand
        // colour. A span with its own colour (syntax-highlighted appendix code)
        // overrides this per run; everything else uses the block default.
        let default_color = if block.size > BODY_SIZE {
            BRAND_COLOR
        } else {
            TEXT_COLOR
        };
        for (index, line) in wrap_block(block, &self.fonts).into_iter().enumerate() {
            if self.cursor_y - line_height < CONTENT_BOTTOM_MM {
                self.new_page();
            }
            self.cursor_y -= line_height;
            let indent = if index == 0 {
                block.indent_mm
            } else {
                block.hanging_mm
            };
            draw_line(
                &mut self.ops,
                &line,
                indent,
                block.size,
                self.cursor_y,
                &self.fonts,
                default_color,
            );
            // A linked block attaches a clickable URI annotation over the drawn
            // text (the brand colour already marks it as a link).
            if let Some(url) = &block.link {
                let text: String = line.iter().map(|styled| styled.ch).collect();
                let width = self.fonts.text_width_mm(&text, false, false, block.size);
                self.ops.push(uri_annotation(
                    MARGIN_MM + indent,
                    width,
                    self.cursor_y,
                    block.size,
                    url,
                ));
            }
            self.annotate_links(
                &line,
                &block.spans,
                MARGIN_MM + indent,
                self.cursor_y,
                block.size,
            );
        }
        self.cursor_y -= block.space_after_mm;
    }

    /// Draw a single line of text at `(x, baseline)` in the given colour.
    pub(crate) fn text(
        &mut self,
        text: &str,
        bold: bool,
        x: f32,
        baseline: f32,
        size: f32,
        color: (f32, f32, f32),
    ) {
        let font = self.fonts.font(bold, false).clone();
        emit_text(&mut self.ops, text, &font, size, x, baseline, color);
    }

    pub(crate) fn fill_rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: (f32, f32, f32)) {
        let (r, g, b) = color;
        let rect = Rect {
            x: Mm(x0).into(),
            y: Mm(y0).into(),
            width: Mm(x1 - x0).into(),
            height: Mm(y1 - y0).into(),
            mode: Some(PaintMode::Fill),
            winding_order: None,
        };
        self.ops.push(Op::SetFillColor {
            col: Color::Rgb(Rgb::new(r, g, b, None)),
        });
        self.ops.push(Op::DrawPolygon {
            polygon: rect.to_polygon(),
        });
    }

    pub(crate) fn rule(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color: (f32, f32, f32),
        thickness: f32,
    ) {
        let (r, g, b) = color;
        self.ops.push(Op::SetOutlineColor {
            col: Color::Rgb(Rgb::new(r, g, b, None)),
        });
        self.ops.push(Op::SetOutlineThickness { pt: Pt(thickness) });
        self.ops.push(Op::DrawLine {
            line: Line {
                points: vec![line_point(x0, y0), line_point(x1, y1)],
                is_closed: false,
            },
        });
    }

    /// Page 1: repository / branch / date, the per-category entry counts, and
    /// the green/red Approved/Rejected banner.
    fn draw_info_page(
        &mut self,
        repository: &str,
        branch: &str,
        sections: &[Section],
        verdict: Verdict,
    ) {
        self.draw_block(&heading("Review", BODY_SIZE + 5.0));
        let mut rows = vec![
            (
                "Repository".to_string(),
                RowValue::Text(repository.to_string()),
                false,
            ),
            (
                "Branch".to_string(),
                RowValue::Text(branch.to_string()),
                false,
            ),
            (
                "Generated".to_string(),
                RowValue::Text(format_timestamp()),
                false,
            ),
        ];
        for section in sections {
            rows.push((
                section.title.clone(),
                RowValue::Text(section.entry_count.to_string()),
                false,
            ));
        }
        self.draw_kv_table(&rows);
        self.draw_status_banner(verdict);
    }

    /// Page 1 of the duplicates export: the repository/branch/date and the scan
    /// statistics (threshold, files, functions, candidate pairs).
    fn draw_duplicates_info_page(
        &mut self,
        repository: &str,
        branch: &str,
        report: &DuplicatesReport,
    ) {
        self.draw_block(&heading("Duplicate code report", BODY_SIZE + 5.0));
        let mut rows = vec![
            (
                "Repository".to_string(),
                RowValue::Text(repository.to_string()),
                false,
            ),
            (
                "Branch".to_string(),
                RowValue::Text(branch.to_string()),
                false,
            ),
            (
                "Generated".to_string(),
                RowValue::Text(format_timestamp()),
                false,
            ),
            (
                "Threshold".to_string(),
                RowValue::Text(format!("{}%", report.threshold_percent())),
                false,
            ),
            (
                "Files scanned".to_string(),
                RowValue::Text(report.files_scanned.to_string()),
                false,
            ),
            (
                "Functions analysed".to_string(),
                RowValue::Text(report.functions_analyzed.to_string()),
                false,
            ),
        ];
        // On a branch, record what the analysis was restricted to.
        if let orangu::duplicates::Scope::Patch {
            base,
            new_functions,
        } = &report.scope
        {
            rows.push((
                "Compared against".to_string(),
                RowValue::Text(base.clone()),
                false,
            ));
            rows.push((
                "New/changed functions".to_string(),
                RowValue::Text(new_functions.to_string()),
                false,
            ));
        }
        rows.push((
            "Candidate pairs".to_string(),
            RowValue::Text(report.pairs.len().to_string()),
            false,
        ));
        self.draw_kv_table(&rows);
    }

    /// Page 1 of the pull request export: the repository name, generation
    /// time, the open pull requests broken down by status — how many are
    /// open in total, how many are ready for review (not a draft), and how
    /// many have merge conflicts — and the oldest/newest open pull request.
    fn draw_pr_stats_page(&mut self, repository: &str, prs: &[PullRequestDetail]) {
        self.draw_block(&heading("Pull Requests", BODY_SIZE + 5.0));
        self.draw_kv_table(&pr_stats_rows(repository, prs));
    }

    /// One pull request's detail page: the linked title heading, a field
    /// table (author, dates, branch, draft/conflict status, comment count,
    /// assignees, reviewers, labels), then the changed files — one line per
    /// file, full path, additions in green and deletions in red — the
    /// "Comments" section (see `build_comment_blocks`), and finally the
    /// "Checks" section (see `build_check_blocks`). The page is assumed
    /// freshly started (`new_page` just called); each section spills onto
    /// further pages on its own via `draw_blocks`' normal overflow handling
    /// when it is long.
    fn draw_pr_detail_page(&mut self, pr: &PullRequestDetail) {
        self.draw_block(&pr_title_block(pr));
        self.draw_kv_table(&pr_header_rows(pr));
        if !pr.files.is_empty() {
            self.draw_blocks(&build_changed_file_blocks(&pr.files));
        }
        self.draw_blocks(&build_comment_blocks(&pr.comments));
        self.draw_check_section(pr);
    }

    /// The pull request report's last chapter: every changed file (see
    /// [`total_changed_files`]), then a table of the total lines added and
    /// removed. The table moves to a fresh page when it would not fit whole
    /// below the files.
    fn draw_changed_files_chapter(&mut self, files: &[ChangedFile]) {
        self.draw_block(&heading(CHANGED_FILES_TITLE, BODY_SIZE + 5.0));
        self.draw_blocks(&build_changed_file_blocks(files));
        let rows = changed_lines_rows(files);
        let table_height = rows.len() as f32 * BODY_SIZE * 1.9 * PT_TO_MM;
        if self.cursor_y - table_height < CONTENT_BOTTOM_MM {
            self.new_page();
        }
        self.draw_kv_table(&rows);
    }

    /// Page 1 of the issue export: the repository name, generation time,
    /// the open issues broken down by status — how many are open in total,
    /// how many have an assignee, and how many have none — and the oldest/
    /// newest open issue.
    fn draw_issue_stats_page(&mut self, repository: &str, issues: &[IssueDetail]) {
        self.draw_block(&heading("Issues", BODY_SIZE + 5.0));
        self.draw_kv_table(&issue_stats_rows(repository, issues));
    }

    /// One issue's detail page: the linked title heading, a field table
    /// (author, link, dates, milestone, comment count, assignees, labels),
    /// then the "Description" section rendered from the issue's Markdown,
    /// and finally the "Comments" section (see `build_comment_blocks`). The
    /// page is assumed freshly started (`new_page` just called); a long
    /// description or many comments spill onto further pages on their own
    /// via `draw_blocks`' normal overflow handling.
    fn draw_issue_detail_page(&mut self, issue: &IssueDetail) {
        self.draw_block(&issue_title_block(issue));
        self.draw_kv_table(&issue_header_rows(issue));
        self.draw_blocks(&build_issue_description_blocks(issue));
        self.draw_blocks(&build_comment_blocks(&issue.comments));
    }

    /// The pull request report's final section: the bold "Checks" heading,
    /// then either the checks table (see [`Pdf::draw_checks_rows`]) or, when
    /// the forge reported none, the "No checks reported." fallback line.
    fn draw_check_section(&mut self, pr: &PullRequestDetail) {
        self.draw_block(&checks_heading_block());
        if pr.checks.is_empty() {
            self.draw_block(&no_checks_block());
        } else {
            self.draw_checks_rows(&pr.checks);
        }
    }

    /// A borderless two-column table: each check's name (left) and coloured
    /// status (right), sharing one divider x-position so the columns align
    /// regardless of name length (see [`checks_divider_mm`]). Breaks to a
    /// fresh page mid-table when a row would run past the bottom margin,
    /// mirrored exactly by [`paginate_checks_rows`] for the table of
    /// contents' page numbering.
    fn draw_checks_rows(&mut self, checks: &[PullRequestCheck]) {
        let divider = checks_divider_mm(checks, &self.fonts);
        for check in checks {
            if self.cursor_y - CHECKS_ROW_HEIGHT_MM < CONTENT_BOTTOM_MM {
                self.new_page();
            }
            let baseline = self.cursor_y - CHECKS_ROW_HEIGHT_MM * 0.68;
            self.text(
                &check.name,
                false,
                MARGIN_MM,
                baseline,
                BODY_SIZE,
                TEXT_COLOR,
            );
            let (label, color) = check_status_style(&check.bucket);
            self.text(label, true, divider, baseline, BODY_SIZE, color);
            self.cursor_y -= CHECKS_ROW_HEIGHT_MM;
        }
        self.cursor_y -= 8.0;
    }

    /// A two-column table: bold labels on the left, values on the right. Each
    /// row is `(label, value, bold)`; `bold` renders that row's value in bold
    /// too (used to draw attention to e.g. a pull request's `Draft`/
    /// `Conflicts` value when it's `Yes`) — plain for the common case.
    fn draw_kv_table(&mut self, rows: &[(String, RowValue, bool)]) {
        let x0 = MARGIN_MM;
        let label_width = rows
            .iter()
            .map(|(key, _, _)| self.fonts.text_width_mm(key, true, false, BODY_SIZE))
            .fold(0.0_f32, f32::max);
        let divider = x0 + 6.0 + label_width + 6.0;
        // Span the full content width (page width minus margins) rather than
        // a fixed value-column width.
        let x1 = PAGE_WIDTH_MM - MARGIN_MM;
        let row_height = BODY_SIZE * 1.9 * PT_TO_MM;
        let top = self.cursor_y;
        for (index, (key, value, bold)) in rows.iter().enumerate() {
            let baseline = top - (index as f32 + 0.68) * row_height;
            self.text(key, true, x0 + 3.0, baseline, BODY_SIZE, TEXT_COLOR);
            match value {
                RowValue::Text(text) => {
                    self.text(text, *bold, divider + 3.0, baseline, BODY_SIZE, TEXT_COLOR);
                }
                RowValue::Link(url) if !url.is_empty() => {
                    self.draw_link(url, divider + 3.0, baseline, *bold);
                }
                RowValue::Link(_) => {
                    self.text(
                        "unknown",
                        *bold,
                        divider + 3.0,
                        baseline,
                        BODY_SIZE,
                        TEXT_COLOR,
                    );
                }
                RowValue::LinkWithText(url, text) if !url.is_empty() => {
                    self.draw_link(url, divider + 3.0, baseline, *bold);
                    let link_width = self.fonts.text_width_mm(url, *bold, false, BODY_SIZE);
                    self.text(
                        &format!(" {text}"),
                        false,
                        divider + 3.0 + link_width,
                        baseline,
                        BODY_SIZE,
                        TEXT_COLOR,
                    );
                }
                RowValue::LinkWithText(_, text) => {
                    self.text(text, *bold, divider + 3.0, baseline, BODY_SIZE, TEXT_COLOR);
                }
                RowValue::Added(lines) => {
                    let text = format!("+{lines}");
                    self.text(
                        &text,
                        *bold,
                        divider + 3.0,
                        baseline,
                        BODY_SIZE,
                        STATUS_GREEN,
                    );
                }
                RowValue::Removed(lines) => {
                    let text = format!("-{lines}");
                    self.text(&text, *bold, divider + 3.0, baseline, BODY_SIZE, STATUS_RED);
                }
                RowValue::Reviewers(reviewers) => {
                    self.draw_reviewer_list(reviewers, divider + 3.0, baseline);
                }
            }
        }
        let bottom = top - rows.len() as f32 * row_height;
        for index in 0..=rows.len() {
            let y = top - index as f32 * row_height;
            self.rule(x0, y, x1, y, GRID_COLOR, 0.4);
        }
        self.rule(x0, top, x0, bottom, GRID_COLOR, 0.4);
        self.rule(divider, top, divider, bottom, GRID_COLOR, 0.4);
        self.rule(x1, top, x1, bottom, GRID_COLOR, 0.4);
        self.cursor_y = bottom - 8.0;
    }

    /// Draw the `/export statistics` daily heatmap: `HEATMAP_WEEKS`
    /// Monday-to-Sunday columns of 7-day squares (Monday in the top row),
    /// shaded from a light tint to the full brand colour by quartile — the
    /// same shading [`crate::activity_log::render_heatmap`] uses for the
    /// console view, drawn here as filled squares instead of text.
    fn draw_activity_heatmap(&mut self, summary: &crate::activity_log::ActivitySummary) {
        self.draw_block(&heading("Activity", BODY_SIZE + 5.0));
        let max_tokens = summary
            .per_day
            .values()
            .map(|d| d.tokens)
            .max()
            .unwrap_or(0);
        self.draw_range_heatmap(
            summary,
            crate::activity_log::heatmap_start_day(),
            crate::activity_log::today(),
            max_tokens,
        );
    }

    /// Draw a Monday-aligned daily heatmap covering `first_day..=last_day`
    /// (padded outward to whole Monday-to-Sunday weeks; the padding days stay
    /// blank, as do days after today). Cells scale down to fit the content
    /// width when the range is long — a whole year's 53 columns — and are
    /// capped at the 20-week view's size when it's short. Shading is by
    /// quartile of `max_tokens` (the whole history's busiest day, not the
    /// range's), so shading is comparable across every heatmap in the report.
    fn draw_range_heatmap(
        &mut self,
        summary: &crate::activity_log::ActivitySummary,
        first_day: u64,
        last_day: u64,
        max_tokens: usize,
    ) {
        self.cursor_y -= 4.0;

        const LABEL_WIDTH_MM: f32 = 6.0;
        const SHADES: [(f32, f32, f32); 5] = [
            (0.92, 0.92, 0.92),
            (0.96, 0.88, 0.78),
            (0.85, 0.70, 0.55),
            (0.65, 0.50, 0.35),
            BRAND_COLOR,
        ];

        let start = first_day.saturating_sub(crate::activity_log::weekday_index(first_day) as u64);
        let end = last_day + (6 - crate::activity_log::weekday_index(last_day) as u64);
        let weeks = (end - start + 1) / 7;
        let per_week = ((PAGE_WIDTH_MM - 2.0 * MARGIN_MM - LABEL_WIDTH_MM) / weeks as f32).min(5.0);
        let cell = per_week * 0.8;
        let gap = per_week * 0.2;
        let label_size = (cell / PT_TO_MM * 0.9).min(CODE_SIZE);
        let today = crate::activity_log::today();

        let grid_top = self.cursor_y;
        let grid_x0 = MARGIN_MM + LABEL_WIDTH_MM;
        for weekday in 0..7usize {
            let letter = crate::activity_log::WEEKDAY_LETTERS[weekday];
            let y1 = grid_top - weekday as f32 * (cell + gap);
            self.text(
                &letter.to_string(),
                false,
                MARGIN_MM,
                y1 - cell * 0.75,
                label_size,
                TEXT_COLOR,
            );
        }
        for week in 0..weeks {
            for weekday in 0..7u64 {
                let day = start + week * 7 + weekday;
                if day < first_day || day > last_day || day > today {
                    continue;
                }
                let level = summary
                    .per_day
                    .get(&day)
                    .map(|d| crate::activity_log::day_heatmap_level(d, max_tokens))
                    .unwrap_or(0);
                let x0 = grid_x0 + week as f32 * (cell + gap);
                let y1 = grid_top - weekday as f32 * (cell + gap);
                self.fill_rect(x0, y1 - cell, x0 + cell, y1, SHADES[level as usize]);
            }
        }
        self.cursor_y = grid_top - 7.0 * (cell + gap) - 8.0;
    }

    /// Draw an "Authors" breakdown as a borderless table: one row per commit
    /// author (from `git log`), most commits first — the author name left-
    /// aligned, then the commit count, lines added (green), and lines removed
    /// (red) each right-aligned in its own column so the `+`/`-` figures line
    /// up down the page. `title_size` distinguishes the report-level page
    /// (a full heading) from the per-year/per-month sections (a subheading).
    fn draw_by_author_table(
        &mut self,
        by_author: &[crate::activity_log::AuthorStats],
        title_size: f32,
    ) {
        self.draw_block(&heading("Authors", title_size));

        let column_width = |texts: &mut dyn Iterator<Item = String>| {
            texts
                .map(|text| self.fonts.text_width_mm(&text, false, false, BODY_SIZE))
                .fold(0.0_f32, f32::max)
        };
        let commits_label = |author: &crate::activity_log::AuthorStats| {
            format!(
                "{} commit{}",
                author.commits,
                if author.commits == 1 { "" } else { "s" }
            )
        };
        let additions_width =
            column_width(&mut by_author.iter().map(|a| format!("+{}", a.additions)));
        let deletions_width =
            column_width(&mut by_author.iter().map(|a| format!("-{}", a.deletions)));

        // The numeric columns hug the right margin; the name column takes the
        // rest, matching how the bordered tables span the content width.
        const COLUMN_GAP_MM: f32 = 6.0;
        let deletions_right = PAGE_WIDTH_MM - MARGIN_MM;
        let additions_right = deletions_right - deletions_width - COLUMN_GAP_MM;
        let commits_right = additions_right - additions_width - COLUMN_GAP_MM;

        let line_height = BODY_SIZE * 1.35 * PT_TO_MM;
        for author in by_author {
            if self.cursor_y - line_height < CONTENT_BOTTOM_MM {
                self.new_page();
            }
            self.cursor_y -= line_height;
            let baseline = self.cursor_y;
            self.text(
                &author.author,
                false,
                MARGIN_MM,
                baseline,
                BODY_SIZE,
                TEXT_COLOR,
            );
            let commits = commits_label(author);
            let width = self.fonts.text_width_mm(&commits, false, false, BODY_SIZE);
            self.text(
                &commits,
                false,
                commits_right - width,
                baseline,
                BODY_SIZE,
                TEXT_COLOR,
            );
            let additions = format!("+{}", author.additions);
            let width = self
                .fonts
                .text_width_mm(&additions, false, false, BODY_SIZE);
            self.text(
                &additions,
                false,
                additions_right - width,
                baseline,
                BODY_SIZE,
                STATUS_GREEN,
            );
            let deletions = format!("-{}", author.deletions);
            let width = self
                .fonts
                .text_width_mm(&deletions, false, false, BODY_SIZE);
            self.text(
                &deletions,
                false,
                deletions_right - width,
                baseline,
                BODY_SIZE,
                STATUS_RED,
            );
            self.cursor_y -= AUTHOR_ROW_GAP_MM;
        }
        self.cursor_y -= 8.0;
    }

    /// Draw one author's appendix page: their totals, then a calendar-year
    /// breakdown of their commit count.
    fn draw_author_appendix_page(&mut self, author: &crate::activity_log::AuthorStats) {
        self.draw_block(&heading(&author.author, BODY_SIZE + 5.0));
        self.draw_kv_table(&[
            (
                "Commits".to_string(),
                RowValue::Text(author.commits.to_string()),
                false,
            ),
            (
                "Lines added".to_string(),
                RowValue::Text(author.additions.to_string()),
                false,
            ),
            (
                "Lines removed".to_string(),
                RowValue::Text(author.deletions.to_string()),
                false,
            ),
        ]);
        if !author.commits_by_year.is_empty() {
            self.draw_block(&heading("Yearly Commits", BODY_SIZE + 2.0));
            let rows: Vec<(String, RowValue, bool)> = author
                .commits_by_year
                .iter()
                .map(|(year, commits)| {
                    (year.to_string(), RowValue::Text(commits.to_string()), false)
                })
                .collect();
            self.draw_kv_table(&rows);
        }
    }

    /// Draw a monthly token-usage bar chart: one bar per month, height
    /// proportional to that month's token total, in the brand colour.
    fn draw_monthly_bar_chart(&mut self, monthly: &[BucketTotals]) {
        const CHART_HEIGHT_MM: f32 = 70.0;
        const LABEL_GAP_MM: f32 = 12.0;

        // A fixed-height element mid-page (it lives inside the year
        // sections): break to a fresh page first when the chart wouldn't fit
        // above the footer.
        let heading_allowance = 14.0;
        if self.cursor_y - heading_allowance - CHART_HEIGHT_MM - LABEL_GAP_MM < CONTENT_BOTTOM_MM {
            self.new_page();
        }
        self.draw_block(&heading("Monthly Token Usage", BODY_SIZE + 2.0));
        self.cursor_y -= 4.0;

        if monthly.is_empty() {
            self.text(
                "No activity recorded yet.",
                false,
                MARGIN_MM,
                self.cursor_y,
                BODY_SIZE,
                TEXT_COLOR,
            );
            self.cursor_y -= BODY_SIZE * PT_TO_MM + 8.0;
            return;
        }
        let usable_width = PAGE_WIDTH_MM - 2.0 * MARGIN_MM;
        let (bar_width, bar_gap) = bar_layout(usable_width, monthly.len());
        let max_tokens = monthly.iter().map(|b| b.tokens).max().unwrap_or(0).max(1);

        let chart_top = self.cursor_y;
        let baseline = chart_top - CHART_HEIGHT_MM;
        // Every bar gets its 2-digit month label when there's room for one;
        // otherwise only January bars are labelled, with the year instead of
        // the month, so a many-year history reads as a timeline rather than
        // illegible overlapping text.
        let label_every_month =
            bar_width >= self.fonts.text_width_mm("00", false, false, CODE_SIZE) + 1.0;
        for (index, bucket) in monthly.iter().enumerate() {
            let x0 = MARGIN_MM + index as f32 * (bar_width + bar_gap);
            let height = CHART_HEIGHT_MM * bucket.tokens as f32 / max_tokens as f32;
            self.fill_rect(x0, baseline, x0 + bar_width, baseline + height, BRAND_COLOR);

            let (year, month) = bucket.label.split_once('-').unwrap_or((&bucket.label, ""));
            let label = if label_every_month {
                Some(month.to_string())
            } else if month == "01" || index == 0 {
                // Also label the very first bar even when it isn't a January
                // (a repository's history rarely starts on one), so the
                // earliest year on the chart is never left unmarked.
                Some(year.to_string())
            } else {
                None
            };
            if let Some(label) = label {
                let label_width = self.fonts.text_width_mm(&label, false, false, CODE_SIZE);
                let label_x = x0 + (bar_width - label_width) / 2.0;
                self.text(
                    &label,
                    false,
                    label_x,
                    baseline - 5.0,
                    CODE_SIZE,
                    TEXT_COLOR,
                );
            }
        }
        self.rule(
            MARGIN_MM,
            baseline,
            PAGE_WIDTH_MM - MARGIN_MM,
            baseline,
            GRID_COLOR,
            0.4,
        );
        self.cursor_y = baseline - LABEL_GAP_MM;
    }

    /// Draw a clickable URL: the text in the brand colour (so it reads as a
    /// link, matching the duplicates export's source-location links), with a
    /// `Op::LinkAnnotation` covering the drawn text.
    fn draw_link(&mut self, url: &str, x: f32, baseline: f32, bold: bool) {
        self.text(url, bold, x, baseline, BODY_SIZE, BRAND_COLOR);
        let width = self.fonts.text_width_mm(url, bold, false, BODY_SIZE);
        self.ops.push(Op::LinkAnnotation {
            link: LinkAnnotation::new(
                Rect {
                    x: Mm(x).into(),
                    y: Mm(baseline - 1.5).into(),
                    width: Mm(width).into(),
                    height: Mm(BODY_SIZE * PT_TO_MM + 2.5).into(),
                    mode: None,
                    winding_order: None,
                },
                Actions::uri(url.to_string()),
                Some(BorderArray::Solid([0.0, 0.0, 0.0])),
                None,
                None,
            ),
        });
    }

    /// Draw a pull request's reviewers, comma-separated, each name followed
    /// by its status icon (see [`draw_review_icon`](Self::draw_review_icon))
    /// instead of the review state spelled out. `"none"` when there are no
    /// reviewers.
    fn draw_reviewer_list(&mut self, reviewers: &[PullRequestReviewer], x: f32, baseline: f32) {
        if reviewers.is_empty() {
            self.text("none", false, x, baseline, BODY_SIZE, TEXT_COLOR);
            return;
        }
        let mut cursor_x = x;
        for (index, reviewer) in reviewers.iter().enumerate() {
            if index > 0 {
                let separator = ", ";
                self.text(separator, false, cursor_x, baseline, BODY_SIZE, TEXT_COLOR);
                cursor_x += self.fonts.text_width_mm(separator, false, false, BODY_SIZE);
            }
            self.text(
                &reviewer.login,
                false,
                cursor_x,
                baseline,
                BODY_SIZE,
                TEXT_COLOR,
            );
            cursor_x += self
                .fonts
                .text_width_mm(&reviewer.login, false, false, BODY_SIZE);
            cursor_x += 1.5;
            cursor_x += self.draw_review_icon(review_icon(&reviewer.state), cursor_x, baseline);
        }
    }

    /// Draw one reviewer's status icon at `(x, baseline)`, returning the mm
    /// width it occupies so the caller can advance past it. A green
    /// checkmark for an approval — drawn as two short vector strokes, since
    /// the embedded Red Hat Text font has no checkmark glyph — a bold red
    /// "X" for a change request, or a plain "?" for anything else.
    fn draw_review_icon(&mut self, icon: ReviewIcon, x: f32, baseline: f32) -> f32 {
        match icon {
            ReviewIcon::Check => self.draw_checkmark(x, baseline, BODY_SIZE, STATUS_GREEN),
            ReviewIcon::Cross => {
                self.text("X", true, x, baseline, BODY_SIZE, STATUS_RED);
                self.fonts.text_width_mm("X", true, false, BODY_SIZE)
            }
            ReviewIcon::Question => {
                self.text("?", false, x, baseline, BODY_SIZE, TEXT_COLOR);
                self.fonts.text_width_mm("?", false, false, BODY_SIZE)
            }
        }
    }

    /// Draw a small checkmark (two vector strokes — a short down-stroke then
    /// a longer up-stroke) at `(x, baseline)`, sized to `size`, returning its
    /// mm width.
    fn draw_checkmark(&mut self, x: f32, baseline: f32, size: f32, color: (f32, f32, f32)) -> f32 {
        let h = size * 0.5 * PT_TO_MM;
        let w = h * 1.1;
        let mid_x = x + w * 0.4;
        self.rule(x, baseline + h * 0.35, mid_x, baseline, color, 1.0);
        self.rule(mid_x, baseline, x + w, baseline + h * 0.8, color, 1.0);
        w
    }

    /// Draw a small skull (a cranium and jaw with the eyes, nose and teeth
    /// cut out) at `(x, baseline)`, sized to `size`, returning its mm width.
    /// Vector-drawn, since the embedded font has no skull glyph.
    fn draw_skull(&mut self, x: f32, baseline: f32, size: f32, color: (f32, f32, f32)) -> f32 {
        let h = size * 0.75 * PT_TO_MM;
        let at = |u: f32, v: f32| line_point(x + u * h, baseline + v * h);
        let circle = |cx: f32, cy: f32, r: f32, from: f32, to: f32, steps: usize| {
            (0..=steps).map(move |i| {
                let angle = (from + (to - from) * i as f32 / steps as f32).to_radians();
                (cx + r * angle.cos(), cy + r * angle.sin())
            })
        };
        // The outline: the cranium's arc over the top, then the jaw.
        let mut outline: Vec<LinePoint> = circle(0.5, 0.6, 0.4, -40.0, 220.0, 20)
            .map(|(u, v)| at(u, v))
            .collect();
        outline.extend([at(0.28, 0.25), at(0.28, 0.0), at(0.72, 0.0), at(0.72, 0.25)]);
        let eye = |cx: f32| PolygonRing {
            points: circle(cx, 0.55, 0.11, 0.0, 360.0, 12)
                .map(|(u, v)| at(u, v))
                .collect(),
        };
        let hole = |points: &[(f32, f32)]| PolygonRing {
            points: points.iter().map(|&(u, v)| at(u, v)).collect(),
        };
        let rings = vec![
            PolygonRing { points: outline },
            eye(0.34),
            eye(0.66),
            hole(&[(0.5, 0.42), (0.44, 0.3), (0.56, 0.3)]),
            hole(&[(0.4, 0.04), (0.45, 0.04), (0.45, 0.18), (0.4, 0.18)]),
            hole(&[(0.55, 0.04), (0.6, 0.04), (0.6, 0.18), (0.55, 0.18)]),
        ];
        let (r, g, b) = color;
        self.ops.push(Op::SetFillColor {
            col: Color::Rgb(Rgb::new(r, g, b, None)),
        });
        self.ops.push(Op::DrawPolygon {
            polygon: Polygon {
                rings,
                mode: PaintMode::Fill,
                winding_order: WindingOrder::EvenOdd,
            },
        });
        h
    }

    fn draw_status_banner(&mut self, verdict: Verdict) {
        let (label, color) = match verdict {
            Verdict::Approved => ("Approved", STATUS_GREEN),
            Verdict::Rejected => ("Rejected", STATUS_RED),
            Verdict::Incomplete => ("Incomplete", STATUS_AMBER),
        };
        let height = 16.0;
        let top = self.cursor_y - 4.0;
        let bottom = top - height;
        self.fill_rect(MARGIN_MM, bottom, PAGE_WIDTH_MM - MARGIN_MM, top, color);
        let size = 16.0;
        let width = self.fonts.text_width_mm(label, true, false, size);
        let x = ((PAGE_WIDTH_MM - width) / 2.0).max(MARGIN_MM);
        let cap = size * 0.7 * PT_TO_MM;
        self.text(
            label,
            true,
            x,
            bottom + height / 2.0 - cap / 2.0,
            size,
            WHITE,
        );
        self.cursor_y = bottom - 8.0;
    }

    /// Page 2: the table of contents — each entry (categories, then the
    /// appendix) and its starting page. `icon` is drawn right after the
    /// title (used by the `/export pr` table of contents to flag a draft or
    /// conflicting pull request at a glance), or `None` to draw no icon.
    fn draw_toc(&mut self, rows: &[(&str, usize, Option<TocIcon>)]) {
        self.draw_block(&heading("Table of Contents", BODY_SIZE + 5.0));
        let size = TOC_SIZE;
        let line_height = size * 1.3 * PT_TO_MM;
        for &(title, page, icon) in rows {
            let lines = toc_title_lines(title, icon.is_some(), &self.fonts);
            let height = toc_entry_height_mm(lines.len());
            if self.cursor_y - height < CONTENT_BOTTOM_MM {
                self.new_page();
            }
            let top = self.cursor_y;
            self.cursor_y -= TOC_ROW_HEIGHT_MM;
            // The entry (title and page number) links to the start of its
            // chapter, drawn in the brand colour to read as a link. A long
            // title wraps; the icon and page number follow its last line.
            for (index, line) in lines.iter().enumerate() {
                if index > 0 {
                    self.cursor_y -= line_height;
                }
                self.text(line, false, MARGIN_MM, self.cursor_y, size, BRAND_COLOR);
            }
            if let Some(icon) = icon {
                let last = lines.last().map(String::as_str).unwrap_or_default();
                let icon_x = MARGIN_MM + self.fonts.text_width_mm(last, false, false, size) + 3.0;
                match icon {
                    TocIcon::Check => {
                        self.draw_checkmark(icon_x, self.cursor_y, size, STATUS_GREEN);
                    }
                    TocIcon::Cross => {
                        self.text("X", true, icon_x, self.cursor_y, size, STATUS_RED);
                    }
                    TocIcon::Skull => {
                        self.draw_skull(icon_x, self.cursor_y, size, TEXT_COLOR);
                    }
                }
            }
            let number = page.to_string();
            let width = self.fonts.text_width_mm(&number, false, false, size);
            self.text(
                &number,
                false,
                PAGE_WIDTH_MM - MARGIN_MM - width,
                self.cursor_y,
                size,
                BRAND_COLOR,
            );
            let link_bottom = self.cursor_y - 1.0;
            self.link_to_page(
                page,
                link_bottom,
                top - TOC_ROW_HEIGHT_MM + size * PT_TO_MM + 1.0 - link_bottom,
            );
        }
    }

    /// Draw the statistics export's two-layer table of contents: `rows` pairs
    /// each entry's label with its indent (`0` for a top-level section or
    /// year, indented for the months nested under their year), and `pages`
    /// gives the page each entry links to, in the same order. Entries are
    /// drawn like [`Self::draw_toc`]'s, flowing across as many pages as
    /// needed.
    fn draw_toc_nested(&mut self, rows: &[(String, f32)], pages: &[usize]) {
        self.draw_block(&heading("Table of Contents", BODY_SIZE + 5.0));
        let size = BODY_SIZE + 1.0;
        let row_height = size * 1.8 * PT_TO_MM;
        for ((title, indent), &page) in rows.iter().zip(pages) {
            if self.cursor_y - row_height < CONTENT_BOTTOM_MM {
                self.new_page();
            }
            self.cursor_y -= row_height;
            self.text(
                title,
                false,
                MARGIN_MM + indent,
                self.cursor_y,
                size,
                BRAND_COLOR,
            );
            let number = page.to_string();
            let width = self.fonts.text_width_mm(&number, false, false, size);
            self.text(
                &number,
                false,
                PAGE_WIDTH_MM - MARGIN_MM - width,
                self.cursor_y,
                size,
                BRAND_COLOR,
            );
            self.link_to_page(page, self.cursor_y - 1.0, size * PT_TO_MM + 2.0);
        }
    }

    /// Lay a clickable link over each linked run of a line that has just been
    /// drawn. Wrapping decides where a run ends up — a link can be split
    /// across two lines, and a line can carry several — so the annotation is
    /// measured from the characters actually drawn rather than from the span.
    fn annotate_links(
        &mut self,
        line: &[StyledChar],
        spans: &[Span],
        x_mm: f32,
        baseline: f32,
        size: f32,
    ) {
        let mut x = x_mm;
        let mut start = x_mm;
        let mut run: Option<usize> = None;
        for sc in line {
            if sc.link != run {
                self.annotate_run(spans, run, start, x - start, baseline, size);
                run = sc.link;
                start = x;
            }
            x += self.fonts.char_width_mm(sc.ch, sc.bold, sc.italic, size);
        }
        self.annotate_run(spans, run, start, x - start, baseline, size);
    }

    /// One such run: nothing at all unless it came from a linked span.
    fn annotate_run(
        &mut self,
        spans: &[Span],
        run: Option<usize>,
        x_mm: f32,
        width_mm: f32,
        baseline: f32,
        size: f32,
    ) {
        let Some(url) = run
            .and_then(|index| spans.get(index))
            .and_then(|span| span.link.as_deref())
        else {
            return;
        };
        let annotation = link_annotation(x_mm, width_mm, baseline, size, url, &self.anchors);
        self.ops.extend(annotation);
    }

    /// Where each `#anchor` in this document leads (1-based page numbers), so
    /// a Markdown link into the document itself becomes a jump rather than a
    /// URL nothing can open.
    pub(crate) fn set_anchors(&mut self, anchors: BTreeMap<String, usize>) {
        self.anchors = anchors;
    }

    /// Attach an internal "go to page" link spanning the content width at the
    /// given baseline (`page` is 1-based). Used by the table of contents.
    pub(crate) fn link_to_page(&mut self, page: usize, y_mm: f32, height_mm: f32) {
        let rect = Rect {
            x: Mm(MARGIN_MM).into(),
            y: Mm(y_mm).into(),
            width: Mm(USABLE_WIDTH_MM).into(),
            height: Mm(height_mm).into(),
            mode: None,
            winding_order: None,
        };
        self.ops
            .push(annotation(rect, Actions::go_to(top_of_page(page))));
    }

    /// Draw the header and footer bands (brand fill, centered white text) on the
    /// current page, with the footer's `orangu` underlined and linked.
    fn draw_furniture(&mut self) {
        self.fill_rect(
            0.0,
            PAGE_HEIGHT_MM - HEADER_BAND_MM,
            PAGE_WIDTH_MM,
            PAGE_HEIGHT_MM,
            BRAND_COLOR,
        );
        self.fill_rect(0.0, 0.0, PAGE_WIDTH_MM, FOOTER_BAND_MM, BRAND_COLOR);

        let cap = BAND_TEXT_SIZE * 0.7 * PT_TO_MM;
        let header_baseline = (PAGE_HEIGHT_MM - HEADER_BAND_MM / 2.0) - cap / 2.0;
        let footer_baseline = FOOTER_BAND_MM / 2.0 - cap / 2.0;

        // Center the band text horizontally.
        let header_width = self
            .fonts
            .text_width_mm(&self.header, true, false, BAND_TEXT_SIZE);
        let header_x = ((PAGE_WIDTH_MM - header_width) / 2.0).max(MARGIN_MM);
        let footer_width = self
            .fonts
            .text_width_mm(&self.footer, false, false, BAND_TEXT_SIZE);
        let footer_x = ((PAGE_WIDTH_MM - footer_width) / 2.0).max(MARGIN_MM);

        let header = self.header.clone();
        let footer = self.footer.clone();
        self.text(
            &header,
            true,
            header_x,
            header_baseline,
            BAND_TEXT_SIZE,
            WHITE,
        );
        self.text(
            &footer,
            false,
            footer_x,
            footer_baseline,
            BAND_TEXT_SIZE,
            WHITE,
        );

        // Underline the footer's linked part and make it clickable.
        let (link_text, link_url) = self.footer_link.clone();
        let orangu_width = self
            .fonts
            .text_width_mm(&link_text, false, false, BAND_TEXT_SIZE);
        let (wr, wg, wb) = WHITE;
        self.ops.push(Op::SetOutlineColor {
            col: Color::Rgb(Rgb::new(wr, wg, wb, None)),
        });
        self.ops.push(Op::SetOutlineThickness { pt: Pt(0.6) });
        self.ops.push(Op::DrawLine {
            line: Line {
                points: vec![
                    line_point(footer_x, footer_baseline - 1.2),
                    line_point(footer_x + orangu_width, footer_baseline - 1.2),
                ],
                is_closed: false,
            },
        });
        self.ops.push(Op::LinkAnnotation {
            link: LinkAnnotation::new(
                Rect {
                    x: Mm(footer_x).into(),
                    y: Mm(1.0).into(),
                    width: Mm(orangu_width).into(),
                    height: Mm(FOOTER_BAND_MM - 2.0).into(),
                    mode: None,
                    winding_order: None,
                },
                Actions::uri(link_url),
                Some(BorderArray::Solid([0.0, 0.0, 0.0])),
                None,
                None,
            ),
        });
    }

    /// Lay out `spans` in `size` from `x_mm`, wrapped to `width_mm`, with the
    /// first baseline `y_mm` and returning the baseline just past the last
    /// line. The reports flow one column down the page and never need this;
    /// the documents in [`crate::docs`] place text in boxes and columns of
    /// their own, so they measure with [`Self::spans_height_mm`] and draw here.
    pub(crate) fn draw_spans_at(
        &mut self,
        spans: &[Span],
        size: f32,
        x_mm: f32,
        width_mm: f32,
        y_mm: f32,
        color: (f32, f32, f32),
    ) -> f32 {
        let chars = spans_chars(spans);
        let line_height = size * 1.35 * PT_TO_MM;
        let mut y = y_mm;
        for line in wrap(&chars, width_mm, width_mm, true, &self.fonts, size) {
            y -= line_height;
            draw_line(
                &mut self.ops,
                &line,
                x_mm - MARGIN_MM,
                size,
                y,
                &self.fonts,
                color,
            );
            self.annotate_links(&line, spans, x_mm, y, size);
        }
        y
    }

    /// What [`Self::draw_spans_at`] would consume vertically (mm), so a caller
    /// can size a box before drawing into it.
    pub(crate) fn spans_height_mm(&self, spans: &[Span], size: f32, width_mm: f32) -> f32 {
        let lines = wrap(
            &spans_chars(spans),
            width_mm,
            width_mm,
            true,
            &self.fonts,
            size,
        );
        lines.len() as f32 * size * 1.35 * PT_TO_MM
    }

    /// The width (mm) `text` occupies in the given weight and size.
    pub(crate) fn text_width_mm(&self, text: &str, bold: bool, size: f32) -> f32 {
        self.fonts.text_width_mm(text, bold, false, size)
    }

    /// The baseline the next content would be drawn at, and a way to move it.
    /// The documents in [`crate::docs`] lay tables and images out themselves
    /// between calls to [`Self::draw_blocks`], and share the cursor with it.
    pub(crate) fn cursor(&self) -> f32 {
        self.cursor_y
    }

    pub(crate) fn set_cursor(&mut self, y: f32) {
        self.cursor_y = y;
    }

    /// Room left on the page below the cursor (mm).
    pub(crate) fn room_left_mm(&self) -> f32 {
        self.cursor_y - CONTENT_BOTTOM_MM
    }

    /// Draw a PNG centred on the text column, scaled to fit `max_width_mm` and
    /// whatever height is left, and advance the cursor past it. The image
    /// starts a fresh page when what remains is too short to be worth using.
    pub(crate) fn draw_image(&mut self, bytes: &[u8], max_width_mm: f32) -> Result<()> {
        let mut warnings = Vec::new();
        let image = RawImage::decode_from_bytes(bytes, &mut warnings)
            .map_err(|error| anyhow::anyhow!("could not decode the image: {error}"))?;
        let (pixel_width, pixel_height) = (image.width as f32, image.height as f32);

        // Images are placed by their natural size at `IMAGE_DPI`, then scaled
        // to the width they are given.
        let natural_width = pixel_width / IMAGE_DPI * 25.4;
        let natural_height = pixel_height / IMAGE_DPI * 25.4;
        let mut width = natural_width.min(max_width_mm);
        let mut height = natural_height * width / natural_width;

        let full_page = CONTENT_TOP_MM - CONTENT_BOTTOM_MM;
        if height > self.room_left_mm() && height <= full_page {
            self.new_page();
        }
        if height > full_page {
            height = full_page;
            width = natural_width * height / natural_height;
        }

        let id = self.doc.add_image(&image);
        let x = MARGIN_MM + (USABLE_WIDTH_MM - width) / 2.0;
        let bottom = self.cursor_y - height;
        self.ops.push(Op::UseXobject {
            id,
            transform: XObjectTransform {
                translate_x: Some(Mm(x).into()),
                translate_y: Some(Mm(bottom).into()),
                scale_x: Some(width / natural_width),
                scale_y: Some(height / natural_height),
                dpi: Some(IMAGE_DPI),
                ..Default::default()
            },
        });
        self.cursor_y = bottom - BODY_SIZE * PT_TO_MM;
        Ok(())
    }

    pub(crate) fn save(mut self, path: &Path) -> Result<()> {
        self.finish_page();
        let pages = std::mem::take(&mut self.pages);
        self.doc.with_pages(pages);
        // printpdf's font subsetting (glyph renumbering via allsorts) scrambles
        // the embedded outlines for the Red Hat Text faces — the PDF ends up
        // with the right layout and correct copy/paste text, but wrong or
        // missing glyphs on screen. Embedding the full (unsubset) face avoids
        // that renumbering step; it costs a few embedded fonts' worth of file
        // size, negligible next to a review or PR export.
        let opts = PdfSaveOptions {
            subset_fonts: false,
            ..PdfSaveOptions::default()
        };
        let bytes = self.doc.save(&opts, &mut Vec::new());
        let file =
            File::create(path).with_context(|| format!("failed to create {}", path.display()))?;
        BufWriter::new(file)
            .write_all(&bytes)
            .with_context(|| format!("failed to write {}", path.display()))?;
        Ok(())
    }
}

/// A synthetic heading block (used for the info and contents pages).
fn heading(text: &str, size: f32) -> Block {
    Block {
        spans: vec![Span {
            text: text.to_string(),
            bold: true,
            italic: false,
            color: None,
            link: None,
        }],
        size,
        indent_mm: 0.0,
        hanging_mm: 0.0,
        word_wrap: true,
        space_after_mm: size * 0.6 * PT_TO_MM,
        link: None,
    }
}

/// The `(bar_width, bar_gap)` (both mm) for `count` bars spanning
/// `usable_width`, so `count` bars always fit `usable_width` however large
/// `count` is — a fixed minimum bar width would instead run bars off the page
/// once a repository's history passes roughly 45 months. Tries the full 2mm
/// gap first; if that would leave bars narrower than 1mm, shrinks the gap
/// (down to a 0.2mm hairline) before shrinking the bar itself.
fn bar_layout(usable_width: f32, count: usize) -> (f32, f32) {
    const MAX_BAR_GAP_MM: f32 = 2.0;
    const MIN_BAR_GAP_MM: f32 = 0.2;
    const MIN_BAR_WIDTH_MM: f32 = 1.0;
    let count = count.max(1) as f32;
    if count <= 1.0 {
        return (usable_width, 0.0);
    }
    let gaps = count - 1.0;

    let bar_width_at_max_gap = (usable_width - MAX_BAR_GAP_MM * gaps) / count;
    if bar_width_at_max_gap >= MIN_BAR_WIDTH_MM {
        return (bar_width_at_max_gap, MAX_BAR_GAP_MM);
    }

    let gap_at_min_bar_width = (usable_width - MIN_BAR_WIDTH_MM * count) / gaps;
    if gap_at_min_bar_width >= MIN_BAR_GAP_MM {
        return (MIN_BAR_WIDTH_MM, gap_at_min_bar_width);
    }

    // An extreme number of bars (many decades of monthly history): hold the
    // gap at its hairline and let the bar shrink below the usual minimum
    // rather than the gap going negative.
    let bar_width = ((usable_width - MIN_BAR_GAP_MM * gaps) / count).max(0.05);
    (bar_width, MIN_BAR_GAP_MM)
}

/// The number of pages `blocks` occupy when laid out from a fresh page — used
/// to compute table-of-contents page numbers without drawing.
fn paginate(blocks: &[Block], fonts: &DocFonts) -> usize {
    paginate_from(blocks, fonts, CONTENT_TOP_MM).0
}

/// Like [`paginate`], but the first page starts with `start_cursor_y` mm of
/// vertical room already used — by a fixed-height header drawn ahead of these
/// blocks — instead of a fresh page's full height. Returns the page count and
/// the cursor position after the last block, so a fixed-height element that
/// follows can be accounted for too, without redrawing.
fn paginate_from(blocks: &[Block], fonts: &DocFonts, start_cursor_y: f32) -> (usize, f32) {
    let mut pages = 1;
    let mut cursor_y = start_cursor_y;
    for block in blocks {
        let line_height = block.size * 1.35 * PT_TO_MM;
        for _ in 0..wrap_block(block, fonts).len() {
            if cursor_y - line_height < CONTENT_BOTTOM_MM {
                pages += 1;
                cursor_y = CONTENT_TOP_MM;
            }
            cursor_y -= line_height;
        }
        cursor_y -= block.space_after_mm;
    }
    (pages, cursor_y)
}

/// The table of contents' text size, and the height of one entry's first
/// line (each wrapped line after it adds a tighter line height).
const TOC_SIZE: f32 = BODY_SIZE + 1.0;
const TOC_ROW_HEIGHT_MM: f32 = TOC_SIZE * 1.8 * PT_TO_MM;

/// A table of contents title broken into the lines [`Pdf::draw_toc`] draws:
/// word-wrapped to leave room for a four-digit page number and, with
/// `has_icon`, the status icon after the last line.
fn toc_title_lines(title: &str, has_icon: bool, fonts: &DocFonts) -> Vec<String> {
    let number = fonts.text_width_mm("0000", false, false, TOC_SIZE);
    let icon = if has_icon {
        3.0 + TOC_SIZE * PT_TO_MM
    } else {
        0.0
    };
    let width = (USABLE_WIDTH_MM - number - 4.0 - icon).max(1.0);
    let chars = spans_chars(&[Span::plain(title)]);
    wrap(&chars, width, width, true, fonts, TOC_SIZE)
        .iter()
        .map(|line| {
            line.iter()
                .map(|sc| sc.ch)
                .collect::<String>()
                .trim_end()
                .to_string()
        })
        .collect()
}

/// The height of a table of contents entry that wraps to `lines` lines.
fn toc_entry_height_mm(lines: usize) -> f32 {
    TOC_ROW_HEIGHT_MM + lines.saturating_sub(1) as f32 * TOC_SIZE * 1.3 * PT_TO_MM
}

/// How many pages [`Pdf::draw_toc`] fills with these entries (each a title
/// and whether it carries an icon), so the pages after it can be numbered.
fn toc_page_count(entries: &[(&str, bool)], fonts: &DocFonts) -> usize {
    let (mut pages, mut cursor_y) = paginate_from(
        std::slice::from_ref(&heading("Table of Contents", BODY_SIZE + 5.0)),
        fonts,
        CONTENT_TOP_MM,
    );
    for &(title, has_icon) in entries {
        let height = toc_entry_height_mm(toc_title_lines(title, has_icon, fonts).len());
        if cursor_y - height < CONTENT_BOTTOM_MM {
            pages += 1;
            cursor_y = CONTENT_TOP_MM;
        }
        cursor_y -= height;
    }
    pages
}

/// Wrap a block into visual lines at the page width.
fn wrap_block(block: &Block, fonts: &DocFonts) -> Vec<Vec<StyledChar>> {
    let first_width = (USABLE_WIDTH_MM - block.indent_mm).max(1.0);
    let cont_width = (USABLE_WIDTH_MM - block.hanging_mm).max(1.0);
    wrap(
        &spans_chars(&block.spans),
        first_width,
        cont_width,
        block.word_wrap,
        fonts,
        block.size,
    )
}

/// The styled characters of a run of spans. Each character remembers which
/// span it came from when that span is linked, so the annotation can be laid
/// over it once wrapping has settled which line it fell on.
fn spans_chars(spans: &[Span]) -> Vec<StyledChar> {
    spans
        .iter()
        .enumerate()
        .flat_map(|(index, span)| {
            span.text.chars().map(move |ch| StyledChar {
                ch,
                bold: span.bold,
                italic: span.italic,
                color: span.color,
                link: span.link.as_ref().map(|_| index),
            })
        })
        .collect()
}

/// Break a styled line into visual lines that fit the page width (mm). The first
/// line uses `first_width`, the rest `cont_width`. With `word_wrap`, breaks fall
/// on spaces (an over-long word is split hard); without it, every line is cut
/// hard at the width.
fn wrap(
    chars: &[StyledChar],
    first_width: f32,
    cont_width: f32,
    word_wrap: bool,
    fonts: &DocFonts,
    size: f32,
) -> Vec<Vec<StyledChar>> {
    let width_of = |sc: &StyledChar| fonts.char_width_mm(sc.ch, sc.bold, sc.italic, size);

    let mut lines: Vec<Vec<StyledChar>> = Vec::new();
    let mut line: Vec<StyledChar> = Vec::new();
    let mut line_width = 0.0_f32;
    let mut last_space: Option<usize> = None;
    let mut budget = first_width;

    let mut push_line = |line: &mut Vec<StyledChar>, carry: &[StyledChar]| {
        lines.push(std::mem::take(line));
        line.extend_from_slice(carry);
    };

    for &sc in chars {
        let w = width_of(&sc);
        if !line.is_empty() && line_width + w > budget {
            match (word_wrap, last_space) {
                // Break at the last space: the text after it carries to the next line.
                (true, Some(at)) if at > 0 => {
                    let carry: Vec<StyledChar> = line[at + 1..].to_vec();
                    line.truncate(at);
                    push_line(&mut line, &carry);
                }
                // No usable break point: cut hard before this character.
                _ => push_line(&mut line, &[]),
            }
            budget = cont_width;
            line_width = line.iter().map(width_of).sum();
            last_space = line.iter().rposition(|c| c.ch == ' ');
        }
        if sc.ch == ' ' {
            last_space = Some(line.len());
        }
        line.push(sc);
        line_width += w;
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    lines
}

/// The style of one drawn run: weight, slant, and resolved RGB fill colour.
/// Runs break whenever any of these change.
type RunStyle = (bool, bool, (f32, f32, f32));

fn draw_line(
    ops: &mut Vec<Op>,
    line: &[StyledChar],
    indent_mm: f32,
    size: f32,
    y: f32,
    fonts: &DocFonts,
    default_color: (f32, f32, f32),
) {
    let mut x = MARGIN_MM + indent_mm;
    let mut run = String::new();
    let mut run_style: Option<RunStyle> = None;

    for sc in line {
        // A span's own colour (highlighted code) wins; everything else takes
        // the block default resolved here, so the run carries a concrete colour.
        let style = (sc.bold, sc.italic, sc.color.unwrap_or(default_color));
        if run_style != Some(style) {
            x = flush_run(ops, &mut run, x, y, size, run_style, fonts);
            run_style = Some(style);
        }
        run.push(sc.ch);
    }
    flush_run(ops, &mut run, x, y, size, run_style, fonts);
}

/// The annotation for one drawn link run: a jump to the page an in-document
/// `#anchor` names, or a URI for anything else. An anchor this document does
/// not define gets nothing — a link to a destination that is not here would
/// be a link that does nothing when clicked.
fn link_annotation(
    x_mm: f32,
    width_mm: f32,
    baseline: f32,
    size: f32,
    url: &str,
    anchors: &BTreeMap<String, usize>,
) -> Option<Op> {
    let Some(anchor) = url.strip_prefix('#') else {
        return Some(uri_annotation(x_mm, width_mm, baseline, size, url));
    };
    let page = *anchors.get(anchor)?;
    Some(page_annotation(x_mm, width_mm, baseline, size, page))
}

/// A clickable URI over the text drawn from `x_mm` at `baseline`, tall enough
/// to cover the line it sits on.
fn uri_annotation(x_mm: f32, width_mm: f32, baseline: f32, size: f32, url: &str) -> Op {
    annotation(
        line_rect(x_mm, width_mm, baseline, size),
        Actions::uri(url.to_string()),
    )
}

/// A jump to the top of `page` (1-based) over the text drawn from `x_mm` at
/// `baseline`.
fn page_annotation(x_mm: f32, width_mm: f32, baseline: f32, size: f32, page: usize) -> Op {
    annotation(
        line_rect(x_mm, width_mm, baseline, size),
        Actions::go_to(top_of_page(page)),
    )
}

/// The box a one-line annotation covers: the drawn run, with a little air
/// above and below so the whole glyph height is clickable.
fn line_rect(x_mm: f32, width_mm: f32, baseline: f32, size: f32) -> Rect {
    Rect {
        x: Mm(x_mm).into(),
        y: Mm(baseline - 1.5).into(),
        width: Mm(width_mm).into(),
        height: Mm(size * PT_TO_MM + 2.5).into(),
        mode: None,
        winding_order: None,
    }
}

/// A destination showing `page` (1-based) from its top edge.
fn top_of_page(page: usize) -> Destination {
    Destination::Xyz {
        page,
        left: Some(0.0),
        top: Some(PAGE_HEIGHT_MM / PT_TO_MM),
        zoom: None,
    }
}

fn annotation(rect: Rect, actions: Actions) -> Op {
    Op::LinkAnnotation {
        link: LinkAnnotation::new(
            rect,
            actions,
            Some(BorderArray::Solid([0.0, 0.0, 0.0])),
            None,
            None,
        ),
    }
}

/// Draw `run` at `(x, y)` (mm) in its style's colour and return the x just past
/// it.
fn flush_run(
    ops: &mut Vec<Op>,
    run: &mut String,
    x: f32,
    y: f32,
    size: f32,
    style: Option<RunStyle>,
    fonts: &DocFonts,
) -> f32 {
    if run.is_empty() {
        return x;
    }
    let (bold, italic, color) = style.unwrap_or((false, false, TEXT_COLOR));
    let width = fonts.text_width_mm(run, bold, italic, size);
    emit_text(ops, run, fonts.font(bold, italic), size, x, y, color);
    run.clear();
    x + width
}

/// A non-bezier line vertex at `(x, y)` millimetres.
fn line_point(x: f32, y: f32) -> LinePoint {
    LinePoint {
        p: Point::new(Mm(x), Mm(y)),
        bezier: false,
    }
}

/// Append the ops drawing one absolutely-positioned text run: a self-contained
/// text section (`BT … ET`) whose single `Td` places the baseline at `(x, y)`
/// millimetres from the page's bottom-left. Each run is its own section so the
/// text matrix resets and `Td` acts as an absolute move.
fn emit_text(
    ops: &mut Vec<Op>,
    text: &str,
    font: &PdfFontHandle,
    size: f32,
    x: f32,
    y: f32,
    color: (f32, f32, f32),
) {
    if text.is_empty() {
        return;
    }
    let (r, g, b) = color;
    ops.push(Op::StartTextSection);
    ops.push(Op::SetFillColor {
        col: Color::Rgb(Rgb::new(r, g, b, None)),
    });
    ops.push(Op::SetFont {
        font: font.clone(),
        size: Pt(size),
    });
    ops.push(Op::SetTextCursor {
        pos: Point::new(Mm(x), Mm(y)),
    });
    ops.push(Op::ShowText {
        items: vec![TextItem::Text(text.to_string())],
    });
    ops.push(Op::EndTextSection);
}

/// Remove ANSI escape sequences (CSI, plus the `ESC O x` cursor keys) so the
/// console export shows the plain text the terminal rendered.
pub(crate) fn strip_ansi(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    'outer: while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek() {
                Some(&'[') => {
                    chars.next();
                    loop {
                        match chars.next() {
                            Some(c) if c.is_ascii_alphabetic() || c == '~' || c == '@' => break,
                            Some(_) => {}
                            None => break 'outer,
                        }
                    }
                }
                Some(&'O') => {
                    chars.next();
                    chars.next();
                }
                // An OSC sequence (e.g. an OSC 8 hyperlink) prints nothing, so
                // drop it: `ESC ] ... ST`, terminated by BEL or `ESC \`. The
                // hyperlink's visible label is left in place.
                Some(&']') => {
                    chars.next();
                    loop {
                        match chars.next() {
                            Some('\x07') => break,
                            Some('\x1b') => {
                                if chars.peek() == Some(&'\\') {
                                    chars.next();
                                }
                                break;
                            }
                            Some(_) => {}
                            None => break 'outer,
                        }
                    }
                }
                _ => {}
            }
            continue;
        }
        out.push(ch);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn sanitize_replaces_path_separators() {
        assert_eq!(sanitize("feature/my-pr"), "feature-my-pr");
        assert_eq!(sanitize("a  b"), "a-b");
        assert_eq!(sanitize("--weird--"), "weird");
        assert_eq!(sanitize("v0.7.0"), "v0.7.0");
    }

    #[test]
    fn strip_ansi_removes_styling() {
        assert_eq!(strip_ansi("\x1b[1mbold\x1b[22m text"), "bold text");
        assert_eq!(strip_ansi("\x1b[38;2;1;2;3mx\x1b[0m"), "x");
        assert_eq!(strip_ansi("plain"), "plain");
    }

    #[test]
    fn embedded_fonts_measure_real_glyph_widths() {
        // The Red Hat Text faces must parse and report sane advances: a wide 'm'
        // is wider than a narrow 'i'.
        let faces = match load_test_measurer() {
            Measurer::Embedded(faces) => faces,
            Measurer::Approximate => panic!("embedded Red Hat Text must parse"),
        };
        let measurer = Measurer::Embedded(faces);
        let m = measurer.char_width_mm('m', false, false, 10.0);
        let i = measurer.char_width_mm('i', false, false, 10.0);
        assert!(m > i, "'m' ({m}) should be wider than 'i' ({i})");
        assert!(i > 0.0);
    }

    fn load_test_measurer() -> Measurer {
        match ttf_parser::Face::parse(FONT_REGULAR, 0) {
            Ok(_) => Measurer::Embedded(Box::new([
                ttf_parser::Face::parse(FONT_REGULAR, 0).unwrap(),
                ttf_parser::Face::parse(FONT_BOLD, 0).unwrap(),
                ttf_parser::Face::parse(FONT_ITALIC, 0).unwrap(),
                ttf_parser::Face::parse(FONT_BOLD_ITALIC, 0).unwrap(),
            ])),
            Err(_) => Measurer::Approximate,
        }
    }

    #[test]
    fn copy_console_to_file_writes_plain_text() {
        let workspace = tempdir().expect("workspace");
        let transcript = vec![
            TranscriptLine::UserInput("> hello".to_string()),
            TranscriptLine::Plain("\x1b[1mworld\x1b[22m".to_string()),
        ];
        let path = copy_console_to_file(workspace.path(), &transcript, "console.txt")
            .expect("copy to file");
        assert_eq!(path, workspace.path().join("console.txt"));
        assert_eq!(
            std::fs::read_to_string(&path).expect("read"),
            "> hello\nworld\n"
        );
    }

    #[test]
    fn copy_file_path_keeps_absolute_and_resolves_relative() {
        let workspace = Path::new("/work");
        assert_eq!(
            copy_file_path(workspace, "/tmp/a.txt"),
            Path::new("/tmp/a.txt")
        );
        assert_eq!(
            copy_file_path(workspace, "out/a.txt"),
            Path::new("/work/out/a.txt")
        );
    }

    #[test]
    fn export_console_writes_a_pdf() {
        let workspace = tempdir().expect("workspace");
        let transcript = vec![
            TranscriptLine::UserInput("> hello".to_string()),
            TranscriptLine::Plain("\x1b[1mworld\x1b[22m".to_string()),
        ];
        let path = export_console(workspace.path(), &transcript, "test-model").expect("export");
        assert!(path.exists());
        assert!(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("-console.pdf")
        );
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    /// A `%PDF` header only proves a file was written. This reads the
    /// exported document back with the same extractor the server uses for
    /// PDF attachments, so a PDF-writer upgrade that produced structurally
    /// valid but unreadable output would be caught.
    #[test]
    fn an_exported_pdf_can_be_read_back() {
        let workspace = tempdir().expect("workspace");
        let path = export_review(
            workspace.path(),
            "# Findings\n\nThe quick brown fox.",
            "gemma",
            &[],
        )
        .expect("export");

        let bytes = std::fs::read(&path).expect("read pdf");
        let text = pdf_extract::extract_text_from_mem(&bytes).expect("extract text");

        assert!(text.contains("Findings"), "extracted: {text:?}");
        assert!(text.contains("quick brown fox"), "extracted: {text:?}");
    }

    #[test]
    fn export_review_renders_markdown() {
        let workspace = tempdir().expect("workspace");
        let markdown = "# Title\n\nSome **bold** text.\n\n- one\n- two\n\n```\ncode\n```";
        let path = export_review(workspace.path(), markdown, "gemma", &[]).expect("export");
        assert!(path.exists());
        assert!(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("-review.pdf")
        );
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    fn duplicate_location(
        path: &str,
        name: &str,
        start: usize,
    ) -> orangu::duplicates::FunctionLocation {
        orangu::duplicates::FunctionLocation {
            path: PathBuf::from(path),
            name: name.to_string(),
            language: "Rust",
            start_line: start,
            end_line: start + 8,
        }
    }

    #[test]
    fn export_duplicates_renders_chapters() {
        let workspace = tempdir().expect("workspace");
        // Two percentage groups, so the export must build chapters and a TOC.
        let report = DuplicatesReport {
            root: workspace.path().to_path_buf(),
            threshold: 0.80,
            files_scanned: 3,
            functions_analyzed: 6,
            scope: orangu::duplicates::Scope::Project,
            pairs: vec![
                orangu::duplicates::DuplicatePair {
                    a: duplicate_location("a.rs", "foo", 1),
                    b: duplicate_location("b.rs", "bar", 20),
                    similarity: 1.0,
                },
                orangu::duplicates::DuplicatePair {
                    a: duplicate_location("c.rs", "baz", 5),
                    b: duplicate_location("d.rs", "qux", 40),
                    similarity: 0.92,
                },
            ],
        };
        let path = export_duplicates(workspace.path(), &report, "gemma").expect("export");
        assert!(path.exists());
        assert!(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("-duplicates.pdf")
        );
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn export_duplicates_with_no_pairs_writes_a_pdf() {
        let workspace = tempdir().expect("workspace");
        let report = DuplicatesReport {
            root: workspace.path().to_path_buf(),
            threshold: 0.80,
            files_scanned: 1,
            functions_analyzed: 2,
            scope: orangu::duplicates::Scope::Project,
            pairs: vec![],
        };
        let path = export_duplicates(workspace.path(), &report, "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    fn sample_pull_request() -> PullRequestDetail {
        PullRequestDetail {
            number: 42,
            title: "Add pull completion".to_string(),
            author: "alice".to_string(),
            created_at: "2026-06-01 12:30:45".to_string(),
            updated_at: "2026-06-02 08:00:00".to_string(),
            base: "main".to_string(),
            head: "feature/completion".to_string(),
            draft: false,
            conflicting: Some(true),
            comment_count: 3,
            reviewers: vec![
                crate::git::PullRequestReviewer {
                    login: "bob".to_string(),
                    state: "Approved".to_string(),
                },
                crate::git::PullRequestReviewer {
                    login: "carol".to_string(),
                    state: "Pending".to_string(),
                },
            ],
            assignees: vec!["alice".to_string()],
            labels: vec!["enhancement".to_string()],
            files: vec![
                crate::git::ChangedFile {
                    path: "src/main.rs".to_string(),
                    additions: 8,
                    deletions: 2,
                },
                crate::git::ChangedFile {
                    path: "src/lib.rs".to_string(),
                    additions: 2,
                    deletions: 2,
                },
            ],
            comments: vec![IssueComment {
                author: "dave".to_string(),
                date: "2026-06-02 09:00:00".to_string(),
                body: "Looks good, thanks!".to_string(),
            }],
            url: "https://github.com/o/r/pull/42".to_string(),
            checks: vec![
                crate::git::PullRequestCheck {
                    name: "build".to_string(),
                    bucket: "pass".to_string(),
                },
                crate::git::PullRequestCheck {
                    name: "test".to_string(),
                    bucket: "fail".to_string(),
                },
            ],
        }
    }

    #[test]
    fn export_pr_renders_stats_toc_and_pages() {
        let workspace = tempdir().expect("workspace");
        let prs = vec![sample_pull_request()];
        let path = export_pr(workspace.path(), &prs, "gemma").expect("export");
        assert!(path.exists());
        assert!(
            path.file_name()
                .unwrap()
                .to_string_lossy()
                .ends_with("-pr.pdf")
        );
        // Unlike the other exports, the branch is not part of the filename.
        assert!(
            !path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .contains("nobranch")
        );
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn export_pr_with_no_pull_requests_still_writes_a_pdf() {
        let workspace = tempdir().expect("workspace");
        let path = export_pr(workspace.path(), &[], "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn pr_stats_page_counts_ready_and_conflicting() {
        let mut draft = sample_pull_request();
        draft.number = 1;
        draft.draft = true;
        draft.conflicting = Some(false);
        let mut ready_clean = sample_pull_request();
        ready_clean.number = 2;
        ready_clean.draft = false;
        ready_clean.conflicting = Some(false);
        let mut ready_conflicting = sample_pull_request();
        ready_conflicting.number = 3;
        ready_conflicting.draft = false;
        ready_conflicting.conflicting = Some(true);
        let prs = vec![draft, ready_clean, ready_conflicting];

        // Mirrors the counts draw_pr_stats_page computes: 3 open, 2 ready
        // (non-draft), 1 with conflicts.
        let ready = prs.iter().filter(|pr| !pr.draft).count();
        let conflicts = prs.iter().filter(|pr| pr.conflicting == Some(true)).count();
        assert_eq!((prs.len(), ready, conflicts), (3, 2, 1));

        let workspace = tempdir().expect("workspace");
        let path = export_pr(workspace.path(), &prs, "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn oldest_and_newest_pick_by_created_at_regardless_of_order() {
        let mut middle = sample_pull_request();
        middle.number = 1;
        middle.created_at = "2026-06-15 00:00:00".to_string();
        middle.url = "https://github.com/o/r/pull/1".to_string();
        let mut oldest = sample_pull_request();
        oldest.number = 2;
        oldest.created_at = "2026-01-01 00:00:00".to_string();
        oldest.url = "https://github.com/o/r/pull/2".to_string();
        let mut newest = sample_pull_request();
        newest.number = 3;
        newest.created_at = "2026-12-31 00:00:00".to_string();
        newest.url = "https://github.com/o/r/pull/3".to_string();
        // Deliberately out of chronological order, so a naive first/last
        // pick would get this wrong.
        let prs = vec![middle, oldest.clone(), newest.clone()];

        let (found_oldest, found_newest) = oldest_and_newest(&prs);
        assert_eq!(found_oldest.map(|pr| pr.number), Some(2));
        assert_eq!(found_newest.map(|pr| pr.number), Some(3));
    }

    #[test]
    fn oldest_and_newest_skip_missing_created_at() {
        let mut unknown = sample_pull_request();
        unknown.created_at = String::new();
        let (oldest, newest) = oldest_and_newest(std::slice::from_ref(&unknown));
        assert!(oldest.is_none());
        assert!(newest.is_none());
    }

    #[test]
    fn pr_stats_rows_include_oldest_and_newest_as_links() {
        let mut oldest = sample_pull_request();
        oldest.number = 1;
        oldest.created_at = "2026-01-01 00:00:00".to_string();
        oldest.url = "https://github.com/o/r/pull/1".to_string();
        let mut newest = sample_pull_request();
        newest.number = 2;
        newest.created_at = "2026-12-31 00:00:00".to_string();
        newest.url = "https://github.com/o/r/pull/2".to_string();
        let prs = vec![oldest, newest];

        let rows = pr_stats_rows("orangu", &prs);
        let find = |label: &str| {
            rows.iter()
                .find(|(key, _, _)| key == label)
                .map(|(_, value, _)| value)
        };
        assert_eq!(
            find("Oldest"),
            Some(&RowValue::LinkWithText(
                "https://github.com/o/r/pull/1".to_string(),
                "2026-01-01 00:00:00".to_string(),
            ))
        );
        assert_eq!(
            find("Newest"),
            Some(&RowValue::LinkWithText(
                "https://github.com/o/r/pull/2".to_string(),
                "2026-12-31 00:00:00".to_string(),
            ))
        );
    }

    #[test]
    fn pr_stats_rows_use_na_for_oldest_and_newest_when_empty() {
        let rows = pr_stats_rows("orangu", &[]);
        let find = |label: &str| {
            rows.iter()
                .find(|(key, _, _)| key == label)
                .map(|(_, value, _)| value)
        };
        assert_eq!(find("Oldest"), Some(&RowValue::Text("N/A".to_string())));
        assert_eq!(find("Newest"), Some(&RowValue::Text("N/A".to_string())));
    }

    #[test]
    fn pr_stats_rows_oldest_is_empty_with_a_single_pull_request() {
        let mut pr = sample_pull_request();
        pr.created_at = "2026-03-01 00:00:00".to_string();
        pr.url = "https://github.com/o/r/pull/1".to_string();
        let rows = pr_stats_rows("orangu", std::slice::from_ref(&pr));
        let find = |label: &str| {
            rows.iter()
                .find(|(key, _, _)| key == label)
                .map(|(_, value, _)| value)
        };
        // "Oldest" and "Newest" would be the same entry with only one pull
        // request, so "Oldest" is left empty instead of repeating it.
        assert_eq!(find("Oldest"), Some(&RowValue::Text(String::new())));
        assert_eq!(
            find("Newest"),
            Some(&RowValue::LinkWithText(
                "https://github.com/o/r/pull/1".to_string(),
                "2026-03-01 00:00:00".to_string(),
            ))
        );
    }

    #[test]
    fn pr_title_block_links_to_the_forge() {
        let pr = sample_pull_request();
        let title = pr_title_block(&pr);
        assert_eq!(title.spans[0].text, "#42 Add pull completion");
        assert_eq!(
            title.link.as_deref(),
            Some("https://github.com/o/r/pull/42")
        );
    }

    /// Look up a `pr_header_rows` row's text value by label — `None` for the
    /// "Reviewers" row, whose value is the raw reviewer list, not text.
    fn find_row_text<'a>(
        rows: &'a [(String, RowValue, bool)],
        label: &str,
    ) -> Option<(&'a str, bool)> {
        rows.iter()
            .find(|(key, _, _)| key == label)
            .and_then(|(_, value, bold)| match value {
                RowValue::Text(text) | RowValue::Link(text) => Some((text.as_str(), *bold)),
                RowValue::LinkWithText(_, _)
                | RowValue::Added(_)
                | RowValue::Removed(_)
                | RowValue::Reviewers(_) => None,
            })
    }

    #[test]
    fn pr_header_rows_report_every_field() {
        let pr = sample_pull_request();
        let rows = pr_header_rows(&pr);
        assert_eq!(find_row_text(&rows, "Author"), Some(("alice", false)));
        let link_row = rows
            .iter()
            .find(|(key, _, _)| key == "Link")
            .map(|(_, value, _)| value);
        assert_eq!(
            link_row,
            Some(&RowValue::Link(
                "https://github.com/o/r/pull/42".to_string()
            ))
        );
        assert_eq!(find_row_text(&rows, "Draft"), Some(("No", false)));
        // "Yes" is bolded, so a draft or a conflict catches the eye.
        assert_eq!(find_row_text(&rows, "Conflicts"), Some(("Yes", true)));
        // The sample pull request has a failing "test" check, so CI reads
        // "No" — bolded, the same way a draft or conflict is.
        assert_eq!(find_row_text(&rows, "CI"), Some(("No", true)));
        assert_eq!(find_row_text(&rows, "Comments"), Some(("3", false)));
        assert_eq!(find_row_text(&rows, "Labels"), Some(("enhancement", false)));
        // Reviewers carries the raw list — icon selection happens at draw
        // time (`review_icon`/`draw_review_icon`), not as formatted text.
        let reviewers_row = rows
            .iter()
            .find(|(key, _, _)| key == "Reviewers")
            .map(|(_, value, _)| value);
        assert_eq!(
            reviewers_row,
            Some(&RowValue::Reviewers(pr.reviewers.clone()))
        );
        // The changed-files table has its own section — no longer duplicated
        // as a row in the header table.
        assert!(find_row_text(&rows, "Changed files").is_none());
    }

    #[test]
    fn pr_header_rows_bolds_draft_yes_and_leaves_no_plain() {
        let mut pr = sample_pull_request();
        pr.draft = true;
        pr.conflicting = Some(false);
        let rows = pr_header_rows(&pr);
        assert_eq!(find_row_text(&rows, "Draft"), Some(("Yes", true)));
        assert_eq!(find_row_text(&rows, "Conflicts"), Some(("No", false)));
    }

    #[test]
    fn ci_passing_is_false_only_when_a_check_actually_failed() {
        let mut pr = sample_pull_request();
        // No checks configured at all is not treated as a failure.
        pr.checks.clear();
        assert!(ci_passing(&pr));

        pr.checks.push(PullRequestCheck {
            name: "build".to_string(),
            bucket: "pending".to_string(),
        });
        assert!(
            ci_passing(&pr),
            "a still-running check is not a failure either"
        );

        pr.checks.push(PullRequestCheck {
            name: "test".to_string(),
            bucket: "fail".to_string(),
        });
        assert!(!ci_passing(&pr));
    }

    #[test]
    fn pr_header_rows_link_falls_back_to_unknown_without_a_url() {
        let mut pr = sample_pull_request();
        pr.url = String::new();
        let rows = pr_header_rows(&pr);
        assert_eq!(
            rows.iter()
                .find(|(key, _, _)| key == "Link")
                .map(|(_, value, _)| value),
            Some(&RowValue::Link(String::new()))
        );
        // draw_kv_table renders an empty Link as plain "unknown" text rather
        // than an empty, unclickable link.
        let workspace = tempdir().expect("workspace");
        let path = export_pr(workspace.path(), std::slice::from_ref(&pr), "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn review_icon_maps_states_to_icons() {
        assert_eq!(review_icon("Approved"), ReviewIcon::Check);
        assert_eq!(review_icon("Changes requested"), ReviewIcon::Cross);
        // GitLab's "Requested" (a review requested but not yet given) is not
        // a positive verdict, so it gets the same icon as an explicit change
        // request rather than the ambiguous "?".
        assert_eq!(review_icon("Requested"), ReviewIcon::Cross);
        assert_eq!(review_icon("Commented"), ReviewIcon::Question);
        assert_eq!(review_icon("Pending"), ReviewIcon::Question);
        // Anything else (e.g. a dismissed review) is not a meaningful
        // verdict either, so it falls back to the same "?".
        assert_eq!(review_icon("Dismissed"), ReviewIcon::Question);
        assert_eq!(review_icon("Unknown"), ReviewIcon::Question);
    }

    #[test]
    fn pr_toc_icon_marks_conflicts_with_a_skull() {
        let mut pr = sample_pull_request();
        pr.checks.clear();
        pr.draft = false;
        pr.conflicting = Some(false);
        assert_eq!(pr_toc_icon(&pr), TocIcon::Check);

        pr.conflicting = None;
        assert_eq!(
            pr_toc_icon(&pr),
            TocIcon::Check,
            "an unknown mergeable state is not a conflict"
        );

        pr.conflicting = Some(true);
        assert_eq!(pr_toc_icon(&pr), TocIcon::Skull);

        pr.draft = true;
        assert_eq!(
            pr_toc_icon(&pr),
            TocIcon::Skull,
            "a conflict outranks a draft"
        );

        pr.conflicting = Some(false);
        assert_eq!(pr_toc_icon(&pr), TocIcon::Cross);

        pr.draft = false;
        pr.checks = vec![PullRequestCheck {
            name: "build".to_string(),
            bucket: "fail".to_string(),
        }];
        assert_eq!(
            pr_toc_icon(&pr),
            TocIcon::Cross,
            "a failing test suite is not ready"
        );

        pr.checks[0].bucket = "pass".to_string();
        assert_eq!(pr_toc_icon(&pr), TocIcon::Check);
    }

    #[test]
    fn changed_file_blocks_color_additions_green_and_deletions_red() {
        let pr = sample_pull_request();
        let blocks = build_changed_file_blocks(&pr.files);
        assert_eq!(blocks.len(), 2);
        let main_rs = &blocks[0];
        assert_eq!(main_rs.spans[0].text, "src/main.rs  ");
        assert_eq!(main_rs.spans[1].text, "+8");
        assert_eq!(main_rs.spans[1].color, Some(STATUS_GREEN));
        assert_eq!(main_rs.spans[3].text, "-2");
        assert_eq!(main_rs.spans[3].color, Some(STATUS_RED));
    }

    #[test]
    fn no_changed_files_yields_no_blocks() {
        let mut pr = sample_pull_request();
        pr.files.clear();
        assert!(build_changed_file_blocks(&pr.files).is_empty());
    }

    #[test]
    fn total_changed_files_sums_each_file_across_pull_requests() {
        let first = sample_pull_request();
        let mut second = sample_pull_request();
        second.files = vec![
            ChangedFile {
                path: "src/main.rs".to_string(),
                additions: 5,
                deletions: 1,
            },
            ChangedFile {
                path: "README.md".to_string(),
                additions: 3,
                deletions: 0,
            },
        ];
        let totals: Vec<(String, u64, u64)> = total_changed_files(&[first, second])
            .into_iter()
            .map(|file| (file.path, file.additions, file.deletions))
            .collect();
        assert_eq!(
            totals,
            vec![
                ("README.md".to_string(), 3, 0),
                ("src/lib.rs".to_string(), 2, 2),
                ("src/main.rs".to_string(), 13, 3),
            ]
        );
    }

    #[test]
    fn changed_lines_rows_total_every_file() {
        let rows = changed_lines_rows(&sample_pull_request().files);
        let values: Vec<&RowValue> = rows.iter().map(|(_, value, _)| value).collect();
        assert_eq!(values, [&RowValue::Added(10), &RowValue::Removed(4)]);
    }

    #[test]
    fn changed_lines_table_never_runs_into_the_footer() {
        let file = sample_pull_request().files.remove(0);
        let mut tables_moved = 0;
        for count in 1..=80 {
            let files = vec![file.clone(); count];
            let mut pdf = Pdf::new("t", "m").expect("pdf");
            pdf.draw_block(&heading(CHANGED_FILES_TITLE, BODY_SIZE + 5.0));
            pdf.draw_blocks(&build_changed_file_blocks(&files));
            let file_pages = pdf.current_page();

            let mut pdf = Pdf::new("t", "m").expect("pdf");
            pdf.draw_changed_files_chapter(&files);
            // `draw_kv_table` leaves 8 mm below its last rule.
            assert!(pdf.cursor_y + 8.0 >= CONTENT_BOTTOM_MM, "{count} files");
            tables_moved += pdf.current_page() - file_pages;
        }
        assert!(tables_moved > 0, "no file count exercised the page break");
    }

    #[test]
    fn export_pr_without_changed_files_leaves_the_chapter_out() {
        let workspace = tempdir().expect("workspace");
        let page_count = |prs: &[PullRequestDetail]| {
            let path = export_pr(workspace.path(), prs, "gemma").expect("export");
            let bytes = std::fs::read(&path).expect("read pdf");
            printpdf::PdfDocument::parse(
                &bytes,
                &printpdf::PdfParseOptions::default(),
                &mut Vec::new(),
            )
            .expect("parse pdf")
            .pages
            .len()
        };
        let mut pr = sample_pull_request();
        assert_eq!(page_count(std::slice::from_ref(&pr)), 4);
        pr.files.clear();
        assert_eq!(page_count(std::slice::from_ref(&pr)), 3);
    }

    #[test]
    fn check_status_style_colors_each_bucket() {
        assert_eq!(check_status_style("pass"), ("PASS", STATUS_GREEN));
        assert_eq!(check_status_style("fail"), ("FAIL", STATUS_RED));
        assert_eq!(check_status_style("pending"), ("PENDING", STATUS_AMBER));
        assert_eq!(check_status_style("skipping"), ("SKIPPED", GRID_COLOR));
        assert_eq!(check_status_style("cancel"), ("CANCELLED", GRID_COLOR));
        // An unrecognised bucket (e.g. a GitLab job status with no clean
        // mapping) renders as a neutral "UNKNOWN" rather than guessing.
        assert_eq!(check_status_style(""), ("UNKNOWN", GRID_COLOR));
    }

    #[test]
    fn checks_heading_and_fallback_line_carry_the_right_text() {
        assert_eq!(checks_heading_block().spans[0].text, "Checks");
        assert_eq!(no_checks_block().spans[0].text, "No checks reported.");
    }

    #[test]
    fn checks_divider_aligns_with_the_longest_check_name() {
        let fonts = Pdf::new("t", "m").expect("pdf").fonts;
        let short = vec![PullRequestCheck {
            name: "build".to_string(),
            bucket: "pass".to_string(),
        }];
        let long = vec![PullRequestCheck {
            name: "integration-tests-matrix".to_string(),
            bucket: "pass".to_string(),
        }];
        let short_divider = checks_divider_mm(&short, &fonts);
        let long_divider = checks_divider_mm(&long, &fonts);
        assert!(
            long_divider > short_divider,
            "a longer check name should push the status column further right"
        );
    }

    #[test]
    fn paginate_checks_rows_is_one_page_when_empty() {
        let (pages, cursor) = paginate_checks_rows(&[], CONTENT_TOP_MM);
        assert_eq!(pages, 1);
        assert_eq!(cursor, CONTENT_TOP_MM, "no rows means no cursor movement");
    }

    #[test]
    fn paginate_checks_rows_breaks_onto_a_fresh_page_when_full() {
        let checks: Vec<PullRequestCheck> = (0..80)
            .map(|i| PullRequestCheck {
                name: format!("job-{i}"),
                bucket: "pass".to_string(),
            })
            .collect();
        let (pages, _) = paginate_checks_rows(&checks, CONTENT_TOP_MM);
        assert!(pages > 1, "80 checks should overflow a single page");
    }

    #[test]
    fn export_pr_paginates_a_pull_request_with_many_checks() {
        let workspace = tempdir().expect("workspace");
        let mut pr = sample_pull_request();
        pr.checks = (0..80)
            .map(|i| crate::git::PullRequestCheck {
                name: format!("job-{i}"),
                bucket: "pass".to_string(),
            })
            .collect();
        let path = export_pr(workspace.path(), std::slice::from_ref(&pr), "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn comment_blocks_list_every_comment_in_order() {
        let issue = sample_issue();
        let blocks = build_comment_blocks(&issue.comments);
        let texts: Vec<String> = blocks
            .iter()
            .map(|block| block.spans.iter().map(|span| span.text.as_str()).collect())
            .collect();
        let dave = texts
            .iter()
            .position(|text| text.starts_with("dave"))
            .expect("dave");
        let erin = texts
            .iter()
            .position(|text| text.starts_with("erin"))
            .expect("erin");
        assert!(dave < erin, "{texts:?}");
        assert!(texts.iter().any(|text| text == "Reproduced."), "{texts:?}");
        // The body is rendered from its Markdown.
        assert!(
            blocks.iter().any(|block| block
                .spans
                .iter()
                .any(|span| span.bold && span.text == "#18")),
            "{texts:?}"
        );
        assert!(blocks.last().unwrap().space_after_mm >= SECTION_GAP_MM);
    }

    #[test]
    fn comment_blocks_say_so_when_there_are_none() {
        let blocks = build_comment_blocks(&[]);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1].spans[0].text, "No comments.");
    }

    #[test]
    fn export_pr_paginates_many_comments_and_keeps_toc_in_step() {
        let mut pr = sample_pull_request();
        pr.comments = (1..=200)
            .map(|n| IssueComment {
                author: "dave".to_string(),
                date: format!("2026-06-02 09:{:02}:00", n % 60),
                body: format!("Comment {n}."),
            })
            .collect();
        let workspace = tempdir().expect("workspace");
        let mut second = sample_pull_request();
        second.number = 43;
        second.comments.clear();
        let path = export_pr(workspace.path(), &[pr.clone(), second], "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));

        // Redo the page arithmetic `export_pr` does and check it against a
        // real draw of the first pull request.
        let mut pdf = Pdf::new("t", "m").expect("pdf");
        let header_height = pr_header_height_mm(&pr, &pdf.fonts);
        let start_cursor = (CONTENT_TOP_MM - header_height).max(CONTENT_BOTTOM_MM);
        let (file_pages, cursor) = paginate_from(
            &build_changed_file_blocks(&pr.files),
            &pdf.fonts,
            start_cursor,
        );
        let (comment_pages, cursor) =
            paginate_from(&build_comment_blocks(&pr.comments), &pdf.fonts, cursor);
        let (heading_pages, cursor) = paginate_from(
            std::slice::from_ref(&checks_heading_block()),
            &pdf.fonts,
            cursor,
        );
        let (rows_pages, _) = paginate_checks_rows(&pr.checks, cursor);
        let pages = file_pages + (comment_pages - 1) + (heading_pages - 1) + (rows_pages - 1);
        assert!(pages > 1, "the comments should spill over");
        let before = pdf.current_page();
        pdf.draw_pr_detail_page(&pr);
        assert_eq!(pdf.current_page() - before + 1, pages);
    }

    #[test]
    fn toc_wraps_a_long_title_clear_of_the_page_number() {
        let pdf = Pdf::new("t", "m").expect("pdf");
        let title = "#1239 [#1238] walbridge: a WAL protocol proxy that enables a PG18 \
                     primary to stream its WAL to a PG19 replica";
        let lines = toc_title_lines(title, true, &pdf.fonts);
        assert!(lines.len() > 1, "the title should wrap: {lines:?}");
        assert_eq!(lines.join(" "), title);
        let number = pdf.fonts.text_width_mm("0000", false, false, TOC_SIZE);
        for line in &lines {
            let width = pdf.fonts.text_width_mm(line, false, false, TOC_SIZE);
            assert!(
                width + number < USABLE_WIDTH_MM,
                "{line:?} reaches the page number"
            );
        }
        assert_eq!(
            toc_title_lines("#1 Short", true, &pdf.fonts),
            vec!["#1 Short"]
        );
    }

    #[test]
    fn toc_page_count_matches_the_drawn_table_of_contents() {
        let mut pdf = Pdf::new("t", "m").expect("pdf");
        let long = "A pull request title long enough to wrap onto a second line of the \
                    table of contents, and then some more words to be sure";
        let titles: Vec<String> = (0..60)
            .map(|n| {
                if n % 3 == 0 {
                    format!("#{n} {long}")
                } else {
                    format!("#{n} Short")
                }
            })
            .collect();
        let entries: Vec<(&str, bool)> = titles.iter().map(|t| (t.as_str(), true)).collect();
        let pages = toc_page_count(&entries, &pdf.fonts);
        assert!(pages > 1, "60 entries should overflow one page");
        let rows: Vec<(&str, usize, Option<TocIcon>)> = titles
            .iter()
            .map(|t| (t.as_str(), 3, Some(TocIcon::Check)))
            .collect();
        pdf.new_page();
        let before = pdf.current_page();
        pdf.draw_toc(&rows);
        assert_eq!(pdf.current_page() - before + 1, pages);
    }

    fn sample_issue() -> IssueDetail {
        IssueDetail {
            number: 17,
            title: "Crash on startup".to_string(),
            author: "alice".to_string(),
            created_at: "2026-06-01 12:30:45".to_string(),
            updated_at: "2026-06-02 08:00:00".to_string(),
            milestone: "1.0".to_string(),
            comment_count: 2,
            assignees: vec!["bob".to_string()],
            labels: vec!["bug".to_string(), "urgent".to_string()],
            body: "It **crashes** right away.\n\n## Steps\n\n1. Start it\n2. Wait\n\n```sh\norangu\n```\n"
                .to_string(),
            comments: vec![
                IssueComment {
                    author: "dave".to_string(),
                    date: "2026-06-02 09:00:00".to_string(),
                    body: "Reproduced.".to_string(),
                },
                IssueComment {
                    author: "erin".to_string(),
                    date: "2026-06-02 10:00:00".to_string(),
                    body: "Fixed by **#18**.".to_string(),
                },
            ],
            url: "https://github.com/o/r/issues/17".to_string(),
        }
    }

    #[test]
    fn export_issue_renders_stats_toc_and_pages() {
        let workspace = tempdir().expect("workspace");
        let issues = vec![sample_issue()];
        let path = export_issue(workspace.path(), &issues, "gemma").expect("export");
        assert!(path.exists());
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.ends_with("-issue.pdf"), "{name}");
        // Like the pr export, the branch is not part of the filename.
        assert!(!name.contains("nobranch"), "{name}");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn export_issue_with_no_issues_still_writes_a_pdf() {
        let workspace = tempdir().expect("workspace");
        let path = export_issue(workspace.path(), &[], "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn export_issue_paginates_a_long_description_and_keeps_toc_in_step() {
        // A description long enough to spill across several pages, followed
        // by a second issue: the second issue's table-of-contents page
        // number must match where it is actually drawn.
        let mut long = sample_issue();
        long.body = (1..=400)
            .map(|n| format!("Line {n} of a very long description."))
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut second = sample_issue();
        second.number = 18;
        second.comments.clear();
        let issues = vec![long, second];

        let workspace = tempdir().expect("workspace");
        let path = export_issue(workspace.path(), &issues, "gemma").expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));

        // Redo the page arithmetic `export_issue` does and check it against
        // a real draw of the first issue.
        let mut pdf = Pdf::new("t", "m").expect("pdf");
        let header_height = issue_header_height_mm(&issues[0], &pdf.fonts);
        let start_cursor = (CONTENT_TOP_MM - header_height).max(CONTENT_BOTTOM_MM);
        let (description_pages, cursor_after) = paginate_from(
            &build_issue_description_blocks(&issues[0]),
            &pdf.fonts,
            start_cursor,
        );
        let (comment_pages, _) = paginate_from(
            &build_comment_blocks(&issues[0].comments),
            &pdf.fonts,
            cursor_after,
        );
        let pages = description_pages + comment_pages - 1;
        assert!(pages > 1, "the long description should spill over");
        let before = pdf.current_page();
        pdf.draw_issue_detail_page(&issues[0]);
        assert_eq!(pdf.current_page() - before + 1, pages);
    }

    #[test]
    fn issue_stats_rows_count_assigned_and_unassigned() {
        let assigned = sample_issue();
        let mut unassigned = sample_issue();
        unassigned.number = 18;
        unassigned.assignees.clear();
        unassigned.created_at = "2026-07-01 00:00:00".to_string();
        unassigned.url = "https://github.com/o/r/issues/18".to_string();
        let issues = vec![assigned, unassigned];
        let rows = issue_stats_rows("o/r", &issues);
        assert_eq!(find_row_text(&rows, "Repository"), Some(("o/r", false)));
        assert_eq!(find_row_text(&rows, "Open"), Some(("2", false)));
        assert_eq!(find_row_text(&rows, "Assigned"), Some(("1", false)));
        assert_eq!(find_row_text(&rows, "Unassigned"), Some(("1", false)));
        let value = |label: &str| {
            rows.iter()
                .find(|(key, _, _)| key == label)
                .map(|(_, value, _)| value.clone())
        };
        assert_eq!(
            value("Oldest"),
            Some(RowValue::LinkWithText(
                "https://github.com/o/r/issues/17".to_string(),
                "2026-06-01 12:30:45".to_string(),
            ))
        );
        assert_eq!(
            value("Newest"),
            Some(RowValue::LinkWithText(
                "https://github.com/o/r/issues/18".to_string(),
                "2026-07-01 00:00:00".to_string(),
            ))
        );
    }

    #[test]
    fn issue_stats_rows_use_na_when_empty_and_blank_oldest_for_a_single_issue() {
        let rows = issue_stats_rows("o/r", &[]);
        assert_eq!(find_row_text(&rows, "Open"), Some(("0", false)));
        assert_eq!(find_row_text(&rows, "Oldest"), Some(("N/A", false)));
        assert_eq!(find_row_text(&rows, "Newest"), Some(("N/A", false)));

        let rows = issue_stats_rows("o/r", &[sample_issue()]);
        assert_eq!(find_row_text(&rows, "Oldest"), Some(("", false)));
        assert!(matches!(
            rows.iter().find(|(key, _, _)| key == "Newest"),
            Some((_, RowValue::LinkWithText(_, _), false))
        ));
    }

    #[test]
    fn issue_header_rows_report_every_field_and_bold_missing_assignees() {
        let issue = sample_issue();
        let rows = issue_header_rows(&issue);
        assert_eq!(find_row_text(&rows, "Author"), Some(("alice", false)));
        assert_eq!(
            find_row_text(&rows, "Link"),
            Some(("https://github.com/o/r/issues/17", false))
        );
        assert_eq!(
            find_row_text(&rows, "Created"),
            Some(("2026-06-01 12:30:45", false))
        );
        assert_eq!(find_row_text(&rows, "Milestone"), Some(("1.0", false)));
        assert_eq!(find_row_text(&rows, "Comments"), Some(("2", false)));
        assert_eq!(find_row_text(&rows, "Assignees"), Some(("bob", false)));
        assert_eq!(find_row_text(&rows, "Labels"), Some(("bug, urgent", false)));

        let mut bare = sample_issue();
        bare.milestone.clear();
        bare.assignees.clear();
        bare.labels.clear();
        let rows = issue_header_rows(&bare);
        assert_eq!(find_row_text(&rows, "Milestone"), Some(("none", false)));
        // An unassigned issue's "none" is bold so it catches the eye.
        assert_eq!(find_row_text(&rows, "Assignees"), Some(("none", true)));
        assert_eq!(find_row_text(&rows, "Labels"), Some(("none", false)));
    }

    #[test]
    fn issue_title_block_links_to_the_forge() {
        let block = issue_title_block(&sample_issue());
        assert_eq!(block.spans[0].text, "#17 Crash on startup");
        assert!(block.spans[0].bold);
        assert_eq!(
            block.link.as_deref(),
            Some("https://github.com/o/r/issues/17")
        );
    }

    #[test]
    fn issue_description_blocks_render_markdown_or_a_fallback() {
        let blocks = build_issue_description_blocks(&sample_issue());
        assert_eq!(blocks[0].spans[0].text, "Description");
        assert!(blocks[0].spans[0].bold);
        // The body's Markdown is rendered: bold emphasis, a heading, list
        // items, and the code block each end up in their own blocks.
        let texts: Vec<String> = blocks
            .iter()
            .map(|block| {
                block
                    .spans
                    .iter()
                    .map(|span| span.text.clone())
                    .collect::<String>()
            })
            .collect();
        assert!(texts.iter().any(|text| text.contains("Steps")), "{texts:?}");
        assert!(
            texts.iter().any(|text| text.contains("orangu")),
            "{texts:?}"
        );
        assert!(
            blocks.iter().any(|block| block
                .spans
                .iter()
                .any(|span| span.bold && span.text == "crashes")),
            "{texts:?}"
        );
        // The last block carries the extra gap ahead of the comments.
        assert!(blocks.last().unwrap().space_after_mm >= SECTION_GAP_MM);

        let mut bare = sample_issue();
        bare.body = "   ".to_string();
        let blocks = build_issue_description_blocks(&bare);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[1].spans[0].text, "No description.");
    }

    #[test]
    fn duplicate_chapters_group_by_percentage() {
        let workspace = tempdir().expect("workspace");
        let report = DuplicatesReport {
            root: workspace.path().to_path_buf(),
            threshold: 0.80,
            files_scanned: 4,
            functions_analyzed: 8,
            scope: orangu::duplicates::Scope::Project,
            pairs: vec![
                orangu::duplicates::DuplicatePair {
                    a: duplicate_location("a.rs", "foo", 1),
                    b: duplicate_location("b.rs", "bar", 20),
                    similarity: 1.0,
                },
                orangu::duplicates::DuplicatePair {
                    a: duplicate_location("c.rs", "qux", 5),
                    b: duplicate_location("d.rs", "quux", 40),
                    similarity: 1.0,
                },
                orangu::duplicates::DuplicatePair {
                    a: duplicate_location("e.rs", "baz", 5),
                    b: duplicate_location("f.rs", "corge", 40),
                    similarity: 0.90,
                },
            ],
        };
        // No git repo in the tempdir, so locations are plain (unlinked) text.
        let linker = SourceLinker::new(workspace.path());
        let chapters = build_duplicate_chapters(&report, &linker);
        // Two distinct percentages → two chapters, titled by percentage.
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].0, "100% similar");
        assert_eq!(chapters[1].0, "90% similar");
        // First chapter: heading + 2 pairs × (sub-heading + 2 locations) = 5 blocks.
        assert_eq!(chapters[0].1.len(), 1 + 2 * 3);
        // The location text uses the `path:start–end` form.
        let location_texts: Vec<&str> = chapters[1].1[1..]
            .iter()
            .flat_map(|block| block.spans.iter())
            .map(|span| span.text.as_str())
            .collect();
        assert!(location_texts.contains(&"e.rs:5–13"));
    }

    #[test]
    fn forge_links_use_github_and_gitlab_formats() {
        use crate::git::forge_web_from_url as parse;
        let gh = parse("https://github.com/owner/repo.git").expect("github");
        assert_eq!(
            gh.blob_url("main", "src/a.rs", 10, 20),
            "https://github.com/owner/repo/blob/main/src/a.rs#L10-L20"
        );
        let ssh = parse("git@github.com:owner/repo.git").expect("github ssh");
        assert_eq!(
            ssh.blob_url("main", "src/a.rs", 7, 7),
            "https://github.com/owner/repo/blob/main/src/a.rs#L7"
        );
        let gl = parse("https://gitlab.com/group/proj").expect("gitlab");
        assert_eq!(
            gl.blob_url("dev", "x.rs", 3, 9),
            "https://gitlab.com/group/proj/-/blob/dev/x.rs#L3-9"
        );
        // Unknown hosts are not linked.
        assert!(parse("https://example.com/owner/repo.git").is_none());
    }

    #[test]
    fn export_review_with_appendix_writes_a_pdf() {
        let workspace = tempdir().expect("workspace");
        let markdown = "## Code\n\n- **a.rs:2**: boom\n\n## Conclusion\n\n\
                        **orangu rejects this patch**";
        let appendix = vec![AutoReviewAppendixEntry {
            category: "Code".to_string(),
            finding: "**a.rs:2**: boom".to_string(),
            path: "a.rs".to_string(),
            start_line: 1,
            code: vec![
                "fn a() {}".to_string(),
                "fn b() {}".to_string(),
                "fn c() {}".to_string(),
            ],
            highlight: Some((2, 2)),
        }];
        let path = export_review(workspace.path(), markdown, "model", &appendix).expect("export");
        assert!(path.exists());
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn build_appendix_blocks_groups_by_category_with_heading() {
        // No entries: no appendix at all (an interactive `/review`).
        assert!(build_appendix_blocks(&[]).is_empty());

        let appendix = vec![
            AutoReviewAppendixEntry {
                category: "Code".to_string(),
                finding: "**a.rs:2**: boom".to_string(),
                path: "a.rs".to_string(),
                start_line: 1,
                code: vec!["fn b() {}".to_string()],
                highlight: Some((2, 2)),
            },
            AutoReviewAppendixEntry {
                category: "Code".to_string(),
                finding: "**a.rs:5**: bang".to_string(),
                path: "a.rs".to_string(),
                start_line: 4,
                code: vec!["fn c() {}".to_string()],
                highlight: Some((5, 5)),
            },
        ];
        let blocks = build_appendix_blocks(&appendix);
        // The "Appendix" title plus one "Code" heading (shared by both
        // findings, not repeated), each finding, and each code line.
        let headings: Vec<&str> = blocks
            .iter()
            .filter(|block| block.size > BODY_SIZE)
            .flat_map(|block| block.spans.iter().map(|span| span.text.as_str()))
            .collect();
        assert_eq!(headings, vec!["Appendix", "Code"]);
        // A code span carries an explicit colour (syntax highlighting).
        assert!(
            blocks
                .iter()
                .flat_map(|block| &block.spans)
                .any(|span| span.color.is_some())
        );
    }

    #[test]
    fn build_appendix_blocks_highlights_only_the_recorded_line() {
        // A window of `let` lines; only line 2 (the recorded line) is
        // syntax-highlighted, the ±context lines stay plain.
        let appendix = vec![AutoReviewAppendixEntry {
            category: "Code".to_string(),
            finding: "**a.rs:2**: boom".to_string(),
            path: "a.rs".to_string(),
            start_line: 1,
            code: vec![
                "let a = 1;".to_string(),
                "let b = 2;".to_string(),
                "let c = 3;".to_string(),
            ],
            highlight: Some((2, 2)),
        }];
        let blocks = build_appendix_blocks(&appendix);
        // The code-line blocks are the `CODE_SIZE` ones (not the headings or the
        // body-size finding line), in source order.
        let code_blocks: Vec<&Block> = blocks
            .iter()
            .filter(|block| (block.size - CODE_SIZE).abs() < f32::EPSILON)
            .collect();
        assert_eq!(code_blocks.len(), 3);
        // Each line carries a grey gutter span; a line is "highlighted" when its
        // code spans (beyond that gutter) are coloured and bold.
        let highlighted = |block: &Block| {
            block
                .spans
                .iter()
                .skip(1)
                .any(|s| s.color.is_some() && s.bold)
        };
        assert!(!highlighted(code_blocks[0]), "context line 1 must be plain");
        assert!(
            highlighted(code_blocks[1]),
            "recorded line 2 must be highlighted and bold"
        );
        assert!(!highlighted(code_blocks[2]), "context line 3 must be plain");
        // Context lines stay non-bold.
        assert!(
            code_blocks[0].spans.iter().all(|s| !s.bold),
            "context line 1 must not be bold"
        );
    }

    #[test]
    fn appendix_uses_a_light_theme_with_dark_text() {
        // A light theme must load so the recorded line's colours are readable on
        // the white page (the dark terminal theme would be too faint).
        let theme = appendix_theme().expect("a light syntect theme is available");
        // Its default foreground is dark (well under mid-grey), not light.
        let fg = theme.settings.foreground.expect("theme has a foreground");
        let brightness = (u32::from(fg.r) + u32::from(fg.g) + u32::from(fg.b)) / 3;
        assert!(
            brightness < 128,
            "foreground should be dark, got {brightness}"
        );
    }

    #[test]
    fn parse_sections_splits_categories_and_counts_entries() {
        let report = "## Overall\n\nNo issues found\n\n## Code\n\n\
                      - src/main.rs:1: a\n- src/main.rs:2: b\n\n## Conclusion\n\n\
                      **orangu rejects this patch**";
        let sections = parse_sections(report);
        let titles: Vec<&str> = sections.iter().map(|s| s.title.as_str()).collect();
        assert_eq!(titles, vec!["Overall", "Code", "Conclusion"]);
        assert_eq!(sections[0].entry_count, 0);
        assert_eq!(sections[1].entry_count, 2);
        // Each category's blocks lead with its bold, larger heading.
        assert!(
            sections[1]
                .blocks
                .iter()
                .any(|b| b.size > BODY_SIZE && b.spans.iter().any(|s| s.bold))
        );
    }

    #[test]
    fn overall_verdict_reads_the_conclusion() {
        assert_eq!(
            overall_verdict("## Conclusion\n\n**orangu approves this patch**"),
            Verdict::Approved
        );
        assert_eq!(
            overall_verdict("## Conclusion\n\n**orangu rejects this patch**"),
            Verdict::Rejected
        );
        assert_eq!(
            overall_verdict("## Conclusion\n\n**orangu could not review all of this patch**"),
            Verdict::Incomplete
        );
        assert_eq!(overall_verdict("**Patch approved**"), Verdict::Approved);
        assert_eq!(overall_verdict("**Patch rejected**"), Verdict::Rejected);
    }

    #[test]
    fn export_review_with_unreviewed_files_is_rejected() {
        use orangu::tui::{ReviewEntry, ReviewStatus};

        // A `/review` (or `/auto_review`) the user left with files not reviewed
        // still has a report to export, and that report rejects the patch.
        let files = vec![
            ReviewEntry {
                path: "a.txt".to_string(),
                status: ReviewStatus::Approved,
                diff_lines: vec!["+x".to_string()],
                patch: String::new(),
            },
            ReviewEntry {
                path: "b.txt".to_string(),
                status: ReviewStatus::Unreviewed,
                diff_lines: vec!["+y".to_string()],
                patch: String::new(),
            },
        ];
        let (_lines, markdown) = crate::review::review_exit_output(&files, &[], &[], "gemma");
        assert!(markdown.contains("Not reviewed: **b.txt**"));
        // A file left unreviewed rejects the patch (so the banner is red).
        assert_eq!(overall_verdict(&markdown), Verdict::Rejected);

        // The export still succeeds and writes a PDF.
        let workspace = tempdir().expect("workspace");
        let path = export_review(workspace.path(), &markdown, "model", &[]).expect("export");
        assert!(path.exists());
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn civil_from_days_matches_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        // 2021-01-01 is 18628 days after the epoch.
        assert_eq!(civil_from_days(18628), (2021, 1, 1));
    }

    #[test]
    fn days_from_civil_inverts_civil_from_days() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(days_from_civil(2021, 1, 1), 18628);
        // Round-trip across month/year boundaries, including a leap February.
        for day in [18627, 18628, 18658, 18659, 19058, 19059, 19082] {
            let (y, m, d) = civil_from_days(day);
            assert_eq!(days_from_civil(y, m, d), day);
        }
    }

    #[test]
    fn month_day_range_covers_whole_months() {
        // January 2021: day 18628 through 18658 (31 days).
        assert_eq!(month_day_range(2021, 1), (18628, 18658));
        // December rolls into the next year.
        let (first, last) = month_day_range(2021, 12);
        assert_eq!(civil_from_days(first as i64), (2021, 12, 1));
        assert_eq!(civil_from_days(last as i64), (2021, 12, 31));
    }

    #[test]
    fn bar_layout_always_fits_within_usable_width() {
        let usable_width = PAGE_WIDTH_MM - 2.0 * MARGIN_MM;
        // A modest count (a couple of years) uses the full 2mm gap.
        let (bar_width, bar_gap) = bar_layout(usable_width, 24);
        assert!((bar_width * 24.0 + bar_gap * 23.0 - usable_width).abs() < 0.01);
        assert_eq!(bar_gap, 2.0);

        // A long history (many years of months) still fits the page: the gap
        // shrinks well below 2mm rather than letting the bars overflow.
        let many = 90;
        let (bar_width, bar_gap) = bar_layout(usable_width, many);
        let total_width = bar_width * many as f32 + bar_gap * (many as f32 - 1.0);
        assert!(
            total_width <= usable_width + 0.01,
            "bars must not overflow the page: {total_width} > {usable_width}"
        );
        assert!(bar_gap < 2.0);
    }

    #[test]
    fn export_statistics_writes_a_pdf_with_no_activity() {
        // Deliberately doesn't call `append_activity`: that (like
        // `crate::activity_log::read_activity`, which this exercises)
        // resolves under the real `~/.orangu`, which unit tests must never
        // write to. A fresh, non-Git workspace's log reads back empty,
        // exercising the empty-history path (heatmap and Total page still
        // render; by-author and year pages are skipped).
        let workspace = tempdir().expect("workspace");
        let path = export_statistics(workspace.path(), "model", false).expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }

    #[test]
    fn export_statistics_writes_a_pdf_with_commit_history() {
        // A real Git repo's commit history is safe to read here (unlike the
        // turn log, `git log` never touches `~/.orangu`), and exercises the
        // by-author and per-year pages the empty-history test above skips.
        let workspace = tempdir().expect("workspace");
        crate::git::init_git_for_test(workspace.path());
        std::fs::write(workspace.path().join("a.txt"), "one\n").expect("write");
        crate::git::git_run(workspace.path(), &["add", "."]);
        crate::git::git_run(workspace.path(), &["commit", "-m", "first"]);

        let path = export_statistics(workspace.path(), "model", false).expect("export");
        let bytes = std::fs::read(&path).expect("read pdf");
        assert!(bytes.starts_with(b"%PDF"));
    }
}
