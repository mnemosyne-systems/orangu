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

use std::collections::{BTreeMap, HashSet};

use serde::Serialize;

use super::{
    AUTO_REVIEW_CATEGORIES, AutoReviewState, ORANGU_URL, auto_review_finding_line_range,
    auto_review_finding_location_parts, generated_by_markdown,
};
use orangu::tui::ReviewStatus;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ReviewVerdict {
    Approved,
    Rejected,
    /// Nothing was rejected, but part of the review did not run.
    Incomplete,
}

impl ReviewVerdict {
    pub(crate) fn sentence(self) -> &'static str {
        match self {
            ReviewVerdict::Approved => "orangu approves this patch",
            ReviewVerdict::Rejected => "orangu rejects this patch",
            ReviewVerdict::Incomplete => "orangu could not review all of this patch",
        }
    }

    /// The sentence with `orangu` linked to the project site.
    pub(crate) fn markdown(self) -> String {
        self.sentence()
            .replacen("orangu", &format!("[orangu]({ORANGU_URL})"), 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum FileStatus {
    Approved,
    Rejected,
    NotReviewed,
    NotFullyReviewed,
}

#[derive(Debug, Serialize)]
pub(crate) struct ReviewedFile {
    pub(crate) path: String,
    pub(crate) status: FileStatus,
    /// The new-file lines the diff shows, the ones a forge takes comments on.
    #[serde(skip)]
    pub(crate) lines: BTreeMap<usize, String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub(crate) struct ReviewFinding {
    pub(crate) category: &'static str,
    pub(crate) path: Option<String>,
    pub(crate) start_line: Option<usize>,
    pub(crate) end_line: Option<usize>,
    pub(crate) severity: Option<String>,
    pub(crate) needs_verification: bool,
    pub(crate) text: String,
}

#[derive(Debug, Serialize)]
pub(crate) struct ReviewReport {
    pub(crate) version: u32,
    pub(crate) orangu: &'static str,
    pub(crate) model: String,
    pub(crate) base: Option<String>,
    pub(crate) head: Option<String>,
    pub(crate) verdict: ReviewVerdict,
    pub(crate) files: Vec<ReviewedFile>,
    pub(crate) findings: Vec<ReviewFinding>,
    pub(crate) errors: Vec<String>,
}

impl ReviewReport {
    pub(crate) fn new(state: &AutoReviewState, base: Option<&str>, head: Option<String>) -> Self {
        let files: Vec<ReviewedFile> = state
            .files
            .iter()
            .enumerate()
            .map(|(index, file)| ReviewedFile {
                path: file.path.clone(),
                status: match file.status {
                    ReviewStatus::Approved => FileStatus::Approved,
                    ReviewStatus::Rejected => FileStatus::Rejected,
                    ReviewStatus::Unreviewed if state.incomplete.contains(&index) => {
                        FileStatus::NotFullyReviewed
                    }
                    ReviewStatus::Unreviewed => FileStatus::NotReviewed,
                },
                lines: new_file_lines(&file.patch),
            })
            .collect();
        let findings = AUTO_REVIEW_CATEGORIES
            .iter()
            .zip(&state.sections)
            .flat_map(|(category, section)| section.iter().map(move |text| (*category, text)))
            .filter(|(_, text)| !state.failures.contains(text))
            .map(|(category, text)| parse_finding(category, text))
            .collect();
        Self {
            version: 1,
            orangu: crate::VERSION,
            model: state.model.clone(),
            base: base.map(str::to_string),
            head,
            verdict: state.verdict(),
            files,
            findings,
            errors: state.failures.clone(),
        }
    }

    pub(crate) fn nothing_to_review(base: Option<&str>, head: Option<String>) -> Self {
        Self {
            version: 1,
            orangu: crate::VERSION,
            model: String::new(),
            base: base.map(str::to_string),
            head,
            verdict: ReviewVerdict::Approved,
            files: Vec::new(),
            findings: Vec::new(),
            errors: Vec::new(),
        }
    }

    pub(crate) fn not_reviewed(&self) -> usize {
        self.files
            .iter()
            .filter(|file| {
                matches!(
                    file.status,
                    FileStatus::NotReviewed | FileStatus::NotFullyReviewed
                )
            })
            .count()
    }

    pub(crate) fn file(&self, path: &str) -> Option<&ReviewedFile> {
        self.files.iter().find(|file| file.path == path)
    }

    /// The summary comment. Errors are left out: they can name the model
    /// server's address, and the comment may be public.
    pub(crate) fn summary(&self, listed: &HashSet<usize>, inline: usize) -> String {
        let mut out = format!("**{}**\n", self.verdict.markdown());
        if self.verdict == ReviewVerdict::Incomplete && self.not_reviewed() == 0 {
            out.push_str("\nEvery file was reviewed, but the pass over the whole change failed.\n");
        }
        if inline > 0 {
            let (noun, verb) = if inline == 1 {
                ("finding", "is")
            } else {
                ("findings", "are")
            };
            out.push_str(&format!("\n{inline} {noun} {verb} on the changed lines.\n"));
        }
        let mut category = "";
        for (index, finding) in self.findings.iter().enumerate() {
            if !listed.contains(&index) {
                continue;
            }
            if finding.category != category {
                category = finding.category;
                out.push_str(&format!("\n### {category}\n\n"));
            }
            let location = finding.location();
            let label = finding.label();
            let text = comment_text(&finding.text).replace('\n', "\n  ");
            out.push_str("- ");
            if !location.is_empty() {
                out.push_str(&format!("**{}**: ", comment_text(&location)));
            }
            out.push_str(&format!("{label}{text}\n"));
        }
        let pending: Vec<String> = self
            .files
            .iter()
            .filter_map(|file| {
                let label = match file.status {
                    FileStatus::Approved => return None,
                    FileStatus::Rejected => "Rejected",
                    FileStatus::NotReviewed => "Not reviewed",
                    FileStatus::NotFullyReviewed => "Not fully reviewed",
                };
                Some(format!("- {label}: **{}**\n", comment_text(&file.path)))
            })
            .collect();
        if !pending.is_empty() {
            out.push_str("\n### Files\n\n");
            out.extend(pending);
        }
        // GitHub refuses a comment over 65536 characters.
        const MAX_CHARS: usize = 60_000;
        if let Some((end, _)) = out.char_indices().nth(MAX_CHARS) {
            out.truncate(end);
            out.push_str("\n\n(shortened)\n");
        }
        out.push_str(&format!("\n{}", generated_by_markdown(&self.model)));
        if let Some(head) = &self.head {
            out.push_str(&format!(" for {}", &head[..head.len().min(10)]));
        }
        out
    }
}

impl ReviewFinding {
    fn location(&self) -> String {
        match (&self.path, self.start_line, self.end_line) {
            (Some(path), Some(start), Some(end)) if end > start => format!("{path}:{start}-{end}"),
            (Some(path), Some(start), _) => format!("{path}:{start}"),
            (Some(path), None, _) => path.clone(),
            (None, ..) => String::new(),
        }
    }

    pub(crate) fn label(&self) -> String {
        match (&self.severity, self.needs_verification) {
            (Some(severity), true) => format!("({severity}, needs verification) "),
            (Some(severity), false) => format!("({severity}) "),
            (None, true) => "(needs verification) ".to_string(),
            (None, false) => String::new(),
        }
    }
}

/// Model text as it goes into a public comment: it must not ping anyone, hide
/// text or forge a marker, or load an image.
pub(crate) fn comment_text(text: &str) -> String {
    text.replace('@', "@\u{200b}")
        .replace('<', "<\u{200b}")
        .replace("![", "!\\[")
}

fn parse_finding(category: &'static str, stored: &str) -> ReviewFinding {
    let (path, _) = auto_review_finding_location_parts(stored);
    let range = auto_review_finding_line_range(stored);
    let mut text = match path {
        Some(_) => stored[2..]
            .split_once("**")
            .map_or(stored, |(_, rest)| rest.trim_start_matches(':').trim()),
        None => stored,
    };
    let mut severity = None;
    let mut needs_verification = false;
    if let Some((label, rest)) = text
        .strip_prefix('(')
        .and_then(|rest| rest.split_once(") "))
    {
        let parts: Vec<&str> = label.split(", ").collect();
        let known = |part: &&str| {
            ["critical", "high", "medium", "low", "needs verification"].contains(part)
        };
        if parts.iter().all(known) {
            needs_verification = parts.contains(&"needs verification");
            severity = parts
                .iter()
                .find(|part| **part != "needs verification")
                .map(|part| part.to_string());
            text = rest;
        }
    }
    ReviewFinding {
        category,
        path: path.map(str::to_string),
        start_line: range.map(|(start, _)| start),
        end_line: range.map(|(_, end)| end),
        severity,
        needs_verification,
        text: text.to_string(),
    }
}

fn new_file_lines(patch: &str) -> BTreeMap<usize, String> {
    let mut lines = BTreeMap::new();
    let mut next = None;
    for line in patch.lines() {
        if let Some(header) = line.strip_prefix("@@ ") {
            next = header
                .split_whitespace()
                .find_map(|token| token.strip_prefix('+'))
                .and_then(|range| range.split(',').next()?.parse::<usize>().ok());
        } else if let Some(number) = next.as_mut()
            && let Some(text) = line.strip_prefix(['+', ' '])
        {
            lines.insert(*number, text.to_string());
            *number += 1;
        }
    }
    lines
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::commands::ReviewLaunch;
    use orangu::tui::ReviewEntry;

    pub(crate) const PATCH: &str = "diff --git a/src/a.rs b/src/a.rs\n--- a/src/a.rs\n+++ b/src/a.rs\n@@ -1,2 +1,3 @@\n one\n-old\n+two\n+three\n@@ -20 +21 @@ fn x()\n-y\n+z\n";

    pub(crate) fn state(statuses: &[(&str, ReviewStatus)]) -> AutoReviewState {
        AutoReviewState::new(ReviewLaunch {
            files: statuses
                .iter()
                .map(|(path, status)| ReviewEntry {
                    path: path.to_string(),
                    status: *status,
                    diff_lines: Vec::new(),
                    patch: PATCH.to_string(),
                })
                .collect(),
            immediate: true,
            deep: false,
        })
    }

    #[test]
    fn verdict_separates_rejected_from_not_reviewed() {
        use ReviewStatus::{Approved, Rejected, Unreviewed};
        for (statuses, expected) in [
            (vec![Approved, Approved], ReviewVerdict::Approved),
            (vec![Approved, Unreviewed], ReviewVerdict::Incomplete),
            (vec![Rejected, Unreviewed], ReviewVerdict::Rejected),
        ] {
            let files: Vec<_> = statuses.iter().map(|status| ("a", *status)).collect();
            assert_eq!(
                ReviewReport::new(&state(&files), None, None).verdict,
                expected
            );
        }
    }

    #[test]
    fn findings_are_split_into_fields() {
        let finding = parse_finding(
            "Security",
            "**src/a.rs:2-3**: (high, needs verification) unchecked input",
        );
        assert_eq!(finding.path.as_deref(), Some("src/a.rs"));
        assert_eq!((finding.start_line, finding.end_line), (Some(2), Some(3)));
        assert_eq!(finding.severity.as_deref(), Some("high"));
        assert!(finding.needs_verification);
        assert_eq!(finding.text, "unchecked input");

        let plain = parse_finding("Overall", "(mostly) fits together");
        assert_eq!(plain.path, None);
        assert_eq!(plain.severity, None);
        assert_eq!(plain.text, "(mostly) fits together");
    }

    #[test]
    fn diff_lines_are_numbered_in_the_new_file() {
        let lines = new_file_lines(PATCH);
        let expected = [(1, "one"), (2, "two"), (3, "three"), (21, "z")];
        assert_eq!(
            lines.into_iter().collect::<Vec<_>>(),
            expected.map(|(number, text)| (number, text.to_string()))
        );
    }

    #[test]
    fn comment_text_starts_no_html() {
        for text in ["<IMG src=x>", "<img src=x>", "<!-- hidden", "<Picture>"] {
            let safe = comment_text(text);
            assert_eq!(safe, text.replacen('<', "<\u{200b}", 1));
        }
    }

    #[test]
    fn errors_reach_the_json_but_not_the_summary() {
        let mut state = state(&[("src/a.rs", ReviewStatus::Unreviewed)]);
        state.record_failure(0, "Code", &anyhow::anyhow!("http://10.0.0.5 refused"));
        state.apply_category_result(0, 1, vec!["2: ask @someone <!-- hidden".to_string()]);
        let report = ReviewReport::new(&state, Some("main"), Some("0123456789abcdef".into()));

        let json = serde_json::to_value(&report).expect("json");
        assert_eq!(json["verdict"], "incomplete");
        assert_eq!(json["files"][0]["status"], "not_reviewed");
        assert_eq!(json["findings"].as_array().map(Vec::len), Some(1));
        assert!(json["errors"][0].as_str().unwrap().contains("10.0.0.5"));

        let summary = report.summary(&HashSet::from([0]), 0);
        assert!(!summary.contains("10.0.0.5"), "{summary}");
        assert!(!summary.contains("@someone"), "{summary}");
        assert!(!summary.contains("<!--"), "{summary}");
        assert!(summary.contains("**src/a.rs:2**"), "{summary}");
        assert!(summary.ends_with("for 0123456789"), "{summary}");
    }
}
