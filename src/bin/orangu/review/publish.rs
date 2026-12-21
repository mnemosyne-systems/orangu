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

use std::collections::{HashMap, HashSet};
use std::io::Write as _;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::report::{ReviewFinding, ReviewReport, comment_text};
use crate::git::count_pending_changes;

const SUMMARY_MARKER: &str = "<!-- orangu:auto_review -->";
const COMMENTS_FIELD: &str = "comments(first:100,after:$endCursor){nodes{databaseId body viewerDidAuthor} pageInfo{hasNextPage endCursor}}";
const THREADS_FIELD: &str = "reviewThreads(first:100,after:$endCursor){nodes{comments(first:1){nodes{body viewerDidAuthor}}} pageInfo{hasNextPage endCursor}}";

/// Runs `gh` with the arguments and optional standard input.
pub(crate) trait Gh {
    fn run(&mut self, args: &[&str], input: Option<&str>) -> Result<String>;
}

pub(crate) struct GhCli<'a> {
    pub(crate) repo_root: &'a Path,
}

impl Gh for GhCli<'_> {
    fn run(&mut self, args: &[&str], input: Option<&str>) -> Result<String> {
        let mut child = Command::new("gh")
            .args(args)
            .current_dir(self.repo_root)
            .stdin(if input.is_some() {
                Stdio::piped()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .context("--comment needs the gh CLI")?;
        // gh reads all of its input before it prints, so this cannot block on
        // a full output pipe; a failed write shows up in its exit status.
        if let (Some(input), Some(mut stdin)) = (input, child.stdin.take()) {
            let _ = stdin.write_all(input.as_bytes());
        }
        let output = child.wait_with_output().context("failed to run gh")?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(anyhow!("gh failed: {}", stderr.trim()));
        }
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    }
}

/// Fail before the model runs when the review could not be posted, or when its
/// line numbers would not be those of the pull request.
pub(crate) fn check_pull_request(
    gh: &mut dyn Gh,
    repo_root: &Path,
    number: u64,
    head: &str,
) -> Result<()> {
    let (changed, untracked) = count_pending_changes(repo_root)?;
    if changed > untracked {
        return Err(anyhow!(
            "--comment reviews the commit of the pull request, but tracked files \
             have local changes; commit, stash or restore them"
        ));
    }
    let path = format!("repos/{{owner}}/{{repo}}/pulls/{number}");
    let answer = gh
        .run(&["api", &path, "--jq", ".head.sha"], None)
        .with_context(|| format!("cannot read pull request #{number}"))?;
    let expected = answer.trim();
    if expected != head {
        return Err(anyhow!(
            "HEAD is {head}, but the head of pull request #{number} is {expected}; \
             check that commit out to review it"
        ));
    }
    Ok(())
}

/// Post the report: findings on changed lines as review comments, and
/// everything else in one summary comment that later runs update.
pub(crate) fn publish_review(
    gh: &mut dyn Gh,
    number: u64,
    head: &str,
    report: &ReviewReport,
) -> Result<()> {
    let mut posted: HashMap<String, Vec<String>> = HashMap::new();
    for (_, body) in own_nodes(gh, number, THREADS_FIELD, "reviewThreads")? {
        let body = body.replace("\r\n", "\n");
        if let Some(marker) = body.lines().last() {
            posted.entry(marker.to_string()).or_default().push(body);
        }
    }

    let mut listed = HashSet::new();
    let mut inline = 0;
    let mut new_indices = Vec::new();
    let mut comments = Vec::new();
    for (index, finding) in report.findings.iter().enumerate() {
        let Some((marker, comment)) = inline_comment(report, finding) else {
            listed.insert(index);
            continue;
        };
        // Lines with the same text share a marker, so a finding that no comment
        // there states goes in the summary.
        if let Some(bodies) = posted.get_mut(&marker) {
            match bodies.iter().position(|body| comment["body"] == **body) {
                Some(found) => {
                    bodies.swap_remove(found);
                }
                None => {
                    listed.insert(index);
                    continue;
                }
            }
        } else {
            new_indices.push(index);
            comments.push(comment);
        }
        inline += 1;
    }
    if !comments.is_empty() {
        let plural = if comments.len() == 1 { "" } else { "s" };
        let review = json!({
            "commit_id": head,
            "event": "COMMENT",
            "body": format!("orangu left {} comment{plural}.", comments.len()),
            "comments": comments,
        });
        let path = format!("repos/{{owner}}/{{repo}}/pulls/{number}/reviews");
        // GitHub refuses the whole review over one line it does not have in
        // its diff; the summary then carries the findings.
        if let Err(err) = send(gh, "POST", &path, &review) {
            eprintln!("Warning: the comments go in the summary instead: {err:#}");
            inline -= new_indices.len();
            listed.extend(new_indices);
        }
    }

    let body = json!({
        "body": format!("{SUMMARY_MARKER}\n{}", report.summary(&listed, inline)),
    });
    let summary = own_nodes(gh, number, COMMENTS_FIELD, "comments")?
        .into_iter()
        .find(|(_, body)| body.starts_with(SUMMARY_MARKER))
        .and_then(|(id, _)| id);
    match summary {
        Some(id) => {
            let path = format!("repos/{{owner}}/{{repo}}/issues/comments/{id}");
            send(gh, "PATCH", &path, &body)
        }
        None => {
            let path = format!("repos/{{owner}}/{{repo}}/issues/{number}/comments");
            send(gh, "POST", &path, &body)
        }
    }
    .with_context(|| format!("failed to comment on pull request #{number}"))
}

fn send(gh: &mut dyn Gh, method: &str, path: &str, body: &Value) -> Result<()> {
    gh.run(
        &["api", "--method", method, path, "--silent", "--input", "-"],
        Some(&body.to_string()),
    )
    .map(|_| ())
}

/// The review comment for a finding on a changed line and the marker that
/// identifies it, or `None` when its line is not in the diff.
fn inline_comment(report: &ReviewReport, finding: &ReviewFinding) -> Option<(String, Value)> {
    let path = finding.path.as_deref()?;
    let start = finding.start_line?;
    let lines = &report.file(path)?.lines;
    let text = lines.get(&start)?;
    // The line's text, not its number or the model's wording: both change
    // from one push to the next.
    let mut hasher = Sha256::new();
    for part in [path, finding.category, text.trim()] {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    let id: String = hasher.finalize()[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let marker = format!("<!-- orangu:auto_review:{id} -->");
    let mut comment = json!({
        "path": path,
        "side": "RIGHT",
        "line": start,
        "body": format!(
            "**{}**: {}{}\n\n{marker}",
            finding.category,
            finding.label(),
            comment_text(&finding.text),
        ),
    });
    if let Some(end) = finding.end_line
        && end > start
        && end - start < lines.len()
        && (start..=end).all(|line| lines.contains_key(&line))
    {
        comment["start_line"] = json!(start);
        comment["start_side"] = json!("RIGHT");
        comment["line"] = json!(end);
    }
    Some((marker, comment))
}

/// The pull request's comments written by this account, as `(id, body)`.
/// Anyone can write a marker, so only our own comments count.
fn own_nodes(
    gh: &mut dyn Gh,
    number: u64,
    field: &str,
    name: &str,
) -> Result<Vec<(Option<u64>, String)>> {
    let query = format!(
        "query=query($owner:String!,$name:String!,$number:Int!,$endCursor:String){{\
         repository(owner:$owner,name:$name){{pullRequest(number:$number){{{field}}}}}}}"
    );
    let number = format!("number={number}");
    let args = [
        "api",
        "graphql",
        "--paginate",
        "-F",
        "owner={owner}",
        "-F",
        "name={repo}",
        "-F",
        &number,
        "-f",
        &query,
    ];
    let output = gh
        .run(&args, None)
        .context("failed to read the pull request's comments")?;
    let mut nodes = Vec::new();
    // One JSON document per page.
    for page in serde_json::Deserializer::from_str(&output).into_iter::<Value>() {
        let page = page.context("gh returned invalid JSON")?;
        let found = page["data"]["repository"]["pullRequest"][name]["nodes"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        for node in found {
            let node = match node.pointer("/comments/nodes/0") {
                Some(first) => first.clone(),
                None => node,
            };
            if node["viewerDidAuthor"].as_bool() == Some(true) {
                let body = node["body"].as_str().unwrap_or_default().to_string();
                nodes.push((node["databaseId"].as_u64(), body));
            }
        }
    }
    Ok(nodes)
}

#[cfg(test)]
mod tests {
    use super::super::report::tests::state;
    use super::*;
    use crate::git::{git_run, init_git_for_test};
    use orangu::tui::ReviewStatus;

    #[derive(Default)]
    struct FakeGh {
        threads: Vec<Value>,
        comments: Vec<Value>,
        refuse_reviews: bool,
        sent: Vec<(String, String, Value)>,
    }

    impl Gh for FakeGh {
        fn run(&mut self, args: &[&str], input: Option<&str>) -> Result<String> {
            if args[1] == "graphql" {
                let (name, nodes) = if args.iter().any(|arg| arg.contains("reviewThreads")) {
                    ("reviewThreads", &self.threads)
                } else {
                    ("comments", &self.comments)
                };
                // A page per node, the way `--paginate` prints them.
                return Ok(nodes
                    .iter()
                    .map(|node| {
                        json!({"data": {"repository": {"pullRequest": {name: {"nodes": [node]}}}}})
                            .to_string()
                    })
                    .collect());
            }
            let Some(input) = input else {
                return Ok("abc\n".to_string());
            };
            if self.refuse_reviews && args[3].ends_with("/reviews") {
                return Err(anyhow!("HTTP 422"));
            }
            self.sent.push((
                args[2].to_string(),
                args[3].to_string(),
                serde_json::from_str(input)?,
            ));
            Ok(String::new())
        }
    }

    fn report() -> ReviewReport {
        let mut state = state(&[("src/a.rs", ReviewStatus::Rejected)]);
        state.apply_category_result(
            0,
            1,
            vec![
                "2-3: (high) in the diff".to_string(),
                "3-21: spans two hunks".to_string(),
                "10: outside the diff".to_string(),
            ],
        );
        ReviewReport::new(&state, None, Some("abc".to_string()))
    }

    #[test]
    fn findings_go_inline_only_on_lines_in_the_diff() {
        let mut gh = FakeGh::default();
        publish_review(&mut gh, 7, "abc", &report()).expect("publish");

        let (method, path, review) = &gh.sent[0];
        assert_eq!(method, "POST");
        assert_eq!(path, "repos/{owner}/{repo}/pulls/7/reviews");
        assert_eq!(review["event"], "COMMENT");
        assert_eq!(review["commit_id"], "abc");
        let comments = review["comments"].as_array().unwrap();
        assert_eq!(comments.len(), 2);
        assert_eq!(
            (&comments[0]["start_line"], &comments[0]["line"]),
            (&json!(2), &json!(3))
        );
        assert_eq!(comments[1]["line"], 3);
        assert!(comments[1].get("start_line").is_none());

        let (method, path, summary) = &gh.sent[1];
        assert_eq!(method, "POST");
        assert_eq!(path, "repos/{owner}/{repo}/issues/7/comments");
        let body = summary["body"].as_str().unwrap();
        assert!(body.contains("outside the diff"), "{body}");
        assert!(!body.contains("in the diff\n"), "{body}");
        assert!(body.contains("2 findings are on"), "{body}");
    }

    #[test]
    fn a_second_run_updates_the_summary_and_repeats_nothing() {
        let mut first = FakeGh::default();
        publish_review(&mut first, 7, "abc", &report()).expect("publish");
        let threads = first.sent[0].2["comments"]
            .as_array()
            .unwrap()
            .iter()
            .map(|comment| {
                json!({"comments": {"nodes": [{"body": comment["body"], "viewerDidAuthor": true}]}})
            })
            .collect();
        let forged = json!({"databaseId": 1, "body": SUMMARY_MARKER, "viewerDidAuthor": false});
        let own = json!({
            "databaseId": 2, "body": first.sent[1].2["body"], "viewerDidAuthor": true
        });
        let mut second = FakeGh {
            threads,
            comments: vec![forged, own],
            ..FakeGh::default()
        };
        publish_review(&mut second, 7, "abc", &report()).expect("publish");

        assert_eq!(second.sent.len(), 1);
        assert_eq!(second.sent[0].0, "PATCH");
        assert_eq!(second.sent[0].1, "repos/{owner}/{repo}/issues/comments/2");
    }

    #[test]
    fn another_finding_on_a_repeated_line_goes_in_the_summary() {
        let run = |findings: &[&str], threads: Vec<Value>| {
            let mut state = state(&[("src/a.rs", ReviewStatus::Rejected)]);
            state.files[0].patch = "@@ -0,0 +1,4 @@\n+a\n+return NULL;\n+b\n+return NULL;\n".into();
            let findings = findings.iter().map(|text| text.to_string()).collect();
            state.apply_category_result(0, 1, findings);
            let mut gh = FakeGh {
                threads,
                ..FakeGh::default()
            };
            publish_review(&mut gh, 7, "abc", &ReviewReport::new(&state, None, None))
                .expect("publish");
            gh.sent
        };
        let first = run(&["2: (low) no log"], Vec::new());
        let body = &first[0].2["comments"][0]["body"];
        let thread = json!({"comments": {"nodes": [{"body": body, "viewerDidAuthor": true}]}});

        for new in ["4: (critical) leaks the lock", "4: (low) no log"] {
            let sent = run(&["2: (low) no log", new], vec![thread.clone()]);
            assert_eq!(sent.len(), 1);
            let summary = sent[0].2["body"].as_str().unwrap();
            assert!(summary.contains("1 finding is on"), "{summary}");
            assert!(
                summary.contains(&format!("**src/a.rs:{}", new.replacen(':', "**:", 1))),
                "{summary}"
            );
        }
    }

    #[test]
    fn refused_comments_fall_back_to_the_summary() {
        let mut gh = FakeGh {
            refuse_reviews: true,
            ..FakeGh::default()
        };
        publish_review(&mut gh, 7, "abc", &report()).expect("publish");
        assert_eq!(gh.sent.len(), 1);
        let body = gh.sent[0].2["body"].as_str().unwrap();
        assert!(body.contains("(high) in the diff"), "{body}");
        assert!(!body.contains("on the changed lines"), "{body}");
    }

    #[test]
    fn the_checkout_must_be_the_pull_request_head() {
        let repo = tempfile::tempdir().expect("repo");
        init_git_for_test(repo.path());
        let mut gh = FakeGh::default();
        assert!(check_pull_request(&mut gh, repo.path(), 7, "abc").is_ok());
        assert!(check_pull_request(&mut gh, repo.path(), 7, "def").is_err());
    }

    #[test]
    fn local_changes_to_tracked_files_are_not_posted() {
        let repo = tempfile::tempdir().expect("repo");
        let file = repo.path().join("a.rs");
        init_git_for_test(repo.path());
        std::fs::write(&file, "one\n").expect("write");
        git_run(repo.path(), &["add", "."]);
        git_run(repo.path(), &["commit", "--quiet", "-m", "a"]);
        std::fs::write(repo.path().join("build.log"), "x\n").expect("write");
        let mut gh = FakeGh::default();
        assert!(check_pull_request(&mut gh, repo.path(), 7, "abc").is_ok());

        std::fs::write(&file, "zero\none\n").expect("write");
        let mut check = || check_pull_request(&mut gh, repo.path(), 7, "abc");
        assert!(check().unwrap_err().to_string().contains("local changes"));
        git_run(repo.path(), &["add", "."]);
        assert!(check().is_err());
    }
}
