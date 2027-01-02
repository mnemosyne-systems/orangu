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

use anyhow::{Context, Result, anyhow};
use std::{fs, path::Path};

use super::*;
use crate::commands::{
    CloseTarget, CommentBody, GetCommentsTarget, IssueAction, IssueCreateArgs, IssueField,
};
use crate::render::{ANSI_FG_RESET, ANSI_FG_SUBTLE};

/// An open pull request (GitHub) or merge request (GitLab), reduced to the number
/// used by `/pull <number>` and its title. Fetched once at startup (see
/// [`fetch_active_pull_requests`]) and cached in memory so `/pull` completion can
/// offer numbers without hitting the network on every keystroke.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullRequest {
    pub number: u64,
    pub title: String,
}

/// Fetch the open pull/merge requests for the repository containing `workspace`
/// via the forge CLI (`gh pr list` / `glab mr list`), as JSON.
///
/// Returns an empty list — never an error — when the workspace is not a Git
/// repository or the CLI is not installed, so a missing `gh`/`glab` cannot break
/// startup. Only a CLI that runs but exits non-zero (e.g. no forge remote, not
/// authenticated) is surfaced as `Err` for the caller to report.
pub fn fetch_active_pull_requests(workspace: &Path, forge: Forge) -> Result<Vec<PullRequest>> {
    let Some(repo_root) = discover_git_root(workspace) else {
        return Ok(Vec::new());
    };
    Ok(list_open_pull_requests(&repo_root, forge)?.unwrap_or_default())
}

/// List the open pull/merge requests of the repository at `repo_root`.
/// `Ok(None)` when the forge CLI is not installed.
fn list_open_pull_requests(repo_root: &Path, forge: Forge) -> Result<Option<Vec<PullRequest>>> {
    let cli = forge.cli();
    let request = match forge {
        Forge::GitHub => "pr",
        Forge::GitLab => "mr",
    };
    // GitHub: `gh pr list --state open --limit 1000 --json number,title`
    // (`gh` stops at 30 without `--limit`).
    // GitLab: `glab mr list --per-page 100 --output json` (open merge requests
    // by default).
    let args: Vec<&str> = match forge {
        Forge::GitHub => vec![
            request,
            "list",
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number,title",
        ],
        Forge::GitLab => vec![request, "list", "--per-page", "100", "--output", "json"],
    };
    let output = match crate::askpass::apply(&mut std::process::Command::new(cli))
        .args(&args)
        .current_dir(repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} {request} list failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    parse_pull_request_list(&output.stdout, forge).map(Some)
}

/// Parse the JSON array printed by `gh pr list --json number,title` /
/// `glab mr list --output json` into [`PullRequest`]s. GitHub names the number
/// `number`, GitLab names it `iid`; both carry a `title`. Empty output yields an
/// empty list, and entries missing the number field are skipped rather than
/// failing the whole parse.
pub fn parse_pull_request_list(stdout: &[u8], forge: Forge) -> Result<Vec<PullRequest>> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let value: serde_json::Value =
        serde_json::from_str(trimmed).context("failed to parse forge pull request list as JSON")?;
    let number_key = match forge {
        Forge::GitHub => "number",
        Forge::GitLab => "iid",
    };
    let requests = value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|entry| {
            let number = entry.get(number_key)?.as_u64()?;
            let title = entry
                .get("title")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string();
            Some(PullRequest { number, title })
        })
        .collect();
    Ok(requests)
}

pub fn pull_request_output(
    workspace: &Path,
    pr_number: u64,
    forge: Forge,
) -> Result<Option<String>> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("pull is only available inside a Git repository"))?;
    if try_forge_pr_checkout(&repo_root, pr_number, forge)?.is_none() {
        git_pr_checkout(&repo_root, pr_number)?;
    }
    let advice = pr_sync_advice(&repo_root);
    let commits = pr_commit_listing(&repo_root);
    Ok(match (advice, commits) {
        (Some(advice), Some(commits)) => Some(format!("{advice}\n\n{commits}")),
        (advice, commits) => advice.or(commits),
    })
}

/// The commits the checked-out branch adds on top of the default base branch,
/// one `<short hash> <subject>` line each, newest first — but only when there
/// is more than one, since a single commit is what a request should carry.
/// `None` otherwise, or when the base branch cannot be determined.
fn pr_commit_listing(repo_root: &Path) -> Option<String> {
    let base_ref = git_find_base_ref(repo_root).ok()?;
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["log", "--format=%h %s", &format!("{base_ref}..HEAD")])
        .output()
        .ok()
        .filter(|output| output.status.success())?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let commits: Vec<&str> = stdout.lines().filter(|line| !line.is_empty()).collect();
    if commits.len() < 2 {
        return None;
    }
    Some(format!(
        "Commits on top of {base_ref}:\n  {}",
        commits.join("\n  ")
    ))
}

/// The number of commits on the default base branch (main/master) that the
/// checked-out branch has not incorporated, together with the base ref name.
/// `0` means the branch is up to date (rebased) against the base. Compared
/// against the locally known base ref — nothing is fetched.
pub fn behind_default_branch(workspace: &Path) -> Result<(usize, String)> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("review is only available inside a Git repository"))?;
    let base_ref = git_find_base_ref(&repo_root)?;
    let behind = git_commit_count(&repo_root, &format!("HEAD..{base_ref}"))?;
    Ok((behind, base_ref))
}

/// Build the rebase/squash hint lines for the checked-out branch relative to the
/// default base branch. Each entry is one line such as
/// "branch is 2 commits behind origin/main; run /rebase". Returns an empty `Vec`
/// when the branch is up to date with at most a single commit ahead.
fn pr_sync_notes(repo_root: &Path, base_ref: &str) -> Result<Vec<String>> {
    // Commits on the base branch the branch has not yet incorporated.
    let behind = git_commit_count(repo_root, &format!("HEAD..{base_ref}"))?;
    // Commits the branch adds on top of the merge base.
    let ahead = git_commit_count(repo_root, &format!("{base_ref}..HEAD"))?;

    let mut notes = Vec::new();
    if behind > 0 {
        notes.push(format!(
            "branch is {behind} commit{} behind {base_ref}; run /rebase",
            if behind == 1 { "" } else { "s" }
        ));
    }
    if ahead > 1 {
        notes.push(format!("{ahead} commits ahead of {base_ref}; run /squash"));
    }
    Ok(notes)
}

/// Report whether the checked-out branch would benefit from a rebase and/or
/// squash against the default base branch before it can be merged. Returns
/// `None` when the branch is already up to date with a single commit, or when
/// the base branch cannot be determined.
pub(crate) fn pr_sync_advice(repo_root: &Path) -> Option<String> {
    let base_ref = git_find_base_ref(repo_root).ok()?;
    let notes = pr_sync_notes(repo_root, &base_ref).ok()?;
    if notes.is_empty() {
        return None;
    }
    Some(format!(
        "This pull request needs attention:\n- {}",
        notes.join("\n- ")
    ))
}

pub fn try_forge_pr_checkout(
    repo_root: &Path,
    pr_number: u64,
    forge: Forge,
) -> Result<Option<String>> {
    let cli = forge.cli();
    // `gh pr checkout N` and `glab mr checkout N` are spelled the same way
    // apart from the request noun.
    let request = match forge {
        Forge::GitHub => "pr",
        Forge::GitLab => "mr",
    };
    let output = match std::process::Command::new(cli)
        .args([request, "checkout", &pr_number.to_string()])
        .current_dir(repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} {request} checkout failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
    let mut combined = stdout;
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push('\n');
        }
        combined.push_str(&stderr);
    }
    Ok(Some(if combined.is_empty() {
        format!("Checked out pull request #{pr_number}")
    } else {
        combined
    }))
}

pub fn git_pr_checkout(repo_root: &Path, pr_number: u64) -> Result<String> {
    let branch = format!("pr-{pr_number}");
    let fetch = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args([
            "fetch",
            "origin",
            "--force",
            &format!("pull/{pr_number}/head:{branch}"),
        ])
        .output()
        .context("failed to run git fetch")?;
    if !fetch.status.success() {
        let stderr = String::from_utf8_lossy(&fetch.stderr).trim().to_string();
        return Err(anyhow!(
            "git fetch failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let checkout = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["checkout", &branch])
        .output()
        .context("failed to run git checkout")?;
    if !checkout.status.success() {
        let stderr = String::from_utf8_lossy(&checkout.stderr).trim().to_string();
        return Err(anyhow!(
            "git checkout failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let mut parts = Vec::new();
    let fetch_stderr = String::from_utf8_lossy(&fetch.stderr).trim().to_string();
    if !fetch_stderr.is_empty() {
        parts.push(fetch_stderr);
    }
    let checkout_stderr = String::from_utf8_lossy(&checkout.stderr).trim().to_string();
    if !checkout_stderr.is_empty() {
        parts.push(checkout_stderr);
    }
    Ok(if parts.is_empty() {
        format!("Switched to branch '{branch}'")
    } else {
        parts.join("\n")
    })
}

/// The last `/review` summary and `/auto_review` report (Markdown), offered
/// to `/comment` as comment bodies (`with review`, `with auto review`) and to
/// `/create_patch` as implementation context. `None` until the matching mode
/// has been run in this session.
#[derive(Clone, Copy, Default)]
pub struct ReviewReports<'a> {
    pub review: Option<&'a str>,
    pub auto_review: Option<&'a str>,
    /// Successful model consultations made inside the latest interactive
    /// review. They are patch-only context, not part of exports or comments.
    pub(crate) review_feedback: Option<&'a [crate::review::ReviewFeedbackRecord]>,
    /// Which report completed most recently when both are present. Meaningful
    /// only when both fields are `Some`; the available report always wins when
    /// just one exists.
    pub last_was_auto: bool,
}

/// The text a [`CommentBody`] stands for: the inline body, the template
/// file's content, or the matching review report.
fn comment_body_text(body: &CommentBody<'_>, reports: ReviewReports<'_>) -> Result<String> {
    Ok(match body {
        CommentBody::Inline(s) => s.to_string(),
        CommentBody::File(filename) => {
            let path = home::home_dir()
                .ok_or_else(|| anyhow!("failed to resolve home directory"))?
                .join(".orangu/comments")
                .join(filename.as_ref());
            fs::read_to_string(&path)
                .with_context(|| format!("failed to read comment file {}", path.display()))?
        }
        CommentBody::Review => reports
            .review
            .ok_or_else(|| anyhow!("no review report available — run /review first"))?
            .to_string(),
        CommentBody::AutoReview => reports
            .auto_review
            .ok_or_else(|| anyhow!("no auto review report available — run /auto_review first"))?
            .to_string(),
    })
}

/// The placeholders a `~/.orangu/comments/` template may use, each replaced by
/// the matching value of the issue or request being commented on. Any other
/// `{...}` in a template is left as written.
const COMMENT_PLACEHOLDERS: &[&str] = &["number", "title", "author", "branch", "base", "url"];

/// The placeholders from [`COMMENT_PLACEHOLDERS`] that `template` uses.
fn template_placeholders(template: &str) -> Vec<&'static str> {
    COMMENT_PLACEHOLDERS
        .iter()
        .copied()
        .filter(|name| template.contains(&format!("{{{name}}}")))
        .collect()
}

/// Replace each `{name}` in `template` with its value from `values`. A
/// placeholder with no value is an error, so a comment never goes out with
/// `{branch}` still in it.
fn render_comment_template(
    template: &str,
    number: u64,
    values: &[(&'static str, String)],
) -> Result<String> {
    let mut text = template.to_string();
    for name in template_placeholders(template) {
        let value = values
            .iter()
            .find(|(key, value)| *key == name && !value.is_empty())
            .map(|(_, value)| value.as_str())
            .ok_or_else(|| {
                anyhow!("the comment template uses {{{name}}}, which #{number} does not have")
            })?;
        text = text.replace(&format!("{{{name}}}"), value);
    }
    Ok(text)
}

/// The placeholder values for issue or request `number`, read from the forge
/// CLI: the request first (title, author, branch, base, url), then the issue
/// (title, author, url) when the number is not a request. Only the number is
/// known when neither can be read.
fn comment_template_values(
    repo_root: &Path,
    number: u64,
    forge: Forge,
) -> Vec<(&'static str, String)> {
    let mut values = vec![("number", number.to_string())];
    let id = number.to_string();
    // (args, login field, head branch field, base branch field, url field)
    let views: [(Vec<&str>, &str, &str, &str, &str); 2] = match forge {
        Forge::GitHub => [
            (
                vec![
                    "pr",
                    "view",
                    &id,
                    "--json",
                    "title,author,headRefName,baseRefName,url",
                ],
                "login",
                "headRefName",
                "baseRefName",
                "url",
            ),
            (
                vec!["issue", "view", &id, "--json", "title,author,url"],
                "login",
                "",
                "",
                "url",
            ),
        ],
        Forge::GitLab => [
            (
                vec!["mr", "view", &id, "--output", "json"],
                "username",
                "source_branch",
                "target_branch",
                "web_url",
            ),
            (
                vec!["issue", "view", &id, "--output", "json"],
                "username",
                "",
                "",
                "web_url",
            ),
        ],
    };
    for (args, login, head, base, url) in views {
        let Some(entry) = std::process::Command::new(forge.cli())
            .args(&args)
            .current_dir(repo_root)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| serde_json::from_slice::<serde_json::Value>(&output.stdout).ok())
        else {
            continue;
        };
        values.push(("title", json_str(&entry, "title")));
        values.push((
            "author",
            entry
                .get("author")
                .and_then(|user| user.get(login))
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default()
                .to_string(),
        ));
        if !head.is_empty() {
            values.push(("branch", json_str(&entry, head)));
            values.push(("base", json_str(&entry, base)));
        }
        values.push(("url", json_str(&entry, url)));
        break;
    }
    values
}

/// The body to post on `number`: a template file has its placeholders filled
/// in for that number (the forge is only asked when the template uses one
/// beyond `{number}`); inline bodies and review reports go out as they are.
fn comment_body_for(
    repo_root: &Path,
    body: &CommentBody<'_>,
    text: &str,
    number: u64,
    forge: Forge,
) -> Result<String> {
    if !matches!(body, CommentBody::File(_)) {
        return Ok(text.to_string());
    }
    let used = template_placeholders(text);
    if used.is_empty() {
        return Ok(text.to_string());
    }
    let values = if used.iter().all(|name| *name == "number") {
        vec![("number", number.to_string())]
    } else {
        comment_template_values(repo_root, number, forge)
    };
    render_comment_template(text, number, &values)
}

pub fn comment_output(
    workspace: &Path,
    issue_number: u64,
    body: &CommentBody<'_>,
    reports: ReviewReports<'_>,
    forge: Forge,
) -> Result<String> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("comment is only available inside a Git repository"))?;
    let template = comment_body_text(body, reports)?;
    let body_text = comment_body_for(&repo_root, body, &template, issue_number, forge)?;
    let stdout = post_comment(
        &repo_root,
        CommentOn::Issue,
        issue_number,
        &body_text,
        forge,
    )?;
    Ok(if stdout.is_empty() {
        format!("Added comment on issue #{issue_number}")
    } else {
        stdout
    })
}

/// What `/comment all` did: the requests commented on and those that failed,
/// each with the forge CLI's error.
pub struct CommentAllOutcome {
    pub commented: Vec<u64>,
    pub failed: Vec<(u64, String)>,
}

impl CommentAllOutcome {
    /// One line per request, the failures last.
    pub fn summary(&self) -> String {
        if self.commented.is_empty() && self.failed.is_empty() {
            return "No open pull requests to comment on".to_string();
        }
        self.commented
            .iter()
            .map(|number| format!("Added comment on pull request #{number}"))
            .chain(
                self.failed.iter().map(|(number, err)| {
                    format!("Failed to comment on pull request #{number}: {err}")
                }),
            )
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Post the same comment on every open pull/merge request. The body is
/// resolved once; a request the forge refuses is reported and the rest are
/// still commented on.
pub fn comment_all_output(
    workspace: &Path,
    body: &CommentBody<'_>,
    reports: ReviewReports<'_>,
    forge: Forge,
) -> Result<CommentAllOutcome> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("comment is only available inside a Git repository"))?;
    let template = comment_body_text(body, reports)?;
    let cli = forge.cli();
    let requests = list_open_pull_requests(&repo_root, forge)?
        .ok_or_else(|| anyhow!("comment requires the {cli} CLI to be installed"))?;
    let mut outcome = CommentAllOutcome {
        commented: Vec::new(),
        failed: Vec::new(),
    };
    for request in requests {
        // Each request gets the template filled in with its own values.
        let posted = comment_body_for(&repo_root, body, &template, request.number, forge).and_then(
            |body_text| {
                post_comment(
                    &repo_root,
                    CommentOn::PullRequest,
                    request.number,
                    &body_text,
                    forge,
                )
            },
        );
        match posted {
            Ok(_) => outcome.commented.push(request.number),
            Err(err) => outcome.failed.push((request.number, format!("{err:#}"))),
        }
    }
    Ok(outcome)
}

/// Whether a comment goes on an issue or a pull/merge request. GitHub takes
/// either through `gh issue comment`, but GitLab numbers issues and merge
/// requests separately.
#[derive(Clone, Copy)]
enum CommentOn {
    Issue,
    PullRequest,
}

/// Post `body` on issue or request `number` through the forge CLI; returns
/// its trimmed stdout.
fn post_comment(
    repo_root: &Path,
    on: CommentOn,
    number: u64,
    body: &str,
    forge: Forge,
) -> Result<String> {
    let cli = forge.cli();
    let number = number.to_string();
    // GitHub: `gh issue comment N --body B` / `gh pr comment N --body B`.
    // GitLab: `glab issue note N --message B` / `glab mr note N --message B`.
    let (kind, args): (&str, Vec<&str>) = match (forge, on) {
        (Forge::GitHub, CommentOn::Issue) => {
            ("issue", vec!["issue", "comment", &number, "--body", body])
        }
        (Forge::GitHub, CommentOn::PullRequest) => {
            ("pr", vec!["pr", "comment", &number, "--body", body])
        }
        (Forge::GitLab, CommentOn::Issue) => {
            ("issue", vec!["issue", "note", &number, "--message", body])
        }
        (Forge::GitLab, CommentOn::PullRequest) => {
            ("mr", vec!["mr", "note", &number, "--message", body])
        }
    };
    let output = match std::process::Command::new(cli)
        .args(&args)
        .current_dir(repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!("comment requires the {cli} CLI to be installed"));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} {kind} comment failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

pub fn close_output(workspace: &Path, target: &CloseTarget, forge: Forge) -> Result<String> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("close is only available inside a Git repository"))?;
    let cli = forge.cli();
    let number = match target {
        CloseTarget::Issue(n) | CloseTarget::PullRequest(n) => n.to_string(),
    };
    // GitHub: `gh issue close N` / `gh pr close N`
    // GitLab: `glab issue close N` / `glab mr close N`
    let args: Vec<&str> = match (forge, target) {
        (Forge::GitHub, CloseTarget::Issue(_)) => vec!["issue", "close", &number],
        (Forge::GitHub, CloseTarget::PullRequest(_)) => vec!["pr", "close", &number],
        (Forge::GitLab, CloseTarget::Issue(_)) => vec!["issue", "close", &number],
        (Forge::GitLab, CloseTarget::PullRequest(_)) => vec!["mr", "close", &number],
    };
    let output = match std::process::Command::new(cli)
        .args(&args)
        .current_dir(&repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!("close requires the {cli} CLI to be installed"));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} close failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    Ok(String::from_utf8_lossy(&output.stdout).trim().to_string())
}

/// Whether a number names a pull/merge request or a plain issue. They share one
/// number space on both forges, so `/issue` detects which by asking the CLI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ForgeTargetKind {
    PullRequest,
    Issue,
}

/// Detect whether `number` is a pull/merge request or an issue in the repository
/// at `repo_root`, by asking the forge CLI (`gh`/`glab`). A pull request is
/// tried first (it is also reachable as an issue on GitHub, so the order
/// matters); if neither view succeeds the number does not exist.
fn forge_target_kind(repo_root: &Path, number: u64, forge: Forge) -> Result<ForgeTargetKind> {
    let cli = forge.cli();
    let number = number.to_string();
    // (args that view a PR/MR, args that view an issue)
    let (pr_args, issue_args): (&[&str], &[&str]) = match forge {
        Forge::GitHub => (&["pr", "view", &number], &["issue", "view", &number]),
        Forge::GitLab => (&["mr", "view", &number], &["issue", "view", &number]),
    };
    let views = |args: &[&str]| -> Result<bool> {
        match std::process::Command::new(cli)
            .args(args)
            .current_dir(repo_root)
            .output()
        {
            Ok(output) => Ok(output.status.success()),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                Err(anyhow!("issue requires the {cli} CLI to be installed"))
            }
            Err(err) => Err(err).context(format!("failed to run {cli}")),
        }
    };
    if views(pr_args)? {
        Ok(ForgeTargetKind::PullRequest)
    } else if views(issue_args)? {
        Ok(ForgeTargetKind::Issue)
    } else {
        Err(anyhow!("no issue or pull request #{number} found"))
    }
}

/// `/issue <field> <number> <value>`: add a reviewer, assignee, or label to an
/// issue or pull/merge request. The number is detected as an issue or a
/// pull/merge request first (reviewers only apply to the latter), then the
/// matching `gh`/`glab` edit command runs.
pub fn issue_field_output(workspace: &Path, action: &IssueAction<'_>, forge: Forge) -> Result<()> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("issue is only available inside a Git repository"))?;
    let cli = forge.cli();
    let kind = forge_target_kind(&repo_root, action.number, forge)?;

    // Reviewers only exist on pull/merge requests.
    if action.field == IssueField::Reviewer && kind == ForgeTargetKind::Issue {
        return Err(anyhow!(
            "#{} is an issue; reviewers can only be added to pull requests",
            action.number
        ));
    }

    let number = action.number.to_string();
    let value = action.value.as_ref();
    // GitHub: `gh pr edit N --add-reviewer V` / `--add-assignee V` / `--add-label V`,
    // or `gh issue edit N --add-assignee V` / `--add-label V`.
    // GitLab: `glab mr update N --reviewer V` / `--assignee V` / `--label V`,
    // or `glab issue update N --assignee V` / `--label V`.
    let args: Vec<&str> = match (forge, kind, action.field) {
        (Forge::GitHub, ForgeTargetKind::PullRequest, IssueField::Reviewer) => {
            vec!["pr", "edit", &number, "--add-reviewer", value]
        }
        (Forge::GitHub, ForgeTargetKind::PullRequest, IssueField::Assignee) => {
            vec!["pr", "edit", &number, "--add-assignee", value]
        }
        (Forge::GitHub, ForgeTargetKind::PullRequest, IssueField::Label) => {
            vec!["pr", "edit", &number, "--add-label", value]
        }
        (Forge::GitHub, ForgeTargetKind::Issue, IssueField::Assignee) => {
            vec!["issue", "edit", &number, "--add-assignee", value]
        }
        (Forge::GitHub, ForgeTargetKind::Issue, IssueField::Label) => {
            vec!["issue", "edit", &number, "--add-label", value]
        }
        (Forge::GitLab, ForgeTargetKind::PullRequest, IssueField::Reviewer) => {
            vec!["mr", "update", &number, "--reviewer", value]
        }
        (Forge::GitLab, ForgeTargetKind::PullRequest, IssueField::Assignee) => {
            vec!["mr", "update", &number, "--assignee", value]
        }
        (Forge::GitLab, ForgeTargetKind::PullRequest, IssueField::Label) => {
            vec!["mr", "update", &number, "--label", value]
        }
        (Forge::GitLab, ForgeTargetKind::Issue, IssueField::Assignee) => {
            vec!["issue", "update", &number, "--assignee", value]
        }
        (Forge::GitLab, ForgeTargetKind::Issue, IssueField::Label) => {
            vec!["issue", "update", &number, "--label", value]
        }
        // Reviewer on an issue is already rejected above.
        (_, ForgeTargetKind::Issue, IssueField::Reviewer) => unreachable!(),
    };

    let output = match std::process::Command::new(cli)
        .args(&args)
        .current_dir(&repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!("issue requires the {cli} CLI to be installed"));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} {} edit failed{}",
            action.field.as_str(),
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    Ok(())
}

/// The `gh`/`glab issue create` arguments for `args`, as owned strings (the
/// values borrow from the parsed command, so the CLI argv outlives them).
/// Split out so the flag mapping is unit-testable without running the CLI.
pub fn issue_create_cli_args(args: &IssueCreateArgs<'_>, forge: Forge) -> Vec<String> {
    // GitHub: `gh issue create --title T --body B [--label L]... [--assignee A]...`.
    // GitLab: `glab issue create --title T --description B [--label L]...
    //          [--assignee A]... --yes` (`--yes` skips the confirm prompt).
    // The body/description always passes (even empty) so neither CLI prompts
    // for one interactively.
    let mut cli: Vec<String> = vec!["issue".to_string(), "create".to_string()];
    cli.push("--title".to_string());
    cli.push(args.title.as_ref().to_string());
    match forge {
        Forge::GitHub => {
            cli.push("--body".to_string());
            cli.push(args.body.as_ref().to_string());
        }
        Forge::GitLab => {
            cli.push("--description".to_string());
            cli.push(args.body.as_ref().to_string());
        }
    }
    for label in &args.labels {
        cli.push("--label".to_string());
        cli.push(label.as_ref().to_string());
    }
    for user in &args.assignees {
        cli.push("--assignee".to_string());
        cli.push(user.as_ref().to_string());
    }
    if forge == Forge::GitLab {
        cli.push("--yes".to_string());
    }
    cli
}

/// `/issue create [--title <title>] ...`: open a new issue through the forge
/// CLI and report what it printed (the new issue's URL on both forges).
pub fn create_issue_output(
    workspace: &Path,
    args: &IssueCreateArgs<'_>,
    forge: Forge,
) -> Result<String> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("issue is only available inside a Git repository"))?;
    let cli = forge.cli();
    let cli_args = issue_create_cli_args(args, forge);
    let output = match std::process::Command::new(cli)
        .args(&cli_args)
        .current_dir(&repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!("issue requires the {cli} CLI to be installed"));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} issue create failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Ok(if stdout.is_empty() {
        format!("Created issue '{}'", args.title.as_ref())
    } else {
        stdout
    })
}

/// The reviewers, assignees, and labels a repository offers, fetched once at
/// startup so `/issue` value completion needs no network call per keystroke.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IssueMetadata {
    /// Logins that can be requested as reviewers (repository collaborators).
    pub reviewers: Vec<String>,
    /// Logins that can be assigned.
    pub assignees: Vec<String>,
    /// Label names.
    pub labels: Vec<String>,
}

/// Fetch the repository's candidate reviewers, assignees, and labels via the
/// forge CLI. Returns empty lists (never an error) when the workspace is not a
/// Git repository, the CLI is missing, or a query fails, so a missing or
/// offline `gh`/`glab` cannot break startup — completion simply offers nothing.
pub fn fetch_issue_metadata(workspace: &Path, forge: Forge) -> IssueMetadata {
    let Some(repo_root) = discover_git_root(workspace) else {
        return IssueMetadata::default();
    };
    let cli = forge.cli();
    // `gh api` / `glab api` resolve `{owner}/{repo}` / `:id` to the current repo.
    let (reviewer_args, assignee_args, label_args): (&[&str], &[&str], &[&str]) = match forge {
        Forge::GitHub => (
            &[
                "api",
                "repos/{owner}/{repo}/collaborators",
                "--jq",
                ".[].login",
            ],
            &["api", "repos/{owner}/{repo}/assignees", "--jq", ".[].login"],
            &["label", "list", "--json", "name", "--jq", ".[].name"],
        ),
        Forge::GitLab => (
            &["api", "projects/:id/members/all", "--paginate"],
            &["api", "projects/:id/members/all", "--paginate"],
            &["label", "list"],
        ),
    };
    // GitLab's `api members` returns JSON objects; pull the `username` field out.
    // GitHub's `--jq` already yields one login per line.
    let collect = |args: &[&str], json_field: Option<&str>| -> Vec<String> {
        let Ok(output) = crate::askpass::apply(&mut std::process::Command::new(cli))
            .args(args)
            .current_dir(&repo_root)
            .output()
        else {
            return Vec::new();
        };
        if !output.status.success() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&output.stdout);
        match json_field {
            Some(field) => parse_member_usernames(&text, field),
            None => text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(str::to_string)
                .collect(),
        }
    };

    match forge {
        Forge::GitHub => IssueMetadata {
            reviewers: collect(reviewer_args, None),
            assignees: collect(assignee_args, None),
            labels: collect(label_args, None),
        },
        Forge::GitLab => {
            let members = collect(reviewer_args, Some("username"));
            IssueMetadata {
                reviewers: members.clone(),
                assignees: members,
                labels: collect(label_args, None),
            }
        }
    }
}

/// Pull the string `field` out of every object in a JSON array of `{...}`
/// members (GitLab `api .../members`), without a JSON dependency: a small
/// scan for `"field": "value"` occurrences. Deduplicates while preserving order.
fn parse_member_usernames(text: &str, field: &str) -> Vec<String> {
    let needle = format!("\"{field}\"");
    let mut out: Vec<String> = Vec::new();
    let mut rest = text;
    while let Some(pos) = rest.find(&needle) {
        rest = &rest[pos + needle.len()..];
        // Skip past the colon to the opening quote of the value.
        let Some(colon) = rest.find(':') else { break };
        rest = &rest[colon + 1..];
        let Some(open) = rest.find('"') else { break };
        rest = &rest[open + 1..];
        let Some(close) = rest.find('"') else { break };
        let value = &rest[..close];
        if !value.is_empty() && !out.iter().any(|seen| seen == value) {
            out.push(value.to_string());
        }
        rest = &rest[close + 1..];
    }
    out
}

/// One comment on an issue or pull/merge request, as fetched by
/// [`fetch_comments`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IssueComment {
    pub author: String,
    pub date: String,
    pub body: String,
}

pub fn get_comments_output(
    workspace: &Path,
    target: &GetCommentsTarget,
    forge: Forge,
) -> Result<String> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("get_comments is only available inside a Git repository"))?;
    let number = match target {
        GetCommentsTarget::Issue(n) | GetCommentsTarget::PullRequest(n) => *n,
    };
    let comments = fetch_comments(&repo_root, target, forge)?;
    let label = match target {
        GetCommentsTarget::Issue(_) => "issue",
        GetCommentsTarget::PullRequest(_) => "pull request",
    };
    if comments.is_empty() {
        return Ok(format!("No comments on {label} #{number}"));
    }
    Ok(format_comment_blocks(&comments))
}

/// Every comment on an issue or pull/merge request, oldest first, fetched
/// page by page so none is left out. Shared by the `get_comments` tool and
/// the `/export pr` / `/export issue` reports.
pub(crate) fn fetch_comments(
    repo_root: &Path,
    target: &GetCommentsTarget,
    forge: Forge,
) -> Result<Vec<IssueComment>> {
    let cli = forge.cli();
    let number = match target {
        GetCommentsTarget::Issue(n) | GetCommentsTarget::PullRequest(n) => n.to_string(),
    };
    // Neither CLI has a comment listing subcommand that covers everything, so go
    // through `gh api` / `glab api`, which resolve `{owner}/{repo}` / `:id` to
    // the current repository. A GitHub pull request keeps its conversation
    // comments on the issues endpoint and its inline review comments on the
    // pulls endpoint, so both are fetched and merged; GitLab keeps inline diff
    // notes in the same notes list as discussion notes.
    let endpoints: Vec<String> = match (forge, target) {
        (Forge::GitHub, GetCommentsTarget::Issue(_)) => vec![format!(
            "repos/{{owner}}/{{repo}}/issues/{number}/comments?per_page=100"
        )],
        (Forge::GitHub, GetCommentsTarget::PullRequest(_)) => vec![
            format!("repos/{{owner}}/{{repo}}/issues/{number}/comments?per_page=100"),
            format!("repos/{{owner}}/{{repo}}/pulls/{number}/comments?per_page=100"),
        ],
        (Forge::GitLab, GetCommentsTarget::Issue(_)) => {
            vec![format!("projects/:id/issues/{number}/notes?per_page=100")]
        }
        (Forge::GitLab, GetCommentsTarget::PullRequest(_)) => vec![format!(
            "projects/:id/merge_requests/{number}/notes?per_page=100"
        )],
    };
    let mut comments = Vec::new();
    for endpoint in &endpoints {
        let output = match forge_read(repo_root, cli, &["api", "--paginate", endpoint]) {
            Ok(output) => output,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Err(anyhow!(
                    "fetching comments requires the {cli} CLI to be installed"
                ));
            }
            Err(err) => return Err(err).context(format!("failed to run {cli}")),
        };
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(anyhow!(
                "{cli} comment list failed{}",
                if stderr.is_empty() {
                    String::new()
                } else {
                    format!(": {stderr}")
                }
            ));
        }
        comments.extend(parse_comment_list(&output.stdout, forge)?);
    }
    // Conversation and review comments come from separate endpoints; interleave
    // them chronologically. The formatted dates sort lexicographically.
    comments.sort_by(|a, b| a.date.cmp(&b.date));
    Ok(comments)
}

/// Parse the JSON comment arrays printed by `gh api --paginate` (issue
/// conversation comments or pull request review comments; the author is under
/// `user`) or by `glab api --paginate .../notes` (the author is under
/// `author`) into [`IssueComment`]s. A paginated call prints one array per
/// page, back to back, so the output is read as a stream of values and every
/// array's entries are collected. GitLab system notes (label changes,
/// assignments, ...) are skipped; only comments written by a person remain.
pub fn parse_comment_list(stdout: &[u8], forge: Forge) -> Result<Vec<IssueComment>> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let (author_key, name_key) = match forge {
        Forge::GitHub => ("user", "login"),
        Forge::GitLab => ("author", "username"),
    };
    let mut comments = Vec::new();
    for value in serde_json::Deserializer::from_str(trimmed).into_iter::<serde_json::Value>() {
        let value = value.context("failed to parse forge comment list as JSON")?;
        let Some(entries) = value.as_array() else {
            continue;
        };
        comments.extend(
            entries
                .iter()
                .filter(|entry| {
                    forge == Forge::GitHub
                        || !entry
                            .get("system")
                            .and_then(serde_json::Value::as_bool)
                            .unwrap_or(false)
                })
                .map(|entry| IssueComment {
                    author: json_login(entry.get(author_key), name_key),
                    date: format_comment_date(&json_str(entry, "created_at")),
                    body: json_str(entry, "body").trim().to_string(),
                }),
        );
    }
    Ok(comments)
}

/// Render comments as blocks separated by blank lines: a subtle
/// `● <date> <author>` header line, then the body indented two spaces so it
/// aligns under the date and stands out against the grey header.
fn format_comment_blocks(comments: &[IssueComment]) -> String {
    comments
        .iter()
        .map(|comment| {
            let body = comment
                .body
                .lines()
                .map(|line| format!("  {line}"))
                .collect::<Vec<_>>()
                .join("\n");
            format!(
                "{ANSI_FG_SUBTLE}● {} {}{ANSI_FG_RESET}\n{body}",
                comment.date, comment.author
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Turn an ISO 8601 timestamp (`2026-06-01T12:30:45Z`, with or without
/// fractional seconds) into `2026-06-01 12:30:45`. Anything that does not look
/// like one is returned unchanged.
fn format_comment_date(date: &str) -> String {
    let bytes = date.as_bytes();
    if date.is_ascii() && bytes.len() >= 19 && bytes[10] == b'T' {
        format!("{} {}", &date[..10], &date[11..19])
    } else {
        date.to_string()
    }
}

pub fn create_pull_request_output(
    workspace: &Path,
    auto_rebase: bool,
    auto_squash: bool,
    forge: Forge,
) -> Result<String> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("pull_request is only available inside a Git repository"))?;
    let current = git_current_branch(&repo_root)?;
    if is_protected_branch(&current) {
        return Err(anyhow!(
            "cannot create a pull request from the '{}' branch",
            current
        ));
    }
    let (dirty_count, _) = count_pending_changes(&repo_root)?;
    if dirty_count > 0 {
        return Err(anyhow!(
            "working tree has {dirty_count} uncommitted change(s); \
             commit or stash them before creating a pull request"
        ));
    }
    let base_ref = git_find_base_ref(&repo_root)?;
    let ahead = git_commit_count(&repo_root, &format!("{base_ref}..HEAD"))?;
    if ahead == 0 {
        return Err(anyhow!(
            "no commits ahead of {base_ref}; make at least one commit before opening a pull request"
        ));
    }
    // Apply any configured auto-fixes before re-checking the branch state.
    let behind = git_commit_count(&repo_root, &format!("HEAD..{base_ref}"))?;
    if behind > 0 && auto_rebase {
        rebase_output(workspace, None, forge)?;
    }
    let ahead = git_commit_count(&repo_root, &format!("{base_ref}..HEAD"))?;
    if ahead > 1 && auto_squash {
        squash_output(workspace)?;
    }
    // Anything still outstanding blocks PR creation with the shared hint.
    let notes = pr_sync_notes(&repo_root, &base_ref)?;
    if !notes.is_empty() {
        return Err(anyhow!(
            "This pull request needs attention:\n- {}",
            notes.join("\n- ")
        ));
    }
    try_forge_create_pr(&repo_root, &current, &base_ref, forge)
}

pub(crate) fn git_commit_count(repo_root: &Path, range: &str) -> Result<usize> {
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["rev-list", "--count", range])
        .output()
        .context("failed to run git rev-list")?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "git rev-list --count failed for range '{range}': {stderr}"
        ));
    }
    let count = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .context("git rev-list --count produced unexpected output")?;
    Ok(count)
}

/// One reviewer's status on a pull/merge request. `state` is a human-readable
/// label — `"Approved"`, `"Changes requested"`, `"Commented"`, `"Dismissed"`,
/// or `"Pending"` on GitHub (from the review's actual state, or `"Pending"`
/// for a still-outstanding review request); `"Requested"` on GitLab, whose
/// merge-request list endpoint does not carry per-reviewer approval state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullRequestReviewer {
    pub login: String,
    pub state: String,
}

/// One file changed by a pull/merge request, with its added/removed line
/// counts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChangedFile {
    pub path: String,
    pub additions: u64,
    pub deletions: u64,
}

/// One CI check on a pull/merge request — its name and outcome bucket.
/// `bucket` mirrors `gh pr checks --json bucket`'s categories (`pass`,
/// `fail`, `pending`, `skipping`, `cancel`); GitLab job statuses are folded
/// onto the same set by [`gitlab_job_bucket`] so the `/export pr` report can
/// colour both forges' checks identically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullRequestCheck {
    pub name: String,
    pub bucket: String,
}

/// A full snapshot of one open pull/merge request for the `/export pr`
/// report — as much detail as [`fetch_pull_request_details`] can get from the
/// forge CLI in a single list call, plus its CI checks (fetched separately,
/// one CLI call per pull request — see [`fetch_pull_request_checks`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PullRequestDetail {
    pub number: u64,
    pub title: String,
    pub author: String,
    pub created_at: String,
    pub updated_at: String,
    pub base: String,
    pub head: String,
    pub draft: bool,
    pub conflicting: Option<bool>,
    pub comment_count: usize,
    pub reviewers: Vec<PullRequestReviewer>,
    pub assignees: Vec<String>,
    pub labels: Vec<String>,
    pub files: Vec<ChangedFile>,
    /// Every conversation and inline review comment, oldest first.
    pub comments: Vec<IssueComment>,
    pub url: String,
    pub checks: Vec<PullRequestCheck>,
}

/// A full snapshot of one open issue for the `/export issue` report — as
/// much detail as [`fetch_issue_details`] can get from the forge CLI in a
/// single list call.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IssueDetail {
    pub number: u64,
    pub title: String,
    pub author: String,
    pub created_at: String,
    pub updated_at: String,
    /// The milestone's title, or empty when the issue has none.
    pub milestone: String,
    pub comment_count: usize,
    pub assignees: Vec<String>,
    pub labels: Vec<String>,
    /// The issue's description, as Markdown (empty when it has none).
    pub body: String,
    /// Every comment, oldest first.
    pub comments: Vec<IssueComment>,
    pub url: String,
}

/// Fetch every open pull/merge request in the repository containing
/// `workspace`, with as much detail as the forge CLI can return in one call:
/// conflicts, comments, reviewers (and their review state), assignees, and
/// labels. Used by `/export pr`.
///
/// GitHub: `gh pr list --limit 1000 --json ...` — a single call that also
/// carries `mergeable` and `reviews` (`gh` stops at 30 without `--limit`).
/// GitLab: `glab api projects/:id/merge_requests?state=opened` (the REST list
/// endpoint), paginated so every open merge request is reported;
/// GitLab's list response does not carry per-reviewer approval state, so
/// GitLab reviewers are reported with the state `"Requested"` rather than
/// approved/changes-requested/commented, and diff size (`additions`/
/// `deletions`) is not available either.
///
/// Unlike [`fetch_active_pull_requests`] (used for silent startup caching),
/// this surfaces CLI/network failures as `Err` once [`forge_read`]'s retries
/// are used up, since `/export pr` is an
/// explicit user action that should report why the report could not be
/// built rather than silently producing an empty one.
///
/// Each pull/merge request's CI checks and comments are then fetched with
/// further CLI calls per pull request (see [`fetch_pull_request_checks`] and
/// [`fetch_comments`]) — neither forge's list endpoint carries per-check
/// detail or every comment (GitHub's stops at 100 and leaves out inline
/// review comments, so it is not asked for them; GitLab's carries only a
/// count). A checks failure is never
/// fatal to the report: a pull request with no CI configured or an
/// unauthenticated CLI just reports no checks. A comments failure is, since
/// the report would otherwise silently leave comments out.
pub fn fetch_pull_request_details(
    workspace: &Path,
    forge: Forge,
) -> Result<Vec<PullRequestDetail>> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("export pr is only available inside a Git repository"))?;
    let cli = forge.cli();
    let args: Vec<&str> = match forge {
        Forge::GitHub => vec![
            "pr",
            "list",
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number,title,author,createdAt,updatedAt,baseRefName,headRefName,isDraft,mergeable,\
             reviews,reviewRequests,assignees,labels,files,url",
        ],
        Forge::GitLab => vec![
            "api",
            "projects/:id/merge_requests?state=opened&per_page=100",
            "--paginate",
        ],
    };
    let output = match forge_read(&repo_root, cli, &args) {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!("export pr requires the {cli} CLI to be installed"));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} pull request list failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let mut details = parse_pull_request_details(&output.stdout, forge)?;
    for_each_concurrently(&mut details, |pr| {
        if pr.conflicting.is_none() {
            pr.conflicting = fetch_conflicting(&repo_root, pr.number, forge);
        }
        pr.checks = fetch_pull_request_checks(&repo_root, pr.number, forge);
        pr.comments = fetch_comments(
            &repo_root,
            &GetCommentsTarget::PullRequest(pr.number),
            forge,
        )
        .with_context(|| format!("failed to fetch the comments of #{}", pr.number))?;
        pr.comment_count = pr.comments.len();
        Ok(())
    })?;
    Ok(details)
}

/// How long to wait before each retry of a forge CLI call that failed in
/// passing (see [`is_transient_failure`]).
const FORGE_RETRY_DELAYS: [std::time::Duration; 3] = [
    std::time::Duration::from_secs(2),
    std::time::Duration::from_secs(5),
    std::time::Duration::from_secs(10),
];

/// Run a forge CLI call that only reads, retrying when it fails in passing.
/// Returns the last attempt's output. Not for calls that change something on
/// the forge: one that reports a gateway error may still have gone through.
fn forge_read(repo_root: &Path, cli: &str, args: &[&str]) -> std::io::Result<std::process::Output> {
    retry_transient(&FORGE_RETRY_DELAYS, || {
        std::process::Command::new(cli)
            .args(args)
            .current_dir(repo_root)
            .output()
    })
}

/// Call `run`, then again after each of `delays` for as long as it keeps
/// failing in passing.
fn retry_transient(
    delays: &[std::time::Duration],
    mut run: impl FnMut() -> std::io::Result<std::process::Output>,
) -> std::io::Result<std::process::Output> {
    for delay in delays {
        let output = run()?;
        if output.status.success()
            || !is_transient_failure(&String::from_utf8_lossy(&output.stderr))
        {
            return Ok(output);
        }
        std::thread::sleep(*delay);
    }
    run()
}

/// Whether a forge CLI's error output describes a failure worth retrying: a
/// server-side error, a response cut short, or a dropped connection — as
/// opposed to, say, a missing login or an unknown repository.
fn is_transient_failure(stderr: &str) -> bool {
    let stderr = stderr.to_lowercase();
    [
        "http 500",
        "http 502",
        "http 503",
        "http 504",
        "internal server error",
        "bad gateway",
        "service unavailable",
        "gateway timeout",
        "unexpected end of json input",
        "unexpected eof",
        "connection reset",
        "timed out",
        "i/o timeout",
        "tls handshake timeout",
        "stream error",
    ]
    .iter()
    .any(|sign| stderr.contains(sign))
}

/// How many forge CLI calls the `/export pr` and `/export issue` reports run
/// at once while fetching each entry's comments and checks.
const FORGE_FETCH_THREADS: usize = 8;

/// Run `fetch` on every item, [`FORGE_FETCH_THREADS`] at a time — a report
/// over dozens of pull requests or issues would otherwise wait on each CLI
/// call in turn. Stops at the first error.
fn for_each_concurrently<T: Send>(
    items: &mut [T],
    fetch: impl Fn(&mut T) -> Result<()> + Sync,
) -> Result<()> {
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(FORGE_FETCH_THREADS)
        .build()
        .context("failed to start the forge fetch threads")?;
    pool.install(|| items.par_iter_mut().try_for_each(&fetch))
}

/// Parse the JSON printed by `gh pr list --json ...` / `glab api
/// .../merge_requests --paginate` into [`PullRequestDetail`]s. The output is
/// one JSON array — or, with `--paginate`, several back to back, one per
/// page — and every array's entries are collected. Entries missing their
/// number are skipped; every other field falls back to its empty/default
/// value rather than failing the whole parse, since forges vary in which
/// optional fields they populate.
pub fn parse_pull_request_details(stdout: &[u8], forge: Forge) -> Result<Vec<PullRequestDetail>> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut details = Vec::new();
    for value in serde_json::Deserializer::from_str(trimmed).into_iter::<serde_json::Value>() {
        let value = value.context("failed to parse forge pull request details as JSON")?;
        let Some(entries) = value.as_array() else {
            continue;
        };
        details.extend(entries.iter().filter_map(|entry| match forge {
            Forge::GitHub => parse_github_pr_detail(entry),
            Forge::GitLab => parse_gitlab_pr_detail(entry),
        }));
    }
    Ok(details)
}

/// Fetch every open issue in the repository containing `workspace`, with as
/// much detail as the forge CLI can return in one call: assignees, labels,
/// milestone, and the description. Used by `/export issue`.
///
/// GitHub: `gh issue list --json ...` — a single call that already excludes
/// pull requests. GitLab: `glab api projects/:id/issues?state=opened` (the
/// REST list endpoint), paginated so a repository with more than one page of
/// issues is reported in full. Each issue's comments are then fetched with
/// one further CLI call per issue (see [`fetch_comments`]): GitHub's list
/// stops at 100 comments, so it is not asked for them, and GitLab's carries
/// only a count.
///
/// Like [`fetch_pull_request_details`], CLI/network failures surface as
/// `Err` once the retries are used up, since `/export issue` is an explicit user action that should
/// report why the report could not be built rather than silently producing
/// an empty one.
pub fn fetch_issue_details(workspace: &Path, forge: Forge) -> Result<Vec<IssueDetail>> {
    let repo_root = discover_git_root(workspace)
        .ok_or_else(|| anyhow!("export issue is only available inside a Git repository"))?;
    let cli = forge.cli();
    let args: Vec<&str> = match forge {
        Forge::GitHub => vec![
            "issue",
            "list",
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number,title,author,createdAt,updatedAt,milestone,assignees,labels,body,url",
        ],
        Forge::GitLab => vec![
            "api",
            "projects/:id/issues?state=opened&per_page=100",
            "--paginate",
        ],
    };
    let output = match forge_read(&repo_root, cli, &args) {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!(
                "export issue requires the {cli} CLI to be installed"
            ));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        return Err(anyhow!(
            "{cli} issue list failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let mut issues = parse_issue_details(&output.stdout, forge)?;
    for_each_concurrently(&mut issues, |issue| {
        issue.comments = fetch_comments(&repo_root, &GetCommentsTarget::Issue(issue.number), forge)
            .with_context(|| format!("failed to fetch the comments of #{}", issue.number))?;
        issue.comment_count = issue.comments.len();
        Ok(())
    })?;
    Ok(issues)
}

/// Parse the JSON printed by `gh issue list --json ...` / `glab api
/// .../issues --paginate` into [`IssueDetail`]s. The output is one JSON array
/// — or, with `--paginate`, several back to back, one per page — so it is
/// read as a stream of values and every array's entries are collected.
/// Entries missing their number are skipped; every other field falls back to
/// its empty/default value rather than failing the whole parse, since forges
/// vary in which optional fields they populate.
pub fn parse_issue_details(stdout: &[u8], forge: Forge) -> Result<Vec<IssueDetail>> {
    let text = String::from_utf8_lossy(stdout);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut issues = Vec::new();
    for value in serde_json::Deserializer::from_str(trimmed).into_iter::<serde_json::Value>() {
        let value = value.context("failed to parse forge issue details as JSON")?;
        let Some(entries) = value.as_array() else {
            continue;
        };
        issues.extend(entries.iter().filter_map(|entry| match forge {
            Forge::GitHub => parse_github_issue_detail(entry),
            Forge::GitLab => parse_gitlab_issue_detail(entry),
        }));
    }
    Ok(issues)
}

fn parse_github_issue_detail(entry: &serde_json::Value) -> Option<IssueDetail> {
    let number = entry.get("number")?.as_u64()?;
    let comments = entry.get("comments").and_then(serde_json::Value::as_array);
    Some(IssueDetail {
        number,
        title: json_str(entry, "title"),
        author: json_login(entry.get("author"), "login"),
        created_at: format_comment_date(&json_str(entry, "createdAt")),
        updated_at: format_comment_date(&json_str(entry, "updatedAt")),
        milestone: entry
            .get("milestone")
            .map(|milestone| json_str(milestone, "title"))
            .unwrap_or_default(),
        comment_count: comments.map(Vec::len).unwrap_or(0),
        assignees: json_string_array(entry, "assignees", "login"),
        labels: json_string_array(entry, "labels", "name"),
        body: json_str(entry, "body").trim().to_string(),
        // Filled by `fetch_issue_details` in a follow-up call per issue.
        comments: Vec::new(),
        url: json_str(entry, "url"),
    })
}

fn parse_gitlab_issue_detail(entry: &serde_json::Value) -> Option<IssueDetail> {
    let number = entry.get("iid")?.as_u64()?;
    Some(IssueDetail {
        number,
        title: json_str(entry, "title"),
        author: json_login(entry.get("author"), "username"),
        created_at: format_comment_date(&json_str(entry, "created_at")),
        updated_at: format_comment_date(&json_str(entry, "updated_at")),
        milestone: entry
            .get("milestone")
            .map(|milestone| json_str(milestone, "title"))
            .unwrap_or_default(),
        comment_count: entry
            .get("user_notes_count")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize,
        assignees: json_string_array(entry, "assignees", "username"),
        labels: entry
            .get("labels")
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        body: json_str(entry, "description").trim().to_string(),
        // Filled by `fetch_issue_details` in a follow-up call per issue.
        comments: Vec::new(),
        url: json_str(entry, "web_url"),
    })
}

/// The `field` (`login` on GitHub, `username` on GitLab) of a user object,
/// or `"unknown"` when the object or field is missing.
fn json_login(user: Option<&serde_json::Value>, field: &str) -> String {
    user.and_then(|user| user.get(field))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string()
}

fn json_str(entry: &serde_json::Value, key: &str) -> String {
    entry
        .get(key)
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default()
        .to_string()
}

/// Pull a `[{path, additions, deletions}, ...]` array (GitHub's `files` field)
/// into [`ChangedFile`]s. Entries missing a path are skipped.
fn json_changed_files(entry: &serde_json::Value, key: &str) -> Vec<ChangedFile> {
    entry
        .get(key)
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let path = item
                        .get("path")
                        .and_then(serde_json::Value::as_str)?
                        .to_string();
                    Some(ChangedFile {
                        path,
                        additions: item
                            .get("additions")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0),
                        deletions: item
                            .get("deletions")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

fn json_string_array(entry: &serde_json::Value, key: &str, field: &str) -> Vec<String> {
    entry
        .get(key)
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get(field).and_then(serde_json::Value::as_str))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// GitHub's `mergeable` GraphQL enum: MERGEABLE, CONFLICTING, UNKNOWN. GitHub
/// computes it lazily, so a pull request nobody has looked at recently reads
/// UNKNOWN (`None`) until [`fetch_conflicting`] asks again.
fn github_conflicting(entry: &serde_json::Value) -> Option<bool> {
    match entry.get("mergeable").and_then(serde_json::Value::as_str) {
        Some("MERGEABLE") => Some(false),
        Some("CONFLICTING") => Some(true),
        _ => None,
    }
}

/// GitLab's `has_conflicts`, or failing that whether `merge_status` is
/// `cannot_be_merged`.
fn gitlab_conflicting(entry: &serde_json::Value) -> Option<bool> {
    entry
        .get("has_conflicts")
        .and_then(serde_json::Value::as_bool)
        .or_else(|| {
            entry
                .get("merge_status")
                .and_then(serde_json::Value::as_str)
                .map(|status| status == "cannot_be_merged")
        })
}

/// How many times [`fetch_conflicting`] asks for a pull request's mergeable
/// state, and how long it waits between asks while the forge computes it.
const CONFLICT_ATTEMPTS: usize = 3;
const CONFLICT_RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(2);

/// Ask the forge for one pull request's conflict state directly, retrying
/// while it is still unknown — the first ask makes GitHub (or GitLab, via
/// `with_merge_status_recheck`) compute it. `None` when it stays unknown.
fn fetch_conflicting(repo_root: &Path, number: u64, forge: Forge) -> Option<bool> {
    let number = number.to_string();
    let path = format!("projects/:id/merge_requests/{number}?with_merge_status_recheck=true");
    for attempt in 0..CONFLICT_ATTEMPTS {
        if attempt > 0 {
            std::thread::sleep(CONFLICT_RETRY_DELAY);
        }
        let conflicting = match forge {
            Forge::GitHub => command_json(
                repo_root,
                "gh",
                &["pr", "view", &number, "--json", "mergeable"],
            )
            .and_then(|value| github_conflicting(&value)),
            Forge::GitLab => command_json(repo_root, "glab", &["api", &path])
                .and_then(|value| gitlab_conflicting(&value)),
        };
        if conflicting.is_some() {
            return conflicting;
        }
    }
    None
}

fn parse_github_pr_detail(entry: &serde_json::Value) -> Option<PullRequestDetail> {
    let number = entry.get("number")?.as_u64()?;
    let author = entry
        .get("author")
        .and_then(|author| author.get("login"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let conflicting = github_conflicting(entry);
    let comments = entry.get("comments").and_then(serde_json::Value::as_array);
    let comment_count = comments.map(Vec::len).unwrap_or(0);

    // The latest review state per author, then any reviewer still awaiting a
    // review (present in `reviewRequests` but not yet in `reviews`).
    let mut reviewers: Vec<PullRequestReviewer> = Vec::new();
    if let Some(reviews) = entry.get("reviews").and_then(serde_json::Value::as_array) {
        for review in reviews {
            let login = review
                .get("author")
                .and_then(|author| author.get("login"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let state = humanize_review_state(
                review
                    .get("state")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or(""),
            );
            match reviewers.iter_mut().find(|r| r.login == login) {
                Some(existing) => existing.state = state,
                None => reviewers.push(PullRequestReviewer { login, state }),
            }
        }
    }
    if let Some(requests) = entry
        .get("reviewRequests")
        .and_then(serde_json::Value::as_array)
    {
        for request in requests {
            let login = request
                .get("login")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            if !reviewers.iter().any(|r| r.login == login) {
                reviewers.push(PullRequestReviewer {
                    login,
                    state: "Pending".to_string(),
                });
            }
        }
    }

    Some(PullRequestDetail {
        number,
        title: json_str(entry, "title"),
        author,
        created_at: format_comment_date(&json_str(entry, "createdAt")),
        updated_at: format_comment_date(&json_str(entry, "updatedAt")),
        base: json_str(entry, "baseRefName"),
        head: json_str(entry, "headRefName"),
        draft: entry
            .get("isDraft")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
        conflicting,
        comment_count,
        reviewers,
        assignees: json_string_array(entry, "assignees", "login"),
        labels: json_string_array(entry, "labels", "name"),
        files: json_changed_files(entry, "files"),
        // Filled by `fetch_pull_request_details` in a follow-up call per
        // pull request.
        comments: Vec::new(),
        url: json_str(entry, "url"),
        // Filled by `fetch_pull_request_details` in a follow-up call per
        // pull request — neither forge's list endpoint carries checks.
        checks: Vec::new(),
    })
}

/// Turn a GitHub review state (`APPROVED`, `CHANGES_REQUESTED`, ...) into the
/// label shown in the report. An unrecognised or empty state is passed
/// through so a future GitHub state still shows up rather than vanishing.
fn humanize_review_state(state: &str) -> String {
    match state {
        "APPROVED" => "Approved".to_string(),
        "CHANGES_REQUESTED" => "Changes requested".to_string(),
        "COMMENTED" => "Commented".to_string(),
        "DISMISSED" => "Dismissed".to_string(),
        "PENDING" => "Pending".to_string(),
        "" => "Unknown".to_string(),
        other => other.to_string(),
    }
}

fn parse_gitlab_pr_detail(entry: &serde_json::Value) -> Option<PullRequestDetail> {
    let number = entry.get("iid")?.as_u64()?;
    let author = entry
        .get("author")
        .and_then(|author| author.get("username"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let conflicting = gitlab_conflicting(entry);
    let comment_count = entry
        .get("user_notes_count")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0) as usize;
    let reviewers = entry
        .get("reviewers")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.get("username").and_then(serde_json::Value::as_str))
                .map(|login| PullRequestReviewer {
                    login: login.to_string(),
                    state: "Requested".to_string(),
                })
                .collect()
        })
        .unwrap_or_default();

    Some(PullRequestDetail {
        number,
        title: json_str(entry, "title"),
        author,
        created_at: format_comment_date(&json_str(entry, "created_at")),
        updated_at: format_comment_date(&json_str(entry, "updated_at")),
        base: json_str(entry, "target_branch"),
        head: json_str(entry, "source_branch"),
        draft: entry
            .get("draft")
            .and_then(serde_json::Value::as_bool)
            .or_else(|| {
                entry
                    .get("work_in_progress")
                    .and_then(serde_json::Value::as_bool)
            })
            .unwrap_or(false),
        conflicting,
        comment_count,
        reviewers,
        assignees: json_string_array(entry, "assignees", "username"),
        labels: entry
            .get("labels")
            .and_then(serde_json::Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        // The merge-request list endpoint carries no diff; a per-MR call
        // would be needed to fill this in, which `/export pr` skips to avoid
        // one extra round trip per open merge request.
        files: Vec::new(),
        // Filled by `fetch_pull_request_details` in a follow-up call per
        // merge request.
        comments: Vec::new(),
        url: json_str(entry, "web_url"),
        // Filled by `fetch_pull_request_details` in a follow-up call per
        // merge request — see `fetch_gitlab_checks`.
        checks: Vec::new(),
    })
}

/// Fetch one pull/merge request's CI checks, for the `/export pr` report's
/// final "Checks" section.
///
/// GitHub: `gh pr checks <number> --json name,bucket` — a single call that
/// already sorts each check's raw status into `gh`'s pass/fail/pending/
/// skipping/cancel buckets. GitLab has no equivalent "checks" command; the
/// closest is the merge request's most recent pipeline (newest-first from
/// `.../merge_requests/:iid/pipelines`), whose jobs are fetched in a second
/// call and folded onto the same buckets by [`gitlab_job_bucket`].
///
/// Never errors — a pull request with no CI configured, an unauthenticated
/// CLI, or (for GitLab) no pipeline at all all just report no checks, so a
/// missing/broken CI setup can't break the rest of the `/export pr` report.
pub fn fetch_pull_request_checks(
    repo_root: &Path,
    number: u64,
    forge: Forge,
) -> Vec<PullRequestCheck> {
    match forge {
        Forge::GitHub => fetch_github_checks(repo_root, number),
        Forge::GitLab => fetch_gitlab_checks(repo_root, number),
    }
}

fn command_json(repo_root: &Path, cli: &str, args: &[&str]) -> Option<serde_json::Value> {
    let output = forge_read(repo_root, cli, args).ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(text.trim()).ok()
}

fn fetch_github_checks(repo_root: &Path, number: u64) -> Vec<PullRequestCheck> {
    let number = number.to_string();
    let Some(value) = command_json(
        repo_root,
        "gh",
        &["pr", "checks", &number, "--json", "name,bucket"],
    ) else {
        return Vec::new();
    };
    value
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|entry| {
            let name = entry.get("name").and_then(serde_json::Value::as_str)?;
            let bucket = entry
                .get("bucket")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            Some(PullRequestCheck {
                name: name.to_string(),
                bucket: bucket.to_string(),
            })
        })
        .collect()
}

fn fetch_gitlab_checks(repo_root: &Path, number: u64) -> Vec<PullRequestCheck> {
    let pipelines = command_json(
        repo_root,
        "glab",
        &[
            "api",
            &format!("projects/:id/merge_requests/{number}/pipelines"),
        ],
    );
    let Some(pipeline_id) = pipelines
        .as_ref()
        .and_then(serde_json::Value::as_array)
        .and_then(|items| items.first())
        .and_then(|pipeline| pipeline.get("id"))
        .and_then(serde_json::Value::as_u64)
    else {
        return Vec::new();
    };
    let Some(jobs) = command_json(
        repo_root,
        "glab",
        &["api", &format!("projects/:id/pipelines/{pipeline_id}/jobs")],
    ) else {
        return Vec::new();
    };
    jobs.as_array()
        .map(Vec::as_slice)
        .unwrap_or_default()
        .iter()
        .filter_map(|job| {
            let name = job.get("name").and_then(serde_json::Value::as_str)?;
            let status = job
                .get("status")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default();
            Some(PullRequestCheck {
                name: name.to_string(),
                bucket: gitlab_job_bucket(status).to_string(),
            })
        })
        .collect()
}

/// Fold a GitLab CI job status onto `gh pr checks --json bucket`'s
/// categories, so `/export pr` can colour both forges' checks the same way.
/// An unrecognised status (GitLab has added a few over time) falls back to
/// empty, which the report renders as "UNKNOWN" rather than guessing.
fn gitlab_job_bucket(status: &str) -> &'static str {
    match status {
        "success" => "pass",
        "failed" => "fail",
        "running" | "pending" | "created" | "waiting_for_resource" | "preparing" | "scheduled" => {
            "pending"
        }
        "canceled" => "cancel",
        "skipped" | "manual" => "skipping",
        _ => "",
    }
}

pub fn try_forge_create_pr(
    repo_root: &Path,
    branch: &str,
    base_ref: &str,
    forge: Forge,
) -> Result<String> {
    let full_message = String::from_utf8_lossy(
        &std::process::Command::new("git")
            .arg("-C")
            .arg(repo_root)
            .args(["log", "-1", "--format=%B"])
            .output()
            .context("failed to run git log")?
            .stdout,
    )
    .trim()
    .to_string();
    let (title, body) = match full_message.split_once('\n') {
        Some((subject, rest)) => (subject.trim().to_string(), rest.trim().to_string()),
        None => (full_message.clone(), String::new()),
    };
    if title.is_empty() {
        return Err(anyhow!(
            "commit message is empty; cannot derive a pull request title"
        ));
    }
    let push = std::process::Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["push", "--set-upstream", "origin", branch])
        .output()
        .context("failed to run git push")?;
    if !push.status.success() {
        let stderr = String::from_utf8_lossy(&push.stderr).trim().to_string();
        return Err(anyhow!(
            "git push failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let base = base_ref.trim_start_matches("origin/");
    let cli = forge.cli();
    // GitHub: `gh pr create --title T --body B --base BASE`.
    // GitLab: `glab mr create --title T --description B --source-branch BRANCH
    //          --target-branch BASE --yes` (`--yes` skips the interactive prompt).
    let args: Vec<&str> = match forge {
        Forge::GitHub => vec![
            "pr", "create", "--title", &title, "--body", &body, "--base", base,
        ],
        Forge::GitLab => vec![
            "mr",
            "create",
            "--title",
            &title,
            "--description",
            &body,
            "--source-branch",
            branch,
            "--target-branch",
            base,
            "--yes",
        ],
    };
    let output = match std::process::Command::new(cli)
        .args(&args)
        .current_dir(repo_root)
        .output()
    {
        Ok(output) => output,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(anyhow!(
                "pull_request requires the {cli} CLI to be installed"
            ));
        }
        Err(err) => return Err(err).context(format!("failed to run {cli}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let request = if forge == Forge::GitHub { "pr" } else { "mr" };
        return Err(anyhow!(
            "{cli} {request} create failed{}",
            if stderr.is_empty() {
                String::new()
            } else {
                format!(": {stderr}")
            }
        ));
    }
    let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
    Ok(if stdout.is_empty() {
        format!("Created pull request from '{branch}'")
    } else {
        stdout
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::process_env_lock;
    use tempfile::tempdir;

    #[test]
    fn issue_create_cli_args_map_to_each_forge() {
        use std::borrow::Cow;

        let args = IssueCreateArgs {
            title: Cow::Borrowed("Crash on startup"),
            body: Cow::Borrowed("Steps to reproduce"),
            labels: vec![Cow::Borrowed("bug"), Cow::Borrowed("urgent")],
            assignees: vec![Cow::Borrowed("alice")],
        };
        assert_eq!(
            issue_create_cli_args(&args, Forge::GitHub),
            vec![
                "issue",
                "create",
                "--title",
                "Crash on startup",
                "--body",
                "Steps to reproduce",
                "--label",
                "bug",
                "--label",
                "urgent",
                "--assignee",
                "alice",
            ]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
        );
        // GitLab spells the body `--description` and needs `--yes` so the CLI
        // never prompts.
        assert_eq!(
            issue_create_cli_args(&args, Forge::GitLab),
            vec![
                "issue",
                "create",
                "--title",
                "Crash on startup",
                "--description",
                "Steps to reproduce",
                "--label",
                "bug",
                "--label",
                "urgent",
                "--assignee",
                "alice",
                "--yes",
            ]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
        );
    }

    #[test]
    fn issue_create_cli_args_always_send_a_body() {
        use std::borrow::Cow;

        // An empty body still passes `--body`/`--description` so neither CLI
        // prompts interactively.
        let args = IssueCreateArgs {
            title: Cow::Borrowed("Crash"),
            body: Cow::Borrowed(""),
            labels: Vec::new(),
            assignees: Vec::new(),
        };
        assert_eq!(
            issue_create_cli_args(&args, Forge::GitHub),
            vec!["issue", "create", "--title", "Crash", "--body", ""]
                .into_iter()
                .map(str::to_string)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            issue_create_cli_args(&args, Forge::GitLab)
                .last()
                .map(String::as_str),
            Some("--yes")
        );
    }

    #[test]
    fn parses_gitlab_member_usernames() {
        // The `username` field is pulled out of each member object, in order and
        // de-duplicated, ignoring the other fields (id, name, ...).
        let json = r#"[
            {"id": 1, "username": "alice", "name": "Alice A"},
            {"id": 2, "username": "bob", "name": "Bob B"},
            {"id": 3, "username": "alice", "name": "Alice again"}
        ]"#;
        assert_eq!(
            parse_member_usernames(json, "username"),
            vec!["alice", "bob"]
        );
        // No matching field ⇒ empty.
        assert!(parse_member_usernames(json, "email").is_empty());
        assert!(parse_member_usernames("", "username").is_empty());
    }

    #[test]
    fn parses_github_pull_request_list() {
        let json =
            br#"[{"number":90,"title":"Add pull completion"},{"number":58,"title":"Fix rebase"}]"#;
        let requests = parse_pull_request_list(json, Forge::GitHub).expect("parse");
        assert_eq!(
            requests,
            vec![
                PullRequest {
                    number: 90,
                    title: "Add pull completion".to_string(),
                },
                PullRequest {
                    number: 58,
                    title: "Fix rebase".to_string(),
                },
            ]
        );
    }

    #[test]
    fn parses_gitlab_merge_request_list_by_iid() {
        // GitLab keys the user-facing number as `iid`, not `number`.
        let json = br#"[{"iid":7,"title":"Tidy docs"}]"#;
        let requests = parse_pull_request_list(json, Forge::GitLab).expect("parse");
        assert_eq!(
            requests,
            vec![PullRequest {
                number: 7,
                title: "Tidy docs".to_string(),
            }]
        );
    }

    #[test]
    fn empty_pull_request_list_is_empty() {
        assert!(
            parse_pull_request_list(b"", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(
            parse_pull_request_list(b"[]\n", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
    }

    #[test]
    fn transient_failures_are_told_from_lasting_ones() {
        for stderr in [
            "unexpected end of JSON input",
            "HTTP 502: 502 Bad Gateway (https://api.github.com/graphql)",
            "HTTP 504: 504 Gateway Timeout (https://api.github.com/graphql)",
            "read tcp 10.0.0.1:1->10.0.0.2:443: read: connection reset by peer",
        ] {
            assert!(is_transient_failure(stderr), "{stderr}");
        }
        for stderr in [
            "",
            "HTTP 401: Bad credentials (https://api.github.com/graphql)",
            "GraphQL: Could not resolve to a Repository with the name 'o/r'.",
            "To get started with GitHub CLI, please run:  gh auth login",
        ] {
            assert!(!is_transient_failure(stderr), "{stderr}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn retry_stops_at_success_a_lasting_failure_or_the_last_attempt() {
        use std::os::unix::process::ExitStatusExt;
        // Runs `outcomes` in order (`None` succeeds, `Some` fails with that
        // error output) and reports the attempts made and the final success.
        let run = |outcomes: &[Option<&str>]| {
            let mut attempts = 0;
            let output = retry_transient(&[std::time::Duration::ZERO; 2], || {
                let outcome = outcomes[attempts];
                attempts += 1;
                Ok(std::process::Output {
                    status: std::process::ExitStatus::from_raw(if outcome.is_some() {
                        1 << 8
                    } else {
                        0
                    }),
                    stdout: Vec::new(),
                    stderr: outcome.unwrap_or_default().into(),
                })
            })
            .expect("output");
            (attempts, output.status.success())
        };
        let bad_gateway = Some("HTTP 502: 502 Bad Gateway");
        assert_eq!(run(&[None]), (1, true));
        assert_eq!(run(&[bad_gateway, None]), (2, true));
        assert_eq!(run(&[bad_gateway, bad_gateway, None]), (3, true));
        assert_eq!(run(&[bad_gateway; 3]), (3, false));
        assert_eq!(run(&[Some("HTTP 401: Bad credentials")]), (1, false));
    }

    #[test]
    fn parses_paginated_comment_lists() {
        // `gh api --paginate` / `glab api --paginate` print one JSON array per
        // page, back to back; every page's comments must be collected.
        let json = br#"[{"user":{"login":"alice"},"created_at":"2026-06-01T12:30:45Z","body":"First page"}]
[{"user":{"login":"bob"},"created_at":"2026-06-02T08:00:00Z","body":"Second page"}]"#;
        let comments = parse_comment_list(json, Forge::GitHub).expect("parse");
        let bodies: Vec<&str> = comments.iter().map(|c| c.body.as_str()).collect();
        assert_eq!(bodies, vec!["First page", "Second page"]);
    }

    #[test]
    fn parses_github_comment_list() {
        // The REST shape served by `gh api .../comments`; conversation comments
        // and pull request review comments both look like this.
        let json = br#"[{"user":{"login":"alice"},"created_at":"2026-06-01T12:30:45Z","body":"Looks good!\n"},{"user":{"login":"bob"},"created_at":"2026-06-02T08:00:00Z","body":"Merged."}]"#;
        let comments = parse_comment_list(json, Forge::GitHub).expect("parse");
        assert_eq!(
            comments,
            vec![
                IssueComment {
                    author: "alice".to_string(),
                    date: "2026-06-01 12:30:45".to_string(),
                    body: "Looks good!".to_string(),
                },
                IssueComment {
                    author: "bob".to_string(),
                    date: "2026-06-02 08:00:00".to_string(),
                    body: "Merged.".to_string(),
                },
            ]
        );
    }

    #[test]
    fn parses_gitlab_note_list_and_skips_system_notes() {
        // GitLab notes mix human comments with system notes (label changes,
        // assignments, ...); only the human ones must survive.
        let json = br#"[{"author":{"username":"alice"},"created_at":"2026-06-01T12:30:45.123Z","body":"Looks good!","system":false},{"author":{"username":"bot"},"created_at":"2026-06-01T13:00:00.000Z","body":"changed the label","system":true}]"#;
        let comments = parse_comment_list(json, Forge::GitLab).expect("parse");
        assert_eq!(
            comments,
            vec![IssueComment {
                author: "alice".to_string(),
                date: "2026-06-01 12:30:45".to_string(),
                body: "Looks good!".to_string(),
            }]
        );
    }

    #[test]
    fn empty_comment_list_is_empty() {
        assert!(
            parse_comment_list(b"", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(
            parse_comment_list(b"[]\n", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(
            parse_comment_list(b"[]\n", Forge::GitLab)
                .expect("parse")
                .is_empty()
        );
    }

    #[test]
    fn pull_request_entry_without_number_is_skipped() {
        let json = br#"[{"title":"no number"},{"number":3,"title":"ok"}]"#;
        let requests = parse_pull_request_list(json, Forge::GitHub).expect("parse");
        assert_eq!(
            requests,
            vec![PullRequest {
                number: 3,
                title: "ok".to_string(),
            }]
        );
    }

    #[test]
    fn pr_sync_advice_flags_rebase_and_squash() {
        let _env_lock = process_env_lock().lock().unwrap_or_else(|p| p.into_inner());
        let workspace = tempdir().expect("workspace");
        let home = tempdir().expect("home");
        let _home_guard = EnvVarGuard::set_path("HOME", home.path());
        init_git_for_test(workspace.path());

        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(workspace.path())
                .status()
                .expect("git command");
        };
        let commit = |name: &str, content: &str, msg: &str| {
            std::fs::write(workspace.path().join(name), content).expect("write");
            git(&["add", "."]);
            git(&["commit", "-m", msg]);
        };

        git(&["checkout", "-B", "main"]);
        commit("base.txt", "base\n", "Base commit");

        // Feature branch with two commits (squash needed).
        git(&["checkout", "-b", "pr-1"]);
        commit("feature.txt", "feat1\n", "First feature commit");
        commit("feature.txt", "feat2\n", "Second feature commit");

        // Advance main so the branch is also behind (rebase needed).
        git(&["checkout", "main"]);
        commit("base.txt", "base2\n", "Base advances");
        git(&["checkout", "pr-1"]);

        let advice = pr_sync_advice(workspace.path()).expect("advice expected");
        assert!(advice.contains("run /rebase"), "missing rebase: {advice}");
        assert!(advice.contains("run /squash"), "missing squash: {advice}");
        assert!(
            advice.contains("1 commit behind main"),
            "behind text: {advice}"
        );
        assert!(
            advice.contains("2 commits ahead of main"),
            "ahead text: {advice}"
        );

        // `pull` lists the branch's commits too, newest first.
        let listing = pr_commit_listing(workspace.path()).expect("listing expected");
        let lines: Vec<&str> = listing.lines().collect();
        assert_eq!(lines[0], "Commits on top of main:", "{listing}");
        assert!(lines[1].ends_with(" Second feature commit"), "{listing}");
        assert!(lines[2].ends_with(" First feature commit"), "{listing}");
        assert_eq!(lines.len(), 3, "{listing}");
    }

    #[test]
    fn comment_templates_fill_in_their_placeholders() {
        let values = vec![
            ("number", "231".to_string()),
            ("title", "Leave room".to_string()),
            ("author", "alice".to_string()),
            ("branch", "pr-231".to_string()),
            ("base", "main".to_string()),
            ("url", String::new()),
        ];
        let text = render_comment_template(
            "Thanks @{author}! #{number} ({title}) needs {branch} rebased on {base}.\n\
             Other braces {stay} as {} written.",
            231,
            &values,
        )
        .expect("rendered");
        assert_eq!(
            text,
            "Thanks @alice! #231 (Leave room) needs pr-231 rebased on main.\n\
             Other braces {stay} as {} written."
        );
        // A placeholder the number has no value for is refused, never posted.
        let err = render_comment_template("See {url}", 231, &values).unwrap_err();
        assert!(err.to_string().contains("{url}"), "{err}");
        // A template without placeholders goes out untouched.
        assert_eq!(
            render_comment_template("Merged, thanks.", 231, &[]).expect("plain"),
            "Merged, thanks."
        );
        assert_eq!(
            template_placeholders("{number} {base} {nope}"),
            vec!["number", "base"]
        );
    }

    #[test]
    fn pr_sync_advice_silent_when_up_to_date() {
        let _env_lock = process_env_lock().lock().unwrap_or_else(|p| p.into_inner());
        let workspace = tempdir().expect("workspace");
        let home = tempdir().expect("home");
        let _home_guard = EnvVarGuard::set_path("HOME", home.path());
        init_git_for_test(workspace.path());

        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(workspace.path())
                .status()
                .expect("git command");
        };

        git(&["checkout", "-B", "main"]);
        std::fs::write(workspace.path().join("base.txt"), "base\n").expect("write");
        git(&["add", "."]);
        git(&["commit", "-m", "Base commit"]);

        // Single commit, fully up to date with main: no advice.
        git(&["checkout", "-b", "pr-2"]);
        std::fs::write(workspace.path().join("feature.txt"), "feat\n").expect("write");
        git(&["add", "."]);
        git(&["commit", "-m", "Lone feature commit"]);

        assert!(pr_sync_advice(workspace.path()).is_none());
        // A single commit is not listed either.
        assert!(pr_commit_listing(workspace.path()).is_none());
    }

    #[test]
    fn create_pull_request_blocks_with_combined_hint() {
        let _env_lock = process_env_lock().lock().unwrap_or_else(|p| p.into_inner());
        let workspace = tempdir().expect("workspace");
        let home = tempdir().expect("home");
        let _home_guard = EnvVarGuard::set_path("HOME", home.path());
        init_git_for_test(workspace.path());

        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .args(args)
                .current_dir(workspace.path())
                .status()
                .expect("git command");
        };
        let commit = |name: &str, content: &str, msg: &str| {
            std::fs::write(workspace.path().join(name), content).expect("write");
            git(&["add", "."]);
            git(&["commit", "-m", msg]);
        };

        git(&["checkout", "-B", "main"]);
        commit("base.txt", "base\n", "Base commit");

        git(&["checkout", "-b", "feature/pr"]);
        commit("feature.txt", "feat1\n", "First feature commit");
        commit("feature.txt", "feat2\n", "Second feature commit");

        git(&["checkout", "main"]);
        commit("base.txt", "base2\n", "Base advances");
        git(&["checkout", "feature/pr"]);

        // Auto-fixes disabled: creation is blocked with the shared hint.
        let result = create_pull_request_output(workspace.path(), false, false, Forge::GitHub);
        let msg = result
            .expect_err("PR creation should be blocked")
            .to_string();
        assert!(msg.contains("This pull request needs attention"), "{msg}");
        assert!(msg.contains("run /rebase"), "{msg}");
        assert!(msg.contains("run /squash"), "{msg}");
    }

    #[test]
    fn behind_default_branch_counts_unincorporated_base_commits() {
        let _env_lock = process_env_lock().lock().unwrap_or_else(|p| p.into_inner());
        let workspace = tempdir().expect("workspace");
        let home = tempdir().expect("home");
        let _home_guard = EnvVarGuard::set_path("HOME", home.path());
        init_git_for_test(workspace.path());

        git_run(workspace.path(), &["checkout", "-B", "main"]);
        std::fs::write(workspace.path().join("base.txt"), "base\n").expect("write base");
        git_run(workspace.path(), &["add", "."]);
        git_run(workspace.path(), &["commit", "-m", "Base commit"]);

        // A fresh feature branch is up to date with main.
        git_run(workspace.path(), &["checkout", "-b", "feature/behind-test"]);
        let (behind, base_ref) = behind_default_branch(workspace.path()).expect("behind");
        assert_eq!((behind, base_ref.as_str()), (0, "main"));

        // A commit landing on main afterwards leaves the branch behind.
        git_run(workspace.path(), &["checkout", "main"]);
        std::fs::write(workspace.path().join("newer.txt"), "newer\n").expect("write newer");
        git_run(workspace.path(), &["add", "."]);
        git_run(workspace.path(), &["commit", "-m", "Newer base commit"]);
        git_run(workspace.path(), &["checkout", "feature/behind-test"]);

        let (behind, base_ref) = behind_default_branch(workspace.path()).expect("behind");
        assert_eq!((behind, base_ref.as_str()), (1, "main"));
    }
    #[test]
    fn comment_all_summary_lists_failures_last() {
        use crate::git::CommentAllOutcome;

        let none = CommentAllOutcome {
            commented: Vec::new(),
            failed: Vec::new(),
        };
        assert_eq!(none.summary(), "No open pull requests to comment on");
        let mixed = CommentAllOutcome {
            commented: vec![12, 14],
            failed: vec![(13, "gh pr comment failed: locked".to_string())],
        };
        assert_eq!(
            mixed.summary(),
            "Added comment on pull request #12\n\
             Added comment on pull request #14\n\
             Failed to comment on pull request #13: gh pr comment failed: locked"
        );
    }

    #[test]
    fn comment_report_keywords_error_without_a_stored_report() {
        use crate::commands::CommentBody;
        use crate::git::{ReviewReports, comment_output, git_init};

        let workspace = tempdir().expect("workspace");
        git_init(workspace.path()).expect("git init");

        // `with review` / `with auto review` need a report from this session.
        let err = comment_output(
            workspace.path(),
            48,
            &CommentBody::Review,
            ReviewReports::default(),
            crate::git::Forge::GitHub,
        )
        .expect_err("no review report");
        assert!(err.to_string().contains("run /review first"), "{err:#}");

        let err = comment_output(
            workspace.path(),
            48,
            &CommentBody::AutoReview,
            ReviewReports {
                review: Some("**Patch approved**"),
                auto_review: None,
                review_feedback: None,
                last_was_auto: false,
            },
            crate::git::Forge::GitHub,
        )
        .expect_err("no auto review report");
        assert!(
            err.to_string().contains("run /auto_review first"),
            "{err:#}"
        );
    }

    #[test]
    fn parses_github_pull_request_details() {
        let json = br#"[{
            "number": 42,
            "title": "Add pull completion",
            "author": {"login": "alice"},
            "createdAt": "2026-06-01T12:30:45Z",
            "updatedAt": "2026-06-02T08:00:00Z",
            "baseRefName": "main",
            "headRefName": "feature/completion",
            "isDraft": false,
            "mergeable": "CONFLICTING",
            "comments": [
                {"author": {"login": "dave"}, "body": "Looks good, thanks!", "createdAt": "2026-06-02T09:15:00Z"},
                {"author": {"login": "alice"}, "body": "hi", "createdAt": "2026-06-01T13:00:00Z"}
            ],
            "reviews": [
                {"author": {"login": "bob"}, "state": "APPROVED"},
                {"author": {"login": "carol"}, "state": "CHANGES_REQUESTED"},
                {"author": {"login": "bob"}, "state": "COMMENTED"}
            ],
            "reviewRequests": [{"login": "dave"}],
            "assignees": [{"login": "alice"}],
            "labels": [{"name": "enhancement"}],
            "files": [
                {"path": "src/main.rs", "additions": 8, "deletions": 2},
                {"path": "src/lib.rs", "additions": 2, "deletions": 2}
            ],
            "url": "https://github.com/o/r/pull/42"
        }]"#;
        let details = parse_pull_request_details(json, Forge::GitHub).expect("parse");
        assert_eq!(details.len(), 1);
        let pr = &details[0];
        assert_eq!(pr.number, 42);
        assert_eq!(pr.author, "alice");
        assert_eq!(pr.conflicting, Some(true));
        assert_eq!(pr.comment_count, 2);
        // Comments are fetched in a follow-up call, not from the list.
        assert!(pr.comments.is_empty());
        assert_eq!(
            pr.files,
            vec![
                ChangedFile {
                    path: "src/main.rs".to_string(),
                    additions: 8,
                    deletions: 2,
                },
                ChangedFile {
                    path: "src/lib.rs".to_string(),
                    additions: 2,
                    deletions: 2,
                },
            ]
        );
        assert_eq!(pr.assignees, vec!["alice".to_string()]);
        assert_eq!(pr.labels, vec!["enhancement".to_string()]);
        // bob's later COMMENTED review replaces the earlier APPROVED one;
        // carol keeps CHANGES_REQUESTED; dave is still awaiting review.
        assert_eq!(
            pr.reviewers,
            vec![
                PullRequestReviewer {
                    login: "bob".to_string(),
                    state: "Commented".to_string(),
                },
                PullRequestReviewer {
                    login: "carol".to_string(),
                    state: "Changes requested".to_string(),
                },
                PullRequestReviewer {
                    login: "dave".to_string(),
                    state: "Pending".to_string(),
                },
            ]
        );
    }

    #[test]
    fn parses_gitlab_pull_request_details() {
        let json = br#"[{
            "iid": 7,
            "title": "Tidy docs",
            "author": {"username": "erin"},
            "created_at": "2026-06-01T12:30:45.000Z",
            "updated_at": "2026-06-02T08:00:00.000Z",
            "target_branch": "main",
            "source_branch": "docs",
            "work_in_progress": true,
            "has_conflicts": false,
            "user_notes_count": 3,
            "reviewers": [{"username": "frank"}],
            "assignees": [{"username": "erin"}],
            "labels": ["docs"],
            "web_url": "https://gitlab.com/o/r/-/merge_requests/7"
        }]"#;
        let details = parse_pull_request_details(json, Forge::GitLab).expect("parse");
        assert_eq!(details.len(), 1);
        let pr = &details[0];
        assert_eq!(pr.number, 7);
        assert_eq!(pr.author, "erin");
        assert!(pr.draft);
        assert_eq!(pr.conflicting, Some(false));
        assert_eq!(pr.comment_count, 3);
        assert_eq!(
            pr.reviewers,
            vec![PullRequestReviewer {
                login: "frank".to_string(),
                state: "Requested".to_string(),
            }]
        );
        assert_eq!(pr.labels, vec!["docs".to_string()]);
        // GitLab's merge-request list endpoint carries no diff or comment
        // bodies.
        assert!(pr.files.is_empty());
        assert!(pr.comments.is_empty());
    }

    #[test]
    fn parses_github_issue_details() {
        let json = br#"[{
            "number": 17,
            "title": "Crash on startup",
            "author": {"login": "alice"},
            "createdAt": "2026-06-01T12:30:45Z",
            "updatedAt": "2026-06-02T08:00:00Z",
            "milestone": {"title": "1.0"},
            "comments": [
                {"author": {"login": "dave"}, "body": "Reproduced.", "createdAt": "2026-06-02T09:15:00Z"},
                {"author": {"login": "alice"}, "body": "hi", "createdAt": "2026-06-01T13:00:00Z"}
            ],
            "assignees": [{"login": "bob"}],
            "labels": [{"name": "bug"}, {"name": "urgent"}],
            "body": "It crashes.\n\n## Steps\n\n1. Start it\n",
            "url": "https://github.com/o/r/issues/17"
        }, {
            "number": 18,
            "title": "No milestone, no body",
            "author": {"login": "erin"},
            "createdAt": "2026-06-03T00:00:00Z",
            "updatedAt": "2026-06-03T00:00:00Z",
            "milestone": null,
            "comments": [],
            "assignees": [],
            "labels": [],
            "body": "",
            "url": "https://github.com/o/r/issues/18"
        }]"#;
        let issues = parse_issue_details(json, Forge::GitHub).expect("parse");
        assert_eq!(issues.len(), 2);
        let issue = &issues[0];
        assert_eq!(issue.number, 17);
        assert_eq!(issue.title, "Crash on startup");
        assert_eq!(issue.author, "alice");
        assert_eq!(issue.created_at, "2026-06-01 12:30:45");
        assert_eq!(issue.updated_at, "2026-06-02 08:00:00");
        assert_eq!(issue.milestone, "1.0");
        assert_eq!(issue.comment_count, 2);
        // Comments are fetched in a follow-up call, not from the list.
        assert!(issue.comments.is_empty());
        assert_eq!(issue.assignees, vec!["bob".to_string()]);
        assert_eq!(issue.labels, vec!["bug".to_string(), "urgent".to_string()]);
        assert_eq!(issue.body, "It crashes.\n\n## Steps\n\n1. Start it");
        assert_eq!(issue.url, "https://github.com/o/r/issues/17");

        let bare = &issues[1];
        assert_eq!(bare.number, 18);
        assert_eq!(bare.milestone, "");
        assert_eq!(bare.comment_count, 0);
        assert!(bare.comments.is_empty());
        assert!(bare.assignees.is_empty());
        assert!(bare.labels.is_empty());
        assert_eq!(bare.body, "");
    }

    #[test]
    fn parses_gitlab_pull_request_details_across_pages() {
        // `glab api --paginate` prints one JSON array per page, back to
        // back; both pages' merge requests must be collected.
        let json = br#"[{"iid": 7, "title": "First page"}]
[{"iid": 8, "title": "Second page"}]"#;
        let details = parse_pull_request_details(json, Forge::GitLab).expect("parse");
        let numbers: Vec<u64> = details.iter().map(|pr| pr.number).collect();
        assert_eq!(numbers, vec![7, 8]);
    }

    #[test]
    fn parses_gitlab_issue_details_across_pages() {
        // `glab api --paginate` prints one JSON array per page, back to
        // back; both pages' issues must be collected.
        let json = br#"[{
            "iid": 7,
            "title": "Tidy docs",
            "author": {"username": "erin"},
            "created_at": "2026-06-01T12:30:45.000Z",
            "updated_at": "2026-06-02T08:00:00.000Z",
            "milestone": {"title": "Sprint 3"},
            "user_notes_count": 3,
            "assignees": [{"username": "frank"}],
            "labels": ["docs"],
            "description": "Fix the typos.",
            "web_url": "https://gitlab.com/o/r/-/issues/7"
        }]
[{
            "iid": 8,
            "title": "Second page",
            "author": {"username": "gina"},
            "created_at": "2026-06-04T00:00:00.000Z",
            "updated_at": "2026-06-04T00:00:00.000Z",
            "milestone": null,
            "user_notes_count": 0,
            "assignees": [],
            "labels": [],
            "description": null,
            "web_url": "https://gitlab.com/o/r/-/issues/8"
        }]"#;
        let issues = parse_issue_details(json, Forge::GitLab).expect("parse");
        assert_eq!(issues.len(), 2);
        let issue = &issues[0];
        assert_eq!(issue.number, 7);
        assert_eq!(issue.author, "erin");
        assert_eq!(issue.milestone, "Sprint 3");
        assert_eq!(issue.comment_count, 3);
        assert_eq!(issue.assignees, vec!["frank".to_string()]);
        assert_eq!(issue.labels, vec!["docs".to_string()]);
        assert_eq!(issue.body, "Fix the typos.");
        // GitLab's issue list endpoint carries no note bodies.
        assert!(issue.comments.is_empty());
        assert_eq!(issue.url, "https://gitlab.com/o/r/-/issues/7");
        assert_eq!(issues[1].number, 8);
        assert_eq!(issues[1].milestone, "");
        assert_eq!(issues[1].body, "");
    }

    #[test]
    fn empty_issue_details_is_empty() {
        assert!(
            parse_issue_details(b"", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(
            parse_issue_details(b"[]\n", Forge::GitLab)
                .expect("parse")
                .is_empty()
        );
        // An entry without a number is skipped rather than failing the parse.
        assert!(
            parse_issue_details(br#"[{"title": "no number"}]"#, Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(parse_issue_details(b"not json", Forge::GitHub).is_err());
    }

    #[test]
    fn empty_pull_request_details_is_empty() {
        assert!(
            parse_pull_request_details(b"", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
        assert!(
            parse_pull_request_details(b"[]\n", Forge::GitHub)
                .expect("parse")
                .is_empty()
        );
    }

    #[test]
    fn format_comment_date_handles_non_ascii_without_panicking() {
        assert_eq!(
            format_comment_date("2026-06-01T12:30:45Z"),
            "2026-06-01 12:30:45"
        );
        // Non-ASCII input with 'T' at byte 10 and a multi-byte char crossing byte 19
        // must be returned unchanged instead of panicking on UTF-8 byte slicing.
        let non_ascii = "2026-06-01T12:30:4é";
        assert_eq!(format_comment_date(non_ascii), non_ascii);
    }
}
