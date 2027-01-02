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

use super::*;
use std::borrow::Cow;

/// Parse the argument string of `/auto_review` into `(target, immediate,
/// deep)`: the `immediate` keyword (case-insensitive) requests an at-once
/// start, the `all` keyword (case-insensitive) requests a review of every
/// project file, the `deep` keyword (case-insensitive) requests every file
/// start in Deep mode, and otherwise the first remaining token, if any, is
/// the target — a single file, or a glob pattern (one containing `*`, `?`,
/// `[`, or `{`, see `is_auto_review_pattern`) selecting every file it
/// matches. So `immediate`, `all`, `deep`, `src/main.rs`, `src/main/java/**`,
/// `src/main.rs immediate`, `src/**/*.java immediate`, and `deep all
/// immediate` are all accepted, in any order; `all` wins over a file or
/// pattern argument if both are somehow given. `--base <ref>`, `--json <file>`
/// and `--comment <number>` are returned as the options.
pub(crate) fn parse_auto_review_args(
    args: &str,
) -> (AutoReviewTarget<'_>, bool, bool, AutoReviewOptions<'_>) {
    let mut options = AutoReviewOptions::default();
    let mut file = None;
    let mut immediate = false;
    let mut all = false;
    let mut deep = false;
    let mut tokens = args.split_whitespace().peekable();
    while let Some(token) = tokens.next() {
        if token.starts_with("--") {
            let (name, value) = match token.split_once('=') {
                Some((name, value)) => (name, Some(value)),
                None => (token, tokens.next_if(|next| !next.starts_with("--"))),
            };
            if let Err(error) = options.set(name, value) {
                options.error.get_or_insert(error);
            }
        } else if token.eq_ignore_ascii_case(AUTO_REVIEW_IMMEDIATE) {
            immediate = true;
        } else if token.eq_ignore_ascii_case(AUTO_REVIEW_ALL) {
            all = true;
        } else if token.eq_ignore_ascii_case(AUTO_REVIEW_DEEP) {
            deep = true;
        } else if file.is_none() {
            file = Some(token);
        }
    }
    let target = if all {
        AutoReviewTarget::All
    } else if let Some(file) = file {
        if is_auto_review_pattern(file) {
            AutoReviewTarget::Pattern(Cow::Borrowed(file))
        } else {
            AutoReviewTarget::File(Cow::Borrowed(file))
        }
    } else {
        AutoReviewTarget::Branch
    };
    if options.base.is_some() && matches!(target, AutoReviewTarget::All) {
        options
            .error
            .get_or_insert("--base does not apply to `all`, which reviews whole files".into());
    }
    (target, immediate, deep, options)
}

impl<'a> AutoReviewOptions<'a> {
    fn set(&mut self, name: &str, value: Option<&'a str>) -> Result<(), String> {
        if !matches!(name, "--base" | "--json" | "--comment") {
            return Err(format!("unknown /auto_review option '{name}'"));
        }
        let value = value
            .filter(|value| !value.is_empty() && !value.starts_with("--"))
            .ok_or_else(|| format!("{name} needs a value"))?;
        match name {
            "--base" => self.base = Some(value),
            "--json" => self.json = Some(value),
            _ => {
                let number = value.parse().ok().filter(|number| *number > 0);
                self.comment = Some(number.ok_or_else(|| {
                    format!("--comment needs a pull request number, not '{value}'")
                })?);
            }
        }
        Ok(())
    }
}

pub fn parse_slash_command(input: &str) -> Option<LocalCommand<'_>> {
    match input {
        "/help" => Some(LocalCommand::Help),
        "/disconnect" => Some(LocalCommand::Disconnect),
        "/reload" => Some(LocalCommand::Reload),
        "/restart" => Some(LocalCommand::Restart),
        "/model" => Some(LocalCommand::ModelInfo),
        "/server" => Some(LocalCommand::ServerInfo),
        "/theme" => Some(LocalCommand::SetTheme("")),
        "/license" => Some(LocalCommand::License("")),
        "/information" => Some(LocalCommand::Information),

        "/verbosity" => Some(LocalCommand::SetVerbosity("")),
        "/tools" => Some(LocalCommand::Tools),
        "/mcp" => Some(LocalCommand::Mcp(McpSubcommand::Status)),
        "/session" => Some(LocalCommand::Session(None)),
        "/workspace" => Some(LocalCommand::Workspace(None)),
        "/list_files" => Some(LocalCommand::ListFiles),
        "/open_file" => Some(LocalCommand::OpenFile("")),
        "/show_file" => Some(LocalCommand::ShowFile(Cow::Borrowed(""))),
        "/build" => Some(LocalCommand::Build(crate::build::BuildRequest::default())),
        "/test" => Some(LocalCommand::Test(crate::test_run::TestRequest::default())),
        "/shell" => Some(LocalCommand::Shell(None)),
        "/create_file" => Some(LocalCommand::CreateFile(None)),
        "/create_directory" => Some(LocalCommand::CreateDirectory(None)),
        "/move_directory" => Some(LocalCommand::MoveDirectory(None)),
        "/delete_directory" => Some(LocalCommand::DeleteDirectory(None)),
        "/amend" => Some(LocalCommand::Amend(None)),
        "/branch" => Some(LocalCommand::Branch(BranchSubcommand::List)),
        "/cherry_pick" => Some(LocalCommand::CherryPick(None)),
        "/revert" => Some(LocalCommand::Revert(None)),
        "/commit" => Some(LocalCommand::Commit(None)),
        "/restore" => Some(LocalCommand::Restore(None)),
        "/diff" => Some(LocalCommand::Diff(None)),
        "/grep" => Some(LocalCommand::Grep(None)),
        "/infill" => Some(LocalCommand::Infill(None)),
        "/search" => Some(LocalCommand::Search(None)),
        "/init_repo" => Some(LocalCommand::InitRepo),
        "/log" => Some(LocalCommand::Log(None)),
        "/show" => Some(LocalCommand::Show(None)),
        "/fetch" => Some(LocalCommand::Fetch(None)),
        "/add_repository" => Some(LocalCommand::AddRepository(None)),
        "/merge" => Some(LocalCommand::Merge(None)),
        "/move_file" => Some(LocalCommand::MoveFile(None)),
        "/convert" => Some(LocalCommand::Convert(None)),
        "/pull" => Some(LocalCommand::Pull(None)),
        "/comment" => Some(LocalCommand::Comment(None)),
        "/close" => Some(LocalCommand::Close(None)),
        "/issue" => Some(LocalCommand::Issue(None)),
        "/get_comments" => Some(LocalCommand::GetComments(None)),
        "/prune" => Some(LocalCommand::Prune(None)),
        "/pull_request" => Some(LocalCommand::CreatePullRequest),
        "/review" => Some(LocalCommand::Review),
        "/auto_review" => Some(LocalCommand::AutoReview(
            AutoReviewTarget::Branch,
            false,
            false,
            AutoReviewOptions::default(),
        )),
        "/create_patch" => Some(LocalCommand::CreatePatch),
        "/duplicates" => Some(LocalCommand::Duplicates(None)),
        "/export" => Some(LocalCommand::Export(ExportTarget::Console)),
        "/push" => Some(LocalCommand::Push(false)),
        "/rebase" => Some(LocalCommand::Rebase(None)),
        "/delete_file" => Some(LocalCommand::DeleteFile(None)),
        "/squash" => Some(LocalCommand::Squash),
        "/stash" => Some(LocalCommand::Stash(StashSubcommand::Push)),
        "/bisect" => Some(LocalCommand::Bisect(BisectSubcommand::Status)),
        "/status" => Some(LocalCommand::Status),
        "/create_workspace" => Some(LocalCommand::CreateWorkspace(Cow::Borrowed(""))),
        "/delete_workspace" => Some(LocalCommand::DeleteWorkspace),
        "/manual" => Some(LocalCommand::Manual),
        "/usage" => Some(LocalCommand::Usage),
        "/statistics" => Some(LocalCommand::Statistics(false)),
        "/schedule" => Some(LocalCommand::Schedule),
        "/clear" => Some(LocalCommand::Clear),
        "/compact" => Some(LocalCommand::Compact),
        "/permissions" => Some(LocalCommand::Permissions(PermissionsSubcommand::List)),
        "/undo" => Some(LocalCommand::Undo { force: false }),
        "/undo force" => Some(LocalCommand::Undo { force: true }),
        "/rewind" => Some(LocalCommand::Rewind(RewindSubcommand::List)),
        "/copy" => Some(LocalCommand::Copy(CopyTarget::LastResponse)),
        "/quit" => Some(LocalCommand::Quit),
        "/pending" => Some(LocalCommand::PendingList),
        "/skills" => Some(LocalCommand::Skills),
        "/knowledge" => Some(LocalCommand::Knowledge(orangu::knowledge::Report::Bundles)),
        "/agents" => Some(LocalCommand::Agents(None)),
        "/tasks" => Some(LocalCommand::Tasks(TasksSubcommand::List)),
        "/fork" => Some(LocalCommand::Fork(None)),
        "/plan" => Some(LocalCommand::Plan),
        "/developer" => Some(LocalCommand::Mode(crate::mode::PromptMode::Developer)),
        "/committer" => Some(LocalCommand::Mode(crate::mode::PromptMode::Committer)),
        "/graph" => Some(LocalCommand::Graph),
        _ => {
            if let Some(args) = input.strip_prefix("/graph ") {
                let words = match shell_words(args) {
                    Ok(words) => words,
                    Err(_) => return None,
                };
                return match words.first().map(String::as_str) {
                    Some("diff") if words.len() == 1 => Some(LocalCommand::GraphDiff),
                    Some("explain") if words.len() == 2 => {
                        Some(LocalCommand::GraphExplain(Cow::Owned(words[1].clone())))
                    }
                    Some("path") if (words.len() == 3 || words.len() == 4) => {
                        let undirected = words.get(3).is_some_and(|arg| arg == "--undirected");
                        if words.len() == 4 && !undirected {
                            None
                        } else {
                            Some(LocalCommand::GraphPath(
                                Cow::Owned(words[1].clone()),
                                Cow::Owned(words[2].clone()),
                                undirected,
                            ))
                        }
                    }
                    _ => None,
                };
            }
            if let Some(args) = input.strip_prefix("/rewind ") {
                let mut words = args.split_whitespace();
                return Some(LocalCommand::Rewind(
                    match (
                        words.next().map(str::parse::<u64>),
                        words.next(),
                        words.next(),
                    ) {
                        (None, ..) => RewindSubcommand::List,
                        (Some(Ok(turn)), None, _) => RewindSubcommand::To { turn, force: false },
                        (Some(Ok(turn)), Some("force"), None) => {
                            RewindSubcommand::To { turn, force: true }
                        }
                        _ => RewindSubcommand::Usage,
                    },
                ));
            }
            if let Some(args) = input.strip_prefix("/permissions ") {
                // The name may be a command, words and all.
                let args = args.trim();
                let (verb, name) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
                return Some(LocalCommand::Permissions(match (verb, name.trim()) {
                    ("", _) => PermissionsSubcommand::List,
                    ("clear", "") => PermissionsSubcommand::Clear,
                    ("revoke", name) if !name.is_empty() => {
                        PermissionsSubcommand::Revoke(Cow::Borrowed(name))
                    }
                    _ => PermissionsSubcommand::Usage,
                }));
            }
            if let Some(args) = input.strip_prefix("/mcp ") {
                let args = args.trim();
                if args.eq_ignore_ascii_case("refresh") {
                    return Some(LocalCommand::Mcp(McpSubcommand::Refresh));
                }
                let server = |rest: &str| {
                    let words = shell_words(rest).ok()?;
                    let (name, target) = words.split_first()?;
                    let transport = orangu::config::McpTransport::from_words(target).ok()?;
                    Some((Cow::Owned(name.clone()), transport))
                };
                if let Some(rest) = args.strip_prefix("add ") {
                    return Some(LocalCommand::Mcp(match server(rest) {
                        Some((name, transport)) => McpSubcommand::Add { name, transport },
                        None => McpSubcommand::Usage,
                    }));
                }
                if let Some(rest) = args.strip_prefix("modify ") {
                    return Some(LocalCommand::Mcp(match server(rest) {
                        Some((name, transport)) => McpSubcommand::Modify { name, transport },
                        None => McpSubcommand::Usage,
                    }));
                }
                return Some(LocalCommand::Mcp(McpSubcommand::Usage));
            }
            if let Some(args) = input.strip_prefix("/session ") {
                let uuid = args.trim();
                return Some(LocalCommand::Session(if uuid.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(uuid))
                }));
            }
            if let Some(args) = input.strip_prefix("/workspace ") {
                let arg = args.trim();
                return Some(LocalCommand::Workspace(if arg.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(arg))
                }));
            }
            if let Some(args) = input.strip_prefix("/diff ") {
                let branch = args.trim();
                return Some(LocalCommand::Diff(if branch.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(branch))
                }));
            }
            if let Some(args) = input.strip_prefix("/grep ") {
                let pattern = args.trim();
                return Some(LocalCommand::Grep(if pattern.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(pattern))
                }));
            }
            if let Some(args) = input.strip_prefix("/infill ") {
                let location = args.trim();
                return Some(LocalCommand::Infill(if location.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(location))
                }));
            }
            if let Some(args) = input.strip_prefix("/search ") {
                let query = args.trim();
                return Some(LocalCommand::Search(if query.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(query))
                }));
            }
            if let Some(name) = input.strip_prefix("/model ") {
                return Some(LocalCommand::SetModelId(name.trim()));
            }
            if let Some(name) = input.strip_prefix("/server ") {
                return Some(LocalCommand::SetServer(name.trim()));
            }
            if let Some(name) = input.strip_prefix("/theme ") {
                return Some(LocalCommand::SetTheme(name.trim()));
            }
            if let Some(args) = input.strip_prefix("/license ") {
                return Some(LocalCommand::License(args.trim()));
            }

            if let Some(level) = input.strip_prefix("/verbosity ") {
                return Some(LocalCommand::SetVerbosity(level.trim()));
            }
            if let Some(args) = input.strip_prefix("/show_file ") {
                return Some(LocalCommand::ShowFile(Cow::Borrowed(args.trim())));
            }
            if let Some(args) = input.strip_prefix("/auto_review ") {
                let (target, immediate, deep, options) = parse_auto_review_args(args.trim());
                return Some(LocalCommand::AutoReview(target, immediate, deep, options));
            }
            if let Some(args) = input.strip_prefix("/copy ") {
                return parse_copy_target(args).map(LocalCommand::Copy);
            }
            if let Some(args) = input.strip_prefix("/export ") {
                return parse_export_target(args.trim()).map(LocalCommand::Export);
            }
            if let Some(args) = input.strip_prefix("/statistics ") {
                return match args.trim().to_ascii_lowercase().as_str() {
                    "total" => Some(LocalCommand::Statistics(true)),
                    _ => None,
                };
            }
            if let Some(args) = input.strip_prefix("/build ") {
                return crate::build::BuildRequest::parse(args).map(LocalCommand::Build);
            }
            if let Some(args) = input.strip_prefix("/test ") {
                return crate::test_run::TestRequest::parse(args).map(LocalCommand::Test);
            }
            if let Some(args) = input.strip_prefix("/create_patch ") {
                return matches!(args.trim(), "tests" | "test")
                    .then_some(LocalCommand::CreatePatchTests);
            }
            if let Some(args) = input.strip_prefix("/shell ") {
                let command = args.trim();
                return Some(LocalCommand::Shell(if command.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(command))
                }));
            }
            if let Some(args) = input.strip_prefix("/duplicates ") {
                return Some(LocalCommand::Duplicates(parse_similarity_threshold(
                    args.trim(),
                )));
            }
            if let Some(args) = input.strip_prefix("/log ") {
                return Some(LocalCommand::Log(args.trim().parse::<u64>().ok()));
            }
            if let Some(args) = input.strip_prefix("/show ") {
                let commit = args.trim();
                return Some(LocalCommand::Show(if commit.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(commit))
                }));
            }
            if let Some(args) = input.strip_prefix("/fetch ") {
                let remote = args.trim();
                return Some(LocalCommand::Fetch(if remote.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(remote))
                }));
            }
            if let Some(args) = input.strip_prefix("/add_repository ") {
                return Some(LocalCommand::AddRepository(parse_add_repository_args(args)));
            }
            if let Some(args) = input.strip_prefix("/pull ") {
                return Some(LocalCommand::Pull(args.trim().parse::<u64>().ok()));
            }
            if let Some(args) = input.strip_prefix("/comment ") {
                return Some(parse_comment_command(args));
            }
            if let Some(args) = input.strip_prefix("/close ") {
                return Some(LocalCommand::Close(parse_close_args(args.trim())));
            }
            if let Some(args) = input.strip_prefix("/issue ") {
                let trimmed = args.trim_start();
                // `/issue create [--title <title>] ...` opens a new issue;
                // everything else is the
                // `<reviewer|assignee|label> <number> <value>` form.
                if trimmed.eq_ignore_ascii_case("create")
                    || strip_ascii_prefix(trimmed, "create ")
                        .or_else(|| strip_ascii_prefix(trimmed, "create\t"))
                        .is_some()
                {
                    let rest = if trimmed.len() == "create".len() {
                        ""
                    } else {
                        trimmed["create".len()..].trim_start_matches([' ', '\t'])
                    };
                    return Some(LocalCommand::IssueCreate(parse_issue_create_args(rest)));
                }
                return Some(LocalCommand::Issue(parse_issue_args(args)));
            }
            if let Some(args) = input.strip_prefix("/get_comments ") {
                return Some(LocalCommand::GetComments(parse_get_comments_args(
                    args.trim(),
                )));
            }
            if let Some(args) = input.strip_prefix("/prune ") {
                return Some(LocalCommand::Prune(parse_prune_args(args.trim())));
            }
            if let Some(args) = input.strip_prefix("/merge ") {
                if is_abort_argument(args) {
                    return Some(LocalCommand::Abort(GitOperation::Merge));
                }
                let branch = args.trim();
                return Some(LocalCommand::Merge(if branch.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(branch))
                }));
            }
            if let Some(args) = input.strip_prefix("/rebase ") {
                if is_abort_argument(args) {
                    return Some(LocalCommand::Abort(GitOperation::Rebase));
                }
                let target = args.trim();
                return Some(LocalCommand::Rebase(if target.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(target))
                }));
            }
            if let Some(args) = input.strip_prefix("/checkout ") {
                let target = args.trim();
                if !target.is_empty() {
                    return Some(LocalCommand::Branch(BranchSubcommand::Switch(
                        Cow::Borrowed(target),
                    )));
                }
            }
            if let Some(args) = input.strip_prefix("/create_file ") {
                return Some(LocalCommand::CreateFile(parse_create_file_args(args)));
            }
            if let Some(args) = input.strip_prefix("/delete_file ") {
                let path = args.trim();
                return Some(LocalCommand::DeleteFile(if path.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(path))
                }));
            }
            if let Some(args) = input.strip_prefix("/create_directory ") {
                return Some(LocalCommand::CreateDirectory(parse_path_with_mode(args)));
            }
            if let Some(args) = input.strip_prefix("/delete_directory ") {
                let path = args.trim();
                return Some(LocalCommand::DeleteDirectory(if path.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(path))
                }));
            }
            if let Some(args) = input.strip_prefix("/move_directory ") {
                let args = args.trim();
                return Some(match shell_words(args) {
                    Ok(words) if words.len() >= 2 => LocalCommand::MoveDirectory(Some((
                        Cow::Owned(words[0].clone()),
                        Cow::Owned(words[1].clone()),
                    ))),
                    _ => LocalCommand::MoveDirectory(None),
                });
            }
            if let Some(task) = input.strip_prefix("/fork ") {
                let task = task.trim();
                return Some(LocalCommand::Fork(
                    (!task.is_empty()).then_some(Cow::Borrowed(task)),
                ));
            }
            if let Some(args) = input.strip_prefix("/tasks ") {
                let words: Vec<&str> = args.split_whitespace().collect();
                return Some(LocalCommand::Tasks(match words.as_slice() {
                    [] => TasksSubcommand::List,
                    ["stop", id] => TasksSubcommand::Stop(Cow::Borrowed(id)),
                    [id] => TasksSubcommand::Show(Cow::Borrowed(id)),
                    _ => TasksSubcommand::List,
                }));
            }
            if let Some(view) = input.strip_prefix("/knowledge ") {
                return orangu::knowledge::Report::parse(view.trim()).map(LocalCommand::Knowledge);
            }
            if let Some(query) = input.strip_prefix("/agents ") {
                let query = query.trim();
                return Some(LocalCommand::Agents(
                    (!query.is_empty()).then_some(Cow::Borrowed(query)),
                ));
            }
            if let Some(args) = input.strip_prefix("/convert ") {
                let args = args.trim();
                return Some(match shell_words(args) {
                    Ok(words) if words.len() == 2 => LocalCommand::Convert(Some((
                        Cow::Owned(words[0].clone()),
                        Cow::Owned(words[1].clone()),
                    ))),
                    _ => LocalCommand::Convert(None),
                });
            }
            if let Some(args) = input.strip_prefix("/move_file ") {
                let args = args.trim();
                return Some(match shell_words(args) {
                    Ok(words) if words.len() >= 2 => LocalCommand::MoveFile(Some((
                        Cow::Owned(words[0].clone()),
                        Cow::Owned(words[1].clone()),
                    ))),
                    _ => LocalCommand::MoveFile(None),
                });
            }
            if let Some(args) = input.strip_prefix("/cherry_pick ") {
                if is_abort_argument(args) {
                    return Some(LocalCommand::Abort(GitOperation::CherryPick));
                }
                let commit = args.trim();
                return Some(LocalCommand::CherryPick(if commit.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(commit))
                }));
            }
            if let Some(args) = input.strip_prefix("/revert ") {
                if is_abort_argument(args) {
                    return Some(LocalCommand::Abort(GitOperation::Revert));
                }
                let commit = args.trim();
                return Some(LocalCommand::Revert(if commit.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(commit))
                }));
            }
            if let Some(args) = input.strip_prefix("/commit ") {
                let message = strip_matching_quotes(args.trim());
                return Some(LocalCommand::Commit(if message.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(message))
                }));
            }
            if let Some(args) = input.strip_prefix("/amend ") {
                let message = strip_matching_quotes(args.trim());
                return Some(LocalCommand::Amend(if message.is_empty() {
                    None
                } else {
                    Some(Cow::Borrowed(message))
                }));
            }
            if let Some(flag) = input.strip_prefix("/push ") {
                let flag = flag.trim();
                if flag == "--force" || flag == "-f" || flag.eq_ignore_ascii_case("force") {
                    return Some(LocalCommand::Push(true));
                }
            }
            if let Some(sub) = input.strip_prefix("/branch ") {
                let sub = sub.trim();
                return Some(LocalCommand::Branch(match sub {
                    "-a" | "--all" => BranchSubcommand::ListAll,
                    _ if sub.starts_with("-b ") => {
                        let name = sub[3..].trim();
                        if name.is_empty() {
                            BranchSubcommand::List
                        } else {
                            BranchSubcommand::Create(Cow::Borrowed(name))
                        }
                    }
                    _ if sub.starts_with("-m ") => {
                        let name = sub[3..].trim();
                        if name.is_empty() {
                            BranchSubcommand::List
                        } else {
                            BranchSubcommand::Rename(Cow::Borrowed(name))
                        }
                    }
                    _ if sub.starts_with("-d ") => {
                        let name = sub[3..].trim();
                        if name.is_empty() {
                            BranchSubcommand::List
                        } else {
                            BranchSubcommand::Delete(Cow::Borrowed(name))
                        }
                    }
                    _ if !sub.is_empty() => BranchSubcommand::Switch(Cow::Borrowed(sub)),
                    _ => BranchSubcommand::List,
                }));
            }
            if let Some(path) = input.strip_prefix("/restore ") {
                let path = path.trim();
                let staged = path.starts_with("--staged ") || path.starts_with("-S ");
                let file = if staged {
                    path.split_once(' ').map(|x| x.1).unwrap_or("").trim()
                } else {
                    path
                };
                return Some(LocalCommand::Restore(if file.is_empty() {
                    None
                } else {
                    Some(Cow::Owned(format!(
                        "{}{}",
                        if staged { "--staged " } else { "" },
                        file
                    )))
                }));
            }
            if let Some(sub) = input.strip_prefix("/stash ") {
                return Some(LocalCommand::Stash(match sub.trim() {
                    "pop" => StashSubcommand::Pop,
                    "list" => StashSubcommand::List,
                    "drop" => StashSubcommand::Drop,
                    _ => StashSubcommand::Push,
                }));
            }
            if let Some(sub) = input.strip_prefix("/bisect ") {
                return Some(LocalCommand::Bisect(parse_bisect_subcommand(sub)));
            }
            if let Some(dir) = input.strip_prefix("/create_workspace ") {
                return Some(LocalCommand::CreateWorkspace(Cow::Borrowed(dir.trim())));
            }
            if input.strip_prefix("/delete_workspace ").is_some() {
                return Some(LocalCommand::DeleteWorkspace);
            }
            if let Some(args) = input.strip_prefix("/delete ") {
                let branch = args.trim();
                if !branch.is_empty() {
                    return Some(LocalCommand::Branch(BranchSubcommand::Delete(
                        Cow::Borrowed(branch),
                    )));
                }
            }
            if let Some(args) = input.strip_prefix("/open_file ")
                && args.trim().is_empty()
            {
                return Some(LocalCommand::OpenFile(""));
            }
            if let Some(args) = input.strip_prefix("/pending ") {
                let args = args.trim();
                return Some(if args.eq_ignore_ascii_case("list") || args.is_empty() {
                    LocalCommand::PendingList
                } else if let Some(rest) = strip_ascii_prefix(args, "delete") {
                    LocalCommand::PendingDelete(rest.trim().parse::<usize>().ok())
                } else {
                    LocalCommand::PendingList
                });
            }
            parse_open_file_target(input, "/open_file ", false).map(LocalCommand::OpenFile)
        }
    }
}

/// `<user> [<branch>]` — what `/add_repository` and its natural-language form
/// (`add repository <user> [<branch>]`) take. `None` for no user, or for more
/// than the two words the command has a meaning for.
pub(crate) fn parse_add_repository_args(
    args: &str,
) -> Option<(Cow<'_, str>, Option<Cow<'_, str>>)> {
    let mut words = args.split_whitespace();
    let user = words.next()?;
    let branch = words.next();
    if words.next().is_some() {
        return None;
    }
    Some((Cow::Borrowed(user), branch.map(Cow::Borrowed)))
}

/// Parse the text after `/bisect ` into a [`BisectSubcommand`].
///
/// The first whitespace-delimited word selects the subcommand
/// (case-insensitively); any text after it is the optional commit/rev argument
/// for `start`, `good`, `bad`, and `skip`. Matching the whole word — rather than
/// a bare prefix — keeps inputs like `started` from being read as `start`. An
/// empty or unrecognised verb maps to [`BisectSubcommand::Status`], mirroring a
/// bare `/bisect`.
pub(super) fn parse_bisect_subcommand(sub: &str) -> BisectSubcommand<'_> {
    let sub = sub.trim();
    let (verb, rest) = match sub.split_once(char::is_whitespace) {
        Some((verb, rest)) => (verb, rest.trim()),
        None => (sub, ""),
    };
    let arg = if rest.is_empty() {
        None
    } else {
        Some(Cow::Borrowed(rest))
    };
    match verb.to_ascii_lowercase().as_str() {
        "start" => BisectSubcommand::Start(arg),
        "good" => BisectSubcommand::Good(arg),
        "bad" => BisectSubcommand::Bad(arg),
        "skip" => BisectSubcommand::Skip(arg),
        "reset" => BisectSubcommand::Reset,
        "log" => BisectSubcommand::Log,
        _ => BisectSubcommand::Status,
    }
}

/// `<path> [with <mode>]` — the shape both `/create_file` and
/// `/create_directory` take, and what the natural-language forms ("create
/// myfile.txt with 0644") parse down to. The mode is kept as typed; it is
/// `orangu::files` that validates it, so one octal parser covers every
/// surface.
pub(crate) fn parse_path_with_mode(args: &str) -> Option<(Cow<'_, str>, Option<Cow<'_, str>>)> {
    let parsed = parse_create_file_args(args)?;
    Some((parsed.path, parsed.mode))
}

/// `<path> [with <mode>] [containing <text>]` — what `/create_file` and its
/// natural-language forms ("create myfile.txt with 0644 containing hello")
/// take. `containing` is everything to the end of the line, so content needs
/// no quoting; the mode is kept as typed, since it is `orangu::files` that
/// validates it, one octal parser for every surface.
pub(crate) fn parse_create_file_args(args: &str) -> Option<CreateFileArgs<'_>> {
    let args = args.trim();
    if args.is_empty() {
        return None;
    }
    let (head, content) = match args.split_once(" containing ") {
        Some((head, content)) => (head.trim(), Some(content)),
        None => (args, None),
    };
    let (path, mode) = match head.split_once(" with ") {
        Some((path, mode)) => (path.trim(), Some(mode.trim())),
        None => (head, None),
    };
    if path.is_empty() {
        return None;
    }
    Some(CreateFileArgs {
        path: Cow::Borrowed(path),
        mode: mode.filter(|mode| !mode.is_empty()).map(Cow::Borrowed),
        content: content
            .map(str::trim_end)
            .filter(|content| !content.is_empty())
            .map(Cow::Borrowed),
    })
}

/// Whether the argument to `/rebase`, `/merge`, `/cherry_pick`, or `/revert` is the
/// `abort` subcommand (`--abort`, as Git spells it, is accepted too).
pub fn is_abort_argument(args: &str) -> bool {
    matches!(args.trim(), "abort" | "--abort")
}
