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

#[test]
fn leaves_regular_prompts_unhandled() {
    assert!(parse_local_command("help me understand this code").is_none());
    assert!(parse_local_command("show me the files in the workspace").is_none());
}

#[test]
fn parses_copy_as_a_local_command() {
    assert!(matches!(
        parse_local_command("/copy"),
        Some(LocalCommand::Copy(CopyTarget::LastResponse))
    ));
}

#[test]
fn parses_copy_all_and_copy_to_a_file() {
    assert_eq!(parse_copy_target("all"), Some(CopyTarget::Console));
    assert_eq!(parse_copy_target("ALL"), Some(CopyTarget::Console));
    assert_eq!(
        parse_copy_target("to out.txt"),
        Some(CopyTarget::File("out.txt".to_string()))
    );
    assert_eq!(
        parse_copy_target("to \"my log.txt\""),
        Some(CopyTarget::File("my log.txt".to_string()))
    );
    assert_eq!(parse_copy_target("to"), None);
    assert_eq!(parse_copy_target("to a b"), None);
    assert_eq!(parse_copy_target("sideways"), None);
    assert!(matches!(
        parse_local_command("/copy to session.log"),
        Some(LocalCommand::Copy(CopyTarget::File(file))) if file == "session.log"
    ));
}

#[test]
fn parses_graph_explain_and_path_commands() {
    match parse_local_command("/graph diff") {
        Some(LocalCommand::GraphDiff) => {}
        _ => panic!("expected graph diff command"),
    }
    match parse_local_command("/graph explain APIRouter") {
        Some(LocalCommand::GraphExplain(symbol)) => assert_eq!(symbol, "APIRouter"),
        _ => panic!("expected graph explain command"),
    }
    match parse_local_command("/graph path FastAPI ModelField --undirected") {
        Some(LocalCommand::GraphPath(source, target, true)) => {
            assert_eq!(source, "FastAPI");
            assert_eq!(target, "ModelField");
        }
        _ => panic!("expected undirected graph path command"),
    }
    assert!(parse_local_command("/graph path only-one").is_none());
}

#[test]
fn parses_the_prompt_modes() {
    use crate::mode::PromptMode;

    for input in ["/developer", "developer", "developer mode", "DEVELOPER"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::Mode(PromptMode::Developer))
            ),
            "{input:?} is not the developer mode"
        );
    }
    for input in ["/committer", "committer", "committer mode", "Committer"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::Mode(PromptMode::Committer))
            ),
            "{input:?} is not the committer mode"
        );
    }
    // The git commands they read like are untouched.
    assert!(matches!(
        parse_local_command("commit"),
        Some(LocalCommand::Commit(None))
    ));
    assert!(matches!(
        parse_local_command("delete feature/x"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
}

#[test]
fn parses_schedule_commands() {
    assert!(matches!(
        parse_local_command("/schedule"),
        Some(LocalCommand::Schedule)
    ));
    assert!(matches!(
        parse_local_command("schedule"),
        Some(LocalCommand::Schedule)
    ));
    // `show schedule` is the schedule listing, not a request to show a file
    // named "schedule" (which the `show <file>` natural form would otherwise
    // claim first).
    assert!(matches!(
        parse_local_command("show schedule"),
        Some(LocalCommand::Schedule)
    ));
}

#[test]
fn show_forms_resolve_to_their_commands_not_files() {
    // Like `show manual` and `show pending`, these must resolve before the
    // `show <file>` natural form claims them as file names.
    assert!(matches!(
        parse_local_command("show usage"),
        Some(LocalCommand::Usage)
    ));
    assert!(matches!(
        parse_local_command("show statistics"),
        Some(LocalCommand::Statistics(false))
    ));
    assert!(matches!(
        parse_local_command("show sessions"),
        Some(LocalCommand::Session(None))
    ));
    // A real file target still goes to show-file.
    assert!(matches!(
        parse_local_command("show README.md"),
        Some(LocalCommand::ShowFile(_))
    ));
}

#[test]
fn parses_prune_commands() {
    // The natural "older than" form maps the day count to `OlderThan`, matching
    // the `/prune --older-than <days>` slash flag — previously the bare number
    // was misread as a session UUID.
    assert!(matches!(
        parse_local_command("prune sessions older than 7"),
        Some(LocalCommand::Prune(Some(PruneTarget::OlderThan(7))))
    ));
    assert!(matches!(
        parse_local_command("/prune --older-than 7"),
        Some(LocalCommand::Prune(Some(PruneTarget::OlderThan(7))))
    ));
    // A non-numeric "older than" argument is not a prune command (left to be
    // handled as a prompt) rather than silently pruning a bogus UUID.
    assert!(parse_local_command("prune sessions older than soon").is_none());

    // The other forms still parse as before.
    match parse_local_command("prune session abc-123") {
        Some(LocalCommand::Prune(Some(PruneTarget::Uuid(uuid)))) => assert_eq!(uuid, "abc-123"),
        _ => panic!("expected uuid prune"),
    }
    match parse_local_command("prune sessions in ~/project") {
        Some(LocalCommand::Prune(Some(PruneTarget::Workspace(path)))) => {
            assert_eq!(path, "~/project")
        }
        _ => panic!("expected workspace prune"),
    }
    assert!(matches!(
        parse_local_command("prune all"),
        Some(LocalCommand::Prune(Some(PruneTarget::All)))
    ));
    assert!(matches!(
        parse_local_command("prune"),
        Some(LocalCommand::Prune(None))
    ));
}

#[test]
fn parses_build_commands() {
    use crate::build::BuildProfile;

    let build_of = |input: &str| match parse_local_command(input) {
        Some(LocalCommand::Build(request)) => Some(request),
        _ => None,
    };

    // Bare forms, slash and natural, default to release with no target.
    for input in ["/build", "build", "build project", "run build"] {
        let request = build_of(input).unwrap_or_else(|| panic!("no build for {input:?}"));
        assert_eq!(request.profile, BuildProfile::Release, "for {input:?}");
        assert_eq!(request.target, None, "for {input:?}");
    }

    // An explicit profile, slash or natural, in either order.
    for input in ["/build debug", "build debug", "debug build"] {
        let request = build_of(input).unwrap_or_else(|| panic!("no build for {input:?}"));
        assert_eq!(request.profile, BuildProfile::Debug, "for {input:?}");
    }
    for input in ["/build release", "build release", "release build"] {
        let request = build_of(input).unwrap_or_else(|| panic!("no build for {input:?}"));
        assert_eq!(request.profile, BuildProfile::Release, "for {input:?}");
    }

    // Case-insensitive, and surrounding whitespace on the slash argument is
    // trimmed.
    assert_eq!(
        build_of("/build DEBUG").unwrap().profile,
        BuildProfile::Debug
    );
    assert_eq!(
        build_of("/build  release  ").unwrap().profile,
        BuildProfile::Release
    );

    // A non-profile token is the build target — with or without a profile,
    // in either order.
    let request = build_of("/build docs").unwrap();
    assert_eq!(request.profile, BuildProfile::Release);
    assert_eq!(request.target.as_deref(), Some("docs"));
    let request = build_of("/build debug orangu-server").unwrap();
    assert_eq!(request.profile, BuildProfile::Debug);
    assert_eq!(request.target.as_deref(), Some("orangu-server"));
    let request = build_of("/build install release").unwrap();
    assert_eq!(request.profile, BuildProfile::Release);
    assert_eq!(request.target.as_deref(), Some("install"));

    // Two profiles or two targets are rejected rather than one silently
    // dropped.
    assert!(parse_local_command("/build debug release").is_none());
    assert!(parse_local_command("/build docs install").is_none());
}

#[test]
fn parses_shell_commands() {
    // A bare `/shell` has no command line, which is a usage error at dispatch
    // rather than an unrecognized command.
    assert!(matches!(
        parse_local_command("/shell"),
        Some(LocalCommand::Shell(None))
    ));
    assert!(matches!(
        parse_local_command("/shell   "),
        Some(LocalCommand::Shell(None))
    ));

    // The whole remainder is kept as one command line, including internal
    // whitespace and flags — only the outer whitespace is trimmed.
    match parse_local_command("/shell ls -la ./src") {
        Some(LocalCommand::Shell(Some(command))) => assert_eq!(command, "ls -la ./src"),
        _ => panic!("expected a shell command"),
    }
    match parse_local_command("  /shell   echo hi  ") {
        Some(LocalCommand::Shell(Some(command))) => assert_eq!(command, "echo hi"),
        _ => panic!("expected a shell command"),
    }
}

#[test]
fn parses_workspace_commands() {
    // Bare forms, slash and natural, list/report the active workspace.
    assert!(matches!(
        parse_local_command("/workspace"),
        Some(LocalCommand::Workspace(None))
    ));
    assert!(matches!(
        parse_local_command("workspace"),
        Some(LocalCommand::Workspace(None))
    ));
    assert!(matches!(
        parse_local_command("switch workspace"),
        Some(LocalCommand::Workspace(None))
    ));

    // Number form (the tab to switch to).
    match parse_local_command("/workspace 2") {
        Some(LocalCommand::Workspace(Some(arg))) => assert_eq!(arg.as_ref(), "2"),
        _ => panic!("expected /workspace 2 to parse with its argument"),
    }
    match parse_local_command("workspace 1") {
        Some(LocalCommand::Workspace(Some(arg))) => assert_eq!(arg.as_ref(), "1"),
        _ => panic!("expected natural `workspace 1` to parse with its argument"),
    }

    // Path form (a directory to open).
    match parse_local_command("/workspace ~/project") {
        Some(LocalCommand::Workspace(Some(arg))) => assert_eq!(arg.as_ref(), "~/project"),
        _ => panic!("expected /workspace <path> to parse with its argument"),
    }
    match parse_local_command("switch workspace ~/project") {
        Some(LocalCommand::Workspace(Some(arg))) => assert_eq!(arg.as_ref(), "~/project"),
        _ => panic!("expected natural `switch workspace <path>` to parse"),
    }
}

#[test]
fn parses_open_file_commands() {
    match parse_local_command("/open_file README.md") {
        Some(LocalCommand::OpenFile(path)) => assert_eq!(path, "README.md"),
        _ => panic!("expected open file slash command"),
    }
    match parse_local_command("Open README.md") {
        Some(LocalCommand::OpenFile(path)) => assert_eq!(path, "README.md"),
        _ => panic!("expected open file natural language command"),
    }
    match parse_local_command("open \"docs/user guide.md\"") {
        Some(LocalCommand::OpenFile(path)) => assert_eq!(path, "docs/user guide.md"),
        _ => panic!("expected quoted natural language open file command"),
    }
}

#[test]
fn parse_open_command_target_recognizes_the_review_open_forms() {
    // The `/review` and `/auto_review` input windows accept the same open/edit
    // forms the main prompt does, opening any project file in `$EDITOR`.
    assert_eq!(
        parse_open_command_target("/open_file src/main.rs"),
        Some("src/main.rs")
    );
    assert_eq!(
        parse_open_command_target("open src/main.rs"),
        Some("src/main.rs")
    );
    // `open file <x>` yields the path, not `file <x>`; quotes are stripped.
    assert_eq!(
        parse_open_command_target("open file README.md"),
        Some("README.md")
    );
    assert_eq!(
        parse_open_command_target("edit src/lib.rs"),
        Some("src/lib.rs")
    );
    assert_eq!(
        parse_open_command_target("open \"docs/user guide.md\""),
        Some("docs/user guide.md")
    );
    // Matching is case-insensitive on the verb.
    assert_eq!(
        parse_open_command_target("OPEN src/main.rs"),
        Some("src/main.rs")
    );

    // Anything that is not an open/edit form — a review request, a note, or a
    // bare verb with no path — is left for the LLM (returns `None`).
    assert_eq!(parse_open_command_target("focus on error handling"), None);
    assert_eq!(parse_open_command_target("# please add a test"), None);
    assert_eq!(parse_open_command_target("open"), None);
    assert_eq!(parse_open_command_target("open   "), None);
}

#[test]
fn parses_show_file_natural_language_commands() {
    match parse_local_command("show README.md") {
        Some(LocalCommand::ShowFile(path)) => assert_eq!(path.as_ref(), "README.md"),
        _ => panic!("expected natural language show file command"),
    }
    match parse_local_command("show file \"docs/user guide.md\"") {
        Some(LocalCommand::ShowFile(path)) => assert_eq!(path.as_ref(), "docs/user guide.md"),
        _ => panic!("expected quoted natural language show file command"),
    }
    match parse_local_command("show src/tui.rs with hash") {
        Some(LocalCommand::ShowFile(args)) => assert_eq!(args.as_ref(), "--hash src/tui.rs"),
        _ => panic!("expected natural language show file hash command"),
    }
    match parse_local_command("show src/tui.rs with author") {
        Some(LocalCommand::ShowFile(args)) => {
            assert_eq!(args.as_ref(), "--author src/tui.rs")
        }
        _ => panic!("expected natural language show file author command"),
    }
    match parse_local_command("show file \"docs/user guide.md\" with hash and author") {
        Some(LocalCommand::ShowFile(args)) => {
            assert_eq!(args.as_ref(), "--hash --author \"docs/user guide.md\"")
        }
        _ => panic!("expected natural language show file metadata command"),
    }
}

#[test]
fn parses_show_file_commands() {
    match parse_local_command("/show_file README.md") {
        Some(LocalCommand::ShowFile(args)) => assert_eq!(args.as_ref(), "README.md"),
        _ => panic!("expected show file slash command"),
    }

    let (path, options, rev) =
        super::super::render::parse_show_file_arguments("--hash --author \"docs/user guide.md\"")
            .expect("show file args");
    assert_eq!(path, "docs/user guide.md");
    assert!(options.show_hash);
    assert!(options.show_author);
    assert!(rev.is_none());
}

#[test]
fn parses_list_files_commands() {
    assert!(matches!(
        parse_local_command("/list_files"),
        Some(LocalCommand::ListFiles)
    ));
    assert!(matches!(
        parse_local_command("list files"),
        Some(LocalCommand::ListFiles)
    ));
    assert!(matches!(
        parse_local_command("show workspace files"),
        Some(LocalCommand::ListFiles)
    ));
}

#[test]
fn parses_information_command_and_aliases() {
    for input in [
        "/information",
        "information",
        "show information",
        "server information",
        "llm information",
    ] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Information)),
            "expected {input:?} to parse as Information"
        );
    }
}

#[test]
fn parses_manual_command_and_aliases() {
    for input in ["/manual", "manual", "show manual", "open manual"] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Manual)),
            "expected {input:?} to parse as Manual"
        );
    }
}

#[test]
fn parses_natural_language_command_aliases() {
    assert!(matches!(
        parse_local_command("show commands"),
        Some(LocalCommand::Help)
    ));
    assert!(matches!(
        parse_local_command("diff"),
        Some(LocalCommand::Diff(None))
    ));
    assert!(matches!(
        parse_local_command("list models"),
        Some(LocalCommand::ModelInfo)
    ));
    assert!(matches!(
        parse_local_command("show tools"),
        Some(LocalCommand::Tools)
    ));
    assert!(matches!(
        parse_local_command("disconnect"),
        Some(LocalCommand::Disconnect)
    ));
    assert!(matches!(
        parse_local_command("reset conversation"),
        Some(LocalCommand::Clear)
    ));
    assert!(matches!(
        parse_local_command("exit"),
        Some(LocalCommand::Quit)
    ));
}

#[test]
fn binding_phrases_all_parse() {
    // Every listed phrase must be a real binding so the ghost completion
    // never suggests something the parser would reject. Argument-taking
    // prefixes only parse once an argument follows (some, like `git mv `,
    // need two), so accept the bare phrase or one with trailing tokens.
    for phrase in NATURAL_LANGUAGE_BINDINGS {
        let parses = parse_local_command(phrase.trim()).is_some()
            || parse_local_command(&format!("{phrase}1")).is_some()
            || parse_local_command(&format!("{phrase}1 2")).is_some();
        assert!(parses, "natural-language binding {phrase:?} does not parse");
    }
}

#[test]
fn parse_export_target_handles_buffers_and_rejects_unknown() {
    // Empty defaults to the console; both buffers parse; case is ignored;
    // surrounding whitespace is trimmed; anything else is rejected.
    assert!(matches!(
        parse_export_target(""),
        Some(ExportTarget::Console)
    ));
    assert!(matches!(
        parse_export_target("console"),
        Some(ExportTarget::Console)
    ));
    assert!(matches!(
        parse_export_target("review"),
        Some(ExportTarget::Review)
    ));
    assert!(matches!(
        parse_export_target("  Review "),
        Some(ExportTarget::Review)
    ));
    assert!(matches!(
        parse_export_target("CONSOLE"),
        Some(ExportTarget::Console)
    ));
    assert!(matches!(
        parse_export_target("duplicates"),
        Some(ExportTarget::Duplicates)
    ));
    assert!(matches!(
        parse_export_target("  Duplicates "),
        Some(ExportTarget::Duplicates)
    ));
    for arg in [
        "pr",
        "PR",
        "pull requests",
        "pull_requests",
        "pull-requests",
    ] {
        assert!(
            matches!(parse_export_target(arg), Some(ExportTarget::Pr)),
            "{arg:?}"
        );
    }
    for arg in ["issue", "issues", "Issue", " ISSUES "] {
        assert!(
            matches!(parse_export_target(arg), Some(ExportTarget::Issue)),
            "{arg:?}"
        );
    }
    // The auto-review buffer is selected by `auto review` (and its punctuation
    // variants), case-insensitively.
    for arg in ["auto review", "Auto Review", "auto_review", "auto-review"] {
        assert!(
            matches!(parse_export_target(arg), Some(ExportTarget::AutoReview)),
            "{arg:?}"
        );
    }
    assert!(parse_export_target("bogus").is_none());
}

#[test]
fn parses_export_commands() {
    // The bare command and an explicit "console" both default to the console.
    assert!(matches!(
        parse_local_command("/export"),
        Some(LocalCommand::Export(ExportTarget::Console))
    ));
    assert!(matches!(
        parse_local_command("/export console"),
        Some(LocalCommand::Export(ExportTarget::Console))
    ));
    assert!(matches!(
        parse_local_command("/export review"),
        Some(LocalCommand::Export(ExportTarget::Review))
    ));
    assert!(matches!(
        parse_local_command("/export auto review"),
        Some(LocalCommand::Export(ExportTarget::AutoReview))
    ));
    // An unknown buffer is not an export command.
    assert!(parse_local_command("/export bogus").is_none());

    // Natural-language forms.
    assert!(matches!(
        parse_local_command("export"),
        Some(LocalCommand::Export(ExportTarget::Console))
    ));
    assert!(matches!(
        parse_local_command("export console"),
        Some(LocalCommand::Export(ExportTarget::Console))
    ));
    assert!(matches!(
        parse_local_command("export review"),
        Some(LocalCommand::Export(ExportTarget::Review))
    ));
    assert!(matches!(
        parse_local_command("export auto review"),
        Some(LocalCommand::Export(ExportTarget::AutoReview))
    ));
    assert!(matches!(
        parse_local_command("/export duplicates"),
        Some(LocalCommand::Export(ExportTarget::Duplicates))
    ));
    assert!(matches!(
        parse_local_command("export duplicates"),
        Some(LocalCommand::Export(ExportTarget::Duplicates))
    ));
    assert!(matches!(
        parse_local_command("/export pr"),
        Some(LocalCommand::Export(ExportTarget::Pr))
    ));
    assert!(matches!(
        parse_local_command("export pr"),
        Some(LocalCommand::Export(ExportTarget::Pr))
    ));
    assert!(matches!(
        parse_local_command("/export issue"),
        Some(LocalCommand::Export(ExportTarget::Issue))
    ));
    assert!(matches!(
        parse_local_command("export issues"),
        Some(LocalCommand::Export(ExportTarget::Issue))
    ));
}

#[test]
fn parses_duplicates_commands() {
    // The bare command uses the default threshold.
    assert!(matches!(
        parse_local_command("/duplicates"),
        Some(LocalCommand::Duplicates(None))
    ));
    // Natural-language forms.
    for input in ["duplicates", "find duplicates", "find duplicate code"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::Duplicates(None))
            ),
            "{input:?}"
        );
    }
    // A percentage argument is read as a 0.0–1.0 fraction; a trailing percent
    // sign and a bare fraction are both accepted.
    let threshold_of = |input| match parse_local_command(input) {
        Some(LocalCommand::Duplicates(threshold)) => threshold,
        _ => panic!("expected a /duplicates command for {input:?}"),
    };
    assert!((threshold_of("/duplicates 80").unwrap() - 0.80).abs() < 1e-9);
    assert!((threshold_of("/duplicates 90%").unwrap() - 0.90).abs() < 1e-9);
    assert!((threshold_of("/duplicates 0.5").unwrap() - 0.50).abs() < 1e-9);
    // An unparseable argument falls back to the default (None).
    assert!(matches!(
        parse_local_command("/duplicates lots"),
        Some(LocalCommand::Duplicates(None))
    ));
}

#[test]
fn parses_natural_language_commands_with_arguments() {
    match parse_local_command("switch model to local") {
        Some(LocalCommand::SetModelId(name)) => assert_eq!(name, "local"),
        _ => panic!("expected set model command"),
    }
    match parse_local_command("switch server to main") {
        Some(LocalCommand::SetServer(name)) => assert_eq!(name, "main"),
        _ => panic!("expected set server command"),
    }
    match parse_local_command("/server main") {
        Some(LocalCommand::SetServer(name)) => assert_eq!(name, "main"),
        _ => panic!("expected set server command"),
    }
}

#[test]
fn parses_show_commands() {
    // Bare forms default to HEAD (`None`).
    for input in ["/show", "git show", "show commit"] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Show(None))),
            "{input:?} should parse to /show HEAD"
        );
    }
    // A commit argument is carried through, trimmed.
    for input in ["/show abc123", "git show abc123", "show commit abc123"] {
        match parse_local_command(input) {
            Some(LocalCommand::Show(Some(commit))) => assert_eq!(commit, "abc123"),
            _ => panic!("{input:?} expected /show abc123"),
        }
    }
}

#[test]
fn parses_pull_request_commands() {
    assert!(matches!(
        parse_local_command("/pull 58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
    assert!(matches!(
        parse_local_command("/pull"),
        Some(LocalCommand::Pull(None))
    ));
    assert!(matches!(
        parse_local_command("/pull notanumber"),
        Some(LocalCommand::Pull(None))
    ));
    assert!(matches!(
        parse_local_command("pull 58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
    assert!(matches!(
        parse_local_command("Pull 58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
    assert!(matches!(
        parse_local_command("pull pr 58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
    assert!(matches!(
        parse_local_command("pull request 58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
    assert!(matches!(
        parse_local_command("pull #58"),
        Some(LocalCommand::Pull(Some(58)))
    ));
}

#[test]
fn parses_fetch_commands() {
    // Bare command (and natural-language aliases) fetch the default remote.
    assert!(matches!(
        parse_local_command("/fetch"),
        Some(LocalCommand::Fetch(None))
    ));
    assert!(matches!(
        parse_local_command("/fetch "),
        Some(LocalCommand::Fetch(None))
    ));
    assert!(matches!(
        parse_local_command("fetch"),
        Some(LocalCommand::Fetch(None))
    ));
    assert!(matches!(
        parse_local_command("git fetch"),
        Some(LocalCommand::Fetch(None))
    ));
    // A remote argument is captured verbatim, slash and natural forms alike.
    assert!(matches!(
        parse_local_command("/fetch upstream"),
        Some(LocalCommand::Fetch(Some(ref remote))) if remote == "upstream"
    ));
    assert!(matches!(
        parse_local_command("fetch upstream"),
        Some(LocalCommand::Fetch(Some(ref remote))) if remote == "upstream"
    ));
    assert!(matches!(
        parse_local_command("git fetch upstream"),
        Some(LocalCommand::Fetch(Some(ref remote))) if remote == "upstream"
    ));
}

#[test]
fn parses_add_repository_commands() {
    // The user alone: their default branch.
    for input in ["/add_repository Jubilee101", "add repository Jubilee101"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AddRepository(Some((ref user, None)))) if user == "Jubilee101"
            ),
            "{input}"
        );
    }
    // User and branch.
    for input in [
        "/add_repository Jubilee101 muse",
        "/add_repository  Jubilee101   muse ",
        "add repository Jubilee101 muse",
        "Add Repository Jubilee101 muse",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AddRepository(Some((ref user, Some(ref branch)))))
                    if user == "Jubilee101" && branch == "muse"
            ),
            "{input}"
        );
    }
    // Missing or surplus arguments are a usage error for the slash form.
    for input in [
        "/add_repository",
        "/add_repository ",
        "/add_repository a b c",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AddRepository(None))
            ),
            "{input}"
        );
    }
    // The natural form with too many words is a sentence for the model, and
    // `add repository` never stages a file called `repository`.
    assert!(parse_local_command("add repository a b c").is_none());
    assert!(matches!(
        parse_local_command("add repository"),
        Some(LocalCommand::CreateFile(Some(ref args))) if args.path == "repository"
    ));
}

#[test]
fn parses_comment_commands() {
    assert!(matches!(
        parse_local_command("/comment 51 \"My comment\""),
        Some(LocalCommand::Comment(Some((51, CommentBody::Inline(ref body))))) if body == "My comment"
    ));
    assert!(matches!(
        parse_local_command("/comment 51 My comment"),
        Some(LocalCommand::Comment(Some((51, CommentBody::File(ref name))))) if name == "My comment"
    ));
    assert!(matches!(
        parse_local_command("/comment #51 \"My comment\""),
        Some(LocalCommand::Comment(Some((51, CommentBody::Inline(ref body))))) if body == "My comment"
    ));
    assert!(matches!(
        parse_local_command("Add comment on 51 \"My comment\""),
        Some(LocalCommand::Comment(Some((51, CommentBody::Inline(ref body))))) if body == "My comment"
    ));
    assert!(matches!(
        parse_local_command("comment on 51 \"My comment\""),
        Some(LocalCommand::Comment(Some((51, CommentBody::Inline(ref body))))) if body == "My comment"
    ));
    assert!(matches!(
        parse_local_command("/comment 51 merged.md"),
        Some(LocalCommand::Comment(Some((51, CommentBody::File(ref name))))) if name == "merged.md"
    ));
    assert!(matches!(
        parse_local_command("/comment"),
        Some(LocalCommand::Comment(None))
    ));
    assert!(matches!(
        parse_local_command("/comment 51"),
        Some(LocalCommand::Comment(None))
    ));
    assert!(matches!(
        parse_local_command("/comment 51 \"\""),
        Some(LocalCommand::Comment(None))
    ));
    assert!(matches!(
        parse_local_command("/comment notanumber \"My comment\""),
        Some(LocalCommand::Comment(None))
    ));
}

#[test]
fn parses_comment_report_keywords() {
    // `with review` / `with auto review` post the last report; the match
    // is case-insensitive and covers the natural-language forms too.
    assert!(matches!(
        parse_local_command("/comment 48 with review"),
        Some(LocalCommand::Comment(Some((48, CommentBody::Review))))
    ));
    assert!(matches!(
        parse_local_command("/comment 48 with auto review"),
        Some(LocalCommand::Comment(Some((48, CommentBody::AutoReview))))
    ));
    assert!(matches!(
        parse_local_command("comment on 48 With Review"),
        Some(LocalCommand::Comment(Some((48, CommentBody::Review))))
    ));
    assert!(matches!(
        parse_local_command("Add comment on 48 with auto review"),
        Some(LocalCommand::Comment(Some((48, CommentBody::AutoReview))))
    ));
    // Only the exact phrase is a keyword: anything else stays a template
    // filename, so templates starting with `w` keep working.
    assert!(matches!(
        parse_local_command("/comment 48 with-review.md"),
        Some(LocalCommand::Comment(Some((48, CommentBody::File(ref name))))) if name == "with-review.md"
    ));
    assert!(matches!(
        parse_local_command("/comment 48 weekly.md"),
        Some(LocalCommand::Comment(Some((48, CommentBody::File(ref name))))) if name == "weekly.md"
    ));
}

#[test]
fn parses_comment_all_commands() {
    for input in [
        "/comment all merged.md",
        "/comment on all merged.md",
        "/comment ALL merged.md",
        "comment on all merged.md",
        "add comment on all merged.md",
        "add comment to all merged.md",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::CommentAll(Some(CommentBody::File(ref name)))) if name == "merged.md"
            ),
            "{input}"
        );
    }
    assert!(matches!(
        parse_local_command("/comment all \"Rebase please\""),
        Some(LocalCommand::CommentAll(Some(CommentBody::Inline(ref body))))
            if body == "Rebase please"
    ));
    assert!(matches!(
        parse_local_command("/comment all with review"),
        Some(LocalCommand::CommentAll(Some(CommentBody::Review)))
    ));
    assert!(matches!(
        parse_local_command("/comment all"),
        Some(LocalCommand::CommentAll(None))
    ));
    assert!(matches!(
        parse_local_command("/comment on all"),
        Some(LocalCommand::CommentAll(None))
    ));
    // `on` before a number is the same single-issue comment.
    assert!(matches!(
        parse_local_command("/comment on 51 merged.md"),
        Some(LocalCommand::Comment(Some((51, CommentBody::File(ref name))))) if name == "merged.md"
    ));
    // A template named `all…` after a number is still a filename.
    assert!(matches!(
        parse_local_command("/comment 51 all.md"),
        Some(LocalCommand::Comment(Some((51, CommentBody::File(ref name))))) if name == "all.md"
    ));
}

#[test]
fn parses_close_commands() {
    assert!(matches!(
        parse_local_command("/close -i 69"),
        Some(LocalCommand::Close(Some(CloseTarget::Issue(69))))
    ));
    assert!(matches!(
        parse_local_command("/close -p 42"),
        Some(LocalCommand::Close(Some(CloseTarget::PullRequest(42))))
    ));
    assert!(matches!(
        parse_local_command("close issue 69"),
        Some(LocalCommand::Close(Some(CloseTarget::Issue(69))))
    ));
    assert!(matches!(
        parse_local_command("close pr 42"),
        Some(LocalCommand::Close(Some(CloseTarget::PullRequest(42))))
    ));
    assert!(matches!(
        parse_local_command("close pull request 42"),
        Some(LocalCommand::Close(Some(CloseTarget::PullRequest(42))))
    ));
    assert!(matches!(
        parse_local_command("/close"),
        Some(LocalCommand::Close(None))
    ));
    assert!(matches!(
        parse_local_command("/close -i"),
        Some(LocalCommand::Close(None))
    ));
    assert!(matches!(
        parse_local_command("/close -p notanumber"),
        Some(LocalCommand::Close(None))
    ));
}

#[test]
fn parses_issue_commands() {
    use crate::commands::IssueField;

    match parse_local_command("/issue reviewer 114 jesperpedersen") {
        Some(LocalCommand::Issue(Some(action))) => {
            assert_eq!(action.field, IssueField::Reviewer);
            assert_eq!(action.number, 114);
            assert_eq!(action.value, "jesperpedersen");
        }
        other => panic!("expected a reviewer action, got {:?}", other.is_some()),
    }

    // The field is case-insensitive and a leading `#` on the number is allowed.
    match parse_local_command("/issue Assignee #5 bob") {
        Some(LocalCommand::Issue(Some(action))) => {
            assert_eq!(action.field, IssueField::Assignee);
            assert_eq!(action.number, 5);
            assert_eq!(action.value, "bob");
        }
        _ => panic!("expected an assignee action"),
    }

    // A label value may carry spaces — it is the rest of the line.
    match parse_local_command("/issue label 7 needs triage") {
        Some(LocalCommand::Issue(Some(action))) => {
            assert_eq!(action.field, IssueField::Label);
            assert_eq!(action.number, 7);
            assert_eq!(action.value, "needs triage");
        }
        _ => panic!("expected a label action"),
    }

    // Missing pieces, an unknown field, or a non-numeric number are usage errors.
    for bad in [
        "/issue",
        "/issue reviewer",
        "/issue reviewer 114",
        "/issue bogus 1 x",
        "/issue reviewer notanumber x",
    ] {
        assert!(
            matches!(parse_local_command(bad), Some(LocalCommand::Issue(None))),
            "expected a usage error for {bad:?}"
        );
    }

    // `create` is not a reviewer/assignee/label field — it opens a new issue.
    assert!(matches!(
        parse_local_command("/issue create Crash on startup"),
        Some(LocalCommand::IssueCreate(_))
    ));
}

#[test]
fn parses_issue_create_commands() {
    // A bare title needs no quoting when it has no flags after it.
    match parse_local_command("/issue create Crash on startup") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash on startup");
            assert_eq!(args.body, "");
            assert!(args.labels.is_empty());
            assert!(args.assignees.is_empty());
        }
        _ => panic!("expected an issue-create action"),
    }

    // Quoted title with every flag; labels and assignees repeat.
    match parse_local_command(
        "/issue create \"Crash on startup\" --body \"Steps to reproduce\" --label bug --label urgent --assignee alice",
    ) {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash on startup");
            assert_eq!(args.body, "Steps to reproduce");
            assert_eq!(args.labels, vec!["bug", "urgent"]);
            assert_eq!(args.assignees, vec!["alice"]);
        }
        _ => panic!("expected an issue-create action with flags"),
    }

    // `--title`/`-t` name the title explicitly, with no positional title.
    match parse_local_command("/issue create --title \"Crash on startup\" --body Steps --label bug")
    {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash on startup");
            assert_eq!(args.body, "Steps");
            assert_eq!(args.labels, vec!["bug"]);
        }
        _ => panic!("expected a --title issue-create action"),
    }
    match parse_local_command("/issue create -t Crash --label=bug") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash");
            assert_eq!(args.labels, vec!["bug"]);
        }
        _ => panic!("expected a short --title issue-create action"),
    }

    // Comma-separated lists, the `--description` alias, and the short flags.
    match parse_local_command("/issue create Crash -d Steps -l bug,urgent -a alice,bob") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash");
            assert_eq!(args.body, "Steps");
            assert_eq!(args.labels, vec!["bug", "urgent"]);
            assert_eq!(args.assignees, vec!["alice", "bob"]);
        }
        _ => panic!("expected short-flag issue-create parsing"),
    }

    // The `--flag=value` form works too.
    match parse_local_command("/issue create Crash --label=bug --assignee=alice") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.labels, vec!["bug"]);
            assert_eq!(args.assignees, vec!["alice"]);
        }
        _ => panic!("expected flag=value issue-create parsing"),
    }

    // Natural-language forms.
    match parse_local_command("create issue Crash on startup --label bug") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash on startup");
            assert_eq!(args.labels, vec!["bug"]);
        }
        _ => panic!("expected a natural-language issue-create action"),
    }
    match parse_local_command("new issue Crash on startup") {
        Some(LocalCommand::IssueCreate(Some(args))) => {
            assert_eq!(args.title, "Crash on startup");
        }
        _ => panic!("expected a new-issue action"),
    }

    // A missing title, a flag without a value, or an unknown flag are usage
    // errors — while the field form keeps working alongside `create`.
    for bad in [
        "/issue create",
        "/issue create --label bug",
        "/issue create Crash --label",
        "/issue create Crash --bogus x",
        "/issue create Crash --label --assignee alice",
        "/issue create Crash --title Other",
        "/issue create --title A --title B",
        "/issue create --title",
        "/issue create --title --body x",
        "/issue create --title=",
        "create issue",
        "new issue",
    ] {
        assert!(
            matches!(
                parse_local_command(bad),
                Some(LocalCommand::IssueCreate(None))
            ),
            "expected a usage error for {bad:?}"
        );
    }
    assert!(matches!(
        parse_local_command("/issue label 7 needs triage"),
        Some(LocalCommand::Issue(_))
    ));
}

#[test]
fn parses_natural_issue_create_options() {
    for input in [
        "create issue Crash on startup with label bug,urgent with assignee alice with assignee bob with body \"Steps to reproduce\"",
        "new issue with title \"Crash on startup\" with description \"Steps to reproduce\" with label bug with label urgent with assignee alice,bob",
        "CREATE ISSUE Crash on startup WITH LABEL bug,urgent WITH ASSIGNEE alice,bob WITH BODY \"Steps to reproduce\"",
    ] {
        let Some(LocalCommand::IssueCreate(Some(args))) = parse_local_command(input) else {
            panic!("expected natural-language options for {input:?}");
        };
        assert_eq!(args.title, "Crash on startup");
        assert_eq!(args.body, "Steps to reproduce");
        assert_eq!(args.labels, vec!["bug", "urgent"]);
        assert_eq!(args.assignees, vec!["alice", "bob"]);
    }

    // Quoted option phrases remain data, as does ordinary English `with`.
    for input in [
        "create issue \"Crash with label rendering\" with body 'Fails with label bug' with label bug",
        "new issue 'Crash with label rendering' --body \"Fails with label bug\" with label bug",
    ] {
        let Some(LocalCommand::IssueCreate(Some(args))) = parse_local_command(input) else {
            panic!("expected quoted text for {input:?}");
        };
        assert_eq!(args.title, "Crash with label rendering");
        assert_eq!(args.body, "Fails with label bug");
        assert_eq!(args.labels, vec!["bug"]);
    }
    for input in [
        "create issue Crash with networking",
        "/issue create Crash with networking",
    ] {
        assert!(matches!(
            parse_local_command(input),
            Some(LocalCommand::IssueCreate(Some(args))) if args.title == "Crash with networking"
        ));
    }
    assert!(matches!(
        parse_local_command("/issue create Crash with label bug"),
        Some(LocalCommand::IssueCreate(Some(args))) if args.title == "Crash with label bug" && args.labels.is_empty()
    ));

    for input in [
        "create issue with label bug",
        "create issue Crash with label",
        "create issue Crash with body with label bug",
        "create issue Crash with title Other",
        "new issue with title A with title B",
        "new issue Crash with label bug,",
        "new issue Crash with body \"unterminated",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::IssueCreate(None))
            ),
            "expected a usage error for {input:?}"
        );
    }
}

#[test]
fn parses_get_comments_commands() {
    assert!(matches!(
        parse_local_command("/get_comments -i 69"),
        Some(LocalCommand::GetComments(Some(GetCommentsTarget::Issue(
            69
        ))))
    ));
    assert!(matches!(
        parse_local_command("/get_comments -p 42"),
        Some(LocalCommand::GetComments(Some(
            GetCommentsTarget::PullRequest(42)
        )))
    ));
    assert!(matches!(
        parse_local_command("get comments for issue 69"),
        Some(LocalCommand::GetComments(Some(GetCommentsTarget::Issue(
            69
        ))))
    ));
    assert!(matches!(
        parse_local_command("get comments for pull request 42"),
        Some(LocalCommand::GetComments(Some(
            GetCommentsTarget::PullRequest(42)
        )))
    ));
    assert!(matches!(
        parse_local_command("/get_comments"),
        Some(LocalCommand::GetComments(None))
    ));
    assert!(matches!(
        parse_local_command("/get_comments -i"),
        Some(LocalCommand::GetComments(None))
    ));
    assert!(matches!(
        parse_local_command("/get_comments -p notanumber"),
        Some(LocalCommand::GetComments(None))
    ));
}

#[test]
fn parses_review_commands() {
    for input in [
        "/review",
        "review",
        "Review",
        "review changes",
        "code review",
    ] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Review)),
            "expected {input:?} to parse as Review"
        );
    }
}

#[test]
fn parses_create_patch_commands() {
    for input in [
        "/create_patch",
        "create patch",
        "Create Patch",
        "fix review findings",
    ] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::CreatePatch)),
            "expected {input:?} to parse as CreatePatch"
        );
    }
    for input in [
        "/create_patch tests",
        "/create_patch test",
        "/create_patch  tests ",
        "fix failing tests",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::CreatePatchTests)
            ),
            "expected {input:?} to parse as CreatePatchTests"
        );
    }
    assert!(parse_local_command("/create_patch review").is_none());
}

#[test]
fn parses_test_commands() {
    let test_of = |input: &str| match parse_local_command(input) {
        Some(LocalCommand::Test(request)) => Some(request),
        _ => None,
    };
    for input in ["/test", "/test ", "run tests", "Run The Tests"] {
        let request = test_of(input).unwrap_or_else(|| panic!("no test for {input:?}"));
        assert_eq!(request.target, None, "for {input:?}");
    }
    assert_eq!(
        test_of("/test  parser ").unwrap().target.as_deref(),
        Some("parser")
    );
    assert!(parse_local_command("/test a b").is_none());
}

#[test]
fn parses_auto_review_commands() {
    for input in ["/auto_review", "auto review", "Auto Review"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(
                    AutoReviewTarget::Branch,
                    false,
                    false,
                    _
                ))
            ),
            "expected {input:?} to parse as a whole-branch AutoReview"
        );
    }

    // The slash command and its natural-language form both carry the file
    // argument for a single-file review.
    for input in ["/auto_review src/tui.rs", "auto review src/tui.rs"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(AutoReviewTarget::File(file), false, false, _)) if file == "src/tui.rs"
            ),
            "expected {input:?} to carry the path"
        );
    }

    // The `immediate` keyword starts the run at once — alone (whole branch) or
    // alongside a file, in either order.
    assert!(matches!(
        parse_local_command("/auto_review immediate"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::Branch,
            true,
            false,
            _
        ))
    ));
    assert!(matches!(
        parse_local_command("auto review immediate"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::Branch,
            true,
            false,
            _
        ))
    ));
    assert!(matches!(
        parse_local_command("/auto_review src/tui.rs immediate"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::File(file), true, false, _)) if file == "src/tui.rs"
    ));
    assert!(matches!(
        parse_local_command("/auto_review immediate src/tui.rs"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::File(file), true, false, _)) if file == "src/tui.rs"
    ));

    // A file argument with a glob metacharacter is a pattern, not a path —
    // in the slash and natural-language forms, and combined with the
    // keywords in any order.
    for input in [
        "/auto_review src/main/java/**",
        "auto review src/main/java/**",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(pattern), false, false, _))
                    if pattern == "src/main/java/**"
            ),
            "expected {input:?} to carry the pattern"
        );
    }
    for pattern in ["*.rs", "src/?ui.rs", "src/[a-z]*.rs", "src/{tui,cli}.rs"] {
        assert!(
            matches!(
                parse_local_command(&format!("/auto_review {pattern}")),
                Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(p), false, false, _))
                    if p == pattern
            ),
            "expected {pattern:?} to parse as a pattern"
        );
    }
    assert!(matches!(
        parse_local_command("/auto_review src/main/java/** immediate"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(p), true, false, _))
            if p == "src/main/java/**"
    ));
    assert!(matches!(
        parse_local_command("/auto_review immediate src/main/java/**"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(p), true, false, _))
            if p == "src/main/java/**"
    ));
    assert!(matches!(
        parse_local_command("/auto_review deep src/main/java/** immediate"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(p), true, true, _))
            if p == "src/main/java/**"
    ));
    assert!(matches!(
        parse_local_command("/auto_review src/**/*.java deep immediate"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(p), true, true, _))
            if p == "src/**/*.java"
    ));
    // `all` wins over a pattern too.
    assert!(matches!(
        parse_local_command("/auto_review src/main/java/** all"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            false,
            false,
            _
        ))
    ));

    // The `all` keyword requests every project file — alone, with `immediate`
    // in either order, and its natural-language form.
    for input in ["/auto_review all", "auto review all", "/auto_review ALL"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(
                    AutoReviewTarget::All,
                    false,
                    false,
                    _
                ))
            ),
            "expected {input:?} to parse as an All AutoReview"
        );
    }
    assert!(matches!(
        parse_local_command("/auto_review all immediate"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            true,
            false,
            _
        ))
    ));
    assert!(matches!(
        parse_local_command("/auto_review immediate all"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            true,
            false,
            _
        ))
    ));
    // `all` wins over a file argument if both are somehow given.
    assert!(matches!(
        parse_local_command("/auto_review src/tui.rs all"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            false,
            false,
            _
        ))
    ));

    // The `deep` keyword starts every file in Deep mode — alone (whole
    // branch), with a file, with `all`, and its natural-language form —
    // mirroring `immediate` and `all` exactly, in any order.
    for input in ["/auto_review deep", "auto review deep", "/auto_review DEEP"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(
                    AutoReviewTarget::Branch,
                    false,
                    true,
                    _
                ))
            ),
            "expected {input:?} to parse as a Deep whole-branch AutoReview"
        );
    }
    assert!(matches!(
        parse_local_command("/auto_review deep src/tui.rs"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::File(file), false, true, _)) if file == "src/tui.rs"
    ));
    assert!(matches!(
        parse_local_command("/auto_review src/tui.rs deep"),
        Some(LocalCommand::AutoReview(AutoReviewTarget::File(file), false, true, _)) if file == "src/tui.rs"
    ));
    assert!(matches!(
        parse_local_command("/auto_review deep all"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            false,
            true,
            _
        ))
    ));
    assert!(matches!(
        parse_local_command("/auto_review all deep"),
        Some(LocalCommand::AutoReview(
            AutoReviewTarget::All,
            false,
            true,
            _
        ))
    ));
    // `deep`, `immediate`, and `all` combine freely in any order — the
    // longest accepted form.
    for input in [
        "/auto_review deep all immediate",
        "/auto_review all immediate deep",
        "/auto_review immediate deep all",
        "auto review deep all immediate",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::AutoReview(
                    AutoReviewTarget::All,
                    true,
                    true,
                    _
                ))
            ),
            "expected {input:?} to parse as a Deep, immediate, All AutoReview"
        );
    }
}

#[test]
fn parses_status_commands() {
    assert!(matches!(
        parse_local_command("/status"),
        Some(LocalCommand::Status)
    ));
    assert!(matches!(
        parse_local_command("status"),
        Some(LocalCommand::Status)
    ));
    assert!(matches!(
        parse_local_command("Status"),
        Some(LocalCommand::Status)
    ));
    assert!(matches!(
        parse_local_command("show status"),
        Some(LocalCommand::Status)
    ));
    assert!(matches!(
        parse_local_command("git status"),
        Some(LocalCommand::Status)
    ));
}

#[test]
fn parses_log_commands() {
    assert!(matches!(
        parse_local_command("/log"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("log"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("Log"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("show log"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("git log"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("git lg"),
        Some(LocalCommand::Log(None))
    ));
    assert!(matches!(
        parse_local_command("/log 5"),
        Some(LocalCommand::Log(Some(5)))
    ));
    assert!(matches!(
        parse_local_command("log 10"),
        Some(LocalCommand::Log(Some(10)))
    ));
    assert!(matches!(
        parse_local_command("show log 3"),
        Some(LocalCommand::Log(Some(3)))
    ));
    assert!(matches!(
        parse_local_command("git lg 7"),
        Some(LocalCommand::Log(Some(7)))
    ));
}

#[test]
fn parses_rebase_commands() {
    // Bare command (and natural-language aliases) rebase onto the default branch.
    assert!(matches!(
        parse_local_command("/rebase"),
        Some(LocalCommand::Rebase(None))
    ));
    assert!(matches!(
        parse_local_command("/rebase "),
        Some(LocalCommand::Rebase(None))
    ));
    assert!(matches!(
        parse_local_command("rebase"),
        Some(LocalCommand::Rebase(None))
    ));
    assert!(matches!(
        parse_local_command("Rebase"),
        Some(LocalCommand::Rebase(None))
    ));
    assert!(matches!(
        parse_local_command("git rebase"),
        Some(LocalCommand::Rebase(None))
    ));
    // An explicit target is captured verbatim across slash and natural forms,
    // including remote and remote-tracking-branch targets.
    assert!(matches!(
        parse_local_command("/rebase develop"),
        Some(LocalCommand::Rebase(Some(ref target))) if target == "develop"
    ));
    assert!(matches!(
        parse_local_command("rebase develop"),
        Some(LocalCommand::Rebase(Some(ref target))) if target == "develop"
    ));
    assert!(matches!(
        parse_local_command("git rebase upstream"),
        Some(LocalCommand::Rebase(Some(ref target))) if target == "upstream"
    ));
    assert!(matches!(
        parse_local_command("/rebase origin/main"),
        Some(LocalCommand::Rebase(Some(ref target))) if target == "origin/main"
    ));
}

#[test]
fn parses_abort_commands() {
    for (input, expected) in [
        ("/rebase abort", GitOperation::Rebase),
        ("/rebase --abort", GitOperation::Rebase),
        ("rebase abort", GitOperation::Rebase),
        ("git rebase --abort", GitOperation::Rebase),
        ("/merge abort", GitOperation::Merge),
        ("merge abort", GitOperation::Merge),
        ("git merge --abort", GitOperation::Merge),
        ("/cherry_pick abort", GitOperation::CherryPick),
        ("cherry pick abort", GitOperation::CherryPick),
        ("git cherry-pick --abort", GitOperation::CherryPick),
        ("/revert abort", GitOperation::Revert),
        ("revert abort", GitOperation::Revert),
        ("git revert --abort", GitOperation::Revert),
    ] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Abort(op)) if op == expected),
            "{input} should abort {expected:?}"
        );
    }
    // Other arguments still name a target.
    assert!(matches!(
        parse_local_command("/rebase aborted"),
        Some(LocalCommand::Rebase(Some(ref target))) if target == "aborted"
    ));
}

#[test]
fn parses_revert_commands() {
    assert!(matches!(
        parse_local_command("/revert"),
        Some(LocalCommand::Revert(None))
    ));
    assert!(matches!(
        parse_local_command("/revert "),
        Some(LocalCommand::Revert(None))
    ));
    assert!(matches!(
        parse_local_command("git revert"),
        Some(LocalCommand::Revert(None))
    ));
    for input in [
        "/revert abc1234",
        "revert abc1234",
        "revert commit abc1234",
        "git revert abc1234",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::Revert(Some(ref commit))) if commit == "abc1234"
            ),
            "{input}"
        );
    }
    // A sentence that merely starts with the verb is a prompt for the model.
    assert!(parse_local_command("revert the last change").is_none());
}

#[test]
fn parses_merge_commands() {
    assert!(matches!(
        parse_local_command("/merge"),
        Some(LocalCommand::Merge(None))
    ));
    assert!(matches!(
        parse_local_command("/merge "),
        Some(LocalCommand::Merge(None))
    ));
    assert!(matches!(
        parse_local_command("merge"),
        Some(LocalCommand::Merge(None))
    ));
    assert!(matches!(
        parse_local_command("Merge"),
        Some(LocalCommand::Merge(None))
    ));
    match parse_local_command("/merge feature/foo") {
        Some(LocalCommand::Merge(Some(branch))) => assert_eq!(branch.as_ref(), "feature/foo"),
        _ => panic!("expected merge with branch"),
    }
    match parse_local_command("merge feature/foo") {
        Some(LocalCommand::Merge(Some(branch))) => assert_eq!(branch.as_ref(), "feature/foo"),
        _ => panic!("expected natural merge with branch"),
    }
    match parse_local_command("Merge feature/foo") {
        Some(LocalCommand::Merge(Some(branch))) => assert_eq!(branch.as_ref(), "feature/foo"),
        _ => panic!("expected case-insensitive merge with branch"),
    }
    match parse_local_command("git merge feature/foo") {
        Some(LocalCommand::Merge(Some(branch))) => assert_eq!(branch.as_ref(), "feature/foo"),
        _ => panic!("expected git merge natural language with branch"),
    }
}

#[test]
fn parses_branch_commands() {
    assert!(matches!(
        parse_local_command("/branch"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("branch"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("list branches"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("checkout"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("/branch -a"),
        Some(LocalCommand::Branch(BranchSubcommand::ListAll))
    ));
    assert!(matches!(
        parse_local_command("list all branches"),
        Some(LocalCommand::Branch(BranchSubcommand::ListAll))
    ));
    match parse_local_command("/branch feature/foo") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(target))) => {
            assert_eq!(target.as_ref(), "feature/foo")
        }
        _ => panic!("expected branch switch"),
    }
    match parse_local_command("/checkout feature/foo") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(target))) => {
            assert_eq!(target.as_ref(), "feature/foo")
        }
        _ => panic!("expected checkout alias switch"),
    }
    match parse_local_command("checkout feature/foo") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(target))) => {
            assert_eq!(target.as_ref(), "feature/foo")
        }
        _ => panic!("expected natural checkout switch"),
    }
    match parse_local_command("switch to main") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(target))) => {
            assert_eq!(target.as_ref(), "main")
        }
        _ => panic!("expected switch to main"),
    }
    match parse_local_command("switch to main branch") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(target))) => {
            assert_eq!(target.as_ref(), "main")
        }
        _ => panic!("expected switch to main branch -> main"),
    }
    match parse_local_command("/branch -b feature/new") {
        Some(LocalCommand::Branch(BranchSubcommand::Create(name))) => {
            assert_eq!(name.as_ref(), "feature/new")
        }
        _ => panic!("expected branch create"),
    }
    match parse_local_command("create branch feature/new") {
        Some(LocalCommand::Branch(BranchSubcommand::Create(name))) => {
            assert_eq!(name.as_ref(), "feature/new")
        }
        _ => panic!("expected NL branch create"),
    }
    match parse_local_command("/branch -m new-name") {
        Some(LocalCommand::Branch(BranchSubcommand::Rename(name))) => {
            assert_eq!(name.as_ref(), "new-name")
        }
        _ => panic!("expected branch rename"),
    }
    match parse_local_command("/branch -d feature/old") {
        Some(LocalCommand::Branch(BranchSubcommand::Delete(name))) => {
            assert_eq!(name.as_ref(), "feature/old")
        }
        _ => panic!("expected branch delete"),
    }
}

#[test]
fn add_phrases_now_reach_create_file() {
    // `/add_file` was `/create_file` without content: creating a file is
    // writing it and staging it. Its phrasing still works and lands there.
    for input in [
        "add README.md",
        "Add README.md",
        "add file README.md",
        "git add README.md",
    ] {
        match parse_local_command(input) {
            Some(LocalCommand::CreateFile(Some(args))) => {
                assert_eq!(args.path.as_ref(), "README.md", "{input}");
                assert!(args.content.is_none(), "{input}");
            }
            _ => panic!("expected create_file for {input:?}"),
        }
    }
    assert!(parse_local_command("/add_file").is_none());
}

#[test]
fn parses_create_file_content() {
    match parse_local_command("create notes.md with 0644 containing hello world") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "notes.md");
            assert_eq!(args.mode.as_deref(), Some("0644"));
            assert_eq!(args.content.as_deref(), Some("hello world"));
        }
        _ => panic!("expected create_file with content"),
    }
    match parse_local_command("/create_file src/main.rs containing fn main() {}") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "src/main.rs");
            assert!(args.mode.is_none());
            assert_eq!(args.content.as_deref(), Some("fn main() {}"));
        }
        _ => panic!("expected slash create_file with content"),
    }
}

#[test]
fn parses_delete_file_commands() {
    assert!(matches!(
        parse_local_command("/delete_file"),
        Some(LocalCommand::DeleteFile(None))
    ));
    assert!(matches!(
        parse_local_command("/delete_file "),
        Some(LocalCommand::DeleteFile(None))
    ));
    assert!(matches!(
        parse_local_command("remove"),
        Some(LocalCommand::DeleteFile(None))
    ));
    assert!(matches!(
        parse_local_command("Remove"),
        Some(LocalCommand::DeleteFile(None))
    ));
    match parse_local_command("/delete_file README.md") {
        Some(LocalCommand::DeleteFile(Some(path))) => assert_eq!(path.as_ref(), "README.md"),
        _ => panic!("expected delete_file with path"),
    }
    match parse_local_command("remove README.md") {
        Some(LocalCommand::DeleteFile(Some(path))) => assert_eq!(path.as_ref(), "README.md"),
        _ => panic!("expected natural remove with path"),
    }
    match parse_local_command("Remove src/") {
        Some(LocalCommand::DeleteFile(Some(path))) => assert_eq!(path.as_ref(), "src/"),
        _ => panic!("expected case-insensitive remove with directory"),
    }
    match parse_local_command("remove file README.md") {
        Some(LocalCommand::DeleteFile(Some(path))) => assert_eq!(path.as_ref(), "README.md"),
        _ => panic!("expected remove file prefix"),
    }
    match parse_local_command("git rm README.md") {
        Some(LocalCommand::DeleteFile(Some(path))) => assert_eq!(path.as_ref(), "README.md"),
        _ => panic!("expected git rm natural language"),
    }
}

#[test]
fn parses_tasks_commands() {
    assert!(matches!(
        parse_local_command("/tasks"),
        Some(LocalCommand::Tasks(TasksSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("/tasks t3"),
        Some(LocalCommand::Tasks(TasksSubcommand::Show(id))) if id == "t3"
    ));
    assert!(matches!(
        parse_local_command("/tasks stop t3"),
        Some(LocalCommand::Tasks(TasksSubcommand::Stop(id))) if id == "t3"
    ));
}

#[test]
fn parses_knowledge_commands() {
    use orangu::knowledge::Report;
    for (input, report) in [
        ("/knowledge", Report::Bundles),
        ("/knowledge stale", Report::Stale),
        ("/knowledge  deprecated", Report::Deprecated),
        ("/knowledge unverified", Report::Unverified),
    ] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::Knowledge(r)) if r == report),
            "{input}"
        );
    }
    assert!(!matches!(
        parse_local_command("/knowledge fresh"),
        Some(LocalCommand::Knowledge(_))
    ));
}

#[test]
fn parses_agents_commands() {
    assert!(matches!(
        parse_local_command("/agents"),
        Some(LocalCommand::Agents(None))
    ));
    assert!(matches!(
        parse_local_command("/agents   "),
        Some(LocalCommand::Agents(None))
    ));
    match parse_local_command("/agents kubernetes deploy") {
        Some(LocalCommand::Agents(Some(query))) => assert_eq!(query.as_ref(), "kubernetes deploy"),
        _ => panic!("expected agents with a query"),
    }
}

#[test]
fn parses_convert_commands() {
    for input in [
        "/convert",
        "/convert ",
        "/convert report.md",
        "/convert a b c",
    ] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::Convert(None))
            ),
            "{input}"
        );
    }
    match parse_local_command("/convert report.md report.pdf") {
        Some(LocalCommand::Convert(Some((source, target)))) => {
            assert_eq!(source.as_ref(), "report.md");
            assert_eq!(target.as_ref(), "report.pdf");
        }
        _ => panic!("expected convert with source and target"),
    }
    match parse_local_command("/convert \"my notes.md\" pdf") {
        Some(LocalCommand::Convert(Some((source, target)))) => {
            assert_eq!(source.as_ref(), "my notes.md");
            assert_eq!(target.as_ref(), "pdf");
        }
        _ => panic!("expected quoted source"),
    }
}

#[test]
fn parses_move_file_commands() {
    assert!(matches!(
        parse_local_command("/move_file"),
        Some(LocalCommand::MoveFile(None))
    ));
    assert!(matches!(
        parse_local_command("/move_file "),
        Some(LocalCommand::MoveFile(None))
    ));
    assert!(matches!(
        parse_local_command("/move_file onlyone"),
        Some(LocalCommand::MoveFile(None))
    ));
    assert!(matches!(
        parse_local_command("move"),
        Some(LocalCommand::MoveFile(None))
    ));
    assert!(matches!(
        parse_local_command("Move"),
        Some(LocalCommand::MoveFile(None))
    ));
    match parse_local_command("/move_file old.rs new.rs") {
        Some(LocalCommand::MoveFile(Some((src, dst)))) => {
            assert_eq!(src.as_ref(), "old.rs");
            assert_eq!(dst.as_ref(), "new.rs");
        }
        _ => panic!("expected move_file with source and destination"),
    }
    match parse_local_command("move old.rs new.rs") {
        Some(LocalCommand::MoveFile(Some((src, dst)))) => {
            assert_eq!(src.as_ref(), "old.rs");
            assert_eq!(dst.as_ref(), "new.rs");
        }
        _ => panic!("expected natural move with source and destination"),
    }
    match parse_local_command("move file old.rs new.rs") {
        Some(LocalCommand::MoveFile(Some((src, dst)))) => {
            assert_eq!(src.as_ref(), "old.rs");
            assert_eq!(dst.as_ref(), "new.rs");
        }
        _ => panic!("expected move file prefix"),
    }
    match parse_local_command("git mv old.rs new.rs") {
        Some(LocalCommand::MoveFile(Some((src, dst)))) => {
            assert_eq!(src.as_ref(), "old.rs");
            assert_eq!(dst.as_ref(), "new.rs");
        }
        _ => panic!("expected git mv natural language"),
    }
}

#[test]
fn parses_cherry_pick_commands() {
    assert!(matches!(
        parse_local_command("/cherry_pick"),
        Some(LocalCommand::CherryPick(None))
    ));
    match parse_local_command("/cherry_pick abc1234") {
        Some(LocalCommand::CherryPick(Some(commit))) => {
            assert_eq!(commit.as_ref(), "abc1234");
        }
        _ => panic!("expected cherry_pick with commit"),
    }
    match parse_local_command("cherry pick abc1234") {
        Some(LocalCommand::CherryPick(Some(commit))) => {
            assert_eq!(commit.as_ref(), "abc1234");
        }
        _ => panic!("expected natural cherry pick with commit"),
    }
    match parse_local_command("cherry-pick abc1234") {
        Some(LocalCommand::CherryPick(Some(commit))) => {
            assert_eq!(commit.as_ref(), "abc1234");
        }
        _ => panic!("expected cherry-pick with commit"),
    }
    match parse_local_command("git cherry-pick abc1234") {
        Some(LocalCommand::CherryPick(Some(commit))) => {
            assert_eq!(commit.as_ref(), "abc1234");
        }
        _ => panic!("expected git cherry-pick with commit"),
    }
    assert!(matches!(
        parse_local_command("cherry pick"),
        Some(LocalCommand::CherryPick(None))
    ));
    assert!(matches!(
        parse_local_command("cherry-pick"),
        Some(LocalCommand::CherryPick(None))
    ));
}

#[test]
fn parses_commit_commands() {
    assert!(matches!(
        parse_local_command("/commit"),
        Some(LocalCommand::Commit(None))
    ));
    assert!(matches!(
        parse_local_command("commit"),
        Some(LocalCommand::Commit(None))
    ));
    match parse_local_command("/commit [#42] My feature") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected commit with plain message"),
    }
    match parse_local_command("/commit \"[#42] My feature\"") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected commit with double-quoted message"),
    }
    match parse_local_command("Commit \"[#42] My feature\"") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected natural commit with quoted message"),
    }
    match parse_local_command("commit [#42] My feature") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected natural commit without quotes"),
    }
    match parse_local_command("git commit -a -m \"[#42] My feature\"") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected git commit -a -m with quoted message"),
    }
    match parse_local_command("git commit -m fixed") {
        Some(LocalCommand::Commit(Some(msg))) => {
            assert_eq!(msg.as_ref(), "fixed");
        }
        _ => panic!("expected git commit -m form"),
    }
}

#[test]
fn parses_amend_commands() {
    assert!(matches!(
        parse_local_command("/amend"),
        Some(LocalCommand::Amend(None))
    ));
    assert!(matches!(
        parse_local_command("amend"),
        Some(LocalCommand::Amend(None))
    ));
    assert!(matches!(
        parse_local_command("git amend"),
        Some(LocalCommand::Amend(None))
    ));
    assert!(matches!(
        parse_local_command("git commit --amend"),
        Some(LocalCommand::Amend(None))
    ));
    match parse_local_command("/amend [#42] My feature") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected amend with plain message"),
    }
    match parse_local_command("/amend \"[#42] My feature\"") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected amend with double-quoted message"),
    }
    match parse_local_command("amend \"[#42] My feature\"") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected natural amend with quoted message"),
    }
    match parse_local_command("amend message \"[#42] My feature\"") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected amend message form"),
    }
    match parse_local_command("git commit --amend -m \"[#42] My feature\"") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected git commit --amend -m form"),
    }
    match parse_local_command("git amend \"[#42] My feature\"") {
        Some(LocalCommand::Amend(Some(msg))) => {
            assert_eq!(msg.as_ref(), "[#42] My feature");
        }
        _ => panic!("expected git amend form"),
    }
}

#[test]
fn parses_push_commands() {
    assert!(matches!(
        parse_local_command("/push"),
        Some(LocalCommand::Push(false))
    ));
    assert!(matches!(
        parse_local_command("/push --force"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("/push -f"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("/push force"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("push"),
        Some(LocalCommand::Push(false))
    ));
    assert!(matches!(
        parse_local_command("Push"),
        Some(LocalCommand::Push(false))
    ));
    assert!(matches!(
        parse_local_command("git push"),
        Some(LocalCommand::Push(false))
    ));
    assert!(matches!(
        parse_local_command("force push"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("push force"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("push --force"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("git push --force"),
        Some(LocalCommand::Push(true))
    ));
    assert!(matches!(
        parse_local_command("git push origin --force"),
        Some(LocalCommand::Push(true))
    ));
}

#[test]
fn parses_init_repo_commands() {
    assert!(matches!(
        parse_local_command("/init_repo"),
        Some(LocalCommand::InitRepo)
    ));
    assert!(matches!(
        parse_local_command("init"),
        Some(LocalCommand::InitRepo)
    ));
    assert!(matches!(
        parse_local_command("Init"),
        Some(LocalCommand::InitRepo)
    ));
    assert!(matches!(
        parse_local_command("init repo"),
        Some(LocalCommand::InitRepo)
    ));
    assert!(matches!(
        parse_local_command("Init Repo"),
        Some(LocalCommand::InitRepo)
    ));
    assert!(matches!(
        parse_local_command("git init"),
        Some(LocalCommand::InitRepo)
    ));
}

#[test]
fn parses_delete_branch_commands() {
    assert!(matches!(
        parse_local_command("/branch -d feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("delete feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("Delete feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("delete branch feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("Delete Branch feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("git branch -D feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("delete branch"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("delete"),
        Some(LocalCommand::Branch(BranchSubcommand::List))
    ));
}

#[test]
fn parses_squash_commands() {
    assert!(matches!(
        parse_local_command("/squash"),
        Some(LocalCommand::Squash)
    ));
    assert!(matches!(
        parse_local_command("squash"),
        Some(LocalCommand::Squash)
    ));
    assert!(matches!(
        parse_local_command("Squash"),
        Some(LocalCommand::Squash)
    ));
    assert!(matches!(
        parse_local_command("squash branch"),
        Some(LocalCommand::Squash)
    ));
    assert!(matches!(
        parse_local_command("squash commits"),
        Some(LocalCommand::Squash)
    ));
    assert!(matches!(
        parse_local_command("git squash"),
        Some(LocalCommand::Squash)
    ));
}

#[test]
fn splits_editor_command_and_flags() {
    assert_eq!(
        shell_words("code --wait").expect("editor command"),
        vec!["code".to_string(), "--wait".to_string()]
    );
    assert_eq!(
        shell_words("\"/tmp/my editor\" --flag").expect("quoted editor command"),
        vec!["/tmp/my editor".to_string(), "--flag".to_string()]
    );
}

#[test]
fn parses_pending_commands() {
    assert!(matches!(
        parse_local_command("/pending"),
        Some(LocalCommand::PendingList)
    ));
    assert!(matches!(
        parse_local_command("/pending list"),
        Some(LocalCommand::PendingList)
    ));
    assert!(matches!(
        parse_local_command("pending"),
        Some(LocalCommand::PendingList)
    ));
    assert!(matches!(
        parse_local_command("list pending"),
        Some(LocalCommand::PendingList)
    ));
    assert!(matches!(
        parse_local_command("show pending"),
        Some(LocalCommand::PendingList)
    ));
    assert!(matches!(
        parse_local_command("/pending delete"),
        Some(LocalCommand::PendingDelete(None))
    ));
    match parse_local_command("/pending delete 2") {
        Some(LocalCommand::PendingDelete(Some(2))) => {}
        _ => panic!("expected pending delete 2"),
    }
    match parse_local_command("/pending delete 1") {
        Some(LocalCommand::PendingDelete(Some(1))) => {}
        _ => panic!("expected pending delete 1"),
    }
}

/// `/create_workspace <dir>` and `/delete_workspace` parse into the correct
/// variants and do not shadow branch deletion for any other argument.
#[test]
fn parses_create_and_delete_workspace_commands() {
    // Bare /create_workspace (no argument yet) triggers the CreateWorkspace ghost.
    assert!(matches!(
        parse_local_command("/create_workspace"),
        Some(LocalCommand::CreateWorkspace(ref dir)) if dir.is_empty()
    ));

    // /create_workspace with a path.
    match parse_local_command("/create_workspace ~/project") {
        Some(LocalCommand::CreateWorkspace(dir)) => assert_eq!(dir.as_ref(), "~/project"),
        _ => panic!("expected /create_workspace ~/project"),
    }
    match parse_local_command("/create_workspace /abs/path") {
        Some(LocalCommand::CreateWorkspace(dir)) => assert_eq!(dir.as_ref(), "/abs/path"),
        _ => panic!("expected /create_workspace /abs/path"),
    }

    // /delete_workspace closes the current tab.
    assert!(matches!(
        parse_local_command("/delete_workspace"),
        Some(LocalCommand::DeleteWorkspace)
    ));

    // /delete <branch> still routes to branch deletion, never workspace close.
    assert!(matches!(
        parse_local_command("/delete feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));

    // Natural-language: `create workspace <dir>`.
    match parse_local_command("create workspace ~/project") {
        Some(LocalCommand::CreateWorkspace(dir)) => assert_eq!(dir.as_ref(), "~/project"),
        _ => panic!("expected natural 'create workspace ~/project'"),
    }
    match parse_local_command("CREATE WORKSPACE /abs/path") {
        Some(LocalCommand::CreateWorkspace(dir)) => assert_eq!(dir.as_ref(), "/abs/path"),
        _ => panic!("expected case-insensitive natural create workspace"),
    }

    // Natural-language: `delete workspace`.
    for input in ["delete workspace", "Delete Workspace", "DELETE WORKSPACE"] {
        assert!(
            matches!(
                parse_local_command(input),
                Some(LocalCommand::DeleteWorkspace)
            ),
            "expected {input:?} to parse as DeleteWorkspace"
        );
    }

    // `delete <branch>` must still work in the natural-language path.
    assert!(matches!(
        parse_local_command("delete feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
}

/// `/bisect` and its natural-language aliases parse into the right
/// [`BisectSubcommand`], covering the optional commit/rev arguments, the
/// case-insensitive and whitespace-tolerant slash forms, and the fall-through
/// to `Status` for a bare or unrecognised subcommand.
#[test]
fn parses_bisect_commands() {
    // bare /bisect and explicit status subcommand both map to Status
    assert!(matches!(
        parse_local_command("/bisect"),
        Some(LocalCommand::Bisect(BisectSubcommand::Status))
    ));
    assert!(matches!(
        parse_local_command("/bisect status"),
        Some(LocalCommand::Bisect(BisectSubcommand::Status))
    ));
    // subcommands without arguments
    assert!(matches!(
        parse_local_command("/bisect start"),
        Some(LocalCommand::Bisect(BisectSubcommand::Start(None)))
    ));
    assert!(matches!(
        parse_local_command("/bisect good"),
        Some(LocalCommand::Bisect(BisectSubcommand::Good(None)))
    ));
    assert!(matches!(
        parse_local_command("/bisect bad"),
        Some(LocalCommand::Bisect(BisectSubcommand::Bad(None)))
    ));
    assert!(matches!(
        parse_local_command("/bisect skip"),
        Some(LocalCommand::Bisect(BisectSubcommand::Skip(None)))
    ));
    assert!(matches!(
        parse_local_command("/bisect reset"),
        Some(LocalCommand::Bisect(BisectSubcommand::Reset))
    ));
    assert!(matches!(
        parse_local_command("/bisect log"),
        Some(LocalCommand::Bisect(BisectSubcommand::Log))
    ));
    // subcommands with an explicit commit argument
    match parse_local_command("/bisect good abc123") {
        Some(LocalCommand::Bisect(BisectSubcommand::Good(Some(c)))) if c == "abc123" => {}
        _ => panic!("expected /bisect good abc123"),
    }
    match parse_local_command("/bisect bad deadbeef") {
        Some(LocalCommand::Bisect(BisectSubcommand::Bad(Some(c)))) if c == "deadbeef" => {}
        _ => panic!("expected /bisect bad deadbeef"),
    }
    match parse_local_command("/bisect skip abc123") {
        Some(LocalCommand::Bisect(BisectSubcommand::Skip(Some(c)))) if c == "abc123" => {}
        _ => panic!("expected /bisect skip abc123"),
    }
    // /bisect start accepts optional bad/good rev-range args
    match parse_local_command("/bisect start v1.0 HEAD") {
        Some(LocalCommand::Bisect(BisectSubcommand::Start(Some(a)))) if a == "v1.0 HEAD" => {}
        _ => panic!("expected /bisect start v1.0 HEAD"),
    }
    // subcommand matching is case-insensitive and tolerates extra whitespace
    match parse_local_command("/bisect GOOD abc123") {
        Some(LocalCommand::Bisect(BisectSubcommand::Good(Some(c)))) if c == "abc123" => {}
        _ => panic!("expected case-insensitive /bisect GOOD abc123"),
    }
    match parse_local_command("/bisect skip   abc123") {
        Some(LocalCommand::Bisect(BisectSubcommand::Skip(Some(c)))) if c == "abc123" => {}
        _ => panic!("expected /bisect skip to ignore extra spaces"),
    }
    // a longer word that merely starts with a known verb is not mistaken for it
    assert!(matches!(
        parse_local_command("/bisect starts"),
        Some(LocalCommand::Bisect(BisectSubcommand::Status))
    ));
    // natural-language forms
    assert!(matches!(
        parse_local_command("bisect start"),
        Some(LocalCommand::Bisect(BisectSubcommand::Start(None)))
    ));
    assert!(matches!(
        parse_local_command("start bisect"),
        Some(LocalCommand::Bisect(BisectSubcommand::Start(None)))
    ));
    assert!(matches!(
        parse_local_command("mark good"),
        Some(LocalCommand::Bisect(BisectSubcommand::Good(None)))
    ));
    assert!(matches!(
        parse_local_command("mark bad"),
        Some(LocalCommand::Bisect(BisectSubcommand::Bad(None)))
    ));
    assert!(matches!(
        parse_local_command("skip commit"),
        Some(LocalCommand::Bisect(BisectSubcommand::Skip(None)))
    ));
    assert!(matches!(
        parse_local_command("bisect reset"),
        Some(LocalCommand::Bisect(BisectSubcommand::Reset))
    ));
    assert!(matches!(
        parse_local_command("reset bisect"),
        Some(LocalCommand::Bisect(BisectSubcommand::Reset))
    ));
    assert!(matches!(
        parse_local_command("bisect log"),
        Some(LocalCommand::Bisect(BisectSubcommand::Log))
    ));
    assert!(matches!(
        parse_local_command("bisect"),
        Some(LocalCommand::Bisect(BisectSubcommand::Status))
    ));
    assert!(matches!(
        parse_local_command("git bisect"),
        Some(LocalCommand::Bisect(BisectSubcommand::Status))
    ));
}

/// "Create myfile.txt with 0644" and the rest of the file-lifecycle
/// phrasing, all landing on the same commands the tools and the server's
/// endpoints use.
#[test]
fn parses_create_file_commands_with_an_optional_mode() {
    match parse_local_command("create myfile.txt with 0644") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "myfile.txt");
            assert_eq!(args.mode.as_deref(), Some("0644"));
        }
        _ => panic!("expected create_file with mode"),
    }
    match parse_local_command("create file src/main.rs") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "src/main.rs");
            assert!(args.mode.is_none());
        }
        _ => panic!("expected create_file"),
    }
    match parse_local_command("/create_file notes.md with 0600") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "notes.md");
            assert_eq!(args.mode.as_deref(), Some("0600"));
        }
        _ => panic!("expected slash create_file"),
    }
    assert!(matches!(
        parse_local_command("/create_file"),
        Some(LocalCommand::CreateFile(None))
    ));
}

/// `/license` and its natural-language forms, including the bare `license`
/// that reports rather than sets.
#[test]
fn parses_the_license_command_in_every_form() {
    for input in ["/license", "license", "show license"] {
        assert!(
            matches!(parse_local_command(input), Some(LocalCommand::License(""))),
            "{input} should report"
        );
    }
    for input in [
        "/license MIT",
        "license MIT",
        "use license MIT",
        "set license to MIT",
    ] {
        match parse_local_command(input) {
            Some(LocalCommand::License(arg)) => assert_eq!(arg, "MIT", "{input}"),
            other => panic!("{input}: {other:?}", other = other.is_some()),
        }
    }
    // The slash form takes a holder after the identifier; the bare
    // natural-language verb takes one token and nothing more.
    match parse_local_command("/license Apache-2.0 Acme Ltd") {
        Some(LocalCommand::License(arg)) => assert_eq!(arg, "Apache-2.0 Acme Ltd"),
        _ => panic!("expected /license with a holder"),
    }
    assert!(
        parse_local_command("license this code under something permissive").is_none(),
        "a sentence starting with the verb is a prompt, not a command"
    );
}

/// A bare verb followed by prose is a prompt for the model, not a local
/// command. "Create a Pacman like game" used to become a file named
/// "a Pacman like game" — the request never reached the model, and the only
/// thing that ever appeared in the repository was that one empty file.
#[test]
fn bare_verbs_do_not_swallow_a_sentence() {
    for input in [
        "Create a Pacman like game",
        "create a REST API in Rust",
        "add a login form to the page",
        "remove the duplicated parsing code",
        "delete the dead branches in this function",
        "open the file that defines the parser",
        "edit the config so it points at port 9000",
        "move the cursor to the end of the line",
        "restore the behaviour we had last week",
        "merge these two functions into one",
        "checkout what the tests actually assert",
        "switch to a smaller model",
        "rebase this explanation on the earlier one",
    ] {
        assert!(
            parse_local_command(input).is_none(),
            "{input:?} was parsed as a local command instead of reaching the model"
        );
    }
}

/// The single-token rule only applies to the *bare* verbs: naming the object
/// ("create file", "delete branch") says what was meant, and a quoted argument
/// says it too, so both keep working with spaces in them.
#[test]
fn explicit_and_quoted_forms_still_take_an_argument_with_spaces() {
    match parse_local_command("create file my notes.md") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "my notes.md");
        }
        _ => panic!("expected create_file"),
    }
    match parse_local_command("create \"my notes.md\"") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "\"my notes.md\"");
        }
        _ => panic!("expected quoted create_file"),
    }
    assert_eq!(
        parse_open_command_target("open \"docs/user guide.md\""),
        Some("docs/user guide.md")
    );
    assert!(matches!(
        parse_local_command("delete branch feature/a b"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
}

/// The one-word forms the rule is there to protect must all still parse.
#[test]
fn bare_verbs_still_take_a_single_argument() {
    match parse_local_command("create pacman.rs") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "pacman.rs")
        }
        _ => panic!("expected create_file"),
    }
    match parse_local_command("create notes.md with 0644 containing hello world") {
        Some(LocalCommand::CreateFile(Some(args))) => {
            assert_eq!(args.path.as_ref(), "notes.md");
            assert_eq!(args.mode.as_deref(), Some("0644"));
            assert_eq!(args.content.as_deref(), Some("hello world"));
        }
        _ => panic!("expected create_file with mode and content"),
    }
    assert!(matches!(
        parse_local_command("remove README.md"),
        Some(LocalCommand::DeleteFile(Some(_)))
    ));
    assert!(matches!(
        parse_local_command("move old.rs new.rs"),
        Some(LocalCommand::MoveFile(Some(_)))
    ));
    assert!(matches!(
        parse_local_command("delete feature/x"),
        Some(LocalCommand::Branch(BranchSubcommand::Delete(_)))
    ));
    assert!(matches!(
        parse_local_command("merge feature/foo"),
        Some(LocalCommand::Merge(Some(_)))
    ));
    assert!(matches!(
        parse_local_command("checkout feature/foo"),
        Some(LocalCommand::Branch(BranchSubcommand::Switch(_)))
    ));
    assert!(matches!(
        parse_local_command("restore src/main.rs"),
        Some(LocalCommand::Restore(Some(_)))
    ));
    assert_eq!(
        parse_open_command_target("open src/main.rs"),
        Some("src/main.rs")
    );
    // The optional " branch" tail is still dropped before the rule applies.
    match parse_local_command("switch to main branch") {
        Some(LocalCommand::Branch(BranchSubcommand::Switch(name))) => {
            assert_eq!(name.as_ref(), "main")
        }
        _ => panic!("expected branch switch"),
    }
}

/// The bare "create " form must not swallow the other things orangu
/// creates — each keeps its own command.
#[test]
fn create_does_not_shadow_the_other_create_commands() {
    assert!(matches!(
        parse_local_command("create workspace ~/project"),
        Some(LocalCommand::CreateWorkspace(_))
    ));
    assert!(matches!(
        parse_local_command("create branch feature"),
        Some(LocalCommand::Branch(_))
    ));
    assert!(matches!(
        parse_local_command("create pull request"),
        Some(LocalCommand::CreatePullRequest)
    ));
    assert!(matches!(
        parse_local_command("create directory src/engine"),
        Some(LocalCommand::CreateDirectory(_))
    ));
}

#[test]
fn parses_the_directory_commands() {
    match parse_local_command("create directory src/engine with 0750") {
        Some(LocalCommand::CreateDirectory(Some((path, mode)))) => {
            assert_eq!(path.as_ref(), "src/engine");
            assert_eq!(mode.as_deref(), Some("0750"));
        }
        _ => panic!("expected create_directory"),
    }
    match parse_local_command("mkdir build") {
        Some(LocalCommand::CreateDirectory(Some((path, _)))) => assert_eq!(path.as_ref(), "build"),
        _ => panic!("expected mkdir"),
    }
    match parse_local_command("move directory src lib/src") {
        Some(LocalCommand::MoveDirectory(Some((from, to)))) => {
            assert_eq!(from.as_ref(), "src");
            assert_eq!(to.as_ref(), "lib/src");
        }
        _ => panic!("expected move_directory"),
    }
    match parse_local_command("delete directory build") {
        Some(LocalCommand::DeleteDirectory(Some(path))) => assert_eq!(path.as_ref(), "build"),
        _ => panic!("expected delete_directory"),
    }
    match parse_local_command("rmdir build") {
        Some(LocalCommand::DeleteDirectory(Some(path))) => assert_eq!(path.as_ref(), "build"),
        _ => panic!("expected rmdir"),
    }
    // "remove directory" must reach delete_directory, not delete_file.
    assert!(matches!(
        parse_local_command("remove directory build"),
        Some(LocalCommand::DeleteDirectory(_))
    ));
}

#[test]
fn parses_fork_commands() {
    assert!(matches!(
        parse_local_command("/fork"),
        Some(LocalCommand::Fork(None))
    ));
    assert!(matches!(
        parse_local_command("/fork   "),
        Some(LocalCommand::Fork(None))
    ));
    assert!(matches!(
        parse_local_command("/fork check the other branch too"),
        Some(LocalCommand::Fork(Some(task))) if task == "check the other branch too"
    ));
}

#[test]
fn parses_permissions_forms() {
    assert!(matches!(
        parse_local_command("/permissions"),
        Some(LocalCommand::Permissions(PermissionsSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("/permissions clear"),
        Some(LocalCommand::Permissions(PermissionsSubcommand::Clear))
    ));
    assert!(matches!(
        parse_local_command("/permissions revoke db"),
        Some(LocalCommand::Permissions(PermissionsSubcommand::Revoke(name))) if name == "db"
    ));
    assert!(matches!(
        parse_local_command("/permissions revoke cargo test"),
        Some(LocalCommand::Permissions(PermissionsSubcommand::Revoke(name))) if name == "cargo test"
    ));
    assert!(matches!(
        parse_local_command("/permissions revoke"),
        Some(LocalCommand::Permissions(PermissionsSubcommand::Usage))
    ));
    assert!(matches!(
        parse_local_command("compact"),
        Some(LocalCommand::Compact)
    ));
}

#[test]
fn parses_undo_and_rewind_forms() {
    assert!(matches!(
        parse_local_command("/undo"),
        Some(LocalCommand::Undo { force: false })
    ));
    assert!(matches!(
        parse_local_command("/undo force"),
        Some(LocalCommand::Undo { force: true })
    ));
    assert!(matches!(
        parse_local_command("/rewind"),
        Some(LocalCommand::Rewind(RewindSubcommand::List))
    ));
    assert!(matches!(
        parse_local_command("/rewind 3"),
        Some(LocalCommand::Rewind(RewindSubcommand::To {
            turn: 3,
            force: false
        }))
    ));
    assert!(matches!(
        parse_local_command("/rewind 3 force"),
        Some(LocalCommand::Rewind(RewindSubcommand::To {
            turn: 3,
            force: true
        }))
    ));
    assert!(matches!(
        parse_local_command("/rewind latest"),
        Some(LocalCommand::Rewind(RewindSubcommand::Usage))
    ));
}

#[test]
fn non_ascii_prompts_are_left_for_the_model() {
    // Each of these puts a multi-byte character across the byte offset of
    // some natural-language prefix, which used to panic.
    for prompt in [
        "日本語のテキストを説明して",
        "这个函数是做什么的",
        "Erkläre mir bitte diese Funktion",
        "Что делает этот код?",
        "¿Qué hace este archivo?",
        "🙂 what does this do",
    ] {
        assert!(parse_local_command(prompt).is_none(), "{prompt:?}");
    }
}

#[test]
fn strip_ascii_affixes_handle_non_ascii_input() {
    assert_eq!(
        strip_ascii_prefix("日本語のテキスト", "diff against "),
        None
    );
    assert_eq!(strip_ascii_suffix("日本語のテキスト", " please"), None);
    assert_eq!(
        strip_ascii_prefix("Diff against 機能", "diff against "),
        Some("機能")
    );
    assert_eq!(strip_ascii_suffix("説明 PLEASE", " please"), Some("説明"));
    assert_eq!(strip_ascii_prefix("ab", "abc"), None);
    assert_eq!(strip_ascii_suffix("ab", "abc"), None);
}

#[test]
fn parses_auto_review_options() {
    let Some(LocalCommand::AutoReview(AutoReviewTarget::Pattern(pattern), false, true, options)) =
        parse_local_command(
            "/auto_review --base origin/dev src/** deep --json=out.json --comment 42",
        )
    else {
        panic!("expected an AutoReview command");
    };
    assert_eq!(pattern, "src/**");
    assert_eq!(
        options,
        AutoReviewOptions {
            base: Some("origin/dev"),
            json: Some("out.json"),
            comment: Some(42),
            error: None,
        }
    );
}

#[test]
fn auto_review_reports_bad_options() {
    for (input, expected) in [
        ("/auto_review --base", "--base needs a value"),
        ("/auto_review --json --base main", "--json needs a value"),
        ("/auto_review --base --json r.json", "--base needs a value"),
        ("/auto_review --comment abc", "pull request number"),
        ("/auto_review --comment 0", "pull request number"),
        ("/auto_review --nope 1", "unknown /auto_review option"),
        ("/auto_review all --base main", "does not apply to `all`"),
    ] {
        let Some(LocalCommand::AutoReview(_, _, _, options)) = parse_local_command(input) else {
            panic!("expected {input:?} to parse as AutoReview");
        };
        let error = options.error.unwrap_or_default();
        assert!(error.contains(expected), "{input}: {error}");
    }
}
