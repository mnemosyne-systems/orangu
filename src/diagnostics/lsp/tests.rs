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

use super::*;
use crate::{
    config::{ShellConfig, ShellMode},
    shell_policy::ShellPolicy,
};
use tokio::io::{DuplexStream, ReadHalf, WriteHalf};
use tokio::time::timeout;

async fn check(
    workspace: &Path,
    edited: &BTreeSet<String>,
    overrides: &BTreeMap<String, String>,
) -> Report {
    super::check(
        workspace,
        edited,
        overrides,
        ROUND_BUDGET,
        &Discovery::default(),
        &ShellPolicy::default(),
    )
    .await
}

#[tokio::test]
async fn unavailable_shell_sandbox_leaves_lsp_file_unchecked() {
    let shell = ShellPolicy::new(
        ShellConfig {
            mode: ShellMode::Sandbox,
            ..ShellConfig::default()
        },
        None,
    );
    if shell.sandbox().is_ok() {
        // This check covers the fallback behavior on hosts without a working sandbox.
        return;
    }

    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("example.ts"), "const value = 1;").unwrap();
    let program = std::env::current_exe().unwrap();
    let edits = BTreeSet::from(["example.ts".into()]);
    let overrides = BTreeMap::from([("ts".into(), program.to_str().unwrap().into())]);
    let report = super::check(
        workspace.path(),
        &edits,
        &overrides,
        ROUND_BUDGET,
        &Discovery::default(),
        &shell,
    )
    .await;

    assert!(report.errors.is_empty());
    assert_eq!(report.unchecked_count, 1);
    assert_eq!(
        report.unchecked,
        [concat!(
            "language server: example.ts: diagnostics unavailable; ",
            "file not checked (shell sandbox is unavailable)."
        )]
    );
}

type Input = Frames<ReadHalf<DuplexStream>>;
type Output = WriteHalf<DuplexStream>;

fn connection(stream: DuplexStream) -> (Input, Output) {
    let (input, output) = tokio::io::split(stream);
    (Frames::new(input), output)
}

fn document(language: &str) -> Document<'_> {
    Document {
        root: "file:///workspace/",
        uri: "file:///workspace/demo",
        language,
        text: "current edit",
    }
}

fn errors(message: &str) -> Value {
    json!([{"severity": 1, "message": message, "range": {"start": {"line": 0, "character": 1}}}])
}

async fn initialize(input: &mut Input, output: &mut Output, pull: bool) {
    let request = input.receive().await.unwrap();
    assert_eq!(request["method"], "initialize");
    assert_eq!(
        request.pointer("/params/capabilities/experimental/serverStatusNotification"),
        None
    );
    send(output, json!({"id": request["id"], "result": {
            "serverInfo": {"name": "fixture"},
            "capabilities": if pull { json!({"diagnosticProvider": {"identifier": "fixture"}}) } else { json!({}) }
        }})).await.unwrap();
    assert_eq!(input.receive().await.unwrap()["method"], "initialized");
}

#[tokio::test]
async fn frames_round_trip_utf8_and_reject_invalid_lengths() {
    let (mut writer, reader) = tokio::io::duplex(1024);
    let mut reader = Frames::new(reader);
    send(&mut writer, json!({"params": "é"})).await.unwrap();
    assert_eq!(reader.receive().await.unwrap()["params"], "é");
    for bytes in [
        b"Content-Length: 3000000\r\n\r\n".as_slice(),
        b"Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}",
        b"Content-Length: -1\r\n\r\n",
    ] {
        let (mut writer, reader) = tokio::io::duplex(1024);
        writer.write_all(bytes).await.unwrap();
        assert!(Frames::new(reader).receive().await.is_err());
    }
    let (mut writer, reader) = tokio::io::duplex(MAX_HEADER + 1);
    writer.write_all(&vec![b'x'; MAX_HEADER]).await.unwrap();
    assert!(Frames::new(reader).receive().await.is_err());
}

#[tokio::test]
async fn fragmented_frames_survive_a_cancelled_read() {
    let (mut writer, reader) = tokio::io::duplex(1024);
    let mut reader = Frames::new(reader);
    let body = br#"{"result":"current"}"#;
    let frame = format!(
        "Content-Length: {}\r\n\r\n{}",
        body.len(),
        std::str::from_utf8(body).unwrap()
    );
    for split in [10, frame.len() - 3] {
        writer.write_all(&frame.as_bytes()[..split]).await.unwrap();
        assert!(
            timeout(Duration::from_millis(20), reader.receive())
                .await
                .is_err()
        );
        writer.write_all(&frame.as_bytes()[split..]).await.unwrap();
        assert_eq!(reader.receive().await.unwrap()["result"], "current");
    }
}

#[tokio::test]
async fn ignores_other_files_and_stale_push_diagnostics() {
    let (server, client) = tokio::io::duplex(4096);
    let (_server_input, mut writer) = connection(server);
    let (mut input, mut output) = connection(client);
    for (uri, version, message) in [
        ("file:///other.rs", 1, "other file"),
        ("file:///demo.rs", 0, "stale version"),
        ("file:///demo.rs", 1, "current error"),
    ] {
        send(
            &mut writer,
            json!({"method": "textDocument/publishDiagnostics",
                "params": {"uri": uri, "version": version, "diagnostics": errors(message)}}),
        )
        .await
        .unwrap();
    }
    let result = published(
        &mut input,
        &mut output,
        "file:///demo.rs",
        1,
        &mut Workspace::new("go", Value::Null),
    )
    .await
    .unwrap();
    assert_eq!(result[0]["message"], "current error");
}

#[test]
fn report_counts_truncated_errors_and_unchecked_files() {
    let mut report = Report::default();
    let messages = Value::Array(
        (0..12)
            .map(|index| errors(&index.to_string())[0].clone())
            .collect(),
    );
    report.record("first.go", &messages, false);
    report.record("second.go", &errors("second file"), false);
    for index in 0..13 {
        report.unavailable(&format!("skipped-{index}.go"), "round budget exhausted");
    }
    assert_eq!(report.errors.len(), MAX_SHOWN);
    assert_eq!(report.error_count, 13);
    assert_eq!(report.unchecked.len(), MAX_SHOWN);
    assert_eq!(report.unchecked_count, 13);
}

#[tokio::test]
async fn non_rust_indexing_progress_does_not_block_a_push_report() {
    let (server, client) = tokio::io::duplex(4096);
    let (_server_input, mut writer) = connection(server);
    let (mut input, mut output) = connection(client);
    send(
        &mut writer,
        json!({"method":"$/progress","params":{"token":"index","value":{"kind":"begin"}}}),
    )
    .await
    .unwrap();
    send(
        &mut writer,
        json!({"method":"textDocument/publishDiagnostics","params":{
            "uri": "file:///workspace/demo", "diagnostics": errors("while indexing")
        }}),
    )
    .await
    .unwrap();
    let mut state = Workspace::new("cpp", Value::Null);
    let result = timeout(
        Duration::from_secs(2),
        published(
            &mut input,
            &mut output,
            "file:///workspace/demo",
            1,
            &mut state,
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result[0]["message"], "while indexing");
}

#[tokio::test]
async fn typescript_waits_for_a_later_report_and_marks_it_provisional() {
    let (server, client) = tokio::io::duplex(4096);
    let (_server_input, mut writer) = connection(server);
    let (mut input, mut output) = connection(client);
    let mut state = Workspace::new("typescript", Value::Null);
    let fixture = async {
        for items in [json!([]), errors("late semantic error")] {
            send(
                &mut writer,
                json!({"method":"textDocument/publishDiagnostics","params":{
                    "uri":"file:///workspace/demo", "diagnostics":items
                }}),
            )
            .await
            .unwrap();
            tokio::time::sleep(Duration::from_millis(400)).await;
        }
    };
    let (result, ()) = timeout(Duration::from_secs(4), async {
        tokio::join!(
            published(
                &mut input,
                &mut output,
                "file:///workspace/demo",
                1,
                &mut state
            ),
            fixture
        )
    })
    .await
    .unwrap();
    assert_eq!(result.unwrap()[0]["message"], "late semantic error");
    assert!(state.incomplete);
}

#[test]
fn only_errors_are_reported_with_one_based_coordinates() {
    let items = json!([
        {"severity": 2, "message": "warning"}, {"message": "unspecified"},
        {"severity": 1, "message": "bad\nvalue", "range": {"start": {"line": 5, "character": 9}}}
    ]);
    assert_eq!(
        parse_errors("main.rs", &items).collect::<Vec<_>>(),
        [Diagnostic {
            file: "main.rs".into(),
            line: Some(6),
            column: Some(10),
            message: "bad value".into()
        }]
    );
}

#[tokio::test]
async fn skips_missing_and_disabled_servers() {
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("example.go"), "fn broken(").unwrap();
    let edits = BTreeSet::from(["example.go".to_owned()]);
    for program in ["off", "orangu-nonexistent-lsp-regression-test"] {
        let report = check(
            root.path(),
            &edits,
            &BTreeMap::from([("go".into(), program.into())]),
        )
        .await;
        assert!(report.errors.is_empty() && report.unchecked.is_empty());
    }
}

#[test]
fn c_and_cpp_need_a_compilation_database_or_explicit_flags() {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("demo.cpp");
    for language in ["c", "cpp"] {
        assert!(project(root.path(), &file, language, &[]).is_err());
    }
    let build = root.path().join("build");
    std::fs::create_dir(&build).unwrap();
    std::fs::write(build.join("compile_commands.json"), "[]").unwrap();
    let context = project(root.path(), &file, "cpp", &[]).unwrap();
    assert_eq!(
        context.initialization["compilationDatabasePath"],
        json!(build)
    );
    std::fs::remove_file(build.join("compile_commands.json")).unwrap();
    std::fs::write(root.path().join("compile_flags.txt"), "-std=c++20").unwrap();
    assert!(project(root.path(), &file, "cpp", &[]).is_ok());
}

#[test]
fn project_discovery_caches_found_and_missing_context_for_the_conversation() {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("demo.cpp");
    let missing = Discovery::default();
    assert!(missing.project(root.path(), &file, "cpp", &[]).is_err());
    let flags = root.path().join("compile_flags.txt");
    std::fs::write(&flags, "-std=c++20").unwrap();
    // Sibling C/C++ files share the cached failure, without rescanning disk.
    assert!(
        missing
            .project(root.path(), &root.path().join("other.c"), "c", &[])
            .is_err()
    );
    let found = Discovery::default();
    assert!(found.project(root.path(), &file, "cpp", &[]).is_ok());
    std::fs::remove_file(flags).unwrap();
    assert!(found.project(root.path(), &file, "cpp", &[]).is_ok());
    assert!(
        Discovery::default()
            .project(root.path(), &file, "cpp", &[])
            .is_err()
    );
}

#[test]
fn project_discovery_respects_nested_projects_and_workspace_boundaries() {
    let root = tempfile::tempdir().unwrap();
    let nested = root.path().join("nested");
    std::fs::create_dir(&nested).unwrap();
    std::fs::write(root.path().join("compile_flags.txt"), "-std=c++20").unwrap();
    let discovery = Discovery::default();
    let file = nested.join("demo.cpp");
    assert!(discovery.project(root.path(), &file, "cpp", &[]).is_ok());
    assert!(discovery.project(&nested, &file, "cpp", &[]).is_err());
    let build = nested.join("build");
    std::fs::create_dir(&build).unwrap();
    std::fs::write(build.join("compile_commands.json"), "[]").unwrap();
    discovery.invalidate(
        root.path(),
        &BTreeSet::from(["nested/build/compile_commands.json".into()]),
    );
    assert_eq!(
        discovery
            .project(root.path(), &file, "cpp", &[])
            .unwrap()
            .initialization["compilationDatabasePath"],
        json!(build)
    );
    // Invalidating one workspace must not change another conversation's boundary.
    assert!(discovery.project(&nested, &file, "cpp", &[]).is_err());
}

#[test]
fn rust_is_left_to_the_existing_cargo_checker() {
    assert!(server("rs").is_none());
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("Cargo.toml"), "").unwrap();
    assert_eq!(
        super::super::plan(
            root.path(),
            &super::super::DiagnosticsConfig::default(),
            &BTreeSet::from(["src/lib.rs".into()])
        ),
        [super::super::Check::Cargo]
    );
}

#[test]
fn python_detects_import_paths_without_configuring_the_project_interpreter() {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("demo.py");
    let discovery = Discovery::default();
    assert!(
        discovery
            .project(root.path(), &file, "python", &[])
            .is_err()
    );
    let env = root.path().join(".venv");
    let python = env.join(if cfg!(windows) {
        "Scripts/python.exe"
    } else {
        "bin/python"
    });
    std::fs::create_dir_all(python.parent().unwrap()).unwrap();
    std::fs::write(env.join("pyvenv.cfg"), "home = python").unwrap();
    // A broken environment is not enough to pick an interpreter.
    assert!(python_environment([env.clone()]).is_none());
    std::fs::write(&python, []).unwrap();
    let packages = env
        .join(if cfg!(windows) {
            "Lib"
        } else {
            "lib/python3.12"
        })
        .join("site-packages");
    std::fs::create_dir_all(&packages).unwrap();
    assert!(
        discovery
            .project(root.path(), &file, "python", &[])
            .is_err()
    );
    discovery.invalidate(root.path(), &BTreeSet::from([".venv/pyvenv.cfg".into()]));
    let context = discovery
        .project(root.path(), &file, "python", &[])
        .unwrap();
    assert!(context.settings["python"]["pythonPath"].is_null());
    assert_eq!(
        context.settings["python"]["analysis"]["extraPaths"],
        json!([packages])
    );
    assert!(python_environment([env]).is_some());
}

#[test]
fn workspace_programs_and_relative_paths_are_rejected() {
    let workspace = tempfile::tempdir().unwrap();
    let workspace_path = workspace.path().canonicalize().unwrap();
    let file = workspace_path.join("python");
    std::fs::write(&file, []).unwrap();
    assert!(!external_program(&file, &workspace_path));
    assert!(!external_program(Path::new("bin/python"), &workspace_path));
    let host = std::env::current_exe().unwrap();
    assert!(external_program(&host, &workspace_path));
}

#[tokio::test]
async fn pull_refresh_discards_the_in_flight_report() {
    let (server, client) = tokio::io::duplex(16384);
    let (mut input, mut output) = connection(client);
    let mut state = Workspace::new("go", Value::Null);
    let fixture = async {
        let (mut input, mut output) = connection(server);
        initialize(&mut input, &mut output, true).await;
        input.receive().await.unwrap();
        let first = input.receive().await.unwrap();
        send(
            &mut output,
            json!({"id": "refresh", "method": "workspace/diagnostic/refresh", "params": {}}),
        )
        .await
        .unwrap();
        assert_eq!(input.receive().await.unwrap()["id"], "refresh");
        send(
            &mut output,
            json!({"id": first["id"], "result": {"kind": "full", "items": []}}),
        )
        .await
        .unwrap();
        let retry = input.receive().await.unwrap();
        assert_ne!(retry["id"], first["id"]);
        send(
            &mut output,
            json!({"id": retry["id"], "result": {"kind": "full", "items": errors("refreshed")}}),
        )
        .await
        .unwrap();
    };
    let (result, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(
            session(
                &mut input,
                &mut output,
                document("go"),
                Value::Null,
                &mut state
            ),
            fixture
        )
    })
    .await
    .expect("LSP fixture stalled");
    assert_eq!(result.unwrap().unwrap()[0]["message"], "refreshed");
}

#[tokio::test]
async fn cancelled_pull_reports_are_retried_with_a_new_request_id() {
    let (server, client) = tokio::io::duplex(16384);
    let (mut input, mut output) = connection(client);
    let mut state = Workspace::new("go", Value::Null);
    let fixture = async {
        let (mut input, mut output) = connection(server);
        initialize(&mut input, &mut output, true).await;
        input.receive().await.unwrap();
        let first = input.receive().await.unwrap();
        send(
            &mut output,
            json!({"id": first["id"], "error": {"code": -32802, "message": "workspace loading"}}),
        )
        .await
        .unwrap();
        let retry = input.receive().await.unwrap();
        assert_ne!(retry["id"], first["id"]);
        send(
            &mut output,
            json!({"id": retry["id"], "result": {"kind": "full", "items": []}}),
        )
        .await
        .unwrap();
    };
    let (result, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(
            session(
                &mut input,
                &mut output,
                document("go"),
                Value::Null,
                &mut state
            ),
            fixture
        )
    })
    .await
    .expect("LSP fixture stalled");
    assert_eq!(result.unwrap().unwrap(), json!([]));
}

#[tokio::test]
async fn pyright_receives_the_selected_python_environment() {
    let settings = json!({"python": {"pythonPath": "/project/.venv/bin/python", "analysis": {"diagnosticMode": "openFilesOnly"}}});
    let (server, client) = tokio::io::duplex(16384);
    let (mut input, mut output) = connection(client);
    let mut state = Workspace::new("python", settings.clone());
    let fixture = async {
        let (mut input, mut output) = connection(server);
        initialize(&mut input, &mut output, true).await;
        assert_eq!(
            input.receive().await.unwrap()["params"]["settings"],
            settings
        );
        input.receive().await.unwrap();
        let pull = input.receive().await.unwrap();
        send(
            &mut output,
            json!({"id": 42, "method": "workspace/configuration", "params": {"items": [
                {"section": "python"}, {"section": "python.analysis"}, {"section": "missing"}
            ]}}),
        )
        .await
        .unwrap();
        let configuration = input.receive().await.unwrap();
        assert_eq!(configuration["result"][0], settings["python"]);
        assert_eq!(configuration["result"][1], settings["python"]["analysis"]);
        assert!(configuration["result"][2].is_null());
        send(
            &mut output,
            json!({"id": pull["id"], "result": {"kind": "full", "items": []}}),
        )
        .await
        .unwrap();
    };
    let (result, ()) = timeout(Duration::from_secs(5), async {
        tokio::join!(
            session(
                &mut input,
                &mut output,
                document("python"),
                Value::Null,
                &mut state
            ),
            fixture
        )
    })
    .await
    .expect("LSP fixture stalled");
    assert_eq!(result.unwrap().unwrap(), json!([]));
}

#[cfg(unix)]
#[tokio::test]
async fn cancelling_a_probe_terminates_its_server() {
    let root = tempfile::tempdir().unwrap();
    let pid_file = root.path().join("pid");
    let mut command = tokio::process::Command::new("sh");
    command
        .args(["-c", "echo $$ > \"$1\"; exec sleep 30", "lsp-test"])
        .arg(&pid_file);
    assert!(
        timeout(
            Duration::from_secs(1),
            probe(
                command,
                document("go"),
                Project::default(),
                Instant::now() + FILE_BUDGET
            )
        )
        .await
        .is_err()
    );
    let pid = std::fs::read_to_string(pid_file).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        let running = tokio::process::Command::new("kill")
            .args(["-0", pid.trim()])
            .output()
            .await
            .unwrap()
            .status
            .success();
        if !running {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "cancelled server {} is still alive",
            pid.trim()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
#[ignore = "requires clangd installed"]
async fn real_clangd_uses_the_project_compilation_database() {
    assert!(rmcp::transport::which_command("clangd").is_ok());
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("demo.c");
    std::fs::write(
        &file,
        "#include \"project_header.h\"\nint main(void) { return missing; }\n",
    )
    .unwrap();
    let edits = BTreeSet::from(["demo.c".into()]);
    let skipped = check(root.path(), &edits, &BTreeMap::new()).await;
    assert!(skipped.errors.is_empty());
    assert!(skipped.unchecked[0].contains("compile_commands.json"));
    std::fs::create_dir(root.path().join("include")).unwrap();
    std::fs::write(
        root.path().join("include/project_header.h"),
        "#define INCLUDED 1\n",
    )
    .unwrap();
    let build = root.path().join("build");
    std::fs::create_dir(&build).unwrap();
    std::fs::write(
        build.join("compile_commands.json"),
        json!([{
            "directory": root.path(), "file": file,
            "arguments": ["clang", "-Iinclude", "-c", file]
        }])
        .to_string(),
    )
    .unwrap();
    let checked = check(root.path(), &edits, &BTreeMap::new()).await;
    assert!(checked.unchecked.is_empty(), "{:?}", checked.unchecked);
    assert!(
        checked.errors.iter().any(|d| d.message.contains("missing")),
        "{:?}",
        checked.errors
    );
    assert!(
        !checked
            .errors
            .iter()
            .any(|d| d.message.contains("file not found")),
        "{:?}",
        checked.errors
    );
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires pyright-langserver and python3 installed"]
async fn real_pyright_resolves_packages_in_the_project_venv() {
    assert!(rmcp::transport::which_command("pyright-langserver").is_ok());
    let root = tempfile::tempdir().unwrap();
    let env = root.path().join("environments/project");
    std::fs::write(
        root.path().join("pyrightconfig.json"),
        r#"{"venvPath":"environments","venv":"project"}"#,
    )
    .unwrap();
    assert!(
        tokio::process::Command::new("python3")
            .args(["-m", "venv", "--without-pip"])
            .arg(&env)
            .status()
            .await
            .unwrap()
            .success()
    );
    let python = env.join("bin/python");
    let site = tokio::process::Command::new(&python)
        .args([
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ])
        .output()
        .await
        .unwrap();
    assert!(site.status.success());
    let package =
        PathBuf::from(String::from_utf8(site.stdout).unwrap().trim()).join("project_only");
    std::fs::create_dir_all(&package).unwrap();
    std::fs::write(package.join("__init__.py"), "answer: int = 42\n").unwrap();
    std::fs::write(
        root.path().join("demo.py"),
        "from project_only import answer\nvalue: int = 'wrong'\n",
    )
    .unwrap();
    let checked = check(
        root.path(),
        &BTreeSet::from(["demo.py".into()]),
        &BTreeMap::new(),
    )
    .await;
    assert!(checked.unchecked.is_empty(), "{:?}", checked.unchecked);
    assert!(
        !checked.errors.is_empty(),
        "pyright returned no assignment error"
    );
    assert!(
        !checked
            .errors
            .iter()
            .any(|d| d.message.contains("could not be resolved")),
        "{:?}",
        checked.errors
    );
}

#[test]
fn a_configured_python_environment_is_not_replaced_with_an_unrelated_venv() {
    let root = tempfile::tempdir().unwrap();
    let interpreter = |env: &Path| {
        env.join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        })
    };
    let local = root.path().join(".venv");
    std::fs::create_dir_all(interpreter(&local).parent().unwrap()).unwrap();
    std::fs::write(local.join("pyvenv.cfg"), "").unwrap();
    std::fs::write(interpreter(&local), []).unwrap();
    let file = root.path().join("demo.py");
    std::fs::write(
        root.path().join("pyrightconfig.json"),
        r#"{"venvPath":"envs","venv":"project"}"#,
    )
    .unwrap();
    assert!(project(root.path(), &file, "python", &[]).is_err());
    let configured = root.path().join("envs").join("project");
    std::fs::create_dir_all(interpreter(&configured).parent().unwrap()).unwrap();
    std::fs::write(configured.join("pyvenv.cfg"), "").unwrap();
    std::fs::write(interpreter(&configured), []).unwrap();
    let packages = configured
        .join(if cfg!(windows) {
            "Lib"
        } else {
            "lib/python3.12"
        })
        .join("site-packages");
    std::fs::create_dir_all(&packages).unwrap();
    let settings = project(root.path(), &file, "python", &[]).unwrap().settings;
    assert_eq!(
        settings["python"]["analysis"]["extraPaths"],
        json!([packages])
    );
    std::fs::remove_file(root.path().join("pyrightconfig.json")).unwrap();
    std::fs::write(
        root.path().join("pyproject.toml"),
        "[tool.pyright]\nvenv = \"unresolved\"\n",
    )
    .unwrap();
    assert!(project(root.path(), &file, "python", &[]).is_err());
}

#[cfg(unix)]
#[tokio::test]
#[ignore = "requires python3 for a delayed stdio server fixture"]
async fn real_timed_out_override_cannot_report_into_the_next_edit() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let fixture_dir = tempfile::tempdir().unwrap();
    let program = fixture_dir.path().join("server");
    std::fs::write(&program, r#"#!/usr/bin/env python3
import json, sys, time

def send(message):
    body = json.dumps(dict(jsonrpc='2.0', **message)).encode()
    sys.stdout.buffer.write(f'Content-Length: {len(body)}\r\n\r\n'.encode() + body)
    sys.stdout.buffer.flush()

def read():
    length = 0
    while True:
        line = sys.stdin.buffer.readline()
        if not line: return None
        if line == b'\r\n': break
        if line.lower().startswith(b'content-length:'): length = int(line.split(b':')[1])
    return json.loads(sys.stdin.buffer.read(length))

text = ''
while (message := read()) is not None:
    method = message.get('method')
    if method == 'initialize':
        send({'id': message['id'], 'result': {'serverInfo': {'name': 'delayed-fixture'}, 'capabilities': {'diagnosticProvider': {}}}})
    elif method == 'textDocument/didOpen':
        text = message['params']['textDocument']['text']
    elif method == 'textDocument/diagnostic':
        time.sleep(1)
        send({'id': message['id'], 'result': {'kind': 'full', 'items': [{'severity': 1, 'message': text, 'range': {'start': {'line': 0, 'character': 0}}}]}})
    elif method == 'shutdown': send({'id': message['id'], 'result': None})
    elif method == 'exit': break
"#).unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
    let edits = BTreeSet::from(["demo.go".into()]);
    let overrides = BTreeMap::from([("go".into(), program.to_string_lossy().into_owned())]);
    std::fs::write(root.path().join("demo.go"), "first-edit").unwrap();
    let first = super::check(
        root.path(),
        &edits,
        &overrides,
        Duration::from_millis(500),
        &Discovery::default(),
        &ShellPolicy::default(),
    )
    .await;
    assert!(first.errors.is_empty());
    assert!(first.unchecked[0].contains("diagnostics unavailable"));
    std::fs::write(root.path().join("demo.go"), "second-edit").unwrap();
    let second = check(root.path(), &edits, &overrides).await;
    assert!(second.unchecked.is_empty(), "{:?}", second.unchecked);
    assert_eq!(second.errors.len(), 1);
    assert_eq!(second.errors[0].message, "second-edit");
}
