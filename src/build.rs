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

//! Bakes the commit this binary was built from into it, as
//! `ORANGU_BUILD_COMMIT` (read back through `orangu::build_info`).
//!
//! Named by `build = "src/build.rs"` in `Cargo.toml` rather than left at
//! Cargo's default `./build.rs`: no source lives in this repository's root.
//! Cargo still runs it from the package root, so the `.git` paths below are
//! relative to that and not to this file.
//!
//! It exists for one reason: a benchmark result has to say which build
//! produced it. A version number cannot — `1.2.0` is every build between two
//! releases, which during performance work is every build that matters. The
//! alternative is a human remembering to pass `--label`, and
//! `LESSONS-LEARNED.md` records what happens when they don't.

use std::process::Command;

fn main() {
    // Re-run when HEAD moves, and when the branch HEAD points at moves. Without
    // these, a rebuild after `git checkout` would keep the old commit baked in
    // — a stale provenance string is worse than none, because it is believed.
    println!("cargo:rerun-if-changed=.git/HEAD");
    if let Ok(head) = std::fs::read_to_string(".git/HEAD")
        && let Some(reference) = head.strip_prefix("ref: ")
    {
        println!("cargo:rerun-if-changed=.git/{}", reference.trim());
    }
    // And when the sources do, which is what `-dirty` is about: without this an
    // edit after the last build-script run recompiles the crate but keeps the
    // clean hash, and a modified binary claims to be the commit it is not.
    // `.git/index` covers a `git add`/`git checkout -- file` that changes the
    // answer without touching `src` mtimes the way an edit would.
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=Cargo.toml");
    println!("cargo:rerun-if-changed=.git/index");
    // A packager building from a tarball has no `.git` but does know the
    // commit; this is how they say so.
    println!("cargo:rerun-if-env-changed=ORANGU_BUILD_COMMIT");

    println!("cargo:rustc-env=ORANGU_BUILD_COMMIT={}", commit());

    // Reported by `orangu_server_build_info`. Cargo always sets `TARGET` and
    // `PROFILE` for a build script; `rustc` is asked for its own version and
    // reports `unknown` if it can't answer, like the commit.
    println!("cargo:rustc-env=ORANGU_BUILD_RUSTC={}", rustc_version());
    println!(
        "cargo:rustc-env=ORANGU_BUILD_PROFILE={}",
        std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string())
    );
    println!(
        "cargo:rustc-env=ORANGU_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string())
    );

    // The flags this crate is being compiled with, forwarded so the built
    // binary can say whether it keeps frame pointers — which decides how a
    // profile of it can be unwound. The flag is not a profile setting
    // (stable cargo has no per-profile `rustflags`), so it arrives through
    // the environment, and while it is being built is the only moment the
    // binary can see it. Parsed in `orangu::build_info`, where it can be
    // tested; this only carries it across.
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    println!("cargo:rerun-if-env-changed=RUSTFLAGS");
    println!(
        "cargo:rustc-env=ORANGU_BUILD_RUSTFLAGS={}",
        std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default()
    );
}

/// `1.91.0` from `rustc 1.91.0 (f8297e351 2025-10-28)`.
fn rustc_version() -> String {
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .and_then(|text| text.split_whitespace().nth(1).map(str::to_string))
        .unwrap_or_else(|| "unknown".to_string())
}

/// The short commit, with `-dirty` appended when tracked files differ from it.
///
/// `unknown` when there is no git and no override — a source tarball is a
/// legitimate way to build this, and it must not fail the build. It must also
/// not *claim* a commit: "unknown" is a usable answer, a wrong hash is not.
fn commit() -> String {
    if let Ok(injected) = std::env::var("ORANGU_BUILD_COMMIT")
        && !injected.trim().is_empty()
    {
        return injected.trim().to_string();
    }

    let Some(short) = git(&["rev-parse", "--short=9", "HEAD"]) else {
        return "unknown".to_string();
    };

    // Tracked changes only. An untracked file cannot reach the build without a
    // `mod` declaration somewhere, which is itself a tracked change — so
    // `diff` answers the question `status` would, without walking the tree.
    let dirty = Command::new("git")
        .args(["diff", "--quiet", "HEAD", "--"])
        .status()
        .map(|status| !status.success())
        .unwrap_or(false);

    if dirty {
        format!("{short}-dirty")
    } else {
        short
    }
}

fn git(args: &[&str]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?.trim().to_string();
    (!text.is_empty()).then_some(text)
}
