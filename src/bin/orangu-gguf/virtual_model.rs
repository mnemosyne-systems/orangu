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

//! `--virtual`: a manifest written as a virtual model's file.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use orangu::gguf::GgufFile;
use orangu::virtual_model::{self, VirtualModel};

/// Writes what `manifest` describes to `output`, which `replace` is asked about
/// when it is there already.
pub fn write(
    manifest: &Path,
    output: Option<&Path>,
    replace: impl FnOnce(&Path) -> Result<bool>,
) -> Result<()> {
    let output = output.context("--virtual needs -o FILE")?;
    let text = std::fs::read_to_string(manifest)
        .with_context(|| format!("reading {}", manifest.display()))?;
    let model = VirtualModel::from_manifest(&text)
        .with_context(|| format!("manifest {}", manifest.display()))?;
    match crate::listed(Path::new(&model.base_model)) {
        Ok(base) => {
            check(&model, &base, output)?;
            println!("base        {}", base.display());
        }
        // The file is made for a server, which may be another machine.
        Err(err) => eprintln!(
            "warning: the base model '{}' is not on this machine, so it is not checked: {err:#}",
            model.base_model
        ),
    }
    if output.exists() && !replace(output)? {
        bail!(
            "{} exists and is kept; --force replaces it",
            output.display()
        );
    }
    model.write(output)?;
    println!("wrote       {} ('{}')", output.display(), model.name);
    Ok(())
}

fn check(model: &VirtualModel, base: &Path, output: &Path) -> Result<()> {
    let canonical = |path: &Path| -> Option<PathBuf> { std::fs::canonicalize(path).ok() };
    if canonical(output).is_some_and(|output| Some(output) == canonical(base)) {
        bail!("-o names the base model itself");
    }
    let gguf = GgufFile::open(base).with_context(|| format!("reading {}", base.display()))?;
    virtual_model::check_base(&gguf).with_context(|| format!("base model '{}'", model.base_model))
}

#[cfg(test)]
mod tests {
    use super::*;
    use orangu::gguf::GgufValue;

    #[test]
    fn a_manifest_is_written_and_its_base_checked() {
        let dir = tempfile::tempdir().unwrap();
        let path = |name: &str| dir.path().join(name);
        let base = |name: &str, keys: &[&str]| {
            let metadata: Vec<_> = keys
                .iter()
                .map(|k| (k.to_string(), GgufValue::String("llama".into())))
                .collect();
            orangu::gguf_write::write_raw(&path(name), &metadata, &[], 32, &|_, _, _| {}).unwrap();
        };
        base(
            "chat.gguf",
            &["general.architecture", "tokenizer.chat_template"],
        );
        base("bare.gguf", &["general.architecture"]);
        let make = |base: &Path, out: &Path| {
            let manifest = serde_json::json!({"name": "v", "base_model": base,
                                              "sources": [{"source": "directory"}]});
            std::fs::write(path("v.json"), manifest.to_string()).unwrap();
            write(&path("v.json"), Some(out), |_| unreachable!())
        };
        make(&path("chat.gguf"), &path("v.gguf")).unwrap();
        assert_eq!(VirtualModel::open(&path("v.gguf")).unwrap().name, "v");
        let bare = make(&path("bare.gguf"), &path("no.gguf")).unwrap_err();
        assert!(format!("{bare:#}").contains("chat template"));
        assert!(!path("no.gguf").exists());
        assert!(make(&path("v.gguf"), &path("no.gguf")).is_err());
        assert!(make(&path("chat.gguf"), &path("chat.gguf")).is_err());
        // Not on this machine: written with a warning.
        make(&path("elsewhere.gguf"), &path("w.gguf")).unwrap();
        assert!(path("w.gguf").exists());
        // What is there is replaced only when that is wanted.
        std::fs::write(path("w.gguf"), "a model").unwrap();
        let again = |yes| write(&path("v.json"), Some(&path("w.gguf")), |_| Ok(yes));
        assert!(again(false).unwrap_err().to_string().contains("--force"));
        assert_eq!(std::fs::read(path("w.gguf")).unwrap(), b"a model");
        again(true).unwrap();
        assert_eq!(VirtualModel::open(&path("w.gguf")).unwrap().name, "v");
    }
}
