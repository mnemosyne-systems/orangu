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

//! Virtual models: a GGUF without weights that names a base model and the
//! data sources attached to each request served under its name.
//!
//! The file declares and the server grants. It holds the base model, the
//! kinds of source and how much of each a prompt may take; paths, SQL and
//! credentials are the server's configuration alone, so a file from somebody
//! else reaches nothing its server was not already set up to read.

use std::path::Path;

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::gguf::{GgufFile, GgufValue};

/// `general.architecture` of a virtual model.
pub const ARCHITECTURE: &str = "orangu-virtual";

/// The `orangu.virtual.version` this build reads and writes.
pub const VERSION: u64 = 1;

/// The prompt tokens passages may take when the file does not say.
pub const DEFAULT_MAX_TOKENS: u32 = 2048;

/// The passages each section of a source may return when the file does not say.
pub const DEFAULT_LIMIT: u32 = 5;

const KEY_VERSION: &str = "orangu.virtual.version";
const KEY_BASE_MODEL: &str = "orangu.virtual.base_model";
const KEY_INSTRUCTIONS: &str = "orangu.virtual.instructions";
const KEY_MAX_TOKENS: &str = "orangu.virtual.max_tokens";
const KEY_SOURCES: &str = "orangu.virtual.sources";

/// The kinds of data source a virtual model may name, each configured by the
/// `orangu-server.conf` sections `[virtual:<kind>:<name>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceKind {
    Directory,
    Postgresql,
    Mcp,
    Prometheus,
}

impl SourceKind {
    pub const ALL: [SourceKind; 4] = [
        SourceKind::Directory,
        SourceKind::Postgresql,
        SourceKind::Mcp,
        SourceKind::Prometheus,
    ];

    /// The name in the file, and the second part of its configuration sections' headers.
    pub fn name(self) -> &'static str {
        match self {
            SourceKind::Directory => "directory",
            SourceKind::Postgresql => "postgresql",
            SourceKind::Mcp => "mcp",
            SourceKind::Prometheus => "prometheus",
        }
    }

    pub fn parse(name: &str) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| kind.name() == name)
            .with_context(|| {
                let known: Vec<&str> = Self::ALL.iter().map(|kind| kind.name()).collect();
                format!(
                    "unknown data source '{name}' (this build has {})",
                    known.join(", ")
                )
            })
    }
}

impl std::fmt::Display for SourceKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// One source a virtual model reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualSource {
    pub kind: SourceKind,
    /// The most passages a request takes from each section of the kind.
    pub limit: u32,
}

/// What a virtual model's file says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VirtualModel {
    /// The name a client sends as `model`.
    pub name: String,
    /// The model it runs on, in any spelling a server start takes.
    pub base_model: String,
    /// Added to the system message of every request.
    pub instructions: Option<String>,
    /// The most prompt tokens the passages of one message may take.
    pub max_tokens: u32,
    /// Highest priority first.
    pub sources: Vec<VirtualSource>,
}

/// The manifest `orangu-gguf --virtual` reads.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    name: String,
    base_model: String,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default = "default_max_tokens")]
    max_tokens: u32,
    sources: Vec<ManifestSource>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestSource {
    source: String,
    #[serde(default = "default_limit")]
    limit: u32,
}

fn default_max_tokens() -> u32 {
    DEFAULT_MAX_TOKENS
}

fn default_limit() -> u32 {
    DEFAULT_LIMIT
}

/// Whether a file is a virtual model, whatever else is right or wrong with it.
pub fn is_virtual(gguf: &GgufFile) -> bool {
    text(gguf, "general.architecture") == Some(ARCHITECTURE)
}

/// The base model a virtual file names, for a listing. `None` for any other
/// file.
pub fn base_of(gguf: &GgufFile) -> Option<&str> {
    is_virtual(gguf).then(|| text(gguf, KEY_BASE_MODEL).unwrap_or("unknown"))
}

/// Refuses a base no virtual model can run on: one that is virtual itself,
/// and one without a chat template, which has no message to attach to.
pub fn check_base(gguf: &GgufFile) -> Result<()> {
    if is_virtual(gguf) {
        bail!("the base model is itself a virtual model");
    }
    if text(gguf, "tokenizer.chat_template").is_none_or(|template| template.trim().is_empty()) {
        bail!("the base model has no chat template, so it cannot serve a virtual model");
    }
    Ok(())
}

impl VirtualModel {
    /// The virtual model a manifest describes.
    pub fn from_manifest(manifest: &str) -> Result<Self> {
        let manifest: Manifest = serde_json::from_str(manifest)?;
        let sources = manifest
            .sources
            .into_iter()
            .map(|source| {
                Ok(VirtualSource {
                    kind: SourceKind::parse(source.source.trim())?,
                    limit: source.limit,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self {
            name: manifest.name.trim().to_string(),
            base_model: manifest.base_model.trim().to_string(),
            instructions: manifest.instructions,
            max_tokens: manifest.max_tokens,
            sources,
        }
        .checked()
    }

    /// Reads and checks a virtual model's file.
    pub fn open(path: &Path) -> Result<Self> {
        let gguf = GgufFile::open(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_gguf(&gguf).with_context(|| format!("virtual model {}", path.display()))
    }

    /// The virtual model an opened file describes.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        if !is_virtual(gguf) {
            bail!(
                "not a virtual model: general.architecture is '{}', not '{ARCHITECTURE}'",
                text(gguf, "general.architecture").unwrap_or("unset")
            );
        }
        if !gguf.tensors.is_empty() {
            bail!(
                "a virtual model has no tensors, and this file has {}",
                gguf.tensors.len()
            );
        }
        match value(gguf, KEY_VERSION).and_then(GgufValue::as_u64) {
            Some(VERSION) => {}
            Some(other) => {
                bail!("{KEY_VERSION} is {other}, and this build reads version {VERSION}")
            }
            None => bail!("{KEY_VERSION} is not set"),
        }
        let required = |key: &str| {
            text(gguf, key)
                .map(|value| value.trim().to_string())
                .with_context(|| format!("{key} is not set"))
        };
        let Some(GgufValue::Array(names)) = value(gguf, KEY_SOURCES) else {
            bail!("{KEY_SOURCES} is not set");
        };
        let sources = names
            .iter()
            .map(|name| {
                let GgufValue::String(name) = name else {
                    bail!("{KEY_SOURCES} must be an array of strings");
                };
                let kind = SourceKind::parse(name)?;
                Ok(VirtualSource {
                    kind,
                    limit: number(gguf, &limit_key(kind), DEFAULT_LIMIT)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Self {
            name: required("general.name")?,
            base_model: required(KEY_BASE_MODEL)?,
            instructions: text(gguf, KEY_INSTRUCTIONS).map(str::to_string),
            max_tokens: number(gguf, KEY_MAX_TOKENS, DEFAULT_MAX_TOKENS)?,
            sources,
        }
        .checked()
    }

    /// Writes the file. It has metadata and nothing else.
    pub fn write(&self, path: &Path) -> Result<()> {
        crate::gguf_write::write_raw(path, &self.metadata(), &[], 32, &|_, _, _| {})?;
        Ok(())
    }

    fn metadata(&self) -> Vec<(String, GgufValue)> {
        let string = |value: &str| GgufValue::String(value.to_string());
        let mut metadata = vec![
            ("general.architecture".to_string(), string(ARCHITECTURE)),
            ("general.name".to_string(), string(&self.name)),
            (KEY_VERSION.to_string(), GgufValue::U32(VERSION as u32)),
            (KEY_BASE_MODEL.to_string(), string(&self.base_model)),
        ];
        if let Some(instructions) = &self.instructions {
            metadata.push((KEY_INSTRUCTIONS.to_string(), string(instructions)));
        }
        metadata.push((KEY_MAX_TOKENS.to_string(), GgufValue::U32(self.max_tokens)));
        metadata.push((
            KEY_SOURCES.to_string(),
            GgufValue::Array(
                self.sources
                    .iter()
                    .map(|source| string(source.kind.name()))
                    .collect(),
            ),
        ));
        for source in &self.sources {
            metadata.push((limit_key(source.kind), GgufValue::U32(source.limit)));
        }
        metadata
    }

    /// The rules a manifest and a file share.
    fn checked(mut self) -> Result<Self> {
        if self.name.is_empty() {
            bail!("a virtual model needs a name");
        }
        if self.name.chars().any(char::is_control) {
            bail!("a virtual model's name cannot contain control characters");
        }
        if self.base_model.is_empty() {
            bail!("a virtual model needs a base model");
        }
        if self.max_tokens == 0 {
            bail!("max_tokens must be at least 1");
        }
        if self.sources.is_empty() {
            bail!("a virtual model needs at least one data source");
        }
        for (at, source) in self.sources.iter().enumerate() {
            if source.limit == 0 {
                bail!("the limit of source '{}' must be at least 1", source.kind);
            }
            if self.sources[..at].iter().any(|s| s.kind == source.kind) {
                bail!("the source '{}' is named twice", source.kind);
            }
        }
        self.instructions = self
            .instructions
            .map(|text| text.trim().to_string())
            .filter(|text| !text.is_empty());
        Ok(self)
    }
}

fn limit_key(kind: SourceKind) -> String {
    format!("orangu.virtual.source.{kind}.limit")
}

fn value<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a GgufValue> {
    gguf.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn text<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a str> {
    match value(gguf, key) {
        Some(GgufValue::String(text)) => Some(text),
        _ => None,
    }
}

/// A count, or `default` when the file leaves it out.
fn number(gguf: &GgufFile, key: &str, default: u32) -> Result<u32> {
    match value(gguf, key) {
        None => Ok(default),
        Some(value) => value
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .with_context(|| format!("{key} is not a count")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_write::{RawTensor, write_raw};

    fn handbook() -> VirtualModel {
        VirtualModel::from_manifest(
            r#"{"name": "handbook", "base_model": "user/base:Q4_K_M",
                "instructions": "Answer from the handbook.", "max_tokens": 1024,
                "sources": [{"source": "directory", "limit": 4}, {"source": "postgresql"}]}"#,
        )
        .unwrap()
    }

    /// `handbook`'s file with its metadata changed by `edit`, read back.
    fn reread(edit: impl FnOnce(&mut Vec<(String, GgufValue)>)) -> Result<VirtualModel> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.gguf");
        let mut metadata = handbook().metadata();
        edit(&mut metadata);
        write_raw(&path, &metadata, &[], 32, &|_, _, _| {}).unwrap();
        VirtualModel::open(&path)
    }

    fn set(metadata: &mut Vec<(String, GgufValue)>, key: &str, value: GgufValue) {
        metadata.retain(|(k, _)| k != key);
        metadata.push((key.to_string(), value));
    }

    fn refused(edit: impl FnOnce(&mut Vec<(String, GgufValue)>)) -> String {
        format!("{:#}", reread(edit).unwrap_err())
    }

    fn strings(names: &[&str]) -> GgufValue {
        GgufValue::Array(
            names
                .iter()
                .map(|n| GgufValue::String(n.to_string()))
                .collect(),
        )
    }

    #[test]
    fn a_written_file_reads_back_the_same() {
        let read = reread(|_| {}).unwrap();
        assert_eq!(read, handbook());
        assert_eq!(read.sources[1].limit, DEFAULT_LIMIT);
    }

    #[test]
    fn optional_keys_have_defaults() {
        let read = reread(|m| {
            m.retain(|(k, _)| {
                !k.ends_with(".limit") && k != KEY_MAX_TOKENS && k != KEY_INSTRUCTIONS
            })
        })
        .unwrap();
        assert_eq!(read.max_tokens, DEFAULT_MAX_TOKENS);
        assert_eq!(read.instructions, None);
        assert!(read.sources.iter().all(|s| s.limit == DEFAULT_LIMIT));
    }

    #[test]
    fn an_unknown_or_missing_version_is_refused() {
        let error = refused(|m| set(m, KEY_VERSION, GgufValue::U32(2)));
        assert!(error.contains("version 1"), "{error}");
        assert!(refused(|m| m.retain(|(k, _)| k != KEY_VERSION)).contains(KEY_VERSION));
    }

    #[test]
    fn another_architecture_is_refused() {
        let llama = GgufValue::String("llama".to_string());
        let error = refused(|m| set(m, "general.architecture", llama));
        assert!(error.contains("'llama'"), "{error}");
    }

    #[test]
    fn duplicate_missing_and_unknown_sources_are_refused() {
        let twice = refused(|m| set(m, KEY_SOURCES, strings(&["directory", "directory"])));
        assert!(twice.contains("named twice"), "{twice}");
        let none = refused(|m| set(m, KEY_SOURCES, strings(&[])));
        assert!(none.contains("at least one"), "{none}");
        assert!(refused(|m| m.retain(|(k, _)| k != KEY_SOURCES)).contains(KEY_SOURCES));
        let unknown = refused(|m| set(m, KEY_SOURCES, strings(&["mongodb"])));
        assert!(unknown.contains("mongodb"), "{unknown}");
    }

    #[test]
    fn a_file_without_name_base_or_room_is_refused() {
        for key in ["general.name", KEY_BASE_MODEL] {
            assert!(refused(|m| m.retain(|(k, _)| k != key)).contains(key));
        }
        let zero = || GgufValue::U32(0);
        assert!(refused(|m| set(m, KEY_MAX_TOKENS, zero())).contains("max_tokens"));
        let limit = limit_key(SourceKind::Directory);
        assert!(refused(|m| set(m, &limit, zero())).contains("limit"));
        let negative = refused(|m| set(m, &limit, GgufValue::I32(-1)));
        assert!(negative.contains("not a count"), "{negative}");
    }

    #[test]
    fn a_file_with_tensors_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.gguf");
        let bytes = [0u8; 16];
        let tensor = RawTensor {
            name: "output.weight",
            dims: &[4],
            ggml_type: 0,
            bytes: &bytes,
        };
        write_raw(&path, &handbook().metadata(), &[tensor], 32, &|_, _, _| {}).unwrap();
        let error = format!("{:#}", VirtualModel::open(&path).unwrap_err());
        assert!(error.contains("no tensors"), "{error}");
    }

    #[test]
    fn a_base_is_a_model_with_a_chat_template() {
        let base = |metadata: Vec<(&str, &str)>| GgufFile {
            version: 3,
            metadata: metadata
                .into_iter()
                .map(|(k, v)| (k.to_string(), GgufValue::String(v.to_string())))
                .collect(),
            tensors: Vec::new(),
            alignment: 32,
            data_offset: 0,
        };
        let template = ("tokenizer.chat_template", "{{ messages }}");
        assert!(check_base(&base(vec![("general.architecture", "llama"), template])).is_ok());
        let bare = check_base(&base(vec![("general.architecture", "llama")]));
        assert!(bare.unwrap_err().to_string().contains("chat template"));
        let nested = check_base(&base(vec![
            ("general.architecture", ARCHITECTURE),
            template,
        ]));
        assert!(nested.unwrap_err().to_string().contains("itself a virtual"));
    }

    #[test]
    fn a_manifest_with_an_unknown_field_is_refused() {
        let error = VirtualModel::from_manifest(
            r#"{"name": "n", "base_model": "b", "sources": [{"source": "directory", "path": "/"}]}"#,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("path"), "{error}");
    }
}
