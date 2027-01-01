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

//! Bringing the virtual models up at startup: each file the data source
//! sections name is read, held to the model this server loads, and joined
//! with the sources that feed it. Whatever does not fit stops the start.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use orangu::datasource::SourceSection;
use orangu::gguf::GgufFile;
use orangu::virtual_model::{self, VirtualModel};

use crate::config::ServerConfiguration;
use crate::http::attach::{Feed, Virtual};

/// The virtual models `conf` serves on the model at `loaded`, whose name on
/// the API is `label` and whose header is `base`.
pub(crate) fn load(
    conf: &ServerConfiguration,
    loaded: &Path,
    label: &str,
    base: &GgufFile,
) -> Result<Vec<Arc<Virtual>>> {
    if let Some(named) = virtual_model::base_of(base) {
        bail!(
            "'{label}' is a virtual model, which is served beside its base model: start with \
             '{named}', and name '{label}' as the `model` of a [virtual:<kind>:<name>] section"
        );
    }
    if conf.data_sources.is_empty() {
        return Ok(Vec::new());
    }
    let found = assemble(&conf.models, &conf.data_sources, loaded, label, base)?;
    // The sources are asked on a runtime of their own: this runs before the
    // server has one.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("starting a runtime to check the data sources")?;
    found
        .into_iter()
        .map(|(model, sections)| {
            let mut sources = Vec::new();
            for section in sections {
                let provider = section
                    .build(&conf.api_data)
                    .and_then(|source| runtime.block_on(source.check()).map(|()| source))
                    .with_context(|| format!("[{}] for '{}'", section.header(), model.name))?;
                sources.push(Feed {
                    name: section.name.clone(),
                    kind: section.kind(),
                    provider,
                });
            }
            Ok(Arc::new(Virtual::new(model, sources)))
        })
        .collect()
}

/// A virtual model and its sections: by kind in the order its file names
/// them, and within a kind in the configuration's order.
type Assembled<'a> = (VirtualModel, Vec<&'a SourceSection>);

fn assemble<'a>(
    models: &Path,
    sections: &'a [SourceSection],
    loaded: &Path,
    label: &str,
    base: &GgufFile,
) -> Result<Vec<Assembled<'a>>> {
    let mut files: Vec<(PathBuf, Vec<&SourceSection>)> = Vec::new();
    for section in sections {
        let path = orangu::model_spec::resolve_show_target(models, section.configuration.model())
            .with_context(|| format!("[{}].model", section.header()))?;
        let path = canonical(&path);
        match files.iter_mut().find(|(file, _)| *file == path) {
            Some((_, of_file)) => of_file.push(section),
            None => files.push((path, vec![section])),
        }
    }
    let mut out: Vec<Assembled<'a>> = Vec::new();
    for (path, of_file) in files {
        let file = path.display();
        let model = VirtualModel::open(&path)?;
        let named = orangu::model_spec::resolve_show_target(models, &model.base_model)
            .with_context(|| format!("the base model of {file}"))?;
        if canonical(&named) != canonical(loaded) {
            bail!(
                "{file} runs on '{}' ({}), and this server loads '{label}' ({})",
                model.base_model,
                named.display(),
                loaded.display()
            );
        }
        virtual_model::check_base(base).with_context(|| format!("{file} on '{label}'"))?;
        if let Some(extra) = of_file
            .iter()
            .find(|section| model.sources.iter().all(|s| s.kind != section.kind()))
        {
            bail!(
                "[{}].model names {file}, which has no source '{}'",
                extra.header(),
                extra.kind()
            );
        }
        let mut ordered = Vec::new();
        for source in &model.sources {
            let before = ordered.len();
            ordered.extend(of_file.iter().filter(|s| s.kind() == source.kind));
            if ordered.len() == before {
                bail!(
                    "{file} reads the source '{0}', and no [virtual:{0}:<name>] section names it",
                    source.kind
                );
            }
        }
        if model.name == label || out.iter().any(|(other, _)| other.name == model.name) {
            bail!(
                "{file} is named '{}', as another model this server serves is",
                model.name
            );
        }
        out.push((model, ordered));
    }
    Ok(out)
}

/// The file itself: a model of the Hugging Face cache is a link to it.
fn canonical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use orangu::datasource::SourceConfiguration;
    use orangu::gguf::GgufValue;
    use orangu::gguf_write::write_raw;

    struct Models(tempfile::TempDir);

    impl Models {
        /// `base.gguf` and `other.gguf`, with a chat template when asked.
        fn new(template: bool) -> Self {
            let models = Self(tempfile::tempdir().unwrap());
            let string = |text: &str| GgufValue::String(text.to_string());
            let mut metadata = vec![("general.architecture".to_string(), string("llama"))];
            if template {
                metadata.push(("tokenizer.chat_template".to_string(), string("{{ x }}")));
            }
            for name in ["base.gguf", "other.gguf"] {
                write_raw(&models.path(name), &metadata, &[], 32, &|_, _, _| {}).unwrap();
            }
            models
        }

        fn path(&self, name: &str) -> PathBuf {
            self.0.path().join(name)
        }

        fn add(&self, file: &str, name: &str, base: &str, sources: &[&str]) {
            let sources: Vec<_> = sources
                .iter()
                .map(|source| serde_json::json!({"source": source}))
                .collect();
            let manifest =
                serde_json::json!({"name": name, "base_model": base, "sources": sources});
            VirtualModel::from_manifest(&manifest.to_string())
                .unwrap()
                .write(&self.path(file))
                .unwrap();
        }

        fn assemble<'a>(&self, sections: &'a [SourceSection]) -> Result<Vec<Assembled<'a>>> {
            let base = self.path("base.gguf");
            let header = GgufFile::open(&base).unwrap();
            super::assemble(self.0.path(), sections, &base, "base.gguf", &header)
        }

        fn refused(&self, sections: &[SourceSection]) -> String {
            format!("{:#}", self.assemble(sections).err().unwrap())
        }
    }

    fn directory(model: &str) -> SourceSection {
        named("directory:docs", model, "/srv")
    }

    fn named(name: &str, model: &str, path: &str) -> SourceSection {
        SourceSection {
            name: name.into(),
            configuration: SourceConfiguration::Directory {
                model: model.into(),
                path: path.into(),
                embeddings: None,
            },
        }
    }

    fn postgresql(model: &str) -> SourceSection {
        SourceSection {
            name: "postgresql:main".into(),
            configuration: SourceConfiguration::Postgresql {
                model: model.into(),
                url: "postgresql://r@db/x".into(),
                query: "SELECT".into(),
            },
        }
    }

    #[test]
    fn inventory_shows_the_manifest_name_alongside_the_file() {
        let models = Models::new(true);
        models.add("documents.gguf", "handbook", "base.gguf", &["directory"]);
        let files = orangu::model_spec::scan_models_dir(models.0.path()).unwrap();
        let groups = orangu::model_spec::group_models(&files);
        let support = crate::model_support(&groups);
        let (_, virtual_model) = groups
            .iter()
            .zip(support)
            .find(|(group, _)| group.representative_path == models.path("documents.gguf"))
            .unwrap();
        assert_eq!(virtual_model.cell(), "Virtual (base.gguf, model: handbook)");
    }

    #[test]
    fn sections_of_one_kind_feed_one_model_or_several() {
        let models = Models::new(true);
        models.add("a.gguf", "a", "base.gguf", &["postgresql", "directory"]);
        let sections = [
            named("directory:z", "a.gguf", "/z"),
            postgresql("a.gguf"),
            named("directory:b", "a.gguf", "/b"),
        ];
        let one = models.assemble(&sections).unwrap();
        assert_eq!(one[0].1, [&sections[1], &sections[0], &sections[2]]);

        models.add("c.gguf", "c", "base.gguf", &["directory"]);
        models.add("d.gguf", "d", "base.gguf", &["directory"]);
        let two = [
            named("directory:a", "c.gguf", "/z"),
            named("directory:b", "d.gguf", "/b"),
        ];
        assert_eq!(models.assemble(&two).unwrap().len(), 2);
    }

    #[test]
    fn two_sections_feed_one_model_or_two() {
        let models = Models::new(true);
        // Any spelling of the base, as long as it is the same file.
        let base = models.path("base.gguf").display().to_string();
        models.add("both.gguf", "both", &base, &["postgresql", "directory"]);
        let sections = [directory("both.gguf"), postgresql("both.gguf")];
        let one = models.assemble(&sections).unwrap();
        assert_eq!(one.len(), 1);
        // In the file's order, which is the priority.
        assert_eq!(one[0].1, [&sections[1], &sections[0]]);

        models.add("a.gguf", "a", "base.gguf", &["directory"]);
        models.add("b.gguf", "b", "base.gguf", &["postgresql"]);
        let sections = [directory("a.gguf"), postgresql("b.gguf")];
        assert_eq!(models.assemble(&sections).unwrap().len(), 2);
    }

    #[test]
    fn what_does_not_fit_together_is_refused() {
        let models = Models::new(true);
        models.add("other-base.gguf", "x", "other.gguf", &["directory"]);
        let other = models.refused(&[directory("other-base.gguf")]);
        assert!(other.contains("runs on 'other.gguf'"), "{other}");
        models.add("gone-base.gguf", "x", "gone.gguf", &["directory"]);
        let gone = models.refused(&[directory("gone-base.gguf")]);
        assert!(gone.contains("gone.gguf"), "{gone}");
        assert!(
            models
                .refused(&[directory("no.gguf")])
                .contains("[virtual:directory:docs].model")
        );
        assert!(
            models
                .refused(&[directory("base.gguf")])
                .contains("not a virtual model")
        );

        models.add(
            "both.gguf",
            "both",
            "base.gguf",
            &["directory", "postgresql"],
        );
        let half = models.refused(&[directory("both.gguf")]);
        assert!(
            half.contains("no [virtual:postgresql:<name>] section"),
            "{half}"
        );
        models.add("one.gguf", "one", "base.gguf", &["directory"]);
        let extra = models.refused(&[directory("one.gguf"), postgresql("one.gguf")]);
        assert!(extra.contains("no source 'postgresql'"), "{extra}");

        models.add("taken.gguf", "base.gguf", "base.gguf", &["directory"]);
        let taken = models.refused(&[directory("taken.gguf")]);
        assert!(taken.contains("another model"), "{taken}");
        models.add("a.gguf", "same", "base.gguf", &["directory"]);
        models.add("b.gguf", "same", "base.gguf", &["postgresql"]);
        let same = models.refused(&[directory("a.gguf"), postgresql("b.gguf")]);
        assert!(same.contains("another model"), "{same}");
    }

    #[test]
    fn a_base_without_a_chat_template_is_refused() {
        let models = Models::new(false);
        models.add("v.gguf", "v", "base.gguf", &["directory"]);
        let error = models.refused(&[directory("v.gguf")]);
        assert!(error.contains("no chat template"), "{error}");
    }
}
