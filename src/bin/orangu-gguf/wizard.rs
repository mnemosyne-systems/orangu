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

//! Interactive training manifests; terminal help belongs in the manual.

mod licenses;
pub(super) mod ui;

use crate::manifest::{Permission, permission};
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::{
    fs::{self, OpenOptions},
    io::{self, IsTerminal, Write},
    path::{Path, PathBuf},
};
use ui::Questions;

#[derive(Default)]
pub struct Options {
    pub preset: Option<&'static str>,
    pub directory: Option<PathBuf>,
}

pub fn run(
    path: &Path,
    options: Options,
    prepare: impl FnOnce(&mut Value) -> Result<()>,
) -> Result<()> {
    let tools = orangu::tools::ToolExecutor::new(Path::new("."))
        .definitions()
        .into_iter()
        .map(|tool| tool.function.name)
        .collect::<Vec<_>>();
    if io::stdin().is_terminal() && io::stdout().is_terminal() {
        interact_options(
            path,
            &mut ui::Terminal,
            &tools,
            licenses::detect,
            prepare,
            options,
        )
    } else {
        let mut questions = ui::Lines {
            input: io::stdin().lock(),
            output: io::stdout().lock(),
        };
        interact_options(
            path,
            &mut questions,
            &tools,
            licenses::detect,
            prepare,
            options,
        )
    }
}

fn interact_options(
    path: &Path,
    questions: &mut impl Questions,
    tools: &[String],
    detect: impl Fn(&str) -> Option<String>,
    prepare: impl FnOnce(&mut Value) -> Result<()>,
    mut options: Options,
) -> Result<()> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml") || ext.eq_ignore_ascii_case("yml"))
    {
        bail!("the wizard writes YAML: choose a .yaml or .yml file");
    }
    match fs::symlink_metadata(path) {
        Ok(_) => bail!(
            "{} already exists; choose a new manifest file",
            path.display()
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("checking the manifest destination"),
    }
    if options.preset.is_some() {
        let directory = options.directory.unwrap_or(std::env::current_dir()?);
        if !directory.is_dir() {
            bail!("{} is not a source directory", directory.display());
        }
        let directory = directory.canonicalize()?;
        directory
            .to_str()
            .context("the source directory is not a UTF-8 path")?;
        options.directory = Some(directory);
    }
    let mut value = if options.preset.is_none() {
        collect(questions, tools, detect)?
    } else {
        collect_options(questions, tools, detect, &options)?
    };
    prepare(&mut value).context("validating the generated training manifest")?;
    let yaml = render(&value)?;
    questions.note(&format!("\n{}:\n{yaml}", path.display()))?;
    let save = questions.text("Save? y/N", "n", &[])?;
    if !matches!(save.to_ascii_lowercase().as_str(), "y" | "yes") {
        questions.note("Cancelled; no file written.")?;
        return Ok(());
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    let written = file.write_all(yaml.as_bytes()).and_then(|()| file.flush());
    drop(file);
    if let Err(error) = written {
        let _ = fs::remove_file(path);
        return Err(error).with_context(|| format!("writing {}", path.display()));
    }
    questions.note(&format!("Saved {}.", path.display()))?;
    Ok(())
}

pub(super) fn collect(
    questions: &mut impl Questions,
    tools: &[String],
    detect: impl Fn(&str) -> Option<String>,
) -> Result<Value> {
    collect_options(questions, tools, detect, &Options::default())
}

fn collect_options(
    questions: &mut impl Questions,
    tools: &[String],
    detect: impl Fn(&str) -> Option<String>,
    options: &Options,
) -> Result<Value> {
    let mut value = match options.preset {
        Some(preset) => json!({"training_size":preset,"mtp":false}),
        None => primary(questions)?,
    };
    let name = questions.text("Model name", "my-model", &[])?;
    let init = questions.text("Base GGUF (blank for a new model)", "", &[])?;
    value["name"] = name.into();
    if init.is_empty() {
        value["architecture"] = choice(
            questions,
            "Architecture",
            &["qwen4exp", "qwen35moe"],
            "qwen4exp",
        )?
        .into();

        value["context_size"] = choice(
            questions,
            "Context size",
            &["32k", "64k", "128k", "256k", "512k", "1M"],
            "256k",
        )?
        .into();
    } else {
        value.as_object_mut().unwrap().remove("moe");
        value.as_object_mut().unwrap().remove("training_size");
        questions.note("Using the base model's shape.")?;
        value["init"] = init.into();
        // Existing models supply their own shape and tokenizer. Adapt them
        // with the LoRA settings the manifest reader already defaults.
        value["lora"] = json!({});
        let mut conversations = Vec::new();
        loop {
            let path = questions.text("Conversation JSONL (blank finishes)", "", &[])?;
            if path.is_empty() {
                break;
            }
            if !conversations.contains(&path) {
                conversations.push(path);
            }
        }
        if !conversations.is_empty() {
            value["conversations"] = json!(conversations);
            value["tools"] = json!(questions.checklist(tools)?);
        }
    }
    value["quantization"] = choice(
        questions,
        "Weight format",
        &["bf16", "f16", "f32", "q8_0", "q6_k", "q4_k_m"],
        "bf16",
    )?
    .into();
    let suggestions = licenses::PROJECTS
        .iter()
        .map(|(url, _)| url.to_string())
        .collect::<Vec<_>>();
    let mut repositories: Vec<Value> = Vec::new();
    let mut initial = options
        .directory
        .as_ref()
        .map(|path| path.to_string_lossy().into_owned());
    loop {
        let source = match initial.take() {
            Some(path) => {
                questions.note(&format!("Source: {path}"))?;
                path
            }
            None => questions.text("Source (blank finishes)", "", &suggestions)?,
        };
        if source.is_empty() {
            if repositories.is_empty() && value.get("conversations").is_none() {
                questions.note("Add at least one source.")?;
                continue;
            }
            break;
        }
        if repositories.iter().any(|repo| repo["url"] == source) {
            questions.note("That source is already listed.")?;
            continue;
        }
        let detected =
            detect(&source).filter(|license| permission(license) == Permission::Approved);
        if let Some(license) = &detected {
            questions.note(&format!("Suggested licence: {license}"))?;
        }
        let mut choices = licenses::COMMON
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();
        if let Some(license) = &detected
            && !choices.contains(license)
        {
            choices.insert(choices.len() - 1, license.clone());
        }
        let selected = questions.select(
            "Source licence",
            &choices,
            detected.as_deref().unwrap_or("Type"),
        )?;
        let license = if selected == "Type" {
            loop {
                let typed = questions.text("SPDX licence", "", &[])?;
                if permission(&typed) == Permission::Approved {
                    break typed;
                }
                questions.note("Enter one OSI-approved SPDX identifier.")?;
            }
        } else {
            selected
        };
        repositories.push(json!({"url":source,"license":license}));
    }
    value["repositories"] = json!(repositories);
    Ok(value)
}

fn primary(questions: &mut impl Questions) -> Result<Value> {
    let (total, count) = loop {
        let value = questions.text("Training size", "1b", &[])?;
        if let Some(size) = crate::sizing::Asked::parse(&value)
            && size.active.is_none()
            && size.total <= 27_000_000_000_000
        {
            break (value, size.total);
        }
        questions.note("Enter a total size such as 1B or 3B, up to 27T.")?;
    };
    let active = loop {
        let value = questions.text("Active size", "0", &[])?;
        if value == "0" {
            break None;
        }
        if let Some(size) = crate::sizing::Asked::parse(&value)
            && size.active.is_none()
            && size.total <= 854_000_000_000
            && size.total < count
        {
            break Some(value);
        }
        questions.note(
            "Enter 0 for automatic sizing, or a size up to 854B and smaller than the total.",
        )?;
    };
    let size = active.map_or_else(|| total.clone(), |active| format!("{total}-A{active}"));
    let min_experts = crate::model4::size_named(&size).map_or(2, |preset| preset.experts_used);
    let experts = loop {
        let value = questions.text("Mixture of Experts", "0", &[])?;
        if let Ok(number) = value.parse::<usize>()
            && (number == 0 || (min_experts..=crate::moe::MOST_EXPERTS).contains(&number))
        {
            break number;
        }
        questions.note(&format!(
            "Enter 0 for automatic sizing, or {min_experts}..{} experts.",
            crate::moe::MOST_EXPERTS
        ))?;
    };
    let mtp = loop {
        let value = questions.text("Multi-Token Prediction", "No", &["No".into(), "Yes".into()])?;
        match value.to_ascii_lowercase().as_str() {
            "no" | "n" => break false,
            "yes" | "y" => break true,
            _ => questions.note("Choose Yes or No.")?,
        }
    };
    let mut value = json!({"training_size":size,"mtp":mtp});
    if experts > 0 {
        value["moe"] = json!({"experts":experts});
    }
    Ok(value)
}

#[cfg(test)]
fn interact(
    path: &Path,
    questions: &mut impl Questions,
    tools: &[String],
    detect: impl Fn(&str) -> Option<String>,
    prepare: impl FnOnce(&mut Value) -> Result<()>,
) -> Result<()> {
    interact_options(path, questions, tools, detect, prepare, Options::default())
}

fn choice(
    questions: &mut impl Questions,
    label: &str,
    choices: &[&str],
    default: &str,
) -> Result<String> {
    questions.select(
        label,
        &choices.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
        default,
    )
}

/// Serialize each area with its explanation. Values always pass through
/// serde, including paths and strings that look like YAML syntax.
pub(super) fn render(value: &Value) -> Result<String> {
    let sections: &[(&str, &[&str])] = &[
        (
            "Model identity. Source licences are declared separately below.",
            &["name", "license", "description"],
        ),
        (
            "Existing model and conversations; tools are offered to conversations without their own list.",
            &["init", "conversations", "tools", "lora"],
        ),
        (
            "Model shape, vocabulary and exported weight format.",
            &[
                "architecture",
                "training_size",
                "moe",
                "mtp",
                "context_size",
                "vocab_size",
                "quantization",
            ],
        ),
        (
            "Training schedule. Without steps, epochs determines the number of optimizer steps.",
            &[
                "sequence_length",
                "batch",
                "steps",
                "epochs",
                "learning_rate",
                "seed",
            ],
        ),
        (
            "Seconds between progress lines, and steps between validation passes and\n# between checkpoints.",
            &["log_every", "eval_every", "checkpoint_every"],
        ),
        (
            "Training sources and corpus preparation. Licences are declarations, not audits.",
            &[
                "repositories",
                "wikipedia",
                "exclude",
                "near_duplicates",
                "mixture",
                "jobs",
                "max_file_size",
                "tokenizer_sample",
                "allow_any_license",
                "chat_template",
            ],
        ),
        (
            "Training state and restart settings. Omitted paths use the normal training defaults.",
            &[
                "state",
                "moments",
                "work_dir",
                "output",
                "resume",
                "export_only",
                "offline",
                "rebuild",
                "calibration",
            ],
        ),
    ];
    let mut remaining = value
        .as_object()
        .context("the manifest must be an object")?
        .clone();
    let mut yaml = String::new();
    for (comment, keys) in sections {
        if !keys.iter().any(|key| remaining.contains_key(*key)) {
            continue;
        }
        yaml.push_str(&format!("# {comment}\n"));
        for key in *keys {
            if let Some(value) = remaining.remove(*key) {
                yaml.push_str(&serde_yaml::to_string(&json!({*key:value}))?);
            }
        }
        yaml.push('\n');
    }
    if !remaining.is_empty() {
        yaml.push_str(&serde_yaml::to_string(&remaining)?);
    }
    Ok(yaml)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn primary_questions_build_a_custom_active_moe_mtp_model() {
        let mut ui = questions("3B\n1B\n16\nYes\n");
        let value = primary(&mut ui).unwrap();
        assert_eq!(value["training_size"], "3B-A1B");
        assert_eq!(value["moe"]["experts"], 16);
        assert_eq!(value["mtp"], true);
        let output = String::from_utf8(ui.output).unwrap();
        assert!(output.find("Training size").unwrap() < output.find("Active size").unwrap());
        assert!(output.find("Active size").unwrap() < output.find("Mixture of Experts").unwrap());
        assert!(
            output.find("Mixture of Experts").unwrap()
                < output.find("Multi-Token Prediction").unwrap()
        );
    }
    #[test]
    fn size_limits_bad_experts_and_bad_mtp_are_reprompted() {
        let mut ui = questions("28T\n27T\n855B\n854B\n1\n513\n8\nmaybe\nNo\n");
        let value = primary(&mut ui).unwrap();
        assert_eq!(value["training_size"], "27T-A854B");
        assert_eq!(value["moe"]["experts"], 8);
        assert_eq!(value["mtp"], false);
        let value = primary(&mut questions("\n\n\n\n")).unwrap();
        assert_eq!(value["training_size"], "1b");
        assert!(value.get("moe").is_none());
    }
    #[test]
    fn active_size_equal_to_total_is_reprompted() {
        let mut ui = questions("1B\n1B\n500M\n0\nNo\n");
        let value = primary(&mut ui).unwrap();
        assert_eq!(value["training_size"], "1B-A500M");
    }
    #[test]
    fn experts_below_preset_used_count_is_reprompted() {
        let mut ui = questions("1b\n0\n2\n3\n4\nNo\n");
        let value = primary(&mut ui).unwrap();
        assert_eq!(value["training_size"], "1b");
        assert_eq!(value["moe"]["experts"], 4);
        let output = String::from_utf8(ui.output).unwrap();
        assert!(output.contains("4..512 experts"), "{output}");
    }
    #[test]
    fn trial_presets_use_a_canonical_directory_without_walking_or_training_it() {
        let directory = tempfile::tempdir().unwrap();
        fs::create_dir(directory.path().join("nested")).unwrap();
        fs::write(directory.path().join("nested/code.rs"), "fn main() {}\n").unwrap();
        for preset in ["tiny", "smoke"] {
            let path = directory.path().join(format!("{preset}.yaml"));
            let options = Options {
                preset: Some(preset),
                directory: Some(directory.path().to_path_buf()),
            };
            interact_options(
                &path,
                &mut questions("\n\n\n\n\nMIT\n\ny\n"),
                &[],
                |_| None,
                prepare,
                options,
            )
            .unwrap();
            let value: Value = serde_yaml::from_str(&fs::read_to_string(path).unwrap()).unwrap();
            assert_eq!(value["training_size"], preset);
            assert_eq!(
                value["repositories"][0]["url"],
                directory
                    .path()
                    .canonicalize()
                    .unwrap()
                    .to_string_lossy()
                    .as_ref()
            );
            assert!(directory.path().join("nested/code.rs").exists());
        }
    }
    const DEFAULTS: &str = "\n\n\n\n\n\n\n\n\n./my corpus\nMIT\n\n";

    fn questions(input: &str) -> ui::Lines<&[u8], Vec<u8>> {
        ui::Lines {
            input: input.as_bytes(),
            output: Vec::new(),
        }
    }
    fn prepare(value: &mut Value) -> Result<()> {
        value["log_every"] = 60.into();
        value["eval_every"] = 200.into();
        value["checkpoint_every"] = 200.into();
        Ok(())
    }
    #[test]
    fn defaults_use_256k_and_offered_contexts_extend_to_1m() {
        let value = collect(&mut questions(DEFAULTS), &[], |_| None).unwrap();
        assert_eq!(value["context_size"], "256k");
        assert_eq!(value["training_size"], "1b");
        assert_eq!(value["mtp"], false);
        let value = collect(
            &mut questions("\n\n\n\n\n\n\n1M\n\n./data\nMIT\n\n"),
            &[],
            |_| None,
        )
        .unwrap();
        assert_eq!(value["context_size"], "1M");
    }
    #[test]
    fn detected_licences_are_preselected_but_can_be_overridden() {
        let mut ui = questions("\n\n\n\n\n\n\n\n\nhttps://github.com/git/git\n\n\n");
        let value = collect(&mut ui, &[], |_| Some("GPL-2.0-only".into())).unwrap();
        assert_eq!(value["repositories"][0]["license"], "GPL-2.0-only");
        let value = collect(
            &mut questions("\n\n\n\n\n\n\n\n\n./data\nApache-2.0\n\n"),
            &[],
            |_| Some("MIT".into()),
        )
        .unwrap();
        assert_eq!(value["repositories"][0]["license"], "Apache-2.0");
    }
    #[test]
    fn type_accepts_supported_spdx_and_invalid_identifiers_are_reprompted() {
        let value = collect(
            &mut questions(
                "\n\n\n\n\n\n\n\n\n./data\nType\nNOASSERTION\nMIT OR Apache-2.0\nPython-2.0\n\n",
            ),
            &[],
            |_| None,
        )
        .unwrap();
        assert_eq!(value["repositories"][0]["license"], "Python-2.0");
    }
    #[test]
    fn conversation_tools_start_all_on_and_can_be_restricted_or_disabled() {
        let tools = vec!["show_file".into(), "git_clone".into()];
        for (answer, expected) in [
            ("", tools.clone()),
            ("show_file", vec!["show_file".into()]),
            ("none", vec![]),
        ] {
            let input = format!("\n\n\n\nadapted\nbase.gguf\nchat.jsonl\n\n{answer}\n\n\n");
            let value = collect(&mut questions(&input), &tools, |_| None).unwrap();
            assert_eq!(value["tools"], json!(expected));
            assert_eq!(value["conversations"], json!(["chat.jsonl"]));
            assert!(value["repositories"].as_array().unwrap().is_empty());
            assert!(value.get("context_size").is_none());
            assert_eq!(value["lora"], json!({}));
        }
        let scratch = collect(&mut questions(DEFAULTS), &tools, |_| None).unwrap();
        assert!(scratch.get("tools").is_none());
    }
    #[test]
    fn commented_yaml_round_trips_strings_tools_and_unknown_future_fields() {
        let mut value = collect(
            &mut questions("\n\n\n\ntrue\n\n\n\n\n./data: # [one] 'two'\nMIT\n\n"),
            &[],
            |_| None,
        )
        .unwrap();
        prepare(&mut value).unwrap();
        value["future_field"] = "yes: # no".into();
        let yaml = render(&value).unwrap();
        let loaded: Value = serde_yaml::from_str(&yaml).unwrap();
        assert_eq!(loaded, value);
        assert!(yaml.contains("# Seconds between progress lines"));
        assert!(yaml.contains("# between checkpoints."));
    }
    #[test]
    fn save_requires_confirmation_and_creates_only_the_requested_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("my training.yml");
        for answer in ["", "n", "maybe"] {
            interact(
                &path,
                &mut questions(&format!("{DEFAULTS}{answer}\n")),
                &[],
                |_| None,
                prepare,
            )
            .unwrap();
            assert!(!path.exists());
        }
        let yes = format!("{DEFAULTS}YES\n");
        let mut ui = questions(&yes);
        interact(&path, &mut ui, &[], |_| None, prepare).unwrap();
        let output = String::from_utf8(ui.output).unwrap();
        assert!(!output.contains("Training manifest"));
        assert!(output.contains("Training size [1b]: "));
        assert!(output.contains("Active size [0]: "));
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .contains("context_size: 256k")
        );
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }
    #[test]
    fn eof_and_validation_errors_leave_no_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("training.yaml");
        for (index, _) in DEFAULTS.match_indices('\n') {
            assert!(
                interact(
                    &path,
                    &mut questions(&DEFAULTS[..index]),
                    &[],
                    |_| None,
                    prepare
                )
                .is_err()
            );
            assert!(!path.exists());
        }
        assert!(
            interact(
                &path,
                &mut questions(&format!("{DEFAULTS}y\n")),
                &[],
                |_| None,
                |_| bail!("invalid model")
            )
            .is_err()
        );
        assert!(!path.exists());
    }
    #[test]
    fn an_existing_or_concurrently_created_destination_is_preserved() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("training.yaml");
        let input = format!("{DEFAULTS}y\n");
        assert!(
            interact(
                &path,
                &mut questions(&input),
                &[],
                |_| None,
                |_| {
                    fs::write(&path, "original")?;
                    Ok(())
                }
            )
            .is_err()
        );
        assert!(interact(&path, &mut questions(""), &[], |_| None, prepare).is_err());
        assert_eq!(fs::read_to_string(&path).unwrap(), "original");
        assert!(
            interact(
                &directory.path().join("training.json"),
                &mut questions(""),
                &[],
                |_| None,
                prepare
            )
            .is_err()
        );
    }
    #[cfg(unix)]
    #[test]
    fn a_dangling_symlink_is_preserved() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("training.yaml");
        let target = directory.path().join("missing.yaml");
        std::os::unix::fs::symlink(&target, &path).unwrap();
        assert!(interact(&path, &mut questions(""), &[], |_| None, prepare).is_err());
        assert!(!target.exists());
        assert_eq!(fs::read_link(&path).unwrap(), target);
    }
}
