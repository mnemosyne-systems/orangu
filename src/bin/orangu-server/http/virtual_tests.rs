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

//! A directory to a reply, through the real router, engine and tokenizer.
//!
//! The base model is made here: a llama whose attention and feed-forward
//! weights are zero, so each token has one successor. Its chat template ends
//! the prompt in one marker when the last message holds the word `walnut`
//! and in another when it does not, and each marker's successor is its own
//! reply. What the model says is therefore what the prompt held.

use std::sync::Arc;

use orangu::datasource::{DataSource, directory::Directory, memory::Memory};
use orangu::gguf::{GgufFile, GgufValue};
use orangu::gguf_write::{RawTensor, write_raw};
use orangu::virtual_model::VirtualModel;
use serde_json::{Value, json};

use super::{
    AppState,
    attach::{Feed, Virtual},
    build_router,
};
use crate::engine::backend::{Backend, cpu::CpuBackend};
use crate::engine::generate::Engine;
use crate::engine::tokenizer::Tokenizer;

const WIDTH: usize = 128;
const FEED_FORWARD: usize = 32;

const TEMPLATE: &str = "{%- for m in messages -%}{{ '<|' + m.role + '|>' + m.content + '<|end|>' }}\
     {%- endfor -%}<|assistant|>\
     {%- if 'walnut' in messages[-1].content -%}<|found|>{%- else -%}<|nothing|>{%- endif -%}";

/// Writes the model described above.
fn write_base(path: &std::path::Path) {
    let mut tokens = Vec::new();
    let mut extra = 0;
    for byte in 0..=255u32 {
        let own = matches!(byte, 33..=126 | 161..=172 | 174..=255);
        let shown = if own {
            byte
        } else {
            extra += 1;
            255 + extra
        };
        tokens.push(char::from_u32(shown).unwrap().to_string());
    }
    let plain = tokens.len();
    let special = [
        "<|end|>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|found|>",
        "<|nothing|>",
    ];
    tokens.extend(special.map(str::to_string));
    tokens.extend(["FOUND", "NOTHING"].map(str::to_string));
    let id = |token: &str| tokens.iter().position(|t| t == token).unwrap();

    let mut seed = 20261223u64;
    let embedding: Vec<f32> = (0..tokens.len() * WIDTH)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            if seed & 1 == 0 { -1.0 } else { 1.0 }
        })
        .collect();
    let mut output = vec![0f32; embedding.len()];
    for (token, before) in [
        ("FOUND", "<|found|>"),
        ("NOTHING", "<|nothing|>"),
        ("<|end|>", "FOUND"),
        ("<|end|>", "NOTHING"),
    ] {
        for i in 0..WIDTH {
            output[id(token) * WIDTH + i] += embedding[id(before) * WIDTH + i];
        }
    }
    let ones = vec![1f32; WIDTH];
    let zeros = vec![0f32; WIDTH * WIDTH];
    let (width, wide, vocab) = (WIDTH as u64, FEED_FORWARD as u64, tokens.len() as u64);
    let tensors: Vec<(&str, Vec<u64>, &[f32])> = vec![
        ("token_embd.weight", vec![width, vocab], &embedding),
        ("output_norm.weight", vec![width], &ones),
        ("output.weight", vec![width, vocab], &output),
        ("blk.0.attn_norm.weight", vec![width], &ones),
        ("blk.0.attn_q.weight", vec![width, width], &zeros),
        ("blk.0.attn_k.weight", vec![width, width], &zeros),
        ("blk.0.attn_v.weight", vec![width, width], &zeros),
        ("blk.0.attn_output.weight", vec![width, width], &zeros),
        ("blk.0.ffn_norm.weight", vec![width], &ones),
        (
            "blk.0.ffn_gate.weight",
            vec![width, wide],
            &zeros[..WIDTH * FEED_FORWARD],
        ),
        (
            "blk.0.ffn_up.weight",
            vec![width, wide],
            &zeros[..WIDTH * FEED_FORWARD],
        ),
        (
            "blk.0.ffn_down.weight",
            vec![wide, width],
            &zeros[..WIDTH * FEED_FORWARD],
        ),
    ];
    let raw: Vec<RawTensor<'_>> = tensors
        .iter()
        .map(|(name, dims, data)| RawTensor {
            name,
            dims,
            ggml_type: 0,
            bytes: bytemuck::cast_slice(data),
        })
        .collect();

    let string = |text: &str| GgufValue::String(text.to_string());
    let kinds = (0..tokens.len())
        .map(|i| {
            GgufValue::I32(if (plain..plain + special.len()).contains(&i) {
                3
            } else {
                1
            })
        })
        .collect();
    let metadata: Vec<(String, GgufValue)> = [
        ("general.architecture", string("llama")),
        ("llama.context_length", GgufValue::U32(8192)),
        ("llama.embedding_length", GgufValue::U32(WIDTH as u32)),
        ("llama.block_count", GgufValue::U32(1)),
        (
            "llama.feed_forward_length",
            GgufValue::U32(FEED_FORWARD as u32),
        ),
        ("llama.attention.head_count", GgufValue::U32(2)),
        ("llama.attention.head_count_kv", GgufValue::U32(2)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            GgufValue::F32(1e-5),
        ),
        (
            "llama.rope.dimension_count",
            GgufValue::U32(WIDTH as u32 / 2),
        ),
        ("llama.rope.freq_base", GgufValue::F32(10000.0)),
        ("llama.vocab_size", GgufValue::U32(tokens.len() as u32)),
        ("tokenizer.ggml.model", string("gpt2")),
        ("tokenizer.ggml.pre", string("gpt-2")),
        ("tokenizer.ggml.token_type", GgufValue::Array(kinds)),
        (
            "tokenizer.ggml.merges",
            GgufValue::Array(vec![string("F O")]),
        ),
        (
            "tokenizer.ggml.eos_token_id",
            GgufValue::U32(id("<|end|>") as u32),
        ),
        ("tokenizer.ggml.add_bos_token", GgufValue::Bool(false)),
        ("tokenizer.chat_template", string(TEMPLATE)),
        (
            "tokenizer.ggml.tokens",
            GgufValue::Array(tokens.iter().map(|t| string(t)).collect()),
        ),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_string(), value))
    .collect();
    write_raw(path, &metadata, &raw, 32, &|_, _, _| {}).unwrap();
}

struct Server {
    url: String,
    client: reqwest::Client,
    _dir: tempfile::TempDir,
}

/// The name the base model is served under.
const BASE: &str = "base";

impl Server {
    /// The base model, with one virtual model for each of `sources`.
    async fn start(sources: Vec<(&str, Arc<dyn DataSource>)>) -> Self {
        Self::start_named(BASE, sources).await
    }

    async fn start_named(label: &str, sources: Vec<(&str, Arc<dyn DataSource>)>) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("base.gguf");
        write_base(&path);
        let gguf = GgufFile::open(&path).unwrap();
        orangu::virtual_model::check_base(&gguf).unwrap();
        let loaded = crate::engine::loader::LoadedModel::open(&path).unwrap();
        let backend: Arc<dyn Backend> = Arc::new(CpuBackend);
        let engine = Engine {
            paged_kv: None,
            metrics: Arc::new(crate::engine::metrics::ServerMetrics::new()),
            model: crate::engine::build::model(&loaded, &backend).unwrap(),
            draft: None,
            mtp: None,
            tokenizer: Arc::new(Tokenizer::from_gguf(&gguf).unwrap()),
            recurrent: false,
            chat_template: Some(Arc::new(crate::engine::chat_template::ChatTemplate::new(
                TEMPLATE.to_string(),
            ))),
            chat_template_source: Some(TEMPLATE.to_string()),
            slots: crate::engine::scheduler::SlotPool::with_queue_limit(2, 0),
            prefix_cache: None,
            decode_batcher: Arc::new(crate::engine::decode_batch::DecodeBatcher::new()),
            slot_store: None,
            role: Default::default(),
            reasoning_effort: None,
            live_stats: false,
            context_shift: None,
            image: None,
            video: None,
            audio: None,
            speech: None,
            vision: None,
            switch: None,
        };
        let virtual_models = sources
            .into_iter()
            .map(|(name, source)| {
                let manifest = json!({"name": name, "base_model": label,
                                      "sources": [{"source": "directory"}]});
                let model = VirtualModel::from_manifest(&manifest.to_string()).unwrap();
                let feed = Feed {
                    name: "directory".to_string(),
                    kind: orangu::virtual_model::SourceKind::Directory,
                    provider: source,
                };
                Arc::new(Virtual::new(model, vec![feed]))
            })
            .collect();
        let state = Arc::new(AppState {
            engine: Arc::new(engine),
            api_key: None,
            model_label: label.to_string(),
            architecture: "llama".to_string(),
            backend_label: "CPU".to_string(),
            gpu_tuning: None,
            wgpu_backend: None,
            workspace: dir.path().to_path_buf(),
            started_at: std::time::Instant::now(),
            process_metrics: Arc::new(crate::engine::metrics::ProcessMetrics::new()),
            shutdown_tx: tokio::sync::mpsc::channel(1).0,
            api_data: dir.path().join("api"),
            virtual_models,
            web_search: "off".to_string(),
            code_execution: "off".to_string(),
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, build_router(state)).await });
        Self {
            url,
            client: reqwest::Client::new(),
            _dir: dir,
        }
    }

    async fn post(&self, path: &str, body: Value) -> (u16, String) {
        let answer = self
            .client
            .post(format!("{}{path}", self.url))
            .json(&body)
            .send()
            .await
            .unwrap();
        (answer.status().as_u16(), answer.text().await.unwrap())
    }

    async fn get_status(&self, path: &str) -> (u16, String) {
        let answer = self
            .client
            .get(format!("{}{path}", self.url))
            .send()
            .await
            .unwrap();
        (answer.status().as_u16(), answer.text().await.unwrap())
    }

    async fn get(&self, path: &str) -> String {
        self.get_status(path).await.1
    }

    async fn json(&self, path: &str, body: Value) -> Value {
        let (status, text) = self.post(path, body).await;
        assert_eq!(status, 200, "{path}: {text}");
        serde_json::from_str(&text).unwrap()
    }
}

/// The question every request asks. The base model knows no walnuts.
fn question(model: &str) -> Value {
    json!({"model": model, "max_tokens": 8, "temperature": 0,
           "messages": [{"role": "user", "content": "What is the code word?"}]})
}

fn with(mut body: Value, key: &str, value: Value) -> Value {
    body[key] = value;
    body
}

/// The text of a stream's events, by where each API puts it.
fn streamed(events: &str) -> String {
    events
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter_map(|data| serde_json::from_str::<Value>(data).ok())
        .filter_map(|event| {
            ["/choices/0/delta/content", "/delta/text"]
                .iter()
                .find_map(|at| event.pointer(at)?.as_str().map(str::to_string))
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_directory_reaches_the_reply_on_every_chat_api() {
    let files = tempfile::tempdir().unwrap();
    let data = tempfile::tempdir().unwrap();
    let note = files.path().join("codes.md");
    std::fs::write(&note, "# Codes\n\nThe code word is walnut.\n").unwrap();
    let source = Directory::open(files.path(), data.path(), None).unwrap();
    source.check().await.unwrap();
    let server = Server::start(vec![("handbook", Arc::new(source))]).await;

    for (model, reply) in [("handbook", "FOUND"), (BASE, "NOTHING")] {
        let chat = server.json("/v1/chat/completions", question(model)).await;
        assert_eq!(chat["choices"][0]["message"]["content"], reply, "{chat}");
        assert_eq!(
            chat["model"],
            if model == "handbook" { model } else { BASE }
        );
        let stream = with(question(model), "stream", json!(true));
        let (_, events) = server.post("/v1/chat/completions", stream.clone()).await;
        assert_eq!(streamed(&events), reply, "{events}");

        let message = server.json("/v1/messages", question(model)).await;
        assert_eq!(message["content"][0]["text"], reply, "{message}");
        assert_eq!(message["model"], model);
        let (_, events) = server.post("/v1/messages", stream).await;
        assert_eq!(streamed(&events), reply, "{events}");

        let body = json!({"model": model, "input": "What is the code word?",
                          "max_output_tokens": 8, "temperature": 0});
        let response = server.json("/v1/responses", body).await;
        assert!(response["output"].to_string().contains(reply), "{response}");
    }

    // What is counted is what is sent.
    let counted = async |model| {
        let answer = server
            .json("/v1/messages/count_tokens", question(model))
            .await;
        answer["input_tokens"].as_u64().unwrap()
    };
    assert!(counted("handbook").await > counted(BASE).await + 20);
    let prompt = server.json("/apply-template", question("handbook")).await;
    let prompt = prompt["prompt"].as_str().unwrap();
    assert!(prompt.contains("<passage source=\"codes.md\" title=\"Codes\">\nThe code word"));

    // A format leaves no room for citations; the passages are there still.
    let format = json!({"format": {"type": "json_schema", "schema": {"type": "string"}}});
    let formatted = with(question("handbook"), "output_config", format);
    let (status, text) = server.post("/v1/messages", formatted).await;
    assert_eq!(status, 200, "{text}");

    // The files are read as they are now.
    std::fs::write(&note, "# Codes\n\nThe code word is almond.\n").unwrap();
    let chat = server
        .json("/v1/chat/completions", question("handbook"))
        .await;
    assert_eq!(chat["choices"][0]["message"]["content"], "NOTHING");

    let metrics = server.get("/metrics").await;
    let calls = "source_seconds_count{model=\"handbook\",source=\"directory\"}";
    assert!(metrics.contains(calls), "{metrics}");
    assert!(!metrics.contains("walnut"));

    // A source that is gone refuses the request, and only its own model's.
    std::fs::remove_dir_all(files.path()).unwrap();
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let (status, text) = server.post(path, question("handbook")).await;
        assert_eq!(status, 503, "{path}: {text}");
        assert!(text.contains("directory data source"), "{text}");
        assert_eq!(server.post(path, question(BASE)).await.0, 200);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unknown_chat_model_does_not_fall_back_when_virtual_models_are_served() {
    let source = Arc::new(Memory::new(Vec::new()));
    let server = Server::start(vec![("handbook", source)]).await;
    for path in [
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/apply-template",
    ] {
        let (status, text) = server.post(path, question("hanbook")).await;
        assert_eq!(status, 404, "{path}: {text}");
        assert!(
            text.contains("hanbook") && text.contains("/v1/models"),
            "{text}"
        );
        assert_eq!(server.post(path, question(BASE)).await.0, 200);
    }
    let (status, text) = server
        .post(
            "/v1/responses",
            json!({"model": "hanbook", "input": "What is the code word?"}),
        )
        .await;
    assert_eq!(status, 404, "{text}");

    let mut omitted = question(BASE);
    omitted.as_object_mut().unwrap().remove("model");
    assert_eq!(server.post("/v1/chat/completions", omitted).await.0, 200);

    let plain = Server::start(Vec::new()).await;
    assert_eq!(
        plain
            .post("/v1/chat/completions", question("alias"))
            .await
            .0,
        200
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn virtual_models_are_listed_and_a_bare_prompt_is_refused() {
    let source = || Arc::new(Memory::new(Vec::new())) as Arc<dyn DataSource>;
    let server = Server::start(vec![("handbook", source()), ("team/tickets", source())]).await;
    let list: Value = serde_json::from_str(&server.get("/v1/models").await).unwrap();
    let ids: Vec<&str> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|model| model["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, [BASE, "handbook", "team/tickets"]);
    let one: Value = serde_json::from_str(&server.get("/v1/models/handbook").await).unwrap();
    assert_eq!(one["base_model"], BASE);
    assert_eq!(one["sources"], json!(["directory"]));

    let body = |model: &str| json!({"model": model, "prompt": "x", "input_prefix": "a", "input_suffix": "b"});
    for path in ["/completion", "/infill"] {
        let (status, text) = server.post(path, body("handbook")).await;
        assert_eq!(status, 400, "{path}: {text}");
        assert!(text.contains("virtual model"), "{path}: {text}");
    }
    let prompt = |model: &str| json!({"model": model, "prompt": "x", "max_tokens": 1});
    let (status, text) = server.post("/v1/completions", prompt("handbook")).await;
    assert!(status == 400 && text.contains("virtual model"), "{text}");
    assert_eq!(server.post("/v1/completions", prompt(BASE)).await.0, 200);
}

#[tokio::test(flavor = "multi_thread")]
async fn retrieve_model_matches_ids_with_slashes() {
    let source = || Arc::new(Memory::new(Vec::new())) as Arc<dyn DataSource>;
    let base_id = "ggml-org/gemma-4:Q4_K_M";
    let server = Server::start_named(base_id, vec![("team/tickets", source())]).await;

    for path in [
        format!("/v1/models/{base_id}"),
        "/v1/models/team/tickets".to_string(),
        "/v1/models/team%2Ftickets".to_string(),
    ] {
        let (status, text) = server.get_status(&path).await;
        assert_eq!(status, 200, "{path}: {text}");
        let model: Value = serde_json::from_str(&text).unwrap();
        let expected = if path.contains("tickets") {
            "team/tickets"
        } else {
            base_id
        };
        assert_eq!(model["id"], expected);
    }

    let (status, text) = server.get_status("/v1/models/missing/model").await;
    assert_eq!(status, 404);
    let err: Value = serde_json::from_str(&text).unwrap();
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap()
            .contains("missing/model"),
        "{text}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn malformed_or_empty_model_names_are_rejected() {
    let source = Arc::new(Memory::new(Vec::new()));
    let with_virtual = Server::start(vec![("handbook", source)]).await;
    let plain = Server::start(Vec::new()).await;

    for server in [&with_virtual, &plain] {
        for bad in [json!(""), json!("   "), json!("bad\nmodel"), json!(123)] {
            for path in [
                "/v1/chat/completions",
                "/v1/messages",
                "/v1/messages/count_tokens",
                "/apply-template",
            ] {
                let mut body = question(BASE);
                body["model"] = bad.clone();
                let (status, text) = server.post(path, body).await;
                assert_eq!(status, 400, "{path} {bad}: {text}");
            }
            let (status, text) = server
                .post(
                    "/v1/responses",
                    json!({"model": bad, "input": "What is the code word?"}),
                )
                .await;
            assert_eq!(status, 400, "/v1/responses {bad}: {text}");

            let (status, text) = server
                .post(
                    "/v1/completions",
                    json!({"model": bad, "prompt": "x", "max_tokens": 1}),
                )
                .await;
            assert_eq!(status, 400, "/v1/completions {bad}: {text}");

            let (status, text) = server
                .post("/completion", json!({"model": bad, "prompt": "x"}))
                .await;
            assert_eq!(status, 400, "/completion {bad}: {text}");

            let (status, text) = server
                .post(
                    "/infill",
                    json!({"model": bad, "input_prefix": "a", "input_suffix": "b"}),
                )
                .await;
            assert_eq!(status, 400, "/infill {bad}: {text}");

            for agent_model in [bad.clone(), json!({"id": bad})] {
                let (status, text) = server
                    .post("/v1/agents", json!({"name": "a", "model": agent_model}))
                    .await;
                assert_eq!(status, 400, "/v1/agents {agent_model}: {text}");
            }

            let mut msg = question(BASE);
            msg["tools"] = json!([{"type": "advisor_20260301", "name": "advisor", "model": bad}]);
            let (status, text) = server.post("/v1/messages", msg).await;
            assert_eq!(status, 400, "/v1/messages advisor {bad}: {text}");

            for multiagent in [
                json!({"type": "multiagent_20261001", "advisor": {"type": "enabled", "model": bad}}),
                json!({"type": "coordinator", "agents": [{"type": "advisor", "model": bad}]}),
            ] {
                let (status, text) = server
                    .post(
                        "/v1/agents",
                        json!({"name": "a", "model": BASE, "multiagent": multiagent}),
                    )
                    .await;
                assert_eq!(status, 400, "/v1/agents advisor {bad}: {text}");
            }
        }

        let agent = server
            .json(
                "/v1/agents",
                json!({
                    "name": "a",
                    "model": BASE,
                    "multiagent": {
                        "type": "multiagent_20261001",
                        "advisor": {"type": "enabled", "model": BASE}
                    }
                }),
            )
            .await;
        let agent_path = format!("/v1/agents/{}", agent["id"].as_str().unwrap());
        for bad in [json!(""), json!("   "), json!("bad\nmodel"), json!(123)] {
            for agent_model in [bad.clone(), json!({"id": bad})] {
                let (status, text) = server
                    .post(&agent_path, json!({"model": agent_model}))
                    .await;
                assert_eq!(status, 400, "{agent_path} {agent_model}: {text}");
            }
        }

        let mut null_model = question(BASE);
        null_model["model"] = Value::Null;
        assert_eq!(server.post("/v1/chat/completions", null_model).await.0, 200);
    }

    assert_eq!(
        plain
            .post("/v1/chat/completions", question("alias"))
            .await
            .0,
        200
    );
}
