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

pub mod agents;
pub mod browse;
pub mod build_info;
pub mod checkpoints;
pub mod child;
pub mod compression;
pub mod compression_cache;
pub mod config;
pub mod context;
pub mod datasource;
pub mod dequantize;
pub mod device_lost;
pub mod diagnostics;
pub mod diff;
pub mod download;
pub mod duplicates;
pub mod embeddings;
pub mod engine;
pub mod explorer;
pub mod files;
pub mod files_http;
pub mod format;
#[cfg(test)]
mod fuzzing;
pub mod gguf;
pub mod gguf_write;
pub mod git_index;
pub mod graph;
pub mod hardware;
pub mod iq_grids;
pub mod knowledge;
pub mod license;
pub mod llm;
pub mod logging;
pub mod mcp;
pub mod mcp_http;
pub mod model_catalogue;
pub mod model_download;
pub mod model_registry;
pub mod model_spec;
pub mod model_verify;
pub mod npu;
pub mod npu_cache;
pub mod npu_ffn;
pub mod npu_ort;
pub mod office;
pub mod os;
pub mod panic_capture;
pub mod pdf;
pub mod profiling;
pub mod quantize;
mod quantize_lattice;
pub mod safetensors;

pub mod secrets;
pub mod session;
pub mod shell;
pub mod shell_completions;
pub mod shell_policy;
pub mod skills;
pub mod speech;
pub mod ssh;
pub mod subagent_tasks;
pub mod subagent_worktree;
pub mod subagents;
#[cfg(test)]
mod test_support;
pub mod tls;
pub mod tools;
pub mod tui;
pub mod virtual_model;
pub mod web_search;
pub mod workers;
pub mod workspace_cache;
pub mod workspaces;
