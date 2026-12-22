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

use crate::{input::handle_input_event_with_status, *};

pub(crate) const WAIT_LOOP_POLL_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(50);
pub(crate) const THINKING_FRAME_INTERVAL: std::time::Duration =
    std::time::Duration::from_millis(120);

#[allow(clippy::too_many_arguments)]
pub(crate) async fn wait_for_response(
    session: &mut ChatSession,
    user_input: &str,
    profile: &LlmConfiguration,
    tools: &ToolExecutor,
    llm_start: std::time::Instant,
    tool_time_before: std::time::Duration,
    after_turn: Option<crate::commands::AfterTurn>,
    wait_context: WaitContext<'_>,
    print_screen_fn: &mut impl FnMut(RenderContext<'_>, ScreenState<'_>),
) -> Result<WaitResult> {
    // Snapshot messages so we can restore a clean session on ESC-cancel.
    let saved_messages = session.messages().to_vec();

    // Move `session` into the background task so the future can outlive this
    // stack frame if the user switches tabs mid-stream.
    // Known before the turn, so the gauge has its limit while the turn runs.
    session.learn_context_size(profile).await;
    // The stand-in keeps the context gauge's state, for the status line while
    // the turn runs and for a cancelled turn's rebuilt session.
    let mut stand_in = ChatSession::new("");
    stand_in.keep_context_of(session);
    let real_session = std::mem::replace(session, stand_in);
    // `@agent-<name>` asks for that agent: the model is told to delegate.
    let user_input_owned = orangu::subagents::with_agent_mentions(user_input, tools);
    let profile_owned = profile.clone();
    let tools_clone = tools.clone();
    let streamed_state = Arc::new(Mutex::new(StreamRenderState::default()));
    let so = Arc::clone(&streamed_state);
    let sm = Arc::clone(&streamed_state);
    let st = Arc::clone(&streamed_state);
    let stc = Arc::clone(&streamed_state);
    let sta = Arc::clone(&streamed_state);
    let su = Arc::clone(&streamed_state);
    let approval_tools = tools.clone();

    let handle = tokio::spawn(async move {
        let mut s = real_session;
        let result = s
            .prompt(
                &user_input_owned,
                &profile_owned,
                &tools_clone,
                move |delta| {
                    if let Ok(mut state) = so.lock() {
                        state.output.push_str(delta);
                    }
                },
                move |metrics| {
                    if let Ok(mut state) = sm.lock() {
                        state.metrics.merge(metrics);
                    }
                },
                move |running| {
                    if let Ok(mut state) = st.lock() {
                        state.tool_running_since = if running {
                            Some(std::time::Instant::now())
                        } else {
                            None
                        };
                    }
                },
                move |tool_call| {
                    if let Ok(mut state) = stc.lock() {
                        state.native_tool_calls.push(tool_call.clone());
                    }
                },
                move |tool_call| {
                    use crate::approval::{ApprovalChoice, McpApprovalRequest};
                    use orangu::session::ToolApproval;

                    let name = &tool_call.function.name;
                    let server = approval_tools.mcp_route(name).map(|(server, _)| server);
                    let (decision, receiver) = std::sync::mpsc::channel();
                    let request = McpApprovalRequest::new(
                        decision,
                        tool_call,
                        server.clone(),
                        approval_tools.workspace(),
                    )
                    .with_agent_servers(approval_tools.agent_servers_to_approve(tool_call));
                    if let Ok(mut state) = sta.lock() {
                        state.pending_mcp_approval = Some(request);
                    }
                    let choice = receiver.recv().unwrap_or(ApprovalChoice::Deny(None));
                    if let Ok(mut state) = sta.lock() {
                        state.pending_mcp_approval = None;
                    }
                    match choice {
                        ApprovalChoice::Once if name == orangu::tools::PROPOSE_PLAN => {
                            orangu::tui::plan_badge::show(false);
                            ToolApproval::Allow
                        }
                        ApprovalChoice::Once => ToolApproval::Allow,
                        ApprovalChoice::Tool => {
                            approval_tools.grant_mcp_tool(name);
                            ToolApproval::Allow
                        }
                        ApprovalChoice::Server => {
                            if let Some(server) = &server {
                                approval_tools.grant_mcp_server(server);
                            }
                            ToolApproval::Allow
                        }
                        ApprovalChoice::Deny(reason) => ToolApproval::Deny(reason),
                    }
                },
            )
            .await;
        tools_clone.checkpoints().finish_turn();
        // The turn's last response is what the conversation now holds.
        let usage = su.lock().ok().and_then(|state| state.metrics.usage);
        if let Some(usage) = usage {
            s.note_usage(usage);
        }
        s.learn_context_size(&profile_owned).await;
        (s, result)
    });

    drive_handle(
        session,
        PendingResponse {
            stream_state: streamed_state,
            handle,
            llm_start,
            tool_time_before,
            saved_messages,
            after_turn,
        },
        wait_context,
        print_screen_fn,
    )
    .await
}

/// Re-attach to an LLM response that was running in the background while the
/// user was on another tab. Behaves like [`wait_for_response`] but reuses the
/// already-running task instead of starting a new one.
pub(crate) async fn wait_for_pending_response(
    session: &mut ChatSession,
    pr: PendingResponse,
    wait_context: WaitContext<'_>,
    print_screen_fn: &mut impl FnMut(RenderContext<'_>, ScreenState<'_>),
) -> Result<WaitResult> {
    drive_handle(session, pr, wait_context, print_screen_fn).await
}

/// The shared polling loop used by both [`wait_for_response`] and
/// [`wait_for_pending_response`]. Takes ownership of `pr` so the handle and
/// streamed state can be moved into a [`WaitResult::BackgroundStreaming`]
/// payload on a tab-switch without cloning.
async fn drive_handle(
    session: &mut ChatSession,
    pr: PendingResponse,
    wait_context: WaitContext<'_>,
    print_screen_fn: &mut impl FnMut(RenderContext<'_>, ScreenState<'_>),
) -> Result<WaitResult> {
    let PendingResponse {
        stream_state: streamed_state,
        handle,
        llm_start,
        tool_time_before,
        saved_messages,
        after_turn,
    } = pr;
    let WaitContext {
        mut render,
        history,
        history_path,
        server_names,
        available_models,
        interrupt_state,
        output_state,
        input_state,
        pending_commands,
        thinking_quote,
        viewport,
        skills,
        deferred_tab,
        parked_tabs,
        speech,
    } = wait_context;

    let mut handle = handle;
    let mut interval = tokio::time::interval(WAIT_LOOP_POLL_INTERVAL);
    let mut thinking_frame = 0usize;
    let thinking_started = std::time::Instant::now();
    // Blink the terminal title for the whole wait — thinking included — and
    // drop back to the idle `orangu ★` on every way out (response, failure,
    // cancel, quit, or parking the stream behind a tab switch).
    let mut working_title = WorkingTitle::new();
    let mut last_rendered_output = String::new();
    let mut last_rendered_metrics = StreamMetrics::default();
    let mut last_tool_was_running = false;
    let mut last_approval_view = None;
    let mut last_shell_panel = None;
    let mut rendered_native_tool_calls = 0usize;
    let mut escape_cancel_state = EscapeCancelState::default();
    let initial_status = Some(render_thinking_status(
        thinking_frame,
        thinking_started.elapsed(),
    ));
    let quote_line = thinking_quote.map(|q| format!("\x1b[2m{q}\x1b[0m"));

    {
        let mut parsed_state = crate::input::OutputState::default();
        if let Some(q) = quote_line.as_deref() {
            parsed_state.push_text(q);
        }
        let parsed_lines = parsed_state.lines();

        let live = live_tab_statuses(parked_tabs, render.tab_bar);
        print_screen_fn(
            RenderContext {
                tab_statuses: &live,
                ..render
            },
            ScreenState {
                transcript: output_state.lines(),
                transcript_epoch: output_state.render_epoch(),
                scroll_offset: output_state.scroll_offset(),
                left_status: initial_status,
                pending_count: pending_commands.len(),
                pending_lines: parsed_lines,
                input: input_state.as_str(),
                cursor: input_state.cursor(),
                ghost_index: input_state.ghost_index,
                dropdown: input_state.dropdown.as_ref(),
                reverse_search: input_state.reverse_search.as_ref(),
            },
        );
    }
    std::io::stdout().flush()?;

    loop {
        tokio::select! {
            task_result = &mut handle => {
                let (real_session_back, llm_result) = task_result?;
                *session = real_session_back;
                match llm_result {
                    Err(error) => {
                        let partial = streamed_state
                            .lock()
                            .map(|state| state.output.clone())
                            .unwrap_or_default();
                        return Ok(WaitResult::Failed { partial, error });
                    }
                    Ok(response) => {
                        let final_state = streamed_state
                            .lock()
                            .map(|state| state.clone())
                            .unwrap_or_default();

                        if final_state.native_tool_calls.len() > rendered_native_tool_calls {
                            for tc in &final_state.native_tool_calls[rendered_native_tool_calls..] {
                                output_state.push_lines(std::iter::once(orangu::tui::TranscriptLine::ToolCall {
                                    name: tc.function.name.clone(),
                                    arguments: serde_json::to_string(&tc.function.arguments).unwrap_or_default(),
                                }));
                            }
                            // Keep the counter accurate so the invariant
                            // `rendered == pushed` holds even at the end.
                            #[allow(unused_assignments)]
                            {
                                rendered_native_tool_calls = final_state.native_tool_calls.len();
                            }
                        }

                        if let Some(pending_line) =
                            final_pending_line(&final_state.output, &response)
                        {
                            let mut parsed_state = crate::input::OutputState::default();
                            parsed_state.push_parsed(&pending_line, true);
                            let parsed_lines = parsed_state.lines();

                            let live = live_tab_statuses(parked_tabs, render.tab_bar);
                            print_screen_fn(
                                RenderContext { tab_statuses: &live, ..render },
                                ScreenState {
                                    transcript: output_state.lines(),
                                    transcript_epoch: output_state.render_epoch(),
                                    scroll_offset: output_state.scroll_offset(),
                                    left_status: None,
                                    pending_count: pending_commands.len(),
                                    pending_lines: parsed_lines,
                                    input: input_state.as_str(),
                                    cursor: input_state.cursor(),
                                    ghost_index: input_state.ghost_index,
                                    dropdown: input_state.dropdown.as_ref(),
                                    reverse_search: input_state.reverse_search.as_ref(),
                                },
                            );
                            std::io::stdout().flush()?;
                        }
                        return Ok(WaitResult::Response {
                            answer: response,
                            cut_off: final_state.metrics.cut_off_notice(),
                            after_turn,
                        });
                    }
                }
            }
            _ = interval.tick() => {
                let elapsed = thinking_started.elapsed();
                working_title.tick(elapsed);
                let next_frame = (elapsed.as_millis() / THINKING_FRAME_INTERVAL.as_millis()) as usize;
                let mut redraw = next_frame != thinking_frame;
                thinking_frame = next_frame;
                let current_state = streamed_state
                    .lock()
                    .map(|state| state.clone())
                    .unwrap_or_default();
                let current_streamed_output = current_state.output;
                let current_stream_metrics = current_state.metrics;
                let current_tool_running_since = current_state.tool_running_since;
                let current_native_tool_calls = current_state.native_tool_calls;
                let current_approval = current_state.pending_mcp_approval;

                if current_native_tool_calls.len() > rendered_native_tool_calls {
                    for tc in &current_native_tool_calls[rendered_native_tool_calls..] {
                        output_state.push_lines(std::iter::once(orangu::tui::TranscriptLine::ToolCall {
                            name: tc.function.name.clone(),
                            arguments: serde_json::to_string(&tc.function.arguments).unwrap_or_default(),
                        }));
                        redraw = true;
                    }
                    rendered_native_tool_calls = current_native_tool_calls.len();
                }

                redraw |= current_streamed_output != last_rendered_output;
                redraw |= current_stream_metrics != last_rendered_metrics;
                // Each round of a tool-using turn reports what the context
                // holds so far: the gauge follows it while the turn runs.
                if current_stream_metrics.usage != last_rendered_metrics.usage
                    && let Some(usage) = current_stream_metrics.usage
                {
                    orangu::tui::context_gauge::show(Some(session.context_gauge_for(usage)));
                }
                redraw |= current_tool_running_since.is_some() != last_tool_was_running;
                redraw |= current_approval.as_ref().map(crate::approval::McpApprovalRequest::view)
                    != last_approval_view;
                redraw |= crate::shell_approval::panel() != last_shell_panel;

                // An SSH login running in this turn has a question.
                while let Some(request) = crate::ssh_prompt::next_request() {
                    let answer = crate::askpass::read_answer_with(
                        |line| {
                            let live = live_tab_statuses(parked_tabs, render.tab_bar);
                            print_screen_fn(
                                RenderContext { tab_statuses: &live, ..render },
                                ScreenState {
                                    transcript: output_state.lines(),
                                    transcript_epoch: output_state.render_epoch(),
                                    scroll_offset: output_state.scroll_offset(),
                                    left_status: None,
                                    pending_count: pending_commands.len(),
                                    pending_lines: &[],
                                    input: line,
                                    cursor: line.len(),
                                    ghost_index: 0,
                                    dropdown: None,
                                    reverse_search: None,
                                },
                            );
                        },
                        crate::ssh_prompt::PROMPT_LABEL,
                        &request.prompt,
                        || request.abandoned(),
                    )?;
                    request.answer(answer);
                    redraw = true;
                }

                while event::poll(std::time::Duration::ZERO)? {
                    let event = event::read()?;
                    // An MCP call waiting for approval takes its keys first.
                    let approval_key = streamed_state.lock().ok().and_then(|mut state| {
                        let request = state.pending_mcp_approval.as_mut()?;
                        match request.key(&event) {
                            crate::approval::ApprovalKey::Ignored => None,
                            crate::approval::ApprovalKey::Changed => Some(()),
                            crate::approval::ApprovalKey::Decided(choice) => {
                                output_state.push_text(
                                    &request.record(&choice),
                                );
                                let _ = request.decision.send(choice);
                                Some(())
                            }
                        }
                    });
                    if approval_key.is_some() {
                        redraw = true;
                        continue;
                    }
                    // Then a shell command, once its panel is the one shown.
                    let mcp_waits = streamed_state
                        .lock()
                        .is_ok_and(|state| state.pending_mcp_approval.is_some());
                    if last_shell_panel.is_some() && !mcp_waits {
                        use crate::shell_approval::Pressed;
                        match crate::shell_approval::key(&event) {
                            Pressed::Ignored => {}
                            Pressed::Changed => {
                                redraw = true;
                                continue;
                            }
                            Pressed::Answered(record) => {
                                output_state.push_text(&record);
                                redraw = true;
                                continue;
                            }
                        }
                    }
                    if speech.key(&event, output_state) {
                        redraw = true;
                        continue;
                    }
                    // Ctrl+B: the subagents this turn waits for go on in the
                    // background, and the turn with them.
                    if is_move_to_background(&event) {
                        let moved = orangu::subagent_tasks::detach_shown_foreground();
                        output_state.push_text(if moved == 0 {
                            "No subagent is running in the foreground."
                        } else {
                            "Moving the running subagent to the background; its report comes later."
                        });
                        redraw = true;
                        continue;
                    }
                    if is_wait_cancel_escape(&event) {
                        if escape_cancel_state.handle_escape(std::time::Instant::now()) {
                            let partial_output = streamed_state
                                .lock()
                                .map(|state| state.output.clone())
                                .unwrap_or_default();
                            handle.abort();
                            let mut restored = ChatSession::new("");
                            restored.restore(saved_messages);
                            restored.keep_context_of(session);
                            *session = restored;
                            return Ok(WaitResult::Cancelled(partial_output));
                        }
                        continue;
                    }
                    escape_cancel_state.reset();
                    let result = handle_input_event_with_status(
                        event,
                        input_state,
                        interrupt_state,
                        output_state,
                        viewport,
                        InputContext {
                            history,
                            workspace: render.workspace,
                            server_names,
                            available_models,
                            render,
                            skills,
                        },
                        pending_commands.len(),
                    );
                    render.actual_width = viewport.actual_width;
                    render.actual_height = viewport.actual_height;
                    render.x_offset = viewport.x_offset;

                    if let Some(outcome) = result.outcome {
                        match outcome {
                            InputResult::Submitted(line) => {
                                match parse_local_command(line.trim()) {
                                    Some(LocalCommand::PendingList) => {
                                        output_state
                                            .push_text(&format_pending_list(pending_commands));
                                        redraw = true;
                                    }
                                    Some(LocalCommand::PendingDelete(Some(index))) => {
                                        apply_pending_delete(
                                            index,
                                            pending_commands,
                                            output_state,
                                        );
                                        redraw = true;
                                    }
                                    Some(LocalCommand::PendingDelete(None)) => {
                                        output_state.push_text(
                                            "Usage: /pending delete <number>. Use /pending to list.",
                                        );
                                        redraw = true;
                                    }
                                    _ => {
                                        let had_pending = pending_commands.len();
                                        let _ = prepare_submitted_input(
                                            &line,
                                            history,
                                            history_path,
                                            output_state,
                                            Some(pending_commands),
                                        )?;
                                        redraw = redraw
                                            || pending_commands.len() != had_pending
                                            || !line.trim().is_empty();
                                    }
                                }
                            }
                            InputResult::Refresh => {}
                            InputResult::Quit => {
                                // Same restore the ESC-cancel branch above
                                // does, and for the same reason: `session`
                                // is still the empty placeholder left by the
                                // `mem::replace` that moved the real one into
                                // the background task, and the caller saves
                                // `session.messages()` on the way out. Without
                                // this, quitting mid-request writes a session
                                // that does not reflect the conversation —
                                // and leaves the in-flight prompt as the last
                                // thing a resume replays.
                                let mut restored = ChatSession::new("");
                                restored.restore(saved_messages);
                                *session = restored;
                                return Ok(WaitResult::Quit);
                            }
                            // Park the stream in a background task and switch tabs;
                            // the LLM keeps running while the user works elsewhere.
                            outcome @ (InputResult::WorkspacePrevious
                            | InputResult::WorkspaceNext
                            | InputResult::WorkspaceNew
                            | InputResult::WorkspaceClose) => {
                                *deferred_tab = Some(match outcome {
                                    InputResult::WorkspacePrevious => crate::workspace_tab::TabAction::Previous,
                                    InputResult::WorkspaceNext => crate::workspace_tab::TabAction::Next,
                                    InputResult::WorkspaceNew => crate::workspace_tab::TabAction::New,
                                    _ => crate::workspace_tab::TabAction::Close,
                                });
                                return Ok(WaitResult::BackgroundStreaming(PendingResponse {
                                    stream_state: streamed_state,
                                    handle,
                                    llm_start,
                                    tool_time_before,
                                    saved_messages,
                                    after_turn,
                                }));
                            }
                        }
                    }
                    redraw |= result.redraw;
                }
                redraw |= tick_speech(
                    speech,
                    input_state,
                    output_state,
                    history,
                    history_path,
                    pending_commands,
                )
                .await?;

                if redraw {
                    last_rendered_output = current_streamed_output;
                    last_rendered_metrics = current_stream_metrics;
                    last_tool_was_running = current_tool_running_since.is_some();
                    // Read again: a key handled since the top of this tick
                    // may have changed or answered it.
                    let approval = streamed_state
                        .lock()
                        .ok()
                        .and_then(|state| state.pending_mcp_approval.clone());
                    last_approval_view =
                        approval.as_ref().map(crate::approval::McpApprovalRequest::view);
                    let left_status = speech.status().or(render_left_status(
                        &last_rendered_output,
                        &last_rendered_metrics,
                        current_tool_running_since,
                        elapsed,
                        thinking_frame,
                    ));
                    let mut parsed_state = crate::input::OutputState::default();
                    if last_rendered_output.is_empty() {
                        if let Some(q) = quote_line.clone() {
                            parsed_state.push_text(&q);
                        }
                    } else {
                        parsed_state.push_parsed(&last_rendered_output, true);
                    }
                    last_shell_panel = crate::shell_approval::panel();
                    if let Some(approval) = &approval {
                        parsed_state.push_parsed(&format!("\n\n{}", approval.panel()), false);
                    } else if let Some(panel) = &last_shell_panel {
                        parsed_state.push_parsed(&format!("\n\n{panel}"), false);
                    }
                    let pending_lines = parsed_state.lines();

                    let live = live_tab_statuses(parked_tabs, render.tab_bar);
                    print_screen_fn(
                        RenderContext { tab_statuses: &live, ..render },
                        ScreenState {
                            transcript: output_state.lines(),
                            transcript_epoch: output_state.render_epoch(),
                            scroll_offset: output_state.scroll_offset(),
                            left_status,
                            pending_count: pending_commands.len(),
                            pending_lines,
                            input: input_state.as_str(),
                            cursor: input_state.cursor(),
                            ghost_index: input_state.ghost_index,
                            dropdown: input_state.dropdown.as_ref(),
                            reverse_search: input_state.reverse_search.as_ref(),
                        },
                    );
                    std::io::stdout().flush()?;
                }
            }
        }
    }
}

pub(crate) async fn wait_for_local_command<T: Send + 'static>(
    wait_context: WaitContext<'_>,
    mut handle: tokio::task::JoinHandle<anyhow::Result<T>>,
    print_screen_fn: &mut impl FnMut(RenderContext<'_>, ScreenState<'_>),
) -> anyhow::Result<anyhow::Result<T>> {
    let WaitContext {
        mut render,
        history,
        history_path,
        server_names,
        available_models,
        interrupt_state,
        output_state,
        input_state,
        pending_commands,
        thinking_quote: _,
        viewport,
        skills,
        deferred_tab,
        parked_tabs,
        speech,
    } = wait_context;
    let started = std::time::Instant::now();
    let mut interval = tokio::time::interval(WAIT_LOOP_POLL_INTERVAL);
    let mut frame = 0usize;
    let mut working_title = WorkingTitle::new();
    loop {
        tokio::select! {
            result = &mut handle => {
                return Ok(result?);
            }
            _ = interval.tick() => {
                let elapsed = started.elapsed();
                working_title.tick(elapsed);
                let next_frame = (elapsed.as_millis() / THINKING_FRAME_INTERVAL.as_millis()) as usize;
                if next_frame != frame {
                    frame = next_frame;
                }
                while event::poll(std::time::Duration::ZERO)? {
                    let event = event::read()?;
                    if speech.key(&event, output_state) {
                        continue;
                    }
                    let result = handle_input_event_with_status(
                        event,
                        input_state,
                        interrupt_state,
                        output_state,
                        viewport,
                        InputContext {
                            history,
                            workspace: render.workspace,
                            server_names,
                            available_models,
                            render,
                            skills,
                        },
                        pending_commands.len(),
                    );
                    if let Some(
                        outcome @ (InputResult::WorkspacePrevious
                        | InputResult::WorkspaceNext
                        | InputResult::WorkspaceNew
                        | InputResult::WorkspaceClose),
                    ) = result.outcome
                    {
                        *deferred_tab = Some(match outcome {
                            InputResult::WorkspacePrevious => crate::workspace_tab::TabAction::Previous,
                            InputResult::WorkspaceNext => crate::workspace_tab::TabAction::Next,
                            InputResult::WorkspaceNew => crate::workspace_tab::TabAction::New,
                            _ => crate::workspace_tab::TabAction::Close,
                        });
                    }
                    render.actual_width = viewport.actual_width;
                    render.actual_height = viewport.actual_height;
                    render.x_offset = viewport.x_offset;
                }
                tick_speech(
                    speech,
                    input_state,
                    output_state,
                    history,
                    history_path,
                    pending_commands,
                )
                .await?;
                let left_status = speech
                    .status()
                    .or_else(|| Some(render_tool_running_status(frame, elapsed)));
                let live = live_tab_statuses(parked_tabs, render.tab_bar);
                print_screen_fn(
                    RenderContext { tab_statuses: &live, ..render },
                    ScreenState {
                        transcript: output_state.lines(),
                        transcript_epoch: output_state.render_epoch(),
                        scroll_offset: output_state.scroll_offset(),
                        left_status,
                        pending_count: pending_commands.len(),
                        pending_lines: &[],
                        input: input_state.as_str(),
                        cursor: input_state.cursor(),
            ghost_index: input_state.ghost_index,
            dropdown: input_state.dropdown.as_ref(),
            reverse_search: input_state.reverse_search.as_ref(),
                    },
                );
                std::io::stdout().flush()?;
            }
        }
    }
}

/// Wait for a streaming command, draining its line channel into the output
/// window as lines arrive so the build log appears live instead of all at once.
pub(crate) async fn wait_for_streaming_command(
    wait_context: WaitContext<'_>,
    mut handle: tokio::task::JoinHandle<anyhow::Result<()>>,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<String>,
    control: Option<crate::commands::StreamControl>,
    print_screen_fn: &mut impl FnMut(RenderContext<'_>, ScreenState<'_>),
) -> anyhow::Result<anyhow::Result<()>> {
    let cancel = control.as_ref().map(|c| c.cancel.clone());
    let progress = control.as_ref().map(|c| c.progress.clone());
    let eta = control.as_ref().map(|c| c.eta.clone());
    let WaitContext {
        mut render,
        history,
        history_path,
        server_names,
        available_models,
        interrupt_state,
        output_state,
        input_state,
        pending_commands,
        thinking_quote: _,
        viewport,
        skills,
        deferred_tab,
        parked_tabs,
        speech,
    } = wait_context;
    let started = std::time::Instant::now();
    let mut interval = tokio::time::interval(WAIT_LOOP_POLL_INTERVAL);
    let mut frame = 0usize;
    let mut working_title = WorkingTitle::new();
    // Double-`Esc` sets the cooperative cancel flag (when the command supplied
    // one); the task then stops itself at its next check and this loop returns
    // via the `handle` arm. `spawn_blocking` tasks can't be aborted, so this
    // cooperative flag is the only way to interrupt them.
    let mut escape_cancel_state = EscapeCancelState::default();
    loop {
        tokio::select! {
            result = &mut handle => {
                // Drain any lines still buffered before the task finished.
                while let Ok(line) = rx.try_recv() {
                    output_state.push_text(&line);
                }
                return Ok(result?);
            }
            _ = interval.tick() => {
                let elapsed = started.elapsed();
                working_title.tick(elapsed);
                let next_frame = (elapsed.as_millis() / THINKING_FRAME_INTERVAL.as_millis()) as usize;
                if next_frame != frame {
                    frame = next_frame;
                }
                while let Ok(line) = rx.try_recv() {
                    output_state.push_text(&line);
                }
                while event::poll(std::time::Duration::ZERO)? {
                    let event = event::read()?;
                    if speech.key(&event, output_state) {
                        continue;
                    }
                    // When the command is cancellable, a double-Esc within the
                    // window flips its cancel flag; the task then winds down.
                    if let Some(cancel) = &cancel
                        && is_wait_cancel_escape(&event)
                    {
                        if escape_cancel_state.handle_escape(std::time::Instant::now()) {
                            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                        continue;
                    }
                    escape_cancel_state.reset();
                    let result = handle_input_event_with_status(
                        event,
                        input_state,
                        interrupt_state,
                        output_state,
                        viewport,
                        InputContext {
                            history,
                            workspace: render.workspace,
                            server_names,
                            available_models,
                            render,
                            skills,
                        },
                        pending_commands.len(),
                    );
                    if let Some(
                        outcome @ (InputResult::WorkspacePrevious
                        | InputResult::WorkspaceNext
                        | InputResult::WorkspaceNew
                        | InputResult::WorkspaceClose),
                    ) = result.outcome
                    {
                        *deferred_tab = Some(match outcome {
                            InputResult::WorkspacePrevious => crate::workspace_tab::TabAction::Previous,
                            InputResult::WorkspaceNext => crate::workspace_tab::TabAction::Next,
                            InputResult::WorkspaceNew => crate::workspace_tab::TabAction::New,
                            _ => crate::workspace_tab::TabAction::Close,
                        });
                    }
                    render.actual_width = viewport.actual_width;
                    render.actual_height = viewport.actual_height;
                    render.x_offset = viewport.x_offset;
                }
                tick_speech(
                    speech,
                    input_state,
                    output_state,
                    history,
                    history_path,
                    pending_commands,
                )
                .await?;
                // When the command reports progress, show a percentage and a
                // counting-down time estimate; otherwise the plain rolling
                // "Working …" timer.
                let permille =
                    progress.as_ref().map(|p| p.load(std::sync::atomic::Ordering::Relaxed));
                let eta_total_ms =
                    eta.as_ref().map(|e| e.load(std::sync::atomic::Ordering::Relaxed));
                let left_status = speech.status().or_else(|| Some(match permille {
                    Some(permille) if permille > 0 => orangu::tui::render_tool_progress_status(
                        frame,
                        elapsed,
                        permille,
                        eta_total_ms.unwrap_or(0),
                    ),
                    _ => render_tool_running_status(frame, elapsed),
                }));
                let live = live_tab_statuses(parked_tabs, render.tab_bar);
                print_screen_fn(
                    RenderContext { tab_statuses: &live, ..render },
                    ScreenState {
                        transcript: output_state.lines(),
                        transcript_epoch: output_state.render_epoch(),
                        scroll_offset: output_state.scroll_offset(),
                        left_status,
                        pending_count: pending_commands.len(),
                        pending_lines: &[],
                        input: input_state.as_str(),
                        cursor: input_state.cursor(),
            ghost_index: input_state.ghost_index,
            dropdown: input_state.dropdown.as_ref(),
            reverse_search: input_state.reverse_search.as_ref(),
                    },
                );
                std::io::stdout().flush()?;
            }
        }
    }
}

/// Moves the microphone on during a wait; a transcript it sends is queued as
/// a typed line is. Returns whether the screen changed.
async fn tick_speech(
    speech: &mut crate::speech::Speech,
    input_state: &mut InputState,
    output_state: &mut OutputState,
    history: &mut Vec<String>,
    history_path: &Path,
    pending_commands: &mut VecDeque<PendingCommand>,
) -> Result<bool> {
    let tick = speech.tick(input_state, output_state).await;
    if let Some(line) = tick.submitted {
        prepare_submitted_input(
            &line,
            history,
            history_path,
            output_state,
            Some(pending_commands),
        )?;
    }
    Ok(tick.redraw)
}

fn live_tab_statuses(
    parked_tabs: &[WorkspaceTab],
    tab_bar: Option<WorkspaceTabsView>,
) -> Vec<TabStatus> {
    let Some(bar) = tab_bar else {
        return vec![];
    };
    if parked_tabs.is_empty() {
        return vec![];
    }
    (0..bar.count)
        .map(|pos| {
            if pos == bar.active {
                TabStatus::Working
            } else {
                let idx = if pos < bar.active { pos } else { pos - 1 };
                parked_tabs[idx].dot_status()
            }
        })
        .collect()
}

/// The left-hand status while a request is in flight: a tool's runtime, the
/// prefill bar, or the decode rate.
///
/// The rate comes from the server (`timings.predicted_per_second`, requested
/// with `timings_per_token`) and from nowhere else. There used to be a
/// fallback that re-ran a `tiktoken` encode over the **whole accumulated
/// answer** on every 50 ms redraw — O(n²) in response length, and wrong
/// besides: it divided the answer's tokens by the whole *turn's* elapsed
/// time, prefill included, so a turn with a 12-second prefill and a five-token
/// answer displayed `0.1t/s`. When the server says nothing, this now says
/// nothing about the rate rather than making a number up.
pub(crate) fn render_left_status(
    rendered_output: &str,
    metrics: &StreamMetrics,
    tool_running_since: Option<std::time::Instant>,
    elapsed: std::time::Duration,
    frame: usize,
) -> Option<orangu::tui::StatusFragment> {
    if let Some(tool_start) = tool_running_since {
        return Some(render_tool_running_status(frame, tool_start.elapsed()));
    }

    if rendered_output.is_empty() {
        if let Some(progress) = metrics.prompt_progress.filter(|p| p.total > 0) {
            return Some(orangu::tui::render_prefill_status(frame, progress, elapsed));
        }
        return Some(render_thinking_status(frame, elapsed));
    }

    match metrics.predicted_per_second.filter(|rate| *rate > 0.0) {
        Some(rate) => Some(render_working_status(frame, rate, elapsed)),
        None => Some(render_thinking_status(frame, elapsed)),
    }
}

/// Ctrl+B while a turn waits: move its subagents to the background.
pub(crate) fn is_move_to_background(event: &Event) -> bool {
    matches!(
        event,
        Event::Key(KeyEvent {
            code: KeyCode::Char('b'),
            modifiers: KeyModifiers::CONTROL,
            kind: KeyEventKind::Press,
            ..
        })
    )
}

pub(crate) fn is_wait_cancel_escape(event: &Event) -> bool {
    matches!(
        event,
        Event::Key(KeyEvent {
            code: KeyCode::Esc,
            kind: KeyEventKind::Press,
            ..
        })
    )
}

/// One queued command line, waiting its turn in the run loop: typed while a
/// request was in flight, or enqueued by the `/schedule` cron loop.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PendingCommand {
    pub(crate) text: String,
    /// `None` for a typed command; for a scheduled one, the id of the `&&`
    /// chain its crontab line was split into. A scheduled command runs
    /// unattended (`/auto_review` skips its interactive phases), and when it
    /// fails, the rest of its chain is dropped from the queue.
    pub(crate) chain: Option<u64>,
    /// A finished background subagent's report: handed to the model as a
    /// turn of its own, never read as a command.
    pub(crate) notification: bool,
}

impl PendingCommand {
    /// A command typed at the prompt (no chain, runs attended).
    pub(crate) fn typed(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            chain: None,
            notification: false,
        }
    }

    /// A background subagent's report, for the model.
    pub(crate) fn notification(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            chain: None,
            notification: true,
        }
    }
}

/// Render the queue of pending commands for the output window: a header
/// followed by each command on its own 1-based numbered line (scheduled ones
/// marked), or a short notice when the queue is empty. The numbering matches
/// the index [`apply_pending_delete`] expects.
pub(crate) fn format_pending_list(pending: &VecDeque<PendingCommand>) -> String {
    if pending.is_empty() {
        "No pending commands.".to_string()
    } else {
        let mut lines = vec!["Pending commands:".to_string()];
        for (i, cmd) in pending.iter().enumerate() {
            if cmd.notification {
                // A whole report would swamp the list: its task line only.
                let first = cmd.text.lines().next().unwrap_or_default();
                lines.push(format!("  {}. {first}  (subagent report)", i + 1));
                continue;
            }
            let marker = if cmd.chain.is_some() {
                "  (scheduled)"
            } else {
                ""
            };
            lines.push(format!("  {}. {}{marker}", i + 1, cmd.text));
        }
        lines.join("\n")
    }
}

/// Remove the pending command at `index` (1-based, as shown by
/// [`format_pending_list`]) and report the result to the output window. An
/// out-of-range index (including `0`) removes nothing and reports that no such
/// command exists.
pub(crate) fn apply_pending_delete(
    index: usize,
    pending: &mut VecDeque<PendingCommand>,
    output_state: &mut OutputState,
) {
    if index == 0 || index > pending.len() {
        output_state.push_text(&format!(
            "No pending command at index {index}. Use /pending to list."
        ));
    } else {
        let removed = pending.remove(index - 1).expect("index validated");
        output_state.push_text(&format!("Removed: {}", removed.text));
    }
}

/// Drop the rest of a failed scheduled command's `&&` chain: every queued
/// command at the front of the queue still carrying the same chain id. Later
/// entries (typed commands, other chains) are untouched. Returns how many
/// were dropped.
pub(crate) fn drop_chain_remainder(pending: &mut VecDeque<PendingCommand>, chain: u64) -> usize {
    let mut dropped = 0;
    while pending
        .front()
        .is_some_and(|command| command.chain == Some(chain))
    {
        pending.pop_front();
        dropped += 1;
    }
    dropped
}

pub(crate) fn final_pending_line(streamed_output: &str, response: &str) -> Option<String> {
    if !streamed_output.is_empty() {
        Some(streamed_output.to_string())
    } else if !response.is_empty() {
        Some(response.to_string())
    } else {
        None
    }
}

pub(crate) fn request_cancelled_message() -> String {
    format!(
        "{}Request cancelled.{}",
        render::ANSI_FG_LIGHT_RED,
        render::ANSI_RESET
    )
}

/// The transcript line that says this turn's answer stopped at the server's
/// response-length cap.
///
/// The same sentence `-p` prints under its timings
/// ([`StreamMetrics::cut_off_notice`]), styled like the cancellation notice
/// beside it: something the *server* did to the answer, not something the
/// model said, so it must not read as part of the reply. Amber rather than
/// red — nothing failed, the answer is simply not all of the answer.
pub(crate) fn truncated_notice_line(notice: &str) -> String {
    format!("{}{}{}", render::ANSI_FG_CODE, notice, render::ANSI_RESET)
}

/// Pushes a finished turn's answer into the transcript, followed by the
/// truncation notice when the server cut it short.
///
/// The order is the whole point, and is why this cannot live inside the wait
/// loop: the notice is *about* the answer, so it can only be pushed once the
/// answer has been. Shared by both of the terminal interface's response paths
/// — a turn awaited in place and one resumed from a parked tab — so a cut-off
/// answer cannot be reported on one and silently accepted on the other.
pub(crate) fn push_answer(output_state: &mut OutputState, answer: &str, cut_off: Option<&str>) {
    output_state.push_markdown(answer);
    if let Some(notice) = cut_off {
        output_state.push_text(&truncated_notice_line(notice));
    }
}

/// Run the step a command asked to follow its model turn and show the result
/// under the answer — `git rebase --continue` after `/create_patch`, say.
pub(crate) fn push_after_turn(
    output_state: &mut OutputState,
    step: crate::commands::AfterTurn,
    workspace: &std::path::Path,
    answer: &str,
) {
    match crate::dispatch::run_after_turn(step, workspace, answer) {
        Ok(text) => output_state.push_text(&text),
        Err(err) => output_state.push_text(&format!("Error: {err:#}")),
    }
}

pub(crate) fn preserve_cancelled_output(output_state: &mut OutputState, partial_output: &str) {
    if !partial_output.is_empty() {
        output_state.push_markdown(partial_output);
    }
    output_state.push_text(&request_cancelled_message());
}

#[cfg(test)]
mod tests {
    use super::*;
    use orangu::llm::StreamPromptProgress;
    use orangu::tui::TranscriptLine;
    use std::time::Duration;

    #[test]
    fn final_pending_line_keeps_visible_output() {
        assert_eq!(
            final_pending_line("streamed reply", "final reply").as_deref(),
            Some("streamed reply")
        );
        assert_eq!(
            final_pending_line("", "final reply").as_deref(),
            Some("final reply")
        );
        assert_eq!(final_pending_line("", ""), None);
    }

    #[test]
    fn cancelled_output_preserves_partial_reply_and_uses_light_red_notice() {
        let mut output_state = OutputState::default();

        preserve_cancelled_output(&mut output_state, "partial reply");

        assert_eq!(
            output_state.lines(),
            &[
                TranscriptLine::Plain("partial reply".to_string()),
                TranscriptLine::Plain(request_cancelled_message()),
            ]
        );
    }

    /// A cut-off answer says so, *under* the answer it is about — and an
    /// ordinary one stays quiet, so the notice never becomes noise.
    #[test]
    fn a_truncated_answer_is_followed_by_the_notice() {
        let mut output_state = OutputState::default();
        push_answer(&mut output_state, "half an answer", Some("cut off"));
        assert_eq!(
            output_state.lines(),
            &[
                TranscriptLine::Plain("half an answer".to_string()),
                TranscriptLine::Plain(truncated_notice_line("cut off")),
            ]
        );

        let mut output_state = OutputState::default();
        push_answer(&mut output_state, "a whole answer", None);
        assert_eq!(
            output_state.lines(),
            &[TranscriptLine::Plain("a whole answer".to_string())]
        );
    }

    #[test]
    fn format_pending_list_numbers_commands_from_one() {
        assert_eq!(
            format_pending_list(&VecDeque::new()),
            "No pending commands."
        );

        let pending = VecDeque::from(vec![
            PendingCommand::typed("first"),
            PendingCommand {
                text: "second".to_string(),
                chain: Some(7),
                notification: false,
            },
        ]);
        assert_eq!(
            format_pending_list(&pending),
            "Pending commands:\n  1. first\n  2. second  (scheduled)"
        );

        // A subagent report shows its first line only.
        let pending = VecDeque::from(vec![PendingCommand::notification(
            "<subagent-notification task=\"t1\">\nlong report\n</subagent-notification>",
        )]);
        assert_eq!(
            format_pending_list(&pending),
            "Pending commands:\n  1. <subagent-notification task=\"t1\">  (subagent report)"
        );
    }

    #[test]
    fn apply_pending_delete_removes_by_one_based_index() {
        let mut pending = VecDeque::from(vec![
            PendingCommand::typed("first"),
            PendingCommand::typed("second"),
            PendingCommand::typed("third"),
        ]);
        let mut output_state = OutputState::default();

        // The 1-based index matches the displayed numbering: index 2 drops
        // "second", leaving the rest in order.
        apply_pending_delete(2, &mut pending, &mut output_state);
        assert_eq!(
            pending,
            VecDeque::from(vec![
                PendingCommand::typed("first"),
                PendingCommand::typed("third")
            ])
        );
        assert_eq!(
            output_state.lines(),
            &[TranscriptLine::Plain("Removed: second".to_string())]
        );

        // Out-of-range indices (including 0) remove nothing.
        for index in [0, 3] {
            let before = pending.clone();
            apply_pending_delete(index, &mut pending, &mut output_state);
            assert_eq!(pending, before, "index {index} should not remove anything");
        }
    }

    #[test]
    fn drop_chain_remainder_only_drops_the_leading_chain() {
        let mut pending = VecDeque::from(vec![
            PendingCommand {
                text: "export auto review".to_string(),
                chain: Some(1),
                notification: false,
            },
            PendingCommand {
                text: "/statistics".to_string(),
                chain: Some(2),
                notification: false,
            },
            PendingCommand::typed("typed later"),
        ]);
        // Chain 1's remainder is dropped; chain 2 and the typed command stay.
        assert_eq!(drop_chain_remainder(&mut pending, 1), 1);
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].chain, Some(2));
        // A chain with no queued remainder drops nothing.
        assert_eq!(drop_chain_remainder(&mut pending, 1), 0);
    }

    #[test]
    fn ctrl_b_moves_subagents_to_the_background() {
        assert!(is_move_to_background(&Event::Key(KeyEvent::new(
            KeyCode::Char('b'),
            KeyModifiers::CONTROL
        ))));
        assert!(!is_move_to_background(&Event::Key(KeyEvent::new(
            KeyCode::Char('b'),
            KeyModifiers::NONE
        ))));
    }

    #[test]
    fn wait_cancel_escape_only_matches_escape_press() {
        assert!(is_wait_cancel_escape(&Event::Key(KeyEvent::new(
            KeyCode::Esc,
            KeyModifiers::NONE
        ))));
        assert!(!is_wait_cancel_escape(&Event::Key(
            KeyEvent::new_with_kind(KeyCode::Esc, KeyModifiers::NONE, KeyEventKind::Repeat)
        )));
        assert!(!is_wait_cancel_escape(&Event::Key(KeyEvent::new(
            KeyCode::Enter,
            KeyModifiers::NONE
        ))));
    }

    #[test]
    fn llama_cpp_left_status_shows_prefill_cache_progress_during_prefill() {
        let _profile = LlmConfiguration {
            model: "model".to_string(),
            endpoint: "http://localhost:8080/v1".to_string(),
            role: "all".to_string(),
            api_key: None,
            request_timeout_seconds: 30,
            max_tool_rounds: 10,
            review_max_tokens: 512,
            review_confidence_threshold: 80,
            security_confidence_threshold: 50,
            review_sanitize: Default::default(),
            review_sanitize_timeout: 1_800,
            review_sanitize_alloc_failures: 8,
            code_max_tokens: 0,
            system_prompt: "".to_string(),
            model_verbosity: None,
            speech: None,
        };

        // Still in prefill (no output yet) with cache progress reported: shows
        // the cache-hit percentage rather than the plain thinking spinner.
        let prefill = render_left_status(
            "",
            &StreamMetrics {
                prompt_progress: Some(StreamPromptProgress {
                    total: 100,
                    cache: 20,
                    processed: 60,
                    time_ms: 2_000,
                }),
                prompt_per_second: Some(15.0),
                predicted_per_second: None,
                truncated: false,
                usage: None,
                context_full: None,
            },
            None,
            Duration::from_secs(2),
            0,
        )
        .expect("prefill status");
        assert!(prefill.rendered.contains("20% cached"));
        assert!(prefill.rendered.contains("60/100 tok"));
        assert!(prefill.rendered.contains("(2s)"));

        // Still in prefill with no progress reported yet (e.g. a non-llama.cpp
        // server, or before the first progress event arrives): plain spinner.
        let thinking = render_left_status(
            "",
            &StreamMetrics {
                prompt_progress: None,
                prompt_per_second: None,
                predicted_per_second: None,
                truncated: false,
                usage: None,
                context_full: None,
            },
            None,
            Duration::from_secs(2),
            0,
        )
        .expect("thinking status");
        for ch in "Thinking".chars() {
            assert!(thinking.rendered.contains(ch));
        }
        assert!(thinking.rendered.contains("(2s)"));
        assert_eq!(thinking.visible_width, "Thinking (2s)".chars().count());

        let working = render_left_status(
            "hello",
            &StreamMetrics {
                prompt_progress: None,
                prompt_per_second: Some(15.0),
                predicted_per_second: Some(42.5),
                truncated: false,
                usage: None,
                context_full: None,
            },
            None,
            Duration::from_secs(2),
            1,
        )
        .expect("working status");
        for ch in "Working".chars() {
            assert!(working.rendered.contains(ch));
        }
        assert!(working.rendered.contains("42.5 t/s"));
        assert!(working.rendered.contains("(2s)"));
        assert_eq!(
            working.visible_width,
            "Working @ 42.5 t/s (2s)".chars().count()
        );
    }
}
