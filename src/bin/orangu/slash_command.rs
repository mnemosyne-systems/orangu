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

use strum_macros::{AsRefStr, EnumIter, EnumString, IntoStaticStr};

/// Commands that can be invoked by starting a message with a leading slash.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, EnumString, EnumIter, AsRefStr, IntoStaticStr,
)]
#[strum(serialize_all = "snake_case")]
pub enum SlashCommand {
    Help,
    Disconnect,
    Reload,
    Restart,
    ListFiles,
    ShowFile,
    Tools,
    Mcp,
    Model,
    Server,
    Information,
    Diff,
    Grep,
    Search,
    Infill,
    Review,
    Status,
    Log,
    Show,
    Fetch,
    AddRepository,
    Pull,
    Comment,
    Close,
    Issue,
    GetComments,
    Prune,
    Rebase,
    Merge,
    Branch,
    Restore,
    AutoReview,
    CreatePatch,
    Duplicates,
    Export,
    CreateFile,
    DeleteFile,
    MoveFile,
    Convert,
    CreateDirectory,
    MoveDirectory,
    DeleteDirectory,
    CherryPick,
    Revert,
    Commit,
    Amend,
    PullRequest,
    Push,
    InitRepo,
    Squash,
    Stash,
    Bisect,
    OpenFile,
    Pending,
    Session,
    Workspace,
    CreateWorkspace,
    DeleteWorkspace,
    Manual,
    Usage,
    Statistics,
    Schedule,
    Build,
    Test,
    Shell,
    Skills,
    Knowledge,
    Agents,
    Tasks,
    Fork,
    Plan,
    Developer,
    Committer,
    Graph,
    Clear,
    Compact,
    Permissions,
    Undo,
    Rewind,
    Copy,
    Theme,
    License,
    Quit,
}

impl SlashCommand {
    /// User-visible description shown in the popup.
    pub fn description(self) -> &'static str {
        match self {
            SlashCommand::Help => "Shows the list of available commands",
            SlashCommand::Disconnect => "Disconnects from the current server",
            SlashCommand::Reload => "Restores configured model and server",
            SlashCommand::Restart => "Restarts orangu in place",
            SlashCommand::ListFiles => "Lists the workspace files as a tree",
            SlashCommand::ShowFile => "Shows the contents of a workspace file",
            SlashCommand::Tools => "Lists the model-facing workspace tools",
            SlashCommand::Mcp => "Shows MCP server status and discovered tools",
            SlashCommand::Model => "Selects the model used for requests",
            SlashCommand::Server => "Selects the server orangu talks to",
            SlashCommand::Information => {
                "Reports which OpenAI/orangu-server capabilities are available"
            }
            SlashCommand::Diff => "Shows git diff",
            SlashCommand::Grep => "Searches using git grep",
            SlashCommand::Search => "Semantic code search over the embedding index",
            SlashCommand::Infill => "Shows what the model would write at a place in a file",
            SlashCommand::Review => "Opens a split view for code review",
            SlashCommand::Status => "Shows git status",
            SlashCommand::Log => "Shows git log",
            SlashCommand::Show => "Shows a commit (git show)",
            SlashCommand::Fetch => "Fetches from remote",
            SlashCommand::AddRepository => {
                "Adds another user's copy of this project as a tracking branch"
            }
            SlashCommand::Pull => "Pulls from remote",
            SlashCommand::Comment => "Creates a comment",
            SlashCommand::Close => "Closes an issue or PR",
            SlashCommand::Issue => "Manages issues",
            SlashCommand::GetComments => "Fetches comments",
            SlashCommand::Prune => "Deletes older session directories",
            SlashCommand::Rebase => "Rebases the current branch",
            SlashCommand::Merge => "Merges a branch",
            SlashCommand::Branch => "Manages git branches",
            SlashCommand::Restore => "Restores working tree files",
            SlashCommand::AutoReview => "Runs an LLM-driven branch review",
            SlashCommand::CreatePatch => {
                "Fixes the latest review, merge conflicts or failing tests"
            }
            SlashCommand::Duplicates => "Finds duplicated Rust/C functions",
            SlashCommand::Export => "Writes session or review to a PDF",
            SlashCommand::CreateFile => {
                "Creates a file, with optional content and permissions (also stages an existing one)"
            }
            SlashCommand::DeleteFile => "Deletes a file",
            SlashCommand::MoveFile => "Moves a file",
            SlashCommand::Convert => {
                "Converts a document by file extension, e.g. Markdown to PDF or ODT to DOCX"
            }
            SlashCommand::CreateDirectory => "Creates a directory, with optional permissions",
            SlashCommand::MoveDirectory => "Moves a directory and everything under it",
            SlashCommand::DeleteDirectory => "Deletes an empty directory",
            SlashCommand::CherryPick => "Cherry-picks a commit",
            SlashCommand::Revert => "Reverts a commit",
            SlashCommand::Commit => "Commits changes",
            SlashCommand::Amend => "Amends the last commit",
            SlashCommand::PullRequest => "Creates a pull request",
            SlashCommand::Push => "Pushes to remote",
            SlashCommand::InitRepo => "Initializes a git repository",
            SlashCommand::Squash => "Squashes commits",
            SlashCommand::Stash => "Manages git stash",
            SlashCommand::Bisect => "Manages git bisect",
            SlashCommand::OpenFile => "Opens a workspace file in your editor",
            SlashCommand::Pending => "Manages pending commands",
            SlashCommand::Session => "Lists, switches, and opens sessions",
            SlashCommand::Workspace => "Manages workspaces",
            SlashCommand::CreateWorkspace => "Creates a workspace",
            SlashCommand::DeleteWorkspace => "Closes the active workspace tab",
            SlashCommand::Manual => "Opens the built-in manual",
            SlashCommand::Usage => "Shows token usage statistics",
            SlashCommand::Statistics => {
                "Shows persistent, cross-session activity history and a daily heatmap"
            }
            SlashCommand::Schedule => "Lists the cron-style scheduled jobs from ~/.orangu/schedule",
            SlashCommand::Build => "Builds the workspace project",
            SlashCommand::Test => "Runs the workspace tests",
            SlashCommand::Shell => "Executes a shell command",
            SlashCommand::Skills => "Lists the discovered Agent Skills",
            SlashCommand::Knowledge => {
                "Lists the knowledge bundles, or what in them is stale, deprecated or unverified"
            }
            SlashCommand::Agents => "Lists the custom subagents, optionally matching search words",
            SlashCommand::Tasks => {
                "Lists this conversation's subagent tasks, shows one, or stops one"
            }
            SlashCommand::Fork => "Forks the conversation into a background subagent with a task",
            SlashCommand::Plan => "Toggles plan mode: read-only until you approve a plan",
            SlashCommand::Developer => "Puts the prompt in developer mode (the default)",
            SlashCommand::Committer => "Puts the prompt in committer mode: the merge flow",
            SlashCommand::Graph => {
                "Generates an HTML visualization of the codebase Knowledge Graph"
            }
            SlashCommand::Clear => "Clears the terminal screen",
            SlashCommand::Compact => "Drops old tool output from the conversation",
            SlashCommand::Permissions => {
                "Lists and revokes the MCP tools and shell commands allowed for this session"
            }
            SlashCommand::Undo => "Puts back the files the agent's last turn changed",
            SlashCommand::Rewind => "Puts the files back as they were before an earlier turn",
            SlashCommand::Copy => {
                "Copies the latest response as Markdown, `all` the console, `to <file>` to a file"
            }
            SlashCommand::Theme => "Switches the active TUI theme",
            SlashCommand::License => "Chooses the licence generated code is written under",
            SlashCommand::Quit => "Exits the application",
        }
    }

    /// Command string with the leading '/'.
    pub fn command(self) -> String {
        let name: &'static str = self.into();
        format!("/{}", name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use strum::IntoEnumIterator;

    /// `/help`'s text is hand-written while the dropdown, the ghost and the
    /// completion all read this enum, so the two drift — `/license` was in
    /// every generated surface and in none of `/help`. Every command has to
    /// appear in the help text.
    #[test]
    fn every_command_appears_in_the_help_text() {
        let help = orangu::tui::help_text();
        let missing: Vec<String> = SlashCommand::iter()
            .map(SlashCommand::command)
            .filter(|command| !help.contains(command.as_str()))
            .collect();
        assert!(missing.is_empty(), "not documented in /help: {missing:?}");
    }

    /// And a description, since that is what the dropdown shows.
    #[test]
    fn every_command_has_a_description() {
        for command in SlashCommand::iter() {
            assert!(
                !command.description().trim().is_empty(),
                "{command:?} has no description"
            );
        }
    }
}
