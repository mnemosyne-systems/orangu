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

//! The microphone (`Ctrl+S`) and answers read aloud. Sound is recorded and
//! played by the system's own tools, run as child processes; the event loops
//! call [`Speech::tick`], which never waits.

use crate::input::{InputState, OutputState};
use anyhow::{Context, Result, anyhow};
use crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use orangu::{
    config::{ClientAppConfiguration, LlmConfiguration, OutputMode},
    llm::normalized_openai_endpoint,
    speech::{spoken_text, unspoken_reason, wav},
    tui::StatusFragment,
};
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use tokio::task::JoinHandle;

/// How often the event loops call [`Speech::tick`] while it is active.
pub(crate) const TICK: Duration = Duration::from_millis(100);

const SAMPLE_RATE: u32 = 16_000;
const SILENCE_STOP: Duration = Duration::from_millis(1_500);
/// Recording stops when nobody has spoken by then.
const NOTHING_HEARD: Duration = Duration::from_secs(10);
/// The server takes 25 MB, about 13 minutes.
const LONGEST: Duration = Duration::from_secs(600);
/// Kept recording after a stop by hand: the tools deliver sound a little late.
const TAIL: Duration = Duration::from_millis(250);
const CUT_SHORT: &str =
    "The speech stopped at the server's length limit; the rest of the answer is not read aloud.";

struct Tool {
    program: &'static str,
    args: &'static [&'static str],
}

const PIPEWIRE_RECORD: Tool = Tool {
    program: "pw-record",
    args: &["--rate", "16000", "--channels", "1", "--format", "s16"],
};
const PULSE_RECORD: Tool = Tool {
    program: "parecord",
    args: &[
        "--file-format=wav",
        "--format=s16le",
        "--rate=16000",
        "--channels=1",
        "--latency-msec=50",
    ],
};
const ALSA_RECORD: Tool = Tool {
    program: "arecord",
    args: &["-q", "-t", "wav", "-f", "S16_LE", "-r", "16000", "-c", "1"],
};
const PIPEWIRE_PLAY: Tool = Tool {
    program: "pw-play",
    args: &[],
};
const PULSE_PLAY: Tool = Tool {
    program: "paplay",
    args: &[],
};
const ALSA_PLAY: Tool = Tool {
    program: "aplay",
    args: &["-q"],
};
const MAC_PLAY: Tool = Tool {
    program: "afplay",
    args: &[],
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Platform {
    Linux,
    /// Sound reaches Windows through PulseAudio alone.
    Wsl,
    Mac,
    Other,
}

impl Platform {
    fn current() -> Self {
        if cfg!(target_os = "macos") {
            Self::Mac
        } else if !cfg!(target_os = "linux") {
            Self::Other
        } else if std::env::var_os("WSL_DISTRO_NAME").is_some() {
            Self::Wsl
        } else {
            Self::Linux
        }
    }

    fn recorder(self, found: impl Fn(&str) -> bool) -> Result<&'static Tool, String> {
        let tools: &[&'static Tool] = match self {
            Self::Linux => &[&PIPEWIRE_RECORD, &PULSE_RECORD, &ALSA_RECORD],
            Self::Wsl => &[&PULSE_RECORD],
            Self::Mac => return Err("Recording is not available on macOS yet".to_string()),
            Self::Other => return Err("Recording is not available on this system yet".to_string()),
        };
        self.first(tools, "Recording", found)
    }

    fn player(self, found: impl Fn(&str) -> bool) -> Result<&'static Tool, String> {
        let tools: &[&'static Tool] = match self {
            Self::Linux => &[&PIPEWIRE_PLAY, &PULSE_PLAY, &ALSA_PLAY],
            Self::Wsl => &[&PULSE_PLAY],
            Self::Mac => &[&MAC_PLAY],
            Self::Other => return Err("Playback is not available on this system yet".to_string()),
        };
        self.first(tools, "Playback", found)
    }

    fn first(
        self,
        tools: &[&'static Tool],
        what: &str,
        found: impl Fn(&str) -> bool,
    ) -> Result<&'static Tool, String> {
        tools
            .iter()
            .find(|tool| found(tool.program))
            .copied()
            .ok_or_else(|| {
                let names: Vec<&str> = tools.iter().map(|tool| tool.program).collect();
                let install = match self {
                    Self::Mac => "",
                    Self::Wsl => " (install pulseaudio-utils)",
                    _ => " (install pipewire, pulseaudio-utils or alsa-utils)",
                };
                format!("{what} needs {}{install}", names.join(", "))
            })
    }
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(program).is_file()))
}

/// A directory only this user can read, removed when dropped.
struct PrivateDir(PathBuf);

impl PrivateDir {
    fn new() -> Result<Self> {
        let base = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|dir| dir.is_dir())
            .unwrap_or_else(std::env::temp_dir);
        let make = |base: &Path| {
            remove_orphans(base);
            let path = base.join(format!(
                "{ORPHAN_PREFIX}{}-{}",
                std::process::id(),
                uuid::Uuid::new_v4()
            ));
            let builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            let builder = {
                let mut builder = builder;
                std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
                builder
            };
            builder.create(&path).map(|()| path)
        };
        make(&base)
            .or_else(|_| make(&std::env::temp_dir()))
            .map(Self)
            .context("could not create a directory for the sound")
    }
}

const ORPHAN_PREFIX: &str = "orangu-speech-";

/// Removes the sound left by an orangu that was killed.
fn remove_orphans(base: &Path) {
    let Ok(entries) = std::fs::read_dir(base) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let owner = name
            .to_str()
            .and_then(|name| name.strip_prefix(ORPHAN_PREFIX))
            .and_then(|rest| rest.split_once('-'))
            .and_then(|(pid, _)| pid.parse::<u32>().ok());
        if owner.is_some_and(|pid| !running(pid)) {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

#[cfg(unix)]
fn running(pid: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(pid) else {
        return false;
    };
    // SAFETY: signal 0 only checks that the process exists.
    let found = unsafe { libc::kill(pid, 0) } == 0;
    found || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

#[cfg(not(unix))]
fn running(_pid: u32) -> bool {
    true
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A recorder or player on one file, stopped when dropped.
struct Process {
    child: Child,
    program: &'static str,
    file: PathBuf,
    log: File,
    /// Gone once the tool holds the file, so that being killed leaves no
    /// sound behind.
    dir: Option<PrivateDir>,
}

impl Process {
    fn spawn(tool: &'static Tool, sound: Option<&[u8]>) -> Result<Self> {
        let dir = PrivateDir::new()?;
        let file = dir.0.join("sound.wav");
        if let Some(sound) = sound {
            std::fs::write(&file, sound)?;
        }
        let log = File::options()
            .read(true)
            .append(true)
            .create_new(true)
            .open(dir.0.join("log"))?;
        let mut command = Command::new(tool.program);
        command
            .args(tool.args)
            .arg(&file)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(log.try_clone()?);
        #[cfg(target_os = "linux")]
        orangu::child::die_with_parent(&mut command, libc::SIGKILL);
        let child = command
            .spawn()
            .with_context(|| format!("could not start {}", tool.program))?;
        Ok(Self {
            child,
            program: tool.program,
            file,
            log,
            dir: Some(dir),
        })
    }

    /// Whether the tool has the file open; unknown, so no, without `/proc`.
    fn holds_file(&self) -> bool {
        let Ok(file) = self.file.canonicalize() else {
            return false;
        };
        std::fs::read_dir(format!("/proc/{}/fd", self.child.id())).is_ok_and(|open| {
            open.flatten()
                .any(|fd| std::fs::read_link(fd.path()).is_ok_and(|held| held == file))
        })
    }

    /// `None` while it runs, then whether it went well.
    fn ended(&mut self) -> Option<Result<(), String>> {
        let status = self.child.try_wait().ok().flatten()?;
        Some(if status.success() {
            Ok(())
        } else {
            let mut log = String::new();
            let _ = self.log.rewind();
            let _ = self.log.read_to_string(&mut log);
            let reason = log.lines().rfind(|line| !line.trim().is_empty());
            Err(format!(
                "{} failed: {}",
                self.program,
                reason.map_or_else(|| status.to_string(), |line| line.trim().to_string())
            ))
        })
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Where the samples of a WAV that is still being written begin.
fn data_start(bytes: &[u8]) -> Option<usize> {
    let mut at = 12;
    loop {
        let id = bytes.get(at..at + 4)?;
        let size = u32::from_le_bytes(bytes.get(at + 4..at + 8)?.try_into().ok()?) as usize;
        if id == b"data" {
            return Some(at + 8);
        }
        at += 8 + size + size % 2;
    }
}

/// Finds the end of speech from the loudness of 20 ms frames.
#[derive(Default)]
struct Levels {
    frames: Vec<f32>,
    partial: Vec<i16>,
}

impl Levels {
    const FRAME: usize = SAMPLE_RATE as usize / 50;
    /// The start-of-recording beep is not speech.
    const SKIP: usize = 15;

    fn push(&mut self, samples: &[i16]) {
        self.partial.extend_from_slice(samples);
        let whole = self.partial.len() / Self::FRAME * Self::FRAME;
        for frame in self.partial[..whole].as_chunks::<{ Self::FRAME }>().0 {
            let energy: f32 = frame
                .iter()
                .map(|&s| (f32::from(s) / 32768.0).powi(2))
                .sum();
            self.frames.push((energy / Self::FRAME as f32).sqrt());
        }
        self.partial.drain(..whole);
    }

    /// How long it has been silent since someone spoke; `None` before that.
    fn silence(&self) -> Option<Duration> {
        self.since_louder(0.004, 0.03)
    }

    /// Whether anything stands out from the room, a soft voice included: a
    /// model finds words in a recording of nothing but noise.
    fn spoken(&self) -> bool {
        self.since_louder(0.0015, 0.03).is_some()
    }

    /// The time since the last sound three times as loud as the room, with
    /// that loudness kept between `least` and `most`.
    fn since_louder(&self, least: f32, most: f32) -> Option<Duration> {
        let heard = self.frames.get(Self::SKIP..)?;
        let mut sorted = heard.to_vec();
        sorted.sort_by(f32::total_cmp);
        let floor = *sorted.get(sorted.len() / 10)?;
        let threshold = (floor * 3.0).clamp(least, most);
        let loud: Vec<usize> = (1..heard.len())
            .filter(|&i| heard[i] > threshold && heard[i - 1] > threshold)
            .collect();
        (loud.len() >= 8)
            .then(|| Duration::from_millis(20) * (heard.len() - 1 - loud.last().unwrap()) as u32)
    }
}

struct Recording {
    process: Process,
    started: Instant,
    /// Set by the second `Ctrl+S`.
    stop_at: Option<Instant>,
    /// The sound, kept open after its name is gone.
    sound: Option<File>,
    header: Vec<u8>,
    read: u64,
    samples: Vec<i16>,
    odd: Option<u8>,
    levels: Levels,
}

impl Recording {
    fn start(tool: &'static Tool) -> Result<Self> {
        Ok(Self {
            process: Process::spawn(tool, None)?,
            started: Instant::now(),
            stop_at: None,
            sound: None,
            header: Vec::new(),
            read: 0,
            samples: Vec::new(),
            odd: None,
            levels: Levels::default(),
        })
    }

    fn read_new(&mut self) {
        let mut bytes = Vec::new();
        if self.sound.is_none()
            && self.process.holds_file()
            && let Ok(file) = File::open(&self.process.file)
        {
            self.sound = Some(file);
            self.process.dir = None;
        }
        let by_name = match self.sound {
            Some(_) => None,
            None => File::open(&self.process.file).ok(),
        };
        if let Some(mut file) = self.sound.as_ref().or(by_name.as_ref())
            && file.seek(SeekFrom::Start(self.read)).is_ok()
        {
            let _ = file.read_to_end(&mut bytes);
        }
        self.read += bytes.len() as u64;
        self.take(bytes);
    }

    fn take(&mut self, mut bytes: Vec<u8>) {
        if self.samples.is_empty() && self.odd.is_none() {
            self.header.append(&mut bytes);
            let Some(start) = data_start(&self.header) else {
                return;
            };
            bytes = self.header.split_off(start);
        }
        if let Some(odd) = self.odd.take() {
            bytes.insert(0, odd);
        }
        if bytes.len() % 2 == 1 {
            self.odd = bytes.pop();
        }
        let new: Vec<i16> = bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| i16::from_le_bytes(b))
            .collect();
        self.levels.push(&new);
        self.samples.extend(new);
    }
}

enum Microphone {
    Idle,
    Recording(Box<Recording>),
    Transcribing(JoinHandle<Result<Transcript>>),
}

enum Playback {
    Idle,
    Preparing(JoinHandle<Result<Clip>>),
    Playing(Process),
}

#[derive(Debug, PartialEq, Eq)]
struct Transcript {
    text: String,
    language: Option<String>,
}

/// The connection sound is sent to and spoken by.
#[derive(Clone)]
struct Server {
    section: String,
    base: String,
    api_key: Option<String>,
    speech: Option<String>,
    timeout: Duration,
}

impl Server {
    fn post(&self, path: &str) -> reqwest::RequestBuilder {
        let request = reqwest::Client::new()
            .post(format!("{}/v1/audio/{path}", self.base))
            .timeout(self.timeout);
        match &self.api_key {
            Some(key) => request.bearer_auth(key),
            None => request,
        }
    }
}

async fn accepted(response: reqwest::Response) -> Result<reqwest::Response> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let body = response.text().await.unwrap_or_default();
    let message = serde_json::from_str::<serde_json::Value>(&body)
        .ok()
        .and_then(|json| Some(json["error"]["message"].as_str()?.to_string()))
        .unwrap_or(body);
    Err(match message.trim() {
        "" => anyhow!("the server answered {status}"),
        message => anyhow!("{message}"),
    })
}

async fn transcribe(
    server: Server,
    model: String,
    language: Option<String>,
    sound: Vec<u8>,
) -> Result<Transcript> {
    let file = reqwest::multipart::Part::bytes(sound)
        .file_name("speech.wav")
        .mime_str("audio/wav")?;
    let mut form = reqwest::multipart::Form::new()
        .part("file", file)
        .text("model", model)
        .text("response_format", "json");
    if let Some(language) = language {
        form = form.text("language", language);
    }
    let response = server.post("transcriptions").multipart(form).send().await?;
    let json: serde_json::Value = accepted(response).await?.json().await?;
    let text = |key: &str| json[key].as_str().map(str::trim).filter(|t| !t.is_empty());
    Ok(Transcript {
        text: text("text").unwrap_or_default().to_string(),
        language: text("language").map(str::to_lowercase),
    })
}

struct Clip {
    sound: Vec<u8>,
    /// The server stopped it at its length limit.
    cut_short: bool,
}

async fn synthesise(server: Server, text: String, language: Option<String>) -> Result<Clip> {
    let mut body = serde_json::json!({
        "model": "tts",
        "input": text,
        "response_format": "wav",
    });
    if let Some(language) = language {
        body["language"] = language.into();
    }
    let response = server.post("speech").json(&body).send().await?;
    let response = accepted(response).await?;
    Ok(Clip {
        cut_short: response
            .headers()
            .get("x-orangu-finished")
            .is_some_and(|finished| finished == "false"),
        sound: response.bytes().await?.to_vec(),
    })
}

/// What a [`Speech::tick`] changed.
#[derive(Default)]
pub(crate) struct Tick {
    pub(crate) redraw: bool,
    /// The input line, when a transcript sent it.
    pub(crate) submitted: Option<String>,
}

pub(crate) struct Speech {
    language: Option<String>,
    reply_language: Option<String>,
    output: OutputMode,
    auto_send: bool,
    server: Option<Server>,
    microphone: Microphone,
    playback: Playback,
    /// The last transcript: the answer to it is in its language.
    heard: Option<Transcript>,
    answer_language: Option<String>,
    shown: Option<String>,
}

impl Speech {
    pub(crate) fn new(config: &ClientAppConfiguration) -> Self {
        Self {
            language: config.speech_language.clone(),
            reply_language: config.reply_language.clone(),
            output: config.output,
            auto_send: config.auto_send,
            server: None,
            microphone: Microphone::Idle,
            playback: Playback::Idle,
            heard: None,
            answer_language: None,
            shown: None,
        }
    }

    /// The server the active tab talks to, `None` while disconnected.
    pub(crate) fn set_server(
        &mut self,
        section: &str,
        profile: Option<&LlmConfiguration>,
        endpoint: Option<&str>,
    ) {
        self.server = profile.zip(endpoint).map(|(profile, endpoint)| Server {
            section: section.to_string(),
            base: normalized_openai_endpoint(endpoint),
            api_key: profile.api_key.clone(),
            speech: profile.speech.clone(),
            timeout: Duration::from_secs(profile.request_timeout_seconds),
        });
    }

    pub(crate) fn active(&self) -> bool {
        !matches!(
            (&self.microphone, &self.playback),
            (Microphone::Idle, Playback::Idle)
        )
    }

    pub(crate) fn status(&self) -> Option<StatusFragment> {
        self.status_text().map(StatusFragment::plain)
    }

    fn status_text(&self) -> Option<String> {
        match (&self.microphone, &self.playback) {
            (Microphone::Recording(recording), _) => Some(format!(
                "Listening, {} s",
                recording.started.elapsed().as_secs()
            )),
            (Microphone::Transcribing(_), _) => Some("Transcribing".to_string()),
            (_, Playback::Preparing(_)) => Some("Preparing speech (Esc to stop)".to_string()),
            (_, Playback::Playing(_)) => Some("Speaking (Esc to stop)".to_string()),
            _ => None,
        }
    }

    /// Takes `Ctrl+S`, and `Esc` while there is something to stop. Returns
    /// whether the key was taken.
    pub(crate) fn key(&mut self, event: &Event, output_state: &mut OutputState) -> bool {
        let Event::Key(KeyEvent {
            code,
            modifiers,
            kind: KeyEventKind::Press,
            ..
        }) = event
        else {
            return false;
        };
        match (code, *modifiers) {
            (KeyCode::Char('s'), KeyModifiers::CONTROL) => {
                if let Err(message) = self.toggle() {
                    output_state.push_text(&message);
                    output_state.reset_scroll();
                }
                true
            }
            (KeyCode::Esc, _) if self.active() => {
                self.stop();
                true
            }
            _ => false,
        }
    }

    fn toggle(&mut self) -> Result<(), String> {
        match &mut self.microphone {
            Microphone::Recording(recording) => {
                recording.stop_at.get_or_insert(Instant::now() + TAIL);
                return Ok(());
            }
            Microphone::Transcribing(_) => return Ok(()),
            Microphone::Idle => {}
        }
        let server = self
            .server
            .as_ref()
            .ok_or("The microphone needs a server; connect to one with /server.")?;
        if server.speech.is_none() {
            return Err(format!(
                "The microphone needs `speech` in the [{}] section of orangu.conf.",
                server.section
            ));
        }
        let tool = Platform::current()
            .recorder(on_path)
            .map_err(|message| format!("{message}."))?;
        self.stop_playback();
        self.microphone = Microphone::Recording(Box::new(
            Recording::start(tool).map_err(|err| format!("{err:#}."))?,
        ));
        crate::terminal::ring_terminal_bell();
        let _ = std::io::Write::flush(&mut std::io::stdout());
        Ok(())
    }

    /// Stops the recording, the transcription and the playback.
    pub(crate) fn stop(&mut self) {
        if let Microphone::Transcribing(task) = &self.microphone {
            task.abort();
        }
        self.microphone = Microphone::Idle;
        self.stop_playback();
    }

    fn stop_playback(&mut self) {
        if let Playback::Preparing(task) = &self.playback {
            task.abort();
        }
        self.playback = Playback::Idle;
    }

    /// A line typed while the microphone listens drops the recording.
    pub(crate) fn stop_recording(&mut self) {
        if matches!(self.microphone, Microphone::Recording(_)) {
            self.microphone = Microphone::Idle;
        }
    }

    /// A message is about to be answered: the last answer falls silent.
    pub(crate) fn message_sent(&mut self, message: &str) {
        self.stop_playback();
        self.answer_language = self
            .heard
            .take_if(|heard| message.contains(&heard.text))
            .and_then(|heard| heard.language);
    }

    /// Reads a turn's final answer aloud when `output = speech`.
    pub(crate) fn speak(&mut self, answer: &str, output_state: &mut OutputState) {
        if self.output != OutputMode::Speech {
            return;
        }
        self.stop_playback();
        let text = spoken_text(answer);
        let language = self.reply_language.clone();
        let expected = language.as_deref().or(self.answer_language.as_deref());
        let refused =
            unspoken_reason(expected, &text).or_else(|| Platform::current().player(on_path).err());
        if let Some(reason) = refused {
            output_state.push_text(&format!("Not spoken: {reason}."));
            return;
        }
        if let Some(server) = self.server.clone() {
            self.playback = Playback::Preparing(tokio::spawn(synthesise(server, text, language)));
        }
    }

    /// Moves everything on without waiting for any of it.
    pub(crate) async fn tick(
        &mut self,
        input_state: &mut InputState,
        output_state: &mut OutputState,
    ) -> Tick {
        let mut tick = Tick::default();
        match self.advance_microphone().await {
            Ok(None) => {}
            Ok(Some(transcript)) => {
                insert_transcript(input_state, &transcript.text);
                self.heard = Some(transcript);
                if self.auto_send {
                    tick.submitted = Some(std::mem::take(&mut input_state.buffer));
                    input_state.clear();
                }
                tick.redraw = true;
            }
            Err(err) => {
                output_state.push_text(&format!("{err:#}."));
                tick.redraw = true;
            }
        }
        match self.advance_playback().await {
            Ok(None) => {}
            Ok(Some(notice)) => {
                output_state.push_text(notice);
                tick.redraw = true;
            }
            Err(err) => {
                output_state.push_text(&format!("Not spoken: {err:#}."));
                tick.redraw = true;
            }
        }
        let status = self.status_text();
        if status != self.shown {
            self.shown = status;
            tick.redraw = true;
        }
        tick
    }

    async fn advance_microphone(&mut self) -> Result<Option<Transcript>> {
        match &mut self.microphone {
            Microphone::Idle => Ok(None),
            Microphone::Recording(recording) => {
                recording.read_new();
                let elapsed = recording.started.elapsed();
                let silence = recording.levels.silence();
                let ended = recording.process.ended();
                if recording.stop_at.is_none() && silence.is_none() && elapsed >= NOTHING_HEARD {
                    self.microphone = Microphone::Idle;
                    return Err(anyhow!("Nothing was heard"));
                }
                let done = ended.is_some()
                    || recording.stop_at.is_some_and(|at| Instant::now() >= at)
                    || silence.is_some_and(|silence| silence >= SILENCE_STOP)
                    || elapsed >= LONGEST;
                if !done {
                    return Ok(None);
                }
                let samples = std::mem::take(&mut recording.samples);
                let spoken = recording.levels.spoken();
                self.microphone = Microphone::Idle;
                if samples.iter().all(|&s| s == 0) {
                    return Err(match ended {
                        Some(Err(reason)) => anyhow!(reason),
                        _ => anyhow!("The microphone gave no sound"),
                    });
                }
                if !spoken {
                    return Err(anyhow!("No speech was heard"));
                }
                let server = self.server.clone().context("Disconnected")?;
                let model = server.speech.clone().unwrap_or_default();
                self.microphone = Microphone::Transcribing(tokio::spawn(transcribe(
                    server,
                    model,
                    self.language.clone(),
                    wav(&samples, SAMPLE_RATE),
                )));
                Ok(None)
            }
            Microphone::Transcribing(task) => {
                if !task.is_finished() {
                    return Ok(None);
                }
                let result = task.await;
                self.microphone = Microphone::Idle;
                let transcript = result?.context("Could not transcribe")?;
                if transcript.text.is_empty() {
                    return Err(anyhow!("No speech was heard"));
                }
                Ok(Some(transcript))
            }
        }
    }

    /// Returns what there is to say about the clip that starts to play.
    async fn advance_playback(&mut self) -> Result<Option<&'static str>> {
        match &mut self.playback {
            Playback::Idle => Ok(None),
            Playback::Preparing(task) => {
                if !task.is_finished() {
                    return Ok(None);
                }
                let result = task.await;
                self.playback = Playback::Idle;
                let clip = result??;
                let tool = Platform::current()
                    .player(on_path)
                    .map_err(|e| anyhow!(e))?;
                self.playback = Playback::Playing(Process::spawn(tool, Some(&clip.sound))?);
                Ok(clip.cut_short.then_some(CUT_SHORT))
            }
            Playback::Playing(process) => match process.ended() {
                None => {
                    if process.dir.is_some() && process.holds_file() {
                        process.dir = None;
                    }
                    Ok(None)
                }
                Some(result) => {
                    self.playback = Playback::Idle;
                    result.map(|()| None).map_err(|reason| anyhow!(reason))
                }
            },
        }
    }
}

impl Drop for Speech {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Puts a transcript at the cursor, apart from the words around it.
fn insert_transcript(input_state: &mut InputState, text: &str) {
    let (before, after) = input_state.buffer.split_at(input_state.cursor);
    let space = |next_to: Option<char>| match next_to {
        Some(c) if !c.is_whitespace() => " ",
        _ => "",
    };
    let text = format!(
        "{}{text}{}",
        space(before.chars().next_back()),
        space(after.chars().next())
    );
    input_state.insert_str(&text);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(milliseconds: usize, amplitude: f32) -> Vec<i16> {
        (0..milliseconds * 16)
            .map(|i| ((i as f32 * 0.17).sin() * amplitude * 32767.0) as i16)
            .collect()
    }

    #[test]
    fn the_first_tool_found_is_used() {
        let found = |names: &'static [&'static str]| move |name: &str| names.contains(&name);
        let recorder = |platform: Platform, names| {
            platform
                .recorder(found(names))
                .map(|tool| tool.program)
                .map_err(|e| e.to_string())
        };
        let linux = Platform::Linux;
        assert_eq!(
            recorder(linux, &["arecord", "pw-record", "parecord"]),
            Ok("pw-record")
        );
        assert_eq!(recorder(linux, &["arecord", "parecord"]), Ok("parecord"));
        assert_eq!(recorder(linux, &["arecord"]), Ok("arecord"));
        assert!(recorder(linux, &[]).unwrap_err().contains("pw-record"));
        assert_eq!(
            recorder(Platform::Wsl, &["pw-record", "parecord"]),
            Ok("parecord")
        );
        assert!(
            recorder(Platform::Wsl, &["pw-record"])
                .unwrap_err()
                .contains("pulseaudio-utils")
        );
        assert!(
            recorder(Platform::Mac, &["afplay"])
                .unwrap_err()
                .contains("macOS")
        );

        let player = |platform: Platform, names| platform.player(found(names)).map(|t| t.program);
        assert_eq!(player(linux, &["aplay", "paplay"]), Ok("paplay"));
        assert_eq!(player(Platform::Mac, &["afplay"]), Ok("afplay"));
        assert!(player(Platform::Other, &["aplay"]).is_err());
    }

    #[test]
    fn silence_counts_only_after_speech() {
        let mut levels = Levels::default();
        levels.push(&tone(3_000, 0.0005));
        assert_eq!(levels.silence(), None);
        levels.push(&tone(1_000, 0.2));
        assert!(levels.silence().unwrap() < Duration::from_millis(50));
        levels.push(&tone(1_000, 0.0005));
        let silence = levels.silence().unwrap();
        assert!(silence > Duration::from_millis(900) && silence < SILENCE_STOP);
        levels.push(&tone(700, 0.0005));
        assert!(levels.silence().unwrap() >= SILENCE_STOP);
        levels.push(&tone(300, 0.2));
        assert!(levels.silence().unwrap() < SILENCE_STOP);
    }

    #[test]
    fn speech_from_the_first_moment_is_heard() {
        let mut levels = Levels::default();
        levels.push(&tone(2_000, 0.2));
        assert!(levels.silence().is_some());
    }

    #[test]
    fn the_beep_is_not_speech() {
        let mut levels = Levels::default();
        levels.push(&tone(250, 0.5));
        levels.push(&tone(3_000, 0.0005));
        assert_eq!(levels.silence(), None);
    }

    #[test]
    fn a_soft_voice_is_spoken_and_a_noisy_room_is_not() {
        let spoken = |parts: &[(usize, f32)]| {
            let mut levels = Levels::default();
            for &(milliseconds, amplitude) in parts {
                levels.push(&tone(milliseconds, amplitude));
            }
            levels.spoken()
        };
        assert!(!spoken(&[(3_000, 0.0005)]));
        assert!(!spoken(&[(3_000, 0.01)]));
        assert!(!spoken(&[(3_000, 0.02)]));
        assert!(spoken(&[(1_000, 0.0005), (500, 0.004), (500, 0.0005)]));
        assert!(spoken(&[(1_000, 0.005), (500, 0.05), (500, 0.005)]));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_recording_has_no_name_once_the_recorder_holds_it() {
        const TOOL: Tool = Tool {
            program: "sh",
            args: &[
                "-c",
                "exec 3>\"$0\"; while echo sound >&3; do sleep 0.01; done",
            ],
        };
        let mut recording = Recording::start(&TOOL).unwrap();
        let dir = recording.process.file.parent().unwrap().to_path_buf();
        let started = Instant::now();
        while recording.process.dir.is_some() && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
            recording.read_new();
        }
        assert!(!dir.exists());
        let before = recording.read;
        while recording.read == before && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
            recording.read_new();
        }
        assert!(recording.read > before);
    }

    #[cfg(unix)]
    #[test]
    fn a_tool_that_fails_is_quoted() {
        const TOOL: Tool = Tool {
            program: "sh",
            args: &["-c", "echo no such device >&2; exit 1"],
        };
        let mut process = Process::spawn(&TOOL, None).unwrap();
        let ended = loop {
            if let Some(ended) = process.ended() {
                break ended;
            }
            std::thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(ended, Err("sh failed: no such device".to_string()));
    }

    #[cfg(unix)]
    #[test]
    fn the_sound_of_a_killed_orangu_is_removed() {
        let base = tempfile::tempdir().unwrap();
        let mut gone = Command::new("true").spawn().unwrap();
        gone.wait().unwrap();
        let orphan = base.path().join(format!("{ORPHAN_PREFIX}{}-a", gone.id()));
        let alive = base
            .path()
            .join(format!("{ORPHAN_PREFIX}{}-b", std::process::id()));
        let other = base.path().join("something-else");
        for dir in [&orphan, &alive, &other] {
            std::fs::create_dir(dir).unwrap();
        }
        remove_orphans(base.path());
        assert!(!orphan.exists() && alive.exists() && other.exists());
    }

    #[test]
    fn samples_are_found_in_a_wav_still_being_written() {
        let mut bytes = wav(&[1, 2, 3], SAMPLE_RATE);
        assert_eq!(data_start(&bytes), Some(44));
        assert_eq!(data_start(&bytes[..40]), None);
        let extra = [b"LIST".as_slice(), &3u32.to_le_bytes(), b"abc\0"].concat();
        bytes.splice(36..36, extra);
        assert_eq!(data_start(&bytes), Some(56));
    }

    #[test]
    fn a_transcript_is_set_apart_from_what_was_typed() {
        let mut input = InputState::default();
        insert_transcript(&mut input, "hello");
        assert_eq!(input.as_str(), "hello");
        insert_transcript(&mut input, "there");
        assert_eq!(input.as_str(), "hello there");
        input.cursor = 0;
        insert_transcript(&mut input, "Well");
        assert_eq!(input.as_str(), "Well hello there");
    }

    fn speech(keys: &str) -> Speech {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        std::io::Write::write_all(
            &mut file,
            format!("[orangu]\n{keys}\n[main]\nendpoint = http://127.0.0.1:9/v1\nmodel = m\n")
                .as_bytes(),
        )
        .unwrap();
        let config = orangu::config::load_client_configuration(file.path()).unwrap();
        let mut speech = Speech::new(&config);
        speech.set_server("main", config.llms.get("main"), Some("http://127.0.0.1:9"));
        speech
    }

    fn ctrl_s() -> Event {
        Event::Key(KeyEvent::new(KeyCode::Char('s'), KeyModifiers::CONTROL))
    }

    #[test]
    fn ctrl_s_without_a_speech_model_says_what_to_set() {
        let mut speech = speech("");
        let mut output = OutputState::default();
        assert!(speech.key(&ctrl_s(), &mut output));
        assert!(!speech.active());
        let shown = format!("{:?}", output.lines());
        assert!(
            shown.contains("`speech`") && shown.contains("[main]"),
            "{shown}"
        );
    }

    #[test]
    fn escape_is_left_alone_while_nothing_runs() {
        let mut speech = speech("");
        let escape = Event::Key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(!speech.key(&escape, &mut OutputState::default()));
    }

    #[test]
    fn an_answer_in_a_language_the_model_lacks_is_not_sent() {
        let mut speech = speech("output = speech\nreply_language = ar");
        let mut output = OutputState::default();
        speech.speak("مرحبا", &mut output);
        assert!(!speech.active());
        assert!(format!("{:?}", output.lines()).contains("does not speak Arabic"));
    }

    #[test]
    fn an_answer_follows_the_language_of_the_message_it_answers() {
        let heard = || Transcript {
            text: "Witaj".to_string(),
            language: Some("pl".to_string()),
        };
        let mut speech = speech("output = speech");
        speech.heard = Some(heard());
        speech.message_sent("Witaj");
        assert_eq!(speech.answer_language.as_deref(), Some("pl"));
        speech.heard = Some(heard());
        speech.message_sent("something typed instead");
        assert_eq!(speech.answer_language, None);
    }
}
