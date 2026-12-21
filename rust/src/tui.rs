//! Terminal UI (spec/SPEC_rust_frontend.md stage 3): the same command-line design as the Python TUI, but
//! *inline*: the transcript is printed into the terminal's own scrollback (it stays after exit and is
//! scrolled / searched / copied with the terminal), and only the bottom seven rows are redrawn (the cursor is
//! moved to the last row at start, so they sit at the bottom of the terminal from the beginning):
//!
//!   live row     progress bar of the running job, or the not-yet-finished line of the answer
//!   input box    `> ` line editor in a rounded box (Tab / → completes, ↑↓ history)
//!   status (3)   model · ctx · GPUs / sampling · last tok/s / running jobs, or the main keys
//!
//! Plain text goes to the loaded model, `/…` lines are commands (/help). Esc or Ctrl+C stops a generation;
//! Ctrl+C on an empty idle prompt or Ctrl+D quits.

use std::collections::HashMap;
use std::io::Stdout;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use crossterm::event::{self, DisableBracketedPaste, DisableMouseCapture, EnableBracketedPaste, EnableMouseCapture, Event,
                       KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseEventKind};
use crossterm::execute;
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout, Margin, Position};
use ratatui::style::{Color, Modifier, Style, Stylize};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Paragraph, Widget};
use ratatui::{Terminal, TerminalOptions, Viewport};
use serde_json::{json, Map, Value};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::api::{self, Api};
use crate::chat::{Chat, Detok};
use crate::engine::Engine;
use crate::store::{self, gib};
use crate::seqs_arg;
use crate::gpustat;
use crate::table;

const POLICIES: [&str; 4] = ["speed", "balanced", "capacity", "none"];
const SETTINGS: [&str; 7] = ["temperature", "max_tokens", "top_p", "top_k", "seed", "system", "template.enable_thinking"];
const HELP: &[(&str, &str)] = &[
    ("/list", "sources and compressed models"),
    ("/gpus", "GPUs and usable VRAM"),
    ("/pull <org/name>", "download from the Hugging Face Hub"),
    ("/import <dir> [org/name]", "register a local HF model directory"),
    ("/estimate <source>", "compressed size of each policy (and predicted Tok/s after /tune)"),
    ("/tune [--kernels]", "measure this machine: GPU order, offload streaming, predictions, kernel configs"),
    ("/compress <source> [speed|balanced|capacity|none] [--budget GiB] [--name N]", ""),
    ("/import-gguf <file> --hf <org/name|dir> [--name N]", "register a GGUF file (config + tokenizer from --hf)"),
    ("/export <model> [--check] [--out DIR]", "rebuild the source checkpoint byte for byte (--check: verify only)"),
    ("/rm <name>... [--force] [-y]", "delete compressed / source models (a source only if restorable)"),
    ("/api", "OpenAI-compatible API started with the TUI: URL, health, requests (lzllm --api-port / --no-api)"),
    ("/plan <model> [--gpus 1,0] [--ctx 8192] [--seqs 1] [--no-offload]", "placement only"),
    ("/load <model> [--gpus 1,0] [--ctx 8192] [--seqs 1] [--no-offload]", "--seqs: KV slots (API requests at once)"),
    ("/unload", ""),
    ("/set [key] [value]", "temperature max_tokens top_p top_k seed system template.<var>"),
    ("/reset", "forget the conversation"),
    ("/clear", "clear the screen"),
    ("/quit", "exit (also Ctrl+D)"),
];
const COMMANDS: [&str; 20] = ["api", "list", "gpus", "pull", "import", "import-gguf", "estimate", "tune", "compress", "export", "rm",
                              "plan", "load", "unload", "set",
                              "reset", "clear", "help", "quit", "exit"];

enum Ev {
    Term(Event),
    Eng(u64, Value),
    EngineReady(Result<Engine>),
    GpuLoad(Vec<gpustat::Load>),
}

enum Job {
    Plan { then_load: Option<Value> },
    Load { model: String },
    Generate { rid: u64, detok: Detok, out: String, partial: String },
    Progress { what: String, unit_bytes: bool, started: Instant },
    Simple,
}

#[derive(Clone, Copy, PartialEq)]
enum Group {
    Gpu,
    Io,
    Quick,
}

struct Loaded {
    name: String,
    ctx: u64,
    devices: String,
    chat: Arc<Chat>,
}

struct App {
    engine: Option<Arc<Engine>>,
    engine_err: Option<String>,
    tx: Sender<Ev>,
    jobs: HashMap<u64, (Group, Job)>,
    next_job: u64,
    loaded: Option<Loaded>,
    messages: Vec<Value>,
    params: Map<String, Value>,
    tvars: Map<String, Value>,
    last_tps: String,
    gpu_devs: Option<Vec<gpustat::Dev>>, // from the daemon's gpus reply
    gpu_load: Vec<gpustat::Load>,       // sampled every second
    live: Vec<Span<'static>>,
    // line editor
    input: String,
    cursor: usize, // in chars
    history: Vec<String>,
    hpos: usize,
    // completion candidates (refreshed after commands that change $LZLLM_HOME)
    model_names: Vec<String>,
    source_names: Vec<String>,
    out: Vec<Vec<Span<'static>>>, // lines to print above the viewport
    tr: Transcript,                 // alternate screen: the transcript the TUI keeps and scrolls itself
    pending_rm: Option<(Vec<String>, bool)>, // /rm waiting for y/N: names, --force
    api_opts: Option<api::Opts>,           // taken when the engine is ready (None: --no-api)
    api: Option<Arc<Api>>,
    api_err: Option<String>,
    quit: bool,
}

// ------------------------------------------------------------------ text helpers
/// `~/x` -> $HOME/x (paths typed into the TUI; the shell does this on the command line)
fn shellexpand(p: &str) -> String {
    match (p.strip_prefix("~/"), std::env::var("HOME")) {
        (Some(rest), Ok(h)) => format!("{h}/{rest}"),
        _ => p.to_string(),
    }
}

fn dim(s: impl Into<String>) -> Span<'static> {
    Span::styled(s.into(), Style::new().fg(Color::DarkGray))
}
// assets/logo.svg as text (spec/SPEC_23_tui_logo.md): 3 x 3 dots in a rounded box; lzllm/tui.py draws the same
const LOGO_FRAME: Color = Color::Rgb(0x52, 0x58, 0x68);
const LOGO_LIGHT: Color = Color::Rgb(0xec, 0xee, 0xf2);
const LOGO_DARK: Color = Color::Rgb(0x6a, 0x70, 0x7e);
const LOGO_ACCENT: Color = Color::Rgb(0x7e, 0xce, 0x9c);

/// The startup banner: the logo, and beside it name, version, data directory, model counts and key hints.
fn logo_lines(home: &str, n_sources: usize, n_models: usize) -> Vec<Vec<Span<'static>>> {
    let hd = std::env::var("HOME").unwrap_or_default();
    let home = if !hd.is_empty() && (home == hd || home.starts_with(&format!("{hd}/"))) {
        format!("~{}", &home[hd.len()..])
    } else {
        home.to_string()
    };
    let info: [Vec<Span<'static>>; 4] = [
        vec![Span::raw("lzllm").bold(), dim(format!(" {}", env!("CARGO_PKG_VERSION")))],
        vec![dim("lossless-compressed LLM runtime")],
        vec![dim(format!("{home} · {n_sources} sources, {n_models} compressed models"))],
        vec![dim("/help for commands · Tab completes · Esc stops generation · Ctrl+D quits")],
    ];
    let frame = |s: &str| Span::styled(s.to_string(), Style::new().fg(LOGO_FRAME));
    let dot = |c: Color, bold: bool| {
        let st = Style::new().fg(c);
        Span::styled("●", if bold { st.add_modifier(Modifier::BOLD) } else { st })
    };
    let dots = [[(LOGO_LIGHT, false), (LOGO_DARK, false), (LOGO_LIGHT, false)],
                [(LOGO_DARK, false), (LOGO_LIGHT, true), (LOGO_DARK, false)],
                [(LOGO_LIGHT, false), (LOGO_DARK, false), (LOGO_ACCENT, false)]];
    let mut rows = vec![vec![frame("╭───────╮")]];
    for r in dots {
        let mut l = vec![frame("│")];
        for (c, b) in r {
            l.push(Span::raw(" "));
            l.push(dot(c, b));
        }
        l.push(frame(" │"));
        rows.push(l);
    }
    rows.push(vec![frame("╰───────╯")]);
    for (r, i) in rows.iter_mut().skip(1).zip(info) {
        r.push(Span::raw("  "));
        r.extend(i);
    }
    rows
}

fn err_line(msg: impl std::fmt::Display) -> Vec<Span<'static>> {
    vec![Span::styled("error: ", Style::new().fg(Color::Red)), Span::raw(msg.to_string())]
}
fn ok_mark() -> Span<'static> {
    Span::styled("✓ ", Style::new().fg(Color::Green))
}

fn bar(done: f64, total: f64) -> Vec<Span<'static>> {
    const W: usize = 28;
    let f = if total > 0.0 { (done / total).clamp(0.0, 1.0) } else { 0.0 };
    let n = (f * W as f64) as usize;
    vec![Span::styled("━".repeat(n), Style::new().fg(Color::Green)), dim("─".repeat(W - n)), Span::raw(format!(" {:3.0}%", f * 100.0))]
}

/// Split styled spans into terminal rows of at most `w` cells (CJK = 2 cells). Breaks after the last
/// space that fits (the space itself is dropped); a word longer than a row, or CJK text, breaks anywhere.
fn wrap(spans: &[Span<'static>], w: usize) -> Vec<Line<'static>> {
    let w = w.max(1);
    let mut rows: Vec<Vec<(char, Style)>> = vec![vec![]];
    let mut cw = 0usize;
    for sp in spans {
        for ch in sp.content.replace('\t', "    ").chars() {
            if ch == '\n' {
                rows.push(vec![]);
                cw = 0;
                continue;
            }
            let chw = ch.width().unwrap_or(0);
            if cw + chw > w && cw > 0 {
                let row = rows.last_mut().unwrap();
                // break at the last space of the row, if the word after it is not the whole row
                let carry = match row.iter().rposition(|(c, _)| *c == ' ') {
                    Some(k) if k > 0 && ch != ' ' => {
                        let rest: Vec<(char, Style)> = row.drain(k + 1..).collect();
                        row.pop(); // the space
                        rest
                    }
                    _ => vec![],
                };
                cw = carry.iter().map(|(c, _)| c.width().unwrap_or(0)).sum();
                rows.push(carry);
                if ch == ' ' && cw == 0 {
                    continue; // a space that would start a row
                }
            }
            rows.last_mut().unwrap().push((ch, sp.style));
            cw += chw;
        }
    }
    rows.into_iter()
        .map(|cells| {
            let mut out: Vec<Span<'static>> = vec![];
            for (c, st) in cells {
                match out.last_mut() {
                    Some(last) if last.style == st => last.content.to_mut().push(c),
                    _ => out.push(Span::styled(c.to_string(), st)),
                }
            }
            Line::from(out)
        })
        .collect()
}

/// The transcript on the alternate screen, which has no terminal scrollback: the printed lines, wrapped to the
/// terminal width, and how many rows the view is scrolled up from the bottom (mouse wheel, PageUp / PageDown;
/// spec/SPEC_rust_frontend.md). ↑↓ stay the input history.
#[derive(Default)]
struct Transcript {
    lines: Vec<Vec<Span<'static>>>,
    rows: Vec<Line<'static>>,
    width: usize,
    /// rows of the transcript area (set by the main loop each frame)
    height: usize,
    scroll: usize,
}

/// Logical lines the transcript keeps (the oldest tenth is dropped past this).
const TRANSCRIPT_MAX: usize = 20_000;
/// Rows per mouse-wheel step.
const WHEEL_ROWS: isize = 3;

impl Transcript {
    fn push(&mut self, spans: Vec<Span<'static>>) {
        let new = if self.width > 0 { wrap(&spans, self.width) } else { vec![] };
        if self.scroll > 0 {
            self.scroll += new.len(); // scrolled up: the view stays on what the reader is looking at
        }
        self.rows.extend(new);
        self.lines.push(spans);
        if self.lines.len() > TRANSCRIPT_MAX {
            self.lines.drain(..TRANSCRIPT_MAX / 10);
            self.rewrap(self.width);
        }
    }

    fn clear(&mut self) {
        self.lines.clear();
        self.rows.clear();
        self.scroll = 0;
    }

    fn rewrap(&mut self, w: usize) {
        self.width = w;
        self.rows = self.lines.iter().flat_map(|l| wrap(l, w)).collect();
        self.scroll_by(0);
    }

    fn max_scroll(&self) -> usize {
        self.rows.len().saturating_sub(self.height)
    }

    fn scroll_by(&mut self, d: isize) {
        self.scroll = (self.scroll as isize + d).clamp(0, self.max_scroll() as isize) as usize;
    }

    /// The rows to show in an area of `h` rows (bottom-aligned) and how many rows are below them.
    fn view(&self, h: usize) -> (&[Line<'static>], usize) {
        let end = self.rows.len() - self.scroll.min(self.rows.len());
        let h = if self.scroll > 0 { h.saturating_sub(1) } else { h }; // the last row says how much is below
        (&self.rows[end.saturating_sub(h)..end], self.rows.len() - end)
    }

    fn render(&self, area: ratatui::layout::Rect, buf: &mut ratatui::buffer::Buffer) {
        let (rows, below) = self.view(area.height as usize);
        let used = rows.len() as u16 + (below > 0) as u16;
        let mut y = area.y + area.height.saturating_sub(used);
        for r in rows {
            buf.set_line(area.x, y, r, area.width);
            y += 1;
        }
        if below > 0 {
            let note = format!("↓ {below} more rows · wheel down / PgDn (Enter: back to the end)");
            buf.set_line(area.x, y, &Line::from(dim(note)), area.width);
        }
    }
}

fn ago(secs: f64) -> String {
    match secs as u64 {
        s if s < 60 => format!("{s}s ago"),
        s if s < 3600 => format!("{}m ago", s / 60),
        s => format!("{}h ago", s / 3600),
    }
}

/// GET /health over a fresh TCP connection to the API's own address: is it reachable from outside the process?
fn probe_health(url: &str) -> Result<String> {
    use std::io::{Read, Write};
    let hostport = url.trim_start_matches("http://").trim_end_matches("/v1");
    let addr = std::net::ToSocketAddrs::to_socket_addrs(hostport)?.next().ok_or_else(|| anyhow!("no address"))?;
    let mut s = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(2))?;
    s.set_read_timeout(Some(Duration::from_secs(2)))?;
    s.write_all(format!("GET /health HTTP/1.1\r\nHost: {hostport}\r\nConnection: close\r\n\r\n").as_bytes())?;
    let mut buf = String::new();
    s.read_to_string(&mut buf)?;
    let status = buf.lines().next().unwrap_or("").splitn(2, ' ').nth(1).unwrap_or("?").to_string();
    let body = buf.split("\r\n\r\n").nth(1).unwrap_or("").trim().to_string();
    Ok(format!("{status} {body}"))
}

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap_or(0.0)
}

// ------------------------------------------------------------------ app
impl App {
    fn new(tx: Sender<Ev>) -> App {
        let mut params = Map::new();
        params.insert("temperature".into(), json!(0.7));
        params.insert("max_tokens".into(), json!(1024));
        params.insert("top_p".into(), json!(0.9));
        params.insert("top_k".into(), json!(40));
        params.insert("seed".into(), Value::Null);
        params.insert("system".into(), json!(""));
        let mut a = App {
            engine: None, engine_err: None, tx, jobs: HashMap::new(), next_job: 1, loaded: None, messages: vec![],
            params, tvars: Map::new(), last_tps: String::new(), gpu_devs: None, gpu_load: vec![], live: vec![], input: String::new(), cursor: 0,
            history: vec![], hpos: 0, model_names: vec![], source_names: vec![], out: vec![], tr: Transcript::default(), pending_rm: None, api_opts: None, api: None, api_err: None, quit: false,
        };
        a.refresh_names();
        a
    }

    fn print(&mut self, spans: Vec<Span<'static>>) {
        self.out.push(spans);
    }
    fn say(&mut self, s: impl Into<String>) {
        self.out.push(vec![Span::raw(s.into())]);
    }

    fn refresh_names(&mut self) {
        self.model_names = store::models().into_iter().map(|m| m.name).collect();
        self.source_names = store::sources().into_iter().map(|s| s.name).collect();
    }

    fn busy(&self, g: Group) -> Option<String> {
        self.jobs.values().find(|(gg, _)| *gg == g).map(|(_, j)| match j {
            Job::Generate { .. } => "generating (Esc stops)".to_string(),
            Job::Load { model } => format!("load {model}"),
            Job::Progress { what, .. } => what.clone(),
            Job::Plan { .. } => "plan".to_string(),
            Job::Simple => "busy".to_string(),
        })
    }

    fn engine(&self) -> Result<Arc<Engine>> {
        match (&self.engine, &self.engine_err) {
            (Some(e), _) => Ok(e.clone()),
            (None, Some(e)) => bail!("engine failed to start: {e}"),
            (None, None) => bail!("engine is still starting (a few seconds: it imports torch)"),
        }
    }

    /// Send a request; its events come back to the main loop tagged with a local job id.
    fn start(&mut self, group: Group, op: &str, args: Value, job: Job) -> Result<u64> {
        if group != Group::Quick {
            if let Some(b) = self.busy(group) {
                bail!("busy: {b}");
            }
        }
        let eng = self.engine()?;
        let (rid, rx) = eng.send(op, args)?;
        let id = self.next_job;
        self.next_job += 1;
        let job = match job {
            Job::Generate { detok, out, partial, .. } => Job::Generate { rid, detok, out, partial },
            j => j,
        };
        self.jobs.insert(id, (group, job));
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            while let Ok(ev) = rx.recv() {
                let last = matches!(ev["ev"].as_str(), Some("done" | "error"));
                if tx.send(Ev::Eng(id, ev)).is_err() || last {
                    break;
                }
            }
        });
        Ok(id)
    }

    // -------------------------------------------------------------- engine events
    fn on_engine(&mut self, id: u64, ev: Value, width: usize) {
        let kind = ev["ev"].as_str().unwrap_or("").to_string();
        let Some((group, mut job)) = self.jobs.remove(&id) else { return };
        if kind == "error" {
            if let Job::Generate { out, .. } = &job {
                if !out.is_empty() {
                    self.print(vec![Span::raw(out.clone())]);
                }
            }
            self.live.clear();
            self.print(err_line(ev["error"].as_str().unwrap_or("?")));
            if ev["kind"] == "ConnectionClosed" {   // the daemon died: say where its stderr went (kept on exit)
                let log = store::home().join("run").join(format!("engine-{}.log", std::process::id()));
                if log.exists() {
                    self.print(err_line(format!("engine log: {}", log.display())));
                }
            }
            return;
        }
        let done = kind == "done";
        match &mut job {
            Job::Generate { detok, out, partial, .. } => {
                if let Some(t) = ev["t"].as_u64() {
                    let chat = &self.loaded.as_ref().unwrap().chat;
                    let piece = detok.push(chat, t as u32).unwrap_or_default();
                    out.push_str(&piece);
                    partial.push_str(&piece);
                }
                if done {
                    let chat = &self.loaded.as_ref().unwrap().chat;
                    let tail = detok.flush(chat).unwrap_or_default();
                    out.push_str(&tail);
                    partial.push_str(&tail);
                    partial.push('\n');
                }
                // completed lines go to the scrollback; an over-long partial line wraps there too
                while let Some(i) = partial.find('\n') {
                    let line: String = partial.drain(..=i).collect();
                    self.out.push(vec![Span::raw(line.trim_end_matches('\n').to_string())]);
                }
                if partial.width() + 1 > width {
                    let rows = wrap(&[Span::raw(partial.clone())], width);
                    let keep: String = rows.last().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect()).unwrap_or_default();
                    for r in &rows[..rows.len() - 1] {
                        self.out.push(r.spans.clone());
                    }
                    *partial = keep;
                }
                self.live = vec![Span::raw(partial.clone()), dim("▌")];
                if done {
                    self.live.clear();
                    let reason = ev["reason"].as_str().unwrap_or("");
                    self.print(vec![dim(format!(
                        "{} prompt tok @ {:.0} tok/s ({} cached) · {} tok @ {:.1} tok/s{}",
                        ev["prompt_tokens"], f(&ev["prefill_tps"]), ev["cached_tokens"], ev["new_tokens"],
                        f(&ev["decode_tps"]), if reason == "cancel" { " · stopped" } else { "" }))]);
                    self.print(vec![]);
                    self.last_tps = format!("{:.1} tok/s", f(&ev["decode_tps"]));
                    self.messages.push(json!({"role": "assistant", "content": out.clone()}));
                }
            }
            Job::Progress { what, unit_bytes, started } => {
                if kind == "progress" {
                    let (i, n) = (f(&ev["i"]), f(&ev["n"]));
                    let mut s = bar(i, n);
                    let secs = started.elapsed().as_secs_f64();
                    if n == 0.0 {           // a status line without a count (tune)
                        s = vec![dim(format!("{}  {secs:.0}s", ev["msg"].as_str().unwrap_or("")))];
                    } else if *unit_bytes {
                        s.push(Span::raw(format!("  {} / {}  {:.0} MiB/s", gib(i as u64), gib(n as u64),
                                                 i / 1048576.0 / secs.max(1e-3))));
                    } else {
                        s.push(Span::raw(format!("  {i:.0}/{n:.0}  ")));
                        s.push(dim(format!("{}  {secs:.0}s", ev["msg"].as_str().unwrap_or("").chars().rev().take(48)
                            .collect::<Vec<_>>().into_iter().rev().collect::<String>())));
                    }
                    self.live = s;
                }
                if done {
                    self.live.clear();
                    let w = what.clone();
                    self.finish_progress(&w, &ev);
                }
            }
            Job::Load { model } => {
                if kind == "progress" {
                    let n = f(&ev["n"]);
                    self.live = if n > 0.0 {
                        let mut s = bar(f(&ev["i"]), n);
                        s.push(dim(format!("  {}", ev["msg"].as_str().unwrap_or(""))));
                        s
                    } else {
                        vec![dim(ev["msg"].as_str().unwrap_or("").to_string())]
                    };
                }
                if done {
                    self.live.clear();
                    let name = model.clone();
                    match store::model(&name).and_then(|m| Chat::open(&m.path)) {
                        Ok(chat) => {
                            let chat = Arc::new(chat);
                            self.api_model(Some((name.clone(), chat.clone(), ev["ctx"].as_u64().unwrap_or(0))));
                            let layers: Vec<String> = serde_json::from_value(ev["plan"]["layers"].clone()).unwrap_or_default();
                            let mut devs: Vec<String> = vec![];
                            for l in layers {
                                if !devs.contains(&l) {
                                    devs.push(l);
                                }
                            }
                            self.loaded = Some(Loaded { name: name.clone(), ctx: ev["ctx"].as_u64().unwrap_or(0),
                                                        devices: devs.join("+"), chat });
                            self.messages.clear();
                            self.last_tps.clear();
                            self.print(vec![Span::raw("  "), ok_mark(), Span::raw(format!("loaded {name} ({:.0}s)", f(&ev["seconds"])))]);
                        }
                        Err(e) => self.print(err_line(format!("{e:#}"))),
                    }
                }
            }
            Job::Plan { then_load } => {
                if done {
                    let p = &ev["plan"];
                    let fits = p["fits"] == true;
                    let t = table::plan_table(p);
                    self.print_table(&t);
                    if let (true, Some(args)) = (fits, then_load.take()) {
                        let model = args["model"].as_str().unwrap_or("").to_string();
                        self.loaded = None; // the daemon unloads the old model first
                        self.live = vec![dim("loading…")];
                        if let Err(e) = self.start(Group::Gpu, "load", args, Job::Load { model }) {
                            self.print(err_line(e));
                        }
                    }
                }
            }
            Job::Simple => {}
        }
        if !done {
            self.jobs.insert(id, (group, job));
        }
    }

    fn finish_progress(&mut self, what: &str, ev: &Value) {
        if what.starts_with("estimate") {
            let (raw, spd, cap) = (f(&ev["raw"]), f(&ev["speed"]), f(&ev["capacity"]));
            self.say(format!("  none      {:>10}", gib(raw as u64)));
            self.say(format!("  speed     {:>10}  {:.3}x", gib(spd as u64), raw / spd.max(1.0)));
            self.say(format!("  capacity  {:>10}  {:.3}x", gib(cap as u64), raw / cap.max(1.0)));
            self.print(vec![dim(format!("  balanced: --budget between {:.1} and {:.1} (omit it to fit the GPUs here)", spd / 1073741824.0, cap / 1073741824.0))]);
            match ev["recommend"].as_array() {
                None => self.print(vec![dim("  predicted decode: run /tune to measure this machine")]),
                Some(rows) => {
                    self.print(vec![dim("  predicted decode speed on this machine, relative to the fastest (ctx 8192; weights read per token over the measured GEMV / PCIe speed, no attention or launch overhead, so only the ranking is meaningful):")]);
                    let top = rows.iter().filter_map(|r| r["tps"].as_f64()).fold(0.0, f64::max);
                    for r in rows {
                        let fits = r["fits"].as_bool() == Some(true);
                        let place = if !fits { "does not fit" } else if r["offload"].as_bool() == Some(true) { "host offload" } else { "VRAM" };
                        let tps = r["tps"].as_f64().filter(|_| top > 0.0).map(|t| format!("{:.2}x", t / top)).unwrap_or("-".into());
                        let line = format!("    {:9} {:6.1} GiB  {:>11}  {}", r["policy"].as_str().unwrap_or(""),
                                           f(&r["size"]) / 1073741824.0, tps, place);
                        if r["best"].as_bool() == Some(true) {
                            self.print(vec![Span::raw(line), Span::styled("  <- recommended", Style::new().fg(Color::Green))]);
                        } else {
                            self.print(vec![dim(line)]);
                        }
                    }
                }
            }
        } else if what.starts_with("export") {
            for x in ev["files"].as_array().into_iter().flatten() {
                let sha: String = x["sha256"].as_str().unwrap_or("").chars().take(16).collect();
                let good = x["ok"] == true;
                self.print(vec![Span::raw("  "), if good { ok_mark() } else { Span::styled("✗", Style::new().fg(Color::Red)) },
                                Span::raw(format!(" {}  ", x["name"].as_str().unwrap_or(""))), dim(format!("sha256 {sha}.."))]);
            }
            if ev["ok"] == true {
                let to = ev["out"].as_str().map(|o| format!(": {o}")).unwrap_or_default();
                self.print(vec![Span::raw("  "), ok_mark(), Span::raw(format!("identical to the source (sha256 verified){to}"))]);
            } else {
                self.print(err_line("MISMATCH with the source checkpoint"));
            }
            self.refresh_names();
        } else if what == "import-gguf" {
            self.print(vec![Span::raw("  "), ok_mark(), Span::raw(ev["path"].as_str().unwrap_or("").to_string())]);
            self.refresh_names();
        } else if what == "tune" {
            for l in ev["lines"].as_array().into_iter().flatten() {
                self.print(vec![dim(format!("  {}", l.as_str().unwrap_or("")))]);
            }
        } else if what.starts_with("compress") {
            self.print(vec![Span::raw("  "), ok_mark(), Span::raw(format!("{}  {:.3}x  {}  ({:.0}s)", ev["name"].as_str().unwrap_or(""),
                                                                              f(&ev["ratio"]), gib(ev["size"].as_u64().unwrap_or(0)), f(&ev["seconds"]))),
                            dim(if ev["budget_auto"].as_bool() == Some(true) {
                                format!("  budget {:.1} GiB (auto)", ev["budget_bytes"].as_u64().unwrap_or(0) as f64 / 1073741824.0)
                            } else { String::new() })]);
            self.refresh_names();
        } else if what.starts_with("pull") {
            self.print(vec![Span::raw("  "), ok_mark(), Span::raw(ev["path"].as_str().unwrap_or("").to_string())]);
            self.refresh_names();
        }
    }

    // -------------------------------------------------------------- input
    fn submit(&mut self) {
        self.tr.scroll = 0; // back to the end of the transcript
        let line = self.input.trim().to_string();
        self.input.clear();
        self.cursor = 0;
        if line.is_empty() {
            return;
        }
        if self.history.last() != Some(&line) {
            self.history.push(line.clone());
        }
        self.hpos = self.history.len();
        if let Some((names, force)) = self.pending_rm.take() {      // answer to "delete …? [y/N]"
            self.print(vec![dim(format!("  {line}"))]);
            if matches!(line.to_lowercase().as_str(), "y" | "yes") {
                if let Err(e) = self.rm(names, force) {
                    self.print(err_line(format!("{e:#}")));
                }
            } else {
                self.print(vec![dim("  cancelled, nothing deleted")]);
            }
            return;
        }
        if !line.starts_with('/') {
            self.print(vec![Span::styled("> ", Style::new().fg(Color::Cyan).bold()), Span::raw(line.clone()).bold()]);
            if let Err(e) = self.chat(&line) {
                self.print(err_line(e));
            }
            return;
        }
        self.print(vec![Span::styled("> ", Style::new().fg(Color::Cyan).bold()), Span::raw(line.clone())]);
        let words = match shlex::split(&line[1..]) {
            Some(w) => w,
            None => return self.print(err_line("unbalanced quotes")),
        };
        if let Err(e) = self.command(&words) {
            self.print(err_line(format!("{e:#}")));
        }
    }

    /// Hand the loaded model to the embedded API (off the UI thread: it waits for API generations in flight).
    fn api_model(&self, m: Option<(String, Arc<Chat>, u64)>) {
        if let Some(a) = self.api.clone() {
            std::thread::spawn(move || a.set_model(m));
        }
    }

    fn start_api(&mut self, eng: Arc<Engine>) {
        let Some(o) = self.api_opts.take() else { return };
        let addr = format!("{}:{}", o.host, o.port);
        match api::start(eng, o, true) {
            Ok(a) => self.api = Some(a),
            Err(e) => {
                self.print(vec![Span::styled(format!("  api: not started ({e:#}); lzllm --api-port <port> to use another port"),
                                             Style::new().fg(Color::Yellow))]);
                self.api_err = Some(format!("{e:#}").replace(&format!("{addr}: "), ""));
            }
        }
    }

    fn api_row(&self) -> Vec<Span<'static>> {
        let Some(a) = &self.api else {
            return match &self.api_err {
                Some(e) => vec![Span::raw("off").red(), dim(e.clone())],
                None if self.api_opts.is_some() => vec![dim("starting…")],
                None => vec![dim("off (--no-api)")],
            };
        };
        let h = a.health();
        let mut v = vec![Span::raw(h["url"].as_str().unwrap_or("").to_string())];
        v.push(if self.loaded.is_some() { Span::raw("● ready").green() } else { Span::raw("● no model").yellow() });
        v.push(Span::raw(format!("{} req", h["requests"])));
        if h["active"].as_u64().unwrap_or(0) > 0 {
            v.push(Span::raw(format!("{} active", h["active"])).yellow());
        }
        if let Some(l) = h["last"].as_object() {
            let st = l["status"].as_u64().unwrap_or(0);
            let txt = format!("last {st} {} {}", l["what"].as_str().unwrap_or(""), ago(f(&l["ago"])));
            v.push(if st >= 400 { Span::raw(txt).yellow() } else { dim(txt) });
        }
        let errs = h["errors"].as_u64().unwrap_or(0);
        if errs > 0 {
            v.push(Span::raw(format!("{errs} errors")).red());
        }
        v
    }

    fn api_details(&mut self) {
        let Some(a) = self.api.clone() else {
            let why = self.api_err.clone().unwrap_or_else(|| if self.api_opts.is_some() { "starting".into() } else { "disabled (--no-api)".into() });
            self.print(vec![dim(format!("  api: off: {why}"))]);
            return;
        };
        let h = a.health();
        let url = h["url"].as_str().unwrap_or("").to_string();
        let probe = probe_health(&url);
        let rows: Vec<(String, String)> = vec![
            ("url".into(), url.clone()),
            ("health".into(), match &probe { Ok(s) => format!("reachable: GET /health -> {s}"), Err(e) => format!("NOT reachable: {e}") }),
            ("api key".into(), if h["key"] == true { "required (Authorization: Bearer)".into() } else { "none".into() }),
            ("model".into(), h["model"].as_str().map(String::from).unwrap_or_else(|| "none (/load <model>)".into())),
            ("requests".into(), format!("{} ({} active, {} errors, {} tokens generated)", h["requests"], h["active"], h["errors"], h["tokens"])),
            ("last".into(), h["last"].as_object().map(|l| format!("{} {} {}", l["status"], l["what"].as_str().unwrap_or(""),
                                                                    ago(f(&l["ago"])))).unwrap_or_else(|| "-".into())),
            ("last error".into(), h["last_error"].as_str().unwrap_or("-").to_string()),
        ];
        for (k, v) in rows {
            let bad = k == "health" && probe.is_err();
            self.print(vec![dim(format!("  {k:<11}")), if bad { Span::raw(v).red() } else { Span::raw(v) }]);
        }
        self.print(vec![dim(format!("  try: curl {url}/chat/completions -H 'Content-Type: application/json' -d '{{\"messages\": [{{\"role\": \"user\", \"content\": \"hi\"}}]}}'"))]);
    }

    fn rm(&mut self, names: Vec<String>, force: bool) -> Result<()> {
        let r = self.engine()?.call("rm", json!({"names": names, "force": force}))?;
        for it in r["items"].as_array().into_iter().flatten() {
            let t = it["text"].as_str().unwrap_or("").to_string();
            self.print(if it["ok"] == true { vec![Span::raw("  "), ok_mark(), Span::raw(t)] } else { vec![dim(format!("  {t}"))] });
        }
        self.refresh_names();
        Ok(())
    }

    fn chat(&mut self, text: &str) -> Result<()> {
        let Some(l) = &self.loaded else { bail!("no model loaded: /load <model> (/list shows the models)") };
        if let Some(b) = self.busy(Group::Gpu) {
            bail!("busy: {b}");
        }
        let sys = self.params["system"].as_str().unwrap_or("").to_string();
        let mut msgs: Vec<Value> = if sys.is_empty() { vec![] } else { vec![json!({"role": "system", "content": sys})] };
        msgs.extend(self.messages.iter().cloned());
        msgs.push(json!({"role": "user", "content": text}));
        let ids = l.chat.encode(&l.chat.render(&Value::Array(msgs), true, &self.tvars)?)?;
        let args = json!({"token_ids": ids, "max_new_tokens": self.params["max_tokens"], "temperature": self.params["temperature"],
                          "top_p": self.params["top_p"], "top_k": self.params["top_k"], "seed": self.params["seed"]});
        self.start(Group::Gpu, "generate", args, Job::Generate { rid: 0, detok: Detok::new(), out: String::new(), partial: String::new() })?;
        self.messages.push(json!({"role": "user", "content": text}));
        self.live = vec![dim("▌")];
        Ok(())
    }

    fn stop_generation(&mut self) -> bool {
        let rid = self.jobs.values().find_map(|(_, j)| match j {
            Job::Generate { rid, .. } => Some(rid.clone()),
            _ => None,
        });
        if let (Some(rid), Some(e)) = (rid, &self.engine) {
            let _ = e.cancel(rid);
            return true;
        }
        false
    }

    fn load_args(&self, w: &[String]) -> Result<Value> {
        let mut model = None;
        let (mut gpus, mut ctx, mut offload, mut seqs) = (Value::Null, 8192u64, true, json!(1));
        let mut it = w.iter();
        while let Some(a) = it.next() {
            match a.as_str() {
                "--gpus" => {
                    let v = it.next().ok_or_else(|| anyhow!("--gpus needs a value, e.g. 1,0"))?;
                    gpus = json!(v.split(',').map(|x| x.trim().parse::<u32>()).collect::<Result<Vec<_>, _>>()
                        .map_err(|_| anyhow!("--gpus: comma-separated GPU indices"))?);
                }
                "--ctx" => ctx = it.next().and_then(|v| v.parse().ok()).ok_or_else(|| anyhow!("--ctx needs a number"))?,
                "--no-offload" => offload = false,
                "--seqs" => seqs = seqs_arg(it.next().map(String::as_str).unwrap_or(""))?,
                s if s.starts_with("--") => bail!("unknown option {s}"),
                s if model.is_none() => model = Some(s.to_string()),
                s => bail!("unexpected argument {s}"),
            }
        }
        let model = model.ok_or_else(|| anyhow!("usage: /load <model> [--gpus 1,0] [--ctx 8192] [--seqs 1] [--no-offload]"))?;
        store::model(&model)?;
        Ok(json!({"model": model, "gpus": gpus, "ctx": ctx, "offload": offload, "seqs": seqs}))
    }

    fn command(&mut self, w: &[String]) -> Result<()> {
        let (cmd, args) = match w.split_first() {
            Some((c, a)) => (c.as_str(), a),
            None => ("help", &[][..]),
        };
        match cmd {
            "help" => {
                let width = HELP.iter().filter(|(_, d)| !d.is_empty()).map(|(c, _)| c.len()).max().unwrap_or(0);
                for (c, d) in HELP {
                    let mut l = vec![Span::raw("  "), Span::raw(c.to_string()).bold()];
                    if !d.is_empty() {
                        l.push(Span::raw(" ".repeat(width.saturating_sub(c.len()) + 2)));
                        l.push(dim(*d));
                    }
                    self.print(l);
                }
                self.print(vec![dim("  anything else is sent to the loaded model · Tab completes · Esc stops · Ctrl+D quits")]);
            }
            "quit" | "exit" | "bye" => self.quit = true,
            "clear" => self.out.push(vec![Span::raw("\x00clear")]),
            "list" => {
                let loaded = self.loaded.as_ref().map(|l| l.name.clone());
                for (i, t) in table::model_tables(loaded.as_deref()).iter().enumerate() {
                    if i > 0 {
                        self.say("");
                    }
                    self.print_table(t);
                }
                self.refresh_names();
            }
            "gpus" => {
                let g = self.engine()?.call("gpus", json!({}))?;
                self.print_gpus(&g);
            }
            "pull" => {
                let repo = args.first().ok_or_else(|| anyhow!("usage: /pull <org/name>"))?;
                self.live = vec![dim(format!("{repo}: fetching file list…"))];
                self.start(Group::Io, "pull", json!({"repo": repo}),
                           Job::Progress { what: format!("pull {repo}"), unit_bytes: true, started: Instant::now() })?;
            }
            "import" => {
                let dir = args.first().ok_or_else(|| anyhow!("usage: /import <dir> [org/name]"))?;
                let r = self.engine()?.call("import", json!({"dir": dir, "repo": args.get(1)}))?;
                self.print(vec![Span::raw("  "), ok_mark(), Span::raw(format!("{}  {}  {}", r["name"].as_str().unwrap_or(""),
                                                                                  r["arch"].as_str().unwrap_or(""), gib(r["size"].as_u64().unwrap_or(0))))]);
                self.refresh_names();
            }
            "api" => self.api_details(),
            "import-gguf" => {
                let (mut pos, mut hf, mut name) = (vec![], None, None);
                let mut it = args.iter();
                while let Some(a) = it.next() {
                    match a.as_str() {
                        "--hf" => hf = Some(it.next().ok_or_else(|| anyhow!("--hf <org/name|dir>"))?.clone()),
                        "--name" => name = Some(it.next().ok_or_else(|| anyhow!("--name <name>"))?.clone()),
                        s if s.starts_with("--") => bail!("unknown option {s}"),
                        s => pos.push(s.to_string()),
                    }
                }
                let usage = || anyhow!("usage: /import-gguf <file> --hf <org/name|dir> [--name N]");
                let file = std::path::absolute(shellexpand(pos.first().ok_or_else(usage)?))?;
                let hf = hf.ok_or_else(usage)?;
                let hf = if std::path::Path::new(&shellexpand(&hf)).exists() {
                    std::path::absolute(shellexpand(&hf))?.to_string_lossy().into_owned()
                } else { hf };
                self.start(Group::Io, "import_gguf", json!({"file": file, "hf": hf, "name": name}),
                           Job::Progress { what: "import-gguf".into(), unit_bytes: false, started: Instant::now() })?;
            }
            "export" => {
                let (mut pos, mut out, mut check) = (vec![], None, false);
                let mut it = args.iter();
                while let Some(a) = it.next() {
                    match a.as_str() {
                        "--check" => check = true,
                        "--out" => out = Some(std::path::absolute(shellexpand(it.next().ok_or_else(|| anyhow!("--out <dir>"))?))?),
                        s if s.starts_with("--") => bail!("unknown option {s}"),
                        s => pos.push(s.to_string()),
                    }
                }
                let model = pos.first().ok_or_else(|| anyhow!("usage: /export <model> [--check] [--out DIR]"))?;
                self.start(Group::Gpu, "export", json!({"model": model, "out": out, "check": check}),
                           Job::Progress { what: format!("export {model}"), unit_bytes: false, started: Instant::now() })?;
            }
            "rm" => {
                let (mut names, mut force, mut yes) = (vec![], false, false);
                for a in args {
                    match a.as_str() {
                        "--force" => force = true,
                        "-y" | "--yes" => yes = true,
                        s if s.starts_with('-') => bail!("unknown option {s}"),
                        s => names.push(s.to_string()),
                    }
                }
                if names.is_empty() {
                    bail!("usage: /rm <name>... [--force] [-y]");
                }
                let plan = self.engine()?.call("rm_plan", json!({"names": names, "force": force}))?;
                let mut ok = vec![];
                for it in plan["items"].as_array().into_iter().flatten() {
                    let t = it["text"].as_str().unwrap_or("").to_string();
                    if it["ok"] == true {
                        self.print(vec![Span::raw(format!("  {t}"))]);
                        ok.push(it["name"].as_str().unwrap_or("").to_string());
                    } else {
                        self.print(vec![Span::styled(format!("  {t}"), Style::new().fg(Color::Yellow))]);
                    }
                }
                if ok.is_empty() {
                    return Ok(());
                }
                if yes {
                    self.rm(ok, force)?;
                } else {
                    self.print(vec![Span::raw(format!("  delete {} item(s)? [y/N]", ok.len())).bold()]);
                    self.pending_rm = Some((ok, force));
                }
            }
            "estimate" => {
                let src = args.first().ok_or_else(|| anyhow!("usage: /estimate <source>"))?;
                self.start(Group::Gpu, "estimate", json!({"source": src}),
                           Job::Progress { what: format!("estimate {src}"), unit_bytes: false, started: Instant::now() })?;
            }
            "tune" => {
                let kernels = args.iter().any(|a| a == "--kernels");
                if let Some(a) = args.iter().find(|a| *a != "--kernels") {
                    bail!("unknown option {a} (usage: /tune [--kernels])");
                }
                self.live = vec![dim("measuring the hardware…")];
                self.start(Group::Gpu, "tune", json!({"kernels": kernels}),
                           Job::Progress { what: "tune".into(), unit_bytes: false, started: Instant::now() })?;
            }
            "compress" => {
                let mut pos = vec![];
                let (mut budget, mut name) = (None, None);
                let mut it = args.iter();
                while let Some(a) = it.next() {
                    match a.as_str() {
                        "--budget" => budget = Some(it.next().and_then(|v| v.parse::<f64>().ok()).ok_or_else(|| anyhow!("--budget <GiB>"))?),
                        "--name" => name = Some(it.next().ok_or_else(|| anyhow!("--name <name>"))?.clone()),
                        s if s.starts_with("--") => bail!("unknown option {s}"),
                        s => pos.push(s.to_string()),
                    }
                }
                let src = pos.first().ok_or_else(|| anyhow!("usage: /compress <source> [speed|balanced|capacity|none] [--budget GiB] [--name N]"))?;
                let policy = pos.get(1).cloned().unwrap_or("speed".into());
                if !POLICIES.contains(&policy.as_str()) {
                    bail!("policy must be one of {}", POLICIES.join(", "));
                }
                let what = format!("compress {}", name.clone().unwrap_or(format!("{src}-{policy}")));
                self.start(Group::Gpu, "compress", json!({"source": src, "policy": policy, "name": name,
                                                          "budget_bytes": budget.map(|b| (b * 1073741824.0) as u64)}),
                           Job::Progress { what, unit_bytes: false, started: Instant::now() })?;
            }
            "plan" | "load" => {
                let a = self.load_args(args)?;
                if cmd == "load" {
                    if let Some(b) = self.busy(Group::Gpu) {
                        bail!("busy: {b}");
                    }
                }
                let then_load = (cmd == "load").then(|| a.clone());
                self.start(Group::Quick, "plan", a, Job::Plan { then_load })?;
            }
            "unload" => {
                if let Some(b) = self.busy(Group::Gpu) {
                    bail!("busy: {b}");
                }
                let Some(l) = self.loaded.take() else {
                    self.print(vec![dim("  no model loaded")]);
                    return Ok(());
                };
                self.start(Group::Gpu, "unload", json!({}), Job::Simple)?;
                self.api_model(None);
                self.say(format!("  unloaded {}", l.name));
                self.messages.clear();
                self.last_tps.clear();
            }
            "reset" => {
                self.messages.clear();
                if self.loaded.is_some() {
                    self.start(Group::Gpu, "reset", json!({}), Job::Simple)?;
                }
                self.print(vec![dim("  conversation cleared")]);
            }
            "set" => self.set(args)?,
            c => bail!("unknown command /{c} (/help)"),
        }
        Ok(())
    }

    fn set(&mut self, args: &[String]) -> Result<()> {
        let Some(key) = args.first() else {
            for k in ["temperature", "max_tokens", "top_p", "top_k", "seed", "system"] {
                self.say(format!("  {k:12} {}", self.params[k]));
            }
            for (k, v) in &self.tvars.clone() {
                self.say(format!("  template.{k} {v}"));
            }
            return Ok(());
        };
        let val = args[1..].join(" ");
        if let Some(var) = key.strip_prefix("template.") {
            if val.is_empty() || val == "unset" {
                self.tvars.remove(var);
                self.say(format!("  template.{var} unset"));
            } else {
                let v: Value = serde_json::from_str(&val).unwrap_or(Value::String(val.clone()));
                self.say(format!("  template.{var} = {v}"));
                self.tvars.insert(var.to_string(), v);
            }
            return Ok(());
        }
        let v = match key.as_str() {
            "temperature" | "top_p" => json!(val.parse::<f64>().map_err(|_| anyhow!("{key} needs a number"))?),
            "max_tokens" | "top_k" => json!(val.parse::<u64>().map_err(|_| anyhow!("{key} needs an integer"))?),
            "seed" => if val.is_empty() || val == "unset" { Value::Null } else { json!(val.parse::<u64>().map_err(|_| anyhow!("seed needs an integer"))?) },
            "system" => json!(val),
            k => bail!("unknown setting {k} ({})", SETTINGS.join(", ")),
        };
        self.say(format!("  {key} = {v}"));
        self.params.insert(key.clone(), v);
        Ok(())
    }

    fn print_gpus(&mut self, g: &Value) {
        let t = table::gpu_table(g);
        self.print_table(&t);
        for l in g["profile"].as_array().into_iter().flatten() {
            self.print(vec![dim(format!("  {}", l.as_str().unwrap_or("")))]);
        }
    }

    fn print_table(&mut self, t: &table::Table) {
        let (title, lines) = t.render();
        self.print(vec![Span::raw(title).bold()]);
        for l in lines {
            self.print(l.into_iter().map(|(s, tone)| match tone {
                table::Tone::Plain => Span::raw(s),
                table::Tone::Dim => dim(s),
                table::Tone::Good => Span::styled(s, Style::new().fg(Color::Green)),
                table::Tone::Warn => Span::styled(s, Style::new().fg(Color::Yellow)),
                table::Tone::Bad => Span::styled(s, Style::new().fg(Color::Red)),
            }).collect());
        }
    }

    // -------------------------------------------------------------- completion
    fn suggestion(&self) -> Option<String> {
        let v = &self.input;
        if !v.starts_with('/') || self.cursor != v.chars().count() {
            return None;
        }
        let (head, word) = match v.rfind(' ') {
            Some(i) => (&v[..=i], &v[i + 1..]),
            None => ("", v.as_str()),
        };
        let cands: Vec<String> = if head.is_empty() {
            COMMANDS.iter().map(|c| format!("/{c}")).collect()
        } else {
            let words: Vec<&str> = head.split_whitespace().collect();
            let cmd = &words[0][1..];
            let pos = words[1..].iter().filter(|w| !w.starts_with("--")).count();
            let last = *words.last().unwrap();
            if word.starts_with('-') {
                match cmd {
                    "compress" => vec!["--budget".into(), "--name".into()],
                    "tune" => vec!["--kernels".into()],
                    "export" => vec!["--check".into(), "--out".into()],
                    "rm" => vec!["--force".into(), "--yes".into()],
                    "import-gguf" => vec!["--hf".into(), "--name".into()],
                    "plan" | "load" => vec!["--gpus".into(), "--ctx".into(), "--seqs".into(), "--no-offload".into()],
                    _ => vec![],
                }
            } else if last.starts_with("--") && !matches!(last, "--no-offload" | "--check" | "--force" | "--yes") {
                return None;
            } else {
                match (cmd, pos) {
                    ("estimate" | "compress", 0) => self.source_names.clone(),
                    ("compress", 1) => POLICIES.iter().map(|s| s.to_string()).collect(),
                    ("plan" | "load" | "export", 0) => self.model_names.clone(),
                    ("rm", _) => self.model_names.iter().chain(&self.source_names).cloned().collect(),
                    ("set", 0) => SETTINGS.iter().map(|s| s.to_string()).collect(),
                    _ => return None,
                }
            }
        };
        let mut c: Vec<&String> = cands.iter().filter(|c| c.starts_with(word) && c.as_str() != word).collect();
        c.sort();
        c.first().map(|c| format!("{head}{c}"))
    }

    fn byte_at(&self, ci: usize) -> usize {
        self.input.char_indices().nth(ci).map(|(b, _)| b).unwrap_or(self.input.len())
    }

    fn insert(&mut self, s: &str) {
        let b = self.byte_at(self.cursor);
        self.input.insert_str(b, s);
        self.cursor += s.chars().count();
    }

    fn on_key(&mut self, k: KeyEvent) {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let n = self.input.chars().count();
        match k.code {
            KeyCode::Char('c') if ctrl => {
                if !self.stop_generation() {
                    if self.input.is_empty() {
                        self.quit = true;
                    } else {
                        self.input.clear();
                        self.cursor = 0;
                    }
                }
            }
            KeyCode::Char('d') if ctrl => {
                if self.input.is_empty() {
                    self.quit = true;
                } else if self.cursor < n {
                    let b = self.byte_at(self.cursor);
                    self.input.remove(b);
                }
            }
            KeyCode::Char('l') if ctrl => self.out.push(vec![Span::raw("\x00clear")]),
            KeyCode::PageUp => self.tr.scroll_by(self.tr.height.saturating_sub(1).max(1) as isize),
            KeyCode::PageDown => self.tr.scroll_by(-(self.tr.height.saturating_sub(1).max(1) as isize)),
            KeyCode::Char('a') if ctrl => self.cursor = 0,
            KeyCode::Char('e') if ctrl => self.cursor = n,
            KeyCode::Char('u') if ctrl => {
                let b = self.byte_at(self.cursor);
                self.input.drain(..b);
                self.cursor = 0;
            }
            KeyCode::Char('k') if ctrl => {
                let b = self.byte_at(self.cursor);
                self.input.truncate(b);
            }
            KeyCode::Char('w') if ctrl => {
                let chars: Vec<char> = self.input.chars().collect();
                let mut i = self.cursor;
                while i > 0 && chars[i - 1] == ' ' {
                    i -= 1;
                }
                while i > 0 && chars[i - 1] != ' ' {
                    i -= 1;
                }
                let (a, b) = (self.byte_at(i), self.byte_at(self.cursor));
                self.input.drain(a..b);
                self.cursor = i;
            }
            KeyCode::Char(c) if !ctrl => self.insert(&c.to_string()),
            KeyCode::Enter => self.submit(),
            KeyCode::Esc => {
                self.stop_generation();
            }
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                let b = self.byte_at(self.cursor);
                self.input.remove(b);
            }
            KeyCode::Delete if self.cursor < n => {
                let b = self.byte_at(self.cursor);
                self.input.remove(b);
            }
            KeyCode::Left if self.cursor > 0 => self.cursor -= 1,
            KeyCode::Right | KeyCode::Tab | KeyCode::End if self.cursor == n => {
                if let Some(s) = self.suggestion() {
                    self.input = s;
                    self.cursor = self.input.chars().count();
                }
            }
            KeyCode::Right => self.cursor += 1,
            KeyCode::Home => self.cursor = 0,
            KeyCode::End => self.cursor = n,
            KeyCode::Up | KeyCode::Down if !self.history.is_empty() => {
                let up = k.code == KeyCode::Up;
                self.hpos = if up { self.hpos.saturating_sub(1) } else { (self.hpos + 1).min(self.history.len()) };
                self.input = self.history.get(self.hpos).cloned().unwrap_or_default();
                self.cursor = self.input.chars().count();
            }
            _ => {}
        }
    }

    // -------------------------------------------------------------- drawing
    /// Four lines under the input box: model and placement / sampling and speed / API (SPEC_29) / running jobs or keys.
    fn status(&self) -> Vec<Line<'static>> {
        fn row(label: &str, parts: Vec<Span<'static>>) -> Line<'static> {
            let mut v = vec![dim(format!("{label:<8}"))];
            for (i, x) in parts.into_iter().filter(|x| !x.content.is_empty()).enumerate() {
                if i > 0 {
                    v.push(dim(" · "));
                }
                v.push(x);
            }
            Line::from(v)
        }
        let pv = |k: &str| self.params[k].to_string();
        let model = match &self.loaded {
            Some(l) => row("model", vec![Span::raw(l.name.clone()).bold(), Span::raw(format!("ctx {}", l.ctx)),
                                         Span::raw(l.devices.clone())]),
            None if self.engine.is_none() && self.engine_err.is_some() => row("model", vec![Span::raw("engine failed").red()]),
            None if self.engine.is_none() => row("model", vec![dim("starting engine…")]),
            None => row("model", vec![dim("no model loaded"), dim("/load <model>")]),
        };
        let mut sp = vec![Span::raw(format!("temp {}", pv("temperature"))), Span::raw(format!("top_p {}", pv("top_p"))),
                          Span::raw(format!("top_k {}", pv("top_k"))), Span::raw(format!("max {}", pv("max_tokens")))];
        if !self.last_tps.is_empty() {
            sp.push(Span::raw(format!("last {}", self.last_tps)).green());
        }
        let busy: Vec<Span<'static>> =
            [Group::Gpu, Group::Io].into_iter().filter_map(|g| self.busy(g)).map(|b| Span::raw(format!("{b}…")).yellow()).collect();
        let state = if busy.is_empty() {
            row("keys", ["Enter send", "Tab complete", "↑↓ history", "wheel / PgUp scroll", "/help", "Ctrl+D quit"]
                .into_iter().map(dim).collect())
        } else {
            row("busy", busy.into_iter().chain([dim("Esc stops generation")]).collect())
        };
        let mut lines = vec![model, row("sample", sp), row("api", self.api_row()), state];
        let gpu: Vec<Vec<Span<'static>>> = match &self.gpu_devs {
            None => vec![vec![dim(if self.engine_err.is_some() { "n/a" } else { "detecting…" })]],
            Some(d) if d.is_empty() => vec![vec![dim("none")]],
            Some(_) if self.gpu_load.is_empty() => vec![vec![dim("reading…")]],
            Some(_) => {
                let used: Vec<u64> = self.loaded.as_ref().map(|l| l.devices.split('+')
                    .filter_map(|d| d.strip_prefix("cuda:")?.parse().ok()).collect()).unwrap_or_default();
                gpustat::rows(&self.gpu_load, &used)
            }
        };
        for (i, r) in gpu.into_iter().enumerate() {
            lines.push(Line::from([vec![dim(if i == 0 { "gpu     " } else { "        " })], r].concat()));
        }
        lines
    }

    /// Rows of the inline viewport: live row, input box (3), status (4), GPU rows.
    fn view_rows(&self) -> u16 {
        let n = self.gpu_devs.as_ref().map_or(1, |d| d.len().clamp(1, gpustat::MAX_ROWS));
        (1 + 3 + 4 + n) as u16
    }

    /// Alternate screen: the transcript above, the rows of the inline viewport below.
    fn draw_full(&self, frame: &mut ratatui::Frame) {
        let [top, bottom] = Layout::vertical([Constraint::Fill(1), Constraint::Length(self.view_rows())]).areas(frame.area());
        self.tr.render(top, frame.buffer_mut());
        self.draw(frame, bottom);
    }

    fn draw(&self, frame: &mut ratatui::Frame, area: ratatui::layout::Rect) {
        let [live, boxed, status] =
            Layout::vertical([Constraint::Length(1), Constraint::Length(3), Constraint::Fill(1)]).areas(area);
        let block = Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(Color::DarkGray));
        let prompt = block.inner(boxed).inner(Margin { horizontal: 1, vertical: 0 });
        block.render(boxed, frame.buffer_mut());
        let w = live.width as usize;
        // live row: keep the tail if it does not fit
        let mut spans = self.live.clone();
        let total: usize = spans.iter().map(|s| s.content.width()).sum();
        if total > w {
            let text: String = spans.iter().map(|s| s.content.as_ref()).collect();
            let mut tail = String::new();
            let mut tw = 0;
            for ch in text.chars().rev() {
                tw += ch.width().unwrap_or(0);
                if tw + 1 > w {
                    break;
                }
                tail.insert(0, ch);
            }
            spans = vec![dim("…"), Span::raw(tail)];
        }
        Paragraph::new(Line::from(spans)).render(live, frame.buffer_mut());

        // prompt with dimmed completion; scrolled so the cursor stays visible
        let pw = (prompt.width as usize).saturating_sub(3);
        let before: String = self.input.chars().take(self.cursor).collect();
        let after: String = self.input.chars().skip(self.cursor).collect();
        let ghost = self.suggestion().map(|s| s[self.input.len()..].to_string()).unwrap_or_default();
        let mut shown_before = before.clone();
        while shown_before.width() > pw.saturating_sub(1) {
            shown_before.remove(0);
        }
        let mut line = vec![Span::styled("> ", Style::new().fg(Color::Cyan).add_modifier(Modifier::BOLD)), Span::raw(shown_before.clone()),
                            Span::raw(after)];
        if self.input.is_empty() {
            line.push(dim("message, or /help"));
        } else {
            line.push(dim(ghost));
        }
        Paragraph::new(Line::from(line)).render(prompt, frame.buffer_mut());
        frame.set_cursor_position(Position::new(prompt.x + 2 + shown_before.width() as u16, prompt.y));
        let status = status.inner(Margin { horizontal: 2, vertical: 0 });
        Paragraph::new(self.status()).render(status, frame.buffer_mut());
    }
}

// ------------------------------------------------------------------ main loop
type Term = Terminal<CrosstermBackend<Stdout>>;

fn new_term(rows: u16) -> Result<Term> {
    Ok(Terminal::with_options(CrosstermBackend::new(std::io::stdout()), TerminalOptions { viewport: Viewport::Inline(rows) })?)
}

/// Alternate screen: the whole screen is the TUI's (the transcript is drawn from App::tr).
fn full_term() -> Result<Term> {
    Ok(Terminal::with_options(CrosstermBackend::new(std::io::stdout()), TerminalOptions { viewport: Viewport::Fullscreen })?)
}

/// Move the cursor to the last row first, so the input box sits at the bottom of the terminal from the start
/// (as Claude Code does) and the transcript is inserted above it, instead of following the shell's last line.
fn to_bottom() {
    use std::io::Write;
    if let (Ok((_, y)), Ok((_, h))) = (crossterm::cursor::position(), crossterm::terminal::size()) {
        let n = h.saturating_sub(1).saturating_sub(y);
        let mut o = std::io::stdout();
        let _ = write!(o, "{}", "\r\n".repeat(n as usize));
        let _ = o.flush();
    }
}

fn flush_out(term: &mut Term, app: &mut App, alt: bool) -> Result<()> {
    let w = term.size()?.width as usize;
    if alt {
        if app.tr.width != w {
            app.tr.rewrap(w);
        }
        app.tr.height = (term.size()?.height as usize).saturating_sub(app.view_rows() as usize);
        for spans in std::mem::take(&mut app.out) {
            if spans.len() == 1 && spans[0].content == "\x00clear" {
                app.tr.clear();
            } else {
                app.tr.push(spans);
            }
        }
        app.tr.scroll_by(0);
        return Ok(());
    }
    for spans in std::mem::take(&mut app.out) {
        if spans.len() == 1 && spans[0].content == "\x00clear" {
            term.clear()?;
            continue;
        }
        let rows = wrap(&spans, w);
        term.insert_before(rows.len() as u16, |buf| {
            for (i, r) in rows.iter().enumerate() {
                let area = ratatui::layout::Rect { y: buf.area.y + i as u16, height: 1, ..buf.area };
                r.clone().render(area, buf);
            }
            // insert_before writes every cell, including the one hidden behind a double-width character
            // (normally " "), which would put a space after each CJK character. An empty symbol prints
            // nothing, and the terminal cursor has already advanced two cells.
            let n = buf.content.len();
            let mut i = 0;
            while i < n {
                if buf.content[i].symbol().width() == 2 && i + 1 < n {
                    buf.content[i + 1].set_symbol("");
                    i += 2;
                } else {
                    i += 1;
                }
            }
        })?;
    }
    Ok(())
}

/// The TUI runs on the terminal's alternate screen: it starts on a clean screen and leaving it brings back the
/// shell's screen as it was (LZLLM_TUI_ALTSCREEN=0: draw inline below the shell's output, transcript kept in the
/// scrollback, as before).
fn alt_screen() -> bool {
    std::env::var("LZLLM_TUI_ALTSCREEN").map_or(true, |v| v != "0")
}

/// On the alternate screen the mouse is captured, so the wheel scrolls the transcript (terminals otherwise turn
/// it into ↑↓ there, which walked the input history); selecting text then needs Shift + drag in most terminals.
/// LZLLM_TUI_MOUSE=0: no capture.
fn mouse_capture(alt: bool) -> bool {
    alt && std::env::var("LZLLM_TUI_MOUSE").map_or(true, |v| v != "0")
}

/// Undo the terminal setup (also from the panic hook, so a crash does not leave the shell in raw mode / on the
/// alternate screen).
fn restore_terminal(alt: bool) {
    let _ = execute!(std::io::stdout(), DisableBracketedPaste);
    if mouse_capture(alt) {
        let _ = execute!(std::io::stdout(), DisableMouseCapture);
    }
    if alt {
        let _ = execute!(std::io::stdout(), LeaveAlternateScreen);
    }
    let _ = disable_raw_mode();
}

pub fn run(socket: Option<PathBuf>, api_opts: Option<api::Opts>) -> Result<()> {
    let (tx, rx): (Sender<Ev>, Receiver<Ev>) = channel();
    let mut app = App::new(tx.clone());
    app.api_opts = api_opts;
    // engine: shared daemon or a private child (its stderr goes to a log, not over the UI)
    let log = store::home().join("run").join(format!("engine-{}.log", std::process::id()));
    {
        let tx = tx.clone();
        let log = log.clone();
        let _ = std::fs::create_dir_all(log.parent().unwrap());
        std::thread::spawn(move || {
            let _ = tx.send(Ev::EngineReady(Engine::open_logged(socket.as_deref(), Some(&log))));
        });
    }
    let alt = alt_screen();
    enable_raw_mode()?;
    let setup = (|| -> Result<Term> {
        execute!(std::io::stdout(), EnableBracketedPaste)?;
        if alt {
            use crossterm::{cursor::MoveTo, terminal::{Clear, ClearType}};
            execute!(std::io::stdout(), EnterAlternateScreen, Clear(ClearType::All), MoveTo(0, 0))?;
            if mouse_capture(alt) {
                execute!(std::io::stdout(), EnableMouseCapture)?;
            }
            return full_term();
        }
        to_bottom();
        new_term(app.view_rows())
    })();
    let mut term = match setup {
        Ok(t) => t,
        Err(e) => {
            restore_terminal(alt);
            return Err(e.context("terminal setup (lzllm needs an interactive terminal; use `lzllm run` for pipes)"));
        }
    };
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        restore_terminal(alt);
        prev_hook(info);
    }));
    let mut rows = app.view_rows();
    let res = (|| -> Result<()> {
        for l in logo_lines(&store::home().display().to_string(), app.source_names.len(), app.model_names.len()) {
            app.print(l);
        }
        loop {
            flush_out(&mut term, &mut app, alt)?;
            if !alt && app.view_rows() != rows {
                // the GPU count is known: rebuild the viewport with one status row per GPU, from its top row
                term.clear()?;
                let top = term.get_frame().area().y;
                term.set_cursor_position(Position::new(0, top))?;
                rows = app.view_rows();
                term = new_term(rows)?;
            }
            if alt {
                term.draw(|f| app.draw_full(f))?;
            } else {
                term.draw(|f| app.draw(f, f.area()))?;
            }
            if app.quit {
                break;
            }
            // Keys are read on this thread: the inline viewport asks the terminal for the cursor position
            // (CSI 6n) while it inserts lines, and a reader thread blocked in event::read() would swallow
            // the reply. Engine events arrive on the channel; poll both, shortly while something streams.
            let mut evs: Vec<Ev> = Vec::new();
            let wait = Duration::from_millis(if app.jobs.is_empty() { 100 } else { 10 });
            if event::poll(wait)? {
                evs.push(Ev::Term(event::read()?));
                while evs.len() < 256 && event::poll(Duration::ZERO)? {
                    evs.push(Ev::Term(event::read()?));
                }
            }
            while evs.len() < 512 {
                match rx.try_recv() {
                    Ok(e) => evs.push(e),
                    Err(_) => break,
                }
            }
            if evs.is_empty() {
                continue;
            }
            let width = term.size()?.width as usize;
            for e in evs {
                match e {
                    Ev::Term(Event::Key(k)) if k.kind != KeyEventKind::Release => app.on_key(k),
                    Ev::Term(Event::Paste(s)) => app.insert(&s.replace(['\r', '\n'], " ")),
                    Ev::Term(Event::Resize(..)) => term.autoresize()?,
                    Ev::Term(Event::Mouse(m)) => match m.kind {
                        MouseEventKind::ScrollUp => app.tr.scroll_by(WHEEL_ROWS),
                        MouseEventKind::ScrollDown => app.tr.scroll_by(-WHEEL_ROWS),
                        _ => {}
                    },
                    Ev::Term(_) => {}
                    Ev::Eng(id, v) => app.on_engine(id, v, width),
                    Ev::EngineReady(Ok(e)) => {
                        let e = Arc::new(e);
                        app.engine = Some(e.clone());
                        app.start_api(e.clone());
                        if let Ok(g) = e.call("gpus", json!({})) {
                            app.print_gpus(&g);
                            let devs = gpustat::devs(&g);
                            app.gpu_devs = Some(devs.clone());
                            if !devs.is_empty() {
                                let tx = tx.clone();
                                std::thread::spawn(move || loop {
                                    if tx.send(Ev::GpuLoad(gpustat::sample(&devs))).is_err() {
                                        break;
                                    }
                                    std::thread::sleep(Duration::from_secs(1));
                                });
                            }
                        }
                    }
                    Ev::GpuLoad(l) => app.gpu_load = l,
                    Ev::EngineReady(Err(e)) => {
                        app.print(err_line(format!("engine: {e:#}")));
                        app.engine_err = Some(format!("{e:#}"));
                    }
                }
            }
        }
        Ok(())
    })();
    if !alt {
        // inline: leave the transcript in the scrollback; wipe only our rows and put the shell prompt there
        let _ = term.draw(|f| {
            let a = f.area();
            ratatui::widgets::Clear.render(a, f.buffer_mut());
        });
        let vp = term.get_frame().area();
        let _ = term.set_cursor_position(Position::new(0, vp.y));
    }
    let _ = term.show_cursor();
    restore_terminal(alt);  // alternate screen: the shell's screen comes back as it was
    let _ = std::panic::take_hook();
    let lost = app.engine.as_ref().is_some_and(|e| e.lost());
    let clean = res.is_ok() && app.engine_err.is_none() && !lost;
    drop(app); // drops the engine: a private daemon exits with us
    if clean {
        let _ = std::fs::remove_file(&log); // keep the engine log only when something went wrong
    } else if lost && log.exists() {
        eprintln!("lzllm: the engine exited unexpectedly; its log: {}", log.display());
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plain(l: &[Span]) -> String {
        l.iter().map(|s| s.content.as_ref()).collect()
    }

    fn lines(t: &Transcript, h: usize) -> (Vec<String>, usize) {
        let (rows, below) = t.view(h);
        (rows.iter().map(|l| plain(&l.spans)).collect(), below)
    }

    // the alternate screen's transcript: wheel / PgUp scroll it, new output keeps a scrolled view in place
    #[test]
    fn transcript_scroll() {
        let mut t = Transcript { height: 3, ..Default::default() };
        t.rewrap(10);
        for i in 0..6 {
            t.push(vec![Span::raw(format!("line {i}"))]);
        }
        assert_eq!(lines(&t, 3), (vec!["line 3".into(), "line 4".into(), "line 5".into()], 0));
        t.scroll_by(2);
        // scrolled: the last row is the "more rows below" note, so two rows of text
        assert_eq!(lines(&t, 3), (vec!["line 2".into(), "line 3".into()], 2));
        t.push(vec![Span::raw("line 6")]);
        assert_eq!(lines(&t, 3).0, vec!["line 2", "line 3"], "new output does not move a scrolled view");
        t.scroll_by(100);
        assert_eq!(t.scroll, 4, "clamped at the top (7 rows, 3 shown)");
        t.scroll_by(-100);
        assert_eq!(t.scroll, 0);
        t.push(vec![Span::raw("a long line that wraps")]);
        assert_eq!(lines(&t, 3).0, vec!["a long", "line that", "wraps"]);
        t.rewrap(40);
        assert_eq!(lines(&t, 3).0.last().unwrap(), "a long line that wraps", "re-wrapped to the new width");
        t.clear();
        assert_eq!(lines(&t, 3), (vec![], 0));
    }

    // spec/SPEC_23_tui_logo.md: five lines, 3 x 3 dots in a rounded box, colours of assets/logo.svg
    #[test]
    fn logo() {
        let home = format!("{}/.lzllm", std::env::var("HOME").unwrap_or_default());
        let rows = logo_lines(&home, 8, 12);
        let p: Vec<String> = rows.iter().map(|l| plain(l)).collect();
        assert_eq!(p.len(), 5);
        assert!(p[0].starts_with("╭───────╮") && p[4].starts_with("╰───────╯"));
        assert!(p[1..4].iter().all(|l| l.starts_with("│ ● ● ● │")));
        assert!(p[1].contains("lzllm"));
        assert!(p[3].contains("~/.lzllm · 8 sources, 12 compressed models"));
        assert!(p[4].contains("/help for commands"));
        let dots: Vec<Vec<(Color, bool)>> = rows[1..4].iter().map(|l| l.iter().filter(|s| s.content == "●")
            .map(|s| (s.style.fg.unwrap(), s.style.add_modifier.contains(Modifier::BOLD))).collect()).collect();
        assert_eq!(dots, vec![vec![(LOGO_LIGHT, false), (LOGO_DARK, false), (LOGO_LIGHT, false)],
                              vec![(LOGO_DARK, false), (LOGO_LIGHT, true), (LOGO_DARK, false)],
                              vec![(LOGO_LIGHT, false), (LOGO_DARK, false), (LOGO_ACCENT, false)]]);
    }
}
