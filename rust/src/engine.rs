//! Client of the Python engine daemon (lzllm/serve.py; its module docstring is the protocol).
//! Frames: 4-byte big-endian length + MessagePack map, both directions.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Map, Value};

use crate::store;

const MAX_FRAME: usize = 64 << 20;

#[derive(Debug)]
pub struct EngineError {
    pub message: String,
    #[allow(dead_code)] // exception class name from the daemon (e.g. "Cancelled"), for callers that branch on it
    pub kind: String,
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}
impl std::error::Error for EngineError {}

type Pending = Arc<Mutex<HashMap<u64, Sender<Value>>>>;

pub struct Engine {
    writer: Mutex<UnixStream>,
    next: AtomicU64,
    pending: Pending,
    child: Option<Child>,
    /// the daemon closed the connection (exited or crashed) before we dropped it
    lost: Arc<AtomicBool>,
}

/// The Python interpreter that has the `lzllm` package (torch + Triton):
/// $LZLLM_PYTHON, else a `.venv/bin/python` in the current directory or next to / above this executable
/// (the development layout runtime/rust/target/<profile>/lzllm -> runtime/.venv).
pub fn find_python() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("LZLLM_PYTHON") {
        return Ok(PathBuf::from(p));
    }
    // The checkout next to the executable comes first, so an installed `lzllm` is not captured by an unrelated
    // `.venv` in the current directory (spec/SPEC_24_install_script.md).
    let mut dirs: Vec<PathBuf> = std::env::current_exe()
        .map(|exe| exe.ancestors().skip(1).map(Path::to_path_buf).collect())
        .unwrap_or_default();
    dirs.push(std::env::current_dir()?);
    for d in dirs {
        let p = d.join(".venv/bin/python");
        if p.exists() && d.join("lzllm").is_dir() {
            return Ok(p);
        }
    }
    bail!("no Python environment with lzllm found: set LZLLM_PYTHON, or run `uv sync --extra rocm|cuda` in runtime/")
}

fn send_frame(w: &mut impl Write, v: &Value) -> Result<()> {
    let b = rmp_serde::to_vec_named(v)?;
    w.write_all(&(b.len() as u32).to_be_bytes())?;
    w.write_all(&b)?;
    Ok(())
}

fn recv_frame(r: &mut impl Read) -> Result<Option<Value>> {
    let mut h = [0u8; 4];
    match r.read_exact(&mut h) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e.into()),
    }
    let n = u32::from_be_bytes(h) as usize;
    if n > MAX_FRAME {
        bail!("frame too large: {n} bytes");
    }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(Some(rmp_serde::from_slice(&b)?))
}

impl Engine {
    /// Connect to a shared daemon on $LZLLM_HOME/engine.sock (`lzllm serve`) if one is listening,
    /// else start a private one as a child process (it exits when we do: it watches its stdin pipe).
    pub fn open(socket: Option<&Path>) -> Result<Engine> {
        Self::open_logged(socket, None)
    }

    /// Like `open`; a private daemon's stderr goes to `log` (the TUI must not get Python warnings on screen).
    pub fn open_logged(socket: Option<&Path>, log: Option<&Path>) -> Result<Engine> {
        let shared = socket.map(Path::to_path_buf).unwrap_or_else(|| store::home().join("engine.sock"));
        if let Ok(s) = UnixStream::connect(&shared) {
            return Self::from_stream(s, None);
        }
        if socket.is_some() {
            bail!("no engine listening on {}", shared.display());
        }
        let private = store::home().join("run").join(format!("engine-{}.sock", std::process::id()));
        Self::spawn(&private, log)
    }

    pub fn spawn(socket: &Path, log: Option<&Path>) -> Result<Engine> {
        if let Some(d) = socket.parent() {
            std::fs::create_dir_all(d)?;
        }
        let python = find_python()?;
        let mut child = Command::new(&python)
            .args(["-m", "lzllm.serve", "--exit-with-stdin", "--socket"])
            .arg(socket)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(match log {
                Some(p) => Stdio::from(std::fs::File::create(p).with_context(|| p.display().to_string())?),
                None => Stdio::inherit(),
            })
            .spawn()
            .with_context(|| format!("starting {}", python.display()))?;
        let mut out = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        loop {
            line.clear();
            if out.read_line(&mut line)? == 0 {
                let code = child.wait()?;
                let hint = log.map(|p| format!(" (log: {})", p.display())).unwrap_or_default();
                bail!("engine exited ({code}) before it was ready{hint}");
            }
            if line.starts_with("ready ") {
                break;
            }
        }
        let s = UnixStream::connect(socket).with_context(|| format!("connecting {}", socket.display()))?;
        Self::from_stream(s, Some(child))
    }

    fn from_stream(s: UnixStream, child: Option<Child>) -> Result<Engine> {
        let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
        let mut r = s.try_clone()?;
        let p2 = pending.clone();
        let lost = Arc::new(AtomicBool::new(false));
        let lost2 = lost.clone();
        std::thread::spawn(move || {
            let res = (|| -> Result<()> {
                while let Some(msg) = recv_frame(&mut r)? {
                    let id = msg["id"].as_u64().unwrap_or(0);
                    let last = matches!(msg["ev"].as_str(), Some("done" | "error"));
                    let mut p = p2.lock().unwrap();
                    if let Some(tx) = p.get(&id) {
                        let _ = tx.send(msg);
                    }
                    if last {
                        p.remove(&id);
                    }
                }
                Ok(())
            })();
            let why = match res {
                Ok(()) => "engine closed the connection".to_string(),
                Err(e) => format!("engine connection: {e}"),
            };
            lost2.store(true, Ordering::SeqCst);
            for (_, tx) in p2.lock().unwrap().drain() {
                let _ = tx.send(json!({"ev": "error", "error": why, "kind": "ConnectionClosed"}));
            }
        });
        Ok(Engine { writer: Mutex::new(s), next: AtomicU64::new(1), pending, child, lost })
    }

    /// The daemon went away (exit or crash) while we were connected.
    pub fn lost(&self) -> bool {
        self.lost.load(Ordering::SeqCst)
    }

    /// Send a request; its events (progress / token / done / error) arrive on the receiver.
    pub fn send(&self, op: &str, args: Value) -> Result<(u64, Receiver<Value>)> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let mut m = match args {
            Value::Object(m) => m,
            Value::Null => Map::new(),
            _ => bail!("request arguments must be a map"),
        };
        m.insert("id".into(), id.into());
        m.insert("op".into(), op.into());
        let (tx, rx) = channel();
        self.pending.lock().unwrap().insert(id, tx);
        send_frame(&mut *self.writer.lock().unwrap(), &Value::Object(m))?;
        Ok((id, rx))
    }

    /// Next event of a request; `Ok(None)` after its done was returned, `Err` for an error reply.
    pub fn next_event(rx: &Receiver<Value>) -> Result<Value> {
        let ev = rx.recv().map_err(|_| anyhow!("engine connection lost"))?;
        if ev["ev"] == "error" {
            return Err(EngineError {
                message: ev["error"].as_str().unwrap_or("?").to_string(),
                kind: ev["kind"].as_str().unwrap_or("").to_string(),
            }
            .into());
        }
        Ok(ev)
    }

    /// Run a request to completion, calling `on_event` for progress / token events; returns the done map.
    pub fn run(&self, op: &str, args: Value, mut on_event: impl FnMut(&Value)) -> Result<Value> {
        let (_, rx) = self.send(op, args)?;
        loop {
            let ev = Self::next_event(&rx)?;
            if ev["ev"] == "done" {
                return Ok(ev);
            }
            on_event(&ev);
        }
    }

    pub fn call(&self, op: &str, args: Value) -> Result<Value> {
        self.run(op, args, |_| {})
    }

    pub fn cancel(&self, target: u64) -> Result<()> {
        self.send("cancel", json!({ "target": target }))?;
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.writer.lock().map(|s| s.shutdown(std::net::Shutdown::Both));
        if let Some(mut c) = self.child.take() {
            drop(c.stdin.take()); // EOF on its stdin: the daemon exits (and removes its socket)
            let _ = c.wait();
        }
    }
}
