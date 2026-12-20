//! OpenAI-compatible HTTP API (spec/SPEC_28_openai_api.md): `lzllm api --model <m> [--port 8000]`.
//!
//! GET /v1/models, POST /v1/chat/completions (stream or not), POST /v1/completions, GET /health; and Ollama's
//! /api/tags, /api/show, /api/ps, /api/version, /api/chat, /api/generate (spec/SPEC_51_ollama_api.md).
//! The chat template and tokenizer run here (chat.rs, as in the TUI); the engine daemon generates token ids.

use std::io::Read;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{anyhow, Result};
use serde_json::{json, Map, Value};
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::chat::{Chat, Detok};
use crate::engine::Engine;
use crate::store;

pub struct Opts {
    pub host: String,
    pub port: u16,
    pub model: Option<String>,
    pub gpus: Option<Vec<u32>>,
    pub ctx: u32,
    /// KV slots of a model this API loads (1..16 or "auto"; spec/SPEC_48)
    pub seqs: Value,
    pub api_key: Option<String>,
}

struct Loaded {
    name: String,
    chat: Arc<Chat>,
    ctx: u64,
}

pub struct Api {
    eng: Arc<Engine>,
    opts: Opts,
    // generation holds a read lock, switching the model a write lock: a request never generates with the
    // template of one model while another is being loaded
    loaded: RwLock<Option<Loaded>>,
    /// inside the TUI: serve the model the TUI loaded, never load another (spec/SPEC_29_tui_api.md)
    follow: bool,
    stats: Mutex<Stats>,
}

#[derive(Default)]
struct Stats {
    requests: u64,
    active: u64,
    errors: u64,
    tokens: u64,
    last: Option<(Instant, String, u16)>, // when, "POST /v1/chat/completions", status
    last_error: Option<String>,
}

/// An HTTP error in OpenAI's shape.
struct ApiErr {
    status: u16,
    kind: &'static str,
    code: &'static str,
    message: String,
}

fn err(status: u16, kind: &'static str, code: &'static str, message: impl Into<String>) -> ApiErr {
    ApiErr { status, kind, code, message: message.into() }
}

fn bad(message: impl Into<String>) -> ApiErr {
    err(400, "invalid_request_error", "invalid_request", message)
}

impl From<anyhow::Error> for ApiErr {
    fn from(e: anyhow::Error) -> ApiErr {
        err(500, "server_error", "engine_error", format!("{e:#}"))
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn new_id(prefix: &str) -> String {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{prefix}-{n:x}")
}

fn header(k: &str, v: &str) -> Header {
    Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap()
}

fn json_response(status: u16, v: &Value) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_data(serde_json::to_vec(v).unwrap())
        .with_status_code(StatusCode(status))
        .with_header(header("Content-Type", "application/json"))
}

fn error_response(e: &ApiErr) -> Response<std::io::Cursor<Vec<u8>>> {
    json_response(e.status, &json!({"error": {"message": e.message, "type": e.kind, "code": e.code, "param": null}}))
}

/// Which API a request came in on: OpenAI's `/v1/...` or Ollama's `/api/chat`, `/api/generate`
/// (spec/SPEC_51_ollama_api.md). Generation is the same; requests are translated, answers shaped per wire.
#[derive(Clone, Copy, PartialEq)]
enum Wire {
    OpenAi,
    Ollama { generate: bool },
}

impl Wire {
    fn error(self, e: &ApiErr) -> Response<std::io::Cursor<Vec<u8>>> {
        match self {
            Wire::OpenAi => error_response(e),
            Wire::Ollama { .. } => json_response(e.status, &json!({"error": e.message})),
        }
    }
}

/// Ollama's `created_at`: RFC 3339, UTC, nanoseconds.
fn rfc3339(t: chrono::DateTime<chrono::Utc>) -> String {
    t.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true)
}

fn nanos(d: std::time::Duration) -> u64 {
    d.as_nanos() as u64
}

/// An Ollama model name to lzllm's: clients add the default tag `:latest`.
fn ollama_name(s: &str) -> &str {
    s.strip_suffix(":latest").unwrap_or(s)
}

/// An Ollama `/api/chat` or `/api/generate` body as the OpenAI body `completion` takes, and whether it goes
/// through the chat template (spec/SPEC_51 §2).
fn ollama_body(b: &Value, generate: bool) -> Result<(Value, bool), ApiErr> {
    let opt = &b["options"];
    let model = b["model"].as_str().or(b["name"].as_str()).unwrap_or("");
    let mut o = json!({"model": ollama_name(model), "stream": b["stream"].as_bool().unwrap_or(true),
                       "temperature": opt["temperature"].as_f64().unwrap_or(0.8),
                       "top_p": opt["top_p"].as_f64().unwrap_or(0.9),
                       "top_k": opt["top_k"].as_u64().unwrap_or(40)});
    if let Some(s) = opt["seed"].as_u64() {
        o["seed"] = s.into();
    }
    if let Some(n) = opt["num_predict"].as_i64().filter(|&n| n > 0) {
        o["max_tokens"] = n.into();
    }
    if !opt["stop"].is_null() {
        o["stop"] = opt["stop"].clone();
    }
    match &b["format"] {
        Value::Null => {}
        Value::String(s) if s.is_empty() => {}
        Value::String(s) if s == "json" => o["response_format"] = json!({"type": "json_object"}),
        f @ Value::Object(_) => o["response_format"] = json!({"type": "json_schema", "json_schema": {"schema": f}}),
        _ => return Err(bad("format must be \"json\" or a JSON schema object")),
    }
    match &b["think"] {
        Value::Bool(t) => o["chat_template_kwargs"] = json!({"enable_thinking": t}),
        Value::String(s) => o["chat_template_kwargs"] = json!({"enable_thinking": true, "reasoning_effort": s}),
        _ => {}
    }
    if b["tools"].is_array() {
        o["tools"] = b["tools"].clone();
    }
    let no_images = |v: &Value| match v["images"].as_array() {
        Some(a) if !a.is_empty() => Err(bad("images are not supported")),
        _ => Ok(()),
    };
    no_images(b)?;
    if !generate {
        let mut msgs = vec![];
        for m in b["messages"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
            no_images(m)?;
            let mut m = m.clone();
            if let Some(n) = m.get("tool_name").filter(|v| !v.is_null()).cloned() {
                m["name"] = n;
            }
            msgs.push(m);
        }
        o["messages"] = msgs.into();
        return Ok((o, true));
    }
    if b["suffix"].as_str().is_some_and(|s| !s.is_empty()) {
        return Err(bad("suffix (fill-in-the-middle) is not supported"));
    }
    let prompt = b["prompt"].as_str().unwrap_or("");
    if b["raw"] == true {
        o["prompt"] = prompt.into();
        return Ok((o, false));
    }
    let mut msgs = vec![];
    if let Some(s) = b["system"].as_str().filter(|s| !s.is_empty()) {
        msgs.push(json!({"role": "system", "content": s}));
    }
    msgs.push(json!({"role": "user", "content": prompt}));
    o["messages"] = msgs.into();
    Ok((o, true))
}

/// One Ollama answer object: a stream line, or (done) the last line / the whole non-streamed answer.
fn ollama_chunk(generate: bool, model: &str, text: &str, calls: &[crate::tools::Call], done: bool) -> Value {
    let mut v = json!({"model": model, "created_at": rfc3339(chrono::Utc::now())});
    if generate {
        v["response"] = text.into();
    } else {
        let mut m = json!({"role": "assistant", "content": text});
        if !calls.is_empty() {
            m["tool_calls"] = calls.iter().map(|c| json!({"function": {
                "name": c.name,
                "arguments": serde_json::from_str::<Value>(&c.args).unwrap_or_else(|_| json!(c.args))}})).collect();
        }
        v["message"] = m;
    }
    v["done"] = done.into();
    v
}

fn ndjson(v: &Value) -> Vec<u8> {
    let mut b = serde_json::to_vec(v).unwrap();
    b.push(b'\n');
    b
}

/// SSE body fed by the generating thread; when the client goes away, `respond` fails, this reader is dropped,
/// and the next send fails, which cancels the generation.
struct ChannelReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    pos: usize,
}

impl Read for ChannelReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.pos >= self.buf.len() {
            match self.rx.recv() {
                Ok(b) => {
                    self.buf = b;
                    self.pos = 0;
                }
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.pos);
        out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// `lzllm api`: load --model (if given), serve until killed.
pub fn run(eng: Engine, opts: Opts) -> Result<()> {
    let model = opts.model.clone();
    let api = start(Arc::new(eng), opts, false)?;
    if let Some(m) = model {
        api.ensure(&m).map_err(|e| anyhow!("{}", e.message))?;
    }
    eprintln!("lzllm api: listening on {}{}", api.url(), if api.opts.api_key.is_some() { " (API key required)" } else { "" });
    loop {
        std::thread::park();
    }
}

/// Bind and serve on background threads. `follow`: the TUI owns the model (set_model), requests never load one.
pub fn start(eng: Arc<Engine>, opts: Opts, follow: bool) -> Result<Arc<Api>> {
    let addr = format!("{}:{}", opts.host, opts.port);
    let server = Server::http(&addr).map_err(|e| anyhow!("{addr}: {e}"))?;
    let api = Arc::new(Api { eng, opts, loaded: RwLock::new(None), follow, stats: Mutex::new(Stats::default()) });
    let a = api.clone();
    std::thread::spawn(move || {
        for req in server.incoming_requests() {
            let api = a.clone();
            std::thread::spawn(move || api.handle(req));
        }
    });
    Ok(api)
}

impl Api {
    pub fn url(&self) -> String {
        format!("http://{}:{}/v1", self.opts.host, self.opts.port)
    }

    /// The TUI loaded / unloaded a model. Waits for API generations that are running (call it off the UI thread).
    pub fn set_model(&self, m: Option<(String, Arc<Chat>, u64)>) {
        *self.loaded.write().unwrap() = m.map(|(name, chat, ctx)| Loaded { name, chat, ctx });
    }

    /// Counters for the TUI's api row and /api.
    pub fn health(&self) -> Value {
        let s = self.stats.lock().unwrap();
        json!({"url": self.url(), "key": self.opts.api_key.is_some(), "requests": s.requests, "active": s.active,
               "errors": s.errors, "tokens": s.tokens,
               "last": s.last.as_ref().map(|(t, what, st)| json!({"ago": t.elapsed().as_secs_f64(), "what": what, "status": st})),
               "last_error": s.last_error,
               "model": self.loaded.try_read().ok().and_then(|l| l.as_ref().map(|l| l.name.clone()))})
    }

    fn record(&self, what: String, status: u16, tokens: usize, error: Option<&str>) {
        let mut s = self.stats.lock().unwrap();
        s.tokens += tokens as u64;
        if status >= 400 {
            s.errors += 1;
            s.last_error = error.map(|e| format!("{status} {e}"));
        }
        s.last = Some((Instant::now(), what, status));
    }
}

impl Api {
    /// The model `name` loaded (switching if another one is); returns nothing, callers take the read lock.
    fn ensure(&self, name: &str) -> Result<(), ApiErr> {
        if self.loaded.read().unwrap().as_ref().is_some_and(|l| l.name == name) {
            return Ok(());
        }
        if self.follow {
            return Err(match self.loaded.read().unwrap().as_ref() {
                None => err(503, "server_error", "no_model_loaded", "no model is loaded in the lzllm TUI (/load <model>)"),
                Some(l) => err(409, "invalid_request_error", "model_not_loaded",
                               format!("'{name}' is not loaded; the lzllm TUI has '{}' loaded (/load to switch)", l.name)),
            });
        }
        let m = store::model(name).map_err(|_| err(404, "invalid_request_error", "model_not_found",
                                                     format!("model '{name}' not found (lzllm list)")))?;
        let mut w = self.loaded.write().unwrap();
        if w.as_ref().is_some_and(|l| l.name == m.name) {
            return Ok(());
        }
        let chat = Arc::new(Chat::open(&m.path)?);
        eprintln!("lzllm api: loading {}", m.name);
        let args = json!({"model": m.name, "gpus": self.opts.gpus, "ctx": self.opts.ctx, "offload": true,
                          "seqs": self.opts.seqs});
        let done = self.eng.call("load", args)?;
        eprintln!("lzllm api: loaded {} ({:.1}s)", m.name, done["seconds"].as_f64().unwrap_or(0.0));
        *w = Some(Loaded { name: m.name, chat, ctx: done["ctx"].as_u64().unwrap_or(self.opts.ctx as u64) });
        Ok(())
    }

    fn handle(&self, req: Request) {
        if req.url().starts_with("/health") {
            return self.handle_inner(req);      // polled by monitors: not counted
        }
        {
            let mut s = self.stats.lock().unwrap();
            s.requests += 1;
            s.active += 1;
        }
        self.handle_inner(req);
        self.stats.lock().unwrap().active -= 1;
    }

    fn handle_inner(&self, mut req: Request) {
        let path = req.url().split('?').next().unwrap_or("").trim_end_matches('/').to_string();
        let method = req.method().clone();
        let what = format!("{method} {path}");
        // Ollama's paths answer in its shape (spec/SPEC_51)
        let wire = if path.is_empty() || path.starts_with("/api/") { Wire::Ollama { generate: false } } else { Wire::OpenAi };
        if let Some(key) = &self.opts.api_key {
            let ok = req.headers().iter().any(|h| h.field.equiv("Authorization")
                && h.value.as_str().strip_prefix("Bearer ").is_some_and(|k| k.trim() == key));
            if !ok && !matches!(path.as_str(), "/health" | "" | "/api/version") {
                let _ = req.respond(wire.error(&err(401, "invalid_request_error", "invalid_api_key",
                                                    "missing or wrong API key (Authorization: Bearer ...)")));
                self.record(what, 401, 0, Some("missing or wrong API key"));
                return;
            }
        }
        let mut body = String::new();
        if method == Method::Post && req.as_reader().read_to_string(&mut body).is_err() {
            let _ = req.respond(wire.error(&bad("could not read the request body")));
            self.record(what, 400, 0, Some("could not read the request body"));
            return;
        }
        let r = match (&method, path.as_str()) {
            (Method::Get, "/health") => {
                let cur = self.loaded.read().unwrap().as_ref().map(|l| l.name.clone());
                let _ = req.respond(json_response(200, &json!({"status": "ok", "model": cur})));
                return;                  // polled: not counted as the last request
            }
            (Method::Get, "/v1/models") => req.respond(json_response(200, &self.models())).map(|_| (200, 0, None)),
            (Method::Post, "/v1/chat/completions" | "/v1/completions") => {
                // answers the request itself (a stream is written while generating)
                Ok(match self.completion(req_json(&body), path.ends_with("chat/completions"), Wire::OpenAi, req) {
                    Ok(n) => (200, n, None),
                    Err(e) => (e.status, 0, Some(e.message)),
                })
            }
            (Method::Get | Method::Head, "") => {
                let _ = req.respond(Response::from_string("Ollama is running")
                    .with_header(header("Content-Type", "text/plain; charset=utf-8")));
                return;                  // a liveness probe: not counted as the last request
            }
            (Method::Get, "/api/version") => {
                let _ = req.respond(json_response(200, &json!({"version": OLLAMA_VERSION})));
                return;
            }
            (Method::Get, "/api/tags") => req.respond(json_response(200, &self.ollama_tags())).map(|_| (200, 0, None)),
            (Method::Get, "/api/ps") => req.respond(json_response(200, &self.ollama_ps())).map(|_| (200, 0, None)),
            (Method::Post, "/api/show") => {
                let r = req_json(&body).and_then(|b| self.ollama_show(&b));
                let st = r.as_ref().map_or_else(|e| e.status, |_| 200);
                let e = r.as_ref().err().map(|e| e.message.clone());
                req.respond(match &r { Ok(v) => json_response(200, v), Err(e) => wire.error(e) }).map(|_| (st, 0, e))
            }
            (Method::Post, "/api/chat" | "/api/generate") => {
                let generate = path == "/api/generate";
                let wire = Wire::Ollama { generate };
                let b = req_json(&body).and_then(|b| ollama_body(&b, generate).map(|t| (b, t)));
                Ok(match b {
                    Err(e) => {
                        let _ = req.respond(wire.error(&e));
                        (e.status, 0, Some(e.message))
                    }
                    // nothing to generate: load the model, as Ollama does
                    Ok((b, (o, _))) if (generate && b["prompt"].as_str().is_none_or(|p| p.is_empty()))
                        || (!generate && o["messages"].as_array().is_none_or(|m| m.is_empty())) => {
                        match self.ollama_load(&o, generate) {
                            Ok(v) => { let _ = req.respond(json_response(200, &v)); (200, 0, None) }
                            Err(e) => { let _ = req.respond(wire.error(&e)); (e.status, 0, Some(e.message)) }
                        }
                    }
                    Ok((_, (o, chat_mode))) => match self.completion(Ok(o), chat_mode, wire, req) {
                        Ok(n) => (200, n, None),
                        Err(e) => (e.status, 0, Some(e.message)),
                    },
                })
            }
            _ => {
                let m = if wire == Wire::OpenAi { format!("{method} {path} is not served") } else {
                    format!("{method} {path} is not served by lzllm (Ollama API: /api/tags, /api/show, /api/ps, \
                             /api/version, /api/chat, /api/generate)")
                };
                req.respond(wire.error(&err(404, "invalid_request_error", "not_found", m.clone()))).map(|_| (404, 0, Some(m)))
            }
        };
        match r {
            Ok((st, n, e)) => {
                if st >= 400 && !self.follow {
                    eprintln!("lzllm api: {st} {}", e.as_deref().unwrap_or(""));
                }
                self.record(what, st, n, e.as_deref());
            }
            Err(e) => self.record(what, 599, 0, Some(&format!("writing the response: {e}"))),
        }
    }

    fn models(&self) -> Value {
        let cur = self.loaded.read().unwrap().as_ref().map(|l| l.name.clone());
        let mut names: Vec<String> = store::models().into_iter().map(|m| m.name).collect();
        names.sort_by_key(|n| Some(n) != cur.as_ref());
        json!({"object": "list", "data": names.iter().map(|n| json!({"id": n, "object": "model", "created": 0,
                                                                        "owned_by": "lzllm"})).collect::<Vec<_>>()})
    }

    /// Ollama's `/api/tags` entry of a model (spec/SPEC_51 §3).
    fn ollama_model(m: &store::Model) -> Value {
        let cfg: Value = std::fs::read_to_string(m.path.join("config.json")).ok()
            .and_then(|s| serde_json::from_str(&s).ok()).unwrap_or(Value::Null);
        let family = cfg["model_type"].as_str().or(cfg["text_config"]["model_type"].as_str()).unwrap_or("").to_string();
        let gguf = m.policy() == "gguf";
        let modified = std::fs::metadata(m.path.join("manifest.json")).and_then(|x| x.modified()).ok()
            .map(|t| rfc3339(t.into())).unwrap_or_default();
        json!({"name": m.name, "model": m.name, "modified_at": modified, "size": m.size(), "digest": "",
               "details": {"parent_model": "", "format": if gguf { "gguf" } else { "safetensors" }, "family": family,
                           "families": [family], "parameter_size": "",
                           "quantization_level": if gguf { "GGUF" } else { "BF16" }}})
    }

    fn ollama_tags(&self) -> Value {
        let cur = self.loaded.read().unwrap().as_ref().map(|l| l.name.clone());
        let mut ms = store::models();
        ms.sort_by_key(|m| Some(&m.name) != cur.as_ref());
        json!({"models": ms.iter().map(Self::ollama_model).collect::<Vec<_>>()})
    }

    fn ollama_ps(&self) -> Value {
        let g = self.loaded.read().unwrap();
        let ms: Vec<Value> = g.as_ref().and_then(|l| store::model(&l.name).ok().map(|m| (l, m))).map(|(l, m)| {
            let mut v = Self::ollama_model(&m);
            v["size_vram"] = v["size"].clone();
            v["expires_at"] = json!("2099-01-01T00:00:00Z");
            v["context_length"] = l.ctx.into();
            v
        }).into_iter().collect();
        json!({"models": ms})
    }

    /// The context a request to `name` can use: the loaded one's, else what loading it would give.
    fn ctx_of(&self, name: &str) -> u64 {
        match self.loaded.read().unwrap().as_ref() {
            Some(l) if l.name == name => l.ctx,
            _ => self.opts.ctx as u64,
        }
    }

    fn ollama_show(&self, b: &Value) -> Result<Value, ApiErr> {
        let name = ollama_name(b["model"].as_str().or(b["name"].as_str()).unwrap_or(""));
        let m = store::model(name).map_err(|_| err(404, "invalid_request_error", "model_not_found",
                                                     format!("model '{name}' not found")))?;
        let mut v = Self::ollama_model(&m);
        let family = v["details"]["family"].as_str().unwrap_or("").to_string();
        let arch = if family.is_empty() { "lzllm".to_string() } else { family };
        let chat = Chat::open(&m.path).ok();
        let mut caps = vec!["completion"];
        if chat.as_ref().is_some_and(|c| c.template_has("tools")) {
            caps.push("tools");
        }
        let mut info = Map::new();
        info.insert("general.architecture".into(), json!(arch));
        info.insert(format!("{arch}.context_length"), json!(self.ctx_of(&m.name)));
        v["modelfile"] = json!("");
        v["parameters"] = json!("");
        v["template"] = json!(chat.as_ref().map(|c| c.template()).unwrap_or(""));
        v["model_info"] = Value::Object(info);
        v["capabilities"] = json!(caps);
        Ok(v)
    }

    /// A chat with no messages / a generate with no prompt: load the model and say so (Ollama's preload).
    fn ollama_load(&self, o: &Value, generate: bool) -> Result<Value, ApiErr> {
        let name = match o["model"].as_str().filter(|m| !m.is_empty()) {
            Some(m) => m.to_string(),
            None => return Err(bad("model is required")),
        };
        self.ensure(&name)?;
        let mut v = ollama_chunk(generate, &name, "", &[], true);
        v["done_reason"] = json!("load");
        Ok(v)
    }
}

/// The Ollama version `/api/version` reports: the API level these endpoints follow (spec/SPEC_51).
const OLLAMA_VERSION: &str = "0.9.0";

fn req_json(body: &str) -> Result<Value, ApiErr> {
    let v: Value = serde_json::from_str(body).map_err(|e| bad(format!("invalid JSON body: {e}")))?;
    if !v.is_object() {
        return Err(bad("the body must be a JSON object"));
    }
    Ok(v)
}

/// Text of an OpenAI message content: a string, or an array of {"type": "text", "text": ...} parts.
fn content_text(c: &Value) -> Result<String, ApiErr> {
    match c {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(String::new()),
        Value::Array(parts) => parts.iter().map(|p| match p["type"].as_str() {
            Some("text") => Ok(p["text"].as_str().unwrap_or("").to_string()),
            t => Err(bad(format!("content part type {t:?} is not supported (text only)"))),
        }).collect::<Result<Vec<_>, _>>().map(|v| v.concat()),
        _ => Err(bad("message content must be a string or an array of text parts")),
    }
}

/// Where generation ends: the text cut at the first stop string (if any), searched in `text` from `from`.
fn find_stop(text: &str, stops: &[String]) -> Option<usize> {
    stops.iter().filter(|s| !s.is_empty()).filter_map(|s| text.find(s.as_str())).min()
}

/// Bytes at the end of `text` that could still become a stop string: held back while streaming.
fn held_back(text: &str, stops: &[String]) -> usize {
    let mut keep = 0;
    for s in stops {
        for k in (1..s.len()).rev() {
            if k <= text.len() && text.is_char_boundary(text.len() - k) && s.is_char_boundary(k)
                && text.ends_with(&s[..k]) {
                keep = keep.max(k);
                break;
            }
        }
    }
    keep
}

/// A generated token's log-probability (spec/SPEC_47_logprobs.md): id, logprob, the top alternatives, and the
/// byte offset in the completion text where its text starts.
struct Lp {
    t: u32,
    lp: f64,
    top: Vec<(u32, f64)>,
    off: usize,
}

/// The number of top alternatives asked for: chat `logprobs: true` + `top_logprobs` (0..20), completions
/// `logprobs` (0..20); None when not asked.
fn logprobs_top(b: &Value, chat_mode: bool) -> Result<Option<u64>, ApiErr> {
    let top = if chat_mode {
        let n = &b["top_logprobs"];
        match &b["logprobs"] {
            Value::Bool(true) => Some(n.as_u64().unwrap_or(0)),
            Value::Null | Value::Bool(false) if n.is_null() => None,
            Value::Null | Value::Bool(false) => return Err(bad("top_logprobs needs logprobs: true")),
            _ => return Err(bad("logprobs must be a boolean")),
        }
    } else {
        match &b["logprobs"] {
            Value::Null => None,
            v => Some(v.as_u64().ok_or_else(|| bad("logprobs must be an integer 0..20"))?),
        }
    };
    if top.is_some_and(|n| n > 20) {
        return Err(bad("at most 20 top log-probabilities"));
    }
    Ok(top)
}

/// `choices[].logprobs` of the chat ({"content": [..]}) or completions ({"tokens", "token_logprobs", ..}) format.
fn logprobs_json(chat: &Chat, lps: &[Lp], chat_mode: bool) -> Value {
    if chat_mode {
        let entry = |t: u32, lp: f64| json!({"token": chat.token_text(t), "logprob": lp, "bytes": chat.token_bytes(t)});
        let content: Vec<Value> = lps.iter().map(|l| {
            let mut e = entry(l.t, l.lp);
            e["top_logprobs"] = l.top.iter().map(|&(t, lp)| entry(t, lp)).collect();
            e
        }).collect();
        json!({"content": content})
    } else {
        json!({
            "tokens": lps.iter().map(|l| chat.token_text(l.t)).collect::<Vec<_>>(),
            "token_logprobs": lps.iter().map(|l| l.lp).collect::<Vec<_>>(),
            "top_logprobs": lps.iter().map(|l| l.top.iter().map(|&(t, lp)| (chat.token_text(t), json!(lp)))
                                                  .collect::<Map<String, Value>>()).collect::<Vec<_>>(),
            "text_offset": lps.iter().map(|l| l.off).collect::<Vec<_>>(),
        })
    }
}

/// What a chat request asks of tools (spec/SPEC_49 §2): parse the output for tool calls; `prefix` is generation
/// text forced before the model's own (tool_choice required / named, Hermes format only).
struct ToolReq {
    prefix: String,
}

/// One finished choice.
struct Gen {
    text: String,
    n_out: usize,
    reason: &'static str,
    lps: Vec<Lp>,
    calls: Vec<crate::tools::Call>,
    /// when the first token arrived (Ollama's prompt / eval durations)
    first: Option<Instant>,
}

/// Messages for the chat template: role, content text, and the tool fields (assistant tool_calls with their
/// arguments as objects, tool_call_id, name).
fn template_messages(msgs: &[Value]) -> Result<Vec<Value>, ApiErr> {
    let mut out = vec![];
    for m in msgs {
        let role = m["role"].as_str().ok_or_else(|| bad("every message needs a role"))?;
        let role = if role == "developer" { "system" } else { role };
        let mut o = json!({"role": role, "content": content_text(&m["content"])?});
        if let Some(tc) = m["tool_calls"].as_array().filter(|a| !a.is_empty()) {
            o["tool_calls"] = tc.iter().map(|c| {
                let mut c = c.clone();
                if let Some(v) = c["function"]["arguments"].as_str().and_then(|a| serde_json::from_str::<Value>(a).ok()) {
                    c["function"]["arguments"] = v;
                }
                c
            }).collect();
        }
        for k in ["tool_call_id", "name"] {
            if let Some(v) = m.get(k).filter(|v| !v.is_null()) {
                o[k] = v.clone();
            }
        }
        out.push(o);
    }
    Ok(out)
}

/// `tools` (or the older `functions`) and `tool_choice` -> the tools for the template and what to parse.
fn tool_request(b: &Value, chat: &Chat) -> Result<(Option<Value>, Option<ToolReq>), ApiErr> {
    let tools: Vec<Value> = match (&b["tools"], &b["functions"]) {
        (Value::Array(a), _) if !a.is_empty() => a.clone(),
        (_, Value::Array(f)) if !f.is_empty() => f.iter().map(|f| json!({"type": "function", "function": f})).collect(),
        (Value::Null | Value::Array(_), _) => vec![],
        _ => return Err(bad("tools must be an array")),
    };
    for t in &tools {
        if t["function"]["name"].as_str().is_none_or(|n| n.is_empty()) {
            return Err(bad("every tool needs function.name"));
        }
    }
    if tools.is_empty() {
        return Ok((None, None));
    }
    let hermes = chat.template_has("<tool_call>");
    let choice = if b["tool_choice"].is_null() { &b["function_call"] } else { &b["tool_choice"] };
    let prefix = match choice {
        Value::Null => String::new(),
        Value::String(s) if s == "auto" => String::new(),
        Value::String(s) if s == "none" => return Ok((None, None)),
        Value::String(s) if s == "required" => if hermes { "<tool_call>\n".into() } else { String::new() },
        Value::Object(_) => {
            let name = choice["function"]["name"].as_str().or(choice["name"].as_str())
                .ok_or_else(|| bad("tool_choice: {\"type\": \"function\", \"function\": {\"name\": ...}}"))?;
            if !tools.iter().any(|t| t["function"]["name"] == name) {
                return Err(bad(format!("tool_choice names '{name}', which is not in tools")));
            }
            if hermes { format!("<tool_call>\n{{\"name\": {}, \"arguments\": ", json!(name)) } else { String::new() }
        }
        _ => return Err(bad("tool_choice must be auto, none, required or a function")),
    };
    Ok((Some(Value::Array(tools)), Some(ToolReq { prefix })))
}

/// `response_format` -> the grammar the output must follow (spec/SPEC_50), None for text.
fn response_format(b: &Value) -> Result<Option<Arc<crate::grammar::Grammar>>, ApiErr> {
    use crate::grammar::Grammar;
    let rf = &b["response_format"];
    if rf.is_null() {
        return Ok(None);
    }
    match rf["type"].as_str() {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(Arc::new(Grammar::json_object()))),
        Some("json_schema") => {
            let s = &rf["json_schema"]["schema"];
            if !s.is_object() {
                return Err(bad("response_format.json_schema.schema (an object) is required"));
            }
            Ok(Some(Arc::new(Grammar::from_schema(s))))
        }
        _ => Err(bad("response_format.type must be text, json_object or json_schema")),
    }
}

impl Api {
    /// Answers `req` itself; returns the number of generated tokens.
    fn completion(&self, body: Result<Value, ApiErr>, chat_mode: bool, wire: Wire, req: Request) -> Result<usize, ApiErr> {
        let t0 = Instant::now();
        let mut load = std::time::Duration::ZERO;
        let r = (|| -> Result<(Value, Arc<Chat>, String, Vec<u32>, Option<ToolReq>, std::sync::RwLockReadGuard<'_, Option<Loaded>>), ApiErr> {
            let b = body?;
            response_format(&b)?;
            let n = b["n"].as_u64().unwrap_or(1);
            if !b["n"].is_null() && !(1..=16).contains(&n) {
                return Err(bad("n must be 1..16"));
            }
            logprobs_top(&b, chat_mode)?;
            if !chat_mode && b.get("tools").is_some_and(|v| v.as_array().is_some_and(|a| !a.is_empty())) {
                return Err(bad("tools need /v1/chat/completions"));
            }
            let name = match b["model"].as_str() {
                Some(m) if !m.is_empty() => m.to_string(),
                _ => match self.loaded.read().unwrap().as_ref() {
                    Some(l) => l.name.clone(),
                    None if self.follow => return Err(err(503, "server_error", "no_model_loaded",
                                                          "no model is loaded in the lzllm TUI (/load <model>)")),
                    None => return Err(bad("model is required (no model is loaded)")),
                },
            };
            let tl = Instant::now();
            self.ensure(&name)?;
            load = tl.elapsed();
            let g = self.loaded.read().unwrap();
            let l = g.as_ref().ok_or_else(|| err(500, "server_error", "engine_error", "model unloaded"))?;
            if l.name != name {
                return Err(err(503, "server_error", "busy", "the model was switched by another request; retry"));
            }
            let chat = l.chat.clone();
            let mut tools = None;
            let text = if chat_mode {
                let msgs = b["messages"].as_array().ok_or_else(|| bad("messages (an array) is required"))?;
                if msgs.is_empty() {
                    return Err(bad("messages must not be empty"));
                }
                let out = template_messages(msgs)?;
                let mut vars = Map::new();
                if let Some(kw) = b["chat_template_kwargs"].as_object() {
                    vars.extend(kw.clone());
                }
                let (tv, tr) = tool_request(&b, &chat)?;
                if let Some(tv) = tv {
                    vars.insert("tools".into(), tv);
                }
                tools = tr;
                let mut t = chat.render(&Value::Array(out), true, &vars).map_err(|e| bad(format!("chat template: {e:#}")))?;
                if let Some(tr) = &tools {
                    t.push_str(&tr.prefix);
                }
                t
            } else {
                match &b["prompt"] {
                    Value::String(s) => s.clone(),
                    Value::Array(a) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
                    _ => return Err(bad("prompt must be a string")),
                }
            };
            let ids = chat.encode(&text)?;
            Ok((b, chat, name, ids, tools, g))
        })();
        let (b, chat, name, ids, tools, guard) = match r {
            Ok(x) => x,
            Err(e) => {
                let _ = req.respond(wire.error(&e));
                return Err(e);
            }
        };
        let ctx = guard.as_ref().map(|l| l.ctx).unwrap_or(self.opts.ctx as u64);
        let room = ctx.saturating_sub(ids.len() as u64);
        if room == 0 {
            let e = bad(format!("the prompt has {} tokens, the context is {ctx}", ids.len()));
            let _ = req.respond(wire.error(&e));
            return Err(e);
        }
        let max_new = b["max_completion_tokens"].as_u64().or(b["max_tokens"].as_u64()).unwrap_or(room).min(room);
        let stops: Vec<String> = match &b["stop"] {
            Value::String(s) => vec![s.clone()],
            Value::Array(a) => a.iter().filter_map(|s| s.as_str().map(String::from)).collect(),
            _ => vec![],
        };
        let mut params = json!({"token_ids": ids, "max_new_tokens": max_new,
                             "temperature": b["temperature"].as_f64().unwrap_or(1.0),
                             "top_p": b["top_p"].as_f64().unwrap_or(1.0)});
        if let Some(k) = b["top_k"].as_u64() { params["top_k"] = k.into(); } else { params["top_k"] = 0.into(); }
        let seed = b["seed"].as_u64();
        let lp_top = logprobs_top(&b, chat_mode).unwrap_or(None);
        if let Some(n) = lp_top { params["logprobs"] = n.into(); }
        let grammar = response_format(&b).unwrap_or(None);
        if grammar.is_some() {          // every token waits for the mask collect() sends (spec/SPEC_50 §1)
            params["mask"] = true.into();
            params["speculative"] = false.into();
        }
        let gr = grammar.as_ref();
        let n = b["n"].as_u64().unwrap_or(1) as usize;
        let stream = b["stream"] == true;
        let usage_in_stream = b["stream_options"]["include_usage"] == true;
        let (id, created) = (new_id(if chat_mode { "chatcmpl" } else { "cmpl" }), now());
        let object = if chat_mode { "chat.completion" } else { "text_completion" };
        let n_prompt = ids.len();
        let t_sent = Instant::now();
        // Ollama's closing stats (spec/SPEC_51 §3): durations in nanoseconds
        let stats = |v: &mut Value, g: &Gen| {
            let first = g.first.unwrap_or(t_sent);
            v["done_reason"] = json!(if g.reason == "length" { "length" } else { "stop" });
            v["total_duration"] = nanos(t0.elapsed()).into();
            v["load_duration"] = nanos(load).into();
            v["prompt_eval_count"] = n_prompt.into();
            v["prompt_eval_duration"] = nanos(first.saturating_duration_since(t_sent)).into();
            v["eval_count"] = g.n_out.into();
            v["eval_duration"] = nanos(first.elapsed()).into();
        };
        // one generate per choice: the daemon shares the prompt's KV and decodes them together (spec/SPEC_48)
        let mut sent = vec![];
        for k in 0..n {
            let mut p = params.clone();
            if let Some(s) = seed { p["seed"] = (s + k as u64).into(); }
            match self.eng.send("generate", p) {
                Ok(x) => sent.push(x),
                Err(e) => {
                    for (rid, _) in &sent { let _ = self.eng.cancel(*rid); }
                    let e = ApiErr::from(e);
                    let _ = req.respond(wire.error(&e));
                    return Err(e);
                }
            }
        }
        let lp_json = |lps: &[Lp]| -> Value {
            if lp_top.is_none() { Value::Null } else { logprobs_json(&chat, lps, chat_mode) }
        };
        let tp = tools.as_ref().map(|t| t.prefix.as_str());
        if !stream {
            let res: Vec<Result<Gen, ApiErr>> = std::thread::scope(|s| {
                let hs: Vec<_> = sent.into_iter().map(|(rid, rx)| {
                    let chat = &chat;
                    let stops = &stops;
                    s.spawn(move || self.collect(chat, rid, &rx, stops, tp, gr, |_, _| true))
                }).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(err(500, "server_error", "engine_error", "panic")))).collect()
            });
            drop(guard);
            if let Wire::Ollama { generate } = wire {
                let g = match res.into_iter().next() {
                    Some(Ok(g)) => g,
                    Some(Err(e)) => {
                        let _ = req.respond(wire.error(&e));
                        return Err(e);
                    }
                    None => unreachable!("n is 1"),
                };
                let mut v = ollama_chunk(generate, &name, &g.text, &g.calls, true);
                stats(&mut v, &g);
                let _ = req.respond(json_response(200, &v));
                return Ok(g.n_out);
            }
            let mut choices = vec![];
            let mut n_out = 0;
            for (k, r) in res.into_iter().enumerate() {
                let g = match r {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = req.respond(wire.error(&e));
                        return Err(e);
                    }
                };
                n_out += g.n_out;
                choices.push(if chat_mode {
                    let mut msg = json!({"role": "assistant", "content": g.text});
                    if !g.calls.is_empty() {
                        msg["content"] = if g.text.is_empty() { Value::Null } else { json!(g.text) };
                        msg["tool_calls"] = json!(crate::tools::to_json(&g.calls));
                    }
                    json!({"index": k, "message": msg, "finish_reason": g.reason, "logprobs": lp_json(&g.lps)})
                } else {
                    json!({"index": k, "text": g.text, "finish_reason": g.reason, "logprobs": lp_json(&g.lps)})
                });
            }
            let v = json!({"id": id, "object": object, "created": created, "model": name, "choices": choices,
                           "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_out, "total_tokens": n_prompt + n_out}});
            let _ = req.respond(json_response(200, &v));
            return Ok(n_out);
        }

        // stream: server-sent events from a channel the generating threads below feed
        let (tx, brx): (Sender<Vec<u8>>, Receiver<Vec<u8>>) = channel();
        let chunk_obj = if chat_mode { "chat.completion.chunk" } else { "text_completion" };
        let event = |k: usize, delta: Value, reason: Value, lp: Value| -> Vec<u8> {
            let choice = if chat_mode {
                json!({"index": k, "delta": delta, "finish_reason": reason, "logprobs": lp})
            } else {
                json!({"index": k, "text": delta["content"].as_str().unwrap_or(""), "finish_reason": reason, "logprobs": lp})
            };
            let mut v = json!({"id": id, "object": chunk_obj, "created": created, "model": name, "choices": [choice]});
            if usage_in_stream {
                v["usage"] = Value::Null;
            }
            format!("data: {}\n\n", serde_json::to_string(&v).unwrap()).into_bytes()
        };
        let ollama = match wire { Wire::Ollama { generate } => Some(generate), Wire::OpenAi => None };
        let ctype = if ollama.is_some() { "application/x-ndjson" } else { "text/event-stream" };
        let resp = Response::new(StatusCode(200), vec![header("Content-Type", ctype),
                                                       header("Cache-Control", "no-cache")],
                                 ChannelReader { rx: brx, buf: vec![], pos: 0 }, None, None);
        let writer = std::thread::spawn(move || { let _ = req.respond(resp); });
        let res: Vec<Result<Gen, ApiErr>> = std::thread::scope(|s| {
            let hs: Vec<_> = sent.into_iter().enumerate().map(|(k, (rid, rx))| {
                let (tx, chat, stops, event, lp_json, stats, name) = (tx.clone(), &chat, &stops, &event, &lp_json, &stats, &name);
                s.spawn(move || {
                    let mut alive = true;
                    if let Some(generate) = ollama {
                        let r = self.collect(chat, rid, &rx, stops, tp, gr, |piece, _| {
                            alive &= tx.send(ndjson(&ollama_chunk(generate, name, piece, &[], false))).is_ok();
                            alive
                        });
                        match &r {
                            Ok(g) => {
                                if !g.calls.is_empty() {
                                    let _ = tx.send(ndjson(&ollama_chunk(generate, name, "", &g.calls, false)));
                                }
                                let mut v = ollama_chunk(generate, name, "", &[], true);
                                stats(&mut v, g);
                                let _ = tx.send(ndjson(&v));
                            }
                            Err(e) => {
                                let _ = tx.send(ndjson(&json!({"error": e.message})));
                            }
                        }
                        return r;
                    }
                    if chat_mode {
                        alive &= tx.send(event(k, json!({"role": "assistant", "content": ""}), Value::Null, Value::Null)).is_ok();
                    }
                    let r = self.collect(chat, rid, &rx, stops, tp, gr, |piece, lps| {
                        alive &= tx.send(event(k, json!({"content": piece}), Value::Null, lp_json(lps))).is_ok();
                        alive
                    });
                    match &r {
                        Ok(g) => {
                            for (j, c) in crate::tools::to_json(&g.calls).into_iter().enumerate() {
                                let mut c = c;
                                c["index"] = j.into();
                                let _ = tx.send(event(k, json!({"tool_calls": [c]}), Value::Null, Value::Null));
                            }
                            let _ = tx.send(event(k, json!({}), json!(g.reason), Value::Null));
                        }
                        Err(e) => {
                            let _ = tx.send(format!("data: {}\n\n", json!({"error": {"message": e.message, "type": e.kind, "code": e.code}})).into_bytes());
                        }
                    }
                    r
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(err(500, "server_error", "engine_error", "panic")))).collect()
        });
        drop(guard);
        let n_gen: usize = res.iter().map(|r| r.as_ref().map(|g| g.n_out).unwrap_or(0)).sum();
        if usage_in_stream && ollama.is_none() && res.iter().all(|r| r.is_ok()) {
            let u = json!({"id": id, "object": chunk_obj, "created": created, "model": name, "choices": [],
                           "usage": {"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen}});
            let _ = tx.send(format!("data: {}\n\n", u).into_bytes());
        }
        if ollama.is_none() {
            let _ = tx.send(b"data: [DONE]\n\n".to_vec());
        }
        drop(tx);
        let _ = writer.join();
        Ok(n_gen)
    }

    /// Runs a generation to its end: text (cut at a stop string), generated token count, finish_reason, the
    /// tokens' log-probabilities when they were asked for (those of tokens starting before the cut), and the
    /// tool calls when `tools` (the forced generation prefix) is given and the output has some (then text is the
    /// content before them and finish_reason "tool_calls"; spec/SPEC_49 §2).
    /// `emit` gets the text as it becomes final (held back while it could still be the start of a stop string or
    /// of a tool call) with the log-probabilities of the tokens that start in it;
    /// it returns false when the client is gone, which cancels the generation.
    fn collect(&self, chat: &Chat, rid: u64, rx: &Receiver<Value>, stops: &[String], tools: Option<&str>,
               grammar: Option<&Arc<crate::grammar::Grammar>>,
               mut emit: impl FnMut(&str, &[Lp]) -> bool) -> Result<Gen, ApiErr> {
        // constrained output (spec/SPEC_50): the mask of step k goes out once token k - 1 is known
        let mut con = grammar.map(|g| crate::grammar::Constrainer::new(g.clone(), chat.vocab()));
        let send_mask = |c: &mut crate::grammar::Constrainer, step: usize| -> Result<(), ApiErr> {
            let m = c.mask();
            self.eng.send("mask", json!({"target": rid, "step": step, "allow": crate::grammar::hex(&m), "eos": c.done()}))?;
            Ok(())
        };
        if let Some(c) = con.as_mut() {
            send_mask(c, 0)?;
        }
        let mut det = Detok::new();
        let (mut text, mut sent, mut n_out) = (String::new(), 0usize, 0usize);
        let (mut lps, mut lp_sent): (Vec<Lp>, usize) = (vec![], 0);
        // tools: the raw text (special tokens kept, after the forced prefix) and where each token starts in it
        // and in text, to hold back exactly the tokens a tool call may start in
        let mut raw = tools.unwrap_or("").to_string();
        let mut offs: Vec<(usize, usize)> = vec![];
        let mut stopped = false;
        let mut cancelled = false;
        let mut first = None;
        let done = loop {
            let ev = Engine::next_event(rx)?;
            if ev["ev"] == "done" {
                break ev;
            }
            if ev["ev"] == "error" {
                return Err(err(500, "server_error", "engine_error", ev["error"].as_str().unwrap_or("engine error").to_string()));
            }
            let Some(t) = ev["t"].as_u64() else { continue };
            first.get_or_insert_with(Instant::now);
            if stopped || cancelled {
                continue;              // tokens already on their way after the cancel
            }
            n_out += 1;
            if let Some(c) = con.as_mut() {
                c.advance(&chat.token_bytes(t as u32));
                send_mask(c, n_out)?;
            }
            if let Some(lp) = ev["lp"].as_f64() {
                let top = ev["top"].as_array().map(|a| a.iter().filter_map(|p| {
                    Some((p.get(0)?.as_u64()? as u32, p.get(1)?.as_f64()?))
                }).collect()).unwrap_or_default();
                lps.push(Lp { t: t as u32, lp, top, off: text.len() });
            }
            if tools.is_some() {
                offs.push((raw.len(), text.len()));
                raw.push_str(&chat.token_text(t as u32));
            }
            text.push_str(&det.push(chat, t as u32)?);
            if let Some(cut) = find_stop(&text, stops) {
                text.truncate(cut);
                stopped = true;
                self.eng.cancel(rid)?;
            }
            let mut upto = if stopped { text.len() } else { text.len() - held_back(&text, stops) };
            if tools.is_some() {
                if let Some(r) = crate::tools::hold_from(&raw) {
                    let i = offs.iter().rposition(|&(rs, _)| rs <= r).unwrap_or(0);
                    upto = upto.min(offs.get(i).map_or(0, |o| o.1));
                }
            }
            if upto > sent {
                let j = lp_sent + lps[lp_sent..].iter().take_while(|l| l.off < upto).count();
                if !emit(&text[sent..upto], &lps[lp_sent..j]) {
                    cancelled = true;
                    self.eng.cancel(rid)?;
                }
                sent = upto;
                lp_sent = j;
            }
        };
        if !stopped {
            text.push_str(&det.flush(chat)?);
            if let Some(cut) = find_stop(&text, stops) {
                text.truncate(cut);
                stopped = true;
            }
        }
        let mut calls = vec![];
        if tools.is_some() && !stopped {
            if let Some((content, cs)) = crate::tools::parse(&raw) {
                calls = cs;
                text = content.unwrap_or_default();
                if !text.starts_with(&text_sent(&text, sent)) {
                    sent = text.len();      // the streamed part and the parsed content disagree: send no more
                }
                lps.retain(|l| l.off < text.len());
            }
        }
        if stopped {
            lps.retain(|l| l.off < text.len());
        }
        let (s0, l0) = (sent.min(text.len()), lp_sent.min(lps.len()));
        if (text.len() > s0 || lps.len() > l0) && !cancelled {
            emit(&text[s0..], &lps[l0..]);
        }
        let reason = if !calls.is_empty() { "tool_calls" } else if stopped { "stop" } else {
            match done["reason"].as_str() {
                Some("length" | "ctx") => "length",
                _ => "stop",
            }
        };
        Ok(Gen { text, n_out, reason, lps, calls, first })
    }
}

/// The first `sent` bytes of `text`, or all of it when shorter (the content already streamed).
fn text_sent(text: &str, sent: usize) -> String {
    let mut k = sent.min(text.len());
    while !text.is_char_boundary(k) {
        k -= 1;
    }
    text[..k].to_string()
}
