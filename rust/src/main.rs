//! lzllm (Rust front end, spec/SPEC_rust_frontend.md stage 2). The GPU work runs in the Python engine daemon
//! (lzllm/serve.py), started as a child process unless a shared `lzllm serve` is listening.

mod api;
mod chat;
mod engine;
mod grammar;
mod gpustat;
mod store;
mod table;
mod tools;
mod tui;

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use serde_json::{json, Map, Value};

use chat::{Chat, Detok};
use engine::Engine;
use store::gib;

#[derive(Parser)]
#[command(name = "lzllm", about = "lossless-compressed LLM runtime", version)]
struct Cli {
    /// engine socket (default: $LZLLM_HOME/engine.sock if `lzllm serve` is running, else a private child)
    #[arg(long, global = true)]
    socket: Option<PathBuf>,
    /// API options of the TUI (`lzllm --api-port 8001`)
    #[command(flatten)]
    tui: TuiOpts,
    /// default: the TUI
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Args, Clone)]
struct LoadOpts {
    model: String,
    /// GPUs in fill order, e.g. 1,0 (default: all)
    #[arg(long, value_delimiter = ',')]
    gpus: Option<Vec<u32>>,
    #[arg(long, default_value_t = 8192)]
    ctx: u32,
    /// KV slots: requests generated at once, each with its own cached conversation (1..16 or auto)
    #[arg(long, default_value = "1", value_parser = parse_seqs)]
    seqs: Value,
    #[arg(long)]
    no_offload: bool,
}

#[derive(Args, Clone)]
struct BenchOpts {
    #[command(flatten)]
    load: LoadOpts,
    /// also the decode of the 256 tokens ending at these context positions, e.g. --at 4096,32768
    #[arg(long, value_delimiter = ',')]
    at: Vec<u32>,
}

#[derive(Args, Clone)]
struct TuiOpts {
    /// port of the OpenAI- and Ollama-compatible API started with the TUI
    #[arg(long, global = true, default_value_t = 8000)]
    api_port: u16,
    #[arg(long, global = true, default_value = "127.0.0.1")]
    api_host: String,
    /// require `Authorization: Bearer <key>` (default: $LZLLM_API_KEY)
    #[arg(long, global = true)]
    api_key: Option<String>,
    /// do not start the API (also LZLLM_TUI_API=0)
    #[arg(long, global = true)]
    no_api: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// terminal UI (the default); also serves the OpenAI- and Ollama-compatible API on 127.0.0.1:8000 (spec/SPEC_29_tui_api.md)
    Tui,
    /// sources and compressed models (reads $LZLLM_HOME, no engine needed)
    List,
    /// GPUs and usable VRAM
    Gpus,
    /// placement of a model on the GPUs / host
    Plan(LoadOpts),
    /// chat in the terminal (or answer one --prompt)
    Run {
        #[command(flatten)]
        load: LoadOpts,
        #[arg(long)]
        prompt: Option<String>,
        #[arg(long, default_value_t = 512)]
        max_tokens: u32,
        #[arg(long, default_value_t = 0.7)]
        temperature: f64,
        #[arg(long, default_value_t = 0.9)]
        top_p: f64,
        #[arg(long, default_value_t = 40)]
        top_k: u32,
        #[arg(long)]
        seed: Option<u64>,
        #[arg(long)]
        system: Option<String>,
        /// extra chat-template variable, e.g. --template-var enable_thinking=false (JSON value)
        #[arg(long = "template-var", value_parser = parse_kv)]
        template_vars: Vec<(String, Value)>,
    },
    /// prefill / decode speed
    Bench(BenchOpts),
    /// download a model from the Hugging Face Hub (into $LZLLM_HOME/hf)
    Pull { repo: String },
    /// register a local HF model directory (fetches missing tokenizer files from --repo)
    Import {
        dir: PathBuf,
        #[arg(long)]
        repo: Option<String>,
    },
    /// register a GGUF file (llama architecture) as a model; config + tokenizer from --hf
    ImportGguf {
        file: PathBuf,
        /// HF repo id or directory with config.json + tokenizer of the same model
        #[arg(long)]
        hf: String,
        /// default: the file name without .gguf
        #[arg(long)]
        name: Option<String>,
    },
    /// compressed size of each policy (and, after `lzllm tune`, their ranking on this machine)
    Estimate { source: String },
    /// lossless compression of a source model
    Compress {
        source: String,
        #[arg(long, default_value = "speed", value_parser = ["speed", "balanced", "capacity", "none"])]
        policy: String,
        /// balanced only (default: fit the GPUs here)
        #[arg(long)]
        budget_gb: Option<f64>,
        /// default: <source>-<policy>
        #[arg(long)]
        name: Option<String>,
    },
    /// rebuild the original checkpoint byte for byte (--check: verify SHA-256 only)
    Export {
        model: String,
        /// default: $LZLLM_HOME/hf/<source>
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        check: bool,
    },
    /// delete compressed / source models (a source only if a compressed model can rebuild it)
    Rm {
        #[arg(required = true)]
        names: Vec<String>,
        /// do not ask
        #[arg(short = 'y', long)]
        yes: bool,
        /// also delete what cannot be restored
        #[arg(long)]
        force: bool,
    },
    /// kernel correctness on this hardware (no model files needed)
    Selftest {
        #[arg(long, value_delimiter = ',')]
        gpus: Option<Vec<u32>>,
    },
    /// measure this machine (GPU order, offload streaming, policy ranking) and kernel configs where needed
    Tune {
        /// search kernel launch configs even where measured defaults exist
        #[arg(long)]
        kernels: bool,
        /// kernel search on these GPUs only
        #[arg(long, value_delimiter = ',')]
        gpus: Option<Vec<u32>>,
        /// kernel keys to search, e.g. zn4.m1 eh.m1
        #[arg(long, num_args = 1..)]
        keys: Option<Vec<String>>,
    },
    /// OpenAI-compatible HTTP API (/v1/chat/completions, /v1/completions, /v1/models; spec/SPEC_28_openai_api.md)
    /// and Ollama-compatible (/api/chat, /api/generate, /api/tags, /api/show; spec/SPEC_51_ollama_api.md)
    Api {
        /// model to load at start (default: the first request's `model`)
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 8000)]
        port: u16,
        /// GPUs in fill order, e.g. 1,0 (default: all, fastest first after `lzllm tune`)
        #[arg(long, value_delimiter = ',')]
        gpus: Option<Vec<u32>>,
        #[arg(long, default_value_t = 8192)]
        ctx: u32,
        /// KV slots: requests generated at once (batched), each keeping its conversation's KV; 1..16 or auto
        /// (the most, up to 4, that fit without moving more to host memory)
        #[arg(long, default_value = "auto", value_parser = parse_seqs)]
        seqs: Value,
        /// require `Authorization: Bearer <key>` (default: $LZLLM_API_KEY, else no key)
        #[arg(long)]
        api_key: Option<String>,
    },
    /// check the Rust chat template + tokenizer against transformers (token ids and text) for every model
    CheckTemplate {
        /// only these models (default: all compressed models)
        models: Vec<String>,
        /// also check these directories that only hold tokenizer files (tokenizer.json, tokenizer_config.json)
        #[arg(long = "dir")]
        dirs: Vec<PathBuf>,
    },
}

fn parse_kv(s: &str) -> Result<(String, Value), String> {
    let (k, v) = s.split_once('=').ok_or("expected key=value")?;
    Ok((k.to_string(), serde_json::from_str(v).unwrap_or(Value::String(v.to_string()))))
}

/// `--seqs`: a number of KV slots 1..16, or "auto" (the most, up to 4, that keep the one-slot placement).
pub fn seqs_arg(s: &str) -> Result<Value> {
    if s == "auto" {
        return Ok(json!("auto"));
    }
    match s.parse::<u32>() {
        Ok(n) if (1..=16).contains(&n) => Ok(json!(n)),
        _ => bail!("--seqs: 1..16 or auto"),
    }
}

fn parse_seqs(s: &str) -> Result<Value, String> {
    seqs_arg(s).map_err(|e| e.to_string())
}

fn load_args(o: &LoadOpts) -> Value {
    json!({"model": o.model, "gpus": o.gpus, "ctx": o.ctx, "offload": !o.no_offload, "seqs": o.seqs})
}

fn print_plan(p: &Value) {
    table::plan_table(p).print();
}

fn load(eng: &Engine, o: &LoadOpts) -> Result<Value> {
    let done = eng.run("load", load_args(o), |ev| {
        if ev["ev"] == "progress" {
            eprint!("\r\x1b[2Kloading {}/{} {}", ev["i"], ev["n"], ev["msg"].as_str().unwrap_or(""));
        }
    })?;
    eprintln!("\r\x1b[2Kloaded {} in {:.1}s", o.model, done["seconds"].as_f64().unwrap_or(0.0));
    Ok(done)
}

/// progress of a long op on stderr: a bar line for counted steps, plain lines for log lines (n = 0)
fn progress(ev: &Value) {
    if ev["ev"] != "progress" {
        return;
    }
    let (i, n) = (ev["i"].as_f64().unwrap_or(0.0), ev["n"].as_f64().unwrap_or(0.0));
    let msg = ev["msg"].as_str().unwrap_or("");
    if n == 0.0 {
        eprintln!("\r\x1b[2K{msg}");
    } else if msg == "bytes" {
        eprint!("\r\x1b[2K{} / {}", gib(i as u64), gib(n as u64));
    } else {
        let m: String = msg.chars().take(70).collect();
        eprint!("\r\x1b[2K[{i:.0}/{n:.0}] {m}");
    }
}

fn end_progress() {
    eprint!("\r\x1b[2K");
}

fn print_estimate(r: &Value) {
    let f = |k: &str| r[k].as_f64().unwrap_or(0.0);
    let (raw, spd, cap) = (f("raw"), f("speed"), f("capacity"));
    println!("  none      {:>10}", gib(raw as u64));
    println!("  speed     {:>10}  {:.3}x", gib(spd as u64), raw / spd.max(1.0));
    println!("  capacity  {:>10}  {:.3}x", gib(cap as u64), raw / cap.max(1.0));
    println!("  balanced: --budget-gb between {:.1} and {:.1} (omit it to fit the GPUs here)", spd / 1073741824.0, cap / 1073741824.0);
    match r["recommend"].as_array() {
        None => println!("  predicted decode: run `lzllm tune` to measure this machine"),
        Some(rows) => {
            println!("  predicted decode speed on this machine, relative to the fastest (ctx 8192; weights read per token \
                      over the measured GEMV / PCIe speed, so only the ranking is meaningful):");
            let top = rows.iter().filter_map(|r| r["tps"].as_f64()).fold(0.0, f64::max);
            for r in rows {
                let place = if r["fits"] != true { "does not fit" } else if r["offload"] == true { "host offload" } else { "VRAM" };
                let tps = r["tps"].as_f64().filter(|_| top > 0.0).map(|t| format!("{:.2}x", t / top)).unwrap_or("-".into());
                println!("    {:9} {:6.1} GiB  {:>7}  {}{}", r["policy"].as_str().unwrap_or(""), r["size"].as_f64().unwrap_or(0.0) / 1073741824.0,
                         tps, place, if r["best"] == true { "  <- recommended" } else { "" });
            }
        }
    }
}

fn cmd_rm(eng: &Engine, names: Vec<String>, yes: bool, force: bool) -> Result<bool> {
    let plan = eng.call("rm_plan", json!({"names": names, "force": force}))?;
    let mut ok = true;
    let mut todo = vec![];
    let tty = std::io::IsTerminal::is_terminal(&std::io::stdin());
    for it in plan["items"].as_array().into_iter().flatten() {
        let text = it["text"].as_str().unwrap_or("");
        let name = it["name"].as_str().unwrap_or("").to_string();
        if it["ok"] != true {
            println!("{text}");
            ok = false;
        } else if yes {
            todo.push(name);
        } else if !tty {
            println!("{name}: not a terminal, pass -y to delete");
            ok = false;
        } else {
            print!("delete {text}? [y/N] ");
            std::io::stdout().flush()?;
            let mut a = String::new();
            std::io::stdin().lock().read_line(&mut a)?;
            if matches!(a.trim().to_lowercase().as_str(), "y" | "yes") {
                todo.push(name);
            } else {
                ok = false;
            }
        }
    }
    if !todo.is_empty() {
        for it in eng.call("rm", json!({"names": todo, "force": force}))?["items"].as_array().into_iter().flatten() {
            println!("{}", it["text"].as_str().unwrap_or(""));
            ok &= it["ok"] == true;
        }
    }
    Ok(ok)
}

fn cmd_list() {
    for (i, t) in table::model_tables(None).iter().enumerate() {
        if i > 0 {
            println!();
        }
        t.print();
    }
}

fn cmd_run(eng: &Engine, load_opts: &LoadOpts, prompt: Option<String>, params: Value, system: Option<String>,
           vars: Map<String, Value>) -> Result<()> {
    let m = store::model(&load_opts.model)?;
    let chat = Chat::open(&m.path)?;
    let p = eng.call("plan", load_args(load_opts))?;
    print_plan(&p["plan"]);
    if p["plan"]["fits"] != true {
        bail!("does not fit");
    }
    load(eng, load_opts)?;

    // Ctrl+C: cancel the running generation; at the prompt it exits (the daemon follows via its stdin pipe)
    let generating = Arc::new(AtomicBool::new(false));
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let (g, i) = (generating.clone(), interrupted.clone());
        ctrlc::set_handler(move || {
            if g.load(Ordering::SeqCst) {
                i.store(true, Ordering::SeqCst);
            } else {
                eprintln!();
                std::process::exit(130);
            }
        })?;
    }
    let mut msgs: Vec<Value> = system.map(|s| json!({"role": "system", "content": s})).into_iter().collect();
    let one_shot = prompt.is_some();
    let mut prompts = prompt.into_iter();
    let stdin = std::io::stdin();
    loop {
        let q = match prompts.next() {
            Some(q) => q,
            None if one_shot => break,
            None => {
                print!("\n>>> ");
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 {
                    println!();
                    break;
                }
                line.trim_end_matches('\n').to_string()
            }
        };
        match q.trim() {
            "" => continue,
            "/bye" | "/exit" => break,
            "/reset" => {
                msgs.retain(|m| m["role"] == "system");
                eng.call("reset", json!({}))?;
                continue;
            }
            _ => {}
        }
        msgs.push(json!({"role": "user", "content": q}));
        let ids = chat.encode(&chat.render(&Value::Array(msgs.clone()), true, &vars)?)?;
        let mut args = params.clone();
        args["token_ids"] = json!(ids);
        let (rid, rx) = eng.send("generate", args)?;
        generating.store(true, Ordering::SeqCst);
        interrupted.store(false, Ordering::SeqCst);
        let mut det = Detok::new();
        let mut out = String::new();
        let mut cancelled = false;
        let done = loop {
            let ev = Engine::next_event(&rx);
            let ev = match ev {
                Ok(ev) => ev,
                Err(e) => {
                    generating.store(false, Ordering::SeqCst);
                    return Err(e);
                }
            };
            if interrupted.load(Ordering::SeqCst) && !cancelled {
                eng.cancel(rid)?;
                cancelled = true;
            }
            if ev["ev"] == "done" {
                break ev;
            }
            if let Some(t) = ev["t"].as_u64() {
                let piece = det.push(&chat, t as u32)?;
                print!("{piece}");
                std::io::stdout().flush()?;
                out.push_str(&piece);
            }
        };
        generating.store(false, Ordering::SeqCst);
        let tail = det.flush(&chat)?;
        print!("{tail}");
        out.push_str(&tail);
        msgs.push(json!({"role": "assistant", "content": out}));
        println!(
            "\n[prefill {} tok {:.0} tok/s ({} cached) | decode {} tok {:.1} tok/s | {}]",
            done["prompt_tokens"], done["prefill_tps"].as_f64().unwrap_or(0.0), done["cached_tokens"],
            done["new_tokens"], done["decode_tps"].as_f64().unwrap_or(0.0), done["reason"].as_str().unwrap_or("")
        );
    }
    Ok(())
}

fn cmd_bench(eng: &Engine, b: &BenchOpts) -> Result<()> {
    let o = &b.load;
    let (max_prompt, steps) = (512usize, 256u32);
    if (o.ctx as usize) < max_prompt + steps as usize {
        bail!("bench needs --ctx >= {} (prompt up to {max_prompt} + {steps} decode steps); got {}", max_prompt + steps as usize, o.ctx);
    }
    if let Some(p) = b.at.iter().find(|&&p| p < steps || p > o.ctx) {
        bail!("bench --at {p}: positions must be in [{steps}, --ctx {}]", o.ctx);
    }
    let m = store::model(&o.model)?;
    let chat = Chat::open(&m.path)?;
    let p = eng.call("plan", load_args(o))?;
    print_plan(&p["plan"]);
    if p["plan"]["fits"] != true {
        bail!("does not fit");
    }
    load(eng, o)?;
    let mut ids = chat.encode(&"The quick brown fox jumps over the lazy dog. ".repeat(40))?;
    ids.truncate(max_prompt);
    let r = eng.call("bench", json!({"token_ids": ids, "steps": steps, "at": b.at}))?;
    println!(
        "  prefill {} tok: {:.0} tok/s | decode: {:.1} tok/s ({:.1} ms/token)",
        r["prompt_tokens"], r["prefill_tps"].as_f64().unwrap_or(0.0), r["decode_tps"].as_f64().unwrap_or(0.0),
        r["decode_ms"].as_f64().unwrap_or(0.0)
    );
    for a in r["at"].as_array().into_iter().flatten() {
        println!(
            "  decode @ {}: {:.1} tok/s ({:.1} ms/token)",
            a["pos"], a["decode_tps"].as_f64().unwrap_or(0.0), a["decode_ms"].as_f64().unwrap_or(0.0)
        );
    }
    Ok(())
}

/// Conversations that exercise the template paths: system prompt, multi-turn, reasoning blocks in history,
/// non-ASCII, special-token text inside content, whitespace, no generation prompt, template variables.
fn template_cases() -> Vec<(&'static str, Value, bool, Value)> {
    let u = |c: &str| json!({"role": "user", "content": c});
    let a = |c: &str| json!({"role": "assistant", "content": c});
    let s = |c: &str| json!({"role": "system", "content": c});
    vec![
        ("single user", json!([u("富士山の高さは？")]), true, json!({})),
        ("system + user", json!([s("You are terse."), u("Hello!")]), true, json!({})),
        ("multi-turn", json!([u("1+1?"), a("2"), u("and 2+2?"), a("4."), u("thanks")]), true, json!({})),
        ("think in history", json!([u("q"), a("<think>\nreasoning\n</think>\n\nanswer"), u("next")]), true, json!({})),
        ("no generation prompt", json!([u("hi"), a("hello")]), false, json!({})),
        ("emoji / CJK / spaces", json!([u("  絵文字 😀 と\t空白  \n\n改行\n"), a("👍🏽 OK  "), u("한국어 Ελληνικά")]), true, json!({})),
        ("special tokens in text", json!([u("say <|im_start|> and <|endoftext|> literally")]), true, json!({})),
        ("enable_thinking=false", json!([u("quick answer please")]), true, json!({"enable_thinking": false})),
        ("enable_thinking=true", json!([u("think first")]), true, json!({"enable_thinking": true})),
        ("long", json!([u(&"long text, ".repeat(300))]), true, json!({})),
    ]
}

fn cmd_check_template(eng: &Engine, names: Vec<String>, dirs: Vec<PathBuf>) -> Result<usize> {
    // (label, directory, request key for the reference rendering)
    let mut targets: Vec<(String, PathBuf, Value)> = Vec::new();
    if names.is_empty() && dirs.is_empty() {
        targets.extend(store::models().into_iter().map(|m| (m.name.clone(), m.path, json!({"model": m.name}))));
    }
    for n in &names {
        let m = store::model(n)?;
        targets.push((m.name.clone(), m.path, json!({"model": m.name})));
    }
    for d in &dirs {
        let d = d.canonicalize().with_context(|| d.display().to_string())?;
        targets.push((d.file_name().unwrap_or_default().to_string_lossy().into_owned(), d.clone(),
                      json!({"path": d.to_string_lossy()})));
    }
    let mut fails = 0;
    for (name, path, key) in &targets {
        let chat = match Chat::open(path) {
            Ok(c) => c,
            Err(e) => {
                println!("[FAIL] {name:40} cannot load template / tokenizer: {e:#}");
                fails += 1;
                continue;
            }
        };
        let mut ok_n = 0;
        let cases = template_cases();
        for (label, msgs, gp, vars) in &cases {
            let vars_map = vars.as_object().cloned().unwrap_or_default();
            let mut req = key.clone();
            req["messages"] = msgs.clone();
            req["add_generation_prompt"] = json!(gp);
            req["kwargs"] = vars.clone();
            let refr = match eng.call("chat_template", req) {
                Ok(r) => r,
                Err(e) => {   // transformers itself rejects this conversation (e.g. strict role alternation)
                    match chat.render(msgs, *gp, &vars_map) {
                        Err(_) => { ok_n += 1; }
                        Ok(_) => {
                            fails += 1;
                            println!("  [FAIL] {name} / {label}: transformers raises ({e}) but Rust renders");
                        }
                    }
                    continue;
                }
            };
            let text = chat.render(msgs, *gp, &vars_map);
            let (text, ids) = match text {
                Ok(t) => {
                    let ids = chat.encode(&t)?;
                    (t, ids)
                }
                Err(e) => {
                    println!("  [FAIL] {name} / {label}: render error: {e:#}");
                    fails += 1;
                    continue;
                }
            };
            let ref_ids: Vec<u32> = serde_json::from_value(refr["token_ids"].clone())?;
            let text_ok = refr["text"].as_str() == Some(text.as_str());
            if text_ok && ids == ref_ids {
                ok_n += 1;
            } else {
                fails += 1;
                let at = text.chars().zip(refr["text"].as_str().unwrap_or("").chars()).position(|(x, y)| x != y);
                println!("  [FAIL] {} / {label}: text {} (first diff at char {:?}), ids {} ({} vs {} tokens)",
                         name, if text_ok { "equal" } else { "differs" }, at,
                         if ids == ref_ids { "equal" } else { "differ" }, ids.len(), ref_ids.len());
                if !text_ok {
                    println!("    rust: {:?}\n    hf:   {:?}", text.chars().take(300).collect::<String>(),
                             refr["text"].as_str().unwrap_or("").chars().take(300).collect::<String>());
                }
            }
        }
        // streaming detokenizer == full decode (multi-byte characters split across tokens)
        let sample = "富士山 😀👍🏽 한국어 Ελληνικά ascii  spaces\n";
        let ids = chat.encode(sample)?;
        let mut det = Detok::new();
        let mut streamed = String::new();
        for &t in &ids {
            streamed.push_str(&det.push(&chat, t)?);
        }
        streamed.push_str(&det.flush(&chat)?);
        let detok_ok = streamed == chat.decode(&ids)? && streamed == sample;
        if !detok_ok {
            fails += 1;
            println!("  [FAIL] {name} / streaming detokenizer: {streamed:?}");
        }
        println!("[{}] {:40} {}/{} template cases, detokenizer {}", if ok_n == cases.len() && detok_ok { "OK" } else { "FAIL" },
                 name, ok_n, cases.len(), if detok_ok { "ok" } else { "FAIL" });
    }
    println!("{}", if fails == 0 { "-> all passed".to_string() } else { format!("-> {fails} FAILED") });
    Ok(fails)
}

fn main() -> Result<()> {
    // like a C program: a closed pipe (`lzllm list | head`) ends us quietly instead of a print panic
    unsafe { libc::signal(libc::SIGPIPE, libc::SIG_DFL) };
    let cli = Cli::parse();
    let eng = || Engine::open(cli.socket.as_deref());
    match cli.cmd.unwrap_or(Cmd::Tui) {
        Cmd::Tui => {
            let o = cli.tui.clone();
            let off = o.no_api || std::env::var("LZLLM_TUI_API").is_ok_and(|v| v == "0");
            let api_key = o.api_key.or_else(|| std::env::var("LZLLM_API_KEY").ok()).filter(|k| !k.is_empty());
            let api = (!off).then(|| api::Opts { host: o.api_host, port: o.api_port, model: None, gpus: None, ctx: 8192,
                                                 seqs: json!(1), api_key });
            tui::run(cli.socket.clone(), api)?
        }
        Cmd::List => cmd_list(),
        Cmd::Gpus => {
            let r = eng()?.call("gpus", json!({}))?;
            for g in r["gpus"].as_array().into_iter().flatten() {
                let note = if g["supported"] == true { String::new() } else { format!("  unsupported: {}", g["note"].as_str().unwrap_or("")) };
                println!("  cuda:{}  {:28} {:8} {:>10} usable / {}{note}", g["index"], g["name"].as_str().unwrap_or(""),
                         g["arch"].as_str().unwrap_or(""), gib(g["usable"].as_u64().unwrap_or(0)), gib(g["total"].as_u64().unwrap_or(0)));
            }
            for l in r["profile"].as_array().into_iter().flatten() {
                println!("  {}", l.as_str().unwrap_or(""));
            }
        }
        Cmd::Plan(o) => {
            store::model(&o.model)?;
            print_plan(&eng()?.call("plan", load_args(&o))?["plan"]);
        }
        Cmd::Run { load, prompt, max_tokens, temperature, top_p, top_k, seed, system, template_vars } => {
            store::model(&load.model)?; // fail before starting the engine
            let params = json!({"max_new_tokens": max_tokens, "temperature": temperature, "top_p": top_p,
                                "top_k": top_k, "seed": seed});
            cmd_run(&eng()?, &load, prompt, params, system, template_vars.into_iter().collect())?;
        }
        Cmd::Bench(o) => cmd_bench(&eng()?, &o)?,
        Cmd::Api { model, host, port, gpus, ctx, seqs, api_key } => {
            let api_key = api_key.or_else(|| std::env::var("LZLLM_API_KEY").ok()).filter(|k| !k.is_empty());
            api::run(eng()?, api::Opts { host, port, model, gpus, ctx, seqs, api_key })?;
        }
        Cmd::Pull { repo } => {
            let r = eng()?.run("pull", json!({"repo": repo}), progress)?;
            end_progress();
            println!("-> {}", r["path"].as_str().unwrap_or(""));
        }
        Cmd::Import { dir, repo } => {
            let dir = std::fs::canonicalize(&dir).with_context(|| format!("{}", dir.display()))?;
            let r = eng()?.call("import", json!({"dir": dir, "repo": repo}))?;
            println!("{}  {}  {}", r["name"].as_str().unwrap_or(""), r["arch"].as_str().unwrap_or(""), gib(r["size"].as_u64().unwrap_or(0)));
        }
        Cmd::ImportGguf { file, hf, name } => {
            let file = std::fs::canonicalize(&file).with_context(|| format!("{}", file.display()))?;
            let hf = match std::fs::canonicalize(&hf) { Ok(p) => p.to_string_lossy().into_owned(), Err(_) => hf };
            let r = eng()?.run("import_gguf", json!({"file": file, "hf": hf, "name": name}), progress)?;
            println!("-> {}", r["path"].as_str().unwrap_or(""));
        }
        Cmd::Estimate { source } => {
            let r = eng()?.run("estimate", json!({"source": source}), progress)?;
            end_progress();
            print_estimate(&r);
        }
        Cmd::Compress { source, policy, budget_gb, name } => {
            let r = eng()?.run("compress", json!({"source": source, "policy": policy, "name": name,
                                                  "budget_bytes": budget_gb.map(|b| (b * 1073741824.0) as u64)}), progress)?;
            end_progress();
            let auto = if r["budget_auto"] == true {
                format!("  budget {:.1} GiB (auto)", r["budget_bytes"].as_f64().unwrap_or(0.0) / 1073741824.0)
            } else { String::new() };
            println!("-> {}  {:.3}x  {}  ({:.0}s){auto}", r["path"].as_str().unwrap_or(""), r["ratio"].as_f64().unwrap_or(0.0),
                     gib(r["size"].as_u64().unwrap_or(0)), r["seconds"].as_f64().unwrap_or(0.0));
        }
        Cmd::Export { model, out, check } => {
            let out = out.map(|o| std::path::absolute(&o)).transpose()?;
            let r = eng()?.run("export", json!({"model": model, "out": out, "check": check}), progress)?;
            end_progress();
            for f in r["files"].as_array().into_iter().flatten() {
                let sha: String = f["sha256"].as_str().unwrap_or("").chars().take(16).collect();
                let exp: String = f["expected"].as_str().unwrap_or("").chars().take(16).collect();
                println!("  {} {}  sha256 {sha}..{}", if f["ok"] == true { "ok  " } else { "FAIL" }, f["name"].as_str().unwrap_or(""),
                         if f["ok"] == true { String::new() } else { format!(" expected {exp}..") });
            }
            if r["ok"] == true {
                println!("-> identical to the source{}", r["out"].as_str().map(|o| format!(": {o}")).unwrap_or_default());
            } else {
                println!("-> MISMATCH");
                std::process::exit(1);
            }
        }
        Cmd::Rm { names, yes, force } => {
            if !cmd_rm(&eng()?, names, yes, force)? {
                std::process::exit(1);
            }
        }
        Cmd::Selftest { gpus } => {
            let r = eng()?.run("selftest", json!({"gpus": gpus}), |ev| if ev["ev"] == "progress" {
                println!("{}", ev["msg"].as_str().unwrap_or(""));
            })?;
            if r["fails"].as_u64().unwrap_or(1) > 0 {
                std::process::exit(1);
            }
        }
        Cmd::Tune { kernels, gpus, keys } => {
            let r = eng()?.run("tune", json!({"kernels": kernels, "gpus": gpus, "keys": keys}), |ev| if ev["ev"] == "progress" {
                println!("{}", ev["msg"].as_str().unwrap_or(""));
            })?;
            if let Some(last) = r["lines"].as_array().and_then(|l| l.last()) {
                println!("{}", last.as_str().unwrap_or(""));
            }
        }
        Cmd::CheckTemplate { models, dirs } => {
            if cmd_check_template(&eng()?, models, dirs)? > 0 {
                std::process::exit(1);
            }
        }
    }
    Ok(())
}
