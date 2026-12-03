//! lzllm (Rust front end, spec/SPEC_rust_frontend.md stage 2). The GPU work runs in the Python engine daemon
//! (lzllm/serve.py), started as a child process unless a shared `lzllm serve` is listening.

mod chat;
mod engine;
mod gpustat;
mod store;
mod table;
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
    #[arg(long)]
    no_offload: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// terminal UI (the default)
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
    Bench(LoadOpts),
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

fn load_args(o: &LoadOpts) -> Value {
    json!({"model": o.model, "gpus": o.gpus, "ctx": o.ctx, "offload": !o.no_offload})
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

fn cmd_bench(eng: &Engine, o: &LoadOpts) -> Result<()> {
    let (max_prompt, steps) = (512usize, 256u32);
    if (o.ctx as usize) < max_prompt + steps as usize {
        bail!("bench needs --ctx >= {} (prompt up to {max_prompt} + {steps} decode steps); got {}", max_prompt + steps as usize, o.ctx);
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
    let r = eng.call("bench", json!({"token_ids": ids, "steps": steps}))?;
    println!(
        "  prefill {} tok: {:.0} tok/s | decode: {:.1} tok/s ({:.1} ms/token)",
        r["prompt_tokens"], r["prefill_tps"].as_f64().unwrap_or(0.0), r["decode_tps"].as_f64().unwrap_or(0.0),
        r["decode_ms"].as_f64().unwrap_or(0.0)
    );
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
        Cmd::Tui => tui::run(cli.socket.clone())?,
        Cmd::List => cmd_list(),
        Cmd::Gpus => {
            for g in eng()?.call("gpus", json!({}))?["gpus"].as_array().into_iter().flatten() {
                let note = if g["supported"] == true { String::new() } else { format!("  unsupported: {}", g["note"].as_str().unwrap_or("")) };
                println!("  cuda:{}  {:28} {:8} {:>10} usable / {}{note}", g["index"], g["name"].as_str().unwrap_or(""),
                         g["arch"].as_str().unwrap_or(""), gib(g["usable"].as_u64().unwrap_or(0)), gib(g["total"].as_u64().unwrap_or(0)));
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
        Cmd::CheckTemplate { models, dirs } => {
            if cmd_check_template(&eng()?, models, dirs)? > 0 {
                std::process::exit(1);
            }
        }
    }
    Ok(())
}
