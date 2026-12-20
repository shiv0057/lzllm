//! Chat template + tokenizer of a model directory, matching transformers' `apply_chat_template`:
//! Jinja with trim_blocks / lstrip_blocks, Python string methods (minijinja-contrib pycompat),
//! `raise_exception`, `strftime_now`, a `tojson` that formats like Python's json.dumps, and the
//! special tokens of tokenizer_config.json as variables. The rendered text is encoded without adding
//! special tokens (the template already contains them).

use std::path::Path;

use anyhow::{anyhow, Context, Result};
use minijinja::value::{Kwargs, Value as JValue};
use minijinja::{Environment, Error, ErrorKind};
use serde_json::{Map, Value};
use tokenizers::Tokenizer;

pub struct Chat {
    env: Environment<'static>,
    specials: Map<String, Value>,
    pub tokenizer: Tokenizer,
    template: String,
    vocab: std::sync::OnceLock<std::sync::Arc<crate::grammar::Vocab>>,
    /// byte-level BPE (GPT-2 alphabet) rather than SentencePiece pieces (▁ for space, <0xHH> byte fallback)
    byte_level: bool,
}

fn token_str(v: &Value) -> Value {
    match v {
        Value::Object(m) => m.get("content").cloned().unwrap_or(Value::Null), // AddedToken {"content": ...}
        other => other.clone(),
    }
}

/// Python json.dumps(..., ensure_ascii=False) with its default separators (", ", ": "), or
/// (",", ": ") and newlines when indent is given — the `tojson` filter of transformers.
fn py_json(v: &Value, indent: Option<usize>, level: usize, out: &mut String) {
    let nl = |out: &mut String, l: usize| {
        if let Some(n) = indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * l));
        }
    };
    let item_sep = if indent.is_some() { "," } else { ", " };
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(f) = n.as_f64().filter(|_| n.is_f64()) {
                if f.fract() == 0.0 && f.abs() < 1e16 {
                    out.push_str(&format!("{f:.1}")); // Python repr: 1.0
                } else {
                    out.push_str(&format!("{f}"));
                }
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            out.push('"');
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    '\u{8}' => out.push_str("\\b"),
                    '\u{c}' => out.push_str("\\f"),
                    c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push('"');
        }
        Value::Array(a) => {
            if a.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                py_json(x, indent, level + 1, out);
            }
            nl(out, level);
            out.push(']');
        }
        Value::Object(m) => {
            if m.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                nl(out, level + 1);
                py_json(&Value::String(k.clone()), None, 0, out);
                out.push_str(": ");
                py_json(x, indent, level + 1, out);
            }
            nl(out, level);
            out.push('}');
        }
    }
}

fn tojson(v: JValue, kw: Kwargs) -> Result<JValue, Error> {
    let indent: Option<usize> = kw.get("indent")?;
    let _: Option<JValue> = kw.get("separators")?; // accepted; the defaults above are what templates use
    kw.assert_all_used()?;
    let j = serde_json::to_value(&v).map_err(|e| Error::new(ErrorKind::InvalidOperation, e.to_string()))?;
    let mut s = String::new();
    py_json(&j, indent, 0, &mut s);
    Ok(JValue::from_safe_string(s))
}

/// transformers' Jinja extension `{% generation %}…{% endgeneration %}` (it only records where the assistant
/// text is, for training masks; the output is unchanged) becomes a plain `{% if true %}…{% endif %}`,
/// keeping the whitespace-control markers (`{%-`, `-%}`) exactly as written.
fn transformers_tags(t: &str) -> String {
    let re = regex::Regex::new(r"\{%([-+]?)(\s*)(end)?generation(\s*)([-+]?)%\}").unwrap();
    re.replace_all(t, |c: &regex::Captures| {
        let kw = if c.get(3).is_some() { "endif" } else { "if true" };
        format!("{{%{}{}{}{}{}%}}", &c[1], &c[2], kw, &c[4], &c[5])
    })
    .into_owned()
}

impl Chat {
    pub fn open(dir: &Path) -> Result<Chat> {
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("{}: {e}", dir.join("tokenizer.json").display()))?;
        let cfg: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("tokenizer_config.json")).context("tokenizer_config.json")?,
        )?;
        let template = if dir.join("chat_template.jinja").exists() {
            std::fs::read_to_string(dir.join("chat_template.jinja"))?
        } else {
            match &cfg["chat_template"] {
                Value::String(s) => s.clone(),
                Value::Array(list) => list // [{"name": "default", "template": ...}, ...]
                    .iter()
                    .find(|t| t["name"] == "default")
                    .or(list.first())
                    .and_then(|t| t["template"].as_str())
                    .context("no default chat template")?
                    .to_string(),
                _ => anyhow::bail!("{}: no chat template", dir.display()),
            }
        };
        let mut specials = Map::new();
        for (k, v) in cfg.as_object().into_iter().flatten() {
            if k.ends_with("_token") && !k.starts_with("add_") {
                specials.insert(k.clone(), token_str(v));
            }
        }
        let mut env = Environment::new();
        // transformers renders with jinja2 ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.set_syntax(minijinja::syntax::SyntaxConfig::builder().trim_blocks(true).lstrip_blocks(true).build()?);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |msg: String| -> Result<JValue, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        });
        env.add_function("strftime_now", |fmt: String| -> Result<JValue, Error> {
            Ok(JValue::from(chrono::Local::now().format(&fmt).to_string()))
        });
        env.add_filter("tojson", tojson);
        env.add_template_owned("chat", transformers_tags(&template))?;
        let byte_level = tokenizer.get_decoder()
            .is_some_and(|d| serde_json::to_string(d).unwrap_or_default().contains("ByteLevel"));
        Ok(Chat { env, specials, tokenizer, template, vocab: Default::default(), byte_level })
    }

    /// The chat template's source contains s (the tool-call format it renders, spec/SPEC_49 §2.4).
    pub fn template_has(&self, s: &str) -> bool {
        self.template.contains(s)
    }

    /// The chat template's source (Ollama's `/api/show`, spec/SPEC_51).
    pub fn template(&self) -> &str {
        &self.template
    }

    /// Render `messages` (+ extra template variables, e.g. {"enable_thinking": false}).
    pub fn render(&self, messages: &Value, add_generation_prompt: bool, extra: &Map<String, Value>) -> Result<String> {
        let mut ctx = self.specials.clone();
        ctx.insert("messages".into(), messages.clone());
        ctx.insert("add_generation_prompt".into(), add_generation_prompt.into());
        for (k, v) in extra {
            ctx.insert(k.clone(), v.clone());
        }
        let t = self.env.get_template("chat")?;
        Ok(t.render(JValue::from(minijinja::value::Serde(&ctx)))?)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self.tokenizer.encode(text, false).map_err(|e| anyhow!("{e}"))?.get_ids().to_vec())
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, true).map_err(|e| anyhow!("{e}"))
    }

    /// One token as text, special tokens included (logprobs, spec/SPEC_47); may contain U+FFFD.
    pub fn token_text(&self, id: u32) -> String {
        self.tokenizer.decode(&[id], false).unwrap_or_default()
    }

    /// One token's bytes: `<0xHH>` byte-fallback pieces as that byte; byte-level BPE vocabularies: the spelling mapped
    /// back through GPT-2's bytes_to_unicode (else the UTF-8 of token_text); SentencePiece: the piece with ▁ as space.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.tokenizer.id_to_token(id) else { return vec![] };
        if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                return vec![b];
            }
        }
        if !self.byte_level {
            return piece.replace('\u{2581}', " ").into_bytes();     // SentencePiece: ▁ is the space
        }
        let inv = byte_alphabet();
        piece.chars().map(|c| inv.get(&c).copied()).collect::<Option<Vec<u8>>>()
            .unwrap_or_else(|| self.token_text(id).into_bytes())
    }

    /// The vocabulary as a byte trie for constrained decoding (spec/SPEC_50 §2), built once: every token's bytes,
    /// special tokens left out.
    pub fn vocab(&self) -> std::sync::Arc<crate::grammar::Vocab> {
        self.vocab.get_or_init(|| {
            let special: std::collections::HashSet<u32> = self.tokenizer.get_added_tokens_decoder().iter()
                .filter(|(_, t)| t.special).map(|(&i, _)| i).collect();
            let n = self.tokenizer.get_vocab_size(true);
            std::sync::Arc::new(crate::grammar::Vocab::new(
                (0..n as u32).filter(|i| !special.contains(i)).map(|i| (i, self.token_bytes(i))), n))
        }).clone()
    }
}

/// char -> byte of the byte-level BPE alphabet (GPT-2 bytes_to_unicode: printable bytes stand for themselves,
/// the others are U+0100 + n in order).
fn byte_alphabet() -> &'static std::collections::HashMap<char, u8> {
    static M: std::sync::OnceLock<std::collections::HashMap<char, u8>> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let mut m = std::collections::HashMap::new();
        let mut n = 0u32;
        for b in 0..=255u8 {
            let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
            let c = if printable { char::from(b) } else { n += 1; char::from_u32(255 + n).unwrap() };
            m.insert(c, b);
        }
        m
    })
}

/// Streaming detokenizer: re-decodes only a short window (prefix_offset..) per token and holds back text
/// that ends in an incomplete UTF-8 sequence (U+FFFD), so multi-token characters come out whole.
pub struct Detok {
    ids: Vec<u32>,
    prefix: usize,
    read: usize,
}

impl Detok {
    pub fn new() -> Detok {
        Detok { ids: Vec::new(), prefix: 0, read: 0 }
    }

    pub fn push(&mut self, chat: &Chat, t: u32) -> Result<String> {
        self.ids.push(t);
        let before = chat.decode(&self.ids[self.prefix..self.read])?;
        let now = chat.decode(&self.ids[self.prefix..])?;
        if now.len() > before.len() && !now.ends_with('\u{FFFD}') && now.is_char_boundary(before.len())
            && now.starts_with(&before)
        {
            self.prefix = self.read;
            self.read = self.ids.len();
            return Ok(now[before.len()..].to_string());
        }
        Ok(String::new())
    }

    /// Text still held back at the end of generation (e.g. a trailing incomplete character).
    pub fn flush(&mut self, chat: &Chat) -> Result<String> {
        let before = chat.decode(&self.ids[self.prefix..self.read])?;
        let now = chat.decode(&self.ids[self.prefix..])?;
        self.prefix = self.ids.len();
        self.read = self.ids.len();
        Ok(now.strip_prefix(before.as_str()).unwrap_or("").to_string())
    }
}
