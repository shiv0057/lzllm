//! Tool calls in model output (spec/SPEC_49_api_tools_n.md §2.2): the Hermes (`<tool_call>{json}</tool_call>`),
//! GLM (`<tool_call>name<arg_key>..`), Mistral (`[TOOL_CALLS]`), gpt-oss harmony (`to=functions.NAME .. <|message|>`)
//! and Llama 3.x (the whole output a `{"name", "parameters"}` object) forms, read from the generated text with
//! special tokens kept (raw). Malformed calls are not repaired: the output stays content.

use serde_json::{json, Map, Value};

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub name: String,
    /// the arguments as a JSON text (OpenAI's `function.arguments`)
    pub args: String,
}

/// Raw-text markers where a tool call starts (stream hold-back, §2.3).
pub const MARKERS: [&str; 3] = ["<tool_call>", "[TOOL_CALLS]", "to=functions."];

/// The first JSON value at the start of s (trailing text ignored).
fn first_json(s: &str) -> Option<Value> {
    serde_json::Deserializer::from_str(s.trim_start()).into_iter::<Value>().next()?.ok()
}

fn args_text(v: Option<&Value>) -> Option<String> {
    match v {
        None | Some(Value::Null) => Some("{}".into()),
        Some(Value::String(s)) => first_json(s).map(|v| v.to_string()), // already a JSON text: must parse
        Some(v @ Value::Object(_)) => Some(v.to_string()),
        Some(_) => None,
    }
}

/// {"name": .., "arguments" | "parameters": ..} -> Call
fn object_call(v: &Value) -> Option<Call> {
    let name = v.get("name")?.as_str()?.to_string();
    if name.is_empty() {
        return None;
    }
    let args = args_text(v.get("arguments").or_else(|| v.get("parameters")))?;
    Some(Call { name, args })
}

fn glm_call(body: &str) -> Option<Call> {
    let i = body.find("<arg_key>")?;
    let name = body[..i].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let re = regex::Regex::new(r"(?s)<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>").unwrap();
    let mut m = Map::new();
    for c in re.captures_iter(&body[i..]) {
        let v = c[2].trim();
        m.insert(c[1].trim().to_string(), serde_json::from_str(v).unwrap_or_else(|_| Value::String(v.to_string())));
    }
    Some(Call { name, args: Value::Object(m).to_string() })
}

fn hermes(raw: &str) -> Option<(usize, Vec<Call>)> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let start = raw.find(OPEN)?;
    let (mut calls, mut rest) = (vec![], &raw[start..]);
    while let Some(i) = rest.find(OPEN) {
        let b = i + OPEN.len();
        let e = rest[b..].find(CLOSE).map_or(rest.len(), |e| b + e);
        let body = rest[b..e].trim();
        calls.push(if body.contains("<arg_key>") { glm_call(body)? } else { object_call(&first_json(body)?)? });
        rest = &rest[(e + CLOSE.len()).min(rest.len())..];
    }
    Some((start, calls))
}

fn mistral(raw: &str) -> Option<(usize, Vec<Call>)> {
    const M: &str = "[TOOL_CALLS]";
    let start = raw.find(M)?;
    let after = raw[start + M.len()..].trim_start();
    let calls = if after.starts_with('[') {
        first_json(after)?.as_array()?.iter().map(object_call).collect::<Option<Vec<_>>>()?
    } else {
        // v11+: [TOOL_CALLS]name[ARGS]{json} (repeated)
        raw[start..].split(M).skip(1).map(|seg| {
            let (name, args) = seg.split_once("[ARGS]")?;
            let name = name.trim();
            (!name.is_empty()).then_some(())?;
            Some(Call { name: name.to_string(), args: first_json(args)?.to_string() })
        }).collect::<Option<Vec<_>>>()?
    };
    (!calls.is_empty()).then_some((start, calls))
}

fn harmony(raw: &str) -> Option<(usize, Vec<Call>)> {
    const M: &str = "to=functions.";
    raw.find(M)?;
    let calls = raw.split(M).skip(1).map(|seg| {
        let name: String = seg.chars().take_while(|c| c.is_alphanumeric() || "_-.".contains(*c)).collect();
        let body = &seg[seg.find("<|message|>")? + "<|message|>".len()..];
        let end = ["<|call|>", "<|end|>"].iter().filter_map(|t| body.find(t)).min().unwrap_or(body.len());
        (!name.is_empty()).then_some(())?;
        Some(Call { name, args: first_json(&body[..end])?.to_string() })
    }).collect::<Option<Vec<_>>>()?;
    Some((0, calls)) // analysis / commentary text is not the answer: no content
}

fn json_whole(raw: &str) -> Option<Vec<Call>> {
    let s = raw.trim_start();
    let s = s.strip_prefix("<|python_tag|>").unwrap_or(s).trim();
    if !s.starts_with('{') {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(s) {
        return object_call(&v).map(|c| vec![c]);
    }
    s.split(';').map(|p| object_call(&serde_json::from_str(p.trim()).ok()?)).collect()
}

/// Raw text without special tokens (`<|...|>`), trimmed; None when empty.
fn clean(s: &str) -> Option<String> {
    let re = regex::Regex::new(r"<\|[^|>]*\|>").unwrap();
    let t = re.replace_all(s, "").trim().to_string();
    (!t.is_empty()).then_some(t)
}

/// The tool calls in raw output and the content before the first one; None when there is none (or it is
/// malformed: the caller keeps the whole output as content).
pub fn parse(raw: &str) -> Option<(Option<String>, Vec<Call>)> {
    if let Some((at, calls)) = hermes(raw).or_else(|| mistral(raw)).or_else(|| harmony(raw)) {
        return Some((clean(&raw[..at]), calls));
    }
    json_whole(raw).map(|c| (None, c))
}

/// Where streamed content must stop (a raw byte offset): at a marker, at the start of a marker that may be
/// forming at the end, or at 0 while the output is only whitespace or starts like a JSON call. None: nothing held.
pub fn hold_from(raw: &str) -> Option<usize> {
    if let Some(i) = MARKERS.iter().filter_map(|m| raw.find(m)).min() {
        return Some(i);
    }
    let s = raw.trim_start();
    let s = s.strip_prefix("<|python_tag|>").unwrap_or(s).trim_start();
    if s.is_empty() || s.starts_with('{') {
        return Some(0);
    }
    for m in MARKERS {
        for k in (1..m.len()).rev() {
            if raw.ends_with(&m[..k]) {
                return Some(raw.len() - k);
            }
        }
    }
    None
}

/// A tool call id: 9 alphanumeric characters (Mistral's templates require exactly that).
pub fn new_id() -> String {
    const A: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut x = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0) as u64;
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    x ^= N.fetch_add(0x9E37_79B9_7F4A_7C15, std::sync::atomic::Ordering::Relaxed);
    (0..9).map(|_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        A[(x % A.len() as u64) as usize] as char
    }).collect()
}

/// OpenAI's `tool_calls` entries.
pub fn to_json(calls: &[Call]) -> Vec<Value> {
    calls.iter().map(|c| json!({"id": new_id(), "type": "function", "function": {"name": c.name, "arguments": c.args}})).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(name: &str, args: &str) -> Call {
        Call { name: name.into(), args: args.into() }
    }

    #[test]
    fn hermes_one_and_two() {
        let (content, calls) = parse("Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}\n</tool_call>").unwrap();
        assert_eq!(content.as_deref(), Some("Let me check."));
        assert_eq!(calls, vec![c("get_weather", r#"{"city":"Tokyo"}"#)]);
        let (content, calls) = parse("<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>\n<tool_call>{\"name\": \"b\", \"arguments\": \"{\\\"x\\\": 1}\"}</tool_call>").unwrap();
        assert_eq!(content, None);
        assert_eq!(calls, vec![c("a", "{}"), c("b", r#"{"x":1}"#)]);
        // unterminated (EOS right after the JSON) still parses
        assert_eq!(parse("<tool_call>\n{\"name\": \"a\", \"arguments\": {\"k\": [1, 2]}}").unwrap().1, vec![c("a", r#"{"k":[1,2]}"#)]);
    }

    #[test]
    fn glm_args() {
        let (_, calls) = parse("<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>").unwrap();
        assert_eq!(calls, vec![c("get_weather", r#"{"city":"Tokyo","days":3}"#)]);
    }

    #[test]
    fn mistral_forms() {
        let (_, calls) = parse("[TOOL_CALLS] [{\"name\": \"f\", \"arguments\": {\"a\": 1}}, {\"name\": \"g\", \"arguments\": {}}]").unwrap();
        assert_eq!(calls, vec![c("f", r#"{"a":1}"#), c("g", "{}")]);
        let (_, calls) = parse("[TOOL_CALLS]f[ARGS]{\"a\": 1}").unwrap();
        assert_eq!(calls, vec![c("f", r#"{"a":1}"#)]);
    }

    #[test]
    fn harmony_call() {
        let raw = "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Tokyo\"}<|call|>";
        let (content, calls) = parse(raw).unwrap();
        assert_eq!(content, None);
        assert_eq!(calls, vec![c("get_weather", r#"{"city":"Tokyo"}"#)]);
    }

    #[test]
    fn llama_json() {
        assert_eq!(parse("<|python_tag|>{\"name\": \"f\", \"parameters\": {\"q\": \"x\"}}").unwrap().1, vec![c("f", r#"{"q":"x"}"#)]);
        assert_eq!(parse("{\"name\": \"f\", \"parameters\": {}}; {\"name\": \"g\", \"parameters\": {}}").unwrap().1,
                   vec![c("f", "{}"), c("g", "{}")]);
        assert!(parse("{\"answer\": 42}").is_none());
    }

    #[test]
    fn malformed_and_plain() {
        assert!(parse("Hello there.").is_none());
        assert!(parse("<tool_call>{\"name\": \"f\", \"arguments\": {broken}</tool_call>").is_none());
        assert!(parse("<tool_call>{\"arguments\": {}}</tool_call>").is_none());
    }

    #[test]
    fn hold() {
        assert_eq!(hold_from("Sure, "), None);
        assert_eq!(hold_from("Sure <tool"), Some(5));
        assert_eq!(hold_from("Sure <tool_call>{"), Some(5));
        assert_eq!(hold_from("  "), Some(0));
        assert_eq!(hold_from(" {\"na"), Some(0));
        assert_eq!(hold_from("x [TOOL_"), Some(2));
        assert_eq!(hold_from("ok to=func"), Some(3));
    }

    #[test]
    fn ids() {
        let (a, b) = (new_id(), new_id());
        assert!(a.len() == 9 && a.chars().all(|c| c.is_ascii_alphanumeric()) && a != b);
    }
}
