//! Read-only view of $LZLLM_HOME (same layout as lzllm/store.py):
//!   hf/<org>--<name>/   downloaded sources        sources.json   extra registered source dirs
//!   models/<name>/      compressed models (manifest.json, config.json, tokenizer files, weights-*.safetensors)

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::Value;

pub fn home() -> PathBuf {
    std::env::var_os("LZLLM_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".lzllm"))
}

pub struct Source {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    pub arch: String,
}

pub struct Model {
    pub name: String,
    pub path: PathBuf,
    pub manifest: Value,
}

impl Model {
    pub fn size(&self) -> u64 {
        files_size(&self.path, |n| n.starts_with("weights-") && n.ends_with(".safetensors"))
    }
    pub fn policy(&self) -> &str {
        self.manifest["policy"].as_str().unwrap_or("?")
    }
    pub fn ratio(&self) -> f64 {
        self.manifest["stats"]["ratio"].as_f64().unwrap_or(0.0)
    }
}

fn files_size(dir: &Path, pick: impl Fn(&str) -> bool) -> u64 {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(&pick))
        .filter_map(|e| e.metadata().ok())
        .map(|m| m.len())
        .sum()
}

fn read_json(p: &Path) -> Result<Value> {
    let s = fs::read_to_string(p).with_context(|| format!("reading {}", p.display()))?;
    serde_json::from_str(&s).with_context(|| format!("parsing {}", p.display()))
}

fn scan_source(p: &Path) -> Option<Source> {
    let cfg = read_json(&p.join("config.json")).ok()?;
    let size = files_size(p, |n| n.ends_with(".safetensors"));
    if size == 0 {
        return None;
    }
    let arch = cfg["architectures"][0]
        .as_str()
        .or(cfg["model_type"].as_str())
        .unwrap_or("?")
        .to_string();
    Some(Source { name: p.file_name()?.to_string_lossy().into_owned(), path: p.to_path_buf(), size, arch })
}

pub fn sources() -> Vec<Source> {
    let h = home();
    let mut paths: Vec<PathBuf> = fs::read_dir(h.join("hf"))
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    if let Ok(Value::Array(reg)) = read_json(&h.join("sources.json")) {
        paths.extend(reg.iter().filter_map(|v| v.as_str()).map(PathBuf::from));
    }
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<Source> = paths
        .into_iter()
        .filter(|p| seen.insert(p.canonicalize().unwrap_or(p.clone())))
        .filter_map(|p| scan_source(&p))
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn models() -> Vec<Model> {
    let mut out: Vec<Model> = fs::read_dir(home().join("models"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            let manifest = read_json(&p.join("manifest.json")).ok()?;
            Some(Model { name: e.file_name().to_string_lossy().into_owned(), path: p, manifest })
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn model(name: &str) -> Result<Model> {
    let p = Path::new(name);
    if p.join("manifest.json").exists() {
        return Ok(Model {
            name: p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            path: p.to_path_buf(),
            manifest: read_json(&p.join("manifest.json"))?,
        });
    }
    models()
        .into_iter()
        .find(|m| m.name == name)
        .with_context(|| format!("compressed model not found: {name} (lzllm list)"))
}

pub fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / (1u64 << 30) as f64)
}
