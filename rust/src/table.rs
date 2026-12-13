//! Tables for `list` / `plan` and the TUI's /list, /gpus, /plan (same layout as lzllm/listing.py).
//! Column widths come from the cell text (display width), numbers are right-aligned. Each cell may carry a
//! colour that the TUI uses; the CLI prints the text only.

use serde_json::Value;
use unicode_width::UnicodeWidthStr;

use crate::store::{self, gib};

#[derive(Clone, Copy, PartialEq)]
pub enum Tone {
    Plain,
    Dim,
    Good,
    Warn,
    Bad,
}

pub struct Table {
    pub title: String,
    pub headers: Vec<&'static str>,
    pub right: Vec<usize>,
    pub rows: Vec<Vec<(String, Tone)>>,
    pub empty: &'static str,
    pub footer: Vec<(String, Tone)>,
    pub count: bool,
}

/// One rendered line: segments of (text, tone); the header row is all Dim.
pub type Seg = Vec<(String, Tone)>;

impl Table {
    pub fn new(title: &str, headers: Vec<&'static str>, right: Vec<usize>) -> Self {
        Table { title: title.into(), headers, right, rows: vec![], empty: "(none)", footer: vec![], count: true }
    }

    /// (title, lines). Lines are indented by two spaces.
    pub fn render(&self) -> (String, Vec<Seg>) {
        let title = if !self.headers.is_empty() && self.count { format!("{} ({})", self.title, self.rows.len()) } else { self.title.clone() };
        let mut out: Vec<Seg> = vec![];
        let n = self.headers.len();
        if n > 0 && self.rows.is_empty() {
            out.push(vec![("  ".into(), Tone::Plain), (self.empty.into(), Tone::Dim)]);
        } else if n > 0 {
            let w: Vec<usize> = (0..n)
                .map(|i| self.rows.iter().map(|r| r[i].0.width()).chain([self.headers[i].width()]).max().unwrap_or(0))
                .collect();
            let line = |cells: Vec<(String, Tone)>| -> Seg {
                let mut seg: Seg = vec![("  ".into(), Tone::Plain)];
                for (i, (t, tone)) in cells.into_iter().enumerate() {
                    let pad = " ".repeat(w[i] - t.width());
                    if i > 0 {
                        seg.push(("  ".into(), Tone::Plain));
                    }
                    if self.right.contains(&i) {
                        seg.push((pad, Tone::Plain));
                        seg.push((t, tone));
                    } else {
                        seg.push((t, tone));
                        if i + 1 < n {
                            seg.push((pad, Tone::Plain));
                        }
                    }
                }
                seg
            };
            out.push(line(self.headers.iter().map(|h| (h.to_string(), Tone::Dim)).collect()));
            for r in &self.rows {
                out.push(line(r.clone()));
            }
        }
        for f in &self.footer {
            out.push(vec![("  ".into(), Tone::Plain), f.clone()]);
        }
        (title, out)
    }

    pub fn print(&self) {
        let (title, lines) = self.render();
        println!("{title}");
        for l in lines {
            println!("{}", l.into_iter().map(|(t, _)| t).collect::<String>().trim_end());
        }
    }
}

fn short(p: &std::path::Path) -> String {
    let s = p.display().to_string();
    match std::env::var("HOME") {
        Ok(h) if !h.is_empty() && (s == h || s.starts_with(&format!("{h}/"))) => format!("~{}", &s[h.len()..]),
        _ => s,
    }
}

fn p(s: impl Into<String>) -> (String, Tone) {
    (s.into(), Tone::Plain)
}

/// Sources, compressed models and the disk line (`list`, /list).
pub fn model_tables(loaded: Option<&str>) -> Vec<Table> {
    let (srcs, models) = (store::sources(), store::models());
    let verified = |m: &store::Model| m.manifest.get("source_verified").is_some_and(|v| !v.is_null());
    let mut ts = Table::new("Sources", vec!["NAME", "ARCH", "SIZE", "RESTORABLE FROM", "PATH"], vec![2]);
    ts.empty = "(none: pull or import a model)";
    for s in &srcs {
        let r: Vec<&str> = models.iter().filter(|m| m.manifest["source"] == s.name.as_str() && verified(m)).map(|m| m.name.as_str()).collect();
        ts.rows.push(vec![p(&s.name), p(&s.arch), p(gib(s.size)),
                          if r.is_empty() { ("-".into(), Tone::Dim) } else { (r.join(", "), Tone::Good) },
                          (short(&s.path), Tone::Dim)]);
    }
    let mark = loaded.is_some();
    let mut hd = vec!["NAME", "POLICY", "SIZE", "RATIO", "EXPORT", "ZN4", "EH", "RAW"];
    let mut right = vec![2, 3, 5, 6, 7];
    if mark {
        hd.insert(0, "");
        right = right.into_iter().map(|i| i + 1).collect();
    }
    let mut tc = Table::new("Compressed models", hd, right);
    tc.empty = "(none: compress <source>)";
    for m in &models {
        let c = &m.manifest["stats"]["count"];
        let restorable = m.manifest.get("source_files").is_some() && m.manifest.get("source_map").is_some();
        let ex = if verified(m) { ("verified".into(), Tone::Good) } else if restorable { p("restorable") } else { ("-".into(), Tone::Dim) };
        let n = |k: &str| p(c[k].as_u64().unwrap_or(0).to_string());
        let mut row = vec![p(&m.name), p(m.policy()), p(gib(m.size())), p(format!("{:.3}x", m.ratio())), ex, n("zn4"), n("eh"), n("raw")];
        if mark {
            row.insert(0, if Some(m.name.as_str()) == loaded { ("*".into(), Tone::Good) } else { p("") });
        }
        tc.rows.push(row);
    }
    if mark {
        tc.footer.push(("* = loaded".into(), Tone::Dim));
    }
    let mut td = Table::new("Disk", vec![], vec![]);
    if let Some((free, total)) = disk(&store::home()) {
        let pct = (total - free) as f64 / total as f64 * 100.0;
        td.footer.push((format!("{:.0} GiB free of {:.0} GiB ({pct:.0}% used)  {}", free as f64 / (1u64 << 30) as f64,
                                total as f64 / (1u64 << 30) as f64, short(&store::home())),
                        if pct >= 90.0 { Tone::Bad } else if pct >= 80.0 { Tone::Warn } else { Tone::Plain }));
    }
    vec![ts, tc, td]
}

fn disk(path: &std::path::Path) -> Option<(u64, u64)> {
    let dir = if path.exists() { path.to_path_buf() } else { std::path::PathBuf::from(std::env::var_os("HOME")?) };
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return None;
    }
    Some((s.f_bavail as u64 * s.f_frsize as u64, s.f_blocks as u64 * s.f_frsize as u64))
}

/// The daemon's plan reply ({"rows", "ctx", "weights_bytes", "kv_bytes", "message", "fits"}).
pub fn plan_table(pl: &Value) -> Table {
    let mut t = Table::new("Placement", vec!["DEVICE", "CONTENTS", "MEMORY"], vec![2]);
    t.count = false;
    for r in pl["rows"].as_array().into_iter().flatten() {
        t.rows.push((0..3).map(|i| p(r[i].as_str().unwrap_or(""))).collect());
    }
    let seqs = pl["seqs"].as_u64().unwrap_or(1);
    let slots = if seqs > 1 { format!(" ({seqs} slots)") } else { String::new() };
    t.footer.push(p(format!("ctx {}   weights {}   KV {}{slots}", pl["ctx"], gib(pl["weights_bytes"].as_u64().unwrap_or(0)),
                            gib(pl["kv_bytes"].as_u64().unwrap_or(0)))));
    t.footer.push((format!("-> {}", pl["message"].as_str().unwrap_or("")), if pl["fits"] == true { Tone::Good } else { Tone::Bad }));
    t
}

/// The daemon's gpus reply ({"gpus": [{index, name, arch, usable, total, supported, note}]}).
pub fn gpu_table(g: &Value) -> Table {
    let mut t = Table::new("GPUs", vec!["DEVICE", "NAME", "ARCH", "USABLE", "TOTAL", "NOTE"], vec![3, 4]);
    t.empty = "(none: PyTorch sees no ROCm / CUDA device)";
    for x in g["gpus"].as_array().into_iter().flatten() {
        let s = |k: &str| x[k].as_str().unwrap_or("").to_string();
        t.rows.push(vec![p(format!("cuda:{}", x["index"])), p(s("name")), p(s("arch")), p(gib(x["usable"].as_u64().unwrap_or(0))),
                         p(gib(x["total"].as_u64().unwrap_or(0))),
                         if x["supported"] == true { ("ok".into(), Tone::Good) } else { (format!("unsupported: {}", s("note")), Tone::Bad) }]);
    }
    t
}
