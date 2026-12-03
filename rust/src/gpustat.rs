//! Live GPU load for the TUI's bottom rows (same sources and layout as lzllm/gpustat.py): core utilisation
//! and VRAM in use per device, device-wide. A torch device is matched to its card by PCI address (the daemon's
//! `gpus` reply carries it).
//!
//!   AMD     /sys/bus/pci/devices/<pci>/gpu_busy_percent, mem_info_vram_used, mem_info_vram_total
//!   NVIDIA  one `nvidia-smi --query-gpu=...` call for all cards

use std::collections::HashMap;
use std::path::Path;

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;
use serde_json::Value;

#[derive(Clone)]
pub struct Dev {
    pub index: u64,
    pub name: String,
    pub pci: String,
    pub total: u64,
}

#[derive(Clone)]
pub struct Load {
    pub index: u64,
    pub name: String,
    pub util: Option<u64>,
    pub used: Option<u64>,
    pub total: Option<u64>,
}

pub const MAX_ROWS: usize = 4;

pub fn devs(g: &Value) -> Vec<Dev> {
    g["gpus"].as_array().into_iter().flatten()
        .map(|x| Dev { index: x["index"].as_u64().unwrap_or(0), name: x["name"].as_str().unwrap_or("").into(),
                       pci: x["pci"].as_str().unwrap_or("").into(), total: x["total"].as_u64().unwrap_or(0) })
        .collect()
}

fn read(p: &Path) -> Option<u64> {
    std::fs::read_to_string(p).ok()?.trim().parse().ok()
}

type Triple = (Option<u64>, Option<u64>, Option<u64>);

fn nvidia() -> HashMap<String, Triple> {
    let mut m = HashMap::new();
    let Ok(o) = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=pci.bus_id,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"])
        .output()
    else {
        return m;
    };
    for ln in String::from_utf8_lossy(&o.stdout).lines() {
        let f: Vec<&str> = ln.split(',').map(str::trim).collect();
        if f.len() != 4 {
            continue;
        }
        let id = f[0].to_lowercase();
        let key = id[id.len().saturating_sub(12)..].to_string();
        let n = |s: &str| s.parse::<u64>().ok();
        m.insert(key, (n(f[1]), n(f[2]).map(|x| x << 20), n(f[3]).map(|x| x << 20)));
    }
    m
}

pub fn sample(devs: &[Dev]) -> Vec<Load> {
    let mut nv: Option<HashMap<String, Triple>> = None;
    devs.iter()
        .map(|d| {
            let dir = Path::new("/sys/bus/pci/devices").join(&d.pci);
            let (util, used, total) = if !d.pci.is_empty() && dir.join("gpu_busy_percent").exists() {
                (read(&dir.join("gpu_busy_percent")), read(&dir.join("mem_info_vram_used")), read(&dir.join("mem_info_vram_total")))
            } else {
                let nv = nv.get_or_insert_with(nvidia);
                let key = &d.pci[d.pci.len().saturating_sub(12)..];
                nv.get(key).copied().unwrap_or((None, None, None))
            };
            Load { index: d.index, name: d.name.clone(), util, used, total: total.filter(|&t| t > 0).or(Some(d.total)) }
        })
        .collect()
}

fn short_name(n: &str) -> &str {
    for p in ["AMD Radeon ", "AMD Instinct ", "NVIDIA GeForce ", "NVIDIA "] {
        if let Some(s) = n.strip_prefix(p) {
            return s;
        }
    }
    n
}

fn bar(frac: Option<f64>, width: usize) -> String {
    let Some(f) = frac else { return format!("▕{}▏", " ".repeat(width)) };
    let n = (f.clamp(0.0, 1.0) * (width * 8) as f64).round() as usize;
    let (full, part) = (n / 8, n % 8);
    let mut s = "█".repeat(full);
    if part > 0 {
        s.push([' ', '▏', '▎', '▍', '▌', '▋', '▊', '▉'][part]);
    }
    let len = s.chars().count();
    format!("▕{s}{}▏", " ".repeat(width.saturating_sub(len)))
}

fn level(frac: Option<f64>) -> Style {
    match frac {
        None => Style::new().fg(Color::DarkGray),
        Some(f) if f >= 0.9 => Style::new().fg(Color::Red),
        Some(f) if f >= 0.7 => Style::new().fg(Color::Yellow),
        Some(_) => Style::new().fg(Color::Green),
    }
}

/// Rows for the status area (without the "gpu" label): one per GPU up to MAX_ROWS, else packed.
/// GPUs the loaded model uses are marked with '*'.
pub fn rows(loads: &[Load], used: &[u64]) -> Vec<Vec<Span<'static>>> {
    let dim = |s: String| Span::styled(s, Style::new().fg(Color::DarkGray));
    let fr = |x: &Load| (x.util.map(|u| u as f64 / 100.0), x.used.zip(x.total).filter(|t| t.1 > 0).map(|(u, t)| u as f64 / t as f64));
    if loads.len() <= MAX_ROWS {
        let w = loads.iter().map(|x| short_name(&x.name).chars().count()).max().unwrap_or(0);
        return loads
            .iter()
            .map(|x| {
                let (uf, mf) = fr(x);
                let on = used.contains(&x.index);
                let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                vec![
                    Span::styled(format!("cuda:{}", x.index), if on { Style::new().add_modifier(Modifier::BOLD) } else { Style::new() }),
                    Span::styled(if on { "* " } else { "  " }, Style::new().fg(Color::Cyan)),
                    dim(format!("{:<w$}  ", short_name(&x.name))),
                    dim("core ".into()),
                    Span::styled(bar(uf, 10), level(uf)),
                    Span::raw(format!("{:>5}   ", x.util.map(|u| format!("{u}%")).unwrap_or("n/a".into()))),
                    dim("vram ".into()),
                    Span::styled(bar(mf, 10), level(mf)),
                    Span::raw(match x.used {
                        Some(u) => format!("{:6.1}/{:.1} GiB {:3.0}%", gib(u), gib(x.total.unwrap_or(0)), mf.unwrap_or(0.0) * 100.0),
                        None => "  n/a".into(),
                    }),
                ]
            })
            .collect();
    }
    let per = loads.len().div_ceil(MAX_ROWS);
    loads
        .chunks(per)
        .map(|c| {
            c.iter()
                .flat_map(|x| {
                    let (uf, mf) = fr(x);
                    let pct = |f: Option<f64>| f.map(|f| format!("{:.0}%", f * 100.0)).unwrap_or("n/a".into());
                    [
                        Span::styled(format!("cuda:{}{}", x.index, if used.contains(&x.index) { "*" } else { " " }),
                                     Style::new().add_modifier(Modifier::BOLD)),
                        dim(" core ".into()),
                        Span::styled(format!("{:>4}", pct(uf)), level(uf)),
                        dim("  vram ".into()),
                        Span::styled(format!("{:>4}", pct(mf)), level(mf)),
                        Span::raw(format!(" {:>4}    ", x.used.map(|u| format!("{}G", u >> 30)).unwrap_or_default())),
                    ]
                })
                .collect()
        })
        .collect()
}
