//! JSON / JSON-schema grammar for constrained decoding (spec/SPEC_50_structured_output.md): a schema compiles to a
//! node arena plus tries (object keys, enum / const literals); a fixed-size parser state advances byte by byte;
//! `Constrainer::mask` walks the vocabulary trie from a state and returns the tokens that keep the output valid.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use serde_json::Value;

const DEPTH: usize = 20;
const WS_MAX: u8 = 32;
const NUM_MAX: u8 = 24;
const REF_DEPTH: usize = 32;

#[derive(Default)]
pub struct Trie {
    kids: Vec<Vec<(u8, u32)>>,
    term: Vec<Option<u16>>,
    mask: Vec<u64>,
}

impl Trie {
    fn new() -> Trie {
        Trie { kids: vec![vec![]], term: vec![None], mask: vec![0] }
    }
    fn insert(&mut self, bytes: &[u8], id: u16) {
        let mut n = 0usize;
        self.mask[0] |= bit(id);
        for &b in bytes {
            n = match self.kids[n].iter().find(|k| k.0 == b) {
                Some(&(_, c)) => c as usize,
                None => {
                    let c = self.kids.len();
                    self.kids.push(vec![]);
                    self.term.push(None);
                    self.mask.push(0);
                    self.kids[n].push((b, c as u32));
                    c
                }
            };
            self.mask[n] |= bit(id);
        }
        self.term[n] = Some(id);
    }
    fn child(&self, n: u32, b: u8) -> Option<u32> {
        self.kids[n as usize].iter().find(|k| k.0 == b).map(|k| k.1)
    }
}

fn bit(i: u16) -> u64 {
    if i < 64 { 1u64 << i } else { 0 }
}

enum Node {
    Any,
    /// keys: trie of `key"` (JSON-escaped, after the opening quote) -> property index; None: any key
    Obj { keys: Option<u32>, props: Vec<NodeIdx>, req_after: Vec<u16>, extra: NodeIdx },
    Arr { items: NodeIdx },
    Str,
    Num { int: bool },
    Bool,
    Null,
    Lit { trie: u32 },
    /// alternative by first byte class: { [ " number t/f n
    Union { by: [Option<NodeIdx>; 6] },
    Pending,
}

type NodeIdx = u32;

pub struct Grammar {
    nodes: Vec<Node>,
    tries: Vec<Trie>,
    root: NodeIdx,
    any_obj: NodeIdx,
    any_arr: NodeIdx,
}

const ANY: NodeIdx = 0;

fn class(b: u8) -> Option<usize> {
    Some(match b {
        b'{' => 0,
        b'[' => 1,
        b'"' => 2,
        b'-' | b'0'..=b'9' => 3,
        b't' | b'f' => 4,
        b'n' => 5,
        _ => return None,
    })
}

impl Grammar {
    fn base() -> Grammar {
        let mut g = Grammar { nodes: vec![Node::Any], tries: vec![], root: ANY, any_obj: 0, any_arr: 0 };
        g.any_obj = g.push(Node::Obj { keys: None, props: vec![], req_after: vec![0], extra: ANY });
        g.any_arr = g.push(Node::Arr { items: ANY });
        g
    }

    fn push(&mut self, n: Node) -> NodeIdx {
        self.nodes.push(n);
        (self.nodes.len() - 1) as NodeIdx
    }

    /// `response_format: json_object`: any JSON object.
    pub fn json_object() -> Grammar {
        let mut g = Grammar::base();
        g.root = g.any_obj;
        g
    }

    /// `response_format: json_schema` (spec/SPEC_50 §2).
    pub fn from_schema(schema: &Value) -> Grammar {
        let mut g = Grammar::base();
        let mut refs = HashMap::new();
        g.root = g.compile(schema, schema, &mut refs, 0);
        g
    }

    fn lits(&mut self, vals: &[Value]) -> NodeIdx {
        let mut t = Trie::new();
        for (i, v) in vals.iter().enumerate() {
            t.insert(serde_json::to_string(v).unwrap_or_default().as_bytes(), i.min(u16::MAX as usize) as u16);
        }
        self.tries.push(t);
        let trie = (self.tries.len() - 1) as u32;
        self.push(Node::Lit { trie })
    }

    fn compile(&mut self, s: &Value, doc: &Value, refs: &mut HashMap<String, NodeIdx>, depth: usize) -> NodeIdx {
        if depth > REF_DEPTH {
            return ANY;
        }
        let Some(o) = s.as_object() else { return ANY }; // true / {} / anything odd: any value
        if let Some(r) = o.get("$ref").and_then(|r| r.as_str()) {
            if let Some(&n) = refs.get(r) {
                return n;
            }
            let target = r.strip_prefix('#').and_then(|p| doc.pointer(p));
            let Some(target) = target else { return ANY };
            // reserve the ref's index first (recursive refs point at it), then fill it with the compiled node
            let n = self.push(Node::Pending);
            refs.insert(r.to_string(), n);
            let c = self.compile(target, doc, refs, depth + 1);
            if c > n {      // made for this ref: move it in, leave an alias behind
                self.nodes[n as usize] = std::mem::replace(&mut self.nodes[c as usize], Node::Union { by: [Some(n); 6] });
            } else {        // a shared node (any value, another ref): alias it
                self.nodes[n as usize] = Node::Union { by: [Some(c); 6] };
            }
            return n;
        }
        if let Some(v) = o.get("const") {
            return self.lits(std::slice::from_ref(v));
        }
        if let Some(Value::Array(vs)) = o.get("enum") {
            if !vs.is_empty() {
                return self.lits(vs);
            }
        }
        for k in ["anyOf", "oneOf"] {
            if let Some(Value::Array(alts)) = o.get(k) {
                let ids: Vec<NodeIdx> = alts.iter().map(|a| self.compile(a, doc, refs, depth + 1)).collect();
                return self.union(ids);
            }
        }
        match o.get("type") {
            Some(Value::Array(ts)) => {
                let ids: Vec<NodeIdx> = ts.iter().filter_map(|t| t.as_str()).map(|t| {
                    let mut one = o.clone();
                    one.insert("type".into(), Value::String(t.into()));
                    self.compile(&Value::Object(one), doc, refs, depth + 1)
                }).collect();
                self.union(ids)
            }
            Some(Value::String(t)) => match t.as_str() {
                "object" => self.object(o, doc, refs, depth),
                "array" => {
                    let items = o.get("items").map_or(ANY, |i| self.compile(i, doc, refs, depth + 1));
                    self.push(Node::Arr { items })
                }
                "string" => self.push(Node::Str),
                "number" => self.push(Node::Num { int: false }),
                "integer" => self.push(Node::Num { int: true }),
                "boolean" => self.push(Node::Bool),
                "null" => self.push(Node::Null),
                _ => ANY,
            },
            _ if o.contains_key("properties") => self.object(o, doc, refs, depth),
            _ => ANY,
        }
    }

    fn object(&mut self, o: &serde_json::Map<String, Value>, doc: &Value, refs: &mut HashMap<String, NodeIdx>,
              depth: usize) -> NodeIdx {
        let props = o.get("properties").and_then(|p| p.as_object()).filter(|p| !p.is_empty() && p.len() <= 64);
        let Some(props) = props else {
            let extra = match o.get("additionalProperties") {
                Some(Value::Object(_)) => self.compile(&o["additionalProperties"], doc, refs, depth + 1),
                _ => ANY,
            };
            return if extra == ANY { self.any_obj } else {
                self.push(Node::Obj { keys: None, props: vec![], req_after: vec![0], extra })
            };
        };
        let required: Vec<&str> = o.get("required").and_then(|r| r.as_array())
            .map(|r| r.iter().filter_map(|x| x.as_str()).collect()).unwrap_or_default();
        let mut t = Trie::new();
        let mut ids = vec![];
        let mut req = vec![];
        for (i, (k, v)) in props.iter().enumerate() {
            let enc = serde_json::to_string(k).unwrap_or_default();
            t.insert(&enc.as_bytes()[1..], i as u16);
            ids.push(self.compile(v, doc, refs, depth + 1));
            req.push(required.contains(&k.as_str()));
        }
        let n = ids.len();
        let mut req_after = vec![n as u16; n + 1];
        for i in (0..n).rev() {
            req_after[i] = if req[i] { i as u16 } else { req_after[i + 1] };
        }
        self.tries.push(t);
        let keys = Some((self.tries.len() - 1) as u32);
        self.push(Node::Obj { keys, props: ids, req_after, extra: ANY })
    }

    fn union(&mut self, ids: Vec<NodeIdx>) -> NodeIdx {
        if ids.len() == 1 {
            return ids[0];
        }
        let mut by: [Option<NodeIdx>; 6] = [None; 6];
        for id in ids {
            for (c, first) in [(0, b'{'), (1, b'['), (2, b'"'), (3, b'0'), (4, b't'), (5, b'n')] {
                if !self.starts(id, first, 0) && !(c == 4 && self.starts(id, b'f', 0)) && !(c == 3 && self.starts(id, b'-', 0)) {
                    continue;
                }
                by[c] = Some(match by[c] {
                    None => id,
                    Some(_) => match c { 0 => self.any_obj, 1 => self.any_arr, 2 => self.push(Node::Str),
                                         3 => self.push(Node::Num { int: false }), 4 => self.push(Node::Bool), _ => self.push(Node::Null) },
                });
            }
        }
        self.push(Node::Union { by })
    }

    /// Can a value of node n start with byte b?
    fn starts(&self, n: NodeIdx, b: u8, depth: usize) -> bool {
        if depth > 8 {
            return true;
        }
        match &self.nodes[n as usize] {
            Node::Any | Node::Pending => class(b).is_some(),
            Node::Obj { .. } => b == b'{',
            Node::Arr { .. } => b == b'[',
            Node::Str => b == b'"',
            Node::Num { .. } => b == b'-' || b.is_ascii_digit(),
            Node::Bool => b == b't' || b == b'f',
            Node::Null => b == b'n',
            Node::Lit { trie } => self.tries[*trie as usize].child(0, b).is_some(),
            Node::Union { by } => class(b).and_then(|c| by[c]).is_some_and(|a| self.starts(a, b, depth + 1)),
        }
    }

    fn obj(&self, n: NodeIdx) -> (Option<u32>, &[NodeIdx], &[u16], NodeIdx) {
        match &self.nodes[n as usize] {
            Node::Obj { keys, props, req_after, extra } => (*keys, props, req_after, *extra),
            _ => (None, &[], &[0], ANY),
        }
    }

    /// Property indices a key may name next: idx up to the first required one.
    fn allowed(&self, n: NodeIdx, idx: u16) -> u64 {
        let (keys, props, req_after, _) = self.obj(n);
        if keys.is_none() || idx as usize >= props.len() {
            return 0;
        }
        let hi = (req_after[idx as usize] as usize).min(props.len() - 1);
        (idx as usize..=hi).fold(0, |m, i| m | bit(i as u16))
    }

    fn can_close(&self, n: NodeIdx, idx: u16) -> bool {
        let (keys, props, req_after, _) = self.obj(n);
        keys.is_none() || req_after[(idx as usize).min(props.len())] as usize >= props.len()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum F {
    Val(NodeIdx),
    ObjOpen(NodeIdx, u16),
    ObjNext(NodeIdx, u16),
    ObjAfter(NodeIdx, u16),
    Key(NodeIdx, u16, u32),
    FreeKey(NodeIdx, u8),
    Colon(NodeIdx, u16),
    ArrOpen(NodeIdx),
    ArrNext(NodeIdx),
    ArrAfter(NodeIdx),
    Str(u8),
    Num(bool, u8, u8),
    Kw(u8, u8),
    Lit(u32, u32),
}

const WORDS: [&[u8]; 3] = [b"true", b"false", b"null"];
const FREE: u16 = u16::MAX;

/// Parser state: a fixed-size stack (cheap to copy while walking the vocabulary).
#[derive(Clone, Copy)]
pub struct St {
    s: [F; DEPTH],
    n: u8,
    ws: u8,
}

impl PartialEq for St {
    fn eq(&self, o: &St) -> bool {
        self.n == o.n && self.ws == o.ws && self.s[..self.n as usize] == o.s[..o.n as usize]
    }
}
impl Eq for St {}
impl Hash for St {
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.n.hash(h);
        self.ws.hash(h);
        self.s[..self.n as usize].hash(h);
    }
}

fn str_step(esc: u8, b: u8) -> Option<Option<u8>> {
    // Some(Some(e)): continue with escape state e; Some(None): closing quote; None: invalid
    match esc {
        0 => match b {
            b'"' => Some(None),
            b'\\' => Some(Some(1)),
            0..=0x1f => None,
            _ => Some(Some(0)),
        },
        1 => match b {
            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Some(Some(0)),
            b'u' => Some(Some(2)),
            _ => None,
        },
        _ => b.is_ascii_hexdigit().then_some(Some(if esc == 5 { 0 } else { esc + 1 })),
    }
}

fn num_step(int: bool, ph: u8, b: u8) -> Option<u8> {
    let d = b.is_ascii_digit();
    let e = !int && (b == b'e' || b == b'E');
    let dot = !int && b == b'.';
    match ph {
        0 if b == b'0' => Some(1),
        0 if d => Some(2),
        1 if dot => Some(3),
        1 if e => Some(5),
        2 if d => Some(2),
        2 if dot => Some(3),
        2 if e => Some(5),
        3 if d => Some(4),
        4 if d => Some(4),
        4 if e => Some(5),
        5 if b == b'+' || b == b'-' => Some(6),
        5 | 6 | 7 if d => Some(7),
        _ => None,
    }
}

fn num_end(ph: u8) -> bool {
    matches!(ph, 1 | 2 | 4 | 7)
}

impl St {
    pub fn new(g: &Grammar) -> St {
        let mut s = St { s: [F::Val(ANY); DEPTH], n: 1, ws: 0 };
        s.s[0] = F::Val(g.root);
        s
    }

    fn top(&self) -> F {
        self.s[self.n as usize - 1]
    }
    fn set(&mut self, f: F) {
        self.s[self.n as usize - 1] = f;
    }
    fn push(&mut self, f: F) -> bool {
        if self.n as usize >= DEPTH {
            return false;
        }
        self.s[self.n as usize] = f;
        self.n += 1;
        true
    }
    fn pop(&mut self) {
        self.n -= 1;
    }
    fn ws_ok(&mut self) -> bool {
        if self.ws >= WS_MAX {
            return false;
        }
        self.ws += 1;
        true
    }

    /// The output so far is a complete value (EOS may follow).
    pub fn done(&self, g: &Grammar) -> bool {
        self.n == 0 || (self.n == 1 && match self.top() {
            F::Num(_, ph, _) => num_end(ph),
            F::Lit(t, node) => g.tries[t as usize].term[node as usize].is_some(),
            _ => false,
        })
    }

    fn start(&mut self, g: &Grammar, node: NodeIdx, b: u8) -> bool {
        let f = match &g.nodes[node as usize] {
            Node::Any | Node::Pending => match b {
                b'{' => F::ObjOpen(g.any_obj, 0),
                b'[' => F::ArrOpen(g.any_arr),
                b'"' => F::Str(0),
                b't' => F::Kw(0, 1),
                b'f' => F::Kw(1, 1),
                b'n' => F::Kw(2, 1),
                _ => match num_step(false, 0, if b == b'-' { b'1' } else { b }) {
                    Some(_) if b == b'-' => F::Num(false, 0, 1),
                    Some(ph) => F::Num(false, ph, 1),
                    None => return false,
                },
            },
            Node::Obj { .. } if b == b'{' => F::ObjOpen(node, 0),
            Node::Arr { .. } if b == b'[' => F::ArrOpen(node),
            Node::Str if b == b'"' => F::Str(0),
            Node::Num { int } if b == b'-' => F::Num(*int, 0, 1),
            Node::Num { int } => match num_step(*int, 0, b) {
                Some(ph) => F::Num(*int, ph, 1),
                None => return false,
            },
            Node::Bool if b == b't' => F::Kw(0, 1),
            Node::Bool if b == b'f' => F::Kw(1, 1),
            Node::Null if b == b'n' => F::Kw(2, 1),
            Node::Lit { trie } => match g.tries[*trie as usize].child(0, b) {
                Some(c) => F::Lit(*trie, c),
                None => return false,
            },
            Node::Union { by } => {
                return match class(b).and_then(|c| by[c]) {
                    Some(a) => self.start(g, a, b),
                    None => false,
                };
            }
            _ => return false,
        };
        self.set(f);
        true
    }

    /// Advance by one output byte; false (state unspecified) when the byte is not allowed.
    pub fn feed(&mut self, g: &Grammar, b: u8) -> bool {
        let ws = matches!(b, b' ' | b'\n' | b'\t' | b'\r');
        loop {
            if self.n == 0 {
                return false;
            }
            match self.top() {
                F::Val(node) => {
                    if ws {
                        return self.ws_ok();
                    }
                    self.ws = 0;
                    return self.start(g, node, b);
                }
                f @ (F::ObjOpen(node, idx) | F::ObjNext(node, idx)) => {
                    if ws {
                        return self.ws_ok();
                    }
                    self.ws = 0;
                    if b == b'}' && matches!(f, F::ObjOpen(..)) && g.can_close(node, idx) {
                        self.pop();
                        return true;
                    }
                    if b != b'"' {
                        return false;
                    }
                    match g.obj(node).0 {
                        Some(_) if g.allowed(node, idx) == 0 => return false,
                        Some(_) => self.set(F::Key(node, idx, 0)),
                        None => self.set(F::FreeKey(node, 0)),
                    }
                    return true;
                }
                F::Key(node, idx, t) => {
                    let trie = &g.tries[g.obj(node).0.unwrap() as usize];
                    let Some(c) = trie.child(t, b) else { return false };
                    let allow = g.allowed(node, idx);
                    if trie.mask[c as usize] & allow == 0 {
                        return false;
                    }
                    match trie.term[c as usize] {
                        Some(p) => self.set(F::Colon(node, p)),
                        None => self.set(F::Key(node, idx, c)),
                    }
                    return true;
                }
                F::FreeKey(node, esc) => {
                    return match str_step(esc, b) {
                        Some(Some(e)) => { self.set(F::FreeKey(node, e)); true }
                        Some(None) => { self.set(F::Colon(node, FREE)); true }
                        None => false,
                    };
                }
                F::Colon(node, p) => {
                    if ws {
                        return self.ws_ok();
                    }
                    self.ws = 0;
                    if b != b':' {
                        return false;
                    }
                    let (_, props, _, extra) = g.obj(node);
                    let (child, next) = if p == FREE { (extra, 0) } else { (props[p as usize], p + 1) };
                    self.set(F::ObjAfter(node, next));
                    return self.push(F::Val(child));
                }
                F::ObjAfter(node, idx) => {
                    if ws {
                        return self.ws_ok();
                    }
                    self.ws = 0;
                    if b == b',' {
                        if g.obj(node).0.is_some() && g.allowed(node, idx) == 0 {
                            return false;
                        }
                        self.set(F::ObjNext(node, idx));
                        return true;
                    }
                    if b == b'}' && g.can_close(node, idx) {
                        self.pop();
                        return true;
                    }
                    return false;
                }
                F::ArrOpen(node) | F::ArrNext(node) => {
                    if ws {
                        return self.ws_ok();
                    }
                    if b == b']' && matches!(self.top(), F::ArrOpen(..)) {
                        self.ws = 0;
                        self.pop();
                        return true;
                    }
                    let items = match &g.nodes[node as usize] { Node::Arr { items } => *items, _ => ANY };
                    self.set(F::ArrAfter(node));
                    if !self.push(F::Val(items)) {
                        return false;
                    }
                }
                F::ArrAfter(node) => {
                    if ws {
                        return self.ws_ok();
                    }
                    self.ws = 0;
                    return match b {
                        b',' => { self.set(F::ArrNext(node)); true }
                        b']' => { self.pop(); true }
                        _ => false,
                    };
                }
                F::Str(esc) => {
                    return match str_step(esc, b) {
                        Some(Some(e)) => { self.set(F::Str(e)); true }
                        Some(None) => { self.pop(); true }
                        None => false,
                    };
                }
                F::Num(int, ph, dg) => {
                    if let Some(p) = num_step(int, ph, b) {
                        if dg >= NUM_MAX {
                            return false;
                        }
                        self.set(F::Num(int, p, dg + 1));
                        return true;
                    }
                    if !num_end(ph) {
                        return false;
                    }
                    self.pop(); // the number ended: the byte belongs to the enclosing value
                }
                F::Kw(w, k) => {
                    let word = WORDS[w as usize];
                    if word[k as usize] != b {
                        return false;
                    }
                    if k as usize + 1 == word.len() { self.pop() } else { self.set(F::Kw(w, k + 1)) }
                    return true;
                }
                F::Lit(t, node) => {
                    let trie = &g.tries[t as usize];
                    if let Some(c) = trie.child(node, b) {
                        self.set(F::Lit(t, c));
                        return true;
                    }
                    if trie.term[node as usize].is_none() {
                        return false;
                    }
                    self.pop();
                }
            }
        }
    }
}

/// The vocabulary as a byte trie: token ids at the node their bytes end in (special tokens left out).
pub struct Vocab {
    kids: Vec<Vec<(u8, u32)>>,
    toks: Vec<Vec<u32>>,
    pub size: usize,
}

impl Vocab {
    pub fn new(tokens: impl Iterator<Item = (u32, Vec<u8>)>, size: usize) -> Vocab {
        let mut v = Vocab { kids: vec![vec![]], toks: vec![vec![]], size };
        for (id, bytes) in tokens {
            if bytes.is_empty() {
                continue;
            }
            let mut n = 0usize;
            for &b in &bytes {
                n = match v.kids[n].iter().find(|k| k.0 == b) {
                    Some(&(_, c)) => c as usize,
                    None => {
                        let c = v.kids.len();
                        v.kids.push(vec![]);
                        v.toks.push(vec![]);
                        v.kids[n].push((b, c as u32));
                        c
                    }
                };
            }
            v.toks[n].push(id);
        }
        v
    }
}

/// One constrained generation: the grammar state and the masks of states already seen.
pub struct Constrainer {
    g: Arc<Grammar>,
    vocab: Arc<Vocab>,
    pub st: St,
    cache: HashMap<St, Arc<Vec<u64>>>,
}

impl Constrainer {
    pub fn new(g: Arc<Grammar>, vocab: Arc<Vocab>) -> Constrainer {
        let st = St::new(&g);
        Constrainer { g, vocab, st, cache: HashMap::new() }
    }

    /// Advance by a generated token's bytes; false if they break the grammar (cannot happen for masked tokens).
    pub fn advance(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| self.st.feed(&self.g, b))
    }

    pub fn done(&self) -> bool {
        self.st.done(&self.g)
    }

    /// Bitmask (bit t of word t / 64) of the tokens that may come next.
    pub fn mask(&mut self) -> Arc<Vec<u64>> {
        if let Some(m) = self.cache.get(&self.st) {
            return m.clone();
        }
        let mut bits = vec![0u64; self.vocab.size.div_ceil(64)];
        let mut stack: Vec<(u32, St)> = vec![(0, self.st)];
        while let Some((n, st)) = stack.pop() {
            for &(b, c) in &self.vocab.kids[n as usize] {
                let mut s2 = st;
                if s2.feed(&self.g, b) {
                    for &t in &self.vocab.toks[c as usize] {
                        if (t as usize) < self.vocab.size {
                            bits[t as usize / 64] |= 1u64 << (t % 64);
                        }
                    }
                    stack.push((c, s2));
                }
            }
        }
        let m = Arc::new(bits);
        if self.cache.len() < 4096 {
            self.cache.insert(self.st, m.clone());
        }
        m
    }
}

/// A bitmask as the protocol's hex text (bit t = byte t / 8, bit t % 8).
pub fn hex(bits: &[u64]) -> String {
    let mut s = String::with_capacity(bits.len() * 16);
    for w in bits {
        for b in w.to_le_bytes() {
            s.push_str(&format!("{b:02x}"));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn ok(g: &Grammar, text: &str) -> bool {
        let mut s = St::new(g);
        text.bytes().all(|b| s.feed(g, b)) && s.done(g)
    }

    fn prefix_ok(g: &Grammar, text: &str) -> bool {
        let mut s = St::new(g);
        text.bytes().all(|b| s.feed(g, b))
    }

    #[test]
    fn any_object() {
        let g = Grammar::json_object();
        assert!(ok(&g, r#"{"a": 1, "b": [true, null, "x\"yé"], "c": {"d": -1.5e3}}"#));
        assert!(ok(&g, "{}"));
        assert!(!ok(&g, "[1]"));
        assert!(!prefix_ok(&g, r#"{"a": 1,}"#));
        assert!(!prefix_ok(&g, r#"{"a" 1}"#));
        assert!(!prefix_ok(&g, "{\"a\": 01}"));
        assert!(!ok(&g, r#"{"a": 1"#));
        assert!(!prefix_ok(&g, "{} "), "nothing after the value");
    }

    #[test]
    fn schema_order_required_types() {
        let g = Grammar::from_schema(&json!({"type": "object", "properties": {
            "name": {"type": "string"}, "age": {"type": "integer"}, "nick": {"type": "string"},
            "tags": {"type": "array", "items": {"enum": ["a", "b"]}}}, "required": ["name", "age", "tags"]}));
        assert!(ok(&g, r#"{"name": "x", "age": 3, "nick": "y", "tags": ["a", "b"]}"#));
        assert!(ok(&g, r#"{"name": "x", "age": 3, "tags": []}"#), "optional nick skipped");
        assert!(!prefix_ok(&g, r#"{"age""#), "required name first");
        assert!(!prefix_ok(&g, r#"{"name": "x", "age": 3.5"#), "integer");
        assert!(!prefix_ok(&g, r#"{"name": "x", "age": 3, "tags": ["c"#), "enum");
        assert!(!prefix_ok(&g, r#"{"name": "x", "age": 3}"#), "required tags");
        assert!(!prefix_ok(&g, r#"{"name": "x", "extra"#), "no other keys");
        assert!(!prefix_ok(&g, r#"{"name": 5"#), "string");
    }

    #[test]
    fn enums_numbers_unions() {
        let g = Grammar::from_schema(&json!({"enum": [1, 10, "x", null]}));
        assert!(ok(&g, "1") && ok(&g, "10") && ok(&g, "\"x\"") && ok(&g, "null") && !prefix_ok(&g, "2"));
        let g = Grammar::from_schema(&json!({"anyOf": [{"type": "string"}, {"type": "integer"}, {"type": "null"}]}));
        assert!(ok(&g, "\"s\"") && ok(&g, "-12") && ok(&g, "null") && !prefix_ok(&g, "[") && !prefix_ok(&g, "1."));
        let g = Grammar::from_schema(&json!({"type": ["number", "boolean"]}));
        assert!(ok(&g, "0.5") && ok(&g, "false") && !prefix_ok(&g, "\""));
        let g = Grammar::from_schema(&json!({"type": "array", "items": {"type": "number"}}));
        assert!(ok(&g, "[1, 2.5, -3e-2]") && !prefix_ok(&g, "[1,]") && !prefix_ok(&g, "[,"));
    }

    #[test]
    fn refs_recursive() {
        let s = json!({"$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer"},
                       "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v"]}},
                       "$ref": "#/$defs/node"});
        let g = Grammar::from_schema(&s);
        assert!(ok(&g, r#"{"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": []}]}"#));
        assert!(!prefix_ok(&g, r#"{"v": 1, "kids": [{"w""#));
    }

    #[test]
    fn whitespace_cap() {
        let g = Grammar::json_object();
        assert!(ok(&g, "{\n  \"a\": 1\n}"));
        assert!(!prefix_ok(&g, &format!("{{{}", " ".repeat(40))));
    }

    #[test]
    fn mask_path() {
        // tiny vocabulary: each token of a valid output is allowed where it comes, wrong ones are not
        let toks = ["{", "}", "\"", "name", "\":", " ", "1", "2", ",", "age", "\"x", "\"}", "[", "]", "true", "a\"", ":"];
        let id = |t: &str| toks.iter().position(|x| *x == t).unwrap();
        let vocab = Arc::new(Vocab::new(toks.iter().enumerate().map(|(i, t)| (i as u32, t.as_bytes().to_vec())), toks.len()));
        let g = Arc::new(Grammar::from_schema(&json!({"type": "object", "properties": {"name": {"type": "string"},
                                                      "age": {"type": "integer"}}, "required": ["name", "age"]})));
        let mut c = Constrainer::new(g.clone(), vocab);
        let has = |m: &[u64], t: usize| m[t / 64] >> (t % 64) & 1 == 1;
        let path = ["{", "\"", "name", "\":", " ", "\"x", "\"", ",", "\"", "age", "\":", "1", "2", "}"];
        // (step, tokens not allowed after it)
        let bad: [(usize, &[&str]); 4] = [(0, &["}", "1", "\"x"]), (3, &["1", "true", "["]), (7, &["}", ","]),
                                           (9, &["\"}", ":"])];
        for (i, t) in path.iter().enumerate() {
            let m = c.mask();
            assert!(has(&m, id(t)), "{t} not allowed");
            assert!(!c.done());
            assert!(c.advance(t.as_bytes()));
            if let Some((_, b)) = bad.iter().find(|(s, _)| *s == i) {
                let m = c.mask();
                for x in b.iter() {
                    assert!(!has(&m, id(x)), "{x} allowed after step {i} ({t})");
                }
            }
        }
        assert!(c.done());
        assert!(c.mask().iter().all(|w| *w == 0), "nothing after a complete value");
        assert_eq!(hex(&[1u64 | 1 << 9]), "0102000000000000");
    }
}
