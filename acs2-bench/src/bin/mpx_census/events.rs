use super::storage::{Pattern, Rule};
use serde_json::json;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};

pub struct Compressed {
    sink: BufWriter<ChildStdin>,
    child: Child,
}
impl Compressed {
    pub fn new(path: &Path) -> Self {
        let mut child = Command::new("zstd")
            .args(["--single-thread", "-q", "-1", "-o"])
            .arg(path)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        Self {
            sink: BufWriter::with_capacity(1 << 20, child.stdin.take().unwrap()),
            child,
        }
    }
    pub fn finish(mut self) {
        self.sink.flush().unwrap();
        drop(self.sink);
        assert!(self.child.wait().unwrap().success())
    }
    pub fn write(&mut self, bytes: &[u8]) {
        self.sink.write_all(bytes).unwrap()
    }
}

pub const COVER: usize = 0;
pub const EXPECTED: usize = 1;
pub const UNEXPECTED: usize = 2;
pub const GENETIC: usize = 3;
pub const SUBSUMED: usize = 4;
pub const IDENTICAL: usize = 5;
pub const QUALITY: usize = 6;
pub const DELETED: usize = 7;
pub const MICRO: usize = 8;
pub const EMPTY: usize = 9;
pub const DUPLICATE: usize = 10;
pub const GENERALIZE: usize = 11;
pub const RELIABLE: usize = 12;
pub const INSERTED: usize = 13;

pub struct Events {
    pub next_id: u64,
    pub t: u64,
    pub a: usize,
    pub reliable: i64,
    pub fifty: Option<u64>,
    pub first_count: usize,
    pub counts: [u64; 11],
    pub applications: [u64; 2],
    pub hist: [Vec<u64>; 2],
    pub start: u64,
    prev: [u64; 11],
    deaths: Vec<u64>,
    bytes: Vec<u8>,
    detail: Option<Compressed>,
    turnover: Option<Compressed>,
}
fn varint(bytes: &mut Vec<u8>, mut x: u64) {
    while x >= 128 {
        bytes.push((x as u8) | 128);
        x >>= 7
    }
    bytes.push(x as u8);
}
impl Events {
    pub fn new(a: usize, out: Option<&Path>, lineage: bool) -> Self {
        Self {
            next_id: 0,
            t: 0,
            a,
            reliable: 0,
            fifty: None,
            first_count: 0,
            counts: [0; 11],
            applications: [0; 2],
            hist: Default::default(),
            start: 0,
            prev: [0; 11],
            deaths: vec![],
            bytes: vec![],
            detail: out
                .filter(|_| lineage)
                .map(|p| Compressed::new(&p.join("lineage.zst"))),
            turnover: out.map(|p| Compressed::new(&p.join("turnover.zst"))),
        }
    }
    pub fn event(&mut self, kind: usize, id: u64, data: &[u64]) {
        if let Some(stream) = &mut self.detail {
            self.bytes.clear();
            self.bytes.push(kind as u8);
            for &v in [self.t, id].iter().chain(data) {
                varint(&mut self.bytes, v)
            }
            stream.write(&self.bytes);
        }
    }
    pub fn issue<const W: usize>(
        &mut self,
        child: &mut Rule<W>,
        op: usize,
        parents: [u64; 2],
        pre: Pattern<W>,
        mutated: Pattern<W>,
    ) {
        self.next_id += 1;
        child.id = self.next_id;
        self.counts[op] += 1;
        if self.detail.is_some() {
            self.event(
                op,
                child.id,
                &[
                    parents[0],
                    parents[1],
                    pre.address(self.a) as u64,
                    mutated.address(self.a) as u64,
                    child.cond.address(self.a) as u64,
                ],
            );
        }
    }
    pub fn accepted<const W: usize>(&mut self, r: &mut Rule<W>) {
        self.event(INSERTED, r.id, &[]);
        self.change(r, false);
    }
    pub fn change<const W: usize>(&mut self, r: &mut Rule<W>, before: bool) {
        let after = r.q > 0.9;
        if before == after {
            return;
        }
        self.reliable += if after { 1 } else { -1 };
        if after && !r.first {
            r.first = true;
            self.first_count += 1;
            if self.first_count <= 50 {
                self.event(RELIABLE, r.id, &[r.cond.address(self.a) as u64])
            }
        }
    }
    pub fn absorbed(&mut self, kind: usize, id: u64, target: u64) {
        self.counts[kind] += 1;
        self.event(kind, id, &[target]);
    }
    pub fn died<const W: usize>(&mut self, r: Rule<W>, kind: usize) {
        self.reliable -= i64::from(r.q > 0.9);
        self.counts[kind] += 1;
        let n = r.exp - u32::from(!r.covered);
        let i = kind - QUALITY;
        self.applications[i] += n as u64;
        let bin = (n as usize).min(100);
        if self.hist[i].len() <= bin {
            self.hist[i].resize(bin + 1, 0)
        }
        self.hist[i][bin] += 1;
        self.deaths.push((n as u64) * 2 + i as u64);
        self.event(kind, r.id, &[n as u64]);
    }
    pub fn end_trial(&mut self) {
        if self.fifty.is_none() && self.reliable >= 50 {
            self.fifty = Some(self.t)
        }
        if let Some(stream) = &mut self.turnover {
            self.bytes.clear();
            for (v, w) in self.counts.iter().zip(self.prev) {
                varint(&mut self.bytes, v - w)
            }
            for d in self.deaths.drain(..) {
                varint(&mut self.bytes, d)
            }
            stream.write(&self.bytes);
        }
        self.prev = self.counts;
        self.deaths.clear();
    }
    pub fn interval(&mut self) -> serde_json::Value {
        let dt = self.t - self.start;
        let res = json!({"trials":dt,"counts":self.counts,"applications":self.applications,"death_hist":self.hist});
        self.start = self.t;
        self.counts = [0; 11];
        self.prev = self.counts;
        self.applications = [0; 2];
        self.hist = Default::default();
        res
    }
    pub fn finish(self) {
        for stream in [self.detail, self.turnover].into_iter().flatten() {
            stream.finish()
        }
    }
}
