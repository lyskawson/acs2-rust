use super::{measure::Sample, storage::Store};
use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;

pub fn cpu() -> f64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) },
        0
    );
    ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9
}

#[derive(Default)]
pub struct Ranking {
    streak: u64,
    pub first: Option<u64>,
}

impl Ranking {
    pub fn record(&mut self, z: &[f64], a: usize, t: u64, period: u64) {
        if self.first.is_some() {
            return;
        }
        let min = z[..a].iter().copied().fold(f64::INFINITY, f64::min);
        let max = z[a..].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        self.streak = if min >= max { self.streak + 1 } else { 0 };
        if self.streak == 3 {
            self.first = Some(t - 2 * period)
        }
    }
}

pub struct Panel {
    file: File,
    pub train: f64,
    pub eval: f64,
    clock: f64,
    pub ranking: Ranking,
    pub stride: u64,
    pub deadline: f64,
}
impl Panel {
    pub fn new(opts: &Value, start: f64) -> Self {
        let grid = opts["grid"].as_u64().unwrap();
        let stride = opts["late_grid"].as_u64().unwrap_or(grid);
        assert!(stride >= grid && stride.is_multiple_of(grid));
        let deadline = start + opts["cpu_cap"].as_f64().unwrap_or(f64::INFINITY);
        Self {
            file: File::create_new("panel.jsonl").unwrap(),
            train: 0.,
            eval: 0.,
            clock: cpu(),
            ranking: Ranking::default(),
            stride,
            deadline,
        }
    }
    pub fn pause(&mut self) {
        self.train += cpu() - self.clock;
    }
    pub fn resume(&mut self) {
        self.clock = cpu()
    }
    pub fn point<const W: usize>(
        &mut self,
        pop: &Store<W>,
        sample: &mut Sample,
        t: u64,
        a: usize,
        k: usize,
    ) -> f64 {
        let start = cpu();
        let (knowledge, accuracy) = sample.evaluate(pop, true);
        let mut specified = 0;
        let mut address = 0;
        for r in pop.rules.iter().filter(|r| r.id != 0) {
            specified += r.cond.mask.len() - usize::from(r.cond.mask.get(k));
            address += (r.cond.mask.0[0] & ((1 << a) - 1)).count_ones() as usize;
        }
        let e = (specified != 0).then(|| (address * k) as f64 / (specified * a) as f64);
        self.eval += cpu() - start;
        let row = json!({"trial":t,"knowledge":knowledge,"accuracy":accuracy,"rules":pop.len(),"E":e,
            "train_cpu":self.train,"eval_cpu":self.eval,"rank":self.ranking.first});
        writeln!(self.file, "{row}").unwrap();
        knowledge
    }
}
