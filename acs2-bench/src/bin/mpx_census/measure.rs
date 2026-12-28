use super::{engine::greedy, storage::*};
use acs2_core::{ports::environment::Environment, support::rng::ChaChaRandomSource};
use acs2_envs::multiplexer::{Encoding, Multiplexer};
use serde_json::{json, Value};

pub const SEED: u64 = 0x6d70_7831;
pub const SAMPLE: usize = 50_000;

pub struct Sample {
    cols: Vec<Vec<u64>>,
    answers: Vec<usize>,
    picks: Vec<Vec<usize>>,
    mask: Vec<u64>,
    covered: Vec<[u64; 2]>,
}

impl Sample {
    pub fn new<const N: usize>(enc: Encoding, n: usize) -> Self {
        let mut env =
            Multiplexer::<N>::with_encoding(Box::new(ChaChaRandomSource::from_seed(SEED)), enc);
        let words = n.div_ceil(64);
        let mut cols = vec![vec![0; words]; 2 * (N - 1)];
        let mut answers = Vec::with_capacity(n);
        for i in 0..n {
            let state = env.reset();
            for j in 0..N - 1 {
                cols[2 * j + usize::from(state.get(j).token() == Some(b'1'))][i / 64] |=
                    1 << (i % 64);
            }
            answers.push(usize::from(env.step(0).reward == 0.));
        }
        Self {
            cols,
            answers,
            picks: vec![vec![]; n],
            mask: vec![0; words],
            covered: vec![[0; 2]; words],
        }
    }
    pub fn evaluate<const W: usize>(
        &mut self,
        pop: &Store<W>,
        accuracy: bool,
    ) -> (f64, Option<f64>) {
        let n = self.answers.len();
        self.covered.fill([0; 2]);
        let mut order: Vec<_> = pop
            .rules
            .iter()
            .enumerate()
            .filter(|(_, r)| r.id != 0 && (r.q > 0.9 || (accuracy && r.effect.is_some())))
            .collect();
        if accuracy {
            order.sort_unstable_by_key(|(_, r)| r.id)
        }
        for (j, r) in order {
            self.mask.fill(!0);
            if !n.is_multiple_of(64) {
                *self.mask.last_mut().unwrap() = (1 << (n % 64)) - 1
            }
            for i in r
                .cond
                .mask
                .indices()
                .take_while(|i| 2 * i < self.cols.len())
            {
                let column = &self.cols[2 * i + usize::from(r.cond.ones.get(i))];
                for (m, &v) in self.mask.iter_mut().zip(column) {
                    *m &= v
                }
            }
            for (w, &val) in self.mask.iter().enumerate() {
                let mut v = val;
                while v != 0 {
                    let bit = v.trailing_zeros() as usize;
                    let idx = w * 64 + bit;
                    if r.q > 0.9 && r.claim() == self.answers[idx] {
                        self.covered[w][r.action] |= 1 << bit
                    }
                    if accuracy && r.effect.is_some() {
                        self.picks[idx].push(j)
                    }
                    v &= v - 1;
                }
            }
        }
        let count: u32 = self.covered.iter().flatten().map(|v| v.count_ones()).sum();
        let acc = accuracy.then(|| {
            let mut rng = ChaChaRandomSource::from_seed(SEED);
            let mut correct = 0;
            for (p, &y) in self.picks.iter_mut().zip(&self.answers) {
                correct += usize::from(greedy(&pop.rules, p, &mut rng) == y);
                p.clear();
            }
            correct as f64 / n as f64
        });
        (count as f64 / (2 * n) as f64, acc)
    }
}

pub fn exact<const W: usize>(r: &Rule<W>, a: usize) -> f64 {
    let mut total = 0;
    let mut twice = 0;
    let mask = (r.cond.mask.0[0] as u8).reverse_bits() >> (8 - a);
    let value = (r.cond.ones.0[0] as u8).reverse_bits() >> (8 - a);
    for addr in 0..1usize << a {
        if (addr as u8) & mask == value {
            let i = a + addr;
            total += 1;
            twice += if r.cond.mask.get(i) {
                2 * usize::from(usize::from(r.cond.ones.get(i)) == r.claim())
            } else {
                1
            };
        }
    }
    twice as f64 / (2 * total) as f64
}

#[derive(Default, Clone, Copy)]
struct Stats {
    n: usize,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}
impl Stats {
    fn push(&mut self, x: f64, y: f64) {
        self.n += 1;
        let n = self.n as f64;
        let (dx, dy) = (x - self.x, y - self.y);
        self.x += dx / n;
        self.y += dy / n;
        self.xx += dx * (x - self.x);
        self.yy += dy * (y - self.y);
        self.xy += dx * (y - self.y);
    }
    fn value(self) -> Value {
        let corr = (self.xx > 0. && self.yy > 0.).then(|| self.xy / (self.xx * self.yy).sqrt());
        json!({"n":self.n,"q":(self.n>0).then_some(self.x),"true":(self.n>0).then_some(self.y),"r":corr})
    }
}

pub fn removable<const W: usize>(rules: &[&Rule<W>], a: usize, k: usize) -> Value {
    let mut freq = vec![0; 2 * (k + 1)];
    let literals = |r: &Rule<W>| {
        let c = r.cond;
        c.mask
            .indices()
            .map(move |i| 2 * i + usize::from(c.ones.get(i)))
    };
    for r in rules {
        for i in literals(r) {
            freq[i] += 1
        }
    }
    let mut index = vec![Vec::new(); freq.len() + 1];
    let mut stats = [Stats::default(); 4];
    let mut high = [0; 4];
    let mut joint = [
        vec![0; a + 1],
        vec![0; a + 1],
        vec![0; a + 1],
        vec![0; a + 1],
    ];
    let mut by_spec = rules.to_vec();
    by_spec.sort_unstable_by_key(|r| r.cond.mask.len());
    let mut batch = 0;
    while batch < by_spec.len() {
        let size = by_spec[batch].cond.mask.len();
        let end = batch + by_spec[batch..].partition_point(|r| r.cond.mask.len() == size);
        for &r in &by_spec[batch..end] {
            let mut best = 0;
            'search: for key in literals(r).chain([freq.len()]) {
                for &(s, tier) in &index[key] {
                    let s: &Rule<W> = s;
                    if tier > best
                        && r.action == s.action
                        && r.effect == s.effect
                        && s.cond.mask.minus(r.cond.mask) == Bits::EMPTY
                        && s.cond.compatible(r.cond)
                    {
                        best = tier;
                        if best == 4 {
                            break 'search;
                        }
                    }
                }
            }
            if best > 0 {
                let b = r.cond.mask.and(Bits::all(a)).len();
                let p = exact(r, a);
                for i in 0..best {
                    stats[i].push(b as f64, p);
                    joint[i][b] += 1;
                    high[i] += usize::from(p >= 0.6)
                }
            }
        }
        for &r in &by_spec[batch..end] {
            let key = literals(r).min_by_key(|&i| freq[i]).unwrap_or(freq.len());
            let tier = if r.exp <= 20 {
                1
            } else if r.marked() {
                2
            } else if r.q <= 0.9 {
                3
            } else {
                4
            };
            index[key].push((r, tier));
        }
        batch = end;
    }
    Value::Array((0..4).map(|i|{
        let s=stats[i];
        json!({"n":s.n,"share":s.n as f64/rules.len() as f64,"address":(s.n>0).then_some(s.x),"true":(s.n>0).then_some(s.y),"ge60":high[i],"address_hist":joint[i]})
    }).collect())
}

pub fn census<const W: usize>(
    pop: &Store<W>,
    t: u64,
    a: usize,
    k: usize,
    u: usize,
    whole: bool,
) -> Value {
    let mut spec = vec![0usize; k + 1];
    let mut address = vec![0usize; a + 1];
    let mut exp = [0usize; 7];
    let mut q = vec![0usize; 101];
    let mut truth = vec![0usize; 101];
    let (mut ns, mut na, mut ne, mut nm, mut nv, mut ni, mut high, mut nr) =
        (0, 0, 0u64, 0, 0, 0, 0, 0);
    let mut stat = [Stats::default(); 8];
    let rules = pop.ordered();
    for &r in &rules {
        let s = r.cond.mask.and(Bits::all(k)).len();
        let b = r.cond.mask.and(Bits::all(a)).len();
        let p = exact(r, a);
        let band = match r.exp {
            0 => 0,
            1 => 1,
            2 => 2,
            3..=5 => 3,
            6..=20 => 4,
            21..=100 => 5,
            _ => 6,
        };
        spec[s] += 1;
        address[b] += 1;
        exp[band] += 1;
        q[(r.q * 100.) as usize] += 1;
        truth[(p * 100.) as usize] += 1;
        ns += s;
        na += b;
        ne += r.exp as u64;
        nm += usize::from(r.marked());
        nv += usize::from(r.cond.mask.get(k));
        ni += usize::from(t - r.talp > 100000);
        high += usize::from(p >= 0.6);
        nr += usize::from(r.q > 0.9);
        stat[0].push(r.q, p);
        stat[band + 1].push(r.q, p);
    }
    let n = rules.len() as f64;
    let above: usize = spec.iter().skip(u + 1).sum();
    json!({"trial":t,"rules":rules.len(),"specificity":ns as f64/n,"address":na as f64/n,
        "E":(ns!=0).then(||(na*k) as f64/(ns*a) as f64),"exp":ne as f64/n,
        "exp_le2":exp[..3].iter().sum::<usize>() as f64/n,"marked":nm as f64/n,
        "validation":nv as f64/n,"idle":ni as f64/n,"ge60":high,"reliable":nr,"over_u":above as f64/n,
        "stats":stat.map(Stats::value),"hist":{"specificity":spec,"address":address,"exp":exp,"quality":q,"true":truth},
        "removable":whole.then(||removable(&rules,a,k))})
}
