use super::storage::{Bits, Pattern};
use acs2_core::support::rng::{shuffle, ChaChaRandomSource, RandomSource};
use serde_json::Value;

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Options {
    pub choice: bool,
    pub cut: bool,
    pub mutation: bool,
    pub covering: bool,
    pub shuffled: bool,
    pub quota: bool,
    pub linear: bool,
    pub refresh: u64,
    pub threshold: f64,
}

impl Options {
    pub fn parse(opts: &Value) -> Self {
        let mut opt = Self {
            refresh: opts["refresh"].as_u64().unwrap_or(1000),
            threshold: opts["threshold"].as_f64().unwrap_or(5.),
            linear: opts["exponent"] == 1,
            shuffled: opts["shuffled"] == true,
            quota: opts["quota"] == true,
            ..Self::default()
        };
        if let Some(places) = opts["places"].as_array() {
            for p in places {
                match p.as_str().unwrap() {
                    "choice" => opt.choice = true,
                    "cut" => opt.cut = true,
                    "mutation" => opt.mutation = true,
                    "covering" => opt.covering = true,
                    _ => panic!("unknown intervention"),
                }
            }
        }
        assert!(opt.refresh > 0 && !(opt.quota && opt.weighted()));
        assert!(!opt.shuffled || opt.weighted());
        opt
    }

    pub fn weighted(self) -> bool {
        self.choice || self.cut || self.mutation || self.covering
    }
}

struct Pairs {
    n: u64,
    used: u32,
    signs: u64,
    columns: Vec<u64>,
    sums: Vec<i64>,
}

impl Pairs {
    fn new(k: usize) -> Self {
        Self {
            n: 0,
            used: 0,
            signs: 0,
            columns: vec![0; k + 1],
            sums: vec![0; k * (k + 1) / 2],
        }
    }
    fn push<const W: usize>(&mut self, input: Bits<W>, positive: bool) {
        let bit = 1u64 << self.used;
        self.n += 1;
        self.signs |= bit * u64::from(positive);
        for i in input.indices() {
            self.columns[i] |= bit;
        }
        *self.columns.last_mut().unwrap() |= bit;
        self.used += 1;
        if self.used == 64 {
            self.flush()
        }
    }
    fn flush(&mut self) {
        if self.used == 0 {
            return;
        }
        let mut tail = &mut self.sums[..];
        for (i, &col) in self.columns.iter().enumerate().skip(1) {
            let (row, rest) = tail.split_at_mut(i);
            let mask = col ^ self.signs;
            for (s, &other) in row.iter_mut().zip(&self.columns) {
                *s += 2 * i64::from((mask ^ other).count_ones()) - i64::from(self.used);
            }
            tail = rest;
        }
        self.columns.fill(0);
        self.signs = 0;
        self.used = 0;
    }
    fn accumulate(&mut self, z: &mut [f64]) {
        if self.n == 0 {
            return;
        }
        self.flush();
        let k = z.len();
        let mut norm = vec![0u128; k + 1];
        let mut tail = &self.sums[..];
        for i in 1..=k {
            let (row, rest) = tail.split_at(i);
            let mut total = 0;
            for (v, &s) in norm.iter_mut().zip(row) {
                let term = i128::from(s).pow(2) as u128;
                *v += term;
                total += term;
            }
            norm[i] += total;
            tail = rest;
        }
        for (score, sq) in z.iter_mut().zip(norm) {
            *score += sq as f64 / self.n as f64 - k as f64;
        }
    }
}

#[derive(Default)]
pub struct Weights {
    pub options: Options,
    pairs: Option<[Pairs; 2]>,
    permutation: Vec<usize>,
    pub z: Vec<f64>,
    max: f64,
    w: Vec<f64>,
    cover: Vec<usize>,
}

impl Weights {
    pub fn new(k: usize, seed: u64, options: Options) -> Self {
        if !options.weighted() {
            return Self {
                options,
                ..Self::default()
            };
        }
        let mut permutation: Vec<_> = (0..k).collect();
        if options.shuffled {
            shuffle(
                &mut permutation,
                &mut ChaChaRandomSource::from_seed_and_stream(seed, 1),
            );
        }
        Self {
            options,
            pairs: Some([Pairs::new(k), Pairs::new(k)]),
            permutation,
            z: vec![0.; k],
            max: 0.,
            w: vec![1.; k],
            cover: vec![],
        }
    }
    pub fn observe<const W: usize>(
        &mut self,
        input: Bits<W>,
        action: usize,
        random: bool,
        positive: bool,
    ) {
        if random {
            if let Some(pairs) = &mut self.pairs {
                pairs[action].push(input, positive);
            }
        }
    }
    pub fn refresh(&mut self, t: u64) -> bool {
        let Some(pairs) = &mut self.pairs else {
            return false;
        };
        if !t.is_multiple_of(self.options.refresh) {
            return false;
        }
        let k = self.z.len();
        let mut raw = vec![0.; k];
        for p in pairs {
            p.accumulate(&mut raw)
        }
        let scale = (4. * k as f64).sqrt();
        for (z, &i) in self.z.iter_mut().zip(&self.permutation) {
            *z = raw[i] / scale;
        }
        self.reweight();
        true
    }
    fn reweight(&mut self) {
        self.max = self.z.iter().copied().fold(0., f64::max);
        self.cover.clear();
        for (i, (&z, w)) in self.z.iter().zip(&mut self.w).enumerate() {
            let x = z.max(1.);
            *w = if self.options.linear { x } else { x * x };
            if self.options.covering && z > self.options.threshold && z > self.max / 4. {
                self.cover.push(i);
            }
        }
        self.cover.sort_by(|&i, &j| self.z[j].total_cmp(&self.z[i]));
    }
    fn pick<const W: usize>(
        &self,
        bits: Bits<W>,
        inverse: bool,
        rng: &mut dyn RandomSource,
    ) -> usize {
        let weight = |i: usize| {
            let w = self.w.get(i).copied().unwrap_or(1.);
            if inverse {
                1. / w
            } else {
                w
            }
        };
        let draw = rng.gen_unit() * bits.indices().map(weight).sum::<f64>();
        let mut sum = 0.;
        let mut last = None;
        for i in bits.indices() {
            sum += weight(i);
            if sum > draw {
                return i;
            }
            last = Some(i);
        }
        last.unwrap()
    }
    pub fn choose<const W: usize>(&self, bits: Bits<W>, rng: &mut dyn RandomSource) -> usize {
        if self.options.choice {
            self.pick(bits, false, rng)
        } else {
            bits.pick(rng)
        }
    }
    pub fn cut<const W: usize>(&self, bits: Bits<W>, rng: &mut dyn RandomSource) -> usize {
        if self.options.cut {
            self.pick(bits, true, rng)
        } else {
            bits.pick(rng)
        }
    }
    pub fn mu(&self, i: usize, base: f64) -> f64 {
        if self.options.mutation && self.max > 5. && i < self.z.len() {
            base * (1. - self.z[i].max(0.) / self.max)
        } else {
            base
        }
    }
    pub fn specify<const W: usize>(&self, pat: &mut Pattern<W>, input: Bits<W>, limit: u32) {
        if self.options.covering {
            for &i in self.cover.iter().take(limit as usize - 1) {
                pat.mask.set(i);
                if input.get(i) {
                    pat.ones.set(i)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engine::Engine, events::Events};
    use acs2_core::ports::environment::Environment;
    use acs2_envs::multiplexer::{Encoding, Multiplexer};
    use serde_json::json;

    #[test]
    fn replay_perceptions_including_partial_batches_and_greedy_steps() {
        for enc in [Encoding::Flip, Encoding::Outcome] {
            let opts = Options::parse(&json!({"places":["choice"]}));
            let rng = || ChaChaRandomSource::from_seed(91);
            let env = || Multiplexer::<7>::with_encoding(Box::new(rng()), enc);
            let (mut original, mut shadow) = (env(), env());
            let mut agent = Engine::<1>::new(
                crate::configuration(&Value::Null, 3),
                6,
                rng(),
                Events::new(2, None, false),
            );
            agent.attributes = Weights::new(6, 91, opts);
            let mut log = vec![];
            for t in 1..=5000 {
                let mut policy =
                    ChaChaRandomSource::from_state(&agent.rng.capture_state().unwrap());
                let random = policy.gen_bool(0.8);
                let action = policy.gen_range(2);
                let p = shadow.reset();
                let validation = shadow.step(action).observation.get(6).token();
                let mut x = [1i64; 7];
                for (i, v) in x.iter_mut().enumerate().take(6) {
                    if p.get(i).token() == Some(b'0') {
                        *v = -1
                    }
                }
                log.push((
                    random,
                    action,
                    x,
                    if validation == Some(b'1') { 1i64 } else { -1 },
                ));
                agent.trial(&mut original, t);
                if t < 1000 {
                    assert_eq!(agent.attributes.z, [0.; 6]);
                    assert_eq!(agent.attributes.w, [1.; 6]);
                }
                if t % 1000 != 0 {
                    continue;
                }
                let mut expected = [0.; 6];
                for a in 0..2 {
                    let mut sums = [[0i64; 7]; 6];
                    let mut n = 0;
                    for &(used, act, input, o) in &log {
                        if !used || act != a {
                            continue;
                        }
                        n += 1;
                        for i in 0..6 {
                            for j in 0..7 {
                                if i != j {
                                    sums[i][j] += o * input[i] * input[j]
                                }
                            }
                        }
                    }
                    assert_eq!(agent.attributes.pairs.as_ref().unwrap()[a].n, n);
                    if t == 1000 {
                        assert_ne!(n % 64, 0)
                    }
                    for i in 0..6 {
                        expected[i] +=
                            sums[i].iter().map(|x| x * x).sum::<i64>() as f64 / n as f64 - 6.;
                    }
                }
                assert_eq!(agent.attributes.z, expected.map(|x| x / 24f64.sqrt()));
            }
        }
    }

    struct Draw;
    impl RandomSource for Draw {
        fn gen_range(&mut self, bound: usize) -> usize {
            bound - 1
        }
        fn gen_unit(&mut self) -> f64 {
            0.5
        }
        fn gen_bool(&mut self, _: f64) -> bool {
            panic!()
        }
    }

    #[test]
    fn all_switch_combinations_have_independent_effects() {
        for bits in 0..16 {
            let places: Vec<_> = ["choice", "cut", "mutation", "covering"]
                .into_iter()
                .enumerate()
                .filter(|(i, _)| bits & (1 << i) != 0)
                .map(|(_, x)| x)
                .collect();
            let opts = Options::parse(&json!({"places":places}));
            let mut weights = Weights::new(5, 17, opts);
            if bits != 0 {
                weights.z = vec![7., -1., 5., 12., 6.];
                weights.reweight();
            }
            assert_eq!(
                weights.choose(Bits::<1>([7]), &mut Draw),
                if bits & 1 != 0 { 0 } else { 2 }
            );
            assert_eq!(
                weights.cut(Bits::<1>([7]), &mut Draw),
                if bits & 2 != 0 { 1 } else { 2 }
            );
            assert_eq!(weights.mu(3, 0.3), if bits & 4 != 0 { 0. } else { 0.3 });
            assert_eq!(weights.mu(1, 0.3), 0.3);
            assert_eq!(weights.mu(5, 0.3), 0.3);
            let mut pat = Pattern::EMPTY;
            weights.specify(&mut pat, Bits([8]), 3);
            assert_eq!(
                pat,
                if bits & 8 != 0 {
                    Pattern {
                        mask: Bits([9]),
                        ones: Bits([8]),
                    }
                } else {
                    Pattern::EMPTY
                }
            );
        }
    }

    #[test]
    fn permutation_follows_the_statistics_and_never_touches_inputs() {
        let mut opt = Options::parse(
            &json!({"places":["covering"],"shuffled":true,"refresh":100,"exponent":1,"threshold":3}),
        );
        let mut perm = Weights::new(6, 23, opt);
        opt.shuffled = false;
        let mut direct = Weights::new(6, 23, opt);
        for t in 1..=100 {
            for w in [&mut direct, &mut perm] {
                w.observe(Bits([t % 64]), 0, true, t % 2 == 1);
                assert_eq!(w.refresh(t), t == 100);
            }
        }
        assert_ne!(direct.z, perm.z);
        for i in 0..6 {
            assert_eq!(perm.z[i], direct.z[perm.permutation[i]]);
            assert_eq!(perm.w[i], perm.z[i].max(1.));
        }
        assert_eq!(perm.pairs.unwrap()[0].sums, direct.pairs.unwrap()[0].sums);
    }
}
