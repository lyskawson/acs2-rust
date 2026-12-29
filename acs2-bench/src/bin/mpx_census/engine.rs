use super::{events::*, quota, storage::*, weights::Weights};
use acs2_core::{
    ports::environment::Environment,
    support::{
        config::Configuration,
        rng::{shuffle, ChaChaRandomSource, RandomSource},
    },
};
use acs2_envs::multiplexer::Multiplexer;

pub struct Engine<const W: usize> {
    pub c: Configuration,
    pub k: usize,
    pub pop: Store<W>,
    pub rng: ChaChaRandomSource,
    pub log: Events,
    pub attributes: Weights,
    matches: Vec<usize>,
    set: Vec<usize>,
    pending: Vec<Rule<W>>,
    victims: Vec<usize>,
    weights: Vec<f64>,
}

pub fn greedy<const W: usize>(
    rules: &[Rule<W>],
    picks: &mut [usize],
    rng: &mut dyn RandomSource,
) -> usize {
    shuffle(picks, rng);
    picks
        .iter()
        .map(|&j| &rules[j])
        .max_by(|a, b| a.score().partial_cmp(&b.score()).unwrap())
        .map_or_else(|| rng.gen_range(2), |r| r.action)
}

fn expected<const W: usize>(
    parent: &mut Rule<W>,
    input: Bits<W>,
    cfg: &Configuration,
    policy: (usize, &Weights),
    rng: &mut dyn RandomSource,
    t: u64,
) -> Option<Rule<W>> {
    let (k, attributes) = policy;
    if attributes.options.quota && !quota::right(parent, cfg.beta) {
        return None;
    }
    let [zeros, ones] = parent.mark;
    let both = zeros.and(ones);
    let novel = zeros.and(input).or(ones.minus(input)).minus(both);
    let mut diff = if novel != Bits::EMPTY {
        let mut b = Bits::EMPTY;
        b.set(attributes.choose(novel, rng));
        b
    } else {
        both
    };
    if diff == Bits::EMPTY {
        if !attributes.options.quota {
            parent.q += cfg.beta * (1. - parent.q);
        }
        return None;
    }
    let mut child = parent.copy(t);
    let mut eligible = parent.cond.mask;
    if parent.effect.is_some() {
        eligible.clear(k)
    }
    let limit = cfg.u_max as usize;
    if eligible.len() >= limit {
        while eligible.len() >= limit {
            eligible.clear(attributes.cut(eligible, rng))
        }
        while eligible.len() + diff.len() > limit {
            if rng.gen_unit() < 0.5 {
                diff.clear(attributes.cut(diff, rng))
            } else if eligible != Bits::EMPTY {
                eligible.clear(attributes.cut(eligible, rng))
            }
        }
        if parent.effect.is_some() && parent.cond.mask.get(k) {
            eligible.set(k)
        }
        parent.cond.restrict(eligible);
    } else {
        while eligible.len() + diff.len() > limit {
            diff.clear(attributes.cut(diff, rng))
        }
    }
    child.cond.mask = child.cond.mask.or(diff);
    child.cond.ones = child.cond.ones.or(input.and(diff));
    child.q = child.q.max(0.5);
    Some(child)
}
fn update<const W: usize>(
    r: &mut Rule<W>,
    input: Bits<W>,
    effect: Option<u8>,
    cfg: &Configuration,
    policy: (usize, &Weights),
    rng: &mut dyn RandomSource,
    t: u64,
) -> Option<Rule<W>> {
    let (k, attributes) = policy;
    r.exp += 1;
    let lag = t as f64 - r.talp as f64 - r.tav;
    r.tav += if (r.exp as f64) < 1. / cfg.beta {
        lag / r.exp as f64
    } else {
        cfg.beta * lag
    };
    r.talp = t;
    if effect == r.effect {
        return expected(r, input, cfg, policy, rng, t);
    }
    r.q -= cfg.beta * r.q;
    let active = if r.marked() {
        r.mark[0].or(r.mark[1])
    } else {
        Bits::all(k + 1).minus(r.cond.mask)
    };
    r.mark[0] = r.mark[0].or(active.minus(input));
    r.mark[1] = r.mark[1].or(active.and(input));
    let blocked = attributes.options.quota && !quota::wrong(r);
    if r.effect.is_some() || blocked {
        return None;
    }
    let mut child = r.copy(t);
    child.effect = effect;
    child.cond.mask.set(k);
    child.q = child.q.max(0.5);
    Some(child)
}

impl<const W: usize> Engine<W> {
    pub fn new(c: Configuration, k: usize, rng: ChaChaRandomSource, log: Events) -> Self {
        assert!(c.do_ga && c.do_subsumption && !c.do_pee && c.u_max > 0 && c.theta_r == 0.9);
        assert_eq!(
            c.alp_gen_variant,
            acs2_core::support::config::AlpGenVariant::Pyalcs
        );
        Self {
            c,
            k,
            pop: Store::new(k),
            rng,
            log,
            attributes: Weights::default(),
            matches: vec![],
            set: vec![],
            pending: vec![],
            victims: vec![],
            weights: vec![],
        }
    }
    pub fn trial<const N: usize>(&mut self, env: &mut Multiplexer<N>, t: u64) {
        self.log.t = t;
        let p0 = env.reset();
        let mut input = Bits::EMPTY;
        for i in 0..self.k {
            if p0.get(i).token() == Some(b'1') {
                input.set(i)
            }
        }
        self.pop.matches(input, &mut self.matches);
        self.set.clear();
        let random = self.rng.gen_bool(self.c.epsilon);
        let action = if random {
            self.rng.gen_range(2)
        } else {
            self.set.extend(
                self.matches
                    .iter()
                    .copied()
                    .filter(|&j| self.pop.rules[j].effect.is_some()),
            );
            greedy(&self.pop.rules, &mut self.set, &mut self.rng)
        };
        self.set.clear();
        self.set.extend(
            self.matches
                .iter()
                .copied()
                .filter(|&j| self.pop.rules[j].action == action),
        );
        let out = env.step(action);
        let v = out.observation.get(self.k);
        let effect = if v == p0.get(self.k) { None } else { v.token() };
        self.alp(action, input, effect, t);
        for &j in &self.set {
            let r = &mut self.pop.rules[j];
            r.r += self.c.beta * (out.reward - r.r);
            r.ir += self.c.beta * (out.reward - r.ir);
        }
        self.ga(t);
        self.log.end_trial();
        self.attributes
            .observe(input, action, random, v.token() == Some(b'1'));
        self.attributes.refresh(t);
    }
    fn offer(&mut self, mut child: Rule<W>, ga: bool) {
        let mut best = child.cond.mask.len();
        let mut target = None;
        for &j in &self.set {
            let r = &self.pop.rules[j];
            if r.exp > self.c.theta_exp
                && r.q > self.c.theta_r
                && !r.marked()
                && r.effect == child.effect
                && r.cond.mask.len() < best
                && r.cond.compatible(child.cond)
            {
                best = r.cond.mask.len();
                target = Some(j);
            }
        }
        let kind = if target.is_some() {
            SUBSUMED
        } else {
            IDENTICAL
        };
        let same = target
            .is_none()
            .then(|| self.pending.iter_mut().find(|r| r.same(&child)))
            .flatten();
        let existing = same.or_else(|| {
            let j = target.or_else(|| {
                self.set
                    .iter()
                    .copied()
                    .find(|&j| self.pop.rules[j].same(&child))
            })?;
            Some(&mut self.pop.rules[j])
        });
        if let Some(r) = existing {
            self.log.absorbed(kind, child.id, r.id);
            if ga {
                if !r.marked() {
                    r.num += 1
                }
            } else {
                let before = r.q > self.c.theta_r;
                r.q += self.c.beta * (1. - r.q);
                self.log.change(r, before);
            }
        } else {
            self.log.accepted(&mut child);
            if ga {
                self.set.push(self.pop.insert(child))
            } else {
                self.pending.push(child)
            }
        }
    }
    fn alp(&mut self, action: usize, input: Bits<W>, effect: Option<u8>, t: u64) {
        let mut any = false;
        for idx in 0..self.set.len() {
            let j = self.set[idx];
            let r = &mut self.pop.rules[j];
            let correct = r.effect == effect;
            any |= correct;
            let old = r.cond;
            let before = r.q > self.c.theta_r;
            let id = r.id;
            let candidate = update(
                r,
                input,
                effect,
                &self.c,
                (self.k, &self.attributes),
                &mut self.rng,
                t,
            );
            self.log.change(r, before);
            if !correct && r.q < self.c.theta_i {
                self.victims.push(j)
            }
            if r.cond != old {
                self.log.event(
                    GENERALIZE,
                    id,
                    &[
                        old.address(self.log.a) as u64,
                        r.cond.address(self.log.a) as u64,
                    ],
                );
                self.pop.generalized(j, old);
            }
            if let Some(mut child) = candidate {
                self.log.issue(
                    &mut child,
                    if correct { EXPECTED } else { UNEXPECTED },
                    [id, 0],
                    old,
                    old,
                );
                self.offer(child, false);
            }
        }
        if !any {
            let mut r = Rule::cover(action, effect, self.k, t, &self.c);
            self.attributes.specify(&mut r.cond, input, self.c.u_max);
            self.log
                .issue(&mut r, COVER, [0, 0], Pattern::EMPTY, Pattern::EMPTY);
            self.offer(r, false);
        }
        for r in self.pending.drain(..) {
            self.set.push(self.pop.insert(r))
        }
        for j in self.victims.drain(..) {
            self.log.died(self.pop.rules[j], QUALITY);
            self.pop.remove(j);
        }
        self.set.retain(|&j| self.pop.rules[j].id != 0);
    }
    fn ga(&mut self, t: u64) {
        let mut num = 0;
        let mut sum = 0;
        for &j in &self.set {
            let r = self.pop.rules[j];
            num += r.num;
            sum += r.tga * r.num as u64;
        }
        if num == 0 || t as f64 - sum as f64 / num as f64 <= self.c.theta_ga as f64 {
            return;
        }
        self.weights.clear();
        for &j in &self.set {
            let r = &mut self.pop.rules[j];
            r.tga = t;
            self.weights.push(r.q * r.q * r.q * r.num as f64);
        }
        let total: f64 = self.weights.iter().sum();
        let mut select = || {
            let x = self.rng.gen_unit() * total;
            let mut s = 0.;
            let idx = self
                .weights
                .iter()
                .position(|&w| {
                    s += w;
                    s > x
                })
                .unwrap_or(self.set.len() - 1);
            self.pop.rules[self.set[idx]]
        };
        let parents = [select(), select()];
        let mut children = parents.map(|r| r.copy(t));
        for child in &mut children {
            for i in child.cond.mask.indices() {
                if self.rng.gen_bool(self.attributes.mu(i, self.c.mu)) {
                    child.cond.forget(i)
                }
            }
        }
        let [a, b] = &mut children;
        let mutations = [a.cond, b.cond];
        let cross = self.rng.gen_bool(self.c.chi) && a.effect == b.effect;
        if cross {
            let l = self.rng.gen_range(self.k + 2);
            let mut h = self.rng.gen_range(self.k + 1);
            h += usize::from(h >= l);
            let mid = Bits::all(l.max(h)).minus(Bits::all(l.min(h)));
            let swap = |x: Bits<W>, y: Bits<W>| x.minus(mid).or(y.and(mid));
            a.cond = Pattern {
                mask: swap(mutations[0].mask, mutations[1].mask),
                ones: swap(mutations[0].ones, mutations[1].ones),
            };
            b.cond = Pattern {
                mask: swap(mutations[1].mask, mutations[0].mask),
                ones: swap(mutations[1].ones, mutations[0].ones),
            };
            a.q = (a.q + b.q) / 2.;
            b.q = a.q;
            a.r = (a.r + b.r) / 2.;
            b.r = a.r;
        }
        for (i, child) in children.iter_mut().enumerate() {
            child.q /= 2.;
            self.log.issue(
                child,
                GENETIC,
                [parents[i].id, if cross { parents[1 - i].id } else { 0 }],
                parents[i].cond,
                mutations[i],
            );
        }
        let mut keep = [true; 2];
        for (i, child) in children.iter().enumerate() {
            if child.cond.mask == Bits::EMPTY {
                keep[i] = false;
                self.log.absorbed(EMPTY, child.id, 0);
            } else if i == 1 && child.same(&children[0]) {
                keep[i] = false;
                self.log.absorbed(DUPLICATE, child.id, children[0].id);
            }
        }
        let added = keep.iter().filter(|&&b| b).count() as u32;
        while num + added > self.c.theta_as {
            let mut victim: Option<usize> = None;
            while victim.is_none() {
                for (idx, &j) in self.set.iter().enumerate() {
                    let r = &self.pop.rules[j];
                    for _ in 0..r.num {
                        if self.rng.gen_bool(0.3)
                            && victim.is_none_or(|v| prefer(r, &self.pop.rules[self.set[v]]))
                        {
                            victim = Some(idx)
                        }
                    }
                }
            }
            let idx = victim.unwrap();
            let j = self.set[idx];
            let r = &mut self.pop.rules[j];
            if r.num > 1 {
                r.num -= 1;
                self.log.counts[MICRO] += 1
            } else {
                self.log.died(*r, DELETED);
                self.set.remove(idx);
                self.pop.remove(j);
            }
            num -= 1;
        }
        for (child, keep) in children.into_iter().zip(keep) {
            if keep {
                self.offer(child, true)
            }
        }
    }
}
fn prefer<const W: usize>(r: &Rule<W>, old: &Rule<W>) -> bool {
    let d = r.q - old.q;
    d < -0.1
        || (d.abs() <= 0.1
            && ((r.marked() && !old.marked())
                || ((r.marked() || !old.marked()) && r.tav > old.tav)))
}

#[test]
fn genetic_events_record_the_other_parent_only_when_crossed() {
    for cross in [false, true] {
        let dir = std::env::temp_dir().join(format!("genetic-{}-{cross}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let c = Configuration {
            chi: f64::from(cross),
            mu: 0.,
            do_ga: true,
            ..Configuration::mpx()
        };
        let mut engine = Engine::<1>::new(
            c,
            6,
            ChaChaRandomSource::from_seed(47),
            Events::new(2, Some(&dir), true),
        );
        let mut r = Rule::cover(0, Some(b'1'), 6, 1, &engine.c);
        r.id = 1;
        engine.log.next_id = 1;
        engine.log.t = 5;
        engine.set.push(engine.pop.insert(r));
        engine.ga(500);
        engine.log.finish();
        let out = std::process::Command::new("zstd")
            .arg("-dc")
            .arg(dir.join("lineage.zst"))
            .output()
            .unwrap();
        assert!(out.status.success());
        for (i, birth) in out.stdout[..16].chunks_exact(8).enumerate() {
            assert_eq!(
                birth,
                [GENETIC as u8, 5, 2 + i as u8, 1, u8::from(cross), 0, 0, 0]
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}

#[test]
fn quota_counts_only_own_misses_and_credits_marked_hits() {
    let c = crate::configuration(&serde_json::Value::Null, 3);
    let w = Weights::new(
        6,
        17,
        crate::weights::Options::parse(&serde_json::json!({"quota":true})),
    );
    let mut rng = ChaChaRandomSource::from_seed(17);
    let mut parent = Rule::<1>::cover(0, Some(b'1'), 6, 1, &c);
    for t in 1..=4 {
        assert!(update(&mut parent, Bits::EMPTY, None, &c, (6, &w), &mut rng, t * 2).is_none());
        let q = parent.q;
        let child = update(
            &mut parent,
            Bits([1]),
            Some(b'1'),
            &c,
            (6, &w),
            &mut rng,
            t * 2 + 1,
        );
        assert_eq!(parent.q, q + c.beta * (1. - q));
        assert_eq!(child.is_some(), t == 4);
        if let Some(r) = child {
            assert_eq!(r.wrong, 0);
            assert!(!r.marked())
        }
    }
    let mut zero = Rule::<1>::cover(0, None, 6, 1, &c);
    for t in 1..=4 {
        assert_eq!(
            update(
                &mut zero,
                Bits::EMPTY,
                Some(b'1'),
                &c,
                (6, &w),
                &mut rng,
                t + 1
            )
            .is_some(),
            t == 4
        );
    }
}
