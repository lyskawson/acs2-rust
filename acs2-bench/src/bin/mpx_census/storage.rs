use acs2_core::representation::{classifier::Classifier, symbol::Symbol};
use acs2_core::support::config::Configuration;
use acs2_core::support::rng::RandomSource;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Bits<const W: usize>(pub [u64; W]);

impl<const W: usize> Bits<W> {
    pub const EMPTY: Self = Self([0; W]);
    pub fn all(n: usize) -> Self {
        Self(std::array::from_fn(|w| {
            u64::MAX
                .checked_shr(64 - (n.saturating_sub(64 * w).min(64) as u32))
                .unwrap_or(0)
        }))
    }
    pub fn get(self, i: usize) -> bool {
        self.0[i / 64] & (1 << (i % 64)) != 0
    }
    pub fn set(&mut self, i: usize) {
        self.0[i / 64] |= 1 << (i % 64)
    }
    pub fn clear(&mut self, i: usize) {
        self.0[i / 64] &= !(1 << (i % 64))
    }
    pub fn and(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & rhs.0[i]))
    }
    pub fn or(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] | rhs.0[i]))
    }
    pub fn minus(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] & !rhs.0[i]))
    }
    pub fn len(self) -> usize {
        self.0.iter().map(|x| x.count_ones() as usize).sum()
    }
    pub fn indices(self) -> impl Iterator<Item = usize> {
        self.0.into_iter().enumerate().flat_map(|(w, mut v)| {
            std::iter::from_fn(move || {
                if v == 0 {
                    return None;
                }
                let i = v.trailing_zeros() as usize;
                v &= v - 1;
                Some(64 * w + i)
            })
        })
    }
    pub fn pick(self, rng: &mut dyn RandomSource) -> usize {
        self.indices().nth(rng.gen_range(self.len())).unwrap()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pattern<const W: usize> {
    pub mask: Bits<W>,
    pub ones: Bits<W>,
}
impl<const W: usize> Pattern<W> {
    pub const EMPTY: Self = Self {
        mask: Bits::EMPTY,
        ones: Bits::EMPTY,
    };
    pub fn forget(&mut self, i: usize) {
        self.mask.clear(i);
        self.ones.clear(i)
    }
    pub fn restrict(&mut self, mask: Bits<W>) {
        self.mask = self.mask.and(mask);
        self.ones = self.ones.and(mask)
    }
    pub fn address(self, a: usize) -> u32 {
        let mask = (1u64 << a) - 1;
        ((self.mask.0[0] & mask) | ((self.ones.0[0] & mask) << a.max(8))) as u32
    }
    pub fn compatible(self, other: Self) -> bool {
        (0..W).all(|i| (self.ones.0[i] ^ other.ones.0[i]) & self.mask.0[i] & other.mask.0[i] == 0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Rule<const W: usize> {
    pub cond: Pattern<W>,
    pub mark: [Bits<W>; 2],
    pub action: usize,
    pub effect: Option<u8>,
    pub q: f64,
    pub r: f64,
    pub ir: f64,
    pub num: u32,
    pub exp: u32,
    pub talp: u64,
    pub tga: u64,
    pub tav: f64,
    pub id: u64,
    pub covered: bool,
    pub first: bool,
    pub wrong: u32,
}
impl<const W: usize> Rule<W> {
    pub fn cover(
        action: usize,
        effect: Option<u8>,
        k: usize,
        time: u64,
        c: &Configuration,
    ) -> Self {
        let mut cond = Pattern::EMPTY;
        if effect.is_some() {
            cond.mask.set(k)
        }
        Self {
            cond,
            mark: [Bits::EMPTY; 2],
            action,
            effect,
            q: c.initial_q,
            r: 0.,
            ir: c.initial_ir,
            num: 1,
            exp: 0,
            talp: time,
            tga: time,
            tav: 0.,
            id: 0,
            covered: true,
            first: false,
            wrong: 0,
        }
    }
    pub fn copy(self, t: u64) -> Self {
        Self {
            id: 0,
            covered: false,
            first: false,
            wrong: 0,
            mark: [Bits::EMPTY; 2],
            num: 1,
            exp: 1,
            talp: t,
            tga: t,
            ..self
        }
    }
    pub fn marked(&self) -> bool {
        self.mark != [Bits::EMPTY; 2]
    }
    pub fn claim(&self) -> usize {
        self.action ^ usize::from(self.effect != Some(b'1'))
    }
    pub fn same(&self, other: &Self) -> bool {
        self.action == other.action && self.effect == other.effect && self.cond == other.cond
    }
    pub fn score(&self) -> f64 {
        self.q * self.r * self.num as f64
    }
    pub fn pack<const N: usize>(cl: &Classifier<N>, initial: u8) -> Self {
        let k = N - 1;
        let action = cl.action.unwrap();
        assert!(action < 2 && !cl.ee);
        let effect = cl.effect.get(k).token();
        assert!(matches!(
            (initial, effect),
            (b'0', None | Some(b'1')) | (b'2', Some(b'0' | b'1'))
        ));
        let mut cond = Pattern::EMPTY;
        let mut mark = [Bits::EMPTY; 2];
        for i in 0..N {
            if i < k {
                assert!(cl.effect.get(i).is_wildcard())
            }
            if let Some(v) = cl.condition.get(i).token() {
                cond.mask.set(i);
                if binary(i, k, initial, v) == 1 {
                    cond.ones.set(i)
                }
            }
            for sym in &cl.mark.attributes[i] {
                mark[binary(i, k, initial, sym.token().unwrap())].set(i);
            }
        }
        Self {
            cond,
            action,
            effect,
            mark,
            q: cl.q,
            r: cl.r,
            ir: cl.ir,
            num: cl.num,
            exp: cl.exp,
            talp: cl.talp.unwrap(),
            tga: cl.tga,
            tav: cl.tav,
            id: 0,
            covered: false,
            first: false,
            wrong: 0,
        }
    }
    pub fn expand<const N: usize>(&self, initial: u8) -> Classifier<N> {
        let k = N - 1;
        let symbol =
            |i: usize, b: usize| Symbol::Token(if i == k { initial } else { b'0' + b as u8 });
        let mut cl = Classifier::general(Some(self.action), &Configuration::mpx());
        for i in self.cond.mask.indices() {
            cl.condition
                .set(i, symbol(i, self.cond.ones.get(i) as usize))
        }
        if let Some(v) = self.effect {
            cl.effect.set(k, Symbol::Token(v))
        }
        for (b, mask) in self.mark.iter().enumerate() {
            for i in mask.indices() {
                cl.mark.attributes[i].insert(symbol(i, b));
            }
        }
        cl.q = self.q;
        cl.r = self.r;
        cl.ir = self.ir;
        cl.exp = self.exp;
        cl.num = self.num;
        cl.tga = self.tga;
        cl.talp = Some(self.talp);
        cl.tav = self.tav;
        cl
    }
}
fn binary(i: usize, k: usize, initial: u8, v: u8) -> usize {
    if i == k {
        assert_eq!(v, initial);
        0
    } else {
        assert!(matches!(v, b'0' | b'1'), "non-binary MPX input");
        (v - b'0') as usize
    }
}

pub struct Store<const W: usize> {
    pub rules: Vec<Rule<W>>,
    free: Vec<usize>,
    live: Vec<u64>,
    exclude: Vec<Vec<u64>>,
    scratch: Vec<u64>,
}

impl<const W: usize> Store<W> {
    pub fn new(k: usize) -> Self {
        Self {
            rules: vec![],
            free: vec![],
            live: vec![],
            exclude: vec![vec![]; 2 * k],
            scratch: vec![],
        }
    }
    pub fn len(&self) -> usize {
        self.rules.len() - self.free.len()
    }
    pub fn ordered(&self) -> Vec<&Rule<W>> {
        let mut out: Vec<_> = self.rules.iter().filter(|r| r.id != 0).collect();
        out.sort_unstable_by_key(|r| r.id);
        out
    }
    fn toggle(&mut self, j: usize, mask: Bits<W>) {
        let cond = self.rules[j].cond;
        for i in mask.indices() {
            if i * 2 < self.exclude.len() {
                self.exclude[2 * i + usize::from(!cond.ones.get(i))][j / 64] ^= 1 << (j % 64);
            }
        }
    }
    pub fn generalized(&mut self, j: usize, old: Pattern<W>) {
        let new = self.rules[j].cond;
        self.rules[j].cond = old;
        self.toggle(j, old.mask.minus(new.mask));
        self.rules[j].cond = new;
    }
    pub fn insert(&mut self, r: Rule<W>) -> usize {
        assert_ne!(r.id, 0);
        let j = if let Some(j) = self.free.pop() {
            self.rules[j] = r;
            j
        } else {
            let j = self.rules.len();
            if j.is_multiple_of(64) {
                self.live.push(0);
                for e in &mut self.exclude {
                    e.push(0)
                }
            }
            self.rules.push(r);
            j
        };
        self.live[j / 64] |= 1 << (j % 64);
        self.toggle(j, r.cond.mask);
        j
    }
    pub fn remove(&mut self, j: usize) {
        self.toggle(j, self.rules[j].cond.mask);
        self.live[j / 64] &= !(1 << (j % 64));
        self.rules[j].id = 0;
        self.free.push(j);
    }
    pub fn matches(&mut self, input: Bits<W>, out: &mut Vec<usize>) {
        if self.free.len() > self.len().max(512) {
            let mut fresh = Self::new(self.exclude.len() / 2);
            for &r in &self.rules {
                if r.id != 0 {
                    fresh.insert(r);
                }
            }
            *self = fresh;
        }
        self.scratch.clone_from(&self.live);
        for (i, pair) in self.exclude.chunks_exact(2).enumerate() {
            let rejected = &pair[usize::from(input.get(i))];
            for (v, &reject) in self.scratch.iter_mut().zip(rejected) {
                *v &= !reject
            }
        }
        out.clear();
        for (w, &val) in self.scratch.iter().enumerate() {
            let mut v = val;
            while v != 0 {
                out.push(w * 64 + v.trailing_zeros() as usize);
                v &= v - 1;
            }
        }
        out.sort_unstable_by_key(|&j| self.rules[j].id);
    }
}
