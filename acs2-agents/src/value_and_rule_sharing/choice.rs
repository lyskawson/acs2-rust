use super::*;
use acs2_core::support::rng::shuffle;

pub struct Decision {
    pub scores: [[Option<f64>; 8]; 5],
    pub ties: [[usize; 8]; 3],
    pub predictions: [Option<(f64, State)>; 8],
    candidates: Vec<(usize, [f64; 3])>,
    pub observation: Option<RuleChoice>,
    pub goal_ties: [[usize; 8]; 3],
}

impl Decision {
    pub fn choose(&self, which: usize, rng: &mut dyn RandomSource) -> usize {
        if which >= 3 {
            return crate::acs_svl::greedy(&self.scores[which], rng).0;
        }
        if self.candidates.is_empty() {
            return rng.gen_range(8);
        }
        let mut order: Vec<_> = (0..self.candidates.len()).collect();
        shuffle(&mut order, rng);
        let best = order
            .into_iter()
            .max_by(|&i, &j| {
                self.candidates[i].1[which]
                    .partial_cmp(&self.candidates[j].1[which])
                    .unwrap()
            })
            .unwrap();
        self.candidates[best].0
    }
}

impl<R: RandomSource> Agent<R> {
    pub fn value(&self, p: &State) -> f64 {
        self.list.get(&p.symbols).copied().unwrap_or_default()
    }
    pub fn q(&self, p: &State) -> [f64; 8] {
        self.table.get(&p.symbols).copied().unwrap_or_default()
    }
    pub(crate) fn predict(&self, p: &State, matched: &[usize]) -> [Option<(f64, State)>; 8] {
        let mut winners = [None; 8];
        for &i in matched {
            let c = self.population.get(i);
            let a = c.action.unwrap();
            if winners[a].is_none_or(|j| c.q > self.population.get(j).q) {
                winners[a] = Some(i);
            }
        }
        winners.map(|i| {
            i.map(|i| {
                let c = self.population.get(i);
                let next = State::new(std::array::from_fn(|j| {
                    let s = c.effect.get(j);
                    if s.is_wildcard() {
                        p.get(j)
                    } else {
                        s
                    }
                }));
                (c.q, next)
            })
        })
    }
    pub fn decision(&self, p: &State) -> Decision {
        let matched = self.population.form_match_set(p);
        let predictions = self.predict(p, &matched);
        let mut d = Decision {
            scores: [[None; 8]; 5],
            ties: [[0; 8]; 3],
            predictions,
            candidates: vec![],
            observation: self.observation.as_ref().map(|_| RuleChoice::default()),
            goal_ties: [[0; 8]; 3],
        };
        d.scores[3] = predictions.map(|x| x.map(|(_, p)| self.value(&p)));
        d.scores[4] = self.q(p).map(Some);
        let g = Layout::split(p).1;
        let id = self.ids.get(&p.symbols).copied();
        for i in matched {
            let c = self.population.get(i);
            if !c.does_anticipate_change() {
                continue;
            }
            let a = c.action.unwrap();
            let scores = [
                self.shared(i),
                self.goals.entry(i, &g).r,
                self.extra[i].values.read(id),
            ]
            .map(|r| c.q * r * f64::from(c.num));
            d.candidates.push((a, scores));
            let names_goal = self.observation.is_some()
                && Layout::goal_positions().any(|j| !c.condition.get(j).is_wildcard());
            if let Some(choice) = &mut d.observation {
                choice.add(c, self.observation.as_ref().unwrap().read(i, p), names_goal);
            }
            for (v, x) in scores.into_iter().enumerate() {
                if d.scores[v][a].is_none_or(|old| x > old) {
                    d.scores[v][a] = Some(x);
                    d.ties[v][a] = 1;
                    d.goal_ties[v][a] = usize::from(names_goal);
                } else if d.scores[v][a] == Some(x) {
                    d.ties[v][a] += 1;
                    d.goal_ties[v][a] += usize::from(names_goal);
                }
            }
        }
        d
    }
}
