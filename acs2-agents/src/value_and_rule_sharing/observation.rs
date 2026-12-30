use super::*;
use acs2_core::{representation::classifier::Classifier, support::rng::shuffle};

type Observation = [Symbol; 8];

#[derive(Default)]
pub(super) struct ObservationValues {
    ids: BTreeMap<Observation, u32>,
    rows: Vec<SparseValues>,
    pub(super) cpu: f64,
}

impl ObservationValues {
    pub(super) fn insert(&mut self, parent: Option<usize>) {
        self.rows
            .push(parent.map_or_else(SparseValues::default, |i| self.rows[i].clone()));
    }

    pub(super) fn remove(&mut self, i: usize) {
        self.rows.remove(i);
    }

    fn key(p: &State) -> Observation {
        Layout::split(p).0.symbols
    }

    pub(super) fn read(&self, i: usize, p: &State) -> f64 {
        self.rows[i].read(self.ids.get(&Self::key(p)).copied())
    }

    pub(super) fn update(
        &mut self,
        population: &Population<10>,
        config: &Configuration,
        s: &Step,
        set: &[usize],
        next: &[usize],
    ) {
        let start = cpu_seconds();
        let next_id = self.ids.get(&Self::key(&s.next_state)).copied();
        let boot = if s.done {
            0.
        } else {
            bootstrap_with(population, next.iter().copied(), |i| {
                self.rows[i].read(next_id)
            })
        };
        let count = u32::try_from(self.ids.len()).unwrap();
        let id = *self.ids.entry(Self::key(&s.state)).or_insert(count);
        for &i in set {
            let r = self.rows[i].entry(id);
            *r += config.beta * (s.reward + config.gamma * boot - *r);
        }
        self.cpu += cpu_seconds() - start;
    }
}

#[derive(Default)]
pub struct RuleChoice {
    candidates: Vec<(usize, f64)>,
    pub scores: [Option<f64>; 8],
    pub ties: [usize; 8],
    pub goal_ties: [usize; 8],
}

impl RuleChoice {
    pub(super) fn add<const N: usize>(&mut self, rule: &Classifier<N>, r: f64, goal: bool) {
        if !rule.does_anticipate_change() {
            return;
        }
        let action = rule.action.unwrap();
        let score = rule.q * r * f64::from(rule.num);
        self.candidates.push((action, score));
        if self.scores[action].is_none_or(|old| score > old) {
            self.scores[action] = Some(score);
            self.ties[action] = 1;
            self.goal_ties[action] = usize::from(goal);
        } else if self.scores[action] == Some(score) {
            self.ties[action] += 1;
            self.goal_ties[action] += usize::from(goal);
        }
    }

    pub fn choose(&self, rng: &mut dyn RandomSource) -> usize {
        if self.candidates.is_empty() {
            return rng.gen_range(8);
        }
        let mut order: Vec<_> = (0..self.candidates.len()).collect();
        shuffle(&mut order, rng);
        self.candidates[*order
            .iter()
            .max_by(|&&i, &&j| {
                self.candidates[i]
                    .1
                    .partial_cmp(&self.candidates[j].1)
                    .unwrap()
            })
            .unwrap()]
        .0
    }
}

impl<R: RandomSource> Agent<R> {
    pub fn observation_store(&self) -> (usize, usize, f64) {
        let values = self.observation.as_ref().unwrap();
        let pairs = values.rows.iter().map(|r| r.0.len()).sum::<usize>();
        (
            pairs,
            values.rows.len() * size_of::<SparseValues>()
                + pairs * size_of::<(u32, f64)>()
                + values.ids.len() * (size_of::<Observation>() + size_of::<u32>()),
            values.cpu,
        )
    }

    pub fn check_fixed_observation(&self, goal: &Goal<2>) {
        let values = self.observation.as_ref().unwrap();
        assert_eq!(self.goals.goals(), &[*goal]);
        assert_eq!(self.ids.len(), values.ids.len());
        for (p, id) in &self.ids {
            assert_eq!(
                values.ids.get(&ObservationValues::key(&State::new(*p))),
                Some(id)
            );
        }
        assert_eq!(self.extra.len(), values.rows.len());
        for (old, new) in self.extra.iter().zip(&values.rows) {
            assert_eq!(old.values.0.len(), new.0.len());
            for (&(i, a), &(j, b)) in old.values.0.iter().zip(&new.0) {
                assert_eq!((i, a.to_bits()), (j, b.to_bits()));
            }
        }
    }
}

#[cfg(test)]
impl ObservationValues {
    pub(super) fn seed_fixture(&mut self, p: [State; 2], entries: [(u32, f64); 2]) {
        self.ids.insert(Self::key(&p[0]), 0);
        self.ids.insert(Self::key(&p[1]), 1);
        self.rows.push(SparseValues(entries.into()));
    }
}
