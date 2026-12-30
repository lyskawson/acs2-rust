use super::*;
use crate::per_goal_reward::GoalValue;
use acs2_core::{
    learning::alp::{add_classifier, cover, expected_case, unexpected_case},
    representation::{classifier::Classifier, population::remap_after_removal},
    support::knowledge::Transition,
};

struct NoAlpDraws;

impl RandomSource for NoAlpDraws {
    fn gen_bool(&mut self, _: f64) -> bool {
        panic!("exact rule ALP requested randomness")
    }
    fn gen_range(&mut self, _: usize) -> usize {
        panic!("exact rule ALP requested randomness")
    }
    fn gen_unit(&mut self) -> f64 {
        panic!("exact rule ALP requested randomness")
    }
}

struct Bucket<const N: usize> {
    population: Population<N>,
    values: Vec<Vec<GoalValue>>,
}

impl<const N: usize> Default for Bucket<N> {
    fn default() -> Self {
        Self {
            population: Population::new(),
            values: Vec::new(),
        }
    }
}

impl<const N: usize> Bucket<N> {
    fn value(&self, index: usize, goal: Option<usize>) -> f64 {
        goal.map_or_else(|| self.population.get(index).r, |g| self.values[index][g].r)
    }

    fn alp(
        &mut self,
        s: &ReplaySample<N>,
        time: u64,
        config: &Configuration,
        goals: usize,
    ) -> Vec<usize> {
        let mut action_set: Vec<_> = self
            .population
            .classifiers()
            .iter()
            .enumerate()
            .filter_map(|(i, c)| (c.action == Some(s.action)).then_some(i))
            .collect();
        let mut children = Vec::new();
        let mut parents = Vec::new();
        let mut victims = Vec::new();
        let mut any_expected = false;
        for &i in &action_set {
            let rule = self.population.get_mut(i);
            rule.increase_experience();
            rule.update_application_average(time, config.beta);
            let child = if rule.does_anticipate_correctly(&s.state, &s.next_state) {
                any_expected = true;
                expected_case(rule, &s.state, time, config, &mut NoAlpDraws)
            } else {
                let child = unexpected_case(rule, &s.state, &s.next_state, time, config);
                if rule.is_inadequate(config.theta_i) {
                    victims.push(i);
                }
                child
            };
            if let Some(mut child) = child {
                child.tga = time;
                add_classifier(
                    child,
                    &mut self.population,
                    &action_set,
                    &mut children,
                    config,
                );
                if children.len() > parents.len() {
                    parents.push(Some(i));
                }
            }
        }
        if !any_expected {
            let mut covered = cover(&s.state, s.action, &s.next_state, time, config);
            covered.condition.symbols = s.state.symbols;
            add_classifier(
                covered,
                &mut self.population,
                &action_set,
                &mut children,
                config,
            );
            if children.len() > parents.len() {
                parents.push(None);
            }
        }
        assert_eq!(children.len(), parents.len());
        for (child, parent) in children.into_iter().zip(parents) {
            assert_eq!(child.condition.symbols, s.state.symbols);
            assert!(!child.is_marked());
            if goals != 0 {
                let mut values = parent.map_or_else(
                    || {
                        vec![
                            GoalValue {
                                r: 0.,
                                ir: config.initial_ir,
                                updated: false
                            };
                            goals
                        ]
                    },
                    |i| self.values[i].clone(),
                );
                for value in &mut values {
                    value.updated = false;
                }
                self.values.push(values);
            }
            action_set.push(self.population.insert(child));
        }
        remap_after_removal(&mut action_set, &victims);
        self.population.remove_many(&victims);
        if goals != 0 {
            for i in victims.into_iter().rev() {
                self.values.remove(i);
            }
            assert_eq!(self.values.len(), self.population.len());
        }
        action_set
    }

    fn choice(&self, goal: Option<usize>) -> RuleChoice {
        let mut choice = RuleChoice::default();
        for (i, c) in self.population.classifiers().iter().enumerate() {
            choice.add(c, self.value(i, goal), false);
        }
        choice
    }
}

struct PopulationByCondition<const N: usize> {
    buckets: BTreeMap<[Symbol; N], Bucket<N>>,
    cpu: f64,
}

impl<const N: usize> Default for PopulationByCondition<N> {
    fn default() -> Self {
        Self {
            buckets: BTreeMap::new(),
            cpu: 0.,
        }
    }
}

impl<const N: usize> PopulationByCondition<N> {
    fn learn(
        &mut self,
        s: &ReplaySample<N>,
        time: u64,
        config: &Configuration,
        goal: Option<usize>,
        goals: usize,
        table_check: bool,
    ) {
        let start = cpu_seconds();
        let current = self.buckets.entry(s.state.symbols).or_default();
        let action_set = current.alp(s, time, config, goals);
        if table_check {
            assert_eq!(action_set.len(), 1);
            current.population.get_mut(action_set[0]).q = 1.;
        }
        let bootstrap = if s.done {
            0.
        } else {
            self.buckets.get(&s.next_state.symbols).map_or(0., |next| {
                next.population
                    .classifiers()
                    .iter()
                    .enumerate()
                    .filter(|(_, rule)| table_check || rule.does_anticipate_change())
                    .map(|(i, rule)| rule.q * next.value(i, goal))
                    .fold(0., f64::max)
            })
        };
        let current = self.buckets.get_mut(&s.state.symbols).unwrap();
        if let Some(goal) = goal {
            let discounted = s.reward + config.gamma * bootstrap;
            for i in action_set {
                current.values[i][goal].update(config.beta, s.reward, discounted);
            }
        } else {
            apply_reinforcement_learning(
                &mut current.population,
                &action_set,
                s.reward,
                bootstrap,
                config.beta,
                config.gamma,
            );
        }
        self.cpu += cpu_seconds() - start;
    }

    fn choice(&self, state: &Perception<N>, goal: Option<usize>) -> RuleChoice {
        self.buckets
            .get(&state.symbols)
            .map_or_else(RuleChoice::default, |b| b.choice(goal))
    }

    fn rules(&self) -> impl Iterator<Item = &Classifier<N>> {
        self.buckets
            .values()
            .flat_map(|b| b.population.classifiers())
    }

    fn measures(
        &self,
        theta_r: f64,
        transitions: impl Iterator<Item = Transition<N>>,
    ) -> ModelMeasures {
        let mut total = 0;
        let mut correct = 0;
        for t in transitions {
            total += 1;
            if self.buckets.get(&t.p0.symbols).is_some_and(|b| {
                b.population.classifiers().iter().any(|c| {
                    c.action == Some(t.action)
                        && c.is_reliable(theta_r)
                        && c.does_anticipate_correctly(&t.p0, &t.p1)
                })
            }) {
                correct += 1;
            }
        }
        ModelMeasures {
            rules: self.rules().count(),
            reliable: self.rules().filter(|c| c.is_reliable(theta_r)).count(),
            knowledge: if total == 0 {
                0.
            } else {
                correct as f64 / total as f64
            },
        }
    }
}

pub struct ModelMeasures {
    pub rules: usize,
    pub reliable: usize,
    pub knowledge: f64,
}

struct TableCheck {
    population: PopulationByCondition<10>,
    steps: u64,
}

impl TableCheck {
    fn check(&self, state: &State, action: usize, expected: f64) {
        let value = self
            .population
            .buckets
            .get(&state.symbols)
            .and_then(|b| {
                b.population
                    .classifiers()
                    .iter()
                    .find(|c| c.action == Some(action))
            })
            .map_or(0., |c| c.r);
        assert_eq!(
            value.to_bits(),
            expected.to_bits(),
            "table {state:?} {action}"
        );
    }
}

pub struct ExactRules {
    config: Configuration,
    goals: Vec<Goal<2>>,
    condition: PopulationByCondition<10>,
    observation: PopulationByCondition<8>,
    table_check: Option<TableCheck>,
}

impl ExactRules {
    pub(super) fn new(config: Configuration, goals: &[Goal<2>], table_check: bool) -> Self {
        assert!(!config.do_ga && !config.do_pee);
        let mut goals = goals.to_vec();
        goals.sort_unstable();
        Self {
            condition: PopulationByCondition::default(),
            observation: PopulationByCondition::default(),
            config,
            goals,
            table_check: table_check.then(|| TableCheck {
                population: PopulationByCondition::default(),
                steps: 0,
            }),
        }
    }

    fn goal_index(&self, goal: &Goal<2>) -> usize {
        self.goals.binary_search(goal).unwrap()
    }

    pub(super) fn learn(&mut self, s: &Step, time: u64) {
        self.condition.learn(s, time, &self.config, None, 0, false);
        let (state, goal) = Layout::split(&s.state);
        let (next_state, next_goal) = Layout::split(&s.next_state);
        assert_eq!(goal, next_goal);
        let obs_step = ReplaySample {
            state,
            next_state,
            action: s.action,
            reward: s.reward,
            done: s.done,
        };
        let index = self.goal_index(&goal);
        self.observation.learn(
            &obs_step,
            time,
            &self.config,
            Some(index),
            self.goals.len(),
            false,
        );
        if let Some(table_check) = &mut self.table_check {
            table_check
                .population
                .learn(s, time, &self.config, None, 0, true);
            table_check.steps += 1;
        }
    }

    pub fn choices(&self, p: &State) -> [RuleChoice; 2] {
        let (obs, goal) = Layout::split(p);
        [
            self.condition.choice(p, None),
            self.observation.choice(&obs, Some(self.goal_index(&goal))),
        ]
    }

    pub fn stores(&self) -> [(usize, usize, f64); 2] {
        let single = self.condition.rules().count();
        let obs_rules = self.observation.rules().count();
        let many = obs_rules * self.goals.len();
        [
            (single, single * size_of::<f64>(), self.condition.cpu),
            (
                many,
                many * size_of::<GoalValue>()
                    + obs_rules * size_of::<Vec<GoalValue>>()
                    + self.goals.len() * size_of::<Goal<2>>(),
                self.observation.cpu,
            ),
        ]
    }

    pub fn measures(&self, transitions: &[Transition<10>]) -> [ModelMeasures; 2] {
        [
            self.condition.measures(
                self.config.theta_r,
                transitions
                    .iter()
                    .map(|t| Transition::new(t.p0, t.action, t.p1)),
            ),
            self.observation.measures(
                self.config.theta_r,
                transitions.iter().map(|t| {
                    Transition::new(Layout::split(&t.p0).0, t.action, Layout::split(&t.p1).0)
                }),
            ),
        ]
    }

    pub fn check_fixed_goal(&self, goal: &Goal<2>) {
        assert_eq!(self.goals, [*goal]);
        assert_eq!(self.condition.buckets.len(), self.observation.buckets.len());
        for (key, a) in &self.condition.buckets {
            let (o, g) = Layout::split(&State::new(*key));
            assert_eq!(g, *goal);
            let b = &self.observation.buckets[&o.symbols];
            assert_eq!(a.population.len(), b.population.len());
            for (i, (x, y)) in a
                .population
                .classifiers()
                .iter()
                .zip(b.population.classifiers())
                .enumerate()
            {
                assert_eq!(&x.condition.symbols[..8], &y.condition.symbols);
                assert_eq!(&x.condition.symbols[8..], &goal.symbols);
                assert_eq!(&x.effect.symbols[..8], &y.effect.symbols);
                assert!(x.effect.symbols[8..].iter().all(|s| s.is_wildcard()));
                assert_eq!(&x.mark.attributes[..8], &y.mark.attributes);
                assert!(x.mark.attributes[8..].iter().all(|m| m.is_empty()));
                assert_eq!(
                    (x.action, x.exp, x.num, x.talp, x.tga, x.ee),
                    (y.action, y.exp, y.num, y.talp, y.tga, y.ee)
                );
                assert_eq!(
                    [x.q, x.r, x.ir, x.tav].map(f64::to_bits),
                    [y.q, b.values[i][0].r, b.values[i][0].ir, y.tav].map(f64::to_bits)
                );
            }
        }
    }
}

impl<R: RandomSource> Agent<R> {
    pub fn check_table(&self) -> Option<u64> {
        let oracle = self.exact.as_ref()?.table_check.as_ref()?;
        for (key, values) in &self.table {
            for (a, value) in values.iter().enumerate() {
                oracle.check(&State::new(*key), a, *value);
            }
        }
        Some(oracle.steps)
    }

    pub(super) fn check_table_step(&self, s: &Step) {
        if let Some(oracle) = self.exact.as_ref().and_then(|e| e.table_check.as_ref()) {
            oracle.check(&s.state, s.action, self.q(&s.state)[s.action]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{g, p, step};
    use super::*;
    use acs2_core::support::rng::ChaChaRandomSource;

    fn fixture(goal_values: bool) -> usize {
        if goal_values {
            2
        } else {
            0
        }
    }

    fn lifecycle<const N: usize>(s: ReplaySample<N>, goal_values: bool) {
        let config = Configuration::default_protocol();
        let goals = fixture(goal_values);
        let goal = goal_values.then_some(0);
        let mut model = PopulationByCondition::default();
        let blocked = ReplaySample {
            next_state: s.state,
            reward: 800.,
            done: true,
            ..s
        };
        let other_action = ReplaySample {
            action: 3,
            reward: 1800.,
            done: true,
            ..s
        };
        let next_action = ReplaySample {
            state: s.next_state,
            next_state: s.state,
            reward: 400.,
            done: true,
            action: 5,
        };
        model.learn(&blocked, 1, &config, goal, goals, false);
        model.learn(&other_action, 2, &config, goal, goals, false);
        model.learn(&next_action, 3, &config, goal, goals, false);
        let bucket = &model.buckets[&s.state.symbols];
        assert_eq!(bucket.value(0, goal), 40.);
        assert_eq!(bucket.value(1, goal), 90.);
        assert_eq!(bucket.population.get(0).condition.symbols, s.state.symbols);
        assert!(!bucket.population.get(0).does_anticipate_change());

        model.learn(&s, 4, &config, goal, goals, false);
        let bucket = &model.buckets[&s.state.symbols];
        let first = 40. + 0.05 * (s.reward + 0.95 * 0.5 * 20. - 40.);
        assert_eq!(bucket.population.len(), 3);
        assert_eq!(bucket.value(2, goal), first);
        assert_eq!(bucket.population.get(2).exp, 1);
        assert_eq!(bucket.population.get(2).effect.symbols, {
            std::array::from_fn(|i| {
                if i == 0 {
                    s.next_state.symbols[0]
                } else {
                    Symbol::Wildcard
                }
            })
        });
        assert!(!bucket.population.get(0).is_marked());
        assert!(!bucket.population.get(2).is_marked());

        let bucket = model.buckets.get_mut(&s.state.symbols).unwrap();
        bucket.population.get_mut(0).q = 0.101;
        match goal {
            Some(g) => bucket.values[0][g].r = 400.,
            None => bucket.population.get_mut(0).r = 400.,
        }
        let terminal = ReplaySample { done: true, ..s };
        model.learn(&terminal, 5, &config, goal, goals, false);
        let bucket = &model.buckets[&s.state.symbols];
        assert_eq!(bucket.population.len(), 2);
        assert_eq!(bucket.population.get(0).action, Some(3));
        assert_eq!(bucket.value(0, goal), 90.);
        assert_eq!(bucket.value(1, goal), first + 0.05 * (s.reward - first));
        assert!(bucket.population.get(1).q > 0.525);
        assert!(bucket
            .population
            .classifiers()
            .iter()
            .all(|c| { c.condition.symbols == s.state.symbols && !c.is_marked() }));
        if goal_values {
            assert_eq!(bucket.value(1, Some(1)), 0.);
            let expected = model.buckets[&s.next_state.symbols].population.get(0).q;
            let alt_next = ReplaySample {
                reward: 1200.,
                ..next_action
            };
            model.learn(&alt_next, 6, &config, Some(1), goals, false);
            let alternate_goal = ReplaySample { reward: 260., ..s };
            model.learn(&alternate_goal, 7, &config, Some(1), goals, false);
            let bucket = &model.buckets[&s.state.symbols];
            assert_eq!(bucket.value(1, Some(0)), first + 0.05 * (s.reward - first));
            let updated_quality = expected + 0.05 * (1. - expected);
            assert_eq!(
                bucket.value(1, Some(1)),
                0.05 * (260. + 0.95 * (updated_quality * 60.))
            );
        }
    }

    #[test]
    fn exact_populations_cover_copy_absorb_and_remap_after_removal() {
        let s = step(false);
        lifecycle(s, false);
        lifecycle(
            ReplaySample {
                state: Layout::split(&s.state).0,
                next_state: Layout::split(&s.next_state).0,
                action: s.action,
                reward: s.reward,
                done: s.done,
            },
            true,
        );
    }

    #[test]
    fn aliased_outcomes_and_fixed_goal_agree_for_both_populations() {
        let config = Configuration::default_protocol();
        let mut exact = ExactRules::new(config, &[g(1)], false);
        let s = step(false);
        let outcomes = [
            ReplaySample {
                next_state: s.state,
                ..s
            },
            s,
        ];
        for i in 0..120 {
            exact.learn(&outcomes[i % 2], i as u64);
            exact.check_fixed_goal(&g(1));
            if i > 0 {
                let [a, b] = exact.choices(&s.state);
                assert_eq!((a.scores, a.ties), (b.scores, b.ties));
                let a = &exact.condition.buckets[&s.state.symbols].population;
                let b = &exact.observation.buckets[&Layout::split(&s.state).0.symbols].population;
                assert_eq!(a.len(), 2);
                assert_eq!(b.len(), 2);
                assert!(outcomes.iter().all(|out| a
                    .classifiers()
                    .iter()
                    .any(|c| c.does_anticipate_correctly(&out.state, &out.next_state))));
            }
        }
        let [a, b] = exact.choices(&s.state);
        for seed in 0..16 {
            let mut x = ChaChaRandomSource::from_seed(seed);
            let mut y = ChaChaRandomSource::from_seed(seed);
            assert_eq!(a.choose(&mut x), b.choose(&mut y));
            assert_eq!(x.capture_state(), y.capture_state());
        }
    }

    #[test]
    fn deterministic_rules_equal_table_in_bits_with_unit_quality_and_all_effects() {
        let g1 = g(1);
        let g2 = g(2);
        let mut m = Agent::new(
            Arm::Shared,
            Configuration::default_protocol(),
            &[g1, g2],
            ChaChaRandomSource::from_seed(3),
            true,
            true,
        );
        let mut expected = [[[0.0f64; 8]; 2]; 2];
        for i in 0..128 {
            let g = i % 2;
            let source = (i / 2) % 2;
            let a = (i / 4) % 8;
            let dest = if a == 2 { 1 - source } else { source };
            let terminal = a == 2 && dest == g;
            let s = ReplaySample {
                state: p(source as u8, g as u8 + 1),
                next_state: p(dest as u8, g as u8 + 1),
                action: a,
                reward: if terminal { 100. } else { 4. },
                done: terminal,
            };
            let bootstrap = if terminal {
                0.
            } else {
                expected[g][dest].into_iter().fold(0., f64::max)
            };
            let entry = &mut expected[g][source][a];
            *entry += 0.05 * (s.reward + 0.95 * bootstrap - *entry);
            m.update(&s, &[], &[]);
            assert_eq!(
                m.q(&s.state).map(f64::to_bits),
                expected[g][source].map(f64::to_bits)
            );
            m.exact.as_mut().unwrap().learn(&s, i as u64);
            m.check_table_step(&s);
            assert_eq!(m.check_table(), Some(i as u64 + 1));
        }
        let exact = m.exact.as_ref().unwrap();
        assert!(exact.condition.rules().any(|rule| {
            let p = State::new(rule.condition.symbols);
            let r = m.q(&p)[rule.action.unwrap()];
            rule.r.to_bits() != r.to_bits() && !rule.does_anticipate_change()
        }));
    }
}
