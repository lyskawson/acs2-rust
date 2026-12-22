use std::mem::size_of;

use acs2_core::learning::replay::ReplaySample;
use acs2_core::ports::goal::{Goal, GoalLayout};
use acs2_core::representation::population::{ClassifierRef, Population};
use acs2_core::support::config::Configuration;
use acs2_core::support::rng::{shuffle, RandomSource};
use acs2_trajectory::SampleOrigin;

pub(crate) mod learning;

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalValue {
    pub r: f64,
    pub ir: f64,
    pub updated: bool,
}

impl GoalValue {
    pub(crate) fn update(&mut self, beta: f64, reward: f64, discounted_reward: f64) {
        self.r += beta * (discounted_reward - self.r);
        self.ir += beta * (reward - self.ir);
        self.updated = true;
    }
}

pub(crate) fn bootstrap_with<const M: usize>(
    population: &Population<M>,
    matched: impl Iterator<Item = ClassifierRef>,
    reward: impl Fn(ClassifierRef) -> f64,
) -> f64 {
    matched
        .filter(|&reference| population.get(reference).does_anticipate_change())
        .map(|reference| population.get(reference).q * reward(reference))
        .fold(0.0, f64::max)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewardUpdates {
    pub original: u64,
    pub relabeled: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PerGoalRewards<const G: usize> {
    goals: Vec<Goal<G>>,
    pub(crate) entries: Vec<Vec<GoalValue>>,
    updates: RewardUpdates,
}

impl<const G: usize> PerGoalRewards<G> {
    pub fn new(goals: &[Goal<G>], config: &Configuration, general_classifiers: usize) -> Self {
        assert!(!config.do_ga, "per-goal reward agents require GA disabled");
        let mut ordered = goals.to_vec();
        ordered.sort_unstable();
        ordered.dedup();
        assert!(
            !ordered.is_empty(),
            "per-goal rewards require a finite goal set"
        );
        assert_eq!(
            ordered.len(),
            goals.len(),
            "per-goal reward goals must be unique"
        );
        let mut result = Self {
            goals: ordered,
            entries: Vec::new(),
            updates: RewardUpdates::default(),
        };
        result.initialize_general(general_classifiers, config);
        result
    }

    pub fn goals(&self) -> &[Goal<G>] {
        &self.goals
    }

    pub fn entry(&self, classifier: ClassifierRef, goal: &Goal<G>) -> &GoalValue {
        &self.entries[classifier][self.goal_index(goal)]
    }

    pub fn entry_mut(&mut self, classifier: ClassifierRef, goal: &Goal<G>) -> &mut GoalValue {
        let index = self.goal_index(goal);
        &mut self.entries[classifier][index]
    }

    pub fn existing_pairs(&self) -> usize {
        self.entries.len() * self.goals.len()
    }

    pub fn updated_entries(&self) -> usize {
        self.entries
            .iter()
            .flatten()
            .filter(|entry| entry.updated)
            .count()
    }

    pub fn updates(&self) -> RewardUpdates {
        self.updates
    }

    pub fn logical_bytes(&self) -> usize {
        self.goals.len() * size_of::<Goal<G>>()
            + self.entries.len() * size_of::<Vec<GoalValue>>()
            + self.existing_pairs() * size_of::<GoalValue>()
    }

    pub(crate) fn initialize_general(&mut self, classifiers: usize, config: &Configuration) {
        assert_eq!(self.updates, RewardUpdates::default());
        self.entries = vec![self.start_values(config.initial_r, config.initial_ir); classifiers];
    }

    pub(crate) fn start_values(&self, r: f64, ir: f64) -> Vec<GoalValue> {
        vec![
            GoalValue {
                r,
                ir,
                updated: false
            };
            self.goals.len()
        ]
    }

    pub(crate) fn goal_index(&self, goal: &Goal<G>) -> usize {
        self.goals
            .binary_search(goal)
            .expect("unregistered per-goal reward goal")
    }

    pub(crate) fn value_at(&self, classifier: ClassifierRef, goal_index: usize) -> GoalValue {
        self.entries[classifier][goal_index]
    }

    pub fn bootstrap<const M: usize>(
        &self,
        population: &Population<M>,
        matched: &[ClassifierRef],
        goal: &Goal<G>,
    ) -> f64 {
        let index = self.goal_index(goal);
        bootstrap_with(population, matched.iter().copied(), |reference| {
            self.entries[reference][index].r
        })
    }

    pub fn best_action<const M: usize>(
        &self,
        population: &Population<M>,
        matched: &[ClassifierRef],
        goal: &Goal<G>,
        actions: usize,
        rng: &mut dyn RandomSource,
    ) -> usize {
        let index = self.goal_index(goal);
        let mut anticipating: Vec<_> = matched
            .iter()
            .copied()
            .filter(|&reference| population.get(reference).does_anticipate_change())
            .collect();
        if anticipating.is_empty() {
            return rng.gen_range(actions);
        }
        shuffle(&mut anticipating, rng);
        let score = |reference| {
            let classifier = population.get(reference);
            classifier.q * self.entries[reference][index].r * f64::from(classifier.num)
        };
        let best = anticipating
            .into_iter()
            .max_by(|&left, &right| score(left).partial_cmp(&score(right)).unwrap())
            .unwrap();
        population.get(best).action.unwrap()
    }

    pub(crate) fn learn<const S: usize, const M: usize>(
        &mut self,
        population: &mut Population<M>,
        config: &Configuration,
        drawn: &acs2_trajectory::DrawnSample<G, M>,
        time: u64,
        rng: &mut dyn RandomSource,
    ) -> learning::AlpOutcomes {
        let sample = &drawn.scored.sample;
        assert_eq!(GoalLayout::<S, G, M>::split(&sample.state).1, drawn.goal);
        assert_eq!(GoalLayout::<S, G, M>::split(&sample.next_state).1, drawn.goal);
        self.goal_index(&drawn.goal);
        let (sets, outcomes) = self.learn_alp(population, config, sample, time, rng);
        self.learn_rl(population, config, drawn, &sets.action_set);
        outcomes
    }

    pub(crate) fn learn_alp<const M: usize>(
        &mut self,
        population: &mut Population<M>,
        config: &Configuration,
        sample: &ReplaySample<M>,
        time: u64,
        rng: &mut dyn RandomSource,
    ) -> (learning::AlpSets, learning::AlpOutcomes) {
        assert!(!config.do_ga, "per-goal reward agents require GA disabled");
        assert_eq!(self.entries.len(), population.len());
        let matched = population.form_match_set(&sample.state);
        let mut sets = learning::AlpSets {
            action_set: population.form_action_set(&matched, sample.action),
            next_matched: population.form_match_set(&sample.next_state),
        };
        let outcomes = learning::apply_alp(self, population, &mut sets, sample, time, config, rng);
        (sets, outcomes)
    }

    pub(crate) fn learn_values_only<const M: usize>(
        &mut self,
        population: &Population<M>,
        config: &Configuration,
        drawn: &acs2_trajectory::DrawnSample<G, M>,
    ) -> bool {
        let sample = &drawn.scored.sample;
        let matched = population.form_match_set(&sample.state);
        let action_set = population.form_action_set(&matched, sample.action);
        self.learn_rl(population, config, drawn, &action_set);
        action_set.is_empty()
    }

    fn learn_rl<const M: usize>(
        &mut self,
        population: &Population<M>,
        config: &Configuration,
        drawn: &acs2_trajectory::DrawnSample<G, M>,
        action_set: &[ClassifierRef],
    ) {
        let sample = &drawn.scored.sample;
        let next_matched = population.form_match_set(&sample.next_state);
        let bootstrap = if sample.done {
            0.0
        } else {
            self.bootstrap(population, &next_matched, &drawn.goal)
        };
        self.update_values(config, action_set, &drawn.goal,
            sample.reward, bootstrap, drawn.provenance.origin);
    }

    pub(crate) fn update_values(
        &mut self, config: &Configuration, action_set: &[ClassifierRef], goal: &Goal<G>,
        reward: f64, bootstrap: f64, origin: SampleOrigin,
    ) {
        let goal = self.goal_index(goal);
        let discounted_reward = reward + config.gamma * bootstrap;
        for &reference in action_set {
            let entry = &mut self.entries[reference][goal];
            entry.update(config.beta, reward, discounted_reward);
            match origin {
                SampleOrigin::Original => self.updates.original += 1,
                SampleOrigin::Relabeled => self.updates.relabeled += 1,
            }
        }
    }
}
