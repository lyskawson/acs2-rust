use crate::episodic_replay::ReplayEnvironment;
use acs2_core::ports::goal::{Goal, GoalLayout};
use acs2_core::representation::{perception::Perception, symbol::Symbol};
use acs2_core::support::{config::Configuration, rng::RandomSource};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parameters {
    pub alpha: f64,
    pub all_goals: bool,
}

#[derive(Default, Debug, PartialEq)]
pub(crate) struct Row {
    pub(crate) q: [f64; 8],
    updated: u8,
}

impl Row {
    fn maximum(&self) -> f64 {
        self.q.into_iter().reduce(f64::max).unwrap()
    }
    fn greedy(&self, rng: &mut dyn RandomSource) -> (usize, f64) {
        let max = self.maximum();
        let mut tied = [0; 8];
        let mut count = 0;
        for (action, &value) in self.q.iter().enumerate() {
            if value == max {
                tied[count] = action;
                count += 1;
            }
        }
        (tied[rng.gen_range(count)], max)
    }
}

pub struct Agent<const S: usize, const G: usize, const M: usize, R> {
    config: Configuration,
    parameters: Parameters,
    rng: R,
    goals: Vec<Goal<G>>,
    pub(crate) observations: BTreeMap<[Symbol; S], usize>,
    pub(crate) rows: Vec<Row>,
    updates: u64,
}

impl<const S: usize, const G: usize, const M: usize, R: RandomSource> Agent<S, G, M, R> {
    pub fn new(config: Configuration, parameters: Parameters, rng: R, goals: &[Goal<G>]) -> Self {
        assert_eq!(config.number_of_possible_actions, 8);
        assert!(matches!(parameters.alpha, 0.05 | 0.2 | 0.5 | 0.9));
        let mut sorted = goals.to_vec();
        sorted.sort_unstable();
        assert!(!sorted.is_empty() && sorted.windows(2).all(|p| p[0] != p[1]));
        Self {
            config,
            parameters,
            rng,
            goals: sorted,
            observations: BTreeMap::new(),
            rows: Vec::new(),
            updates: 0,
        }
    }
    pub fn parameters(&self) -> Parameters {
        self.parameters
    }
    pub fn snapshot(&self) -> String {
        format!(
            "{:?}|{:?}|{:?}|{:?}|{}",
            self.observations,
            self.goals,
            self.rows,
            self.rng.capture_state(),
            self.updates
        )
    }
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn stored(&self) -> usize {
        self.rows.len() * 8
    }
    pub fn updated(&self) -> usize {
        self.rows
            .iter()
            .map(|r| r.updated.count_ones() as usize)
            .sum()
    }
    pub fn logical_bytes(&self) -> usize {
        self.rows.len() * (8 * size_of::<f64>() + size_of::<u8>())
            + self.observations.len() * (size_of::<[Symbol; S]>() + size_of::<usize>())
            + self.goals.len() * size_of::<Goal<G>>()
    }
    pub(crate) fn offset(&mut self, obs: Perception<S>) -> usize {
        *self.observations.entry(obs.symbols).or_insert_with(|| {
            let begin = self.rows.len();
            self.rows
                .resize_with(begin + self.goals.len(), Row::default);
            begin
        })
    }
    pub fn greedy_action(&self, p: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        let (obs, g) = GoalLayout::<S, G, M>::split(p);
        match (
            self.observations.get(&obs.symbols),
            self.goals.binary_search(&g),
        ) {
            (Some(i), Ok(j)) => self.rows[i + j].greedy(rng),
            _ => Row::default().greedy(rng),
        }
    }
    pub(crate) fn learn(
        &mut self,
        from: usize,
        to: Option<usize>,
        action: usize,
        reward: f64,
        terminal: bool,
    ) {
        let target = if terminal {
            reward
        } else {
            reward + self.config.gamma * to.map_or(0.0, |i| self.rows[i].maximum())
        };
        let row = &mut self.rows[from];
        row.q[action] += self.parameters.alpha * (target - row.q[action]);
        row.updated |= 1 << action;
        self.updates += 1;
    }
    pub fn train_episode<E: ReplayEnvironment<S, G, M>>(&mut self, env: &mut E) {
        let (mut obs, goal) = GoalLayout::<S, G, M>::split(&env.reset());
        let index = self.goals.binary_search(&goal).expect("episode goal");
        let mut achieved = env.episode_start().achieved;
        loop {
            let from = self.offset(obs);
            let action = if self.rng.gen_bool(self.config.epsilon) {
                self.rng.gen_range(8)
            } else {
                self.rows[from + index].greedy(&mut self.rng).0
            };
            let out = env.step(action);
            let step = env.last_step();
            let to = self.observations.get(&step.observation.symbols).copied();
            if self.parameters.all_goals {
                for j in 0..self.goals.len() {
                    let g = &self.goals[j];
                    if env.is_reached(&achieved, g) {
                        continue;
                    }
                    let outcome = env.outcome(&step, g);
                    self.learn(
                        from + j,
                        to.map(|i| i + j),
                        action,
                        outcome.reward,
                        outcome.terminated,
                    );
                }
            } else {
                self.learn(
                    from + index,
                    to.map(|i| i + index),
                    action,
                    out.reward,
                    out.terminated,
                );
            }
            if out.terminated || out.truncated {
                break;
            }
            obs = step.observation;
            achieved = step.achieved;
        }
    }
}

#[cfg(test)]
mod tests;
