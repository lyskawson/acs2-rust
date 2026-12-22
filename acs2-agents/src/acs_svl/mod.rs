use acs2_core::learning::alp::apply_alp;
use acs2_core::ports::environment::Environment;
use acs2_core::representation::{perception::Perception, population::Population, symbol::Symbol};
use acs2_core::support::{config::Configuration, rng::RandomSource};
use std::collections::BTreeMap;

type Predictions = [Option<f64>; 8];

fn maximum(values: &Predictions) -> Option<f64> {
    values.iter().flatten().copied().reduce(f64::max)
}

pub(crate) fn greedy(values: &Predictions, rng: &mut dyn RandomSource) -> (usize, f64) {
    let Some(best) = maximum(values) else {
        return (rng.gen_range(8), 0.);
    };
    let mut actions = [0; 8];
    let mut count = 0;
    for (action, value) in values.iter().enumerate() {
        if *value == Some(best) {
            actions[count] = action;
            count += 1;
        }
    }
    (actions[rng.gen_range(count)], best)
}

pub struct Agent<const M: usize, R> {
    population: Population<M>,
    config: Configuration,
    rng: R,
    values: BTreeMap<[Symbol; M], f64>,
    updates: u64,
}

impl<const M: usize, R: RandomSource> Agent<M, R> {
    pub fn new(config: Configuration, rng: R) -> Self {
        assert_eq!(config.number_of_possible_actions, 8);
        assert!(!config.do_ga);
        Self {
            population: Population::new(),
            config,
            rng,
            values: BTreeMap::new(),
            updates: 0,
        }
    }
    pub fn population(&self) -> &Population<M> {
        &self.population
    }
    pub fn snapshot(&self) -> String {
        format!(
            "{:?}|{:?}|{}",
            self.values,
            self.rng.capture_state(),
            self.updates
        )
    }
    pub fn updates(&self) -> u64 {
        self.updates
    }
    pub fn stored(&self) -> usize {
        self.values.len()
    }
    pub fn logical_bytes(&self) -> usize {
        self.stored() * (size_of::<[Symbol; M]>() + size_of::<f64>())
    }
    fn predictions(&self, p: &Perception<M>, matches: &[usize]) -> Predictions {
        let mut best = [None; 8];
        for &i in matches {
            let c = self.population.get(i);
            let Some(a) = c.action else { continue };
            if best[a].is_none_or(|j| c.q > self.population.get(j).q) {
                best[a] = Some(i);
            }
        }
        best.map(|id| {
            id.map(|i| {
                let effect = &self.population.get(i).effect;
                let key: [Symbol; M] = std::array::from_fn(|j| {
                    let s = effect.get(j);
                    if s.is_wildcard() {
                        p.get(j)
                    } else {
                        s
                    }
                });
                self.values.get(&key).copied().unwrap_or_default()
            })
        })
    }
    pub fn greedy_action(&self, p: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        greedy(
            &self.predictions(p, &self.population.form_match_set(p)),
            rng,
        )
    }
    pub fn train_episode<E: Environment<M>>(&mut self, env: &mut E, mut time: u64) {
        let mut state = env.reset();
        let mut matches = self.population.form_match_set(&state);
        loop {
            let action = if self.rng.gen_bool(self.config.epsilon) {
                self.rng.gen_range(8)
            } else {
                greedy(&self.predictions(&state, &matches), &mut self.rng).0
            };
            let mut action_set = self.population.form_action_set(&matches, action);
            let out = env.step(action);
            time += 1;
            let next = out.observation;
            matches = if out.terminated {
                Vec::new()
            } else {
                self.population.form_match_set(&next)
            };
            apply_alp(
                &mut self.population,
                &mut matches,
                &mut action_set,
                &state,
                action,
                &next,
                time,
                &self.config,
                &mut self.rng,
            );
            let target = if out.terminated {
                out.reward
            } else {
                matches = self.population.form_match_set(&next);
                let values = self.predictions(&next, &matches);
                out.reward + self.config.gamma * maximum(&values).unwrap_or_default()
            };
            let entry = self.values.entry(next.symbols).or_default();
            *entry += self.config.beta * (target - *entry);
            self.updates += 1;
            if out.terminated || out.truncated {
                break;
            }
            state = next;
        }
    }
}

#[cfg(test)]
mod tests;
