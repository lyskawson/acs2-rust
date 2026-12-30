use crate::per_goal_reward::{bootstrap_with, PerGoalRewards};
use acs2_core::{
    learning::{
        action_selection::{ActionSelector, BestAction},
        replay::ReplaySample,
        rl::apply_reinforcement_learning,
    },
    ports::{
        environment::Environment,
        goal::{Goal, GoalLayout},
    },
    representation::{perception::Perception, population::Population, symbol::Symbol},
    support::{config::Configuration, rng::RandomSource},
};
use acs2_trajectory::SampleOrigin;
use std::collections::BTreeMap;

mod alp;
mod choice;
mod exact_rules;
mod observation;
pub use crate::shared_population_valuations::Arm;
pub use choice::Decision;
pub use exact_rules::{ExactRules, ModelMeasures};
pub use observation::RuleChoice;
#[cfg(test)]
mod tests;

pub type State = Perception<10>;
type Layout = GoalLayout<8, 2, 10>;
type Step = ReplaySample<10>;
type Key = [Symbol; 10];

#[derive(Clone, Default, Debug)]
struct Extra {
    shared: f64,
    values: SparseValues,
}

#[derive(Clone, Default, Debug)]
struct SparseValues(Vec<(u32, f64)>);

impl SparseValues {
    fn read(&self, id: Option<u32>) -> f64 {
        id.and_then(|k| self.0.binary_search_by_key(&k, |x| x.0).ok())
            .map_or(0., |i| self.0[i].1)
    }
    fn entry(&mut self, id: u32) -> &mut f64 {
        let i = self
            .0
            .binary_search_by_key(&id, |x| x.0)
            .unwrap_or_else(|i| {
                self.0.insert(i, (id, 0.));
                i
            });
        &mut self.0[i].1
    }
}

pub struct Agent<R> {
    arm: Arm,
    config: Configuration,
    rng: R,
    population: Population<10>,
    goals: PerGoalRewards<2>,
    extra: Vec<Extra>,
    ids: BTreeMap<Key, u32>,
    list: BTreeMap<Key, f64>,
    table: BTreeMap<Key, [f64; 8]>,
    cpu: [f64; 5],
    observation: Option<observation::ObservationValues>,
    pub exact: Option<ExactRules>,
}

pub fn cpu_seconds() -> f64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut t) },
        0
    );
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

impl<R: RandomSource> Agent<R> {
    pub fn new(
        arm: Arm,
        config: Configuration,
        goals: &[Goal<2>],
        rng: R,
        passive: bool,
        table_check: bool,
    ) -> Self {
        assert!(passive || !table_check);
        let exact = passive.then(|| ExactRules::new(config.clone(), goals, table_check));
        assert_eq!(
            (config.number_of_possible_actions, config.beta, config.gamma),
            (8, 0.05, 0.95)
        );
        let goals = PerGoalRewards::new(goals, &config, 0);
        Self {
            arm,
            config,
            rng,
            population: Population::new(),
            goals,
            extra: Vec::new(),
            ids: BTreeMap::new(),
            list: BTreeMap::new(),
            table: BTreeMap::new(),
            cpu: [0.; 5],
            observation: passive.then(observation::ObservationValues::default),
            exact,
        }
    }
    pub fn arm(&self) -> Arm {
        self.arm
    }
    pub fn population(&self) -> &Population<10> {
        &self.population
    }
    pub fn goals(&self) -> &PerGoalRewards<2> {
        &self.goals
    }
    pub fn training_cpu(&self) -> [f64; 5] {
        self.cpu
    }
    pub fn stores(&self) -> [(usize, usize); 5] {
        let n = self.population.len();
        let pairs = self.extra.iter().map(|r| r.values.0.len()).sum::<usize>();
        [
            (n, 8 * n),
            (self.goals.existing_pairs(), self.goals.logical_bytes()),
            (
                pairs,
                n * size_of::<Vec<(u32, f64)>>()
                    + pairs * size_of::<(u32, f64)>()
                    + self.ids.len() * (size_of::<Key>() + 4),
            ),
            (self.list.len(), self.list.len() * (size_of::<Key>() + 8)),
            (
                8 * self.table.len(),
                self.table.len() * (size_of::<Key>() + 64),
            ),
        ]
    }
    pub fn check_fixed_goal(&self, goal: &Goal<2>) {
        assert_eq!(self.goals.goals(), &[*goal]);
        for i in 0..self.population.len() {
            assert_eq!(
                self.shared(i).to_bits(),
                self.goals.entry(i, goal).r.to_bits()
            );
        }
    }
    fn shared(&self, i: usize) -> f64 {
        match self.arm {
            Arm::Shared => self.population.get(i).r,
            Arm::Goal => self.extra[i].shared,
        }
    }
    fn active(&self, matched: &[usize], g: &Goal<2>, rng: &mut dyn RandomSource) -> usize {
        match self.arm {
            Arm::Shared => BestAction {
                number_of_possible_actions: 8,
            }
            .select(&self.population, matched, rng),
            Arm::Goal => self.goals.best_action(&self.population, matched, g, 8, rng),
        }
    }
    pub fn greedy(&self, p: &State, rng: &mut dyn RandomSource) -> (usize, f64) {
        let g = Layout::split(p).1;
        let matched = self.population.form_match_set(p);
        let a = self.active(&matched, &g, rng);
        let set = self.population.form_action_set(&matched, a);
        (
            a,
            match self.arm {
                Arm::Shared => self.population.get_maximum_fitness(&set),
                Arm::Goal => self.goals.bootstrap(&self.population, &set, &g),
            },
        )
    }

    fn update(&mut self, s: &Step, set: &[usize], next: &[usize]) {
        let g = Layout::split(&s.state).1;
        assert_eq!(g, Layout::split(&s.next_state).1);
        let (b, y) = (self.config.beta, self.config.gamma);
        let start = cpu_seconds();
        let boot = if s.done {
            0.
        } else {
            bootstrap_with(&self.population, next.iter().copied(), |i| self.shared(i))
        };
        match self.arm {
            Arm::Shared => {
                apply_reinforcement_learning(&mut self.population, set, s.reward, boot, b, y)
            }
            Arm::Goal => {
                for &i in set {
                    let r = &mut self.extra[i].shared;
                    *r += b * (s.reward + y * boot - *r);
                }
            }
        }
        let t1 = cpu_seconds();
        let boot = if s.done {
            0.
        } else {
            self.goals.bootstrap(&self.population, next, &g)
        };
        self.goals.update_values(
            &self.config,
            set,
            &g,
            s.reward,
            boot,
            SampleOrigin::Original,
        );
        let t2 = cpu_seconds();
        let next_id = self.ids.get(&s.next_state.symbols).copied();
        let boot = if s.done {
            0.
        } else {
            bootstrap_with(&self.population, next.iter().copied(), |i| {
                self.extra[i].values.read(next_id)
            })
        };
        let count = u32::try_from(self.ids.len()).unwrap();
        let id = *self.ids.entry(s.state.symbols).or_insert(count);
        for &i in set {
            let r = self.extra[i].values.entry(id);
            *r += b * (s.reward + y * boot - *r);
        }
        let t3 = cpu_seconds();
        let boot = if s.done {
            0.
        } else {
            self.predict(&s.next_state, next)
                .iter()
                .flatten()
                .map(|(_, p)| self.value(p))
                .fold(0., f64::max)
        };
        let v = self.list.entry(s.next_state.symbols).or_default();
        *v += b * (s.reward + y * boot - *v);
        let t4 = cpu_seconds();
        let boot = if s.done {
            0.
        } else {
            self.q(&s.next_state).into_iter().fold(0., f64::max)
        };
        let q = &mut self.table.entry(s.state.symbols).or_default()[s.action];
        *q += b * (s.reward + y * boot - *q);
        for (total, elapsed) in
            self.cpu
                .iter_mut()
                .zip([t1 - start, t2 - t1, t3 - t2, t4 - t3, cpu_seconds() - t4])
        {
            *total += elapsed;
        }
    }

    pub fn train_episode<E: Environment<10>>(&mut self, env: &mut E, mut time: u64) {
        let mut state = env.reset();
        let g = Layout::split(&state).1;
        self.goals.goal_index(&g);
        let mut matched = self.population.form_match_set(&state);
        loop {
            let action = if self.rng.gen_bool(self.config.epsilon) {
                self.rng.gen_range(8)
            } else {
                match self.arm {
                    Arm::Shared => BestAction {
                        number_of_possible_actions: 8,
                    }
                    .select(&self.population, &matched, &mut self.rng),
                    Arm::Goal => {
                        self.goals
                            .best_action(&self.population, &matched, &g, 8, &mut self.rng)
                    }
                }
            };
            let mut set = self.population.form_action_set(&matched, action);
            let out = env.step(action);
            time += 1;
            let s = Step {
                state,
                action,
                reward: out.reward,
                next_state: out.observation,
                done: out.terminated,
            };
            if !s.done {
                let _ = self.population.form_match_set(&s.next_state);
            }
            self.alp(&s, &mut set, time);
            matched = if s.done {
                vec![]
            } else {
                self.population.form_match_set(&s.next_state)
            };
            self.update(&s, &set, &matched);
            if let Some(values) = &mut self.observation {
                values.update(&self.population, &self.config, &s, &set, &matched);
            }
            if let Some(exact) = &mut self.exact {
                exact.learn(&s, time);
                self.check_table_step(&s);
            }
            if out.terminated || out.truncated {
                break;
            }
            state = s.next_state;
        }
    }
}
