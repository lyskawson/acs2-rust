use super::{capped_rollout, thread_cpu_seconds, GoalAgent};
use crate::task::Task;
use acs2_core::ports::goal::GoalEnvironment;
use acs2_core::support::rng::ChaChaRandomSource;
use serde_json::{json, Value};

const PAIR_STREAM: u64 = 15;
const TIE_STREAM: u64 = 16;
const ENVIRONMENT_STREAM: u64 = 17;

pub(super) struct ProbePlan<A> {
    pub plays_probes: bool,
    pub total_grid: bool,
    pub observe: fn(&mut A, bool),
    pub signal: fn(&A) -> (f64, f64),
}

#[derive(Clone, Copy, Default)]
pub(super) struct ProbeTotals {
    pub interactions: u64,
    episodes: u64,
    successes: u64,
    cpu_seconds: f64,
}

impl ProbeTotals {
    pub fn json(self, training: u64, (signal, lambda): (f64, f64), grid: &str) -> Value {
        json!({
            "grid": grid,
            "total_interactions": training + self.interactions,
            "episodes": self.episodes,
            "interactions": self.interactions,
            "successes": self.successes,
            "cpu_seconds": self.cpu_seconds,
            "s": signal,
            "lambda": lambda
        })
    }
}

pub(super) struct Probe<E> {
    environment: E,
    pairs: ChaChaRandomSource,
    ties: ChaChaRandomSource,
    pub totals: ProbeTotals,
}

impl<E> Probe<E> {
    pub fn new<T: Task<S, G, M, Env = E>, const S: usize, const G: usize, const M: usize>(
        task: &T,
        seed: u64,
    ) -> Self {
        Self {
            environment: task.environment(ChaChaRandomSource::from_seed_and_stream(
                seed,
                ENVIRONMENT_STREAM,
            )),
            pairs: ChaChaRandomSource::from_seed_and_stream(seed, PAIR_STREAM),
            ties: ChaChaRandomSource::from_seed_and_stream(seed, TIE_STREAM),
            totals: ProbeTotals::default(),
        }
    }

    pub fn due(&self, training: u64) -> bool {
        self.totals.interactions < training.div_ceil(50)
    }

    pub fn episode<T, A, const S: usize, const G: usize, const M: usize>(
        &mut self,
        task: &T,
        agent: &A,
    ) -> bool
    where
        T: Task<S, G, M, Env = E>,
        A: GoalAgent<S, G, M>,
        E: GoalEnvironment<S, G>,
    {
        let started = thread_cpu_seconds();
        let initial = task.reset_training(&mut self.environment, &mut self.pairs);
        let (success, steps) =
            capped_rollout(agent, &mut self.environment, initial, &mut self.ties, 0);
        self.totals.cpu_seconds += thread_cpu_seconds() - started;
        self.totals.interactions += u64::from(steps);
        self.totals.episodes += 1;
        self.totals.successes += u64::from(success);
        success
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agents::{episodic_configuration, EpisodicGoalAgent};
    use crate::pair_protocol::{goal_starts, MazePairDistributions, MazePairTask};
    use crate::runner::{Preset, TuGoalAgent, AGENT_STREAM};
    use acs2_agents::acs2tuher::{Measure, SharePolicy, UtilityConfiguration, UtilityRandom};
    use acs2_agents::episodic_replay::{EpisodicAgent, EpisodicReplay};
    use acs2_core::ports::goal::GoalLayout;
    use acs2_core::representation::{
        classifier::Classifier, population::Population, symbol::Symbol,
    };
    use acs2_core::support::rng::RandomSource;
    use acs2_envs::goal::maze::Coordinates;
    use acs2_envs::maze::geometries::pyalcs::MAZE4;
    use std::collections::BTreeMap;

    #[test]
    fn probe_draws_goal_then_start_and_executes_read_only_greedy_at_the_training_cap() {
        let registered =
            MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
        let mut blocks = registered.registration;
        blocks["blocks"]["training"]["goal_starts"][0]["starts"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        let task = MazePairTask::<Coordinates, 2>::registered(
            "maze4",
            &MAZE4,
            5,
            "coordinates",
            &blocks,
            "training",
        );
        let goals = <_ as Task<8, 2, 10>>::training_goals(&task).unwrap();
        let seed = 42;
        let preset = Preset::thesis();
        let configuration = preset.config(8);
        assert_eq!(configuration.epsilon, 0.8);
        let parameters = UtilityConfiguration {
            goal_reach_counters: true,
            ..UtilityConfiguration::pilot(Measure::RandomGoal)
        };
        let mut agent = acs2_agents::acs2tuher::Agent::new(
            configuration.clone(),
            episodic_configuration(preset),
            goals,
            ChaChaRandomSource::from_seed_and_stream(seed, AGENT_STREAM),
            ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
            Some((parameters, UtilityRandom::seeded(seed, parameters))),
        )
        .with_share_policy(SharePolicy::Greedy { constant: None }, &[500]);
        let mut left = Classifier::general(Some(0), &configuration);
        left.q = 1.0;
        left.effect.symbols[0] = Symbol::Token(b'1');
        let mut right = left.clone();
        right.action = Some(2);
        let learner = agent.learner();
        *agent.learner_mut() = EpisodicReplay::new(
            configuration,
            learner.replay_configuration(),
            learner.sampler().configuration(),
            learner.copy_update(),
            ChaChaRandomSource::from_seed(7),
            ChaChaRandomSource::from_seed(13),
        )
        .with_population(Population::from_classifiers(vec![left, right]))
        .with_per_goal_rewards(goals);
        let rewards = agent.learner_mut().per_goal_rewards_mut().unwrap();
        for (index, goal) in goals.iter().enumerate() {
            rewards.entry_mut(index % 2, goal).r = 10.0;
            rewards.entry_mut(1 - index % 2, goal).r = 0.0;
        }
        let mut agent: TuGoalAgent<8, 2, 10> = EpisodicGoalAgent(agent);
        let mut probe = Probe::new::<_, 8, 2, 10>(&task, seed);
        let mut pair_rng = ChaChaRandomSource::from_seed_and_stream(seed, PAIR_STREAM);
        let mut separate =
            <_ as Task<8, 2, 10>>::environment(&task, ChaChaRandomSource::from_seed(1));
        let starts: BTreeMap<_, _> = goal_starts(&blocks, "training").into_iter().collect();
        let cells = task.maze.template.goal_cells();
        let mut expected_signal = 0.0;
        let mut interactions = 0;
        let mut wins = 0;
        let mut caps = 0;
        let snapshot = agent.0.learner().snapshot();
        let routes = agent.goal_reach();
        for _ in 0..250 {
            let group = pair_rng.gen_range(cells.len());
            let goal_cell = cells[group];
            let allowed = &starts[&goal_cell];
            let start = allowed[pair_rng.gen_range(allowed.len())];
            let goal = task.maze.template.goal_at(goal_cell);
            let initial = separate.reset_at(start, goal);
            let action = [0, 2][group % 2];
            let state = GoalLayout::<8, 2, 10>::join(&initial.observation, &goal);
            assert_eq!(
                agent
                    .eval_action(&state, &mut ChaChaRandomSource::from_seed(2))
                    .0,
                action
            );
            let mut end = start;
            let mut steps = 0;
            while end != goal_cell && steps < 5 {
                end = <_ as Task<8, 2, 10>>::next(&task, end, action);
                steps += 1;
            }
            interactions += steps;
            wins += u64::from(end == goal_cell);
            caps += usize::from(end != goal_cell && steps == 5);
            let before = agent.0.snapshot();
            let success = probe.episode(&task, &agent);
            assert_eq!(success, end == goal_cell);
            assert_eq!(probe.environment.position(), end);
            assert_eq!(probe.pairs.capture_state(), pair_rng.capture_state());
            assert_eq!(probe.totals.interactions, interactions);
            assert_eq!(probe.totals.successes, wins);
            assert_eq!(agent.0.snapshot(), before);
            agent.0.observe_greedy_probe(success);
            expected_signal = 0.95 * expected_signal + 0.05 * f64::from(u8::from(success));
            assert_eq!(agent.0.greedy_share_signal().0, expected_signal);
        }
        assert!(wins > 0 && caps > 0);
        assert_eq!(agent.0.learner().snapshot(), snapshot);
        assert_eq!(agent.goal_reach(), routes);
    }
}
