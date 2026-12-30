use std::mem::size_of;
use std::time::{Duration, Instant};

use acs2_agents::acs2er::Agent as Acs2ErAgent;
use acs2_agents::acs2er::replay::ReplayConfiguration;
use acs2_agents::acs2tuher::{Measure as UtilityMeasure, ReachFilter, UtilityConfiguration, UtilityRandom, DrawWeight, Measurements as UtilityMeasurements, SharePolicy, TuCopyUpdate, WriteDistances, ADAPTIVE_ARM, EPISODE_GOAL_ALP_ARM, MATCHED_ARM,
    GREEDY_ADAPTIVE_ARM, GREEDY_SCHEDULED_ARM, SCHEDULED_ARM, VALUES_ONLY_ARM};
use acs2_core::learning::replay::ReplaySample;
use acs2_core::learning::action_selection::{ActionSelector, BestAction, EpsilonGreedy};
use acs2_agents::acs2::Agent;
use acs2_core::representation::classifier::Classifier;
use acs2_core::support::config::{AlpGenVariant, Configuration};
use acs2_core::ports::environment::{Environment, StepOutcome};
use acs2_core::ports::goal::{
    Goal, GoalEnvironment, GoalLayout, GoalObjective, GoalOutcome, GoalStart, GoalStep,
};
use acs2_core::support::measurement::{
    start_match_counting, stop_match_counting, MatchCounters,
};
use acs2_core::representation::perception::Perception;
use acs2_core::learning::rl::{BootstrapEstimator, MaxFitnessBootstrap};
use acs2_core::support::rng::{ChaChaRandomSource, RandomSource};
use acs2_core::support::knowledge::{anticipation_fraction, Transition};
use acs2_core::representation::symbol::Symbol;
use acs2_core::trial::{LearningAgent, TruncationMode};
use serde_json::{json, Value};

use crate::goal_protocol::TaskProtocol;
use crate::reference::{reference, Reference};
use crate::task::{Pair, Task};

use acs2_agents::episodic_replay::ReplayPlan;

pub struct ReplayRunSettings {
    pub measurement: RunSettings,
    pub replay: ReplayPlan,
}

mod greedy_probe;
use greedy_probe::{Probe, ProbePlan, ProbeTotals};

pub const AGENT_STREAM: u64 = 1;
pub const ENVIRONMENT_STREAM: u64 = 2;
pub const EVALUATION_STREAM: u64 = 3;
pub const POOL_STREAM: u64 = 4;
pub const EVALUATION_ENVIRONMENT_STREAM: u64 = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AgentKind {
    Table(acs2_agents::q_learning::Parameters),
    AcsSvl,
    Acs2,
    Acs2PerGoalReward,
    Acs2Er,
    Acs2ErOneUpdate,
    Acs2ErEpisodic,
    Acs2ErEpisodicPerGoalReward,
    Acs2Her { proportion: f64 },
    Acs2HerNontrivial,
    Acs2HerShortenedGoalRules,
    Acs2HerShortenedRandomRules,
    Acs2HerShortenedPerGoalReward,
    Acs2TuHer(UtilityConfiguration),
    Acs2TuHerAdaptive,
    Acs2TuHerScheduled,
    Acs2TuHerGreedyAdaptive,
    Acs2TuHerGreedyScheduled,
    Acs2HerShortened { proportion: f64 },
    Acs2HerValues { proportion: f64 },
    Acs2HerValuesShortened { proportion: f64 },
    Acs2Vcp(acs2_agents::acs2vcp::Preset),
}

impl AgentKind {
    pub fn from_run_name(name: &str, proportion: f64) -> Result<Self, String> {
        Self::with_rate(name, proportion, None)
    }

    pub fn with_rate(name: &str, proportion: f64, alpha: Option<f64>) -> Result<Self, String> {
        if matches!(name, "q_learning" | "q_learning_all_goals") {
            let alpha = alpha.filter(|a| matches!(*a, 0.05 | 0.2 | 0.5 | 0.9))
                .ok_or("tables require --alpha in 0.05, 0.2, 0.5, 0.9")?;
            return Ok(Self::Table(acs2_agents::q_learning::Parameters {
                alpha, all_goals: name == "q_learning_all_goals",
            }));
        }
        if alpha.is_some() {
            return Err("--alpha requires a table agent".into());
        }
        let replacement = crate::agent_names::canonical_run_name(name);
        if replacement != name {
            return Err(format!("agent {name} was renamed to {replacement}; use {replacement}"));
        }
        match name {
            "acs_svl" => Ok(Self::AcsSvl),
            "acs2" => Ok(Self::Acs2),
            "acs2_per_goal_reward" => Ok(Self::Acs2PerGoalReward),
            "acs2er" => Ok(Self::Acs2Er),
            "acs2er_one_update" => Ok(Self::Acs2ErOneUpdate),
            "acs2er_episodic" => Ok(Self::Acs2ErEpisodic),
            "acs2er_episodic_per_goal_reward" => Ok(Self::Acs2ErEpisodicPerGoalReward),
            "acs2her" => Ok(Self::Acs2Her { proportion }),
            "acs2her_nontrivial" => Ok(Self::Acs2HerNontrivial),
            "acs2her_shortened_goal_rules" if proportion == 2.0 / 3.0 => Ok(Self::Acs2HerShortenedGoalRules),
            "acs2her_shortened_random_rules" if proportion == 2.0 / 3.0 => Ok(Self::Acs2HerShortenedRandomRules),
            "acs2her_shortened_per_goal_reward" if proportion == 2.0 / 3.0 => Ok(Self::Acs2HerShortenedPerGoalReward),
            "acs2tuher_mean_value" if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration::pilot(UtilityMeasure::MeanValue))),
            "acs2tuher_trial_update" if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration::pilot(UtilityMeasure::TrialUpdate))),
            "acs2tuher_random_goal" if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration::pilot(UtilityMeasure::RandomGoal))),
            VALUES_ONLY_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration {
                copy_update: TuCopyUpdate::ValuesOnly,
                ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
            })),
            EPISODE_GOAL_ALP_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration {
                copy_update: TuCopyUpdate::EpisodeGoalAlp,
                ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
            })),
            "acs2tuher_random_goal_unreached" if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration {
                reach_filter: ReachFilter::Unreached,
                ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
            })),
            ADAPTIVE_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHerAdaptive),
            SCHEDULED_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHerScheduled),
            GREEDY_ADAPTIVE_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHerGreedyAdaptive),
            GREEDY_SCHEDULED_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHerGreedyScheduled),
            MATCHED_ARM if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration {
                reach_filter: ReachFilter::Unreached,
                tu_share: 0.75,
                goal_reach_counters: true,
                dose_fallback_probability: Some(0.0),
                ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
            })),
            "acs2tuher_random_goal_reached" if proportion == 2.0 / 3.0 => Ok(Self::Acs2TuHer(UtilityConfiguration {
                reach_filter: ReachFilter::Reached,
                ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
            })),
            "acs2her_shortened" => Ok(Self::Acs2HerShortened { proportion }),
            "acs2her_values" => Ok(Self::Acs2HerValues { proportion }),
            "acs2her_values_shortened" => Ok(Self::Acs2HerValuesShortened { proportion }),
            "acs2vcp_k2" => Ok(Self::Acs2Vcp(acs2_agents::acs2vcp::Preset::PrioritizedTwo { temperature: 1 })),
            "acs2vcp_k4" => Ok(Self::Acs2Vcp(acs2_agents::acs2vcp::Preset::PrioritizedFour { temperature: 1 })),
            "acs2vcp_k2_uniform" => Ok(Self::Acs2Vcp(acs2_agents::acs2vcp::Preset::UniformTwo)),
            "acs2vcp_k4_uniform" => Ok(Self::Acs2Vcp(acs2_agents::acs2vcp::Preset::UniformFour)),
            _ => Err(format!("unknown agent {name}")),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::AcsSvl => "acs_svl",
            Self::Table(parameters) => if parameters.all_goals { "q_learning_all_goals" } else { "q_learning" },
            Self::Acs2 => "acs2",
            Self::Acs2PerGoalReward => "acs2_per_goal_reward",
            Self::Acs2Er => "acs2er",
            Self::Acs2ErOneUpdate => "acs2er_one_update",
            Self::Acs2ErEpisodic => "acs2er_episodic",
            Self::Acs2ErEpisodicPerGoalReward => "acs2er_episodic_per_goal_reward",
            Self::Acs2Her { .. } => "acs2her",
            Self::Acs2HerNontrivial => "acs2her_nontrivial",
            Self::Acs2HerShortenedGoalRules => "acs2her_shortened_goal_rules",
            Self::Acs2HerShortenedRandomRules => "acs2her_shortened_random_rules",
            Self::Acs2HerShortenedPerGoalReward => "acs2her_shortened_per_goal_reward",
            Self::Acs2TuHer(parameters) => parameters.name(),
            Self::Acs2TuHerAdaptive => ADAPTIVE_ARM,
            Self::Acs2TuHerScheduled => SCHEDULED_ARM,
            Self::Acs2TuHerGreedyAdaptive => GREEDY_ADAPTIVE_ARM,
            Self::Acs2TuHerGreedyScheduled => GREEDY_SCHEDULED_ARM,
            Self::Acs2HerShortened { .. } => "acs2her_shortened",
            Self::Acs2HerValues { .. } => "acs2her_values",
            Self::Acs2HerValuesShortened { .. } => "acs2her_values_shortened",
            Self::Acs2Vcp(preset) => preset.name(),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Preset {
    pub replay_capacity: usize,
    pub replay_warmup: usize,
    pub replay_updates_per_step: usize,
    pub truncation: TruncationMode,
}

impl Preset {
    pub fn thesis() -> Self {
        Self {
            replay_capacity: 10_000,
            replay_warmup: 1,
            replay_updates_per_step: 3,
            truncation: TruncationMode::Bootstrap,
        }
    }
    pub fn config(self, actions: usize) -> Configuration {
        Configuration {
            number_of_possible_actions: actions,
            beta: 0.05,
            gamma: 0.95,
            theta_i: 0.1,
            theta_r: 0.9,
            theta_exp: 20,
            theta_as: 20,
            theta_ga: 100,
            mu: 0.3,
            chi: 0.8,
            u_max: 100_000,
            epsilon: 0.8,
            initial_q: 0.5,
            initial_r: 0.5,
            initial_ir: 0.0,
            do_ga: false,
            do_pee: false,
            do_action_planning: false,
            do_subsumption: true,
            alp_gen_variant: AlpGenVariant::Pyalcs,
        }
    }
    pub fn json(self, actions: usize) -> Value {
        let c = self.config(actions);
        json!({
            "number_of_possible_actions": c.number_of_possible_actions, "beta": c.beta, "gamma": c.gamma,
            "theta_i": c.theta_i, "theta_r": c.theta_r, "theta_exp": c.theta_exp, "theta_as": c.theta_as,
            "theta_ga": c.theta_ga, "mu": c.mu, "chi": c.chi, "u_max": c.u_max, "epsilon": c.epsilon,
            "initial_q": c.initial_q, "initial_r": c.initial_r, "initial_ir": c.initial_ir,
            "do_ga": c.do_ga, "do_pee": c.do_pee, "do_action_planning": c.do_action_planning,
            "do_subsumption": c.do_subsumption, "alp_gen_variant": format!("{:?}", c.alp_gen_variant),
            "truncation": format!("{:?}", self.truncation), "exploration": "EpsilonGreedy",
            "bootstrap": "MaxFitnessBootstrap", "replay_capacity": self.replay_capacity,
            "replay_warmup": self.replay_warmup, "replay_updates_per_step": self.replay_updates_per_step,
            "random_streams": {"agent": AGENT_STREAM, "environment": ENVIRONMENT_STREAM, "evaluation": EVALUATION_STREAM, "restricted_pool": POOL_STREAM, "evaluation_environment": EVALUATION_ENVIRONMENT_STREAM, "evaluation_sample": 5}
        })
    }
}

pub trait GoalAgent<const S: usize, const G: usize, const M: usize> {
    fn name(&self) -> &'static str;
    fn register_training_goals(&mut self, _goals: &[Goal<G>]) {}
    fn train_episode<E: MeasuredEnvironment<S, G, M>>(&mut self, env: &mut E, time: u64);
    fn declared_policy(&self) -> &'static str;
    fn eval_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64);
    fn first_decision(&self, _head: usize, _state: &Perception<M>, _action: usize) -> Option<Value> { None }
    fn evaluation_heads(&self) -> usize { 1 }
    fn eval_head_action(&self, head: usize, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        assert_eq!(head, 0);
        self.eval_action(state, rng)
    }
    fn value_store(&self) -> Option<Value> { None }
    fn online_updates(&self) -> u64;
    fn replay_updates(&self) -> u64;
    fn trajectory_utility(&self) -> Option<UtilityMeasurements> {
        None
    }
    fn goal_reach(&self) -> Option<Value> {
        None
    }
    fn tu_alp_measurements(&self) -> Option<Value> {
        None
    }
    fn learning_update_counts(&self) -> Option<Value> {
        None
    }
    fn replay_samples(&self) -> usize;
    fn population_classifiers(&self) -> usize;
    fn population_numerosity(&self) -> u32;
    fn population_logical_bytes(&self) -> usize;
    fn population_mark_entries(&self) -> usize;
    fn knowledge(&self, _transitions: &[Transition<M>]) -> Option<f64> {
        None
    }
    fn replay_logical_bytes(&self) -> usize;
    fn trajectory_logical_bytes(&self) -> usize {
        0
    }
    fn replay_diagnostics(&self) -> Option<Value> {
        None
    }
    fn agent_parameters(&self) -> Value;
    fn ensemble_diagnostics(&self, _transitions: Option<&[Transition<M>]>) -> Option<Value> { None }
    fn head_disagreement(&self, _transitions: &[Transition<M>]) -> Option<Value> { None }
}

pub struct CoreAgent<A, const M: usize> {
    pub agent: A,
    pub preset: Preset,
    pub replay: bool,
    pub steps: u64,
    pub updates: u64,
}

impl<A: LearningAgent<M>, const S: usize, const G: usize, const M: usize> GoalAgent<S, G, M>
    for CoreAgent<A, M>
{
    fn name(&self) -> &'static str {
        if self.replay {
            "acs2er"
        } else {
            "acs2"
        }
    }
    fn knowledge(&self, transitions: &[Transition<M>]) -> Option<f64> {
        Some(anticipation_fraction(
            self.agent.population(),
            self.agent.config().theta_r,
            transitions
                .iter()
                .map(|transition| Transition::new(transition.p0, transition.action, transition.p1)),
        ))
    }
    fn train_episode<E: MeasuredEnvironment<S, G, M>>(&mut self, env: &mut E, time: u64) {
        let selector = EpsilonGreedy {
            number_of_possible_actions: self.agent.config().number_of_possible_actions,
            epsilon: self.agent.config().epsilon,
        };
        self.agent
            .run_explore_trial(env, &selector, &MaxFitnessBootstrap, time);
        let after = env.measured_steps();
        if self.replay {
            for step in self.steps + 1..=after {
                let available = (step as usize).min(self.preset.replay_capacity);
                if available >= self.preset.replay_warmup {
                    self.updates += available.min(self.preset.replay_updates_per_step) as u64;
                }
            }
        }
        self.steps = after;
    }
    fn declared_policy(&self) -> &'static str {
        "greedy_change_anticipating_population"
    }
    fn eval_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        let population = self.agent.population();
        let matched = population.form_match_set(state);
        let action = BestAction {
            number_of_possible_actions: self.agent.config().number_of_possible_actions,
        }
        .select(population, &matched, rng);
        let action_set = population.form_action_set(&matched, action);
        (
            action,
            MaxFitnessBootstrap.estimate(population, &action_set),
        )
    }
    fn first_decision(&self, head: usize, state: &Perception<M>, action: usize) -> Option<Value> {
        assert_eq!(head, 0);
        Some(crate::first_decision::profile::<S, G, M>(self.agent.population(), state, action))
    }
    fn online_updates(&self) -> u64 {
        if self.replay {
            0
        } else {
            self.steps
        }
    }
    fn replay_updates(&self) -> u64 {
        self.updates
    }
    fn replay_samples(&self) -> usize {
        if self.replay {
            (self.steps as usize).min(self.preset.replay_capacity)
        } else {
            0
        }
    }
    fn population_classifiers(&self) -> usize {
        self.agent.population().len()
    }
    fn population_numerosity(&self) -> u32 {
        self.agent.population().numerosity()
    }
    fn population_logical_bytes(&self) -> usize {
        self.agent.population().len() * size_of::<Classifier<M>>()
    }
    fn population_mark_entries(&self) -> usize {
        self.agent
            .population()
            .classifiers()
            .iter()
            .map(|classifier| {
                classifier
                    .mark
                    .attributes
                    .iter()
                    .map(|attribute| attribute.len())
                    .sum::<usize>()
            })
            .sum()
    }
    fn replay_logical_bytes(&self) -> usize {
        if self.replay {
            (self.steps as usize).min(self.preset.replay_capacity) * size_of::<ReplaySample<M>>()
        } else {
            0
        }
    }
    fn agent_parameters(&self) -> Value {
        json!({ "replay": self.replay, "replay_capacity": self.preset.replay_capacity, "replay_warmup": self.preset.replay_warmup, "replay_updates_per_step": self.preset.replay_updates_per_step })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GoalTransition<const S: usize, const G: usize> {
    pub step: GoalStep<S, G>,
    pub desired: Goal<G>,
    pub outcome: GoalOutcome,
}

pub trait MeasuredEnvironment<const S: usize, const G: usize, const M: usize>:
    Environment<M>
{
    fn measured_steps(&self) -> u64;
    fn desired_goal(&self) -> Option<Goal<G>>;
    fn episode_start(&self) -> Option<GoalStart<S, G>>;
    fn last_transition(&self) -> Option<GoalTransition<S, G>>;
    fn relabel(&self, step: &GoalStep<S, G>, desired: &Goal<G>) -> GoalOutcome;
    fn goal_reached(&self, achieved: &Goal<G>, desired: &Goal<G>) -> bool;
    fn training_goals(&self) -> Option<&[Goal<G>]> {
        None
    }
}

pub struct TrainingEnvironment<'a, T, const S: usize, const G: usize, const M: usize>
where
    T: Task<S, G, M>,
{
    task: &'a T,
    pub inner: T::Env,
    pub pool_rng: ChaChaRandomSource,
    pub steps: u64,
    pub episodes: u64,
    desired: Option<Goal<G>>,
    episode_start: Option<GoalStart<S, G>>,
    last_transition: Option<GoalTransition<S, G>>,
    active_call: bool,
    resets_in_call: u32,
    episode_finished: bool,
}

impl<T, const S: usize, const G: usize, const M: usize> TrainingEnvironment<'_, T, S, G, M>
where
    T: Task<S, G, M>,
{
    pub fn new(
        task: &T,
        environment: T::Env,
        pool_rng: ChaChaRandomSource,
    ) -> TrainingEnvironment<'_, T, S, G, M> {
        TrainingEnvironment {
            task,
            inner: environment,
            pool_rng,
            steps: 0,
            episodes: 0,
            desired: None,
            episode_start: None,
            last_transition: None,
            active_call: false,
            resets_in_call: 0,
            episode_finished: false,
        }
    }
    pub fn begin_episode(&mut self) {
        assert!(!self.active_call);
        self.active_call = true;
        self.resets_in_call = 0;
        self.episode_finished = false;
        self.episode_start = None;
        self.last_transition = None;
    }
    pub fn end_episode(&mut self) {
        assert!(
            self.active_call && self.resets_in_call == 1 && self.episode_finished,
            "an agent must finish exactly one episode per call"
        );
        self.active_call = false;
    }
}

impl<T, const S: usize, const G: usize, const M: usize> Environment<M>
    for TrainingEnvironment<'_, T, S, G, M>
where
    T: Task<S, G, M>,
{
    fn reset(&mut self) -> Perception<M> {
        assert!(
            self.active_call && self.resets_in_call == 0,
            "one reset per training call"
        );
        self.resets_in_call += 1;
        let start = self
            .task
            .reset_training(&mut self.inner, &mut self.pool_rng);
        self.desired = Some(start.desired);
        self.episode_start = Some(start);
        GoalLayout::<S, G, M>::join(&start.observation, &start.desired)
    }
    fn step(&mut self, action: usize) -> StepOutcome<M> {
        assert!(
            self.active_call && self.resets_in_call == 1 && !self.episode_finished,
            "step requires an active episode"
        );
        let desired = self.desired.expect("an active episode has a desired goal");
        let step = self.inner.step(action);
        let goal_outcome = step.outcome(self.inner.objective(), &desired);
        self.steps += 1;
        self.last_transition = Some(GoalTransition {
            step,
            desired,
            outcome: goal_outcome,
        });
        let outcome = StepOutcome {
            observation: GoalLayout::<S, G, M>::join(&step.observation, &desired),
            reward: goal_outcome.reward,
            terminated: goal_outcome.terminated,
            truncated: goal_outcome.truncated,
            info: (),
        };
        if outcome.terminated || outcome.truncated {
            self.episode_finished = true;
            self.episodes += 1;
            self.desired = None;
        }
        outcome
    }
}

impl<T, const S: usize, const G: usize, const M: usize> MeasuredEnvironment<S, G, M>
    for TrainingEnvironment<'_, T, S, G, M>
where
    T: Task<S, G, M>,
{
    fn measured_steps(&self) -> u64 {
        self.steps
    }
    fn desired_goal(&self) -> Option<Goal<G>> {
        self.desired
    }
    fn episode_start(&self) -> Option<GoalStart<S, G>> {
        self.episode_start
    }
    fn last_transition(&self) -> Option<GoalTransition<S, G>> {
        self.last_transition
    }
    fn relabel(&self, step: &GoalStep<S, G>, desired: &Goal<G>) -> GoalOutcome {
        step.outcome(self.inner.objective(), desired)
    }
    fn goal_reached(&self, achieved: &Goal<G>, desired: &Goal<G>) -> bool {
        self.inner.objective().is_reached(achieved, desired)
    }
    fn training_goals(&self) -> Option<&[Goal<G>]> {
        self.task.training_goals()
    }
}

#[derive(Default)]
struct CappedTest {
    registered_steps: f64,
    extended_steps: f64,
    extended_success: f64,
    shortest_path: f64,
    cpu_seconds: f64,
    starts: Option<Vec<Value>>,
    heads: Option<Vec<Option<Vec<Value>>>>,
}

fn thread_cpu_seconds() -> f64 {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    let result = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut time) };
    assert_eq!(result, 0, "thread CPU time is unavailable");
    time.tv_sec as f64 + time.tv_nsec as f64 / 1e9
}

#[derive(Default)]
pub struct EvalResult {
    pub heads: Option<Vec<EvalResult>>,
    pub success: f64,
    pub successful_steps: Option<f64>,
    pub successful_step_ratio: Option<f64>,
    pub estimated_first_action_value: f64,
    pub discounted_return: f64,
    pub value_gap: f64,
    pub successful_estimated_first_action_value: Option<f64>,
    pub successful_discounted_return: Option<f64>,
    pub successful_value_gap: Option<f64>,
    pub starts: Option<Vec<Value>>,
    capped_test: Option<CappedTest>,
}

pub fn evaluate<T, A, const S: usize, const G: usize, const M: usize>(
    task: &T,
    agent: &A,
    pairs: &[Pair<T::State, G>],
    seed: u64,
    gamma: f64,
    record_starts: bool,
) -> EvalResult
where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
{
    evaluate_with_test_cap(task, agent, pairs, seed, gamma, record_starts, None)
}

fn evaluate_with_test_cap<T, A, const S: usize, const G: usize, const M: usize>(
    task: &T,
    agent: &A,
    pairs: &[Pair<T::State, G>],
    seed: u64,
    gamma: f64,
    record_starts: bool,
    extended: Option<&T>,
) -> EvalResult
where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
{
    let evaluate = |head| {
        evaluate_head(
            task, agent, pairs, EvaluationSettings { seed, gamma, record_starts, head }, extended,
        )
    };
    if agent.evaluation_heads() == 1 {
        return evaluate(0);
    }
    let mut heads: Vec<_> = (0..agent.evaluation_heads()).map(evaluate).collect();
    let count = heads.len() as f64;
    let mut result = EvalResult::default();
    for head in &heads {
        result.success += head.success / count;
        result.estimated_first_action_value += head.estimated_first_action_value / count;
        result.discounted_return += head.discounted_return / count;
    }
    result.value_gap = result.estimated_first_action_value - result.discounted_return;
    let conditional_mean = |field: fn(&EvalResult) -> Option<f64>| {
        (result.success > 0.0).then(|| heads.iter().map(|head| field(head).unwrap_or(0.0) * head.success / count).sum::<f64>() / result.success)
    };
    result.successful_steps = conditional_mean(|head| head.successful_steps);
    result.successful_step_ratio = conditional_mean(|head| head.successful_step_ratio);
    result.successful_estimated_first_action_value = conditional_mean(|head| head.successful_estimated_first_action_value);
    result.successful_discounted_return = conditional_mean(|head| head.successful_discounted_return);
    result.successful_value_gap = conditional_mean(|head| head.successful_value_gap);
    if extended.is_some() {
        let mut test = CappedTest::default();
        let mut records = Vec::new();
        for head in &mut heads {
            let cap = head.capped_test.take().expect("capped head evaluation");
            test.registered_steps += cap.registered_steps / count;
            test.extended_steps += cap.extended_steps / count;
            test.extended_success += cap.extended_success / count;
            test.shortest_path += cap.shortest_path / count;
            test.cpu_seconds += cap.cpu_seconds;
            records.push(cap.starts);
        }
        test.heads = record_starts.then_some(records);
        result.capped_test = Some(test);
    }
    result.heads = Some(heads);
    result
}

struct EvaluationSettings {
    seed: u64,
    gamma: f64,
    record_starts: bool,
    head: usize,
}

fn evaluate_head<T, A, const S: usize, const G: usize, const M: usize>(
    task: &T, agent: &A, pairs: &[Pair<T::State, G>], settings: EvaluationSettings, extended: Option<&T>,
) -> EvalResult
where T: Task<S, G, M>, A: GoalAgent<S, G, M>,
{
    let EvaluationSettings { seed, gamma, record_starts, head } = settings;
    let mut env = task.environment(ChaChaRandomSource::from_seed_and_stream(
        seed,
        EVALUATION_ENVIRONMENT_STREAM,
    ));
    let mut rng = ChaChaRandomSource::from_seed_and_stream(seed, EVALUATION_STREAM);
    let mut result = EvalResult {
        starts: record_starts.then(Vec::new),
        ..EvalResult::default()
    };
    let mut successful_steps = 0.0;
    let mut successful_step_ratio = 0.0;
    let mut successful_estimate = 0.0;
    let mut successful_return = 0.0;
    let mut extended = extended.map(|task| {
        let started = thread_cpu_seconds();
        let env = task.environment(ChaChaRandomSource::from_seed_and_stream(
            seed, EVALUATION_ENVIRONMENT_STREAM,
        ));
        let test = CappedTest {
            starts: record_starts.then(Vec::new),
            cpu_seconds: thread_cpu_seconds() - started,
            ..CappedTest::default()
        };
        (task, env, test)
    });
    for &(start, goal, weight) in pairs {
        let alternate_rng = extended.as_mut().map(|(_, _, test)| {
            let started = thread_cpu_seconds();
            let fork = ChaChaRandomSource::from_state(&rng.capture_state().unwrap());
            test.cpu_seconds += thread_cpu_seconds() - started;
            fork
        });
        let initial = task.reset_at(&mut env, start, goal);
        let rollout = rollout(agent, &mut env, initial, &mut rng, head, gamma, record_starts);
        let Rollout { success, steps, first_action, estimate, discounted_return, first_decision } =
            rollout;
        let distance = task.distance(start, &goal);
        result.estimated_first_action_value += weight * estimate;
        result.discounted_return += weight * discounted_return;
        if success {
            result.success += weight;
            successful_steps += weight * f64::from(steps);
            successful_estimate += weight * estimate;
            successful_return += weight * discounted_return;
            if let Some(distance) = distance {
                successful_step_ratio += weight * f64::from(steps) / f64::from(distance);
            }
        }
        if let Some(starts) = &mut result.starts {
            let mut record = json!({"start": format!("{:?}", start), "goal": format!("{:?}", goal), "weight": weight,
                "first_action": first_action, "estimated_first_action_value": estimate,
                "discounted_return": discounted_return, "success": success, "steps": steps, "shortest_distance": distance});
            if let Some(profile) = first_decision {
                record["first_decision"] = profile;
            }
            starts.push(record);
        }
        if let (Some((extended_task, extended_env, test)), Some(mut fork)) =
            (&mut extended, alternate_rng)
        {
            let started = thread_cpu_seconds();
            let initial = extended_task.reset_at(extended_env, start, goal);
            let long = capped_rollout(agent, extended_env, initial, &mut fork, head);
            test.registered_steps += weight * f64::from(if success { steps } else { task.cap() });
            test.extended_steps += weight * f64::from(if long.0 { long.1 } else { extended_task.cap() });
            test.extended_success += weight * f64::from(long.0);
            test.shortest_path += weight * f64::from(distance.expect("registered maze pair distance"));
            if let Some(records) = &mut test.starts {
                records.push(json!({"success": long.0, "steps": long.1}));
            }
            test.cpu_seconds += thread_cpu_seconds() - started;
        }
    }
    result.value_gap = result.estimated_first_action_value - result.discounted_return;
    if result.success > 0.0 {
        result.successful_steps = Some(successful_steps / result.success);
        result.successful_step_ratio = Some(successful_step_ratio / result.success);
        result.successful_estimated_first_action_value = Some(successful_estimate / result.success);
        result.successful_discounted_return = Some(successful_return / result.success);
        result.successful_value_gap =
            Some((successful_estimate - successful_return) / result.success);
    }
    result.capped_test = extended.map(|(_, _, test)| test);
    result
}

struct Rollout {
    success: bool,
    steps: u32,
    first_action: usize,
    estimate: f64,
    discounted_return: f64,
    first_decision: Option<Value>,
}

fn rollout<A, E, const S: usize, const G: usize, const M: usize>(
    agent: &A, env: &mut E, initial: GoalStart<S, G>, rng: &mut ChaChaRandomSource,
    head: usize, gamma: f64, record_starts: bool,
) -> Rollout
where
    A: GoalAgent<S, G, M>,
    E: GoalEnvironment<S, G>,
{
    let goal = initial.desired;
    let mut state = GoalLayout::<S, G, M>::join(&initial.observation, &goal);
    let mut discounted_return = 0.0;
    let mut discount = 1.0;
    let mut steps = 0u32;
    let mut first_action = 0usize;
    let mut estimate = 0.0;
    let mut first_decision = None;
    let success = loop {
        let (action, value) = agent.eval_head_action(head, &state, rng);
        if steps == 0 {
            first_action = action;
            estimate = value;
            if record_starts {
                first_decision = agent.first_decision(head, &state, action);
            }
        }
        let step = env.step(action);
        steps += 1;
        let outcome = step.outcome(env.objective(), &goal);
        discounted_return += discount * outcome.reward;
        discount *= gamma;
        if outcome.terminated || outcome.truncated {
            break outcome.terminated;
        }
        state = GoalLayout::<S, G, M>::join(&step.observation, &goal);
    };
    Rollout { success, steps, first_action, estimate, discounted_return, first_decision }
}

fn capped_rollout<A, E, const S: usize, const G: usize, const M: usize>(
    agent: &A, env: &mut E, initial: GoalStart<S, G>, rng: &mut ChaChaRandomSource, head: usize,
) -> (bool, u32)
where
    A: GoalAgent<S, G, M>,
    E: GoalEnvironment<S, G>,
{
    let result = rollout(agent, env, initial, rng, head, 0.0, false);
    (result.success, result.steps)
}

pub struct RunOutput {
    pub rows: Vec<Value>,
    pub final_population: String,
    pub final_rng: String,
}

pub struct RunMetadata<'a> {
    pub commit: &'a str,
    pub source_state: &'a str,
    pub host: &'a str,
    pub cpu_model: &'a str,
    pub record_starts: bool,
}

#[derive(Clone, Copy)]
pub struct RunSettings {
    pub evaluate_points: bool,
    pub capture_final_state: bool,
}

impl<'a> RunMetadata<'a> {
    pub fn test(commit: &'a str) -> Self {
        Self {
            commit,
            source_state: "test",
            host: "test",
            cpu_model: "test",
            record_starts: true,
        }
    }
}

pub fn run<T, const S: usize, const G: usize, const M: usize>(
    task: &T,
    kind: AgentKind,
    seed: u64,
    targets: &[u64],
    commit: &str,
    evaluate_points: bool,
) -> RunOutput
where
    T: Task<S, G, M>,
{
    let mut rows = Vec::new();
    let (final_population, final_rng) = run_with_sink(
        task,
        kind,
        seed,
        targets,
        &RunMetadata::test(commit),
        RunSettings {
            evaluate_points,
            capture_final_state: true,
        },
        &mut |row| rows.push(row),
    )
    .expect("state capture enabled");
    RunOutput {
        rows,
        final_population,
        final_rng,
    }
}

pub fn run_with_sink<T, F, const S: usize, const G: usize, const M: usize>(
    task: &T,
    kind: AgentKind,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    settings: RunSettings,
    emit: &mut F,
) -> Option<(String, String)>
where
    T: Task<S, G, M>,
    F: FnMut(Value),
{
    run_with_replay_plan(task, kind, seed, targets, metadata,
        ReplayRunSettings { measurement: settings, replay: ReplayPlan::default() }, emit)
}

pub fn run_with_replay_plan<T, F, const S: usize, const G: usize, const M: usize>(
    task: &T, kind: AgentKind, seed: u64, targets: &[u64],
    metadata: &RunMetadata<'_>, settings: ReplayRunSettings, emit: &mut F,
) -> Option<(String, String)>
where T: Task<S, G, M>, F: FnMut(Value),
{
    run_protocol_with_replay_plan(
        &TaskProtocol::full_pool(task),
        kind,
        seed,
        targets,
        metadata,
        settings,
        emit,
    )
}

pub fn run_protocol_with_sink<T, F, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>,
    kind: AgentKind,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    settings: RunSettings,
    emit: &mut F,
) -> Option<(String, String)>
where
    T: Task<S, G, M>,
    F: FnMut(Value),
{
    run_protocol_with_replay_plan(protocol, kind, seed, targets, metadata,
        ReplayRunSettings { measurement: settings, replay: ReplayPlan::default() }, emit)
}

pub fn run_protocol_with_replay_plan<T, F, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>, kind: AgentKind, seed: u64, targets: &[u64],
    metadata: &RunMetadata<'_>, settings: ReplayRunSettings, emit: &mut F,
) -> Option<(String, String)>
where T: Task<S, G, M>, F: FnMut(Value),
{
    let ReplayRunSettings { measurement: settings, replay: replay_plan } = settings;
    replay_plan.validate();
    if replay_plan != ReplayPlan::default() {
        assert!(matches!(kind, AgentKind::Acs2ErEpisodic | AgentKind::Acs2Her { .. }
            | AgentKind::Acs2HerNontrivial | AgentKind::Acs2HerShortened { .. }
            | AgentKind::Acs2HerValues { .. } | AgentKind::Acs2HerValuesShortened { .. }),
            "replay axes require an episodic learner");
    }
    let task = protocol.training;
    let preset = Preset::thesis();
    let config = preset.config(task.actions());
    let agent_rng = ChaChaRandomSource::from_seed_and_stream(seed, AGENT_STREAM);
    match kind {
        AgentKind::Table(_) | AgentKind::AcsSvl => {
            use crate::agents::baselines::Baseline;
            assert_eq!((S,G,M), (8,2,10), "baselines require maze coordinate goals");
            let mut agent = match kind {
                AgentKind::Table(parameters) => Baseline::Table(acs2_agents::q_learning::Agent::new(
                    config, parameters, agent_rng, task.training_goals().expect("finite maze goals"))),
                _ => Baseline::List(acs2_agents::acs_svl::Agent::new(config, agent_rng)),
            };
            run_goal_agent_protocol_with_sink(protocol, &mut agent, seed, targets, metadata,
                settings.evaluate_points, emit);
            settings.capture_final_state.then(|| agent.snapshot())
        }
        AgentKind::Acs2PerGoalReward => {
            let goals = task.training_goals().expect("per-goal rewards require finite goals");
            let mut agent = crate::agents::online_values::OnlineGoalAgent {
                agent: acs2_agents::acs2_per_goal_reward::Agent::<S, G, M, _>::new(config, goals, agent_rng)
                    .with_truncation_mode(preset.truncation), preset, steps: 0,
            };
            run_goal_agent_protocol_with_sink(protocol, &mut agent, seed, targets, metadata,
                settings.evaluate_points, emit);
            settings.capture_final_state.then(|| (format!("{:?}", agent.agent.population().classifiers()), agent.agent.snapshot()))
        }
        AgentKind::Acs2ErEpisodicPerGoalReward => {
            let goals = task.training_goals().expect("per-goal rewards require an explicit finite goal set");
            let mut agent = crate::agents::EpisodicGoalAgent(
                acs2_agents::acs2er::episodic::PerGoalRewardAgent::<S, G, M, _, _>::new(
                    config, crate::agents::episodic_configuration(preset), goals, agent_rng,
                    ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
                ));
            run_goal_agent_protocol_with_sink(protocol, &mut agent, seed, targets, metadata,
                settings.evaluate_points, emit);
            use acs2_agents::episodic_replay::EpisodicAgent;
            settings.capture_final_state.then(|| (format!("{:?}", agent.0.learner().population().classifiers()),
                agent.0.learner().snapshot()))
        }
        AgentKind::Acs2HerShortenedPerGoalReward | AgentKind::Acs2TuHer(_) => {
            let goals = task.training_goals().expect("per-goal rewards require an explicit finite goal set");
            let utility = match kind {
                AgentKind::Acs2TuHer(parameters) => Some((parameters, UtilityRandom::seeded(seed, parameters))),
                _ => None,
            };
            let mut agent = acs2_agents::acs2tuher::Agent::<S, G, M, _, _>::new(
                config, crate::agents::episodic_configuration(preset), goals, agent_rng,
                ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
                utility,
            );
            if matches!(kind, AgentKind::Acs2TuHer(parameters) if parameters.alp_diagnostics) {
                agent = agent.with_write_distances(write_distances(task, goals));
            }
            let mut agent = crate::agents::EpisodicGoalAgent(agent);
            run_goal_agent_protocol_with_sink(protocol, &mut agent, seed, targets, metadata,
                settings.evaluate_points, emit);
            use acs2_agents::episodic_replay::EpisodicAgent;
            settings.capture_final_state.then(|| (format!("{:?}", agent.0.learner().population().classifiers()),
                agent.0.snapshot()))
        }
        AgentKind::Acs2TuHerAdaptive => run_protocol_with_share_policy(
            protocol, seed, targets, metadata, settings,
            ShareRun { policy: SharePolicy::Adaptive, write_distances: true, total_grid: false }, emit,
        ),
        AgentKind::Acs2TuHerGreedyAdaptive => run_protocol_with_share_policy(
            protocol, seed, targets, metadata, settings,
            ShareRun { policy: SharePolicy::Greedy { constant: None }, write_distances: true, total_grid: true }, emit,
        ),
        AgentKind::Acs2TuHerScheduled | AgentKind::Acs2TuHerGreedyScheduled =>
            panic!("the scheduled arm requires a registered schedule"),
        AgentKind::Acs2Vcp(preset) => {
            let mut agent = crate::agents::vcp::VcpGoalAgent {
                agent: acs2_agents::acs2vcp::Agent::<S, G, M, _, _, _>::seeded(
                    config, crate::agents::episodic_configuration(Preset::thesis()), preset.parameters(), seed, AGENT_STREAM,
                ),
                preset,
                training_disagreement: Default::default(),
            };
            run_goal_agent_protocol_with_sink(protocol, &mut agent, seed, targets, metadata, settings.evaluate_points, emit);
            settings.capture_final_state.then(|| (format!("{:?}", agent.agent.heads().iter().map(|head| head.population().classifiers()).collect::<Vec<_>>()), agent.snapshot()))
        }
        AgentKind::Acs2 => {
            let mut agent = CoreAgent {
                agent: Agent::<M, _>::new(config, agent_rng)
                    .with_truncation_mode(preset.truncation),
                preset,
                replay: false,
                steps: 0,
                updates: 0,
            };
            run_goal_agent_protocol_with_sink(
                protocol,
                &mut agent,
                seed,
                targets,
                metadata,
                settings.evaluate_points,
                emit,
            );
            settings.capture_final_state.then(|| {
                let state = acs2_core::checkpoint::Checkpointed::capture(&agent.agent);
                (
                    format!("{:?}", state.population),
                    format!("{:?}", state.rng),
                )
            })
        }
        AgentKind::Acs2Er => {
            let replay = ReplayConfiguration {
                buffer_size: preset.replay_capacity,
                min_samples: preset.replay_warmup,
                samples_number: preset.replay_updates_per_step,
            };
            let mut agent = CoreAgent {
                agent: Acs2ErAgent::<M, _>::new(config, replay, agent_rng)
                    .with_truncation_mode(preset.truncation),
                preset,
                replay: true,
                steps: 0,
                updates: 0,
            };
            run_goal_agent_protocol_with_sink(
                protocol,
                &mut agent,
                seed,
                targets,
                metadata,
                settings.evaluate_points,
                emit,
            );
            settings.capture_final_state.then(|| {
                let state = acs2_core::checkpoint::Checkpointed::capture(&agent.agent);
                (
                    format!("{:?}", state.population),
                    format!("{:?}", state.rng),
                )
            })
        }
        AgentKind::Acs2ErOneUpdate => {
            let replay = acs2_agents::acs2er::one_update::OneUpdateConfiguration {
                capacity: preset.replay_capacity,
                warmup: preset.replay_warmup,
            };
            let mut adapter = crate::agents::OneUpdateAdapter(CoreAgent {
                agent: acs2_agents::acs2er::one_update::Agent::<M, _>::new(
                    config,
                    replay,
                    preset.truncation,
                    agent_rng,
                ),
                preset: Preset {
                    replay_updates_per_step: 1,
                    ..preset
                },
                replay: true,
                steps: 0,
                updates: 0,
            });
            run_goal_agent_protocol_with_sink(
                protocol,
                &mut adapter,
                seed,
                targets,
                metadata,
                settings.evaluate_points,
                emit,
            );
            settings.capture_final_state.then(|| {
                let state = adapter.0.agent.captured_state();
                (
                    format!("{:?}", state.population),
                    format!("{:?}", state.rng),
                )
            })
        }
        AgentKind::Acs2ErEpisodic => {
            use acs2_agents::episodic_replay::EpisodicAgent;
            let mut agent = crate::agents::EpisodicGoalAgent(acs2_agents::acs2er::episodic::Agent::<
                S,
                G,
                M,
                _,
                _,
            >::new(
                config,
                crate::agents::episodic_configuration(preset),
                agent_rng,
                ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
            ));
            agent.0.learner_mut().set_replay_plan(replay_plan, crate::replay_plan::order_rng(replay_plan, seed));
            run_goal_agent_protocol_with_sink(
                protocol,
                &mut agent,
                seed,
                targets,
                metadata,
                settings.evaluate_points,
                emit,
            );
            settings.capture_final_state.then(|| {
                (
                    format!("{:?}", agent.0.learner().population().classifiers()),
                    agent.0.learner().snapshot(),
                )
            })
        }
        AgentKind::Acs2Her { .. } | AgentKind::Acs2HerNontrivial | AgentKind::Acs2HerShortenedGoalRules | AgentKind::Acs2HerShortenedRandomRules | AgentKind::Acs2HerShortened { .. } | AgentKind::Acs2HerValues { .. } | AgentKind::Acs2HerValuesShortened { .. } => {
            use acs2_agents::episodic_replay::EpisodicAgent;
            let variant = match kind {
                AgentKind::Acs2Her { proportion } => acs2_agents::acs2her::Preset::Acs2Her { proportion },
                AgentKind::Acs2HerNontrivial => acs2_agents::acs2her::Preset::Acs2HerNontrivial,
                AgentKind::Acs2HerShortenedGoalRules => acs2_agents::acs2her::Preset::Acs2HerShortenedGoalRules,
                AgentKind::Acs2HerShortenedRandomRules => acs2_agents::acs2her::Preset::Acs2HerShortenedRandomRules,
                AgentKind::Acs2HerShortened { proportion } => acs2_agents::acs2her::Preset::Acs2HerShortened { proportion },
                AgentKind::Acs2HerValues { proportion } => {
                    acs2_agents::acs2her::Preset::Acs2HerValues { proportion }
                }
                AgentKind::Acs2HerValuesShortened { proportion } => {
                    acs2_agents::acs2her::Preset::Acs2HerValuesShortened { proportion }
                }
                _ => unreachable!(),
            };
            let mut agent =
                crate::agents::EpisodicGoalAgent(acs2_agents::acs2her::Agent::<S, G, M, _, _>::new(
                    config,
                    crate::agents::episodic_configuration(preset),
                    variant,
                    agent_rng,
                    ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
                ));
            if kind == AgentKind::Acs2HerShortenedRandomRules {
                assert_eq!(S, 8);
                assert_eq!(G, 2);
                assert_eq!(task.encoding(), "coordinates");
                agent.0.learner_mut().set_random_rule_updates(
                    crate::reward_dose::registered(task.name()),
                    ChaChaRandomSource::from_seed_and_stream(seed, acs2_agents::acs2her::random_rules::SKIP_STREAM),
                );
            }
            agent.0.learner_mut().set_replay_plan(replay_plan, crate::replay_plan::order_rng(replay_plan, seed));
            run_goal_agent_protocol_with_sink(
                protocol,
                &mut agent,
                seed,
                targets,
                metadata,
                settings.evaluate_points,
                emit,
            );
            settings.capture_final_state.then(|| {
                (
                    format!("{:?}", agent.0.learner().population().classifiers()),
                    agent.0.learner().snapshot(),
                )
            })
        }
    }
}

type TuGoalAgent<const S: usize, const G: usize, const M: usize> =
    crate::agents::EpisodicGoalAgent<
        acs2_agents::acs2tuher::Agent<S, G, M, ChaChaRandomSource, ChaChaRandomSource>,
    >;

pub struct ShareRun {
    pub policy: SharePolicy,
    pub write_distances: bool,
    pub total_grid: bool,
}

pub fn run_protocol_with_share_policy<T, F, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    settings: RunSettings,
    share: ShareRun,
    emit: &mut F,
) -> Option<(String, String)>
where
    T: Task<S, G, M>,
    F: FnMut(Value),
{
    use acs2_agents::episodic_replay::EpisodicAgent;

    let task = protocol.training;
    let goals = task.training_goals().expect("TU share requires an explicit finite goal set");
    let preset = Preset::thesis();
    let constant = share.policy.constant();
    let plays_probes = share.policy.plays_probes();
    assert!(!share.total_grid || plays_probes);
    let probe = (plays_probes || matches!(share.policy, SharePolicy::GreedyScheduled(_)))
        .then_some(ProbePlan {
            plays_probes,
            total_grid: share.total_grid,
            observe: |agent: &mut TuGoalAgent<S, G, M>, success| {
                agent.0.observe_greedy_probe(success);
            },
            signal: |agent: &TuGoalAgent<S, G, M>| agent.0.greedy_share_signal(),
        });
    let parameters = UtilityConfiguration {
        tu_share: constant.unwrap_or(0.5),
        goal_reach_counters: constant.is_none() || share.write_distances,
        ..UtilityConfiguration::pilot(UtilityMeasure::RandomGoal)
    };
    let mut agent = acs2_agents::acs2tuher::Agent::<S, G, M, _, _>::new(
        preset.config(task.actions()),
        crate::agents::episodic_configuration(preset),
        goals,
        ChaChaRandomSource::from_seed_and_stream(seed, AGENT_STREAM),
        ChaChaRandomSource::from_seed_and_stream(seed, acs2_trajectory::SAMPLER_STREAM),
        Some((parameters, UtilityRandom::seeded(seed, parameters))),
    )
    .with_share_policy(share.policy, targets);
    if share.write_distances {
        agent = agent.with_write_distances(write_distances(task, goals));
    }
    let mut agent = crate::agents::EpisodicGoalAgent(agent);
    run_goal_agent_protocol(protocol, &mut agent, seed, targets, metadata,
        RunMode { evaluate_points: settings.evaluate_points, probe }, emit);
    settings.capture_final_state.then(|| (format!("{:?}", agent.0.learner().population().classifiers()),
        agent.0.snapshot()))
}

fn write_distances<T: Task<S, G, M>, const S: usize, const G: usize, const M: usize>(
    task: &T,
    goals: &[Goal<G>],
) -> WriteDistances<G> {
    let distances = task.states().into_iter().flat_map(|state| {
        let start = task.achieved(state);
        goals.iter().map(move |goal| ((start, *goal), task.distance(state, goal)))
    }).collect();
    WriteDistances::new(distances)
}

pub fn run_goal_agent<T, A, const S: usize, const G: usize, const M: usize>(
    task: &T,
    agent: &mut A,
    seed: u64,
    targets: &[u64],
    commit: &str,
    evaluate_points: bool,
) -> Vec<Value>
where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
{
    let mut rows = Vec::new();
    run_goal_agent_with_sink(
        task,
        agent,
        seed,
        targets,
        &RunMetadata::test(commit),
        evaluate_points,
        &mut |row| rows.push(row),
    );
    rows
}

pub fn run_goal_agent_with_sink<T, A, F, const S: usize, const G: usize, const M: usize>(
    task: &T,
    agent: &mut A,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    evaluate_points: bool,
    emit: &mut F,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    F: FnMut(Value),
{
    run_goal_agent_protocol_with_sink(
        &TaskProtocol::full_pool(task),
        agent,
        seed,
        targets,
        metadata,
        evaluate_points,
        emit,
    )
}

pub fn run_goal_agent_protocol_with_sink<T, A, F, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>,
    agent: &mut A,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    evaluate_points: bool,
    emit: &mut F,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    F: FnMut(Value),
{
    run_goal_agent_protocol(protocol, agent, seed, targets, metadata,
        RunMode { evaluate_points, probe: None }, emit);
}

struct RunMode<A> {
    evaluate_points: bool,
    probe: Option<ProbePlan<A>>,
}

fn run_goal_agent_protocol<T, A, F, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>,
    agent: &mut A,
    seed: u64,
    targets: &[u64],
    metadata: &RunMetadata<'_>,
    mode: RunMode<A>,
    emit: &mut F,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    F: FnMut(Value),
{
    let task = protocol.training;
    let environment = task.environment(ChaChaRandomSource::from_seed_and_stream(
        seed,
        ENVIRONMENT_STREAM,
    ));
    let mut env = TrainingEnvironment::new(
        task,
        environment,
        ChaChaRandomSource::from_seed_and_stream(seed, POOL_STREAM),
    );
    if let Some(goals) = task.training_goals() {
        agent.register_training_goals(goals);
    }
    let blocks: Vec<_> = protocol
        .evaluations
        .iter()
        .map(|block| {
            let pairs = block.task.pairs();
            let refs = reference(block.task, &pairs);
            EvaluationPlan {
                name: block.name,
                task: block.task,
                pairs,
                refs,
            }
        })
        .collect();
    let plan = RunPlan {
        blocks: &blocks,
        registration: protocol.registration.as_ref(),
        second_test: protocol.second_test,
        seed,
        targets,
        metadata,
        evaluate_points: mode.evaluate_points,
    };
    run_inner(task, agent, &mut env, plan, mode.probe, emit)
}

pub fn assert_evaluation_read_only<
    T,
    A,
    Make,
    Snapshot,
    const S: usize,
    const G: usize,
    const M: usize,
>(
    task: &T,
    seed: u64,
    targets: &[u64],
    make_agent: Make,
    snapshot: Snapshot,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    Make: Fn() -> A,
    Snapshot: Fn(&A) -> String,
{
    assert_protocol_evaluation_read_only(
        &TaskProtocol::full_pool(task),
        seed,
        targets,
        make_agent,
        snapshot,
    )
}

pub fn assert_protocol_evaluation_read_only<
    T,
    A,
    Make,
    Snapshot,
    const S: usize,
    const G: usize,
    const M: usize,
>(
    protocol: &TaskProtocol<'_, T>,
    seed: u64,
    targets: &[u64],
    make_agent: Make,
    snapshot: Snapshot,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    Make: Fn() -> A,
    Snapshot: Fn(&A) -> String,
{
    let mut evaluated = make_agent();
    let mut control = make_agent();
    let metadata = RunMetadata::test("test");
    let mut evaluated_rows = Vec::new();
    let mut control_rows = Vec::new();
    run_goal_agent_protocol_with_sink(
        protocol,
        &mut evaluated,
        seed,
        targets,
        &metadata,
        true,
        &mut |row| evaluated_rows.push(row),
    );
    run_goal_agent_protocol_with_sink(
        protocol,
        &mut control,
        seed,
        targets,
        &metadata,
        false,
        &mut |row| control_rows.push(row),
    );
    assert_eq!(snapshot(&evaluated), snapshot(&control));
    for (evaluated, control) in evaluated_rows.iter().zip(&control_rows) {
        for key in [
            "actual_steps",
            "episodes",
            "online_updates",
            "replay_updates",
            "match_formations_train",
            "classifier_perception_tests_train",
            "population_classifiers",
            "population_numerosity",
            "population_logical_bytes",
            "population_mark_entries",
            "replay_samples",
            "replay_logical_bytes",
            "replay_diagnostics",
            "learning_update_counts",
            "trajectory_logical_bytes",
        ] {
            assert_eq!(evaluated[key], control[key], "evaluation changed {key}");
        }
    }
}

struct EvaluationPlan<'a, T: Task<S, G, M>, const S: usize, const G: usize, const M: usize> {
    name: &'static str,
    task: &'a T,
    pairs: Vec<Pair<T::State, G>>,
    refs: Reference,
}

struct RunPlan<'a, T: Task<S, G, M>, const S: usize, const G: usize, const M: usize> {
    blocks: &'a [EvaluationPlan<'a, T, S, G, M>],
    registration: Option<&'a Value>,
    second_test: Option<&'a T>,
    seed: u64,
    targets: &'a [u64],
    metadata: &'a RunMetadata<'a>,
    evaluate_points: bool,
}

struct MatchCountGuard;

impl MatchCountGuard {
    fn new() -> Self {
        start_match_counting();
        Self
    }
}

impl Drop for MatchCountGuard {
    fn drop(&mut self) {
        stop_match_counting();
    }
}

fn share_mean(draws: u64, sum: f64) -> Value {
    json!({"draws": draws, "lambda_sum": sum,
           "mean_lambda": (draws > 0).then(|| sum / draws as f64)})
}

#[derive(Default)]
struct CheckpointTotals {
    eval_elapsed: Duration,
    second_test_cpu_seconds: f64,
}

struct Checkpoint<'a> {
    target: u64,
    nominal_interval: Option<usize>,
    train_elapsed: Duration,
    match_counts: MatchCounters,
    previous_share_totals: &'a mut DrawWeight,
    probe: Option<Value>,
}

fn stop_training_counts(cumulative: &mut MatchCounters) {
    let interval = stop_match_counting().expect("active training counters");
    cumulative.formations += interval.formations;
    cumulative.classifier_tests += interval.classifier_tests;
}

fn run_inner<T, A, F, const S: usize, const G: usize, const M: usize>(
    task: &T,
    agent: &mut A,
    env: &mut TrainingEnvironment<'_, T, S, G, M>,
    plan: RunPlan<'_, T, S, G, M>,
    probe_plan: Option<ProbePlan<A>>,
    emit: &mut F,
) where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
    F: FnMut(Value),
{
    let mut cumulative = MatchCounters::default();
    let mut train_elapsed = Duration::ZERO;
    let knowledge = task.knowledge_transitions();
    let _counter = MatchCountGuard::new();
    let mut registered = CheckpointTotals::default();
    let mut total_grid = CheckpointTotals::default();
    let mut previous_share_totals = DrawWeight::default();
    let mut total_targets = plan.targets.iter().copied().peekable();
    let mut probe = probe_plan.as_ref().filter(|plan| plan.plays_probes)
        .map(|_| Probe::new(task, plan.seed));
    for (point, &target) in plan.targets.iter().enumerate() {
        let mut train_started = Instant::now();
        while env.steps < target {
            let previous_total = env.steps + probe.as_ref().map_or(0, |probe| probe.totals.interactions);
            env.begin_episode();
            agent.train_episode(env, env.steps);
            env.end_episode();
            if let Some((probe, settings)) = probe.as_mut().zip(probe_plan.as_ref()) {
                let total_due = |totals: ProbeTotals, target| {
                    settings.total_grid && env.steps + totals.interactions >= target
                };
                if probe.due(env.steps) || total_targets.peek().is_some_and(|&target| total_due(probe.totals, target)) {
                    train_elapsed += train_started.elapsed();
                    stop_training_counts(&mut cumulative);
                    while probe.due(env.steps) {
                        let outcome = probe.episode(task, agent);
                        (settings.observe)(agent, outcome);
                    }
                    while total_targets.peek().is_some_and(|&target| total_due(probe.totals, target)) {
                        let mut probe_row = probe.totals.json(env.steps, (settings.signal)(agent), "total");
                        probe_row["previous_boundary_total_interactions"] = json!(previous_total);
                        let checkpoint = Checkpoint {
                            target: total_targets.next().unwrap(),
                            nominal_interval: None,
                            train_elapsed,
                            match_counts: cumulative,
                            previous_share_totals: &mut previous_share_totals,
                            probe: Some(probe_row),
                        };
                        emit(checkpoint_row(agent, env, &plan, knowledge.as_deref(), checkpoint, &mut total_grid));
                    }
                    start_match_counting();
                    train_started = Instant::now();
                }
            }
        }
        train_elapsed += train_started.elapsed();
        stop_training_counts(&mut cumulative);
        let checkpoint = Checkpoint {
            target,
            nominal_interval: Some(point),
            train_elapsed,
            match_counts: cumulative,
            previous_share_totals: &mut previous_share_totals,
            probe: probe_plan.as_ref().map(|settings| {
                let totals = probe.as_ref().map_or_else(ProbeTotals::default, |probe| probe.totals);
                totals.json(env.steps, (settings.signal)(agent), "training")
            }),
        };
        emit(checkpoint_row(agent, env, &plan, knowledge.as_deref(), checkpoint, &mut registered));
        start_match_counting();
    }
}

fn checkpoint_row<T, A, const S: usize, const G: usize, const M: usize>(
    agent: &A,
    env: &TrainingEnvironment<'_, T, S, G, M>,
    plan: &RunPlan<'_, T, S, G, M>,
    knowledge_transitions: Option<&[Transition<M>]>,
    checkpoint: Checkpoint<'_>,
    totals: &mut CheckpointTotals,
) -> Value
where
    T: Task<S, G, M>,
    A: GoalAgent<S, G, M>,
{
    let Checkpoint { target, nominal_interval, train_elapsed, match_counts: cumulative,
        previous_share_totals, probe } = checkpoint;
    let task = env.task;
    let eval_started = Instant::now();
    let block = &plan.blocks[0];
    let pairs = &block.pairs;
    let refs = block.refs;
    let eval = if plan.evaluate_points {
        evaluate(
            block.task,
            agent,
            pairs,
            plan.seed,
            Preset::thesis().config(block.task.actions()).gamma,
            plan.metadata.record_starts,
        )
    } else {
        EvalResult::default()
    };
    let mut row = json!({
        "schema": 5, "commit": plan.metadata.commit, "source_state": plan.metadata.source_state,
        "host": plan.metadata.host, "cpu_model": plan.metadata.cpu_model,
        "task": task.name(), "cap": task.cap(), "goal_encoding": task.encoding(), "goal_pool": task.pool_label(),
        "agent": agent.name(), "evaluated_policy": agent.declared_policy(), "seed": plan.seed, "nominal_step": target,
        "actual_steps": env.steps, "max_overshoot_exclusive": task.cap(), "episodes": env.episodes,
        "evaluation_distribution": if task.sampled_evaluation() { "fixed_seed_sample" } else { "exhaustive_exact_weights" },
        "evaluation_sample_seed": if task.sampled_evaluation() { Some(0u64) } else { None },
        "evaluation_sample_stream": if task.sampled_evaluation() { Some(5u64) } else { None },
        "evaluation_pairs": pairs.len(),
        "evaluation_standard_error": if task.sampled_evaluation() { (eval.success * (1.0 - eval.success) / pairs.len() as f64).sqrt() } else { 0.0 },
        "success": eval.success, "mean_success_steps": eval.successful_steps, "mean_success_steps_over_shortest": eval.successful_step_ratio,
        "value_diagnostics": {"all": {"mean_first_action_estimate": eval.estimated_first_action_value,
            "mean_discounted_return": eval.discounted_return, "mean_estimate_minus_return": eval.value_gap},
            "successful": if eval.success > 0.0 { Some(json!({"mean_first_action_estimate": eval.successful_estimated_first_action_value,
                "mean_discounted_return": eval.successful_discounted_return,
                "mean_estimate_minus_return": eval.successful_value_gap})) } else { None }},
        "starts": eval.starts, "reference_distribution": if task.sampled_evaluation() { "fixed_seed_sample" } else { "task_start_goal_distribution" },
        "random_floor": refs.random_success, "reachable_within_cap": refs.reachable_within_cap,
        "reachable_after_cap": refs.reachable_after_cap, "unreachable_or_ambiguous": refs.unreachable_or_ambiguous,
        "online_updates": agent.online_updates(), "replay_updates": agent.replay_updates(),
        "match_formations_train": cumulative.formations, "classifier_perception_tests_train": cumulative.classifier_tests,
        "population_classifiers": agent.population_classifiers(), "population_numerosity": agent.population_numerosity(),
        "population_logical_bytes": agent.population_logical_bytes(),
        "population_mark_entries": agent.population_mark_entries(),
        "population_known_bytes_lower_bound": agent.population_logical_bytes() + agent.population_mark_entries() * size_of::<Symbol>(),
        "classifier_size_bytes": size_of::<Classifier<M>>(), "replay_sample_size_bytes": size_of::<ReplaySample<M>>(),
        "replay_samples": agent.replay_samples(), "replay_logical_bytes": agent.replay_logical_bytes(),
        "trajectory_logical_bytes": agent.trajectory_logical_bytes(), "replay_diagnostics": agent.replay_diagnostics(), "wall_seconds_train": train_elapsed.as_secs_f64(),
        "wall_seconds_eval": totals.eval_elapsed.as_secs_f64(), "wall_seconds_total": (train_elapsed + totals.eval_elapsed).as_secs_f64(),
        "preset": Preset::thesis().json(task.actions()), "agent_parameters": agent.agent_parameters()
    });
    if let Some(probe) = probe {
        row["evaluation_grid"] = probe["grid"].clone();
        row["total_interactions"] = probe["total_interactions"].clone();
        row["greedy_probe"] = probe;
    }
    if let Some(store) = agent.value_store() {
        row["value_store"] = store;
        if matches!(agent.name(), "q_learning" | "q_learning_all_goals") {
            row["classifier_size_bytes"] = json!(0);
        }
    }
    if let Some(counts) = agent.learning_update_counts() {
        row["learning_update_counts"] = counts;
    }
    if let Some(mut stats) = agent.trajectory_utility() {
        let share = stats.share.take();
        let mut utility = crate::agents::trajectory_utility::measurements(stats);
        if let Some(share) = share {
            let cumulative = share.cumulative;
            let nominal = nominal_interval.map(|point| share.nominal_intervals[point]);
            utility["share"] = json!({
                "training_episodes": share.episodes,
                "successful_training_episodes": share.successes,
                "smoothed_success": share.smoothed_success,
                "lambda": share.lambda,
                "cumulative": share_mean(cumulative.draws, cumulative.sum),
                "since_previous_checkpoint": share_mean(cumulative.draws - previous_share_totals.draws,
                    cumulative.sum - previous_share_totals.sum),
                "nominal_interval": nominal.map(|nominal| share_mean(nominal.draws, nominal.sum)),
            });
            if nominal_interval.is_some() {
                *previous_share_totals = cumulative;
            }
        }
        row["trajectory_utility"] = utility;
    }
    if let Some(mut counters) = agent.goal_reach() {
        if let Some(share) = row["trajectory_utility"].get("share") {
            counters["tu_share"] = share["lambda"].clone();
            counters["requested_tu_share"] = json!(share["cumulative"]["mean_lambda"]
                .as_f64().map(|lambda| lambda * (2.0 / 3.0)));
        }
        row["goal_reach"] = counters;
    }
    if let Some(stats) = agent.tu_alp_measurements() {
        row["tu_alp"] = stats;
    }
    if let Some(heads) = &eval.heads {
        row["heads"] = json!(heads.iter().map(|head| evaluation_json(head, pairs.len(), refs)).collect::<Vec<_>>());
    }
    if let Some(registration) = plan.registration {
        let mut blocks = serde_json::Map::new();
        blocks.insert(block.name.to_owned(), evaluation_fields(&mut row));
        for block in &plan.blocks[1..] {
            let extended = (block.name == "test").then_some(plan.second_test).flatten();
            let eval = if plan.evaluate_points {
                evaluate_with_test_cap(
                    block.task,
                    agent,
                    &block.pairs,
                    plan.seed,
                    Preset::thesis().config(block.task.actions()).gamma,
                    plan.metadata.record_starts,
                    extended,
                )
            } else {
                EvalResult::default()
            };
            if let Some(test) = &eval.capped_test {
                totals.second_test_cpu_seconds += test.cpu_seconds;
                row["test_caps"] = json!({
                    "registered": {
                        "cap": block.task.cap(),
                        "success": eval.success,
                        "mean_steps": test.registered_steps,
                        "mean_shortest_path": test.shortest_path,
                        "mean_steps_over_shortest": test.registered_steps / test.shortest_path,
                    },
                    "extended": {
                        "cap": extended.unwrap().cap(),
                        "success": test.extended_success,
                        "mean_steps": test.extended_steps,
                        "mean_shortest_path": test.shortest_path,
                        "mean_steps_over_shortest": test.extended_steps / test.shortest_path,
                        "starts": test.starts,
                        "heads": test.heads,
                        "cumulative_cpu_seconds": totals.second_test_cpu_seconds,
                    }
                });
            }
            blocks.insert(
                block.name.to_owned(),
                evaluation_json(&eval, block.pairs.len(), block.refs),
            );
        }
        row["goal_protocol"] = registration.clone();
        row["evaluation_blocks"] = Value::Object(blocks);
    } else {
        row["goal_protocol"] = json!({"id": "full_pool"});
        row["evaluation_blocks"] = Value::Null;
    }
    row["knowledge"] = json!(knowledge_transitions.and_then(|transitions| {
        if plan.evaluate_points {
            agent.knowledge(transitions)
        } else {
            None
        }
    }));
    row["knowledge_transition_goal_pairs"] =
        json!(knowledge_transitions.map(<[_]>::len));
    if let Some(diagnostics) = agent.ensemble_diagnostics(if plan.evaluate_points { knowledge_transitions } else { None }) {
        row["ensemble"] = diagnostics;
    }
    if plan.evaluate_points && agent.evaluation_heads() > 1 {
        for block in plan.blocks {
            let diagnostic = block.task.evaluation_knowledge_transitions()
                .and_then(|transitions| agent.head_disagreement(&transitions));
            if let Some(diagnostic) = diagnostic {
                if plan.registration.is_some() {
                    row["evaluation_blocks"][block.name]["head_disagreement"] = diagnostic;
                } else {
                    row["head_disagreement"] = diagnostic;
                }
            }
        }
    }
    totals.eval_elapsed += eval_started.elapsed();
    row["wall_seconds_eval"] = json!(totals.eval_elapsed.as_secs_f64());
    row["wall_seconds_total"] = json!((train_elapsed + totals.eval_elapsed).as_secs_f64());
    row
}

fn evaluation_fields(row: &mut Value) -> Value {
    let mut block = serde_json::Map::new();
    for key in [
        "evaluation_distribution",
        "evaluation_sample_seed",
        "evaluation_sample_stream",
        "evaluation_pairs",
        "evaluation_standard_error",
        "success",
        "mean_success_steps",
        "mean_success_steps_over_shortest",
        "value_diagnostics",
        "starts",
        "reference_distribution",
        "random_floor",
        "reachable_within_cap",
        "reachable_after_cap",
        "unreachable_or_ambiguous",
    ] {
        block.insert(
            key.to_owned(),
            row.as_object_mut().unwrap().remove(key).unwrap(),
        );
    }
    if let Some(heads) = row.as_object_mut().unwrap().remove("heads") {
        block.insert("heads".to_owned(), heads);
    }
    Value::Object(block)
}

fn evaluation_json(eval: &EvalResult, pairs: usize, refs: Reference) -> Value {
    let mut result = json!({
        "evaluation_distribution": "exhaustive_exact_weights", "evaluation_sample_seed": null,
        "evaluation_sample_stream": null, "evaluation_pairs": pairs, "evaluation_standard_error": 0.0,
        "success": eval.success, "mean_success_steps": eval.successful_steps,
        "mean_success_steps_over_shortest": eval.successful_step_ratio,
        "value_diagnostics": {"all": {"mean_first_action_estimate": eval.estimated_first_action_value,
            "mean_discounted_return": eval.discounted_return, "mean_estimate_minus_return": eval.value_gap},
            "successful": if eval.success > 0.0 { Some(json!({"mean_first_action_estimate": eval.successful_estimated_first_action_value,
                "mean_discounted_return": eval.successful_discounted_return, "mean_estimate_minus_return": eval.successful_value_gap})) } else { None }},
        "starts": eval.starts, "reference_distribution": "task_start_goal_distribution",
        "random_floor": refs.random_success, "reachable_within_cap": refs.reachable_within_cap,
        "reachable_after_cap": refs.reachable_after_cap, "unreachable_or_ambiguous": refs.unreachable_or_ambiguous
    });
    if let Some(heads) = &eval.heads {
        result["heads"] = json!(heads.iter().map(|head| evaluation_json(head, pairs, refs)).collect::<Vec<_>>());
    }
    result
}

#[cfg(test)]
mod capped_test_tests;
pub mod shared_population;

pub mod value_and_rule_sharing;
