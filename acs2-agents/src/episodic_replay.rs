use crate::acs2tuher::{CopyLearning, TuCopyUpdate};
use acs2_core::learning::replay::{replay_learning_step, ReplaySample};
use acs2_core::trial::TruncationMode;
use acs2_core::learning::action_selection::{ActionSelector, BestAction, EpsilonGreedy};
use acs2_core::learning::rl::{
    apply_reinforcement_learning, BootstrapEstimator, MaxFitnessBootstrap,
};
use acs2_core::ports::environment::Environment;
use acs2_core::ports::goal::{Goal, GoalLayout, GoalStart, GoalStep};
use acs2_core::representation::perception::Perception;
use acs2_core::representation::population::Population;
use acs2_core::support::config::Configuration;
use acs2_core::support::rng::RandomSource;
use acs2_trajectory::{
    DrawRoute, DrawnSample, EpisodeId, GoalEvaluator, SampleOrigin, Sampler, SamplerConfiguration,
    TrajectoryStore,
};

mod plan;
pub use plan::{PassCounts, ReplayOrder, ReplayPlan, ReplaySchedule, ScheduleCounts, ORDER_STREAM};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EpisodicConfiguration {
    pub capacity: usize,
    pub warmup: usize,
    pub updates_per_step: usize,
    pub truncation: TruncationMode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyUpdate {
    Full,
    ValuesOnly,
    GoalRules,
    RandomRules,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UpdateCounts {
    pub full: u64,
    pub values_only: u64,
    pub skipped_warmup_steps: u64,
    pub environment_steps: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WallCounters {
    pub relabeled_draws: u64,
    pub unchanged_state: u64,
    pub unchanged_state_terminal: u64,
}

impl WallCounters {
    pub fn observe<const G: usize, const M: usize>(
        &mut self,
        drawn: &DrawnSample<G, M>,
        achieved_before: &Goal<G>,
        achieved_after: &Goal<G>,
    ) {
        if drawn.provenance.origin != SampleOrigin::Relabeled {
            return;
        }
        self.relabeled_draws += 1;
        if drawn.scored.sample.state == drawn.scored.sample.next_state
            && achieved_before == achieved_after
        {
            self.unchanged_state += 1;
            self.unchanged_state_terminal += u64::from(drawn.scored.outcome.terminated);
        }
    }
}

pub trait ReplayEnvironment<const S: usize, const G: usize, const M: usize>:
    Environment<M> + GoalEvaluator<S, G>
{
    fn episode_start(&self) -> GoalStart<S, G>;
    fn last_step(&self) -> GoalStep<S, G>;
}

pub struct EpisodicReplay<const S: usize, const G: usize, const M: usize, R, P> {
    population: Population<M>,
    config: Configuration,
    replay: EpisodicConfiguration,
    copy_update: CopyUpdate,
    store: TrajectoryStore<S, G>,
    rng: R,
    sampler: Sampler<P>,
    counts: UpdateCounts,
    walls: WallCounters,
    reward_updates: crate::acs2her::goal_rules::RewardUpdateCounts,
    plan: ReplayPlan,
    order_rng: Option<P>,
    random_rule_updates: Option<crate::acs2her::random_rules::RandomRuleUpdates<P>>,
    passes: PassCounts,
    schedule_counts: ScheduleCounts,
    per_goal_rewards: Option<crate::per_goal_reward::PerGoalRewards<G>>,
}

impl<const S: usize, const G: usize, const M: usize, R: RandomSource, P: RandomSource>
    EpisodicReplay<S, G, M, R, P>
{
    pub fn new(
        config: Configuration,
        replay: EpisodicConfiguration,
        sampler: SamplerConfiguration,
        copy_update: CopyUpdate,
        rng: R,
        sampler_rng: P,
    ) -> Self {
        assert!(replay.capacity > 0 && replay.warmup > 0 && replay.warmup <= replay.capacity);
        assert!(replay.updates_per_step > 0);
        assert_eq!(
            sampler.truncation, replay.truncation,
            "sampler and agent truncation must agree"
        );
        Self {
            population: Population::new(),
            config,
            replay,
            copy_update,
            store: TrajectoryStore::new(replay.capacity),
            rng,
            sampler: Sampler::new(sampler, sampler_rng),
            counts: UpdateCounts::default(),
            walls: WallCounters::default(),
            reward_updates: Default::default(),
            plan: ReplayPlan::default(),
            order_rng: None,
            random_rule_updates: None,
            passes: PassCounts::default(),
            schedule_counts: ScheduleCounts::default(),
            per_goal_rewards: None,
        }
    }

    pub fn with_population(mut self, population: Population<M>) -> Self {
        assert_eq!(self.counts.environment_steps, 0);
        if let Some(rewards) = &mut self.per_goal_rewards {
            rewards.initialize_general(population.len(), &self.config);
        }
        self.population = population;
        self
    }

    pub fn with_per_goal_rewards(mut self, goals: &[acs2_core::ports::goal::Goal<G>]) -> Self {
        assert_eq!(self.counts, UpdateCounts::default());
        assert_eq!(self.copy_update, CopyUpdate::Full);
        assert!(self.per_goal_rewards.is_none());
        self.per_goal_rewards = Some(crate::per_goal_reward::PerGoalRewards::new(
            goals, &self.config, self.population.len(),
        ));
        self
    }

    pub fn per_goal_rewards(&self) -> Option<&crate::per_goal_reward::PerGoalRewards<G>> {
        self.per_goal_rewards.as_ref()
    }

    pub fn per_goal_rewards_mut(&mut self) -> Option<&mut crate::per_goal_reward::PerGoalRewards<G>> {
        self.per_goal_rewards.as_mut()
    }

    pub fn set_random_rule_updates(
        &mut self,
        parameters: crate::acs2her::random_rules::RandomRuleConfiguration,
        rng: P,
    ) {
        assert_eq!(self.copy_update, CopyUpdate::RandomRules);
        assert_eq!(self.counts, UpdateCounts::default());
        assert!(self.random_rule_updates.is_none());
        self.random_rule_updates = Some(crate::acs2her::random_rules::RandomRuleUpdates::new(parameters, rng));
    }

    pub fn random_rule_updates(&self) -> Option<&crate::acs2her::random_rules::RandomRuleUpdates<P>> {
        self.random_rule_updates.as_ref()
    }

    pub fn with_replay_plan(mut self, plan: ReplayPlan, order_rng: Option<P>) -> Self {
        self.set_replay_plan(plan, order_rng);
        self
    }

    pub fn set_replay_plan(&mut self, plan: ReplayPlan, order_rng: Option<P>) {
        assert_eq!(self.counts.environment_steps, 0);
        plan.validate();
        assert_eq!(plan.order == ReplayOrder::RandomPass, order_rng.is_some());
        self.plan = plan;
        self.order_rng = order_rng;
    }

    pub fn replay_plan(&self) -> ReplayPlan {
        self.plan
    }

    pub fn pass_counts(&self) -> PassCounts {
        self.passes
    }

    pub fn schedule_counts(&self) -> ScheduleCounts {
        self.schedule_counts
    }

    pub fn population(&self) -> &Population<M> {
        &self.population
    }

    pub fn config(&self) -> &Configuration {
        &self.config
    }

    pub fn replay_configuration(&self) -> EpisodicConfiguration {
        self.replay
    }

    pub fn copy_update(&self) -> CopyUpdate {
        self.copy_update
    }

    pub fn store(&self) -> &TrajectoryStore<S, G> {
        &self.store
    }

    pub fn sampler(&self) -> &Sampler<P> {
        &self.sampler
    }

    pub fn counts(&self) -> UpdateCounts {
        self.counts
    }

    pub fn reward_update_counts(&self) -> crate::acs2her::goal_rules::RewardUpdateCounts {
        self.reward_updates
    }

    pub fn wall_counters(&self) -> WallCounters {
        self.walls
    }

    pub fn snapshot(&self) -> String {
        let original = format!(
            "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
            self.population.classifiers(),
            self.config,
            self.replay,
            self.copy_update,
            self.store,
            self.walls,
            self.rng.capture_state(),
            self.sampler.configuration(),
            self.sampler.random_source().capture_state(),
            self.sampler.counters(),
            self.counts
        );
        let original = if self.copy_update == CopyUpdate::GoalRules {
            format!("{original}|{:?}", self.reward_updates)
        } else { original };
        let original = if self.copy_update == CopyUpdate::RandomRules {
            format!("{original}|{}", self.random_rule_updates.as_ref().expect("injected reward-skip stream").snapshot())
        } else { original };
        let original = if let Some(rewards) = &self.per_goal_rewards {
            format!("{original}|{rewards:?}")
        } else { original };
        if self.plan == ReplayPlan::default() {
            original
        } else {
            format!("{original}|{:?}|{:?}|{:?}|{:?}", self.plan,
                self.order_rng.as_ref().and_then(RandomSource::capture_state), self.passes, self.schedule_counts)
        }
    }

    pub fn explore_action(&mut self, state: &Perception<M>) -> usize {
        let matched = self.population.form_match_set(state);
        if let Some(rewards) = &self.per_goal_rewards {
            let goal = GoalLayout::<S, G, M>::split(state).1;
            return if self.rng.gen_bool(self.config.epsilon) {
                self.rng.gen_range(self.config.number_of_possible_actions)
            } else {
                rewards.best_action(&self.population, &matched, &goal,
                    self.config.number_of_possible_actions, &mut self.rng)
            };
        }
        EpsilonGreedy {
            number_of_possible_actions: self.config.number_of_possible_actions,
            epsilon: self.config.epsilon,
        }
        .select(&self.population, &matched, &mut self.rng)
    }

    pub fn greedy_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        let matched = self.population.form_match_set(state);
        if let Some(rewards) = &self.per_goal_rewards {
            let goal = GoalLayout::<S, G, M>::split(state).1;
            let action = rewards.best_action(&self.population, &matched, &goal,
                self.config.number_of_possible_actions, rng);
            let action_set = self.population.form_action_set(&matched, action);
            return (action, rewards.bootstrap(&self.population, &action_set, &goal));
        }
        let action = BestAction {
            number_of_possible_actions: self.config.number_of_possible_actions,
        }
        .select(&self.population, &matched, rng);
        let action_set = self.population.form_action_set(&matched, action);
        (
            action,
            MaxFitnessBootstrap.estimate(&self.population, &action_set),
        )
    }

    pub(crate) fn collect_episode(
        &mut self,
        env: &mut impl ReplayEnvironment<S, G, M>,
    ) -> (EpisodeId, usize) {
        let mut state = env.reset();
        let start = env.episode_start();
        assert_eq!(
            state,
            GoalLayout::<S, G, M>::join(&start.observation, &start.desired)
        );
        let mut episode = self.store.begin_episode(start);
        loop {
            let action = self.explore_action(&state);
            let outcome = env.step(action);
            let step = env.last_step();
            assert_eq!(
                outcome.observation,
                GoalLayout::<S, G, M>::join(&step.observation, &start.desired)
            );
            episode.push(action, step);
            state = outcome.observation;
            if outcome.terminated || outcome.truncated {
                break;
            }
        }
        let steps = episode.steps().len();
        let id = self.store
            .insert(episode)
            .expect("complete episode must fit the trajectory capacity");
        self.counts.environment_steps += steps as u64;
        (id, steps)
    }

    pub(crate) fn ready_for_replay(&mut self, steps: usize) -> bool {
        if self.store.len() < self.replay.warmup {
            self.counts.skipped_warmup_steps += steps as u64;
            return false;
        }
        true
    }

    pub(crate) fn select_transition(&mut self) -> (EpisodeId, usize) {
        let (episode, transition) = self.sampler.select_transition(&self.store);
        (episode.id(), transition)
    }

    pub(crate) fn draw_routed(
        &mut self,
        transition: (EpisodeId, usize),
        evaluator: &impl GoalEvaluator<S, G>,
        route: DrawRoute<G>,
    ) -> DrawnSample<G, M> {
        self.sampler
            .draw_routed(&self.store, transition, evaluator, route)
            .expect("valid task replay objective")
    }

    pub fn train_episode(&mut self, env: &mut impl ReplayEnvironment<S, G, M>, time: u64) {
        self.train_episode_observed(env, time, |_, _| {});
    }

    pub(crate) fn train_episode_observed(
        &mut self,
        env: &mut impl ReplayEnvironment<S, G, M>,
        time: u64,
        mut observe: impl FnMut(&Self, &DrawnSample<G, M>),
    ) {
        let (_, steps) = self.collect_episode(env);
        if !self.ready_for_replay(steps) {
            return;
        }
        let episode_end = time + steps as u64;
        if let ReplaySchedule::ThreeToOne { switch_steps } = self.plan.schedule {
            if episode_end <= switch_steps {
                self.schedule_counts.early_steps += steps as u64;
            } else {
                self.schedule_counts.late_steps += steps as u64;
                self.schedule_counts.first_late_episode_end.get_or_insert(episode_end);
            }
        }
        let count = steps
            .checked_mul(self.plan.schedule.rate(episode_end, self.replay.updates_per_step))
            .expect("replay draw count");
        if self.plan.order != ReplayOrder::Independent {
            let mut remaining = count;
            while remaining > 0 {
                let mut pass = self.sampler.draw_pass(&self.store, remaining, env)
                    .expect("valid task replay objective");
                self.passes.passes += 1;
                self.passes.requested_relabel += u64::from(pass.requested_relabel);
                self.passes.fallbacks += u64::from(pass.fallback);
                self.passes.cut_passes += u64::from(pass.samples.len() < pass.available_steps);
                self.passes.available_steps += pass.available_steps as u64;
                self.passes.emitted_steps += pass.samples.len() as u64;
                remaining -= pass.samples.len();
                if self.plan.order == ReplayOrder::RandomPass {
                    acs2_core::support::rng::shuffle(&mut pass.samples,
                        self.order_rng.as_mut().expect("injected pass-order RNG"));
                }
                for drawn in pass.samples {
                    self.observe_and_learn(&drawn, episode_end);
                    observe(self, &drawn);
                }
            }
            return;
        }
        let draws = self
            .sampler
            .draw(&self.store, count, env)
            .expect("valid task replay objective");
        for drawn in draws {
            self.observe_and_learn(&drawn, episode_end);
            observe(self, &drawn);
        }
    }

    fn observe_draw(&mut self, drawn: &DrawnSample<G, M>) {
        let episode = self.store.episode(drawn.episode).expect("drawn episode retained");
        self.walls.observe(drawn, episode.achieved(drawn.transition), episode.achieved(drawn.transition + 1));
    }

    pub(crate) fn observe_and_learn(&mut self, drawn: &DrawnSample<G, M>, time: u64) {
        self.observe_draw(drawn);
        self.learn_draw(drawn, time);
    }

    pub(crate) fn observe_and_learn_tu(
        &mut self,
        drawn: &DrawnSample<G, M>,
        time: u64,
        update: TuCopyUpdate,
    ) -> CopyLearning {
        self.observe_draw(drawn);
        self.learn_per_goal_draw(drawn, time, update)
    }

    fn learn_per_goal_draw(
        &mut self,
        drawn: &DrawnSample<G, M>,
        time: u64,
        update: TuCopyUpdate,
    ) -> CopyLearning {
        let rewards = self.per_goal_rewards.as_mut().expect("per-goal rewards");
        match update {
            TuCopyUpdate::Full => {
                let outcomes = rewards.learn::<S, M>(
                    &mut self.population, &self.config, drawn, time, &mut self.rng,
                );
                self.counts.full += 1;
                CopyLearning::Full(outcomes)
            }
            TuCopyUpdate::ValuesOnly => {
                let empty = rewards.learn_values_only(&self.population, &self.config, drawn);
                self.counts.values_only += 1;
                CopyLearning::ValuesOnly { empty }
            }
            TuCopyUpdate::EpisodeGoalAlp => {
                let episode = self.store.episode(drawn.episode).expect("drawn episode retained");
                let goal = &episode.start().desired;
                let sample = ReplaySample {
                    state: GoalLayout::<S, G, M>::join(episode.observation(drawn.transition), goal),
                    next_state: GoalLayout::<S, G, M>::join(episode.observation(drawn.transition + 1), goal),
                    ..drawn.scored.sample
                };
                let (_, outcomes) = rewards.learn_alp(
                    &mut self.population, &self.config, &sample, time, &mut self.rng,
                );
                rewards.learn_values_only(&self.population, &self.config, drawn);
                self.counts.full += 1;
                CopyLearning::EpisodeGoalAlp(outcomes)
            }
        }
    }

    pub fn learn_draw(&mut self, drawn: &DrawnSample<G, M>, time: u64) {
        if self.per_goal_rewards.is_some() {
            self.learn_per_goal_draw(drawn, time, TuCopyUpdate::Full);
        } else if self.copy_update == CopyUpdate::RandomRules {
            self.random_rule_updates.as_mut().expect("injected reward-skip stream").learn::<S, M>(
                &mut self.population, &self.config, &drawn.scored.sample, time, &mut self.rng, drawn.provenance.origin,
            );
            self.counts.full += 1;
        } else if self.copy_update == CopyUpdate::GoalRules {
            let relabeled = drawn.provenance.origin == SampleOrigin::Relabeled;
            let counts = crate::acs2her::goal_rules::learning_step::<S, M>(
                &mut self.population, &self.config, &drawn.scored.sample, time, &mut self.rng,
                |classifier| !relabeled || crate::acs2her::goal_rules::specifies_goal::<S, M>(classifier),
            );
            self.reward_updates.observe(drawn.provenance.origin, counts);
            self.counts.full += 1;
        } else if drawn.provenance.origin == SampleOrigin::Relabeled
            && self.copy_update == CopyUpdate::ValuesOnly
        {
            values_learning_step(&mut self.population, &self.config, &drawn.scored.sample);
            self.counts.values_only += 1;
        } else {
            replay_learning_step(
                &mut self.population,
                &self.config,
                &MaxFitnessBootstrap,
                &drawn.scored.sample,
                time,
                &mut self.rng,
            );
            self.counts.full += 1;
        }
    }
}

pub fn values_learning_step<const M: usize>(
    population: &mut Population<M>,
    config: &Configuration,
    sample: &ReplaySample<M>,
) {
    let matched = population.form_match_set(&sample.state);
    let action_set = population.form_action_set(&matched, sample.action);
    let next_matched = population.form_match_set(&sample.next_state);
    let bootstrap = if sample.done {
        0.0
    } else {
        MaxFitnessBootstrap.estimate(population, &next_matched)
    };
    apply_reinforcement_learning(
        population,
        &action_set,
        sample.reward,
        bootstrap,
        config.beta,
        config.gamma,
    );
}

pub trait EpisodicAgent<const S: usize, const G: usize, const M: usize> {
    type PolicyRandom: RandomSource;
    type SamplerRandom: RandomSource;
    fn name(&self) -> &'static str;
    fn learner(&self) -> &EpisodicReplay<S, G, M, Self::PolicyRandom, Self::SamplerRandom>;
    fn learner_mut(
        &mut self,
    ) -> &mut EpisodicReplay<S, G, M, Self::PolicyRandom, Self::SamplerRandom>;
    fn train_episode(&mut self, env: &mut impl ReplayEnvironment<S, G, M>, time: u64)
    where
        Self: Sized,
    {
        self.learner_mut().train_episode(env, time);
    }
    fn trajectory_utility(&self) -> Option<crate::acs2tuher::Measurements> {
        None
    }
    fn tu_alp_measurements(&self) -> Option<crate::acs2tuher::AlpMeasurements> {
        None
    }
    fn goal_reach(&self) -> Option<&crate::acs2tuher::GoalReachCounters<G>> {
        None
    }
}
