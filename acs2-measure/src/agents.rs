use std::mem::size_of;

use acs2_agents::episodic_replay::{EpisodicAgent, EpisodicConfiguration, ReplayEnvironment};
use acs2_core::ports::environment::{Environment, StepOutcome};
use acs2_core::ports::goal::{Goal, GoalOutcome, GoalStart, GoalStep};
use acs2_core::representation::classifier::Classifier;
use acs2_core::representation::perception::Perception;
use acs2_core::support::knowledge::{anticipation_fraction, Transition};
use acs2_core::support::rng::RandomSource;
use acs2_trajectory::GoalEvaluator;
use serde_json::{json, Value};

use crate::runner::{CoreAgent, GoalAgent, MeasuredEnvironment, Preset};

pub mod vcp;
pub(crate) mod trajectory_utility;

pub fn episodic_configuration(preset: Preset) -> EpisodicConfiguration {
    EpisodicConfiguration {
        capacity: preset.replay_capacity,
        warmup: preset.replay_warmup,
        updates_per_step: preset.replay_updates_per_step,
        truncation: preset.truncation,
    }
}

struct EpisodeAdapter<'a, E, const M: usize>(&'a mut E);

impl<E: Environment<M>, const M: usize> Environment<M> for EpisodeAdapter<'_, E, M> {
    fn reset(&mut self) -> Perception<M> {
        self.0.reset()
    }
    fn step(&mut self, action: usize) -> StepOutcome<M> {
        self.0.step(action)
    }
}

impl<E: MeasuredEnvironment<S, G, M>, const S: usize, const G: usize, const M: usize>
    GoalEvaluator<S, G> for EpisodeAdapter<'_, E, M>
{
    fn outcome(&self, step: &GoalStep<S, G>, goal: &Goal<G>) -> GoalOutcome {
        self.0.relabel(step, goal)
    }
    fn is_reached(&self, achieved: &Goal<G>, desired: &Goal<G>) -> bool {
        self.0.goal_reached(achieved, desired)
    }
}

impl<E: MeasuredEnvironment<S, G, M>, const S: usize, const G: usize, const M: usize>
    ReplayEnvironment<S, G, M> for EpisodeAdapter<'_, E, M>
{
    fn episode_start(&self) -> GoalStart<S, G> {
        self.0
            .episode_start()
            .expect("reset supplies a raw goal start")
    }
    fn last_step(&self) -> GoalStep<S, G> {
        self.0
            .last_transition()
            .expect("step supplies a raw goal transition")
            .step
    }
}

pub struct EpisodicGoalAgent<A>(pub A);

impl<A: EpisodicAgent<S, G, M>, const S: usize, const G: usize, const M: usize> GoalAgent<S, G, M>
    for EpisodicGoalAgent<A>
{
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn train_episode<E: MeasuredEnvironment<S, G, M>>(&mut self, env: &mut E, time: u64) {
        self.0.train_episode(&mut EpisodeAdapter::<_, M>(env), time);
    }
    fn declared_policy(&self) -> &'static str {
        "greedy_change_anticipating_population"
    }
    fn eval_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        self.0.learner().greedy_action(state, rng)
    }
    fn first_decision(&self, head: usize, state: &Perception<M>, action: usize) -> Option<Value> {
        assert_eq!(head, 0);
        if let Some(rewards) = self.0.learner().per_goal_rewards() {
            let goal = acs2_core::ports::goal::GoalLayout::<S, G, M>::split(state).1;
            return Some(crate::first_decision::profile_with_rewards::<S, G, M>(
                self.0.learner().population(), state, action,
                |reference| rewards.entry(reference, &goal).r,
            ));
        }
        Some(crate::first_decision::profile::<S, G, M>(self.0.learner().population(), state, action))
    }
    fn online_updates(&self) -> u64 {
        0
    }
    fn replay_updates(&self) -> u64 {
        let counts = self.0.learner().counts();
        counts.full + counts.values_only
    }
    fn trajectory_utility(&self) -> Option<acs2_agents::acs2tuher::Measurements> {
        self.0.trajectory_utility()
    }
    fn goal_reach(&self) -> Option<Value> {
        self.0.goal_reach().map(trajectory_utility::goal_reach)
    }
    fn tu_alp_measurements(&self) -> Option<Value> {
        self.0.tu_alp_measurements().map(|stats| {
            trajectory_utility::alp(stats, self.0.trajectory_utility().expect("active TU replay"))
        })
    }
    fn learning_update_counts(&self) -> Option<Value> {
        let counts = self.0.learner().counts();
        Some(
            json!({"full": counts.full, "values_only": counts.values_only,
            "skipped_warmup_steps": counts.skipped_warmup_steps}),
        )
    }
    fn replay_samples(&self) -> usize {
        0
    }
    fn replay_logical_bytes(&self) -> usize {
        0
    }
    fn trajectory_logical_bytes(&self) -> usize {
        self.0.learner().store().logical_bytes()
    }
    fn population_classifiers(&self) -> usize {
        self.0.learner().population().len()
    }
    fn population_numerosity(&self) -> u32 {
        self.0.learner().population().numerosity()
    }
    fn population_logical_bytes(&self) -> usize {
        self.population_classifiers() * size_of::<Classifier<M>>()
            + self.0.learner().per_goal_rewards().map_or(0, |rewards| rewards.logical_bytes())
    }
    fn population_mark_entries(&self) -> usize {
        self.0
            .learner()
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
    fn knowledge(&self, transitions: &[Transition<M>]) -> Option<f64> {
        let learner = self.0.learner();
        Some(anticipation_fraction(
            learner.population(),
            learner.config().theta_r,
            transitions
                .iter()
                .map(|transition| Transition::new(transition.p0, transition.action, transition.p1)),
        ))
    }
    fn replay_diagnostics(&self) -> Option<Value> {
        let learner = self.0.learner();
        let counters = learner.sampler().counters();
        let mut diagnostics = crate::trajectory::replay_diagnostics(counters);
        let utility = self.0.trajectory_utility();
        if let Some(stats) = &utility {
            diagnostics["strategies"]["trajectory_utility"] =
                json!(stats.draw_requests.trajectory_utility - stats.tu_fallbacks);
        }
        let draws = counters.pooled().draws;
        diagnostics["realized_relabeled_share"] =
            json!((draws > 0).then(|| counters.relabeled.draws as f64 / draws as f64));
        diagnostics["stored_steps"] = json!(learner.store().len());
        diagnostics["stored_episodes"] = json!(learner.store().episodes().count());
        if learner.replay_plan().schedule != acs2_agents::episodic_replay::ReplaySchedule::Constant {
            let counts = learner.schedule_counts();
            diagnostics["draw_schedule"] = json!({
                "early_steps": counts.early_steps, "late_steps": counts.late_steps,
                "first_late_episode_end": counts.first_late_episode_end,
            });
        }
        if learner.replay_plan().order != acs2_agents::episodic_replay::ReplayOrder::Independent {
            let counts = learner.pass_counts();
            diagnostics["passes"] = json!({
                "passes": counts.passes, "requested_relabel": counts.requested_relabel,
                "fallbacks": counts.fallbacks, "cut_passes": counts.cut_passes,
                "available_steps": counts.available_steps, "emitted_steps": counts.emitted_steps,
            });
        }
        if utility.is_some() || matches!(self.0.name(), "acs2her_nontrivial" | "acs2her_shortened" | "acs2her_shortened_goal_rules" | "acs2her_shortened_random_rules" | "acs2her_shortened_per_goal_reward") {
            let walls = learner.wall_counters();
            diagnostics["wall_bumps"] = json!({
                "relabeled_draws": walls.relabeled_draws,
                "unchanged_state": walls.unchanged_state,
                "unchanged_state_terminal": walls.unchanged_state_terminal,
                "proposals_equal_draws": true,
            });
        }
        if self.0.name() == "acs2her_shortened_goal_rules" {
            let counts = learner.reward_update_counts();
            let route = |value: acs2_agents::acs2her::goal_rules::RouteCounts| json!({
                "draws": value.draws, "with_goal": value.with_goal, "without_goal": value.without_goal,
                "skipped_without_goal": value.skipped_without_goal, "draws_with_goal": value.draws_with_goal,
                "action_set_rules": value.action_set_rules,
            });
            diagnostics["reward_updates"] = json!({"original": route(counts.original), "relabeled": route(counts.relabeled)});
        }
        if let Some(updates) = learner.random_rule_updates() {
            let counts = updates.counts();
            let route = |value: acs2_agents::acs2her::random_rules::RandomRouteCounts| json!({
                "draws": value.updates.draws,
                "with_goal": value.updates.with_goal,
                "without_goal": value.updates.without_goal,
                "skipped_without_goal": value.updates.skipped_without_goal,
                "skipped_with_goal": value.skipped_with_goal,
                "draws_with_goal": value.updates.draws_with_goal,
                "action_set_rules": value.updates.action_set_rules,
            });
            diagnostics["reward_updates"] = json!({"original": route(counts.original), "relabeled": route(counts.relabeled)});
        }
        if let Some(rewards) = learner.per_goal_rewards() {
            let counts = rewards.updates();
            diagnostics["per_goal_rewards"] = json!({
                "goals": rewards.goals().len(), "existing_pairs": rewards.existing_pairs(),
                "updated_entries": rewards.updated_entries(),
                "reward_updates": {"original": counts.original, "relabeled": counts.relabeled},
            });
        }
        Some(diagnostics)
    }
    fn agent_parameters(&self) -> Value {
        let learner = self.0.learner();
        let replay = learner.replay_configuration();
        let sampler = learner.sampler().configuration();
        let mut parameters = json!({"replay": true, "schedule": "after_complete_episode", "replay_capacity": replay.capacity,
            "replay_warmup": replay.warmup, "warmup_rule": "retained_steps_after_episode_insertion_at_least_warmup_no_backpay",
            "replay_updates_per_step": replay.updates_per_step, "draws": "uniform_transitions_with_replacement",
            "strategy": sampler.selection.strategy.name(), "admissibility": format!("{:?}", sampler.selection.admissibility),
            "candidate_filter": sampler.selection.candidate_filter, "relabeled_proportion": sampler.relabeled_proportion,
            "copy_update": format!("{:?}", learner.copy_update()), "truncation": format!("{:?}", replay.truncation),
            "sampler_truncation": format!("{:?}", sampler.truncation), "sampler_stream": acs2_trajectory::SAMPLER_STREAM,
            "learning_clock": "episode_end_environment_steps"});
        crate::replay_plan::annotate(&mut parameters, learner.replay_plan());
        if let Some(updates) = learner.random_rule_updates() {
            parameters["reward_skip_probability"] = json!(updates.parameters().skip_probability);
            parameters["reward_skip_stream"] = json!(acs2_agents::acs2her::random_rules::SKIP_STREAM);
        }
        if let Some(rewards) = learner.per_goal_rewards() {
            parameters["reward_values"] = json!("per_classifier_per_goal");
            parameters["reward_goal_count"] = json!(rewards.goals().len());
            parameters["reward_initialization"] = json!("base_creation_values_alp_parent_inheritance");
            parameters["genetic_algorithm"] = json!(false);
            parameters["restore_supported"] = json!(false);
        }
        if let Some(stats) = self.0.trajectory_utility() {
            let mut utility = trajectory_utility::parameters(stats.configuration);
            use acs2_agents::acs2tuher::{ADAPTIVE_ARM, GREEDY_ADAPTIVE_ARM, GREEDY_SCHEDULED_ARM, SCHEDULED_ARM};
            let policy = match self.0.name() {
                ADAPTIVE_ARM => Some("adaptive"),
                SCHEDULED_ARM => Some("scheduled"),
                GREEDY_ADAPTIVE_ARM => Some("greedy_adaptive"),
                GREEDY_SCHEDULED_ARM => Some("greedy_scheduled"),
                _ => None,
            };
            if let Some(policy) = policy {
                utility.as_object_mut().unwrap().remove("route_probabilities");
                utility["share_policy"] = json!(policy);
            }
            parameters["trajectory_utility"] = utility;
        }
        parameters
    }
}

pub struct OneUpdateAdapter<R: RandomSource, const M: usize>(
    pub CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M>,
);

impl<R: RandomSource, const S: usize, const G: usize, const M: usize> GoalAgent<S, G, M>
    for OneUpdateAdapter<R, M>
{
    fn name(&self) -> &'static str {
        "acs2er_one_update"
    }
    fn train_episode<E: MeasuredEnvironment<S, G, M>>(&mut self, env: &mut E, time: u64) {
        self.0.train_episode(env, time)
    }
    fn declared_policy(&self) -> &'static str {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::declared_policy(
            &self.0,
        )
    }
    fn eval_action(&self, state: &Perception<M>, rng: &mut dyn RandomSource) -> (usize, f64) {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::eval_action(
            &self.0, state, rng,
        )
    }
    fn first_decision(&self, head: usize, state: &Perception<M>, action: usize) -> Option<Value> {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::first_decision(
            &self.0, head, state, action,
        )
    }
    fn online_updates(&self) -> u64 {
        0
    }
    fn replay_updates(&self) -> u64 {
        self.0.updates
    }
    fn learning_update_counts(&self) -> Option<Value> {
        Some(
            json!({"full": self.0.updates, "values_only": 0, "skipped_warmup_steps": self.0.steps - self.0.updates}),
        )
    }
    fn replay_samples(&self) -> usize {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::replay_samples(
            &self.0,
        )
    }
    fn population_classifiers(&self) -> usize {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::population_classifiers(&self.0)
    }
    fn population_numerosity(&self) -> u32 {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::population_numerosity(&self.0)
    }
    fn population_logical_bytes(&self) -> usize {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::population_logical_bytes(&self.0)
    }
    fn population_mark_entries(&self) -> usize {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::population_mark_entries(&self.0)
    }
    fn knowledge(&self, transitions: &[Transition<M>]) -> Option<f64> {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::knowledge(
            &self.0,
            transitions,
        )
    }
    fn replay_logical_bytes(&self) -> usize {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::replay_logical_bytes(&self.0) + self.0.agent.observer_logical_bytes()
    }
    fn replay_diagnostics(&self) -> Option<Value> {
        let counters = self.0.agent.counters();
        let mut diagnostics = crate::trajectory::replay_diagnostics(&counters);
        diagnostics["realized_relabeled_share"] = json!(0.0);
        diagnostics["draw_observer"] = json!("core_u1_outcomes_no_extra_random_or_objective_calls");
        Some(diagnostics)
    }
    fn agent_parameters(&self) -> Value {
        <CoreAgent<acs2_agents::acs2er::one_update::Agent<M, R>, M> as GoalAgent<S, G, M>>::agent_parameters(
            &self.0,
        )
    }
}

pub mod online_values;
pub(crate) mod baselines;
