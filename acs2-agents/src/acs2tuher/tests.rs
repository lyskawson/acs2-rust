use acs2_core::checkpoint::Checkpointed;
use acs2_core::ports::goal::{ExactMatch, GoalOutcome, GoalStart, GoalStep};
use acs2_core::representation::classifier::Classifier;
use acs2_core::representation::perception::Perception;
use acs2_core::representation::population::Population;
use acs2_core::representation::symbol::Symbol::Token;
use acs2_core::support::measurement::{start_match_counting, stop_match_counting, MatchCounters};
use acs2_core::support::rng::ChaChaRandomSource;
use acs2_trajectory::{
    Admissibility, Episode, GoalStrategy, ObjectiveEvaluator, SamplerConfiguration, Selection,
};

use super::*;

const OBJECTIVE: ObjectiveEvaluator<'_, ExactMatch> = ObjectiveEvaluator(&ExactMatch {
    reward_on_reach: 32.0,
});

fn goal(value: u8) -> Goal<1> {
    Goal::new([Token(value)])
}

fn raw(value: u8) -> GoalStep<1, 1> {
    GoalStep {
        observation: Perception::new([Token(value)]),
        achieved: goal(value),
        terminal_state: false,
        time_limit_reached: false,
    }
}

fn trajectory(desired: u8, states: &[u8]) -> Episode<1, 1> {
    let mut episode = Episode::new(GoalStart {
        observation: Perception::new([Token(states[0])]),
        achieved: goal(states[0]),
        desired: goal(desired),
    });
    for &state in &states[1..] {
        episode.push(0, raw(state));
    }
    episode
}

fn config() -> Configuration {
    Configuration {
        do_ga: false,
        beta: 0.5,
        gamma: 0.5,
        epsilon: 0.8,
        number_of_possible_actions: 2,
        ..Configuration::default_protocol()
    }
}

fn replay(capacity: usize) -> EpisodicConfiguration {
    EpisodicConfiguration {
        capacity,
        warmup: 1,
        updates_per_step: 3,
        truncation: TruncationMode::Bootstrap,
    }
}

fn rngs() -> UtilityRandom<ChaChaRandomSource> {
    UtilityRandom {
        routes: ChaChaRandomSource::from_seed_and_stream(42, ROUTE_STREAM),
        candidates: ChaChaRandomSource::from_seed_and_stream(42, CANDIDATE_STREAM),
        dose_fallback: None,
    }
}

fn learner(goals: &[Goal<1>]) -> EpisodicReplay<1, 1, 2, ChaChaRandomSource, ChaChaRandomSource> {
    let mut population = Population::new();
    for (state, action, anticipating) in [
        (0, 0, true),
        (1, 0, true),
        (1, 1, true),
        (0, 0, false),
        (2, 1, true),
        (3, 0, true),
    ] {
        let mut classifier = Classifier::general(Some(action), &config());
        classifier.condition.set(0, Token(state));
        classifier.q = 0.5;
        if anticipating {
            classifier.condition.set(1, Token(2));
            classifier.effect.set(0, Token(state + 1));
        }
        population.insert(classifier);
    }
    let sampler = SamplerConfiguration {
        selection: Selection {
            strategy: GoalStrategy::Future,
            admissibility: Admissibility::CounterfactualEpisode,
            candidate_filter: false,
        },
        relabeled_proportion: 2.0 / 3.0,
        truncation: TruncationMode::Bootstrap,
    };
    let mut learner = EpisodicReplay::new(
        config(),
        replay(20),
        sampler,
        crate::episodic_replay::CopyUpdate::Full,
        ChaChaRandomSource::from_seed(18),
        ChaChaRandomSource::from_seed(19),
    )
    .with_per_goal_rewards(goals)
    .with_population(population);
    let values = learner.per_goal_rewards_mut().unwrap();
    for (reference, r) in [4.0, 8.0, 16.0, 100.0, 20.0, 4.0].into_iter().enumerate() {
        values.entry_mut(reference, &goal(2)).r = r;
    }
    learner
}

#[test]
fn scores_use_the_counterfactual_prefix_and_agent_values() {
    let learner = learner(&[goal(2), goal(4), goal(9)]);
    let scoring = scoring(&learner);
    let mut store = TrajectoryStore::new(20);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    let episode = store.episode(id).unwrap();
    let mut cost = Cost::default();
    let matches = ObservationMatches::new(episode, 4, learner.population(), &mut cost);
    let score = |measure, g, cost: &mut Cost| {
        let prefix = first_reach(episode, &goal(g), &OBJECTIVE).unwrap_or(episode.len());
        scoring.score(
            measure,
            episode,
            (goal(g), prefix),
            &matches,
            &OBJECTIVE,
            cost,
        )
    };
    assert_eq!(score(Measure::MeanValue, 2, &mut cost).utility, 3.0);
    let trial = score(Measure::TrialUpdate, 2, &mut cost);
    assert_eq!(trial.utility, 0.5625);
    assert_eq!(trial.post_update_level, Some(6.0625));
    assert_eq!(score(Measure::MeanValue, 4, &mut cost).utility, 0.0);
    let trial_without_anticipation = score(Measure::TrialUpdate, 4, &mut cost);
    assert_eq!(trial_without_anticipation.utility, 0.0);
    assert_eq!(trial_without_anticipation.post_update_level, Some(0.0));
    assert_eq!(cost.trial_value_updates, 5);
    assert_eq!(cost.trial_reward_entries, 4);
    assert_eq!(cost.value_reads, 25);
    assert_eq!(cost.match_sets, 16);
}

#[test]
fn candidates_are_distinct_real_training_goals_with_a_nonempty_prefix() {
    let mut store = TrajectoryStore::new(20);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    for g in [0, 2, 4, 5, 6, 7] {
        store.insert(trajectory(g, &[8, 2])).unwrap();
    }
    let episode = store.episode(id).unwrap();
    let mut rng = rngs().candidates;
    let all = sample_candidates(
        episode,
        store.candidates(),
        8,
        ReachFilter::None,
        &OBJECTIVE,
        &mut rng,
    );
    assert_eq!(
        all.iter().copied().collect::<BTreeSet<_>>(),
        [2, 4, 5, 6, 7].map(goal).into()
    );
    let mut included = [0; 5];
    for _ in 0..2_500 {
        let subset = sample_candidates(
            episode,
            store.candidates(),
            4,
            ReachFilter::None,
            &OBJECTIVE,
            &mut rng,
        );
        assert_eq!(subset.iter().collect::<BTreeSet<_>>().len(), 4);
        for &g in &subset {
            included[all.iter().position(|&allowed| g == allowed).unwrap()] += 1;
        }
    }
    assert!(included.into_iter().all(|n| (1_850..2_150).contains(&n)));
}

#[test]
fn selection_breaks_ties_uniformly_and_random_has_the_same_choices() {
    let real = [0, 2, 4, 5, 6, 7, 9].map(goal);
    let empty = per_goal_reward::Agent::<1, 1, 2, _, _>::new(
        config(),
        replay(20),
        &real,
        ChaChaRandomSource::from_seed(18),
        ChaChaRandomSource::from_seed(19),
    );
    let mut store = TrajectoryStore::new(20);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    for &g in &[0, 2, 4, 5, 6, 7] {
        store.insert(trajectory(g, &[8, 2])).unwrap();
    }
    let parameters = |measure| UtilityConfiguration {
        measure,
        candidates: 4,
        refresh_steps: None,
        ..UtilityConfiguration::pilot(measure)
    };
    let mut mean = Utility::new(parameters(Measure::MeanValue), rngs(), &real);
    let mut random = Utility::new(parameters(Measure::RandomGoal), rngs(), &real);
    let mut counts = BTreeMap::<_, usize>::new();
    for now in 1..=5_000 {
        mean.evaluate(&store, id, &OBJECTIVE, &scoring(empty.learner()), now, true);
        random.evaluate(&store, id, &OBJECTIVE, &scoring(empty.learner()), now, true);
        let chosen = mean.assignments[&id].goal.unwrap();
        assert_eq!(random.assignments[&id].goal, Some(chosen));
        *counts.entry(chosen).or_default() += 1;
    }
    assert_eq!(counts.len(), 5);
    assert!(counts.values().all(|&n| (875..1_125).contains(&n)));
    assert_eq!(random.cost.candidates_scored, 0);
    assert_eq!(mean.cost.candidates_scored, 20_000);
    let trained = learner(&real);
    for measure in [Measure::MeanValue, Measure::TrialUpdate] {
        let mut maximizing = Utility::new(UtilityConfiguration::pilot(measure), rngs(), &real);
        maximizing.evaluate(&store, id, &OBJECTIVE, &scoring(&trained), 0, true);
        assert_eq!(maximizing.assignments[&id].goal, Some(goal(2)));
    }
}

#[test]
fn trial_evaluation_leaves_learning_values_streams_and_counters_untouched() {
    let goals = [goal(2), goal(4), goal(9)];
    let learner = learner(&goals);
    let mut store = TrajectoryStore::new(20);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    store.insert(trajectory(2, &[0, 2])).unwrap();
    store.insert(trajectory(4, &[0, 1])).unwrap();
    let before = learner.snapshot();
    let mut utility = Utility::new(
        UtilityConfiguration::pilot(Measure::TrialUpdate),
        rngs(),
        &goals,
    );
    start_match_counting();
    utility.on_insertion(&store, id, &OBJECTIVE, &scoring(&learner), 7);
    assert_eq!(stop_match_counting(), Some(MatchCounters::default()));
    assert_eq!(learner.snapshot(), before);
    assert_eq!(utility.cost.candidates_scored, 2);
    assert_eq!(utility.cost.trial_value_updates, 5);
    assert!(utility.cost.value_reads > 0);
    assert_eq!(utility.reward_updates, ByRoute::default());
}

struct Last;

impl RandomSource for Last {
    fn gen_bool(&mut self, _: f64) -> bool {
        unreachable!()
    }
    fn gen_range(&mut self, bound: usize) -> usize {
        bound - 1
    }
    fn gen_unit(&mut self) -> f64 {
        unreachable!()
    }
}

struct TimedObjective;

impl GoalEvaluator<1, 1> for TimedObjective {
    fn is_reached(&self, achieved: &Goal<1>, desired: &Goal<1>) -> bool {
        let start = thread_cpu_nanoseconds();
        while thread_cpu_nanoseconds() - start < 50_000 {
            std::hint::spin_loop();
        }
        GoalEvaluator::<1, 1>::is_reached(&OBJECTIVE, achieved, desired)
    }

    fn outcome(&self, step: &GoalStep<1, 1>, desired: &Goal<1>) -> GoalOutcome {
        OBJECTIVE.outcome(step, desired)
    }
}

#[test]
fn refresh_is_strictly_after_the_age_limit_and_resamples_seen_goals() {
    let real = [goal(2), goal(4), goal(9)];
    let mut store = TrajectoryStore::new(8);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    store.insert(trajectory(2, &[0, 2])).unwrap();
    let learner = learner(&real);
    let scoring = scoring(&learner);
    let mut utility = Utility::new(
        UtilityConfiguration::pilot(Measure::RandomGoal),
        UtilityRandom {
            routes: Last,
            candidates: Last,
            dose_fallback: None,
        },
        &real,
    );
    utility.on_insertion(&store, id, &OBJECTIVE, &scoring, 17);
    let other = store.insert(trajectory(4, &[0, 1])).unwrap();
    utility.on_insertion(&store, other, &OBJECTIVE, &scoring, 2_017);
    let insertion_cpu = utility.cost.cpu_nanoseconds;
    assert_eq!(insertion_cpu, utility.cost.insertion_cpu_nanoseconds);
    assert_eq!(
        utility.assigned_goal(&store, id, &TimedObjective, &scoring, 2_017),
        Some(goal(2))
    );
    assert_eq!(utility.cost.refreshes, 0);
    assert_eq!(utility.cost.cpu_nanoseconds, insertion_cpu);
    assert_eq!(
        utility.assigned_goal(&store, id, &TimedObjective, &scoring, 2_018),
        Some(goal(4))
    );
    assert_eq!(utility.cost.refreshes, 1);
    assert!(utility.cost.cpu_nanoseconds > insertion_cpu);
    assert_eq!(utility.cost.insertion_cpu_nanoseconds, insertion_cpu);
    assert_eq!(utility.cost.candidates_sampled, 5);
    assert_eq!(
        utility.assigned_goal(&store, id, &OBJECTIVE, &scoring, 4_018),
        Some(goal(4))
    );
    assert_eq!(utility.cost.refreshes, 1);
    let replacement = store.insert(trajectory(4, &[0, 0, 1, 1, 1, 1, 4])).unwrap();
    utility.on_insertion(&store, replacement, &OBJECTIVE, &scoring, 4_019);
    assert!(!utility.assignments.contains_key(&id));
    assert_eq!(utility.assignments.len(), 2);
}

#[test]
fn tu_draw_falls_back_after_the_goal_and_a_copy_updates_the_assigned_column() {
    let real = [goal(2), goal(9)];
    let mut learner = learner(&real);
    let mut store = TrajectoryStore::new(20);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    store.insert(trajectory(2, &[0, 2])).unwrap();
    let mut sampler = acs2_trajectory::Sampler::new(
        learner.sampler().configuration(),
        ChaChaRandomSource::from_seed(31),
    );
    let fallback = sampler
        .draw_routed::<1, 1, 2>(
            &store,
            (id, 2),
            &OBJECTIVE,
            DrawRoute::TrajectoryUtility(Some(goal(2))),
        )
        .unwrap();
    assert!(fallback.provenance.fallback);
    assert_eq!(fallback.provenance.origin, SampleOrigin::Original);
    assert_eq!(fallback.goal, goal(9));
    let no_assignment = sampler
        .draw_routed::<1, 1, 2>(
            &store,
            (id, 1),
            &OBJECTIVE,
            DrawRoute::TrajectoryUtility(None),
        )
        .unwrap();
    assert!(no_assignment.provenance.fallback);
    assert_eq!(no_assignment.goal, goal(9));
    let copy = sampler
        .draw_routed::<1, 1, 2>(
            &store,
            (id, 1),
            &OBJECTIVE,
            DrawRoute::TrajectoryUtility(Some(goal(2))),
        )
        .unwrap();
    assert!(!copy.provenance.fallback);
    assert_eq!(copy.provenance.strategy, GoalStrategy::TrajectoryUtility);
    assert_eq!(copy.goal, goal(2));
    assert_eq!(copy.scored.sample.reward, 32.0);
    assert!(copy.scored.sample.done);
    let untouched = *learner.per_goal_rewards().unwrap().entry(1, &goal(9));
    let experience = learner.population().get(1).exp;
    learner.learn_draw(&copy, 3);
    let values = learner.per_goal_rewards().unwrap();
    assert_eq!(*values.entry(1, &goal(9)), untouched);
    assert_eq!(values.entry(1, &goal(2)).r, 20.0);
    assert_eq!(values.entry(1, &goal(2)).ir, 16.0);
    assert_eq!(learner.population().get(1).exp, experience + 1);
    assert_eq!(learner.counts().full, 1);
    assert_eq!(learner.counts().values_only, 0);
}

#[test]
fn ga_and_checkpoint_restore_fail() {
    let real = [goal(2), goal(9)];
    let construct = |config| {
        Agent::<1, 1, 2, _, _>::new(
            config,
            replay(20),
            &real,
            ChaChaRandomSource::from_seed(18),
            ChaChaRandomSource::from_seed(19),
            Some((UtilityConfiguration::pilot(Measure::MeanValue), rngs())),
        )
    };
    assert!(std::panic::catch_unwind(|| construct(Configuration {
        do_ga: true,
        ..config()
    }))
    .is_err());
    let mut agent = construct(config());
    let other = crate::acs2::Agent::<2, _>::new(config(), ChaChaRandomSource::from_seed(3));
    let checkpoint = other.capture();
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| agent.restore(checkpoint)))
            .is_err()
    );
}

#[test]
fn requested_route_shares_keep_the_original_draw_probability() {
    for (share, expected) in [
        (0.25, [1.0 / 3.0, 0.5, 1.0 / 6.0]),
        (0.5, [1.0 / 3.0; 3]),
        (0.75, [1.0 / 3.0, 1.0 / 6.0, 0.5]),
        (1.0, [1.0 / 3.0, 0.0, 2.0 / 3.0]),
    ] {
        let parameters = UtilityConfiguration {
            tu_share: share,
            ..UtilityConfiguration::pilot(Measure::MeanValue)
        };
        let mut rng = ChaChaRandomSource::from_seed_and_stream(42, ROUTE_STREAM);
        let mut totals = ByRoute::default();
        for _ in 0..300_000 {
            totals.record(parameters.route::<1>(&mut rng), 1);
        }
        for (actual, predicted) in [totals.original, totals.hindsight, totals.trajectory_utility]
            .into_iter()
            .zip(expected)
        {
            assert!((actual as f64 / 300_000.0 - predicted).abs() < 0.003);
        }
        if share == 1.0 {
            assert_eq!(totals.hindsight, 0);
        }
    }
}

#[test]
fn reach_filter_restricts_the_existing_pool_and_empty_assignments_fall_back() {
    let goals = (0..=9).map(goal).collect::<Vec<_>>();
    let mut store = TrajectoryStore::new(30);
    let id = store.insert(trajectory(9, &[0, 1, 2, 1, 0])).unwrap();
    let learner = learner(&goals);
    let mut utility = Utility::new(
        UtilityConfiguration {
            reach_filter: ReachFilter::Reached,
            ..UtilityConfiguration::pilot(Measure::RandomGoal)
        },
        rngs(),
        &goals,
    );
    utility.on_insertion(&store, id, &OBJECTIVE, &scoring(&learner), 4);
    let empty = utility.assigned_goal(&store, id, &OBJECTIVE, &scoring(&learner), 4);
    assert_eq!(empty, None);
    let mut sampler = acs2_trajectory::Sampler::new(
        learner.sampler().configuration(),
        ChaChaRandomSource::from_seed(9),
    );
    let fallback = sampler
        .draw_routed::<1, 1, 2>(
            &store,
            (id, 0),
            &OBJECTIVE,
            DrawRoute::TrajectoryUtility(empty),
        )
        .unwrap();
    assert_eq!(fallback.goal, goal(9));
    assert!(fallback.provenance.fallback);
    assert_eq!(sampler.counters().fallbacks, 1);
    let mut counters = GoalReachCounters::new(utility.configuration, &goals);
    counters.record(store.episode(id).unwrap(), &fallback, 2, false);
    assert_eq!(counters.tu_fallbacks, 1);
    assert_eq!(counters.realized_draws.original, 1);
    for g in [0, 1, 2, 4, 5] {
        store.insert(trajectory(g, &[8, 3])).unwrap();
    }
    let episode = store.episode(id).unwrap();
    for (filter, expected) in [
        (ReachFilter::Reached, [1, 2]),
        (ReachFilter::Unreached, [4, 5]),
    ] {
        let mut rng = rngs().candidates;
        let candidates =
            sample_candidates(episode, store.candidates(), 8, filter, &OBJECTIVE, &mut rng);
        assert_eq!(
            candidates.iter().copied().collect::<BTreeSet<_>>(),
            expected.map(goal).into()
        );
        for candidate in candidates {
            let prefix = first_reach(episode, &candidate, &OBJECTIVE);
            assert_eq!(prefix.is_some(), filter == ReachFilter::Reached);
            let copy = sampler
                .draw_routed::<1, 1, 2>(
                    &store,
                    (id, 0),
                    &OBJECTIVE,
                    DrawRoute::TrajectoryUtility(Some(candidate)),
                )
                .unwrap();
            assert_eq!(copy.goal, candidate);
            if let Some(step) = prefix {
                let fallback = sampler
                    .draw_routed::<1, 1, 2>(
                        &store,
                        (id, step),
                        &OBJECTIVE,
                        DrawRoute::TrajectoryUtility(Some(candidate)),
                    )
                    .unwrap();
                assert!(fallback.provenance.fallback);
            }
        }
    }
}

#[test]
fn goal_reach_counters_match_hand_counts_for_realized_routes() {
    let goals = (0..=9).map(goal).collect::<Vec<_>>();
    let mut store = TrajectoryStore::new(40);
    let id = store
        .insert(trajectory(9, &[0, 1, 2, 1, 3, 2, 1, 5, 5, 6, 8, 9]))
        .unwrap();
    let mut sampler = acs2_trajectory::Sampler::new(
        SamplerConfiguration {
            selection: Selection {
                strategy: GoalStrategy::Final,
                admissibility: Admissibility::CounterfactualEpisode,
                candidate_filter: false,
            },
            relabeled_proportion: 2.0 / 3.0,
            truncation: TruncationMode::Bootstrap,
        },
        ChaChaRandomSource::from_seed(7),
    );
    let mut counters =
        GoalReachCounters::new(UtilityConfiguration::pilot(Measure::RandomGoal), &goals);
    for (index, route, writes) in [
        (10, DrawRoute::Original, 4),
        (9, DrawRoute::TrajectoryUtility(Some(goal(8))), 2),
        (8, DrawRoute::TrajectoryUtility(Some(goal(8))), 3),
        (6, DrawRoute::TrajectoryUtility(Some(goal(8))), 5),
        (4, DrawRoute::TrajectoryUtility(Some(goal(8))), 7),
        (0, DrawRoute::TrajectoryUtility(Some(goal(8))), 11),
        (0, DrawRoute::TrajectoryUtility(Some(goal(4))), 13),
        (2, DrawRoute::TrajectoryUtility(Some(goal(1))), 17),
        (2, DrawRoute::Hindsight, 19),
        (0, DrawRoute::Hindsight, 23),
        (3, DrawRoute::TrajectoryUtility(Some(goal(3))), 0),
        (0, DrawRoute::TrajectoryUtility(Some(goal(3))), 0),
    ] {
        let sample = sampler
            .draw_routed::<1, 1, 2>(&store, (id, index), &OBJECTIVE, route)
            .unwrap();
        counters.record(store.episode(id).unwrap(), &sample, writes, false);
    }
    assert_eq!(
        counters.value_updates_per_goal[&goal(8)].trajectory_utility,
        28
    );
    assert_eq!(
        counters.value_updates_per_goal[&goal(4)].trajectory_utility,
        13
    );
    for g in [0, 1, 2, 3, 5, 6, 7] {
        assert_eq!(
            counters.value_updates_per_goal[&goal(g)],
            ByRoute::default()
        );
    }
    assert_eq!(
        counters.realized_draws,
        ByRoute {
            original: 2,
            hindsight: 2,
            trajectory_utility: 8
        }
    );
    assert_eq!(
        counters.value_updates_per_goal[&goal(9)],
        ByRoute {
            original: 21,
            hindsight: 42,
            trajectory_utility: 0
        }
    );
    assert_eq!(
        counters.reward_carrying_updates,
        ByRoute {
            original: 4,
            hindsight: 0,
            trajectory_utility: 2
        }
    );
    assert_eq!(
        counters.trajectory_utility,
        CopyFirstReach {
            lookahead: [2, 1, 2, 1, 1],
            unreached: 1
        }
    );
    assert_eq!(
        counters.hindsight,
        CopyFirstReach {
            lookahead: [0, 0, 0, 0, 2],
            unreached: 0
        }
    );
    assert_eq!(counters.tu_fallbacks, 1);
}

#[test]
fn goal_reach_histogram_uses_the_first_visit_at_each_bucket_boundary() {
    let goals = [goal(8), goal(9)];
    let mut store = TrajectoryStore::new(30);
    let id = store
        .insert(trajectory(9, &[0, 1, 2, 3, 4, 5, 6, 7, 6, 8, 7, 8, 9]))
        .unwrap();
    let stored = store.episode(id).unwrap();
    let mut sampler = acs2_trajectory::Sampler::new(
        SamplerConfiguration {
            selection: Selection {
                strategy: GoalStrategy::Future,
                admissibility: Admissibility::CounterfactualEpisode,
                candidate_filter: false,
            },
            relabeled_proportion: 2.0 / 3.0,
            truncation: TruncationMode::Bootstrap,
        },
        ChaChaRandomSource::from_seed(7),
    );
    for (transition, expected) in [
        (7, [0, 1, 0, 0, 0]),
        (6, [0, 0, 1, 0, 0]),
        (5, [0, 0, 1, 0, 0]),
        (4, [0, 0, 0, 1, 0]),
        (1, [0, 0, 0, 1, 0]),
        (0, [0, 0, 0, 0, 1]),
    ] {
        let sample = sampler
            .draw_routed::<1, 1, 2>(
                &store,
                (id, transition),
                &OBJECTIVE,
                DrawRoute::TrajectoryUtility(Some(goal(8))),
            )
            .unwrap();
        assert!(!sample.provenance.fallback);
        let mut counters =
            GoalReachCounters::new(UtilityConfiguration::pilot(Measure::RandomGoal), &goals);
        counters.record(stored, &sample, 1, false);
        assert_eq!(
            counters.trajectory_utility,
            CopyFirstReach {
                lookahead: expected,
                unreached: 0
            },
            "transition {transition}"
        );
    }
}

#[test]
fn dose_stream_forces_only_assigned_tu_draws_and_writes_to_the_original_route() {
    let goals = [0, 1, 2, 3, 4, 5, 9].map(goal);
    let mut learner = learner(&goals);
    let mut store = TrajectoryStore::new(30);
    let id = store.insert(trajectory(9, &[0, 1, 2, 3])).unwrap();
    let parameters = UtilityConfiguration {
        reach_filter: ReachFilter::Unreached,
        tu_share: 0.75,
        ..UtilityConfiguration::pilot(Measure::RandomGoal)
    };
    let probability = 0.6;
    let matched = UtilityConfiguration {
        dose_fallback_probability: Some(probability),
        ..parameters
    };
    let mut base = Utility::new(parameters, UtilityRandom::seeded(42, parameters), &goals);
    let mut control = Utility::new(matched, UtilityRandom::seeded(42, matched), &goals);
    for utility in [&mut base, &mut control] {
        utility.on_insertion(&store, id, &OBJECTIVE, &scoring(&learner), 0);
    }
    let mut expected_rng = ChaChaRandomSource::from_seed_and_stream(42, DOSE_FALLBACK_STREAM);
    let sampler = || {
        acs2_trajectory::Sampler::new(
            learner.sampler().configuration(),
            ChaChaRandomSource::from_seed(17),
        )
    };
    let mut baseline_sampler = sampler();
    let mut matched_sampler = sampler();
    let mut counters = GoalReachCounters::new(matched, &goals);
    let (mut expected_forced, mut forced_writes, mut natural_fallbacks) = (0, 0, 0);
    for index in 0..200 {
        if index == 30 {
            store.insert(trajectory(4, &[0, 1])).unwrap();
            store.insert(trajectory(5, &[0, 1])).unwrap();
        }
        let time = if index < 30 {
            index
        } else {
            2_001 + 100 * index
        };
        let (route, _) = base.pick_route(&store, id, &OBJECTIVE, &scoring(&learner), time, 0.75);
        let expected = match route {
            DrawRoute::TrajectoryUtility(Some(_)) => expected_rng.gen_bool(probability),
            DrawRoute::TrajectoryUtility(None) => {
                natural_fallbacks += 1;
                false
            }
            _ => false,
        };
        let (actual_route, forced) =
            control.pick_route(&store, id, &OBJECTIVE, &scoring(&learner), time, 0.75);
        assert_eq!(forced, expected);
        assert_eq!(base.assignments[&id].goal, control.assignments[&id].goal);
        assert_eq!(
            base.assignments[&id].evaluated_at,
            control.assignments[&id].evaluated_at
        );
        let position = (id, 0);
        let baseline = baseline_sampler
            .draw_routed::<1, 1, 2>(&store, position, &OBJECTIVE, route)
            .unwrap();
        let draw = matched_sampler
            .draw_routed::<1, 1, 2>(&store, position, &OBJECTIVE, actual_route)
            .unwrap();
        let before = scoring(&learner).rewards.updates();
        learner.learn_draw(&draw, time);
        let after = scoring(&learner).rewards.updates();
        let writes = after.original + after.relabeled - before.original - before.relabeled;
        if expected {
            expected_forced += 1;
            forced_writes += writes;
            assert_eq!(draw.goal, goal(9));
            assert_eq!(draw.provenance.origin, SampleOrigin::Original);
            assert!(draw.provenance.fallback);
            assert_eq!(before.relabeled, after.relabeled);
        } else {
            assert_eq!(draw, baseline);
        }
        counters.record(store.episode(id).unwrap(), &draw, writes, forced);
    }
    assert!(expected_forced > 0 && forced_writes > 0 && natural_fallbacks > 0);
    assert!(counters.realized_draws.trajectory_utility > 0);
    assert_eq!(counters.forced_tu_fallbacks, expected_forced);
    assert_eq!(counters.tu_fallbacks, expected_forced + natural_fallbacks);
    assert!(counters.value_updates_per_goal[&goal(9)].original >= forced_writes);
    assert_eq!(
        baseline_sampler.random_source().capture_state(),
        matched_sampler.random_source().capture_state()
    );
    assert_eq!(
        base.rng.routes.capture_state(),
        control.rng.routes.capture_state()
    );
    assert_eq!(
        base.rng.candidates.capture_state(),
        control.rng.candidates.capture_state()
    );
    assert_eq!(
        expected_rng.capture_state(),
        control.rng.dose_fallback.unwrap().capture_state()
    );
}

#[test]
fn write_distances_count_draws_and_classifier_writes_on_a_disconnected_maze() {
    use acs2_envs::maze::geometries::{MazeGeometry, MazeSource};
    use acs2_envs::maze::topology::MazeTopology;
    use super::goal_reach::DistanceCounts;

    let topology = MazeTopology::multi_goal(&MazeGeometry {
        id: "write-distance-test",
        matrix: &[&[1; 7], &[1, 0, 9, 0, 1, 0, 1], &[1; 7]],
        max_episode_steps: 10,
        source: MazeSource::Alcs,
    }).unwrap();
    let cells = topology.walkable_cells();
    let mut distances = BTreeMap::new();
    for (source, &start) in cells.iter().enumerate() {
        for (target, &end) in cells.iter().enumerate() {
            distances.insert((goal(source as u8), goal(target as u8)), topology.shortest_distance(start, end));
        }
    }
    let goals = [goal(0), goal(1), goal(2), goal(3)];
    let mut counters = GoalReachCounters::new(UtilityConfiguration::pilot(Measure::RandomGoal), &goals);
    counters.write_distances = Some(WriteDistances::new(distances));
    let mut store = TrajectoryStore::new(10);
    let id = store.insert(trajectory(2, &[0, 1, 2])).unwrap();
    let mut sampler = acs2_trajectory::Sampler::new(
        SamplerConfiguration {
            selection: Selection { strategy: GoalStrategy::Final,
                admissibility: Admissibility::CounterfactualEpisode, candidate_filter: false },
            relabeled_proportion: 2.0 / 3.0,
            truncation: TruncationMode::Bootstrap,
        },
        ChaChaRandomSource::from_seed(23),
    );
    for (position, route, writes) in [
        (1, DrawRoute::Original, 4),
        (0, DrawRoute::Hindsight, 3),
        (0, DrawRoute::TrajectoryUtility(Some(goal(1))), 0),
        (0, DrawRoute::TrajectoryUtility(Some(goal(3))), 5),
        (0, DrawRoute::TrajectoryUtility(Some(goal(3))), 2),
        (1, DrawRoute::TrajectoryUtility(Some(goal(1))), 6),
    ] {
        let sample = sampler.draw_routed::<1, 1, 2>(&store, (id, position), &OBJECTIVE, route).unwrap();
        counters.record(store.episode(id).unwrap(), &sample, writes, false);
    }
    assert_eq!(counters.write_distances.unwrap().bins, BTreeMap::from([
        (("original", true, Some(1)), DistanceCounts { draws: 2, writes: 10 }),
        (("hindsight", true, Some(2)), DistanceCounts { draws: 1, writes: 3 }),
        (("trajectory_utility", true, Some(1)), DistanceCounts { draws: 1, writes: 0 }),
        (("trajectory_utility", false, None), DistanceCounts { draws: 2, writes: 7 }),
    ]));
}

#[test]
fn adaptive_agent_requests_routes_using_the_just_completed_episode() {
    use acs2_core::ports::environment::{Environment, StepOutcome};
    use acs2_core::ports::goal::GoalLayout;

    struct OneStepSuccess;

    impl Environment<2> for OneStepSuccess {
        fn reset(&mut self) -> Perception<2> {
            let start = self.episode_start();
            GoalLayout::<1, 1, 2>::join(&start.observation, &start.desired)
        }

        fn step(&mut self, _: usize) -> StepOutcome<2> {
            let step = self.last_step();
            StepOutcome {
                observation: GoalLayout::<1, 1, 2>::join(&step.observation, &goal(2)),
                reward: 32.0,
                terminated: true,
                truncated: false,
                info: (),
            }
        }
    }

    impl GoalEvaluator<1, 1> for OneStepSuccess {
        fn outcome(&self, step: &GoalStep<1, 1>, desired: &Goal<1>) -> GoalOutcome {
            OBJECTIVE.outcome(step, desired)
        }

        fn is_reached(&self, achieved: &Goal<1>, desired: &Goal<1>) -> bool {
            achieved == desired
        }
    }

    impl ReplayEnvironment<1, 1, 2> for OneStepSuccess {
        fn episode_start(&self) -> GoalStart<1, 1> {
            GoalStart {
                observation: Perception::new([Token(0)]),
                achieved: goal(0),
                desired: goal(2),
            }
        }

        fn last_step(&self) -> GoalStep<1, 1> {
            raw(2)
        }
    }

    struct TestRandom(Option<ChaChaRandomSource>);

    impl RandomSource for TestRandom {
        fn gen_bool(&mut self, probability: f64) -> bool {
            match &mut self.0 {
                None => probability > 0.102,
                Some(rng) => rng.gen_bool(probability),
            }
        }

        fn gen_range(&mut self, bound: usize) -> usize {
            match &mut self.0 {
                None => {
                    assert_eq!(bound, 3);
                    1
                }
                Some(rng) => rng.gen_range(bound),
            }
        }

        fn gen_unit(&mut self) -> f64 {
            match &mut self.0 {
                None => unreachable!("routing does not draw from the unit interval"),
                Some(rng) => rng.gen_unit(),
            }
        }
    }

    let parameters = UtilityConfiguration::pilot(Measure::RandomGoal);
    let mut agent = Agent::<1, 1, 2, _, _>::new(
        config(),
        replay(20),
        &[goal(2)],
        ChaChaRandomSource::from_seed(18),
        TestRandom(Some(ChaChaRandomSource::from_seed(19))),
        Some((parameters, UtilityRandom {
            routes: TestRandom(None),
            candidates: TestRandom(Some(ChaChaRandomSource::from_seed(20))),
            dose_fallback: None,
        })),
    ).with_share_policy(SharePolicy::Adaptive, &[20]);
    let mut env = OneStepSuccess;
    for step in 0..10 {
        agent.train_episode(&mut env, step);
    }
    let before = agent.trajectory_utility().unwrap();
    assert_eq!(before.share.unwrap().lambda, 0.1);
    assert_eq!(before.draw_requests, ByRoute { original: 0, hindsight: 30, trajectory_utility: 0 });
    agent.train_episode(&mut env, 10);
    let after = agent.trajectory_utility().unwrap();
    assert!(after.share.unwrap().lambda > 0.102);
    assert_eq!(after.draw_requests, ByRoute { original: 0, hindsight: 30, trajectory_utility: 3 });
}

#[test]
fn a_goal_visited_only_at_the_episode_start_is_unreached() {
    use super::goal_reach::DistanceCounts;

    let goals = [goal(0), goal(2)];
    let mut store = TrajectoryStore::new(8);
    let id = store.insert(trajectory(2, &[0, 1, 2])).unwrap();
    let mut sampler = acs2_trajectory::Sampler::new(
        SamplerConfiguration {
            selection: Selection {
                strategy: GoalStrategy::Final,
                admissibility: Admissibility::FromNonGoalState,
                candidate_filter: false,
            },
            relabeled_proportion: 2.0 / 3.0,
            truncation: TruncationMode::Bootstrap,
        },
        ChaChaRandomSource::from_seed(23),
    );
    let sample = sampler.draw_routed::<1, 1, 2>(
        &store, (id, 1), &OBJECTIVE, DrawRoute::TrajectoryUtility(Some(goal(0))),
    ).unwrap();
    assert!(!sample.provenance.fallback);
    assert_eq!(sample.goal, goal(0));
    let mut counters = GoalReachCounters::new(UtilityConfiguration::pilot(Measure::RandomGoal), &goals);
    counters.write_distances = Some(WriteDistances::new(BTreeMap::from([
        ((goal(1), goal(0)), Some(1)),
    ])));
    counters.record(store.episode(id).unwrap(), &sample, 2, false);
    assert_eq!(counters.write_distances.unwrap().bins, BTreeMap::from([
        (("trajectory_utility", false, Some(1)), DistanceCounts { draws: 1, writes: 2 }),
    ]));
}

#[test]
fn values_only_changes_only_tu_goal_entries_with_terminal_and_empty_cases() {
    let goals = [goal(2), goal(9)];
    for (transition, action, expected) in [
        (0, 0, vec![(0, 4.0, 0.0), (3, 52.0, 0.0)]),
        (1, 0, vec![(1, 20.0, 16.0)]),
        (0, 1, vec![]),
    ] {
        let mut learner = learner(&goals);
        let mut rules = learner.population().classifiers().to_vec();
        for (index, rule) in rules.iter_mut().enumerate() {
            rule.set_mark(&Perception::new([Token(0), Token(2)]));
            rule.exp = 7 + index as u32;
            rule.num = 3 + index as u32;
            rule.talp = Some(8 + index as u64);
            rule.tga = 15 + index as u64;
            rule.tav = 4.25 + index as f64;
        }
        let rewards = learner.per_goal_rewards().unwrap().clone();
        learner = learner.with_population(Population::from_classifiers(rules));
        *learner.per_goal_rewards_mut().unwrap() = rewards;
        let mut env = TwoSteps::default();
        let (id, _) = learner.collect_episode(&mut env);
        let mut sample = learner.draw_routed(
            (id, transition), &env, DrawRoute::TrajectoryUtility(Some(goal(2))),
        );
        sample.scored.sample.action = action;
        assert_eq!(sample.scored.sample.done, transition == 1);
        let before = format!("{:?}", learner.population().classifiers());
        let mut expected_values = learner.per_goal_rewards().unwrap().clone();
        let result = learner.observe_and_learn_tu(&sample, 42, TuCopyUpdate::ValuesOnly);
        assert!(matches!(result, CopyLearning::ValuesOnly { empty } if empty == expected.is_empty()));
        assert_eq!(learner.counts().values_only, 1);
        assert_eq!(learner.counts().full, 0);
        let values = learner.per_goal_rewards().unwrap();
        for &(reference, r, ir) in &expected {
            let value = expected_values.entry_mut(reference, &goal(2));
            value.r = r;
            value.ir = ir;
            value.updated = true;
        }
        for reference in 0..learner.population().len() {
            for goal in &goals {
                assert_eq!(values.entry(reference, goal), expected_values.entry(reference, goal));
            }
        }
        assert_eq!(values.updates().relabeled, expected.len() as u64);
        assert_eq!(values.updates().original, 0);
        assert_eq!(format!("{:?}", learner.population().classifiers()), before);
    }
}

struct TwoSteps {
    step: u8,
    desired: u8,
}

impl Default for TwoSteps {
    fn default() -> Self {
        Self { step: 0, desired: 9 }
    }
}

impl acs2_core::ports::environment::Environment<2> for TwoSteps {
    fn reset(&mut self) -> Perception<2> {
        self.step = 0;
        Perception::new([Token(0), Token(self.desired)])
    }

    fn step(&mut self, _: usize) -> acs2_core::ports::environment::StepOutcome<2> {
        self.step += 1;
        acs2_core::ports::environment::StepOutcome {
            observation: Perception::new([Token(self.step), Token(self.desired)]),
            reward: 0.0,
            terminated: false,
            truncated: self.step == 2,
            info: (),
        }
    }
}

impl GoalEvaluator<1, 1> for TwoSteps {
    fn outcome(&self, step: &GoalStep<1, 1>, desired: &Goal<1>) -> GoalOutcome {
        OBJECTIVE.outcome(step, desired)
    }

    fn is_reached(&self, achieved: &Goal<1>, desired: &Goal<1>) -> bool {
        achieved == desired
    }
}

impl ReplayEnvironment<1, 1, 2> for TwoSteps {
    fn episode_start(&self) -> GoalStart<1, 1> {
        GoalStart {
            observation: Perception::new([Token(0)]),
            achieved: goal(0),
            desired: goal(self.desired),
        }
    }

    fn last_step(&self) -> GoalStep<1, 1> {
        GoalStep { time_limit_reached: self.step == 2, ..raw(self.step) }
    }
}

#[test]
fn episode_goal_alp_precedes_matching_and_rl_for_the_tu_goal() {
    use crate::per_goal_reward::learning::{apply_alp, AlpSets};

    let mut env = TwoSteps::default();
    let config = Configuration { number_of_possible_actions: 1, ..config() };
    let rule = |state: u8, goal: Option<u8>, effect: u8, q: f64| {
        let mut rule = Classifier::general(Some(0), &config);
        rule.condition.set(0, Token(state));
        if let Some(goal) = goal {
            rule.condition.set(1, Token(goal));
        }
        rule.effect.set(0, Token(effect));
        rule.q = q;
        rule
    };
    let rules = vec![
        rule(0, None, 2, 0.125),
        rule(0, Some(9), 1, 0.5),
        rule(0, Some(2), 1, 0.5),
        rule(1, Some(2), 2, 0.5),
    ];
    let mut expected_population = Population::from_classifiers(rules.clone());
    let mut agent = EpisodicReplay::new(config.clone(), replay(20),
        learner(&[goal(2), goal(9)]).sampler().configuration(),
        crate::episodic_replay::CopyUpdate::Full,
        ChaChaRandomSource::from_seed(18), ChaChaRandomSource::from_seed(19))
        .with_per_goal_rewards(&[goal(2), goal(9)])
        .with_population(Population::from_classifiers(rules));
    let (id, _) = agent.collect_episode(&mut env);
    let position = (id, 0);
    let original = agent.draw_routed(position, &env, DrawRoute::Original);
    let copy = agent.draw_routed(position, &env, DrawRoute::TrajectoryUtility(Some(goal(2))));
    let raw = original.scored.sample;
    agent.per_goal_rewards_mut().unwrap().entry_mut(3, &goal(2)).r = 16.0;
    let mut expected_rewards = agent.per_goal_rewards().unwrap().clone();
    let mut sets = AlpSets {
        action_set: vec![0, 1],
        next_matched: vec![],
    };
    let outcomes = apply_alp(
        &mut expected_rewards, &mut expected_population, &mut sets, &raw, 42, &config,
        &mut ChaChaRandomSource::from_seed(99),
    );
    assert_eq!((outcomes.expected, outcomes.unexpected, outcomes.removed), (1, 1, 1));
    assert_eq!(expected_population.len(), 3);
    let sample = copy.scored.sample;
    let matched = expected_population.form_match_set(&sample.state);
    let action_set = expected_population.form_action_set(&matched, sample.action);
    let next_matched = expected_population.form_match_set(&sample.next_state);
    assert_eq!(action_set, [1]);
    let bootstrap = expected_rewards.bootstrap(&expected_population, &next_matched, &copy.goal);
    assert_eq!(bootstrap, 8.0);
    expected_rewards.update_values(&config, &action_set, &copy.goal, sample.reward, bootstrap,
        SampleOrigin::Relabeled);
    let actual = agent.observe_and_learn_tu(&copy, 42, TuCopyUpdate::EpisodeGoalAlp);
    assert!(matches!(actual, CopyLearning::EpisodeGoalAlp(actual) if actual == outcomes));
    assert_eq!(format!("{:?}", agent.population().classifiers()),
        format!("{:?}", expected_population.classifiers()));
    assert_eq!(agent.per_goal_rewards().unwrap(), &expected_rewards);
    assert_eq!(agent.population().get(0).q, 0.75);
    assert_eq!(agent.population().get(1).q, 0.5);
    assert_eq!(agent.counts().full, 1);
}

#[test]
fn a_fixed_store_has_the_same_draws_and_one_rl_step_in_all_arms() {
    let settings = [TuCopyUpdate::Full, TuCopyUpdate::ValuesOnly, TuCopyUpdate::EpisodeGoalAlp];
    let goals = [goal(0), goal(1), goal(2), goal(3), goal(9)];
    let mut env = TwoSteps::default();
    let fixed_learner = |env: &mut TwoSteps| {
        let mut learner = learner(&goals);
        env.desired = 9;
        learner.collect_episode(env);
        env.desired = 3;
        learner.collect_episode(env);
        learner
    };
    let mut learners = settings.map(|_| fixed_learner(&mut env));
    let mut utilities = settings.map(|copy_update| {
        let parameters = UtilityConfiguration { copy_update, ..UtilityConfiguration::pilot(Measure::RandomGoal) };
        let mut utility = Utility::new(parameters, rngs(), &goals);
        for episode in learners[0].store().episodes() {
            utility.on_insertion(learners[0].store(), episode.id(), &env, &scoring(&learners[0]), 4);
        }
        utility
    });
    let mut diagnostics = [AlpDiagnostics::default(); 3];
    let mut seen = [false; 4];
    for time in 3..203 {
        let mut expected = None;
        for index in 0..settings.len() {
            let learner = &mut learners[index];
            let utility = &mut utilities[index];
            let position = learner.select_transition();
            if time == 103 {
                utility.assignments.get_mut(&position.0).unwrap().goal = None;
            }
            let (route, forced) = utility.pick_route(
                learner.store(), position.0, &env, &scoring(learner), time, 0.5,
            );
            let draw = learner.draw_routed(position, &env, route);
            if let Some((expected_route, expected_forced, expected_draw)) = &expected {
                assert_eq!((route, forced, &draw), (*expected_route, *expected_forced, expected_draw));
            } else {
                expected = Some((route, forced, draw.clone()));
            }
            let realized = realized_route(&draw);
            let mode = settings[index].for_route(realized);
            let learning = learner.observe_and_learn_tu(&draw, time, mode);
            diagnostics[index].record(realized, learning);
            let counts = learner.counts();
            assert_eq!(counts.full + counts.values_only, time - 2);
            if !matches!(realized, DrawRoute::TrajectoryUtility(_)) {
                let mut control = fixed_learner(&mut env);
                let mut paired = fixed_learner(&mut env);
                control.observe_and_learn(&draw, time);
                paired.observe_and_learn_tu(&draw, time, mode);
                assert_eq!(control.snapshot(), paired.snapshot());
            }
            seen[match (route, realized) {
                (DrawRoute::TrajectoryUtility(_), DrawRoute::Original) => 3,
                (_, DrawRoute::TrajectoryUtility(_)) => 2,
                (_, DrawRoute::Hindsight) => 1,
                _ => 0,
            }] = true;
        }
    }
    assert_eq!(seen, [true; 4]);
    let measured = diagnostics.map(|stats| stats.measurements::<1, 2>(learners[0].population()));
    assert_eq!(measured[1].alp.trajectory_utility.steps, 0);
    assert_eq!(measured[0].alp.trajectory_utility.steps, measured[1].learning_steps.values_only);
    assert_eq!(measured[0].alp.trajectory_utility.steps, measured[2].learning_steps.episode_goal_alp);
    assert_eq!(measured[0].alp.original.steps, measured[2].alp.original.steps);
    assert_eq!(measured[0].alp.hindsight.steps, measured[1].alp.hindsight.steps);
}

#[test]
fn alp_diagnostics_count_insertions_removals_and_goal_numerosity() {
    use acs2_core::learning::replay::ReplaySample;
    use crate::per_goal_reward::PerGoalRewards;

    let config = config();
    let mut unanticipated = Classifier::general(Some(0), &config);
    unanticipated.condition.set(1, Token(9));
    unanticipated.num = 3;
    let mut inadequate = Classifier::general(Some(0), &config);
    inadequate.effect.set(0, Token(2));
    inadequate.q = 0.125;
    let mut population = Population::from_classifiers(vec![unanticipated, inadequate]);
    let mut values = PerGoalRewards::new(&[goal(2), goal(9)], &config, population.len());
    let mut rng = ChaChaRandomSource::from_seed(72);
    let sample = ReplaySample {
        state: Perception::new([Token(0), Token(9)]),
        next_state: Perception::new([Token(1), Token(9)]),
        action: 0,
        reward: 0.0,
        done: false,
    };
    let (_, original) = values.learn_alp(&mut population, &config, &sample, 7, &mut rng);
    assert_eq!(original, AlpOutcomes {
        steps: 1, expected: 0, unexpected: 2, children_inserted: 1, covering_inserted: 1,
        numerosity_added_to_existing: 0, removed: 1,
    });
    let (_, hindsight) = values.learn_alp(&mut population, &config, &sample, 8, &mut rng);
    assert_eq!(hindsight, AlpOutcomes {
        steps: 1, expected: 2, unexpected: 1, ..AlpOutcomes::default()
    });
    let (_, covering_only) = values.learn_alp(&mut population, &config, &ReplaySample {
        action: 1, ..sample
    }, 9, &mut rng);
    assert_eq!(covering_only, AlpOutcomes {
        steps: 1, covering_inserted: 1, ..AlpOutcomes::default()
    });

    let mut stats = AlpDiagnostics::default();
    stats.record(DrawRoute::<1>::Original, CopyLearning::Full(original));
    stats.record(DrawRoute::<1>::Hindsight, CopyLearning::Full(hindsight));
    stats.record(DrawRoute::TrajectoryUtility(Some(goal(2))), CopyLearning::EpisodeGoalAlp(covering_only));
    stats.record(DrawRoute::TrajectoryUtility(Some(goal(2))), CopyLearning::ValuesOnly { empty: true });
    let measured = stats.measurements::<1, 2>(&population);
    assert_eq!(measured.alp, AlpByRoute { original, hindsight, trajectory_utility: covering_only });
    assert_eq!(measured.learning_steps, LearningSteps {
        full: 2, values_only: 1, values_only_empty_action_set: 1, episode_goal_alp: 1
    });
    assert_eq!(measured.population, PopulationCounts {
        classifiers: 4, numerosity: 6, goal_classifiers: 2, goal_numerosity: 4
    });
}
