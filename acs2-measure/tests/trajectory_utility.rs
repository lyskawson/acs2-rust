use acs2_agents::acs2tuher::{
    Agent, Measure, ReachFilter, SharePolicy, TuCopyUpdate, UtilityConfiguration, UtilityRandom, MATCHED_ARM, ROUTE_STREAM,
};
use acs2_agents::episodic_replay::{EpisodicAgent, EpisodicReplay};
use acs2_core::ports::goal::{Goal, GoalLayout};
use acs2_core::representation::{
    classifier::Classifier, perception::Perception, population::Population, symbol::Symbol,
};
use acs2_core::support::rng::{ChaChaRandomSource, RandomSource};
use acs2_envs::goal::maze::Coordinates;
use acs2_envs::maze::geometries::pyalcs::MAZE4;
use acs2_measure::agents::{episodic_configuration, EpisodicGoalAgent};
use acs2_measure::pair_protocol::MazePairDistributions;
use acs2_measure::runner::{
    assert_protocol_evaluation_read_only, run_goal_agent_protocol_with_sink, AgentKind, GoalAgent,
    run_protocol_with_share_policy, Preset, RunMetadata, RunSettings, ShareRun, AGENT_STREAM,
};
use acs2_measure::task::Task;
use serde_json::Value;

const SEED: u64 = 42;
const MEASURES: [Measure; 3] = [
    Measure::MeanValue,
    Measure::TrialUpdate,
    Measure::RandomGoal,
];
const REACH_ARMS: [(ReachFilter, f64); 4] = [
    (ReachFilter::Unreached, 0.75),
    (ReachFilter::Reached, 0.75),
    (ReachFilter::None, 0.75),
    (ReachFilter::None, 0.0),
];

fn reach_arm(
    reach_filter: ReachFilter,
    tu_share: f64,
    goal_reach_counters: bool,
) -> UtilityConfiguration {
    UtilityConfiguration {
        reach_filter,
        tu_share,
        goal_reach_counters,
        ..UtilityConfiguration::pilot(Measure::RandomGoal)
    }
}

fn matched_arm(probability: f64, counters: bool) -> UtilityConfiguration {
    UtilityConfiguration {
        dose_fallback_probability: Some(probability),
        ..reach_arm(ReachFilter::Unreached, 0.75, counters)
    }
}

fn agent<const S: usize, const G: usize, const M: usize>(
    actions: usize,
    goals: &[Goal<G>],
    measure: Option<Measure>,
    share: f64,
) -> Agent<S, G, M, ChaChaRandomSource, ChaChaRandomSource> {
    configured_agent(
        actions,
        goals,
        measure.map(|measure| UtilityConfiguration {
            tu_share: share,
            ..UtilityConfiguration::pilot(measure)
        }),
    )
}

fn configured_agent<const S: usize, const G: usize, const M: usize>(
    actions: usize,
    goals: &[Goal<G>],
    parameters: Option<UtilityConfiguration>,
) -> Agent<S, G, M, ChaChaRandomSource, ChaChaRandomSource> {
    let preset = Preset::thesis();
    Agent::new(
        preset.config(actions),
        episodic_configuration(preset),
        goals,
        ChaChaRandomSource::from_seed_and_stream(SEED, AGENT_STREAM),
        ChaChaRandomSource::from_seed_and_stream(SEED, acs2_trajectory::SAMPLER_STREAM),
        parameters.map(|parameters| (parameters, UtilityRandom::seeded(SEED, parameters))),
    )
}

fn without_timing(mut row: Value) -> Value {
    for key in [
        "wall_seconds_train",
        "wall_seconds_eval",
        "wall_seconds_total",
    ] {
        row.as_object_mut().unwrap().remove(key);
    }
    row
}

#[test]
fn disabled_utility_reproduces_s_plus_one_rows_pair_records_and_state() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let preset = Preset::thesis();
    let mut s_plus_one =
        EpisodicGoalAgent(
            acs2_agents::acs2her::per_goal_reward::Agent::<8, 2, 10, _, _>::new(
                preset.config(8),
                episodic_configuration(preset),
                goals,
                ChaChaRandomSource::from_seed_and_stream(SEED, AGENT_STREAM),
                ChaChaRandomSource::from_seed_and_stream(SEED, acs2_trajectory::SAMPLER_STREAM),
            ),
        );
    let mut reference = Vec::new();
    let targets = [30, 300, 1_000];
    let metadata = RunMetadata::test("identity");
    run_goal_agent_protocol_with_sink(
        &protocol,
        &mut s_plus_one,
        SEED,
        &targets,
        &metadata,
        true,
        &mut |row| reference.push(without_timing(row).to_string()),
    );
    assert!(reference[2].contains("\"winners\""));
    let disabled_parameters = [UtilityConfiguration::pilot(Measure::MeanValue)]
        .into_iter().chain(
            [TuCopyUpdate::Full, TuCopyUpdate::ValuesOnly, TuCopyUpdate::EpisodeGoalAlp]
                .map(|copy_update| UtilityConfiguration { copy_update, ..UtilityConfiguration::pilot(Measure::RandomGoal) }),
        );
    for parameters in disabled_parameters {
        let mut disabled = EpisodicGoalAgent(configured_agent::<8, 2, 10>(
            8, goals, Some(UtilityConfiguration { tu_share: 0.0, ..parameters }),
        ));
        let mut actual = Vec::new();
        run_goal_agent_protocol_with_sink(
            &protocol, &mut disabled, SEED, &targets, &metadata, true,
            &mut |row| actual.push(without_timing(row).to_string()),
        );
        assert_eq!(actual, reference);
        assert_eq!(disabled.0.snapshot(), s_plus_one.0.learner().snapshot());
        assert!(disabled.0.trajectory_utility().is_none());
    }
}

#[test]
fn all_utility_presets_evaluate_read_only_on_the_registered_pair_blocks() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    for parameters in MEASURES.map(UtilityConfiguration::pilot).into_iter().chain(
        [TuCopyUpdate::ValuesOnly, TuCopyUpdate::EpisodeGoalAlp].map(|copy_update| UtilityConfiguration {
            copy_update, alp_diagnostics: true, ..UtilityConfiguration::pilot(Measure::RandomGoal)
        }),
    ) {
        assert_protocol_evaluation_read_only(
            &protocol,
            SEED,
            &[30, 120],
            || EpisodicGoalAgent(configured_agent::<8, 2, 10>(8, goals, Some(parameters))),
            |agent| format!("{}|{:?}|{:?}", agent.0.snapshot(), agent.0.goal_reach(), agent.0.tu_alp_measurements()),
        );
    }
}

#[test]
fn all_utility_presets_act_greedily_with_exploration_point_eight() {
    let first = Goal::new([Symbol::Token(8)]);
    let second = Goal::new([Symbol::Token(9)]);
    let presets = MEASURES
        .into_iter()
        .map(|measure| (measure, 0.5))
        .chain(
            [Measure::MeanValue, Measure::RandomGoal]
                .into_iter()
                .flat_map(|measure| {
                    [0.25, 0.75, 1.0]
                        .into_iter()
                        .map(move |share| (measure, share))
                }),
        )
        .map(|(measure, tu_share)| UtilityConfiguration {
            tu_share,
            ..UtilityConfiguration::pilot(measure)
        })
        .chain(REACH_ARMS.map(|(filter, share)| reach_arm(filter, share, true)))
        .chain([matched_arm(0.6, true)])
        .chain([TuCopyUpdate::ValuesOnly, TuCopyUpdate::EpisodeGoalAlp].map(|copy_update| {
            UtilityConfiguration { copy_update, ..UtilityConfiguration::pilot(Measure::RandomGoal) }
        }))
        .map(|config| (config, None));
    let dynamic = [
        SharePolicy::Adaptive, SharePolicy::Scheduled(vec![0.4]),
        SharePolicy::Greedy { constant: None }, SharePolicy::GreedyScheduled(vec![0.4]),
    ]
        .into_iter().map(|policy| (reach_arm(ReachFilter::None, 0.5, true), Some(policy)));
    for (parameters, policy) in presets.chain(dynamic) {
        let mut agent = configured_agent::<2, 1, 3>(2, &[first, second], Some(parameters));
        if let Some(policy) = policy {
            agent = agent.with_share_policy(policy, &[100]);
        }
        let learner = agent.learner();
        let config = learner.config().clone();
        assert_eq!(config.epsilon, 0.8);
        let mut left = Classifier::general(Some(0), &config);
        left.q = 0.5;
        left.effect.symbols[0] = Symbol::Token(1);
        let mut right = left.clone();
        right.action = Some(1);
        right.q = 1.0;
        *agent.learner_mut() = EpisodicReplay::new(
            config,
            learner.replay_configuration(),
            learner.sampler().configuration(),
            learner.copy_update(),
            ChaChaRandomSource::from_seed(7),
            ChaChaRandomSource::from_seed(13),
        )
        .with_population(Population::from_classifiers(vec![left, right]))
        .with_per_goal_rewards(&[first, second]);
        let rewards = agent.learner_mut().per_goal_rewards_mut().unwrap();
        rewards.entry_mut(0, &first).r = 10.0;
        rewards.entry_mut(1, &first).r = 2.0;
        rewards.entry_mut(0, &second).r = 0.0;
        rewards.entry_mut(1, &second).r = 20.0;
        let measured = EpisodicGoalAgent(agent);
        let before = measured.0.snapshot();
        let counters_before = measured.goal_reach();
        for seed in 42..92 {
            for (goal, expected) in [(first, (0, 5.0)), (second, (1, 20.0))] {
                let state =
                    GoalLayout::<2, 1, 3>::join(&Perception::new([Symbol::Token(0); 2]), &goal);
                assert_eq!(
                    measured.eval_action(&state, &mut ChaChaRandomSource::from_seed(seed)),
                    expected
                );
            }
        }
        assert_eq!(measured.0.snapshot(), before);
        assert_eq!(measured.goal_reach(), counters_before);
    }
}

#[test]
fn measurements_partition_draws_and_keep_learning_and_utility_work_separate() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    for measure in MEASURES {
        let mut agent = EpisodicGoalAgent(agent::<8, 2, 10>(8, goals, Some(measure), 0.5));
        let mut rows = Vec::new();
        let metadata = RunMetadata {
            record_starts: false,
            ..RunMetadata::test("cost")
        };
        run_goal_agent_protocol_with_sink(
            &protocol,
            &mut agent,
            SEED,
            &[100, 6_000],
            &metadata,
            false,
            &mut |row| rows.push(row),
        );
        let row = &rows[1];
        let steps = row["actual_steps"].as_u64().unwrap();
        let learning_draws = row["replay_updates"].as_u64().unwrap();
        assert_eq!(learning_draws, 3 * steps);
        assert_eq!(row["match_formations_train"], steps + 3 * learning_draws);
        assert_eq!(row["learning_update_counts"]["full"], learning_draws);
        let stats = agent.0.trajectory_utility().unwrap();
        let draws = stats.draw_requests;
        assert_eq!(
            draws.original + draws.hindsight + draws.trajectory_utility,
            learning_draws
        );
        for count in [draws.original, draws.hindsight, draws.trajectory_utility] {
            assert!((count as f64 / learning_draws as f64 - 1.0 / 3.0).abs() < 0.013);
        }
        let cost = stats.cost;
        assert_eq!(
            row["trajectory_utility"]["cost"]["evaluations"],
            cost.insertions + cost.refreshes
        );
        assert_eq!(row["episodes"], cost.insertions);
        assert!(cost.refreshes > 0 && cost.cpu_nanoseconds > 0);
        assert!(cost.candidates_sampled < 8 * (cost.insertions + cost.refreshes));
        match measure {
            Measure::RandomGoal => {
                assert_eq!(cost.match_sets, 0);
                assert_eq!(cost.value_reads, 0);
                assert_eq!(cost.candidates_scored, 0);
            }
            Measure::MeanValue | Measure::TrialUpdate => {
                assert!(cost.match_sets > 0 && cost.value_reads > 0);
                assert_eq!(cost.candidates_scored, cost.candidates_sampled);
            }
        }
        assert_eq!(
            cost.trial_value_updates > 0,
            measure == Measure::TrialUpdate
        );
        assert_eq!(
            stats.mean_post_update_level.is_some(),
            measure == Measure::TrialUpdate
        );
        assert_eq!(
            row["replay_diagnostics"]["fallbacks"],
            stats.tu_fallbacks + stats.hindsight_fallbacks
        );
        assert_eq!(
            row["replay_diagnostics"]["strategies"]["trajectory_utility"],
            draws.trajectory_utility - stats.tu_fallbacks
        );
        assert_eq!(
            row["replay_diagnostics"]["per_goal_rewards"]["reward_updates"]["relabeled"],
            stats.reward_updates.hindsight + stats.reward_updates.trajectory_utility
        );
        assert_eq!(
            agent.0.learner().store().episodes().count(),
            stats.buffer_entries
        );
        let mut route_rng = ChaChaRandomSource::from_seed_and_stream(SEED, ROUTE_STREAM);
        let mut expected = [0; 3];
        for _ in 0..learning_draws {
            expected[route_rng.gen_range(3)] += 1;
        }
        assert_eq!(
            [draws.original, draws.hindsight, draws.trajectory_utility],
            expected
        );
    }
}

#[test]
fn cli_names_fix_the_copy_share() {
    for measure in MEASURES {
        let preset = AgentKind::from_run_name(measure.name(), 2.0 / 3.0).unwrap();
        assert_eq!(
            preset,
            AgentKind::Acs2TuHer(UtilityConfiguration::pilot(measure))
        );
        assert_eq!(preset.name(), measure.name());
        assert!(AgentKind::from_run_name(measure.name(), 0.5).is_err());
    }
}

#[test]
fn share_and_second_test_cap_preserve_state_and_all_registered_fields() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let mut protocol = distributions.protocol();
    let extended = distributions.test.with_cap(100);
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let targets = [30, 120, 500];
    for measure in [Measure::MeanValue, Measure::RandomGoal] {
        for share in [0.25, 0.5, 0.75, 1.0] {
            let make = || EpisodicGoalAgent(agent::<8, 2, 10>(8, goals, Some(measure), share));
            protocol.second_test = Some(&extended);
            assert_protocol_evaluation_read_only(&protocol, SEED, &targets, make, |agent| {
                agent.0.snapshot()
            });
            let run = |protocol: &acs2_measure::goal_protocol::TaskProtocol<'_, _>| {
                let mut agent = make();
                let mut rows = Vec::new();
                run_goal_agent_protocol_with_sink(
                    protocol,
                    &mut agent,
                    SEED,
                    &targets,
                    &RunMetadata::test("test"),
                    true,
                    &mut |row| rows.push(row),
                );
                (rows, agent.0.snapshot())
            };
            let (actual, actual_state) = run(&protocol);
            protocol.second_test = None;
            let (expected, expected_state) = run(&protocol);
            assert_eq!(actual_state, expected_state);
            for (mut actual, mut expected) in actual.into_iter().zip(expected) {
                let caps = actual.as_object_mut().unwrap().remove("test_caps").unwrap();
                let test = &expected["evaluation_blocks"]["test"];
                assert_eq!(caps["registered"]["success"], test["success"]);
                assert!(
                    caps["extended"]["success"].as_f64().unwrap()
                        >= test["success"].as_f64().unwrap()
                );
                for (short, long) in test["starts"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(caps["extended"]["starts"].as_array().unwrap())
                {
                    if short["success"] == true {
                        assert_eq!(short["success"], long["success"]);
                        assert_eq!(short["steps"], long["steps"]);
                    }
                }
                for row in [&mut actual, &mut expected] {
                    let cost = row["trajectory_utility"]["cost"].as_object_mut().unwrap();
                    cost.retain(|key, _| !key.ends_with("cpu_seconds"));
                }
                assert_eq!(
                    without_timing(actual).to_string(),
                    without_timing(expected).to_string()
                );
            }
        }
    }
}

#[test]
fn half_share_reproduces_archived_measures_rows_and_pair_records() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../fixtures/trajectory_utility_measures_pair_rows.json"
    ))
    .unwrap();
    let task = fixture["task"].as_str().unwrap();
    let acs2_envs::roles::ResearchTask::GoalMaze(geometry) =
        acs2_envs::roles::ResearchTask::named(task).unwrap()
    else {
        panic!("expected a maze");
    };
    let distributions = acs2_measure::research_pairs::registered::<Coordinates, 2>(
        task,
        geometry,
        fixture["cap"].as_u64().unwrap() as u32,
        "coordinates",
    );
    let protocol = acs2_measure::research_pairs::protocol(&distributions);
    for cell in fixture["cells"].as_array().unwrap() {
        let kind = match cell["agent"].as_str().unwrap() {
            "acs2tuher_mean_value" => Measure::MeanValue,
            "acs2tuher_random_goal" => Measure::RandomGoal,
            _ => panic!("expected an archived measure"),
        };
        let expected = cell["rows"].as_array().unwrap();
        let targets: Vec<_> = expected
            .iter()
            .map(|row| row["nominal_step"].as_u64().unwrap())
            .collect();
        let mut actual = Vec::new();
        acs2_measure::runner::run_protocol_with_sink::<_, _, 8, 2, 10>(
            &protocol,
            AgentKind::Acs2TuHer(UtilityConfiguration {
                tu_share: 0.5,
                copy_update: TuCopyUpdate::Full,
                alp_diagnostics: kind == Measure::RandomGoal,
                ..UtilityConfiguration::pilot(kind)
            }),
            fixture["seed"].as_u64().unwrap(),
            &targets,
            &RunMetadata::test("archived-pair-rows"),
            acs2_measure::runner::RunSettings {
                evaluate_points: true,
                capture_final_state: false,
            },
            &mut |row| actual.push(row),
        );
        assert_eq!(actual.len(), expected.len());
        for (row, expected) in actual.into_iter().zip(expected) {
            let mut row = without_timing(row);
            for key in ["commit", "host", "source_state", "cpu_model", "tu_alp", "goal_reach"] {
                row.as_object_mut().unwrap().remove(key);
            }
            row["trajectory_utility"]["cost"]
                .as_object_mut()
                .unwrap()
                .retain(|key, _| !key.ends_with("cpu_seconds"));
            assert_eq!(row.to_string(), expected.to_string(), "{kind:?}");
        }
    }
}

fn without_nondeterministic_fields(row: Value) -> Value {
    let mut row = without_timing(row);
    for key in ["commit", "host", "source_state", "cpu_model", "goal_reach"] {
        row.as_object_mut().unwrap().remove(key);
    }
    if let Some(cost) = row
        .get_mut("trajectory_utility")
        .and_then(|utility| utility.get_mut("cost"))
        .and_then(Value::as_object_mut)
    {
        cost.retain(|key, _| !key.ends_with("cpu_seconds"));
    }
    if let Some(extended) = row
        .get_mut("test_caps")
        .and_then(|caps| caps.get_mut("extended"))
        .and_then(Value::as_object_mut)
    {
        extended.remove("cumulative_cpu_seconds");
    }
    row
}

#[test]
fn reach_controls_reproduce_the_original_archived_rows_including_pairs() {
    let archived: Vec<Value> =
        serde_json::from_str(include_str!("data/trajectory_utility_goal_reach_rows.json")).unwrap();
    for record in archived {
        let expected = &record["row"];
        let task = expected["task"].as_str().unwrap();
        let acs2_envs::roles::ResearchTask::GoalMaze(geometry) =
            acs2_envs::roles::ResearchTask::named(task).unwrap()
        else {
            panic!("expected maze")
        };
        let cap = expected["cap"].as_u64().unwrap() as u32;
        let distributions = acs2_measure::research_pairs::registered::<Coordinates, 2>(
            task,
            geometry,
            cap,
            "coordinates",
        );
        let extended = distributions.test.with_cap(100);
        let mut protocol = acs2_measure::research_pairs::protocol(&distributions);
        protocol.second_test = Some(&extended);
        let share = if expected["agent"] == Measure::RandomGoal.name() {
            0.75
        } else {
            0.0
        };
        let mut actual = Vec::new();
        acs2_measure::runner::run_protocol_with_sink::<_, _, 8, 2, 10>(
            &protocol,
            AgentKind::Acs2TuHer(reach_arm(ReachFilter::None, share, true)),
            SEED,
            &[expected["nominal_step"].as_u64().unwrap()],
            &RunMetadata::test("original-archive"),
            acs2_measure::runner::RunSettings {
                evaluate_points: true,
                capture_final_state: false,
            },
            &mut |row| actual.push(row),
        );
        assert_eq!(actual.len(), 1);
        let actual = actual.pop().unwrap();
        assert!(actual["goal_reach"].is_object());
        assert!(actual["test_caps"].is_object());
        let mut actual = without_nondeterministic_fields(actual);
        if expected.get("test_caps").is_none() {
            actual.as_object_mut().unwrap().remove("test_caps");
        }
        assert_eq!(actual.to_string(), expected.to_string(), "share {share}");
    }
}

#[test]
fn zero_tu_share_reconciles_per_goal_original_and_relabeled_value_writes() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let mut agent = EpisodicGoalAgent(configured_agent::<8, 2, 10>(
        8,
        goals,
        Some(reach_arm(ReachFilter::None, 0.0, true)),
    ));
    let mut rows = Vec::new();
    run_goal_agent_protocol_with_sink(
        &protocol,
        &mut agent,
        SEED,
        &[60, 1000],
        &RunMetadata::test("zero-share-value-writes"),
        false,
        &mut |row| rows.push(row),
    );
    assert_eq!(rows.len(), 2);
    let mut preceding = 0;
    for row in rows {
        assert_eq!(row["agent"], "acs2her_shortened_per_goal_reward");
        let entries = row["goal_reach"]["value_updates_per_goal"]
            .as_array()
            .unwrap();
        assert_eq!(entries.len(), goals.len());
        let counts = |route: &'static str| {
            entries
                .iter()
                .map(move |entry| entry["updates"][route].as_u64().unwrap())
        };
        let diagnostics = &row["replay_diagnostics"]["per_goal_rewards"]["reward_updates"];
        let original = counts("original").sum::<u64>();
        let relabeled = counts("hindsight").sum::<u64>();
        assert_eq!(original, diagnostics["original"].as_u64().unwrap());
        assert_eq!(relabeled, diagnostics["relabeled"].as_u64().unwrap());
        assert!(original > 0 && relabeled > preceding);
        assert!(counts("hindsight").filter(|&writes| writes > 0).count() > 1);
        assert!(counts("trajectory_utility").all(|writes| writes == 0));
        preceding = relabeled;
    }
}

#[test]
fn goal_reach_counters_leave_all_five_arms_and_their_random_streams_unchanged() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let original_arms = REACH_ARMS.map(|(filter, share)| reach_arm(filter, share, true));
    for parameters in original_arms.into_iter().chain([matched_arm(0.6, true)]) {
        let run = |enabled| {
            let mut agent = EpisodicGoalAgent(configured_agent::<8, 2, 10>(
                8,
                goals,
                Some(UtilityConfiguration {
                    goal_reach_counters: enabled,
                    ..parameters
                }),
            ));
            let mut rows = Vec::new();
            run_goal_agent_protocol_with_sink(
                &protocol,
                &mut agent,
                SEED,
                &[50, 400, 1_000],
                &RunMetadata::test("counter-identity"),
                true,
                &mut |row| rows.push(row),
            );
            (rows, agent.0.snapshot())
        };
        let (actual, enabled_state) = run(true);
        let (expected, disabled_state) = run(false);
        assert_eq!(enabled_state, disabled_state);
        assert_eq!(actual.len(), expected.len());
        for (enabled, disabled) in actual.into_iter().zip(expected) {
            let counters = &enabled["goal_reach"];
            assert_eq!(
                counters["value_updates_per_goal"].as_array().unwrap().len(),
                goals.len()
            );
            assert_eq!(counters["reach_filter"], parameters.reach_filter.name());
            assert!(disabled.get("goal_reach").is_none());
            assert_eq!(
                without_nondeterministic_fields(enabled).to_string(),
                without_nondeterministic_fields(disabled).to_string()
            );
        }
        assert_protocol_evaluation_read_only(
            &protocol,
            SEED,
            &[150, 500],
            || EpisodicGoalAgent(configured_agent::<8, 2, 10>(8, goals, Some(parameters))),
            |agent| format!("{}|{:?}", agent.0.snapshot(), agent.0.goal_reach()),
        );
    }
}

#[test]
fn zero_dose_fallback_preserves_unreached_rows_counters_and_streams() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let extended = distributions.test.with_cap(100);
    let mut protocol = distributions.protocol();
    protocol.second_test = Some(&extended);
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let run = |parameters| {
        let mut agent = EpisodicGoalAgent(configured_agent::<8, 2, 10>(8, goals, Some(parameters)));
        let mut rows = Vec::new();
        run_goal_agent_protocol_with_sink(
            &protocol,
            &mut agent,
            SEED,
            &[50, 400, 2300],
            &RunMetadata::test("dose-zero"),
            true,
            &mut |row| rows.push(row),
        );
        (rows, agent.0.snapshot())
    };
    let (actual, state) = run(matched_arm(0.0, true));
    let (expected, baseline) = run(reach_arm(ReachFilter::Unreached, 0.75, true));
    assert_eq!(state, baseline);
    assert_eq!(actual.len(), 3);
    assert_eq!(actual.len(), expected.len());
    for (mut row, expected) in actual.into_iter().zip(expected) {
        assert_eq!(row["agent"], MATCHED_ARM);
        assert_eq!(
            row["goal_reach"].to_string(),
            expected["goal_reach"].to_string()
        );
        assert_eq!(row["goal_reach"]["forced_tu_fallbacks"], 0);
        assert_eq!(
            row["goal_reach"]["reward_carrying_updates"]["trajectory_utility"],
            0
        );
        row["agent"] = expected["agent"].clone();
        let parameters = row["agent_parameters"]["trajectory_utility"]
            .as_object_mut()
            .unwrap();
        assert_eq!(parameters.remove("dose_fallback_probability").unwrap(), 0.0);
        assert_eq!(
            parameters.remove("dose_fallback_stream").unwrap(),
            acs2_agents::acs2tuher::DOSE_FALLBACK_STREAM
        );
        assert_eq!(
            without_nondeterministic_fields(row).to_string(),
            without_nondeterministic_fields(expected).to_string()
        );
    }
}

#[test]
fn tu_alp_cli_named_arms_equal_the_explicit_copy_updates() {
    use std::{fs, process::Command};

    let directory = std::env::temp_dir().join(format!("acs2-alp-cli-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let run = |agent: &str, update: Option<&str>| {
        let path = directory.join("rows.jsonl");
        let mut command = Command::new(env!("CARGO_BIN_EXE_acs2-measure"));
        command
            .args([
                "--task", "maze4", "--cap", "5", "--targets", "50,500", "--seeds", "42",
                "--protocol", "maze-pairs-v1", "--agents", agent, "--per-start",
                "--second-test-cap", "100", "--tu-alp-diagnostics", "--out",
            ])
            .arg(&path);
        if let Some(update) = update {
            command.args(["--tu-copy-update", update]);
        }
        let result = command.output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        let input = fs::read_to_string(&path).unwrap();
        fs::remove_file(path).unwrap();
        input.lines().map(|line| serde_json::from_str::<Value>(line).unwrap()).collect::<Vec<_>>()
    };

    let full = Measure::RandomGoal.name();
    for (agent, update) in [
        ("acs2tuher_random_goal_values_only", "values_only"),
        ("acs2tuher_random_goal_episode_goal_alp", "episode_goal_alp"),
    ] {
        let named = run(agent, None);
        let explicit = run(full, Some(update));
        assert_eq!(named.len(), 2);
        assert_eq!(named.len(), explicit.len());
        for (left, right) in named.into_iter().zip(explicit) {
            assert_eq!(left["agent"], agent);
            assert_eq!(right["agent"], agent);
            assert_eq!(left["agent_parameters"]["trajectory_utility"]["copy_update"], update);
            assert!(left["tu_alp"]["learning_steps"][update].as_u64().unwrap() > 0);
            assert_eq!(left["goal_reach"], right["goal_reach"]);
            assert_eq!(without_nondeterministic_fields(left), without_nondeterministic_fields(right));
        }
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn goal_reach_cli_distinguishes_the_five_arms_and_requires_a_valid_dose() {
    use std::{fs, process::Command};

    let directory = std::env::temp_dir().join(format!("acs2-dose-cli-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let run = |agent: &str, share: &str, probability: Option<&str>| {
        let path = directory.join("rows.jsonl");
        let mut command = Command::new(env!("CARGO_BIN_EXE_acs2-measure"));
        command
            .args([
                "--task",
                "maze4",
                "--cap",
                "5",
                "--targets",
                "50",
                "--seeds",
                "42",
                "--protocol",
                "maze-pairs-v1",
                "--agents",
                agent,
                "--tu-share",
                share,
                "--tu-goal-reach-counters",
                "--out",
            ])
            .arg(&path);
        if let Some(probability) = probability {
            command.args(["--tu-dose-fallback", probability]);
        }
        (command.output().unwrap(), path)
    };
    let random = Measure::RandomGoal.name();
    for (input, share, q, expected) in [
        (
            "acs2tuher_random_goal_unreached",
            "0.75",
            None,
            "acs2tuher_random_goal_unreached",
        ),
        (
            "acs2tuher_random_goal_reached",
            "0.75",
            None,
            "acs2tuher_random_goal_reached",
        ),
        (random, "0.75", None, random),
        (random, "0", None, "acs2her_shortened_per_goal_reward"),
        (MATCHED_ARM, "0.75", Some("0.613622308485763"), MATCHED_ARM),
    ] {
        let (result, path) = run(input, share, q);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        let row: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(row["agent"], expected);
        assert_eq!(row["goal_reach"]["tu_share"], share.parse::<f64>().unwrap());
        assert!(row["goal_reach"].get("reward_updates").is_none());
        assert!(row["goal_reach"]["reward_carrying_updates"].is_object());
        if let Some(q) = q {
            assert_eq!(
                row["agent_parameters"]["trajectory_utility"]["dose_fallback_probability"],
                q.parse::<f64>().unwrap()
            );
        }
        fs::remove_file(path).unwrap();
    }
    for (name, probability, reason) in [
        ("acs2tuher_random_goal_unknown", None, "unknown agent"),
        (MATCHED_ARM, None, "is required"),
        (MATCHED_ARM, Some("-0.1"), "must be in [0, 1)"),
        (MATCHED_ARM, Some("1"), "must be in [0, 1)"),
        (MATCHED_ARM, Some("NaN"), "must be in [0, 1)"),
        (random, Some("0.5"), "available only"),
    ] {
        let (result, path) = run(name, "0.75", probability);
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains(reason));
        assert!(!path.exists());
    }
    fs::remove_dir(directory).unwrap();
}

#[test]
fn new_share_policies_preserve_all_learning_and_evaluation_fields_with_distance_counting() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let mut protocol = distributions.protocol();
    let extended = distributions.test.with_cap(100);
    protocol.second_test = Some(&extended);
    let goals = <_ as Task<8, 2, 10>>::training_goals(protocol.training).unwrap();
    let targets = [101, 421, 803];
    for policy in [SharePolicy::Adaptive, SharePolicy::Scheduled(vec![0.1, 0.6, 0.8])] {
        let run = |write_distances| {
            let mut rows = Vec::new();
            let state = run_protocol_with_share_policy::<_, _, 8, 2, 10>(
                &protocol, SEED, &targets, &RunMetadata::test("counter-identity"),
                RunSettings { evaluate_points: true, capture_final_state: true },
                ShareRun { policy: policy.clone(), write_distances, total_grid: false }, &mut |row| rows.push(row),
            ).unwrap();
            (rows, state)
        };
        let (measured, measured_state) = run(true);
        let (control, control_state) = run(false);
        assert_eq!(measured_state, control_state);
        for (mut measured, control) in measured.into_iter().zip(control) {
            let counters = measured["goal_reach"].as_object_mut().unwrap();
            let bins = counters.remove("write_distances").unwrap();
            assert_eq!(measured["goal_reach"], control["goal_reach"]);
            let raw = bins.as_array().unwrap();
            assert!(raw.len() > 2);
            for route in ["original", "hindsight", "trajectory_utility"] {
                let bins = || raw.iter().filter(|bin| bin["route"] == route);
                assert_eq!(bins().map(|bin| bin["draws"].as_u64().unwrap()).sum::<u64>(),
                    measured["goal_reach"]["realized_draws"][route].as_u64().unwrap());
                assert_eq!(bins().map(|bin| bin["writes"].as_u64().unwrap()).sum::<u64>(),
                    measured["trajectory_utility"]["diagnostics"]["reward_updates"][route].as_u64().unwrap());
            }
            assert_eq!(without_nondeterministic_fields(measured).to_string(),
                without_nondeterministic_fields(control).to_string());
        }
        assert_protocol_evaluation_read_only(&protocol, SEED, &targets, || {
            let agent = configured_agent::<8, 2, 10>(8, goals, Some(reach_arm(ReachFilter::None, 0.5, true)));
            EpisodicGoalAgent(agent.with_share_policy(policy.clone(), &targets))
        }, |agent| format!("{}|{:?}", agent.0.snapshot(), agent.0.goal_reach()));
    }
}

#[test]
fn adaptive_path_uses_neither_evaluation_pairs_nor_checkpoint_boundaries() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let mut protocol = distributions.protocol();
    let run = |protocol: &_, targets: &[u64]| {
        let mut rows = Vec::new();
        run_protocol_with_share_policy::<_, _, 8, 2, 10>(
            protocol, SEED, targets, &RunMetadata::test("evaluation-independence"),
            RunSettings { evaluate_points: true, capture_final_state: false },
            ShareRun { policy: SharePolicy::Adaptive, write_distances: false, total_grid: false }, &mut |row| rows.push(row),
        );
        rows
    };
    let evaluated = run(&protocol, &[311, 633, 941]);
    protocol.evaluations.retain(|block| block.name == "validation");
    let control = run(&protocol, &[101, 311, 502, 633, 701, 941]);
    for (row, control) in evaluated.iter().zip(control.iter().skip(1).step_by(2)) {
        let path = |row: &Value| {
            let share = &row["trajectory_utility"]["share"];
            ["training_episodes", "successful_training_episodes", "smoothed_success", "lambda", "cumulative"]
                .map(|field| share[field].clone())
        };
        assert_eq!(row["actual_steps"], control["actual_steps"]);
        assert_eq!(path(row), path(control));
    }
    assert_ne!(evaluated[0]["trajectory_utility"]["share"]["smoothed_success"],
        evaluated[2]["trajectory_utility"]["share"]["smoothed_success"]);
}

#[test]
fn alp_diagnostics_leave_checkpoint_rows_and_all_learning_streams_unchanged() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let protocol = distributions.protocol();
    let modes = [TuCopyUpdate::Full, TuCopyUpdate::ValuesOnly, TuCopyUpdate::EpisodeGoalAlp];
    for copy_update in modes {
        let run = |alp_diagnostics| {
            let parameters = UtilityConfiguration {
                copy_update, alp_diagnostics, ..UtilityConfiguration::pilot(Measure::RandomGoal)
            };
            let mut rows = Vec::new();
            let snapshot = acs2_measure::runner::run_protocol_with_sink::<_, _, 8, 2, 10>(
                &protocol, AgentKind::Acs2TuHer(parameters), SEED, &[32, 113, 401],
                &RunMetadata::test("alp-counter-identity"),
                RunSettings { evaluate_points: true, capture_final_state: true },
                &mut |row| rows.push(row),
            );
            (rows, snapshot)
        };
        let (enabled, with_stats) = run(true);
        let (disabled, without_stats) = run(false);
        assert_eq!(with_stats, without_stats);
        for (mut actual, expected) in enabled.into_iter().zip(disabled) {
            assert!(actual["goal_reach"]["write_distances"].as_array().is_some_and(|bins| !bins.is_empty()));
            let counts = actual.as_object_mut().unwrap().remove("tu_alp").unwrap();
            let draws = &actual["goal_reach"]["realized_draws"];
            let steps = &counts["learning_steps"];
            let alp = &counts["alp_by_route"];
            for route in ["original", "hindsight"] {
                assert_eq!(alp[route]["steps"], draws[route]);
            }
            let tu = draws["trajectory_utility"].as_u64().unwrap();
            assert!(tu > 0);
            let sum = |keys: &[&str]| keys.iter().map(|key| steps[*key].as_u64().unwrap()).sum::<u64>();
            assert_eq!(sum(&["full", "values_only", "episode_goal_alp"]),
                actual["replay_updates"].as_u64().unwrap());
            assert_eq!(alp["trajectory_utility"]["steps"], if copy_update == TuCopyUpdate::ValuesOnly { 0 } else { tu });
            assert_eq!(counts["population"]["classifiers"], actual["population_classifiers"]);
            assert_eq!(counts["population"]["numerosity"], actual["population_numerosity"]);
            assert_eq!(without_nondeterministic_fields(actual).to_string(),
                without_nondeterministic_fields(expected).to_string());
        }
    }
}

#[test]
fn greedy_share_grids_and_diagnostics_do_not_perturb_training() {
    let distributions =
        MazePairDistributions::<Coordinates, 2>::registered("maze4", &MAZE4, 5, "coordinates");
    let mut protocol = distributions.protocol();
    let extended = distributions.test.with_cap(100);
    protocol.second_test = Some(&extended);
    let targets = [101, 421, 803];
    let run = |protocol: &_, targets: &[u64], policy, total_grid, write_distances, evaluate_points| {
        let mut rows = Vec::new();
        let state = run_protocol_with_share_policy::<_, _, 8, 2, 10>(
            protocol, SEED, targets, &RunMetadata::test("greedy-probe"),
            RunSettings { evaluate_points, capture_final_state: true },
            ShareRun { policy, write_distances, total_grid },
            &mut |mut row| {
                row["greedy_probe"].as_object_mut().unwrap().remove("cpu_seconds");
                let counters = row["goal_reach"].clone();
                let mut row = without_nondeterministic_fields(row);
                row["goal_reach"] = counters;
                rows.push(row);
            },
        ).unwrap();
        (rows, state)
    };
    let greedy = SharePolicy::Greedy { constant: None };
    let (both, state) = run(&protocol, &targets, greedy.clone(), true, true, true);
    let (training_only, training_state) = run(&protocol, &targets, greedy.clone(), false, true, true);
    let training_rows: Vec<_> = both.iter().filter(|row| row["evaluation_grid"] == "training").cloned().collect();
    assert_eq!(training_rows, training_only);
    assert_eq!(state, training_state);
    let dense_targets: Vec<_> = (1..=803).collect();
    let (dense, dense_state) = run(&protocol, &dense_targets, greedy.clone(), false, false, false);
    assert!(both.iter().any(|row| row["evaluation_grid"] == "total"
        && row["actual_steps"].as_u64().unwrap() < row["nominal_step"].as_u64().unwrap()));
    for row in both.iter().filter(|row| row["evaluation_grid"] == "total") {
        let target = row["nominal_step"].as_u64().unwrap();
        let first = dense.iter().find(|row| row["total_interactions"].as_u64().unwrap() >= target).unwrap();
        for field in ["actual_steps", "episodes", "total_interactions", "match_formations_train",
            "classifier_perception_tests_train", "learning_update_counts"] {
            assert_eq!(row[field], first[field], "{field} at {target}");
        }
        let training = first["actual_steps"].as_u64().unwrap();
        let probe = first["greedy_probe"]["interactions"].as_u64().unwrap();
        assert!(training <= 50 * probe && 50 * probe < training + 250);
        assert!(row["trajectory_utility"]["share"]["nominal_interval"].is_null());
    }
    assert!(dense.iter().any(|row| row["greedy_probe"]["successes"].as_u64().unwrap() > 0));
    let (_, sparse_state) = run(&protocol, &targets, greedy.clone(), false, false, false);
    assert_eq!(state, sparse_state);
    assert_eq!(dense_state.0, state.0);
    let changed_validation = distributions.test.with_cap(13);
    let changed_test = distributions.validation.with_cap(27);
    protocol.evaluations[1].task = &changed_validation;
    protocol.evaluations[2].task = &changed_test;
    protocol.second_test = None;
    for policy in [greedy, SharePolicy::GreedyScheduled(vec![0.12, 0.6, 0.82])] {
        let original = distributions.protocol();
        let (measured, measured_state) = run(&original, &targets, policy.clone(), false, true, true);
        let (changed, changed_state) = run(&protocol, &targets, policy.clone(), false, true, true);
        let (control, control_state) = run(&protocol, &targets, policy, false, false, false);
        assert_eq!(measured_state, changed_state);
        assert_eq!(measured_state, control_state);
        for (reference, changed) in measured.iter().zip(changed) {
            assert_ne!(reference["evaluation_blocks"]["test"], changed["evaluation_blocks"]["test"]);
            assert_eq!(reference["greedy_probe"], changed["greedy_probe"]);
            assert_eq!(reference["trajectory_utility"], changed["trajectory_utility"]);
        }
        for (mut measured, control) in measured.into_iter().zip(control) {
            measured["goal_reach"].as_object_mut().unwrap().remove("write_distances");
            for field in ["greedy_probe", "goal_reach", "trajectory_utility", "replay_diagnostics",
                "actual_steps", "episodes", "match_formations_train", "classifier_perception_tests_train"] {
                assert_eq!(measured[field], control[field], "{field}");
            }
        }
    }
}
