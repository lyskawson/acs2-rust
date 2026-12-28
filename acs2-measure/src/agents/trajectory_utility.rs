use acs2_agents::acs2tuher::{
    AlpMeasurements, AlpOutcomes, ByRoute, CopyFirstReach, GoalReachCounters, Measurements, ReachFilter, UtilityConfiguration,
    CANDIDATE_STREAM, DOSE_FALLBACK_STREAM, ROUTE_STREAM,
};
use serde_json::{json, Value};

pub(super) fn parameters(config: UtilityConfiguration) -> Value {
    let mut parameters = json!({
        "measure": config.measure.name(),
        "candidates": config.candidates,
        "refresh_steps": config.refresh_steps,
        "route_stream": ROUTE_STREAM,
        "candidate_stream": CANDIDATE_STREAM,
        "route_probabilities": {"original": 1.0 / 3.0, "hindsight": (1.0 - config.tu_share) * (2.0 / 3.0), "trajectory_utility": config.tu_share * (2.0 / 3.0)}
    });
    if config.copy_update != acs2_agents::acs2tuher::TuCopyUpdate::Full {
        parameters["copy_update"] = json!(config.copy_update.name());
    }
    if config.tu_share != 0.5 {
        parameters["tu_share"] = json!(config.tu_share);
    }
    if config.reach_filter != ReachFilter::None {
        parameters["reach_filter"] = json!(config.reach_filter.name());
    }
    if let Some(probability) = config.dose_fallback_probability {
        parameters["dose_fallback_probability"] = json!(probability);
        parameters["dose_fallback_stream"] = json!(DOSE_FALLBACK_STREAM);
    }
    parameters
}

pub(super) fn alp(stats: AlpMeasurements, utility: Measurements) -> Value {
    let requested = utility.draw_requests;
    let realized = ByRoute {
        original: requested.original + utility.hindsight_fallbacks + utility.tu_fallbacks,
        hindsight: requested.hindsight - utility.hindsight_fallbacks,
        trajectory_utility: requested.trajectory_utility - utility.tu_fallbacks,
    };
    let total = requested.original + requested.hindsight + requested.trajectory_utility;
    let fractions = |counts: ByRoute| {
        let share = |count| (total != 0).then(|| count as f64 / total as f64);
        json!({
            "original": share(counts.original),
            "hindsight": share(counts.hindsight),
            "trajectory_utility": share(counts.trajectory_utility),
        })
    };
    let outcome = |counts: AlpOutcomes| {
        json!({
            "steps": counts.steps,
            "expected": counts.expected,
            "unexpected": counts.unexpected,
            "children_inserted": counts.children_inserted,
            "covering_inserted": counts.covering_inserted,
            "numerosity_added_to_existing": counts.numerosity_added_to_existing,
            "removed": counts.removed,
        })
    };
    json!({
        "routes": {
            "requested": by_route(requested),
            "requested_share": fractions(requested),
            "realized": by_route(realized),
            "realized_share": fractions(realized),
            "fallbacks": by_route(ByRoute {
                original: 0,
                hindsight: utility.hindsight_fallbacks,
                trajectory_utility: utility.tu_fallbacks,
            }),
        },
        "learning_steps": {
            "full": stats.learning_steps.full,
            "values_only": stats.learning_steps.values_only,
            "values_only_empty_action_set": stats.learning_steps.values_only_empty_action_set,
            "episode_goal_alp": stats.learning_steps.episode_goal_alp,
        },
        "alp_by_route": {
            "original": outcome(stats.alp.original),
            "hindsight": outcome(stats.alp.hindsight),
            "trajectory_utility": outcome(stats.alp.trajectory_utility),
        },
        "population": {
            "classifiers": stats.population.classifiers,
            "numerosity": stats.population.numerosity,
            "goal_classifiers": stats.population.goal_classifiers,
            "goal_numerosity": stats.population.goal_numerosity,
        }
    })
}

pub(super) fn goal_reach<const G: usize>(stats: &GoalReachCounters<G>) -> Value {
    let draws = stats.realized_draws;
    let total = draws.original + draws.hindsight + draws.trajectory_utility;
    let copy_reach = |copy: CopyFirstReach| {
        json!({
            "1": copy.lookahead[0], "2": copy.lookahead[1], "3-4": copy.lookahead[2],
            "5-8": copy.lookahead[3], "9+": copy.lookahead[4], "unreached": copy.unreached,
        })
    };
    let updates = stats
        .value_updates_per_goal
        .iter()
        .map(|(goal, updates)| {
            json!({
                "goal": format!("{goal:?}"),
                "updates": by_route(*updates),
            })
        })
        .collect::<Vec<_>>();
    let mut row = json!({
        "reach_filter": stats.reach_filter().name(),
        "tu_share": stats.tu_share(),
        "requested_tu_share": stats.tu_share() * (2.0 / 3.0),
        "realized_tu_share": (total > 0).then(|| draws.trajectory_utility as f64 / total as f64),
        "tu_fallbacks": stats.tu_fallbacks,
        "forced_tu_fallbacks": stats.forced_tu_fallbacks,
        "realized_draws": by_route(draws),
        "value_updates_per_goal": updates,
        "reward_carrying_updates": by_route(stats.reward_carrying_updates),
        "copy_first_reach": {
            "hindsight": copy_reach(stats.hindsight),
            "trajectory_utility": copy_reach(stats.trajectory_utility),
        },
    });
    if let Some(distances) = &stats.write_distances {
        row["write_distances"] = json!(distances.bins.iter().map(|((route, reached, distance), counts)| {
            json!({"route": route, "reached": reached, "distance": distance,
                   "draws": counts.draws, "writes": counts.writes})
        }).collect::<Vec<_>>());
    }
    row
}

fn by_route(by_route: ByRoute) -> Value {
    json!({
        "original": by_route.original,
        "hindsight": by_route.hindsight,
        "trajectory_utility": by_route.trajectory_utility
    })
}

pub(crate) fn measurements(stats: Measurements) -> Value {
    let cost = stats.cost;
    let draws = stats.draw_requests;
    let total = draws.original + draws.hindsight + draws.trajectory_utility;
    let hindsight = draws.hindsight - stats.hindsight_fallbacks;
    let utility = draws.trajectory_utility - stats.tu_fallbacks;
    let share = |count| (total > 0).then(|| count as f64 / total as f64);
    json!({
        "cost": {
            "cpu_seconds": cost.cpu_nanoseconds as f64 / 1e9,
            "scoring_cpu_seconds": cost.scoring_cpu_nanoseconds as f64 / 1e9,
            "insertion_cpu_seconds": cost.insertion_cpu_nanoseconds as f64 / 1e9,
            "insertion_scoring_cpu_seconds": cost.insertion_scoring_cpu_nanoseconds as f64 / 1e9,
            "evaluations": cost.insertions + cost.refreshes,
            "insertion_evaluations": cost.insertions,
            "refresh_evaluations": cost.refreshes,
            "candidates_sampled": cost.candidates_sampled,
            "candidates_scored": cost.candidates_scored,
            "candidate_slots_at_four": cost.candidates_at_four,
            "insertion_candidates": cost.insertion_candidates,
            "insertion_candidate_slots_at_four": cost.insertion_candidates_at_four,
            "match_sets": cost.match_sets,
            "observation_match_sets": cost.observation_match_sets,
            "value_reads": cost.value_reads,
            "trial_value_updates": cost.trial_value_updates,
            "trial_reward_entries": cost.trial_reward_entries,
            "buffer_entries": stats.buffer_entries,
            "buffer_logical_bytes": stats.buffer_logical_bytes
        },
        "diagnostics": {
            "draw_requests": by_route(draws),
            "hindsight_fallbacks": stats.hindsight_fallbacks,
            "tu_fallbacks": stats.tu_fallbacks,
            "reward_updates": by_route(stats.reward_updates),
            "realized_copy_shares": {"total": share(hindsight + utility), "hindsight": share(hindsight),
                "trajectory_utility": share(utility)},
            "assignments": stats.assigned,
            "assignments_reached_in_trajectory": stats.assigned_goals_reached,
            "assigned_goal_reached_share": (stats.assigned > 0)
                .then(|| stats.assigned_goals_reached as f64 / stats.assigned as f64),
            "distinct_assigned_goals": stats.distinct_assigned_goals,
            "updates_per_goal": {"minimum": stats.minimum_updates_per_goal,
                "median": stats.median_updates_per_goal, "maximum": stats.maximum_updates_per_goal},
            "mean_post_update_level": stats.mean_post_update_level
        }
    })
}
