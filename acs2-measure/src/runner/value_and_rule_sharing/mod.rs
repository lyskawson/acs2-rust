use super::*;
use crate::{
    pair_protocol::{MazePairDistributions, MazePairTask, MAZE_PAIR_PROTOCOL_ID},
    research_pairs,
};
use acs2_agents::value_and_rule_sharing::{Agent as Valuations, Arm, State};
use acs2_envs::{goal::maze::Coordinates, maze::topology::Cell, roles::ResearchTask};
use archive::Driver;
use evaluation::{Frozen, Pairs};
use std::io::Write;
mod archive {
    include!("../shared_population/archive.rs");
}
mod evaluation;
#[cfg(test)]
mod tests;

type Maze = MazePairTask<Coordinates, 2>;
type Model = Valuations<ChaChaRandomSource>;
type Layout = GoalLayout<8, 2, 10>;
type Env<'a> = TrainingEnvironment<'a, Maze, 8, 2, 10>;

fn distributions(spec: &Value) -> MazePairDistributions<Coordinates, 2> {
    let name = spec["task"].as_str().unwrap();
    let ResearchTask::GoalMaze(geo) = ResearchTask::named(name).unwrap() else {
        panic!("maze required")
    };
    let cap = spec["cap"].as_u64().unwrap().try_into().unwrap();
    match spec["protocol"].as_str().unwrap() {
        MAZE_PAIR_PROTOCOL_ID => MazePairDistributions::registered(name, geo, cap, "coordinates"),
        research_pairs::ID => research_pairs::registered(name, geo, cap, "coordinates"),
        _ => panic!("unknown pair protocol"),
    }
}

fn restrict(task: &mut Maze, goal: Cell) -> Pairs {
    let i = task.maze.pool.iter().position(|&x| x == goal).unwrap();
    let starts = task.starts_by_goal[i].clone();
    assert!(!starts.is_empty() && !starts.contains(&goal));
    task.maze.pool = vec![goal];
    task.starts_by_goal = vec![starts];
    let cells = task.maze.template.topology().walkable_cells();
    let g = task.maze.template.goal_at(goal);
    cells
        .iter()
        .filter(|&&c| c != goal)
        .map(|&c| (c, g, 1. / (cells.len() - 1) as f64))
        .collect()
}

pub fn measure(
    spec: &Value,
    metadata: &RunMetadata<'_>,
    rows: &mut impl Write,
    decisions: &mut impl Write,
    passive: bool,
) {
    let mut dist = distributions(spec);
    let arm = match spec["arm"].as_str().unwrap() {
        "moves_by_shared" => Arm::Shared,
        "moves_by_goal" => Arm::Goal,
        _ => panic!("unknown arm"),
    };
    let table_check = spec["check_table"].as_bool().unwrap_or_default();
    if table_check {
        assert_eq!(spec["group"], "no_aliasing");
        let topology = dist.training.maze.template.topology();
        let unique: std::collections::BTreeSet<_> = topology
            .walkable_cells()
            .iter()
            .map(|&cell| topology.perception_at(cell).symbols)
            .collect();
        assert_eq!(unique.len(), topology.walkable_cells().len());
    }
    let fixed: Option<Cell> = serde_json::from_value(spec["goal"].clone()).unwrap();
    let seed = spec["seed"].as_u64().unwrap();
    let targets: Vec<u64> = serde_json::from_value(spec["targets"].clone()).unwrap();
    let decision_targets = spec.get("decision_targets").map(|list| {
        let steps: Vec<u64> = serde_json::from_value(list.clone()).unwrap();
        assert!(fixed.is_none() && steps.iter().all(|t| targets.contains(t)));
        steps
    });
    let test = if let Some(goal) = fixed {
        assert_eq!(arm, Arm::Shared);
        restrict(&mut dist.training, goal)
    } else {
        Task::<8, 2, 10>::pairs(&dist.test)
    };
    let protocol = if spec["protocol"] == research_pairs::ID {
        research_pairs::protocol(&dist)
    } else {
        dist.protocol()
    };
    let task = protocol.training;
    let rng = |stream| ChaChaRandomSource::from_seed_and_stream(seed, stream);
    let goals: Vec<_> = task
        .maze
        .pool
        .iter()
        .map(|&c| task.maze.template.goal_at(c))
        .collect();
    let mut agent = Driver {
        agent: Model::new(
            arm,
            Preset::thesis().config(8),
            &goals,
            rng(AGENT_STREAM),
            passive,
            table_check,
        ),
        steps: 0,
    };
    let mut env = Env::new(
        task,
        Task::<8, 2, 10>::environment(task, rng(ENVIRONMENT_STREAM)),
        rng(POOL_STREAM),
    );
    let blocks: Vec<EvaluationPlan<'_, Maze, 8, 2, 10>> = protocol
        .evaluations
        .iter()
        .filter(|_| fixed.is_none())
        .map(|b| {
            let pairs = Task::<8, 2, 10>::pairs(b.task);
            EvaluationPlan {
                name: b.name,
                task: b.task,
                refs: reference::<_, 8, 2, 10>(b.task, &pairs),
                pairs,
            }
        })
        .collect();
    let plan = RunPlan {
        blocks: &blocks,
        registration: protocol.registration.as_ref(),
        second_test: None,
        seed,
        targets: &targets,
        metadata,
        evaluate_points: true,
    };
    let mut knowledge = Task::<8, 2, 10>::knowledge_transitions(task);
    if fixed.is_some() {
        knowledge
            .as_mut()
            .unwrap()
            .retain(|t| Layout::split(&t.p0).1 == goals[0]);
    }
    let mut totals = CheckpointTotals::default();
    let mut counts = MatchCounters::default();
    let mut elapsed = Duration::ZERO;
    let mut starts = vec![0u64; task.starts_by_goal[0].len()];
    let _guard = MatchCountGuard::new();
    for (point, &target) in targets.iter().enumerate() {
        let start = Instant::now();
        while env.steps < target {
            env.begin_episode();
            let time = env.steps;
            agent.train_episode(&mut env, time);
            env.end_episode();
            if fixed.is_some() {
                let initial = env.episode_start.unwrap();
                assert_eq!(initial.desired, goals[0]);
                assert_ne!(initial.achieved, initial.desired);
                let idx = task.starts_by_goal[0]
                    .iter()
                    .position(|&c| task.maze.template.goal_at(c) == initial.achieved)
                    .unwrap();
                starts[idx] += 1;
            }
        }
        elapsed += start.elapsed();
        stop_training_counts(&mut counts);
        let archive = if fixed.is_none() {
            let checkpoint = Checkpoint {
                target,
                nominal_interval: Some(point),
                train_elapsed: elapsed,
                match_counts: counts,
                previous_share_totals: &mut DrawWeight::default(),
                probe: None,
            };
            checkpoint_row(
                &agent,
                &env,
                &plan,
                knowledge.as_deref(),
                checkpoint,
                &mut totals,
            )
        } else {
            agent.agent.check_fixed_goal(&goals[0]);
            if let Some(exact) = &agent.agent.exact {
                agent.agent.check_fixed_observation(&goals[0]);
                exact.check_fixed_goal(&goals[0]);
            }
            Value::Null
        };
        let start = thread_cpu_seconds();
        let frozen = Frozen::new(&agent.agent, task, seed, fixed.is_some());
        let cache_cpu = thread_cpu_seconds() - start;
        let values = frozen.record(&blocks, &test, &archive);
        let write_table = match &decision_targets {
            Some(steps) => steps.contains(&target),
            None => {
                fixed.is_none()
                    && seed <= 46
                    && (matches!(target, 30000 | 100000) || Some(&target) == targets.last())
            }
        };
        if write_table {
            frozen.decisions(target, decisions);
        }
        let mut row = json!({"assignment":spec,"commit":metadata.commit,"source_state":metadata.source_state,
            "nominal_step":target,"actual_steps":env.steps,"episodes":env.episodes,"rules":agent.population_classifiers(),
            "control_starts":fixed.map(|_|task.starts_by_goal[0].iter().zip(&starts).collect::<Vec<_>>()),
            "archive":archive,"cache_cpu":cache_cpu,"values":values});
        if let Some(exact) = &agent.agent.exact {
            let transitions = knowledge.as_deref().unwrap();
            let [condition, observation] = exact.measures(transitions);
            let summarize = |m: acs2_agents::value_and_rule_sharing::ModelMeasures| json!({"rules":m.rules,"reliable":m.reliable,"knowledge":m.knowledge});
            let population = agent.agent.population();
            let knowledge = if fixed.is_none() {
                archive["knowledge"].as_f64().unwrap()
            } else {
                agent.knowledge(transitions).unwrap()
            };
            row["models"] = json!({
                "main":{"rules":population.len(),"reliable":population.reliable_count(Preset::thesis().config(8).theta_r),
                        "knowledge":knowledge},
                "full_condition":summarize(condition),
                "full_observation":summarize(observation),
                "transitions":transitions.len(),
            });
            row["verification"] =
                json!({"fixed_goal":fixed.is_some(),"table_steps":agent.agent.check_table()});
        }
        writeln!(rows, "{row}").unwrap();
        rows.flush().unwrap();
        start_match_counting();
    }
}
