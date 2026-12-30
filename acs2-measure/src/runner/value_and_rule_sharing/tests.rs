use super::*;

fn parse(bytes: &[u8]) -> Vec<Value> {
    serde_json::Deserializer::from_slice(bytes)
        .into_iter::<Value>()
        .map(Result::unwrap)
        .collect()
}

fn stable(value: &mut Value) {
    match value {
        Value::Object(object) => {
            object.retain(|key, _| {
                !(key.starts_with("wall_seconds_")
                    || key.ends_with("_cpu")
                    || key.contains("cpu_seconds"))
            });
            object.values_mut().for_each(stable);
        }
        Value::Array(values) => values.iter_mut().for_each(stable),
        _ => {}
    }
}

fn compare_bits(a: &Value, b: &Value) {
    match (a, b) {
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len());
            for (key, value) in a {
                compare_bits(value, &b[key]);
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                compare_bits(x, y);
            }
        }
        (Value::Number(a), Value::Number(b)) if a.is_f64() && b.is_f64() => {
            assert_eq!(a.as_f64().unwrap().to_bits(), b.as_f64().unwrap().to_bits())
        }
        _ => assert_eq!(a, b),
    }
}

fn check(spec: &Value) -> Vec<Value> {
    let metadata = RunMetadata::test("unit");
    let run = |passive| {
        let (mut rows, mut decisions) = (Vec::new(), Vec::new());
        measure(spec, &metadata, &mut rows, &mut decisions, passive);
        (parse(&rows), parse(&decisions))
    };
    let (active, table) = run(true);
    let (disabled, disabled_table) = if spec["check_table"].is_null() {
        run(false)
    } else {
        let mut baseline = spec.clone();
        baseline.as_object_mut().unwrap().remove("check_table");
        let (mut rows, mut decisions) = (Vec::new(), Vec::new());
        measure(&baseline, &metadata, &mut rows, &mut decisions, false);
        (parse(&rows), parse(&decisions))
    };
    let (mut old_rows, mut old_decisions) = (Vec::new(), Vec::new());
    super::super::shared_population::measure(spec, &metadata, &mut old_rows, &mut old_decisions);
    for ((x, mut y), mut z) in active.iter().zip(disabled).zip(parse(&old_rows)) {
        let mut x = x.clone();
        for row in [&mut x, &mut y, &mut z] {
            row.as_object_mut().unwrap().remove("assignment");
            stable(row);
        }
        let keys = x.as_object_mut().unwrap();
        keys.remove("models");
        keys.remove("verification");
        for name in &evaluation::NAMES[5..] {
            x["values"].as_object_mut().unwrap().remove(*name).unwrap();
        }
        compare_bits(&x, &y);
        compare_bits(&x, &z);
    }
    assert_eq!(table.len(), disabled_table.len());
    assert_eq!(table.len(), parse(&old_decisions).len());
    for ((mut x, y), z) in table
        .into_iter()
        .zip(disabled_table)
        .zip(parse(&old_decisions))
    {
        x["scores"].as_array_mut().unwrap().truncate(5);
        let row = x.as_object_mut().unwrap();
        row.remove("added_ties").unwrap();
        row.remove("goal_winner_share").unwrap();
        compare_bits(&x, &y);
        compare_bits(&x, &z);
    }
    active
}

#[test]
fn every_old_record_is_identical_in_two_maze_groups_and_two_arms() {
    for (task, group, cap, protocol) in [
        ("mazema", "no_aliasing", 9, MAZE_PAIR_PROTOCOL_ID),
        ("cassandra4x4_alcs", "aliasing", 3, research_pairs::ID),
    ] {
        for arm in ["moves_by_shared", "moves_by_goal"] {
            let mut spec = json!({"task":task,"group":group,"arm":arm,"cap":cap,
                "protocol":protocol,"seed":42,"targets":[100,900],"goal":null});
            if task == "mazema" {
                spec["check_table"] = json!(true);
            }
            let rows = check(&spec);
            assert_eq!(rows.len(), 2);
            for row in rows {
                assert!(row["models"]["main"]["transitions"].is_null());
                assert!(row["models"]["transitions"].as_u64().unwrap() > 0);
                assert!(row["models"]["full_condition"]["rules"].as_u64().unwrap() > 0);
                if task == "mazema" {
                    assert_eq!(row["verification"]["table_steps"], row["actual_steps"]);
                }
            }
        }
    }
}

#[test]
fn fixed_goal_all_rows_and_exact_paths() {
    let spec = json!({"task":"mazema","arm":"moves_by_shared","cap":9,
        "protocol":MAZE_PAIR_PROTOCOL_ID,"seed":42,"targets":[100,3000],"goal":[1,2]});
    let rows = check(&spec);
    assert_eq!(rows.len(), 2);
    assert!(rows
        .iter()
        .all(|row| row["verification"]["fixed_goal"] == true
            && row["models"]["full_condition"] == row["models"]["full_observation"]));
}

struct ExactPolicyEpisode {
    start: State,
    outcome: State,
    action: usize,
    reward: f64,
}

impl Environment<10> for ExactPolicyEpisode {
    fn reset(&mut self) -> State {
        self.start
    }

    fn step(&mut self, action: usize) -> StepOutcome<10> {
        assert_eq!(action, self.action);
        StepOutcome {
            observation: self.outcome,
            reward: self.reward,
            terminated: true,
            truncated: false,
            info: (),
        }
    }
}

fn exact_policy_fixture(task: &Maze) -> (Model, Cell, [Goal<2>; 2], [usize; 2]) {
    let topology = task.maze.template.topology();
    let cells = topology.walkable_cells();
    let start = cells[0];
    let goals = [cells[1], cells[2]].map(|cell| task.maze.template.goal_at(cell));
    let before = topology.perception_at(start);
    let after = topology.perception_at(cells[1]);
    assert_ne!(before, after);
    let (seed, [a, b]) = (0..1000)
        .find_map(|seed| {
            let mut rng = ChaChaRandomSource::from_seed(seed);
            let [a, b, c] = std::array::from_fn(|_| {
                rng.gen_bool(1.);
                rng.gen_range(8)
            });
            (a != b && b == c).then_some((seed, [a, b]))
        })
        .unwrap();
    let mut config = Preset::thesis().config(8);
    config.epsilon = 1.;
    let mut model = Model::new(
        Arm::Shared,
        config,
        &goals,
        ChaChaRandomSource::from_seed(seed),
        true,
        false,
    );
    for (time, goal, action, reward) in [
        (0, goals[0], a, 100.),
        (1, goals[0], b, 98.),
        (2, goals[1], b, 40.),
    ] {
        let mut episode = ExactPolicyEpisode {
            start: Layout::join(&before, &goal),
            outcome: Layout::join(&after, &goal),
            action,
            reward,
        };
        model.train_episode(&mut episode, time);
    }
    (model, start, goals, [a, b])
}

#[test]
fn exact_policy_rollouts_keep_their_own_population() {
    let dist = distributions(&json!({"task":"mazema","cap":9,"protocol":MAZE_PAIR_PROTOCOL_ID}));
    let (model, start, [g1, g2], [a, b]) = exact_policy_fixture(&dist.test);
    let frozen = Frozen::new(&model, &dist.test, 42, false);
    let pairs = vec![(start, g1, 0.5), (start, g2, 0.5)];
    let own = frozen.evaluate(0, 9, &pairs);
    let rows = frozen.record(&[], &pairs, &json!({"evaluation_blocks":{"test":own}}));
    for cap in ["L", "extended"] {
        let first = |name: &str| {
            rows[name][cap]["starts"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["first_action"].as_u64().unwrap() as usize)
                .collect::<Vec<_>>()
        };
        assert_eq!(first("full_condition"), [a, b], "{cap}");
        assert_eq!(first("full_observation"), [b, b], "{cap}");
    }
}

#[test]
fn exact_policy_decision_scores_keep_their_own_columns() {
    let dist = distributions(&json!({"task":"mazema","cap":9,"protocol":MAZE_PAIR_PROTOCOL_ID}));
    let (model, start, [g1, g2], [a, b]) = exact_policy_fixture(&dist.test);
    let frozen = Frozen::new(&model, &dist.test, 42, false);
    let mut decisions = Vec::new();
    frozen.decisions(100, &mut decisions);
    let rows = parse(&decisions);
    let quality = 0.5 + 0.05 * (1. - 0.5);
    for (goal, action, condition, observation) in [
        (g1, a, Some(2.5), Some(2.5)),
        (
            g1,
            b,
            Some(0.5 * (0.05 * 98.)),
            Some(quality * (0.05 * 98.)),
        ),
        (g2, a, None, Some(0.)),
        (g2, b, Some(1.), Some(quality * 2.)),
    ] {
        let cell = goal.symbols.map(|s| usize::from(s.token().unwrap()));
        let r = rows
            .iter()
            .find(|r| {
                r["start"] == json!(start) && r["goal"] == json!(cell) && r["action"] == action
            })
            .unwrap();
        assert_eq!(r["scores"][6], json!(condition), "{cell:?} {action}");
        assert_eq!(r["scores"][7], json!(observation), "{cell:?} {action}");
    }
}

#[test]
fn explicit_tables_replace_the_default_schedule_without_changing_training() {
    for seed in [46, 47] {
        let mut spec = json!({"task":"mazema","arm":"moves_by_shared","cap":9,
            "protocol":MAZE_PAIR_PROTOCOL_ID,"seed":seed,"targets":[75,125,225],"goal":null});
        let run = |assignment: &Value| {
            let (mut rows, mut decisions) = (Vec::new(), Vec::new());
            measure(
                assignment,
                &RunMetadata::test("unit"),
                &mut rows,
                &mut decisions,
                true,
            );
            let mut rows = parse(&rows);
            for row in &mut rows {
                stable(row);
                row.as_object_mut().unwrap().remove("assignment");
            }
            (rows, decisions)
        };
        let (original, default) = run(&spec);
        assert_eq!(default.is_empty(), seed == 47);
        spec["decision_targets"] = json!([225]);
        let (_, last) = run(&spec);
        if seed == 46 {
            assert_eq!(default, last);
        }
        spec["decision_targets"] = json!([75, 125]);
        let (explicit, decisions) = run(&spec);
        compare_bits(&original.into(), &explicit.into());
        let rows = parse(&decisions);
        assert_eq!(rows.len(), 2 * 15 * 14 * 8);
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row["step"], [75, 125][i / (15 * 14 * 8)]);
        }
        spec["decision_targets"] = json!([]);
        assert!(run(&spec).1.is_empty());
    }
}
