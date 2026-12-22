use super::*;
use std::collections::BTreeSet;

fn assignment(task: &str, arm: &str) -> Value {
    let (cap, protocol) = if task == "mazema" {
        (9, MAZE_PAIR_PROTOCOL_ID)
    } else {
        (3, research_pairs::ID)
    };
    json!({"task":task,"cap":cap,"protocol":protocol,"arm":arm,"seed":42,"targets":[50,300],"goal":null})
}
fn experiment(spec: &Value) -> (Vec<Value>, Vec<Value>) {
    let (mut out, mut table) = (vec![], vec![]);
    measure(spec, &RunMetadata::test("unit"), &mut out, &mut table);
    let read = |bytes: &[u8]| {
        serde_json::Deserializer::from_slice(bytes)
            .into_iter::<Value>()
            .map(Result::unwrap)
            .collect()
    };
    (read(&out), read(&table))
}
fn clean(mut row: Value) -> Value {
    row.as_object_mut()
        .unwrap()
        .retain(|k, _| !k.starts_with("wall_seconds_"));
    row
}
#[test]
fn archived_columns_and_every_pair_match_uninstrumented_agents() {
    for task in ["mazema", "cassandra4x4_alcs"] {
        for (arm, kind) in [
            ("moves_by_shared", AgentKind::Acs2),
            ("moves_by_goal", AgentKind::Acs2PerGoalReward),
        ] {
            let spec = assignment(task, arm);
            let d = distributions(&spec);
            let protocol = if task == "mazema" {
                d.protocol()
            } else {
                research_pairs::protocol(&d)
            };
            let mut reference = vec![];
            run_protocol_with_sink::<_, _, 8, 2, 10>(
                &protocol,
                kind,
                42,
                &[50, 300],
                &RunMetadata::test("unit"),
                RunSettings {
                    evaluate_points: true,
                    capture_final_state: false,
                },
                &mut |row| reference.push(clean(row)),
            );
            let (rows, table) = experiment(&spec);
            for (row, expected) in rows.iter().zip(reference) {
                let got = clean(row["archive"].clone());
                for (k, v) in expected.as_object().unwrap() {
                    assert_eq!(&got[k], v, "{task} {arm} {k}");
                }
                assert_eq!(got, expected);
            }
            let cells = d.test.maze.pool.len();
            assert_eq!(rows.len(), 2);
            assert_eq!(table.len(), 8 * cells * (cells - 1));
            assert!(table.iter().all(|r| r["step"] == 300
                && r["scores"].as_array().unwrap().len() == 5
                && r["start"] != r["goal"]));
            let hit = table.iter().find(|r| r["distance"] == 0).unwrap();
            assert_eq!(hit["true"].as_array().unwrap().len(), 8);
            assert!(table
                .iter()
                .all(|r| r["q"].is_null() == r["predicted"].is_null()
                    && r["q"].is_null() == r["scores"][3].is_null()));
        }
    }
}

#[test]
fn every_stream_is_standalone_and_frozen() {
    let spec = assignment("mazema", "moves_by_shared");
    let d = distributions(&spec);
    let rng = |i| ChaChaRandomSource::from_seed_and_stream(42, i);
    let mut m = Model::new(
        Arm::Shared,
        Preset::thesis().config(8),
        d.training.maze.template.goal_pool(),
        rng(1),
    );
    let mut env = Env::new(
        &d.training,
        Task::<8, 2, 10>::environment(&d.training, rng(2)),
        rng(4),
    );
    for _ in 0..50 {
        let t = env.steps;
        env.begin_episode();
        m.train_episode(&mut env, t);
        env.end_episode();
    }
    let snapshot = || {
        format!(
            "{:?}|{:?}|{:?}|{:?}",
            m.population().classifiers(),
            m.goals(),
            m.stores(),
            m.training_cpu()
        )
    };
    let before = snapshot();
    let pairs = Task::<8, 2, 10>::pairs(&d.test);
    let eval = Frozen::new(&m, &d.test, 42, false);
    let mut streams = BTreeSet::new();
    let mut rows = vec![];
    for v in 0..5 {
        for cap in [9, 100] {
            let row = eval.evaluate(v, cap, &pairs);
            assert!(streams.insert(row["stream"].as_u64().unwrap()));
            rows.push((v, cap, row));
        }
    }
    for (v, cap, row) in rows.into_iter().rev() {
        assert_eq!(
            row,
            Frozen::new(&m, &d.test, 42, false).evaluate(v, cap, &pairs)
        );
    }
    assert_eq!(before, snapshot());
}

#[test]
fn single_goal_uses_only_registered_starts_and_checks_entries_and_both_paths() {
    let mut spec = assignment("mazema", "moves_by_shared");
    let d = distributions(&spec);
    let i = 7;
    let goal = d.training.maze.pool[i];
    spec["goal"] = json!(goal);
    let (rows, table) = experiment(&spec);
    assert!(table.is_empty());
    for r in rows {
        let starts = r["control_starts"].as_array().unwrap();
        assert_eq!(
            starts.iter().map(|x| x[0].clone()).collect::<Vec<_>>(),
            json!(d.training.starts_by_goal[i])
                .as_array()
                .unwrap()
                .clone()
        );
        assert_eq!(
            starts.iter().map(|x| x[1].as_u64().unwrap()).sum::<u64>(),
            r["episodes"].as_u64().unwrap()
        );
        for cap in ["L", "extended"] {
            let v = &r["values"];
            assert_eq!(v["shared"][cap], v["goal"][cap]);
            let pairs = v["shared"][cap]["starts"].as_array().unwrap();
            assert_eq!(pairs.len(), 14);
            assert!(pairs
                .iter()
                .all(|x| x["goal"] == json!(goal) && x["start"] != x["goal"]));
        }
    }
}

#[test]
fn missing_predictions_are_not_zero_predictions() {
    let mut spec = assignment("mazema", "moves_by_shared");
    spec["targets"] = json!([1]);
    let (_, table) = experiment(&spec);
    assert!(table.iter().any(|r| r["q"].is_null()
        && r["predicted"].is_null()
        && r["scores"][3].is_null()
        && r["scores"][4] == 0.));
    assert!(table
        .iter()
        .any(|r| r["q"].is_number() && r["predicted"].is_array() && r["scores"][3].is_number()));
}

#[test]
fn true_value_uses_actual_successor_even_when_prediction_is_wrong() {
    let d = distributions(&assignment("mazema", "moves_by_goal"));
    let rng = |i| ChaChaRandomSource::from_seed_and_stream(42, i);
    let mut m = Model::new(
        Arm::Goal,
        Preset::thesis().config(8),
        d.training.maze.template.goal_pool(),
        rng(1),
    );
    let mut env = Env::new(
        &d.training,
        Task::<8, 2, 10>::environment(&d.training, rng(2)),
        rng(4),
    );
    let mut distinct = false;
    for episode in 1..=600 {
        let t = env.steps;
        env.begin_episode();
        m.train_episode(&mut env, t);
        env.end_episode();
        if episode % 100 != 0 {
            continue;
        }
        let mut bytes = vec![];
        Frozen::new(&m, &d.test, 42, false).decisions(t, &mut bytes);
        let maze = &d.test.maze.template;
        let topology = maze.topology();
        for row in serde_json::Deserializer::from_slice(&bytes).into_iter::<Value>() {
            let x = row.unwrap();
            let start: Cell = serde_json::from_value(x["start"].clone()).unwrap();
            let goal = maze.goal_at(serde_json::from_value(x["goal"].clone()).unwrap());
            let next = topology.next_cell(start, x["action"].as_u64().unwrap() as usize);
            let value = |cell| m.value(&Layout::join(&topology.perception_at(cell), &goal));
            let expected = value(next);
            let got = x["v_true"].as_f64().unwrap();
            assert!((got - expected).abs() < 1e-10);
            distinct |= expected > 0.
                && expected != value(start)
                && x["v_predicted"].is_number()
                && x["v_predicted"] != x["v_true"];
        }
    }
    assert!(distinct);
}
