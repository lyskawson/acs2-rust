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
