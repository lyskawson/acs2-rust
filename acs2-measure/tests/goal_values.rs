use acs2_envs::{goal::maze::Coordinates, maze::geometries::pyalcs::MAZE4};
use acs2_measure::{
    runner::{run, AgentKind},
    task::MazeTask,
};
use std::process::Command;

#[test]
fn cli_requires_a_rate_exactly_for_table_agents() {
    for (name, alpha) in [
        ("q_learning", None),
        ("q_learning_all_goals", None),
        ("acs2", Some("0.2")),
        ("acs_svl", Some("0.2")),
        ("q_learning,acs2", Some("0.5")),
        ("q_learning", Some("0.3")),
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_acs2-measure"));
        cmd.args([
            "--agents",
            name,
            "--task",
            "maze4",
            "--cap",
            "5",
            "--targets",
            "1",
            "--out",
            "invalid",
        ]);
        if let Some(rate) = alpha {
            cmd.args(["--alpha", rate]);
        }
        let result = cmd.output().unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("--alpha"));
    }
}
#[test]
fn full_driver_preserves_training_state_and_reports_separate_stores() {
    let task = MazeTask::<Coordinates, 2>::new(
        "maze4".into(),
        &MAZE4,
        vec![(1, 1), (2, 2)],
        5,
        "coordinates",
    );
    for name in ["q_learning", "q_learning_all_goals", "acs_svl"] {
        let list = name == "acs_svl";
        let kind = AgentKind::with_rate(name, 2. / 3., (!list).then_some(0.9)).unwrap();
        let simulate = |eval| run::<_, 8, 2, 10>(&task, kind, 42, &[100, 500, 2000], "test", eval);
        let eval = simulate(true);
        let control = simulate(false);
        assert_eq!(eval.final_population, control.final_population);
        assert_eq!(eval.final_rng, control.final_rng);
        let mut previous = 0;
        for (row, other) in eval.rows.iter().zip(control.rows) {
            assert_eq!(row["agent"], name);
            assert_eq!(row["preset"]["beta"], 0.05);
            assert_eq!(row["preset"]["epsilon"], 0.8);
            assert_eq!(row["value_store"], other["value_store"]);
            let store = &row["value_store"];
            assert!(store["updates"].as_u64().unwrap() > previous);
            previous = store["updates"].as_u64().unwrap();
            assert!(store["logical_bytes"].as_u64().unwrap() > 0);
            assert!(store["ever_updated"].as_u64().unwrap() > 0);
            assert_eq!(row["knowledge"].is_number(), list);
            assert_eq!(row["population_classifiers"].as_u64().unwrap() > 0, list);
            if list {
                assert!(row["agent_parameters"].get("alpha").is_none());
                assert_eq!(store["stored"], store["ever_updated"]);
            } else {
                assert_eq!(row["agent_parameters"]["alpha"], 0.9);
                assert_eq!(row["classifier_size_bytes"], 0);
            }
            if name == "q_learning_all_goals" {
                assert!(previous > row["actual_steps"].as_u64().unwrap());
            } else {
                assert_eq!(store["updates"], row["actual_steps"]);
            }
        }
    }
}
