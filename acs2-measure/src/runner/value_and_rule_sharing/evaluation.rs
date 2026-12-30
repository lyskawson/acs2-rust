use super::*;
use acs2_agents::value_and_rule_sharing::{Decision, RuleChoice};
use std::collections::BTreeMap;

pub(super) const NAMES: [&str; 8] = [
    "shared",
    "goal",
    "observation_goal",
    "state_list",
    "action_table",
    "observation",
    "full_condition",
    "full_observation",
];
type Key = [Symbol; 10];
pub(super) type Pairs = Vec<Pair<Cell, 2>>;

fn state(task: &Maze, cell: Cell, g: &Goal<2>) -> State {
    Layout::join(&task.maze.template.topology().perception_at(cell), g)
}
fn coords(g: &Goal<2>) -> Cell {
    let [x, y] = g.symbols.map(|s| usize::from(s.token().unwrap()));
    (x, y)
}
fn observation(p: &State) -> [u8; 8] {
    Layout::split(p).0.symbols.map(|s| s.token().unwrap())
}

struct Cached {
    main: Decision,
    exact: Option<[RuleChoice; 2]>,
}

impl Cached {
    fn choose(&self, v: usize, rng: &mut dyn RandomSource) -> usize {
        match v {
            0..=4 => self.main.choose(v, rng),
            5 => self.main.observation.as_ref().unwrap().choose(rng),
            6..=7 => self.exact.as_ref().unwrap()[v - 6].choose(rng),
            _ => panic!("unknown policy"),
        }
    }
}

pub(super) struct Frozen<'a> {
    model: &'a Model,
    task: &'a Maze,
    cache: BTreeMap<Key, Cached>,
    seed: u64,
    fixed: bool,
}

impl<'a> Frozen<'a> {
    pub fn new(model: &'a Model, task: &'a Maze, seed: u64, fixed: bool) -> Self {
        let mut cache = BTreeMap::new();
        for g in model.goals().goals() {
            for &cell in task.maze.template.topology().walkable_cells() {
                if cell != coords(g) {
                    let p = state(task, cell, g);
                    cache.entry(p.symbols).or_insert_with(|| Cached {
                        main: model.decision(&p),
                        exact: model.exact.as_ref().map(|exact| exact.choices(&p)),
                    });
                }
            }
        }
        Self {
            model,
            task,
            cache,
            seed,
            fixed,
        }
    }
    fn stream(&self, v: usize, cap: u32) -> u64 {
        let own = usize::from(self.model.arm() == Arm::Goal);
        if !self.fixed && v == own && cap == self.task.maze.cap {
            return EVALUATION_STREAM;
        }
        let index = if self.fixed && v == 1 { 0 } else { v };
        1000 + 2 * index as u64 + u64::from(cap == 100)
    }
    pub fn evaluate(&self, v: usize, cap: u32, pairs: &Pairs) -> Value {
        self.evaluate_with(v, cap, pairs, self.stream(v, cap), self.fixed && v < 2)
    }

    fn evaluate_with(&self, v: usize, cap: u32, pairs: &Pairs, stream: u64, paths: bool) -> Value {
        assert!(cap == self.task.maze.cap || cap == 100);
        let mut rng = ChaChaRandomSource::from_seed_and_stream(self.seed, stream);
        let topology = self.task.maze.template.topology();
        let mut records = Vec::with_capacity(pairs.len());
        let mut success = 0.;
        for &(start, g, weight) in pairs {
            let goal = coords(&g);
            assert_ne!(start, goal);
            let mut cell = start;
            let mut actions = Vec::new();
            for _ in 0..cap {
                let p = state(self.task, cell, &g);
                let a = self.cache[&p.symbols].choose(v, &mut rng);
                actions.push(a as u8);
                cell = topology.next_cell(cell, a);
                if cell == goal {
                    success += weight;
                    break;
                }
            }
            records.push(json!({"start":start,"goal":goal,"success":cell==goal,"steps":actions.len(),"first_action":actions[0],"weight":weight,
                "path":if paths {Some(actions)}else{None}}));
        }
        json!({"cap":cap,"stream":stream,"success":success,"starts":records})
    }
    pub fn decisions(&self, target: u64, out: &mut impl Write) {
        let topology = self.task.maze.template.topology();
        for g in self.model.goals().goals() {
            let goal = coords(g);
            for &cell in topology.walkable_cells() {
                if cell == goal {
                    continue;
                }
                let p = state(self.task, cell, g);
                let cached = &self.cache[&p.symbols];
                let d = &cached.main;
                for a in 0..8 {
                    let next = topology.next_cell(cell, a);
                    let actual = state(self.task, next, g);
                    let pred = d.predictions[a];
                    let mut row = json!({"step":target,"start":cell,"goal":goal,"action":a,
                    "scores":d.scores.map(|x|x[a]),"ties":d.ties.map(|x|x[a]),
                    "q":pred.map(|x|x.0),"predicted":pred.map(|x|observation(&x.1)),
                    "true":observation(&actual),"v_predicted":d.scores[3][a],"v_true":self.model.value(&actual),
                    "distance":topology.shortest_distance(next,goal)});
                    if let Some([condition, observation]) = &cached.exact {
                        let obs = d.observation.as_ref().unwrap();
                        let new = [obs, condition, observation];
                        row["scores"]
                            .as_array_mut()
                            .unwrap()
                            .extend(new.map(|c| json!(c.scores[a])));
                        row["added_ties"] = json!(new.map(|c| c.ties[a]));
                        let share = |names: usize, total: usize| {
                            (total != 0).then(|| names as f64 / total as f64)
                        };
                        row["goal_winner_share"] = json!([
                            share(d.goal_ties[0][a], d.ties[0][a]),
                            share(d.goal_ties[1][a], d.ties[1][a]),
                            share(d.goal_ties[2][a], d.ties[2][a]),
                            share(obs.goal_ties[a], obs.ties[a]),
                        ]);
                    }
                    writeln!(out, "{row}").unwrap();
                }
            }
        }
    }
    pub fn record(
        &self,
        blocks: &[EvaluationPlan<'_, Maze, 8, 2, 10>],
        test: &Pairs,
        archive: &Value,
    ) -> Value {
        let mut result = json!({});
        let cap = self.task.maze.cap;
        let mut stores: Vec<_> = self
            .model
            .stores()
            .into_iter()
            .zip(self.model.training_cpu())
            .map(|((entries, bytes), cpu)| (entries, bytes, cpu))
            .collect();
        if let Some(exact) = &self.model.exact {
            stores.push(self.model.observation_store());
            stores.extend(exact.stores());
        }
        for (v, (name, (entries, bytes, cpu))) in NAMES.into_iter().zip(stores).enumerate() {
            let start = thread_cpu_seconds();
            let short = self.evaluate(v, cap, test);
            let long = self.evaluate(v, 100, test);
            let mut extra = json!({});
            if !self.fixed && self.task.maze.name == "mazema" {
                for b in blocks.iter().filter(|b| b.name != "test") {
                    extra[b.name] = self.evaluate(v, cap, &b.pairs);
                }
            }
            let elapsed = thread_cpu_seconds() - start;
            if !self.fixed && v == usize::from(self.model.arm() == Arm::Goal) {
                let oracle = &archive["evaluation_blocks"]["test"];
                assert_eq!(short["success"], oracle["success"]);
                if let Some(rows) = oracle["starts"].as_array() {
                    assert_eq!(rows.len(), test.len());
                    for (i, x) in rows.iter().enumerate() {
                        for key in ["success", "steps", "first_action", "weight"] {
                            assert_eq!(x[key], short["starts"][i][key]);
                        }
                    }
                }
            }
            result[name] = json!({"L":short,"extended":long,"other_blocks":extra,
                "entries":entries,"logical_bytes":bytes,"update_cpu":cpu,"evaluation_cpu":elapsed});
        }
        if self.fixed {
            for key in ["L", "extended"] {
                assert_eq!(result["shared"][key], result["goal"][key]);
            }
            if self.model.exact.is_some() {
                for cap in [cap, 100] {
                    for (left, right) in [(2, 5), (6, 7)] {
                        let stream = self.stream(left, cap);
                        assert_eq!(
                            self.evaluate_with(left, cap, test, stream, true),
                            self.evaluate_with(right, cap, test, stream, true)
                        );
                    }
                }
            }
        }
        result
    }
}
