use super::*;
use acs2_agents::shared_population_valuations::Decision;
use std::collections::BTreeMap;

pub(super) const NAMES: [&str; 5] = [
    "shared",
    "goal",
    "observation_goal",
    "state_list",
    "action_table",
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

pub(super) struct Frozen<'a> {
    model: &'a Model,
    task: &'a Maze,
    cache: BTreeMap<Key, Decision>,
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
                    cache.entry(p.symbols).or_insert_with(|| model.decision(&p));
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
        assert!(cap == self.task.maze.cap || cap == 100);
        let mut rng = ChaChaRandomSource::from_seed_and_stream(self.seed, self.stream(v, cap));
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
                "path":if self.fixed && v<2 {Some(actions)}else{None}}));
        }
        json!({"cap":cap,"stream":self.stream(v,cap),"success":success,"starts":records})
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
                let d = &self.cache[&p.symbols];
                for a in 0..8 {
                    let next = topology.next_cell(cell, a);
                    let actual = state(self.task, next, g);
                    let pred = d.predictions[a];
                    let row = json!({"step":target,"start":cell,"goal":goal,"action":a,
                    "scores":d.scores.map(|x|x[a]),"ties":d.ties.map(|x|x[a]),
                    "q":pred.map(|x|x.0),"predicted":pred.map(|x|observation(&x.1)),
                    "true":observation(&actual),"v_predicted":d.scores[3][a],"v_true":self.model.value(&actual),
                    "distance":topology.shortest_distance(next,goal)});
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
        let stores = self.model.stores();
        for (v, name) in NAMES.into_iter().enumerate() {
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
                "entries":stores[v].0,"logical_bytes":stores[v].1,"update_cpu":self.model.training_cpu()[v],"evaluation_cpu":elapsed});
        }
        if self.fixed {
            for key in ["L", "extended"] {
                assert_eq!(result["shared"][key], result["goal"][key]);
            }
        }
        result
    }
}
