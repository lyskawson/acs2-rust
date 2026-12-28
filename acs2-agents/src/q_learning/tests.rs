use super::*;
use acs2_core::ports::{
    environment::{Environment, StepOutcome},
    goal::{ExactMatch, GoalOutcome, GoalStart, GoalStep},
};
use acs2_core::support::rng::ChaChaRandomSource as Rng;
use acs2_envs::maze::{
    geometries::{MazeGeometry, MazeSource},
    topology::MazeTopology,
};
use acs2_trajectory::GoalEvaluator;
use Symbol::Token;

fn goal(x: u8) -> Goal<1> {
    Goal::new([Token(x)])
}
fn obs(x: u8) -> Perception<1> {
    Perception::new([Token(x)])
}
struct Walk {
    start: u8,
    goal: u8,
    path: Vec<u8>,
    at: usize,
    actions: Vec<usize>,
}
impl Walk {
    fn new(start: u8, goal: u8, path: Vec<u8>) -> Self {
        Self {
            start,
            goal,
            path,
            at: 0,
            actions: vec![],
        }
    }
}
impl Environment<2> for Walk {
    fn reset(&mut self) -> Perception<2> {
        self.at = 0;
        GoalLayout::join(&obs(self.start), &goal(self.goal))
    }
    fn step(&mut self, a: usize) -> StepOutcome<2> {
        self.actions.push(a);
        self.at += 1;
        let s = self.last_step();
        let g = goal(self.goal);
        let o = self.outcome(&s, &g);
        StepOutcome {
            observation: GoalLayout::join(&s.observation, &g),
            reward: o.reward,
            terminated: o.terminated,
            truncated: o.truncated,
            info: (),
        }
    }
}
impl GoalEvaluator<1, 1> for Walk {
    fn outcome(&self, s: &GoalStep<1, 1>, g: &Goal<1>) -> GoalOutcome {
        s.outcome(
            &ExactMatch {
                reward_on_reach: 1000.,
            },
            g,
        )
    }
    fn is_reached(&self, a: &Goal<1>, b: &Goal<1>) -> bool {
        a == b
    }
}
impl ReplayEnvironment<1, 1, 2> for Walk {
    fn episode_start(&self) -> GoalStart<1, 1> {
        GoalStart {
            observation: obs(self.start),
            achieved: goal(self.start),
            desired: goal(self.goal),
        }
    }
    fn last_step(&self) -> GoalStep<1, 1> {
        let x = self.path[self.at - 1];
        GoalStep {
            observation: obs(x),
            achieved: goal(x),
            terminal_state: false,
            time_limit_reached: self.at == self.path.len(),
        }
    }
}
fn agent(all_goals: bool, goals: &[Goal<1>]) -> Agent<1, 1, 2, Rng> {
    Agent::new(
        Configuration {
            epsilon: 0.8,
            ..Configuration::default_protocol()
        },
        Parameters {
            alpha: 0.2,
            all_goals,
        },
        Rng::from_seed(23),
        goals,
    )
}
#[test]
fn separate_goals_terminal_and_truncation() {
    let mut q = agent(false, &[goal(1), goal(2)]);
    let j = q.offset(obs(1));
    q.rows[j].q[6] = 950.;
    q.rows[j + 1].q[4] = 400.;
    for g in [1, 2] {
        let mut e = Walk::new(0, g, vec![1]);
        q.train_episode(&mut e);
        let i = q.offset(obs(0));
        assert_eq!(
            q.rows[i + g as usize - 1].q[e.actions[0]],
            if g == 1 { 200. } else { 76. }
        );
    }
    assert_eq!((q.updates(), q.updated()), (2, 2));
}
#[test]
fn all_goals_skip_changes_and_episode_end_is_goal_specific() {
    let mut q = agent(true, &[goal(0), goal(1), goal(2), goal(3)]);
    let k = q.offset(obs(2));
    for g in 0..4 {
        q.rows[k + g].q[7] = 100. * (g + 1) as f64;
    }
    let mut e = Walk::new(0, 2, vec![1, 2]);
    q.train_episode(&mut e);
    assert_eq!(q.updates(), 6);
    assert_eq!(q.updated(), 6);
    for (state, expected) in [(0, [0., 200., 0., 0.]), (1, [19., 0., 200., 76.])] {
        let j = q.offset(obs(state));
        for (g, want) in expected.into_iter().enumerate() {
            let row = &q.rows[j + g];
            assert_eq!(row.updated != 0, g != state as usize);
            assert_eq!(row.q[e.actions[state as usize]], want);
        }
    }
}
#[test]
fn singleton_has_identical_values_actions_and_stream() {
    let mut a = agent(false, &[goal(2)]);
    let mut b = agent(true, &[goal(2)]);
    for i in 0..80 {
        let path = if i % 3 == 0 { vec![1, 0] } else { vec![1, 2] };
        let mut left = Walk::new(0, 2, path.clone());
        let mut right = Walk::new(0, 2, path);
        a.train_episode(&mut left);
        b.train_episode(&mut right);
        assert_eq!(left.actions, right.actions);
        assert_eq!(a.observations, b.observations);
        assert_eq!(a.updates, b.updates);
        assert_eq!(a.rng.capture_state(), b.rng.capture_state());
        for (x, y) in a.rows.iter().zip(&b.rows) {
            assert_eq!(x.q.map(f64::to_bits), y.q.map(f64::to_bits));
            assert_eq!(x.updated, y.updated);
        }
    }
}
#[test]
fn greedy_ties_only_and_no_evaluation_writes() {
    let mut q = agent(false, &[goal(1)]);
    let j = q.offset(obs(0));
    q.rows[j].q = [1., 5., 4., 5., 0., 0., 5., 0.];
    let before = (q.rng.capture_state(), format!("{:?}", q.rows));
    let mut eval = Rng::from_seed(17);
    let mut counts = [0; 8];
    for _ in 0..6000 {
        let (a, v) = q.greedy_action(&Perception::new([Token(0), Token(1)]), &mut eval);
        assert_eq!(v, 5.);
        counts[a] += 1;
        assert_eq!(
            q.greedy_action(&Perception::new([Token(9), Token(1)]), &mut eval)
                .1,
            0.
        );
    }
    for (a, n) in counts.into_iter().enumerate() {
        if [1, 3, 6].contains(&a) {
            assert!((1800..2200).contains(&n))
        } else {
            assert_eq!(n, 0)
        }
    }
    assert_eq!(before, (q.rng.capture_state(), format!("{:?}", q.rows)));
    assert_eq!(q.observations.len(), 1);
}
#[test]
fn random_walk_recovers_all_action_values_and_shortest_moves() {
    let maze = MazeTopology::new(&MazeGeometry {
        id: "corridor",
        source: MazeSource::Pyalcs,
        max_episode_steps: 10,
        matrix: &[
            &[1, 1, 1, 1, 1, 1],
            &[1, 0, 9, 0, 0, 1],
            &[1, 1, 1, 1, 1, 1],
        ],
    })
    .unwrap();
    let cells = maze.walkable_cells();
    let goals: Vec<_> = (1..=4).map(goal).collect();
    let mut q = Agent::<8, 1, 9, _>::new(
        Configuration::default_protocol(),
        Parameters {
            alpha: 0.9,
            all_goals: true,
        },
        Rng::from_seed(9),
        &goals,
    );
    let mut rng = Rng::from_seed(13);
    let mut cell = cells[0];
    for _ in 0..100_000 {
        let a = rng.gen_range(8);
        let next = maze.next_cell(cell, a);
        let from = q.offset(maze.perception_at(cell));
        let to = q.offset(maze.perception_at(next));
        for (j, &g) in cells.iter().enumerate() {
            if g != cell {
                q.learn(
                    from + j,
                    Some(to + j),
                    a,
                    if g == next { 1000. } else { 0. },
                    g == next,
                );
            }
        }
        cell = next;
    }
    assert_eq!(q.observations.len(), 4);
    for &s in cells {
        for (j, &g) in cells.iter().enumerate().filter(|(_, g)| **g != s) {
            let p = maze.perception_at(s);
            let row = &q.rows[q.observations[&p.symbols] + j];
            let distance = |a| maze.shortest_distance(maze.next_cell(s, a), g).unwrap();
            for a in 0..8 {
                assert!((row.q[a] - (0..distance(a)).fold(1000., |v, _| v * 0.95)).abs() < 1e-9);
            }
            let (best, _) = q.greedy_action(&GoalLayout::join(&p, &goals[j]), &mut rng);
            assert_eq!(distance(best) + 1, maze.shortest_distance(s, g).unwrap());
        }
    }
}
#[test]
fn greedy_training_uses_the_episode_goal_at_the_same_observation() {
    let mut q = agent(false, &[goal(1), goal(2)]);
    q.config.epsilon = 0.;
    let from = q.offset(obs(0));
    q.rows[from].q[3] = 80.;
    q.rows[from + 1].q[6] = 40.;
    for (g, best) in [(1, 3), (2, 6)] {
        let mut walk = Walk::new(0, g, vec![g]);
        q.train_episode(&mut walk);
        assert_eq!(walk.actions, [best]);
    }
}
