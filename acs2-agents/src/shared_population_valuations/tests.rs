use super::*;
use acs2_core::{
    checkpoint::Checkpointed,
    learning::{action_selection::EpsilonGreedy, rl::MaxFitnessBootstrap},
    ports::{environment::StepOutcome, goal::GoalConditioned},
    representation::classifier::Classifier,
    support::rng::ChaChaRandomSource as Rng,
    trial::LearningAgent,
};
use acs2_envs::{goal::maze::CoordinateGoalMaze, roles::ResearchTask};
use Symbol::Token;

fn g(n: u8) -> Goal<2> {
    Goal::new([Token(1), Token(n)])
}
fn p(n: u8, goal: u8) -> State {
    let mut obs = Perception::new([Token(0); 8]);
    obs.symbols[0] = Token(n);
    Layout::join(&obs, &g(goal))
}
fn model(arm: Arm) -> Agent<Rng> {
    Agent::new(
        arm,
        Configuration::default_protocol(),
        &[g(1), g(2)],
        Rng::from_seed(13),
    )
}
fn add(m: &mut Agent<Rng>, a: usize, x: f64) {
    let mut c = Classifier::general(Some(a), &m.config);
    c.r = if m.arm == Arm::Shared { x } else { 0. };
    let i = m.population.insert(c);
    m.goals.entries.push(m.goals.start_values(x + 1., 0.));
    m.goals.entry_mut(i, &g(2)).r = x + 2.;
    m.ids.insert(p(0, 1).symbols, 0);
    m.ids.insert(p(1, 1).symbols, 1);
    m.ids.insert(p(0, 2).symbols, 2);
    m.extra.push(Extra {
        shared: x,
        values: vec![(0, x + 3.), (1, x + 4.), (2, x + 5.)],
    });
}
fn step(done: bool) -> Step {
    Step {
        state: p(0, 1),
        action: 2,
        next_state: p(1, 1),
        reward: 100.,
        done,
    }
}
fn entries(m: &Agent<Rng>, i: usize) -> [f64; 6] {
    [
        m.shared(i),
        m.goals.entry(i, &g(1)).r,
        m.goals.entry(i, &g(2)).r,
        m.extra[i].read(Some(0)),
        m.extra[i].read(Some(1)),
        m.extra[i].read(Some(2)),
    ]
}
#[test]
fn separate_targets_and_terminal() {
    for arm in [Arm::Shared, Arm::Goal] {
        for done in [false, true] {
            let mut m = model(arm);
            add(&mut m, 2, 10.);
            add(&mut m, 3, 40.);
            add(&mut m, 4, 500.);
            let c = m.population.get_mut(1);
            c.q = 0.75;
            c.num = 4;
            c.effect.set(0, Token(0));
            let s = step(done);
            m.list.insert(s.state.symbols, 80.);
            m.list.insert(s.next_state.symbols, 16.);
            m.table.entry(s.state.symbols).or_default()[2] = 19.;
            m.table.entry(s.next_state.symbols).or_default()[6] = 70.;
            let outside = entries(&m, 1);
            m.update(&s, &[0], &[1, 2]);
            let expected =
                |x: f64, next: f64| x + 0.05 * (100. + if done { 0. } else { 0.95 * next } - x);
            assert_eq!(
                entries(&m, 0),
                [
                    expected(10., 30.),
                    expected(11., 30.75),
                    12.,
                    expected(13., 33.),
                    14.,
                    15.
                ]
            );
            assert_eq!(entries(&m, 1), outside);
            assert_eq!(m.value(&s.next_state), expected(16., 80.));
            assert_eq!(m.value(&s.state), 80.);
            assert_eq!(m.q(&s.state)[2], expected(19., 70.));
            assert_eq!(m.q(&p(0, 2)), [0.; 8]);
            assert_eq!(m.value(&p(1, 2)), 0.);
            assert_eq!(m.decision(&p(1, 1)).scores[2][3], Some(132.));
        }
    }
}
#[test]
fn removal_shifts_sibling_and_inherited_entries_absorption_preserves_existing() {
    for arm in [Arm::Shared, Arm::Goal] {
        let mut m = model(arm);
        add(&mut m, 2, 10.);
        add(&mut m, 4, 50.);
        m.population.get_mut(0).q = 0.101;
        let mut set = vec![0];
        m.alp(&step(false), &mut set, 1);
        assert_eq!(set, [1]);
        assert_eq!(entries(&m, 0), [50., 51., 52., 53., 54., 55.]);
        assert_eq!(entries(&m, 1), [10., 11., 12., 13., 14., 15.]);
        add(&mut m, 2, 90.);
        set = vec![1, 2];
        let q = m.population.get(1).q;
        m.alp(&step(false), &mut set, 2);
        assert_eq!(m.population.len(), 3);
        assert!(m.population.get(1).q > q + 0.05 * (1. - q));
        assert_eq!(entries(&m, 1), [10., 11., 12., 13., 14., 15.]);
        assert_eq!(entries(&m, 2), [90., 91., 92., 93., 94., 95.]);
        let mut cover = step(true);
        cover.action = 7;
        set.clear();
        m.alp(&cover, &mut set, 3);
        assert_eq!(set, [3]);
        assert_eq!(entries(&m, 3), [0.; 6]);
        m.update(&cover, &set, &[]);
        assert_eq!(entries(&m, 3), [5., 5., 0., 5., 0., 0.]);
    }
}

#[test]
fn fully_specified_rules_separate_both_dimensions() {
    let mut m = model(Arm::Shared);
    for (i, (x, y)) in [(0, 1), (0, 2), (1, 1), (1, 2)].into_iter().enumerate() {
        add(&mut m, 2, 0.);
        m.population.get_mut(i).condition.symbols = p(x, y).symbols;
        m.population.get_mut(i).effect.set(0, Token(1 - x));
        m.extra[i] = Extra::default();
        m.goals.entries[i] = m.goals.start_values(0., 0.);
    }
    for i in 0..28 {
        let x = (i / 2 % 2) as u8;
        let y = 1 + (i % 2) as u8;
        let s = Step {
            state: p(x, y),
            next_state: p(1 - x, y),
            reward: (i + 1) as f64,
            ..step(false)
        };
        let set = m.population.form_match_set(&s.state);
        let next = m.population.form_match_set(&s.next_state);
        m.update(&s, &set, &next);
        let d = m.decision(&s.state);
        assert!(d.scores[0][2].unwrap() > 0.);
        assert_eq!(d.scores[0], d.scores[1]);
        assert_eq!(d.scores[1], d.scores[2]);
    }
}

struct Trace {
    env: GoalConditioned<CoordinateGoalMaze, 8, 2, 10>,
    state: State,
    log: Vec<Step>,
}
impl Trace {
    fn maze(name: &str) -> Self {
        let ResearchTask::GoalMaze(geo) = ResearchTask::named(name).unwrap() else {
            panic!()
        };
        let env = CoordinateGoalMaze::all_walkable(geo, 9, Box::new(Rng::from_seed(48))).unwrap();
        Self {
            env: GoalConditioned::new(env),
            state: p(0, 1),
            log: vec![],
        }
    }
}
impl Environment<10> for Trace {
    fn reset(&mut self) -> State {
        self.log.clear();
        self.state = self.env.reset();
        self.state
    }
    fn step(&mut self, action: usize) -> StepOutcome<10> {
        let out = self.env.step(action);
        self.log.push(Step {
            state: self.state,
            action,
            next_state: out.observation,
            reward: out.reward,
            done: out.terminated,
        });
        self.state = out.observation;
        out
    }
}
#[test]
fn passive_updates_preserve_training_for_both_policies() {
    for task in ["mazema", "cassandra4x4_alcs"] {
        for arm in [Arm::Shared, Arm::Goal] {
            let mut env = Trace::maze(task);
            let mut oracle = Trace::maze(task);
            let goals = env.env.environment().goal_pool().to_vec();
            let config = Configuration {
                epsilon: 0.8,
                ..Configuration::default_protocol()
            };
            let rng = || Rng::from_seed(42);
            let mut m = Agent::new(arm, config.clone(), &goals, rng());
            let mut a = crate::acs2::Agent::new(config.clone(), rng());
            let mut b =
                crate::acs2_per_goal_reward::Agent::<8, 2, 10, _>::new(config, &goals, rng());
            let mut t = 0;
            for _ in 0..60 {
                m.train_episode(&mut env, t);
                match arm {
                    Arm::Shared => {
                        a.run_explore_trial(
                            &mut oracle,
                            &EpsilonGreedy {
                                epsilon: 0.8,
                                number_of_possible_actions: 8,
                            },
                            &MaxFitnessBootstrap,
                            t,
                        );
                        let capture = a.capture();
                        assert_eq!(
                            format!("{:?}", capture.population),
                            format!("{:?}", m.population.classifiers())
                        );
                        assert_eq!(Some(capture.rng), m.rng.capture_state());
                    }
                    Arm::Goal => {
                        b.train_episode(&mut oracle, t);
                        assert_eq!(
                            b.snapshot(),
                            format!(
                                "{:?}|{:?}|{:?}",
                                m.population.classifiers(),
                                m.goals,
                                m.rng.capture_state()
                            )
                        );
                    }
                }
                assert_eq!(env.log, oracle.log);
                t += env.log.len() as u64;
            }
            assert!(m.list.values().any(|&v| v > 0.));
        }
    }
}

#[test]
fn random_moves_reproduce_list_and_recorded_table_updates() {
    let mut env = Trace::maze("mazema");
    let mut other = Trace::maze("mazema");
    let mut goals = env.env.environment().goal_pool().to_vec();
    goals.sort();
    let cfg = Configuration {
        epsilon: 1.,
        ..Configuration::default_protocol()
    };
    let rng = || Rng::from_seed(42);
    let mut m = Agent::new(Arm::Shared, cfg.clone(), &goals, rng());
    let mut v = crate::acs_svl::Agent::new(cfg.clone(), rng());
    let mut q = crate::q_learning::Agent::<8, 2, 10, _>::new(
        cfg,
        crate::q_learning::Parameters {
            alpha: 0.05,
            all_goals: false,
        },
        rng(),
        &goals,
    );
    let mut time = 0;
    for _ in 0..150 {
        m.train_episode(&mut env, time);
        v.train_episode(&mut other, time);
        assert_eq!(env.log, other.log);
        for s in &env.log {
            let (obs, g) = Layout::split(&s.state);
            let j = goals.binary_search(&g).unwrap();
            let from = q.offset(obs) + j;
            let to = q
                .observations
                .get(&Layout::split(&s.next_state).0.symbols)
                .map(|i| i + j);
            q.learn(from, to, s.action, s.reward, s.done);
        }
        time += env.log.len() as u64;
        assert_eq!(
            v.snapshot(),
            format!("{:?}|{:?}|{}", m.list, m.rng.capture_state(), time)
        );
        for (k, row) in &m.table {
            let (obs, g) = Layout::split(&State::new(*k));
            assert_eq!(
                row,
                &q.rows[q.observations[&obs.symbols] + goals.binary_search(&g).unwrap()].q
            );
        }
    }
    assert!(m.table.values().flatten().any(|&x| x > 0. && x < 50.));
}

struct Last(bool);
impl Environment<10> for Last {
    fn reset(&mut self) -> State {
        p(0, 1)
    }
    fn step(&mut self, action: usize) -> StepOutcome<10> {
        assert_eq!(action, 2);
        StepOutcome {
            observation: p(1, 1),
            reward: 100.,
            terminated: self.0,
            truncated: !self.0,
            info: (),
        }
    }
}
#[test]
fn truncated_and_terminal_episode_update_new_child_and_use_post_alp_model() {
    for done in [false, true] {
        let mut m = model(Arm::Shared);
        m.config.epsilon = 1.;
        let seed = (1..100)
            .find(|&n| {
                let mut r = Rng::from_seed(n);
                r.gen_bool(1.);
                r.gen_range(8) == 2
            })
            .unwrap();
        m.rng = Rng::from_seed(seed);
        add(&mut m, 2, 10.);
        add(&mut m, 3, 40.);
        let c = m.population.get_mut(1);
        c.condition.set(0, Token(1));
        c.effect.set(0, Token(0));
        c.q = 0.75;
        m.list.insert(p(0, 1).symbols, 80.);
        m.table.entry(p(1, 1).symbols).or_default()[5] = 70.;
        m.train_episode(&mut Last(done), 0);
        let y = if done { 0. } else { 0.95 };
        assert_eq!(m.population.len(), 3);
        for i in [0, 2] {
            assert_eq!(
                entries(&m, i),
                [
                    10. + 0.05 * (100. + y * 30. - 10.),
                    11. + 0.05 * (100. + y * 30.75 - 11.),
                    12.,
                    13. + 0.05 * (100. + y * 33. - 13.),
                    14.,
                    15.
                ]
            );
        }
        assert_eq!(m.value(&p(1, 1)), 0.05 * (100. + y * 80.));
        assert_eq!(m.q(&p(0, 1))[2], 0.05 * (100. + y * 70.));
    }
}

#[test]
fn self_transition_uses_quality_after_alp_and_no_change_prediction() {
    let mut m = model(Arm::Goal);
    add(&mut m, 2, 10.);
    add(&mut m, 2, 90.);
    m.population.get_mut(0).effect.set(0, Token(1));
    m.population.get_mut(0).q = 0.52;
    let s = Step {
        next_state: p(0, 1),
        reward: 0.,
        ..step(false)
    };
    m.list.insert(p(0, 1).symbols, 80.);
    m.list.insert(p(1, 1).symbols, 15.);
    let mut set = vec![0, 1];
    let next = m.population.form_match_set(&s.state);
    assert_eq!(m.decision(&s.state).scores[3][2], Some(15.));
    m.alp(&s, &mut set, 1);
    m.update(&s, &set, &next);
    let quality = 0.52 - 0.05 * 0.52;
    assert_eq!(m.shared(1), 90. + 0.05 * (0.95 * (quality * 10.) - 90.));
    assert_eq!(m.value(&s.state), 80. + 0.05 * (0.95 * 80. - 80.));
}

#[test]
fn positive_observation_bootstrap_on_self_transition() {
    for arm in [Arm::Goal, Arm::Shared] {
        let mut m = model(arm);
        add(&mut m, 2, 10.);
        add(&mut m, 2, 90.);
        let c = m.population.get_mut(0);
        c.effect.set(0, Token(1));
        c.q = 0.75;
        c.num = 3;
        let s = Step {
            next_state: p(0, 1),
            reward: 0.,
            ..step(false)
        };
        m.update(&s, &[0, 1], &[0, 1]);
        for (i, x) in [13., 93.].into_iter().enumerate() {
            assert_eq!(entries(&m, i)[3], x + 0.05 * (0.95 * (0.75 * 13.) - x));
        }
    }
}

#[test]
fn first_sibling_inherits_before_two_lower_indices_shift() {
    for arm in [Arm::Goal, Arm::Shared] {
        let mut m = model(arm);
        for (i, a) in [2, 3, 2, 2, 2, 4].into_iter().enumerate() {
            add(&mut m, a, 10. * (i + 1) as f64);
        }
        for i in [0, 2] {
            let c = m.population.get_mut(i);
            c.effect.set(0, Token(9));
            c.q = 0.101;
        }
        m.population.get_mut(4).condition.set(0, Token(0));
        let before = [1, 3, 4, 5, 3].map(|i| entries(&m, i));
        let mut set = vec![0, 2, 3, 4];
        m.alp(&step(false), &mut set, 1);
        assert_eq!(set, [1, 2, 4]);
        assert_eq!(m.population.len(), 5);
        assert_eq!(m.population.get(4).effect.get(0), Token(1));
        assert!(m.population.get(4).q > 0.525);
        assert_eq!([0, 1, 2, 3, 4].map(|i| entries(&m, i)), before);
    }
}

#[test]
fn passive_shared_and_observation_ties_follow_rule_shuffle() {
    let mut m = model(Arm::Goal);
    for (i, a) in [4, 2, 7, 5, 1].into_iter().enumerate() {
        add(&mut m, a, [12., 6., 3., 1., 999.][i]);
        let c = m.population.get_mut(i);
        c.q = 0.5;
        c.num = [1, 2, 4, 1, 1][i];
        if i != 4 {
            c.effect.set(0, Token(1));
        }
        *m.extra[i].entry(0) = [1., 10., 5., 20., 999.][i];
    }
    let d = m.decision(&p(0, 1));
    for (v, winners, score) in [(0, [4, 2, 7], 6.), (2, [2, 7, 5], 10.)] {
        for a in winners {
            assert_eq!(d.scores[v][a], Some(score));
        }
        for seed in 0..64 {
            let mut reference = Rng::from_seed(seed);
            let mut actual = Rng::from_seed(seed);
            let mut order = [4, 2, 7, 5];
            acs2_core::support::rng::shuffle(&mut order, &mut reference);
            let expected = order
                .into_iter()
                .rev()
                .find(|a| winners.contains(a))
                .unwrap();
            assert_eq!(d.choose(v, &mut actual), expected);
            assert_eq!(actual.capture_state(), reference.capture_state());
        }
    }
}
