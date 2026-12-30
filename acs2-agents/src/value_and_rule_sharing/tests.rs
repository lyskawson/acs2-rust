use super::*;
use acs2_core::{
    ports::environment::StepOutcome, representation::classifier::Classifier,
    support::rng::ChaChaRandomSource as Rng,
};
use Symbol::Token;

pub(super) fn g(n: u8) -> Goal<2> {
    Goal::new([Token(1), Token(n)])
}

pub(super) fn p(o: u8, goal: u8) -> State {
    let mut obs = Perception::new([Token(0); 8]);
    obs.symbols[0] = Token(o);
    Layout::join(&obs, &g(goal))
}

fn model(arm: Arm, goals: &[Goal<2>]) -> Agent<Rng> {
    Agent::new(
        arm,
        Configuration::default_protocol(),
        goals,
        Rng::from_seed(13),
        true,
        false,
    )
}

pub(super) fn step(done: bool) -> Step {
    Step {
        state: p(0, 1),
        action: 2,
        next_state: p(1, 1),
        reward: 100.,
        done,
    }
}

fn add(m: &mut Agent<Rng>, a: usize, x: f64) {
    let mut c = Classifier::general(Some(a), &m.config);
    c.r = if m.arm == Arm::Shared { x } else { 0. };
    let i = m.population.insert(c);
    m.goals.entries.push(m.goals.start_values(x + 1., 0.));
    if m.goals.goals().len() == 2 {
        m.goals.entry_mut(i, &g(2)).r = x + 2.;
        m.ids.insert(p(0, 2).symbols, 2);
    }
    m.ids.insert(p(0, 1).symbols, 0);
    m.ids.insert(p(1, 1).symbols, 1);
    let mut values = vec![(0, x + 3.), (1, x + 4.)];
    if m.goals.goals().len() == 2 {
        values.push((2, x + 5.));
    }
    m.extra.push(Extra {
        shared: x,
        values: SparseValues(values),
    });
    let extra = m.observation.as_mut().unwrap();
    extra.seed_fixture([p(0, 1), p(1, 1)], [(0, x + 6.), (1, x + 7.)]);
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
fn four_updates_are_distinct_and_use_after_alp_action_set_even_on_the_last_step() {
    for arm in [Arm::Shared, Arm::Goal] {
        for done in [false, true] {
            let mut m = model(arm, &[g(1), g(2)]);
            m.config.epsilon = 1.;
            let seed = (0..100)
                .find(|&n| {
                    let mut rng = Rng::from_seed(n);
                    rng.gen_bool(1.);
                    rng.gen_range(8) == 2
                })
                .unwrap();
            m.rng = Rng::from_seed(seed);
            add(&mut m, 2, 10.);
            add(&mut m, 3, 40.);
            add(&mut m, 7, 700.);
            let c = m.population.get_mut(1);
            c.condition.set(0, Token(1));
            c.effect.set(0, Token(0));
            c.q = 0.75;
            c.num = 4;
            m.train_episode(&mut Last(done), 0);
            let f = |x, boot| x + 0.05 * (100. + if done { 0. } else { 0.95 * boot } - x);
            let observation = m.observation.as_ref().unwrap();
            assert_eq!(m.population.len(), 4);
            for i in [0, 3] {
                assert_eq!(
                    [
                        m.shared(i),
                        m.goals.entry(i, &g(1)).r,
                        m.extra[i].values.read(Some(0)),
                        observation.read(i, &p(0, 1))
                    ],
                    [f(10., 30.), f(11., 30.75), f(13., 33.), f(16., 35.25)]
                );
                assert_eq!(observation.read(i, &p(0, 2)), f(16., 35.25));
                assert_eq!(observation.read(i, &p(1, 1)), 17.);
                assert_eq!(m.extra[i].values.read(Some(2)), 15.);
            }
            assert_eq!(observation.read(1, &p(1, 1)), 47.);
            assert_eq!(observation.read(2, &p(0, 1)), 706.);
        }
    }
}

#[test]
fn observation_entries_follow_insert_copy_absorption_and_removal() {
    let mut m = model(Arm::Shared, &[g(1), g(2)]);
    add(&mut m, 2, 10.);
    add(&mut m, 3, 50.);
    m.population.get_mut(0).q = 0.101;
    let s = step(false);
    let mut set = vec![0];
    m.alp(&s, &mut set, 1);
    assert_eq!(set, [1]);
    let read = |m: &Agent<Rng>, i| m.observation.as_ref().unwrap().read(i, &s.state);
    assert_eq!([read(&m, 0), read(&m, 1)], [56., 16.]);
    add(&mut m, 2, 90.);
    set = vec![1, 2];
    let q = m.population.get(1).q;
    m.alp(&s, &mut set, 2);
    assert_eq!(m.population.len(), 3);
    assert!(m.population.get(1).q > q + 0.05 * (1. - q));
    assert_eq!([read(&m, 1), read(&m, 2)], [16., 96.]);
    let covering = Step {
        action: 7,
        done: true,
        ..s
    };
    set.clear();
    m.alp(&covering, &mut set, 3);
    assert_eq!(set, [3]);
    assert_eq!(read(&m, 3), 0.);
    m.observation
        .as_mut()
        .unwrap()
        .update(&m.population, &m.config, &covering, &set, &[]);
    assert_eq!(read(&m, 3), 5.);
    assert_eq!(m.observation.as_ref().unwrap().read(3, &p(1, 2)), 0.);
}

#[test]
fn observation_ranks_moves_the_same_for_all_goals_when_no_rule_names_a_goal() {
    let mut m = model(Arm::Goal, &[g(1), g(2)]);
    for (a, v) in [(2, 10.), (4, 50.)] {
        add(&mut m, a, v);
        m.population
            .get_mut(m.population.len() - 1)
            .effect
            .set(0, Token(1));
    }
    let one = m.decision(&p(0, 1)).observation.unwrap();
    let two = m.decision(&p(0, 2)).observation.unwrap();
    assert_eq!(one.scores, two.scores);
    assert!(one.scores[4] > one.scores[2]);
    m.population.get_mut(1).condition.set(9, Token(1));
    let one = m.decision(&p(0, 1)).observation.unwrap();
    let two = m.decision(&p(0, 2)).observation.unwrap();
    assert_eq!(one.goal_ties[4], 1);
    assert_eq!(two.scores[4], None);
    assert!(two.scores[2].is_some());
}

#[test]
fn observation_and_observation_goal_are_entry_and_choice_identical_with_one_goal() {
    let mut m = model(Arm::Shared, &[g(1)]);
    for i in 0..40 {
        let s = Step {
            state: p((i % 2) as u8, 1),
            next_state: p(((i + 1) % 2) as u8, 1),
            action: (i % 3) as usize,
            reward: if i % 4 == 0 { 100. } else { 0. },
            done: i % 4 == 0,
        };
        let matched = m.population.form_match_set(&s.state);
        let mut set = m.population.form_action_set(&matched, s.action);
        m.alp(&s, &mut set, i);
        let next = m.population.form_match_set(&s.next_state);
        m.update(&s, &set, &next);
        m.observation
            .as_mut()
            .unwrap()
            .update(&m.population, &m.config, &s, &set, &next);
        m.check_fixed_observation(&g(1));
        assert_eq!(
            m.decision(&s.state).scores[2],
            m.decision(&s.state).observation.unwrap().scores
        );
    }
    for seed in 0..32 {
        let decide = m.decision(&p(0, 1));
        let mut a = Rng::from_seed(seed);
        let mut b = Rng::from_seed(seed);
        assert_eq!(
            decide.choose(2, &mut a),
            decide.observation.as_ref().unwrap().choose(&mut b)
        );
        assert_eq!(a.capture_state(), b.capture_state());
    }
}

#[test]
fn full_observation_choice_reads_the_requested_goal() {
    let mut exact = ExactRules::new(Configuration::default_protocol(), &[g(1), g(2)], false);
    for (time, goal, reward) in [(1, 1, 40.), (2, 2, 120.)] {
        let s = Step {
            state: p(0, goal),
            next_state: p(1, goal),
            reward,
            ..step(true)
        };
        exact.learn(&s, time);
    }
    let quality = 0.5 + 0.05 * (1. - 0.5);
    for (goal, value) in [(1, 2.), (2, 6.)] {
        let [condition, observation] = exact.choices(&p(0, goal));
        assert_eq!(condition.scores[2], Some(0.5 * value));
        assert_eq!(observation.scores[2], Some(quality * value));
    }
}
