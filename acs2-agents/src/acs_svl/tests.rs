use super::*;
use acs2_core::{
    learning::{action_selection::EpsilonGreedy, rl::MaxFitnessBootstrap},
    ports::environment::StepOutcome,
    representation::classifier::Classifier,
    support::rng::ChaChaRandomSource as Rng,
    trial::LearningAgent,
};
use Symbol::Token;

fn p(x: u8, g: u8) -> Perception<3> {
    Perception::new([Token(x), Token(4), Token(g)])
}
fn config(epsilon: f64) -> Configuration {
    Configuration {
        epsilon,
        ..Configuration::default_protocol()
    }
}
fn rule(a: usize, q: f64, x: Option<u8>) -> Classifier<3> {
    let mut c = Classifier::general(Some(a), &config(0.8));
    c.q = q;
    if let Some(x) = x {
        c.effect.set(0, Token(x));
    }
    c
}
struct Episode {
    start: u8,
    path: Vec<u8>,
    terminal: bool,
    actions: Vec<usize>,
}
impl Episode {
    fn new(start: u8, path: Vec<u8>, terminal: bool) -> Self {
        Self {
            start,
            path,
            terminal,
            actions: vec![],
        }
    }
}
impl Environment<3> for Episode {
    fn reset(&mut self) -> Perception<3> {
        p(self.start, 7)
    }
    fn step(&mut self, a: usize) -> StepOutcome<3> {
        self.actions.push(a);
        let done = self.actions.len() == self.path.len();
        let terminated = done && self.terminal;
        StepOutcome {
            observation: p(self.path[self.actions.len() - 1], 7),
            reward: if terminated { 1000. } else { 0. },
            terminated,
            truncated: done && !terminated,
            info: (),
        }
    }
}
#[test]
fn matches_acs2_model_at_full_exploration() {
    let mut svl = Agent::new(config(1.), Rng::from_seed(22));
    let mut acs = crate::acs2::Agent::new(config(1.), Rng::from_seed(22));
    let selector = EpsilonGreedy {
        epsilon: 1.,
        number_of_possible_actions: 8,
    };
    for k in 0..60 {
        let episode = || Episode::new(0, vec![1, 1, 2, (k % 3) as u8, 3], k % 2 == 0);
        let mut a = episode();
        let mut b = episode();
        acs.run_explore_trial(&mut a, &selector, &MaxFitnessBootstrap, k * 5);
        svl.train_episode(&mut b, k * 5);
        assert_eq!(a.actions, b.actions);
        assert_eq!(acs.population().len(), svl.population.len());
        for (x, y) in acs
            .population()
            .classifiers()
            .iter()
            .zip(svl.population.classifiers())
        {
            assert_eq!(x.condition, y.condition);
            assert_eq!(x.action, y.action);
            assert_eq!(x.effect, y.effect);
            assert_eq!(x.mark, y.mark);
            assert_eq!(x.q.to_bits(), y.q.to_bits());
            assert_eq!(
                (x.num, x.exp, x.talp, x.tga, x.tav.to_bits(), x.ee),
                (y.num, y.exp, y.talp, y.tga, y.tav.to_bits(), y.ee)
            );
            assert_eq!((y.r, y.ir), (0., 0.));
        }
    }
}
#[test]
fn quality_index_no_change_and_read_only_greedy_ties() {
    let mut a = Agent::new(config(0.8), Rng::from_seed(1));
    let mut noisy = rule(1, 0.6, Some(3));
    noisy.r = 1e6;
    noisy.num = 90;
    a.population = Population::from_classifiers(vec![
        noisy,
        rule(1, 0.7, Some(2)),
        rule(1, 0.7, Some(3)),
        rule(2, 0.4, None),
        rule(4, 0.9, Some(5)),
    ]);
    for (x, v) in [(1, 80.), (2, 80.), (3, 180.), (5, 30.)] {
        a.values.insert(p(x, 7).symbols, v);
    }
    a.values.insert(p(2, 8).symbols, 900.);
    let state = p(1, 7);
    let snap = |a: &Agent<3, Rng>| {
        (
            a.rng.capture_state(),
            format!("{:?}", a.population.classifiers()),
            a.values.clone(),
        )
    };
    let before = snap(&a);
    let mut eval = Rng::from_seed(1);
    let mut count = 0;
    for _ in 0..2000 {
        let (action, value) = a.greedy_action(&state, &mut eval);
        assert_eq!(value, 80.);
        assert!([1, 2].contains(&action));
        count += usize::from(action == 1);
        assert_eq!(a.greedy_action(&p(1, 8), &mut eval), (1, 900.));
        assert_eq!(a.greedy_action(&p(0, 0), &mut eval).1, 0.);
    }
    assert!((900..1100).contains(&count));
    assert_eq!(snap(&a), before);
    let mut seen = [false; 8];
    for _ in 0..200 {
        seen[greedy(&[None; 8], &mut eval).0] = true;
    }
    assert!(seen.into_iter().all(|v| v));
}
#[test]
fn entry_after_alp_bootstraps_on_truncation_only() {
    let mut a = Agent::new(config(0.), Rng::from_seed(1));
    a.population = Population::from_classifiers(vec![rule(0, 0.50, None), rule(0, 0.51, Some(2))]);
    for (x, g, v) in [(1, 7, 100.), (2, 7, 200.), (1, 8, 500.)] {
        a.values.insert(p(x, g).symbols, v);
    }
    a.train_episode(&mut Episode::new(1, vec![1], false), 0);
    assert_eq!(a.values[&p(1, 7).symbols], 99.75);
    assert_eq!(a.population.get(0).q, 0.525);
    a.train_episode(&mut Episode::new(0, vec![1], true), 1);
    assert_eq!(a.values[&p(1, 7).symbols], 99.75 + 0.05 * (1000. - 99.75));
    assert_eq!(a.values[&p(1, 8).symbols], 500.);
    assert_eq!(a.stored(), 3);
    assert!(!a.values.contains_key(&p(0, 7).symbols));
    assert_eq!(a.updates(), 2);
}
#[test]
fn rule_rewards_do_not_influence_actions_or_values() {
    let mut a = Agent::new(config(0.8), Rng::from_seed(28));
    let mut b = Agent::new(config(0.8), Rng::from_seed(28));
    for k in 0..100 {
        for j in 0..b.population.len() {
            let c = b.population.get_mut(j);
            c.r = (j + 1) as f64 * 1e7;
            c.ir = 1e12;
        }
        let mut x = Episode::new(0, vec![1, 2, 1, 3], true);
        let mut y = Episode::new(0, vec![1, 2, 1, 3], true);
        a.train_episode(&mut x, k * 4);
        b.train_episode(&mut y, k * 4);
        assert_eq!(x.actions, y.actions);
        assert_eq!(a.values, b.values);
        assert_eq!(a.updates(), 4 * k + 4);
    }
}
