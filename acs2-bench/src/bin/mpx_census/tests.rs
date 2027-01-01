use super::{checkpoint, engine::*, events::*, storage::*};
use acs2_agents::acs2::Agent;
use acs2_core::{
    checkpoint::{
        codec::{self, RunState},
        Checkpointed,
    },
    learning::{action_selection::EpsilonGreedy, rl::MaxFitnessBootstrap},
    representation::{classifier::Classifier, symbol::Symbol},
    support::{
        config::Configuration,
        rng::{ChaChaRandomSource, RandomSource},
    },
    trial::LearningAgent,
};
use acs2_envs::multiplexer::{control_bits_for, Encoding, Multiplexer};

fn compare<const N: usize, const W: usize>(
    seed: u64,
    enc: Encoding,
    steps: u64,
    u: u32,
    params: serde_json::Value,
) {
    let initial = if enc == Encoding::Flip { b'0' } else { b'2' };
    let c = super::configuration(&params, u);
    let epsilon = c.epsilon;
    let rng = || ChaChaRandomSource::from_seed(seed);
    let env = || Multiplexer::<N>::with_encoding(Box::new(rng()), enc);
    let (mut env1, mut env2) = (env(), env());
    let mut oracle = Agent::<N, _>::new(c.clone(), rng());
    let temp = std::env::temp_dir().join(format!("mpx-log-{}-{N}-{seed}", std::process::id()));
    std::fs::create_dir(&temp).unwrap();
    let mut sample = super::measure::Sample::new::<N>(enc, 503);
    let mut engine = Engine::<W>::new(
        c,
        N - 1,
        rng(),
        Events::new(control_bits_for(N), Some(&temp), true),
    );
    let selector = EpsilonGreedy {
        number_of_possible_actions: 2,
        epsilon,
    };
    for t in 1..=steps {
        oracle.run_explore_trial(&mut env1, &selector, &MaxFitnessBootstrap, t - 1);
        engine.trial(&mut env2, t);
        assert_eq!(engine.pop.len(), oracle.population().len(), "at {t}");
        if t < 15 || t % 997 == 0 || t == steps {
            let row = super::measure::census(
                &engine.pop,
                t,
                control_bits_for(N),
                N - 1,
                u as usize,
                true,
            );
            assert_eq!(row["rules"], oracle.population().len());
            let _ = sample.evaluate(&engine.pop, true);
            let _ = engine.log.interval();
            let original = RunState {
                identity: "test".into(),
                eval_interval: 6000,
                trials_used: t,
                time: t,
                trials_since_eval: t % 6000,
                peak_macro_population: 0,
                peak_rss_bytes: 0,
                wall_seconds: 0.,
                final_knowledge: 0.,
                knowledge_trials: None,
                verdict: None,
                env_rng: env1.rng().capture_state().unwrap(),
                agent: oracle.capture(),
            };
            let expected = codec::render(&original);
            let mut packed = original;
            packed.env_rng = env2.rng().capture_state().unwrap();
            packed.agent.rng = engine.rng.capture_state().unwrap();
            packed.agent.population = engine
                .pop
                .ordered()
                .iter()
                .map(|r| r.expand(initial))
                .collect();
            assert_eq!(
                engine.log.reliable as usize,
                oracle.population().reliable_count(0.9)
            );
            let actual = codec::render(&packed);
            if actual != expected {
                let (i, (a, b)) = actual
                    .lines()
                    .zip(expected.lines())
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .unwrap();
                panic!("at {t}, line {i}: {a} versus {b}")
            }
            if t == steps {
                let path = std::env::temp_dir()
                    .join(format!("oracle-{}-{N}-{seed}.ckpt", std::process::id()));
                packed.agent.population.clear();
                checkpoint::save(&path, &packed, &engine, initial);
                assert!(std::fs::read_to_string(&path).unwrap() == expected);
                let mut other = Engine::<W>::new(
                    engine.c.clone(),
                    N - 1,
                    rng(),
                    Events::new(control_bits_for(N), None, false),
                );
                let head = checkpoint::load::<N, W>(&path, &mut other, initial);
                checkpoint::save(&path, &head, &other, initial);
                assert!(std::fs::read_to_string(&path).unwrap() == expected);
                std::fs::remove_file(path).unwrap();
            }
        }
    }
    engine.log.finish();
    for file in ["lineage.zst", "turnover.zst"] {
        let path = temp.join(file);
        assert!(std::process::Command::new("zstd")
            .arg("-qt")
            .arg(&path)
            .status()
            .unwrap()
            .success());
        assert!(std::fs::metadata(&path).unwrap().len() > 50);
        std::fs::remove_file(path).unwrap();
    }
    std::fs::remove_dir(temp).unwrap();
}

#[test]
fn same_full_checkpoints() {
    for enc in [Encoding::Flip, Encoding::Outcome] {
        compare::<7, 1>(19, enc, 8000, 3, serde_json::Value::Null);
        compare::<38, 1>(42, enc, 3000, 7, serde_json::Value::Null);
        compare::<71, 2>(43, enc, 1500, 8, serde_json::Value::Null);
        compare::<136, 3>(42, enc, 700, 11, serde_json::Value::Null);
    }
}
#[test]
fn holes_keep_birth_order() {
    let mut pop = Store::<1>::new(6);
    for id in 1..=69 {
        let mut r = Rule::cover(0, None, 6, 1, &Configuration::mpx());
        r.id = id;
        pop.insert(r);
    }
    pop.remove(3);
    pop.remove(1);
    let mut r = pop.rules[0];
    r.id = 70;
    pop.insert(r);
    let mut hits = vec![];
    pop.matches(Bits::EMPTY, &mut hits);
    let ids: Vec<_> = (1..=70).filter(|i| ![2, 4].contains(i)).collect();
    assert_eq!(
        hits.iter().map(|&i| pop.rules[i].id).collect::<Vec<_>>(),
        ids
    );
    assert_eq!(pop.ordered().iter().map(|r| r.id).collect::<Vec<_>>(), ids);
}
#[test]
fn mark_keeps_both_values_and_validation() {
    let mut cl = Classifier::<71>::covering(0, 7, &Configuration::mpx());
    cl.effect.set(70, Symbol::Token(b'0'));
    for i in [0, 63, 64, 69] {
        cl.mark.attributes[i].extend([Symbol::Token(b'0'), Symbol::Token(b'1')]);
    }
    cl.mark.attributes[70].insert(Symbol::Token(b'2'));
    assert_eq!(Rule::<2>::pack(&cl, b'2').expand::<71>(b'2').mark, cl.mark);
}
#[test]
#[should_panic(expected = "non-binary MPX input")]
fn reject_maze_symbols() {
    let mut cl = Classifier::<7>::covering(0, 1, &Configuration::mpx());
    cl.condition.set(2, Symbol::Token(b'F'));
    Rule::<1>::pack(&cl, b'0');
}

#[test]
fn addressed_contradiction_and_validation() {
    use super::measure::{census, exact};
    let mut r = Rule::<1>::cover(0, Some(b'1'), 6, 1, &Configuration::mpx());
    r.id = 1;
    r.cond.mask.set(0);
    r.cond.ones.set(0);
    r.cond.mask.set(4);
    r.cond.ones.set(4);
    assert_eq!(exact(&r, 2), 0.25);
    r.cond.mask.set(5);
    assert_eq!(exact(&r, 2), 0.5);
    r.cond.ones.set(5);
    r.effect = None;
    assert_eq!(exact(&r, 2), 1.);
    let mut p = Store::new(6);
    p.insert(r);
    let row = census(&p, 100002, 2, 6, 3, true);
    for (key, x) in [
        ("specificity", 3.),
        ("address", 1.),
        ("E", 1.),
        ("validation", 1.),
        ("idle", 1.),
        ("over_u", 0.),
    ] {
        assert_eq!(row[key], x)
    }
    assert!(row["stats"][0]["r"].is_null());
}

#[test]
fn proper_subset_tiers_and_no_double_count() {
    use super::measure::removable;
    let mut r = Rule::<1>::cover(0, Some(b'1'), 6, 1, &Configuration::mpx());
    r.cond.mask.set(0);
    r.cond.mask.set(2);
    let mut s = r;
    s.cond.forget(2);
    s.exp = 21;
    s.q = 0.91;
    let counts = |r, s| {
        removable(&[&r, &s, &s], 2, 6)
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x["n"].as_u64().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(counts(r, s), [1, 1, 1, 1]);
    assert_eq!(counts(s, s), [0; 4]);
    s.q = 0.9;
    assert_eq!(counts(r, s), [1, 1, 1, 0]);
    s.mark[0].set(1);
    assert_eq!(counts(r, s), [1, 1, 0, 0]);
    s.exp = 20;
    assert_eq!(counts(r, s), [1, 0, 0, 0]);
    let mut other = r;
    other.cond.forget(6);
    other.cond.mask.set(1);
    assert_eq!(counts(other, s), [0; 4]);
    other = r;
    other.action = 1;
    assert_eq!(counts(other, s), [0; 4]);
    other = r;
    other.effect = Some(b'0');
    assert_eq!(counts(other, s), [0; 4]);
    other = r;
    other.cond.ones.set(0);
    assert_eq!(counts(other, s), [0; 4]);
    s.cond.forget(0);
    s.cond.mask.set(3);
    assert_eq!(counts(r, s), [0; 4]);
}

#[test]
fn independent_evaluation_matches_transition_walk() {
    use super::measure::{Sample, SEED};
    use acs2_core::{
        learning::action_selection::{ActionSelector, BestAction},
        representation::population::Population,
        support::knowledge::anticipation_fraction,
    };
    use acs2_envs::multiplexer::{sampled_transitions, transition_is_correct};
    for enc in [Encoding::Flip, Encoding::Outcome] {
        let mut p = Store::<1>::new(6);
        for id in 1..=7 {
            let mut r = Rule::cover(
                id as usize % 2,
                if id < 5 {
                    Some(b'1')
                } else if enc == Encoding::Flip {
                    None
                } else {
                    Some(b'0')
                },
                6,
                1,
                &Configuration::mpx(),
            );
            r.id = id;
            r.q = if id == 1 { 0.9 } else { 0.95 };
            r.r = 1.;
            r.cond.mask.set(id as usize % 6);
            p.insert(r);
        }
        let plain = Population::<7>::from_classifiers(
            p.ordered()
                .iter()
                .map(|r| r.expand(if enc == Encoding::Flip { b'0' } else { b'2' }))
                .collect(),
        );
        let transitions = || sampled_transitions::<7>(503, SEED, enc);
        let knowledge = anticipation_fraction(&plain, 0.9, transitions());
        let mut rng = ChaChaRandomSource::from_seed(SEED);
        let greedy = BestAction {
            number_of_possible_actions: 2,
        };
        let correct = transitions()
            .iter()
            .step_by(2)
            .filter(|tr| {
                let matched = plain.form_match_set(&tr.p0);
                greedy.select(&plain, &matched, &mut rng) == usize::from(!transition_is_correct(tr))
            })
            .count();
        let mut sample = Sample::new::<7>(enc, 503);
        assert!(knowledge > 0. && knowledge < 1.);
        assert_eq!(sample.evaluate(&p, false), (knowledge, None));
        for _ in 0..2 {
            assert_eq!(
                sample.evaluate(&p, true),
                (knowledge, Some(correct as f64 / 503.))
            )
        }
    }
}
#[test]
fn death_clock_and_pearson_variance() {
    let mut ev = Events::new(2, None, false);
    let mut r = Rule::<1>::cover(0, None, 6, 1, &Configuration::mpx());
    r.id = 1;
    r.exp = 2;
    ev.died(r, QUALITY);
    let mut s = r.copy(5);
    s.exp = 2;
    s.id = 2;
    s.q = 0.8;
    s.effect = Some(b'1');
    ev.died(s, DELETED);
    assert_eq!(ev.applications, [2, 1]);
    r.cond.mask.set(0);
    r.cond.mask.set(1);
    r.cond.mask.set(2);
    s.cond = r.cond;
    let mut pop = Store::new(6);
    pop.insert(r);
    pop.insert(s);
    let row = super::measure::census(&pop, 6, 2, 6, 4, false);
    assert!((row["stats"][0]["r"].as_f64().unwrap() - 1.).abs() < 1e-12);
}

#[test]
fn shared_index_key_does_not_imply_literal_coverage() {
    use super::measure::removable;
    let mut s = Rule::<1>::cover(0, Some(b'1'), 6, 1, &Configuration::mpx());
    s.cond.mask.set(0);
    let mut r = s;
    r.cond.forget(6);
    r.cond.mask.set(1);
    r.cond.mask.set(2);
    let filler = Rule::<1>::cover(1, Some(b'1'), 6, 1, &Configuration::mpx());
    let result = removable(&[&s, &r, &filler, &filler], 2, 6);
    assert_eq!(result[0]["n"], 0);
}

#[test]
fn indexed_counts_equal_pairwise_literal_test() {
    use super::measure::removable;
    let mut rng = ChaChaRandomSource::from_seed(72);
    let mut rules = vec![];
    for _ in 0..350 {
        let mut r = Rule::<1>::cover(
            rng.gen_range(2),
            Some(b'0' + rng.gen_range(2) as u8),
            6,
            1,
            &Configuration::mpx(),
        );
        if rng.gen_bool(0.5) {
            r.cond.forget(6)
        }
        for i in 0..6 {
            if rng.gen_bool(0.65) {
                r.cond.mask.set(i);
                if rng.gen_bool(0.5) {
                    r.cond.ones.set(i)
                }
            }
        }
        r.exp = rng.gen_range(46) as u32;
        r.q = if rng.gen_bool(0.5) { 0.91 } else { 0.9 };
        if rng.gen_bool(0.4) {
            r.mark[0].set(1)
        }
        rules.push(r);
    }
    let plain: Vec<Classifier<7>> = rules.iter().map(|r| r.expand(b'2')).collect();
    let result = removable(&rules.iter().collect::<Vec<_>>(), 2, 6);
    for tier in 0..4 {
        let n = plain
            .iter()
            .filter(|r| {
                plain.iter().any(|s| {
                    s.effect == r.effect
                        && s.action == r.action
                        && s.condition != r.condition
                        && (0..7).all(|i| {
                            s.condition.get(i).is_wildcard()
                                || s.condition.get(i) == r.condition.get(i)
                        })
                        && (tier < 1 || s.exp > 20)
                        && (tier < 2 || !s.is_marked())
                        && (tier < 3 || s.q > 0.9)
                })
            })
            .count();
        assert!(n > 0 && n < plain.len());
        assert_eq!(result[tier]["n"], n);
    }
}

#[test]
fn reject_tampered_seal_on_an_otherwise_parseable_state() {
    let path = std::env::temp_dir().join(format!("tamper-{}.ckpt", std::process::id()));
    let rng = || ChaChaRandomSource::from_seed(14);
    let mut engine = Engine::<1>::new(
        Configuration {
            do_ga: true,
            ..Configuration::mpx()
        },
        6,
        rng(),
        Events::new(2, None, false),
    );
    let state = RunState::<7> {
        identity: "test".into(),
        eval_interval: 1,
        trials_used: 0,
        time: 0,
        trials_since_eval: 0,
        peak_macro_population: 0,
        peak_rss_bytes: 0,
        wall_seconds: 0.,
        final_knowledge: 0.,
        knowledge_trials: None,
        verdict: None,
        env_rng: rng().capture_state().unwrap(),
        agent: Agent::<7, _>::new(engine.c.clone(), rng()).capture(),
    };
    checkpoint::save(&path, &state, &engine, b'0');
    checkpoint::load::<7, 1>(&path, &mut engine, b'0');
    let mut bytes = std::fs::read(&path).unwrap();
    let i = bytes.len() - 2;
    bytes[i] = if bytes[i] == b'0' { b'1' } else { b'0' };
    std::fs::write(&path, bytes).unwrap();
    let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        checkpoint::load::<7, 1>(&path, &mut engine, b'0')
    }));
    std::fs::remove_file(path).unwrap();
    assert!(failed.is_err());
}

#[test]
fn tuning_grid_matches_original_agent() {
    use serde_json::json;
    for enc in [Encoding::Flip, Encoding::Outcome] {
        let changes = [
            json!({"theta_ga":50}),
            json!({"theta_ga":200}),
            json!({"theta_as":10}),
            json!({"theta_as":40}),
            json!({"beta":0.025}),
            json!({"beta":0.1}),
            json!({"epsilon":1.0}),
        ];
        for u in 6..=9 {
            compare::<38, 1>(59, enc, 350, u, json!({}));
        }
        for u in 7..=10 {
            compare::<71, 2>(59, enc, 350, u, json!({}));
        }
        for params in changes {
            compare::<38, 1>(59, enc, 350, 7, params.clone());
            compare::<71, 2>(59, enc, 350, 8, params);
        }
    }
    for u in 10..=13 {
        compare::<136, 3>(59, Encoding::Outcome, 320, u, json!({}));
        if u > 10 {
            compare::<136, 3>(59, Encoding::Flip, 320, u, json!({"epsilon":1.}));
        }
    }
}

#[test]
fn wide_addresses_and_refresh_streaks() {
    for a in [9, 10] {
        let k = a + (1 << a);
        let mut r = Rule::<17>::cover(1, Some(b'1'), k, 1, &Configuration::mpx());
        for i in 0..a {
            r.cond.mask.set(i);
            r.cond.ones.set(i)
        }
        r.cond.mask.set(k - 1);
        assert_eq!(super::measure::exact(&r, a), 0.);
        r.cond.ones.set(k - 1);
        assert_eq!(super::measure::exact(&r, a), 1.);
        assert_eq!(r.cond.address(a), (1 << (2 * a)) - 1);
    }
    let mut rank = super::study::Ranking::default();
    for (i, v) in [5., 6., 0., 5., 8., 9., 0.].into_iter().enumerate() {
        rank.record(&[v, 8., 3., 1.], 2, 100 * (i as u64 + 1), 100);
    }
    assert_eq!(rank.first, Some(400));
}

#[test]
fn checkpoint_rejects_missing_intervention_state_in_both_directions() {
    for options in [
        serde_json::json!({"quota":true}),
        serde_json::json!({"places":["choice"]}),
    ] {
        let path = std::env::temp_dir().join(format!("archive-{}.ckpt", std::process::id()));
        let rng = || ChaChaRandomSource::from_seed(23);
        let fresh = || {
            Engine::<1>::new(
                super::configuration(&options, 3),
                6,
                rng(),
                Events::new(2, None, false),
            )
        };
        let mut engine = fresh();
        let mut env = Multiplexer::<7>::with_encoding(Box::new(rng()), Encoding::Flip);
        for t in 1..=31 {
            engine.trial(&mut env, t);
        }
        assert!(engine.pop.len() > 0);
        let state = RunState::<7> {
            identity: "test".into(),
            eval_interval: 1,
            trials_used: 31,
            time: 31,
            trials_since_eval: 0,
            peak_macro_population: 0,
            peak_rss_bytes: 0,
            wall_seconds: 0.,
            final_knowledge: 0.,
            knowledge_trials: None,
            verdict: None,
            env_rng: env.rng().capture_state().unwrap(),
            agent: Agent::<7, _>::new(engine.c.clone(), rng()).capture(),
        };
        checkpoint::save(&path, &state, &engine, b'0');
        let mut plain = fresh();
        let restored = checkpoint::load::<7, 1>(&path, &mut plain, b'0');
        assert_eq!(restored.trials_used, 31);
        assert_eq!(plain.pop.len(), engine.pop.len());
        let mut changed = fresh();
        changed.attributes =
            super::weights::Weights::new(6, 23, super::weights::Options::parse(&options));
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            checkpoint::load::<7, 1>(&path, &mut changed, b'0')
        }));
        std::fs::remove_file(&path).unwrap();
        assert!(refused.is_err());
        assert_eq!(changed.pop.len(), 0);
        engine.attributes =
            super::weights::Weights::new(6, 23, super::weights::Options::parse(&options));
        checkpoint::save(&path, &state, &engine, b'0');
        for _ in 0..2 {
            let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                checkpoint::load::<7, 1>(&path, &mut engine, b'0')
            }));
            assert!(failed.is_err());
            engine.attributes = Default::default();
        }
        std::fs::remove_file(path).unwrap();
    }
}
