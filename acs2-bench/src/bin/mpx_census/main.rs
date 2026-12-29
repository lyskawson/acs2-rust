mod checkpoint;
mod engine;
mod events;
mod measure;
mod quota;
mod storage;
mod study;
#[cfg(test)]
mod tests;
mod weights;

use acs2_core::{
    checkpoint::{codec::RunState, AgentState},
    support::{
        config::Configuration,
        rng::{ChaChaRandomSource, RandomSource},
    },
};
use acs2_envs::multiplexer::{control_bits_for, parse_encoding, Encoding, Multiplexer};
use engine::Engine;
use events::Events;
use measure::{census, Sample, SAMPLE, SEED};
use serde_json::{json, Value};
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

fn configuration(opts: &Value, u: u32) -> Configuration {
    Configuration {
        u_max: u,
        do_ga: true,
        epsilon: opts["epsilon"].as_f64().unwrap_or(0.8),
        theta_as: opts["theta_as"].as_u64().unwrap_or(20) as u32,
        theta_ga: opts["theta_ga"].as_u64().unwrap_or(100) as u32,
        beta: opts["beta"].as_f64().unwrap_or(0.05),
        ..Configuration::mpx()
    }
}

fn rss() -> u64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    assert_eq!(unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) }, 0);
    usage.ru_maxrss as u64 * if cfg!(target_os = "linux") { 1024 } else { 1 }
}

fn run<const N: usize, const W: usize>(opts: Value) {
    let cpu_start = study::cpu();
    let k = N - 1;
    let a = control_bits_for(N);
    let seed = opts["seed"].as_u64().unwrap();
    let enc = opts["encoding"].as_str().unwrap();
    let encoding = parse_encoding(enc);
    let initial = if encoding == Encoding::Flip {
        b'0'
    } else {
        b'2'
    };
    let u = opts["u"].as_u64().unwrap();
    let grid = opts["grid"].as_u64().unwrap();
    let c = configuration(&opts, u as u32);
    let identity = format!(
        "size={k} seed={seed} {} encoding={enc} eval_sample={SAMPLE}/{SEED} config={}",
        acs2_bench::AgentOptions::default().describe(),
        format!("{c:?}").replace(' ', "")
    );
    let mode = opts["mode"].as_str().unwrap();
    let measuring = mode == "baseline";
    let inspect = mode == "inspect";
    let study = mode == "study";
    let options = weights::Options::parse(&opts);
    assert!(study || !(options.weighted() || options.quota));
    assert!(k <= 264 || study);
    assert!(study || measuring || inspect || mode == "resume");
    let start = Instant::now();
    let mut env =
        Multiplexer::<N>::with_encoding(Box::new(ChaChaRandomSource::from_seed(seed)), encoding);
    let mut engine = Engine::<W>::new(
        c,
        k,
        ChaChaRandomSource::from_seed(seed),
        Events::new(
            a,
            measuring.then_some(Path::new(".")),
            opts["lineage"] == true,
        ),
    );
    engine.attributes = weights::Weights::new(k, seed, options);
    let mut head = if measuring || (study && opts["input"].is_null()) {
        assert!(opts["input"].is_null());
        RunState::<N> {
            identity: identity.clone(),
            eval_interval: grid,
            trials_used: 0,
            time: 0,
            trials_since_eval: 0,
            peak_macro_population: 0,
            peak_rss_bytes: 0,
            wall_seconds: 0.,
            final_knowledge: 0.,
            knowledge_trials: None,
            verdict: None,
            env_rng: env.rng().capture_state().unwrap(),
            agent: AgentState {
                population: vec![],
                rng: engine.rng.capture_state().unwrap(),
                replay: None,
            },
        }
    } else {
        checkpoint::load(
            Path::new(opts["input"].as_str().unwrap()),
            &mut engine,
            initial,
        )
    };
    assert_eq!(identity, head.identity);
    assert_eq!(grid, head.eval_interval);
    assert_eq!(head.time, head.trials_used);
    assert!(env.rng_mut().restore_state(&head.env_rng));
    let mut sample = Sample::new::<N>(encoding, SAMPLE);
    if inspect {
        let mut row = census(&engine.pop, head.time, a, k, u as usize, true);
        let (knowledge, accuracy) = sample.evaluate(&engine.pop, true);
        row["knowledge"] = json!(knowledge);
        row["accuracy"] = json!(accuracy);
        row["rss"] = json!(rss());
        println!("{row}");
        return;
    }
    assert!(head.verdict.as_deref() != Some("SUCCESS") && head.trials_since_eval < grid);
    let begin = head.time;
    let end = opts["max_trials"].as_u64().unwrap_or(u64::MAX);
    assert!(begin < end);
    let snapshots = opts["snapshots"].as_array().cloned().unwrap_or_default();
    let mut output = measuring.then(|| File::create_new("census.jsonl").unwrap());
    let mut peak = (engine.pop.len(), begin);
    let carried = head.wall_seconds;
    let loaded = start.elapsed().as_secs_f64();
    let mut panel = study.then(|| study::Panel::new(&opts, cpu_start));
    let mut mark = Instant::now();
    let mut train = 0.;
    let mut evaluation = 0.;
    for t in (begin + 1)..=end {
        engine.trial(&mut env, t);
        let count = engine.pop.len();
        if count > peak.0 {
            peak = (count, t)
        }
        if t % 500 == 0 {
            head.peak_macro_population = head.peak_macro_population.max(count)
        }
        head.trials_since_eval += 1;
        let mut timed_out = false;
        let mut interval = grid;
        if let Some(p) = &mut panel {
            if options.weighted() && t.is_multiple_of(options.refresh) {
                p.ranking
                    .record(&engine.attributes.z, a, t, options.refresh);
            }
            if t > 5_000_000 {
                interval = p.stride
            }
            timed_out =
                p.deadline.is_finite() && t.is_multiple_of(500) && study::cpu() >= p.deadline;
        }
        let due = head.trials_since_eval == interval;
        let save = measuring && snapshots.iter().any(|v| v == t);
        let dense = measuring && k == 70 && t <= 1_020_000 && t % 30000 == 0;
        if !(due || save || dense || t == end || timed_out) {
            continue;
        }
        if let Some(p) = &mut panel {
            p.pause()
        }
        train += mark.elapsed().as_secs_f64();
        let eval = Instant::now();
        let mut acc = None;
        if due {
            head.trials_since_eval = 0;
            if let Some(p) = &mut panel {
                head.final_knowledge = p.point(&engine.pop, &mut sample, t, a, k);
                timed_out |= p.deadline.is_finite() && study::cpu() >= p.deadline;
            } else {
                (head.final_knowledge, acc) = sample.evaluate(&engine.pop, measuring);
            }
            head.knowledge_trials = Some(t);
        }
        let solved = due && head.final_knowledge == 1.;
        let done = solved || t == end || timed_out;
        evaluation += eval.elapsed().as_secs_f64();
        if let Some(f) = &mut output {
            let mut row = census(&engine.pop, t, a, k, u as usize, save || done);
            assert_eq!(row["reliable"], engine.log.reliable);
            row["knowledge"] = json!(due.then_some(head.final_knowledge));
            row["accuracy"] = json!(acc);
            row["turnover"] = engine.log.interval();
            row["seconds"] = json!(start.elapsed().as_secs_f64());
            row["train"] = json!(train);
            row["eval"] = json!(evaluation);
            row["peak"] = json!(peak);
            row["fifty"] = json!(engine.log.fifty);
            row["rss"] = json!(rss());
            writeln!(f, "{row}").unwrap();
        }
        if save || done {
            head.time = t;
            head.trials_used = t;
            head.env_rng = env.rng().capture_state().unwrap();
            head.wall_seconds = carried + start.elapsed().as_secs_f64();
            head.peak_rss_bytes = head.peak_rss_bytes.max(rss());
            head.verdict = if solved {
                Some("SUCCESS".into())
            } else if done && (measuring || study) {
                Some(
                    if timed_out {
                        "TIME-LIMITED"
                    } else {
                        "TRIALS-LIMITED"
                    }
                    .into(),
                )
            } else {
                None
            };
            let file = format!("{t}.ckpt");
            checkpoint::save(Path::new(&file), &head, &engine, initial);
            if measuring || study {
                assert!(std::process::Command::new("zstd")
                    .args(["--single-thread", "-q", "-3", "--rm", &file])
                    .status()
                    .unwrap()
                    .success());
            }
        }
        if done {
            break;
        }
        if let Some(p) = &mut panel {
            p.resume()
        }
        mark = Instant::now();
    }
    if let Some(p) = panel {
        let wrong = engine
            .pop
            .rules
            .iter()
            .filter(|r| r.id != 0 && r.q > 0.9 && measure::exact(r, a) < 1.)
            .count();
        println!(
            "{}",
            json!({"trials":head.time,"peak":peak,"rules":engine.pop.len(),"success":head.verdict.as_deref()==Some("SUCCESS"),
        "verdict":head.verdict,"train_cpu":p.train,"eval_cpu":p.eval,"rank":p.ranking.first,"rss":rss(),"reliable":engine.log.reliable,"imperfect_reliable":wrong,"begin":begin})
        );
        return;
    }
    engine.log.finish();
    println!(
        "{}",
        json!({"trials":head.time,"peak":peak,"rules":engine.pop.len(),"success":head.verdict.as_deref()==Some("SUCCESS"),"rss":rss(),"train":train,"eval":evaluation,"load":loaded,"total":start.elapsed().as_secs_f64()})
    );
}
fn main() {
    let opts: Value =
        serde_json::from_str(&std::env::args().nth(1).expect("one JSON configuration")).unwrap();
    match opts["k"].as_u64().unwrap() {
        37 => run::<38, 1>(opts),
        70 => run::<71, 2>(opts),
        135 => run::<136, 3>(opts),
        264 => run::<265, 5>(opts),
        521 => run::<522, 9>(opts),
        1034 => run::<1035, 17>(opts),
        _ => panic!("unsupported MPX size"),
    }
}
