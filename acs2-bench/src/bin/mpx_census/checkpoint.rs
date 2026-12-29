use super::{engine::Engine, storage::Rule};
use acs2_core::checkpoint::codec::{self, RunState};
use acs2_core::support::rng::RandomSource;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufRead, BufWriter, Write};
use std::path::Path;

const CHUNK: usize = 256;

pub fn load<const N: usize, const W: usize>(
    path: &Path,
    eng: &mut Engine<W>,
    initial: u8,
) -> RunState<N> {
    let opt = eng.attributes.options;
    assert!(
        !opt.weighted() && !opt.quota,
        "cannot restore missing attribute or quota state"
    );
    let mut file = std::io::BufReader::new(File::open(path).unwrap());
    let mut digest = Sha256::new();
    let mut read = |s: &mut String| {
        let old = s.len();
        assert_ne!(file.read_line(s).unwrap(), 0);
        digest.update(&s.as_bytes()[old..]);
    };
    let mut head = String::new();
    for _ in 0..5 {
        read(&mut head)
    }
    assert!(
        !head.starts_with("MPX population archive"),
        "population archive cannot be resumed"
    );
    let mut pop = String::new();
    read(&mut pop);
    let count: usize = pop
        .strip_prefix("population ")
        .unwrap()
        .strip_suffix('\n')
        .unwrap()
        .parse()
        .unwrap();
    let mut state = None;
    for start in (0..count.max(1)).step_by(CHUNK) {
        let size = CHUNK.min(count - start);
        let mut part = format!("{head}population {size}\n");
        for _ in 0..size {
            read(&mut part)
        }
        part.push_str("replay -\nend\n");
        let sum = Sha256::digest(part.as_bytes());
        part.push_str(&format!("sha256 {sum:x}\n"));
        let mut header = codec::parse::<N>(&part);
        for cl in header.agent.population.drain(..) {
            let mut r = Rule::pack(&cl, initial);
            eng.log.next_id += 1;
            r.id = eng.log.next_id;
            r.first = r.q > eng.c.theta_r;
            eng.log.reliable += i64::from(r.first);
            eng.pop.insert(r);
        }
        state = Some(header);
    }
    let mut tail = String::new();
    read(&mut tail);
    read(&mut tail);
    assert_eq!(tail, "replay -\nend\n");
    let mut sum = String::new();
    file.read_line(&mut sum).unwrap();
    assert_eq!(sum, format!("sha256 {:x}\n", digest.finalize()));
    assert!(file.fill_buf().unwrap().is_empty());
    let state = state.unwrap();
    assert!(eng.rng.restore_state(&state.agent.rng));
    eng.log.start = state.trials_used;
    state
}

pub fn save<const N: usize, const W: usize>(
    path: &Path,
    header: &RunState<N>,
    eng: &Engine<W>,
    initial: u8,
) {
    assert!(header.agent.population.is_empty());
    let tmp = path.with_extension("partial");
    let mut file = BufWriter::new(File::create_new(&tmp).unwrap());
    let opt = eng.attributes.options;
    if opt.weighted() || opt.quota {
        writeln!(file, "MPX population archive only, no learning state").unwrap();
    }
    let mut digest = Sha256::new();
    let mut emit = |s: &str| {
        file.write_all(s.as_bytes()).unwrap();
        digest.update(s.as_bytes());
    };
    let mut chunk = header.clone();
    chunk.agent.rng = eng.rng.capture_state().unwrap();
    let text = codec::render(&chunk);
    emit(text.split_once("population ").unwrap().0);
    emit(&format!("population {}\n", eng.pop.len()));
    for group in eng.pop.ordered().chunks(CHUNK) {
        chunk.agent.population = group.iter().map(|r| r.expand(initial)).collect();
        let data = codec::render(&chunk);
        let rows = data
            .splitn(7, '\n')
            .nth(6)
            .unwrap()
            .split_once("replay -\n")
            .unwrap()
            .0;
        emit(rows);
    }
    emit("replay -\nend\n");
    writeln!(file, "sha256 {:x}", digest.finalize()).unwrap();
    file.flush().unwrap();
    file.get_ref().sync_all().unwrap();
    std::fs::rename(tmp, path).unwrap();
}
