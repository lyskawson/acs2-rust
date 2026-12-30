use acs2_measure::runner::{value_and_rule_sharing::measure, RunMetadata};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

fn main() {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(args.len(), 3);
    let spec: serde_json::Value = serde_json::from_str(&args[1]).expect("assignment");
    let host = std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("SLURMD_NODENAME"))
        .unwrap_or_default();
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let metadata = RunMetadata {
        commit: env!("ACS2_BUILD_COMMIT"),
        source_state: env!("ACS2_BUILD_SOURCE_STATE"),
        host: &host,
        cpu_model: cpu
            .lines()
            .find(|line| line.starts_with("model name"))
            .unwrap_or_default(),
        record_starts: spec["seed"].as_u64().unwrap() <= 46,
    };
    let open =
        |name: &str| BufWriter::new(File::create_new(Path::new(&args[2]).join(name)).unwrap());
    let mut rows = open("measurements.jsonl");
    let mut decisions = open("decisions.jsonl");
    measure(&spec, &metadata, &mut rows, &mut decisions, true);
    decisions.flush().unwrap();
    rows.flush().unwrap();
}
