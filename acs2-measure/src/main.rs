use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::Command;

use acs2_core::ports::goal::Goal;
use acs2_core::support::rng::ChaChaRandomSource;
use acs2_envs::goal::bit_flipping::BitFlipping;
use acs2_envs::goal::hand_eye::position_goal;
use acs2_envs::goal::maze::{Coordinates, NeighbourPerception};
use acs2_envs::goal::taxi::Taxi;
use acs2_envs::maze::topology::MazeTopology;
use acs2_envs::roles::ResearchTask;
use acs2_measure::goal_protocol::{
    registered_configuration, MazeGoalDistributions, TaskProtocol, MAZE_PROTOCOL_ID,
};
use acs2_measure::pair_protocol::{MazePairDistributions, MAZE_PAIR_PROTOCOL_ID};
use acs2_measure::runner::{run_protocol_with_replay_plan, run_protocol_with_share_policy, ShareRun};
use acs2_agents::acs2tuher::{Measure as TuMeasure, ReachFilter, SharePolicy, TuCopyUpdate};
use acs2_agents::episodic_replay::ReplayPlan;
use acs2_measure::runner::{run_with_replay_plan, AgentKind, RunMetadata, RunSettings, ReplayRunSettings};
use acs2_measure::task::{
    bit_goal, parse_cells, taxi_goal, BitTask, HandEyeTask, MazeTask, Task, TaxiTask,
};

mod output;

use output::output_path;

struct Options {
    task: String,
    cap: u32,
    pool: String,
    encoding: String,
    agents: Vec<AgentKind>,
    seeds: Vec<u64>,
    targets: Vec<u64>,
    out: PathBuf,
    record_starts: bool,
    protocol: Option<String>,
    evaluation_blocks: Option<String>,
    second_test_cap: Option<u32>,
    replay_plan: ReplayPlan,
    tu_share_run: Option<SharePolicy>,
    write_distances: bool,
    tu_total_grid: bool,
}

fn read_share_schedule(path: PathBuf, task: &str, targets: &[u64], greedy: bool) -> SharePolicy {
    let file = File::open(path).expect("open TU schedule");
    let schedule: serde_json::Value = serde_json::from_reader(file).expect("read TU schedule");
    let study = if greedy { "trajectory-utility-greedy-share" } else { "trajectory-utility-adaptive-share" };
    assert_eq!(schedule["study"], study);
    let maze = schedule["mazes"].get(task).expect("maze in TU schedule");
    let checkpoints: Vec<u64> = serde_json::from_value(maze["checkpoints"].clone())
        .expect("TU schedule checkpoints");
    assert_eq!(checkpoints, targets, "TU schedule must cover the registered checkpoints");
    let shares = serde_json::from_value(maze["lambda"].clone()).expect("scheduled shares");
    if greedy { SharePolicy::GreedyScheduled(shares) } else { SharePolicy::Scheduled(shares) }
}

impl Options {
    fn parse() -> Self {
        let mut task = None;
        let mut cap = None;
        let mut pool = "full".to_owned();
        let mut encoding = "coordinates".to_owned();
        let mut agent_names = "acs2,acs2er".to_string();
        let mut alpha = None;
        let mut seeds = vec![42, 43, 44, 45, 46];
        let mut targets = None;
        let mut out = None;
        let mut record_starts = false;
        let mut protocol = None;
        let mut evaluation_blocks = None;
        let mut relabel_proportion: Option<f64> = None;
        let mut vcp_temperature: Option<u32> = None;
        let mut replay_schedule = None;
        let mut replay_order = None;
        let mut tu_candidates = None;
        let mut tu_refresh = None;
        let mut tu_share = None;
        let mut tu_share_schedule = None;
        let mut tu_constant_share = None;
        let mut write_distances = true;
        let mut no_tu_total_grid = false;
        let mut tu_goal_reach_counters = false;
        let mut tu_copy_update = None;
        let mut tu_alp_diagnostics = false;
        let mut dose_fallback_probability = None;
        let mut second_test_cap = None;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            if flag == "--per-start" {
                record_starts = true;
                continue;
            }
            if flag == "--no-tu-total-grid" {
                no_tu_total_grid = true;
                continue;
            }
            if flag == "--no-tu-write-distances" {
                write_distances = false;
                continue;
            }
            if flag == "--tu-alp-diagnostics" {
                tu_alp_diagnostics = true;
                continue;
            }
            if flag == "--tu-goal-reach-counters" {
                tu_goal_reach_counters = true;
                continue;
            }
            let value = args
                .next()
                .unwrap_or_else(|| panic!("{flag} needs a value"));
            match flag.as_str() {
                "--task" => task = Some(value),
                "--cap" => cap = Some(value.parse().expect("positive cap")),
                "--pool" => pool = value,
                "--encoding" => encoding = value,
                "--agents" => agent_names = value,
                "--alpha" => {
                    assert!(alpha.is_none(), "duplicate --alpha");
                    alpha = Some(value.parse().expect("table learning rate"));
                }
                "--seeds" => {
                    seeds = value
                        .split(',')
                        .map(|part| part.parse().expect("seed"))
                        .collect()
                }
                "--targets" => {
                    targets = Some(
                        value
                            .split(',')
                            .map(|part| part.parse().expect("step point"))
                            .collect(),
                    )
                }
                "--out" => out = Some(PathBuf::from(value)),
                "--protocol" => protocol = Some(value),
                "--evaluation-blocks" => evaluation_blocks = Some(value),
                "--relabel-proportion" => {
                    relabel_proportion = Some(value.parse().expect("relabel proportion"))
                }
                "--replay-schedule" => replay_schedule = Some(value),
                "--replay-order" => replay_order = Some(value),
                "--tu-copy-update" => tu_copy_update = Some(match value.as_str() {
                    "full" => TuCopyUpdate::Full,
                    "values_only" => TuCopyUpdate::ValuesOnly,
                    "episode_goal_alp" => TuCopyUpdate::EpisodeGoalAlp,
                    _ => panic!("TU copy update must be full, values_only or episode_goal_alp"),
                }),
                "--tu-share" => tu_share = Some(value.parse().expect("TU share among copies")),
                "--tu-share-schedule" => tu_share_schedule = Some(PathBuf::from(value)),
                "--tu-constant-share" => tu_constant_share = Some(value.parse().expect("constant TU share")),
                "--tu-dose-fallback" => dose_fallback_probability =
                    Some(value.parse().expect("TU dose fallback probability")),
                "--second-test-cap" => second_test_cap = Some(value.parse().expect("test cap")),
                "--tu-candidates" => tu_candidates = Some(value.parse().expect("TU candidate count")),
                "--tu-refresh" => tu_refresh = Some(match value.as_str() {
                    "none" => None,
                    _ => Some(value.parse().expect("TU refresh steps or none")),
                }),
                "--vcp-temperature" => vcp_temperature = Some(value.parse().expect("integer VCP temperature")),
                _ => panic!("unknown option {flag}"),
            }
        }
        let mut agents: Vec<_> = agent_names.split(',').map(|name|
            AgentKind::with_rate(name, 2.0 / 3.0, alpha).unwrap_or_else(|message| panic!("{message}"))
        ).collect();
        let task = task.expect("--task is required");
        let cap = cap.expect("--cap is required");
        assert!(cap > 0);
        let targets = targets.unwrap_or_else(|| {
            if task.starts_with("handeye") {
                vec![10_000, 20_000, 50_000, 100_000]
            } else {
                vec![10_000, 20_000, 50_000, 100_000, 200_000]
            }
        });
        assert!(
            !targets.is_empty()
                && targets[0] > 0
                && targets.windows(2).all(|pair| pair[0] < pair[1])
        );
        assert!(!seeds.is_empty() && !agents.is_empty());
        if let Some(proportion) = relabel_proportion {
            assert!(proportion.is_finite() && (0.0..=1.0).contains(&proportion));
            assert!(
                agents.iter().all(|agent| matches!(
                    agent,
                    AgentKind::Acs2Her { .. } | AgentKind::Acs2HerShortened { .. } | AgentKind::Acs2HerValues { .. } | AgentKind::Acs2HerValuesShortened { .. }
                )),
                "proportion override is unavailable for this agent"
            );
            for agent in &mut agents {
                *agent = match agent {
                    AgentKind::Acs2Her { .. } => AgentKind::Acs2Her { proportion },
                    AgentKind::Acs2HerShortened { .. } => AgentKind::Acs2HerShortened { proportion },
                    AgentKind::Acs2HerValues { .. } => AgentKind::Acs2HerValues { proportion },
                    AgentKind::Acs2HerValuesShortened { .. } => {
                        AgentKind::Acs2HerValuesShortened { proportion }
                    }
                    _ => unreachable!(),
                };
            }
        }
        if let Some(temperature) = vcp_temperature {
            use acs2_agents::acs2vcp::Preset;
            assert!((1..=acs2_agents::acs2vcp::priority::MAX_TEMPERATURE).contains(&temperature));
            assert!(agents.iter().all(|agent| matches!(agent,
                AgentKind::Acs2Vcp(Preset::PrioritizedTwo { .. } | Preset::PrioritizedFour { .. }))),
                "temperature is accepted only by prioritized VCP presets");
            for agent in &mut agents {
                *agent = match agent {
                    AgentKind::Acs2Vcp(Preset::PrioritizedTwo { .. }) => AgentKind::Acs2Vcp(Preset::PrioritizedTwo { temperature }),
                    AgentKind::Acs2Vcp(Preset::PrioritizedFour { .. }) => AgentKind::Acs2Vcp(Preset::PrioritizedFour { temperature }),
                    _ => unreachable!(),
                };
            }
        }
        if replay_schedule.is_some() || replay_order.is_some() {
            assert!(agents.iter().all(|agent| matches!(agent,
                AgentKind::Acs2ErEpisodic | AgentKind::Acs2HerShortened { .. })),
                "--replay-schedule and --replay-order are supported only for acs2her_shortened and acs2er_episodic");
        }
        let replay_plan = acs2_measure::replay_plan::parse(
            replay_schedule.as_deref().unwrap_or("constant"),
            replay_order.as_deref().unwrap_or("independent"));
        let variable_share = agents.iter().any(|agent| matches!(agent,
            AgentKind::Acs2TuHerAdaptive | AgentKind::Acs2TuHerScheduled
                | AgentKind::Acs2TuHerGreedyAdaptive | AgentKind::Acs2TuHerGreedyScheduled));
        let tu_share_run = if variable_share || tu_constant_share.is_some() {
            assert_eq!(agents.len(), 1, "share-policy runs require one agent");
            assert!(matches!(protocol.as_deref(), Some(MAZE_PAIR_PROTOCOL_ID | acs2_measure::research_pairs::ID)),
                "share-policy runs require a registered maze pair protocol");
            assert!(tu_candidates.is_none() && tu_refresh.is_none() && tu_share.is_none()
                && !tu_goal_reach_counters && dose_fallback_probability.is_none(),
                "share-policy runs use registered TU parameters");
            match (agents[0], tu_share_schedule, tu_constant_share) {
                (AgentKind::Acs2TuHerAdaptive, None, None) => Some(SharePolicy::Adaptive),
                (AgentKind::Acs2TuHerScheduled, Some(path), None) => Some(read_share_schedule(path, &task, &targets, false)),
                (AgentKind::Acs2TuHerGreedyAdaptive, None, constant) => Some(SharePolicy::Greedy { constant }),
                (AgentKind::Acs2TuHerGreedyScheduled, Some(path), None) => Some(read_share_schedule(path, &task, &targets, true)),
                (AgentKind::Acs2TuHer(config), None, Some(lambda))
                    if config == acs2_agents::acs2tuher::UtilityConfiguration::pilot(acs2_agents::acs2tuher::Measure::RandomGoal)
                    => Some(SharePolicy::Constant(lambda)),
                _ => panic!("the scheduled arm requires its schedule and the constant control requires Random goal"),
            }
        } else {
            assert!(tu_share_schedule.is_none() && write_distances,
                "TU schedule and write-distance options require a share-policy run");
            None
        };
        let plays_probes = tu_share_run.as_ref().is_some_and(SharePolicy::plays_probes);
        assert!(!no_tu_total_grid || plays_probes, "--no-tu-total-grid requires a greedy probe");
        let tu_total_grid = plays_probes && !no_tu_total_grid;
        if tu_goal_reach_counters {
            assert!(agents.iter().all(|agent| matches!(agent, AgentKind::Acs2TuHer(_))),
                "TU goal reach counters require TU presets");
        }
        let matched = agents.iter().any(|agent| matches!(agent, AgentKind::Acs2TuHer(parameters)
            if parameters.dose_fallback_probability.is_some()));
        assert_eq!(matched, dose_fallback_probability.is_some(),
            "--tu-dose-fallback is required for the matched arm and available only with that arm");
        if tu_candidates.is_some() || tu_refresh.is_some() || tu_share.is_some() || tu_goal_reach_counters || matched {
            assert!(agents.iter().any(|agent| matches!(agent, AgentKind::Acs2TuHer(_))),
                "TU parameters require a TU preset");
            for agent in &mut agents {
                if let AgentKind::Acs2TuHer(parameters) = agent {
                    parameters.tu_share = tu_share.unwrap_or(parameters.tu_share);
                    parameters.candidates = tu_candidates.unwrap_or(parameters.candidates);
                    parameters.refresh_steps = tu_refresh.unwrap_or(parameters.refresh_steps);
                    parameters.goal_reach_counters |= tu_goal_reach_counters;
                    if parameters.dose_fallback_probability.is_some() {
                        parameters.dose_fallback_probability = dose_fallback_probability;
                    }
                    parameters.validate();
                }
            }
        }
        if tu_copy_update.is_some() || tu_alp_diagnostics {
            assert!(tu_share_run.is_none(), "TU ALP ablation requires a fixed TU share");
            for agent in &mut agents {
                let AgentKind::Acs2TuHer(parameters) = agent else {
                    panic!("TU copy-update options require the Random goal agent");
                };
                assert!(parameters.measure == TuMeasure::RandomGoal
                    && parameters.reach_filter == ReachFilter::None
                    && parameters.dose_fallback_probability.is_none(),
                    "TU copy-update options require unfiltered Random goal");
                if let Some(update) = tu_copy_update {
                    assert!(parameters.copy_update == TuCopyUpdate::Full || parameters.copy_update == update,
                        "the named arm disagrees with --tu-copy-update");
                    parameters.copy_update = update;
                }
                parameters.alp_diagnostics = tu_alp_diagnostics;
                parameters.validate();
            }
        }
        if let Some(blocks) = &evaluation_blocks {
            assert!(
                protocol.is_some(),
                "evaluation blocks require a registered protocol"
            );
            assert_eq!(
                blocks, "validation",
                "restricted evaluation is validation only"
            );
        }
        if let Some(test_cap) = second_test_cap {
            assert!(
                test_cap >= cap && evaluation_blocks.is_none() &&
                    matches!(protocol.as_deref(), Some(MAZE_PAIR_PROTOCOL_ID | acs2_measure::research_pairs::ID)),
                "the second test cap requires a registered maze pair test block and a cap at least as large as the registered cap"
            );
        }
        Self {
            task,
            cap,
            pool,
            encoding,
            agents,
            seeds,
            targets,
            out: out.expect("--out is required"),
            record_starts,
            protocol,
            evaluation_blocks,
            second_test_cap,
            replay_plan,
            tu_share_run,
            write_distances,
            tu_total_grid,
        }
    }
}

fn execute<T, const S: usize, const G: usize, const M: usize>(
    task: &T,
    options: &Options,
    writer: &mut BufWriter<File>,
    metadata: &RunMetadata<'_>,
) where
    T: Task<S, G, M>,
{
    for &seed in &options.seeds {
        for &kind in &options.agents {
            run_with_replay_plan(
                task,
                kind,
                seed,
                &options.targets,
                metadata,
                ReplayRunSettings {
                    measurement: RunSettings { evaluate_points: true, capture_final_state: false },
                    replay: options.replay_plan,
                },
                &mut |row| {
                    writeln!(writer, "{}", row).expect("write result");
                    writer.flush().expect("flush result");
                },
            );
        }
    }
}

fn maze<const G: usize, const M: usize, E: acs2_envs::goal::maze::MazeGoalEncoding<G>>(
    geometry: &'static acs2_envs::maze::geometries::MazeGeometry,
    options: &Options,
    writer: &mut BufWriter<File>,
    metadata: &RunMetadata<'_>,
    encoding: &'static str,
) {
    if let Some(protocol) = &options.protocol {
        assert_eq!(options.pool, "full", "registered protocol owns its pools");
        assert_eq!(
            encoding, "coordinates",
            "registered protocol uses coordinate goals"
        );
        if protocol == acs2_measure::research_pairs::ID {
            let distributions = acs2_measure::research_pairs::registered::<E, G>(
                &options.task, geometry, options.cap, encoding);
            let second = options.second_test_cap.map(|cap| distributions.test.with_cap(cap));
            let mut protocol = acs2_measure::research_pairs::protocol(&distributions);
            protocol.second_test = second.as_ref();
            execute_protocol::<_, 8, G, M>(&protocol, options, writer, metadata);
            return;
        }
        if protocol == MAZE_PAIR_PROTOCOL_ID {
            let distributions = MazePairDistributions::<E, G>::registered(
                &options.task,
                geometry,
                options.cap,
                encoding,
            );
            let second = options.second_test_cap.map(|cap| distributions.test.with_cap(cap));
            let mut protocol = distributions.protocol();
            protocol.second_test = second.as_ref();
            execute_protocol::<_, 8, G, M>(&protocol, options, writer, metadata);
            return;
        }
        assert_eq!(protocol, MAZE_PROTOCOL_ID);
        let distributions = MazeGoalDistributions::<E, G>::registered(
            &options.task,
            geometry,
            options.cap,
            encoding,
        );
        execute_protocol::<_, 8, G, M>(&distributions.protocol(), options, writer, metadata);
        return;
    }
    let topology = MazeTopology::multi_goal(geometry).expect("valid geometry");
    let pool = if options.pool == "full" {
        topology.walkable_cells().to_vec()
    } else {
        parse_cells(&options.pool)
    };
    let task = MazeTask::<E, G>::new(options.task.clone(), geometry, pool, options.cap, encoding);
    execute::<_, 8, G, M>(&task, options, writer, metadata);
}

fn execute_protocol<T, const S: usize, const G: usize, const M: usize>(
    protocol: &TaskProtocol<'_, T>,
    options: &Options,
    writer: &mut BufWriter<File>,
    metadata: &RunMetadata<'_>,
) where
    T: Task<S, G, M>,
{
    let selected_protocol;
    let protocol = if options.evaluation_blocks.is_some() {
        selected_protocol = TaskProtocol {
            training: protocol.training,
            evaluations: protocol
                .evaluations
                .iter()
                .filter(|block| block.name == "validation")
                .map(|block| acs2_measure::goal_protocol::EvaluationBlock {
                    name: block.name,
                    task: block.task,
                })
                .collect(),
            registration: protocol.registration.clone(),
            second_test: None,
        };
        assert_eq!(selected_protocol.evaluations.len(), 1);
        &selected_protocol
    } else {
        protocol
    };
    for &seed in &options.seeds {
        if let Some(policy) = &options.tu_share_run {
            run_protocol_with_share_policy::<_, _, S, G, M>(
                protocol, seed, &options.targets, metadata,
                RunSettings { evaluate_points: true, capture_final_state: false },
                ShareRun {
                    policy: policy.clone(),
                    write_distances: options.write_distances,
                    total_grid: options.tu_total_grid,
                },
                &mut |row| {
                    writeln!(writer, "{row}").expect("write result");
                    writer.flush().expect("flush result");
                },
            );
            continue;
        }
        for &kind in &options.agents {
            run_protocol_with_replay_plan::<_, _, S, G, M>(
                protocol,
                kind,
                seed,
                &options.targets,
                metadata,
                ReplayRunSettings {
                    measurement: RunSettings { evaluate_points: true, capture_final_state: false },
                    replay: options.replay_plan,
                },
                &mut |row| {
                    writeln!(writer, "{row}").expect("write result");
                    writer.flush().expect("flush result");
                },
            );
        }
    }
}

fn handeye<const SIDE: usize, const S: usize, const M: usize>(
    options: &Options,
    writer: &mut BufWriter<File>,
    metadata: &RunMetadata<'_>,
) {
    assert_eq!(options.encoding, "coordinates");
    let pool: Vec<Goal<2>> = if options.pool == "full" {
        (0..SIDE * SIDE)
            .map(|i| position_goal((i % SIDE, i / SIDE)))
            .collect()
    } else {
        parse_cells(&options.pool)
            .into_iter()
            .map(|(row, col)| position_goal((col, row)))
            .collect()
    };
    assert!(!pool.is_empty());
    let task = HandEyeTask::<SIDE, S>::new(options.task.clone(), options.cap, pool);
    execute::<_, S, 2, M>(&task, options, writer, metadata);
}

fn bit<const N: usize, const M: usize>(
    options: &Options,
    writer: &mut BufWriter<File>,
    metadata: &RunMetadata<'_>,
) {
    assert!(options.encoding == "coordinates" || options.encoding == "bits");
    let template =
        BitFlipping::<N>::with_step_cap(options.cap, Box::new(ChaChaRandomSource::from_seed(0)));
    let pool = if options.pool == "full" {
        template.goal_pool().collect()
    } else {
        options.pool.split(',').map(bit_goal::<N>).collect()
    };
    let task = BitTask::<N>::new(options.cap, pool);
    execute::<_, N, N, M>(&task, options, writer, metadata);
}

fn command_text(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let value = String::from_utf8(output.stdout).ok()?;
    let value = value.trim();
    (!value.is_empty()).then(|| value.to_owned())
}

fn system_profiler_cpu(contents: &str) -> Option<String> {
    contents.lines().find_map(|line| {
        line.trim()
            .strip_prefix("Chip:")
            .or_else(|| line.trim().strip_prefix("Processor Name:"))
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    })
}

fn hardware() -> (String, String) {
    let host = command_text("hostname", &[]).unwrap_or_else(|| "unknown".to_owned());
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|contents| {
            contents.lines().find_map(|line| {
                line.strip_prefix("model name")
                    .and_then(|value| value.split_once(':'))
                    .map(|(_, name)| name.trim().to_owned())
            })
        })
        .or_else(|| command_text("sysctl", &["-n", "machdep.cpu.brand_string"]))
        .or_else(|| {
            command_text("system_profiler", &["SPHardwareDataType"])
                .and_then(|contents| system_profiler_cpu(&contents))
        })
        .unwrap_or_else(|| format!("unavailable ({})", std::env::consts::ARCH));
    (host, cpu)
}

fn main() {
    let options = Options::parse();
    if let Some(protocol) = &options.protocol {
        assert!(matches!(
            protocol.as_str(),
            MAZE_PROTOCOL_ID | MAZE_PAIR_PROTOCOL_ID | acs2_measure::research_pairs::ID
        ));
        assert_eq!(options.pool, "full", "registered protocol owns its pools");
        assert_eq!(
            options.encoding, "coordinates",
            "registered protocol uses coordinate goals"
        );
        assert!(
            matches!(
                ResearchTask::named(&options.task),
                Some(ResearchTask::GoalMaze(_))
            ),
            "goal partition protocol is for mazes"
        );
        let configuration = if protocol == acs2_measure::research_pairs::ID {
            acs2_measure::research_pairs::configuration(&options.task)
        } else if protocol == MAZE_PAIR_PROTOCOL_ID {
            acs2_measure::pair_protocol::registered_configuration(&options.task)
        } else {
            registered_configuration(&options.task)
        };
        assert_eq!(
            configuration["cap"], options.cap,
            "use the registered episode cap"
        );
    }
    let path = output_path(&options.out);
    let file = File::create(&path).expect("create results");
    let mut writer = BufWriter::new(file);
    let (host, cpu_model) = hardware();
    let metadata = RunMetadata {
        commit: env!("ACS2_BUILD_COMMIT"),
        source_state: env!("ACS2_BUILD_SOURCE_STATE"),
        host: &host,
        cpu_model: &cpu_model,
        record_starts: options.record_starts,
    };
    match ResearchTask::named(&options.task).expect("registered task") {
        ResearchTask::GoalMaze(geometry) => match options.encoding.as_str() {
            "coordinates" => maze::<2, 10, Coordinates>(
                geometry,
                &options,
                &mut writer,
                &metadata,
                "coordinates",
            ),
            "perception" => maze::<8, 16, NeighbourPerception>(
                geometry,
                &options,
                &mut writer,
                &metadata,
                "perception",
            ),
            _ => panic!("unknown maze encoding"),
        },
        ResearchTask::HandEye(3) => handeye::<3, 10, 12>(&options, &mut writer, &metadata),
        ResearchTask::HandEye(4) => handeye::<4, 17, 19>(&options, &mut writer, &metadata),
        ResearchTask::HandEye(5) => handeye::<5, 26, 28>(&options, &mut writer, &metadata),
        ResearchTask::HandEye(_) => unreachable!(),
        ResearchTask::Taxi => {
            assert!(options.encoding == "coordinates" || options.encoding == "stand");
            let template = Taxi::new(options.cap, Box::new(ChaChaRandomSource::from_seed(0)));
            let pool = if options.pool == "full" {
                template.goal_pool().to_vec()
            } else {
                options
                    .pool
                    .split(',')
                    .map(|part| taxi_goal(part.parse().expect("stand index")))
                    .collect()
            };
            let task = TaxiTask::new(options.cap, pool);
            execute::<_, 3, 1, 4>(&task, &options, &mut writer, &metadata);
        }
        ResearchTask::BitFlipping(n) => match n {
            1 => bit::<1, 2>(&options, &mut writer, &metadata),
            2 => bit::<2, 4>(&options, &mut writer, &metadata),
            3 => bit::<3, 6>(&options, &mut writer, &metadata),
            4 => bit::<4, 8>(&options, &mut writer, &metadata),
            5 => bit::<5, 10>(&options, &mut writer, &metadata),
            6 => bit::<6, 12>(&options, &mut writer, &metadata),
            7 => bit::<7, 14>(&options, &mut writer, &metadata),
            8 => bit::<8, 16>(&options, &mut writer, &metadata),
            9 => bit::<9, 18>(&options, &mut writer, &metadata),
            10 => bit::<10, 20>(&options, &mut writer, &metadata),
            11 => bit::<11, 22>(&options, &mut writer, &metadata),
            12 => bit::<12, 24>(&options, &mut writer, &metadata),
            13 => bit::<13, 26>(&options, &mut writer, &metadata),
            14 => bit::<14, 28>(&options, &mut writer, &metadata),
            15 => bit::<15, 30>(&options, &mut writer, &metadata),
            16 => bit::<16, 32>(&options, &mut writer, &metadata),
            _ => unreachable!(),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::system_profiler_cpu;

    #[test]
    fn system_profiler_names_apple_and_intel_processors() {
        assert_eq!(
            system_profiler_cpu("Hardware:\n    Chip: Apple M1\n"),
            Some("Apple M1".to_owned())
        );
        assert_eq!(
            system_profiler_cpu("Hardware:\n    Processor Name: Intel Core i7\n"),
            Some("Intel Core i7".to_owned())
        );
        assert_eq!(system_profiler_cpu("Hardware:\n"), None);
    }
}
