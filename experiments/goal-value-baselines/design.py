import csv
import hashlib
import json
import math
import struct
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ABLATION = HERE.parent / "per-goal-reward-ablation"
ROOT = Path.home() / "tu_runs" / HERE.name
ARCHIVE = ROOT.parent / ABLATION.name
EVIDENCE = ARCHIVE / "final-evidence/grid-evidence"
sys.path.insert(0, str(HERE.parent / "grid"))
from grid_protocol import load_plan
from pair_schema import cell, goal_cell

A, R, H = "acs2", "acs2_per_goal_reward", "acs2her_shortened_per_goal_reward"
Q, ALL, SVL = "q_learning", "q_learning_all_goals", "acs_svl"
REFS = (A, R, H)
RATES = (0.05, 0.2, 0.5, 0.9)
TABLES = tuple((agent, alpha) for agent in (Q, ALL) for alpha in RATES)
ARMS = TABLES + tuple((agent, None) for agent in (*REFS, SVL))
SEEDS = tuple(range(42, 62))
PAIR = SEEDS[:5]
CHECKS = ("maze4", "mazema", "cassandra4x4_alcs")
GROUPS = ("no_aliasing", "aliasing")
PLAN = load_plan(ABLATION / "plan.json", "7d9606634a9b114922c84c77d9acea358964ebe5e0e3ff27b590b3713684ac66")
CONFIG = {c["task"]: c for c in PLAN["configurations"]}
NAMES = load_plan(ABLATION / "maze-names.json", PLAN["maze_names_sha256"])
REGISTRATION = "8be3d9fb7b63dc8243066d16b53979504e36a15d4d0c2707d018f4c00b7db57d"
SCORES = "c23be0d0f4818e9d105ee6b3f1dc620b496d979ac13ea173b0a49a6f1c49e486"
INDEX = "ed6ebc2503f17b452a5fdd2bc65234bacefa25b7c1277fbd0ee6c5305471b162"
PAIRS = "46f9b93eecdc17f99d8d53da180be840c2178e72f2f70edeffa1d071849bf463"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path, sha):
    require(digest(path) == sha, f"changed input {path}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def old(task):
    return CONFIG[task]["protocol"] == "maze-pairs-v1"


def archive_commit(task, agent):
    if old(task) and agent == A:
        return "38fcc300eee6210686a297ba3ad93b0a52e25d3d"
    if old(task) and agent == H:
        return "7a7ae7b769a30be235fb248b42482a68a0c201dd"
    return PLAN["measurement_commit"]


@lru_cache(None)
def references():
    data = load_plan(EVIDENCE / "full-index.json", INDEX)
    items = {(e["task"], e["agent"], e["seed"]): e for e in data if e["agent"] in REFS}
    require(set(items) == {(t, a, s) for t in CONFIG for a in REFS for s in SEEDS}, "reference coverage")
    return items


def read_rows(path, sha):
    require(digest(path) == sha, f"changed rows {path}")
    with Path(path).open("rb") as stream:
        return [json.loads(line) for line in stream]


def run(task, agent, alpha, seed):
    c = CONFIG[task]
    require((agent, alpha) in ARMS and seed in SEEDS, "unregistered arm, alpha or seed")
    pairs = seed in PAIR or alpha == 0.05 or agent == SVL
    if old(task) and agent == A:
        pairs = False
    return dict(task=task, group=c["group"], agent=agent, alpha=alpha, seed=seed, pairs=pairs)


def key(r):
    return f"{r['task']}-{r['agent']}-{r['alpha']}-{r['seed']}"


def runs(part):
    require(digest(HERE / "registration.md") == REGISTRATION, "registration changed")
    if part == "identity":
        return [run(t, a, None, 42) for t in CHECKS for a in REFS]
    if part == "list":
        return [run(t, SVL, None, 42) for t in CONFIG]
    require(part in ("scout", "grid"), "unauthorized part")
    return [
        run(t, a, k, s)
        for t in CONFIG
        for a, k in TABLES
        for s in (SEEDS[:1] if part == "scout" else SEEDS[1:])
    ]


def command(binary, r, out):
    c = CONFIG[r["task"]]
    targets = c["targets"][:4] if r["agent"] in REFS else c["targets"]
    cmd = [
        str(binary),
        "--task",
        r["task"],
        "--agents",
        r["agent"],
        "--seeds",
        str(r["seed"]),
        "--protocol",
        c["protocol"],
        "--encoding",
        c["encoding"],
        "--pool",
        c["pool"],
        "--cap",
        str(c["cap"]),
        "--targets",
        ",".join(map(str, targets)),
        "--out",
        str(out),
    ]
    if r["pairs"]:
        cmd.append("--per-start")
    if r["agent"] not in REFS:
        cmd.extend(["--second-test-cap", "100"])
    if r["alpha"] is not None:
        cmd.extend(["--alpha", str(r["alpha"])])
    return cmd


@lru_cache(None)
def universe(task, block):
    return {
        (tuple(s), tuple(e["goal"]))
        for e in CONFIG[task]["registration"]["blocks"][block]["goal_starts"]
        for s in e["starts"]
    }


def validate(rows, r, commit, prefix=False, diagnostics=False):
    task, agent, seed, alpha = (r[k] for k in ("task", "agent", "seed", "alpha"))
    require(r == run(task, agent, alpha, seed), "assignment differs")
    c = CONFIG[task]
    targets = c["targets"][:4] if prefix else c["targets"]
    require([x["nominal_step"] for x in rows] == targets, "checkpoint order differs")
    previous = [0] * 4
    for row in rows:
        meta = (
            row["task"],
            row["agent"],
            row["seed"],
            row["cap"],
            row["commit"],
            row["goal_encoding"],
            row["goal_pool"],
        )
        require(meta == (task, agent, seed, c["cap"], commit, "coordinates", "full"), f"row identity {meta}")
        require(
            row["preset"] == PLAN["preset"]
            and row["schema"] == 5
            and row["goal_protocol"] == dict(id=c["protocol"], configuration=c["registration"]),
            "preset or protocol",
        )
        require(0 <= row["actual_steps"] - row["nominal_step"] < c["cap"], "overshoot")
        blocks = row["evaluation_blocks"]
        require(set(blocks) == set(c["evaluation_blocks"]), "block set")
        for name, block in blocks.items():
            expected = universe(task, name)
            require(
                block["evaluation_pairs"] == len(expected) and 0 <= block["success"] <= 1 + 1e-12,
                "block size or score",
            )
            records = block["starts"]
            if r["pairs"] or diagnostics:
                require(
                    len(records) == len(expected)
                    and {(cell(x["start"]), goal_cell(x["goal"])) for x in records} == expected,
                    "wrong block pairs",
                )
                require(
                    all(
                        0 <= x["first_action"] < 8
                        and math.isfinite(x["estimated_first_action_value"])
                        and 1 <= x["steps"] <= c["cap"]
                        for x in records
                    ),
                    "pair action or estimate",
                )
                require(
                    abs(sum(x["success"] for x in records) / len(records) - block["success"]) < 1e-12,
                    "block outcome",
                )
            else:
                require(records is None, "unexpected records")
        params = row["agent_parameters"]
        require(params.get("alpha") == alpha, "rate differs")
        if agent in REFS:
            require("test_caps" not in row and "alpha" not in params, "reference options")
            continue
        require(
            row["source_state"] == "clean" and row["replay_updates"] == row["replay_samples"] == 0,
            "source or replay",
        )
        caps = row["test_caps"]
        ext = caps["extended"]
        require(
            caps["registered"]["cap"] == c["cap"]
            and caps["registered"]["success"] == blocks["test"]["success"]
            and ext["cap"] == 100
            and ext["mean_shortest_path"] > 0
            and ext["mean_steps"] <= 100 + 1e-8
            and 0 <= ext["success"] <= 1 + 1e-12,
            "extended test",
        )
        require(
            (len(ext["starts"]) == blocks["test"]["evaluation_pairs"])
            if r["pairs"]
            else ext["starts"] is None,
            "cap records",
        )
        v = row["value_store"]
        counters = [v[k] for k in ("updates", "stored", "ever_updated", "logical_bytes")]
        require(
            all(type(n) is int and n > 0 and n >= p for n, p in zip(counters, previous))
            and v["ever_updated"] <= v["stored"],
            "value counters",
        )
        previous = counters
        factor = c["registration"]["walkable_cells"] - 1 if agent == ALL else 1
        require(v["updates"] == row["online_updates"] == factor * row["actual_steps"], "update count")
        if agent == SVL:
            require(
                params
                == dict(
                    replay=False,
                    genetic_algorithm=False,
                    reward_values="entered_perception",
                    prediction="max_quality_lowest_index",
                )
                and row["evaluated_policy"] == "greedy_predicted_state_value"
                and 0 <= row["knowledge"] <= 1
                and row["population_classifiers"] > 0
                and v["stored"] == v["ever_updated"]
                and v["logical_bytes"] == 28 * v["stored"],
                "list fields",
            )
        else:
            require(
                params == dict(alpha=alpha, all_goals=agent == ALL, replay=False, genetic_algorithm=False)
                and row["evaluated_policy"] == "greedy_q"
                and row["knowledge"] is None
                and all(
                    row[k] == 0
                    for k in (
                        "classifier_size_bytes",
                        "population_classifiers",
                        "population_numerosity",
                        "population_logical_bytes",
                        "population_known_bytes_lower_bound",
                        "population_mark_entries",
                        "match_formations_train",
                        "classifier_perception_tests_train",
                    )
                ),
                "table fields",
            )


def identity(current, original, commit, archived_commit, expected_rows=4):
    missing = set()

    def compare(x, y, path):
        if type(x) is not type(y):
            raise ValueError("type differs " + path)
        if isinstance(x, dict):
            for k in sorted(x.keys() | y.keys()):
                name = path + "." + k
                if k not in x or k not in y:
                    missing.add(("archive only " if k not in x else "current only ") + name)
                elif (
                    k not in ("commit", "source_state", "host", "cpu_model")
                    and not k.startswith("wall_seconds_")
                    and "cpu_seconds" not in k
                    and "cpu_time" not in k
                ):
                    compare(x[k], y[k], name)
        elif isinstance(x, list):
            require(len(x) == len(y), "length differs " + path)
            for a, b in zip(x, y):
                compare(a, b, path + "[]")
        elif isinstance(x, float):
            require(struct.pack(">d", x) == struct.pack(">d", y), "binary64 differs " + path)
        else:
            require(x == y, "value differs " + path)

    require(len(current) == len(original) == expected_rows and expected_rows > 0, "identity row count")
    for x, y in zip(current, original):
        require(x["commit"] == commit and y["commit"] == archived_commit, "build provenance")
        compare(x, y, str(x["nominal_step"]))
    return dict(
        rows=expected_rows,
        differences=0,
        commit=commit,
        archive_commit=archived_commit,
        unshared=sorted(missing),
    )
