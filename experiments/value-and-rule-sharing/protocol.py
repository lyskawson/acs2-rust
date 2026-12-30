import json
import math
import struct
import sys
from functools import lru_cache
from itertools import zip_longest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PARENT = HERE.parent / "shared-population-valuations"
ROOT = Path.home() / "tu_runs" / HERE.name
ARCHIVE = ROOT.parent / PARENT.name
sys.path.insert(0, str(PARENT))
from protocols import ARMS, CONFIG, NAMES, SEEDS, VALUES as OLD, assignment, digest, goals, key, read, require
from grid_protocol import load_plan

VALUES = (*OLD, "observation", "full_condition", "full_observation")
NEW = VALUES[5:]
MODELS = ("main", "full_condition", "full_observation")
SOURCES = (
    "81a7580931094bcb9b0aaefda25aa67a5f8b54a5a0053ba00198a73627a132b1",
    "a5ba26695ec55dfe79779f3546ccf73c416d3ef7166da41e87ac4525c96c63de",
)
OLD_PLAN = "a6fae8498ad837b1aedf3372a95da6b048de23db9a744acd331ace6be143a8b3"
IGNORED_ARCHIVE = {"commit", "source_state", "host", "cpu_model"}
IGNORED_TOP = {"assignment", "commit", "source_state", "cache_cpu"}
IGNORED_VALUE = {"update_cpu", "evaluation_cpu"}


def assignments():
    return [assignment(task, arm, seed) for task in CONFIG for arm in ARMS for seed in SEEDS]


def controls():
    return [assignment("mazema", "moves_by_shared", 42, goal) for goal in goals("mazema")]


@lru_cache(None)
def source_index(stage):
    folder = ARCHIVE / "stage2" if stage else ARCHIVE
    index = load_plan(folder / "delivery/sha256.json", SOURCES[stage])
    return folder, index["members"]


def accepted(run, name):
    folder, members = source_index(int(run["seed"] != 42))
    member = f"runs/{key(run)}/{name}"
    path = folder / member
    expected = members[member]
    require(digest(path) == expected, f"accepted source digest {member}")
    return path, expected


def equal(a, b, path="row"):
    require(type(a) is type(b), f"type at {path}")
    if isinstance(a, dict):
        require(a.keys() == b.keys(), f"columns at {path}: {sorted(a.keys() ^ b.keys())}")
        for k, x in a.items():
            equal(x, b[k], f"{path}.{k}")
    elif isinstance(a, list):
        require(len(a) == len(b), f"length at {path}")
        for i, (x, y) in enumerate(zip(a, b)):
            equal(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        require(struct.pack(">d", a) == struct.pack(">d", b), f"binary64 at {path}")
    else:
        require(a == b, f"value at {path}")


def omit(data, excluded):
    return {k: v for k, v in data.items() if k not in excluded}


def projection(row):
    row = omit(row, IGNORED_TOP | {"models", "verification"})
    row["values"] = {name: omit(row["values"][name], IGNORED_VALUE) for name in OLD}
    if row["archive"] is not None:
        row["archive"] = {
            k: v for k, v in row["archive"].items()
            if k not in IGNORED_ARCHIVE and not k.startswith("wall_seconds_")
            and "cpu_seconds" not in k and "cpu_time" not in k
        }
    return row


def decision_projection(row):
    scores = row["scores"]
    new_ties = row["added_ties"]
    shares = row["goal_winner_share"]
    require(len(scores) == 8 and len(new_ties) == 3 and len(shares) == 4, "decision shape")
    ties = row["ties"]
    for score, count in zip(scores[5:], new_ties):
        require(type(count) is int and count >= 0 and ((score is None) == (count == 0)), "new ties")
        require(score is None or math.isfinite(score), "new decision score")
    for share, count in zip(shares, [*ties, new_ties[0]]):
        if count:
            require(type(share) is float and 0 <= share <= 1
                    and abs(share * count - round(share * count)) <= 1e-12, "goal ties")
        else:
            require(share is None, "absent goal ties")
    projected = omit(row, {"added_ties", "goal_winner_share"})
    projected["scores"] = scores[:5]
    return projected


def read_rows(path):
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def expected_stream(index, label):
    return 1000 + 2 * index + int(label == "extended")


def validate_row(new, old, spec, commit):
    require(new["assignment"] == spec and new["source_state"] == old["source_state"] == "clean"
            and new["commit"] == commit, "build or assignment identity")
    require(old["assignment"] == omit(spec, {"check_table"}), "archive assignment identity")
    require(new.keys() == old.keys() | {"models", "verification"}
            and set(new["values"]) == set(VALUES), "measurement schema")
    equal(projection(new), projection(old), str(new["nominal_step"]))
    models = new["models"]
    require(set(models) == set(MODELS) | {"transitions"} and models["transitions"] > 0, "model panel")
    require(models["main"]["rules"] == new["rules"], "main rule count")
    for m in MODELS:
        metrics = models[m]
        require(metrics.keys() == {"rules", "reliable", "knowledge"}
                and 0 <= metrics["reliable"] <= metrics["rules"]
                and 0 <= metrics["knowledge"] <= 1, "model measures")
    if old["archive"] is not None:
        equal(models["main"]["knowledge"], new["archive"]["knowledge"], "main knowledge")
        require(models["transitions"] == new["archive"]["knowledge_transition_goal_pairs"], "knowledge universe")
    check = {
        "fixed_goal": spec["goal"] is not None,
        "table_steps": new["actual_steps"] if spec.get("check_table") else None,
    }
    equal(new["verification"], check, "exact checks")
    if check["fixed_goal"]:
        equal(models["full_condition"], models["full_observation"], "one-goal models")
    for index, name in enumerate(NEW, 5):
        data = new["values"][name]
        require(data.keys() == new["values"]["shared"].keys(), "new valuation schema")
        require(data["entries"] > 0 and data["logical_bytes"] > 0
                and all(math.isfinite(data[x]) and data[x] >= 0 for x in IGNORED_VALUE), "valuation resources")
        blocks = [(label, data[label], old["values"]["shared"][label]) for label in ("L", "extended")]
        extra = data["other_blocks"]
        old_extra = old["values"]["shared"]["other_blocks"]
        require(extra.keys() == old_extra.keys(), "extra blocks")
        blocks.extend(("L", extra[k], v) for k, v in old_extra.items())
        for label, block, ref in blocks:
            require(block["cap"] == ref["cap"] and block["stream"] == expected_stream(index, label)
                    and block.keys() == ref.keys(), "new evaluation stream")
            require(len(block["starts"]) == len(ref["starts"]), "new start count")
            total = 0.
            for x, y in zip(block["starts"], ref["starts"]):
                equal({k: x[k] for k in ("start", "goal", "weight")},
                      {k: y[k] for k in ("start", "goal", "weight")}, "new start")
                require(x.keys() == y.keys() and x["path"] is None
                        and isinstance(x["success"], bool) and 0 <= x["first_action"] < 8
                        and 1 <= x["steps"] <= block["cap"]
                        and (x["success"] or x["steps"] == block["cap"]), "new start outcome")
                if x["success"]:
                    total += x["weight"]
            equal(total, block["success"], "new weighted success")


def verify(folder, spec, commit):
    path, source_sha = accepted(spec, "measurements.jsonl")
    current = read_rows(folder / path.name)
    original = read_rows(path)
    require([x["nominal_step"] for x in current] == spec["targets"]
            == [x["nominal_step"] for x in original], "checkpoint coverage")
    for x, y in zip(current, original):
        validate_row(x, y, spec, commit)
    path, decision_sha = accepted(spec, "decisions.jsonl")
    count = 0
    with path.open("rb") as archived, (folder / path.name).open("rb") as produced:
        for x, y in zip_longest(produced, archived):
            require(x is not None and y is not None, "decision coverage")
            equal(decision_projection(json.loads(x)), json.loads(y), f"decision {count}")
            count += 1
    return dict(checkpoints=len(current), decisions=count, archive_rows=source_sha,
                archive_decisions=decision_sha, fixed_goal=spec["goal"] is not None,
                table_steps=current[-1]["verification"]["table_steps"])
