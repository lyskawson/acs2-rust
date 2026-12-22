import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ROOT = Path.home() / "tu_runs" / HERE.name
sys.path.insert(0, str(HERE.parent / "goal-value-baselines"))
from design import (
    A,
    R,
    CONFIG,
    NAMES as NAMES,
    SEEDS,
    PAIR,
    archive_commit,
    digest,
    identity,
    old,
    references,
    require,
    run,
    universe,
    validate,
)
from analysis import archived, diagnostic_sources
from decisions import geometries

REGISTRATION = "5a44a6ff611ebb06de05d531b32d4681d090e9bdeba5fe9d75928e127b3b52bd"
SHARED, GOAL = "moves_by_shared", "moves_by_goal"
ARMS = {SHARED: A, GOAL: R}
VALUES = ("shared", "goal", "observation_goal", "state_list", "action_table")
OWN = {SHARED: "shared", GOAL: "goal"}


def read(path):
    return json.loads(path.read_bytes())


def goals(task):
    cells = sorted(map(tuple, geometries()[task]["walkable_cells"]))
    if task == "mazema":
        return cells
    return [cells[i * len(cells) // 4] for i in (1, 2, 3)]


def assignment(task, arm, seed, goal=None):
    c = CONFIG[task]
    require(arm in ARMS and seed in SEEDS, "arm or seed")
    if goal is not None:
        require(arm == SHARED and tuple(goal) in goals(task), "control goal")
    return dict(
        task=task,
        group=c["group"],
        arm=arm,
        seed=seed,
        protocol=c["protocol"],
        cap=c["cap"],
        goal=list(goal) if goal is not None else None,
        targets=[x for x in c["targets"] if goal is None or x <= 300000],
    )


def key(r):
    goal = r["goal"]
    tail = "" if goal is None else "-%d-%d" % tuple(goal)
    return f"{r['task']}-{r['arm']}-{r['seed']}{tail}"


def runs():
    require(digest(HERE / "registration.md") == REGISTRATION, "registration drift")
    pilot = [assignment(t, a, 42) for t in CONFIG for a in ARMS]
    controls = [assignment(t, SHARED, s, g) for t in CONFIG for g in goals(t) for s in SEEDS]
    require((len(pilot), len(controls), len(set(map(key, pilot + controls)))) == (56, 1920, 1976), "scope")
    return pilot, controls


def reachability(geometry, starts, goal):
    cells = list(map(tuple, geometry["walkable_cells"]))
    index = {x: i for i, x in enumerate(cells)}
    reached = {index[x] for x in starts}
    require(reached and index[goal] not in reached, "invalid training starts")
    pending = list(reached)
    while pending:
        for j in geometry["successors"][pending.pop()]:
            if j != index[goal] and j not in reached:
                pending.append(j)
                reached.add(j)
    obs = geometry["perceptions"]
    available = {obs[j] for j in reached}
    return (
        {cells[j] for j in reached},
        {x for i, x in enumerate(cells) if x != goal and obs[i] in available},
    )


@lru_cache(None)
def accessible(task, goal):
    return reachability(geometries()[task], [s for s, g in universe(task, "training") if g == goal], goal)


@lru_cache(None)
def distances(task, goal):
    geo = geometries()[task]
    cells = list(map(tuple, geo["walkable_cells"]))
    j = cells.index(goal)
    return {s: geo["distances"][i][j] for i, s in enumerate(cells) if s != goal}


def exclusions(task, goal, cap):
    reached = accessible(task, goal)[1]
    result = {}
    for start, d in distances(task, goal).items():
        reasons = []
        if start not in reached:
            reasons.append("untrainable")
        if cap != 100 and (d is None or d > cap):
            reasons.append("over_cap")
        if reasons:
            result[start] = "+".join(reasons)
    return result


def compare_archive(rows, r, commit):
    t, a, seed = r["task"], ARMS[r["arm"]], r["seed"]
    ref = references()[t, a, seed]
    expected = archived(t, a, seed)
    paired = seed in PAIR
    for series in (rows, expected):
        for row in series:
            for block in row["evaluation_blocks"].values():
                records = block["starts"]
                require(isinstance(records, list) if paired else records is None, "archive pair coverage")
    validate(rows, run(t, a, None, seed), commit, diagnostics=paired)
    evidence = identity(rows, expected, commit, archive_commit(t, a), len(r["targets"]))
    require(not evidence["unshared"], "unexpected archive columns")
    supplement = None
    if paired and a == A and old(t):
        supplement = diagnostic_sources()[CONFIG[t]["id"], seed]
    return dict(
        evidence,
        source=ref["source"],
        sha256=ref["sha256"],
        supplement=supplement,
        pairs=sum(len(b["starts"]) for row in rows for b in row["evaluation_blocks"].values())
        if paired
        else 0,
    )


def check_identity(evidence, r):
    expected = len(r["targets"]) * sum(
        len(universe(r["task"], b)) for b in CONFIG[r["task"]]["evaluation_blocks"]
    )
    require(
        not evidence["differences"]
        and not evidence["unshared"]
        and evidence["rows"] == len(r["targets"])
        and evidence["pairs"] == (expected if r["seed"] in PAIR else 0),
        "archive identity",
    )


def check_rows(rows, r, commit):
    task, seed, fixed = r["task"], r["seed"], r["goal"]
    require(r == assignment(task, r["arm"], seed, fixed), "assignment")
    require([x["nominal_step"] for x in rows] == r["targets"], "targets")
    expected = universe(task, "test")
    if fixed:
        g = tuple(fixed)
        expected = {(s, g) for s in distances(task, g)}
        training = {s for s, goal in universe(task, "training") if goal == g}
    for x in rows:
        require(
            x["assignment"] == r and x["commit"] == commit and x["source_state"] == "clean", "provenance"
        )
        require(0 <= x["actual_steps"] - x["nominal_step"] < r["cap"], "checkpoint overshoot")
        values = x["values"]
        require(set(values) == set(VALUES), "valuations")
        streams = set()
        for v, data in values.items():
            require(data["entries"] > 0 and data["logical_bytes"] > 0, "store")
            for label, cap in [("L", r["cap"]), ("extended", 100)]:
                block = data[label]
                starts = block["starts"]
                require(block["cap"] == cap and len(starts) == len(expected), "cap or length")
                require(
                    {(tuple(y["start"]), tuple(y["goal"])) for y in starts} == expected, "evaluation pairs"
                )
                require(
                    all(
                        0 <= y["first_action"] < 8
                        and 1 <= y["steps"] <= cap
                        and (y["success"] or y["steps"] == cap)
                        and y["weight"] == 1 / len(starts)
                        for y in starts
                    ),
                    "action, weight or steps",
                )
                score = 0.0
                for y in starts:
                    if y["success"]:
                        score += y["weight"]
                require(score == block["success"], "score")
                streams.add(block["stream"])
        require(len(streams) == (8 if fixed else 10), "evaluation streams")
        if fixed:
            hist = x["control_starts"]
            require(
                len(hist) == len(training)
                and {tuple(s) for s, n in hist} == training
                and sum(n for s, n in hist) == x["episodes"],
                "fixed training starts",
            )
            require(
                x["archive"] is None
                and all(values["shared"][cap] == values["goal"][cap] for cap in ("L", "extended")),
                "fixed-goal equality",
            )
        else:
            require(
                values[OWN[r["arm"]]]["L"]["stream"] == 3
                and values[OWN[r["arm"]]]["L"]["success"]
                == x["archive"]["evaluation_blocks"]["test"]["success"],
                "own evaluation",
            )
    if not fixed:
        return compare_archive([x["archive"] for x in rows], r, commit)
    return None


def check_decisions(path, r):
    if r["goal"] or r["seed"] > 46:
        require(path.stat().st_size == 0, "unexpected decisions")
        return 0
    geo = geometries()[r["task"]]
    cells = geo["walkable_cells"]
    obs = [list(map(int, re.findall(r"Token\((\d+)\)", p))) for p in geo["perceptions"]]
    count = 0
    with path.open("rb") as stream:
        for step in (t for t in r["targets"] if t in (30000, 100000, r["targets"][-1])):
            for j, goal in enumerate(cells):
                for i, cell in enumerate(cells):
                    if goal == cell:
                        continue
                    for a, nxt in enumerate(geo["successors"][i]):
                        x = json.loads(next(stream))
                        require(
                            [x[k] for k in ("step", "start", "goal", "action", "distance", "true")]
                            == [step, cell, goal, a, geo["distances"][nxt][j], obs[nxt]],
                            "decision geometry",
                        )
                        require(
                            len(x["scores"]) == 5
                            and len(x["ties"]) == 3
                            and x["scores"][3] == x["v_predicted"]
                            and (x["predicted"] is None) == (x["q"] is None) == (x["v_predicted"] is None)
                            and all(v is None or math.isfinite(v) for v in x["scores"])
                            and math.isfinite(x["v_true"]),
                            "decision fields",
                        )
                        count += 1
        require(not stream.read(1), "excess decisions")
    return count
