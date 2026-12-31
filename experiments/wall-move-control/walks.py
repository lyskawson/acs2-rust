import csv
import json
import sys
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = Path.home() / "tu_runs" / HERE.name
sys.path.insert(0, str(HERE.parent / "value-sharing-diagnostics"))
from frozen import probabilities
from grid_protocol import atomic_json
from inputs import (
    ARMS,
    AT,
    CONFIG,
    FC,
    FO,
    GROUPS,
    OG,
    POLICIES,
    SEEDS,
    SHORT,
    SL,
    VALUES,
    comparable,
    parent,
    require,
    short_run,
    source,
)
from inputs import ROOT as DIAGNOSTICS
from pairs import twins
from protocols import geometries, universe

DIAGNOSTIC_SHA = "1c6bd2fddde767924141f8724804dab35f456ebd8c57a2039796fc02727b9c34"
RULES = (OG, FO, FC)
MODES = ("original", "random_open", "rules_open", "both_open")
VARIANTS = [(v, m) for v in RULES for m in MODES] + [(AT, "original"), (AT, "both_open"), (FC, "known_moves")]
LEGACY = ("optimal_best", "most_common_best", "no_positive", "goal_rule")
RATIOS = {
    "random_all": ("random", "all"),
    "false_rules": ("false", "rules"),
    "false_all": ("false", "all"),
    "random_wall_all": ("random_wall", "all"),
    "zero_all": ("zero", "all"),
    "blocked_rules": ("blocked", "open_rules"),
    "blocked_all": ("blocked", "open_all"),
}


@lru_cache(None)
def diagnostic_index():
    return parent.load_plan(DIAGNOSTICS / "delivery/sha256.json", DIAGNOSTIC_SHA)["members"]


def diagnostic(name):
    path = DIAGNOSTICS / name
    require(parent.digest(path) == diagnostic_index()[name], f"diagnostics digest {name}")
    return path


def full_run(t, a, s):
    run = parent.assignment(t, a, s)
    if (t, a, s) == ("mazema", "moves_by_shared", 43):
        run["check_table"] = True
    return dict(run, decision_targets=run["targets"])


def old_steps(spec):
    return (30000, 100000, spec["targets"][-1])


def choose(rows, successors, current, v):
    index = VALUES.index(v)
    scores = [r["scores"][index] for r in rows]
    top = max((x for x in scores if x is not None), default=None)
    random = top is None
    blocked = not random and not any(x is not None and j != current for x, j in zip(scores, successors))
    orig = probabilities(rows, successors, current, v)
    changing = probabilities(rows, successors, current, v, "no_wall")
    policies = {"original": orig, "both_open": changing}
    if v in RULES:
        policies["random_open"] = changing if random else orig
        policies["rules_open"] = orig if random else changing
    if v == FC:
        policies["known_moves"] = probabilities(rows, successors, current, v, "known_moves")
    wall = sum(p for a, p in orig.items() if successors[a] == current)
    return (
        policies,
        {
            "all": 1,
            "rules": int(not random),
            "random": int(random),
            "false": wall if not random else 0,
            "random_wall": wall if random else 0,
            "zero": int(top == 0),
        },
        {"open_all": 1, "open_rules": int(not random), "blocked": int(blocked)},
    )


def walk(edges, goal, starts, cap, horizon=100):
    require(0 < cap <= horizon and goal not in starts, "walk limits")
    mass = {i: 1.0 for i in starts}
    visits = [0.0] * len(edges)
    arrived = at_limit = 0.0
    for step in range(1, horizon + 1):
        next_mass = defaultdict(float)
        for i, weight in mass.items():
            if step <= cap:
                visits[i] += weight
            for j, p in edges[i]:
                if j == goal:
                    arrived += weight * p
                else:
                    next_mass[j] += weight * p
        mass = next_mass
        if step == cap:
            at_limit = arrived
        if not mass:
            if step < cap:
                at_limit = arrived
            break
    return at_limit, arrived, visits


def shares(counts):
    return {name: counts[n] / counts[d] if counts[d] else None for name, (n, d) in RATIOS.items()}


def add_counts(counters, events, visits, reachable):
    for i, event in events.items():
        for k, x in event.items():
            counters["episodes"][k] += visits[i] * x
            if reachable[i]:
                counters["pairs"][k] += x


class MoveView:
    def __init__(self, geo):
        self.twins = twins(geo)
        self.graph = geo["successors"]
        self.n = len(geo["walkable_cells"])
        self.totals = defaultdict(Counter)
        self.by_cell = defaultdict(Counter)

    def add(self, rows, i, goal, best):
        twin = tuple(goal) in self.twins
        for index, v in enumerate(VALUES):
            p = probabilities(rows, self.graph[i], i, v)
            scores = [r["scores"][index] for r in rows]
            stat = self.totals[v]
            self.by_cell[v, i].update(p)
            if best:
                q = sum(p.get(a, 0.0) for a in best)
                stat["optimal"] += q
                stat[str(twin)] += q
                stat["n" + str(twin)] += 1
            stat["no_positive"] += not any(x is not None and x > 0 for x in scores)
            if (index < 3 or index == 5) and any(x is not None for x in scores):
                col = min(3, index)
                stat["goal_rule"] += sum(w * (rows[a]["goal_winner_share"][col] or 0.0) for a, w in p.items())
            elif v == FC:
                stat["goal_rule"] += any(x is not None for x in scores)

    def finish(self):
        n = self.n * (self.n - 1)
        result = {}
        for v, stat in self.totals.items():
            eligible = stat["nTrue"] + stat["nFalse"]
            result[v] = {
                "optimal_best": stat["optimal"] / eligible,
                "most_common_best": mean(
                    max(self.by_cell[v, i].values()) / (self.n - 1) for i in range(self.n)
                ),
                "no_positive": stat["no_positive"] / n,
                "goal_rule": stat["goal_rule"] / n if v not in (SL, AT) else None,
                "by_class": {b: [stat["n" + b], stat[b]] for b in ("True", "False")},
            }
        return result


def block(stream, refs, step, start, goal):
    result = []
    for a in range(8):
        line = next(stream)
        for ref in refs:
            require(line == next(ref), "decision identity")
        r = json.loads(line)
        require((r["step"], r["start"], r["goal"], r["action"]) == (step, start, goal, a), "index")
        result.append(r)
    return result


def checkpoint(task, step, stream, refs, legacy=False, replay=False):
    geo = geometries()[task]
    cells = geo["walkable_cells"]
    test = universe(task, "test")
    cap = CONFIG[task]["cap"]
    levels = defaultdict(Counter)
    counts = {v: {view: Counter() for view in ("episodes", "pairs")} for v in RULES}
    view = MoveView(geo) if legacy else None
    variants = [(v, m) for v, m in VARIANTS if not replay or m not in MODES[1:3]]
    n = 0
    for j, g in enumerate(cells):
        kernels = {k: [None] * len(cells) for k in variants}
        events = defaultdict(dict)
        reachable = [row[j] is not None for row in geo["distances"]]
        starts = []
        for i, s in enumerate(cells):
            if i == j:
                continue
            if (tuple(s), tuple(g)) in test:
                starts.append(i)
            rows = block(stream, refs, step, s, g)
            successors = geo["successors"][i]
            if view:
                d = geo["distances"][i][j]
                best = [a for a, k in enumerate(successors) if d and geo["distances"][k][j] == d - 1]
                view.add(rows, i, g, best)
            for v in POLICIES:
                policies, original, opened = choose(rows, successors, i, v)
                if v in RULES:
                    events[v, "original"][i] = original
                    events[v, "rules_open"][i] = opened
                for m, p in policies.items():
                    if (v, m) in kernels:
                        kernels[v, m][i] = [(successors[a], w) for a, w in p.items()]
        n += len(starts)
        for (v, m), edges in kernels.items():
            early, late, visits = walk(edges, j, starts, cap, cap if replay else 100)
            levels[v + "/" + m]["L"] += early
            levels[v + "/" + m]["100"] += late
            if not replay and (v, m) in events:
                add_counts(counts[v], events[v, m], visits, reachable)
    require(n == len(test) > 0, "test coverage")
    values = {k: {h: x / n for h, x in scores.items()} for k, scores in levels.items()}
    if replay:
        return {k: x["L"] for k, x in values.items()}
    return {"step": step, "levels": values, "counts": counts, "moves": view.finish() if view else {}}


def replay_seed(seed):
    results = {}
    for arm in ARMS:
        for t in GROUPS["no_aliasing"]:
            spec = short_run(t, arm, seed)
            k = parent.key(spec)
            with diagnostic(f"runs/{k}/decisions.jsonl").open("rb") as stream:
                results[k] = [checkpoint(t, s, stream, [], replay=True) for s in SHORT]
                require(not stream.read(1), "short coverage")
    atomic_json(ROOT / "replay" / f"{seed}.json", results)


def compare_levels(data, archive):
    seen = set()
    for r in archive:
        a, s, v = r["arm"], int(r["step"]), r["valuation"]
        m = "both_open" if r["variant"] == "no_wall" else r["variant"]
        x = mean(
            data[seed][parent.key(short_run(t, a, seed))][SHORT.index(s)][v + "/" + m]
            for seed in SEEDS
            for t in GROUPS["no_aliasing"]
        )
        delta = x - float(r["exact"])
        require(abs(delta) <= 1e-12, f"table A {a} {s} {v} {m} {delta}")
        seen.add((a, s, v, m))
        yield {
            "arm": a,
            "step": s,
            "valuation": v,
            "variant": m,
            "exact": x,
            "archived": float(r["exact"]),
            "delta": delta,
        }
    require(
        seen == {(a, s, v, m) for a in ARMS for s in SHORT for v, m in VARIANTS if m not in MODES[1:3]},
        "table A coverage",
    )


def replay_gate():
    data = {s: parent.read(ROOT / "replay" / f"{s}.json") for s in SEEDS}
    with diagnostic("tables/A.csv").open() as f:
        atomic_json(ROOT / "reproduction.json", list(compare_levels(data, csv.DictReader(f))))


def verify_rows(rows, old, spec, commit):
    for series in (rows, old):
        require([r["nominal_step"] for r in series] == spec["targets"], "measurement coverage")
    for x, y in zip(rows, old):
        require(
            x["assignment"] == spec and x["commit"] == commit and x["source_state"] == "clean",
            "measurement provenance",
        )
        parent.equal(y["assignment"], parent.omit(spec, {"decision_targets"}))
        parent.equal(comparable(x), comparable(y), parent.key(spec))


def reduce_run(folder, spec, commit):
    rows = parent.read_rows(folder / "measurements.jsonl")
    verify_rows(rows, parent.read_rows(source(spec, "measurements")), spec, commit)
    result = []
    with ExitStack() as stack:
        stream = stack.enter_context((folder / "decisions.jsonl").open("rb"))
        old = stack.enter_context(source(spec, "decisions").open("rb"))
        short = None
        if spec["group"] == "no_aliasing":
            path = diagnostic(f"runs/{parent.key(spec)}/decisions.jsonl")
            short = stack.enter_context(path.open("rb"))
        for r in rows:
            step = r["nominal_step"]
            legacy = step in old_steps(spec)
            refs = [old] if legacy and spec["seed"] <= 46 else []
            if short and step in SHORT:
                refs.append(short)
            record = checkpoint(spec["task"], step, stream, refs, legacy)
            record["sampled"] = {
                v: {"L": r["values"][v]["L"]["success"], "100": r["values"][v]["extended"]["success"]}
                for v in POLICIES
            }
            result.append(record)
        require(all(not f.read(1) for f in (stream, old, short) if f), "extra decisions")
    return result
