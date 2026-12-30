import csv
from collections import defaultdict, Counter
from math import sqrt
from statistics import mean, median, stdev

from inputs import (
    ARMS,
    AT,
    CONFIG,
    FC,
    FO,
    G,
    GROUPS,
    OG,
    POLICIES,
    ROOT,
    SEEDS,
    SHORT,
    SL,
    VALUES,
    archived,
    parent,
    require,
    short_run,
    source,
)
from grid_protocol import T19
from protocols import geometries
from pairs import (
    CONTROL,
    checkpoint,
    controls,
    eligible,
    goal_mean,
    omitted,
    optimal_moves,
    outcomes,
    random_walk,
    split_stats,
    test,
    twin_rows,
    twins,
)
from frozen import wall_table

GAPS = {"G1": (OG, FC), "G2": (OG, FO), "G3": (FO, FC)}
LABEL = "post hoc, descriptive"


def interval(xs):
    require(len(xs) == 20, "seed count")
    m = mean(xs)
    hw = T19 * stdev(xs) / sqrt(20)
    return dict(mean=m, low=m - hw, high=m + hw)


def group_series(tasks, read):
    return [mean(read(t, s) for t in tasks) for s in SEEDS]


def steps(tasks):
    return [*sorted(set.intersection(*(set(CONFIG[t]["targets"]) for t in tasks))), "final"]


def split_gap(left, right, hidden, accepted):
    require(left.keys() == right.keys() and hidden <= left.keys(), "gap universe")
    parts = [sum(left[p] - right[p] for p in pairs) / len(left) for pairs in (hidden, left.keys() - hidden)]
    require(abs(sum(parts) - accepted) <= 1e-12, "gap reconstruction")
    return parts


def compare_gap(parts, accepted):
    require(abs(sum(parts) - accepted) <= 1e-12, "accepted G1-G3")


def accepted_gaps():
    result = {}
    for table in ("time", "intervals"):
        with archived(f"tables/{table}.csv").open() as stream:
            for r in csv.DictReader(stream):
                if r["view"] != "all" or r["group"] != "no_aliasing" or r["comparison"] not in GAPS:
                    continue
                if table == "intervals" and r["measure"] != "final":
                    continue
                result[r["arm"], r.get("step", "final"), r["comparison"], r.get("task")] = float(
                    r["raw_mean"]
                )
    return result


def short_table(binary, jobs):
    records = defaultdict(list)
    for task in GROUPS["no_aliasing"]:
        for arm in ARMS:
            for seed in SEEDS:
                spec = short_run(task, arm, seed)
                folder = ROOT / "runs" / parent.key(spec)
                r = parent.read(folder / "receipt.json")
                require(r["run"] == spec and r["binary"] == binary and r["job"] in jobs, "run binding")
                for name in ("measurements", "decisions"):
                    require(parent.digest(folder / (name + ".jsonl")) == r[name], "short digest")
                require([x["step"] for x in r["results"]] == SHORT, "result coverage")
                for row in r["results"]:
                    records[arm, row["step"]].append(row)
    return list(wall_table(records))


class Panel:
    def __init__(self, tasks, arm):
        self.tasks = tasks
        self.arm = arm
        self.series = {}
        self.one = {}
        self.many = {}
        self.starts = {}
        self.entries = {}
        self.pair_scores = defaultdict(list)
        self.parts = {}
        self.twin = {metric: defaultdict(Counter) for metric in ("success_L", "optimal_best")}

    def collect(self, t, control_data):
        self.starts[t] = eligible(t)
        alias = CONFIG[t]["group"] == "aliasing"
        twin_goals = twins(geometries()[t])
        require(alias == bool(twin_goals), "perception classes")
        for seed in SEEDS:
            if (t, seed) not in control_data:
                control_data[t, seed] = controls(t, self.starts[t], seed)
            self.one[t, seed] = control_data[t, seed]
            run = parent.assignment(t, self.arm, seed)
            rows = parent.read_rows(source(run, "measurements"))
            require([r["nominal_step"] for r in rows] == run["targets"], "archive order")
            for step, row in zip([*run["targets"], "final"], [*rows, rows[-1]]):
                values = row["values"]
                for v in VALUES:
                    for cap in ("L", "extended"):
                        self.series[t, seed, step, v, cap] = values[v][cap]["success"]
                if not alias:
                    data = {v: outcomes(values, v) for v in POLICIES}
                    for v, x in data.items():
                        require(x.keys() == test(t), "test pairs")
                        for p in omitted(t):
                            self.pair_scores[t, p, step, v].append(x[p])
                    for name, (a, b) in GAPS.items():
                        self.parts[t, seed, step, name] = split_gap(
                            data[a],
                            data[b],
                            omitted(t),
                            values[a]["L"]["success"] - values[b]["L"]["success"],
                        )
            self.entries[t, seed] = {v: values[v]["entries"] for v in VALUES}
            self.many[t, seed] = {v: goal_mean(outcomes(values, v), self.starts[t]) for v in CONTROL}
            if alias:
                self.twin["success_L"][t].update(
                    split_stats({v: outcomes(values, v) for v in (SL, AT)}, twin_goals)
                )
                if seed <= 46:
                    self.twin["optimal_best"][t].update(split_stats(optimal_moves(run), twin_goals))

    def fixed(self):
        for mode in ("last", "equal_steps"):
            for v, one_v in CONTROL.items():
                above = below = 0
                for t in [*self.tasks, None]:
                    tasks = [t] if t else self.tasks
                    one = group_series(tasks, lambda m, s: self.one[m, s][checkpoint(m, mode), one_v])
                    many = group_series(tasks, lambda m, s: self.many[m, s][v])
                    diff = interval([a - b for a, b in zip(one, many)])
                    if t:
                        above += diff["low"] > 0
                        below += diff["high"] < 0
                    yield dict(
                        task=t or "group",
                        control=mode,
                        valuation=v,
                        one_valuation=one_v,
                        one_step=checkpoint(t, mode) if t else None,
                        goals=sum(len(self.starts[m]) for m in tasks),
                        nonempty=sum(bool(x) for m in tasks for x in self.starts[m].values()),
                        pairs=sum(len(x) for m in tasks for x in self.starts[m].values()),
                        one=mean(one),
                        many=mean(many),
                        one_minus_many=diff["mean"],
                        low=diff["low"],
                        high=diff["high"],
                        above=above if not t else None,
                        below=below if not t else None,
                    )

    def curves(self):
        for step in steps(self.tasks):
            for v in VALUES:
                for cap in ("L", "extended"):
                    xs = group_series(self.tasks, lambda t, s: self.series[t, s, step, v, cap])
                    yield dict(
                        step=step,
                        valuation=v,
                        cap="L" if cap == "L" else 100,
                        mazes=len(self.tasks),
                        **interval(xs),
                    )

    def stored(self):
        ratios = []
        for t in self.tasks:
            entries = [self.entries[t, s] for s in SEEDS]
            ratio = mean(x[G] / x[AT] for x in entries)
            ratios.append(ratio)
            yield dict(task=t, **{v: mean(x[v] for x in entries) for v in VALUES}, mean_ratio=ratio)
        yield dict(task="group", median_ratio=median(ratios), min_ratio=min(ratios), max_ratio=max(ratios))

    def contributions(self, random_pairs):
        accepted = accepted_gaps()
        for step in steps(self.tasks):
            for t in self.tasks:
                for p in sorted(omitted(t)):
                    yield dict(
                        step=step,
                        task=t,
                        start=p[0],
                        goal=p[1],
                        weight=1 / (len(self.tasks) * len(test(t))),
                        **random_pairs[t][p],
                        **{v: mean(self.pair_scores[t, p, step, v]) for v in POLICIES},
                    )
            for name in GAPS:
                parts = [
                    mean(group_series(self.tasks, lambda t, s: self.parts[t, s, step, name][i]))
                    for i in range(2)
                ]

                def ref(t):
                    return accepted[self.arm, str(step), name, t]

                total = mean(ref(t) for t in self.tasks) if step == "final" else ref(None)
                compare_gap(parts, total)
                yield dict(
                    step=step,
                    task="group",
                    comparison=name,
                    untrainable=parts[0],
                    other=parts[1],
                    accepted=total,
                )


def save(out, name, rows):
    require(bool(rows), name)
    fields = dict.fromkeys(k for row in rows for k in row)
    with (out / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["analysis", *fields])
        writer.writeheader()
        writer.writerows(dict(analysis=LABEL, **r) for r in rows)


def generate(out, binary, state):
    out.mkdir()
    jobs = {r["JobIDRaw"] for r in state["records"] if r["State"] == "COMPLETED" and r["ExitCode"] == "0:0"}
    save(out, "A", short_table(binary, jobs))
    tables = defaultdict(list)
    fixed = {}
    for group, tasks in GROUPS.items():
        levels, pairs = {}, {}
        for task in tasks:
            levels[task], pairs[task] = random_walk(task)
            tables["D"].append(dict(group=group, task=task, cap=CONFIG[task]["cap"], **levels[task]))
        tables["D"].append(
            dict(
                group=group,
                task="group",
                **{k: mean(x[k] for x in levels.values()) for k in ("L", "steps100")},
            )
        )
        for arm in ARMS:
            panel = Panel(tasks, arm)
            for task in tasks:
                panel.collect(task, fixed)
            for name, rows in [("B", panel.fixed()), ("F", panel.curves()), ("G", panel.stored())]:
                tables[name].extend(dict(group=group, arm=arm, **r) for r in rows)
            if group == "aliasing":
                for metric, data in panel.twin.items():
                    tables["C"].extend(twin_rows(data, metric, arm))
            else:
                tables["E"].extend(dict(arm=arm, **r) for r in panel.contributions(pairs))
    for name in "BCDEFG":
        save(out, name, tables[name])
