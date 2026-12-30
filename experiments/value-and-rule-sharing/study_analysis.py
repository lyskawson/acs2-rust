import csv
from collections import defaultdict
from statistics import mean

from protocol import (
    ARMS, CONFIG, MODELS, SEEDS, VALUES, assignments, controls, digest, key,
    read, read_rows, require, source_index,
)
from analysis import write
from control import metadata
from grid_views import weighted
from multiplicity import at_least

from decision_views import two_cells, view as decision_view
from study_figures import figures, model_figures
from statistics_views import CELLS, calculate, holm, predictions, readings


def prior_csv(stage, name):
    folder, members = source_index(stage)
    rel = f"tables/{name}.csv"
    path = folder / rel
    require(digest(path) == members[rel], f"accepted table {name}")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def accepted_views(out):
    for name in ("intervals", "groups", "time"):
        out["accepted-" + name] = [
            r for r in prior_csv(1, name) if r["comparison"] in ("1", "2") and r["view"] == "all"
        ]
    for row in prior_csv(0, "control-means"):
        if (row["task"], row["step"], row["view"], row["cap"]) == ("mazema", "300000", "test", "9"):
            out["mazema-levels"].append(dict(
                setting="one goal", arm="moves_by_shared", step=300000,
                shared=float(row["shared"]), goal=float(row["goal"]),
                observation=float(row["observation_goal"]), observation_goal=float(row["observation_goal"]),
            ))
    require(len(out["mazema-levels"]) == 1, "accepted MazeMA test control")


def collect(root, build, state, out):
    grid = assignments()
    verification_runs = controls()
    require({p.name for p in (root / "runs").iterdir()} == set(map(key, grid + verification_runs)),
            "full grid before analysis")
    jobs = {str(r["JobIDRaw"]): int(r["CPUTimeRAW"]) for r in state["records"]
            if r["State"] == "COMPLETED" and r["ExitCode"] == "0:0"}
    points = {}
    train = {}
    curve = defaultdict(list)
    model = defaultdict(list)
    checked_table_steps = []
    for expected in [*grid, *verification_runs]:
        folder = root / "runs" / key(expected)
        receipt = read(folder / "receipt.json")
        run = receipt["run"]
        require({k: v for k, v in run.items() if k != "check_table"} == expected
                and receipt["binary"] == build and receipt["job"] in jobs, "completed assignment")
        meta = dict(**metadata(run["task"]), arm=run["arm"], seed=run["seed"])
        path, decisions = folder / "measurements.jsonl", folder / "decisions.jsonl"
        require(receipt["rows"] == digest(path) and receipt["decisions"] == digest(decisions), "run digests")
        identity = receipt["identity"]
        if identity["table_steps"]:
            checked_table_steps.append(identity["table_steps"])
        out["identity"].append(dict(**meta, fixed_coordinates=run["goal"], **identity))
        out["costs"].append(dict(**meta, fixed_coordinates=run["goal"], job=receipt["job"],
                                 pack_seconds=jobs[receipt["job"]], **receipt["usage"]))
        if run["goal"] is not None:
            continue
        task, arm, seed = [run[k] for k in ("task", "arm", "seed")]
        rows = read_rows(path)
        require([r["nominal_step"] for r in rows] == run["targets"], "row order")
        crossing = dict.fromkeys(MODELS)
        for row in rows:
            require(row["assignment"] == run and row["commit"] == build["commit"], "row binding")
            step = row["nominal_step"]
            cases = row["values"]
            point = (task, arm, seed, step)
            require(point not in points, "duplicate point")
            points[point] = {name: cases[name]["L"]["success"] for name in VALUES}
            train[point] = {name: weighted(task, cases[name]["L"]["starts"]) for name in VALUES}
            for name in VALUES:
                data = cases[name]
                for limit in ("L", "extended"):
                    curve[task, arm, step, name, limit].append(data[limit]["success"])
                out["resources"].append(dict(**meta, step=step, valuation=name, cache_cpu=row["cache_cpu"],
                    **{k: data[k] for k in ("entries", "logical_bytes", "update_cpu", "evaluation_cpu")}))
                if task == "mazema":
                    cells = two_cells(data)
                    out["two-cells-seed"].append(dict(**meta, step=step, valuation=name,
                        simultaneous_best=mean(x["left_optimal"] and x["right_optimal"] for x in cells)))
                    out["two-cells-moves"].extend(dict(**meta, step=step, valuation=name, **x) for x in cells)
            for population in MODELS:
                measures = row["models"][population]
                model[task, arm, step, population].append(measures)
                out["models-seed"].append(dict(**meta, step=step, population=population, **measures))
                if crossing[population] is None and at_least(measures["knowledge"], 0.95):
                    crossing[population] = step
        out["knowledge-crossings-seed"].extend(dict(**meta, population=pop, step=step)
                                               for pop, step in crossing.items())
        if seed <= 46:
            decision_view(decisions, run, out)
        else:
            require(decisions.stat().st_size == 0, "unregistered decision table")
    require(len(checked_table_steps) == 1 and sum(r["fixed_goal"] for r in out["identity"]) == 15,
            "exact maze checks")
    for (task, arm, step, valuation, limit), xs in curve.items():
        require(len(xs) == 20, "curve seed count")
        out["curves"].append(dict(**metadata(task), arm=arm, step=step, valuation=valuation, limit=limit,
                                  cap=CONFIG[task]["cap"] if limit == "L" else 100, raw_mean=mean(xs)))
    for (task, arm, step, population), xs in model.items():
        require(len(xs) == 20, "model seed count")
        out["model-curves"].append(dict(**metadata(task), arm=arm, step=step, population=population,
            **{metric: mean(x[metric] for x in xs) for metric in ("rules", "reliable", "knowledge")}))
    for arm in ARMS:
        step = CONFIG["mazema"]["targets"][-1]
        out["mazema-levels"].append(dict(setting="many goals", arm=arm, step=step,
            **{v: mean(points["mazema", arm, seed, step][v] for seed in SEEDS) for v in CELLS}))
    return points, train


def aggregate(out, source, target, keys, fields, count=None):
    groups = defaultdict(list)
    for row in out[source]:
        groups[tuple(row[k] for k in keys)].append(row)
    for label, rows in groups.items():
        if count is not None:
            require(len(rows) == count, f"{source} coverage")
        out[target].append(dict(zip(keys, label), count=len(rows), **{
            k: mean(x[k] for x in rows) if rows[0][k] is not None else None for k in fields
        }))


def describe(out):
    aggregate(out, "curves", "group-curves", ("group", "arm", "step", "valuation", "limit"), ("raw_mean",))
    aggregate(out, "model-curves", "group-model-curves", ("group", "arm", "step", "population"),
              ("rules", "reliable", "knowledge"))
    aggregate(out, "moves-seed", "moves", ("task", "maze", "group", "arm", "step", "valuation"),
              ("optimal_best", "most_common_best", "no_positive", "goal_rule"), 5)
    aggregate(out, "two-cells-seed", "two-cells", ("arm", "step", "valuation"), ("simultaneous_best",), 20)
    crossings = defaultdict(list)
    for row in out["model-curves"]:
        identity = tuple(row[k] for k in ("task", "maze", "group", "arm", "population"))
        if at_least(row["knowledge"], 0.95):
            crossings[identity].append(row["step"])
        else:
            crossings[identity]
    for label, steps in crossings.items():
        out["knowledge-crossings"].append(dict(zip(("task", "maze", "group", "arm", "population"), label),
                                               first=min(steps, default=None)))
    for arm in ARMS:
        for value in VALUES:
            rows = [r for r in out["resources"] if r["arm"] == arm and r["valuation"] == value]
            last = [r for r in rows if r["step"] == CONFIG[r["task"]]["targets"][-1]]
            require(len(last) == 560, "cost coverage")
            out["resource-totals"].append(dict(
                arm=arm, valuation=value, final_entries=mean(r["entries"] for r in last),
                final_logical_bytes=mean(r["logical_bytes"] for r in last),
                peak_entries=max(r["entries"] for r in rows),
                peak_logical_bytes=max(r["logical_bytes"] for r in rows),
                update_cpu=sum(r["update_cpu"] for r in last), evaluation_cpu=sum(r["evaluation_cpu"] for r in rows),
            ))


def generate(root, dst, build, state):
    out = defaultdict(list)
    accepted_views(out)
    points, train = collect(root, build, state, out)
    summary, time, by_maze = calculate(points, "all", out)
    out["holm"].append(holm(out["intervals"]))
    out["zero-variance"] = [row for row in out["intervals"] if row["se"] == 0]
    predictions(summary, time, by_maze, out)
    readings(summary, time, out)
    calculate(train, "trainable", out)
    describe(out)
    write(dst, {name: rows for name, rows in out.items() if rows})
    if not out["zero-variance"]:
        with (dst / "intervals.csv").open() as stream:
            (dst / "zero-variance.csv").write_text(stream.readline())
    figures(dst / "figures", out["curves"])
    model_figures(dst / "model-figures", out["model-curves"])
