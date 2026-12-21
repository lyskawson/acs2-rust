import csv
from collections import defaultdict
from statistics import mean

from analysis import arms_for, common, interval, label, regenerate
from design import CONFIG, SEEDS, SVL, digest, load_plan, require
from multiplicity import holm
from replication import coverage, registered_tables

GRID_MANIFEST = None


def complete(out, curves, stars):
    rows = out["comparisons"]
    out["holm"] = [dict(family=len(rows), **holm(rows))]
    diffs = defaultdict(list)
    for r in out["paired"]:
        diffs[r["task"], r["comparison"], r["measure"]].append(r["difference"])
    for r in rows:
        xs = diffs[r["task"], r["comparison"], r["measure"]]
        require(len(xs) == 20 and (len(set(xs)) == 1) == (r["se"] == 0), "variance audit")
        if r["se"] == 0:
            out["zero-variance"].append(dict(**r, raw_mean=mean(xs)))
    for t, c in CONFIG.items():
        for a, k in arms_for(True):
            for point in c["targets"]:
                meta = dict(**common(t), **label(a, k), step=point)
                xs = [curves[t, a, k, s, point] for s in SEEDS]
                for seed, x in zip(SEEDS, xs):
                    out["seed-curves"].append(dict(**meta, seed=seed, success=x))
                out["curves"].append(dict(
                    **meta, selected=k is not None and stars[a, c["group"]] == k, **interval(xs)
                ))


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def original(name, r):
    if name in ("pilot", "forecast"):
        return True
    if "comparison" in r:
        return int(r["comparison"]) <= 4
    if "prediction" in r:
        return r["prediction"] not in ("P1 acs_svl >= 0.95", "P1 comparison 6 < 0")
    if r.get("agent") != SVL:
        return True
    return name in ("stores", "run-costs") and r["seed"] == "42"


def check_projection(prior, tables):
    for path in sorted(prior.glob("*.csv")):
        old = rows(path)
        if path.stem == "costs":
            old = [x for x in old if x["agent"] != SVL]
        current = [x for x in rows(tables / path.name) if original(path.stem, x)]
        require(old == current, f"prior rows differ in {path.name}")


def check_inputs(root, work):
    coverage(work)
    registered_tables(root, work / "preflight")
    require(GRID_MANIFEST, "grid delivery pending verification")
    receipt = load_plan(work / "delivery/sha256.json", GRID_MANIFEST)
    expected = {p: v for p, v in receipt["members"].items() if p.startswith("list/")}
    actual = {str(p.relative_to(work)): digest(p) for p in (work / "list").rglob("*") if p.is_file()}
    require(actual == expected, "measurement files differ from sealed grid")


def outputs(tables):
    return {str(p.relative_to(tables)): digest(p) for p in tables.rglob("*") if p.is_file()}


def generate(root, tables):
    from figures import render

    regenerate(root, tables, full=True)
    check_projection(root / "tables", tables)
    render(tables / "figures", rows(tables / "curves.csv"))
    return outputs(tables)


def publish(root, work):
    from delivery import seal

    check_inputs(root, work)
    report = work / "report"
    report.mkdir()
    baseline = generate(root, report / "tables")
    require(baseline == generate(root, work / "repeat"), "output bytes differ")
    seal(report)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from design import ROOT

    work = ROOT / "stage2"
    check_inputs(ROOT, work)
    require(generate(ROOT, Path(sys.argv[1])) == outputs(work / "report/tables"), "output bytes differ")
