import sys
from pathlib import Path
from functools import lru_cache

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "value-and-rule-sharing"
ROOT = Path.home() / "tu_runs" / HERE.name
sys.path.insert(0, str(STUDY))
import protocol as parent

ARMS, CONFIG, SEEDS, VALUES = parent.ARMS, parent.CONFIG, parent.SEEDS, parent.VALUES
require = parent.require
S, G, OG, SL, AT, O, FC, FO = VALUES
POLICIES = (OG, FO, FC, AT)
SHORT = [1000, 3000, 10000, 30000]
GROUPS = {
    label: [t for t, c in CONFIG.items() if c["group"] == label] for label in ("no_aliasing", "aliasing")
}
SOURCE = "f037d98351efc2a7a3099ccf7f5781109776329861f4f96ef5c328e1bf4c6caa"


@lru_cache(None)
def members():
    return parent.load_plan(parent.ROOT / "delivery/sha256.json", SOURCE)["members"]


def archived(name):
    path = parent.ROOT / name
    require(parent.digest(path) == members()[name], f"archive digest {name}")
    return path


def source(run, name):
    return archived(f"runs/{parent.key(run)}/{name}.jsonl")


def short_run(task, arm, seed):
    spec = parent.assignment(task, arm, seed)
    require(spec["group"] == "no_aliasing" and spec["targets"][:4] == SHORT, "short grid")
    if (task, arm, seed) == ("mazema", "moves_by_shared", 43):
        spec["check_table"] = True
    return dict(spec, targets=SHORT, decision_targets=SHORT)


def comparable(row):
    projected = parent.omit(row, parent.IGNORED_TOP)
    projected["archive"] = parent.projection(row)["archive"]
    projected["values"] = {v: parent.omit(data, parent.IGNORED_VALUE) for v, data in row["values"].items()}
    return projected


def verify_rows(rows, old, spec, commit):
    require([r["nominal_step"] for r in rows] == SHORT, "short checkpoints")
    for i, r in enumerate(rows):
        require(
            r["assignment"] == spec and r["commit"] == commit and r["source_state"] == "clean", "provenance"
        )
        parent.equal(comparable(r), comparable(old[i]), parent.key(spec))
