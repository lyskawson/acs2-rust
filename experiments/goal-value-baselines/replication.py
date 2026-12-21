from collections import defaultdict

from continuation import BUILD_ID
from design import HERE, REGISTRATION, SVL, digest, key, load_plan, require, run
from plan import PLAN, encode, from_forecast

PLAN_SHA = "38ff56f0649aa39de64e58b10ec13893607b6ace4ff94f56f43074b702d79121"
PRIOR_SHA = "bde8f7ba8fde272cedba2a407909bb79466a20fae92cefe006b6d8b857e5f62c"
MANIFEST_SHA = "cc8e645eeebd581b6be4a64dd34dfb60b0277ea63019964bab07bf8447f65a5c"
SERVICES = {"verify": 3600, "archive": 3600, "results": 7200}


def groups():
    plan = load_plan(PLAN, PLAN_SHA)
    require(
        plan["measurement"] == BUILD_ID and plan["registration"] == REGISTRATION
        and digest(HERE / "registration.md") == REGISTRATION,
        "registered identity",
    )
    batches = defaultdict(list)
    for p in plan["packs"]:
        batches[p["limit_seconds"]].append([run(p["task"], SVL, None, s) for s in p["seeds"]])
    require(sum(len(b) * k for k, b in batches.items()) == 299820, "reservation differs")
    return {f"svl-{n}": (batches[n], n) for n in sorted(batches, reverse=True)}


def layout(part):
    if part in SERVICES:
        return [], SERVICES[part]
    return groups()[part]


def cumulative(root, current):
    prior = load_plan(root / "delivery/final-accounting.json", PRIOR_SHA)
    require(not prior["pending"] and prior["spent_seconds"] == 10961 and not prior["reserved_seconds"], "prior")
    rows = prior["records"] + current["records"]
    require(len({x["JobIDRaw"] for x in rows}) == len(rows), "duplicate job")
    spent = sum(int(x["CPUTimeRAW"] or 0) for x in rows)
    require(spent == prior["spent_seconds"] + current["spent_seconds"], "allocation charge")
    return dict(current, records=rows, spent_seconds=spent, stopped_attempts=prior["stopped_attempts"])


def registered_tables(root, generated):
    manifest = load_plan(root / "delivery/sha256.json", MANIFEST_SHA)["members"]
    expected = {k[7:]: v for k, v in manifest.items() if k.startswith("tables/")}
    require(len(expected) == 20, "original table count")
    for folder in (root / "tables", generated):
        require({p.name: digest(p) for p in folder.iterdir()} == expected, "prior table bytes differ")
    require(encode(from_forecast(generated / "forecast.csv")) == PLAN.read_bytes(), "forecast differs")


def coverage(work):
    expected = {key(r) for batches, _ in groups().values() for batch in batches for r in batch}
    require(len(expected) == 532 and {p.name for p in (work / "list").iterdir()} == expected, "run coverage")
    for name in expected:
        require((work / "list" / name / "receipt.json").is_file(), "missing receipt")


def service(part, root, work):
    if part == "verify":
        from analysis import regenerate

        regenerate(root, work / "preflight")
        registered_tables(root, work / "preflight")
    elif part == "archive":
        from delivery import seal

        coverage(work)
        seal(work)
    else:
        require(part == "results", "service")
        from results import publish

        publish(root, work)
