import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import analysis as a
import results
from design import A, CONFIG, Q, SEEDS, SVL


def sample(root, out, full):
    if not full:
        raise AssertionError("full collection required")
    validation, scores, curves, moves, costs = {}, {}, {}, {}, {}
    for j, (agent, rate) in enumerate(a.arms_for(True)):
        for t, c in CONFIG.items():
            for seed in SEEDS:
                series = []
                for p in c["targets"]:
                    v = (j + 1) * seed / 1500 + p / 1e7
                    if t == "maze4" and agent == Q and rate == 0.05 and p == c["targets"][-1]:
                        v = seed / 1500 + p / 1e7
                    if t == "mazema" and agent == SVL and p == c["targets"][-1]:
                        v = 0.95 - 0.9e-12
                    series.append(v)
                    curves[t, agent, rate, seed, p] = v
                    moves[t, agent, rate, seed, p] = dict(F=v, conflict=v / 2, compatible=v / 3, two_cells=v)
                    if seed in a.PAIR or agent == SVL or rate == 0.05:
                        out["decisions"].append(dict(
                            task=t, agent=agent, alpha=rate, seed=seed, step=p, group=c["group"],
                            final=p == c["targets"][-1], conflicts=7, solved_conflicts=round(7 * v),
                            solved_two_cells=round(11 * v) if t == "mazema" else None,
                            **moves[t, agent, rate, seed, p],
                        ))
                    if agent == SVL:
                        out["cap100"].append(dict(task=t, agent=agent, alpha=rate, step=p, success=v,
                                                  steps=seed, shortest=2, ratio=seed / 2))
                scores[t, agent, rate, seed] = dict(primary=mean(series), final=v)
                if rate and seed in a.PAIR:
                    validation[t, agent, rate, seed, "validation"] = 1 - rate
                costs[t, agent, rate, seed] = dict(
                    updates=18, updates_per_step=j, stored=70, ever_updated=50, logical_bytes=800,
                    rule_bytes=2200, rules=seed * 2, numerosity=seed * 3, knowledge=seed / 100,
                    cpu_seconds=seed + 10, rss_kib=1000 + seed, job="1", allocation_seconds=seed + 12,
                )
    return validation, scores, curves, moves, costs


class Outputs(unittest.TestCase):
    def test_full_driver_and_plot_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "accounting.json").write_text(json.dumps(dict(records=[
                dict(JobIDRaw="1", State="COMPLETED", CPUTimeRAW="13")
            ])))
            (root / "tables").mkdir()
            out = root / "new"
            with patch.object(a, "collect", side_effect=sample):
                hashes = results.generate(root, out)
            self.assertEqual(len([s for s in hashes if s.endswith(".svg")]), 28)
            svg = ElementTree.parse(out / "figures/woods14.svg")
            self.assertEqual(len(svg.findall(".//{*}circle")), 13 * len(CONFIG["woods14"]["targets"]))
            self.assertIn("ACS-SVL", (out / "figures/mazema.svg").read_text())
            self.assertIn("mazema.svg", (out / "figures/index.html").read_text())

            def read(name):
                return results.rows(out / (name + ".csv"))

            cs = read("comparisons")
            self.assertEqual(len(cs), 336)
            self.assertEqual(len(read("verdicts")), 24)
            self.assertEqual(len(read("time")), 102)
            self.assertEqual(len(read("seed-curves")), 54000)
            self.assertEqual(len(read("holm")), 1)
            self.assertEqual(read("holm")[0]["family"], "336")
            self.assertEqual([(r["task"], r["comparison"], float(r["raw_mean"])) for r in read("zero-variance")],
                             [("maze4", "1", 0.0)])
            for i, left, right, factor in [("5", SVL, A, 11), ("6", a.R, SVL, -10)]:
                row = next(r for r in cs if r["comparison"] == i and r["task"] == "maze5")
                self.assertEqual((row["left"], row["right"]), (left, right))
                self.assertAlmostEqual(float(row["mean"]), factor * 51.5 / 1500)
                self.assertGreater(float(row["se"]), 0)
                point = next(x for x in read("time") if x["comparison"] == i and x["step"] == "1000")
                self.assertAlmostEqual(float(point["mean"]), factor * 51.5 / 1500)
                first = next(x for x in read("decision-differences") if x["comparison"] == i and x["metric"] == "F")
                self.assertEqual(first["n"], "5")
                self.assertAlmostEqual(float(first["mean"]), factor * 44 / 1500)
            p1 = {x["prediction"]: x["judgment"] for x in read("predictions") if x["prediction"].startswith("P1")}
            self.assertEqual(len(p1), 4)
            self.assertEqual(p1["P1 acs_svl >= 0.95"], "supported")
            self.assertEqual(p1["P1 comparison 6 < 0"], "supported")
            cells = [x for x in read("decision-means") if x["agent"] == SVL and x["metric"] == "two_cells"]
            self.assertEqual({x["n"] for x in cells}, {"5", "20"})
            self.assertEqual(float(read("cap100-means")[0]["steps"]), 51.5)
            cost = next(x for x in read("costs") if x["agent"] == SVL)
            self.assertEqual((cost["n"], float(cost["rules"]), float(cost["knowledge"])), ("20", 103, 0.515))

    def test_projection_and_publication_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            prior = root / "tables"
            current = root / "new"
            prior.mkdir()
            current.mkdir()
            csv = "comparison,mean\n2,0.12\n"
            (prior / "comparisons.csv").write_text(csv)
            path = current / "comparisons.csv"
            path.write_text(csv + "6,0.44\n")
            results.check_projection(prior, current)
            path.write_text(csv.replace("0.12", "0.13"))
            with self.assertRaisesRegex(ValueError, "prior rows"):
                results.check_projection(prior, current)
            with (
                patch.object(results, "check_inputs"),
                patch.object(results, "generate", side_effect=[{"a": 1}, {"a": 2}]),
                patch("delivery.seal") as seal,
                self.assertRaisesRegex(ValueError, "output bytes"),
            ):
                results.publish(root, root)
            seal.assert_not_called()
