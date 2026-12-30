import copy
import unittest
from collections import defaultdict

from grid import BUDGET, SCOUT, reservation, schedule
from protocol import ARMS, CONFIG, SEEDS, VALUES, equal, key
from statistics_views import (
    CELLS, FC, FO, G, OG, O, Q, S, calculate, check_sums, contrast, group_view,
    is_ceiling, paired_maze_average, summarize,
)
from decision_views import probabilities


class RegisteredAnalysis(unittest.TestCase):
    def setUp(self):
        self.levels = dict(zip(VALUES, (.11, .38, .79, .29, .21, .22, .31, .56)))

    def test_cells_signs_and_populations_are_identifiable(self):
        self.assertEqual(CELLS, (S, O, G, OG))
        correct = {
            "F1": .11, "F2": .57, "F3": .16, "F4": .30,
            "G1": .48, "G2": .23, "G3": .25, "G4": .10,
            "separate_goals": .42, "separate_observations": .26,
        }
        for name, result in correct.items():
            self.assertAlmostEqual(contrast(self.levels, name), result, msg=name)
        for a, b in ((G,O), (S,G), (O,OG), (FC,FO), (FO,OG), (FC,Q)):
            changed = dict(self.levels, **{a:self.levels[b], b:self.levels[a]})
            self.assertNotEqual(
                [round(contrast(changed, name), 12) for name in correct],
                [round(x, 12) for x in correct.values()],
            )

    def test_each_sum_fails_independently(self):
        deltas = {f"G{i}": contrast(self.levels, f"G{i}") for i in range(1,5)}
        check_sums(self.levels, deltas)
        with self.assertRaisesRegex(ValueError, "G1 = G2"):
            check_sums(self.levels, dict(deltas, G3=-deltas["G3"]))
        with self.assertRaisesRegex(ValueError, r"G1 \+ G4"):
            check_sums(self.levels, dict(deltas, G4=-deltas["G4"]))

    def test_interaction_keeps_seed_covariance_and_equal_maze_weights(self):
        points = {
            seed: [
                dict(self.levels, **{O:0.22+0.006*(seed-42), OG:0.79+0.005*(seed-42)}),
                dict(self.levels, **{O:0.23+0.007*(seed-42), OG:0.74-0.007*(seed-42)}),
            ] for seed in SEEDS
        }
        paired = paired_maze_average({s:[contrast(x, "F4") for x in rows] for s, rows in points.items()})
        self.assertAlmostEqual(paired[0], .27)
        self.assertAlmostEqual(paired[-1], .1275)
        expected = summarize(paired)
        unpaired = summarize([sum(paired)/len(paired)]*len(paired))
        self.assertGreater(expected["se"], 0)
        self.assertNotEqual(expected["low"], unpaired["low"])
        self.assertAlmostEqual(expected["raw_mean"], unpaired["raw_mean"])
        different_counts = {s: [1.,2.,3.] if s == 43 else [1.,2.] for s in SEEDS}
        with self.assertRaisesRegex(ValueError, "uneven"):
            paired_maze_average(different_counts)

    def test_f4_ceiling_uses_goal_and_observation_goal_only_at_final(self):
        a = dict(self.levels, **{G:.99-3e-13, OG:.996})
        b = dict(self.levels, **{G:.99-3e-12, OG:.996, O:.999, S:1.})
        self.assertTrue(is_ceiling("F4","final",a))
        self.assertFalse(is_ceiling("F4","primary",a))
        self.assertFalse(is_ceiling("F4","final",b))
        rows = [dict(ceiling=True, sign=-1, maze="excluded", raw_mean=-.96),
                dict(ceiling=False, sign=1, maze="retained", raw_mean=.23)]
        result = group_view("F4",rows)
        self.assertEqual((result["positive"],result["negative"],result["verdict"]),("retained","","positive"))

    def test_grid_projects_arms_and_seed_checkpoints_without_pooling(self):
        def fixture(arm, seed, step):
            shift = .03 if arm == "moves_by_shared" else -.06
            return dict(self.levels, **{O:self.levels[O]+shift+(step % 7001)/100000+(seed-42)/10000})
        points = {(t,a,s,p):fixture(a,s,p) for t,c in CONFIG.items() for a in ARMS for s in SEEDS
                  for p in c["targets"]}
        out = defaultdict(list)
        summary, time, mazes = calculate(points, "all", out)
        for arm in ARMS:
            row = mazes["mazema",arm,"F1","final"]
            self.assertAlmostEqual(row["raw_mean"], contrast(fixture(arm, 51.5, CONFIG["mazema"]["targets"][-1]),"F1"))
            self.assertNotEqual(row["raw_mean"], mazes["mazema",arm,"F1","primary"]["raw_mean"])
            interaction = time["no_aliasing", arm, "F4", 30000]
            self.assertEqual(len(interaction),20)
            for seed, actual in zip(SEEDS, interaction):
                a = fixture(arm, seed, 30000)
                self.assertAlmostEqual(actual, (a[OG]-a[G])-(a[O]-a[S]))
            self.assertGreater(summarize(interaction)["se"], 0)
        self.assertGreater(mazes["mazema","moves_by_shared","F1","final"]["raw_mean"],
                           mazes["mazema","moves_by_goal","F1","final"]["raw_mean"])
        self.assertEqual(len(summary),64)
        points.pop(("mazema","moves_by_shared",42,30000))
        with self.assertRaisesRegex(ValueError, "complete study"):
            calculate(points, "all", defaultdict(list))

    def test_decision_ties_follow_rule_counts_and_fallback(self):
        rows = [{"scores":[None]*8,"ties":[0]*3,"added_ties":[0]*3} for _ in range(8)]
        rows[1]["scores"][5], rows[7]["scores"][5] = 4., 4.
        rows[1]["added_ties"][0], rows[7]["added_ties"][0] = 3, 1
        self.assertEqual(probabilities(rows,5),([0.,.75,0.,0.,0.,0.,0.,.25],True))
        self.assertEqual(probabilities(rows,6),([.125]*8,False))
        changed = copy.deepcopy(rows)
        changed[2]["scores"][5] = 6.
        changed[2]["added_ties"][0] = 2
        self.assertEqual(probabilities(changed,5),([0.,0.,1.,0.,0.,0.,0.,0.],True))

    def test_binary64_equality_keeps_signed_zero_and_field_sets(self):
        equal({"one":[.25,0.,True]},{"one":[.25,0.,True]})
        for b in (-0., 0, False):
            with self.assertRaises(ValueError):
                equal({"one":[.25,0.,True]},{"one":[.25,b,True]})
        with self.assertRaisesRegex(ValueError,"columns"):
            equal({"entries":3},{"entry":3})

    def test_packing_covers_scout_and_budget(self):
        plan = schedule()
        scout = [r for p in plan["scout"]["runs"] for r in p if r["goal"] is None]
        for task in SCOUT:
            for arm in ARMS:
                self.assertEqual({r["seed"] for r in scout if r["task"] == task and r["arm"] == arm},
                                 set(range(43,48)))
        self.assertEqual(sum(r.get("check_table",False) for r in scout),1)
        self.assertEqual(len({key(r) for p in plan.values() for pack in p["runs"] for r in pack}),1135)
        self.assertLessEqual(sum(map(reservation,plan.values())), BUDGET*3600)


if __name__ == "__main__":
    unittest.main()
