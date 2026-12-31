from math import ceil, floor, log10

from walks import ARMS, CONFIG, GROUPS, MODES, RULES, require

COLORS = ("#155d91", "#d05b18", "#007f68", "#834692")
DASH = ("none", "9 4", "3 3", "12 3 2 3")
STEPS = sorted(set.intersection(*(set(c["targets"]) for c in CONFIG.values())))
LABELS = ("1k", "3k", "10k", "30k", "100k", "300k", "1M", "2M")


def figure(data, series, rows, unit):
    w, h = 1460, 130 + len(rows) * 234
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g fill="#193445" font-family="Helvetica,Arial,sans-serif" font-size="14">',
    ]

    def label(x, y, s, anchor="start", weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def line(x, y, x2, y2, color="#dce4e8", width=1, dash="none"):
        svg.append(
            f'<path d="M{x} {y} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    for i, s in enumerate(series):
        x = 340 + 246 * i
        line(x, 26, x + 44, 26, COLORS[i], 3, DASH[i])
        label(x + 54, 31, s.replace("_", " "), weight=600)
    label(22, 31, unit, weight=600)
    for col, (group, arm) in enumerate((g, a) for g in GROUPS for a in ARMS):
        x0 = 174 + col * 322
        label(
            x0 + 130, 65, group.replace("_", " ").capitalize() + " · " + arm.replace("_", " "), "middle", 600
        )
        for row, (metric, title) in enumerate(rows):
            y0 = 90 + row * 234
            values = [v for k, v in data.items() if k[2] == metric]
            bound = max(abs(x) for x in values) or 1
            base = 10 ** floor(log10(bound / 3))
            tick = next(x * base for x in (1, 2, 2.5, 5, 10) if x * base >= bound / 3)
            lo, hi = min(0, floor(min(values) / tick)), max(0, ceil(max(values) / tick))
            if hi == lo:
                hi += 1
            if col == 0:
                label(15, y0 + 83, title, weight=600)

            def x(t, x0=x0):
                return round(x0 + 265 * log10(t / 1000) / log10(2000), 2)

            def y(v, y0=y0, hi=hi, lo=lo, tick=tick):
                return round(y0 + 160 * (hi - v / tick) / (hi - lo), 2)

            for k in range(lo, hi + 1):
                line(x0, y(k * tick), x0 + 265, y(k * tick), "#8ca2ac" if k == 0 else "#e2e8eb")
                label(x0 - 8, y(k * tick) + 5, f"{k * tick:g}", "end")
            for t, name in zip(STEPS, LABELS):
                label(x(t), y0 + 182, name, "middle")
            for i, s in enumerate(series):
                pts = [(x(t), y(data[group, arm, metric, s, t])) for t in STEPS]
                coords = " ".join(f"{a},{b}" for a, b in pts)
                svg.append(
                    f'<polyline points="{coords}" fill="none" stroke="{COLORS[i]}" stroke-width="2.6" stroke-dasharray="{DASH[i]}"/>'
                )
                for a, b in pts:
                    svg.append(f'<circle cx="{a}" cy="{b}" r="2.8" fill="{COLORS[i]}"/>')
    label(w // 2, h - 24, "Training steps (log scale)", "middle")
    return "\n".join([*svg, "</g></svg>"])


def draw(folder, tables):
    require(STEPS[-1] == 2000000 and len(STEPS) == 8, "common curve")
    for name, series, rows, unit in (
        (
            "shares",
            RULES,
            [
                ("random_all", "Random"),
                ("false_all", "False change"),
                ("random_wall_all", "Random wall"),
                ("zero_all", "Zero score"),
                ("blocked_all", "Blocked (test 2)"),
            ],
            "% of decisions",
        ),
        ("contrasts", MODES, [("G2", "G2"), ("G3", "G3")], "Success at L (pp)"),
    ):
        data = {}
        for r in tables[name]:
            if r["task"] != "group" or r["step"] not in STEPS:
                continue
            if name == "shares" and r["view"] == "episodes":
                metric, s = r["metric"], r["valuation"]
            elif name == "contrasts" and r["horizon"] == "L":
                metric, s = r["contrast"], r["variant"]
            else:
                continue
            data[r["group"], r["arm"], metric, s, r["step"]] = 100 * r["mean"]
        (folder / f"{name}.svg").write_text(figure(data, series, rows, unit))
