from collections import defaultdict
from html import escape
from math import log10

from protocol import ARMS, CONFIG, NAMES, VALUES, require

PALETTE = ("#5a6070", "#1165ad", "#d45c16", "#8f4096", "#008268", "#975e00", "#142e43", "#ae285e")
DASH = ("4 4", "", "10 4", "2 4", "12 3 2 3", "6 3", "14 5", "3 3 10 3")


def figure(task, series):
    c = CONFIG[task]
    ticks = c["targets"]
    name = escape(NAMES[task])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="868" viewBox="0 0 1280 868" role="img">',
        f"<title>{name} · Test success over training</title>",
        "<desc>Means over twenty seeds. Columns identify the training policy. Rows identify the test limit. The horizontal axis is logarithmic.</desc>",
        '<rect width="1280" height="868" fill="#fafbf9"/>',
        '<g font-family="Inter, Helvetica, Arial, sans-serif" fill="#182f40">',
    ]

    def text(x, y, s, size=15, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{s}</text>'
        )

    def line(x1, y1, x2, y2, color="#d8e1e4", width=1, dash=""):
        svg.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash or "none"}"/>'
        )

    text(46, 51, name, 32, 700)
    text(1235, 50, "TEST SUCCESS   /   20 SEEDS", 15, 600, "end")
    line(46, 73, 1234, 73)
    for i, v in enumerate(VALUES):
        x, y = 50 + 305 * (i % 4), 98 + 25 * (i // 4)
        line(x, y, x + 38, y, PALETTE[i], 3, DASH[i])
        text(x + 50, y + 5, v, 17, 500)
    for col, arm in enumerate(ARMS):
        x0 = 96 + col * 614
        w, h = 509, 226
        text(x0 + w / 2, 162, arm.replace("_", " ").capitalize(), 20, 600, "middle")
        for j, label in enumerate(("L", "extended")):
            y0 = 220 + 317 * j
            text(x0, y0 - 16, f"L = {c['cap']} steps" if j == 0 else "100 steps", 16, 600)

            def x(p):
                return round(x0 + w * log10(p / ticks[0]) / log10(ticks[-1] / ticks[0]), 2)

            def y(value):
                return round(y0 + h * (1 - value), 2)

            for k in range(5):
                yy = y(k / 4)
                line(x0, yy, x0 + w, yy)
                text(x0 - 13, yy + 5, f"{25 * k}%", 14, 400, "end")
            for p in ticks:
                xx = x(p)
                line(xx, y0, xx, y0 + h, "#e7ebed")
                text(
                    xx,
                    y0 + h + 24,
                    f"{p // 1000}k" if p < 1000000 else f"{p // 1000000}M",
                    13,
                    400,
                    "middle",
                )
            for i, v in enumerate(VALUES):
                points = series[arm, label, v]
                require(
                    sorted(points) == ticks and all(0 <= a <= 1 + 1e-12 for a in points.values()),
                    "figure data",
                )
                coords = " ".join(f"{x(p)},{y(points[p])}" for p in ticks)
                svg.append(
                    f'<polyline data-arm="{arm}" data-limit="{label}" data-value="{v}" fill="none" stroke="{PALETTE[i]}" stroke-width="2.8" stroke-linejoin="round" stroke-dasharray="{DASH[i] or "none"}" points="{coords}"/>'
                )
                for p in ticks:
                    svg.append(
                        f'<circle cx="{x(p)}" cy="{y(points[p])}" r="{4.4 - 0.4 * i:.2f}" fill="{PALETTE[i]}"><title>{v} · {p} · {points[p]:.4%}</title></circle>'
                    )
    text(640, 836, "Training steps   ·   logarithmic scale", 16, 500, "middle")
    return "\n".join(svg + ["</g></svg>", ""])


def figures(dst, rows):
    data = defaultdict(lambda: defaultdict(dict))
    for x in rows:
        t = x["task"]
        key = x["arm"], x["limit"], x["valuation"]
        points = data[t][key]
        require(
            x["step"] not in points and x["cap"] == (100 if x["limit"] == "extended" else CONFIG[t]["cap"]),
            "curve",
        )
        points[x["step"]] = x["raw_mean"]
    dst.mkdir()
    gallery = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Value and rule sharing · test success</title>',
        '<style>body{margin:0 auto;max-width:1280px;font:16px system-ui;color:#182f40}nav{display:flex;gap:12px;flex-wrap:wrap;padding:16px}a{color:#1165ad}img{width:100%;margin-bottom:3rem}</style><nav id="index">',
    ]
    for t in CONFIG:
        gallery.append(f'<a href="#{t}">{escape(NAMES[t])}</a>')
    gallery.append("</nav>")
    for t in CONFIG:
        (dst / (t + ".svg")).write_text(figure(t, data[t]))
        gallery.append(
            f'<a href="#index" id="{t}">All mazes</a><a href="{t}.svg"><img src="{t}.svg" alt="{escape(NAMES[t])}"></a>'
        )
    (dst / "index.html").write_text("\n".join(gallery + ["</html>", ""]))


def model_figures(dst, rows):
    index = defaultdict(dict)
    for row in rows:
        index[row["task"]][row["arm"], row["population"], row["step"]] = row
    populations = ("main", "full_condition", "full_observation")
    colors = ("#1165ad", "#142e43", "#ae285e")
    metrics = (("knowledge", "Knowledge"), ("rules", "Rules"), ("reliable", "Reliable rules"))
    dst.mkdir()
    for task, series in index.items():
        name = escape(NAMES[task])
        ticks = CONFIG[task]["targets"]
        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="950" viewBox="0 0 1280 950" role="img">',
            f"<title>{name} · Model measures over training</title>",
            '<rect width="1280" height="950" fill="#fafbf9"/>',
            '<g font-family="Inter, Helvetica, Arial, sans-serif" fill="#182f40">',
            f'<text x="50" y="52" font-size="32" font-weight="700">{name} · Model measures</text>',
        ]
        for i, (population, color) in enumerate(zip(populations, colors)):
            x = 50 + 305 * i
            svg.extend([
                f'<path d="M{x} 93h36" stroke="{color}" stroke-width="3"/>',
                f'<text x="{x + 48}" y="98" font-size="17">{population}</text>',
            ])
        for i, arm in enumerate(ARMS):
            x0 = 96 + 614 * i
            svg.append(f'<text x="{x0}" y="145" font-size="19">{arm.replace("_", " ").capitalize()}</text>')
            for j, (metric, label) in enumerate(metrics):
                y0, h, w = 194 + j * 243, 165, 509
                limit = 1. if metric == "knowledge" else max(1., max(r[metric] for r in series.values()))
                svg.append(f'<text x="{x0}" y="{y0 - 13}" font-size="16">{label}</text>')

                def x(step):
                    return x0 + w * log10(step / ticks[0]) / log10(ticks[-1] / ticks[0])

                for k in range(5):
                    y = y0 + h * (1 - k/4)
                    mark = f"{25*k}%" if metric == "knowledge" else f"{limit*k/4:,.0f}"
                    svg.extend([
                        f'<path d="M{x0} {y:.2f}h{w}" stroke="#d8e1e4"/>',
                        f'<text x="{x0-12}" y="{y+4:.2f}" text-anchor="end" font-size="13">{mark}</text>',
                    ])
                for step in ticks:
                    label = f"{step//1000}k" if step < 1000000 else f"{step//1000000}M"
                    svg.append(f'<text x="{x(step):.2f}" y="{y0+h+22}" text-anchor="middle" font-size="13">{label}</text>')
                for population, color in zip(populations, colors):
                    coords = " ".join(
                        f"{x(step):.2f},{y0+h*(1-series[arm,population,step][metric]/limit):.2f}" for step in ticks
                    )
                    svg.append(f'<polyline data-model="{population}" data-measure="{metric}" fill="none" stroke="{color}" stroke-width="2.8" points="{coords}"/>')
        svg.append('<text x="640" y="930" text-anchor="middle" font-size="16">Training steps · logarithmic scale · mean over 20 seeds</text>')
        (dst / (task + ".svg")).write_text("\n".join(svg + ["</g></svg>", ""]))
    links = "\n".join(f'<li><a href="{t}.svg">{escape(NAMES[t])}</a></li>' for t in CONFIG)
    (dst / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Model measures by maze</title>'
        '<h1>Model measures by maze</h1><ul>' + links + "</ul></html>\n"
    )
