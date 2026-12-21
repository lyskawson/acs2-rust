import math
from collections import defaultdict
from html import escape

from design import A, ALL, CONFIG, NAMES, Q, R, RATES, SVL, require
from multiplicity import TOLERANCE

INK = "#162c43"
MUTED = "#50677b"
BLUE = "#2056c5"
AMBER = "#ac5200"
BASE = [
    (A, None, "ACS2", "#657688", "4 4"),
    (R, None, "ACS2 r(g)", "#00806f", ""),
    (SVL, None, "ACS-SVL", "#9e347b", ""),
    (Q, 0.05, "Q", BLUE, ""),
    (ALL, 0.05, "Q · all goals", AMBER, ""),
]


def text(x, y, label, size=14, color=INK, anchor="start", weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}">{escape(str(label))}</text>')


def path(points, color, width, dash=""):
    coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in points)
    return (f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-dasharray="{dash or "none"}" stroke-linejoin="round"/>')


def step_label(n):
    return str(n // 1000000) + "M" if n >= 1000000 else str(n // 1000) + "k"


def chart(values, targets, series, x0, width, top, height):
    xs = [x0 + width * math.log(t / targets[0]) / math.log(targets[-1] / targets[0]) for t in targets]
    bottom = top + height
    parts = []
    for percent in (0, 25, 50, 75, 100):
        y = bottom - height * percent / 100
        parts.append(path([(x0, y), (x0 + width, y)], "#d5dfe6", 1))
        parts.append(text(x0 - 12, y + 4, str(percent) + "%", 13, MUTED, "end"))
    for x, t in zip(xs, targets):
        parts.append(text(x, bottom + 23, step_label(t), 13, MUTED, "middle"))
    for j, (a, k, label, color, dash) in enumerate(series):
        ys = [values[a, k, t][0] for t in targets]
        points = [(x, bottom - v * height) for x, v in zip(xs, ys)]
        parts.append('<g class="series">')
        parts.append(path(points, color, 2.8 if height > 250 else 2.2, dash))
        radius = 5.2 - j * 0.55
        for t, (x, y), v in zip(targets, points, ys):
            title = escape(f"{label} · {step_label(t)} · {v:.2%}")
            parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius:.2f}" stroke="{color}" '
                         f'stroke-width="1.8" fill="white"><title>{title}</title></circle>')
        parts.append("</g>")
    return parts


def page(task, values):
    c = CONFIG[task]
    targets = c["targets"]
    aliasing = "With aliasing" if c["group"] == "aliasing" else "Without aliasing"
    title = escape(NAMES[task])
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 890" role="img">',
        f'<title>{title} — Test success over training</title>',
        '<style>text{font-family:Inter,Arial,sans-serif;font-variant-numeric:tabular-nums}'
        'svg:has(.series:hover) .series:not(:hover){opacity:.22}.series:hover polyline{stroke-width:4}</style>',
        '<rect width="1160" height="890" fill="white"/>',
        text(38, 48, NAMES[task], 32, INK, weight=700),
        text(1122, 44, f"{aliasing}   /   L = {c['cap']}   /   20 seeds", 17, MUTED, "end"),
        text(38, 83, "Test success over training", 21, INK, weight=600),
        text(1122, 83, "Mean over seeds 42–61   ·   Training steps on a log scale", 15, MUTED, "end"),
        path([(38, 106), (1122, 106)], "#cad7df", 1),
    ]
    out.extend(chart(values, targets, BASE, 86, 666, 146, 281))
    out.append(text(811, 150, "Agent", 15, MUTED, weight=600))
    out.append(text(1114, 150, "Final", 15, MUTED, "end", 600))
    for j, (a, k, name, color, dash) in enumerate(BASE):
        y = 193 + j * 40
        out.append(path([(811, y - 5), (840, y - 5)], color, 3, dash))
        out.append(text(851, y, name, 17, INK, weight=600))
        out.append(text(1114, y, f"{values[a, k, targets[-1]][0]:.1%}", 17, INK, "end", 600))
    out.append(text(811, 395, "Table rates here are α = 0.05.", 15, MUTED))
    out.append(text(811, 420, "All four rates appear below.", 15, MUTED))
    out.append(path([(38, 481), (1122, 481)], "#cad7df", 1))
    for panel, (a, name, color) in enumerate(((Q, "Q-learning", BLUE), (ALL, "Q-learning · all goals", AMBER))):
        x0 = 86 + panel * 570
        colors = (color, "#923778", "#08716c", "#343650")
        series = []
        out.append(text(x0 - 47, 523, name, 20, INK, weight=600))
        for j, k in enumerate(RATES):
            selected = values[a, k, targets[0]][1]
            label = str(k) + (" *" if selected else "")
            dash = ("", "9 4", "3 3", "12 3 2 3")[j]
            series.append((a, k, f"α = {k}", colors[j], dash))
            x = x0 + j * 112
            out.append(path([(x, 558), (x + 29, 558)], colors[j], 3, dash))
            out.append(text(x + 36, 563, label, 15, INK, weight=700 if selected else 400))
        out.extend(chart(values, targets, series, x0, 440, 599, 189))
    out.append(text(38, 859, "* Rate selected on validation seeds 42–46 for this aliasing group.", 15, MUTED))
    out.append(text(1122, 859, "Each mark is a registered checkpoint.", 15, MUTED, "end"))
    return "\n".join(out + ["</svg>", ""])


def render(out, rows):
    out.mkdir()
    data = defaultdict(dict)
    for r in rows:
        t, a = r["task"], r["agent"]
        k = float(r["alpha"]) if r["alpha"] else None
        index = a, k, int(r["step"])
        value = float(r["mean"])
        require(t in CONFIG and index not in data[t] and r["n"] == "20", "curve identity")
        require(math.isfinite(value) and 0 <= value <= 1 + TOLERANCE, "invalid success")
        data[t][index] = value, r["selected"] == "True"
    links = []
    for task in CONFIG:
        svg = page(task, data[task])
        (out / f"{task}.svg").write_text(svg, encoding="utf-8")
        links.append(f'<a href="{task}.svg" target="plot">{escape(NAMES[task])}</a>')
    html = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Maze test success</title>
<style>body{margin:0;color:#162c43;font:16px Arial,sans-serif;display:flex}
nav{display:grid;align-content:start;background:#f2f6fa;padding:14px;gap:2px;height:100vh;
box-sizing:border-box;overflow:auto;min-width:180px}a{padding:7px;color:#234667;text-decoration:none}
a:hover,a:focus{background:#d5e5f5}iframe{height:100vh;flex:1;border:0}
@media(max-width:750px){body{display:block}nav{height:120px;grid-template-columns:repeat(3,1fr)}
iframe{width:100%;height:80vh}}</style><nav>"""
    html += "\n".join(links)
    html += f'</nav><iframe name="plot" title="Test success" src="{next(iter(CONFIG))}.svg"></iframe></html>\n'
    (out / "index.html").write_text(html, encoding="utf-8")
