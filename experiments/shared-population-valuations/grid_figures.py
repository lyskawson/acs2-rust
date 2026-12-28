from collections import defaultdict
from html import escape
from math import log10

from protocols import ARMS, CONFIG, NAMES, VALUES, require

PALETTE = ("#5a6070", "#1165ad", "#d45c16", "#8f4096", "#008268")
DASH = ("4 4", "", "10 4", "2 4", "12 3 2 3")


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
    for i, (v, x) in enumerate(zip(VALUES, (50, 266, 465, 770, 1015))):
        line(x, 109, x + 38, 109, PALETTE[i], 3, DASH[i])
        text(x + 50, 114, v, 17, 500)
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
                        f'<circle cx="{x(p)}" cy="{y(points[p])}" r="{4.4 - 0.55 * i:.2f}" fill="{PALETTE[i]}"><title>{v} · {p} · {points[p]:.4%}</title></circle>'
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
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Shared population · test success</title>',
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
