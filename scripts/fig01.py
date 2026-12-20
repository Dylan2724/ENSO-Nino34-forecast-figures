"""Figure 1. Controlled comparison of three ENSO targets with lead-specific MLPs and joint GRU forecasts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
w = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
w.mkdir(exist_ok=True, parents=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.unicode_minus": False})
W, H = 170, 117
fig = plt.figure(figsize=(6.68, 4.599), dpi=600, facecolor="white")
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H), aspect="equal")
ax.axis("off")
ink = "#152534"
edge = "#435567"
rule = "#9caebb"
blue, orange, teal = "#135DCF", "#CB420C", "#007C65"
colors = [blue, orange, teal]
targets = ["N", "R", "RR"]
names = ["Niño3.4", "rNiño3.4", "rrNiño3.4"]


def text(x, y, label, size=13, bold=False, align="center", color=ink):
    return ax.text(
        x,
        y,
        label,
        fontsize=size * 0.4323 * (1.14 if size > 20 else 1.24 if size <= 14 else 1.19),
        ha=align,
        va="center",
        color=color,
        weight="bold" if bold else "normal",
        zorder=8,
        linespacing=1.04,
    )


def frame(x, y, w, h, fill="white", stroke=rule):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.01,rounding_size=1.9",
            facecolor=fill,
            edgecolor=stroke,
            linewidth=0.56,
            zorder=0,
        )
    )


def inset(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def arrow(x, y, u, v, color=edge, lw=0.73):
    ax.annotate(
        "",
        xy=(u, v),
        xytext=(x, y),
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw, mutation_scale=6.5, shrinkA=0, shrinkB=0
        ),
        zorder=4,
    )


def route(points):
    x, y = zip(*points[:-1])
    ax.plot(x, y, color=edge, lw=0.73, zorder=3)
    arrow(*points[-2], *points[-1])


def node(x, y, label, r=2.6, face="white", stroke=ink, fg=ink, size=13):
    ax.add_patch(Circle((x, y), r, fc=face, ec=stroke, lw=0.73, zorder=5))
    text(x, y, label, size, color=fg)


def dense(col_a, col_b):
    for a in col_a:
        for b in col_b:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#8193A1", lw=0.48, zorder=2)


def column(x, symbol, last, fill="white", stroke=edge):
    points = []
    for y, j in zip((91.9, 83.3, 71.2), (1, 2, last)):
        node(x, y, rf"${symbol}_{{{j}}}$", 3.6, fill, stroke, ink, 12.5)
        points.append((x, y))
    text(x, 77.3, "⋮", 16, color=edge)
    return points


text(1, 113.4, "(a)  MLP", 20.5, True, "left")
frame(1, 58.7, 30.4, 50.8, "#F3F8FC")
text(16.25, 104.7, "Shared Pacific\nSST anomalies", 14.4, True)
geo = json.loads((DATA / "ne_110m_land.geojson").read_text(encoding="utf8"))["features"]
with np.load(DATA / "pacific_1997.npz") as dat:
    grid = dat["grid"]
    bins = dat["bins"]
for order, m in enumerate((1, 5, 9, 12)):
    offset = 3 - order
    mp = inset(2.45 + 1.1 * offset, 74.6 + 2.48 * offset, 24.2, 14.7)
    field = np.full((30, 60), np.nan)
    field.ravel()[bins] = grid[m - 1]
    mp.pcolormesh(
        np.arange(61) * 6,
        np.arange(31) * 6 - 90,
        field,
        cmap="RdBu_r",
        vmin=-3,
        vmax=3,
        rasterized=True,
    )
    for feat in geo:
        geom = feat["geometry"]
        for poly in (
            geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        ):
            coords = np.array(poly[0])
            for shift in (0, 360):
                pts = coords + [shift, 0]
                if pts[:, 0].max() > 96 and pts[:, 0].min() < 295:
                    mp.add_patch(Polygon(pts, fc="#eae6db", ec="#778185", lw=0.13))
    mp.add_patch(Rectangle((190, -5), 50, 10, fill=False, ec="#473d39", lw=0.34))
    mp.set(xlim=(96, 295), ylim=(-52, 69), xticks=[], yticks=[], facecolor="#f7faf9")
    for s in mp.spines.values():
        s.set(color=edge, linewidth=0.33)
text(16.25, 69.6, "478 grid cells", 14, True)
text(16.25, 63.7, r"12 months ($t-11$ to $t$)", 12)
arrow(31.4, 83.3, 34.7, 83.3)
frame(35, 58.7, 49.5, 50.8)
text(59.75, 105.5, "12 models per index", 15.1, True)
text(59.75, 100.7, "Forecast lead (months)", 12.3)
for x, k in zip((55.6, 65.7, 78.9), (1, 2, 12)):
    text(x, 96.45, str(k), 12, True)
for y, t, name, color in zip((90.2, 80.38, 70.56), targets, names, colors):
    text(36.4, y, name, 12.1, True, "left", color)
    for x, k in zip((55.6, 65.7, 78.9), (1, 2, 12)):
        node(x, y, rf"$f_{{\mathrm{{{t}}},{k}}}$", 4.19, color, color, "white", 12.2)
    text(72.25, y, "⋯", 15, color=edge)
text(59.75, 62.8, r"$Y$ = index,  $k$ = lead in months", 12.4)
arrow(84.5, 83.3, 87.9, 83.3)
frame(88.2, 58.7, 80.8, 50.8)
text(128.6, 105.5, r"Single-output network $f_{Y,k}$", 15, True)
for x, s in [
    (95, "Grid cells"),
    (110.5, "Spatial\nfeatures"),
    (128, "Combined\ninputs"),
    (143.5, "Hidden\nunits"),
    (160, "Forecast"),
]:
    text(x, 99.45, s, 11.65, True)
a = column(95, "x", 478, "#F2F6FA")
b = column(110.5, "p", 8, "#DDF3FF", "#23769C")
c = column(128, "c", 98, "#F2F6FA")
d = column(143.5, "a", 24, "#DDF3FF", "#23769C")
dense(a, b)
dense(c, d)
dense(d, [(160, 83.3)])
arrow(114.5, 83.3, 123.9, 83.3)
node(160, 83.3, r"$\hat Y_{t+k}$", 5.3, "#FFDC73", "#B67606", ink, 14)
for x, label in [
    (95, "478"),
    (110.5, "8 · tanh"),
    (128, "96 + 2"),
    (143.5, "24 · tanh"),
    (160, "1 · linear"),
]:
    text(x, 65.35, label, 11.85, True)
text(128.6, 61.1, "Monthly features concatenated with month sine and cosine", 11.5)

text(1, 54.6, "(b)  GRU", 20.5, True, "left")
frame(1, 1, 30.4, 49.6, "#F3F8FC")
text(16.25, 46.6, "Index history", 15, True)
series = (
    pd.read_csv(DATA / "indices.csv", parse_dates=["month"])
    .set_index("month")
    .loc["1993":"1997", targets]
)
ts = inset(5.65, 20, 23.65, 18.75)
ts.axhline(0, color=rule, lw=0.48)
for t, color, style in zip(targets, colors, ["-", "--", ":"]):
    ts.plot(range(60), series[t], color=color, ls=style, lw=0.9)
ts.set(
    xlim=(0, 59),
    ylim=(-1.5, 3),
    xticks=[0, 59],
    xticklabels=[r"$t-59$", r"$t$"],
    yticks=[-1, 0, 1, 2],
)
ts.tick_params(labelsize=5.8, length=1.2, pad=1)
for sp in ts.spines.values():
    sp.set_color(rule)
    sp.set_linewidth(0.4)
text(16.25, 41.85, "One index per model", 12)
text(16.25, 13.25, "60 monthly values", 13.4, True)
text(16.25, 6.65, "Index anomaly (°C)\n+ month sine and cosine", 11.0)
arrow(31.4, 26, 34.65, 26)
frame(35, 1, 85, 49.6)
text(37.2, 46.6, "Monthly recurrence", 15.2, True, "left")
text(
    118.1,
    46.6,
    r"$h_{t-59}\ \rightarrow\ \cdots\ \rightarrow\ h_{s-1}\ \rightarrow\ h_s\ \rightarrow\ \cdots\ \rightarrow\ h_t$",
    14.3,
    False,
    "right",
)
text(42.8, 29.45, r"$x_s,\ h_{s-1}$", 14.7)
route([(35.2, 26), (50, 26), (50, 35), (55.25, 35)])
route([(50, 26), (50, 17.5), (55.25, 17.5)])
for x, y, key, title, fill, stroke in [
    (60.3, 35, "z", "Update gate", "#CFEEFF", "#197FA5"),
    (60.3, 17.5, "r", "Reset gate", "#EAE4FF", "#7650B6"),
    (82.5, 17.5, "n", "Candidate state", "#EAE4FF", "#7650B6"),
]:
    node(x, y, rf"${key}_s$", 4.8, fill, stroke, ink, 17)
    text(x, y - 7.25, title, 12.6, True)
arrow(65.3, 17.5, 77.3, 17.5)
route([(65.3, 35), (105.7, 35), (105.7, 31.9)])
text(82.5, 38.5, r"$z_s\odot h_{s-1}$", 14)
route([(87.5, 17.5), (105.7, 17.5), (105.7, 20.15)])
text(105.6, 13.6, r"$(1-z_s)\odot n_s$", 13.5)
node(105.7, 26, r"$h_s$", 5.5, "#FFDC73", "#B67606", ink, 18)
text(105.7, 39.6, "Hidden state", 12.5, True)
text(77.5, 4.95, r"$n_s=\tanh[A(x_s)+r_s\odot B(h_{s-1})]$", 14.2)
frame(124.1, 1, 44.9, 49.6)
text(146.55, 46.6, "Joint forecast", 15.2, True)
text(146.55, 42.0, "One network per index", 12.2)
route([(111.4, 26), (122.2, 26), (122.2, 33.8), (130.9, 33.8)])
node(136, 33.8, r"$h_t$", 4.85, "#FFDC73", "#B67606", ink, 17)
text(136, 26.83, "16 units", 12.4, True)
arrow(141.15, 33.8, 149.65, 33.8)
node(156.25, 33.8, "Linear\n16 → 12", 6.25, "#F2F6FA", edge, ink, 11.8)
ax.plot([156.25, 156.25], [27.55, 23.4], color=edge, lw=0.73)
ax.plot([130.9, 162.05], [23.4, 23.4], color=edge, lw=0.73)
for x, k in [(130.9, 1), (143.2, 2), (162.05, 12)]:
    arrow(x, 23.4, x, 19.85)
    node(x, 14.5, rf"$\hat Y_{{t+{k}}}$", 5.0, "#FFF1C0", "#B67606", ink, 13.5)
text(152.45, 14.5, "⋯", 16)
text(146.55, 5.15, "Leads 1–12 months", 13.1, True)

fig.savefig(w / "f1.png", dpi=600)
plt.close(fig)
