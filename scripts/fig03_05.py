"""Monthly ACC by initialization month and lead, and late minus early ACC."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import patheffects as pe
import numpy as np, pandas as pd
from scipy.interpolate import PchipInterpolator
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
w = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
w.mkdir(exist_ok=True, parents=True)

axw, axh = 1014, 1040
ink = "#152534"
for idx, model in enumerate(["MLP", "GRU", "Persistence"], 3):
    d = pd.read_csv(DATA / "monthly_skill.csv").query("model==@model")
    m = np.arange(1, 13)
    labels = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    vals = np.empty((3, 3, 12, 12))
    for i, t in enumerate(("1981-2025", "2011-2025")):
        for j, k in enumerate(("N", "R", "RR")):
            g = d[(d.test == t) & (d.target == k)]
            assert len(g) == 144 and g.n_years.eq([45, 15][i]).all()
            vals[i, j] = g.pivot(index="origin_month", columns="lead", values="ACC").loc[m, m]
    vals[2] = vals[1] - vals[0]
    ref = d.pivot(index=["target", "origin_month", "lead"], columns="test", values="ACC")
    np.testing.assert_allclose(
        vals[2].ravel(), (ref["2011-2025"] - ref["1981-2025"]).loc[["N", "R", "RR"]].to_numpy()
    )
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "axes.unicode_minus": False, "axes.linewidth": 0.65}
    )
    lv = np.linspace(0.50, 1.00, 11)
    cm = ListedColormap(
        [
            "#0068ff",
            "#00989b",
            "#00be2e",
            "#6af000",
            "#9ef600",
            "#cbfa23",
            "#fbf700",
            "#ffcb00",
            "#ffac00",
            "#fb8600",
        ]
    ).with_extremes(under="white", over="#fb8600")
    dl = np.array([-0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4])
    dc = ListedColormap(
        ["#3884bd", "#75bde3", "#c3e9f4", "#ffffff", "#fff0aa", "#ffc95b", "#f99a33"]
    ).with_extremes(under="#235a99", over="#ec651f")
    fig = plt.figure(figsize=(6.5, 6.35), dpi=600)
    gs = fig.add_gridspec(
        3,
        3,
        left=0.08461538461538462,
        right=0.9066666666666666,
        bottom=0.05931758530183727,
        top=0.9637795275590552,
        hspace=0.15673076923076923,
        wspace=0.08086785009861933,
    )
    dense = np.linspace(1, 12, 221)
    for i in range(3):
        for j, title in enumerate(("Niño3.4", "rNiño3.4", "rrNiño3.4")):
            a = fig.add_subplot(gs[i, j])
            v = vals[i, j]
            surface = PchipInterpolator(m, v, axis=1)(dense)
            field = PchipInterpolator(m, surface, axis=0)(dense)
            np.testing.assert_allclose(field[::20, ::20], v, atol=1e-12)
            assert field.min() >= v.min() - 1e-12 and field.max() <= v.max() + 1e-12
            levels, cmap = (lv, cm) if i < 2 else (dl, dc)
            im = a.contourf(
                dense,
                dense,
                field,
                levels=levels,
                cmap=cmap,
                norm=BoundaryNorm(levels, cmap.N),
                extend="min" if i < 2 else "both",
            )
            if i < 2:
                skill = im
                groups = [
                    (np.arange(-4, 5) / 10, "#707070", "dashed", 0.52),
                    (lv, "#272727", "solid", 0.68),
                ]
            else:
                diff = im
                groups = [
                    (dl[dl < 0], "#303030", "dashed", 0.75),
                    (dl[dl > 0], "#303030", "solid", 0.75),
                ]
            for levels2, col, sty, lw in groups:
                yy = [x for x in levels2 if v.min() < x < v.max()]
                if yy:
                    c = a.contour(
                        dense, dense, field, levels=yy, colors=col, linestyles=sty, linewidths=lw
                    )
                    a.clabel(
                        c,
                        levels=yy[::2] if i < 2 else yy,
                        fmt="%.2f",
                        fontsize=6.85,
                        inline=False,
                        inline_spacing=2,
                    )
            a.set(xlim=(1, 12), ylim=(12, 1), xticks=[2, 4, 6, 8, 10, 12], yticks=m)
            a.set_yticklabels(labels if j == 0 else [])
            a.tick_params(length=2.3, pad=2, labelsize=10)
            target_label = (
                title + " (" + ["1981–2025", "2011–2025"][i] + ")"
                if i < 2
                else f"Diff({chr(100+j)})-({chr(97+j)})"
            )
            a.set_title(
                f"({chr(97+i*3+j)}) {target_label}", loc="left", weight="bold", fontsize=10.8, pad=5
            )
            if j == 0:
                a.set_ylabel("Initial month", fontsize=10)
            if i == 0 and j == 2:
                top = a.get_position().y1
            if i == 2:
                a.set_xlabel("Lead time (months)")
            if i == 1 and j == 2:
                upper = a.get_position()
            if i == 2 and j == 2:
                lower = a.get_position()
    cb = fig.colorbar(
        skill, cax=fig.add_axes([0.922, upper.y0, 0.014, top - upper.y0]), ticks=lv, format="%.2f"
    )
    cb.ax.tick_params(labelsize=8, pad=1, length=2)
    cb.set_label("", fontsize=9, labelpad=0)
    cb = fig.colorbar(diff, cax=fig.add_axes([0.922, lower.y0, 0.014, lower.height]), ticks=dl)
    cb.ax.tick_params(labelsize=8, pad=2, length=2)
    cb.set_label("", fontsize=9, labelpad=2)

    f = fig

    for j, ax in enumerate(f.axes):
        cb = j >= 9
        ax.tick_params(axis="both", colors=ink, width=0.64, length=2.35, pad=1.85)
        for a in ax.spines.values():
            a.set_color("#52697B")
            a.set_linewidth(0.68)
        if cb:
            ax.tick_params(labelsize=8.65, pad=1.75)
            continue
        first = ax._left_title.get_text().replace("Diff(", "Diff (").replace(")-(", ") − (")
        ax._left_title.set_text("")
        pieces = first.rsplit(" (", 1) if j < 6 else [first]
        t = ax.text(
            0.5,
            1 + 29 / axh,
            pieces[0],
            va="baseline",
            ha="left",
            transform=ax.transAxes,
            color=ink,
            fontsize=9.6,
            fontweight="bold",
        )
        labels = [t]
        if j < 6:
            labels.append(
                ax.text(
                    0.5,
                    1 + 29 / axh,
                    " (" + pieces[1],
                    va="baseline",
                    ha="left",
                    transform=ax.transAxes,
                    color=ink,
                    fontsize=8.65,
                )
            )
        widths = [tt.get_window_extent(f.canvas.get_renderer()).width for tt in labels]
        x0 = (1 - sum(widths) / axw) / 2
        for tt, ww in zip(labels, widths):
            tt.set_position((x0, 1 + 44 / axh))
            x0 += ww / axw

        ax.tick_params(axis="x", labelsize=9, labelbottom=j >= 6)
        ax.tick_params(axis="y", labelsize=8.65)
        for lab in [ax.xaxis.label, ax.yaxis.label]:
            lab.set_fontsize(9.55)
            lab.set_color(ink)
        ax.xaxis.labelpad = 2.7
        ax.yaxis.labelpad = 2.6
        used = []
        for txt in list(ax.texts)[::-1]:
            if txt in labels:
                continue
            txt.set_fontsize(6.85)
            box = txt.get_window_extent(f.canvas.get_renderer()).expanded(1.1, 1.12)
            if not (ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1)) or any(
                v.overlaps(box) for v in used
            ):
                txt.set_visible(False)
            else:
                used.append(box)
                txt.set_path_effects([pe.withStroke(linewidth=1.35, foreground="white", alpha=0.9)])
    f.canvas.draw()
    f.savefig(w / f"f{idx}.png", dpi=600, facecolor="white")
    plt.close(f)
