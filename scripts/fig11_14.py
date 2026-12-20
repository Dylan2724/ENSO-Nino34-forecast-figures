"""Lead-wise paired differences and 12-month ACC under fixed model weights."""

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.text import Text
import pandas as pd, numpy as np
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
w = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
w.mkdir(exist_ok=True, parents=True)
d = DATA
ls = pd.read_csv(d / "fixed1980_lead_contrasts.csv")
aa = pd.read_csv(d / "Fig7D_fixed1980_three_models12.csv")
models = ["MLP", "GRU", "Persistence"]
pairs = ["R-N", "RR-N", "RR-R"]
titles = ["(a) rNiño3.4 − Niño3.4", "(b) rrNiño3.4 − Niño3.4", "(c) rrNiño3.4 − rNiño3.4"]
ink = "#152534"
edge = "#52697B"
blue = "#2464A4"
orange = "#C35113"
seasons = [("early", "1981–2010", blue, "o", -0.15), ("late", "2011–2025", orange, "s", 0.15)]
assert len(ls) == 108 and len(aa) == 9
assert ls[ls.p_interaction < 0.05][["model", "contrast", "lead"]].values.tolist() == [
    ["MLP", "RR-R", 3]
]
assert (ls.p_holm_108 >= 0.05).all() and (aa.p_holm_9 < 0.05).sum() == 3
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.labelsize": 9.55,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.linewidth": 0.68,
        "axes.edgecolor": edge,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": True,
        "xtick.labelsize": 9,
        "ytick.labelsize": 8.55,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
        "xtick.major.size": 2.25,
        "ytick.major.size": 2.25,
        "xtick.major.width": 0.64,
        "ytick.major.width": 0.64,
        "axes.labelpad": 2.4,
        "grid.color": "#DEE6EB",
        "grid.linewidth": 0.50,
        "axes.axisbelow": True,
    }
)


def handles():
    return [
        Line2D(
            [],
            [],
            label=l,
            color=c,
            marker=m,
            ms=4.25,
            mfc=c if k == "early" else "white",
            mew=1.0,
            lw=1.1,
        )
        for k, l, c, m, _ in seasons
    ]


def stylefmt(n):
    return FuncFormatter(lambda x, _: f"{x:.{n}f}".replace("-", "−"))


def figset(H):
    f = plt.figure(figsize=(6.5, (H + 0.02) / 600), dpi=600)

    def add(x, y, w, h):
        return f.add_axes((x / 3900, y / H, w / 3900, h / H))

    return f, add


def export(f, i):
    f.canvas.draw()
    r = f.canvas.get_renderer()
    box = f.get_tightbbox(r).extents * 600
    for a1 in f.axes:
        for t in a1.texts + [a1.xaxis.label, a1.yaxis.label, a1.title]:
            if t.get_text():
                left1, bot1, r1, t1 = t.get_window_extent(r).extents
                assert left1 >= 0 and r1 < 3900 and bot1 >= 0 and t1 <= f.bbox.height, (
                    t.get_text(),
                    left1,
                    r1,
                    bot1,
                    t1,
                )
    print(i, box.round(1), flush=True)
    ts = [
        t
        for t in f.findobj(Text)
        if t.get_text() and t.get_visible() and t.get_window_extent(r).width > 0
    ]
    bbs = [t.get_window_extent(r) for t in ts]
    for n, b in enumerate(bbs):
        for m in range(n):
            if b.overlaps(bbs[m]):
                print(
                    "check",
                    ts[n].get_text(),
                    ts[m].get_text(),
                    np.round(b.extents),
                    np.round(bbs[m].extents),
                )
    f.savefig(w / f"f{i}.png", dpi=600)
    plt.close(f)


for i, model in enumerate(models, 11):
    H = 1500
    f, add = figset(H)
    for j, pair in enumerate(pairs):
        a = add([342, 1561, 2825][j], 355, 993, 970)
        fam = ls[ls.contrast == pair]
        p = fam[fam.model == model].sort_values("lead")
        h = p.lead.to_numpy()
        np.testing.assert_array_equal(h, np.arange(1, 13))
        limits = (-0.31, 0.40) if j < 2 else (-0.018, 0.029)
        low = min(limits[0], fam[["early_lo", "late_lo"]].min().min() - 0.005)
        high = max(limits[1], fam[["early_hi", "late_hi"]].max().max() + 0.005)
        a.set_ylim(low, high)
        a.set_yticks(
            [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3, 0.4] if j < 2 else [-0.06, -0.04, -0.02, 0, 0.02]
        )
        a.yaxis.set_major_formatter(stylefmt(1 if j < 2 else 2))
        a.grid(axis="y")
        a.axhline(0, color="#728392", lw=0.83, ls="--", zorder=1.8)
        for key, _, c, m, off in seasons:
            v, l, u = [p[key + s].to_numpy() for s in ("", "_lo", "_hi")]
            assert (l >= low).all() and (u <= high).all()
            a.errorbar(
                h + off,
                v,
                yerr=[v - l, u - v],
                fmt=m + "-",
                color=c,
                mfc=c if key == "early" else "white",
                lw=1.04,
                elinewidth=0.88,
                capsize=1.52,
                mew=0.86,
                ms=3.42,
                zorder=3,
            )
        for mask, m, s, face in [
            ((p.p_interaction < 0.05) & (p.p_holm_108 >= 0.05), "D", 4.25, "white"),
            (p.p_holm_108 < 0.05, "*", 7.4, ink),
        ]:
            pos = h[mask]
            a.plot(
                pos,
                [1.033] * len(pos),
                transform=a.get_xaxis_transform(),
                marker=m,
                ms=s,
                mfc=face,
                mec=ink,
                linestyle="none",
                clip_on=False,
                zorder=5,
            )
        a.set(xlim=(0.5, 12.5), xticks=[1, 3, 6, 9, 12], xlabel="Lead time (months)")
        if j == 0:
            a.set_ylabel("ΔACC")
        a.text(
            0.5,
            1 + 78 / 970,
            titles[j],
            transform=a.transAxes,
            ha="center",
            va="bottom",
            fontsize=9.42,
            weight="bold",
        )
    hh = handles() + [
        Line2D([], [], label=l, linestyle="none", color=ink, marker=m, mfc=fc, ms=s)
        for l, m, fc, s in [
            ("Raw p < 0.05 only", "D", "white", 4.45),
            ("Holm p < 0.05", "*", ink, 7.7),
        ]
    ]
    f.legend(
        handles=hh,
        ncol=4,
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.51, 10 / H),
        handlelength=1.6,
        columnspacing=1.25,
        handletextpad=0.43,
        borderpad=0.12,
        borderaxespad=0,
        fontsize=8.75,
    )
    export(f, i)
H = 2300
f, add = figset(H)
y = np.array([2, 1, 0])
for j, model in enumerate(models):
    left = 427 + 1168 * j
    sub = aa[aa.model == model].set_index("target").loc[["N", "R", "RR"]]
    a = add(left, 1263, 1045, 767)
    b = add(left, 365, 1045, 601)
    a.set_title(model, fontsize=10.4, pad=4)
    for ax, k, off, col, marker in [
        (a, "early", 0.16, blue, "o"),
        (a, "late", -0.16, orange, "s"),
        (b, "late_minus_early", 0, "#374A59", "D"),
    ]:
        v, l, u = [sub[k + s].to_numpy() for s in ("", "_lo", "_hi")]
        assert l.min() >= -1 and u.max() <= 1
        ax.errorbar(
            v,
            y + off,
            xerr=[v - l, u - v],
            fmt=marker,
            ms=4.35 if ax == a else 4.5,
            color=col,
            mfc="white" if k == "late" else col,
            mew=0.91,
            lw=1.06,
            capsize=2.2,
        )
    a.set(xlim=(-1, 1), xticks=[-0.8, -0.4, 0, 0.4, 0.8], xlabel="ACC")
    b.set(xlim=(-1.05, 1.14), xticks=[-1, -0.5, 0, 0.5], xlabel="ΔACC (late − early)")
    for ax in (a, b):
        ax.set_ylim(-0.53, 2.53)
        ax.set_yticks(y, ["Niño3.4", "rNiño3.4", "rrNiño3.4"])
        ax.tick_params(axis="y", labelleft=j == 0, length=0, pad=2.15, labelsize=9.1)
        ax.tick_params(axis="x", labelsize=8.65)
        ax.xaxis.set_major_formatter(stylefmt(1))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        ax.axvline(0, color="#728392", lw=0.88, ls="--", zorder=1.8)
    for yy, p in zip(y, sub.p_holm_9):
        b.text(
            1.005,
            yy,
            f"{p:.4f}" + ("*" if p < 0.05 else ""),
            transform=b.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.85,
        )
    b.text(
        1.005,
        1.023,
        "Holm p",
        transform=b.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.2,
        weight="bold",
    )
f.legend(
    handles=handles(),
    loc="upper center",
    bbox_to_anchor=(0.542, 0.988),
    ncol=2,
    borderpad=0.08,
    borderaxespad=0,
    handletextpad=0.55,
    handlelength=1.7,
    columnspacing=2.2,
    frameon=False,
    fontsize=9.1,
)
f.text(
    0.52,
    17 / H,
    "95% confidence intervals       * Holm-adjusted p < 0.05 across nine tests",
    ha="center",
    va="bottom",
    fontsize=8.65,
)
export(f, 14)
