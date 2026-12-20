"""Lead-wise accuracy, input sensitivity and nonoverlapping-period contrasts."""

from pathlib import Path
import os
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
OUT.mkdir(exist_ok=True, parents=True)
ink = "#152534"
edge = "#52697B"
models = ["MLP", "GRU", "Persistence"]
tests = [("1981-2025", "1981–2025", "-"), ("2011-2025", "2011–2025", (0, (5, 2.4)))]
targets = [
    ("N", "Niño3.4", "#135DCF", "^"),
    ("R", "rNiño3.4", "#CB420C", "o"),
    ("RR", "rrNiño3.4", "#007C65", "D"),
]
periods = [("early", "1981–2010", "#2464A4", "o"), ("late", "2011–2025", "#C35113", "s")]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": ink,
        "axes.edgecolor": edge,
        "axes.linewidth": 0.68,
        "axes.labelcolor": ink,
        "axes.labelsize": 9.55,
        "axes.labelpad": 2,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.axisbelow": True,
        "axes.titlecolor": ink,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "xtick.color": ink,
        "ytick.color": ink,
        "xtick.labelsize": 8.75,
        "ytick.labelsize": 8.75,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.64,
        "ytick.major.width": 0.64,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.8,
    }
)


def new(height):
    fig = plt.figure(figsize=(6.5, (height + 0.04) / 600), dpi=600)

    def add(x, y, width, h):
        return fig.add_axes([x / 3900, y / height, width / 3900, h / height])

    return fig, add


def save(fig, i):
    fig.canvas.draw()
    a, b, c, d = fig.get_tightbbox(fig.canvas.get_renderer()).extents * 600
    print(i, np.round([a, b, c, d]))
    assert min(a, b) >= 0 and c <= 3900 and d <= fig.bbox.height
    fig.savefig(OUT / f"f{i}.png", dpi=600)
    plt.close(fig)


def accuracy():
    df = (
        pd.read_csv(DATA / "Fig2_three_models_ACC_RMSE.csv")
        .set_index(["model", "test", "target", "lead"], verify_integrity=True)
        .sort_index()
    )
    assert len(df) == 216
    fig, add = new(2770)
    for row, model in enumerate(models):
        for col, metric in enumerate(["ACC", "RMSE"]):
            ax = add(328 + 1946 * col, 216 + (2 - row) * 813, 1589, 659)
            for k, (test, _, ls) in enumerate(tests):
                for t, (target, _, color, m) in enumerate(targets):
                    g = df.loc[(model, test, target)]
                    np.testing.assert_array_equal(g.index, np.arange(1, 13))
                    # Stagger symbols only. Lines retain all 12 forecast leads.
                    ax.plot(g.index, g[metric], color=color, ls=ls, lw=1.24)
                    ix = np.arange((t + k) % 3, 12, 3)
                    ax.plot(
                        g.index[ix],
                        g[metric].iloc[ix],
                        ls="none",
                        marker=m,
                        ms=4.35,
                        mec=color,
                        mew=0.94,
                        mfc="white" if k else color,
                        zorder=4,
                    )
            ax.set_title(f"({chr(97+2*row+col)})  {model}", loc="left", pad=3)
            ax.set(
                xlim=(0.7, 12.3),
                ylim=(0, 1.42) if col else (-0.15, 1.05),
                ylabel="RMSE (°C)" if col else "ACC",
                xticks=range(1, 13),
                yticks=[0, 0.5, 1],
            )
            ax.tick_params(labelbottom=row == 2)
            ax.grid(axis="y", lw=0.5, color="#DDE6EB")
            if row == 2:
                ax.set_xlabel("Lead time (months)")
    handles = [
        Line2D([], [], marker=m, color=c, label=name, ms=5, ls="none") for _, name, c, m in targets
    ]
    handles.extend(
        Line2D(
            [],
            [],
            marker="o",
            color=ink,
            mfc="white" if k else ink,
            ms=4.15,
            ls=ls,
            lw=1.2,
            label=label,
        )
        for k, (_, label, ls) in enumerate(tests)
    )
    fig.legend(
        handles=handles,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 1),
        frameon=False,
        fontsize=9.25,
        borderaxespad=0.07,
        borderpad=0.28,
        handletextpad=0.38,
        handlelength=1.8,
        columnspacing=1.1,
    )
    save(fig, 2)


def interval(ax, x, lo, hi, y, color, marker="o", filled=True):
    assert ax.get_xlim()[0] <= lo <= x <= hi <= ax.get_xlim()[1]
    ax.errorbar(
        x,
        y,
        xerr=[[x - lo], [hi - x]],
        capsize=2.1,
        fmt=marker,
        ms=4.9 if filled else 4.45,
        mec=color,
        mew=0.96,
        mfc=color if filled else "white",
        ecolor=color,
        elinewidth=1.13,
    )


def sensitivity():
    df = (
        pd.read_csv(DATA / "input_contrasts.csv")
        .query("metric=='ACC'")
        .set_index(["test", "contrast"], verify_integrity=True)
    )
    rows = [
        ("main", "Pacific SST (main)"),
        ("depth_sst", "Pacific SST (depth control)"),
        ("depth_all", "+ N. Pacific T (50–300 m)"),
        ("global_pac", "Pacific SST (global control)"),
        ("global_sst", "Global SST"),
        ("global_t300", "Global SST + T300"),
    ]
    fig, add = new(1380)
    for j, (test, label, _) in enumerate(tests):
        ax = add(1040 + 1485 * j, 215, 1275, 1020)
        ax.set(
            xlim=(-0.2, 0.2),
            ylim=(5.5, -0.5),
            yticks=range(6),
            yticklabels=[label for _, label in rows],
            xticks=np.arange(-2, 3) / 10,
        )
        ax.tick_params(labelleft=not j)
        ax.set_title(label, pad=4)
        ax.set_xlabel("Mean ΔACC (rNiño3.4 − Niño3.4)", fontsize=9.05)
        ax.axvline(0, ls="--", lw=0.8, color="#8495A3")
        for r, (code, _) in enumerate(rows):
            v = df.loc[(test, code + "_R-N")]
            interval(
                ax,
                v.estimate,
                v.lo,
                v.hi,
                r,
                ["#36445E", "#007C65", "#007C65", "#C35113", "#C35113", "#C35113"][r],
            )
    save(fig, 9)


def forest():
    df = pd.read_csv(DATA / "fixed1980_nonoverlap_contrasts.csv").set_index(
        ["model", "contrast"], verify_integrity=True
    )
    fig, add = new(1910)
    for j, model in enumerate(models):
        left = 271 + j * 1224
        for k in (0, 1):
            ax = add(left, 790 if not k else 244, 834, 788 if not k else 390)
            lim = 0.0125 if k else 0.255
            ax.set(
                xlim=(-lim, lim),
                ylim=(-0.5, 0.5) if k else (-0.5, 1.5),
                yticks=[0] if k else [1, 0],
                yticklabels=["RR−R"] if k else ["R−N", "RR−N"],
            )
            ax.set_xticks(
                [-0.01, 0, 0.01] if k else [-0.2, 0, 0.2],
                ["−0.01", "0", "0.01"] if k else ["−0.20", "0", "0.20"],
            )
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, labelleft=j == 0, pad=3)
            ax.tick_params(axis="x", labelsize=8.45)
            ax.axvline(0, ls="--", lw=0.78, color="#8495A3")
            if not k:
                ax.set_title(f"({chr(97+j)})  {model}", loc="left", pad=5)
                ax.text(
                    1.21,
                    1.055,
                    "$p$",
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=10,
                )
            for pair, y in [("RR-R", 0)] if k else [("R-N", 1), ("RR-N", 0)]:
                g = df.loc[(model, pair)]
                for l, (s, _, color, marker) in enumerate(periods):
                    interval(
                        ax,
                        g[s],
                        g[s + "_lo"],
                        g[s + "_hi"],
                        y + (0.139 if l == 0 else -0.139),
                        color,
                        marker,
                        l == 0,
                    )
                ax.text(
                    1.21,
                    y,
                    f"{g.p_interaction:.4f}",
                    ha="center",
                    va="center",
                    fontsize=8.55,
                    transform=ax.get_yaxis_transform(),
                )
    handles = [
        Line2D([], [], label=name, marker=m, color=c, ms=4.8, mfc="white" if l else c, lw=1.13)
        for l, (_, name, c, m) in enumerate(periods)
    ]
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        frameon=False,
        borderaxespad=0.07,
        borderpad=0.32,
        handletextpad=0.55,
        handlelength=1.85,
        fontsize=9.35,
    )
    fig.text(
        0.5, 0.009, "Mean ΔACC (first index minus second)", ha="center", va="bottom", fontsize=9.55
    )
    save(fig, 10)


if __name__ == "__main__":
    accuracy()
    sensitivity()
    forest()
