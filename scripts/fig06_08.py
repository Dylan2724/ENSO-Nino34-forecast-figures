"""Plot paired target differences in monthly ACC using archived, unrounded scores."""

from pathlib import Path
import matplotlib as mpl

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
w = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
w.mkdir(exist_ok=True, parents=True)


def polish(f):
    width, height = 3900, 2517
    scale = f.get_figwidth() * 600 / width
    ink = "#152534"

    def font(t, pt, bold=False):
        t.set_fontfamily("DejaVu Sans")
        t.set_fontsize(pt * scale)
        t.set_color(ink)
        t.set_fontweight("bold" if bold else "normal")

    def axes(a, xt, yt):
        for t in a.get_xticklabels():
            font(t, xt)
        for t in a.get_yticklabels():
            font(t, yt)
        for t in [a.xaxis.label, a.yaxis.label]:
            font(t, 9.55)
        for s in a.spines.values():
            s.set_color("#52697B")
            s.set_linewidth(0.68 * scale)
        a.tick_params(colors=ink, width=0.64 * scale, length=2.35 * scale, pad=1.85 * scale)

    for t in list(f.texts):
        if t is not f._suptitle:
            t.remove()
    for j, a in enumerate(f.axes[:6]):
        left = 429 + (j % 3) * 1173
        a.set_position(
            [left / width, (1445 if j < 3 else 545) / height, 1033 / width, 732 / height]
        )
        axes(a, 9.0, 8.28)
        a.xaxis.labelpad = 2.8
        a.yaxis.labelpad = 2.5
        first = a._left_title.get_text().split("\n")[0]
        a._left_title.set_text("")
        font(
            a.text(0.5, 1 + 29 / 732, first, va="bottom", ha="center", transform=a.transAxes),
            9.6,
            True,
        )
        for t in a.texts:
            if "ΔACC" in t.get_text():
                font(t, 10.7, True)
    for j, a in enumerate(f.axes[-2:]):
        a.set_position(
            [[0.116, 245 / height, 0.506, 65 / height], [0.673, 245 / height, 0.297, 65 / height]][
                j
            ]
        )
        a.set_xticks([-0.35, -0.25, -0.15, 0, 0.15, 0.25, 0.35] if not j else [-0.02, 0, 0.02])
        axes(a, 8.65, 8.65)
    font(
        f.text(
            0.5,
            12 / height,
            "◇  Largest absolute ΔACC      ●  Paired test, unadjusted p < 0.05      Warmer colours favour the first index",
            ha="center",
            va="bottom",
        ),
        8.50,
    )
    return width, height


MONTH = np.arange(1, 13)
LABELS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
PAIRS = [
    ("R", "N", "rNiño3.4 − Niño3.4"),
    ("RR", "N", "rrNiño3.4 − Niño3.4"),
    ("RR", "R", "rrNiño3.4 − rNiño3.4"),
]
TESTS = ["1981-2025", "2011-2025"]
MODELS = {"MLP": "MLP", "GRU": "GRU", "Persistence": "Persistence"}
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.unicode_minus": False})
raw = pd.read_csv(DATA / "monthly_skill.csv")
assert len(raw) == 2592 and raw.n_years.eq(raw.test.map(dict(zip(TESTS, (45, 15))))).all()
scores = raw.pivot(index=["model", "test", "origin_month", "lead"], columns="target", values="ACC")
check = (
    pd.read_csv(DATA / "Fig3_within_model_index_differences.csv")
    .set_index(scores.index.names)
    .reindex(scores.index)
)
for a, b, _ in PAIRS:
    np.testing.assert_allclose(scores[a] - scores[b], check[f"{a}-{b}"], atol=2e-15)
dense = np.linspace(1, 12, 221)
tests = (
    pd.read_csv(DATA / "Fig4_paired_tests.csv")
    .set_index(["model", "test", "contrast", "origin_month", "lead"])
    .sort_index()
)
for idx, model in enumerate(MODELS, 6):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.1), sharex=True, sharey=True)
    for i, test in enumerate(TESTS):
        g = scores.loc[(model, test)]
        for j, (a, b, title) in enumerate(PAIRS):
            ax = axes[i, j]
            arr = (g[a] - g[b]).unstack("lead").loc[MONTH, MONTH].to_numpy()
            assert np.isfinite(arr).all()
            lo = max(
                0.02 if j == 2 else 0.35, np.ceil(np.abs(scores[a] - scores[b]).max() * 100) / 100
            )
            bounds = np.linspace(-lo, lo, 17 if j == 2 else 15)
            cmap = LinearSegmentedColormap.from_list(
                "target_diff",
                ["#164b99", "#56a6cf", "#e0f1f7", "#ffffff", "#fde8bb", "#ed9748", "#ad331d"],
                N=256,
            )
            norm = BoundaryNorm(bounds, cmap.N)
            neutral = model == "Persistence" and j == 2
            if neutral:
                assert np.max(np.abs(arr)) < 2e-9
                field = np.zeros((len(dense), len(dense)))
            else:
                field = PchipInterpolator(
                    MONTH, PchipInterpolator(MONTH, arr, axis=1)(dense), axis=0
                )(dense)
                np.testing.assert_allclose(field[::20, ::20], arr, atol=1e-12)
            # Use a white band around zero in both palettes.
            bounds = bounds[np.abs(bounds) > lo * 1e-6]
            norm = BoundaryNorm(bounds, cmap.N)
            im = ax.contourf(dense, dense, field, levels=bounds, cmap=cmap, norm=norm)
            if not neutral:
                levels = [v for v in bounds if field.min() < v < field.max()]
                if levels:
                    ax.contour(
                        dense,
                        dense,
                        field,
                        levels=levels,
                        colors="#535253",
                        linewidths=0.63,
                        linestyles=["--" if v < 0 else "-" for v in levels],
                    )
                y, x = np.unravel_index(np.abs(arr).argmax(), arr.shape)
                ax.plot(
                    x + 1,
                    y + 1,
                    marker="D",
                    ms=9,
                    mfc="white",
                    mec="#101010",
                    mew=1.5,
                    clip_on=False,
                    zorder=5,
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "ΔACC = 0",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#555",
                )
            panel = tests.loc[(model, test, f"{a}-{b}")]
            np.testing.assert_allclose(panel.delta_ACC.to_numpy().reshape(12, 12), arr, atol=2e-9)
            sig = panel[panel.p_point < 0.05].reset_index()
            ax.scatter(
                sig.lead,
                sig.origin_month,
                s=17,
                color="#171717",
                edgecolor="white",
                linewidth=0.35,
                clip_on=False,
                zorder=7,
            )
            ax.set_title(f"({chr(97+3*i+j)}) {title}", fontsize=10.3, loc="left", linespacing=1.5)
            ax.set(
                xlim=(1, 12),
                ylim=(12, 1),
                xticks=[1, 3, 6, 9, 12],
                yticks=MONTH,
                yticklabels=LABELS,
            )
            ax.tick_params(labelsize=8.5, length=2)
            if j == 0:
                ax.set_ylabel(test.replace("-", "–") + "\nInitial month")
            if i == 1:
                ax.set_xlabel("Lead time (months)")
            if i == 0 and j == 0:
                main_scale = im
            if i == 0 and j == 2:
                small_scale = im
    fig.colorbar(
        main_scale,
        cax=fig.add_axes([0.145, 0.084, 0.445, 0.022]),
        orientation="horizontal",
        ticks=[-0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.35],
        format="%.2f",
    )
    fig.colorbar(
        small_scale,
        cax=fig.add_axes([0.692, 0.084, 0.267, 0.022]),
        orientation="horizontal",
        ticks=[-0.02, -0.01, 0.01, 0.02],
        format="%.2f",
    )
    # Convert native layout coordinates to a 6.5-inch raster at 600 dpi.
    width, height = polish(fig)
    dpi = width / fig.get_figwidth()
    fig.set_size_inches((width + 0.03) / dpi, (height + 0.03) / dpi)
    bounds = mpl.transforms.Bbox.from_bounds(
        0, 0, (width + 0.03) / dpi, (height - 207 + 0.03) / dpi
    )
    fig.savefig(w / f"f{idx}.png", dpi=dpi, bbox_inches=bounds, pil_kwargs={"dpi": (600, 600)})
    plt.close(fig)
