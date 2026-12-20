"""Pacific saliency differences, window comparisons and validation-selected windows."""

from pathlib import Path
import cartopy
import numpy as np, pandas as pd
import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.ticker import FormatStrFormatter
import cartopy.crs as ccrs
import cartopy.feature as cf
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
w = Path(os.environ.get("ENSO_FIGURE_DIR", ROOT / "figures"))
w.mkdir(exist_ok=True, parents=True)
d = DATA
cartopy.config["data_dir"] = DATA
ink = "#152534"
edge = "#52697B"
W = 3900
periods = ["1981–2025", "2011–2025", "2021–2025"]
targets = ["N", "R", "RR"]
names = ["Niño3.4", "rNiño3.4", "rrNiño3.4"]
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.labelsize": 9.5,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.titlecolor": ink,
        "axes.linewidth": 0.68,
        "axes.edgecolor": edge,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.unicode_minus": False,
        "xtick.labelsize": 8.75,
        "ytick.labelsize": 8.5,
        "xtick.major.pad": 1.8,
        "ytick.major.pad": 1.75,
        "xtick.major.size": 2.3,
        "ytick.major.size": 2.3,
        "xtick.major.width": 0.64,
        "ytick.major.width": 0.64,
        "axes.labelpad": 2.0,
        "axes.axisbelow": True,
        "savefig.facecolor": "white",
    }
)


def setup(H):
    f = plt.figure(figsize=(6.5, (H + 0.04) / 600), dpi=600)

    def add(x, y, dx, dy, **kw):
        return f.add_axes([x / W, y / H, dx / W, dy / H], **kw)

    return f, add


def save(f, i):
    f.canvas.draw()
    ren = f.canvas.get_renderer()
    a = f.get_tightbbox(ren).extents * 600
    print(i, "bounds", a.round(1))
    ts = [
        t
        for t in f.findobj(Text)
        if t.get_visible() and t.get_text() and t.get_window_extent(ren).width > 0
    ]
    boxes = [t.get_window_extent(ren) for t in ts]
    for n, b in enumerate(boxes):
        for k in range(n):
            if b.overlaps(boxes[k]):
                print(
                    "overlap",
                    ts[n].get_text(),
                    ts[k].get_text(),
                    np.round(b.extents),
                    np.round(boxes[k].extents),
                )
    f.savefig(w / f"f{i}.png", dpi=600)
    plt.close(f)


def map15():
    s = pd.read_csv(d / "saliency.csv")
    assert len(s) == 6 * 478 and s.R_minus_N.notna().all()
    values = s.set_index(["test", "lead", "bin_code", "lat", "lon"]).R_minus_N
    cells = pd.read_csv(DATA / "pacific_cells.csv")
    limit = np.ceil(s.R_minus_N.abs().max() * 10) / 10
    assert limit == 0.5
    cmap = LinearSegmentedColormap.from_list(
        "change", ["#1872e1", "#64cff2", "#fffefa", "#ffb84f", "#f3414a"], N=257
    )
    norm = Normalize(-limit, limit)
    H = 2000
    f, add = setup(H)
    pc = ccrs.PlateCarree(central_longitude=180)
    lon, lat = np.arange(90, 303, 2), np.arange(-56, 71, 2)
    for i, test in enumerate(periods[:2]):
        for j, h in enumerate([3, 6, 12]):
            ax = add(372 + j * 1153, 454 + (1 - i) * 736, 1101, 1101 * 0.615, projection=pc)
            p = (
                values.xs((test.replace("–", "-"), h), level=("test", "lead"))
                .droplevel(["lat", "lon"])
                .rename("value")
            )
            assert len(p) == 478
            pts = cells.join(p, on="bin_code", validate="many_to_one")
            assert pts.value.notna().all()
            mat = pts.pivot(index="lat", columns="lon", values="value").reindex(
                index=lat, columns=lon
            )
            im = ax.pcolormesh(
                lon - 180, lat, mat, shading="nearest", cmap=cmap, norm=norm, transform=pc
            )
            ax.add_feature(
                cf.LAND.with_scale("110m"), facecolor="#dedfdd", edgecolor="none", zorder=2
            )
            ax.coastlines("110m", color="#858987", lw=0.25)
            ax.add_patch(
                Rectangle(
                    (10, -5),
                    50,
                    10,
                    transform=pc,
                    fill=False,
                    ec="#50585b",
                    lw=0.72,
                    ls="--",
                    zorder=3,
                )
            )
            ax.set_extent([-85, 115, -54, 69], crs=pc)
            ax.set_xticks([-60, 0, 60, 100], crs=pc)
            ax.set_xticklabels(["120°E", "180°", "120°W", "80°W"])
            ax.set_yticks([-30, 0, 30, 60], crs=pc)
            ax.set_yticklabels(["30°S", "0°", "30°N", "60°N"])
            ax.tick_params(axis="x", labelbottom=i == 1, labelsize=8.25)
            if i:
                for lab, dx in zip(ax.get_xticklabels(), [0, -0.35, -0.95, 1.05]):
                    lab.set_transform(
                        lab.get_transform()
                        + mpl.transforms.ScaledTranslation(dx / 72, 0, f.dpi_scale_trans)
                    )
            ax.tick_params(axis="y", labelleft=j == 0, labelsize=8.55)
            if i == 0:
                ax.set_title(f"{h}-month lead", fontsize=10.25, pad=3.5)
            if j == 0:
                ax.set_ylabel(test, fontsize=9.5, labelpad=2.5)
    bar = f.colorbar(
        im,
        cax=add(525, 236, 2850, 65),
        orientation="horizontal",
        ticks=np.linspace(-limit, limit, 11),
        format="%.1f",
    )
    bar.ax.tick_params(labelsize=8.8)
    bar.set_label("Difference in normalized sensitivity", fontsize=9.55, labelpad=2.0)
    save(f, 15)


def windows16():
    s = pd.read_csv(d / "three_target_windows/window_lead_scores.csv")
    assert len(s) == 2592
    low = min(-0.4, np.floor(s.ACC.min() * 5) / 5)
    assert low == -0.4
    norm = Normalize(low, 1)
    colors = [
        "#12518d",
        "#79bbdc",
        "#f6faf7",
        "#ffedb2",
        "#fdc873",
        "#f68a49",
        "#c83f37",
        "#801a42",
    ]
    cm = LinearSegmentedColormap.from_list(
        "skill", list(zip(norm([low, low / 2, 0, 0.2, 0.4, 0.6, 0.8, 1.0]), colors)), N=256
    )
    H = 3200
    f, add = setup(H)
    wins = 0
    for i, t in enumerate(targets):
        for j, test in enumerate(periods):
            ax = add(368 + j * 1171, 429 + (2 - i) * 903, 1107, 842)
            g = s[(s.test == test.replace("–", "-")) & (s.target == t)]
            mat = g.pivot(index="window", columns="lead", values="ACC").loc[1:12, 1:24].to_numpy()
            assert np.isfinite(mat).all() and mat.shape == (12, 24)
            im = ax.pcolormesh(
                np.arange(0.5, 25),
                np.arange(0.5, 13),
                mat,
                cmap=cm,
                norm=norm,
                edgecolors=(1, 1, 1, 0.22),
                linewidth=0.15,
            )
            y, x = np.where(mat == mat.max(axis=0)[None, :])
            wins += len(x)
            assert set(x) == set(range(24))
            ax.scatter(x + 1, y + 1, s=10.4, marker="D", c=ink, edgecolors="white", linewidths=0.48)
            ax.set(
                xlim=(0.5, 24.5),
                ylim=(12.5, 0.5),
                yticks=np.arange(1, 13),
                xticks=[1, 4, 8, 12, 16, 20, 24],
            )
            ax.tick_params(axis="y", labelsize=8.45, labelleft=j == 0, length=2.1)
            ax.tick_params(axis="x", labelsize=8.7, labelbottom=i == 2, length=2.1)
            if i == 0:
                ax.set_title(test, fontsize=10.25, pad=3.6)
            if j == 0:
                ax.set_ylabel(
                    names[i] + "\nWindow (months)", fontsize=9.25, linespacing=1.01, labelpad=2.5
                )
            if i == 2:
                ax.set_xlabel("Lead time (months)")
    bar = f.colorbar(
        im,
        cax=add(362, 138, 1972, 72),
        orientation="horizontal",
        ticks=np.arange(low, 1.01, 0.2),
        format="%.1f",
    )
    bar.ax.tick_params(labelsize=8.7)
    marker = Line2D([], [], ls="none", marker="D", ms=4.9, color=ink)
    f.legend(
        [marker],
        ["Highest ACC at each lead"],
        loc="center",
        bbox_to_anchor=(0.807, 133 / H),
        frameon=False,
        fontsize=8.95,
        handlelength=1.07,
        handletextpad=0.45,
        borderpad=0,
    )
    print("diamonds", wins)
    save(f, 16)


def validation17():
    s = pd.read_csv(d / "validation_windows/test_leads_Holm24.csv")
    assert len(s) == 216
    np.testing.assert_allclose(s.selected_ACC - s.fixed12_ACC, s.delta_ACC, atol=1e-12)
    H = 2760
    f, add = setup(H)
    lo = s.CI95_low.min()
    hi = s.CI95_high.max()
    ylim = (lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    stars = 0
    for i, t in enumerate(targets):
        for j, test in enumerate(periods):
            ax = add(445 + j * 1138, 372 + 771 * (2 - i), 1080, 720)
            g = s[(s.test == test) & (s.target == t)].sort_values("lead")
            x, v, l, u = [g[k].to_numpy() for k in ("lead", "delta_ACC", "CI95_low", "CI95_high")]
            np.testing.assert_array_equal(x, np.arange(1, 25))
            mask = (l > 0) | (u < 0)
            sig = g.p_holm24.to_numpy() <= 0.05
            np.testing.assert_array_equal(sig, g.holm_significant.to_numpy())
            stars += sig.sum()
            ax.axhline(0, color="#727a85", lw=0.70)
            ax.vlines(x, l, u, color="#5387a4", lw=0.92)
            ax.scatter(x, v, s=11, facecolor="white", edgecolor="#225f7d", lw=0.79, zorder=3)
            ax.scatter(x[mask], v[mask], s=11, color="#225f7d", lw=0.75, zorder=4)
            ax.scatter(
                x[sig],
                v[sig],
                s=66,
                marker="*",
                c="#b43b21",
                edgecolors="white",
                linewidths=0.4,
                zorder=5,
            )
            ax.set(
                xlim=(0.4, 24.6),
                ylim=ylim,
                xticks=[1, 4, 8, 12, 16, 20, 24],
                yticks=[-0.75, -0.5, -0.25, 0, 0.25, 0.5],
            )
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(axis="x", labelbottom=i == 2, length=2)
            ax.tick_params(axis="y", labelleft=j == 0, length=2)
            if i == 0:
                ax.set_title(test, fontsize=10.25, pad=3.75)
            if j == 0:
                ax.set_ylabel(names[i] + "\nΔACC", fontsize=9.25, linespacing=1.02, labelpad=2.2)
            if i == 2:
                ax.set_xlabel("Lead time (months)")
    print("stars", stars, ylim)
    assert stars == 11
    hh = [
        Line2D([], [], ls="none", marker=m, mec=c, mfc=fc, ms=sz, markeredgewidth=0.88)
        for m, c, fc, sz in [
            ("o", "#225f7d", "white", 4.4),
            ("o", "#225f7d", "#225f7d", 4.4),
            ("*", "#b43b21", "#b43b21", 8.4),
        ]
    ]
    f.legend(
        hh,
        ["95% CI includes zero", "95% CI excludes zero", "Holm-adjusted p ≤ 0.05"],
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.006),
        handlelength=1.14,
        handletextpad=0.45,
        columnspacing=1.32,
        fontsize=8.8,
        borderpad=0.06,
        borderaxespad=0,
        frameon=False,
    )
    save(f, 17)


if __name__ == "__main__":
    map15()
    windows16()
    validation17()
