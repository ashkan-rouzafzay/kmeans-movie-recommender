"""Matplotlib charts used by app.py (kept separate so they can be tested alone)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# Validated categorical order (colour-blind safe on adjacent pairs).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2 = "#191919", "#666666"
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#d9d9d9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelcolor": INK_2,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def color(c: int) -> str:
    return PALETTE[c % len(PALETTE)]


def marker(c: int) -> str:
    # K > 8: the hues repeat, so the shape tells clusters 8-15 apart.
    return "o" if c < len(PALETTE) else "^"


def _style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _label(ax, x, y, text, **kw):
    ax.annotate(
        text, (x, y), fontsize=kw.pop("fontsize", 8), color=INK,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=AXIS, lw=0.6, alpha=0.92), **kw,
    )


# --------------------------------------------------------------------------
# Step 3: choosing K
# --------------------------------------------------------------------------
def elbow_chart(scores, k_chosen):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(scores["k"], scores["inertia"], color=PALETTE[0], lw=2, marker="o", ms=5)
    row = scores[scores["k"] == k_chosen].iloc[0]
    ax.scatter([k_chosen], [row["inertia"]], s=160, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
    _label(ax, k_chosen, row["inertia"], f"your K = {k_chosen}", xytext=(10, 12), textcoords="offset points")
    ax.set_title("Elbow method: inertia vs K", loc="left")
    ax.set_xlabel("K (number of clusters)")
    ax.set_ylabel("Inertia (lower = tighter clusters)")
    ax.set_xticks(scores["k"])
    _style(ax)
    fig.tight_layout()
    return fig


def silhouette_chart(scores, k_chosen):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(scores["k"], scores["silhouette"], color=PALETTE[0], lw=2, marker="o", ms=5)
    best = scores.loc[scores["silhouette"].idxmax()]
    row = scores[scores["k"] == k_chosen].iloc[0]
    ax.scatter([k_chosen], [row["silhouette"]], s=160, facecolor="none", edgecolor=INK, lw=1.5, zorder=5)
    _label(ax, best["k"], best["silhouette"], f"best: K = {int(best['k'])}", xytext=(-28, 12), textcoords="offset points")
    lo, hi = scores["silhouette"].min(), scores["silhouette"].max()
    ax.set_ylim(lo - (hi - lo) * 0.1, hi + (hi - lo) * 0.2)
    ax.set_title("Silhouette score vs K", loc="left")
    ax.set_xlabel("K (number of clusters)")
    ax.set_ylabel("Silhouette (higher = better separated)")
    ax.set_xticks(scores["k"])
    _style(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Step 4: K-means iterations and final clusters
# --------------------------------------------------------------------------
def cluster_scatter(coords, labels, centers_2d, title, names=None, movie_xy=None, movie_title=None,
                    axis_names=("PCA 1", "PCA 2")):
    k = len(centers_2d)
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    # Draw points in random order so no cluster hides the others just by being drawn last
    order = np.random.RandomState(0).permutation(len(coords))
    for shape in ("o", "^"):
        sel = order[np.array([marker(c) == shape for c in labels[order]])]
        if len(sel):
            ax.scatter(coords[sel, 0], coords[sel, 1], s=4, c=[color(c) for c in labels[sel]], marker=shape,
                       alpha=0.45, linewidths=0, rasterized=True)
    # Centroids: a disc in the cluster colour with the cluster number inside
    for c, (x, y) in enumerate(centers_2d):
        ax.scatter([x], [y], s=300, marker="o", color=color(c), edgecolor="white", linewidth=2, zorder=6)
        ax.text(x, y, str(c), ha="center", va="center", fontsize=8, fontweight="bold",
                color="#0b0b0b" if color(c) == "#f2a600" else "white", zorder=7)
    if movie_xy is not None:
        ax.scatter([movie_xy[0]], [movie_xy[1]], s=320, marker="*", color=INK, edgecolor="white", lw=1.2, zorder=8)
        _label(ax, movie_xy[0], movie_xy[1], movie_title, xytext=(10, -16), textcoords="offset points", fontsize=9)

    handles = [Line2D([], [], ls="", marker=marker(c), color=color(c), ms=7,
                      label=f"{c} · {names[c]}" if names is not None else f"Cluster {c}") for c in range(k)]
    handles.append(Line2D([], [], ls="", marker="o", color=INK_2, ms=11, mec="white", label="centroid (number = cluster)"))
    if movie_xy is not None:
        handles.append(Line2D([], [], ls="", marker="*", color=INK, ms=12, label="your movie"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=8)
    ax.set_title(title, loc="left")
    ax.set_xlabel(axis_names[0])
    ax.set_ylabel(axis_names[1])
    _style(ax, grid_axis="both")
    fig.tight_layout()
    return fig


def inertia_by_iteration(inertia, current):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    it = np.arange(1, len(inertia) + 1)
    ax.plot(it, inertia, color=PALETTE[0], lw=2)
    ax.scatter([current], [inertia[current - 1]], s=60, color=PALETTE[0], edgecolor="white", lw=1.5, zorder=5)
    right = current > len(inertia) / 2
    _label(ax, current, inertia[current - 1], f"iteration {current}", xytext=(-70 if right else 8, 10),
           textcoords="offset points")
    ax.set_title("Inertia after each iteration", loc="left")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Inertia")
    _style(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Step 5: the decision
# --------------------------------------------------------------------------
def distance_bars(dist_table, names, best):
    d = dist_table.sort_values("distance", ascending=False)
    fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(d) + 1.0))
    cols = [color(c) if c == best else MUTED for c in d["cluster"]]
    ax.barh([f"{c} · {names[c]}" for c in d["cluster"]], d["distance"], color=cols, height=0.62)
    for i, (c, v) in enumerate(zip(d["cluster"], d["distance"])):
        ax.text(v + d["distance"].max() * 0.01, i, f"{v:.2f}" + ("  ← nearest" if c == best else ""),
                va="center", fontsize=8, color=INK, fontweight="bold" if c == best else "normal")
    ax.set_xlim(0, d["distance"].max() * 1.22)
    ax.set_title("Distance from your movie to each centroid", loc="left")
    ax.set_xlabel("Euclidean distance (smaller = more similar)")
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return fig


def feature_pull(breakdown, best, second, top=10):
    b = breakdown.head(top).copy()
    b["pull"] = b[f"gap² to {second}"] - b[f"gap² to {best}"]
    b = b.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.0, 0.36 * len(b) + 1.2))
    cols = [color(best) if v > 0 else color(second) for v in b["pull"]]
    ax.barh(b["feature"], b["pull"], color=cols, height=0.62)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_title(f"Why cluster {best} and not cluster {second}?", loc="left")
    ax.set_xlabel(f"gap² to {second} − gap² to {best}   (positive = closer to cluster {best})")
    ax.legend(handles=[Patch(color=color(best), label=f"favours cluster {best}"),
                       Patch(color=color(second), label=f"favours cluster {second}")],
              loc="lower right", frameon=False, fontsize=8)
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Step 6: recommendations
# --------------------------------------------------------------------------
def recommendation_distances(recs, cluster, typical):
    """Exact ranking used for the recommendations, with the cluster's typical distance for reference."""
    r = recs.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.34 * len(r) + 1.3))
    names = [f"{len(r) - i}. {t} ({y})" for i, (t, y) in enumerate(zip(r["title"], r["year"]))]
    ax.barh(names, r["distance"], color=color(cluster), height=0.62)
    for i, v in enumerate(r["distance"]):
        ax.text(v + typical * 0.01, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
    ax.axvline(typical, color=INK_2, lw=1)
    ax.text(typical, len(r) - 0.4, f"typical movie in cluster {cluster}: {typical:.2f} ", fontsize=8,
            color=INK_2, va="bottom", ha="right")
    ax.set_xlim(0, typical * 1.35)
    ax.set_ylim(-0.6, len(r) + 0.3)
    ax.set_title("Distance from your movie to each recommendation", loc="left")
    ax.set_xlabel("Euclidean distance (smaller = more similar)")
    _style(ax, grid_axis="x")
    fig.tight_layout()
    return fig
