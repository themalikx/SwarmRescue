"""Draw the mission map with matplotlib (used by the CLI and the dashboard)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

from ..mission.state import MissionState  # noqa: E402

DRONE_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
STATUS_STYLE = {
    "new": dict(marker="o", facecolor="none", edgecolor="#888888"),
    "checked": dict(marker="o", facecolor="#f2a600", edgecolor="#8a5d00"),
    "awaiting_human": dict(marker="D", facecolor="#ec4647", edgecolor="#7a1010"),
    "approved": dict(marker="*", facecolor="#00b894", edgecolor="#005a48"),
    "dismissed": dict(marker="x", facecolor="#999999", edgecolor="#999999"),
}


def draw_map(state: MissionState, show_truth: bool = False, figsize=(7.2, 7.2), show_prob: bool = True,
             show_dismissed: bool = True, show_routes: bool = True):
    sim, w = state.sim, state.sim.world
    ext = w.extent_m
    fig, ax = plt.subplots(figsize=figsize)
    extent = (0, ext, ext, 0)          # row 0 at the top

    if w.basemap is not None:          # real place: the OpenStreetMap picture is the background
        ax.imshow(w.basemap, extent=extent, interpolation="bilinear")
    else:
        ax.imshow(w.canopy, cmap=ListedColormap(["#eef3e6", "#d6e5c6", "#b9d3a4", "#9cbf86"]), extent=extent,
                  vmin=0, vmax=1, interpolation="nearest")
    if show_prob and state.prob is not None:
        ax.contour(np.linspace(0, ext, w.size), np.linspace(0, ext, w.size), state.prob,
                   levels=4, colors="#6a4ce2", linewidths=0.7, alpha=0.6)
    if w.basemap is None:
        feat = np.zeros((w.size, w.size, 4))
        feat[w.trails] = (0.55, 0.45, 0.3, 0.8)
        feat[w.streams] = (0.25, 0.45, 0.75, 0.8)
        feat[w.water] = (0.25, 0.45, 0.75, 0.5)
        ax.imshow(feat, extent=extent, interpolation="nearest")
    shade = np.zeros((w.size, w.size, 4))
    shade[sim.searched] = (0.15, 0.15, 0.15, 0.35)
    ax.imshow(shade, extent=extent, interpolation="nearest")

    hx, hy = w.home
    ax.scatter([hx], [hy], marker="s", s=120, c="#191919", zorder=5)
    ax.annotate("base", (hx, hy), xytext=(6, -12), textcoords="offset points", fontsize=8)
    lx, ly = w.cell_center(w.last_seen)
    ax.scatter([lx], [ly], marker="P", s=140, c="#6a4ce2", edgecolors="white", zorder=5)
    ax.annotate("last seen", (lx, ly), xytext=(6, 6), textcoords="offset points", fontsize=8, color="#4a2cc2")

    for rec in state.sightings.values():
        if rec.status == "dismissed" and not show_dismissed:
            continue
        st = STATUS_STYLE[rec.status]
        ax.scatter([rec.s.x], [rec.s.y], s=90 if rec.status in ("approved", "awaiting_human") else 30,
                   marker=st["marker"], facecolors=st["facecolor"],
                   edgecolors=st["edgecolor"] if st["marker"] != "x" else None,
                   c=st["facecolor"] if st["marker"] == "x" else None, zorder=6, linewidths=1)
        if rec.status in ("awaiting_human", "approved"):    # same number as on the review card
            ax.annotate(f"#{rec.s.sid}", (rec.s.x, rec.s.y), xytext=(-6, 7), textcoords="offset points",
                        fontsize=8, weight="bold", color="#7a1010" if rec.status == "awaiting_human" else "#005a48",
                        ha="right", zorder=9,
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.8, lw=0))

    for did, sid in state.watchers.items():          # drones circling over a sighting
        rec = state.sightings.get(sid)
        if rec is not None:
            ax.add_patch(plt.Circle((rec.s.x, rec.s.y), 45, fill=False, ls=":", lw=1.2,
                                    color=DRONE_COLORS[did % len(DRONE_COLORS)], zorder=6))

    for d in sim.drones.values():
        col = DRONE_COLORS[d.did % len(DRONE_COLORS)]
        if show_routes and d.waypoints:
            pts = [(d.x, d.y), *list(d.waypoints)[:40]]
            ax.plot(*zip(*pts), color=col, lw=0.8, alpha=0.5, zorder=4)
        ax.scatter([d.x], [d.y], marker="^", s=110, c=col, edgecolors="white", linewidths=1.2, zorder=7)
        ax.annotate(f"D{d.did} {d.battery:.0%}", (d.x, d.y), xytext=(7, 4), textcoords="offset points",
                    fontsize=7.5, color=col, weight="bold")

    if show_truth:
        for v in w.victims:
            ax.scatter([v.x], [v.y], marker="o", s=160, facecolors="none", edgecolors="#ec4647",
                       linewidths=1.5, linestyle="--", zorder=8)

    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="^", ls="", color="#555", label="drone (battery)"),
               Line2D([], [], marker="o", ls="", mfc="#f2a600", mec="#8a5d00", label="sighting, checked"),
               Line2D([], [], marker="D", ls="", mfc="#ec4647", mec="#7a1010", label="awaiting human"),
               Line2D([], [], marker="*", ls="", mfc="#00b894", mec="#005a48", ms=11, label="approved"),
               *([Line2D([], [], color="#6a4ce2", lw=0.8, label="probability contours")] if show_prob else [])]
    ax.legend(handles=handles, loc="lower right", fontsize=7, framealpha=0.85)
    if w.basemap is not None:
        from ..geo.tiles import ATTRIBUTION
        ax.text(0.995, 0.995, ATTRIBUTION, transform=ax.transAxes, fontsize=6.5, color="#333", ha="right", va="top",
                bbox=dict(facecolor="white", alpha=0.7, lw=0, pad=1.5), zorder=9)
    ax.set_xlim(0, ext)
    ax.set_ylim(ext, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    place = f"{w.place[:40]}   " if w.place else ""
    ax.set_title(f"{place}t = {state.t / 60:.1f} min   coverage {sim.coverage:.0%}   sightings {len(state.sightings)}",
                 fontsize=10, loc="left")
    fig.tight_layout()
    return fig
