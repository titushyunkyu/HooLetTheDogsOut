r"""
All points vs. moving points, side by side, from compensate.py's output -
either as one static picture, or as an animation one radar frame at a time.

  Left : every point, ground-fixed (x_w, y_w)       - walls + movers
  Right: only the moving points (is_mover)          - walls removed
  Below: points per frame over time (all vs. moving), with a cursor when animating
Both top-down panels use the same axes and the same colour scale (compensated
doppler: blue = approaching, red = receding, grey = ~still), and show where the
radar was (triangle) and its path.

Needs plot_compensation.py in the same folder (it reuses its look and its fast
video writer).

Usage (Windows, from the repo root):
  A session name works instead of the CSV path (see sessions.py), e.g.
    .\.venv\Scripts\python.exe .\test_compensate\plot_movers.py C18R01 --animate
  Static picture (saves movers_plot.png next to the CSV and opens a window):
    .\.venv\Scripts\python.exe .\test_compensate\plot_movers.py .\test_compensate\points_compensated.csv
  Animation:
    .\.venv\Scripts\python.exe .\test_compensate\plot_movers.py .\test_compensate\points_compensated.csv --animate
  Animation saved to a video:
    ... --animate --save .\test_compensate\movers.mp4 --no-show     (needs ffmpeg)
    ... --animate --save .\test_compensate\movers.gif --no-show     (no extra install)

Options
  --min-speed X   moving = |doppler_comp| > X m/s, instead of the is_mover column
                  (is_mover uses compensate.py's MOVER_MIN_SPEED, 0.5 m/s by default)
  --snr-min X     drop points with snr_ti_units below X
  --ego PATH      ego_velocity.csv (default: next to points_compensated.csv)
  --no-show       don't open a window
  Static only:   --last-frames N  frames drawn together (default 0 = the whole recording)
                 --out PATH       output PNG (default movers_plot.png next to the CSV)
  Animation only: --start S --end S --speed X --step N --trail N --save PATH
                 (same meaning as in plot_compensation.py)
  Keys while the animation window is open:
    space = pause / resume,  right / left = next / previous frame (paused),  home = restart
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from matplotlib.colors import TwoSlopeNorm

from plot_compensation import (BLUE, INK, INK_2, GRID, SURFACE, DIVERGING,
                               style, style_colorbar, save_video)

GREY_LINE = "#9a9993"


# =============================================================================
# loading
# =============================================================================
def load(args):
    df = pd.read_csv(args.compensated_csv)
    df = df[df.doppler_comp.notna()]               # frames compensate.py could not handle
    if args.snr_min > 0 and "snr_ti_units" in df.columns:
        df = df[df.snr_ti_units >= args.snr_min]
    # what counts as moving
    if args.min_speed is not None:
        df["moving"] = df.doppler_comp.abs() > args.min_speed
        rule = f"|doppler_comp| > {args.min_speed:g} m/s"
    elif "is_mover" in df.columns:
        df["moving"] = df.is_mover.astype(bool)
        rule = "is_mover"
    else:                                          # output from an older compensate.py
        df["moving"] = ~df.is_static_world.astype(bool)
        rule = "not is_static_world"

    ego_path = args.ego or args.compensated_csv.with_name("ego_velocity.csv")
    ego = pd.read_csv(ego_path) if ego_path.exists() else None
    if ego is None:
        print(f"note: {ego_path} not found - radar position will not be drawn")

    # one row per frame, in time order: time, counts, radar position
    fr = df.groupby("frame_num").agg(ns=("host_monotonic_ns", "first"), n_all=("moving", "size"),
                                     n_mov=("moving", "sum")).sort_values("ns")
    t0 = fr.ns.iloc[0] / 1e9
    fr["t"] = fr.ns / 1e9 - t0
    if ego is not None and {"px_w", "py_w"} <= set(ego.columns):
        pos = ego.set_index("frame")[["px_w", "py_w"]]
        fr = fr.join(pos, how="left").fillna({"px_w": 0.0, "py_w": 0.0})
    else:
        fr["px_w"], fr["py_w"] = 0.0, 0.0
    return df, fr, rule


def limits(df, fr):
    """Equal-aspect limits covering the points and the radar path."""
    x = np.r_[df.x_w.values, fr.px_w.values]
    y = np.r_[df.y_w.values, fr.py_w.values]
    xlo, xhi = np.nanpercentile(x, [0.5, 99.5])
    ylo, yhi = np.nanpercentile(y, [0.5, 99.5])
    pad = 0.5
    return (np.floor(xlo) - pad, np.ceil(xhi) + pad), (min(-0.5, np.floor(ylo) - pad), np.ceil(yhi) + pad)


def colour_norm(df):
    """Shared doppler scale, set by the typical mover (90th percentile, at least 1 m/s)
    rather than the few fastest points, so walking-speed movers get clear colours."""
    d = np.abs(df.doppler_comp[df.moving].values)
    lim = max(1.0, np.nanpercentile(d, 90)) if len(d) else 1.0
    return TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)


def make_figure(plt, df, fr, title):
    fig = plt.figure(figsize=(15, 9), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 1], width_ratios=[1, 1, 0.03],
                          hspace=0.32, wspace=0.12, left=0.06, right=0.94, top=0.9, bottom=0.08)
    ax_all, ax_mov = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax_cnt = fig.add_subplot(gs[1, :2])
    (xl, yl) = limits(df, fr)
    for ax in (ax_all, ax_mov):
        ax.set_xlim(xl)
        ax.set_ylim(yl)
        ax.set_aspect("equal", adjustable="box")

    # points per frame: all vs moving (same unit, one axis)
    ax_cnt.plot(fr.t, fr.n_all, color=GREY_LINE, linewidth=1.2, label="all points")
    ax_cnt.plot(fr.t, fr.n_mov, color=BLUE, linewidth=1.6, label="moving points")
    ax_cnt.set_ylim(0, max(1, fr.n_all.max()) * 1.15)
    ax_cnt.legend(loc="upper left", ncol=2, fontsize=8, frameon=False, labelcolor=INK_2)
    style(ax_cnt, "Points per radar frame", "points", "time since start (s)")
    fig.suptitle(title, x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold", y=0.975)
    return fig, ax_all, ax_mov, cax, ax_cnt


# =============================================================================
# static picture
# =============================================================================
def static_plot(args, df, fr, rule, plt):
    frames = fr.index.values
    if args.last_frames > 0:
        frames = frames[-args.last_frames:]
    win = df[df.frame_num.isin(frames)]
    # movers drawn on top of the static points
    win = win.reindex(win.doppler_comp.abs().sort_values().index)
    mov = win[win.moving]
    norm = colour_norm(df)
    name = args.compensated_csv.resolve().parent.name
    fig, ax_all, ax_mov, cax, ax_cnt = make_figure(plt, df, fr, f"All points vs. moving points - {name}")

    n = len(win)
    size = 10 if n <= 3000 else max(1.5, 10 * np.sqrt(3000 / n))   # shrink markers for many points
    sc = ax_all.scatter(win.x_w, win.y_w, c=win.doppler_comp, cmap=DIVERGING, norm=norm, s=size, linewidths=0)
    ax_mov.scatter(mov.x_w, mov.y_w, c=mov.doppler_comp, cmap=DIVERGING, norm=norm,
                   s=max(size, 4), linewidths=0)
    P = fr.loc[frames, ["px_w", "py_w"]].values
    for ax in (ax_all, ax_mov):
        ax.plot(P[:, 0], P[:, 1], color=INK_2, linewidth=1.2, zorder=4)
        ax.scatter([P[-1, 0]], [P[-1, 1]], marker="^", s=60, color=INK, zorder=5)
    pct = 100 * len(mov) / max(1, n)
    style(ax_all, f"All points ({n:,}, {len(frames)} frames)", "y_w (m)", "x_w (m)")
    style(ax_mov, f"Moving points only ({len(mov):,} = {pct:.0f}%, {rule})", None, "x_w (m)")
    style_colorbar(fig.colorbar(sc, cax=cax), "compensated doppler (m/s): blue = approaching, red = receding")
    if len(frames) < len(fr):
        ax_cnt.axvspan(fr.t.loc[frames[0]], fr.t.loc[frames[-1]], color=BLUE, alpha=0.08, linewidth=0)

    out = args.out or args.compensated_csv.with_name("movers_plot.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


# =============================================================================
# animation: one radar frame at a time
# =============================================================================
def animate(args, df, fr, rule, plt):
    from matplotlib.animation import FuncAnimation

    sel = fr
    if args.start is not None:
        sel = sel[sel.t >= args.start]
    if args.end is not None:
        sel = sel[sel.t <= args.end]
    sel = sel.iloc[::args.step]
    if sel.empty:
        raise SystemExit("no radar frames in the chosen --start / --end range")
    frame_ids, frame_t = sel.index.values, sel.t.values
    P = sel[["px_w", "py_w"]].values
    n = len(frame_ids)

    by = {f: g[["x_w", "y_w", "doppler_comp"]].values for f, g in df.groupby("frame_num")}
    by_mov = {f: g[["x_w", "y_w", "doppler_comp"]].values for f, g in df[df.moving].groupby("frame_num")}
    empty = np.empty((0, 3))
    norm = colour_norm(df)
    name = args.compensated_csv.resolve().parent.name
    fig, ax_all, ax_mov, cax, ax_cnt = make_figure(plt, df, fr, f"All points vs. moving points - {name}")
    if args.start is not None or args.end is not None:
        ax_cnt.set_xlim(frame_t[0] - 0.5, frame_t[-1] + 0.5)
    cursor = ax_cnt.axvline(frame_t[0], color=INK, linewidth=1.2)

    trail_kw = dict(cmap=DIVERGING, norm=norm, s=7, alpha=0.2, linewidths=0)
    cur_kw = dict(cmap=DIVERGING, norm=norm, s=24, edgecolors=INK_2, linewidths=0.3)
    layers = {}
    for key, ax in (("all", ax_all), ("mov", ax_mov)):
        layers[key + "_tr"] = ax.scatter([], [], c=[], **trail_kw)
        layers[key + "_cur"] = ax.scatter([], [], c=[], **cur_kw)
        layers[key + "_path"], = ax.plot([], [], color=INK_2, linewidth=1.2, zorder=4)
        layers[key + "_radar"] = ax.scatter([P[0, 0]], [P[0, 1]], marker="^", s=60, color=INK, zorder=5)
    style(ax_all, "All points, ground-fixed (▲ = radar)", "y_w (m)", "x_w (m)", size=10)
    style(ax_mov, f"Moving points only ({rule})", None, "x_w (m)", size=10)
    style_colorbar(fig.colorbar(layers["all_cur"], cax=cax),
                   "compensated doppler (m/s): blue = approaching, red = receding")
    status = ax_all.text(0.02, 0.98, "", transform=ax_all.transAxes, ha="left", va="top",
                         fontsize=8.5, color=INK, family="monospace",
                         bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))
    if not args.no_show:
        fig.text(0.94, 0.955, "space = pause/resume   ← / → = step (paused)   home = restart",
                 ha="right", fontsize=8.5, color=INK_2)
    animated = [cursor, status] + list(layers.values())

    def stack(d, i):
        cur = d.get(frame_ids[i], empty)
        old = [d.get(frame_ids[k], empty) for k in range(max(0, i - args.trail), i)]
        return cur, (np.vstack(old) if old else empty)

    def set_points(sc, A):
        sc.set_offsets(A[:, :2] if len(A) else np.empty((0, 2)))
        sc.set_array(A[:, 2] if len(A) else np.empty(0))

    def draw_frame(i):
        cursor.set_xdata([frame_t[i], frame_t[i]])
        for key, d in (("all", by), ("mov", by_mov)):
            cur, old = stack(d, i)
            set_points(layers[key + "_cur"], cur)
            set_points(layers[key + "_tr"], old)
            layers[key + "_path"].set_data(P[:i + 1, 0], P[:i + 1, 1])
            layers[key + "_radar"].set_offsets(P[i:i + 1])
        n_all, n_mov = len(by.get(frame_ids[i], empty)), len(by_mov.get(frame_ids[i], empty))
        status.set_text(f"frame {frame_ids[i]:>5}   t = {frame_t[i]:7.2f} s   ({i + 1}/{n})\n"
                        f"points: {n_all} all / {n_mov} moving")
        return animated

    med_dt = float(np.median(np.diff(frame_t))) if n > 1 else 0.055
    interval_ms = max(1.0, 1000.0 * med_dt / args.speed)
    if args.save:
        save_video(fig, animated, draw_frame, n, args.save, fps=max(1, round(1000.0 / interval_ms)))
    if args.no_show:
        return

    state = {"i": 0, "paused": False}

    def frame_source():
        while True:
            yield state["i"]
            if not state["paused"] and not state.pop("jumped", False):
                state["i"] = (state["i"] + 1) % n

    def on_key(event):
        if event.key == " ":
            state["paused"] = not state["paused"]
        elif event.key == "right":
            state["paused"] = True; state["i"] = min(n - 1, state["i"] + 1)
        elif event.key == "left":
            state["paused"] = True; state["i"] = max(0, state["i"] - 1)
        elif event.key == "home":
            state["i"] = 0; state["jumped"] = True

    fig.canvas.mpl_connect("key_press_event", on_key)
    anim = FuncAnimation(fig, draw_frame, frames=frame_source, init_func=lambda: animated,
                         interval=interval_ms, blit=True, cache_frame_data=False)
    plt.show()
    return anim


# =============================================================================
# command line
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="All points vs. moving points, from compensate.py output")
    ap.add_argument("compensated_csv",
                    help="a session (C18R01, a folder name, or a folder path) - "
                         "or a points_compensated.csv from compensate.py")
    ap.add_argument("--min-speed", type=float, default=None,
                    help="moving = |doppler_comp| > X m/s (default: use the is_mover column)")
    ap.add_argument("--snr-min", type=float, default=0.0, help="drop points below this SNR (TI units)")
    ap.add_argument("--ego", type=Path, default=None, help="ego_velocity.csv (default: next to the CSV)")
    ap.add_argument("--no-show", action="store_true", help="don't open a window")
    ap.add_argument("--last-frames", type=int, default=0,
                    help="static picture: frames drawn together (default 0 = whole recording)")
    ap.add_argument("--out", type=Path, default=None, help="static picture: output PNG")
    ap.add_argument("--animate", action="store_true", help="step through one radar frame at a time")
    ap.add_argument("--start", type=float, default=None, help="animation: start time (s since start)")
    ap.add_argument("--end", type=float, default=None, help="animation: end time (s since start)")
    ap.add_argument("--speed", type=float, default=1.0, help="animation: playback speed, 1 = real time")
    ap.add_argument("--step", type=int, default=1, help="animation: show every Nth frame")
    ap.add_argument("--trail", type=int, default=0, help="animation: also show the previous N frames, faded")
    ap.add_argument("--save", type=Path, default=None, help="animation: write to .mp4 (needs ffmpeg) or .gif")
    args = ap.parse_args()
    given = args.compensated_csv
    args.compensated_csv = Path(given)
    if not args.compensated_csv.is_file():
        # a session: use compensate.py's output in test_compensate\results\<session> (sessions.py)
        from sessions import find_session, results_dir
        args.compensated_csv = results_dir(find_session(given)) / "points_compensated.csv"
        if not args.compensated_csv.exists():
            ap.error(f"{args.compensated_csv} not found - run compensate.py {given} first")
    if args.animate and args.no_show and not args.save:
        ap.error("--animate with --no-show does nothing unless you also give --save PATH")
    if args.speed <= 0 or args.step < 1 or args.trail < 0:
        ap.error("--speed must be > 0, --step >= 1, --trail >= 0")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df, fr, rule = load(args)
    if df.empty:
        raise SystemExit("no compensated points in this file")
    if args.animate:
        animate(args, df, fr, rule, plt)
    else:
        static_plot(args, df, fr, rule, plt)


if __name__ == "__main__":
    main()