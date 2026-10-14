r"""
Plot radar points, IMU, and compensated points for one session.

Usage (Windows, from the repo root):
  .\.venv\Scripts\python.exe .\test_compensate\plot_compensation.py .\test_compensate\points.csv .\test_compensate\imu.csv .\test_compensate\points_compensated.csv
  .\.venv\Scripts\python.exe .\test_compensate\plot_compensation.py .\test_compensate\points.csv .\test_compensate\imu.csv .\test_compensate\points_compensated.csv --last-frames 30

Run compensate.py first to make points_compensated.csv:
  .\.venv\Scripts\python.exe .\test_compensate\compensate.py .\test_compensate\points.csv .\test_compensate\imu.csv
Saves .\test_compensate\compensation_plot.png and opens a window (add --no-show to skip the window).

Options
  --last-frames N   frames in the top-down panels (default 30)
  --snr-min X       drop radar points with SNR below X in every radar panel (try 10-12)
  --moving-only     top-down panels show only points with |doppler_comp| >= 0.15 m/s

Layout
  1. IMU gyro (x, y, z)                         - how hard the device was moving
  2. IMU orientation (roll, pitch, yaw)         - from the quaternion
  3. Raw radar doppler over time                - density heat map
  4. Compensated doppler over time              - static scene should collapse onto 0
  5. Top-down raw points (radar frame)          - last N frames, colored by raw doppler
  6. Top-down compensated points (world frame)  - same frames, colored by compensated doppler
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from scipy.spatial.transform import Rotation as R

# palette (validated categorical slots 1-3, diverging blue / gray / red)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("dop", ["#2a78d6", "#b5b4ae", "#e34948"])
DENSITY = LinearSegmentedColormap.from_list("dens", ["#dbe8f8", "#2a78d6", "#0d3a73"])


def style(ax, title, ylabel=None, xlabel=None):
    ax.set_title(title, loc="left", fontsize=10.5, color=INK, fontweight="bold")
    if ylabel: ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if xlabel: ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)


def lines3(ax, t, Y, names, unit_fmt):
    for k, (name, c) in enumerate(zip(names, (BLUE, ORANGE, AQUA))):
        ax.plot(t, Y[:, k], color=c, linewidth=1.2, label=name)
    ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=False, labelcolor=INK_2)


def main():
    ap = argparse.ArgumentParser(description="Plot radar points, IMU and compensated points")
    ap.add_argument("points_csv", type=Path, help="session radar points.csv")
    ap.add_argument("imu_csv", type=Path, help="session imu.csv")
    ap.add_argument("compensated_csv", type=Path, help="points_compensated.csv from compensate.py")
    ap.add_argument("--last-frames", type=int, default=30,
                    help="frames shown in the top-down panels (default 30)")
    ap.add_argument("--snr-min", type=float, default=0.0,
                    help="drop radar points below this SNR (TI units) in all radar panels (default 0 = keep all)")
    ap.add_argument("--moving-only", action="store_true",
                    help="top-down panels: show only points with |doppler_comp| >= 0.15 m/s")
    ap.add_argument("--out", type=Path, default=None,
                    help="output PNG (default: compensation_plot.png next to points_csv)")
    ap.add_argument("--no-show", action="store_true", help="save the PNG without opening a window")
    args = ap.parse_args()
    for p in (args.points_csv, args.imu_csv, args.compensated_csv):
        if not p.exists():
            ap.error(f"file not found: {p}")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = pd.read_csv(args.points_csv)
    imu = pd.read_csv(args.imu_csv).drop_duplicates("host_monotonic_ns")
    comp = pd.read_csv(args.compensated_csv)
    if args.snr_min > 0:
        pts = pts[pts.snr_ti_units >= args.snr_min]
        comp = comp[comp.snr_ti_units >= args.snr_min]

    t0 = min(pts.host_monotonic_ns.min(), imu.host_monotonic_ns.min()) / 1e9
    ti = imu.host_monotonic_ns.values / 1e9 - t0
    tp = pts.host_monotonic_ns.values / 1e9 - t0
    tc = comp.host_monotonic_ns.values / 1e9 - t0

    gyro = imu[["gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s"]].values
    ypr = R.from_quat(imu[["quat_i", "quat_j", "quat_k", "quat_real"]].values).as_euler("ZYX", degrees=True)
    ypr[:, 0] = np.degrees(np.unwrap(np.radians(ypr[:, 0])))   # keep yaw continuous
    rpy = ypr[:, ::-1]

    # frames for the top-down window
    frame_ids = comp.dropna(subset=["doppler_comp"]).frame_num.unique()
    win = frame_ids[-args.last_frames:]
    # both top-down panels show the same points (raw columns vs compensated columns)
    comp_w = comp[comp.frame_num.isin(win) & comp.doppler_comp.notna()]
    if args.moving_only:
        comp_w = comp_w[~comp_w.is_static_world.astype(bool)]
    comp_w = comp_w.reindex(comp_w.doppler_comp.abs().sort_values().index)   # movers drawn on top
    raw_w = comp_w
    w_t0 = comp[comp.frame_num.isin(win)].host_monotonic_ns.min() / 1e9 - t0
    w_t1 = comp[comp.frame_num.isin(win)].host_monotonic_ns.max() / 1e9 - t0
    session_len = max(tp.max(), ti.max())

    fig = plt.figure(figsize=(13, 14), facecolor=SURFACE)
    gs = fig.add_gridspec(5, 3, height_ratios=[1, 1, 1.15, 1.15, 2.1], width_ratios=[1, 1, 0.025],
                          hspace=0.6, wspace=0.18, top=0.93)
    axes_t = [fig.add_subplot(gs[0, :2])]
    axes_t += [fig.add_subplot(gs[r, :2], sharex=axes_t[0]) for r in (1, 2, 3)]
    ax_raw, ax_cmp = fig.add_subplot(gs[4, 0]), fig.add_subplot(gs[4, 1])
    cax_density = [fig.add_subplot(gs[2, 2]), fig.add_subplot(gs[3, 2])]
    cax_dop = fig.add_subplot(gs[4, 2])

    # 1. gyro
    lines3(axes_t[0], ti, gyro, ["x", "y", "z"], "")
    style(axes_t[0], "IMU gyro", "rad/s")

    # 2. orientation
    lines3(axes_t[1], ti, rpy, ["roll", "pitch", "yaw"], "")
    style(axes_t[1], "IMU orientation", "degrees")

    # 3 & 4. doppler density, same bins and color scale for a fair before/after
    dmax = 4.6
    tbins = np.arange(0, max(tp.max(), ti.max()) + 1.0, 1.0)
    dbins = np.arange(-dmax, dmax + 0.0703, 0.0703)
    H_raw, _, _ = np.histogram2d(tp, pts.doppler_m_s, bins=[tbins, dbins])
    ok = comp.doppler_comp.notna()
    H_cmp, _, _ = np.histogram2d(tc[ok], comp.doppler_comp[ok], bins=[tbins, dbins])
    vmax = max(H_raw.max(), H_cmp.max())
    norm = LogNorm(vmin=1, vmax=vmax)
    for ax, cax, H, title in [(axes_t[2], cax_density[0], H_raw, "Raw radar doppler"),
                              (axes_t[3], cax_density[1], H_cmp,
                               "Compensated doppler (static objects should sit on 0)")]:
        mesh = ax.pcolormesh(tbins, dbins, np.ma.masked_equal(H.T, 0), cmap=DENSITY, norm=norm,
                             shading="flat", rasterized=True)
        ax.axhline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_ylim(-dmax, dmax)
        style(ax, title, "doppler (m/s)")
        cb = fig.colorbar(mesh, cax=cax)
        cb.set_label("points per 1 s bin", color=INK_2, fontsize=8)
        cb.ax.tick_params(labelsize=7, colors=INK_2, length=0)
        cb.outline.set_visible(False)
    axes_t[3].set_xlabel("time since start (s)", color=INK_2, fontsize=9)
    if (w_t1 - w_t0) < 0.9 * session_len:          # shading the whole session says nothing
        for ax in axes_t:
            ax.axvspan(w_t0, w_t1, color=ORANGE, alpha=0.12, linewidth=0)
        axes_t[0].annotate("shaded = frames in top-down panels", xy=(1, 1.02), xycoords="axes fraction",
                           ha="right", va="bottom", fontsize=8, color=INK_2)

    # 5 & 6. top-down, shared doppler color scale
    n = len(comp_w)
    lim = max(1.0, np.nanpercentile(np.abs(np.r_[raw_w.doppler_m_s, comp_w.doppler_comp]), 98)) if n else 1.0
    dnorm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    size = 14 if n <= 3000 else max(1.5, 14 * np.sqrt(3000 / n))   # shrink markers for long windows
    edge = dict(edgecolors=SURFACE, linewidths=0.4) if n <= 3000 else dict(linewidths=0)
    raw_order = raw_w.doppler_m_s.abs().sort_values().index
    sc = ax_raw.scatter(raw_w.loc[raw_order, "x_m"], raw_w.loc[raw_order, "y_m"],
                        c=raw_w.loc[raw_order, "doppler_m_s"], cmap=DIVERGING, norm=dnorm, s=size, **edge)
    ax_cmp.scatter(comp_w.x_w, comp_w.y_w, c=comp_w.doppler_comp, cmap=DIVERGING, norm=dnorm,
                   s=size, **edge)
    ax_raw.scatter([0], [0], marker="^", s=60, color=INK)
    ax_cmp.scatter([0], [0], marker="^", s=60, color=INK)
    which = "moving points" if args.moving_only else "points"
    style(ax_raw, f"Raw {which}, radar frame ({len(win)} frames)", "y (m, boresight)", "x (m)")
    style(ax_cmp, f"Compensated {which}, world frame ({len(win)} frames)", "y_w (m)", "x_w (m)")
    if n:
        r = np.nanpercentile(np.r_[np.hypot(raw_w.x_m, raw_w.y_m), np.hypot(comp_w.x_w, comp_w.y_w)], 99.5)
        r = np.ceil(r) + 0.5
        ax_raw.set_xlim(-r, r); ax_raw.set_ylim(-0.5, r)
        ax_cmp.set_xlim(-r, r); ax_cmp.set_ylim(-r, r)
    for ax in (ax_raw, ax_cmp):
        ax.set_aspect("equal", adjustable="box")
    cb = fig.colorbar(sc, cax=cax_dop)
    cb.set_label("doppler (m/s): blue = approaching, red = receding", color=INK_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK_2, length=0)
    cb.outline.set_visible(False)

    fig.suptitle(f"Radar + IMU compensation - {args.points_csv.resolve().parent.name}",
                 x=0.125, ha="left", fontsize=13, color=INK, fontweight="bold", y=0.975)
    out = args.out or args.points_csv.with_name("compensation_plot.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()