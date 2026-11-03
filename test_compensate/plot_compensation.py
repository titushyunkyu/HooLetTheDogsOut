r"""
Plot radar points, IMU, and compensated points for one session -
either as one static picture, or as an animation that steps through the
recording one radar frame at a time.

Usage (Windows, from the repo root):
  Shortest: give the session and the files are found for you (see sessions.py):
    .\.venv\Scripts\python.exe .\test_compensate\plot_compensation.py C18R01 --animate
    (raw data from campaign_data\C18R01_<date>\, compensate.py's output and this
     script's PNG in test_compensate\results\C18R01_<date>\)
  Or give the three files explicitly:
  Static picture (saves compensation_plot.png and opens a window):
    .\.venv\Scripts\python.exe .\test_compensate\plot_compensation.py .\test_compensate\points.csv .\test_compensate\imu.csv .\test_compensate\points_compensated.csv --last-frames 30

  Animation, one radar frame at a time (opens a window and plays):
    .\.venv\Scripts\python.exe .\test_compensate\plot_compensation.py .\test_compensate\points.csv .\test_compensate\imu.csv .\test_compensate\points_compensated.csv --animate

  Animation saved to a video file instead of / as well as shown:
    ... --animate --save .\test_compensate\compensation.mp4 --no-show     (needs ffmpeg)
    ... --animate --save .\test_compensate\compensation.gif --no-show     (no extra install)

Run compensate.py first to make points_compensated.csv:
  .\.venv\Scripts\python.exe .\test_compensate\compensate.py .\test_compensate\points.csv .\test_compensate\imu.csv

Options (both modes)
  --snr-min X       drop radar points with SNR below X in every radar panel (try 10-12)
  --moving-only     top-down panels show only clear movers: is_mover from compensate.py
                    (|doppler_comp| > MOVER_MIN_SPEED, 0.5 m/s by default), which leaves out
                    the wall clutter (same points in both panels)
  --hide-slow [X]   hide the near-zero-Doppler ("gray") points in the top-down panels:
                    each panel hides points with |doppler| < X in ITS OWN colouring
                    (raw doppler on the left, compensated on the right).
                    X defaults to 0.15 m/s if you give the flag without a number.
                    Leave the flag off to show every point (the default).
  --ego PATH        ego_velocity.csv to plot (default: ego_velocity.csv next to
                    points_compensated.csv, which is where compensate.py writes it)
  --no-show         don't open a window

Static-only option
  --last-frames N   frames shown together in the top-down panels (default 30)
  --out PATH        output PNG (default: compensation_plot.png next to points_compensated.csv)

Animation-only options
  --animate         step through the recording one radar frame at a time
  --start S         first time to show, seconds since start (default: beginning)
  --end S           last time to show, seconds since start (default: end)
  --speed X         playback speed: 1 = real time (default), 2 = twice as fast, 0.5 = half
  --step N          show every Nth radar frame (default 1 = every frame)
  --trail N         also show the previous N frames, faded (default 0 = current frame only)
  --save PATH       write the animation to .mp4 (needs ffmpeg) or .gif
  Keys while the window is open:
    space = pause / resume,  right / left arrow = next / previous frame (while paused),
    home = jump back to the first frame

Layout
  Time panels (a moving cursor marks the current frame when animating):
    1. IMU gyro (x, y, z)                         - how hard the device was moving
    2. IMU orientation (roll, pitch, yaw)         - from the quaternion
    3. Ego velocity (vx, vy, vz, speed)           - walker/radar velocity used for compensation,
       + velocity-source strip                      and where it came from each frame
                                                    (radar fit / held / still / none)
    4. Raw radar doppler over time                - density heat map
    5. Compensated doppler over time              - static scene should collapse onto 0
  Top-down panels:
    6. Raw points (radar frame)                   - colored by raw doppler
    7. Compensated points (ground-fixed frame)    - colored by compensated doppler; the
                                                    triangle is where the radar is (it moves)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.patches
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from scipy.spatial.transform import Rotation as R

# palette (validated categorical slots 1-3, diverging blue / gray / red)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
DIVERGING = LinearSegmentedColormap.from_list("dop", ["#2a78d6", "#b5b4ae", "#e34948"])
DENSITY = LinearSegmentedColormap.from_list("dens", ["#dbe8f8", "#2a78d6", "#0d3a73"])
# velocity-source strip: where each frame's ego velocity came from
SOURCE_COLORS = {"radar": BLUE, "interp": ORANGE, "held": ORANGE,
                 "still": "#b5b4ae", "none": "#e34948"}
SOURCE_LABELS = {"radar": "radar fit", "interp": "interpolated", "held": "held (reused fit)",
                 "still": "still (v = 0)", "none": "no estimate (v = 0)"}


# =============================================================================
# small drawing helpers
# =============================================================================
def style(ax, title, ylabel=None, xlabel=None, size=10.5):
    ax.set_title(title, loc="left", fontsize=size, color=INK, fontweight="bold")
    if ylabel: ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if xlabel: ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_facecolor(SURFACE)
    for s in ax.spines.values():
        s.set_visible(False)


def lines3(ax, t, Y, names):
    for k, (name, c) in enumerate(zip(names, (BLUE, ORANGE, AQUA))):
        ax.plot(t, Y[:, k], color=c, linewidth=1.2, label=name)
    ax.legend(loc="upper left", ncol=3, fontsize=8, frameon=False, labelcolor=INK_2)


def style_colorbar(cb, label):
    cb.set_label(label, color=INK_2, fontsize=8)
    cb.ax.tick_params(labelsize=7, colors=INK_2, length=0)
    cb.outline.set_visible(False)


# =============================================================================
# loading
# =============================================================================
def load(args):
    """Read the three CSVs (+ ego_velocity.csv) and put everything on one time axis."""
    pts = pd.read_csv(args.points_csv)
    imu = pd.read_csv(args.imu_csv).drop_duplicates("host_monotonic_ns")
    # drop IMU rows whose quaternion is not a valid rotation (length must be 1);
    # the BNO08x logs all zeros before its first orientation fix at startup
    q_norm = np.linalg.norm(imu[["quat_i", "quat_j", "quat_k", "quat_real"]].values, axis=1)
    bad = ~np.isfinite(q_norm) | (np.abs(q_norm - 1.0) > 0.1)
    if bad.any():
        print(f"dropped {bad.sum()} IMU row(s) with an invalid quaternion")
        imu = imu[~bad]
    comp = pd.read_csv(args.compensated_csv)
    # ego velocity: one row per radar frame, written by compensate.py
    ego_path = args.ego or args.compensated_csv.with_name("ego_velocity.csv")
    ego = pd.read_csv(ego_path) if ego_path.exists() else None
    if ego is None:
        print(f"note: {ego_path} not found - ego velocity panel will be empty")
    if args.snr_min > 0:
        pts = pts[pts.snr_ti_units >= args.snr_min]
        comp = comp[comp.snr_ti_units >= args.snr_min]

    # one shared time axis: seconds since the first IMU sample or radar point
    t0 = min(pts.host_monotonic_ns.min(), imu.host_monotonic_ns.min()) / 1e9
    ypr = R.from_quat(imu[["quat_i", "quat_j", "quat_k", "quat_real"]].values).as_euler("ZYX", degrees=True)
    ypr[:, 0] = np.degrees(np.unwrap(np.radians(ypr[:, 0])))   # keep yaw continuous
    D = dict(pts=pts, imu=imu, comp=comp, ego=ego, t0=t0,
             ti=imu.host_monotonic_ns.values / 1e9 - t0,
             tp=pts.host_monotonic_ns.values / 1e9 - t0,
             tc=comp.host_monotonic_ns.values / 1e9 - t0,
             gyro=imu[["gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s"]].values,
             rpy=ypr[:, ::-1])
    D["session_len"] = max(D["tp"].max(), D["ti"].max())
    return D


# =============================================================================
# the time panels (shared by the static picture and the animation)
# =============================================================================
def draw_time_panels(fig, ax_gyro, ax_ori, ax_ego, ax_src, ax_draw, ax_dcmp, D,
                     cax_density=None, compact=False):
    """Gyro, orientation, ego velocity (+ source strip), raw / compensated doppler."""
    ti, tp, tc, t0 = D["ti"], D["tp"], D["tc"], D["t0"]
    ego, pts, comp = D["ego"], D["pts"], D["comp"]
    fs = 9.5 if compact else 10.5

    # 1. gyro
    lines3(ax_gyro, ti, D["gyro"], ["x", "y", "z"])
    style(ax_gyro, "IMU gyro", "rad/s", size=fs)

    # 2. orientation
    lines3(ax_ori, ti, D["rpy"], ["roll", "pitch", "yaw"])
    style(ax_ori, "IMU orientation", "degrees", size=fs)

    # 3. ego velocity: the velocity compensate.py used for each radar frame
    if ego is not None and len(ego):
        te = ego.t.values - t0                     # same time axis as the other panels
        V = ego[["vx_w", "vy_w", "vz_w"]].values
        speed = np.linalg.norm(V, axis=1)
        for k, (name, c) in enumerate(zip(["vx", "vy", "vz"], (BLUE, ORANGE, AQUA))):
            ax_ego.plot(te, V[:, k], color=c, linewidth=1.0, label=name)
        ax_ego.plot(te, speed, color=INK, linewidth=1.6, label="speed |v|")
        # each frame's own raw radar fit, before spike removal / smoothing (if saved)
        if {"vx_fit_w", "vy_fit_w", "vz_fit_w"} <= set(ego.columns):
            raw_speed = np.linalg.norm(ego[["vx_fit_w", "vy_fit_w", "vz_fit_w"]].values, axis=1)
            used = ~ego.imu_still.values.astype(bool) & np.isfinite(raw_speed)
            ax_ego.scatter(te[used], raw_speed[used], s=6, color=INK_2, alpha=0.45,
                           linewidths=0, label="raw fit speed", zorder=1)
        ax_ego.axhline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        # y range set by the velocity actually used (rejected raw fits can be far off-scale)
        ymax = max(1.0, 1.3 * np.nanmax(np.abs(np.c_[V, speed])))
        ax_ego.set_ylim(-ymax * 0.8, ymax * 1.25)          # headroom for the legend
        ax_ego.legend(loc="upper left", ncol=5, fontsize=8, frameon=False, labelcolor=INK_2)
        ax_ego.annotate(f"max speed {speed.max():.2f} m/s", xy=(1, 1.02), xycoords="axes fraction",
                        ha="right", va="bottom", fontsize=8, color=INK_2)

        # source strip: one coloured block per frame, lasting until the next frame
        # (capped at 0.2 s so dropped frames show as gaps)
        if "source" in ego.columns:
            dt = np.diff(te, append=te[-1] + 0.06).clip(max=0.2)
            handles = []
            for src, col in SOURCE_COLORS.items():
                m = (ego.source == src).values
                if m.any():
                    ax_src.broken_barh(list(zip(te[m], dt[m])), (0, 1), facecolors=col, linewidth=0)
                    handles.append(matplotlib.patches.Patch(
                        color=col, label=f"{SOURCE_LABELS[src]} ({m.sum()})"))
            if compact:   # animation: small key right under the strip
                ax_src.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, -0.15),
                              ncol=len(handles), fontsize=7.5, frameon=False, labelcolor=INK_2,
                              handlelength=1.0, columnspacing=1.0, borderaxespad=0)
            else:
                ax_src.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.9),
                              ncol=len(handles), fontsize=8, frameon=False, labelcolor=INK_2,
                              handlelength=1.2, columnspacing=1.2)
    else:
        ax_ego.text(0.5, 0.5, "ego_velocity.csv not found - run compensate.py first",
                    transform=ax_ego.transAxes, ha="center", va="center", color=INK_2, fontsize=9)
    style(ax_ego, "Ego velocity (walker / radar), world frame", "m/s", size=fs)
    ax_ego.tick_params(labelbottom=False)
    ax_src.set_ylim(0, 1); ax_src.set_yticks([])
    ax_src.set_ylabel("source", color=INK_2, fontsize=8, rotation=0, ha="right", va="center")
    ax_src.tick_params(colors=INK_2, labelsize=8, length=0, labelbottom=False)
    for sp in ax_src.spines.values():
        sp.set_visible(False)
    ax_src.set_facecolor(SURFACE)

    # 4 & 5. doppler density, same bins and color scale for a fair before/after
    dmax = 4.6
    tbins = np.arange(0, D["session_len"] + 1.0, 1.0)
    dbins = np.arange(-dmax, dmax + 0.0703, 0.0703)
    H_raw, _, _ = np.histogram2d(tp, pts.doppler_m_s, bins=[tbins, dbins])
    ok = comp.doppler_comp.notna()
    H_cmp, _, _ = np.histogram2d(tc[ok], comp.doppler_comp[ok], bins=[tbins, dbins])
    norm = LogNorm(vmin=1, vmax=max(H_raw.max(), H_cmp.max(), 2))
    titles = ["Raw radar doppler", "Compensated doppler (static objects should sit on 0)"]
    for k, (ax, H) in enumerate([(ax_draw, H_raw), (ax_dcmp, H_cmp)]):
        mesh = ax.pcolormesh(tbins, dbins, np.ma.masked_equal(H.T, 0), cmap=DENSITY, norm=norm,
                             shading="flat", rasterized=True)
        ax.axhline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.set_ylim(-dmax, dmax)
        style(ax, titles[k], "doppler (m/s)", size=fs)
        if cax_density is not None:
            style_colorbar(fig.colorbar(mesh, cax=cax_density[k]), "points per 1 s bin")
    ax_dcmp.set_xlabel("time since start (s)", color=INK_2, fontsize=9)


def topdown_limits(ax_raw, ax_cmp, raw_x, raw_y, cmp_x, cmp_y):
    """Equal-aspect limits that fit the points, matching in both top-down panels."""
    if len(raw_x) + len(cmp_x):
        r = np.nanpercentile(np.r_[np.hypot(raw_x, raw_y), np.hypot(cmp_x, cmp_y)], 99.5)
        r = np.ceil(r) + 0.5
        ax_raw.set_xlim(-r, r); ax_raw.set_ylim(-0.5, r)
        # world panel: same limits as the raw panel unless points really are behind
        # the radar (device turned); then extend downward just enough to show them
        y_lo = min(-0.5, np.floor(np.nanpercentile(cmp_y, 0.5)) - 0.5) if len(cmp_y) else -0.5
        ax_cmp.set_xlim(-r, r); ax_cmp.set_ylim(y_lo, r)
    for ax in (ax_raw, ax_cmp):
        ax.set_aspect("equal", adjustable="box")


def mover_mask(df):
    """Clear movers. is_mover (newer compensate.py) leaves out wall clutter that is
    merely 'not static'; older outputs fall back to not is_static_world."""
    if "is_mover" in df.columns:
        return df.is_mover.astype(bool)
    return ~df.is_static_world.astype(bool)


def radar_positions(ego):
    """frame -> (px_w, py_w): where the radar was (newer compensate.py); else all at 0, 0."""
    if ego is None or not {"px_w", "py_w"} <= set(ego.columns):
        return {}
    return dict(zip(ego.frame.values, ego[["px_w", "py_w"]].values))


def visible_points(df, args):
    """Apply --moving-only and --hide-slow. Returns (rows for raw panel, rows for world panel)."""
    df = df[df.doppler_comp.notna()]
    if args.moving_only:
        df = df[mover_mask(df)]
    raw, cmp_ = df, df
    if args.hide_slow is not None:
        # each panel drops the points it would draw gray, judged by the Doppler
        # that panel is coloured by (raw on the left, compensated on the right)
        raw = raw[raw.doppler_m_s.abs() >= args.hide_slow]
        cmp_ = cmp_[cmp_.doppler_comp.abs() >= args.hide_slow]
    return raw, cmp_


# =============================================================================
# static picture
# =============================================================================
def static_plot(args, D, plt):
    comp = D["comp"]
    # frames for the top-down window
    frame_ids = comp.dropna(subset=["doppler_comp"]).frame_num.unique()
    win = frame_ids[-args.last_frames:]
    in_win = comp[comp.frame_num.isin(win)]
    n_window = int(in_win.doppler_comp.notna().sum()) if not args.moving_only else \
        int((in_win.doppler_comp.notna() & mover_mask(in_win)).sum())
    raw_w, comp_w = visible_points(in_win, args)
    # movers drawn on top
    raw_w = raw_w.reindex(raw_w.doppler_m_s.abs().sort_values().index)
    comp_w = comp_w.reindex(comp_w.doppler_comp.abs().sort_values().index)
    w_t0 = in_win.host_monotonic_ns.min() / 1e9 - D["t0"]
    w_t1 = in_win.host_monotonic_ns.max() / 1e9 - D["t0"]

    fig = plt.figure(figsize=(13, 17), facecolor=SURFACE)
    gs = fig.add_gridspec(6, 3, height_ratios=[1, 1, 1.25, 1.15, 1.15, 2.1], width_ratios=[1, 1, 0.025],
                          hspace=0.6, wspace=0.18, top=0.94)
    ax_gyro = fig.add_subplot(gs[0, :2])
    ax_ori = fig.add_subplot(gs[1, :2], sharex=ax_gyro)
    sub = gs[2, :2].subgridspec(2, 1, height_ratios=[1, 0.16], hspace=0.08)
    ax_ego = fig.add_subplot(sub[0], sharex=ax_gyro)
    ax_src = fig.add_subplot(sub[1], sharex=ax_gyro)
    ax_draw = fig.add_subplot(gs[3, :2], sharex=ax_gyro)
    ax_dcmp = fig.add_subplot(gs[4, :2], sharex=ax_gyro)
    ax_raw, ax_cmp = fig.add_subplot(gs[5, 0]), fig.add_subplot(gs[5, 1])
    cax_density = [fig.add_subplot(gs[3, 2]), fig.add_subplot(gs[4, 2])]
    cax_dop = fig.add_subplot(gs[5, 2])

    draw_time_panels(fig, ax_gyro, ax_ori, ax_ego, ax_src, ax_draw, ax_dcmp, D, cax_density)
    if (w_t1 - w_t0) < 0.9 * D["session_len"]:     # shading the whole session says nothing
        for ax in (ax_gyro, ax_ori, ax_ego, ax_draw, ax_dcmp):
            ax.axvspan(w_t0, w_t1, color=ORANGE, alpha=0.12, linewidth=0)
        ax_gyro.annotate("shaded = frames in top-down panels", xy=(1, 1.02), xycoords="axes fraction",
                         ha="right", va="bottom", fontsize=8, color=INK_2)

    # top-down, shared doppler color scale
    n = max(len(comp_w), len(raw_w))
    lim = max(1.0, np.nanpercentile(np.abs(np.r_[raw_w.doppler_m_s, comp_w.doppler_comp]), 98)) if n else 1.0
    dnorm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    size = 14 if n <= 3000 else max(1.5, 14 * np.sqrt(3000 / n))   # shrink markers for long windows
    edge = dict(edgecolors=SURFACE, linewidths=0.4) if n <= 3000 else dict(linewidths=0)
    sc = ax_raw.scatter(raw_w.x_m, raw_w.y_m, c=raw_w.doppler_m_s, cmap=DIVERGING, norm=dnorm,
                        s=size, **edge)
    ax_cmp.scatter(comp_w.x_w, comp_w.y_w, c=comp_w.doppler_comp, cmap=DIVERGING, norm=dnorm,
                   s=size, **edge)
    ax_raw.scatter([0], [0], marker="^", s=60, color=INK)
    pos = radar_positions(D["ego"])
    if pos:                                        # radar path over the window, ending at a triangle
        P = np.array([pos[f] for f in win if f in pos])
        ax_cmp.plot(P[:, 0], P[:, 1], color=INK_2, linewidth=1.2, zorder=4)
        ax_cmp.scatter([P[-1, 0]], [P[-1, 1]], marker="^", s=60, color=INK, zorder=5)
    else:
        ax_cmp.scatter([0], [0], marker="^", s=60, color=INK)
    which = "moving points" if args.moving_only else "points"
    if args.hide_slow is not None:
        # say how many points are left after hiding the slow ones
        shown_raw = f")\n{len(raw_w):,} of {n_window:,} points shown (|d| ≥ {args.hide_slow:g} m/s"
        shown_cmp = f")\n{len(comp_w):,} of {n_window:,} points shown (|d| ≥ {args.hide_slow:g} m/s"
    else:
        shown_raw = shown_cmp = ""
    style(ax_raw, f"Raw {which}, radar frame ({len(win)} frames{shown_raw})", "y (m, boresight)", "x (m)")
    style(ax_cmp, f"Compensated {which}, world frame ({len(win)} frames{shown_cmp})", "y_w (m)", "x_w (m)")
    topdown_limits(ax_raw, ax_cmp, raw_w.x_m, raw_w.y_m, comp_w.x_w, comp_w.y_w)
    style_colorbar(fig.colorbar(sc, cax=cax_dop), "doppler (m/s): blue = approaching, red = receding")

    fig.suptitle(f"Radar + IMU compensation - {args.points_csv.resolve().parent.name}",
                 x=0.125, ha="left", fontsize=13, color=INK, fontweight="bold", y=0.975)
    out = args.out or args.compensated_csv.with_name("compensation_plot.png")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


# =============================================================================
# animation: one radar frame at a time
# =============================================================================
FFMPEG_MISSING = ("saving .mp4 needs ffmpeg. Easiest fix (one time, from the repo root):\n"
                  "  .\\.venv\\Scripts\\python.exe -m pip install imageio-ffmpeg\n"
                  "or install ffmpeg itself (winget install ffmpeg, then open a new terminal),\n"
                  "or save a GIF instead: --save something.gif")


def find_ffmpeg():
    """Path to an ffmpeg program: the one on PATH, else the copy bundled with the
    imageio-ffmpeg package (pip install imageio-ffmpeg); None if neither exists."""
    import shutil
    exe = shutil.which(matplotlib.rcParams["animation.ffmpeg_path"]) or shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            exe = None
    return exe


def save_video(fig, animated, draw_frame, n, path, fps):
    """Write the animation to .mp4 (via ffmpeg) or .gif (via Pillow), fast.

    The static panels are drawn ONCE and kept as a background picture; each
    frame only redraws the moving parts (cursor lines, points, status text) on
    top of it - the same trick the live window uses - so a frame takes a few
    milliseconds instead of a full figure redraw.
    """
    import subprocess
    from PIL import Image

    suffix = path.suffix.lower()
    if suffix not in (".mp4", ".m4v", ".mov", ".gif"):
        raise SystemExit("--save must end in .mp4 or .gif")
    ffmpeg = find_ffmpeg() if suffix != ".gif" else None
    if suffix != ".gif" and ffmpeg is None:
        raise SystemExit(FFMPEG_MISSING)
    if suffix == ".gif" and n > 600:
        print(f"warning: {n} frames is a very large GIF - consider .mp4, or --start/--end/--step")

    canvas = fig.canvas
    for a in animated:                             # leave moving parts out of the background
        a.set_animated(True)
    canvas.draw()
    background = canvas.copy_from_bbox(fig.bbox)
    h, w = np.asarray(canvas.buffer_rgba()).shape[:2]

    proc, gif_frames = None, []
    if suffix != ".gif":
        proc = subprocess.Popen(
            [ffmpeg, "-y", "-loglevel", "error",
             "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
             "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",   # H.264 needs even width/height
             "-vcodec", "libx264", "-pix_fmt", "yuv420p", str(path)],
            stdin=subprocess.PIPE)

    print(f"writing {n} frames to {path} at {fps} fps ...")
    for i in range(n):
        canvas.restore_region(background)          # static panels
        for a in draw_frame(i):                    # + this frame's moving parts
            fig.draw_artist(a)
        rgb = np.asarray(canvas.buffer_rgba())[..., :3]
        if proc is not None:
            proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            gif_frames.append(Image.fromarray(rgb.copy()).quantize(colors=128))
        if (i + 1) % 50 == 0 or i + 1 == n:
            print(f"  {i + 1}/{n}")
    if proc is not None:
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed while writing the video")
    else:
        gif_frames[0].save(path, save_all=True, append_images=gif_frames[1:],
                           duration=round(1000 / fps), loop=0)
    for a in animated:
        a.set_animated(False)
    print(f"wrote {path}")


def animate(args, D, plt):
    from matplotlib.animation import FuncAnimation

    comp, ego, t0 = D["comp"], D["ego"], D["t0"]

    # ---- the radar frames to play, in time order, inside --start / --end ----
    rows = comp[comp.doppler_comp.notna()]
    ft = rows.groupby("frame_num").host_monotonic_ns.first().sort_values() / 1e9 - t0
    if args.start is not None:
        ft = ft[ft >= args.start]
    if args.end is not None:
        ft = ft[ft <= args.end]
    ft = ft.iloc[::args.step]                      # --step: every Nth frame
    if ft.empty:
        raise SystemExit("no radar frames in the chosen --start / --end range")
    frame_ids, frame_t = ft.index.values, ft.values
    n = len(frame_ids)

    # ---- per-frame point arrays, precomputed so each animation step is cheap ----
    raw_vis, cmp_vis = visible_points(rows[rows.frame_num.isin(frame_ids)], args)
    raw_by = {f: g[["x_m", "y_m", "doppler_m_s"]].values for f, g in raw_vis.groupby("frame_num")}
    cmp_by = {f: g[["x_w", "y_w", "doppler_comp"]].values for f, g in cmp_vis.groupby("frame_num")}
    empty = np.empty((0, 3))

    # ego velocity + source for the status line
    ego_by = {}
    if ego is not None and len(ego):
        spd = np.linalg.norm(ego[["vx_w", "vy_w", "vz_w"]].values, axis=1)
        src = ego.source.values if "source" in ego.columns else ["?"] * len(ego)
        ego_by = dict(zip(ego.frame.values, zip(src, spd)))

    # ---- figure: time panels on the left, top-down panels on the right ----
    fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.14,
                          left=0.06, right=0.95, top=0.9, bottom=0.07)
    left = gs[0].subgridspec(5, 1, height_ratios=[1, 1, 1.25, 1, 1], hspace=0.6)
    ax_gyro = fig.add_subplot(left[0])
    ax_ori = fig.add_subplot(left[1], sharex=ax_gyro)
    ego_rows = left[2].subgridspec(2, 1, height_ratios=[1, 0.16], hspace=0.08)
    ax_ego = fig.add_subplot(ego_rows[0], sharex=ax_gyro)
    ax_src = fig.add_subplot(ego_rows[1], sharex=ax_gyro)
    ax_draw = fig.add_subplot(left[3], sharex=ax_gyro)
    ax_dcmp = fig.add_subplot(left[4], sharex=ax_gyro)
    right = gs[1].subgridspec(2, 2, width_ratios=[1, 0.04], hspace=0.28, wspace=0.05)
    ax_raw, ax_cmp = fig.add_subplot(right[0, 0]), fig.add_subplot(right[1, 0])
    cax_dop = fig.add_subplot(right[:, 1])

    draw_time_panels(fig, ax_gyro, ax_ori, ax_ego, ax_src, ax_draw, ax_dcmp, D, compact=True)
    if args.start is not None or args.end is not None:
        ax_gyro.set_xlim(frame_t[0] - 0.5, frame_t[-1] + 0.5)

    # moving cursor: one vertical line per time panel
    time_axes = (ax_gyro, ax_ori, ax_ego, ax_src, ax_draw, ax_dcmp)
    cursors = [ax.axvline(frame_t[0], color=INK, linewidth=1.2) for ax in time_axes]

    # fixed colour scale + fixed axis limits for the whole animation (so nothing jumps)
    all_d = np.r_[raw_vis.doppler_m_s.values, cmp_vis.doppler_comp.values]
    lim = max(1.0, np.nanpercentile(np.abs(all_d), 98)) if len(all_d) else 1.0
    dnorm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    topdown_limits(ax_raw, ax_cmp, raw_vis.x_m, raw_vis.y_m, cmp_vis.x_w, cmp_vis.y_w)

    # trail (previous frames, faded) under the current frame
    trail_kw = dict(cmap=DIVERGING, norm=dnorm, s=7, alpha=0.2, linewidths=0)
    cur_kw = dict(cmap=DIVERGING, norm=dnorm, s=28, edgecolors=INK_2, linewidths=0.35)
    tr_raw = ax_raw.scatter([], [], c=[], **trail_kw)
    tr_cmp = ax_cmp.scatter([], [], c=[], **trail_kw)
    sc_raw = ax_raw.scatter([], [], c=[], **cur_kw)
    sc_cmp = ax_cmp.scatter([], [], c=[], **cur_kw)
    ax_raw.scatter([0], [0], marker="^", s=60, color=INK)
    # world panel: the radar moves (compensate.py integrates its velocity into px_w, py_w)
    pos = radar_positions(ego)
    pos_arr = np.array([pos.get(f, (0.0, 0.0)) for f in frame_ids])
    path_w, = ax_cmp.plot([], [], color=INK_2, linewidth=1.2, zorder=4)
    radar_w = ax_cmp.scatter([pos_arr[0, 0]], [pos_arr[0, 1]], marker="^", s=60, color=INK, zorder=5)
    which = "moving points" if args.moving_only else "points"
    hide = f", |d| ≥ {args.hide_slow:g} m/s" if args.hide_slow is not None else ""
    style(ax_raw, f"Raw {which}, radar frame{hide}", "y (m, boresight)", "x (m)", size=9.5)
    style(ax_cmp, f"Compensated {which}, ground-fixed (▲ = radar){hide}", "y_w (m)", "x_w (m)", size=9.5)
    style_colorbar(fig.colorbar(sc_raw, cax=cax_dop), "doppler (m/s): blue = approaching, red = receding")
    # status text lives inside the raw panel (needed for fast redrawing)
    status = ax_raw.text(0.02, 0.98, "", transform=ax_raw.transAxes, ha="left", va="top",
                         fontsize=8.5, color=INK, family="monospace",
                         bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))

    fig.suptitle(f"Radar + IMU compensation - {args.points_csv.resolve().parent.name}",
                 x=0.06, ha="left", fontsize=13, color=INK, fontweight="bold", y=0.975)
    if not args.no_show:
        fig.text(0.95, 0.955, "space = pause/resume   ← / → = step (paused)   home = restart",
                 ha="right", fontsize=8.5, color=INK_2)

    animated = cursors + [tr_raw, tr_cmp, sc_raw, sc_cmp, path_w, radar_w, status]

    def stack(by, i):
        """Points of frame i (current) and of the previous --trail frames."""
        cur = by.get(frame_ids[i], empty)
        lo = max(0, i - args.trail)
        trail = [by.get(frame_ids[k], empty) for k in range(lo, i)]
        return cur, (np.vstack(trail) if trail else empty)

    def set_points(sc, P):
        sc.set_offsets(P[:, :2] if len(P) else np.empty((0, 2)))
        sc.set_array(P[:, 2] if len(P) else np.empty(0))

    def draw_frame(i):
        t = frame_t[i]
        for c in cursors:
            c.set_xdata([t, t])
        cur_r, old_r = stack(raw_by, i)
        cur_c, old_c = stack(cmp_by, i)
        set_points(sc_raw, cur_r); set_points(tr_raw, old_r)
        set_points(sc_cmp, cur_c); set_points(tr_cmp, old_c)
        path_w.set_data(pos_arr[:i + 1, 0], pos_arr[:i + 1, 1])
        radar_w.set_offsets(pos_arr[i:i + 1])
        src, spd = ego_by.get(frame_ids[i], ("?", np.nan))
        status.set_text(f"frame {frame_ids[i]:>5}   t = {t:7.2f} s   ({i + 1}/{n})\n"
                        f"ego v: {spd:4.2f} m/s   source: {src}   radar y_w: {pos_arr[i, 1]:+.2f} m\n"
                        f"points: {len(cur_r)} raw / {len(cur_c)} compensated")
        return animated

    # ---- saving to a file: play every frame once, at real-time pace x --speed ----
    med_dt = float(np.median(np.diff(frame_t))) if n > 1 else 0.055
    interval_ms = max(1.0, 1000.0 * med_dt / args.speed)
    if args.save:
        save_video(fig, animated, draw_frame, n, args.save,
                   fps=max(1, round(1000.0 / interval_ms)))

    if args.no_show:
        return

    # ---- live window: loops forever, with pause / step keys ----
    state = {"i": 0, "paused": False}

    def frame_source():
        while True:
            yield state["i"]
            # advance unless paused, or a key just picked the frame to show next
            if not state["paused"] and not state.pop("jumped", False):
                state["i"] = (state["i"] + 1) % n   # loop back to the start at the end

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
    # blit=True: only the cursor lines, points and status text are redrawn each step
    anim = FuncAnimation(fig, draw_frame, frames=frame_source, init_func=lambda: animated,
                         interval=interval_ms, blit=True, cache_frame_data=False)
    plt.show()
    return anim                                     # keep a reference while the window is open


# =============================================================================
# command line
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Plot radar points, IMU and compensated points")
    ap.add_argument("inputs", nargs="+",
                    help="a session (C18R01, a folder name, or a folder path) - "
                         "or points.csv imu.csv points_compensated.csv")
    ap.add_argument("--last-frames", type=int, default=30,
                    help="static plot: frames shown in the top-down panels (default 30)")
    ap.add_argument("--snr-min", type=float, default=0.0,
                    help="drop radar points below this SNR (TI units) in all radar panels (default 0 = keep all)")
    ap.add_argument("--moving-only", action="store_true",
                    help="top-down panels: show only clear movers (is_mover), walls removed")
    ap.add_argument("--hide-slow", type=float, nargs="?", const=0.15, default=None, metavar="X",
                    help="top-down panels: hide points with |doppler| < X m/s "
                         "(default X = 0.15 when the flag is given without a number)")
    ap.add_argument("--ego", type=Path, default=None,
                    help="ego_velocity.csv (default: next to compensated_csv)")
    ap.add_argument("--out", type=Path, default=None,
                    help="static plot: output PNG (default: compensation_plot.png next to points_compensated.csv)")
    ap.add_argument("--no-show", action="store_true", help="don't open a window")
    # animation
    ap.add_argument("--animate", action="store_true",
                    help="step through the recording one radar frame at a time")
    ap.add_argument("--start", type=float, default=None, help="animation: start time (s since start)")
    ap.add_argument("--end", type=float, default=None, help="animation: end time (s since start)")
    ap.add_argument("--speed", type=float, default=1.0, help="animation: playback speed, 1 = real time")
    ap.add_argument("--step", type=int, default=1, help="animation: show every Nth frame (default 1)")
    ap.add_argument("--trail", type=int, default=0,
                    help="animation: also show the previous N frames, faded (default 0)")
    ap.add_argument("--save", type=Path, default=None,
                    help="animation: write to .mp4 (needs ffmpeg) or .gif")
    args = ap.parse_args()
    if len(args.inputs) == 1:
        # a session: raw files from its campaign_data folder, compensate.py's outputs
        # (and this script's PNG) in test_compensate\results\<session> - see sessions.py
        from sessions import session_files, results_dir
        folder, args.points_csv, args.imu_csv = session_files(args.inputs[0])
        out = results_dir(folder)
        args.compensated_csv = out / "points_compensated.csv"
        if not args.compensated_csv.exists():
            ap.error(f"{args.compensated_csv} not found - run compensate.py {args.inputs[0]} first")
        args.out = args.out or out / "compensation_plot.png"
    elif len(args.inputs) == 3:
        args.points_csv, args.imu_csv, args.compensated_csv = map(Path, args.inputs)
    else:
        ap.error("give one session, or points.csv imu.csv points_compensated.csv")
    for p in (args.points_csv, args.imu_csv, args.compensated_csv):
        if not p.exists():
            ap.error(f"file not found: {p}")
    if args.animate and args.no_show and not args.save:
        ap.error("--animate with --no-show does nothing unless you also give --save PATH")
    if args.speed <= 0 or args.step < 1 or args.trail < 0:
        ap.error("--speed must be > 0, --step >= 1, --trail >= 0")
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D = load(args)
    if args.animate:
        animate(args, D, plt)
    else:
        static_plot(args, D, plt)


if __name__ == "__main__":
    main()