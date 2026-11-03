r"""
3D view: all points vs. moving points, from compensate.py's output - either as one
static picture, or as an animation one radar frame at a time.

  Left : every point, ground-fixed (x_w right, y_w forward, z_w up)  - walls + movers
  Right: only the moving points (is_mover)                            - walls removed
  Below: points per frame over time (all vs. moving), with a cursor when animating
Both 3D panels use the same axes, true proportions (1 m is 1 m on every axis) and the
same colour scale (compensated doppler: blue = approaching, red = receding, grey =
~still), and show the radar (triangle) and its path. Drag either panel with the mouse
to turn the view; the other panel follows.

Same data and options as plot_movers.py / plot_movers_front.py / plot_movers_side.py,
plus the viewing angle. Needs plot_movers.py, plot_compensation.py and sessions.py in
the same folder.

Usage (Windows, from the repo root):
  Static picture (saves movers_3d.png next to points_compensated.csv and opens a window):
    .\.venv\Scripts\python.exe .\test_compensate\plot_movers_3d.py C42R02
  Animation:
    .\.venv\Scripts\python.exe .\test_compensate\plot_movers_3d.py C42R02 --animate --trail 8
  Animation saved to a video:
    ... --animate --trail 8 --save
        the window opens and plays; when you CLOSE it, the video is saved as movers_3d.mp4
        next to points_compensated.csv, seen from the angle you left the view at
    ... --animate --trail 8 --save --no-show
        no window: just saves the video (from --elev / --azim)
    ... --save .\test_compensate\results\my_video.mp4     (or .gif) to choose the file
    --spin 6 makes the view slowly turn in the video (.mp4 needs ffmpeg: pip install imageio-ffmpeg)

Options
  --min-speed X   moving = |doppler_comp| > X m/s, instead of the is_mover column
  --snr-min X     drop points with snr_ti_units below X
  --ego PATH      ego_velocity.csv (default: next to points_compensated.csv)
  --elev DEG      viewing angle above the floor (default 20; 90 = straight down = top view)
  --azim DEG      viewing direction around the vertical (default -60; -90 = from behind the radar)
  --no-show       don't open a window
  Static only:    --last-frames N  frames drawn together (default 0 = the whole recording)
                  --out PATH       output PNG (default movers_3d.png next to the CSV)
  Animation only: --start S --end S --speed X --step N --trail N
                  --save [PATH]    save the animation as a video when the window is closed
                                   (right away with --no-show); no PATH = movers_3d.mp4
                  (same meaning as in plot_compensation.py)
                  --spin DEG_PER_S turn the view this fast while playing (default 0 = still)
  Keys while the animation window is open:
    space = pause / resume,  right / left = next / previous frame (paused),  home = restart
    (dragging with the mouse turns the view, also while paused)
Notes
  * Speed: only the moving parts are redrawn each frame (~4x faster than redrawing the
    whole figure). --spin is slower, because the 3D boxes then change every frame. The
    saved video always plays at real speed whatever the rendering speed.
  * z_w = 0 is the radar's height at the first frame (see compensate.py: INTEGRATE_HEIGHT).
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib

from plot_compensation import (BLUE, INK, INK_2, GRID, SURFACE, DIVERGING, style, style_colorbar,
                               find_ffmpeg, FFMPEG_MISSING)
from plot_movers import load, colour_norm, GREY_LINE

PANE = "#f3f2ef"                                   # 3D back walls, a shade darker than the page


# =============================================================================
# layout
# =============================================================================
def limits3d(df, fr):
    """Per-axis limits covering nearly all points (0.5-99.5 percentile) and the radar path."""
    out = []
    for col, pcol in (("x_w", "px_w"), ("y_w", "py_w"), ("z_w", "pz_w")):
        lo, hi = np.nanpercentile(df[col].values, [0.5, 99.5])
        lo, hi = min(lo, fr[pcol].min() - 0.25), max(hi, fr[pcol].max() + 0.25)
        out.append((np.floor(lo * 2) / 2 - 0.25, np.ceil(hi * 2) / 2 + 0.25))
    return out


def style3d(ax, title, lims, elev, azim, size=10.5):
    """The plot_compensation look, adapted to a 3D axes."""
    ax.set_title(title, loc="left", fontsize=size, color=INK, fontweight="bold")
    for axis, (lo, hi), lab in zip((ax.xaxis, ax.yaxis, ax.zaxis), lims,
                                   ("x_w (m, right)", "y_w (m, forward)", "z_w (m, up)")):
        axis.set_pane_color(matplotlib.colors.to_rgba(PANE))
        axis.pane.set_edgecolor(GRID)
        axis.label.set_color(INK_2)
        axis.label.set_fontsize(9)
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
    ax.set_xlabel("x_w (m, right)"); ax.set_ylabel("y_w (m, forward)"); ax.set_zlabel("z_w (m, up)")
    try:                                                # true proportions: 1 m looks like 1 m,
        ax.set_box_aspect([hi - lo for lo, hi in lims], zoom=1.15)  # zoomed to fill the panel
    except TypeError:                                   # matplotlib older than 3.6: no zoom
        ax.set_box_aspect([hi - lo for lo, hi in lims])
    ax.tick_params(colors=INK_2, labelsize=7, pad=1)
    ax.view_init(elev=elev, azim=azim)


def make_figure(plt, df, fr, title, args):
    lims = limits3d(df, fr)
    with plt.rc_context({"grid.color": GRID, "grid.linewidth": 0.6}):
        fig = plt.figure(figsize=(16, 9), facecolor=SURFACE)
        # 3D panels: [panel, gap, panel, gap, colourbar] so axis labels don't run into neighbours
        top = fig.add_gridspec(1, 5, width_ratios=[1, 0.06, 1, 0.07, 0.022], wspace=0.0,
                               left=0.01, right=0.95, top=0.9, bottom=0.31)
        ax_all = fig.add_subplot(top[0, 0], projection="3d", facecolor=SURFACE)
        ax_mov = fig.add_subplot(top[0, 2], projection="3d", facecolor=SURFACE)
        cax = fig.add_subplot(top[0, 4])
        # timeline: its own margins, with room for its axis label
        ax_cnt = fig.add_subplot(fig.add_gridspec(1, 1, left=0.05, right=0.95, top=0.24, bottom=0.07)[0, 0])
    # points per frame: all vs moving (same unit, one axis)
    ax_cnt.plot(fr.t, fr.n_all, color=GREY_LINE, linewidth=1.2, label="all points")
    ax_cnt.plot(fr.t, fr.n_mov, color=BLUE, linewidth=1.6, label="moving points")
    ax_cnt.set_ylim(0, max(1, fr.n_all.max()) * 1.15)
    ax_cnt.legend(loc="upper left", ncol=2, fontsize=8, frameon=False, labelcolor=INK_2)
    style(ax_cnt, "Points per radar frame", "points", "time since start (s)")
    fig.suptitle(title, x=ax_cnt.get_position().x0, ha="left", fontsize=13, color=INK,
                 fontweight="bold", y=0.975)
    link_views(fig, ax_all, ax_mov)
    return fig, ax_all, ax_mov, cax, ax_cnt, lims


def link_views(fig, a, b):
    """Turning one 3D panel with the mouse turns the other the same way."""
    def sync(event):
        if event.inaxes is a:
            b.view_init(elev=a.elev, azim=a.azim)
        elif event.inaxes is b:
            a.view_init(elev=b.elev, azim=b.azim)
        else:
            return
        fig.canvas.draw_idle()
    fig.canvas.mpl_connect("motion_notify_event", lambda e: sync(e) if e.button else None)
    fig.canvas.mpl_connect("button_release_event", sync)


def draw_radar(ax, P, **kw):
    """Radar path (line) and where it is now (triangle). Returns (line, marker)."""
    line, = ax.plot(P[:, 0], P[:, 1], P[:, 2], color=INK_2, linewidth=1.3, zorder=4, **kw)
    mark, = ax.plot(P[-1:, 0], P[-1:, 1], P[-1:, 2], marker="^", markersize=9, color=INK,
                    linestyle="", zorder=5, **kw)
    return line, mark


# =============================================================================
# static picture
# =============================================================================
def static_plot(args, df, fr, rule, plt):
    frames = fr.index.values
    if args.last_frames > 0:
        frames = frames[-args.last_frames:]
    win = df[df.frame_num.isin(frames)]
    win = win.reindex(win.doppler_comp.abs().sort_values().index)   # movers drawn last
    mov = win[win.moving]
    norm = colour_norm(df)
    name = args.compensated_csv.resolve().parent.name
    fig, ax_all, ax_mov, cax, ax_cnt, lims = make_figure(
        plt, df, fr, f"All points vs. moving points (3D) - {name}", args)

    n = len(win)
    size = 6 if n <= 3000 else max(0.8, 6 * np.sqrt(3000 / n))     # shrink markers for many points
    kw = dict(cmap=DIVERGING, norm=norm, linewidths=0, depthshade=False)
    sc = ax_all.scatter(win.x_w, win.y_w, win.z_w, c=win.doppler_comp, s=size, **kw)
    ax_mov.scatter(mov.x_w, mov.y_w, mov.z_w, c=mov.doppler_comp, s=max(size, 3), **kw)
    P = fr.loc[frames, ["px_w", "py_w", "pz_w"]].values
    for ax in (ax_all, ax_mov):
        draw_radar(ax, P)
    pct = 100 * len(mov) / max(1, n)
    style3d(ax_all, f"All points ({n:,}, {len(frames)} frames)", lims, args.elev, args.azim)
    style3d(ax_mov, f"Moving points only ({len(mov):,} = {pct:.0f}%, {rule})", lims, args.elev, args.azim)
    style_colorbar(fig.colorbar(sc, cax=cax), "compensated doppler (m/s): blue = approaching, red = receding")
    if len(frames) < len(fr):
        ax_cnt.axvspan(fr.t.loc[frames[0]], fr.t.loc[frames[-1]], color=BLUE, alpha=0.08, linewidth=0)

    out = args.out or args.compensated_csv.with_name("movers_3d.png")
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    print(f"wrote {out}")
    if not args.no_show:
        plt.show()


# =============================================================================
# animation: one radar frame at a time
# =============================================================================
class FastDraw:
    """Redraws only what changes each frame, over a saved picture of everything else.

    Drawing the 3D boxes, grids, tick labels and the timeline takes most of the time
    (~50 of ~65 ms per frame), but they don't change while the view stays put. So the
    figure is drawn once WITHOUT the moving parts (points, radar path, cursor, frame
    counter), kept as a background picture, and each frame only the moving parts are
    drawn on top (~4x faster, same picture). When the view turns (--spin) the 3D panels
    are redrawn each frame over a background of just the timeline/colour bar/titles.
    Any full redraw (window resized, view dragged with the mouse) refreshes the background.
    """

    def __init__(self, fig, axes3d, moving):
        self.fig, self.axes3d, self.moving = fig, axes3d, moving
        self.bg = self.bg_static = None
        self._capturing = False
        for a in moving:
            a.set_animated(True)                   # left out of normal (full) redraws
        fig.canvas.mpl_connect("draw_event", self._on_draw)

    def _on_draw(self, event):
        if self._capturing:
            return
        self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        self.bg_static = None                      # the panel-less background may be stale too
        self._draw_moving()                        # a full redraw leaves the moving parts out

    def _capture_static(self):
        """Background without the 3D panels (used while the view turns)."""
        self._capturing = True
        for ax in self.axes3d:
            ax.set_visible(False)
        self.fig.canvas.draw()
        self.bg_static = self.fig.canvas.copy_from_bbox(self.fig.bbox)
        for ax in self.axes3d:
            ax.set_visible(True)
        self._capturing = False

    def _draw_moving(self):
        for a in self.moving:
            if hasattr(a, "do_3d_projection"):     # 3D scatter: project with the current view
                a.do_3d_projection()
            self.fig.draw_artist(a)

    def paint(self, view_changed=False, blit=True):
        """Show the current frame. view_changed: the 3D view turned since the last frame."""
        canvas = self.fig.canvas
        if self.bg is None:
            canvas.draw()                          # first time: the draw_event saves the background
        if view_changed:
            if self.bg_static is None:
                self._capture_static()
            canvas.restore_region(self.bg_static)
            for ax in self.axes3d:                 # boxes, grids and ticks at the new angle
                self.fig.draw_artist(ax)
        else:
            canvas.restore_region(self.bg)
        self._draw_moving()
        if blit:
            canvas.blit(self.fig.bbox)


def check_save_path(path):
    """Fail early (before the window opens) if the video can't be written; returns ffmpeg."""
    suffix = path.suffix.lower()
    if suffix not in (".mp4", ".m4v", ".mov", ".gif"):
        raise SystemExit("--save must end in .mp4 or .gif")
    if suffix == ".gif":
        return None
    ffmpeg = find_ffmpeg()
    if ffmpeg is None:
        raise SystemExit(FFMPEG_MISSING)
    return ffmpeg


def save_video_3d(fig, draw_frame, n, path, fps, fast, spinning):
    """Write the animation to .mp4 (ffmpeg) or .gif (Pillow), drawing each frame with
    FastDraw (only the moving parts, or the 3D panels too when the view turns)."""
    import subprocess
    from PIL import Image

    suffix = path.suffix.lower()
    ffmpeg = check_save_path(path)
    if suffix == ".gif" and n > 600:
        print(f"warning: {n} frames is a very large GIF - consider .mp4, or --start/--end/--step")
    canvas = fig.canvas
    fast.paint(blit=False)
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
        draw_frame(i)
        fast.paint(view_changed=spinning, blit=False)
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
    print(f"wrote {path}")


def animate(args, df, fr, rule, plt):
    sel = fr
    if args.start is not None:
        sel = sel[sel.t >= args.start]
    if args.end is not None:
        sel = sel[sel.t <= args.end]
    sel = sel.iloc[::args.step]
    if sel.empty:
        raise SystemExit("no radar frames in the chosen --start / --end range")
    frame_ids, frame_t = sel.index.values, sel.t.values
    P = sel[["px_w", "py_w", "pz_w"]].values
    n = len(frame_ids)

    cols = ["x_w", "y_w", "z_w", "doppler_comp"]
    by = {f: g[cols].values for f, g in df.groupby("frame_num")}
    by_mov = {f: g[cols].values for f, g in df[df.moving].groupby("frame_num")}
    empty = np.empty((0, 4))
    norm = colour_norm(df)
    name = args.compensated_csv.resolve().parent.name
    fig, ax_all, ax_mov, cax, ax_cnt, lims = make_figure(
        plt, df, fr, f"All points vs. moving points (3D) - {name}", args)
    if args.start is not None or args.end is not None:
        ax_cnt.set_xlim(frame_t[0] - 0.5, frame_t[-1] + 0.5)
    cursor = ax_cnt.axvline(frame_t[0], color=INK, linewidth=1.2)

    trail_kw = dict(cmap=DIVERGING, norm=norm, s=4, alpha=0.25, linewidths=0, depthshade=False)
    cur_kw = dict(cmap=DIVERGING, norm=norm, s=18, edgecolors=INK_2, linewidths=0.25, depthshade=False)
    layers = {}
    for key, ax in (("all", ax_all), ("mov", ax_mov)):
        layers[key + "_tr"] = ax.scatter([], [], [], c=[], **trail_kw)
        layers[key + "_cur"] = ax.scatter([], [], [], c=[], **cur_kw)
        layers[key + "_path"], layers[key + "_radar"] = draw_radar(ax, P[:1])
    style3d(ax_all, "All points, ground-fixed (▲ = radar)", lims, args.elev, args.azim, size=10)
    style3d(ax_mov, f"Moving points only ({rule})", lims, args.elev, args.azim, size=10)
    style_colorbar(fig.colorbar(layers["all_cur"], cax=cax),
                   "compensated doppler (m/s): blue = approaching, red = receding")
    # frame counter top right (clear of the panel titles); key help bottom right
    status = fig.text(0.95, 0.985, "", ha="right", va="top", fontsize=8.5, color=INK, family="monospace",
                      bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))
    if not args.no_show:
        keys_help = fig.text(0.95, 0.008, "space = pause/resume   ← / → = step (paused)   home = restart   drag = turn view"
                 + ("   close the window to save the video" if args.save else ""),
                 ha="right", va="bottom", fontsize=8.5, color=INK_2)

    med_dt = float(np.median(np.diff(frame_t))) if n > 1 else 0.055
    moving = [cursor, status] + list(layers.values())
    fast = FastDraw(fig, [ax_all, ax_mov], moving)

    def stack(d, i):
        cur = d.get(frame_ids[i], empty)
        old = [d.get(frame_ids[k], empty) for k in range(max(0, i - args.trail), i)]
        return cur, (np.vstack(old) if old else empty)

    def set_points(sc, A):
        sc._offsets3d = (A[:, 0], A[:, 1], A[:, 2])
        sc.set_array(A[:, 3])

    def draw_frame(i):
        cursor.set_xdata([frame_t[i], frame_t[i]])
        for key, d in (("all", by), ("mov", by_mov)):
            cur, old = stack(d, i)
            set_points(layers[key + "_cur"], cur)
            set_points(layers[key + "_tr"], old)
            layers[key + "_path"].set_data_3d(P[:i + 1, 0], P[:i + 1, 1], P[:i + 1, 2])
            layers[key + "_radar"].set_data_3d(P[i:i + 1, 0], P[i:i + 1, 1], P[i:i + 1, 2])
        if args.spin:                              # turn the view a little each frame
            az = args.azim + args.spin * (frame_t[i] - frame_t[0])
            for ax in (ax_all, ax_mov):
                ax.view_init(elev=ax_all.elev, azim=az)
        n_all, n_mov = len(by.get(frame_ids[i], empty)), len(by_mov.get(frame_ids[i], empty))
        status.set_text(f"frame {frame_ids[i]:>5}   t = {frame_t[i]:7.2f} s   ({i + 1}/{n})   "
                        f"points: {n_all} all / {n_mov} moving")
        return []

    fps = max(1, round(args.speed / med_dt))
    if args.save and args.no_show:                 # no window: save right away
        save_video_3d(fig, draw_frame, n, args.save, fps, fast, bool(args.spin))
    if args.no_show:
        return

    state = {"i": 0, "paused": False, "shown": -1}
    can_blit = getattr(fig.canvas, "supports_blit", False)

    def tick():
        """Timer callback: show the current frame, then move on unless paused."""
        i = state["i"]
        if i != state["shown"] or args.spin:
            draw_frame(i)
            if can_blit:
                fast.paint(view_changed=bool(args.spin))
            else:                                  # backends without blitting: plain redraw
                for a in moving:
                    a.set_animated(False)
                fig.canvas.draw_idle()
            state["shown"] = i
        if not state["paused"] and not state.pop("jumped", False):
            state["i"] = (i + 1) % n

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
    timer = fig.canvas.new_timer(interval=max(1, int(1000.0 * med_dt / args.speed)))
    timer.add_callback(tick)
    timer.start()
    if args.save:
        print(f"playing - close the window to save the video to {args.save}")
    plt.show()
    timer.stop()
    if args.save:
        # The window is gone: draw the video off-screen instead, from the angle the view was
        # left at (the moving parts are put back in place by draw_frame for every frame).
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        FigureCanvasAgg(fig)
        keys_help.set_visible(False)               # the key help means nothing in a video
        fast.bg = fast.bg_static = None
        args.elev, args.azim = ax_all.elev, ax_all.azim
        for ax in (ax_all, ax_mov):
            ax.view_init(elev=args.elev, azim=args.azim)
        save_video_3d(fig, draw_frame, n, args.save, fps, fast, bool(args.spin))
    return timer


# =============================================================================
# command line
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="All points vs. moving points in 3D, from compensate.py output")
    ap.add_argument("compensated_csv",
                    help="a session (C42R02, a folder name, or a folder path) - "
                         "or a points_compensated.csv from compensate.py")
    ap.add_argument("--min-speed", type=float, default=None,
                    help="moving = |doppler_comp| > X m/s (default: use the is_mover column)")
    ap.add_argument("--snr-min", type=float, default=0.0, help="drop points below this SNR (TI units)")
    ap.add_argument("--ego", type=Path, default=None, help="ego_velocity.csv (default: next to the CSV)")
    ap.add_argument("--elev", type=float, default=20.0, help="viewing angle above the floor, degrees (default 20)")
    ap.add_argument("--azim", type=float, default=-60.0,
                    help="viewing direction around the vertical, degrees (default -60; -90 = from behind)")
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
    ap.add_argument("--spin", type=float, default=0.0,
                    help="animation: turn the view this many degrees per second of recording (default 0)")
    ap.add_argument("--save", nargs="?", const="auto", default=None, metavar="PATH",
                    help="animation: save as a video when the window is closed (right away with --no-show); "
                         "PATH ends in .mp4 or .gif; no PATH = movers_3d.mp4 next to the CSV")
    args = ap.parse_args()
    given = args.compensated_csv
    args.compensated_csv = Path(given)
    if not args.compensated_csv.is_file():
        # a session: use compensate.py's output in test_compensate\results\<session> (sessions.py)
        from sessions import find_session, results_dir
        args.compensated_csv = results_dir(find_session(given)) / "points_compensated.csv"
        if not args.compensated_csv.exists():
            ap.error(f"{args.compensated_csv} not found - run compensate.py {given} first")
    if args.save is not None:
        args.save = (args.compensated_csv.with_name("movers_3d.mp4") if args.save == "auto" else Path(args.save))
        if not args.animate:
            ap.error("--save makes a video of the animation - add --animate")
        check_save_path(args.save)                 # no ffmpeg? say so now, not after watching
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