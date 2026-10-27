r"""
Radar + IMU ego-motion compensation for the leash-mounted AWR6843AOP.
(Version WITHOUT a Kalman filter.)

Inputs  : points.csv (radar point cloud, one row per point)
          imu.csv    (quaternion + gyro + accel, same Pi monotonic clock)
Outputs : points_compensated.csv  (original columns + world-frame xyz,
                                   ego-compensated doppler, static flag)
          ego_velocity.csv         (per-radar-frame sensor velocity + where it came from)

Pipeline
  1. Time alignment     - interpolate IMU attitude (SLERP) at each radar frame time
  2. Attitude comp      - rotate every point into a world frame that matches the radar's
                          own axes at the first frame (START_ALIGNED_WORLD), so only
                          turns/tilts made after the start move the scene
  3. Ego velocity       - smooth curve through the per-frame radar fits:
                            a) every frame: RANSAC fit of the radar's own velocity
                            b) throw away impossible fits (faster than MAX_SPEED) and
                               spikes that disagree with their neighbours
                            c) "anchors" = the surviving fits (+ still frames at v = 0 if
                               STILL_ANCHORS)
                            d) each frame's v = Gaussian-weighted average of the anchors
                               around it (SMOOTH_SIGMA_S), which both smooths the fits and
                               fills the gaps between them (SMOOTH_SIGMA_S = 0: no smoothing,
                               straight lines across gaps only); still frames stay exactly 0;
                               no anchor within MAX_GAP_S -> v = 0 (left uncompensated)
  4. Doppler comp       - doppler_comp = doppler + u . v_sensor   (u = unit vector to point)
                          -> stationary world objects go to ~0, real movers keep their speed

Usage (Windows, from the repo root):
  .\.venv\Scripts\python.exe .\test_compensate\compensate.py .\test_compensate\points.csv .\test_compensate\imu.csv
  -> outputs are written to the points.csv folder unless --out-dir is given.

!! Fill in R_IMU_FROM_RADAR below for your board before trusting the
   world-frame positions. See notes at bottom.
"""
# =============================================================================
# IMPORTS
# =============================================================================
import argparse                      # reads the command-line arguments (file paths, --out-dir)
from pathlib import Path             # file paths that work on both Windows and Linux
import numpy as np                   # vectors, matrices, least squares
import pandas as pd                  # reading / writing the CSV files as tables
# Rotation: represents a 3D rotation (built here from the IMU quaternion) and can
#           apply it to vectors, invert it, combine it with other rotations.
# Slerp:    "spherical linear interpolation" - smoothly blends between two
#           orientations, so we can ask "what was the orientation at time t?"
#           even when t falls between two IMU samples.
from scipy.spatial.transform import Rotation as R, Slerp


# =============================================================================
# CONFIGURATION
# Everything you might want to tune or calibrate lives here.
# =============================================================================

# Rotation that takes a vector in RADAR axes (TI: x right, y boresight, z up)
# into IMU axes.  p_imu = R_IMU_FROM_RADAR @ p_radar.
# TODO: measure on the physical device. Identity = axes printed on both boards agree.
#
# Why it matters: the IMU tells us how the *IMU chip* is oriented. To know how
# the *radar* is oriented we also need to know how the radar board is rotated
# relative to the IMU chip inside the enclosure. Each row says which radar axis
# (and sign) lines up with that IMU axis. Example: if the radar's boresight (y)
# points along the IMU's -x axis, the first row would contain -1 in the y column.
R_IMU_FROM_RADAR = np.eye(3)

TIME_OFFSET_S = 0.0          # add to radar timestamps to line up with IMU (calibrate)
                             # (e.g. if radar frames reach the Pi 30 ms later than
                             #  they were measured, set this to -0.030)
G = 9.81                     # gravity, m/s^2 (only used by the still detector)

# --- "is the device still?" detection ---
ZUPT_GYRO = 0.05             # rad/s   : below this (and accel ~= g) => sensor is still
ZUPT_ACC = 0.25              # m/s^2   : | |a| - g | tolerance for still detection
STILL_MIN_S = 0.3            # s       : the device only counts as still once it has stayed
                             #           still this long - stops single quiet IMU samples in
                             #           the middle of real motion from forcing v = 0

# --- radar-only velocity fit (RANSAC) ---
RANSAC_THR = 0.11            # m/s     : ~1.5 doppler bins (bin = 0.0703 m/s on this config)
                             #           a point "agrees" with a velocity guess if its
                             #           measured doppler is within this of the prediction
RANSAC_MIN_PTS = 8           # frames with fewer points than this are not fitted at all
RANSAC_MIN_INLIER = 0.6      # the fit is only used if >= 60 % of points agree with it

# --- which "world" frame to output positions in ---
# True  -> world frame = the radar's own axes at the FIRST radar frame. A still device
#          gives x_w,y_w,z_w identical to x,y,z; turning/tilting afterwards shows up
#          as the scene rotating the opposite way. (z_w is the radar's up at the start,
#          so if the device starts tilted, that tilt is kept as the baseline.)
# False -> the IMU's own world frame: z_w = true up (opposite gravity), x_w/y_w set by
#          the IMU's reference heading (magnetic north or its startup heading).
# Doppler compensation is the same either way - this only changes x_w, y_w, z_w.
START_ALIGNED_WORLD = True

# --- smoothing / interpolating the ego velocity between frames ---
MAX_SPEED = 3.0              # m/s     : a radar fit faster than this is impossible for a
                             #           person walking a dog -> thrown away
SPIKE_WIN_S = 0.5            # s       : spike check looks at fits within +/- this much time
SPIKE_THR = 1.0              # m/s     : a fit further than this from the median of its
                             #           neighbours is a spike -> thrown away
                             #           (set to a huge number, e.g. 99, to turn spike removal off)
SMOOTH_SIGMA_S = 0.1         # s       : width of the Gaussian smoothing window (std dev).
                             #           bigger = smoother but slower to follow real changes.
                             #           0 = no smoothing: keep each frame's own fit and only
                             #           fill the gaps with straight lines between fits.
                             #           On test_compensate (hand-waved, not walking):
                             #             0    -> most accurate, jumpiest
                             #             0.1  -> about half as jumpy, a bit less accurate
                             #             0.25 -> very smooth, noticeably less accurate
                             #           Re-check this on a real walking recording.
MAX_GAP_S = 0.5              # s       : if the nearest anchor is further away than this,
                             #           don't guess - use v = 0 (no compensation)
STILL_ANCHORS = False        # True    : still frames also count as v = 0 anchors, so the curve
                             #           ramps down into a stop. Off by default: when the
                             #           still flag flickers during slow hand motion, those
                             #           zeros drag real velocities down.
SMOOTH_CAUSAL = False        # False   : use frames before AND after (best for recorded data)
                             # True    : use only frames before (what a live device could do)

# --- output labelling ---
STATIC_THR = 0.15            # m/s     : |doppler_comp| below this => stationary in world

# Random number generator for RANSAC's random point picks. A fixed seed (0)
# means the script gives the exact same answer every time you run it.
rng = np.random.default_rng(0)


# =============================================================================
# RADAR-ONLY VELOCITY FIT
# =============================================================================
def ransac_ego_velocity(U, d):
    """Fit sensor velocity v (radar frame) from static points: d_i = -u_i . v.

    Inputs
      U : (N, 3) array, row i = unit vector from the radar to point i
      d : (N,)   array, measured radial doppler of point i (m/s, negative = approaching)

    Returns
      v           : (3,) estimated radar velocity in radar axes, or None if no fit
      inlier_frac : fraction of the frame's points that agree with v (0..1)

    Idea: every STATIONARY object obeys  d_i = -u_i . v , where v is the radar's
    own velocity. Stack all points and that is a linear system  d = -U v  with
    3 unknowns. Moving objects (people, dogs, cars) break the rule, so RANSAC is
    used to find the velocity that the largest group of points agrees on - that
    group is assumed to be the stationary scene.
    """
    # Give up (return "no fit") if:
    #  - there are too few points to trust a fit, or
    #  - the points all lie in roughly the same direction. Then U^T U is nearly
    #    singular (large condition number) and some component of v cannot be
    #    determined - e.g. if every point is straight ahead, sideways motion is
    #    invisible to all of them.
    if len(d) < RANSAC_MIN_PTS or np.linalg.cond(U.T @ U) > 200:
        return None, 0.0

    best = None                                    # boolean mask of the best agreeing set so far
    for _ in range(60):                            # 60 random trials
        # pick 3 different points at random (3 equations -> 3 unknowns)
        s = rng.choice(len(d), 3, replace=False)
        # solve  -U[s] v = d[s]  for v (exactly determined; lstsq also copes if
        # the 3 directions happen to be nearly parallel)
        v, *_ = np.linalg.lstsq(-U[s], d[s], rcond=None)
        # predicted doppler of EVERY point if v were the true velocity is -U v.
        # A point "agrees" (is an inlier) if prediction and measurement are close.
        inl = np.abs(-U @ v - d) < RANSAC_THR
        # keep whichever trial got the most points to agree
        if best is None or inl.sum() > best.sum():
            best = inl

    # Refit using ALL the agreeing points (least squares over N equations), which
    # averages out the noise much better than the 3-point guess.
    v, *_ = np.linalg.lstsq(-U[best], d[best], rcond=None)
    # Recount the agreeing points for the refined velocity.
    inl = np.abs(-U @ v - d) < RANSAC_THR
    return v, inl.mean()                           # mean of a boolean mask = fraction True


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def main(points_csv, imu_csv, out_dir):
    # -------------------------------------------------------------------------
    # STEP 1: load both CSVs and prepare the IMU data
    # -------------------------------------------------------------------------
    pts = pd.read_csv(points_csv)                  # one row per radar point
    # one row per IMU sample; duplicate timestamps would break the interpolation
    imu = pd.read_csv(imu_csv).drop_duplicates("host_monotonic_ns")

    # Drop IMU rows whose quaternion is not a valid rotation. A rotation quaternion
    # must have length 1. The BNO08x reports all zeros (length 0) for its first
    # sample(s), before its sensor fusion has produced an orientation; scipy cannot
    # build a rotation from that and raises "Found zero norm quaternions".
    q_norm = np.linalg.norm(imu[["quat_i", "quat_j", "quat_k", "quat_real"]].values, axis=1)
    bad = ~np.isfinite(q_norm) | (np.abs(q_norm - 1.0) > 0.1)
    if bad.any():
        print(f"dropped {bad.sum()} IMU row(s) with an invalid quaternion "
              f"(e.g. all zeros at startup)")
        imu = imu[~bad]

    # Both files are stamped with the Pi's monotonic clock in nanoseconds,
    # so they share one timeline. Convert to seconds.
    t_imu = imu.host_monotonic_ns.values / 1e9

    # Orientation for every IMU sample. scipy expects quaternions as
    # (x, y, z, w) = (i, j, k, real), which matches the CSV column order.
    # q_wi rotates a vector from IMU axes into the WORLD frame (z = up).
    q_wi = R.from_quat(imu[["quat_i", "quat_j", "quat_k", "quat_real"]].values)  # IMU->world, z up
    gyro = imu[["gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s"]].values         # (N, 3) rad/s, IMU axes
    acc = imu[["accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2"]].values          # (N, 3) m/s^2, IMU axes

    # Mark each IMU sample as "still" when BOTH:
    #   - rotation rate is tiny (|gyro| < 0.05 rad/s), and
    #   - the accelerometer magnitude is ~g (nothing but gravity acting).
    # Result is a boolean array, one entry per IMU sample.
    # (The accelerometer is ONLY used here now - it is no longer integrated.)
    still = (np.linalg.norm(gyro, axis=1) < ZUPT_GYRO) & \
            (np.abs(np.linalg.norm(acc, axis=1) - G) < ZUPT_ACC)

    # Debounce: keep only runs of "still" samples that last at least STILL_MIN_S.
    # Shorter runs are momentary pauses inside real motion -> treat them as moving.
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))   # run starts/ends
    for a, b in zip(edges[::2], edges[1::2]):                          # still[a:b] is one run
        if t_imu[b - 1] - t_imu[a] < STILL_MIN_S:
            still[a:b] = False

    # Interpolator: slerp(t) returns the orientation at any time t inside the
    # IMU recording, smoothly blended between the two nearest samples.
    slerp = Slerp(t_imu, q_wi)

    # The fixed radar->IMU mounting rotation as a scipy Rotation object.
    R_ir = R.from_matrix(R_IMU_FROM_RADAR)

    # ---- baseline: the device's orientation at the first radar frame ----
    # The IMU reports orientation relative to ITS OWN reference (a reference
    # heading + gravity), so even a perfectly still device gets rotated by
    # however it happens to be pointing (e.g. yaw -88 deg, pitch 7 deg).
    # With START_ALIGNED_WORLD = True we undo that starting orientation, so the
    # world frame IS the radar frame at the start of the recording, and only
    # turns/tilts made AFTER the start show up in x_w, y_w, z_w.
    t_frames = np.unique(pts.host_monotonic_ns.values) / 1e9 + TIME_OFFSET_S
    t_frames = t_frames[(t_frames >= t_imu[0]) & (t_frames <= t_imu[-1])]
    if START_ALIGNED_WORLD and len(t_frames):
        R_base = slerp(t_frames[0]) * R_ir         # radar -> IMU-world at the first frame
        R_base_inv = R_base.inv()                  # IMU-world -> "radar at start"
        ypr0 = R_base.as_euler("ZYX", degrees=True)
        print(f"world frame aligned to the radar at the first frame "
              f"(removed yaw {ypr0[0]:.1f}, pitch {ypr0[1]:.1f}, roll {ypr0[2]:.1f} deg)")
    else:
        R_base_inv = R.identity()                  # keep the IMU's own world frame

    # -------------------------------------------------------------------------
    # STEP 2: per radar frame - geometry, still/moving, radar velocity fit
    # -------------------------------------------------------------------------
    frames = []                                    # one dict per radar frame

    # Every point from the same radar frame shares a timestamp and frame number,
    # so grouping by both gives one group (g) per frame, in time order.
    for (t_ns, fnum), g in pts.groupby(["host_monotonic_ns", "frame_num"], sort=True):
        t = t_ns / 1e9 + TIME_OFFSET_S             # frame time in seconds, shifted onto the IMU clock
        # skip frames that fall outside the IMU recording (can't look up orientation)
        if t < t_imu[0] or t > t_imu[-1]:
            continue

        # ---- geometry for this frame ----
        P = g[["x_m", "y_m", "z_m"]].values        # (N, 3) point positions in radar axes
        # unit vector from the radar to each point = position / its length (range)
        U = P / np.linalg.norm(P, axis=1, keepdims=True)
        q = slerp(t)                               # IMU orientation at the exact frame time
        # combined rotation: radar axes -> world axes
        #   R_ir         : radar axes  -> IMU axes (mounting)
        #   q            : IMU axes    -> IMU's world (its reference heading, gravity up)
        #   R_base_inv   : IMU's world -> radar axes at the first frame (identity if disabled)
        # At the first frame these cancel exactly, so x_w,y_w,z_w = x,y,z there.
        q_wr = R_base_inv * q * R_ir

        # ---- is the device still? use the newest IMU sample at or before t ----
        k = np.searchsorted(t_imu, t, side="right") - 1
        is_still = bool(still[k])

        # ---- radar-only velocity fit (radar axes, may be None) ----
        v_fit, inl = ransac_ego_velocity(U, g.doppler_m_s.values)
        if is_still:
            # with static clutter removal on, a still radar only sees moving things,
            # so its "velocity" fit would really be a passing person's -> ignore it
            fit_status = "ignored_still"
        elif v_fit is None:
            fit_status = "no_fit"                  # too few points / all in one direction
        elif inl < RANSAC_MIN_INLIER:
            fit_status = "weak_fit"                # too few points agreed with it
        elif np.linalg.norm(v_fit) > MAX_SPEED:
            fit_status = "too_fast"                # impossible for a walker
        else:
            fit_status = "ok"
        # Velocities are compared and smoothed in WORLD axes: the radar's own axes
        # turn with the device, so averaging radar-axis vectors across a turn
        # would mix up directions.
        v_fit_world = q_wr.apply(v_fit) if v_fit is not None else np.full(3, np.nan)

        frames.append(dict(t=t, frame=fnum, idx=g.index.values, P=P, U=U, q_wr=q_wr,
                           inlier=inl, still=is_still, fit_status=fit_status,
                           v_fit_world=v_fit_world))

    # -------------------------------------------------------------------------
    # STEP 3: one smooth ego velocity curve through the good fits
    # -------------------------------------------------------------------------
    t_all = np.array([f["t"] for f in frames])
    V_fit = np.array([f["v_fit_world"] for f in frames]).reshape(-1, 3)
    ok = np.array([f["fit_status"] == "ok" for f in frames], dtype=bool)
    is_still_all = np.array([f["still"] for f in frames], dtype=bool)

    # 3a. spike removal: a fit far from the median of the fits around it is
    #     almost certainly RANSAC locking onto the wrong group of points
    ok_idx = np.flatnonzero(ok)
    spikes = []
    for i in ok_idx:
        near = ok_idx[np.abs(t_all[ok_idx] - t_all[i]) <= SPIKE_WIN_S]
        if len(near) >= 3:                         # need a few neighbours to judge
            med = np.median(V_fit[near], axis=0)   # median per component (x, y, z)
            if np.linalg.norm(V_fit[i] - med) > SPIKE_THR:
                spikes.append(i)
    for i in spikes:
        ok[i] = False
        frames[i]["fit_status"] = "spike"

    # 3b. anchors: points the smooth curve should pass near
    #       - every surviving radar fit (its measured velocity)
    #       - (if STILL_ANCHORS) every still frame, at velocity exactly 0
    anchor = ok | (is_still_all & STILL_ANCHORS)
    t_a = t_all[anchor]
    V_a = np.where(is_still_all[anchor, None], 0.0, V_fit[anchor])

    # 3c. each frame's velocity = Gaussian-weighted average of nearby anchors.
    #     This both smooths the fits AND fills the gaps between them:
    #         v(t) = sum_k w_k v_k / sum_k w_k,   w_k = exp(-(t - t_k)^2 / (2 sigma^2))
    #     (with SMOOTH_SIGMA_S = 0: own fit where there is one, straight lines between)
    win = max(3 * SMOOTH_SIGMA_S, MAX_GAP_S)       # anchors further away than this don't matter
    for i, f in enumerate(frames):
        t = f["t"]
        if f["still"]:
            v_world, source = np.zeros(3), "still"  # IMU is sure we are not moving
        else:
            lo = np.searchsorted(t_a, t - win)
            hi = np.searchsorted(t_a, t, side="right") if SMOOTH_CAUSAL else \
                np.searchsorted(t_a, t + win, side="right")
            dt = t_a[lo:hi] - t
            # "radar" = this frame had its own good fit;
            # "interp" = no good fit here, value filled in from its neighbours
            source = "radar" if ok[i] else "interp"
            if len(dt) == 0 or np.min(np.abs(dt)) > MAX_GAP_S:
                v_world, source = np.zeros(3), "none"   # nothing close enough to trust
            elif SMOOTH_SIGMA_S > 0:
                # smoothing: weighted average of all anchors in the window
                w = np.exp(-0.5 * (dt / SMOOTH_SIGMA_S) ** 2)
                v_world = (w[:, None] * V_a[lo:hi]).sum(axis=0) / w.sum()
            elif ok[i]:
                # SMOOTH_SIGMA_S = 0: no smoothing - keep this frame's own fit
                v_world = V_fit[i]
            else:
                # SMOOTH_SIGMA_S = 0: straight line between the anchors just before and
                # just after this frame (or the one that exists, if only one is close)
                before = np.flatnonzero((dt <= 0) & (dt >= -MAX_GAP_S))
                after = np.flatnonzero((dt > 0) & (dt <= MAX_GAP_S))
                if len(before) and len(after) and not SMOOTH_CAUSAL:
                    a, b = lo + before[-1], lo + after[0]
                    frac = (t - t_a[a]) / (t_a[b] - t_a[a])
                    v_world = (1 - frac) * V_a[a] + frac * V_a[b]
                else:
                    v_world = V_a[lo + (before[-1] if len(before) else after[0])]
        f["source"] = source
        f["v_sensor_world"] = v_world
        # back into THIS frame's radar axes for the doppler correction
        f["v_sensor_radar"] = f["q_wr"].inv().apply(v_world)

    # -------------------------------------------------------------------------
    # STEP 4: apply the compensation to every point
    # -------------------------------------------------------------------------
    out = pts.copy()                               # start from the original columns
    # new columns, NaN until filled (frames skipped above stay NaN)
    for c in ["x_w", "y_w", "z_w", "doppler_comp", "ego_speed"]:
        out[c] = np.nan
    out["is_static_world"] = False
    out["ego_source"] = ""                         # still / radar / interp / none, per point
    ego_rows = []                                  # one row per frame for ego_velocity.csv
    for f in frames:
        # POSITION: radar axes -> world axes.
        # A pure rotation: each point keeps its distance from the radar; the
        # world frame is centred on the walker (not shifted by distance walked).
        Pw = f["q_wr"].apply(f["P"])
        # DOPPLER: a stationary object reads  d = -u . v_sensor , so adding
        # u . v_sensor removes the walker's share. Stationary things -> ~0;
        # moving things -> their own radial speed.  (U @ v = one dot product per point)
        d_comp = pts.loc[f["idx"], "doppler_m_s"].values + f["U"] @ f["v_sensor_radar"]
        # write this frame's results into its rows of the output table
        out.loc[f["idx"], ["x_w", "y_w", "z_w"]] = Pw
        out.loc[f["idx"], "doppler_comp"] = d_comp
        out.loc[f["idx"], "ego_speed"] = np.linalg.norm(f["v_sensor_world"])   # walker speed, m/s
        out.loc[f["idx"], "is_static_world"] = np.abs(d_comp) < STATIC_THR     # True = not moving in the world
        out.loc[f["idx"], "ego_source"] = f["source"]
        # summary row for this frame
        #   vx_w..vz_w          = smoothed velocity actually used (world axes)
        #   vx_fit_w..vz_fit_w  = this frame's own raw radar fit (NaN if none)
        #   fit_status          = what happened to that raw fit
        ego_rows.append(dict(t=f["t"], frame=f["frame"], imu_still=f["still"],
                             radar_inlier_frac=f["inlier"], source=f["source"],
                             fit_status=f["fit_status"],
                             vx_w=f["v_sensor_world"][0], vy_w=f["v_sensor_world"][1],
                             vz_w=f["v_sensor_world"][2],
                             vx_fit_w=f["v_fit_world"][0], vy_fit_w=f["v_fit_world"][1],
                             vz_fit_w=f["v_fit_world"][2]))

    # -------------------------------------------------------------------------
    # STEP 5: save the results
    # -------------------------------------------------------------------------
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)     # create the output folder if needed
    out.to_csv(out_dir / "points_compensated.csv", index=False)
    ego = pd.DataFrame(ego_rows)
    ego.to_csv(out_dir / "ego_velocity.csv", index=False)
    print(f"compensated {out.doppler_comp.notna().sum()} points in {len(frames)} frames")
    # how each frame's velocity was chosen - useful to see how often the radar fit worked
    counts = ego.source.value_counts()
    print("velocity source per frame: " +
          ", ".join(f"{s}={counts.get(s, 0)}" for s in ["still", "radar", "interp", "none"]))
    fs = ego.fit_status.value_counts()
    print("radar fits thrown away: " +
          ", ".join(f"{s}={fs.get(s, 0)}" for s in ["too_fast", "spike", "weak_fit", "no_fit"]))
    print(f"wrote {out_dir / 'points_compensated.csv'}")
    print(f"wrote {out_dir / 'ego_velocity.csv'}")
    return out, ego


# =============================================================================
# COMMAND LINE ENTRY POINT
# Runs only when the file is executed directly (not when imported).
# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Radar + IMU ego-motion compensation (no Kalman filter)")
    ap.add_argument("points_csv", type=Path, help="session radar points.csv")   # 1st argument
    ap.add_argument("imu_csv", type=Path, help="session imu.csv")               # 2nd argument
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output folder (default: same folder as points_csv)")
    args = ap.parse_args()
    # fail early with a clear message if a path is wrong
    for path in (args.points_csv, args.imu_csv):
        if not path.exists():
            ap.error(f"file not found: {path}")
    # outputs go next to points.csv unless --out-dir was given
    main(args.points_csv, args.imu_csv, args.out_dir or args.points_csv.parent)

# ------------------------------------------------------------------ notes ---
# * Sign convention: TI doppler < 0 = approaching. For a static object,
#   doppler = -u . v_sensor, so adding u . v_sensor cancels it.
# * Pure rotation about the antenna produces NO doppler (radial component of
#   w x r is zero). Only translation matters.
# * The radar fit measures the antenna's velocity directly, so the IMU-to-antenna
#   lever arm is no longer needed. The IMU is used only for (a) orientation, to
#   rotate points into the world frame and to smooth velocities in fixed (world)
#   axes even while the device turns, and (b) deciding whether the device is still.
# * Static clutter removal is ON in your current chirp config (no zero-doppler
#   points). That means while standing still, everything you see is a mover -
#   the radar-only RANSAC fit then locks onto people/dogs and reports a fake
#   ego speed. Forcing v = 0 when the IMU says "still" is what prevents that.