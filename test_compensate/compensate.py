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
  2. Attitude comp      - rotate every point into a gravity-aligned world frame
  3. Ego velocity       - simple per-frame rule, no filtering:
                            IMU says still              -> v = 0
                            moving + good radar fit     -> v = radar RANSAC fit for this frame
                            moving + no good fit        -> reuse the last good radar fit if it is
                                                           recent (HOLD_MAX_S), otherwise v = 0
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
ZUPT_ACC = 0.5              # m/s^2   : | |a| - g | tolerance for still detection

# --- radar-only velocity fit (RANSAC) ---
RANSAC_THR = 0.11            # m/s     : ~1.5 doppler bins (bin = 0.0703 m/s on this config)
                             #           a point "agrees" with a velocity guess if its
                             #           measured doppler is within this of the prediction
RANSAC_MIN_PTS = 8           # frames with fewer points than this are not fitted at all
RANSAC_MIN_INLIER = 0.6      # the fit is only used if >= 60 % of points agree with it

# --- what to do when a moving frame has no usable radar fit ---
HOLD_MAX_S = 0.5             # s       : reuse the last good radar fit for at most this long;
                             #           after that, give up and use v = 0 (no compensation)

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

    # Interpolator: slerp(t) returns the orientation at any time t inside the
    # IMU recording, smoothly blended between the two nearest samples.
    slerp = Slerp(t_imu, q_wi)

    # The fixed radar->IMU mounting rotation as a scipy Rotation object.
    R_ir = R.from_matrix(R_IMU_FROM_RADAR)

    # -------------------------------------------------------------------------
    # STEP 2 + 3: per radar frame - geometry, radar velocity fit, choose v
    # -------------------------------------------------------------------------
    frames = []                                    # one dict per radar frame

    # Memory of the last trustworthy radar velocity, kept in WORLD axes.
    # World axes (not radar axes) so that if the device turns between frames,
    # the remembered velocity still points the right way when we reuse it.
    last_good_v_world = None
    last_good_t = -np.inf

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
        q_wr = q * R_ir                            # combined rotation: radar axes -> world axes

        # ---- is the device still? use the newest IMU sample at or before t ----
        k = np.searchsorted(t_imu, t, side="right") - 1
        is_still = bool(still[k])

        # ---- radar-only velocity fit (radar axes, may be None) ----
        v_fit, inl = ransac_ego_velocity(U, g.doppler_m_s.values)
        fit_ok = v_fit is not None and inl >= RANSAC_MIN_INLIER

        # ---- choose the sensor velocity for this frame (radar axes) ----
        if is_still:
            # Not moving -> nothing to compensate. Also ignore the radar fit here:
            # with static clutter removal on, a still radar only sees moving things,
            # so its "velocity" would really be a passing person's.
            v_radar = np.zeros(3)
            source = "still"
        elif fit_ok:
            # Moving and the radar fit is trustworthy -> use it directly.
            # The radar measures the ANTENNA's own velocity, which is exactly what
            # the doppler correction needs (no lever-arm correction required).
            v_radar = v_fit
            source = "radar"
            last_good_v_world = q_wr.apply(v_fit)  # remember it (in world axes)
            last_good_t = t
        elif last_good_v_world is not None and (t - last_good_t) <= HOLD_MAX_S:
            # Moving but this frame has no usable fit (too few / clumped points or
            # too many movers). A walker's speed doesn't change much in half a
            # second, so reuse the last good fit, rotated into THIS frame's radar axes.
            v_radar = q_wr.inv().apply(last_good_v_world)
            source = "held"
        else:
            # Moving, no usable fit, and nothing recent to reuse -> no estimate.
            # v = 0 means this frame's doppler is left uncompensated.
            v_radar = np.zeros(3)
            source = "none"

        # store everything step 4 needs:
        #   idx            = row numbers of these points in pts (to write results back)
        #   v_sensor_radar = chosen sensor velocity, radar axes (for the doppler fix)
        #   v_sensor_world = same velocity in world axes (for ego_velocity.csv)
        frames.append(dict(t=t, frame=fnum, idx=g.index.values, P=P, U=U, q_wr=q_wr,
                           inlier=inl, still=is_still, source=source,
                           v_sensor_radar=v_radar,
                           v_sensor_world=q_wr.apply(v_radar)))

    # -------------------------------------------------------------------------
    # STEP 4: apply the compensation to every point
    # -------------------------------------------------------------------------
    out = pts.copy()                               # start from the original columns
    # new columns, NaN until filled (frames skipped above stay NaN)
    for c in ["x_w", "y_w", "z_w", "doppler_comp", "ego_speed"]:
        out[c] = np.nan
    out["is_static_world"] = False
    out["ego_source"] = ""                         # still / radar / held / none, per point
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
        ego_rows.append(dict(t=f["t"], frame=f["frame"], imu_still=f["still"],
                             radar_inlier_frac=f["inlier"], source=f["source"],
                             vx_w=f["v_sensor_world"][0], vy_w=f["v_sensor_world"][1],
                             vz_w=f["v_sensor_world"][2]))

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
          ", ".join(f"{s}={counts.get(s, 0)}" for s in ["still", "radar", "held", "none"]))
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
#   rotate points into the world frame and to carry a held velocity across a turn,
#   and (b) deciding whether the device is still.
# * Static clutter removal is ON in your current chirp config (no zero-doppler
#   points). That means while standing still, everything you see is a mover -
#   the radar-only RANSAC fit then locks onto people/dogs and reports a fake
#   ego speed. Forcing v = 0 when the IMU says "still" is what prevents that.