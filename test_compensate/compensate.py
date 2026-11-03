r"""
Radar + IMU ego-motion compensation for the leash-mounted AWR6843AOP.
Version 2 (still no Kalman filter).

Inputs  : points.csv (radar point cloud, one row per point)
          imu.csv    (quaternion + gyro + accel, same Pi monotonic clock)
Outputs : points_compensated.csv  (original columns + ground-fixed xyz (x_w..), radar-centred
                                   levelled xyz (x_rel..), ego-compensated doppler and its
                                   uncertainty, static flag, inlier flag)
          points_moving.csv        (only the rows with is_mover = True: walls and other
                                   static things removed)
          ego_velocity.csv         (per-radar-frame sensor velocity, its uncertainty,
                                   where it came from, and the radar's integrated position)

Pipeline
  0. Frame times     - re-fit every frame's time from its frame_num (a straight line),
                       which removes the jitter of frames arriving over UART
  1. Attitude        - SLERP the IMU attitude to each frame time and rotate everything
                       into a "nav" frame: gravity-levelled (z = true up) with the yaw
                       zeroed so the radar boresight points along +y at the first frame.
                       This is what compensates the radar's ROTATION: each frame's points
                       are turned back by however far the device had turned at that moment.
  2. Radar fits      - per frame: MSAC-RANSAC, then a MAP (regularised least-squares)
                       refit of the radar's own velocity in nav axes, with a weak prior
                       that is tight on vertical speed (walkers barely move up/down).
                       Every fit comes with a 3x3 covariance, so a frame that only sees
                       things straight ahead still counts for its forward speed instead
                       of being thrown away. Sparse frames borrow points from neighbours.
  3. Velocity curve  - "anchors" = good fits (spikes removed). Each frame's velocity is an
                       information-weighted Gaussian average of nearby anchors. With
                       FUSE_ACCEL the integrated accelerometer supplies the fast part
                       (gait bounce, gap filling) and the radar only corrects its drift.
  4. Guided pass 2   - every frame is re-fitted with the pass-1 curve (built from its
                       NEIGHBOURS) as a guide, so a big close dog can't out-vote the
                       static scene; then step 3 is repeated. IMU-"still" frames whose
                       radar fit agrees with a clearly-moving prediction are switched to
                       moving (an accelerometer can't feel steady motion).
  4b. Rotation check - if the device turned: find the radar-IMU time offset and the tilt
                       source (IMU / smoothed / start) that make the static scene sharpest,
                       then redo steps 1-4 with them. Prints whether the rotation correction
                       sharpens the scene; a warning means the mounting (R_IMU_FROM_RADAR) is
                       probably wrong - run check_rotation.py --mounting.
  5. Compensation    - doppler_comp = doppler + u . v_sensor, with a per-point sigma;
                       static = |doppler_comp| < STATIC_K * sigma.
                       Positions: rotated into nav axes, plus the radar's own position
                       (velocity integrated over time), so static things stay put.
  6. Metrics         - static doppler residual, in-sample and held-out (leave-one-out).
                       --sweep prints the held-out residual for several smoothing widths
                       so you can pick them from data instead of by eye.

Usage (Windows, from the repo root):
  .\.venv\Scripts\python.exe .\test_compensate\compensate.py C18R01
      finds campaign_data\C18R01_<date>\points.csv and imu.csv (see sessions.py) and
      writes the outputs to test_compensate\results\C18R01_<date>\ - the campaign folder
      is not touched
  .\.venv\Scripts\python.exe .\test_compensate\compensate.py .\test_compensate\points.csv .\test_compensate\imu.csv
      explicit files; outputs go to test_compensate\results\<folder that holds points.csv>\
  add --out-dir DIR   to write the outputs somewhere else
  add --sweep         to also print the held-out residual for several smoothing widths
  add --calibrate     to estimate TIME_OFFSET_S and R_IMU_FROM_RADAR from a stand-still,
                      turn-in-place recording (clutter removal OFF). For a recording where you
                      also move, use check_rotation.py --mounting instead.

Before trusting the outputs on the real device:
  * Turn static clutter removal OFF in the chirp cfg and set CLUTTER_REMOVAL_ON = False.
  * Have the Pi log the BNO08x GAME rotation vector (no magnetometer) - see the notes at
    the bottom. The script works with either one; it can't tell which you logged.
  * Run check_rotation.py --mounting once on a recording where you turn the device a lot
    (say +-45 deg) near walls or furniture, and paste in the R_IMU_FROM_RADAR it suggests.
    Until then the boards are assumed to point the same way.
"""
# =============================================================================
# IMPORTS
# =============================================================================
import argparse                      # reads the command-line arguments
from pathlib import Path             # file paths that work on both Windows and Linux
import numpy as np                   # vectors, matrices, least squares
import pandas as pd                  # reading / writing the CSV files as tables
# Rotation: a 3D rotation (built from the IMU quaternion); can rotate vectors,
#           be inverted, and be combined with other rotations using "*".
# Slerp:    blends smoothly between two orientations, so we can ask "what was the
#           orientation at time t?" between two IMU samples.
from scipy.spatial.transform import Rotation as R, Slerp


# =============================================================================
# CONFIGURATION
# Everything you might want to tune or calibrate lives here.
# =============================================================================

# ---- mounting and timing (run --calibrate to estimate the first and third) ----
# Rotation that takes a vector in RADAR axes (TI: x right, y boresight, z up) into
# IMU axes:  p_imu = R_IMU_FROM_RADAR @ p_radar.   Identity = the axes printed on
# both boards agree.
# Measured on our device (Nov 2026): the IMU board is turned 180 deg about the vertical
# relative to the radar - IMU x = radar -x, IMU y = radar -y, IMU z = radar +z. Found on
# C42R02: the radar's own tilt (from the floor in each frame) followed the IMU's rotation
# about x with the OPPOSITE sign, and this mounting gave the sharpest scene on both C42R02
# and C18R01. With identity, every up/down tilt was applied backwards (turning left/right
# is not affected by this kind of mistake). Re-check after rebuilding the enclosure:
# check_rotation.py --mounting, and watch the "up/down check" line of every run.
R_IMU_FROM_RADAR = np.diag([-1.0, -1.0, 1.0])
LEVER_ARM_M = np.zeros(3)      # radar antenna position relative to the IMU chip, in IMU axes (m).
                               # Only used with FUSE_ACCEL: the accelerometer feels the IMU chip's
                               # motion, the radar measures the antenna's. A few cm -> zeros is fine.
TIME_OFFSET_S = 0.0            # added to radar frame times to line up with the IMU clock
FIX_FRAME_TIMES = True         # re-fit frame times from frame_num (removes UART arrival jitter).
                               # The fitted line is shifted to the EARLIEST arrivals, i.e. it
                               # assumes the least-delayed frames arrived with ~no delay; any
                               # constant delay left over is what TIME_OFFSET_S is for.
G = 9.81                       # gravity, m/s^2

# ---- radar settings this recording was made with ----
CLUTTER_REMOVAL_ON = True      # MUST match the chirp cfg ("clutterRemoval -1 1" = on).
                               # Recommended: turn it OFF in the cfg and set False here.
                               #  on  -> zero-doppler points are deleted by the radar: while you
                               #         walk, that removes the static objects beside you (the ones
                               #         that pin down sideways speed); while still, the radar only
                               #         sees movers, so still-frame fits must be ignored.
                               #  off -> the static scene is always there; still frames fit ~0 on
                               #         their own and count as normal anchors.
DOPPLER_BIN = 0.0703           # m/s per doppler bin on this config
DOPPLER_VMAX = None            # max unambiguous speed, m/s = (loops per frame / 2) * DOPPLER_BIN
                               # e.g. 64 loops -> 2.25. None = don't model doppler wrap-around.
SNR_COL = "auto"               # point column used to weight points: "auto" looks for
                               # snr / snr_db / snr_lin / intensity; None = all points equal

# ---- "is the device still?" detection ----
ZUPT_GYRO = 0.05               # rad/s   : below this (and no linear accel) => still
ZUPT_ACC = 0.25                # m/s^2   : linear acceleration (gravity removed) tolerance.
                               #           v1 tested | |a| - g |, which barely reacts to
                               #           SIDEWAYS/FORWARD acceleration (a_h^2 / 2g: 0.75 m/s^2
                               #           of hand motion changes |a| by only 0.03).
STILL_MIN_S = 0.3              # s       : must stay still this long to count
# An accelerometer cannot feel constant velocity, so a smooth hand stroke (or any
# steady motion) can look "still" to the IMU, which would force v = 0 and leave the
# doppler uncompensated. A still-flagged frame is treated as MOVING when
#   (a) the velocity predicted from the neighbouring good frames + the accelerometer
#       says we are moving faster than STILL_OVERRIDE_SPEED (horizontal), and
#   (b) this frame's own radar fit agrees with that prediction within
#       STILL_OVERRIDE_AGREE, using at least STILL_OVERRIDE_MIN_INL of its own points.
# A dog seen while you really stand still fails (a): after a real stop the
# prediction is ~0, because getting to 0 took a deceleration the IMU felt.
STILL_OVERRIDE_SPEED = 0.15    # m/s
STILL_OVERRIDE_AGREE = 0.25    # m/s
STILL_OVERRIDE_MIN_INL = 8
STILL_OVERRIDE_PASSES = 6      # long still-looking runs are re-checked outward, ~MAX_GAP_S per pass

# ---- radar velocity fit ----
SIGMA_D = 0.04                 # m/s : doppler noise of one point (quantisation alone is 0.02)
FIT_MIN_PTS = 6                # fewer points than this (after pooling) -> no fit
RANSAC_THR = 0.11              # m/s : a point agrees with a velocity if its doppler is within this
RANSAC_MIN_ITERS = 20          # RANSAC stops early once it is RANSAC_CONF sure it has found
RANSAC_MAX_ITERS = 200         #   the best group, but always tries at least MIN and at most MAX
RANSAC_CONF = 0.999
RANSAC_MIN_INLIER = 0.5        # fit only used if >= this fraction of the points agree with it
PRIOR_SIGMA_H = 2.0            # m/s : prior on horizontal speed (weak: only matters for directions
                               #       the radar can't see this frame)
PRIOR_SIGMA_V = 0.15           # m/s : prior on vertical speed (tight: hand bounce is ~0.1 m/s).
                               #       This needs a gravity-levelled frame, which is why velocities
                               #       are always worked out in the nav frame.
POOL_MIN_PTS = 15              # frames with fewer points than this borrow the points of
POOL_NEIGHBORS = 1             #   this many frames on each side ...
POOL_MAX_DT_S = 0.25           #   ... as long as they are within this much time
GUIDE_SIGMA = 0.3              # m/s : pass 2 - how far a candidate may sit from the curve
GUIDE_WEIGHT = 0.5             #       predicted by the neighbouring frames before it is penalised;
                               #       far away costs as much as GUIDE_WEIGHT of the points disagreeing

# ---- throwing away bad fits ----
MAX_SPEED = 3.0                # m/s : faster than this is impossible for a walker
SPIKE_WIN_S = 0.5              # s   : spike check compares a fit with its neighbours within this
SPIKE_THR = 1.0                # m/s : ... and throws it away if it is further than this from their
                               #       median (scaled up for directions the fit is unsure about)
SPIKE_THR_FUSED = 0.4          # m/s : same, used with FUSE_ACCEL. There the check is on the radar's
                               #       correction to the accelerometer, which hardly changes even while
                               #       you speed up or stop, so a much tighter threshold is safe.

# ---- the velocity curve ----
FUSE_ACCEL = True              # True : velocity = integrated accelerometer (fast part) + radar
                               #        correction smoothed over ACCEL_SIGMA_S (slow part).
                               #        Keeps the ~2 Hz gait bounce that smoothing would erase.
                               # False: velocity = smoothed radar fits only (SMOOTH_SIGMA_S).
ACCEL_SIGMA_S = 0.1            # s   : smoothing width for the radar correction when fused (picked
                               #       with --sweep on a real 10 Hz-IMU recording; re-check yours)
SMOOTH_SIGMA_S = 0.1           # s   : smoothing width when not fused (0 = no smoothing, straight
                               #       lines across gaps)
LIN_ACCEL_COLS = None          # e.g. ["lin_accel_x_m_s2", "lin_accel_y_m_s2", "lin_accel_z_m_s2"]
                               # if the Pi logs the BNO08x linear-acceleration report (gravity
                               # already removed). None = remove gravity here from the raw accel.
VEL_RW_RADAR = 1.0             # m/s/sqrt(s): how fast true velocity can wander away from an
VEL_RW_FUSED = 0.2             #   anchor (fused: only the slow accelerometer drift wanders).
                               #   Makes far-away anchors count for less and grows the uncertainty.
MAX_GAP_S = 0.5                # s   : no anchor within this -> v = 0 (left uncompensated, "none")
STILL_ANCHORS = False          # True: IMU-still frames are also v = 0 anchors (ramps into a stop)
STILL_SIGMA = 0.02             # m/s : how sure a "still" frame is that v = 0
SMOOTH_CAUSAL = False          # True: only use frames before (what a live device could do)

# ---- making sure the radar's ROTATION is compensated ----
# The points of every frame are rotated by the IMU orientation at that frame's time. That
# only works if (1) the radar and IMU clocks line up, (2) the IMU's orientation is right,
# and (3) R_IMU_FROM_RADAR says how the boards are mounted. Each run checks (1) and (2) on
# the recording itself: walls only line up into thin lines in the ground-fixed map when
# the rotation is applied at the right moment and about the right axes, so the settings
# that make the static scene SHARPEST are the right ones. (3) is a one-time calibration:
# run check_rotation.py --mounting on a recording where you turn the device.
AUTO_TIME_OFFSET = True        # find the radar-IMU time offset that makes the static scene sharpest
                               # (searched around TIME_OFFSET_S, +-TIME_SEARCH_S) and use it
TIME_SEARCH_S = 0.3            # s
TILT_MODE = "auto"             # how much of the IMU's TILT (pitch/roll) to trust. Its heading (yaw) is
                               # always used. The BNO08x works out "down" partly from its accelerometer,
                               # so hand acceleration can fool its tilt by several degrees.
                               #   "imu"      : use the IMU's tilt as reported
                               #   "smoothed" : keep only slow tilt changes (averaged over TILT_SMOOTH_S)
                               #   "start"    : keep the tilt the device had at the start
                               #   "auto"     : each run, use whichever of the three gives the sharpest scene
TILT_SMOOTH_S = 1.0            # s
ROT_CHECK_MIN_DEG_S = 10.0     # only tune timing/tilt if the device turned at least this fast (95th
                               # percentile of the gyro); with less rotation the choice doesn't matter
SHARP_CELL_M = 0.2             # grid cell for the sharpness score
SHARP_MIN_GAIN = 0.02          # only change a setting if it sharpens the scene by more than this
TILT_DROP_MIN_GAIN = 0.05      # ... but only stop using the IMU's tilt if that sharpens it by more
                               # than this: without it, up/down rotation is not compensated at all
FLOOR_CHECK = True             # every run: measure the radar's tilt from the floor in each frame and
                               # check that compensation removes it (the "up/down check" line)

# ---- output positions ----
TRANSLATE_POSITIONS = True     # True : x_w, y_w, z_w are fixed to the GROUND. The radar's own
                               #        position (its velocity integrated over time, starting at 0)
                               #        is added, so a static wall stays put while you move the
                               #        radar. It drifts slowly (a 0.01 m/s velocity error = 0.6 m
                               #        per minute), so trust it over seconds, not minutes.
                               # False: rotation only - the scene is centred on the radar and moves
                               #        with it (v1 behaviour). Always also written as x_rel/y_rel/z_rel.

# ---- labelling static points ----
STATIC_K = 2.5                 # static if |doppler_comp| < STATIC_K * (that point's sigma)
STATIC_MIN = 0.08              # m/s : but never a tighter threshold than this
MODEL_SIGMA = 0.03             # m/s : extra error the model doesn't capture (timing, mounting)
MOVER_MIN_SPEED = 0.5          # m/s : is_mover = clearly moving relative to the ground. Points that
                               #       are merely "not static" include a lot of wall clutter: on a real
                               #       recording ~30% of points were not static, mostly on walls, with
                               #       wrong doppler readings 2-4 bins (0.14-0.28 m/s) off. Requiring
                               #       0.5 m/s kept 3% of wall-area points but ~half of a real mover's.
                               #       is_mover rows are also written to points_moving.csv.

# ---- --calibrate ----
CAL_RANGE_M = (0.8, 8.0)       # only use points in this range band
CAL_VOXEL_M = 0.15             # grid cell size for the sharpness score

# Random number generator for RANSAC. A fixed seed means the same answer every run.
rng = np.random.default_rng(0)

QUAT_COLS = ["quat_i", "quat_j", "quat_k", "quat_real"]
GYRO_COLS = ["gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s"]
ACC_COLS = ["accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2"]


# =============================================================================
# SMALL HELPERS
# =============================================================================
def wrap_doppler(x):
    """Fold a doppler value back into [-VMAX, VMAX), the way the radar would see it.
    Residuals are always wrapped, so a static point whose true doppler is past VMAX
    (and therefore shows up on the other side) still counts as static."""
    if DOPPLER_VMAX is None:
        return x
    return (np.asarray(x) + DOPPLER_VMAX) % (2 * DOPPLER_VMAX) - DOPPLER_VMAX


def prior_info():
    """Inverse covariance of the velocity prior (mean 0): weak sideways, tight vertical."""
    return np.diag(1.0 / np.array([PRIOR_SIGMA_H, PRIOR_SIGMA_H, PRIOR_SIGMA_V]) ** 2)


def map_velocity(U, d, w, sigma=None):
    """MAP (regularised least-squares) velocity from static points: d_i = -u_i . v.

        v   = (A^T W A / s^2 + P0^-1)^-1  A^T W d / s^2,      A = -U
        cov = (A^T W A / s^2 + P0^-1)^-1

    The prior P0 keeps v sensible in directions the points don't constrain (all points
    straight ahead -> sideways speed unknown), and cov says how sure we are in each
    direction instead of a yes/no "condition number too big" test.
    """
    s2 = (SIGMA_D if sigma is None else sigma) ** 2
    A = -U
    Aw = A.T * w                                   # (3, N): each column weighted by its point
    info = Aw @ A / s2 + prior_info()              # "information" = inverse covariance
    cov = np.linalg.inv(info)
    return cov @ (Aw @ d) / s2, cov


# =============================================================================
# LOADING
# =============================================================================
def load_imu(imu_csv):
    """Read imu.csv, drop broken rows, flag still samples. Returns a dict."""
    imu = pd.read_csv(imu_csv).sort_values("host_monotonic_ns").drop_duplicates("host_monotonic_ns")

    # A rotation quaternion must have length 1. The BNO08x reports all zeros before its
    # sensor fusion has an orientation; scipy can't build a rotation from that.
    q_norm = np.linalg.norm(imu[QUAT_COLS].to_numpy(float), axis=1)
    bad = ~np.isfinite(q_norm) | (np.abs(q_norm - 1.0) > 0.1)
    if bad.any():
        print(f"dropped {bad.sum()} IMU row(s) with an invalid quaternion (e.g. all zeros at startup)")
        imu = imu[~bad]

    t = imu.host_monotonic_ns.to_numpy() / 1e9
    q_wi = R.from_quat(imu[QUAT_COLS].to_numpy(float))       # IMU axes -> IMU world (z up)
    gyro = imu[GYRO_COLS].to_numpy(float)                     # rad/s, IMU axes
    acc = imu[ACC_COLS].to_numpy(float)                       # m/s^2, IMU axes (includes gravity)

    # still = tiny rotation rate AND (almost) no acceleration once gravity is removed,
    # for at least STILL_MIN_S. Gravity is removed in the IMU's world frame (z up).
    a_lin = q_wi.apply(acc) - np.array([0.0, 0.0, G])
    still = (np.linalg.norm(gyro, axis=1) < ZUPT_GYRO) & \
            (np.linalg.norm(a_lin, axis=1) < ZUPT_ACC)
    edges = np.flatnonzero(np.diff(np.r_[0, still.astype(int), 0]))   # run starts/ends
    for a, b in zip(edges[::2], edges[1::2]):                          # still[a:b] is one run
        if t[b - 1] - t[a] < STILL_MIN_S:
            still[a:b] = False

    lin = None
    if LIN_ACCEL_COLS is not None:
        if all(c in imu.columns for c in LIN_ACCEL_COLS):
            lin = imu[LIN_ACCEL_COLS].to_numpy(float)
        else:
            print("LIN_ACCEL_COLS not found in imu.csv - removing gravity from the raw accel instead")

    return dict(t=t, q_wi=q_wi, slerp=Slerp(t, q_wi), gyro=gyro, acc=acc, lin=lin, still=still)


def point_weights(pts):
    """Per-point weight from SNR (relative to the median, clipped to 0.25..4)."""
    col = SNR_COL
    if col == "auto":
        col = next((c for c in pts.columns
                    if c.lower() in ("snr", "snr_db", "snr_lin", "intensity")), None)
    if col is None or col not in pts.columns:
        return np.ones(len(pts)), None
    s = pts[col].to_numpy(float)
    if "db" in col.lower():
        s = 10 ** (s / 20)                         # dB -> linear amplitude
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    med = np.nanmedian(s) if np.isfinite(s).any() else np.nan
    if not np.isfinite(med) or med <= 0:
        return np.ones(len(pts)), None
    return np.clip(np.nan_to_num(s / med, nan=1.0), 0.25, 4.0), col


def fix_frame_times(fnum, t_host):
    """Replace UART arrival times with a straight line through frame_num.

    The radar produces frames on a fixed period, so true time = a + b * frame_num.
    Arrival times on the Pi are that plus a variable delay. A robust line fit removes
    the jitter; shifting it down to the earliest arrivals removes most of the delay.
    """
    n = np.asarray(fnum, float)
    if len(n) < 10 or np.any(np.diff(n) <= 0):
        print("frame-time refit skipped (frame_num not strictly increasing - radar restarted?)")
        return t_host
    keep = np.ones(len(n), bool)
    for _ in range(5):                             # fit, drop outliers, refit
        b, a = np.polyfit(n[keep], t_host[keep], 1)
        r = t_host - (a + b * n)
        med = np.median(r[keep])
        mad = 1.4826 * np.median(np.abs(r[keep] - med))
        keep = np.abs(r - med) < max(3 * mad, 1e-3)
    r = t_host - (a + b * n)
    a += np.percentile(r[keep], 5)                 # line through the least-delayed frames
    t_fit = a + b * n
    if np.max(np.abs(t_fit - t_host)) > 0.5:
        print("frame-time refit skipped (frames don't follow a steady period)")
        return t_host
    print(f"frame times re-fitted from frame_num: period {b * 1e3:.2f} ms, "
          f"arrival jitter removed {np.std(r[keep]) * 1e3:.1f} ms (std)")
    return t_fit


def frame_table(pts):
    """One entry per radar frame: (positions of its rows, frame number, corrected time)."""
    groups = pts.groupby(["host_monotonic_ns", "frame_num"], sort=True).indices
    keys = sorted(groups)
    t_host = np.array([k[0] for k in keys]) / 1e9
    fnums = np.array([k[1] for k in keys])
    t_frame = fix_frame_times(fnums, t_host) if FIX_FRAME_TIMES else t_host
    return [groups[k] for k in keys], fnums, t_frame + TIME_OFFSET_S


def nav_rotation(slerp, R_ir, t0):
    """Yaw-only rotation IMU-world -> nav, chosen so the radar boresight points along +y
    (horizontally) at time t0. Pitch and roll are NOT removed: nav z stays true up."""
    R_start = slerp(t0) * R_ir                     # radar -> IMU world at the first frame
    b = R_start.apply([0.0, 1.0, 0.0])             # boresight direction in IMU world
    if np.hypot(b[0], b[1]) > 0.2:
        R_yaw = R.from_euler("z", np.pi / 2 - np.arctan2(b[1], b[0]))
    else:                                          # boresight ~vertical: use the radar x axis
        x = R_start.apply([1.0, 0.0, 0.0])
        R_yaw = R.from_euler("z", -np.arctan2(x[1], x[0]))
    return R_yaw, R_start


# =============================================================================
# ROTATION: tilt handling and the sharpness check
# =============================================================================
def with_tilt(imu, mode):
    """Copy of the IMU data with its tilt replaced according to mode (see TILT_MODE).

    Every orientation is split into heading (a turn about the vertical) and tilt
    (which way "up" points in the IMU's own axes). Only the tilt is changed; the heading
    is always the IMU's. Up-vectors are used rather than angles, so this works however
    the IMU board is mounted.
    """
    if mode == "imu":
        return imu
    q = imu["q_wi"]
    up = q.inv().apply([0.0, 0.0, 1.0])            # world "up" seen in IMU axes, per sample
    if mode == "start":
        new_up = np.tile(up[0], (len(up), 1))
    elif mode == "smoothed":
        dt = np.median(np.diff(imu["t"]))
        sig = max(TILT_SMOOTH_S / dt, 1e-6)
        k = np.arange(-int(3 * sig), int(3 * sig) + 1)
        w = np.exp(-0.5 * (k / sig) ** 2)
        norm = np.convolve(np.ones(len(up)), w, mode="same")   # near the ends: average real samples only
        new_up = np.column_stack([np.convolve(up[:, c], w, mode="same") / norm for c in range(3)])
        new_up /= np.linalg.norm(new_up, axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown TILT_MODE {mode!r}")
    z = np.array([0.0, 0.0, 1.0])

    def level(u):
        """rotation that turns IMU-axis vector u into world up (the smallest such turn)"""
        axis = np.cross(u, z)
        s_, c_ = np.linalg.norm(axis), float(np.dot(u, z))
        if s_ < 1e-9:                              # already up (or exactly upside down)
            return R.identity() if c_ > 0 else R.from_rotvec([np.pi, 0.0, 0.0])
        return R.from_rotvec(axis / s_ * np.arctan2(s_, c_))
    heading = [q[i] * level(up[i]).inv() for i in range(len(q))]      # q = heading * level(up)
    q_new = R.concatenate([heading[i] * level(new_up[i]) for i in range(len(q))])
    out = dict(imu)
    out["q_wi"], out["slerp"] = q_new, Slerp(imu["t"], q_new)
    return out


def scene_smear(frames, imu, R_yaw, R_ir, dt=0.0, freeze=False):
    """How smeared the static scene is in the ground-fixed map (entropy of a SHARP_CELL_M
    grid; lower = sharper) if the IMU orientation is looked up dt seconds later than the
    frame time - or, with freeze=True, if the rotation after the first frame is ignored.
    Uses the static (fit-inlier) points between 1 and 9 m and the radar positions already
    found, so it is cheap: nothing is re-fitted."""
    t_lo, t_hi = imu["t"][0], imu["t"][-1]
    t_first = frames[0]["t"]
    X = []
    for f in frames:
        P = f["P"]
        r = np.linalg.norm(P, axis=1)
        m = f["inl_own"] & (r > 1.0) & (r < 9.0)
        if not m.any():
            continue
        t = t_first if freeze else np.clip(f["t"] + dt, t_lo, t_hi)
        X.append((R_yaw * imu["slerp"](t) * R_ir).apply(P[m]) + f["pos"])
    if not X:
        return np.nan
    X = np.vstack(X)
    _, c = np.unique(np.floor(X / SHARP_CELL_M).astype(np.int64), axis=0, return_counts=True)
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def floor_tilt(P, rng_):
    """Tilt of the floor seen in points P (N,3; z roughly up): fits the plane z = a x + b y + c
    to the low points with RANSAC. Returns (forward tilt, sideways tilt) in degrees, or None."""
    m = (P[:, 2] < -0.5) & (np.hypot(P[:, 0], P[:, 1]) > 0.8)
    Q = P[m]
    if len(Q) < 15:
        return None
    A = np.c_[Q[:, 0], Q[:, 1], np.ones(len(Q))]
    best = None
    for _ in range(60):
        s = rng_.choice(len(Q), 3, replace=False)
        try:
            c = np.linalg.solve(A[s], Q[s, 2])
        except np.linalg.LinAlgError:
            continue
        inl = np.abs(A @ c - Q[:, 2]) < 0.12
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 12 or best.mean() < 0.4:
        return None
    c, *_ = np.linalg.lstsq(A[best], Q[best, 2], rcond=None)
    if abs(c[0]) > 0.6 or abs(c[1]) > 0.6:                 # steeper than ~30 deg: not a floor
        return None
    return np.degrees(np.arctan(c[1])), np.degrees(np.arctan(c[0]))


def floor_check(frames, imu_raw, R_yaw, R_ir):
    """Up/down check. In every frame, the floor's tilt as the radar sees it IS the radar's tilt.
    Compare it with the tilt the IMU (+ R_IMU_FROM_RADAR) says the radar had: if compensation is
    right, the two rise and fall together (correlation > 0, slope ~1). If the tilt is applied
    backwards they move oppositely; if the floor estimate is too noisy they don't relate at all.
    Returns a dict, or None if the floor is visible in too few frames."""
    rng_ = np.random.default_rng(1)                # own generator: doesn't disturb the fits
    t_lo, t_hi = imu_raw["t"][0], imu_raw["t"][-1]

    def tilts(q):                                  # floor tilt implied by orientation q (radar -> nav)
        up = q.inv().apply([0.0, 0.0, 1.0])        # true up in radar axes
        return np.degrees(np.arctan(-up[1] / up[2])), np.degrees(np.arctan(-up[0] / up[2]))
    meas, raw, used = [], [], []
    for f in frames:
        b = floor_tilt(f["P"], rng_)
        if b is None or f["q_nr"].inv().apply([0.0, 0.0, 1.0])[2] < 0.3:
            continue
        meas.append(b)
        used.append(tilts(f["q_nr"]))              # what compensation actually removed
        raw.append(tilts(R_yaw * imu_raw["slerp"](np.clip(f["t"], t_lo, t_hi)) * R_ir))   # what the IMU says
    if len(meas) < 40:
        return None
    meas, raw, used = np.array(meas), np.array(raw), np.array(used)
    out = dict(n=len(meas))
    for k, name in ((0, "fwd"), (1, "side")):
        m, p, u = meas[:, k], raw[:, k], used[:, k]
        mad = 1.4826 * np.median(np.abs(m - np.median(m)))
        good = np.abs(m - np.median(m)) < 4 * max(mad, 0.5)          # drop wild floor fits
        m, p, u = m[good], p[good], u[good]
        ok = np.std(p) > 0.05
        out[name] = dict(n=len(m), radar=np.std(m), imu=np.std(p), after=np.std(m - u),
                         r=np.corrcoef(m, p)[0, 1] if ok else 0.0,
                         slope=np.polyfit(p, m, 1)[0] if ok else 0.0)
    return out


def tune_rotation(frames, imu_raw, imu, R_yaw, R_ir):
    """Pick the time offset and tilt mode that make the static scene sharpest.
    Returns (extra time offset in s, tilt mode, report lines)."""
    lines = []
    dt_best, mode = 0.0, (TILT_MODE if TILT_MODE != "auto" else "imu")
    base = scene_smear(frames, imu, R_yaw, R_ir)
    if AUTO_TIME_OFFSET:
        grid = np.round(np.arange(-TIME_SEARCH_S, TIME_SEARCH_S + 1e-9, 0.02), 3)
        sc = {d: scene_smear(frames, imu, R_yaw, R_ir, d) for d in grid}
        d0 = min(sc, key=sc.get)
        for d in np.round(d0 + np.arange(-0.016, 0.0161, 0.004), 3):      # finer around the best
            if abs(d) <= TIME_SEARCH_S and d not in sc:
                sc[d] = scene_smear(frames, imu, R_yaw, R_ir, d)
        d_best = min(sc, key=sc.get)
        if base - sc[d_best] > SHARP_MIN_GAIN:
            dt_best = float(d_best)
            lines.append(f"time offset: radar and IMU line up best {dt_best * 1e3:+.0f} ms from TIME_OFFSET_S "
                         f"(scene smear {base:.3f} -> {sc[d_best]:.3f})")
            if abs(dt_best) >= TIME_SEARCH_S - 1e-6:
                lines.append("  !! at the edge of the search - the real offset may be larger (raise TIME_SEARCH_S)")
        else:
            lines.append("time offset: TIME_OFFSET_S already lines up radar and IMU")
    if TILT_MODE == "auto":
        sc = {}
        for m in ("imu", "smoothed", "start"):
            sc[m] = scene_smear(frames, with_tilt(imu_raw, m), R_yaw, R_ir, dt_best)
        best = min(sc, key=sc.get)
        if best != "imu" and sc["imu"] - sc[best] > TILT_DROP_MIN_GAIN:
            mode = best
            lines.append(f"!! the IMU's tilt made the scene worse, so it is NOT used ('{best}') - up/down "
                         f"rotation is only partly compensated in this run. Usual cause: R_IMU_FROM_RADAR "
                         f"is wrong (run check_rotation.py --mounting)")
        lines.append(f"tilt: using {mode!r} (scene smear: " +
                     ", ".join(f"{m} {v:.3f}" for m, v in sc.items()) + ")")
    return dt_best, mode, lines


# =============================================================================
# ROBUST RADAR VELOCITY FIT (MSAC-RANSAC + MAP refit)
# =============================================================================
def robust_fit(U, d, w, v_pred=None):
    """Fit the radar's velocity from the points that belong to the static scene.

    U      : (N, 3) unit vectors to the points, in NAV axes
    d      : (N,)   measured doppler (m/s, negative = approaching)
    w      : (N,)   point weights (SNR)
    v_pred : (3,)   optional guide from the neighbouring frames (pass 2)

    Returns dict(v, cov, inl, frac) or None.

    Every stationary object obeys d_i = -u_i . v. Movers break the rule, so RANSAC
    tries velocities from random 3-point samples and keeps the one the static scene
    agrees with best. Changes from v1:
      * MSAC score: sum of min(residual^2, thr^2) instead of an inlier count, so a
        candidate that fits its inliers tightly beats one that barely scrapes them in
      * adaptive number of tries (stops once it is RANSAC_CONF sure)
      * guide: candidates far from v_pred pay a bounded penalty, and v_pred itself is
        a candidate - a big dog can no longer win just by having more points
      * MAP refit with covariance (see map_velocity), noise level estimated from the fit
    """
    n = len(d)
    if n < FIT_MIN_PTS:
        return None
    thr2 = RANSAC_THR ** 2
    w = w / w.mean()

    def resid(v):                                  # 0 for a static point if v is right
        return wrap_doppler(d + U @ v)

    def cost(v):
        c = np.mean(w * np.minimum(resid(v) ** 2, thr2))
        if v_pred is not None:
            z2 = np.sum((v - v_pred) ** 2) / GUIDE_SIGMA ** 2
            c += GUIDE_WEIGHT * thr2 * (1.0 - np.exp(-0.5 * z2))
        return c

    best_v, best_c = None, np.inf
    if v_pred is not None:
        best_v, best_c = np.asarray(v_pred, float), cost(v_pred)
    n_needed, it, ones3 = RANSAC_MAX_ITERS, 0, np.ones(3)
    while it < min(RANSAC_MAX_ITERS, max(n_needed, RANSAC_MIN_ITERS)):
        it += 1
        s = rng.choice(n, 3, replace=False)        # 3 random points -> 3 equations
        v, _ = map_velocity(U[s], d[s], ones3)     # prior keeps near-parallel samples sane
        c = cost(v)
        if c < best_c:
            best_c, best_v = c, v
            frac = np.mean(np.abs(resid(v)) < RANSAC_THR)
            if frac > 0:                           # tries needed to be RANSAC_CONF sure
                n_needed = int(np.ceil(np.log(1 - RANSAC_CONF) /
                                       np.log(max(1 - frac ** 3, 1e-12))))

    # refit on the agreeing points (a few rounds, since the agreeing set can change)
    v, cov = best_v, None
    for _ in range(3):
        r = resid(v)
        inl = np.abs(r) < RANSAC_THR
        if inl.sum() < 3:
            return None
        d_un = r[inl] - U[inl] @ v                 # doppler "unwrapped" next to the prediction
        v, cov = map_velocity(U[inl], d_un, w[inl])
    # use the actual residual spread as the noise level (never below SIGMA_D)
    r = resid(v)
    inl = np.abs(r) < RANSAC_THR
    if inl.sum() < 3:
        return None
    rms = np.sqrt(np.average(r[inl] ** 2, weights=w[inl]))
    v, cov = map_velocity(U[inl], r[inl] - U[inl] @ v, w[inl], max(SIGMA_D, rms))
    return dict(v=v, cov=cov, inl=inl, frac=inl.mean())


def fit_frames(frames, guides=None):
    """Run robust_fit on every frame (pooling sparse frames), set fit_status, and
    decide whether IMU-"still" frames really are still (see STILL_OVERRIDE_SPEED)."""
    for f in frames:                               # start from the IMU's opinion each pass
        f["still"], f["still_override"] = f["imu_still"], False
    for i, f in enumerate(frames):
        f.update(fit_v=None, fit_cov=None, inlier=0.0, n_pool=0,
                 inl_own=np.zeros(len(f["d"]), bool))
        guide = None if guides is None else guides[i]
        fit_one(frames, i, f, guide)
        if f["imu_still"]:
            moving = (guide is not None and f["fit_status"] == "ok"
                      and np.hypot(guide[0], guide[1]) > STILL_OVERRIDE_SPEED
                      and np.hypot(*(f["fit_v"] - guide)[:2]) < STILL_OVERRIDE_AGREE
                      and f["inl_own"].sum() >= STILL_OVERRIDE_MIN_INL)
            if moving:                             # the radar clearly sees us moving
                f["still"], f["still_override"] = False, True
            elif CLUTTER_REMOVAL_ON:
                # with clutter removal on, a still radar only sees movers -> its fit
                # would be a passing person's velocity
                f["fit_status"] = "ignored_still"


def fit_one(frames, i, f, guide):
    """Fit one frame (borrowing neighbours' points if it is sparse), set fit_status."""
    U, d, w = f["U_n"], f["d"], f["w"]
    n_own = len(d)
    if n_own < POOL_MIN_PTS and POOL_NEIGHBORS > 0:
        # borrow neighbouring frames' points (assumes v is ~constant over ~0.1 s;
        # everything is already in nav axes, so turning in between doesn't matter)
        parts = [(U, d, w)]
        lo = max(0, i - POOL_NEIGHBORS)
        hi = i if SMOOTH_CAUSAL else min(len(frames) - 1, i + POOL_NEIGHBORS)
        for j in range(lo, hi + 1):
            g = frames[j]
            if j == i or abs(g["t"] - f["t"]) > POOL_MAX_DT_S:
                continue
            parts.append((g["U_n"], g["d"], g["w"]))
        U = np.vstack([p[0] for p in parts])
        d = np.concatenate([p[1] for p in parts])
        w = np.concatenate([p[2] for p in parts])
        f["n_pool"] = len(d) - n_own
    res = robust_fit(U, d, w, guide)
    if res is None:
        f["fit_status"] = "no_fit"                 # too few points
        return
    f["fit_v"], f["fit_cov"], f["inlier"] = res["v"], res["cov"], res["frac"]
    f["inl_own"] = res["inl"][:n_own]              # this frame's own points only
    if res["frac"] < RANSAC_MIN_INLIER:
        f["fit_status"] = "weak_fit"               # too few points agreed with it
    elif np.linalg.norm(res["v"]) > MAX_SPEED:
        f["fit_status"] = "too_fast"               # impossible for a walker
    else:
        f["fit_status"] = "ok"


def remove_spikes(frames, fused):
    """A fit far from the median of its neighbours' fits is RANSAC locking onto the
    wrong group of points. 'Far' is measured with the fit's own covariance added, so a
    fit isn't punished for a sideways component it never claimed to know.
    When fused, the comparison is on fit - v_imu (the radar's correction to the
    accelerometer): real speed changes cancel out of it, so a smaller threshold works."""
    ok_idx = np.array([i for i, f in enumerate(frames) if f["fit_status"] == "ok"], int)
    if len(ok_idx) == 0:
        return
    t = np.array([frames[i]["t"] for i in ok_idx])
    V = np.array([frames[i]["fit_v"] - (frames[i]["v_imu"] if fused else 0.0) for i in ok_idx])
    thr = SPIKE_THR_FUSED if fused else SPIKE_THR
    spikes = []
    for k, i in enumerate(ok_idx):
        near = np.abs(t - t[k]) <= SPIKE_WIN_S
        if near.sum() >= 3:
            e = V[k] - np.median(V[near], axis=0)
            C = frames[i]["fit_cov"] + (thr / 2) ** 2 * np.eye(3)
            if e @ np.linalg.solve(C, e) > 4.0:    # ~ |e| > SPIKE_THR when the fit is sure
                spikes.append(i)
    for i in spikes:
        frames[i]["fit_status"] = "spike"


# =============================================================================
# THE VELOCITY CURVE
# =============================================================================
def build_anchors(frames, fused):
    """Anchors the curve should pass near. When fused, an anchor is the radar's
    CORRECTION to the integrated accelerometer (fit - v_imu), which changes slowly."""
    rows = []
    for i, f in enumerate(frames):
        base = f["v_imu"] if fused else np.zeros(3)
        if f["fit_status"] == "ok":
            rows.append((f["t"], f["fit_v"] - base, f["fit_cov"], i))
        elif f["still"] and STILL_ANCHORS:
            rows.append((f["t"], -base, STILL_SIGMA ** 2 * np.eye(3), i))
    if not rows:
        return dict(t=np.zeros(0), x=np.zeros((0, 3)), C=np.zeros((0, 3, 3)), frame=np.zeros(0, int))
    return dict(t=np.array([r[0] for r in rows]), x=np.array([r[1] for r in rows]),
                C=np.array([r[2] for r in rows]), frame=np.array([r[3] for r in rows]))


def curve_params(fused):
    return (ACCEL_SIGMA_S, VEL_RW_FUSED) if fused else (SMOOTH_SIGMA_S, VEL_RW_RADAR)


def curve_at(t, A, sigma, q, exclude=None):
    """Information-weighted Gaussian average of the anchors around time t.

        I_k = (C_k + q^2 |t - t_k| I)^-1          (anchor info, less the further away)
        w_k = exp(-(t - t_k)^2 / 2 sigma^2)       (smoothing kernel)
        x   = (sum w_k I_k)^-1  sum w_k I_k x_k
        cov = (sum w_k I_k)^-1 (sum w_k^2 I_k) (sum w_k I_k)^-1

    Each anchor only pulls in the directions it actually measured. With sigma = 0:
    own anchor if there is one, else a straight line between the nearest two.
    exclude = index of an anchor to leave out (for held-out checks and pass-2 guides).
    Returns (x, cov) or None if no anchor is within MAX_GAP_S.
    """
    t_a = A["t"]
    if len(t_a) == 0:
        return None
    win = max(3 * sigma, MAX_GAP_S)
    lo = np.searchsorted(t_a, t - win)
    hi = np.searchsorted(t_a, t, side="right") if SMOOTH_CAUSAL else \
        np.searchsorted(t_a, t + win, side="right")
    sel = np.arange(lo, hi)
    if exclude is not None:
        sel = sel[sel != exclude]
    if len(sel) == 0:
        return None
    dt = t_a[sel] - t
    adt = np.abs(dt)
    if adt.min() > MAX_GAP_S:
        return None
    X = A["x"][sel]
    C = A["C"][sel] + (q ** 2) * adt[:, None, None] * np.eye(3)
    if sigma <= 0:
        j = np.argmin(adt)
        if adt[j] < 1e-9:
            return X[j], C[j]
        before = np.flatnonzero((dt < 0) & (adt <= MAX_GAP_S))
        after = np.flatnonzero((dt > 0) & (adt <= MAX_GAP_S))
        if len(before) and len(after):
            a, b = before[-1], after[0]
            fr = -dt[a] / (dt[b] - dt[a])
            return (1 - fr) * X[a] + fr * X[b], (1 - fr) ** 2 * C[a] + fr ** 2 * C[b]
        j = before[-1] if len(before) else after[0]
        return X[j], C[j]
    e = 0.5 * (dt / sigma) ** 2
    w = np.exp(-(e - e.min()))                     # relative weights (avoids underflow)
    I = np.linalg.inv(C)
    S_inv = np.linalg.inv(np.einsum("n,nij->ij", w, I))
    x = S_inv @ np.einsum("n,nij,nj->i", w, I, X)
    cov = S_inv @ np.einsum("n,nij->ij", w ** 2, I) @ S_inv
    return x, cov


def evaluate_curve(frames, A, fused):
    """Set f['v'] (nav axes), f['cov'] and f['source'] for every frame."""
    sigma, q = curve_params(fused)
    for f in frames:
        if f["still"]:
            f["v"], f["cov"], f["source"] = np.zeros(3), STILL_SIGMA ** 2 * np.eye(3), "still"
            continue
        res = curve_at(f["t"], A, sigma, q)
        if res is None:                            # nothing close enough to trust
            f["v"], f["cov"], f["source"] = np.zeros(3), np.zeros((3, 3)), "none"
            continue
        f["v"] = res[0] + (f["v_imu"] if fused else 0.0)
        f["cov"] = res[1]
        # "radar" = this frame had its own good fit; "interp" = filled in from neighbours
        f["source"] = "radar" if f["fit_status"] == "ok" else "interp"


def guides_from_neighbours(frames, A, fused):
    """Pass-2 guide for each frame: the curve WITHOUT that frame's own anchor, so a
    wrong fit can't vouch for itself."""
    sigma, q = curve_params(fused)
    amap = {fi: k for k, fi in enumerate(A["frame"])}
    guides = []
    for i, f in enumerate(frames):
        res = curve_at(f["t"], A, sigma, q, exclude=amap.get(i))
        guides.append(None if res is None else res[0] + (f["v_imu"] if fused else 0.0))
    return guides


def heldout_residual(frames, A, fused, sigma=None):
    """Leave-one-out check: predict each good frame's velocity from its NEIGHBOURS only,
    then measure how far that leaves its static points from zero doppler (RMS, m/s).
    Lower = better. Needs no ground truth, so it can tune the smoothing widths.
    (Slightly optimistic for frames that shared points with a neighbour via pooling.)"""
    s0, q = curve_params(fused)
    sigma = s0 if sigma is None else sigma
    sq, n = 0.0, 0
    for k, fi in enumerate(A["frame"]):
        f = frames[fi]
        m = f["inl_own"]
        if f["fit_status"] != "ok" or not m.any():
            continue
        res = curve_at(f["t"], A, sigma, q, exclude=k)
        if res is None:
            continue
        v = res[0] + (f["v_imu"] if fused else 0.0)
        r = wrap_doppler(f["d"][m] + f["U_n"][m] @ v)
        sq += r @ r
        n += m.sum()
    return (np.sqrt(sq / n) if n else np.nan), n


def run_curve(frames, fused):
    """Spike removal + anchors + curve. Returns the anchors."""
    remove_spikes(frames, fused)
    A = build_anchors(frames, fused)
    evaluate_curve(frames, A, fused)
    return A


# =============================================================================
# MAIN PIPELINE
# =============================================================================
def build_frames(pts, imu, R_yaw, R_ir, rows, fnums, t_frame, w_all):
    """Per-frame geometry in radar and nav axes, still flag, gyro."""
    t_imu, slerp = imu["t"], imu["slerp"]
    XYZ = pts[["x_m", "y_m", "z_m"]].to_numpy(float)
    D = pts["doppler_m_s"].to_numpy(float)
    frames = []
    for idx, fnum, t in zip(rows, fnums, t_frame):
        if t < t_imu[0] or t > t_imu[-1]:          # outside the IMU recording
            continue
        P = XYZ[idx]
        rr = np.linalg.norm(P, axis=1)
        good = rr > 1e-6                           # a zero-range point has no direction
        idx, P, rr = idx[good], P[good], rr[good]
        U = P / rr[:, None]                        # unit vectors, radar axes
        q_nr = R_yaw * slerp(t) * R_ir             # radar axes -> nav axes at this instant
        k = np.searchsorted(t_imu, t, side="right") - 1
        gyro = np.array([np.interp(t, t_imu, imu["gyro"][:, c]) for c in range(3)])
        frames.append(dict(t=t, frame=fnum, idx=idx, P=P, U=U, U_n=q_nr.apply(U),
                           d=D[idx], w=w_all[idx], q_nr=q_nr, imu_still=bool(imu["still"][k]),
                           still=bool(imu["still"][k]), still_override=False,
                           gyro=gyro, v_imu=np.zeros(3)))
    return frames


def add_imu_velocity(frames, imu, R_yaw):
    """Integrate the accelerometer (gravity removed, nav axes) into a velocity at each
    frame. It drifts, but only slowly - the radar anchors take that drift out."""
    q_ni = R_yaw * imu["q_wi"]                     # IMU axes -> nav axes, every sample
    if imu["lin"] is not None:
        a = q_ni.apply(imu["lin"])
    else:
        a = q_ni.apply(imu["acc"]) - np.array([0.0, 0.0, G])   # accel at rest reads +g up
    t = imu["t"]
    V = np.zeros_like(a)
    V[1:] = np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t)[:, None], axis=0)   # trapezoid rule
    tf = np.array([f["t"] for f in frames])
    Vf = np.column_stack([np.interp(tf, t, V[:, c]) for c in range(3)])
    for f, v in zip(frames, Vf):
        # the antenna sits LEVER_ARM_M away from the IMU chip: it also moves by w x r
        lever = (f["q_nr"] * R.from_matrix(R_IMU_FROM_RADAR).inv()).apply(np.cross(f["gyro"], LEVER_ARM_M))
        f["v_imu"] = v + lever


def run_pipeline(pts, imu, R_ir, rows, fnums, t_frame, w_all):
    """Steps 1-4 for one choice of IMU orientation track and frame times.
    Returns (frames, anchors, R_yaw, R_start) or None if no frame overlaps the IMU."""
    inside = (t_frame >= imu["t"][0]) & (t_frame <= imu["t"][-1])
    if not inside.any():
        return None
    t0 = t_frame[inside][0]
    R_yaw, R_start = nav_rotation(imu["slerp"], R_ir, t0)
    frames = build_frames(pts, imu, R_yaw, R_ir, rows, fnums, t_frame, w_all)
    add_imu_velocity(frames, imu, R_yaw)           # used if FUSE_ACCEL (and by --sweep)

    # ---- STEP 2/3: pass 1 - unguided fits, curve ----
    fit_frames(frames)
    A1 = run_curve(frames, FUSE_ACCEL)

    # ---- STEP 4: pass 2 - fits guided by the neighbours' curve, curve again ----
    # Repeated while it keeps finding IMU-"still" frames that are really moving, so a
    # long steady stroke gets re-checked from both ends inward.
    A, n_over = A1, -1
    for _ in range(STILL_OVERRIDE_PASSES):
        fit_frames(frames, guides_from_neighbours(frames, A, FUSE_ACCEL))
        A = run_curve(frames, FUSE_ACCEL)
        k = sum(f["still_override"] for f in frames)
        if k == n_over:
            break
        n_over = k

    # ---- radar position: integrate the velocity curve (trapezoid rule), start = origin ----
    tf = np.array([f["t"] for f in frames])
    Vf = np.array([f["v"] for f in frames]).reshape(-1, 3)
    pos = np.zeros_like(Vf)
    pos[1:] = np.cumsum(0.5 * (Vf[1:] + Vf[:-1]) * np.diff(tf)[:, None], axis=0)
    for f, p in zip(frames, pos):
        f["pos"] = p
    return frames, A, R_yaw, R_start


def main(points_csv, imu_csv, out_dir, sweep=False):
    # ---- STEP 0: load, frame times ----
    pts = pd.read_csv(points_csv).reset_index(drop=True)   # row label = row position
    imu_raw = load_imu(imu_csv)
    R_ir = R.from_matrix(R_IMU_FROM_RADAR)
    w_all, snr_col = point_weights(pts)
    print(f"point weights from column '{snr_col}'" if snr_col else "point weights: all equal (no SNR column)")
    rows, fnums, t_frame = frame_table(pts)

    # ---- STEPS 1-4 (attitude, fits, velocity curve, guided passes) ----
    mode = TILT_MODE if TILT_MODE != "auto" else "imu"
    imu = with_tilt(imu_raw, mode)
    res = run_pipeline(pts, imu, R_ir, rows, fnums, t_frame, w_all)
    if res is None:
        print("no radar frames fall inside the IMU recording - check the clocks / TIME_OFFSET_S")
        return None, None
    frames, A, R_yaw, R_start = res

    # ---- rotation: line up the clocks and pick the tilt source, then redo steps 1-4 ----
    rate95 = np.degrees(np.percentile(np.linalg.norm(imu_raw["gyro"], axis=1), 95))
    rot_max = np.degrees((imu_raw["q_wi"][0].inv() * imu_raw["q_wi"]).magnitude().max())
    dt_extra = 0.0
    if (AUTO_TIME_OFFSET or TILT_MODE == "auto") and rate95 >= ROT_CHECK_MIN_DEG_S:
        dt_extra, new_mode, lines = tune_rotation(frames, imu_raw, imu, R_yaw, R_ir)
        for line in lines:
            print(line)
        if dt_extra != 0.0 or new_mode != mode:
            mode, imu = new_mode, with_tilt(imu_raw, new_mode)
            frames, A, R_yaw, R_start = run_pipeline(pts, imu, R_ir, rows, fnums,
                                                     t_frame + dt_extra, w_all)
    elif AUTO_TIME_OFFSET or TILT_MODE == "auto":
        print(f"rotation tuning skipped: the device hardly turned (95% of the time slower than "
              f"{rate95:.0f} deg/s) - time offset and tilt settings make no difference here")
    tilt = np.degrees(np.arcsin(np.clip(R_start.apply([0.0, 1.0, 0.0])[2], -1, 1)))   # boresight up/down
    bank = np.degrees(np.arcsin(np.clip(R_start.apply([1.0, 0.0, 0.0])[2], -1, 1)))   # x axis up/down
    print(f"nav frame: levelled, start yaw zeroed (at the start the boresight pointed "
          f"{tilt:+.1f} deg above level, banked {bank:+.1f} deg)")
    # did applying the rotation help? (with it vs. ignoring every turn after the first frame)
    s_on = scene_smear(frames, imu, R_yaw, R_ir)
    s_off = scene_smear(frames, imu, R_yaw, R_ir, freeze=True)
    verdict = ("rotation correction sharpens the scene" if s_off - s_on > SHARP_MIN_GAIN else
               "!! rotation correction makes the scene WORSE - check R_IMU_FROM_RADAR with "
               "check_rotation.py --mounting" if s_on - s_off > SHARP_MIN_GAIN else
               "rotation makes little difference here")
    print(f"rotation: device turned up to {rot_max:.0f} deg (95% of the time slower than {rate95:.0f} deg/s); "
          f"scene smear {s_on:.3f} with rotation applied vs {s_off:.3f} ignored -> {verdict}")
    print(f"time offset used: {TIME_OFFSET_S + dt_extra:+.3f} s, tilt: {mode}")
    if FLOOR_CHECK:
        fc = floor_check(frames, imu_raw, R_yaw, R_ir)
        if fc is None:
            print("up/down check: skipped (the floor isn't visible in enough frames)")
        else:
            F = fc["fwd"]
            r_min = max(0.25, 2.5 / np.sqrt(F["n"]))      # smaller correlations could be chance
            if F["imu"] < 1.0 and F["radar"] < 2.0:
                verdict = "the radar hardly tilted up/down here"
            elif F["r"] < -r_min:
                verdict = ("!! the IMU reports the OPPOSITE tilt to what the floor shows - up/down tilt is "
                           "applied backwards: fix R_IMU_FROM_RADAR (check_rotation.py --mounting)")
            elif F["r"] > r_min and F["slope"] > 0.4:
                verdict = ("up/down rotation is compensated" if mode == "imu" else
                           f"!! the IMU's tilt matches the floor but is NOT used (tilt '{mode}') - "
                           f"set TILT_MODE = \"imu\" to compensate up/down rotation")
            else:
                verdict = ("inconclusive: the floor's tilt doesn't follow the IMU either way (floor too noisy "
                           "or rarely visible here - or the IMU doesn't move with the radar)")
            print(f"up/down check (floor in {F['n']} frames): radar tilt from the floor +-{F['radar']:.1f} deg, "
                  f"from the IMU +-{F['imu']:.1f} deg, agreement {F['r']:+.2f} (slope {F['slope']:+.2f}); "
                  f"floor tilt left after compensation +-{F['after']:.1f} deg -> {verdict}")

    # ---- STEP 5: compensate every point (vectorised: fill arrays, assign once) ----
    n = len(pts)
    xw, xrel = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    dcomp, dsig, speed = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    static, inlier = np.zeros(n, bool), np.zeros(n, bool)
    source = np.full(n, "", dtype=object)
    for f in frames:
        idx = f["idx"]
        xrel[idx] = f["q_nr"].apply(f["P"])        # radar axes -> nav axes (rotation only)
        # + where the radar is -> fixed to the ground
        xw[idx] = xrel[idx] + (f["pos"] if TRANSLATE_POSITIONS else 0.0)
        # static object: doppler = -u . v_sensor, so adding u . v_sensor cancels it.
        # (dot products are the same in any axes, so nav axes are fine here)
        dc = wrap_doppler(f["d"] + f["U_n"] @ f["v"])
        sig = np.sqrt(SIGMA_D ** 2 + MODEL_SIGMA ** 2 +
                      np.einsum("ni,ij,nj->n", f["U_n"], f["cov"], f["U_n"]))
        dcomp[idx], dsig[idx] = dc, sig
        speed[idx] = np.linalg.norm(f["v"])
        static[idx] = np.abs(dc) < np.maximum(STATIC_MIN, STATIC_K * sig)
        source[idx] = f["source"]
        inlier[idx] = f["inl_own"]

    out = pts.copy()
    out["x_w"], out["y_w"], out["z_w"] = xw[:, 0], xw[:, 1], xw[:, 2]           # ground-fixed
    out["x_rel"], out["y_rel"], out["z_rel"] = xrel[:, 0], xrel[:, 1], xrel[:, 2]  # radar-centred, levelled
    out["doppler_comp"] = dcomp                    # m/s, radial speed in the world
    out["doppler_sigma"] = dsig                    # m/s, its 1-sigma uncertainty
    out["ego_speed"] = speed                       # walker (antenna) speed, m/s
    out["is_static_world"] = static                # NB: tangential movers also read ~0 doppler
    out["is_mover"] = np.abs(dcomp) > MOVER_MIN_SPEED   # clearly moving toward/away (see MOVER_MIN_SPEED)
    out["is_fit_inlier"] = inlier                  # point was part of its frame's static fit
    out["ego_source"] = source                     # still / radar / interp / none
    if DOPPLER_VMAX is not None:
        out["alias_risk"] = np.abs(dcomp) > 0.75 * DOPPLER_VMAX   # mover speed may be wrapped

    ego_rows = []
    for f in frames:
        fv = f["fit_v"] if f["fit_v"] is not None else np.full(3, np.nan)
        sd = np.sqrt(np.diag(f["cov"]))
        ego_rows.append(dict(
            t=f["t"], frame=f["frame"], imu_still=f["imu_still"],
            still_overridden=f["still_override"], n_points=len(f["d"]),
            n_pooled=f["n_pool"], radar_inlier_frac=f["inlier"], fit_status=f["fit_status"],
            source=f["source"],
            vx_w=f["v"][0], vy_w=f["v"][1], vz_w=f["v"][2],          # velocity used (nav axes)
            sx_w=sd[0], sy_w=sd[1], sz_w=sd[2],                      # its 1-sigma per axis
            vx_fit_w=fv[0], vy_fit_w=fv[1], vz_fit_w=fv[2],          # this frame's own raw fit
            px_w=f["pos"][0], py_w=f["pos"][1], pz_w=f["pos"][2],    # radar position (integrated)
            speed=np.linalg.norm(f["v"])))
    ego = pd.DataFrame(ego_rows)

    # ---- save ----
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "points_compensated.csv", index=False)
    ego.to_csv(out_dir / "ego_velocity.csv", index=False)
    out[out.is_mover].to_csv(out_dir / "points_moving.csv", index=False)   # walls removed

    # ---- STEP 6: summary + metrics ----
    print(f"compensated {np.isfinite(dcomp).sum()} points in {len(frames)} frames "
          f"({'accel-fused' if FUSE_ACCEL else 'radar-only'} curve)")
    c = ego.source.value_counts()
    print("velocity source per frame: " +
          ", ".join(f"{s}={c.get(s, 0)}" for s in ["still", "radar", "interp", "none"]))
    fs = ego.fit_status.value_counts()
    print(f"radar fits kept: {fs.get('ok', 0)}; thrown away: " +
          ", ".join(f"{s}={fs.get(s, 0)}" for s in ["too_fast", "spike", "weak_fit", "no_fit"]) +
          (f"; ignored while still: {fs.get('ignored_still', 0)}" if CLUTTER_REMOVAL_ON else ""))
    print(f"sparse frames that borrowed neighbour points: {(ego.n_pooled > 0).sum()}")
    if ego.still_overridden.any():
        print(f"IMU said 'still' but the radar saw clear motion -> treated as moving: "
              f"{ego.still_overridden.sum()} frames")
    m = inlier & (source == "radar")
    if m.any():
        print(f"static doppler residual, in-sample : {np.sqrt(np.mean(dcomp[m] ** 2)):.4f} m/s "
              f"({m.sum()} fit-inlier points)")
    rms, npts = heldout_residual(frames, A, FUSE_ACCEL)
    print(f"static doppler residual, held-out  : {rms:.4f} m/s ({npts} points)  <- tune on this")

    if sweep:
        print("\nheld-out residual vs smoothing width (lower = better):")
        for fused in (True, False):
            fit_frames(frames, guides_from_neighbours(frames, build_anchors(frames, fused), fused))
            remove_spikes(frames, fused)
            Af = build_anchors(frames, fused)
            name = "ACCEL_SIGMA_S (FUSE_ACCEL=True) " if fused else "SMOOTH_SIGMA_S (FUSE_ACCEL=False)"
            cells = []
            for s in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8]:
                r, _ = heldout_residual(frames, Af, fused, sigma=s)
                cells.append(f"{s:g}: {r:.4f}")
            print(f"  {name}  " + "  ".join(cells))
        print("  (outputs above were written with the settings in the file, not the sweep)")

    print(f"wrote {out_dir / 'points_compensated.csv'}")
    print(f"wrote {out_dir / 'ego_velocity.csv'}")
    print(f"wrote {out_dir / 'points_moving.csv'}  ({out.is_mover.sum()} clear movers of {len(out)} points)")
    return out, ego


# =============================================================================
# CALIBRATION: TIME_OFFSET_S and R_IMU_FROM_RADAR from a spin-in-place recording
# =============================================================================
def calibrate(points_csv, imu_csv):
    """Find the time offset and mounting rotation that make the static world sharpest.

    Record ~30 s with clutter removal OFF, in a place with lots of static stuff
    (walls, furniture, posts) and nothing moving: stand still and slowly turn the
    device left/right, then tilt it up/down a few times. If the timing or mounting
    is wrong, static objects smear as the device rotates. The score is the entropy
    of the world-frame point cloud on a CAL_VOXEL_M grid: sharp map = low entropy.

    Rotation errors about the radar's own vertical axis barely smear during a pure
    left/right turn - that's what the up/down tilting is for.
    Prints values to paste into the CONFIGURATION section.
    """
    pts = pd.read_csv(points_csv).reset_index(drop=True)
    imu = load_imu(imu_csv)
    rows, _, t_frame = frame_table(pts)
    t_frame = t_frame - TIME_OFFSET_S              # search for the absolute offset
    XYZ = pts[["x_m", "y_m", "z_m"]].to_numpy(float)
    rr = np.linalg.norm(XYZ, axis=1)
    lo_t, hi_t = imu["t"][0] + 0.3, imu["t"][-1] - 0.3
    fsel = [k for k, t in enumerate(t_frame) if lo_t <= t <= hi_t]
    idx_l, fr_l = [], []
    for j, k in enumerate(fsel):
        idx = rows[k][(rr[rows[k]] > CAL_RANGE_M[0]) & (rr[rows[k]] < CAL_RANGE_M[1])]
        idx_l.append(idx)
        fr_l.append(np.full(len(idx), j))
    if not idx_l or sum(len(i) for i in idx_l) < 500:
        print("not enough points in range to calibrate (need a static, cluttered scene "
              "and clutter removal OFF)")
        return
    P = XYZ[np.concatenate(idx_l)]
    fr = np.concatenate(fr_l)
    tf = t_frame[fsel]
    R0 = R.from_matrix(R_IMU_FROM_RADAR)

    def score(dt, rpy):
        Rc = R0 * R.from_euler("xyz", rpy, degrees=True)
        q = imu["slerp"](np.clip(tf + dt, imu["t"][0], imu["t"][-1]))
        Pw = (q[fr] * Rc).apply(P)
        _, cnt = np.unique(np.floor(Pw / CAL_VOXEL_M).astype(np.int64), axis=0, return_counts=True)
        p = cnt / cnt.sum()
        return -np.sum(p * np.log(p))

    rpy = np.zeros(3)
    s_start = score(0.0, rpy)
    grid = np.arange(-0.25, 0.2501, 0.005)
    dt = grid[np.argmin([score(g, rpy) for g in grid])]
    for _ in range(2):                             # coordinate descent: angles, then fine time
        for ax in range(3):
            cands = rpy[ax] + np.arange(-8, 8.01, 0.5)
            vals = []
            for a in cands:
                r = rpy.copy()
                r[ax] = a
                vals.append(score(dt, r))
            rpy[ax] = cands[np.argmin(vals)]
        fine = dt + np.arange(-0.02, 0.0201, 0.001)
        dt = fine[np.argmin([score(g, rpy) for g in fine])]
    s_end = score(dt, rpy)
    R_new = (R0 * R.from_euler("xyz", rpy, degrees=True)).as_matrix()
    print(f"points used: {len(P)} in {len(fsel)} frames")
    print(f"map entropy: {s_start:.3f} -> {s_end:.3f} (lower = sharper)")
    print(f"correction found: time {dt * 1e3:+.1f} ms, rotation (x, y, z) = "
          f"({rpy[0]:+.1f}, {rpy[1]:+.1f}, {rpy[2]:+.1f}) deg")
    if np.any(np.abs(rpy) >= 7.9) or abs(dt) >= 0.249:
        print("!! hit the edge of the search range - the true correction may be bigger; "
              "fix the obvious axis flips in R_IMU_FROM_RADAR first, then re-run")
    print("\npaste into the CONFIGURATION section:")
    print(f"TIME_OFFSET_S = {dt:.3f}")
    print("R_IMU_FROM_RADAR = np.array(" +
          np.array2string(R_new, precision=4, separator=", ", suppress_small=True) + ")")


# =============================================================================
# COMMAND LINE ENTRY POINT
# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Radar + IMU ego-motion compensation v2 (no Kalman filter)")
    ap.add_argument("inputs", nargs="+",
                    help="a session (C18R01, a folder name, or a folder path) - or points.csv imu.csv")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="output folder (default: test_compensate\\results\\<session folder>)")
    ap.add_argument("--sweep", action="store_true",
                    help="also print the held-out residual for several smoothing widths")
    ap.add_argument("--calibrate", action="store_true",
                    help="estimate TIME_OFFSET_S and R_IMU_FROM_RADAR (spin-in-place recording)")
    args = ap.parse_args()
    from sessions import session_files, results_dir
    if len(args.inputs) == 1:                      # a session: find its files (see sessions.py)
        folder, points_csv, imu_csv = session_files(args.inputs[0])
        out_dir = args.out_dir or results_dir(folder)
        print(f"session {folder.name}: {folder}")
    elif len(args.inputs) == 2:                    # explicit paths, as before
        points_csv, imu_csv = map(Path, args.inputs)
        out_dir = args.out_dir or results_dir(points_csv.resolve().parent)
    else:
        ap.error("give one session, or points.csv and imu.csv")
    for path in (points_csv, imu_csv):
        if not path.exists():
            ap.error(f"file not found: {path}")
    if args.calibrate:
        calibrate(points_csv, imu_csv)
    else:
        main(points_csv, imu_csv, out_dir, sweep=args.sweep)

# ------------------------------------------------------------------ notes ---
# * Sign convention: TI doppler < 0 = approaching. A static object reads
#   doppler = -u . v_sensor, so adding u . v_sensor cancels it.
# * Pure rotation about the antenna produces NO doppler; only translation matters.
# * Output axes (x_w, y_w, z_w, vx_w...): the nav frame. z_w = true up (opposite
#   gravity), and at the first frame the radar boresight points along +y_w; the origin
#   is where the radar was at the first frame (TRANSLATE_POSITIONS). If the
#   device starts tilted, that tilt shows up in z_w (unlike v1's start-aligned frame),
#   which is what you want for height-based filtering (ground, overhead returns).
# * Attitude source: the BNO08x "rotation vector" uses the magnetometer, so metal
#   leash clips, cars and fences can make the heading jump - the whole scene then
#   rotates. The "game rotation vector" (gyro + accel only) has no jumps; its heading
#   drifts slowly, which doesn't matter here. Switch the Pi logger to it; the CSV
#   columns stay the same.
# * The accelerometer fusion is a complementary filter (fast part from the IMU, slow
#   part from the radar). The textbook optimum for the same idea, offline, is a
#   Kalman smoother (RTS); this gets most of the benefit with no filter tuning.
# * is_static_world only looks at doppler, so something moving across your path
#   (tangentially) also reads ~0. Only clustering + tracking over frames fixes that.