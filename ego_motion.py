"""Shared radar and IMU ego-motion fitting and Doppler correction."""

import numpy as np
from scipy.spatial.transform import Rotation as R


# Mounting and sensor timing
R_IMU_FROM_RADAR = np.diag([-1.0, -1.0, 1.0])  # 180 degrees about the vertical axis
LEVER_ARM_M = np.zeros(3)  # Radar antenna position relative to the IMU, in IMU axes
TIME_OFFSET_S = 0.0
G = 9.81  # m/s²
CLUTTER_REMOVAL_ON = True  # Match the chirp configuration's clutterRemoval setting
DOPPLER_VMAX = None  # Maximum unambiguous Doppler speed when wrapping is enabled
SNR_COL = "auto"

# IMU stillness
ZUPT_GYRO = 0.05  # rad/s
ZUPT_ACC = 0.25  # m/s² after removing gravity
STILL_MIN_S = 0.3
STILL_OVERRIDE_SPEED = 0.15
STILL_OVERRIDE_AGREE = 0.25
STILL_OVERRIDE_MIN_INL = 8
STILL_OVERRIDE_PASSES = 6

# Radar velocity fitting and sparse-frame pooling
SIGMA_D = 0.04  # m/s
FIT_MIN_PTS = 6
RANSAC_THR = 0.11  # m/s
RANSAC_MIN_ITERS = 20
RANSAC_MAX_ITERS = 200
RANSAC_CONF = 0.999
RANSAC_MIN_INLIER = 0.5
PRIOR_SIGMA_H = 2.0
PRIOR_SIGMA_V = 0.15
POOL_MIN_PTS = 15
POOL_NEIGHBORS = 1
POOL_MAX_DT_S = 0.25
GUIDE_SIGMA = 0.3
GUIDE_WEIGHT = 0.5
MAX_SPEED = 3.0  # m/s
SPIKE_WIN_S = 0.5
SPIKE_THR = 1.0
SPIKE_THR_FUSED = 0.4
rng = np.random.default_rng(0)

# Velocity smoothing, acceleration fusion, and static-point filtering
FUSE_ACCEL = True
ACCEL_SIGMA_S = 0.1
SMOOTH_SIGMA_S = 0.1
VEL_RW_RADAR = 1.0
VEL_RW_FUSED = 0.2
MAX_GAP_S = 0.5
STILL_ANCHORS = False
STILL_SIGMA = 0.02
SMOOTH_CAUSAL = False
STATIC_K = 2.5
STATIC_MIN = 0.08
MODEL_SIGMA = 0.03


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


def run_curve(frames, fused):
    """Spike removal + anchors + curve. Returns the anchors."""
    remove_spikes(frames, fused)
    A = build_anchors(frames, fused)
    evaluate_curve(frames, A, fused)
    return A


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
    add_imu_velocity(frames, imu, R_yaw)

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
