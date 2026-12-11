"""Shared radar and IMU ego-motion fitting and Doppler correction."""

import numpy as np
from scipy.spatial.transform import Rotation as R


R_IMU_FROM_RADAR = np.diag([-1.0, -1.0, 1.0])  # our IMU is turned 180° around z
LEVER_ARM_M = np.zeros(3)  # antenna offset in IMU axes
TIME_OFFSET_S = 0.0  # shift radar times onto the IMU clock
G = 9.81  # m/s²
CLUTTER_REMOVAL_ON = True  # keep this in sync with clutterRemoval in the cfg
DOPPLER_VMAX = None  # set to enable Doppler wrapping
SNR_COL = "auto"

ZUPT_GYRO = 0.05  # rad/s
ZUPT_ACC = 0.25  # m/s² after removing gravity
STILL_MIN_S = 0.3  # ignore shorter pauses
STILL_OVERRIDE_SPEED = 0.15
STILL_OVERRIDE_AGREE = 0.25
STILL_OVERRIDE_MIN_INL = 8
STILL_OVERRIDE_PASSES = 6

SIGMA_D = 0.04  # Doppler noise floor in m/s
FIT_MIN_PTS = 6
RANSAC_THR = 0.11  # how far an inlier can be from the fit, in m/s
RANSAC_MIN_ITERS = 20
RANSAC_MAX_ITERS = 200
RANSAC_CONF = 0.999
RANSAC_MIN_INLIER = 0.5
PRIOR_SIGMA_H = 2.0
PRIOR_SIGMA_V = 0.15
POOL_MIN_PTS = 15  # borrow nearby points below this count
POOL_NEIGHBORS = 1
POOL_MAX_DT_S = 0.25
GUIDE_SIGMA = 0.3
GUIDE_WEIGHT = 0.5
MAX_SPEED = 3.0  # m/s
SPIKE_WIN_S = 0.5
SPIKE_THR = 1.0
SPIKE_THR_FUSED = 0.4
rng = np.random.default_rng(0)

FUSE_ACCEL = True
ACCEL_SIGMA_S = 0.1
SMOOTH_SIGMA_S = 0.1
VEL_RW_RADAR = 1.0
VEL_RW_FUSED = 0.2
MAX_GAP_S = 0.5  # need a velocity fit within this many seconds
STILL_ANCHORS = False
STILL_SIGMA = 0.02
SMOOTH_CAUSAL = False
STATIC_K = 2.5
STATIC_MIN = 0.08
MODEL_SIGMA = 0.03


def wrap_doppler(x):
    """Keep residuals in [-VMAX, VMAX) so a wrap doesn't look like motion."""
    if DOPPLER_VMAX is None:
        return x
    return (np.asarray(x) + DOPPLER_VMAX) % (2 * DOPPLER_VMAX) - DOPPLER_VMAX


def prior_info():
    """Inverse covariance of the velocity prior (mean 0): weak sideways, tight vertical."""
    return np.diag(1.0 / np.array([PRIOR_SIGMA_H, PRIOR_SIGMA_H, PRIOR_SIGMA_V]) ** 2)


def map_velocity(U, d, w, sigma=None):
    """Fit d = -U @ v. The prior helps when all the returns are straight ahead."""
    s2 = (SIGMA_D if sigma is None else sigma) ** 2
    A = -U
    Aw = A.T * w
    info = Aw @ A / s2 + prior_info()  # inverse covariance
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
        s = 10 ** (s / 20)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nan)
    med = np.nanmedian(s) if np.isfinite(s).any() else np.nan
    if not np.isfinite(med) or med <= 0:
        return np.ones(len(pts)), None
    return np.clip(np.nan_to_num(s / med, nan=1.0), 0.25, 4.0), col


def nav_rotation(slerp, R_ir, t0):
    """Set the starting heading to +y and keep z pointing up."""
    R_start = slerp(t0) * R_ir
    b = R_start.apply([0.0, 1.0, 0.0])
    if np.hypot(b[0], b[1]) > 0.2:
        R_yaw = R.from_euler("z", np.pi / 2 - np.arctan2(b[1], b[0]))
    else:  # if +y points up, use +x to set heading
        x = R_start.apply([1.0, 0.0, 0.0])
        R_yaw = R.from_euler("z", -np.arctan2(x[1], x[0]))
    return R_yaw, R_start


def robust_fit(U, d, w, v_pred=None):
    """Try velocities from three-point samples, then refit using the returns that agree."""
    n = len(d)
    if n < FIT_MIN_PTS:
        return None
    thr2 = RANSAC_THR ** 2
    w = w / w.mean()

    def resid(v):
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
        s = rng.choice(n, 3, replace=False)
        v, _ = map_velocity(U[s], d[s], ones3)  # rays can all point nearly the same way
        c = cost(v)
        if c < best_c:
            best_c, best_v = c, v
            frac = np.mean(np.abs(resid(v)) < RANSAC_THR)
            if frac > 0:
                n_needed = int(np.ceil(np.log(1 - RANSAC_CONF) /
                                       np.log(max(1 - frac ** 3, 1e-12))))

    # refit since the inlier set can change
    v, cov = best_v, None
    for _ in range(3):
        r = resid(v)
        inl = np.abs(r) < RANSAC_THR
        if inl.sum() < 3:
            return None
        d_un = r[inl] - U[inl] @ v  # put wrapped values on the same side as the prediction
        v, cov = map_velocity(U[inl], d_un, w[inl])
    r = resid(v)
    inl = np.abs(r) < RANSAC_THR
    if inl.sum() < 3:
        return None
    rms = np.sqrt(np.average(r[inl] ** 2, weights=w[inl]))
    v, cov = map_velocity(U[inl], r[inl] - U[inl] @ v, w[inl], max(SIGMA_D, rms))
    return dict(v=v, cov=cov, inl=inl, frac=inl.mean())


def fit_frames(frames, guides=None):
    """Fit each frame and double-check when the IMU says we're still."""
    for f in frames:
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
            if moving:
                f["still"], f["still_override"] = False, True
            elif CLUTTER_REMOVAL_ON:
                # clutter removal leaves mostly movers when we're standing still
                f["fit_status"] = "ignored_still"


def fit_one(frames, i, f, guide):
    """Fit one frame (borrowing neighbours' points if it is sparse), set fit_status."""
    U, d, w = f["U_n"], f["d"], f["w"]
    n_own = len(d)
    if n_own < POOL_MIN_PTS and POOL_NEIGHBORS > 0:
        # a sparse frame borrows points from the frames around it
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
        f["fit_status"] = "no_fit"
        return
    f["fit_v"], f["fit_cov"], f["inlier"] = res["v"], res["cov"], res["frac"]
    f["inl_own"] = res["inl"][:n_own]  # strip out the neighbors' inliers
    if res["frac"] < RANSAC_MIN_INLIER:
        f["fit_status"] = "weak_fit"
    elif np.linalg.norm(res["v"]) > MAX_SPEED:
        f["fit_status"] = "too_fast"
    else:
        f["fit_status"] = "ok"


def remove_spikes(frames, fused):
    """Drop fits that jump away from their neighbors. With fusion, compare fit - v_imu."""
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
            if e @ np.linalg.solve(C, e) > 4.0:
                spikes.append(i)
    for i in spikes:
        frames[i]["fit_status"] = "spike"


def build_anchors(frames, fused):
    """Use the radar fit as an anchor, or fit - v_imu when fusing."""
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
    """Blend nearby fits by time and covariance. Skip exclude when making a guide."""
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
    w = np.exp(-(e - e.min()))  # shift first so the weights don't all vanish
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
        if res is None:
            f["v"], f["cov"], f["source"] = np.zeros(3), np.zeros((3, 3)), "none"
            continue
        f["v"] = res[0] + (f["v_imu"] if fused else 0.0)
        f["cov"] = res[1]
        f["source"] = "radar" if f["fit_status"] == "ok" else "interp"


def guides_from_neighbours(frames, A, fused):
    """Leave out the current fit so it can't guide itself."""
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
        if t < t_imu[0] or t > t_imu[-1]:
            continue
        P = XYZ[idx]
        rr = np.linalg.norm(P, axis=1)
        good = rr > 1e-6
        idx, P, rr = idx[good], P[good], rr[good]
        U = P / rr[:, None]
        q_nr = R_yaw * slerp(t) * R_ir
        k = np.searchsorted(t_imu, t, side="right") - 1
        gyro = np.array([np.interp(t, t_imu, imu["gyro"][:, c]) for c in range(3)])
        frames.append(dict(t=t, frame=fnum, idx=idx, P=P, U=U, U_n=q_nr.apply(U),
                           d=D[idx], w=w_all[idx], q_nr=q_nr, imu_still=bool(imu["still"][k]),
                           still=bool(imu["still"][k]), still_override=False,
                           gyro=gyro, v_imu=np.zeros(3)))
    return frames


def add_imu_velocity(frames, imu, R_yaw):
    """Integrate acceleration after taking gravity out."""
    q_ni = R_yaw * imu["q_wi"]
    if imu["lin"] is not None:
        a = q_ni.apply(imu["lin"])
    else:
        a = q_ni.apply(imu["acc"]) - np.array([0.0, 0.0, G])
    t = imu["t"]
    V = np.zeros_like(a)
    V[1:] = np.cumsum(0.5 * (a[1:] + a[:-1]) * np.diff(t)[:, None], axis=0)
    tf = np.array([f["t"] for f in frames])
    Vf = np.column_stack([np.interp(tf, t, V[:, c]) for c in range(3)])
    for f, v in zip(frames, Vf):
        # the antenna moves when the IMU rotates, too
        lever = (f["q_nr"] * R.from_matrix(R_IMU_FROM_RADAR).inv()).apply(np.cross(f["gyro"], LEVER_ARM_M))
        f["v_imu"] = v + lever


def run_pipeline(pts, imu, R_ir, rows, fnums, t_frame, w_all):
    """Return the fitted frames and anchors, plus the nav and starting rotations."""
    inside = (t_frame >= imu["t"][0]) & (t_frame <= imu["t"][-1])
    if not inside.any():
        return None
    t0 = t_frame[inside][0]
    R_yaw, R_start = nav_rotation(imu["slerp"], R_ir, t0)
    frames = build_frames(pts, imu, R_yaw, R_ir, rows, fnums, t_frame, w_all)
    add_imu_velocity(frames, imu, R_yaw)

    # fit the frames first, then smooth the velocity across the window
    fit_frames(frames)
    A1 = run_curve(frames, FUSE_ACCEL)

    # give frames marked still another look with the guide
    A, n_over = A1, -1
    for _ in range(STILL_OVERRIDE_PASSES):
        fit_frames(frames, guides_from_neighbours(frames, A, FUSE_ACCEL))
        A = run_curve(frames, FUSE_ACCEL)
        k = sum(f["still_override"] for f in frames)
        if k == n_over:
            break
        n_over = k

    # integrate the final velocity to get the radar path
    tf = np.array([f["t"] for f in frames])
    Vf = np.array([f["v"] for f in frames]).reshape(-1, 3)
    pos = np.zeros_like(Vf)
    pos[1:] = np.cumsum(0.5 * (Vf[1:] + Vf[:-1]) * np.diff(tf)[:, None], axis=0)
    for f, p in zip(frames, pos):
        f["pos"] = p
    return frames, A, R_yaw, R_start
