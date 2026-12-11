"""Use the *existing* causal LiveDoppler result as the sole source of moving points.

No new ego-motion model is implemented here. live_doppler.LiveDoppler.process()
produces entry['comp'] = [[x, y, doppler_comp, is_static], ...] for
finite-range (>0.1 m) radar points, in input order. This adapter restores
Z, SNR and original frame indices and applies the offline compensate.py
is_mover condition: abs(doppler_comp) > MOVER_MIN_SPEED.

Neither is_static nor is_mover is an object/noise ground-truth classifier.
"""
from dataclasses import dataclass
import math


@dataclass
class MoverFrame:
    points: list
    indices: list[int]
    records: list[dict]
    threshold_m_s: float
    raw_count: int
    compensated_count: int
    moving_count: int
    trusted: bool
    reason: str


def extract_movers(points, entry, threshold_m_s=0.5, trusted_sources=('radar', 'still')):
    """Return filtered post-compensation points without changing their indices.

    `entry` MUST be the LiveDoppler entry created for this very same radar
    frame. Invalid/stale compensation means zero points available for alerts.
    All compensation records still log the movement flag for auditing.
    """
    if not math.isfinite(threshold_m_s) or threshold_m_s <= 0:
        raise ValueError('threshold_m_s must be positive and finite')
    raw_count = len(points)
    comp = entry.get('comp', []) if entry else []
    source = entry.get('src', 'none') if entry else 'none'
    trusted = source in trusted_sources
    # Mirror live_doppler.process() which filters points at range <= 0.1 m.
    valid = []
    for i, p in enumerate(points):
        if len(p) < 5:
            continue
        if all(math.isfinite(float(x)) for x in p[:5]) and math.sqrt(sum(float(x)**2 for x in p[:3])) > 0.1:
            valid.append(i)
    if len(comp) != len(valid):
        # Fail closed if upstream shape/order changed. Never silently associate
        # a compensated Doppler with the wrong XYZ point.
        return MoverFrame([], [], [], threshold_m_s, raw_count, len(comp), 0,
                          False, f'compensation index mismatch: {len(comp)} vs {len(valid)}')
    selected, ids, records = [], [], []
    for i, c in zip(valid, comp):
        try:
            dc = float(c[2])
        except (TypeError, ValueError, IndexError):
            dc = float('nan')
        is_mover = bool(trusted and math.isfinite(dc) and abs(dc) > threshold_m_s)
        p = points[i]
        records.append(dict(point_index=i, x_m=float(p[0]), y_m=float(p[1]), z_m=float(p[2]),
                            doppler_raw_m_s=float(p[3]), doppler_comp_m_s=dc,
                            is_mover=is_mover, ego_source=source))
        if is_mover:
            selected.append((float(p[0]), float(p[1]), float(p[2]), dc, float(p[4])))
            ids.append(i)
    return MoverFrame(selected, ids, records, threshold_m_s, raw_count, len(comp),
                      len(selected), trusted, source if trusted else f'ego not reliable: {source}')
