"""Match corrected Doppler back to the raw frame and flag moving points."""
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
    """Use the fit for this frame only. Keep the raw point indices."""
    if not math.isfinite(threshold_m_s) or threshold_m_s <= 0:
        raise ValueError('threshold_m_s must be positive and finite')
    raw_count = len(points)
    comp = entry.get('comp', []) if entry else []
    source = entry.get('src', 'none') if entry else 'none'
    trusted = source in trusted_sources
    # match the range cutoff used by the Doppler fit
    valid = []
    for i, p in enumerate(points):
        if len(p) < 5:
            continue
        if all(math.isfinite(float(x)) for x in p[:5]) and math.sqrt(sum(float(x)**2 for x in p[:3])) > 0.1:
            valid.append(i)
    if len(comp) != len(valid):
        # wrong point count means we can't match up the Doppler values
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
