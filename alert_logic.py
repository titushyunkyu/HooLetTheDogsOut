"""Fail-closed, real-time binary alert policy for the leash radar prototype.

This module DOES NOT control GPIO or a haptic driver. It produces a stable
``alert_active`` level and a one-update ``alert_triggered`` rising-edge event.
An eventual motor interface should respond to alert_triggered with a finite
pulse rather than hold a motor on for as long as alert_active is True.

Default thresholds are intentionally conservative STARTING VALUES, not
validated false-positive/false-negative rates or a 300 ms latency guarantee.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


MAX_VOTE_SEPARATION_S = 0.09


@dataclass(frozen=True)
class AlertSettings:
    # Alert zone is in the moving radar's LOCAL coordinate frame.
    min_range_m: float = 0.70
    max_range_m: float = 8.0
    min_forward_m: float = 0.0
    max_abs_lateral_m: float = 8.0
    # Require evidence from several radar frames, not a one-frame noise burst.
    min_pooled_points: int = 6
    min_current_points: int = 6
    min_supporting_frames: int = 3
    min_track_hits: int = 4
    min_recent_strong_observations: int = 3
    min_track_age_s: float = 0.16
    moving_votes: int = 2
    vote_window_s: float = 0.25
    min_consecutive_good_frames: int = 3
    # If 5+ independently moving tracks appear simultaneously, assume a
    # common ego-motion/reflection artifact until the scene is checked.
    max_simultaneous_moving_tracks: int = 4
    clear_hold_s: float = 0.60
    retrigger_cooldown_s: float = 1.50
    # Avoid a new vibration pulse for the SAME track after a brief miss.
    # Still allows a new track to trigger. ID fragmentation needs lab validation.
    same_track_retrigger_s: float = 5.0
    # Fail closed if the processing thread stalls or lags behind the capture.
    stale_timeout_s: float = 0.30
    max_capture_to_process_s: float = 0.25
    # With two-vote alerts, a confirmed approaching track can earn its first
    # vote outside the warning range. Its second vote must be in the zone.
    approach_preview_range_m: float | None = None

    def dashboard_zone(self):
        """Radar-local bounds used by the alert, also shown in both dashboards."""
        return dict(min_range=self.min_range_m, max_range=self.max_range_m,
                    min_forward=self.min_forward_m, max_lateral=self.max_abs_lateral_m)


class AlertDecisionEngine:
    """Frame-synchronous object-presence and independently-moving-alert decision.

    ``object_detected`` means a persistent point cluster is in the alert zone;
    it does not imply independent motion or identify a dog. ``alert_triggered``
    is emitted only on the transition to a verified moving-object alert.
    """

    def __init__(self, settings: AlertSettings | None = None):
        self.cfg = settings or AlertSettings()
        self.last_t = None
        self.last_frame = None
        self.good_streak = 0
        self.votes = {}
        self.approach_votes = {}
        self.active = False
        self.last_on_t = float('-inf')
        self.last_verified_t = None
        self.trigger_count = 0
        self.last_alert_ids = []
        self.last_alert_t = None
        self.last_verified_ids = []
        self.last_alert_objects = []
        self.last_trigger_by_track = {}
        self.latest = self._result(0.0, None, False, False, 'STARTING', 'Waiting for radar', [], 0.0)

    def _in_zone(self, tr, *, max_range=None):
        far = self.cfg.max_range_m if max_range is None else max_range
        lateral = self.cfg.max_abs_lateral_m
        if lateral >= self.cfg.max_range_m:
            # Keep the larger approach preview radial as well.
            lateral = max(lateral, far)
        try:
            r = float(tr['distance_m'])
            x = float(tr['lateral_m'])
            y = float(tr['forward_m'])
            return (math.isfinite(r) and math.isfinite(x) and math.isfinite(y)
                    and self.cfg.min_range_m <= r <= far
                    and y >= self.cfg.min_forward_m
                    and abs(x) <= lateral)
        except (KeyError, TypeError, ValueError):
            return False

    def _supported(self, tr):
        c = self.cfg
        return (bool(tr.get('confirmed'))
                and int(tr.get('points', 0)) >= c.min_pooled_points
                and int(tr.get('current_points', 0)) >= c.min_current_points
                and int(tr.get('supporting_frames', 0)) >= c.min_supporting_frames
                and int(tr.get('hits', 0)) >= c.min_track_hits
                and int(tr.get('recent_strong_observations', 0)) >= c.min_recent_strong_observations
                and float(tr.get('age_s', 0)) >= c.min_track_age_s
                and float(tr.get('measurement_age_s', 99)) <= 0.15)

    @staticmethod
    def _fresh_approach(tr):
        radial = tr.get('radial_m_s')
        return (tr.get('status') == 'moving' and tr.get('movement_method') == 'doppler'
                and tr.get('association_kind') == 'pooled'
                and float(tr.get('measurement_age_s', 99)) <= 0.001
                and radial is not None and math.isfinite(radial) and radial < 0)

    def _crossing_votes(self, t, tracks, eligible, can_vote):
        c = self.cfg
        previous = self.approach_votes
        self.approach_votes = {}
        if not can_vote or c.moving_votes != 2 or c.approach_preview_range_m is None:
            return set()
        preview = [tr for tr in tracks
                   if self._in_zone(tr, max_range=c.approach_preview_range_m)
                   and float(tr['distance_m']) > c.max_range_m
                   and self._supported(tr) and self._fresh_approach(tr)]
        if len(eligible) + len(preview) > c.max_simultaneous_moving_tracks:
            return set()
        self.approach_votes = {int(tr['id']): t for tr in preview}
        return {int(tr['id']) for tr in eligible if self._fresh_approach(tr)
                and 1e-5 < t - previous.get(int(tr['id']), -math.inf) <= MAX_VOTE_SEPARATION_S}

    def _result(self, t, fnum, presence, triggered, state, reason, ids, lag):
        return dict(frame_num=fnum, host_monotonic_s=round(float(t), 6),
                    object_detected=bool(presence),
                    alert_active=bool(self.active), alert_triggered=bool(triggered),
                    alert_signal=int(self.active),
                    event=('ON' if triggered else None), state=state, reason=reason,
                    moving_track_ids=[int(v) for v in ids],
                    good_quality_frames=self.good_streak,
                    capture_to_process_ms=round(float(lag)*1000, 1),
                    total_alert_events=self.trigger_count,
                    alert_target_ids=(list(ids or self.last_verified_ids) if self.active else []),
                    last_alert_track_ids=list(self.last_alert_ids),
                    last_alert_objects=list(self.last_alert_objects),
                    last_alert_age_s=(round(t - self.last_alert_t, 2)
                                      if self.last_alert_t is not None and t >= self.last_alert_t
                                      else None))

    def update(self, t: float, frame_num: int, result: dict, *,
               imu_pose_available: bool, capture_to_process_s: float = 0.0):
        t = float(t)
        c = self.cfg
        src = result.get('quality', 'none')
        bench = src == 'stationary_assumption'
        timely = (math.isfinite(capture_to_process_s) and
                  0 <= capture_to_process_s <= c.max_capture_to_process_s)
        fresh = (self.last_t is None or
                 (0 < t - self.last_t <= c.stale_timeout_s))
        sequential = self.last_frame is None or frame_num > self.last_frame
        valid_motion = ((src in ('radar', 'still', 'interp') and imu_pose_available) or bench)
        good = valid_motion and timely and fresh and sequential
        self.good_streak = self.good_streak + 1 if good else 0
        self.last_t, self.last_frame = t, frame_num
        tracks = result.get('tracks') or []
        in_zone = [tr for tr in tracks if self._in_zone(tr)]
        presence = any(self._supported(tr) for tr in in_zone)
        can_vote = good and self.good_streak >= c.min_consecutive_good_frames
        eligible = [tr for tr in in_zone if self._supported(tr) and
                    tr.get('status') == 'moving'] if can_vote else []
        # Keep positive evidence for a short sliding window, rather than
        # erasing every vote after a single missed cluster. Ineligible frames
        # NEVER create votes. Expired votes cannot trigger a new alert.
        next_votes = {}
        for tid, old in self.votes.items():
            history = deque(a for a in old if t - a <= c.vote_window_s)
            if history:
                next_votes[tid] = history
        ambiguous = len(eligible) > c.max_simultaneous_moving_tracks
        if not ambiguous:
            for tr in eligible:
                tid = int(tr['id'])
                history = next_votes.setdefault(tid, deque())
                # Don't count duplicate timestamps or the same frame twice.
                if not history or t > history[-1] + 1e-5:
                    history.append(t)
        self.votes = next_votes if good else {}
        verified = {tid for tid, votes in self.votes.items()
                    if len(votes) >= c.moving_votes and
                    t - votes[-1] < 0.11 and
                    votes[-1] - votes[-2] <= MAX_VOTE_SEPARATION_S} if not ambiguous else set()
        verified = sorted(verified | self._crossing_votes(t, tracks, eligible, can_vote and not ambiguous))
        event = None
        triggered = False
        if verified:
            self.last_verified_ids = list(verified)
            self.last_verified_t = t
            eligible_to_trigger = [tid for tid in verified if
                t - self.last_trigger_by_track.get(tid, float('-inf'))
                >= c.same_track_retrigger_s]
            if (eligible_to_trigger and not self.active and
                    t - self.last_on_t >= c.retrigger_cooldown_s):
                self.active = True
                self.last_on_t = t
                self.trigger_count += 1
                self.last_alert_ids = list(eligible_to_trigger)
                for tid in eligible_to_trigger:
                    self.last_trigger_by_track[tid] = t
                # Bound memory over many hours of operation.
                self.last_trigger_by_track = {
                    tid: stamp for tid, stamp in self.last_trigger_by_track.items()
                    if t - stamp <= max(30., c.same_track_retrigger_s)
                }
                self.last_alert_objects = [
                    {'id': int(tr['id']), 'lateral_m': float(tr['lateral_m']),
                     'forward_m': float(tr['forward_m']), 'frame_num': int(frame_num)}
                    for tr in tracks if int(tr.get('id', -1)) in eligible_to_trigger
                ]
                self.last_alert_t = t
                triggered = True
                event = 'ON'
        # A *running* radar can briefly miss a cluster or a trustworthy ego
        # fit without making the alert lamp flicker. This does not create any
        # new pulse. The independent watchdog still clears STALE sensor data.
        if (self.active and (self.last_verified_t is None or
                            t - self.last_verified_t >= c.clear_hold_s)):
            self.active = False
            self.last_verified_ids = []
            event = 'OFF'
        if self.active and not verified:
            state, reason = ('HOLD_UNVERIFIED' if not good else 'HOLD',
                             'Keeping the prior alert briefly; no new verified movement')
        elif not good:
            state, reason = ('UNVERIFIED',
                             'No fresh synchronized IMU + reliable ego fit, or delayed radar processing')
        elif ambiguous:
            state, reason = ('AMBIGUOUS',
                             'Many simultaneous movers; suppressing likely scene-wide artifact')
        elif self.active:
            state, reason = 'ALERT', 'Persistent independently-moving track in forward zone'
        elif verified:
            state, reason = 'COOLDOWN', 'Recent alert; waiting to rearm'
        elif presence:
            state, reason = 'OBJECT_ONLY', 'Confirmed cluster; independent motion not sufficiently verified'
        else:
            state, reason = 'CLEAR', 'No confirmed supported object in forward zone'
        decision = self._result(t, frame_num, presence, triggered, state, reason, verified,
                                capture_to_process_s)
        decision['event'] = event
        decision['motion_quality_ok'] = good
        decision['moving_evidence_track_ids'] = [int(tr['id']) for tr in eligible]
        self.latest = decision
        return decision

    def expire(self, now: float):
        """Watchdog: clear a stale decision even if the radar thread stops calling update()."""
        if self.last_t is None or now - self.last_t <= self.cfg.stale_timeout_s:
            return None
        if self.latest.get('state') == 'STALE':
            return None
        was_active = self.active
        self.active = False
        self.votes.clear()
        self.approach_votes.clear()
        self.good_streak = 0
        self.last_verified_t = None
        self.last_verified_ids = []
        d = self._result(now, self.last_frame, False, False, 'STALE',
                         'Radar frames stopped or processing stalled', [], 0.0)
        d['event'] = 'OFF' if was_active else None
        d['motion_quality_ok'] = False
        d['moving_evidence_track_ids'] = []
        self.latest = d
        return d
