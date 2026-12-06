"""Pi 5: TI 3D People Tracking + BNO085 + experimental host object tracker.

- Radar remains on its existing TI firmware; NO dog classifier or ML here. Live
  ego-motion compensation comes from the existing live_doppler.py, and the new
  custom tracker runs separately inside its processing worker.
- Radar/IMU measurements use time.monotonic_ns() on the SAME Raspberry Pi.
- Host-receipt timestamps are NOT sensor measurement timestamps (USB/I2C delays apply).
- Depends on existing dog_radar_point_logger_v2.py, radar_live_dashboard.py,
  live_doppler.py, test_compensate/compensate.py and new tracking_*.py modules.

Tested by syntax and a simulated dashboard; physical Pi, radar, and BNO085 unverified.
"""
import argparse
import math
import csv
import json
import threading
import time
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from contextlib import nullcontext

import serial
from dog_radar_point_logger_v2 import decode_frame, packets_from_serial, send_configuration
from radar_live_dashboard import SharedState
import tracking_live_doppler as live_doppler
from ti_target_decode import parse_ti_target_tlvs
import tracking_panel
import pipeline_diagnostic_panel
from alert_logic import AlertSettings
from object_tracker import TrackerSettings

LIVE = None  # live_doppler.LiveDoppler, set in main() unless --no-live-doppler


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class _NoopWriter:
    """Avoid serializing or storing CSV rows in live-only mode."""
    def writerow(self, _values):
        pass


class _NoopFile:
    def write(self, data):
        return len(data)
    def flush(self):
        pass


def _open_if_recording(output, filename, mode, **kwargs):
    return ((output / filename).open(mode, **kwargs) if output is not None
            else nullcontext(_NoopFile()))


def imu_worker(output: Path | None, shared: SharedState, stop: threading.Event, rate_hz: float):
    """I2C reads; serial capture stays in an independent thread."""
    try:
        import board
        import busio
        from adafruit_bno08x import (
            BNO_REPORT_ACCELEROMETER, BNO_REPORT_GYROSCOPE,
            BNO_REPORT_ROTATION_VECTOR,
        )
        from adafruit_bno08x.i2c import BNO08X_I2C

        # On Pi OS the I2C clock comes from /boot/firmware/config.txt.
        i2c = busio.I2C(board.SCL, board.SDA)
        sensor = BNO08X_I2C(i2c)
        report_interval_us = int(1_000_000 / rate_hz)
        for feature in (BNO_REPORT_ROTATION_VECTOR,
                        BNO_REPORT_GYROSCOPE,
                        BNO_REPORT_ACCELEROMETER):
            sensor.enable_feature(feature, report_interval_us)
        shared.update(imu_status='reading')
        count, errors = 0, 0
        next_read = time.monotonic()
        with _open_if_recording(output, 'imu.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f) if output is not None else _NoopWriter()
            w.writerow(['host_time_utc', 'host_monotonic_ns',
                        'quat_i', 'quat_j', 'quat_k', 'quat_real',
                        'gyro_x_rad_s', 'gyro_y_rad_s', 'gyro_z_rad_s',
                        'accel_x_m_s2', 'accel_y_m_s2', 'accel_z_m_s2'])
            while not stop.is_set():
                delay = next_read - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                if stop.is_set():
                    break
                next_read = time.monotonic() + 1.0 / rate_hz
                try:
                    quat = sensor.quaternion
                    gyro = sensor.gyro
                    accel = sensor.acceleration
                    # Timestamp when the complete set is available to Python.
                    mono = time.monotonic_ns()
                    stamp = utc_now() if output is not None else ''
                    if quat is None or gyro is None or accel is None:
                        continue
                    w.writerow([stamp, mono, *quat, *gyro, *accel])
                    count += 1
                    if LIVE is not None:
                        LIVE.imu_sample(mono, quat, gyro, accel)
                    shared.update(imu_samples=count, imu_status='reading',
                                  last_imu_quat=[round(v, 4) for v in quat],
                                  imu_last_monotonic_ns=mono)
                    if output is not None and count % 50 == 0:
                        f.flush()
                except Exception as exc:
                    errors += 1
                    shared.update(imu_status=f'read error ({errors}): {exc}')
                    if errors <= 4:
                        print('IMU read error:', repr(exc), flush=True)
                    # Repeated I2C errors likely require bus/wiring investigation.
                    if errors >= 20:
                        raise RuntimeError('IMU had 20 read errors; check BNO085 I2C bus') from exc
                    stop.wait(0.1)
        print(f'IMU processed {count} samples' + (f' (saved to {output / "imu.csv"})' if output is not None else ' (not saved)'), flush=True)
    except Exception as exc:
        print('IMU WORKER FAILED:', repr(exc), flush=True)
        shared.update(imu_status=f'FAILED: {exc}')
        # Let radar continue; this experiment can still diagnose the problem.


def radar_worker(args, output: Path | None, shared: SharedState, stop: threading.Event):
    valid = bad = gaps = pts_total = 0
    prev = None
    try:
        with serial.Serial(args.data, 921600, timeout=0.15) as data, \
             serial.Serial(args.cli, 115200, timeout=0.1) as cli, \
             _open_if_recording(output, 'frames.bin', 'wb') as raw, \
             _open_if_recording(output, 'frames.csv', 'w', newline='', encoding='utf-8') as ff, \
             _open_if_recording(output, 'points.csv', 'w', newline='', encoding='utf-8') as pf, \
             _open_if_recording(output, 'ti_targets.csv', 'w', newline='', encoding='utf-8') as tf:
            fw = csv.writer(ff) if output is not None else _NoopWriter()
            pw = csv.writer(pf) if output is not None else _NoopWriter()
            tw = csv.writer(tf) if output is not None else _NoopWriter()
            tw.writerow(['host_time_utc','host_monotonic_ns','frame_num','tid',
                         'x_m','y_m','z_m','vx_m_s','vy_m_s','vz_m_s',
                         'ax_m_s2','ay_m_s2','az_m_s2','confidence',
                         'gate_gain','height_max_m','height_min_m'])
            fw.writerow(['host_time_utc', 'host_monotonic_ns', 'frame_num',
                         'num_points', 'reported_points', 'num_tlvs',
                         'has_tlv_1020', 'packet_bytes'])
            pw.writerow(['host_time_utc', 'host_monotonic_ns', 'frame_num',
                         'point_index', 'x_m', 'y_m', 'z_m', 'doppler_m_s',
                         'snr_ti_units', 'range_m', 'azimuth_rad',
                         'elevation_rad', 'session_label'])
            data.reset_input_buffer()
            # Wake the radar's CLI before configuring (it can miss the first command after a replug).
            cli.write(b"\n"); time.sleep(0.5); cli.reset_input_buffer()
            send_configuration(cli, Path(args.cfg))
            shared.update(running=True)
            print(f'Radar streaming on {args.data}', flush=True)
            stop_at = (time.monotonic() + args.duration) if args.duration > 0 else None
            for packet in packets_from_serial(data, stop_at):
                if stop.is_set():
                    break
                # Capture raw packets only when recording is explicitly enabled.
                if output is not None:
                    raw.write(packet)
                try:
                    fnum, nreport, ntlv, has_cloud, points = decode_frame(packet)
                except ValueError as exc:
                    bad += 1
                    shared.update(invalid_frames=bad)
                    if bad <= 5:
                        print('Bad packet:', repr(exc), flush=True)
                    continue
                mono = time.monotonic_ns()
                stamp = utc_now() if output is not None else ''
                valid += 1
                pts_total += len(points)
                if prev is not None and fnum > prev + 1:
                    gaps += fnum - prev - 1
                prev = fnum
                fw.writerow([stamp, mono, fnum, len(points), nreport, ntlv,
                             int(has_cloud), len(packet)])
                for index, values in enumerate(points):
                    pw.writerow([stamp, mono, fnum, index, *values, args.label])
                shared.frame(fnum, points, bad, gaps)
                # TI's on-chip GTRACK results, retained as a separate benchmark.
                # Association TLV 1011 indexes PREVIOUS frame, not this one.
                try:
                    ti, _previous_point_ids, _presence = parse_ti_target_tlvs(packet)
                    shared.update(ti_targets=[target.as_dict() for target in ti])
                    for target in ti:
                        tw.writerow([stamp, mono, fnum, target.tid,
                                    target.x, target.y, target.z,
                                    target.vx, target.vy, target.vz,
                                    target.ax, target.ay, target.az,
                                    target.confidence, target.gate_gain,
                                    target.height_max, target.height_min])
                except ValueError as exc:
                    shared.update(ti_targets=[], ti_error=str(exc))
                if LIVE is not None:
                    LIVE.radar_frame(mono, fnum, points)
                if valid % 100 == 0:
                    if output is not None:
                        ff.flush(); pf.flush(); raw.flush(); tf.flush()
                    print(f'Radar frames={valid}, points={pts_total}, bad={bad}, gaps={gaps}', flush=True)
        print(f'RADAR DONE: frames={valid}, points={pts_total}, bad={bad}, gaps={gaps}', flush=True)
    except Exception as exc:
        print('RADAR WORKER FAILED:', repr(exc), flush=True)
        shared.update(error=f'{type(exc).__name__}: {exc}')
    finally:
        shared.update(running=False)
        stop.set()


# A dedicated two-plot dashboard: no duplicate raw/side/compensation graphs.
HTML_PLUS_IMU = tracking_panel.build_live_dashboard()


def handler_for(shared):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/':
                content = HTML_PLUS_IMU.encode('utf-8')
                mime = 'text/html; charset=utf-8'
            elif self.path == '/debug':
                content = pipeline_diagnostic_panel.HTML.encode('utf-8')
                mime = 'text/html; charset=utf-8'
            elif self.path == '/api/latest':
                content = json.dumps(shared.snapshot(), allow_nan=False).encode('utf-8')
                mime = 'application/json'
            elif self.path.startswith('/api/doppler'):
                content = json.dumps(live_doppler.handle_api(self.path, LIVE)).encode('utf-8')
                mime = 'application/json'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(content)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(content)
        def log_message(self, *_):
            pass
    return Handler


def add_tracking_arguments(ap):
    ap.add_argument('--alert-lateral-m', type=float, default=AlertSettings.max_abs_lateral_m,
                    help='Optional lateral limit in meters (default: 8 m allows the full forward radius)')
    ap.add_argument('--alert-moving-votes', type=int, default=2,
                    help='Consecutive moving detections before alert (default: 2)')
    ap.add_argument('--min-object-range-m', type=float, default=3.5,
                    help='Ignore objects nearer than this 3D radar distance for tracking AND alerts (default: 3.5 m)')
    ap.add_argument('--mover-threshold', type=float, default=None,
                    help='Minimum abs compensated Doppler for is_mover; defaults to teammate compensate.py MOVER_MIN_SPEED (0.5 m/s)')
    ap.add_argument('--compensation-mode', choices=('causal', 'offline-window', 'cached-lag', 'stationary-reference'), default='causal',
                    help='causal: current estimator; offline-window: full original two-pass per window; cached-lag: faster guided window mode')
    ap.add_argument('--comp-lookahead-frames', type=int, default=2,
                    help='Future radar frames to wait for in offline-window mode (default 2, about 110 ms)')
    ap.add_argument('--comp-window-frames', type=int, default=6,
                    help='Total frame window for offline pipeline (default 6); larger costs more CPU')
    ap.add_argument('--cluster-input', choices=('hybrid', 'movers'), default='hybrid',
                    help='hybrid: spatial DBSCAN on all trusted compensated points with motion seeds; movers: legacy moving-points-only baseline')
    ap.add_argument('--confirm-trajectory-motion', action='store_true',
                    help='EXPERIMENTAL: require centroid translation consistent with compensated Doppler before moving-track status; may miss small dogs')
    ap.add_argument('--no-kalman-guided-recovery', action='store_true',
                    help='A/B baseline: disable v14 Kalman-neighborhood recovery (keeps v13 cluster reacquisition)')
    ap.add_argument('--no-tentative-guided-recovery', action='store_true',
                    help='A/B v14 baseline: keep confirmed Kalman recovery but disable v15 tentative ROI support')
    ap.add_argument('--strict-tracking', action='store_true',
                    help='High-specificity lab preset: multi-frame cluster birth and Doppler-only motion; may miss small or lateral targets')


def build_tracker(args, shared, output=None, *, clock=None):
    tracking_settings = TrackerSettings.compensated_movers(strict=args.strict_tracking)
    # Display and track objects up to 10 m. The independent alert policy
    # remains capped at 8 m; actual sensor range depends on TI .cfg.
    tracking_settings.max_range_m = 10.0
    tracking_settings.min_range_m = args.min_object_range_m
    tracking_settings.require_motion_displacement = args.confirm_trajectory_motion
    tracking_settings.kalman_guided_recovery = not args.no_kalman_guided_recovery
    tracking_settings.tentative_guided_recovery = not args.no_tentative_guided_recovery
    if args.strict_tracking:
        settings = AlertSettings(min_range_m=args.min_object_range_m,
                                 max_abs_lateral_m=args.alert_lateral_m,
                                 moving_votes=args.alert_moving_votes,
                                 approach_preview_range_m=tracking_settings.max_range_m,
                                 min_pooled_points=6, min_current_points=4,
                                 min_supporting_frames=3,
                                 min_recent_strong_observations=4)
    else:
        settings = AlertSettings(min_range_m=args.min_object_range_m,
                                 max_abs_lateral_m=args.alert_lateral_m,
                                 moving_votes=args.alert_moving_votes,
                                 approach_preview_range_m=tracking_settings.max_range_m,
                                 min_pooled_points=4, min_current_points=3,
                                 min_supporting_frames=2,
                                 min_recent_strong_observations=3)
    return live_doppler.TrackingLiveDoppler(output, shared,
              assume_stationary=args.assume_stationary,
              tracker_settings=tracking_settings, alert_settings=settings,
              mover_threshold_m_s=args.mover_threshold,
              compensation_mode=args.compensation_mode,
              comp_lookahead_frames=args.comp_lookahead_frames,
              comp_window_frames=args.comp_window_frames,
              cluster_input=args.cluster_input, clock=clock)


def main():
    ap = argparse.ArgumentParser(description='Live radar + compensated moving-object tracking on Pi 5')
    ap.add_argument('--cli', required=True, help='Enhanced USB serial path')
    ap.add_argument('--data', required=True, help='Standard USB serial path')
    ap.add_argument('--cfg', required=True, help='Previously tested config04 .cfg')
    ap.add_argument('--out', default=None, help='Output directory; used only with --record')
    ap.add_argument('--record', action='store_true', help='Opt IN to saving binary/CSV/session logs; default is no disk recording')
    ap.add_argument('--label', default='pi_radar_imu')
    ap.add_argument('--duration', type=float, default=60, help='Seconds; 0 for unlimited')
    ap.add_argument('--imu', action='store_true', help='Enable BNO085 I2C logging')
    ap.add_argument('--imu-hz', type=float, default=25)
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=5000)
    ap.add_argument('--assume-stationary', action='store_true',
                    help='ONLY for fixed-radar bench tests; unsafe on a moving leash')
    ap.add_argument('--no-live-doppler', action='store_true',
                    help='Unsupported for alert mode: motion compensation is required')
    ap.add_argument('--no-dashboard', action='store_true',
                    help='Run sensors and detection without a browser server')
    add_tracking_arguments(ap)
    args = ap.parse_args()
    if args.comp_lookahead_frames < 1 or args.comp_window_frames < args.comp_lookahead_frames + 3:
        ap.error('offline-window requires lookahead >=1 and at least two past frames')
    if args.comp_window_frames > 20:
        ap.error('offline-window frames capped at 20 to avoid runaway real-time CPU use')
    if args.mover_threshold is not None and (not __import__('math').isfinite(args.mover_threshold) or args.mover_threshold <= 0):
        ap.error('--mover-threshold must be a finite positive speed')
    if not math.isfinite(args.min_object_range_m) or not 0.45 <= args.min_object_range_m < 8.0:
        ap.error('--min-object-range-m must be between 0.45 and less than 8.0 meters')
    if args.imu_hz <= 0 or args.duration < 0:
        ap.error('IMU rate must be positive; duration cannot be negative')
    if args.no_live_doppler:
        ap.error('This program requires live Doppler compensation for object detection; remove --no-live-doppler')
    if not args.imu and not args.assume_stationary and args.compensation_mode != 'stationary-reference':
        ap.error('Use --imu on the moving leash; --assume-stationary is ONLY for fixed-radar lab tests')
    if args.alert_lateral_m <= 0 or args.alert_moving_votes < 1:
        ap.error('Alert corridor width must be positive and moving votes >= 1')
    cfg = Path(args.cfg).expanduser().resolve()
    if not cfg.is_file():
        ap.error(f'Config not found: {cfg}')
    args.cfg = str(cfg)
    if args.record and not args.out:
        ap.error('--record requires --out sessions/NAME')
    if not args.record and args.out:
        print('NOTE: --out ignored because --record was not specified. No session will be saved.', flush=True)
    output = Path(args.out).expanduser().resolve() if args.record else None
    if output is not None:
        if output.exists():
            ap.error(f'Capture folder already exists: {output}; choose a new folder')
        output.mkdir(parents=True)
        import shutil
        shutil.copy2(cfg, output / 'config_used.cfg')
        (output / 'metadata.json').write_text(json.dumps({
            'host_start_utc': utc_now(), 'cli_port': args.cli,
            'data_port': args.data, 'imu_enabled': args.imu,
            'imu_transport': 'BNO085 I2C', 'imu_requested_hz': args.imu_hz,
            'strict_tracking': args.strict_tracking,
            'clustering_input': args.cluster_input,
        'compensation_mode': args.compensation_mode,
        'comp_lookahead_frames': args.comp_lookahead_frames,
            'min_object_range_m': args.min_object_range_m,
            'alert_lateral_m': args.alert_lateral_m,
            'moving_point_speed_threshold_override': args.mover_threshold,
            'plot_forward_m': 10.0, 'alert_range_m': 8.0,
            'haptic_output': 'not integrated',
        }, indent=2), encoding='utf-8')

    shared = SharedState()
    shared.update(ti_targets=[], object_tracking=None, recording_enabled=output is not None)
    shared.update(imu_status=('initializing' if args.imu else 'disabled'),
                  imu_samples=0, last_imu_quat=None)
    stop = threading.Event()
    global LIVE
    print('KALMAN GUIDED RECOVERY:', 'OFF (baseline)' if args.no_kalman_guided_recovery else
          'ON (confirmed and tentative point recovery; no new motion votes)', flush=True)
    print('TENTATIVE GUIDED RECOVERY:', 'OFF (v14-style)' if args.no_tentative_guided_recovery
          else 'ON (visual support only, no track confirmation or alerts)',flush=True)
    if args.strict_tracking:
        print('STRICT post-comp mover mode: more repeated filtered points required; may miss distant dogs.', flush=True)
    print(f'OBJECT RANGE: ignore returns closer than {args.min_object_range_m:.2f} m '
          '(3D radar-relative distance; raw dashboard still shows everything).', flush=True)
    print('CLUSTERING INPUT:', args.cluster_input,
          '(hybrid spatial + motion seeds)' if args.cluster_input == 'hybrid' else '(mover points only)',
          flush=True)
    print('EGO-MOTION MODE:', args.compensation_mode, flush=True)
    if args.compensation_mode == 'stationary-reference':
        print('WARNING: ZERO EGO VELOCITY. USE ONLY WHEN RADAR IS IMMOBILE ON A TABLE.', flush=True)
    if args.confirm_trajectory_motion:
        print('EXPERIMENTAL: position/Doppler consistency required for moving status.', flush=True)
    if args.compensation_mode in ('offline-window', 'cached-lag'):
        print(f'Fixed lag: {args.comp_lookahead_frames} future frames; window: {args.comp_window_frames}. '
              f'Expected buffering ~{55*args.comp_lookahead_frames} ms plus compute time; '
              'alert still fails closed when capture-to-process exceeds 250 ms.', flush=True)
    print('RECORDING:', ('enabled -> '+str(output)) if output is not None else 'OFF (memory only)', flush=True)
    LIVE = build_tracker(args, shared, output)
    processing_thread = threading.Thread(target=LIVE.run, args=(stop,), daemon=True)
    processing_thread.start()
    imu_thread = None
    if args.imu:
        imu_thread = threading.Thread(target=imu_worker,
            args=(output, shared, stop, args.imu_hz), daemon=True)
        imu_thread.start()
    radar_thread = threading.Thread(target=radar_worker,
        args=(args, output, shared, stop), daemon=True)
    radar_thread.start()
    server = None if args.no_dashboard else ThreadingHTTPServer((args.host, args.port), handler_for(shared))
    if server is not None:
        server.timeout = 0.1
    if output is not None: print('SESSION:', output, flush=True)
    if server is not None:
        print(f'DASHBOARD (debug only): http://127.0.0.1:{args.port} or http://<PI-IP>:{args.port}', flush=True)
    else:
        print('HEADLESS: dashboard disabled; detector continues in memory.', flush=True)
    print('ALERT: generates a boolean and ON/OFF events in memory; haptic GPIO is NOT connected yet.', flush=True)
    print('Stop with Ctrl+C, or wait for specified duration.', flush=True)
    try:
        while not stop.is_set():
            if server is not None:
                server.handle_request()
            else:
                stop.wait(0.1)
            LIVE.watchdog()
    except KeyboardInterrupt:
        print('Stopping...', flush=True)
    finally:
        stop.set()
        LIVE.watchdog()
        if server is not None:
            server.server_close()
        radar_thread.join(timeout=3)
        if imu_thread:
            imu_thread.join(timeout=3)
        processing_thread.join(timeout=3)
        print('Recording saved to: '+str(output) if output is not None else 'Live demonstration ended; no session files were saved.', flush=True)


if __name__ == '__main__':
    main()
