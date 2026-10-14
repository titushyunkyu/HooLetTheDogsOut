"""Capture TI xWR6843 3D People Tracking UART TLV 1020 point clouds.

Version 2: accounts for 32-byte packet alignment padding and preserves all
framed UART packets, including those not successfully decoded, for debugging.
Tested with synthetic multi-TLV fixtures, not yet with physical hardware.
Use with the matching TI 3D People Tracking firmware and AOP cfg.
"""

import argparse
import csv
import json
import math
import shutil
import struct
import time
from datetime import datetime, timezone
from pathlib import Path

import serial

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER = struct.Struct("<8s8I")  # 40-byte xWR6843 demo frame header
TLV = struct.Struct("<II")       # TLV type, payload byte count
UNITS = struct.Struct("<5f")    # elevation, azimuth, Doppler, range, SNR scales
POINT = struct.Struct("<bbhHH")  # elevation, azimuth, Doppler, range, SNR
MAX_FRAME_BYTES = 256_000


def send_configuration(cli, config_path):
    """Send cfg command-by-command, abort rather than silently ignoring errors."""
    commands = []
    for source_line in config_path.read_text(encoding="utf-8-sig").splitlines():
        line = source_line.split("%", 1)[0].split("#", 1)[0].strip()
        if line:
            commands.append(line)
    if not commands or not any(s.split()[0] == "sensorStart" for s in commands):
        raise ValueError("Configuration must contain a sensorStart command")

    # Give the bootloader/application prompt a moment to settle after reset.
    time.sleep(0.5)
    cli.reset_input_buffer()
    for command in commands:
        cli.write((command + "\n").encode("ascii"))
        cli.flush()
        deadline = time.monotonic() + (8 if command.startswith("sensorStart") else 4)
        reply = bytearray()
        while time.monotonic() < deadline:
            reply.extend(cli.read(256))
            if b"Error" in reply or b"error" in reply or b"Exception" in reply:
                raise RuntimeError(f"Radar rejected: {command}\n{reply.decode(errors='replace')}")
            if b"Done" in reply:
                break
        else:
            raise TimeoutError(f"No 'Done' from radar after: {command}\n"
                               f"Reply: {reply.decode(errors='replace')}")
    print(f"Radar configured ({len(commands)} commands).")


def decode_point_cloud(payload):
    """Return sensor-frame [x,y,z,radial_Doppler,SNR,range,azimuth,elevation]."""
    if len(payload) < UNITS.size or (len(payload) - UNITS.size) % POINT.size:
        raise ValueError("TLV 1020 size does not match 20-byte scales + 8-byte points")
    elev_scale, az_scale, dop_scale, range_scale, snr_scale = UNITS.unpack_from(payload)
    points = []
    for elev, az, dop, rng, snr in POINT.iter_unpack(payload[UNITS.size:]):
        r = rng * range_scale
        a = az * az_scale
        e = elev * elev_scale
        x = r * math.cos(e) * math.sin(a)
        y = r * math.cos(e) * math.cos(a)
        z = r * math.sin(e)
        points.append((x, y, z, dop * dop_scale, snr * snr_scale, r, a, e))
    return points


def decode_frame(packet):
    if len(packet) < HEADER.size or packet[:8] != MAGIC:
        raise ValueError("Invalid frame header")
    (_magic, version, packet_len, platform, frame_num, cpu_cycles,
     reported_points, n_tlvs, subframe) = HEADER.unpack_from(packet)
    if packet_len != len(packet) or n_tlvs > 64:
        raise ValueError("Invalid packet size or TLV count")

    pos = HEADER.size
    pointcloud = []
    saw_cloud = False
    for _ in range(n_tlvs):
        if pos + TLV.size > len(packet):
            raise ValueError("Truncated TLV header")
        tlv_type, payload_len = TLV.unpack_from(packet, pos)
        pos += TLV.size
        if payload_len > len(packet) - pos:
            raise ValueError("TLV payload exceeds packet length")
        if tlv_type == 1020:
            pointcloud.extend(decode_point_cloud(packet[pos:pos + payload_len]))
            saw_cloud = True
        pos += payload_len
    # TI 3D People Tracking pads each full frame to a multiple of 32 bytes.
    # TI's own parseStandardFrame() checks the *length*, not the pad contents.
    # Those trailing pad bytes do NOT have to be zero; do not reject them.
    expected_length = 32 * math.ceil(pos / 32)
    if len(packet) != expected_length:
        raise ValueError(
            f"Packet/TLV length mismatch: packet={len(packet)}, "
            f"TLVs end={pos}, expected padded length={expected_length}; "
            f"last bytes={packet[pos:pos+16].hex(' ')}"
        )
    if saw_cloud and reported_points != len(pointcloud):
        raise ValueError(
            f"Point count mismatch: header reports {reported_points}, "
            f"TLV 1020 decoded {len(pointcloud)}"
        )
    return frame_num, reported_points, n_tlvs, saw_cloud, pointcloud


def packets_from_serial(port, stop_at=None):
    """Resynchronize on the 8-byte magic word, yield complete frames."""
    buffer = bytearray()
    bad_headers = 0
    while True:
        if stop_at is not None and time.monotonic() >= stop_at:
            return
        # Read bytes that are ready now, rather than waiting to fill 4096 bytes.
        buffer.extend(port.read(port.in_waiting or 1))
        while True:
            index = buffer.find(MAGIC)
            if index == -1:
                del buffer[:-7]  # retain potential partial magic word
                break
            if index:
                del buffer[:index]
            if len(buffer) < HEADER.size:
                break
            total_len = struct.unpack_from("<I", buffer, 12)[0]
            if total_len < HEADER.size or total_len > MAX_FRAME_BYTES:
                bad_headers += 1
                del buffer[0]
                continue
            if len(buffer) < total_len:
                break
            packet = bytes(buffer[:total_len])
            del buffer[:total_len]
            yield packet
        if bad_headers >= 10:
            print(f"Warning: skipped {bad_headers} malformed headers; check firmware/baud.")
            bad_headers = 0


def run(args):
    config = Path(args.cfg).expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config}")
    output = Path(args.out).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)  # never overwrite an experiment
    shutil.copy2(config, output / "config_used.cfg")
    (output / "metadata.json").write_text(json.dumps({
        "session_label": args.label,
        "start_utc": datetime.now(timezone.utc).isoformat(),
        "cli_port": args.cli, "data_port": args.data,
        "cli_baud": 115200, "data_baud": 921600,
        "timestamp_note": "Host UART packet receipt times; not precise radar acquisition times",
        "snr_note": "Radar output scale; do not assume dB without confirmation",
        "parser_version": "2 (32-byte alignment padding; all framed packets preserved)",
    }, indent=2), encoding="utf-8")

    frames = 0
    point_count = 0
    invalid = 0
    no_cloud_tlv = 0
    first_sample_shown = False
    last_frame_num = None
    missing_frames = 0
    print(f"Saving to {output}")
    print("Close TI Industrial Visualizer / UniFlash first. Reset board if previously configured.")

    with serial.Serial(args.data, 921600, timeout=0.15) as data_port, \
         serial.Serial(args.cli, 115200, timeout=0.1) as cli_port, \
         (output / "frames.bin").open("wb") as raw_file, \
         (output / "points.csv").open("w", newline="", encoding="utf-8") as point_file, \
         (output / "frames.csv").open("w", newline="", encoding="utf-8") as frame_file:

        writer = csv.writer(point_file)
        writer.writerow(["host_time_utc", "host_monotonic_ns", "frame_num", "point_index",
                         "x_m", "y_m", "z_m", "doppler_m_s", "snr_ti_units",
                         "range_m", "azimuth_rad", "elevation_rad", "session_label"])
        summary = csv.writer(frame_file)
        summary.writerow(["host_time_utc", "frame_num", "num_points", "reported_points",
                          "num_tlvs", "has_tlv_1020", "packet_bytes"])

        data_port.reset_input_buffer()
        send_configuration(cli_port, config)
        print(f"Receiving point-cloud packets on {args.data} (Ctrl+C to stop)...")
        start = time.monotonic()
        try:
            stop_at = start + args.duration if args.duration > 0 else None
            for packet in packets_from_serial(data_port, stop_at):
                # Preserve all complete framed packets, *including* ones that
                # our decoder rejects, to make debugging/reparsing possible.
                raw_file.write(packet)
                try:
                    frame_num, reported, n_tlvs, found_cloud, points = decode_frame(packet)
                except ValueError as exc:
                    invalid += 1
                    if invalid <= 5:
                        print(f"Skipping malformed packet: {exc}")
                    continue
                now = datetime.now(timezone.utc).isoformat()
                mono_ns = time.monotonic_ns()
                frames += 1
                point_count += len(points)
                no_cloud_tlv += not found_cloud
                summary.writerow([now, frame_num, len(points), reported,
                                  n_tlvs, int(found_cloud), len(packet)])
                for index, values in enumerate(points):
                    writer.writerow([now, mono_ns, frame_num, index, *values, args.label])
                if last_frame_num is not None and frame_num > last_frame_num + 1:
                    skipped = frame_num - last_frame_num - 1
                    missing_frames += skipped
                    print(f"Warning: frame jump {last_frame_num} -> {frame_num} "
                          f"({skipped} frames missing)")
                last_frame_num = frame_num
                if points and not first_sample_shown:
                    p = points[0]
                    print(f"First point: X={p[0]:.2f} Y={p[1]:.2f} Z={p[2]:.2f} m, "
                          f"Doppler={p[3]:+.2f} m/s, SNR={p[4]:.2f} (TI units)")
                    first_sample_shown = True
                if frames % 20 == 0:
                    print(f"Frames: {frames}, points: {point_count}, last frame: {frame_num}, "
                          f"last frame points: {len(points)}")
        except KeyboardInterrupt:
            print("Capture stopped by user.")
        finally:
            point_file.flush()
            frame_file.flush()
            raw_file.flush()
    print(f"Finished: {frames} valid frames, {point_count} points, "
          f"{invalid} malformed packets, {missing_frames} frame numbers missing, "
          f"{no_cloud_tlv} frames without TLV 1020.")
    print("Raw frames.bin includes all framed packets, even rejected ones.")
    print(f"Files: {output / 'points.csv'}, frames.csv, frames.bin, config_used.cfg, metadata.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AWR/IWR6843 3D People Tracking point-cloud logger")
    parser.add_argument("--cli", required=True, help="Enhanced/CLI COM port, e.g. COM5")
    parser.add_argument("--data", required=True, help="Standard/data COM port, e.g. COM6")
    parser.add_argument("--cfg", required=True, help="Path to matching AOP_6m_default.cfg")
    parser.add_argument("--out", required=True, help="New session folder (must not already exist)")
    parser.add_argument("--label", default="unlabeled", help="Ground truth session label")
    parser.add_argument("--duration", type=float, default=30, help="Capture seconds; 0=until Ctrl+C")
    run(parser.parse_args())
