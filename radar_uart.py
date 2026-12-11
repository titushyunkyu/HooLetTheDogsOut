"""Configure the TI radar and decode live or recorded UART frames."""

import math
import struct
import time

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


def packets_from_file(path):
    """Yield framed UART packets from a recorded binary stream."""
    with open(path, 'rb') as f:
        while True:
            header_bytes = f.read(HEADER.size)
            if not header_bytes:
                return
            if len(header_bytes) != HEADER.size or header_bytes[:8] != MAGIC:
                raise ValueError('invalid frame magic/header in binary capture')
            h = HEADER.unpack(header_bytes)
            length = h[2]
            if length < HEADER.size or length > MAX_FRAME_BYTES:
                raise ValueError('invalid frame size')
            payload = f.read(length - HEADER.size)
            if len(payload) != length - HEADER.size:
                raise ValueError('truncated binary frame')
            yield header_bytes + payload
