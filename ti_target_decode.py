"""Decode TI xWR6843 3D People Tracking target TLVs from an already-framed UART packet.

This does NOT change the existing point-cloud decoder or TI firmware.
TLV 1011 refers to the PREVIOUS frame's point cloud; do not treat it as current.
See TI's 3D People Tracking User Guide (Radar Toolbox), UART Output Data Format.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import struct

MAGIC = b"\x02\x01\x04\x03\x06\x05\x08\x07"
HEADER = struct.Struct('<8s8I')
TLV = struct.Struct('<II')
TARGET = struct.Struct('<I27f')  # 112 bytes: id + 27 floats
HEIGHT = struct.Struct('<Iff')   # 12 bytes: id, max z, min z


@dataclass(frozen=True)
class TITarget:
    tid: int
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    ax: float
    ay: float
    az: float
    confidence: float
    gate_gain: float
    height_max: float | None = None
    height_min: float | None = None

    def as_dict(self):
        return asdict(self)


def parse_ti_target_tlvs(packet: bytes):
    """Return (current_frame_targets, prev_frame_point_track_ids, presence).

    Only parses documented TI target TLVs; unknown TLVs are skipped.
    Raises ValueError for structurally invalid packets. No assumptions about
    height, motion, dog identity, or confidence calibration are made.
    """
    if len(packet) < HEADER.size or packet[:8] != MAGIC:
        raise ValueError('bad TI frame header')
    (_magic, _ver, plen, _platform, _frame, _cycles, _npts, n_tlvs, _sub) = HEADER.unpack_from(packet)
    if plen != len(packet) or n_tlvs > 64:
        raise ValueError('invalid packet length or TLV count')
    cursor = HEADER.size
    targets = []
    heights = {}
    prev_point_ids = None
    presence = None
    for _ in range(n_tlvs):
        if cursor + TLV.size > len(packet):
            raise ValueError('truncated TLV header')
        kind, length = TLV.unpack_from(packet, cursor)
        cursor += TLV.size
        if cursor + length > len(packet):
            raise ValueError('TLV overflows packet')
        data = memoryview(packet)[cursor:cursor + length]
        cursor += length
        if kind == 1010:
            if length % TARGET.size:
                raise ValueError('TLV 1010 must have 112 bytes per target')
            for off in range(0, length, TARGET.size):
                t = TARGET.unpack_from(data, off)
                vals = t[1:10]
                if not all(math.isfinite(v) for v in vals):
                    continue
                targets.append(TITarget(
                    tid=int(t[0]), x=t[1], y=t[2], z=t[3],
                    vx=t[4], vy=t[5], vz=t[6],
                    ax=t[7], ay=t[8], az=t[9],
                    gate_gain=t[-2], confidence=t[-1],
                ))
        elif kind == 1012:
            if length % HEIGHT.size:
                raise ValueError('TLV 1012 must have 12 bytes per target')
            for off in range(0, length, HEIGHT.size):
                tid, zmax, zmin = HEIGHT.unpack_from(data, off)
                heights[tid] = (zmax, zmin)
        elif kind == 1011:
            prev_point_ids = bytes(data)
        elif kind == 1021:
            if length != 4:
                raise ValueError('presence TLV must have 4 bytes')
            presence = struct.unpack_from('<I', data)[0]
    # TI's only packet padding is at the end, to the next multiple of 32 bytes.
    if (cursor + 31) // 32 * 32 != len(packet):
        raise ValueError('inconsistent 32-byte packet padding')
    from dataclasses import replace
    return ([replace(t, height_max=heights[t.tid][0],
                     height_min=heights[t.tid][1]) if t.tid in heights else t
             for t in targets], prev_point_ids, presence)
