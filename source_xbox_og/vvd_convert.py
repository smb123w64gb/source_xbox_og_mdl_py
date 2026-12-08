"""Bidirectional converter between Original Xbox .vvd (68-byte hdr) and PC .vvd (64-byte hdr)."""

from __future__ import annotations

import struct
from pathlib import Path

from .vvd import VVD_MAGIC, VVD_VERSION


def _align16(n: int) -> int:
    return (n + 15) & ~15


def xbox_vvd_to_pc(data: bytes, new_checksum: int | None = None) -> bytes:
    """Convert an Original Xbox .vvd (IDSV v4, 68-byte header) to PC Source 2004/2006 .vvd (64-byte header)."""
    if len(data) < 0x44 or data[0:4] != VVD_MAGIC:
        raise ValueError("Invalid Xbox VVD file")
    version, checksum, num_lods = struct.unpack_from("<iIi", data, 4)
    if version != VVD_VERSION:
        raise ValueError(f"Unsupported VVD version {version}")
    lod_verts = struct.unpack_from("<8i", data, 0x10)
    num_fixups, fixup_start, vert_start, tang_start = struct.unpack_from("<4i", data, 0x30)

    if new_checksum is not None:
        checksum = new_checksum & 0xFFFFFFFF

    fixup_bytes = data[fixup_start : fixup_start + num_fixups * 12] if num_fixups > 0 else b""
    vert_bytes = data[vert_start:tang_start] if tang_start >= vert_start else data[vert_start:]
    tang_bytes = data[tang_start:] if tang_start >= vert_start else b""

    out_fixup_start = 0x40
    out_vert_start = _align16(out_fixup_start + len(fixup_bytes))
    pad1 = b"\x00" * (out_vert_start - (out_fixup_start + len(fixup_bytes)))
    out_tang_start = out_vert_start + len(vert_bytes)

    hdr = struct.pack(
        "<4siIi8i4i",
        VVD_MAGIC,
        VVD_VERSION,
        checksum,
        num_lods,
        *lod_verts,
        num_fixups,
        out_fixup_start,
        out_vert_start,
        out_tang_start,
    )
    return hdr + fixup_bytes + pad1 + vert_bytes + tang_bytes


def pc_vvd_to_xbox(data: bytes, new_checksum: int | None = None) -> bytes:
    """Convert a PC Source 2004/2006 .vvd (IDSV v4, 64-byte header) to Original Xbox .vvd (68-byte header)."""
    if len(data) < 0x40 or data[0:4] != VVD_MAGIC:
        raise ValueError("Invalid PC VVD file")
    version, checksum, num_lods = struct.unpack_from("<iIi", data, 4)
    if version != VVD_VERSION:
        raise ValueError(f"Unsupported VVD version {version}")
    lod_verts = struct.unpack_from("<8i", data, 0x10)
    num_fixups, fixup_start, vert_start, tang_start = struct.unpack_from("<4i", data, 0x30)

    if new_checksum is not None:
        checksum = new_checksum & 0xFFFFFFFF

    fixup_bytes = data[fixup_start : fixup_start + num_fixups * 12] if num_fixups > 0 else b""
    vert_bytes = data[vert_start:tang_start] if tang_start >= vert_start else data[vert_start:]
    tang_bytes = data[tang_start:] if tang_start >= vert_start else b""

    out_fixup_start = 0x44
    out_vert_start = _align16(out_fixup_start + len(fixup_bytes))
    pad1 = b"\x00" * (out_vert_start - (out_fixup_start + len(fixup_bytes)))
    out_tang_start = out_vert_start + len(vert_bytes)
    total_len = out_tang_start + len(tang_bytes)

    hdr = struct.pack(
        "<4siIi8i5i",
        VVD_MAGIC,
        VVD_VERSION,
        checksum,
        num_lods,
        *lod_verts,
        num_fixups,
        out_fixup_start,
        out_vert_start,
        out_tang_start,
        total_len,
    )
    return hdr + fixup_bytes + pad1 + vert_bytes + tang_bytes


def convert_vvd_file(src: str | Path, dst: str | Path, to_xbox: bool, new_checksum: int | None = None) -> None:
    raw = Path(src).read_bytes()
    out = pc_vvd_to_xbox(raw, new_checksum) if to_xbox else xbox_vvd_to_pc(raw, new_checksum)
    Path(dst).write_bytes(out)
