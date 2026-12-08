"""Parser and bidirectional converter for Half-Life 2 .ani streamed animation files (IDAG v47 <-> v44)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

ANI_MAGIC = b"IDAG"
ANI_PC_VERSION = 44
ANI_XBOX_VERSION = 47
PC_HDR_SIZE = 0x198
XBOX_BLOCK_ALIGN = 0x200
XBOX_SECTOR_ALIGN = 0x800


def _align(n: int, align: int) -> int:
    return (n + align - 1) & ~(align - 1)


@dataclass
class AniFile:
    version: int
    checksum: int
    length: int
    is_xbox: bool

    @classmethod
    def from_file(cls, path: str | Path) -> "AniFile":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "AniFile":
        if len(data) < 0xD0:
            raise ValueError(f"ANI too small ({len(data)} bytes)")
        if data[0:4] != ANI_MAGIC:
            raise ValueError(f"Invalid ANI magic {data[0:4]!r}, expected {ANI_MAGIC!r}")
        version, checksum = struct.unpack_from("<iI", data, 4)
        if version == ANI_XBOX_VERSION:
            length = struct.unpack_from("<i", data, 0x10)[0]
            if length != len(data):
                raise ValueError(f"Xbox ANI length mismatch: header={length}, file={len(data)}")
            return cls(version=version, checksum=checksum, length=length, is_xbox=True)
        if version in (44, 45, 46, 48, 49):
            return cls(version=version, checksum=checksum, length=len(data), is_xbox=False)
        raise ValueError(f"Unsupported ANI version {version}")


def convert_ani_bytes(
    ani_data: bytes,
    animblocks: List[Tuple[int, int]],
    to_xbox: bool,
) -> Tuple[bytes, List[Tuple[int, int]]]:
    """Convert an .ani file between Xbox v47 (512B-aligned blocks, 2048B-padded) and PC v44 (0x198 packed).

    Returns (new_ani_bytes, updated_animblocks) where updated_animblocks contains
    the new (datastart, dataend) offsets for the paired .mdl.
    """
    hdr = AniFile.from_bytes(ani_data)
    out = bytearray()
    new_blocks: List[Tuple[int, int]] = []

    if to_xbox:
        out.extend(b"\x00" * XBOX_BLOCK_ALIGN)
        for ds, de in animblocks:
            if ds <= 0 or de <= ds or de > len(ani_data):
                new_blocks.append((ds, de))
                continue
            payload = ani_data[ds:de]
            pos = _align(len(out), XBOX_BLOCK_ALIGN)
            if pos > len(out):
                out.extend(b"\x00" * (pos - len(out)))
            out.extend(payload)
            end = _align(len(out), XBOX_BLOCK_ALIGN)
            if end > len(out):
                out.extend(b"\x00" * (end - len(out)))
            new_blocks.append((pos, end))
        total_len = _align(len(out), XBOX_SECTOR_ALIGN)
        if total_len > len(out):
            out.extend(b"\x00" * (total_len - len(out)))
        struct.pack_into("<4siIii", out, 0, ANI_MAGIC, ANI_XBOX_VERSION, hdr.checksum, 0, len(out))
    else:
        out.extend(b"\x00" * PC_HDR_SIZE)
        for ds, de in animblocks:
            if ds <= 0 or de <= ds or de > len(ani_data):
                new_blocks.append((ds, de))
                continue
            payload = ani_data[ds:de]
            pos = len(out)
            out.extend(payload)
            new_blocks.append((pos, len(out)))
        struct.pack_into("<4siI", out, 0, ANI_MAGIC, ANI_PC_VERSION, hdr.checksum)
        struct.pack_into("<i", out, 0x4C, len(out))

    return bytes(out), new_blocks
