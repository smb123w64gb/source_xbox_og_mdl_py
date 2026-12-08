"""Low-level binary decoding helpers for Original Xbox Source Engine formats."""

from __future__ import annotations

import struct
from typing import Tuple


def unpack_8_24(word: int, signed_count: bool = True) -> Tuple[int, int]:
    """Unpack an Xbox packed 32-bit (count:8, offset:24) bitfield.

    Matches MSVC x86 bitfield codegen in hl2d_xbox.xbe:
      count  = (word << 24) >> 24  (signed) or (word & 0xFF) (unsigned)
      offset = (word >> 8)         (arithmetic / signed 24-bit)
    """
    count = word & 0xFF
    if signed_count and (count & 0x80):
        count -= 0x100
    offset = word >> 8
    if offset & 0x800000:
        offset -= 0x1000000
    return count, offset


def half_to_float(bits: int) -> float:
    """Decode an IEEE-754 binary16 (float16) 16-bit integer to Python float."""
    s = (bits >> 15) & 1
    e = (bits >> 10) & 0x1F
    m = bits & 0x3FF
    if e == 0:
        val = (2.0 ** -14) * (m / 1024.0)
    elif e == 31:
        if m:
            return float("nan")
        val = float("inf")
    else:
        val = (2.0 ** (e - 15)) * (1.0 + m / 1024.0)
    return -val if s else val


def pack_8_24(count: int, offset: int, signed_count: bool = True) -> int:
    """Pack a (count:8, offset:24) bitfield into a 32-bit unsigned word."""
    if signed_count:
        if not (-128 <= count <= 127):
            raise ValueError(f"Signed 8-bit count out of range: {count}")
    else:
        if not (0 <= count <= 255):
            raise ValueError(f"Unsigned 8-bit count out of range: {count}")
    if not (-0x800000 <= offset <= 0x7FFFFF):
        raise ValueError(f"Signed 24-bit offset out of range: {offset}")
    return (count & 0xFF) | ((offset & 0xFFFFFF) << 8)


def float_to_half(val: float) -> int:
    """Encode a Python float into an IEEE-754 binary16 (float16) uint16."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    sign = (bits >> 16) & 0x8000
    exp = ((bits >> 23) & 0xFF) - 127
    mant = bits & 0x7FFFFF
    if exp == 128:  # inf / nan
        return sign | 0x7C00 | (0x0200 if mant else 0)
    if exp > 15:  # overflow -> inf
        return sign | 0x7C00
    if exp < -14:  # subnormal or zero
        if exp < -24:
            return sign
        mant |= 0x800000
        shift = -exp - 14
        return sign | (mant >> (shift + 13))
    return sign | ((exp + 15) << 10) | (mant >> 13)


def pack_vector48(vec: Tuple[float, float, float]) -> bytes:
    """Pack a 3-float vector into a 6-byte Vector48 (3x IEEE-754 float16)."""
    return struct.pack("<3H", float_to_half(vec[0]), float_to_half(vec[1]), float_to_half(vec[2]))


def read_vector48(buf: bytes, offset: int) -> Tuple[float, float, float]:
    """Read a 6-byte Vector48 (3x IEEE-754 float16)."""
    x, y, z = struct.unpack_from("<3H", buf, offset)
    return (half_to_float(x), half_to_float(y), half_to_float(z))


def read_cstring(buf: bytes, offset: int) -> str:
    """Read a null-terminated ASCII/Latin-1 string at `offset` (empty if 0 or OOB)."""
    if offset <= 0 or offset >= len(buf):
        return ""
    end = buf.find(b"\x00", offset)
    if end == -1:
        end = len(buf)
    return buf[offset:end].decode("latin-1", errors="replace")


def read_rel_cstring(buf: bytes, base: int, rel_offset: int) -> str:
    """Read a null-terminated string at `base + rel_offset`."""
    if rel_offset == 0:
        return ""
    return read_cstring(buf, base + rel_offset)
