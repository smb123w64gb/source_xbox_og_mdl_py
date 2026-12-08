"""Utilities for extracting, converting, and flattening Source mstudioanim_t RLE blobs.

Supports:
- Standard inline mstudioanim_t linked lists (PC v44-v48 & Xbox v47)
- Converting PC v45+ STUDIO_ANIM_RAWROT2 (Quaternion64, 8B) -> STUDIO_ANIM_RAWROT (Quaternion48, 6B)
- Flattening PC v45+ sectioned animations (sectionframes > 0) into a single unsectioned
  mstudioanim_t RLE stream compatible with Original Xbox MDL v47.
"""

from __future__ import annotations

import math
import struct
from typing import Dict, List, Optional, Tuple

STUDIO_ANIM_RAWPOS = 0x01
STUDIO_ANIM_RAWROT = 0x02
STUDIO_ANIM_ANIMPOS = 0x04
STUDIO_ANIM_ANIMROT = 0x08
STUDIO_ANIM_DELTA = 0x10
STUDIO_ANIM_RAWROT2 = 0x20


def quat64_to_quat48(q64: bytes) -> bytes:
    """Convert Source Quaternion64 (21/21/21/1 bits) to Quaternion48 (16/16/15/1 bits)."""
    val = struct.unpack("<Q", q64)[0]
    ix = val & 0x1FFFFF
    iy = (val >> 21) & 0x1FFFFF
    iz = (val >> 42) & 0x1FFFFF
    wneg = (val >> 63) & 1

    x = (ix - 1048576.0) / 1048576.5
    y = (iy - 1048576.0) / 1048576.5
    z = (iz - 1048576.0) / 1048576.5

    # Clamp to [-1, 1] and quantize to Quaternion48
    def _clamp(v: float) -> float:
        return -1.0 if v < -1.0 else (1.0 if v > 1.0 else v)

    qx = max(0, min(65535, int(round(_clamp(x) * 32768.0 + 32768.0))))
    qy = max(0, min(65535, int(round(_clamp(y) * 32768.0 + 32768.0))))
    qz = max(0, min(32767, int(round(_clamp(z) * 16384.0 + 16384.0))))
    qz_w = qz | (wneg << 15)
    return struct.pack("<HHH", qx, qy, qz_w)


def _decode_rle_channel(data: bytes, offset: int, numframes: int) -> List[int]:
    """Decode a Source mstudioanimvalue_t RLE stream into `numframes` int16 samples."""
    out: List[int] = []
    pos = offset
    while len(out) < numframes and pos + 2 <= len(data):
        valid = data[pos]
        total = data[pos + 1]
        pos += 2
        if total == 0:
            break
        last_val = 0
        for j in range(valid):
            if pos + 2 > len(data):
                break
            last_val = struct.unpack_from("<h", data, pos)[0]
            pos += 2
            if len(out) < numframes:
                out.append(last_val)
        for _ in range(max(0, total - valid)):
            if len(out) < numframes:
                out.append(last_val)
    while len(out) < numframes:
        out.append(out[-1] if out else 0)
    return out


def _encode_rle_channel(samples: List[int]) -> bytes:
    """Encode a list of int16 samples into a compact Source mstudioanimvalue_t RLE stream."""
    if not samples:
        return b""
    out = bytearray()
    n = len(samples)
    i = 0
    while i < n:
        # Collect a run of up to 255 samples; coalesce trailing repeats into (valid, total)
        run_end = min(n, i + 255)
        chunk = samples[i:run_end]
        # Find if chunk ends with repeated values (or is all repeated)
        # Split into runs where a repeated tail >= 3 triggers a new span
        vals: List[int] = []
        j = i
        while j < n and len(vals) < 255:
            # Check if samples[j..] has a repeat run of length >= 3
            rep = 1
            while j + rep < n and rep < 255 and samples[j + rep] == samples[j]:
                rep += 1
            if rep >= 3:
                if len(vals) + rep <= 255:
                    vals.append(samples[j])
                    valid = len(vals)
                    total = valid + (rep - 1)
                    out.append(valid)
                    out.append(total)
                    for v in vals:
                        out.extend(struct.pack("<h", max(-32768, min(32767, v))))
                    j += rep
                    vals = []
                    break
                else:
                    # Flush current vals first, handle repeat next iteration
                    break
            else:
                vals.append(samples[j])
                j += 1
        if vals:
            out.append(len(vals))
            out.append(len(vals))
            for v in vals:
                out.extend(struct.pack("<h", max(-32768, min(32767, v))))
        i = j
    return bytes(out)


def _measure_rle_channel(data: bytes, offset: int, numframes: int) -> int:
    """Return byte length of a Source mstudioanimvalue_t RLE stream covering `numframes`."""
    frames = 0
    pos = offset
    while frames < numframes and pos + 2 <= len(data):
        valid = data[pos]
        total = data[pos + 1]
        pos += 2 + valid * 2
        if total == 0:
            break
        frames += total
    return pos - offset


def _parse_anim_list(
    data: bytes, base_off: int, numframes: int
) -> List[Tuple[int, int, Optional[bytes], Optional[bytes], Optional[List[Optional[List[int]]]], Optional[List[Optional[List[int]]]]]]:
    """Parse an mstudioanim_t linked list into per-bone records:
    (bone, flags, rawrot48_bytes, rawpos48_bytes, animrot_channels[3], animpos_channels[3]).
    """
    records = []
    cur = base_off
    seen = set()
    while cur + 4 <= len(data) and cur not in seen:
        seen.add(cur)
        bone, flags, nxt = struct.unpack_from("<BBh", data, cur)
        if bone == 255:
            break
        p = cur + 4
        rawrot: Optional[bytes] = None
        rawpos: Optional[bytes] = None
        animrot: Optional[List[Optional[List[int]]]] = None
        animpos: Optional[List[Optional[List[int]]]] = None

        # Order in Source studio.h (mstudioanim_t::pRotV / pPosV / pQuat / pPos):
        # 1. ANIMROT (0x08) or RAWROT (0x02) or RAWROT2 (0x20)
        # 2. ANIMPOS (0x04) or RAWPOS (0x01)
        if flags & STUDIO_ANIM_RAWROT2:
            rawrot = quat64_to_quat48(data[p : p + 8])
            p += 8
            flags = (flags & ~STUDIO_ANIM_RAWROT2) | STUDIO_ANIM_RAWROT
        elif flags & STUDIO_ANIM_RAWROT:
            rawrot = data[p : p + 6]
            p += 6
        elif flags & STUDIO_ANIM_ANIMROT:
            vptr_off = p
            offs = struct.unpack_from("<3h", data, p)
            p += 6
            animrot = [
                _decode_rle_channel(data, vptr_off + o, numframes) if o != 0 else None
                for o in offs
            ]

        if flags & STUDIO_ANIM_RAWPOS:
            rawpos = data[p : p + 6]
            p += 6
        elif flags & STUDIO_ANIM_ANIMPOS:
            vptr_off = p
            offs = struct.unpack_from("<3h", data, p)
            p += 6
            animpos = [
                _decode_rle_channel(data, vptr_off + o, numframes) if o != 0 else None
                for o in offs
            ]

        records.append((bone, flags, rawrot, rawpos, animrot, animpos))
        if nxt == 0:
            break
        cur += nxt
    return records


def _serialize_anim_list(
    records: List[Tuple[int, int, Optional[bytes], Optional[bytes], Optional[List[Optional[List[int]]]], Optional[List[Optional[List[int]]]]]]
) -> bytes:
    """Serialize per-bone mstudioanim_t records into a self-contained Xbox/PC v44-v47 blob."""
    if not records:
        return struct.pack("<BBH", 255, 0, 0)

    out = bytearray()
    for idx, (bone, flags, rawrot, rawpos, animrot, animpos) in enumerate(records):
        rec_start = len(out)
        out.extend(struct.pack("<BBh", bone & 0xFF, flags & 0xFF, 0))

        rot_vptr_off = -1
        pos_vptr_off = -1

        if flags & STUDIO_ANIM_RAWROT:
            out.extend(rawrot if rawrot and len(rawrot) == 6 else b"\x00" * 6)
        elif flags & STUDIO_ANIM_ANIMROT:
            rot_vptr_off = len(out)
            out.extend(b"\x00" * 6)

        if flags & STUDIO_ANIM_RAWPOS:
            out.extend(rawpos if rawpos and len(rawpos) == 6 else b"\x00" * 6)
        elif flags & STUDIO_ANIM_ANIMPOS:
            pos_vptr_off = len(out)
            out.extend(b"\x00" * 6)

        if rot_vptr_off >= 0 and animrot is not None:
            rel_offs = [0, 0, 0]
            for c in range(3):
                if animrot[c] is not None:
                    rel_offs[c] = len(out) - rot_vptr_off
                    out.extend(_encode_rle_channel(animrot[c]))
            struct.pack_into("<3h", out, rot_vptr_off, *rel_offs)

        if pos_vptr_off >= 0 and animpos is not None:
            rel_offs = [0, 0, 0]
            for c in range(3):
                if animpos[c] is not None:
                    rel_offs[c] = len(out) - pos_vptr_off
                    out.extend(_encode_rle_channel(animpos[c]))
            struct.pack_into("<3h", out, pos_vptr_off, *rel_offs)

        # Pad each mstudioanim_t record to 4 bytes
        while len(out) % 4 != 0:
            out.append(0)

        nxt = (len(out) - rec_start) if (idx + 1 < len(records)) else 0
        struct.pack_into("<h", out, rec_start + 2, nxt)

    return bytes(out)


def extract_inline_anim(
    data: bytes,
    animdesc_off: int,
    numframes: int,
    animindex: int,
    sectionindex: int = 0,
    sectionframes: int = 0,
) -> bytes:
    """Extract an inline animation (unsectioned or v45+ sectioned) into a clean mstudioanim_t blob."""
    if numframes <= 0:
        numframes = 1

    # Case 1: v45+ sectioned animation -> flatten all inline sections into one unsectioned RLE blob
    if sectionframes > 0 and sectionindex != 0:
        numsections = (numframes // sectionframes) + 2
        sec_base = animdesc_off + sectionindex
        # Collect per-bone data across all sections
        bone_order: List[int] = []
        bone_delta: Dict[int, int] = {}
        bone_rawrot: Dict[int, bytes] = {}
        bone_rawpos: Dict[int, bytes] = {}
        bone_animrot: Dict[int, List[Optional[List[int]]]] = {}
        bone_animpos: Dict[int, List[Optional[List[int]]]] = {}

        frames_done = 0
        for s in range(numsections):
            if frames_done >= numframes:
                break
            if sec_base + (s + 1) * 8 > len(data):
                break
            s_ab, s_aidx = struct.unpack_from("<2i", data, sec_base + s * 8)
            if s_ab != 0 or s_aidx == 0:
                break
            # Source sections overlap by 1 frame at the end except the final section
            rem = numframes - frames_done
            sec_len = min(rem, sectionframes)
            sec_read_frames = min(rem, sectionframes + 1)
            recs = _parse_anim_list(data, animdesc_off + s_aidx, sec_read_frames)
            for bone, flags, rawrot, rawpos, animrot, animpos in recs:
                if bone not in bone_delta:
                    bone_order.append(bone)
                    bone_delta[bone] = flags & STUDIO_ANIM_DELTA
                if rawrot is not None and bone not in bone_animrot:
                    bone_rawrot[bone] = rawrot
                if rawpos is not None and bone not in bone_animpos:
                    bone_rawpos[bone] = rawpos
                if animrot is not None:
                    if bone not in bone_animrot:
                        bone_animrot[bone] = [None, None, None]
                    for c in range(3):
                        if animrot[c] is not None:
                            if bone_animrot[bone][c] is None:
                                bone_animrot[bone][c] = [0] * frames_done
                            bone_animrot[bone][c].extend(animrot[c][:sec_len])
                if animpos is not None:
                    if bone not in bone_animpos:
                        bone_animpos[bone] = [None, None, None]
                    for c in range(3):
                        if animpos[c] is not None:
                            if bone_animpos[bone][c] is None:
                                bone_animpos[bone][c] = [0] * frames_done
                            bone_animpos[bone][c].extend(animpos[c][:sec_len])
            # Pad any bones that weren't present in this section
            frames_done += sec_len
            for b in bone_order:
                if b in bone_animrot:
                    for c in range(3):
                        ch = bone_animrot[b][c]
                        if ch is not None and len(ch) < frames_done:
                            ch.extend([ch[-1] if ch else 0] * (frames_done - len(ch)))
                if b in bone_animpos:
                    for c in range(3):
                        ch = bone_animpos[b][c]
                        if ch is not None and len(ch) < frames_done:
                            ch.extend([ch[-1] if ch else 0] * (frames_done - len(ch)))

        merged = []
        for b in bone_order:
            fl = bone_delta[b]
            rr = None
            rp = None
            ar = None
            ap = None
            if b in bone_animrot and any(ch is not None for ch in bone_animrot[b]):
                fl |= STUDIO_ANIM_ANIMROT
                ar = bone_animrot[b]
            elif b in bone_rawrot:
                fl |= STUDIO_ANIM_RAWROT
                rr = bone_rawrot[b]
            if b in bone_animpos and any(ch is not None for ch in bone_animpos[b]):
                fl |= STUDIO_ANIM_ANIMPOS
                ap = bone_animpos[b]
            elif b in bone_rawpos:
                fl |= STUDIO_ANIM_RAWPOS
                rp = bone_rawpos[b]
            if fl & (STUDIO_ANIM_RAWROT | STUDIO_ANIM_RAWPOS | STUDIO_ANIM_ANIMROT | STUDIO_ANIM_ANIMPOS):
                merged.append((b, fl, rr, rp, ar, ap))
        return _serialize_anim_list(merged)

    # Case 2: Standard unsectioned inline mstudioanim_t
    if animindex == 0:
        return struct.pack("<BBH", 255, 0, 0)
    recs = _parse_anim_list(data, animdesc_off + animindex, numframes)
    return _serialize_anim_list(recs)
