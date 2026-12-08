"""Parser and bidirectional converter for Half-Life 2 (Original Xbox) .phx <-> PC .phy physics files.

Both .phx and .phy share the exact same 16-byte phyheader_t and VPHY IVP compact
surface solid blocks. The only difference is the trailing metadata section:
  - PC .phy:   ASCII KeyValues text (`solid { ... }`, `ragdollconstraint { ... }`, etc.)
  - Xbox .phx: Binary `CPackedPhysicsDescription` (uint16 numSections + typed sections)
"""

from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .binary_utils import float_to_half, half_to_float

VPHY_MAGIC = b"VPHY"

# Xbox HL2 surfaceproperties.txt index -> name mapping (verified across retail corpus)
XBOX_SURFACEPROPS: Dict[int, str] = {
    0x00: "default",
    0x01: "solidmetal",
    0x03: "metal",
    0x05: "slipperymetal",
    0x06: "metalgrate",
    0x07: "metalvent",
    0x08: "metalpanel",
    0x09: "dirt",
    0x0D: "tile",
    0x0E: "wood",
    0x10: "wood_box",
    0x11: "Wood_Crate",
    0x12: "wood_plank",
    0x13: "wood_solid",
    0x14: "Wood_Furniture",
    0x15: "Wood_Panel",
    0x1B: "glass",
    0x1C: "computer",
    0x1D: "concrete",
    0x1E: "rock",
    0x1F: "porcelain",
    0x20: "boulder",
    0x22: "brick",
    0x24: "chainlink",
    0x26: "flesh",
    0x28: "alienflesh",
    0x2A: "watermelon",
    0x2D: "carpet",
    0x2E: "plaster",
    0x2F: "cardboard",
    0x30: "plastic_barrel",
    0x31: "Plastic_Box",
    0x32: "plastic",
    0x33: "item",
    0x36: "rubber",
    0x37: "rubbertire",
    0x3D: "glassbottle",
    0x3E: "pottery",
    0x3F: "grenade",
    0x40: "canister",
    0x41: "metal_barrel",
    0x42: "floating_metal_barrel",
    0x43: "plastic_barrel_buoyant",
    0x44: "roller",
    0x45: "popcan",
    0x46: "paintcan",
    0x47: "paper",
    0x4A: "weapon",
    0x51: "metalvehicle",
    0x52: "crowbar",
    0x55: "gunship",
    0x56: "strider",
    0x57: "antlion",
    0x58: "combine_metal",
    0x59: "combine_glass",
    0x5A: "zombieflesh",
    0x7F: "concrete",
}
_SURFACEPROP_TO_ID: Dict[str, int] = {v.lower(): k for k, v in XBOX_SURFACEPROPS.items()}

_SECTION_RECORD_SIZES: Dict[int, int] = {
    0: 4,   # float table
    3: 12,  # Vector table
    4: 12,  # packedsolid_t
    5: 11,  # packedragdollconstraint_t
    6: 2,   # packedcollisionrule_t
    7: 5,   # packedanimatedfriction_t
    8: 9,   # packedbreakmodel_t
}


@dataclass
class PhxSolid:
    index: int
    name: str
    parent: str
    mass: float
    volume: float
    surfaceprop: str
    inertia: float = 1.0
    damping: float = 0.0
    rotdamping: float = 0.0
    drag: float = 0.0


@dataclass
class PhxConstraint:
    parent: int
    child: int
    xmin: int
    xmax: int
    xfriction: float
    ymin: int
    ymax: int
    yfriction: float
    zmin: int
    zmax: int
    zfriction: float


@dataclass
class PhxCollisionRule:
    a: int
    b: int


@dataclass
class PhxFile:
    header_size: int
    id: int
    solid_count: int
    checksum: int
    vphy_solids_raw: List[bytes] = field(default_factory=list)
    floats: List[float] = field(default_factory=list)
    strings: List[str] = field(default_factory=list)
    vectors: List[Tuple[float, float, float]] = field(default_factory=list)
    solids: List[PhxSolid] = field(default_factory=list)
    constraints: List[PhxConstraint] = field(default_factory=list)
    collision_rules: List[PhxCollisionRule] = field(default_factory=list)
    break_models_raw: List[bytes] = field(default_factory=list)
    animated_friction_raw: List[bytes] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "PhxFile":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "PhxFile":
        if len(data) < 16:
            raise ValueError(f"PHX too small ({len(data)} bytes)")
        hsize, hid, nsolids, chk = struct.unpack_from("<iiiI", data, 0)
        if hsize != 16:
            raise ValueError(f"Unexpected PHX header size {hsize}")

        off = hsize
        vphy_blocks: List[bytes] = []
        for _ in range(nsolids):
            if off + 4 > len(data):
                raise ValueError("Truncated PHX solid size")
            sz = struct.unpack_from("<i", data, off)[0]
            block = data[off + 4 : off + 4 + sz]
            if len(block) != sz or block[:4] != VPHY_MAGIC:
                raise ValueError("Invalid VPHY block in PHX")
            vphy_blocks.append(block)
            off += 4 + sz

        phx = cls(header_size=hsize, id=hid, solid_count=nsolids, checksum=chk, vphy_solids_raw=vphy_blocks)
        tail = data[off:]
        if len(tail) < 2:
            return phx

        nsec = struct.unpack_from("<H", tail, 0)[0]
        pos = 2
        raw_solids: List[Tuple[int, ...]] = []
        raw_constraints: List[Tuple[int, ...]] = []

        for _ in range(nsec):
            if pos + 2 > len(tail):
                raise ValueError("Truncated PHX section header")
            stype, scnt = tail[pos], tail[pos + 1]
            pos += 2
            if stype == 0:
                phx.floats = list(struct.unpack_from(f"<{scnt}f", tail, pos))
                pos += scnt * 4
            elif stype == 2:
                slen = struct.unpack_from("<H", tail, pos)[0]
                pos += 2
                sblob = tail[pos : pos + slen]
                pos += slen
                phx.strings = [s.decode("latin-1", errors="replace") for s in sblob.split(b"\x00")[:scnt]]
            elif stype == 3:
                phx.vectors = [struct.unpack_from("<3f", tail, pos + i * 12) for i in range(scnt)]
                pos += scnt * 12
            elif stype == 4:
                for i in range(scnt):
                    raw_solids.append(struct.unpack_from("<HH8B", tail, pos + i * 12))
                pos += scnt * 12
            elif stype == 5:
                for i in range(scnt):
                    raw_constraints.append(struct.unpack_from("<BBbbBbbBbbB", tail, pos + i * 11))
                pos += scnt * 11
            elif stype == 6:
                for i in range(scnt):
                    a, b = struct.unpack_from("<BB", tail, pos + i * 2)
                    phx.collision_rules.append(PhxCollisionRule(a=a, b=b))
                pos += scnt * 2
            elif stype == 7:
                for i in range(scnt):
                    phx.animated_friction_raw.append(tail[pos + i * 5 : pos + (i + 1) * 5])
                pos += scnt * 5
            elif stype == 8:
                for i in range(scnt):
                    phx.break_models_raw.append(tail[pos + i * 9 : pos + (i + 1) * 9])
                pos += scnt * 9
            else:
                raise ValueError(f"Unknown PHX section type {stype}")

        if pos != len(tail):
            raise ValueError(f"PHX trailing unparsed bytes: {len(tail) - pos}")

        def _get_float(idx: int, default: float) -> float:
            return phx.floats[idx] if idx < len(phx.floats) else default

        def _get_str(raw_idx: int) -> str:
            if raw_idx == 0xFF:
                return ""
            idx = raw_idx & 0x1F
            return phx.strings[idx] if idx < len(phx.strings) else ""

        for vol_u16, mass_h, sidx, name_b, sp_id, parent_b, in_i, dp_i, rdp_i, drg_i in raw_solids:
            phx.solids.append(
                PhxSolid(
                    index=sidx,
                    name=_get_str(name_b) or f"solid_{sidx}",
                    parent=_get_str(parent_b),
                    mass=half_to_float(mass_h),
                    volume=float(vol_u16),
                    surfaceprop=XBOX_SURFACEPROPS.get(sp_id, "default"),
                    inertia=_get_float(in_i, 1.0),
                    damping=_get_float(dp_i, 0.0),
                    rotdamping=_get_float(rdp_i, 0.0),
                    drag=_get_float(drg_i, 0.0),
                )
            )

        for p, c, x0, x1, xf, y0, y1, yf, z0, z1, zf in raw_constraints:
            phx.constraints.append(
                PhxConstraint(
                    parent=p,
                    child=c,
                    xmin=x0,
                    xmax=x1,
                    xfriction=_get_float(xf, 0.0),
                    ymin=y0,
                    ymax=y1,
                    yfriction=_get_float(yf, 0.0),
                    zmin=z0,
                    zmax=z1,
                    zfriction=_get_float(zf, 0.0),
                )
            )

        return phx


def phx_to_phy(data: bytes, new_checksum: int | None = None) -> bytes:
    """Convert an Original Xbox .phx file to a PC Source .phy file."""
    phx = PhxFile.from_bytes(data)
    chk = (new_checksum & 0xFFFFFFFF) if new_checksum is not None else phx.checksum
    out = bytearray(struct.pack("<iiiI", phx.header_size, phx.id, phx.solid_count, chk))
    for blk in phx.vphy_solids_raw:
        out.extend(struct.pack("<i", len(blk)))
        out.extend(blk)

    lines: List[str] = []
    total_mass = 0.0
    for s in phx.solids:
        total_mass += s.mass
        lines.append("solid {")
        lines.append(f'"index" "{s.index}"')
        lines.append(f'"name" "{s.name}"')
        if s.parent:
            lines.append(f'"parent" "{s.parent}"')
        lines.append(f'"mass" "{s.mass:.6f}"')
        lines.append(f'"surfaceprop" "{s.surfaceprop}"')
        lines.append(f'"damping" "{s.damping:.6f}"')
        lines.append(f'"rotdamping" "{s.rotdamping:.6f}"')
        if s.drag != 0.0:
            lines.append(f'"drag" "{s.drag:.6f}"')
        lines.append(f'"inertia" "{s.inertia:.6f}"')
        lines.append(f'"volume" "{s.volume:.6f}"')
        lines.append("}")

    for c in phx.constraints:
        lines.append("ragdollconstraint {")
        lines.append(f'"parent" "{c.parent}"')
        lines.append(f'"child" "{c.child}"')
        lines.append(f'"xmin" "{float(c.xmin):.6f}"')
        lines.append(f'"xmax" "{float(c.xmax):.6f}"')
        lines.append(f'"xfriction" "{c.xfriction:.6f}"')
        lines.append(f'"ymin" "{float(c.ymin):.6f}"')
        lines.append(f'"ymax" "{float(c.ymax):.6f}"')
        lines.append(f'"yfriction" "{c.yfriction:.6f}"')
        lines.append(f'"zmin" "{float(c.zmin):.6f}"')
        lines.append(f'"zmax" "{float(c.zmax):.6f}"')
        lines.append(f'"zfriction" "{c.zfriction:.6f}"')
        lines.append("}")

    if phx.collision_rules:
        lines.append("collisionrules {")
        for cr in phx.collision_rules:
            if cr.a == 0x80:
                lines.append(f'"selfcollisions" "{cr.b}"')
            else:
                lines.append(f'"collisionpair" "{cr.a},{cr.b}"')
        lines.append("}")

    lines.append("editparams {")
    lines.append('"rootname" ""')
    lines.append(f'"totalmass" "{total_mass:.6f}"')
    lines.append('"concave" "1"')
    lines.append("}")

    out.extend(("\n".join(lines) + "\n\x00").encode("latin-1", errors="replace"))
    return bytes(out)


def _parse_kv_blocks(text: str) -> List[Tuple[str, Dict[str, str]]]:
    blocks: List[Tuple[str, Dict[str, str]]] = []
    for m in re.finditer(r"(\w+)\s*\{([^}]*)\}", text, flags=re.DOTALL):
        bname = m.group(1).lower()
        kv: Dict[str, str] = {}
        for km in re.finditer(r'"([^"]+)"\s+"([^"]*)"', m.group(2)):
            kv[km.group(1).lower()] = km.group(2)
        blocks.append((bname, kv))
    return blocks


def phy_to_phx(data: bytes, new_checksum: int | None = None) -> bytes:
    """Convert a PC Source .phy file to an Original Xbox .phx file."""
    if len(data) < 16:
        raise ValueError("Invalid PC PHY file")
    hsize, hid, nsolids, chk = struct.unpack_from("<iiiI", data, 0)
    if new_checksum is not None:
        chk = new_checksum & 0xFFFFFFFF

    off = hsize
    vphy_blocks: List[bytes] = []
    for _ in range(nsolids):
        sz = struct.unpack_from("<i", data, off)[0]
        vphy_blocks.append(data[off + 4 : off + 4 + sz])
        off += 4 + sz
    text = data[off:].rstrip(b"\x00").decode("latin-1", errors="replace")

    floats: List[float] = []
    strings: List[str] = []

    def add_float(v: float, default: float) -> int:
        if abs(v - default) < 1e-6:
            return 0xFF
        for i, existing in enumerate(floats):
            if abs(existing - v) < 1e-6:
                return i
        if len(floats) >= 254:
            return 0xFF
        floats.append(v)
        return len(floats) - 1

    def add_str(s: str) -> int:
        if not s:
            return 0xFF
        sl = s.lower()
        for i, existing in enumerate(strings):
            if existing == sl:
                return 0xE0 | i
        if len(strings) >= 31:
            return 0xFF
        strings.append(sl)
        return 0xE0 | (len(strings) - 1)

    solids_packed = bytearray()
    constraints_packed = bytearray()
    rules_packed = bytearray()
    num_solids_kv = 0
    num_constraints_kv = 0
    num_rules_kv = 0

    for bname, kv in _parse_kv_blocks(text):
        if bname == "solid":
            sidx = int(kv.get("index", str(num_solids_kv)))
            name_b = add_str(kv.get("name", ""))
            parent_b = add_str(kv.get("parent", ""))
            mass_h = float_to_half(float(kv.get("mass", "1.0")))
            vol_u16 = min(0xFFFF, max(0, int(round(float(kv.get("volume", "0.0"))))))
            sp_id = _SURFACEPROP_TO_ID.get(kv.get("surfaceprop", "default").lower(), 0x00)
            in_i = add_float(float(kv.get("inertia", "1.0")), 1.0)
            dp_i = add_float(float(kv.get("damping", "0.0")), 0.0)
            rdp_i = add_float(float(kv.get("rotdamping", "0.0")), 0.0)
            drg_i = add_float(float(kv.get("drag", "0.0")), 0.0)
            solids_packed.extend(
                struct.pack("<HH8B", vol_u16, mass_h, sidx & 0xFF, name_b, sp_id, parent_b, in_i, dp_i, rdp_i, drg_i)
            )
            num_solids_kv += 1
        elif bname == "ragdollconstraint":
            def _clamp_i8(val: float) -> int:
                return max(-128, min(127, int(round(val))))

            p = int(kv.get("parent", "0")) & 0xFF
            c = int(kv.get("child", "0")) & 0xFF
            x0, x1 = _clamp_i8(float(kv.get("xmin", "0"))), _clamp_i8(float(kv.get("xmax", "0")))
            y0, y1 = _clamp_i8(float(kv.get("ymin", "0"))), _clamp_i8(float(kv.get("ymax", "0")))
            z0, z1 = _clamp_i8(float(kv.get("zmin", "0"))), _clamp_i8(float(kv.get("zmax", "0")))
            xf = add_float(float(kv.get("xfriction", "0")), 0.0)
            yf = add_float(float(kv.get("yfriction", "0")), 0.0)
            zf = add_float(float(kv.get("zfriction", "0")), 0.0)
            constraints_packed.extend(struct.pack("<BBbbBbbBbbB", p, c, x0, x1, xf, y0, y1, yf, z0, z1, zf))
            num_constraints_kv += 1
        elif bname == "collisionrules":
            if "selfcollisions" in kv:
                rules_packed.extend(struct.pack("<BB", 0x80, int(kv["selfcollisions"]) & 0xFF))
                num_rules_kv += 1

    sections: List[bytes] = []
    if floats:
        sections.append(struct.pack("<BB", 0, len(floats)) + struct.pack(f"<{len(floats)}f", *floats))
    if strings:
        sblob = b"".join(s.encode("latin-1", errors="replace") + b"\x00" for s in strings)
        sections.append(struct.pack("<BBH", 2, len(strings), len(sblob)) + sblob)
    if num_solids_kv:
        sections.append(struct.pack("<BB", 4, num_solids_kv) + bytes(solids_packed))
    if num_constraints_kv:
        sections.append(struct.pack("<BB", 5, num_constraints_kv) + bytes(constraints_packed))
    if num_rules_kv:
        sections.append(struct.pack("<BB", 6, num_rules_kv) + bytes(rules_packed))

    out = bytearray(struct.pack("<iiiI", hsize, hid, nsolids, chk))
    for blk in vphy_blocks:
        out.extend(struct.pack("<i", len(blk)))
        out.extend(blk)
    out.extend(struct.pack("<H", len(sections)))
    for sec in sections:
        out.extend(sec)
    return bytes(out)
