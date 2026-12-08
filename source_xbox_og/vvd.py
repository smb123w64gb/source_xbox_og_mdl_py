"""Parser for Half-Life 2 (Original Xbox) Vertex Data format (IDSV v4)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

VVD_MAGIC = b"IDSV"
VVD_VERSION = 4
MAX_NUM_LODS = 8
VERTEX_STRIDE = 48  # sizeof(mstudiovertex_t)


@dataclass
class VertexFileFixup:
    lod: int
    source_vertex_id: int
    num_vertexes: int


@dataclass
class VvdFile:
    version: int
    checksum: int
    num_lods: int
    num_lod_vertexes: Tuple[int, ...]
    num_fixups: int
    fixup_table_start: int
    vertex_data_start: int
    tangent_data_start: int
    fixups: List[VertexFileFixup] = field(default_factory=list)
    total_vertex_slots: int = 0
    has_tangents: bool = False

    @classmethod
    def from_file(cls, path: str | Path) -> "VvdFile":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "VvdFile":
        if len(data) < 0x40:
            raise ValueError(f"VVD too small ({len(data)} bytes)")
        if data[0:4] != VVD_MAGIC:
            raise ValueError(f"Invalid VVD magic {data[0:4]!r}")
        version, checksum, num_lods = struct.unpack_from("<iIi", data, 4)
        if version != VVD_VERSION:
            raise ValueError(f"Unsupported VVD version {version}, expected {VVD_VERSION}")
        num_lod_verts = struct.unpack_from("<8i", data, 0x10)
        num_fixups, fixup_start, vert_start, tang_start = struct.unpack_from("<4i", data, 0x30)

        if vert_start > len(data) or tang_start > len(data):
            raise ValueError(
                f"VVD offsets out of bounds: vert=0x{vert_start:X}, tang=0x{tang_start:X}, len=0x{len(data):X}"
            )

        fixups: List[VertexFileFixup] = []
        if num_fixups > 0:
            for i in range(num_fixups):
                lod, src_id, count = struct.unpack_from("<3i", data, fixup_start + i * 12)
                fixups.append(VertexFileFixup(lod=lod, source_vertex_id=src_id, num_vertexes=count))

        vert_bytes = (tang_start - vert_start) if tang_start >= vert_start else (len(data) - vert_start)
        total_slots = vert_bytes // VERTEX_STRIDE
        has_tangents = (len(data) - tang_start) >= total_slots * 16 and total_slots > 0

        return cls(
            version=version,
            checksum=checksum,
            num_lods=num_lods,
            num_lod_vertexes=num_lod_verts,
            num_fixups=num_fixups,
            fixup_table_start=fixup_start,
            vertex_data_start=vert_start,
            tangent_data_start=tang_start,
            fixups=fixups,
            total_vertex_slots=total_slots,
            has_tangents=has_tangents,
        )
