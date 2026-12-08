"""Parser for Half-Life 2 (Original Xbox) Optimized Mesh format (.xbox.vtx v7)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from .binary_utils import unpack_8_24

VTX_VERSION = 7


@dataclass
class VtxStrip:
    num_indices: int
    index_offset: int
    num_verts: int
    vert_offset: int
    num_bones: int
    flags: int
    num_bone_state_changes: int


@dataclass
class VtxStripGroup:
    num_verts: int
    num_indices: int
    flags: int
    strips: List[VtxStrip] = field(default_factory=list)


@dataclass
class VtxMesh:
    flags: int
    strip_groups: List[VtxStripGroup] = field(default_factory=list)


@dataclass
class VtxModelLOD:
    switch_point: float
    meshes: List[VtxMesh] = field(default_factory=list)


@dataclass
class VtxModel:
    lods: List[VtxModelLOD] = field(default_factory=list)


@dataclass
class VtxBodyPart:
    models: List[VtxModel] = field(default_factory=list)


@dataclass
class XboxVtxFile:
    version: int
    vert_cache_size: int
    max_bones_per_strip: int
    max_bones_per_tri: int
    max_bones_per_vert: int
    checksum: int
    num_lods: int
    length: int
    bodyparts: List[VtxBodyPart] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "XboxVtxFile":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "XboxVtxFile":
        if len(data) < 0x20:
            raise ValueError(f"VTX too small ({len(data)} bytes)")
        version, vert_cache, max_bs, max_bt, max_bv, checksum = struct.unpack_from("<iiHHiI", data, 0)
        if version != VTX_VERSION:
            raise ValueError(f"Unsupported VTX version {version}, expected {VTX_VERSION}")

        num_lods, _mat_repl_off = unpack_8_24(struct.unpack_from("<I", data, 0x14)[0])
        num_bp, bp_off = unpack_8_24(struct.unpack_from("<I", data, 0x18)[0])
        length = struct.unpack_from("<i", data, 0x1C)[0]
        if length != len(data):
            raise ValueError(f"VTX length mismatch: header={length}, file={len(data)}")

        vtx = cls(
            version=version,
            vert_cache_size=vert_cache,
            max_bones_per_strip=max_bs,
            max_bones_per_tri=max_bt,
            max_bones_per_vert=max_bv,
            checksum=checksum,
            num_lods=num_lods,
            length=length,
        )

        # BodyPartHeader_t: 4 bytes (numModels:8, modelOffset:24)
        for b in range(max(0, num_bp)):
            boff = bp_off + b * 4
            num_models, model_rel = unpack_8_24(struct.unpack_from("<I", data, boff)[0])
            bp = VtxBodyPart()
            for m in range(max(0, num_models)):
                moff = boff + model_rel + m * 4
                m_num_lods, lod_rel = unpack_8_24(struct.unpack_from("<I", data, moff)[0])
                model = VtxModel()
                # ModelLODHeader_t: 8 bytes (numMeshes:8, meshOffset:24, float switchPoint)
                for l in range(max(0, m_num_lods)):
                    loff = moff + lod_rel + l * 8
                    mword, switch_pt = struct.unpack_from("<If", data, loff)
                    num_meshes, mesh_rel = unpack_8_24(mword)
                    lod = VtxModelLOD(switch_point=switch_pt)
                    # MeshHeader_t: 9 bytes (<h h i B)
                    for k in range(max(0, num_meshes)):
                        koff = loff + mesh_rel + k * 9
                        num_sg, _mesh_pad, sg_rel, mflags = struct.unpack_from("<hhiB", data, koff)
                        mesh = VtxMesh(flags=mflags)
                        # StripGroupHeader_t: 19 bytes (<hi hi hi B)
                        for g in range(max(0, num_sg)):
                            goff = koff + sg_rel + g * 19
                            nv, _voff, ni, _ioff, ns, soff, gflags = struct.unpack_from(
                                "<HiHiHiB", data, goff
                            )
                            sg = VtxStripGroup(num_verts=nv, num_indices=ni, flags=gflags)
                            # StripHeader_t: 18 bytes (<hi hi B B I[8:24])
                            for s in range(max(0, ns)):
                                st_off = goff + soff + s * 18
                                s_ni, s_ioff, s_nv, s_voff, s_nb, s_fl, bsc_word = struct.unpack_from(
                                    "<HiHiBBI", data, st_off
                                )
                                num_bsc, _bsc_rel = unpack_8_24(bsc_word)
                                sg.strips.append(
                                    VtxStrip(
                                        num_indices=s_ni,
                                        index_offset=s_ioff,
                                        num_verts=s_nv,
                                        vert_offset=s_voff,
                                        num_bones=s_nb,
                                        flags=s_fl,
                                        num_bone_state_changes=num_bsc,
                                    )
                                )
                            mesh.strip_groups.append(sg)
                        lod.meshes.append(mesh)
                    model.lods.append(lod)
                bp.models.append(model)
            vtx.bodyparts.append(bp)

        return vtx
