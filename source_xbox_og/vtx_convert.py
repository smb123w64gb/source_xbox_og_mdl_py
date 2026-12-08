"""Bidirectional converter between Original Xbox .xbox.vtx (v7) and PC .dx80/.dx90.vtx (v7)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .binary_utils import pack_8_24, read_cstring, unpack_8_24
from .vtx_xbox import VTX_VERSION


@dataclass
class _MatReplacement:
    material_id: int
    name: str


@dataclass
class _StripData:
    num_indices: int
    index_offset: int
    num_verts: int
    vert_offset: int
    num_bones: int
    flags: int
    bone_state_changes: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class _StripGroupData:
    num_verts: int
    num_indices: int
    flags: int
    verts_raw: bytes  # num_verts * 9 bytes (Vertex_t is identical on PC & Xbox)
    indices_raw: bytes  # num_indices * 2 bytes
    strips: List[_StripData] = field(default_factory=list)


@dataclass
class _MeshData:
    flags: int
    strip_groups: List[_StripGroupData] = field(default_factory=list)


@dataclass
class _LODData:
    switch_point: float
    meshes: List[_MeshData] = field(default_factory=list)


@dataclass
class _ModelData:
    lods: List[_LODData] = field(default_factory=list)


@dataclass
class _BodyPartData:
    models: List[_ModelData] = field(default_factory=list)


@dataclass
class _VtxIR:
    version: int
    vert_cache_size: int
    max_bones_per_strip: int
    max_bones_per_tri: int
    max_bones_per_vert: int
    checksum: int
    num_lods: int
    mat_replacements: List[List[_MatReplacement]] = field(default_factory=list)
    bodyparts: List[_BodyPartData] = field(default_factory=list)


def _parse_vtx(data: bytes, is_xbox: bool) -> _VtxIR:
    version, vert_cache, max_bs, max_bt, max_bv, checksum = struct.unpack_from("<iiHHiI", data, 0)
    if version != VTX_VERSION:
        raise ValueError(f"Unsupported VTX version {version}")

    if is_xbox:
        num_lods, mr_off = unpack_8_24(struct.unpack_from("<I", data, 0x14)[0])
        num_bp, bp_off = unpack_8_24(struct.unpack_from("<I", data, 0x18)[0])
    else:
        num_lods, mr_off, num_bp, bp_off = struct.unpack_from("<4i", data, 0x14)

    ir = _VtxIR(
        version=version,
        vert_cache_size=vert_cache,
        max_bones_per_strip=max_bs,
        max_bones_per_tri=max_bt,
        max_bones_per_vert=max_bv,
        checksum=checksum,
        num_lods=num_lods,
    )

    # Material replacement lists
    for l in range(max(0, num_lods)):
        if is_xbox:
            loff = mr_off + l * 4
            num_r, r_rel = unpack_8_24(struct.unpack_from("<I", data, loff)[0])
        else:
            loff = mr_off + l * 8
            num_r, r_rel = struct.unpack_from("<2i", data, loff)
        rlist: List[_MatReplacement] = []
        for r in range(max(0, num_r)):
            roff = loff + r_rel + r * 6
            mat_id, name_rel = struct.unpack_from("<hi", data, roff)
            rlist.append(_MatReplacement(material_id=mat_id, name=read_cstring(data, roff + name_rel)))
        ir.mat_replacements.append(rlist)

    # BodyParts -> Models -> LODs -> Meshes -> StripGroups -> Strips
    for b in range(max(0, num_bp)):
        if is_xbox:
            boff = bp_off + b * 4
            num_models, model_rel = unpack_8_24(struct.unpack_from("<I", data, boff)[0])
        else:
            boff = bp_off + b * 8
            num_models, model_rel = struct.unpack_from("<2i", data, boff)
        bp = _BodyPartData()
        for m in range(max(0, num_models)):
            if is_xbox:
                moff = boff + model_rel + m * 4
                m_nlods, lod_rel = unpack_8_24(struct.unpack_from("<I", data, moff)[0])
            else:
                moff = boff + model_rel + m * 8
                m_nlods, lod_rel = struct.unpack_from("<2i", data, moff)
            model = _ModelData()
            for l in range(max(0, m_nlods)):
                if is_xbox:
                    loff = moff + lod_rel + l * 8
                    mword, sw = struct.unpack_from("<If", data, loff)
                    n_meshes, mesh_rel = unpack_8_24(mword)
                else:
                    loff = moff + lod_rel + l * 12
                    n_meshes, mesh_rel, sw = struct.unpack_from("<iif", data, loff)
                lod = _LODData(switch_point=sw)
                for k in range(max(0, n_meshes)):
                    koff = loff + mesh_rel + k * 9
                    if is_xbox:
                        n_sg, _pad, sg_rel, mflags = struct.unpack_from("<hhiB", data, koff)
                    else:
                        n_sg, sg_rel, mflags = struct.unpack_from("<iiB", data, koff)
                    mesh = _MeshData(flags=mflags)
                    for g in range(max(0, n_sg)):
                        if is_xbox:
                            goff = koff + sg_rel + g * 19
                            nv, voff, ni, ioff, ns, soff, gflags = struct.unpack_from("<HiHiHiB", data, goff)
                        else:
                            goff = koff + sg_rel + g * 25
                            nv, voff, ni, ioff, ns, soff, gflags = struct.unpack_from("<6iB", data, goff)
                        verts_raw = data[goff + voff : goff + voff + nv * 9]
                        indices_raw = data[goff + ioff : goff + ioff + ni * 2]
                        sg = _StripGroupData(
                            num_verts=nv,
                            num_indices=ni,
                            flags=gflags,
                            verts_raw=verts_raw,
                            indices_raw=indices_raw,
                        )
                        for s in range(max(0, ns)):
                            if is_xbox:
                                st_off = goff + soff + s * 18
                                s_ni, s_ioff, s_nv, s_voff, s_nb, s_fl, bsc_w = struct.unpack_from(
                                    "<HiHiBBI", data, st_off
                                )
                                nbsc, bsc_rel = unpack_8_24(bsc_w)
                                bsc_list = [
                                    struct.unpack_from("<hh", data, st_off + bsc_rel + j * 4)
                                    for j in range(max(0, nbsc))
                                ]
                            else:
                                st_off = goff + soff + s * 27
                                s_ni, s_ioff, s_nv, s_voff, s_nb, s_fl, nbsc, bsc_rel = struct.unpack_from(
                                    "<4ihB2i", data, st_off
                                )
                                bsc_list = [
                                    struct.unpack_from("<ii", data, st_off + bsc_rel + j * 8)
                                    for j in range(max(0, nbsc))
                                ]
                            sg.strips.append(
                                _StripData(
                                    num_indices=s_ni,
                                    index_offset=s_ioff,
                                    num_verts=s_nv,
                                    vert_offset=s_voff,
                                    num_bones=s_nb,
                                    flags=s_fl,
                                    bone_state_changes=bsc_list,
                                )
                            )
                        mesh.strip_groups.append(sg)
                    lod.meshes.append(mesh)
                model.lods.append(lod)
            bp.models.append(model)
        ir.bodyparts.append(bp)
    return ir


def _split_xbox_stripgroups(
    strip_groups: List[_StripGroupData], max_indices: int = 30000, max_bones: int = 47
) -> List[_StripGroupData]:
    """Split any StripGroup exceeding Xbox's signed int16 limit (32767 verts/indices)
    or NV2A's 47-bone hardware skinning limit into valid chunks."""
    out: List[_StripGroupData] = []
    for sg in strip_groups:
        needs_bone_split = any(
            len(st.bone_state_changes) > max_bones
            or any(hw >= max_bones for hw, _ in st.bone_state_changes)
            for st in sg.strips
        )
        if sg.num_verts <= 32767 and sg.num_indices <= 32766 and not needs_bone_split:
            out.append(sg)
            continue

        # Case 1: Only needs 47-bone splitting (fits in int16 verts/indices).
        # Keep ALL vertices in ONE StripGroup (so sum(sg.num_verts) never exceeds
        # mstudiomesh_t::numvertices and cannot overflow Xbox's per-mesh VB heap).
        # Greedy 47-color the bone-triangle adjacency graph so no two bones in the
        # same triangle ever share a hardware slot, rewrite each vertex ONCE, then
        # emit multiple StripHeader_t strips sharing sg.verts with <= 47 bones each!
        if sg.num_verts <= 32767 and sg.num_indices <= 32766 and needs_bone_split:
            all_indices = struct.unpack_from(f"<{sg.num_indices}H", sg.indices_raw, 0)
            # Build bone-triangle adjacency graph across all strips in this StripGroup
            adj: Dict[int, set[int]] = {}
            strip_infos = []
            for st in sg.strips:
                st_indices = all_indices[st.index_offset : st.index_offset + st.num_indices]
                hw_to_bone = {hw: bid for hw, bid in st.bone_state_changes}
                strip_infos.append((st, st_indices, hw_to_bone))
                for t in range(0, len(st_indices) - 2, 3):
                    tri_b: set[int] = set()
                    for vi in (st_indices[t], st_indices[t + 1], st_indices[t + 2]):
                        off = vi * 9
                        nb = min(sg.verts_raw[off + 3], 3)
                        for k in range(nb):
                            tri_b.add(hw_to_bone.get(sg.verts_raw[off + 6 + k], sg.verts_raw[off + 6 + k]))
                    for b in tri_b:
                        s = adj.setdefault(b, set())
                        s.update(tri_b)
                        s.discard(b)

            # Spread bones evenly across 0..max_bones-1 (pick least-used non-conflicting slot)
            # so almost all bones get unique hardware slots -> minimal number of strips!
            bone_color: Dict[int, int] = {}
            color_usage = [0] * max_bones
            color_ok = True
            for b in sorted(adj.keys(), key=lambda x: len(adj[x]), reverse=True):
                forbidden = {bone_color[nb] for nb in adj[b] if nb in bone_color}
                c = min((s for s in range(max_bones) if s not in forbidden), key=lambda s: color_usage[s], default=None)
                if c is None:
                    color_ok = False
                    break
                bone_color[b] = c
                color_usage[c] += 1

            if color_ok:
                new_verts = bytearray(sg.verts_raw)
                vert_done: set[int] = set()
                new_indices_all: List[int] = []
                new_strips: List[_StripData] = []

                for st, st_indices, hw_to_bone in strip_infos:
                    cur_idx: List[int] = []
                    cur_h2b: Dict[int, int] = {}

                    def _flush_strip() -> None:
                        nonlocal cur_idx, cur_h2b
                        if not cur_idx:
                            return
                        ioff = len(new_indices_all)
                        new_indices_all.extend(cur_idx)
                        bsc = [(hw, orig_b) for hw, orig_b in sorted(cur_h2b.items())]
                        new_strips.append(
                            _StripData(
                                num_indices=len(cur_idx),
                                index_offset=ioff,
                                num_verts=sg.num_verts,
                                vert_offset=0,
                                num_bones=st.num_bones,
                                flags=st.flags,
                                bone_state_changes=bsc,
                            )
                        )
                        cur_idx = []
                        cur_h2b = {}

                    for t in range(0, len(st_indices) - 2, 3):
                        i0, i1, i2 = st_indices[t], st_indices[t + 1], st_indices[t + 2]
                        tri_map: Dict[int, int] = {}
                        for vi in (i0, i1, i2):
                            off = vi * 9
                            nb = min(sg.verts_raw[off + 3], 3)
                            for k in range(nb):
                                ob = hw_to_bone.get(sg.verts_raw[off + 6 + k], sg.verts_raw[off + 6 + k])
                                hw = bone_color[ob]
                                tri_map[hw] = ob
                                if vi not in vert_done:
                                    new_verts[off + 6 + k] = hw & 0xFF
                            vert_done.add(vi)

                        # Flush strip if any hardware slot collides with a different bone
                        if cur_idx and any(hw in cur_h2b and cur_h2b[hw] != ob for hw, ob in tri_map.items()):
                            _flush_strip()
                        cur_h2b.update(tri_map)
                        cur_idx.extend((i0, i1, i2))
                    _flush_strip()

                out.append(
                    _StripGroupData(
                        num_verts=sg.num_verts,
                        num_indices=len(new_indices_all),
                        flags=sg.flags,
                        verts_raw=bytes(new_verts),
                        indices_raw=struct.pack(f"<{len(new_indices_all)}H", *new_indices_all),
                        strips=new_strips,
                    )
                )
                continue

        all_indices = struct.unpack_from(f"<{sg.num_indices}H", sg.indices_raw, 0)
        for st in sg.strips:
            st_indices = all_indices[st.index_offset : st.index_offset + st.num_indices]
            hw_to_bone = {hw: bid for hw, bid in st.bone_state_changes}

            # Partition triangles greedily into chunks with <= max_indices and <= max_bones distinct bones
            chunks: List[Tuple[List[int], Dict[int, int]]] = []  # (tri_indices, {orig_bone: new_hw})
            cur_idx: List[int] = []
            cur_bones: Dict[int, int] = {}

            def _vert_bones(vi: int) -> List[int]:
                off = vi * 9
                nb = sg.verts_raw[off + 3]
                return [hw_to_bone.get(sg.verts_raw[off + 6 + k], sg.verts_raw[off + 6 + k]) for k in range(min(nb, 3))]

            step_max = (max_indices // 3) * 3
            for t in range(0, len(st_indices) - 2, 3):
                i0, i1, i2 = st_indices[t], st_indices[t + 1], st_indices[t + 2]
                tri_b = set(_vert_bones(i0)) | set(_vert_bones(i1)) | set(_vert_bones(i2))
                new_b = [b for b in tri_b if b not in cur_bones]
                if cur_idx and (len(cur_idx) + 3 > step_max or len(cur_bones) + len(new_b) > max_bones):
                    chunks.append((cur_idx, cur_bones))
                    cur_idx = []
                    cur_bones = {}
                    new_b = list(tri_b)
                for b in new_b:
                    if b not in cur_bones:
                        cur_bones[b] = len(cur_bones)
                cur_idx.extend((i0, i1, i2))
            if cur_idx:
                chunks.append((cur_idx, cur_bones))

            for chunk_idx, bone_to_hw in chunks:
                remap: dict[int, int] = {}
                new_verts = bytearray()
                new_indices: List[int] = []
                for old_vi in chunk_idx:
                    new_vi = remap.get(old_vi)
                    if new_vi is None:
                        new_vi = len(remap)
                        remap[old_vi] = new_vi
                        vbytes = bytearray(sg.verts_raw[old_vi * 9 : (old_vi + 1) * 9])
                        if needs_bone_split:
                            nb = min(vbytes[3], 3)
                            for k in range(nb):
                                orig_b = hw_to_bone.get(vbytes[6 + k], vbytes[6 + k])
                                vbytes[6 + k] = bone_to_hw.get(orig_b, 0) & 0xFF
                        new_verts.extend(vbytes)
                    new_indices.append(new_vi)
                new_nv = len(remap)
                new_ni = len(new_indices)
                new_bsc = (
                    [(hw, orig_b) for orig_b, hw in sorted(bone_to_hw.items(), key=lambda kv: kv[1])]
                    if needs_bone_split
                    else list(st.bone_state_changes)
                )
                new_st = _StripData(
                    num_indices=new_ni,
                    index_offset=0,
                    num_verts=new_nv,
                    vert_offset=0,
                    num_bones=st.num_bones,
                    flags=st.flags,
                    bone_state_changes=new_bsc,
                )
                out.append(
                    _StripGroupData(
                        num_verts=new_nv,
                        num_indices=new_ni,
                        flags=sg.flags,
                        verts_raw=bytes(new_verts),
                        indices_raw=struct.pack(f"<{new_ni}H", *new_indices),
                        strips=[new_st],
                    )
                )
    return out


def _serialize_vtx(ir: _VtxIR, to_xbox: bool, new_checksum: int | None = None) -> bytes:
    buf = bytearray()
    checksum = (new_checksum & 0xFFFFFFFF) if new_checksum is not None else ir.checksum
    max_bs = min(ir.max_bones_per_strip, 47) if to_xbox else ir.max_bones_per_strip

    def alloc(n: int) -> int:
        pos = len(buf)
        buf.extend(b"\x00" * n)
        return pos

    hdr_size = 32 if to_xbox else 36
    alloc(hdr_size)

    # BodyParts
    bp_size = 4 if to_xbox else 8
    bp_off = alloc(len(ir.bodyparts) * bp_size)

    for b, bp in enumerate(ir.bodyparts):
        boff = bp_off + b * bp_size
        m_size = 4 if to_xbox else 8
        m_base = alloc(len(bp.models) * m_size)
        if to_xbox:
            struct.pack_into("<I", buf, boff, pack_8_24(len(bp.models), m_base - boff))
        else:
            struct.pack_into("<2i", buf, boff, len(bp.models), m_base - boff)

        for m, model in enumerate(bp.models):
            moff = m_base + m * m_size
            l_size = 8 if to_xbox else 12
            l_base = alloc(len(model.lods) * l_size)
            if to_xbox:
                struct.pack_into("<I", buf, moff, pack_8_24(len(model.lods), l_base - moff))
            else:
                struct.pack_into("<2i", buf, moff, len(model.lods), l_base - moff)

            for l, lod in enumerate(model.lods):
                loff = l_base + l * l_size
                k_base = alloc(len(lod.meshes) * 9)
                if to_xbox:
                    struct.pack_into("<If", buf, loff, pack_8_24(len(lod.meshes), k_base - loff), lod.switch_point)
                else:
                    struct.pack_into("<iif", buf, loff, len(lod.meshes), k_base - loff, lod.switch_point)

                for k, mesh in enumerate(lod.meshes):
                    koff = k_base + k * 9
                    sgs = _split_xbox_stripgroups(mesh.strip_groups) if to_xbox else mesh.strip_groups
                    sg_size = 19 if to_xbox else 25
                    sg_base = alloc(len(sgs) * sg_size)
                    if to_xbox:
                        struct.pack_into("<hhiB", buf, koff, len(sgs), 0, sg_base - koff, mesh.flags)
                    else:
                        struct.pack_into("<iiB", buf, koff, len(sgs), sg_base - koff, mesh.flags)

                    for g, sg in enumerate(sgs):
                        goff = sg_base + g * sg_size
                        # Xbox 2005 StudioRender expects at least 1 bone (hw=0 -> bone=0) on rigid meshes;
                        # Orange Box / Portal 1 $staticprop .dx80.vtx often emits numBones=0.
                        verts_out = sg.verts_raw
                        if to_xbox and any(st.num_bones == 0 for st in sg.strips):
                            vb = bytearray(sg.verts_raw)
                            for vi in range(sg.num_verts):
                                if vb[vi * 9 + 3] == 0:
                                    vb[vi * 9 + 3] = 1
                            verts_out = bytes(vb)
                        v_base = len(buf)
                        buf.extend(verts_out)
                        i_base = len(buf)
                        buf.extend(sg.indices_raw)
                        st_size = 18 if to_xbox else 27
                        st_base = alloc(len(sg.strips) * st_size)
                        if to_xbox:
                            struct.pack_into(
                                "<hihihiB",
                                buf,
                                goff,
                                sg.num_verts,
                                v_base - goff,
                                sg.num_indices,
                                i_base - goff,
                                len(sg.strips),
                                st_base - goff,
                                sg.flags,
                            )
                        else:
                            struct.pack_into(
                                "<6iB",
                                buf,
                                goff,
                                sg.num_verts,
                                v_base - goff,
                                sg.num_indices,
                                i_base - goff,
                                len(sg.strips),
                                st_base - goff,
                                sg.flags,
                            )

                        for s, st in enumerate(sg.strips):
                            st_off = st_base + s * st_size
                            s_nb = st.num_bones
                            s_bsc = st.bone_state_changes
                            if to_xbox and s_nb == 0:
                                s_nb = 1
                                if not s_bsc:
                                    s_bsc = [(0, 0)]
                            bsc_base = len(buf)
                            for hw_id, bone_id in s_bsc:
                                if to_xbox:
                                    buf.extend(struct.pack("<hh", hw_id, bone_id))
                                else:
                                    buf.extend(struct.pack("<ii", hw_id, bone_id))
                            if to_xbox:
                                struct.pack_into(
                                    "<hihiBBI",
                                    buf,
                                    st_off,
                                    st.num_indices,
                                    st.index_offset,
                                    st.num_verts,
                                    st.vert_offset,
                                    s_nb & 0xFF,
                                    st.flags & 0xFF,
                                    pack_8_24(len(s_bsc), bsc_base - st_off),
                                )
                            else:
                                struct.pack_into(
                                    "<4ihB2i",
                                    buf,
                                    st_off,
                                    st.num_indices,
                                    st.index_offset,
                                    st.num_verts,
                                    st.vert_offset,
                                    s_nb,
                                    st.flags & 0xFF,
                                    len(s_bsc),
                                    bsc_base - st_off,
                                )

    # Material replacement lists + string table
    mr_size = 4 if to_xbox else 8
    mr_off = alloc(len(ir.mat_replacements) * mr_size)
    mr_entries: List[Tuple[int, int, str]] = []
    for l, rlist in enumerate(ir.mat_replacements):
        loff = mr_off + l * mr_size
        r_base = alloc(len(rlist) * 6)
        if to_xbox:
            struct.pack_into("<I", buf, loff, pack_8_24(len(rlist), r_base - loff))
        else:
            struct.pack_into("<2i", buf, loff, len(rlist), r_base - loff)
        for r, mr in enumerate(rlist):
            mr_entries.append((r_base + r * 6, mr.material_id, mr.name))

    for roff, mat_id, name in mr_entries:
        str_off = len(buf)
        buf.extend(name.encode("latin-1") + b"\x00")
        struct.pack_into("<hi", buf, roff, mat_id, str_off - roff)

    # Write file header
    if to_xbox:
        struct.pack_into(
            "<iiHHiIIIi",
            buf,
            0,
            VTX_VERSION,
            ir.vert_cache_size,
            max_bs,
            ir.max_bones_per_tri,
            ir.max_bones_per_vert,
            checksum,
            pack_8_24(ir.num_lods, mr_off),
            pack_8_24(len(ir.bodyparts), bp_off),
            len(buf),
        )
    else:
        struct.pack_into(
            "<iiHHiI4i",
            buf,
            0,
            VTX_VERSION,
            ir.vert_cache_size,
            max_bs,
            ir.max_bones_per_tri,
            ir.max_bones_per_vert,
            checksum,
            ir.num_lods,
            mr_off,
            len(ir.bodyparts),
            bp_off,
        )
    return bytes(buf)


def xbox_vtx_to_pc(data: bytes, new_checksum: int | None = None) -> bytes:
    """Convert an Original Xbox .xbox.vtx (v7) to PC .dx80.vtx / .dx90.vtx (v7)."""
    return _serialize_vtx(_parse_vtx(data, is_xbox=True), to_xbox=False, new_checksum=new_checksum)


def pc_vtx_to_xbox(
    data: bytes,
    new_checksum: int | None = None,
    bone_remap: List[int] | None = None,
) -> bytes:
    """Convert a PC .dx80.vtx / .dx90.vtx (v7) to Original Xbox .xbox.vtx (v7)."""
    ir = _parse_vtx(data, is_xbox=False)
    if bone_remap is not None:
        n_old = len(bone_remap)
        for bp in ir.bodyparts:
            for mo in bp.models:
                for lod in mo.lods:
                    for mesh in lod.meshes:
                        for sg in mesh.strip_groups:
                            for st in sg.strips:
                                st.bone_state_changes = [
                                    (hw, bone_remap[bid] if 0 <= bid < n_old else bid)
                                    for hw, bid in st.bone_state_changes
                                ]
    return _serialize_vtx(ir, to_xbox=True, new_checksum=new_checksum)


def convert_vtx_file(src: str | Path, dst: str | Path, to_xbox: bool, new_checksum: int | None = None) -> None:
    raw = Path(src).read_bytes()
    out = pc_vtx_to_xbox(raw, new_checksum) if to_xbox else xbox_vtx_to_pc(raw, new_checksum)
    Path(dst).write_bytes(out)
