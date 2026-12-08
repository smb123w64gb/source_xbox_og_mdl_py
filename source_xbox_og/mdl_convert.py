"""Bidirectional converter between Original Xbox MDL v47 and PC Source 2004/2006 MDL v44.

Converts the full Studio Model hierarchy (header, bones, attachments, hitbox sets,
bodyparts/models/meshes/eyeballs/flexes/vertanims, textures/cdtextures/skins,
flexdescs/flexcontrollers/flexrules/flexops, IK chains/links/locks, mouths,
pose parameters, include models, and local anim/seq descriptors) between
Xbox IDST v47 and PC IDST v44.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from .anim_data import extract_inline_anim
from .binary_utils import (
    float_to_half,
    half_to_float,
    pack_8_24,
    pack_vector48,
    read_cstring,
    read_rel_cstring,
    read_vector48,
    unpack_8_24,
)

MDL_MAGIC = b"IDST"
MDL_PC_VERSION = 44
MDL_PC_SUPPORTED_VERSIONS = (44, 45, 46, 48, 49)
MDL_XBOX_VERSION = 47

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


@dataclass
class _BoneIR:
    name: str
    parent: int
    bonecontroller: Tuple[int, ...]
    pos: Vec3
    quat: Quat
    rot: Vec3
    posscale: Vec3
    rotscale: Vec3
    pose_to_bone: Tuple[float, ...]
    q_alignment: Quat
    flags: int
    proctype: int
    surfaceprop: str
    contents: int
    physicsbone: int = -1


@dataclass
class _AttachmentIR:
    name: str
    flags: int
    localbone: int
    local_matrix: Tuple[float, ...]


@dataclass
class _HitboxIR:
    bone: int
    group: int
    bbmin: Vec3
    bbmax: Vec3
    name: str


@dataclass
class _HitboxSetIR:
    name: str
    hitboxes: List[_HitboxIR] = field(default_factory=list)


@dataclass
class _FlexIR:
    flexdesc: int
    targets: Tuple[float, float, float, float]
    numverts: int
    flexpair: int
    vertanims_raw: bytes  # numverts * 16 bytes (mstudiovertanim_t identical on PC & Xbox)


@dataclass
class _MeshIR:
    material: int
    numvertices: int
    vertexoffset: int
    materialtype: int
    materialparam: int
    meshid: int
    center: Vec3
    num_lod_vertexes: Tuple[int, ...]
    flexes: List[_FlexIR] = field(default_factory=list)


@dataclass
class _EyeballIR:
    name: str
    bone: int
    org: Vec3
    zoffset: float
    radius: float
    up: Vec3
    forward: Vec3
    texture: int
    iris_material: int
    iris_scale: float
    glint_material: int
    upperflexdesc: Tuple[int, int, int]
    lowerflexdesc: Tuple[int, int, int]
    uppertarget: Tuple[float, float, float]
    lowertarget: Tuple[float, float, float]
    upperlidflexdesc: int
    lowerlidflexdesc: int


@dataclass
class _ModelIR:
    name: str
    type: int
    boundingradius: float
    numvertices: int
    vertexindex: int
    tangentsindex: int
    meshes: List[_MeshIR] = field(default_factory=list)
    eyeballs: List[_EyeballIR] = field(default_factory=list)


@dataclass
class _BodyPartIR:
    name: str
    base: int
    models: List[_ModelIR] = field(default_factory=list)


@dataclass
class _TextureIR:
    name: str
    flags: int


@dataclass
class _FlexControllerIR:
    type_name: str
    name: str
    link: int
    min_val: float
    max_val: float


@dataclass
class _FlexRuleIR:
    flex: int
    ops: List[Tuple[int, int]] = field(default_factory=list)  # (op, d.index/value raw int32)


@dataclass
class _IKChainIR:
    name: str
    linktype: int
    links: List[Tuple[int, Vec3]] = field(default_factory=list)  # (bone, kneeDir)


@dataclass
class _IKLockIR:
    chain: int
    pos_weight: float
    local_q_weight: float


@dataclass
class _MouthIR:
    bone: int
    flexdesc: int
    forward: Vec3


@dataclass
class _PoseParamIR:
    name: str
    flags: int
    start: float
    end: float
    loop: float


@dataclass
class _AnimDescIR:
    name: str
    fps: float
    flags: int
    numframes: int
    animblock: int = 0
    animindex: int = 0
    anim_raw: bytes = b""


@dataclass
class _SeqDescIR:
    label: str
    activity_name: str
    flags: int
    bbmin: Vec3
    bbmax: Vec3
    fadeintime: float
    fadeouttime: float
    activity: int
    actweight: int
    groupsize: Tuple[int, int] = (1, 1)
    anim_indices: List[int] = field(default_factory=list)


@dataclass
class _ModelGroupIR:
    label: str
    name: str


@dataclass
class _MdlIR:
    checksum: int
    name: str
    eyeposition: Vec3
    illumposition: Vec3
    hull_min: Vec3
    hull_max: Vec3
    view_bbmin: Vec3
    view_bbmax: Vec3
    flags: int
    surfaceprop: str
    keyvalues: str
    mass: float
    contents: int
    const_dir_dot: int
    root_lod: int
    num_allowed_root_lods: int

    bones: List[_BoneIR] = field(default_factory=list)
    attachments: List[_AttachmentIR] = field(default_factory=list)
    hitboxsets: List[_HitboxSetIR] = field(default_factory=list)
    textures: List[_TextureIR] = field(default_factory=list)
    cdtextures: List[str] = field(default_factory=list)
    skin_families: List[Tuple[int, ...]] = field(default_factory=list)
    bodyparts: List[_BodyPartIR] = field(default_factory=list)
    flexdescs: List[str] = field(default_factory=list)
    flexcontrollers: List[_FlexControllerIR] = field(default_factory=list)
    flexrules: List[_FlexRuleIR] = field(default_factory=list)
    ikchains: List[_IKChainIR] = field(default_factory=list)
    iklocks: List[_IKLockIR] = field(default_factory=list)
    mouths: List[_MouthIR] = field(default_factory=list)
    poseparams: List[_PoseParamIR] = field(default_factory=list)
    anims: List[_AnimDescIR] = field(default_factory=list)
    seqs: List[_SeqDescIR] = field(default_factory=list)
    includemodels: List[_ModelGroupIR] = field(default_factory=list)
    animblock_name: str = ""
    animblocks: List[Tuple[int, int]] = field(default_factory=list)


class _StringTable:
    def __init__(self) -> None:
        self._buf = bytearray(b"\x00")  # offset 0 is empty string
        self._offsets: Dict[str, int] = {"": 0}

    def add(self, s: str) -> int:
        if s in self._offsets:
            return self._offsets[s]
        off = len(self._buf)
        self._buf.extend(s.encode("latin-1", errors="replace") + b"\x00")
        self._offsets[s] = off
        return off

    def to_bytes(self) -> bytes:
        return bytes(self._buf)


def _align4(buf: bytearray) -> int:
    rem = len(buf) & 3
    if rem:
        buf.extend(b"\x00" * (4 - rem))
    return len(buf)


def _parse_mdl_xbox(data: bytes) -> _MdlIR:
    if len(data) < 0xD0 or data[0:4] != MDL_MAGIC:
        raise ValueError("Invalid Xbox MDL")
    version, checksum, sznameidx, _length = struct.unpack_from("<iIii", data, 4)
    if version != MDL_XBOX_VERSION:
        raise ValueError(f"Expected Xbox MDL v47, got v{version}")

    numbones, boneindex = unpack_8_24(struct.unpack_from("<I", data, 0x3C)[0])
    numhitboxsets, hitboxsetindex = unpack_8_24(struct.unpack_from("<I", data, 0x44)[0])
    numlocalanim, numlocalseq = struct.unpack_from("<hh", data, 0x48)
    localanimindex, localseqindex = struct.unpack_from("<ii", data, 0x4C)
    numtextures, textureindex = unpack_8_24(struct.unpack_from("<I", data, 0x5C)[0])
    numcdtextures, cdtextureindex = unpack_8_24(struct.unpack_from("<I", data, 0x60)[0])
    numskinref, numskinfamilies = struct.unpack_from("<hh", data, 0x64)
    skinindex = struct.unpack_from("<i", data, 0x68)[0]
    numbodyparts, bodypartindex = unpack_8_24(struct.unpack_from("<I", data, 0x6C)[0])
    numattachments, attachmentindex = unpack_8_24(struct.unpack_from("<I", data, 0x70)[0])
    numflexdesc, flexdescindex = unpack_8_24(struct.unpack_from("<I", data, 0x7C)[0])
    numflexctrl, flexctrlindex = unpack_8_24(struct.unpack_from("<I", data, 0x80)[0])
    numflexrules, flexruleindex = unpack_8_24(struct.unpack_from("<I", data, 0x84)[0])
    numikchains, ikchainindex = unpack_8_24(struct.unpack_from("<I", data, 0x88)[0])
    nummouths, mouthindex = unpack_8_24(struct.unpack_from("<I", data, 0x8C)[0])
    numposeparams, poseparamindex = unpack_8_24(struct.unpack_from("<I", data, 0x90)[0])
    surfacepropindex, keyvalueindex, keyvaluesize = struct.unpack_from("<iii", data, 0x94)
    numiklocks, iklockindex = unpack_8_24(struct.unpack_from("<I", data, 0xA0)[0])
    mass, contents = struct.unpack_from("<fI", data, 0xA4)
    numincludemodels, includemodelindex = unpack_8_24(struct.unpack_from("<I", data, 0xAC)[0])
    szanimblocknameidx = struct.unpack_from("<i", data, 0xB4)[0]
    numanimblocks, animblockindex = unpack_8_24(struct.unpack_from("<I", data, 0xB8)[0], signed_count=False)
    const_dir, root_lod, num_allowed, _ = struct.unpack_from("<4B", data, 0xCC)

    ir = _MdlIR(
        checksum=checksum,
        name=read_cstring(data, sznameidx),
        eyeposition=read_vector48(data, 0x14),
        illumposition=read_vector48(data, 0x1A),
        hull_min=read_vector48(data, 0x20),
        hull_max=read_vector48(data, 0x26),
        view_bbmin=read_vector48(data, 0x2C),
        view_bbmax=read_vector48(data, 0x32),
        flags=struct.unpack_from("<I", data, 0x38)[0],
        surfaceprop=read_cstring(data, surfacepropindex),
        keyvalues=(
            data[keyvalueindex : keyvalueindex + keyvaluesize].rstrip(b"\x00").decode("latin-1", errors="replace")
            if keyvaluesize > 0 and 0 < keyvalueindex < len(data)
            else ""
        ),
        mass=mass,
        contents=contents,
        const_dir_dot=const_dir,
        root_lod=root_lod,
        num_allowed_root_lods=num_allowed,
    )

    for i in range(max(0, numbones)):
        off = boneindex + i * 0xA0
        szname = struct.unpack_from("<i", data, off)[0]
        parent = struct.unpack_from("<h", data, off + 4)[0]
        bctrls = struct.unpack_from("<6b", data, off + 6)
        pos = struct.unpack_from("<3f", data, off + 0x0C)
        quat = struct.unpack_from("<4f", data, off + 0x18)
        rot = struct.unpack_from("<3f", data, off + 0x28)
        posscale = struct.unpack_from("<3f", data, off + 0x34)
        rotscale = struct.unpack_from("<3f", data, off + 0x40)
        pose_to_bone = struct.unpack_from("<12f", data, off + 0x4C)
        q_align = struct.unpack_from("<4f", data, off + 0x7C)
        bflags, proctype, _procidx, surfidx, bcontents = struct.unpack_from("<IiiiI", data, off + 0x8C)
        ir.bones.append(
            _BoneIR(
                name=read_rel_cstring(data, off, szname),
                parent=parent,
                bonecontroller=bctrls,
                pos=pos,
                quat=quat,
                rot=rot,
                posscale=posscale,
                rotscale=rotscale,
                pose_to_bone=pose_to_bone,
                q_alignment=q_align,
                flags=bflags,
                proctype=proctype,
                surfaceprop=read_rel_cstring(data, off, surfidx),
                contents=bcontents,
            )
        )

    for i in range(max(0, numattachments)):
        off = attachmentindex + i * 0x3C
        szname, aflags, lbone = struct.unpack_from("<iIi", data, off)
        mat = struct.unpack_from("<12f", data, off + 0x0C)
        ir.attachments.append(_AttachmentIR(read_rel_cstring(data, off, szname), aflags, lbone, mat))

    for i in range(max(0, numhitboxsets)):
        off = hitboxsetindex + i * 0x0C
        szname, numhb, hbidx = struct.unpack_from("<iii", data, off)
        hs = _HitboxSetIR(read_rel_cstring(data, off, szname))
        for j in range(max(0, numhb)):
            hoff = off + hbidx + j * 0x20
            bone, group = struct.unpack_from("<hh", data, hoff)
            bbmin = struct.unpack_from("<3f", data, hoff + 4)
            bbmax = struct.unpack_from("<3f", data, hoff + 16)
            hname = struct.unpack_from("<i", data, hoff + 28)[0]
            hs.hitboxes.append(_HitboxIR(bone, group, bbmin, bbmax, read_rel_cstring(data, hoff, hname)))
        ir.hitboxsets.append(hs)

    for i in range(max(0, numtextures)):
        off = textureindex + i * 0x10
        szname, tflags = struct.unpack_from("<iI", data, off)
        ir.textures.append(_TextureIR(read_rel_cstring(data, off, szname), tflags))

    for i in range(max(0, numcdtextures)):
        ir.cdtextures.append(read_cstring(data, struct.unpack_from("<i", data, cdtextureindex + i * 4)[0]))

    if numskinref > 0 and numskinfamilies > 0 and skinindex > 0:
        for f in range(numskinfamilies):
            ir.skin_families.append(struct.unpack_from(f"<{numskinref}h", data, skinindex + f * numskinref * 2))

    for i in range(max(0, numbodyparts)):
        bpoff = bodypartindex + i * 0x0C
        szname, base, mword = struct.unpack_from("<iiI", data, bpoff)
        nmodels, midx = unpack_8_24(mword)
        bp = _BodyPartIR(read_rel_cstring(data, bpoff, szname), base)
        for m in range(max(0, nmodels)):
            moff = bpoff + midx + m * 0x2C
            mnameidx, mtype, bradius, meshidx = struct.unpack_from("<iifi", data, moff)
            nmeshes, nverts = struct.unpack_from("<hh", data, moff + 0x10)
            vidx, tidx = struct.unpack_from("<ii", data, moff + 0x14)
            neyes, eyeidx = unpack_8_24(struct.unpack_from("<I", data, moff + 0x20)[0])
            model = _ModelIR(read_rel_cstring(data, moff, mnameidx), mtype, bradius, nverts, vidx, tidx)
            for k in range(max(0, nmeshes)):
                koff = moff + meshidx + k * 0x40
                mat, _mi, nv, voff, fword, mtt, mtp, meshid = struct.unpack_from("<iiiiIiii", data, koff)
                nflex, flexidx = unpack_8_24(fword)
                center = struct.unpack_from("<3f", data, koff + 0x20)
                lod_v = struct.unpack_from("<8h", data, koff + 0x30)
                mesh = _MeshIR(mat, nv, voff, mtt, mtp, meshid, center, lod_v)
                for f in range(max(0, nflex)):
                    foff = koff + flexidx + f * 0x20
                    fdesc, t0, t1, t2, t3, fnv, fvidx, fpair = struct.unpack_from("<iffffiii", data, foff)
                    va_raw = data[foff + fvidx : foff + fvidx + fnv * 16] if fnv > 0 else b""
                    mesh.flexes.append(_FlexIR(fdesc, (t0, t1, t2, t3), fnv, fpair, va_raw))
                model.meshes.append(mesh)
            for e in range(max(0, neyes)):
                eoff = moff + eyeidx + e * 0x6C
                ename, ebone = struct.unpack_from("<ii", data, eoff)
                org = struct.unpack_from("<3f", data, eoff + 8)
                zoff, rad = struct.unpack_from("<ff", data, eoff + 20)
                up = struct.unpack_from("<3f", data, eoff + 28)
                fwd = struct.unpack_from("<3f", data, eoff + 40)
                tex, imat, iscale, gmat = struct.unpack_from("<iifi", data, eoff + 52)
                ufd = struct.unpack_from("<3h", data, eoff + 68)
                lfd = struct.unpack_from("<3h", data, eoff + 74)
                utgt = struct.unpack_from("<3f", data, eoff + 80)
                ltgt = struct.unpack_from("<3f", data, eoff + 92)
                ulid, llid = struct.unpack_from("<hh", data, eoff + 104)
                model.eyeballs.append(
                    _EyeballIR(
                        read_rel_cstring(data, eoff, ename),
                        ebone,
                        org,
                        zoff,
                        rad,
                        up,
                        fwd,
                        tex,
                        imat,
                        iscale,
                        gmat,
                        ufd,
                        lfd,
                        utgt,
                        ltgt,
                        ulid,
                        llid,
                    )
                )
            bp.models.append(model)
        ir.bodyparts.append(bp)

    for i in range(max(0, numflexdesc)):
        off = flexdescindex + i * 4
        ir.flexdescs.append(read_rel_cstring(data, off, struct.unpack_from("<i", data, off)[0]))

    for i in range(max(0, numflexctrl)):
        off = flexctrlindex + i * 0x14
        tidx, nidx, link, fmin, fmax = struct.unpack_from("<iiiff", data, off)
        ir.flexcontrollers.append(
            _FlexControllerIR(read_rel_cstring(data, off, tidx), read_rel_cstring(data, off, nidx), link, fmin, fmax)
        )

    for i in range(max(0, numflexrules)):
        off = flexruleindex + i * 8
        flex, numops, opidx = struct.unpack_from("<hhi", data, off)
        ops = [struct.unpack_from("<ii", data, off + opidx + j * 8) for j in range(max(0, numops))]
        ir.flexrules.append(_FlexRuleIR(flex, ops))

    for i in range(max(0, numikchains)):
        off = ikchainindex + i * 0x0C
        nidx, ltype, nlinks, lidx = struct.unpack_from("<ihhi", data, off)
        links: List[Tuple[int, Vec3]] = []
        for j in range(max(0, nlinks)):
            b, kx, ky, kz = struct.unpack_from("<i3f", data, off + lidx + j * 16)
            links.append((b, (kx, ky, kz)))
        ir.ikchains.append(_IKChainIR(read_rel_cstring(data, off, nidx), ltype, links))

    for i in range(max(0, numiklocks)):
        off = iklockindex + i * 0x0C
        ch, pw, qw = struct.unpack_from("<iff", data, off)
        ir.iklocks.append(_IKLockIR(ch, pw, qw))

    for i in range(max(0, nummouths)):
        off = mouthindex + i * 0x10
        bone, fd = struct.unpack_from("<hh", data, off)
        fwd = struct.unpack_from("<3f", data, off + 4)
        ir.mouths.append(_MouthIR(bone, fd, fwd))

    for i in range(max(0, numposeparams)):
        off = poseparamindex + i * 0x14
        nidx, pflags, ps, pe, pl = struct.unpack_from("<iIfff", data, off)
        ir.poseparams.append(_PoseParamIR(read_rel_cstring(data, off, nidx), pflags, ps, pe, pl))

    for i in range(max(0, numlocalanim)):
        off = localanimindex + i * 0x20
        _bp, nidx, fps, aflags, nframes = struct.unpack_from("<iifIi", data, off)
        ablock, aidx = unpack_8_24(struct.unpack_from("<I", data, off + 0x18)[0])
        araw = b""
        if ablock == 0 and aidx != 0:
            araw = extract_inline_anim(data, off, nframes, aidx)
        ir.anims.append(_AnimDescIR(read_rel_cstring(data, off, nidx), fps, aflags, nframes, ablock, aidx, araw))

    for i in range(max(0, numlocalseq)):
        off = localseqindex + i * 0x64
        _bp, lbl, act, sflags = struct.unpack_from("<iiiI", data, off)
        bbmin = read_vector48(data, off + 0x14)
        bbmax = read_vector48(data, off + 0x1A)
        animidx_rel = struct.unpack_from("<i", data, off + 0x20)[0]
        _nb, gs0, gs1 = struct.unpack_from("<h2B", data, off + 0x30)
        gs0, gs1 = max(1, gs0), max(1, gs1)
        a_indices = list(struct.unpack_from(f"<{gs0 * gs1}h", data, off + animidx_rel)) if animidx_rel else [0]
        fi_h, fo_h = struct.unpack_from("<HH", data, off + 0x3E)
        act_id, act_wt = struct.unpack_from("<hh", data, off + 0x44)
        ir.seqs.append(
            _SeqDescIR(
                read_rel_cstring(data, off, lbl),
                read_rel_cstring(data, off, act),
                sflags,
                bbmin,
                bbmax,
                half_to_float(fi_h),
                half_to_float(fo_h),
                act_id,
                act_wt,
                (gs0, gs1),
                a_indices,
            )
        )

    for i in range(max(0, numincludemodels)):
        off = includemodelindex + i * 8
        lidx, nidx = struct.unpack_from("<ii", data, off)
        ir.includemodels.append(_ModelGroupIR(read_rel_cstring(data, off, lidx), read_rel_cstring(data, off, nidx)))

    ir.animblock_name = read_cstring(data, szanimblocknameidx)
    for i in range(max(0, numanimblocks)):
        ds, de = struct.unpack_from("<2i", data, animblockindex + i * 8)
        ir.animblocks.append((ds, de))

    return ir


def _parse_mdl_pc(data: bytes) -> _MdlIR:
    if len(data) < 0x198 or data[0:4] != MDL_MAGIC:
        raise ValueError("Invalid PC MDL")
    version, checksum = struct.unpack_from("<iI", data, 4)
    if version not in MDL_PC_SUPPORTED_VERSIONS:
        raise ValueError(f"Expected PC MDL v44..v49, got v{version}")
    name = data[12:76].split(b"\x00", 1)[0].decode("latin-1", errors="replace")
    eyepos = struct.unpack_from("<3f", data, 0x50)
    illumpos = struct.unpack_from("<3f", data, 0x5C)
    hull_min = struct.unpack_from("<3f", data, 0x68)
    hull_max = struct.unpack_from("<3f", data, 0x74)
    view_bbmin = struct.unpack_from("<3f", data, 0x80)
    view_bbmax = struct.unpack_from("<3f", data, 0x8C)
    flags = struct.unpack_from("<I", data, 0x98)[0]

    numbones, boneindex = struct.unpack_from("<2i", data, 0x9C)
    numhitboxsets, hitboxsetindex = struct.unpack_from("<2i", data, 0xAC)
    numlocalanim, localanimindex, numlocalseq, localseqindex = struct.unpack_from("<4i", data, 0xB4)
    numtextures, textureindex, numcdtextures, cdtextureindex = struct.unpack_from("<4i", data, 0xCC)
    numskinref, numskinfamilies, skinindex = struct.unpack_from("<3i", data, 0xDC)
    numbodyparts, bodypartindex = struct.unpack_from("<2i", data, 0xE8)
    numattachments, attachmentindex = struct.unpack_from("<2i", data, 0xF0)
    numflexdesc, flexdescindex = struct.unpack_from("<2i", data, 0x104)
    numflexctrl, flexctrlindex = struct.unpack_from("<2i", data, 0x10C)
    numflexrules, flexruleindex = struct.unpack_from("<2i", data, 0x114)
    numikchains, ikchainindex = struct.unpack_from("<2i", data, 0x11C)
    nummouths, mouthindex = struct.unpack_from("<2i", data, 0x124)
    numposeparams, poseparamindex = struct.unpack_from("<2i", data, 0x12C)
    surfacepropindex, keyvalueindex, keyvaluesize = struct.unpack_from("<3i", data, 0x134)
    numiklocks, iklockindex = struct.unpack_from("<2i", data, 0x140)
    mass, contents = struct.unpack_from("<fI", data, 0x148)
    numincludemodels, includemodelindex = struct.unpack_from("<2i", data, 0x150)
    szanimblocknameidx, numanimblocks, animblockindex = struct.unpack_from("<3i", data, 0x15C)
    const_dir, root_lod, num_allowed = struct.unpack_from("<3B", data, 0x178)

    ir = _MdlIR(
        checksum=checksum,
        name=name,
        eyeposition=eyepos,
        illumposition=illumpos,
        hull_min=hull_min,
        hull_max=hull_max,
        view_bbmin=view_bbmin,
        view_bbmax=view_bbmax,
        flags=flags,
        surfaceprop=read_cstring(data, surfacepropindex),
        keyvalues=(
            data[keyvalueindex : keyvalueindex + keyvaluesize].rstrip(b"\x00").decode("latin-1", errors="replace")
            if keyvaluesize > 0 and 0 < keyvalueindex < len(data)
            else ""
        ),
        mass=mass,
        contents=contents,
        const_dir_dot=const_dir,
        root_lod=root_lod,
        num_allowed_root_lods=num_allowed,
    )

    for i in range(max(0, numbones)):
        off = boneindex + i * 216
        szname, parent = struct.unpack_from("<ii", data, off)
        bctrls = tuple(max(-128, min(127, x)) for x in struct.unpack_from("<6i", data, off + 8))
        pos = struct.unpack_from("<3f", data, off + 0x20)
        quat = struct.unpack_from("<4f", data, off + 0x2C)
        rot = struct.unpack_from("<3f", data, off + 0x3C)
        posscale = struct.unpack_from("<3f", data, off + 0x48)
        rotscale = struct.unpack_from("<3f", data, off + 0x54)
        pose_to_bone = struct.unpack_from("<12f", data, off + 0x60)
        q_align = struct.unpack_from("<4f", data, off + 0x90)
        bflags, proctype, _procidx, physbone, surfidx, bcontents = struct.unpack_from("<IiiiiI", data, off + 0xA0)
        ir.bones.append(
            _BoneIR(
                name=read_rel_cstring(data, off, szname),
                parent=parent,
                bonecontroller=bctrls,
                pos=pos,
                quat=quat,
                rot=rot,
                posscale=posscale,
                rotscale=rotscale,
                pose_to_bone=pose_to_bone,
                q_alignment=q_align,
                flags=bflags,
                proctype=proctype,
                surfaceprop=read_rel_cstring(data, off, surfidx),
                contents=bcontents,
                physicsbone=physbone,
            )
        )

    for i in range(max(0, numattachments)):
        off = attachmentindex + i * 92
        szname, aflags, lbone = struct.unpack_from("<iIi", data, off)
        mat = struct.unpack_from("<12f", data, off + 12)
        ir.attachments.append(_AttachmentIR(read_rel_cstring(data, off, szname), aflags, lbone, mat))

    for i in range(max(0, numhitboxsets)):
        off = hitboxsetindex + i * 12
        szname, numhb, hbidx = struct.unpack_from("<3i", data, off)
        hs = _HitboxSetIR(read_rel_cstring(data, off, szname))
        for j in range(max(0, numhb)):
            hoff = off + hbidx + j * 68
            bone, group = struct.unpack_from("<2i", data, hoff)
            bbmin = struct.unpack_from("<3f", data, hoff + 8)
            bbmax = struct.unpack_from("<3f", data, hoff + 20)
            hname = struct.unpack_from("<i", data, hoff + 32)[0]
            hs.hitboxes.append(_HitboxIR(bone, group, bbmin, bbmax, read_rel_cstring(data, hoff, hname)))
        ir.hitboxsets.append(hs)

    for i in range(max(0, numtextures)):
        off = textureindex + i * 64
        szname, tflags = struct.unpack_from("<iI", data, off)
        ir.textures.append(_TextureIR(read_rel_cstring(data, off, szname), tflags))

    for i in range(max(0, numcdtextures)):
        ir.cdtextures.append(read_cstring(data, struct.unpack_from("<i", data, cdtextureindex + i * 4)[0]))

    if numskinref > 0 and numskinfamilies > 0 and skinindex > 0:
        for f in range(numskinfamilies):
            ir.skin_families.append(struct.unpack_from(f"<{numskinref}h", data, skinindex + f * numskinref * 2))

    for i in range(max(0, numbodyparts)):
        bpoff = bodypartindex + i * 16
        szname, nmodels, base, midx = struct.unpack_from("<4i", data, bpoff)
        bp = _BodyPartIR(read_rel_cstring(data, bpoff, szname), base)
        for m in range(max(0, nmodels)):
            moff = bpoff + midx + m * 148
            mname = data[moff : moff + 64].split(b"\x00", 1)[0].decode("latin-1", errors="replace")
            mtype, bradius, nmeshes, meshidx, nverts, vidx, tidx = struct.unpack_from("<if5i", data, moff + 64)
            neyes, eyeidx = struct.unpack_from("<2i", data, moff + 100)
            model = _ModelIR(mname, mtype, bradius, nverts, vidx, tidx)
            for k in range(max(0, nmeshes)):
                koff = moff + meshidx + k * 116
                mat, _mi, nv, voff, nflex, flexidx, mtt, mtp, meshid = struct.unpack_from("<9i", data, koff)
                center = struct.unpack_from("<3f", data, koff + 36)
                lod_v = struct.unpack_from("<8i", data, koff + 52)
                mesh = _MeshIR(mat, nv, voff, mtt, mtp, meshid, center, lod_v)
                for f in range(max(0, nflex)):
                    foff = koff + flexidx + f * 60
                    fdesc, t0, t1, t2, t3, fnv, fvidx, fpair = struct.unpack_from("<iffffiii", data, foff)
                    vertanim_type = data[foff + 32] if version >= 48 else 0
                    if fnv > 0:
                        if vertanim_type == 1:
                            # Strip 2-byte wrinkle delta from 18-byte mstudiovertanim_wrinkle_t -> 16-byte mstudiovertanim_t
                            va_buf = bytearray()
                            for vi in range(fnv):
                                va_buf.extend(data[foff + fvidx + vi * 18 : foff + fvidx + vi * 18 + 16])
                            va_raw = bytes(va_buf)
                        else:
                            va_raw = data[foff + fvidx : foff + fvidx + fnv * 16]
                    else:
                        va_raw = b""
                    mesh.flexes.append(_FlexIR(fdesc, (t0, t1, t2, t3), fnv, fpair, va_raw))
                model.meshes.append(mesh)
            for e in range(max(0, neyes)):
                eoff = moff + eyeidx + e * 172
                ename, ebone = struct.unpack_from("<2i", data, eoff)
                org = struct.unpack_from("<3f", data, eoff + 8)
                zoff, rad = struct.unpack_from("<2f", data, eoff + 20)
                up = struct.unpack_from("<3f", data, eoff + 28)
                fwd = struct.unpack_from("<3f", data, eoff + 40)
                tex, imat, iscale, gmat = struct.unpack_from("<iifi", data, eoff + 52)
                ufd = struct.unpack_from("<3i", data, eoff + 68)
                lfd = struct.unpack_from("<3i", data, eoff + 80)
                utgt = struct.unpack_from("<3f", data, eoff + 92)
                ltgt = struct.unpack_from("<3f", data, eoff + 104)
                ulid, llid = struct.unpack_from("<2i", data, eoff + 116)
                model.eyeballs.append(
                    _EyeballIR(
                        read_rel_cstring(data, eoff, ename),
                        ebone,
                        org,
                        zoff,
                        rad,
                        up,
                        fwd,
                        tex,
                        imat,
                        iscale,
                        gmat,
                        ufd,
                        lfd,
                        utgt,
                        ltgt,
                        ulid,
                        llid,
                    )
                )
            bp.models.append(model)
        ir.bodyparts.append(bp)

    for i in range(max(0, numflexdesc)):
        off = flexdescindex + i * 4
        ir.flexdescs.append(read_rel_cstring(data, off, struct.unpack_from("<i", data, off)[0]))

    for i in range(max(0, numflexctrl)):
        off = flexctrlindex + i * 32
        tidx, nidx, link, fmin, fmax = struct.unpack_from("<3i2f", data, off)
        ir.flexcontrollers.append(
            _FlexControllerIR(read_rel_cstring(data, off, tidx), read_rel_cstring(data, off, nidx), link, fmin, fmax)
        )

    for i in range(max(0, numflexrules)):
        off = flexruleindex + i * 12
        flex, numops, opidx = struct.unpack_from("<3i", data, off)
        ops = [struct.unpack_from("<2i", data, off + opidx + j * 8) for j in range(max(0, numops))]
        ir.flexrules.append(_FlexRuleIR(flex, ops))

    for i in range(max(0, numikchains)):
        off = ikchainindex + i * 16
        nidx, ltype, nlinks, lidx = struct.unpack_from("<4i", data, off)
        links = []
        for j in range(max(0, nlinks)):
            b, kx, ky, kz = struct.unpack_from("<i3f", data, off + lidx + j * 28)
            links.append((b, (kx, ky, kz)))
        ir.ikchains.append(_IKChainIR(read_rel_cstring(data, off, nidx), ltype, links))

    for i in range(max(0, numiklocks)):
        off = iklockindex + i * 28
        ch, pw, qw = struct.unpack_from("<iff", data, off)
        ir.iklocks.append(_IKLockIR(ch, pw, qw))

    for i in range(max(0, nummouths)):
        off = mouthindex + i * 20
        bone, fd = struct.unpack_from("<2i", data, off)
        fwd = struct.unpack_from("<3f", data, off + 8)
        ir.mouths.append(_MouthIR(bone, fd, fwd))

    for i in range(max(0, numposeparams)):
        off = poseparamindex + i * 20
        nidx, pflags, ps, pe, pl = struct.unpack_from("<iI3f", data, off)
        ir.poseparams.append(_PoseParamIR(read_rel_cstring(data, off, nidx), pflags, ps, pe, pl))

    for i in range(max(0, numlocalanim)):
        off = localanimindex + i * 100
        _bp, nidx, fps, aflags, nframes = struct.unpack_from("<2ifIi", data, off)
        ablock, aidx = struct.unpack_from("<2i", data, off + 0x34)
        sidx, sfr = struct.unpack_from("<2i", data, off + 0x50)
        araw = b""
        if ablock == 0 and (aidx != 0 or (sfr > 0 and sidx != 0)):
            araw = extract_inline_anim(data, off, nframes, aidx, sidx, sfr)
        ir.anims.append(_AnimDescIR(read_rel_cstring(data, off, nidx), fps, aflags, nframes, ablock, aidx, araw))

    for i in range(max(0, numlocalseq)):
        off = localseqindex + i * 212
        _bp, lbl, act, sflags, act_id, act_wt = struct.unpack_from("<3iI2i", data, off)
        bbmin = struct.unpack_from("<3f", data, off + 0x20)
        bbmax = struct.unpack_from("<3f", data, off + 0x2C)
        _nblends, animidx_rel, _midx, gs0, gs1 = struct.unpack_from("<5i", data, off + 0x38)
        gs0, gs1 = max(1, gs0), max(1, gs1)
        a_indices = list(struct.unpack_from(f"<{gs0 * gs1}h", data, off + animidx_rel)) if animidx_rel else [0]
        fi, fo = struct.unpack_from("<2f", data, off + 0x68)
        ir.seqs.append(
            _SeqDescIR(
                read_rel_cstring(data, off, lbl),
                read_rel_cstring(data, off, act),
                sflags,
                bbmin,
                bbmax,
                fi,
                fo,
                act_id,
                act_wt,
                (gs0, gs1),
                a_indices,
            )
        )

    for i in range(max(0, numincludemodels)):
        off = includemodelindex + i * 8
        lidx, nidx = struct.unpack_from("<2i", data, off)
        ir.includemodels.append(_ModelGroupIR(read_rel_cstring(data, off, lidx), read_rel_cstring(data, off, nidx)))

    ir.animblock_name = read_cstring(data, szanimblocknameidx)
    for i in range(max(0, numanimblocks)):
        ds, de = struct.unpack_from("<2i", data, animblockindex + i * 8)
        ir.animblocks.append((ds, de))

    return ir


def _serialize_mdl(
    ir: _MdlIR,
    to_xbox: bool,
    new_checksum: int | None = None,
    override_animblocks: List[Tuple[int, int]] | None = None,
) -> bytes:
    buf = bytearray()
    strings = _StringTable()
    str_patches: List[Tuple[int, int, str]] = []  # (patch_off, base_off, text)

    def alloc(n: int) -> int:
        pos = _align4(buf)
        buf.extend(b"\x00" * n)
        return pos

    def patch_str(patch_off: int, base_off: int, text: str) -> None:
        str_patches.append((patch_off, base_off, text))

    checksum = (new_checksum & 0xFFFFFFFF) if new_checksum is not None else ir.checksum
    hdr_size = 0xD0 if to_xbox else 0x198
    alloc(hdr_size)

    # 1. Bones
    bone_stride = 0xA0 if to_xbox else 216
    bone_off = alloc(len(ir.bones) * bone_stride)
    for i, b in enumerate(ir.bones):
        off = bone_off + i * bone_stride
        patch_str(off, off, b.name)
        if to_xbox:
            struct.pack_into("<h6b", buf, off + 4, b.parent, *b.bonecontroller[:6])
            struct.pack_into("<3f4f3f3f3f12f4f", buf, off + 0x0C, *b.pos, *b.quat, *b.rot, *b.posscale, *b.rotscale, *b.pose_to_bone, *b.q_alignment)
            struct.pack_into("<IiiiI", buf, off + 0x8C, b.flags, 0, 0, 0, b.contents)
            patch_str(off + 0x98, off, b.surfaceprop)
        else:
            struct.pack_into("<i6i", buf, off + 4, b.parent, *b.bonecontroller[:6])
            struct.pack_into("<3f4f3f3f3f12f4f", buf, off + 0x20, *b.pos, *b.quat, *b.rot, *b.posscale, *b.rotscale, *b.pose_to_bone, *b.q_alignment)
            struct.pack_into("<IiiiiI", buf, off + 0xA0, b.flags, 0, 0, b.physicsbone, 0, b.contents)
            patch_str(off + 0xB0, off, b.surfaceprop)

    # Bone table by name
    sorted_bones = sorted(range(len(ir.bones)), key=lambda idx: ir.bones[idx].name.lower())
    bonetable_off = alloc(len(sorted_bones))
    for i, bidx in enumerate(sorted_bones):
        buf[bonetable_off + i] = bidx & 0xFF

    # 2. Attachments
    att_stride = 0x3C if to_xbox else 92
    att_off = alloc(len(ir.attachments) * att_stride)
    for i, a in enumerate(ir.attachments):
        off = att_off + i * att_stride
        patch_str(off, off, a.name)
        struct.pack_into("<Ii12f", buf, off + 4, a.flags, a.localbone, *a.local_matrix)

    # 3. Hitbox sets
    hbset_off = alloc(len(ir.hitboxsets) * 12)
    hb_stride = 0x20 if to_xbox else 68
    for i, hs in enumerate(ir.hitboxsets):
        off = hbset_off + i * 12
        patch_str(off, off, hs.name)
        h_base = alloc(len(hs.hitboxes) * hb_stride)
        struct.pack_into("<2i", buf, off + 4, len(hs.hitboxes), h_base - off)
        for j, hb in enumerate(hs.hitboxes):
            hoff = h_base + j * hb_stride
            if to_xbox:
                struct.pack_into("<2h3f3f", buf, hoff, hb.bone, hb.group, *hb.bbmin, *hb.bbmax)
                patch_str(hoff + 28, hoff, hb.name)
            else:
                struct.pack_into("<2i3f3f", buf, hoff, hb.bone, hb.group, *hb.bbmin, *hb.bbmax)
                patch_str(hoff + 32, hoff, hb.name)

    # 4. Local anims (preserve inline mstudioanim_t RLE blobs; fallback to bone=255 sentinel if empty)
    anims = ir.anims if ir.anims else [_AnimDescIR("@idle", 30.0, 0, 1)]
    anim_stride = 0x20 if to_xbox else 100
    anim_off = alloc(len(anims) * anim_stride)
    anim_sentinel_off = alloc(4)
    struct.pack_into("<BBH", buf, anim_sentinel_off, 255, 0, 0)
    for i, an in enumerate(anims):
        off = anim_off + i * anim_stride
        struct.pack_into("<i", buf, off, -off)
        patch_str(off + 4, off, an.name)
        struct.pack_into("<fIi", buf, off + 8, an.fps, an.flags & ~0x20, max(1, an.numframes))
        if an.animblock > 0:
            rel_aidx = an.animindex
        elif an.anim_raw:
            blob_off = alloc(len(an.anim_raw))
            buf[blob_off : blob_off + len(an.anim_raw)] = an.anim_raw
            rel_aidx = blob_off - off
        else:
            rel_aidx = anim_sentinel_off - off
        if to_xbox:
            struct.pack_into("<I", buf, off + 0x14, pack_8_24(0, anim_sentinel_off - off))
            struct.pack_into("<I", buf, off + 0x18, pack_8_24(an.animblock, rel_aidx))
        else:
            struct.pack_into("<2i", buf, off + 0x34, an.animblock, rel_aidx)

    # 5. Local seqs
    seqs = ir.seqs if ir.seqs else [_SeqDescIR("idle", "", 0, ir.hull_min, ir.hull_max, 0.2, 0.2, -1, 0)]
    seq_stride = 0x64 if to_xbox else 212
    seq_off = alloc(len(seqs) * seq_stride)
    for i, sq in enumerate(seqs):
        off = seq_off + i * seq_stride
        struct.pack_into("<i", buf, off, -off)
        patch_str(off + 4, off, sq.label)
        patch_str(off + 8, off, sq.activity_name)
        struct.pack_into("<I", buf, off + 12, sq.flags)
        wlist_off = alloc(max(1, len(ir.bones)) * 4)
        for bi in range(max(1, len(ir.bones))):
            struct.pack_into("<f", buf, wlist_off + bi * 4, 1.0)
        gs0 = max(1, min(255, sq.groupsize[0]))
        gs1 = max(1, min(255, sq.groupsize[1]))
        nblends = gs0 * gs1
        a_indices = sq.anim_indices[:nblends] if sq.anim_indices else [min(i, len(anims) - 1)]
        while len(a_indices) < nblends:
            a_indices.append(a_indices[-1] if a_indices else 0)
        animidx_off = alloc(max(4, nblends * 2))
        for k, aidx_val in enumerate(a_indices):
            clamped = max(0, min(len(anims) - 1, aidx_val))
            struct.pack_into("<h", buf, animidx_off + k * 2, clamped)
        if to_xbox:
            buf[off + 0x14 : off + 0x1A] = pack_vector48(sq.bbmin)
            buf[off + 0x1A : off + 0x20] = pack_vector48(sq.bbmax)
            struct.pack_into("<2i2i", buf, off + 0x20, animidx_off - off, 0, -1, -1)
            struct.pack_into("<h2B", buf, off + 0x30, nblends, gs0, gs1)
            struct.pack_into("<2H", buf, off + 0x3E, float_to_half(sq.fadeintime), float_to_half(sq.fadeouttime))
            struct.pack_into("<2h", buf, off + 0x44, sq.activity, sq.actweight)
            struct.pack_into("<i", buf, off + 0x50, wlist_off - off)
        else:
            struct.pack_into("<2i", buf, off + 16, sq.activity, sq.actweight)
            struct.pack_into("<3f3f", buf, off + 0x20, *sq.bbmin, *sq.bbmax)
            struct.pack_into("<3i2i2i", buf, off + 0x38, nblends, animidx_off - off, 0, gs0, gs1, -1, -1)
            struct.pack_into("<2f", buf, off + 0x68, sq.fadeintime, sq.fadeouttime)
            struct.pack_into("<i", buf, off + 0x98, wlist_off - off)

    # 6. BodyParts -> Models -> Meshes + Flexes + Eyeballs
    bp_stride = 0x0C if to_xbox else 16
    bp_off = alloc(len(ir.bodyparts) * bp_stride)
    for i, bp in enumerate(ir.bodyparts):
        bpoff = bp_off + i * bp_stride
        patch_str(bpoff, bpoff, bp.name)
        m_stride = 0x2C if to_xbox else 148
        m_base = alloc(len(bp.models) * m_stride)
        if to_xbox:
            struct.pack_into("<iI", buf, bpoff + 4, bp.base, pack_8_24(len(bp.models), m_base - bpoff))
        else:
            struct.pack_into("<3i", buf, bpoff + 4, len(bp.models), bp.base, m_base - bpoff)

        for m, model in enumerate(bp.models):
            moff = m_base + m * m_stride
            k_stride = 0x40 if to_xbox else 116
            k_base = alloc(len(model.meshes) * k_stride)
            e_stride = 0x6C if to_xbox else 172
            e_base = alloc(len(model.eyeballs) * e_stride) if model.eyeballs else moff

            if to_xbox:
                patch_str(moff, moff, model.name)
                struct.pack_into("<ifi2h2i", buf, moff + 4, model.type, model.boundingradius, k_base - moff, len(model.meshes), model.numvertices, model.vertexindex, model.tangentsindex)
                struct.pack_into("<I", buf, moff + 0x20, pack_8_24(len(model.eyeballs), e_base - moff))
            else:
                nb = model.name.encode("latin-1", errors="replace")[:63]
                buf[moff : moff + len(nb)] = nb
                struct.pack_into("<if5i", buf, moff + 64, model.type, model.boundingradius, len(model.meshes), k_base - moff, model.numvertices, model.vertexindex, model.tangentsindex)
                struct.pack_into("<2i", buf, moff + 100, len(model.eyeballs), e_base - moff)

            for k, mesh in enumerate(model.meshes):
                koff = k_base + k * k_stride
                f_stride = 0x20 if to_xbox else 60
                f_base = alloc(len(mesh.flexes) * f_stride) if mesh.flexes else koff
                if to_xbox:
                    struct.pack_into("<4iI3i3f", buf, koff, mesh.material, moff - koff, mesh.numvertices, mesh.vertexoffset, pack_8_24(len(mesh.flexes), f_base - koff), mesh.materialtype, mesh.materialparam, mesh.meshid, *mesh.center)
                    struct.pack_into("<8h", buf, koff + 0x30, *mesh.num_lod_vertexes[:8])
                else:
                    struct.pack_into("<9i3f", buf, koff, mesh.material, moff - koff, mesh.numvertices, mesh.vertexoffset, len(mesh.flexes), f_base - koff, mesh.materialtype, mesh.materialparam, mesh.meshid, *mesh.center)
                    struct.pack_into("<8i", buf, koff + 52, *mesh.num_lod_vertexes[:8])
                for f, fl in enumerate(mesh.flexes):
                    foff = f_base + f * f_stride
                    va_off = alloc(len(fl.vertanims_raw)) if fl.vertanims_raw else foff
                    if fl.vertanims_raw:
                        buf[va_off : va_off + len(fl.vertanims_raw)] = fl.vertanims_raw
                    struct.pack_into("<i4f3i", buf, foff, fl.flexdesc, *fl.targets, fl.numverts, va_off - foff, fl.flexpair)

            for e, eb in enumerate(model.eyeballs):
                eoff = e_base + e * e_stride
                patch_str(eoff, eoff, eb.name)
                struct.pack_into("<i3f2f3f3fiifi", buf, eoff + 4, eb.bone, *eb.org, eb.zoffset, eb.radius, *eb.up, *eb.forward, eb.texture, eb.iris_material, eb.iris_scale, eb.glint_material)
                if to_xbox:
                    struct.pack_into("<3h3h3f3f2h", buf, eoff + 68, *eb.upperflexdesc, *eb.lowerflexdesc, *eb.uppertarget, *eb.lowertarget, eb.upperlidflexdesc, eb.lowerlidflexdesc)
                else:
                    struct.pack_into("<3i3i3f3f2i", buf, eoff + 68, *eb.upperflexdesc, *eb.lowerflexdesc, *eb.uppertarget, *eb.lowertarget, eb.upperlidflexdesc, eb.lowerlidflexdesc)

    # 7. FlexDescs, FlexControllers, FlexRules, IKLocks, Mouths, PoseParams, IncludeModels
    fdesc_off = alloc(len(ir.flexdescs) * 4)
    for i, fd in enumerate(ir.flexdescs):
        patch_str(fdesc_off + i * 4, fdesc_off + i * 4, fd)

    fctrl_stride = 0x14 if to_xbox else 32
    fctrl_off = alloc(len(ir.flexcontrollers) * fctrl_stride)
    for i, fc in enumerate(ir.flexcontrollers):
        off = fctrl_off + i * fctrl_stride
        patch_str(off, off, fc.type_name)
        patch_str(off + 4, off, fc.name)
        struct.pack_into("<i2f", buf, off + 8, fc.link, fc.min_val, fc.max_val)

    frule_stride = 8 if to_xbox else 12
    frule_off = alloc(len(ir.flexrules) * frule_stride)
    for i, fr in enumerate(ir.flexrules):
        off = frule_off + i * frule_stride
        op_base = alloc(len(fr.ops) * 8) if fr.ops else off
        for j, (op, val) in enumerate(fr.ops):
            struct.pack_into("<2i", buf, op_base + j * 8, op, val)
        if to_xbox:
            struct.pack_into("<2hi", buf, off, fr.flex, len(fr.ops), op_base - off)
        else:
            struct.pack_into("<3i", buf, off, fr.flex, len(fr.ops), op_base - off)

    ikchain_stride = 0x0C if to_xbox else 16
    iklink_stride = 16 if to_xbox else 28
    ikchain_off = alloc(len(ir.ikchains) * ikchain_stride)
    for i, ch in enumerate(ir.ikchains):
        off = ikchain_off + i * ikchain_stride
        patch_str(off, off, ch.name)
        l_base = alloc(len(ch.links) * iklink_stride)
        for j, (b, kd) in enumerate(ch.links):
            struct.pack_into("<i3f", buf, l_base + j * iklink_stride, b, *kd)
        if to_xbox:
            struct.pack_into("<2hi", buf, off + 4, ch.linktype, len(ch.links), l_base - off)
        else:
            struct.pack_into("<3i", buf, off + 4, ch.linktype, len(ch.links), l_base - off)

    iklock_stride = 0x0C if to_xbox else 28
    iklock_off = alloc(len(ir.iklocks) * iklock_stride)
    for i, lk in enumerate(ir.iklocks):
        struct.pack_into("<i2f", buf, iklock_off + i * iklock_stride, lk.chain, lk.pos_weight, lk.local_q_weight)

    mouth_stride = 0x10 if to_xbox else 20
    mouth_off = alloc(len(ir.mouths) * mouth_stride)
    for i, mt in enumerate(ir.mouths):
        off = mouth_off + i * mouth_stride
        if to_xbox:
            struct.pack_into("<2h3f", buf, off, mt.bone, mt.flexdesc, *mt.forward)
        else:
            struct.pack_into("<2i3f", buf, off, mt.bone, mt.flexdesc, *mt.forward)

    pose_off = alloc(len(ir.poseparams) * 20)
    for i, pp in enumerate(ir.poseparams):
        off = pose_off + i * 20
        patch_str(off, off, pp.name)
        struct.pack_into("<I3f", buf, off + 4, pp.flags, pp.start, pp.end, pp.loop)

    inc_off = alloc(len(ir.includemodels) * 8)
    for i, inc in enumerate(ir.includemodels):
        off = inc_off + i * 8
        patch_str(off, off, inc.label)
        patch_str(off + 4, off, inc.name)

    ablocks = override_animblocks if override_animblocks is not None else ir.animblocks
    ablock_off = alloc(len(ablocks) * 8) if ablocks else 0
    for i, (ds, de) in enumerate(ablocks):
        struct.pack_into("<2i", buf, ablock_off + i * 8, ds, de)

    # 8. Textures, CDTextures, Skins
    tex_stride = 0x10 if to_xbox else 64
    tex_off = alloc(len(ir.textures) * tex_stride)
    for i, t in enumerate(ir.textures):
        off = tex_off + i * tex_stride
        patch_str(off, off, t.name)
        struct.pack_into("<I", buf, off + 4, t.flags)

    cdtex_off = alloc(len(ir.cdtextures) * 4)
    for i, cd in enumerate(ir.cdtextures):
        patch_str(cdtex_off + i * 4, 0, cd)

    numskinref = len(ir.skin_families[0]) if ir.skin_families else len(ir.textures)
    numskinfam = len(ir.skin_families) if ir.skin_families else (1 if numskinref else 0)
    skin_off = alloc(numskinref * numskinfam * 2)
    if ir.skin_families:
        for f, fam in enumerate(ir.skin_families):
            struct.pack_into(f"<{numskinref}h", buf, skin_off + f * numskinref * 2, *fam)
    elif numskinref:
        struct.pack_into(f"<{numskinref}h", buf, skin_off, *range(numskinref))

    # Keyvalues
    kv_off = 0
    kv_size = 0
    if ir.keyvalues:
        kv_bytes = ir.keyvalues.encode("latin-1", errors="replace") + b"\x00"
        kv_off = alloc(len(kv_bytes))
        buf[kv_off : kv_off + len(kv_bytes)] = kv_bytes
        kv_size = len(kv_bytes)

    # Header strings
    if to_xbox:
        patch_str(0x0C, 0, ir.name)
        patch_str(0x94, 0, ir.surfaceprop)
        patch_str(0xB4, 0, ir.animblock_name)
    else:
        patch_str(0x134, 0, ir.surfaceprop)
        if ir.animblock_name:
            patch_str(0x15C, 0, ir.animblock_name)

    # Append string table & apply patches
    strtab_base = len(buf)
    for patch_off, base_off, text in str_patches:
        soff = strtab_base + strings.add(text)
        struct.pack_into("<i", buf, patch_off, soff - base_off)
    buf.extend(strings.to_bytes())
    _align4(buf)
    total_len = len(buf)

    # Write header
    if to_xbox:
        struct.pack_into("<4siI", buf, 0, MDL_MAGIC, MDL_XBOX_VERSION, checksum)
        struct.pack_into("<i", buf, 0x10, total_len)
        buf[0x14:0x1A] = pack_vector48(ir.eyeposition)
        buf[0x1A:0x20] = pack_vector48(ir.illumposition)
        buf[0x20:0x26] = pack_vector48(ir.hull_min)
        buf[0x26:0x2C] = pack_vector48(ir.hull_max)
        buf[0x2C:0x32] = pack_vector48(ir.view_bbmin)
        buf[0x32:0x38] = pack_vector48(ir.view_bbmax)
        struct.pack_into("<I", buf, 0x38, ir.flags)
        struct.pack_into("<3I", buf, 0x3C, pack_8_24(len(ir.bones), bone_off), pack_8_24(0, att_off), pack_8_24(len(ir.hitboxsets), hbset_off))
        struct.pack_into("<2h2i", buf, 0x48, len(anims), len(seqs), anim_off, seq_off)
        struct.pack_into("<2I2hi", buf, 0x5C, pack_8_24(len(ir.textures), tex_off), pack_8_24(len(ir.cdtextures), cdtex_off), numskinref, numskinfam, skin_off)
        struct.pack_into("<3Ii", buf, 0x6C, pack_8_24(len(ir.bodyparts), bp_off), pack_8_24(len(ir.attachments), att_off), pack_8_24(0, bp_off), bp_off)
        struct.pack_into("<6I", buf, 0x7C, pack_8_24(len(ir.flexdescs), fdesc_off), pack_8_24(len(ir.flexcontrollers), fctrl_off), pack_8_24(len(ir.flexrules), frule_off), pack_8_24(len(ir.ikchains), ikchain_off), pack_8_24(len(ir.mouths), mouth_off), pack_8_24(len(ir.poseparams), pose_off))
        struct.pack_into("<2i", buf, 0x98, kv_off, kv_size)
        struct.pack_into("<IfII", buf, 0xA0, pack_8_24(len(ir.iklocks), iklock_off), ir.mass, ir.contents, pack_8_24(len(ir.includemodels), inc_off))
        struct.pack_into("<I", buf, 0xB8, pack_8_24(len(ablocks), ablock_off if ablocks else tex_off, signed_count=False))
        struct.pack_into("<i", buf, 0xC0, bonetable_off)
        struct.pack_into("<4B", buf, 0xCC, ir.const_dir_dot, ir.root_lod, ir.num_allowed_root_lods, 0)
    else:
        struct.pack_into("<4siI", buf, 0, MDL_MAGIC, MDL_PC_VERSION, checksum)
        nb = ir.name.encode("latin-1", errors="replace")[:63]
        buf[12 : 12 + len(nb)] = nb
        struct.pack_into("<i", buf, 0x4C, total_len)
        struct.pack_into("<18fI", buf, 0x50, *ir.eyeposition, *ir.illumposition, *ir.hull_min, *ir.hull_max, *ir.view_bbmin, *ir.view_bbmax, ir.flags)
        struct.pack_into("<6i", buf, 0x9C, len(ir.bones), bone_off, 0, att_off, len(ir.hitboxsets), hbset_off)
        struct.pack_into("<4i", buf, 0xB4, len(anims), anim_off, len(seqs), seq_off)
        struct.pack_into("<7i", buf, 0xCC, len(ir.textures), tex_off, len(ir.cdtextures), cdtex_off, numskinref, numskinfam, skin_off)
        struct.pack_into("<4i", buf, 0xE8, len(ir.bodyparts), bp_off, len(ir.attachments), att_off)
        struct.pack_into("<12i", buf, 0x104, len(ir.flexdescs), fdesc_off, len(ir.flexcontrollers), fctrl_off, len(ir.flexrules), frule_off, len(ir.ikchains), ikchain_off, len(ir.mouths), mouth_off, len(ir.poseparams), pose_off)
        struct.pack_into("<2i", buf, 0x138, kv_off, kv_size)
        struct.pack_into("<2ifI2i", buf, 0x140, len(ir.iklocks), iklock_off, ir.mass, ir.contents, len(ir.includemodels), inc_off)
        struct.pack_into("<2i", buf, 0x160, len(ablocks), ablock_off)
        struct.pack_into("<i", buf, 0x16C, bonetable_off)
        struct.pack_into("<3B", buf, 0x178, ir.const_dir_dot, ir.root_lod, ir.num_allowed_root_lods)

    return bytes(buf)


def xbox_mdl_to_pc(
    data: bytes,
    new_checksum: int | None = None,
    override_animblocks: List[Tuple[int, int]] | None = None,
) -> bytes:
    """Convert an Original Xbox MDL v47 file to PC Source 2004/2006 MDL v44."""
    return _serialize_mdl(_parse_mdl_xbox(data), to_xbox=False, new_checksum=new_checksum, override_animblocks=override_animblocks)


def pc_mdl_to_xbox(
    data: bytes,
    new_checksum: int | None = None,
    override_animblocks: List[Tuple[int, int]] | None = None,
    override_ir: _MdlIR | None = None,
) -> bytes:
    """Convert a PC Source 2004-2009 MDL v44-v49 file to Original Xbox MDL v47."""
    ir = override_ir if override_ir is not None else _parse_mdl_pc(data)
    return _serialize_mdl(ir, to_xbox=True, new_checksum=new_checksum, override_animblocks=override_animblocks)
