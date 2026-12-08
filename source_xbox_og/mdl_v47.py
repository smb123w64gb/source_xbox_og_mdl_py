"""Parser for Half-Life 2 (Original Xbox) Studio Model format (IDST v47)."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from .binary_utils import read_cstring, read_rel_cstring, read_vector48, unpack_8_24

MDL_MAGIC = b"IDST"
MDL_XBOX_VERSION = 47

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


@dataclass
class StudioBone:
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
    procindex: int
    surfaceprop: str
    contents: int


@dataclass
class StudioAttachment:
    name: str
    flags: int
    localbone: int
    local_matrix: Tuple[float, ...]


@dataclass
class StudioHitbox:
    bone: int
    group: int
    bbmin: Vec3
    bbmax: Vec3
    name: str


@dataclass
class StudioHitboxSet:
    name: str
    hitboxes: List[StudioHitbox] = field(default_factory=list)


@dataclass
class StudioTexture:
    name: str
    flags: int
    used: int


@dataclass
class StudioMesh:
    material: int
    modelindex: int
    numvertices: int
    vertexoffset: int
    numflexes: int
    flexindex: int
    materialtype: int
    materialparam: int
    meshid: int
    center: Vec3
    num_lod_vertexes: Tuple[int, ...]


@dataclass
class StudioModel:
    name: str
    type: int
    boundingradius: float
    nummeshes: int
    numvertices: int
    vertexindex: int
    tangentsindex: int
    numattachments: int
    numeyeballs: int
    meshes: List[StudioMesh] = field(default_factory=list)


@dataclass
class StudioBodyPart:
    name: str
    base: int
    models: List[StudioModel] = field(default_factory=list)


@dataclass
class StudioFlexController:
    type_name: str
    name: str
    link: int
    min_val: float
    max_val: float


@dataclass
class StudioFlexRule:
    flex: int
    numops: int
    opindex: int


@dataclass
class StudioIKChain:
    name: str
    linktype: int
    numlinks: int
    linkindex: int


@dataclass
class StudioIKLock:
    chain: int
    pos_weight: float
    local_q_weight: float


@dataclass
class StudioMouth:
    bone: int
    flexdesc: int
    forward: Vec3


@dataclass
class StudioPoseParam:
    name: str
    flags: int
    start: float
    end: float
    loop: float


@dataclass
class StudioAnimDesc:
    name: str
    fps: float
    flags: int
    numframes: int


@dataclass
class StudioSeqDesc:
    label: str
    activity_name: str
    flags: int
    numevents: int
    bbmin: Vec3
    bbmax: Vec3


@dataclass
class StudioModelGroup:
    label: str
    name: str


@dataclass
class StudioAnimBlock:
    datastart: int
    dataend: int


@dataclass
class StudioHdrV47:
    version: int
    checksum: int
    name: str
    length: int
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
    animblock_name: str
    const_directional_light_dot: int
    root_lod: int
    num_allowed_root_lods: int

    bones: List[StudioBone] = field(default_factory=list)
    attachments: List[StudioAttachment] = field(default_factory=list)
    hitboxsets: List[StudioHitboxSet] = field(default_factory=list)
    textures: List[StudioTexture] = field(default_factory=list)
    cdtextures: List[str] = field(default_factory=list)
    skin_families: List[Tuple[int, ...]] = field(default_factory=list)
    bodyparts: List[StudioBodyPart] = field(default_factory=list)
    flexdescs: List[str] = field(default_factory=list)
    flexcontrollers: List[StudioFlexController] = field(default_factory=list)
    flexrules: List[StudioFlexRule] = field(default_factory=list)
    ikchains: List[StudioIKChain] = field(default_factory=list)
    iklocks: List[StudioIKLock] = field(default_factory=list)
    mouths: List[StudioMouth] = field(default_factory=list)
    poseparams: List[StudioPoseParam] = field(default_factory=list)
    local_anims: List[StudioAnimDesc] = field(default_factory=list)
    local_seqs: List[StudioSeqDesc] = field(default_factory=list)
    includemodels: List[StudioModelGroup] = field(default_factory=list)
    animblocks: List[StudioAnimBlock] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "StudioHdrV47":
        return cls.from_bytes(Path(path).read_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "StudioHdrV47":
        if len(data) < 0xD0:
            raise ValueError(f"MDL too small ({len(data)} bytes)")
        magic = data[0:4]
        if magic != MDL_MAGIC:
            raise ValueError(f"Invalid MDL magic {magic!r}, expected {MDL_MAGIC!r}")
        version, checksum, sznameindex, length = struct.unpack_from("<iIii", data, 4)
        if version != MDL_XBOX_VERSION:
            raise ValueError(f"Unsupported MDL version {version}, expected {MDL_XBOX_VERSION}")
        if length != len(data):
            raise ValueError(f"MDL length mismatch: header={length}, file={len(data)}")

        eyeposition = read_vector48(data, 0x14)
        illumposition = read_vector48(data, 0x1A)
        hull_min = read_vector48(data, 0x20)
        hull_max = read_vector48(data, 0x26)
        view_bbmin = read_vector48(data, 0x2C)
        view_bbmax = read_vector48(data, 0x32)
        flags = struct.unpack_from("<I", data, 0x38)[0]

        numbones, boneindex = unpack_8_24(struct.unpack_from("<I", data, 0x3C)[0])
        numbonectrls, bonectrlindex = unpack_8_24(struct.unpack_from("<I", data, 0x40)[0])
        numhitboxsets, hitboxsetindex = unpack_8_24(struct.unpack_from("<I", data, 0x44)[0])
        numlocalanim, numlocalseq = struct.unpack_from("<hh", data, 0x48)
        localanimindex, localseqindex = struct.unpack_from("<ii", data, 0x4C)
        # 0x54 activitylistversion, 0x58 eventsindexed
        numtextures, textureindex = unpack_8_24(struct.unpack_from("<I", data, 0x5C)[0])
        numcdtextures, cdtextureindex = unpack_8_24(struct.unpack_from("<I", data, 0x60)[0])
        numskinref, numskinfamilies = struct.unpack_from("<hh", data, 0x64)
        skinindex = struct.unpack_from("<i", data, 0x68)[0]
        numbodyparts, bodypartindex = unpack_8_24(struct.unpack_from("<I", data, 0x6C)[0])
        numattachments, attachmentindex = unpack_8_24(struct.unpack_from("<I", data, 0x70)[0])
        # 0x74 localnodes, 0x78 localnodenameindex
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
        szanimblocknameindex = struct.unpack_from("<i", data, 0xB4)[0]
        numanimblocks, animblockindex = unpack_8_24(
            struct.unpack_from("<I", data, 0xB8)[0], signed_count=False
        )
        const_dir_dot, root_lod, num_allowed_root_lods, _ = struct.unpack_from("<4B", data, 0xCC)

        hdr = cls(
            version=version,
            checksum=checksum,
            name=read_cstring(data, sznameindex),
            length=length,
            eyeposition=eyeposition,
            illumposition=illumposition,
            hull_min=hull_min,
            hull_max=hull_max,
            view_bbmin=view_bbmin,
            view_bbmax=view_bbmax,
            flags=flags,
            surfaceprop=read_cstring(data, surfacepropindex),
            keyvalues=(
                data[keyvalueindex : keyvalueindex + keyvaluesize]
                .rstrip(b"\x00")
                .decode("latin-1", errors="replace")
                if keyvaluesize > 0 and 0 < keyvalueindex < len(data)
                else ""
            ),
            mass=mass,
            contents=contents,
            animblock_name=read_cstring(data, szanimblocknameindex),
            const_directional_light_dot=const_dir_dot,
            root_lod=root_lod,
            num_allowed_root_lods=num_allowed_root_lods,
        )

        # Bones (0xA0 each)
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
            bflags, proctype, procindex, surfidx, bcontents = struct.unpack_from(
                "<IiiiI", data, off + 0x8C
            )
            hdr.bones.append(
                StudioBone(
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
                    procindex=procindex,
                    surfaceprop=read_rel_cstring(data, off, surfidx),
                    contents=bcontents,
                )
            )

        # Attachments (0x3C each)
        for i in range(max(0, numattachments)):
            off = attachmentindex + i * 0x3C
            szname, aflags, localbone = struct.unpack_from("<iIi", data, off)
            mat = struct.unpack_from("<12f", data, off + 0x0C)
            hdr.attachments.append(
                StudioAttachment(
                    name=read_rel_cstring(data, off, szname),
                    flags=aflags,
                    localbone=localbone,
                    local_matrix=mat,
                )
            )

        # Hitbox sets (0x0C) & hitboxes (0x20)
        for i in range(max(0, numhitboxsets)):
            off = hitboxsetindex + i * 0x0C
            szname, numhb, hbidx = struct.unpack_from("<iii", data, off)
            hbset = StudioHitboxSet(name=read_rel_cstring(data, off, szname))
            for j in range(max(0, numhb)):
                hoff = off + hbidx + j * 0x20
                bone, group = struct.unpack_from("<hh", data, hoff)
                bbmin = struct.unpack_from("<3f", data, hoff + 4)
                bbmax = struct.unpack_from("<3f", data, hoff + 16)
                hnameidx = struct.unpack_from("<i", data, hoff + 28)[0]
                hbset.hitboxes.append(
                    StudioHitbox(
                        bone=bone,
                        group=group,
                        bbmin=bbmin,
                        bbmax=bbmax,
                        name=read_rel_cstring(data, hoff, hnameidx),
                    )
                )
            hdr.hitboxsets.append(hbset)

        # Textures (0x10 each)
        for i in range(max(0, numtextures)):
            off = textureindex + i * 0x10
            szname, tflags, used = struct.unpack_from("<iII", data, off)
            hdr.textures.append(
                StudioTexture(name=read_rel_cstring(data, off, szname), flags=tflags, used=used)
            )

        # CDTextures (4-byte offsets relative to start of file)
        for i in range(max(0, numcdtextures)):
            str_off = struct.unpack_from("<i", data, cdtextureindex + i * 4)[0]
            hdr.cdtextures.append(read_cstring(data, str_off))

        # Skin families
        if numskinref > 0 and numskinfamilies > 0 and skinindex > 0:
            for f in range(numskinfamilies):
                soff = skinindex + f * numskinref * 2
                hdr.skin_families.append(struct.unpack_from(f"<{numskinref}h", data, soff))

        # Bodyparts (0x0C) -> Models (0x2C) -> Meshes (0x40)
        for i in range(max(0, numbodyparts)):
            bpoff = bodypartindex + i * 0x0C
            szname, base, mword = struct.unpack_from("<iiI", data, bpoff)
            nummodels, modelindex = unpack_8_24(mword)
            bp = StudioBodyPart(name=read_rel_cstring(data, bpoff, szname), base=base)
            for m in range(max(0, nummodels)):
                moff = bpoff + modelindex + m * 0x2C
                mnameidx, mtype, bradius, meshindex = struct.unpack_from("<iifi", data, moff)
                nummeshes, numverts = struct.unpack_from("<hh", data, moff + 0x10)
                vertidx, tangidx = struct.unpack_from("<ii", data, moff + 0x14)
                m_numatt, _ = unpack_8_24(struct.unpack_from("<I", data, moff + 0x1C)[0])
                m_numeye, _ = unpack_8_24(struct.unpack_from("<I", data, moff + 0x20)[0])
                model = StudioModel(
                    name=read_rel_cstring(data, moff, mnameidx),
                    type=mtype,
                    boundingradius=bradius,
                    nummeshes=nummeshes,
                    numvertices=numverts,
                    vertexindex=vertidx,
                    tangentsindex=tangidx,
                    numattachments=m_numatt,
                    numeyeballs=m_numeye,
                )
                for k in range(max(0, nummeshes)):
                    koff = moff + meshindex + k * 0x40
                    mat, midx, nv, voff, flexword, mtt, mtp, meshid = struct.unpack_from(
                        "<iiiiIiii", data, koff
                    )
                    nflex, flexidx = unpack_8_24(flexword)
                    center = struct.unpack_from("<3f", data, koff + 0x20)
                    lod_verts = struct.unpack_from("<8h", data, koff + 0x30)
                    model.meshes.append(
                        StudioMesh(
                            material=mat,
                            modelindex=midx,
                            numvertices=nv,
                            vertexoffset=voff,
                            numflexes=nflex,
                            flexindex=flexidx,
                            materialtype=mtt,
                            materialparam=mtp,
                            meshid=meshid,
                            center=center,
                            num_lod_vertexes=lod_verts,
                        )
                    )
                bp.models.append(model)
            hdr.bodyparts.append(bp)

        # Flex descriptions (0x04 each)
        for i in range(max(0, numflexdesc)):
            off = flexdescindex + i * 4
            szidx = struct.unpack_from("<i", data, off)[0]
            hdr.flexdescs.append(read_rel_cstring(data, off, szidx))

        # Flex controllers (0x14 each)
        for i in range(max(0, numflexctrl)):
            off = flexctrlindex + i * 0x14
            tidx, nidx, link, fmin, fmax = struct.unpack_from("<iiiff", data, off)
            hdr.flexcontrollers.append(
                StudioFlexController(
                    type_name=read_rel_cstring(data, off, tidx),
                    name=read_rel_cstring(data, off, nidx),
                    link=link,
                    min_val=fmin,
                    max_val=fmax,
                )
            )

        # Flex rules (0x08 each)
        for i in range(max(0, numflexrules)):
            off = flexruleindex + i * 8
            flex, numops, opindex = struct.unpack_from("<hhi", data, off)
            hdr.flexrules.append(StudioFlexRule(flex=flex, numops=numops, opindex=opindex))

        # IK chains (0x0C each)
        for i in range(max(0, numikchains)):
            off = ikchainindex + i * 0x0C
            nidx, ltype, nlinks, lidx = struct.unpack_from("<ihhi", data, off)
            hdr.ikchains.append(
                StudioIKChain(
                    name=read_rel_cstring(data, off, nidx),
                    linktype=ltype,
                    numlinks=nlinks,
                    linkindex=lidx,
                )
            )

        # IK autoplay locks (0x0C each)
        for i in range(max(0, numiklocks)):
            off = iklockindex + i * 0x0C
            chain, pw, qw = struct.unpack_from("<iff", data, off)
            hdr.iklocks.append(StudioIKLock(chain=chain, pos_weight=pw, local_q_weight=qw))

        # Mouths (0x10 each)
        for i in range(max(0, nummouths)):
            off = mouthindex + i * 0x10
            bone, fdesc = struct.unpack_from("<hh", data, off)
            fwd = struct.unpack_from("<3f", data, off + 4)
            hdr.mouths.append(StudioMouth(bone=bone, flexdesc=fdesc, forward=fwd))

        # Pose parameters (0x14 each)
        for i in range(max(0, numposeparams)):
            off = poseparamindex + i * 0x14
            nidx, pflags, pstart, pend, ploop = struct.unpack_from("<iIfff", data, off)
            hdr.poseparams.append(
                StudioPoseParam(
                    name=read_rel_cstring(data, off, nidx),
                    flags=pflags,
                    start=pstart,
                    end=pend,
                    loop=ploop,
                )
            )

        # Local anim descs (0x20 each)
        for i in range(max(0, numlocalanim)):
            off = localanimindex + i * 0x20
            _baseptr, nidx, fps, aflags, numframes = struct.unpack_from("<iifIi", data, off)
            hdr.local_anims.append(
                StudioAnimDesc(
                    name=read_rel_cstring(data, off, nidx),
                    fps=fps,
                    flags=aflags,
                    numframes=numframes,
                )
            )

        # Local seq descs (0x64 each)
        for i in range(max(0, numlocalseq)):
            off = localseqindex + i * 0x64
            _baseptr, lblidx, actidx, sflags, evword = struct.unpack_from("<iiiII", data, off)
            numevents, _ = unpack_8_24(evword, signed_count=False)
            bbmin = read_vector48(data, off + 0x14)
            bbmax = read_vector48(data, off + 0x1A)
            hdr.local_seqs.append(
                StudioSeqDesc(
                    label=read_rel_cstring(data, off, lblidx),
                    activity_name=read_rel_cstring(data, off, actidx),
                    flags=sflags,
                    numevents=numevents,
                    bbmin=bbmin,
                    bbmax=bbmax,
                )
            )

        # Include models (0x08 each)
        for i in range(max(0, numincludemodels)):
            off = includemodelindex + i * 8
            lidx, nidx = struct.unpack_from("<ii", data, off)
            hdr.includemodels.append(
                StudioModelGroup(
                    label=read_rel_cstring(data, off, lidx),
                    name=read_rel_cstring(data, off, nidx),
                )
            )

        # Anim blocks (0x08 each)
        for i in range(max(0, numanimblocks)):
            off = animblockindex + i * 8
            ds, de = struct.unpack_from("<ii", data, off)
            hdr.animblocks.append(StudioAnimBlock(datastart=ds, dataend=de))

        return hdr
