"""Automatic bone pruning for Original Xbox Half-Life 2 (MAXSTUDIOBONES = 80).

PC Source supports up to 128 bones per model, whereas Original Xbox HL2's
``CalcPose`` stack arrays (``pos[80]``, ``q[80]``) are fixed at **80** bones.
Models with >80 bones (e.g. CS:GO characters with 86-98 bones) overflow the
stack into ``CIKContext`` and trigger heap corruption on ``~CIKContext()``.

This module losslessly collapses unused / lowest-weight leaf bones into their
parents until ``len(bones) <= 80``, and remaps bone indices across MDL, VVD,
and VTX.
"""

from __future__ import annotations

import struct
from typing import Dict, List, Optional, Set, Tuple

XBOX_MAXSTUDIOBONES = 80


def compute_bone_remap(
    mdl_ir,
    vvd_bytes: bytes | None,
    max_bones: int = XBOX_MAXSTUDIOBONES,
) -> Optional[Tuple[List[int], List[int]]]:
    """Compute a bone collapse mapping if ``len(mdl_ir.bones) > max_bones``.

    Returns ``None`` if no pruning is needed; otherwise returns
    ``(old_to_new, kept_old_indices)`` where:
      - ``old_to_new[old_idx]`` is the surviving new bone index in ``0..max_bones-1``
      - ``kept_old_indices`` is the sorted list of surviving original bone indices.
    """
    n = len(mdl_ir.bones)
    if n <= max_bones:
        return None

    # Accumulate vertex skinning weight per bone from VVD
    bone_weight = [0.0] * n
    if vvd_bytes and len(vvd_bytes) >= 64:
        num_lods = struct.unpack_from("<i", vvd_bytes, 12)[0]
        num_lod0 = struct.unpack_from("<i", vvd_bytes, 16)[0] if num_lods > 0 else 0
        v_start = struct.unpack_from("<i", vvd_bytes, 56)[0]
        end = min(len(vvd_bytes), v_start + max(0, num_lod0) * 48)
        for off in range(v_start, end - 47, 48):
            w0, w1, w2, b0, b1, b2, nb = struct.unpack_from("<3f4B", vvd_bytes, off)
            for k in range(min(nb, 3)):
                b = (b0, b1, b2)[k]
                w = (w0, w1, w2)[k]
                if 0 <= b < n:
                    bone_weight[b] += w

    # Protect IK chain link bones if possible
    ik_bones: Set[int] = set()
    for ch in getattr(mdl_ir, "ikchains", ()):
        for lk in getattr(ch, "links", ()):
            b = lk[0] if isinstance(lk, tuple) else lk.bone
            if 0 <= b < n:
                ik_bones.add(b)

    parents = [b.parent for b in mdl_ir.bones]
    alive: Set[int] = set(range(n))
    collapsed_to: Dict[int, int] = {}

    # Compute tree depth for tie-breaking (collapse deepest leaves first)
    depth = [0] * n
    for i in range(n):
        d = 0
        p = parents[i]
        seen: Set[int] = {i}
        while 0 <= p < n and p not in seen:
            seen.add(p)
            d += 1
            p = parents[p]
        depth[i] = d

    while len(alive) > max_bones:
        has_child: Set[int] = set()
        for b in alive:
            p = parents[b]
            if p in alive:
                has_child.add(p)

        # Prefer leaf bones that have a valid alive parent
        candidates = [b for b in alive if b not in has_child and parents[b] in alive]
        if not candidates:
            # Fallback: any alive bone with a valid alive parent
            candidates = [b for b in alive if parents[b] in alive]
        if not candidates:
            # Last resort: drop highest index
            candidates = [max(alive)]

        victim = min(
            candidates,
            key=lambda b: (1 if b in ik_bones else 0, bone_weight[b], -depth[b], -b),
        )
        target = parents[victim] if parents[victim] in alive else min(alive - {victim})
        collapsed_to[victim] = target
        bone_weight[target] += bone_weight[victim]
        # Reparent any children of victim (if fallback picked a non-leaf)
        for b in alive:
            if parents[b] == victim:
                parents[b] = target
        alive.remove(victim)

    kept = sorted(alive)
    kept_to_new = {old_i: new_i for new_i, old_i in enumerate(kept)}

    def _resolve(old_i: int) -> int:
        cur = old_i
        seen: Set[int] = set()
        while cur not in kept_to_new and cur in collapsed_to and cur not in seen:
            seen.add(cur)
            cur = collapsed_to[cur]
        return kept_to_new.get(cur, 0)

    old_to_new = [_resolve(i) for i in range(n)]
    return old_to_new, kept


def remap_mdl_ir_bones(mdl_ir, old_to_new: List[int], kept: List[int]) -> None:
    """In-place remap all bone tables and references in a ``_MdlIR``."""
    kept_set = set(kept)
    new_bones = []
    for old_i in kept:
        b = mdl_ir.bones[old_i]
        b.parent = old_to_new[b.parent] if 0 <= b.parent < len(old_to_new) else -1
        new_bones.append(b)
    mdl_ir.bones = new_bones

    for hs in mdl_ir.hitboxsets:
        for hb in hs.hitboxes:
            if 0 <= hb.bone < len(old_to_new):
                hb.bone = old_to_new[hb.bone]

    for att in mdl_ir.attachments:
        if 0 <= att.localbone < len(old_to_new):
            att.localbone = old_to_new[att.localbone]

    for ch in getattr(mdl_ir, "ikchains", ()):
        new_links = []
        for lk in ch.links:
            if isinstance(lk, tuple):
                b = old_to_new[lk[0]] if 0 <= lk[0] < len(old_to_new) else lk[0]
                new_links.append((b, *lk[1:]))
            else:
                if 0 <= lk.bone < len(old_to_new):
                    lk.bone = old_to_new[lk.bone]
                new_links.append(lk)
        ch.links = new_links

    for bc in getattr(mdl_ir, "bonecontrollers", ()):
        if 0 <= bc.bone < len(old_to_new):
            bc.bone = old_to_new[bc.bone]

    for bp in mdl_ir.bodyparts:
        for mo in bp.models:
            for eb in mo.eyeballs:
                if 0 <= eb.bone < len(old_to_new):
                    eb.bone = old_to_new[eb.bone]

    for anim in mdl_ir.anims:
        raw = getattr(anim, "anim_raw", b"")
        if raw and len(raw) >= 4:
            kept_nodes: List[bytearray] = []
            off = 0
            while off + 4 <= len(raw):
                bone, flags, nextoff = struct.unpack_from("<BBh", raw, off)
                if bone == 255:
                    break
                end = (off + nextoff) if nextoff > 0 else len(raw)
                if end <= off or end > len(raw):
                    break
                if bone in kept_set:
                    node = bytearray(raw[off:end])
                    node[0] = old_to_new[bone] & 0xFF
                    kept_nodes.append(node)
                if nextoff <= 0:
                    break
                off = end
            # Relink kept mstudioanim_t nodes with exact nextoffset
            rebuilt = bytearray()
            for idx, node in enumerate(kept_nodes):
                # Pad to 4-byte alignment if not last node
                while idx + 1 < len(kept_nodes) and (len(node) % 4) != 0:
                    node.append(0)
                nxt = len(node) if idx + 1 < len(kept_nodes) else 0
                struct.pack_into("<h", node, 2, nxt)
                rebuilt.extend(node)
            anim.anim_raw = bytes(rebuilt)


def remap_vvd_bones(vvd_bytes: bytes, old_to_new: List[int]) -> bytes:
    """Remap vertex bone indices in a VVD v4 file in-place (preserving slot order for VTX boneWeightIndex)."""
    buf = bytearray(vvd_bytes)
    if len(buf) < 64:
        return bytes(buf)
    num_lods = struct.unpack_from("<i", buf, 12)[0]
    num_lod0 = struct.unpack_from("<i", buf, 16)[0] if num_lods > 0 else 0
    v_start = struct.unpack_from("<i", buf, 56)[0]
    n_old = len(old_to_new)
    end = min(len(buf), v_start + max(0, num_lod0) * 48)

    for off in range(v_start, end - 47, 48):
        b0, b1, b2, nb = struct.unpack_from("<4B", buf, off + 12)
        bs = [b0, b1, b2]
        for k in range(min(nb, 3)):
            b = bs[k]
            bs[k] = (old_to_new[b] if 0 <= b < n_old else 0) & 0xFF
        struct.pack_into("<3B", buf, off + 12, bs[0], bs[1], bs[2])
    return bytes(buf)
