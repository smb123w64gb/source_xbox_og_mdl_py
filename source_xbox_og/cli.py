"""Command-line interface for inspecting and validating Original Xbox HL2 models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from .ani import AniFile, convert_ani_bytes
from .mdl_convert import _parse_mdl_pc, _parse_mdl_xbox, pc_mdl_to_xbox, xbox_mdl_to_pc
from .mdl_v47 import StudioHdrV47
from .phx import PhxFile, phx_to_phy, phy_to_phx
from .textures import convert_model_materials
from .vpk import VpkFileSystem
from .vtx_convert import pc_vtx_to_xbox, xbox_vtx_to_pc
from .vtx_xbox import XboxVtxFile
from .vvd import VvdFile
from .vvd_convert import pc_vvd_to_xbox, xbox_vvd_to_pc


def cmd_inspect(path: Path) -> int:
    mdl = StudioHdrV47.from_file(path)
    print(f"MDL: {mdl.name} (v{mdl.version}, checksum=0x{mdl.checksum:08X}, {mdl.length} bytes)")
    print(f"  flags=0x{mdl.flags:X}, mass={mdl.mass:.1f}, contents=0x{mdl.contents:X}, surfaceprop={mdl.surfaceprop!r}")
    print(f"  eye={tuple(round(v, 2) for v in mdl.eyeposition)} illum={tuple(round(v, 2) for v in mdl.illumposition)}")
    print(f"  hull={tuple(round(v, 2) for v in mdl.hull_min)} .. {tuple(round(v, 2) for v in mdl.hull_max)}")
    print(
        f"  bones={len(mdl.bones)}, attachments={len(mdl.attachments)}, hitboxsets={len(mdl.hitboxsets)}, "
        f"bodyparts={len(mdl.bodyparts)}, textures={len(mdl.textures)}, cdtextures={mdl.cdtextures}"
    )
    print(
        f"  anims={len(mdl.local_anims)}, seqs={len(mdl.local_seqs)}, flexdesc={len(mdl.flexdescs)}, "
        f"flexctrl={len(mdl.flexcontrollers)}, flexrules={len(mdl.flexrules)}, "
        f"ikchains={len(mdl.ikchains)}, poseparams={len(mdl.poseparams)}, includemodels={len(mdl.includemodels)}"
    )
    for bp in mdl.bodyparts:
        print(f"  BodyPart {bp.name!r} (models={len(bp.models)}):")
        for m in bp.models:
            print(f"    Model {m.name!r}: verts={m.numvertices}, meshes={len(m.meshes)}, eyeballs={m.numeyeballs}")

    vvd_path = path.with_suffix(".vvd")
    if vvd_path.exists():
        vvd = VvdFile.from_file(vvd_path)
        print(
            f"VVD: v{vvd.version} checksum=0x{vvd.checksum:08X} lods={vvd.num_lods} "
            f"slots={vvd.total_vertex_slots} fixups={vvd.num_fixups} tangents={vvd.has_tangents}"
        )

    vtx_path = path.with_suffix(".xbox.vtx")
    if vtx_path.exists():
        vtx = XboxVtxFile.from_file(vtx_path)
        total_strips = sum(
            len(sg.strips)
            for bp in vtx.bodyparts
            for m in bp.models
            for lod in m.lods
            for mesh in lod.meshes
            for sg in mesh.strip_groups
        )
        print(
            f"VTX: v{vtx.version} checksum=0x{vtx.checksum:08X} lods={vtx.num_lods} "
            f"bodyparts={len(vtx.bodyparts)} total_strips={total_strips}"
        )

    ani_path = path.with_suffix(".ani")
    if ani_path.exists():
        ani = AniFile.from_file(ani_path)
        print(f"ANI: v{ani.version} length={ani.length} bytes (xbox={ani.is_xbox}, blocks={len(mdl.animblocks)})")

    phx_path = path.with_suffix(".phx")
    if phx_path.exists():
        phx = PhxFile.from_file(phx_path)
        print(
            f"PHX: solids={phx.solid_count} checksum=0x{phx.checksum:08X} "
            f"kv_solids={len(phx.solids)} constraints={len(phx.constraints)} rules={len(phx.collision_rules)}"
        )
    return 0


def cmd_validate(root: Path) -> int:
    mdl_files = sorted(root.rglob("*.mdl"))
    vvd_files = sorted(root.rglob("*.vvd"))
    vtx_files = sorted(root.rglob("*.xbox.vtx"))
    ani_files = sorted(root.rglob("*.ani"))
    phx_files = sorted(root.rglob("*.phx"))

    mdl_err: List[Tuple[Path, str]] = []
    vvd_err: List[Tuple[Path, str]] = []
    vtx_err: List[Tuple[Path, str]] = []
    ani_err: List[Tuple[Path, str]] = []
    phx_err: List[Tuple[Path, str]] = []
    cross_err: List[Tuple[Path, str]] = []

    for p in mdl_files:
        try:
            mdl = StudioHdrV47.from_file(p)
        except Exception as e:
            mdl_err.append((p, repr(e)))
            continue
        vp = p.with_suffix(".vvd")
        if vp.exists():
            try:
                vvd = VvdFile.from_file(vp)
                if vvd.checksum != mdl.checksum:
                    cross_err.append((p, f"VVD checksum mismatch: mdl=0x{mdl.checksum:08X} vvd=0x{vvd.checksum:08X}"))
            except Exception:
                pass
        xp = p.with_suffix(".xbox.vtx")
        if xp.exists():
            try:
                vtx = XboxVtxFile.from_file(xp)
                if vtx.checksum != mdl.checksum:
                    cross_err.append((p, f"VTX checksum mismatch: mdl=0x{mdl.checksum:08X} vtx=0x{vtx.checksum:08X}"))
                if len(vtx.bodyparts) != len(mdl.bodyparts):
                    cross_err.append((p, f"BodyPart count mismatch: mdl={len(mdl.bodyparts)} vtx={len(vtx.bodyparts)}"))
            except Exception:
                pass

    for p in vvd_files:
        try:
            VvdFile.from_file(p)
        except Exception as e:
            vvd_err.append((p, repr(e)))

    for p in vtx_files:
        try:
            XboxVtxFile.from_file(p)
        except Exception as e:
            vtx_err.append((p, repr(e)))

    for p in ani_files:
        try:
            AniFile.from_file(p)
        except Exception as e:
            ani_err.append((p, repr(e)))

    for p in phx_files:
        try:
            PhxFile.from_file(p)
        except Exception as e:
            phx_err.append((p, repr(e)))

    print(f"MDL v47:   {len(mdl_files) - len(mdl_err)}/{len(mdl_files)} OK ({len(mdl_err)} errors)")
    print(f"VVD v4:    {len(vvd_files) - len(vvd_err)}/{len(vvd_files)} OK ({len(vvd_err)} errors)")
    print(f"VTX xbox:  {len(vtx_files) - len(vtx_err)}/{len(vtx_files)} OK ({len(vtx_err)} errors)")
    print(f"ANI v47:   {len(ani_files) - len(ani_err)}/{len(ani_files)} OK ({len(ani_err)} errors)")
    print(f"PHX xbox:  {len(phx_files) - len(phx_err)}/{len(phx_files)} OK ({len(phx_err)} errors)")
    print(f"Cross-chk: {len(cross_err)} mismatches")

    for label, errs in [
        ("MDL", mdl_err),
        ("VVD", vvd_err),
        ("VTX", vtx_err),
        ("ANI", ani_err),
        ("PHX", phx_err),
        ("CROSS", cross_err),
    ]:
        for p, msg in errs[:10]:
            print(f"  [{label}] {p}: {msg}")

    return 0 if not (mdl_err or vvd_err or vtx_err or ani_err or phx_err or cross_err) else 1


def cmd_vpk_list(sources: List[Path], pattern: str = "models/*.mdl", limit: int = 100) -> int:
    vfs = VpkFileSystem(sources)
    matches = vfs.list_files(pattern)
    print(f"Found {len(matches)} matches for '{pattern}' across {len(vfs.archives)} VPK(s):")
    for m in matches[:limit]:
        print(f"  {m}")
    if len(matches) > limit:
        print(f"  ... ({len(matches) - limit} more; pass --limit to show more)")
    return 0


def cmd_convert(
    src_mdl: Path | str,
    out_dir: Path,
    to_xbox: bool,
    materials_root: Path | None = None,
    materials_out: Path | None = None,
    maretf_path: Path | None = None,
    vpk_sources: List[Path] | None = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    vfs = VpkFileSystem(vpk_sources) if vpk_sources else None

    if vfs is not None:
        rel_str = str(src_mdl).replace("\\", "/").lstrip("/")
        if not vfs.exists(rel_str) and vfs.exists(f"models/{rel_str}"):
            rel_str = f"models/{rel_str}"
        if not vfs.exists(rel_str):
            raise FileNotFoundError(f"Model not found in VPK/game-dir: {rel_str}")
        rel_base = rel_str[:-4] if rel_str.lower().endswith(".mdl") else rel_str
        stem = Path(rel_str).stem

        def _exists(ext: str) -> bool:
            return vfs.exists(f"{rel_base}{ext}")

        def _read(ext: str) -> bytes:
            return vfs.read_bytes(f"{rel_base}{ext}")

        raw_mdl = vfs.read_bytes(rel_str)
    else:
        src_p = Path(src_mdl)
        stem = src_p.stem

        def _exists(ext: str) -> bool:
            return src_p.with_suffix(ext).exists()

        def _read(ext: str) -> bytes:
            return src_p.with_suffix(ext).read_bytes()

        raw_mdl = src_p.read_bytes()

    mdl_ir = _parse_mdl_pc(raw_mdl) if to_xbox else _parse_mdl_xbox(raw_mdl)
    override_animblocks = None
    raw_vvd = _read(".vvd") if _exists(".vvd") else None
    bone_remap: List[int] | None = None

    if to_xbox and len(mdl_ir.bones) > 80:
        from .bone_prune import compute_bone_remap, remap_mdl_ir_bones, remap_vvd_bones

        orig_nb = len(mdl_ir.bones)
        res = compute_bone_remap(mdl_ir, raw_vvd, max_bones=80)
        if res is not None:
            bone_remap, kept = res
            remap_mdl_ir_bones(mdl_ir, bone_remap, kept)
            if raw_vvd is not None:
                raw_vvd = remap_vvd_bones(raw_vvd, bone_remap)
            print(f"Pruned bones: {orig_nb} -> {len(mdl_ir.bones)} (Xbox MAXSTUDIOBONES=80)")

    if _exists(".ani"):
        raw_ani = _read(".ani")
        out_ani, override_animblocks = convert_ani_bytes(raw_ani, mdl_ir.animblocks, to_xbox=to_xbox)
        dst_ani = out_dir / f"{stem}.ani"
        dst_ani.write_bytes(out_ani)
        print(f"Wrote {dst_ani} ({len(raw_ani)} -> {len(out_ani)} bytes)")

    out_mdl = (
        pc_mdl_to_xbox(raw_mdl, override_animblocks=override_animblocks, override_ir=mdl_ir if bone_remap else None)
        if to_xbox
        else xbox_mdl_to_pc(raw_mdl, override_animblocks=override_animblocks)
    )
    dst_mdl = out_dir / f"{stem}.mdl"
    dst_mdl.write_bytes(out_mdl)
    print(f"Wrote {dst_mdl} ({len(raw_mdl)} -> {len(out_mdl)} bytes)")

    if raw_vvd is not None:
        out_vvd = pc_vvd_to_xbox(raw_vvd) if to_xbox else xbox_vvd_to_pc(raw_vvd)
        dst_vvd = out_dir / f"{stem}.vvd"
        dst_vvd.write_bytes(out_vvd)
        print(f"Wrote {dst_vvd} ({len(raw_vvd)} -> {len(out_vvd)} bytes)")

    if to_xbox:
        vtx_ext = next((ext for ext in (".dx80.vtx", ".dx90.vtx", ".sw.vtx") if _exists(ext)), None)
        if vtx_ext:
            raw_vtx = _read(vtx_ext)
            out_vtx = pc_vtx_to_xbox(raw_vtx, bone_remap=bone_remap)
            dst_vtx = out_dir / f"{stem}.xbox.vtx"
            dst_vtx.write_bytes(out_vtx)
            print(f"Wrote {dst_vtx} ({len(raw_vtx)} -> {len(out_vtx)} bytes)")
        if _exists(".phy"):
            raw_phy = _read(".phy")
            out_phx = phy_to_phx(raw_phy)
            dst_phx = out_dir / f"{stem}.phx"
            dst_phx.write_bytes(out_phx)
            print(f"Wrote {dst_phx} ({len(raw_phy)} -> {len(out_phx)} bytes)")
    else:
        if _exists(".xbox.vtx"):
            raw_vtx = _read(".xbox.vtx")
            out_vtx = xbox_vtx_to_pc(raw_vtx)
            for ext in (".dx80.vtx", ".dx90.vtx"):
                dst_vtx = out_dir / f"{stem}{ext}"
                dst_vtx.write_bytes(out_vtx)
                print(f"Wrote {dst_vtx} ({len(raw_vtx)} -> {len(out_vtx)} bytes)")
        if _exists(".phx"):
            raw_phx = _read(".phx")
            out_phy = phx_to_phy(raw_phx)
            dst_phy = out_dir / f"{stem}.phy"
            dst_phy.write_bytes(out_phy)
            print(f"Wrote {dst_phy} ({len(raw_phx)} -> {len(out_phy)} bytes)")

    if materials_root is not None or (vfs is not None and materials_out is not None):
        dst_mat = materials_out if materials_out is not None else (out_dir / "materials")
        n_vmt, n_tex = convert_model_materials(
            [t.name for t in mdl_ir.textures],
            mdl_ir.cdtextures,
            materials_root,
            dst_mat,
            to_xbox=to_xbox,
            maretf_path=maretf_path,
            vpk_fs=vfs,
        )
        print(f"Materials: converted {n_vmt} .vmt and {n_tex} textures via MareTF -> {dst_mat}")
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="source-xbox-og", description="HL2 Original Xbox model toolkit")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect a single Xbox .mdl (and paired .vvd / .xbox.vtx)")
    p_ins.add_argument("path", type=Path)

    p_val = sub.add_parser("validate", help="Batch-validate all .mdl/.vvd/.xbox.vtx files in a directory")
    p_val.add_argument("root", type=Path)

    p_x2p = sub.add_parser("xbox2pc", help="Convert an Xbox v47 model bundle (.mdl/.vvd/.xbox.vtx/.ani/.phx) to PC v44")
    p_x2p.add_argument("mdl", type=Path)
    p_x2p.add_argument("-o", "--out-dir", type=Path, required=True)
    p_x2p.add_argument("--materials-root", type=Path, default=None, help="Source Xbox materials/ root to convert .vmt/.xtf")
    p_x2p.add_argument("--materials-out", type=Path, default=None, help="Output PC materials/ root (default: <out-dir>/materials)")
    p_x2p.add_argument("--maretf", type=Path, default=None, help="Path to maretf.exe (or set MARETF_PATH env var)")

    p_p2x = sub.add_parser("pc2xbox", help="Convert a PC v44-v48 model bundle (.mdl/.vvd/.dx80.vtx/.ani/.phy) to Xbox v47")
    p_p2x.add_argument("mdl", type=str, help="Path to loose .mdl, or relative VPK path (e.g. models/buildables/sentry1.mdl) when using --vpk")
    p_p2x.add_argument("-o", "--out-dir", type=Path, required=True)
    p_p2x.add_argument("--vpk", type=Path, action="append", default=None, help="Game directory (auto-mounts *_dir.vpk) or explicit *_dir.vpk file (repeatable)")
    p_p2x.add_argument("--materials-root", type=Path, default=None, help="Source PC materials/ root to convert .vmt/.vtf")
    p_p2x.add_argument("--materials-out", type=Path, default=None, help="Output Xbox materials/ root (default: <out-dir>/materials)")
    p_p2x.add_argument("--maretf", type=Path, default=None, help="Path to maretf.exe (or set MARETF_PATH env var)")

    p_vl = sub.add_parser("vpk-list", help="List files inside a Steam game dir's *_dir.vpk archives")
    p_vl.add_argument("source", type=Path, nargs="+", help="Game directory or *_dir.vpk file(s)")
    p_vl.add_argument("-p", "--pattern", default="models/*.mdl", help="Glob filter (default: models/*.mdl)")
    p_vl.add_argument("--limit", type=int, default=100)

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args.path)
    if args.cmd == "validate":
        return cmd_validate(args.root)
    if args.cmd == "vpk-list":
        return cmd_vpk_list(args.source, pattern=args.pattern, limit=args.limit)
    if args.cmd == "xbox2pc":
        return cmd_convert(args.mdl, args.out_dir, to_xbox=False, materials_root=args.materials_root, materials_out=args.materials_out, maretf_path=args.maretf)
    return cmd_convert(args.mdl, args.out_dir, to_xbox=True, materials_root=args.materials_root, materials_out=args.materials_out, maretf_path=args.maretf, vpk_sources=args.vpk)
