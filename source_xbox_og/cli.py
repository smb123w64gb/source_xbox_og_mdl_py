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


def cmd_convert(
    src_mdl: Path,
    out_dir: Path,
    to_xbox: bool,
    materials_root: Path | None = None,
    materials_out: Path | None = None,
    maretf_path: Path | None = None,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src_mdl.stem

    raw_mdl = src_mdl.read_bytes()
    mdl_ir = _parse_mdl_pc(raw_mdl) if to_xbox else _parse_mdl_xbox(raw_mdl)
    override_animblocks = None

    src_ani = src_mdl.with_suffix(".ani")
    if src_ani.exists():
        raw_ani = src_ani.read_bytes()
        out_ani, override_animblocks = convert_ani_bytes(raw_ani, mdl_ir.animblocks, to_xbox=to_xbox)
        dst_ani = out_dir / f"{stem}.ani"
        dst_ani.write_bytes(out_ani)
        print(f"Wrote {dst_ani} ({len(raw_ani)} -> {len(out_ani)} bytes)")

    out_mdl = (
        pc_mdl_to_xbox(raw_mdl, override_animblocks=override_animblocks)
        if to_xbox
        else xbox_mdl_to_pc(raw_mdl, override_animblocks=override_animblocks)
    )
    dst_mdl = out_dir / f"{stem}.mdl"
    dst_mdl.write_bytes(out_mdl)
    print(f"Wrote {dst_mdl} ({len(raw_mdl)} -> {len(out_mdl)} bytes)")

    src_vvd = src_mdl.with_suffix(".vvd")
    if src_vvd.exists():
        raw_vvd = src_vvd.read_bytes()
        out_vvd = pc_vvd_to_xbox(raw_vvd) if to_xbox else xbox_vvd_to_pc(raw_vvd)
        dst_vvd = out_dir / f"{stem}.vvd"
        dst_vvd.write_bytes(out_vvd)
        print(f"Wrote {dst_vvd} ({len(raw_vvd)} -> {len(out_vvd)} bytes)")

    if to_xbox:
        src_vtx = next(
            (src_mdl.with_suffix(ext) for ext in (".dx80.vtx", ".dx90.vtx", ".sw.vtx") if src_mdl.with_suffix(ext).exists()),
            None,
        )
        if src_vtx:
            raw_vtx = src_vtx.read_bytes()
            out_vtx = pc_vtx_to_xbox(raw_vtx)
            dst_vtx = out_dir / f"{stem}.xbox.vtx"
            dst_vtx.write_bytes(out_vtx)
            print(f"Wrote {dst_vtx} ({len(raw_vtx)} -> {len(out_vtx)} bytes)")
        src_phy = src_mdl.with_suffix(".phy")
        if src_phy.exists():
            raw_phy = src_phy.read_bytes()
            out_phx = phy_to_phx(raw_phy)
            dst_phx = out_dir / f"{stem}.phx"
            dst_phx.write_bytes(out_phx)
            print(f"Wrote {dst_phx} ({len(raw_phy)} -> {len(out_phx)} bytes)")
    else:
        src_vtx = src_mdl.with_suffix(".xbox.vtx")
        if src_vtx.exists():
            raw_vtx = src_vtx.read_bytes()
            out_vtx = xbox_vtx_to_pc(raw_vtx)
            for ext in (".dx80.vtx", ".dx90.vtx"):
                dst_vtx = out_dir / f"{stem}{ext}"
                dst_vtx.write_bytes(out_vtx)
                print(f"Wrote {dst_vtx} ({len(raw_vtx)} -> {len(out_vtx)} bytes)")
        src_phx = src_mdl.with_suffix(".phx")
        if src_phx.exists():
            raw_phx = src_phx.read_bytes()
            out_phy = phx_to_phy(raw_phx)
            dst_phy = out_dir / f"{stem}.phy"
            dst_phy.write_bytes(out_phy)
            print(f"Wrote {dst_phy} ({len(raw_phx)} -> {len(out_phy)} bytes)")

    if materials_root is not None:
        dst_mat = materials_out if materials_out is not None else (out_dir / "materials")
        n_vmt, n_tex = convert_model_materials(
            [t.name for t in mdl_ir.textures],
            mdl_ir.cdtextures,
            materials_root,
            dst_mat,
            to_xbox=to_xbox,
            maretf_path=maretf_path,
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
    p_p2x.add_argument("mdl", type=Path)
    p_p2x.add_argument("-o", "--out-dir", type=Path, required=True)
    p_p2x.add_argument("--materials-root", type=Path, default=None, help="Source PC materials/ root to convert .vmt/.vtf")
    p_p2x.add_argument("--materials-out", type=Path, default=None, help="Output Xbox materials/ root (default: <out-dir>/materials)")
    p_p2x.add_argument("--maretf", type=Path, default=None, help="Path to maretf.exe (or set MARETF_PATH env var)")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        return cmd_inspect(args.path)
    if args.cmd == "validate":
        return cmd_validate(args.root)
    if args.cmd == "xbox2pc":
        return cmd_convert(args.mdl, args.out_dir, to_xbox=False, materials_root=args.materials_root, materials_out=args.materials_out, maretf_path=args.maretf)
    return cmd_convert(args.mdl, args.out_dir, to_xbox=True, materials_root=args.materials_root, materials_out=args.materials_out, maretf_path=args.maretf)
