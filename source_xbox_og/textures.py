"""MareTF integration for converting Source PC .vtf <-> Original Xbox .xtf textures and .vmt materials."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Iterable, List, Set, Tuple

DEFAULT_MARETF_PATHS = (
    Path(r"C:\Program Files\MareTF\maretf.exe"),
    Path(r"C:\Program Files (x86)\MareTF\maretf.exe"),
)

# Material texture keys that reference VTF/XTF files
_VMT_TEX_KEYS = (
    "$basetexture",
    "$basetexture2",
    "$bumpmap",
    "$bumpmap2",
    "$normalmap",
    "$envmapmask",
    "$selfillummask",
    "$detail",
    "$iris",
    "$corneatexture",
    "$refracttinttexture",
    "$dudvmap",
)

# Orange Box / Source 2007+ shader parameters unsupported by Xbox 2005 shaders
_XBOX_STRIP_VMT_KEYS = (
    "$phong",
    "$phongexponent",
    "$phongexponenttexture",
    "$phongboost",
    "$phongfresnelranges",
    "$phongalbedotint",
    "$phongtint",
    "$rimlight",
    "$rimlightexponent",
    "$rimlightboost",
    "$selfillumfresnel",
    "$selfillumfresnelminmaxexp",
    "$selfillumtint",
    "$ambientocclusion",
    "$lightwarptexture",
    "$cloakpassenabled",
)


def find_maretf(explicit_path: str | Path | None = None) -> Path:
    """Locate maretf.exe via explicit arg, MARETF_PATH env var, PATH, or default install dir."""
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_p = os.environ.get("MARETF_PATH")
    if env_p:
        candidates.append(Path(env_p))
    which = shutil.which("maretf")
    if which:
        candidates.append(Path(which))
    candidates.extend(DEFAULT_MARETF_PATHS)

    for c in candidates:
        if c.is_dir():
            c = c / "maretf.exe"
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not find maretf.exe. Set the MARETF_PATH environment variable or pass --maretf <path>."
    )


def convert_texture_with_maretf(
    src_tex: str | Path,
    dst_tex: str | Path,
    to_xbox: bool,
    maretf_path: str | Path | None = None,
) -> None:
    """Convert a single .vtf -> .xtf (to_xbox=True) or .xtf -> .vtf (to_xbox=False) using MareTF."""
    exe = find_maretf(maretf_path)
    src_p = Path(src_tex)
    dst_p = Path(dst_tex)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [str(exe), "edit", str(src_p), "-o", str(dst_p), "--yes", "--no-pretty-formatting"]
    if to_xbox:
        cmd.extend(["--set-platform", "XBOX"])
    else:
        cmd.extend(["--set-platform", "PC", "--set-version", "7.2"])

    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not dst_p.exists():
        raise RuntimeError(
            f"MareTF failed (code={res.returncode}) converting {src_p} -> {dst_p}:\n{res.stdout}\n{res.stderr}"
        )


def sanitize_vmt_for_xbox(vmt_text: str) -> str:
    """Strip Orange Box / Source 2007+ shader parameters that Original Xbox HL2 does not support."""
    out_lines: List[str] = []
    for line in vmt_text.splitlines():
        stripped = line.strip().lower()
        skip = False
        for key in _XBOX_STRIP_VMT_KEYS:
            if stripped.startswith(key) or stripped.startswith(f'"{key}"'):
                skip = True
                break
        if not skip:
            out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def extract_vmt_texture_refs(vmt_text: str) -> List[str]:
    """Return normalized relative texture paths (without extension) referenced by a .vmt."""
    refs: List[str] = []
    seen: Set[str] = set()
    for line in vmt_text.splitlines():
        # Strip // comments
        code = line.split("//", 1)[0]
        m = re.match(r'^\s*"?(\$[a-zA-Z0-9_]+)"?\s+"?([^"\s]+)"?', code)
        if not m:
            continue
        key = m.group(1).lower()
        val = m.group(2).strip().replace("\\", "/").lstrip("/")
        if key in _VMT_TEX_KEYS and val and val.lower() not in ("env_cubemap",):
            for ext in (".vtf", ".xtf"):
                if val.lower().endswith(ext):
                    val = val[: -len(ext)]
            if val.lower() not in seen:
                seen.add(val.lower())
                refs.append(val)
    return refs


def convert_model_materials(
    textures: Iterable[str],
    cdtextures: Iterable[str],
    src_materials_root: str | Path,
    dst_materials_root: str | Path,
    to_xbox: bool,
    maretf_path: str | Path | None = None,
) -> Tuple[int, int]:
    """Copy/sanitize .vmt files and convert all referenced .vtf <-> .xtf textures via MareTF.

    Returns (vmt_count, tex_count).
    """
    src_root = Path(src_materials_root)
    dst_root = Path(dst_materials_root)
    cd_list = [c.replace("\\", "/").strip("/") for c in cdtextures] or [""]
    src_ext = ".vtf" if to_xbox else ".xtf"
    dst_ext = ".xtf" if to_xbox else ".vtf"

    vmt_count = 0
    tex_done: Set[str] = set()

    for tex_name in textures:
        tex_clean = tex_name.replace("\\", "/").strip("/")
        if not tex_clean:
            continue
        found_rel: Path | None = None
        for cd in cd_list:
            rel = Path(cd) / f"{tex_clean}.vmt" if cd else Path(f"{tex_clean}.vmt")
            if (src_root / rel).is_file():
                found_rel = rel
                break
        if found_rel is None:
            continue

        vmt_raw = (src_root / found_rel).read_text(encoding="latin-1", errors="replace")
        vmt_out = sanitize_vmt_for_xbox(vmt_raw) if to_xbox else vmt_raw
        dst_vmt = dst_root / found_rel
        dst_vmt.parent.mkdir(parents=True, exist_ok=True)
        dst_vmt.write_text(vmt_out, encoding="latin-1")
        vmt_count += 1

        for ref in extract_vmt_texture_refs(vmt_out):
            key = ref.lower()
            if key in tex_done:
                continue
            src_t = src_root / f"{ref}{src_ext}"
            if not src_t.is_file():
                continue
            dst_t = dst_root / f"{ref}{dst_ext}"
            convert_texture_with_maretf(src_t, dst_t, to_xbox=to_xbox, maretf_path=maretf_path)
            tex_done.add(key)

    return vmt_count, len(tex_done)
