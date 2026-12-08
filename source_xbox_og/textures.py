"""MareTF integration for converting Source PC .vtf <-> Original Xbox .xtf textures and .vmt materials."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, List, Set, Tuple

if TYPE_CHECKING:
    from .vpk import VpkFileSystem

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

# Newer Source shaders that Original Xbox HL2 (2005) does not implement
_XBOX_SHADER_REMAP = {
    "character": "VertexLitGeneric",
    "customweapon": "VertexLitGeneric",
    "eyerefract": "Eyes",
}

# Orange Box / Source 2007+ / CS:GO shader parameters unsupported by Xbox 2005 shaders
_XBOX_STRIP_VMT_KEYS = (
    "$phong",
    "$phongexponent",
    "$phongexponenttexture",
    "$phongboost",
    "$phongfresnelranges",
    "$phongalbedotint",
    "$phongalbedoboost",
    "$phongtint",
    "$phongwarptexture",
    "$rimlight",
    "$rimlightexponent",
    "$rimlightboost",
    "$rimlightalbedo",
    "$rimlighttint",
    "$rimmask",
    "$fakerimtint",
    "$fakerimboost",
    "$selfillumfresnel",
    "$selfillumfresnelminmaxexp",
    "$selfillumtint",
    "$ambientocclusion",
    "$ambientreflectionboost",
    "$lightwarptexture",
    "$cloakpassenabled",
    "$masks1",
    "$masks2",
    "$fresnelrangestexture",
    "$warpindex",
    "$shadowsaturation",
    "$shadowsaturationbounds",
    "$shadowcontrast",
    "$shadowtint",
    "$shadowrimboost",
    "$envmaplightscale",
    "$basealphaenvmask",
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
    """Remap unsupported Source 2007+/CS:GO shaders and strip unsupported parameters for Xbox 2005 HL2."""
    # In 2005 Source, $basealphaenvmapmask / CS:GO $basealphaenvmask is ignored when $bumpmap
    # is present, turning the surface into 100% unmasked chrome. Strip $envmap in that case.
    lower_text = vmt_text.lower()
    has_bump = "$bumpmap" in lower_text or "$normalmap" in lower_text
    has_base_mask = "$basealphaenvmapmask" in lower_text or "$basealphaenvmask" in lower_text
    has_norm_mask = "$normalmapalphaenvmapmask" in lower_text
    strip_unmasked_envmap = has_bump and has_base_mask and not has_norm_mask

    out_lines: List[str] = []
    shader_seen = False
    for line in vmt_text.splitlines():
        code = line.split("//", 1)[0].strip()
        if not shader_seen and code:
            shader_seen = True
            unquoted = code.strip('"').strip().lower()
            if unquoted in _XBOX_SHADER_REMAP:
                out_lines.append(f'"{_XBOX_SHADER_REMAP[unquoted]}"')
                continue
        stripped = code.lower()
        skip = False
        for key in _XBOX_STRIP_VMT_KEYS:
            if stripped.startswith(key) or stripped.startswith(f'"{key}"'):
                skip = True
                break
        if not skip and strip_unmasked_envmap:
            for key in ("$envmap", "$basealphaenvmapmask"):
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
    src_materials_root: str | Path | None,
    dst_materials_root: str | Path,
    to_xbox: bool,
    maretf_path: str | Path | None = None,
    vpk_fs: "VpkFileSystem | None" = None,
) -> Tuple[int, int]:
    """Copy/sanitize .vmt files and convert all referenced .vtf <-> .xtf textures via MareTF.

    Supports reading from a loose ``src_materials_root`` directory and/or a mounted
    ``VpkFileSystem`` (without extracting VPKs).

    Returns (vmt_count, tex_count).
    """
    src_root = Path(src_materials_root) if src_materials_root is not None else None
    dst_root = Path(dst_materials_root)
    cd_list = [c.replace("\\", "/").strip("/") for c in cdtextures] or [""]
    src_ext = ".vtf" if to_xbox else ".xtf"
    dst_ext = ".xtf" if to_xbox else ".vtf"

    vmt_count = 0
    tex_done: Set[str] = set()

    def _read_mat_bytes(rel_posix: str) -> bytes | None:
        if src_root is not None:
            cand = src_root / rel_posix
            if cand.is_file():
                return cand.read_bytes()
        if vpk_fs is not None:
            vpk_rel = f"materials/{rel_posix.lstrip('/')}"
            if vpk_fs.exists(vpk_rel):
                return vpk_fs.read_bytes(vpk_rel)
        return None

    with tempfile.TemporaryDirectory(prefix="source_xbox_og_vpk_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for tex_name in textures:
            tex_clean = tex_name.replace("\\", "/").strip("/")
            if not tex_clean:
                continue
            found_rel: str | None = None
            vmt_bytes: bytes | None = None
            for cd in cd_list:
                rel = f"{cd}/{tex_clean}.vmt" if cd else f"{tex_clean}.vmt"
                data = _read_mat_bytes(rel)
                if data is not None:
                    found_rel = rel
                    vmt_bytes = data
                    break
            if found_rel is None or vmt_bytes is None:
                continue

            vmt_raw = vmt_bytes.decode("latin-1", errors="replace")
            vmt_out = sanitize_vmt_for_xbox(vmt_raw) if to_xbox else vmt_raw
            dst_vmt = dst_root / found_rel
            dst_vmt.parent.mkdir(parents=True, exist_ok=True)
            dst_vmt.write_text(vmt_out, encoding="latin-1")
            vmt_count += 1

            for ref in extract_vmt_texture_refs(vmt_out):
                key = ref.lower()
                if key in tex_done:
                    continue
                src_path: Path | None = None
                if src_root is not None and (src_root / f"{ref}{src_ext}").is_file():
                    src_path = src_root / f"{ref}{src_ext}"
                elif vpk_fs is not None and vpk_fs.exists(f"materials/{ref}{src_ext}"):
                    tmp_t = tmp_root / f"{ref}{src_ext}"
                    tmp_t.parent.mkdir(parents=True, exist_ok=True)
                    tmp_t.write_bytes(vpk_fs.read_bytes(f"materials/{ref}{src_ext}"))
                    src_path = tmp_t
                if src_path is None:
                    continue
                dst_t = dst_root / f"{ref}{dst_ext}"
                convert_texture_with_maretf(src_path, dst_t, to_xbox=to_xbox, maretf_path=maretf_path)
                tex_done.add(key)

    return vmt_count, len(tex_done)
