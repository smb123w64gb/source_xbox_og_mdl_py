"""Pure-stdlib Valve VPK (v1 & v2) archive reader and unified asset filesystem.

Allows reading .mdl/.vvd/.vtx/.phy/.ani/.vmt/.vtf directly from Steam game
directories (e.g. ``tf/``, ``portal/``, ``hl2/``) without extracting VPKs.
"""

from __future__ import annotations

import fnmatch
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

VPK_SIGNATURE = 0x55AA1234


@dataclass(slots=True)
class VpkEntry:
    crc: int
    preload_bytes: int
    archive_index: int
    entry_offset: int
    entry_length: int
    preload_offset: int


class VpkArchive:
    """Read-only parser for a single Valve VPK v1/v2 ``*_dir.vpk`` (or single-file ``.vpk``)."""

    def __init__(self, dir_vpk_path: str | Path) -> None:
        self.path = Path(dir_vpk_path)
        self.version = 0
        self.tree_size = 0
        self.data_offset = 0
        self.entries: Dict[str, VpkEntry] = {}
        self._prefix = self._compute_prefix(self.path)
        self._parse_directory()

    @staticmethod
    def _compute_prefix(path: Path) -> str:
        name = path.name
        lower = name.lower()
        if lower.endswith("_dir.vpk"):
            return str(path.with_name(name[:-8]))
        if lower.endswith(".vpk"):
            return str(path.with_name(name[:-4]))
        return str(path)

    def _parse_directory(self) -> None:
        raw = self.path.read_bytes()
        if len(raw) < 12:
            raise ValueError(f"VPK too small: {self.path}")
        sig, ver, tree_size = struct.unpack_from("<3I", raw, 0)
        if sig != VPK_SIGNATURE:
            raise ValueError(f"Invalid VPK signature {sig:#x} in {self.path}")
        if ver == 1:
            hdr_size = 12
        elif ver == 2:
            if len(raw) < 28:
                raise ValueError(f"Truncated VPK v2 header: {self.path}")
            hdr_size = 28
        else:
            raise ValueError(f"Unsupported VPK version {ver} in {self.path}")

        self.version = ver
        self.tree_size = tree_size
        self.data_offset = hdr_size + tree_size

        pos = hdr_size
        end = hdr_size + tree_size
        entries = self.entries

        def _read_cstr() -> str:
            nonlocal pos
            nul = raw.find(b"\x00", pos, end)
            if nul < 0:
                pos = end
                return ""
            s = raw[pos:nul].decode("latin-1")
            pos = nul + 1
            return s

        while pos < end:
            ext = _read_cstr()
            if not ext:
                break
            while pos < end:
                folder = _read_cstr()
                if not folder:
                    break
                folder_clean = "" if folder == " " else folder.strip("/\\")
                while pos < end:
                    fname = _read_cstr()
                    if not fname:
                        break
                    if pos + 18 > end:
                        raise ValueError(f"Truncated VPK entry in {self.path}")
                    crc, preload_bytes, archive_idx, entry_off, entry_len, term = struct.unpack_from(
                        "<IHHIIH", raw, pos
                    )
                    pos += 18
                    if term != 0xFFFF:
                        raise ValueError(f"Bad VPK entry terminator {term:#x} in {self.path}")
                    preload_off = pos
                    pos += preload_bytes

                    rel = f"{folder_clean}/{fname}.{ext}" if folder_clean else f"{fname}.{ext}"
                    entries[rel.lower()] = VpkEntry(
                        crc=crc,
                        preload_bytes=preload_bytes,
                        archive_index=archive_idx,
                        entry_offset=entry_off,
                        entry_length=entry_len,
                        preload_offset=preload_off,
                    )

    def exists(self, rel_path: str) -> bool:
        return rel_path.replace("\\", "/").lstrip("/").lower() in self.entries

    def read_bytes(self, rel_path: str) -> bytes:
        key = rel_path.replace("\\", "/").lstrip("/").lower()
        ent = self.entries.get(key)
        if ent is None:
            raise FileNotFoundError(f"{rel_path} not found in {self.path}")

        chunks: List[bytes] = []
        if ent.preload_bytes > 0:
            with self.path.open("rb") as f:
                f.seek(ent.preload_offset)
                chunks.append(f.read(ent.preload_bytes))

        if ent.entry_length > 0:
            if ent.archive_index == 0x7FFF:
                arch_path = self.path
                offset = self.data_offset + ent.entry_offset
            else:
                arch_path = Path(f"{self._prefix}_{ent.archive_index:03d}.vpk")
                offset = ent.entry_offset
            with arch_path.open("rb") as f:
                f.seek(offset)
                chunks.append(f.read(ent.entry_length))

        return b"".join(chunks)

    def list_files(self, pattern: str = "*") -> List[str]:
        pat = pattern.replace("\\", "/").lstrip("/").lower()
        if pat == "*":
            return sorted(self.entries.keys())
        return sorted(k for k in self.entries.keys() if fnmatch.fnmatch(k, pat))


class VpkFileSystem:
    """Case-insensitive asset filesystem over loose directories and/or VPK archives.

    Passing a game directory (e.g. ``D:\\SteamLibrary\\...\\Team Fortress 2\\tf``)
    automatically mounts loose files in that directory plus all ``*_dir.vpk``
    archives found inside it.
    """

    def __init__(self, sources: Iterable[str | Path]) -> None:
        self.loose_dirs: List[Path] = []
        self.archives: List[VpkArchive] = []
        for src in sources:
            p = Path(src)
            if p.is_file() and p.suffix.lower() == ".vpk":
                self.archives.append(VpkArchive(p))
            elif p.is_dir():
                self.loose_dirs.append(p)
                for vpk_file in sorted(p.glob("*_dir.vpk")):
                    # Skip sound-only VPKs if misc/textures exist? No, header parse is <50ms,
                    # mount all *_dir.vpk so nothing is ever missed.
                    self.archives.append(VpkArchive(vpk_file))
            else:
                raise FileNotFoundError(f"VPK/game-dir source not found: {p}")

    @staticmethod
    def _norm(rel_path: str) -> str:
        return rel_path.replace("\\", "/").lstrip("/").lower()

    def exists(self, rel_path: str) -> bool:
        norm = self._norm(rel_path)
        for d in self.loose_dirs:
            if (d / norm).is_file():
                return True
        for arch in self.archives:
            if norm in arch.entries:
                return True
        return False

    def read_bytes(self, rel_path: str) -> bytes:
        norm = self._norm(rel_path)
        for d in self.loose_dirs:
            cand = d / norm
            if cand.is_file():
                return cand.read_bytes()
        for arch in self.archives:
            if norm in arch.entries:
                return arch.read_bytes(norm)
        raise FileNotFoundError(f"Asset not found in game-dir/VPKs: {rel_path}")

    def list_files(self, pattern: str = "*") -> List[str]:
        seen = set()
        pat = self._norm(pattern)
        for arch in self.archives:
            for k in arch.list_files(pat):
                seen.add(k)
        return sorted(seen)
