# source_xbox_og_py

Python toolkit and binary format documentation for **Half-Life 2 (Original Xbox, 2005)** Source Engine model assets:

- **`.mdl` (`IDST` v47)** — Xbox-compressed Studio Model format (vs PC 2004/2006 `IDST` v44)
- **`.vvd` (`IDSV` v4)** — Xbox Vertex Data format (48-byte `mstudiovertex_t`, 68-byte header with `length`)
- **`.xbox.vtx` (v7)** — Xbox Optimized Strip/Mesh format (packed `8:24` bitfields, 9B `MeshHeader_t`, 19B `StripGroupHeader_t`, 18B `StripHeader_t`, 4B `BoneStateChangeHeader_t`)
- **`.ani` (`IDAG` v47)** — Xbox streamed animation blocks (512B-aligned blocks, 2048B DVD-sector-padded, bit-identical `mstudioanim_t` payloads)
- **`.phx` (`VPHY` + `CPackedPhysicsDescription`)** — Xbox physics format (standard `VPHY` IVP compact surfaces + binary packed keyvalues tail)

All struct layouts were reverse-engineered directly from `hl2d_xbox.xbe` (`u:\xbox\main\src_dev\public\studio.h`) and cross-verified against paired PC 2004 vs Xbox retail models.

## Key Differences in Xbox MDL v47 vs PC v44

| Technique | PC v44 | Xbox v47 |
|---|---|---|
| `(count, offset)` pairs | `int num; int index;` (8 bytes) | `int num : 8; int index : 24;` (4 bytes) |
| Header bounding vectors | `Vector` (`float[3]`, 12 bytes) | `Vector48` (IEEE-754 `float16[3]`, 6 bytes) |
| Model & header names | `char name[64]` inline | `int sznameindex` into string table |
| Unused padding arrays | `int unused[N]` present | Stripped across all structs |
| `studiohdr_t` size | 408 bytes | **208 bytes (`0xD0`)** |
| `mstudiobone_t` size | 216 bytes | **160 bytes (`0xA0`)** |
| `mstudiomodel_t` size | 148 bytes | **44 bytes (`0x2C`)** |
| `mstudiomesh_t` size | 116 bytes | **64 bytes (`0x40`)** |
| `mstudiotexture_t` size | 64 bytes | **16 bytes (`0x10`)** |
| `mstudioseqdesc_t` size | 212 bytes | **100 bytes (`0x64`)** |
| `mstudioanimdesc_t` size | 100 bytes | **32 bytes (`0x20`)** |

See [docs/mdl_v47_spec.md](docs/mdl_v47_spec.md) for the complete byte-by-byte specification.

## Repository Structure

```text
source_xbox_og_py/
├── docs/
│   └── mdl_v47_spec.md          # Complete binary format specification
├── source_xbox_og/
│   ├── __init__.py
│   ├── binary_utils.py          # float16/Vector48, 8:24 bitfields, string helpers
│   ├── mdl_v47.py               # MDL v47 parser
│   ├── mdl_convert.py           # Bidirectional MDL v47 <-> PC MDL v44-v48 converter
│   ├── anim_data.py             # Inline mstudioanim_t RLE, RAWROT2->RAWROT, v45+ section flattening
│   ├── ani.py                   # .ani (IDAG v47 <-> v44) parser & converter
│   ├── phx.py                   # .phx <-> .phy (VPHY + CPackedPhysicsDescription) parser & converter
│   ├── textures.py              # MareTF .vtf <-> .xtf texture & .vmt material pipeline
│   ├── vpk.py                   # Pure-stdlib Valve VPK (v1 & v2) reader & unified VpkFileSystem
│   ├── vvd.py                   # VVD v4 parser
│   ├── vvd_convert.py           # Bidirectional Xbox <-> PC VVD converter
│   ├── vtx_xbox.py              # .xbox.vtx v7 parser
│   ├── vtx_convert.py           # Bidirectional .xbox.vtx <-> .dx80/.dx90.vtx converter
│   └── cli.py                   # CLI for inspecting, validating, and converting models
├── tests/
│   └── test_validate_corpus.py  # Corpus validation helper
├── pyproject.toml
└── README.md
```

## Quick Start

Requires Python 3.10+ (zero external dependencies — stdlib only).

### Inspect a single Xbox model (`.mdl` + `.vvd` + `.xbox.vtx`)
```bash
python -m source_xbox_og inspect "D:\XBhl2\Extract\root\models\alyx.mdl"
```

### Validate an entire extracted Xbox `models/` directory
```bash
python -m source_xbox_og validate "D:\XBhl2\Extract\root\models"
```

### Convert Xbox v47 → PC v44 (`.mdl` + `.vvd` + `.dx80.vtx` / `.dx90.vtx`)
```bash
python -m source_xbox_og xbox2pc "D:\XBhl2\Extract\root\models\alyx.mdl" -o out_pc/
```

### Convert PC v44–v49 (HL2 / EP1 / EP2 / Portal 1 / TF2 / L4D2) → Xbox v47 + MareTF `.vtf` → `.xtf`
```bash
# Optional: set MARETF_PATH if maretf.exe is not in C:\Program Files\MareTF or PATH
set MARETF_PATH=C:\Program Files\MareTF\maretf.exe

python -m source_xbox_og pc2xbox "path\to\metal_box.mdl" -o out_xbox\models\props ^
    --materials-root "path\to\materials" ^
    --materials-out "out_xbox\materials"
```

### Convert directly from Steam VPKs (no extraction needed — e.g. TF2, Portal, HL2, CS:S)
```bash
# Browse models inside a game folder's *_dir.vpk archives
python -m source_xbox_og vpk-list "D:\SteamLibrary\steamapps\common\Team Fortress 2\tf" -p "models/buildables/*.mdl"

# Convert a model + all referenced .vmt/.vtf textures straight from VPKs
python -m source_xbox_og pc2xbox "models/buildables/sentry1.mdl" ^
    --vpk "D:\SteamLibrary\steamapps\common\Team Fortress 2\tf" ^
    -o "out_xbox\models\buildables" ^
    --materials-out "out_xbox\materials"
```

## Conversion Highlights (PC v44–v49 → Xbox v47)
- **Full skeletal animations & IK**: Preserves inline `mstudioanim_t` RLE keyframe streams, sequence `animindexindex` blend grids, and `mstudioikchain_t`/`mstudioiklink_t` (12B/16B Xbox <-> 16B/28B PC), converts PC v45+ `STUDIO_ANIM_RAWROT2` (`Quaternion64`) to Xbox `STUDIO_ANIM_RAWROT` (`Quaternion48`), and automatically flattens PC v45+ sectioned animations (`sectionframes > 0`) into single Xbox-compatible RLE streams.
- **High-poly & DX9 bone auto-splitting**: Automatically splits any `.dx80/.dx90.vtx` `StripGroup` exceeding Xbox's signed `int16` limit (`32,767` indices/verts) **or** NV2A's `47`-bone hardware skinning limit (e.g. PC DX9's 53-bone L4D2 Coach/Tank strips) into multiple valid StripGroups with zero triangle or weight loss.
- **Orange Box `$staticprop` promotion**: Automatically promotes `numBones == 0` strips to 1 bone + `(0, 0)` bone state change for Xbox `StudioRender`.
- **Direct Steam VPK support**: Pass `--vpk <game_dir>` (or `*_dir.vpk`) to read models, `.vmt`s, and `.vtf`s directly from TF2, L4D2, Portal, HL2, CS:S, etc. without extracting.
- **MareTF `.vtf` → `.xtf` + `.vmt` sanitizer**: Pass `--materials-root` / `--materials-out` (and optionally `--maretf` or `MARETF_PATH`) to convert referenced materials and textures in one step.
- **Tester note (model swapping)**: Source Engine loads `.mdl`/`.phx` from the entity's model path, but loads `.vvd` and `.xbox.vtx` from the internal `studiohdr_t::name` path stored inside the `.mdl`. Keep converted models at their original relative `models/<subpath>/` path!

## Roadmap
- [x] Reverse-engineer MDL v47, VVD v4, `.xbox.vtx` v7, `.ani` v47, and `.phx` structs from `hl2d_xbox.xbe`
- [x] Full Python parser & corpus validator (`2172` MDL, `2134` VVD, `2134` VTX, `164` ANI, `1939` PHX — 0 errors)
- [x] Bidirectional converter (`.mdl`, `.vvd`, `.xbox.vtx <-> .dx80/.dx90.vtx`, `.ani`, `.phx <-> .phy`) + MareTF `.vtf <-> .xtf` + pure-stdlib VPK v1/v2 reader
- [x] Live in-game verification across HL2 PC 2004 (v44), Portal 1 (v44–v48), TF2 (v48), and Left 4 Dead 2 (v49)
- [ ] Map `EyeRefract` → `Eyes` and strip unknown TF2/L4D2 material proxies in `sanitize_vmt_for_xbox`
- [ ] Native `studiomdl` Xbox v47 compiler support
