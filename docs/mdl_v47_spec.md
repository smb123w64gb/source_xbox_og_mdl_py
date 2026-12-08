# Half-Life 2 (Original Xbox) Model Format Specification (MDL v47)

Verified directly against `hl2d_xbox.xbe` (debug build with `u:\xbox\main\src_dev\public\studio.h` assertions) in Ghidra and paired PC v44 vs Xbox v47 diffs (`airboatgun`, `alyx`).

## Key Compression Techniques Used by Valve on Xbox

1. **8-bit count + 24-bit offset bitfields (`int count : 8; int index : 24;`)**
   - Verified in `hl2d_xbox.xbe`: count extracted via `SHL 24; SAR 24` (signed 8-bit, or `AND 0xFF` for unsigned like `numanimblocks`/`numevents`), offset via `SAR 8` (signed 24-bit byte offset).
   - Cuts every `(num, index)` pair from 8 bytes down to **4 bytes**.
2. **IEEE-754 `float16` / `Vector48` (6 bytes instead of 12)**
   - Used for all 6 bounding/eye/illum vectors in `studiohdr_t` (`0x14..0x37`, 36 bytes vs 72 bytes on PC) and sequence/vertanim deltas.
3. **Fixed `char name[64]` arrays replaced by `int sznameindex`**
   - Removed from `studiohdr_t` (`0x0C`) and `mstudiomodel_t` (`0x00`), storing names in the string table.
4. **All `int unused[N]` padding arrays stripped**
   - Cuts `mstudiobone_t` (216 → 160), `mstudioattachment_t` (92 → 60), `mstudiobbox_t` (68 → 32), `mstudiotexture_t` (64 → 16), `mstudioevent_t` (80 → 20), etc.

---

## 1. `studiohdr_t` (v47 — `0xD0` / 208 bytes, vs 408 bytes on PC)

| Offset | Size | Type | Field(s) | Sub-struct Size (Verified) |
|---:|---:|---|---|---|
| `0x00` | 4 | `int` | `id` (`'IDST'`) | — |
| `0x04` | 4 | `int` | `version` (`47` / `0x2F`) | — |
| `0x08` | 4 | `long` | `checksum` | — |
| `0x0C` | 4 | `int` | `sznameindex` (string table offset) | — |
| `0x10` | 4 | `int` | `length` (file size in bytes) | — |
| `0x14` | 6 | `Vector48` | `eyeposition` (3× `float16`) | — |
| `0x1A` | 6 | `Vector48` | `illumposition` (3× `float16`) | — |
| `0x20` | 6 | `Vector48` | `hull_min` (3× `float16`) | — |
| `0x26` | 6 | `Vector48` | `hull_max` (3× `float16`) | — |
| `0x2C` | 6 | `Vector48` | `view_bbmin` (3× `float16`) | — |
| `0x32` | 6 | `Vector48` | `view_bbmax` (3× `float16`) | — |
| `0x38` | 4 | `int` | `flags` | — |
| `0x3C` | 4 | `int:8 / int:24` | `numbones` / `boneindex` | `mstudiobone_t` = **`0xA0`** (160) |
| `0x40` | 4 | `int:8 / int:24` | `numbonecontrollers` / `bonecontrollerindex` | `mstudiobonecontroller_t` = **`0x18`** (24) |
| `0x44` | 4 | `int:8 / int:24` | `numhitboxsets` / `hitboxsetindex` | `mstudiohitboxset_t` = **`0x0C`** (12) |
| `0x48` | 2+2 | `short, short` | `numlocalanim`, `numlocalseq` | — |
| `0x4C` | 4 | `int` | `localanimindex` | `mstudioanimdesc_t` = **`0x30`** (48) |
| `0x50` | 4 | `int` | `localseqindex` | `mstudioseqdesc_t` = **`0x6C`** (108) |
| `0x54` | 4 | `int` | `activitylistversion` | — |
| `0x58` | 4 | `int` | `eventsindexed` | — |
| `0x5C` | 4 | `int:8 / int:24` | `numtextures` / `textureindex` | `mstudiotexture_t` = **`0x10`** (16) |
| `0x60` | 4 | `int:8 / int:24` | `numcdtextures` / `cdtextureindex` | `int` = `4` |
| `0x64` | 2+2 | `short, short` | `numskinref`, `numskinfamilies` | — |
| `0x68` | 4 | `int` | `skinindex` | `short` = `2` |
| `0x6C` | 4 | `int:8 / int:24` | `numbodyparts` / `bodypartindex` | `mstudiobodyparts_t` = **`0x0C`** (12) |
| `0x70` | 4 | `int:8 / int:24` | `numlocalattachments` / `localattachmentindex` | `mstudioattachment_t` = **`0x3C`** (60) |
| `0x74` | 4 | `int:8 / int:24` | `numlocalnodes` / `localnodeindex` | `byte` = `1` |
| `0x78` | 4 | `int` | `localnodenameindex` | `int` = `4` |
| `0x7C` | 4 | `int:8 / int:24` | `numflexdesc` / `flexdescindex` | `mstudioflexdesc_t` = **`0x04`** (4) |
| `0x80` | 4 | `int:8 / int:24` | `numflexcontrollers` / `flexcontrollerindex` | `mstudioflexcontroller_t` = **`0x14`** (20) |
| `0x84` | 4 | `int:8 / int:24` | `numflexrules` / `flexruleindex` | `mstudioflexrule_t` (TBD) |
| `0x88` | 4 | `int:8 / int:24` | `numikchains` / `ikchainindex` | `mstudioikchain_t` = **`0x0C`** (12) |
| `0x8C` | 4 | `int:8 / int:24` | `nummouths` / `mouthindex` | `mstudiomouth_t` = **`0x10`** (16) |
| `0x90` | 4 | `int:8 / int:24` | `numlocalposeparameters` / `localposeparamindex` | `mstudioposeparamdesc_t` = **`0x14`** (20) |
| `0x94` | 4 | `int` | `surfacepropindex` | — |
| `0x98` | 4 | `int` | `keyvalueindex` | — |
| `0x9C` | 4 | `int` | `keyvaluesize` | — |
| `0xA0` | 4 | `int:8 / int:24` | `numlocalikautoplaylocks` / `localikautoplaylockindex` | `mstudioiklock_t` = **`0x0C`** (12) |
| `0xA4` | 4 | `float` | `mass` | — |
| `0xA8` | 4 | `int` | `contents` | — |
| `0xAC` | 4 | `int:8 / int:24` | `numincludemodels` / `includemodelindex` | `mstudiomodelgroup_t` = **`0x08`** (8) |
| `0xB0` | 4 | `void*` | `virtualModel` | — |
| `0xB4` | 4 | `int` | `szanimblocknameindex` | — |
| `0xB8` | 4 | `uint:8 / int:24` | `numanimblocks` / `animblockindex` | `mstudioanimblock_t` = **`0x08`** (8) |
| `0xBC` | 4 | `void*` | `animblockModel` | — |
| `0xC0` | 4 | `int` | `bonetablebynameindex` | `byte` = `1` |
| `0xC4` | 4 | `void*` | `pVertexBase` | — |
| `0xC8` | 4 | `void*` | `pIndexBase` | — |
| `0xCC` | 4 | `byte[4]` | `constdirectionallightdot`, `rootLOD`, `numAllowedRootLODs`, `unused` | — |

---

## 2. Verified Sub-Struct Sizes (PC v44 → Xbox v47)

| Struct | PC v44 | Xbox v47 | Notes |
|---|---:|---:|---|
| `studiohdr_t` | 408 | **208 (`0xD0`)** | `sznameindex`, `Vector48[6]`, `8:24` count/offset bitfields |
| `mstudiobone_t` | 216 | **160 (`0xA0`)** | Compact `parent`/`bonecontroller[6]`, no `unused[8]` |
| `mstudiobonecontroller_t` | 56 | **24 (`0x18`)** | Stripped `unused[8]` |
| `mstudioattachment_t` | 92 | **60 (`0x3C`)** | Stripped `unused[8]` |
| `mstudiohitboxset_t` | 12 | **12 (`0x0C`)** | Unchanged |
| `mstudiobbox_t` | 68 | **32 (`0x20`)** | `short bone, group`, stripped `unused[8]` |
| `mstudiobodyparts_t` | 16 | **12 (`0x0C`)** | `nummodels:8 / modelindex:24` |
| `mstudiomodel_t` | 148 | **44 (`0x2C`)** | `sznameindex` replaces `char name[64]` |
| `mstudiomesh_t` | 116 | **64 (`0x40`)** | `short numLODVertexes[8]` |
| `mstudioanimdesc_t` | 100 | **48 (`0x30`)** | Compact bitfields & `float16` |
| `mstudioseqdesc_t` | 212 | **108 (`0x6C`)** | `Vector48` bounds, `8:24` bitfields |
| `mstudioevent_t` | 80 | **20 (`0x14`)** | `options` moved to string table? (to verify) |
| `mstudiotexture_t` | 64 | **16 (`0x10`)** | Stripped `unused[10]` |
| `mstudioflexdesc_t` | 4 | **4 (`0x04`)** | `int szFACSindex` |
| `mstudioflexcontroller_t` | 32 | **20 (`0x14`)** | Compact |
| `mstudioikchain_t` | 16 | **12 (`0x0C`)** | `numlinks:8 / linkindex:24` |
| `mstudioiklock_t` | 28 | **12 (`0x0C`)** | Compact |
| `mstudiomouth_t` | 20 | **16 (`0x10`)** | Compact |
| `mstudioposeparamdesc_t` | 20 | **20 (`0x14`)** | Unchanged |
| `mstudiomodelgroup_t` | 8 | **8 (`0x08`)** | Unchanged |
| `mstudioanimblock_t` | 8 | **8 (`0x08`)** | Unchanged |

---

## 3. `.xbox.vtx` (v7) & `.vvd` (v4)

- **`.vvd` (`IDSV` v4)**: Same 48-byte `mstudiovertex_t` stride as PC! Header has an extra 4-byte field at `0x34` (shifting `fixupTableStart` from `0x40` to `0x44`), and LOD 0 is aliased/stripped to LOD 1.
- **`.xbox.vtx` (v7)**:
  - `FileHeader_t` (32 bytes): `numLODs:8 / materialReplacementListOffset:24` at `0x14`, `numBodyParts:8 / bodyPartOffset:24` at `0x18`, `int length` at `0x1C`.
  - `MaterialReplacementListHeader_t` (4 bytes): `numReplacements:8 / replacementOffset:24`.
  - `BodyPartHeader_t` (4 bytes): `numModels:8 / modelOffset:24`.
  - `ModelHeader_t` (4 bytes): `numLODs:8 / lodOffset:24`.
  - `ModelLODHeader_t` (8 bytes): `numMeshes:8 / meshOffset:24` + `float switchPoint`.
  - `MeshHeader_t` (9 bytes, `#pragma pack(1)`): `short numStripGroups`, `short pad/flags`, `int stripGroupHeaderOffset`, `byte flags`.
  - `StripGroupHeader_t` (19 bytes, `#pragma pack(1)`): `short numVerts`, `int vertOffset`, `short numIndices`, `int indexOffset`, `short numStrips`, `int stripOffset`, `byte flags`.
  - `StripHeader_t` (18 bytes, `#pragma pack(1)`): `short numIndices`, `int indexOffset`, `short numVerts`, `int vertOffset`, `byte numBones`, `byte flags`, `numBoneStateChanges:8 / boneStateChangeOffset:24`.
  - `Vertex_t` (9 bytes): identical to PC.

---

## 4. Corpus Validation Results (`D:\XBhl2\Extract\root\models`)

- **MDL v47**: `2172 / 2172 OK (0 errors)`
- **VVD v4**: `2134 / 2134 OK (0 errors)`
- **VTX xbox**: `2134 / 2134 OK (0 errors)`
- **MDL ↔ VVD ↔ VTX cross-checks**: `0 mismatches`
