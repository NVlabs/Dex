# Scene objects: sources

The table USDs the program tasks spawn. Every Kuka-Allegro recipe loads `table.usd`, every
Rizon-Sharpa recipe loads `rizon_sharpa_table.usda`, and every Droid recipe loads
`droid_table_large.usda`, which references `droid_table.usda`. Paths below are relative to this
directory.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| `table.usd`, `rizon_sharpa_table.usda`, `droid_table.usda`, `droid_table_large.usda` | NVIDIA (see below) | this repository | NVIDIA | CC BY 4.0; `LICENSE.CC-BY-4.0` holds the Creative Commons Attribution 4.0 International legal code, verbatim from <https://creativecommons.org/licenses/by/4.0/legalcode.txt> (retrieved 2026-11-24) |
| `config.yaml`, `.asset_hash` | [NVlabs/DEXTRAH](https://github.com/NVlabs/DEXTRAH/tree/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/dextrah_lab/assets/scene_objects), `dextrah_lab/assets/scene_objects` | `ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50` (unchanged since `eacfcaf0b6eee4bde023d81ef81ff5decfe571e1`) | NVIDIA (publisher of the public repository) | NVIDIA License; `LICENSE` is the repository's [`LICENSE`](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/LICENSE), verbatim |

Files covered: `config.yaml` and `.asset_hash`, byte-identical to the public files (checked
2026-11-24). `config.yaml` is the Isaac Lab `UrdfConverter` settings for the public
`table.usd`, which was converted from an IsaacGymEnvs `table_narrow.urdf`. The `table.usd`
shipped here is not that file; see below.

The four table models are NVIDIA's work and ship under CC BY 4.0, the release's terms for
NVIDIA-authored task assets (the release owner's decision, 2026-11-24):

- `table.usd` (LFS SHA-256 `2e7e3fac143dbfc2d8e5ddc7a7abaa78e65313e1fb2023d577f4094ab5e1d9ac`).
  Commit `0ab3b06789` (2026-03-03) replaced the imported public copy with "correct USD from
  old KA env (no root_joint)". It matches no public DEXTRAH file. Its layer documentation names
  its source, a flattened copy of `dextrah_lab/assets/scene_objects/table.usd` in NVIDIA's
  internal DEXTRAH repository, which was not read for this record; the authorship rests on that
  documentation and on the file's content. It holds no mesh: two USD `Cube` prims (visual and
  collision) scaled to a 0.5 × 1.0 × 0.0254 m slab, rigid-body and mass schemas, and an OmniPBR material
  that refers to Isaac's built-in `OmniPBR.mdl` and sets only constants. The prim layout (root and
  link prims both named `box`, children `visuals` and `collisions`) is what Isaac Lab's URDF
  importer writes for a one-box URDF. The public table it replaced was converted from IsaacGymEnvs'
  `table_narrow.urdf` (`config.yaml` above), whose box is 0.475 × 0.4 × 0.3 m
  ([`assets/urdf/table_narrow.urdf`](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/urdf/table_narrow.urdf),
  unchanged since `665c3217`, 2023-07-01), so the shipped slab keeps no geometry from it.
- `rizon_sharpa_table.usda`. NVIDIA authored it in this repository (commits `b7d7108e94`,
  2026-08-13, `ceda5ccef0` and `facb3cef4d`). Its only external reference is Isaac's built-in
  `OmniPBR.mdl`, and its diffuse texture slot is empty; visual randomization fills it at run
  time from the distillation assets.
- `droid_table.usda`. NVIDIA generated it from the composed stage of `table.usd` and resized it to
  the Droid FR3 bench outside this repository (2026-06 and 2026-07). It entered this repository
  with the Droid FR3 contribution (dextrah-unified!587), which replaced the host paths in its
  layer documentation. Its only external reference is Isaac's built-in `OmniPBR.mdl`, and its
  diffuse texture slot is empty.
- `droid_table_large.usda`. NVIDIA authored it for the Droid FR3 cell, outside this repository
  (2026-07), and it entered with the same contribution. It references `droid_table.usda` and
  doubles its depth, and holds no geometry of its own.

## Modifications by NVIDIA

None to the two covered files.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `config.yaml` | NVlabs/DEXTRAH `ebc08edaf` | NVIDIA License |
| `.asset_hash` | NVlabs/DEXTRAH `ebc08edaf` | NVIDIA License |
| `table.usd` | NVIDIA, per its layer documentation: NVIDIA's internal DEXTRAH repository (`dextrah_lab/assets/scene_objects/table.usd`) | CC BY 4.0 |
| `rizon_sharpa_table.usda` | NVIDIA, authored in this repository | CC BY 4.0 |
| `droid_table.usda` | NVIDIA, generated from `table.usd` and resized to the Droid bench | CC BY 4.0 |
| `droid_table_large.usda` | NVIDIA, authored for the Droid FR3 cell | CC BY 4.0 |
| `LICENSE.CC-BY-4.0` | Creative Commons legal code | CC BY 4.0 text |
