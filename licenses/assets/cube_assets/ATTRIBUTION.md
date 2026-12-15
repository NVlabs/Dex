# Cube objects: source

Three cubes, red, green and blue, one USD each under `USD/<colour>_cube/`. The Droid lift recipes
(`droid_lift_teacher.yaml` and `droid_lift_distill_stereo.yaml`) spawn them. The record of the
asset tree `cube_assets`, published to the dex-assets store as `objects/cube_assets/v1`; the tree
carries a copy of it at its root. Paths below are relative to the tree root.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| The cuboid every cube is made from | `dextrah_lab/assets/primitives/USD/large_5_cuboid/large_5_cuboid.usd` in [NVlabs/DEXTRAH](https://github.com/NVlabs/DEXTRAH/tree/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/dextrah_lab/assets/primitives) | `ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50` | NVIDIA (publisher of the public repository) | NVIDIA License; `LICENSE` is the repository's [`LICENSE`](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/LICENSE), verbatim |

Each cube's layer documentation records that it was generated from the composed stage of
`large_5_cuboid.usd`, first from an internal checkout of the DEXTRAH primitives and then from a
checkout of dextrah-unified's former `primitives/` directory. The visual and collision meshes
keep the primitive's extent, 5 x 5 x 12 cm, and its 24 points.

The NVIDIA License permits use only non-commercially (for research or evaluation) and with
NVIDIA processors (section 3.3). Redistribution must carry the licence (section 3.1).

## Modifications by NVIDIA

NVIDIA derived the cubes outside this repository, and they entered it with the Droid FR3
contribution (dextrah-unified!587). Against `large_5_cuboid.usd`, each cube:

- renames the root prim to `zurich_cube_red` (the same name in all three),
- sets the material's diffuse colour: red (1, 0, 0), green (0, 1.35, 0) or blue (0, 0, 1.11),
- scales the visual mesh to 0.417 of its height (5 cm), while the collision mesh keeps 12 cm and
  is authored with collisions disabled, so the 5 cm visual mesh is the one that collides,
- states a base-link mass of 0.1 kg.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `USD/*` | NVIDIA, derived from NVlabs/DEXTRAH `large_5_cuboid.usd` (`ebc08edaf`) | NVIDIA License |
