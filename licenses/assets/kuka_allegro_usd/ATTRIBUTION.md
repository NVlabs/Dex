# Kuka-Allegro robot USDs: sources

Two self-contained USDs of the KUKA LBR iiwa 7 arm with the Allegro Hand and BioTac fingertips.
The Kuka-Allegro lift and reposing recipes load `kuka_allegro_colored.usd`; the insertion
recipes load `kuka_allegro_convexdecomp_fingertip_biotac.usd`. Paths below are relative to
this directory.

Both USDs embed fabrics-sim's Kuka-Allegro meshes. Each file's layer documentation names its
source, a flattened composition of fabrics-sim's `kuka_allegro_sim.usd`, which fabrics-sim converts
from `src/fabrics_sim/models/robots/urdf/kuka_allegro/kuka_allegro_no_spheres.urdf`. Each of the
26 visual meshes has the vertex set and triangle count of one of that tree's 18 `meshes/*.stl`
files, and its collision mesh is the same mesh (checked 2026-11-27 against fabrics-sim `develop`
`eaf1b423`):

| USD link | fabrics-sim mesh |
| --- | --- |
| `iiwa7_link_0` … `iiwa7_link_7` | `link_0.stl` … `link_7.stl` |
| `allegro_mount`, `palm_link` | `allegro_mount.stl`, `palm_link.stl` |
| `{index,middle,ring}_link_{0,1,2}` | `primary_base.stl`, `primary_proximal.stl`, `primary_medial.stl` |
| `thumb_link_{0,1,2}` | `thumb_base.stl`, `thumb_proximal.stl`, `thumb_medial.stl` |
| `{index,middle,ring}_link_3`, `thumb_link_3` | `biotac_sensor.stl`, `biotac_sensor_thumb.stl` |

The sources and terms of those meshes are recorded in fabrics-sim's
`src/fabrics_sim/models/robots/urdf/kuka_allegro/ATTRIBUTION.md`, and they travel with the
geometry inside these USDs. `LICENSE.BSD-2-Clause` reproduces that tree's two BSD-2-Clause
licences verbatim:

- [IFL-CAMP/iiwa_stack](https://github.com/IFL-CAMP/iiwa_stack) (`44f9d13c`) covers the arm links
  `link_0.stl` … `link_6.stl`, byte-identical to iiwa_stack's iiwa7 visual meshes.
- SimLab's [allegro_hand_ros_catkin](https://github.com/simlabrobotics/allegro_hand_ros_catkin)
  (`47e29dbe`) covers `palm_link.stl`, `primary_*.stl` and `thumb_*.stl`. That attribution is
  indirect: the meshes are byte-identical to NVIDIA cuRobo's `iiwa_allegro_description` copies,
  whose asset licence record attributes that description to iiwa_stack and SimLab; fabrics-sim's
  record gives that evidence in full.

`link_7.stl`, `allegro_mount.stl` and the two BioTac fingertip meshes are under neither licence.
They are NVIDIA-authored (NVIDIA CORPORATION & AFFILIATES), on two release-owner decisions of
2026-11-27: `link_7.stl` (STL header `IIW7_END`) was modelled in-house, and the BioTac and Allegro
mount meshes are models NVIDIA built, like the release's camera mounts and housings. NVIDIA
published the same four files (the same Git LFS SHA-256 objects as fabrics-sim's copies) in
[NVlabs/FABRICS](https://github.com/NVlabs/FABRICS/tree/a7e55a67c9119683efc0581bc98e896119d753f6/src/fabrics_sim/models/robots/urdf/kuka_allegro/meshes)
(`a7e55a67`) under the NVIDIA License, the text `LICENSE` reproduces.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| `kuka_allegro_colored.usd` | [NVlabs/DEXTRAH](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/dextrah_lab/assets/kuka_allegro/kuka_allegro_colored.usd), `dextrah_lab/assets/kuka_allegro/kuka_allegro_colored.usd` | `ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50` (unchanged since `eacfcaf0b6eee4bde023d81ef81ff5decfe571e1`); same Git LFS pointer, blob `2a0e1391cf08…` | NVIDIA, as publisher of the public repository; the robot geometry's holders are named above | NVIDIA License for the distribution; `LICENSE` is the repository's [`LICENSE`](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/LICENSE), verbatim. The embedded robot geometry keeps its own terms (above). |
| `kuka_allegro_convexdecomp_fingertip_biotac.usd` | NVIDIA (see below) | this repository, commit `cbd380cf2d` | NVIDIA, for its own work; the robot geometry's holders are named above | CC BY 4.0 for NVIDIA's work; `LICENSE.CC-BY-4.0` holds the Creative Commons Attribution 4.0 International legal code, verbatim from <https://creativecommons.org/licenses/by/4.0/legalcode.txt> (retrieved 2026-11-24). The embedded robot geometry keeps its own terms (above). |

Files covered: `kuka_allegro_colored.usd`. On 2026-11-24 its Git LFS object matched the public
one (same pointer, so the same SHA-256 content). The convex-decomposition variant ships under
CC BY 4.0, the release's terms for NVIDIA-authored task assets (the release owner's decision,
2026-11-24). The grant covers NVIDIA's contribution, not the embedded robot geometry.

## Modifications by NVIDIA

None to `kuka_allegro_colored.usd`. NVIDIA made
`kuka_allegro_convexdecomp_fingertip_biotac.usd` (LFS SHA-256
`ba7fa76c756df1e2c030e5a75d2987ce3be704d2669e99f9131fe7ee6fae69e7`, added by commit `cbd380cf2d`,
2026-07-21) from the same fabrics-sim composition. Its layer documentation is the same as that of
`kuka_allegro_colored.usd`, and its authoring layer is `kuka_allegro_colored_two_tone.usd`. Its
mesh arrays (points, face lists, normals) equal `kuka_allegro_colored.usd`'s. It differs only on
the four fingertip links (`{index,middle,ring,thumb}_link_3`). Their collision approximation is a
shrink-wrapped convex decomposition instead of a convex hull. Their visual mesh is bound to the
existing `allegro_black` material, and a new `biotac_tip_faces` face subset keeps the
`allegro_biotac` material on the tip faces only.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `kuka_allegro_colored.usd` | NVlabs/DEXTRAH `ebc08edaf`; robot meshes from fabrics-sim's kuka_allegro tree | NVIDIA License (distribution); BSD-2-Clause (arm links 0–6, and the Allegro hand meshes by indirect attribution); NVIDIA License (the NVIDIA-authored end link, mount and BioTac meshes) |
| `kuka_allegro_convexdecomp_fingertip_biotac.usd` | NVIDIA, from the same fabrics-sim composition; robot meshes from fabrics-sim's kuka_allegro tree | CC BY 4.0 (NVIDIA's composition and fingertip changes, not the embedded meshes); BSD-2-Clause (arm links 0–6, and the Allegro hand meshes by indirect attribution); NVIDIA License (the NVIDIA-authored end link, mount and BioTac meshes) |
| `LICENSE.CC-BY-4.0` | Creative Commons legal code | CC BY 4.0 text |
| `LICENSE.BSD-2-Clause` | fabrics-sim kuka_allegro `LICENSE`: iiwa_stack and SimLab licence texts | BSD-2-Clause text |
