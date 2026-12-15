# FMB objects: sources and modifications

The record of the asset tree `fmb_objects`, published to the dex-assets store as
`objects/fmb_objects/v1`. The tree is not in this repository; this file is its record, and the
tree carries a copy of it at its root. It holds 17 pegs converted from the public Functional
Manipulation Benchmark (FMB) CAD release, two earlier FMB USDs derived from the same release, a
convex decomposition of one of them, and the receipts that describe them. `LICENSE` holds the
Creative Commons Attribution 4.0 International legal code, verbatim from
<https://creativecommons.org/licenses/by/4.0/legalcode.txt> (retrieved 2026-11-24). Every file
here ships under it: the material derived from the upstream CAD files named below, and NVIDIA's
own metadata (the release's terms for NVIDIA-authored task assets, the release owner's decision
of 2026-11-24).

Paths below are relative to the tree root.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| FMB peg CAD (`peg.step`) | <https://functional-manipulation-benchmark.github.io/static/files/peg.step>, listed under "CAD files" on <https://functional-manipulation-benchmark.github.io/files/index.html> | site repository `functional-manipulation-benchmark/functional-manipulation-benchmark.github.io` at `b76d9a9477ee52bf491c40651b2a10aa1076f345` (file unchanged since `75150aeba4355368b621ea30b52f5fb9d7488c92`, 2023-11-18); git blob `065eb5cec240abda06aa317fb9f3f3016ec9e38d`, SHA-256 `b1ca6ec178920e87b0e1410aaa5a37f4d1e370ca1d6ab985630434ba5f45e8e7`, 949,267 bytes | The FMB authors as credited on the project page: Jianlan Luo, Charles Xu, Fangchen Liu, Liam Tan, Zipeng Lin, Jeffrey Wu, Pieter Abbeel and Sergey Levine ("FMB: A Functional Manipulation Benchmark for Generalizable Robotic Learning", IJRR 2024). The page names no other copyright holder. | CC BY 4.0. The files page states: "All data is provided under the Creative Commons Attribution 4.0 International License". |
| FMB peg board CAD (`peg_board.step`) | <https://functional-manipulation-benchmark.github.io/static/files/peg_board.step>, listed beside `peg.step` | the same site revision (file added in `75150aeba4355368b621ea30b52f5fb9d7488c92`); git blob `abeabf006d3a6258e39eedaca285e0da47ac76df`, SHA-256 `d908a44b42ad08139871096fdbc42256d8693582d1d84b467125a090ea5bb922`, 480,784 bytes | The FMB authors, as above | CC BY 4.0, as above |

Files covered: the 17 `USD/*_peg_body*.usda` files. Each is generated from one body of that
`peg.step`, named by its body (`star_peg_body18.usda` is `Body18`). `conversion_manifest.json`
records the source SHA-256 above, the body-to-file mapping and each output's SHA-256. On
2026-11-24 the downloaded `peg.step` matched the recorded source hash, and all 17 shipped files
matched their recorded output hashes.

Also covered: `USD/peg93.usd`, derived from `peg.step` body `Body93` (the long square-and-circle
peg, 52.8 × 19.8 × 150 mm), and `USD/board571.usd`, derived from `peg_board.step` body
`Body57 (1)` (the middle 230 × 230 × 50 mm peg board). Commit
`5f8f6d7fd90b9c828366993cf158bebfcfb52382` (2026-04-06) copied them from `dextrah-lab-internal`;
how they were made is not recorded. A geometry comparison on 2026-11-24 established the
derivation: every one of `peg93.usd`'s 106 distinct vertices lies within 0.000017 mm of
`Body93`'s exact surface, and every one of `board571.usd`'s 878 within 0.000021 mm of
`Body57 (1)`'s; sampled surface points lie at most 0.19 mm and 0.149 mm apart (triangulation chord
error). No other body of the CAD release comes within 10 mm.

`suite2_asset_manifest.json` is the receipt of NVIDIA's import of five internally sourced object
and fixture pairs into dextrah-unified (commit `e612e21e785a7beb110f1ce79d2937eba622ae88`,
2026-10-19; its `reference_commit` field is `63bf2fd8fffc4ad4807bbc2f6aa5212a5126e07a`): the
SHA-256 of each dataset file as imported and of each thin wrapper as first committed. None of
those files is in this tree. The wrappers now ship in the dataset trees they compose, each with
its own record, and the manifest is kept as the import receipt those records cite.
`conversion_manifest.json`, `suite2_asset_manifest.json` and
`colliders/peg93_convex_parts/manifest.json` are NVIDIA-authored metadata.

## Modifications by NVIDIA

The 17 pegs are changed from the upstream CAD. NVIDIA's `convert_fmb_board571_pegs.py`
(CadQuery 2.8.0 / OCP 7.9.3.1; kept outside dextrah-unified) made these changes:

- extracted one body per file and triangulated it at 0.1 mm linear / 0.1 rad angular tolerance;
- converted millimetres to metres;
- moved each origin to the insertion-end cap's area centroid in X and Y, at the source bounding
  box's centre in Z (the full bounding-box centre for yaw order 1);
- authored USD physics: 0.08 kg mass, SDF collision at resolution 256, and Isaac's built-in
  `OmniPBR.mdl` material.

`conversion_manifest.json` records these settings and per-file results.

`USD/peg93.usd` and `USD/board571.usd` are changed from their CAD bodies: converted from
millimetres to metres; origin moved to the body's bounding-box centre, axes kept; triangulated
(208 and 1,792 triangles; the board mesh has open seams); USD rigid body with 0.1 kg mass, SDF
mesh collision and a material. There is no scale change, mirroring, added or removed part, or
re-modelling.

`colliders/peg93_convex_parts/parts.usda` is changed from `USD/peg93.usd`'s collision mesh
(`/peg93/baseLink/collisions`): NVIDIA's `scripts/assets/generate_convex_parts.py` (in
dextrah-unified) decomposed it with CoACD 1.0.7 into 14 parts and replaced each part by its convex hull,
kept in the peg's body frame and metres. `colliders/peg93_convex_parts/manifest.json` records the
source mesh and parts SHA-256, the part count and every decomposition setting.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `USD/*_peg_body*.usda` | FMB `peg.step` (above), converted by NVIDIA | CC BY 4.0 |
| `USD/peg93.usd` | FMB `peg.step` `Body93` (above), converted by NVIDIA | CC BY 4.0 |
| `USD/board571.usd` | FMB `peg_board.step` `Body57 (1)` (above), converted by NVIDIA | CC BY 4.0 |
| `colliders/peg93_convex_parts/parts.usda` | `USD/peg93.usd` (above), decomposed into convex parts by NVIDIA | CC BY 4.0 |
| `colliders/peg93_convex_parts/manifest.json` | NVIDIA decomposition receipt | CC BY 4.0 |
| `conversion_manifest.json` | NVIDIA conversion receipt | CC BY 4.0 |
| `suite2_asset_manifest.json` | NVIDIA import receipt | CC BY 4.0 |
