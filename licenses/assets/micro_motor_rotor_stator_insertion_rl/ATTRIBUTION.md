# Micro-motor rotor and stator: source

The record of this dataset tree, carried at its root. Paths below are relative to the tree root.

## Upstream sources

None: NVIDIA generated the dataset (below). The release recipe `rizon_sharpa_insertion_posttrain_motor_rotor_insertion_reduced_obs` reads it. dextrah-unified's FMB suite-2 asset manifest
(`suite2_asset_manifest.json` in the `fmb_objects` tree) records the SHA-256 of the file the task loads as
imported: `micro_motor_rotor_stator_insert_assembly.usd` `7882b02279d1383b31df5cf5479675c138d15cdc2398aefbdb4af4e5e13400ec`. This version holds the files listed below, copied unchanged from NVIDIA's internal
distribution on 2026-11-29; the source assembly matches the import hash.

**Generator:** NVIDIA generated the assembly (`micro_motor_rotor_stator_insert_assembly.usd`) with OpenAI GPT models under an NVIDIA account (the
release owner's statement, 2026-11-24). NVIDIA owns it and ships it under CC BY 4.0, the release's terms
for NVIDIA-authored task assets. `LICENSE` holds the Creative Commons Attribution 4.0
International legal code, verbatim from <https://creativecommons.org/licenses/by/4.0/legalcode.txt>
(retrieved 2026-11-24). The GPT model versions and generation runs were not recorded.

**Other files:** the local copy's other files are NVIDIA's, read 2026-11-24: the
`micro_motor_*.usda` layers reference the assembly, and `isaac_insertion_report.json` is the result
of an Isaac simulation check of its insertion. They ship under the same CC BY 4.0.

This record covers the four files listed below.

## Modifications by NVIDIA

Not applicable: NVIDIA made the files. The commits that use the dataset record no change to its files. The FMB
catalog and the task specs reference its files without changing them.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `micro_motor_rotor_stator_insert_assembly.usd` | NVIDIA, generated with OpenAI GPT models | CC BY 4.0 |
| `micro_motor_rotor.usda` | NVIDIA, USD layers that reference the generated assembly | CC BY 4.0 |
| `micro_motor_stator.usda` | NVIDIA, USD layers that reference the generated assembly | CC BY 4.0 |
| `isaac_insertion_report.json` | NVIDIA, an Isaac simulation check of the assembly's insertion | CC BY 4.0 |

The first row that matches a file applies.
