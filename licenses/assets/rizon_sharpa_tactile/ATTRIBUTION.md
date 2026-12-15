# Rizon-Sharpa data files: sources

The Sharpa TacMap sensor maps, which the program's Sharpa tactile source reads at build. Every
Rizon-Sharpa recipe whose cell carries TacMap sensors loads them. `LICENSE` is the upstream
Apache License 2.0 text, verbatim. `NOTICE` is the upstream repository's NOTICE, verbatim; it
travels with the files as Apache-2.0 §4(d) asks, although its notice concerns Isaac Lab code in
that repository rather than these maps. Paths below are relative to this directory. The Python
modules beside them are source code, not part of this record.

## Upstream sources

| Part | Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- | --- |
| TacMap sensor point and normal maps | <https://github.com/sharpa-robotics/sharpa-tacmap>, `assets/tactilesensor_map/` | `e4f8827407e15625368ef0b9cf5a72c44304e16b` (2026-04-08, the repository's only commit) | Sharpa Group ("Copyright 2025 Sharpa Group" in the upstream `LICENSE`) | Apache-2.0 ([`LICENSE`](https://github.com/sharpa-robotics/sharpa-tacmap/blob/e4f8827407e15625368ef0b9cf5a72c44304e16b/LICENSE), git blob `6b630b7f64c643c820df5ece10eeefcd7b7ff185`; [`NOTICE`](https://github.com/sharpa-robotics/sharpa-tacmap/blob/e4f8827407e15625368ef0b9cf5a72c44304e16b/NOTICE), git blob `3acde5587447ff896184ee01d83a0485d000823f`) |

Files covered, each byte-identical to the upstream file of the same name (git blob, checked
2026-11-24):

| File | Git blob | SHA-256 |
| --- | --- | --- |
| `tactile/maps/tactileSensor_map_4F_normal_origin.npy` | `f0e97f0191d1892deb6a1ce63bde813850c5bcff` | `af8fd81dacb4b45b009f1806c59eebba31cb3f07ce1422031ab9a90969a6b708` |
| `tactile/maps/tactileSensor_map_4F_point_origin.npy` | `11de704dc8f4b5de779d1a88480e5bc02ae76a04` | `7c0c4685ba6ae3e849c2875fdb1323ef96a962f427adc64612d5a58e0e7b3f8b` |
| `tactile/maps/tactileSensor_map_TH_normal.npy` | `b16712616a47e09bb78d0feed6d6a42a66da0407` | `5fc140b821332299fbea7f85d7e4ee5f6c2faec713dcbe77d0bf1b574843ad1e` |
| `tactile/maps/tactileSensor_map_TH_point.npy` | `9b08307e2c2734e4ab52b55b4d8288ef874e2b60` | `e7d2ddaaf2b593d36e5ce8b9e2d1816ec0b424004ca74915742fff1bced65fc9` |

Commit `6eaef5d339` (2026-08-28) brought them into this repository, with the Sharpa TacMap code
port.

## Modifications by NVIDIA

None: the files are unmodified (Apache-2.0 §4(b) needs no change notice).

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `tactile/maps/*.npy` | sharpa-robotics/sharpa-tacmap `e4f88274` | Apache-2.0 |
