# Distillation appearance assets

The record of the `distillation_textures` tree, carried at its root: the table, dome-light
and object textures of the distillation appearance assets. The `background_imgs/` images
are not in this tree, and their rows are left out. Paths below are relative to the tree
root. `LICENSE`
is the CC0 text for the eight matched Poly Haven HDRIs and the 70 individually
identified ambientCG table textures. `LICENSE.CC-BY-4.0` preserves the legal text
of the NVIDIA dataset's label; it is not independent verification of original rights.

## Source and revision

Local inventory measured 2026-11-24: 27,949 files, 7,583,729,197 bytes.
No source/import manifest, licence or attribution receipt was found in that tree.
Its immutable source revision and original import date are absent from the local copy.
This version holds the 489 texture files listed below, copied unchanged from NVIDIA's
internal distribution on 2026-11-29 and byte-identical to the 2026-11-24 local
inventory. The public distribution is pinned below.

| Set | Files / bytes | Source, copyright holder and terms |
| --- | --- | --- |
| `curated_table_textures` | 116 / 321,317,348 | 46 match the NVIDIA HF distribution by path, size and CRC32 and carry its CC BY 4.0 label, with original rights not re-verified; the other 70 are identified by the release owner as ambientCG textures, whose individual asset pages and 1K-JPG variants were verified below (CC0). |
| `dome_light_textures` | 24 / 783,234,111 | All match the NVIDIA HF distribution by path, size and CRC32. Eight also match Poly Haven's published MD5 and byte size; remaining sixteen do not match the current Poly Haven records. Details below. |
| `object_textures` | 349 / 5,537,782,456 | NVIDIA's published DEXTRAH texture dataset, CC BY 4.0 label; all match by path, size and CRC32. Its card supplies no per-file creator or rights manifest. Product names and KV identifiers do not establish rights to the scans, packaging art or textures. |

### NVIDIA Hugging Face distribution

The pinned [public DEXTRAH README](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/README.md)
links to [nvidia/dextrah_textures](https://huggingface.co/datasets/nvidia/dextrah_textures/tree/1136fa5714f7a027b2b3a3dc907b3165910f32eb).
At that revision, NVIDIA publishes `textures.zip` (8,380,074,075 bytes;
LFS SHA-256 `2a0c6411d11194ba094279866b38e4c8413d8fcff33accb6507417c084d58c31`).
Its [dataset card](https://huggingface.co/datasets/nvidia/dextrah_textures/blob/1136fa5714f7a027b2b3a3dc907b3165910f32eb/README.md)
contains a `cc-by-4.0` label, but no per-file source or rights manifest.

On 2026-11-24 the archive's central directory was read by HTTP range and compared
with the mounted tree. **27,879 local files match by relative path, byte size and
CRC32**, with no size/CRC mismatches; 70 local table textures are absent remotely.
This establishes distribution provenance at that comparison strength, not a
cryptographic comparison of every file or a verification of the complete archive's
advertised SHA-256. The full archive was not downloaded. Its additional
`background_imgs/voc_resized.tgz` is not present in the local inventory.
A seeded sample of 20 files extracted by HTTP range also matches local SHA-256
values (seed `20261124`, five entries smaller than 60 MB from each top-level
directory, excluding the `.tgz`). This cryptographic check covers the sample only.

The 46 matched table textures comprise 29 `*_BaseColor.png` files and 17 colour
images whose names start with lowercase letters. The other 70 table textures
are the separately credited ambientCG subset below; they are not part of the mirror.

NVIDIA is the public distributor; the original per-file copyright holders and
permissions in the mirrored subset remain unverified except for the eight matched
Poly Haven files. On 2026-11-24 the release owner approved a verbatim mirror of the
NVIDIA distribution with this statement:

> mirrored from nvidia/dextrah_textures as published by NVIDIA, CC BY 4.0 label, original rights not re-verified

This records the release decision and the distribution's label, not a new grant
over the underlying images, scans or packaging artwork. Preserve the matched files
unchanged when packaging. The comparison above establishes their identity only at
the stated strength; it does not certify the entire local tree as an exact archive
copy. `LICENSE.CC-BY-4.0` is the verbatim
[CC BY 4.0 legal text](https://creativecommons.org/licenses/by/4.0/legalcode.txt).

### Poly Haven matched subset

[Poly Haven's asset licence](https://polyhaven.com/license) declares its assets CC0 1.0.
The matching files' primary `/info/<asset_id>` records name **Sergej Majboroda** as
the author; publisher Poly Haven. `LICENSE` preserves the
[CC0 1.0 legal text](https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt).
Primary `/files/<asset_id>` records were retrieved on 2026-11-24, selecting
`hdri.4k.exr`. This is a dated primary-record match, not an invented upstream Git
revision. MD5 + byte size were compared to the local files; local SHA-256 values
below pin the exact audited content. No modification is established for this subset.
The sixteen nonmatches may be different revisions or transformations, but neither
explanation has been proved and their filenames are not used to assign CC0.

### ambientCG table textures

The release owner identified the 70 additional table textures as ambientCG assets
on 2026-11-24. On that date each asset page linked in the Files table was checked
individually: the ID exists, offers the `<id>_1K-JPG.zip` variant, and states CC0.
[ambientCG's licence page](https://docs.ambientcg.com/license/) applies CC0 1.0 to
its downloadable assets. Credit: **ambientCG**, with each material ID linked below.
The upstream publisher does not name another creator on the checked pages.

These are dated primary-source checks supporting the release owner's identification,
not byte matches inferred from filenames. The local files are PNGs bearing the
`_1K-JPG_Color.png` suffix; the advertised source packages are 1K-JPG variants.
Their conversion pipeline and original download revisions are not recorded, and
PNG-to-JPEG pixel equality was not checked. No specific historical source revision
or lossless conversion is claimed. `LICENSE` carries their CC0 legal text.

### Image sources and the dataset label

The [VOC2012 primary page](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/)
identifies Flickr-sourced images and distinguishes image copyright from database
rights. It does not provide a blanket redistribution licence for this resized pool.
The [SUN RGB-D primary page](https://rgbd.cs.princeton.edu/) identifies multiple
contributing datasets; it does not establish the identity/rights of our named files.
The mirrored images ship under NVIDIA's published CC BY 4.0 dataset label and
the release-owner mirror decision above; their original rights remain unverified.
The Files table records that distribution label, not an independently established
licence from each original image creator. Folder names and benchmark use supply
no additional evidence of those creators' permissions.

## Files

For the mirrored files, CC BY 4.0 below denotes NVIDIA's dataset label and the
release-owner mirror decision; original rights were not re-verified. CC0 is scoped
to the eight Poly Haven matches and the 70 ambientCG IDs explicitly listed here.
The Poly Haven rows are supported by primary MD5 and byte-size matches; the
ambientCG rows rely on release-owner identification and dated asset-page/variant
checks, without a local PNG-to-upstream JPEG pixel comparison.

[nvidia-textures]: https://huggingface.co/datasets/nvidia/dextrah_textures/tree/1136fa5714f7a027b2b3a3dc907b3165910f32eb

| Path | Source | Licence |
| --- | --- | --- |
| `curated_table_textures/*_BaseColor.png` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `curated_table_textures/[a-z]*.png` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `curated_table_textures/Planks001_1K-JPG_Color.png` | [ambientCG Planks001](https://ambientcg.com/view?id=Planks001) | CC0-1.0 |
| `curated_table_textures/Planks002_1K-JPG_Color.png` | [ambientCG Planks002](https://ambientcg.com/view?id=Planks002) | CC0-1.0 |
| `curated_table_textures/Planks003_1K-JPG_Color.png` | [ambientCG Planks003](https://ambientcg.com/view?id=Planks003) | CC0-1.0 |
| `curated_table_textures/Planks004_1K-JPG_Color.png` | [ambientCG Planks004](https://ambientcg.com/view?id=Planks004) | CC0-1.0 |
| `curated_table_textures/Planks005_1K-JPG_Color.png` | [ambientCG Planks005](https://ambientcg.com/view?id=Planks005) | CC0-1.0 |
| `curated_table_textures/Planks006_1K-JPG_Color.png` | [ambientCG Planks006](https://ambientcg.com/view?id=Planks006) | CC0-1.0 |
| `curated_table_textures/Planks007_1K-JPG_Color.png` | [ambientCG Planks007](https://ambientcg.com/view?id=Planks007) | CC0-1.0 |
| `curated_table_textures/Planks008_1K-JPG_Color.png` | [ambientCG Planks008](https://ambientcg.com/view?id=Planks008) | CC0-1.0 |
| `curated_table_textures/Planks009_1K-JPG_Color.png` | [ambientCG Planks009](https://ambientcg.com/view?id=Planks009) | CC0-1.0 |
| `curated_table_textures/Planks010_1K-JPG_Color.png` | [ambientCG Planks010](https://ambientcg.com/view?id=Planks010) | CC0-1.0 |
| `curated_table_textures/Planks011_1K-JPG_Color.png` | [ambientCG Planks011](https://ambientcg.com/view?id=Planks011) | CC0-1.0 |
| `curated_table_textures/Planks012_1K-JPG_Color.png` | [ambientCG Planks012](https://ambientcg.com/view?id=Planks012) | CC0-1.0 |
| `curated_table_textures/Planks013_1K-JPG_Color.png` | [ambientCG Planks013](https://ambientcg.com/view?id=Planks013) | CC0-1.0 |
| `curated_table_textures/Planks014_1K-JPG_Color.png` | [ambientCG Planks014](https://ambientcg.com/view?id=Planks014) | CC0-1.0 |
| `curated_table_textures/Planks015_1K-JPG_Color.png` | [ambientCG Planks015](https://ambientcg.com/view?id=Planks015) | CC0-1.0 |
| `curated_table_textures/Planks016_1K-JPG_Color.png` | [ambientCG Planks016](https://ambientcg.com/view?id=Planks016) | CC0-1.0 |
| `curated_table_textures/Planks017_1K-JPG_Color.png` | [ambientCG Planks017](https://ambientcg.com/view?id=Planks017) | CC0-1.0 |
| `curated_table_textures/Planks018_1K-JPG_Color.png` | [ambientCG Planks018](https://ambientcg.com/view?id=Planks018) | CC0-1.0 |
| `curated_table_textures/Planks019_1K-JPG_Color.png` | [ambientCG Planks019](https://ambientcg.com/view?id=Planks019) | CC0-1.0 |
| `curated_table_textures/Planks020_1K-JPG_Color.png` | [ambientCG Planks020](https://ambientcg.com/view?id=Planks020) | CC0-1.0 |
| `curated_table_textures/Planks021_1K-JPG_Color.png` | [ambientCG Planks021](https://ambientcg.com/view?id=Planks021) | CC0-1.0 |
| `curated_table_textures/Planks023A_1K-JPG_Color.png` | [ambientCG Planks023A](https://ambientcg.com/view?id=Planks023A) | CC0-1.0 |
| `curated_table_textures/Planks023B_1K-JPG_Color.png` | [ambientCG Planks023B](https://ambientcg.com/view?id=Planks023B) | CC0-1.0 |
| `curated_table_textures/Planks023C_1K-JPG_Color.png` | [ambientCG Planks023C](https://ambientcg.com/view?id=Planks023C) | CC0-1.0 |
| `curated_table_textures/Planks024A_1K-JPG_Color.png` | [ambientCG Planks024A](https://ambientcg.com/view?id=Planks024A) | CC0-1.0 |
| `curated_table_textures/Planks024B_1K-JPG_Color.png` | [ambientCG Planks024B](https://ambientcg.com/view?id=Planks024B) | CC0-1.0 |
| `curated_table_textures/Planks024C_1K-JPG_Color.png` | [ambientCG Planks024C](https://ambientcg.com/view?id=Planks024C) | CC0-1.0 |
| `curated_table_textures/Planks025A_1K-JPG_Color.png` | [ambientCG Planks025A](https://ambientcg.com/view?id=Planks025A) | CC0-1.0 |
| `curated_table_textures/Planks025B_1K-JPG_Color.png` | [ambientCG Planks025B](https://ambientcg.com/view?id=Planks025B) | CC0-1.0 |
| `curated_table_textures/Planks025C_1K-JPG_Color.png` | [ambientCG Planks025C](https://ambientcg.com/view?id=Planks025C) | CC0-1.0 |
| `curated_table_textures/Planks026A_1K-JPG_Color.png` | [ambientCG Planks026A](https://ambientcg.com/view?id=Planks026A) | CC0-1.0 |
| `curated_table_textures/Planks026B_1K-JPG_Color.png` | [ambientCG Planks026B](https://ambientcg.com/view?id=Planks026B) | CC0-1.0 |
| `curated_table_textures/Planks027A_1K-JPG_Color.png` | [ambientCG Planks027A](https://ambientcg.com/view?id=Planks027A) | CC0-1.0 |
| `curated_table_textures/Planks027B_1K-JPG_Color.png` | [ambientCG Planks027B](https://ambientcg.com/view?id=Planks027B) | CC0-1.0 |
| `curated_table_textures/Planks030A_1K-JPG_Color.png` | [ambientCG Planks030A](https://ambientcg.com/view?id=Planks030A) | CC0-1.0 |
| `curated_table_textures/Planks030B_1K-JPG_Color.png` | [ambientCG Planks030B](https://ambientcg.com/view?id=Planks030B) | CC0-1.0 |
| `curated_table_textures/Planks030C_1K-JPG_Color.png` | [ambientCG Planks030C](https://ambientcg.com/view?id=Planks030C) | CC0-1.0 |
| `curated_table_textures/Planks031A_1K-JPG_Color.png` | [ambientCG Planks031A](https://ambientcg.com/view?id=Planks031A) | CC0-1.0 |
| `curated_table_textures/Planks031B_1K-JPG_Color.png` | [ambientCG Planks031B](https://ambientcg.com/view?id=Planks031B) | CC0-1.0 |
| `curated_table_textures/Planks031C_1K-JPG_Color.png` | [ambientCG Planks031C](https://ambientcg.com/view?id=Planks031C) | CC0-1.0 |
| `curated_table_textures/Planks033A_1K-JPG_Color.png` | [ambientCG Planks033A](https://ambientcg.com/view?id=Planks033A) | CC0-1.0 |
| `curated_table_textures/Planks033B_1K-JPG_Color.png` | [ambientCG Planks033B](https://ambientcg.com/view?id=Planks033B) | CC0-1.0 |
| `curated_table_textures/Planks034A_1K-JPG_Color.png` | [ambientCG Planks034A](https://ambientcg.com/view?id=Planks034A) | CC0-1.0 |
| `curated_table_textures/Planks034B_1K-JPG_Color.png` | [ambientCG Planks034B](https://ambientcg.com/view?id=Planks034B) | CC0-1.0 |
| `curated_table_textures/Planks035A_1K-JPG_Color.png` | [ambientCG Planks035A](https://ambientcg.com/view?id=Planks035A) | CC0-1.0 |
| `curated_table_textures/Planks035B_1K-JPG_Color.png` | [ambientCG Planks035B](https://ambientcg.com/view?id=Planks035B) | CC0-1.0 |
| `curated_table_textures/Planks036A_1K-JPG_Color.png` | [ambientCG Planks036A](https://ambientcg.com/view?id=Planks036A) | CC0-1.0 |
| `curated_table_textures/Planks036B_1K-JPG_Color.png` | [ambientCG Planks036B](https://ambientcg.com/view?id=Planks036B) | CC0-1.0 |
| `curated_table_textures/Planks037A_1K-JPG_Color.png` | [ambientCG Planks037A](https://ambientcg.com/view?id=Planks037A) | CC0-1.0 |
| `curated_table_textures/Planks037B_1K-JPG_Color.png` | [ambientCG Planks037B](https://ambientcg.com/view?id=Planks037B) | CC0-1.0 |
| `curated_table_textures/Wood080_1K-JPG_Color.png` | [ambientCG Wood080](https://ambientcg.com/view?id=Wood080) | CC0-1.0 |
| `curated_table_textures/WoodFloor039_1K-JPG_Color.png` | [ambientCG WoodFloor039](https://ambientcg.com/view?id=WoodFloor039) | CC0-1.0 |
| `curated_table_textures/WoodFloor040_1K-JPG_Color.png` | [ambientCG WoodFloor040](https://ambientcg.com/view?id=WoodFloor040) | CC0-1.0 |
| `curated_table_textures/WoodFloor041_1K-JPG_Color.png` | [ambientCG WoodFloor041](https://ambientcg.com/view?id=WoodFloor041) | CC0-1.0 |
| `curated_table_textures/WoodFloor042_1K-JPG_Color.png` | [ambientCG WoodFloor042](https://ambientcg.com/view?id=WoodFloor042) | CC0-1.0 |
| `curated_table_textures/WoodFloor043_1K-JPG_Color.png` | [ambientCG WoodFloor043](https://ambientcg.com/view?id=WoodFloor043) | CC0-1.0 |
| `curated_table_textures/WoodFloor044_1K-JPG_Color.png` | [ambientCG WoodFloor044](https://ambientcg.com/view?id=WoodFloor044) | CC0-1.0 |
| `curated_table_textures/WoodFloor061_1K-JPG_Color.png` | [ambientCG WoodFloor061](https://ambientcg.com/view?id=WoodFloor061) | CC0-1.0 |
| `curated_table_textures/WoodFloor062_1K-JPG_Color.png` | [ambientCG WoodFloor062](https://ambientcg.com/view?id=WoodFloor062) | CC0-1.0 |
| `curated_table_textures/WoodFloor063_1K-JPG_Color.png` | [ambientCG WoodFloor063](https://ambientcg.com/view?id=WoodFloor063) | CC0-1.0 |
| `curated_table_textures/WoodFloor064_1K-JPG_Color.png` | [ambientCG WoodFloor064](https://ambientcg.com/view?id=WoodFloor064) | CC0-1.0 |
| `curated_table_textures/WoodSiding001_1K-JPG_Color.png` | [ambientCG WoodSiding001](https://ambientcg.com/view?id=WoodSiding001) | CC0-1.0 |
| `curated_table_textures/WoodSiding002_1K-JPG_Color.png` | [ambientCG WoodSiding002](https://ambientcg.com/view?id=WoodSiding002) | CC0-1.0 |
| `curated_table_textures/WoodSiding003_1K-JPG_Color.png` | [ambientCG WoodSiding003](https://ambientcg.com/view?id=WoodSiding003) | CC0-1.0 |
| `curated_table_textures/WoodSiding004_1K-JPG_Color.png` | [ambientCG WoodSiding004](https://ambientcg.com/view?id=WoodSiding004) | CC0-1.0 |
| `curated_table_textures/WoodSiding005_1K-JPG_Color.png` | [ambientCG WoodSiding005](https://ambientcg.com/view?id=WoodSiding005) | CC0-1.0 |
| `curated_table_textures/WoodSiding006_1K-JPG_Color.png` | [ambientCG WoodSiding006](https://ambientcg.com/view?id=WoodSiding006) | CC0-1.0 |
| `curated_table_textures/WoodSiding007_1K-JPG_Color.png` | [ambientCG WoodSiding007](https://ambientcg.com/view?id=WoodSiding007) | CC0-1.0 |
| `curated_table_textures/WoodSiding008_1K-JPG_Color.png` | [ambientCG WoodSiding008](https://ambientcg.com/view?id=WoodSiding008) | CC0-1.0 |
| `curated_table_textures/WoodSiding009_1K-JPG_Color.png` | [ambientCG WoodSiding009](https://ambientcg.com/view?id=WoodSiding009) | CC0-1.0 |
| `object_textures/**` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `LICENSE` | Creative Commons CC0 legal text; scope limited above | CC0-1.0 text |
| `LICENSE.CC-BY-4.0` | Creative Commons CC BY 4.0 legal text; dataset-label scope above | CC BY 4.0 text |
| `dome_light_textures/abandoned_construction_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/abandoned_construction) | CC0-1.0 |
| `dome_light_textures/basement_boxing_ring_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/basement_boxing_ring) | CC0-1.0 |
| `dome_light_textures/blocky_photo_studio_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/blue_photo_studio_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/blue_photo_studio) | CC0-1.0 |
| `dome_light_textures/brown_photostudio_01_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/brown_photostudio_06_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/brown_photostudio_06) | CC0-1.0 |
| `dome_light_textures/christmas_photo_studio_01_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/christmas_photo_studio_04_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/christmas_photo_studio_07_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/country_club_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/country_club) | CC0-1.0 |
| `dome_light_textures/distribution_board_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/distribution_board) | CC0-1.0 |
| `dome_light_textures/fireplace_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/large_corridor_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/large_corridor) | CC0-1.0 |
| `dome_light_textures/photo_studio_loft_hall_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/pine_attic_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/pretville_cinema_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/provence_studio_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/school_hall_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/small_workshop_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/studio_small_08_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/thatch_chapel_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/vestibule_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `dome_light_textures/wrestling_gym_4k.exr` | [Poly Haven / Sergej Majboroda](https://api.polyhaven.com/files/wrestling_gym) | CC0-1.0 |
| `dome_light_textures/yoga_room_4k.exr` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |

## Matched file fingerprints

| File | Bytes | Primary MD5 | Local SHA-256 |
| --- | --- | --- | --- |
| `abandoned_construction_4k.exr` | 25306147 | `81e5ee2878870fd6fc22e722cbbf05fb` | `cc1c4ec0eae27a768b1a7e80506f50ec831e13baef7d1ecef39e9059ce521f39` |
| `basement_boxing_ring_4k.exr` | 17689699 | `fd87ee1cd7541374047c5a4ac2bb893b` | `588a7a00e36f01c15741daa195cad66140aabbc1b65f231194faa18975b838f4` |
| `blue_photo_studio_4k.exr` | 21121173 | `dbe434a3e15027d21f37e833fc793b50` | `49128ff4e07b4dba09f1075cbc3abe59f560146ce22f12428f50d8a0fba87a37` |
| `brown_photostudio_06_4k.exr` | 17736247 | `be04ebfdfc387a4bbe342aa2c6ce3bec` | `a12e47626b33061d54be82e5fa0266fbc12a26375810eb519af1e18e3fca14f5` |
| `country_club_4k.exr` | 23594252 | `0a404cde3f267366e26e8905fd0c346f` | `d75d1f254bfa4d76cff686d13747780a898c779bf9e6eadd25585680bcf894b4` |
| `distribution_board_4k.exr` | 23390676 | `cfcab4ac17c4234fa92ffb4bb904f506` | `c38e7f53239696f3d201be37e65c2894df00a6b3b44862b86b9cf95a212a44cd` |
| `large_corridor_4k.exr` | 21156348 | `5941a8ea91dc1cb480ba39b1e59fbba9` | `b82442d369430750ff98f3e3d336c8db544f769a76be2bd29477b2fa6b587f0c` |
| `wrestling_gym_4k.exr` | 17402623 | `da030117d9faba276a2e848d430c7010` | `b34bc0892333b2432fc4bc39852658797a01f206b142304bc8233619f7d8b62c` |

## Modifications by NVIDIA

No asset bytes were changed for these records. Background names indicate
resizing/selection; the dataset card and local copy supply no transformation
receipt or input revisions. The NVIDIA-mirrored files are retained unchanged,
with the original-rights qualification above. Table/object curation, ambientCG
JPEG-to-PNG preparation and the sixteen different HDRI versions have no verified
modification history.
