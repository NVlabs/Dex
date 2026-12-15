# Distillation background images

The record of the `distillation_backgrounds` tree, carried at its root: the background images of the
distillation appearance assets (the textures are the `distillation_textures` tree). Paths
below are relative to the tree root. `LICENSE` preserves the legal text of the
NVIDIA dataset's label; it is not independent verification of original rights.

## Source and revision

This version holds the 27,460 background images of the distillation appearance assets,
copied unchanged from NVIDIA's internal distribution on 2026-11-29 and byte-identical to
the 2026-11-24 local inventory of `background_imgs/voc_resized`. No source/import manifest,
licence or attribution receipt was found in that inventory; its immutable source revision
and original import date are absent from the local copy. The public distribution is
pinned below.

| Set | Files / bytes | Source, copyright holder and terms |
| --- | --- | --- |
| `background_imgs/voc_resized` | 27,460 / 941,395,282 | NVIDIA's published DEXTRAH texture dataset, CC BY 4.0 label; all match by path, size and CRC32. Its card supplies no per-image creator or rights manifest. Names include VOC-style years and 10,335 SUN RGB-D-style train/test names. |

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

NVIDIA is the public distributor; the original per-file copyright holders and
permissions of the background images remain unverified. On 2026-11-24 the release owner approved a verbatim mirror of the
NVIDIA distribution with this statement:

> mirrored from nvidia/dextrah_textures as published by NVIDIA, CC BY 4.0 label, original rights not re-verified

This records the release decision and the distribution's label, not a new grant
over the underlying images, scans or packaging artwork. Preserve the matched files
unchanged when packaging. The comparison above establishes their identity only at
the stated strength; it does not certify the entire local tree as an exact archive
copy. `LICENSE` is the verbatim
[CC BY 4.0 legal text](https://creativecommons.org/licenses/by/4.0/legalcode.txt).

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

CC BY 4.0 below denotes NVIDIA's dataset label and the release-owner mirror decision;
original rights were not re-verified.

[nvidia-textures]: https://huggingface.co/datasets/nvidia/dextrah_textures/tree/1136fa5714f7a027b2b3a3dc907b3165910f32eb

| Path | Source | Licence |
| --- | --- | --- |
| `voc_resized/*/*.jpg` | [NVIDIA DEXTRAH texture dataset][nvidia-textures]; mirrored file | CC BY 4.0 label; original rights not re-verified |
| `LICENSE` | Creative Commons CC BY 4.0 legal text; dataset-label scope above | CC BY 4.0 text |

## Modifications by NVIDIA

No image bytes were changed. Background names indicate resizing/selection; the dataset
card and local copy supply no transformation receipt or input revisions. This tree moves
the flat `background_imgs/voc_resized/` folder into `voc_resized/000/` to `voc_resized/002/`,
contiguous runs of at most 9,500 of the sorted file names, because a Hugging Face
folder holds at most 10,000 entries. Sorting the relative paths yields the original name
order.
