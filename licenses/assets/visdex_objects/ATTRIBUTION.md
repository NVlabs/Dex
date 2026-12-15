# VisDex object library

140 everyday and test-mesh objects from the Visual Dexterity object set, each as a URDF with
visual and collision meshes and sampled point clouds (`urdf/<id>/`) and a converted USD
(`USD/<id>/`), plus converted USDs of 12 primitive solids (`USD/{small,large}_*`). Paths below
are relative to this directory.

## Upstream sources

| Source | Revision | Copyright holder | Licence |
| --- | --- | --- | --- |
| [NVlabs/DEXTRAH](https://github.com/NVlabs/DEXTRAH/tree/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/dextrah_lab/assets/visdex_objects), `dextrah_lab/assets/visdex_objects`: the distribution this tree copies | `ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50` | NVIDIA (publisher; no other holder is named) | NVIDIA License; `LICENSE` is the repository's [`LICENSE`](https://github.com/NVlabs/DEXTRAH/blob/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/LICENSE), verbatim |
| Visual Dexterity object set: [Improbable-AI/dexenv](https://github.com/Improbable-AI/dexenv) and its asset archive [`taochenshh/dexenv` `assets.zip`](https://huggingface.co/datasets/taochenshh/dexenv), set `miscnet/train` | code `ad9634e9d26cf5555d18728244a58f5b412c1eb2`; dataset `ef52e43d0549ff0a9a42e2d7cba820bc92e67916` (`assets.zip` SHA-256 `72084aa5940475e8b1cc2523ebe1a1c8193af7bb40444782b1958ada04fb455c`) | Tao Chen, Megha Tippur, Siyang Wu, Vikash Kumar, Edward Adelson, Pulkit Agrawal (assemblers of the set) | MIT (repository and dataset card); `LICENSE.MIT-visual-dexterity` is the repository's `LICENSE` at that revision, verbatim (git blob `9a16e5693b87d70db0ee92c6257a850d0e65bda1`) |
| Original meshes of the set | per mesh, under *Originals of individual meshes* | per mesh, as below | per mesh, as below |

The Visual Dexterity paper (Chen et al., "Visual dexterity: In-hand reorientation of novel and
complex object shapes", *Science Robotics* 8(84), eadc9244, 2023,
[arXiv:2211.11744](https://arxiv.org/abs/2211.11744)) describes its 150 training objects as
collected from internet sources such as Google Scanned Objects, then centred and manually
scaled. The set publishes no per-object source list.

**Licence of this tree.** NVIDIA ships all 140 objects as the public DEXTRAH distribution did,
under the NVIDIA License that distribution carries (`LICENSE`). That licence covers NVIDIA's
modifications (see *Modifications by NVIDIA*). It permits use only non-commercially (for research
or evaluation) and with NVIDIA processors (§3.3), and redistribution must carry it (§3.1). It
does not replace the MIT terms of the Visual Dexterity set (`LICENSE.MIT-visual-dexterity`) or
the terms of each original below, which still apply to the meshes they cover; keep their
notices. The 14 meshes whose original is licensed share-alike (CC BY-SA 3.0, CC BY-NC-SA 3.0)
ship, with NVIDIA's adaptations of them, under that licence instead of the NVIDIA License.
`suzanne`, whose original is part of Blender's GPL-2.0-or-later source, ships with NVIDIA's
adaptation under GPL-2.0-or-later (`LICENSE.GPL-2.0`) instead of the NVIDIA License, by the
release owner's decision of 2026-11-27.
Several originals' terms allow only non-commercial use or forbid adaptations (the Thingiverse
NonCommercial and NoDerivs designs, the Stanford and Princeton gallery meshes); each is stated
with its mesh, and the release owner decided on 2026-11-27 to ship them as the public DEXTRAH
distribution did. For 28 meshes no original creator's grant is named: the five classic meshes
whose source states no terms and the 23 the set names no original for. Their rows say so; the
NVIDIA License and the set's MIT terms they carry convey no rights in a third party's original.

### Verification (2026-11-24)

- **Distribution.** Every file's bytes match the DEXTRAH revision above (Git tree
  `1a5805a8f1d5c576f18dadc3e9a3ce3c9dcd4df8`; Git LFS files compared after hydration). The internal
  import is `d2ffff670131b3a0801437f852a22af983e80cab` (2026-02-10); `4ec2fd9eef` moved the tree
  under `src/`. Neither changed a byte.
- **Visual Dexterity set.** All 140 `urdf/<id>` names exist in the archive's `miscnet/train` (150
  ids; the 10 it has beyond ours are ShapeNet-named). For each of the 140, `visual_model.obj`
  keeps the archive's vertex count, face list and UV coordinates, and differs by one constant
  translation (0.6–19.4 mm; per-vertex spread below 5e-15 m; no scale or rotation). The four point
  clouds are byte-identical. `model.urdf` differs only in robot and link names and mesh paths.
  The VHACD collision hull was recomputed (same vertex count for 34 ids, at most 28 vertices apart
  for the rest).
- **Primitives.** The 12 `USD/{small,large}_*` directories are not Visual Dexterity objects.
  Every file in them is byte-identical to the same path under
  [`dextrah_lab/assets/primitives/USD/`](https://github.com/NVlabs/DEXTRAH/tree/ebc08edafe5f7c5ad73dcb25ffa15e8d0353df50/dextrah_lab/assets/primitives)
  at the DEXTRAH revision above, and their `config.yaml` records the URDF-to-USD conversion with
  Isaac Lab's `UrdfConverter` (2025-01-09) from that directory's URDFs. Each mesh is a parametric
  solid fixed by its dimensions (12-triangle boxes; prisms with evenly spaced rim vertices), so the
  release records them as NVIDIA's work; no file names an outside model.

### Originals of individual meshes

Meshes were traced to a public original by geometry: the same face list up to a per-axis scale
and an offset (exact), or, where the original was simplified, a normalised surface distance.
Every scale below maps the original to the shipped mesh; the Visual Dexterity set applied it.

#### Google Scanned Objects (75 ids)

[Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/)
(Downs et al., ICRA 2022), version 1 of each model in the `GoogleResearch` collection on Gazebo
Fuel (`https://fuel.gazebosim.org/1.0/GoogleResearch/models/<model>/1/files/meshes/model.obj`).
Each `model.obj` states "Copyright 2020 Google LLC" and "This work is licensed under the
Creative Commons Attribution 4.0 International License"
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)); `LICENSE.CC-BY-4.0` holds that
licence's legal code, verbatim from <https://creativecommons.org/licenses/by/4.0/legalcode.txt>
(retrieved 2026-11-27). Every id below has the model's face list exactly, with a per-axis scale
and an offset (largest residual 3e-8 of the mesh size). The Visual Dexterity set scaled and
centred each mesh and derived a VHACD collision hull, point clouds and a URDF from it; see
*Modifications by NVIDIA* for the changes made since. The models' textures are not shipped.

| Id | Google Scanned Objects model | Scale |
| --- | --- | --- |
| `109zjaf9` | [`GEOMETRIC_SORTING_BOARD`](https://app.gazebosim.org/GoogleResearch/fuel/models/GEOMETRIC_SORTING_BOARD) | (0.7, 0.7, 1) |
| `14tegvzr` | [`ZX700_mzGbdP3u6JB`](https://app.gazebosim.org/GoogleResearch/fuel/models/ZX700_mzGbdP3u6JB) | (0.6, 0.5, 0.6) |
| `14yy2ntz` | [`MINI_FIRE_ENGINE`](https://app.gazebosim.org/GoogleResearch/fuel/models/MINI_FIRE_ENGINE) | (0.765, 0.7225, 0.7225) |
| `15igat3a` | [`FIRE_TRUCK`](https://app.gazebosim.org/GoogleResearch/fuel/models/FIRE_TRUCK) | (1.35, 1.08, 1.17) |
| `15vf293h` | [`adizero_F50_TRX_FG_LEA`](https://app.gazebosim.org/GoogleResearch/fuel/models/adizero_F50_TRX_FG_LEA) | (0.56, 0.48, 0.72) |
| `1990n9f3` | [`HELICOPTER`](https://app.gazebosim.org/GoogleResearch/fuel/models/HELICOPTER) | (1.6, 0.8, 1.04) |
| `1ewirxhn` | [`Transformers_Age_of_Extinction_Mega_1Step_Bumblebee_Figure`](https://app.gazebosim.org/GoogleResearch/fuel/models/Transformers_Age_of_Extinction_Mega_1Step_Bumblebee_Figure) | (0.6, 1, 0.5) |
| `1eyinyb5` | [`Thomas_Friends_Wooden_Railway_Porter_5JzRhMm3a9o`](https://app.gazebosim.org/GoogleResearch/fuel/models/Thomas_Friends_Wooden_Railway_Porter_5JzRhMm3a9o) | 1.5 |
| `1g0et6ly` | [`Toysmith_Windem_Up_Flippin_Animals_Dog`](https://app.gazebosim.org/GoogleResearch/fuel/models/Toysmith_Windem_Up_Flippin_Animals_Dog) | 2.4 |
| `1jfe0ivj` | [`50_BLOCKS`](https://app.gazebosim.org/GoogleResearch/fuel/models/50_BLOCKS) | (0.35, 0.35, 0.56) |
| `1m0lvpzs` | [`60_CONSTRUCTION_SET`](https://app.gazebosim.org/GoogleResearch/fuel/models/60_CONSTRUCTION_SET) | 0.4 |
| `1nbuaiv2` | [`Air_Hogs_Wind_Flyers_Set_Airplane_Red`](https://app.gazebosim.org/GoogleResearch/fuel/models/Air_Hogs_Wind_Flyers_Set_Airplane_Red) | (0.6, 0.6, 1.5) |
| `1r15trv7` | [`Sootheze_Toasty_Orca`](https://app.gazebosim.org/GoogleResearch/fuel/models/Sootheze_Toasty_Orca) | (0.28, 0.28, 0.42) |
| `1tj7jndn` | [`Unmellow_Yellow_Tieks_Neon_Patent_Leather_Ballet_Flats`](https://app.gazebosim.org/GoogleResearch/fuel/models/Unmellow_Yellow_Tieks_Neon_Patent_Leather_Ballet_Flats) | (0.8, 0.56, 0.8) |
| `1ty6ds00` | [`Ortho_Forward_Facing_CkAW6rL25xH`](https://app.gazebosim.org/GoogleResearch/fuel/models/Ortho_Forward_Facing_CkAW6rL25xH) | 0.35 |
| `1uujmwjg` | [`Thomas_Friends_Woodan_Railway_Henry`](https://app.gazebosim.org/GoogleResearch/fuel/models/Thomas_Friends_Woodan_Railway_Henry) | (0.7, 1.8, 1.8) |
| `1wdf56lx` | [`TURBOPROP_AIRPLANE_WITH_PILOT`](https://app.gazebosim.org/GoogleResearch/fuel/models/TURBOPROP_AIRPLANE_WITH_PILOT) | 1.36 |
| `1zfj1p7h` | [`ZX700_lYiwcTIekXk`](https://app.gazebosim.org/GoogleResearch/fuel/models/ZX700_lYiwcTIekXk) | 0.42 |
| `22m5hug5` | [`adizero_5Tool_25`](https://app.gazebosim.org/GoogleResearch/fuel/models/adizero_5Tool_25) | 0.48 |
| `270o9y3w` | [`Great_Dinos_Triceratops_Toy`](https://app.gazebosim.org/GoogleResearch/fuel/models/Great_Dinos_Triceratops_Toy) | 1.8 |
| `287iao38` | [`UGG_Jena_Womens_Java_7`](https://app.gazebosim.org/GoogleResearch/fuel/models/UGG_Jena_Womens_Java_7) | (0.64, 0.48, 0.32) |
| `289li1wu` | [`Ortho_Forward_Facing_3Q6J2oKJD92`](https://app.gazebosim.org/GoogleResearch/fuel/models/Ortho_Forward_Facing_3Q6J2oKJD92) | 0.525 |
| `28mwabnr` | [`Schleich_African_Black_Rhino`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_African_Black_Rhino) | (1.19, 0.91, 1.19) |
| `2cizm7l0` | [`Elephant`](https://app.gazebosim.org/GoogleResearch/fuel/models/Elephant) | 0.455 |
| `2dvafvp8` | [`Shark`](https://app.gazebosim.org/GoogleResearch/fuel/models/Shark) | 0.35 |
| `2e5nsrxv` | [`SANDWICH_MEAL`](https://app.gazebosim.org/GoogleResearch/fuel/models/SANDWICH_MEAL) | (0.9, 0.9, 1.53) |
| `2h0dnrqc` | [`CHICKEN_RACER`](https://app.gazebosim.org/GoogleResearch/fuel/models/CHICKEN_RACER) | 1.3125 |
| `2heuqu29` | [`Animal_Planet_Foam_2Headed_Dragon`](https://app.gazebosim.org/GoogleResearch/fuel/models/Animal_Planet_Foam_2Headed_Dragon) | (0.8, 0.32, 0.4) |
| `2j58s31j` | [`JA_Henckels_International_Premio_Cutlery_Block_Set_14Piece`](https://app.gazebosim.org/GoogleResearch/fuel/models/JA_Henckels_International_Premio_Cutlery_Block_Set_14Piece) | (0.65, 0.375, 0.375) |
| `2kp2e9k7` | [`Hilary`](https://app.gazebosim.org/GoogleResearch/fuel/models/Hilary) | 0.56 |
| `2lw48chs` | [`ZigKick_Hoops`](https://app.gazebosim.org/GoogleResearch/fuel/models/ZigKick_Hoops) | 0.455 |
| `2m8qcihk` | [`MINI_ROLLER`](https://app.gazebosim.org/GoogleResearch/fuel/models/MINI_ROLLER) | 0.9 |
| `2mr8zfyr` | [`Schleich_Therizinosaurus_ln9cruulPqc`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Therizinosaurus_ln9cruulPqc) | (0.9, 0.72, 0.63) |
| `2s7uzs0i` | [`Dino_4`](https://app.gazebosim.org/GoogleResearch/fuel/models/Dino_4) | (0.975, 1.5, 0.975) |
| `2shrtkht` | [`Ortho_Forward_Facing_QCaor9ImJ2G`](https://app.gazebosim.org/GoogleResearch/fuel/models/Ortho_Forward_Facing_QCaor9ImJ2G) | 0.55 |
| `2tuxeamu` | [`Squirrel`](https://app.gazebosim.org/GoogleResearch/fuel/models/Squirrel) | 0.82 |
| `2ufxislr` | [`MINI_EXCAVATOR`](https://app.gazebosim.org/GoogleResearch/fuel/models/MINI_EXCAVATOR) | 0.8 |
| `2vt6yo8f` | [`REEF_BANTU`](https://app.gazebosim.org/GoogleResearch/fuel/models/REEF_BANTU) | 0.48 |
| `2vyluscx` | [`Nickelodeon_Teenage_Mutant_Ninja_Turtles_Michelangelo`](https://app.gazebosim.org/GoogleResearch/fuel/models/Nickelodeon_Teenage_Mutant_Ninja_Turtles_Michelangelo) | (0.96, 1.6, 1.12) |
| `2wouwuvr` | [`Circo_Fish_Toothbrush_Holder_14995988`](https://app.gazebosim.org/GoogleResearch/fuel/models/Circo_Fish_Toothbrush_Holder_14995988) | 0.8 |
| `31ng0zy5` | [`Transformers_Age_of_Extinction_Stomp_and_Chomp_Grimlock_Figure`](https://app.gazebosim.org/GoogleResearch/fuel/models/Transformers_Age_of_Extinction_Stomp_and_Chomp_Grimlock_Figure) | (0.325, 0.26, 0.325) |
| `33o1zhw3` | [`Womens_Betty_Chukka_Boot_in_Grey_Jersey_Sequin`](https://app.gazebosim.org/GoogleResearch/fuel/models/Womens_Betty_Chukka_Boot_in_Grey_Jersey_Sequin) | 0.52 |
| `34gw8w1t` | [`Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White`](https://app.gazebosim.org/GoogleResearch/fuel/models/Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White) | 0.8 |
| `3ebm2mp0` | [`Threshold_Porcelain_Pitcher_White`](https://app.gazebosim.org/GoogleResearch/fuel/models/Threshold_Porcelain_Pitcher_White) | (0.52, 0.52, 0.45) |
| `3esofzxq` | [`Nickelodeon_Teenage_Mutant_Ninja_Turtles_Raphael`](https://app.gazebosim.org/GoogleResearch/fuel/models/Nickelodeon_Teenage_Mutant_Ninja_Turtles_Raphael) | (1.35, 1.35, 0.9) |
| `3fgqq66s` | [`Nintendo_Mario_Action_Figure`](https://app.gazebosim.org/GoogleResearch/fuel/models/Nintendo_Mario_Action_Figure) | (1.8, 1.8, 1.26) |
| `3ggttg56` | [`Schleich_Spinosaurus_Action_Figure`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Spinosaurus_Action_Figure) | (1.125, 0.525, 0.75) |
| `3j0ns1no` | [`Timberland_Womens_Waterproof_Nellie_Chukka_Double`](https://app.gazebosim.org/GoogleResearch/fuel/models/Timberland_Womens_Waterproof_Nellie_Chukka_Double) | 0.48 |
| `3jr1ae72` | [`3D_Dollhouse_Sofa`](https://app.gazebosim.org/GoogleResearch/fuel/models/3D_Dollhouse_Sofa) | (0.6, 0.8, 0.8) |
| `3nrnrf6s` | [`ZX700_mf9Pc06uL06`](https://app.gazebosim.org/GoogleResearch/fuel/models/ZX700_mf9Pc06uL06) | 0.42 |
| `3pcsmb0n` | [`Dog`](https://app.gazebosim.org/GoogleResearch/fuel/models/Dog) | 0.6 |
| `3pysd9m5` | [`Thomas_Friends_Wooden_Railway_Talking_Thomas_z7yi7UFHJRj`](https://app.gazebosim.org/GoogleResearch/fuel/models/Thomas_Friends_Wooden_Railway_Talking_Thomas_z7yi7UFHJRj) | 1.6 |
| `3q783q28` | [`Threshold_Porcelain_Teapot_White`](https://app.gazebosim.org/GoogleResearch/fuel/models/Threshold_Porcelain_Teapot_White) | 0.6 |
| `3rfhrd9i` | [`Womens_Betty_Chukka_Boot_in_Salt_Washed_Red_AL2YrOt9CRy`](https://app.gazebosim.org/GoogleResearch/fuel/models/Womens_Betty_Chukka_Boot_in_Salt_Washed_Red_AL2YrOt9CRy) | 0.63 |
| `3smwquag` | [`Ortho_Forward_Facing`](https://app.gazebosim.org/GoogleResearch/fuel/models/Ortho_Forward_Facing) | 0.52 |
| `3spj876b` | [`Granimals_20_Wooden_ABC_Blocks_Wagon_g2TinmUGGHI`](https://app.gazebosim.org/GoogleResearch/fuel/models/Granimals_20_Wooden_ABC_Blocks_Wagon_g2TinmUGGHI) | (0.72, 1.3, 1.3) |
| `84phlf0m` | [`Womens_Sequin_Bahama_in_White_Sequin_XoR8xTlxj1g`](https://app.gazebosim.org/GoogleResearch/fuel/models/Womens_Sequin_Bahama_in_White_Sequin_XoR8xTlxj1g) | (0.8, 0.56, 0.64) |
| `bgdxgad8` | [`Schleich_S_Bayala_Unicorn_70432`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_S_Bayala_Unicorn_70432) | (2, 1, 1.2) |
| `bu2f4tch` | [`OXO_Soft_Works_Can_Opener_SnapLock`](https://app.gazebosim.org/GoogleResearch/fuel/models/OXO_Soft_Works_Can_Opener_SnapLock) | (0.7, 1.19, 1.19) |
| `d09hdpv7` | [`PUNCH_DROP_TjicLPMqLvz`](https://app.gazebosim.org/GoogleResearch/fuel/models/PUNCH_DROP_TjicLPMqLvz) | 0.56 |
| `dpdmbpri` | [`Squirt_Strain_Fruit_Basket`](https://app.gazebosim.org/GoogleResearch/fuel/models/Squirt_Strain_Fruit_Basket) | 0.9 |
| `dsbyipk4` | [`Sootheze_Cold_Therapy_Elephant`](https://app.gazebosim.org/GoogleResearch/fuel/models/Sootheze_Cold_Therapy_Elephant) | 0.42 |
| `dtjiquy4` | [`Womens_Bluefish_2Eye_Boat_Shoe_in_Linen_Natural_Sparkle_Suede_kqi81aojcOR`](https://app.gazebosim.org/GoogleResearch/fuel/models/Womens_Bluefish_2Eye_Boat_Shoe_in_Linen_Natural_Sparkle_Suede_kqi81aojcOR) | (0.6, 1, 1) |
| `fass883r` | [`Racoon`](https://app.gazebosim.org/GoogleResearch/fuel/models/Racoon) | (0.56, 0.4, 0.56) |
| `gs34dkf1` | [`My_First_Wiggle_Crocodile`](https://app.gazebosim.org/GoogleResearch/fuel/models/My_First_Wiggle_Crocodile) | (0.64, 1.28, 1.28) |
| `itgowqmn` | [`SCHOOL_BUS`](https://app.gazebosim.org/GoogleResearch/fuel/models/SCHOOL_BUS) | (1.84, 1.28, 1.6) |
| `j649ebll` | [`Reebok_ZIGSTORM`](https://app.gazebosim.org/GoogleResearch/fuel/models/Reebok_ZIGSTORM) | (0.51, 0.765, 0.765) |
| `lh0nc4xq` | [`Schleich_Allosaurus`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Allosaurus) | (1.2, 0.64, 0.8) |
| `ltrarmqq` | [`Schleich_Bald_Eagle`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Bald_Eagle) | 1.44 |
| `qrux8ztl` | [`Dino_5`](https://app.gazebosim.org/GoogleResearch/fuel/models/Dino_5) | (0.63, 0.9, 0.9) |
| `qsuvxmny` | [`adistar_boost_m`](https://app.gazebosim.org/GoogleResearch/fuel/models/adistar_boost_m) | (0.595, 0.425, 0.595) |
| `tr3e4tbm` | [`Schleich_Lion_Action_Figure`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Lion_Action_Figure) | (1.04, 1.84, 1.6) |
| `w8jm91ti` | [`Vtech_Roll_Learn_Turtle`](https://app.gazebosim.org/GoogleResearch/fuel/models/Vtech_Roll_Learn_Turtle) | 0.56 |
| `z73ltdbb` | [`Schleich_Hereford_Bull`](https://app.gazebosim.org/GoogleResearch/fuel/models/Schleich_Hereford_Bull) | (1.6, 1.04, 1.12) |
| `ze3p8lam` | [`Sonny_School_Bus`](https://app.gazebosim.org/GoogleResearch/fuel/models/Sonny_School_Bus) | 0.5 |

#### Thingiverse (27 ids)

Thingiverse designs, through the [Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/2d5d3b2f3cd3711028ad75b12788c13b25559ec6)
dataset (revision `2d5d3b2f3cd3711028ad75b12788c13b25559ec6`), whose file id each shipped id is.
The creator is the author named, and each design is licensed under the Creative Commons licence
its page links in the archived capture given:
[CC BY 3.0](https://creativecommons.org/licenses/by/3.0/),
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/),
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/),
[CC BY-NC-ND 3.0](https://creativecommons.org/licenses/by-nc-nd/3.0/) or
[CC BY-ND 3.0](https://creativecommons.org/licenses/by-nd/3.0/). Their legal codes are
`LICENSE.CC-BY-3.0`, `LICENSE.CC-BY-SA-3.0`, `LICENSE.CC-BY-NC-SA-3.0`,
`LICENSE.CC-BY-NC-ND-3.0` and `LICENSE.CC-BY-ND-3.0`, verbatim from
`https://creativecommons.org/licenses/<licence>/3.0/legalcode.txt` (retrieved 2026-11-27). The
share-alike licences require an adaptation to carry the same licence, so those meshes ship under
them (see *Files*); the NonCommercial licences allow no commercial use, and the NoDerivs
licences allow sharing only unadapted copies. The three NoDerivs meshes (`116867`, `116873`,
`415278`) ship adapted (scaled, translated, with a recomputed collision hull), by the release
owner's decision under *Licence of this tree*. An exact mesh has the design file's face list with
a per-axis scale; a simplified one is a reduced mesh of it (bidirectional sampled surface
distance: mean below 0.14 mm, largest sample 1.52 mm). Changes are those described for Google
Scanned Objects above.

| Id | Thing | Author | Match | Licence | Licence capture |
| --- | --- | --- | --- | --- | --- |
| `104738` | [36554: Advent Calendar](https://www.thingiverse.com/thing:36554) | pleppik | exact | CC BY 3.0 | [20121207082108](https://web.archive.org/web/20121207082108/http://www.thingiverse.com/thing:36554) |
| `110699` | [38863: Mumble the Abominable Snow Monster](https://www.thingiverse.com/thing:38863) | ProtoParadigm | exact | CC BY 3.0 | [20130314122636](https://web.archive.org/web/20130314122636/http://www.thingiverse.com/thing:38863) |
| `116867` | [41740: Pocket-Tactics: Legion of the High King against the Tribes of the Dark Forest (Version 2)](https://www.thingiverse.com/thing:41740) | dutchmogul | exact | CC BY-NC-ND 3.0 | [20130114221331](https://web.archive.org/web/20130114221331/http://www.thingiverse.com/thing:41740) |
| `116873` | [41740: Pocket-Tactics: Legion of the High King against the Tribes of the Dark Forest (Version 2)](https://www.thingiverse.com/thing:41740) | dutchmogul | exact | CC BY-NC-ND 3.0 | [20130114221331](https://web.archive.org/web/20130114221331/http://www.thingiverse.com/thing:41740) |
| `203289` | [92172: George R. R. Martin's Cyvasse (unofficial game)](https://www.thingiverse.com/thing:92172) | dutchmogul | exact | CC BY-NC-SA 3.0 | [20130523064408](https://web.archive.org/web/20130523064408/http://www.thingiverse.com/thing:92172) |
| `206038` | [93971: 7 inch vinyl adapter-Thomas-daft punk](https://www.thingiverse.com/thing:93971) | kogiel-mogiel | simplified | CC BY 3.0 | [20130615020159](https://web.archive.org/web/20130615020159/http://www.thingiverse.com/thing:93971) |
| `208741` | [95721: Wooly Sheep](https://www.thingiverse.com/thing:95721) | pmoews | exact | CC BY 3.0 | [20130609112140](https://web.archive.org/web/20130609112140/http://www.thingiverse.com/thing:95721) |
| `282141` | [143636: Sir Occulum Tanberry  28mm Miniature](https://www.thingiverse.com/thing:143636) | dutchmogul | exact | CC BY-SA 3.0 | [20130927190134](https://web.archive.org/web/20130927190134/http://www.thingiverse.com/thing:143636) |
| `285603` | [146400: Spoonriders](https://www.thingiverse.com/thing:146400) | JuliaTruchsess | exact | CC BY-SA 3.0 | [20130909021842](https://web.archive.org/web/20130909021842/http://www.thingiverse.com/thing:146400) |
| `285606` | [146400: Spoonriders](https://www.thingiverse.com/thing:146400) | JuliaTruchsess | exact | CC BY-SA 3.0 | [20130909021842](https://web.archive.org/web/20130909021842/http://www.thingiverse.com/thing:146400) |
| `288447` | [146400: Spoonriders](https://www.thingiverse.com/thing:146400) | JuliaTruchsess | exact | CC BY-SA 3.0 | [20130909021842](https://web.archive.org/web/20130909021842/http://www.thingiverse.com/thing:146400) |
| `313444` | [163032: Waving Cat](https://www.thingiverse.com/thing:163032) | bourbon_and_cigars | simplified | CC BY 3.0 | [20131020051042](https://web.archive.org/web/20131020051042/http://www.thingiverse.com/thing:163032) |
| `37280` | [11654: R. Maker - Mark I](https://www.thingiverse.com/thing:11654) | Mr_MegaTronic | exact | CC BY-SA 3.0 | [20110926091624](https://web.archive.org/web/20110926091624/http://www.thingiverse.com/thing:11654) |
| `37384` | [11705: Squirrel](https://www.thingiverse.com/thing:11705) | MBCook | exact | CC BY-SA 3.0 | [20110925045617](https://web.archive.org/web/20110925045617/http://www.thingiverse.com/thing:11705) |
| `37731` | [11810: Little Green Men (flying saucer pilots)](https://www.thingiverse.com/thing:11810) | gpvillamil | exact | CC BY-NC-SA 3.0 | [20111123133423](https://web.archive.org/web/20111123133423/http://www.thingiverse.com/thing:11810) |
| `37772` | [11810: Little Green Men (flying saucer pilots)](https://www.thingiverse.com/thing:11810) | gpvillamil | exact | CC BY-NC-SA 3.0 | [20111123133423](https://web.archive.org/web/20111123133423/http://www.thingiverse.com/thing:11810) |
| `39507` | [12227: Roal The Bratty Dragon Prototype](https://www.thingiverse.com/thing:12227) | SplotchyInk | simplified | CC BY 3.0 | [20120211151224](https://web.archive.org/web/20120211151224/http://www.thingiverse.com/thing:12227) |
| `398259` | [214747: Eddie the Ed](https://www.thingiverse.com/thing:214747) | Wickednin | simplified | CC BY-NC-SA 3.0 | [20140105053901](https://web.archive.org/web/20140105053901/http://www.thingiverse.com/thing:214747) |
| `415278` | [224878: DIABLO - Straight from Hell!](https://www.thingiverse.com/thing:224878) | Sculptor | exact | CC BY-ND 3.0 | [20140115055818](https://web.archive.org/web/20140115055818/http://www.thingiverse.com/thing:224878) |
| `44447` | [13592: Squirrelalope](https://www.thingiverse.com/thing:13592) | ZRex | exact | CC BY-SA 3.0 | [20111117005542](https://web.archive.org/web/20111117005542/http://www.thingiverse.com/thing:13592) |
| `55932` | [17090: Unicorn Head](https://www.thingiverse.com/thing:17090) | kellesabelle | exact | CC BY-SA 3.0 | [20120212104349](https://web.archive.org/web/20120212104349/http://www.thingiverse.com/thing:17090) |
| `56264` | [17204: Pet monster Valentine](https://www.thingiverse.com/thing:17204) | andreas | exact | CC BY-NC-SA 3.0 | [20130118205020](https://web.archive.org/web/20130118205020/http://www.thingiverse.com/thing:17204) |
| `59052` | [18218: Owl statue](https://www.thingiverse.com/thing:18218) | cushwa | exact | CC BY 3.0 | [20120301110833](https://web.archive.org/web/20120301110833/http://www.thingiverse.com/thing:18218) |
| `72879` | [24042: Marsyas](https://www.thingiverse.com/thing:24042) | met | simplified | CC BY-SA 3.0 | [20120605054712](https://web.archive.org/web/20120605054712/http://www.thingiverse.com/thing:24042) |
| `75443` | [25065: Ducky Swimming - Voice enabled version](https://www.thingiverse.com/thing:25065) | eried | exact | CC BY 3.0 | [20130222064630](https://web.archive.org/web/20130222064630/http://www.thingiverse.com/thing:25065) |
| `75658` | [25145: On Making Things Matter](https://www.thingiverse.com/thing:25145) | Moceri | exact | CC BY 3.0 | [20120621013243](https://web.archive.org/web/20120621013243/http://www.thingiverse.com/thing:25145) |
| `80597` | [27065: Escape From Leviathan](https://www.thingiverse.com/thing:27065) | MakerBot | exact | CC BY 3.0 | [20121229165753](https://web.archive.org/web/20121229165753/http://www.thingiverse.com/thing:27065) |

- `203289`: Thingi10K labels the design Attribution - Share Alike; its page links
  CC BY-NC-SA 3.0 in every capture read (2013–2015), which this record follows.
- `56264`: the page linked CC BY-SA 3.0 in 2012
  ([capture 20120214054029](https://web.archive.org/web/20120214054029/http://www.thingiverse.com/thing:17204))
  and CC BY-NC-SA 3.0 from 2013 on; this record follows the later licence.
- `37280`: the 2011 capture's licence line credits ErikJDurwoodII; Thingi10K names the author
  Mr_MegaTronic.

#### Three D Scans (2 ids)

[Three D Scans](https://threedscans.com/) publishes scans of museum sculptures. Its info page
stated "All scans can be downloaded and used without copyright restrictions"
([capture 2017-06-06](http://web.archive.org/web/20170606161328/http://threedscans.com/info/),
[capture 2022-01-24](http://web.archive.org/web/20220124163616/https://threedscans.com/info/)).
Both meshes are simplified copies: after PCA alignment and unit-RMS scaling, the symmetric
chamfer distance to the named scan is 0.03–0.04, against at least 0.18 to every other scan
compared.

| Id | Scan | Match | Sculpture |
| --- | --- | --- | --- |
| `sphinx` | [Sphinx 1](https://threedscans.com/belvedere/sphinx_1/), `Sphinx_1.stl.zip` (SHA-256 `285efb1e8b105634b30d8f24f25e9277e1450613ca57f724fdf07b98cb22ac67`) | simplified (2 795 212 → 75 470 triangles); chamfer 0.033 | Belvedere, Vienna |
| `Hundepaar` | [Gruppe mit zwei Windhunden](https://threedscans.com/ferdinandeum-innsbruck/gruppe-mit-zwei-windhunden/), `Hundepaar.OBJ.zip` (SHA-256 `a5b2c0b25d14e85b5bc4c5fde5b02db8ca79dde567e51aa3a645d626fd3767d0`) | simplified (1 609 874 → 21 234 triangles); chamfer 0.042 | Tiroler Landesmuseum Ferdinandeum, Innsbruck |

#### Classic test meshes (13 ids)

`common-3d-test-models` below is <https://github.com/alecjacobson/common-3d-test-models> at
revision `8a4f8642acaf43f9cd7b67858a1502e1055ef202`; it states no licence of its own and credits
the creators listed. "Exact" means the same triangles (for `suzanne` and `teapot` after merging
duplicate vertices). Decimated meshes are compared by normalised surface distance.

| Id | Original | Match | Creator / holder | Terms |
| --- | --- | --- | --- | --- |
| `spot` | [Keenan Crane's 3D model repository](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/#spot), `spot_triangulated.obj` | exact, uniform scale 0.075 | Keenan Crane | CC0-1.0 (public domain dedication) |
| `blub_triangulated` | [Keenan Crane's 3D model repository](https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/#blub), `blub_triangulated.obj` | exact, scale (0.06, 0.06, 0.045) | Keenan Crane | CC0-1.0 (public domain dedication) |
| `happy` | [Stanford 3D Scanning Repository](http://graphics.stanford.edu/data/3Dscanrep/) Happy Buddha, copy in common-3d-test-models `data/happy.obj` | exact to that copy, scale (1, 0.7, 1) | Stanford Computer Graphics Laboratory | Stanford repository terms, non-commercial with restricted uses (below): credit the lab, no commercial use or product for sale without its permission, and the restricted uses its section names |
| `lucy` | Stanford 3D Scanning Repository Lucy, decimated copy in common-3d-test-models `data/lucy.obj` | exact to that copy, scale (1e-4, 1.4e-4, 8e-5) | Stanford Computer Graphics Laboratory | Stanford repository terms, non-commercial with restricted uses (below): credit the lab, no commercial use or product for sale without its permission, and the restricted uses its section names |
| `xyzrgb_dragon` | Stanford 3D Scanning Repository XYZ RGB dragon (common-3d-test-models `data/xyzrgb_dragon.obj`) | decimated; normalised surface distance ≤ 0.7 % | XYZ RGB Inc., distributed by Stanford | Stanford repository terms, non-commercial with restricted uses (below): credit the lab, no commercial use or product for sale without its permission, and the restricted uses its section names |
| `cow` | [Princeton Suggestive Contour Gallery](https://gfx.cs.princeton.edu/proj/sugcon/models/) (common-3d-test-models `data/cow.obj`) | exact, scale (0.012, 0.015, 0.02) | Viewpoint Animation Engineering / Sun Microsystems | research and noncommercial use, per the Princeton gallery (below) |
| `horse` | Cyberware horse from the [Georgia Tech Large Geometric Models Archive](http://web.archive.org/web/20010126102500/https://www.cc.gatech.edu/projects/large_models/horse.html), also listed by the Princeton gallery (common-3d-test-models `data/horse.obj`) | decimated; normalised surface distance ≤ 0.3 % | Cyberware | research and noncommercial use, per the Princeton gallery (below) |
| `suzanne` | Blender's built-in monkey mesh (common-3d-test-models `data/suzanne.obj`) | exact, uniform scale 0.05 | Blender Authors | GPL-2.0-or-later (Blender's source, below) |
| `cheburashka` | common-3d-test-models `data/cheburashka.obj` | exact, scale (0.14, 0.14, 0.2) | "Ilya Baran(?)" per that repository | none stated |
| `homer` | common-3d-test-models `data/homer.obj` | exact, scale (0.2, 0.16, 0.3) | "Unclear; Pierre Alliez sent this .zip, doesn't recall soucre" per that repository | none stated |
| `igea` | common-3d-test-models `data/igea.obj` | decimated; normalised surface distance ≤ 0.4 % | Cyberware per that repository | none stated |
| `ogre` | common-3d-test-models `data/ogre.obj` (9 unreferenced vertices removed) | exact, scale (0.004, 0.004, 0.008) | Kiaran Ritchie per that repository | none stated |
| `teapot` | Utah teapot, common-3d-test-models `data/teapot.obj` | exact, uniform scale 0.02 | Martin Newell | none stated |

`LICENSE.CC0-1.0` holds the CC0 1.0 Universal legal code that covers `spot` and
`blub_triangulated`, verbatim from <https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt>
(retrieved 2026-11-27).

Terms of the originals, verbatim (retrieved 2026-11-27 unless a capture is linked):

- **Stanford 3D Scanning Repository** ([page](http://graphics.stanford.edu/data/3Dscanrep/)):
  "Please be sure to acknowledge the source of the data and models you take from this
  repository. In each of the listings below, we have cited the source of the range data and
  reconstructed models. You are welcome to use the data and models for research purposes. You
  are also welcome to mirror or redistribute them for free. Finally, you may publish images made
  using these models, or the images on this web site, in a scholarly article or book - as long as
  credit is given to the Stanford Computer Graphics Laboratory. However, such models or images
  are not to be used for commercial purposes, nor should they appear in a product for sale (with
  the exception of scholarly journals or books), without our permission." Its section
  "Inappropriate uses of these models" adds, of the Buddha, the dragon and Lucy among others:
  "Keep your renderings and other uses of these particular models in good taste. Don't animate
  or morph them, don't apply Boolean operators to them, and don't simulate nasty things
  happening to them (like breaking, exploding, melting, etc.)."
- **Princeton Suggestive Contour Gallery** ([page](https://gfx.cs.princeton.edu/proj/sugcon/models/)):
  "All models linked here are believed to be redistributable for research and noncommercial use,
  but remain under copyright by their creators and are collected here purely for convenience
  (standard disclaimers apply)."
- **Blender**: the monkey's 271 vertices and 250 faces are the `monkeyv` and `monkeyf` arrays of
  Blender's [`source/blender/bmesh/operators/bmo_primitive.cc`](https://projects.blender.org/blender/blender/src/commit/060cf86423cbefecacfd39cf6f1ea3713f322bbe/source/blender/bmesh/operators/bmo_primitive.cc)
  (revision `060cf86423cbefecacfd39cf6f1ea3713f322bbe`), whose header reads
  "SPDX-FileCopyrightText: 2023 Blender Authors" and "SPDX-License-Identifier: GPL-2.0-or-later".
  `LICENSE.GPL-2.0` is the GNU General Public License, version 2, verbatim from
  <https://www.gnu.org/licenses/old-licenses/gpl-2.0.txt> (retrieved 2026-11-27); "or later"
  lets a recipient choose a later version instead. Blender's
  [licence page](http://web.archive.org/web/20231202074108/https://www.blender.org/about/license/)
  (capture 2023-12-02) says "What you create with Blender is your sole property. All your
  artwork – images or movie files – including the .blend files and other data files Blender can
  write, is free for you to use as you like."; that covers what a user makes with Blender, not
  the meshes in Blender's own source.

#### Meshes the set names no original for (23 ids)

`beeth`, `15cfi6q3`, `167bezrq`, `1b0kr9wf`, `1ibe2g85`, `1sd7wetx`, `222ski37`, `2626okj4`,
`27gwxc0c`, `2c9t1nqg`, `2oiqpnts`, `2qdjfk43`, `2r2zr38b`, `30admsmv`, `35u04w7u`, `3tii6rqc`,
`apycoeg3`, `k987bt0z`, `m2wpphmn`, `pg5xvwno`, `t5n8oys5`, `xqmslxc8` and `xt0eyo4x` come from
the Visual Dexterity set, which names neither their original creator nor a grant from one. No
hashed id matches a Google Scanned Objects mesh (all 1 033 models, compared after per-axis
scaling, decimated or not), and `beeth` is not in Thingi10K, common-3d-test-models or Three D
Scans' Beethoven scans. They ship under the NVIDIA License and the set's MIT terms only.

## Modifications by NVIDIA

None in this repository. Before the DEXTRAH release, relative to the Visual Dexterity archive:
each mesh was translated by a constant offset, the VHACD collision hull recomputed, the URDF
names and mesh paths rewritten, and every object converted to USD with Isaac Lab's
`UrdfConverter` (`USD/<id>/config.yaml`; for example 2024-08-30 for `109zjaf9`), with materials
and `.asset_hash` files. 78 objects also carry a `material.mtl` (trimesh export) and a flat
1 × 1 grey `material_0.png` that the archive lacks although both copies of the OBJ name them.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `urdf/spot/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Keenan Crane | NVIDIA License (NVIDIA's modifications); MIT (set); CC0-1.0 (original) |
| `USD/spot/**` | as `urdf/spot/*`, converted to USD | NVIDIA License (NVIDIA's modifications); MIT (set); CC0-1.0 (original) |
| `urdf/blub_triangulated/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Keenan Crane | NVIDIA License (NVIDIA's modifications); MIT (set); CC0-1.0 (original) |
| `USD/blub_triangulated/**` | as `urdf/blub_triangulated/*`, converted to USD | NVIDIA License (NVIDIA's modifications); MIT (set); CC0-1.0 (original) |
| `*/109zjaf9/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/14tegvzr/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/14yy2ntz/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/15igat3a/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/15vf293h/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1990n9f3/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1ewirxhn/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1eyinyb5/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1g0et6ly/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1jfe0ivj/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1m0lvpzs/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1nbuaiv2/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1r15trv7/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1tj7jndn/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1ty6ds00/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1uujmwjg/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1wdf56lx/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/1zfj1p7h/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/22m5hug5/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/270o9y3w/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/287iao38/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/289li1wu/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/28mwabnr/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2cizm7l0/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2dvafvp8/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2e5nsrxv/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2h0dnrqc/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2heuqu29/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2j58s31j/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2kp2e9k7/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2lw48chs/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2m8qcihk/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2mr8zfyr/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2s7uzs0i/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2shrtkht/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2tuxeamu/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2ufxislr/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2vt6yo8f/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2vyluscx/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/2wouwuvr/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/31ng0zy5/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/33o1zhw3/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/34gw8w1t/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3ebm2mp0/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3esofzxq/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3fgqq66s/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3ggttg56/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3j0ns1no/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3jr1ae72/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3nrnrf6s/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3pcsmb0n/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3pysd9m5/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3q783q28/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3rfhrd9i/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3smwquag/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/3spj876b/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/84phlf0m/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/bgdxgad8/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/bu2f4tch/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/d09hdpv7/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/dpdmbpri/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/dsbyipk4/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/dtjiquy4/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/fass883r/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/gs34dkf1/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/itgowqmn/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/j649ebll/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/lh0nc4xq/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/ltrarmqq/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/qrux8ztl/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/qsuvxmny/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/tr3e4tbm/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/w8jm91ti/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/z73ltdbb/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/ze3p8lam/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Google Scanned Objects | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 4.0 (original) |
| `*/104738/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/110699/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/116867/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY-NC-ND 3.0 (original) |
| `*/116873/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY-NC-ND 3.0 (original) |
| `*/203289/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-NC-SA 3.0 (original and NVIDIA's adaptation) |
| `*/206038/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/208741/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/282141/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/285603/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/285606/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/288447/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/313444/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/37280/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/37384/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/37731/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-NC-SA 3.0 (original and NVIDIA's adaptation) |
| `*/37772/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-NC-SA 3.0 (original and NVIDIA's adaptation) |
| `*/39507/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/398259/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-NC-SA 3.0 (original and NVIDIA's adaptation) |
| `*/415278/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY-ND 3.0 (original) |
| `*/44447/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/55932/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/56264/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-NC-SA 3.0 (original and NVIDIA's adaptation) |
| `*/59052/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/72879/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | MIT (set); CC BY-SA 3.0 (original and NVIDIA's adaptation) |
| `*/75443/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/75658/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/80597/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Thingiverse | NVIDIA License (NVIDIA's modifications); MIT (set); CC BY 3.0 (original) |
| `*/sphinx/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Three D Scans | NVIDIA License (NVIDIA's modifications); MIT (set); Three D Scans terms, no copyright restrictions (original) |
| `*/Hundepaar/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Three D Scans | NVIDIA License (NVIDIA's modifications); MIT (set); Three D Scans terms, no copyright restrictions (original) |
| `*/happy/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Stanford | NVIDIA License (NVIDIA's modifications); MIT (set); Stanford repository terms, non-commercial with restricted uses (original) |
| `*/lucy/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Stanford | NVIDIA License (NVIDIA's modifications); MIT (set); Stanford repository terms, non-commercial with restricted uses (original) |
| `*/xyzrgb_dragon/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original XYZ RGB / Stanford | NVIDIA License (NVIDIA's modifications); MIT (set); Stanford repository terms, non-commercial with restricted uses (original) |
| `*/cow/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Viewpoint / Sun | NVIDIA License (NVIDIA's modifications); MIT (set); research and noncommercial use, per the Princeton gallery (original) |
| `*/horse/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Cyberware | NVIDIA License (NVIDIA's modifications); MIT (set); research and noncommercial use, per the Princeton gallery (original) |
| `*/suzanne/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Blender | MIT (set); GPL-2.0-or-later (original and NVIDIA's adaptation) |
| `*/cheburashka/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Ilya Baran(?), no grant named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/homer/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original unclear (Pierre Alliez's copy), no grant named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/igea/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Cyberware, no grant named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/ogre/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Kiaran Ritchie, no grant named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/teapot/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; original Martin Newell, no grant named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/15cfi6q3/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/167bezrq/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/1b0kr9wf/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/1ibe2g85/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/1sd7wetx/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/222ski37/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/2626okj4/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/27gwxc0c/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/2c9t1nqg/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/2oiqpnts/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/2qdjfk43/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/2r2zr38b/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/30admsmv/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/35u04w7u/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/3tii6rqc/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/apycoeg3/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/beeth/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/k987bt0z/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/m2wpphmn/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/pg5xvwno/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/t5n8oys5/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/xqmslxc8/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `*/xt0eyo4x/*` | NVlabs/DEXTRAH `ebc08edaf`; Visual Dexterity; no original named | NVIDIA License (NVIDIA's modifications); MIT (set); no grant from the original's creator |
| `USD/small_*/**` | NVlabs/DEXTRAH `ebc08edaf` `dextrah_lab/assets/primitives/USD/`; NVIDIA-authored | NVIDIA License |
| `USD/large_*/**` | NVlabs/DEXTRAH `ebc08edaf` `dextrah_lab/assets/primitives/USD/`; NVIDIA-authored | NVIDIA License |
| `LICENSE` | NVlabs/DEXTRAH `ebc08edaf` licence text | NVIDIA License text |
| `LICENSE.CC-BY-4.0` | Creative Commons legal code | CC BY 4.0 text |
| `LICENSE.CC-BY-3.0` | Creative Commons legal code | CC BY 3.0 text |
| `LICENSE.CC-BY-SA-3.0` | Creative Commons legal code | CC BY-SA 3.0 text |
| `LICENSE.CC-BY-NC-SA-3.0` | Creative Commons legal code | CC BY-NC-SA 3.0 text |
| `LICENSE.CC-BY-NC-ND-3.0` | Creative Commons legal code | CC BY-NC-ND 3.0 text |
| `LICENSE.CC-BY-ND-3.0` | Creative Commons legal code | CC BY-ND 3.0 text |
| `LICENSE.CC0-1.0` | Creative Commons legal code | CC0-1.0 text |
| `LICENSE.GPL-2.0` | GNU General Public License, version 2, from gnu.org | GPL-2.0-or-later text |
| `LICENSE.MIT-visual-dexterity` | Improbable-AI/dexenv `ad9634e9` licence text | MIT License text |

The first row that matches a file applies.
