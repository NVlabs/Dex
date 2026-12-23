# Third-party materials

The software's root `LICENSE` covers NVIDIA's software. Included upstream code
retains its own terms and notices, listed in `NOTICE`, `licenses/` and `patches/`:

- Newton: `patches/newton_texture_updates.patch` adds a reset-time texture API to
  [Newton 1.9.0](https://github.com/newton-physics/newton/tree/v1.9.0)'s render
  context and camera (Copyright 2026 The Newton Developers, Apache-2.0).
  The license is retained in `patches/LICENSE-Newton`.
- Sharpa TacMap: Apache-2.0, with its Isaac Lab BSD-3-Clause notice, retained in
  `src/dextrah/tacmap_sensor/`.
- Robot actuator parameters: some joint armature, friction and PD-gain values in
  src/dextrah/assets/ and src/dextrah/robots/ are taken from MuJoCo Menagerie
  (google-deepmind/mujoco_menagerie: franka_fr3, flexiv_rizon4, sharpa_wave; Apache-2.0)
  and franka_ros (frankaemika/franka_ros; Apache-2.0). The comment beside each value
  names its upstream file.

Pretrained vision encoders are not bundled: the Rizon-Sharpa clutter lift's camera tasks
fetch their frozen encoder's weights from Hugging Face at the commit the task cfg pins
(`src/dextrah/envs/rizon_sharpa/clutter_lift/program_env_cfg.py`), under the upstream terms.
Both are Meta's DINOv3 or built on it, and loading either prints a notice naming the
[DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/):

- `facebook/dinov3-vits16plus-pretrain-lvd1689m` (the fixed-camera task): Meta's DINOv3
  ViT-S+/16, under the DINOv3 License. The repository is manually gated: Meta approves each
  Hugging Face account's access before its token can fetch the weights.
- `fovi-pytorch/fovi-dinov3-splus_omni-warped-cartesian_res-128_in1k` (the foveated task):
  published by the FOVI authors (arXiv:2602.03766), a rank-64 LoRA fine-tune of that
  DINOv3 ViT-S+/16 on ImageNet-1k through foveated images. The repository stays private
  until its release is approved, so only an account granted access can fetch it. Meta's
  weights in it are under the DINOv3 License; `LICENSE.md` in the repository names the terms of each part. Until
  then, the task can load an encoder you fine-tune with FOVI from its run folder
  ([tutorial](docs/manual/tutorial-fovidex.md#pretraining-your-own-foveated-encoder)),
  which is your own derivative of DINOv3 under the DINOv3 License. Loading it, the `fovi` package
  also reads the base model's `config.json` and `preprocessor_config.json` (not its weights)
  from the gated `facebook/dinov3-vits16plus-pretrain-lvd1689m` at that repository's default
  branch, not at a pinned commit, so the foveated task too needs a Meta-approved account.

The instruction text encoder is not bundled either: the clutter lift's four camera tasks (fixed
camera, foveated, and their tactile variants) fetch `nvidia/Cosmos3-Edge` from Hugging Face at
the commit dex-rl's `configs/blocks/encoders/instruction_tokens.yaml` pins, which their agent
cfgs in `src/dextrah/envs/rizon_sharpa/clutter_lift/agents/` include. The repository is public
and not gated; its model card names the
[OpenMDW 1.1 license](https://openmdw.ai/license/1-1/).

Robot geometry, objects, tactile maps, rest-pose banks and appearance assets are fetched
separately from the exact asset-tree revisions selected by the recipes and tests. They are
not bundled in the software source or wheel. `licenses/assets/PROVENANCE.json` maps those
revisions to their per-tree attribution records and legal-file hashes.
License, NOTICE and attribution text copies are retained in component directories
beside that index. Preserve each tree's attribution, copyright, modification and license files
with its payload.
The software license does not replace asset-specific terms.

The records identify unresolved per-image rights in the background collection and
restricted or unidentified original grants for some VisDex meshes. The retained
filtered texture attribution separates the identified CC0 subsets from mirrored
textures whose original per-file grants remain unverified; background images are
excluded from that texture export. These qualifications are recorded per tree in
the index; earlier public distribution or a collection-level license label does
not establish the missing underlying grants.
