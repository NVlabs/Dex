# Third-party materials

The software's root `LICENSE` covers NVIDIA's software. Included upstream code
retains its own terms and notices, listed in `NOTICE`, `licenses/` and `patches/`:

- Sharpa TacMap: Apache-2.0, with its Isaac Lab BSD-3-Clause notice, retained in
  `src/dextrah/tacmap_sensor/`.
- Robot actuator parameters: some joint armature, friction and PD-gain values in
  src/dextrah/assets/ and src/dextrah/robots/ are taken from MuJoCo Menagerie
  (google-deepmind/mujoco_menagerie: franka_fr3, flexiv_rizon4, sharpa_wave; Apache-2.0)
  and franka_ros (frankaemika/franka_ros; Apache-2.0). The comment beside each value
  names its upstream file.
- Warp package patch in `patches/`: Apache-2.0 (`patches/LICENSE-Warp`), for the version and change
  identified in the patch.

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
