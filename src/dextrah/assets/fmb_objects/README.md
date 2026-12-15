# Functional Manipulation Benchmark asset catalog

`catalog.json` is the runtime contract of the FMB object library: one entry per
asset, one per insertion relation. The files it describes are not in this
repository. Each asset entry names the asset tree that holds its USD (`tree`)
and the USD's path inside that tree (`usd_path`); a reader resolves the pair
through the run's tree binding (the recipe's `assets:` pins), and the file's
`sha256` is checked on first read. A task that selects an asset declares its
tree, so a run whose recipe does not pin it fails before training starts.

The `fmb_objects` tree holds the 18 board571 pegs, `board571.usd`, the
conversion and import receipts and the Newton collider cache; its root carries
its record (`ATTRIBUTION.md`, `LICENSE`). Two of its USD files, `peg93.usd` and
`board571.usd`, were introduced in `dex` commit
`5f8f6d7fd90b9c828366993cf158bebfcfb52382`, which records
`dextrah-lab-internal` as their immediate source; the historical medium-short
star came in commit `3af77ee9cee26de6c38503ea09abb9323df93d9c`. The current
star and the other 16 non-Body93 pegs are deterministic public-CAD derivatives,
completing the 18-peg board571 set (nine shapes, short and long).

The catalog also holds four internally sourced manipulation pairs from
`dex` commit `63bf2fd8fffc4ad4807bbc2f6aa5212a5126e07a`: LW
test tube/rack, S09 shoe/bookshelf design 12, micro-motor rotor/stator and the
power plug/socket. Each pair's thin wrappers (the default prim, the canonical
frame, the tube's material override) sit at the root of the dataset tree whose
geometry they reference, and its entries name that tree. The import receipt,
`suite2_asset_manifest.json` in the `fmb_objects` tree, records the source-file
hashes as imported. These datasets have NVIDIA-internal lineage; this catalog
does not claim that they are derivatives covered by the public FMB CC BY 4.0
license, and each tree's root record states its terms.

The public benchmark publishes its CAD files under CC BY 4.0:

- https://functional-manipulation-benchmark.github.io/files/index.html#materials-cad-files
- https://creativecommons.org/licenses/by/4.0/

`peg93.usd` and `board571.usd` derive from bodies of that public CAD release
(`peg.step` `Body93`, `peg_board.step` `Body57 (1)`) and ship under its license;
the tree's `ATTRIBUTION.md` records the derivation. The star's source body is
public `peg.step` `Body18`; the catalog retains the prior ADEPT asset's commit
and hash for audit, while the current star is regenerated from that body with
its origin on the fivefold symmetry axis. Future public-CAD conversions must
likewise record the upstream file hash, body-to-shape mapping, conversion tool
and settings, and derived USD hash.

`conversion_manifest.json` records those facts for the 17 generated USDA files,
including source/derived bounds, triangle counts, and SHA-256 digests. The USDA
files plus that manifest are the exported cache of the conversion: nothing at
training time touches the converter or its toolchain. The converter
(`convert_fmb_board571_pegs.py`, CadQuery 2.8.0 / OCP 7.9.3.1) lives outside
this repository with the asset-production tooling, per the asset policy (a
generator that brings an external CAD toolchain does not land in the training
repository). It regenerates the 17 files byte-for-byte from the
official `peg.step` (hash pinned in the manifest's `source_sha256`), verifies
that hash before reading, and does not regenerate the preserved `Body93`
asset (`peg93.usd`). `conversion_manifest.json` names its location.

`colliders/peg93_convex_parts/` in the tree is a second exported cache: the
Newton collider of `peg93.usd`, 14 convex parts (`parts.usda`) decomposed from
its `/peg93/baseLink/collisions` mesh, with `manifest.json` as the receipt
(source mesh and parts SHA-256, part count, frame, units, every CoACD setting,
the tool versions and the generator revision). Training reads only the cache,
and `load_convex_parts` refuses a manifest whose source mesh or parts digest
does not match. The generator, `scripts/assets/generate_convex_parts.py`, is
the one in-repo exception to the asset policy above. It runs offline only, reads
its source from a named tree root, and its one tool the project does not
otherwise install is CoACD 1.0.7. It stays here because it computes the
receipt's digests with the runtime loader's own `mesh_sha256` / `file_sha256`
(`program/mesh_colliders.py`), so the receipt and the check that reads
it share one definition. CoACD is not deterministic at a fixed seed, so
regeneration writes a new directory and publishes a new tree version.

Physical half-extents were measured from the union of each USD's collision
prims in default-prim local coordinates, in meters. They are the maximum
absolute local-coordinate extents around the asset root, so the box remains
honest for assets whose root is not their AABB center. The runtime
`keypoint_half_extents_m` generally uses the same box so normalized reposing
rewards use the object's natural pullback geometry. Round pegs instead use
`[0, 0, half_length]`, collapsing the eight fixed keypoint slots onto the two
insertion-axis endpoints so the keypoint metric is exactly yaw-invariant. The
larger historical FMB
reward box (`[0.05, 0.03, 0.20]` m) remains recorded under catalog provenance
for auditability but has no runtime role. Board world placement and selection of
an insertion relation remain task configuration, not intrinsic asset metadata.

Three placement fields describe how an asset stands and is held:

- Every asset declares `base_offset_m`, the nonnegative distance from its root
  opposite gravity to the first table-contact plane in the canonical standing
  orientation. This is distinct from the honest root-relative AABB: the shoe and
  three fixtures have bottom-rooted geometry and therefore use zero. The motor
  rotor uses `0.011635239` m, the collision-safe nose-to-root contact distance;
  the smaller broad-ring projection is not its table-support offset.
- Manipulated objects declare `grasp_offset_m`, a nonnegative displacement from
  the object root opposite `insertion_axis_local`. Existing FMB pegs retain the
  Kuka curriculum's 25 mm grasp offset; the four internal pairs keep the
  offsets their tasks were tuned with.
- Fixtures declare `footprint_xy_m`, their full table footprint in asset-local
  XY. Runtime applies the fixture's canonical quaternion and sampled yaw.

A relation may have a zero `insertion_depth_m`, for placement tasks such as the
shoe on the bookshelf top panel. `insertion_clearance_m` remains strictly
positive and is the positional tolerance floor used by the staged curriculum.

The `peg93_board571` insertion relation records the configured peg pose in
the board frame. Runtime code composes that full relative pose with the board's
per-episode position and yaw, so the peg remains seated in the same hole when
the fixture moves. Its `insertion_depth_m` is the named task constant for the
extract-and-insert curriculum; it is distinct from either asset's bounding box.
Its `insertion_clearance_m` is the 1.5 mm radial gap measured between peg93's
two 9.9 mm-radius lobes and board571's matching 11.4 mm-radius opening in the
shipped collision meshes.

Manipulated-object entries also define `yaw_symmetry_order`,
`insertion_axis_local`, `end_flip_symmetric`, and `end_flip_axis_local`. A
positive yaw order is the number of equivalent rotations about the insertion
axis; `0` is the sentinel for continuous yaw symmetry. `end_flip_symmetric` is
true only for an
unfeatured constant-cross-section prism whose geometry is invariant under a
180-degree transverse-axis rotation. For those objects, `end_flip_axis_local`
is one unit in-plane reflection axis of the cross-section; composing it with
the yaw group gives the full dihedral set. It is `null` when end flips are not
symmetries. The converter verifies the CAD classification from equal end-cap
areas and the absence of an interior cap, then reflects the insertion-end cap
across the plane spanned by the declared flip axis and local +Z and requires
coincident area.
The insertion axis is a directed unit vector in the USD/object local frame,
pointing from the peg body toward the end that enters the hole first.
The loader verifies that `canonical_quat_xyzw` maps it to world -Z. The
canonical seated relations establish local +Z as the directed insertion end.
For every peg with symmetry order `0` or greater than `1`, the USDA origin lies
on the insertion-end contour's area centroid, hence on its rotational symmetry
axis. `peg93` has order 1; the five-point star has order 5.
In particular, the re-origined odd-order Body18/Body40 stars and Body80/Body88
three-prong pegs have zero measured XY offset from that axis, so yaw-group
rotations do not translate their origins. The converter also rotates each cap
by one declared yaw-group step and requires coincident area.

The `star_peg_body18_board571` relation preserves the ADEPT-tested physical
placement for the medium-short star. Re-centering its USD origin from the AABB
center to the symmetry axis changes the equivalent origin position from
`[-0.07370, 0.00377, 0.025]` to `[-0.07370, 0.001852663, 0.025]`; the 180-degree
Y flip, 50 mm insertion depth, and 1.5 mm radial clearance are unchanged. The
star USDA is self-contained except for Isaac's builtin `OmniPBR.mdl` material.

`star_peg_body40_board571` (the long star) shares that hand-tuned seat XY:
both stars are one cross-section seated in one board hole, so their seat XY in
the board frame is the same value by construction, and the physically tested
one wins (the CAD-derived `[-0.073681373, 0.001446194]` sat 0.41 mm away in y,
the same real-board-versus-CAD y offset `peg93` shows against
`square_circle_peg_body73`). Only Z differs (half the body length).
The other 15 relations currently use their CAD design placements (with the
same origin compensation for the long star and both three-prong pegs). They are
valid geometry seeds, but their catalog provenance intentionally labels them pending
until `scripts/assets/smoketest_fmb_board571_catalog.py` passes the batched Isaac
spawn/seat/settle/contact sweep. The harness authors a static table-support
plane at the board's bottom face because all nine board slots are through-holes;
it thresholds lateral drift while recording the expected physical rest Z.
`peg93_board571` remains byte-for-byte/value unchanged; the star's physical
placement remains the hand-tuned reference.

The LW rack has 25 insertion relations, one for every well in its five
staggered rows. Row centers are at Y = -64, -32, 0, 32, and 64 mm; adjacent
wells are 32 mm apart in X, with alternating rows offset by 16 mm. The central
authored seat is row 2, column 2 at `(0.008, 0, 0.03225)` m. The other three
internal pairs each have one relation. Relation positions and quaternions are
fixture-relative: in particular, the motor and power-plug relations use identity
relative quaternions because their fixture canonical rotations already produce
the tasks' world goal attitudes. The power plug's raw fixture-local offset
`(-0.04785, -0.019, 0.034295)` m becomes
`(-0.019, 0.04785, 0.034295)` m after the socket's -90-degree canonical yaw.

| Shape | Short peg | Long peg | Yaw symmetry | End-flip symmetric | Flip axis |
|---|---|---|---:|:---:|---|
| rectangle | Body24 | Body45 | 2 | yes | local +X |
| round | Body16 | Body46 | continuous (`0`) | yes | local +X (arbitrary radial axis) |
| oval | Body27 | Body42 | 2 | yes | local +X |
| hexagon | Body17 | Body53 | 6 | yes | local +X |
| arch | Body25 | Body48 | 1 | yes | local +Y |
| square + circle | Body73 | Body93 (`peg93`) | 1 | no | `null` |
| double square | Body79 | Body94 | 2 | no | `null` |
| three prong | Body80 | Body88 | 3 | no | `null` |
| star | Body18 | Body40 | 5 | yes | local +Y (through a vertex) |
