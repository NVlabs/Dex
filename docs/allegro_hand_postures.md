# Allegro rest targets

The nine hand-only targets live beside `CURLED_Q` in
`src/dextrah/robots/kuka_allegro/constants.py`.

Each target is a list of **16 radians**, ordered by `HAND_JOINT_NAMES`:
index joints 0–3, middle 0–3, ring 0–3, thumb 0–3. This agrees with the fabric
configuration-space indices 7–22 and both Kuka-Allegro USDs. Do not use USD
traversal order (which is not joint-vector order).

| Constant | Index | Middle | Ring | Thumb |
| --- | --- | --- | --- | --- |
| `POINTER_OUT_Q` | 0, 0, 0, 0 | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | `CURLED_Q` thumb |
| `POINTER_MIDDLE_OUT_Q` | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 1.2, 1.4, 1.2 | `CURLED_Q` thumb |
| `THREE_FINGERS_OUT_Q` | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 | `CURLED_Q` thumb |
| `CLAW_Q` | 0, .3, .5, .3 | 0, .3, .5, .3 | 0, .3, .5, .3 | 1.5, .3, .8, .8 |
| `MIDDLE_OUT_Q` | 0, 1.2, 1.4, 1.2 | 0, 0, 0, 0 | 0, 1.2, 1.4, 1.2 | `CURLED_Q` thumb |
| `RING_OUT_Q` | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | 0, 0, 0, 0 | `CURLED_Q` thumb |
| `MIDDLE_RING_OUT_Q` | 0, 1.2, 1.4, 1.2 | 0, 0, 0, 0 | 0, 0, 0, 0 | `CURLED_Q` thumb |
| `THUMB_OUT_Q` | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | 1.5, 0, 0, 0 |
| `THUMB_ONLY_OUT_Q` | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | 0, 1.2, 1.4, 1.2 | 1.5, 0, 0, 0 |

The `CURLED_Q` thumb vector is `[1.5, 0.60147215, 0.33795027, 0.60845138]`.
`THREE_FINGERS_OUT_Q` intentionally equals `CURLED_Q`, without sharing
its mutable list. The historical name `CURLED_Q` does **not** mean all four
fingers are in a fist. Fully tucking the thumb against folded middle/ring
fingers causes collisions; these fist variants retain the clear `CURLED_Q` thumb.

The straight-thumb reach and thumb-only push variants share geometry, but are
separate list objects and mapping keys. Thumb joint 0 remains at 1.5 rad
(opposed base); the other three thumb joints are zero (straight). The thumb
extends mainly along **palm +Z, not +X**: its tip is at approximately
(-0.02745, -0.01648, 0.14721) m. All three long fingers retain the same full
`[0, 1.2, 1.4, 1.2]` fold used in the pointer fist. These are straight-thumb
targets, not bent-thumb variants aimed along the long-finger axis.

## Fingertips and reach points

`HAND_POSTURE_Q` maps the lowercase posture names (without `_Q`) to the
vectors. `HAND_POSTURE_FINGERTIPS_PALM` contains the four
`*_biotac_tip` **frame origins in meters in `palm_link`**, ordered
index/middle/ring/thumb, matching `FK_BODY_NAMES["primary"][1:]`.
Positive palm X is toward the straight fingers; positive Y is toward the ring.
The straight tips are at X ≈ 0.20 m; folded long-finger tips are at X ≈ 0.005 m.
Claw tips are all at positive X, with the long fingers partially flexed.

`HAND_POSTURE_ACTIVE_FINGERS` holds indices into those four tip rows, **not**
joint indices and **not** indices into the five-row palm-plus-tips tensor.
`HAND_POSTURE_REACH_POINT_PALM` derives their mean:

| Key | Active fingers | Nominal mean XYZ in `palm_link` (m) |
| --- | --- | --- |
| `pointer_out` | index | (0.1982684, -0.0491848, 0.0036932) |
| `pointer_middle_out` | index, middle | (0.1997033, -0.0202131, 0.0036932) |
| `three_fingers_out` | index, middle, ring | (0.1992261, 0.0087590, 0.0036932) |
| `claw` | index, middle, ring, thumb | (0.1232575, 0.0100026, 0.0790296) |
| `middle_out` | middle | (0.2011382, 0.0087587, 0.0036932) |
| `ring_out` | ring | (0.1982716, 0.0667030, 0.0036932) |
| `middle_ring_out` | middle, ring | (0.1997049, 0.0377309, 0.0036932) |
| `thumb_out` | thumb | (-0.0274486, -0.0164764, 0.1472119) |
| `thumb_only_out` | thumb | (-0.0274486, -0.0164764, 0.1472119) |

These snapshots describe the **rest target**, not the current hand state.
For an actual moving fingertip end effector, average the corresponding live
FK positions. A nominal rigid offset requires the palm rotation and translation
to convert to world coordinates. The fabric's `r_palm_ctrl` frame is rotated
relative to `palm_link`, and its `fingertip_frames` list is thumb-first; neither
may be substituted without transforming/reordering.

## Validation and limits

Run `python -m pytest -q tests/test_allegro_postures.py`. No Kit application or
GPU is needed. The tests check:

- Joint limits, independent URDF FK, active-tip means and posture geometry.
- Actual fabric CPU FK and configuration-space joint order.
- Both robot USDs: joint names, parent/child links, origins, axes, limits and
  collision mesh vertices against the fabric URDF.
- All non-adjacent palm/finger convex-hull pairs at the nine static targets,
  including non-adjacent links within each finger. A deliberately colliding
  thumb posture checks that the detector can fail. Directly joint-connected
  links are excluded because their mounting geometry intentionally overlaps.

The convex-hull test is conservative even for the decomposed fingertip asset.
It checks geometric penetration, not PhysX contact offsets, dynamics, arbitrary
arm configurations or interpolation paths between postures. In particular,
these are not validated collision-free motion trajectories or hardware commands.
Fabric repulsion spheres are padded and can overlap even in `CURLED_Q`;
they are not an exact hand-mesh collision test.
