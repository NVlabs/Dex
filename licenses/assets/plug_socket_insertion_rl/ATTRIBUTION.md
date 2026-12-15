# Power plug and socket: source

The record of the asset tree `plug_socket_insertion_rl`, published to the dex-assets store as
`datasets/plug_socket_insertion_rl/v1`. The tree is not in this repository; this file is its record,
and the tree carries a copy of it at its root. Paths below are relative to the tree root.

## Upstream sources

None: NVIDIA made every file (below). The plug and socket meshes were generated with OpenAI GPT
models under an NVIDIA account, and the socket texture is an NVIDIA photograph of a commercial
socket (the release owner's statements, 2026-11-24). The GPT model versions and generation runs
were not recorded. NVIDIA owns the files and ships them under CC BY 4.0, the release's terms for
NVIDIA-authored task assets. `LICENSE` holds the Creative Commons Attribution 4.0 International
legal code, verbatim from <https://creativecommons.org/licenses/by/4.0/legalcode.txt> (retrieved
2026-11-24). The CC BY 4.0 grant covers no trademark (§2(b)(2)).

The two scene files are derived from NVIDIA-internal originals that carried brand marks and are
not released: the plug's top label plate was an engraved product label (a brand wordmark,
product and rating text and a certification mark), and the texture showed the photographed
product's wordmark. The originals, by name and SHA-256 (these two rows name the branded source
files and are the only place the tree names them):

| Original | SHA-256 | Licence |
| --- | --- | --- |
| `z_harman_power_plug_canonical_00101_engravings.usd` | `37f351790edfd1231f15979d29426d4748224b32b74ae4ec952e30f487f4f597` | Not released |
| `textures/anker-socket-texture.png` | `386c3c16ec57b54af4ac13bfaa287ca2c94fe17cac52809523015e896582a233` | Not released |

## Modifications by NVIDIA

NVIDIA edited the two originals on 2026-11-28 with a script (OpenUSD's `Sdf` API for the scene,
OpenCV and NumPy for the texture) that refuses any input but the two originals above:

- `plug_socket.usd`: the plug's label plate (`/World/Male/vis_6`, a render-only mesh) is one flat
  quad over the plate's footprint at its top face, so the plug shows a blank plate. The two
  physics materials are renamed `physicsMaterial_plug_polymer` and
  `physicsMaterial_socket_polymer`, their values and six bindings unchanged. The scene's
  descriptive attributes no longer name a product or claim engravings (`plugVariant`,
  `markingMode`, `engravings`), and the texture reference names `textures/socket_texture.png`.
  No collision mesh, transform, mass or other physics value changes: the world bounds of both
  bodies and of every collider are equal to the original's.
- `textures/socket_texture.png`: a rectangle around the wordmark (columns 290-570, rows 411-489:
  the wordmark grown by 20 pixels, past the faint halo around its letters) is replaced by
  background computed only from pixels outside it: a quadratic trend fitted to an 8-pixel band
  around the rectangle, plus the detrended grain of a blank patch of the same photograph directly
  above it. Every pixel outside the rectangle and the alpha channel are unchanged; the size, and
  so the socket's UV mapping, is unchanged.

`power_plug.usda` and `power_socket.usda` are NVIDIA's catalog wrappers: each references one body
of `plug_socket.usd` and normalizes its root pose; the socket's also makes the fixture a
kinematic rigid body.

## Files

| Path | Source | Licence |
| --- | --- | --- |
| `plug_socket.usd` | NVIDIA, meshes generated with OpenAI GPT models; the edited original scene above | CC BY 4.0 |
| `textures/socket_texture.png` | NVIDIA photograph of a commercial socket; the edited original texture above | CC BY 4.0 |
| `power_plug.usda` | NVIDIA, USD layer that references the plug of `plug_socket.usd` | CC BY 4.0 |
| `power_socket.usda` | NVIDIA, USD layer that references the socket of `plug_socket.usd` | CC BY 4.0 |

The first row that matches a file applies.
