"""The per-env TABLE frame: spawn regions, receptacle
placement, and the out-of-bounds test are all defined on the env's own
(randomized) table, so they move with it and need no margins for the
table randomization. ``table_transforms`` is TableSourceNode's (N, 7)
world pose per env, position then XYZW quaternion; the env frame is that
minus the env origin."""

from __future__ import annotations

import torch


def table_pose_local(
    table_transforms: torch.Tensor, env_origins: torch.Tensor, env_ids: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The table's env-local xy center (n, 2) and yaw (n,) for env_ids."""
    if table_transforms.shape[-1] != 7:
        raise ValueError(
            "table_transforms must be (num_envs, 7) world poses; received "
            f"{tuple(table_transforms.shape)}"
        )
    if env_ids is None:
        t, o = table_transforms, env_origins
    else:
        t, o = table_transforms[env_ids], env_origins[env_ids]
    xy = t[:, :2] - o[:, :2]
    q = t[:, 3:7]
    yaw = torch.atan2(
        2.0 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
        1.0 - 2.0 * (q[:, 1] * q[:, 1] + q[:, 2] * q[:, 2]),
    )
    return xy, yaw


def table_to_env_xy(local: torch.Tensor, center: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Table-local xy offsets (n, 2) into the env frame."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack(
        (
            center[:, 0] + c * local[:, 0] - s * local[:, 1],
            center[:, 1] + s * local[:, 0] + c * local[:, 1],
        ),
        dim=-1,
    )


def env_to_table_xy(xy: torch.Tensor, center: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """Env-frame xy (n, 2) into table-local offsets."""
    d = xy - center
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack((c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]), dim=-1)
