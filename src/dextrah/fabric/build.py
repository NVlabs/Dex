"""Build the program fabric node's integrating adapter."""

import torch

from dextrah.fabric.adapter import GlobalFabricAdapter, HandPCAConfig
from dextrah.fabric.capture import sequential_capture_stream
from dextrah.fabric.world import FabricWorld


def build_global_fabric_adapter(
    *,
    robot_config: str,
    num_envs: int,
    action_mode: str,
    dt: float,
    decimation: int,
    world_dict: FabricWorld,
    device: str | torch.device,
    inverse_impl: str,
    eager: bool,
    hand_pca_configs: dict[str, HandPCAConfig] | None,
    time_dilation: float | None = None,
) -> GlobalFabricAdapter:
    """Build an integrating adapter with a shared stream for ordered captures."""
    capture_stream = None if eager else sequential_capture_stream(device)
    return GlobalFabricAdapter(
        robot_config=robot_config,
        num_envs=num_envs,
        action_mode=action_mode,
        dt=dt,
        decimation=decimation,
        world_dict=world_dict,
        device=device,
        inverse_impl=inverse_impl,
        eager=eager,
        hand_pca_configs=hand_pca_configs,
        capture_stream=capture_stream,
        time_dilation=time_dilation,
    )
