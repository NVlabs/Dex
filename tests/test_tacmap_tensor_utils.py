import torch

from dextrah.tacmap_sensor.torch_jit_utils import copy_indexed_rows


def test_copy_indexed_rows_updates_destination_storage() -> None:
    destination = torch.zeros(4, 2)
    indices = torch.tensor([1, 3])
    source = torch.tensor([[1.0, 2.0], [3.0, 4.0]])

    copy_indexed_rows(destination, indices, source)

    torch.testing.assert_close(
        destination,
        torch.tensor(
            [
                [0.0, 0.0],
                [1.0, 2.0],
                [0.0, 0.0],
                [3.0, 4.0],
            ]
        ),
    )
