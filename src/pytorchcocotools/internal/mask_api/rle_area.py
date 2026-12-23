import torch

from pytorchcocotools.internal.entities import RLE, RLEs, TorchDevice
from pytorchcocotools.internal.mask_api._batch import segment_ids


@torch.inference_mode()
def rleArea(  # noqa: N802
    rles: RLEs,
    *,
    device: TorchDevice | None = None,
    requires_grad: bool = False,
) -> list[int]:
    """Compute area of encoded masks.

    Args:
        rles: The run length encoded masks.
        device: The desired device of the bounding boxes.
        requires_grad: Whether the bounding boxes require gradients.

    Returns:
        A list of areas of the encoded masks.
    """
    if not rles:
        return []

    if len(rles) == 1:
        return [int(rles[0].cnts[1::2].sum().item())]

    fg = [r.cnts[1::2] for r in rles]
    devices = {t.device for t in fg}
    if len(devices) != 1:
        return [int(t.sum().item()) for t in fg]

    lengths = torch.tensor([t.numel() for t in fg], dtype=torch.long, device=fg[0].device)
    non_empty = [t for t in fg if t.numel() > 0]
    if not non_empty:
        return [0] * len(rles)

    flat = torch.cat(non_empty)
    areas = flat.new_zeros(len(rles))
    areas.index_add_(0, segment_ids(lengths), flat)
    return areas.tolist()
