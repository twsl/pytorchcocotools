import torch

from pytorchcocotools.internal.entities import RLE, RleObj, RleObjs, RLEs, TorchDevice
from pytorchcocotools.internal.mask_api._batch import counts_to_strings


@torch.inference_mode()
def rleToString(  # noqa: N802
    rle: RLE,
    *,
    device: TorchDevice | None = None,
    requires_grad: bool = False,
) -> bytes:
    """Get compressed string representation of encoded mask.

    Args:
        rle: Run length encoded string mask.
        device: The desired device of the bounding boxes.
        requires_grad: Whether the bounding boxes require gradients.

    Note:
        Similar to LEB128 but using 6 bits/char and ascii chars 48-111.

    Returns:
        Byte string of run length encoded mask.
    """
    if rle.cnts.numel() == 0:
        return b""
    if rle.cnts.numel() > 16:
        return counts_to_strings(
            rle.cnts,
            torch.tensor([rle.cnts.numel()], dtype=torch.long, device=rle.cnts.device),
        )[0]

    s = bytearray()
    cnts_list = rle.cnts.tolist()

    for i, x in enumerate(cnts_list):
        if i > 2:
            x -= cnts_list[i - 2]
        more = True
        while more:
            # take the 5 least significant bits of start point
            c = x & 0x1F  # 0x1f = 31
            # shift right by 5 bits as there are already read in
            x >>= 5
            # (c & 0x10) != 0 or x != 0
            more = x != -1 if bool(c & 0x10) else x != 0
            if more:
                c |= 0x20
            c += 48
            s.append(c)
    return bytes(s)


def rleToStringBatch(  # noqa: N802
    rles: RLEs,
    *,
    device: TorchDevice | None = None,
    requires_grad: bool = False,
) -> RleObjs:
    """Get compressed string representation of encoded mask.

    Args:
        rles: Run length encoded string masks.
        device: The desired device of the bounding boxes.
        requires_grad: Whether the bounding boxes require gradients.

    Note:
        Similar to LEB128 but using 6 bits/char and ascii chars 48-111.

    Returns:
        Byte string of run length encoded mask.
    """
    if not rles:
        return []

    flat = torch.cat([rle.cnts for rle in rles])
    lengths = torch.tensor([rle.cnts.numel() for rle in rles], dtype=torch.long, device=flat.device)
    encoded = counts_to_strings(flat, lengths)
    return [RleObj(size=[rle.h, rle.w], counts=counts) for rle, counts in zip(rles, encoded, strict=True)]
