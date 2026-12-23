from functools import lru_cache

import torch
from torch import Tensor

from pytorchcocotools.internal.entities import RLE, RLEs, TorchDevice
from pytorchcocotools.internal.mask_api._batch import strings_to_counts

_MAX_CACHEABLE_BYTES = 128


def _decode_counts_uncached(s: bytes) -> tuple[int, ...]:
    m = 0
    p = 0
    cnts = []
    while p < len(s):
        x = 0
        k = 0
        more = True
        while more:
            c = s[p] - 48
            x |= (c & 0x1F) << (5 * k)  # 0x1F = 31, mask for lower 5 bits
            more = bool(c & 0x20)  # 0x20 = 32, continuation bit
            p += 1
            k += 1
            if not more and bool(c & 0x10):  # 0x10 = 16, sign bit for negative numbers
                x |= -1 << (5 * k)
        if m > 2:
            x += cnts[m - 2]
        cnts.append(x)
        m += 1
    return tuple(cnts)


@lru_cache(maxsize=128)
def _decode_counts_cached(s: bytes) -> tuple[int, ...]:
    return _decode_counts_uncached(s)


def _decode_counts(s: bytes) -> tuple[int, ...]:
    if len(s) > _MAX_CACHEABLE_BYTES:
        counts, _ = strings_to_counts([s])
        return tuple(counts.tolist())
    return _decode_counts_cached(s)


@torch.inference_mode()
# TODO: https://github.com/pytorch/pytorch/commit/5b1fba3ed503a0e0e7b5c719857cd15b5c46d4cb
# @torch.compile()
def rleFrString(  # noqa: N802
    s: bytes,
    h: int,
    w: int,
    *,
    device: TorchDevice | None = None,
    requires_grad: bool = False,
) -> RLE:
    """Convert from compressed string representation of encoded mask.

    Args:
        s: Byte string of run length encoded mask.
        h: Height of the encoded mask.
        w: Width of the encoded mask.
        device: The desired device of the bounding boxes.
        requires_grad: Whether the bounding boxes require gradients.

    Returns:
        The RLE encoded mask.
    """
    # Preserve odd-length count sequences, matching pycocotools.

    if len(s) > _MAX_CACHEABLE_BYTES:
        result, _ = strings_to_counts([s], device=device)
    else:
        result = torch.tensor(_decode_counts(s), device=device)

    # uneven number of values means we cant reshape
    # result = result.view(-1, 2)
    return RLE(h, w, result)
