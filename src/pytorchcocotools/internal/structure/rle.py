from dataclasses import dataclass, field
from typing import Self, cast

from pytorchcocotools.internal.entities import Poly
from pytorchcocotools.internal.structure.base import BaseCocoEntity


@dataclass(order=True)
class CocoRLE(BaseCocoEntity):
    counts: list[int] = field(default_factory=list[int])
    size: tuple[int, int] = field(default_factory=lambda: cast(tuple[int, int], ()))

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            counts=data.get("counts", []),
            size=data.get("size", (-1, -1)),
        )
        return instance


type Segmentation = list[Poly] | CocoRLE
