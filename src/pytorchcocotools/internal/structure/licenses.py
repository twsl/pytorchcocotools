from dataclasses import dataclass
from typing import Self

from pytorchcocotools.internal.structure.base import BaseCocoEntity


@dataclass(order=True)
class CocoLicense(BaseCocoEntity):
    id: int = -1
    name: str = ""
    url: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            name=str(data.get("name", "")),
            url=str(data.get("url", "")),
        )
        return instance
