from dataclasses import dataclass, field
from typing import Self, cast

from pytorchcocotools.internal.structure.base import BaseCocoEntity


@dataclass(order=False)
class CocoCategoriesObjectDetection(BaseCocoEntity):
    id: int = -1
    name: str = ""
    supercategory: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            name=str(data.get("name", "")),
            supercategory=str(data.get("supercategory", "")),
        )
        return instance


@dataclass(order=True)
class CocoCategoriesKeypointDetection(CocoCategoriesObjectDetection):
    keypoints: list[str] = field(default_factory=list[str])
    skeleton: list[list[int]] = field(default_factory=list[list[int]])

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            name=str(data.get("name", "")),
            supercategory=str(data.get("supercategory", "")),
            keypoints=cast(list[str], data.get("keypoints", [])),
            skeleton=cast(list[list[int]], data.get("skeleton", [])),
        )
        return instance


type CocoCategoriesDetection = CocoCategoriesObjectDetection | CocoCategoriesKeypointDetection
