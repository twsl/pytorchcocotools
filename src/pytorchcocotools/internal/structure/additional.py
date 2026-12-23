from dataclasses import dataclass, field
from typing import Self, cast

from pytorchcocotools.internal.structure.base import BaseCocoEntity
from pytorchcocotools.internal.structure.categories import CocoCategoriesObjectDetection
from pytorchcocotools.internal.structure.rle import CocoRLE


@dataclass(order=True)
class ResultAnnotation(BaseCocoEntity):
    image_id: int = -1
    bbox: list[float] = field(default_factory=list[float])  # [x,y,width,height]
    score: float | None = None
    category_id: int = -1

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            image_id=int(data.get("image_id", -1)),
            bbox=cast(list[float], data.get("bbox", [])),
            score=data.get("score"),
            category_id=int(data.get("category_id", -1)),
        )
        return instance


@dataclass(order=True)
class CocoSegmentInfo(BaseCocoEntity):
    id: int = -1
    category_id: int = -1
    area: float = 0.0
    bbox: list[float] = field(default_factory=list[float])  # [x,y,width,height]
    iscrowd: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            category_id=int(data.get("category_id", -1)),
            area=float(data.get("area", 0.0)),
            bbox=cast(list[float], data.get("bbox", [])),
            iscrowd=bool(data.get("iscrowd")),
        )
        return instance


@dataclass(order=True)
class CocoAnnotationPanopticSegmentation(BaseCocoEntity):
    image_id: int = -1
    file_name: str = ""
    segments_info: list[CocoSegmentInfo] = field(default_factory=list[CocoSegmentInfo])

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            image_id=int(data.get("image_id", -1)),
            file_name=str(data.get("file_name", "")),
            segments_info=[CocoSegmentInfo.from_dict(seg) for seg in data.get("segments_info", [])],
        )
        return instance


@dataclass(order=True)
class CocoAnnotationImageCaptioning(BaseCocoEntity):
    id: int = -1
    image_id: int = -1
    caption: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            image_id=int(data.get("image_id", -1)),
            caption=str(data.get("caption", "")),
        )
        return instance


@dataclass(order=True)
class CocoAnnotationDensePose(BaseCocoEntity):
    id: int = -1
    image_id: int = -1
    category_id: int = -1
    is_crowd: bool = False
    area: float = 0.0
    bbox: list[float] = field(default_factory=list[float])  # [x,y,width,height]
    dp_I: list[float] = field(default_factory=list[float])  # noqa: N815
    dp_U: list[float] = field(default_factory=list[float])  # noqa: N815
    dp_V: list[float] = field(default_factory=list[float])  # noqa: N815
    dp_x: list[float] = field(default_factory=list[float])
    dp_y: list[float] = field(default_factory=list[float])
    dp_masks: list[CocoRLE] = field(default_factory=list[CocoRLE])

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            image_id=int(data.get("image_id", -1)),
            category_id=int(data.get("category_id", -1)),
            is_crowd=bool(data.get("is_crowd")),
            area=float(data.get("area", 0.0)),
            bbox=cast(list[float], data.get("bbox", [])),
            dp_I=cast(list[float], data.get("dp_I", [])),
            dp_U=cast(list[float], data.get("dp_U", [])),
            dp_V=cast(list[float], data.get("dp_V", [])),
            dp_x=cast(list[float], data.get("dp_x", [])),
            dp_y=cast(list[float], data.get("dp_y", [])),
            dp_masks=[CocoRLE.from_dict(mask) for mask in data.get("dp_masks", [])],
        )
        return instance


@dataclass(order=True)
class CocoCategoriesPanopticSegmentation(CocoCategoriesObjectDetection):
    isthing: bool | None = None  # noqa: N815
    color: list[int] = field(default_factory=list[int])  # [R,G,B]

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            name=str(data.get("name", "")),
            supercategory=str(data.get("supercategory", "")),
            isthing=bool(data.get("isthing")),
            color=cast(list[int], data.get("color", [])),
        )
        return instance
