from dataclasses import dataclass, field
from typing import Self, cast

from pytorchcocotools.internal.entities import Poly
from pytorchcocotools.internal.structure.base import BaseCocoEntity
from pytorchcocotools.internal.structure.rle import CocoRLE, Segmentation


@dataclass(order=False)
class CocoAnnotationObjectDetection(BaseCocoEntity):
    id: int = -1
    image_id: int = -1
    category_id: int = -1
    segmentation: Segmentation = field(default_factory=list[Poly])
    area: float = 0.0
    bbox: list[float] = field(default_factory=list[float])  # [x,y,width,height]
    iscrowd: bool = False
    score: float | None = None  # Only used in results
    ignore: bool | None = None  # Only used in results

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        iscrowd = bool(data.get("iscrowd"))
        seg = data.get("segmentation", [])
        segmentations = CocoRLE.from_dict(seg) if iscrowd and isinstance(seg, dict) else cast(list[Poly], seg)

        id_value = data.get("id", -1)
        image_id_value = data.get("image_id", -1)
        category_id_value = data.get("category_id", -1)
        area_value = data.get("area", 0.0)

        annotation_id = id_value if type(id_value) is int else int(id_value)
        image_id = image_id_value if type(image_id_value) is int else int(image_id_value)
        category_id = category_id_value if type(category_id_value) is int else int(category_id_value)
        area = area_value if type(area_value) is float else float(area_value)

        instance = cls(
            annotation_id,
            image_id,
            category_id,
            segmentations,
            area,
            cast(list[float], data.get("bbox", [])),
            iscrowd,
            data.get("score"),
            None,
        )
        return instance


@dataclass(order=True)
class CocoAnnotationKeypointDetection(CocoAnnotationObjectDetection):
    keypoints: list[float] = field(default_factory=list[float])
    num_keypoints: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        iscrowd = bool(data.get("iscrowd"))
        seg = data.get("segmentation", [])
        segmentations = CocoRLE.from_dict(seg) if iscrowd and isinstance(seg, dict) else cast(list[Poly], seg)

        id_value = data.get("id", -1)
        image_id_value = data.get("image_id", -1)
        category_id_value = data.get("category_id", -1)
        area_value = data.get("area", 0.0)
        num_keypoints_value = data.get("num_keypoints", 0)

        annotation_id = id_value if type(id_value) is int else int(id_value)
        image_id = image_id_value if type(image_id_value) is int else int(image_id_value)
        category_id = category_id_value if type(category_id_value) is int else int(category_id_value)
        area = area_value if type(area_value) is float else float(area_value)
        num_keypoints = num_keypoints_value if type(num_keypoints_value) is int else int(num_keypoints_value)

        instance = cls(
            annotation_id,
            image_id,
            category_id,
            segmentations,
            area,
            cast(list[float], data.get("bbox", [])),
            iscrowd,
            data.get("score"),
            None,
            cast(list[float], data.get("keypoints", [])),
            num_keypoints,
        )
        return instance


type CocoAnnotationDetection = CocoAnnotationObjectDetection | CocoAnnotationKeypointDetection
