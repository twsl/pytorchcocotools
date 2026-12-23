from dataclasses import dataclass, field
from typing import cast

from pytorchcocotools.internal.structure.base import BaseCocoEntity
from pytorchcocotools.internal.structure.rle import CocoRLE

# https://cocodataset.org/#format-results


@dataclass(order=False)
class CocoObjectDetectionResult(BaseCocoEntity):
    image_id: int = -1
    category_id: int = -1
    bbox: list[float] = field(default_factory=list[float])  # [x,y,width,height]
    score: float = 0.0


@dataclass(order=True)
class CocoInstanceSegmentationnResult(BaseCocoEntity):
    image_id: int = -1
    category_id: int = -1
    segmentation: CocoRLE = field(default_factory=CocoRLE)
    score: float = 0.0


@dataclass(order=True)
class CocoKeypointDetectionResult(BaseCocoEntity):
    image_id: int = -1
    category_id: int = -1
    keypoints: list[float] = field(default_factory=list[float])
    score: float = 0.0


@dataclass(order=True)
class CocoStuffSegmentationResult(BaseCocoEntity):
    image_id: int = -1
    category_id: int = -1
    segmentation: CocoRLE = field(default_factory=CocoRLE)


@dataclass(order=True)
class CocoSegmentInfo(BaseCocoEntity):
    id: int = -1
    category_id: int = -1


@dataclass(order=True)
class CocoPanopticSegmentationResult(BaseCocoEntity):
    image_id: int = -1
    file_name: str = ""
    segments_info: list[CocoSegmentInfo] = field(default_factory=list[CocoSegmentInfo])


@dataclass(order=True)
class CocoImageCaptioningResult(BaseCocoEntity):
    image_id: int = -1
    caption: str = ""


@dataclass(order=True)
class CocoDensePoseResult(CocoObjectDetectionResult):
    uv_shape: tuple[int, int, int] = field(default_factory=lambda: cast(tuple[int, int, int], ()))
    uv_data: str = ""
