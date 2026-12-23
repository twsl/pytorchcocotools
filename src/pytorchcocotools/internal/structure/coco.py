from dataclasses import dataclass, field
from typing import Any, Self

from pytorchcocotools.internal.structure.additional import (
    CocoAnnotationImageCaptioning,
    CocoAnnotationPanopticSegmentation,
    CocoCategoriesPanopticSegmentation,
)
from pytorchcocotools.internal.structure.annotations import (
    CocoAnnotationDetection,
    CocoAnnotationKeypointDetection,
    CocoAnnotationObjectDetection,
)
from pytorchcocotools.internal.structure.base import BaseCocoEntity
from pytorchcocotools.internal.structure.categories import (
    CocoCategoriesDetection,
    CocoCategoriesKeypointDetection,
    CocoCategoriesObjectDetection,
)
from pytorchcocotools.internal.structure.images import CocoImage
from pytorchcocotools.internal.structure.info import CocoInfo
from pytorchcocotools.internal.structure.licenses import CocoLicense


# https://cocodataset.org/#format-data
@dataclass(order=False)
class CocoDetectionDataset(BaseCocoEntity):
    info: CocoInfo = field(default_factory=CocoInfo)
    licenses: list[CocoLicense] = field(default_factory=list[CocoLicense])
    images: list[CocoImage] = field(default_factory=list[CocoImage])
    annotations: list[CocoAnnotationDetection] = field(default_factory=list[CocoAnnotationDetection])
    categories: list[CocoCategoriesDetection] = field(default_factory=list[CocoCategoriesDetection])

    @classmethod
    def _get_annotation(cls, annotation: dict) -> CocoAnnotationDetection:
        if "keypoints" in annotation:
            return CocoAnnotationKeypointDetection.from_dict(annotation)
        return CocoAnnotationObjectDetection.from_dict(annotation)

    @classmethod
    def _get_category(cls, category: dict) -> CocoCategoriesDetection:
        if "keypoints" in category:
            return CocoCategoriesKeypointDetection.from_dict(category)
        return CocoCategoriesObjectDetection.from_dict(category)

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            info=CocoInfo.from_dict(data.get("info", {})),
            licenses=[CocoLicense.from_dict(license) for license in data.get("licenses", [])],
            images=[CocoImage.from_dict(image) for image in data.get("images", [])],
            annotations=[cls._get_annotation(annotation) for annotation in data.get("annotations", [])],
            categories=[cls._get_category(category) for category in data.get("categories", [])],
        )
        return instance


@dataclass(order=True)
class CocoCaptionDataset(CocoDetectionDataset):
    annotations: list[CocoAnnotationImageCaptioning] = field(default_factory=list[CocoAnnotationImageCaptioning])  # ty: ignore[incompatible-attribute-override]
    categories: list[CocoCategoriesObjectDetection] = field(default_factory=list[CocoCategoriesObjectDetection])

    @classmethod
    def _get_annotation(cls, annotation: dict) -> CocoAnnotationImageCaptioning:  # ty: ignore[incompatible-method-override]
        return CocoAnnotationImageCaptioning.from_dict(annotation)

    @classmethod
    def _get_category(cls, category: dict) -> CocoCategoriesObjectDetection:
        return CocoCategoriesObjectDetection.from_dict(category)


@dataclass(order=True)
class CocoPanopticDataset(CocoDetectionDataset):
    annotations: list[CocoAnnotationPanopticSegmentation] = field(  # ty: ignore[incompatible-attribute-override]
        default_factory=list[CocoAnnotationPanopticSegmentation]
    )
    categories: list[CocoCategoriesPanopticSegmentation] = field(  # ty: ignore[incompatible-attribute-override]
        default_factory=list[CocoCategoriesPanopticSegmentation]
    )

    @classmethod
    def _get_annotation(cls, annotation: dict) -> CocoAnnotationPanopticSegmentation:  # ty: ignore[incompatible-method-override]
        return CocoAnnotationPanopticSegmentation.from_dict(annotation)

    @classmethod
    def _get_category(cls, category: dict) -> CocoCategoriesPanopticSegmentation:
        return CocoCategoriesPanopticSegmentation.from_dict(category)
