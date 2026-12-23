from dataclasses import dataclass
from datetime import datetime
from typing import Self, cast

from pytorchcocotools.internal.structure.base import BaseCocoEntity


@dataclass(order=True)
class CocoImage(BaseCocoEntity):
    id: int = -1
    width: int = 0
    height: int = 0
    file_name: str = ""
    license: int = -1
    date_captured: str = ""
    flickr_url: str = ""
    coco_url: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            id=int(data.get("id", -1)),
            width=int(data.get("width", 0)),
            height=int(data.get("height", 0)),
            file_name=str(data.get("file_name", "")),
            license=int(data.get("license", -1)),
            date_captured=str(data.get("date_captured", "")),
            flickr_url=str(data.get("flickr_url", "")),
            coco_url=str(data.get("coco_url", "")),
        )
        return instance

    @property
    def datetime_captured(self) -> datetime | None:
        try:
            from dateutil.parser import parse

            return parse(self.date_captured) if self.date_captured else None
        except ImportError:
            return None
