from dataclasses import dataclass
from datetime import datetime
from typing import Self

from pytorchcocotools.internal.structure.base import BaseCocoEntity


@dataclass(order=True)
class CocoInfo(BaseCocoEntity):
    year: int = datetime.now().year
    version: str = "0.1.0"
    description: str = ""
    contributor: str = ""
    url: str = ""
    date_created: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        instance = cls(
            year=int(data.get("year", datetime.now().year)),
            version=str(data.get("version", "0.1.0")),
            description=str(data.get("description", "")),
            contributor=str(data.get("contributor", "")),
            url=str(data.get("url", "")),
            date_created=str(data.get("date_created", "")),
        )
        return instance

    @property
    def datetime_created(self) -> datetime | None:
        try:
            from dateutil.parser import parse

            return parse(self.date_created) if self.date_created else None
        except ImportError:
            return None
