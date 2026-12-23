from collections.abc import Sequence
from typing import Any, Self

from tensordict import TensorDict
from torch import Tensor


class TensorDictEntity(dict[str, Any]):
    """Dataclass base with dictionary-style access and TensorDict conversion."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        obj = super().__new__(cls)
        object.__setattr__(obj, "__dict__", obj)
        return obj

    def to_tensordict(
        self,
        batch_size: Sequence[int] | int | None = None,
        device: Any = None,
    ) -> TensorDict:
        """Export tensor fields to TensorDict; Python and nested payloads remain unchanged."""
        tensor_fields = {key: value for key, value in self.items() if isinstance(value, Tensor)}
        kwargs: dict[str, Any] = {}
        if batch_size is not None:
            kwargs["batch_size"] = batch_size
        if device is not None:
            kwargs["device"] = device
        return TensorDict(tensor_fields, **kwargs)

    @classmethod
    def from_tensordict(cls, tensor_dict: TensorDict) -> Self:
        """Create an entity from TensorDict leaves, preserving undeclared keys."""
        values = tensor_dict.to_dict(retain_none=True)
        field_names = getattr(cls, "__dataclass_fields__", ())
        known = {key: value for key, value in values.items() if key in field_names}
        extra = {key: value for key, value in values.items() if key not in field_names}
        instance = cls(**known)
        instance.update(extra)
        return instance
