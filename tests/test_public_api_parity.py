from collections.abc import Callable
import importlib
import inspect
from types import ModuleType

import pytest

PUBLIC_API = (
    ("pycocotools.coco", "pytorchcocotools.coco", "COCO"),
    ("pycocotools.cocoeval", "pytorchcocotools.cocoeval", "COCOeval"),
    ("pycocotools.mask", "pytorchcocotools.mask", None),
)


def _public_callables(owner: type | ModuleType) -> dict[str, Callable]:
    return {name: value for name, value in inspect.getmembers(owner, callable) if not name.startswith("_")}


def _positional_signature(feature: Callable) -> tuple[tuple[str, inspect._ParameterKind], ...]:
    return tuple(
        (parameter.name, parameter.kind)
        for parameter in inspect.signature(feature).parameters.values()
        if parameter.kind != inspect.Parameter.KEYWORD_ONLY
    )


@pytest.mark.parametrize(("reference_module", "implementation_module", "public_class"), PUBLIC_API)
def test_public_api_feature_and_positional_signature_parity(
    reference_module: str,
    implementation_module: str,
    public_class: str | None,
) -> None:
    reference_module_object = importlib.import_module(reference_module)
    implementation_module_object = importlib.import_module(implementation_module)

    reference_owner = (
        getattr(reference_module_object, public_class) if public_class is not None else reference_module_object
    )
    implementation_owner = (
        getattr(implementation_module_object, public_class)
        if public_class is not None
        else implementation_module_object
    )

    reference_callables = _public_callables(reference_owner)
    implementation_callables = _public_callables(implementation_owner)

    missing_callables = reference_callables.keys() - implementation_callables.keys()
    owner_name = public_class or reference_module.rpartition(".")[2]
    assert not missing_callables, f"Missing public {owner_name} callables: {sorted(missing_callables)}"

    for name in reference_callables.keys() & implementation_callables.keys():
        assert _positional_signature(implementation_callables[name]) == _positional_signature(
            reference_callables[name]
        ), f"Public {owner_name}.{name} positional signature differs"
