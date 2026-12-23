"""Microbenchmarks for TensorDictEntity and hot-path dataclasses."""

from typing import Any

import pytest
from pytest_benchmark.fixture import BenchmarkFixture
import torch
from torch import Tensor

from pytorchcocotools.internal.cocoeval_types import EvalImgResult
from pytorchcocotools.internal.structure.annotations import CocoAnnotationObjectDetection


def _instantiate_eval_img_results(
    dt_ids: Tensor,
    gt_ids: Tensor,
    dt_matches: Tensor,
    gt_matches: Tensor,
    dt_scores: Tensor,
    gt_ignore: Tensor,
    dt_ignore: Tensor,
) -> list[EvalImgResult]:
    return [
        EvalImgResult(
            image_id=index,
            category_id=index % 80,
            aRng=(0, 32),
            maxDet=100,
            dtIds=dt_ids,
            gtIds=gt_ids,
            dtMatches=dt_matches,
            gtMatches=gt_matches,
            dtScores=dt_scores,
            gtIgnore=gt_ignore,
            dtIgnore=dt_ignore,
        )
        for index in range(10_000)
    ]


def _instantiate_annotations(annotation_dicts: list[dict[str, Any]]) -> list[CocoAnnotationObjectDetection]:
    return [CocoAnnotationObjectDetection.from_dict(annotation) for annotation in annotation_dicts]


def _exercise_attr_and_key_access(obj: CocoAnnotationObjectDetection) -> None:
    for index in range(10_000):
        obj.score = float(index)
        obj["score"] = float(index)
        _ = obj.score
        _ = obj["score"]
        _ = "score" in obj
        _ = obj.get("score")


def _round_trip_eval_img_result(entity: EvalImgResult, iterations: int) -> EvalImgResult:
    restored = entity
    for _ in range(iterations):
        tensor_dict = restored.to_tensordict()
        restored = EvalImgResult.from_tensordict(tensor_dict)
    return restored


@pytest.mark.benchmark(group="dataclass", warmup=True)
def test_dataclass_eval_img_result_instantiate_pt(benchmark: BenchmarkFixture, device: str) -> None:
    """Benchmark construction of evaluation image results."""
    dtype = torch.float32 if device == "mps" else torch.float64
    dt_ids = torch.tensor([11, 12, 13], dtype=dtype, device=device)
    gt_ids = torch.tensor([21, 22], dtype=dtype, device=device)
    dt_matches = torch.tensor([1, 0, 1], dtype=dtype, device=device)
    gt_matches = torch.tensor([1, 1], dtype=dtype, device=device)
    dt_scores = torch.tensor([0.9, 0.8, 0.7], dtype=dtype, device=device)
    gt_ignore = torch.tensor([0, 0], dtype=dtype, device=device)
    dt_ignore = torch.tensor([0, 1, 0], dtype=dtype, device=device)

    results = benchmark(
        _instantiate_eval_img_results,
        dt_ids,
        gt_ids,
        dt_matches,
        gt_matches,
        dt_scores,
        gt_ignore,
        dt_ignore,
    )

    assert len(results) == 10_000
    assert results[0].image_id == 0
    assert results[-1]["category_id"] == 79


@pytest.mark.benchmark(group="dataclass", warmup=True)
def test_dataclass_annotation_from_dict_pt(benchmark: BenchmarkFixture) -> None:
    """Benchmark object-detection annotation construction from dictionaries."""
    annotation_dicts = [
        {
            "id": index,
            "image_id": index % 100,
            "category_id": index % 80,
            "segmentation": [],
            "area": float(index % 50),
            "bbox": [float(index), float(index + 1), 32.0, 32.0],
            "iscrowd": False,
            "score": index / 10_000,
        }
        for index in range(10_000)
    ]

    results = benchmark(_instantiate_annotations, annotation_dicts)

    assert len(results) == 10_000
    assert results[0].id == 0
    assert results[-1].category_id == 79
    assert results[-1]["bbox"] == [9999.0, 10000.0, 32.0, 32.0]


@pytest.mark.benchmark(group="dataclass", warmup=True)
def test_dataclass_attr_and_key_access_pt(benchmark: BenchmarkFixture) -> None:
    """Benchmark attribute and dictionary access on one annotation."""
    obj = CocoAnnotationObjectDetection(id=1, category_id=2, score=0.0)

    benchmark(_exercise_attr_and_key_access, obj)

    assert obj.score == 9999.0
    assert obj["score"] == 9999.0
    assert "score" in obj
    assert obj.get("score") == 9999.0


@pytest.mark.benchmark(group="dataclass", warmup=True)
def test_dataclass_to_from_tensordict_pt(benchmark: BenchmarkFixture, device: str) -> None:
    """Benchmark TensorDict export and restoration."""
    dtype = torch.float32 if device == "mps" else torch.float64
    entity = EvalImgResult(
        image_id=7,
        category_id=3,
        aRng=(0, 32),
        maxDet=100,
        dtIds=torch.tensor([11, 12, 13], dtype=dtype, device=device),
        gtIds=torch.tensor([21, 22], dtype=dtype, device=device),
        dtMatches=torch.tensor([1, 0, 1], dtype=dtype, device=device),
        gtMatches=torch.tensor([1, 1], dtype=dtype, device=device),
        dtScores=torch.tensor([0.9, 0.8, 0.7], dtype=dtype, device=device),
        gtIgnore=torch.tensor([0, 0], dtype=dtype, device=device),
        dtIgnore=torch.tensor([0, 1, 0], dtype=dtype, device=device),
    )

    restored = benchmark(_round_trip_eval_img_result, entity, 500)

    torch.testing.assert_close(restored.dtIds, entity.dtIds)
    torch.testing.assert_close(restored.gtIds, entity.gtIds)
    torch.testing.assert_close(restored.dtMatches, entity.dtMatches)
    torch.testing.assert_close(restored.gtMatches, entity.gtMatches)
    torch.testing.assert_close(restored.dtScores, entity.dtScores)
    torch.testing.assert_close(restored.gtIgnore, entity.gtIgnore)
    torch.testing.assert_close(restored.dtIgnore, entity.dtIgnore)
