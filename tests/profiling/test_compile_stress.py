"""Compile stress benchmarks for public mask API methods."""

from collections.abc import Callable
from statistics import median
import time
from types import ModuleType
from typing import cast

from _pytest.terminal import TerminalReporter
import pytest
from pytest_benchmark.fixture import BenchmarkFixture
import torch
from torch import Tensor
from torchvision import tv_tensors as tv

from pytorchcocotools.internal.entities import RLE, RLEs
from pytorchcocotools.internal.mask_api import bb_iou
from pytorchcocotools.internal.mask_api import rle_decode as rle_decode_module
from pytorchcocotools.internal.mask_api import rle_iou as rle_iou_module
from pytorchcocotools.internal.mask_api import rle_merge as rle_merge_module
from pytorchcocotools.internal.mask_api import rle_to_bbox as rle_to_bbox_module
from pytorchcocotools.internal.mask_api.rle_fr_bbox import rleFrBbox
from pytorchcocotools.utils.callable import resolve_actual_function

CALL_COUNT = 100
STRESS_STATS: dict[str, tuple[float, float]] = {}


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _time_call(call: Callable[[], object], device: torch.device) -> tuple[object, float]:
    _synchronize(device)
    start = time.perf_counter_ns()
    result = call()
    _synchronize(device)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    return result, elapsed


def _run_100_calls(
    call: Callable[[], object],
    device: torch.device,
    terminal_writer: TerminalReporter,
    label: str,
) -> object:
    durations_ms: list[float] = []
    result: object | None = None

    torch._dynamo.reset()
    for _ in range(CALL_COUNT):
        result, elapsed = _time_call(call, device)
        durations_ms.append(elapsed)

    assert result is not None
    cold_ms = durations_ms[0]
    warm = durations_ms[1:]
    warm_median_ms = median(warm)
    sorted_warm = sorted(warm)
    warm_p95_ms = sorted_warm[94]
    warm_p99_ms = sorted_warm[98]
    total_ms = sum(durations_ms)

    STRESS_STATS[label] = (cold_ms, warm_median_ms)
    break_even_line = ""
    if label.endswith(" compiled"):
        eager_label = f"{label.removesuffix(' compiled')} eager"
        eager_stats = STRESS_STATS.get(eager_label)
        if eager_stats is not None:
            eager_cold_ms, eager_warm_median_ms = eager_stats
            warm_saving_ms = eager_warm_median_ms - warm_median_ms
            if warm_saving_ms > 0:
                cold_premium_ms = cold_ms - eager_cold_ms
                break_even_calls = max(1, round(cold_premium_ms / warm_saving_ms))
                break_even_line = f"  cold_premium={cold_premium_ms:.3f} ms  break_even≈{break_even_calls} calls"

    terminal_writer.write_line(
        f"\n=== {label} 100-call stress (device={device.type}) ===\n"
        f"cold={cold_ms:.3f} ms  warm_median={warm_median_ms:.3f} ms  "
        f"warm_p95={warm_p95_ms:.3f} ms  warm_p99={warm_p99_ms:.3f} ms  "
        f"total={total_ms:.3f} ms{break_even_line}"
    )
    return result


@pytest.mark.benchmark(group="compileStress", warmup=True)
def test_bb_iou_compile_stress_eager(
    benchmark: BenchmarkFixture,
    terminal_writer: TerminalReporter,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stress public bbIou with the eager core for 100 calls."""
    torch_device = torch.device(device)
    dt = torch.arange(128 * 4, dtype=torch.float32, device=torch_device).reshape(128, 4)
    gt = torch.arange(64 * 4, dtype=torch.float32, device=torch_device).reshape(64, 4)
    dt[:, 2:] += torch.tensor([400.0, 300.0], dtype=torch.float32, device=torch_device)
    gt[:, 2:] += torch.tensor([400.0, 300.0], dtype=torch.float32, device=torch_device)
    dt_boxes = tv.BoundingBoxes(dt, format="XYXY", canvas_size=(400, 400), device=torch_device)  # ty:ignore[no-matching-overload]
    gt_boxes = tv.BoundingBoxes(gt, format="XYXY", canvas_size=(400, 400), device=torch_device)  # ty:ignore[no-matching-overload]

    eager_core = resolve_actual_function(bb_iou._bb_iou_core)
    monkeypatch.setattr(bb_iou, "_bb_iou_core", eager_core)

    result = cast(
        Tensor,
        benchmark.pedantic(
            _run_100_calls,
            args=(
                lambda: bb_iou.bbIou(dt_boxes, gt_boxes, [False] * len(gt_boxes)),
                torch_device,
                terminal_writer,
                "bbIou eager",
            ),
            rounds=3,
            iterations=1,
            warmup_rounds=1,
        ),
    )

    assert result.shape == (len(dt_boxes), len(gt_boxes))
    assert result.device.type == device
    assert torch.isfinite(result).all()


@pytest.mark.benchmark(group="compileStress", warmup=True)
def test_bb_iou_compile_stress_compiled(
    benchmark: BenchmarkFixture,
    terminal_writer: TerminalReporter,
    device: str,
) -> None:
    """Stress public bbIou with the compiled core for 100 calls."""
    torch_device = torch.device(device)
    dt = torch.arange(128 * 4, dtype=torch.float32, device=torch_device).reshape(128, 4)
    gt = torch.arange(64 * 4, dtype=torch.float32, device=torch_device).reshape(64, 4)
    dt[:, 2:] += torch.tensor([400.0, 300.0], dtype=torch.float32, device=torch_device)
    gt[:, 2:] += torch.tensor([400.0, 300.0], dtype=torch.float32, device=torch_device)
    dt_boxes = tv.BoundingBoxes(dt, format="XYXY", canvas_size=(400, 400), device=torch_device)  # ty:ignore[no-matching-overload]
    gt_boxes = tv.BoundingBoxes(gt, format="XYXY", canvas_size=(400, 400), device=torch_device)  # ty:ignore[no-matching-overload]

    result = cast(
        Tensor,
        benchmark.pedantic(
            _run_100_calls,
            args=(
                lambda: bb_iou.bbIou(dt_boxes, gt_boxes, [False] * len(gt_boxes)),
                torch_device,
                terminal_writer,
                "bbIou compiled",
            ),
            rounds=3,
            iterations=1,
            warmup_rounds=1,
        ),
    )

    assert result.shape == (len(dt_boxes), len(gt_boxes))
    assert result.device.type == device
    assert torch.isfinite(result).all()


def _build_stress_rles(device: torch.device) -> RLEs:
    h, w = 128, 128
    count = 32
    x = ((torch.arange(count, dtype=torch.float32, device=device) % 8) * 16).clamp(max=96)
    y = ((torch.arange(count, dtype=torch.float32, device=device) // 8) * 24).clamp(max=96)
    boxes = torch.stack(
        (
            x,
            y,
            torch.full((count,), 32.0, device=device),
            torch.full((count,), 32.0, device=device),
        ),
        dim=1,
    )
    box_tensors = tv.BoundingBoxes(boxes, format="XYWH", canvas_size=(h, w), device=device)  # ty:ignore[no-matching-overload]
    return rleFrBbox(box_tensors)


@pytest.mark.benchmark(group="compileStress", warmup=True)
@pytest.mark.parametrize("mode", ["eager", "compiled"], ids=["eager", "compiled"])
@pytest.mark.parametrize(
    ("operation", "module", "core_name"),
    [
        ("rleIou", rle_iou_module, "_rle_iou_core"),
        ("rleMerge", rle_merge_module, "_rle_merge_events_buffer"),
        ("rleDecode", rle_decode_module, "_rle_decode_batch"),
        ("rleToBbox", rle_to_bbox_module, "_compute_bboxes"),
    ],
)
def test_rle_compile_stress(
    benchmark: BenchmarkFixture,
    terminal_writer: TerminalReporter,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    operation: str,
    module: ModuleType,
    core_name: str,
) -> None:
    """Stress public RLE methods with eager or compiled kernels for 100 calls."""
    torch_device = torch.device(device)
    rles = _build_stress_rles(torch_device)

    if mode == "eager":
        eager_core = resolve_actual_function(getattr(module, core_name))
        monkeypatch.setattr(module, core_name, eager_core)

    def call() -> object:
        if operation == "rleIou":
            return rle_iou_module.rleIou(rles, rles, [False] * len(rles))
        if operation == "rleMerge":
            return rle_merge_module.rleMerge(rles[:8], False)
        if operation == "rleDecode":
            return rle_decode_module.rleDecode(rles)
        return rle_to_bbox_module.rleToBbox(rles)

    result = benchmark.pedantic(
        _run_100_calls,
        args=(call, torch_device, terminal_writer, f"{operation} {mode}"),
        rounds=3,
        iterations=1,
        warmup_rounds=1,
    )

    if operation == "rleIou":
        tensor_result = cast(Tensor, result)
        assert tensor_result.shape == (len(rles), len(rles))
        assert tensor_result.device.type == device
    elif operation == "rleMerge":
        merge_result = cast(RLE, result)
        assert merge_result.cnts.device.type == device
    elif operation == "rleDecode":
        decode_result = cast(tv.Mask, result)
        assert decode_result.device.type == device
    else:
        bbox_result = cast(tv.BoundingBoxes, result)
        assert bbox_result.device.type == device
