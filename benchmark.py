#!/usr/bin/env python3
"""
GPU benchmarking utility for comparing CUDA and Tensor Core performance across
multiple precisions during training and inference.

This script focuses on image classification workloads using common torchvision
models. Synthetic input is generated so that no dataset downloads are required.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import statistics
import time
from typing import Callable, Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim

try:
    import torchvision.models as tv_models
except ImportError as exc:  # pragma: no cover - torchvision expected
    raise SystemExit(
        "torchvision is required. Install it with `pip install torchvision`."
    ) from exc


@dataclasses.dataclass(frozen=True)
class PrecisionConfig:
    name: str
    dtype: torch.dtype
    use_autocast: bool
    use_grad_scaler: bool


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    precision: PrecisionConfig
    tensor_core: bool

    @property
    def label(self) -> str:
        accelerator = "tensor_core" if self.tensor_core else "cuda"
        return f"{accelerator}:{self.precision.name}"


@dataclasses.dataclass
class BenchmarkResult:
    model: str
    phase: str  # inference or training
    config_label: str
    batch_size: int
    latency_ms: float
    throughput: float
    iters: int
    max_memory_allocated_mb: float
    max_memory_reserved_mb: float


PrecisionRegistry = Dict[str, PrecisionConfig]
ModelFactory = Callable[[], nn.Module]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GPU precision benchmark")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[
            "resnet18",
            "resnet50",
            "mobilenet_v3_large",
            "vit_b_16",
        ],
        help="List of torchvision model names to benchmark.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for synthetic inputs.",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input spatial resolution (assumes square images).",
    )
    parser.add_argument(
        "--num-iters",
        type=int,
        default=30,
        help="Number of timed iterations per run.",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=5,
        help="Number of warm-up iterations before timing begins.",
    )
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=["fp32", "fp16", "bf16"],
        choices=["fp32", "fp16", "bf16"],
        help="Precision modes to evaluate.",
    )
    parser.add_argument(
        "--phases",
        nargs="+",
        default=["inference", "training"],
        choices=["inference", "training"],
        help="Whether to run inference, training, or both.",
    )
    parser.add_argument(
        "--tensor-core-only",
        action="store_true",
        help="Skip the CUDA baseline and only run Tensor Core enabled variants.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="Optional path to dump raw results as JSON.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.01,
        help="Learning rate for the SGD optimizer used during training benchmark.",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="Momentum for the SGD optimizer used during training benchmark.",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for the SGD optimizer used during training benchmark.",
    )
    return parser.parse_args()


def build_precision_registry() -> PrecisionRegistry:
    return {
        "fp32": PrecisionConfig(
            name="fp32",
            dtype=torch.float32,
            use_autocast=False,
            use_grad_scaler=False,
        ),
        "fp16": PrecisionConfig(
            name="fp16",
            dtype=torch.float16,
            use_autocast=True,
            use_grad_scaler=True,
        ),
        "bf16": PrecisionConfig(
            name="bf16",
            dtype=torch.bfloat16,
            use_autocast=True,
            use_grad_scaler=False,
        ),
    }


def resolve_models(model_names: Iterable[str]) -> Dict[str, ModelFactory]:
    factories: Dict[str, ModelFactory] = {}
    for name in model_names:
        if not hasattr(tv_models, name):
            raise ValueError(f"Unknown torchvision model: {name}")
        constructor = getattr(tv_models, name)

        def factory(ctor=constructor) -> nn.Module:
            return ctor(weights=None)

        factories[name] = factory
    return factories


@contextlib.contextmanager
def tensor_core_settings(enable: bool):
    """Toggle backend knobs that influence Tensor Core usage."""

    prev_tf32_matmul = torch.backends.cuda.matmul.allow_tf32
    set_float_precision = getattr(torch, "set_float32_matmul_precision", None)
    get_float_precision = getattr(torch, "get_float32_matmul_precision", None)
    prev_float_precision = get_float_precision() if get_float_precision else None
    prev_tf32_cudnn = None
    if torch.backends.cudnn.is_available():
        prev_tf32_cudnn = torch.backends.cudnn.allow_tf32

    torch.backends.cuda.matmul.allow_tf32 = enable
    if set_float_precision:
        set_float_precision("high" if enable else "highest")
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.allow_tf32 = enable

    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32_matmul
        if set_float_precision and prev_float_precision:
            set_float_precision(prev_float_precision)
        if prev_tf32_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn


@contextlib.contextmanager
def autocast(enabled: bool, dtype: torch.dtype):
    if not enabled:
        yield
        return
    with torch.autocast(device_type="cuda", dtype=dtype):
        yield


def _synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_memory(device: torch.device):
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def _peak_memory_in_mb(device: torch.device) -> Tuple[float, float]:
    if not torch.cuda.is_available():
        return 0.0, 0.0
    allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
    return allocated, reserved


def _build_input(
    input_shape: torch.Size,
    device: torch.device,
    precision: PrecisionConfig,
) -> torch.Tensor:
    dtype = precision.dtype if not precision.use_autocast else torch.float32
    return torch.randn(input_shape, device=device, dtype=dtype)


def benchmark_inference(
    model_factory: ModelFactory,
    device: torch.device,
    input_shape: torch.Size,
    config: ExperimentConfig,
    batch_size: int,
    warmup_iters: int,
    num_iters: int,
) -> Tuple[float, float, float]:
    model = model_factory().to(device)
    model.eval()
    dummy_input = _build_input(input_shape, device, config.precision)

    _synchronize_cuda()
    _reset_peak_memory(device)
    with tensor_core_settings(config.tensor_core):
        with torch.no_grad():
            for _ in range(warmup_iters):
                with autocast(config.precision.use_autocast, config.precision.dtype):
                    model(dummy_input)

            starter = torch.cuda.Event(enable_timing=True)
            ender = torch.cuda.Event(enable_timing=True)
            timings: List[float] = []
            for _ in range(num_iters):
                starter.record()
                with autocast(config.precision.use_autocast, config.precision.dtype):
                    model(dummy_input)
                ender.record()
                _synchronize_cuda()
                timings.append(starter.elapsed_time(ender))
    avg_ms = statistics.mean(timings)
    allocated_mb, reserved_mb = _peak_memory_in_mb(device)
    return avg_ms, allocated_mb, reserved_mb


def benchmark_training(
    model_factory: ModelFactory,
    device: torch.device,
    input_shape: torch.Size,
    num_classes: int,
    config: ExperimentConfig,
    batch_size: int,
    warmup_iters: int,
    num_iters: int,
    lr: float,
    momentum: float,
    weight_decay: float,
) -> Tuple[float, float, float]:
    model = model_factory().to(device)
    model.train()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scaler = torch.cuda.amp.GradScaler(enabled=config.precision.use_grad_scaler)

    dummy_input = _build_input(input_shape, device, config.precision)
    targets = torch.randint(0, num_classes, (batch_size,), device=device)

    _synchronize_cuda()
    _reset_peak_memory(device)
    with tensor_core_settings(config.tensor_core):
        for _ in range(warmup_iters):
            optimizer.zero_grad(set_to_none=True)
            with autocast(config.precision.use_autocast, config.precision.dtype):
                output = model(dummy_input)
                loss = criterion(output, targets)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        starter = torch.cuda.Event(enable_timing=True)
        ender = torch.cuda.Event(enable_timing=True)
        timings: List[float] = []
        for _ in range(num_iters):
            optimizer.zero_grad(set_to_none=True)
            starter.record()
            with autocast(config.precision.use_autocast, config.precision.dtype):
                output = model(dummy_input)
                loss = criterion(output, targets)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
            optimizer.step()
            ender.record()
            _synchronize_cuda()
            timings.append(starter.elapsed_time(ender))
    avg_ms = statistics.mean(timings)
    allocated_mb, reserved_mb = _peak_memory_in_mb(device)
    return avg_ms, allocated_mb, reserved_mb


def run_benchmarks(args: argparse.Namespace) -> List[BenchmarkResult]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device not available. Please run on a GPU-enabled host.")

    device = torch.device("cuda")
    precision_registry = build_precision_registry()
    model_factories = resolve_models(args.models)

    experiment_matrix: List[ExperimentConfig] = []
    tensor_core_modes = [True] if args.tensor_core_only else [False, True]
    for prec_name in args.precisions:
        precision = precision_registry[prec_name]
        for tc_enabled in tensor_core_modes:
            # Tensor Cores are implicitly used for FP16/BF16, so only evaluate
            # them with tc_enabled=True to avoid misleading baselines.
            if not tc_enabled and precision.name in {"fp16", "bf16"}:
                continue
            experiment_matrix.append(ExperimentConfig(precision, tc_enabled))

    if not experiment_matrix:
        raise SystemExit("No experiment configurations generated. Check your flags.")

    image_size = args.image_size
    batch_size = args.batch_size
    input_shape = torch.Size((batch_size, 3, image_size, image_size))
    num_iters = args.num_iters
    warmup_iters = args.warmup_iters

    results: List[BenchmarkResult] = []
    for model_name, factory in model_factories.items():
        num_classes = infer_num_classes(factory)

        for experiment in experiment_matrix:
            if "inference" in args.phases:
                latency_ms, allocated_mb, reserved_mb = benchmark_inference(
                    model_factory=factory,
                    device=device,
                    input_shape=input_shape,
                    config=experiment,
                    batch_size=batch_size,
                    warmup_iters=warmup_iters,
                    num_iters=num_iters,
                )
                throughput = (
                    (batch_size * 1000.0) / latency_ms if latency_ms > 0 else float("nan")
                )
                results.append(
                    BenchmarkResult(
                        model=model_name,
                        phase="inference",
                        config_label=experiment.label,
                        batch_size=batch_size,
                        latency_ms=latency_ms,
                        throughput=throughput,
                        iters=num_iters,
                        max_memory_allocated_mb=allocated_mb,
                        max_memory_reserved_mb=reserved_mb,
                    )
                )

            if "training" in args.phases:
                latency_ms, allocated_mb, reserved_mb = benchmark_training(
                    model_factory=factory,
                    device=device,
                    input_shape=input_shape,
                    num_classes=num_classes,
                    config=experiment,
                    batch_size=batch_size,
                    warmup_iters=warmup_iters,
                    num_iters=num_iters,
                    lr=args.learning_rate,
                    momentum=args.momentum,
                    weight_decay=args.weight_decay,
                )
                throughput = (
                    (batch_size * 1000.0) / latency_ms if latency_ms > 0 else float("nan")
                )
                results.append(
                    BenchmarkResult(
                        model=model_name,
                        phase="training",
                        config_label=experiment.label,
                        batch_size=batch_size,
                        latency_ms=latency_ms,
                        throughput=throughput,
                        iters=num_iters,
                        max_memory_allocated_mb=allocated_mb,
                        max_memory_reserved_mb=reserved_mb,
                    )
                )

    return results


def infer_num_classes(factory: ModelFactory) -> int:
    model = factory()
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Linear):
            return module.out_features
        if isinstance(module, nn.Conv2d):
            return module.out_channels
    return 1000


def dump_json(results: List[BenchmarkResult], path: str) -> None:
    serialisable = [dataclasses.asdict(res) for res in results]
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(serialisable, fh, indent=2)


def _emit_table(results: List[BenchmarkResult]) -> None:
    headers = (
        "Model",
        "Config",
        "Batch",
        "Latency (ms)",
        "Throughput (samples/s)",
        "Mem Alloc (MB)",
        "Mem Reserved (MB)",
        "Iterations",
    )
    col_widths = [max(len(h), 12) for h in headers]
    rows: List[List[str]] = []
    for res in results:
        row = [
            res.model,
            res.config_label,
            str(res.batch_size),
            f"{res.latency_ms:.2f}",
            f"{res.throughput:.2f}",
            f"{res.max_memory_allocated_mb:.2f}",
            f"{res.max_memory_reserved_mb:.2f}",
            str(res.iters),
        ]
        rows.append(row)
        for idx, value in enumerate(row):
            col_widths[idx] = max(col_widths[idx], len(value))

    def format_row(row: Iterable[str]) -> str:
        return " ".join(value.ljust(col_widths[idx]) for idx, value in enumerate(row))

    print(format_row(headers))
    print("-" * (sum(col_widths) + len(col_widths) - 1))
    for row in rows:
        print(format_row(row))


def print_summary(results: List[BenchmarkResult]) -> None:
    if not results:
        print("No results to display.")
        return

    printed = False
    for phase in ("inference", "training"):
        phase_results = [res for res in results if res.phase == phase]
        if not phase_results:
            continue
        if printed:
            print()
        print(f"{phase.capitalize()} Results")
        _emit_table(phase_results)
        printed = True


def main() -> None:
    args = parse_args()
    start = time.perf_counter()
    results = run_benchmarks(args)
    duration = time.perf_counter() - start
    print_summary(results)
    print(f"\nBenchmark completed in {duration:.1f}s")

    if args.output_json:
        dump_json(results, args.output_json)
        print(f"Raw results saved to {args.output_json}")


if __name__ == "__main__":
    main()
