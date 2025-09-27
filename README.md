# AI GPU Benchmark

Utility for comparing CUDA and Tensor Core performance across different numeric precisions while training and running inference on popular torchvision models. The benchmark uses synthetic data, so no dataset downloads are required.

## Features
- Benchmarks both inference and single-step training workloads.
- Sweeps FP32, FP16, and BF16 precision modes.
- Compares runs with Tensor Core acceleration toggled on/off (via TF32 backend flags for FP32).
- Reports latency, throughput, and peak GPU memory usage, with optional JSON export.

## Prerequisites
- Python 3.9+ with CUDA-enabled PyTorch and torchvision installed.
- NVIDIA GPU with recent drivers; Tensor Core results require Volta or newer hardware.

## Usage
```bash
python benchmark.py \
  --models resnet18 resnet50 \
  --batch-size 128 \
  --precisions fp32 fp16 bf16 \
  --phases inference training
```

### Common Flags
- `--tensor-core-only`: skip pure CUDA baselines and only run Tensor Core configurations.
- `--num-iters` / `--warmup-iters`: control timing loop length.
- `--output-json results.json`: persist raw measurements for downstream analysis.
- `--models`: any constructor available from `torchvision.models` (weights are not downloaded).
- `--phases inference|training`: choose which workload(s) to execute.

The script prints an ASCII table summarizing latency (milliseconds) and throughput (samples/second) for every model/configuration pair.

## Tensor Core Controls
For FP32 runs, Tensor Core usage is approximated by toggling TF32 backend knobs (`torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`, and `torch.set_float32_matmul_precision`). FP16/BF16 runs implicitly rely on Tensor Cores, so the script omits non-Tensor-Core baselines for these precisions unless `--tensor-core-only` is supplied.

## Notes
- Synthetic inputs target 3×224×224 shapes; adjust `--image-size` to mimic other workloads.
- Training benchmarks perform a single optimizer step per iteration using SGD with configurable hyperparameters (`--learning-rate`, `--momentum`, `--weight-decay`).
- GradScaler is automatically enabled for FP16 runs and disabled otherwise to reflect best practices.
- When running on multiple GPUs, set `CUDA_VISIBLE_DEVICES` externally to select the device under test.
