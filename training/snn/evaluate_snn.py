from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import NamedTuple

# Keep matplotlib cache in writable location in this environment.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, TensorDataset

THIS_DIR = Path(__file__).resolve().parent
SRC_DIR = THIS_DIR.parent.parent.parent
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from profiling import PerformanceTracker

try:
    from .net import FraudSNNMLP, SNNEvaluator
except ImportError:
    from net import FraudSNNMLP, SNNEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate trained SNN model on a test split and save plots."
    )
    parser.add_argument("--test_data", default="data/snn/rate/test")
    parser.add_argument(
        "--model_path",
        default="artifacts/snn/rate/example_run/best_model.pt",
    )
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="Probability threshold used to classify class 1 from y_score.",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help=(
            "Evaluation device: 'cuda', 'cuda:N', or 'cpu'. "
            "Default is 'cuda' and falls back to CPU if CUDA is unavailable."
        ),
    )
    parser.add_argument(
        "--sample-interval-seconds",
        type=float,
        default=0.05,
        help="Sampling interval for CPU/GPU utilization and power metrics.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help=(
            "Directory for evaluation outputs. If omitted, defaults to "
            "<model parent>/<device>."
        ),
    )
    return parser.parse_args()


def _synchronize_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _load_split_file(split_dir: Path, split_name: str, suffixes: list[str]) -> Path:
    for suffix in suffixes:
        p = split_dir / f"{split_name}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find required file in {split_dir}. "
        f"Tried {[f'{split_name}{s}' for s in suffixes]}"
    )


def _load_split_tensors(split_dir: Path) -> tuple[torch.Tensor, torch.Tensor]:
    split_name = split_dir.name
    spikes_path = _load_split_file(split_dir, split_name, ["-spikes.pt", "_spikes.pt"])
    labels_path = _load_split_file(split_dir, split_name, ["-labels.pt", "_labels.pt"])

    spikes = torch.load(spikes_path, map_location="cpu")
    labels = torch.load(labels_path, map_location="cpu").long().view(-1)

    if spikes.ndim != 3:
        raise ValueError(f"Expected spikes [T,B,F], got {tuple(spikes.shape)}")
    if spikes.shape[1] != labels.shape[0]:
        raise ValueError(
            f"Sample mismatch: spikes batch dim={spikes.shape[1]}, labels={labels.shape[0]}"
        )
    return spikes, labels


class LoaderBuildResult(NamedTuple):
    loader: DataLoader
    dataset_on_device: bool


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


def _format_gib(num_bytes: int) -> str:
    gib = 1024**3
    return f"{num_bytes / gib:.2f} GiB"


def _configure_cuda_runtime(device: torch.device) -> None:
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True


def _maybe_cache_dataset_on_device(
    spikes: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    if device.type != "cuda":
        return spikes, labels, False

    free_mem, _ = torch.cuda.mem_get_info(device)
    dataset_bytes = _tensor_nbytes(spikes) + _tensor_nbytes(labels)
    cache_budget = int(free_mem * 0.7)
    if dataset_bytes > cache_budget:
        print(
            "Dataset cache: staying on CPU "
            f"(dataset={_format_gib(dataset_bytes)}, free_vram={_format_gib(free_mem)})"
        )
        return spikes, labels, False

    print(
        "Dataset cache: moving eval tensors to GPU "
        f"(dataset={_format_gib(dataset_bytes)}, free_vram={_format_gib(free_mem)})"
    )
    return (
        spikes.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
        True,
    )


def _build_loader(
    spikes_tbf: torch.Tensor,
    labels: torch.Tensor,
    batch_size: int,
    num_workers: int,
    device: torch.device,
) -> LoaderBuildResult:
    spikes_btf = spikes_tbf.permute(1, 0, 2).contiguous().to(torch.float32)
    ds = TensorDataset(spikes_btf, labels)
    dataset_on_device = spikes_btf.device.type == "cuda"
    use_cuda = device.type == "cuda"
    effective_workers = 0 if dataset_on_device else num_workers
    loader_kwargs: dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": effective_workers,
    }
    if use_cuda and not dataset_on_device:
        loader_kwargs["pin_memory"] = True
        loader_kwargs["pin_memory_device"] = str(device)
        if effective_workers > 0:
            loader_kwargs["persistent_workers"] = True
            loader_kwargs["prefetch_factor"] = 4

    return LoaderBuildResult(
        loader=DataLoader(
            ds,
            **loader_kwargs,
        ),
        dataset_on_device=dataset_on_device,
    )


def _resolve_device(device_arg: str) -> torch.device:
    requested = device_arg.strip().lower()
    if requested == "cpu":
        return torch.device("cpu")

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            print("CUDA requested but unavailable; falling back to CPU.")
            return torch.device("cpu")
        if requested == "cuda":
            return torch.device("cuda:0")
        return torch.device(requested)

    raise ValueError(
        f"Unsupported --device '{device_arg}'. Use 'cuda', 'cuda:N', or 'cpu'."
    )


def _threshold_metrics(
    y_true: torch.Tensor,
    y_score: torch.Tensor,
    threshold: float,
) -> dict[str, float | int]:
    preds = (y_score >= threshold).to(torch.long)
    y = y_true.to(torch.long)

    tp = int(((preds == 1) & (y == 1)).sum().item())
    tn = int(((preds == 0) & (y == 0)).sum().item())
    fp = int(((preds == 1) & (y == 0)).sum().item())
    fn = int(((preds == 0) & (y == 1)).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / max(1, int(y.numel()))
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "accuracy": accuracy,
        "f1": f1,
    }


def _plot_confusion_matrix(tn: int, fp: int, fn: int, tp: int, out_path: Path) -> None:
    matrix = [[tn, fp], [fn, tp]]
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(matrix, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
    ax.set_yticks([0, 1], labels=["True 0", "True 1"])
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center", color="black")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_score_distribution(
    y_true: torch.Tensor, y_score: torch.Tensor, out_path: Path
) -> None:
    pos_scores = y_score[y_true == 1].numpy()
    neg_scores = y_score[y_true == 0].numpy()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(neg_scores, bins=40, alpha=0.7, label="True class 0")
    ax.hist(pos_scores, bins=40, alpha=0.7, label="True class 1")
    ax.set_title("Positive-class score distribution")
    ax.set_xlabel("Predicted probability for class 1")
    ax.set_ylabel("Count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_recall_fpr(
    recall: float,
    false_positive_rate: float,
    precision: float,
    f1: float,
    out_path: Path,
) -> None:
    names = ["Recall", "False Positive Rate", "Precision", "F1"]
    values = [recall, false_positive_rate, precision, f1]

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values)
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Threshold-based evaluation metrics")
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()

    test_dir = Path(args.test_data)
    model_path = Path(args.model_path)
    output_dir = Path(args.output_dir) if args.output_dir else model_path.parent / f"{args.device}"

    output_dir.mkdir(parents=True, exist_ok=True)


    device = _resolve_device(args.device)
    if device.type == "cuda":
        _configure_cuda_runtime(device)
        gpu_name = torch.cuda.get_device_name(device)
        print(f"Using CUDA device: {device} ({gpu_name})")
    else:
        print("Using CPU device")

    spikes, labels = _load_split_tensors(test_dir)
    spikes, labels, dataset_cached_on_device = _maybe_cache_dataset_on_device(
        spikes=spikes,
        labels=labels,
        device=device,
    )
    loader_result = _build_loader(
        spikes_tbf=spikes,
        labels=labels,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=device,
    )
    loader = loader_result.loader

    if device.type == "cuda":
        loader_mode = (
            "gpu-resident dataset"
            if dataset_cached_on_device and loader_result.dataset_on_device
            else "cpu dataset + pinned-memory copies"
        )
        print(
            "CUDA pipeline: "
            f"{loader_mode} | batch_size={args.batch_size} "
            f"| eval_workers={loader.num_workers}"
        )

    checkpoint = torch.load(model_path, map_location="cpu")
    input_size = int(checkpoint.get("input_size", spikes.shape[2]))
    hidden_size_1 = int(checkpoint.get("hidden_size_1", 256))
    hidden_size_2 = int(checkpoint.get("hidden_size_2", 128))
    beta = float(checkpoint.get("beta", 0.95))
    class_weights = checkpoint.get("class_weights", [1.0, 1.0])

    model = FraudSNNMLP(
        input_size=input_size,
        hidden_size_1=hidden_size_1,
        hidden_size_2=hidden_size_2,
        num_classes=2,
        beta=beta,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    evaluator = SNNEvaluator(
        model=model,
        device=device,
        class_weights=torch.tensor(class_weights, dtype=torch.float32),
    )
    tracker = PerformanceTracker(
        sample_interval_seconds=float(args.sample_interval_seconds),
        enable_gpu_sampling=True,
    )
    tracker.start()
    tracker.mark_phase_start("inference")
    _synchronize_if_cuda(device)
    inference_start = time.perf_counter()
    stats, outputs = evaluator.evaluate(loader, return_outputs=True)
    _synchronize_if_cuda(device)
    inference_end = time.perf_counter()
    tracker.mark_phase_end("inference")
    tracker.stop()

    assert outputs is not None
    y_true = outputs["y_true"]
    y_score = outputs["y_score"]

    threshold_metrics = _threshold_metrics(
        y_true=y_true,
        y_score=y_score,
        threshold=args.decision_threshold,
    )
    profiling_summary = tracker.to_summary()
    inference_seconds = inference_end - inference_start
    throughput = (
        float(y_true.numel()) / inference_seconds
        if inference_seconds > 0.0
        else float("inf")
    )

    summary = {
        "loss": stats.loss,
        "pr_auc": stats.pr_auc,
        "decision_threshold": args.decision_threshold,
        "precision": threshold_metrics["precision"],
        "recall": threshold_metrics["recall"],
        "false_positive_rate": threshold_metrics["false_positive_rate"],
        "accuracy": threshold_metrics["accuracy"],
        "f1": threshold_metrics["f1"],
        "tn": threshold_metrics["tn"],
        "fp": threshold_metrics["fp"],
        "fn": threshold_metrics["fn"],
        "tp": threshold_metrics["tp"],
        "test_data": str(test_dir),
        "model_path": str(model_path),
        "output_dir": str(output_dir),
        "throughput_inferences_per_second": throughput,
        "inference_seconds": inference_seconds,
        "profiling": profiling_summary,
        "cpu_percent_total_avg": profiling_summary["cpu_percent_total"]["avg"],
        "process_cpu_percent_avg": profiling_summary["process_cpu_percent"]["avg"],
        "process_rss_mb_avg": profiling_summary["process_rss_mb"]["avg"],
        "cpu_power_w_avg": profiling_summary["cpu_power_w"]["avg"],
        "cpu_energy_wh": profiling_summary["cpu_energy_wh"],
        "gpu_util_percent_avg": profiling_summary["gpu_util_percent"]["avg"],
        "gpu_memory_used_mb_avg": profiling_summary["gpu_memory_used_mb"]["avg"],
        "gpu_power_w_avg": profiling_summary["gpu_power_w"]["avg"],
        "gpu_energy_wh": profiling_summary["gpu_energy_wh"],
    }

    (output_dir / "test_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    _plot_confusion_matrix(
        tn=int(threshold_metrics["tn"]),
        fp=int(threshold_metrics["fp"]),
        fn=int(threshold_metrics["fn"]),
        tp=int(threshold_metrics["tp"]),
        out_path=output_dir / "confusion_matrix.png",
    )
    _plot_score_distribution(y_true, y_score, output_dir / "score_distribution.png")
    _plot_recall_fpr(
        recall=float(threshold_metrics["recall"]),
        false_positive_rate=float(threshold_metrics["false_positive_rate"]),
        precision=float(threshold_metrics["precision"]),
        f1=float(threshold_metrics["f1"]),
        out_path=output_dir / "recall_fpr.png",
    )

    print("=== Test evaluation complete ===")
    print(f"Threshold: {args.decision_threshold}")
    print(f"Throughput (inf/s): {throughput:.2f}")
    print(
        "CPU avg (% total / process): "
        f"{summary['cpu_percent_total_avg']} / {summary['process_cpu_percent_avg']}"
    )
    print(
        "GPU avg (util % / power W): "
        f"{summary['gpu_util_percent_avg']} / {summary['gpu_power_w_avg']}"
    )
    print(f"Metrics: {output_dir / 'test_metrics.json'}")
    print(f"Plots:   {output_dir / 'confusion_matrix.png'}")
    print(f"         {output_dir / 'score_distribution.png'}")
    print(f"         {output_dir / 'recall_fpr.png'}")


if __name__ == "__main__":
    main()
